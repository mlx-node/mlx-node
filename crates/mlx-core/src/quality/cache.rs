//! On-disk teacher cache for `mlx eval`.
//!
//! The reference runs ONCE; every candidate checkpoint is then scored
//! against what it wrote. One safetensors file per sequence plus a `meta.json`
//! describing the run.
//!
//! `tokens` is stored with the distribution and score mode reads its token ids
//! FROM THE CACHE — it never re-tokenizes the dataset. That is the only thing
//! that makes a stale cache impossible to misread: a dataset or tokenizer edit
//! cannot silently produce a comparison against different text. The remaining
//! staleness surface (a different teacher, or a candidate that cannot answer
//! for the cached ids) is covered by [`EvalCacheMeta`], which every score run
//! checks and echoes into its report. See [`EvalIdentity`] for why vocabulary
//! WIDTH alone is not enough.
//!
//! # One writer per cache directory
//!
//! A cache directory takes ONE capture at a time. Rows are written under fixed
//! names (`row_path`), so two captures running against the same `--cache` in
//! separate processes interleave their rows, and whichever calls `write_meta`
//! last publishes metadata describing a mixed row set.
//!
//! `mlx eval`'s guard is process-local, so it does not serialize that. What IS
//! covered: a SCORE overlapping a capture, because the capture removes
//! `meta.json` before its first row and stamps a fresh
//! [`EvalCacheMeta::generation`] after its last, and the score re-reads the
//! metadata after its row loop and refuses if either moved.
//!
//! Closing the capture-versus-capture case needs generation-scoped row paths
//! and an atomic publish, the shape `mlx-paged-attn`'s cold cache uses. That is
//! deliberately not built here: this is a single-user developer tool, two
//! concurrent captures mean two checkpoints resident at once, and this repo
//! takes no cross-process locks anywhere. Give each capture its own `--cache`
//! directory.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use napi::bindgen_prelude::*;
use sha2::{Digest, Sha256};

use crate::array::MxArray;
use crate::utils::safetensors::{SafeTensorsFile, save_safetensors};

use super::scoring::{TeacherLogits, TeacherRow};

/// What a checkpoint IS, for the purpose of deciding whether two of them can be
/// compared over the same cached token ids.
///
/// Vocabulary WIDTH is not identity. Score reuses the cached ids for both the
/// forward and the targets, and `score_chunk` indexes the candidate's logits
/// directly with the teacher's cached vocabulary indices — so under a different
/// id-to-token map the NLL is a real number measured on text the candidate
/// never saw, and the KL compares two distributions over different alphabets.
/// Both come out finite and plausible, which is what makes the mismatch worth
/// refusing rather than reporting.
///
/// The tokenizer digest is over the file bytes. `mlx convert` copies
/// `tokenizer.json` verbatim, so a quantized checkpoint still matches the bf16
/// teacher it came from — the pairing this tool exists for.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct EvalIdentity {
    pub model_type: String,
    pub tokenizer_sha256: String,
}

impl EvalIdentity {
    /// Read `<model_path>/config.json` and `<model_path>/tokenizer.json`.
    pub fn read(model_path: &str) -> Result<Self> {
        let model_type = crate::calibration::napi::read_model_type(model_path)?;
        let tokenizer_path = Path::new(model_path).join("tokenizer.json");
        let bytes = std::fs::read(&tokenizer_path)
            .map_err(|e| Error::from_reason(format!("read {}: {e}", tokenizer_path.display())))?;
        let mut hasher = Sha256::new();
        hasher.update(b"mlx-node:eval-identity:v1\0");
        hasher.update(&bytes);
        let digest: [u8; 32] = hasher.finalize().into();
        let mut tokenizer_sha256 = String::with_capacity(64);
        for byte in digest {
            use std::fmt::Write as _;
            let _ = write!(tokenizer_sha256, "{byte:02x}");
        }
        Ok(Self {
            model_type,
            tokenizer_sha256,
        })
    }

    /// A deterministic identity for tests, so a fixture cache and a fixture
    /// candidate match without a checkpoint on disk.
    #[cfg(any(test, feature = "test-hooks"))]
    #[doc(hidden)]
    pub fn fixture(tag: &str) -> Self {
        Self {
            model_type: "qwen3_5".to_string(),
            tokenizer_sha256: format!("{tag:0>64}"),
        }
    }

    /// Reject a digest that is not 64 lowercase hex characters.
    ///
    /// `meta.json` is plain text on disk: a partial write or a hand edit can
    /// leave a short string here, and the mismatch message takes a prefix of
    /// it. Checked before that slice so a malformed cache is an error rather
    /// than a panic on the model thread.
    fn require_well_formed_digest(&self) -> Result<()> {
        let digest = &self.tokenizer_sha256;
        if digest.len() != 64 || !digest.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err(Error::from_reason(format!(
                "teacher cache metadata is malformed: identity.tokenizer_sha256 is not a \
                 64-character hex digest (got {} characters). Re-capture the cache.",
                digest.len()
            )));
        }
        Ok(())
    }

    /// Refuse a candidate the cached rows cannot answer for.
    pub fn require_match(&self, cached: &Self) -> Result<()> {
        if self.model_type != cached.model_type {
            return Err(Error::from_reason(format!(
                "teacher cache was captured on model_type \"{}\" but this checkpoint is \
                 \"{}\" — the two are not comparable",
                cached.model_type, self.model_type
            )));
        }
        if self.tokenizer_sha256 != cached.tokenizer_sha256 {
            // The cached digest comes off disk, so it can be truncated or hand
            // edited. Report that as the corrupt cache it is; slicing a prefix
            // out of it unchecked would panic on the model thread instead.
            cached.require_well_formed_digest()?;
            return Err(Error::from_reason(format!(
                "teacher cache was captured on a different tokenizer ({}... vs {}...): the \
                 cached token ids and top-K indices mean different tokens to this checkpoint, \
                 so every metric would be measured on the wrong text. Re-capture against this \
                 checkpoint's teacher.",
                &cached.tokenizer_sha256[..DIGEST_PREFIX],
                &self.tokenizer_sha256[..DIGEST_PREFIX]
            )));
        }
        Ok(())
    }
}

/// What the teacher capture was, so a score run can refuse a cache that cannot
/// answer for the candidate in front of it.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct EvalCacheMeta {
    pub teacher_path: String,
    /// What the teacher was, so a candidate that cannot be compared to it is
    /// refused rather than silently scored. See [`EvalIdentity`].
    pub identity: EvalIdentity,
    /// Unique to ONE capture. Rows are overwritten in place under fixed names,
    /// so a score that re-reads this metadata after its row loop cannot tell
    /// two captures apart by their contents — the same teacher over a different
    /// dataset produces identical fields. A fresh value per capture makes that
    /// re-read an identity check rather than a shape comparison.
    pub generation: String,
    /// The teacher was itself quantized. `mlx eval` does not refuse such a
    /// teacher — anchoring on a released quantized checkpoint is a real
    /// comparison — but every number then measures divergence from that
    /// checkpoint, not from the bf16 model, so the cache carries the fact.
    #[serde(default)]
    pub teacher_quantized: bool,
    pub vocab_size: i32,
    pub seq_len: u32,
    pub top_k: u32,
    pub rows: u32,
    pub positions: u64,
}

/// Characters of a digest shown in a mismatch message.
const DIGEST_PREFIX: usize = 12;

/// A value no other capture will produce: this process, and when it wrote.
pub fn new_generation() -> String {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    format!("{}-{nanos}", std::process::id())
}

fn meta_path(cache_dir: &Path) -> PathBuf {
    cache_dir.join("meta.json")
}

fn row_path(cache_dir: &Path, index: u32) -> PathBuf {
    cache_dir.join(format!("{index:010}.safetensors"))
}

/// Drop the cache's identity before a capture writes its first row.
///
/// Rows are overwritten in place under fixed names, so a capture that dies
/// partway leaves this teacher's rows in front of the previous teacher's. A
/// surviving `meta.json` would let `score` read that mixture under the previous
/// teacher's identity, at the previous teacher's row count, and report a number
/// that looks valid. Without it, `read_meta` fails and says to re-capture.
pub fn invalidate_meta(cache_dir: &Path) -> Result<()> {
    match std::fs::remove_file(meta_path(cache_dir)) {
        Ok(()) => Ok(()),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(Error::from_reason(format!(
            "remove {}: {e}",
            meta_path(cache_dir).display()
        ))),
    }
}

pub fn write_meta(cache_dir: &Path, meta: &EvalCacheMeta) -> Result<()> {
    let body = serde_json::to_string_pretty(meta)
        .map_err(|e| Error::from_reason(format!("serialize eval cache meta: {e}")))?;
    std::fs::write(meta_path(cache_dir), body)
        .map_err(|e| Error::from_reason(format!("write {}: {e}", meta_path(cache_dir).display())))
}

pub fn read_meta(cache_dir: &Path) -> Result<EvalCacheMeta> {
    let path = meta_path(cache_dir);
    let body = std::fs::read_to_string(&path).map_err(|e| {
        Error::from_reason(format!(
            "read {}: {e} — run `mlx eval cache` first",
            path.display()
        ))
    })?;
    serde_json::from_str(&body)
        .map_err(|e| Error::from_reason(format!("parse {}: {e}", path.display())))
}

/// Write one captured sequence. Tensor dtypes are exactly what the reducers
/// produced — `indices`/`argmax` stay U32 and `tokens` is written as U32, so
/// nothing round-trips through a float on the way to disk.
pub fn write_row(cache_dir: &Path, index: u32, row: &TeacherRow) -> Result<()> {
    let mut tensors: HashMap<String, MxArray> = HashMap::new();
    tensors.insert(
        "tokens".to_string(),
        MxArray::from_uint32(&row.tokens, &[row.tokens.len() as i64])?,
    );
    tensors.insert("logits".to_string(), row.logits.logits.clone());
    tensors.insert("indices".to_string(), row.logits.indices.clone());
    tensors.insert("lse".to_string(), row.logits.lse.clone());
    tensors.insert(
        "target_logprob".to_string(),
        row.logits.target_logprob.clone(),
    );
    tensors.insert("argmax".to_string(), row.logits.argmax.clone());
    save_safetensors(row_path(cache_dir, index), &mut tensors, None)
}

pub fn read_row(cache_dir: &Path, index: u32) -> Result<TeacherRow> {
    let path = row_path(cache_dir, index);
    let file = SafeTensorsFile::load(&path)?;
    let mut tensors = file.load_tensors(&path)?;

    let mut take = |name: &str| -> Result<MxArray> {
        tensors.remove(name).ok_or_else(|| {
            Error::from_reason(format!("{}: teacher row has no \"{name}\"", path.display()))
        })
    };
    let tokens = take("tokens")?.to_uint32()?.to_vec();
    Ok(TeacherRow {
        logits: TeacherLogits {
            logits: take("logits")?,
            indices: take("indices")?,
            lse: take("lse")?,
            target_logprob: take("target_logprob")?,
            argmax: take("argmax")?,
        },
        tokens,
    })
}
