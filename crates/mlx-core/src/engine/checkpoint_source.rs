//! Where a model's weights come from: a safetensors directory, or a GGUF read
//! into memory at load beside an asset-only directory (`config.json`,
//! tokenizer, templates and `gguf-source.json`).

use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use napi::{Error, Result};
use serde_json::{Value, json};

use crate::array::DType;
use crate::utils::gguf::{
    GgufFile, NativeGgufFamily, native_gguf_unlease_in_use, parse_gguf, prepare_gguf_assets,
    prepare_gguf_assets_in, resolve_gemma4_gguf_source, resolve_inkling2_gguf_source,
    resolve_muse_glimmer_gguf_source, resolve_qwen3_gguf_source, resolve_qwen3_moe_gguf_source,
    source_file_identity_digest,
};
use crate::utils::gguf_import::{PreloadInput, PreloadMain};
use crate::utils::gguf_plan::{
    ImportOptions, ImportPlan, OutputRole, annotate_gguf_header, plan_gguf_import,
    validate_qwen3_supplied_config,
};
use crate::utils::gguf_source::{GgufFileIdentity, file_identity, merge_split_headers};

pub(crate) const GGUF_SOURCE_FILE: &str = "gguf-source.json";

/// Canonical path, the header parsed once, and the identity it was parsed under.
pub(crate) type GgufSourceFile = (PathBuf, Arc<GgufFile>, GgufFileIdentity);

/// The main GGUF: every part (each with its own header) and the one header
/// the plan reads (Splash `GgufFile` over all parts).
#[derive(Clone)]
pub(crate) struct GgufMain {
    pub parts: Vec<GgufSourceFile>,
    pub header: Arc<GgufFile>,
}

impl GgufMain {
    /// Part 1's canonical path.
    pub(crate) fn path(&self) -> &Path {
        &self.parts[0].0
    }

    pub(crate) fn identities(&self) -> Vec<GgufFileIdentity> {
        self.parts.iter().map(|(_, _, id)| id.clone()).collect()
    }
}

pub(crate) enum CheckpointSource {
    Dir(PathBuf),
    Gguf(Box<GgufCheckpoint>),
}

pub(crate) struct GgufCheckpoint {
    /// Prepared asset entry, or the directory holding `gguf-source.json`
    /// the caller passed (a host config overlay).
    pub asset_dir: PathBuf,
    pub main: GgufMain,
    pub companion: Option<GgufSourceFile>,
    pub plans: (ImportPlan, Option<ImportPlan>),
    pub opts: ImportOptions,
    /// `asset_dir` carries a lease this load must release on failure.
    pub leased: bool,
}

fn is_gguf_file(path: &Path) -> bool {
    path.is_file()
        && path
            .extension()
            .and_then(|value| value.to_str())
            .is_some_and(|extension| extension.eq_ignore_ascii_case("gguf"))
}

impl CheckpointSource {
    pub(crate) async fn resolve(path: &Path, family: NativeGgufFamily) -> Result<Self> {
        Self::resolve_in(path, family, None).await
    }

    /// `cache_root` None = the default asset root.
    pub(crate) async fn resolve_in(
        path: &Path,
        family: NativeGgufFamily,
        cache_root: Option<&Path>,
    ) -> Result<Self> {
        if path.is_dir() && path.join(GGUF_SOURCE_FILE).is_file() {
            return Ok(Self::Gguf(Box::new(GgufCheckpoint::from_asset_dir(
                path, family,
            )?)));
        }
        let gguf = match family {
            NativeGgufFamily::Qwen35 | NativeGgufFamily::Qwen35Moe | NativeGgufFamily::Clef => {
                is_gguf_file(path).then(|| path.to_path_buf())
            }
            NativeGgufFamily::Qwen3 => resolve_qwen3_gguf_source(path)?,
            NativeGgufFamily::Qwen3Moe => resolve_qwen3_moe_gguf_source(path)?,
            NativeGgufFamily::Gemma4 => resolve_gemma4_gguf_source(path)?,
            NativeGgufFamily::MuseGlimmer => resolve_muse_glimmer_gguf_source(path)?,
            NativeGgufFamily::Inkling2 => resolve_inkling2_gguf_source(path)?,
        };
        let Some(gguf) = gguf else {
            return Ok(Self::Dir(path.to_path_buf()));
        };
        let checkpoint = match cache_root {
            Some(root) => prepare_gguf_assets_in(&gguf, family, root).await?,
            None => prepare_gguf_assets(&gguf, family).await?,
        };
        Ok(Self::Gguf(Box::new(checkpoint)))
    }

    pub(crate) fn asset_dir(&self) -> &Path {
        match self {
            Self::Dir(dir) => dir,
            Self::Gguf(checkpoint) => &checkpoint.asset_dir,
        }
    }

    pub(crate) fn release_lease(&self) {
        if let Self::Gguf(checkpoint) = self
            && checkpoint.leased
        {
            native_gguf_unlease_in_use(&checkpoint.asset_dir);
        }
    }
}

/// Splash `GgufImage`: a Qwen target GGUF whose `rope.scaling.type` is set
/// and not `none` is already scaled. Checked from the header on every load,
/// so a cached asset directory cannot hide it.
pub(crate) fn refuse_scaled_gguf_rope(
    metadata: &std::collections::HashMap<String, crate::utils::gguf::GgufMetaValue>,
    path: &Path,
) -> Result<()> {
    let Some(arch) = metadata
        .get("general.architecture")
        .and_then(|value| value.as_str())
        .filter(|arch| {
            matches!(
                *arch,
                "qwen3" | "qwen35" | "qwen35moe" | "qwen3moe" | "clef"
            )
        })
    else {
        return Ok(());
    };
    match metadata
        .get(&format!("{arch}.rope.scaling.type"))
        .and_then(|value| value.as_str())
    {
        Some(scaling) if scaling != "none" => Err(Error::from_reason(format!(
            "'{}': rope.scaling.type {scaling} (expected none); the target's RoPE is already scaled",
            path.display()
        ))),
        _ => Ok(()),
    }
}

/// Returns `true` for Qwen3.5 / Clairic RMSNorm HF weight keys that must keep
/// their original FP32 precision through GGUF preload for `PreciseF32` RMSNorm.
fn is_clairic_fp32_norm_hf_key(key: &str) -> bool {
    key.ends_with(".norm.weight")
        || key.ends_with(".input_layernorm.weight")
        || key.ends_with(".post_attention_layernorm.weight")
        || key.ends_with(".self_attn.q_norm.weight")
        || key.ends_with(".self_attn.k_norm.weight")
}

impl GgufCheckpoint {
    pub(crate) fn preload_input(&self, load_companion: bool) -> PreloadInput {
        self.preload_input_with_preserved_norms(load_companion, false)
    }

    /// Build a [`PreloadInput`], optionally preserving original FP32 RMSNorm
    /// weights (e.g. for Clairic's `PreciseF32` RMSNorm) so the BF16 dtype pass
    /// does not round them before persistence installs them.
    pub(crate) fn preload_input_with_preserved_norms(
        &self,
        load_companion: bool,
        preserve_fp32_norms: bool,
    ) -> PreloadInput {
        let mut main_plan = self.plans.0.clone();
        if preserve_fp32_norms {
            for t in &self.main.header.tensors {
                if let Some(hf_key) = crate::utils::gguf::gguf_name_to_hf_for_metadata(
                    &t.name,
                    &self.main.header.metadata,
                ) && is_clairic_fp32_norm_hf_key(&hf_key)
                {
                    main_plan.preserve_dtype_keys.insert(hf_key);
                }
            }
        }
        PreloadInput::new(
            PreloadMain {
                parts: self.main.parts.clone(),
                header: self.main.header.clone(),
                plan: main_plan,
            },
            self.companion.as_ref().zip(self.plans.1.as_ref()).map(
                |((path, header, identity), plan)| {
                    (path.clone(), header.clone(), identity.clone(), plan.clone())
                },
            ),
            load_companion,
            self.opts.clone(),
        )
    }

    /// Validate the asset or overlay `config.json` against the GGUF header and
    /// import plan: check scaled RoPE, verify Qwen3/Qwen3-MoE layer count and
    /// `tie_word_embeddings` against the GGUF, and ensure `t64` markers match
    /// the plan's tiled prefixes so the builder never reads t64 bytes as
    /// row-major (or the reverse).
    pub(crate) fn check_asset_config(&self) -> Result<()> {
        refuse_scaled_gguf_rope(&self.main.header.metadata, self.main.path())?;
        let path = self.asset_dir.join("config.json");
        let config: Value =
            serde_json::from_slice(&fs::read(&path).map_err(|e| {
                Error::from_reason(format!("Failed to read {}: {e}", path.display()))
            })?)
            .map_err(|e| Error::from_reason(format!("Failed to parse {}: {e}", path.display())))?;
        validate_qwen3_supplied_config(&self.main.header, &config)?;
        let marked = t64_prefixes(&config);
        if marked != self.plans.0.tiled_prefixes {
            return Err(Error::from_reason(format!(
                "'{}' marks {} t64 prefixes but the GGUF import tiles {}; the asset directory \
                 does not belong to '{}'",
                path.display(),
                marked.len(),
                self.plans.0.tiled_prefixes.len(),
                self.main.path().display()
            )));
        }
        Ok(())
    }

    /// A directory holding `gguf-source.json`: re-open the recorded GGUFs and
    /// refuse if either changed since prepare.
    fn from_asset_dir(dir: &Path, family: NativeGgufFamily) -> Result<Self> {
        let record = read_gguf_source_json(dir)?;
        let main = open_gguf_main_with(&record.main, open_recorded)?;
        family.check_main_header(&main.header, main.path())?;
        let mut companion = match record.companion.as_ref().map(open_recorded).transpose() {
            Ok(c) => c,
            Err(err) if family == NativeGgufFamily::Inkling2 => {
                tracing::warn!(
                    "Inkling2: failed to reopen recorded vision projector companion ({err}); continuing in text-only mode"
                );
                None
            }
            Err(err) => return Err(err),
        };
        let (opts, main_plan, companion_plan) = native_import_plans(
            family,
            (main.path(), &main.header),
            companion
                .as_ref()
                .map(|(path, header, _)| (path.as_path(), &**header)),
        )?;
        if companion_plan.is_none() {
            companion = None;
        }
        Ok(Self {
            asset_dir: dir.to_path_buf(),
            main,
            companion,
            plans: (main_plan, companion_plan),
            opts,
            leased: false,
        })
    }
}

fn companion_role(family: NativeGgufFamily) -> OutputRole {
    OutputRole::Companion {
        filename: match family {
            NativeGgufFamily::MuseGlimmer => "draft.safetensors",
            NativeGgufFamily::Qwen3
            | NativeGgufFamily::Qwen35
            | NativeGgufFamily::Qwen35Moe
            | NativeGgufFamily::Qwen3Moe
            | NativeGgufFamily::Clef
            | NativeGgufFamily::Gemma4
            | NativeGgufFamily::Inkling2 => "vision.safetensors",
        }
        .to_string(),
    }
}

/// The plans native prepare's converter calls made: bf16, K-quant import, the
/// Qwen3.5 tiled GDN layout for the Qwen3.5 families, the sibling
/// `config.json` authoritative when present; the companion takes the main
/// GGUF's directory as its config source. Returns the options the transform
/// runs with.
pub(crate) fn native_import_plans(
    family: NativeGgufFamily,
    main: (&Path, &GgufFile),
    companion: Option<(&Path, &GgufFile)>,
) -> Result<(ImportOptions, ImportPlan, Option<ImportPlan>)> {
    let parent = main.0.parent().unwrap_or(Path::new("."));
    let base = ImportOptions {
        dtype: Some(DType::BFloat16),
        import_k_quants: true,
        ..ImportOptions::default()
    };
    let main_opts = ImportOptions {
        native_qwen35_layout: matches!(
            family,
            NativeGgufFamily::Qwen35 | NativeGgufFamily::Qwen35Moe | NativeGgufFamily::Clef
        ),
        config_source_dir: parent
            .join("config.json")
            .is_file()
            .then(|| parent.to_path_buf()),
        ..base.clone()
    };
    let companion_opts = ImportOptions {
        config_source_dir: Some(parent.to_path_buf()),
        ..base
    };
    let main_plan = plan_gguf_import(main.1, main.0, &main_opts, OutputRole::Primary)?;
    let companion_plan = match companion {
        Some((path, header)) => {
            match plan_gguf_import(header, path, &companion_opts, companion_role(family)) {
                Ok(plan) => Some(plan),
                Err(err) if family == NativeGgufFamily::Inkling2 => {
                    tracing::warn!(
                        "Inkling2: optional vision projector '{}' cannot be imported ({err}); continuing in text-only mode",
                        path.display()
                    );
                    None
                }
                Err(err) => return Err(err),
            }
        }
        None => None,
    };
    Ok((main_opts, main_plan, companion_plan))
}

/// Every part of the main GGUF opened, merged into the plan header and
/// annotated once (the inline MTP block can sit in the last part).
pub(crate) fn open_gguf_main(paths: &[PathBuf]) -> Result<GgufMain> {
    open_gguf_main_with(paths, |path| open_gguf_part(path))
}

fn open_gguf_main_with<T>(
    parts: &[T],
    open: impl Fn(&T) -> Result<GgufSourceFile>,
) -> Result<GgufMain> {
    let parts = parts.iter().map(open).collect::<Result<Vec<_>>>()?;
    let mut header = merge_split_headers(
        &parts
            .iter()
            .map(|(path, header, _)| (path.as_path(), &**header))
            .collect::<Vec<_>>(),
    )?;
    annotate_gguf_header(&mut header);
    Ok(GgufMain {
        parts,
        header: Arc::new(header),
    })
}

/// [`open_gguf_part`] annotated for the plan: a companion GGUF.
pub(crate) fn open_gguf_source(path: &Path) -> Result<GgufSourceFile> {
    let (path, header, identity) = open_gguf_part(path)?;
    let mut header = Arc::try_unwrap(header)
        .map_err(|_| Error::from_reason("GGUF header is shared before annotation"))?;
    annotate_gguf_header(&mut header);
    Ok((path, Arc::new(header), identity))
}

/// Parse a GGUF header once, bracketed by two stats so the header, its digest
/// and the identity all describe one file version.
fn open_gguf_part(path: &Path) -> Result<GgufSourceFile> {
    let stat = |path: &Path| {
        fs::metadata(path).map_err(|e| {
            Error::from_reason(format!("Failed to stat GGUF '{}': {e}", path.display()))
        })
    };
    let before = stat(path)?;
    let header = parse_gguf(path)?;
    let identity = file_identity(path, &header, &before)?;
    if source_file_identity_digest(&identity.path, &stat(&identity.path)?)
        != identity.source_identity
    {
        return Err(Error::from_reason(format!(
            "GGUF '{}' changed while its header was read; retry the load",
            identity.path.display()
        )));
    }
    Ok((identity.path.clone(), Arc::new(header), identity))
}

fn open_recorded(recorded: &GgufFileIdentity) -> Result<GgufSourceFile> {
    let opened = open_gguf_part(&recorded.path)?;
    if opened.2 != *recorded {
        return Err(Error::from_reason(format!(
            "GGUF '{}' changed since prepare; retry the load",
            recorded.path.display()
        )));
    }
    Ok(opened)
}

pub(crate) struct GgufSourceRecord {
    /// Every part of the main GGUF, in part order.
    pub main: Vec<GgufFileIdentity>,
    pub companion: Option<GgufFileIdentity>,
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|byte| format!("{byte:02x}")).collect()
}

fn unhex32(text: &str) -> Option<[u8; 32]> {
    if text.len() != 64 || !text.is_ascii() {
        return None;
    }
    let mut out = [0u8; 32];
    for (i, byte) in out.iter_mut().enumerate() {
        *byte = u8::from_str_radix(&text[2 * i..2 * i + 2], 16).ok()?;
    }
    Some(out)
}

fn path_text(path: &Path) -> Result<&str> {
    path.to_str().ok_or_else(|| {
        Error::from_reason(format!("GGUF path '{}' is not valid UTF-8", path.display()))
    })
}

fn identity_json(identity: &GgufFileIdentity) -> Value {
    json!({
        "source_identity": identity.source_identity,
        "header_digest": hex(&identity.header_digest),
    })
}

pub(crate) fn write_gguf_source_json(
    dir: &Path,
    main: &[GgufFileIdentity],
    companion: Option<&GgufFileIdentity>,
) -> Result<()> {
    let record = json!({
        "main": main.iter().map(|m| path_text(&m.path)).collect::<Result<Vec<_>>>()?,
        "companion": companion.map(|c| path_text(&c.path)).transpose()?,
        "main_identity": main.iter().map(identity_json).collect::<Vec<_>>(),
        "companion_identity": companion.map(identity_json),
    });
    let text = serde_json::to_string_pretty(&record)
        .map_err(|e| Error::from_reason(format!("Failed to serialize {GGUF_SOURCE_FILE}: {e}")))?;
    fs::write(dir.join(GGUF_SOURCE_FILE), text)
        .map_err(|e| Error::from_reason(format!("Failed to write {GGUF_SOURCE_FILE}: {e}")))
}

pub(crate) fn read_gguf_source_json(dir: &Path) -> Result<GgufSourceRecord> {
    let path = dir.join(GGUF_SOURCE_FILE);
    let corrupt =
        |what: &str| Error::from_reason(format!("'{}' is corrupt: {what}", path.display()));
    let record: Value = serde_json::from_slice(
        &fs::read(&path)
            .map_err(|e| Error::from_reason(format!("Failed to read {}: {e}", path.display())))?,
    )
    .map_err(|e| corrupt(&e.to_string()))?;
    let parse = |what: &str, file: &Value, fields: &Value| -> Result<GgufFileIdentity> {
        let file = file
            .as_str()
            .ok_or_else(|| corrupt(&format!("'{what}' path is not a string")))?;
        let file = PathBuf::from(file);
        if !file.is_absolute() {
            return Err(corrupt(&format!("'{what}' is not an absolute path")));
        }
        if !fields.is_object() {
            return Err(corrupt(&format!("'{what}' identity is not an object")));
        }
        let source_identity = fields
            .get("source_identity")
            .and_then(Value::as_str)
            .ok_or_else(|| corrupt(&format!("'{what}' source_identity")))?
            .to_string();
        let header_digest = fields
            .get("header_digest")
            .and_then(Value::as_str)
            .and_then(unhex32)
            .ok_or_else(|| corrupt(&format!("'{what}' header_digest")))?;
        Ok(GgufFileIdentity {
            path: file,
            source_identity,
            header_digest,
        })
    };
    let (Some(Value::Array(main)), Some(Value::Array(main_identity))) =
        (record.get("main"), record.get("main_identity"))
    else {
        return Err(corrupt("'main' and 'main_identity' must be arrays"));
    };
    if main.is_empty() || main.len() != main_identity.len() {
        return Err(corrupt(
            "'main' and 'main_identity' must list the same parts",
        ));
    }
    let main = main
        .iter()
        .zip(main_identity)
        .map(|(file, fields)| parse("main", file, fields))
        .collect::<Result<Vec<_>>>()?;
    let companion = match record.get("companion") {
        None => return Err(corrupt("no 'companion'")),
        Some(Value::Null) => None,
        Some(file) => Some(parse(
            "companion",
            file,
            record
                .get("companion_identity")
                .ok_or_else(|| corrupt("no 'companion_identity'"))?,
        )?),
    };
    Ok(GgufSourceRecord { main, companion })
}

/// Prefixes a `config.json` marks `"layout": "t64"`.
pub(crate) fn t64_prefixes(config: &Value) -> BTreeSet<String> {
    let mut out = BTreeSet::new();
    for block in ["quantization", "quantization_config"] {
        if let Some(entries) = config.get(block).and_then(Value::as_object) {
            for (key, value) in entries {
                if value.get("layout").and_then(Value::as_str) == Some("t64") {
                    out.insert(key.clone());
                }
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;
    use std::fs;
    use std::path::{Path, PathBuf};

    use super::*;
    use crate::test_support::sweep_until_removed;
    use crate::utils::gguf::{native_gguf_unlease_in_use, sweep_native_gguf_cache};
    use crate::utils::gguf_test_fixtures::{
        IMPORT_FIXTURE_NAMES, ImportFixture, ImportFixtureFamily, write_import_fixture,
    };

    fn work_dir(tag: &str) -> PathBuf {
        std::env::temp_dir().join(format!("mlx-ckpt-src-{tag}-{}", uuid::Uuid::new_v4()))
    }

    fn golden_root() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("src/utils/testdata/gguf_import_golden")
    }

    fn family(fx: &ImportFixture) -> NativeGgufFamily {
        match fx.family {
            ImportFixtureFamily::Qwen35 => NativeGgufFamily::Qwen35,
            ImportFixtureFamily::Qwen35Moe => NativeGgufFamily::Qwen35Moe,
            ImportFixtureFamily::Gemma4 => NativeGgufFamily::Gemma4,
            ImportFixtureFamily::MuseGlimmer => NativeGgufFamily::MuseGlimmer,
        }
    }

    fn names(dir: &Path) -> BTreeSet<String> {
        fs::read_dir(dir)
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .collect()
    }

    fn set_mtime(path: &Path, age_secs: u64) {
        let time = std::time::SystemTime::now() - std::time::Duration::from_secs(age_secs);
        fs::OpenOptions::new()
            .write(true)
            .open(path)
            .unwrap()
            .set_times(fs::FileTimes::new().set_modified(time))
            .unwrap();
    }

    const TWO_DAYS: u64 = 2 * 24 * 3600;

    #[tokio::test]
    async fn prepare_gguf_assets_writes_no_weights() {
        let work = work_dir("assets");
        for name in IMPORT_FIXTURE_NAMES {
            let fx = write_import_fixture(name, &work.join("src").join(name));
            let ckpt =
                prepare_gguf_assets_in(&fx.main, family(&fx), &work.join("cache").join(name))
                    .await
                    .unwrap_or_else(|e| panic!("{name}: {}", e.reason));
            let dir = ckpt.asset_dir.clone();
            let entry = dir.file_name().unwrap().to_string_lossy().into_owned();
            assert!(entry.contains("-v10-"), "{name}: entry key {entry}");
            let marker = fs::read_to_string(dir.join(".complete")).unwrap();
            assert!(
                marker.starts_with("format=10\n"),
                "{name}: marker\n{marker}"
            );

            let files = names(&dir);
            let weights: Vec<&String> = files
                .iter()
                .filter(|n| n.ends_with(".safetensors"))
                .collect();
            assert!(weights.is_empty(), "{name}: weight files {weights:?}");
            for required in ["config.json", GGUF_SOURCE_FILE, ".complete"] {
                assert!(
                    files.contains(required),
                    "{name}: no {required} in {files:?}"
                );
            }

            let golden = golden_root().join(name);
            let want: BTreeSet<String> = names(&golden)
                .into_iter()
                .filter(|n| {
                    n != "fixture.json" && n != "t64.json" && !n.ends_with(".manifest.json")
                })
                .collect();
            let got: BTreeSet<String> = files
                .iter()
                .filter(|n| !n.starts_with('.') && *n != GGUF_SOURCE_FILE)
                .cloned()
                .collect();
            assert_eq!(got, want, "{name}: asset file set");
            assert_eq!(
                got.contains("tokenizer.json"),
                golden.join("tokenizer.json").is_file(),
                "{name}: tokenizer.json"
            );
            for file in &want {
                assert!(
                    fs::read(dir.join(file)).unwrap() == fs::read(golden.join(file)).unwrap(),
                    "{name}: {file} differs from the base golden"
                );
            }
            ckpt.check_asset_config()
                .unwrap_or_else(|e| panic!("{name}: {}", e.reason));
            native_gguf_unlease_in_use(&dir);
        }
        fs::remove_dir_all(&work).ok();
    }

    #[tokio::test]
    async fn gguf_source_json_has_canonical_paths_and_identity() {
        let work = work_dir("source-json");
        for name in ["muse-draft", "qwen35-dense-untied"] {
            let fx = write_import_fixture(name, &work.join("src").join(name));
            let ckpt = prepare_gguf_assets_in(&fx.main, family(&fx), &work.join("cache"))
                .await
                .unwrap_or_else(|e| panic!("{name}: {}", e.reason));
            let record = read_gguf_source_json(&ckpt.asset_dir).unwrap();
            let raw: Value =
                serde_json::from_slice(&fs::read(ckpt.asset_dir.join(GGUF_SOURCE_FILE)).unwrap())
                    .unwrap();

            let expect = |path: &Path| {
                let canonical = path.canonicalize().unwrap();
                let header = parse_gguf(&canonical).unwrap();
                file_identity(&canonical, &header, &fs::metadata(&canonical).unwrap()).unwrap()
            };
            let main = expect(&fx.main);
            assert!(main.path.is_absolute(), "{name}: main path");
            assert_eq!(record.main, vec![main.clone()], "{name}: main identity");
            assert_eq!(
                raw["main"][0].as_str(),
                main.path.to_str(),
                "{name}: main path"
            );
            assert_eq!(
                ckpt.main.identities(),
                vec![main.clone()],
                "{name}: checkpoint main identity"
            );
            match &fx.companion {
                Some(companion) => {
                    let companion = expect(companion);
                    assert_eq!(
                        record.companion.as_ref(),
                        Some(&companion),
                        "{name}: companion identity"
                    );
                    assert_eq!(
                        raw["companion"].as_str(),
                        companion.path.to_str(),
                        "{name}: companion path"
                    );
                    assert!(raw["companion_identity"].is_object(), "{name}");
                }
                None => {
                    assert!(record.companion.is_none(), "{name}: companion");
                    assert!(raw["companion"].is_null(), "{name}: companion");
                    assert!(raw["companion_identity"].is_null(), "{name}");
                }
            }
            native_gguf_unlease_in_use(&ckpt.asset_dir);
        }
        fs::remove_dir_all(&work).ok();
    }

    #[tokio::test]
    async fn concurrent_prepare_assets_publish_one_entry() {
        let work = work_dir("concurrent");
        let fx = write_import_fixture("qwen35-dense-untied", &work.join("src"));
        let cache = work.join("cache");
        let (left, right) = tokio::join!(
            prepare_gguf_assets_in(&fx.main, NativeGgufFamily::Qwen35, &cache),
            prepare_gguf_assets_in(&fx.main, NativeGgufFamily::Qwen35, &cache)
        );
        let (left, right) = (left.unwrap(), right.unwrap());
        assert_eq!(left.asset_dir, right.asset_dir);
        assert!(left.asset_dir.join(".complete").is_file());
        assert!(left.asset_dir.join(GGUF_SOURCE_FILE).is_file());
        let entries = names(&cache);
        let dirs: Vec<&String> = entries
            .iter()
            .filter(|n| !n.starts_with('.') && cache.join(n).is_dir())
            .collect();
        assert_eq!(dirs.len(), 1, "published entries {dirs:?}");
        assert!(
            !entries.iter().any(|n| n.contains(".staging-")),
            "staging survived publication: {entries:?}"
        );
        native_gguf_unlease_in_use(&left.asset_dir);
        native_gguf_unlease_in_use(&right.asset_dir);
        fs::remove_dir_all(&work).ok();
    }

    // The std Mutex guard is held across awaits on purpose: it serializes
    // sidecar and sweep tests whose try-lock outcomes are timing-dependent.
    #[allow(clippy::await_holding_lock)]
    #[cfg(unix)]
    #[tokio::test]
    async fn assets_lease_blocks_sweep() {
        let _env_guard = crate::utils::gguf::sweep_env_lock().lock().unwrap();
        let work = work_dir("lease");
        let fx = write_import_fixture("qwen35-dense-untied", &work.join("src"));
        let cache = work.join("cache");
        let ckpt = prepare_gguf_assets_in(&fx.main, NativeGgufFamily::Qwen35, &cache)
            .await
            .unwrap();
        let dir = ckpt.asset_dir.clone();
        assert!(ckpt.leased);
        // Source changed and the marker aged: stale unless leased.
        set_mtime(&fx.main, 3600);
        set_mtime(&dir.join(".complete"), TWO_DAYS);
        sweep_native_gguf_cache(&cache, "unrelated-key");
        assert!(dir.is_dir(), "the sweep removed a leased asset entry");
        native_gguf_unlease_in_use(&dir);
        assert!(
            sweep_until_removed(&cache, "unrelated-key", &[&dir]),
            "the stale entry survived without its lease"
        );
        fs::remove_dir_all(&work).ok();
    }

    #[allow(clippy::await_holding_lock)]
    #[cfg(unix)]
    #[tokio::test]
    async fn sweep_removes_v9_and_keeps_v10_after_cutover() {
        let _env_guard = crate::utils::gguf::sweep_env_lock().lock().unwrap();
        let work = work_dir("formats");
        let fx = write_import_fixture("qwen35-dense-untied", &work.join("src"));
        let cache = work.join("cache");
        let ckpt = prepare_gguf_assets_in(&fx.main, NativeGgufFamily::Qwen35, &cache)
            .await
            .unwrap();
        let marker = fs::read_to_string(ckpt.asset_dir.join(".complete")).unwrap();
        assert!(marker.starts_with("format=10\n"), "{marker}");
        let entry = |format: u32| {
            let dir = cache.join(format!(
                "aged-1-1-v{format}-{}-{}",
                "a".repeat(64),
                "b".repeat(64)
            ));
            fs::create_dir_all(&dir).unwrap();
            fs::write(dir.join("config.json"), "{}").unwrap();
            let path = dir.join(".complete");
            fs::write(
                &path,
                marker.replacen("format=10\n", &format!("format={format}\n"), 1),
            )
            .unwrap();
            set_mtime(&path, TWO_DAYS);
            dir
        };
        let (v8, v9, v10) = (entry(8), entry(9), entry(10));
        sweep_until_removed(&cache, "unrelated-key", &[&v8, &v9]);
        assert!(!v8.exists(), "an aged v8 entry must be swept (control)");
        assert!(
            !v9.exists(),
            "an aged v9 entry (special USER_DEFINED tokenizer) must be swept"
        );
        assert!(v10.is_dir(), "a healthy aged v10 asset entry must survive");
        native_gguf_unlease_in_use(&ckpt.asset_dir);
        fs::remove_dir_all(&work).ok();
    }

    enum Want {
        Gguf,
        Dir,
        Err(&'static str),
    }

    async fn check(path: &Path, fam: NativeGgufFamily, cache: &Path, want: Want, label: &str) {
        let got = CheckpointSource::resolve_in(path, fam, Some(cache)).await;
        match (got, want) {
            (Ok(CheckpointSource::Dir(dir)), Want::Dir) => assert_eq!(dir, path, "{label}"),
            (Ok(CheckpointSource::Gguf(ckpt)), Want::Gguf) => {
                assert!(
                    ckpt.asset_dir.join(GGUF_SOURCE_FILE).is_file(),
                    "{label}: asset dir has no {GGUF_SOURCE_FILE}"
                );
                if path.is_dir() && path.join(GGUF_SOURCE_FILE).is_file() {
                    assert_eq!(ckpt.asset_dir, path, "{label}: asset dir");
                    assert!(!ckpt.leased, "{label}: a caller dir is not leased");
                } else {
                    assert!(ckpt.leased, "{label}: prepared entry lease");
                    native_gguf_unlease_in_use(&ckpt.asset_dir);
                }
            }
            (Err(e), Want::Err(text)) => {
                assert!(e.reason.contains(text), "{label}: {}", e.reason)
            }
            (Ok(CheckpointSource::Dir(_)), _) => panic!("{label}: resolved to Dir"),
            (Ok(CheckpointSource::Gguf(_)), _) => panic!("{label}: resolved to Gguf"),
            (Err(e), _) => panic!("{label}: {}", e.reason),
        }
    }

    #[tokio::test]
    async fn checkpoint_source_resolve_table() {
        use NativeGgufFamily::*;
        let work = work_dir("resolve");
        let cache = work.join("cache");
        let plain = work.join("plain");
        fs::create_dir_all(&plain).unwrap();
        fs::write(plain.join("config.json"), "{}").unwrap();
        let mut qwen_assets = None;
        for (name, fam, dir_scanned) in [
            ("qwen35-dense-untied", Qwen35, false),
            ("qwen35moe-3d-experts", Qwen35Moe, false),
            ("gemma4-mmproj", Gemma4, true),
            ("muse-draft", MuseGlimmer, true),
        ] {
            let src = work.join("src").join(name);
            let fx = write_import_fixture(name, &src);
            check(&fx.main, fam, &cache, Want::Gguf, &format!("{name}: .gguf")).await;
            let ckpt = prepare_gguf_assets_in(&fx.main, fam, &cache).await.unwrap();
            check(
                &ckpt.asset_dir,
                fam,
                &cache,
                Want::Gguf,
                &format!("{name}: gguf-source dir"),
            )
            .await;
            let scan = if dir_scanned { Want::Gguf } else { Want::Dir };
            check(
                &src,
                fam,
                &cache,
                scan,
                &format!("{name}: dir with one .gguf"),
            )
            .await;
            check(
                &plain,
                fam,
                &cache,
                Want::Dir,
                &format!("{name}: plain dir"),
            )
            .await;
            if fam == Qwen35 {
                qwen_assets = Some((fx.main.clone(), src.clone(), ckpt.asset_dir.clone()));
            } else {
                native_gguf_unlease_in_use(&ckpt.asset_dir);
            }
        }
        // No CLEF fixture: a non-CLEF GGUF reaching the family's header check
        // shows which branch ran.
        let (qwen_gguf, qwen_src, qwen_assets) = qwen_assets.unwrap();
        let clef = "CLEF load requires";
        check(&qwen_gguf, Clef, &cache, Want::Err(clef), "clef: .gguf").await;
        check(
            &qwen_assets,
            Clef,
            &cache,
            Want::Err(clef),
            "clef: gguf-source dir",
        )
        .await;
        check(
            &qwen_src,
            Clef,
            &cache,
            Want::Dir,
            "clef: dir with one .gguf",
        )
        .await;
        check(&plain, Clef, &cache, Want::Dir, "clef: plain dir").await;
        native_gguf_unlease_in_use(&qwen_assets);
        fs::remove_dir_all(&work).ok();
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn overlay_dir_config_wins_over_asset_config() {
        let work = work_dir("overlay-config");
        let fx = write_import_fixture("muse-draft", &work.join("src"));
        let prepared =
            prepare_gguf_assets_in(&fx.main, NativeGgufFamily::MuseGlimmer, &work.join("cache"))
                .await
                .unwrap();
        let overlay = work.join("overlay");
        fs::create_dir(&overlay).unwrap();
        fs::copy(
            prepared.asset_dir.join("config.json"),
            overlay.join("config.json"),
        )
        .unwrap();
        for entry in fs::read_dir(&prepared.asset_dir).unwrap() {
            let source = entry.unwrap().path();
            let name = source.file_name().unwrap();
            if name == "config.json" || !source.is_file() {
                continue;
            }
            std::os::unix::fs::symlink(&source, overlay.join(name)).unwrap();
        }

        // The prepared config is no longer a valid description of the import;
        // only the unchanged overlay copy agrees with the plan.
        let mut asset_config: Value =
            serde_json::from_slice(&fs::read(prepared.asset_dir.join("config.json")).unwrap())
                .unwrap();
        asset_config["quantization"]["overlay_must_win"] = json!({ "layout": "t64" });
        fs::write(
            prepared.asset_dir.join("config.json"),
            serde_json::to_vec_pretty(&asset_config).unwrap(),
        )
        .unwrap();

        let resolved = CheckpointSource::resolve_in(
            &overlay,
            NativeGgufFamily::MuseGlimmer,
            Some(&work.join("cache")),
        )
        .await
        .unwrap();
        let CheckpointSource::Gguf(ckpt) = &resolved else {
            panic!("the Muse overlay resolved to a plain directory");
        };
        assert_eq!(ckpt.asset_dir, overlay);
        assert!(!ckpt.leased, "the prepared lease stays with the caller");
        ckpt.check_asset_config().unwrap_or_else(|error| {
            panic!("the overlay config was not authoritative: {}", error.reason)
        });
        assert!(
            ckpt.preload_input(true).companion.is_some(),
            "the overlay lost the DFlash companion recorded by gguf-source.json"
        );
        native_gguf_unlease_in_use(&prepared.asset_dir);
        fs::remove_dir_all(&work).ok();
    }

    #[tokio::test]
    async fn checkpoint_identity_matches_prepare() {
        let work = work_dir("identity");
        let fx = write_import_fixture("muse-draft", &work.join("src"));
        let ckpt =
            prepare_gguf_assets_in(&fx.main, NativeGgufFamily::MuseGlimmer, &work.join("cache"))
                .await
                .unwrap();
        let identity = |path: &Path| {
            let canonical = path.canonicalize().unwrap();
            let header = parse_gguf(&canonical).unwrap();
            file_identity(&canonical, &header, &fs::metadata(&canonical).unwrap()).unwrap()
        };
        let main = identity(&fx.main);
        let companion = identity(fx.companion.as_ref().unwrap());
        assert_eq!(ckpt.main.identities(), vec![main.clone()]);
        assert_eq!(ckpt.companion.as_ref().map(|c| &c.2), Some(&companion));
        let input = ckpt.preload_input(true);
        assert_eq!(input.main.parts[0].2, main, "preload main identity");
        assert_eq!(
            input.companion.as_ref().map(|c| &c.2),
            Some(&companion),
            "preload companion identity"
        );
        // A later change must not leak into the snapshot taken at prepare.
        set_mtime(&fx.main, 3600);
        assert_ne!(identity(&fx.main), main, "mtime change kept the identity");
        let input = ckpt.preload_input(true);
        assert_eq!(
            input.main.parts[0].2, main,
            "preload_input re-read the source"
        );
        native_gguf_unlease_in_use(&ckpt.asset_dir);
        fs::remove_dir_all(&work).ok();
    }

    #[tokio::test]
    async fn split_gguf_loads_like_one_file() {
        use crate::models::qwen3_5::load_plan::checkpoint_weight_bytes;
        use crate::utils::gguf_import::{GgufPreload, gate::manifest};
        use crate::utils::gguf_test_fixtures::split_import_fixture;
        let work = work_dir("split-load");
        for (name, family) in [
            ("qwen35-dense-untied", NativeGgufFamily::Qwen35),
            ("qwen35moe-3d-experts", NativeGgufFamily::Qwen35Moe),
        ] {
            let one = write_import_fixture(name, &work.join(name).join("one"));
            let split_dir = work.join(name).join("split");
            let parts = split_import_fixture(&one.main, &split_dir, "model", 3);

            let load = |source: &CheckpointSource| {
                let CheckpointSource::Gguf(ckpt) = source else {
                    panic!("{name}: not a GGUF checkpoint");
                };
                let input = ckpt.preload_input(false);
                let preload = GgufPreload::load(&input)
                    .unwrap_or_else(|e| panic!("{name}: preload: {}", e.reason));
                (manifest(&preload.main), input.identity().files.len())
            };
            let single =
                CheckpointSource::resolve_in(&one.main, family, Some(&work.join(name).join("c1")))
                    .await
                    .unwrap_or_else(|e| panic!("{name}: one file: {}", e.reason));
            let split =
                CheckpointSource::resolve_in(&parts[0], family, Some(&work.join(name).join("c2")))
                    .await
                    .unwrap_or_else(|e| panic!("{name}: split: {}", e.reason));
            let (want, one_files) = load(&single);
            let (got, files) = load(&split);
            assert_eq!(one_files, 1, "{name}");
            assert_eq!(files, 3, "{name}: identity covers every part");
            assert_eq!(
                got, want,
                "{name}: split load differs from the one-file load"
            );
            assert_eq!(
                checkpoint_weight_bytes(&split).unwrap(),
                parts
                    .iter()
                    .map(|p| fs::metadata(p).unwrap().len())
                    .sum::<u64>(),
                "{name}: checkpoint bytes"
            );

            let record = read_gguf_source_json(split.asset_dir()).unwrap();
            assert_eq!(record.main.len(), 3, "{name}: gguf-source.json parts");
            for (recorded, part) in record.main.iter().zip(&parts) {
                assert_eq!(recorded.path, part.canonicalize().unwrap(), "{name}");
            }
            let again = CheckpointSource::resolve_in(split.asset_dir(), family, None)
                .await
                .unwrap_or_else(|e| panic!("{name}: from_asset_dir: {}", e.reason));
            let (again, files) = load(&again);
            assert_eq!(files, 3, "{name}: from_asset_dir parts");
            assert_eq!(again, want, "{name}: from_asset_dir load");
            single.release_lease();
            split.release_lease();
        }
        fs::remove_dir_all(&work).ok();
    }

    #[tokio::test]
    async fn clairic_gguf_preload_preserves_fp32_rms_norm_weights() {
        use crate::utils::gguf_import::GgufPreload;

        let work = work_dir("clairic-fp32-norms");
        let fx = write_import_fixture("qwen35-dense-untied", &work.join("src"));
        let source = CheckpointSource::resolve_in(
            &fx.main,
            NativeGgufFamily::Qwen35,
            Some(&work.join("cache")),
        )
        .await
        .expect("resolve qwen35 GGUF");
        let CheckpointSource::Gguf(ckpt) = &source else {
            panic!("expected GGUF checkpoint");
        };

        // Standard preload downcasts dense F32 norm weights to BFloat16.
        let std_preload = GgufPreload::load(&ckpt.preload_input(false)).expect("std preload");
        // Clairic preload preserves original F32 norm weights without BF16 rounding.
        let clairic_preload =
            GgufPreload::load(&ckpt.preload_input_with_preserved_norms(false, true))
                .expect("clairic preload");

        let norm_keys: Vec<&String> = clairic_preload
            .main
            .keys()
            .filter(|k| is_clairic_fp32_norm_hf_key(k))
            .collect();
        assert!(
            !norm_keys.is_empty(),
            "qwen35-dense-untied fixture must have RMSNorm keys"
        );
        for key in norm_keys {
            assert_eq!(
                clairic_preload.main[key].dtype().unwrap(),
                DType::Float32,
                "{key} must stay Float32 under Clairic GGUF preload"
            );
            assert_eq!(
                std_preload.main[key].dtype().unwrap(),
                DType::BFloat16,
                "{key} stays BFloat16 under standard Qwen3.5 preload"
            );
        }

        source.release_lease();
        fs::remove_dir_all(&work).ok();
    }

    #[tokio::test]
    async fn qwen3_and_qwen3_moe_prepared_overlay_validates_layer_count_and_tying() {
        use crate::utils::gguf::{GgufMetaValue, GgufTensorType};
        use crate::utils::gguf_test_fixtures::{build_minimal_gguf, fixture_payload};

        let work = work_dir("qwen3-overlay-validate");
        let cache = work.join("cache");

        let write_two_layer_gguf = |path: &Path, family: NativeGgufFamily, has_output: bool| {
            let (arch, extra_meta): (&str, Vec<(&str, GgufMetaValue)>) = match family {
                NativeGgufFamily::Qwen3 => (
                    "qwen3",
                    vec![
                        ("qwen3.vocab_size", GgufMetaValue::Uint32(64)),
                        ("qwen3.embedding_length", GgufMetaValue::Uint32(256)),
                        ("qwen3.block_count", GgufMetaValue::Uint32(2)),
                        ("qwen3.feed_forward_length", GgufMetaValue::Uint32(512)),
                        ("qwen3.attention.head_count", GgufMetaValue::Uint32(4)),
                        ("qwen3.attention.head_count_kv", GgufMetaValue::Uint32(2)),
                        ("qwen3.attention.key_length", GgufMetaValue::Uint32(128)),
                        ("qwen3.context_length", GgufMetaValue::Uint32(4096)),
                        (
                            "qwen3.attention.layer_norm_rms_epsilon",
                            GgufMetaValue::Float32(1e-6),
                        ),
                        ("qwen3.rope.freq_base", GgufMetaValue::Float32(1_000_000.0)),
                    ],
                ),
                NativeGgufFamily::Qwen3Moe => (
                    "qwen3moe",
                    vec![
                        ("qwen3moe.vocab_size", GgufMetaValue::Uint32(64)),
                        ("qwen3moe.embedding_length", GgufMetaValue::Uint32(256)),
                        ("qwen3moe.block_count", GgufMetaValue::Uint32(2)),
                        ("qwen3moe.attention.head_count", GgufMetaValue::Uint32(4)),
                        ("qwen3moe.attention.head_count_kv", GgufMetaValue::Uint32(2)),
                        ("qwen3moe.attention.key_length", GgufMetaValue::Uint32(128)),
                        ("qwen3moe.context_length", GgufMetaValue::Uint32(4096)),
                        ("qwen3moe.expert_count", GgufMetaValue::Uint32(4)),
                        ("qwen3moe.expert_used_count", GgufMetaValue::Uint32(2)),
                        (
                            "qwen3moe.expert_feed_forward_length",
                            GgufMetaValue::Uint32(256),
                        ),
                        (
                            "qwen3moe.attention.layer_norm_rms_epsilon",
                            GgufMetaValue::Float32(1e-6),
                        ),
                        (
                            "qwen3moe.rope.freq_base",
                            GgufMetaValue::Float32(1_000_000.0),
                        ),
                    ],
                ),
                other => panic!("unexpected family {other:?}"),
            };
            let mut metadata = vec![("general.architecture", GgufMetaValue::String(arch.into()))];
            metadata.extend(extra_meta);
            let t_emb = fixture_payload(GgufTensorType::Q4K, 256 * 64, 1);
            let t_norm = fixture_payload(GgufTensorType::F32, 256, 2);
            let t_q0 = fixture_payload(GgufTensorType::Q4K, 256 * 512, 3);
            let t_q1 = fixture_payload(GgufTensorType::Q4K, 256 * 512, 4);
            let t_out = fixture_payload(GgufTensorType::Q6K, 256 * 64, 5);
            let mut tensors: Vec<(&str, &[u64], GgufTensorType, &[u8])> = vec![
                ("token_embd.weight", &[256, 64], GgufTensorType::Q4K, &t_emb),
                ("output_norm.weight", &[256], GgufTensorType::F32, &t_norm),
                (
                    "blk.0.attn_q.weight",
                    &[256, 512],
                    GgufTensorType::Q4K,
                    &t_q0,
                ),
                (
                    "blk.1.attn_q.weight",
                    &[256, 512],
                    GgufTensorType::Q4K,
                    &t_q1,
                ),
            ];
            if has_output {
                tensors.push(("output.weight", &[256, 64], GgufTensorType::Q6K, &t_out));
            }
            fs::create_dir_all(path.parent().unwrap()).unwrap();
            fs::write(path, build_minimal_gguf(&metadata, &tensors)).unwrap();
        };

        for (label, family, block_count_key, has_output) in [
            (
                "qwen3-untied",
                NativeGgufFamily::Qwen3,
                "qwen3.block_count",
                true,
            ),
            (
                "qwen3-tied",
                NativeGgufFamily::Qwen3,
                "qwen3.block_count",
                false,
            ),
            (
                "qwen3moe-untied",
                NativeGgufFamily::Qwen3Moe,
                "qwen3moe.block_count",
                true,
            ),
            (
                "qwen3moe-tied",
                NativeGgufFamily::Qwen3Moe,
                "qwen3moe.block_count",
                false,
            ),
        ] {
            let gguf_path = work.join("src").join(label).join("model.gguf");
            write_two_layer_gguf(&gguf_path, family, has_output);
            let prepared = prepare_gguf_assets_in(&gguf_path, family, &cache)
                .await
                .unwrap_or_else(|e| panic!("{label}: prepare failed: {}", e.reason));
            assert!(
                !prepared.plans.0.tiled_prefixes.is_empty(),
                "{label}: expected tiled prefixes in fixture"
            );

            // Host overlay directory carrying `gguf-source.json` and an edited
            // copy of `config.json` with identical `t64` markers.
            let overlay = work.join("overlay").join(label);
            fs::create_dir_all(&overlay).unwrap();
            fs::copy(
                prepared.asset_dir.join(GGUF_SOURCE_FILE),
                overlay.join(GGUF_SOURCE_FILE),
            )
            .unwrap();
            let base_config: Value =
                serde_json::from_slice(&fs::read(prepared.asset_dir.join("config.json")).unwrap())
                    .unwrap();
            let overlay_cfg_path = overlay.join("config.json");
            let write_overlay_cfg = |cfg: &Value| {
                fs::write(&overlay_cfg_path, serde_json::to_vec_pretty(cfg).unwrap()).unwrap();
            };

            // 1. Overwrite ONLY `num_hidden_layers` from 2 to 1 -> must fail closed.
            let mut stale_layers = base_config.clone();
            stale_layers["num_hidden_layers"] = json!(1);
            write_overlay_cfg(&stale_layers);
            let reopened = CheckpointSource::resolve_in(&overlay, family, Some(&cache))
                .await
                .unwrap_or_else(|e| panic!("{label}: reopen stale layers: {}", e.reason));
            let CheckpointSource::Gguf(ckpt) = &reopened else {
                panic!("{label}: overlay resolved to Dir");
            };
            assert_eq!(ckpt.asset_dir, overlay);
            let err = ckpt.check_asset_config().expect_err(&format!(
                "{label}: stale overlay num_hidden_layers must fail"
            ));
            assert!(
                err.reason.contains(block_count_key) && err.reason.contains("(2)"),
                "{label}: unexpected layer mismatch error: {}",
                err.reason
            );

            // 2. Restore `num_hidden_layers: 2`, flip ONLY `tie_word_embeddings`
            //    to conflict with `output.weight` -> must fail closed.
            let mut bad_tie = base_config.clone();
            let gguf_tied = !has_output;
            bad_tie["tie_word_embeddings"] = json!(!gguf_tied);
            write_overlay_cfg(&bad_tie);
            let reopened = CheckpointSource::resolve_in(&overlay, family, Some(&cache))
                .await
                .unwrap_or_else(|e| panic!("{label}: reopen conflicting tie: {}", e.reason));
            let CheckpointSource::Gguf(ckpt) = &reopened else {
                panic!("{label}: overlay resolved to Dir");
            };
            let err = ckpt.check_asset_config().expect_err(&format!(
                "{label}: conflicting overlay tie_word_embeddings must fail"
            ));
            assert!(
                err.reason.contains("tie_word_embeddings") && err.reason.contains("output.weight"),
                "{label}: unexpected tying mismatch error: {}",
                err.reason
            );

            if !has_output {
                // Omitting `tie_word_embeddings` (defaults to false) on a tied
                // GGUF must also fail closed in an overlay.
                let mut omitted_tie = base_config.clone();
                omitted_tie
                    .as_object_mut()
                    .unwrap()
                    .remove("tie_word_embeddings");
                write_overlay_cfg(&omitted_tie);
                let reopened = CheckpointSource::resolve_in(&overlay, family, Some(&cache))
                    .await
                    .unwrap_or_else(|e| panic!("{label}: reopen omitted tie: {}", e.reason));
                let CheckpointSource::Gguf(ckpt) = &reopened else {
                    panic!("{label}: overlay resolved to Dir");
                };
                let err = ckpt.check_asset_config().expect_err(&format!(
                    "{label}: omitted overlay tie_word_embeddings on tied GGUF must fail"
                ));
                assert!(
                    err.reason.contains("tie_word_embeddings")
                        && err.reason.contains("output.weight"),
                    "{label}: unexpected omitted tie error: {}",
                    err.reason
                );
            }

            // 3. Restore matching overlay `config.json` -> must pass.
            write_overlay_cfg(&base_config);
            let reopened = CheckpointSource::resolve_in(&overlay, family, Some(&cache))
                .await
                .unwrap_or_else(|e| panic!("{label}: reopen restored: {}", e.reason));
            let CheckpointSource::Gguf(ckpt) = &reopened else {
                panic!("{label}: overlay resolved to Dir");
            };
            ckpt.check_asset_config().unwrap_or_else(|e| {
                panic!("{label}: matching overlay config must pass: {}", e.reason)
            });

            native_gguf_unlease_in_use(&prepared.asset_dir);
        }

        fs::remove_dir_all(&work).ok();
    }
}
