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
    GgufFile, NativeGgufFamily, native_gguf_unlease_in_use, parse_gguf,
    prepare_gguf_assets_in_with_options, prepare_gguf_assets_with_options,
    resolve_gemma4_gguf_source, resolve_inkling2_gguf_source,
    resolve_muse_glimmer_gguf_source_with_companion, resolve_qwen3_gguf_source,
    resolve_qwen3_moe_gguf_source, source_file_identity_digest,
};
use crate::utils::gguf_import::{PreloadInput, PreloadMain};
use crate::utils::gguf_plan::{
    ImportOptions, ImportPlan, OutputRole, annotate_gguf_header, plan_gguf_import,
    validate_qwen3_supplied_config,
};
use crate::utils::gguf_source::{GgufFileIdentity, file_identity, merge_split_headers};

pub const GGUF_SOURCE_FILE: &str = "gguf-source.json";

/// Canonical path, the header parsed once, and the identity it was parsed under.
pub type GgufSourceFile = (PathBuf, Arc<GgufFile>, GgufFileIdentity);

/// The main GGUF: every part (each with its own header) and the one header
/// the plan reads (Splash `GgufFile` over all parts).
#[derive(Clone)]
pub struct GgufMain {
    pub parts: Vec<GgufSourceFile>,
    pub header: Arc<GgufFile>,
}

impl GgufMain {
    /// Part 1's canonical path.
    pub fn path(&self) -> &Path {
        &self.parts[0].0
    }

    pub fn identities(&self) -> Vec<GgufFileIdentity> {
        self.parts.iter().map(|(_, _, id)| id.clone()).collect()
    }
}

pub enum CheckpointSource {
    Dir(PathBuf),
    Gguf(Box<GgufCheckpoint>),
}

pub struct GgufCheckpoint {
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
    pub async fn resolve(path: &Path, family: NativeGgufFamily) -> Result<Self> {
        Self::resolve_in_with_vision_options(path, family, None, None, false).await
    }

    #[allow(dead_code)]
    pub async fn resolve_with_mmproj(
        path: &Path,
        family: NativeGgufFamily,
        mmproj_path: Option<&Path>,
    ) -> Result<Self> {
        Self::resolve_in_with_vision_options(path, family, None, mmproj_path, false).await
    }

    pub async fn resolve_with_vision_options(
        path: &Path,
        family: NativeGgufFamily,
        mmproj_path: Option<&Path>,
        disable_vision: bool,
    ) -> Result<Self> {
        Self::resolve_in_with_vision_options(path, family, None, mmproj_path, disable_vision).await
    }

    pub async fn resolve_with_companion_draft(
        path: &Path,
        family: NativeGgufFamily,
        load_companion_draft: bool,
    ) -> Result<Self> {
        Self::resolve_in_with_companion_draft(path, family, None, load_companion_draft).await
    }

    /// `cache_root` None = the default asset root.
    #[cfg(any(test, feature = "test-hooks"))]
    pub async fn resolve_in(
        path: &Path,
        family: NativeGgufFamily,
        cache_root: Option<&Path>,
    ) -> Result<Self> {
        Self::resolve_in_with_options(path, family, cache_root, None, false, true).await
    }

    /// `cache_root` None = the default asset root.
    pub async fn resolve_in_with_vision_options(
        path: &Path,
        family: NativeGgufFamily,
        cache_root: Option<&Path>,
        mmproj_path: Option<&Path>,
        disable_vision: bool,
    ) -> Result<Self> {
        Self::resolve_in_with_options(path, family, cache_root, mmproj_path, disable_vision, true)
            .await
    }

    /// Like [`Self::resolve_in`], with explicit control over whether a
    /// Muse-Glimmer companion DFlash GGUF is discovered, validated, and
    /// attached (`load_companion_draft == false` skips companion discovery and
    /// prepares a target-only asset entry).
    pub async fn resolve_in_with_companion_draft(
        path: &Path,
        family: NativeGgufFamily,
        cache_root: Option<&Path>,
        load_companion_draft: bool,
    ) -> Result<Self> {
        Self::resolve_in_with_options(path, family, cache_root, None, false, load_companion_draft)
            .await
    }

    async fn resolve_in_with_options(
        path: &Path,
        family: NativeGgufFamily,
        cache_root: Option<&Path>,
        mmproj_path: Option<&Path>,
        disable_vision: bool,
        load_companion_draft: bool,
    ) -> Result<Self> {
        if disable_vision && mmproj_path.is_some() {
            return Err(Error::from_reason(
                "Cannot set both disableVision=true and mmprojPath",
            ));
        }
        if path.is_dir() && path.join(GGUF_SOURCE_FILE).is_file() {
            return Ok(Self::Gguf(Box::new(GgufCheckpoint::from_asset_dir(
                path,
                family,
                disable_vision,
                load_companion_draft,
            )?)));
        }
        let gguf = match family {
            NativeGgufFamily::Qwen35 | NativeGgufFamily::Qwen35Moe | NativeGgufFamily::Clef => {
                is_gguf_file(path).then(|| path.to_path_buf())
            }
            NativeGgufFamily::Qwen3 => resolve_qwen3_gguf_source(path)?,
            NativeGgufFamily::Qwen3Moe => resolve_qwen3_moe_gguf_source(path)?,
            NativeGgufFamily::Gemma4 => resolve_gemma4_gguf_source(path)?,
            NativeGgufFamily::MuseGlimmer => {
                resolve_muse_glimmer_gguf_source_with_companion(path, load_companion_draft)?
            }
            NativeGgufFamily::Inkling2 => resolve_inkling2_gguf_source(path)?,
        };
        let Some(gguf) = gguf else {
            return Ok(Self::Dir(path.to_path_buf()));
        };
        let checkpoint = match cache_root {
            Some(root) => {
                prepare_gguf_assets_in_with_options(
                    &gguf,
                    family,
                    root,
                    mmproj_path,
                    disable_vision,
                    load_companion_draft,
                )
                .await?
            }
            None => {
                prepare_gguf_assets_with_options(
                    &gguf,
                    family,
                    mmproj_path,
                    disable_vision,
                    load_companion_draft,
                )
                .await?
            }
        };
        Ok(Self::Gguf(Box::new(checkpoint)))
    }

    pub fn asset_dir(&self) -> &Path {
        match self {
            Self::Dir(dir) => dir,
            Self::Gguf(checkpoint) => &checkpoint.asset_dir,
        }
    }

    pub fn release_lease(&self) {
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
pub fn refuse_scaled_gguf_rope(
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
pub fn is_clairic_fp32_norm_hf_key(key: &str) -> bool {
    key.ends_with(".norm.weight")
        || key.ends_with(".input_layernorm.weight")
        || key.ends_with(".post_attention_layernorm.weight")
        || key.ends_with(".self_attn.q_norm.weight")
        || key.ends_with(".self_attn.k_norm.weight")
}

impl GgufCheckpoint {
    pub fn preload_input(&self, load_companion: bool) -> PreloadInput {
        self.preload_input_with_preserved_norms(load_companion, false)
    }

    /// Build a [`PreloadInput`], optionally preserving original FP32 RMSNorm
    /// weights (e.g. for Clairic's `PreciseF32` RMSNorm) so the BF16 dtype pass
    /// does not round them before persistence installs them.
    pub fn preload_input_with_preserved_norms(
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
    pub fn check_asset_config(&self) -> Result<()> {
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
    /// refuse if either changed since prepare. When `load_companion_draft` is
    /// `false` for `NativeGgufFamily::MuseGlimmer`, skip reopening/planning any
    /// recorded DFlash companion so disabled drafts never fail on a missing or
    /// changed companion file.
    fn from_asset_dir(
        dir: &Path,
        family: NativeGgufFamily,
        disable_vision: bool,
        load_companion_draft: bool,
    ) -> Result<Self> {
        let record = read_gguf_source_json(dir)?;
        let main = open_gguf_main_with(&record.main, open_recorded)?;
        family.check_main_header(&main.header, main.path())?;
        let mut companion = if disable_vision
            || (family == NativeGgufFamily::MuseGlimmer && !load_companion_draft)
        {
            None
        } else {
            match record.companion.as_ref().map(open_recorded).transpose() {
                Ok(c) => c,
                Err(err) if family == NativeGgufFamily::Inkling2 => {
                    tracing::warn!(
                        "Inkling2: failed to reopen recorded vision projector companion ({err}); continuing in text-only mode"
                    );
                    None
                }
                Err(err) => return Err(err),
            }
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
pub fn native_import_plans(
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
pub fn open_gguf_main(paths: &[PathBuf]) -> Result<GgufMain> {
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

pub struct GgufSourceRecord {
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

pub fn read_gguf_source_json(dir: &Path) -> Result<GgufSourceRecord> {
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
pub fn t64_prefixes(config: &Value) -> BTreeSet<String> {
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
