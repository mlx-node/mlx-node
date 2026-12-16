//! Weight loading, key remapping, quantization handling, and Fish DAC weight-norm folding.

use std::collections::HashMap;
use std::ffi::CString;
use std::fs::File;
use std::path::{Path, PathBuf};

use napi::{Error, Result};
use serde::Deserialize;

use crate::{
    array::{DType, MxArray},
    engine::persistence::load_all_safetensors,
    nn::{Embedding, LayerNorm, Linear, RMSNorm},
    utils::{
        foreign_weights::{
            load_pytorch_checkpoint_filtered, load_pytorch_checkpoint_filtered_from_file,
        },
        safetensors::{SafeTensorsFile, load_safetensors_lazy},
    },
};

#[derive(Clone, Debug, Deserialize)]
pub struct QuantSpec {
    pub group_size: i32,
    pub bits: i32,
    #[serde(default = "default_affine_mode")]
    pub mode: String,
}

fn default_affine_mode() -> String {
    "affine".to_string()
}

impl QuantSpec {
    pub fn validate(&self) -> Result<()> {
        if self.group_size <= 0
            || !matches!(self.bits, 2 | 3 | 4 | 5 | 6 | 8)
            || !matches!(self.mode.as_str(), "affine" | "mxfp4" | "mxfp8")
        {
            return Err(Error::from_reason(format!(
                "Unsupported Fish S2-Pro quantization geometry: group_size={}, bits={}, mode={}",
                self.group_size, self.bits, self.mode
            )));
        }
        Ok(())
    }
}

/// Resolved global + per-layer quantization specifications parsed from `config.json`.
#[derive(Clone, Debug, Default)]
pub struct QuantConfig {
    pub default: Option<QuantSpec>,
    pub overrides: HashMap<String, Option<QuantSpec>>,
}

impl QuantConfig {
    pub fn from_config_value(value: Option<&serde_json::Value>) -> Result<Self> {
        let Some(value) = value.filter(|v| !v.is_null()) else {
            return Ok(Self::default());
        };
        let obj = value.as_object().ok_or_else(|| {
            Error::from_reason("Fish S2-Pro config.quantization must be a JSON object")
        })?;
        let default = if obj.contains_key("group_size") || obj.contains_key("bits") {
            let group_size = obj
                .get("group_size")
                .and_then(|v| v.as_i64())
                .ok_or_else(|| Error::from_reason("quantization.group_size must be an integer"))?;
            let bits = obj
                .get("bits")
                .and_then(|v| v.as_i64())
                .ok_or_else(|| Error::from_reason("quantization.bits must be an integer"))?;
            let mode = obj
                .get("mode")
                .and_then(|v| v.as_str())
                .unwrap_or("affine")
                .to_string();
            let spec = QuantSpec {
                group_size: i32::try_from(group_size)
                    .map_err(|_| Error::from_reason("quantization.group_size out of range"))?,
                bits: i32::try_from(bits)
                    .map_err(|_| Error::from_reason("quantization.bits out of range"))?,
                mode,
            };
            spec.validate()?;
            Some(spec)
        } else {
            None
        };

        let mut overrides = HashMap::new();
        for (k, v) in obj {
            if matches!(k.as_str(), "group_size" | "bits" | "mode") {
                continue;
            }
            let canonical = canonicalize_lm_prefix(k);
            if v.as_bool() == Some(false) || v.is_null() {
                overrides.insert(canonical, None);
            } else if let Some(sub) = v.as_object() {
                let group_size = sub
                    .get("group_size")
                    .and_then(|x| x.as_i64())
                    .or_else(|| default.as_ref().map(|d| i64::from(d.group_size)))
                    .ok_or_else(|| {
                        Error::from_reason(format!("quantization.{k}.group_size missing"))
                    })?;
                let bits = sub
                    .get("bits")
                    .and_then(|x| x.as_i64())
                    .or_else(|| default.as_ref().map(|d| i64::from(d.bits)))
                    .ok_or_else(|| Error::from_reason(format!("quantization.{k}.bits missing")))?;
                let mode = sub
                    .get("mode")
                    .and_then(|x| x.as_str())
                    .or_else(|| default.as_ref().map(|d| d.mode.as_str()))
                    .unwrap_or("affine")
                    .to_string();
                let spec = QuantSpec {
                    group_size: i32::try_from(group_size).map_err(|_| {
                        Error::from_reason(format!("quantization.{k}.group_size out of range"))
                    })?,
                    bits: i32::try_from(bits).map_err(|_| {
                        Error::from_reason(format!("quantization.{k}.bits out of range"))
                    })?,
                    mode,
                };
                spec.validate()?;
                overrides.insert(canonical, Some(spec));
            }
        }
        Ok(Self { default, overrides })
    }

    pub fn spec_for(&self, canonical_prefix: &str) -> Option<&QuantSpec> {
        if let Some(entry) = self.overrides.get(canonical_prefix) {
            return entry.as_ref();
        }
        self.default.as_ref()
    }
}

/// Normalize both HF (`text_model.model.*`, `audio_decoder.*`) and MLX-sanitized
/// (`model.*`, `model.fast_*`) prefix/key names into canonical DualAR names:
/// - `embeddings.*`
/// - `codebook_embeddings.*`
/// - `layers.{i}.*`
/// - `norm.*`
/// - `output.*`
/// - `fast_project_in.*`
/// - `fast_embeddings.*`
/// - `fast_layers.{i}.*`
/// - `fast_norm.*`
/// - `fast_output.*`
pub fn canonicalize_lm_key(raw: &str) -> Option<String> {
    if let Some(rest) = raw.strip_prefix("model.") {
        return Some(rest.to_string());
    }
    if let Some(rest) = raw.strip_prefix("text_model.model.") {
        return Some(rest.to_string());
    }
    if let Some(rest) = raw.strip_prefix("audio_decoder.") {
        if rest.starts_with("codebook_embeddings.") || rest == "codebook_embeddings" {
            return Some(rest.to_string());
        }
        return Some(format!("fast_{rest}"));
    }
    // Already canonical (e.g. direct/synthetic checkpoints).
    if raw.starts_with("embeddings.")
        || raw.starts_with("codebook_embeddings.")
        || raw.starts_with("layers.")
        || raw.starts_with("norm.")
        || raw.starts_with("output.")
        || raw.starts_with("fast_")
    {
        return Some(raw.to_string());
    }
    None
}

fn canonicalize_lm_prefix(raw: &str) -> String {
    if let Some(rest) = raw.strip_prefix("model.") {
        return rest.to_string();
    }
    if let Some(rest) = raw.strip_prefix("text_model.model.") {
        return rest.to_string();
    }
    if let Some(rest) = raw.strip_prefix("audio_decoder.") {
        if rest == "codebook_embeddings" || rest.starts_with("codebook_embeddings.") {
            return rest.to_string();
        }
        return format!("fast_{rest}");
    }
    raw.to_string()
}

/// Normalized DualAR safetensors weight store supporting dense and quantized layers.
pub struct LmWeights {
    pub tensors: HashMap<String, MxArray>,
    pub quant: QuantConfig,
}

impl LmWeights {
    pub fn load(dir: &Path, quant_value: Option<&serde_json::Value>) -> Result<Self> {
        let quant = QuantConfig::from_config_value(quant_value)?;
        let raw = load_all_safetensors(dir, false)?;
        Self::from_raw(raw, quant)
    }

    pub fn from_raw(raw: HashMap<String, MxArray>, quant: QuantConfig) -> Result<Self> {
        let mut tensors = HashMap::with_capacity(raw.len());
        for (key, array) in raw {
            if let Some(canon) = canonicalize_lm_key(&key) {
                tensors.insert(canon, array);
            }
        }
        if tensors.is_empty() {
            return Err(Error::from_reason(
                "Fish S2-Pro checkpoint contains no recognizable DualAR weights",
            ));
        }
        // Support legacy split wq/wk/wv weights by fusing into wqkv.
        let mut split_prefixes = Vec::new();
        for key in tensors.keys() {
            if let Some(prefix) = key.strip_suffix(".wq.weight") {
                split_prefixes.push(prefix.to_string());
            }
        }
        for prefix in split_prefixes {
            let wq_k = format!("{prefix}.wq.weight");
            let wk_k = format!("{prefix}.wk.weight");
            let wv_k = format!("{prefix}.wv.weight");
            let wqkv_k = format!("{prefix}.wqkv.weight");
            if !tensors.contains_key(&wqkv_k)
                && tensors.contains_key(&wk_k)
                && tensors.contains_key(&wv_k)
                && let (Some(wq), Some(wk), Some(wv)) = (
                    tensors.remove(&wq_k),
                    tensors.remove(&wk_k),
                    tensors.remove(&wv_k),
                )
            {
                let wqkv = MxArray::concatenate_many(vec![&wq, &wk, &wv], Some(0))?;
                tensors.insert(wqkv_k, wqkv);
            }
        }
        Ok(Self { tensors, quant })
    }

    pub fn get(&self, name: &str) -> Result<MxArray> {
        self.tensors
            .get(name)
            .cloned()
            .ok_or_else(|| Error::from_reason(format!("Missing Fish S2-Pro tensor: {name}")))
    }

    pub fn optional(&self, name: &str) -> Option<MxArray> {
        self.tensors.get(name).cloned()
    }

    pub fn expect_shape(&self, name: &str, expected: &[i64]) -> Result<()> {
        let actual = self.get(name)?.shape()?;
        if actual.as_ref() != expected {
            return Err(Error::from_reason(format!(
                "Fish S2-Pro tensor {name}: expected shape {expected:?}, got {:?}",
                actual.as_ref()
            )));
        }
        Ok(())
    }

    fn validate_quantized_tensor(
        &self,
        prefix: &str,
        rows: i64,
        cols: i64,
        scales: &MxArray,
    ) -> Result<QuantSpec> {
        let q = self.quant.spec_for(prefix).cloned().ok_or_else(|| {
            Error::from_reason(format!(
                "Fish S2-Pro quantized layer '{prefix}' has .scales without quantization config"
            ))
        })?;
        q.validate()?;
        let group_size = i64::from(q.group_size);
        let bits = i64::from(q.bits);
        if cols % group_size != 0 || (cols * bits) % 32 != 0 {
            return Err(Error::from_reason(format!(
                "Fish S2-Pro quantized layer '{prefix}': width {cols} incompatible with group_size={group_size}, bits={bits}"
            )));
        }
        let expected_scales = [rows, cols / group_size];
        if scales.shape()?.as_ref() != expected_scales {
            return Err(Error::from_reason(format!(
                "Fish S2-Pro quantized layer '{prefix}': expected scales shape {expected_scales:?}, got {:?}",
                scales.shape()?.as_ref()
            )));
        }
        self.expect_shape(&format!("{prefix}.weight"), &[rows, cols * bits / 32])?;
        let weight = self.get(&format!("{prefix}.weight"))?;
        let biases = self.optional(&format!("{prefix}.biases"));
        match q.mode.as_str() {
            "affine" => {
                let b = biases.as_ref().ok_or_else(|| {
                    Error::from_reason(format!(
                        "Fish S2-Pro affine quantized layer '{prefix}' missing .biases"
                    ))
                })?;
                if b.shape()?.as_ref() != expected_scales {
                    return Err(Error::from_reason(format!(
                        "Fish S2-Pro quantized layer '{prefix}': biases shape {:?} != expected {expected_scales:?}",
                        b.shape()?.as_ref()
                    )));
                }
            }
            "mxfp4" | "mxfp8" => {
                if biases.is_some() {
                    return Err(Error::from_reason(format!(
                        "Fish S2-Pro {} quantized layer '{prefix}' must not provide .biases",
                        q.mode
                    )));
                }
                if scales.dtype()? != DType::Uint8 {
                    return Err(Error::from_reason(format!(
                        "Fish S2-Pro {} quantized layer '{prefix}' requires uint8 scales, got {:?}",
                        q.mode,
                        scales.dtype()?
                    )));
                }
            }
            other => {
                return Err(Error::from_reason(format!(
                    "Unsupported quantization mode '{other}' for '{prefix}'"
                )));
            }
        }
        // Validate with MLX's exact dequantize contract at load time (lazy node, zero GPU work).
        let mode_c = CString::new(q.mode.as_str())
            .map_err(|_| Error::from_reason("Invalid quantization mode string"))?;
        let biases_ptr = biases
            .as_ref()
            .map_or(std::ptr::null_mut(), MxArray::as_raw_ptr);
        let handle = unsafe {
            mlx_sys::mlx_dequantize(
                weight.as_raw_ptr(),
                scales.as_raw_ptr(),
                biases_ptr,
                q.group_size,
                q.bits,
                -1,
                mode_c.as_ptr(),
            )
        };
        let _ = MxArray::from_handle(handle, "fish_s2_pro:validate_dequantize")?;
        Ok(q)
    }

    pub fn linear(
        &self,
        prefix: &str,
        out_features: i64,
        in_features: i64,
        require_bias: bool,
    ) -> Result<Linear> {
        let weight = self.get(&format!("{prefix}.weight"))?;
        let bias = if require_bias {
            Some(self.get(&format!("{prefix}.bias"))?)
        } else {
            self.optional(&format!("{prefix}.bias"))
        };
        if let Some(b) = &bias {
            let b_shape = b.shape()?;
            if b_shape.as_ref() != [out_features] {
                return Err(Error::from_reason(format!(
                    "Fish S2-Pro linear '{prefix}.bias': expected [{out_features}], got {:?}",
                    b_shape.as_ref()
                )));
            }
        }
        if let Some(scales) = self.optional(&format!("{prefix}.scales")) {
            let q = self.validate_quantized_tensor(prefix, out_features, in_features, &scales)?;
            let in_u32 = u32::try_from(in_features)
                .map_err(|_| Error::from_reason("Linear in_features overflows u32"))?;
            let out_u32 = u32::try_from(out_features)
                .map_err(|_| Error::from_reason("Linear out_features overflows u32"))?;
            Linear::from_quantized_parts(
                weight,
                scales,
                self.optional(&format!("{prefix}.biases")),
                bias,
                in_u32,
                out_u32,
                q.group_size,
                q.bits,
                &q.mode,
            )
        } else {
            self.expect_shape(&format!("{prefix}.weight"), &[out_features, in_features])?;
            Linear::from_weights(&weight, bias.as_ref())
        }
    }

    pub fn embedding(&self, prefix: &str, num_embeddings: usize, dim: i64) -> Result<Embedding> {
        let rows = i64::try_from(num_embeddings)
            .map_err(|_| Error::from_reason("Embedding row count overflows i64"))?;
        let num_u32 = u32::try_from(num_embeddings)
            .map_err(|_| Error::from_reason("Embedding row count overflows u32"))?;
        let dim_u32 =
            u32::try_from(dim).map_err(|_| Error::from_reason("Embedding dim overflows u32"))?;
        let weight = self.get(&format!("{prefix}.weight"))?;
        let mut emb = Embedding::new_uninitialized(num_u32, dim_u32)?;
        if let Some(scales) = self.optional(&format!("{prefix}.scales")) {
            let q = self.validate_quantized_tensor(prefix, rows, dim, &scales)?;
            emb.load_quantized_packed(
                &weight,
                &scales,
                self.optional(&format!("{prefix}.biases")).as_ref(),
                q.group_size,
                q.bits,
                &q.mode,
            )?;
        } else {
            self.expect_shape(&format!("{prefix}.weight"), &[rows, dim])?;
            emb.load_weight(&weight)?;
        }
        Ok(emb)
    }

    pub fn rms_norm(&self, prefix: &str, dim: i64, eps: f64) -> Result<RMSNorm> {
        let name = format!("{prefix}.weight");
        self.expect_shape(&name, &[dim])?;
        RMSNorm::from_weight(&self.get(&name)?, Some(eps))
    }

    pub fn bytes(&self) -> Result<u64> {
        self.tensors.values().try_fold(0u64, |sum, arr| {
            Ok(sum + arr.size()? * arr.dtype()?.byte_size() as u64)
        })
    }
}

/// Normalized Fish DAC codec weight store.
///
/// Supports both raw PyTorch `codec.pth` and pre-converted `codec.safetensors`,
/// folding PyTorch weight-norm (`weight_g` / `weight_v` or
/// `parametrizations.weight.original0` / `original1`) once in F32 and converting
/// convolution layouts to MLX `[out_channels, kernel_size, in_channels/groups]`.
pub struct CodecWeights {
    pub tensors: HashMap<String, MxArray>,
    pub mlx_layout: bool,
}

fn strip_generator_prefix(raw: &str) -> &str {
    raw.strip_prefix("generator.").unwrap_or(raw)
}

/// Whether a raw or normalized Fish DAC key belongs to the decode path
/// (`decoder.*`, `quantizer.post_module.*`, `quantizer.upsample.*`, and RVQ
/// `codebook` / `out_proj` weights).
pub(crate) fn is_dac_decode_key(raw: &str) -> bool {
    let k = strip_generator_prefix(raw);
    if k.ends_with(".causal_mask") || k.ends_with(".freqs_cis") {
        return false;
    }
    if k.starts_with("decoder.")
        || k.starts_with("quantizer.post_module.")
        || k.starts_with("quantizer.upsample.")
    {
        return true;
    }
    if k.starts_with("quantizer.semantic_quantizer.") || k.starts_with("quantizer.quantizer.") {
        return k.contains(".codebook.") || k.contains(".out_proj.");
    }
    false
}

/// Whether a raw or normalized Fish DAC key belongs to the lazy encode path
/// (`encoder.*`, `quantizer.downsample.*`, `quantizer.pre_module.*`, and RVQ
/// `in_proj` / `codebook` weights).
pub(crate) fn is_dac_encode_key(raw: &str) -> bool {
    let k = strip_generator_prefix(raw);
    if k.ends_with(".causal_mask") || k.ends_with(".freqs_cis") {
        return false;
    }
    if k.starts_with("encoder.")
        || k.starts_with("quantizer.downsample.")
        || k.starts_with("quantizer.pre_module.")
    {
        return true;
    }
    if k.starts_with("quantizer.semantic_quantizer.") || k.starts_with("quantizer.quantizer.") {
        return k.contains(".in_proj.") || k.contains(".codebook.");
    }
    false
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PinnedCodecKind {
    Safetensors,
    PyTorch,
}

/// Pinned open handle to the exact Fish DAC codec archive (`codec.safetensors`
/// or `codec.pth`) resolved and opened at startup.
///
/// Keeping this file descriptor open ensures lazy encoder loading on first
/// `encode()` / `prepare_voice()` reads from the exact same checkpoint version
/// as the decoder, even if files on disk are atomically replaced or unlinked.
pub(crate) struct PinnedCodecArchive {
    kind: PinnedCodecKind,
    path: PathBuf,
    file: File,
    mlx_layout: bool,
}

impl CodecWeights {
    pub fn load(dir: &Path, mlx_layout: bool) -> Result<Self> {
        Self::load_filtered(dir, mlx_layout, |_| true)
    }

    /// Load only decode-path Fish DAC tensors (skipping `encoder.*`,
    /// `quantizer.downsample.*`, `quantizer.pre_module.*`, and `*.in_proj.*`).
    pub fn load_decoder_only(dir: &Path, mlx_layout: bool) -> Result<Self> {
        Self::load_filtered(dir, mlx_layout, is_dac_decode_key)
    }

    /// Load only encode-path Fish DAC tensors (used lazily on first
    /// `prepare_voice()` / `encode_mono()`).
    pub fn load_encoder_only(dir: &Path, mlx_layout: bool) -> Result<Self> {
        Self::load_filtered(dir, mlx_layout, is_dac_encode_key)
    }

    /// Resolve `codec.safetensors` (preferred) vs `codec.pth` ONCE at startup,
    /// open that file, load only decode-path Fish DAC tensors from that pinned
    /// open handle, and return both the decode weights and the pinned archive
    /// for subsequent lazy encoder loading.
    pub(crate) fn open_and_load_decoder_only(
        dir: &Path,
        mlx_layout: bool,
    ) -> Result<(Self, PinnedCodecArchive)> {
        let st_path = dir.join("codec.safetensors");
        let pth_path = dir.join("codec.pth");

        let (kind, path, file) = match File::open(&st_path) {
            Ok(f) => {
                let meta = f.metadata().map_err(|e| {
                    Error::from_reason(format!(
                        "Failed to stat Fish DAC codec {}: {e}",
                        st_path.display()
                    ))
                })?;
                if !meta.is_file() {
                    return Err(Error::from_reason(format!(
                        "Invalid Fish DAC codec {}: expected a regular file",
                        st_path.display()
                    )));
                }
                (PinnedCodecKind::Safetensors, st_path, f)
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => match File::open(&pth_path) {
                Ok(f) => {
                    let meta = f.metadata().map_err(|e| {
                        Error::from_reason(format!(
                            "Failed to stat Fish DAC codec {}: {e}",
                            pth_path.display()
                        ))
                    })?;
                    if !meta.is_file() {
                        return Err(Error::from_reason(format!(
                            "Invalid Fish DAC codec {}: expected a regular file",
                            pth_path.display()
                        )));
                    }
                    (PinnedCodecKind::PyTorch, pth_path, f)
                }
                Err(pe) if pe.kind() == std::io::ErrorKind::NotFound => {
                    return Err(Error::from_reason(format!(
                        "No Fish DAC codec weights found in {} (expected codec.safetensors or codec.pth)",
                        dir.display()
                    )));
                }
                Err(pe) => {
                    return Err(Error::from_reason(format!(
                        "Failed to open Fish DAC codec {}: {pe}",
                        pth_path.display()
                    )));
                }
            },
            Err(e) => {
                return Err(Error::from_reason(format!(
                    "Failed to open Fish DAC codec {}: {e}",
                    st_path.display()
                )));
            }
        };

        let archive = PinnedCodecArchive {
            kind,
            path,
            file,
            mlx_layout,
        };
        let decode_weights = Self::load_filtered_from_archive(&archive, is_dac_decode_key)?;
        Ok((decode_weights, archive))
    }

    /// Load only encode-path Fish DAC tensors directly from a pinned startup
    /// [`PinnedCodecArchive`] handle without reopening any path on disk.
    pub(crate) fn load_encoder_only_from_archive(archive: &PinnedCodecArchive) -> Result<Self> {
        Self::load_filtered_from_archive(archive, is_dac_encode_key)
    }

    fn load_filtered_from_archive(
        archive: &PinnedCodecArchive,
        keep: impl Fn(&str) -> bool,
    ) -> Result<Self> {
        let raw = match archive.kind {
            PinnedCodecKind::Safetensors => {
                let mut file = archive.file.try_clone().map_err(|e| {
                    Error::from_reason(format!(
                        "Failed to clone pinned Fish DAC codec handle {}: {e}",
                        archive.path.display()
                    ))
                })?;
                let st = SafeTensorsFile::load_from_file(&mut file)?;
                st.load_tensors_filtered_from_file(&mut file, |k| {
                    !k.ends_with(".causal_mask") && !k.ends_with(".freqs_cis") && keep(k)
                })?
            }
            PinnedCodecKind::PyTorch => load_pytorch_checkpoint_filtered_from_file(
                &archive.file,
                &archive.path,
                false,
                |k| !k.ends_with(".causal_mask") && !k.ends_with(".freqs_cis") && keep(k),
            )?,
        };
        Self::from_raw(raw, archive.mlx_layout)
    }

    fn load_filtered(dir: &Path, mlx_layout: bool, keep: impl Fn(&str) -> bool) -> Result<Self> {
        let st_path = dir.join("codec.safetensors");
        let pth_path = dir.join("codec.pth");
        let raw = if st_path.is_file() {
            let mut map = load_safetensors_lazy(&st_path)?;
            map.retain(|k, _| {
                !k.ends_with(".causal_mask") && !k.ends_with(".freqs_cis") && keep(k)
            });
            map
        } else if pth_path.is_file() {
            load_pytorch_checkpoint_filtered(&pth_path, false, |k| {
                !k.ends_with(".causal_mask") && !k.ends_with(".freqs_cis") && keep(k)
            })?
        } else {
            return Err(Error::from_reason(format!(
                "No Fish DAC codec weights found in {} (expected codec.safetensors or codec.pth)",
                dir.display()
            )));
        };
        Self::from_raw(raw, mlx_layout)
    }

    /// Clone only encode-path entries from an already-loaded `CodecWeights`
    /// without forcing evaluation of any array.
    pub(crate) fn clone_encoder_only(&self) -> Self {
        let tensors = self
            .tensors
            .iter()
            .filter(|(k, _)| is_dac_encode_key(k))
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect();
        Self {
            tensors,
            mlx_layout: self.mlx_layout,
        }
    }

    pub fn from_raw(raw: HashMap<String, MxArray>, mlx_layout: bool) -> Result<Self> {
        // Mirror inference.py: if checkpoint contains `generator.*` keys (full GAN
        // training checkpoint with discriminator), strip `generator.` and drop
        // discriminator weights.
        let has_generator = raw.keys().any(|k| k.starts_with("generator."));
        let filtered: Vec<(String, MxArray)> = raw
            .into_iter()
            .filter_map(|(k, v)| {
                let k = if has_generator {
                    k.strip_prefix("generator.")?.to_string()
                } else {
                    k
                };
                if k.ends_with(".causal_mask") || k.ends_with(".freqs_cis") {
                    return None;
                }
                Some((k, v))
            })
            .collect();

        let mut tensors = HashMap::with_capacity(filtered.len());
        for (k, v) in filtered {
            let normalized =
                if let Some(p) = k.strip_suffix(".conv.parametrizations.weight.original0") {
                    format!("{p}.weight_g")
                } else if let Some(p) = k.strip_suffix(".conv.parametrizations.weight.original1") {
                    format!("{p}.weight_v")
                } else if let Some(p) = k.strip_suffix(".parametrizations.weight.original0") {
                    format!("{p}.weight_g")
                } else if let Some(p) = k.strip_suffix(".parametrizations.weight.original1") {
                    format!("{p}.weight_v")
                } else if let Some(p) = k.strip_suffix(".conv.weight_g") {
                    format!("{p}.weight_g")
                } else if let Some(p) = k.strip_suffix(".conv.weight_v") {
                    format!("{p}.weight_v")
                } else if let Some(p) = k.strip_suffix(".conv.weight") {
                    format!("{p}.weight")
                } else if let Some(p) = k.strip_suffix(".conv.bias") {
                    format!("{p}.bias")
                } else {
                    k
                };
            tensors.insert(normalized, v);
        }

        if tensors.is_empty() {
            return Err(Error::from_reason(
                "Fish DAC codec checkpoint contains no weights",
            ));
        }

        Ok(Self {
            tensors,
            mlx_layout,
        })
    }

    pub fn get_f32(&self, name: &str) -> Result<MxArray> {
        let arr = self
            .tensors
            .get(name)
            .cloned()
            .ok_or_else(|| Error::from_reason(format!("Missing Fish DAC tensor: {name}")))?;
        if arr.dtype()? == DType::Float32 {
            Ok(arr)
        } else {
            arr.astype(DType::Float32)
        }
    }

    pub fn optional_f32(&self, name: &str) -> Result<Option<MxArray>> {
        match self.tensors.get(name) {
            Some(arr) => {
                if arr.dtype()? == DType::Float32 {
                    Ok(Some(arr.clone()))
                } else {
                    Ok(Some(arr.astype(DType::Float32)?))
                }
            }
            None => Ok(None),
        }
    }

    /// Fold PyTorch weight normalization (`w = g * v / ||v||_{except dim 0}`) in F32.
    fn fold_weight_norm(weight_g: &MxArray, weight_v: &MxArray) -> Result<MxArray> {
        let ndim = weight_v.ndim()? as usize;
        if ndim != 3 {
            return Err(Error::from_reason(format!(
                "Expected 3D weight-norm conv tensor, got {ndim}D"
            )));
        }
        let norm_sq = weight_v.square()?.sum(Some(&[1, 2]), Some(true))?;
        let eps = MxArray::scalar_float(1e-12)?;
        let norm = norm_sq.sqrt()?.maximum(&eps)?;
        weight_g.mul(weight_v)?.div(&norm)
    }

    /// Load a 1D conv or transposed conv weight (folding weight norm in F32 once)
    /// and returning `(mlx_weight [out, kernel, in/groups], optional_bias [out])`.
    pub fn conv1d(
        &self,
        prefix: &str,
        transpose: bool,
        expected_out: i64,
        expected_kernel: i64,
        expected_in_per_group: i64,
    ) -> Result<(MxArray, Option<MxArray>)> {
        let raw_w = if let (Some(g), Some(v)) = (
            self.optional_f32(&format!("{prefix}.weight_g"))?,
            self.optional_f32(&format!("{prefix}.weight_v"))?,
        ) {
            Self::fold_weight_norm(&g, &v)?
        } else {
            self.get_f32(&format!("{prefix}.weight"))?
        };
        let shape = raw_w.shape()?;
        if shape.len() != 3 {
            return Err(Error::from_reason(format!(
                "Fish DAC conv '{prefix}': expected 3D weight, got {:?}",
                shape.as_ref()
            )));
        }

        let expected_mlx = [expected_out, expected_kernel, expected_in_per_group];
        let expected_pt = if transpose {
            [expected_in_per_group, expected_out, expected_kernel]
        } else {
            [expected_out, expected_in_per_group, expected_kernel]
        };

        let weight = if self.mlx_layout {
            if shape.as_ref() != expected_mlx {
                return Err(Error::from_reason(format!(
                    "Fish DAC MLX-layout conv '{prefix}': expected {expected_mlx:?}, got {:?}",
                    shape.as_ref()
                )));
            }
            raw_w
        } else if shape.as_ref() == expected_pt {
            raw_w.transpose(Some(if transpose { &[1, 2, 0] } else { &[0, 2, 1] }))?
        } else if shape.as_ref() == expected_mlx {
            // Pre-transposed MLX safetensors without format flag.
            raw_w
        } else {
            return Err(Error::from_reason(format!(
                "Fish DAC conv '{prefix}': shape {:?} matches neither PyTorch {expected_pt:?} nor MLX {expected_mlx:?}",
                shape.as_ref()
            )));
        };

        let bias = self.optional_f32(&format!("{prefix}.bias"))?;
        if let Some(b) = &bias
            && b.shape()?.as_ref() != [expected_out]
        {
            return Err(Error::from_reason(format!(
                "Fish DAC conv '{prefix}.bias': expected [{expected_out}], got {:?}",
                b.shape()?.as_ref()
            )));
        }
        Ok((weight, bias))
    }

    pub fn linear_f32(&self, prefix: &str, out_features: i64, in_features: i64) -> Result<Linear> {
        let w = self.get_f32(&format!("{prefix}.weight"))?;
        if w.shape()?.as_ref() != [out_features, in_features] {
            return Err(Error::from_reason(format!(
                "Fish DAC linear '{prefix}.weight': expected [{out_features}, {in_features}], got {:?}",
                w.shape()?.as_ref()
            )));
        }
        let b = self.optional_f32(&format!("{prefix}.bias"))?;
        if let Some(bias) = &b
            && bias.shape()?.as_ref() != [out_features]
        {
            return Err(Error::from_reason(format!(
                "Fish DAC linear '{prefix}.bias': expected [{out_features}], got {:?}",
                bias.shape()?.as_ref()
            )));
        }
        Linear::from_weights(&w, b.as_ref())
    }

    pub fn rms_norm_f32(&self, prefix: &str, dim: i64, eps: f64) -> Result<RMSNorm> {
        let w = self.get_f32(&format!("{prefix}.weight"))?;
        if w.shape()?.as_ref() != [dim] {
            return Err(Error::from_reason(format!(
                "Fish DAC rms_norm '{prefix}.weight': expected [{dim}], got {:?}",
                w.shape()?.as_ref()
            )));
        }
        RMSNorm::from_weight(&w, Some(eps))
    }

    pub fn layer_norm_f32(&self, prefix: &str, dim: i64, eps: f64) -> Result<LayerNorm> {
        let w = self.get_f32(&format!("{prefix}.weight"))?;
        if w.shape()?.as_ref() != [dim] {
            return Err(Error::from_reason(format!(
                "Fish DAC layer_norm '{prefix}.weight': expected [{dim}], got {:?}",
                w.shape()?.as_ref()
            )));
        }
        let b = self.optional_f32(&format!("{prefix}.bias"))?;
        LayerNorm::from_weights(&w, b.as_ref(), Some(eps))
    }

    pub fn bytes(&self) -> Result<u64> {
        self.tensors.values().try_fold(0u64, |sum, arr| {
            Ok(sum + arr.size()? * arr.dtype()?.byte_size() as u64)
        })
    }
}

/// Evaluate any unmaterialized weight/derived arrays in byte-budgeted chunks.
pub fn eval_chunks(arrays: &[&MxArray]) -> Result<()> {
    let pending: Vec<&MxArray> = arrays
        .iter()
        .copied()
        .filter(|a| !a.is_available())
        .collect();
    if pending.is_empty() {
        return Ok(());
    }
    let _ = crate::array::memory::materialize_weights(&pending)?;
    Ok(())
}
