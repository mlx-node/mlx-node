use crate::{
    array::{DType, MxArray},
    engine::persistence::load_all_safetensors,
    nn::{LayerNorm, Linear, RMSNorm},
    utils::safetensors::checkpoint_safetensors_files,
};
use napi::{Error, Result};
use serde::Deserialize;
use std::{
    collections::HashMap,
    ffi::CString,
    fs::File,
    io::{Read, Seek, SeekFrom},
    path::{Path, PathBuf},
};

#[cfg(any(test, feature = "test-hooks"))]
std::thread_local! {
    static PREWARM_LOG_FOR_TEST: std::cell::RefCell<Vec<(PathBuf, u64)>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

#[cfg(any(test, feature = "test-hooks"))]
#[cfg_attr(not(feature = "test-hooks"), allow(dead_code))]
#[doc(hidden)]
pub fn take_prewarm_log_for_test() -> Vec<(PathBuf, u64)> {
    PREWARM_LOG_FOR_TEST.with(|log| std::mem::take(&mut *log.borrow_mut()))
}

#[doc(hidden)]
pub const MAX_SAFETENSORS_HEADER_BYTES: u64 = 64 * 1024 * 1024;
const PREWARM_COALESCE_GAP_BYTES: u64 = 64 * 1024;
const PREWARM_READ_CHUNK_BYTES: usize = 8 * 1024 * 1024;

/// Parse a `.safetensors` header and return sorted, coalesced absolute byte
/// ranges `[start, end)` for tensors whose names start with `prefix`.
/// Returns `None` on unreadable, malformed, or out-of-bounds headers without panicking.
#[doc(hidden)]
pub fn safetensors_prefix_byte_ranges(file: &mut File, prefix: &str) -> Option<Vec<(u64, u64)>> {
    let file_len = file.metadata().ok()?.len();
    file.seek(SeekFrom::Start(0)).ok()?;

    let mut header_len_bytes = [0u8; 8];
    file.read_exact(&mut header_len_bytes).ok()?;
    let header_len = u64::from_le_bytes(header_len_bytes);
    if header_len == 0 || header_len > MAX_SAFETENSORS_HEADER_BYTES {
        return None;
    }
    let data_start = 8u64.checked_add(header_len)?;
    if data_start > file_len {
        return None;
    }

    let mut header_bytes = vec![0u8; usize::try_from(header_len).ok()?];
    file.read_exact(&mut header_bytes).ok()?;
    let header: serde_json::Value = serde_json::from_slice(&header_bytes).ok()?;
    let header_obj = header.as_object()?;

    let mut ranges: Vec<(u64, u64)> = Vec::new();
    for (key, value) in header_obj {
        if key == "__metadata__" || !key.starts_with(prefix) {
            continue;
        }
        let offsets = value.get("data_offsets").and_then(|v| v.as_array())?;
        if offsets.len() != 2 {
            return None;
        }
        let (rel_start, rel_end) = (offsets[0].as_u64()?, offsets[1].as_u64()?);
        if rel_start > rel_end {
            return None;
        }
        let abs_start = data_start.checked_add(rel_start)?;
        let abs_end = data_start.checked_add(rel_end)?;
        if abs_start > file_len || abs_end > file_len {
            return None;
        }
        if rel_start == rel_end {
            continue;
        }
        ranges.push((abs_start, abs_end));
    }

    ranges.sort_unstable();
    let mut coalesced: Vec<(u64, u64)> = Vec::with_capacity(ranges.len());
    for (start, end) in ranges {
        if let Some(last) = coalesced.last_mut()
            && start <= last.1.saturating_add(PREWARM_COALESCE_GAP_BYTES)
        {
            last.1 = last.1.max(end);
        } else {
            coalesced.push((start, end));
        }
    }
    Some(coalesced)
}

/// Best-effort OS page-cache prewarm across the canonical checkpoint
/// `.safetensors` files selected by [`checkpoint_safetensors_files`].
///
/// Always parses the safetensors header via [`safetensors_prefix_byte_ranges`]
/// (using `""` when `tensor_prefix` is `None`) so reads are strictly bounded to
/// coalesced, bounds-checked declared tensor byte ranges and never read
/// trailing bytes past declared tensors or out-of-bounds extents. Every
/// candidate path is verified to be a regular file via `std::fs::metadata`
/// before `File::open` so FIFOs, sockets, and directories cannot block or fail
/// the load. Returns total payload bytes read.
#[doc(hidden)]
pub fn prewarm_tts_checkpoint(dir: &Path, tensor_prefix: Option<&str>) -> u64 {
    let Ok(files) = checkpoint_safetensors_files(dir) else {
        return 0;
    };
    if files.is_empty() {
        return 0;
    }

    let start = std::time::Instant::now();
    let mut buf: Vec<u8> = Vec::new();
    let mut total: u64 = 0;
    let mut warmed_files: usize = 0;
    let prefix = tensor_prefix.unwrap_or("");
    for path in &files {
        // `stat()` follows symlinks to regular files while skipping FIFOs,
        // sockets, and directories before `File::open` can block or fail.
        if !std::fs::metadata(path)
            .map(|m| m.is_file())
            .unwrap_or(false)
        {
            continue;
        }
        let Ok(mut file) = File::open(path) else {
            continue;
        };
        let Some(ranges) = safetensors_prefix_byte_ranges(&mut file, prefix) else {
            continue;
        };
        if ranges.is_empty() {
            continue;
        }
        warmed_files += 1;
        if buf.is_empty() {
            buf.resize(PREWARM_READ_CHUNK_BYTES, 0);
        }
        for (range_start, range_end) in ranges {
            if file.seek(SeekFrom::Start(range_start)).is_err() {
                break;
            }
            let mut remaining = range_end - range_start;
            while remaining > 0 {
                let to_read = remaining.min(buf.len() as u64) as usize;
                match file.read(&mut buf[..to_read]) {
                    Ok(0) => break,
                    Ok(n) => {
                        total += n as u64;
                        remaining -= n as u64;
                    }
                    Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                    Err(_) => break,
                }
            }
        }
    }
    #[cfg(any(test, feature = "test-hooks"))]
    PREWARM_LOG_FOR_TEST.with(|log| log.borrow_mut().push((dir.to_path_buf(), total)));
    if let Some(prefix) = tensor_prefix {
        tracing::info!(
            "Pre-warmed {} safetensors file(s) for prefix '{}' ({:.1} MB) into the page cache in {:.2}s",
            warmed_files,
            prefix,
            total as f64 / (1024.0 * 1024.0),
            start.elapsed().as_secs_f64(),
        );
    } else {
        tracing::info!(
            "Pre-warmed {} safetensors file(s) ({:.1} MB) into the page cache in {:.2}s",
            warmed_files,
            total as f64 / (1024.0 * 1024.0),
            start.elapsed().as_secs_f64(),
        );
    }
    total
}

#[derive(Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Quantization {
    pub group_size: i32,
    pub bits: i32,
    #[serde(default = "affine")]
    pub mode: String,
}
fn affine() -> String {
    "affine".into()
}

/// Layout is declared by conversion provenance, never inferred from dimensions.
pub struct Weights {
    pub tensors: HashMap<String, MxArray>,
    pub mlx_layout: bool,
    quant: Option<Quantization>,
    prewarm_target: Option<(PathBuf, Option<String>)>,
}
impl Weights {
    pub fn load(path: &Path) -> Result<Self> {
        Self::load_with_prefix(path, None)
    }

    pub fn load_with_prefix(path: &Path, tensor_prefix: Option<&str>) -> Result<Self> {
        let cfg: serde_json::Value = super::config::read_json(&path.join("config.json"))?;
        let format = cfg.get("mlx_node_tts_format").and_then(|x| x.as_u64());
        if cfg.get("mlx_node_tts_format").is_some() && format != Some(1) {
            return Err(Error::from_reason(
                "Unsupported TTS checkpoint format version",
            ));
        }
        let quant: Option<Quantization> = cfg
            .get("quantization")
            .filter(|x| !x.is_null())
            .map(|v| serde_json::from_value(v.clone()))
            .transpose()
            .map_err(|e| Error::from_reason(format!("Invalid TTS quantization: {e}")))?;
        if let Some(q) = &quant {
            if format != Some(1) {
                return Err(Error::from_reason(
                    "Packed TTS checkpoints require explicit mlx_node_tts_format provenance; convert the official checkpoint with mlx convert",
                ));
            }
            if q.group_size <= 0
                || !matches!(q.bits, 2 | 3 | 4 | 5 | 6 | 8)
                || !matches!(q.mode.as_str(), "affine" | "mxfp4" | "mxfp8")
            {
                return Err(Error::from_reason("Unsupported TTS quantization geometry"));
            }
        }
        let mut tensors = load_all_safetensors(path, false)?;
        if let Some(prefix) = tensor_prefix {
            tensors.retain(|name, _| name.starts_with(prefix));
        }
        let result = Self {
            tensors,
            mlx_layout: format == Some(1),
            quant,
            prewarm_target: Some((path.to_path_buf(), tensor_prefix.map(str::to_owned))),
        };
        if result.tensors.is_empty() {
            return Err(Error::from_reason("TTS checkpoint contains no weights"));
        }
        Ok(result)
    }

    /// Best-effort OS page-cache prewarm of the declared tensor byte ranges.
    /// Deferred from [`Self::load_with_prefix`] so callers complete all
    /// metadata, shape, dtype, quantization, and sidecar compatibility checks
    /// before touching checkpoint payload bytes.
    #[doc(hidden)]
    pub fn prewarm(&self) {
        if let Some((dir, prefix)) = &self.prewarm_target {
            let _ = prewarm_tts_checkpoint(dir, prefix.as_deref());
        }
    }

    pub(super) fn quant(&self) -> Option<&Quantization> {
        self.quant.as_ref()
    }
    #[cfg(any(test, feature = "test-hooks"))]
    #[cfg_attr(not(feature = "test-hooks"), allow(dead_code))]
    #[doc(hidden)]
    pub fn from_tensors_for_test(tensors: HashMap<String, MxArray>) -> Self {
        Self::from_tensors_with_quant_for_test(tensors, None)
    }
    #[cfg(any(test, feature = "test-hooks"))]
    #[cfg_attr(not(feature = "test-hooks"), allow(dead_code))]
    #[doc(hidden)]
    pub fn from_tensors_with_quant_for_test(
        tensors: HashMap<String, MxArray>,
        quant: Option<Quantization>,
    ) -> Self {
        Self {
            tensors,
            mlx_layout: false,
            quant,
            prewarm_target: None,
        }
    }
    pub fn get(&self, name: &str) -> Result<MxArray> {
        self.tensors
            .get(name)
            .cloned()
            .ok_or_else(|| Error::from_reason(format!("Missing TTS tensor {name}")))
    }
    pub fn optional(&self, name: &str) -> Option<MxArray> {
        self.tensors.get(name).cloned()
    }
    pub fn expect_shape(&self, name: &str, expected: &[i64]) -> Result<()> {
        let actual = self.get(name)?.shape()?;
        if actual.as_ref() != expected {
            return Err(Error::from_reason(format!(
                "TTS tensor {name}: expected {expected:?}, got {:?}",
                actual.as_ref()
            )));
        }
        Ok(())
    }
    pub fn expect_linear(&self, prefix: &str, output: i64, input: i64) -> Result<()> {
        if let Some(scales) = self.optional(&format!("{prefix}.scales")) {
            let q = self
                .quant
                .as_ref()
                .ok_or_else(|| Error::from_reason("Missing packed weight metadata"))?;
            if q.group_size <= 0 || q.bits <= 0 {
                return Err(Error::from_reason(format!(
                    "TTS linear {prefix}: invalid quantization geometry (group_size={}, bits={})",
                    q.group_size, q.bits
                )));
            }
            let group_size = i64::from(q.group_size);
            let bits = i64::from(q.bits);
            let expected = [output, input / group_size];
            if input % group_size != 0 || scales.shape()?.as_ref() != expected {
                return Err(Error::from_reason(format!(
                    "TTS linear {prefix}: quantized scale shape does not match configuration"
                )));
            }
            if (input * bits) % 32 != 0 {
                return Err(Error::from_reason(format!(
                    "TTS linear {prefix}: input width {input} is not packable at {bits} bits"
                )));
            }
            let weight_name = format!("{prefix}.weight");
            self.expect_shape(&weight_name, &[output, input * bits / 32])?;
            let weight = self.get(&weight_name)?;
            let biases = self.optional(&format!("{prefix}.biases"));
            match q.mode.as_str() {
                "affine" => {
                    let b = biases.as_ref().ok_or_else(|| {
                        Error::from_reason(format!(
                            "TTS linear {prefix}: affine quantized weight is missing .biases"
                        ))
                    })?;
                    if b.shape()?.as_ref() != expected {
                        return Err(Error::from_reason(format!(
                            "TTS linear {prefix}: quantized bias shape {:?} does not match expected {expected:?}",
                            b.shape()?.as_ref()
                        )));
                    }
                    let scales_dt = scales.dtype()?;
                    let biases_dt = b.dtype()?;
                    let is_float =
                        |dt| matches!(dt, DType::Float16 | DType::BFloat16 | DType::Float32);
                    if !is_float(scales_dt) || !is_float(biases_dt) {
                        return Err(Error::from_reason(format!(
                            "TTS linear {prefix}: quantized scales ({scales_dt:?}) and biases ({biases_dt:?}) must have floating dtypes"
                        )));
                    }
                }
                "mxfp4" | "mxfp8" => {
                    if biases.is_some() {
                        return Err(Error::from_reason(format!(
                            "TTS linear {prefix}: quantization mode '{}' must not provide .biases",
                            q.mode
                        )));
                    }
                    let scales_dt = scales.dtype()?;
                    if scales_dt != DType::Uint8 {
                        return Err(Error::from_reason(format!(
                            "TTS linear {prefix}: quantization mode '{}' requires uint8 scales, got {scales_dt:?}",
                            q.mode
                        )));
                    }
                }
                other => {
                    return Err(Error::from_reason(format!(
                        "TTS linear {prefix}: unsupported quantization mode '{other}'"
                    )));
                }
            }
            // Construct and immediately drop a lazy dequantize node (zero GPU
            // eval) so pinned MLX's exact `validate_mode_with_type` and
            // `affine_dequantize`/`fp_dequantize` guards run at load time for
            // every quantized linear on both fused and eager paths.
            let mode_c = CString::new(q.mode.as_str())
                .map_err(|_| Error::from_reason("Invalid TTS quantization mode string"))?;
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
            let _ = MxArray::from_handle(handle, "expect_linear:dequantize")?;
        } else {
            self.expect_shape(&format!("{prefix}.weight"), &[output, input])?;
        }
        if self.optional(&format!("{prefix}.bias")).is_some() {
            self.expect_shape(&format!("{prefix}.bias"), &[output])?;
        }
        Ok(())
    }
    pub fn linear(&self, prefix: &str) -> Result<Linear> {
        let weight = self.get(&format!("{prefix}.weight"))?;
        let bias = self.optional(&format!("{prefix}.bias"));
        let mut layer = Linear::from_weights(&weight, bias.as_ref())?;
        if let Some(scales) = self.optional(&format!("{prefix}.scales")) {
            let quant = self.quant.as_ref().ok_or_else(|| {
                Error::from_reason("Packed TTS weight without quantization metadata")
            })?;
            layer.load_quantized_mode(
                &weight,
                &scales,
                self.optional(&format!("{prefix}.biases")).as_ref(),
                quant.group_size,
                quant.bits,
                &quant.mode,
            )?;
        }
        Ok(layer)
    }
    pub fn rms(&self, prefix: &str, eps: f64) -> Result<RMSNorm> {
        RMSNorm::from_weight(&self.get(&format!("{prefix}.weight"))?, Some(eps))
    }
    pub fn norm(&self, prefix: &str, eps: f64) -> Result<LayerNorm> {
        LayerNorm::from_weights(
            &self.get(&format!("{prefix}.weight"))?,
            self.optional(&format!("{prefix}.bias")).as_ref(),
            Some(eps),
        )
    }
    pub fn conv(&self, prefix: &str, transpose: bool) -> Result<(MxArray, Option<MxArray>)> {
        let weight = self.get(&format!("{prefix}.weight"))?;
        let shape = weight.shape()?;
        if shape.len() != 3 {
            return Err(Error::from_reason(format!(
                "{prefix} must be a 1D convolution"
            )));
        }
        let weight = if self.mlx_layout {
            weight
        } else {
            weight.transpose(Some(if transpose { &[1, 2, 0] } else { &[0, 2, 1] }))?
        };
        Ok((weight, self.optional(&format!("{prefix}.bias"))))
    }
    pub fn bytes(&self) -> Result<u64> {
        self.tensors.values().try_fold(0u64, |sum, x| {
            Ok(sum + x.size()? * x.dtype()?.byte_size() as u64)
        })
    }
}

#[doc(hidden)]
pub fn eval_chunks(arrays: &[&MxArray]) -> Result<()> {
    let pending: Vec<&MxArray> = arrays
        .iter()
        .copied()
        .filter(|a| !a.is_available())
        .collect();
    for chunk in pending.chunks(64) {
        MxArray::eval_arrays(chunk)?;
    }
    Ok(())
}
