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

#[cfg(test)]
std::thread_local! {
    static PREWARM_LOG_FOR_TEST: std::cell::RefCell<Vec<(PathBuf, u64)>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

#[cfg(test)]
pub(super) fn take_prewarm_log_for_test() -> Vec<(PathBuf, u64)> {
    PREWARM_LOG_FOR_TEST.with(|log| std::mem::take(&mut *log.borrow_mut()))
}

const MAX_SAFETENSORS_HEADER_BYTES: u64 = 64 * 1024 * 1024;
const PREWARM_COALESCE_GAP_BYTES: u64 = 64 * 1024;
const PREWARM_READ_CHUNK_BYTES: usize = 8 * 1024 * 1024;

/// Parse a `.safetensors` header and return sorted, coalesced absolute byte
/// ranges `[start, end)` for tensors whose names start with `prefix`.
/// Returns `None` on unreadable, malformed, or out-of-bounds headers without panicking.
fn safetensors_prefix_byte_ranges(file: &mut File, prefix: &str) -> Option<Vec<(u64, u64)>> {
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
fn prewarm_tts_checkpoint(dir: &Path, tensor_prefix: Option<&str>) -> u64 {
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
    #[cfg(test)]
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
    pub(super) fn prewarm(&self) {
        if let Some((dir, prefix)) = &self.prewarm_target {
            let _ = prewarm_tts_checkpoint(dir, prefix.as_deref());
        }
    }

    pub(super) fn quant(&self) -> Option<&Quantization> {
        self.quant.as_ref()
    }
    #[cfg(test)]
    pub(super) fn from_tensors_for_test(tensors: HashMap<String, MxArray>) -> Self {
        Self::from_tensors_with_quant_for_test(tensors, None)
    }
    #[cfg(test)]
    pub(super) fn from_tensors_with_quant_for_test(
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

pub(super) fn eval_chunks(arrays: &[&MxArray]) -> Result<()> {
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

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

    fn temp_dir(label: &str) -> PathBuf {
        let id = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "qwen3_tts_weights_{label}_{}_{}",
            std::process::id(),
            id
        ));
        std::fs::create_dir_all(&dir).expect("create temp dir");
        dir
    }

    fn write_synthetic_safetensors(
        path: &Path,
        header: &serde_json::Value,
        payload_len: usize,
    ) -> u64 {
        let header_bytes = serde_json::to_vec(header).expect("serialize header");
        let header_len = header_bytes.len() as u64;
        let mut f = File::create(path).expect("create safetensors");
        f.write_all(&header_len.to_le_bytes()).unwrap();
        f.write_all(&header_bytes).unwrap();
        f.write_all(&vec![0u8; payload_len]).unwrap();
        8 + header_len
    }

    #[test]
    fn safetensors_prefix_byte_ranges_selects_and_coalesces_only_matching_tensors() {
        let dir = temp_dir("prefix_ranges");
        let st_path = dir.join("model.safetensors");

        // Layout inside data section (contiguous valid safetensors):
        //   [0, 1024)                 -> decoder.a.weight
        //   [1024, 2048)              -> encoder.small.weight (1 KiB gap <= 64 KiB -> coalesced)
        //   [2048, 4096)              -> decoder.b.weight
        //   [4096, 4096 + 131072)     -> encoder.weight       (128 KiB > 64 KiB -> excluded!)
        //   [135168, 139264)          -> decoder.c.weight     (separate range after encoder)
        let enc_start = 4096u64;
        let enc_end = enc_start + 131_072;
        let dec_c_start = enc_end;
        let dec_c_end = dec_c_start + 4096;
        let header = serde_json::json!({
            "__metadata__": {"format": "pt"},
            "decoder.a.weight": {"dtype": "F32", "shape": [256], "data_offsets": [0, 1024]},
            "encoder.small.weight": {"dtype": "F32", "shape": [256], "data_offsets": [1024, 2048]},
            "decoder.b.weight": {"dtype": "F32", "shape": [512], "data_offsets": [2048, 4096]},
            "encoder.weight": {"dtype": "F32", "shape": [32768], "data_offsets": [enc_start, enc_end]},
            "decoder.c.weight": {"dtype": "F32", "shape": [1024], "data_offsets": [dec_c_start, dec_c_end]},
        });
        let data_start = write_synthetic_safetensors(&st_path, &header, dec_c_end as usize);

        let mut f = File::open(&st_path).unwrap();
        let dec_ranges =
            safetensors_prefix_byte_ranges(&mut f, "decoder.").expect("valid safetensors");
        assert_eq!(
            dec_ranges,
            vec![
                (data_start, data_start + 4096),
                (data_start + dec_c_start, data_start + dec_c_end),
            ],
            "must coalesce adjacent decoder.* ranges and skip encoder.* gap"
        );
        // Verify encoder range is completely disjoint from returned decoder ranges.
        let enc_abs = (data_start + enc_start, data_start + enc_end);
        for &(s, e) in &dec_ranges {
            assert!(
                e <= enc_abs.0 || s >= enc_abs.1,
                "decoder prewarm range [{s}, {e}) must not overlap encoder [{}, {})",
                enc_abs.0,
                enc_abs.1
            );
        }

        // Loading via Weights::load_with_prefix retains only decoder.* keys and prewarms cleanly.
        std::fs::write(dir.join("config.json"), "{}").unwrap();
        let w = Weights::load_with_prefix(&dir, Some("decoder.")).unwrap();
        assert!(w.tensors.contains_key("decoder.a.weight"));
        assert!(w.tensors.contains_key("decoder.b.weight"));
        assert!(w.tensors.contains_key("decoder.c.weight"));
        assert!(!w.tensors.contains_key("encoder.weight"));

        // Malformed/truncated/oversized headers return None gracefully without panicking.
        for (name, bytes) in [
            ("empty.safetensors", Vec::<u8>::new()),
            ("short.safetensors", vec![1u8, 2, 3]),
            ("zero_hdr.safetensors", 0u64.to_le_bytes().to_vec()),
            (
                "oversized_hdr.safetensors",
                (MAX_SAFETENSORS_HEADER_BYTES + 1).to_le_bytes().to_vec(),
            ),
            (
                "truncated_hdr.safetensors",
                [128u64.to_le_bytes().as_slice(), b"{\"decoder.x\":{}"].concat(),
            ),
            (
                "bad_json.safetensors",
                [4u64.to_le_bytes().as_slice(), b"nope"].concat(),
            ),
            (
                "non_object_json.safetensors",
                [2u64.to_le_bytes().as_slice(), b"[]"].concat(),
            ),
        ] {
            let bad = dir.join(name);
            std::fs::write(&bad, &bytes).unwrap();
            let mut bf = File::open(&bad).unwrap();
            assert_eq!(
                safetensors_prefix_byte_ranges(&mut bf, "decoder."),
                None,
                "malformed file {name} must return None without panicking"
            );
        }

        // Best-effort prewarm ignores malformed files and missing directories without panicking.
        prewarm_tts_checkpoint(&dir, Some("decoder."));
        prewarm_tts_checkpoint(&dir, None);
        prewarm_tts_checkpoint(&dir.join("does_not_exist"), Some("decoder."));
        prewarm_tts_checkpoint(&dir.join("does_not_exist"), None);

        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn prewarm_tts_checkpoint_uses_canonical_files_and_skips_non_regular_files() {
        let dir = temp_dir("canonical_and_fifo");
        std::fs::write(dir.join("config.json"), "{}").unwrap();

        let canonical_header = serde_json::json!({
            "decoder.a.weight": {"dtype": "F32", "shape": [4], "data_offsets": [0, 16]},
            "encoder.x.weight": {"dtype": "F32", "shape": [4], "data_offsets": [16, 32]},
        });
        write_synthetic_safetensors(&dir.join("model.safetensors"), &canonical_header, 32);

        // Stray non-canonical safetensors file containing a `decoder.*` key must be ignored.
        let stray_header = serde_json::json!({
            "decoder.stray.weight": {"dtype": "F32", "shape": [4], "data_offsets": [0, 16]},
        });
        write_synthetic_safetensors(&dir.join("stray.safetensors"), &stray_header, 16);

        // On Unix, also place a real FIFO named `stray_fifo.safetensors` alongside
        // the canonical checkpoint; opening a FIFO without a writer would block
        // indefinitely, so both `Weights::load_with_prefix` (prefixed) and
        // `Weights::load` (full `tensor_prefix = None`) must ignore it completely
        // and return immediately.
        #[cfg(unix)]
        {
            let stray_fifo = dir.join("stray_fifo.safetensors");
            let c_path = CString::new(stray_fifo.as_os_str().as_encoded_bytes()).unwrap();
            let rc = unsafe { libc::mkfifo(c_path.as_ptr(), 0o600) };
            assert_eq!(rc, 0, "mkfifo failed: {}", std::io::Error::last_os_error());
        }

        let w_prefixed = Weights::load_with_prefix(&dir, Some("decoder.")).unwrap();
        assert!(w_prefixed.tensors.contains_key("decoder.a.weight"));
        assert!(!w_prefixed.tensors.contains_key("decoder.stray.weight"));
        assert!(!w_prefixed.tensors.contains_key("encoder.x.weight"));

        // Full load (`tensor_prefix = None`) must also complete immediately
        // without blocking on the stray FIFO and load only the canonical file.
        let w_full = Weights::load(&dir).unwrap();
        assert!(w_full.tensors.contains_key("decoder.a.weight"));
        assert!(w_full.tensors.contains_key("encoder.x.weight"));
        assert!(!w_full.tensors.contains_key("decoder.stray.weight"));
        std::fs::remove_dir_all(&dir).ok();

        // Even when a canonical-named entry (`model.safetensors`) is itself a FIFO,
        // the `metadata().is_file()` guard must skip it before `File::open` without
        // blocking for both prefixed and full (`None`) prewarming.
        #[cfg(unix)]
        {
            let fifo_dir = temp_dir("canonical_fifo");
            let fifo_path = fifo_dir.join("model.safetensors");
            let c_path = CString::new(fifo_path.as_os_str().as_encoded_bytes()).unwrap();
            let rc = unsafe { libc::mkfifo(c_path.as_ptr(), 0o600) };
            assert_eq!(rc, 0, "mkfifo failed: {}", std::io::Error::last_os_error());
            prewarm_tts_checkpoint(&fifo_dir, Some("decoder."));
            prewarm_tts_checkpoint(&fifo_dir, None);
            std::fs::remove_dir_all(&fifo_dir).ok();
        }
    }

    #[test]
    fn rejects_out_of_bounds_ranges_and_corrupt_canonical_checkpoint() {
        let dir = temp_dir("oob_and_corrupt");
        std::fs::write(dir.join("config.json"), "{}").unwrap();

        // 1. `safetensors_prefix_byte_ranges` must return `None` when any matching
        //    tensor's declared `data_offsets` exceed `file_len` (rather than clamping
        //    to EOF and reading partial/corrupt data).
        let oob_end_path = dir.join("oob_end.safetensors");
        let oob_end_header = serde_json::json!({
            "decoder.a.weight": {"dtype": "F32", "shape": [4], "data_offsets": [0, 16]},
            "decoder.oob.weight": {"dtype": "F32", "shape": [1020], "data_offsets": [16, 4096]},
        });
        write_synthetic_safetensors(&oob_end_path, &oob_end_header, 32);
        let mut oob_end_file = File::open(&oob_end_path).unwrap();
        assert_eq!(
            safetensors_prefix_byte_ranges(&mut oob_end_file, "decoder."),
            None,
            "matching tensor whose data_offsets end exceeds file_len must return None"
        );

        let oob_start_path = dir.join("oob_start.safetensors");
        let oob_start_header = serde_json::json!({
            "decoder.past_eof.weight": {"dtype": "F32", "shape": [16], "data_offsets": [64, 128]},
        });
        write_synthetic_safetensors(&oob_start_path, &oob_start_header, 32);
        let mut oob_start_file = File::open(&oob_start_path).unwrap();
        assert_eq!(
            safetensors_prefix_byte_ranges(&mut oob_start_file, "decoder."),
            None,
            "matching tensor whose data_offsets start >= file_len must return None"
        );

        let inverted_path = dir.join("inverted.safetensors");
        let inverted_header = serde_json::json!({
            "decoder.inverted.weight": {"dtype": "F32", "shape": [4], "data_offsets": [32, 16]},
        });
        write_synthetic_safetensors(&inverted_path, &inverted_header, 64);
        let mut inverted_file = File::open(&inverted_path).unwrap();
        assert_eq!(
            safetensors_prefix_byte_ranges(&mut inverted_file, "decoder."),
            None,
            "inverted data_offsets must return None"
        );

        let overflow_path = dir.join("overflow.safetensors");
        let overflow_header = serde_json::json!({
            "decoder.overflow.weight": {"dtype": "F32", "shape": [4], "data_offsets": [0, u64::MAX]},
        });
        write_synthetic_safetensors(&overflow_path, &overflow_header, 32);
        let mut overflow_file = File::open(&overflow_path).unwrap();
        assert_eq!(
            safetensors_prefix_byte_ranges(&mut overflow_file, "decoder."),
            None,
            "overflowing data_offsets must return None"
        );

        // 2. Both `Weights::load` and `Weights::load_with_prefix(..., Some("decoder."))`
        //    must reject a corrupt canonical `model.safetensors` immediately at header
        //    validation before any prewarm happens.
        let canonical = dir.join("model.safetensors");
        let bad_header = b"not valid json!!";
        let mut corrupt_bytes = Vec::new();
        corrupt_bytes.extend_from_slice(&(bad_header.len() as u64).to_le_bytes());
        corrupt_bytes.extend_from_slice(bad_header);
        corrupt_bytes.extend_from_slice(&[0u8; 64]);
        std::fs::write(&canonical, &corrupt_bytes).unwrap();

        let err_full = match Weights::load(&dir) {
            Ok(_) => panic!("Weights::load must reject corrupt canonical model.safetensors"),
            Err(e) => e,
        };
        assert!(
            err_full.reason.contains("Failed to load safetensors"),
            "unexpected error for full load of corrupt safetensors: {}",
            err_full.reason
        );

        let err_prefixed = match Weights::load_with_prefix(&dir, Some("decoder.")) {
            Ok(_) => {
                panic!("Weights::load_with_prefix must reject corrupt canonical model.safetensors")
            }
            Err(e) => e,
        };
        assert!(
            err_prefixed.reason.contains("Failed to load safetensors"),
            "unexpected error for prefixed load of corrupt safetensors: {}",
            err_prefixed.reason
        );

        // Also verify truncated-payload canonical `model.safetensors` (header declares
        // data_offsets beyond EOF) is rejected immediately by both entry points.
        write_synthetic_safetensors(&canonical, &oob_end_header, 32);
        let err_trunc_full = match Weights::load(&dir) {
            Ok(_) => panic!("Weights::load must reject truncated canonical model.safetensors"),
            Err(e) => e,
        };
        assert!(
            err_trunc_full.reason.contains("Failed to load safetensors"),
            "unexpected error for full load of truncated safetensors: {}",
            err_trunc_full.reason
        );

        let err_trunc_prefixed = match Weights::load_with_prefix(&dir, Some("decoder.")) {
            Ok(_) => panic!(
                "Weights::load_with_prefix must reject truncated canonical model.safetensors"
            ),
            Err(e) => e,
        };
        assert!(
            err_trunc_prefixed
                .reason
                .contains("Failed to load safetensors"),
            "unexpected error for prefixed load of truncated safetensors: {}",
            err_trunc_prefixed.reason
        );

        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn empty_prefix_bounds_prewarm_to_declared_ranges_and_load_defers_reads() {
        // 1. Trailing junk bytes past the last declared tensor must be ignored
        //    both by `safetensors_prefix_byte_ranges(..., "")` and by full
        //    (`tensor_prefix = None`) `prewarm_tts_checkpoint`.
        let trailing_dir = temp_dir("trailing_junk");
        let trailing_path = trailing_dir.join("model.safetensors");
        let header = serde_json::json!({
            "__metadata__": {"format": "pt"},
            "decoder.a.weight": {"dtype": "F32", "shape": [256], "data_offsets": [0, 1024]},
            "encoder.b.weight": {"dtype": "F32", "shape": [256], "data_offsets": [1024, 2048]},
        });
        let declared_bytes = 2048u64;
        let trailing_junk = 131_072usize;
        let data_start = write_synthetic_safetensors(
            &trailing_path,
            &header,
            declared_bytes as usize + trailing_junk,
        );

        let mut f = File::open(&trailing_path).unwrap();
        assert_eq!(
            safetensors_prefix_byte_ranges(&mut f, ""),
            Some(vec![(data_start, data_start + declared_bytes)]),
            "empty prefix must cover only declared tensor byte ranges and ignore trailing bytes"
        );
        let _ = take_prewarm_log_for_test();
        let bytes_read = prewarm_tts_checkpoint(&trailing_dir, None);
        assert_eq!(
            bytes_read, declared_bytes,
            "full prewarm must read only declared tensor bytes, never trailing bytes"
        );
        assert_eq!(
            take_prewarm_log_for_test(),
            vec![(trailing_dir.clone(), declared_bytes)]
        );

        // Out-of-bounds declared tensor extents must also bail out under empty prefix `""`.
        let oob_path = trailing_dir.join("oob.safetensors");
        let oob_header = serde_json::json!({
            "a.weight": {"dtype": "F32", "shape": [4], "data_offsets": [0, 16]},
            "b.weight": {"dtype": "F32", "shape": [1020], "data_offsets": [16, 4096]},
        });
        write_synthetic_safetensors(&oob_path, &oob_header, 32);
        let mut oob_f = File::open(&oob_path).unwrap();
        assert_eq!(
            safetensors_prefix_byte_ranges(&mut oob_f, ""),
            None,
            "empty prefix must reject files with out-of-bounds declared tensor extents"
        );
        std::fs::remove_dir_all(&trailing_dir).ok();

        // 2. `Weights::load` and `Weights::load_with_prefix` must defer page-cache
        //    prewarming and keep tensor payloads lazy until `prewarm()` or GPU eval.
        let dir = temp_dir("deferred_prewarm");
        std::fs::write(dir.join("config.json"), "{}").unwrap();
        write_synthetic_safetensors(
            &dir.join("model.safetensors"),
            &header,
            declared_bytes as usize,
        );

        let _ = take_prewarm_log_for_test();
        let w = Weights::load(&dir).unwrap();
        assert!(
            take_prewarm_log_for_test().is_empty(),
            "Weights::load must not prewarm checkpoint payloads eagerly"
        );
        for (name, arr) in &w.tensors {
            assert!(
                !arr.is_available(),
                "tensor {name} must stay lazy until prewarm/eval"
            );
        }
        w.prewarm();
        assert_eq!(
            take_prewarm_log_for_test(),
            vec![(dir.clone(), declared_bytes)],
            "Weights::prewarm must read declared bytes once explicitly invoked"
        );
        let refs: Vec<&MxArray> = w.tensors.values().collect();
        eval_chunks(&refs).unwrap();
        for (name, arr) in &w.tensors {
            assert!(
                arr.is_available(),
                "tensor {name} must be available after eval_chunks"
            );
        }

        let _ = take_prewarm_log_for_test();
        let w_pref = Weights::load_with_prefix(&dir, Some("decoder.")).unwrap();
        assert!(
            take_prewarm_log_for_test().is_empty(),
            "Weights::load_with_prefix must not prewarm eagerly"
        );
        for (name, arr) in &w_pref.tensors {
            assert!(
                !arr.is_available(),
                "prefixed tensor {name} must stay lazy until eval"
            );
        }
        w_pref.prewarm();
        assert_eq!(
            take_prewarm_log_for_test(),
            vec![(dir.clone(), 1024)],
            "prefixed Weights::prewarm must read only matching tensor bytes"
        );

        let w_test = Weights::from_tensors_for_test(HashMap::new());
        w_test.prewarm();
        assert!(take_prewarm_log_for_test().is_empty());

        std::fs::remove_dir_all(&dir).ok();
    }
}
