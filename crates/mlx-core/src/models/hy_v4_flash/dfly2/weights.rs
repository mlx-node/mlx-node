//! Streaming mixed-quant loader and header-only memory estimator for
//! `HY4DFlyDraftModel` (`model.safetensors`, 88 tensors for 3-layer B6).
//!
//! Mixed quantization layout (always enabled, zero env flags, matching
//! `mtp_weights.rs`):
//! - Routed experts (`gate_up_proj`, `down_proj`): **Affine-4 g64** (`AffineExperts`,
//!   quantized 32 experts per batch directly from raw BF16 bytes).
//! - All 2-D BF16 projections (`mtp_fusion.eh_proj`, `self_attn.*`,
//!   `mlp.routed_expert_*`, `mlp.shared_experts.*`, `hidden_correction.*`,
//!   and `kv_b_proj` pre-split into `k_b [H*kv_lora, qk_nope]` and
//!   `v_b [H*v_head, kv_lora]`): **SymQ8 g32** (`Dense::SymQ8`), with
//!   same-input projections fused via zero-copy `fuse_qmm_rows` views.
//! - All RMSNorms, `mtp_fusion.gate`, router weights/bias, sinks, and
//!   attentive-correction biases: **F32**.

use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

use napi::{Error, Result};
use serde::Deserialize;

use super::config::Dfly2Config;
use crate::array::{DType, MxArray};
use crate::cache_limit::{CacheLimitGuard, coordinator};
use crate::models::hy_v4_flash::config::HyV4FlashConfig;
use crate::models::hy_v4_flash::moe::{AffineExperts, AffineProj};
use crate::models::hy_v4_flash::weights::{
    Dense, fuse_qmm_rows, quantize_affine4_from_bf16_raw, quantize_sym_q8_from_bf16_raw,
};

const MAX_HEADER_BYTES: usize = 100_000_000;
const EXPERT_BATCH: usize = 32;
const EXPERT_GROUP: i32 = 64;
const EXPERT_BITS: i32 = 4;

fn bad(msg: impl std::fmt::Display) -> Error {
    Error::from_reason(format!("Hy4 DFly2 weights: {msg}"))
}

#[derive(Debug, Clone, Deserialize)]
struct StTensorInfo {
    dtype: String,
    shape: Vec<usize>,
    data_offsets: [u64; 2],
}

impl StTensorInfo {
    fn dtype_bytes(&self) -> Result<u64> {
        match self.dtype.as_str() {
            "F32" | "I32" | "U32" => Ok(4),
            "F16" | "BF16" => Ok(2),
            "U8" | "I8" | "BOOL" | "F8_E4M3" => Ok(1),
            "F64" | "I64" => Ok(8),
            other => Err(bad(format!("unsupported safetensors dtype '{other}'"))),
        }
    }

    fn numel(&self) -> Result<u64> {
        self.shape.iter().try_fold(1u64, |acc, &d| {
            acc.checked_mul(d as u64)
                .ok_or_else(|| bad("tensor element count overflows u64"))
        })
    }

    fn byte_len(&self) -> Result<u64> {
        self.data_offsets[1]
            .checked_sub(self.data_offsets[0])
            .ok_or_else(|| bad("negative safetensors data_offsets"))
    }
}

struct StHeader {
    path: PathBuf,
    data_offset: u64,
    tensors: HashMap<String, StTensorInfo>,
}

fn open_safetensors_file(dir: &Path) -> Result<(PathBuf, File)> {
    let model_st = dir.join("model.safetensors");
    match File::open(&model_st) {
        Ok(file) => return Ok((model_st, file)),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
        Err(e) => return Err(bad(format!("failed to open {}: {e}", model_st.display()))),
    }
    let weights_st = dir.join("weights.safetensors");
    match File::open(&weights_st) {
        Ok(file) => Ok((weights_st, file)),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Err(bad(format!(
            "no model.safetensors or weights.safetensors found in {}",
            dir.display()
        ))),
        Err(e) => Err(bad(format!("failed to open {}: {e}", weights_st.display()))),
    }
}

fn read_header_from_file(path: PathBuf, file: &mut File) -> Result<StHeader> {
    let meta = file
        .metadata()
        .map_err(|e| bad(format!("failed to stat {}: {e}", path.display())))?;
    if !meta.is_file() {
        return Err(bad(format!("{} is not a regular file", path.display())));
    }
    let file_len = meta.len();
    file.seek(SeekFrom::Start(0))
        .map_err(|e| bad(format!("failed to seek {}: {e}", path.display())))?;
    let mut len_buf = [0u8; 8];
    file.read_exact(&mut len_buf)
        .map_err(|e| bad(format!("failed to read safetensors header length: {e}")))?;
    let header_len = u64::from_le_bytes(len_buf) as usize;
    if header_len == 0 || header_len > MAX_HEADER_BYTES {
        return Err(bad(format!(
            "invalid safetensors header length {header_len}"
        )));
    }
    let data_offset = 8u64
        .checked_add(header_len as u64)
        .ok_or_else(|| bad("safetensors header offset overflow"))?;
    if data_offset > file_len {
        return Err(bad(format!(
            "safetensors header ({data_offset} B) exceeds file size ({file_len} B)"
        )));
    }
    let mut hdr_bytes = vec![0u8; header_len];
    file.read_exact(&mut hdr_bytes)
        .map_err(|e| bad(format!("failed to read safetensors header: {e}")))?;
    let val: serde_json::Value = serde_json::from_slice(&hdr_bytes)
        .map_err(|e| bad(format!("invalid safetensors header JSON: {e}")))?;
    let obj = val
        .as_object()
        .ok_or_else(|| bad("safetensors header is not a JSON object"))?;
    let mut tensors = HashMap::with_capacity(obj.len());
    for (name, v) in obj {
        if name == "__metadata__" {
            continue;
        }
        let info: StTensorInfo = serde_json::from_value(v.clone())
            .map_err(|e| bad(format!("invalid header entry '{name}': {e}")))?;
        let expect_bytes = info
            .numel()?
            .checked_mul(info.dtype_bytes()?)
            .ok_or_else(|| bad(format!("'{name}': byte size overflow")))?;
        let got_bytes = info.byte_len()?;
        if expect_bytes != got_bytes {
            return Err(bad(format!(
                "'{name}': header expects {expect_bytes} bytes, offsets span {got_bytes}"
            )));
        }
        let end = data_offset
            .checked_add(info.data_offsets[1])
            .ok_or_else(|| bad(format!("'{name}': file offset overflow")))?;
        if end > file_len {
            return Err(bad(format!(
                "'{name}': data end {end} exceeds file size {file_len}"
            )));
        }
        tensors.insert(name.clone(), info);
    }
    Ok(StHeader {
        path,
        data_offset,
        tensors,
    })
}

/// Validated, file-descriptor-pinned DFly2 checkpoint snapshot.
///
/// Reads `config.json` once, validates compatibility against the target model,
/// opens `model.safetensors` once, validates the full header/tensor inventory,
/// and pins that exact open `File` descriptor across memory admission and
/// weight streaming so concurrent on-disk edits cannot cause a TOCTOU mismatch.
pub struct Dfly2Snapshot {
    pub cfg: Dfly2Config,
    hdr: StHeader,
    file: File,
    cuda_expert_format: CudaDfly2ExpertFormat,
    pub estimated_bytes: u64,
}

impl Dfly2Snapshot {
    /// Reads & validates `config.json` against `target`, opens `model.safetensors`
    /// once, validates its header & tensor inventory, and computes exact
    /// mixed-quant resident bytes from that pinned file descriptor.
    pub fn open(dir: &Path, target: &HyV4FlashConfig) -> Result<Self> {
        let cfg = Dfly2Config::load(dir)?;
        cfg.validate_against_target(target)?;
        let (st_path, mut file) = open_safetensors_file(dir)?;
        let hdr = read_header_from_file(st_path, &mut file)?;
        let cuda_expert_format = cuda_dfly2_expert_format()?;
        let estimated_bytes = estimate_resident_bytes_from(&cfg, &hdr, cuda_expert_format)?;
        Ok(Self {
            cfg,
            hdr,
            file,
            cuda_expert_format,
            estimated_bytes,
        })
    }
}

/// Slot-0 `mtp_fusion` weights.
pub struct Dfly2MtpFusionWeights {
    pub enorm: MxArray, // [D] F32
    pub hnorm: MxArray, // [D] F32
    pub gate: MxArray,  // [D] F32
    pub eh_proj: Dense, // [D, 2*D] SymQ8 (or BF16 in test)
}

/// One DFly2 draft layer's Gated MLA attention weights.
pub struct Dfly2AttnWeights {
    pub q_a_proj: Dense,           // [q_lora, D] SymQ8 (or BF16 in test)
    pub q_a_layernorm: MxArray,    // [q_lora] F32
    pub q_b_proj: Dense,           // [H * head_qk, q_lora] SymQ8 (or BF16 in test)
    pub kv_a_proj_with_mqa: Dense, // [kv_lora + rope, D] SymQ8 (or BF16 in test)
    pub kv_a_layernorm: MxArray,   // [kv_lora] F32
    /// Pre-split transposed `kv_b_proj[:, :qk_nope, :].T`: `[H * kv_lora, qk_nope]`
    /// SymQ8 (or BF16 in test), exact layout of `hy_v4_flash::AttnWeights::k_b`.
    pub k_b: Dense,
    /// Pre-split `kv_b_proj[:, qk_nope:, :]`: `[H * v_head, kv_lora]`
    /// SymQ8 (or BF16 in test), exact layout of `hy_v4_flash::AttnWeights::v_b`.
    pub v_b: Dense,
    pub linear_gate: Dense,      // [H * v_head, D] SymQ8 (or BF16 in test)
    pub o_proj: Dense,           // [D, H * v_head] SymQ8 (or BF16 in test)
    pub post_proj_norm: MxArray, // [D] F32
    pub learnable_sink_param: MxArray, // [H] F32
    /// Fused `[q_a_proj ; kv_a_proj_with_mqa ; linear_gate]` SymQ8 projection
    /// (zero-copy `row_range` views replace the three fields; 1.00x RAM).
    pub q_kv_gate: Option<Dense>,
}

impl Dfly2AttnWeights {
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn fuse(&mut self) -> Result<()> {
        self.fuse_inner()
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn fuse(&mut self) -> Result<()> {
        self.fuse_inner()
    }

    fn fuse_inner(&mut self) -> Result<()> {
        if let Some((fused, mut views)) =
            fuse_qmm_rows(&[&self.q_a_proj, &self.kv_a_proj_with_mqa, &self.linear_gate])?
        {
            let linear_gate = views.pop().ok_or_else(|| bad("missing linear_gate view"))?;
            let kv_a = views.pop().ok_or_else(|| bad("missing kv_a view"))?;
            let q_a = views.pop().ok_or_else(|| bad("missing q_a view"))?;
            self.q_a_proj = q_a;
            self.kv_a_proj_with_mqa = kv_a;
            self.linear_gate = linear_gate;
            self.q_kv_gate = Some(fused);
        }
        Ok(())
    }
}

/// Environment variable selecting CUDA routed-expert quantization format for
/// DFly2 draft models: `"nvfp4"` (default, `9/16 B/param`) or `"symq8"`
/// (`17/16 B/param`, higher fidelity).
pub const DFLY2_EXPERTS_ENV: &str = "MLX_HY4_DFLY2_EXPERTS";

mod cuda_expert_format_vis {
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    pub enum CudaDfly2ExpertFormat {
        #[default]
        Nvfp4,
        SymQ8,
    }
}

#[cfg(not(feature = "test-hooks"))]
pub(crate) use cuda_expert_format_vis::CudaDfly2ExpertFormat;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub use cuda_expert_format_vis::CudaDfly2ExpertFormat;

/// Pure parser for [`DFLY2_EXPERTS_ENV`]: `"nvfp4"` or unset/blank -> `Nvfp4`,
/// `"symq8"` -> `SymQ8`.
#[cfg(not(feature = "test-hooks"))]
pub(crate) fn parse_cuda_dfly2_expert_format(raw: Option<&str>) -> Result<CudaDfly2ExpertFormat> {
    parse_cuda_dfly2_expert_format_inner(raw)
}

/// Pure parser for [`DFLY2_EXPERTS_ENV`]: `"nvfp4"` or unset/blank -> `Nvfp4`,
/// `"symq8"` -> `SymQ8`.
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn parse_cuda_dfly2_expert_format(raw: Option<&str>) -> Result<CudaDfly2ExpertFormat> {
    parse_cuda_dfly2_expert_format_inner(raw)
}

fn parse_cuda_dfly2_expert_format_inner(raw: Option<&str>) -> Result<CudaDfly2ExpertFormat> {
    let Some(v) = raw.map(str::trim).filter(|v| !v.is_empty()) else {
        return Ok(CudaDfly2ExpertFormat::Nvfp4);
    };
    if v.eq_ignore_ascii_case("nvfp4") {
        Ok(CudaDfly2ExpertFormat::Nvfp4)
    } else if v.eq_ignore_ascii_case("symq8") {
        Ok(CudaDfly2ExpertFormat::SymQ8)
    } else {
        Err(bad(format!(
            "{DFLY2_EXPERTS_ENV}={v:?}: expected 'nvfp4' or 'symq8'"
        )))
    }
}

pub(crate) fn cuda_dfly2_expert_format() -> Result<CudaDfly2ExpertFormat> {
    parse_cuda_dfly2_expert_format(std::env::var(DFLY2_EXPERTS_ENV).ok().as_deref())
}

/// Maximum power-of-2 prescale applied to DFly2 routed expert weights before MLX
/// native NVFP4 g16 quantization (`mlx_quantize(..., "nvfp4")`, `global_scale = 1`).
///
/// Real DFly2 `[1536, 1536]` routed experts have per-16-group `amax ~ 0.014-0.045`,
/// where `amax / 6.0` falls into FP8 E4M3 subnormal (`< 0.015625`) or underflows to
/// `0.0` (`< 0.00586`). Multiplying BF16 weights by an exact power-of-2 prescale
/// chosen via [`select_nvfp4_prescale`] only shifts the 8-bit exponent with zero
/// mantissa rounding and keeps small weights inside E4M3 normal range `[2^-6, 448.0]`
/// without clipping large finite outliers.
#[cfg(not(feature = "test-hooks"))]
pub(crate) const DFLY2_NVFP4_EXPERT_SCALE: f32 = 64.0;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub const DFLY2_NVFP4_EXPERT_SCALE: f32 = 64.0;

/// Maximum finite magnitude representable in NVFP4 g16 (`max E4M3 = 448.0`,
/// `max E2M1 = 6.0` -> `448.0 * 6.0 = 2688.0`).
const NVFP4_MAX_REPR: f32 = 448.0 * 6.0;

/// Scans raw little-endian BF16 bytes, rejecting any NaN/Inf and returning the
/// exact maximum finite magnitude (`0.0` for empty input).
#[cfg(not(feature = "test-hooks"))]
pub(crate) fn bf16_raw_max_abs(raw: &[u8]) -> Result<f32> {
    bf16_raw_max_abs_inner(raw)
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn bf16_raw_max_abs(raw: &[u8]) -> Result<f32> {
    bf16_raw_max_abs_inner(raw)
}

fn bf16_raw_max_abs_inner(raw: &[u8]) -> Result<f32> {
    if !raw.len().is_multiple_of(2) {
        return Err(bad(format!(
            "BF16 raw buffer length {} is not a multiple of 2",
            raw.len()
        )));
    }
    let mut max_mag_bits: u16 = 0;
    for &[lo, hi] in raw.as_chunks::<2>().0 {
        let bits = u16::from_le_bytes([lo, hi]);
        if (bits & 0x7f80) == 0x7f80 {
            return Err(bad(format!(
                "non-finite BF16 value (0x{bits:04x}) in routed expert tensor"
            )));
        }
        let mag = bits & 0x7fff;
        if mag > max_mag_bits {
            max_mag_bits = mag;
        }
    }
    Ok(f32::from_bits(u32::from(max_mag_bits) << 16))
}

/// Picks the largest power-of-2 prescale in `[64, 32, 16, 8, 4, 2, 1]` such
/// that `max_abs * scale <= 2688.0` (`448.0 * 6.0`), rejecting non-finite
/// values or outliers above `2688.0`.
#[cfg(not(feature = "test-hooks"))]
pub(crate) fn select_nvfp4_prescale(max_abs: f32) -> Result<f32> {
    select_nvfp4_prescale_inner(max_abs)
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn select_nvfp4_prescale(max_abs: f32) -> Result<f32> {
    select_nvfp4_prescale_inner(max_abs)
}

fn select_nvfp4_prescale_inner(max_abs: f32) -> Result<f32> {
    if !max_abs.is_finite() || max_abs < 0.0 {
        return Err(bad(format!(
            "invalid NVFP4 expert max_abs {max_abs}: expected finite non-negative value"
        )));
    }
    if max_abs > NVFP4_MAX_REPR {
        return Err(bad(format!(
            "routed expert max_abs {max_abs} exceeds NVFP4 representable range ({NVFP4_MAX_REPR})"
        )));
    }
    for &scale in &[DFLY2_NVFP4_EXPERT_SCALE, 32.0, 16.0, 8.0, 4.0, 2.0, 1.0] {
        if max_abs * scale <= NVFP4_MAX_REPR {
            return Ok(scale);
        }
    }
    Ok(1.0)
}

fn scan_bf16_tensor_max_abs(file: &mut File, abs_offset: u64, byte_len: u64) -> Result<f32> {
    const CHUNK_BYTES: usize = 4 * 1024 * 1024;
    file.seek(SeekFrom::Start(abs_offset)).map_err(|err| {
        bad(format!(
            "seek to {abs_offset} for BF16 max_abs scan failed: {err}"
        ))
    })?;
    let mut rem = byte_len;
    let buf_len = usize::try_from(rem.min(CHUNK_BYTES as u64)).unwrap_or(CHUNK_BYTES);
    let mut buf = vec![0u8; buf_len];
    let mut max_abs = 0.0f32;
    while rem > 0 {
        let take = usize::try_from(rem.min(buf.len() as u64)).unwrap_or(buf.len());
        file.read_exact(&mut buf[..take]).map_err(|err| {
            bad(format!(
                "read {take} bytes for BF16 max_abs scan failed: {err}"
            ))
        })?;
        let chunk_max = bf16_raw_max_abs(&buf[..take])?;
        if chunk_max > max_abs {
            max_abs = chunk_max;
        }
        rem -= take as u64;
    }
    Ok(max_abs)
}

/// Routed experts held whole as NVFP4 g16 codes (`uint32`) + E4M3 scales (`uint8`),
/// matching `validate_routed_banks` (`mode == 0`) in `crates/mlx-sys/src/cuda/hy4/moe.cpp`.
pub struct Nvfp4Experts {
    pub gate_w: MxArray, // [E, ff, lat / 8] uint32
    pub gate_s: MxArray, // [E, ff, lat / 16] uint8 (E4M3)
    pub up_w: MxArray,   // [E, ff, lat / 8] uint32
    pub up_s: MxArray,   // [E, ff, lat / 16] uint8 (E4M3)
    pub down_w: MxArray, // [E, lat, ff / 8] uint32
    pub down_s: MxArray, // [E, lat, ff / 16] uint8 (E4M3)
    /// Checked power-of-2 prescale factor baked into the quantized weights
    /// (chosen per layer via [`select_nvfp4_prescale`]); cancelled on the fly by
    /// scaling `z` by `1 / scale` and `route_scale` by `1 / scale`.
    pub scale: f32,
}

impl Nvfp4Experts {
    pub fn nbytes(&self) -> usize {
        self.gate_w.nbytes()
            + self.gate_s.nbytes()
            + self.up_w.nbytes()
            + self.up_s.nbytes()
            + self.down_w.nbytes()
            + self.down_s.nbytes()
    }

    /// Promotes any host-backed CUDA arrays to GPU device memory (`device == 0`).
    pub fn ensure_cuda_device(&mut self) -> Result<usize> {
        if !crate::accelerator::cuda_ops_available() {
            return Ok(0);
        }
        Ok(self.gate_w.promote_cuda_device()?
            + self.gate_s.promote_cuda_device()?
            + self.up_w.promote_cuda_device()?
            + self.up_s.promote_cuda_device()?
            + self.down_w.promote_cuda_device()?
            + self.down_s.promote_cuda_device()?)
    }
}

/// Routed experts held whole as SymQ8 g32 packed codes (`uint32`, 4 offset-binary
/// `s8 ^ 0x80` bytes per `u32`) + `Float16` scales, matching `validate_routed_banks`
/// (`mode == 1`) in `crates/mlx-sys/src/cuda/hy4/moe.cpp`.
pub struct SymQ8Experts {
    pub gate_w: MxArray, // [E, ff, lat / 4] uint32
    pub gate_s: MxArray, // [E, ff, lat / 32] float16
    pub up_w: MxArray,   // [E, ff, lat / 4] uint32
    pub up_s: MxArray,   // [E, ff, lat / 32] float16
    pub down_w: MxArray, // [E, lat, ff / 4] uint32
    pub down_s: MxArray, // [E, lat, ff / 32] float16
}

impl SymQ8Experts {
    pub fn nbytes(&self) -> usize {
        self.gate_w.nbytes()
            + self.gate_s.nbytes()
            + self.up_w.nbytes()
            + self.up_s.nbytes()
            + self.down_w.nbytes()
            + self.down_s.nbytes()
    }

    /// Promotes any host-backed CUDA arrays to GPU device memory (`device == 0`).
    pub fn ensure_cuda_device(&mut self) -> Result<usize> {
        if !crate::accelerator::cuda_ops_available() {
            return Ok(0);
        }
        Ok(self.gate_w.promote_cuda_device()?
            + self.gate_s.promote_cuda_device()?
            + self.up_w.promote_cuda_device()?
            + self.up_s.promote_cuda_device()?
            + self.down_w.promote_cuda_device()?
            + self.down_s.promote_cuda_device()?)
    }
}

/// Whether routed experts should use CUDA-native formats (`Nvfp4` or `SymQ8`) on
/// this host: requires CUDA without Metal and `lat`, `ff` >= 64 multiples of 64
/// (the precondition of `hy4::moe_routed_few` / `hy4::moe_routed_prefill`).
pub(crate) fn should_use_cuda_experts(lat: usize, ff: usize) -> bool {
    crate::accelerator::cuda_ops_available()
        && !crate::accelerator::host_has_metal()
        && lat >= 64
        && lat.is_multiple_of(64)
        && ff >= 64
        && ff.is_multiple_of(64)
}

/// Quantizes raw little-endian BF16 `[cnt, rows, k]` bytes (`k % 16 == 0`)
/// into MLX native NVFP4 g16 `(w, scales)` with checked power-of-2 prescale
/// `scale`, where `w` is `[cnt, rows, k / 8]` `uint32` and `scales` is
/// `[cnt, rows, k / 16]` `uint8` (E4M3).
#[cfg(not(feature = "test-hooks"))]
pub(crate) fn quantize_nvfp4_from_bf16_raw(
    raw: &[u8],
    cnt: usize,
    rows: usize,
    k: usize,
    scale: f32,
) -> Result<(MxArray, MxArray)> {
    quantize_nvfp4_from_bf16_raw_inner(raw, cnt, rows, k, scale)
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn quantize_nvfp4_from_bf16_raw(
    raw: &[u8],
    cnt: usize,
    rows: usize,
    k: usize,
    scale: f32,
) -> Result<(MxArray, MxArray)> {
    quantize_nvfp4_from_bf16_raw_inner(raw, cnt, rows, k, scale)
}

fn quantize_nvfp4_from_bf16_raw_inner(
    raw: &[u8],
    cnt: usize,
    rows: usize,
    k: usize,
    scale: f32,
) -> Result<(MxArray, MxArray)> {
    if cnt == 0 || rows == 0 || k == 0 || !k.is_multiple_of(16) {
        return Err(bad(format!(
            "NVFP4 requant shape [{cnt}, {rows}, {k}] requires non-zero dims and k % 16 == 0"
        )));
    }
    if !scale.is_finite() || scale <= 0.0 {
        return Err(bad(format!(
            "NVFP4 requant invalid prescale {scale}: expected finite positive value"
        )));
    }
    let expected_bytes = cnt
        .checked_mul(rows)
        .and_then(|n| n.checked_mul(k))
        .and_then(|n| n.checked_mul(2))
        .ok_or_else(|| bad("NVFP4 requant byte count overflow"))?;
    if raw.len() != expected_bytes {
        return Err(bad(format!(
            "NVFP4 requant expected {expected_bytes} BF16 bytes for [{cnt}, {rows}, {k}], got {}",
            raw.len()
        )));
    }
    let u16s = bf16_bytes_to_u16(raw);
    let mut arr = MxArray::from_bfloat16(&u16s, &[cnt as i64, rows as i64, k as i64])?;
    arr.promote_cuda_device()?;
    // Exact power-of-2 prescale in BF16 shifts only the exponent with zero mantissa
    // rounding, preventing FP8 E4M3 scale underflow on small routed expert weights.
    let arr = if scale != 1.0 {
        arr.mul_scalar(f64::from(scale))?
    } else {
        arr
    };
    let mut out_q: *mut mlx_sys::mlx_array = std::ptr::null_mut();
    let mut out_s: *mut mlx_sys::mlx_array = std::ptr::null_mut();
    let mut out_b: *mut mlx_sys::mlx_array = std::ptr::null_mut();
    // SAFETY: `arr` is a live array for the call; `out_q`/`out_s`/`out_b` are valid out pointers.
    let ok = unsafe {
        mlx_sys::mlx_quantize(
            arr.as_raw_ptr(),
            16,
            4,
            c"nvfp4".as_ptr(),
            &mut out_q,
            &mut out_s,
            &mut out_b,
        )
    };
    if !ok || out_q.is_null() || out_s.is_null() {
        return Err(bad(format!(
            "NVFP4 quantize of [{cnt}, {rows}, {k}] failed"
        )));
    }
    if !out_b.is_null() {
        let _ = MxArray::from_handle(out_b, "hy_v4_flash dfly2 nvfp4 unexpected bias");
        return Err(bad("NVFP4 quantize unexpectedly emitted biases"));
    }
    let mut w = MxArray::from_handle(out_q, "hy_v4_flash dfly2 nvfp4 codes")?;
    let mut s = MxArray::from_handle(out_s, "hy_v4_flash dfly2 nvfp4 scales")?;
    MxArray::eval_arrays_with_context(&[&w, &s], "hy_v4_flash dfly2 nvfp4 quantize")?;
    w.promote_cuda_device()?;
    s.promote_cuda_device()?;
    let want_w = [cnt as i64, rows as i64, (k / 8) as i64];
    let want_s = [cnt as i64, rows as i64, (k / 16) as i64];
    if w.dtype()? != DType::Uint32
        || w.shape()?.as_ref() != want_w
        || s.dtype()? != DType::Uint8
        || s.shape()?.as_ref() != want_s
    {
        return Err(bad(format!(
            "NVFP4 quantize output mismatch: w {:?} {:?}, s {:?} {:?}; expected u32 {:?} and u8 {:?}",
            w.dtype()?,
            w.shape()?.as_ref(),
            s.dtype()?,
            s.shape()?.as_ref(),
            want_w,
            want_s,
        )));
    }
    Ok((w, s))
}

/// Routed experts storage for a DFly2 layer.
pub enum Dfly2Experts {
    /// Production mixed-quant storage (Metal / non-CUDA): Affine-4 g64 `[gate, up, down]`.
    Affine4(AffineExperts),
    /// Production CUDA mixed-quant storage: NVFP4 g16 `[gate, up, down]` (`9/16 B/param`).
    Nvfp4(Nvfp4Experts),
    /// Optional high-precision CUDA storage (`MLX_HY4_DFLY2_EXPERTS=symq8`):
    /// SymQ8 g32 `[gate, up, down]` (`17/16 B/param`).
    SymQ8(SymQ8Experts),
    /// Test-only exact BF16 reference storage (`mlx_hy4_bf16_routed_decode`).
    #[cfg(feature = "test-hooks")]
    Bf16 {
        /// Fused `[E, 2 * ff, latent]` BF16 (`[:ff]` = gate, `[ff:]` = up).
        gate_up: MxArray,
        /// `[E, latent, ff]` BF16.
        down: MxArray,
    },
}

impl Dfly2Experts {
    pub fn nbytes(&self) -> usize {
        match self {
            Self::Affine4(a) => a.nbytes(),
            Self::Nvfp4(nv) => nv.nbytes(),
            Self::SymQ8(q8) => q8.nbytes(),
            #[cfg(feature = "test-hooks")]
            Self::Bf16 { gate_up, down } => gate_up.nbytes() + down.nbytes(),
        }
    }
}

/// One DFly2 draft layer's LatentMoE weights.
pub struct Dfly2MoeWeights {
    pub gate: Dense,                // [E, D] F32
    pub expert_bias: MxArray,       // [E] F32
    pub expert_bias_host: Vec<f32>, // [E] host copy for non-Metal fallback
    pub routed_down: Dense,         // [latent, D] SymQ8 (or BF16 in test)
    pub routed_up: Dense,           // [D, latent] SymQ8 (or BF16 in test)
    pub experts: Dfly2Experts,
    pub shared_gate: Dense,           // [ff, D] SymQ8 (or BF16 in test)
    pub shared_up: Dense,             // [ff, D] SymQ8 (or BF16 in test)
    pub shared_down: Dense,           // [D, ff] SymQ8 (or BF16 in test)
    pub combine_output_norm: MxArray, // [D] F32
    /// Fused `[routed_down ; shared_gate ; shared_up]` SymQ8 projection
    /// (zero-copy `row_range` views replace the three fields; 1.00x RAM).
    pub down_shared_gu: Option<Dense>,
}

impl Dfly2MoeWeights {
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn fuse(&mut self) -> Result<()> {
        self.fuse_inner()
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn fuse(&mut self) -> Result<()> {
        self.fuse_inner()
    }

    fn fuse_inner(&mut self) -> Result<()> {
        if let Some((fused, mut views)) =
            fuse_qmm_rows(&[&self.routed_down, &self.shared_gate, &self.shared_up])?
        {
            let shared_up = views.pop().ok_or_else(|| bad("missing shared_up view"))?;
            let shared_gate = views.pop().ok_or_else(|| bad("missing shared_gate view"))?;
            let routed_down = views.pop().ok_or_else(|| bad("missing routed_down view"))?;
            self.routed_down = routed_down;
            self.shared_gate = shared_gate;
            self.shared_up = shared_up;
            self.down_shared_gu = Some(fused);
        }
        Ok(())
    }
}

/// One DFly2 transformer layer.
pub struct Dfly2LayerWeights {
    pub input_layernorm: MxArray, // [D] F32
    pub self_attn: Dfly2AttnWeights,
    pub post_attention_layernorm: MxArray, // [D] F32
    pub mlp: Dfly2MoeWeights,
}

/// AttentiveCorrection sub-module inside `hidden_correction`.
pub struct Dfly2AttentiveCorrectionWeights {
    pub q_in: Dense,             // [q_lora, 2*D] SymQ8 (or BF16 in test)
    pub q_a_layernorm: MxArray,  // [q_lora] F32
    pub q_b_proj: Dense,         // [H * head_qk, q_lora] SymQ8 (or BF16 in test)
    pub kv_in: Dense,            // [kv_lora + rope, 2*D] SymQ8 (or BF16 in test)
    pub kv_a_layernorm: MxArray, // [kv_lora] F32
    /// Pre-split transposed `kv_b_proj[:, :qk_nope, :].T`: `[H * kv_lora, qk_nope]`
    /// SymQ8 (or BF16 in test), exact layout of `hy_v4_flash::AttnWeights::k_b`.
    pub k_b: Dense,
    /// Pre-split `kv_b_proj[:, qk_nope:, :]`: `[H * v_head, kv_lora]`
    /// SymQ8 (or BF16 in test), exact layout of `hy_v4_flash::AttnWeights::v_b`.
    pub v_b: Dense,
    pub o_proj: Dense,                 // [D, H * v_head] SymQ8 (or BF16 in test)
    pub learnable_sink_param: MxArray, // [H] F32
    pub block_gate: Dense,             // [H, 2*D] SymQ8 (or BF16 in test)
    pub block_gate_bias: MxArray,      // [H, max_slots] F32
    pub block_rel_bias: MxArray,       // [H, max_slots] F32
    pub block_sink: MxArray,           // [H] F32
}

/// Sequential `hidden_correction` module weights.
pub struct Dfly2HiddenCorrectionWeights {
    pub hidden_norm: MxArray, // [D] F32
    pub embed_norm: MxArray,  // [D] F32
    pub gate_proj: Dense,     // [hc_inter, 2*D] SymQ8 (or BF16 in test)
    pub up_proj: Dense,       // [hc_inter, 2*D] SymQ8 (or BF16 in test)
    pub down_proj: Dense,     // [D, hc_inter] SymQ8 (or BF16 in test)
    pub attention: Dfly2AttentiveCorrectionWeights,
    /// Fused `[attention.q_in ; attention.kv_in ; gate_proj ; up_proj ; attention.block_gate]`
    /// SymQ8 projection taking `z_s [N, 2*D]` in ONE dispatch per slot
    /// (zero-copy `row_range` views replace the five fields; 1.00x RAM).
    pub z_proj: Option<Dense>,
}

impl Dfly2HiddenCorrectionWeights {
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn fuse(&mut self) -> Result<()> {
        self.fuse_inner()
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn fuse(&mut self) -> Result<()> {
        self.fuse_inner()
    }

    fn fuse_inner(&mut self) -> Result<()> {
        if let Some((fused, mut views)) = fuse_qmm_rows(&[
            &self.attention.q_in,
            &self.attention.kv_in,
            &self.gate_proj,
            &self.up_proj,
            &self.attention.block_gate,
        ])? {
            let block_gate = views.pop().ok_or_else(|| bad("missing block_gate view"))?;
            let up_proj = views.pop().ok_or_else(|| bad("missing up_proj view"))?;
            let gate_proj = views.pop().ok_or_else(|| bad("missing gate_proj view"))?;
            let kv_in = views.pop().ok_or_else(|| bad("missing kv_in view"))?;
            let q_in = views.pop().ok_or_else(|| bad("missing q_in view"))?;
            self.attention.q_in = q_in;
            self.attention.kv_in = kv_in;
            self.gate_proj = gate_proj;
            self.up_proj = up_proj;
            self.attention.block_gate = block_gate;
            self.z_proj = Some(fused);
        }
        Ok(())
    }
}

/// Resident DFly2-B6 draft weights with `CacheLimitGuard` accounting.
pub struct Dfly2Weights {
    pub cfg: Dfly2Config,
    pub mtp_fusion: Dfly2MtpFusionWeights,
    pub layers: Vec<Dfly2LayerWeights>,
    pub model_norm: MxArray, // [D] F32
    pub hidden_correction: Dfly2HiddenCorrectionWeights,
    /// Exact bytes read from `model.safetensors`.
    pub read_bytes: u64,
    /// Exact resident array bytes held in memory.
    pub bytes: u64,
    pub guard: CacheLimitGuard,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum HeldKind {
    F32,
    SymQ8,
    Affine4Experts,
}

fn expect_info<'a>(
    hdr: &'a StHeader,
    name: &str,
    want_dtype: &str,
    want_shape: &[usize],
) -> Result<&'a StTensorInfo> {
    let info = hdr
        .tensors
        .get(name)
        .ok_or_else(|| bad(format!("missing tensor '{name}'")))?;
    if info.dtype != want_dtype {
        return Err(bad(format!(
            "'{name}': dtype {}, expected {want_dtype}",
            info.dtype
        )));
    }
    if info.shape != want_shape {
        return Err(bad(format!(
            "'{name}': shape {:?}, expected {want_shape:?}",
            info.shape
        )));
    }
    Ok(info)
}

/// Checks a 2-D bias tensor `[H, cols]` where `cols >= block_size`.
fn expect_bias_info<'a>(
    hdr: &'a StHeader,
    name: &str,
    h: usize,
    min_cols: usize,
) -> Result<&'a StTensorInfo> {
    let info = hdr
        .tensors
        .get(name)
        .ok_or_else(|| bad(format!("missing tensor '{name}'")))?;
    if info.dtype != "F32" {
        return Err(bad(format!("'{name}': dtype {}, expected F32", info.dtype)));
    }
    match info.shape.as_slice() {
        &[rows, cols] if rows == h && cols >= min_cols => Ok(info),
        other => Err(bad(format!(
            "'{name}': shape {other:?}, expected [{h}, >= {min_cols}]"
        ))),
    }
}

fn held_bytes_for(name: &str, info: &StTensorInfo, kind: HeldKind) -> Result<u64> {
    let n = info.numel()?;
    let last_dim = info.shape.last().copied().unwrap_or(0);
    let b = match kind {
        HeldKind::F32 => n.checked_mul(4),
        HeldKind::SymQ8 => {
            if last_dim == 0 || !last_dim.is_multiple_of(32) {
                return Err(bad(format!(
                    "'{name}': SymQ8 inner dim {last_dim} must be a non-zero multiple of 32"
                )));
            }
            n.checked_add(n / 16)
        }
        HeldKind::Affine4Experts => {
            let g = EXPERT_GROUP as usize;
            if last_dim == 0 || !last_dim.is_multiple_of(g) {
                return Err(bad(format!(
                    "'{name}': Affine4 expert inner dim {last_dim} must be a non-zero multiple of {g}"
                )));
            }
            (n / 2).checked_add(n / 16)
        }
    };
    b.ok_or_else(|| bad("resident byte calculation overflow"))
}

/// Computes exact mixed-quant resident bytes for a DFly2 checkpoint directory
/// by reading ONLY `config.json` and the `model.safetensors` JSON header (zero
/// tensor data reads).
pub fn estimate_resident_bytes(dir: &Path) -> Result<u64> {
    let cfg = Dfly2Config::load(dir)?;
    let (st_path, mut file) = open_safetensors_file(dir)?;
    let hdr = read_header_from_file(st_path, &mut file)?;
    estimate_resident_bytes_from(&cfg, &hdr, cuda_dfly2_expert_format()?)
}

fn estimate_resident_bytes_from(
    cfg: &Dfly2Config,
    hdr: &StHeader,
    cuda_expert_format: CudaDfly2ExpertFormat,
) -> Result<u64> {
    if !cfg.qk_nope_head_dim.is_multiple_of(32) {
        return Err(bad(format!(
            "qk_nope_head_dim {} must be a multiple of 32 for SymQ8 k_b",
            cfg.qk_nope_head_dim
        )));
    }
    let d = cfg.hidden_size;
    let h = cfg.num_attention_heads;
    let q_lora = cfg.q_lora_rank;
    let kv_lora = cfg.kv_lora_rank;
    let kv_row = cfg.kv_row();
    let head_qk = cfg.head_dim_qk();
    let kv_b_rows = h * (cfg.qk_nope_head_dim + cfg.v_head_dim);
    let hv = h * cfg.v_head_dim;
    let e = cfg.num_experts;
    let ff = cfg.moe_intermediate_size;
    let lat = cfg.routed_expert_hidden_size;
    let hc_inter = cfg.hidden_correction_intermediate_size;
    let expert_kind =
        if should_use_cuda_experts(lat, ff) && cuda_expert_format == CudaDfly2ExpertFormat::SymQ8 {
            HeldKind::SymQ8
        } else {
            HeldKind::Affine4Experts
        };

    let mut total = 0u64;
    let mut seen = HashSet::with_capacity(hdr.tensors.len());
    let mut account = |name: &str, dtype: &str, shape: &[usize], kind: HeldKind| -> Result<()> {
        let info = expect_info(hdr, name, dtype, shape)?;
        seen.insert(name.to_string());
        total = total
            .checked_add(held_bytes_for(name, info, kind)?)
            .ok_or_else(|| bad("total resident bytes overflow"))?;
        Ok(())
    };

    // Global (5)
    account("model.norm.weight", "BF16", &[d], HeldKind::F32)?;
    account("model.mtp_fusion.enorm.weight", "BF16", &[d], HeldKind::F32)?;
    account("model.mtp_fusion.hnorm.weight", "BF16", &[d], HeldKind::F32)?;
    account("model.mtp_fusion.gate", "BF16", &[d], HeldKind::F32)?;
    account(
        "model.mtp_fusion.eh_proj.weight",
        "BF16",
        &[d, 2 * d],
        HeldKind::SymQ8,
    )?;

    // Layers (22 * L)
    for l in 0..cfg.num_hidden_layers {
        let p = format!("model.layers.{l}");
        account(
            &format!("{p}.input_layernorm.weight"),
            "BF16",
            &[d],
            HeldKind::F32,
        )?;
        account(
            &format!("{p}.self_attn.q_a_proj.weight"),
            "BF16",
            &[q_lora, d],
            HeldKind::SymQ8,
        )?;
        account(
            &format!("{p}.self_attn.q_a_layernorm.weight"),
            "BF16",
            &[q_lora],
            HeldKind::F32,
        )?;
        account(
            &format!("{p}.self_attn.q_b_proj.weight"),
            "BF16",
            &[h * head_qk, q_lora],
            HeldKind::SymQ8,
        )?;
        account(
            &format!("{p}.self_attn.kv_a_proj_with_mqa.weight"),
            "BF16",
            &[kv_row, d],
            HeldKind::SymQ8,
        )?;
        account(
            &format!("{p}.self_attn.kv_a_layernorm.weight"),
            "BF16",
            &[kv_lora],
            HeldKind::F32,
        )?;
        account(
            &format!("{p}.self_attn.kv_b_proj.weight"),
            "BF16",
            &[kv_b_rows, kv_lora],
            HeldKind::SymQ8,
        )?;
        account(
            &format!("{p}.self_attn.linear_gate.weight"),
            "BF16",
            &[hv, d],
            HeldKind::SymQ8,
        )?;
        account(
            &format!("{p}.self_attn.o_proj.weight"),
            "BF16",
            &[d, hv],
            HeldKind::SymQ8,
        )?;
        account(
            &format!("{p}.self_attn.post_proj_norm.weight"),
            "BF16",
            &[d],
            HeldKind::F32,
        )?;
        account(
            &format!("{p}.self_attn.learnable_sink_param"),
            "F32",
            &[h],
            HeldKind::F32,
        )?;

        account(
            &format!("{p}.post_attention_layernorm.weight"),
            "BF16",
            &[d],
            HeldKind::F32,
        )?;
        account(
            &format!("{p}.mlp.gate.weight"),
            "F32",
            &[e, d],
            HeldKind::F32,
        )?;
        account(&format!("{p}.mlp.expert_bias"), "F32", &[e], HeldKind::F32)?;
        account(
            &format!("{p}.mlp.routed_expert_down_proj.weight"),
            "BF16",
            &[lat, d],
            HeldKind::SymQ8,
        )?;
        account(
            &format!("{p}.mlp.routed_expert_up_proj.weight"),
            "BF16",
            &[d, lat],
            HeldKind::SymQ8,
        )?;
        account(
            &format!("{p}.mlp.experts.gate_up_proj"),
            "BF16",
            &[e, 2 * ff, lat],
            expert_kind,
        )?;
        account(
            &format!("{p}.mlp.experts.down_proj"),
            "BF16",
            &[e, lat, ff],
            expert_kind,
        )?;
        account(
            &format!("{p}.mlp.shared_experts.gate_proj.weight"),
            "BF16",
            &[ff, d],
            HeldKind::SymQ8,
        )?;
        account(
            &format!("{p}.mlp.shared_experts.up_proj.weight"),
            "BF16",
            &[ff, d],
            HeldKind::SymQ8,
        )?;
        account(
            &format!("{p}.mlp.shared_experts.down_proj.weight"),
            "BF16",
            &[d, ff],
            HeldKind::SymQ8,
        )?;
        account(
            &format!("{p}.mlp.combine_output_norm.weight"),
            "BF16",
            &[d],
            HeldKind::F32,
        )?;
    }

    // Hidden correction + AttentiveCorrection (17)
    account(
        "model.hidden_correction.hidden_norm.weight",
        "BF16",
        &[d],
        HeldKind::F32,
    )?;
    account(
        "model.hidden_correction.embed_norm.weight",
        "BF16",
        &[d],
        HeldKind::F32,
    )?;
    account(
        "model.hidden_correction.gate_proj.weight",
        "BF16",
        &[hc_inter, 2 * d],
        HeldKind::SymQ8,
    )?;
    account(
        "model.hidden_correction.up_proj.weight",
        "BF16",
        &[hc_inter, 2 * d],
        HeldKind::SymQ8,
    )?;
    account(
        "model.hidden_correction.down_proj.weight",
        "BF16",
        &[d, hc_inter],
        HeldKind::SymQ8,
    )?;
    account(
        "model.hidden_correction.attention.q_in.weight",
        "BF16",
        &[q_lora, 2 * d],
        HeldKind::SymQ8,
    )?;
    account(
        "model.hidden_correction.attention.q_a_layernorm.weight",
        "BF16",
        &[q_lora],
        HeldKind::F32,
    )?;
    account(
        "model.hidden_correction.attention.q_b_proj.weight",
        "BF16",
        &[h * head_qk, q_lora],
        HeldKind::SymQ8,
    )?;
    account(
        "model.hidden_correction.attention.kv_in.weight",
        "BF16",
        &[kv_row, 2 * d],
        HeldKind::SymQ8,
    )?;
    account(
        "model.hidden_correction.attention.kv_a_layernorm.weight",
        "BF16",
        &[kv_lora],
        HeldKind::F32,
    )?;
    account(
        "model.hidden_correction.attention.kv_b_proj.weight",
        "BF16",
        &[kv_b_rows, kv_lora],
        HeldKind::SymQ8,
    )?;
    account(
        "model.hidden_correction.attention.o_proj.weight",
        "BF16",
        &[d, hv],
        HeldKind::SymQ8,
    )?;
    account(
        "model.hidden_correction.attention.learnable_sink_param",
        "F32",
        &[h],
        HeldKind::F32,
    )?;
    account(
        "model.hidden_correction.attention.block_gate.weight",
        "BF16",
        &[h, 2 * d],
        HeldKind::SymQ8,
    )?;
    account(
        "model.hidden_correction.attention.block_sink",
        "F32",
        &[h],
        HeldKind::F32,
    )?;

    for bias_name in [
        "model.hidden_correction.attention.block_gate_bias",
        "model.hidden_correction.attention.block_rel_bias",
    ] {
        let info = expect_bias_info(hdr, bias_name, h, cfg.block_size)?;
        seen.insert(bias_name.to_string());
        total = total
            .checked_add(held_bytes_for(bias_name, info, HeldKind::F32)?)
            .ok_or_else(|| bad("total resident bytes overflow"))?;
    }

    if seen.len() != hdr.tensors.len() {
        let mut extras: Vec<&String> = hdr.tensors.keys().filter(|k| !seen.contains(*k)).collect();
        extras.sort();
        return Err(bad(format!(
            "unexpected extra tensors in {}: {extras:?}",
            hdr.path.display()
        )));
    }
    Ok(total)
}

fn bf16_bytes_to_f32(raw: &[u8]) -> Vec<f32> {
    raw.as_chunks::<2>()
        .0
        .iter()
        .map(|&b| f32::from_bits(u32::from(u16::from_le_bytes(b)) << 16))
        .collect()
}

fn bf16_bytes_to_u16(raw: &[u8]) -> Vec<u16> {
    raw.as_chunks::<2>()
        .0
        .iter()
        .map(|&b| u16::from_le_bytes(b))
        .collect()
}

fn f32_bytes_to_f32(raw: &[u8]) -> Vec<f32> {
    raw.as_chunks::<4>()
        .0
        .iter()
        .map(|&b| f32::from_le_bytes(b))
        .collect()
}

struct StreamLoader<'a> {
    cfg: &'a Dfly2Config,
    hdr: &'a StHeader,
    file: File,
    cuda_expert_format: CudaDfly2ExpertFormat,
    scratch: Vec<u8>,
    seen: HashSet<String>,
    read_bytes: u64,
    resident_bytes: u64,
    #[cfg(feature = "test-hooks")]
    bf16_exact: bool,
}

impl<'a> StreamLoader<'a> {
    fn new(
        cfg: &'a Dfly2Config,
        hdr: &'a StHeader,
        file: File,
        cuda_expert_format: CudaDfly2ExpertFormat,
        #[cfg(feature = "test-hooks")] bf16_exact: bool,
    ) -> Self {
        Self {
            cfg,
            hdr,
            file,
            cuda_expert_format,
            scratch: Vec::new(),
            seen: HashSet::with_capacity(hdr.tensors.len()),
            read_bytes: 0,
            resident_bytes: 0,
            #[cfg(feature = "test-hooks")]
            bf16_exact,
        }
    }

    fn read_slice(&mut self, abs_offset: u64, len: usize) -> Result<&[u8]> {
        self.file
            .seek(SeekFrom::Start(abs_offset))
            .map_err(|e| bad(format!("seek to {abs_offset} failed: {e}")))?;
        if self.scratch.len() < len {
            self.scratch.resize(len, 0);
        }
        self.file
            .read_exact(&mut self.scratch[..len])
            .map_err(|e| bad(format!("read {len} bytes at {abs_offset} failed: {e}")))?;
        self.read_bytes += len as u64;
        Ok(&self.scratch[..len])
    }

    fn read_tensor_bytes(
        &mut self,
        name: &str,
        want_dtype: &str,
        want_shape: &[usize],
    ) -> Result<&[u8]> {
        let info = expect_info(self.hdr, name, want_dtype, want_shape)?;
        let len = usize::try_from(info.byte_len()?)
            .map_err(|_| bad(format!("'{name}' exceeds usize")))?;
        let off = self.hdr.data_offset + info.data_offsets[0];
        self.seen.insert(name.to_string());
        self.read_slice(off, len)
    }

    /// Loads a 1-D BF16 vector (RMSNorm or `mtp_fusion.gate`) as F32.
    fn bf16_vec_as_f32(&mut self, name: &str, len: usize) -> Result<MxArray> {
        let raw = self.read_tensor_bytes(name, "BF16", &[len])?;
        let vals = bf16_bytes_to_f32(raw);
        let mut arr = MxArray::from_float32(&vals, &[len as i64])?;
        arr.promote_cuda_device()?;
        self.resident_bytes += arr.nbytes() as u64;
        Ok(arr)
    }

    /// Loads an F32 tensor of exact `shape` as F32.
    fn f32_tensor(&mut self, name: &str, shape: &[usize]) -> Result<(MxArray, Vec<f32>)> {
        let raw = self.read_tensor_bytes(name, "F32", shape)?;
        let vals = f32_bytes_to_f32(raw);
        let shape_i64: Vec<i64> = shape.iter().map(|&x| x as i64).collect();
        let mut arr = MxArray::from_float32(&vals, &shape_i64)?;
        arr.promote_cuda_device()?;
        self.resident_bytes += arr.nbytes() as u64;
        Ok((arr, vals))
    }

    /// Loads an F32 bias `[H, cols >= min_cols]` as F32.
    fn f32_bias(&mut self, name: &str, h: usize, min_cols: usize) -> Result<MxArray> {
        let info = expect_bias_info(self.hdr, name, h, min_cols)?;
        let shape = info.shape.clone();
        let len = usize::try_from(info.byte_len()?)
            .map_err(|_| bad(format!("'{name}' exceeds usize")))?;
        let off = self.hdr.data_offset + info.data_offsets[0];
        self.seen.insert(name.to_string());
        let raw = self.read_slice(off, len)?;
        let vals = f32_bytes_to_f32(raw);
        let mut arr = MxArray::from_float32(&vals, &[shape[0] as i64, shape[1] as i64])?;
        arr.promote_cuda_device()?;
        self.resident_bytes += arr.nbytes() as u64;
        Ok(arr)
    }

    /// Loads a 2-D BF16 matrix as resident `Dense::Array(BFloat16)` (test-only exact mode).
    #[cfg(feature = "test-hooks")]
    fn bf16_dense(&mut self, name: &str, rows: usize, cols: usize) -> Result<Dense> {
        let raw = self.read_tensor_bytes(name, "BF16", &[rows, cols])?;
        let u16s = bf16_bytes_to_u16(raw);
        let arr = MxArray::from_bfloat16(&u16s, &[rows as i64, cols as i64])?;
        let mut d = Dense::Array(arr);
        d.ensure_cuda_device()?;
        self.resident_bytes += d.nbytes() as u64;
        Ok(d)
    }

    /// Loads a 2-D BF16 projection as `Dense::SymQ8` (or BF16 in test exact mode).
    fn sym_q8_dense(&mut self, name: &str, rows: usize, cols: usize) -> Result<Dense> {
        #[cfg(feature = "test-hooks")]
        if self.bf16_exact {
            return self.bf16_dense(name, rows, cols);
        }
        let raw = self.read_tensor_bytes(name, "BF16", &[rows, cols])?;
        let mut d = quantize_sym_q8_from_bf16_raw(raw, rows, cols)?;
        d.ensure_cuda_device()?;
        self.resident_bytes += d.nbytes() as u64;
        Ok(d)
    }

    /// Loads `kv_b_proj.weight` `[H * (qk_nope + v_head), kv_lora]` BF16 and
    /// pre-splits it on CPU directly into `k_b [H * kv_lora, qk_nope]`
    /// (transposed per head) and `v_b [H * v_head, kv_lora]` as `Dense::SymQ8`
    /// (matching `hy_v4_flash::AttnWeights::{k_b, v_b}`, or BF16 in test exact mode).
    fn kv_b_split(&mut self, name: &str) -> Result<(Dense, Dense)> {
        let h = self.cfg.num_attention_heads;
        let nope = self.cfg.qk_nope_head_dim;
        let v_head = self.cfg.v_head_dim;
        let kv_lora = self.cfg.kv_lora_rank;
        let raw = self.read_tensor_bytes(name, "BF16", &[h * (nope + v_head), kv_lora])?;

        // Split & transpose raw BF16 bytes on CPU (zero transient GPU arrays):
        // - k_b[hi, l, k] = raw[hi, k, l]       -> [H * kv_lora, nope]
        // - v_b[hi, v, l] = raw[hi, nope + v, l] -> [H * v_head, kv_lora]
        let head_rows = nope + v_head;
        let mut kb_raw = vec![0u8; h * kv_lora * nope * 2];
        let mut vb_raw = vec![0u8; h * v_head * kv_lora * 2];
        let v_head_bytes = v_head * kv_lora * 2;
        for hi in 0..h {
            let src_head_row0 = hi * head_rows;
            let kb_head_base = hi * kv_lora * nope;
            for k in 0..nope {
                let src_row_base = (src_head_row0 + k) * kv_lora;
                for l in 0..kv_lora {
                    let s = (src_row_base + l) * 2;
                    let d = (kb_head_base + l * nope + k) * 2;
                    kb_raw[d] = raw[s];
                    kb_raw[d + 1] = raw[s + 1];
                }
            }
            let vb_src_byte = (src_head_row0 + nope) * kv_lora * 2;
            let vb_dst_byte = hi * v_head_bytes;
            vb_raw[vb_dst_byte..vb_dst_byte + v_head_bytes]
                .copy_from_slice(&raw[vb_src_byte..vb_src_byte + v_head_bytes]);
        }

        #[cfg(feature = "test-hooks")]
        if self.bf16_exact {
            let kb_u16 = bf16_bytes_to_u16(&kb_raw);
            let vb_u16 = bf16_bytes_to_u16(&vb_raw);
            let kb_arr = MxArray::from_bfloat16(&kb_u16, &[(h * kv_lora) as i64, nope as i64])?;
            let vb_arr = MxArray::from_bfloat16(&vb_u16, &[(h * v_head) as i64, kv_lora as i64])?;
            MxArray::eval_arrays_with_context(&[&kb_arr, &vb_arr], "hy_v4_flash dfly2 kv_b bf16")?;
            let mut k_b = Dense::Array(kb_arr);
            let mut v_b = Dense::Array(vb_arr);
            k_b.ensure_cuda_device()?;
            v_b.ensure_cuda_device()?;
            self.resident_bytes += (k_b.nbytes() + v_b.nbytes()) as u64;
            return Ok((k_b, v_b));
        }

        let mut k_b = quantize_sym_q8_from_bf16_raw(&kb_raw, h * kv_lora, nope)?;
        let mut v_b = quantize_sym_q8_from_bf16_raw(&vb_raw, h * v_head, kv_lora)?;
        k_b.ensure_cuda_device()?;
        v_b.ensure_cuda_device()?;
        self.resident_bytes += (k_b.nbytes() + v_b.nbytes()) as u64;
        Ok((k_b, v_b))
    }

    /// Streams `gate_up_proj [E, 2*ff, lat]` and `down_proj [E, lat, ff]` BF16
    /// in `EXPERT_BATCH`-expert chunks into NVFP4 g16 `Nvfp4Experts`
    /// (`9/16 B/param`, matching `estimate_resident_bytes` and `validate_routed_banks`
    /// with `mode == 0`).
    fn load_nvfp4_experts(&mut self, layer: usize) -> Result<Nvfp4Experts> {
        let e = self.cfg.num_experts;
        let ff = self.cfg.moe_intermediate_size;
        let lat = self.cfg.routed_expert_hidden_size;
        if lat < 64 || !lat.is_multiple_of(64) || ff < 64 || !ff.is_multiple_of(64) {
            return Err(bad(format!(
                "layer {layer}: NVFP4 expert dims lat={lat} ff={ff} must be >= 64 multiples of 64"
            )));
        }
        let gu_name = format!("model.layers.{layer}.mlp.experts.gate_up_proj");
        let dn_name = format!("model.layers.{layer}.mlp.experts.down_proj");

        let gu_info = expect_info(self.hdr, &gu_name, "BF16", &[e, 2 * ff, lat])?;
        let gu_base = self.hdr.data_offset + gu_info.data_offsets[0];
        let gu_bytes = gu_info.byte_len()?;
        self.seen.insert(gu_name);

        let dn_info = expect_info(self.hdr, &dn_name, "BF16", &[e, lat, ff])?;
        let dn_base = self.hdr.data_offset + dn_info.data_offsets[0];
        let dn_bytes = dn_info.byte_len()?;
        self.seen.insert(dn_name);

        // Scan exact layer max_abs across gate, up, and down before quantizing so
        // large finite outliers select a safe power-of-2 prescale without clipping.
        let gu_max = scan_bf16_tensor_max_abs(&mut self.file, gu_base, gu_bytes)?;
        let dn_max = scan_bf16_tensor_max_abs(&mut self.file, dn_base, dn_bytes)?;
        let scale = select_nvfp4_prescale(gu_max.max(dn_max))?;

        let (e_i, ff_i, lat_i) = (e as i64, ff as i64, lat as i64);
        let (lat_w, lat_s) = ((lat / 8) as i64, (lat / 16) as i64);
        let (ff_w, ff_s) = ((ff / 8) as i64, (ff / 16) as i64);

        let mut gate_w = MxArray::zeros(&[e_i, ff_i, lat_w], Some(DType::Uint32))?;
        let mut gate_s = MxArray::zeros(&[e_i, ff_i, lat_s], Some(DType::Uint8))?;
        let mut up_w = MxArray::zeros(&[e_i, ff_i, lat_w], Some(DType::Uint32))?;
        let mut up_s = MxArray::zeros(&[e_i, ff_i, lat_s], Some(DType::Uint8))?;
        MxArray::eval_arrays_with_context(
            &[&gate_w, &gate_s, &up_w, &up_s],
            "hy_v4_flash dfly2 nvfp4 gate_up alloc",
        )?;

        let half_bytes = ff * lat * 2;
        let max_cnt = EXPERT_BATCH.min(e);
        let mut gate_buf = vec![0u8; max_cnt * half_bytes];
        let mut up_buf = vec![0u8; max_cnt * half_bytes];

        let mut lo = 0usize;
        while lo < e {
            let hi = (lo + EXPERT_BATCH).min(e);
            let cnt = hi - lo;
            let batch_off = gu_base + (lo * 2 * half_bytes) as u64;
            self.file
                .seek(SeekFrom::Start(batch_off))
                .map_err(|err| bad(format!("seek gate_up expert {lo} failed: {err}")))?;
            for local in 0..cnt {
                let g_dst = &mut gate_buf[local * half_bytes..(local + 1) * half_bytes];
                let u_dst = &mut up_buf[local * half_bytes..(local + 1) * half_bytes];
                self.file
                    .read_exact(g_dst)
                    .map_err(|err| bad(format!("read gate expert {} failed: {err}", lo + local)))?;
                self.file
                    .read_exact(u_dst)
                    .map_err(|err| bad(format!("read up expert {} failed: {err}", lo + local)))?;
            }
            self.read_bytes += (cnt * 2 * half_bytes) as u64;

            let (qgw, qgs) =
                quantize_nvfp4_from_bf16_raw(&gate_buf[..cnt * half_bytes], cnt, ff, lat, scale)?;
            let (quw, qus) =
                quantize_nvfp4_from_bf16_raw(&up_buf[..cnt * half_bytes], cnt, ff, lat, scale)?;
            let (a, z) = (lo as i64, hi as i64);
            gate_w.slice_assign_axis_inplace(0, a, z, &qgw)?;
            gate_s.slice_assign_axis_inplace(0, a, z, &qgs)?;
            up_w.slice_assign_axis_inplace(0, a, z, &quw)?;
            up_s.slice_assign_axis_inplace(0, a, z, &qus)?;
            MxArray::eval_arrays_with_context(
                &[&gate_w, &gate_s, &up_w, &up_s],
                "hy_v4_flash dfly2 nvfp4 gate_up requant",
            )?;
            lo = hi;
        }
        drop(gate_buf);
        drop(up_buf);

        let mut down_w = MxArray::zeros(&[e_i, lat_i, ff_w], Some(DType::Uint32))?;
        let mut down_s = MxArray::zeros(&[e_i, lat_i, ff_s], Some(DType::Uint8))?;
        MxArray::eval_arrays_with_context(
            &[&down_w, &down_s],
            "hy_v4_flash dfly2 nvfp4 down alloc",
        )?;

        let one_dn_bytes = lat * ff * 2;
        let mut dn_buf = vec![0u8; max_cnt * one_dn_bytes];
        lo = 0;
        while lo < e {
            let hi = (lo + EXPERT_BATCH).min(e);
            let cnt = hi - lo;
            let bytes = cnt * one_dn_bytes;
            let batch_off = dn_base + (lo * one_dn_bytes) as u64;
            self.file
                .seek(SeekFrom::Start(batch_off))
                .map_err(|err| bad(format!("seek down expert {lo} failed: {err}")))?;
            self.file
                .read_exact(&mut dn_buf[..bytes])
                .map_err(|err| bad(format!("read down experts {lo}..{hi} failed: {err}")))?;
            self.read_bytes += bytes as u64;

            let (qdw, qds) = quantize_nvfp4_from_bf16_raw(&dn_buf[..bytes], cnt, lat, ff, scale)?;
            let (a, z) = (lo as i64, hi as i64);
            down_w.slice_assign_axis_inplace(0, a, z, &qdw)?;
            down_s.slice_assign_axis_inplace(0, a, z, &qds)?;
            MxArray::eval_arrays_with_context(
                &[&down_w, &down_s],
                "hy_v4_flash dfly2 nvfp4 down requant",
            )?;
            lo = hi;
        }
        drop(dn_buf);

        let mut experts = Nvfp4Experts {
            gate_w,
            gate_s,
            up_w,
            up_s,
            down_w,
            down_s,
            scale,
        };
        experts.ensure_cuda_device()?;
        self.resident_bytes += experts.nbytes() as u64;
        Ok(experts)
    }

    /// Streams `gate_up_proj [E, 2*ff, lat]` and `down_proj [E, lat, ff]` BF16
    /// in `EXPERT_BATCH`-expert chunks into SymQ8 g32 `SymQ8Experts`
    /// (`17/16 B/param`, matching `estimate_resident_bytes` and `validate_routed_banks`
    /// with `mode == 1`).
    fn load_symq8_experts(&mut self, layer: usize) -> Result<SymQ8Experts> {
        let e = self.cfg.num_experts;
        let ff = self.cfg.moe_intermediate_size;
        let lat = self.cfg.routed_expert_hidden_size;
        if lat < 64 || !lat.is_multiple_of(64) || ff < 64 || !ff.is_multiple_of(64) {
            return Err(bad(format!(
                "layer {layer}: SymQ8 expert dims lat={lat} ff={ff} must be >= 64 multiples of 64"
            )));
        }
        let gu_name = format!("model.layers.{layer}.mlp.experts.gate_up_proj");
        let dn_name = format!("model.layers.{layer}.mlp.experts.down_proj");

        let gu_info = expect_info(self.hdr, &gu_name, "BF16", &[e, 2 * ff, lat])?;
        let gu_base = self.hdr.data_offset + gu_info.data_offsets[0];
        self.seen.insert(gu_name);

        let dn_info = expect_info(self.hdr, &dn_name, "BF16", &[e, lat, ff])?;
        let dn_base = self.hdr.data_offset + dn_info.data_offsets[0];
        self.seen.insert(dn_name);

        let (e_i, ff_i, lat_i) = (e as i64, ff as i64, lat as i64);
        let (lat_w, lat_s) = ((lat / 4) as i64, (lat / 32) as i64);
        let (ff_w, ff_s) = ((ff / 4) as i64, (ff / 32) as i64);

        let mut gate_w = MxArray::zeros(&[e_i, ff_i, lat_w], Some(DType::Uint32))?;
        let mut gate_s = MxArray::zeros(&[e_i, ff_i, lat_s], Some(DType::Float16))?;
        let mut up_w = MxArray::zeros(&[e_i, ff_i, lat_w], Some(DType::Uint32))?;
        let mut up_s = MxArray::zeros(&[e_i, ff_i, lat_s], Some(DType::Float16))?;
        MxArray::eval_arrays_with_context(
            &[&gate_w, &gate_s, &up_w, &up_s],
            "hy_v4_flash dfly2 symq8 gate_up alloc",
        )?;

        let half_bytes = ff * lat * 2;
        let max_cnt = EXPERT_BATCH.min(e);
        let mut gate_buf = vec![0u8; max_cnt * half_bytes];
        let mut up_buf = vec![0u8; max_cnt * half_bytes];

        let mut lo = 0usize;
        while lo < e {
            let hi = (lo + EXPERT_BATCH).min(e);
            let cnt = hi - lo;
            let batch_off = gu_base + (lo * 2 * half_bytes) as u64;
            self.file
                .seek(SeekFrom::Start(batch_off))
                .map_err(|err| bad(format!("seek gate_up expert {lo} failed: {err}")))?;
            for local in 0..cnt {
                let g_dst = &mut gate_buf[local * half_bytes..(local + 1) * half_bytes];
                let u_dst = &mut up_buf[local * half_bytes..(local + 1) * half_bytes];
                self.file
                    .read_exact(g_dst)
                    .map_err(|err| bad(format!("read gate expert {} failed: {err}", lo + local)))?;
                self.file
                    .read_exact(u_dst)
                    .map_err(|err| bad(format!("read up expert {} failed: {err}", lo + local)))?;
            }
            self.read_bytes += (cnt * 2 * half_bytes) as u64;

            let qg = quantize_sym_q8_from_bf16_raw(&gate_buf[..cnt * half_bytes], cnt * ff, lat)?;
            let qu = quantize_sym_q8_from_bf16_raw(&up_buf[..cnt * half_bytes], cnt * ff, lat)?;
            let Dense::SymQ8 {
                w: qgw,
                scales: qgs,
            } = qg
            else {
                return Err(bad("expected SymQ8 from sym_q8 quantizer"));
            };
            let Dense::SymQ8 {
                w: quw,
                scales: qus,
            } = qu
            else {
                return Err(bad("expected SymQ8 from sym_q8 quantizer"));
            };
            let (a, z, ci) = (lo as i64, hi as i64, cnt as i64);
            gate_w.slice_assign_axis_inplace(0, a, z, &qgw.reshape(&[ci, ff_i, lat_w])?)?;
            gate_s.slice_assign_axis_inplace(0, a, z, &qgs.reshape(&[ci, ff_i, lat_s])?)?;
            up_w.slice_assign_axis_inplace(0, a, z, &quw.reshape(&[ci, ff_i, lat_w])?)?;
            up_s.slice_assign_axis_inplace(0, a, z, &qus.reshape(&[ci, ff_i, lat_s])?)?;
            MxArray::eval_arrays_with_context(
                &[&gate_w, &gate_s, &up_w, &up_s],
                "hy_v4_flash dfly2 symq8 gate_up requant",
            )?;
            lo = hi;
        }
        drop(gate_buf);
        drop(up_buf);

        let mut down_w = MxArray::zeros(&[e_i, lat_i, ff_w], Some(DType::Uint32))?;
        let mut down_s = MxArray::zeros(&[e_i, lat_i, ff_s], Some(DType::Float16))?;
        MxArray::eval_arrays_with_context(
            &[&down_w, &down_s],
            "hy_v4_flash dfly2 symq8 down alloc",
        )?;

        let one_dn_bytes = lat * ff * 2;
        let mut dn_buf = vec![0u8; max_cnt * one_dn_bytes];
        lo = 0;
        while lo < e {
            let hi = (lo + EXPERT_BATCH).min(e);
            let cnt = hi - lo;
            let bytes = cnt * one_dn_bytes;
            let batch_off = dn_base + (lo * one_dn_bytes) as u64;
            self.file
                .seek(SeekFrom::Start(batch_off))
                .map_err(|err| bad(format!("seek down expert {lo} failed: {err}")))?;
            self.file
                .read_exact(&mut dn_buf[..bytes])
                .map_err(|err| bad(format!("read down experts {lo}..{hi} failed: {err}")))?;
            self.read_bytes += bytes as u64;

            let qd = quantize_sym_q8_from_bf16_raw(&dn_buf[..bytes], cnt * lat, ff)?;
            let Dense::SymQ8 {
                w: qdw,
                scales: qds,
            } = qd
            else {
                return Err(bad("expected SymQ8 from sym_q8 quantizer"));
            };
            let (a, z, ci) = (lo as i64, hi as i64, cnt as i64);
            down_w.slice_assign_axis_inplace(0, a, z, &qdw.reshape(&[ci, lat_i, ff_w])?)?;
            down_s.slice_assign_axis_inplace(0, a, z, &qds.reshape(&[ci, lat_i, ff_s])?)?;
            MxArray::eval_arrays_with_context(
                &[&down_w, &down_s],
                "hy_v4_flash dfly2 symq8 down requant",
            )?;
            lo = hi;
        }
        drop(dn_buf);

        let mut experts = SymQ8Experts {
            gate_w,
            gate_s,
            up_w,
            up_s,
            down_w,
            down_s,
        };
        experts.ensure_cuda_device()?;
        self.resident_bytes += experts.nbytes() as u64;
        Ok(experts)
    }

    /// Streams `gate_up_proj [E, 2*ff, lat]` and `down_proj [E, lat, ff]` BF16
    /// in `EXPERT_BATCH`-expert chunks into CUDA (`Nvfp4`/`SymQ8`) or Metal
    /// (`Affine4`) experts (never holding full uncompressed BF16 experts in RAM).
    fn load_experts(&mut self, layer: usize) -> Result<Dfly2Experts> {
        let e = self.cfg.num_experts;
        let ff = self.cfg.moe_intermediate_size;
        let lat = self.cfg.routed_expert_hidden_size;
        let gu_name = format!("model.layers.{layer}.mlp.experts.gate_up_proj");
        let dn_name = format!("model.layers.{layer}.mlp.experts.down_proj");

        #[cfg(feature = "test-hooks")]
        if self.bf16_exact {
            let gu_raw = self.read_tensor_bytes(&gu_name, "BF16", &[e, 2 * ff, lat])?;
            let gu_u16 = bf16_bytes_to_u16(gu_raw);
            let mut gate_up =
                MxArray::from_bfloat16(&gu_u16, &[e as i64, (2 * ff) as i64, lat as i64])?;
            let dn_raw = self.read_tensor_bytes(&dn_name, "BF16", &[e, lat, ff])?;
            let dn_u16 = bf16_bytes_to_u16(dn_raw);
            let mut down = MxArray::from_bfloat16(&dn_u16, &[e as i64, lat as i64, ff as i64])?;
            MxArray::eval_arrays_with_context(
                &[&gate_up, &down],
                "hy_v4_flash dfly2 bf16 experts",
            )?;
            gate_up.promote_cuda_device()?;
            down.promote_cuda_device()?;
            let ex = Dfly2Experts::Bf16 { gate_up, down };
            self.resident_bytes += ex.nbytes() as u64;
            return Ok(ex);
        }

        if should_use_cuda_experts(lat, ff) {
            return match self.cuda_expert_format {
                CudaDfly2ExpertFormat::Nvfp4 => {
                    Ok(Dfly2Experts::Nvfp4(self.load_nvfp4_experts(layer)?))
                }
                CudaDfly2ExpertFormat::SymQ8 => {
                    Ok(Dfly2Experts::SymQ8(self.load_symq8_experts(layer)?))
                }
            };
        }

        let g = EXPERT_GROUP as usize;
        if !lat.is_multiple_of(g) || !ff.is_multiple_of(g) {
            return Err(bad(format!(
                "layer {layer}: expert dims lat={lat} ff={ff} must be multiples of {g}"
            )));
        }

        let gu_info = expect_info(self.hdr, &gu_name, "BF16", &[e, 2 * ff, lat])?;
        let gu_base = self.hdr.data_offset + gu_info.data_offsets[0];
        self.seen.insert(gu_name);

        let dn_info = expect_info(self.hdr, &dn_name, "BF16", &[e, lat, ff])?;
        let dn_base = self.hdr.data_offset + dn_info.data_offsets[0];
        self.seen.insert(dn_name);

        // Pre-allocate destination Affine-4 tensors once.
        let (e_i, ff_i, lat_i) = (e as i64, ff as i64, lat as i64);
        let (lat_w, lat_g) = ((lat / 8) as i64, (lat / g) as i64);
        let (ff_w, ff_g) = ((ff / 8) as i64, (ff / g) as i64);

        let mut wg = MxArray::zeros(&[e_i, ff_i, lat_w], Some(DType::Uint32))?;
        let mut sg = MxArray::zeros(&[e_i, ff_i, lat_g], Some(DType::BFloat16))?;
        let mut bg = MxArray::zeros(&[e_i, ff_i, lat_g], Some(DType::BFloat16))?;
        let mut wu = MxArray::zeros(&[e_i, ff_i, lat_w], Some(DType::Uint32))?;
        let mut su = MxArray::zeros(&[e_i, ff_i, lat_g], Some(DType::BFloat16))?;
        let mut bu = MxArray::zeros(&[e_i, ff_i, lat_g], Some(DType::BFloat16))?;
        MxArray::eval_arrays_with_context(
            &[&wg, &sg, &bg, &wu, &su, &bu],
            "hy_v4_flash dfly2 gate_up alloc",
        )?;

        let half_bytes = ff * lat * 2;
        let max_cnt = EXPERT_BATCH.min(e);
        let mut gate_buf = vec![0u8; max_cnt * half_bytes];
        let mut up_buf = vec![0u8; max_cnt * half_bytes];

        let mut lo = 0usize;
        while lo < e {
            let hi = (lo + EXPERT_BATCH).min(e);
            let cnt = hi - lo;
            let batch_off = gu_base + (lo * 2 * half_bytes) as u64;
            self.file
                .seek(SeekFrom::Start(batch_off))
                .map_err(|err| bad(format!("seek gate_up expert {lo} failed: {err}")))?;
            for local in 0..cnt {
                let g_dst = &mut gate_buf[local * half_bytes..(local + 1) * half_bytes];
                let u_dst = &mut up_buf[local * half_bytes..(local + 1) * half_bytes];
                self.file
                    .read_exact(g_dst)
                    .map_err(|err| bad(format!("read gate expert {} failed: {err}", lo + local)))?;
                self.file
                    .read_exact(u_dst)
                    .map_err(|err| bad(format!("read up expert {} failed: {err}", lo + local)))?;
            }
            self.read_bytes += (cnt * 2 * half_bytes) as u64;

            let qg = quantize_affine4_from_bf16_raw(&gate_buf[..cnt * half_bytes], cnt * ff, lat)?;
            let qu = quantize_affine4_from_bf16_raw(&up_buf[..cnt * half_bytes], cnt * ff, lat)?;
            let Dense::Qmm4 {
                w: qgw,
                scales: qgs,
                biases: qgb,
            } = qg
            else {
                return Err(bad("expected Qmm4 from affine4 quantizer"));
            };
            let Dense::Qmm4 {
                w: quw,
                scales: qus,
                biases: qub,
            } = qu
            else {
                return Err(bad("expected Qmm4 from affine4 quantizer"));
            };
            let (a, z, ci) = (lo as i64, hi as i64, cnt as i64);
            wg.slice_assign_axis_inplace(0, a, z, &qgw.reshape(&[ci, ff_i, lat_w])?)?;
            sg.slice_assign_axis_inplace(0, a, z, &qgs.reshape(&[ci, ff_i, lat_g])?)?;
            bg.slice_assign_axis_inplace(0, a, z, &qgb.reshape(&[ci, ff_i, lat_g])?)?;
            wu.slice_assign_axis_inplace(0, a, z, &quw.reshape(&[ci, ff_i, lat_w])?)?;
            su.slice_assign_axis_inplace(0, a, z, &qus.reshape(&[ci, ff_i, lat_g])?)?;
            bu.slice_assign_axis_inplace(0, a, z, &qub.reshape(&[ci, ff_i, lat_g])?)?;
            MxArray::eval_arrays_with_context(
                &[&wg, &sg, &bg, &wu, &su, &bu],
                "hy_v4_flash dfly2 gate_up requant",
            )?;
            lo = hi;
        }
        drop(gate_buf);
        drop(up_buf);

        let mut wd = MxArray::zeros(&[e_i, lat_i, ff_w], Some(DType::Uint32))?;
        let mut sd = MxArray::zeros(&[e_i, lat_i, ff_g], Some(DType::BFloat16))?;
        let mut bd = MxArray::zeros(&[e_i, lat_i, ff_g], Some(DType::BFloat16))?;
        MxArray::eval_arrays_with_context(&[&wd, &sd, &bd], "hy_v4_flash dfly2 down alloc")?;

        let one_dn_bytes = lat * ff * 2;
        let mut dn_buf = vec![0u8; max_cnt * one_dn_bytes];
        lo = 0;
        while lo < e {
            let hi = (lo + EXPERT_BATCH).min(e);
            let cnt = hi - lo;
            let bytes = cnt * one_dn_bytes;
            let batch_off = dn_base + (lo * one_dn_bytes) as u64;
            self.file
                .seek(SeekFrom::Start(batch_off))
                .map_err(|err| bad(format!("seek down expert {lo} failed: {err}")))?;
            self.file
                .read_exact(&mut dn_buf[..bytes])
                .map_err(|err| bad(format!("read down experts {lo}..{hi} failed: {err}")))?;
            self.read_bytes += bytes as u64;

            let qd = quantize_affine4_from_bf16_raw(&dn_buf[..bytes], cnt * lat, ff)?;
            let Dense::Qmm4 {
                w: qdw,
                scales: qds,
                biases: qdb,
            } = qd
            else {
                return Err(bad("expected Qmm4 from affine4 quantizer"));
            };
            let (a, z, ci) = (lo as i64, hi as i64, cnt as i64);
            wd.slice_assign_axis_inplace(0, a, z, &qdw.reshape(&[ci, lat_i, ff_w])?)?;
            sd.slice_assign_axis_inplace(0, a, z, &qds.reshape(&[ci, lat_i, ff_g])?)?;
            bd.slice_assign_axis_inplace(0, a, z, &qdb.reshape(&[ci, lat_i, ff_g])?)?;
            MxArray::eval_arrays_with_context(&[&wd, &sd, &bd], "hy_v4_flash dfly2 down requant")?;
            lo = hi;
        }
        drop(dn_buf);

        wg.promote_cuda_device()?;
        sg.promote_cuda_device()?;
        bg.promote_cuda_device()?;
        wu.promote_cuda_device()?;
        su.promote_cuda_device()?;
        bu.promote_cuda_device()?;
        wd.promote_cuda_device()?;
        sd.promote_cuda_device()?;
        bd.promote_cuda_device()?;

        let projs = [
            AffineProj {
                w: wg,
                s: sg,
                b: bg,
            },
            AffineProj {
                w: wu,
                s: su,
                b: bu,
            },
            AffineProj {
                w: wd,
                s: sd,
                b: bd,
            },
        ];
        let experts = AffineExperts::new(projs, EXPERT_GROUP, EXPERT_BITS)?;
        self.resident_bytes += experts.nbytes() as u64;
        Ok(Dfly2Experts::Affine4(experts))
    }

    fn load_layer(&mut self, l: usize) -> Result<Dfly2LayerWeights> {
        let p = format!("model.layers.{l}");
        let d = self.cfg.hidden_size;
        let h = self.cfg.num_attention_heads;
        let q_lora = self.cfg.q_lora_rank;
        let kv_lora = self.cfg.kv_lora_rank;
        let kv_row = self.cfg.kv_row();
        let head_qk = self.cfg.head_dim_qk();
        let hv = h * self.cfg.v_head_dim;
        let e = self.cfg.num_experts;
        let ff = self.cfg.moe_intermediate_size;
        let lat = self.cfg.routed_expert_hidden_size;

        let input_layernorm = self.bf16_vec_as_f32(&format!("{p}.input_layernorm.weight"), d)?;
        let q_a_proj = self.sym_q8_dense(&format!("{p}.self_attn.q_a_proj.weight"), q_lora, d)?;
        let q_a_layernorm =
            self.bf16_vec_as_f32(&format!("{p}.self_attn.q_a_layernorm.weight"), q_lora)?;
        let q_b_proj = self.sym_q8_dense(
            &format!("{p}.self_attn.q_b_proj.weight"),
            h * head_qk,
            q_lora,
        )?;
        let kv_a_proj_with_mqa = self.sym_q8_dense(
            &format!("{p}.self_attn.kv_a_proj_with_mqa.weight"),
            kv_row,
            d,
        )?;
        let kv_a_layernorm =
            self.bf16_vec_as_f32(&format!("{p}.self_attn.kv_a_layernorm.weight"), kv_lora)?;
        let (k_b, v_b) = self.kv_b_split(&format!("{p}.self_attn.kv_b_proj.weight"))?;
        let linear_gate = self.sym_q8_dense(&format!("{p}.self_attn.linear_gate.weight"), hv, d)?;
        let o_proj = self.sym_q8_dense(&format!("{p}.self_attn.o_proj.weight"), d, hv)?;
        let post_proj_norm =
            self.bf16_vec_as_f32(&format!("{p}.self_attn.post_proj_norm.weight"), d)?;
        let (learnable_sink_param, _) =
            self.f32_tensor(&format!("{p}.self_attn.learnable_sink_param"), &[h])?;

        let post_attention_layernorm =
            self.bf16_vec_as_f32(&format!("{p}.post_attention_layernorm.weight"), d)?;
        let (gate_arr, _) = self.f32_tensor(&format!("{p}.mlp.gate.weight"), &[e, d])?;
        let (expert_bias, expert_bias_host) =
            self.f32_tensor(&format!("{p}.mlp.expert_bias"), &[e])?;
        let routed_down =
            self.sym_q8_dense(&format!("{p}.mlp.routed_expert_down_proj.weight"), lat, d)?;
        let routed_up =
            self.sym_q8_dense(&format!("{p}.mlp.routed_expert_up_proj.weight"), d, lat)?;
        let experts = self.load_experts(l)?;
        let shared_gate =
            self.sym_q8_dense(&format!("{p}.mlp.shared_experts.gate_proj.weight"), ff, d)?;
        let shared_up =
            self.sym_q8_dense(&format!("{p}.mlp.shared_experts.up_proj.weight"), ff, d)?;
        let shared_down =
            self.sym_q8_dense(&format!("{p}.mlp.shared_experts.down_proj.weight"), d, ff)?;
        let combine_output_norm =
            self.bf16_vec_as_f32(&format!("{p}.mlp.combine_output_norm.weight"), d)?;

        let mut self_attn = Dfly2AttnWeights {
            q_a_proj,
            q_a_layernorm,
            q_b_proj,
            kv_a_proj_with_mqa,
            kv_a_layernorm,
            k_b,
            v_b,
            linear_gate,
            o_proj,
            post_proj_norm,
            learnable_sink_param,
            q_kv_gate: None,
        };
        self_attn.fuse()?;

        let mut mlp = Dfly2MoeWeights {
            gate: Dense::Array(gate_arr),
            expert_bias,
            expert_bias_host,
            routed_down,
            routed_up,
            experts,
            shared_gate,
            shared_up,
            shared_down,
            combine_output_norm,
            down_shared_gu: None,
        };
        mlp.fuse()?;

        Ok(Dfly2LayerWeights {
            input_layernorm,
            self_attn,
            post_attention_layernorm,
            mlp,
        })
    }

    fn load_all(mut self) -> Result<Dfly2Weights> {
        let d = self.cfg.hidden_size;
        let h = self.cfg.num_attention_heads;
        let q_lora = self.cfg.q_lora_rank;
        let kv_lora = self.cfg.kv_lora_rank;
        let kv_row = self.cfg.kv_row();
        let head_qk = self.cfg.head_dim_qk();
        let hv = h * self.cfg.v_head_dim;
        let hc_inter = self.cfg.hidden_correction_intermediate_size;

        let mtp_fusion = Dfly2MtpFusionWeights {
            enorm: self.bf16_vec_as_f32("model.mtp_fusion.enorm.weight", d)?,
            hnorm: self.bf16_vec_as_f32("model.mtp_fusion.hnorm.weight", d)?,
            gate: self.bf16_vec_as_f32("model.mtp_fusion.gate", d)?,
            eh_proj: self.sym_q8_dense("model.mtp_fusion.eh_proj.weight", d, 2 * d)?,
        };

        let mut layers = Vec::with_capacity(self.cfg.num_hidden_layers);
        for l in 0..self.cfg.num_hidden_layers {
            layers.push(self.load_layer(l)?);
        }

        let model_norm = self.bf16_vec_as_f32("model.norm.weight", d)?;

        let hidden_norm = self.bf16_vec_as_f32("model.hidden_correction.hidden_norm.weight", d)?;
        let embed_norm = self.bf16_vec_as_f32("model.hidden_correction.embed_norm.weight", d)?;
        let gate_proj =
            self.sym_q8_dense("model.hidden_correction.gate_proj.weight", hc_inter, 2 * d)?;
        let up_proj =
            self.sym_q8_dense("model.hidden_correction.up_proj.weight", hc_inter, 2 * d)?;
        let down_proj =
            self.sym_q8_dense("model.hidden_correction.down_proj.weight", d, hc_inter)?;

        let q_in = self.sym_q8_dense(
            "model.hidden_correction.attention.q_in.weight",
            q_lora,
            2 * d,
        )?;
        let q_a_layernorm = self.bf16_vec_as_f32(
            "model.hidden_correction.attention.q_a_layernorm.weight",
            q_lora,
        )?;
        let q_b_proj = self.sym_q8_dense(
            "model.hidden_correction.attention.q_b_proj.weight",
            h * head_qk,
            q_lora,
        )?;
        let kv_in = self.sym_q8_dense(
            "model.hidden_correction.attention.kv_in.weight",
            kv_row,
            2 * d,
        )?;
        let kv_a_layernorm = self.bf16_vec_as_f32(
            "model.hidden_correction.attention.kv_a_layernorm.weight",
            kv_lora,
        )?;
        let (ac_k_b, ac_v_b) =
            self.kv_b_split("model.hidden_correction.attention.kv_b_proj.weight")?;
        let o_proj = self.sym_q8_dense("model.hidden_correction.attention.o_proj.weight", d, hv)?;
        let (ac_sink, _) = self.f32_tensor(
            "model.hidden_correction.attention.learnable_sink_param",
            &[h],
        )?;
        let block_gate = self.sym_q8_dense(
            "model.hidden_correction.attention.block_gate.weight",
            h,
            2 * d,
        )?;
        let block_gate_bias = self.f32_bias(
            "model.hidden_correction.attention.block_gate_bias",
            h,
            self.cfg.block_size,
        )?;
        let block_rel_bias = self.f32_bias(
            "model.hidden_correction.attention.block_rel_bias",
            h,
            self.cfg.block_size,
        )?;
        let (block_sink, _) =
            self.f32_tensor("model.hidden_correction.attention.block_sink", &[h])?;

        if self.seen.len() != self.hdr.tensors.len() {
            let mut extras: Vec<&String> = self
                .hdr
                .tensors
                .keys()
                .filter(|k| !self.seen.contains(*k))
                .collect();
            extras.sort();
            return Err(bad(format!(
                "loaded {} of {} tensors; unexpected extras: {extras:?}",
                self.seen.len(),
                self.hdr.tensors.len()
            )));
        }

        let mut hidden_correction = Dfly2HiddenCorrectionWeights {
            hidden_norm,
            embed_norm,
            gate_proj,
            up_proj,
            down_proj,
            attention: Dfly2AttentiveCorrectionWeights {
                q_in,
                q_a_layernorm,
                q_b_proj,
                kv_in,
                kv_a_layernorm,
                k_b: ac_k_b,
                v_b: ac_v_b,
                o_proj,
                learnable_sink_param: ac_sink,
                block_gate,
                block_gate_bias,
                block_rel_bias,
                block_sink,
            },
            z_proj: None,
        };
        hidden_correction.fuse()?;

        let bytes = self.resident_bytes;
        Ok(Dfly2Weights {
            cfg: self.cfg.clone(),
            mtp_fusion,
            layers,
            model_norm,
            hidden_correction,
            read_bytes: self.read_bytes,
            bytes,
            guard: coordinator().register(bytes),
        })
    }
}

impl Dfly2Weights {
    /// Streams and mixed-quantizes all tensors directly from a pinned
    /// [`Dfly2Snapshot`] without re-opening files or re-reading `config.json`.
    /// Model thread only.
    pub fn load_from_snapshot(snapshot: Dfly2Snapshot) -> Result<Self> {
        let Dfly2Snapshot {
            cfg,
            hdr,
            file,
            cuda_expert_format,
            estimated_bytes,
        } = snapshot;
        let t0 = std::time::Instant::now();
        let loader = StreamLoader::new(
            &cfg,
            &hdr,
            file,
            cuda_expert_format,
            #[cfg(feature = "test-hooks")]
            false,
        );
        let out = loader.load_all();
        crate::array::clear_cache();
        let out = out?;
        if out.bytes != estimated_bytes {
            return Err(bad(format!(
                "loaded resident bytes ({}) != snapshot estimated_bytes ({estimated_bytes})",
                out.bytes
            )));
        }
        tracing::info!(
            "hy_v4_flash DFly2-B{} ({} layers): {} safetensors bytes read, {} resident bytes held, {:.2} s",
            out.cfg.block_size,
            out.cfg.num_hidden_layers,
            out.read_bytes,
            out.bytes,
            t0.elapsed().as_secs_f64()
        );
        Ok(out)
    }

    /// Streams and mixed-quantizes all tensors from `dir` (`config.json` +
    /// `model.safetensors`), validated against `target`. Model thread only.
    pub fn load(dir: &Path, target: &HyV4FlashConfig) -> Result<Self> {
        Self::load_from_snapshot(Dfly2Snapshot::open(dir, target)?)
    }

    /// Test-only exact BF16 loader (keeps routed experts & all projections in BF16
    /// for comparing Mixed Quant vs exact BF16 via `mlx_hy4_bf16_routed_decode`).
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn load_bf16_for_test(dir: &Path) -> Result<Self> {
        let cfg = Dfly2Config::load(dir)?;
        let (st_path, mut file) = open_safetensors_file(dir)?;
        let hdr = read_header_from_file(st_path, &mut file)?;
        let loader = StreamLoader::new(&cfg, &hdr, file, CudaDfly2ExpertFormat::Nvfp4, true);
        let out = loader.load_all();
        crate::array::clear_cache();
        out
    }
}
