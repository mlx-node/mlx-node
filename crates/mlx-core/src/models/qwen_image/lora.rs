//! LoRA adapter loader and linear wrapper for Qwen-Image.
//!
//! Supports LightX2V / Kohya-style Lightning LoRA safetensors
//! (`{prefix}.lora_down.weight`, `{prefix}.lora_up.weight`, `{prefix}.alpha`)
//! as well as Diffusers / PEFT naming (`lora_A.weight`, `lora_B.weight`),
//! with arbitrary scalar alpha dtypes (`BF16`, `F16`, `F32`, `F64`, `I64`, `I32`, ...).
//!
//! `LoraLinear` wraps `LinearProj` (`Standard(Linear)` or `Quantized(QuantizedLinear)`),
//! so quantized GGUF (`Q5_K`/`Q6_K`/`Q8_0`) and dense BF16 weights both apply
//! low-rank adapters dynamically without dequantizing the base weights.

use std::collections::HashMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

use half::{bf16, f16};
use mlx_sys as sys;
use napi::bindgen_prelude::*;
use serde::Deserialize;

use crate::array::alloc::SendPtr;
use crate::array::{DType, MxArray};
use crate::models::quantized_linear::{
    LinearProj, QuantizedLinear, splash_q8_int8_prefill_available, splash_q8_int8_prefill_caps,
    try_prepare_splash_q8_int8_rows,
};
use crate::nn::{Activations, Linear};
use crate::utils::gguf_read::{CHUNK_BYTES, READ_THREADS, Reader};

/// Whether a LoRA projection with `(out_features, rank, dtype)` is eligible for
/// the fused Metal 4 NAX `mlx_qwen_image_lora_addmm_nax` kernel.
fn supports_lora_addmm_nax(out_features: i64, rank: i64, dtype: DType) -> bool {
    dtype == DType::BFloat16
        && rank >= 16
        && rank <= i64::from(i32::MAX)
        && rank % 16 == 0
        && out_features >= 64
        && out_features <= i64::from(i32::MAX)
        && out_features % 64 == 0
        && crate::accelerator::metal_ops_available()
        && crate::accelerator::caps().metal_nax
        && unsafe { sys::mlx_qwen_image_lora_addmm_nax_supported() }
}

/// Backing storage layout for the pre-scaled LoRA up-projection.
///
/// Every adapter retains **exactly one** materialized up-weight buffer on every backend:
/// - `RowMajor`: contiguous `[out_features, rank]` BF16 for fused Metal 4 NAX
///   `mlx_qwen_image_lora_addmm_nax`, paired with a lazy zero-copy strided
///   `[rank, out_features]` view (`transposed_view`) sharing the same buffer.
/// - `Transposed`: contiguous `[rank, out_features]` for portable `addmm` / `matmul`
///   (CUDA, CPU, non-NAX Metal, or NAX-ineligible shapes/dtypes).
#[derive(Clone)]
enum UpScaledLayout {
    RowMajor {
        row_major: MxArray,
        transposed_view: MxArray,
    },
    Transposed(MxArray),
}

/// Low-rank adapter weights for a single linear projection.
///
/// Stores pre-transposed contiguous `down_t` (`[in_features, rank]`) and a single
/// pre-scaled up-projection buffer in the layout required by the active backend
/// (`[out_features, rank]` for Metal 4 NAX fused `lora_addmm_nax`, or
/// `[rank, out_features]` for portable `addmm` on CUDA, CPU, non-NAX Metal, and
/// NAX-ineligible shapes/dtypes) so every [`LoraLinear::forward`] call skips
/// runtime transposes and full-output `mul_scalar` passes with zero duplicate
/// up-weight allocations. `down` and `up` remain zero-copy views for shape/dtype
/// inspection and backwards compatibility.
#[derive(Clone)]
pub struct LoraWeights {
    /// Down-projection `[rank, in_features]` in compute dtype (zero-copy view of `down_t`).
    pub down: MxArray,
    /// Up-projection `[out_features, rank]` in compute dtype (zero-copy view of the single up buffer).
    pub up: MxArray,
    /// Effective multiplier `(alpha / rank as f32) * strength` (pre-baked into `up_layout`).
    pub scale: f32,
    /// Pre-transposed contiguous down-projection `[in_features, rank]`.
    pub(crate) down_t: MxArray,
    /// Single materialized scaled up-projection in either row-major or transposed layout.
    up_layout: UpScaledLayout,
    /// Cached compute dtype of `down_t` / `up_layout` to avoid FFI calls on hot path.
    dtype: DType,
    /// Cached adapter rank (`down.shape[0] == up.shape[1]`).
    rank: i64,
    /// Cached input feature dimension (`down.shape[1] == down_t.shape[0]`).
    in_features: i64,
    /// Cached output feature dimension (`up.shape[0]`).
    out_features: i64,
}

impl LoraWeights {
    /// Construct and validate a `LoraWeights` adapter, lazily precomputing
    /// contiguous `down_t` (`[in_features, rank]`) and a single pre-scaled up-projection
    /// buffer in row-major (`[out_features, rank]`, Metal 4 NAX) or transposed
    /// (`[rank, out_features]`, portable fallback) layout.
    pub fn new(down: MxArray, up: MxArray, scale: f32) -> Result<Self> {
        if !scale.is_finite() {
            return Err(Error::from_reason(format!(
                "LoraWeights scale must be finite, got {scale}"
            )));
        }
        let down_shape = down.shape()?;
        let up_shape = up.shape()?;
        if down_shape.len() != 2 || up_shape.len() != 2 {
            return Err(Error::from_reason(format!(
                "LoraWeights expects 2D down/up matrices, got down={:?} up={:?}",
                down_shape.as_ref(),
                up_shape.as_ref()
            )));
        }
        if down_shape[0] <= 0 || down_shape[0] != up_shape[1] {
            return Err(Error::from_reason(format!(
                "LoraWeights rank mismatch: down={:?}, up={:?}",
                down_shape.as_ref(),
                up_shape.as_ref()
            )));
        }

        let rank = down_shape[0];
        let in_features = down_shape[1];
        let out_features = up_shape[0];
        let dtype = down.dtype()?;
        let up_aligned = if up.dtype()? == dtype {
            up
        } else {
            up.astype(dtype)?
        };

        // Materialize contiguous `[in_features, rank]` and a single pre-scaled up-weight
        // buffer matching the active backend (`[out_features, rank]` for Metal 4 NAX
        // `mlx_qwen_image_lora_addmm_nax`, or `[rank, out_features]` everywhere else).
        // All ops execute on the default GPU stream, promoting loaded host buffers to device memory.
        let down_t = down.transpose(Some(&[1, 0]))?.deep_copy()?;
        let down_view = down_t.transpose(Some(&[1, 0]))?;

        let (up_view, up_layout) = if supports_lora_addmm_nax(out_features, rank, dtype) {
            let row_major = if scale == 1.0 {
                if !crate::accelerator::cuda_ops_available() && !up_aligned.is_oversized_view() {
                    // On Metal unified memory, `up_aligned` (e.g. from `alloc_uninit` or `astype`)
                    // is already a contiguous row-major `StorageModeShared` buffer — reuse it
                    // directly instead of allocating and copying a duplicate buffer when scale == 1.0.
                    up_aligned
                } else {
                    up_aligned.deep_copy()?
                }
            } else {
                up_aligned.mul_scalar(f64::from(scale))?
            };
            let transposed_view = row_major.transpose(Some(&[1, 0]))?;
            let up_view = row_major.clone();
            (
                up_view,
                UpScaledLayout::RowMajor {
                    row_major,
                    transposed_view,
                },
            )
        } else {
            let up_t = up_aligned.transpose(Some(&[1, 0]))?;
            let up_scaled_t = if scale == 1.0 {
                up_t.deep_copy()?
            } else {
                up_t.mul_scalar(f64::from(scale))?
            };
            let up_view = up_scaled_t.transpose(Some(&[1, 0]))?;
            (up_view, UpScaledLayout::Transposed(up_scaled_t))
        };

        Ok(Self {
            down: down_view,
            up: up_view,
            scale,
            down_t,
            up_layout,
            dtype,
            rank,
            in_features,
            out_features,
        })
    }

    /// Adapter rank (`down_t.shape[1] == up_scaled_t.shape[0]`).
    pub fn rank(&self) -> Result<i64> {
        Ok(self.rank)
    }

    /// Input feature dimension (`down_t.shape[0]`).
    pub fn in_features(&self) -> Result<i64> {
        Ok(self.in_features)
    }

    /// Output feature dimension (`up.shape[0]`).
    pub fn out_features(&self) -> Result<i64> {
        Ok(self.out_features)
    }

    /// Effective adapter multiplier `(alpha / rank) * strength`.
    pub fn scale(&self) -> f32 {
        self.scale
    }

    /// Compute dtype of the precomputed adapter weights.
    pub fn dtype(&self) -> DType {
        self.dtype
    }

    /// Borrow pre-transposed contiguous `down_t` (`[in_features, rank]`).
    pub fn down_t(&self) -> &MxArray {
        &self.down_t
    }

    /// Borrow pre-scaled contiguous row-major `up_scaled` (`[out_features, rank]`)
    /// when materialized for Metal 4 NAX `lora_addmm_nax`, or `None` when stored
    /// in transposed `[rank, out_features]` layout.
    pub fn up_scaled(&self) -> Option<&MxArray> {
        match &self.up_layout {
            UpScaledLayout::RowMajor { row_major, .. } => Some(row_major),
            UpScaledLayout::Transposed(_) => None,
        }
    }

    /// Borrow pre-scaled transposed `up_scaled_t` (`[rank, out_features]`).
    ///
    /// On Metal 4 NAX row-major layouts, this is a zero-copy transposed view sharing
    /// the same buffer as [`Self::up_scaled`].
    pub fn up_scaled_t(&self) -> &MxArray {
        match &self.up_layout {
            UpScaledLayout::RowMajor {
                transposed_view, ..
            } => transposed_view,
            UpScaledLayout::Transposed(up_scaled_t) => up_scaled_t,
        }
    }

    /// Borrow the single materialized up-projection buffer for batched load evaluation.
    fn up_backing(&self) -> &MxArray {
        match &self.up_layout {
            UpScaledLayout::RowMajor { row_major, .. } => row_major,
            UpScaledLayout::Transposed(up_scaled_t) => up_scaled_t,
        }
    }
}

/// Collection of LoRA adapters indexed by normalized layer prefix
/// (e.g. `"transformer_blocks.0.attn.to_q"`).
pub struct LoraCollection {
    pub adapters: HashMap<String, LoraWeights>,
}

/// Maximum permitted safetensors JSON header size (64 MiB).
const MAX_SAFETENSORS_HEADER_LEN: u64 = 64 * 1024 * 1024;

/// Maximum aggregate weight byte budget across all LoRA adapters in a single file (4 GiB).
pub const MAX_LORA_TOTAL_BYTES: u64 = 4 * 1024 * 1024 * 1024;

fn target_dtype_elem_bytes(dtype: DType) -> u64 {
    match dtype {
        DType::BFloat16 | DType::Float16 => 2,
        DType::Float32 => 4,
        _ => 4,
    }
}

fn is_supported_weight_dtype(dtype: &str) -> bool {
    matches!(dtype, "BF16" | "F16" | "F32" | "F64")
}

#[cfg(target_endian = "little")]
fn native_weight_dtype(dtype: &str) -> Option<DType> {
    match dtype {
        "BF16" => Some(DType::BFloat16),
        "F16" => Some(DType::Float16),
        "F32" => Some(DType::Float32),
        _ => None,
    }
}

#[cfg(not(target_endian = "little"))]
fn native_weight_dtype(_dtype: &str) -> Option<DType> {
    None
}

fn is_supported_alpha_dtype(dtype: &str) -> bool {
    matches!(
        dtype,
        "BF16"
            | "F16"
            | "F32"
            | "F64"
            | "I64"
            | "U64"
            | "I32"
            | "U32"
            | "I16"
            | "U16"
            | "I8"
            | "U8"
    )
}

#[derive(Debug, Deserialize)]
struct RawTensorInfo {
    dtype: String,
    shape: Vec<u64>,
    data_offsets: [u64; 2],
}

#[derive(Clone, Copy)]
enum KeyKind {
    Down,
    Up,
    Alpha,
}

/// Strip outer wrapper prefixes (`base_model.model.`, `diffusion_model.`, `transformer.`)
/// so keys match Qwen-Image transformer module names cleanly.
fn normalize_prefix(raw: &str) -> &str {
    let mut s = raw;
    if let Some(rest) = s.strip_prefix("base_model.model.") {
        s = rest;
    }
    if let Some(rest) = s.strip_prefix("diffusion_model.") {
        s = rest;
    }
    if let Some(rest) = s.strip_prefix("transformer.") {
        s = rest;
    }
    s
}

/// Parse a safetensors tensor key into `(normalized_layer_prefix, KeyKind)`.
fn classify_lora_key(key: &str) -> Option<(String, KeyKind)> {
    const SUFFIXES: &[(&str, KeyKind)] = &[
        (".lora_down.weight", KeyKind::Down),
        (".lora_up.weight", KeyKind::Up),
        (".lora_A.default.weight", KeyKind::Down),
        (".lora_B.default.weight", KeyKind::Up),
        (".lora_A.weight", KeyKind::Down),
        (".lora_B.weight", KeyKind::Up),
        (".lora_alpha", KeyKind::Alpha),
        (".alpha", KeyKind::Alpha),
    ];

    for &(suffix, kind) in SUFFIXES {
        if let Some(prefix) = key.strip_suffix(suffix) {
            return Some((normalize_prefix(prefix).to_string(), kind));
        }
    }
    None
}

/// Return element byte width for safetensors dtype tags.
fn safetensors_dtype_elem_bytes(dtype: &str) -> Option<u64> {
    match dtype {
        "BOOL" | "I8" | "U8" | "F8_E4M3" | "F8_E5M2" => Some(1),
        "BF16" | "F16" | "I16" | "U16" => Some(2),
        "F32" | "I32" | "U32" => Some(4),
        "F64" | "I64" | "U64" => Some(8),
        _ => None,
    }
}

/// Validate a safetensors header entry against `data_start` and `file_len` before allocating.
fn validate_tensor_info(
    name: &str,
    info: &RawTensorInfo,
    data_start: u64,
    file_len: u64,
) -> Result<usize> {
    let [start, end] = info.data_offsets;
    if start > end {
        return Err(Error::from_reason(format!(
            "Invalid data_offsets for LoRA tensor '{name}': {:?}",
            info.data_offsets
        )));
    }
    let abs_end = data_start
        .checked_add(end)
        .ok_or_else(|| Error::from_reason(format!("Offset overflow for LoRA tensor '{name}'")))?;
    if abs_end > file_len {
        return Err(Error::from_reason(format!(
            "LoRA tensor '{name}' data_offsets {:?} exceed file size {file_len} (data_start={data_start})",
            info.data_offsets
        )));
    }

    let elem_bytes = safetensors_dtype_elem_bytes(&info.dtype).ok_or_else(|| {
        Error::from_reason(format!(
            "Unsupported safetensors dtype '{}' for LoRA tensor '{name}'",
            info.dtype
        ))
    })?;
    let numel = info
        .shape
        .iter()
        .try_fold(1u64, |acc, &dim| acc.checked_mul(dim))
        .ok_or_else(|| {
            Error::from_reason(format!(
                "Shape element count overflow for LoRA tensor '{name}': {:?}",
                info.shape
            ))
        })?;
    let expected_bytes = numel.checked_mul(elem_bytes).ok_or_else(|| {
        Error::from_reason(format!(
            "Byte size overflow for LoRA tensor '{name}': shape={:?}, dtype={}",
            info.shape, info.dtype
        ))
    })?;
    let byte_len = end - start;
    if byte_len != expected_bytes {
        return Err(Error::from_reason(format!(
            "LoRA tensor '{name}' ({}) byte length mismatch: data_offsets span {byte_len} bytes, expected {expected_bytes} for shape {:?}",
            info.dtype, info.shape
        )));
    }
    usize::try_from(byte_len).map_err(|_| {
        Error::from_reason(format!(
            "LoRA tensor '{name}' byte length {byte_len} exceeds addressable memory"
        ))
    })
}

fn read_tensor_bytes(
    file: &mut File,
    data_offset: u64,
    file_len: u64,
    name: &str,
    info: &RawTensorInfo,
) -> Result<Vec<u8>> {
    let byte_len = validate_tensor_info(name, info, data_offset, file_len)?;
    let abs_offset = data_offset
        .checked_add(info.data_offsets[0])
        .ok_or_else(|| Error::from_reason(format!("Offset overflow for LoRA tensor '{name}'")))?;
    file.seek(SeekFrom::Start(abs_offset))
        .map_err(|e| Error::from_reason(format!("Failed to seek LoRA tensor '{name}': {e}")))?;
    let mut buf = vec![0u8; byte_len];
    file.read_exact(&mut buf)
        .map_err(|e| Error::from_reason(format!("Failed to read LoRA tensor '{name}': {e}")))?;
    Ok(buf)
}

/// Decode a scalar alpha tensor from raw safetensors bytes (handles BF16, F16, F32, F64, I64, I32, ...).
fn decode_scalar_alpha(name: &str, info: &RawTensorInfo, bytes: &[u8]) -> Result<f32> {
    let numel = info
        .shape
        .iter()
        .try_fold(1u64, |acc, &dim| acc.checked_mul(dim))
        .ok_or_else(|| {
            Error::from_reason(format!(
                "LoRA alpha '{name}' shape overflow: {:?}",
                info.shape
            ))
        })?;
    if numel != 1 {
        return Err(Error::from_reason(format!(
            "LoRA alpha '{name}' must be a scalar (1 element), got shape {:?}",
            info.shape
        )));
    }
    let expect_len = |want: usize| -> Result<()> {
        if bytes.len() != want {
            return Err(Error::from_reason(format!(
                "LoRA alpha '{name}' ({}) expected {want} bytes, got {}",
                info.dtype,
                bytes.len()
            )));
        }
        Ok(())
    };

    let val = match info.dtype.as_str() {
        "BF16" => {
            expect_len(2)?;
            bf16::from_le_bytes([bytes[0], bytes[1]]).to_f32()
        }
        "F16" => {
            expect_len(2)?;
            f16::from_le_bytes([bytes[0], bytes[1]]).to_f32()
        }
        "F32" => {
            expect_len(4)?;
            f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])
        }
        "F64" => {
            expect_len(8)?;
            let arr: [u8; 8] = bytes
                .try_into()
                .map_err(|_| Error::from_reason("Invalid F64 alpha bytes"))?;
            f64::from_le_bytes(arr) as f32
        }
        "I64" => {
            expect_len(8)?;
            let arr: [u8; 8] = bytes
                .try_into()
                .map_err(|_| Error::from_reason("Invalid I64 alpha bytes"))?;
            i64::from_le_bytes(arr) as f32
        }
        "U64" => {
            expect_len(8)?;
            let arr: [u8; 8] = bytes
                .try_into()
                .map_err(|_| Error::from_reason("Invalid U64 alpha bytes"))?;
            u64::from_le_bytes(arr) as f32
        }
        "I32" => {
            expect_len(4)?;
            i32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) as f32
        }
        "U32" => {
            expect_len(4)?;
            u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) as f32
        }
        "I16" => {
            expect_len(2)?;
            i16::from_le_bytes([bytes[0], bytes[1]]) as f32
        }
        "U16" => {
            expect_len(2)?;
            u16::from_le_bytes([bytes[0], bytes[1]]) as f32
        }
        "I8" => {
            expect_len(1)?;
            (bytes[0] as i8) as f32
        }
        "U8" => {
            expect_len(1)?;
            bytes[0] as f32
        }
        other => {
            return Err(Error::from_reason(format!(
                "Unsupported LoRA alpha dtype '{other}' for '{name}'"
            )));
        }
    };
    if !val.is_finite() {
        return Err(Error::from_reason(format!(
            "LoRA alpha '{name}' must be finite, got {val}"
        )));
    }
    Ok(val)
}

/// Fallback decoder for non-native safetensors weight dtypes (e.g. `F64` or big-endian hosts).
fn decode_weight_matrix_fallback(
    name: &str,
    dtype: &str,
    shape: [i64; 2],
    bytes: &[u8],
) -> Result<MxArray> {
    let numel = usize::try_from(
        (shape[0] as u64)
            .checked_mul(shape[1] as u64)
            .ok_or_else(|| Error::from_reason(format!("LoRA weight '{name}' shape overflow")))?,
    )
    .map_err(|_| Error::from_reason(format!("LoRA weight '{name}' element count exceeds usize")))?;

    match dtype {
        "BF16" => {
            if bytes.len() != numel * 2 {
                return Err(Error::from_reason(format!(
                    "LoRA BF16 weight '{name}' byte length mismatch: got {}, expected {}",
                    bytes.len(),
                    numel * 2
                )));
            }
            let u16_data: Vec<u16> = bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| u16::from_le_bytes(*c))
                .collect();
            MxArray::from_bfloat16(&u16_data, &shape)
        }
        "F16" => {
            if bytes.len() != numel * 2 {
                return Err(Error::from_reason(format!(
                    "LoRA F16 weight '{name}' byte length mismatch: got {}, expected {}",
                    bytes.len(),
                    numel * 2
                )));
            }
            let u16_data: Vec<u16> = bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| u16::from_le_bytes(*c))
                .collect();
            MxArray::from_float16(&u16_data, &shape)
        }
        "F32" => {
            if bytes.len() != numel * 4 {
                return Err(Error::from_reason(format!(
                    "LoRA F32 weight '{name}' byte length mismatch: got {}, expected {}",
                    bytes.len(),
                    numel * 4
                )));
            }
            let f32_data: Vec<f32> = bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .collect();
            MxArray::from_float32(&f32_data, &shape)
        }
        "F64" => {
            if bytes.len() != numel * 8 {
                return Err(Error::from_reason(format!(
                    "LoRA F64 weight '{name}' byte length mismatch: got {}, expected {}",
                    bytes.len(),
                    numel * 8
                )));
            }
            let f32_data: Vec<f32> = bytes
                .as_chunks::<8>()
                .0
                .iter()
                .map(|c| f64::from_le_bytes(*c) as f32)
                .collect();
            MxArray::from_float32(&f32_data, &shape)
        }
        other => Err(Error::from_reason(format!(
            "Unsupported LoRA weight dtype '{other}' for '{name}'"
        ))),
    }
}

struct PendingAdapter {
    down: Option<(String, RawTensorInfo)>,
    up: Option<(String, RawTensorInfo)>,
    alpha: Option<(String, RawTensorInfo)>,
}

struct ValidatedWeightSpec {
    name: String,
    dtype: String,
    shape: [i64; 2],
    abs_offset: u64,
    byte_len: usize,
}

struct ValidatedAdapter {
    prefix: String,
    down: ValidatedWeightSpec,
    up: ValidatedWeightSpec,
    scale: f32,
}

/// Shared metadata-first safetensors header & scalar `.alpha` validation pass.
///
/// Validates all header invariants, non-overlapping spans, duplicate normalized targets,
/// `known_targets` membership & shapes, aggregate byte budget, and finite `.alpha` scalars
/// (~2 KiB total) without touching any weight matrix payload bytes.
fn parse_and_validate_safetensors_header(
    path_ref: &Path,
    strength: f32,
    target_dtype: DType,
    known_targets: Option<&HashMap<String, (i64, i64)>>,
) -> Result<(File, Vec<ValidatedAdapter>)> {
    if !strength.is_finite() {
        return Err(Error::from_reason(format!(
            "LoRA strength must be finite, got {strength}"
        )));
    }

    let mut file = File::open(path_ref).map_err(|e| {
        Error::from_reason(format!(
            "Failed to open LoRA safetensors {}: {}",
            path_ref.display(),
            e
        ))
    })?;
    let file_len = file
        .metadata()
        .map_err(|e| {
            Error::from_reason(format!(
                "Failed to stat LoRA safetensors {}: {}",
                path_ref.display(),
                e
            ))
        })?
        .len();

    let mut header_len_bytes = [0u8; 8];
    file.read_exact(&mut header_len_bytes).map_err(|e| {
        Error::from_reason(format!(
            "Failed to read LoRA safetensors header length: {}",
            e
        ))
    })?;
    let header_len_u64 = u64::from_le_bytes(header_len_bytes);
    if header_len_u64 > MAX_SAFETENSORS_HEADER_LEN {
        return Err(Error::from_reason(format!(
            "Invalid LoRA safetensors header length: {header_len_u64} (max {MAX_SAFETENSORS_HEADER_LEN})"
        )));
    }
    let data_offset = 8u64
        .checked_add(header_len_u64)
        .filter(|&end| end <= file_len)
        .ok_or_else(|| {
            Error::from_reason(format!(
                "LoRA safetensors header length {header_len_u64} exceeds file size {file_len}"
            ))
        })?;
    let header_len = usize::try_from(header_len_u64).map_err(|_| {
        Error::from_reason(format!(
            "LoRA safetensors header length {header_len_u64} exceeds addressable memory"
        ))
    })?;

    let mut header_bytes = vec![0u8; header_len];
    file.read_exact(&mut header_bytes).map_err(|e| {
        Error::from_reason(format!("Failed to read LoRA safetensors header: {}", e))
    })?;

    let header_val: serde_json::Value = serde_json::from_slice(&header_bytes).map_err(|e| {
        Error::from_reason(format!(
            "Failed to parse LoRA safetensors header JSON: {}",
            e
        ))
    })?;
    let header_obj = header_val
        .as_object()
        .ok_or_else(|| Error::from_reason("LoRA safetensors header must be a JSON object"))?;

    let mut spans: Vec<(u64, u64, &str)> = Vec::new();
    let mut grouped: HashMap<String, PendingAdapter> = HashMap::new();
    for (key, value) in header_obj {
        if key == "__metadata__" {
            continue;
        }
        let info: RawTensorInfo = serde_json::from_value(value.clone()).map_err(|e| {
            Error::from_reason(format!(
                "Failed to parse LoRA tensor metadata for '{key}': {e}"
            ))
        })?;
        // Validate every tensor entry's offsets, dtype, and shape against file_len before any allocation.
        validate_tensor_info(key, &info, data_offset, file_len)?;
        let [start, end] = info.data_offsets;
        if start < end {
            spans.push((start, end, key.as_str()));
        }

        let Some((prefix, kind)) = classify_lora_key(key) else {
            continue;
        };
        let entry = grouped.entry(prefix).or_insert_with(|| PendingAdapter {
            down: None,
            up: None,
            alpha: None,
        });
        let (slot, label) = match kind {
            KeyKind::Down => (&mut entry.down, "down"),
            KeyKind::Up => (&mut entry.up, "up"),
            KeyKind::Alpha => (&mut entry.alpha, "alpha"),
        };
        if let Some((existing_key, _)) = slot {
            return Err(Error::from_reason(format!(
                "Ambiguous duplicate LoRA {label} entry for normalized target: '{existing_key}' and '{key}'"
            )));
        }
        *slot = Some((key.clone(), info));
    }

    // Reject overlapping or aliased safetensors data_offsets across all tensors.
    spans.sort_unstable_by_key(|&(start, end, _)| (start, end));
    for pair in spans.windows(2) {
        let (prev_start, prev_end, prev_name) = pair[0];
        let (next_start, next_end, next_name) = pair[1];
        if prev_end > next_start {
            return Err(Error::from_reason(format!(
                "Overlapping safetensors data_offsets between '{prev_name}' ([{prev_start}, {prev_end}]) and '{next_name}' ([{next_start}, {next_end}])"
            )));
        }
    }

    if known_targets.is_some() && grouped.is_empty() {
        return Err(Error::new(
            Status::InvalidArg,
            "LoRA collection contains no adapters",
        ));
    }

    let target_elem_bytes = target_dtype_elem_bytes(target_dtype);
    let mut total_lora_bytes: u64 = 0;
    let mut unknown_keys: Vec<String> = Vec::new();
    let mut pending_validated = Vec::with_capacity(grouped.len());

    for (prefix, pending) in grouped {
        let (down_name, down_info) = pending.down.ok_or_else(|| {
            Error::from_reason(format!(
                "Incomplete LoRA adapter '{prefix}': missing lora_down / lora_A weight"
            ))
        })?;
        let (up_name, up_info) = pending.up.ok_or_else(|| {
            Error::from_reason(format!(
                "Incomplete LoRA adapter '{prefix}': missing lora_up / lora_B weight"
            ))
        })?;

        if down_info.shape.len() != 2 || up_info.shape.len() != 2 {
            return Err(Error::from_reason(format!(
                "LoRA adapter '{prefix}' expects 2D down/up matrices, got down={:?} up={:?}",
                down_info.shape, up_info.shape
            )));
        }
        if down_info.shape[0] == 0
            || down_info.shape[1] == 0
            || up_info.shape[0] == 0
            || down_info.shape[0] != up_info.shape[1]
        {
            return Err(Error::from_reason(format!(
                "LoRA rank/shape mismatch for '{prefix}': down={:?}, up={:?}",
                down_info.shape, up_info.shape
            )));
        }
        let down_rank = i64::try_from(down_info.shape[0]).map_err(|_| {
            Error::from_reason(format!(
                "LoRA weight '{down_name}' row dimension {} exceeds i64",
                down_info.shape[0]
            ))
        })?;
        let down_in = i64::try_from(down_info.shape[1]).map_err(|_| {
            Error::from_reason(format!(
                "LoRA weight '{down_name}' col dimension {} exceeds i64",
                down_info.shape[1]
            ))
        })?;
        let up_out = i64::try_from(up_info.shape[0]).map_err(|_| {
            Error::from_reason(format!(
                "LoRA weight '{up_name}' row dimension {} exceeds i64",
                up_info.shape[0]
            ))
        })?;
        if down_rank <= 0 {
            return Err(Error::from_reason(format!(
                "LoRA rank/shape mismatch for '{prefix}': down={:?}, up={:?}",
                down_info.shape, up_info.shape
            )));
        }

        if !is_supported_weight_dtype(&down_info.dtype) {
            return Err(Error::from_reason(format!(
                "Unsupported LoRA weight dtype '{}' for '{down_name}'",
                down_info.dtype
            )));
        }
        if !is_supported_weight_dtype(&up_info.dtype) {
            return Err(Error::from_reason(format!(
                "Unsupported LoRA weight dtype '{}' for '{up_name}'",
                up_info.dtype
            )));
        }
        if let Some((ref alpha_name, ref alpha_info)) = pending.alpha {
            let alpha_numel = alpha_info
                .shape
                .iter()
                .try_fold(1u64, |acc, &dim| acc.checked_mul(dim))
                .ok_or_else(|| {
                    Error::from_reason(format!(
                        "LoRA alpha '{alpha_name}' shape overflow: {:?}",
                        alpha_info.shape
                    ))
                })?;
            if alpha_numel != 1 {
                return Err(Error::from_reason(format!(
                    "LoRA alpha '{alpha_name}' must be a scalar (1 element), got shape {:?}",
                    alpha_info.shape
                )));
            }
            if !is_supported_alpha_dtype(&alpha_info.dtype) {
                return Err(Error::from_reason(format!(
                    "Unsupported LoRA alpha dtype '{}' for '{alpha_name}'",
                    alpha_info.dtype
                )));
            }
        }

        if let Some(targets) = known_targets {
            if let Some(&(expected_out, expected_in)) = targets.get(&prefix) {
                if up_out != expected_out || down_in != expected_in {
                    return Err(Error::new(
                        Status::InvalidArg,
                        format!(
                            "LoRA adapter '{prefix}' shape mismatch: expected out={expected_out}, in={expected_in}, got up={:?}, down={:?}",
                            up_info.shape, down_info.shape
                        ),
                    ));
                }
            } else {
                unknown_keys.push(prefix.clone());
            }
        }

        let down_raw = down_info.data_offsets[1] - down_info.data_offsets[0];
        let down_decoded = down_info.shape[0]
            .checked_mul(down_info.shape[1])
            .and_then(|n| n.checked_mul(target_elem_bytes))
            .ok_or_else(|| {
                Error::from_reason(format!("LoRA weight '{down_name}' byte size overflow"))
            })?;
        let up_raw = up_info.data_offsets[1] - up_info.data_offsets[0];
        let up_decoded = up_info.shape[0]
            .checked_mul(up_info.shape[1])
            .and_then(|n| n.checked_mul(target_elem_bytes))
            .ok_or_else(|| {
                Error::from_reason(format!("LoRA weight '{up_name}' byte size overflow"))
            })?;
        let alpha_raw = pending.alpha.as_ref().map_or(0u64, |(_, info)| {
            info.data_offsets[1] - info.data_offsets[0]
        });
        let adapter_bytes = down_raw
            .max(down_decoded)
            .checked_add(up_raw.max(up_decoded))
            .and_then(|n| n.checked_add(alpha_raw))
            .ok_or_else(|| {
                Error::from_reason(format!("LoRA adapter '{prefix}' byte size overflow"))
            })?;
        total_lora_bytes = total_lora_bytes
            .checked_add(adapter_bytes)
            .filter(|&sum| sum <= MAX_LORA_TOTAL_BYTES)
            .ok_or_else(|| {
                Error::from_reason(format!(
                    "LoRA aggregate weight size exceeds max {MAX_LORA_TOTAL_BYTES} bytes"
                ))
            })?;

        let down_abs = data_offset
            .checked_add(down_info.data_offsets[0])
            .ok_or_else(|| {
                Error::from_reason(format!("Offset overflow for LoRA tensor '{down_name}'"))
            })?;
        let up_abs = data_offset
            .checked_add(up_info.data_offsets[0])
            .ok_or_else(|| {
                Error::from_reason(format!("Offset overflow for LoRA tensor '{up_name}'"))
            })?;
        let down_byte_len = usize::try_from(down_raw).map_err(|_| {
            Error::from_reason(format!(
                "LoRA tensor '{down_name}' byte length {down_raw} exceeds addressable memory"
            ))
        })?;
        let up_byte_len = usize::try_from(up_raw).map_err(|_| {
            Error::from_reason(format!(
                "LoRA tensor '{up_name}' byte length {up_raw} exceeds addressable memory"
            ))
        })?;

        pending_validated.push((
            prefix,
            down_rank,
            ValidatedWeightSpec {
                name: down_name,
                dtype: down_info.dtype,
                shape: [down_rank, down_in],
                abs_offset: down_abs,
                byte_len: down_byte_len,
            },
            ValidatedWeightSpec {
                name: up_name,
                dtype: up_info.dtype,
                shape: [up_out, down_rank],
                abs_offset: up_abs,
                byte_len: up_byte_len,
            },
            pending.alpha,
        ));
    }

    if !unknown_keys.is_empty() {
        unknown_keys.sort_unstable();
        return Err(Error::new(
            Status::InvalidArg,
            format!(
                "LoRA collection contains {} unknown projection(s) not present in QwenImageTransformer (first unknown: '{}')",
                unknown_keys.len(),
                unknown_keys[0]
            ),
        ));
    }

    // Read tiny scalar `.alpha` tensors in file-offset order (~2 KiB total across 720 adapters).
    let mut alpha_order: Vec<usize> = pending_validated
        .iter()
        .enumerate()
        .filter_map(|(idx, (_, _, _, _, alpha))| alpha.as_ref().map(|_| idx))
        .collect();
    alpha_order.sort_unstable_by_key(|&idx| {
        pending_validated[idx]
            .4
            .as_ref()
            .map_or(0, |(_, info)| info.data_offsets[0])
    });

    let mut alphas: Vec<Option<f32>> = vec![None; pending_validated.len()];
    for idx in alpha_order {
        if let Some((ref alpha_name, ref alpha_info)) = pending_validated[idx].4 {
            let alpha_bytes =
                read_tensor_bytes(&mut file, data_offset, file_len, alpha_name, alpha_info)?;
            alphas[idx] = Some(decode_scalar_alpha(alpha_name, alpha_info, &alpha_bytes)?);
        }
    }

    let mut validated = Vec::with_capacity(pending_validated.len());
    for ((prefix, rank, down, up, _), alpha_opt) in pending_validated.into_iter().zip(alphas) {
        let alpha = alpha_opt.unwrap_or(rank as f32);
        let scale = (alpha / (rank as f32)) * strength;
        if !scale.is_finite() {
            return Err(Error::from_reason(format!(
                "LoRA adapter '{prefix}' produced non-finite scale {scale}"
            )));
        }
        validated.push(ValidatedAdapter {
            prefix,
            down,
            up,
            scale,
        });
    }

    Ok((file, validated))
}

enum RawWeightSlot {
    Native {
        array: MxArray,
        ptr: SendPtr<u8>,
    },
    Fallback {
        name: String,
        dtype: String,
        shape: [i64; 2],
        bytes: Vec<u8>,
    },
}

impl LoraCollection {
    /// Load all LoRA adapters from a `.safetensors` file.
    ///
    /// - Supports both Kohya/LightX2V (`lora_down.weight`, `lora_up.weight`, `alpha`)
    ///   and Diffusers/PEFT (`lora_A.weight`, `lora_B.weight`) naming.
    /// - Strips optional `base_model.model.`, `diffusion_model.`, or `transformer.` prefixes.
    /// - Defaults `alpha = rank as f32` when no `.alpha` tensor is present.
    /// - Casts loaded weights to `target_dtype` if their stored dtype differs.
    pub fn from_safetensors<P: AsRef<Path>>(
        path: P,
        strength: f32,
        target_dtype: DType,
    ) -> Result<Self> {
        Self::from_safetensors_validated(path, strength, target_dtype, None)
    }

    /// Validate a LoRA `.safetensors` file using header metadata and tiny scalar `.alpha`
    /// reads only, WITHOUT reading any weight matrix payload bytes from disk.
    ///
    /// Runs the exact header validation, non-overlapping `data_offsets` check, duplicate
    /// normalized key check, optional `known_targets` membership & shape check, byte-budget
    /// check, and finite `.alpha` scalar check. Returns the number of validated adapters.
    pub fn validate_safetensors_metadata<P: AsRef<Path>>(
        path: P,
        strength: f32,
        known_targets: Option<&HashMap<String, (i64, i64)>>,
    ) -> Result<usize> {
        let (_, validated) = parse_and_validate_safetensors_header(
            path.as_ref(),
            strength,
            DType::BFloat16,
            known_targets,
        )?;
        Ok(validated.len())
    }

    /// Load all LoRA adapters from a `.safetensors` file with metadata-first validation.
    ///
    /// Before reading any tensor payload bytes from disk, validates:
    /// - Every tensor's `data_offsets`, dtype, and `shape * elem_bytes` against `file_len`
    /// - Non-overlapping `data_offsets` across all tensors in the header
    /// - Complete 2D `(down, up)` pairs with matching positive `rank` and supported dtypes
    /// - Optional `known_targets` membership and `(out_features, in_features)` dimensions
    /// - Aggregate decoded weight budget (`<= MAX_LORA_TOTAL_BYTES`)
    ///
    /// Native little-endian `BF16` / `F16` / `F32` weights are read in file-offset order
    /// directly into uninitialized MLX buffers across 8 parallel `ReadAt` worker threads
    /// (zero intermediate `Vec<u8>`/`Vec<u16>` copies), then batch-cast, transposed, and
    /// pre-scaled in a single `MxArray::eval_arrays_with_context` call.
    pub fn from_safetensors_validated<P: AsRef<Path>>(
        path: P,
        strength: f32,
        target_dtype: DType,
        known_targets: Option<&HashMap<String, (i64, i64)>>,
    ) -> Result<Self> {
        let path_ref = path.as_ref();
        let (file, validated) =
            parse_and_validate_safetensors_header(path_ref, strength, target_dtype, known_targets)?;

        if validated.is_empty() {
            return Ok(Self {
                adapters: HashMap::new(),
            });
        }

        // Allocate all destination slots up front (2 slots per adapter: down = 2*i, up = 2*i+1).
        let total_slots = validated.len() * 2;
        let mut raw_slots: Vec<RawWeightSlot> = Vec::with_capacity(total_slots);
        let mut slot_offsets: Vec<(u64, usize, usize)> = Vec::with_capacity(total_slots);

        for adapter in &validated {
            for spec in [&adapter.down, &adapter.up] {
                let slot_idx = raw_slots.len();
                if let Some(src_dtype) = native_weight_dtype(&spec.dtype) {
                    let (array, ptr, alloc_bytes) = MxArray::alloc_uninit(&spec.shape, src_dtype)?;
                    if alloc_bytes != spec.byte_len {
                        return Err(Error::from_reason(format!(
                            "LoRA weight '{}' alloc_uninit size mismatch: allocated {alloc_bytes}, expected {}",
                            spec.name, spec.byte_len
                        )));
                    }
                    raw_slots.push(RawWeightSlot::Native { array, ptr });
                } else {
                    raw_slots.push(RawWeightSlot::Fallback {
                        name: spec.name.clone(),
                        dtype: spec.dtype.clone(),
                        shape: spec.shape,
                        bytes: vec![0u8; spec.byte_len],
                    });
                }
                slot_offsets.push((spec.abs_offset, spec.byte_len, slot_idx));
            }
        }

        // Sort reads by file offset for optimal sequential disk/NVMe throughput, then
        // collect pointers AFTER `raw_slots` has finished growing so every buffer address
        // remains pinned for the lifetime of the scoped reader threads.
        slot_offsets.sort_unstable_by_key(|&(off, _, _)| off);
        let read_jobs: Vec<(u64, SendPtr<u8>, usize)> = slot_offsets
            .iter()
            .map(|&(abs_offset, byte_len, slot_idx)| {
                let ptr = match &mut raw_slots[slot_idx] {
                    RawWeightSlot::Native { ptr, .. } => *ptr,
                    RawWeightSlot::Fallback { bytes, .. } => SendPtr(bytes.as_mut_ptr()),
                };
                (abs_offset, ptr, byte_len)
            })
            .collect();

        // Execute parallel positional reads directly into the MLX / fallback buffers.
        // `raw_slots` was declared before the scope and outlives all worker threads even
        // on early error return or panic.
        std::thread::scope(|scope| -> Result<()> {
            let reader = Reader::start(scope, &file, path_ref, READ_THREADS, CHUNK_BYTES);
            for &(abs_offset, ptr, byte_len) in &read_jobs {
                if byte_len > 0 {
                    reader.submit(0, ptr, byte_len, abs_offset);
                }
            }
            if read_jobs.iter().any(|&(_, _, len)| len > 0)
                && let Err(err) = reader.wait(0)
            {
                reader.stop();
                reader.wait_all_issued();
                return Err(err.into());
            }
            Ok(())
        })?;

        // Convert loaded raw slots into `LoraWeights` (building lazy cast + contiguous
        // `down_t` and a single backend-appropriate scaled up-projection graph), then
        // materialize all adapters in one batched eval.
        let mut slot_iter = raw_slots.into_iter();
        let mut adapters = HashMap::with_capacity(validated.len());
        let mut eval_arrays: Vec<MxArray> = Vec::with_capacity(validated.len() * 2);

        for adapter in validated {
            let down_slot = slot_iter
                .next()
                .ok_or_else(|| Error::from_reason("Internal error: missing down weight slot"))?;
            let up_slot = slot_iter
                .next()
                .ok_or_else(|| Error::from_reason("Internal error: missing up weight slot"))?;

            let down_raw = match down_slot {
                RawWeightSlot::Native { array, .. } => array,
                RawWeightSlot::Fallback {
                    name,
                    dtype,
                    shape,
                    bytes,
                } => decode_weight_matrix_fallback(&name, &dtype, shape, &bytes)?,
            };
            let up_raw = match up_slot {
                RawWeightSlot::Native { array, .. } => array,
                RawWeightSlot::Fallback {
                    name,
                    dtype,
                    shape,
                    bytes,
                } => decode_weight_matrix_fallback(&name, &dtype, shape, &bytes)?,
            };

            let down = if down_raw.dtype()? == target_dtype {
                down_raw
            } else {
                down_raw.astype(target_dtype)?
            };
            let up = if up_raw.dtype()? == target_dtype {
                up_raw
            } else {
                up_raw.astype(target_dtype)?
            };

            let weights = LoraWeights::new(down, up, adapter.scale)?;
            eval_arrays.push(weights.down_t.clone());
            if !weights.up_backing().is_available() {
                eval_arrays.push(weights.up_backing().clone());
            }
            adapters.insert(adapter.prefix, weights);
        }

        if !eval_arrays.is_empty() {
            let eval_refs: Vec<&MxArray> = eval_arrays.iter().collect();
            MxArray::eval_arrays_with_context(&eval_refs, "qwen_image_lora_load")?;
            crate::array::memory::synchronize_checked("qwen_image_lora_load")?;
        }

        Ok(Self { adapters })
    }

    /// Number of loaded LoRA adapters.
    pub fn len(&self) -> usize {
        self.adapters.len()
    }

    /// Whether the collection contains no adapters.
    pub fn is_empty(&self) -> bool {
        self.adapters.is_empty()
    }

    /// Iterate over normalized layer prefixes present in this collection.
    pub fn keys(&self) -> impl Iterator<Item = &str> {
        self.adapters.keys().map(String::as_str)
    }

    /// Look up an adapter by normalized layer prefix.
    pub fn get(&self, key: &str) -> Option<&LoraWeights> {
        self.adapters.get(key)
    }

    /// Take ownership of an adapter by normalized layer prefix.
    pub fn remove(&mut self, key: &str) -> Option<LoraWeights> {
        self.adapters.remove(key)
    }
}

/// Apply tanh GELU approximation, preferring the AOT Metal kernel when available
/// and falling back cleanly to [`Activations::gelu`] on non-Metal / unsupported inputs.
#[inline]
fn apply_gelu_approx(x: &MxArray) -> Result<MxArray> {
    if crate::accelerator::metal_ops_available() {
        // SAFETY: `x` is a live `MxArray` handle; null bias denotes no additive bias.
        let handle = unsafe {
            sys::mlx_qwen_image_bias_gelu_approx(x.as_raw_ptr().cast_const(), std::ptr::null())
        };
        if !handle.is_null() {
            return MxArray::from_handle(handle, "qwen_image_gelu_approx");
        }
    }
    Activations::gelu(x)
}

/// Fuse `epilogue(base + h @ up_scaled^T)` using Metal 4 NAX (`mlx_qwen_image_lora_addmm_nax`)
/// when active on Apple10+ with BF16 tensors, falling back cleanly to portable `addmm` / `matmul`
/// plus optional `gelu_approx` on non-NAX Metal (M1–M4), CUDA, CPU, or unsupported rank/N.
fn apply_lora_up_with_epilogue(
    base: MxArray,
    h: &MxArray,
    lora: &LoraWeights,
    gelu_approx: bool,
) -> Result<MxArray> {
    let out_dtype = base.dtype()?;
    let h_dtype = h.dtype()?;

    if let UpScaledLayout::RowMajor { ref row_major, .. } = lora.up_layout
        && crate::accelerator::metal_ops_available()
        && out_dtype == DType::BFloat16
        && h_dtype == DType::BFloat16
        && lora.dtype == DType::BFloat16
    {
        let epilogue = if gelu_approx { 1 } else { 0 };
        // SAFETY: all three input handles are valid live `MxArray` pointers; C++ validates
        // shape/contiguity/NAX constraints and returns null on contract miss.
        let handle = unsafe {
            sys::mlx_qwen_image_lora_addmm_nax(
                h.as_raw_ptr().cast_const(),
                row_major.as_raw_ptr().cast_const(),
                base.as_raw_ptr().cast_const(),
                epilogue,
            )
        };
        if !handle.is_null() {
            return MxArray::from_handle(handle, "qwen_image_lora_addmm_nax");
        }
    }

    let h_cast;
    let h_ref = if h_dtype == lora.dtype {
        h
    } else {
        h_cast = h.astype(lora.dtype)?;
        &h_cast
    };

    let up_t = lora.up_scaled_t();
    let combined = if out_dtype == lora.dtype {
        h_ref.addmm(&base, up_t, None, None)?
    } else {
        let delta = h_ref.matmul(up_t)?.astype(out_dtype)?;
        base.add(&delta)?
    };

    if gelu_approx {
        apply_gelu_approx(&combined)
    } else {
        Ok(combined)
    }
}

/// Try Metal 4 NAX native `int8 x bf16 -> f32` LoRA down-projection
/// `h = (x_q * x_sa) @ down_t` directly from pre-quantized Splash Tiled64 `(xq, x_sa)`.
///
/// Returns `Ok(None)` when off-contract (non-Metal, non-NAX, non-BF16 `down_t`,
/// invalid `rows` / `out_shape`, or pipeline unavailable) so callers fall back cleanly.
pub(crate) fn try_int8_lora_down_nax(
    xq: &MxArray,
    x_sa: &MxArray,
    down_t: &MxArray,
    rows: i32,
    out_shape: &[i32],
) -> Result<Option<MxArray>> {
    if !crate::accelerator::metal_ops_available()
        || !crate::accelerator::caps().metal_nax
        || rows <= 0
        || !(2..=8).contains(&out_shape.len())
        || down_t.dtype()? != DType::BFloat16
    {
        return Ok(None);
    }
    // SAFETY: all input pointers are live `MxArray` handles and `out_shape` has
    // length `out_shape.len() as i32` in `2..=8`; C++ validates every shape/dtype
    // invariant and returns null on contract miss.
    let handle = unsafe {
        sys::mlx_qwen_image_int8_lora_down_nax(
            xq.as_raw_ptr().cast_const(),
            x_sa.as_raw_ptr().cast_const(),
            down_t.as_raw_ptr().cast_const(),
            rows,
            out_shape.len() as i32,
            out_shape.as_ptr(),
        )
    };
    if handle.is_null() {
        return Ok(None);
    }
    MxArray::from_handle(handle, "qwen_image_int8_lora_down_nax").map(Some)
}

#[inline]
fn q8_only_shape_i32(rows: i32, out_ndim: i32, last_dim: i64) -> Option<([i32; 3], usize)> {
    let last = i32::try_from(last_dim).ok()?;
    if rows <= 0 || last <= 0 {
        return None;
    }
    match out_ndim {
        2 => Some(([rows, last, 0], 2)),
        3 => Some(([1, rows, last], 3)),
        _ => None,
    }
}

#[inline]
fn q8_only_shape_i64(rows: i32, out_ndim: i32, last_dim: i64) -> Option<([i64; 3], usize)> {
    if rows <= 0 || last_dim <= 0 {
        return None;
    }
    match out_ndim {
        2 => Some(([i64::from(rows), last_dim, 0], 2)),
        3 => Some(([1, i64::from(rows), last_dim], 3)),
        _ => None,
    }
}

#[inline]
fn replace_last_dim_i32(in_shape: &[i64], last_dim: i64) -> Option<Vec<i32>> {
    if !(2..=8).contains(&in_shape.len()) || last_dim <= 0 {
        return None;
    }
    let last = i32::try_from(last_dim).ok()?;
    let mut out = Vec::with_capacity(in_shape.len());
    for &d in &in_shape[..in_shape.len() - 1] {
        let d32 = i32::try_from(d).ok()?;
        if d32 <= 0 {
            return None;
        }
        out.push(d32);
    }
    out.push(last);
    Some(out)
}

/// Linear projection with an optional dynamically applied LoRA adapter.
///
/// Wraps `LinearProj` so both dense (`LinearProj::Standard`) and quantized
/// (`LinearProj::Quantized`, e.g. GGUF `Q5_K`/`Q6_K`/`Q8_0`) projections support
/// LoRA without merging or dequantizing the base weights.
pub struct LoraLinear {
    base: LinearProj,
    lora: Option<LoraWeights>,
}

impl LoraLinear {
    /// Wrap a `LinearProj` with no LoRA adapter attached.
    pub fn new(base: LinearProj) -> Self {
        Self { base, lora: None }
    }

    /// Wrap a `LinearProj` with an optional LoRA adapter.
    pub fn with_lora(base: LinearProj, lora: Option<LoraWeights>) -> Self {
        Self { base, lora }
    }

    /// Convenience constructor wrapping a dense `Linear` layer.
    pub fn from_linear(linear: Linear) -> Self {
        Self::new(LinearProj::Standard(linear))
    }

    /// Convenience constructor wrapping a `QuantizedLinear` layer.
    pub fn from_quantized(quantized: QuantizedLinear) -> Self {
        Self::new(LinearProj::Quantized(quantized))
    }

    /// Convenience constructor wrapping any [`LinearProj`] variant.
    pub fn from_proj(base: LinearProj) -> Self {
        Self::new(base)
    }

    /// Whether the underlying base projection uses Metal 4 NAX Splash Tiled64 Q8.
    pub(crate) fn is_splash_tiled64_q8(&self) -> bool {
        matches!(self.base, LinearProj::SplashTiled64Q8(_))
    }

    /// Attach (or replace) a LoRA adapter on this linear layer.
    pub fn attach_lora(&mut self, lora: LoraWeights) {
        self.lora = Some(lora);
    }

    /// Detach any active LoRA adapter.
    pub fn clear_lora(&mut self) {
        self.lora = None;
    }

    /// Whether a LoRA adapter is currently attached.
    pub fn has_lora(&self) -> bool {
        self.lora.is_some()
    }

    /// Whether this layer can run directly from pre-quantized Splash Tiled64 INT8
    /// activations `(xq, x_sa)` without a BF16 input buffer — either because it has
    /// no active LoRA (with `bm64` prefill enabled) or because its active LoRA satisfies
    /// the Metal 4 NAX native `int8 x bf16 -> f32` down-projection
    /// (`mlx_qwen_image_int8_lora_down_nax`) and `bm64_lora` / `bm64_lora_gelu`
    /// up-projection contracts under the active precision plan.
    pub(crate) fn supports_int8_lora_down(&self) -> bool {
        let LinearProj::SplashTiled64Q8(sq8) = &self.base else {
            return false;
        };
        let Some(ref lora) = self.lora else {
            return splash_q8_int8_prefill_available();
        };
        if lora.scale == 0.0 {
            return splash_q8_int8_prefill_available();
        }
        let in_features = sq8.in_features();
        let out_features = sq8.out_features();
        lora.dtype == DType::BFloat16
            && lora.up_scaled().is_some()
            && lora.in_features == in_features
            && lora.out_features == out_features
            && in_features >= 64
            && in_features <= i64::from(i32::MAX)
            && in_features % 64 == 0
            && out_features >= 64
            && out_features <= i64::from(i32::MAX)
            && out_features % 64 == 0
            && lora.rank >= 16
            && lora.rank <= i64::from(i32::MAX)
            && lora.rank % 16 == 0
            && splash_q8_int8_prefill_caps(true, false)
            && unsafe { sys::mlx_qwen_image_int8_lora_down_nax_supported() }
    }

    /// Whether this layer can execute strictly from pre-quantized Splash Tiled64 INT8
    /// activations `(xq, x_sa)` (no BF16 input buffer) at `(batch, rows)`, including
    /// when an active NAX-eligible BF16 LoRA is attached.
    pub(crate) fn can_run_q8_only_with_lora(&self, batch: i64, rows: i64) -> bool {
        batch == 1
            && rows > 64
            && rows <= 65_536
            && self.is_splash_tiled64_q8()
            && self.supports_int8_lora_down()
    }

    /// Borrow the underlying `LinearProj`.
    pub fn base(&self) -> &LinearProj {
        &self.base
    }

    /// Mutably borrow the underlying `LinearProj`.
    pub fn base_mut(&mut self) -> &mut LinearProj {
        &mut self.base
    }

    /// Borrow the attached LoRA weights, if any.
    pub fn lora(&self) -> Option<&LoraWeights> {
        self.lora.as_ref()
    }

    /// Borrow the pre-transposed contiguous `down_t` (`[in_features, rank]`) if a LoRA is attached.
    pub(crate) fn lora_down_t(&self) -> Option<&MxArray> {
        self.lora.as_ref().map(|l| &l.down_t)
    }

    /// Cached adapter rank if a LoRA is attached.
    pub(crate) fn lora_rank(&self) -> Option<i64> {
        self.lora.as_ref().map(|l| l.rank)
    }

    /// Attempt 1-pass Metal 4 NAX fused Base + LoRA (+ optional bias [+ tanh-GELU])
    /// on `SplashTiled64Q8` (`bm64_lora`) or `Q6_K`/`Q5_K` (`p128_lora`), returning
    /// `Ok(None)` when off-contract so callers fall back cleanly.
    fn try_fused_base_lora(
        &self,
        x: &MxArray,
        h: &MxArray,
        lora: &LoraWeights,
        q8_act: Option<&(MxArray, MxArray, i32, i32)>,
        gelu_approx: bool,
    ) -> Result<Option<MxArray>> {
        let Some(up_scaled) = lora.up_scaled() else {
            return Ok(None);
        };
        if lora.dtype != DType::BFloat16
            || x.dtype()? != DType::BFloat16
            || h.dtype()? != DType::BFloat16
        {
            return Ok(None);
        }
        match &self.base {
            LinearProj::SplashTiled64Q8(sq8) => {
                let x_shape = x.shape()?;
                if x_shape.len() < 2 {
                    return Ok(None);
                }
                let mut out_shape: Vec<i64> = x_shape.to_vec();
                let last = out_shape.len() - 1;
                out_shape[last] = sq8.out_features();
                if let Some((xq, x_sa, rows, _)) = q8_act {
                    sq8.forward_prequantized_with_lora(
                        xq,
                        x_sa,
                        i64::from(*rows),
                        &out_shape,
                        h,
                        up_scaled,
                        gelu_approx,
                    )
                } else if let Some((xq, x_sa, rows)) = try_prepare_splash_q8_int8_rows(x)? {
                    sq8.forward_prequantized_with_lora(
                        &xq,
                        &x_sa,
                        rows,
                        &out_shape,
                        h,
                        up_scaled,
                        gelu_approx,
                    )
                } else {
                    Ok(None)
                }
            }
            LinearProj::Quantized(ql) => {
                ql.try_metal_kquant_lora_epilogue(x, h, up_scaled, gelu_approx)
            }
            LinearProj::Standard(_) => Ok(None),
        }
    }

    /// Forward pass with optional fused tanh-GELU epilogue:
    /// `epilogue(base(x) + (x @ down_t) @ up_scaled^T)`.
    ///
    /// On Metal 4 NAX (Apple10+) with BF16 tensors:
    /// - With active LoRA on `SplashTiled64Q8` (`M > 64`) or `Q6_K`/`Q5_K` (`M >= 18`):
    ///   fuses the base quantized GEMM, LoRA up-projection, optional 1D bias, and optional
    ///   `gelu_approx` into a single pass (`bm64_lora` / `p128_lora`), falling back to
    ///   `base(x)` + `mlx_qwen_image_lora_addmm_nax` or portable `addmm` when off-contract.
    /// - Without LoRA and `gelu_approx == true`: routes through
    ///   [`LinearProj::forward_with_gelu_approx`] so `Q6_K`/`Q5_K`/`Q8_0` fuse `+ bias + gelu_approx`
    ///   directly in the GEMM epilogue.
    pub(crate) fn forward_with_epilogue(&self, x: &MxArray, gelu_approx: bool) -> Result<MxArray> {
        self.forward_with_q8_and_epilogue(x, None, gelu_approx)
    }

    /// Forward pass optionally consuming pre-quantized Splash Tiled64 Q8 INT8 activations
    /// `(xq, x_sa, rows, out_ndim)` shared across sibling projections (e.g. QKV or `fc1 -> fc2`).
    pub(crate) fn forward_with_q8(
        &self,
        x: &MxArray,
        q8_act: Option<&(MxArray, MxArray, i32, i32)>,
    ) -> Result<MxArray> {
        self.forward_with_q8_and_epilogue(x, q8_act, false)
    }

    pub(crate) fn forward_with_q8_and_epilogue(
        &self,
        x: &MxArray,
        q8_act: Option<&(MxArray, MxArray, i32, i32)>,
        gelu_approx: bool,
    ) -> Result<MxArray> {
        if let Some(ref lora) = self.lora
            && lora.scale != 0.0
        {
            let x_dtype = x.dtype()?;
            let h = if matches!(self.base, LinearProj::SplashTiled64Q8(_))
                && x_dtype == DType::BFloat16
                && lora.dtype == DType::BFloat16
                && let Some((xq, x_sa, rows, out_ndim)) = q8_act
                && let Some((h_shape_buf, h_ndim)) = q8_only_shape_i32(*rows, *out_ndim, lora.rank)
                && let Some(h_i8) =
                    try_int8_lora_down_nax(xq, x_sa, &lora.down_t, *rows, &h_shape_buf[..h_ndim])?
            {
                h_i8
            } else {
                let x_cast;
                let x_lora = if x_dtype == lora.dtype {
                    x
                } else {
                    x_cast = x.astype(lora.dtype)?;
                    &x_cast
                };
                x_lora.matmul(&lora.down_t)?
            };
            if let Some(fused) = self.try_fused_base_lora(x, &h, lora, q8_act, gelu_approx)? {
                return Ok(fused);
            }
            let base = if let (LinearProj::SplashTiled64Q8(sq8), Some((xq, x_sa, rows, out_ndim))) =
                (&self.base, q8_act)
                && let Some(out) = sq8.forward_prequantized(xq, x_sa, *rows, *out_ndim, false)?
            {
                out
            } else {
                self.base.forward(x)?
            };
            return apply_lora_up_with_epilogue(base, &h, lora, gelu_approx);
        }
        if let (LinearProj::SplashTiled64Q8(sq8), Some((xq, x_sa, rows, out_ndim))) =
            (&self.base, q8_act)
            && let Some(out) = sq8.forward_prequantized(xq, x_sa, *rows, *out_ndim, gelu_approx)?
        {
            return Ok(out);
        }
        if gelu_approx {
            self.base.forward_with_gelu_approx(x)
        } else {
            self.base.forward(x)
        }
    }

    /// Forward pass using a precomputed LoRA low-rank activation `h = x_lora @ down_t`
    /// (e.g. sliced from a fused QKV `x_lora @ down_qkv_t` GEMM), with optional fused
    /// tanh-GELU epilogue.
    #[cfg(test)]
    pub(crate) fn forward_with_precomputed_h(
        &self,
        x: &MxArray,
        h: &MxArray,
        gelu_approx: bool,
    ) -> Result<MxArray> {
        self.forward_with_precomputed_h_and_q8(x, h, None, gelu_approx)
    }

    /// Forward pass using both a precomputed LoRA low-rank activation `h` and optional
    /// pre-quantized Splash Tiled64 Q8 INT8 activation `(xq, x_sa, rows, out_ndim)`
    /// shared across sibling QKV projections.
    pub(crate) fn forward_with_precomputed_h_and_q8(
        &self,
        x: &MxArray,
        h: &MxArray,
        q8_act: Option<&(MxArray, MxArray, i32, i32)>,
        gelu_approx: bool,
    ) -> Result<MxArray> {
        if let Some(ref lora) = self.lora
            && lora.scale != 0.0
        {
            if let Some(fused) = self.try_fused_base_lora(x, h, lora, q8_act, gelu_approx)? {
                return Ok(fused);
            }
            let base = if let (LinearProj::SplashTiled64Q8(sq8), Some((xq, x_sa, rows, out_ndim))) =
                (&self.base, q8_act)
                && let Some(out) = sq8.forward_prequantized(xq, x_sa, *rows, *out_ndim, false)?
            {
                out
            } else {
                self.base.forward(x)?
            };
            return apply_lora_up_with_epilogue(base, h, lora, gelu_approx);
        }
        if let (LinearProj::SplashTiled64Q8(sq8), Some((xq, x_sa, rows, out_ndim))) =
            (&self.base, q8_act)
            && let Some(out) = sq8.forward_prequantized(xq, x_sa, *rows, *out_ndim, gelu_approx)?
        {
            return Ok(out);
        }
        if gelu_approx {
            self.base.forward_with_gelu_approx(x)
        } else {
            self.base.forward(x)
        }
    }

    /// Forward pass consuming ONLY pre-quantized Splash Tiled64 Q8 INT8 activations
    /// `(xq, x_sa, rows, out_ndim)` with no BF16 input buffer.
    ///
    /// Supports both non-LoRA `SplashTiled64Q8` projections and active BF16 NAX LoRAs
    /// via native `int8 x bf16 -> f32` down-projection (`mlx_qwen_image_int8_lora_down_nax`)
    /// fused with 1-pass `bm64_lora` (`forward_prequantized_with_lora`).
    pub(crate) fn forward_with_q8_only(
        &self,
        xq: &MxArray,
        x_sa: &MxArray,
        rows: i32,
        out_ndim: i32,
        gelu_approx: bool,
    ) -> Result<Option<MxArray>> {
        let LinearProj::SplashTiled64Q8(sq8) = &self.base else {
            return Ok(None);
        };
        if let Some(ref lora) = self.lora
            && lora.scale != 0.0
        {
            let Some(up_scaled) = lora.up_scaled() else {
                return Ok(None);
            };
            if lora.dtype != DType::BFloat16 {
                return Ok(None);
            }
            let Some((h_shape_buf, h_ndim)) = q8_only_shape_i32(rows, out_ndim, lora.rank) else {
                return Ok(None);
            };
            let Some((out_shape_buf, y_ndim)) =
                q8_only_shape_i64(rows, out_ndim, sq8.out_features())
            else {
                return Ok(None);
            };
            let Some(h) =
                try_int8_lora_down_nax(xq, x_sa, &lora.down_t, rows, &h_shape_buf[..h_ndim])?
            else {
                return Ok(None);
            };
            return sq8.forward_prequantized_with_lora(
                xq,
                x_sa,
                i64::from(rows),
                &out_shape_buf[..y_ndim],
                &h,
                up_scaled,
                gelu_approx,
            );
        }
        if let Some(out) = sq8.forward_prequantized(xq, x_sa, rows, out_ndim, gelu_approx)? {
            return Ok(Some(out));
        }
        if gelu_approx
            && sq8.bias().is_none()
            && let Some(out) = sq8.forward_prequantized(xq, x_sa, rows, out_ndim, false)?
        {
            return apply_gelu_approx(&out).map(Some);
        }
        Ok(None)
    }

    /// Forward pass consuming ONLY pre-quantized Splash Tiled64 Q8 INT8 activations
    /// `(xq, x_sa, rows, out_ndim)` together with a precomputed LoRA low-rank activation `h`
    /// (e.g. sliced from a fused QKV `try_int8_lora_down_nax(xq, x_sa, down_qkv_t)`).
    pub(crate) fn forward_with_precomputed_h_and_q8_only(
        &self,
        xq: &MxArray,
        x_sa: &MxArray,
        rows: i32,
        out_ndim: i32,
        h: &MxArray,
        gelu_approx: bool,
    ) -> Result<Option<MxArray>> {
        let LinearProj::SplashTiled64Q8(sq8) = &self.base else {
            return Ok(None);
        };
        if let Some(ref lora) = self.lora
            && lora.scale != 0.0
        {
            let Some(up_scaled) = lora.up_scaled() else {
                return Ok(None);
            };
            if lora.dtype != DType::BFloat16 {
                return Ok(None);
            }
            let Some((out_shape_buf, y_ndim)) =
                q8_only_shape_i64(rows, out_ndim, sq8.out_features())
            else {
                return Ok(None);
            };
            return sq8.forward_prequantized_with_lora(
                xq,
                x_sa,
                i64::from(rows),
                &out_shape_buf[..y_ndim],
                h,
                up_scaled,
                gelu_approx,
            );
        }
        self.forward_with_q8_only(xq, x_sa, rows, out_ndim, gelu_approx)
    }

    /// Forward pass fusing `gelu_approx(base(x) + lora(x))` with Splash Tiled64 INT8
    /// `(xq, x_sa)` activation emission for a downstream `SplashTiled64Q8` projection
    /// (e.g. `fc1 -> fc2`).
    ///
    /// - When `emit_bf16 == false`, skips allocating/writing the BF16 intermediate buffer.
    /// - When `self.base` is `SplashTiled64Q8`, works even when `x_opt` is `None` (both
    ///   without LoRA and with active BF16 NAX LoRA via `try_int8_lora_down_nax`).
    /// - Returns `Ok(None)` when off-contract or declined so callers fall back cleanly.
    pub(crate) fn forward_gelu_with_i8out(
        &self,
        x_opt: Option<&MxArray>,
        q8_act: Option<(&MxArray, &MxArray, i64, &[i64])>,
        emit_bf16: bool,
    ) -> Result<Option<(Option<MxArray>, MxArray, MxArray)>> {
        if let Some(ref lora) = self.lora
            && lora.scale != 0.0
        {
            let Some(up_scaled) = lora.up_scaled() else {
                return Ok(None);
            };
            if lora.dtype != DType::BFloat16 {
                return Ok(None);
            }
            return match &self.base {
                LinearProj::SplashTiled64Q8(sq8) => {
                    if let Some((xq, x_sa, rows, in_shape)) = q8_act {
                        if let Some(x) = x_opt
                            && x.dtype()? != DType::BFloat16
                        {
                            return Ok(None);
                        }
                        let Ok(rows_i32) = i32::try_from(rows) else {
                            return Ok(None);
                        };
                        let h = if let Some(h_shape) = replace_last_dim_i32(in_shape, lora.rank)
                            && let Some(h_i8) =
                                try_int8_lora_down_nax(xq, x_sa, &lora.down_t, rows_i32, &h_shape)?
                        {
                            h_i8
                        } else if let Some(x) = x_opt {
                            x.matmul(&lora.down_t)?
                        } else {
                            return Ok(None);
                        };
                        let mut out_shape = Vec::new();
                        if emit_bf16 {
                            if in_shape.len() < 2 {
                                return Ok(None);
                            }
                            out_shape.extend_from_slice(in_shape);
                            let last = out_shape.len() - 1;
                            out_shape[last] = sq8.out_features();
                        }
                        sq8.forward_prequantized_gelu_i8out(
                            xq,
                            x_sa,
                            rows,
                            &out_shape,
                            Some((&h, up_scaled)),
                            emit_bf16,
                        )
                    } else if let Some(x) = x_opt {
                        if x.dtype()? != DType::BFloat16 {
                            return Ok(None);
                        }
                        let Some((xq, x_sa, rows)) = try_prepare_splash_q8_int8_rows(x)? else {
                            return Ok(None);
                        };
                        let x_shape = x.shape()?;
                        if x_shape.len() < 2 {
                            return Ok(None);
                        }
                        let h = if let Ok(rows_i32) = i32::try_from(rows)
                            && let Some(h_shape) = replace_last_dim_i32(x_shape.as_ref(), lora.rank)
                            && let Some(h_i8) = try_int8_lora_down_nax(
                                &xq,
                                &x_sa,
                                &lora.down_t,
                                rows_i32,
                                &h_shape,
                            )? {
                            h_i8
                        } else {
                            x.matmul(&lora.down_t)?
                        };
                        let mut out_shape = Vec::new();
                        if emit_bf16 {
                            out_shape.extend_from_slice(x_shape.as_ref());
                            let last = out_shape.len() - 1;
                            out_shape[last] = sq8.out_features();
                        }
                        sq8.forward_prequantized_gelu_i8out(
                            &xq,
                            &x_sa,
                            rows,
                            &out_shape,
                            Some((&h, up_scaled)),
                            emit_bf16,
                        )
                    } else {
                        Ok(None)
                    }
                }
                LinearProj::Quantized(ql) => {
                    let Some(x) = x_opt else {
                        return Ok(None);
                    };
                    if x.dtype()? != DType::BFloat16 {
                        return Ok(None);
                    }
                    let h = x.matmul(&lora.down_t)?;
                    ql.try_metal_kquant_gelu_i8out(x, Some((&h, up_scaled)), emit_bf16)
                }
                LinearProj::Standard(_) => Ok(None),
            };
        }

        match &self.base {
            LinearProj::SplashTiled64Q8(sq8) => {
                if let Some((xq, x_sa, rows, in_shape)) = q8_act {
                    let mut out_shape = Vec::new();
                    if emit_bf16 {
                        if in_shape.len() < 2 {
                            return Ok(None);
                        }
                        out_shape.extend_from_slice(in_shape);
                        let last = out_shape.len() - 1;
                        out_shape[last] = sq8.out_features();
                    }
                    sq8.forward_prequantized_gelu_i8out(xq, x_sa, rows, &out_shape, None, emit_bf16)
                } else if let Some(x) = x_opt {
                    let Some((xq, x_sa, rows)) = try_prepare_splash_q8_int8_rows(x)? else {
                        return Ok(None);
                    };
                    let mut out_shape = Vec::new();
                    if emit_bf16 {
                        let x_shape = x.shape()?;
                        if x_shape.len() < 2 {
                            return Ok(None);
                        }
                        out_shape.extend_from_slice(x_shape.as_ref());
                        let last = out_shape.len() - 1;
                        out_shape[last] = sq8.out_features();
                    }
                    sq8.forward_prequantized_gelu_i8out(
                        &xq, &x_sa, rows, &out_shape, None, emit_bf16,
                    )
                } else {
                    Ok(None)
                }
            }
            LinearProj::Quantized(ql) => match x_opt {
                Some(x) => ql.try_metal_kquant_gelu_i8out(x, None, emit_bf16),
                None => Ok(None),
            },
            LinearProj::Standard(_) => Ok(None),
        }
    }

    /// Forward pass: `base(x) + (x @ down_t) @ up_scaled^T`.
    pub fn forward(&self, x: &MxArray) -> Result<MxArray> {
        self.forward_with_epilogue(x, false)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_lora_linear_matches_explicit_formula() {
        // Base linear: in=4, out=3, with bias.
        let w = MxArray::from_float32(
            &[
                1.0, 0.5, -0.25, 0.75, //
                -0.5, 1.0, 0.25, -0.5, //
                0.25, -0.75, 1.0, 0.5,
            ],
            &[3, 4],
        )
        .unwrap();
        let b = MxArray::from_float32(&[0.1, -0.2, 0.3], &[3]).unwrap();
        let linear = Linear::from_weights(&w, Some(&b)).unwrap();

        // LoRA: rank=2, in=4, out=3, scale = (alpha=1.0 / rank=2) * strength=0.5 = 0.25.
        let down = MxArray::from_float32(
            &[
                0.5, -0.5, 1.0, 0.25, //
                -0.25, 0.75, -0.5, 1.0,
            ],
            &[2, 4],
        )
        .unwrap();
        let up = MxArray::from_float32(
            &[
                1.0, -0.5, //
                0.25, 0.75, //
                -0.75, 0.5,
            ],
            &[3, 2],
        )
        .unwrap();
        let scale = 0.25_f32;

        let adapter = LoraWeights::new(down.clone(), up.clone(), scale).unwrap();
        assert_eq!(adapter.rank().unwrap(), 2);
        assert_eq!(adapter.in_features().unwrap(), 4);
        assert_eq!(adapter.out_features().unwrap(), 3);
        assert!((adapter.scale() - 0.25).abs() < 1e-6);

        let x =
            MxArray::from_float32(&[1.0, 2.0, -1.0, 0.5, -0.5, 1.5, 2.0, -1.0], &[2, 4]).unwrap();

        let mut layer = LoraLinear::from_linear(linear);
        let base_out = layer.forward(&x).unwrap();

        layer.attach_lora(adapter);
        let lora_out = layer.forward(&x).unwrap();

        // Reference: base(x) + scale * ((x @ down^T) @ up^T)
        let expected = base_out
            .add(
                &x.matmul(&down.transpose(None).unwrap())
                    .unwrap()
                    .matmul(&up.transpose(None).unwrap())
                    .unwrap()
                    .mul_scalar(scale as f64)
                    .unwrap(),
            )
            .unwrap();

        let got_vec = lora_out.to_float32_vec().unwrap();
        let exp_vec = expected.to_float32_vec().unwrap();
        assert_eq!(got_vec.len(), exp_vec.len());
        for (g, e) in got_vec.iter().zip(exp_vec.iter()) {
            assert!((g - e).abs() < 1e-5, "LoRA mismatch: got {g}, expected {e}");
        }

        // Also verify 3D [B=1, S=2, C=4] input matches reshaped 2D output.
        let x3 = x.reshape(&[1, 2, 4]).unwrap();
        let lora_out3 = layer.forward(&x3).unwrap();
        assert_eq!(lora_out3.shape().unwrap().as_ref(), &[1, 2, 3]);
        let got_vec3 = lora_out3.to_float32_vec().unwrap();
        for (g, e) in got_vec3.iter().zip(exp_vec.iter()) {
            assert!(
                (g - e).abs() < 1e-5,
                "3D LoRA mismatch: got {g}, expected {e}"
            );
        }
    }

    #[test]
    fn test_validate_safetensors_metadata_matches_loader() {
        let path = std::env::temp_dir().join(format!(
            "mlx_qwen_image_lora_meta_test_{}.safetensors",
            std::process::id()
        ));
        let header = r#"{"transformer_blocks.0.attn.to_q.lora_down.weight":{"dtype":"F32","shape":[2,4],"data_offsets":[0,32]},"transformer_blocks.0.attn.to_q.lora_up.weight":{"dtype":"F32","shape":[3,2],"data_offsets":[32,56]},"transformer_blocks.0.attn.to_q.alpha":{"dtype":"F32","shape":[],"data_offsets":[56,60]}}"#;
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&(header.len() as u64).to_le_bytes());
        bytes.extend_from_slice(header.as_bytes());
        bytes.extend_from_slice(&[0u8; 56]);
        bytes.extend_from_slice(&4.0_f32.to_le_bytes());
        std::fs::write(&path, &bytes).unwrap();

        let mut targets = HashMap::new();
        targets.insert("transformer_blocks.0.attn.to_q".to_string(), (3, 4));
        let count = LoraCollection::validate_safetensors_metadata(&path, 0.5, Some(&targets))
            .expect("metadata validation should succeed");
        assert_eq!(count, 1);

        let loaded =
            LoraCollection::from_safetensors_validated(&path, 0.5, DType::Float32, Some(&targets))
                .unwrap();
        assert_eq!(loaded.len(), 1);
        let w = loaded.get("transformer_blocks.0.attn.to_q").unwrap();
        assert!((w.scale() - 1.0).abs() < 1e-6); // (alpha=4 / rank=2) * strength=0.5 = 1.0

        // Wrong target dims must be rejected by metadata validator.
        let mut wrong_targets = HashMap::new();
        wrong_targets.insert("transformer_blocks.0.attn.to_q".to_string(), (8, 4));
        assert!(
            LoraCollection::validate_safetensors_metadata(&path, 0.5, Some(&wrong_targets))
                .is_err()
        );

        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn test_load_lightning_lora_safetensors_if_present() {
        let path = Path::new(
            r"D:\mlx-node\models\qwen-image-2512-gguf\Qwen-Image-2512-Lightning-4steps-V1.0-bf16.safetensors",
        );
        if !path.exists() {
            return;
        }

        let meta_count = LoraCollection::validate_safetensors_metadata(path, 1.0, None).unwrap();
        assert_eq!(meta_count, 720);

        let collection = LoraCollection::from_safetensors(path, 1.0, DType::BFloat16).unwrap();
        assert_eq!(collection.len(), 720);

        let sample = collection
            .get("transformer_blocks.0.attn.to_q")
            .expect("expected transformer_blocks.0.attn.to_q adapter");
        assert_eq!(sample.rank().unwrap(), 64);
        assert!(
            (sample.scale - 0.125).abs() < 1e-6,
            "expected scale 0.125 (alpha=8 / rank=64), got {}",
            sample.scale
        );
        assert_eq!(sample.down.dtype().unwrap(), DType::BFloat16);
        assert_eq!(sample.up.dtype().unwrap(), DType::BFloat16);
        assert_eq!(sample.up_scaled_t().dtype().unwrap(), DType::BFloat16);
        if supports_lora_addmm_nax(
            sample.out_features().unwrap(),
            sample.rank().unwrap(),
            DType::BFloat16,
        ) {
            assert_eq!(
                sample
                    .up_scaled()
                    .expect("NAX-eligible BF16 LoRA should store row-major up_scaled")
                    .dtype()
                    .unwrap(),
                DType::BFloat16
            );
        } else {
            assert!(sample.up_scaled().is_none());
        }
    }

    #[test]
    fn test_lora_epilogue_and_precomputed_h_bf16_nax_shapes() {
        // Exercise both NAX-aligned BF16 shapes (M=37 non-multiple of 64, N=128, R=32)
        // and fallback paths, with and without fused tanh GELU epilogue.
        let (m, k, n, r) = (37usize, 64usize, 128usize, 32usize);
        let w_f32: Vec<f32> = (0..n * k)
            .map(|i| ((i as f32 * 0.017).sin()) * 0.05)
            .collect();
        let b_f32: Vec<f32> = (0..n).map(|i| ((i as f32 * 0.13).cos()) * 0.02).collect();
        let down_f32: Vec<f32> = (0..r * k)
            .map(|i| ((i as f32 * 0.029).cos()) * 0.08)
            .collect();
        let up_f32: Vec<f32> = (0..n * r)
            .map(|i| ((i as f32 * 0.041).sin()) * 0.08)
            .collect();
        let x_f32: Vec<f32> = (0..m * k)
            .map(|i| ((i as f32 * 0.073).sin()) * 0.5)
            .collect();

        let w = MxArray::from_float32(&w_f32, &[n as i64, k as i64])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
        let b = MxArray::from_float32(&b_f32, &[n as i64])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
        let down = MxArray::from_float32(&down_f32, &[r as i64, k as i64])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
        let up = MxArray::from_float32(&up_f32, &[n as i64, r as i64])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
        let x = MxArray::from_float32(&x_f32, &[1, m as i64, k as i64])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();

        let scale = 0.25_f32;
        let linear = Linear::from_weights(&w, Some(&b)).unwrap();
        let mut layer = LoraLinear::from_linear(linear);

        // No-LoRA GELU epilogue matches Activations::gelu(base).
        let base_out = layer.forward(&x).unwrap();
        let no_lora_gelu = layer.forward_with_epilogue(&x, true).unwrap();
        let ref_no_lora_gelu = Activations::gelu(&base_out).unwrap();
        for (&g, &e) in no_lora_gelu
            .to_float32_vec()
            .unwrap()
            .iter()
            .zip(ref_no_lora_gelu.to_float32_vec().unwrap().iter())
        {
            assert!((g - e).abs() < 2e-2, "no-LoRA gelu mismatch: {g} vs {e}");
        }

        // Attach LoRA and check accessors.
        let adapter = LoraWeights::new(down, up, scale).unwrap();
        assert_eq!(adapter.up.shape().unwrap().as_ref(), &[n as i64, r as i64]);
        if supports_lora_addmm_nax(n as i64, r as i64, DType::BFloat16) {
            assert_eq!(
                adapter
                    .up_scaled()
                    .expect("NAX-eligible BF16 LoRA should store row-major up_scaled")
                    .shape()
                    .unwrap()
                    .as_ref(),
                &[n as i64, r as i64]
            );
        } else {
            assert!(adapter.up_scaled().is_none());
        }
        layer.attach_lora(adapter);
        assert_eq!(layer.lora_rank(), Some(r as i64));
        assert!(layer.lora_down_t().is_some());

        let h = x.matmul(layer.lora_down_t().unwrap()).unwrap();

        // Explicit FP32 reference: base + h @ up_scaled_t
        let lora_ref = base_out
            .astype(DType::Float32)
            .unwrap()
            .add(
                &h.astype(DType::Float32)
                    .unwrap()
                    .matmul(
                        &layer
                            .lora()
                            .unwrap()
                            .up_scaled_t()
                            .astype(DType::Float32)
                            .unwrap(),
                    )
                    .unwrap(),
            )
            .unwrap();
        let lora_ref_gelu = Activations::gelu(&lora_ref).unwrap();

        let got_add = layer.forward(&x).unwrap().to_float32_vec().unwrap();
        let got_add_pre = layer
            .forward_with_precomputed_h(&x, &h, false)
            .unwrap()
            .to_float32_vec()
            .unwrap();
        let got_gelu = layer
            .forward_with_epilogue(&x, true)
            .unwrap()
            .to_float32_vec()
            .unwrap();
        let got_gelu_pre = layer
            .forward_with_precomputed_h(&x, &h, true)
            .unwrap()
            .to_float32_vec()
            .unwrap();

        let exp_add = lora_ref.to_float32_vec().unwrap();
        let exp_gelu = lora_ref_gelu.to_float32_vec().unwrap();

        for i in 0..exp_add.len() {
            assert!(
                (got_add[i] - exp_add[i]).abs() < 2e-2,
                "BF16 LoRA add mismatch at {i}: {} vs {}",
                got_add[i],
                exp_add[i]
            );
            assert_eq!(
                got_add[i], got_add_pre[i],
                "precomputed_h add diverged at {i}"
            );
            assert!(
                (got_gelu[i] - exp_gelu[i]).abs() < 2e-2,
                "BF16 LoRA gelu mismatch at {i}: {} vs {}",
                got_gelu[i],
                exp_gelu[i]
            );
            assert_eq!(
                got_gelu[i], got_gelu_pre[i],
                "precomputed_h gelu diverged at {i}"
            );
        }
    }

    #[test]
    fn test_lora_weights_single_up_buffer_layout() {
        // Non-eligible rank (rank=8 < 16): must retain ONLY Transposed layout (no NAX row-major buffer).
        let down_r8 = MxArray::zeros(&[8, 64], Some(DType::BFloat16)).unwrap();
        let up_r8 = MxArray::zeros(&[128, 8], Some(DType::BFloat16)).unwrap();
        let w_r8 = LoraWeights::new(down_r8, up_r8, 0.5).unwrap();
        assert!(matches!(w_r8.up_layout, UpScaledLayout::Transposed(_)));
        assert!(w_r8.up_scaled().is_none());
        assert_eq!(w_r8.up.shape().unwrap().as_ref(), &[128, 8]);
        assert_eq!(w_r8.up_scaled_t().shape().unwrap().as_ref(), &[8, 128]);
        assert_eq!(w_r8.out_features().unwrap(), 128);

        // Non-eligible out_features (N=96 not multiple of 64): must retain ONLY Transposed layout.
        let down_n96 = MxArray::zeros(&[16, 64], Some(DType::BFloat16)).unwrap();
        let up_n96 = MxArray::zeros(&[96, 16], Some(DType::BFloat16)).unwrap();
        let w_n96 = LoraWeights::new(down_n96, up_n96, 1.0).unwrap();
        assert!(matches!(w_n96.up_layout, UpScaledLayout::Transposed(_)));
        assert!(w_n96.up_scaled().is_none());
        assert_eq!(w_n96.out_features().unwrap(), 96);

        // Non-eligible dtype (Float32): must retain ONLY Transposed layout even with NAX-aligned shape.
        let down_f32 = MxArray::zeros(&[32, 64], Some(DType::Float32)).unwrap();
        let up_f32 = MxArray::zeros(&[128, 32], Some(DType::Float32)).unwrap();
        let w_f32 = LoraWeights::new(down_f32, up_f32, 0.25).unwrap();
        assert!(matches!(w_f32.up_layout, UpScaledLayout::Transposed(_)));
        assert!(w_f32.up_scaled().is_none());
        assert_eq!(w_f32.out_features().unwrap(), 128);

        // NAX-eligible shape & dtype (BF16, N=128, R=32): retains ONLY RowMajor on Metal NAX
        // (with zero-copy transposed view for fallback/inspection), or ONLY Transposed elsewhere.
        let down_nax = MxArray::from_float32(
            &(0..32 * 64)
                .map(|i| ((i as f32 * 0.03).cos()) * 0.1)
                .collect::<Vec<_>>(),
            &[32, 64],
        )
        .unwrap()
        .astype(DType::BFloat16)
        .unwrap();
        let up_nax = MxArray::from_float32(
            &(0..128 * 32)
                .map(|i| ((i as f32 * 0.05).sin()) * 0.1)
                .collect::<Vec<_>>(),
            &[128, 32],
        )
        .unwrap()
        .astype(DType::BFloat16)
        .unwrap();
        let w_nax = LoraWeights::new(down_nax, up_nax, 0.25).unwrap();
        assert_eq!(w_nax.out_features().unwrap(), 128);
        assert_eq!(w_nax.up.shape().unwrap().as_ref(), &[128, 32]);
        assert_eq!(w_nax.up_scaled_t().shape().unwrap().as_ref(), &[32, 128]);
        if supports_lora_addmm_nax(128, 32, DType::BFloat16) {
            assert!(matches!(w_nax.up_layout, UpScaledLayout::RowMajor { .. }));
            let row_major = w_nax
                .up_scaled()
                .expect("NAX layout should expose row-major up_scaled");
            assert_eq!(row_major.shape().unwrap().as_ref(), &[128, 32]);
            // Verify the zero-copy transposed view matches `row_major^T` bit-for-bit
            // and works cleanly on the non-NAX fallback path (e.g. Float32 base).
            let exp_t = row_major
                .transpose(Some(&[1, 0]))
                .unwrap()
                .to_float32_vec()
                .unwrap();
            let got_t = w_nax.up_scaled_t().to_float32_vec().unwrap();
            assert_eq!(got_t, exp_t);

            let base_f32 = MxArray::zeros(&[1, 4, 128], Some(DType::Float32)).unwrap();
            let h_bf16 = MxArray::ones(&[1, 4, 32], Some(DType::BFloat16)).unwrap();
            let fallback_out = apply_lora_up_with_epilogue(base_f32, &h_bf16, &w_nax, false)
                .unwrap()
                .to_float32_vec()
                .unwrap();
            let ref_out = h_bf16
                .matmul(&row_major.transpose(Some(&[1, 0])).unwrap())
                .unwrap()
                .to_float32_vec()
                .unwrap();
            assert_eq!(fallback_out, ref_out);

            // scale == 1.0 on Metal NAX reuses an already-contiguous BF16 buffer without deep_copy.
            let down_unit = MxArray::zeros(&[32, 64], Some(DType::BFloat16)).unwrap();
            let up_unit = MxArray::from_float32(
                &(0..128 * 32)
                    .map(|i| ((i as f32 * 0.07).cos()) * 0.1)
                    .collect::<Vec<_>>(),
                &[128, 32],
            )
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
            up_unit.eval();
            let orig_ptr = up_unit.buffer_ptr();
            let expected_up = up_unit.to_float32_vec().unwrap();
            let w_unit = LoraWeights::new(down_unit, up_unit, 1.0).unwrap();
            let unit_rm = w_unit
                .up_scaled()
                .expect("NAX scale=1.0 should keep RowMajor layout");
            if !crate::accelerator::cuda_ops_available() {
                assert_eq!(
                    unit_rm.buffer_ptr(),
                    orig_ptr,
                    "scale == 1.0 on Metal NAX should reuse up_aligned without deep_copy"
                );
            }
            assert_eq!(unit_rm.to_float32_vec().unwrap(), expected_up);
        } else {
            assert!(matches!(w_nax.up_layout, UpScaledLayout::Transposed(_)));
            assert!(w_nax.up_scaled().is_none());
        }
    }

    #[test]
    fn test_splash_tiled64_q8_bias_gelu_and_shared_int8_qkv() {
        use crate::models::quantized_linear::{SplashTiled64Q8Linear, try_prepare_splash_q8_int8};
        if !crate::accelerator::metal_ops_available() || !crate::accelerator::caps().metal_nax {
            return;
        }
        let (n, k) = (128usize, 128usize);
        let groups = k / 32;
        // Build deterministic symmetric Q8_0 weights (`q_u8 = (q_i8 as u8) ^ 0x80`) + f16 scales.
        let mut w_u32 = vec![0u32; n * (k / 4)];
        let mut scales_f32 = vec![0.0_f32; n * groups];
        let mut dense_f32 = vec![0.0_f32; n * k];
        for row in 0..n {
            for g in 0..groups {
                let s = 0.005 + 0.001 * (((row * 7 + g * 13) % 11) as f32);
                let s_f16 = f16::from_f32(s).to_f32();
                scales_f32[row * groups + g] = s_f16;
                for j in 0..32 {
                    let col = g * 32 + j;
                    let q_i8 = (((row * 31 + col * 17) % 121) as i32 - 60) as i8;
                    dense_f32[row * k + col] = (q_i8 as f32) * s_f16;
                    let q_u8 = (q_i8 as u8) ^ 0x80;
                    let word_idx = row * (k / 4) + (col / 4);
                    w_u32[word_idx] |= (q_u8 as u32) << ((col % 4) * 8);
                }
            }
        }
        let bias_f32: Vec<f32> = (0..n).map(|i| ((i as f32 * 0.19).sin()) * 0.1).collect();

        let weight = MxArray::from_uint32(&w_u32, &[n as i64, (k / 4) as i64]).unwrap();
        let scales = MxArray::from_float32(&scales_f32, &[n as i64, groups as i64])
            .unwrap()
            .astype(DType::Float16)
            .unwrap();
        let bias = MxArray::from_float32(&bias_f32, &[n as i64])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
        let w_dense = MxArray::from_float32(&dense_f32, &[n as i64, k as i64]).unwrap();
        let b_f32 = bias.astype(DType::Float32).unwrap();

        let mut pending = Vec::new();
        let sq8 = SplashTiled64Q8Linear::try_repack_from_q8_deferred(
            &weight,
            &scales,
            Some(bias),
            &mut pending,
        )
        .unwrap()
        .expect("Metal NAX should repack 128x128 Q8_0 to SplashTiled64Q8");
        let refs: Vec<&MxArray> = pending.iter().collect();
        MxArray::eval_arrays_with_context(&refs, "test_splash_tiled64_q8_repack").unwrap();

        let layer = LoraLinear::from_proj(LinearProj::SplashTiled64Q8(sq8));
        assert!(layer.is_splash_tiled64_q8());

        // Test M=1 (ColM1Bias), M=17 (MatNaxM32Bias), M=128 (PrefillInt8Bm64Bias + shared q8_act).
        for &m in &[1usize, 17usize, 128usize] {
            let x_f32: Vec<f32> = (0..m * k)
                .map(|i| ((i as f32 * 0.053).cos()) * 0.5)
                .collect();
            let x = MxArray::from_float32(&x_f32, &[1, m as i64, k as i64])
                .unwrap()
                .astype(DType::BFloat16)
                .unwrap();

            let expected = x
                .astype(DType::Float32)
                .unwrap()
                .matmul(&w_dense.transpose(None).unwrap())
                .unwrap()
                .add(&b_f32)
                .unwrap();
            let expected_gelu = Activations::gelu(&expected).unwrap();

            let got = layer.forward(&x).unwrap();
            let got_gelu = layer.forward_with_epilogue(&x, true).unwrap();
            assert_eq!(got.shape().unwrap().as_ref(), &[1, m as i64, n as i64]);
            assert_eq!(got_gelu.shape().unwrap().as_ref(), &[1, m as i64, n as i64]);

            // INT8 activation quant at M=128 allows slightly wider tolerance than BF16.
            let tol = if m > 64 { 8e-2 } else { 3e-2 };
            for (i, (&g, &e)) in got
                .to_float32_vec()
                .unwrap()
                .iter()
                .zip(expected.to_float32_vec().unwrap().iter())
                .enumerate()
            {
                assert!(
                    (g - e).abs() < tol,
                    "SplashTiled64Q8 M={m} bias mismatch at {i}: {g} vs {e}"
                );
            }
            for (i, (&g, &e)) in got_gelu
                .to_float32_vec()
                .unwrap()
                .iter()
                .zip(expected_gelu.to_float32_vec().unwrap().iter())
                .enumerate()
            {
                assert!(
                    (g - e).abs() < tol,
                    "SplashTiled64Q8 M={m} bias+gelu mismatch at {i}: {g} vs {e}"
                );
            }

            if m == 128 {
                let q8_act = try_prepare_splash_q8_int8(&x)
                    .unwrap()
                    .expect("M=128 BF16 should produce shared INT8 activation");
                let shared_out = layer.forward_with_q8(&x, Some(&q8_act)).unwrap();
                assert_eq!(
                    got.to_float32_vec().unwrap(),
                    shared_out.to_float32_vec().unwrap(),
                    "Shared prequantized INT8 path must match standalone SplashTiled64Q8 bit-for-bit"
                );
            }
        }
    }

    #[test]
    fn test_kquant_q6k_t64_fused_1d_bias_and_bias_gelu_epilogue() {
        if !crate::accelerator::metal_ops_available() || !crate::accelerator::caps().metal_nax {
            return;
        }
        let (n, k) = (128usize, 256usize);
        let w_u32: Vec<u32> = (0..n * (k * 6 / 32))
            .map(|i| (i as u32).wrapping_mul(2654435761) ^ 0x5A3C_91E7)
            .collect();
        let sc_i8: Vec<i8> = (0..n * (k / 16))
            .map(|i| (((i * 13) % 31) as i32 - 15) as i8)
            .collect();
        let d_f32: Vec<f32> = (0..n * (k / 256))
            .map(|i| 0.002 + 0.0005 * ((i % 7) as f32))
            .collect();
        let bias_f32: Vec<f32> = (0..n).map(|i| ((i as f32 * 0.21).cos()) * 0.15).collect();

        let weight = MxArray::from_uint32(&w_u32, &[n as i64, (k * 6 / 32) as i64]).unwrap();
        let scales = MxArray::from_int8(&sc_i8, &[n as i64, (k / 16) as i64]).unwrap();
        let q_biases = MxArray::from_float32(&d_f32, &[n as i64, (k / 256) as i64])
            .unwrap()
            .astype(DType::Float16)
            .unwrap();
        let bias = MxArray::from_float32(&bias_f32, &[n as i64])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();

        let mut ql = QuantizedLinear::new(
            weight,
            scales,
            Some(q_biases),
            Some(bias.clone()),
            16,
            6,
            "q6k".to_string(),
        );
        assert!(ql.tile_kquant_layout().unwrap());
        assert_eq!(ql.mode(), "q6k@t64");

        let w_deq = ql
            .dequantized_weight()
            .unwrap()
            .astype(DType::Float32)
            .unwrap();
        let b_f32 = bias.astype(DType::Float32).unwrap();
        let layer = LoraLinear::from_quantized(ql);

        // Verify both M=17 (below p128 threshold -> fallback) and M=128 (p128 fused 1D bias & bias+gelu).
        for &m in &[17usize, 128usize] {
            let x_f32: Vec<f32> = (0..m * k)
                .map(|i| ((i as f32 * 0.037).sin()) * 0.5)
                .collect();
            let x = MxArray::from_float32(&x_f32, &[1, m as i64, k as i64])
                .unwrap()
                .astype(DType::BFloat16)
                .unwrap();

            let expected = x
                .astype(DType::Float32)
                .unwrap()
                .matmul(&w_deq.transpose(None).unwrap())
                .unwrap()
                .add(&b_f32)
                .unwrap();
            let expected_gelu = Activations::gelu(&expected).unwrap();

            // SAFETY: test-only thread-local K-quant kernel family counter hooks.
            unsafe { sys::mlx_test_kquant_counting(true) };
            let got = layer.forward(&x).unwrap();
            got.eval();
            let bias_hits =
                unsafe { sys::mlx_test_kquant_family_count(c"qmm_t_nax_t64_bias".as_ptr()) };
            unsafe { sys::mlx_test_kquant_counting(false) };

            unsafe { sys::mlx_test_kquant_counting(true) };
            let got_gelu = layer.forward_with_epilogue(&x, true).unwrap();
            got_gelu.eval();
            let gelu_hits =
                unsafe { sys::mlx_test_kquant_family_count(c"qmm_t_nax_t64_bias_gelu".as_ptr()) };
            unsafe { sys::mlx_test_kquant_counting(false) };

            if m >= 65 {
                assert_eq!(
                    bias_hits, 1,
                    "M={m} q6k@t64 forward must hit p128 bias epilogue"
                );
                assert_eq!(
                    gelu_hits, 1,
                    "M={m} q6k@t64 forward_with_epilogue(true) must hit p128 bias_gelu epilogue"
                );
            } else {
                assert_eq!(
                    bias_hits, 0,
                    "M={m} below 65 must not hit p128 bias epilogue"
                );
                assert_eq!(
                    gelu_hits, 0,
                    "M={m} below 65 must not hit p128 bias_gelu epilogue"
                );
            }

            for (i, (&g, &e)) in got
                .to_float32_vec()
                .unwrap()
                .iter()
                .zip(expected.to_float32_vec().unwrap().iter())
                .enumerate()
            {
                let tol = 1.5e-2 * e.abs() + 2e-2;
                assert!(
                    (g - e).abs() < tol,
                    "q6k@t64 M={m} bias mismatch at {i}: {g} vs {e} (tol={tol})"
                );
            }
            for (i, (&g, &e)) in got_gelu
                .to_float32_vec()
                .unwrap()
                .iter()
                .zip(expected_gelu.to_float32_vec().unwrap().iter())
                .enumerate()
            {
                let tol = 1.5e-2 * e.abs() + 2e-2;
                assert!(
                    (g - e).abs() < tol,
                    "q6k@t64 M={m} bias+gelu mismatch at {i}: {g} vs {e} (tol={tol})"
                );
            }
        }
    }

    #[test]
    fn test_splash_tiled64_q8_oversized_batch_chunking() {
        use crate::models::quantized_linear::SplashTiled64Q8Linear;
        if !unsafe { sys::mlx_qwen4_tiled64_q8_bias_epilogue_supported() } {
            return;
        }
        let (n, k) = (64usize, 64usize);
        let w_u32: Vec<u32> = (0..n * (k / 4))
            .map(|i| {
                let b0 = (((i * 7) % 13) as i32 - 6 + 128) as u32;
                let b1 = (((i * 11) % 13) as i32 - 6 + 128) as u32;
                let b2 = (((i * 13) % 13) as i32 - 6 + 128) as u32;
                let b3 = (((i * 17) % 13) as i32 - 6 + 128) as u32;
                b0 | (b1 << 8) | (b2 << 16) | (b3 << 24)
            })
            .collect();
        let sc_f32: Vec<f32> = vec![0.02; n * (k / 32)];
        let bias_f32: Vec<f32> = (0..n).map(|i| (i as f32) * 0.01 - 0.3).collect();
        let w = MxArray::from_uint32(&w_u32, &[n as i64, (k / 4) as i64]).unwrap();
        let sc = MxArray::from_float32(&sc_f32, &[n as i64, (k / 32) as i64])
            .unwrap()
            .astype(DType::Float16)
            .unwrap();
        let bias = MxArray::from_float32(&bias_f32, &[n as i64])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();

        let mut pending = Vec::new();
        let sq8 = SplashTiled64Q8Linear::try_repack_from_q8_deferred(
            &w,
            &sc,
            Some(bias.clone()),
            &mut pending,
        )
        .unwrap()
        .expect("Metal NAX should repack tileable Q8_0");
        let refs: Vec<&MxArray> = pending.iter().collect();
        MxArray::eval_arrays_with_context(&refs, "test_splash_q8_oversized").unwrap();

        // Empty batch (`rows == 0`) preserves shape and dtype.
        let x_empty = MxArray::zeros(&[0, k as i64], Some(DType::BFloat16)).unwrap();
        let out_empty = sq8.forward(&x_empty).unwrap();
        assert_eq!(out_empty.shape().unwrap().as_ref(), &[0, n as i64]);
        assert_eq!(out_empty.dtype().unwrap(), DType::BFloat16);

        // Oversized 3D batch (`2 * 32_770 = 65_540 > 65_536`) splits cleanly and restores shape.
        // Construct by tiling a small 20-row pattern so chunk 0 tail and chunk 1 rows are exact.
        let row_pat: Vec<f32> = (0..20 * k)
            .map(|i| ((i as f32 * 0.13).sin()) * 0.5)
            .collect();
        let x_small = MxArray::from_float32(&row_pat, &[20, k as i64])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
        let ref_small = sq8.forward(&x_small).unwrap().to_float32_vec().unwrap();

        let x_big = MxArray::broadcast_to(
            &x_small.reshape(&[1, 20, k as i64]).unwrap(),
            &[3277, 20, k as i64],
        )
        .unwrap()
        .reshape(&[2, 32_770, k as i64])
        .unwrap();
        let out_big = sq8.forward(&x_big).unwrap();
        assert_eq!(out_big.shape().unwrap().as_ref(), &[2, 32_770, n as i64]);
        assert_eq!(out_big.dtype().unwrap(), DType::BFloat16);

        // Check tail rows crossing the 65,536 boundary (`rows 65_535..65_540`).
        let flat_big = out_big.reshape(&[65_540, n as i64]).unwrap();
        let tail = flat_big
            .slice_axis(0, 65_520, 65_540)
            .unwrap()
            .to_float32_vec()
            .unwrap();
        for (i, (&got, &exp)) in tail.iter().zip(ref_small.iter()).enumerate() {
            assert!(
                (got - exp).abs() < 2e-2,
                "oversized Splash Q8 chunk boundary mismatch at {i}: {got} vs {exp}"
            );
        }
    }

    #[test]
    fn test_splash_tiled64_q8_non_bf16_preserves_fp16_range_and_fp32_precision() {
        use crate::models::quantized_linear::SplashTiled64Q8Linear;
        if !unsafe { sys::mlx_qwen4_tiled64_q8_bias_epilogue_supported() } {
            return;
        }
        let (n, k) = (64usize, 64usize);
        // Diagonal Q8_0 matrix covering positive, negative, and extreme signed int8 codes:
        // W[i, i] = 1.0 (u8 = 129), except row 4 = -1 (u8 = 127), row 5 = -128 (u8 = 0),
        // row 6 = +127 (u8 = 255); all off-diagonals = 0 (u8 = 128).
        let mut w_u8 = vec![128u8; n * k];
        for i in 0..n {
            w_u8[i * k + i] = 129u8;
        }
        w_u8[4 * k + 4] = 127u8;
        w_u8[5 * k + 5] = 0u8;
        w_u8[6 * k + 6] = 255u8;
        let w_u32: Vec<u32> = w_u8
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| u32::from_le_bytes(c))
            .collect();
        let sc_f32 = vec![1.0f32; n * (k / 32)];
        let bias_f32 = vec![0.0f32; n];
        let w = MxArray::from_uint32(&w_u32, &[n as i64, (k / 4) as i64]).unwrap();
        let sc = MxArray::from_float32(&sc_f32, &[n as i64, (k / 32) as i64])
            .unwrap()
            .astype(DType::Float16)
            .unwrap();
        let bias = MxArray::from_float32(&bias_f32, &[n as i64])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();

        let mut pending = Vec::new();
        let sq8 =
            SplashTiled64Q8Linear::try_repack_from_q8_deferred(&w, &sc, Some(bias), &mut pending)
                .unwrap()
                .expect("Metal NAX should repack tileable Q8_0");
        let refs: Vec<&MxArray> = pending.iter().collect();
        MxArray::eval_arrays_with_context(&refs, "test_splash_q8_non_bf16").unwrap();

        // FP16 max finite value (65504.0): BF16 rounding would turn this into 65536.0 -> +inf in FP16.
        let mut f16_in = vec![0.0f32; k];
        f16_in[0] = 65504.0;
        f16_in[1] = -65504.0;
        f16_in[2] = 1.000_976_6; // 1 + 2^-10, exact in FP16, lost in BF16
        let x_f16 = MxArray::from_float32(&f16_in, &[1, k as i64])
            .unwrap()
            .astype(DType::Float16)
            .unwrap();
        let y_f16 = sq8.forward(&x_f16).unwrap();
        assert_eq!(y_f16.dtype().unwrap(), DType::Float16);
        let y_f16_vals = y_f16.to_float32_vec().unwrap();
        assert_eq!(
            y_f16_vals[0], 65504.0,
            "FP16 max finite must not overflow via BF16"
        );
        assert_eq!(
            y_f16_vals[1], -65504.0,
            "FP16 min finite must not overflow via BF16"
        );
        assert!(
            (y_f16_vals[2] - 1.000_976_6).abs() < 1e-6,
            "FP16 10-bit mantissa must not truncate to BF16: got {}",
            y_f16_vals[2]
        );

        // FP32 multi-row (M=16) input against identity Q8_0 (N=K=64): on Apple M5 NAX,
        // dense FP32 matmul uses TF32 and rounds `1 + 2^-12` to `1.0`, whereas the packed
        // affine Q8_0 fallback preserves full FP32 mantissa bits.
        let mut f32_16 = vec![0.0f32; 16 * k];
        for r in 0..16 {
            f32_16[r * k] = 1.0 + 2.0f32.powi(-12) * ((r as f32) + 1.0);
            f32_16[r * k + 3] = 2.0 + 2.0f32.powi(-14) * ((r as f32) + 1.0);
            f32_16[r * k + 4] = 1.25;
            f32_16[r * k + 5] = 0.5;
            f32_16[r * k + 6] = 0.5;
        }
        let x_f32_16 = MxArray::from_float32(&f32_16, &[16, k as i64]).unwrap();
        let y_f32_16 = sq8.forward(&x_f32_16).unwrap();
        assert_eq!(y_f32_16.dtype().unwrap(), DType::Float32);
        assert_eq!(y_f32_16.shape().unwrap().as_ref(), &[16, n as i64]);
        let y_f32_16_vals = y_f32_16.to_float32_vec().unwrap();
        for r in 0..16 {
            let exp0 = f32_16[r * k];
            let got0 = y_f32_16_vals[r * n];
            assert!(
                (got0 - exp0).abs() < 1e-6,
                "FP32 M=16 row {r} col 0 truncated (TF32?): got {got0} vs {exp0}"
            );
            let exp3 = f32_16[r * k + 3];
            let got3 = y_f32_16_vals[r * n + 3];
            assert!(
                (got3 - exp3).abs() < 1e-6,
                "FP32 M=16 row {r} col 3 truncated (TF32?): got {got3} vs {exp3}"
            );
            assert_eq!(y_f32_16_vals[r * n + 4], -1.25, "sign-bit unpack for -1");
            assert_eq!(y_f32_16_vals[r * n + 5], -64.0, "sign-bit unpack for -128");
            assert_eq!(y_f32_16_vals[r * n + 6], 63.5, "sign-bit unpack for +127");
        }

        // FP32 1D input + gelu_approx: must keep FP32 dtype and exact mantissa.
        let mut f32_in = vec![0.0f32; k];
        f32_in[0] = 1.0 + 2.0f32.powi(-12);
        f32_in[3] = 2.0 + 2.0f32.powi(-14);
        let x_f32 = MxArray::from_float32(&f32_in, &[k as i64]).unwrap();
        let y_f32 = sq8.forward(&x_f32).unwrap();
        assert_eq!(y_f32.dtype().unwrap(), DType::Float32);
        assert_eq!(y_f32.shape().unwrap().as_ref(), &[n as i64]);
        let y_f32_vals = y_f32.to_float32_vec().unwrap();
        assert!(
            (y_f32_vals[0] - f32_in[0]).abs() < 1e-6,
            "FP32 1D mantissa mismatch: got {} vs {}",
            y_f32_vals[0],
            f32_in[0]
        );
        assert!(
            (y_f32_vals[3] - f32_in[3]).abs() < 1e-6,
            "FP32 1D mantissa mismatch: got {} vs {}",
            y_f32_vals[3],
            f32_in[3]
        );

        let y_f32_gelu = sq8.forward_with_gelu_approx(&x_f32).unwrap();
        assert_eq!(y_f32_gelu.dtype().unwrap(), DType::Float32);
        let expected_gelu = Activations::gelu(&x_f32).unwrap().to_float32_vec().unwrap();
        let got_gelu = y_f32_gelu.to_float32_vec().unwrap();
        for (i, (&g, &e)) in got_gelu.iter().zip(expected_gelu.iter()).enumerate() {
            assert!(
                (g - e).abs() < 1e-5,
                "FP32 gelu mismatch at {i}: got {g} vs {e}"
            );
        }
    }

    #[test]
    fn test_kquant_q6k_t64_m64_bf16_uses_nax_while_fp32_keeps_splitk_precision() {
        if !crate::accelerator::metal_ops_available() || !crate::accelerator::caps().metal_nax {
            return;
        }
        let (m, n, k) = (64usize, 2048usize, 512usize);
        let w_u32: Vec<u32> = (0..n * (k * 6 / 32))
            .map(|i| (i as u32).wrapping_mul(2654435761) ^ 0x5A3C_91E7)
            .collect();
        let sc_i8: Vec<i8> = (0..n * (k / 16))
            .map(|i| (((i * 13) % 31) as i32 - 15) as i8)
            .collect();
        let d_f32: Vec<f32> = (0..n * (k / 256))
            .map(|i| 0.004 + 0.001 * ((i % 5) as f32))
            .collect();

        let weight = MxArray::from_uint32(&w_u32, &[n as i64, (k * 6 / 32) as i64]).unwrap();
        let scales = MxArray::from_int8(&sc_i8, &[n as i64, (k / 16) as i64]).unwrap();
        let q_biases = MxArray::from_float32(&d_f32, &[n as i64, (k / 256) as i64])
            .unwrap()
            .astype(DType::Float16)
            .unwrap();

        let mut ql = QuantizedLinear::new(
            weight,
            scales,
            Some(q_biases),
            None,
            16,
            6,
            "q6k".to_string(),
        );
        assert!(ql.tile_kquant_layout().unwrap());
        assert_eq!(ql.mode(), "q6k@t64");

        let w_deq = ql
            .dequantized_weight()
            .unwrap()
            .astype(DType::Float32)
            .unwrap()
            .to_float32_vec()
            .unwrap();

        // BF16 M=64, N=2048, K=512 must take NAX `qmm_t_nax_t64` (split_k=1).
        let x_bf16_src: Vec<f32> = (0..m * k)
            .map(|i| ((i as f32 * 0.031).sin()) * 0.5)
            .collect();
        let x_bf16 = MxArray::from_float32(&x_bf16_src, &[m as i64, k as i64])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
        unsafe { sys::mlx_test_kquant_counting(true) };
        let got_bf16 = ql.forward(&x_bf16).unwrap();
        got_bf16.eval();
        let bf16_nax = unsafe { sys::mlx_test_kquant_family_count(c"qmm_t_nax_t64".as_ptr()) };
        let bf16_splitk =
            unsafe { sys::mlx_test_kquant_family_count(c"qmm_t_splitk_t64".as_ptr()) };
        unsafe { sys::mlx_test_kquant_counting(false) };
        assert_eq!(bf16_nax, 1, "BF16 M=64 q6k@t64 must take NAX");
        assert_eq!(bf16_splitk, 0, "BF16 M=64 q6k@t64 must not drop to splitk");

        let x_bf16_vals = x_bf16
            .astype(DType::Float32)
            .unwrap()
            .to_float32_vec()
            .unwrap();
        let got_bf16_vals = got_bf16.to_float32_vec().unwrap();
        for r in [0usize, 31, 63] {
            for col in [0usize, 17, 1024, 2047] {
                let mut ref_dot = 0.0f64;
                for kk in 0..k {
                    ref_dot += (x_bf16_vals[r * k + kk] as f64) * (w_deq[col * k + kk] as f64);
                }
                let g = got_bf16_vals[r * n + col];
                let e = ref_dot as f32;
                let tol = 2e-2 * e.abs() + 2e-2;
                assert!(
                    (g - e).abs() < tol,
                    "BF16 M=64 mismatch at ({r}, {col}): {g} vs {e}"
                );
            }
        }

        // FP32 M=64, N=2048, K=512 must keep `qmm_t_splitk_t64` (full FP32, no TF32).
        // Construct exact cancellation input where TF32 rounding (`1 + 2^-12 -> 1`)
        // would corrupt the residual.
        let mut x_f32_src = vec![0.0f32; m * k];
        for r in 0..m {
            x_f32_src[r * k] = 1.0 + 2.0f32.powi(-12) * ((r % 7 + 1) as f32);
            x_f32_src[r * k + 1] = -1.0;
            x_f32_src[r * k + 256] = 1.0 + 2.0f32.powi(-13) * ((r % 5 + 1) as f32);
        }
        let x_f32 = MxArray::from_float32(&x_f32_src, &[m as i64, k as i64]).unwrap();
        unsafe { sys::mlx_test_kquant_counting(true) };
        let got_f32 = ql.forward(&x_f32).unwrap();
        got_f32.eval();
        let f32_nax = unsafe { sys::mlx_test_kquant_family_count(c"qmm_t_nax_t64".as_ptr()) };
        let f32_splitk = unsafe { sys::mlx_test_kquant_family_count(c"qmm_t_splitk_t64".as_ptr()) };
        unsafe { sys::mlx_test_kquant_counting(false) };
        assert_eq!(f32_splitk, 1, "FP32 M=64 q6k@t64 must stay on FP32 splitk");
        assert_eq!(f32_nax, 0, "FP32 M=64 q6k@t64 must not take NAX TF32");

        let got_f32_vals = got_f32.to_float32_vec().unwrap();
        for r in [0usize, 15, 63] {
            // Compare against exact M=1 FP32 vector kernel (zero TF32, exact FP32 dequant).
            let x_row = x_f32.slice_axis(0, r as i64, (r + 1) as i64).unwrap();
            let ref_row = ql.forward(&x_row).unwrap().to_float32_vec().unwrap();
            for col in [0usize, 17, 1024, 2047] {
                let g = got_f32_vals[r * n + col];
                let e = ref_row[col];
                assert!(
                    (g - e).abs() < 1e-6,
                    "FP32 M=64 precision mismatch at ({r}, {col}): {g} vs {e}"
                );
            }
        }
    }

    #[test]
    fn test_int8_lora_down_q8_only_and_zero_bf16_mlp() {
        use crate::models::quantized_linear::{SplashTiled64Q8Linear, try_prepare_splash_q8_int8};
        if !crate::accelerator::metal_ops_available()
            || !crate::accelerator::caps().metal_nax
            || !splash_q8_int8_prefill_caps(true, true)
            || !unsafe { sys::mlx_qwen_image_lora_addmm_nax_supported() }
            || !unsafe { sys::mlx_qwen_image_int8_lora_down_nax_supported() }
        {
            return;
        }

        let mk_q8 = |n: usize, k: usize, seed: u32| -> SplashTiled64Q8Linear {
            let w_u32: Vec<u32> = (0..n * (k / 4))
                .map(|i| (i as u32).wrapping_mul(2654435761) ^ (0xA53C_71E9u32 ^ seed))
                .collect();
            let sc_f32: Vec<f32> = (0..n * (k / 32))
                .map(|i| 0.0006 + 0.0001 * (((i + seed as usize) % 5) as f32))
                .collect();
            let bias_f32: Vec<f32> = (0..n)
                .map(|i| ((i as f32 * 0.13 + seed as f32).sin()) * 0.05)
                .collect();
            let w = MxArray::from_uint32(&w_u32, &[n as i64, (k / 4) as i64]).unwrap();
            let sc = MxArray::from_float32(&sc_f32, &[n as i64, (k / 32) as i64])
                .unwrap()
                .astype(DType::Float16)
                .unwrap();
            let b = MxArray::from_float32(&bias_f32, &[n as i64])
                .unwrap()
                .astype(DType::BFloat16)
                .unwrap();
            let mut pending = Vec::new();
            let sq8 =
                SplashTiled64Q8Linear::try_repack_from_q8_deferred(&w, &sc, Some(b), &mut pending)
                    .unwrap()
                    .expect("Metal NAX should repack tileable Q8_0");
            let refs: Vec<&MxArray> = pending.iter().collect();
            MxArray::eval_arrays_with_context(&refs, "test_i8_lora_down_q8").unwrap();
            sq8
        };

        let mk_lora = |out_f: usize, in_f: usize, r: usize, scale: f32, seed: f32| -> LoraWeights {
            let s_d = 0.25 / (in_f as f32).sqrt();
            let s_u = 0.25 / (r as f32).sqrt();
            let down = MxArray::from_float32(
                &(0..r * in_f)
                    .map(|i| ((i as f32 * 0.017 + seed).sin()) * s_d)
                    .collect::<Vec<_>>(),
                &[r as i64, in_f as i64],
            )
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
            let up = MxArray::from_float32(
                &(0..out_f * r)
                    .map(|i| ((i as f32 * 0.029 + seed).cos()) * s_u)
                    .collect::<Vec<_>>(),
                &[out_f as i64, r as i64],
            )
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
            LoraWeights::new(down, up, scale).unwrap()
        };

        let (m, d, h_dim, r) = (77usize, 128usize, 256usize, 32usize);
        let mut fc1 = LoraLinear::from_proj(LinearProj::SplashTiled64Q8(mk_q8(h_dim, d, 11)));
        let mut fc2 = LoraLinear::from_proj(LinearProj::SplashTiled64Q8(mk_q8(d, h_dim, 29)));

        // Non-multiple-of-16 rank must decline INT8-only path cleanly.
        fc1.attach_lora(mk_lora(h_dim, d, 24, 0.5, 1.0));
        assert!(!fc1.supports_int8_lora_down());
        assert!(!fc1.can_run_q8_only_with_lora(1, m as i64));

        // Zero-scale LoRA with any rank still allows pure Q8-only path.
        fc1.attach_lora(mk_lora(h_dim, d, 24, 0.0, 1.0));
        assert!(fc1.supports_int8_lora_down());
        assert!(fc1.can_run_q8_only_with_lora(1, m as i64));

        // NAX-aligned BF16 LoRA enables INT8-only path for B==1, 64 < rows <= 65536.
        fc1.attach_lora(mk_lora(h_dim, d, r, 0.5, 2.0));
        fc2.attach_lora(mk_lora(d, h_dim, r, 0.5, 3.0));
        assert!(fc1.supports_int8_lora_down());
        assert!(fc1.can_run_q8_only_with_lora(1, m as i64));
        assert!(!fc1.can_run_q8_only_with_lora(2, m as i64));
        assert!(!fc1.can_run_q8_only_with_lora(1, 64));
        assert!(fc2.can_run_q8_only_with_lora(1, m as i64));

        let x = MxArray::from_float32(
            &(0..m * d)
                .map(|i| ((i as f32 * 0.043).sin()) * 0.5)
                .collect::<Vec<_>>(),
            &[1, m as i64, d as i64],
        )
        .unwrap()
        .astype(DType::BFloat16)
        .unwrap();
        let (xq, x_sa, rows, out_ndim) = try_prepare_splash_q8_int8(&x).unwrap().unwrap();

        // Zero-BF16 fc1 -> fc2 MLP chain:
        // fc1 consumes (xq, x_sa) with x_opt = None and emits ONLY (xq_mid, x_sa_mid) (emit_bf16 = false).
        let in_shape = [1i64, m as i64, d as i64];
        let (y_opt, xq_mid, x_sa_mid) = fc1
            .forward_gelu_with_i8out(None, Some((&xq, &x_sa, i64::from(rows), &in_shape)), false)
            .unwrap()
            .expect("zero-BF16 fc1 forward_gelu_with_i8out with LoRA must succeed");
        assert!(y_opt.is_none());
        let got_mlp = fc2
            .forward_with_q8_only(&xq_mid, &x_sa_mid, rows, out_ndim, false)
            .unwrap()
            .expect("zero-BF16 fc2 forward_with_q8_only with LoRA must succeed");

        // Compare against standard BF16 forward_with_epilogue -> forward.
        let ref_mid = fc1.forward_with_epilogue(&x, true).unwrap();
        let ref_mlp = fc2.forward(&ref_mid).unwrap();
        let got_v = got_mlp.to_float32_vec().unwrap();
        let ref_v = ref_mlp.to_float32_vec().unwrap();
        assert_eq!(got_v.len(), ref_v.len());
        let max_diff = got_v
            .iter()
            .zip(ref_v.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff < 0.05,
            "zero-BF16 Q8+LoRA MLP mismatch vs BF16 reference: max_diff={max_diff}"
        );

        // Strided QKV precomputed `h` via `try_int8_lora_down_nax` + `forward_with_precomputed_h_and_q8_only`.
        let down_cat = MxArray::concatenate_many(
            vec![fc1.lora_down_t().unwrap(), fc1.lora_down_t().unwrap()],
            Some(1),
        )
        .unwrap();
        let h_cat = try_int8_lora_down_nax(&xq, &x_sa, &down_cat, rows, &[1, rows, (2 * r) as i32])
            .unwrap()
            .expect("try_int8_lora_down_nax should succeed for concatenated down_t");
        let h_slice = h_cat.slice_axis(2, r as i64, (2 * r) as i64).unwrap();
        let got_strided = fc1
            .forward_with_precomputed_h_and_q8_only(&xq, &x_sa, rows, out_ndim, &h_slice, true)
            .unwrap()
            .expect("forward_with_precomputed_h_and_q8_only must succeed for strided h");
        let got_direct = fc1
            .forward_with_q8_only(&xq, &x_sa, rows, out_ndim, true)
            .unwrap()
            .expect("forward_with_q8_only with gelu_approx=true must succeed");
        let s_v = got_strided.to_float32_vec().unwrap();
        let d_v = got_direct.to_float32_vec().unwrap();
        let strided_diff = s_v
            .iter()
            .zip(d_v.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            strided_diff < 2e-2,
            "strided precomputed_h vs direct q8_only mismatch: {strided_diff}"
        );
    }
}
