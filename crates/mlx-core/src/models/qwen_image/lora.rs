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
use napi::bindgen_prelude::*;
use serde::Deserialize;

use crate::array::alloc::SendPtr;
use crate::array::{DType, MxArray};
use crate::models::quantized_linear::{LinearProj, QuantizedLinear};
use crate::nn::Linear;
use crate::utils::gguf_read::{CHUNK_BYTES, READ_THREADS, Reader};

/// Low-rank adapter weights for a single linear projection.
///
/// Stores pre-transposed contiguous `down_t` (`[in_features, rank]`) and
/// pre-transposed, pre-scaled contiguous `up_scaled_t` (`[rank, out_features]`)
/// so every [`LoraLinear::forward`] call skips runtime transposes and
/// full-output `mul_scalar` passes. `down` and `up` remain zero-copy views for
/// shape/dtype inspection and backwards compatibility.
#[derive(Clone)]
pub struct LoraWeights {
    /// Down-projection `[rank, in_features]` in compute dtype (zero-copy view of `down_t`).
    pub down: MxArray,
    /// Up-projection `[out_features, rank]` in compute dtype (zero-copy view of `up_scaled_t`).
    pub up: MxArray,
    /// Effective multiplier `(alpha / rank as f32) * strength` (pre-baked into `up_scaled_t`).
    pub scale: f32,
    /// Pre-transposed contiguous down-projection `[in_features, rank]`.
    pub(crate) down_t: MxArray,
    /// Pre-transposed, pre-scaled contiguous up-projection `[rank, out_features]`.
    pub(crate) up_scaled_t: MxArray,
    /// Cached compute dtype of `down_t` / `up_scaled_t` to avoid FFI calls on hot path.
    dtype: DType,
}

impl LoraWeights {
    /// Construct and validate a `LoraWeights` adapter, lazily precomputing
    /// contiguous `down_t` (`[in_features, rank]`) and `up_scaled_t` (`[rank, out_features]`).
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

        let dtype = down.dtype()?;
        let up_aligned = if up.dtype()? == dtype {
            up
        } else {
            up.astype(dtype)?
        };

        // Materialize contiguous `[in_features, rank]` and `[rank, out_features]`
        // (with `scale` pre-multiplied into `up_scaled_t`). Both ops execute on the
        // default GPU stream, promoting loaded host buffers to CUDA device memory.
        let down_t = down.transpose(Some(&[1, 0]))?.deep_copy()?;
        let up_t = up_aligned.transpose(Some(&[1, 0]))?;
        let up_scaled_t = if scale == 1.0 {
            up_t.deep_copy()?
        } else {
            up_t.mul_scalar(f64::from(scale))?
        };

        let down_view = down_t.transpose(Some(&[1, 0]))?;
        let up_view = up_scaled_t.transpose(Some(&[1, 0]))?;

        Ok(Self {
            down: down_view,
            up: up_view,
            scale,
            down_t,
            up_scaled_t,
            dtype,
        })
    }

    /// Adapter rank (`down_t.shape[1] == up_scaled_t.shape[0]`).
    pub fn rank(&self) -> Result<i64> {
        self.down_t.shape_at(1)
    }

    /// Input feature dimension (`down_t.shape[0]`).
    pub fn in_features(&self) -> Result<i64> {
        self.down_t.shape_at(0)
    }

    /// Output feature dimension (`up_scaled_t.shape[1]`).
    pub fn out_features(&self) -> Result<i64> {
        self.up_scaled_t.shape_at(1)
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

    /// Borrow pre-transposed, pre-scaled contiguous `up_scaled_t` (`[rank, out_features]`).
    pub fn up_scaled_t(&self) -> &MxArray {
        &self.up_scaled_t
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
        // `down_t` / `up_scaled_t` graphs), then materialize all adapters in one batched eval.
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
            eval_arrays.push(weights.up_scaled_t.clone());
            adapters.insert(adapter.prefix, weights);
        }

        let eval_refs: Vec<&MxArray> = eval_arrays.iter().collect();
        MxArray::eval_arrays_with_context(&eval_refs, "qwen_image_lora_load")?;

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

    /// Forward pass: `base(x) + (x @ down_t) @ up_scaled_t`.
    ///
    /// Uses precomputed contiguous `down_t` (`[in_features, rank]`) and
    /// `up_scaled_t` (`[rank, out_features]` with `scale` pre-multiplied) and
    /// fuses the output accumulation via `h.addmm(&out, &up_scaled_t, None, None)`.
    pub fn forward(&self, x: &MxArray) -> Result<MxArray> {
        let out = self.base.forward(x)?;
        if let Some(ref lora) = self.lora
            && lora.scale != 0.0
        {
            let x_cast;
            let x_lora = if x.dtype()? == lora.dtype {
                x
            } else {
                x_cast = x.astype(lora.dtype)?;
                &x_cast
            };
            let h = x_lora.matmul(&lora.down_t)?;
            let out_dtype = out.dtype()?;
            if out_dtype == lora.dtype {
                return h.addmm(&out, &lora.up_scaled_t, None, None);
            }
            let delta = h.matmul(&lora.up_scaled_t)?.astype(out_dtype)?;
            return out.add(&delta);
        }
        Ok(out)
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
    }
}
