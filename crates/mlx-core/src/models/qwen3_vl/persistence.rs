//! Native GGUF loader for `Qwen3VlEncoder` (`Qwen3-VL-8B-Instruct` LM GGUF +
//! optional `mmproj` vision GGUF with DeepStack mergers).
//!
//! - Reads both LM and `mmproj` GGUFs through `gguf_import::read_gguf_tensors_consuming`
//!   (multi-threaded aligned I/O + GPU/8-thread CPU repack directly into final packed
//!   `Tiled64` / dense buffers), skipping `output.weight` (`lm_head`) and empty sentinels
//!   BEFORE reading.
//! - Keeps `token_embd.weight` packed-quantized in `RowMajor` layout via
//!   `Embedding::load_quantized_packed` + `set_packed_output_dtype(BFloat16)`.
//! - Loads `blk.{i}.attn_q_norm.weight` and `blk.{i}.attn_k_norm.weight`.
//! - Row-merges compatible LM `q+k+v` (`FusedQkv`), or `q+k` (`FusedQk`, matching all 36 layers
//!   of `Qwen3-VL-8B-Instruct-UD-Q4_K_XL.gguf` where `q`/`k` share quant type and `v` is `Q6_K`),
//!   plus `gate+up` (`LmGateUpProj::Fused`) across all compatible layers.
//! - Loads `mmproj-BF16.gguf` including DeepStack mergers (`v.deepstack.{idx}.{norm,fc1,fc2}`)
//!   and preserves `v.position_embd.weight` in `Float32`.

use std::collections::{BTreeSet, HashMap, HashSet};
use std::io::{BufReader, Read, Seek, SeekFrom};
use std::path::Path;
use std::sync::Arc;

use napi::bindgen_prelude::*;
use tracing::info;

use crate::accelerator::{HostGpuBackend, caps};
use crate::array::{DType, MxArray};
use crate::cold_tier::ShardIdentity;
use crate::models::quant_dispatch::{
    KQuantLayout, PerLayerMode, PerLayerQuant, QlBuildSpec, QlFp8Policy, QlSym8Policy, QlTiling,
    build_ql, is_kquant_mode, kquant_mode_tiled_enabled, kquant_tileable, resolve_kquant_group,
};
use crate::models::quantized_linear::LinearProj;
use crate::nn::{Embedding, LayerNorm, Linear, RMSNorm};
use crate::utils::gguf::{
    GgufFile, GgufMetaValue, GgufTensorInfo, GgufTensorType, parse_gguf_reader,
    source_file_identity_digest, symmetric_zero_point,
};
use crate::utils::gguf_gpu::CudaDeviceBudget;
use crate::utils::gguf_import::{
    ImportProbe, ReadConfig, RepackBackend, read_gguf_tensors_consuming,
};
use crate::utils::gguf_plan::{ImportPlan, OutputRole};
use crate::utils::gguf_read::{PageCacheMode, open_file};
use crate::utils::gguf_source::{
    GgufFileHandle, GgufFileIdentity, check_tensor_bounds, reject_split,
};

use super::config::{Qwen3VlConfig, Qwen3VlVisionConfig};
use super::language::{Qwen3VlAttention, Qwen3VlEncoder, Qwen3VlLayer, Qwen3VlMlp};
use super::vision::{
    Qwen3VlPatchMerger, Qwen3VlVisionAttention, Qwen3VlVisionBlock, Qwen3VlVisionMlp,
    Qwen3VlVisionModel, VisionQkvProj,
};

const FAMILY: &str = "qwen3_vl";

/// Maximum lazy merged-weight bytes per batched eval chunk during LM GGUF load (512 MiB).
/// Flushing in bounded chunks lets MLX release unmerged Q/K/V and gate/up source buffers
/// incrementally instead of retaining ~1.65× LM weight peak RAM across all 36 layers.
const MERGE_EVAL_BATCH_BYTES: usize = 512 << 20;

const GGUF_MAGIC: u32 = 0x4655_4747;
const GGUF_VERSION_3: u32 = 3;
const GGUF_DEFAULT_ALIGNMENT: u64 = 32;
const GGUF_MAX_HEADER_COUNT: u64 = 16_384;
const MAX_GGUF_ALLOC: usize = 256 * 1024 * 1024;
const MAX_GGUF_ARRAY_DEPTH: usize = 4;

/// Special vision token IDs discovered via zero-allocation scan of `tokenizer.ggml.tokens`.
#[derive(Default)]
struct ExtractedVisionTokenIds {
    vision_start: Option<u32>,
    vision_end: Option<u32>,
    image_pad: Option<u32>,
}

fn gguf_tensor_type_from_u32(v: u32) -> Option<GgufTensorType> {
    match v {
        0 => Some(GgufTensorType::F32),
        1 => Some(GgufTensorType::F16),
        2 => Some(GgufTensorType::Q4_0),
        3 => Some(GgufTensorType::Q4_1),
        6 => Some(GgufTensorType::Q5_0),
        7 => Some(GgufTensorType::Q5_1),
        8 => Some(GgufTensorType::Q8_0),
        10 => Some(GgufTensorType::Q2K),
        11 => Some(GgufTensorType::Q3K),
        12 => Some(GgufTensorType::Q4K),
        13 => Some(GgufTensorType::Q5K),
        14 => Some(GgufTensorType::Q6K),
        16 => Some(GgufTensorType::IQ2XXS),
        17 => Some(GgufTensorType::IQ2XS),
        18 => Some(GgufTensorType::IQ3XXS),
        19 => Some(GgufTensorType::IQ1S),
        20 => Some(GgufTensorType::IQ4NL),
        21 => Some(GgufTensorType::IQ3S),
        22 => Some(GgufTensorType::IQ2S),
        23 => Some(GgufTensorType::IQ4XS),
        29 => Some(GgufTensorType::IQ1M),
        30 => Some(GgufTensorType::BF16),
        39 => Some(GgufTensorType::MXFP4),
        40 => Some(GgufTensorType::NVFP4),
        43 => Some(GgufTensorType::MXFP8),
        142 => Some(GgufTensorType::PQ2_0),
        _ => None,
    }
}

fn gguf_read_u8(r: &mut impl Read) -> std::io::Result<u8> {
    let mut b = [0u8; 1];
    r.read_exact(&mut b)?;
    Ok(b[0])
}

fn gguf_read_u16(r: &mut impl Read) -> std::io::Result<u16> {
    let mut b = [0u8; 2];
    r.read_exact(&mut b)?;
    Ok(u16::from_le_bytes(b))
}

fn gguf_read_u32(r: &mut impl Read) -> std::io::Result<u32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}

fn gguf_read_u64(r: &mut impl Read) -> std::io::Result<u64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(u64::from_le_bytes(b))
}

fn gguf_read_string(r: &mut impl Read) -> std::io::Result<String> {
    let len_u64 = gguf_read_u64(r)?;
    if len_u64 > MAX_GGUF_ALLOC as u64 {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!("GGUF string length {len_u64} exceeds maximum ({MAX_GGUF_ALLOC})"),
        ));
    }
    let mut buf = vec![0u8; len_u64 as usize];
    r.read_exact(&mut buf)?;
    String::from_utf8(buf).map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))
}

fn gguf_skip_bytes(
    r: &mut BufReader<&std::fs::File>,
    n: u64,
    file_len: u64,
) -> std::io::Result<()> {
    if n == 0 {
        return Ok(());
    }
    let offset = i64::try_from(n).map_err(|_| {
        std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!("GGUF skip offset {n} exceeds i64::MAX"),
        )
    })?;
    // Advance in-memory buffer with zero syscalls when inside buffered window; check bounds
    // before seeking past the buffer so truncated files still fail deterministically.
    if n > r.buffer().len() as u64 {
        let pos = r.stream_position()?;
        let target = pos.checked_add(n).ok_or_else(|| {
            std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "GGUF skip position overflow",
            )
        })?;
        if target > file_len {
            return Err(std::io::Error::new(
                std::io::ErrorKind::UnexpectedEof,
                "GGUF truncated while skipping metadata value",
            ));
        }
    }
    r.seek_relative(offset)
}

fn gguf_scalar_byte_width(vtype: u32) -> Option<u64> {
    match vtype {
        0 | 1 | 7 => Some(1), // Uint8, Int8, Bool
        2 | 3 => Some(2),     // Uint16, Int16
        4..=6 => Some(4),     // Uint32, Int32, Float32
        10..=12 => Some(8),   // Uint64, Int64, Float64
        _ => None,
    }
}

fn gguf_skip_meta_value(
    r: &mut BufReader<&std::fs::File>,
    vtype: u32,
    file_len: u64,
    depth: usize,
) -> std::io::Result<()> {
    if let Some(w) = gguf_scalar_byte_width(vtype) {
        return gguf_skip_bytes(r, w, file_len);
    }
    match vtype {
        8 => {
            let slen = gguf_read_u64(r)?;
            if slen > MAX_GGUF_ALLOC as u64 {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    format!("GGUF string length {slen} exceeds maximum ({MAX_GGUF_ALLOC})"),
                ));
            }
            gguf_skip_bytes(r, slen, file_len)
        }
        9 => {
            if depth >= MAX_GGUF_ARRAY_DEPTH {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    "GGUF nested array exceeds maximum depth",
                ));
            }
            let elem_type = gguf_read_u32(r)?;
            let len = gguf_read_u64(r)?;
            if len > MAX_GGUF_ALLOC as u64 {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    format!("GGUF array length {len} exceeds maximum ({MAX_GGUF_ALLOC})"),
                ));
            }
            if let Some(w) = gguf_scalar_byte_width(elem_type) {
                let total = len.checked_mul(w).ok_or_else(|| {
                    std::io::Error::new(
                        std::io::ErrorKind::InvalidData,
                        "GGUF array byte length overflow",
                    )
                })?;
                return gguf_skip_bytes(r, total, file_len);
            }
            match elem_type {
                8 => {
                    for _ in 0..len {
                        let slen = gguf_read_u64(r)?;
                        if slen > MAX_GGUF_ALLOC as u64 {
                            return Err(std::io::Error::new(
                                std::io::ErrorKind::InvalidData,
                                format!(
                                    "GGUF string length {slen} exceeds maximum ({MAX_GGUF_ALLOC})"
                                ),
                            ));
                        }
                        gguf_skip_bytes(r, slen, file_len)?;
                    }
                    Ok(())
                }
                9 => {
                    for _ in 0..len {
                        gguf_skip_meta_value(r, 9, file_len, depth + 1)?;
                    }
                    Ok(())
                }
                _ => Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    format!("Unknown GGUF array element type: {elem_type}"),
                )),
            }
        }
        _ => Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!("Unknown GGUF metadata value type: {vtype}"),
        )),
    }
}

fn gguf_read_meta_value(
    r: &mut BufReader<&std::fs::File>,
    vtype: u32,
    file_len: u64,
) -> std::io::Result<GgufMetaValue> {
    match vtype {
        0 => Ok(GgufMetaValue::Uint8(gguf_read_u8(r)?)),
        1 => Ok(GgufMetaValue::Int8(gguf_read_u8(r)? as i8)),
        2 => Ok(GgufMetaValue::Uint16(gguf_read_u16(r)?)),
        3 => Ok(GgufMetaValue::Int16(gguf_read_u16(r)? as i16)),
        4 => Ok(GgufMetaValue::Uint32(gguf_read_u32(r)?)),
        5 => Ok(GgufMetaValue::Int32(gguf_read_u32(r)? as i32)),
        6 => Ok(GgufMetaValue::Float32(f32::from_bits(gguf_read_u32(r)?))),
        7 => Ok(GgufMetaValue::Bool(gguf_read_u8(r)? != 0)),
        8 => Ok(GgufMetaValue::String(gguf_read_string(r)?)),
        10 => Ok(GgufMetaValue::Uint64(gguf_read_u64(r)?)),
        11 => Ok(GgufMetaValue::Int64(gguf_read_u64(r)? as i64)),
        12 => Ok(GgufMetaValue::Float64(f64::from_bits(gguf_read_u64(r)?))),
        9 => {
            let elem_type = gguf_read_u32(r)?;
            let len_u64 = gguf_read_u64(r)?;
            if len_u64 > MAX_GGUF_ALLOC as u64 {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    format!("GGUF array length {len_u64} exceeds maximum ({MAX_GGUF_ALLOC})"),
                ));
            }
            let len = len_u64 as usize;
            match elem_type {
                4 => {
                    let mut v = Vec::with_capacity(len);
                    for _ in 0..len {
                        v.push(gguf_read_u32(r)?);
                    }
                    Ok(GgufMetaValue::ArrayU32(v))
                }
                5 => {
                    let mut v = Vec::with_capacity(len);
                    for _ in 0..len {
                        v.push(gguf_read_u32(r)? as i32);
                    }
                    Ok(GgufMetaValue::ArrayI32(v))
                }
                10 => {
                    let mut v = Vec::with_capacity(len);
                    for _ in 0..len {
                        v.push(gguf_read_u64(r)?);
                    }
                    Ok(GgufMetaValue::ArrayU64(v))
                }
                11 => {
                    let mut v = Vec::with_capacity(len);
                    for _ in 0..len {
                        v.push(gguf_read_u64(r)? as i64);
                    }
                    Ok(GgufMetaValue::ArrayI64(v))
                }
                6 => {
                    let mut v = Vec::with_capacity(len);
                    for _ in 0..len {
                        v.push(f32::from_bits(gguf_read_u32(r)?));
                    }
                    Ok(GgufMetaValue::ArrayF32(v))
                }
                7 => {
                    let mut v = Vec::with_capacity(len);
                    for _ in 0..len {
                        v.push(gguf_read_u8(r)? != 0);
                    }
                    Ok(GgufMetaValue::ArrayBool(v))
                }
                8 => {
                    let mut v = Vec::with_capacity(len);
                    for _ in 0..len {
                        v.push(gguf_read_string(r)?);
                    }
                    Ok(GgufMetaValue::ArrayString(v))
                }
                other => {
                    for _ in 0..len {
                        gguf_skip_meta_value(r, other, file_len, 1)?;
                    }
                    Ok(GgufMetaValue::ArrayU32(Vec::new()))
                }
            }
        }
        _ => Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!("Unknown GGUF metadata value type: {vtype}"),
        )),
    }
}

/// Scan `tokenizer.ggml.tokens` string array in-place with zero heap allocations, extracting
/// only `<|vision_start|>`, `<|vision_end|>`, and `<|image_pad|>` token IDs.
fn scan_vision_token_ids_from_tokens_array(
    r: &mut BufReader<&std::fs::File>,
    file_len: u64,
) -> std::io::Result<ExtractedVisionTokenIds> {
    let elem_type = gguf_read_u32(r)?;
    let len = gguf_read_u64(r)?;
    if len > MAX_GGUF_ALLOC as u64 {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!("GGUF array length {len} exceeds maximum ({MAX_GGUF_ALLOC})"),
        ));
    }
    let mut ids = ExtractedVisionTokenIds::default();
    if elem_type != 8 {
        if let Some(w) = gguf_scalar_byte_width(elem_type) {
            let total = len.checked_mul(w).ok_or_else(|| {
                std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    "GGUF array byte length overflow",
                )
            })?;
            gguf_skip_bytes(r, total, file_len)?;
        } else {
            for _ in 0..len {
                gguf_skip_meta_value(r, elem_type, file_len, 1)?;
            }
        }
        return Ok(ids);
    }
    let mut buf = [0u8; 16];
    for idx in 0..len {
        let slen = gguf_read_u64(r)?;
        if slen > MAX_GGUF_ALLOC as u64 {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!("GGUF string length {slen} exceeds maximum ({MAX_GGUF_ALLOC})"),
            ));
        }
        match slen {
            13 | 14 | 16 => {
                let n = slen as usize;
                r.read_exact(&mut buf[..n])?;
                if let Ok(tok_id) = u32::try_from(idx) {
                    match &buf[..n] {
                        b"<|vision_start|>" => {
                            ids.vision_start.get_or_insert(tok_id);
                        }
                        b"<|vision_end|>" => {
                            ids.vision_end.get_or_insert(tok_id);
                        }
                        b"<|image_pad|>" => {
                            ids.image_pad.get_or_insert(tok_id);
                        }
                        _ => {}
                    }
                }
            }
            _ => gguf_skip_bytes(r, slen, file_len)?,
        }
    }
    Ok(ids)
}

#[inline]
fn align_gguf_offset(offset: u64, alignment: u64) -> u64 {
    let rem = offset % alignment;
    if rem == 0 {
        offset
    } else {
        offset + (alignment - rem)
    }
}

/// Open a Qwen3-VL LM GGUF once, stat it on the same handle, and parse its header while
/// skipping the ~151,936-entry `tokenizer.ggml.{tokens,merges,scores,token_type}` arrays
/// (zero heap allocations for vocab/merges strings, while still scanning for custom vision
/// special token IDs in-place).
fn open_and_parse_lm_gguf(
    path: &Path,
) -> Result<(
    std::fs::File,
    std::fs::Metadata,
    GgufFile,
    ExtractedVisionTokenIds,
)> {
    let file = open_file(path).map_err(|e| {
        Error::from_reason(format!(
            "{FAMILY}: failed to open GGUF '{}': {e}",
            path.display()
        ))
    })?;
    let meta = file.metadata().map_err(|e| {
        Error::from_reason(format!(
            "{FAMILY}: failed to stat GGUF '{}': {e}",
            path.display()
        ))
    })?;
    let file_len = meta.len();
    let mut reader = BufReader::with_capacity(64 * 1024, &file);

    let magic = gguf_read_u32(&mut reader)
        .map_err(|e| Error::from_reason(format!("Failed to read GGUF magic: {e}")))?;
    if magic != GGUF_MAGIC {
        return Err(Error::from_reason(format!(
            "Not a GGUF file (magic: 0x{magic:08X}, expected: 0x{GGUF_MAGIC:08X})"
        )));
    }
    let version = gguf_read_u32(&mut reader)
        .map_err(|e| Error::from_reason(format!("Failed to read GGUF version: {e}")))?;
    if version < GGUF_VERSION_3 {
        return Err(Error::from_reason(format!(
            "Unsupported GGUF version {version} (only v3+ supported)"
        )));
    }
    let tensor_count = gguf_read_u64(&mut reader)
        .map_err(|e| Error::from_reason(format!("Failed to read tensor count: {e}")))?;
    let metadata_kv_count = gguf_read_u64(&mut reader)
        .map_err(|e| Error::from_reason(format!("Failed to read metadata count: {e}")))?;
    if tensor_count > GGUF_MAX_HEADER_COUNT || metadata_kv_count > GGUF_MAX_HEADER_COUNT {
        return Err(Error::from_reason(format!(
            "implausible GGUF header counts: {tensor_count} tensors, {metadata_kv_count} keys"
        )));
    }

    let mut metadata = HashMap::new();
    let mut seen_keys = HashSet::with_capacity(metadata_kv_count as usize);
    let mut extracted_ids = ExtractedVisionTokenIds::default();

    for _ in 0..metadata_kv_count {
        let key = gguf_read_string(&mut reader)
            .map_err(|e| Error::from_reason(format!("Failed to read metadata key: {e}")))?;
        let vtype = gguf_read_u32(&mut reader)
            .map_err(|e| Error::from_reason(format!("Failed to read metadata value type: {e}")))?;
        if !seen_keys.insert(key.clone()) {
            return Err(Error::from_reason(format!(
                "duplicate GGUF metadata key: {key}"
            )));
        }
        if key == "tokenizer.ggml.tokens" && vtype == 9 {
            extracted_ids = scan_vision_token_ids_from_tokens_array(&mut reader, file_len)
                .map_err(|e| {
                    Error::from_reason(format!("Failed to scan metadata value for '{key}': {e}"))
                })?;
        } else if key.starts_with("tokenizer.ggml.") && vtype == 9 {
            gguf_skip_meta_value(&mut reader, vtype, file_len, 0).map_err(|e| {
                Error::from_reason(format!("Failed to skip metadata value for '{key}': {e}"))
            })?;
        } else {
            let value = gguf_read_meta_value(&mut reader, vtype, file_len).map_err(|e| {
                Error::from_reason(format!("Failed to read metadata value for '{key}': {e}"))
            })?;
            metadata.insert(key, value);
        }
    }

    let alignment = match metadata.get("general.alignment") {
        None => GGUF_DEFAULT_ALIGNMENT,
        Some(value) => value
            .as_u64()
            .filter(|a| a.is_power_of_two() && *a <= 65536)
            .ok_or_else(|| Error::from_reason("invalid GGUF alignment"))?,
    };

    let mut tensors = Vec::with_capacity(tensor_count as usize);
    let mut names = HashSet::with_capacity(tensor_count as usize);
    for _ in 0..tensor_count {
        let name = gguf_read_string(&mut reader)
            .map_err(|e| Error::from_reason(format!("Failed to read tensor name: {e}")))?;
        let n_dims = gguf_read_u32(&mut reader)
            .map_err(|e| Error::from_reason(format!("Failed to read tensor n_dims: {e}")))?;
        if n_dims == 0 || n_dims > 4 {
            return Err(Error::from_reason(format!(
                "invalid tensor rank for {name}"
            )));
        }
        let mut dims = Vec::with_capacity(n_dims as usize);
        for _ in 0..n_dims {
            let dim = gguf_read_u64(&mut reader)
                .map_err(|e| Error::from_reason(format!("Failed to read tensor dim: {e}")))?;
            if dim == 0 && n_dims != 1 {
                return Err(Error::from_reason(format!(
                    "zero tensor dimension for {name}"
                )));
            }
            dims.push(dim);
        }
        if dims
            .iter()
            .try_fold(1u64, |n, &d| n.checked_mul(d))
            .is_none()
        {
            return Err(Error::from_reason(format!(
                "GGUF tensor '{name}' size overflows u64"
            )));
        }
        let type_u32 = gguf_read_u32(&mut reader)
            .map_err(|e| Error::from_reason(format!("Failed to read tensor type: {e}")))?;
        let offset = gguf_read_u64(&mut reader)
            .map_err(|e| Error::from_reason(format!("Failed to read tensor offset: {e}")))?;
        if !offset.is_multiple_of(alignment) {
            return Err(Error::from_reason(format!(
                "tensor data is misaligned: {name}"
            )));
        }
        let tensor_type = match gguf_tensor_type_from_u32(type_u32) {
            Some(t) => t,
            None if type_u32 == 15 => {
                return Err(Error::from_reason(format!(
                    "Tensor '{name}' is stored as GGUF Q8_K, which this GGUF loader cannot load \
                     (f32 block scales; Splash refuses it as well). Choose another quant variant, \
                     e.g. UD-Q6_K_XL or Q8_0."
                )));
            }
            None => {
                return Err(Error::from_reason(format!(
                    "Tensor '{name}' has unsupported GGUF type {type_u32}"
                )));
            }
        };
        if dims[0] == 0 && tensor_type.block_size() > 1 {
            return Err(Error::from_reason(format!(
                "zero tensor dimension for {name}"
            )));
        }
        if !dims[0].is_multiple_of(tensor_type.block_size() as u64) {
            return Err(Error::from_reason(format!(
                "tensor row is not block aligned: {name}"
            )));
        }
        if !names.insert(name.clone()) {
            return Err(Error::from_reason(format!("duplicate GGUF tensor: {name}")));
        }
        tensors.push(GgufTensorInfo {
            name,
            n_dims,
            dims,
            tensor_type,
            offset,
        });
    }

    let current_pos = reader
        .stream_position()
        .map_err(|e| Error::from_reason(format!("Failed to get stream position: {e}")))?;
    let ends_at_header = tensors.is_empty()
        && reader
            .seek(SeekFrom::End(0))
            .map_err(|e| Error::from_reason(format!("Failed to seek GGUF end: {e}")))?
            == current_pos;
    let data_offset = if ends_at_header {
        current_pos
    } else {
        align_gguf_offset(current_pos, alignment)
    };

    let gguf = GgufFile {
        version,
        tensor_count,
        metadata,
        tensors,
        alignment,
        data_offset,
    };
    Ok((file, meta, gguf, extracted_ids))
}

fn meta_opt_usize(meta: &HashMap<String, GgufMetaValue>, key: &str) -> Option<usize> {
    meta.get(key)
        .and_then(GgufMetaValue::as_checked_u64)
        .and_then(|v| usize::try_from(v).ok())
}

fn meta_opt_f64(meta: &HashMap<String, GgufMetaValue>, key: &str) -> Option<f64> {
    match meta.get(key)? {
        GgufMetaValue::Float32(v) => Some(f64::from(*v)),
        GgufMetaValue::Float64(v) => Some(*v),
        other => other.as_checked_u64().map(|u| u as f64),
    }
}

fn meta_opt_usize_vec(meta: &HashMap<String, GgufMetaValue>, key: &str) -> Option<Vec<usize>> {
    match meta.get(key)? {
        GgufMetaValue::ArrayU32(v) => Some(v.iter().map(|&x| x as usize).collect()),
        GgufMetaValue::ArrayI32(v) => v
            .iter()
            .map(|&x| usize::try_from(x).ok())
            .collect::<Option<Vec<_>>>(),
        GgufMetaValue::ArrayU64(v) => v
            .iter()
            .map(|&x| usize::try_from(x).ok())
            .collect::<Option<Vec<_>>>(),
        GgufMetaValue::ArrayI64(v) => v
            .iter()
            .map(|&x| usize::try_from(x).ok())
            .collect::<Option<Vec<_>>>(),
        _ => None,
    }
}

fn cast_to_bf16(arr: MxArray) -> Result<MxArray> {
    if arr.dtype()? == DType::BFloat16 {
        Ok(arr)
    } else {
        arr.astype(DType::BFloat16)
    }
}

fn cast_to_f32(arr: MxArray) -> Result<MxArray> {
    if arr.dtype()? == DType::Float32 {
        Ok(arr)
    } else {
        arr.astype(DType::Float32)
    }
}

fn take_required(params: &mut HashMap<String, MxArray>, key: &str) -> Result<MxArray> {
    params
        .remove(key)
        .ok_or_else(|| Error::from_reason(format!("{FAMILY}: missing required tensor '{key}'")))
}

/// Promote a batch of settled CUDA pinned-host arrays (`device == -1`) in `params`
/// into GPU device memory (`device >= 0`) within `budget` using ONE batched H2D sync
/// (per `<= 256 MiB` chunk) instead of per-tensor stream synchronizations.
fn promote_matching_host_params(
    params: &mut HashMap<String, MxArray>,
    budget: &CudaDeviceBudget,
    predicate: impl Fn(&str, &MxArray) -> bool,
) {
    if !crate::accelerator::cuda_ops_available() || budget.is_exhausted() {
        return;
    }
    let mut refs: Vec<&mut MxArray> = params
        .iter_mut()
        .filter(|(k, a)| a.is_available() && a.cuda_host_bytes() > 0 && predicate(k, a))
        .map(|(_, a)| a)
        .collect();
    if !refs.is_empty() {
        MxArray::ensure_cuda_device_batch(&mut refs, budget);
    }
}

/// Queue lazy arrays for batch evaluation, or promote any remaining already-settled
/// CUDA host array onto device memory (no-op once pre-promoted in batch).
fn finalize_dense_array(
    mut arr: MxArray,
    budget: &CudaDeviceBudget,
    pending_eval: &mut Vec<MxArray>,
) -> Result<MxArray> {
    if !arr.is_available() {
        pending_eval.push(arr.clone());
    } else if crate::accelerator::cuda_ops_available() && arr.cuda_host_bytes() > 0 {
        let mut slice = [&mut arr];
        MxArray::ensure_cuda_device_batch(&mut slice, budget);
    }
    Ok(arr)
}

fn load_layer_norm_batched(
    params: &mut HashMap<String, MxArray>,
    prefix: &str,
    eps: f64,
    budget: &CudaDeviceBudget,
    pending_eval: &mut Vec<MxArray>,
) -> Result<LayerNorm> {
    let w = finalize_dense_array(
        cast_to_bf16(take_required(params, &format!("{prefix}.weight"))?)?,
        budget,
        pending_eval,
    )?;
    let b = finalize_dense_array(
        cast_to_bf16(take_required(params, &format!("{prefix}.bias"))?)?,
        budget,
        pending_eval,
    )?;
    LayerNorm::from_weights(&w, Some(&b), Some(eps))
}

fn load_dense_linear_batched(
    params: &mut HashMap<String, MxArray>,
    prefix: &str,
    require_bias: bool,
    budget: &CudaDeviceBudget,
    pending_eval: &mut Vec<MxArray>,
) -> Result<Linear> {
    let w = finalize_dense_array(
        cast_to_bf16(take_required(params, &format!("{prefix}.weight"))?)?,
        budget,
        pending_eval,
    )?;
    let bias = match params.remove(&format!("{prefix}.bias")) {
        Some(b) => Some(finalize_dense_array(
            cast_to_bf16(b)?,
            budget,
            pending_eval,
        )?),
        None if require_bias => {
            return Err(Error::from_reason(format!(
                "{FAMILY}: missing required bias tensor '{prefix}.bias'"
            )));
        }
        None => None,
    };
    Linear::from_weights(&w, bias.as_ref())
}

/// Open a GGUF file once via `gguf_read::open_file`, stat it on the same handle, and
/// parse its header directly from that handle so no reopen TOCTOU window exists.
fn open_and_parse_gguf(path: &Path) -> Result<(std::fs::File, std::fs::Metadata, GgufFile)> {
    let file = open_file(path).map_err(|e| {
        Error::from_reason(format!(
            "{FAMILY}: failed to open GGUF '{}': {e}",
            path.display()
        ))
    })?;
    let meta = file.metadata().map_err(|e| {
        Error::from_reason(format!(
            "{FAMILY}: failed to stat GGUF '{}': {e}",
            path.display()
        ))
    })?;
    let gguf = parse_gguf_reader(BufReader::with_capacity(64 * 1024, &file))?;
    Ok((file, meta, gguf))
}

/// Inspect GGUF metadata and validate the complete GGUF header to check whether `path` is a
/// `Qwen3-VL` language model checkpoint (`general.architecture == "qwen3vl"`).
///
/// Uses [`open_and_parse_lm_gguf`] so large tokenizer arrays (`tokenizer.ggml.*`) are skipped
/// without allocating 300k+ strings while truncated metadata or tensor descriptors still fail
/// immediately during offload initialization.
pub fn is_qwen3_vl_gguf(path: &Path) -> Result<bool> {
    let (_file, _meta, gguf, _ids) = open_and_parse_lm_gguf(path)?;
    Ok(gguf
        .metadata
        .get("general.architecture")
        .and_then(GgufMetaValue::as_str)
        == Some("qwen3vl"))
}

/// Read all tensors in `header` from the already-opened `(file, meta)` handle via
/// `gguf_import::read_gguf_tensors_consuming` (multi-threaded aligned I/O + GPU/8-thread
/// CPU repack directly into final buffers).
fn read_gguf_fast(
    path: &Path,
    file: std::fs::File,
    meta: std::fs::Metadata,
    header: GgufFile,
    tiled_gguf_names: BTreeSet<String>,
) -> Result<(HashMap<String, MxArray>, CudaDeviceBudget)> {
    let file_len = meta.len();
    check_tensor_bounds(&header, file_len, path)?;

    let handle = GgufFileHandle {
        path: path.to_path_buf(),
        file,
        header: Arc::new(header),
        len: file_len,
        stat: ShardIdentity::from_metadata(&meta),
        identity: GgufFileIdentity {
            path: path.to_path_buf(),
            source_identity: source_file_identity_digest(path, &meta),
            header_digest: [0u8; 32],
        },
    };
    let plan = ImportPlan {
        role: OutputRole::Primary,
        import_k_quants: true,
        native_qwen35_layout: false,
        prism: false,
        tie_word_embeddings: false,
        preserve_dtype_keys: HashSet::new(),
        tiled_gguf_names,
        tiled_prefixes: BTreeSet::new(),
        config: None,
        clef_head_config: None,
        asset_copies: Vec::new(),
        strict_asset_copies: false,
        muse_secondary: false,
        ple_shard: None,
        stop_token_ids: Vec::new(),
    };
    let mode = PageCacheMode::from_env()?;
    let budget = CudaDeviceBudget::for_current_device();
    let raw = read_gguf_tensors_consuming(
        &handle.file,
        &handle,
        &plan,
        RepackBackend::Auto,
        mode,
        &ReadConfig::default(),
        &ImportProbe::default(),
        None,
        &budget,
    )?;
    Ok((raw.map, budget))
}

/// Whether a 2-D K-quant linear weight in `Qwen3VlEncoder` LM should be repacked to `Tiled64`.
///
/// - On CUDA: tiles the 6 native K-quant modes (`q3k`, `q4k`, `q5k`, `q6k`, `iq4nl`, `iq4xs`).
/// - On Metal NAX (M5+): tiles all K-quant modes for the NAX `Tiled64` kernels.
/// - On non-NAX Apple Silicon (M1–M4) and CPU: keeps `RowMajor` so `portable_kquant_matmul`
///   (64×64×32 16-bit MMA) fires on prompt/multimodal prefill GEMMs.
#[inline]
fn should_tile_kquant_for_lm(mode: PerLayerMode) -> bool {
    let c = caps();
    match c.host_gpu {
        HostGpuBackend::Cuda => kquant_mode_tiled_enabled(mode),
        HostGpuBackend::Metal => c.metal_nax,
        HostGpuBackend::None => false,
    }
}

/// Whether `name` is one of the 7 per-block LM 2D linear projections eligible for
/// `Tiled64` K-quant repacking (explicitly excluding `token_embd.weight`).
fn is_lm_tileable_weight_name(name: &str) -> bool {
    let Some(rest) = name.strip_prefix("blk.") else {
        return false;
    };
    let Some((idx_str, tail)) = rest.split_once('.') else {
        return false;
    };
    !idx_str.is_empty()
        && idx_str.bytes().all(|b| b.is_ascii_digit())
        && matches!(
            tail,
            "attn_q.weight"
                | "attn_k.weight"
                | "attn_v.weight"
                | "attn_output.weight"
                | "ffn_gate.weight"
                | "ffn_up.weight"
                | "ffn_down.weight"
        )
}

/// Map a GGUF quantized tensor type to its `PerLayerQuant` descriptor for `build_ql`.
fn gguf_type_to_plq(ty: GgufTensorType) -> Option<PerLayerQuant> {
    let (mode, bits, group_size) = match ty {
        GgufTensorType::F32 | GgufTensorType::F16 | GgufTensorType::BF16 => return None,
        GgufTensorType::Q4_0 | GgufTensorType::Q4_1 => (PerLayerMode::Affine, 4, 32),
        GgufTensorType::Q5_0 | GgufTensorType::Q5_1 => (PerLayerMode::Affine, 5, 32),
        GgufTensorType::Q8_0 => (PerLayerMode::Affine, 8, 32),
        GgufTensorType::PQ2_0 => (PerLayerMode::Affine, 2, 128),
        GgufTensorType::MXFP4 => (PerLayerMode::Mxfp4, 4, 32),
        GgufTensorType::NVFP4 => (PerLayerMode::Nvfp4, 4, 16),
        GgufTensorType::MXFP8 => (PerLayerMode::Mxfp8, 8, 32),
        GgufTensorType::Q2K => (PerLayerMode::Q2K, 2, 16),
        GgufTensorType::Q3K => (PerLayerMode::Q3K, 3, 16),
        GgufTensorType::Q4K => (PerLayerMode::Q4K, 4, 32),
        GgufTensorType::Q5K => (PerLayerMode::Q5K, 5, 32),
        GgufTensorType::Q6K => (PerLayerMode::Q6K, 6, 16),
        GgufTensorType::IQ4NL => (PerLayerMode::IQ4NL, 4, 32),
        GgufTensorType::IQ4XS => (PerLayerMode::IQ4XS, 4, 32),
        GgufTensorType::IQ3S => (PerLayerMode::IQ3S, 3, 32),
        GgufTensorType::IQ2XXS => (PerLayerMode::IQ2XXS, 1, 32),
        GgufTensorType::IQ2XS => (PerLayerMode::IQ2XS, 2, 32),
        GgufTensorType::IQ2S => (PerLayerMode::IQ2S, 2, 32),
        GgufTensorType::IQ3XXS => (PerLayerMode::IQ3XXS, 3, 32),
        GgufTensorType::IQ1S => (PerLayerMode::IQ1S, 1, 32),
        GgufTensorType::IQ1M => (PerLayerMode::IQ1M, 1, 32),
    };
    Some(PerLayerQuant {
        bits,
        group_size,
        mode,
        input_amax: None,
        layout: KQuantLayout::RowMajor,
    })
}

/// Parse language model config from GGUF metadata, verifying `general.architecture == "qwen3vl"`
/// and falling back to Qwen3-VL-8B-Instruct defaults for any omitted field.
fn parse_lm_config_from_gguf(
    gguf: &GgufFile,
    extracted_ids: &ExtractedVisionTokenIds,
) -> Result<Qwen3VlConfig> {
    let arch = gguf
        .metadata
        .get("general.architecture")
        .and_then(GgufMetaValue::as_str)
        .ok_or_else(|| {
            Error::new(
                Status::InvalidArg,
                format!("{FAMILY}: GGUF missing 'general.architecture' metadata"),
            )
        })?;
    if arch != "qwen3vl" {
        return Err(Error::new(
            Status::InvalidArg,
            format!("{FAMILY}: expected GGUF general.architecture == 'qwen3vl', got '{arch}'"),
        ));
    }

    let mut cfg = Qwen3VlConfig::default();

    if let Some(v) = meta_opt_usize(&gguf.metadata, "qwen3vl.block_count") {
        cfg.num_hidden_layers = v;
    }
    if let Some(v) = meta_opt_usize(&gguf.metadata, "qwen3vl.embedding_length") {
        cfg.hidden_size = v;
    }
    if let Some(v) = meta_opt_usize(&gguf.metadata, "qwen3vl.feed_forward_length") {
        cfg.intermediate_size = v;
    }
    if let Some(v) = meta_opt_usize(&gguf.metadata, "qwen3vl.attention.head_count") {
        cfg.num_attention_heads = v;
    }
    if let Some(v) = meta_opt_usize(&gguf.metadata, "qwen3vl.attention.head_count_kv") {
        cfg.num_key_value_heads = v;
    }
    if let Some(v) = meta_opt_usize(&gguf.metadata, "qwen3vl.attention.key_length") {
        cfg.head_dim = v;
    } else if let Some(head_dim) = cfg.hidden_size.checked_div(cfg.num_attention_heads) {
        cfg.head_dim = head_dim;
    }
    if let Some(v) = meta_opt_f64(&gguf.metadata, "qwen3vl.attention.layer_norm_rms_epsilon") {
        cfg.rms_norm_eps = v;
    }
    if let Some(v) = meta_opt_f64(&gguf.metadata, "qwen3vl.rope.freq_base") {
        cfg.rope_theta = v;
    }
    if let Some(secs) = meta_opt_usize_vec(&gguf.metadata, "qwen3vl.rope.dimension_sections")
        && secs.len() >= 3
        && secs[0] + secs[1] + secs[2] == cfg.head_dim / 2
    {
        cfg.mrope_section = [secs[0], secs[1], secs[2]];
    }

    if let Some(emb) = gguf.tensors.iter().find(|t| t.name == "token_embd.weight") {
        let shape = emb.mlx_shape();
        if shape.len() == 2 && shape[0] > 0 {
            cfg.vocab_size = shape[0] as usize;
        }
    }

    // Apply special vision token IDs discovered during streaming GGUF scan (or fallback
    // to full `tokenizer.ggml.tokens` metadata if present).
    if let Some(id) = extracted_ids.vision_start {
        cfg.vision_start_token_id = id;
    }
    if let Some(id) = extracted_ids.vision_end {
        cfg.vision_end_token_id = id;
    }
    if let Some(id) = extracted_ids.image_pad {
        cfg.image_token_id = id;
    }
    if let Some(GgufMetaValue::ArrayString(tokens)) = gguf.metadata.get("tokenizer.ggml.tokens") {
        let find_tok = |needle: &str| {
            tokens
                .iter()
                .position(|t| t == needle)
                .and_then(|i| u32::try_from(i).ok())
        };
        if let Some(id) = find_tok("<|vision_start|>") {
            cfg.vision_start_token_id = id;
        }
        if let Some(id) = find_tok("<|vision_end|>") {
            cfg.vision_end_token_id = id;
        }
        if let Some(id) = find_tok("<|image_pad|>") {
            cfg.image_token_id = id;
        }
    }

    Ok(cfg)
}

/// Detect DeepStack visual block indices from `v.deepstack.{idx}.*` tensor names
/// using plain string parsing (sorted and deduplicated).
fn detect_deepstack_indexes_from_tensors(gguf: &GgufFile) -> Vec<usize> {
    let mut idxs = BTreeSet::new();
    for t in &gguf.tensors {
        let Some(rest) = t.name.strip_prefix("v.deepstack.") else {
            continue;
        };
        let Some((idx_str, _)) = rest.split_once('.') else {
            continue;
        };
        if !idx_str.is_empty()
            && idx_str.bytes().all(|b| b.is_ascii_digit())
            && let Ok(idx) = idx_str.parse::<usize>()
        {
            idxs.insert(idx);
        }
    }
    idxs.into_iter().collect()
}

/// Parse vision tower config from `mmproj` GGUF metadata + tensor headers, falling back
/// to Qwen3-VL-8B defaults. Preserves DeepStack indices from `clip.vision.is_deepstack_layers`
/// or `v.deepstack.{idx}.*` tensor names.
fn parse_vision_config_from_gguf(
    gguf: &GgufFile,
    fallback: &Qwen3VlVisionConfig,
) -> Qwen3VlVisionConfig {
    let mut cfg = fallback.clone();
    if let Some(v) = meta_opt_usize(&gguf.metadata, "clip.vision.block_count") {
        cfg.depth = v;
    }
    if let Some(v) = meta_opt_usize(&gguf.metadata, "clip.vision.embedding_length") {
        cfg.hidden_size = v;
    }
    if let Some(v) = meta_opt_usize(&gguf.metadata, "clip.vision.attention.head_count") {
        cfg.num_heads = v;
    }
    if let Some(v) = meta_opt_usize(&gguf.metadata, "clip.vision.feed_forward_length") {
        cfg.intermediate_size = v;
    }
    if let Some(v) = meta_opt_usize(&gguf.metadata, "clip.vision.projection_dim") {
        cfg.out_hidden_size = v;
    }
    if let Some(v) = meta_opt_usize(&gguf.metadata, "clip.vision.patch_size") {
        cfg.patch_size = v;
    }
    if let Some(v) = meta_opt_usize(&gguf.metadata, "clip.vision.spatial_merge_size") {
        cfg.spatial_merge_size = v;
    }
    if let Some(v) = meta_opt_f64(&gguf.metadata, "clip.vision.attention.layer_norm_epsilon") {
        cfg.layer_norm_eps = v;
    }
    if let Some(GgufMetaValue::ArrayF32(mean)) = gguf.metadata.get("clip.vision.image_mean")
        && mean.len() >= 3
    {
        cfg.image_mean = [mean[0], mean[1], mean[2]];
    }
    if let Some(GgufMetaValue::ArrayF32(std)) = gguf.metadata.get("clip.vision.image_std")
        && std.len() >= 3
    {
        cfg.image_std = [std[0], std[1], std[2]];
    }

    // Position embedding count: prefer exact `v.position_embd.weight` shape, else `(image_size / patch_size)^2`.
    if let Some(pos_t) = gguf
        .tensors
        .iter()
        .find(|t| t.name == "v.position_embd.weight")
    {
        let shape = pos_t.mlx_shape();
        if shape.len() == 2 && shape[0] > 0 {
            cfg.num_position_embeddings = shape[0] as usize;
        }
    } else if let Some(img_sz) = meta_opt_usize(&gguf.metadata, "clip.vision.image_size")
        && cfg.patch_size > 0
        && img_sz.is_multiple_of(cfg.patch_size)
    {
        let side = img_sz / cfg.patch_size;
        cfg.num_position_embeddings = side * side;
    }

    // DeepStack indices: read `clip.vision.is_deepstack_layers` boolean array if present,
    // otherwise detect from `v.deepstack.{idx}.*` tensor names.
    if let Some(flags) = gguf
        .metadata
        .get("clip.vision.is_deepstack_layers")
        .and_then(GgufMetaValue::as_bool_array)
    {
        cfg.deepstack_visual_indexes = flags
            .iter()
            .enumerate()
            .filter_map(|(i, &flag)| flag.then_some(i))
            .collect();
    } else {
        cfg.deepstack_visual_indexes = detect_deepstack_indexes_from_tensors(gguf);
    }

    cfg
}

/// Build a single language `LinearProj` (quantized or dense BF16) from tensors already
/// imported in their final layout (`Tiled64` or `RowMajor`) by `read_gguf_fast`.
fn build_lm_linear_proj(
    params: &mut HashMap<String, MxArray>,
    tensor_types: &HashMap<String, GgufTensorType>,
    tiled_gguf_names: &BTreeSet<String>,
    prefix: &str,
    role: &'static str,
) -> Result<LinearProj> {
    let weight_key = format!("{prefix}.weight");
    let ty = tensor_types.get(&weight_key).copied().ok_or_else(|| {
        Error::from_reason(format!(
            "{FAMILY}: missing required LM tensor '{weight_key}'"
        ))
    })?;

    let linear_bias = params.remove(&format!("{prefix}.bias"));

    if let Some(mut plq) = gguf_type_to_plq(ty) {
        if tiled_gguf_names.contains(&weight_key) {
            plq.layout = KQuantLayout::Tiled64;
        }
        if let Some(zero_point) = symmetric_zero_point(ty) {
            let biases_key = format!("{prefix}.biases");
            if !params.contains_key(&biases_key) {
                let scales = params.get(&format!("{prefix}.scales")).ok_or_else(|| {
                    Error::from_reason(format!(
                        "{FAMILY}: quantized tensor '{prefix}' missing '.scales'"
                    ))
                })?;
                let derived = scales.mul_scalar(-f64::from(zero_point))?;
                params.insert(biases_key, derived);
            }
        }

        let mut ql = build_ql(
            params,
            prefix,
            plq,
            QlBuildSpec {
                fp8: QlFp8Policy::Reject { role },
                sym8: QlSym8Policy::Allow,
                tiling: QlTiling::None,
                ..QlBuildSpec::standard(FAMILY)
            },
        )?
        .ok_or_else(|| {
            Error::from_reason(format!(
                "{FAMILY}: failed to build quantized {role} '{prefix}' (type {})",
                ty.name()
            ))
        })?;
        params.remove(&weight_key);
        params.remove(&format!("{prefix}.scales"));
        params.remove(&format!("{prefix}.biases"));

        if ty == GgufTensorType::Q8_0 {
            ql = ql.with_q8_symmetric_128(true);
        }
        if let Some(b) = linear_bias {
            ql.set_bias(Some(b));
        }
        Ok(LinearProj::Quantized(ql))
    } else {
        let w = take_required(params, &weight_key)?;
        Ok(LinearProj::Standard(Linear::from_weights(
            &w,
            linear_bias.as_ref(),
        )?))
    }
}

/// Row-merge two `LinearProj` projections (`Quantized` via `LinearProj::concat_rows_deferred`,
/// or dense `Standard` via lazy axis-0 concatenation), queueing all newly created tensors into
/// `pending_eval` for one batched GPU evaluation.
fn try_concat_two_projs(
    a: &LinearProj,
    b: &LinearProj,
    pending_eval: &mut Vec<MxArray>,
) -> Result<Option<LinearProj>> {
    match (a, b) {
        (LinearProj::Quantized(_), LinearProj::Quantized(_)) => {
            a.concat_rows_deferred(b, pending_eval)
        }
        (LinearProj::Standard(la), LinearProj::Standard(lb)) => {
            let (wa, wb) = (la.weight_ref(), lb.weight_ref());
            let (sa, sb) = (wa.shape()?, wb.shape()?);
            if sa.len() != 2 || sb.len() != 2 || sa[1] != sb[1] || wa.dtype()? != wb.dtype()? {
                return Ok(None);
            }
            let bias = match (la.bias_ref(), lb.bias_ref()) {
                (Some(ba), Some(bb)) => {
                    if ba.dtype()? != bb.dtype()? {
                        return Ok(None);
                    }
                    let b_cat = MxArray::concatenate(ba, bb, 0)?;
                    pending_eval.push(b_cat.clone());
                    Some(b_cat)
                }
                (None, None) => None,
                _ => return Ok(None),
            };
            let w_cat = MxArray::concatenate(wa, wb, 0)?;
            pending_eval.push(w_cat.clone());
            Ok(Some(LinearProj::Standard(Linear::from_weights(
                &w_cat,
                bias.as_ref(),
            )?)))
        }
        _ => Ok(None),
    }
}

/// Row-merge three `LinearProj` projections (LM `q + k + v`) when all three share a
/// compatible quantization mode (or all three are dense BF16).
fn try_concat_three_projs(
    a: &LinearProj,
    b: &LinearProj,
    c: &LinearProj,
    same_quant: bool,
    pending_eval: &mut Vec<MxArray>,
) -> Result<Option<LinearProj>> {
    match (a, b, c) {
        (LinearProj::Quantized(_), LinearProj::Quantized(_), LinearProj::Quantized(_)) => {
            if !same_quant {
                return Ok(None);
            }
            LinearProj::concat_rows_slice(&[a, b, c], pending_eval)
        }
        (LinearProj::Standard(la), LinearProj::Standard(lb), LinearProj::Standard(lc)) => {
            let (wa, wb, wc) = (la.weight_ref(), lb.weight_ref(), lc.weight_ref());
            let (sa, sb, sc) = (wa.shape()?, wb.shape()?, wc.shape()?);
            if sa.len() != 2
                || sb.len() != 2
                || sc.len() != 2
                || sa[1] != sb[1]
                || sb[1] != sc[1]
                || wa.dtype()? != wb.dtype()?
                || wb.dtype()? != wc.dtype()?
            {
                return Ok(None);
            }
            let bias = match (la.bias_ref(), lb.bias_ref(), lc.bias_ref()) {
                (Some(ba), Some(bb), Some(bc)) => {
                    if ba.dtype()? != bb.dtype()? || bb.dtype()? != bc.dtype()? {
                        return Ok(None);
                    }
                    let b_cat = MxArray::concatenate_many(vec![ba, bb, bc], Some(0))?;
                    pending_eval.push(b_cat.clone());
                    Some(b_cat)
                }
                (None, None, None) => None,
                _ => return Ok(None),
            };
            let w_cat = MxArray::concatenate_many(vec![wa, wb, wc], Some(0))?;
            pending_eval.push(w_cat.clone());
            Ok(Some(LinearProj::Standard(Linear::from_weights(
                &w_cat,
                bias.as_ref(),
            )?)))
        }
        _ => Ok(None),
    }
}

/// Build `token_embd` as either packed-quantized (gather-then-dequant to `BFloat16`,
/// never materializing the full `[151936, 4096]` table) or dense `BFloat16`.
fn build_lm_embedding(
    params: &mut HashMap<String, MxArray>,
    tensor_types: &HashMap<String, GgufTensorType>,
    config: &Qwen3VlConfig,
) -> Result<Embedding> {
    let base = "token_embd";
    let weight_key = "token_embd.weight";
    let ty = tensor_types.get(weight_key).copied().ok_or_else(|| {
        Error::from_reason(format!("{FAMILY}: missing required tensor '{weight_key}'"))
    })?;

    let mut emb =
        Embedding::new_uninitialized(config.vocab_size as u32, config.hidden_size as u32)?;

    if let Some(plq) = gguf_type_to_plq(ty) {
        if is_kquant_mode(plq.mode) {
            let kq =
                resolve_kquant_group(params, base, plq.mode, KQuantLayout::RowMajor, 2, FAMILY)?
                    .ok_or_else(|| {
                        Error::from_reason(format!(
                            "{FAMILY}: missing K-quant group for '{base}' (type {})",
                            ty.name()
                        ))
                    })?;
            emb.load_quantized_packed(
                &kq.weight,
                &kq.scales,
                Some(&kq.biases),
                kq.group_size,
                kq.bits,
                kq.mode_str,
            )?;
            emb.set_packed_output_dtype(DType::BFloat16);
        } else {
            let weight = params.get(weight_key).ok_or_else(|| {
                Error::from_reason(format!("{FAMILY}: missing packed weight '{weight_key}'"))
            })?;
            let scales = params.get(&format!("{base}.scales")).ok_or_else(|| {
                Error::from_reason(format!("{FAMILY}: missing scales '{base}.scales'"))
            })?;

            let synthesized_bias = if matches!(ty, GgufTensorType::Q4_0 | GgufTensorType::Q5_0)
                && !params.contains_key(&format!("{base}.biases"))
            {
                let z = symmetric_zero_point(ty).unwrap_or(0);
                Some(scales.mul_scalar(-f64::from(z))?)
            } else {
                None
            };
            let biases_ref = synthesized_bias
                .as_ref()
                .or_else(|| params.get(&format!("{base}.biases")));

            let mode_str = match plq.mode {
                PerLayerMode::Affine => "affine",
                PerLayerMode::Mxfp8 => "mxfp8",
                PerLayerMode::Mxfp4 => "mxfp4",
                PerLayerMode::Nvfp4 => "nvfp4",
                other => {
                    return Err(Error::from_reason(format!(
                        "{FAMILY}: unsupported embedding quantization mode {other:?}"
                    )));
                }
            };
            emb.load_quantized_packed(
                weight,
                scales,
                biases_ref,
                plq.group_size,
                plq.bits,
                mode_str,
            )?;
            emb.set_packed_output_dtype(DType::BFloat16);
        }

        params.remove(weight_key);
        params.remove(&format!("{base}.scales"));
        params.remove(&format!("{base}.biases"));
    } else {
        let w = take_required(params, weight_key)?;
        emb.load_weight(&w)?;
    }

    Ok(emb)
}

/// Validate a llama.cpp `mmproj` GGUF file without allocating or reading tensor payloads.
///
/// Checks file readability, GGUF header + tensor payload bounds (`check_tensor_bounds`),
/// non-split format, CLIP vision projector metadata (`general.architecture == "clip"`,
/// `clip.has_vision_encoder != false`, `clip.projector_type == "qwen3vl_merger"`), and
/// presence of all required ViT + merger + DeepStack tensor descriptors.
pub fn validate_qwen3_vl_mmproj_gguf(mmproj_gguf_path: &Path) -> Result<()> {
    validate_qwen3_vl_mmproj_gguf_inner(mmproj_gguf_path).map_err(|err| {
        Error::new(
            err.status,
            format!(
                "{FAMILY}: vision projector (mmproj) validation failed for {}: {}",
                mmproj_gguf_path.display(),
                err.reason
            ),
        )
    })
}

fn validate_qwen3_vl_mmproj_gguf_inner(mmproj_gguf_path: &Path) -> Result<()> {
    let (_file, meta, mut gguf) = open_and_parse_gguf(mmproj_gguf_path)?;
    check_tensor_bounds(&gguf, meta.len(), mmproj_gguf_path)?;
    reject_split(&gguf, mmproj_gguf_path)?;

    let arch = gguf
        .metadata
        .get("general.architecture")
        .and_then(GgufMetaValue::as_str);
    if arch != Some("clip") {
        return Err(Error::new(
            Status::InvalidArg,
            format!(
                "{FAMILY}: mmproj GGUF '{}' has general.architecture == {:?}, expected \"clip\"",
                mmproj_gguf_path.display(),
                arch
            ),
        ));
    }
    if let Some(GgufMetaValue::Bool(false)) = gguf.metadata.get("clip.has_vision_encoder") {
        return Err(Error::new(
            Status::InvalidArg,
            format!(
                "{FAMILY}: mmproj GGUF '{}' has clip.has_vision_encoder == false",
                mmproj_gguf_path.display()
            ),
        ));
    }
    if let Some(proj) = gguf
        .metadata
        .get("clip.projector_type")
        .and_then(GgufMetaValue::as_str)
        && proj != "qwen3vl_merger"
    {
        return Err(Error::new(
            Status::InvalidArg,
            format!(
                "{FAMILY}: mmproj GGUF '{}' has clip.projector_type == '{proj}', expected 'qwen3vl_merger'",
                mmproj_gguf_path.display()
            ),
        ));
    }

    let cfg = parse_vision_config_from_gguf(&gguf, &Qwen3VlVisionConfig::default());
    gguf.tensors.retain(|t| !t.is_empty_sentinel());
    let present: HashSet<&str> = gguf.tensors.iter().map(|t| t.name.as_str()).collect();

    let require = |name: &str| -> Result<()> {
        if present.contains(name) {
            Ok(())
        } else {
            Err(Error::new(
                Status::InvalidArg,
                format!(
                    "{FAMILY}: mmproj GGUF '{}' is missing required tensor '{name}'",
                    mmproj_gguf_path.display()
                ),
            ))
        }
    };

    require("v.patch_embd.weight")?;
    require("v.position_embd.weight")?;
    for i in 0..cfg.depth {
        let p = format!("v.blk.{i}");
        require(&format!("{p}.ln1.weight"))?;
        require(&format!("{p}.ln2.weight"))?;
        if !present.contains(format!("{p}.attn_qkv.weight").as_str()) {
            require(&format!("{p}.attn_q.weight"))?;
            require(&format!("{p}.attn_k.weight"))?;
            require(&format!("{p}.attn_v.weight"))?;
        }
        require(&format!("{p}.attn_out.weight"))?;
        require(&format!("{p}.ffn_up.weight"))?;
        require(&format!("{p}.ffn_down.weight"))?;
    }
    require("v.post_ln.weight")?;
    require("mm.0.weight")?;
    require("mm.2.weight")?;
    for &ds_idx in &cfg.deepstack_visual_indexes {
        let dp = format!("v.deepstack.{ds_idx}");
        require(&format!("{dp}.norm.weight"))?;
        require(&format!("{dp}.fc1.weight"))?;
        require(&format!("{dp}.fc2.weight"))?;
    }

    Ok(())
}

/// Load `Qwen3VlVisionModel` from a llama.cpp `mmproj` GGUF file (e.g. `mmproj-BF16.gguf`),
/// including DeepStack mergers (`v.deepstack.{idx}.{norm,fc1,fc2}`) and F32 `v.position_embd.weight`.
pub fn load_vision_from_gguf(
    mmproj_gguf_path: &Path,
    fallback_cfg: &Qwen3VlVisionConfig,
) -> Result<Qwen3VlVisionModel> {
    load_vision_from_gguf_inner(mmproj_gguf_path, fallback_cfg).map_err(|err| {
        Error::new(
            err.status,
            format!(
                "{FAMILY}: vision projector (mmproj) load failed for {}: {}",
                mmproj_gguf_path.display(),
                err.reason
            ),
        )
    })
}

fn load_vision_from_gguf_inner(
    mmproj_gguf_path: &Path,
    fallback_cfg: &Qwen3VlVisionConfig,
) -> Result<Qwen3VlVisionModel> {
    let (file, meta, mut gguf) = open_and_parse_gguf(mmproj_gguf_path)?;
    reject_split(&gguf, mmproj_gguf_path)?;
    if let Some(proj) = gguf
        .metadata
        .get("clip.projector_type")
        .and_then(GgufMetaValue::as_str)
        && proj != "qwen3vl_merger"
    {
        return Err(Error::new(
            Status::InvalidArg,
            format!(
                "{FAMILY}: mmproj GGUF '{}' has clip.projector_type == '{proj}', expected 'qwen3vl_merger'",
                mmproj_gguf_path.display()
            ),
        ));
    }

    let cfg = parse_vision_config_from_gguf(&gguf, fallback_cfg);
    gguf.tensors.retain(|t| !t.is_empty_sentinel());
    gguf.tensor_count = gguf.tensors.len() as u64;

    let (mut params, budget) = read_gguf_fast(mmproj_gguf_path, file, meta, gguf, BTreeSet::new())?;

    // Batch-promote all settled CUDA host vision tensors that are already in their
    // final dtype and not replaced by a stack/concat (eliminates ~350+ per-tensor syncs).
    let has_patch_split = params.contains_key("v.patch_embd.weight.1");
    promote_matching_host_params(&mut params, &budget, |name, arr| {
        if has_patch_split && (name == "v.patch_embd.weight" || name == "v.patch_embd.weight.1") {
            return false;
        }
        if name.ends_with(".attn_q.weight")
            || name.ends_with(".attn_k.weight")
            || name.ends_with(".attn_v.weight")
            || name.ends_with(".attn_q.bias")
            || name.ends_with(".attn_k.bias")
            || name.ends_with(".attn_v.bias")
        {
            return false;
        }
        let target = if name == "v.position_embd.weight" {
            DType::Float32
        } else {
            DType::BFloat16
        };
        arr.dtype().ok() == Some(target)
    });

    info!(
        "Loaded {} Qwen3-VL vision tensors from mmproj GGUF '{}' ({}L, h={}, heads={}, out={}, deepstack={:?})",
        params.len(),
        mmproj_gguf_path.display(),
        cfg.depth,
        cfg.hidden_size,
        cfg.num_heads,
        cfg.out_hidden_size,
        cfg.deepstack_visual_indexes,
    );

    let mut pending_eval: Vec<MxArray> = Vec::new();

    // 1. Patch embed:
    // - mmproj-BF16.gguf stores two temporal slices `v.patch_embd.weight` and
    //   `v.patch_embd.weight.1`, each [1152, 3, 16, 16]. Stacking on axis 2 produces
    //   [1152, 3, 2, 16, 16], reshaped to [1152, 1536].
    // - Also handles a single pre-combined 5D [1152, 3, 2, 16, 16] or 2D [1152, 1536] weight.
    let w0 = cast_to_bf16(take_required(&mut params, "v.patch_embd.weight")?)?;
    let patch_weight_2d = if let Some(w1_raw) = params.remove("v.patch_embd.weight.1") {
        let w1 = cast_to_bf16(w1_raw)?;
        let stacked = MxArray::stack(vec![&w0, &w1], Some(2))?;
        let out_dim = stacked.shape_at(0)?;
        let in_dim = cfg.patch_input_dim() as i64;
        stacked.reshape(&[out_dim, in_dim])?
    } else if w0.ndim()? == 5 {
        let out_dim = w0.shape_at(0)?;
        let in_dim = cfg.patch_input_dim() as i64;
        w0.reshape(&[out_dim, in_dim])?
    } else if w0.ndim()? == 2 {
        w0
    } else {
        return Err(Error::from_reason(format!(
            "{FAMILY}: unexpected v.patch_embd.weight shape {:?} (missing v.patch_embd.weight.1?)",
            w0.shape()?.as_ref()
        )));
    };
    let patch_weight_2d = finalize_dense_array(patch_weight_2d, &budget, &mut pending_eval)?;
    let patch_bias = match params.remove("v.patch_embd.bias") {
        Some(b) => Some(finalize_dense_array(
            cast_to_bf16(b)?,
            &budget,
            &mut pending_eval,
        )?),
        None => None,
    };
    let patch_embed = Linear::from_weights(&patch_weight_2d, patch_bias.as_ref())?;

    // 2. Learned 2D position embeddings: keep strictly in Float32 [2304, 1152]!
    let pos_embed = finalize_dense_array(
        cast_to_f32(take_required(&mut params, "v.position_embd.weight")?)?,
        &budget,
        &mut pending_eval,
    )?;

    // 3. 27 ViT blocks (LayerNorm + fused attn_qkv + attn_out + GELU ffn_up/ffn_down).
    let head_dim = cfg.head_dim();
    let mut blocks = Vec::with_capacity(cfg.depth);
    for i in 0..cfg.depth {
        let p = format!("v.blk.{i}");
        let norm1 = load_layer_norm_batched(
            &mut params,
            &format!("{p}.ln1"),
            cfg.layer_norm_eps,
            &budget,
            &mut pending_eval,
        )?;
        let norm2 = load_layer_norm_batched(
            &mut params,
            &format!("{p}.ln2"),
            cfg.layer_norm_eps,
            &budget,
            &mut pending_eval,
        )?;

        let qkv = if params.contains_key(&format!("{p}.attn_qkv.weight")) {
            VisionQkvProj::Fused(load_dense_linear_batched(
                &mut params,
                &format!("{p}.attn_qkv"),
                true,
                &budget,
                &mut pending_eval,
            )?)
        } else {
            let q_w = cast_to_bf16(take_required(&mut params, &format!("{p}.attn_q.weight"))?)?;
            let k_w = cast_to_bf16(take_required(&mut params, &format!("{p}.attn_k.weight"))?)?;
            let v_w = cast_to_bf16(take_required(&mut params, &format!("{p}.attn_v.weight"))?)?;
            let qkv_w = finalize_dense_array(
                MxArray::concatenate_many(vec![&q_w, &k_w, &v_w], Some(0))?,
                &budget,
                &mut pending_eval,
            )?;

            let q_b = cast_to_bf16(take_required(&mut params, &format!("{p}.attn_q.bias"))?)?;
            let k_b = cast_to_bf16(take_required(&mut params, &format!("{p}.attn_k.bias"))?)?;
            let v_b = cast_to_bf16(take_required(&mut params, &format!("{p}.attn_v.bias"))?)?;
            let qkv_b = finalize_dense_array(
                MxArray::concatenate_many(vec![&q_b, &k_b, &v_b], Some(0))?,
                &budget,
                &mut pending_eval,
            )?;

            VisionQkvProj::Fused(Linear::from_weights(&qkv_w, Some(&qkv_b))?)
        };
        let proj = load_dense_linear_batched(
            &mut params,
            &format!("{p}.attn_out"),
            true,
            &budget,
            &mut pending_eval,
        )?;
        let attn = Qwen3VlVisionAttention::new(qkv, proj, cfg.num_heads, head_dim);

        let fc1 = load_dense_linear_batched(
            &mut params,
            &format!("{p}.ffn_up"),
            true,
            &budget,
            &mut pending_eval,
        )?;
        let fc2 = load_dense_linear_batched(
            &mut params,
            &format!("{p}.ffn_down"),
            true,
            &budget,
            &mut pending_eval,
        )?;
        let mlp = Qwen3VlVisionMlp::new(fc1, fc2);

        blocks.push(Qwen3VlVisionBlock {
            norm1,
            attn,
            norm2,
            mlp,
        });
    }

    // 4. Final patch merger (`use_postshuffle_norm = false`): v.post_ln + mm.0 + gelu_exact + mm.2
    let merged_hidden_size = cfg.merged_hidden_size();
    let post_ln = load_layer_norm_batched(
        &mut params,
        "v.post_ln",
        cfg.layer_norm_eps,
        &budget,
        &mut pending_eval,
    )?;
    let mm_0 = load_dense_linear_batched(&mut params, "mm.0", true, &budget, &mut pending_eval)?;
    let mm_2 = load_dense_linear_batched(&mut params, "mm.2", true, &budget, &mut pending_eval)?;
    let merger = Qwen3VlPatchMerger::new(post_ln, mm_0, mm_2, merged_hidden_size, false);

    // 5. DeepStack patch mergers (`use_postshuffle_norm = true`):
    //    `v.deepstack.{idx}.{norm,fc1,fc2}.{weight,bias}`
    let mut deepstack_mergers = Vec::with_capacity(cfg.deepstack_visual_indexes.len());
    for &ds_idx in &cfg.deepstack_visual_indexes {
        let dp = format!("v.deepstack.{ds_idx}");
        let ds_norm = load_layer_norm_batched(
            &mut params,
            &format!("{dp}.norm"),
            cfg.layer_norm_eps,
            &budget,
            &mut pending_eval,
        )?;
        let ds_fc1 = load_dense_linear_batched(
            &mut params,
            &format!("{dp}.fc1"),
            true,
            &budget,
            &mut pending_eval,
        )?;
        let ds_fc2 = load_dense_linear_batched(
            &mut params,
            &format!("{dp}.fc2"),
            true,
            &budget,
            &mut pending_eval,
        )?;
        deepstack_mergers.push(Qwen3VlPatchMerger::new(
            ds_norm,
            ds_fc1,
            ds_fc2,
            merged_hidden_size,
            true,
        ));
    }

    drop(params);
    if !pending_eval.is_empty() {
        let refs: Vec<&MxArray> = pending_eval.iter().collect();
        MxArray::eval_arrays_with_context(&refs, "qwen3_vl vision weights")?;
    }

    Qwen3VlVisionModel::new(
        cfg,
        patch_embed,
        pos_embed,
        blocks,
        merger,
        deepstack_mergers,
    )
}

impl Qwen3VlEncoder {
    /// Load a `Qwen3VlEncoder` directly from a llama.cpp `qwen3vl` LM `.gguf` file and an
    /// optional companion `mmproj` vision `.gguf` file.
    ///
    /// Opens each GGUF file once via `gguf_read::open_file`, parses its header from that
    /// exact handle, and reads tensors from the same handle (no reopen TOCTOU window).
    /// Skips `output.weight` (`lm_head`) BEFORE reading since this encoder only outputs
    /// hidden states.
    pub fn from_gguf(lm_gguf_path: &Path, mmproj_gguf_path: Option<&Path>) -> Result<Self> {
        let (file, meta, mut gguf, extracted_ids) = open_and_parse_lm_gguf(lm_gguf_path)?;
        reject_split(&gguf, lm_gguf_path)?;
        let mut config = parse_lm_config_from_gguf(&gguf, &extracted_ids)?;

        // Filter out lm_head (`output.weight`) and empty sentinel tensors BEFORE reading.
        gguf.tensors
            .retain(|t| t.name != "output.weight" && !t.is_empty_sentinel());
        gguf.tensor_count = gguf.tensors.len() as u64;

        let mut tensor_types: HashMap<String, GgufTensorType> =
            HashMap::with_capacity(gguf.tensors.len());
        let mut tiled_gguf_names: BTreeSet<String> = BTreeSet::new();
        for t in &gguf.tensors {
            tensor_types.insert(t.name.clone(), t.tensor_type);
            if is_lm_tileable_weight_name(&t.name)
                && t.tensor_type.k_quant_format().is_some()
                && let Some(plq) = gguf_type_to_plq(t.tensor_type)
                && should_tile_kquant_for_lm(plq.mode)
            {
                let shape = t.mlx_shape();
                if shape.len() == 2 && kquant_tileable(shape[0], shape[1]) {
                    tiled_gguf_names.insert(t.name.clone());
                }
            }
        }

        let (mut params, budget) =
            read_gguf_fast(lm_gguf_path, file, meta, gguf, tiled_gguf_names.clone())?;

        info!(
            "Loaded {} Qwen3-VL LM tensors ({} tiled K-quants) from GGUF '{}' ({}L, h={}, heads={}/{}, head_dim={}, mrope={:?})",
            tensor_types.len(),
            tiled_gguf_names.len(),
            lm_gguf_path.display(),
            config.num_hidden_layers,
            config.hidden_size,
            config.num_attention_heads,
            config.num_key_value_heads,
            config.head_dim,
            config.mrope_section,
        );

        // Batch-promote all already-BF16 dense LM tensors (norms/biases) in ONE sync
        // before running the single batched GPU cast/bias evaluation pass.
        promote_matching_host_params(&mut params, &budget, |name, arr| {
            tensor_types
                .get(name)
                .is_some_and(|&ty| gguf_type_to_plq(ty).is_none())
                && arr.dtype().ok() == Some(DType::BFloat16)
        });

        // Batch all F32/F16 -> BF16 norm/bias/dense casts and derived symmetric affine
        // `.biases` into a single GPU evaluation pass before building and merging layers.
        let mut pre_eval: Vec<MxArray> = Vec::new();
        for (name, &ty) in &tensor_types {
            if gguf_type_to_plq(ty).is_none() {
                if let Some(arr) = params.remove(name) {
                    let casted = finalize_dense_array(cast_to_bf16(arr)?, &budget, &mut pre_eval)?;
                    params.insert(name.clone(), casted);
                }
            } else if name.starts_with("blk.") && name.ends_with(".weight") {
                if let Some(zero_point) = symmetric_zero_point(ty) {
                    let prefix = name.strip_suffix(".weight").unwrap_or(name);
                    let biases_key = format!("{prefix}.biases");
                    if !params.contains_key(&biases_key)
                        && let Some(scales) = params.get(&format!("{prefix}.scales"))
                    {
                        let derived = scales.mul_scalar(-f64::from(zero_point))?;
                        pre_eval.push(derived.clone());
                        params.insert(biases_key, derived);
                    }
                }
            } else if name == "token_embd.weight"
                && matches!(ty, GgufTensorType::Q4_0 | GgufTensorType::Q5_0)
                && !params.contains_key("token_embd.biases")
                && let Some(scales) = params.get("token_embd.scales")
            {
                let z = symmetric_zero_point(ty).unwrap_or(0);
                let derived = scales.mul_scalar(-f64::from(z))?;
                pre_eval.push(derived.clone());
                params.insert("token_embd.biases".to_string(), derived);
            }
        }
        if !pre_eval.is_empty() {
            let refs: Vec<&MxArray> = pre_eval.iter().collect();
            MxArray::eval_arrays_with_context(&refs, "qwen3_vl lm casts/biases")?;
        }
        drop(pre_eval);

        let embed_tokens = build_lm_embedding(&mut params, &tensor_types, &config)?;
        let norm = match params.remove("output_norm.weight") {
            Some(w) => Some(RMSNorm::from_weight(&w, Some(config.rms_norm_eps))?),
            None => None,
        };

        let mut layers = Vec::with_capacity(config.num_hidden_layers);
        let mut pending_merges: Vec<MxArray> = Vec::new();
        let mut pending_merge_bytes: usize = 0;
        let mut qkv_fused_count = 0usize;
        let mut qk_fused_count = 0usize;
        let mut gate_up_fused_count = 0usize;

        for i in 0..config.num_hidden_layers {
            let merge_start = pending_merges.len();
            let layer = {
                let p = format!("blk.{i}");
                let attn_norm_w = take_required(&mut params, &format!("{p}.attn_norm.weight"))?;
                let input_layernorm =
                    RMSNorm::from_weight(&attn_norm_w, Some(config.rms_norm_eps))?;
                let ffn_norm_w = take_required(&mut params, &format!("{p}.ffn_norm.weight"))?;
                let post_attention_layernorm =
                    RMSNorm::from_weight(&ffn_norm_w, Some(config.rms_norm_eps))?;
                let q_norm_w = take_required(&mut params, &format!("{p}.attn_q_norm.weight"))?;
                let q_norm = RMSNorm::from_weight(&q_norm_w, Some(config.rms_norm_eps))?;
                let k_norm_w = take_required(&mut params, &format!("{p}.attn_k_norm.weight"))?;
                let k_norm = RMSNorm::from_weight(&k_norm_w, Some(config.rms_norm_eps))?;

                let q_proj = build_lm_linear_proj(
                    &mut params,
                    &tensor_types,
                    &tiled_gguf_names,
                    &format!("{p}.attn_q"),
                    "q_proj",
                )?;
                let k_proj = build_lm_linear_proj(
                    &mut params,
                    &tensor_types,
                    &tiled_gguf_names,
                    &format!("{p}.attn_k"),
                    "k_proj",
                )?;
                let v_proj = build_lm_linear_proj(
                    &mut params,
                    &tensor_types,
                    &tiled_gguf_names,
                    &format!("{p}.attn_v"),
                    "v_proj",
                )?;
                let o_proj = build_lm_linear_proj(
                    &mut params,
                    &tensor_types,
                    &tiled_gguf_names,
                    &format!("{p}.attn_output"),
                    "o_proj",
                )?;

                let gate_proj = build_lm_linear_proj(
                    &mut params,
                    &tensor_types,
                    &tiled_gguf_names,
                    &format!("{p}.ffn_gate"),
                    "gate_proj",
                )?;
                let up_proj = build_lm_linear_proj(
                    &mut params,
                    &tensor_types,
                    &tiled_gguf_names,
                    &format!("{p}.ffn_up"),
                    "up_proj",
                )?;
                let down_proj = build_lm_linear_proj(
                    &mut params,
                    &tensor_types,
                    &tiled_gguf_names,
                    &format!("{p}.ffn_down"),
                    "down_proj",
                )?;

                // Prefer 3-way Q+K+V merge when all 3 share compatible quant, else 2-way Q+K merge
                // (fires on all 36 layers of `UD-Q4_K_XL` where Q/K match and V is Q6_K), else Split.
                let q_plq = tensor_types
                    .get(&format!("{p}.attn_q.weight"))
                    .and_then(|&t| gguf_type_to_plq(t));
                let k_plq = tensor_types
                    .get(&format!("{p}.attn_k.weight"))
                    .and_then(|&t| gguf_type_to_plq(t));
                let v_plq = tensor_types
                    .get(&format!("{p}.attn_v.weight"))
                    .and_then(|&t| gguf_type_to_plq(t));

                let qkv_same_quant = match (&q_plq, &k_plq, &v_plq) {
                    (Some(pq), Some(pk), Some(pv)) => {
                        pq.same_quantization(pk) && pk.same_quantization(pv)
                    }
                    _ => false,
                };
                let qk_same_quant = match (&q_plq, &k_plq) {
                    (Some(pq), Some(pk)) => pq.same_quantization(pk),
                    (None, None) => true,
                    _ => false,
                };

                let self_attn = if let Some(qkv_proj) = try_concat_three_projs(
                    &q_proj,
                    &k_proj,
                    &v_proj,
                    qkv_same_quant,
                    &mut pending_merges,
                )? {
                    qkv_fused_count += 1;
                    Qwen3VlAttention::new_fused_qkv(
                        qkv_proj,
                        q_norm,
                        k_norm,
                        o_proj,
                        config.num_attention_heads,
                        config.num_key_value_heads,
                        config.head_dim,
                    )
                } else if qk_same_quant
                    && let Some(qk_proj) =
                        try_concat_two_projs(&q_proj, &k_proj, &mut pending_merges)?
                {
                    qk_fused_count += 1;
                    Qwen3VlAttention::new_fused_qk(
                        qk_proj,
                        v_proj,
                        q_norm,
                        k_norm,
                        o_proj,
                        config.num_attention_heads,
                        config.num_key_value_heads,
                        config.head_dim,
                    )
                } else {
                    Qwen3VlAttention::new(
                        q_proj,
                        k_proj,
                        v_proj,
                        q_norm,
                        k_norm,
                        o_proj,
                        config.num_attention_heads,
                        config.num_key_value_heads,
                        config.head_dim,
                    )
                };

                let mlp = if let Some(gate_up) =
                    try_concat_two_projs(&gate_proj, &up_proj, &mut pending_merges)?
                {
                    gate_up_fused_count += 1;
                    Qwen3VlMlp::new_fused(gate_up, down_proj)
                } else {
                    Qwen3VlMlp::new(gate_proj, up_proj, down_proj)
                };

                Qwen3VlLayer {
                    input_layernorm,
                    self_attn,
                    post_attention_layernorm,
                    mlp,
                }
            };
            layers.push(layer);

            // All unmerged Q/K/V and gate/up bindings for layer `i` are now dropped; flush
            // queued row-merges in bounded ~512 MiB chunks and return freed unmerged buffers
            // to the allocator so peak RAM never spikes by ~1.65× during LM load.
            for arr in &pending_merges[merge_start..] {
                pending_merge_bytes = pending_merge_bytes.saturating_add(arr.nbytes());
            }
            if pending_merge_bytes >= MERGE_EVAL_BATCH_BYTES {
                let refs: Vec<&MxArray> = pending_merges.iter().collect();
                MxArray::eval_arrays_with_context(&refs, "qwen3_vl lm merged weights")?;
                pending_merges.clear();
                pending_merge_bytes = 0;
                crate::array::clear_cache();
            }
        }
        drop(params);

        info!(
            "Qwen3-VL LM projection merges: {qkv_fused_count} QKV-fused, {qk_fused_count} QK-fused, {gate_up_fused_count}/{} gate+up-fused",
            config.num_hidden_layers
        );

        let had_merges = qkv_fused_count + qk_fused_count + gate_up_fused_count > 0;
        if !pending_merges.is_empty() {
            let refs: Vec<&MxArray> = pending_merges.iter().collect();
            MxArray::eval_arrays_with_context(&refs, "qwen3_vl lm merged weights")?;
            pending_merges.clear();
        }
        if had_merges {
            crate::array::memory::synchronize_checked("qwen3_vl lm merged weights")?;
            crate::array::clear_cache();
        }

        let vision = match mmproj_gguf_path {
            Some(mmproj_path) => {
                let v = load_vision_from_gguf(mmproj_path, &config.vision_config)?;
                config.vision_config = v.config().clone();
                Some(v)
            }
            None => None,
        };

        Ok(Self::new(config, embed_tokens, layers, norm, vision))
    }
}
