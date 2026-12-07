/// GGUF Binary Format Parser and Converter
///
/// Reads GGUF model files and converts tensors to MLX SafeTensors format.
/// Supports:
///   * BF16/F16/F32 unquantized tensors, copied through;
///   * Q4_1 and Q5_1, repacked into MLX affine quantization — it stores a real
///     per-block minimum, so it keeps its `.biases` companion;
///   * Q4_0/Q8_0, symmetric (`w = d * (q - Z)`): the bias is `-Z * scale`
///     everywhere, so it is not written — `symmetric_zero_point` goes in
///     `config.json` and the loader rebuilds it;
///   * Q6_K/Q4_K/Q5_K, repacked into MLX's LSB-first bitstream with the ggml
///     sub-scales in `.scales`/`.biases`, behind `import_k_quants`
///     (`--gguf-kquant`); see `crate::utils::gguf_kquant`. `.biases` holds
///     ggml's `d`, a SCALE, not an additive bias. With the flag off, Gemma4's
///     Q6_K token embedding keeps the older dequantize-to-BF16 fallback.
///
/// Reference: https://github.com/ggml-org/ggml/blob/master/docs/gguf.md
use std::collections::{HashMap, HashSet};
use std::fs::{self, OpenOptions};
use std::io::{BufReader, Read, Seek, SeekFrom};
#[cfg(unix)]
use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};

use napi::bindgen_prelude::*;
use napi_derive::napi;
use sha2::{Digest, Sha256};
use tracing::{debug, info, warn};

use crate::array::{DType, MxArray};
use crate::engine::checkpoint_source::GGUF_SOURCE_FILE;
use crate::models::quant_dispatch::{
    KQUANT_LAYOUT_KEY, KQuantLayout, SYMMETRIC_ZERO_POINT_KEY, kquant_tile_rows, kquant_tileable,
};
use crate::quant::prism_hadamard::PrismHadamardConfig;
use crate::utils::gguf_kquant::{KQuantArrays, KQuantFormat, KQuantRepacker, KQuantScales};
use crate::utils::safetensors::save_safetensors;

// ── GGUF Constants ──────────────────────────────────────────────────────────

pub(super) const GGUF_MAGIC: u32 = 0x46554747; // "GGUF" in little-endian
pub(super) const GGUF_VERSION_3: u32 = 3;
pub(super) const GGUF_DEFAULT_ALIGNMENT: u64 = 32;

pub(super) const GGUF_RUNTIME_ASSET_FILES: &[&str] = &[
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
    "merges.txt",
    "special_tokens_map.json",
    "added_tokens.json",
    "chat_template.jinja",
    "generation_config.json",
    "preprocessor_config.json",
    "video_preprocessor_config.json",
    "processor_config.json",
    "viterbi_calibration.json",
];

// ── GGUF Tensor Types ───────────────────────────────────────────────────────

#[derive(Debug, Clone, Copy, PartialEq)]
#[repr(u32)]
pub enum GgufTensorType {
    F32 = 0,
    F16 = 1,
    Q4_0 = 2,
    Q4_1 = 3,
    Q5_0 = 6,
    Q5_1 = 7,
    Q8_0 = 8,
    Q2K = 10,
    Q3K = 11,
    Q4K = 12,
    Q5K = 13,
    Q6K = 14,
    IQ2XXS = 16,
    IQ2XS = 17,
    IQ3XXS = 18,
    IQ1S = 19,
    IQ4NL = 20,
    IQ3S = 21,
    IQ2S = 22,
    IQ4XS = 23,
    IQ1M = 29,
    BF16 = 30,
    MXFP4 = 39,
    /// GGML `GGML_TYPE_NVFP4 = 40`: 64 E2M1 codes under 4 uint8 UE4M3 scales
    /// (one per 16-element sub-block; `block_nvfp4`, 36 bytes).
    NVFP4 = 40,
    /// llama.cpp PR #30817 `GGML_TYPE_MXFP8 = 43`: 32 E4M3 codes under one
    /// E8M0 scale (`block_mxfp8`, 33 bytes). Gather-only: no whole-tensor load.
    MXFP8 = 43,
    PQ2_0 = 142,
}

impl GgufTensorType {
    fn from_u32(v: u32) -> Option<Self> {
        match v {
            0 => Some(Self::F32),
            1 => Some(Self::F16),
            2 => Some(Self::Q4_0),
            3 => Some(Self::Q4_1),
            6 => Some(Self::Q5_0),
            7 => Some(Self::Q5_1),
            8 => Some(Self::Q8_0),
            10 => Some(Self::Q2K),
            11 => Some(Self::Q3K),
            12 => Some(Self::Q4K),
            13 => Some(Self::Q5K),
            14 => Some(Self::Q6K),
            16 => Some(Self::IQ2XXS),
            17 => Some(Self::IQ2XS),
            18 => Some(Self::IQ3XXS),
            19 => Some(Self::IQ1S),
            20 => Some(Self::IQ4NL),
            21 => Some(Self::IQ3S),
            22 => Some(Self::IQ2S),
            23 => Some(Self::IQ4XS),
            29 => Some(Self::IQ1M),
            30 => Some(Self::BF16),
            39 => Some(Self::MXFP4),
            40 => Some(Self::NVFP4),
            43 => Some(Self::MXFP8),
            142 => Some(Self::PQ2_0),
            _ => None,
        }
    }

    /// Bytes per element for non-quantized types, bytes per block for quantized
    /// ones. The K-quant sizes are `block_q4_K` / `block_q5_K` / `block_q6_K`
    /// from `crates/mlx-core/vendor/ggml/ggml_kquant_ref.h:41-73`, which the
    /// vendored C static-asserts against ggml's own structs.
    pub fn type_size(&self) -> usize {
        match self {
            Self::F32 => 4,
            Self::F16 | Self::BF16 => 2,
            Self::Q4_0 => 18, // block size: 2 byte scale + 16 bytes (32 x 4-bit)
            Self::Q4_1 => 20, // 2 byte scale + 2 byte bias + 16 bytes
            // f16 scale + 4 bytes of high bits + 16 nibble bytes.
            Self::Q5_0 => 22,
            // f16 scale + f16 bias + 4 bytes of high bits + 16 nibble bytes.
            Self::Q5_1 => 24,
            Self::Q8_0 => 34, // 2 byte scale + 32 bytes
            // One E8M0 shared exponent + 16 bytes of E2M1 nibbles.
            Self::MXFP4 => 17,
            // Four UE4M3 scales (one per 16 values) + 32 bytes of E2M1 nibbles.
            Self::NVFP4 => 36,
            // One E8M0 scale byte + 32 E4M3 code bytes.
            Self::MXFP8 => 33,
            // 16 (sc, min) nibble pairs + 64 bytes of 2-bit codes + f16 d +
            // f16 dmin for 256 values.
            Self::Q2K => 84,
            Self::Q3K | Self::IQ3S => 110,
            // f16 d + f16 dmin + 12 packed 6-bit (sub-scale, min) pairs +
            // 128 nibble bytes for 256 values.
            Self::Q4K => 144,
            // Q4_K plus a 32-byte plane holding each value's fifth bit.
            Self::Q5K => 176,
            // 128 low-nibble bytes + 64 high-two-bit bytes + 16 signed
            // sub-scales + one f16 super-scale for 256 values.
            Self::Q6K => 210,
            Self::IQ4NL => 18,
            Self::IQ4XS => 136,
            // The grid formats (ggml-common.h:378-437): f16 d + the grid
            // index / sign / scale words for 256 values (IQ1_M hides d in
            // its scale words).
            Self::IQ2XXS => 66,
            Self::IQ2XS => 74,
            Self::IQ2S => 82,
            Self::IQ3XXS => 98,
            Self::IQ1S => 50,
            Self::IQ1M => 56,
            Self::PQ2_0 => 34,
        }
    }

    /// Number of elements per block; 1 for the scalar types.
    ///
    /// Deliberately exhaustive — no `_` arm. `data_size()` divides the element
    /// count by this before multiplying by `type_size()`, so a type that fell
    /// through to 1 would take the non-quantized branch, oversize its tensor by
    /// a factor of `block_size`, and shift every later tensor offset in the file
    /// with no error raised anywhere.
    pub fn block_size(&self) -> usize {
        match self {
            Self::F32 | Self::F16 | Self::BF16 => 1,
            Self::Q4_0 | Self::Q4_1 | Self::Q5_0 | Self::Q5_1 | Self::Q8_0 | Self::MXFP4 => 32,
            Self::IQ4NL | Self::MXFP8 => 32,
            Self::NVFP4 => 64,
            Self::PQ2_0 => 128,
            Self::Q2K
            | Self::Q3K
            | Self::Q4K
            | Self::Q5K
            | Self::Q6K
            | Self::IQ3S
            | Self::IQ4XS
            | Self::IQ2XXS
            | Self::IQ2XS
            | Self::IQ2S
            | Self::IQ3XXS
            | Self::IQ1S
            | Self::IQ1M => 256,
        }
    }

    /// Whether the payload is stored as fixed-size blocks. Derived from
    /// `block_size()` so a type cannot answer this and its byte count
    /// inconsistently.
    fn is_quantized(&self) -> bool {
        self.block_size() > 1
    }

    /// Whether `load_quantized_tensor` can repack the blocks into MLX's affine
    /// `(weight, scales, biases)` triplet. False for the K-quants: their
    /// per-16/32-value sub-scales need the K-quant array contract in
    /// `crate::utils::gguf_kquant`, not affine's one f16 scale per block.
    pub(crate) fn is_mlx_affine_quantized(&self) -> bool {
        matches!(
            self,
            Self::Q4_0 | Self::Q4_1 | Self::Q5_0 | Self::Q5_1 | Self::Q8_0 | Self::PQ2_0
        )
    }

    /// Whether the blocks repack into MLX's native `mxfp4` pair
    /// (`weight`, uint8 E8M0 `scales`, no biases): ggml's MXFP4 is the OCP
    /// MX block MLX already decodes, only with its nibbles interleaved.
    pub(crate) fn is_mlx_mxfp4_quantized(&self) -> bool {
        matches!(self, Self::MXFP4)
    }

    /// Whether the blocks repack into MLX's native `nvfp4` pair
    /// (`weight`, uint8 E4M3 `scales`, group_size 16, no biases): ggml's
    /// `block_nvfp4` stores 4x 16-element sub-blocks with split-half nibbles
    /// and UE4M3 scales whose values match MLX `nvfp4` 1:1.
    pub(crate) fn is_mlx_nvfp4_quantized(&self) -> bool {
        matches!(self, Self::NVFP4)
    }

    /// Whether the blocks repack into MLX's native `mxfp8` pair
    /// (`weight`, uint8 E8M0 `scales`, group_size 32, no biases): ggml's
    /// `block_mxfp8` (33 bytes / 32 elements: `[u8 e (E8M0 bias 127), u8 qs[32]]`)
    /// matches MLX `mxfp8` bit-for-bit.
    pub(crate) fn is_mlx_mxfp8_quantized(&self) -> bool {
        matches!(self, Self::MXFP8)
    }

    /// The repacker format for the ggml K-quants, `None` for everything else.
    ///
    /// Deliberately exhaustive for the same reason as `block_size()`: a K-quant
    /// added here but forgotten in `load_gguf_tensors` would be handed to the
    /// affine or the dense reader and decode to garbage.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn k_quant_format(&self) -> Option<KQuantFormat> {
        self.k_quant_format_inner()
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn k_quant_format(&self) -> Option<KQuantFormat> {
        self.k_quant_format_inner()
    }

    fn k_quant_format_inner(&self) -> Option<KQuantFormat> {
        match self {
            Self::Q2K => Some(KQuantFormat::Q2K),
            Self::Q4K => Some(KQuantFormat::Q4K),
            Self::Q5K => Some(KQuantFormat::Q5K),
            Self::Q6K => Some(KQuantFormat::Q6K),
            Self::Q3K => Some(KQuantFormat::Q3K),
            Self::IQ4NL => Some(KQuantFormat::IQ4NL),
            Self::IQ3S => Some(KQuantFormat::IQ3S),
            Self::IQ4XS => Some(KQuantFormat::IQ4XS),
            Self::IQ2XXS => Some(KQuantFormat::IQ2XXS),
            Self::IQ2XS => Some(KQuantFormat::IQ2XS),
            Self::IQ2S => Some(KQuantFormat::IQ2S),
            Self::IQ3XXS => Some(KQuantFormat::IQ3XXS),
            Self::IQ1S => Some(KQuantFormat::IQ1S),
            Self::IQ1M => Some(KQuantFormat::IQ1M),
            Self::F32
            | Self::F16
            | Self::BF16
            | Self::Q4_0
            | Self::Q4_1
            | Self::Q5_0
            | Self::Q5_1
            | Self::Q8_0
            | Self::MXFP4
            | Self::NVFP4
            | Self::MXFP8
            | Self::PQ2_0 => None,
        }
    }

    /// Every type `from_u32` recognizes, for the header rejection message.
    const ALL: [Self; 26] = [
        Self::F32,
        Self::F16,
        Self::Q4_0,
        Self::Q4_1,
        Self::Q5_0,
        Self::Q5_1,
        Self::Q8_0,
        Self::Q2K,
        Self::Q3K,
        Self::Q4K,
        Self::Q5K,
        Self::Q6K,
        Self::IQ2XXS,
        Self::IQ2XS,
        Self::IQ3XXS,
        Self::IQ1S,
        Self::IQ4NL,
        Self::IQ3S,
        Self::IQ2S,
        Self::IQ4XS,
        Self::IQ1M,
        Self::BF16,
        Self::MXFP4,
        Self::NVFP4,
        Self::MXFP8,
        Self::PQ2_0,
    ];

    /// `"F32(0), F16(1), ..."`: the recognized types, from `ALL`, so the
    /// rejection message cannot fall behind `from_u32`.
    fn recognized_list() -> String {
        Self::ALL
            .iter()
            .map(|t| format!("{}({})", t.name(), *t as u32))
            .collect::<Vec<_>>()
            .join(", ")
    }

    pub(crate) fn name(&self) -> &'static str {
        match self {
            Self::F32 => "F32",
            Self::F16 => "F16",
            Self::Q4_0 => "Q4_0",
            Self::Q4_1 => "Q4_1",
            Self::Q5_0 => "Q5_0",
            Self::Q5_1 => "Q5_1",
            Self::Q8_0 => "Q8_0",
            Self::Q2K => "Q2_K",
            Self::Q3K => "Q3_K",
            Self::Q4K => "Q4_K",
            Self::Q5K => "Q5_K",
            Self::Q6K => "Q6_K",
            Self::IQ4NL => "IQ4_NL",
            Self::IQ3S => "IQ3_S",
            Self::IQ4XS => "IQ4_XS",
            Self::IQ2XXS => "IQ2_XXS",
            Self::IQ2XS => "IQ2_XS",
            Self::IQ2S => "IQ2_S",
            Self::IQ3XXS => "IQ3_XXS",
            Self::IQ1S => "IQ1_S",
            Self::IQ1M => "IQ1_M",
            Self::BF16 => "BF16",
            Self::MXFP4 => "MXFP4",
            Self::NVFP4 => "NVFP4",
            Self::MXFP8 => "MXFP8",
            Self::PQ2_0 => "PQ2_0",
        }
    }
}

// ── GGUF Metadata Value Types ───────────────────────────────────────────────

#[derive(Debug, Clone, Copy)]
#[repr(u32)]
pub(super) enum GgufValueType {
    Uint8 = 0,
    Int8 = 1,
    Uint16 = 2,
    Int16 = 3,
    Uint32 = 4,
    Int32 = 5,
    Float32 = 6,
    Bool = 7,
    String = 8,
    Array = 9,
    Uint64 = 10,
    Int64 = 11,
    Float64 = 12,
}

impl GgufValueType {
    fn from_u32(v: u32) -> Option<Self> {
        match v {
            0 => Some(Self::Uint8),
            1 => Some(Self::Int8),
            2 => Some(Self::Uint16),
            3 => Some(Self::Int16),
            4 => Some(Self::Uint32),
            5 => Some(Self::Int32),
            6 => Some(Self::Float32),
            7 => Some(Self::Bool),
            8 => Some(Self::String),
            9 => Some(Self::Array),
            10 => Some(Self::Uint64),
            11 => Some(Self::Int64),
            12 => Some(Self::Float64),
            _ => None,
        }
    }
}

// ── Metadata Value ──────────────────────────────────────────────────────────

#[derive(Debug, Clone)]
pub enum GgufMetaValue {
    Uint8(u8),
    Int8(i8),
    Uint16(u16),
    Int16(i16),
    Uint32(u32),
    Int32(i32),
    Float32(f32),
    Bool(bool),
    String(String),
    Uint64(u64),
    Int64(i64),
    Float64(f64),
    ArrayU32(Vec<u32>),
    ArrayI32(Vec<i32>),
    ArrayU64(Vec<u64>),
    ArrayI64(Vec<i64>),
    ArrayF32(Vec<f32>),
    ArrayBool(Vec<bool>),
    ArrayString(Vec<String>),
}

impl GgufMetaValue {
    pub fn as_u32(&self) -> Option<u32> {
        match self {
            Self::Uint8(v) => Some(u32::from(*v)),
            Self::Uint16(v) => Some(u32::from(*v)),
            Self::Uint32(v) => Some(*v),
            Self::Int32(v) => u32::try_from(*v).ok(),
            Self::Uint64(v) => u32::try_from(*v).ok(),
            Self::Int64(v) => u32::try_from(*v).ok(),
            _ => None,
        }
    }

    pub fn as_u64(&self) -> Option<u64> {
        match self {
            Self::Uint8(v) => Some(u64::from(*v)),
            Self::Uint16(v) => Some(u64::from(*v)),
            Self::Uint64(v) => Some(*v),
            Self::Int64(v) => Some(*v as u64),
            Self::Uint32(v) => Some(*v as u64),
            Self::Int32(v) => Some(*v as u64),
            _ => None,
        }
    }

    /// Checked conversion of non-negative integer metadata values to `u64`.
    /// Rejects negative signed integers (`Int8`/`Int16`/`Int32`/`Int64`) and
    /// non-integer variants instead of wrapping them into large unsigned values.
    pub(crate) fn as_checked_u64(&self) -> Option<u64> {
        match self {
            Self::Uint8(v) => Some(u64::from(*v)),
            Self::Int8(v) => u64::try_from(*v).ok(),
            Self::Uint16(v) => Some(u64::from(*v)),
            Self::Int16(v) => u64::try_from(*v).ok(),
            Self::Uint32(v) => Some(u64::from(*v)),
            Self::Int32(v) => u64::try_from(*v).ok(),
            Self::Uint64(v) => Some(*v),
            Self::Int64(v) => u64::try_from(*v).ok(),
            _ => None,
        }
    }

    pub fn as_f32(&self) -> Option<f32> {
        match self {
            Self::Float32(v) => Some(*v),
            Self::Float64(v) => Some(*v as f32),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(s) => Some(s.as_str()),
            _ => None,
        }
    }

    pub fn as_bool_array(&self) -> Option<&[bool]> {
        match self {
            Self::ArrayBool(v) => Some(v.as_slice()),
            _ => None,
        }
    }
}

// ── Tensor Info ─────────────────────────────────────────────────────────────

#[derive(Debug, Clone)]
pub struct GgufTensorInfo {
    pub name: String,
    pub n_dims: u32,
    /// Dimensions in GGUF order (reversed from MLX/row-major)
    pub dims: Vec<u64>,
    pub tensor_type: GgufTensorType,
    pub offset: u64,
}

impl GgufTensorInfo {
    /// Get shape in MLX order (reversed from GGUF)
    pub fn mlx_shape(&self) -> Vec<i64> {
        self.dims.iter().rev().map(|&d| d as i64).collect()
    }

    /// Total number of elements
    ///
    /// `dims` come straight off the GGUF header, so the product is checked: a
    /// hostile descriptor that overflows u64 is an `Err`, not a panic or a
    /// silently wrapped count.
    pub fn num_elements(&self) -> Result<u64> {
        self.dims
            .iter()
            .try_fold(1u64, |acc, &d| acc.checked_mul(d))
            .map(|n| n.max(1))
            .ok_or_else(|| {
                Error::from_reason(format!(
                    "GGUF tensor '{}' dimensions {:?} overflow a u64 element count",
                    self.name, self.dims
                ))
            })
    }

    /// Size in bytes of the raw tensor data
    ///
    /// Checked for the same reason as [`Self::num_elements`]: the element count
    /// is header-supplied and `* type_size` can overflow u64 on its own.
    pub fn data_size(&self) -> Result<u64> {
        let n = self.num_elements()?;
        let type_size = self.tensor_type.type_size() as u64;
        let total = if self.tensor_type.is_quantized() {
            let block_size = self.tensor_type.block_size() as u64;
            let n_blocks = n / block_size;
            n_blocks.checked_mul(type_size)
        } else {
            n.checked_mul(type_size)
        };
        total.ok_or_else(|| {
            Error::from_reason(format!(
                "GGUF tensor '{}' data size overflows u64",
                self.name
            ))
        })
    }
}

// ── GGUF File ───────────────────────────────────────────────────────────────

#[derive(Debug)]
pub struct GgufFile {
    pub version: u32,
    pub tensor_count: u64,
    pub metadata: HashMap<String, GgufMetaValue>,
    pub tensors: Vec<GgufTensorInfo>,
    pub alignment: u64,
    /// Byte offset where tensor data begins
    pub data_offset: u64,
}

// ── Binary Reader Helpers ───────────────────────────────────────────────────

fn read_u8(r: &mut impl Read) -> std::io::Result<u8> {
    let mut buf = [0u8; 1];
    r.read_exact(&mut buf)?;
    Ok(buf[0])
}

fn read_i8(r: &mut impl Read) -> std::io::Result<i8> {
    Ok(read_u8(r)? as i8)
}

fn read_u16(r: &mut impl Read) -> std::io::Result<u16> {
    let mut buf = [0u8; 2];
    r.read_exact(&mut buf)?;
    Ok(u16::from_le_bytes(buf))
}

fn read_i16(r: &mut impl Read) -> std::io::Result<i16> {
    let mut buf = [0u8; 2];
    r.read_exact(&mut buf)?;
    Ok(i16::from_le_bytes(buf))
}

fn read_u32(r: &mut impl Read) -> std::io::Result<u32> {
    let mut buf = [0u8; 4];
    r.read_exact(&mut buf)?;
    Ok(u32::from_le_bytes(buf))
}

fn read_i32(r: &mut impl Read) -> std::io::Result<i32> {
    let mut buf = [0u8; 4];
    r.read_exact(&mut buf)?;
    Ok(i32::from_le_bytes(buf))
}

fn read_u64(r: &mut impl Read) -> std::io::Result<u64> {
    let mut buf = [0u8; 8];
    r.read_exact(&mut buf)?;
    Ok(u64::from_le_bytes(buf))
}

fn read_i64(r: &mut impl Read) -> std::io::Result<i64> {
    let mut buf = [0u8; 8];
    r.read_exact(&mut buf)?;
    Ok(i64::from_le_bytes(buf))
}

fn read_f32(r: &mut impl Read) -> std::io::Result<f32> {
    let mut buf = [0u8; 4];
    r.read_exact(&mut buf)?;
    Ok(f32::from_le_bytes(buf))
}

fn read_f64(r: &mut impl Read) -> std::io::Result<f64> {
    let mut buf = [0u8; 8];
    r.read_exact(&mut buf)?;
    Ok(f64::from_le_bytes(buf))
}

/// Maximum allocation size for a single string/array read (256 MB).
/// Prevents OOM from crafted GGUF files with huge length fields.
const MAX_GGUF_ALLOC: usize = 256 * 1024 * 1024;

fn read_string(r: &mut impl Read) -> std::io::Result<String> {
    let len = read_u64(r)? as usize;
    if len > MAX_GGUF_ALLOC {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!("GGUF string length {len} exceeds maximum ({MAX_GGUF_ALLOC})"),
        ));
    }
    let mut buf = vec![0u8; len];
    r.read_exact(&mut buf)?;
    String::from_utf8(buf).map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))
}

fn read_bool(r: &mut impl Read) -> std::io::Result<bool> {
    Ok(read_u8(r)? != 0)
}

// ── Metadata Value Reader ───────────────────────────────────────────────────

fn read_meta_value(r: &mut impl Read, vtype: GgufValueType) -> std::io::Result<GgufMetaValue> {
    match vtype {
        GgufValueType::Uint8 => Ok(GgufMetaValue::Uint8(read_u8(r)?)),
        GgufValueType::Int8 => Ok(GgufMetaValue::Int8(read_i8(r)?)),
        GgufValueType::Uint16 => Ok(GgufMetaValue::Uint16(read_u16(r)?)),
        GgufValueType::Int16 => Ok(GgufMetaValue::Int16(read_i16(r)?)),
        GgufValueType::Uint32 => Ok(GgufMetaValue::Uint32(read_u32(r)?)),
        GgufValueType::Int32 => Ok(GgufMetaValue::Int32(read_i32(r)?)),
        GgufValueType::Float32 => Ok(GgufMetaValue::Float32(read_f32(r)?)),
        GgufValueType::Bool => Ok(GgufMetaValue::Bool(read_bool(r)?)),
        GgufValueType::String => Ok(GgufMetaValue::String(read_string(r)?)),
        GgufValueType::Uint64 => Ok(GgufMetaValue::Uint64(read_u64(r)?)),
        GgufValueType::Int64 => Ok(GgufMetaValue::Int64(read_i64(r)?)),
        GgufValueType::Float64 => Ok(GgufMetaValue::Float64(read_f64(r)?)),
        GgufValueType::Array => read_meta_array(r),
    }
}

fn read_meta_array(r: &mut impl Read) -> std::io::Result<GgufMetaValue> {
    let elem_type = read_u32(r)?;
    let len = read_u64(r)? as usize;
    if len > MAX_GGUF_ALLOC {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!("GGUF array length {len} exceeds maximum ({MAX_GGUF_ALLOC})"),
        ));
    }

    let elem_vtype = GgufValueType::from_u32(elem_type).ok_or_else(|| {
        std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!("Unknown GGUF array element type: {elem_type}"),
        )
    })?;

    match elem_vtype {
        GgufValueType::Uint32 => {
            let mut v = Vec::with_capacity(len);
            for _ in 0..len {
                v.push(read_u32(r)?);
            }
            Ok(GgufMetaValue::ArrayU32(v))
        }
        GgufValueType::Int32 => {
            let mut v = Vec::with_capacity(len);
            for _ in 0..len {
                v.push(read_i32(r)?);
            }
            Ok(GgufMetaValue::ArrayI32(v))
        }
        GgufValueType::Uint64 => {
            let mut v = Vec::with_capacity(len);
            for _ in 0..len {
                v.push(read_u64(r)?);
            }
            Ok(GgufMetaValue::ArrayU64(v))
        }
        GgufValueType::Int64 => {
            let mut v = Vec::with_capacity(len);
            for _ in 0..len {
                v.push(read_i64(r)?);
            }
            Ok(GgufMetaValue::ArrayI64(v))
        }
        GgufValueType::Float32 => {
            let mut v = Vec::with_capacity(len);
            for _ in 0..len {
                v.push(read_f32(r)?);
            }
            Ok(GgufMetaValue::ArrayF32(v))
        }
        GgufValueType::Bool => {
            let mut v = Vec::with_capacity(len);
            for _ in 0..len {
                v.push(read_bool(r)?);
            }
            Ok(GgufMetaValue::ArrayBool(v))
        }
        GgufValueType::String => {
            let mut v = Vec::with_capacity(len);
            for _ in 0..len {
                v.push(read_string(r)?);
            }
            Ok(GgufMetaValue::ArrayString(v))
        }
        _ => {
            // Skip unsupported array types
            for _ in 0..len {
                read_meta_value(r, elem_vtype)?;
            }
            Ok(GgufMetaValue::ArrayU32(Vec::new()))
        }
    }
}

// ── GGUF Parser ─────────────────────────────────────────────────────────────

pub fn parse_gguf<P: AsRef<Path>>(path: P) -> Result<GgufFile> {
    let path = path.as_ref();
    let file = fs::File::open(path)
        .map_err(|e| Error::from_reason(format!("Failed to open GGUF file: {e}")))?;
    parse_gguf_reader(BufReader::new(file))
}

/// The header through the metadata: version, tensor count, metadata (Splash
/// `GgufFile::parse` key pass: at most 16384 tensors and keys, no key twice).
fn parse_gguf_metadata(
    mut reader: &mut impl Read,
) -> Result<(u32, u64, HashMap<String, GgufMetaValue>)> {
    // Read header
    let magic = read_u32(&mut reader)
        .map_err(|e| Error::from_reason(format!("Failed to read GGUF magic: {e}")))?;
    if magic != GGUF_MAGIC {
        return Err(Error::from_reason(format!(
            "Not a GGUF file (magic: 0x{magic:08X}, expected: 0x{GGUF_MAGIC:08X})"
        )));
    }

    let version = read_u32(&mut reader)
        .map_err(|e| Error::from_reason(format!("Failed to read GGUF version: {e}")))?;
    if version < GGUF_VERSION_3 {
        return Err(Error::from_reason(format!(
            "Unsupported GGUF version {version} (only v3+ supported)"
        )));
    }

    let tensor_count = read_u64(&mut reader)
        .map_err(|e| Error::from_reason(format!("Failed to read tensor count: {e}")))?;
    let metadata_kv_count = read_u64(&mut reader)
        .map_err(|e| Error::from_reason(format!("Failed to read metadata count: {e}")))?;
    if tensor_count > GGUF_MAX_HEADER_COUNT || metadata_kv_count > GGUF_MAX_HEADER_COUNT {
        return Err(Error::from_reason(format!(
            "implausible GGUF header counts: {tensor_count} tensors, {metadata_kv_count} keys"
        )));
    }

    // Read metadata
    let mut metadata = HashMap::new();
    for _ in 0..metadata_kv_count {
        let key = read_string(&mut reader)
            .map_err(|e| Error::from_reason(format!("Failed to read metadata key: {e}")))?;
        let vtype_u32 = read_u32(&mut reader)
            .map_err(|e| Error::from_reason(format!("Failed to read metadata value type: {e}")))?;
        let vtype = GgufValueType::from_u32(vtype_u32).ok_or_else(|| {
            Error::from_reason(format!("Unknown GGUF metadata value type: {vtype_u32}"))
        })?;
        let value = read_meta_value(&mut reader, vtype).map_err(|e| {
            Error::from_reason(format!("Failed to read metadata value for '{key}': {e}"))
        })?;
        if metadata.contains_key(&key) {
            return Err(Error::from_reason(format!(
                "duplicate GGUF metadata key: {key}"
            )));
        }
        metadata.insert(key, value);
    }
    Ok((version, tensor_count, metadata))
}

/// [`parse_gguf`] over an already opened reader (e.g. an `F_NOCACHE` file).
pub fn parse_gguf_reader(mut reader: impl Read + Seek) -> Result<GgufFile> {
    let (version, tensor_count, metadata) = parse_gguf_metadata(&mut reader)?;
    // Splash `GgufFile::parse`: a power of two of at most 64 KiB.
    let alignment = match metadata.get("general.alignment") {
        None => GGUF_DEFAULT_ALIGNMENT,
        Some(value) => value
            .as_u64()
            .filter(|a| a.is_power_of_two() && *a <= 65536)
            .ok_or_else(|| Error::from_reason("invalid GGUF alignment"))?,
    };

    // Read tensor info descriptors
    let mut tensors = Vec::with_capacity(tensor_count as usize);
    let mut names = HashSet::new();
    for _ in 0..tensor_count {
        let name = read_string(&mut reader)
            .map_err(|e| Error::from_reason(format!("Failed to read tensor name: {e}")))?;
        let n_dims = read_u32(&mut reader)
            .map_err(|e| Error::from_reason(format!("Failed to read tensor n_dims: {e}")))?;
        if n_dims == 0 || n_dims > 4 {
            return Err(Error::from_reason(format!(
                "invalid tensor rank for {name}"
            )));
        }
        let mut dims = Vec::with_capacity(n_dims as usize);
        for _ in 0..n_dims {
            let dim = read_u64(&mut reader)
                .map_err(|e| Error::from_reason(format!("Failed to read tensor dim: {e}")))?;
            if dim == 0 {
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
        let type_u32 = read_u32(&mut reader)
            .map_err(|e| Error::from_reason(format!("Failed to read tensor type: {e}")))?;
        let tensor_type = GgufTensorType::from_u32(type_u32);
        let offset = read_u64(&mut reader)
            .map_err(|e| Error::from_reason(format!("Failed to read tensor offset: {e}")))?;
        if !offset.is_multiple_of(alignment) {
            return Err(Error::from_reason(format!(
                "tensor data is misaligned: {name}"
            )));
        }

        let tensor_type = match tensor_type {
            Some(t) => t,
            // Q8_K (type 15) is ggml's dot-product activation format; only
            // Unsloth's `UD-Q8_K_XL` files store weights in it, its f32 block
            // scale does not fit the f16 K-quant contract, and Splash refuses
            // it too. Choose another variant.
            None if type_u32 == 15 => {
                return Err(Error::from_reason(format!(
                    "Tensor '{name}' is stored as GGUF Q8_K, which this GGUF loader cannot load \
                     (f32 block scales; Splash refuses it as well). Choose another quant variant, \
                     e.g. UD-Q6_K_XL or Q8_0."
                )));
            }
            None => {
                return Err(Error::from_reason(format!(
                    "Tensor '{}' has unsupported GGUF type {} — only {} are recognized. \
                     Other K-quant and IQ formats require dequantization before conversion.",
                    name,
                    type_u32,
                    GgufTensorType::recognized_list()
                )));
            }
        };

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

    // Compute data offset: current position aligned to alignment boundary
    let current_pos = reader
        .stream_position()
        .map_err(|e| Error::from_reason(format!("Failed to get stream position: {e}")))?;
    // A part of no tensors may end at its header (Splash `GgufFile::parse`):
    // its data section is empty and the padding before it is not written.
    let ends_at_header = tensors.is_empty()
        && reader
            .seek(SeekFrom::End(0))
            .map_err(|e| Error::from_reason(format!("Failed to seek GGUF end: {e}")))?
            == current_pos;
    let data_offset = if ends_at_header {
        current_pos
    } else {
        align_offset(current_pos, alignment)
    };

    Ok(GgufFile {
        version,
        tensor_count,
        metadata,
        tensors,
        alignment,
        data_offset,
    })
}

/// Read the architecture declared by a GGUF header without loading any tensor
/// payloads. This is the model-family detection seam for standalone GGUF files
/// that intentionally do not ship a sibling `config.json`.
#[napi]
pub fn gguf_architecture(input_path: String) -> Result<String> {
    let gguf = parse_gguf(&input_path)?;
    let architecture = gguf
        .metadata
        .get("general.architecture")
        .and_then(GgufMetaValue::as_str)
        .filter(|value| !value.is_empty())
        .ok_or_else(|| {
            Error::from_reason(format!(
                "GGUF file '{}' does not declare a non-empty general.architecture",
                input_path
            ))
        })?;
    Ok(architecture.to_string())
}

/// Splash `model-check` over header-only copies (`inspectSourceConfiguration`):
/// the target GGUF of `dir` (Splash `findTargetGgufs`), every part's header
/// rules and the split rules, then for qwen35 / qwen35moe the import plan every
/// load runs (unread tensors, stop ids, every header guard). A family that
/// reads one GGUF file refuses a split; an architecture no mlx-node loader
/// reads is not judged.
#[napi]
pub fn check_gguf_headers(dir: String) -> Result<()> {
    use super::gguf_source::{
        find_target_ggufs_allowing_missing_last, merge_split_headers, reject_split,
    };
    let dir = Path::new(&dir);
    let (parts, missing_last) = find_target_ggufs_allowing_missing_last(dir)?;
    let named = |e: Error| {
        Error::from_reason(format!(
            "'{}': {}",
            parts[0].file_name().unwrap_or_default().to_string_lossy(),
            e.reason
        ))
    };
    let (_, _, metadata) = fs::File::open(&parts[0])
        .map_err(|e| Error::from_reason(format!("Failed to open GGUF file: {e}")))
        .and_then(|file| parse_gguf_metadata(&mut BufReader::new(file)))
        .map_err(named)?;
    let architecture = metadata
        .get("general.architecture")
        .and_then(GgufMetaValue::as_str)
        .unwrap_or_default()
        .to_string();
    let first_split_count = metadata
        .get("split.count")
        .and_then(GgufMetaValue::as_checked_u64)
        .unwrap_or(1);
    if architecture != "qwen4exp" && (missing_last || (parts.len() == 1 && first_split_count > 1)) {
        let headers = parts
            .iter()
            .map(parse_gguf)
            .collect::<Result<Vec<_>>>()
            .map_err(named)?;
        merge_split_headers(
            &parts
                .iter()
                .map(PathBuf::as_path)
                .zip(&headers)
                .collect::<Vec<_>>(),
        )
        .map_err(named)?;
        return Err(named(Error::from_reason(format!(
            "GGUF '{}' is missing the final part of its split set",
            parts[0].display()
        ))));
    }
    let family = match architecture.as_str() {
        "qwen3" => None,
        "qwen35" => Some(NativeGgufFamily::Qwen35),
        "qwen35moe" => Some(NativeGgufFamily::Qwen35Moe),
        "qwen3moe" => Some(NativeGgufFamily::Qwen3Moe),
        "gemma4" | "clef" | "muse-glimmer" | "qwen4exp" | "deepseek41" => None,
        _ => return Ok(()),
    };
    let headers = parts
        .iter()
        .map(parse_gguf)
        .collect::<Result<Vec<_>>>()
        .map_err(named)?;
    if family.is_none() && matches!(architecture.as_str(), "gemma4" | "clef" | "muse-glimmer") {
        return reject_split(&headers[0], &parts[0]).map_err(named);
    }
    if architecture == "qwen4exp" {
        let split_count = headers[0]
            .metadata
            .get("split.count")
            .and_then(GgufMetaValue::as_checked_u64)
            .unwrap_or(1);
        let first_split_no_ok = match headers[0].metadata.get("split.no") {
            None => true,
            Some(v) => v.as_checked_u64() == Some(0),
        };
        if missing_last
            && (2..=1024).contains(&split_count)
            && first_split_no_ok
            && parts.len() as u64 + 1 == split_count
        {
            for (place, (path, header)) in parts.iter().zip(&headers).enumerate().skip(1) {
                let Some(number) = header
                    .metadata
                    .get("split.no")
                    .and_then(GgufMetaValue::as_checked_u64)
                else {
                    return Err(named(Error::from_reason(format!(
                        "GGUF '{}': missing or invalid split.no",
                        path.display()
                    ))));
                };
                if number != place as u64 {
                    return Err(named(Error::from_reason(format!(
                        "GGUF split file '{}' is out of order",
                        path.display()
                    ))));
                }
                let Some(part_count) = header
                    .metadata
                    .get("split.count")
                    .and_then(GgufMetaValue::as_checked_u64)
                else {
                    return Err(named(Error::from_reason(format!(
                        "GGUF '{}': missing or invalid split.count",
                        path.display()
                    ))));
                };
                if part_count != split_count {
                    return Err(named(Error::from_reason(format!(
                        "GGUF '{}': split.count ({part_count}) does not match part 1 ({split_count})",
                        path.display()
                    ))));
                }
            }
            if let Some((engram_path, engram_header)) =
                discover_qwen4_engram_sidecar(&parts[0], &headers[0], false).map_err(named)?
            {
                let total_tensors: u64 = headers
                    .iter()
                    .map(|h| h.tensors.len() as u64)
                    .sum::<u64>()
                    .saturating_add(1);
                if let Some(expected_total) = headers[0]
                    .metadata
                    .get("split.tensors.count")
                    .and_then(GgufMetaValue::as_u64)
                    && expected_total != total_tensors
                {
                    return Err(named(Error::from_reason(format!(
                        "GGUF '{}': split files plus engram sidecar '{}' hold {total_tensors} tensors \
                         instead of split.tensors.count ({expected_total})",
                        parts[0].display(),
                        engram_path.display()
                    ))));
                }
                let mut seen = HashSet::new();
                for header in headers.iter().chain(std::iter::once(&engram_header)) {
                    for tensor in &header.tensors {
                        if !seen.insert(tensor.name.as_str()) {
                            return Err(named(Error::from_reason(format!(
                                "duplicate GGUF tensor: {}",
                                tensor.name
                            ))));
                        }
                    }
                }
                return Ok(());
            }
        }
    }
    let mut merged = merge_split_headers(
        &parts
            .iter()
            .map(PathBuf::as_path)
            .zip(&headers)
            .collect::<Vec<_>>(),
    )
    .map_err(named)?;
    if missing_last {
        return Err(named(Error::from_reason(format!(
            "GGUF '{}' is missing the final part of its split set",
            parts[0].display()
        ))));
    }
    let family = if architecture == "qwen3" {
        is_qwen3_dense_main_gguf(&merged).then_some(NativeGgufFamily::Qwen3)
    } else {
        family
    };
    let Some(family) = family else {
        return Ok(());
    };
    super::gguf_plan::annotate_gguf_header(&mut merged);
    family
        .check_main_header(&merged, &parts[0])
        .map_err(named)?;
    crate::engine::checkpoint_source::native_import_plans(family, (&parts[0], &merged), None)
        .map_err(named)?;
    Ok(())
}

/// Splash `GgufFile::parse`: at most this many tensors and metadata keys in
/// one GGUF file.
const GGUF_MAX_HEADER_COUNT: u64 = 16384;

/// Maximum decoder block count accepted when validating/synthesizing GGUF
/// headers (bounds per-layer metadata allocations such as `mlp_only_layers`
/// and per-layer weight validation loops).
pub(crate) const GGUF_MAX_BLOCK_COUNT: u64 = 4096;

fn align_offset(offset: u64, alignment: u64) -> u64 {
    let remainder = offset % alignment;
    if remainder == 0 {
        offset
    } else {
        offset + (alignment - remainder)
    }
}

// ── Tensor Loading ──────────────────────────────────────────────────────────

/// Load a single unquantized tensor from the GGUF file
fn load_unquantized_tensor(
    reader: &mut (impl Read + Seek),
    gguf: &GgufFile,
    tensor: &GgufTensorInfo,
) -> Result<MxArray> {
    let abs_offset = gguf.data_offset + tensor.offset;
    reader.seek(SeekFrom::Start(abs_offset)).map_err(|e| {
        Error::from_reason(format!("Failed to seek to tensor '{}': {e}", tensor.name))
    })?;

    let n_bytes = usize::try_from(tensor.data_size()?).map_err(|_| {
        Error::from_reason(format!(
            "GGUF tensor '{}' data size exceeds usize",
            tensor.name
        ))
    })?;
    let mut buf: Vec<u8> = Vec::new();
    buf.try_reserve_exact(n_bytes).map_err(|e| {
        Error::from_reason(format!(
            "Failed to allocate {} bytes for tensor '{}': {e}",
            n_bytes, tensor.name
        ))
    })?;
    buf.resize(n_bytes, 0);
    reader
        .read_exact(&mut buf)
        .map_err(|e| Error::from_reason(format!("Failed to read tensor '{}': {e}", tensor.name)))?;

    let shape = tensor.mlx_shape();

    match tensor.tensor_type {
        GgufTensorType::F32 => {
            let data: Vec<f32> = buf
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .collect();
            MxArray::from_float32(&data, &shape)
        }
        GgufTensorType::F16 => {
            let data: Vec<u16> = buf
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| u16::from_le_bytes(*c))
                .collect();
            MxArray::from_float16(&data, &shape)
        }
        GgufTensorType::BF16 => {
            let data: Vec<u16> = buf
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| u16::from_le_bytes(*c))
                .collect();
            MxArray::from_bfloat16(&data, &shape)
        }
        _ => Err(Error::from_reason(format!(
            "Unexpected tensor type {} in load_unquantized_tensor",
            tensor.tensor_type.name()
        ))),
    }
}

/// Dequantize a GGUF Q6_K tensor to dense BF16.
///
/// Q6_K stores 256 values in 210 bytes: 128 bytes of low nibbles, 64 bytes of
/// high two-bit planes, 16 signed i8 sub-scales (one per 16 values), and one
/// f16 super-scale. This is intentionally a quality-preserving fallback for the
/// Gemma4 token embedding until mlx-node has native Q6_K gather/tied-head
/// kernels. Streaming one block at a time avoids retaining the additional
/// ~788 MiB packed source alongside the ~1.88 GiB BF16 destination.
fn load_q6k_tensor_bf16(
    reader: &mut (impl Read + Seek),
    gguf: &GgufFile,
    tensor: &GgufTensorInfo,
) -> Result<MxArray> {
    const QK_K: usize = 256;
    const BLOCK_BYTES: usize = 210;
    const QL_BYTES: usize = 128;
    const QH_OFFSET: usize = 128;
    const SCALES_OFFSET: usize = 192;
    const D_OFFSET: usize = 208;

    let shape = tensor.mlx_shape();
    let last_dim = shape.last().copied().unwrap_or(0);
    if last_dim <= 0 || !(last_dim as usize).is_multiple_of(QK_K) {
        return Err(Error::from_reason(format!(
            "Q6_K tensor '{}' has last dimension {last_dim}; expected a positive multiple of {QK_K}",
            tensor.name
        )));
    }
    let num_elements = usize::try_from(tensor.num_elements()?).map_err(|_| {
        Error::from_reason(format!(
            "Q6_K tensor '{}' element count exceeds usize",
            tensor.name
        ))
    })?;
    if !num_elements.is_multiple_of(QK_K) {
        return Err(Error::from_reason(format!(
            "Q6_K tensor '{}' has {num_elements} elements; expected a multiple of {QK_K}",
            tensor.name
        )));
    }

    let abs_offset = gguf.data_offset + tensor.offset;
    reader.seek(SeekFrom::Start(abs_offset)).map_err(|e| {
        Error::from_reason(format!(
            "Failed to seek to Q6_K tensor '{}': {e}",
            tensor.name
        ))
    })?;

    let mut values = Vec::<u16>::new();
    values.try_reserve_exact(num_elements).map_err(|e| {
        Error::from_reason(format!(
            "Failed to allocate BF16 destination for Q6_K tensor '{}': {e}",
            tensor.name
        ))
    })?;
    let mut block = [0u8; BLOCK_BYTES];
    for block_idx in 0..(num_elements / QK_K) {
        reader.read_exact(&mut block).map_err(|e| {
            Error::from_reason(format!(
                "Failed to read Q6_K block {block_idx} from tensor '{}': {e}",
                tensor.name
            ))
        })?;

        let d = half::f16::from_bits(u16::from_le_bytes([block[D_OFFSET], block[D_OFFSET + 1]]))
            .to_f32();

        for value_idx in 0..QK_K {
            // The low nibbles are arranged as two 64-byte planes. Within each
            // plane the low/high nibble halves are themselves split into two
            // 32-value groups. The high two bits use four bit-planes per
            // 128-value half. This matches ggml/gguf's canonical Q6_K layout.
            let group32 = value_idx / 32;
            let lane = value_idx % 32;
            let group_in_half = group32 % 4;
            let ql_index = (group32 / 4) * 64 + (group_in_half % 2) * 32 + lane;
            debug_assert!(ql_index < QL_BYTES);
            let ql_shift = (group_in_half / 2) * 4;
            let low = (block[ql_index] >> ql_shift) & 0x0f;

            let qh_index = QH_OFFSET + (group32 / 4) * 32 + lane;
            let qh_shift = group_in_half * 2;
            let high = (block[qh_index] >> qh_shift) & 0x03;

            let q = i32::from(low | (high << 4)) - 32;
            let sub_scale = f32::from(block[SCALES_OFFSET + value_idx / 16] as i8);
            let value = d * sub_scale * q as f32;
            values.push(half::bf16::from_f32(value).to_bits());
        }
    }

    MxArray::from_bfloat16(&values, &shape)
}

/// The zero point a symmetric ggml block format subtracts from every code.
///
/// ggml stores Q4_0 as `w = d * (q - 8)` and Q8_0 as `w = d * (q - 128)` after
/// the sign-bit flip this importer applies: one f16 scale per 32 weights and no
/// stored offset at all. MLX's affine format is `w = scale * q + bias`, so the
/// repack used to materialize `bias = -Z * scale` — an array whose every entry
/// is a function of the scale beside it, costing 0.5 bpw (681 MB on
/// Gemma-4-12B-QAT) and pushing the import above the GGUF it came from.
///
/// Returning `Some(Z)` here means the tensor's `.biases` companion is left off
/// disk and reconstructed at load by
/// [`expand_symmetric_affine_biases`](crate::engine::persistence::expand_symmetric_affine_biases).
/// `None` means the format stores a real, independently chosen offset (Q4_1's
/// per-block minimum) that no scale can reproduce.
pub fn symmetric_zero_point(ty: GgufTensorType) -> Option<i32> {
    match ty {
        GgufTensorType::Q4_0 => Some(8),
        // Q5_0 is `d * (q - 16)`: Q5_1's container without the minimum.
        GgufTensorType::Q5_0 => Some(16),
        GgufTensorType::Q8_0 => Some(128),
        // Q5_1 stores a real per-block minimum beside its scale, like Q4_1.
        // MXFP4 has no offset at all (an E2M1 code under a shared exponent).
        GgufTensorType::Q5_1
        | GgufTensorType::Q4_1
        | GgufTensorType::MXFP4
        | GgufTensorType::NVFP4
        | GgufTensorType::MXFP8
        | GgufTensorType::PQ2_0
        | GgufTensorType::F32
        | GgufTensorType::F16
        | GgufTensorType::BF16
        | GgufTensorType::Q2K
        | GgufTensorType::Q4K
        | GgufTensorType::Q5K
        | GgufTensorType::Q6K
        | GgufTensorType::Q3K
        | GgufTensorType::IQ4NL
        | GgufTensorType::IQ4XS
        | GgufTensorType::IQ3S
        | GgufTensorType::IQ2XXS
        | GgufTensorType::IQ2XS
        | GgufTensorType::IQ2S
        | GgufTensorType::IQ3XXS
        | GgufTensorType::IQ1S
        | GgufTensorType::IQ1M => None,
    }
}

/// The `.biases` entry the pre-symmetric importer wrote for a symmetric block.
///
/// Kept as the reference the parity gate compares the load-time reconstruction
/// against, so the historical bytes stay reproducible after the writer stopped
/// emitting them.
pub fn derived_symmetric_bias_bits(scale_bits: u16, zero_point: i32) -> u16 {
    let scale = half::f16::from_bits(scale_bits).to_f32();
    half::f16::from_f32(-(zero_point as f32) * scale).to_bits()
}

/// Pack 32 codes of `bits` width into `words` as MLX's LSB-first stream: bit
/// `b` of code `i` lands at absolute bit `i * bits + b`. `words` must hold
/// exactly `32 * bits / 32 == bits` words.
fn pack_block_codes_lsb_first(codes: &[u32; 32], bits: u32, words: &mut [u32]) {
    debug_assert_eq!(
        words.len(),
        bits as usize,
        "a 32-code block is `bits` words"
    );
    words.fill(0);
    let mut acc: u64 = 0;
    let mut pending: u32 = 0;
    let mut word = 0usize;
    for &code in codes {
        acc |= u64::from(code) << pending;
        pending += bits;
        while pending >= 32 {
            words[word] = acc as u32;
            acc >>= 32;
            pending -= 32;
            word += 1;
        }
    }
    debug_assert_eq!(pending, 0);
    debug_assert_eq!(word, words.len());
}

/// The 32 codes of a ggml `block_q5_0` / `block_q5_1` payload: value `j`
/// (0..16) is the LOW nibble of `qs[j]` plus bit `j` of `qh`, value `j + 16`
/// the HIGH nibble plus bit `j + 16` (`dequantize_row_q5_0`: `xh_0 = ((qh >> j)
/// << 4) & 0x10`, `xh_1 = (qh >> (j + 12)) & 0x10`).
fn q5_block_codes(qh: u32, qs: &[u8]) -> [u32; 32] {
    let mut codes = [0u32; 32];
    for j in 0..16 {
        codes[j] = u32::from(qs[j] & 0x0F) | (((qh >> j) & 1) << 4);
        codes[j + 16] = u32::from(qs[j] >> 4) | (((qh >> (j + 16)) & 1) << 4);
    }
    codes
}

/// Repack one ggml `block_q5_0` (22 bytes: f16 `d`, u32 `qh`, 16 nibble
/// bytes) into its five LSB-first 5-bit words; returns the raw `d` bits. The
/// value is `d * (q - 16)`, so the group is MLX affine at 5 bits with the
/// symmetric zero point 16 and no stored `.biases` (see
/// [`symmetric_zero_point`]).
pub fn q5_0_repack_block(block: &[u8], words: &mut [u32; 5]) -> u16 {
    let d = u16::from_le_bytes([block[0], block[1]]);
    let qh = u32::from_le_bytes([block[2], block[3], block[4], block[5]]);
    let codes = q5_block_codes(qh, &block[6..22]);
    pack_block_codes_lsb_first(&codes, 5, words);
    d
}

/// Repack one ggml `block_mxfp4` (17 bytes: u8 E8M0 `e`, 16 nibble bytes)
/// into its four LSB-first 4-bit words; returns `e`, which becomes the uint8
/// `.scales` entry of MLX's native `mxfp4` mode. ggml stores value `j`
/// (0..16) in the LOW nibble of `qs[j]` and value `j + 16` in the HIGH nibble
/// (`dequantize_row_mxfp4`); MLX reads the 32 codes in order, so the two
/// halves are un-interleaved here. The codes themselves are the same E2M1
/// index both sides decode through the same 16-entry table (ggml's
/// `kvalues_mxfp4` is MLX's `FP4_LUT` doubled, against a half-weight E8M0).
pub fn mxfp4_repack_block(block: &[u8], words: &mut [u32; 4]) -> u8 {
    let e = block[0];
    let qs = &block[1..17];
    let mut codes = [0u32; 32];
    for j in 0..16 {
        codes[j] = u32::from(qs[j] & 0x0F);
        codes[j + 16] = u32::from(qs[j] >> 4);
    }
    pack_block_codes_lsb_first(&codes, 4, words);
    e
}

/// Repack one ggml `block_nvfp4` (36 bytes: `d[4]` UE4M3 scales + `qs[32]`
/// split-half E2M1 nibbles for 64 values = 4 sub-blocks of 16) into eight
/// LSB-first 4-bit words and four uint8 scales for MLX's native `nvfp4` mode
/// (`group_size=16`, `bits=4`, no biases).
pub fn nvfp4_repack_block(block: &[u8], words: &mut [u32; 8], scales: &mut [u8; 4]) {
    scales.copy_from_slice(&block[0..4]);
    let qs = &block[4..36];
    for s in 0..4 {
        let sub = &qs[s * 8..(s + 1) * 8];
        let mut lo_word = 0u32;
        let mut hi_word = 0u32;
        for (j, &byte) in sub.iter().enumerate() {
            lo_word |= u32::from(byte & 0x0F) << (j * 4);
            hi_word |= u32::from(byte >> 4) << (j * 4);
        }
        words[s * 2] = lo_word;
        words[s * 2 + 1] = hi_word;
    }
}

/// `ggml_e8m0_to_fp32` (ggml-impl.h:439): `2^(x - 127)`, 0 is the subnormal
/// `2^-127`; 0xFF gives +inf (callers that treat it as NaN check first).
pub fn e8m0_to_f32(x: u8) -> f32 {
    f32::from_bits(if x == 0 {
        0x0040_0000
    } else {
        u32::from(x) << 23
    })
}

/// `ggml_e4m3_to_fp32` (llama.cpp PR #30817 ggml-impl.h): E4M3 fn, bias 7, no
/// inf, 0x7F / 0xFF are NaN. Every value is a small integer times a normal
/// power of two, so the products are exact.
pub fn e4m3_to_f32(x: u8) -> f32 {
    let exp = i32::from((x >> 3) & 0xF);
    let man = (x & 0x7) as f32;
    let pow2 = |k: i32| f32::from_bits(((k + 127) as u32) << 23);
    let v = if exp == 0xF && x & 0x7 == 0x7 {
        f32::NAN
    } else if exp == 0 {
        man * pow2(-9)
    } else {
        (8.0 + man) * pow2(exp - 10)
    };
    if x & 0x80 != 0 { -v } else { v }
}

/// `dequantize_row_mxfp8` (llama.cpp PR #30817 ggml-quants.c): decode whole
/// 33-byte MXFP8 blocks (E8M0 scale, 32 E4M3 codes) into `out`, 32 values per
/// block. A scale byte of 0xFF decodes the block to NaN.
pub fn decode_mxfp8_rows(blocks: &[u8], out: &mut [f32]) -> Result<()> {
    const BLOCK: usize = 33;
    if !blocks.len().is_multiple_of(BLOCK) || out.len() != blocks.len() / BLOCK * 32 {
        return Err(Error::from_reason(format!(
            "MXFP8 decode: {} bytes are not whole blocks for {} values",
            blocks.len(),
            out.len()
        )));
    }
    for (b, y) in blocks
        .as_chunks::<BLOCK>()
        .0
        .iter()
        .zip(out.as_chunks_mut::<32>().0)
    {
        let d = if b[0] == 0xFF {
            f32::NAN
        } else {
            e8m0_to_f32(b[0])
        };
        for (&q, o) in b[1..].iter().zip(y) {
            *o = e4m3_to_f32(q) * d;
        }
    }
    Ok(())
}

/// Load a quantized tensor (Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, MXFP4) into its MLX
/// companions.
///
/// Q4_1 and Q5_1 yield the `(weight, scales, biases)` triplet its stored per-block
/// minimum requires. Q4_0, Q5_0 and Q8_0 yield `(weight, scales)` only: their
/// offset is the constant `-Z * scale`, so it is reconstructed at load instead
/// of stored (see [`symmetric_zero_point`]). MXFP4 yields `(weight, uint8
/// scales)` for MLX's native `mxfp4` mode, which has no offset at all.
#[cfg_attr(not(test), deny(clippy::unwrap_used, clippy::expect_used))]
/// True for the gather-only 202 GB DeepSeek-V4.1 MXFP8 engram table, which must
/// never be loaded or imported as a whole tensor.
pub(crate) fn is_gather_only_mxfp8(tensor: &GgufTensorInfo) -> bool {
    tensor.tensor_type == GgufTensorType::MXFP8 && tensor.name == "per_layer_token_embd.weight"
}

/// Repack one 33-byte ggml `block_mxfp8` (`[u8 e (E8M0 bias 127), u8 qs[32]]`)
/// into MLX `mxfp8` layout: 8 little-endian `u32` words (32 sequential OCP FP8
/// E4M3FN bytes) and the verbatim E8M0 scale byte.
pub(crate) fn mxfp8_repack_block(block: &[u8], words: &mut [u32; 8]) -> u8 {
    for (j, word) in words.iter_mut().enumerate() {
        let off = 1 + j * 4;
        *word = u32::from_le_bytes([block[off], block[off + 1], block[off + 2], block[off + 3]]);
    }
    block[0]
}

pub(super) fn load_quantized_tensor(
    reader: &mut (impl Read + Seek),
    gguf: &GgufFile,
    tensor: &GgufTensorInfo,
) -> Result<Vec<(String, MxArray)>> {
    let shape = tensor.mlx_shape();
    let num_elements = usize::try_from(tensor.num_elements()?).map_err(|_| {
        Error::from_reason(format!(
            "Quantized tensor '{}' element count exceeds usize",
            tensor.name
        ))
    })?;
    let block_size = tensor.tensor_type.block_size();
    let n_blocks = num_elements / block_size;

    // Words one 32-value block occupies. 4- and 8-bit codes divide a word
    // evenly; Q5_1's 5-bit codes do not (8 codes span 40 bits), so its block is
    // 5 whole words — the same LSB-first bitstream MLX's own writer produces,
    // which is why the codes cross over unchanged.
    let words_per_block: usize = match tensor.tensor_type {
        GgufTensorType::Q4_0 | GgufTensorType::Q4_1 | GgufTensorType::MXFP4 => 4, // 32 x 4-bit
        GgufTensorType::Q5_0 | GgufTensorType::Q5_1 => 5, // 32 x 5-bit = 160 bits
        GgufTensorType::Q8_0 | GgufTensorType::MXFP8 => 8, // 32 x 8-bit = 256 bits
        GgufTensorType::NVFP4 => 8,                       // 64 x 4-bit = 256 bits
        GgufTensorType::PQ2_0 => 8,
        other => {
            return Err(Error::from_reason(format!(
                "Tensor '{}' has type {} which is not an MLX affine block format",
                tensor.name,
                other.name()
            )));
        }
    };
    let scales_per_block: usize = if tensor.tensor_type.is_mlx_nvfp4_quantized() {
        4
    } else {
        1
    };

    // Weight shape: the innermost dimension shrinks to its packed word count.
    let (&last, leading_dims) = shape.split_last().ok_or_else(|| {
        Error::from_reason(format!(
            "Quantized tensor '{}' must have at least one dimension",
            tensor.name
        ))
    })?;
    if last <= 0 || last % block_size as i64 != 0 {
        return Err(Error::from_reason(format!(
            "Quantized tensor '{}' last dimension {last} must be a positive multiple of block size {block_size}",
            tensor.name
        )));
    }
    let mut w_shape = leading_dims.to_vec();
    w_shape.push(last / block_size as i64 * words_per_block as i64);

    // Scales/biases shape: last dim divided by block_size * scales_per_block
    let mut sb_shape = leading_dims.to_vec();
    sb_shape.push(last / block_size as i64 * scales_per_block as i64);

    let w_elements: usize = w_shape
        .iter()
        .try_fold(1usize, |acc, &d| {
            usize::try_from(d).ok().and_then(|d| acc.checked_mul(d))
        })
        .ok_or_else(|| {
            Error::from_reason(format!(
                "Quantized tensor '{}' packed weight shape {w_shape:?} overflows usize",
                tensor.name
            ))
        })?;
    let sb_elements: usize = sb_shape
        .iter()
        .try_fold(1usize, |acc, &d| {
            usize::try_from(d).ok().and_then(|d| acc.checked_mul(d))
        })
        .ok_or_else(|| {
            Error::from_reason(format!(
                "Quantized tensor '{}' scales/biases shape {sb_shape:?} overflows usize",
                tensor.name
            ))
        })?;

    // Header-derived sizes: reserve fallibly so a hostile header is an Err,
    // not an allocation abort.
    let mut weights_packed: Vec<u32> = Vec::new();
    weights_packed.try_reserve_exact(w_elements).map_err(|e| {
        Error::from_reason(format!(
            "Failed to allocate packed weights for tensor '{}': {e}",
            tensor.name
        ))
    })?;
    weights_packed.resize(w_elements, 0);
    let mut scales: Vec<u16> = Vec::new(); // f16
    scales.try_reserve_exact(sb_elements).map_err(|e| {
        Error::from_reason(format!(
            "Failed to allocate scales for tensor '{}': {e}",
            tensor.name
        ))
    })?;
    scales.resize(sb_elements, 0);
    // Only the asymmetric format fills this; the symmetric ones reconstruct
    // their offset from the scale at load and never allocate the array.
    let mut biases: Vec<u16> = Vec::new(); // f16
    // MXFP4 only: the per-block E8M0 exponent, MLX's uint8 `mxfp4` scale.
    let mut e8m0_scales: Vec<u8> = Vec::new();

    let abs_offset = gguf.data_offset + tensor.offset;
    reader.seek(SeekFrom::Start(abs_offset)).map_err(|e| {
        Error::from_reason(format!("Failed to seek to tensor '{}': {e}", tensor.name))
    })?;

    let data_size = usize::try_from(tensor.data_size()?).map_err(|_| {
        Error::from_reason(format!(
            "Quantized tensor '{}' data size exceeds usize",
            tensor.name
        ))
    })?;
    let mut raw: Vec<u8> = Vec::new();
    raw.try_reserve_exact(data_size).map_err(|e| {
        Error::from_reason(format!(
            "Failed to allocate {data_size} bytes for tensor '{}': {e}",
            tensor.name
        ))
    })?;
    raw.resize(data_size, 0);
    reader
        .read_exact(&mut raw)
        .map_err(|e| Error::from_reason(format!("Failed to read tensor '{}': {e}", tensor.name)))?;

    let type_size = tensor.tensor_type.type_size();

    match tensor.tensor_type {
        GgufTensorType::Q4_0 => {
            // Block: 2 bytes f16 scale, 16 bytes (32 x 4-bit weights)
            for i in 0..n_blocks {
                let block = &raw[i * type_size..(i + 1) * type_size];
                scales[i] = u16::from_le_bytes([block[0], block[1]]);

                // Unpack 4-bit weights into int8, then repack into uint32
                let mut unpacked = [0i8; 32];
                for j in 0..16 {
                    unpacked[j] = (block[2 + j] & 0x0F) as i8;
                    unpacked[16 + j] = (block[2 + j] >> 4) as i8;
                }
                // Pack 8 values per u32 (4 bits each)
                let base = i * words_per_block;
                for k in 0..(block_size / 8) {
                    let mut packed: u32 = 0;
                    for b in 0..8 {
                        packed |= ((unpacked[k * 8 + b] as u8 & 0x0F) as u32) << (b * 4);
                    }
                    weights_packed[base + k] = packed;
                }
            }
        }
        GgufTensorType::Q4_1 => {
            // Block: 2 bytes f16 scale, 2 bytes f16 bias, 16 bytes (32 x 4-bit weights)
            biases.try_reserve_exact(sb_elements).map_err(|e| {
                Error::from_reason(format!(
                    "Failed to allocate biases for tensor '{}': {e}",
                    tensor.name
                ))
            })?;
            biases.resize(sb_elements, 0);
            for i in 0..n_blocks {
                let block = &raw[i * type_size..(i + 1) * type_size];
                scales[i] = u16::from_le_bytes([block[0], block[1]]);
                biases[i] = u16::from_le_bytes([block[2], block[3]]);

                let mut unpacked = [0i8; 32];
                for j in 0..16 {
                    unpacked[j] = (block[4 + j] & 0x0F) as i8;
                    unpacked[16 + j] = (block[4 + j] >> 4) as i8;
                }
                let base = i * words_per_block;
                for k in 0..(block_size / 8) {
                    let mut packed: u32 = 0;
                    for b in 0..8 {
                        packed |= ((unpacked[k * 8 + b] as u8 & 0x0F) as u32) << (b * 4);
                    }
                    weights_packed[base + k] = packed;
                }
            }
        }
        GgufTensorType::Q5_0 => {
            // Block: 2 bytes f16 scale (d), 4 bytes of high bits, 16 nibble
            // bytes: Q5_1's container minus the minimum. `d * (q - 16)` is
            // MLX affine at 5 bits with the derived bias `-16 * d`.
            for i in 0..n_blocks {
                let block = &raw[i * type_size..(i + 1) * type_size];
                let mut words = [0u32; 5];
                scales[i] = q5_0_repack_block(block, &mut words);
                let base = i * words_per_block;
                weights_packed[base..base + 5].copy_from_slice(&words);
            }
        }
        GgufTensorType::MXFP4 => {
            // Block: 1 byte E8M0 exponent, 16 nibble bytes. MLX's `mxfp4`
            // mode reads the same E2M1 codes under the same exponent.
            e8m0_scales.try_reserve_exact(sb_elements).map_err(|e| {
                Error::from_reason(format!(
                    "Failed to allocate E8M0 scales for tensor '{}': {e}",
                    tensor.name
                ))
            })?;
            e8m0_scales.resize(sb_elements, 0);
            for i in 0..n_blocks {
                let block = &raw[i * type_size..(i + 1) * type_size];
                let mut words = [0u32; 4];
                e8m0_scales[i] = mxfp4_repack_block(block, &mut words);
                let base = i * words_per_block;
                weights_packed[base..base + 4].copy_from_slice(&words);
            }
        }
        GgufTensorType::NVFP4 => {
            // Block: 4 bytes UE4M3 scales (one per 16 values), 32 nibble bytes.
            // MLX's `nvfp4` mode reads the same E2M1 codes under the same UE4M3 scales.
            e8m0_scales.try_reserve_exact(sb_elements).map_err(|e| {
                Error::from_reason(format!(
                    "Failed to allocate UE4M3 scales for tensor '{}': {e}",
                    tensor.name
                ))
            })?;
            e8m0_scales.resize(sb_elements, 0);
            for i in 0..n_blocks {
                let block = &raw[i * type_size..(i + 1) * type_size];
                let mut words = [0u32; 8];
                let mut sub_scales = [0u8; 4];
                nvfp4_repack_block(block, &mut words, &mut sub_scales);
                let base = i * words_per_block;
                weights_packed[base..base + 8].copy_from_slice(&words);
                e8m0_scales[i * 4..(i + 1) * 4].copy_from_slice(&sub_scales);
            }
        }
        GgufTensorType::MXFP8 => {
            // Block: 1 byte E8M0 exponent (bias 127), 32 sequential OCP FP8 E4M3FN bytes.
            // Matches MLX's `mxfp8` storage (uint32 [..., K/4] + uint8 [..., K/32]) verbatim.
            e8m0_scales.try_reserve_exact(sb_elements).map_err(|e| {
                Error::from_reason(format!(
                    "Failed to allocate E8M0 scales for tensor '{}': {e}",
                    tensor.name
                ))
            })?;
            e8m0_scales.resize(sb_elements, 0);
            for i in 0..n_blocks {
                let block = &raw[i * type_size..(i + 1) * type_size];
                let mut words = [0u32; 8];
                e8m0_scales[i] = mxfp8_repack_block(block, &mut words);
                let base = i * words_per_block;
                weights_packed[base..base + 8].copy_from_slice(&words);
            }
        }
        GgufTensorType::Q5_1 => {
            // Block: 2 bytes f16 scale (d), 2 bytes f16 bias (m), 4 bytes of
            // high bits (qh, one bit per weight), 16 nibble bytes (qs). ggml
            // packs the 32 values as two halves: value `j` (0..16) takes the
            // LOW nibble of `qs[j]` and bit `j` of `qh`; value `j + 16` takes
            // the HIGH nibble and bit `j + 16`. Each code is `d * q + m` with
            // q in 0..32 — exactly MLX's affine contract at 5 bits, so only
            // the container changes and the dequantized values are identical.
            biases.try_reserve_exact(sb_elements).map_err(|e| {
                Error::from_reason(format!(
                    "Failed to allocate biases for tensor '{}': {e}",
                    tensor.name
                ))
            })?;
            biases.resize(sb_elements, 0);
            for i in 0..n_blocks {
                let block = &raw[i * type_size..(i + 1) * type_size];
                scales[i] = u16::from_le_bytes([block[0], block[1]]);
                biases[i] = u16::from_le_bytes([block[2], block[3]]);
                let qh = u32::from_le_bytes([block[4], block[5], block[6], block[7]]);
                let qs = &block[8..24];

                let base = i * words_per_block;
                let mut acc: u64 = 0;
                let mut pending: u32 = 0;
                let mut word = base;
                for value in 0..block_size {
                    let (nibble, bit) = if value < block_size / 2 {
                        (qs[value] & 0x0F, (qh >> value) & 1)
                    } else {
                        let j = value - block_size / 2;
                        (qs[j] >> 4, (qh >> (j + block_size / 2)) & 1)
                    };
                    acc |= u64::from(u32::from(nibble) | (bit << 4)) << pending;
                    pending += 5;
                    while pending >= 32 {
                        weights_packed[word] = acc as u32;
                        acc >>= 32;
                        pending -= 32;
                        word += 1;
                    }
                }
                debug_assert_eq!(pending, 0, "a 32-value 5-bit block is 5 whole words");
                debug_assert_eq!(word, base + words_per_block);
            }
        }
        GgufTensorType::Q8_0 => {
            // Block: 2 bytes f16 scale, 32 bytes (32 x 8-bit signed weights)
            for i in 0..n_blocks {
                let block = &raw[i * type_size..(i + 1) * type_size];
                scales[i] = u16::from_le_bytes([block[0], block[1]]);

                // Convert signed int8 to unsigned (add 128 / flip sign bit) then pack into u32
                let base = i * words_per_block; // 8 bits per weight, 4 per u32
                for k in 0..(block_size / 4) {
                    let mut packed: u32 = 0;
                    for b in 0..4 {
                        let signed_val = block[2 + k * 4 + b] as i8;
                        let unsigned_val = (signed_val as u8) ^ 0x80; // flip sign bit
                        packed |= (unsigned_val as u32) << (b * 8);
                    }
                    weights_packed[base + k] = packed;
                }
            }
        }
        GgufTensorType::PQ2_0 => {
            biases.try_reserve_exact(sb_elements).map_err(|e| {
                Error::from_reason(format!(
                    "Failed to allocate biases for tensor '{}': {e}",
                    tensor.name
                ))
            })?;
            biases.resize(sb_elements, 0);
            for (i, block) in raw.as_chunks::<34>().0.iter().enumerate() {
                let d = u16::from_le_bytes([block[0], block[1]]);
                if !half::f16::from_bits(d).is_finite() {
                    return Err(Error::from_reason(format!(
                        "PQ2_0 scale must be finite (tensor '{}', block {i})",
                        tensor.name
                    )));
                }
                scales[i] = d;
                biases[i] = d ^ 0x8000;
                for (j, bytes) in block[2..].as_chunks::<4>().0.iter().enumerate() {
                    weights_packed[i * 8 + j] = u32::from_le_bytes(*bytes);
                }
            }
        }
        other => {
            return Err(Error::from_reason(format!(
                "Tensor '{}' has type {} which is not an MLX affine block format",
                tensor.name,
                other.name()
            )));
        }
    }

    // Create MxArray tensors
    let w_i64_shape: Vec<i64> = w_shape.to_vec();
    let sb_i64_shape: Vec<i64> = sb_shape.to_vec();

    let is_u8_scales = tensor.tensor_type.is_mlx_mxfp4_quantized()
        || tensor.tensor_type.is_mlx_nvfp4_quantized()
        || tensor.tensor_type.is_mlx_mxfp8_quantized();
    let weight_arr = MxArray::from_uint32(&weights_packed, &w_i64_shape)?;
    let scales_arr = if is_u8_scales {
        MxArray::from_uint8(&e8m0_scales, &sb_i64_shape)?
    } else {
        MxArray::from_float16(&scales, &sb_i64_shape)?
    };

    // Strip .weight suffix for prefix, then add .scales/.biases
    let name = &tensor.name;
    let prefix = name.strip_suffix(".weight").unwrap_or(name);

    let mut out = vec![
        (name.clone(), weight_arr),
        (format!("{prefix}.scales"), scales_arr),
    ];
    if symmetric_zero_point(tensor.tensor_type).is_none() && !is_u8_scales {
        out.push((
            format!("{prefix}.biases"),
            MxArray::from_float16(&biases, &sb_i64_shape)?,
        ));
    }
    Ok(out)
}

/// Source bytes a single K-quant read pulls in before repacking them. Large
/// enough to amortize the read syscall across many rows, small enough that the
/// source side never rivals the tensor being built.
const KQUANT_CHUNK_TARGET_BYTES: usize = 4 << 20;

/// Read `rows` rows of `format` super-blocks from the reader's current position
/// and repack them.
///
/// Rows repack independently, so the source is consumed in chunks of at most
/// `chunk_target_bytes` (rounded down to whole rows, never below one) instead of
/// as one buffer. `label` names the tensor for read errors.
fn repack_rows_from_reader(
    reader: &mut impl Read,
    format: KQuantFormat,
    k: usize,
    rows: usize,
    chunk_target_bytes: usize,
    label: &str,
) -> Result<KQuantArrays> {
    let row_bytes = format.row_bytes(k);
    let chunk_rows = (chunk_target_bytes / row_bytes.max(1)).clamp(1, rows.max(1));
    let buf_len = chunk_rows.checked_mul(row_bytes).ok_or_else(|| {
        Error::from_reason(format!("K-quant chunk size overflows usize for {label}"))
    })?;
    let mut buf: Vec<u8> = Vec::new();
    buf.try_reserve_exact(buf_len).map_err(|e| {
        Error::from_reason(format!(
            "Failed to allocate {buf_len}-byte read buffer for {label}: {e}"
        ))
    })?;
    buf.resize(buf_len, 0);

    let mut repacker = KQuantRepacker::new(format, k, rows)?;
    let mut done = 0usize;
    while done < rows {
        let n = chunk_rows.min(rows - done);
        let chunk = &mut buf[..n * row_bytes];
        reader.read_exact(chunk).map_err(|e| {
            Error::from_reason(format!(
                "Failed to read rows {done}..{} of {label}: {e}",
                done + n
            ))
        })?;
        repacker.push_rows(chunk, n)?;
        done += n;
    }
    Ok(repacker.finish())
}

/// The three output keys one imported K-quant tensor occupies: the packed
/// `.weight` under the source tensor's own name, plus the `.scales` / `.biases`
/// sidecars sharing its prefix.
///
/// `load_kquant_repack` names its arrays with this, and the converter's
/// do-not-dtype-cast set spells out the same three names, so the producer and
/// the consumer cannot drift into disagreeing about the suffixes.
pub(super) fn k_quant_output_keys(weight_key: &str) -> [String; 3] {
    let prefix = weight_key.strip_suffix(".weight").unwrap_or(weight_key);
    [
        weight_key.to_string(),
        format!("{prefix}.scales"),
        format!("{prefix}.biases"),
    ]
}

/// Import a ggml K-quant tensor as MLX K-quant arrays, without dequantizing.
///
/// Emits the same `(weight, scales, biases)` triplet shape as the affine path,
/// because ~25 sites elsewhere in the loader use a `.scales` / `.biases` pair as
/// the "this tensor is quantized" sentinel. The contents differ: `.weight` is an
/// LSB-first `bits`-wide code stream, `.scales` holds ggml's per-16/32-value
/// sub-scales (signed for Q6_K, `(sc, m)` pairs for Q4_K / Q5_K), and `.biases`
/// holds ggml's `d` — and `dmin` for Q4_K / Q5_K — which are SCALES, not biases.
/// `crate::utils::gguf_kquant` documents the full contract and owns the packing.
///
/// The GGUF payload is read a few megabytes at a time rather than whole, so a
/// multi-hundred-megabyte tensor never has its source bytes and its repacked
/// copy resident together. The destination arrays are still built in full —
/// they are the tensor.
fn load_kquant_repack(
    reader: &mut (impl Read + Seek),
    gguf: &GgufFile,
    tensor: &GgufTensorInfo,
    format: KQuantFormat,
) -> Result<Vec<(String, MxArray)>> {
    let shape = tensor.mlx_shape();
    let last_dim = shape.last().copied().unwrap_or(0);
    if last_dim <= 0 || !(last_dim as usize).is_multiple_of(format.block_size()) {
        return Err(Error::from_reason(format!(
            "{} tensor '{}' has last dimension {last_dim}; expected a positive multiple of {}",
            tensor.tensor_type.name(),
            tensor.name,
            format.block_size(),
        )));
    }
    let k = last_dim as usize;
    // `num_elements()` is the product of the dims, so dividing by the last one
    // is exact.
    let rows = usize::try_from(tensor.num_elements()?).map_err(|_| {
        Error::from_reason(format!(
            "{} tensor '{}' element count exceeds usize",
            tensor.tensor_type.name(),
            tensor.name
        ))
    })? / k;

    let abs_offset = gguf.data_offset + tensor.offset;
    reader.seek(SeekFrom::Start(abs_offset)).map_err(|e| {
        Error::from_reason(format!(
            "Failed to seek to {} tensor '{}': {e}",
            tensor.tensor_type.name(),
            tensor.name
        ))
    })?;

    let arrays = repack_rows_from_reader(
        reader,
        format,
        k,
        rows,
        KQUANT_CHUNK_TARGET_BYTES,
        &format!("{} tensor '{}'", tensor.tensor_type.name(), tensor.name),
    )?;

    let row_shape = |cols: usize| -> Vec<i64> {
        let mut s = shape.clone();
        if let Some(last) = s.last_mut() {
            *last = cols as i64;
        }
        s
    };

    // Destructured so each staging buffer is freed as soon as MLX has copied
    // it, instead of all three outliving the last copy.
    let KQuantArrays {
        weight,
        scales,
        biases,
    } = arrays;
    let weight_arr = MxArray::from_uint32(&weight, &row_shape(format.weight_cols(k)))?;
    drop(weight);
    let scales_shape = row_shape(format.scales_cols(k));
    let scales_arr = match &scales {
        // Q6_K sub-scales are signed; reinterpreting them through uint8 would
        // turn -1 into 255.
        KQuantScales::Signed(v) => MxArray::from_int8(v, &scales_shape)?,
        KQuantScales::Unsigned(v) => MxArray::from_uint8(v, &scales_shape)?,
    };
    drop(scales);
    let biases_arr = MxArray::from_float16(&biases, &row_shape(format.biases_cols(k)))?;
    drop(biases);

    let [weight_key, scales_key, biases_key] = k_quant_output_keys(&tensor.name);
    Ok(vec![
        (weight_key, weight_arr),
        (scales_key, scales_arr),
        (biases_key, biases_arr),
    ])
}

/// What `load_gguf_tensors` does beyond a dtype-preserving read.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct GgufLoadOptions {
    /// Log progress every 50 tensors.
    pub verbose: bool,
    /// Repack supported ggml K/IQ blocks into native MLX packed arrays.
    ///
    /// Off by default, which is the pre-K-quant behaviour: Q6_K is accepted
    /// only as the Gemma4 token embedding and dequantized to BF16, and Q4_K /
    /// Q5_K are rejected.
    pub import_k_quants: bool,
}

/// Load all tensors from a GGUF file
pub fn load_gguf_tensors<P: AsRef<Path>>(
    path: P,
    gguf: &GgufFile,
    options: GgufLoadOptions,
) -> Result<HashMap<String, MxArray>> {
    let file = fs::File::open(path.as_ref())
        .map_err(|e| Error::from_reason(format!("Failed to open GGUF file: {e}")))?;
    let mut reader = BufReader::new(file);
    let mut weights = HashMap::new();

    for (i, tensor) in gguf.tensors.iter().enumerate() {
        if options.verbose && (i % 50 == 0 || i == gguf.tensors.len() - 1) {
            info!(
                "Loading tensor {}/{}: {} ({}, shape {:?})",
                i + 1,
                gguf.tensors.len(),
                tensor.name,
                tensor.tensor_type.name(),
                tensor.mlx_shape()
            );
        }
        for (name, arr) in load_gguf_tensor(&mut reader, gguf, tensor, options)? {
            weights.insert(name, arr);
        }
    }

    Ok(weights)
}

/// Load one tensor of `gguf` from `reader`, which may be the file itself or
/// an in-memory copy of the tensor's payload with `gguf.data_offset` and
/// `tensor.offset` describing where it sits in that reader.
pub(crate) fn load_gguf_tensor(
    reader: &mut (impl Read + Seek),
    gguf: &GgufFile,
    tensor: &GgufTensorInfo,
    options: GgufLoadOptions,
) -> Result<Vec<(String, MxArray)>> {
    if is_gather_only_mxfp8(tensor) {
        // Checked before any read: DeepSeek-V4.1's 202 GB engram table is
        // gathered row by row and must never be loaded as a whole tensor.
        return Err(Error::from_reason(format!(
            "MXFP8 tensor '{}' is gather-only: read its rows with decode_mxfp8_rows, never as a whole tensor",
            tensor.name
        )));
    }
    if let Some(format) = tensor.tensor_type.k_quant_format() {
        if options.import_k_quants {
            load_kquant_repack(reader, gguf, tensor, format)
        } else if tensor.tensor_type == GgufTensorType::Q6K {
            // The pre-K-quant fallback: one dequantized tensor, in one
            // position, for one architecture.
            let is_gemma4 = gguf
                .metadata
                .get("general.architecture")
                .and_then(GgufMetaValue::as_str)
                == Some("gemma4");
            if !is_gemma4 || tensor.name != "token_embd.weight" {
                return Err(Error::from_reason(format!(
                    "Q6_K tensor '{}' is unsupported in this position. mlx-node currently supports Q6_K only for Gemma4 token_embd.weight, dequantized to BF16.",
                    tensor.name
                )));
            }
            let arr = load_q6k_tensor_bf16(reader, gguf, tensor)?;
            Ok(vec![(tensor.name.clone(), arr)])
        } else {
            Err(Error::from_reason(format!(
                "{} tensor '{}' needs the K-quant import, which is not enabled. mlx-node reads {} only when K-quant import is requested.",
                tensor.tensor_type.name(),
                tensor.name,
                tensor.tensor_type.name(),
            )))
        }
    } else if tensor.tensor_type.is_mlx_affine_quantized()
        || tensor.tensor_type.is_mlx_mxfp4_quantized()
        || tensor.tensor_type.is_mlx_nvfp4_quantized()
        || tensor.tensor_type.is_mlx_mxfp8_quantized()
    {
        load_quantized_tensor(reader, gguf, tensor)
    } else {
        let arr = load_unquantized_tensor(reader, gguf, tensor)?;
        Ok(vec![(tensor.name.clone(), arr)])
    }
}

// ── Key Remapping ───────────────────────────────────────────────────────────

pub(super) fn is_gemma4_main_gguf(metadata: &HashMap<String, GgufMetaValue>) -> bool {
    metadata
        .get("general.architecture")
        .and_then(GgufMetaValue::as_str)
        == Some("gemma4")
}

fn is_gemma4_mmproj_gguf(metadata: &HashMap<String, GgufMetaValue>) -> bool {
    metadata
        .get("general.architecture")
        .and_then(GgufMetaValue::as_str)
        == Some("clip")
        && (metadata
            .get("clip.vision.projector_type")
            .and_then(GgufMetaValue::as_str)
            == Some("gemma4uv")
            || metadata
                .get("clip.audio.projector_type")
                .and_then(GgufMetaValue::as_str)
                == Some("gemma4ua"))
}

/// The plain-Gemma4 SigLIP tower projector llama.cpp ships beside the dense
/// GGUFs (`mmproj-BF16.gguf` in the Unsloth UD repos). Kept a separate
/// predicate from the unified `gemma4uv`/`gemma4ua` media file: the tower
/// encodes patches itself and maps onto `vision_tower.*`, a namespace the
/// unified embedder names never touch.
fn is_gemma4v_mmproj_gguf(metadata: &HashMap<String, GgufMetaValue>) -> bool {
    metadata
        .get("general.architecture")
        .and_then(GgufMetaValue::as_str)
        == Some("clip")
        && metadata
            .get("clip.vision.projector_type")
            .and_then(GgufMetaValue::as_str)
            == Some("gemma4v")
}

pub(super) fn is_muse_glimmer_main_gguf(metadata: &HashMap<String, GgufMetaValue>) -> bool {
    metadata
        .get("general.architecture")
        .and_then(GgufMetaValue::as_str)
        == Some("muse-glimmer")
}

/// llama.cpp writes the sparse Qwen3.5 family under its own architecture tag
/// and only that tag carries `expert_count`. Requiring it keeps a
/// mis-dispatched dense file out of the MoE loader (and vice versa) with a
/// header-only check.
fn is_qwen35_moe_main_gguf(metadata: &HashMap<String, GgufMetaValue>) -> bool {
    metadata
        .get("general.architecture")
        .and_then(GgufMetaValue::as_str)
        == Some("qwen35moe")
}

/// llama.cpp writes Qwen3-MoE (e.g. Qwen3-30B-A3B, Qwen3-235B-A22B, Qwen3-Coder)
/// under `general.architecture = "qwen3moe"`.
pub(crate) fn is_qwen3_moe_main_gguf(metadata: &HashMap<String, GgufMetaValue>) -> bool {
    metadata
        .get("general.architecture")
        .and_then(GgufMetaValue::as_str)
        == Some("qwen3moe")
}

/// True when GGUF metadata describes a plain dense Qwen3 architecture
/// (`general.architecture = "qwen3"`) without hybrid Qwen3.5 (`full_attention_interval`,
/// `qwen3.ssm.*`) or MoE (`qwen3.expert_count`) metadata markers.
fn is_qwen3_dense_metadata(metadata: &HashMap<String, GgufMetaValue>) -> bool {
    metadata
        .get("general.architecture")
        .and_then(GgufMetaValue::as_str)
        == Some("qwen3")
        && !metadata.contains_key("qwen3.full_attention_interval")
        && !metadata.contains_key("qwen3.expert_count")
        && !metadata.keys().any(|k| k.starts_with("qwen3.ssm."))
}

/// True when `gguf` is a plain dense Qwen3 GGUF (`general.architecture = "qwen3"`)
/// and NOT a legacy Qwen3.5 hybrid GGUF (some older Qwen3.5 writers emitted
/// `general.architecture = "qwen3"` with `full_attention_interval`, `ssm.*`
/// metadata, or GDN/SSM tensors) or a sparse MoE GGUF.
pub(crate) fn is_qwen3_dense_main_gguf(gguf: &GgufFile) -> bool {
    if !is_qwen3_dense_metadata(&gguf.metadata) {
        return false;
    }
    let weight_keys: Vec<String> = gguf
        .tensors
        .iter()
        .map(|tensor| gguf_name_to_hf(&tensor.name))
        .collect();
    if is_qwen35_hybrid_gguf(&gguf.metadata, &weight_keys) {
        return false;
    }
    !gguf.tensors.iter().any(|tensor| {
        tensor.name.contains(".ssm_")
            || tensor.name.contains(".attn_qkv.")
            || tensor.name.contains(".attn_gate.")
            || tensor.name.contains(".ffn_gate_exps.")
            || tensor.name.contains(".ffn_gate_inp.")
            || tensor.name.contains(".linear_attn.")
    })
}

pub(super) fn is_muse_glimmer_mmproj_gguf(metadata: &HashMap<String, GgufMetaValue>) -> bool {
    metadata
        .get("general.architecture")
        .and_then(GgufMetaValue::as_str)
        == Some("clip")
        && metadata
            .get("clip.projector_type")
            .and_then(GgufMetaValue::as_str)
            == Some("muse-glimmer")
}

pub(super) fn is_muse_glimmer_dflash_gguf(metadata: &HashMap<String, GgufMetaValue>) -> bool {
    metadata
        .get("general.architecture")
        .and_then(GgufMetaValue::as_str)
        == Some("dflash")
        && !is_inkling2_dspark_gguf(metadata)
}

/// Inkling2 / Inkling2-Mini text backbone GGUF: accepts both Unsloth's
/// `general.architecture = "inkling2"` (with optional `inkling2.num_loops`)
/// and mainline `llama.cpp#32694`'s `general.architecture = "inkling2_loop"`.
pub(crate) fn is_inkling2_main_gguf(metadata: &HashMap<String, GgufMetaValue>) -> bool {
    matches!(
        metadata
            .get("general.architecture")
            .and_then(GgufMetaValue::as_str),
        Some("inkling2" | "inkling2_loop")
    )
}

/// Inkling2 vision projector GGUF (`mmproj-BF16.gguf`): `general.architecture = "clip"`
/// with `clip.vision.projector_type = "inkling2v"`.
pub(crate) fn is_inkling2_mmproj_gguf(metadata: &HashMap<String, GgufMetaValue>) -> bool {
    metadata
        .get("general.architecture")
        .and_then(GgufMetaValue::as_str)
        == Some("clip")
        && metadata
            .get("clip.vision.projector_type")
            .and_then(GgufMetaValue::as_str)
            == Some("inkling2v")
}

/// Inkling2 DSpark parallel block drafter GGUF (`dspark-Inkling-2-Mini-Q8_0.gguf`):
/// `general.architecture = "dflash"` with `dflash.dspark.markov_rank` (v1) or
/// `dflash.has_markov_context = true` (v2 pre-folded) and `tokenizer.ggml.pre = "inkling2"`.
pub(crate) fn is_inkling2_dspark_gguf(metadata: &HashMap<String, GgufMetaValue>) -> bool {
    metadata
        .get("general.architecture")
        .and_then(GgufMetaValue::as_str)
        == Some("dflash")
        && (metadata.contains_key("dflash.dspark.markov_rank")
            || matches!(
                metadata.get("dflash.has_markov_context"),
                Some(GgufMetaValue::Bool(true))
            ))
        && metadata
            .get("tokenizer.ggml.pre")
            .and_then(GgufMetaValue::as_str)
            == Some("inkling2")
}

/// The three names a quantized tensor group ships under. Both GGUF quant
/// importers emit the same trio: `load_quantized_tensor` (affine Q4_0/Q4_1/Q5_1/Q8_0)
/// and `load_kquant_repack` (supported K/IQ formats) each write `{base}.weight` plus a
/// `{base}.scales` / `{base}.biases` sidecar pair. Loaders probe the sidecar by
/// name to decide a tensor is quantized (e.g. `embed_tokens.scales`), so a
/// rename that moves only `.weight` strands the sidecars under their old names
/// and the group silently degrades to a bare packed weight.
const QUANT_GROUP_SUFFIXES: [&str; 4] = [".weight", ".scales", ".biases", ".scale"];

/// Rename `{from_base}` to `{to_base}` for a global tensor, carrying whichever
/// of the canonical quant-group suffixes the key uses.
///
/// The per-layer rules are infix `replace()`s (`.ffn_down.` →
/// `.mlp.down_proj.`), so they already ride along on any suffix. The global
/// tensors (`token_embd`, `output`) are renamed by whole-string match instead,
/// which is why they need this: matching the suffix explicitly keeps a
/// quantized global tensor's `.scales`/`.biases` attached to its renamed
/// `.weight`. Requiring the remainder to be exactly one of the three suffixes
/// (rather than a bare prefix test) keeps neighbours like `output_norm.weight`
/// and `token_embd_extra.weight` untouched.
fn rename_global_quant_group(name: &str, from_base: &str, to_base: &str) -> Option<String> {
    let suffix = name.strip_prefix(from_base)?;
    QUANT_GROUP_SUFFIXES
        .contains(&suffix)
        .then(|| format!("{to_base}{suffix}"))
}

/// Gemma4's GGUF naming has four distinct residual norms. The generic mapper
/// predates that architecture and maps `ffn_norm` and `post_attention_norm` to
/// the same destination, silently losing one tensor when collected into a
/// HashMap. Keep the architecture-specific mapping explicit and complete.
fn gemma4_name_to_hf(name: &str) -> Option<String> {
    if name == "rope_freqs.weight" {
        // RoPE frequencies are derived from config at runtime.
        return None;
    }

    let mut result = name.to_string();
    if result.starts_with("blk.") {
        result = result.replacen("blk.", "model.layers.", 1);
    }

    result = result.replace(".attn_q.", ".self_attn.q_proj.");
    result = result.replace(".attn_k.", ".self_attn.k_proj.");
    result = result.replace(".attn_v.", ".self_attn.v_proj.");
    result = result.replace(".attn_output.", ".self_attn.o_proj.");
    result = result.replace(".attn_q_norm.", ".self_attn.q_norm.");
    result = result.replace(".attn_k_norm.", ".self_attn.k_norm.");
    result = result.replace(".ffn_gate.", ".mlp.gate_proj.");
    result = result.replace(".ffn_down.", ".mlp.down_proj.");
    result = result.replace(".ffn_up.", ".mlp.up_proj.");

    // Sparse layers (gemma-4-26B-A4B) put the router and the expert stacks in
    // their own namespaces, not under `mlp.`. llama.cpp names the two router
    // buffers after the projection they sit beside, so they are matched before
    // the infix rules that would otherwise swallow them into `router.proj.*` /
    // `experts.down_proj.*`: `ffn_gate_inp.scale` is the `[hidden]` learnable
    // rms vector and `ffn_down_exps.scale` the `[num_experts]` routing scale.
    // Suffix-anchored, not an infix replace: `.ffn_down_exps.scales` is the
    // quant group's own sidecar and a substring match would rename it too,
    // stranding the expert stack without its scales.
    for (from, to) in [
        (".ffn_gate_inp.scale", ".router.scale"),
        (".ffn_down_exps.scale", ".router.per_expert_scale"),
    ] {
        if result.ends_with(from) {
            result.replace_range(result.len() - from.len().., to);
        }
    }
    result = result.replace(".ffn_gate_inp.", ".router.proj.");
    result = result.replace(".ffn_gate_up_exps.", ".experts.gate_up_proj.");
    result = result.replace(".ffn_down_exps.", ".experts.down_proj.");

    result = result.replace(".attn_norm.", ".input_layernorm.");
    result = result.replace(".post_attention_norm.", ".post_attention_layernorm.");
    result = result.replace(".ffn_norm.", ".pre_feedforward_layernorm.");
    result = result.replace(".post_ffw_norm.", ".post_feedforward_layernorm.");
    result = result.replace(".layer_output_scale.weight", ".layer_scalar");
    // Sparse layers carry the second feed-forward norm pair under numbered
    // names, which the unnumbered rules above cannot see.
    result = result.replace(".pre_ffw_norm_2.", ".pre_feedforward_layernorm_2.");
    result = result.replace(".post_ffw_norm_1.", ".post_feedforward_layernorm_1.");
    result = result.replace(".post_ffw_norm_2.", ".post_feedforward_layernorm_2.");

    // Global tensors rename whole-string, so they carry the quant-group suffix
    // explicitly (a quantized `token_embd`/`output` ships `.scales`/`.biases`
    // beside `.weight`). `output_norm` stays an exact `.weight` match — norms
    // are never quantized, so it has no group to carry.
    if let Some(renamed) = rename_global_quant_group(&result, "token_embd", "model.embed_tokens") {
        result = renamed;
    } else if result == "output_norm.weight" {
        result = "model.norm.weight".to_string();
    } else if let Some(renamed) = rename_global_quant_group(&result, "output", "lm_head") {
        result = renamed;
    }
    Some(result)
}

fn gemma4_mmproj_name_to_hf(name: &str) -> Option<String> {
    // Whole-string matches, so — like `token_embd`/`output` above — a quantized
    // projection needs its sidecars carried across or they strand under their
    // GGUF names. Reachable when an mmproj is the PRIMARY output.
    for (from, to) in [
        (
            "mm.a.input_projection",
            "model.embed_audio.embedding_projection",
        ),
        (
            "mm.input_projection",
            "model.embed_vision.embedding_projection",
        ),
    ] {
        if let Some(renamed) = rename_global_quant_group(name, from, to) {
            return Some(renamed);
        }
    }
    let mapped = match name {
        "v.patch_embd.weight" => "model.vision_embedder.patch_dense.weight",
        "v.patch_embd.bias" => "model.vision_embedder.patch_dense.bias",
        "v.patch_norm.1.weight" => "model.vision_embedder.patch_ln1.weight",
        "v.patch_norm.1.bias" => "model.vision_embedder.patch_ln1.bias",
        "v.patch_norm.2.weight" => "model.vision_embedder.patch_ln2.weight",
        "v.patch_norm.2.bias" => "model.vision_embedder.patch_ln2.bias",
        "v.position_embd.weight" => "model.vision_embedder.pos_embedding",
        "v.patch_norm.3.weight" => "model.vision_embedder.pos_norm.weight",
        "v.patch_norm.3.bias" => "model.vision_embedder.pos_norm.bias",
        _ => return Some(gguf_name_to_hf(name)),
    };
    Some(mapped.to_string())
}

/// Map the `gemma4v` SigLIP tower mmproj (`mmproj-BF16.gguf` beside the dense
/// Unsloth GGUFs) onto the `vision_tower.*` checkpoint namespace that
/// `apply_vision_weights` consumes.
///
/// Unlike the unified mmproj mapper this returns `None` for anything outside
/// the tower's fixed inventory rather than falling through to
/// `gguf_name_to_hf`: that fallback spells vision keys in the Qwen-VL merger
/// namespace (`vision_tower.blocks.*`, `vision_tower.patch_embed.proj.*`), so
/// an unrecognized tensor would land under names no Gemma4 consumer reads —
/// dropped is honest, mislabeled is not.
fn gemma4v_mmproj_name_to_hf(name: &str) -> Option<String> {
    // Whole-string match, so a quantized projection keeps its `.scales`/
    // `.biases` sidecars attached through the rename (the same contract the
    // unified mapper's `mm.input_projection` arm follows).
    if let Some(renamed) = rename_global_quant_group(
        name,
        "mm.input_projection",
        "model.embed_vision.embedding_projection",
    ) {
        return Some(renamed);
    }
    if let Some(rest) = name.strip_prefix("v.blk.") {
        let (index, suffix) = rest.split_once('.')?;
        let mapped = match suffix {
            "attn_q.weight" => "self_attn.q_proj.weight",
            "attn_k.weight" => "self_attn.k_proj.weight",
            "attn_v.weight" => "self_attn.v_proj.weight",
            "attn_out.weight" => "self_attn.o_proj.weight",
            "attn_q_norm.weight" => "self_attn.q_norm.weight",
            "attn_k_norm.weight" => "self_attn.k_norm.weight",
            "ln1.weight" => "input_layernorm.weight",
            "attn_post_norm.weight" => "post_attention_layernorm.weight",
            "ln2.weight" => "pre_feedforward_layernorm.weight",
            "ffn_post_norm.weight" => "post_feedforward_layernorm.weight",
            "ffn_gate.weight" => "mlp.gate_proj.weight",
            "ffn_up.weight" => "mlp.up_proj.weight",
            "ffn_down.weight" => "mlp.down_proj.weight",
            _ => return None,
        };
        return Some(format!(
            "model.vision_tower.encoder.layers.{index}.{mapped}"
        ));
    }
    let mapped = match name {
        "v.patch_embd.weight" => "model.vision_tower.patch_embedder.input_proj.weight",
        "v.position_embd.weight" => "model.vision_tower.patch_embedder.position_embedding_table",
        "v.std_bias" => "model.vision_tower.std_bias",
        "v.std_scale" => "model.vision_tower.std_scale",
        _ => return None,
    };
    Some(mapped.to_string())
}

/// Map the official Meta Muse-Glimmer text GGUF onto the canonical
/// `MuseGlimmerForConditionalGeneration` SafeTensors namespace.
///
/// llama.cpp materializes scale-free Q/K RMSNorms as explicit all-one
/// tensors. The HF/MLX architecture has no parameters for those operations,
/// so they are intentionally omitted rather than becoming unused checkpoint
/// keys. Query pre-scaling remains a config value (`qk_scale_factor`).
fn muse_glimmer_name_to_hf(name: &str) -> Option<String> {
    if name.ends_with(".attn_q_norm.weight") || name.ends_with(".attn_k_norm.weight") {
        return None;
    }
    if name == "rope_freqs.weight" {
        return None;
    }

    let mut result = name.to_string();
    if result.starts_with("blk.") {
        result = result.replacen("blk.", "model.language_model.layers.", 1);
    }
    result = result.replace(".attn_q.", ".self_attn.q_proj.");
    result = result.replace(".attn_k.", ".self_attn.k_proj.");
    result = result.replace(".attn_v.", ".self_attn.v_proj.");
    result = result.replace(".attn_output.", ".self_attn.o_proj.");
    result = result.replace(".attn_gate.", ".self_attn.gate_proj.");
    result = result.replace(".ffn_gate.", ".mlp.gate_proj.");
    result = result.replace(".ffn_down.", ".mlp.down_proj.");
    result = result.replace(".ffn_up.", ".mlp.up_proj.");
    result = result.replace(".attn_norm.", ".input_layernorm.");
    result = result.replace(".post_attention_norm.", ".post_attention_layernorm.");
    result = result.replace(".ffn_norm.", ".pre_feedforward_layernorm.");
    result = result.replace(".post_ffw_norm.", ".post_feedforward_layernorm.");

    if let Some(renamed) =
        rename_global_quant_group(&result, "token_embd", "model.language_model.embed_tokens")
    {
        result = renamed;
    } else if result == "output_norm.weight" {
        result = "model.language_model.norm.weight".to_string();
    } else if let Some(renamed) = rename_global_quant_group(&result, "output", "lm_head") {
        result = renamed;
    }
    Some(result)
}

/// Map Meta's separate `mmproj-*.gguf` file onto the same namespace used by
/// the original Muse-Glimmer SafeTensors release.
fn muse_glimmer_mmproj_name_to_hf(name: &str) -> Option<String> {
    let mut result = name.to_string();
    if result.starts_with("v.blk.") {
        result = result.replacen("v.blk.", "model.vision_tower.layers.", 1);
        result = result.replace(".attn_q.", ".attn.q_proj.");
        result = result.replace(".attn_k.", ".attn.k_proj.");
        result = result.replace(".attn_v.", ".attn.v_proj.");
        result = result.replace(".attn_out.", ".attn.proj.");
        result = result.replace(".ffn_up.", ".mlp.fc1.");
        result = result.replace(".ffn_down.", ".mlp.fc2.");
        result = result.replace(".ln1.", ".norm1.");
        result = result.replace(".ln2.", ".norm2.");
        return Some(result);
    }

    for (from, to) in [
        (
            "v.patch_embd",
            "model.vision_tower.patch_embedder.patch_embedding",
        ),
        (
            "v.position_embd",
            "model.vision_tower.patch_embedder.position_embedding_table",
        ),
        ("v.pre_ln", "model.vision_tower.ln_pre"),
        ("v.post_ln", "model.vision_tower.ln_post"),
        ("mm.0", "model.vision_adapter.fc1"),
        ("mm.1", "model.vision_adapter.fc2"),
        ("mm.2", "model.vision_projection"),
    ] {
        if let Some(renamed) = rename_global_quant_group(name, from, to) {
            return Some(renamed);
        }
        if let Some(suffix) = name.strip_prefix(from)
            && matches!(suffix, ".bias")
        {
            return Some(format!("{to}{suffix}"));
        }
    }
    Some(result)
}

/// Map the companion DFlash GGUF to a compact, self-contained drafter
/// namespace. The target embedding and lm_head are intentionally absent from
/// this file: Meta's drafter shares both with the target model.
fn muse_glimmer_dflash_name_to_hf(name: &str) -> Option<String> {
    let mut result = name.to_string();
    if result.starts_with("blk.") {
        result = result.replacen("blk.", "layers.", 1);
        result = result.replace(".attn_q.", ".self_attn.q_proj.");
        result = result.replace(".attn_k.", ".self_attn.k_proj.");
        result = result.replace(".attn_v.", ".self_attn.v_proj.");
        result = result.replace(".attn_output.", ".self_attn.o_proj.");
        result = result.replace(".attn_q_norm.", ".self_attn.q_norm.");
        result = result.replace(".attn_k_norm.", ".self_attn.k_norm.");
        result = result.replace(".ffn_gate.", ".mlp.gate_proj.");
        result = result.replace(".ffn_up.", ".mlp.up_proj.");
        result = result.replace(".ffn_down.", ".mlp.down_proj.");
        result = result.replace(".attn_norm.", ".input_layernorm.");
        result = result.replace(".ffn_norm.", ".post_attention_layernorm.");
        return Some(result);
    }
    if let Some(renamed) = rename_global_quant_group(name, "enc.output_norm", "hidden_norm") {
        return Some(renamed);
    }
    if let Some(renamed) = rename_global_quant_group(name, "output_norm", "norm") {
        return Some(renamed);
    }
    Some(result)
}

/// Map Inkling2 / Inkling2-Loop GGUF tensor names (supporting both Unsloth
/// `inkling2` + `loop_{attn,k,v,mlp}_{down,gain,forget}` / global
/// `loop_{,kv_}res_query` and mainline `inkling2_loop` +
/// `loop_{q,k,v,ffn}_ctrl_{down,gain,forget}` / per-block `loop_msg_query`)
/// into a single canonical HuggingFace-style namespace.
fn inkling2_name_to_hf(name: &str) -> Option<String> {
    if let Some(renamed) = rename_global_quant_group(name, "token_embd", "model.embed_tokens") {
        return Some(renamed);
    }
    if let Some(renamed) = rename_global_quant_group(name, "token_embd_norm", "model.embed_norm") {
        return Some(renamed);
    }
    if let Some(renamed) = rename_global_quant_group(name, "output", "lm_head") {
        return Some(renamed);
    }
    if let Some(renamed) = rename_global_quant_group(name, "output_norm", "model.norm") {
        return Some(renamed);
    }
    if let Some(renamed) =
        rename_global_quant_group(name, "output_res_query", "model.output_res_query")
    {
        return Some(renamed);
    }
    if let Some(renamed) = rename_global_quant_group(name, "loop_res_query", "model.loop_res_query")
    {
        return Some(renamed);
    }
    if let Some(renamed) =
        rename_global_quant_group(name, "loop_kv_res_query", "model.loop_kv_res_query")
    {
        return Some(renamed);
    }

    if let Some(rest) = name.strip_prefix("blk.") {
        let mut result = format!("model.layers.{rest}");
        // Longest/most-specific patterns first so shorter prefixes cannot shadow them.
        const REPLACEMENTS: [(&str, &str); 51] = [
            (".attn_q_inp_norm.", ".self_attn.q_inp_norm."),
            (".attn_k_inp_norm.", ".self_attn.k_inp_norm."),
            (".attn_v_inp_norm.", ".self_attn.v_inp_norm."),
            (".attn_k_conv_proj.", ".self_attn.k_conv_proj."),
            (".attn_v_conv_proj.", ".self_attn.v_conv_proj."),
            (".attn_k_conv.", ".self_attn.k_conv."),
            (".attn_v_conv.", ".self_attn.v_conv."),
            (".attn_post_conv.", ".self_attn.post_conv."),
            (".attn_rel_bias.", ".self_attn.rel_bias."),
            (".attn_rel_clip.", ".self_attn.rel_clip."),
            (".attn_q_clip.", ".self_attn.q_clip."),
            (".attn_sink_proj.", ".self_attn.sink_proj."),
            (".attn_output.", ".self_attn.o_proj."),
            (".attn_gate.", ".self_attn.gate_proj."),
            (".attn_rel.", ".self_attn.rel_proj."),
            (".attn_norm.", ".input_layernorm."),
            (".attn_q.", ".self_attn.q_proj."),
            (".attn_k.", ".self_attn.k_proj."),
            (".attn_v.", ".self_attn.v_proj."),
            (".ffn_gate_up_exps.", ".mlp.experts.gate_up_proj."),
            (".ffn_gate_exps.", ".mlp.experts.gate_proj."),
            (".ffn_up_exps.", ".mlp.experts.up_proj."),
            (".ffn_down_exps.", ".mlp.experts.down_proj."),
            (".ffn_gate_inp.", ".mlp.gate."),
            (".ffn_exp_probs_b.bias", ".mlp.gate.e_score_correction_bias"),
            (".exp_probs_b.bias", ".mlp.gate.e_score_correction_bias"),
            (".ffn_post_conv.", ".mlp.post_conv."),
            (".ffn_norm.", ".post_attention_layernorm."),
            // Mainline `inkling2_loop` controllers
            (".loop_q_ctrl_down.", ".loop_ctrl.q.down_proj."),
            (".loop_q_ctrl_gain.", ".loop_ctrl.q.gain_proj."),
            (".loop_q_ctrl_forget.", ".loop_ctrl.q.forget_proj."),
            (".loop_k_ctrl_down.", ".loop_ctrl.k.down_proj."),
            (".loop_k_ctrl_gain.", ".loop_ctrl.k.gain_proj."),
            (".loop_k_ctrl_forget.", ".loop_ctrl.k.forget_proj."),
            (".loop_v_ctrl_down.", ".loop_ctrl.v.down_proj."),
            (".loop_v_ctrl_gain.", ".loop_ctrl.v.gain_proj."),
            (".loop_v_ctrl_forget.", ".loop_ctrl.v.forget_proj."),
            (".loop_ffn_ctrl_down.", ".loop_ctrl.mlp.down_proj."),
            (".loop_ffn_ctrl_gain.", ".loop_ctrl.mlp.gain_proj."),
            (".loop_ffn_ctrl_forget.", ".loop_ctrl.mlp.forget_proj."),
            // Unsloth `inkling2` controllers -> unified canonical names
            (".loop_attn_down.", ".loop_ctrl.q.down_proj."),
            (".loop_attn_gain.", ".loop_ctrl.q.gain_proj."),
            (".loop_attn_forget.", ".loop_ctrl.q.forget_proj."),
            (".loop_k_down.", ".loop_ctrl.k.down_proj."),
            (".loop_k_gain.", ".loop_ctrl.k.gain_proj."),
            (".loop_k_forget.", ".loop_ctrl.k.forget_proj."),
            (".loop_v_down.", ".loop_ctrl.v.down_proj."),
            (".loop_v_gain.", ".loop_ctrl.v.gain_proj."),
            (".loop_v_forget.", ".loop_ctrl.v.forget_proj."),
            (".loop_mlp_down.", ".loop_ctrl.mlp.down_proj."),
            (".loop_mlp_gain.", ".loop_ctrl.mlp.gain_proj."),
        ];
        for (from, to) in REPLACEMENTS {
            if result.contains(from) {
                result = result.replace(from, to);
                return Some(result);
            }
        }
        if result.contains(".loop_mlp_forget.") {
            result = result.replace(".loop_mlp_forget.", ".loop_ctrl.mlp.forget_proj.");
        }
        // `.attn_res_query.`, `.ffn_res_query.`, `.loop_msg_query.` keep their names under `model.layers.{i}.`.
        return Some(result);
    }

    Some(name.to_string())
}

/// Map Inkling2 `mmproj` (`clip.vision.projector_type = "inkling2v"`) GGUF
/// tensor names into `vision_tower.*` and `vision_projector.*`.
fn inkling2_mmproj_name_to_hf(name: &str) -> Option<String> {
    if name == "v.class_embd" {
        return Some("vision_tower.class_embedding".to_string());
    }
    if let Some(rest) = name.strip_prefix("v.class_position_embd.") {
        return Some(format!("vision_tower.class_position_embedding.{rest}"));
    }
    if let Some(rest) = name.strip_prefix("v.patch_embd.") {
        return Some(format!("vision_tower.patch_embed.{rest}"));
    }
    if let Some(rest) = name.strip_prefix("v.position_embd.") {
        return Some(format!("vision_tower.position_embedding.{rest}"));
    }
    if let Some(rest) = name.strip_prefix("v.pre_ln.") {
        return Some(format!("vision_tower.pre_ln.{rest}"));
    }
    if let Some(rest) = name.strip_prefix("mm.1.") {
        return Some(format!("vision_projector.fc1.{rest}"));
    }
    if let Some(rest) = name.strip_prefix("mm.2.") {
        return Some(format!("vision_projector.fc2.{rest}"));
    }
    if let Some(rest) = name.strip_prefix("v.blk.") {
        let mut result = format!("vision_tower.blocks.{rest}");
        for (from, to) in [
            (".attn_q.", ".attn.q_proj."),
            (".attn_k.", ".attn.k_proj."),
            (".attn_v.", ".attn.v_proj."),
            (".attn_out.", ".attn.o_proj."),
            (".ffn_up.", ".mlp.fc1."),
            (".ffn_down.", ".mlp.fc2."),
            (".ln1.", ".norm1."),
            (".ln2.", ".norm2."),
        ] {
            if result.contains(from) {
                result = result.replace(from, to);
                break;
            }
        }
        return Some(result);
    }
    Some(name.to_string())
}

/// Map Inkling2 DSpark draft GGUF tensor names.
fn inkling2_dspark_name_to_hf(name: &str) -> Option<String> {
    if let Some(renamed) = rename_global_quant_group(name, "output_norm", "norm") {
        return Some(renamed);
    }
    if let Some(rest) = name.strip_prefix("blk.") {
        let mut result = format!("layers.{rest}");
        for (from, to) in [
            (".attn_k_ctx_norm.", ".self_attn.k_ctx_norm."),
            (".attn_k_ctx.", ".self_attn.k_ctx_proj."),
            (".attn_v_ctx.", ".self_attn.v_ctx_proj."),
            (".attn_q_norm.", ".self_attn.q_norm."),
            (".attn_k_norm.", ".self_attn.k_norm."),
            (".attn_output.", ".self_attn.o_proj."),
            (".attn_norm.", ".input_layernorm."),
            (".attn_q.", ".self_attn.q_proj."),
            (".attn_k.", ".self_attn.k_proj."),
            (".attn_v.", ".self_attn.v_proj."),
            (".ffn_norm.", ".post_attention_layernorm."),
            (".ffn_gate.", ".mlp.gate_proj."),
            (".ffn_up.", ".mlp.up_proj."),
            (".ffn_down.", ".mlp.down_proj."),
        ] {
            if result.contains(from) {
                result = result.replace(from, to);
                break;
            }
        }
        return Some(result);
    }
    Some(name.to_string())
}

pub(crate) fn gguf_name_to_hf_for_metadata(
    name: &str,
    metadata: &HashMap<String, GgufMetaValue>,
) -> Option<String> {
    if is_gemma4_main_gguf(metadata) {
        gemma4_name_to_hf(name)
    } else if is_gemma4_mmproj_gguf(metadata) {
        gemma4_mmproj_name_to_hf(name)
    } else if is_gemma4v_mmproj_gguf(metadata) {
        gemma4v_mmproj_name_to_hf(name)
    } else if is_inkling2_main_gguf(metadata) {
        inkling2_name_to_hf(name)
    } else if is_inkling2_mmproj_gguf(metadata) {
        inkling2_mmproj_name_to_hf(name)
    } else if is_inkling2_dspark_gguf(metadata) {
        inkling2_dspark_name_to_hf(name)
    } else if is_muse_glimmer_main_gguf(metadata) {
        muse_glimmer_name_to_hf(name)
    } else if is_muse_glimmer_mmproj_gguf(metadata) {
        muse_glimmer_mmproj_name_to_hf(name)
    } else if is_muse_glimmer_dflash_gguf(metadata) {
        muse_glimmer_dflash_name_to_hf(name)
    } else if is_clef_main_gguf(metadata) {
        Some(clef_name_to_hf(name, metadata))
    } else if is_qwen35_moe_main_gguf(metadata) {
        Some(qwen35_moe_name_to_hf(name, metadata))
    } else if is_qwen3_moe_main_gguf(metadata) {
        Some(qwen3_moe_name_to_hf(name))
    } else {
        Some(qwen35_name_to_hf(name, metadata))
    }
}

/// A Cloudflare CLEF decision checkpoint: dense Qwen3.5 backbone plus an
/// embedded joint-schema head. `general.architecture = clef` is the only
/// positive signal; the `clef.decision.*` geometry is validated during head
/// extraction, not here, so a truncated header still fails inside the
/// conversion that reads it.
pub(super) fn is_clef_main_gguf(metadata: &HashMap<String, GgufMetaValue>) -> bool {
    metadata
        .get("general.architecture")
        .and_then(GgufMetaValue::as_str)
        == Some("clef")
}

/// CLEF head tensors keep their llama.cpp names verbatim: the backbone rules
/// in [`gguf_name_to_hf`] would mangle them (`dec.blk.2.attn_q.weight` →
/// `dec.blk.2.self_attn.q_proj.weight`), and the joint-head extractor owns the
/// torch-style destination names by fusing q/k/v groups that cannot be
/// expressed as a string rename. Everything else maps through the dense
/// Qwen3.5 table — the `clef.` metadata prefix mirrors `qwen35.*` and the
/// backbone `blk.*` layout is identical.
fn clef_name_to_hf(name: &str, metadata: &HashMap<String, GgufMetaValue>) -> String {
    if name.starts_with("dec.blk.")
        || name.starts_with("decision.")
        || name.starts_with("token_types.")
    {
        return name.to_string();
    }
    qwen35_name_to_hf(name, metadata)
}

const QWEN35_INLINE_MTP_NEXTN_SUFFIXES: [&str; 4] = [
    "nextn.eh_proj.weight",
    "nextn.enorm.weight",
    "nextn.hnorm.weight",
    "nextn.shared_head_norm.weight",
];
pub(super) const QWEN35_INLINE_MTP_INDEX_METADATA: &str =
    "mlx_node.internal.qwen35_inline_mtp_index";

/// Return the final GGUF block index when a Qwen3.5 file carries llama.cpp's
/// inline one-layer MTP layout.
///
/// The architecture metadata alone cannot distinguish a plain final decoder
/// block from an inline draft block. The four `nextn.*` descriptors are the
/// structural witness: when any one is present, require the complete group on
/// `blk.(block_count - 1)` so config synthesis and tensor remapping cannot
/// disagree about whether that block belongs to the main decoder or MTP.
pub(super) fn qwen35_inline_mtp_index(gguf: &GgufFile) -> Result<Option<u64>> {
    let arch = gguf
        .metadata
        .get("general.architecture")
        .and_then(GgufMetaValue::as_str)
        .unwrap_or("");
    if !matches!(arch, "qwen35" | "qwen35moe") {
        return Ok(None);
    }

    let nextn_names = gguf
        .tensors
        .iter()
        .map(|tensor| tensor.name.as_str())
        .filter(|name| name.contains(".nextn."))
        .collect::<Vec<_>>();
    if nextn_names.is_empty() {
        return Ok(None);
    }

    let block_count = gguf
        .metadata
        .get(&format!("{arch}.block_count"))
        .and_then(GgufMetaValue::as_u64)
        .ok_or_else(|| {
            Error::from_reason(format!(
                "Qwen3.5 GGUF carries inline nextn tensors but is missing a positive \
                 '{arch}.block_count'"
            ))
        })?;
    let mtp_index = block_count.checked_sub(1).ok_or_else(|| {
        Error::from_reason(format!(
            "Qwen3.5 GGUF carries inline nextn tensors but '{arch}.block_count' is zero"
        ))
    })?;
    let prefix = format!("blk.{mtp_index}.");
    if let Some(unexpected) = nextn_names.iter().find(|name| !name.starts_with(&prefix)) {
        return Err(Error::from_reason(format!(
            "Qwen3.5 inline MTP tensor '{unexpected}' is outside the final GGUF block \
             '{prefix}*'"
        )));
    }

    for suffix in QWEN35_INLINE_MTP_NEXTN_SUFFIXES {
        let required = format!("{prefix}{suffix}");
        if !gguf.tensors.iter().any(|tensor| tensor.name == required) {
            return Err(Error::from_reason(format!(
                "Qwen3.5 inline MTP block {mtp_index} is incomplete: missing tensor '{required}'"
            )));
        }
    }
    Ok(Some(mtp_index))
}

pub(super) fn apply_qwen35_inline_mtp_config(
    config: &mut serde_json::Value,
    mtp_index: Option<u64>,
) {
    let Some(mtp_index) = mtp_index else {
        return;
    };
    // `block_count` includes the inline MTP block, while the runtime's main
    // decoder length does not. Qwen3.5 checkpoints in the HF ecosystem spell
    // the draft depth as `mtp_num_hidden_layers`; emit the accepted legacy
    // alias too so synthesized standalone configs are portable to readers that
    // use `num_nextn_predict_layers`.
    config["num_hidden_layers"] = serde_json::json!(mtp_index);
    config["mtp_num_hidden_layers"] = serde_json::json!(1);
    config["num_nextn_predict_layers"] = serde_json::json!(1);
    apply_qwen35_layer_types(config);
}

fn apply_qwen35_layer_types(config: &mut serde_json::Value) {
    let Some(num_layers) = config
        .get("num_hidden_layers")
        .and_then(|value| value.as_u64())
    else {
        return;
    };
    let Some(interval) = config
        .get("full_attention_interval")
        .and_then(|value| value.as_u64())
    else {
        return;
    };
    let layer_types = (0..num_layers)
        .map(|index| {
            let full_attention = interval > 0 && (index + 1).is_multiple_of(interval);
            serde_json::Value::String(
                if full_attention {
                    "full_attention"
                } else {
                    "linear_attention"
                }
                .to_string(),
            )
        })
        .collect();
    config["layer_types"] = serde_json::Value::Array(layer_types);
}

fn apply_qwen35_gdn_config(
    config: &mut serde_json::Value,
    metadata: &HashMap<String, GgufMetaValue>,
) {
    let Some(arch) = metadata
        .get("general.architecture")
        .and_then(GgufMetaValue::as_str)
        .filter(|arch| matches!(*arch, "qwen35" | "qwen35moe" | "clef"))
    else {
        return;
    };
    let get = |suffix: &str| {
        metadata
            .get(&format!("{arch}.{suffix}"))
            .and_then(GgufMetaValue::as_u64)
    };
    let mut insert = |key: &str, value: Option<u64>| {
        if let Some(value) = value {
            config[key] = serde_json::json!(value);
        }
    };

    // llama.cpp's Qwen3.5 schema spells the GatedDeltaNet geometry in SSM
    // terms. `time_step_rank` is the value-head count, `group_count` is the
    // key-head count, and `state_size` is the per-head key/value width. The
    // independent `inner_size` is validated before standalone conversion and
    // provides a fallback for older writers that omit `time_step_rank`.
    let state_size = get("ssm.state_size");
    let value_heads = get("ssm.time_step_rank").or_else(|| {
        let inner_size = get("ssm.inner_size")?;
        let state_size = state_size.filter(|value| *value > 0)?;
        inner_size
            .is_multiple_of(state_size)
            .then_some(inner_size / state_size)
    });
    insert("linear_num_value_heads", value_heads);
    insert("linear_num_key_heads", get("ssm.group_count"));
    insert("linear_key_head_dim", state_size);
    insert("linear_value_head_dim", state_size);
    insert("linear_conv_kernel_dim", get("ssm.conv_kernel"));
    insert("full_attention_interval", get("full_attention_interval"));

    if let (Some(rotary), Some(head_dim)) =
        (get("rope.dimension_count"), get("attention.key_length"))
        && rotary > 0
        && head_dim > 0
        && rotary <= head_dim
        && let Some(value) = serde_json::Number::from_f64(rotary as f64 / head_dim as f64)
    {
        config["partial_rotary_factor"] = serde_json::Value::Number(value);
    }
    apply_qwen35_layer_types(config);
}

pub(super) fn validate_qwen35_standalone_geometry(
    metadata: &HashMap<String, GgufMetaValue>,
) -> Result<()> {
    let Some(arch) = metadata
        .get("general.architecture")
        .and_then(GgufMetaValue::as_str)
        .filter(|arch| matches!(*arch, "qwen35" | "qwen35moe" | "clef"))
    else {
        return Ok(());
    };
    let required = |suffix: &str| -> Result<u64> {
        let key = format!("{arch}.{suffix}");
        metadata
            .get(&key)
            .and_then(GgufMetaValue::as_u64)
            .ok_or_else(|| {
                Error::from_reason(format!(
                    "Standalone Qwen3.5 GGUF is missing required GDN geometry metadata '{key}'"
                ))
            })
    };
    let state_size = required("ssm.state_size")?;
    let inner_size = required("ssm.inner_size")?;
    let key_heads = required("ssm.group_count")?;
    let conv_kernel = required("ssm.conv_kernel")?;
    let full_attention_interval = required("full_attention_interval")?;
    if state_size == 0
        || inner_size == 0
        || key_heads == 0
        || conv_kernel == 0
        || full_attention_interval == 0
    {
        return Err(Error::from_reason(format!(
            "Standalone Qwen3.5 GGUF has non-positive GDN geometry: state_size={state_size}, \
             inner_size={inner_size}, group_count={key_heads}, conv_kernel={conv_kernel}, \
             full_attention_interval={full_attention_interval}"
        )));
    }
    let declared_value_heads = metadata
        .get(&format!("{arch}.ssm.time_step_rank"))
        .and_then(GgufMetaValue::as_u64);
    let value_heads = match declared_value_heads {
        Some(value_heads) if value_heads > 0 => value_heads,
        Some(_) => {
            return Err(Error::from_reason(
                "Standalone Qwen3.5 GGUF has non-positive GDN geometry: time_step_rank=0"
                    .to_string(),
            ));
        }
        None if inner_size.is_multiple_of(state_size) => inner_size / state_size,
        None => {
            return Err(Error::from_reason(format!(
                "Standalone Qwen3.5 GGUF cannot derive the value-head count without \
                 ssm.time_step_rank: ssm.inner_size ({inner_size}) is not divisible by \
                 ssm.state_size ({state_size})"
            )));
        }
    };
    let expected_inner = state_size.checked_mul(value_heads).ok_or_else(|| {
        Error::from_reason("Standalone Qwen3.5 GGUF GDN geometry overflows u64".to_string())
    })?;
    if inner_size != expected_inner {
        return Err(Error::from_reason(format!(
            "Standalone Qwen3.5 GGUF has inconsistent GDN geometry: ssm.inner_size={inner_size}, \
             but ssm.state_size ({state_size}) * ssm.time_step_rank ({value_heads}) = \
             {expected_inner}"
        )));
    }
    Ok(())
}

/// Sparse Qwen3.5 layers ship expert stacks plus a shared expert under infixes
/// the dense mapper does not know. Every rule is a dot-delimited infix
/// `replace()`, so the `.scales` / `.biases` sidecars of a quantized expert
/// stack ride along unchanged — the same contract the dense projections rely
/// on. The `blk.` prefix is deliberately left intact: `qwen35_name_to_hf` owns
/// it, and its inline-MTP rewrite has to see the original block index.
fn qwen35_moe_name_to_hf(name: &str, metadata: &HashMap<String, GgufMetaValue>) -> String {
    let mut result = name.to_string();
    if result.starts_with("blk.") {
        // `ffn_gate_inp_shexp` first: the router gate's infix is a prefix of
        // the shared-expert gate's, so the longer form must claim the name
        // before the shorter rule can see it.
        result = result.replace(".ffn_gate_inp_shexp.", ".mlp.shared_expert_gate.");
        result = result.replace(".ffn_gate_inp.", ".mlp.gate.");
        result = result.replace(".ffn_gate_exps.", ".mlp.switch_mlp.gate_proj.");
        result = result.replace(".ffn_up_exps.", ".mlp.switch_mlp.up_proj.");
        result = result.replace(".ffn_down_exps.", ".mlp.switch_mlp.down_proj.");
        result = result.replace(".ffn_gate_shexp.", ".mlp.shared_expert.gate_proj.");
        result = result.replace(".ffn_up_shexp.", ".mlp.shared_expert.up_proj.");
        result = result.replace(".ffn_down_shexp.", ".mlp.shared_expert.down_proj.");
    }
    qwen35_name_to_hf(&result, metadata)
}

/// Sparse Qwen3-MoE layers ship a router gate and 3-D stacked routed experts
/// (no shared expert). Every rule is a dot-delimited infix `replace()`, so the
/// `.scales` / `.biases` sidecars of quantized groups ride along unchanged.
fn qwen3_moe_name_to_hf(name: &str) -> String {
    let mut result = name.to_string();
    if result.starts_with("blk.") {
        result = result.replace(".ffn_gate_inp.", ".mlp.gate.");
        result = result.replace(".ffn_gate_exps.", ".mlp.switch_mlp.gate_proj.");
        result = result.replace(".ffn_up_exps.", ".mlp.switch_mlp.up_proj.");
        result = result.replace(".ffn_down_exps.", ".mlp.switch_mlp.down_proj.");
    }
    gguf_name_to_hf(&result)
}

/// Qwen3.5 GGUFs with inline MTP encode the draft layer as the final block and
/// attach the four nextn projections/norms to that same block. HF/MLX stores
/// those tensors under the mtp prefix, outside the main decoder layer list.
fn qwen35_name_to_hf(name: &str, metadata: &HashMap<String, GgufMetaValue>) -> String {
    // Conversion annotates the in-memory metadata only after validating all
    // four `nextn.*` descriptors. A bare qwen35 block_count is insufficient:
    // files without inline MTP use their final block as an ordinary decoder
    // layer and must retain `model.layers.(N-1)` names.
    let Some(mtp_index) = metadata
        .get(QWEN35_INLINE_MTP_INDEX_METADATA)
        .and_then(GgufMetaValue::as_u64)
    else {
        return gguf_name_to_hf(name);
    };
    let prefix = format!("blk.{mtp_index}.");
    let Some(suffix) = name.strip_prefix(&prefix) else {
        return gguf_name_to_hf(name);
    };

    for (gguf, mlx) in [
        ("nextn.eh_proj", "mtp.fc"),
        ("nextn.enorm", "mtp.pre_fc_norm_embedding"),
        ("nextn.hnorm", "mtp.pre_fc_norm_hidden"),
        ("nextn.shared_head_norm", "mtp.norm"),
    ] {
        if let Some(mapped) = rename_global_quant_group(suffix, gguf, mlx) {
            return mapped;
        }
    }

    let mapped = gguf_name_to_hf(name);
    mapped.replacen(&format!("model.layers.{mtp_index}."), "mtp.layers.0.", 1)
}

/// Remap GGUF tensor name to HuggingFace-style name (standard LLM mapping)
pub fn gguf_name_to_hf(name: &str) -> String {
    // ── Vision encoder (mmproj GGUF) ──────────────────────────────────────
    // Handle vision keys first to avoid LLM mapping conflicts
    // (e.g., vision .attn_qkv. must NOT be mapped to .linear_attn.in_proj_qkv.)

    if name.starts_with("v.blk.") {
        let mut result = name.replacen("v.blk.", "vision_tower.blocks.", 1);
        result = result.replace(".attn_qkv.", ".attn.qkv.");
        result = result.replace(".attn_out.", ".attn.proj.");
        result = result.replace(".ffn_up.", ".mlp.linear_fc1.");
        result = result.replace(".ffn_down.", ".mlp.linear_fc2.");
        result = result.replace(".ln1.", ".norm1.");
        result = result.replace(".ln2.", ".norm2.");
        return result;
    }
    if let Some(suffix) = name.strip_prefix("mm.0.") {
        return format!("vision_tower.merger.linear_fc1.{suffix}");
    }
    if let Some(suffix) = name.strip_prefix("mm.2.") {
        return format!("vision_tower.merger.linear_fc2.{suffix}");
    }
    if name.starts_with("v.post_ln.") {
        return name.replacen("v.post_ln.", "vision_tower.merger.norm.", 1);
    }
    if name.starts_with("v.patch_embd.") {
        return name.replacen("v.patch_embd.", "vision_tower.patch_embed.proj.", 1);
    }
    if name == "v.position_embd.weight" {
        return "vision_tower.pos_embed.weight".to_string();
    }

    // ── LLM mappings ──────────────────────────────────────────────────────

    let mut result = name.to_string();

    // Layer prefix: blk.{n}. → model.layers.{n}.
    if result.starts_with("blk.") {
        result = result.replacen("blk.", "model.layers.", 1);
    }

    // Attention projections
    result = result.replace(".attn_q.", ".self_attn.q_proj.");
    result = result.replace(".attn_k.", ".self_attn.k_proj.");
    result = result.replace(".attn_v.", ".self_attn.v_proj.");
    result = result.replace(".attn_output.", ".self_attn.o_proj.");

    // Attention norms (used by Qwen3.5 full-attention layers)
    result = result.replace(".attn_q_norm.", ".self_attn.q_norm.");
    result = result.replace(".attn_k_norm.", ".self_attn.k_norm.");

    // FFN projections
    result = result.replace(".ffn_gate.", ".mlp.gate_proj.");
    result = result.replace(".ffn_down.", ".mlp.down_proj.");
    result = result.replace(".ffn_up.", ".mlp.up_proj.");

    // Norms
    result = result.replace(".attn_norm.", ".input_layernorm.");
    result = result.replace(".ffn_norm.", ".post_attention_layernorm.");
    result = result.replace(".post_attention_norm.", ".post_attention_layernorm.");

    // Qwen3.5 GatedDeltaNet / linear attention (SSM-like) components
    result = result.replace(".attn_qkv.", ".linear_attn.in_proj_qkv.");
    result = result.replace(".attn_gate.", ".linear_attn.in_proj_z.");
    result = result.replace(".ssm_beta.", ".linear_attn.in_proj_b.");
    result = result.replace(".ssm_alpha.", ".linear_attn.in_proj_a.");
    result = result.replace(".ssm_out.", ".linear_attn.out_proj.");
    result = result.replace(".ssm_conv1d.", ".linear_attn.conv1d.");
    result = result.replace(".ssm_norm.", ".linear_attn.norm.");

    // ssm_dt.bias → linear_attn.dt_bias (no .weight suffix — it's a plain bias)
    if result.contains(".ssm_dt.bias") {
        result = result.replace(".ssm_dt.bias", ".linear_attn.dt_bias");
    }

    // ssm_a → linear_attn.A_log (no .weight suffix)
    if result.ends_with(".ssm_a") {
        result = result.replace(".ssm_a", ".linear_attn.A_log");
    }

    // ── Global layers ───────────────────────────────────────────────────

    // Whole-string renames, so they carry the quant-group suffix explicitly:
    // a quantized `token_embd` / untied `output` ships `.scales`/`.biases`
    // beside `.weight`. `output_norm` stays an exact `.weight` match — norms
    // are never quantized, so it has no group to carry.
    if let Some(renamed) = rename_global_quant_group(&result, "token_embd", "model.embed_tokens") {
        result = renamed;
    } else if result == "output_norm.weight" {
        result = "model.norm.weight".to_string();
    } else if let Some(renamed) = rename_global_quant_group(&result, "output", "lm_head") {
        result = renamed;
    }

    result
}

/// Remap all keys from GGUF names to HuggingFace names. Reject collisions
/// rather than letting `HashMap::collect` silently keep one of two semantic
/// tensors (the failure mode that exposed Gemma4's four-norm mapping gap).
pub(super) fn remap_keys(
    weights: HashMap<String, MxArray>,
    metadata: &HashMap<String, GgufMetaValue>,
) -> Result<HashMap<String, MxArray>> {
    let mut remapped = HashMap::with_capacity(weights.len());
    let mut sources = HashMap::<String, String>::with_capacity(weights.len());
    for (source, value) in weights {
        let Some(dest) = gguf_name_to_hf_for_metadata(&source, metadata) else {
            continue;
        };
        if let Some(previous) = sources.get(&dest) {
            return Err(Error::from_reason(format!(
                "GGUF key remap collision: source tensors '{previous}' and '{source}' both map to '{dest}'"
            )));
        }
        sources.insert(dest.clone(), source);
        remapped.insert(dest, value);
    }
    Ok(remapped)
}

fn square_side_for_chw(flat_dim: i64, key: &str) -> Result<i64> {
    const CHANNELS: i64 = 3;
    if flat_dim <= 0 || flat_dim % CHANNELS != 0 {
        return Err(Error::from_reason(format!(
            "Gemma4 mmproj tensor '{key}' has flattened dimension {flat_dim}; expected 3 * side * side"
        )));
    }
    let spatial = flat_dim / CHANNELS;
    let side = (spatial as f64).sqrt() as i64;
    if side * side != spatial {
        return Err(Error::from_reason(format!(
            "Gemma4 mmproj tensor '{key}' has flattened dimension {flat_dim}; {spatial} pixels is not square"
        )));
    }
    Ok(side)
}

/// GGUF stores Gemma4's flattened image patch state in CHW order, while the
/// unified MLX/HF checkpoint consumes HWC-flattened values. It also stores the
/// two position tables as `[2, positions, hidden]`, versus
/// `[positions, 2, hidden]` in the checkpoint. Apply only to the positively
/// identified Gemma4 unified mmproj so other CLIP/Qwen layouts stay unchanged.
pub(super) fn fixup_gemma4_mmproj_layout(
    weights: &mut HashMap<String, MxArray>,
    metadata: &HashMap<String, GgufMetaValue>,
) -> Result<()> {
    if !is_gemma4_mmproj_gguf(metadata) {
        return Ok(());
    }

    let patch_key = "model.vision_embedder.patch_dense.weight";
    if let Some(weight) = weights.remove(patch_key) {
        let shape = weight.shape()?.to_vec();
        if shape.len() != 2 {
            return Err(Error::from_reason(format!(
                "Gemma4 mmproj tensor '{patch_key}' must be 2-D, got {shape:?}"
            )));
        }
        let (out, flat) = (shape[0], shape[1]);
        let side = square_side_for_chw(flat, patch_key)?;
        let transformed = weight
            .reshape(&[out, 3, side, side])?
            .transpose(Some(&[0, 2, 3, 1]))?
            .reshape(&[out, flat])?;
        weights.insert(patch_key.to_string(), transformed);
    }

    for key in [
        "model.vision_embedder.patch_ln1.weight",
        "model.vision_embedder.patch_ln1.bias",
    ] {
        if let Some(value) = weights.remove(key) {
            let shape = value.shape()?.to_vec();
            if shape.len() != 1 {
                return Err(Error::from_reason(format!(
                    "Gemma4 mmproj tensor '{key}' must be 1-D, got {shape:?}"
                )));
            }
            let flat = shape[0];
            let side = square_side_for_chw(flat, key)?;
            let transformed = value
                .reshape(&[3, side, side])?
                .transpose(Some(&[1, 2, 0]))?
                .reshape(&[flat])?;
            weights.insert(key.to_string(), transformed);
        }
    }

    let position_key = "model.vision_embedder.pos_embedding";
    if let Some(position) = weights.remove(position_key) {
        let shape = position.shape()?.to_vec();
        if shape.len() != 3 || shape[0] != 2 {
            return Err(Error::from_reason(format!(
                "Gemma4 mmproj tensor '{position_key}' must have shape [2, positions, hidden], got {shape:?}"
            )));
        }
        weights.insert(
            position_key.to_string(),
            position.transpose(Some(&[1, 0, 2]))?,
        );
    }

    Ok(())
}

/// GGUF stores the `gemma4v` tower's patch projection as the conv kernel
/// `[patch_w, patch_h, channels, hidden]` in ggml dim order, which
/// `parse_gguf` already reverses into row-major `[hidden, channels, patch_h,
/// patch_w]` (see `GgufTensorInfo::mlx_shape`). The checkpoint's `input_proj`
/// is a `Linear` over HWC-flattened patches — `[hidden, patch*patch*channels]`
/// with the channel index varying fastest — so the fixup is the same
/// (0,2,3,1)-transpose-then-flatten the unified CHW→HWC path applies.
///
/// The position table is stored `[hidden, positions, 2]` in ggml order, which
/// reverses to `[2, positions, hidden]` — already the checkpoint's
/// `position_embedding_table` layout, so it only needs a shape check. Every
/// other `gemma4v` tensor is a 1-D/2-D passthrough.
pub(super) fn fixup_gemma4v_mmproj_layout(
    weights: &mut HashMap<String, MxArray>,
    metadata: &HashMap<String, GgufMetaValue>,
) -> Result<()> {
    if !is_gemma4v_mmproj_gguf(metadata) {
        return Ok(());
    }

    let patch_key = "model.vision_tower.patch_embedder.input_proj.weight";
    if let Some(weight) = weights.remove(patch_key) {
        let shape = weight.shape()?.to_vec();
        if shape.len() != 4 {
            return Err(Error::from_reason(format!(
                "Gemma4v mmproj tensor '{patch_key}' must be 4-D [hidden, channels, patch_h, patch_w], got {shape:?}"
            )));
        }
        let (out, channels, patch_h, patch_w) = (shape[0], shape[1], shape[2], shape[3]);
        let transformed = weight
            .transpose(Some(&[0, 2, 3, 1]))?
            .reshape(&[out, patch_h * patch_w * channels])?;
        weights.insert(patch_key.to_string(), transformed);
    }

    let position_key = "model.vision_tower.patch_embedder.position_embedding_table";
    if let Some(position) = weights.get(position_key) {
        let shape = position.shape()?.to_vec();
        if shape.len() != 3 || shape[0] != 2 {
            return Err(Error::from_reason(format!(
                "Gemma4v mmproj tensor '{position_key}' must have shape [2, positions, hidden], got {shape:?}"
            )));
        }
    }

    Ok(())
}

/// Post-process weights after remapping to fix shapes/values that differ between GGUF and HF.
///
/// - conv1d.weight: GGUF stores 2D [C, K] → reshape to [C, K, 1] (model expectation)
/// - Norm weights: GGUF stores delta from 1.0 (like unsanitized HF) → add +1.0
///   Applies to input_layernorm, post_attention_layernorm, q_norm, k_norm, final_norm,
///   but NOT linear_attn.norm (stored with final values, no shift needed).
pub(super) fn fixup_shapes(weights: &mut HashMap<String, MxArray>) -> Result<()> {
    // Fix conv1d shapes
    let conv1d_keys: Vec<String> = weights
        .keys()
        .filter(|k| k.contains("conv1d.weight"))
        .cloned()
        .collect();

    for key in conv1d_keys {
        if let Some(arr) = weights.remove(&key) {
            let ndim = arr.ndim()?;
            if ndim == 2 {
                let c = arr.shape_at(0)?;
                let k = arr.shape_at(1)?;
                let reshaped = arr.reshape(&[c, k, 1])?;
                info!("Reshaped {key}: [{c}, {k}] → [{c}, {k}, 1]");
                weights.insert(key, reshaped);
            } else {
                weights.insert(key, arr);
            }
        }
    }

    // Stack Conv3d patch_embed weights: GGUF stores two 4D temporal slices as
    // proj.weight [out, in, kH, kW] and proj.weight.1 [out, in, kH, kW].
    // MLX Conv3d expects 5D [out, kD, kH, kW, in]. Stack and transpose.
    let w0_key = "vision_tower.patch_embed.proj.weight".to_string();
    let w1_key = "vision_tower.patch_embed.proj.weight.1".to_string();
    if weights.contains_key(&w0_key) && weights.contains_key(&w1_key) {
        let w0 = weights.remove(&w0_key).ok_or_else(|| {
            Error::from_reason(format!("'{w0_key}' vanished from the weight map"))
        })?;
        let w1 = weights.remove(&w1_key).ok_or_else(|| {
            Error::from_reason(format!("'{w1_key}' vanished from the weight map"))
        })?;
        // Stack: 2x [out, in, kH, kW] → [out, in, kH, kW, 2]
        let stacked = MxArray::stack(vec![&w0, &w1], Some(4))?;
        // Transpose [0, 4, 2, 3, 1]: [out, in, kH, kW, 2] → [out, 2, kH, kW, in]
        let conv3d = stacked.transpose(Some(&[0, 4, 2, 3, 1]))?;
        info!("Stacked patch_embed.proj.weight + weight.1 into Conv3d 5D");
        weights.insert(w0_key, conv3d);
    }

    // NOTE: GGUF stores actual trained norm weights (not deltas from 1.0).
    // The +1.0 shift is handled by persistence.rs sanitize_weights() when
    // it detects unsanitized HF checkpoints (MTP weights or wrong conv1d axis).
    // We do NOT apply it here — the GGUF values are the correct final values.

    Ok(())
}

/// Reshape the sparse Qwen3.5 shared-expert gate to the container's rank.
///
/// llama.cpp's `qwen35moe` writer stores `ffn_gate_inp_shexp.weight` as a bare
/// 1-D `[hidden]` vector, while the MLX block holds it as a `Linear(hidden, 1)`
/// whose `set_weight` accepts exactly `[1, hidden]` — a 1-D array fails the
/// load with "Weight shape mismatch: expected [1, hidden]". The reshape is
/// rank-preserving, so only the 1-D form is touched: a writer that already
/// emits the 2-D row stays byte-identical, and a quantized group is left alone
/// because the loader reads it through `try_build_ql` (reshaping its packed
/// `.weight` while its `.scales` stayed put would divorce the pair).
pub(super) fn fixup_qwen35_moe_shared_expert_gate(
    weights: &mut HashMap<String, MxArray>,
    metadata: &HashMap<String, GgufMetaValue>,
) -> Result<()> {
    if !is_qwen35_moe_main_gguf(metadata) {
        return Ok(());
    }

    let keys: Vec<String> = weights
        .keys()
        .filter(|key| key.ends_with(".mlp.shared_expert_gate.weight"))
        .filter(|key| {
            let prefix = key.strip_suffix(".weight").unwrap_or(key);
            !weights.contains_key(&format!("{prefix}.scales"))
        })
        .cloned()
        .collect();
    for key in keys {
        if let Some(arr) = weights.remove(&key) {
            let ndim = arr.ndim()?;
            if ndim == 1 {
                let hidden = arr.shape_at(0)?;
                let reshaped = arr.reshape(&[1, hidden])?;
                info!("Reshaped {key}: [{hidden}] → [1, {hidden}]");
                weights.insert(key, reshaped);
            } else {
                weights.insert(key, arr);
            }
        }
    }

    Ok(())
}

/// Re-interleave a 1D array from deinterleaved [even, odd] → interleaved [h0, h1, h2, ...]
fn reinterleave_1d(arr: &MxArray, n_heads: i64) -> Result<MxArray> {
    let half = n_heads / 2;
    // arr = [h0, h2, h4, ..., h1, h3, h5, ...]
    // result = [h0, h1, h2, h3, ...]
    let even = arr.slice(&[0], &[half])?; // first half = even heads
    let odd = arr.slice(&[half], &[n_heads])?; // second half = odd heads
    // Stack [even, odd] → [n_heads/2, 2] → reshape [n_heads]
    let stacked = MxArray::stack(vec![&even, &odd], Some(1))?; // [half, 2]
    stacked.reshape(&[n_heads])
}

/// Re-interleave rows of a 2D array from deinterleaved head order.
/// Groups of head_dim rows: [even_heads, odd_heads] → [h0, h1, h2, ...]
fn reinterleave_rows(arr: &MxArray, n_heads: i64, head_dim: i64) -> Result<MxArray> {
    let cols = arr.shape_at(1)?;
    let half = n_heads / 2;
    // Reshape to [n_heads, head_dim, cols]
    let grouped = arr.reshape(&[n_heads, head_dim, cols])?;
    // grouped = [even_h0, even_h1, ..., odd_h0, odd_h1, ...]
    let even = grouped.slice(&[0, 0, 0], &[half, head_dim, cols])?;
    let odd = grouped.slice(&[half, 0, 0], &[n_heads, head_dim, cols])?;
    // Stack to [half, 2, head_dim, cols]
    let stacked = MxArray::stack(vec![&even, &odd], Some(1))?;
    // Reshape to [n_heads * head_dim, cols]
    stacked.reshape(&[n_heads * head_dim, cols])
}

/// Re-interleave columns of a 2D array from deinterleaved head order.
fn reinterleave_cols(arr: &MxArray, n_heads: i64, head_dim: i64) -> Result<MxArray> {
    // Transpose, reinterleave rows, transpose back
    let transposed = arr.transpose(None)?;
    let fixed = reinterleave_rows(&transposed, n_heads, head_dim)?;
    fixed.transpose(None)
}

/// Fix Qwen3.5 GatedDeltaNet (linear attention) tensors.
///
/// GGUF (llama.cpp) deinterleaves head dimensions for the value/state head axis
/// (linear_num_value_heads). This function re-interleaves them back to HF order.
/// Also converts ssm_a from `-exp(A_log)` back to `A_log`.
pub(super) fn fixup_qwen35_linear_attn(
    weights: &mut HashMap<String, MxArray>,
    metadata: &HashMap<String, GgufMetaValue>,
    preserve_tiled_layout: bool,
) -> Result<()> {
    // Detect Qwen3.5 by checking for linear attention weights
    let has_linear_attn = weights.keys().any(|k| k.contains("linear_attn."));
    if !has_linear_attn {
        return Ok(());
    }

    if preserve_tiled_layout {
        // The fused GDN runtime consumes llama.cpp's tiled value-head order
        // directly. Only ssm_a's numeric representation differs: GGUF stores
        // -exp(A_log), while the model keeps A_log and applies -exp at runtime.
        let keys = weights
            .keys()
            .filter(|key| key.ends_with("linear_attn.A_log"))
            .cloned()
            .collect::<Vec<_>>();
        for key in keys {
            if let Some(arr) = weights.remove(&key) {
                weights.insert(key, arr.negative_cpu()?.log_cpu()?);
            }
        }
        return Ok(());
    }

    // Get value head dimensions from GGUF metadata
    let arch = metadata
        .get("general.architecture")
        .and_then(|v| v.as_str())
        .unwrap_or("");

    // ssm.state_size = value_head_dim (128)
    // ssm.inner_size = total state dimension (n_value_heads * value_head_dim = 4096)
    // ssm.group_count = n_key_heads (16)
    let value_head_dim = metadata
        .get(&format!("{arch}.ssm.state_size"))
        .and_then(|v| v.as_u64())
        .unwrap_or(128) as i64;

    let ssm_inner_size = metadata
        .get(&format!("{arch}.ssm.inner_size"))
        .and_then(|v| v.as_u64())
        .unwrap_or(4096) as i64;

    let n_value_heads = ssm_inner_size / value_head_dim;
    let head_dim = value_head_dim;

    // Q+K dim: first part of qkv that doesn't need reinterleaving
    let qk_dim = weights
        .iter()
        .find(|(k, _)| k.contains("linear_attn.in_proj_qkv.weight"))
        .and_then(|(_, arr)| {
            let total = arr.shape_at(0).ok()?;
            let v_dim = n_value_heads * head_dim;
            Some(total - v_dim)
        })
        .unwrap_or(4096);

    info!(
        "Qwen3.5 linear attention fixup: n_value_heads={}, head_dim={}, qk_dim={}",
        n_value_heads, head_dim, qk_dim
    );

    if n_value_heads < 2 {
        return Ok(());
    }

    // Process each layer's linear attention tensors
    let layer_keys: Vec<String> = weights
        .keys()
        .filter(|k| k.contains("linear_attn."))
        .cloned()
        .collect();

    for key in &layer_keys {
        // A_log: deinterleave + convert from -exp(A_log) back to A_log
        if key.ends_with("linear_attn.A_log") {
            if let Some(arr) = weights.remove(key) {
                let reinterleaved = reinterleave_1d(&arr, n_value_heads)?;
                // Convert: A_log = log(-ssm_a) since GGUF stores -exp(A_log)
                let neg = reinterleaved.negative_cpu()?;
                let a_log = neg.log_cpu()?;
                info!("Fixed {key}: re-interleaved + log(-x)");
                weights.insert(key.clone(), a_log);
            }
            continue;
        }

        // dt_bias: deinterleave only
        if key.ends_with("linear_attn.dt_bias") {
            if let Some(arr) = weights.remove(key) {
                let fixed = reinterleave_1d(&arr, n_value_heads)?;
                info!("Fixed {key}: re-interleaved");
                weights.insert(key.clone(), fixed);
            }
            continue;
        }

        // in_proj_a, in_proj_b: deinterleave rows (n_value_heads rows of 1 element group)
        if key.ends_with("in_proj_a.weight") || key.ends_with("in_proj_b.weight") {
            if let Some(arr) = weights.remove(key) {
                let fixed = reinterleave_rows(&arr, n_value_heads, 1)?;
                info!("Fixed {key}: row re-interleave ({n_value_heads} heads)");
                weights.insert(key.clone(), fixed);
            }
            continue;
        }

        // in_proj_z: deinterleave rows (n_value_heads heads of head_dim rows)
        if key.ends_with("in_proj_z.weight") {
            if let Some(arr) = weights.remove(key) {
                let fixed = reinterleave_rows(&arr, n_value_heads, head_dim)?;
                info!("Fixed {key}: row re-interleave ({n_value_heads} x {head_dim})");
                weights.insert(key.clone(), fixed);
            }
            continue;
        }

        // out_proj: deinterleave columns (n_value_heads heads of head_dim cols)
        if key.ends_with("out_proj.weight") && key.contains("linear_attn.") {
            if let Some(arr) = weights.remove(key) {
                let fixed = reinterleave_cols(&arr, n_value_heads, head_dim)?;
                info!("Fixed {key}: column re-interleave ({n_value_heads} x {head_dim})");
                weights.insert(key.clone(), fixed);
            }
            continue;
        }

        // in_proj_qkv: deinterleave only the V portion rows
        if key.ends_with("in_proj_qkv.weight") {
            if let Some(arr) = weights.remove(key) {
                let total_rows = arr.shape_at(0)?;
                let v_rows = total_rows - qk_dim;
                if v_rows > 0 && v_rows == n_value_heads * head_dim {
                    let cols = arr.shape_at(1)?;
                    let qk_part = arr.slice(&[0, 0], &[qk_dim, cols])?;
                    let v_part = arr.slice(&[qk_dim, 0], &[total_rows, cols])?;
                    let v_part_2d = v_part.reshape(&[v_rows, cols])?;
                    let v_fixed = reinterleave_rows(&v_part_2d, n_value_heads, head_dim)?;
                    let fixed = MxArray::concatenate(&qk_part, &v_fixed, 0)?;
                    info!("Fixed {key}: V portion row re-interleave (qk={qk_dim}, v={v_rows})");
                    weights.insert(key.clone(), fixed);
                } else {
                    weights.insert(key.clone(), arr);
                }
            }
            continue;
        }

        // conv1d: deinterleave only the V portion rows (same split as qkv)
        if key.ends_with("conv1d.weight") && key.contains("linear_attn.") {
            if let Some(arr) = weights.remove(key) {
                let total_rows = arr.shape_at(0)?;
                let v_rows = total_rows - qk_dim;
                if v_rows > 0 && v_rows == n_value_heads * head_dim {
                    // conv1d is [C, K, 1] after reshape
                    let kernel = arr.shape_at(1)?;
                    let last_dim = if arr.ndim()? == 3 {
                        arr.shape_at(2)?
                    } else {
                        1
                    };
                    // Reshape to [C, K*last_dim] for row reinterleave
                    let flat = arr.reshape(&[total_rows, kernel * last_dim])?;
                    let flat_cols = kernel * last_dim;
                    let qk_part = flat.slice(&[0, 0], &[qk_dim, flat_cols])?;
                    let v_part = flat.slice(&[qk_dim, 0], &[total_rows, flat_cols])?;
                    let v_fixed = reinterleave_rows(&v_part, n_value_heads, head_dim)?;
                    let fixed = MxArray::concatenate(&qk_part, &v_fixed, 0)?;
                    // Reshape back
                    let result = fixed.reshape(&[total_rows, kernel, last_dim])?;
                    info!("Fixed {key}: V portion row re-interleave");
                    weights.insert(key.clone(), result);
                } else {
                    weights.insert(key.clone(), arr);
                }
            }
            continue;
        }
    }

    Ok(())
}

// ── CLEF joint-schema head extraction ────────────────────────────────────────

/// Resolve one CLEF head tensor to a dense floating array. Dense blocks
/// (biases, norms, `decision.scales`) pass through; packed affine groups
/// (every published CLEF head weight is Q8_0) are dequantized through
/// `mlx_dequantize`, synthesizing the `.biases` companion a symmetric ggml
/// block leaves implicit (`w = scale * (q - Z)`, Z = 128 for Q8_0).
/// Asymmetric blocks (Q4_1 / Q5_1) carry their own `.biases`; anything else —
/// including a future K-quant head weight — is rejected rather than silently
/// imported as a dense-looking tensor the head loader would reject anyway.
fn clef_dense_tensor(
    weights: &mut HashMap<String, MxArray>,
    gguf: &GgufFile,
    name: &str,
) -> Result<MxArray> {
    let weight = weights
        .remove(name)
        .ok_or_else(|| Error::from_reason(format!("CLEF GGUF is missing head tensor '{name}'")))?;
    let info = gguf
        .tensors
        .iter()
        .find(|tensor| tensor.name == name)
        .ok_or_else(|| {
            Error::from_reason(format!(
                "CLEF GGUF tensor '{name}' loaded but has no descriptor"
            ))
        })?;
    let Some(profile) = SourceQuantProfile::for_gguf_type(info.tensor_type) else {
        if info.tensor_type.is_quantized() {
            return Err(Error::from_reason(format!(
                "CLEF head tensor '{name}' uses {}, which the dense joint head cannot import; \
                 use a checkpoint whose head stays in affine ggml blocks",
                info.tensor_type.name()
            )));
        }
        return Ok(weight);
    };
    if profile.mode != "affine" {
        return Err(Error::from_reason(format!(
            "CLEF head tensor '{name}' uses {}, which dequantizes only through the {} mode; \
             the dense joint head requires affine-compatible ggml blocks",
            info.tensor_type.name(),
            profile.mode
        )));
    }
    // load_quantized_tensor writes sidecars as '{prefix}.scales' / '.biases'
    // where prefix is the tensor name minus its '.weight' suffix.
    let base = name.strip_suffix(".weight").unwrap_or(name);
    let scales_name = format!("{base}.scales");
    let scales = weights.remove(&scales_name).ok_or_else(|| {
        Error::from_reason(format!(
            "CLEF packed head tensor '{name}' lost its '{scales_name}' companion"
        ))
    })?;
    let biases_name = format!("{base}.biases");
    let biases = match weights.remove(&biases_name) {
        Some(biases) => biases,
        None => {
            let zero_point = profile.symmetric_zero_point.ok_or_else(|| {
                Error::from_reason(format!(
                    "CLEF packed head tensor '{name}' has no '{biases_name}' and no symmetric zero point to derive it from"
                ))
            })?;
            scales.mul_scalar_cpu(-f64::from(zero_point))?
        }
    };
    MxArray::dequantize_cpu(
        &weight,
        &scales,
        Some(&biases),
        profile.group_size,
        profile.bits,
        "affine",
    )
    .map_err(|e| {
        Error::from_reason(format!(
            "dequantize failed for CLEF head tensor '{name}': {}",
            e.reason
        ))
    })
}

/// Fuse a split q/k/v projection into the head's torch-style `in_proj`
/// `[3*width, width]` packing (nn.MultiheadAttention order).
fn clef_fused_attention(
    weights: &mut HashMap<String, MxArray>,
    gguf: &GgufFile,
    names: &str,
    dest: &str,
    head: &mut HashMap<String, MxArray>,
) -> Result<()> {
    let q = clef_dense_tensor(weights, gguf, &format!("{names}_q.weight"))?;
    let k = clef_dense_tensor(weights, gguf, &format!("{names}_k.weight"))?;
    let v = clef_dense_tensor(weights, gguf, &format!("{names}_v.weight"))?;
    head.insert(
        format!("{dest}.in_proj_weight"),
        MxArray::concatenate_many(vec![&q, &k, &v], Some(0))?,
    );
    let qb = clef_dense_tensor(weights, gguf, &format!("{names}_q.bias"))?;
    let kb = clef_dense_tensor(weights, gguf, &format!("{names}_k.bias"))?;
    let vb = clef_dense_tensor(weights, gguf, &format!("{names}_v.bias"))?;
    head.insert(
        format!("{dest}.in_proj_bias"),
        MxArray::concatenate_many(vec![&qb, &kb, &vb], Some(0))?,
    );
    let ow = clef_dense_tensor(weights, gguf, &format!("{names}_o.weight"))?;
    head.insert(format!("{dest}.out_proj.weight"), ow);
    let ob = clef_dense_tensor(weights, gguf, &format!("{names}_o.bias"))?;
    head.insert(format!("{dest}.out_proj.bias"), ob);
    Ok(())
}

fn clef_copy_norm(
    weights: &mut HashMap<String, MxArray>,
    gguf: &GgufFile,
    src: &str,
    dest: &str,
    head: &mut HashMap<String, MxArray>,
) -> Result<()> {
    head.insert(
        format!("{dest}.weight"),
        clef_dense_tensor(weights, gguf, &format!("{src}.weight"))?,
    );
    head.insert(
        format!("{dest}.bias"),
        clef_dense_tensor(weights, gguf, &format!("{src}.bias"))?,
    );
    Ok(())
}

fn clef_copy_linear(
    weights: &mut HashMap<String, MxArray>,
    gguf: &GgufFile,
    src: &str,
    dest: &str,
    bias: bool,
    head: &mut HashMap<String, MxArray>,
) -> Result<()> {
    head.insert(
        format!("{dest}.weight"),
        clef_dense_tensor(weights, gguf, &format!("{src}.weight"))?,
    );
    if bias {
        head.insert(
            format!("{dest}.bias"),
            clef_dense_tensor(weights, gguf, &format!("{src}.bias"))?,
        );
    }
    Ok(())
}

/// Split `dec.*` / `decision.*` / `token_types.*` tensors out of the backbone
/// weight map into the torch-style `joint_head` layout the CLEF loader reads,
/// and synthesize `joint_head_config.json` from the `clef.decision.*`
/// metadata plus tensor geometry.
///
/// `decision.scales` stores the head's three runtime constants in their
/// POST-transform form — `exp(logit_scale)` for the two prior/joint scales
/// and `sigmoid(residual_gate)` for the gate — while the checkpoint layout
/// stores raw parameters that `JointHead::forward` transforms itself. Values
/// verified against Cloudflare's published clef-flash checkpoint
/// (exp(2.296875) = 9.943, sigmoid(-2) = 0.1192).
pub(super) fn extract_clef_head_assets(
    weights: &mut HashMap<String, MxArray>,
    gguf: &GgufFile,
) -> Result<Option<(HashMap<String, MxArray>, serde_json::Value)>> {
    if !is_clef_main_gguf(&gguf.metadata) {
        return Ok(None);
    }
    if !weights.keys().any(|key| key.starts_with("dec.")) {
        return Err(Error::from_reason(
            "CLEF GGUF carries no 'dec.*' decision-head tensors".to_string(),
        ));
    }
    let meta_u64 = |key: &str, what: &str| -> Result<u64> {
        gguf.metadata
            .get(key)
            .and_then(GgufMetaValue::as_u64)
            .ok_or_else(|| Error::from_reason(format!("CLEF GGUF is missing '{key}' ({what})")))
    };
    let routing_layers =
        meta_u64("clef.decision.routing_block_count", "routing layer count")? as usize;
    let head_layers = meta_u64("clef.decision.block_count", "head layer count")? as usize;
    let heads = meta_u64("clef.decision.head_count", "head attention count")? as i64;
    let hidden_size = meta_u64("clef.embedding_length", "backbone hidden size")? as i64;
    if routing_layers + head_layers > 64 {
        return Err(Error::from_reason(
            "CLEF GGUF declares more than 64 decision-head blocks".to_string(),
        ));
    }

    let mut head: HashMap<String, MxArray> = HashMap::new();

    // Routing ("evidence") layers: cross-attention only, query over options
    // attending to fields, plus a feed-forward. GGUF norms map to the head's
    // query/memory/feedforward norms respectively.
    for i in 0..routing_layers {
        let src = format!("dec.blk.{i}");
        let dest = format!("evidence_layers.{i}");
        clef_copy_norm(
            weights,
            gguf,
            &format!("{src}.cross_attn_norm"),
            &format!("{dest}.query_norm"),
            &mut head,
        )?;
        clef_copy_norm(
            weights,
            gguf,
            &format!("{src}.cross_attn_norm_kv"),
            &format!("{dest}.memory_norm"),
            &mut head,
        )?;
        clef_fused_attention(
            weights,
            gguf,
            &format!("{src}.cross_attn"),
            &format!("{dest}.attention"),
            &mut head,
        )?;
        clef_copy_norm(
            weights,
            gguf,
            &format!("{src}.ffn_norm"),
            &format!("{dest}.feedforward_norm"),
            &mut head,
        )?;
        clef_copy_linear(
            weights,
            gguf,
            &format!("{src}.ffn_up"),
            &format!("{dest}.feedforward.0"),
            true,
            &mut head,
        )?;
        clef_copy_linear(
            weights,
            gguf,
            &format!("{src}.ffn_down"),
            &format!("{dest}.feedforward.3"),
            true,
            &mut head,
        )?;
    }

    // Scoring layers: full transformer decoder blocks — self-attention over
    // field anchors, cross-attention to the routed options, then the FFN.
    for i in 0..head_layers {
        let src = format!("dec.blk.{}", routing_layers + i);
        let dest = format!("layers.{i}");
        clef_copy_norm(
            weights,
            gguf,
            &format!("{src}.attn_norm"),
            &format!("{dest}.norm1"),
            &mut head,
        )?;
        clef_fused_attention(
            weights,
            gguf,
            &format!("{src}.attn"),
            &format!("{dest}.self_attn"),
            &mut head,
        )?;
        clef_copy_norm(
            weights,
            gguf,
            &format!("{src}.cross_attn_norm"),
            &format!("{dest}.norm2"),
            &mut head,
        )?;
        clef_fused_attention(
            weights,
            gguf,
            &format!("{src}.cross_attn"),
            &format!("{dest}.multihead_attn"),
            &mut head,
        )?;
        clef_copy_norm(
            weights,
            gguf,
            &format!("{src}.ffn_norm"),
            &format!("{dest}.norm3"),
            &mut head,
        )?;
        clef_copy_linear(
            weights,
            gguf,
            &format!("{src}.ffn_up"),
            &format!("{dest}.linear1"),
            true,
            &mut head,
        )?;
        clef_copy_linear(
            weights,
            gguf,
            &format!("{src}.ffn_down"),
            &format!("{dest}.linear2"),
            true,
            &mut head,
        )?;
    }

    // Global tensors: norms keep their names, projections lose the `proj_`
    // infix, the scorer becomes the two-layer residual scorer, `token_types`
    // becomes the type embedding table, and `decision.scales` splits back
    // into the head's three raw scalar parameters.
    clef_copy_norm(
        weights,
        gguf,
        "decision.hidden_norm",
        "hidden_norm",
        &mut head,
    )?;
    clef_copy_norm(
        weights,
        gguf,
        "decision.field_norm",
        "field_norm",
        &mut head,
    )?;
    clef_copy_norm(
        weights,
        gguf,
        "decision.option_norm",
        "option_norm",
        &mut head,
    )?;
    clef_copy_norm(
        weights,
        gguf,
        "decision.option_summary_norm",
        "option_summary_norm",
        &mut head,
    )?;
    for (src, dest) in [
        ("decision.proj_memory", "memory_projection"),
        ("decision.proj_question", "question_projection"),
        (
            "decision.proj_option_question",
            "option_question_projection",
        ),
        ("decision.proj_global", "global_projection"),
        ("decision.proj_option_context", "option_context_projection"),
        ("decision.proj_option_lexical", "option_lexical_projection"),
    ] {
        clef_copy_linear(weights, gguf, src, dest, false, &mut head)?;
    }
    let type_embedding = clef_dense_tensor(weights, gguf, "token_types.weight")?;
    head.insert("type_embedding.weight".to_string(), type_embedding);

    clef_copy_linear(
        weights,
        gguf,
        "decision.scorer",
        "residual_scorer.0",
        true,
        &mut head,
    )?;
    // GGUF stores scorer_out.weight as a bare [width] vector; the head's
    // second residual layer is a Linear(width, 1) expecting [1, width].
    let scorer_out_w = clef_dense_tensor(weights, gguf, "decision.scorer_out.weight")?;
    let scorer_out_w = if scorer_out_w.ndim()? == 1 {
        scorer_out_w.reshape(&[1, scorer_out_w.shape_at(0)?])?
    } else {
        scorer_out_w
    };
    head.insert("residual_scorer.3.weight".to_string(), scorer_out_w);
    let scorer_out_b = clef_dense_tensor(weights, gguf, "decision.scorer_out.bias")?;
    head.insert("residual_scorer.3.bias".to_string(), scorer_out_b);

    let scales = clef_dense_tensor(weights, gguf, "decision.scales")?;
    let raw: Vec<f32> = scales.astype(DType::Float32)?.to_float32()?.to_vec();
    if raw.len() != 3 {
        return Err(Error::from_reason(format!(
            "CLEF 'decision.scales' must hold exactly 3 values, got {}",
            raw.len()
        )));
    }
    // Invert the exporter's parameterization: scales are exp()-ed and the
    // gate is sigmoid()-ed in the GGUF, so the stored checkpoint wants
    // ln(scale) and logit(gate). Clamp the gate into (0, 1) so a saturated
    // value cannot turn into inf.
    let s0 = f64::from(raw[0]);
    let s1 = f64::from(raw[1]);
    let gate = f64::from(raw[2]).clamp(1e-7, 1.0 - 1e-7);
    head.insert(
        "prior_logit_scale".to_string(),
        MxArray::scalar_float(s0.ln())?,
    );
    head.insert(
        "joint_logit_scale".to_string(),
        MxArray::scalar_float(s1.ln())?,
    );
    head.insert(
        "residual_gate".to_string(),
        MxArray::scalar_float((gate / (1.0 - gate)).ln())?,
    );

    // Width and feed-forward come from tensor geometry (the header carries no
    // decision.embedding_length / feed_forward field).
    let width = head
        .get("field_norm.weight")
        .ok_or_else(|| Error::from_reason("CLEF head lost field_norm.weight".to_string()))?
        .shape_at(0)?;
    let feedforward_source = if routing_layers > 0 {
        "evidence_layers.0.feedforward.0.weight"
    } else {
        "layers.0.linear1.weight"
    };
    let feedforward = head
        .get(feedforward_source)
        .ok_or_else(|| Error::from_reason(format!("CLEF head lost '{feedforward_source}'")))?
        .shape_at(0)?;

    let leftovers: Vec<String> = weights
        .keys()
        .filter(|key| {
            key.starts_with("dec.blk.")
                || key.starts_with("decision.")
                || key.starts_with("token_types.")
        })
        .cloned()
        .collect();
    if let Some(extra) = leftovers.first() {
        return Err(Error::from_reason(format!(
            "Unmapped CLEF head tensor '{extra}' ({} leftovers total); extend the joint-head rename table",
            leftovers.len()
        )));
    }

    let config = serde_json::json!({
        "hidden_size": hidden_size,
        "width": width,
        "routing_layers": routing_layers,
        "layers": head_layers,
        "heads": heads,
        "feedforward": feedforward,
    });
    Ok(Some((head, config)))
}

/// Find an imported K-quant tensor that the Qwen3.5 GGUF layout fixup would
/// have to reorder as a dense array.
///
/// K-quant storage is a three-array group: packed codes in `.weight` and the
/// ggml block scales in `.scales` / `.biases`. The dense Qwen3.5 fixup below
/// slices and transposes logical rows or columns of `.weight` only. Applying it
/// to the packed array both uses the wrong dimensions and leaves its sidecars
/// in the old order. Until that transform is implemented at the complete
/// quant-group level, reject exactly those tensors while the GGUF header is
/// still the only part of the file that has been read.
pub(super) fn qwen35_kquant_dense_fixup_target(
    gguf: &GgufFile,
) -> Option<(&GgufTensorInfo, String)> {
    const DENSE_FIXUP_SUFFIXES: &[&str] = &[
        ".linear_attn.in_proj_a.weight",
        ".linear_attn.in_proj_b.weight",
        ".linear_attn.in_proj_z.weight",
        ".linear_attn.out_proj.weight",
        ".linear_attn.in_proj_qkv.weight",
        ".linear_attn.conv1d.weight",
    ];

    gguf.tensors.iter().find_map(|tensor| {
        tensor.tensor_type.k_quant_format()?;
        let mapped = gguf_name_to_hf_for_metadata(&tensor.name, &gguf.metadata)?;
        DENSE_FIXUP_SUFFIXES
            .iter()
            .any(|suffix| mapped.ends_with(suffix))
            .then_some((tensor, mapped))
    })
}

pub(super) fn qwen35_mxfp8_dense_fixup_target(
    gguf: &GgufFile,
) -> Option<(&GgufTensorInfo, String)> {
    const DENSE_FIXUP_SUFFIXES: &[&str] = &[
        ".linear_attn.in_proj_a.weight",
        ".linear_attn.in_proj_b.weight",
        ".linear_attn.in_proj_z.weight",
        ".linear_attn.out_proj.weight",
        ".linear_attn.in_proj_qkv.weight",
        ".linear_attn.conv1d.weight",
    ];

    gguf.tensors.iter().find_map(|tensor| {
        if !tensor.tensor_type.is_mlx_mxfp8_quantized() {
            return None;
        }
        let mapped = gguf_name_to_hf_for_metadata(&tensor.name, &gguf.metadata)?;
        DENSE_FIXUP_SUFFIXES
            .iter()
            .any(|suffix| mapped.ends_with(suffix))
            .then_some((tensor, mapped))
    })
}

/// GGUF has no HuggingFace `model_type`, so require both a known llama.cpp
/// Qwen3.5 architecture tag and the characteristic mixed full-attention/GDN
/// tensor shape before enabling the fixed Unsloth MXFP map. `qwen3` is kept
/// for older Qwen3.5 writers; ordinary Qwen3 fails the weight-shape check.
fn is_qwen35_hybrid_gguf(
    metadata: &HashMap<String, GgufMetaValue>,
    weight_keys: &[String],
) -> bool {
    let is_qwen35_arch = metadata
        .get("general.architecture")
        .and_then(|value| value.as_str())
        .is_some_and(|arch| matches!(arch, "qwen35" | "qwen35moe" | "qwen3" | "clef"));

    is_qwen35_arch && crate::convert::has_qwen35_hybrid_weight_shape(weight_keys)
}

// ── Config Extraction ───────────────────────────────────────────────────────

/// Extract HuggingFace-compatible config.json fields from GGUF metadata
pub fn extract_config(metadata: &HashMap<String, GgufMetaValue>) -> Result<serde_json::Value> {
    let mut config = serde_json::Map::new();

    // Detect architecture name (e.g., "qwen3" from "qwen3.embedding_length")
    let arch = metadata
        .get("general.architecture")
        .and_then(|v| v.as_str())
        .unwrap_or("llama")
        .to_string();

    // Model type
    if let Some(name) = metadata.get("general.name").and_then(|v| v.as_str()) {
        config.insert(
            "_name_or_path".to_string(),
            serde_json::Value::String(name.to_string()),
        );
    }
    // llama.cpp architecture identifiers are not always the Hugging Face
    // model_type values consumed by mlx-node's public loader. Keep the GGUF
    // architecture for metadata lookups below, but write the canonical config
    // family so a synthesized cache is independently loadable as a directory.
    let model_type = match arch.as_str() {
        "qwen35" => "qwen3_5",
        "qwen35moe" => "qwen3_5_moe",
        "qwen3moe" => "qwen3_moe",
        // CLEF decides on a plain dense Qwen3.5 backbone: the synthesized
        // config must spell the backbone family so the directory loads
        // through the qwen3_5 loader.
        "clef" => "qwen3_5",
        // Normalize both Unsloth `inkling2` and mainline `inkling2_loop` to `"inkling2"`.
        "inkling2" | "inkling2_loop" => "inkling2",
        _ => arch.as_str(),
    };
    config.insert(
        "model_type".to_string(),
        serde_json::Value::String(model_type.to_string()),
    );

    // Map GGUF keys to HF config keys
    let mappings: &[(&str, &str)] = &[
        ("embedding_length", "hidden_size"),
        ("block_count", "num_hidden_layers"),
        ("feed_forward_length", "intermediate_size"),
        ("attention.head_count", "num_attention_heads"),
        ("attention.head_count_kv", "num_key_value_heads"),
        ("context_length", "max_position_embeddings"),
        ("rope.freq_base", "rope_theta"),
        ("attention.layer_norm_rms_epsilon", "rms_norm_eps"),
        // Sparse-only keys. The lookup is arch-prefixed, so they resolve only
        // for a `qwen35moe` header — the dense family writes no such metadata.
        // `num_experts` is mandatory for the MoE loader, and a `qwen35moe`
        // header has no dense `feed_forward_length`: its two FFN widths are the
        // expert and shared-expert ones, matching the HF config's
        // `moe_intermediate_size` / `shared_expert_intermediate_size` and its
        // absent top-level `intermediate_size`.
        ("expert_count", "num_experts"),
        ("expert_used_count", "num_experts_per_tok"),
        ("expert_feed_forward_length", "moe_intermediate_size"),
        (
            "expert_shared_feed_forward_length",
            "shared_expert_intermediate_size",
        ),
    ];

    for &(gguf_suffix, hf_key) in mappings {
        let gguf_key = format!("{arch}.{gguf_suffix}");
        if let Some(val) = metadata.get(&gguf_key) {
            match val {
                GgufMetaValue::Uint32(v) => {
                    config.insert(hf_key.to_string(), serde_json::Value::Number((*v).into()));
                }
                GgufMetaValue::Int32(v) => {
                    config.insert(hf_key.to_string(), serde_json::Value::Number((*v).into()));
                }
                GgufMetaValue::Uint64(v) => {
                    config.insert(hf_key.to_string(), serde_json::Value::Number((*v).into()));
                }
                GgufMetaValue::Float32(v) => {
                    if let Some(n) = serde_json::Number::from_f64(*v as f64) {
                        config.insert(hf_key.to_string(), serde_json::Value::Number(n));
                    }
                }
                _ => {}
            }
        }
    }

    // Vocab size from tokenizer metadata
    if let Some(val) = metadata.get(&format!("{arch}.vocab_size")) {
        if let Some(n) = val.as_u32() {
            config.insert(
                "vocab_size".to_string(),
                serde_json::Value::Number(n.into()),
            );
        }
    } else if let Some(GgufMetaValue::ArrayString(tokens)) = metadata.get("tokenizer.ggml.tokens") {
        config.insert(
            "vocab_size".to_string(),
            serde_json::Value::Number(tokens.len().into()),
        );
    }

    // Head dimension. The Qwen3 family decouples head_dim from
    // hidden_size / num_attention_heads: Qwen3-0.6B has 16 query heads yet a
    // head_dim of 128 (q_proj is [2048, 1024], not [1024, 1024]). GGUF records
    // this as `{arch}.attention.key_length`, so for the Qwen3 family honor it
    // as authoritative — deriving `hidden / heads` = 64 made every Qwen3 GGUF
    // fail to load with `q_norm expected [64], got [128]`.
    //
    // This preference is scoped to the Qwen3 family (matching
    // `is_qwen35_hybrid_gguf`'s arch set) precisely because a single top-level
    // head_dim is only meaningful when every attention layer shares it. Gemma4
    // does NOT: its sliding-window layers use head_dim 256 and its global
    // layers 512, so its GGUF reports `key_length=512` (global) alongside
    // `key_length_swa=256`. Gemma4's native loader derives per-layer-type head
    // dims itself and ignores this top-level field, so it must stay on the
    // legacy `hidden / heads` derivation — both to keep the field byte-identical
    // with existing Gemma4 K-quant conversions and because neither GGUF value is
    // the whole story there.
    let is_qwen_family = matches!(
        arch.as_str(),
        "qwen3" | "qwen3moe" | "qwen35" | "qwen35moe" | "clef"
    );
    let has_independent_head_dim =
        is_qwen_family || matches!(arch.as_str(), "muse-glimmer" | "inkling2" | "inkling2_loop");
    // A key_length of 0 is not a head dim; fall through to the derivation
    // rather than writing a config that divides by it downstream. Same guard
    // the `heads > 0` arm below applies to the derived value.
    let key_length = if has_independent_head_dim {
        metadata
            .get(&format!("{arch}.attention.key_length"))
            .and_then(|v| v.as_u32())
            .filter(|&k| k > 0)
            .map(u64::from)
    } else {
        None
    };
    let derived_head_dim = match (
        config.get("hidden_size").and_then(|v| v.as_u64()),
        config.get("num_attention_heads").and_then(|v| v.as_u64()),
    ) {
        (Some(hidden), Some(heads)) if heads > 0 => Some(hidden / heads),
        _ => None,
    };
    if let Some(head_dim) = key_length.or(derived_head_dim) {
        config.insert(
            "head_dim".to_string(),
            serde_json::Value::Number(head_dim.into()),
        );
    }

    for (gguf_key, config_key) in [
        ("tokenizer.ggml.bos_token_id", "bos_token_id"),
        ("tokenizer.ggml.eos_token_id", "eos_token_id"),
        ("tokenizer.ggml.padding_token_id", "pad_token_id"),
    ] {
        if let Some(value) = metadata.get(gguf_key).and_then(GgufMetaValue::as_u64) {
            config.insert(config_key.to_string(), serde_json::json!(value));
        }
    }

    let mut config = serde_json::Value::Object(config);
    apply_qwen35_gdn_config(&mut config, metadata);
    apply_qwen3_dense_config(&mut config, metadata)?;
    apply_qwen3_moe_config(&mut config, metadata)?;
    apply_inkling2_config(&mut config, metadata);

    Ok(config)
}

/// Validate `qwen3.block_count` with checked integer conversion and a bounded
/// upper limit before any per-block config synthesis or weight validation.
pub(crate) fn validate_qwen3_dense_block_count(
    metadata: &HashMap<String, GgufMetaValue>,
) -> Result<u64> {
    let raw_block_count = metadata
        .get("qwen3.block_count")
        .ok_or_else(|| Error::from_reason("GGUF metadata 'qwen3.block_count' is missing"))?;
    let block_count = raw_block_count.as_checked_u64().ok_or_else(|| {
        Error::from_reason(format!(
            "GGUF metadata 'qwen3.block_count' must be a non-negative integer, got {raw_block_count:?}"
        ))
    })?;
    if block_count == 0 || block_count > GGUF_MAX_BLOCK_COUNT {
        return Err(Error::from_reason(format!(
            "GGUF metadata 'qwen3.block_count' must be in 1..={GGUF_MAX_BLOCK_COUNT}, got {block_count}"
        )));
    }
    Ok(block_count)
}

/// Validate and normalize dense Qwen3 `num_hidden_layers` during config synthesis.
fn apply_qwen3_dense_config(
    config: &mut serde_json::Value,
    metadata: &HashMap<String, GgufMetaValue>,
) -> Result<()> {
    if !is_qwen3_dense_metadata(metadata) {
        return Ok(());
    }
    let block_count = validate_qwen3_dense_block_count(metadata)?;
    if let Some(obj) = config.as_object_mut() {
        obj.insert(
            "num_hidden_layers".to_string(),
            serde_json::Value::Number(block_count.into()),
        );
    }
    Ok(())
}

/// Validate `qwen3moe.block_count` and optional `qwen3moe.leading_dense_block_count`
/// with checked integer conversions and bounded limits before any per-block
/// allocation. Returns `(block_count, leading_dense_block_count)`.
pub(crate) fn validate_qwen3_moe_block_counts(
    metadata: &HashMap<String, GgufMetaValue>,
) -> Result<(u64, usize)> {
    let raw_block_count = metadata
        .get("qwen3moe.block_count")
        .ok_or_else(|| Error::from_reason("GGUF metadata 'qwen3moe.block_count' is missing"))?;
    let block_count = raw_block_count.as_checked_u64().ok_or_else(|| {
        Error::from_reason(format!(
            "GGUF metadata 'qwen3moe.block_count' must be a non-negative integer, got {raw_block_count:?}"
        ))
    })?;
    if block_count == 0 || block_count > GGUF_MAX_BLOCK_COUNT {
        return Err(Error::from_reason(format!(
            "GGUF metadata 'qwen3moe.block_count' must be in 1..={GGUF_MAX_BLOCK_COUNT}, got {block_count}"
        )));
    }

    let leading_dense = match metadata.get("qwen3moe.leading_dense_block_count") {
        None => 0u64,
        Some(raw) => {
            let count = raw.as_checked_u64().ok_or_else(|| {
                Error::from_reason(format!(
                    "GGUF metadata 'qwen3moe.leading_dense_block_count' must be a non-negative integer, got {raw:?}"
                ))
            })?;
            if count > block_count {
                return Err(Error::from_reason(format!(
                    "GGUF metadata 'qwen3moe.leading_dense_block_count' ({count}) exceeds 'qwen3moe.block_count' ({block_count})"
                )));
            }
            count
        }
    };

    let leading_dense_usize = usize::try_from(leading_dense).map_err(|_| {
        Error::from_reason(format!(
            "GGUF metadata 'qwen3moe.leading_dense_block_count' ({leading_dense}) overflows usize"
        ))
    })?;
    Ok((block_count, leading_dense_usize))
}

/// Populate Qwen3-MoE specific config fields from GGUF metadata:
/// - `qwen3moe.expert_weights_norm` -> `norm_topk_prob` (defaults to `true` when
///   absent, matching llama.cpp's Qwen3-MoE default and real Qwen3-30B-A3B GGUFs).
/// - `qwen3moe.leading_dense_block_count` -> `mlp_only_layers: [0..n]` (else `[]`).
/// - `decoder_sparse_step: 1`.
fn apply_qwen3_moe_config(
    config: &mut serde_json::Value,
    metadata: &HashMap<String, GgufMetaValue>,
) -> Result<()> {
    if !is_qwen3_moe_main_gguf(metadata) {
        return Ok(());
    }
    let (block_count, leading_dense) = validate_qwen3_moe_block_counts(metadata)?;
    let Some(obj) = config.as_object_mut() else {
        return Ok(());
    };
    obj.entry("num_hidden_layers".to_string())
        .or_insert_with(|| serde_json::Value::Number(block_count.into()));
    let norm_topk_prob = match metadata.get("qwen3moe.expert_weights_norm") {
        Some(GgufMetaValue::Bool(b)) => *b,
        _ => true,
    };
    obj.insert(
        "norm_topk_prob".to_string(),
        serde_json::Value::Bool(norm_topk_prob),
    );
    let mlp_only_layers: Vec<u64> = (0..leading_dense as u64).collect();
    obj.insert(
        "mlp_only_layers".to_string(),
        serde_json::json!(mlp_only_layers),
    );
    obj.insert("decoder_sparse_step".to_string(), serde_json::json!(1));
    Ok(())
}

/// Populate Inkling2 / Inkling2-Loop config fields from GGUF metadata,
/// normalizing both Unsloth (`general.architecture = "inkling2"`,
/// `block_count = 48`, `num_loops`, `loop.core_start`, `loop.core_end`) and
/// mainline `llama.cpp#32694` (`general.architecture = "inkling2_loop"`,
/// `block_count = 24`, `loop.start`, `loop.end`, `loop.count`) into one schema.
fn apply_inkling2_config(
    config: &mut serde_json::Value,
    metadata: &HashMap<String, GgufMetaValue>,
) {
    if !is_inkling2_main_gguf(metadata) {
        return;
    }
    let Some(obj) = config.as_object_mut() else {
        return;
    };
    let arch = metadata
        .get("general.architecture")
        .and_then(GgufMetaValue::as_str)
        .unwrap_or("inkling2");
    let first_u64 = |val: &GgufMetaValue| -> Option<u64> {
        val.as_u64().or_else(|| match val {
            GgufMetaValue::ArrayU32(v) => v.first().copied().map(u64::from),
            GgufMetaValue::ArrayI32(v) => v.first().copied().and_then(|x| u64::try_from(x).ok()),
            GgufMetaValue::ArrayU64(v) => v.first().copied(),
            GgufMetaValue::ArrayI64(v) => v.first().copied().and_then(|x| u64::try_from(x).ok()),
            _ => None,
        })
    };
    let meta_u64 = |suffix: &str| -> Option<u64> {
        metadata
            .get(&format!("{arch}.{suffix}"))
            .and_then(first_u64)
    };
    let meta_f32 = |suffix: &str| -> Option<f64> {
        metadata
            .get(&format!("{arch}.{suffix}"))
            .and_then(GgufMetaValue::as_f32)
            .map(f64::from)
    };

    // Unsloth stores head_count / head_count_kv as per-visit Int32 arrays.
    if !obj.contains_key("num_attention_heads")
        && let Some(n) = meta_u64("attention.head_count")
    {
        obj.insert("num_attention_heads".to_string(), serde_json::json!(n));
    }
    if !obj.contains_key("num_key_value_heads")
        && let Some(n) = meta_u64("attention.head_count_kv")
    {
        obj.insert("num_key_value_heads".to_string(), serde_json::json!(n));
    }
    if let Some(n) = meta_u64("attention.value_length").filter(|&v| v > 0) {
        obj.insert("value_head_dim".to_string(), serde_json::json!(n));
    }
    if let Some(n) = meta_u64("vocab_size") {
        obj.insert("padded_vocab_size".to_string(), serde_json::json!(n));
    }
    if let Some(n) = meta_u64("vocab_size_unpadded") {
        obj.insert("unpadded_vocab_size".to_string(), serde_json::json!(n));
    }

    for (suffix, hf_key) in [
        ("attention.sliding_window", "sliding_window"),
        ("shortconv.l_cache", "sconv_kernel_size"),
        ("attn_res.block_size", "n_layers_per_attn_res_block"),
        ("attention.relative_length", "d_rel"),
        ("attention.relative_extent", "rel_extent"),
        ("attention.log_scale_floor", "log_scaling_n_floor"),
    ] {
        if let Some(v) = meta_u64(suffix) {
            obj.insert(hf_key.to_string(), serde_json::json!(v));
        }
    }
    for (suffix, hf_key) in [
        ("expert_weights_scale", "route_scale"),
        ("activation.situ_beta", "mlp_gate_softcap"),
        ("activation.situ_linear_beta", "mlp_up_softcap"),
        ("final_logit_softcapping", "final_logit_softcapping"),
        ("attention.qk_clip", "qk_l2_clip_threshold"),
        ("attention.relative_clip", "rel_l2_clip_threshold"),
        ("attention.log_scale_alpha", "log_scaling_alpha"),
    ] {
        if let Some(v) = meta_f32(suffix)
            && let Some(num) = serde_json::Number::from_f64(v)
        {
            obj.insert(hf_key.to_string(), serde_json::Value::Number(num));
        }
    }
    obj.insert("tie_word_embeddings".to_string(), serde_json::json!(false));

    // Loop config: normalize Unsloth (`num_loops`, `loop.core_start`, `loop.core_end`,
    // `block_count` = logical visits) and mainline (`inkling2_loop`, `loop.count`,
    // `loop.start`, `loop.end`, `block_count` = physical layers).
    let block_count = meta_u64("block_count");
    let loop_start = meta_u64("loop.start").or_else(|| meta_u64("loop.core_start"));
    let loop_end = meta_u64("loop.end").or_else(|| meta_u64("loop.core_end"));
    let loop_passes = meta_u64("loop.count").or_else(|| meta_u64("num_loops"));
    let loop_gate_rank = meta_u64("loop.gate_rank");
    let is_varloop = metadata
        .get(&format!("{arch}.loop.varying"))
        .and_then(|v| match v {
            GgufMetaValue::Bool(b) => Some(*b),
            _ => None,
        })
        .unwrap_or(false);

    let (num_physical_layers, num_logical_layers) =
        if let (Some(bc), Some(start), Some(end), Some(passes)) =
            (block_count, loop_start, loop_end, loop_passes)
            && end > start
            && passes >= 1
        {
            let extra = (passes - 1).saturating_mul(end - start);
            let (phys, logical) = if arch == "inkling2_loop" {
                (bc, bc.saturating_add(extra))
            } else {
                // Unsloth writes logical visits in `block_count` (48) and physical layers in blk.0..23.
                (bc.saturating_sub(extra), bc)
            };
            obj.insert("num_hidden_layers".to_string(), serde_json::json!(logical));
            obj.insert("num_physical_layers".to_string(), serde_json::json!(phys));
            obj.insert(
                "loop_config".to_string(),
                serde_json::json!({
                    "core_start": start,
                    "core_end": end,
                    "num_passes": passes,
                    "gate_rank": loop_gate_rank.unwrap_or(64),
                    "is_varloop": is_varloop,
                }),
            );
            (Some(phys as usize), Some(logical as usize))
        } else {
            if let Some(bc) = block_count {
                obj.insert("num_physical_layers".to_string(), serde_json::json!(bc));
            }
            (
                block_count.map(|b| b as usize),
                block_count.map(|b| b as usize),
            )
        };

    if let Some(GgufMetaValue::ArrayBool(pattern)) =
        metadata.get(&format!("{arch}.attention.sliding_window_pattern"))
    {
        // Expand mainline physical-length pattern to full logical visit order when looped.
        let mut full_pattern = pattern.clone();
        if let (Some(phys), Some(logical), Some(start), Some(end), Some(passes)) = (
            num_physical_layers,
            num_logical_layers,
            loop_start.map(|v| v as usize),
            loop_end.map(|v| v as usize),
            loop_passes.map(|v| v as usize),
        ) && pattern.len() == phys
            && logical > phys
            && end <= pattern.len()
        {
            let mut expanded = Vec::with_capacity(logical);
            expanded.extend_from_slice(&pattern[..start]);
            for _ in 0..passes {
                expanded.extend_from_slice(&pattern[start..end]);
            }
            expanded.extend_from_slice(&pattern[end..]);
            full_pattern = expanded;
        }
        let local_ids: Vec<usize> = full_pattern
            .iter()
            .enumerate()
            .filter_map(|(idx, &is_swa)| is_swa.then_some(idx))
            .collect();
        obj.insert(
            "sliding_window_pattern".to_string(),
            serde_json::json!(full_pattern),
        );
        obj.insert("local_layer_ids".to_string(), serde_json::json!(local_ids));
    }
}

/// What a `quantization` config entry says about one tensor: the
/// `(bits, group_size, mode)` triple plus the symmetric zero point, if any.
///
/// Every field participates in every comparison. Bits alone cannot tell a
/// Q4_0 tensor from a Q4_K one — both are 4-bit — yet they decode through
/// different kernels with different group sizes, so a bits-only equality test
/// reports an Unsloth Dynamic GGUF as uniformly affine and mislabels every
/// K-quant tensor in it. The zero point is in the identity for the same reason
/// one step down: Q4_0 and Q4_1 are both 4-bit affine at group 32 and differ
/// only in whether the offset is derived or stored.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub(crate) struct SourceQuantProfile {
    bits: i32,
    group_size: i32,
    pub(super) mode: &'static str,
    /// Set when the source block format is symmetric and the converter left the
    /// derived `.biases` companion off disk. Part of the identity, so a
    /// symmetric Q4_0 tensor and an asymmetric Q4_1 tensor no longer collapse
    /// onto one profile and a file holding both is described per tensor.
    pub(super) symmetric_zero_point: Option<i32>,
    /// The byte order the converter WROTE the packed arrays in. `Tiled64` for
    /// the 2-D K-quant linears `tile_kquant_weights_for_disk` permuted before
    /// the save, emitted as the per-tensor `"layout": "t64"` field; the mode
    /// string stays the bare ggml mode. Never set from the GGUF type alone —
    /// it is a property of the written tensor, not of the source block.
    layout: KQuantLayout,
}

impl SourceQuantProfile {
    /// How the converter writes a tensor of this GGUF type, or `None` when the
    /// tensor lands as a dense float array.
    ///
    /// Deliberately exhaustive — no `_` arm — for the same reason
    /// `GgufTensorType::block_size` is: a quantized type that fell through to
    /// `None` here would be written with no `quantization` entry describing it
    /// and decoded with whatever geometry the runtime happens to default to.
    pub(super) fn for_gguf_type(ty: GgufTensorType) -> Option<Self> {
        match ty {
            GgufTensorType::F32 | GgufTensorType::F16 | GgufTensorType::BF16 => None,
            // `load_quantized_tensor` repacks these into MLX affine groups of
            // 32 without changing their block geometry. Q4_0 and Q8_0 are
            // symmetric, so their profile also records the zero point the
            // loader needs to rebuild the omitted `.biases`.
            GgufTensorType::Q4_0 => Some(Self::affine(4).symmetric(ty)),
            GgufTensorType::Q4_1 => Some(Self::affine(4)),
            // 5-bit codes: Q5_0 symmetric about 16, Q5_1 with a stored
            // per-block minimum, like Q4_1.
            GgufTensorType::Q5_0 => Some(Self::affine(5).symmetric(ty)),
            GgufTensorType::Q5_1 => Some(Self::affine(5)),
            GgufTensorType::Q8_0 => Some(Self::affine(8).symmetric(ty)),
            // MLX's native OCP MX block: 4-bit E2M1 codes under a uint8 E8M0
            // scale per 32 values, no biases.
            GgufTensorType::MXFP4 => Some(Self {
                bits: 4,
                group_size: 32,
                mode: "mxfp4",
                symmetric_zero_point: None,
                layout: KQuantLayout::RowMajor,
            }),
            // MLX's native NVFP4 block: 4-bit E2M1 codes under a uint8 UE4M3
            // scale per 16 values, no biases.
            GgufTensorType::NVFP4 => Some(Self {
                bits: 4,
                group_size: 16,
                mode: "nvfp4",
                symmetric_zero_point: None,
                layout: KQuantLayout::RowMajor,
            }),
            // MLX's native OCP MXFP8 block: 8-bit E4M3FN codes under a uint8
            // E8M0 scale (bias 127) per 32 values, no biases.
            GgufTensorType::MXFP8 => Some(Self {
                bits: 8,
                group_size: 32,
                mode: "mxfp8",
                symmetric_zero_point: None,
                layout: KQuantLayout::RowMajor,
            }),
            GgufTensorType::PQ2_0 => Some(Self {
                bits: 2,
                group_size: 128,
                mode: "affine",
                symmetric_zero_point: None,
                layout: KQuantLayout::RowMajor,
            }),
            // `load_kquant_repack` keeps ggml's geometry verbatim, so the
            // triple is read off the repacker format rather than restated
            // here; `k_quant_format` stays the only type -> format mapping.
            GgufTensorType::Q2K
            | GgufTensorType::Q3K
            | GgufTensorType::Q4K
            | GgufTensorType::Q5K
            | GgufTensorType::Q6K
            | GgufTensorType::IQ4NL
            | GgufTensorType::IQ4XS
            | GgufTensorType::IQ3S
            | GgufTensorType::IQ2XXS
            | GgufTensorType::IQ2XS
            | GgufTensorType::IQ2S
            | GgufTensorType::IQ3XXS
            | GgufTensorType::IQ1S
            | GgufTensorType::IQ1M => ty.k_quant_format().map(Self::k_quant),
        }
    }

    const fn affine(bits: i32) -> Self {
        Self {
            bits,
            group_size: 32,
            mode: "affine",
            symmetric_zero_point: None,
            layout: KQuantLayout::RowMajor,
        }
    }

    /// Record the zero point `ty`'s blocks subtract, if it has one.
    fn symmetric(self, ty: GgufTensorType) -> Self {
        Self {
            symmetric_zero_point: symmetric_zero_point(ty),
            ..self
        }
    }

    fn k_quant(format: KQuantFormat) -> Self {
        Self {
            bits: format.bits() as i32,
            group_size: format.group_size() as i32,
            mode: format.mlx_mode(),
            symmetric_zero_point: None,
            layout: KQuantLayout::RowMajor,
        }
    }

    /// This profile with its written byte order set.
    fn with_layout(self, layout: KQuantLayout) -> Self {
        Self { layout, ..self }
    }

    /// Whether the written tensor is a K-quant group `tile_kquant_weights_for_disk`
    /// may permute: the mode is a ggml K/IQ mode (the layout is decided from
    /// the array shape, not here).
    pub(super) fn is_k_quant(self) -> bool {
        crate::models::quant_dispatch::parse_mode_str(Some(self.mode))
            .is_some_and(crate::models::quant_dispatch::is_kquant_mode)
    }

    /// Whether a tensor with this profile has to be named explicitly in the
    /// config instead of relying on the top-level triple. Affine at group 32 is
    /// the only shape a generic default can reproduce; the K-quant modes carry
    /// ggml geometry no default supplies, and a tiled tensor must say so.
    pub(super) fn requires_explicit_entry(self) -> bool {
        self.mode != "affine" || self.group_size != 32 || self.layout != KQuantLayout::RowMajor
    }

    fn to_json(self) -> serde_json::Value {
        let mut obj = serde_json::Map::new();
        obj.insert("bits".to_string(), serde_json::json!(self.bits));
        obj.insert("group_size".to_string(), serde_json::json!(self.group_size));
        obj.insert("mode".to_string(), serde_json::json!(self.mode));
        if let Some(zero_point) = self.symmetric_zero_point {
            obj.insert(
                SYMMETRIC_ZERO_POINT_KEY.to_string(),
                serde_json::json!(zero_point),
            );
        }
        // Per tensor only: `preserved_source_quantization` never promotes a
        // tiled profile to the block-level default.
        if let Some(layout) = self.layout.config_value() {
            obj.insert(KQUANT_LAYOUT_KEY.to_string(), serde_json::json!(layout));
        }
        serde_json::Value::Object(obj)
    }

    pub(super) fn describe(self) -> String {
        let tiled = match self.layout {
            KQuantLayout::RowMajor => "",
            KQuantLayout::Tiled64 => ", 64-row tiled",
        };
        match self.symmetric_zero_point {
            Some(zero_point) => format!(
                "{}-bit {} (group_size {}, symmetric zero point {zero_point}{tiled})",
                self.bits, self.mode, self.group_size
            ),
            None => format!(
                "{}-bit {} (group_size {}{tiled})",
                self.bits, self.mode, self.group_size
            ),
        }
    }
}

const PRISM_HADAMARD_GGUF_PREFIX: &str = "prism.hadamard.";
const PRISM_HADAMARD_GGUF_KEYS: [&str; 10] = [
    "prism.hadamard.version",
    "prism.hadamard.block_size",
    "prism.hadamard.transform",
    "prism.hadamard.axis",
    "prism.hadamard.sign_mode",
    "prism.hadamard.weight_names",
    "prism.hadamard.inverse_weight_names",
    "prism.hadamard.sign_widths",
    "prism.hadamard.sign_values",
    "prism.hadamard.gdn_v_grouped",
];

fn prism_meta_u32(gguf: &GgufFile, key: &str) -> Result<u32> {
    match gguf.metadata.get(key) {
        Some(GgufMetaValue::Uint32(v)) => Ok(*v),
        Some(other) => Err(Error::from_reason(format!(
            "prism.hadamard metadata '{key}' must be a uint32, got {other:?}"
        ))),
        None => Err(Error::from_reason(format!(
            "prism.hadamard metadata is missing required key '{key}'"
        ))),
    }
}

fn prism_meta_string(gguf: &GgufFile, key: &str) -> Result<String> {
    match gguf.metadata.get(key) {
        Some(GgufMetaValue::String(v)) => Ok(v.clone()),
        Some(other) => Err(Error::from_reason(format!(
            "prism.hadamard metadata '{key}' must be a string, got {other:?}"
        ))),
        None => Err(Error::from_reason(format!(
            "prism.hadamard metadata is missing required key '{key}'"
        ))),
    }
}

fn prism_meta_bool(gguf: &GgufFile, key: &str) -> Result<bool> {
    match gguf.metadata.get(key) {
        Some(GgufMetaValue::Bool(v)) => Ok(*v),
        Some(other) => Err(Error::from_reason(format!(
            "prism.hadamard metadata '{key}' must be a bool, got {other:?}"
        ))),
        None => Err(Error::from_reason(format!(
            "prism.hadamard metadata is missing required key '{key}'"
        ))),
    }
}

fn prism_meta_string_array(gguf: &GgufFile, key: &str) -> Result<Vec<String>> {
    match gguf.metadata.get(key) {
        Some(GgufMetaValue::ArrayString(v)) => Ok(v.clone()),
        Some(other) => Err(Error::from_reason(format!(
            "prism.hadamard metadata '{key}' must be a string array, got {other:?}"
        ))),
        None => Err(Error::from_reason(format!(
            "prism.hadamard metadata is missing required key '{key}'"
        ))),
    }
}

fn prism_meta_i32_array(gguf: &GgufFile, key: &str) -> Result<Vec<i32>> {
    match gguf.metadata.get(key) {
        Some(GgufMetaValue::ArrayI32(v)) => Ok(v.clone()),
        Some(other) => Err(Error::from_reason(format!(
            "prism.hadamard metadata '{key}' must be an int32 array, got {other:?}"
        ))),
        None => Err(Error::from_reason(format!(
            "prism.hadamard metadata is missing required key '{key}'"
        ))),
    }
}

fn prism_hadamard_runtime_name(name: &str, gguf: &GgufFile) -> Result<String> {
    let hf = gguf_name_to_hf_for_metadata(name, &gguf.metadata).ok_or_else(|| {
        Error::from_reason(format!(
            "prism.hadamard weight '{name}' does not map to a runtime weight name"
        ))
    })?;
    let stripped = crate::models::quant_dispatch::normalize_per_layer_key(&hf);
    Ok(match stripped.strip_prefix("embed_tokens.") {
        Some(suffix) => format!("embedding.{suffix}"),
        None => stripped,
    })
}

pub(super) fn prism_hadamard_config(gguf: &GgufFile) -> Result<Option<PrismHadamardConfig>> {
    if !gguf
        .metadata
        .keys()
        .any(|key| key.starts_with(PRISM_HADAMARD_GGUF_PREFIX))
    {
        return Ok(None);
    }
    for key in gguf.metadata.keys() {
        if key.starts_with(PRISM_HADAMARD_GGUF_PREFIX)
            && !PRISM_HADAMARD_GGUF_KEYS.contains(&key.as_str())
        {
            return Err(Error::from_reason(format!(
                "prism.hadamard metadata carries unknown key '{key}'"
            )));
        }
    }
    let arch = gguf
        .metadata
        .get("general.architecture")
        .and_then(GgufMetaValue::as_str)
        .unwrap_or("");
    if arch != "qwen35" {
        return Err(Error::from_reason(format!(
            "prism.hadamard requires the dense 'qwen35' GGUF architecture, got '{arch}'"
        )));
    }
    if qwen35_inline_mtp_index(gguf)?.is_some()
        || gguf
            .metadata
            .get("qwen35.nextn_predict_layers")
            .and_then(GgufMetaValue::as_u64)
            .unwrap_or(0)
            > 0
    {
        return Err(Error::from_reason(
            "prism.hadamard sources with MTP/nextn configuration are not supported",
        ));
    }

    let declared: HashSet<String> = prism_meta_string_array(gguf, "prism.hadamard.weight_names")?
        .into_iter()
        .chain(prism_meta_string_array(
            gguf,
            "prism.hadamard.inverse_weight_names",
        )?)
        .collect();
    for name in &declared {
        let tensor = gguf
            .tensors
            .iter()
            .find(|tensor| &tensor.name == name)
            .ok_or_else(|| {
                Error::from_reason(format!(
                    "prism.hadamard weight '{name}' is not a tensor in this GGUF"
                ))
            })?;
        if tensor.tensor_type != GgufTensorType::PQ2_0 {
            return Err(Error::from_reason(format!(
                "prism.hadamard weight '{name}' is {}, not PQ2_0",
                tensor.tensor_type.name()
            )));
        }
    }
    for tensor in &gguf.tensors {
        if tensor.tensor_type.is_quantized() && tensor.tensor_type != GgufTensorType::PQ2_0 {
            return Err(Error::from_reason(format!(
                "prism.hadamard sources cannot mix in '{}' tensor '{}'; only PQ2_0 is supported",
                tensor.tensor_type.name(),
                tensor.name
            )));
        }
        if tensor.tensor_type == GgufTensorType::PQ2_0 && !declared.contains(&tensor.name) {
            return Err(Error::from_reason(format!(
                "PQ2_0 tensor '{}' is not covered by the prism.hadamard manifest",
                tensor.name
            )));
        }
    }

    let sign_widths = prism_meta_i32_array(gguf, "prism.hadamard.sign_widths")?;
    let sign_width_set: HashSet<i32> = sign_widths.iter().copied().collect();
    for name in &declared {
        let tensor = gguf
            .tensors
            .iter()
            .find(|tensor| &tensor.name == name)
            .ok_or_else(|| {
                Error::from_reason(format!(
                    "prism.hadamard weight '{name}' is not a tensor in this GGUF"
                ))
            })?;
        let shape = tensor.mlx_shape();
        if shape.len() != 2 || shape.iter().any(|&axis| axis <= 0) {
            return Err(Error::from_reason(format!(
                "prism.hadamard weight '{name}' must be a 2-D matrix with positive axes, got {shape:?}"
            )));
        }
        let k = shape[1];
        if k % i64::from(tensor.tensor_type.block_size() as i32) != 0 {
            return Err(Error::from_reason(format!(
                "prism.hadamard weight '{name}' innermost dimension {k} is not a positive multiple of the PQ2_0 block"
            )));
        }
        let k_i32 = i32::try_from(k).map_err(|_| {
            Error::from_reason(format!(
                "prism.hadamard weight '{name}' innermost dimension {k} is out of range"
            ))
        })?;
        if !sign_width_set.contains(&k_i32) {
            return Err(Error::from_reason(format!(
                "prism.hadamard weight '{name}' innermost dimension {k} matches no declared sign width {sign_widths:?}"
            )));
        }
    }

    let weight_names = prism_meta_string_array(gguf, "prism.hadamard.weight_names")?
        .iter()
        .map(|name| prism_hadamard_runtime_name(name, gguf))
        .collect::<Result<Vec<_>>>()?;
    let inverse_weight_names =
        prism_meta_string_array(gguf, "prism.hadamard.inverse_weight_names")?
            .iter()
            .map(|name| prism_hadamard_runtime_name(name, gguf))
            .collect::<Result<Vec<_>>>()?;

    let config = PrismHadamardConfig {
        version: prism_meta_u32(gguf, "prism.hadamard.version")?,
        block_size: i32::try_from(prism_meta_u32(gguf, "prism.hadamard.block_size")?)
            .map_err(|_| Error::from_reason("prism.hadamard.block_size is out of range"))?,
        transform: prism_meta_string(gguf, "prism.hadamard.transform")?,
        axis: prism_meta_string(gguf, "prism.hadamard.axis")?,
        sign_mode: prism_meta_string(gguf, "prism.hadamard.sign_mode")?,
        weight_names,
        inverse_weight_names,
        sign_widths,
        sign_values: prism_meta_i32_array(gguf, "prism.hadamard.sign_values")?,
        gdn_v_grouped: prism_meta_bool(gguf, "prism.hadamard.gdn_v_grouped")?,
    };
    config.validate()?;
    Ok(Some(config))
}

pub(super) fn validate_prism_supplied_config(
    supplied: &serde_json::Value,
    contract: &PrismHadamardConfig,
    gguf: &GgufFile,
) -> Result<()> {
    let Some(obj) = supplied.as_object() else {
        return Err(Error::from_reason(
            "prism.hadamard conversion requires a JSON object config.json companion",
        ));
    };
    for key in [
        "vision_config",
        "text_config",
        "audio_config",
        "video_config",
        "multimodal_config",
    ] {
        if obj.contains_key(key) {
            return Err(Error::from_reason(format!(
                "prism.hadamard sources are text-only and do not accept a nested '{key}' companion config"
            )));
        }
    }
    for key in ["num_nextn_predict_layers", "mtp_num_hidden_layers"] {
        if supplied.get(key).and_then(|v| v.as_i64()).unwrap_or(0) > 0 {
            return Err(Error::from_reason(format!(
                "prism.hadamard sources do not support MTP; supplied config.json declares '{key}'"
            )));
        }
    }
    let synthesized = extract_config(&gguf.metadata)?;
    if supplied
        .get("tie_word_embeddings")
        .and_then(|v| v.as_bool())
        .unwrap_or(false)
    {
        return Err(Error::from_reason(
            "prism.hadamard requires an untied lm_head; supplied config.json sets tie_word_embeddings",
        ));
    }
    if supplied
        .get("attention_bias")
        .and_then(|v| v.as_bool())
        .unwrap_or(false)
    {
        return Err(Error::from_reason(
            "prism.hadamard rotated projections carry no additive bias; supplied config.json sets attention_bias",
        ));
    }
    if let Some(rope) = supplied.get("rope_parameters") {
        let Some(rope_obj) = rope.as_object() else {
            return Err(Error::from_reason(
                "supplied config.json 'rope_parameters' must be an object; the loader reads it before the root rope fields",
            ));
        };
        for key in ["rope_type", "type"] {
            match rope_obj.get(key) {
                None => {}
                Some(value) if value.as_str() == Some("default") => {}
                Some(value) => {
                    return Err(Error::from_reason(format!(
                        "supplied config.json 'rope_parameters.{key}' declares {value}; only 'default' rope is supported"
                    )));
                }
            }
        }
        for key in ["rope_theta", "partial_rotary_factor"] {
            if let Some(value) = rope_obj.get(key) {
                check_prism_rope_value(value, key, &synthesized)?;
            }
        }
    }
    if let Some(layout) = supplied.get("qwen35_gguf_gdn_layout")
        && layout.as_str() != Some("tiled")
    {
        return Err(Error::from_reason(format!(
            "prism.hadamard requires qwen35_gguf_gdn_layout 'tiled'; supplied config.json declares {layout}"
        )));
    }
    let expected_contract = serde_json::to_value(contract).map_err(|e| {
        Error::from_reason(format!("Failed to serialize prism.hadamard contract: {e}"))
    })?;
    if let Some(marker) = supplied.get("prism_hadamard")
        && marker != &expected_contract
    {
        return Err(Error::from_reason(
            "supplied config.json declares a prism_hadamard contract that conflicts with the GGUF header",
        ));
    }
    for key in ["quantization", "quantization_config"] {
        if let Some(supplied_quant) = supplied.get(key) {
            let expected =
                preserved_source_quantization(gguf, true, &std::collections::BTreeSet::new())?;
            if expected.as_ref() != Some(supplied_quant) {
                return Err(Error::from_reason(format!(
                    "supplied config.json field '{key}' conflicts with the PQ2_0 source quantization"
                )));
            }
        }
    }
    if let Some(header_obj) = synthesized.as_object() {
        for (key, value) in header_obj {
            if key == "_name_or_path" || key == "rope_theta" || key == "partial_rotary_factor" {
                continue;
            }
            if let Some(supplied_value) = supplied.get(key)
                && supplied_value != value
            {
                return Err(Error::from_reason(format!(
                    "supplied config.json field '{key}' conflicts with the GGUF header geometry"
                )));
            }
        }
    }
    for key in ["rope_theta", "partial_rotary_factor"] {
        if let Some(value) = supplied.get(key) {
            check_prism_rope_value(value, key, &synthesized)?;
        }
    }
    Ok(())
}

fn check_prism_rope_value(
    value: &serde_json::Value,
    label: &str,
    synthesized: &serde_json::Value,
) -> Result<()> {
    let Some(supplied_f) = value.as_f64() else {
        return Err(Error::from_reason(format!(
            "supplied config.json '{label}' must be a number"
        )));
    };
    if let Some(header_f) = synthesized.get(label).and_then(|v| v.as_f64())
        && (supplied_f as f32) != (header_f as f32)
    {
        return Err(Error::from_reason(format!(
            "supplied config.json '{label}' conflicts with the GGUF header rope geometry"
        )));
    }
    Ok(())
}

/// Describe tensors that were already quantized in the GGUF source.
///
/// Q4_0/Q4_1/Q5_1/Q8_0 go through `load_quantized_tensor` and — when the K-quant
/// import is on — supported K/IQ tensors go through `load_kquant_repack`. Neither path
/// changes the source block geometry, so that geometry has to reach the output
/// config even when the caller never asked for a `--quantize` pass; otherwise
/// Gemma4 falls back to the runtime's generic group-size default (64) and
/// decodes exact packed bytes with the wrong shape.
///
/// `import_k_quants` mirrors `GgufLoadOptions`: with it off the loader rejected
/// Q4_K/Q5_K outright and dequantized the Gemma4 Q6_K embedding to BF16, so no
/// K-quant tensor reaches the output for this to describe.
/// Whether this Gemma4 checkpoint takes V from the key projection on its
/// global layers.
///
/// Gemma4 interleaves sliding-window and global (full-attention) layers, and on
/// the global ones V is not a projection at all: the layer reuses the key
/// projection output, so no `attn_v` tensor is ever written. llama.cpp encodes
/// this by marking `wv` as `TENSOR_NOT_REQUIRED` and falling back to
/// `V := Kcur` when it is absent; `Gemma4Attention` spells the same thing as
/// `attention_k_eq_v`, which drops `v_proj` and takes V from the raw key
/// projection before K's norm and RoPE.
///
/// No GGUF metadata key records it, so the only witness is the tensor list
/// itself. Without this the loader asks for a `v_proj` the publisher never
/// wrote and the conversion dies on `layers.5.self_attn.v_proj` — which is what
/// blocks Google's QAT GGUFs, the only form those checkpoints ship in.
///
/// The signal is deliberately a *mix*: some decoder layers carrying `attn_v`
/// and others not. A checkpoint where every layer has V is an ordinary one, and
/// a checkpoint where none does is not the interleaved pattern this describes —
/// neither should silently flip the flag.
///
/// The return value is the full `layer_types` array rather than a bare bool,
/// because the flag alone is not enough. `attention_k_eq_v` only takes effect
/// on layers the config calls `full_attention`, and when `layer_types` is
/// absent the loader synthesizes one from `sliding_window_pattern`, which
/// defaults to 5 and puts the global layers at indices 4, 9, 14 … The real file
/// has a period of 6, and guessing 5 silently mistypes every layer.
///
/// `gemma4.attention.sliding_window_pattern` is only a redundant second
/// witness. The reliable one is `gemma4.attention.head_count_kv`, an
/// `ArrayI32` with one entry per layer whose minimum marks the global layers —
/// the same array [`apply_gemma4_attention_geometry`] already reads.
///
/// The header is cross-checked before the flag is flipped, because the tensor
/// list alone is fail-open: a checkpoint truncated mid-download, or corrupted,
/// is missing an `attn_v` too, and reading that as K=V suppresses the loader's
/// missing-weight check (`models/gemma4/persistence.rs`, `v_proj required when
/// this layer does not use k_eq_v`) and feeds attention the keys as values. So
/// where the header says something, it has to say the same thing:
///
/// * the `blk.N` indices run `0..N` with no gaps, and `gemma4.block_count`, when
///   present, equals `N`,
/// * `head_count_kv`, when it is an ARRAY, has one entry per layer, and
/// * the layers at that array's minimum are precisely the layers with no
///   `attn_v`.
///
/// A disagreement is a named error rather than a silent `None`: the tensor list
/// is a partial-V mixture either way, so the load cannot succeed, and reporting
/// the disagreement beats relocating the failure to `layers.N.self_attn.v_proj`.
///
/// A header that says NOTHING is a different case and is not an error. Absence
/// of a witness is not evidence of corruption, and the types measured off the
/// tensor list are right whatever the header does or does not repeat; erroring
/// here would also reject a file whose config the caller supplies with
/// `--config-dir`, where the header is never consulted at all.
///
/// That tolerance is only safe because the caller refuses the case it creates.
/// A header with no per-layer counts leaves
/// [`apply_gemma4_attention_geometry`] unable to state
/// `num_global_key_value_heads`, and a synthesized config would then describe
/// the global layers with the sliding layers' KV head count — which nothing
/// downstream catches, because the quantized load path discards `out_features`
/// and the mismatch only surfaces as an abort inside `reshape` at the first
/// token. So `convert_gguf_to_safetensors` requires both counts before it
/// writes anything, and this helper is left free to answer the question it can
/// actually answer.
pub(super) fn gemma4_layer_types_from_missing_v(gguf: &GgufFile) -> Result<Option<Vec<String>>> {
    let mut layers = std::collections::BTreeSet::new();
    for tensor in &gguf.tensors {
        if let Some(rest) = tensor.name.strip_prefix("blk.")
            && let Some((idx, _)) = rest.split_once('.')
            && let Ok(n) = idx.parse::<u32>()
        {
            layers.insert(n);
        }
    }

    let missing_v: std::collections::BTreeSet<u32> = layers
        .iter()
        .copied()
        .filter(|layer| {
            let prefix = format!("blk.{layer}.attn_v");
            !gguf.tensors.iter().any(|t| t.name.starts_with(&prefix))
        })
        .collect();

    // Not the interleave: every layer projects V (an ordinary checkpoint), or
    // none does (a V-less file is not the sliding/global mix this describes).
    // Neither may flip the flag, and neither is an error.
    if missing_v.is_empty() || missing_v.len() == layers.len() {
        return Ok(None);
    }

    // Both the emitted `layer_types` and the `head_count_kv` comparison below
    // are positional — entry `i` describes block `i` — so they only mean
    // anything if the blocks run `0..N` with no gaps. `gemma4.block_count`, when
    // the file states it, must agree with that count; when it is absent there is
    // simply nothing to compare against, and refusing on that basis would reject
    // a file whose own tensor list is perfectly self-consistent.
    let block_count = gguf
        .metadata
        .get("gemma4.block_count")
        .and_then(GgufMetaValue::as_u32);
    if !layers.iter().copied().eq(0..layers.len() as u32)
        || block_count.is_some_and(|n| n as usize != layers.len())
    {
        return Err(Error::from_reason(format!(
            "Gemma4 GGUF omits 'attn_v' on {} of {} decoder blocks, but its blocks are not \
             exactly 0..gemma4.block_count ({block_count:?}) — the tensor list is truncated or \
             renumbered, refusing to read it as the key-equals-value attention layout",
            missing_v.len(),
            layers.len(),
        )));
    }

    let types: Vec<String> = layers
        .iter()
        .map(|layer| {
            if missing_v.contains(layer) {
                "full_attention".to_string()
            } else {
                "sliding_attention".to_string()
            }
        })
        .collect();

    // `head_count_kv` only carries per-layer information when it is an ARRAY. A
    // scalar states one count for the whole model and an absent key states
    // nothing at all; neither can mark which layers are global, so neither
    // contradicts the tensor list. Return the measured answer instead of
    // erroring — see the doc comment for why absence is not corruption.
    if !gemma4_kv_head_counts_are_per_layer(&gguf.metadata) {
        return Ok(Some(types));
    }

    let kv_per_layer = gemma4_kv_head_counts(&gguf.metadata);
    if kv_per_layer.len() != layers.len() {
        return Err(Error::from_reason(format!(
            "Gemma4 GGUF omits 'attn_v' on {} of {} decoder blocks, but \
             'gemma4.attention.head_count_kv' holds {} entries instead of one per layer — \
             nothing corroborates which layers are global, refusing to read it as the \
             key-equals-value attention layout",
            missing_v.len(),
            layers.len(),
            kv_per_layer.len(),
        )));
    }

    let fewest_kv_heads = kv_per_layer.iter().copied().min().ok_or_else(|| {
        Error::from_reason(
            "Gemma4 GGUF 'gemma4.attention.head_count_kv' is empty after the per-layer length check",
        )
    })?;
    let global_by_kv: std::collections::BTreeSet<u32> = kv_per_layer
        .iter()
        .enumerate()
        .filter(|&(_, &heads)| heads == fewest_kv_heads)
        .map(|(idx, _)| idx as u32)
        .collect();
    if global_by_kv != missing_v {
        return Err(Error::from_reason(format!(
            "Gemma4 GGUF omits 'attn_v' on layers {missing_v:?}, but \
             'gemma4.attention.head_count_kv' puts its {fewest_kv_heads}-head layers at \
             {global_by_kv:?} — the tensor list and the header disagree about which layers are \
             global, refusing to read it as the key-equals-value attention layout"
        )));
    }

    Ok(Some(types))
}

/// Whether `gemma4.attention.head_count_kv` is spelled as an array, the only
/// form that says anything per layer.
///
/// [`gemma4_kv_head_counts`] flattens a scalar into a one-element vector so the
/// geometry helper can still use it, which makes a scalar indistinguishable from
/// a one-entry array by length alone. The cross-check needs the distinction: a
/// scalar is silence, not a contradicting witness.
fn gemma4_kv_head_counts_are_per_layer(metadata: &HashMap<String, GgufMetaValue>) -> bool {
    matches!(
        metadata.get("gemma4.attention.head_count_kv"),
        Some(GgufMetaValue::ArrayI32(_) | GgufMetaValue::ArrayU32(_))
    )
}

/// Whether a config already states `key`, looked up the way the Gemma4 loader
/// looks it up: `text_config` first, then the top level (`get_config_bool` and
/// `parse_layer_types` in `models/gemma4/persistence.rs`). Checking both means a
/// nested statement is honored even though the converter writes flat keys — a
/// top-level write would be shadowed by `text_config` and silently do nothing.
pub(super) fn gemma4_config_states(config: &serde_json::Value, key: &str) -> bool {
    config
        .get("text_config")
        .and_then(|text_config| text_config.get(key))
        .is_some()
        || config.get(key).is_some()
}

/// The per-layer KV head counts a Gemma4 GGUF declares, empty when the key is
/// absent.
///
/// Gemma4 varies the KV head count per layer, so `head_count_kv` is an *array*
/// rather than the scalar the generic metadata mapping handles. Shared by
/// [`gemma4_layer_types_from_missing_v`] and
/// [`apply_gemma4_attention_geometry`] so the array the layer types are checked
/// against is literally the array the geometry is built from.
fn gemma4_kv_head_counts(metadata: &HashMap<String, GgufMetaValue>) -> Vec<u32> {
    match metadata.get("gemma4.attention.head_count_kv") {
        Some(GgufMetaValue::ArrayI32(v)) => v.iter().map(|&n| n as u32).collect(),
        Some(GgufMetaValue::ArrayU32(v)) => v.clone(),
        Some(scalar) => scalar.as_u32().into_iter().collect(),
        None => Vec::new(),
    }
}

/// Whether `head_count_kv` can give [`apply_gemma4_attention_geometry`] BOTH the
/// sliding and the global KV head count for `layer_types` — literally the pair
/// of lookups that helper's `pick` makes, so the two cannot disagree about what
/// counts as "stated".
pub(super) fn gemma4_kv_counts_cover_both_layer_types(
    metadata: &HashMap<String, GgufMetaValue>,
    layer_types: &[String],
) -> bool {
    let kv_per_layer = gemma4_kv_head_counts(metadata);
    [false, true].into_iter().all(|global| {
        layer_types
            .iter()
            .position(|t| (t == "full_attention") == global)
            .is_some_and(|idx| idx < kv_per_layer.len())
    })
}

/// How `gemma4.attention.head_count_kv` is spelled, for the error raised when it
/// cannot supply both counts.
pub(super) fn describe_gemma4_kv_head_counts(metadata: &HashMap<String, GgufMetaValue>) -> String {
    match metadata.get("gemma4.attention.head_count_kv") {
        None => "the key is absent".to_string(),
        Some(GgufMetaValue::ArrayI32(_) | GgufMetaValue::ArrayU32(_)) => {
            format!("it holds {} entries", gemma4_kv_head_counts(metadata).len())
        }
        Some(_) => "it is a single scalar covering the whole model".to_string(),
    }
}

/// Fill in the Gemma4 attention geometry that the generic metadata mapping
/// cannot express.
///
/// Gemma4 decouples the head dimension from `hidden_size / num_attention_heads`
/// and uses a different one per layer type — 512 on global layers and 256 on
/// sliding ones for the 12B, against a derived value of 240 that matches
/// neither. It also varies the KV head count per layer, so `head_count_kv` is
/// an *array* in the GGUF rather than a scalar, and the generic mapping (which
/// handles scalars only) drops it entirely, leaving the loader on its default
/// of 2.
///
/// `layer_types` says which entry of that array is which: the sliding count
/// becomes `num_key_value_heads` and the global one
/// `num_global_key_value_heads`, mirroring how `Gemma4Config::effective_*`
/// reads them back.
pub(super) fn apply_gemma4_attention_geometry(
    config: &mut serde_json::Map<String, serde_json::Value>,
    metadata: &HashMap<String, GgufMetaValue>,
    layer_types: Option<&[String]>,
) {
    let mut put = |key: &str, value: u32| {
        config.insert(key.to_string(), serde_json::Value::Number(value.into()));
    };

    let global_head_dim = metadata
        .get("gemma4.attention.key_length")
        .and_then(|v| v.as_u32());
    let sliding_head_dim = metadata
        .get("gemma4.attention.key_length_swa")
        .and_then(|v| v.as_u32())
        .or(global_head_dim);

    // `head_dim` is the sliding one; global layers read `global_head_dim`.
    if let Some(hd) = sliding_head_dim {
        put("head_dim", hd);
    }
    if let Some(hd) = global_head_dim {
        put("global_head_dim", hd);
    }
    if let Some(w) = metadata
        .get("gemma4.attention.sliding_window")
        .and_then(|v| v.as_u32())
    {
        put("sliding_window", w);
    }

    let kv_per_layer = gemma4_kv_head_counts(metadata);
    if kv_per_layer.is_empty() {
        return;
    }

    let pick = |global: bool| -> Option<u32> {
        let types = layer_types?;
        let idx = types
            .iter()
            .position(|t| (t == "full_attention") == global)?;
        kv_per_layer.get(idx).copied()
    };

    if let Some(kv) = pick(false).or_else(|| kv_per_layer.first().copied()) {
        put("num_key_value_heads", kv);
    }
    if let Some(kv) = pick(true) {
        put("num_global_key_value_heads", kv);
    }
}

/// Whether a config (supplied or synthesized) ties the output head to the
/// embedding table: `tie_word_embeddings` at the top level or under
/// `text_config` (the multimodal Gemma4 / Muse shape). Missing means untied.
pub(super) fn config_ties_word_embeddings(config: &serde_json::Value) -> bool {
    config
        .get("tie_word_embeddings")
        .or_else(|| {
            config
                .get("text_config")
                .and_then(|text| text.get("tie_word_embeddings"))
        })
        .and_then(serde_json::Value::as_bool)
        .unwrap_or(false)
}

/// The last path component of a 2-D K-quant linear the converter may store in
/// the Tiled64 layout. An allowlist rather than "every 2-D K-quant tensor":
/// the tiled bytes are only readable through a `QuantizedLinear` built by the
/// family loaders' shared K-quant builder, so only the projections known to
/// take that route qualify. Left row-major on purpose:
///   * embeddings / tied heads (`embed_tokens`, `token_embd`, `embedding`,
///     `embed_tokens_per_layer`): row gathers and `Embedding::as_linear`;
///   * router gates (`mlp.gate`, `shared_expert_gate`, `feed_forward.gate`):
///     `N = num_experts`, not worth a layout;
///   * GDN `in_proj_b` / `in_proj_a` (`N = num_v_heads`, never whole tiles —
///     the loader pads and tiles the merged pair itself);
///   * 3-D expert stacks (`switch_mlp.*`): gathered row-wise, excluded by rank
///     before the name is consulted.
pub(super) const KQUANT_TILED_DISK_PROJECTIONS: [&str; 13] = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
    "in_proj_qkv",
    "in_proj_z",
    "in_proj_qkvz",
    "out_proj",
    "fc",
    "per_layer_model_projection",
];

/// Whether a converted tensor (HF-named `prefix`, the key without `.weight`)
/// is a projection the converter may store tiled; `lm_head` only when untied
/// (a tied checkpoint reads the embedding table as its head, and a loader
/// that drops `lm_head.*` under `tie_word_embeddings` never sees the marker).
fn kquant_tiled_disk_candidate(prefix: &str, tie_word_embeddings: bool) -> bool {
    if prefix.contains(".loop_ctrl.") {
        return false;
    }
    let last = prefix.rsplit('.').next().unwrap_or(prefix);
    if last == "lm_head" {
        return !tie_word_embeddings;
    }
    KQUANT_TILED_DISK_PROJECTIONS.contains(&last)
}

/// Permute every eligible 2-D K-quant group in `weights` into the Tiled64
/// layout (`kquant_tile_rows`, a CPU reshape/transpose on the already-repacked
/// arrays) before the save, and return the config-normalized prefixes that
/// were tiled so `preserved_source_quantization` can mark them
/// `"layout": "t64"`.
///
/// Eligibility: the prefix is a [`kquant_tiled_disk_candidate`], its profile
/// is a K-quant mode, the group is complete (`.weight` uint32 2-D, `.scales`,
/// `.biases` 2-D), and the shape is [`kquant_tileable`] (`N % 64 == 0`,
/// `K % 256 == 0`). Odd widths are NOT padded on disk: the loader keeps its
/// pad-at-load merge for those (`in_proj_ba`). A tensor left row-major loads
/// exactly as before (permute-at-load on Metal), so a checkpoint may mix both.
///
/// The arrays are evaluated here, one group at a time, so the tiled copy and
/// its row-major source coexist only per tensor — the converter already holds
/// the whole repacked model, and the save drains the map afterwards.
fn tile_kquant_weights_for_disk(
    weights: &mut HashMap<String, MxArray>,
    profiles: &std::collections::BTreeMap<String, SourceQuantProfile>,
    tie_word_embeddings: bool,
) -> Result<std::collections::BTreeSet<String>> {
    use crate::models::quant_dispatch::{kquant_mode_params, parse_mode_str};
    let mut tiled = std::collections::BTreeSet::new();
    let weight_keys: Vec<String> = weights
        .keys()
        .filter(|key| key.ends_with(".weight"))
        .cloned()
        .collect();
    for weight_key in weight_keys {
        let prefix = &weight_key[..weight_key.len() - ".weight".len()];
        if !kquant_tiled_disk_candidate(prefix, tie_word_embeddings) {
            continue;
        }
        let normalized = super::normalize_override_key(prefix);
        let Some(profile) = profiles.get(&normalized) else {
            continue;
        };
        if !profile.is_k_quant() {
            continue;
        }
        let Some(kq) = parse_mode_str(Some(profile.mode)).and_then(kquant_mode_params) else {
            continue;
        };
        let scales_key = format!("{prefix}.scales");
        let biases_key = format!("{prefix}.biases");
        let (Some(weight), Some(scales), Some(biases)) = (
            weights.get(&weight_key),
            weights.get(&scales_key),
            weights.get(&biases_key),
        ) else {
            continue;
        };
        let w_shape = weight.shape()?;
        if weight.dtype()? != DType::Uint32
            || w_shape.len() != 2
            || scales.ndim()? != 2
            || biases.ndim()? != 2
        {
            continue;
        }
        let n = w_shape[0];
        let k = w_shape[1] * 32 / i64::from(kq.bits);
        if !kquant_tileable(n, k) {
            continue;
        }
        let per_group = i64::from(kq.scale_bytes_per_group);
        let per_super = i64::from(kq.bias_entries_per_super_block);
        let super_ratio = i64::from(kq.super_ratio);
        let tiled_weight = kquant_tile_rows(weight, i64::from(kq.bits))?;
        let tiled_scales = kquant_tile_rows(scales, super_ratio * per_group)?;
        let tiled_biases = kquant_tile_rows(biases, per_super)?;
        MxArray::eval_arrays_with_context(
            &[&tiled_weight, &tiled_scales, &tiled_biases],
            "tile_kquant_weights_for_disk",
        )?;
        weights.insert(weight_key.clone(), tiled_weight);
        weights.insert(scales_key, tiled_scales);
        weights.insert(biases_key, tiled_biases);
        tiled.insert(normalized);
    }
    if !tiled.is_empty() {
        info!(
            "Stored {} K-quant projections in the 64-row tiled layout (config layout=t64)",
            tiled.len()
        );
    }
    Ok(tiled)
}

/// The `quantization` block describing the written tensors.
///
/// `tiled` names the config-normalized prefixes `tile_kquant_weights_for_disk`
/// permuted (empty for a secondary output or a conversion that re-quantizes);
/// those entries carry `"layout": "t64"`. The layout never reaches the
/// block-level default — it is a per-tensor fact, and the default stays what a
/// reader that ignores the field expects.
pub(super) fn preserved_source_quantization(
    gguf: &GgufFile,
    import_k_quants: bool,
    tiled: &std::collections::BTreeSet<String>,
) -> Result<Option<serde_json::Value>> {
    let mut profiles = source_quantization_profiles(gguf, import_k_quants)?;
    for (prefix, profile) in profiles.iter_mut() {
        if tiled.contains(prefix) {
            *profile = profile.with_layout(KQuantLayout::Tiled64);
        }
    }
    let mut profile_counts = HashMap::<SourceQuantProfile, usize>::new();
    for &profile in profiles.values() {
        *profile_counts
            .entry(profile.with_layout(KQuantLayout::RowMajor))
            .or_default() += 1;
    }

    if profiles.is_empty() {
        return Ok(None);
    }

    let default_profile = profile_counts
        .into_iter()
        .max_by_key(|&(profile, count)| (count, profile))
        .map(|(profile, _)| profile)
        .ok_or_else(|| {
            Error::from_reason("non-empty source quantization profiles imply a profile count")
        })?;
    let mixed = profiles
        .values()
        .any(|&profile| profile.with_layout(KQuantLayout::RowMajor) != default_profile);

    let mut quant = serde_json::Map::new();
    quant.insert("bits".to_string(), serde_json::json!(default_profile.bits));
    quant.insert(
        "group_size".to_string(),
        serde_json::json!(default_profile.group_size),
    );
    quant.insert("mode".to_string(), serde_json::json!(default_profile.mode));
    if let Some(zero_point) = default_profile.symmetric_zero_point {
        quant.insert(
            SYMMETRIC_ZERO_POINT_KEY.to_string(),
            serde_json::json!(zero_point),
        );
    }
    for (prefix, profile) in profiles {
        // In a mixed file every source-quantized tensor gets an entry, so the
        // top-level triple is only a fallback and cannot misdecode the odd ones
        // out. K-quant tensors are named even in a file that looks uniform:
        // Unsloth Dynamic GGUFs mix formats by construction, and a reader that
        // consulted only the top-level triple would decode the tensors it does
        // not cover with the wrong kernel and group size.
        if mixed || profile.requires_explicit_entry() {
            quant.insert(prefix, profile.to_json());
        }
    }
    Ok(Some(serde_json::Value::Object(quant)))
}

pub(super) fn source_quantization_profiles(
    gguf: &GgufFile,
    import_k_quants: bool,
) -> Result<std::collections::BTreeMap<String, SourceQuantProfile>> {
    let mut profiles = std::collections::BTreeMap::new();
    for tensor in &gguf.tensors {
        if is_gather_only_mxfp8(tensor) {
            continue;
        }
        if !import_k_quants && tensor.tensor_type.k_quant_format().is_some() {
            continue;
        }
        let Some(profile) = SourceQuantProfile::for_gguf_type(tensor.tensor_type) else {
            continue;
        };
        let Some(mapped) = gguf_name_to_hf_for_metadata(&tensor.name, &gguf.metadata) else {
            continue;
        };
        // CLEF decision-head tensors are extracted into joint_head.safetensors
        // and never land in model.safetensors; a quantization entry for them
        // would describe keys the file does not contain.
        if is_clef_main_gguf(&gguf.metadata)
            && (mapped.starts_with("dec.")
                || mapped.starts_with("decision.")
                || mapped.starts_with("token_types."))
        {
            continue;
        }
        let prefix = mapped.strip_suffix(".weight").unwrap_or(&mapped);
        let prefix = super::normalize_override_key(prefix);
        if let Some(previous) = profiles.insert(prefix.clone(), profile)
            && previous != profile
        {
            return Err(Error::from_reason(format!(
                "GGUF source quantization collision: '{prefix}' resolves to both {} and {} tensors",
                previous.describe(),
                profile.describe()
            )));
        }
    }
    Ok(profiles)
}

fn muse_dflash_config_value(gguf: &GgufFile) -> Result<serde_json::Value> {
    if !is_muse_glimmer_dflash_gguf(&gguf.metadata) {
        let architecture = gguf
            .metadata
            .get("general.architecture")
            .and_then(GgufMetaValue::as_str)
            .unwrap_or("<missing>");
        return Err(Error::from_reason(format!(
            "Muse-Glimmer --draft requires a DFlash GGUF (general.architecture=dflash), got '{architecture}'"
        )));
    }
    let read_u32 = |key: &str| -> Result<u32> {
        let value = gguf
            .metadata
            .get(key)
            .ok_or_else(|| Error::from_reason(format!("DFlash GGUF is missing '{key}'")))?;
        value.as_u32().ok_or_else(|| {
            Error::from_reason(format!(
                "DFlash GGUF metadata '{key}' must be a nonnegative integer that fits u32"
            ))
        })
    };
    let target_layers = match gguf.metadata.get("dflash.target_layers") {
        Some(GgufMetaValue::ArrayU32(values)) => values.clone(),
        Some(GgufMetaValue::ArrayI32(values)) => values
            .iter()
            .map(|&value| u32::try_from(value))
            .collect::<std::result::Result<Vec<_>, _>>()
            .map_err(|_| Error::from_reason("DFlash target_layers contains a negative index"))?,
        _ => {
            return Err(Error::from_reason(
                "DFlash GGUF is missing its target_layers array",
            ));
        }
    };
    let target_layers = target_layers
        .into_iter()
        .map(|layer| {
            layer.checked_sub(1).ok_or_else(|| {
                Error::from_reason("DFlash target_layers are 1-based and cannot contain 0")
            })
        })
        .collect::<Result<Vec<_>>>()?;
    Ok(serde_json::json!({
        "num_hidden_layers": read_u32("dflash.block_count")?,
        "block_size": read_u32("dflash.block_size")?,
        "hidden_size": read_u32("dflash.embedding_length")?,
        "intermediate_size": read_u32("dflash.feed_forward_length")?,
        "num_attention_heads": read_u32("dflash.attention.head_count")?,
        "num_key_value_heads": read_u32("dflash.attention.head_count_kv")?,
        "head_dim": read_u32("dflash.attention.key_length")?,
        "sliding_window": read_u32("dflash.attention.sliding_window")?,
        "max_position_embeddings": read_u32("dflash.context_length")?,
        "rms_norm_eps": gguf.metadata
            .get("dflash.attention.layer_norm_rms_epsilon")
            .and_then(GgufMetaValue::as_f32)
            .ok_or_else(|| Error::from_reason("DFlash GGUF is missing its RMS epsilon"))?,
        "rope_theta": gguf.metadata
            .get("dflash.rope.freq_base")
            .and_then(GgufMetaValue::as_f32)
            .ok_or_else(|| Error::from_reason("DFlash GGUF is missing its RoPE theta"))?,
        "target_layers": target_layers,
        "mask_token_id": read_u32("tokenizer.ggml.mask_token_id")?,
        "causal": false,
    }))
}

fn validate_muse_dflash_tensor_descriptors(
    gguf: &GgufFile,
    config: &crate::models::muse_glimmer::config::MuseGlimmerDFlashConfig,
) -> Result<()> {
    let dimension = |name: &str, value: usize| {
        u64::try_from(value).map_err(|_| {
            Error::from_reason(format!(
                "DFlash {name} {value} cannot be represented as a GGUF dimension"
            ))
        })
    };
    let hidden = dimension("hidden_size", config.hidden_size)?;
    let intermediate = dimension("intermediate_size", config.intermediate_size)?;
    let head_dim = dimension("head_dim", config.head_dim)?;
    let query_width = dimension(
        "query width",
        config
            .num_attention_heads
            .checked_mul(config.head_dim)
            .ok_or_else(|| Error::from_reason("DFlash query width overflows usize"))?,
    )?;
    let kv_width = dimension(
        "KV width",
        config
            .num_key_value_heads
            .checked_mul(config.head_dim)
            .ok_or_else(|| Error::from_reason("DFlash KV width overflows usize"))?,
    )?;
    let context_width = dimension(
        "context projection width",
        config
            .hidden_size
            .checked_mul(config.target_layers.len())
            .ok_or_else(|| Error::from_reason("DFlash context projection width overflows usize"))?,
    )?;

    let mut required = Vec::<(String, Vec<u64>)>::with_capacity(
        3usize.saturating_add(config.num_hidden_layers.saturating_mul(11)),
    );
    required.push(("fc.weight".to_string(), vec![hidden, context_width]));
    required.push(("enc.output_norm.weight".to_string(), vec![hidden]));
    required.push(("output_norm.weight".to_string(), vec![hidden]));
    for index in 0..config.num_hidden_layers {
        let base = format!("blk.{index}");
        required.extend([
            (format!("{base}.attn_norm.weight"), vec![hidden]),
            (format!("{base}.ffn_norm.weight"), vec![hidden]),
            (format!("{base}.attn_q_norm.weight"), vec![head_dim]),
            (format!("{base}.attn_k_norm.weight"), vec![head_dim]),
            (format!("{base}.attn_q.weight"), vec![query_width, hidden]),
            (format!("{base}.attn_k.weight"), vec![kv_width, hidden]),
            (format!("{base}.attn_v.weight"), vec![kv_width, hidden]),
            (
                format!("{base}.attn_output.weight"),
                vec![hidden, query_width],
            ),
            (
                format!("{base}.ffn_gate.weight"),
                vec![intermediate, hidden],
            ),
            (format!("{base}.ffn_up.weight"), vec![intermediate, hidden]),
            (
                format!("{base}.ffn_down.weight"),
                vec![hidden, intermediate],
            ),
        ]);
    }

    let mut descriptors = HashMap::with_capacity(gguf.tensors.len());
    for tensor in &gguf.tensors {
        if descriptors.insert(tensor.name.as_str(), tensor).is_some() {
            return Err(Error::from_reason(format!(
                "DFlash GGUF contains duplicate tensor descriptor '{}'",
                tensor.name
            )));
        }
    }
    for (name, expected) in required {
        let tensor = descriptors.get(name.as_str()).ok_or_else(|| {
            Error::from_reason(format!("DFlash GGUF is missing required tensor '{name}'"))
        })?;
        let actual = tensor.dims.iter().rev().copied().collect::<Vec<_>>();
        if actual != expected {
            return Err(Error::from_reason(format!(
                "DFlash GGUF tensor '{name}' has MLX shape {actual:?}; expected {expected:?} from dflash_config"
            )));
        }
    }
    Ok(())
}

/// Where both a SafeTensors target override and a DFlash draft override land
/// once `normalize_override_key` has reduced them, so a key here names one of
/// the two and the config does not say which.
const UNSCOPED_LAYER_OVERRIDE_PREFIX: &str = "language_model.model.layers.";

/// Secondary Muse mmproj files share the target's config.json. Unlike a
/// uniform affine companion, Meta's file deliberately mixes Q4_K and Q6_K,
/// so every packed projection needs an explicit mode entry in that shared
/// config; the text model's top-level default cannot describe both.
pub(super) fn prepare_muse_secondary_config(
    config_path: &Path,
    gguf: &GgufFile,
    import_k_quants: bool,
) -> Result<Option<String>> {
    let profiles = source_quantization_profiles(gguf, import_k_quants)?;
    let is_dflash = is_muse_glimmer_dflash_gguf(&gguf.metadata);
    if profiles.is_empty() && !is_dflash {
        return Ok(None);
    }
    let data = fs::read_to_string(config_path).map_err(|e| {
        Error::from_reason(format!(
            "Muse-Glimmer companion GGUF needs the primary model config at {}: {e}",
            config_path.display()
        ))
    })?;
    let mut config: serde_json::Value = serde_json::from_str(&data).map_err(|e| {
        Error::from_reason(format!("Failed to parse {}: {e}", config_path.display()))
    })?;

    // `MuseGlimmerConfig`'s `Option<MuseGlimmerDFlashConfig>` reads an explicit
    // `null` as absent, so key presence is not the marker: a config spelling
    // the optional field out as null carries no companion at all.
    let carries_merged_dflash = config
        .get("dflash_config")
        .is_some_and(|value| !value.is_null());

    if !profiles.is_empty() {
        // Secondary outputs are written row-major (no tiling pass), so no
        // entry carries a layout.
        let companion_quantization = preserved_source_quantization(
            gguf,
            import_k_quants,
            &std::collections::BTreeSet::new(),
        )?
        .ok_or_else(|| {
            Error::from_reason(
                "Muse-Glimmer companion has quantized profiles but no quantization metadata",
            )
        })?;
        // The two aliases name one block, so it is built once and written to
        // both: a target carrying only `quantization` must not gain a
        // `quantization_config` that describes a different checkpoint, and the
        // loader rejects a config whose aliases disagree.
        let mut target_block = None;
        for key in ["quantization", "quantization_config"] {
            let Some(alias) = config.get(key) else {
                continue;
            };
            let alias = alias.as_object().ok_or_else(|| {
                Error::from_reason(format!(
                    "Muse-Glimmer companion GGUF is K-quantized but {} has a non-object '{key}'",
                    config_path.display()
                ))
            })?;
            if let Some(sibling) = &target_block {
                if sibling != alias {
                    return Err(Error::from_reason(format!(
                        "Muse-Glimmer target {} has conflicting 'quantization' and \
                         'quantization_config' blocks; they must be identical",
                        config_path.display()
                    )));
                }
            } else {
                target_block = Some(alias.clone());
            }
        }

        // A completed companion merge leaves `dflash_config` beside a block
        // whose target overrides have all been rescoped away from
        // `UNSCOPED_LAYER_OVERRIDE_PREFIX` and whose remaining entries under it
        // are the draft's. Rescoping those would invent a target override, and
        // the spelling alone cannot distinguish them. The marker by itself does
        // not prove this: `--config-dir` at an already converted directory
        // copies it forward beside a block a quantizing or source-preserving
        // primary rebuilt one wrapper deeper. That primary rebuilds neither
        // alias when its GGUF is dense and no quantization was asked for, so
        // the copied block reaches this merge verbatim, describing another
        // checkpoint's weights. This binds the block rather than the running
        // companion — the loop below walks the target block, so a vision pass
        // over the same config invents the same phantom.
        if carries_merged_dflash
            && let Some(stale) = target_block.as_ref().and_then(|block| {
                block
                    .keys()
                    .find(|key| key.starts_with(UNSCOPED_LAYER_OVERRIDE_PREFIX))
            })
        {
            return Err(Error::from_reason(format!(
                "{} carries a merged DFlash companion and its quantization block still holds \
                 '{stale}', which a previous draft pass wrote in the namespace a target \
                 override also uses; nothing on disk records which of the two it is. Point \
                 --config-dir at the base model directory instead of a converted output, or \
                 re-run the primary conversion so it rebuilds the quantization block.",
                config_path.display()
            )));
        }

        // SafeTensors conversion writes target overrides as
        // `language_model.model.layers.*`, which the shared parser reduces to
        // the same bare `layers.*` namespace used by DFlash. Scope the target
        // entries one wrapper deeper before adding companion profiles so target
        // and draft layer 0 cannot overwrite each other. Main-GGUF conversion
        // already emits this scoped form. Only a block that came from a target
        // alias is rescoped: the companion's own keys are already in the draft
        // namespace, and the profiles below restate them verbatim.
        let mut quant = match target_block {
            Some(mut block) => {
                let target_keys = block
                    .keys()
                    .filter_map(|entry| {
                        entry
                            .strip_prefix(UNSCOPED_LAYER_OVERRIDE_PREFIX)
                            .map(|rest| (entry.clone(), rest.to_string()))
                    })
                    .collect::<Vec<_>>();
                for (source, rest) in target_keys {
                    let value = block.remove(&source).ok_or_else(|| {
                        Error::from_reason(format!(
                            "collected quantization key '{source}' vanished from the override block"
                        ))
                    })?;
                    let target = format!("language_model.model.language_model.layers.{rest}");
                    if block.insert(target.clone(), value).is_some() {
                        return Err(Error::from_reason(format!(
                            "Muse-Glimmer companion quantization collides with existing scoped target override '{target}'"
                        )));
                    }
                }
                block
            }
            None => companion_quantization.as_object().cloned().ok_or_else(|| {
                Error::from_reason("preserved_source_quantization did not build a JSON object")
            })?,
        };
        for (prefix, profile) in &profiles {
            quant.insert(prefix.clone(), profile.to_json());
        }
        let quant = serde_json::Value::Object(quant);
        config["quantization"] = quant.clone();
        config["quantization_config"] = quant;
    }

    if is_dflash {
        config["dflash_config"] = muse_dflash_config_value(gguf)?;
    }

    let output = serde_json::to_string_pretty(&config)
        .map_err(|e| Error::from_reason(format!("Failed to serialize config: {e}")))?;
    if is_dflash {
        let validated =
            crate::models::muse_glimmer::config::MuseGlimmerConfig::from_json_str(&output)?;
        validate_muse_dflash_tensor_descriptors(
            gguf,
            validated
                .dflash_config
                .as_ref()
                .ok_or_else(|| Error::from_reason("validated DFlash config must be present"))?,
        )?;
    }
    Ok(Some(output))
}

// ── Dtype Conversion ────────────────────────────────────────────────────────

pub(super) fn convert_tensor_dtype(arr: MxArray, target: DType) -> Result<MxArray> {
    let current = arr.dtype()?;
    if current == target {
        return Ok(arr);
    }
    arr.astype_cpu(target)
}

// ── NAPI Export ──────────────────────────────────────────────────────────────

/// Header-only DFlash validation for the CLI's transactional ordering. This
/// runs before the primary conversion touches its output directory.
#[napi]
pub fn preflight_muse_dflash_gguf(input_path: String, target_config_dir: String) -> Result<()> {
    let gguf = parse_gguf(&input_path)?;
    super::gguf_source::reject_split(&gguf, Path::new(&input_path))?;
    source_quantization_profiles(&gguf, true)?;
    let mut target: serde_json::Value = serde_json::from_str(
        &fs::read_to_string(Path::new(&target_config_dir).join("config.json")).map_err(
            |error| {
                Error::from_reason(format!(
                    "Muse-Glimmer --draft preflight could not read target config: {error}"
                ))
            },
        )?,
    )
    .map_err(|error| Error::from_reason(format!("Invalid Muse-Glimmer target config: {error}")))?;
    target["dflash_config"] = muse_dflash_config_value(&gguf)?;
    let merged = serde_json::to_string(&target).map_err(|error| {
        Error::from_reason(format!("Failed to serialize DFlash preflight: {error}"))
    })?;
    let validated = crate::models::muse_glimmer::config::MuseGlimmerConfig::from_json_str(&merged)?;
    validate_muse_dflash_tensor_descriptors(
        &gguf,
        validated
            .dflash_config
            .as_ref()
            .ok_or_else(|| Error::from_reason("validated DFlash config must be present"))?,
    )?;
    Ok(())
}

#[napi(object)]
pub struct GgufConversionOptions {
    /// Path to the GGUF file
    pub input_path: String,

    /// Output directory for converted SafeTensors model
    pub output_dir: String,

    /// Optional directory containing the authoritative HuggingFace config and
    /// tokenizer/processor assets. GGUF metadata is not rich enough to recreate
    /// unified Gemma4 config fields such as head_dim, layer_types, vision, and
    /// audio configuration exactly.
    pub config_source_dir: Option<String>,

    /// Target dtype: "float32", "float16", "bfloat16" (default: keep original)
    pub dtype: Option<String>,

    /// Enable verbose logging
    pub verbose: Option<bool>,

    /// Enable quantization of converted weights
    pub quantize: Option<bool>,

    /// Quantization bits (default: 4)
    pub quant_bits: Option<i32>,

    /// Quantization group size (default: 64)
    pub quant_group_size: Option<i32>,

    /// Quantization mode: "affine" or "mxfp8"
    pub quant_mode: Option<String>,

    /// Quantization recipe for per-layer mixed-bit quantization.
    /// Options: mixed_2_6, mixed_3_4, mixed_3_6, mixed_4_6, qwen3_5, unsloth
    pub quant_recipe: Option<String>,

    /// Path to an imatrix GGUF file for AWQ-style pre-scaling.
    /// Improves quantization quality by amplifying important weight channels.
    pub imatrix_path: Option<String>,

    /// Output filename (default: "model.safetensors").
    /// Useful for saving vision weights separately (e.g., "vision.safetensors").
    pub output_filename: Option<String>,

    /// When true, remap LLM weight keys for VLM compatibility:
    /// "model.X" → "language_model.model.X", "lm_head.X" → "language_model.lm_head.X"
    /// This makes the safetensors compatible with mlx-vlm.
    pub vlm_key_prefix: Option<bool>,

    /// Upgrade quantization to micro-scaling FP (mxfp4 / mxfp8).
    /// When true, applies after the recipe predicate: eligible 8-bit affine
    /// decisions become mxfp8 and 4-bit become mxfp4. Kept affine (not upgraded):
    /// affine-only loaders (lm_head, embed_tokens, router.proj,
    /// embedding_projection) at their recipe bits, MoE router gates (8-bit affine),
    /// and the recipe-pinned attention/GDN projections (o_proj / out_proj /
    /// in_proj_a / in_proj_b, 8-bit affine). Requires `quant_mode = "affine"`.
    /// Forces `group_size = 32` for upgraded layers.
    pub quant_mxfp: Option<bool>,

    /// Import supported ggml K/IQ tensors as native MLX packed arrays instead of
    /// rejecting them (default: false). The blocks are repacked, never
    /// dequantized, so the output preserves the source quantized values. IQ3_S
    /// expands only its integer grid/sign encoding to signed 8-bit codes.
    /// With this off, Q6_K remains the Gemma4 token-embedding BF16 fallback and
    /// Q4_K / Q5_K are an error.
    pub import_k_quants: Option<bool>,

    /// Preserve Qwen3.5/3.8 GGUF GDN tensors in llama.cpp's tiled value-head
    /// order. The runtime consumes this layout directly and avoids any packed
    /// weight permutation. Intended for native GGUF execution.
    pub native_qwen35_layout: Option<bool>,
}

#[napi(object)]
pub struct GgufConversionResult {
    pub num_tensors: i32,
    pub num_parameters: i64,
    pub output_path: String,
    pub tensor_names: Vec<String>,
    pub source_format: String,
}

/// HF 1017 `tokenizer.json`'s `pre_tokenizer`, verbatim: the GGUF
/// `tokenizer.ggml.pre = "joyai-llm"` vocabulary (DeepSeek-V4.1) splits digits
/// in runs of 3 and CJK/kana runs before the word split. Hy4-flash's
/// `tokenizer.ggml.pre = "hy_v4"` HF `pre_tokenizer` is the same JSON.
const JOYAI_LLM_PRE_TOKENIZER: &str = r##"{"type":"Sequence","pretokenizers":[{"type":"Split","pattern":{"Regex":"\\p{N}{1,3}"},"behavior":"Isolated","invert":false},{"type":"Split","pattern":{"Regex":"[一-龥぀-ゟ゠-ヿ]+"},"behavior":"Isolated","invert":false},{"type":"Split","pattern":{"Regex":"[!\"#$%&'()*+,\\-./:;<=>?@\\[\\\\\\]^_`{|}~][A-Za-z]+|[^\r\n\\p{L}\\p{P}\\p{S}]?[\\p{L}\\p{M}]+| ?[\\p{P}\\p{S}]+[\r\n]*|\\s*[\r\n]+|\\s+(?!\\S)|\\s+"},"behavior":"Isolated","invert":false},{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":false}]}"##;

/// OpenAI GPT-4o / o200k `pre_tokenizer` regex (matching `llama-vocab.cpp`
/// `LLAMA_VOCAB_PRE_TYPE_GPT4O`, used by `tokenizer.ggml.pre = "inkling2"` and `"gpt-4o"`).
const GPT4O_PRE_TOKENIZER: &str = r##"{"type":"Sequence","pretokenizers":[{"type":"Split","pattern":{"Regex":"[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]*[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]+[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"},"behavior":"Isolated","invert":false},{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":false}]}"##;

/// The HF `tokenizer.json` of a GGUF-embedded GPT-2 BPE vocabulary, or `None`
/// when the GGUF carries none.
pub fn embedded_gpt2_tokenizer_json(
    metadata: &HashMap<String, GgufMetaValue>,
) -> Result<Option<serde_json::Value>> {
    let Some(GgufMetaValue::String(model)) = metadata.get("tokenizer.ggml.model") else {
        return Ok(None);
    };
    if model != "gpt2" {
        return Ok(None);
    }
    let Some(GgufMetaValue::ArrayString(tokens)) = metadata.get("tokenizer.ggml.tokens") else {
        return Ok(None);
    };
    let Some(GgufMetaValue::ArrayI32(types)) = metadata.get("tokenizer.ggml.token_type") else {
        return Ok(None);
    };
    let Some(GgufMetaValue::ArrayString(merges)) = metadata.get("tokenizer.ggml.merges") else {
        return Ok(None);
    };
    if tokens.len() != types.len() {
        return Err(Error::from_reason(format!(
            "GGUF tokenizer token/type length mismatch: {} tokens vs {} types",
            tokens.len(),
            types.len()
        )));
    }

    let pre = metadata
        .get("tokenizer.ggml.pre")
        .and_then(GgufMetaValue::as_str);
    let is_qwen4 = pre == Some("qwen4");
    // Qwen4 GGUFs store its six reasoning/tool XML tags as
    // GGML_TOKEN_TYPE_CONTROL (3) rather than USER_DEFINED (4). Emit them as
    // non-special so skip-special decode preserves them for reasoning/tool
    // parsing, while true control tokens (<|im_start|>, <|im_end|>,
    // <|endoftext|>, vision/audio, FIM) stay special.
    const QWEN4_NON_SPECIAL_CONTROL_TAGS: &[&str] = &[
        "<think>",
        "</think>",
        "<tool_call>",
        "</tool_call>",
        "<tool_response>",
        "</tool_response>",
    ];

    let mut vocab = serde_json::Map::new();
    let mut added = Vec::new();
    // `tokenizers` gives an added token absent from the model vocab the next
    // free id past the vocab, not its own: a special row below the last normal
    // row (DeepSeek-V4.1's BOS/EOS/pad at 0..2) must also be a vocab entry, as
    // in HF's tokenizer.json.
    let last_normal = types.iter().rposition(|&t| t == 1).unwrap_or(0);
    for (id, (token, token_type)) in tokens.iter().zip(types).enumerate() {
        if matches!(*token_type, 3 | 4) && id < last_normal {
            vocab.insert(token.clone(), serde_json::json!(id));
        }
        match *token_type {
            // GGML_TOKEN_TYPE_NORMAL
            1 => {
                vocab.insert(token.clone(), serde_json::json!(id));
            }
            // GGML_TOKEN_TYPE_CONTROL / USER_DEFINED are HF's added_tokens;
            // UNUSED rows deliberately remain ID holes. Splash
            // install/gguf.py (d8af1054): only CONTROL rows are special.
            // USER_DEFINED rows (`<think>`, `</think>`, `<tool_call>`) must
            // survive a skip-special decode, or the reasoning split and the
            // tool-call parser never see them.
            3 | 4 => {
                let special = *token_type == 3
                    && !(is_qwen4 && QWEN4_NON_SPECIAL_CONTROL_TAGS.contains(&token.as_str()));
                added.push(serde_json::json!({
                    "id": id,
                    "content": token,
                    "single_word": false,
                    "lstrip": false,
                    "rstrip": false,
                    "normalized": false,
                    "special": special
                }));
            }
            _ => {}
        }
    }

    let pre_tokenizer = match pre {
        Some("joyai-llm" | "hy_v4") => {
            serde_json::from_str(JOYAI_LLM_PRE_TOKENIZER).map_err(|error| {
                Error::from_reason(format!("joyai-llm pre-tokenizer JSON: {error}"))
            })?
        }
        Some("inkling2" | "gpt-4o") => {
            serde_json::from_str(GPT4O_PRE_TOKENIZER).map_err(|error| {
                Error::from_reason(format!("gpt-4o/inkling2 pre-tokenizer JSON: {error}"))
            })?
        }
        _ => serde_json::json!({
            "type": "Sequence",
            "pretokenizers": [
                {
                    "type": "Split",
                    "pattern": {"Regex": "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?[\\p{L}\\p{M}]+|\\p{N}| ?[^\\s\\p{L}\\p{M}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"},
                    "behavior": "Isolated",
                    "invert": false
                },
                {
                    "type": "ByteLevel",
                    "add_prefix_space": false,
                    "trim_offsets": false,
                    "use_regex": false
                }
            ]
        }),
    };
    let tokenizer = serde_json::json!({
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": added,
        // GGUF's embedded GPT-2 vocabulary and merges operate on the original
        // byte sequence. No standard metadata here declares Unicode
        // normalization, so synthesizing NFC would change decomposed prompts.
        "normalizer": null,
        "pre_tokenizer": pre_tokenizer,
        "post_processor": {
            "type": "ByteLevel",
            "add_prefix_space": false,
            "trim_offsets": false,
            "use_regex": false
        },
        "decoder": {
            "type": "ByteLevel",
            "add_prefix_space": false,
            "trim_offsets": false,
            "use_regex": false
        },
        "model": {
            "type": "BPE",
            "dropout": null,
            "unk_token": null,
            "continuing_subword_prefix": "",
            "end_of_word_suffix": "",
            "fuse_unk": false,
            "byte_fallback": false,
            "ignore_merges": is_qwen4,
            "vocab": vocab,
            "merges": merges
        }
    });
    Ok(Some(tokenizer))
}

pub(crate) fn write_embedded_gpt2_tokenizer(
    metadata: &HashMap<String, GgufMetaValue>,
    output_dir: &Path,
) -> Result<bool> {
    let Some(tokenizer) = embedded_gpt2_tokenizer_json(metadata)? else {
        return Ok(false);
    };
    let Some(GgufMetaValue::ArrayString(tokens)) = metadata.get("tokenizer.ggml.tokens") else {
        return Ok(false);
    };
    let bytes = serde_json::to_vec(&tokenizer).map_err(|error| {
        Error::from_reason(format!("Failed to serialize GGUF tokenizer: {error}"))
    })?;
    fs::write(output_dir.join("tokenizer.json"), bytes)
        .map_err(|error| Error::from_reason(format!("Failed to write tokenizer.json: {error}")))?;

    // A standalone GGUF has no Hugging Face sidecars. Preserve the embedded
    // template and special-token spellings so the regular chat-session loader
    // behaves exactly as it does for a downloaded tokenizer snapshot.
    let mut tokenizer_config = serde_json::Map::new();
    if let Some(GgufMetaValue::String(template)) = metadata.get("tokenizer.chat_template") {
        tokenizer_config.insert("chat_template".into(), serde_json::json!(template));
        fs::write(output_dir.join("chat_template.jinja"), template).map_err(|error| {
            Error::from_reason(format!("Failed to write chat_template.jinja: {error}"))
        })?;
    }
    for (metadata_key, config_key) in [
        ("tokenizer.ggml.bos_token_id", "bos_token"),
        ("tokenizer.ggml.eos_token_id", "eos_token"),
        ("tokenizer.ggml.padding_token_id", "pad_token"),
    ] {
        if let Some(token) = metadata
            .get(metadata_key)
            .and_then(GgufMetaValue::as_u32)
            .and_then(|id| tokens.get(id as usize))
        {
            tokenizer_config.insert(config_key.into(), serde_json::json!(token));
        }
    }
    let config_bytes = serde_json::to_vec(&tokenizer_config).map_err(|error| {
        Error::from_reason(format!(
            "Failed to serialize GGUF tokenizer config: {error}"
        ))
    })?;
    fs::write(output_dir.join("tokenizer_config.json"), config_bytes).map_err(|error| {
        Error::from_reason(format!("Failed to write tokenizer_config.json: {error}"))
    })?;
    Ok(true)
}

fn apply_gguf_awq_prescaling(
    weights: &mut HashMap<String, MxArray>,
    imatrix: &crate::utils::imatrix::ImatrixData,
) -> Result<()> {
    crate::convert::reject_awq_for_prequantized_body(weights)?;
    let num_layers = crate::convert::infer_num_layers_from_weights(weights);
    // The class map is resolved further down, after this pass; the FP4/MX
    // combinations it would have vetoed are refused at the call site by
    // `reject_awq_for_float_quantization`.
    crate::convert::apply_awq_prescaling(weights, imatrix, 0.5, num_layers, None)?;
    Ok(())
}

#[napi]
pub async fn convert_gguf_to_safetensors(
    options: GgufConversionOptions,
) -> Result<GgufConversionResult> {
    let input_path = PathBuf::from(&options.input_path);
    let output_dir = PathBuf::from(&options.output_dir);
    let config_source_dir = options.config_source_dir.as_deref().map(PathBuf::from);
    let verbose = options.verbose.unwrap_or(false);

    if !input_path.exists() {
        return Err(Error::from_reason(format!(
            "GGUF file not found: {}",
            input_path.display()
        )));
    }
    if let Some(ref dir) = config_source_dir
        && !dir.is_dir()
    {
        return Err(Error::from_reason(format!(
            "Config source directory not found or not a directory: {}",
            dir.display()
        )));
    }

    // Match the SafeTensors entry point's early policy gate. Plain affine
    // Unsloth cannot run without AWQ calibration; fixed-map selectors defer
    // the decision until GGUF architecture + remapped hybrid shape are known.
    if let Some(ref recipe) = options.quant_recipe {
        crate::convert::validate_unsloth_imatrix_selector(
            recipe,
            options.imatrix_path.as_deref(),
            options.quant_mxfp.unwrap_or(false),
            options.quant_mode.as_deref().unwrap_or("affine"),
        )
        .map_err(Error::from_reason)?;
    }

    // The nvidia recipe is documented + validated only for qwen3_5 /
    // qwen3_5_moe and is a data-free port with a fixed format map. Reject an
    // unsupported model type + the flags that would silently alter or
    // contradict the map BEFORE the imatrix AWQ pre-scaling (below) can rewrite
    // weights and BEFORE the recipe predicate is built/wrapped with
    // `apply_mxfp_upgrade`. Shares one validator with the safetensors entry
    // point (`convert_model_inner`) so both paths reject the same combinations
    // with identical messages.
    //
    // The GGUF path has no HF `model_type` in scope here: `GgufConversionOptions`
    // carries none, the CLI never forwards `--model-type` to it, and the arch is
    // only inferred from GGUF metadata later (as e.g. `qwen3`, never the exact
    // `qwen3_5`/`qwen3_5_moe`). Passing `None` therefore rejects nvidia-on-GGUF
    // via the model-type gate — the correct outcome, since the recipe is a
    // faithful full-precision→mxfp port and re-quantizing an already-lossy GGUF
    // was never a supported path.
    if options.quant_recipe.as_deref() == Some("nvidia") {
        crate::convert::validate_nvidia_recipe_options(
            None,  // config_family: no HF model_type in GGUF scope → rejected
            None,  // requested_model_type: CLI never forwards --model-type here
            false, // is_moe: unused once config_family None rejects upfront
            options.imatrix_path.as_deref(),
            options.quant_mxfp.unwrap_or(false),
            options.quant_bits,
            options.quant_group_size,
        )
        .map_err(Error::from_reason)?;
    }

    // Serialize all conversions process-wide before touching MLX's default
    // device + stream. Then route every MLX op through CPU for the duration
    // of this call. See `crate::convert::convert_mutex` and
    // `crate::convert::CpuConvertGuard` for the full rationale — same
    // reasoning applies here for GGUF→SafeTensors conversion of huge MoE
    // checkpoints.
    let _convert_lock = crate::convert::convert_mutex().lock().await;
    let _stream_guard = crate::convert::CpuConvertGuard::enter_cpu();

    // Parse GGUF header and metadata
    info!("Parsing GGUF file: {}", input_path.display());
    let mut gguf = parse_gguf(&input_path)?;

    info!(
        "GGUF v{}: {} tensors, {} metadata keys",
        gguf.version,
        gguf.tensor_count,
        gguf.metadata.len()
    );

    if verbose {
        if let Some(arch) = gguf.metadata.get("general.architecture") {
            info!("Architecture: {:?}", arch);
        }
        if let Some(name) = gguf.metadata.get("general.name") {
            info!("Model name: {:?}", name);
        }
    }

    // Log tensor type distribution
    let mut type_counts: HashMap<&str, usize> = HashMap::new();
    for t in &gguf.tensors {
        *type_counts.entry(t.tensor_type.name()).or_insert(0) += 1;
    }
    for (ttype, count) in &type_counts {
        info!("  {ttype}: {count} tensors");
    }

    let dtype = options
        .dtype
        .as_deref()
        .map(super::gguf_plan::parse_import_dtype)
        .transpose()?;
    let do_quantize = options.quantize.unwrap_or(false);
    let import_opts = super::gguf_plan::ImportOptions {
        dtype,
        import_k_quants: options.import_k_quants.unwrap_or(false),
        native_qwen35_layout: options.native_qwen35_layout.unwrap_or(false),
        config_source_dir,
        quantize: do_quantize,
        requantize: do_quantize
            || options.quant_recipe.is_some()
            || options.quant_mxfp.unwrap_or(false)
            || options.imatrix_path.is_some(),
        vlm_key_prefix: options.vlm_key_prefix.unwrap_or(false),
    };

    // The output file name decides whether this conversion owns config.json.
    // Every header-only reject runs in the plan, ahead of the save:
    // `save_safetensors` opens the destination with `File::create`, which
    // truncates any existing file the instant it runs.
    let safetensors_filename = options
        .output_filename
        .as_deref()
        .unwrap_or("model.safetensors");
    let is_primary_model = safetensors_filename == "model.safetensors";
    super::gguf_plan::annotate_gguf_header(&mut gguf);
    let mut plan = super::gguf_plan::plan_gguf_import(
        &gguf,
        &input_path,
        &import_opts,
        super::gguf_plan::OutputRole::from_output_filename(safetensors_filename),
    )?;
    let import_k_quants = plan.import_k_quants;

    // A Muse companion merges into the primary config.json already in
    // `output_dir`; validate and serialize that merge before the save
    // truncates the previous `vision.safetensors` / `draft.safetensors`.
    let muse_secondary_config_path = output_dir.join("config.json");
    let prepared_muse_secondary_config = if plan.muse_secondary {
        prepare_muse_secondary_config(&muse_secondary_config_path, &gguf, import_k_quants)?
    } else {
        None
    };

    info!("Loading tensors...");
    let weights = load_gguf_tensors(
        &input_path,
        &gguf,
        GgufLoadOptions {
            verbose,
            import_k_quants,
        },
    )?;
    info!("Loaded {} tensors", weights.len());

    let super::gguf_import::ImportedWeights {
        mut weights,
        clef_head,
        ..
    } = super::gguf_import::transform_imported(weights, &gguf, &plan, &import_opts)?;

    // Apply AWQ pre-scaling if imatrix provided. GGUF Q4/Q8 tensors have
    // already been repacked to Uint32 + sidecars above, so the shared guard
    // must run before AWQ can multiply packed integers or fold norms twice.
    if let Some(ref imatrix_path) = options.imatrix_path {
        crate::convert::reject_awq_for_float_quantization(
            options.quantize.unwrap_or(false),
            options.quant_mode.as_deref().unwrap_or("affine"),
            options.quant_mxfp.unwrap_or(false),
        )?;
        let imatrix = crate::utils::imatrix::parse_imatrix(imatrix_path)?;
        apply_gguf_awq_prescaling(&mut weights, &imatrix)?;
    }

    // Optional quantization
    let mut per_layer_overrides: HashMap<String, serde_json::Value> = HashMap::new();
    let quant_mode_str = options
        .quant_mode
        .as_deref()
        .unwrap_or("affine")
        .to_string();
    let quant_mxfp = options.quant_mxfp.unwrap_or(false);

    // Validate quant_mode before it reaches FFI
    if do_quantize
        && quant_mode_str != "affine"
        && quant_mode_str != "mxfp8"
        && quant_mode_str != "mxfp4"
        && quant_mode_str != "nvfp4"
    {
        return Err(Error::from_reason(format!(
            "Invalid quant_mode '{}': must be 'affine', 'mxfp8', 'mxfp4', or 'nvfp4'",
            quant_mode_str
        )));
    }

    // --q-mxfp orthogonality: requires affine baseline.
    if quant_mxfp && !do_quantize {
        return Err(Error::from_reason(
            "--q-mxfp requires --quantize to be enabled".to_string(),
        ));
    }
    if quant_mxfp && quant_mode_str != "affine" {
        return Err(Error::from_reason(format!(
            "--q-mxfp requires --q-mode affine (default), got '{}'. \
             --q-mxfp orthogonally upgrades affine decisions to mxfp4/mxfp8.",
            quant_mode_str
        )));
    }

    let quant_bits = options.quant_bits.unwrap_or(match quant_mode_str.as_str() {
        "mxfp4" => 4,
        "mxfp8" => 8,
        "nvfp4" => 4,
        _ => 4,
    });
    let quant_group_size = options
        .quant_group_size
        .unwrap_or(match quant_mode_str.as_str() {
            "mxfp4" | "mxfp8" => 32,
            "nvfp4" => 16,
            _ => 64,
        });

    // MXFP modes have strict bits/group_size invariants enforced by the MLX
    // backend. Surface the failure here (with a clear message) rather than
    // letting it bubble up as a confusing FFI error mid-conversion.
    if do_quantize && quant_mode_str == "mxfp4" && (quant_bits != 4 || quant_group_size != 32) {
        return Err(Error::from_reason(format!(
            "mxfp4 requires bits=4 and group_size=32 (got bits={quant_bits}, group_size={quant_group_size})"
        )));
    }
    if do_quantize && quant_mode_str == "mxfp8" && (quant_bits != 8 || quant_group_size != 32) {
        return Err(Error::from_reason(format!(
            "mxfp8 requires bits=8 and group_size=32 (got bits={quant_bits}, group_size={quant_group_size})"
        )));
    }
    if do_quantize && quant_mode_str == "nvfp4" {
        crate::convert::validate_nvfp4_invariants(quant_bits, quant_group_size)
            .map_err(Error::from_reason)?;
    }

    if do_quantize
        && options.quant_recipe.is_some()
        && quant_mode_str != "affine"
        && quant_mode_str != "nvfp4"
    {
        return Err(Error::from_reason(format!(
            "--q-recipe is compatible with --q-mode affine or nvfp4 only; for mxfp4/mxfp8 use --q-mxfp instead. Got '{}'.",
            quant_mode_str
        )));
    }
    // Restrict --q-mode nvfp4 + --q-recipe to recipes that have model-aware
    // tensor-class exclusions for NVFP4-sensitive layers. See
    // [`crate::convert::validate_nvfp4_recipe`] for the full rationale.
    if do_quantize
        && quant_mode_str == "nvfp4"
        && let Some(ref recipe) = options.quant_recipe
    {
        crate::convert::validate_nvfp4_recipe(recipe).map_err(Error::from_reason)?;
    }

    // Effective mode/group_size recorded in config.json. The no-recipe path
    // updates these when --q-mxfp upgrades the global mode to mxfp4/mxfp8.
    let mut quant_mode_effective = quant_mode_str.clone();
    let mut quant_group_size_effective = quant_group_size;

    if do_quantize {
        if let Some(ref recipe) = options.quant_recipe {
            info!(
                "Quantizing weights: {quant_bits}-bit {quant_mode_str} (group_size={quant_group_size}, recipe={recipe})..."
            );
            let weight_keys: Vec<String> = weights.keys().cloned().collect();
            // See convert.rs: under --q-mode nvfp4 the global gs=16 is illegal
            // for the affine decisions recipes emit (lm_head, AWQ-corrected
            // attn/SSM projections). Pass a recipe-affine-appropriate gs.
            let recipe_gs = if quant_mode_str == "nvfp4" {
                64
            } else {
                quant_group_size
            };
            // Mirror the SafeTensors selector: verified Qwen hybrids use the
            // official class map for both translated MXFP and DGX NVFP4;
            // plain affine and ambiguous/non-Qwen inputs retain Dynamic 2.0.
            let is_qwen35_hybrid = is_qwen35_hybrid_gguf(&gguf.metadata, &weight_keys);
            let official_unsloth_kind = crate::convert::select_official_unsloth_recipe(
                recipe,
                quant_mxfp,
                &quant_mode_str,
                is_qwen35_hybrid,
            );
            crate::convert::validate_unsloth_imatrix_after_selection(
                recipe,
                options.imatrix_path.as_deref(),
                official_unsloth_kind,
            )
            .map_err(Error::from_reason)?;
            if recipe == "unsloth" && options.imatrix_path.is_none() {
                warn!("{}", crate::convert::UNSLOTH_NO_IMATRIX_WARNING);
            }
            let predicate = match official_unsloth_kind {
                Some(kind) => crate::convert::build_official_unsloth_recipe(&weight_keys, kind),
                None => crate::convert::build_predicate_for_recipe(
                    recipe,
                    &weight_keys,
                    quant_bits,
                    recipe_gs,
                )
                .map_err(Error::from_reason)?,
            };
            let predicate: Box<dyn Fn(&str) -> crate::convert::QuantDecision + Send + Sync> =
                if quant_mxfp && official_unsloth_kind.is_none() {
                    crate::convert::apply_mxfp_upgrade(predicate, quant_bits)
                } else if quant_mode_str == "nvfp4" && official_unsloth_kind.is_none() {
                    // Recipe + --q-mode nvfp4: promote 4-bit recipe decisions
                    // to NVFP4 (group_size=16). Mutually exclusive with
                    // quant_mxfp, since --q-mxfp requires --q-mode affine.
                    crate::convert::apply_nvfp4_upgrade(predicate)
                } else {
                    predicate
                };
            per_layer_overrides = crate::convert::quantize_weights_with_recipe_pub(
                &mut weights,
                quant_bits,
                quant_group_size,
                &quant_mode_str,
                &*predicate,
                // GGUF conversion never targets lfm2 here; keep the embedding
                // bf16 (the legacy embedding-skip behavior).
                false,
            )?;
        } else {
            // No recipe. NVFP4 cannot land here — the legacy `quantize_weights`
            // path uniformly applies the global mode/bits/group_size to every
            // quantizable tensor, which for NVFP4 silently corrupts the
            // sensitivity-critical tensors (linear_attn.out_proj, down_proj,
            // etc.). See `convert::NVFP4_NO_RECIPE_ERROR` for the full
            // rationale.
            if quant_mode_str == "nvfp4" {
                return Err(Error::from_reason(
                    crate::convert::NVFP4_NO_RECIPE_ERROR.to_string(),
                ));
            }
            // --q-mxfp overrides the global mode + group_size so the
            // legacy quantize path emits mxfp4/mxfp8 weights.
            let (effective_mode, effective_gs) = if quant_mxfp {
                match quant_bits {
                    8 => ("mxfp8".to_string(), 32),
                    4 => ("mxfp4".to_string(), 32),
                    _ => {
                        return Err(Error::from_reason(format!(
                            "--q-mxfp without a recipe requires --q-bits 4 or 8 (got {})",
                            quant_bits
                        )));
                    }
                }
            } else {
                (quant_mode_str.clone(), quant_group_size)
            };
            info!(
                "Quantizing weights: {quant_bits}-bit {effective_mode} (group_size={effective_gs})..."
            );
            // Capture per-layer overrides emitted by the legacy path (router-gate
            // upgrades, lm_head / router.proj / embed_tokens affine downgrades).
            // These must round-trip into config.json so the loader dispatches
            // each layer to the correct builder.
            per_layer_overrides = crate::convert::quantize_weights_pub(
                &mut weights,
                quant_bits,
                effective_gs,
                &effective_mode,
                // GGUF conversion never targets lfm2 here; keep the embedding bf16.
                false,
            )?;
            if !per_layer_overrides.is_empty() {
                info!(
                    "No-recipe quantization emitted {} per-layer overrides (router-gate / affine-only keys): {:?}",
                    per_layer_overrides.len(),
                    per_layer_overrides.keys().collect::<Vec<_>>()
                );
            }
            quant_mode_effective = effective_mode;
            quant_group_size_effective = effective_gs;
        }
    }

    // Remap LLM keys for VLM compatibility when requested
    if options.vlm_key_prefix.unwrap_or(false) && !is_muse_glimmer_main_gguf(&gguf.metadata) {
        let keys: Vec<String> = weights.keys().cloned().collect();
        for key in keys {
            if key.starts_with("model.") || key.starts_with("lm_head.") {
                let new_key = format!("language_model.{}", key);
                if let Some(val) = weights.remove(&key) {
                    weights.insert(new_key, val);
                }
            }
        }
        info!("Remapped LLM keys with language_model prefix for VLM compatibility");
    }

    // Create output directory
    fs::create_dir_all(&output_dir)
        .map_err(|e| Error::from_reason(format!("Failed to create output directory: {e}")))?;

    // Count parameters
    let num_parameters: i64 = weights
        .values()
        .map(|arr| arr.size().unwrap_or(0) as i64)
        .sum();

    // Store the eligible 2-D K-quant linears in the 64-row tiled layout the
    // `_t64` Metal kernels read. Only the primary output: the marker lives in
    // config.json. Never under `--quantize`: that branch writes a
    // `build_quantization_object` block that knows nothing about the marker.
    // The prism PQ2_0 path carries no K-quant tensors.
    let tiling = is_primary_model && import_k_quants && !do_quantize && !plan.prism;
    let tiled_kquant_prefixes = if tiling {
        let profiles = source_quantization_profiles(&gguf, import_k_quants)?;
        tile_kquant_weights_for_disk(&mut weights, &profiles, plan.tie_word_embeddings)?
    } else {
        std::collections::BTreeSet::new()
    };
    // `--vlm-key-prefix` renames the keys the tiler looks up, so the header
    // plan only describes conversions without it.
    super::gguf_plan::debug_assert_tiled_plan_matches(
        tiling && !import_opts.vlm_key_prefix,
        &plan,
        &tiled_kquant_prefixes,
    );

    // Save SafeTensors
    let safetensors_path = output_dir.join(safetensors_filename);
    info!("Saving to {}", safetensors_path.display());
    // Capture tensor names BEFORE `save_safetensors` — it drains `weights`
    // as it streams each tensor to disk so MLX-allocated backing buffers
    // can be released immediately on large MoE checkpoints. Reading
    // `weights.keys()` after the save would return an empty list and the
    // GgufConversionResult would report num_tensors = 0 to JS callers.
    let tensor_names: Vec<String> = weights.keys().cloned().collect();
    // Add "format: mlx" metadata so loaders (e.g., mlx-vlm) know weights are
    // already in MLX layout and skip sanitize (which would double-apply +1.0 to norms).
    let st_metadata = serde_json::json!({ "format": "mlx" });
    save_safetensors(&safetensors_path, &mut weights, Some(st_metadata.clone()))?;

    // The CLEF joint head travels as its own safetensors + config pair: the
    // backbone load (`model.safetensors` + config.json) is deliberately
    // unaware of it, and `JointHead::load` reads these two files by name.
    if let Some((mut head_weights, head_config)) = clef_head {
        save_safetensors(
            output_dir.join("joint_head.safetensors"),
            &mut head_weights,
            Some(st_metadata.clone()),
        )?;
        debug_assert_eq!(
            plan.clef_head_config.as_ref(),
            Some(&head_config),
            "header CLEF head config (left) differs from the tensor transform (right)"
        );
        if !is_primary_model {
            super::gguf_plan::write_clef_head_config(&output_dir, &head_config)?;
            info!("Wrote CLEF joint_head.safetensors + joint_head_config.json");
        }
        plan.clef_head_config = Some(head_config);
    }

    // Only the primary model file writes config.json and the runtime assets.
    // Secondary files (e.g. vision.safetensors for mmproj) must not overwrite
    // the config written by the primary LLM conversion.
    if is_primary_model {
        if let Some(config_json) = plan.config.as_mut() {
            if do_quantize {
                let quant_obj = crate::convert::build_quantization_object(
                    quant_bits,
                    Some(quant_group_size_effective),
                    &quant_mode_effective,
                    &per_layer_overrides,
                    /* is_privacy_filter */ false,
                    /* skip_mtp */ false,
                );
                config_json["quantization"] = quant_obj.clone();
                config_json["quantization_config"] = quant_obj;
            } else if let Some(quant_obj) =
                preserved_source_quantization(&gguf, import_k_quants, &tiled_kquant_prefixes)?
            {
                // The converter's marks follow what it actually tiled.
                config_json["quantization"] = quant_obj.clone();
                config_json["quantization_config"] = quant_obj;
            }
        }
        super::gguf_plan::write_gguf_assets(&plan, None, &gguf, &output_dir)?;
    } else {
        if let Some(config) = prepared_muse_secondary_config {
            fs::write(&muse_secondary_config_path, config).map_err(|error| {
                Error::from_reason(format!(
                    "Failed to update {}: {error}",
                    muse_secondary_config_path.display()
                ))
            })?;
            info!("Merged Muse-Glimmer companion GGUF metadata into config.json");
        }
        info!(
            "Skipping config.json and tokenizer writes for secondary output file: {safetensors_filename}"
        );
    }

    // Build source format description
    let source_format = type_counts
        .iter()
        .map(|(t, c)| format!("{t}({c})"))
        .collect::<Vec<_>>()
        .join(", ");

    Ok(GgufConversionResult {
        num_tensors: tensor_names.len() as i32,
        num_parameters,
        output_path: output_dir.to_string_lossy().to_string(),
        tensor_names,
        source_format,
    })
}

/// Native GGUF entries contain only runtime assets and source records (every
/// part of a split main GGUF); weights are read from the GGUF at every load.
/// Older entries are stale and age out through the normal sweep grace and
/// lease rules.
pub(crate) const NATIVE_GGUF_ASSETS_FORMAT: u32 = 10;

fn native_gguf_format_is_current(format: u32) -> bool {
    format == NATIVE_GGUF_ASSETS_FORMAT
}
const NATIVE_GGUF_CACHE_DIR_ENV: &str = "MLX_NATIVE_GGUF_CACHE_DIR";

fn native_gguf_cache_candidates_from(
    override_root: Option<PathBuf>,
    xdg_cache_home: Option<PathBuf>,
    home: Option<PathBuf>,
    temp: PathBuf,
) -> Vec<PathBuf> {
    if let Some(root) = override_root.filter(|path| !path.as_os_str().is_empty()) {
        return vec![root];
    }
    let mut candidates = Vec::new();
    if let Some(root) = xdg_cache_home.filter(|path| !path.as_os_str().is_empty()) {
        candidates.push(root.join("mlx-node/native-gguf"));
    }
    if let Some(home) = home.filter(|path| !path.as_os_str().is_empty()) {
        #[cfg(target_os = "macos")]
        candidates.push(home.join("Library/Caches/mlx-node/native-gguf"));
        #[cfg(not(target_os = "macos"))]
        candidates.push(home.join(".cache/mlx-node/native-gguf"));
    }
    candidates.push(temp.join("mlx-node/native-gguf"));
    candidates.dedup();
    candidates
}

fn initialize_native_gguf_cache_root(root: &Path) -> std::io::Result<PathBuf> {
    fs::create_dir_all(root)?;
    let probe = root.join(format!(
        ".write-probe-{}-{}",
        std::process::id(),
        uuid::Uuid::new_v4().simple()
    ));
    OpenOptions::new()
        .create_new(true)
        .write(true)
        .open(&probe)?;
    fs::remove_file(&probe)?;
    root.canonicalize()
}

/// Writable application cache for native GGUF runtime assets.
pub(crate) fn native_gguf_cache_root() -> Result<PathBuf> {
    let override_root = std::env::var_os(NATIVE_GGUF_CACHE_DIR_ENV).map(PathBuf::from);
    let candidates = native_gguf_cache_candidates_from(
        override_root.clone(),
        std::env::var_os("XDG_CACHE_HOME").map(PathBuf::from),
        std::env::var_os("HOME").map(PathBuf::from),
        std::env::temp_dir(),
    );
    let mut failures = Vec::new();
    for candidate in candidates {
        match initialize_native_gguf_cache_root(&candidate) {
            Ok(root) => return Ok(root),
            Err(error) => failures.push(format!("{}: {error}", candidate.display())),
        }
    }
    let authority = if override_root.is_some() {
        format!(" from {NATIVE_GGUF_CACHE_DIR_ENV}")
    } else {
        String::new()
    };
    Err(Error::from_reason(format!(
        "No writable native GGUF cache directory{authority}: {}",
        failures.join("; ")
    )))
}

fn qwen35_native_asset_digest(parent: &Path) -> Result<String> {
    let mut hasher = Sha256::new();
    for filename in std::iter::once("config.json").chain(GGUF_RUNTIME_ASSET_FILES.iter().copied()) {
        hasher.update((filename.len() as u64).to_le_bytes());
        hasher.update(filename.as_bytes());
        let path = parent.join(filename);
        match fs::File::open(&path) {
            Ok(mut file) => {
                hasher.update([1]);
                let mut buffer = [0_u8; 64 * 1024];
                loop {
                    let read = file.read(&mut buffer).map_err(|error| {
                        Error::from_reason(format!(
                            "Failed to hash native GGUF source asset '{}': {error}",
                            path.display()
                        ))
                    })?;
                    if read == 0 {
                        break;
                    }
                    hasher.update(&buffer[..read]);
                }
            }
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => hasher.update([0]),
            Err(error) => {
                return Err(Error::from_reason(format!(
                    "Failed to open native GGUF source asset '{}': {error}",
                    path.display()
                )));
            }
        }
    }
    Ok(hasher
        .finalize()
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect())
}

/// Fingerprint a canonical source path and its metadata without reading weight payloads.
pub fn source_file_identity_digest(input_path: &Path, metadata: &fs::Metadata) -> String {
    let mut hasher = Sha256::new();
    let path = input_path.as_os_str().as_encoded_bytes();
    hasher.update((path.len() as u64).to_le_bytes());
    hasher.update(path);
    hasher.update(metadata.len().to_le_bytes());

    // Hashing a multi-gigabyte GGUF on every cached load would dominate load
    // time. Unix ctime cannot be restored by cp -p or ordinary users, while a
    // replacement-by-rename changes the inode, so these fields detect both
    // in-place rewrites and same-size/same-mtime artifact replacements.
    #[cfg(unix)]
    {
        hasher.update(metadata.dev().to_le_bytes());
        hasher.update(metadata.ino().to_le_bytes());
        hasher.update(metadata.ctime().to_le_bytes());
        hasher.update(metadata.ctime_nsec().to_le_bytes());
    }
    #[cfg(not(unix))]
    {
        for timestamp in [metadata.created().ok(), metadata.modified().ok()] {
            let nanos = timestamp
                .and_then(|value| value.duration_since(std::time::UNIX_EPOCH).ok())
                .map(|value| value.as_nanos())
                .unwrap_or(0);
            hasher.update(nanos.to_le_bytes());
        }
    }

    hasher
        .finalize()
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect()
}

fn qwen35_native_prepare_mutex() -> &'static tokio::sync::Mutex<()> {
    static MUTEX: std::sync::OnceLock<tokio::sync::Mutex<()>> = std::sync::OnceLock::new();
    MUTEX.get_or_init(|| tokio::sync::Mutex::new(()))
}

struct Qwen35NativeCacheLock {
    _file: fs::File,
}

impl Qwen35NativeCacheLock {
    fn acquire(path: &Path) -> std::io::Result<Self> {
        let file = OpenOptions::new()
            .create(true)
            .truncate(false)
            .read(true)
            .write(true)
            .open(path)?;
        file.lock()?;
        Ok(Self { _file: file })
    }
}

fn native_gguf_entry_is_current(
    output_dir: &Path,
    format: u32,
    source_identity_digest: &str,
    asset_digest: &str,
    expected_dtype: &str,
    required_files: &[&str],
) -> bool {
    let marker = output_dir.join(".complete");
    fs::read_to_string(marker).is_ok_and(|contents| {
        contents.contains(&format!("format={format}\n"))
            && contents.contains(&format!(
                "source_identity_sha256={source_identity_digest}\n"
            ))
            && contents.contains(&format!("assets_sha256={asset_digest}\n"))
            && contents.contains(&format!("dtype={expected_dtype}\n"))
            && required_files
                .iter()
                .all(|name| output_dir.join(name).is_file())
    })
}

// ── Native GGUF cache sweep (issue 173) ─────────────────────────────────────

/// Minimum age before any sweep decision can delete a cache object. Anything
/// fresher than this may belong to a concurrent load on another machine's
/// clock or a writer that has not published its marker yet.
const NATIVE_GGUF_SWEEP_MIN_AGE: std::time::Duration = std::time::Duration::from_secs(24 * 60 * 60);
pub const NATIVE_GGUF_ASSETS_PREFIX: &str = ".mlx-qwen4-assets-v4-";

/// `.mlx-qwen4-assets-v4-{identity}`: the identity hashes the prefix with the
/// source identity, so a `-live-` dir an older sidecar version left under a
/// reused pid never matches this version's name.
pub fn native_gguf_assets_dir_name(source_identity: &str) -> String {
    let identity: String = Sha256::digest(format!("{NATIVE_GGUF_ASSETS_PREFIX}{source_identity}"))
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect();
    format!("{NATIVE_GGUF_ASSETS_PREFIX}{identity}")
}
const NATIVE_GGUF_ASSETS_TMP_PREFIX: &str = ".mlx-qwen4-assets-tmp-";
/// `.mlx-qwen4-assets-live-{identity}-{pid}`: a tokenizer sidecar that
/// could not replace a leased output, promoted to a deterministic same-pid
/// name so later loads in this process reuse it. It is a load output, so the
/// sweep keeps it while the pid lives and its lease registry holds a
/// reference. Releasing the last reference makes it reclaimable; dead-pid
/// dirs are debris either way.
const NATIVE_GGUF_ASSETS_LIVE_PREFIX: &str = ".mlx-qwen4-assets-live-";
const NATIVE_GGUF_STAGING_INFIX: &str = ".staging-";
const NATIVE_GGUF_WRITE_PROBE_PREFIX: &str = ".write-probe-";
const NATIVE_GGUF_LOCK_SUFFIX: &str = ".lock";
/// Conservative age check: only a readable timestamp strictly older than the
/// grace window counts. Unreadable or future mtimes are NOT old.
fn native_gguf_mtime_older(
    mtime: Option<std::time::SystemTime>,
    now: std::time::SystemTime,
) -> bool {
    mtime
        .and_then(|modified| now.duration_since(modified).ok())
        .is_some_and(|age| age > NATIVE_GGUF_SWEEP_MIN_AGE)
}

/// A pid field in the producer grammar: the canonical decimal rendering of
/// `std::process::id()` — nonzero, no leading zeros — and bounded by
/// `pid_t`, since the value is fed to `kill(pid_t)` later. Anything above
/// `pid_t::MAX` is a value no `kill` can address as a process pid (it would
/// probe a process group or hit ESRCH unconditionally), so it is foreign —
/// not a writer pid — regardless of how it parses.
fn native_gguf_valid_pid(pid_text: &str) -> Option<u32> {
    let pid = pid_text.parse::<u32>().ok()?;
    #[cfg(unix)]
    if pid > libc::pid_t::MAX as u32 {
        return None;
    }
    if pid == 0 || pid.to_string() != pid_text {
        return None;
    }
    Some(pid)
}

/// True when `pid` no longer exists (or cannot be signaled by us). A live pid
/// always reports false so leftovers from a running writer are never touched.
#[cfg(unix)]
fn native_gguf_pid_dead(pid: u32) -> bool {
    if pid == 0 {
        return true;
    }
    // SAFETY: `kill(pid, 0)` sends no signal; it only probes liveness.
    let result = unsafe { libc::kill(pid as libc::pid_t, 0) };
    result != 0 && std::io::Error::last_os_error().raw_os_error() == Some(libc::ESRCH)
}

#[cfg(not(unix))]
fn native_gguf_pid_dead(_pid: u32) -> bool {
    false
}

/// Lock file for a cache object keyed by `key`. Plain entry keys live beside
/// their `.{key}.lock`; keys that already carry a leading dot (asset
/// sidecars) append the suffix directly so readers and the sweep agree on one
/// name — `.mlx-qwen4-assets-v4-{identity}.lock`, never a double dot.
fn native_gguf_lock_name(key: &str) -> String {
    if key.starts_with('.') {
        format!("{key}{NATIVE_GGUF_LOCK_SUFFIX}")
    } else {
        format!(".{key}{NATIVE_GGUF_LOCK_SUFFIX}")
    }
}

/// Exactly 64 lowercase-hex chars — the sha256 digest shape used for cache
/// fingerprints (source identity, preparation, assets identity).
fn native_gguf_is_hex64(field: &str) -> bool {
    field.len() == 64
        && field
            .bytes()
            .all(|byte| matches!(byte, b'0'..=b'9' | b'a'..=b'f'))
}

/// Canonical v4 uuid text `8-4-4-4-12` — the shape `Uuid::new_v4()` renders
/// for `.mlx-qwen4-assets-tmp-{uuid}` publish temps. The version nibble
/// (index 14) is fixed to `4` and the variant nibble (index 19) to `89ab`;
/// layout-only shapes that `new_v4` cannot emit are foreign.
fn native_gguf_is_uuid_text(field: &str) -> bool {
    let is_hex = |byte: u8| matches!(byte, b'0'..=b'9' | b'a'..=b'f');
    field.len() == 36
        && field.bytes().enumerate().all(|(i, byte)| {
            if matches!(i, 8 | 13 | 18 | 23) {
                byte == b'-'
            } else if i == 14 {
                byte == b'4'
            } else if i == 19 {
                matches!(byte, b'8' | b'9' | b'a' | b'b')
            } else {
                is_hex(byte)
            }
        })
}

/// The `{pid}-{simple-uuid}` suffix producers append after
/// `.{key}.staging-` and `.write-probe-`: the canonical decimal
/// `std::process::id()` rendering (nonzero, no leading zeros, within
/// `pid_t` range — `native_gguf_valid_pid`), one hyphen,
/// then `Uuid::new_v4().simple()` — 32 lowercase hex with the version
/// nibble (index 12) fixed to `4` and the variant nibble (index 16) in
/// `89ab`. Anything else is foreign, even under a valid key: `0` parses
/// dead on Unix and would bypass the age gate for immediate deletion.
/// Returns the pid for the liveness probe.
fn native_gguf_writer_pid_suffix(suffix: &str) -> Option<u32> {
    let (pid_text, uuid_text) = suffix.split_once('-')?;
    let pid = native_gguf_valid_pid(pid_text)?;
    let is_hex = |byte: u8| matches!(byte, b'0'..=b'9' | b'a'..=b'f');
    let bytes = uuid_text.as_bytes();
    if uuid_text.len() == 32
        && uuid_text.bytes().all(is_hex)
        && bytes[12] == b'4'
        && matches!(bytes[16], b'8' | b'9' | b'a' | b'b')
    {
        Some(pid)
    } else {
        None
    }
}

/// Lowercase-hex encode raw bytes — the `.complete` marker's
/// `source_hex=`/`companion_hex=` shape. Hand-rolled so no dependency is
/// needed for two fields.
fn native_gguf_hex_encode(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        out.push(HEX[(byte >> 4) as usize] as char);
        out.push(HEX[(byte & 0x0f) as usize] as char);
    }
    out
}

/// Strict decode of `native_gguf_hex_encode` output: even length, lowercase
/// hex only. `None` means malformed — callers must not fall back to a lossy
/// field on a present-but-corrupt twin (a corrupt optional field means a
/// corrupt marker).
fn native_gguf_hex_decode(field: &str) -> Option<Vec<u8>> {
    let bytes = field.as_bytes();
    if !bytes.len().is_multiple_of(2) {
        return None;
    }
    let nibble = |byte: u8| -> Option<u8> {
        match byte {
            b'0'..=b'9' => Some(byte - b'0'),
            b'a'..=b'f' => Some(byte - b'a' + 10),
            _ => None,
        }
    };
    bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|pair| Some((nibble(pair[0])? << 4) | nibble(pair[1])?))
        .collect()
}

/// Raw OS bytes of a path for the marker's hex fields. On Unix these are the
/// exact filename bytes (`OsStrExt::as_bytes`), so non-UTF-8 and
/// newline-bearing paths round-trip losslessly. On non-Unix there is no
/// exposed raw-bytes API, so `to_string_lossy` is encoded — still
/// deterministic and no worse than the legacy text field it twins.
fn native_gguf_os_bytes(path: &Path) -> Vec<u8> {
    #[cfg(unix)]
    {
        use std::os::unix::ffi::OsStrExt;
        path.as_os_str().as_bytes().to_vec()
    }
    #[cfg(not(unix))]
    {
        path.to_string_lossy().as_bytes().to_vec()
    }
}

/// Rebuild a path from `native_gguf_os_bytes` output — the inverse of the
/// encode above. Non-Unix expects valid UTF-8 (the encode was lossy text);
/// invalid bytes mean a foreign or corrupt field, reported by the caller.
fn native_gguf_path_from_os_bytes(bytes: &[u8]) -> Option<PathBuf> {
    #[cfg(unix)]
    {
        use std::os::unix::ffi::OsStrExt;
        Some(PathBuf::from(std::ffi::OsStr::from_bytes(bytes)))
    }
    #[cfg(not(unix))]
    {
        std::str::from_utf8(bytes).ok().map(PathBuf::from)
    }
}

/// Strict cache-key contract for a plain entry directory:
/// `{stem}-{len}-{modified}-v{fmt}-{src digest}-{prep digest}` (see the
/// `cache_key` construction in `prepare_gguf_assets_in`). Parsed from the
/// right so hyphens inside the stem are safe. The format digit run is NOT
/// pinned: entries from older format versions keep `-v{old}-...` and must
/// still qualify so the sweep can remove them as "outdated cache format".
/// Anything else under the root is foreign tooling and is never touched.
fn native_gguf_is_entry_name(name: &str) -> bool {
    let is_hex_digest = native_gguf_is_hex64;
    let is_digits =
        |field: &str| !field.is_empty() && field.bytes().all(|byte| byte.is_ascii_digit());
    let mut fields = name.rsplitn(6, '-');
    let (Some(prep), Some(source), Some(format), Some(modified), Some(len), Some(stem)) = (
        fields.next(),
        fields.next(),
        fields.next(),
        fields.next(),
        fields.next(),
        fields.next(),
    ) else {
        return false;
    };
    // The producer sanitizes stems to `[A-Za-z0-9_-]` truncated at 32 chars
    // (`prepare_gguf_assets_in`): the ownership gate must match that
    // grammar exactly or an unrelated dir like `report.txt-1-1-v7-<64hex>-
    // <64hex>` would pass the strict-tail check and be deleted as ours.
    let is_producer_stem = |stem: &str| {
        !stem.is_empty()
            && stem.len() <= 32
            && stem
                .bytes()
                .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_'))
    };
    is_hex_digest(prep)
        && is_hex_digest(source)
        && format.len() > 1
        && format.starts_with('v')
        && is_digits(&format[1..])
        && is_digits(modified)
        && is_digits(len)
        && is_producer_stem(stem)
}

/// Try to win a non-blocking exclusive flock on `key`'s lock. `Some(_)`
/// returns a guard the caller must hold across any deletion; the inner None
/// means no lock file exists (nothing can be holding the lock). `None` means
/// a live writer or an open/flock failure: keep the entry. The lock file
/// itself is never deleted — unlinking it would break flock mutual exclusion
/// across processes.
fn native_gguf_try_entry_lock(cache_root: &Path, key: &str) -> Option<Option<fs::File>> {
    let file = match OpenOptions::new()
        .create(true)
        .truncate(false)
        .read(true)
        .write(true)
        .open(cache_root.join(native_gguf_lock_name(key)))
    {
        Ok(file) => file,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Some(None),
        Err(_) => return None,
    };
    file.try_lock().ok()?;
    Some(Some(file))
}

// ── In-use sidecar leases ──────────────────────────────────────────────────
// A published `.mlx-qwen4-assets-v4-*` dir handed to a loaded model stays in
// use for the process lifetime: the model opens `tokenizer.json` lazily on
// first request, possibly days after `assets_in` returned. The registry and
// shared flock below keep that live model's directory protected. The registry is the
// in-process guard (a held shared flock cannot exclude a same-process
// deleter on every platform); the `Option<fs::File>` each entry retains is
// the cross-process guard — a LOCK_SH on the sidecar's `{key}.lease`
// sentinel (SEPARATE from the writer's `.{key}.lock`, which a process-lifetime
// SH would deadlock) that defeats every foreign process's LOCK_EX try-flock
// in `native_gguf_locked_remove`. There is no model Drop hook, so the lease is
// process-lifetime bounded — the same bound the `assets-live` pid gate uses.
//
// Entries are REFCOUNTED: two racing prepares can lease the same dir and
// one's failed recheck must not drop the lease the other's already-loaded
// model holds — `unlease` releases only that caller's reference.
fn native_gguf_in_use_sidecars()
-> &'static std::sync::Mutex<HashMap<PathBuf, (u64, Option<fs::File>)>> {
    static REGISTRY: std::sync::OnceLock<
        std::sync::Mutex<HashMap<PathBuf, (u64, Option<fs::File>)>>,
    > = std::sync::OnceLock::new();
    REGISTRY.get_or_init(|| std::sync::Mutex::new(HashMap::new()))
}

/// Registry key for `dir`: canonical when the dir exists, parent-canonical
/// plus the bare name otherwise — stable across a delete so `unlease` still
/// finds the entry after the directory is gone.
fn native_gguf_in_use_key(dir: &Path) -> PathBuf {
    dir.canonicalize().unwrap_or_else(|_| {
        dir.parent()
            .and_then(|parent| parent.canonicalize().ok())
            .map(|parent| parent.join(dir.file_name().unwrap_or_else(|| std::ffi::OsStr::new(""))))
            .unwrap_or_else(|| dir.to_path_buf())
    })
}

/// Exclusive side for deletion paths: `Some(guard)` only while the registry
/// is locked AND `dir` is not leased as in-use. Hold the guard through the
/// unlink so a leaser racing in is refused registration and can only
/// observe the removal, never straddle it — mirrors `packed_deletion_guard`
/// in the packed cache.
fn native_gguf_in_use_delete_guard(
    dir: &Path,
) -> Option<std::sync::MutexGuard<'static, HashMap<PathBuf, (u64, Option<fs::File>)>>> {
    let registry = match native_gguf_in_use_sidecars().try_lock() {
        Ok(guard) => guard,
        Err(std::sync::TryLockError::Poisoned(poison)) => poison.into_inner(),
        // A lease is mid-registration or another delete is running.
        Err(std::sync::TryLockError::WouldBlock) => return None,
    };
    if registry.contains_key(&native_gguf_in_use_key(dir)) {
        return None;
    }
    Some(registry)
}

/// True when `dir` is registered as handed to a loaded model.
pub(crate) fn native_gguf_in_use_dir(dir: &Path) -> bool {
    native_gguf_in_use_sidecars()
        .lock()
        .unwrap_or_else(|poison| poison.into_inner())
        .contains_key(&native_gguf_in_use_key(dir))
}

/// True when `dir` is registered as handed to a loaded model.
#[cfg(all(test, unix))]
fn native_gguf_in_use(dir: &Path) -> bool {
    native_gguf_in_use_dir(dir)
}

/// Cache keys with an in-flight conversion: a prepare arms its key before
/// staging so a concurrent same-process sweep cannot delete a completed-
/// but-not-yet-leased staging dir or a freshly renamed output in the gap
/// before the provisional lease registers. The lease takes over once armed;
/// the guard drops on every error/abort path in between. Cross-process
/// readers are already covered: their sweeps keep foreign live-pid dirs and
/// flock is per-open-description across processes.
fn native_gguf_in_flight_keys() -> &'static std::sync::Mutex<std::collections::HashSet<String>> {
    static KEYS: std::sync::OnceLock<std::sync::Mutex<std::collections::HashSet<String>>> =
        std::sync::OnceLock::new();
    KEYS.get_or_init(|| std::sync::Mutex::new(std::collections::HashSet::new()))
}

/// `true` when `key` has an in-flight prepare; a contended registry counts
/// as in-flight — a sweep that cannot read the set keeps the dir.
fn native_gguf_key_in_flight(key: &str) -> bool {
    match native_gguf_in_flight_keys().try_lock() {
        Ok(keys) => keys.contains(key),
        Err(std::sync::TryLockError::Poisoned(poison)) => poison.into_inner().contains(key),
        Err(std::sync::TryLockError::WouldBlock) => true,
    }
}

/// RAII half: arms the key in the registry and clears it on drop.
struct InFlightPrepare {
    key: String,
    armed: bool,
}

impl InFlightPrepare {
    fn arm(key: String) -> Self {
        native_gguf_in_flight_keys()
            .lock()
            .unwrap_or_else(|poison| poison.into_inner())
            .insert(key.clone());
        Self { key, armed: true }
    }

    /// The provisional lease now protects the dir: clear the in-flight flag.
    fn disarm(mut self) {
        native_gguf_in_flight_keys()
            .lock()
            .unwrap_or_else(|poison| poison.into_inner())
            .remove(&self.key);
        self.armed = false;
    }
}

impl Drop for InFlightPrepare {
    fn drop(&mut self) {
        if self.armed {
            native_gguf_in_flight_keys()
                .lock()
                .unwrap_or_else(|poison| poison.into_inner())
                .remove(&self.key);
        }
    }
}

/// Provisional lease for the prepare-return path: registers a reference the
/// caller intends to hand to the loader, and releases it on drop unless
/// `disarm` ran. A prepare cancelled at the post-publish sweep await must
/// not leave a registered reference — the pinned dir (published or staging
/// fallback) would otherwise stay protected for the process lifetime.
struct PreparedDirLease {
    dir: PathBuf,
    armed: bool,
}

impl PreparedDirLease {
    fn armed(dir: PathBuf) -> Self {
        Self { dir, armed: true }
    }

    /// Ownership transferred to the caller: the reference stays registered.
    fn disarm(mut self) {
        self.armed = false;
    }
}

impl Drop for PreparedDirLease {
    fn drop(&mut self) {
        if self.armed {
            native_gguf_unlease_in_use(&self.dir);
        }
    }
}

/// Keyed by canonical input so parallel tests cannot consume each other's hook.
#[cfg(test)]
static NATIVE_GGUF_POST_PLAN_TEST_HOOKS: std::sync::LazyLock<
    std::sync::Mutex<HashMap<PathBuf, fn(&Path)>>,
> = std::sync::LazyLock::new(|| std::sync::Mutex::new(HashMap::new()));

#[cfg(test)]
fn run_native_gguf_post_plan_test_hook(input: &Path) {
    let hook = NATIVE_GGUF_POST_PLAN_TEST_HOOKS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .get(input)
        .copied();
    if let Some(hook) = hook {
        hook(input);
    }
}

/// Test-only pause inside `prepare_gguf_assets_in`: fires after the
/// provisional lease registers and before the post-publish sweep — and only
/// for the prepare running against the expected cache root, so a parallel
/// cargo-test prepare on a different root cannot steal the pause. The
/// prepare then sleeps long enough for the test to abort its task — an
/// async sleep, never a blocking receive, because this future may run on a
/// single-threaded runtime whose only worker a blocking wait would starve.
#[cfg(all(test, unix))]
static POST_LEASE_SWEEP_PAUSE: std::sync::Mutex<
    Option<(PathBuf, std::sync::mpsc::SyncSender<()>)>,
> = std::sync::Mutex::new(None);

/// Release ONE reference on `dir`'s lease: the entry — and its shared
/// flock — drops only when the last reference goes, so a failed recheck
/// after a racing second lease cannot unpin the dir under that model.
pub fn native_gguf_unlease_in_use(dir: &Path) {
    let mut registry = native_gguf_in_use_sidecars()
        .lock()
        .unwrap_or_else(|poison| poison.into_inner());
    match registry.get_mut(&native_gguf_in_use_key(dir)) {
        Some((count, _)) if *count > 1 => *count -= 1,
        Some(_) => {
            registry.remove(&native_gguf_in_use_key(dir));
        }
        None => {}
    }
}

/// Lease sentinel name for `key`: a SEPARATE file from `.{key}.lock`.
/// Sharing the writer sentinel would pin it with a process-lifetime SH, and
/// `Qwen35NativeCacheLock::acquire`/`assets_sidecar_lock` block (or spin) on
/// `LOCK_EX` — a stale lease would then hang every same-key republish and
/// same-process prepare, not just foreign deleters.
fn native_gguf_lease_name(key: &str) -> String {
    if key.starts_with('.') {
        format!("{key}.lease")
    } else {
        format!(".{key}.lease")
    }
}

/// Register `dir` as a load output for the process lifetime, holding a
/// shared flock on `key`'s `.lease` sentinel. Deleters try-flock that
/// sentinel EXCLUSIVELY inside `native_gguf_locked_remove`, so a held SH
/// defeats them cross-process while the registry entry defeats them
/// in-process; the writer sentinel is never touched, so leases never block
/// a same-key republish. `key: None` registers without any flock — the
/// `assets-live-{identity}-{pid}` and `staging-*` dirs own no sentinels and
/// are already kept by the pid gate. `false` means a foreign deleter holds
/// the lease sentinel exclusively: register nothing — the caller's recheck
/// decides whether the dir still exists.
pub(crate) fn native_gguf_lease_in_use(root: &Path, dir: &Path, key: Option<&str>) -> bool {
    let mut registry = native_gguf_in_use_sidecars()
        .lock()
        .unwrap_or_else(|poison| poison.into_inner());
    let registry_key = native_gguf_in_use_key(dir);
    if let Some((count, _)) = registry.get_mut(&registry_key) {
        // Another lease already pins this dir — add a reference; a later
        // unlease from this path releases only this one.
        *count += 1;
        return true;
    }
    let file = if let Some(key) = key {
        // A keyed lease requires cross-process protection. Failure routes the
        // caller to the exclusive path, which rechecks under the writer lock.
        let Ok(opened) = OpenOptions::new()
            .create(true)
            .truncate(false)
            .read(true)
            .write(true)
            .open(root.join(native_gguf_lease_name(key)))
        else {
            return false;
        };
        if opened.try_lock_shared().is_err() {
            return false;
        }
        Some(opened)
    } else {
        None
    };
    registry.insert(registry_key, (1, file));
    true
}

const ASSETS_LOCK_RETRIES: u32 = 40;
const ASSETS_LOCK_RETRY_SLEEP: std::time::Duration = std::time::Duration::from_millis(50);

#[cfg(any(test, feature = "test-hooks"))]
thread_local! {
    static TEST_SIDECAR_RETRY_BUDGET: std::cell::Cell<Option<(u32, std::time::Duration)>> =
        const { std::cell::Cell::new(None) };
}

#[cfg(any(test, feature = "test-hooks"))]
pub fn with_test_sidecar_retry_budget<T>(
    retries: u32,
    sleep: std::time::Duration,
    f: impl FnOnce() -> T,
) -> T {
    struct Guard(Option<(u32, std::time::Duration)>);
    impl Drop for Guard {
        fn drop(&mut self) {
            TEST_SIDECAR_RETRY_BUDGET.with(|slot| slot.set(self.0));
        }
    }
    let prev = TEST_SIDECAR_RETRY_BUDGET.with(|slot| slot.replace(Some((retries, sleep))));
    let _guard = Guard(prev);
    f()
}

fn sidecar_retry_budget() -> (u32, std::time::Duration) {
    #[cfg(any(test, feature = "test-hooks"))]
    if let Some(budget) = TEST_SIDECAR_RETRY_BUDGET.with(std::cell::Cell::get) {
        return budget;
    }
    (ASSETS_LOCK_RETRIES, ASSETS_LOCK_RETRY_SLEEP)
}

/// Bounded retry around a keyed lease: a transient sentinel failure — fd
/// pressure, or a deleter's brief EX try-flock between `still_deletable`
/// and the unlink — clears in milliseconds, so spin ~2s (the budget the
/// sidecar lock uses) before declaring the lease unavailable. A `false`
/// here must NEVER downgrade to an unprotected return: callers fail the
/// load instead of handing a model a directory an eviction can remove.
pub(crate) fn native_gguf_lease_in_use_retry(root: &Path, dir: &Path, key: &str) -> bool {
    let (retries, sleep) = sidecar_retry_budget();
    for _ in 0..retries {
        if native_gguf_lease_in_use(root, dir, Some(key)) {
            return true;
        }
        std::thread::sleep(sleep);
    }
    false
}

/// Republish-side companion to `native_gguf_locked_remove` for the callers
/// that already hold the writer sentinel (`.{key}.lock`) exclusively:
/// probes the two lease legs — the in-use registry and the `.{key}.lease`
/// sentinel — before an existing `output_dir` is replaced. `None` means a
/// loaded model (this or another process) still owns the directory, so the
/// publish must keep it and hand the load the staging path instead. Hold
/// the returned guard through the `remove_dir_all` + `rename` so a racing
/// leaser can only observe the replacement, never straddle it.
#[allow(clippy::type_complexity)]
pub(crate) fn native_gguf_output_delete_guard(
    cache_root: &Path,
    output_dir: &Path,
) -> Option<(
    std::sync::MutexGuard<'static, HashMap<PathBuf, (u64, Option<fs::File>)>>,
    Option<fs::File>,
)> {
    let registry = native_gguf_in_use_delete_guard(output_dir)?;
    let key = output_dir.file_name()?.to_str()?;
    let lease_file = OpenOptions::new()
        .create(true)
        .truncate(false)
        .read(true)
        .write(true)
        .open(cache_root.join(native_gguf_lease_name(key)))
        .ok()?;
    lease_file.try_lock().ok()?;
    Some((registry, Some(lease_file)))
}

/// Best-effort recursive size. `symlink_metadata` classifies each entry by
/// its own link: a symlink counts only its link bytes and is never recursed
/// or followed, so targets outside the cache root are never counted (or
/// deleted).
fn native_gguf_path_bytes(path: &Path) -> u64 {
    // A symlinked path is foreign: read_dir on it would traverse the target.
    if !fs::symlink_metadata(path).is_ok_and(|meta| meta.is_dir()) {
        return 0;
    }
    let mut total = 0_u64;
    let Ok(entries) = fs::read_dir(path) else {
        return 0;
    };
    for entry in entries.flatten() {
        let Ok(meta) = fs::symlink_metadata(entry.path()) else {
            continue;
        };
        if meta.is_dir() {
            total = total.saturating_add(native_gguf_path_bytes(&entry.path()));
        } else {
            total = total.saturating_add(meta.len());
        }
    }
    total
}

/// Delete a cache object, count its bytes only after the removal actually
/// succeeded, and log the reason at debug level. Returns reclaimed bytes.
fn native_gguf_remove_logged(path: &Path, reason: &str) -> u64 {
    let bytes = native_gguf_path_bytes(path);
    let removed = if fs::symlink_metadata(path).is_ok_and(|meta| meta.is_dir()) {
        fs::remove_dir_all(path)
    } else {
        fs::remove_file(path)
    };
    match removed {
        Ok(()) => {
            debug!(
                "native GGUF cache sweep removed '{}' ({reason})",
                path.display()
            );
            bytes
        }
        Err(error) => {
            debug!(
                "native GGUF cache sweep could not remove '{}' ({reason}): {error}",
                path.display()
            );
            0
        }
    }
}

/// Per-sweep memoization: several entries can share one source GGUF, so each
/// stat-derived identity and each sibling-asset hash is computed at most once
/// per call.
#[derive(Default)]
struct NativeGgufSweepDigests {
    identities: HashMap<PathBuf, Option<String>>,
    assets: HashMap<PathBuf, Option<String>>,
}

/// Decide whether a published entry directory is stale. Cheap checks (marker
/// presence, format tag, source existence, source identity, companion
/// fingerprint) run first; the sibling-asset hash only runs after the source
/// and its identity match, per `digests`.
fn native_gguf_entry_stale_reason(
    dir: &Path,
    digests: &mut NativeGgufSweepDigests,
) -> Option<&'static str> {
    let marker = match fs::read_to_string(dir.join(".complete")) {
        Ok(marker) => marker,
        Err(_) => return Some("missing .complete marker"),
    };
    let field = |key: &str| {
        marker
            .lines()
            .find_map(|line| line.strip_prefix(key))
            .map(str::to_string)
    };
    if !field("format=")
        .and_then(|value| value.parse::<u32>().ok())
        .is_some_and(native_gguf_format_is_current)
    {
        return Some("outdated cache format");
    }
    // `source_hex=` is the lossless twin of `source=` (raw OS bytes): a
    // `Path::display` value truncates at the first newline and lossy-mangles
    // non-UTF-8 names, so the text field alone could stat the wrong file and
    // delete a healthy entry as "source GGUF is gone". Prefer the hex field;
    // a present-but-malformed one is a corrupt marker, not license to trust
    // the lossy text — fail closed as unverifiable.
    let source = match field("source_hex=") {
        Some(hex) => match native_gguf_hex_decode(&hex)
            .and_then(|bytes| native_gguf_path_from_os_bytes(&bytes))
        {
            Some(source) => source,
            None => return Some("corrupt source_hex record"),
        },
        None => PathBuf::from(match field("source=") {
            Some(source) => source,
            None => return Some("unreadable source record"),
        }),
    };
    let mut parts = vec![source.clone()];
    for line in marker.lines() {
        if let Some(hex) = line.strip_prefix("part_hex=") {
            match native_gguf_hex_decode(hex)
                .and_then(|bytes| native_gguf_path_from_os_bytes(&bytes))
            {
                Some(part) => parts.push(part),
                None => return Some("corrupt part_hex record"),
            }
        }
    }
    let mut part_identities = Vec::with_capacity(parts.len());
    for part in &parts {
        let meta = match fs::metadata(part) {
            Ok(meta) => meta,
            Err(_) => return Some("source GGUF is gone"),
        };
        part_identities.push(super::gguf_source::GgufFileIdentity {
            path: part.clone(),
            source_identity: digests
                .identities
                .entry(part.clone())
                .or_insert_with(|| Some(source_file_identity_digest(part, &meta)))
                .clone()?,
            header_digest: [0; 32],
        });
    }
    let identity = parts_identity_digest(&part_identities);
    if Some(identity.as_str()) != field("source_identity_sha256=").as_deref() {
        return Some("source GGUF changed");
    }
    // `companion_hex=` keeps the "none" sentinel literally; only a real path
    // is hex-decoded. Present-but-malformed hex fails closed like the source
    // twin above.
    let companion = match field("companion_hex=") {
        Some(hex) if hex == "none" => None,
        Some(hex) => match native_gguf_hex_decode(&hex)
            .and_then(|bytes| native_gguf_path_from_os_bytes(&bytes))
        {
            Some(companion) => Some(companion),
            None => return Some("corrupt companion_hex record"),
        },
        None => match field("companion=") {
            Some(companion) if companion == "none" => None,
            Some(companion) => Some(PathBuf::from(companion)),
            None => return Some("unverifiable companion record"),
        },
    };
    let companion_actual = match companion {
        None => "none".to_string(),
        Some(path) => fs::metadata(&path)
            .map(|meta| source_file_identity_digest(&path, &meta))
            .unwrap_or_else(|_| "none".to_string()),
    };
    if Some(companion_actual.as_str()) != field("companion_sha256=").as_deref() {
        return Some("companion GGUF changed");
    }
    // Only now hash the sibling config/tokenizer set: it is the expensive
    // check and only matters once source and companion match.
    let parent = source.parent()?.to_path_buf();
    let assets = digests
        .assets
        .entry(parent.clone())
        .or_insert_with(|| qwen35_native_asset_digest(&parent).ok())
        .clone()?;
    if Some(assets.as_str()) != field("assets_sha256=").as_deref() {
        return Some("sibling assets changed");
    }
    None
}

/// A stale entry may be deleted only after winning a non-blocking flock on
/// its own `.{key}.lock`: a held lock means a live writer, so the entry is
/// skipped and left for a later sweep. A dir leased as in-use (a sidecar
/// handed to a loaded model) is skipped before the flock is even tried —
/// the registry covers same-process deleters and its retained LOCK_SH makes
/// the try-flock fail for foreign processes too, so every caller of this
/// function (the stale and staging sweep passes) gets the exclusion for free.
/// `still_deletable` runs AFTER the lock is won — a cache hit stamps its
/// marker under the same lock file, so a recency snapshot taken before the
/// flock cannot prove the entry is still dead once we hold it. The guards
/// stay alive across the removal itself — dropping them first would let a
/// writer publish into a half-deleted directory, or a leaser register a
/// mid-delete path. Lock order stays acyclic: the in-use registry is taken
/// before the entry flock, the same order `native_gguf_lease_in_use` uses.
fn native_gguf_locked_remove(
    cache_root: &Path,
    path: &Path,
    key: &str,
    reason: &str,
    still_deletable: impl Fn(&Path) -> bool,
) -> u64 {
    let Some(_in_use) = native_gguf_in_use_delete_guard(path) else {
        debug!(
            "native GGUF cache sweep keeps '{}' (in use by a loaded model or \
             another removal in flight)",
            path.display()
        );
        return 0;
    };
    // A key mid-conversion is kept: the staging `.complete` output or the
    // freshly renamed published dir may not carry its lease yet, and the
    // writer flock cannot serialize same-process sweeps on BSD/macOS where
    // flock is per-process.
    if native_gguf_key_in_flight(key) {
        return 0;
    }
    let Some(_guard) = native_gguf_try_entry_lock(cache_root, key) else {
        return 0;
    };
    // Second sentinel: a loaded-model lease pins `.{key}.lease` SH forever,
    // so losing this EX try-flock means the dir is a live load output —
    // keep it. The lease file itself is never deleted (same inode-stability
    // rule as the lock file).
    let lease_file = match OpenOptions::new()
        .create(true)
        .truncate(false)
        .read(true)
        .write(true)
        .open(cache_root.join(native_gguf_lease_name(key)))
    {
        Ok(file) => file,
        Err(_) => return 0,
    };
    if lease_file.try_lock().is_err() {
        debug!(
            "native GGUF cache sweep keeps '{}' (lease held by a loaded model)",
            path.display()
        );
        return 0;
    }
    if !still_deletable(path) {
        return 0;
    }
    native_gguf_remove_logged(path, reason)
}

/// Recency witness for an entry directory: `.complete` first, dir fallback.
/// Asset sidecars use their `complete` marker the same way.
fn native_gguf_object_recency(dir: &Path, marker_name: &str) -> Option<std::time::SystemTime> {
    fs::metadata(dir.join(marker_name))
        .or_else(|_| fs::metadata(dir))
        .and_then(|meta| meta.modified())
        .ok()
}

/// Touch `.complete` on a verified hit so the stale sweep retains the
/// 24-hour recency grace.
fn native_gguf_stamp_mtime(path: &Path) {
    if let Ok(file) = OpenOptions::new().write(true).open(path) {
        file.set_times(fs::FileTimes::new().set_modified(std::time::SystemTime::now()))
            .ok();
    }
}

/// In-process exclusion between `assets_in` in `models::qwen4_exp::gguf`
/// and sweep deletion. Per-object flocks cover other processes but not this
/// one on BSD, where a second fd in the same process can acquire a lock
/// already held. `assets_in` takes this mutex before its sidecar flock; the
/// sweep try-locks it and skips its pass on contention.
pub fn native_gguf_sidecar_mutex() -> &'static std::sync::Mutex<()> {
    static MUTEX: std::sync::OnceLock<std::sync::Mutex<()>> = std::sync::OnceLock::new();
    MUTEX.get_or_init(|| std::sync::Mutex::new(()))
}

/// Per-sidecar exclusive flock shared with [`sweep_native_gguf_cache`]: a held
/// lock makes the sweep skip the directory so hit checks and publishes cannot
/// race a mid-flight eviction.
fn assets_sidecar_lock(root: &Path, dir_name: &str) -> Option<fs::File> {
    let file = OpenOptions::new()
        .create(true)
        .truncate(false)
        .read(true)
        .write(true)
        .open(root.join(format!("{dir_name}.lock")))
        .ok()?;
    file.try_lock().ok()?;
    Some(file)
}

/// Acquire (or build and atomically publish) a leased GGUF assets sidecar
/// directory under `root` for source file `first`.
///
/// Serializes same-process callers via [`native_gguf_sidecar_mutex`] and
/// cross-process callers/sweeps via `{dir_name}.lock` + `{dir_name}.lease`
/// (the exact same lock/lease/GC protocol used by [`prepare_gguf_assets_in`]
/// and [`sweep_native_gguf_cache`]). On a cache miss, `populate` writes the
/// sidecar payloads into a fresh temporary directory; this helper writes the
/// `complete` marker, replaces any unleased debris (or promotes to a per-pid
/// `.mlx-qwen4-assets-live-*` generation if the canonical dir is still leased),
/// and returns the leased path.
pub(crate) fn acquire_leased_gguf_assets_sidecar<F>(
    first: &Path,
    root: &Path,
    populate: F,
) -> Result<PathBuf>
where
    F: FnOnce(&Path) -> Result<()>,
{
    let _process_lock = native_gguf_sidecar_mutex()
        .lock()
        .unwrap_or_else(|poison| poison.into_inner());
    let source = first
        .canonicalize()
        .map_err(|e| Error::from_reason(e.to_string()))?;
    let metadata = fs::metadata(&source).map_err(|e| Error::from_reason(e.to_string()))?;
    let dir_name = native_gguf_assets_dir_name(&source_file_identity_digest(&source, &metadata));
    let dir = root.join(&dir_name);
    let live_dir_name = format!(
        ".mlx-qwen4-assets-live-{}-{}",
        &dir_name[NATIVE_GGUF_ASSETS_PREFIX.len()..],
        std::process::id()
    );
    let live_dir = root.join(&live_dir_name);
    let (assets_lock_retries, assets_lock_retry_sleep) = sidecar_retry_budget();

    // Hit path: shared-lease `dir` before checking `complete` so a foreign
    // sweep's LOCK_EX cannot delete it out from under the caller.
    if dir.join("complete").exists() {
        let mut leased = false;
        for _ in 0..assets_lock_retries {
            if native_gguf_lease_in_use(root, &dir, Some(&dir_name)) {
                leased = true;
                break;
            }
            std::thread::sleep(assets_lock_retry_sleep);
        }
        if leased {
            if dir.join("complete").exists() {
                native_gguf_stamp_mtime(&dir.join("complete"));
                return Ok(dir);
            }
            native_gguf_unlease_in_use(&dir);
        }
    }

    for generation in 1..64_u32 {
        let candidate = if generation == 1 {
            live_dir.clone()
        } else {
            root.join(format!("{live_dir_name}-g{generation}"))
        };
        if candidate.join("complete").exists() {
            native_gguf_lease_in_use(root, &candidate, None);
            if candidate.join("complete").exists() {
                native_gguf_stamp_mtime(&candidate.join("complete"));
                return Ok(candidate);
            }
            native_gguf_unlease_in_use(&candidate);
        }
        if !candidate.exists() {
            break;
        }
    }

    let mut guard = assets_sidecar_lock(root, &dir_name);
    for _ in 0..assets_lock_retries {
        if guard.is_some() {
            break;
        }
        std::thread::sleep(assets_lock_retry_sleep);
        guard = assets_sidecar_lock(root, &dir_name);
    }
    let Some(_guard) = guard else {
        return Err(Error::from_reason(format!(
            "GGUF assets sidecar lock for {dir_name} stayed contended for ~2s; refusing to publish unguarded"
        )));
    };

    if dir.join("complete").exists() {
        if !native_gguf_lease_in_use_retry(root, &dir, &dir_name) {
            return Err(Error::from_reason(format!(
                "Failed to lease GGUF assets sidecar '{dir_name}' for the loaded model; retry the load"
            )));
        }
        native_gguf_stamp_mtime(&dir.join("complete"));
        return Ok(dir);
    }

    let promote_live = |temp: &Path| -> Result<PathBuf> {
        for generation in 1..64_u32 {
            let candidate_name = if generation == 1 {
                live_dir_name.clone()
            } else {
                format!("{live_dir_name}-g{generation}")
            };
            let candidate = root.join(&candidate_name);
            if native_gguf_in_use_dir(&candidate) {
                continue;
            }
            if candidate.exists() {
                fs::remove_dir_all(&candidate).map_err(|e| Error::from_reason(e.to_string()))?;
            }
            fs::rename(temp, &candidate).map_err(|e| Error::from_reason(e.to_string()))?;
            return Ok(candidate);
        }
        Err(Error::from_reason(
            "every .mlx-qwen4-assets-live generation for this source is leased",
        ))
    };

    let temp = root.join(format!(".mlx-qwen4-assets-tmp-{}", uuid::Uuid::new_v4()));
    fs::create_dir(&temp).map_err(|e| Error::from_reason(e.to_string()))?;
    let result = (|| -> Result<PathBuf> {
        populate(&temp)?;
        fs::write(temp.join("complete"), b"1").map_err(|e| Error::from_reason(e.to_string()))?;
        let dir_guard = if dir.exists() {
            match native_gguf_output_delete_guard(root, &dir) {
                Some(guard) => Some(guard),
                None => return promote_live(&temp),
            }
        } else {
            None
        };
        if dir.exists() {
            fs::remove_dir_all(&dir).map_err(|e| Error::from_reason(e.to_string()))?;
        }
        fs::rename(&temp, &dir).map_err(|e| Error::from_reason(e.to_string()))?;
        drop(dir_guard);
        Ok(dir.clone())
    })();
    if result.as_ref().is_ok_and(|path| *path != temp) || result.is_err() {
        let _ = fs::remove_dir_all(&temp);
    }
    if let Ok(path) = &result {
        if *path == dir {
            if !native_gguf_lease_in_use_retry(root, &dir, &dir_name) {
                return Err(Error::from_reason(format!(
                    "Failed to lease GGUF assets sidecar '{dir_name}' for the loaded model; retry the load"
                )));
            }
        } else {
            native_gguf_lease_in_use(root, path, None);
        }
    }
    result
}

/// Sweep stale and orphaned entries from the native GGUF cache
/// root. Runs under the process mutex and the caller's per-key lock; every
/// gate is conservative so a load can never be broken by the sweep and every
/// failure is logged and swallowed by the caller. The sweep is best-effort
/// and re-runs on every prepare: when `assets_in` holds
/// `native_gguf_sidecar_mutex` (its whole hit-check → publish section) the
/// sweep skips entirely — deleting nothing while a sidecar path may be in
/// flight beats blocking on a possibly multi-second sidecar build.
pub fn sweep_native_gguf_cache(cache_root: &Path, current_key: &str) {
    let _sidecar_guard = match native_gguf_sidecar_mutex().try_lock() {
        Ok(guard) => guard,
        // A sidecar load/publish is in flight: this pass is expendable.
        Err(std::sync::TryLockError::WouldBlock) => return,
        // A poisoned mutex must not disable the sweep forever.
        Err(std::sync::TryLockError::Poisoned(poison)) => poison.into_inner(),
    };
    let Ok(entries) = fs::read_dir(cache_root) else {
        return;
    };
    let names: Vec<String> = entries
        .flatten()
        .filter_map(|entry| entry.file_name().to_str().map(str::to_string))
        .collect();
    let now = std::time::SystemTime::now();
    let mut reclaimed = 0_u64;
    let mut digests = NativeGgufSweepDigests::default();
    for name in names {
        let path = cache_root.join(&name);
        let meta = match fs::symlink_metadata(&path) {
            Ok(meta) => meta,
            Err(_) => continue,
        };

        // Lock and lease files carry flock state; deleting one would let two
        // processes believe they hold the same key, so they are
        // unconditionally kept.
        if name.starts_with('.')
            && (name.ends_with(NATIVE_GGUF_LOCK_SUFFIX) || name.ends_with(".lease"))
        {
            continue;
        }

        if meta.is_dir() {
            if let Some(suffix) = name.strip_prefix(NATIVE_GGUF_ASSETS_TMP_PREFIX) {
                // Abandoned publish temp: the name is `{prefix}{uuid}` — no
                // pid is embedded, so do NOT parse one; an all-decimal uuid
                // segment would read as a dead pid and bypass the age gate
                // on a live publish temp. Age is the only gate, and only a
                // canonical uuid suffix is ours to delete.
                if native_gguf_is_uuid_text(suffix)
                    && native_gguf_mtime_older(meta.modified().ok(), now)
                {
                    reclaimed += native_gguf_remove_logged(&path, "abandoned assets temp");
                }
                continue;
            }
            if let Some(suffix) = name.strip_prefix(NATIVE_GGUF_ASSETS_LIVE_PREFIX) {
                // `{prefix}{identity}-{pid}` or `{prefix}{identity}-{pid}-g{n}`
                // where identity is the same hex64 the sidecar name carries,
                // pid is the canonical `std::process::id()` rendering
                // (nonzero, no leading zeros, within `pid_t` range —
                // `native_gguf_valid_pid`), and `-g{n}` is the generation a
                // second same-identity fallback lands on while an earlier
                // live dir stays leased. The producer emits only the base
                // name or the canonical `-g2`..`-g63` (the 1..64 scan starts
                // at the base name), so a `-g` tail outside that exact range
                // and spelling — `-g0`, `-g01`, `-g999` — is a foreign dir
                // that merely shares the prefix: treat the whole suffix as
                // identity-pid text, which can only parse for a name the
                // producer could never emit.
                let live_suffix = suffix
                    .rsplit_once('-')
                    .map(|(base, tail)| {
                        tail.strip_prefix('g')
                            .and_then(|digits| digits.parse::<u32>().ok())
                            .filter(|generation| (2..64).contains(generation))
                            .map(|generation| tail == format!("g{generation}"))
                            .filter(|&canonical| canonical)
                            .map(|_| base)
                            .unwrap_or(suffix)
                    })
                    .unwrap_or(suffix);
                // A live pid means a load output this process still reads:
                // keep it while the lease registry holds a reference. Our pid with no
                // surviving lease is reclaimable through the in-use delete
                // guard; a foreign live pid's lease state is not visible to
                // this registry, so pid liveness stays its whole gate.
                if let Some((identity, pid_text)) = live_suffix.rsplit_once('-')
                    && native_gguf_is_hex64(identity)
                    && let Some(pid) = native_gguf_valid_pid(pid_text)
                {
                    if native_gguf_pid_dead(pid) {
                        reclaimed += native_gguf_remove_logged(&path, "orphaned assets live dir");
                    } else if pid == std::process::id()
                        && let Some(_in_use) = native_gguf_in_use_delete_guard(&path)
                    {
                        reclaimed += native_gguf_remove_logged(&path, "unleased assets live dir");
                    }
                }
                // A malformed suffix is foreign tooling: keep either way.
                continue;
            }
            if name.starts_with(NATIVE_GGUF_ASSETS_PREFIX)
                && native_gguf_is_hex64(&name[NATIVE_GGUF_ASSETS_PREFIX.len()..])
            {
                // Published tokenizer sidecars are retained rather than
                // orphan-deleted without a source-identity policy.
                continue;
            }
            if name.starts_with('.')
                && let Some(index) = name.find(NATIVE_GGUF_STAGING_INFIX)
                && index >= 1
            {
                // `.{key}.staging-{pid}-{uuid}`: the key sits between the
                // leading dot and the staging infix, and its lock file is
                // `.{key}.lock`. A malformed key or suffix means foreign
                // tooling — the same "never delete what we do not own" gate
                // as plain dirs.
                let key = &name[1..index];
                if !native_gguf_is_entry_name(key) {
                    continue;
                }
                let pid =
                    native_gguf_writer_pid_suffix(&name[index + NATIVE_GGUF_STAGING_INFIX.len()..]);
                let Some(pid) = pid else {
                    continue;
                };
                let dead = native_gguf_pid_dead(pid);
                // A live-pid staging dir carrying `.complete` is a LOAD
                // OUTPUT: a leased-output fallback hands it to a loader that
                // reopens its files later in the process, so a live pid
                // alone must keep it — the lease state of a FOREIGN pid's
                // dir is not visible to this registry. For our OWN pid the
                // registry lease is the live leg: `native_gguf_locked_remove`
                // refuses removal while any reference remains, and an
                // unleased `.complete` dir — the lease a failed load
                // released — is reclaimable debris. Markerless live-pid dirs are
                // removable only as mid-write/failed debris — aged AND
                // markerless. Dead-pid dirs delete regardless of the marker:
                // their owner is gone, so nothing can still read from them.
                if dead
                    || (pid == std::process::id() && path.join(".complete").is_file())
                    || (native_gguf_mtime_older(meta.modified().ok(), now)
                        && !path.join(".complete").is_file())
                {
                    // Re-derive the verdict under the held entry lock: a
                    // writer that restarted since the snapshot owns the lock
                    // anyway, but the mtime and marker gates must not stand
                    // on a pre-lock reading — a publish completing between
                    // the snapshot and the flock would land `.complete`
                    // before the dir is handed to a loader, and the lease
                    // probes inside `native_gguf_locked_remove` are what
                    // keep a live load output safe.
                    reclaimed += native_gguf_locked_remove(
                        cache_root,
                        &path,
                        key,
                        "interrupted staging directory",
                        |dir| {
                            let now = std::time::SystemTime::now();
                            native_gguf_pid_dead(pid)
                                || (pid == std::process::id() && dir.join(".complete").is_file())
                                || (fs::symlink_metadata(dir)
                                    .and_then(|meta| meta.modified())
                                    .ok()
                                    .is_some_and(|mtime| native_gguf_mtime_older(Some(mtime), now))
                                    && !dir.join(".complete").is_file())
                        },
                    );
                }
                continue;
            }
            if name.starts_with('.') {
                // Any other dot-directory is tooling we do not own; leave it.
                continue;
            }
            // Anything that is not a cache-key-shaped name is foreign tooling,
            // not an owned entry the sweep may delete.
            if !native_gguf_is_entry_name(&name) {
                continue;
            }
            if name == current_key {
                continue;
            }
            if let Some(reason) = native_gguf_entry_stale_reason(&path, &mut digests) {
                let recency = native_gguf_object_recency(&path, ".complete");
                // Recheck recency under the held entry lock: a concurrent
                // cache hit re-stamps `.complete` under the same lock, so the
                // pre-flock snapshot is not proof the entry is still dead.
                if native_gguf_mtime_older(recency, now)
                    && native_gguf_locked_remove(cache_root, &path, &name, reason, |dir| {
                        native_gguf_mtime_older(
                            native_gguf_object_recency(dir, ".complete"),
                            std::time::SystemTime::now(),
                        )
                    }) > 0
                {
                    continue;
                }
            }
        }

        // Loose files: interrupted write probes only; every other file in the
        // root is foreign and left alone.
        if let Some(stripped) = name.strip_prefix(NATIVE_GGUF_WRITE_PROBE_PREFIX) {
            // Probes are `.write-probe-{pid}-{simple-uuid}` files; a
            // malformed suffix means foreign tooling.
            if let Some(pid) = native_gguf_writer_pid_suffix(stripped)
                && (native_gguf_pid_dead(pid) || native_gguf_mtime_older(meta.modified().ok(), now))
            {
                reclaimed += native_gguf_remove_logged(&path, "abandoned write probe");
            }
        }
    }

    if reclaimed > 0 {
        info!(
            "native GGUF cache sweep reclaimed {} bytes under '{}'",
            reclaimed,
            cache_root.display()
        );
    }
}

/// Resolve every split by its declared ordinal, accepting any GGUF extension
/// casing while rejecting ambiguous sibling names. Payload validation remains
/// the caller's responsibility; this reads directory entries only.
#[cfg_attr(not(test), deny(clippy::unwrap_used, clippy::expect_used))]
pub(crate) fn resolve_gguf_shards(first: &Path, count: u32) -> Result<Vec<PathBuf>> {
    if !(1..=1024).contains(&count) {
        return Err(Error::from_reason("Invalid GGUF split count"));
    }
    if count == 1 {
        return Ok(vec![first.to_path_buf()]);
    }
    let stem = first
        .file_stem()
        .and_then(|s| s.to_str())
        .ok_or_else(|| Error::from_reason("Invalid GGUF split filename"))?;
    let prefix = stem
        .strip_suffix(&format!("-00001-of-{count:05}"))
        .ok_or_else(|| Error::from_reason("Open the first GGUF split (-00001-of-...)"))?;
    let directory = first
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let mut siblings: std::collections::HashMap<String, Vec<PathBuf>> =
        std::collections::HashMap::new();
    for entry in fs::read_dir(directory)? {
        let entry = entry?;
        let path = entry.path();
        if !path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("gguf"))
        {
            continue;
        }
        if let Some(stem) = path.file_stem().and_then(|s| s.to_str()) {
            siblings.entry(stem.to_owned()).or_default().push(path);
        }
    }
    let mut paths = vec![first.to_path_buf()];
    for ordinal in 2..=count {
        let stem = format!("{prefix}-{ordinal:05}-of-{count:05}");
        let candidates = siblings.remove(&stem).unwrap_or_default();
        let [candidate] = <[PathBuf; 1]>::try_from(candidates).map_err(|candidates| {
            Error::from_reason(format!(
                "Expected one GGUF split {stem}, found {}",
                candidates.len()
            ))
        })?;
        paths.push(candidate);
    }
    Ok(paths)
}

/// True iff `name` case-insensitively ends with `.gguf_file` and contains a
/// `-`/`_`/`.`-separated token equal to `engram` (case-insensitive).
///
/// Matches Unsloth standalone engram sidecars such as
/// `Qwen4-35B-A3B-engram-Q8_0.gguf_file` and `engram-BF16.gguf_file` while
/// rejecting `imatrix_unsloth.gguf_file`, `README.md`, `mmproj-BF16.gguf`, and
/// `set_split.py`.
#[cfg_attr(not(test), deny(clippy::unwrap_used, clippy::expect_used))]
pub(crate) fn is_gguf_engram_name(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    let Some(stem) = lower.strip_suffix(".gguf_file") else {
        return false;
    };
    stem.split(['-', '_', '.']).any(|tok| tok == "engram")
}

/// Resolve shards `1..count` when specifically the final shard (`count`) is
/// absent (0 candidates) and every earlier shard `2..count` has a unique
/// candidate in `first`'s directory.
///
/// Returns `Ok(None)` whenever `count < 2`, `first` is not named
/// `*-00001-of-{count:05}`, an earlier shard is missing or ambiguous, or the
/// final shard has any candidate (including ambiguous `>= 2` duplicates) so
/// callers preserve the original [`resolve_gguf_shards`] error.
#[cfg_attr(not(test), deny(clippy::unwrap_used, clippy::expect_used))]
pub(crate) fn resolve_gguf_shards_missing_last(
    first: &Path,
    count: u32,
) -> Result<Option<Vec<PathBuf>>> {
    if !(2..=1024).contains(&count) {
        return Ok(None);
    }
    let Some(stem) = first.file_stem().and_then(|s| s.to_str()) else {
        return Ok(None);
    };
    let Some(prefix) = stem.strip_suffix(&format!("-00001-of-{count:05}")) else {
        return Ok(None);
    };
    let directory = first
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let mut siblings: HashMap<String, Vec<PathBuf>> = HashMap::new();
    for entry in fs::read_dir(directory)? {
        let entry = entry?;
        let path = entry.path();
        if !path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("gguf"))
        {
            continue;
        }
        if let Some(stem) = path.file_stem().and_then(|s| s.to_str()) {
            siblings.entry(stem.to_owned()).or_default().push(path);
        }
    }
    let mut paths = vec![first.to_path_buf()];
    for ordinal in 2..count {
        let stem = format!("{prefix}-{ordinal:05}-of-{count:05}");
        let candidates = siblings.remove(&stem).unwrap_or_default();
        let Ok([candidate]) = <[PathBuf; 1]>::try_from(candidates) else {
            return Ok(None);
        };
        paths.push(candidate);
    }
    let last_stem = format!("{prefix}-{count:05}-of-{count:05}");
    if !siblings.remove(&last_stem).unwrap_or_default().is_empty() {
        return Ok(None);
    }
    Ok(Some(paths))
}

fn meta_non_negative_u64_array(
    metadata: &HashMap<String, GgufMetaValue>,
    key: &str,
) -> Option<Vec<u64>> {
    match metadata.get(key) {
        Some(GgufMetaValue::ArrayU64(v)) => Some(v.clone()),
        Some(GgufMetaValue::ArrayI64(v)) if v.iter().all(|&n| n >= 0) => {
            Some(v.iter().map(|&n| n as u64).collect())
        }
        Some(GgufMetaValue::ArrayU32(v)) => Some(v.iter().map(|&n| u64::from(n)).collect()),
        Some(GgufMetaValue::ArrayI32(v)) if v.iter().all(|&n| n >= 0) => {
            Some(v.iter().map(|&n| n as u64).collect())
        }
        _ => None,
    }
}

fn is_supported_qwen4_engram_type(ty: GgufTensorType) -> bool {
    matches!(
        ty,
        GgufTensorType::F32
            | GgufTensorType::BF16
            | GgufTensorType::F16
            | GgufTensorType::Q8_0
            | GgufTensorType::Q5_1
            | GgufTensorType::Q4_0
            | GgufTensorType::Q4_1
            | GgufTensorType::IQ4NL
    )
}

fn engram_dtype_tier(ty: GgufTensorType) -> u8 {
    match ty {
        GgufTensorType::F32 => 0,
        GgufTensorType::BF16 => 1,
        GgufTensorType::F16 => 2,
        GgufTensorType::Q8_0 => 3,
        GgufTensorType::Q5_1 => 4,
        GgufTensorType::IQ4NL => 5,
        _ => 6,
    }
}

/// Discover a standalone Qwen4 `per_layer_token_embd.weight` engram sidecar
/// (`engram/*engram*.gguf_file`) in the sibling or parent directory of `first`.
///
/// Validates that `initial` is a `qwen4exp` header missing
/// `per_layer_token_embd.weight` with valid contiguous PLE metadata, then scans
/// deduplicated `[logical_sibling, logical_parent, canonical_sibling,
/// canonical_parent]` directories for `engram/` subdirectories (preferring the
/// logical install layout over external symlink targets). Invalid,
/// unreadable, wrong-shape, unsupported-dtype, or (when `check_bounds` is true)
/// truncated candidates are skipped with a warning. Valid candidates in the
/// first matching directory are ranked by tensor precision
/// (`F32 > BF16 > F16 > Q8_0 > Q5_1 > IQ4_NL > other`), failing closed
/// on same-tier ties.
#[cfg_attr(not(test), deny(clippy::unwrap_used, clippy::expect_used))]
pub(crate) fn discover_qwen4_engram_sidecar(
    first: &Path,
    initial: &GgufFile,
    check_bounds: bool,
) -> Result<Option<(PathBuf, GgufFile)>> {
    if initial
        .metadata
        .get("general.architecture")
        .and_then(GgufMetaValue::as_str)
        != Some("qwen4exp")
    {
        return Ok(None);
    }
    if initial
        .tensors
        .iter()
        .any(|t| t.name == "per_layer_token_embd.weight")
    {
        return Ok(None);
    }
    let Some(_ple_layers) = meta_non_negative_u64_array(&initial.metadata, "qwen4exp.ple.layers")
        .filter(|v| !v.is_empty())
    else {
        return Ok(None);
    };
    let Some(expected_width) = initial
        .metadata
        .get("qwen4exp.embedding_length_per_layer_input")
        .and_then(GgufMetaValue::as_checked_u64)
        .filter(|&w| w > 0)
    else {
        return Ok(None);
    };
    let Some(offsets) = meta_non_negative_u64_array(&initial.metadata, "qwen4exp.ple.head_offsets")
        .filter(|v| !v.is_empty())
    else {
        return Ok(None);
    };
    let Some(sizes) =
        meta_non_negative_u64_array(&initial.metadata, "qwen4exp.ple.head_vocab_sizes")
            .filter(|v| v.len() == offsets.len())
    else {
        return Ok(None);
    };
    let mut min_rows = 0u64;
    for (&size, &offset) in sizes.iter().zip(&offsets) {
        if size == 0 || offset != min_rows {
            return Ok(None);
        }
        let Some(next) = min_rows.checked_add(size) else {
            return Ok(None);
        };
        min_rows = next;
    }

    let canonical_model = first
        .canonicalize()
        .map_err(|e| Error::from_reason(e.to_string()))?;
    let logical_model = if first.is_absolute() {
        first.to_path_buf()
    } else {
        std::env::current_dir()
            .map(|cwd| cwd.join(first))
            .unwrap_or_else(|_| first.to_path_buf())
    };
    let logical_sibling = logical_model.parent();
    let canonical_sibling = canonical_model.parent();
    let logical_parent = logical_sibling.and_then(Path::parent);
    let canonical_parent = canonical_sibling.and_then(Path::parent);

    let mut search_dirs: Vec<PathBuf> = Vec::with_capacity(4);
    let mut seen_dirs: HashSet<PathBuf> = HashSet::with_capacity(4);
    for candidate_dir in [
        logical_sibling,
        logical_parent,
        canonical_sibling,
        canonical_parent,
    ]
    .into_iter()
    .flatten()
    {
        if candidate_dir.as_os_str().is_empty() {
            continue;
        }
        let Ok(canon_dir) = candidate_dir.canonicalize() else {
            continue;
        };
        if seen_dirs.insert(canon_dir.clone()) {
            search_dirs.push(canon_dir);
        }
    }

    let max_rows = min_rows.saturating_add(4096);
    for dir in &search_dirs {
        let engram_dir = dir.join("engram");
        let Ok(entries) = fs::read_dir(&engram_dir) else {
            continue;
        };
        let mut candidates: Vec<(PathBuf, PathBuf, GgufFile)> = Vec::new();
        for entry in entries {
            let path = match entry {
                Ok(entry) => entry.path(),
                Err(error) => {
                    warn!(
                        "Qwen4Exp: ignoring unreadable entry in '{}': {error}",
                        engram_dir.display()
                    );
                    continue;
                }
            };
            let name = path.file_name().unwrap_or_default().to_string_lossy();
            if !path.is_file() || !is_gguf_engram_name(&name) {
                continue;
            }
            let canonical = match path.canonicalize() {
                Ok(p) => p,
                Err(error) => {
                    warn!(
                        "Qwen4Exp: ignoring unreadable engram sidecar candidate '{}': {error}",
                        path.display()
                    );
                    continue;
                }
            };
            let file_len = match fs::metadata(&canonical) {
                Ok(meta) => meta.len(),
                Err(error) => {
                    warn!(
                        "Qwen4Exp: ignoring unreadable engram sidecar candidate '{}': {error}",
                        path.display()
                    );
                    continue;
                }
            };
            let parsed = match parse_gguf(&canonical) {
                Ok(parsed) => parsed,
                Err(error) => {
                    warn!(
                        "Qwen4Exp: ignoring unreadable engram sidecar candidate '{}': {error}",
                        path.display()
                    );
                    continue;
                }
            };
            let split_no_ok = match parsed.metadata.get("split.no") {
                None => true,
                Some(v) => v.as_checked_u64() == Some(0),
            };
            let split_count_ok = match parsed.metadata.get("split.count") {
                None => true,
                Some(v) => v.as_checked_u64().is_some_and(|c| c <= 1),
            };
            if !split_no_ok || !split_count_ok {
                warn!(
                    "Qwen4Exp: ignoring split engram sidecar candidate '{}'",
                    path.display()
                );
                continue;
            }
            let [tensor] = parsed.tensors.as_slice() else {
                warn!(
                    "Qwen4Exp: ignoring engram sidecar candidate '{}' with {} tensors (expected 1)",
                    path.display(),
                    parsed.tensors.len()
                );
                continue;
            };
            if tensor.name != "per_layer_token_embd.weight" {
                warn!(
                    "Qwen4Exp: ignoring engram sidecar candidate '{}' with unexpected tensor '{}'",
                    path.display(),
                    tensor.name
                );
                continue;
            }
            if tensor.dims.len() != 2
                || tensor.dims[0] != expected_width
                || tensor.dims[1] < min_rows
                || tensor.dims[1] > max_rows
            {
                warn!(
                    "Qwen4Exp: ignoring engram sidecar candidate '{}' with shape {:?} \
                     (expected [{expected_width}, {min_rows}..={max_rows}])",
                    path.display(),
                    tensor.dims
                );
                continue;
            }
            if !is_supported_qwen4_engram_type(tensor.tensor_type)
                || !expected_width.is_multiple_of(tensor.tensor_type.block_size() as u64)
            {
                warn!(
                    "Qwen4Exp: ignoring engram sidecar candidate '{}' with unsupported type {}",
                    path.display(),
                    tensor.tensor_type.name()
                );
                continue;
            }
            if check_bounds
                && let Err(error) =
                    super::gguf_source::check_tensor_bounds(&parsed, file_len, &canonical)
            {
                warn!(
                    "Qwen4Exp: ignoring truncated engram sidecar candidate '{}': {error}",
                    path.display()
                );
                continue;
            }
            candidates.push((canonical, path, parsed));
        }

        candidates.sort_by(|a, b| {
            a.0.cmp(&b.0)
                .then_with(|| {
                    engram_dtype_tier(a.2.tensors[0].tensor_type)
                        .cmp(&engram_dtype_tier(b.2.tensors[0].tensor_type))
                })
                .then_with(|| a.1.cmp(&b.1))
        });
        candidates.dedup_by(|a, b| a.0 == b.0);
        match candidates.len() {
            0 => continue,
            1 => {
                return Ok(candidates
                    .pop()
                    .map(|(canonical, _, parsed)| (canonical, parsed)));
            }
            _ => {
                let best = candidates
                    .iter()
                    .map(|(_, _, parsed)| engram_dtype_tier(parsed.tensors[0].tensor_type))
                    .min()
                    .unwrap_or(u8::MAX);
                let mut narrowed: Vec<(PathBuf, PathBuf, GgufFile)> = candidates
                    .into_iter()
                    .filter(|(_, _, parsed)| {
                        engram_dtype_tier(parsed.tensors[0].tensor_type) == best
                    })
                    .collect();
                if narrowed.len() > 1 {
                    let mut names: Vec<String> = narrowed
                        .iter()
                        .map(|(_, logical, _)| {
                            logical
                                .file_name()
                                .unwrap_or_default()
                                .to_string_lossy()
                                .into_owned()
                        })
                        .collect();
                    names.sort();
                    return Err(Error::from_reason(format!(
                        "Ambiguous Qwen4 engram sidecars in '{}' (multiple sidecars at the same dtype tier: {})",
                        engram_dir.display(),
                        names.join(", ")
                    )));
                }
                return Ok(narrowed
                    .pop()
                    .map(|(canonical, _, parsed)| (canonical, parsed)));
            }
        }
    }
    Ok(None)
}

/// Resolve a Gemma GGUF directory without overriding an existing SafeTensors
/// checkpoint. Multiple targets require an explicit filename.
pub(crate) fn resolve_gemma4_gguf_source(path: &Path) -> Result<Option<PathBuf>> {
    resolve_native_gguf_source(path, "gemma4", "Gemma4")
}

pub(crate) fn resolve_muse_glimmer_gguf_source(path: &Path) -> Result<Option<PathBuf>> {
    resolve_native_gguf_source(path, "muse-glimmer", "Muse-Glimmer")
}

/// Resolve an Inkling2 / Inkling2-Loop GGUF directory without overriding an
/// existing SafeTensors checkpoint. Ignores companion `mmproj-*.gguf` and
/// `dspark-*.gguf` files in the same directory.
pub(crate) fn resolve_inkling2_gguf_source(path: &Path) -> Result<Option<PathBuf>> {
    resolve_native_gguf_source_matching(
        path,
        |meta| {
            is_inkling2_main_gguf(meta)
                && !meta
                    .get("split.no")
                    .and_then(GgufMetaValue::as_u64)
                    .is_some_and(|no| no > 0)
        },
        "Inkling2",
    )
}

/// Resolve a Qwen3-MoE GGUF file or directory without overriding an existing
/// SafeTensors checkpoint. Skips non-first split parts (`split.no > 0`).
pub(crate) fn resolve_qwen3_moe_gguf_source(path: &Path) -> Result<Option<PathBuf>> {
    resolve_native_gguf_source_matching(
        path,
        |meta| {
            is_qwen3_moe_main_gguf(meta)
                && !meta
                    .get("split.no")
                    .and_then(GgufMetaValue::as_u64)
                    .is_some_and(|no| no > 0)
        },
        "Qwen3-MoE",
    )
}

/// Resolve a dense Qwen3 GGUF file or directory without overriding an existing
/// SafeTensors checkpoint. Skips non-first split parts (`split.no > 0`) and
/// legacy Qwen3.5 hybrid GGUFs tagged `general.architecture = "qwen3"`.
pub(crate) fn resolve_qwen3_gguf_source(path: &Path) -> Result<Option<PathBuf>> {
    resolve_native_gguf_source_matching_gguf(
        path,
        |gguf| {
            is_qwen3_dense_main_gguf(gguf)
                && !gguf
                    .metadata
                    .get("split.no")
                    .and_then(GgufMetaValue::as_u64)
                    .is_some_and(|no| no > 0)
        },
        "Qwen3",
    )
}

fn resolve_native_gguf_source(
    path: &Path,
    architecture: &str,
    family: &str,
) -> Result<Option<PathBuf>> {
    resolve_native_gguf_source_matching(
        path,
        |meta| {
            meta.get("general.architecture")
                .and_then(GgufMetaValue::as_str)
                == Some(architecture)
        },
        family,
    )
}

fn resolve_native_gguf_source_matching(
    path: &Path,
    matches_main: impl Fn(&HashMap<String, GgufMetaValue>) -> bool,
    family: &str,
) -> Result<Option<PathBuf>> {
    resolve_native_gguf_source_matching_gguf(path, |gguf| matches_main(&gguf.metadata), family)
}

fn resolve_native_gguf_source_matching_gguf(
    path: &Path,
    matches_main: impl Fn(&GgufFile) -> bool,
    family: &str,
) -> Result<Option<PathBuf>> {
    let is_gguf = |p: &Path| {
        p.extension()
            .and_then(|s| s.to_str())
            .is_some_and(|s| s.eq_ignore_ascii_case("gguf"))
    };
    if !path.is_dir() {
        return Ok(is_gguf(path).then(|| path.to_path_buf()));
    }
    let entries = fs::read_dir(path)?.collect::<std::io::Result<Vec<_>>>()?;
    if entries.iter().any(|e| {
        let name = e.file_name();
        let name = name.to_string_lossy();
        matches!(
            name.as_ref(),
            "model.safetensors" | "weights.safetensors" | "model.safetensors.index.json"
        ) || ((name.starts_with("model-") || name.starts_with("model.safetensors-"))
            && name.ends_with(".safetensors"))
    }) {
        return Ok(None);
    }
    let mut targets = Vec::new();
    for entry in entries {
        let candidate = entry.path();
        if candidate.is_file() && is_gguf(&candidate) && matches_main(&parse_gguf(&candidate)?) {
            targets.push(candidate);
        }
    }
    targets.sort();
    match targets.len() {
        0 => Ok(None),
        1 => Ok(targets.pop()),
        _ => Err(Error::from_reason(format!(
            "Multiple {family} GGUF targets in '{}'; pass the desired .gguf file explicitly",
            path.display()
        ))),
    }
}

/// Which Gemma4 media projector a config pairs with, chosen by the parsed
/// config — not by whatever `mmproj-*.gguf` happens to sit beside the text
/// file. The unified checkpoint consumes the encoder-free `gemma4uv`/`gemma4ua`
/// media tensors; a plain `vision_config` consumes the `gemma4v` SigLIP tower.
/// Filtering on the projector type keeps a gemma4v file beside a unified
/// config (and a gemma4uv file beside a plain one) invisible to the pairing,
/// so it is ignored rather than paired into a namespace the loader drops.
#[derive(Clone, Copy)]
enum Gemma4MmprojKind {
    /// Unified encoder-free media projector (`gemma4uv` / `gemma4ua`).
    UnifiedMedia,
    /// Standard SigLIP vision tower (`gemma4v`).
    SigLipVision,
}

impl Gemma4MmprojKind {
    fn matches(self, metadata: &HashMap<String, GgufMetaValue>) -> bool {
        match self {
            Self::UnifiedMedia => is_gemma4_mmproj_gguf(metadata),
            Self::SigLipVision => is_gemma4v_mmproj_gguf(metadata),
        }
    }
}

/// Deterministic dtype preference among same-kind projector candidates, read
/// off the filename: `BF16` > `F16` > `F32` > anything else (case-insensitive
/// substring). Multi-dtype repos — the real `unsloth/gemma-4-26B-A4B-it-GGUF`
/// ships all three gemma4v towers — must resolve to a single companion rather
/// than hard-error on ambiguity, and BF16 wins because it is what the model
/// computes in and what upstream labels primary. ("bf16" itself contains
/// "f16", so the order of these checks IS the order of the preference.)
pub(crate) fn mmproj_dtype_tier(path: &Path) -> u8 {
    let name = path
        .file_name()
        .unwrap_or_default()
        .to_string_lossy()
        .to_ascii_lowercase();
    if name.contains("bf16") {
        0
    } else if name.contains("f16") {
        1
    } else if name.contains("f32") {
        2
    } else {
        3
    }
}

fn gemma4_native_mmproj(input: &Path, kind: Gemma4MmprojKind) -> Result<Option<PathBuf>> {
    let parent = input.parent().unwrap_or(Path::new("."));
    let exact = parent.join(format!(
        "mmproj-{}",
        input
            .file_name()
            .ok_or_else(|| {
                Error::from_reason(format!(
                    "Gemma4 GGUF input '{}' has no file name",
                    input.display()
                ))
            })?
            .to_string_lossy()
    ));
    if exact.is_file() {
        let metadata = parse_gguf(&exact)?.metadata;
        if kind.matches(&metadata) {
            return Ok(Some(exact));
        }
        // A file that is not a Gemma4 projector at all earns the loud pairing
        // error. A parseable Gemma4 projector of the OTHER kind is simply not
        // this config's companion — it must not shadow the directory scan, so
        // fall through and let a right-kind `mmproj-*.gguf` elsewhere pair.
        if !is_gemma4_mmproj_gguf(&metadata) && !is_gemma4v_mmproj_gguf(&metadata) {
            return Err(Error::from_reason(format!(
                "Matching media companion '{}' is not a Gemma4 projector",
                exact.display()
            )));
        }
        info!(
            "Gemma4 media companion '{}' is a projector type this config cannot consume; scanning for a matching one",
            exact.display()
        );
    }
    let mut candidates = Vec::new();
    for entry in fs::read_dir(parent)? {
        let path = entry?.path();
        let name = path.file_name().unwrap_or_default().to_string_lossy();
        if path.is_file()
            && name.starts_with("mmproj-")
            && name.to_ascii_lowercase().ends_with(".gguf")
        {
            if !kind.matches(&parse_gguf(&path)?.metadata) {
                continue;
            }
            candidates.push(path);
        }
    }
    match candidates.len() {
        0 => Ok(None),
        1 => Ok(candidates.pop()),
        _ => {
            // Multi-dtype repos are the normal case, not an ambiguity: prefer
            // the best dtype class the filenames advertise, and only keep the
            // ambiguity error when the preference still leaves a tie.
            let best = candidates
                .iter()
                .map(|path| mmproj_dtype_tier(path))
                .min()
                .ok_or_else(|| Error::from_reason("media projector candidate list went empty"))?;
            let mut preferred: Vec<PathBuf> = candidates
                .iter()
                .filter(|path| mmproj_dtype_tier(path) == best)
                .cloned()
                .collect();
            if preferred.len() > 1 {
                return Err(Error::from_reason(format!(
                    "Ambiguous Gemma4 media projectors beside '{}'; name the matching companion '{}'",
                    input.display(),
                    exact.display()
                )));
            }
            let chosen = preferred
                .pop()
                .ok_or_else(|| Error::from_reason("media projector preference list went empty"))?;
            let skipped: Vec<String> = candidates
                .iter()
                .filter(|path| *path != &chosen)
                .map(|path| {
                    path.file_name()
                        .unwrap_or_default()
                        .to_string_lossy()
                        .into_owned()
                })
                .collect();
            info!(
                "Multiple Gemma4 media projectors beside '{}'; chose '{}' over {}",
                input.display(),
                chosen.display(),
                skipped.join(", ")
            );
            Ok(Some(chosen))
        }
    }
}

/// Prepare a complete, losslessly packed Gemma checkpoint under `root`. The
/// source directory remains read-only; the matching media projector —
/// required for unified media configs, opportunistic for a plain
/// `vision_config` — is converted in the same transaction as the text model.
fn gemma4_native_preflight(input: &Path) -> Result<(PathBuf, Option<PathBuf>)> {
    let input = input.canonicalize()?;
    NativeGgufFamily::Gemma4.check_main_header(&parse_gguf(&input)?, &input)?;
    let parent = input.parent().ok_or_else(|| {
        Error::from_reason(format!(
            "Gemma4 GGUF input '{}' has no parent directory",
            input.display()
        ))
    })?;
    for asset in ["config.json", "tokenizer.json"] {
        if !parent.join(asset).is_file() {
            return Err(Error::from_reason(format!(
                "Native Gemma4 GGUF loading requires {asset} beside '{}'; use the base model's config and tokenizer assets",
                input.display()
            )));
        }
    }
    let needs_media = crate::models::gemma4::persistence::native_gguf_requires_media(parent)?;
    let companion = if needs_media {
        let found = gemma4_native_mmproj(&input, Gemma4MmprojKind::UnifiedMedia)?;
        if found.is_none() {
            return Err(Error::from_reason(format!(
                "Gemma4 config declares media inputs but no matching mmproj GGUF was found beside '{}'",
                input.display()
            )));
        }
        found
    } else if crate::models::gemma4::persistence::native_gguf_declares_vision_tower(parent)? {
        // A plain SigLIP `vision_config` pairs opportunistically: convert the
        // gemma4v tower when it sits beside the text GGUF, degrade to
        // text-only when it does not — the validator only demands the tower
        // once vision tensors are present, so absent means text-only, never
        // an error.
        gemma4_native_mmproj(&input, Gemma4MmprojKind::SigLipVision)?
    } else {
        None
    };
    Ok((input, companion))
}

/// Prefer an explicitly paired draft, then the publisher's shared K-quant
/// draft. Otherwise a single DFlash artifact is unambiguous. Draft geometry
/// and the complete tensor inventory are validated before any target import.
fn muse_glimmer_native_draft(input: &Path) -> Result<Option<PathBuf>> {
    let parent = input.parent().unwrap_or(Path::new("."));
    let exact = parent.join(format!(
        "dflash-{}",
        input
            .file_name()
            .ok_or_else(|| {
                Error::from_reason(format!(
                    "Muse-Glimmer GGUF input '{}' has no file name",
                    input.display()
                ))
            })?
            .to_string_lossy()
    ));
    for preferred in [&exact, &parent.join("dflash-kquant.gguf")] {
        if preferred.is_file() {
            if !is_muse_glimmer_dflash_gguf(&parse_gguf(preferred)?.metadata) {
                return Err(Error::from_reason(format!(
                    "Muse-Glimmer draft companion '{}' is not a DFlash GGUF",
                    preferred.display()
                )));
            }
            return Ok(Some(preferred.canonicalize()?));
        }
    }
    let mut candidates = Vec::new();
    for entry in fs::read_dir(parent)? {
        let path = entry?.path();
        let name = path.file_name().unwrap_or_default().to_string_lossy();
        if path.is_file()
            && name.to_ascii_lowercase().starts_with("dflash-")
            && name.to_ascii_lowercase().ends_with(".gguf")
            && is_muse_glimmer_dflash_gguf(&parse_gguf(&path)?.metadata)
        {
            candidates.push(path.canonicalize()?);
        }
    }
    match candidates.len() {
        0 => Ok(None),
        1 => Ok(candidates.pop()),
        _ => Err(Error::from_reason(format!(
            "Ambiguous Muse-Glimmer DFlash companions beside '{}'; name the matching companion '{}'",
            input.display(),
            exact.display()
        ))),
    }
}

fn muse_glimmer_native_preflight(input: &Path) -> Result<(PathBuf, Option<PathBuf>)> {
    let input = input.canonicalize()?;
    NativeGgufFamily::MuseGlimmer.check_main_header(&parse_gguf(&input)?, &input)?;
    let parent = input.parent().ok_or_else(|| {
        Error::from_reason(format!(
            "Muse-Glimmer GGUF input '{}' has no parent directory",
            input.display()
        ))
    })?;
    for asset in ["config.json", "tokenizer.json"] {
        if !parent.join(asset).is_file() {
            return Err(Error::from_reason(format!(
                "Native Muse-Glimmer GGUF loading requires {asset} beside '{}'; use the base model's config and tokenizer assets",
                input.display()
            )));
        }
    }
    crate::models::muse_glimmer::config::MuseGlimmerConfig::from_path(parent)?;
    let draft = muse_glimmer_native_draft(&input)?;
    if let Some(draft) = &draft {
        preflight_muse_dflash_gguf(
            draft.to_string_lossy().into_owned(),
            parent.to_string_lossy().into_owned(),
        )?;
    }
    Ok((input, draft))
}

/// Deterministic dtype preference for Inkling2 vision projectors:
/// `BF16` > `F32` > `F16` > `Q8_0` > anything else (matching Splash's
/// `("BF16", "F32", "F16", "Q8_0")` order).
fn inkling2_mmproj_dtype_tier(path: &Path) -> u8 {
    let name = path
        .file_name()
        .unwrap_or_default()
        .to_string_lossy()
        .to_ascii_lowercase();
    if name.contains("bf16") {
        0
    } else if name.contains("f32") {
        1
    } else if name.contains("f16") {
        2
    } else if name.contains("q8_0") || name.contains("q8") {
        3
    } else {
        4
    }
}

/// Locate an optional Inkling2 vision projector (`mmproj-*.gguf` with
/// `clip.vision.projector_type == "inkling2v"`) beside `input`.
/// Ignores DSpark draft GGUFs or unrelated projectors in the same directory,
/// and degrades cleanly to `None` with a warning on corrupt/unreadable or
/// ambiguous candidates so the text model still boots.
fn inkling2_native_mmproj(input: &Path) -> Result<Option<PathBuf>> {
    let parent = input.parent().unwrap_or(Path::new("."));
    let exact = parent.join(format!(
        "mmproj-{}",
        input
            .file_name()
            .ok_or_else(|| {
                Error::from_reason(format!(
                    "Inkling2 GGUF input '{}' has no file name",
                    input.display()
                ))
            })?
            .to_string_lossy()
    ));
    if exact.is_file() {
        match parse_gguf(&exact) {
            Ok(parsed) if is_inkling2_mmproj_gguf(&parsed.metadata) => match exact.canonicalize() {
                Ok(canon) => return Ok(Some(canon)),
                Err(err) => warn!(
                    "Inkling2: failed to canonicalize vision projector '{}': {err}; skipping",
                    exact.display()
                ),
            },
            Ok(_) => {}
            Err(err) => warn!(
                "Inkling2: ignoring unreadable vision projector '{}': {err}",
                exact.display()
            ),
        }
    }
    let entries = match fs::read_dir(parent) {
        Ok(entries) => entries,
        Err(err) => {
            warn!(
                "Inkling2: failed to scan '{}' for vision projectors ({err}); continuing in text-only mode",
                parent.display()
            );
            return Ok(None);
        }
    };
    let mut candidates = Vec::new();
    for entry in entries {
        let Ok(entry) = entry else {
            continue;
        };
        let path = entry.path();
        let name = path.file_name().unwrap_or_default().to_string_lossy();
        if path.is_file()
            && name.to_ascii_lowercase().starts_with("mmproj-")
            && name.to_ascii_lowercase().ends_with(".gguf")
        {
            match parse_gguf(&path) {
                Ok(parsed) if is_inkling2_mmproj_gguf(&parsed.metadata) => {
                    match path.canonicalize() {
                        Ok(canon) => candidates.push(canon),
                        Err(err) => warn!(
                            "Inkling2: failed to canonicalize vision projector '{}': {err}; skipping",
                            path.display()
                        ),
                    }
                }
                Ok(_) => {}
                Err(err) => warn!(
                    "Inkling2: skipping corrupt/unreadable vision projector '{}': {err}",
                    path.display()
                ),
            }
        }
    }
    candidates.sort();
    match candidates.len() {
        0 => Ok(None),
        1 => Ok(candidates.pop()),
        _ => {
            let best = candidates
                .iter()
                .map(|path| inkling2_mmproj_dtype_tier(path))
                .min()
                .unwrap_or(u8::MAX);
            let mut preferred: Vec<PathBuf> = candidates
                .iter()
                .filter(|path| inkling2_mmproj_dtype_tier(path) == best)
                .cloned()
                .collect();
            if preferred.len() > 1 {
                let names: Vec<String> = preferred
                    .iter()
                    .map(|p| {
                        p.file_name()
                            .unwrap_or_default()
                            .to_string_lossy()
                            .into_owned()
                    })
                    .collect();
                warn!(
                    "Inkling2: ambiguous vision projectors beside '{}' ({}); continuing in text-only mode (name the desired companion '{}')",
                    input.display(),
                    names.join(", "),
                    exact.display()
                );
                return Ok(None);
            }
            Ok(preferred.pop())
        }
    }
}

fn inkling2_native_preflight(input: &Path) -> Result<(Vec<PathBuf>, Option<PathBuf>)> {
    use super::gguf_source::{merge_split_headers, resolve_main_parts};
    let parts = resolve_main_parts(input)?;
    let headers = parts.iter().map(parse_gguf).collect::<Result<Vec<_>>>()?;
    let merged = merge_split_headers(
        &parts
            .iter()
            .map(PathBuf::as_path)
            .zip(&headers)
            .collect::<Vec<_>>(),
    )?;
    NativeGgufFamily::Inkling2.check_main_header(&merged, &parts[0])?;
    let companion = inkling2_native_mmproj(&parts[0])?;
    Ok((parts, companion))
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum NativeGgufFamily {
    Qwen3,
    Qwen35,
    Qwen35Moe,
    Qwen3Moe,
    Clef,
    Gemma4,
    MuseGlimmer,
    Inkling2,
}

/// Prepare a leased, small asset directory for a Muse-Glimmer GGUF target
/// without loading or repacking weights. It holds config/tokenizer/template
/// assets and `gguf-source.json`, which records the target and optional DFlash
/// companion; it holds no packed-weight files. Hosts can apply per-session
/// config overlays without modifying sources, but must preserve that source
/// record. Each returned directory carries one lease reference.
#[napi]
pub async fn prepare_muse_glimmer_gguf(model_path: String) -> Result<String> {
    Ok(
        prepare_gguf_assets(Path::new(&model_path), NativeGgufFamily::MuseGlimmer)
            .await?
            .asset_dir
            .to_string_lossy()
            .into_owned(),
    )
}

/// Release ONE lease reference `prepare_*`/`assets` took on `dir`. Leases
/// protect small asset dirs from stale/debris cleanup while config, tokenizer,
/// or template files can still be read lazily; they do not own packed weights.
/// Model loaders already release on failed init. Hosts that transform the
/// prepared path (config overlays) before handing a different directory to the
/// loader must release this attempt's reference on load failure or keep the
/// assets leased for the process lifetime. Unleasing an unleased path is a no-op.
#[napi]
pub fn release_native_gguf_lease(dir: String) {
    native_gguf_unlease_in_use(Path::new(&dir));
}

impl NativeGgufFamily {
    /// The main GGUF's split and architecture checks. Dense Qwen3.5 has no
    /// architecture check here: the import plan rejects what it cannot read.
    pub(crate) fn check_main_header(self, header: &GgufFile, path: &Path) -> Result<()> {
        // A later split part has no general.architecture; refuse it as a part first, as Splash's
        // GgufFile does before any architecture read.
        super::gguf_source::reject_split(header, path)?;
        let (ok, message) = match self {
            Self::Qwen3 => (
                is_qwen3_dense_main_gguf(header),
                "Qwen3 load requires a plain dense 'qwen3' text GGUF; a Qwen3.5 hybrid, MoE, \
                 projector, draft, or another architecture cannot be loaded through this family",
            ),
            Self::Qwen35 => (true, ""),
            Self::Qwen35Moe => (
                is_qwen35_moe_main_gguf(&header.metadata),
                "Qwen3.5 MoE load requires a sparse 'qwen35moe' text GGUF; a dense qwen35, \
                 projector, draft or another architecture cannot be loaded through this family",
            ),
            Self::Qwen3Moe => (
                is_qwen3_moe_main_gguf(&header.metadata),
                "Qwen3-MoE load requires a sparse 'qwen3moe' text GGUF; another architecture \
                 cannot be loaded through this family",
            ),
            Self::Clef => (
                is_clef_main_gguf(&header.metadata),
                "CLEF load requires a decision-model GGUF (general.architecture=clef); a plain \
                 backbone, projector, or another architecture cannot be loaded through this family",
            ),
            Self::Gemma4 => (
                is_gemma4_main_gguf(&header.metadata),
                "Gemma4Model.load requires a Gemma4 text GGUF, not a media projector or another architecture",
            ),
            Self::MuseGlimmer => (
                is_muse_glimmer_main_gguf(&header.metadata),
                "MuseGlimmerModel.load requires a Muse-Glimmer text GGUF, not a projector, draft or another architecture",
            ),
            Self::Inkling2 => (
                is_inkling2_main_gguf(&header.metadata),
                "Inkling2Model.load requires an Inkling2 text GGUF (general.architecture=inkling2 or inkling2_loop), not a vision projector, DSpark drafter, or another architecture",
            ),
        };
        if ok {
            match self {
                Self::Qwen3 => {
                    validate_qwen3_dense_block_count(&header.metadata)?;
                }
                Self::Qwen3Moe => {
                    validate_qwen3_moe_block_counts(&header.metadata)?;
                }
                _ => {}
            }
            Ok(())
        } else {
            Err(Error::from_reason(message))
        }
    }

    fn layout(self) -> &'static str {
        match self {
            Self::Qwen3 => "qwen3-v1",
            Self::Qwen35 => "tiled",
            // A distinct string keeps the sparse family's cache key from
            // aliasing the dense one on the same source filename.
            Self::Qwen35Moe => "tiled-moe-v2-source-operands-v1",
            Self::Qwen3Moe => "qwen3-moe-v1",
            // CLEF shares the dense Qwen3.5 tiled GDN layout; the tag keeps
            // its head-bearing staging output from aliasing a plain qwen35
            // conversion of a (hypothetical) same-named file.
            Self::Clef => "clef-v1",
            Self::Gemma4 => "gemma4-text-dtype-v2",
            Self::MuseGlimmer => "muse-glimmer-packed-v1",
            Self::Inkling2 => "inkling2-v1",
        }
    }

    /// Files a published asset-only entry must contain for a hit.
    fn required_asset_files(self) -> &'static [&'static str] {
        match self {
            Self::Clef => &[
                "config.json",
                "joint_head_config.json",
                "tokenizer.json",
                GGUF_SOURCE_FILE,
            ],
            Self::Qwen3
            | Self::Qwen35
            | Self::Qwen35Moe
            | Self::Qwen3Moe
            | Self::Gemma4
            | Self::MuseGlimmer
            | Self::Inkling2 => &["config.json", GGUF_SOURCE_FILE],
        }
    }
}

/// True when `gguf` describes a dense-float, non-DeepStack, unsplit Qwen3-VL /
/// Qwen3.5 / Qwen3.8 vision projector GGUF (`mmproj-*.gguf` exported by
/// `convert_hf_to_gguf.py --mmproj`).
pub(crate) fn is_qwen3vl_mmproj_gguf(gguf: &GgufFile, expected_dim: Option<u64>) -> bool {
    let metadata = &gguf.metadata;
    if metadata
        .get("general.architecture")
        .and_then(GgufMetaValue::as_str)
        != Some("clip")
        || !matches!(
            metadata.get("clip.has_vision_encoder"),
            Some(GgufMetaValue::Bool(true))
        )
        || metadata
            .get("clip.projector_type")
            .and_then(GgufMetaValue::as_str)
            != Some("qwen3vl_merger")
    {
        return false;
    }
    if metadata
        .get("split.count")
        .and_then(GgufMetaValue::as_u32)
        .is_some_and(|count| count != 1)
        || metadata
            .get("split.no")
            .and_then(GgufMetaValue::as_u32)
            .is_some_and(|no| no != 0)
    {
        return false;
    }
    if let Some(expected_dim) = expected_dim {
        match metadata
            .get("clip.vision.projection_dim")
            .and_then(GgufMetaValue::as_u64)
        {
            Some(proj_dim) if proj_dim == expected_dim => {}
            _ => return false,
        }
    }
    if let Some(deepstack) = metadata.get("clip.vision.is_deepstack_layers") {
        match deepstack.as_bool_array() {
            Some(flags) if flags.iter().all(|&flag| !flag) => {}
            _ => return false,
        }
    }
    gguf.tensors.iter().all(|tensor| {
        matches!(
            tensor.tensor_type,
            GgufTensorType::F32 | GgufTensorType::F16 | GgufTensorType::BF16
        )
    })
}

/// Discover a matching Qwen3-VL `mmproj-*.gguf` vision projector inside `dir`,
/// validating payload tensor bounds (`check_tensor_bounds`) and an extra
/// caller-provided predicate BEFORE ranking dtype tiers.
///
/// Unreadable, truncated, quantized, split, DeepStack, mismatched-`projection_dim`,
/// or validator-rejected optional candidates are skipped with a warning so a
/// corrupt higher-tier file never blocks a valid fallback or text-only load.
/// Among valid candidates, prefers `BF16 > F16 > F32` by filename tier, and
/// fails closed on same-tier ties.
pub(crate) fn discover_qwen3vl_mmproj_in_dir_with<F>(
    dir: &Path,
    expected_dim: Option<u64>,
    label: &str,
    mut validate: F,
) -> Result<Option<(PathBuf, GgufFile)>>
where
    F: FnMut(&Path, &GgufFile) -> Result<()>,
{
    let mut candidates: Vec<(PathBuf, PathBuf, GgufFile)> = Vec::new();
    for entry in fs::read_dir(dir)? {
        let path = entry?.path();
        let name = path.file_name().unwrap_or_default().to_string_lossy();
        let lower = name.to_ascii_lowercase();
        if path.is_file() && lower.starts_with("mmproj-") && lower.ends_with(".gguf") {
            let canonical = match path.canonicalize() {
                Ok(p) => p,
                Err(error) => {
                    warn!(
                        "{label}: ignoring unreadable mmproj candidate '{}': {error}",
                        path.display()
                    );
                    continue;
                }
            };
            let file_len = match fs::metadata(&canonical) {
                Ok(meta) => meta.len(),
                Err(error) => {
                    warn!(
                        "{label}: ignoring unreadable mmproj candidate '{}': {error}",
                        path.display()
                    );
                    continue;
                }
            };
            match parse_gguf(&canonical) {
                Ok(parsed) => {
                    if !is_qwen3vl_mmproj_gguf(&parsed, expected_dim) {
                        continue;
                    }
                    if let Err(error) =
                        super::gguf_source::check_tensor_bounds(&parsed, file_len, &canonical)
                    {
                        warn!(
                            "{label}: ignoring truncated optional mmproj candidate '{}': {error}",
                            path.display()
                        );
                        continue;
                    }
                    if let Err(error) = validate(&canonical, &parsed) {
                        warn!(
                            "{label}: ignoring invalid optional mmproj candidate '{}': {error}",
                            path.display()
                        );
                        continue;
                    }
                    candidates.push((canonical, path, parsed));
                }
                Err(error) => {
                    warn!(
                        "{label}: ignoring unreadable mmproj candidate '{}': {error}",
                        path.display()
                    );
                }
            }
        }
    }
    candidates.sort_by(|a, b| {
        a.0.cmp(&b.0)
            .then_with(|| mmproj_dtype_tier(&a.1).cmp(&mmproj_dtype_tier(&b.1)))
            .then_with(|| a.1.cmp(&b.1))
    });
    candidates.dedup_by(|a, b| a.0 == b.0);
    match candidates.len() {
        0 => Ok(None),
        1 => Ok(candidates
            .pop()
            .map(|(canonical, _, parsed)| (canonical, parsed))),
        _ => {
            let best = candidates
                .iter()
                .map(|(_, logical, _)| mmproj_dtype_tier(logical))
                .min()
                .unwrap_or(u8::MAX);
            let mut narrowed: Vec<(PathBuf, PathBuf, GgufFile)> = candidates
                .into_iter()
                .filter(|(_, logical, _)| mmproj_dtype_tier(logical) == best)
                .collect();
            if narrowed.len() > 1 {
                let names: Vec<String> = narrowed
                    .iter()
                    .map(|(_, logical, _)| {
                        logical
                            .file_name()
                            .unwrap_or_default()
                            .to_string_lossy()
                            .into_owned()
                    })
                    .collect();
                return Err(Error::from_reason(format!(
                    "Ambiguous {label} mmproj companions in '{}' (multiple projectors at the same dtype tier: {})",
                    dir.display(),
                    names.join(", ")
                )));
            }
            Ok(narrowed
                .pop()
                .map(|(canonical, _, parsed)| (canonical, parsed)))
        }
    }
}

/// Discover a matching Qwen3-VL `mmproj-*.gguf` vision projector inside `dir`.
///
/// Unreadable, truncated, quantized, split, DeepStack, or mismatched-`projection_dim`
/// candidates are ignored. Among valid candidates, prefers `BF16 > F16 > F32`
/// by filename tier, and fails closed on same-tier ties.
pub(crate) fn discover_qwen3vl_mmproj_in_dir(
    dir: &Path,
    expected_dim: Option<u64>,
    label: &str,
) -> Result<Option<PathBuf>> {
    Ok(
        discover_qwen3vl_mmproj_in_dir_with(dir, expected_dim, label, |_, _| Ok(()))?
            .map(|(path, _)| path),
    )
}

/// Opportunistically pick a Qwen3.5 `mmproj-*.gguf` sitting beside `input`.
/// Prism-Hadamard sources remain text-only, mismatched projector widths are
/// ignored, ambiguous ties at the same dtype tier fail closed, and plain
/// text-only directories degrade cleanly to `None`.
fn qwen35_native_mmproj(input: &Path) -> Result<Option<PathBuf>> {
    let main_gguf = parse_gguf(input)?;
    if prism_hadamard_config(&main_gguf)?.is_some() {
        return Ok(None);
    }
    let backbone_embedding_length = main_gguf
        .metadata
        .get("qwen35.embedding_length")
        .and_then(|value| value.as_u64());
    let parent = input.parent().unwrap_or(Path::new("."));
    discover_qwen3vl_mmproj_in_dir(parent, backbone_embedding_length, "Qwen3.5")
}

/// Family checks that run before any cache work: the main GGUF's architecture,
/// required sibling assets, and the companion pick (Gemma4 media projector,
/// Muse-Glimmer DFlash draft, Qwen3.5 mmproj, Inkling2 vision projector).
/// Returns the canonical main parts: every part of a split qwen35 / qwen35moe
/// GGUF, one file otherwise.
pub(crate) fn native_gguf_preflight(
    input: &Path,
    family: NativeGgufFamily,
) -> Result<(Vec<PathBuf>, Option<PathBuf>)> {
    use super::gguf_source::{merge_split_headers, resolve_main_parts};
    match family {
        NativeGgufFamily::Qwen35 => {
            let parts = resolve_main_parts(input)?;
            let mmproj = qwen35_native_mmproj(&parts[0])?;
            Ok((parts, mmproj))
        }
        NativeGgufFamily::Qwen3 | NativeGgufFamily::Qwen35Moe | NativeGgufFamily::Qwen3Moe => {
            let parts = resolve_main_parts(input)?;
            let headers = parts.iter().map(parse_gguf).collect::<Result<Vec<_>>>()?;
            let merged = merge_split_headers(
                &parts
                    .iter()
                    .map(PathBuf::as_path)
                    .zip(&headers)
                    .collect::<Vec<_>>(),
            )?;
            family.check_main_header(&merged, &parts[0])?;
            Ok((parts, None))
        }
        NativeGgufFamily::Clef => {
            let input = input.canonicalize()?;
            family.check_main_header(&parse_gguf(&input)?, &input)?;
            Ok((vec![input], None))
        }
        NativeGgufFamily::Gemma4 => {
            gemma4_native_preflight(input).map(|(main, companion)| (vec![main], companion))
        }
        NativeGgufFamily::MuseGlimmer => {
            muse_glimmer_native_preflight(input).map(|(main, companion)| (vec![main], companion))
        }
        NativeGgufFamily::Inkling2 => inkling2_native_preflight(input),
    }
}

/// The identity a cache key and marker record for the main parts: the part's
/// own for one file, else sha256 over each part's identity and a newline.
fn parts_identity_digest(parts: &[super::gguf_source::GgufFileIdentity]) -> String {
    match parts {
        [one] => one.source_identity.clone(),
        parts => {
            let mut hasher = Sha256::new();
            for part in parts {
                hasher.update(part.source_identity.as_bytes());
                hasher.update(b"\n");
            }
            hasher
                .finalize()
                .iter()
                .map(|byte| format!("{byte:02x}"))
                .collect()
        }
    }
}

/// Prepare the asset-only entry for a GGUF load: `config.json` (t64 marks,
/// layout tags, quant block), tokenizer, templates, `joint_head_config.json`
/// and `gguf-source.json` — no weights. The headers are parsed once here and
/// travel with the plans and identities to the loader.
pub(crate) async fn prepare_gguf_assets(
    input: &Path,
    family: NativeGgufFamily,
) -> Result<crate::engine::checkpoint_source::GgufCheckpoint> {
    let root = native_gguf_cache_root()?;
    prepare_gguf_assets_in(input, family, &root).await
}

pub(crate) async fn prepare_gguf_assets_in(
    input: &Path,
    family: NativeGgufFamily,
    cache_root: &Path,
) -> Result<crate::engine::checkpoint_source::GgufCheckpoint> {
    use crate::engine::checkpoint_source::{
        GgufCheckpoint, native_import_plans, open_gguf_main, open_gguf_source,
        write_gguf_source_json,
    };

    let (parts, companion) = native_gguf_preflight(input, family)?;
    let cache_root = initialize_native_gguf_cache_root(cache_root).map_err(|error| {
        Error::from_reason(format!(
            "Failed to create native GGUF cache root '{}': {error}",
            cache_root.display()
        ))
    })?;
    let cache_root = cache_root.as_path();
    let main = open_gguf_main(&parts)?;
    let mut companion = match companion.as_deref().map(open_gguf_source).transpose() {
        Ok(c) => c,
        Err(err) if family == NativeGgufFamily::Inkling2 => {
            warn!(
                "Inkling2: failed to open optional vision projector companion ({err}); continuing in text-only mode"
            );
            None
        }
        Err(err) => return Err(err),
    };
    let input_path = main.path().to_path_buf();
    let part_paths: Vec<PathBuf> = main.parts.iter().map(|(path, _, _)| path.clone()).collect();
    let part_identities: Vec<String> = main
        .parts
        .iter()
        .map(|(_, _, identity)| identity.source_identity.clone())
        .collect();
    let source_identity_digest = parts_identity_digest(&main.identities());

    let prism_contract = if family == NativeGgufFamily::Qwen35 {
        prism_hadamard_config(&main.header)?
    } else {
        None
    };
    if prism_contract.is_some() && companion.is_some() {
        return Err(Error::from_reason(
            "prism.hadamard sources are text-only and cannot be paired with a companion GGUF",
        ));
    }
    let parent = input_path.parent().unwrap_or(Path::new("."));
    let asset_digest = qwen35_native_asset_digest(parent)?;
    let (opts, main_plan, companion_plan) = match native_import_plans(
        family,
        (main.path(), &main.header),
        companion
            .as_ref()
            .map(|(path, header, _)| (path.as_path(), &**header)),
    ) {
        Ok(plans) => plans,
        Err(err) if family == NativeGgufFamily::Inkling2 && companion.is_some() => {
            warn!(
                "Inkling2: optional vision projector planning failed ({err}); retrying in text-only mode"
            );
            companion = None;
            native_import_plans(family, (main.path(), &main.header), None)?
        }
        Err(err) => return Err(err),
    };
    if companion_plan.is_none() {
        companion = None;
    }
    let companion_path = companion.as_ref().map(|(path, _, _)| path.clone());
    let companion_digest = companion
        .as_ref()
        .map(|(_, _, identity)| identity.source_identity.clone())
        .unwrap_or_else(|| "none".to_string());
    let sources_unchanged = || -> Result<bool> {
        let stat = |path: &Path| {
            fs::metadata(path).map_err(|error| {
                Error::from_reason(format!(
                    "Failed to restat GGUF path '{}': {error}",
                    path.display()
                ))
            })
        };
        let mut same = true;
        for (path, identity) in part_paths.iter().zip(&part_identities) {
            same &= source_file_identity_digest(path, &stat(path)?) == *identity;
        }
        Ok(same
            && match &companion_path {
                Some(path) => source_file_identity_digest(path, &stat(path)?) == companion_digest,
                None => true,
            })
    };
    #[cfg(test)]
    run_native_gguf_post_plan_test_hook(&input_path);
    if qwen35_native_asset_digest(parent)? != asset_digest {
        return Err(Error::from_reason(
            "GGUF sibling config/tokenizer assets changed during native import planning; retry \
             the load",
        ));
    }

    let mut size = 0u64;
    let mut modified = 0u128;
    for (path, identity) in part_paths.iter().zip(&part_identities) {
        let metadata = fs::metadata(path).map_err(|error| {
            Error::from_reason(format!(
                "Failed to stat GGUF path '{}': {error}",
                path.display()
            ))
        })?;
        if source_file_identity_digest(path, &metadata) != *identity {
            return Err(Error::from_reason(
                "GGUF source changed during native preparation; retry the load",
            ));
        }
        size = size.saturating_add(metadata.len());
        modified = modified.max(
            metadata
                .modified()
                .ok()
                .and_then(|time| time.duration_since(std::time::UNIX_EPOCH).ok())
                .map(|duration| duration.as_nanos())
                .unwrap_or(0),
        );
    }
    let stem = input_path
        .file_stem()
        .and_then(|value| value.to_str())
        .unwrap_or("model")
        .chars()
        .map(|ch| {
            if ch.is_ascii_alphanumeric() || matches!(ch, '-' | '_') {
                ch
            } else {
                '_'
            }
        })
        .take(32)
        .collect::<String>();
    let layout = family.layout();
    let cache_dtype = if prism_contract.is_some() {
        "source"
    } else {
        "bf16"
    };
    let preparation_digest = if let Some(contract) = &prism_contract {
        let contract_json = serde_json::to_string(contract).map_err(|e| {
            Error::from_reason(format!("Failed to serialize prism.hadamard contract: {e}"))
        })?;
        Sha256::digest(format!(
            "{asset_digest}:{layout}:prism-hadamard:{contract_json}"
        ))
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect()
    } else if family == NativeGgufFamily::Qwen35 {
        asset_digest.clone()
    } else {
        Sha256::digest(format!("{asset_digest}:{layout}:{companion_digest}"))
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect::<String>()
    };
    let cache_key = format!(
        "{stem}-{size}-{modified}-v{NATIVE_GGUF_ASSETS_FORMAT}-{source_identity_digest}-{preparation_digest}",
    );
    let output_dir = cache_root.join(&cache_key);
    let entry_is_current = |dir: &Path| {
        native_gguf_entry_is_current(
            dir,
            NATIVE_GGUF_ASSETS_FORMAT,
            &source_identity_digest,
            &asset_digest,
            cache_dtype,
            family.required_asset_files(),
        )
    };
    let checkpoint = |asset_dir: PathBuf| GgufCheckpoint {
        asset_dir,
        main: main.clone(),
        companion: companion.clone(),
        plans: (main_plan.clone(), companion_plan.clone()),
        opts: opts.clone(),
        leased: true,
    };

    run_native_gguf_sweep(cache_root, &cache_key).await;

    // Shared-lease hit before the exclusive lock: lease and recheck a verified
    // hit without blocking other processes for the model's lifetime.
    if entry_is_current(&output_dir)
        && native_gguf_lease_in_use(cache_root, &output_dir, Some(&cache_key))
    {
        if entry_is_current(&output_dir) {
            native_gguf_stamp_mtime(&output_dir.join(".complete"));
            return Ok(checkpoint(output_dir));
        }
        native_gguf_unlease_in_use(&output_dir);
    }

    let _process_lock = qwen35_native_prepare_mutex().lock().await;
    let lock_path = cache_root.join(format!(".{cache_key}.lock"));
    let lock_path_for_thread = lock_path.clone();
    let _file_lock =
        tokio::task::spawn_blocking(move || Qwen35NativeCacheLock::acquire(&lock_path_for_thread))
            .await
            .map_err(|error| {
                Error::from_reason(format!(
                    "Native GGUF cache lock task failed for '{}': {error}",
                    lock_path.display()
                ))
            })?
            .map_err(|error| {
                Error::from_reason(format!(
                    "Failed to lock native GGUF cache '{}': {error}",
                    lock_path.display()
                ))
            })?;
    if qwen35_native_asset_digest(parent)? != asset_digest {
        return Err(Error::from_reason(
            "GGUF sibling config/tokenizer assets changed while acquiring the native GGUF \
             cache lock; retry the load",
        ));
    }
    if !sources_unchanged()? {
        return Err(Error::from_reason(
            "GGUF source changed while acquiring the native cache lock; retry the load",
        ));
    }
    if entry_is_current(&output_dir) {
        if !native_gguf_lease_in_use_retry(cache_root, &output_dir, &cache_key) {
            return Err(Error::from_reason(format!(
                "Failed to lease native GGUF cache '{}' for the loaded model; retry the load",
                output_dir.display()
            )));
        }
        native_gguf_stamp_mtime(&output_dir.join(".complete"));
        return Ok(checkpoint(output_dir));
    }

    // Keeps a concurrent same-process sweep off the staging dir until the
    // lease below registers it.
    let in_flight = InFlightPrepare::arm(cache_key.clone());
    let staging_dir = cache_root.join(format!(
        ".{cache_key}.staging-{}-{}",
        std::process::id(),
        uuid::Uuid::new_v4().simple()
    ));
    let staged = (|| -> Result<()> {
        fs::create_dir(&staging_dir).map_err(|error| {
            Error::from_reason(format!(
                "Failed to create native GGUF staging '{}': {error}",
                staging_dir.display()
            ))
        })?;
        super::gguf_plan::write_gguf_assets(
            &main_plan,
            companion_plan
                .as_ref()
                .zip(companion.as_ref())
                .map(|(plan, (_, header, _))| (plan, &**header)),
            &main.header,
            &staging_dir,
        )?;
        write_gguf_source_json(
            &staging_dir,
            &main.identities(),
            companion.as_ref().map(|(_, _, identity)| identity),
        )?;
        if qwen35_native_asset_digest(parent)? != asset_digest {
            return Err(Error::from_reason(
                "GGUF sibling config/tokenizer assets changed during native GGUF preparation; \
                 discarded the staged assets, retry the load",
            ));
        }
        if !sources_unchanged()? {
            return Err(Error::from_reason(
                "GGUF source changed during native preparation; discarded the staged assets, \
                 retry the load",
            ));
        }
        fs::write(
            staging_dir.join(".complete"),
            native_gguf_marker_text(
                NATIVE_GGUF_ASSETS_FORMAT,
                &part_paths,
                &source_identity_digest,
                size,
                modified,
                &asset_digest,
                layout,
                companion_path.as_deref(),
                &companion_digest,
                cache_dtype,
            ),
        )
        .map_err(|error| {
            Error::from_reason(format!(
                "Failed to finalize native GGUF cache '{}': {error}",
                output_dir.display()
            ))
        })
    })();
    if let Err(error) = staged {
        fs::remove_dir_all(&staging_dir).ok();
        return Err(error);
    }

    // An existing output_dir a loaded model still leases is kept and this load
    // runs from staging (registry lease only).
    let prepared_dir = {
        let output_guard = output_dir
            .exists()
            .then(|| native_gguf_output_delete_guard(cache_root, &output_dir))
            .flatten();
        let prepared_dir = if output_dir.exists() && output_guard.is_none() {
            staging_dir.clone()
        } else {
            if output_dir.exists() {
                fs::remove_dir_all(&output_dir).map_err(|error| {
                    fs::remove_dir_all(&staging_dir).ok();
                    Error::from_reason(format!(
                        "Failed to remove incomplete native GGUF cache '{}': {error}",
                        output_dir.display()
                    ))
                })?;
            }
            fs::rename(&staging_dir, &output_dir).map_err(|error| {
                fs::remove_dir_all(&staging_dir).ok();
                Error::from_reason(format!(
                    "Failed to publish native GGUF cache '{}' atomically: {error}",
                    output_dir.display()
                ))
            })?;
            output_dir.clone()
        };
        drop(output_guard);
        prepared_dir
    };

    // Lease before the post-publish sweep, which deletes unleased same-pid
    // staging dirs.
    let provisional_lease = if prepared_dir == output_dir {
        if !native_gguf_lease_in_use_retry(cache_root, &prepared_dir, &cache_key) {
            return Err(Error::from_reason(format!(
                "Failed to lease native GGUF cache '{}' for the loaded model; retry the load",
                prepared_dir.display()
            )));
        }
        PreparedDirLease::armed(prepared_dir.clone())
    } else {
        native_gguf_lease_in_use(cache_root, &prepared_dir, None);
        PreparedDirLease::armed(prepared_dir.clone())
    };
    in_flight.disarm();

    #[cfg(all(test, unix))]
    {
        let armed_pause = {
            let mut pause = POST_LEASE_SWEEP_PAUSE
                .lock()
                .unwrap_or_else(|poison| poison.into_inner());
            if pause
                .as_ref()
                .is_some_and(|(root, _)| *root == cache_root.to_path_buf())
            {
                pause.take()
            } else {
                None
            }
        };
        if let Some((_, at_pause)) = armed_pause {
            let _ = at_pause.send(());
            tokio::time::sleep(std::time::Duration::from_secs(60)).await;
        }
    }

    run_native_gguf_sweep(cache_root, &cache_key).await;
    provisional_lease.disarm();
    Ok(checkpoint(prepared_dir))
}

/// A sweep failure or panic never fails a load.
async fn run_native_gguf_sweep(cache_root: &Path, cache_key: &str) {
    let sweep_root = cache_root.to_path_buf();
    let sweep_key = cache_key.to_string();
    let swept = tokio::task::spawn_blocking(move || {
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            sweep_native_gguf_cache(&sweep_root, &sweep_key);
        }))
    })
    .await;
    match swept {
        Ok(Ok(())) => {}
        Ok(Err(_)) => debug!("native GGUF cache sweep panicked; continuing the load"),
        Err(error) => debug!("native GGUF cache sweep task failed: {error}"),
    }
}

/// The `.complete` record the sweep re-derives staleness from. Raw display
/// lines come last and are omitted when the OS bytes hold a newline, so a
/// path cannot forge an earlier field line.
#[allow(clippy::too_many_arguments)]
fn native_gguf_marker_text(
    format: u32,
    parts: &[PathBuf],
    source_identity_digest: &str,
    size: u64,
    modified_ns: u128,
    asset_digest: &str,
    layout: &str,
    companion: Option<&Path>,
    companion_digest: &str,
    dtype: &str,
) -> String {
    let source = parts[0].as_path();
    let source_hex = native_gguf_hex_encode(&native_gguf_os_bytes(source));
    let part_lines: String = parts[1..]
        .iter()
        .map(|part| {
            format!(
                "part_hex={}\n",
                native_gguf_hex_encode(&native_gguf_os_bytes(part))
            )
        })
        .collect();
    let companion_hex = companion
        .map(|path| native_gguf_hex_encode(&native_gguf_os_bytes(path)))
        .unwrap_or_else(|| "none".to_string());
    let source_line = if native_gguf_os_bytes(source).contains(&b'\n') {
        String::new()
    } else {
        format!("source={}\n", source.display())
    };
    let companion_line = match companion {
        Some(path) if !native_gguf_os_bytes(path).contains(&b'\n') => {
            format!("companion={}\n", path.display())
        }
        Some(_) => String::new(),
        None => "companion=none\n".to_string(),
    };
    format!(
        "format={format}\nsource_hex={source_hex}\n{part_lines}source_identity_sha256={source_identity_digest}\nsize={size}\nmodified_ns={modified_ns}\nassets_sha256={asset_digest}\nlayout={layout}\ncompanion_hex={companion_hex}\ncompanion_sha256={companion_digest}\ndtype={dtype}\n{source_line}{companion_line}"
    )
}

// ── Tests ───────────────────────────────────────────────────────────────────

/// Serialize sweep and sidecar tests whose try-lock and skip outcomes are
/// timing-dependent. Shared with `models::qwen4_exp::gguf` sidecar tests.
#[cfg(any(test, feature = "test-hooks"))]
pub fn sweep_env_lock() -> &'static std::sync::Mutex<()> {
    static LOCK: std::sync::OnceLock<std::sync::Mutex<()>> = std::sync::OnceLock::new();
    LOCK.get_or_init(|| std::sync::Mutex::new(()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support::sweep_until_removed;
    use crate::utils::gguf_kquant::{QK_K, q2k_code, repack_kquant};
    use crate::utils::gguf_test_fixtures::{
        build_minimal_gguf, build_qwen35_moe_fixture, complete_muse_glimmer_dflash_metadata,
        gemma_native_fixture, gemma4v_mmproj_fixture, muse_glimmer_dflash_metadata,
        muse_native_draft_fixture, muse_native_fixture, write_import_fixture,
    };

    async fn prepare_asset_dir_for_test(
        input: &Path,
        family: NativeGgufFamily,
        root: &Path,
    ) -> Result<PathBuf> {
        Ok(prepare_gguf_assets_in(input, family, root).await?.asset_dir)
    }

    async fn prepare_qwen35_asset_dir_for_test(input: &Path, root: &Path) -> Result<PathBuf> {
        prepare_asset_dir_for_test(input, NativeGgufFamily::Qwen35, root).await
    }

    async fn prepare_qwen35_moe_asset_dir_for_test(input: &Path, root: &Path) -> Result<PathBuf> {
        prepare_asset_dir_for_test(input, NativeGgufFamily::Qwen35Moe, root).await
    }

    async fn prepare_gemma4_asset_dir_for_test(input: &Path, root: &Path) -> Result<PathBuf> {
        prepare_asset_dir_for_test(input, NativeGgufFamily::Gemma4, root).await
    }

    async fn prepare_muse_glimmer_asset_dir_for_test(input: &Path, root: &Path) -> Result<PathBuf> {
        prepare_asset_dir_for_test(input, NativeGgufFamily::MuseGlimmer, root).await
    }

    struct GemmaNativeTestDir(PathBuf);

    impl GemmaNativeTestDir {
        fn new() -> Self {
            let path =
                std::env::temp_dir().join(format!("mlx-gemma-native-{}", uuid::Uuid::new_v4()));
            fs::create_dir_all(&path).unwrap();
            Self(path)
        }
        fn path(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for GemmaNativeTestDir {
        fn drop(&mut self) {
            fs::remove_dir_all(&self.0).ok();
        }
    }

    #[test]
    fn muse_native_directory_resolution_requires_an_exact_variant_and_preserves_safetensors() {
        let root = GemmaNativeTestDir::new();
        let input = muse_native_fixture(root.path());
        muse_native_draft_fixture(&root.path().join("dflash-kquant.gguf"));
        fs::write(
            root.path().join("mmproj.gguf"),
            build_minimal_gguf(
                &[("general.architecture", GgufMetaValue::String("clip".into()))],
                &[],
            ),
        )
        .unwrap();
        assert_eq!(
            resolve_muse_glimmer_gguf_source(root.path()).unwrap(),
            Some(input.clone())
        );
        let second = root.path().join("muse-Q4_K_XL.gguf");
        fs::copy(&input, &second).unwrap();
        assert!(
            resolve_muse_glimmer_gguf_source(root.path())
                .unwrap_err()
                .reason
                .contains("Multiple Muse-Glimmer")
        );
        assert_eq!(
            resolve_muse_glimmer_gguf_source(&second).unwrap(),
            Some(second)
        );
        for name in [
            "model.safetensors",
            "weights.safetensors",
            "model-00001-of-00002.safetensors",
            "model.safetensors-00001-of-00002.safetensors",
        ] {
            let primary = root.path().join(name);
            fs::write(&primary, []).unwrap();
            assert!(
                resolve_muse_glimmer_gguf_source(root.path())
                    .unwrap()
                    .is_none(),
                "{name} must take precedence over retained GGUF variants"
            );
            assert_eq!(
                resolve_muse_glimmer_gguf_source(&input).unwrap(),
                Some(input.clone())
            );
            fs::remove_file(primary).unwrap();
        }
    }

    #[test]
    fn muse_native_draft_selection_handles_aliases_and_rejects_ambiguity() {
        let root = GemmaNativeTestDir::new();
        let input = muse_native_fixture(root.path());
        assert!(muse_glimmer_native_draft(&input).unwrap().is_none());
        let first = root.path().join("dflash-first.gguf");
        muse_native_draft_fixture(&first);
        assert_eq!(
            muse_glimmer_native_draft(&input).unwrap(),
            Some(first.canonicalize().unwrap())
        );
        fs::copy(&first, root.path().join("dflash-second.gguf")).unwrap();
        assert!(
            muse_glimmer_native_draft(&input)
                .unwrap_err()
                .reason
                .contains("Ambiguous")
        );
        let shared = root.path().join("dflash-kquant.gguf");
        fs::copy(&first, &shared).unwrap();
        assert_eq!(
            muse_glimmer_native_draft(&input).unwrap(),
            Some(shared.canonicalize().unwrap())
        );
        let exact = root.path().join("dflash-muse-Q4_K_M.gguf");
        fs::copy(&first, &exact).unwrap();
        assert_eq!(
            muse_glimmer_native_draft(&input).unwrap(),
            Some(exact.canonicalize().unwrap())
        );
        fs::copy(&input, &exact).unwrap();
        assert!(
            muse_glimmer_native_draft(&input)
                .unwrap_err()
                .reason
                .contains("not a DFlash")
        );
    }

    #[tokio::test]
    async fn muse_native_preparation_preserves_packed_weights_and_tracks_draft_lifecycle() {
        let root = GemmaNativeTestDir::new();
        let source = root.path().join("source");
        let input = muse_native_fixture(&source);
        let source_config = fs::read(source.join("config.json")).unwrap();
        let cache = root.path().join("cache");
        let plain_ckpt = prepare_gguf_assets_in(&input, NativeGgufFamily::MuseGlimmer, &cache)
            .await
            .unwrap();
        let plain = plain_ckpt.asset_dir.clone();
        let preload =
            crate::utils::gguf_import::GgufPreload::load(&plain_ckpt.preload_input(false)).unwrap();
        let params = preload.main;
        let prefix = "model.language_model.layers.0.mlp.up_proj";
        assert_eq!(
            params[&format!("{prefix}.weight")].dtype().unwrap(),
            DType::Uint32
        );
        assert_eq!(
            params[&format!("{prefix}.scales")].dtype().unwrap(),
            DType::Uint8
        );
        assert_eq!(
            params["model.language_model.layers.0.input_layernorm.weight"]
                .dtype()
                .unwrap(),
            DType::BFloat16
        );
        let config: serde_json::Value =
            serde_json::from_slice(&fs::read(plain.join("config.json")).unwrap()).unwrap();
        assert_eq!(config["quantization"]["mode"], "q4k");
        assert_eq!(config["muse_glimmer_gguf_rope_layout"], "interleaved");
        assert!(plain_ckpt.companion.is_none());
        assert_eq!(
            prepare_muse_glimmer_asset_dir_for_test(&input, &cache)
                .await
                .unwrap(),
            plain
        );

        let draft = source.join("dflash-kquant.gguf");
        muse_native_draft_fixture(&draft);
        let with_draft_ckpt = prepare_gguf_assets_in(&input, NativeGgufFamily::MuseGlimmer, &cache)
            .await
            .unwrap();
        let with_draft = with_draft_ckpt.asset_dir.clone();
        assert_ne!(with_draft, plain);
        let draft_preload =
            crate::utils::gguf_import::GgufPreload::load(&with_draft_ckpt.preload_input(true))
                .unwrap();
        assert!(!draft_preload.companion.is_empty());
        let config: serde_json::Value =
            serde_json::from_slice(&fs::read(with_draft.join("config.json")).unwrap()).unwrap();
        assert_eq!(config["dflash_config"]["num_hidden_layers"], 1);
        fs::remove_file(with_draft.join("gguf-source.json")).unwrap();
        // A still-leased entry is a load output: damaging it does not make
        // it replaceable, so publish falls back to a fresh staged asset dir.
        let refusal_ckpt = prepare_gguf_assets_in(&input, NativeGgufFamily::MuseGlimmer, &cache)
            .await
            .unwrap();
        let refusal = refusal_ckpt.asset_dir.clone();
        assert_ne!(refusal, with_draft);
        assert!(refusal_ckpt.companion.is_some());
        assert!(refusal.join("gguf-source.json").is_file());
        // The staging load output is leased like a published dir; release
        // this attempt's references so the test leaves nothing pinned.
        native_gguf_unlease_in_use(&refusal);
        native_gguf_unlease_in_use(&with_draft);

        // Missing or changed companions never select the previously prepared
        // target-plus-draft cache. Source assets remain untouched throughout.
        fs::write(&draft, fs::read(&draft).unwrap()).unwrap();
        assert_ne!(
            prepare_muse_glimmer_asset_dir_for_test(&input, &cache)
                .await
                .unwrap(),
            with_draft
        );
        fs::remove_file(&draft).unwrap();
        assert_eq!(
            prepare_muse_glimmer_asset_dir_for_test(&input, &cache)
                .await
                .unwrap(),
            plain
        );
        fs::write(source.join("tokenizer.json"), "[]").unwrap();
        assert_ne!(
            prepare_muse_glimmer_asset_dir_for_test(&input, &cache)
                .await
                .unwrap(),
            plain
        );
        assert_eq!(fs::read(source.join("config.json")).unwrap(), source_config);
    }

    #[tokio::test]
    async fn muse_native_preflight_rejects_missing_assets_and_invalid_companions_before_import() {
        let root = GemmaNativeTestDir::new();
        let input = muse_native_fixture(root.path());
        let cache = root.path().join("cache");
        fs::remove_file(root.path().join("tokenizer.json")).unwrap();
        assert!(
            prepare_muse_glimmer_asset_dir_for_test(&input, &cache)
                .await
                .unwrap_err()
                .reason
                .contains("tokenizer.json")
        );
        assert!(!cache.exists());
        fs::write(root.path().join("tokenizer.json"), "{}").unwrap();
        let draft = root.path().join("dflash-kquant.gguf");
        fs::write(
            &draft,
            build_minimal_gguf(
                &[(
                    "general.architecture",
                    GgufMetaValue::String("dflash".into()),
                )],
                &[],
            ),
        )
        .unwrap();
        assert!(
            prepare_muse_glimmer_asset_dir_for_test(&input, &cache)
                .await
                .unwrap_err()
                .reason
                .contains("DFlash")
        );
        assert!(!cache.exists());
        assert!(
            prepare_muse_glimmer_asset_dir_for_test(&draft, &cache)
                .await
                .unwrap_err()
                .reason
                .contains("text GGUF")
        );
    }

    #[test]
    fn gemma_native_directory_resolution_is_unambiguous_and_preserves_safetensors() {
        let root = GemmaNativeTestDir::new();
        let input = gemma_native_fixture(root.path());
        assert_eq!(
            resolve_gemma4_gguf_source(root.path()).unwrap(),
            Some(input.clone())
        );
        assert_eq!(
            resolve_gemma4_gguf_source(&input).unwrap(),
            Some(input.clone())
        );
        let second = root.path().join("another.gguf");
        fs::copy(&input, &second).unwrap();
        assert!(
            resolve_gemma4_gguf_source(root.path())
                .unwrap_err()
                .reason
                .contains("Multiple Gemma4")
        );
        fs::write(root.path().join("model.safetensors"), []).unwrap();
        assert!(resolve_gemma4_gguf_source(root.path()).unwrap().is_none());
        // Explicit GGUF paths remain usable next to an existing conversion.
        assert_eq!(resolve_gemma4_gguf_source(&input).unwrap(), Some(input));
    }

    #[test]
    fn gemma_native_projector_selection_prefers_exact_match_and_rejects_ambiguity() {
        let root = GemmaNativeTestDir::new();
        let input = gemma_native_fixture(root.path());
        let first = root.path().join("mmproj-gemma.gguf");
        assert_eq!(
            gemma4_native_mmproj(&input, Gemma4MmprojKind::UnifiedMedia).unwrap(),
            Some(first.clone())
        );
        fs::copy(&first, root.path().join("mmproj-other.gguf")).unwrap();
        assert!(
            gemma4_native_mmproj(&input, Gemma4MmprojKind::UnifiedMedia)
                .unwrap_err()
                .reason
                .contains("Ambiguous")
        );
        let exact = root.path().join(format!(
            "mmproj-{}",
            input.file_name().unwrap().to_string_lossy()
        ));
        fs::copy(first, &exact).unwrap();
        assert_eq!(
            gemma4_native_mmproj(&input, Gemma4MmprojKind::UnifiedMedia).unwrap(),
            Some(exact)
        );
    }

    #[tokio::test]
    async fn gemma_native_cache_keeps_mixed_packs_and_tracks_media_and_assets() {
        let root = GemmaNativeTestDir::new();
        let source = root.path().join("source");
        let input = gemma_native_fixture(&source);
        let original = fs::read(&input).unwrap();
        let cache = root.path().join("cache");
        let output_ckpt = prepare_gguf_assets_in(&input, NativeGgufFamily::Gemma4, &cache)
            .await
            .unwrap();
        let output = output_ckpt.asset_dir.clone();
        let preload =
            crate::utils::gguf_import::GgufPreload::load(&output_ckpt.preload_input(true)).unwrap();
        let params = preload.main;
        assert_eq!(
            params["model.embed_tokens.weight"].dtype().unwrap(),
            DType::Uint32
        );
        assert_eq!(
            params["model.embed_tokens.scales"].dtype().unwrap(),
            DType::Int8
        );
        assert_eq!(
            params["model.embed_tokens.biases"].dtype().unwrap(),
            DType::Float16
        );
        assert_eq!(params["lm_head.weight"].dtype().unwrap(), DType::Uint32);
        assert!(!params.contains_key("lm_head.biases"));
        let config: serde_json::Value =
            serde_json::from_slice(&fs::read(output.join("config.json")).unwrap()).unwrap();
        assert_eq!(
            config["quantization"]["language_model.model.embed_tokens"]["mode"],
            "q6k"
        );
        assert_eq!(
            config["quantization"]["language_model.model.lm_head"]["symmetric_zero_point"],
            8
        );
        assert!(config.get("qwen35_gguf_gdn_layout").is_none());
        assert_eq!(config["text_config"]["dtype"], "bfloat16");
        let media = preload.companion;
        assert!(media.contains_key("model.embed_vision.embedding_projection.weight"));
        assert_eq!(fs::read(&input).unwrap(), original);
        assert!(!source.join("model.safetensors").exists());
        assert_eq!(
            prepare_gemma4_asset_dir_for_test(&input, &cache)
                .await
                .unwrap(),
            output
        );
        fs::remove_file(output.join("gguf-source.json")).unwrap();
        // A still-leased entry is a load output: publish falls back to fresh
        // staged assets rather than replacing the leased directory.
        let refusal_ckpt = prepare_gguf_assets_in(&input, NativeGgufFamily::Gemma4, &cache)
            .await
            .unwrap();
        let refusal = refusal_ckpt.asset_dir.clone();
        assert_ne!(refusal, output);
        assert!(refusal_ckpt.companion.is_some());
        assert!(refusal.join("gguf-source.json").is_file());
        // The staging load output is leased like a published dir; release
        // this attempt's references so the test leaves nothing pinned.
        native_gguf_unlease_in_use(&refusal);
        native_gguf_unlease_in_use(&output);
        // Same-length media mutation invalidates the cache by source identity.
        let companion = source.join("mmproj-gemma.gguf");
        let mut bytes = fs::read(&companion).unwrap();
        *bytes.last_mut().unwrap() = 1;
        fs::write(&companion, bytes).unwrap();
        let changed = prepare_gemma4_asset_dir_for_test(&input, &cache)
            .await
            .unwrap();
        assert_ne!(changed, output);
        fs::write(source.join("tokenizer.json"), "[]").unwrap();
        assert_ne!(
            prepare_gemma4_asset_dir_for_test(&input, &cache)
                .await
                .unwrap(),
            changed
        );
    }

    #[tokio::test]
    async fn gemma_native_configs_without_unified_media_do_not_require_companion() {
        let root = GemmaNativeTestDir::new();
        for (index, mut config) in [
            // E2B's legacy mel settings must not enable unified audio.
            serde_json::json!({
                "model_type": "gemma4",
                "audio_config": {"model_type": "gemma4_unified_audio", "audio_embed_dim": 1536}
            }),
            serde_json::json!({"model_type": "gemma4", "audio_config": null}),
            // Plain Gemma's SigLIP tower belongs to the main checkpoint.
            serde_json::json!({"model_type": "gemma4", "vision_config": {}}),
            serde_json::json!({"model_type": "gemma4_unified", "audio_config": null}),
            serde_json::json!({"architectures": ["Gemma4UnifiedForConditionalGeneration"]}),
        ]
        .into_iter()
        .enumerate()
        {
            let source = root.path().join(format!("source-{index}"));
            let input = gemma_native_fixture(&source);
            fs::remove_file(source.join("mmproj-gemma.gguf")).unwrap();
            config["text_config"] = serde_json::json!({"num_hidden_layers": 0});
            fs::write(source.join("config.json"), config.to_string()).unwrap();
            let cache = root.path().join(format!("cache-{index}"));
            let output_ckpt = prepare_gguf_assets_in(&input, NativeGgufFamily::Gemma4, &cache)
                .await
                .unwrap_or_else(|error| panic!("config {config}: {error}"));
            let output = output_ckpt.asset_dir.clone();
            assert!(output_ckpt.companion.is_none());
            assert!(output.join("gguf-source.json").is_file());
            assert_eq!(
                prepare_gemma4_asset_dir_for_test(&input, &cache)
                    .await
                    .unwrap(),
                output
            );
        }
    }

    #[tokio::test]
    async fn gemma_native_ignores_unused_projectors_for_plain_and_text_only_unified_configs() {
        let root = GemmaNativeTestDir::new();
        for (index, mut config) in [
            serde_json::json!({"model_type": "gemma4", "audio_config": {"audio_embed_dim": 1536}}),
            serde_json::json!({"model_type": "gemma4_unified"}),
        ]
        .into_iter()
        .enumerate()
        {
            let source = root.path().join(format!("source-{index}"));
            let input = gemma_native_fixture(&source);
            config["text_config"] = serde_json::json!({"num_hidden_layers": 0});
            fs::write(source.join("config.json"), config.to_string()).unwrap();
            let cache = root.path().join(format!("cache-{index}"));

            // Even a valid unused projector must not be loaded or affect the
            // asset identity of the text checkpoint.
            let output_ckpt = prepare_gguf_assets_in(&input, NativeGgufFamily::Gemma4, &cache)
                .await
                .unwrap();
            let output = output_ckpt.asset_dir.clone();
            assert!(output_ckpt.companion.is_none());
            fs::copy(
                source.join("mmproj-gemma.gguf"),
                source.join("mmproj-other.gguf"),
            )
            .unwrap();
            assert_eq!(
                prepare_gemma4_asset_dir_for_test(&input, &cache)
                    .await
                    .unwrap(),
                output
            );

            // Exact-name precedence must not parse an irrelevant file either.
            let exact = source.join(format!(
                "mmproj-{}",
                input.file_name().unwrap().to_string_lossy()
            ));
            fs::write(exact, b"not a GGUF").unwrap();
            assert_eq!(
                prepare_gemma4_asset_dir_for_test(&input, &cache)
                    .await
                    .unwrap(),
                output
            );
            assert!(output_ckpt.companion.is_none());
        }
    }

    /// The `unsloth/gemma-4-26B-A4B-it` config.json shape: a plain `gemma4`
    /// model_type with the SigLIP `vision_config` the gemma4v mmproj fills.
    fn gemma4_siglip_vision_config() -> serde_json::Value {
        serde_json::json!({
            "model_type": "gemma4",
            "image_token_id": 258880,
            "text_config": {"num_hidden_layers": 0},
            "vision_config": {
                "model_type": "gemma4_vision",
                "hidden_size": 1152,
                "num_hidden_layers": 27,
                "num_attention_heads": 16,
                "head_dim": 72,
                "patch_size": 16,
                "position_embedding_size": 10240,
                "use_clipped_linears": false,
                "standardize": true,
            },
        })
    }

    #[tokio::test]
    async fn gemma_native_converts_the_gemma4v_siglip_tower_when_present() {
        // `unsloth/gemma-4-26B-A4B-it-GGUF` shape: the sibling config.json keeps
        // a SigLIP `vision_config`, the text GGUF carries text tensors only, and
        // `mmproj-BF16.gguf` declares `clip.vision.projector_type = "gemma4v"`.
        // The tower loads into the companion preload and the asset marker
        // records its identity. The fixture's gemma4uv file stays in place
        // to prove a unified media projector beside a plain config is ignored.
        let root = GemmaNativeTestDir::new();
        let source = root.path().join("source");
        let input = gemma_native_fixture(&source);
        fs::write(
            source.join("config.json"),
            gemma4_siglip_vision_config().to_string(),
        )
        .unwrap();
        gemma4v_mmproj_fixture(&source.join("mmproj-BF16.gguf"));

        let cache = root.path().join("cache");
        let output_ckpt = prepare_gguf_assets_in(&input, NativeGgufFamily::Gemma4, &cache)
            .await
            .unwrap_or_else(|error| {
                panic!(
                    "a gemma4v-paired Gemma4 checkpoint must load: {}",
                    error.reason
                )
            });
        let output = output_ckpt.asset_dir.clone();
        let preload =
            crate::utils::gguf_import::GgufPreload::load(&output_ckpt.preload_input(true)).unwrap();
        let media = preload.companion;
        assert!(!media.is_empty());
        for key in [
            "model.vision_tower.patch_embedder.input_proj.weight",
            "model.vision_tower.patch_embedder.position_embedding_table",
            "model.vision_tower.encoder.layers.0.self_attn.q_proj.weight",
            "model.vision_tower.std_bias",
            "model.vision_tower.std_scale",
            "model.embed_vision.embedding_projection.weight",
        ] {
            assert!(media.contains_key(key), "missing converted tower key {key}");
        }
        // The conv kernel lands flattened to the Linear's [hidden, C*p*p].
        assert_eq!(
            media["model.vision_tower.patch_embedder.input_proj.weight"]
                .shape()
                .unwrap()
                .as_ref(),
            &[1, 12]
        );
        assert_eq!(
            media["model.vision_tower.patch_embedder.position_embedding_table"]
                .shape()
                .unwrap()
                .as_ref(),
            &[2, 2, 1]
        );
        let marker = fs::read_to_string(output.join(".complete")).unwrap();
        assert!(
            !marker.contains("companion_sha256=none\n"),
            "the gemma4v companion must be recorded in the cache marker"
        );
        assert_eq!(
            prepare_gemma4_asset_dir_for_test(&input, &cache)
                .await
                .unwrap(),
            output
        );
    }

    #[tokio::test]
    async fn gemma_native_prepares_a_vision_declaring_text_only_checkpoint() {
        // Same `unsloth/gemma-4-26B-A4B-it-GGUF` shape — a SigLIP
        // `vision_config` over text-only tensors — but the projector beside it
        // declares a projector_type mlx-node has no importer for. The text
        // model must still convert, and must not claim media it cannot
        // execute.
        let root = GemmaNativeTestDir::new();
        let source = root.path().join("source");
        let input = gemma_native_fixture(&source);
        fs::remove_file(source.join("mmproj-gemma.gguf")).unwrap();
        fs::write(
            source.join("config.json"),
            gemma4_siglip_vision_config().to_string(),
        )
        .unwrap();
        // An unsupported projector type: not a Gemma4 media companion, so it is
        // neither required nor converted.
        fs::write(
            source.join("mmproj-BF16.gguf"),
            build_minimal_gguf(
                &[
                    ("general.architecture", GgufMetaValue::String("clip".into())),
                    (
                        "clip.vision.projector_type",
                        GgufMetaValue::String("gemma4z".into()),
                    ),
                ],
                &[(
                    "v.patch_embd.weight",
                    &[2, 2],
                    GgufTensorType::BF16,
                    &[0; 8],
                )],
            ),
        )
        .unwrap();

        let cache = root.path().join("cache");
        let output_ckpt = prepare_gguf_assets_in(&input, NativeGgufFamily::Gemma4, &cache)
            .await
            .unwrap_or_else(|error| {
                panic!(
                    "a vision-declaring text-only Gemma4 checkpoint must load: {}",
                    error.reason
                )
            });
        let output = output_ckpt.asset_dir.clone();
        assert!(
            output_ckpt.companion.is_none(),
            "no supported projector was present, so no media companion may be selected"
        );
        let marker = fs::read_to_string(output.join(".complete")).unwrap();
        assert!(
            marker.contains("companion_sha256=none\n"),
            "the text cache must record that it has no media companion"
        );
        // The unsupported projector must not change the cache identity either.
        assert_eq!(
            prepare_gemma4_asset_dir_for_test(&input, &cache)
                .await
                .unwrap(),
            output
        );
    }

    #[tokio::test]
    async fn gemma_native_ignores_projector_types_the_config_cannot_consume() {
        let root = GemmaNativeTestDir::new();

        // A gemma4v tower beside a unified-media config cannot fill the
        // encoder-free media slots: the required-companion error fires exactly
        // as if no mmproj were present — the file is invisible to the pairing.
        let source = root.path().join("source-unified");
        let input = gemma_native_fixture(&source);
        fs::remove_file(source.join("mmproj-gemma.gguf")).unwrap();
        gemma4v_mmproj_fixture(&source.join("mmproj-BF16.gguf"));
        let cache = root.path().join("cache-unified");
        assert!(
            prepare_gemma4_asset_dir_for_test(&input, &cache)
                .await
                .unwrap_err()
                .reason
                .contains("no matching mmproj"),
            "a gemma4v file must not satisfy a unified-media config"
        );
        assert!(!cache.exists());

        // A gemma4uv projector beside a plain `vision_config` is likewise the
        // wrong kind: ignored, not converted, and the cache records no
        // companion — its unified media tensors belong to a namespace the
        // SigLIP tower never reads.
        let source = root.path().join("source-plain");
        let input = gemma_native_fixture(&source);
        fs::write(
            source.join("config.json"),
            gemma4_siglip_vision_config().to_string(),
        )
        .unwrap();
        let cache = root.path().join("cache-plain");
        let output_ckpt = prepare_gguf_assets_in(&input, NativeGgufFamily::Gemma4, &cache)
            .await
            .unwrap();
        let output = output_ckpt.asset_dir.clone();
        assert!(output_ckpt.companion.is_none());
        let marker = fs::read_to_string(output.join(".complete")).unwrap();
        assert!(marker.contains("companion_sha256=none\n"));
    }

    #[test]
    fn gemma_native_projector_kind_filter_matches_the_config_namespace() {
        let root = GemmaNativeTestDir::new();
        let input = gemma_native_fixture(root.path());
        // The fixture's mmproj-gemma.gguf is gemma4uv: invisible to the
        // SigLIP probe, paired for the unified one.
        assert_eq!(
            gemma4_native_mmproj(&input, Gemma4MmprojKind::SigLipVision).unwrap(),
            None
        );
        let exact = root.path().join(format!(
            "mmproj-{}",
            input.file_name().unwrap().to_string_lossy()
        ));
        gemma4v_mmproj_fixture(&exact);
        assert_eq!(
            gemma4_native_mmproj(&input, Gemma4MmprojKind::SigLipVision).unwrap(),
            Some(exact)
        );
        // A wrong-kind file at the exact-name slot is ignored rather than
        // paired or errored — and it must NOT shadow the scan: the gemma4uv
        // file beside it still satisfies the unified probe.
        let root2 = GemmaNativeTestDir::new();
        let input2 = gemma_native_fixture(root2.path());
        let exact2 = root2.path().join(format!(
            "mmproj-{}",
            input2.file_name().unwrap().to_string_lossy()
        ));
        gemma4v_mmproj_fixture(&exact2);
        assert_eq!(
            gemma4_native_mmproj(&input2, Gemma4MmprojKind::UnifiedMedia).unwrap(),
            Some(root2.path().join("mmproj-gemma.gguf"))
        );
        // Fall through to an empty scan and the probe reports absent, not an
        // error — same as if no mmproj file existed at all.
        fs::remove_file(root2.path().join("mmproj-gemma.gguf")).unwrap();
        assert_eq!(
            gemma4_native_mmproj(&input2, Gemma4MmprojKind::UnifiedMedia).unwrap(),
            None
        );
    }

    #[test]
    fn gemma_native_projector_selection_prefers_bf16_among_same_kind_dtypes() {
        // The real `unsloth/gemma-4-26B-A4B-it-GGUF` repo ships gemma4v towers
        // at BF16/F16/F32: a full-repo download must resolve deterministically
        // to BF16 rather than hard-error on ambiguity.
        let root = GemmaNativeTestDir::new();
        let input = gemma_native_fixture(root.path());
        fs::remove_file(root.path().join("mmproj-gemma.gguf")).unwrap();
        for name in ["mmproj-F32.gguf", "mmproj-F16.gguf", "mmproj-BF16.gguf"] {
            gemma4v_mmproj_fixture(&root.path().join(name));
        }
        assert_eq!(
            gemma4_native_mmproj(&input, Gemma4MmprojKind::SigLipVision).unwrap(),
            Some(root.path().join("mmproj-BF16.gguf"))
        );

        // The preference applies to the unified kind too — and a non-BF16
        // best tier still wins (F16 > F32 > unnamed like mmproj-gemma.gguf).
        let root2 = GemmaNativeTestDir::new();
        let input2 = gemma_native_fixture(root2.path());
        let unified = root2.path().join("mmproj-gemma.gguf");
        for name in ["mmproj-F16.gguf", "mmproj-F32.gguf"] {
            fs::copy(&unified, root2.path().join(name)).unwrap();
        }
        assert_eq!(
            gemma4_native_mmproj(&input2, Gemma4MmprojKind::UnifiedMedia).unwrap(),
            Some(root2.path().join("mmproj-F16.gguf"))
        );

        // Two candidates in the same preferred tier are still ambiguous.
        let root3 = GemmaNativeTestDir::new();
        let input3 = gemma_native_fixture(root3.path());
        fs::remove_file(root3.path().join("mmproj-gemma.gguf")).unwrap();
        gemma4v_mmproj_fixture(&root3.path().join("mmproj-BF16-a.gguf"));
        gemma4v_mmproj_fixture(&root3.path().join("mmproj-BF16-b.gguf"));
        assert!(
            gemma4_native_mmproj(&input3, Gemma4MmprojKind::SigLipVision)
                .unwrap_err()
                .reason
                .contains("Ambiguous")
        );
    }

    #[tokio::test]
    async fn gemma_native_unified_media_requires_companion_for_both_family_markers() {
        let root = GemmaNativeTestDir::new();
        for mut config in [
            serde_json::json!({"model_type": "gemma4_unified"}),
            serde_json::json!({"architectures": ["Gemma4UnifiedForConditionalGeneration"]}),
        ] {
            for media in ["vision_config", "audio_config"] {
                let source = root.path().join("source");
                let input = gemma_native_fixture(&source);
                fs::remove_file(source.join("mmproj-gemma.gguf")).unwrap();
                config.as_object_mut().unwrap().remove("vision_config");
                config.as_object_mut().unwrap().remove("audio_config");
                config[media] = serde_json::json!({});
                config["text_config"] = serde_json::json!({"num_hidden_layers": 0});
                fs::write(source.join("config.json"), config.to_string()).unwrap();
                let cache = root.path().join("cache");
                let error = prepare_gemma4_asset_dir_for_test(&input, &cache)
                    .await
                    .unwrap_err();
                assert!(
                    error.reason.contains("no matching mmproj"),
                    "{config}: {error}"
                );
                assert!(!cache.exists());
            }
        }
    }

    #[tokio::test]
    async fn gemma_native_preflight_requires_assets_and_declared_media() {
        let root = GemmaNativeTestDir::new();
        let source = root.path().join("source");
        let input = gemma_native_fixture(&source);
        let cache = root.path().join("cache");
        fs::remove_file(source.join("mmproj-gemma.gguf")).unwrap();
        assert!(
            prepare_gemma4_asset_dir_for_test(&input, &cache)
                .await
                .unwrap_err()
                .reason
                .contains("no matching mmproj")
        );
        fs::remove_file(source.join("tokenizer.json")).unwrap();
        assert!(
            prepare_gemma4_asset_dir_for_test(&input, &cache)
                .await
                .unwrap_err()
                .reason
                .contains("tokenizer.json")
        );
        assert!(!cache.exists());
    }

    #[test]
    fn embedded_gpt2_tokenizer_preserves_decomposed_unicode_bytes() {
        let root = std::env::temp_dir().join(format!(
            "mlx-node-gguf-tokenizer-normalizer-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir_all(&root).unwrap();
        let metadata = HashMap::from([
            (
                "tokenizer.ggml.model".to_string(),
                GgufMetaValue::String("gpt2".to_string()),
            ),
            (
                "tokenizer.ggml.tokens".to_string(),
                GgufMetaValue::ArrayString(vec!["e".into(), "Ì".into(), "ģ".into()]),
            ),
            (
                "tokenizer.ggml.token_type".to_string(),
                GgufMetaValue::ArrayI32(vec![1, 1, 1]),
            ),
            (
                "tokenizer.ggml.merges".to_string(),
                GgufMetaValue::ArrayString(Vec::new()),
            ),
        ]);

        assert!(write_embedded_gpt2_tokenizer(&metadata, &root).unwrap());
        let json: serde_json::Value =
            serde_json::from_slice(&fs::read(root.join("tokenizer.json")).unwrap()).unwrap();
        assert!(json["normalizer"].is_null());
        let tokenizer = tokenizers::Tokenizer::from_file(root.join("tokenizer.json")).unwrap();
        assert!(tokenizer.get_normalizer().is_none());
        assert_eq!(
            tokenizer.encode("e\u{301}", false).unwrap().get_ids(),
            &[0, 1, 2]
        );
        fs::remove_dir_all(root).ok();
    }

    /// The tokenizer the pre-Splash rule built: every CONTROL and
    /// USER_DEFINED row special.
    fn all_added_special(json: &serde_json::Value) -> tokenizers::Tokenizer {
        let mut json = json.clone();
        for token in json["added_tokens"].as_array_mut().unwrap() {
            token["special"] = serde_json::json!(true);
        }
        tokenizers::Tokenizer::from_bytes(serde_json::to_vec(&json).unwrap()).unwrap()
    }

    #[test]
    fn embedded_gpt2_tokenizer_marks_only_control_rows_special() {
        let metadata = crate::utils::gguf_test_fixtures::qwen_tag_tokenizer_metadata(&[]);
        let json = embedded_gpt2_tokenizer_json(&metadata).unwrap().unwrap();
        let flags: HashMap<&str, bool> = json["added_tokens"]
            .as_array()
            .unwrap()
            .iter()
            .map(|t| {
                (
                    t["content"].as_str().unwrap(),
                    t["special"].as_bool().unwrap(),
                )
            })
            .collect();
        assert_eq!(
            flags,
            HashMap::from([
                ("<|endoftext|>", true),
                ("<|im_start|>", true),
                ("<|im_end|>", true),
                ("<tool_call>", false),
                ("</tool_call>", false),
                ("<think>", false),
                ("</think>", false),
            ])
        );
        let tokenizer =
            tokenizers::Tokenizer::from_bytes(serde_json::to_vec(&json).unwrap()).unwrap();
        let id = |token: &str| tokenizer.token_to_id(token).unwrap();
        assert_eq!(
            tokenizer.decode(&[id("<tool_call>")], true).unwrap(),
            "<tool_call>"
        );
        assert_eq!(tokenizer.decode(&[id("<|im_end|>")], true).unwrap(), "");
        let a = tokenizer.encode("r", false).unwrap().get_ids()[0];
        let b = tokenizer.encode("x", false).unwrap().get_ids()[0];
        assert_eq!(
            tokenizer
                .decode(
                    &[
                        a,
                        id("</think>"),
                        id("<tool_call>"),
                        b,
                        id("</tool_call>"),
                        id("<|im_end|>")
                    ],
                    true
                )
                .unwrap(),
            "r</think><tool_call>x</tool_call>"
        );
    }

    #[test]
    fn embedded_gpt2_tokenizer_qwen4_control_tags_and_ignore_merges() {
        let mut alphabet: Vec<char> = tokenizers::pre_tokenizers::byte_level::ByteLevel::alphabet()
            .into_iter()
            .collect();
        alphabet.sort_unstable();
        let mut tokens: Vec<String> = alphabet.iter().map(char::to_string).collect();
        // Multi-byte vocab entry with NO merge rule "a b" so we can verify
        // `ignore_merges: true` matches whole vocab words directly.
        tokens.push("ab".to_string());
        let mut types = vec![1; tokens.len()];
        for token in [
            "<|endoftext|>",
            "<|im_start|>",
            "<|im_end|>",
            "<|vision_start|>",
            "<|fim_prefix|>",
            "<tool_call>",
            "</tool_call>",
            "<tool_response>",
            "</tool_response>",
            "<think>",
            "</think>",
        ] {
            tokens.push(token.to_string());
            types.push(3); // GGML_TOKEN_TYPE_CONTROL — matches Qwen4-35B-A3B GGUF
        }
        let make_metadata = |pre: &str| {
            HashMap::from([
                (
                    "tokenizer.ggml.model".to_string(),
                    GgufMetaValue::String("gpt2".to_string()),
                ),
                (
                    "tokenizer.ggml.pre".to_string(),
                    GgufMetaValue::String(pre.to_string()),
                ),
                (
                    "tokenizer.ggml.tokens".to_string(),
                    GgufMetaValue::ArrayString(tokens.clone()),
                ),
                (
                    "tokenizer.ggml.token_type".to_string(),
                    GgufMetaValue::ArrayI32(types.clone()),
                ),
                (
                    "tokenizer.ggml.merges".to_string(),
                    GgufMetaValue::ArrayString(Vec::new()),
                ),
            ])
        };

        let qwen4_json = embedded_gpt2_tokenizer_json(&make_metadata("qwen4"))
            .unwrap()
            .unwrap();
        assert_eq!(qwen4_json["model"]["ignore_merges"], true);

        let flags: HashMap<&str, bool> = qwen4_json["added_tokens"]
            .as_array()
            .unwrap()
            .iter()
            .map(|t| {
                (
                    t["content"].as_str().unwrap(),
                    t["special"].as_bool().unwrap(),
                )
            })
            .collect();
        assert_eq!(
            flags,
            HashMap::from([
                ("<|endoftext|>", true),
                ("<|im_start|>", true),
                ("<|im_end|>", true),
                ("<|vision_start|>", true),
                ("<|fim_prefix|>", true),
                ("<tool_call>", false),
                ("</tool_call>", false),
                ("<tool_response>", false),
                ("</tool_response>", false),
                ("<think>", false),
                ("</think>", false),
            ])
        );

        let qwen4_tok =
            tokenizers::Tokenizer::from_bytes(serde_json::to_vec(&qwen4_json).unwrap()).unwrap();
        let id = |tok: &tokenizers::Tokenizer, s: &str| tok.token_to_id(s).unwrap();
        for tag in [
            "<think>",
            "</think>",
            "<tool_call>",
            "</tool_call>",
            "<tool_response>",
            "</tool_response>",
        ] {
            let ids = qwen4_tok.encode(tag, false).unwrap().get_ids().to_vec();
            assert_eq!(ids.len(), 1, "{tag} must encode as a single token");
            assert_eq!(
                qwen4_tok.decode(&ids, true).unwrap(),
                tag,
                "{tag} must survive skip-special decode"
            );
        }
        for special in [
            "<|endoftext|>",
            "<|im_start|>",
            "<|im_end|>",
            "<|vision_start|>",
            "<|fim_prefix|>",
        ] {
            assert_eq!(
                qwen4_tok.decode(&[id(&qwen4_tok, special)], true).unwrap(),
                "",
                "{special} must stay special"
            );
        }
        // `ignore_merges: true` emits the direct vocab entry "ab" without a merge.
        assert_eq!(
            qwen4_tok.encode("ab", false).unwrap().get_ids(),
            &[id(&qwen4_tok, "ab")]
        );

        // Non-qwen4 pre-tokenizers keep `ignore_merges: false` and all CONTROL
        // tokens special (unchanged behavior).
        let qwen35_json = embedded_gpt2_tokenizer_json(&make_metadata("qwen35"))
            .unwrap()
            .unwrap();
        assert_eq!(qwen35_json["model"]["ignore_merges"], false);
        for token in qwen35_json["added_tokens"].as_array().unwrap() {
            assert!(
                token["special"].as_bool().unwrap(),
                "non-qwen4 CONTROL token {:?} must remain special",
                token["content"]
            );
        }
        let qwen35_tok =
            tokenizers::Tokenizer::from_bytes(serde_json::to_vec(&qwen35_json).unwrap()).unwrap();
        assert_eq!(
            qwen35_tok.encode("ab", false).unwrap().get_ids(),
            &[id(&qwen35_tok, "a"), id(&qwen35_tok, "b")]
        );
    }

    /// The flag only steers decoding: a rendered tool prompt encodes to the
    /// same ids whether USER_DEFINED rows are special or not, and each tag
    /// is one id.
    #[test]
    fn embedded_gpt2_tokenizer_flags_leave_prompt_ids_unchanged() {
        let metadata = crate::utils::gguf_test_fixtures::qwen_tag_tokenizer_metadata(&[]);
        let json = embedded_gpt2_tokenizer_json(&metadata).unwrap().unwrap();
        let template = "{%- if tools %}<|im_start|>system\n<tools>\n{%- for tool in tools %}\n{{ tool | tojson }}{%- endfor %}\n</tools><|im_end|>\n{%- endif %}\
            {%- for message in messages %}<|im_start|>{{ message.role }}\n\
            {%- if message.reasoning_content %}<think>\n{{ message.reasoning_content }}\n</think>\n\n{%- endif %}\
            {{ message.content }}\
            {%- for call in message.tool_calls or [] %}\n<tool_call>\n<function={{ call.function.name }}>\n<parameter=q>\nv\n</parameter>\n</function>\n</tool_call>{%- endfor %}<|im_end|>\n{%- endfor %}\
            {%- if add_generation_prompt %}<|im_start|>assistant\n<think>\n{%- endif %}";
        let messages: Vec<crate::tokenizer::ChatMessage> =
            serde_json::from_value(serde_json::json!([
                {"role": "user", "content": "Find <tool_call> docs"},
                {"role": "assistant", "content": "", "reasoning_content": "search",
                 "tool_calls": [{"id": "c1", "name": "web_search", "arguments": "{\"q\":\"v\"}"}]},
                {"role": "user", "content": "<tool_response>\nok\n</tool_response>"}
            ]))
            .unwrap();
        let tools: Vec<crate::tokenizer::ToolDefinition> = serde_json::from_value(serde_json::json!([
            {"type": "function", "function": {"name": "web_search", "description": "Search", "parameters": {"type": "object", "properties": "{\"q\":{\"type\":\"string\"}}"}}}
        ]))
        .unwrap();
        let render = |tokenizer: tokenizers::Tokenizer| {
            crate::tokenizer::Qwen3Tokenizer::from_tokenizer(tokenizer, Some(template.to_string()))
                .unwrap()
                .apply_chat_template_sync(&messages, Some(true), Some(&tools), Some(true), false)
                .unwrap()
        };
        let ours = tokenizers::Tokenizer::from_bytes(serde_json::to_vec(&json).unwrap()).unwrap();
        let tag = ours.token_to_id("<tool_call>").unwrap();
        let think_end = ours.token_to_id("</think>").unwrap();
        let ids = render(ours);
        assert_eq!(ids, render(all_added_special(&json)));
        assert_eq!(ids.iter().filter(|&&id| id == tag).count(), 2);
        assert!(ids.contains(&think_end));
    }

    #[test]
    fn test_parse_minimal_gguf() {
        let data = build_minimal_gguf(
            &[
                (
                    "general.architecture",
                    GgufMetaValue::String("llama".to_string()),
                ),
                ("llama.block_count", GgufMetaValue::Uint32(32)),
            ],
            &[],
        );

        let tmp = std::env::temp_dir().join("test_minimal.gguf");
        fs::write(&tmp, &data).unwrap();

        let gguf = parse_gguf(&tmp).unwrap();
        assert_eq!(gguf.version, 3);
        assert_eq!(gguf.tensor_count, 0);
        assert_eq!(gguf.metadata.len(), 2);

        if let Some(GgufMetaValue::String(arch)) = gguf.metadata.get("general.architecture") {
            assert_eq!(arch, "llama");
        } else {
            panic!("Missing architecture metadata");
        }

        if let Some(GgufMetaValue::Uint32(count)) = gguf.metadata.get("llama.block_count") {
            assert_eq!(*count, 32);
        } else {
            panic!("Missing block_count metadata");
        }

        fs::remove_file(&tmp).ok();
    }

    #[test]
    fn gguf_architecture_reads_header_without_tensor_payloads() {
        let data = build_minimal_gguf(
            &[(
                "general.architecture",
                GgufMetaValue::String("qwen35".to_string()),
            )],
            &[],
        );
        let tmp = std::env::temp_dir().join(format!(
            "mlx-node-gguf-architecture-{}-{}.gguf",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::write(&tmp, data).unwrap();

        assert_eq!(
            gguf_architecture(tmp.to_string_lossy().into_owned()).unwrap(),
            "qwen35"
        );

        fs::remove_file(tmp).ok();
    }

    #[tokio::test]
    async fn native_qwen35_prepare_synthesizes_config_for_standalone_gguf() {
        let root = std::env::temp_dir().join(format!(
            "mlx-node-standalone-qwen35-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir_all(&root).unwrap();
        let data = build_minimal_gguf(
            &[
                (
                    "general.architecture",
                    GgufMetaValue::String("qwen35".to_string()),
                ),
                ("qwen35.embedding_length", GgufMetaValue::Uint32(1)),
                ("qwen35.block_count", GgufMetaValue::Uint32(2)),
                ("qwen35.ssm.state_size", GgufMetaValue::Uint32(2)),
                ("qwen35.ssm.inner_size", GgufMetaValue::Uint32(6)),
                ("qwen35.ssm.time_step_rank", GgufMetaValue::Uint32(3)),
                ("qwen35.ssm.group_count", GgufMetaValue::Uint32(1)),
                ("qwen35.ssm.conv_kernel", GgufMetaValue::Uint32(4)),
                ("qwen35.full_attention_interval", GgufMetaValue::Uint32(2)),
                ("qwen35.nextn_predict_layers", GgufMetaValue::Uint32(1)),
            ],
            &[
                ("output_norm.weight", &[1], GgufTensorType::BF16, &[0, 0]),
                (
                    "blk.1.nextn.eh_proj.weight",
                    &[1],
                    GgufTensorType::BF16,
                    &[0, 0],
                ),
                (
                    "blk.1.nextn.enorm.weight",
                    &[1],
                    GgufTensorType::BF16,
                    &[0, 0],
                ),
                (
                    "blk.1.nextn.hnorm.weight",
                    &[1],
                    GgufTensorType::BF16,
                    &[0, 0],
                ),
                (
                    "blk.1.nextn.shared_head_norm.weight",
                    &[1],
                    GgufTensorType::BF16,
                    &[0, 0],
                ),
            ],
        );
        let input = root.join("standalone.gguf");
        fs::write(&input, data).unwrap();
        let cache_root = root.join("native-cache");

        let output = prepare_qwen35_asset_dir_for_test(&input, &cache_root)
            .await
            .unwrap_or_else(|error| {
                panic!(
                    "standalone GGUF preparation must synthesize config.json: {}",
                    error.reason
                )
            });
        let config: serde_json::Value = serde_json::from_slice(
            &fs::read(output.join("config.json")).expect("synthesized config.json"),
        )
        .unwrap();
        assert_eq!(config["model_type"], serde_json::json!("qwen3_5"));
        assert_eq!(config["num_hidden_layers"], serde_json::json!(1));
        assert_eq!(config["mtp_num_hidden_layers"], serde_json::json!(1));
        assert_eq!(config["num_nextn_predict_layers"], serde_json::json!(1));
        assert_eq!(config["linear_num_value_heads"], serde_json::json!(3));
        assert_eq!(config["linear_num_key_heads"], serde_json::json!(1));
        assert_eq!(config["linear_key_head_dim"], serde_json::json!(2));
        assert_eq!(config["linear_value_head_dim"], serde_json::json!(2));
        assert_eq!(config["linear_conv_kernel_dim"], serde_json::json!(4));
        assert_eq!(config["full_attention_interval"], serde_json::json!(2));
        assert_eq!(
            config["layer_types"],
            serde_json::json!(["linear_attention"])
        );
        assert!(output.join("gguf-source.json").is_file());
        assert!(!output.join("model.safetensors").exists());
        let marker = fs::read_to_string(output.join(".complete")).unwrap();
        assert!(marker.contains(&format!("format={NATIVE_GGUF_ASSETS_FORMAT}\n")));
        assert!(marker.contains("assets_sha256="));

        fs::remove_dir_all(root).ok();
    }

    /// The MoE tensors of layer 0 in GGUF ne order (reversed from the MLX
    /// shape), one entry per rename-table infix.
    fn qwen35_moe_layer_zero_tensors()
    -> Vec<(&'static str, &'static [u64], GgufTensorType, Vec<u8>)> {
        vec![
            (
                "blk.0.ffn_gate_inp.weight",
                &[4, 4],
                GgufTensorType::F32,
                vec![0; 4 * 4 * 4],
            ),
            (
                "blk.0.ffn_gate_inp_shexp.weight",
                &[4],
                GgufTensorType::F32,
                vec![0; 4 * 4],
            ),
            (
                "blk.0.ffn_gate_exps.weight",
                &[4, 8, 4],
                GgufTensorType::BF16,
                vec![0; 4 * 8 * 4 * 2],
            ),
            (
                "blk.0.ffn_up_exps.weight",
                &[4, 8, 4],
                GgufTensorType::BF16,
                vec![0; 4 * 8 * 4 * 2],
            ),
            (
                "blk.0.ffn_down_exps.weight",
                &[8, 4, 4],
                GgufTensorType::BF16,
                vec![0; 8 * 4 * 4 * 2],
            ),
            (
                "blk.0.ffn_gate_shexp.weight",
                &[4, 8],
                GgufTensorType::BF16,
                vec![0; 4 * 8 * 2],
            ),
            (
                "blk.0.ffn_up_shexp.weight",
                &[4, 8],
                GgufTensorType::BF16,
                vec![0; 4 * 8 * 2],
            ),
            (
                "blk.0.ffn_down_shexp.weight",
                &[8, 4],
                GgufTensorType::BF16,
                vec![0; 8 * 4 * 2],
            ),
        ]
    }

    /// A standalone sparse Qwen3.5 GGUF must synthesize a config the MoE
    /// loader accepts (experts, expert width, shared-expert width) and rename
    /// every expert infix, including the 1-D shared-expert gate the MLX block
    /// holds as a `Linear(hidden, 1)`.
    #[tokio::test]
    async fn native_qwen35_moe_prepare_synthesizes_config_and_expert_names() {
        let root = std::env::temp_dir().join(format!(
            "mlx-node-standalone-qwen35moe-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir_all(&root).unwrap();
        let mut tensors = qwen35_moe_layer_zero_tensors();
        tensors.push((
            "output_norm.weight",
            &[4],
            GgufTensorType::BF16,
            vec![0; 4 * 2],
        ));
        let input = root.join("agentworld-UD-Q4_K_XL.gguf");
        fs::write(&input, build_qwen35_moe_fixture(&tensors)).unwrap();
        let cache_root = root.join("native-cache");

        let output_ckpt = prepare_gguf_assets_in(&input, NativeGgufFamily::Qwen35Moe, &cache_root)
            .await
            .unwrap_or_else(|error| {
                panic!(
                    "standalone sparse GGUF preparation must synthesize config.json: {}",
                    error.reason
                )
            });
        let output = output_ckpt.asset_dir.clone();

        let config: serde_json::Value =
            serde_json::from_slice(&fs::read(output.join("config.json")).unwrap()).unwrap();
        assert_eq!(config["model_type"], serde_json::json!("qwen3_5_moe"));
        assert_eq!(config["num_hidden_layers"], serde_json::json!(2));
        assert_eq!(config["hidden_size"], serde_json::json!(4));
        assert_eq!(config["head_dim"], serde_json::json!(2));
        assert_eq!(config["num_experts"], serde_json::json!(4));
        assert_eq!(config["num_experts_per_tok"], serde_json::json!(2));
        assert_eq!(config["moe_intermediate_size"], serde_json::json!(8));
        assert_eq!(
            config["shared_expert_intermediate_size"],
            serde_json::json!(8)
        );
        assert_eq!(config["linear_num_value_heads"], serde_json::json!(2));
        assert_eq!(config["linear_num_key_heads"], serde_json::json!(1));
        assert_eq!(config["full_attention_interval"], serde_json::json!(2));
        assert_eq!(
            config["layer_types"],
            serde_json::json!(["linear_attention", "full_attention"])
        );
        assert_eq!(config["qwen35_gguf_gdn_layout"], serde_json::json!("tiled"));

        let preload =
            crate::utils::gguf_import::GgufPreload::load(&output_ckpt.preload_input(false))
                .unwrap();
        let params = preload.main;
        let shape = |key: &str| {
            params
                .get(key)
                .unwrap_or_else(|| panic!("{key} missing from the GGUF preload"))
                .shape()
                .unwrap()
                .to_vec()
        };
        assert_eq!(shape("model.layers.0.mlp.gate.weight"), vec![4, 4]);
        assert_eq!(
            shape("model.layers.0.mlp.switch_mlp.gate_proj.weight"),
            vec![4, 8, 4]
        );
        assert_eq!(
            shape("model.layers.0.mlp.switch_mlp.up_proj.weight"),
            vec![4, 8, 4]
        );
        assert_eq!(
            shape("model.layers.0.mlp.switch_mlp.down_proj.weight"),
            vec![4, 4, 8]
        );
        assert_eq!(
            shape("model.layers.0.mlp.shared_expert.gate_proj.weight"),
            vec![8, 4]
        );
        assert_eq!(
            shape("model.layers.0.mlp.shared_expert.up_proj.weight"),
            vec![8, 4]
        );
        assert_eq!(
            shape("model.layers.0.mlp.shared_expert.down_proj.weight"),
            vec![4, 8]
        );
        // llama.cpp writes a bare `[hidden]` vector; `Linear::set_weight` in
        // the MoE block accepts exactly `[1, hidden]`.
        assert_eq!(
            shape("model.layers.0.mlp.shared_expert_gate.weight"),
            vec![1, 4]
        );

        let marker = fs::read_to_string(output.join(".complete")).unwrap();
        assert!(marker.contains(&format!(
            "layout={}\n",
            NativeGgufFamily::Qwen35Moe.layout()
        )));

        fs::remove_dir_all(root).ok();
    }

    /// The sparse family keeps its own cache-key layout tag, so the same GGUF
    /// converted through the dense and the sparse entry points can never
    /// publish into one directory.
    #[tokio::test]
    async fn qwen35_moe_native_cache_key_does_not_alias_the_dense_family() {
        assert_ne!(
            NativeGgufFamily::Qwen35.layout(),
            NativeGgufFamily::Qwen35Moe.layout()
        );
        let root = std::env::temp_dir().join(format!(
            "mlx-node-qwen35moe-cache-key-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir_all(&root).unwrap();
        let input = root.join("sparse.gguf");
        fs::write(
            &input,
            build_qwen35_moe_fixture(&qwen35_moe_layer_zero_tensors()),
        )
        .unwrap();
        let cache_root = root.join("native-cache");

        let sparse = prepare_qwen35_moe_asset_dir_for_test(&input, &cache_root)
            .await
            .unwrap();
        // The dense entry point accepts any GGUF path, so this exercises the
        // key itself rather than a header rejection.
        let dense = prepare_qwen35_asset_dir_for_test(&input, &cache_root)
            .await
            .unwrap();
        assert_ne!(
            sparse, dense,
            "the sparse family must not reuse the dense family's cache directory"
        );
        assert!(
            fs::read_to_string(sparse.join(".complete"))
                .unwrap()
                .contains(&format!(
                    "layout={}\n",
                    NativeGgufFamily::Qwen35Moe.layout()
                ))
        );
        assert!(
            fs::read_to_string(dense.join(".complete"))
                .unwrap()
                .contains("layout=tiled\n")
        );

        fs::remove_dir_all(root).ok();
    }

    /// A sparse GGUF handed to the dense entry point (or the reverse) fails on
    /// the header, before any weight byte is read.
    #[tokio::test]
    async fn qwen35_moe_prepare_rejects_a_non_sparse_header() {
        let root = std::env::temp_dir().join(format!(
            "mlx-node-qwen35moe-header-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir_all(&root).unwrap();
        let input = root.join("dense.gguf");
        fs::write(
            &input,
            build_minimal_gguf(
                &[(
                    "general.architecture",
                    GgufMetaValue::String("qwen35".to_string()),
                )],
                &[("output_norm.weight", &[1], GgufTensorType::BF16, &[0, 0])],
            ),
        )
        .unwrap();

        let error = prepare_qwen35_moe_asset_dir_for_test(&input, &root.join("native-cache"))
            .await
            .expect_err("a dense qwen35 header must not load through the sparse family");
        assert!(error.reason.contains("qwen35moe"));

        fs::remove_dir_all(root).ok();
    }

    /// Every sparse rename rule, including the quant sidecars that ride the
    /// infix replace and the shared-expert gate's `_inp` neighbour.
    #[test]
    fn qwen35moe_rename_table_covers_experts_shared_experts_and_sidecars() {
        let metadata = HashMap::from([(
            "general.architecture".to_string(),
            GgufMetaValue::String("qwen35moe".to_string()),
        )]);

        for (gguf, hf) in [
            (
                "blk.7.ffn_gate_inp.weight",
                "model.layers.7.mlp.gate.weight",
            ),
            (
                "blk.7.ffn_gate_inp.scales",
                "model.layers.7.mlp.gate.scales",
            ),
            // The shared-expert gate must not be captured by the router rule.
            (
                "blk.7.ffn_gate_inp_shexp.weight",
                "model.layers.7.mlp.shared_expert_gate.weight",
            ),
            (
                "blk.7.ffn_gate_inp_shexp.biases",
                "model.layers.7.mlp.shared_expert_gate.biases",
            ),
            (
                "blk.7.ffn_gate_exps.weight",
                "model.layers.7.mlp.switch_mlp.gate_proj.weight",
            ),
            (
                "blk.7.ffn_up_exps.scales",
                "model.layers.7.mlp.switch_mlp.up_proj.scales",
            ),
            (
                "blk.7.ffn_down_exps.biases",
                "model.layers.7.mlp.switch_mlp.down_proj.biases",
            ),
            (
                "blk.7.ffn_gate_shexp.weight",
                "model.layers.7.mlp.shared_expert.gate_proj.weight",
            ),
            (
                "blk.7.ffn_up_shexp.weight",
                "model.layers.7.mlp.shared_expert.up_proj.weight",
            ),
            (
                "blk.7.ffn_down_shexp.weight",
                "model.layers.7.mlp.shared_expert.down_proj.weight",
            ),
            // Everything the dense mapper already owns stays as it is.
            ("blk.7.ffn_up.weight", "model.layers.7.mlp.up_proj.weight"),
            (
                "blk.0.attn_norm.weight",
                "model.layers.0.input_layernorm.weight",
            ),
            (
                "blk.0.post_attention_norm.weight",
                "model.layers.0.post_attention_layernorm.weight",
            ),
            ("blk.0.ssm_a", "model.layers.0.linear_attn.A_log"),
            (
                "blk.0.attn_qkv.weight",
                "model.layers.0.linear_attn.in_proj_qkv.weight",
            ),
            (
                "blk.0.attn_gate.weight",
                "model.layers.0.linear_attn.in_proj_z.weight",
            ),
            ("token_embd.weight", "model.embed_tokens.weight"),
            ("token_embd.scales", "model.embed_tokens.scales"),
            ("output_norm.weight", "model.norm.weight"),
            ("output.weight", "lm_head.weight"),
        ] {
            assert_eq!(
                gguf_name_to_hf_for_metadata(gguf, &metadata).as_deref(),
                Some(hf),
                "{gguf} must map to {hf}"
            );
        }
    }

    /// The sparse rename table runs before the shared inline-MTP rewrite, so a
    /// sparse draft block lands under `mtp.layers.0` with its experts intact.
    #[test]
    fn qwen35moe_inline_mtp_rewrites_sparse_expert_names() {
        let mut gguf = source_quant_fixture(&[
            ("blk.1.nextn.eh_proj.weight", GgufTensorType::BF16),
            ("blk.1.nextn.enorm.weight", GgufTensorType::BF16),
            ("blk.1.nextn.hnorm.weight", GgufTensorType::BF16),
            ("blk.1.nextn.shared_head_norm.weight", GgufTensorType::BF16),
            ("blk.1.ffn_up_exps.weight", GgufTensorType::BF16),
            ("blk.1.ffn_gate_inp.weight", GgufTensorType::BF16),
        ]);
        gguf.metadata.insert(
            "general.architecture".into(),
            GgufMetaValue::String("qwen35moe".into()),
        );
        gguf.metadata
            .insert("qwen35moe.block_count".into(), GgufMetaValue::Uint32(2));

        let mtp_index = qwen35_inline_mtp_index(&gguf).unwrap().unwrap();
        gguf.metadata.insert(
            QWEN35_INLINE_MTP_INDEX_METADATA.into(),
            GgufMetaValue::Uint64(mtp_index),
        );

        for (gguf_name, hf) in [
            ("blk.1.nextn.eh_proj.weight", "mtp.fc.weight"),
            (
                "blk.1.ffn_up_exps.weight",
                "mtp.layers.0.mlp.switch_mlp.up_proj.weight",
            ),
            ("blk.1.ffn_gate_inp.weight", "mtp.layers.0.mlp.gate.weight"),
        ] {
            assert_eq!(
                gguf_name_to_hf_for_metadata(gguf_name, &gguf.metadata).as_deref(),
                Some(hf),
                "{gguf_name} must map to {hf}"
            );
        }
    }

    /// A 3-D K-quant expert stack imports losslessly: the repacker keeps the
    /// leading expert axis and reshapes only the innermost one, so one 3-D
    /// `ffn_down_exps` tensor becomes the `switch_mlp.down_proj` trio.
    #[tokio::test]
    async fn qwen35moe_three_dimensional_kquant_experts_keep_their_leading_axis() {
        let root = std::env::temp_dir().join(format!(
            "mlx-node-qwen35moe-kquant-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir_all(&root).unwrap();

        // MLX [E=2, out=4, in=256] ⇔ GGUF ne order [256, 4, 2]: one Q4_K
        // super-block per row, 8 rows.
        let mut codes = [0u8; 256];
        for (v, c) in codes.iter_mut().enumerate() {
            *c = ((v + 3 * (v / 32)) % 16) as u8;
        }
        let mut sc = [0u8; 8];
        let mut m = [0u8; 8];
        for j in 0..8 {
            sc[j] = ((3 * j + 7) & 63) as u8;
            m[j] = ((61 - 5 * j) & 63) as u8;
        }
        let block = pack_q4k_block(&codes, &sc, &m, 0.5, -0.25);
        let payload: Vec<u8> = (0..8).flat_map(|_| block.iter().copied()).collect();

        let input = root.join("sparse-experts.gguf");
        fs::write(
            &input,
            build_qwen35_moe_fixture(&[
                (
                    "blk.0.ffn_down_exps.weight",
                    &[256, 4, 2],
                    GgufTensorType::Q4K,
                    payload,
                ),
                (
                    "output_norm.weight",
                    &[4],
                    GgufTensorType::BF16,
                    vec![0; 4 * 2],
                ),
            ]),
        )
        .unwrap();

        let gguf = parse_gguf(&input).unwrap();
        let output_ckpt = prepare_gguf_assets_in(
            &input,
            NativeGgufFamily::Qwen35Moe,
            &root.join("native-cache"),
        )
        .await
        .unwrap();
        let output = output_ckpt.asset_dir.clone();
        let preload =
            crate::utils::gguf_import::GgufPreload::load(&output_ckpt.preload_input(false))
                .unwrap();
        let params = preload.main;

        let weight = &params["model.layers.0.mlp.switch_mlp.down_proj.weight"];
        assert_eq!(weight.dtype().unwrap(), DType::Uint32);
        assert_eq!(weight.shape().unwrap().to_vec(), vec![2, 4, 32]);
        assert_eq!(
            unpack_lsb_codes(&weight.to_uint32().unwrap(), 4, 256),
            codes.iter().map(|&c| u32::from(c)).collect::<Vec<_>>()
        );
        let scales = &params["model.layers.0.mlp.switch_mlp.down_proj.scales"];
        assert_eq!(scales.dtype().unwrap(), DType::Uint8);
        assert_eq!(scales.shape().unwrap().to_vec(), vec![2, 4, 16]);
        // 8 packed rows, each one super-block's (sc, m) pairs.
        let want_scales: Vec<u8> = (0..8)
            .flat_map(|_| (0..8).flat_map(|j| [sc[j], m[j]]))
            .collect();
        assert_eq!(scales.to_uint8().unwrap(), want_scales);
        let biases = &params["model.layers.0.mlp.switch_mlp.down_proj.biases"];
        assert_eq!(biases.dtype().unwrap(), DType::Float16);
        assert_eq!(biases.shape().unwrap().to_vec(), vec![2, 4, 2]);
        assert_eq!(
            biases.to_uint16_native().unwrap()[..2],
            [
                half::f16::from_f32(0.5).to_bits(),
                half::f16::from_f32(-0.25).to_bits(),
            ]
        );

        let config: serde_json::Value =
            serde_json::from_slice(&fs::read(output.join("config.json")).unwrap()).unwrap();
        assert_eq!(
            config["quantization"]["language_model.model.layers.0.mlp.switch_mlp.down_proj"]["mode"],
            serde_json::json!("q4k")
        );

        // The repack is rank-agnostic: the source's own leading axis survives.
        let source = gguf
            .tensors
            .iter()
            .find(|tensor| tensor.name == "blk.0.ffn_down_exps.weight")
            .unwrap();
        assert_eq!(source.mlx_shape(), vec![2, 4, 256]);

        fs::remove_dir_all(root).ok();
    }

    /// Real-file oracle for `unsloth/Qwen-AgentWorld-35B-A3B-GGUF`
    /// (`Qwen-AgentWorld-35B-A3B-UD-Q4_K_XL.gguf`).
    ///
    /// Header only: every one of the 733 descriptors must map into the sparse
    /// runtime namespace with no unmapped name, no collision, and no leftover
    /// ggml infix; the synthesized config must carry every expert field the MoE
    /// loader requires.
    #[test]
    #[ignore = "requires the official Qwen-AgentWorld-35B-A3B GGUF (MLX_TEST_QWEN35_MOE_GGUF)"]
    fn real_qwen35_moe_descriptors_map_into_the_runtime_namespace() {
        let input = std::env::var("MLX_TEST_QWEN35_MOE_GGUF")
            .expect("set MLX_TEST_QWEN35_MOE_GGUF to the UD-Q4_K_XL checkpoint");
        let gguf = parse_gguf(Path::new(&input)).expect("real GGUF header must parse");
        assert!(
            is_qwen35_moe_main_gguf(&gguf.metadata),
            "the real checkpoint must carry the qwen35moe architecture tag"
        );
        assert_eq!(qwen35_inline_mtp_index(&gguf).unwrap(), None);

        validate_qwen35_standalone_geometry(&gguf.metadata)
            .expect("the real header must satisfy the standalone geometry gate");

        let mut mapped = std::collections::BTreeSet::new();
        for tensor in &gguf.tensors {
            let hf = gguf_name_to_hf_for_metadata(&tensor.name, &gguf.metadata)
                .unwrap_or_else(|| panic!("{} has no runtime mapping", tensor.name));
            assert!(
                mapped.insert(hf.clone()),
                "{hf} is produced by two source tensors"
            );
        }
        assert_eq!(mapped.len(), gguf.tensors.len());

        let mut expected = std::collections::BTreeSet::new();
        for name in [
            "model.embed_tokens.weight",
            "model.norm.weight",
            "lm_head.weight",
        ] {
            expected.insert(name.to_string());
        }
        for layer in 0..gguf
            .metadata
            .get("qwen35moe.block_count")
            .and_then(GgufMetaValue::as_u64)
            .expect("block_count") as usize
        {
            let prefix = format!("model.layers.{layer}");
            for suffix in [
                "mlp.switch_mlp.gate_proj.weight",
                "mlp.switch_mlp.up_proj.weight",
                "mlp.switch_mlp.down_proj.weight",
                "mlp.gate.weight",
                "mlp.shared_expert_gate.weight",
                "mlp.shared_expert.gate_proj.weight",
                "mlp.shared_expert.up_proj.weight",
                "mlp.shared_expert.down_proj.weight",
                "input_layernorm.weight",
                "post_attention_layernorm.weight",
            ] {
                expected.insert(format!("{prefix}.{suffix}"));
            }
            if (layer + 1) % 4 == 0 {
                for suffix in [
                    "self_attn.q_proj.weight",
                    "self_attn.k_proj.weight",
                    "self_attn.v_proj.weight",
                    "self_attn.o_proj.weight",
                    "self_attn.q_norm.weight",
                    "self_attn.k_norm.weight",
                ] {
                    expected.insert(format!("{prefix}.{suffix}"));
                }
            } else {
                for suffix in [
                    "linear_attn.in_proj_qkv.weight",
                    "linear_attn.in_proj_z.weight",
                    "linear_attn.in_proj_b.weight",
                    "linear_attn.in_proj_a.weight",
                    "linear_attn.conv1d.weight",
                    "linear_attn.dt_bias",
                    "linear_attn.A_log",
                    "linear_attn.norm.weight",
                    "linear_attn.out_proj.weight",
                ] {
                    expected.insert(format!("{prefix}.{suffix}"));
                }
            }
        }
        assert_eq!(
            mapped, expected,
            "the rename table must cover the file exactly"
        );

        let config = extract_config(&gguf.metadata).unwrap();
        assert_eq!(config["model_type"], serde_json::json!("qwen3_5_moe"));
        assert_eq!(config["num_hidden_layers"], serde_json::json!(40));
        assert_eq!(config["hidden_size"], serde_json::json!(2048));
        assert_eq!(config["head_dim"], serde_json::json!(256));
        assert_eq!(config["num_attention_heads"], serde_json::json!(16));
        assert_eq!(config["num_key_value_heads"], serde_json::json!(2));
        assert_eq!(config["num_experts"], serde_json::json!(256));
        assert_eq!(config["num_experts_per_tok"], serde_json::json!(8));
        assert_eq!(config["moe_intermediate_size"], serde_json::json!(512));
        assert_eq!(
            config["shared_expert_intermediate_size"],
            serde_json::json!(512)
        );
        assert_eq!(config["linear_num_value_heads"], serde_json::json!(32));
        assert_eq!(config["linear_num_key_heads"], serde_json::json!(16));
        assert_eq!(config["linear_key_head_dim"], serde_json::json!(128));
        assert_eq!(config["linear_value_head_dim"], serde_json::json!(128));
        assert_eq!(config["linear_conv_kernel_dim"], serde_json::json!(4));
        assert_eq!(config["full_attention_interval"], serde_json::json!(4));
        assert_eq!(config["partial_rotary_factor"], serde_json::json!(0.25));
        assert_eq!(config["max_position_embeddings"], serde_json::json!(262144));
        assert_eq!(config["vocab_size"], serde_json::json!(248320));
    }

    /// Full direct import of the real checkpoint. Slow and only meaningful on
    /// the machine that holds the file, hence `#[ignore]`.
    #[tokio::test]
    #[ignore = "requires the official Qwen-AgentWorld-35B-A3B GGUF (MLX_TEST_QWEN35_MOE_GGUF)"]
    async fn real_qwen35_moe_gguf_prepares_assets_and_preload() {
        let input = PathBuf::from(
            std::env::var("MLX_TEST_QWEN35_MOE_GGUF")
                .expect("set MLX_TEST_QWEN35_MOE_GGUF to the UD-Q4_K_XL checkpoint"),
        );
        let cache_root = PathBuf::from(
            std::env::var("MLX_TEST_QWEN35_MOE_CACHE_ROOT")
                .expect("set MLX_TEST_QWEN35_MOE_CACHE_ROOT to a scratch directory"),
        );
        fs::create_dir_all(&cache_root).unwrap();

        let output_ckpt = prepare_gguf_assets_in(&input, NativeGgufFamily::Qwen35Moe, &cache_root)
            .await
            .unwrap_or_else(|error| panic!("real checkpoint preparation failed: {}", error.reason));
        let output = output_ckpt.asset_dir.clone();

        let marker = fs::read_to_string(output.join(".complete")).unwrap();
        assert!(marker.contains(&format!(
            "layout={}\n",
            NativeGgufFamily::Qwen35Moe.layout()
        )));

        let config: serde_json::Value =
            serde_json::from_slice(&fs::read(output.join("config.json")).unwrap()).unwrap();
        assert_eq!(config["model_type"], serde_json::json!("qwen3_5_moe"));
        assert_eq!(config["qwen35_gguf_gdn_layout"], serde_json::json!("tiled"));
        assert_eq!(config["num_experts"], serde_json::json!(256));
        assert_eq!(
            config["quantization"]["language_model.model.layers.0.mlp.switch_mlp.gate_proj"]["mode"],
            serde_json::json!("q4k")
        );

        let gguf = parse_gguf(&input).unwrap();
        // The repack is rank-agnostic: an imported expert stack keeps the
        // source tensor's leading axes and only the innermost one changes to
        // the format's packed width.
        let packed_shape = |source: &str| -> Vec<i64> {
            let tensor = gguf
                .tensors
                .iter()
                .find(|tensor| tensor.name == source)
                .unwrap_or_else(|| panic!("{source} missing from the header"));
            let format = tensor.tensor_type.k_quant_format().expect("K-quant source");
            let mut shape = tensor.mlx_shape();
            let k = *shape.last().unwrap() as usize;
            *shape.last_mut().unwrap() = format.weight_cols(k) as i64;
            shape
        };

        let preload =
            crate::utils::gguf_import::GgufPreload::load(&output_ckpt.preload_input(false))
                .unwrap();
        let params = preload.main;
        let shape = |key: &str| {
            params
                .get(key)
                .unwrap_or_else(|| panic!("{key} missing from the GGUF preload"))
                .shape()
                .unwrap()
                .to_vec()
        };
        assert_eq!(
            shape("model.layers.0.mlp.switch_mlp.gate_proj.weight"),
            vec![256, 512, 256]
        );
        assert_eq!(
            shape("model.layers.0.mlp.switch_mlp.gate_proj.weight"),
            packed_shape("blk.0.ffn_gate_exps.weight")
        );
        assert_eq!(
            shape("model.layers.0.mlp.switch_mlp.down_proj.weight"),
            packed_shape("blk.0.ffn_down_exps.weight")
        );
        assert_eq!(
            shape("model.layers.0.mlp.gate.weight"),
            gguf.tensors
                .iter()
                .find(|tensor| tensor.name == "blk.0.ffn_gate_inp.weight")
                .unwrap()
                .mlx_shape()
        );
        // llama.cpp's bare `[hidden]` vector lands as the `Linear(hidden, 1)`
        // row the MoE block expects.
        assert_eq!(
            shape("model.layers.0.mlp.shared_expert_gate.weight"),
            vec![1, 2048]
        );
        assert_eq!(
            params["model.layers.0.mlp.switch_mlp.gate_proj.weight"]
                .dtype()
                .unwrap(),
            DType::Uint32
        );
        assert_eq!(
            params["model.layers.0.mlp.switch_mlp.gate_proj.scales"]
                .dtype()
                .unwrap(),
            DType::Uint8
        );
        assert_eq!(
            params["model.layers.0.mlp.switch_mlp.down_proj.scales"]
                .dtype()
                .unwrap(),
            DType::Uint8
        );
        assert!(params.contains_key("model.layers.3.self_attn.q_proj.weight"));
        assert!(params.contains_key("model.layers.0.linear_attn.A_log"));
    }

    #[test]
    fn qwen35_exact_header_geometry_synthesizes_runtime_fields_and_layer_pattern() {
        let metadata = HashMap::from([
            (
                "general.architecture".to_string(),
                GgufMetaValue::String("qwen35".to_string()),
            ),
            ("qwen35.block_count".to_string(), GgufMetaValue::Uint32(65)),
            (
                "qwen35.attention.key_length".to_string(),
                GgufMetaValue::Uint32(256),
            ),
            (
                "qwen35.rope.dimension_count".to_string(),
                GgufMetaValue::Uint32(64),
            ),
            (
                "qwen35.ssm.state_size".to_string(),
                GgufMetaValue::Uint32(128),
            ),
            (
                "qwen35.ssm.inner_size".to_string(),
                GgufMetaValue::Uint32(6144),
            ),
            (
                "qwen35.ssm.time_step_rank".to_string(),
                GgufMetaValue::Uint32(48),
            ),
            (
                "qwen35.ssm.group_count".to_string(),
                GgufMetaValue::Uint32(16),
            ),
            (
                "qwen35.ssm.conv_kernel".to_string(),
                GgufMetaValue::Uint32(4),
            ),
            (
                "qwen35.full_attention_interval".to_string(),
                GgufMetaValue::Uint32(4),
            ),
            (
                "tokenizer.ggml.bos_token_id".to_string(),
                GgufMetaValue::Uint32(151643),
            ),
            (
                "tokenizer.ggml.eos_token_id".to_string(),
                GgufMetaValue::Uint32(151645),
            ),
        ]);

        validate_qwen35_standalone_geometry(&metadata).unwrap();
        let mut config = extract_config(&metadata).unwrap();
        apply_qwen35_inline_mtp_config(&mut config, Some(64));
        assert_eq!(config["num_hidden_layers"], serde_json::json!(64));
        assert_eq!(config["linear_num_value_heads"], serde_json::json!(48));
        assert_eq!(config["linear_num_key_heads"], serde_json::json!(16));
        assert_eq!(config["linear_key_head_dim"], serde_json::json!(128));
        assert_eq!(config["linear_value_head_dim"], serde_json::json!(128));
        assert_eq!(config["linear_conv_kernel_dim"], serde_json::json!(4));
        assert_eq!(config["full_attention_interval"], serde_json::json!(4));
        assert_eq!(config["partial_rotary_factor"], serde_json::json!(0.25));
        assert_eq!(config["bos_token_id"], serde_json::json!(151643));
        assert_eq!(config["eos_token_id"], serde_json::json!(151645));
        let layer_types = config["layer_types"].as_array().unwrap();
        assert_eq!(layer_types.len(), 64);
        assert_eq!(layer_types[0], serde_json::json!("linear_attention"));
        assert_eq!(layer_types[3], serde_json::json!("full_attention"));
        assert_eq!(layer_types[63], serde_json::json!("full_attention"));
    }

    #[test]
    fn qwen35_standalone_geometry_fails_closed_when_missing_or_inconsistent() {
        let mut metadata = HashMap::from([
            (
                "general.architecture".to_string(),
                GgufMetaValue::String("qwen35".to_string()),
            ),
            (
                "qwen35.ssm.state_size".to_string(),
                GgufMetaValue::Uint32(128),
            ),
        ]);
        let missing = validate_qwen35_standalone_geometry(&metadata).unwrap_err();
        assert!(missing.reason.contains("qwen35.ssm.inner_size"));

        metadata.extend([
            (
                "qwen35.ssm.inner_size".to_string(),
                GgufMetaValue::Uint32(6145),
            ),
            (
                "qwen35.ssm.time_step_rank".to_string(),
                GgufMetaValue::Uint32(48),
            ),
            (
                "qwen35.ssm.group_count".to_string(),
                GgufMetaValue::Uint32(16),
            ),
            (
                "qwen35.ssm.conv_kernel".to_string(),
                GgufMetaValue::Uint32(4),
            ),
            (
                "qwen35.full_attention_interval".to_string(),
                GgufMetaValue::Uint32(4),
            ),
        ]);
        let inconsistent = validate_qwen35_standalone_geometry(&metadata).unwrap_err();
        assert!(inconsistent.reason.contains("ssm.inner_size=6145"));
        assert!(
            inconsistent
                .reason
                .contains("128) * ssm.time_step_rank (48) = 6144")
        );

        metadata.insert(
            "qwen35.ssm.inner_size".to_string(),
            GgufMetaValue::Uint32(6144),
        );
        metadata.remove("qwen35.ssm.time_step_rank");
        validate_qwen35_standalone_geometry(&metadata).unwrap();
        let config = extract_config(&metadata).unwrap();
        assert_eq!(config["linear_num_value_heads"], serde_json::json!(48));

        metadata.insert(
            "qwen35.ssm.inner_size".to_string(),
            GgufMetaValue::Uint32(6145),
        );
        let not_divisible = validate_qwen35_standalone_geometry(&metadata).unwrap_err();
        assert!(
            not_divisible
                .reason
                .contains("cannot derive the value-head count")
        );
        assert!(not_divisible.reason.contains("is not divisible"));
    }

    #[test]
    fn native_gguf_cache_root_prefers_override_then_application_cache() {
        let override_root = PathBuf::from("/override");
        let xdg = PathBuf::from("/xdg");
        let home = PathBuf::from("/home/tester");
        let temp = PathBuf::from("/tmp/tester");
        assert_eq!(
            native_gguf_cache_candidates_from(
                Some(override_root.clone()),
                Some(xdg.clone()),
                Some(home.clone()),
                temp.clone(),
            ),
            vec![override_root]
        );
        assert_eq!(
            native_gguf_cache_candidates_from(None, Some(xdg), Some(home.clone()), temp.clone())[0],
            PathBuf::from("/xdg/mlx-node/native-gguf")
        );
        let without_xdg = native_gguf_cache_candidates_from(None, None, Some(home), temp.clone());
        #[cfg(target_os = "macos")]
        assert_eq!(
            without_xdg[0],
            PathBuf::from("/home/tester/Library/Caches/mlx-node/native-gguf")
        );
        #[cfg(not(target_os = "macos"))]
        assert_eq!(
            without_xdg[0],
            PathBuf::from("/home/tester/.cache/mlx-node/native-gguf")
        );
        assert_eq!(without_xdg.last(), Some(&temp.join("mlx-node/native-gguf")));
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn qwen35_native_prepare_never_writes_beside_read_only_source() {
        use std::os::unix::fs::PermissionsExt;

        let root = std::env::temp_dir().join(format!(
            "mlx-node-qwen35-read-only-source-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let source = root.join("source");
        let cache_root = root.join("cache");
        fs::create_dir_all(&source).unwrap();
        fs::write(source.join("config.json"), r#"{"model_type":"qwen3_5"}"#).unwrap();
        let input = source.join("model.gguf");
        fs::write(
            &input,
            build_minimal_gguf(
                &[
                    (
                        "general.architecture",
                        GgufMetaValue::String("qwen35".to_string()),
                    ),
                    ("qwen35.block_count", GgufMetaValue::Uint32(1)),
                    ("qwen35.full_attention_interval", GgufMetaValue::Uint32(4)),
                ],
                &[("output_norm.weight", &[1], GgufTensorType::BF16, &[0, 0])],
            ),
        )
        .unwrap();
        fs::set_permissions(&source, fs::Permissions::from_mode(0o555)).unwrap();
        let prepared = prepare_qwen35_asset_dir_for_test(&input, &cache_root).await;
        fs::set_permissions(&source, fs::Permissions::from_mode(0o755)).unwrap();
        let output = prepared.unwrap();

        assert!(output.starts_with(cache_root.canonicalize().unwrap()));
        assert!(!source.join(".mlx-node-native").exists());
        assert!(output.join("gguf-source.json").is_file());
        assert!(!output.join("model.safetensors").exists());
        fs::remove_dir_all(root).ok();
    }

    #[tokio::test]
    async fn qwen35_native_cache_tracks_source_asset_presence_and_contents() {
        let root = std::env::temp_dir().join(format!(
            "mlx-node-qwen35-assets-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir_all(&root).unwrap();
        let input = root.join("model.gguf");
        fs::write(
            &input,
            build_minimal_gguf(
                &[
                    (
                        "general.architecture",
                        GgufMetaValue::String("qwen35".to_string()),
                    ),
                    ("qwen35.block_count", GgufMetaValue::Uint32(1)),
                    ("qwen35.ssm.state_size", GgufMetaValue::Uint32(2)),
                    ("qwen35.ssm.inner_size", GgufMetaValue::Uint32(4)),
                    ("qwen35.ssm.time_step_rank", GgufMetaValue::Uint32(2)),
                    ("qwen35.ssm.group_count", GgufMetaValue::Uint32(1)),
                    ("qwen35.ssm.conv_kernel", GgufMetaValue::Uint32(4)),
                    ("qwen35.full_attention_interval", GgufMetaValue::Uint32(1)),
                ],
                &[("output_norm.weight", &[1], GgufTensorType::BF16, &[0, 0])],
            ),
        )
        .unwrap();
        let cache_root = root.join("native-cache");

        let standalone = prepare_qwen35_asset_dir_for_test(&input, &cache_root)
            .await
            .unwrap();
        fs::write(
            root.join("config.json"),
            r#"{"model_type":"qwen3_5","asset_sentinel":1}"#,
        )
        .unwrap();
        let added = prepare_qwen35_asset_dir_for_test(&input, &cache_root)
            .await
            .unwrap();
        fs::write(
            root.join("config.json"),
            r#"{"model_type":"qwen3_5","asset_sentinel":2}"#,
        )
        .unwrap();
        let edited_same_size = prepare_qwen35_asset_dir_for_test(&input, &cache_root)
            .await
            .unwrap();

        assert_ne!(
            standalone, added,
            "adding config.json must change the cache key"
        );
        assert_ne!(
            added, edited_same_size,
            "same-size asset edits must change the key"
        );
        let config: serde_json::Value =
            serde_json::from_slice(&fs::read(edited_same_size.join("config.json")).unwrap())
                .unwrap();
        assert_eq!(config["asset_sentinel"], serde_json::json!(2));
        fs::remove_dir_all(root).ok();
    }

    fn install_post_plan_test_hook(input: &Path, hook: fn(&Path)) -> PathBuf {
        let input = input.canonicalize().unwrap();
        NATIVE_GGUF_POST_PLAN_TEST_HOOKS
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(input.clone(), hook);
        input
    }

    fn remove_post_plan_test_hook(input: &Path) {
        NATIVE_GGUF_POST_PLAN_TEST_HOOKS
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove(input);
    }

    fn assert_no_completed_native_entries(cache_root: &Path) {
        let completed: Vec<PathBuf> = fs::read_dir(cache_root)
            .unwrap()
            .flatten()
            .map(|entry| entry.path())
            .filter(|path| path.join(".complete").is_file())
            .collect();
        assert!(
            completed.is_empty(),
            "planning race published completed entries: {completed:?}"
        );
    }

    #[tokio::test]
    async fn qwen35_native_cache_rejects_config_change_during_import_planning() {
        fn replace_config(input: &Path) {
            let path = input.parent().unwrap().join("config.json");
            let mut config: serde_json::Value =
                serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
            assert_eq!(config["asset_sentinel"], serde_json::json!(1));
            config["asset_sentinel"] = serde_json::json!(2);
            fs::write(path, serde_json::to_vec_pretty(&config).unwrap()).unwrap();
        }

        let root = std::env::temp_dir().join(format!(
            "mlx-node-qwen35-plan-config-race-{}",
            uuid::Uuid::new_v4()
        ));
        let source = root.join("source");
        let cache_root = root.join("cache");
        let fixture = write_import_fixture("qwen35-dense-tied", &source);
        let config_path = source.join("config.json");
        let mut config_a: serde_json::Value =
            serde_json::from_slice(&fs::read(&config_path).unwrap()).unwrap();
        config_a["asset_sentinel"] = serde_json::json!(1);
        fs::write(&config_path, serde_json::to_vec_pretty(&config_a).unwrap()).unwrap();
        let mut config_b = config_a.clone();
        config_b["asset_sentinel"] = serde_json::json!(2);
        assert_eq!(
            crate::engine::checkpoint_source::t64_prefixes(&config_a),
            crate::engine::checkpoint_source::t64_prefixes(&config_b),
            "the race fixture must not make check_asset_config reject the mismatch"
        );

        let hook_input = install_post_plan_test_hook(&fixture.main, replace_config);
        let outcome =
            prepare_gguf_assets_in(&fixture.main, NativeGgufFamily::Qwen35, &cache_root).await;
        remove_post_plan_test_hook(&hook_input);
        let error = match outcome {
            Ok(checkpoint) => {
                native_gguf_unlease_in_use(&checkpoint.asset_dir);
                fs::remove_dir_all(&root).ok();
                panic!("config replacement during planning must be rejected");
            }
            Err(error) => error,
        };
        assert!(
            error
                .reason
                .contains("changed during native import planning; retry the load"),
            "unexpected error: {}",
            error.reason
        );
        assert_no_completed_native_entries(&cache_root);
        let live_config: serde_json::Value =
            serde_json::from_slice(&fs::read(&config_path).unwrap()).unwrap();
        assert_eq!(live_config, config_b);

        let retried = prepare_gguf_assets_in(&fixture.main, NativeGgufFamily::Qwen35, &cache_root)
            .await
            .unwrap();
        retried.check_asset_config().unwrap();
        let cached_config: serde_json::Value =
            serde_json::from_slice(&fs::read(retried.asset_dir.join("config.json")).unwrap())
                .unwrap();
        assert_eq!(cached_config["asset_sentinel"], serde_json::json!(2));
        let asset_digest = qwen35_native_asset_digest(&source).unwrap();
        let marker = fs::read_to_string(retried.asset_dir.join(".complete")).unwrap();
        assert!(marker.contains(&format!("assets_sha256={asset_digest}\n")));
        native_gguf_unlease_in_use(&retried.asset_dir);
        fs::remove_dir_all(root).ok();
    }

    #[tokio::test]
    async fn qwen35_native_cache_rejects_asset_set_change_during_import_planning() {
        fn add_generation_config(input: &Path) {
            fs::write(
                input.parent().unwrap().join("generation_config.json"),
                r#"{"eos_token_id":17}"#,
            )
            .unwrap();
        }

        let root = std::env::temp_dir().join(format!(
            "mlx-node-qwen35-plan-assets-race-{}",
            uuid::Uuid::new_v4()
        ));
        let source = root.join("source");
        let cache_root = root.join("cache");
        let fixture = write_import_fixture("qwen35-dense-tied", &source);
        assert!(!source.join("generation_config.json").exists());

        let hook_input = install_post_plan_test_hook(&fixture.main, add_generation_config);
        let outcome =
            prepare_gguf_assets_in(&fixture.main, NativeGgufFamily::Qwen35, &cache_root).await;
        remove_post_plan_test_hook(&hook_input);
        let error = match outcome {
            Ok(checkpoint) => {
                native_gguf_unlease_in_use(&checkpoint.asset_dir);
                fs::remove_dir_all(&root).ok();
                panic!("runtime asset discovery changes must be rejected");
            }
            Err(error) => error,
        };
        assert!(
            error
                .reason
                .contains("changed during native import planning; retry the load"),
            "unexpected error: {}",
            error.reason
        );
        assert_no_completed_native_entries(&cache_root);

        let retried = prepare_gguf_assets_in(&fixture.main, NativeGgufFamily::Qwen35, &cache_root)
            .await
            .unwrap();
        assert_eq!(
            fs::read(retried.asset_dir.join("generation_config.json")).unwrap(),
            br#"{"eos_token_id":17}"#
        );
        native_gguf_unlease_in_use(&retried.asset_dir);
        fs::remove_dir_all(root).ok();
    }

    #[tokio::test]
    async fn qwen35_native_cache_key_separates_sanitized_source_name_collisions() {
        let root = std::env::temp_dir().join(format!(
            "mlx-node-qwen35-source-key-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir_all(&root).unwrap();
        fs::write(root.join("config.json"), r#"{"model_type":"qwen3_5"}"#).unwrap();
        let metadata = [
            (
                "general.architecture",
                GgufMetaValue::String("qwen35".to_string()),
            ),
            ("qwen35.block_count", GgufMetaValue::Uint32(1)),
            ("qwen35.full_attention_interval", GgufMetaValue::Uint32(4)),
        ];
        let left_input = root.join("model!.gguf");
        let right_input = root.join("model?.gguf");
        fs::write(
            &left_input,
            build_minimal_gguf(
                &metadata,
                &[("output_norm.weight", &[1], GgufTensorType::BF16, &[0, 0])],
            ),
        )
        .unwrap();
        fs::write(
            &right_input,
            build_minimal_gguf(
                &metadata,
                &[("output_norm.weight", &[1], GgufTensorType::BF16, &[1, 0])],
            ),
        )
        .unwrap();
        let shared_modified = fs::metadata(&left_input).unwrap().modified().unwrap();
        OpenOptions::new()
            .write(true)
            .open(&right_input)
            .unwrap()
            .set_times(fs::FileTimes::new().set_modified(shared_modified))
            .unwrap();
        assert_eq!(
            fs::metadata(&left_input).unwrap().len(),
            fs::metadata(&right_input).unwrap().len()
        );
        assert_eq!(
            fs::metadata(&left_input).unwrap().modified().unwrap(),
            fs::metadata(&right_input).unwrap().modified().unwrap()
        );
        let cache_root = root.join("native-cache");

        let left = prepare_qwen35_asset_dir_for_test(&left_input, &cache_root)
            .await
            .unwrap();
        let right = prepare_qwen35_asset_dir_for_test(&right_input, &cache_root)
            .await
            .unwrap();
        assert_ne!(
            left, right,
            "canonical source identity must participate in the key"
        );
        let left_marker = fs::read_to_string(left.join(".complete")).unwrap();
        let right_marker = fs::read_to_string(right.join(".complete")).unwrap();
        let source_line = |marker: &str| {
            marker
                .lines()
                .find(|line| line.starts_with("source_identity_sha256="))
                .unwrap()
                .to_string()
        };
        assert_ne!(source_line(&left_marker), source_line(&right_marker));
        fs::remove_dir_all(root).ok();
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn qwen35_native_cache_detects_same_size_same_mtime_source_replacement() {
        let root = std::env::temp_dir().join(format!(
            "mlx-node-qwen35-source-replacement-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir_all(&root).unwrap();
        fs::write(root.join("config.json"), r#"{"model_type":"qwen3_5"}"#).unwrap();
        let metadata = [
            (
                "general.architecture",
                GgufMetaValue::String("qwen35".to_string()),
            ),
            ("qwen35.block_count", GgufMetaValue::Uint32(1)),
            ("qwen35.full_attention_interval", GgufMetaValue::Uint32(4)),
        ];
        let input = root.join("model.gguf");
        let replacement = root.join("replacement.gguf");
        fs::write(
            &input,
            build_minimal_gguf(
                &metadata,
                &[("output_norm.weight", &[1], GgufTensorType::BF16, &[0, 0])],
            ),
        )
        .unwrap();
        fs::write(
            &replacement,
            build_minimal_gguf(
                &metadata,
                &[("output_norm.weight", &[1], GgufTensorType::BF16, &[1, 0])],
            ),
        )
        .unwrap();
        let original_metadata = fs::metadata(&input).unwrap();
        let original_modified = original_metadata.modified().unwrap();
        let cache_root = root.join("native-cache");
        let original = prepare_qwen35_asset_dir_for_test(&input, &cache_root)
            .await
            .unwrap();

        OpenOptions::new()
            .write(true)
            .open(&replacement)
            .unwrap()
            .set_times(fs::FileTimes::new().set_modified(original_modified))
            .unwrap();
        fs::rename(&replacement, &input).unwrap();
        let replacement_metadata = fs::metadata(&input).unwrap();
        assert_eq!(replacement_metadata.len(), original_metadata.len());
        assert_eq!(replacement_metadata.modified().unwrap(), original_modified);

        let replaced = prepare_qwen35_asset_dir_for_test(&input, &cache_root)
            .await
            .unwrap();
        assert_ne!(
            original, replaced,
            "same-size/same-mtime replacement must not reuse the prior cache"
        );
        let original_marker = fs::read_to_string(original.join(".complete")).unwrap();
        let replaced_marker = fs::read_to_string(replaced.join(".complete")).unwrap();
        let source_identity = |marker: &str| {
            marker
                .lines()
                .find(|line| line.starts_with("source_identity_sha256="))
                .unwrap()
                .to_string()
        };
        assert_ne!(
            source_identity(&original_marker),
            source_identity(&replaced_marker)
        );
        fs::remove_dir_all(root).ok();
    }

    #[cfg(unix)]
    #[test]
    fn qwen35_native_cache_lock_serializes_separate_processes() {
        let root = std::env::temp_dir().join(format!(
            "mlx-node-qwen35-process-lock-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir_all(&root).unwrap();
        let lock_path = root.join("cache.lock");
        let started_path = root.join("child.started");
        let acquired_path = root.join("child.acquired");
        let parent_lock = Qwen35NativeCacheLock::acquire(&lock_path).unwrap();

        let mut child = std::process::Command::new(std::env::current_exe().unwrap())
            .arg("--exact")
            .arg("utils::gguf::tests::qwen35_native_cache_lock_child")
            .arg("--ignored")
            .env("MLX_NODE_QWEN35_LOCK_TEST_PATH", &lock_path)
            .env("MLX_NODE_QWEN35_LOCK_TEST_STARTED", &started_path)
            .env("MLX_NODE_QWEN35_LOCK_TEST_ACQUIRED", &acquired_path)
            .spawn()
            .unwrap();

        for _ in 0..500 {
            if started_path.is_file() {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        assert!(started_path.is_file(), "child never reached the flock call");
        std::thread::sleep(std::time::Duration::from_millis(100));
        assert!(
            acquired_path.try_exists().is_ok_and(|exists| !exists),
            "child acquired the same cache-key lock while the parent still held it"
        );
        assert!(
            child.try_wait().unwrap().is_none(),
            "child exited instead of blocking on the parent lock"
        );

        drop(parent_lock);
        let status = child.wait().unwrap();
        assert!(status.success(), "lock-test child failed: {status}");
        assert!(acquired_path.is_file());
        fs::remove_dir_all(root).ok();
    }

    #[cfg(unix)]
    #[test]
    #[ignore = "helper process for qwen35_native_cache_lock_serializes_separate_processes"]
    fn qwen35_native_cache_lock_child() {
        let lock_path = PathBuf::from(
            std::env::var_os("MLX_NODE_QWEN35_LOCK_TEST_PATH").expect("lock-test child path"),
        );
        let started_path = PathBuf::from(
            std::env::var_os("MLX_NODE_QWEN35_LOCK_TEST_STARTED")
                .expect("lock-test child started path"),
        );
        let acquired_path = PathBuf::from(
            std::env::var_os("MLX_NODE_QWEN35_LOCK_TEST_ACQUIRED")
                .expect("lock-test child acquired path"),
        );
        fs::write(started_path, b"started").unwrap();
        let _lock = Qwen35NativeCacheLock::acquire(&lock_path).unwrap();
        fs::write(acquired_path, b"acquired").unwrap();
    }

    #[test]
    fn qwen35_without_nextn_keeps_full_synthesized_decoder_count() {
        let mut gguf = source_quant_fixture(&[("blk.1.attn_norm.weight", GgufTensorType::BF16)]);
        gguf.metadata.insert(
            "general.architecture".into(),
            GgufMetaValue::String("qwen35".into()),
        );
        gguf.metadata
            .insert("qwen35.block_count".into(), GgufMetaValue::Uint32(2));

        let mtp_index = qwen35_inline_mtp_index(&gguf).unwrap();
        assert_eq!(mtp_index, None);
        let mut config = extract_config(&gguf.metadata).unwrap();
        apply_qwen35_inline_mtp_config(&mut config, mtp_index);
        assert_eq!(config["num_hidden_layers"], serde_json::json!(2));
        assert!(config.get("mtp_num_hidden_layers").is_none());
        assert_eq!(
            gguf_name_to_hf_for_metadata("blk.1.attn_norm.weight", &gguf.metadata).as_deref(),
            Some("model.layers.1.input_layernorm.weight"),
            "the final non-MTP block must remain in the main decoder namespace"
        );
    }

    #[test]
    fn incomplete_qwen35_inline_mtp_group_fails_before_conversion() {
        let mut gguf =
            source_quant_fixture(&[("blk.1.nextn.eh_proj.weight", GgufTensorType::BF16)]);
        gguf.metadata.insert(
            "general.architecture".into(),
            GgufMetaValue::String("qwen35".into()),
        );
        gguf.metadata
            .insert("qwen35.block_count".into(), GgufMetaValue::Uint32(2));

        let error = qwen35_inline_mtp_index(&gguf).unwrap_err();
        assert!(error.reason.contains("inline MTP block 1 is incomplete"));
        assert!(error.reason.contains("nextn.enorm.weight"));
    }

    #[test]
    fn validated_qwen35_inline_mtp_witness_controls_final_block_remap() {
        let mut gguf = source_quant_fixture(&[
            ("blk.1.nextn.eh_proj.weight", GgufTensorType::BF16),
            ("blk.1.nextn.enorm.weight", GgufTensorType::BF16),
            ("blk.1.nextn.hnorm.weight", GgufTensorType::BF16),
            ("blk.1.nextn.shared_head_norm.weight", GgufTensorType::BF16),
            ("blk.1.attn_norm.weight", GgufTensorType::BF16),
        ]);
        gguf.metadata.insert(
            "general.architecture".into(),
            GgufMetaValue::String("qwen35".into()),
        );
        gguf.metadata
            .insert("qwen35.block_count".into(), GgufMetaValue::Uint32(2));

        let mtp_index = qwen35_inline_mtp_index(&gguf).unwrap().unwrap();
        gguf.metadata.insert(
            QWEN35_INLINE_MTP_INDEX_METADATA.into(),
            GgufMetaValue::Uint64(mtp_index),
        );
        assert_eq!(
            gguf_name_to_hf_for_metadata("blk.1.nextn.eh_proj.weight", &gguf.metadata).as_deref(),
            Some("mtp.fc.weight")
        );
        assert_eq!(
            gguf_name_to_hf_for_metadata("blk.1.attn_norm.weight", &gguf.metadata).as_deref(),
            Some("mtp.layers.0.input_layernorm.weight")
        );
    }

    #[test]
    fn test_parse_gguf_with_f32_tensor() {
        // 2x3 F32 tensor = 24 bytes
        let tensor_data: Vec<u8> = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0]
            .iter()
            .flat_map(|f| f.to_le_bytes())
            .collect();

        // GGUF dims are reversed: for a [2, 3] MLX shape, GGUF stores [3, 2]
        let data = build_minimal_gguf(
            &[],
            &[("test.weight", &[3, 2], GgufTensorType::F32, &tensor_data)],
        );

        let tmp = std::env::temp_dir().join("test_f32_tensor.gguf");
        fs::write(&tmp, &data).unwrap();

        let gguf = parse_gguf(&tmp).unwrap();
        assert_eq!(gguf.tensors.len(), 1);
        assert_eq!(gguf.tensors[0].name, "test.weight");
        assert_eq!(gguf.tensors[0].tensor_type, GgufTensorType::F32);
        // MLX shape should be reversed
        assert_eq!(gguf.tensors[0].mlx_shape(), vec![2, 3]);

        let weights = load_gguf_tensors(&tmp, &gguf, GgufLoadOptions::default()).unwrap();
        assert_eq!(weights.len(), 1);

        let arr = weights.get("test.weight").unwrap();
        assert_eq!(arr.ndim().unwrap(), 2);
        assert_eq!(arr.size().unwrap(), 6);
        assert_eq!(arr.shape_at(0).unwrap(), 2);
        assert_eq!(arr.shape_at(1).unwrap(), 3);

        let values = arr.to_float32().unwrap();
        let values_vec: Vec<f32> = values.iter().copied().collect();
        assert_eq!(values_vec, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);

        fs::remove_file(&tmp).ok();
    }

    fn pack_q6k_block(q: &[i8; 256], scales: &[i8; 16], d: f32) -> [u8; 210] {
        let mut block = [0u8; 210];
        for (value_idx, &signed) in q.iter().enumerate() {
            assert!((-32..=31).contains(&signed));
            let encoded = (i32::from(signed) + 32) as u8;
            let group32 = value_idx / 32;
            let lane = value_idx % 32;
            let group_in_half = group32 % 4;
            let ql_index = (group32 / 4) * 64 + (group_in_half % 2) * 32 + lane;
            let ql_shift = (group_in_half / 2) * 4;
            block[ql_index] |= (encoded & 0x0f) << ql_shift;

            let qh_index = 128 + (group32 / 4) * 32 + lane;
            let qh_shift = group_in_half * 2;
            block[qh_index] |= ((encoded >> 4) & 0x03) << qh_shift;
        }
        for (i, &scale) in scales.iter().enumerate() {
            block[192 + i] = scale as u8;
        }
        block[208..210].copy_from_slice(&half::f16::from_f32(d).to_bits().to_le_bytes());
        block
    }

    /// Inverse of `gguf_kquant::get_scale_min_k4` (:173): pack eight 6-bit
    /// `(sc, m)` pairs into the 12 bytes ggml stores them in. `j < 4` lands the
    /// whole 6-bit value in the low six bits of one byte; `j >= 4` splits it into
    /// a low nibble and a two-bit field stolen from the top of an earlier byte.
    fn pack_scales_min_k4(sc: &[u8; 8], m: &[u8; 8]) -> [u8; 12] {
        let mut q = [0u8; 12];
        for j in 0..4 {
            q[j] |= sc[j] & 63;
            q[j + 4] |= m[j] & 63;
        }
        for j in 4..8 {
            q[j + 4] |= (sc[j] & 0x0f) | ((m[j] & 0x0f) << 4);
            q[j - 4] |= ((sc[j] >> 4) & 0x03) << 6;
            q[j] |= ((m[j] >> 4) & 0x03) << 6;
        }
        q
    }

    /// Inverse of `gguf_kquant::q4k_code` (:276): lay 256 four-bit codes into a
    /// Q4_K super-block. Byte `bi` of `qs` holds the low nibble of value
    /// `64*(bi/32)+(bi%32)` and the high nibble of that value plus 32.
    fn pack_q4k_block(
        codes: &[u8; 256],
        sc: &[u8; 8],
        m: &[u8; 8],
        d: f32,
        dmin: f32,
    ) -> [u8; 144] {
        let mut block = [0u8; 144];
        block[0..2].copy_from_slice(&half::f16::from_f32(d).to_bits().to_le_bytes());
        block[2..4].copy_from_slice(&half::f16::from_f32(dmin).to_bits().to_le_bytes());
        block[4..16].copy_from_slice(&pack_scales_min_k4(sc, m));
        for bi in 0..128 {
            let half = bi / 32;
            let lane = bi % 32;
            let lo = codes[64 * half + lane] & 0x0f;
            let hi = codes[64 * half + 32 + lane] & 0x0f;
            block[16 + bi] = lo | (hi << 4);
        }
        block
    }

    /// Inverse of `gguf_kquant::q5k_code` (:288): Q4_K's low-nibble layout plus a
    /// fifth bit plane in `qh`, indexed by lane with bit `2*(v/64) + (v%64>=32)`.
    fn pack_q5k_block(
        codes: &[u8; 256],
        sc: &[u8; 8],
        m: &[u8; 8],
        d: f32,
        dmin: f32,
    ) -> [u8; 176] {
        let mut block = [0u8; 176];
        block[0..2].copy_from_slice(&half::f16::from_f32(d).to_bits().to_le_bytes());
        block[2..4].copy_from_slice(&half::f16::from_f32(dmin).to_bits().to_le_bytes());
        block[4..16].copy_from_slice(&pack_scales_min_k4(sc, m));
        for (v, &code) in codes.iter().enumerate() {
            let lane = v % 32;
            let bit = 2 * (v / 64) + usize::from(v % 64 >= 32);
            block[16 + lane] |= ((code >> 4) & 1) << bit;
        }
        for bi in 0..128 {
            let half = bi / 32;
            let lane = bi % 32;
            let lo = codes[64 * half + lane] & 0x0f;
            let hi = codes[64 * half + 32 + lane] & 0x0f;
            block[48 + bi] = lo | (hi << 4);
        }
        block
    }

    /// Recover `count` codes from MLX's LSB-first `bits`-wide `.weight` stream —
    /// the inverse of `gguf_kquant::BitPacker`. Codes straddle uint32 words for
    /// bits 5 and 6, so a bit cursor is required; `packed |= code << (i*bits)`
    /// would only unpack the 4-bit case.
    fn unpack_lsb_codes(weight: &[u32], bits: usize, count: usize) -> Vec<u32> {
        let mask = (1u64 << bits) - 1;
        let mut codes = Vec::with_capacity(count);
        let mut acc = 0u64;
        let mut nbits = 0u32;
        let mut wi = 0usize;
        for _ in 0..count {
            while nbits < bits as u32 {
                acc |= u64::from(weight[wi]) << nbits;
                wi += 1;
                nbits += 32;
            }
            codes.push((acc & mask) as u32);
            acc >>= bits;
            nbits -= bits as u32;
        }
        codes
    }

    /// Import a single hand-built K-quant super-block through the production
    /// loader with the K-quant import on, returning its `.weight`/`.scales`/
    /// `.biases` triple.
    fn load_single_kquant_block(ty: GgufTensorType, block: &[u8]) -> HashMap<String, MxArray> {
        let data = build_minimal_gguf(&[], &[("blk.0.ffn_down.weight", &[256, 1], ty, block)]);
        let tmp = std::env::temp_dir().join(format!(
            "mlx-node-kquant-roundtrip-{}-{}.gguf",
            ty.name(),
            std::process::id()
        ));
        fs::write(&tmp, data).unwrap();
        let gguf = parse_gguf(&tmp).unwrap();
        let weights = load_gguf_tensors(
            &tmp,
            &gguf,
            GgufLoadOptions {
                verbose: false,
                import_k_quants: true,
            },
        )
        .unwrap();
        fs::remove_file(&tmp).ok();
        weights
    }

    /// Hand-build one ggml `block_q5_1`: f16 `d`, f16 `m`, 4 high-bit bytes,
    /// 16 nibble bytes — the layout Unsloth's UD recipes put the expert down
    /// projections in.
    fn pack_q5_1_block(codes: &[u8; 32], d: f32, m: f32) -> [u8; 24] {
        let mut block = [0u8; 24];
        block[0..2].copy_from_slice(&half::f16::from_f32(d).to_le_bytes());
        block[2..4].copy_from_slice(&half::f16::from_f32(m).to_le_bytes());
        let mut qh = 0u32;
        for j in 0..16 {
            assert!(codes[j] < 32 && codes[j + 16] < 32, "5-bit codes only");
            // Low nibble of `qs[j]` holds value `j`, its high nibble value
            // `j + 16`; the fifth bit of each lives in `qh` at the same index.
            block[8 + j] = (codes[j] & 0x0F) | ((codes[j + 16] & 0x0F) << 4);
            qh |= u32::from((codes[j] >> 4) & 1) << j;
            qh |= u32::from((codes[j + 16] >> 4) & 1) << (j + 16);
        }
        block[4..8].copy_from_slice(&qh.to_le_bytes());
        block
    }

    /// A Q5_1 block repacks losslessly: the 5-bit codes survive value-for-value
    /// in MLX's LSB-first stream and `d`/`m` become the affine scale/bias, so
    /// MLX's affine dequantize at (group 32, 5 bits) reproduces `d*q + m`
    /// exactly.
    #[test]
    fn q5_1_import_round_trips_codes_scales_biases_and_values() {
        let mut codes = [0u8; 32];
        for (v, code) in codes.iter_mut().enumerate() {
            // Spans both nibble halves and both `qh` bit ranges, so a
            // half-swap or a missing fifth bit cannot pass.
            *code = ((v as u32 * 7 + 3) % 32) as u8;
        }
        let block = pack_q5_1_block(&codes, 0.5, -0.25);
        // 256 values is eight 32-value blocks, each a whole number of words.
        let payload: Vec<u8> = (0..8).flat_map(|_| block.iter().copied()).collect();
        let weights = load_single_kquant_block(GgufTensorType::Q5_1, &payload);

        let weight = weights.get("blk.0.ffn_down.weight").expect("packed weight");
        assert_eq!(weight.dtype().unwrap(), DType::Uint32);
        // 256 values at 5 bits = 40 uint32 words.
        assert_eq!(weight.shape().unwrap().to_vec(), vec![1, 40]);
        let packed: Vec<u32> = weight.to_uint32().unwrap().iter().copied().collect();
        let want_codes: Vec<u32> = (0..8)
            .flat_map(|_| codes.iter().map(|&c| u32::from(c)))
            .collect();
        assert_eq!(unpack_lsb_codes(&packed, 5, 256), want_codes);

        let scales = weights.get("blk.0.ffn_down.scales").expect("scales");
        assert_eq!(scales.dtype().unwrap(), DType::Float16);
        assert_eq!(scales.shape().unwrap().to_vec(), vec![1, 8]);
        assert_eq!(
            scales.to_uint16_native().unwrap(),
            vec![half::f16::from_f32(0.5).to_bits(); 8]
        );
        // Q5_1 stores a real per-block minimum, so its group keeps a `.biases`
        // companion (unlike the symmetric Q4_0/Q8_0 forms).
        let biases = weights.get("blk.0.ffn_down.biases").expect("biases");
        assert_eq!(biases.dtype().unwrap(), DType::Float16);
        assert_eq!(
            biases.to_uint16_native().unwrap(),
            vec![half::f16::from_f32(-0.25).to_bits(); 8]
        );

        // The value contract: MLX's own affine dequantize must reproduce
        // `d * q + m` for every code, which is what makes this repack
        // lossless rather than an approximation.
        let dequantized = dequantize_affine(
            &weights["blk.0.ffn_down.weight"],
            &weights["blk.0.ffn_down.scales"],
            &weights["blk.0.ffn_down.biases"],
            5,
            32,
        );
        let want: Vec<f32> = (0..8)
            .flat_map(|_| {
                let d = half::f16::from_f32(0.5).to_f32();
                let m = half::f16::from_f32(-0.25).to_f32();
                codes.iter().map(move |&q| d * f32::from(q) + m)
            })
            .collect();
        assert_eq!(dequantized, want);
    }

    /// Dequantize an MLX affine group through the same FFI the loaders use.
    fn dequantize_affine(
        weight: &MxArray,
        scales: &MxArray,
        biases: &MxArray,
        bits: u32,
        group_size: usize,
    ) -> Vec<f32> {
        let mode = std::ffi::CString::new("affine").unwrap();
        let handle = unsafe {
            mlx_sys::mlx_dequantize(
                weight.as_raw_ptr(),
                scales.as_raw_ptr(),
                biases.as_raw_ptr(),
                group_size as i32,
                bits as i32,
                -1,
                mode.as_ptr(),
            )
        };
        assert!(!handle.is_null(), "affine dequantize failed");
        let array = MxArray::from_handle(handle, "q5_1_dequant").unwrap();
        array.eval();
        array.to_float32().unwrap().to_vec()
    }

    /// llama.cpp's sparse Gemma4 names map onto the router/expert namespace the
    /// loader reads, including the two `.scale` buffers whose HF names are not
    /// an infix rewrite of their GGUF ones.
    #[test]
    fn gemma4_sparse_rename_table_covers_router_and_expert_stacks() {
        let metadata = HashMap::from([(
            "general.architecture".to_string(),
            GgufMetaValue::String("gemma4".to_string()),
        )]);

        for (gguf_name, hf) in [
            (
                "blk.0.ffn_gate_inp.weight",
                "model.layers.0.router.proj.weight",
            ),
            ("blk.0.ffn_gate_inp.scale", "model.layers.0.router.scale"),
            (
                "blk.0.ffn_down_exps.scale",
                "model.layers.0.router.per_expert_scale",
            ),
            (
                "blk.0.ffn_gate_up_exps.weight",
                "model.layers.0.experts.gate_up_proj.weight",
            ),
            (
                "blk.0.ffn_gate_up_exps.scales",
                "model.layers.0.experts.gate_up_proj.scales",
            ),
            (
                "blk.0.ffn_down_exps.weight",
                "model.layers.0.experts.down_proj.weight",
            ),
            // The `.scales` sidecar shares its prefix with the `.scale`
            // buffer, so the buffer's rule must not touch it.
            (
                "blk.0.ffn_down_exps.scales",
                "model.layers.0.experts.down_proj.scales",
            ),
            (
                "blk.0.ffn_down_exps.biases",
                "model.layers.0.experts.down_proj.biases",
            ),
            // The dense Gemma4 projections keep their existing mapping.
            (
                "blk.0.ffn_gate.weight",
                "model.layers.0.mlp.gate_proj.weight",
            ),
            (
                "blk.0.ffn_down.weight",
                "model.layers.0.mlp.down_proj.weight",
            ),
        ] {
            assert_eq!(
                gguf_name_to_hf_for_metadata(gguf_name, &metadata).as_deref(),
                Some(hf),
                "{gguf_name} must map to {hf}"
            );
        }
    }

    /// A 3-D Q5_1 expert stack becomes an affine 5-bit group in the written
    /// quantization metadata, and the loader's affine switch builder accepts
    /// that group at the real ggml geometry (group 32, 5 bits).
    #[test]
    fn q5_1_expert_stack_publishes_affine_five_bit_metadata_the_loader_accepts() {
        let mut gguf = source_quant_fixture(&[
            ("blk.0.ffn_down_exps.weight", GgufTensorType::Q5_1),
            // The real UD recipe mixes formats, which is what makes the writer
            // spell out an entry per tensor instead of one top-level triple.
            ("blk.0.ffn_gate_up_exps.weight", GgufTensorType::Q4K),
            ("blk.1.ffn_down_exps.weight", GgufTensorType::Q8_0),
        ]);
        gguf.metadata.insert(
            "general.architecture".into(),
            GgufMetaValue::String("gemma4".into()),
        );
        gguf.metadata
            .insert("gemma4.expert_count".into(), GgufMetaValue::Uint32(2));

        let quant = preserved_source_quantization(&gguf, true, &std::collections::BTreeSet::new())
            .unwrap()
            .expect("a Q5_1 tensor must publish a quantization block");
        let entry = &quant["language_model.model.layers.0.experts.down_proj"];
        assert_eq!(entry["bits"], serde_json::json!(5));
        assert_eq!(entry["group_size"], serde_json::json!(32));
        assert_eq!(entry["mode"], serde_json::json!("affine"));
        assert!(
            entry.get(SYMMETRIC_ZERO_POINT_KEY).is_none(),
            "Q5_1 stores a real per-block minimum; it is not symmetric"
        );

        let (_, _, _, per_layer) =
            crate::models::quant_dispatch::parse_quant_settings(Some(&quant), 4, 64)
                .expect("the published block must parse");
        let plq = per_layer["layers.0.experts.down_proj"];
        assert_eq!(plq.bits, 5);
        assert_eq!(plq.group_size, 32);
        assert_eq!(
            plq.mode,
            crate::models::quant_dispatch::PerLayerMode::Affine
        );

        // Real ggml geometry: K = 256 → 5-bit codes pack into 40 words.
        let mut params: HashMap<String, MxArray> = HashMap::new();
        params.insert(
            "layers.0.experts.down_proj.weight".to_string(),
            MxArray::from_uint32(&[0u32; 2 * 4 * 40], &[2, 4, 40]).expect("packed experts"),
        );
        params.insert(
            "layers.0.experts.down_proj.scales".to_string(),
            MxArray::from_float16(&[half::f16::from_f32(0.5).to_bits(); 2 * 4 * 8], &[2, 4, 8])
                .expect("expert scales"),
        );
        params.insert(
            "layers.0.experts.down_proj.biases".to_string(),
            MxArray::from_float16(&[half::f16::from_f32(-0.25).to_bits(); 2 * 4], &[2, 4, 1])
                .expect("expert biases"),
        );
        // The guards the Gemma4 loader runs before its switch builders must all
        // accept the group the importer wrote: float sidecars for an affine
        // mode, and a `.biases` companion (affine dequantize requires one).
        crate::models::quant_dispatch::ensure_kquant_storage_resolves_kquant(
            &params,
            "layers.0.experts.down_proj",
            plq.mode,
            "gemma4",
        )
        .expect("float-only affine sidecars must not read as K-quant storage");
        crate::models::quant_dispatch::ensure_affine_biases_present(
            &params,
            "layers.0.experts.down_proj",
            plq.mode,
            "gemma4",
        )
        .expect("Q5_1 keeps its stored minimum as the group's .biases");
        let built = crate::models::gemma4::quantized_linear::try_build_quantized_switch_linear(
            &params,
            "layers.0.experts.down_proj",
            plq.group_size,
            plq.bits,
        );
        assert!(
            built.is_some(),
            "an affine 5-bit expert stack must build through the Gemma4 switch builder"
        );
    }

    /// Real-file oracle for `unsloth/gemma-4-26B-A4B-it-GGUF`
    /// (`gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf`): the sparse Gemma4 header must map
    /// into the router/expert namespace with nothing left behind.
    #[test]
    #[ignore = "requires the official Gemma4 26B-A4B GGUF (MLX_TEST_GEMMA4_SPARSE_GGUF)"]
    fn real_gemma4_sparse_descriptors_map_into_the_runtime_namespace() {
        let input = std::env::var("MLX_TEST_GEMMA4_SPARSE_GGUF")
            .expect("set MLX_TEST_GEMMA4_SPARSE_GGUF to the UD-Q4_K_XL checkpoint");
        let gguf = parse_gguf(Path::new(&input)).expect("real GGUF header must parse");

        let mut mapped = std::collections::BTreeSet::new();
        for tensor in &gguf.tensors {
            let Some(hf) = gguf_name_to_hf_for_metadata(&tensor.name, &gguf.metadata) else {
                continue;
            };
            assert!(
                mapped.insert(hf.clone()),
                "{hf} is produced by two source tensors"
            );
        }
        // Only the derived RoPE frequency table is dropped.
        assert_eq!(mapped.len(), gguf.tensors.len() - 1);

        let block_count = gguf
            .metadata
            .get("gemma4.block_count")
            .and_then(GgufMetaValue::as_u64)
            .expect("block_count") as usize;
        for layer in 0..block_count {
            let prefix = format!("model.layers.{layer}");
            for suffix in [
                "router.proj.weight",
                "router.scale",
                "router.per_expert_scale",
                "experts.gate_up_proj.weight",
                "experts.down_proj.weight",
                "pre_feedforward_layernorm_2.weight",
                "post_feedforward_layernorm_1.weight",
                "post_feedforward_layernorm_2.weight",
            ] {
                assert!(
                    mapped.contains(&format!("{prefix}.{suffix}")),
                    "{prefix}.{suffix} missing from the mapped namespace"
                );
            }
        }
        for hf in &mapped {
            assert!(
                !hf.contains("_exps")
                    && !hf.contains("ffn_gate_inp")
                    && !hf.contains("pre_ffw_norm")
                    && !hf.contains("post_ffw_norm")
                    && !hf.contains("blk."),
                "{hf} still carries a ggml-only name"
            );
        }
        for name in [
            "model.embed_tokens.weight",
            "model.norm.weight",
            "model.layers.0.router.proj.weight",
            "model.layers.29.experts.down_proj.weight",
        ] {
            assert!(
                mapped.contains(name),
                "{name} missing from the mapped namespace"
            );
        }

        // A quantized source tensor's sidecars are derived at import time
        // (`{prefix}.scales`, plus `.biases` for the asymmetric formats) and
        // then renamed by the same table as its `.weight`. A rule that moves
        // the `.scale` buffer but not those (or vice versa) strands the packed
        // weight, and the failure is silent until load.
        for tensor in &gguf.tensors {
            if !tensor.tensor_type.is_quantized() {
                continue;
            }
            let Some(source_prefix) = tensor.name.strip_suffix(".weight") else {
                continue;
            };
            let mapped = gguf_name_to_hf_for_metadata(&tensor.name, &gguf.metadata)
                .expect("a quantized tensor must map");
            let mapped_prefix = mapped.strip_suffix(".weight").unwrap_or(&mapped);
            for suffix in [".scales", ".biases"] {
                let derived = format!("{source_prefix}{suffix}");
                let Some(renamed) = gguf_name_to_hf_for_metadata(&derived, &gguf.metadata) else {
                    continue;
                };
                assert_eq!(
                    renamed,
                    format!("{mapped_prefix}{suffix}"),
                    "derived sidecar '{derived}' must follow its packed weight"
                );
            }
        }
    }

    #[test]
    fn q4k_import_round_trips_known_codes_scales_and_biases_bit_exact() {
        // Known-answer round-trip: hand-build a super-block, then assert the
        // repacked arrays reproduce the exact codes and scale bit patterns fed
        // in — independent of the repacker that produced them. Codes vary with
        // the super-block half so a low/high nibble swap cannot pass.
        let mut codes = [0u8; 256];
        for (v, c) in codes.iter_mut().enumerate() {
            *c = ((v + 3 * (v / 32)) % 16) as u8;
        }
        let mut sc = [0u8; 8];
        let mut m = [0u8; 8];
        for j in 0..8 {
            sc[j] = ((3 * j + 7) & 63) as u8; // exercises the j>=4 split field
            m[j] = ((61 - 5 * j) & 63) as u8;
        }
        let block = pack_q4k_block(&codes, &sc, &m, 0.5, -0.25);
        let weights = load_single_kquant_block(GgufTensorType::Q4K, &block);

        let weight = weights.get("blk.0.ffn_down.weight").unwrap();
        assert_eq!(weight.dtype().unwrap(), DType::Uint32);
        let packed: Vec<u32> = weight.to_uint32().unwrap().iter().copied().collect();
        assert_eq!(
            unpack_lsb_codes(&packed, 4, 256),
            codes.iter().map(|&c| u32::from(c)).collect::<Vec<_>>()
        );

        let scales = weights.get("blk.0.ffn_down.scales").unwrap();
        assert_eq!(scales.dtype().unwrap(), DType::Uint8);
        let want_scales: Vec<u8> = (0..8).flat_map(|j| [sc[j], m[j]]).collect();
        assert_eq!(scales.to_uint8().unwrap(), want_scales);

        let biases = weights.get("blk.0.ffn_down.biases").unwrap();
        assert_eq!(biases.dtype().unwrap(), DType::Float16);
        assert_eq!(
            biases.to_uint16_native().unwrap(),
            vec![
                half::f16::from_f32(0.5).to_bits(),
                half::f16::from_f32(-0.25).to_bits(),
            ]
        );
    }

    #[test]
    fn q5k_import_round_trips_known_codes_scales_and_biases_bit_exact() {
        // Same known-answer round-trip for Q5_K. Codes span the full 5-bit range
        // so the `qh` fifth-bit plane is exercised, not just the `qs` nibbles.
        let mut codes = [0u8; 256];
        for (v, c) in codes.iter_mut().enumerate() {
            *c = ((v + 3 * (v / 32)) % 32) as u8;
        }
        let mut sc = [0u8; 8];
        let mut m = [0u8; 8];
        for j in 0..8 {
            sc[j] = ((5 * j + 9) & 63) as u8;
            m[j] = ((58 - 4 * j) & 63) as u8;
        }
        let block = pack_q5k_block(&codes, &sc, &m, 0.125, -0.75);
        let weights = load_single_kquant_block(GgufTensorType::Q5K, &block);

        let weight = weights.get("blk.0.ffn_down.weight").unwrap();
        assert_eq!(weight.dtype().unwrap(), DType::Uint32);
        let packed: Vec<u32> = weight.to_uint32().unwrap().iter().copied().collect();
        assert_eq!(
            unpack_lsb_codes(&packed, 5, 256),
            codes.iter().map(|&c| u32::from(c)).collect::<Vec<_>>()
        );

        let scales = weights.get("blk.0.ffn_down.scales").unwrap();
        assert_eq!(scales.dtype().unwrap(), DType::Uint8);
        let want_scales: Vec<u8> = (0..8).flat_map(|j| [sc[j], m[j]]).collect();
        assert_eq!(scales.to_uint8().unwrap(), want_scales);

        let biases = weights.get("blk.0.ffn_down.biases").unwrap();
        assert_eq!(biases.dtype().unwrap(), DType::Float16);
        assert_eq!(
            biases.to_uint16_native().unwrap(),
            vec![
                half::f16::from_f32(0.125).to_bits(),
                half::f16::from_f32(-0.75).to_bits(),
            ]
        );
    }

    #[test]
    fn q6k_import_round_trips_known_codes_scales_and_biases_bit_exact() {
        // Q6_K keeps ggml's signed sub-scales, so `.scales` stays int8 and the
        // packed code is the ggml value plus 32. Assert the codes survive the
        // ql/qh de-swizzle and the signed scales keep their sign.
        let mut q = [0i8; 256];
        for (v, val) in q.iter_mut().enumerate() {
            *val = (((v + 3 * (v / 16)) % 64) as i32 - 32) as i8;
        }
        let mut scales = [0i8; 16];
        for (j, s) in scales.iter_mut().enumerate() {
            *s = (j as i32 * 4 - 30) as i8;
        }
        let block = pack_q6k_block(&q, &scales, 0.375);
        let weights = load_single_kquant_block(GgufTensorType::Q6K, &block);

        let weight = weights.get("blk.0.ffn_down.weight").unwrap();
        assert_eq!(weight.dtype().unwrap(), DType::Uint32);
        let packed: Vec<u32> = weight.to_uint32().unwrap().iter().copied().collect();
        assert_eq!(
            unpack_lsb_codes(&packed, 6, 256),
            q.iter()
                .map(|&c| (i32::from(c) + 32) as u32)
                .collect::<Vec<_>>()
        );

        let got_scales = weights.get("blk.0.ffn_down.scales").unwrap();
        assert_eq!(got_scales.dtype().unwrap(), DType::Int8);
        assert_eq!(got_scales.to_int8().unwrap(), scales.to_vec());

        let biases = weights.get("blk.0.ffn_down.biases").unwrap();
        assert_eq!(biases.dtype().unwrap(), DType::Float16);
        assert_eq!(
            biases.to_uint16_native().unwrap(),
            vec![half::f16::from_f32(0.375).to_bits()]
        );
    }

    #[test]
    fn gemma4_q6k_token_embedding_dequantizes_to_bf16() {
        let mut q = [0i8; 256];
        for (i, value) in q.iter_mut().enumerate() {
            *value = (i as i32 % 64 - 32) as i8;
        }
        let mut scales = [0i8; 16];
        for (i, scale) in scales.iter_mut().enumerate() {
            *scale = i as i8 - 8;
        }
        let block = pack_q6k_block(&q, &scales, 0.5);
        let data = build_minimal_gguf(
            &[(
                "general.architecture",
                GgufMetaValue::String("gemma4".to_string()),
            )],
            &[("token_embd.weight", &[256, 1], GgufTensorType::Q6K, &block)],
        );
        let tmp = std::env::temp_dir().join(format!(
            "mlx-node-gemma4-q6k-{}-{}.gguf",
            std::process::id(),
            std::thread::current().name().unwrap_or("test")
        ));
        fs::write(&tmp, data).unwrap();

        let gguf = parse_gguf(&tmp).unwrap();
        assert_eq!(gguf.tensors[0].tensor_type, GgufTensorType::Q6K);
        assert_eq!(gguf.tensors[0].data_size().unwrap(), 210);
        let weights = load_gguf_tensors(&tmp, &gguf, GgufLoadOptions::default()).unwrap();
        let embedding = weights.get("token_embd.weight").unwrap();
        assert_eq!(embedding.dtype().unwrap(), DType::BFloat16);
        assert_eq!(embedding.shape().unwrap().as_ref(), &[1, 256]);
        let got = embedding.to_float32().unwrap();
        for i in 0..256 {
            let exact = 0.5 * f32::from(scales[i / 16]) * f32::from(q[i]);
            let expected = half::bf16::from_f32(exact).to_f32();
            assert_eq!(got[i], expected, "Q6_K mismatch at value {i}");
        }

        fs::remove_file(&tmp).ok();
    }

    #[test]
    fn q6k_rejects_non_gemma_embedding_position() {
        let block = pack_q6k_block(&[0; 256], &[1; 16], 1.0);
        let data = build_minimal_gguf(
            &[(
                "general.architecture",
                GgufMetaValue::String("gemma4".to_string()),
            )],
            &[(
                "blk.0.attn_q.weight",
                &[256, 1],
                GgufTensorType::Q6K,
                &block,
            )],
        );
        let tmp =
            std::env::temp_dir().join(format!("mlx-node-invalid-q6k-{}.gguf", std::process::id()));
        fs::write(&tmp, data).unwrap();
        let gguf = parse_gguf(&tmp).unwrap();
        let err = match load_gguf_tensors(&tmp, &gguf, GgufLoadOptions::default()) {
            Ok(_) => panic!("unsupported Q6_K placement unexpectedly loaded"),
            Err(err) => err,
        };
        assert!(format!("{err}").contains("only for Gemma4 token_embd.weight"));
        fs::remove_file(&tmp).ok();
    }

    #[test]
    fn k_quant_geometry_agrees_with_the_repacker() {
        // The tensor-type table and the repacker each carry their own copy of
        // the ggml block geometry. Cross-check them so the two cannot drift.
        for (format, ty) in [
            (KQuantFormat::Q4K, GgufTensorType::Q4K),
            (KQuantFormat::Q5K, GgufTensorType::Q5K),
            (KQuantFormat::Q6K, GgufTensorType::Q6K),
        ] {
            assert_eq!(GgufTensorType::from_u32(format.gguf_type()), Some(ty));
            assert_eq!(ty.type_size(), format.block_bytes(), "{}", ty.name());
            assert_eq!(ty.block_size(), QK_K, "{}", ty.name());
            assert!(ty.is_quantized(), "{}", ty.name());
            // K-quants carry per-16/32-value sub-scales, so they must never be
            // handed to the affine `(weight, scales, biases)` repacker.
            assert!(!ty.is_mlx_affine_quantized(), "{}", ty.name());
        }
    }

    #[test]
    fn data_size_counts_k_quant_super_blocks() {
        // 8 rows of 4096 values = 128 super-blocks. Were `block_size()` to fall
        // through to 1, `data_size()` would take the non-quantized branch and
        // return 32768 * type_size, putting every later tensor in the file at
        // the wrong offset with no error.
        for (ty, block_bytes) in [
            (GgufTensorType::Q4K, 144),
            (GgufTensorType::Q5K, 176),
            (GgufTensorType::Q6K, 210),
        ] {
            let tensor = GgufTensorInfo {
                name: "blk.0.ffn_down.weight".to_string(),
                n_dims: 2,
                dims: vec![4096, 8],
                tensor_type: ty,
                offset: 0,
            };
            assert_eq!(tensor.num_elements().unwrap(), 32768);
            assert_eq!(
                tensor.data_size().unwrap(),
                128 * block_bytes,
                "{}",
                ty.name()
            );
        }
    }

    /// Deterministic block bytes: fixed-seed LCG, no wall clock and no `rand`.
    /// Every byte pattern is a legal K-quant block, so no packer is needed here
    /// — the repacker is what these tests compare against, and it is itself
    /// gated bitwise against ggml by `tests/kquant_ggml_parity.rs`.
    fn lcg_bytes(seed: u64, len: usize) -> Vec<u8> {
        let mut state = seed;
        (0..len)
            .map(|_| {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                (state >> 33) as u8
            })
            .collect()
    }

    fn k_quant_cases() -> [(KQuantFormat, GgufTensorType); 3] {
        [
            (KQuantFormat::Q4K, GgufTensorType::Q4K),
            (KQuantFormat::Q5K, GgufTensorType::Q5K),
            (KQuantFormat::Q6K, GgufTensorType::Q6K),
        ]
    }

    #[test]
    fn k_quant_import_emits_the_mlx_array_contract() {
        let (rows, k) = (3usize, 512usize);
        for (format, ty) in k_quant_cases() {
            let payload = lcg_bytes(u64::from(format.gguf_type()), rows * format.row_bytes(k));
            // GGUF dims are reversed, so an MLX [rows, k] tensor is stored [k, rows].
            let data = build_minimal_gguf(
                &[],
                &[(
                    "blk.0.ffn_down.weight",
                    &[k as u64, rows as u64],
                    ty,
                    &payload,
                )],
            );
            let tmp = std::env::temp_dir().join(format!(
                "mlx-node-kquant-import-{}-{}.gguf",
                ty.name(),
                std::process::id()
            ));
            fs::write(&tmp, data).unwrap();
            let gguf = parse_gguf(&tmp).unwrap();
            let weights = load_gguf_tensors(
                &tmp,
                &gguf,
                GgufLoadOptions {
                    verbose: false,
                    import_k_quants: true,
                },
            )
            .unwrap();
            fs::remove_file(&tmp).ok();

            assert_eq!(weights.len(), 3, "{}", ty.name());
            let expected = repack_kquant(format, &payload, rows, k).unwrap();

            let weight = weights.get("blk.0.ffn_down.weight").unwrap();
            assert_eq!(weight.dtype().unwrap(), DType::Uint32, "{}", ty.name());
            assert_eq!(
                weight.shape().unwrap().as_ref(),
                &[rows as i64, format.weight_cols(k) as i64],
                "{}",
                ty.name()
            );
            assert_eq!(
                weight
                    .to_uint32()
                    .unwrap()
                    .iter()
                    .copied()
                    .collect::<Vec<_>>(),
                expected.weight,
                "{} .weight",
                ty.name()
            );

            let scales = weights.get("blk.0.ffn_down.scales").unwrap();
            assert_eq!(
                scales.shape().unwrap().as_ref(),
                &[rows as i64, format.scales_cols(k) as i64],
                "{}",
                ty.name()
            );
            match &expected.scales {
                // Q6_K sub-scales are signed. Landing them in a uint8 array
                // would read -1 back as 255 and every negative-scaled group
                // would decode with the wrong sign.
                KQuantScales::Signed(want) => {
                    assert_eq!(scales.dtype().unwrap(), DType::Int8, "{}", ty.name());
                    assert_eq!(&scales.to_int8().unwrap(), want, "{} .scales", ty.name());
                }
                KQuantScales::Unsigned(want) => {
                    assert_eq!(scales.dtype().unwrap(), DType::Uint8, "{}", ty.name());
                    assert_eq!(&scales.to_uint8().unwrap(), want, "{} .scales", ty.name());
                }
            }

            // `.biases` carries ggml's `d` (and `dmin`), which are SCALES. The
            // f16 bit patterns must survive verbatim — no float round-trip.
            let biases = weights.get("blk.0.ffn_down.biases").unwrap();
            assert_eq!(biases.dtype().unwrap(), DType::Float16, "{}", ty.name());
            assert_eq!(
                biases.shape().unwrap().as_ref(),
                &[rows as i64, format.biases_cols(k) as i64],
                "{}",
                ty.name()
            );
            assert_eq!(
                biases.to_uint16_native().unwrap(),
                expected.biases,
                "{} .biases",
                ty.name()
            );
        }
    }

    #[test]
    fn k_quant_import_is_chunk_size_invariant() {
        // A 4 MiB chunk target needs a multi-megabyte tensor to split, so drive
        // the read loop directly at chunk sizes that do split: an off-by-one in
        // the loop would otherwise only ever show up on a real model.
        let (rows, k) = (7usize, 256usize);
        for (format, _) in k_quant_cases() {
            let row_bytes = format.row_bytes(k);
            let payload = lcg_bytes(u64::from(format.gguf_type()) + 99, rows * row_bytes);
            let whole = repack_kquant(format, &payload, rows, k).unwrap();
            for chunk_target in [0, 1, row_bytes, 3 * row_bytes, usize::MAX] {
                let mut cursor = std::io::Cursor::new(&payload);
                let got = repack_rows_from_reader(
                    &mut cursor,
                    format,
                    k,
                    rows,
                    chunk_target,
                    "test tensor",
                )
                .unwrap();
                assert_eq!(
                    got,
                    whole,
                    "{} at chunk target {chunk_target}",
                    format.mlx_mode()
                );
                // Every byte of the payload was consumed, and no more.
                assert_eq!(cursor.position() as usize, payload.len());
            }
        }
    }

    #[test]
    fn k_quant_import_off_rejects_q4k_and_q5k() {
        for (format, ty) in [
            (KQuantFormat::Q4K, GgufTensorType::Q4K),
            (KQuantFormat::Q5K, GgufTensorType::Q5K),
        ] {
            let payload = vec![0u8; format.block_bytes()];
            let data =
                build_minimal_gguf(&[], &[("blk.0.ffn_down.weight", &[256, 1], ty, &payload)]);
            let tmp = std::env::temp_dir().join(format!(
                "mlx-node-kquant-off-{}-{}.gguf",
                ty.name(),
                std::process::id()
            ));
            fs::write(&tmp, data).unwrap();
            let gguf = parse_gguf(&tmp).unwrap();
            let err = match load_gguf_tensors(&tmp, &gguf, GgufLoadOptions::default()) {
                Ok(_) => panic!("{} loaded with the K-quant import off", ty.name()),
                Err(err) => err,
            };
            fs::remove_file(&tmp).ok();
            let text = format!("{err}");
            assert!(text.contains(ty.name()), "{text}");
            assert!(text.contains("K-quant import"), "{text}");
        }
    }

    #[test]
    fn q6k_import_repacks_the_gemma4_embedding_instead_of_dequantizing_it() {
        // Same fixture as `gemma4_q6k_token_embedding_dequantizes_to_bf16`,
        // which pins the flag-off BF16 fallback. With the import on the tensor
        // stays quantized and gains its `.scales` / `.biases`.
        let block = pack_q6k_block(&[0; 256], &[1; 16], 1.0);
        let data = build_minimal_gguf(
            &[(
                "general.architecture",
                GgufMetaValue::String("gemma4".to_string()),
            )],
            &[("token_embd.weight", &[256, 1], GgufTensorType::Q6K, &block)],
        );
        let tmp =
            std::env::temp_dir().join(format!("mlx-node-q6k-import-{}.gguf", std::process::id()));
        fs::write(&tmp, data).unwrap();
        let gguf = parse_gguf(&tmp).unwrap();
        let weights = load_gguf_tensors(
            &tmp,
            &gguf,
            GgufLoadOptions {
                verbose: false,
                import_k_quants: true,
            },
        )
        .unwrap();
        fs::remove_file(&tmp).ok();

        let weight = weights.get("token_embd.weight").unwrap();
        assert_eq!(weight.dtype().unwrap(), DType::Uint32);
        assert_eq!(weight.shape().unwrap().as_ref(), &[1, 48]);
        assert_eq!(
            weights.get("token_embd.scales").unwrap().dtype().unwrap(),
            DType::Int8
        );
        assert_eq!(
            weights.get("token_embd.biases").unwrap().dtype().unwrap(),
            DType::Float16
        );
    }

    /// The user-visible bug: a K-quant `token_embd` must survive the key remap as
    /// a complete group so the loader's `embed_tokens.scales` probe fires and the
    /// embedding takes the PACKED quantized branch. Previously only `.weight` was
    /// renamed, so the probe missed, the dense fallback received a uint32
    /// `embed_tokens.weight`, and the load died in `ensure_dense_weight_floating`.
    ///
    /// Asserts at the remap + probe boundary (a full model load needs a real
    /// checkpoint): post-remap the trio is `model.embed_tokens.*`, and after the
    /// `model.` strip the loader applies (`gemma4/persistence.rs`) the probe key
    /// `embed_tokens.scales` is present with its K-quant dtypes intact.
    #[test]
    fn kquant_token_embd_survives_the_remap_as_a_packed_group() {
        let block = pack_q6k_block(&[0; 256], &[1; 16], 1.0);
        let data = build_minimal_gguf(
            &[(
                "general.architecture",
                GgufMetaValue::String("gemma4".to_string()),
            )],
            &[("token_embd.weight", &[256, 1], GgufTensorType::Q6K, &block)],
        );
        let tmp =
            std::env::temp_dir().join(format!("mlx-node-q6k-remap-{}.gguf", std::process::id()));
        fs::write(&tmp, data).unwrap();
        let gguf = parse_gguf(&tmp).unwrap();
        let weights = load_gguf_tensors(
            &tmp,
            &gguf,
            GgufLoadOptions {
                verbose: false,
                import_k_quants: true,
            },
        )
        .unwrap();
        fs::remove_file(&tmp).ok();

        let remapped = remap_keys(weights, &gguf.metadata).expect("remap must not collide");

        // The whole group lands under the HF embedding name.
        assert_eq!(
            remapped
                .get("model.embed_tokens.weight")
                .expect("packed weight must remap")
                .dtype()
                .unwrap(),
            DType::Uint32
        );
        assert_eq!(
            remapped
                .get("model.embed_tokens.scales")
                .expect("`.scales` sidecar must remap alongside `.weight`")
                .dtype()
                .unwrap(),
            DType::Int8
        );
        assert_eq!(
            remapped
                .get("model.embed_tokens.biases")
                .expect("`.biases` sidecar must remap alongside `.weight`")
                .dtype()
                .unwrap(),
            DType::Float16
        );
        // No sidecar was left stranded under its GGUF name.
        assert!(
            !remapped.contains_key("token_embd.scales")
                && !remapped.contains_key("token_embd.biases"),
            "sidecars must not survive under their GGUF names"
        );

        // The loader strips `model.` and probes `{base}.scales` to choose the
        // packed quantized branch over the dense fallback.
        let probed: HashMap<String, ()> = remapped
            .keys()
            .map(|k| (k.strip_prefix("model.").unwrap_or(k).to_string(), ()))
            .collect();
        assert!(
            probed.contains_key("embed_tokens.scales"),
            "the packed-embedding probe key must exist after the `model.` strip"
        );
    }

    #[test]
    fn affine_quantized_import_rejects_missing_dimensions() {
        let tensor = GgufTensorInfo {
            name: "blk.0.ffn_down.weight".to_string(),
            n_dims: 0,
            dims: vec![],
            tensor_type: GgufTensorType::Q5_1,
            offset: 0,
        };
        let gguf = GgufFile {
            version: GGUF_VERSION_3,
            tensor_count: 1,
            metadata: HashMap::new(),
            tensors: vec![tensor.clone()],
            alignment: GGUF_DEFAULT_ALIGNMENT,
            data_offset: 0,
        };
        let mut cursor = std::io::Cursor::new(Vec::<u8>::new());
        let error = load_quantized_tensor(&mut cursor, &gguf, &tensor)
            .err()
            .expect("dimensionless quantized tensor must be rejected");
        assert!(error.reason.contains("must have at least one dimension"));
        assert!(error.reason.contains(&tensor.name));
    }

    #[test]
    fn k_quant_import_rejects_a_last_dim_that_is_not_a_super_block_multiple() {
        // A K-quant row is a whole number of 256-value super-blocks. Reject a
        // tensor that is not, rather than repacking a truncated final block.
        let tensor = GgufTensorInfo {
            name: "blk.0.ffn_down.weight".to_string(),
            n_dims: 2,
            dims: vec![128, 4],
            tensor_type: GgufTensorType::Q4K,
            offset: 0,
        };
        let gguf = GgufFile {
            version: GGUF_VERSION_3,
            tensor_count: 1,
            metadata: HashMap::new(),
            tensors: vec![tensor.clone()],
            alignment: GGUF_DEFAULT_ALIGNMENT,
            data_offset: 0,
        };
        let mut cursor = std::io::Cursor::new(vec![0u8; 4 * 144]);
        let err = match load_kquant_repack(&mut cursor, &gguf, &tensor, KQuantFormat::Q4K) {
            Ok(_) => panic!("a 128-wide Q4_K row unexpectedly imported"),
            Err(err) => err,
        };
        let text = format!("{err}");
        assert!(text.contains("last dimension 128"), "{text}");
        assert!(text.contains("multiple of 256"), "{text}");
    }

    #[test]
    fn k_quant_import_names_its_arrays_through_the_shared_helper() {
        // The converter's do-not-dtype-cast set spells out the same three keys
        // via `k_quant_output_keys`. If the importer ever names its arrays by
        // hand again the two drift apart and a `--dtype` request starts casting
        // packed weights; this fails first.
        let (rows, k) = (2usize, 256usize);
        for (format, ty) in k_quant_cases() {
            let payload = lcg_bytes(
                u64::from(format.gguf_type()) + 7,
                rows * format.row_bytes(k),
            );
            let data = build_minimal_gguf(
                &[],
                &[(
                    "blk.0.ffn_down.weight",
                    &[k as u64, rows as u64],
                    ty,
                    &payload,
                )],
            );
            let tmp = std::env::temp_dir().join(format!(
                "mlx-node-kquant-keys-{}-{}.gguf",
                ty.name(),
                std::process::id()
            ));
            fs::write(&tmp, data).unwrap();
            let gguf = parse_gguf(&tmp).unwrap();
            let weights = load_gguf_tensors(
                &tmp,
                &gguf,
                GgufLoadOptions {
                    verbose: false,
                    import_k_quants: true,
                },
            )
            .unwrap();
            fs::remove_file(&tmp).ok();

            let mut got: Vec<String> = weights.into_keys().collect();
            got.sort();
            let mut want = k_quant_output_keys("blk.0.ffn_down.weight").to_vec();
            want.sort();
            assert_eq!(got, want, "{}", ty.name());
        }
    }

    #[tokio::test]
    async fn k_quant_import_survives_a_global_dtype_request() {
        if !crate::test_support::in_own_process(
            "utils::gguf::tests::k_quant_import_survives_a_global_dtype_request",
        ) {
            return;
        }
        // `--dtype` must not touch an imported K-quant triplet: the packed
        // uint32 codes and the int8 / f16 bit patterns beside them are the
        // weights. A float cast would silently rewrite all three.
        let (rows, k) = (2usize, 256usize);
        let format = KQuantFormat::Q6K;
        let payload = lcg_bytes(0xC0FFEE, rows * format.row_bytes(k));
        let norm = 3.25f32.to_le_bytes();
        let data = build_minimal_gguf(
            &[(
                "general.architecture",
                GgufMetaValue::String("llama".to_string()),
            )],
            &[
                (
                    "blk.0.ffn_down.weight",
                    &[k as u64, rows as u64],
                    GgufTensorType::Q6K,
                    &payload,
                ),
                ("output_norm.weight", &[1], GgufTensorType::F32, &norm),
            ],
        );
        let root = std::env::temp_dir().join(format!(
            "mlx-node-kquant-dtype-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir_all(&root).unwrap();
        let input = root.join("model.gguf");
        fs::write(&input, data).unwrap();
        let output = root.join("output");

        convert_gguf_to_safetensors(GgufConversionOptions {
            input_path: input.to_string_lossy().into_owned(),
            output_dir: output.to_string_lossy().into_owned(),
            config_source_dir: None,
            dtype: Some("float32".to_string()),
            verbose: Some(false),
            quantize: Some(false),
            quant_bits: None,
            quant_group_size: None,
            quant_mode: None,
            quant_recipe: None,
            imatrix_path: None,
            output_filename: None,
            vlm_key_prefix: Some(false),
            quant_mxfp: Some(false),
            import_k_quants: Some(true),
            native_qwen35_layout: None,
        })
        .await
        .unwrap();

        let safetensors =
            crate::utils::safetensors::SafeTensorsFile::load(output.join("model.safetensors"))
                .unwrap();
        use crate::utils::safetensors::SafeTensorDType;
        let dtype_of = |key: &str| safetensors.tensors[key].dtype.clone();
        assert!(matches!(
            dtype_of("model.layers.0.mlp.down_proj.weight"),
            SafeTensorDType::U32
        ));
        assert!(matches!(
            dtype_of("model.layers.0.mlp.down_proj.scales"),
            SafeTensorDType::I8
        ));
        assert!(matches!(
            dtype_of("model.layers.0.mlp.down_proj.biases"),
            SafeTensorDType::F16
        ));
        // The dense tensor did take the requested cast, so the skip above is
        // targeted rather than the dtype pass having been a no-op.
        assert!(matches!(
            dtype_of("model.norm.weight"),
            SafeTensorDType::F32
        ));

        let config: serde_json::Value =
            serde_json::from_slice(&fs::read(output.join("config.json")).unwrap()).unwrap();
        assert_eq!(
            config["quantization"]["language_model.model.layers.0.mlp.down_proj"],
            serde_json::json!({ "bits": 6, "group_size": 16, "mode": "q6k" })
        );

        fs::remove_dir_all(&root).ok();
    }

    #[tokio::test]
    async fn qwen35_kquant_linear_attention_rejects_from_header() {
        if !crate::test_support::in_own_process(
            "utils::gguf::tests::qwen35_kquant_linear_attention_rejects_from_header",
        ) {
            return;
        }
        // Qwen3.5's `attn_qkv` maps to `linear_attn.in_proj_qkv`, one of the
        // projections whose value-head rows must be reinterleaved. A packed
        // Q5_K array cannot go through the dense-only fixup independently of
        // its scales/biases. Pin the public conversion boundary so this is a
        // recoverable, precise error instead of an MLX foreign exception.
        let format = KQuantFormat::Q5K;
        let (rows, k) = (2usize, QK_K);
        let payload = lcg_bytes(0x3515, rows * format.row_bytes(k));
        let data = build_minimal_gguf(
            &[(
                "general.architecture",
                GgufMetaValue::String("qwen35".to_string()),
            )],
            &[(
                "blk.0.attn_qkv.weight",
                &[k as u64, rows as u64],
                GgufTensorType::Q5K,
                &payload,
            )],
        );
        let root = std::env::temp_dir().join(format!(
            "mlx-node-qwen35-kquant-linear-attn-reject-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir_all(&root).unwrap();
        let input = root.join("model.gguf");
        fs::write(&input, data).unwrap();
        let output = root.join("output");

        let result = convert_gguf_to_safetensors(GgufConversionOptions {
            input_path: input.to_string_lossy().into_owned(),
            output_dir: output.to_string_lossy().into_owned(),
            config_source_dir: None,
            dtype: None,
            verbose: Some(false),
            quantize: Some(false),
            quant_bits: None,
            quant_group_size: None,
            quant_mode: None,
            quant_recipe: None,
            imatrix_path: None,
            output_filename: None,
            vlm_key_prefix: Some(false),
            quant_mxfp: Some(false),
            import_k_quants: Some(true),
            native_qwen35_layout: None,
        })
        .await;
        let err = match result {
            Err(err) => err,
            Ok(_) => panic!("packed Qwen3.5 linear attention must fail before dense fixup"),
        };

        let text = err.to_string();
        assert!(text.contains("blk.0.attn_qkv.weight"), "{text}");
        assert!(text.contains("Q5_K"), "{text}");
        assert!(text.contains("linear_attn.in_proj_qkv.weight"), "{text}");
        assert!(text.contains(".scales/.biases"), "{text}");
        assert!(text.contains("before tensor data was loaded"), "{text}");
        assert!(
            !output.exists(),
            "header-only rejection must not create or truncate output"
        );

        fs::remove_dir_all(&root).ok();
    }

    #[test]
    fn plain_qwen3_gguf_routes_to_qwen3_while_legacy_qwen35_hybrid_stays_on_qwen35() {
        let mut plain = source_quant_fixture(&[("blk.0.attn_q.weight", GgufTensorType::Q4_0)]);
        plain.metadata.insert(
            "general.architecture".to_string(),
            GgufMetaValue::String("qwen3".to_string()),
        );
        plain
            .metadata
            .insert("qwen3.block_count".to_string(), GgufMetaValue::Uint32(1));
        assert!(
            is_qwen3_dense_main_gguf(&plain),
            "plain quantized Qwen3 GGUF must match NativeGgufFamily::Qwen3"
        );
        assert!(
            NativeGgufFamily::Qwen3
                .check_main_header(&plain, Path::new("plain.gguf"))
                .is_ok()
        );

        let mut floating = source_quant_fixture(&[("blk.0.attn_q.weight", GgufTensorType::BF16)]);
        floating.metadata = plain.metadata.clone();
        assert!(
            is_qwen3_dense_main_gguf(&floating),
            "floating plain Qwen3 GGUF must match NativeGgufFamily::Qwen3"
        );

        // Old writers can label Qwen3.5 as `qwen3`. Its characteristic full
        // attention + GDN shape (or `qwen3.ssm.*` / `full_attention_interval`)
        // must NOT match dense Qwen3 and must remain accepted by Qwen3.5.
        let hybrid_keys = qwen35_hybrid_test_keys();
        let hybrid_tensors = hybrid_keys
            .iter()
            .enumerate()
            .map(|(index, key)| {
                (
                    key.as_str(),
                    if index == 0 {
                        GgufTensorType::Q4_0
                    } else {
                        GgufTensorType::BF16
                    },
                )
            })
            .collect::<Vec<_>>();
        let mut hybrid = source_quant_fixture(&hybrid_tensors);
        hybrid.metadata = plain.metadata.clone();
        assert!(
            !is_qwen3_dense_main_gguf(&hybrid),
            "legacy Qwen3.5 hybrid GGUF tagged 'qwen3' must NOT match dense Qwen3"
        );
        assert!(
            NativeGgufFamily::Qwen3
                .check_main_header(&hybrid, Path::new("hybrid.gguf"))
                .is_err(),
            "NativeGgufFamily::Qwen3 must reject legacy Qwen3.5 hybrid GGUFs"
        );
        assert!(
            NativeGgufFamily::Qwen35
                .check_main_header(&hybrid, Path::new("hybrid.gguf"))
                .is_ok(),
            "legacy Qwen3.5 hybrid GGUFs must remain accepted by NativeGgufFamily::Qwen35"
        );

        // Metadata-only Qwen3.5 hybrid marker (`qwen3.full_attention_interval` / `qwen3.ssm.*`)
        // also excludes the file from dense Qwen3 even before GDN tensors are inspected.
        plain.metadata.insert(
            "qwen3.full_attention_interval".to_string(),
            GgufMetaValue::Uint32(4),
        );
        assert!(!is_qwen3_dense_main_gguf(&plain));
        plain.metadata.remove("qwen3.full_attention_interval");
        assert!(is_qwen3_dense_main_gguf(&plain));

        plain.metadata.insert(
            "qwen3.ssm.conv_kernel".to_string(),
            GgufMetaValue::Uint32(4),
        );
        assert!(!is_qwen3_dense_main_gguf(&plain));
    }

    #[test]
    fn q4_0_repack_keeps_payload_and_scale_exact() {
        let scale_bits = half::f16::from_f32(0.25).to_bits();
        let mut block = [0u8; 18];
        block[..2].copy_from_slice(&scale_bits.to_le_bytes());
        for (i, byte) in block[2..].iter_mut().enumerate() {
            *byte = ((15 - i) as u8) << 4 | i as u8;
        }
        let data = build_minimal_gguf(
            &[],
            &[("test.weight", &[32, 1], GgufTensorType::Q4_0, &block)],
        );
        let tmp =
            std::env::temp_dir().join(format!("mlx-node-q4-repack-{}.gguf", std::process::id()));
        fs::write(&tmp, data).unwrap();
        let gguf = parse_gguf(&tmp).unwrap();
        let weights = load_gguf_tensors(&tmp, &gguf, GgufLoadOptions::default()).unwrap();

        let packed = weights.get("test.weight").unwrap().to_uint32().unwrap();
        let mut unpacked = [0u8; 32];
        for i in 0..16 {
            unpacked[i] = block[2 + i] & 0x0f;
            unpacked[16 + i] = block[2 + i] >> 4;
        }
        let mut expected = [0u32; 4];
        for (word, out) in expected.iter_mut().enumerate() {
            for lane in 0..8 {
                *out |= u32::from(unpacked[word * 8 + lane]) << (lane * 4);
            }
        }
        assert_eq!(packed.iter().copied().collect::<Vec<_>>(), expected);
        assert_eq!(
            weights
                .get("test.scales")
                .unwrap()
                .to_uint16_native()
                .unwrap(),
            vec![scale_bits]
        );
        // Q4_0 is symmetric: its offset is the constant -8 * scale, so the
        // import writes no `.biases` companion and the loader rebuilds it.
        assert!(
            !weights.contains_key("test.biases"),
            "Q4_0 must not write a derived .biases companion"
        );
        assert_eq!(
            derived_symmetric_bias_bits(scale_bits, 8),
            half::f16::from_f32(-2.0).to_bits()
        );
        fs::remove_file(&tmp).ok();
    }

    /// Load one 32-weight block of `ty` through the production import path.
    fn load_single_affine_block(
        ty: GgufTensorType,
        block: &[u8],
        label: &str,
    ) -> HashMap<String, MxArray> {
        let data = build_minimal_gguf(&[], &[("test.weight", &[32, 1], ty, block)]);
        let tmp = std::env::temp_dir().join(format!(
            "mlx-node-affine-{label}-{}.gguf",
            std::process::id()
        ));
        fs::write(&tmp, data).unwrap();
        let gguf = parse_gguf(&tmp).unwrap();
        let weights = load_gguf_tensors(&tmp, &gguf, GgufLoadOptions::default()).unwrap();
        fs::remove_file(&tmp).ok();
        weights
    }

    #[test]
    fn q8_0_import_omits_the_derived_bias() {
        let scale_bits = half::f16::from_f32(0.5).to_bits();
        let mut block = [0u8; 34];
        block[..2].copy_from_slice(&scale_bits.to_le_bytes());
        for (i, byte) in block[2..].iter_mut().enumerate() {
            *byte = (i as i8).wrapping_sub(16) as u8;
        }
        let weights = load_single_affine_block(GgufTensorType::Q8_0, &block, "q8");

        assert_eq!(
            weights
                .get("test.scales")
                .unwrap()
                .to_uint16_native()
                .unwrap(),
            vec![scale_bits]
        );
        assert!(
            !weights.contains_key("test.biases"),
            "Q8_0 is `d * (q - 128)` — its offset is derived, not stored"
        );
        assert_eq!(
            derived_symmetric_bias_bits(scale_bits, 128),
            half::f16::from_f32(-64.0).to_bits()
        );
    }

    /// Q5_0 is Q5_1's container without the minimum: the same 5-bit codes
    /// (low nibble + bit `j`, high nibble + bit `j + 16`) land in the LSB-first
    /// stream, `d` is the f16 scale, and the offset `-16 * d` is derived like
    /// Q4_0's `-8 * d`, so no `.biases` is written.
    #[test]
    fn q5_0_import_round_trips_codes_and_omits_the_derived_bias() {
        let scale_bits = half::f16::from_f32(0.5).to_bits();
        let codes: Vec<u8> = (0..32u32).map(|v| ((v * 7 + 3) % 32) as u8).collect();
        let mut block = [0u8; 22];
        block[..2].copy_from_slice(&scale_bits.to_le_bytes());
        let mut qh = 0u32;
        for j in 0..16 {
            block[6 + j] = (codes[j] & 0x0F) | ((codes[j + 16] & 0x0F) << 4);
            qh |= u32::from(codes[j] >> 4) << j;
            qh |= u32::from(codes[j + 16] >> 4) << (j + 16);
        }
        block[2..6].copy_from_slice(&qh.to_le_bytes());
        let weights = load_single_affine_block(GgufTensorType::Q5_0, &block, "q50");

        let weight = weights.get("test.weight").expect("packed weight");
        assert_eq!(weight.shape().unwrap().to_vec(), vec![1, 5]);
        let packed: Vec<u32> = weight.to_uint32().unwrap().to_vec();
        let want: Vec<u32> = codes.iter().map(|&c| u32::from(c)).collect();
        assert_eq!(unpack_lsb_codes(&packed, 5, 32), want);
        assert_eq!(
            weights
                .get("test.scales")
                .unwrap()
                .to_uint16_native()
                .unwrap(),
            vec![scale_bits]
        );
        assert!(
            !weights.contains_key("test.biases"),
            "Q5_0 is `d * (q - 16)` — its offset is derived, not stored"
        );
        assert_eq!(symmetric_zero_point(GgufTensorType::Q5_0), Some(16));
        assert_eq!(
            derived_symmetric_bias_bits(scale_bits, 16),
            half::f16::from_f32(-8.0).to_bits()
        );
    }

    /// MXFP4 lands on MLX's native `mxfp4` mode: the E2M1 codes un-interleaved
    /// into the LSB-first stream, the E8M0 exponent as the uint8 `.scales`,
    /// and no `.biases` at all.
    #[test]
    fn mxfp4_import_un_interleaves_codes_and_keeps_the_e8m0_scale() {
        let codes: Vec<u8> = (0..32u32).map(|v| ((v * 5 + 1) % 16) as u8).collect();
        let mut block = [0u8; 17];
        block[0] = 127; // 2^0
        for j in 0..16 {
            block[1 + j] = codes[j] | (codes[j + 16] << 4);
        }
        let weights = load_single_affine_block(GgufTensorType::MXFP4, &block, "mxfp4");

        let weight = weights.get("test.weight").expect("packed weight");
        assert_eq!(weight.shape().unwrap().to_vec(), vec![1, 4]);
        let packed: Vec<u32> = weight.to_uint32().unwrap().to_vec();
        let want: Vec<u32> = codes.iter().map(|&c| u32::from(c)).collect();
        assert_eq!(unpack_lsb_codes(&packed, 4, 32), want);
        let scales = weights.get("test.scales").expect("E8M0 scales");
        assert_eq!(scales.dtype().unwrap(), DType::Uint8);
        assert_eq!(scales.shape().unwrap().to_vec(), vec![1, 1]);
        assert!(!weights.contains_key("test.biases"), "mxfp4 has no biases");

        // The published profile is MLX's pinned mxfp4 triple, named per tensor
        // (`requires_explicit_entry`: the mode is not affine).
        let gguf = source_quant_fixture(&[("blk.0.ffn_down.weight", GgufTensorType::MXFP4)]);
        let quant = preserved_source_quantization(&gguf, false, &std::collections::BTreeSet::new())
            .unwrap()
            .expect("an MXFP4 tensor must publish a quantization block");
        let entry = &quant["language_model.model.layers.0.mlp.down_proj"];
        assert_eq!(entry["bits"], serde_json::json!(4));
        assert_eq!(entry["group_size"], serde_json::json!(32));
        assert_eq!(entry["mode"], serde_json::json!("mxfp4"));
        assert!(entry.get(SYMMETRIC_ZERO_POINT_KEY).is_none());
        let (_, _, _, per_layer) =
            crate::models::quant_dispatch::parse_quant_settings(Some(&quant), 4, 64)
                .expect("the published block must parse");
        assert_eq!(
            per_layer["layers.0.mlp.down_proj"].mode,
            crate::models::quant_dispatch::PerLayerMode::Mxfp4
        );
    }

    /// Q2_K goes through the K-quant repacker like Q4_K: a `.weight` of 2-bit
    /// codes, uint8 `(sc, m)` nibble pairs in `.scales`, `(d, dmin)` in
    /// `.biases`, published as the pinned `q2k` 2/16 triple.
    #[test]
    fn q2_k_import_repacks_through_the_kquant_contract() {
        let mut block = [0u8; 84];
        for (j, byte) in block[..16].iter_mut().enumerate() {
            *byte = (j as u8) | (((15 - j) as u8) << 4); // sc = j, m = 15 - j
        }
        for (i, byte) in block[16..80].iter_mut().enumerate() {
            *byte = (i as u8).wrapping_mul(37);
        }
        block[80..82].copy_from_slice(&half::f16::from_f32(0.25).to_le_bytes());
        block[82..84].copy_from_slice(&half::f16::from_f32(0.125).to_le_bytes());
        let weights = load_single_kquant_block(GgufTensorType::Q2K, &block);

        let weight = weights.get("blk.0.ffn_down.weight").expect("packed weight");
        assert_eq!(weight.shape().unwrap().to_vec(), vec![1, 16]);
        let packed: Vec<u32> = weight.to_uint32().unwrap().to_vec();
        let want: Vec<u32> = (0..256).map(|v| q2k_code(&block, v)).collect();
        assert_eq!(unpack_lsb_codes(&packed, 2, 256), want);
        let scales = weights.get("blk.0.ffn_down.scales").expect("scales");
        assert_eq!(scales.dtype().unwrap(), DType::Uint8);
        assert_eq!(scales.shape().unwrap().to_vec(), vec![1, 32]);
        let pairs = scales.to_uint8().unwrap();
        for j in 0..16 {
            assert_eq!((pairs[2 * j], pairs[2 * j + 1]), (j as u8, 15 - j as u8));
        }
        let biases = weights.get("blk.0.ffn_down.biases").expect("biases");
        assert_eq!(
            biases.to_uint16_native().unwrap(),
            vec![
                half::f16::from_f32(0.25).to_bits(),
                half::f16::from_f32(0.125).to_bits()
            ]
        );

        let gguf = source_quant_fixture(&[("blk.0.ffn_down.weight", GgufTensorType::Q2K)]);
        let quant = preserved_source_quantization(&gguf, true, &std::collections::BTreeSet::new())
            .unwrap()
            .expect("a Q2_K tensor must publish a quantization block");
        let entry = &quant["language_model.model.layers.0.mlp.down_proj"];
        assert_eq!(entry["bits"], serde_json::json!(2));
        assert_eq!(entry["group_size"], serde_json::json!(16));
        assert_eq!(entry["mode"], serde_json::json!("q2k"));
        let (_, _, _, per_layer) =
            crate::models::quant_dispatch::parse_quant_settings(Some(&quant), 4, 64)
                .expect("the published block must parse");
        assert_eq!(
            per_layer["layers.0.mlp.down_proj"].mode,
            crate::models::quant_dispatch::PerLayerMode::Q2K
        );
    }

    #[test]
    fn q4_1_import_keeps_its_own_stored_minimum() {
        // Q4_1 is the asymmetric sibling: its second f16 field is a minimum
        // chosen per block, unrelated to the scale. Deriving it would destroy
        // every weight in the tensor, so the import must keep storing it.
        let scale_bits = half::f16::from_f32(0.25).to_bits();
        let min_bits = half::f16::from_f32(-1.75).to_bits();
        let mut block = [0u8; 20];
        block[..2].copy_from_slice(&scale_bits.to_le_bytes());
        block[2..4].copy_from_slice(&min_bits.to_le_bytes());
        for (i, byte) in block[4..].iter_mut().enumerate() {
            *byte = ((15 - i) as u8) << 4 | i as u8;
        }
        let weights = load_single_affine_block(GgufTensorType::Q4_1, &block, "q41");

        let biases = weights
            .get("test.biases")
            .expect("Q4_1 stores a real minimum and must keep its .biases")
            .to_uint16_native()
            .unwrap();
        assert_eq!(biases, vec![min_bits]);
        assert_ne!(
            biases[0],
            derived_symmetric_bias_bits(scale_bits, 8),
            "the stored minimum must not coincide with the symmetric derivation, \
             or this fixture cannot tell the two apart"
        );
    }

    #[test]
    fn symmetric_zero_point_is_pinned_per_gguf_type() {
        assert_eq!(symmetric_zero_point(GgufTensorType::Q4_0), Some(8));
        assert_eq!(symmetric_zero_point(GgufTensorType::Q8_0), Some(128));
        assert_eq!(symmetric_zero_point(GgufTensorType::Q4_1), None);
        for ty in [
            GgufTensorType::Q4K,
            GgufTensorType::Q5K,
            GgufTensorType::Q6K,
            GgufTensorType::F32,
            GgufTensorType::F16,
            GgufTensorType::BF16,
        ] {
            assert_eq!(symmetric_zero_point(ty), None, "{}", ty.name());
        }

        let profile = |ty| SourceQuantProfile::for_gguf_type(ty).unwrap();
        assert_eq!(profile(GgufTensorType::Q4_0).symmetric_zero_point, Some(8));
        assert_eq!(
            profile(GgufTensorType::Q8_0).symmetric_zero_point,
            Some(128)
        );
        assert_eq!(profile(GgufTensorType::Q4_1).symmetric_zero_point, None);
        // The split is what lets a file holding both name them separately.
        assert_ne!(profile(GgufTensorType::Q4_0), profile(GgufTensorType::Q4_1));
    }

    #[test]
    fn mixed_q4_0_and_q4_1_source_metadata_separates_them() {
        let gguf = source_quant_fixture(&[
            ("blk.0.attn_q.weight", GgufTensorType::Q4_0),
            ("blk.0.attn_k.weight", GgufTensorType::Q4_0),
            ("blk.0.ffn_down.weight", GgufTensorType::Q4_1),
        ]);
        let quant = preserved_source_quantization(&gguf, false, &std::collections::BTreeSet::new())
            .unwrap()
            .unwrap();

        assert_eq!(quant[SYMMETRIC_ZERO_POINT_KEY], 8);
        assert_eq!(
            quant["language_model.model.layers.0.self_attn.q_proj"],
            serde_json::json!({
                "bits": 4, "group_size": 32, "mode": "affine",
                SYMMETRIC_ZERO_POINT_KEY: 8,
            })
        );
        assert_eq!(
            quant["language_model.model.layers.0.mlp.down_proj"],
            serde_json::json!({ "bits": 4, "group_size": 32, "mode": "affine" }),
            "the Q4_1 tensor must be named and must carry no zero point"
        );
    }

    #[test]
    fn gguf_awq_rejects_repacked_body_before_mutating_weight_or_norm() {
        let weight_key = "model.layers.0.mlp.gate_proj.weight";
        let scale_key = "model.layers.0.mlp.gate_proj.scales";
        let norm_key = "model.layers.0.post_attention_layernorm.weight";
        let mut weights = HashMap::from([
            (
                weight_key.to_string(),
                MxArray::from_uint32(&[0x1234_5678, 0x9abc_def0], &[1, 2]).unwrap(),
            ),
            (
                scale_key.to_string(),
                MxArray::ones(&[1, 1], Some(DType::Float16)).unwrap(),
            ),
            (
                norm_key.to_string(),
                MxArray::from_float32(&[1.25, 0.75], &[2])
                    .unwrap()
                    .astype(DType::BFloat16)
                    .unwrap(),
            ),
        ]);
        let packed_before = weights[weight_key].to_uint32().unwrap().to_vec();
        let norm_before = weights[norm_key].to_uint16_native().unwrap();
        let imatrix = crate::utils::imatrix::ImatrixData {
            importance: HashMap::from([(weight_key.to_string(), vec![1.0, 4.0])]),
            chunk_count: 1,
            chunk_size: 2,
        };

        let err = apply_gguf_awq_prescaling(&mut weights, &imatrix)
            .expect_err("GGUF AWQ must reject repacked Q4/Q8 storage before mutation");
        let message = err.reason.to_string();
        assert!(message.contains("--imatrix-path"), "{message}");
        assert!(
            message.contains("already-quantized model body"),
            "{message}"
        );
        assert!(message.contains("before mutating tensors"), "{message}");
        assert!(message.contains(scale_key), "{message}");
        assert_eq!(
            weights[weight_key].to_uint32().unwrap().to_vec(),
            packed_before,
            "packed GGUF payload must remain bit-exact"
        );
        assert_eq!(
            weights[norm_key].to_uint16_native().unwrap(),
            norm_before,
            "the norm must not receive a partial AWQ fold"
        );
    }

    fn gemma4_metadata() -> HashMap<String, GgufMetaValue> {
        HashMap::from([(
            "general.architecture".to_string(),
            GgufMetaValue::String("gemma4".to_string()),
        )])
    }

    fn gemma4_mmproj_metadata() -> HashMap<String, GgufMetaValue> {
        HashMap::from([
            (
                "general.architecture".to_string(),
                GgufMetaValue::String("clip".to_string()),
            ),
            (
                "clip.vision.projector_type".to_string(),
                GgufMetaValue::String("gemma4uv".to_string()),
            ),
        ])
    }

    fn gemma4v_mmproj_metadata() -> HashMap<String, GgufMetaValue> {
        HashMap::from([
            (
                "general.architecture".to_string(),
                GgufMetaValue::String("clip".to_string()),
            ),
            (
                "clip.vision.projector_type".to_string(),
                GgufMetaValue::String("gemma4v".to_string()),
            ),
        ])
    }

    fn muse_glimmer_metadata() -> HashMap<String, GgufMetaValue> {
        HashMap::from([(
            "general.architecture".to_string(),
            GgufMetaValue::String("muse-glimmer".to_string()),
        )])
    }

    fn muse_glimmer_mmproj_metadata() -> HashMap<String, GgufMetaValue> {
        HashMap::from([
            (
                "general.architecture".to_string(),
                GgufMetaValue::String("clip".to_string()),
            ),
            (
                "clip.projector_type".to_string(),
                GgufMetaValue::String("muse-glimmer".to_string()),
            ),
        ])
    }

    fn dflash_tensor(name: impl Into<String>, mlx_shape: &[u64]) -> GgufTensorInfo {
        GgufTensorInfo {
            name: name.into(),
            n_dims: mlx_shape.len() as u32,
            dims: mlx_shape.iter().rev().copied().collect(),
            tensor_type: GgufTensorType::F32,
            offset: 0,
        }
    }

    fn complete_muse_glimmer_dflash_tensors() -> Vec<GgufTensorInfo> {
        const LAYERS: usize = 5;
        const HIDDEN: u64 = 6656;
        const INTERMEDIATE: u64 = 1536;
        const HEAD_DIM: u64 = 64;
        const QUERY_WIDTH: u64 = 8 * HEAD_DIM;
        const KV_WIDTH: u64 = 2 * HEAD_DIM;
        const CONTEXT_WIDTH: u64 = 3 * HIDDEN;

        let mut tensors = Vec::with_capacity(3 + LAYERS * 11);
        tensors.push(dflash_tensor("fc.weight", &[HIDDEN, CONTEXT_WIDTH]));
        tensors.push(dflash_tensor("enc.output_norm.weight", &[HIDDEN]));
        tensors.push(dflash_tensor("output_norm.weight", &[HIDDEN]));
        for index in 0..LAYERS {
            let base = format!("blk.{index}");
            tensors.extend([
                dflash_tensor(format!("{base}.attn_norm.weight"), &[HIDDEN]),
                dflash_tensor(format!("{base}.ffn_norm.weight"), &[HIDDEN]),
                dflash_tensor(format!("{base}.attn_q_norm.weight"), &[HEAD_DIM]),
                dflash_tensor(format!("{base}.attn_k_norm.weight"), &[HEAD_DIM]),
                dflash_tensor(format!("{base}.attn_q.weight"), &[QUERY_WIDTH, HIDDEN]),
                dflash_tensor(format!("{base}.attn_k.weight"), &[KV_WIDTH, HIDDEN]),
                dflash_tensor(format!("{base}.attn_v.weight"), &[KV_WIDTH, HIDDEN]),
                dflash_tensor(format!("{base}.attn_output.weight"), &[HIDDEN, QUERY_WIDTH]),
                dflash_tensor(format!("{base}.ffn_gate.weight"), &[INTERMEDIATE, HIDDEN]),
                dflash_tensor(format!("{base}.ffn_up.weight"), &[INTERMEDIATE, HIDDEN]),
                dflash_tensor(format!("{base}.ffn_down.weight"), &[HIDDEN, INTERMEDIATE]),
            ]);
        }
        tensors
    }

    #[test]
    fn gguf_u32_metadata_conversion_is_checked() {
        assert_eq!(GgufMetaValue::Uint32(u32::MAX).as_u32(), Some(u32::MAX));
        assert_eq!(GgufMetaValue::Int32(i32::MAX).as_u32(), Some(2_147_483_647));
        assert_eq!(GgufMetaValue::Int32(-1).as_u32(), None);
        assert_eq!(
            GgufMetaValue::Uint64(u64::from(u32::MAX)).as_u32(),
            Some(u32::MAX)
        );
        assert_eq!(
            GgufMetaValue::Uint64(u64::from(u32::MAX) + 1).as_u32(),
            None
        );
        assert_eq!(
            GgufMetaValue::Int64(i64::from(u32::MAX)).as_u32(),
            Some(u32::MAX)
        );
        assert_eq!(GgufMetaValue::Int64(-1).as_u32(), None);
        assert_eq!(GgufMetaValue::Int64(i64::from(u32::MAX) + 1).as_u32(), None);
    }

    #[test]
    fn dflash_config_rejects_negative_and_overflowing_integer_metadata() {
        for (label, value) in [
            ("negative i32", GgufMetaValue::Int32(-1)),
            ("negative i64", GgufMetaValue::Int64(-1)),
            (
                "overflowing u64",
                GgufMetaValue::Uint64(u64::from(u32::MAX) + 1),
            ),
            (
                "overflowing i64",
                GgufMetaValue::Int64(i64::from(u32::MAX) + 1),
            ),
        ] {
            let mut metadata = complete_muse_glimmer_dflash_metadata();
            metadata.insert("dflash.block_count".to_string(), value);
            let gguf = GgufFile {
                version: GGUF_VERSION_3,
                tensor_count: 0,
                metadata,
                tensors: Vec::new(),
                alignment: GGUF_DEFAULT_ALIGNMENT,
                data_offset: 0,
            };

            let error = muse_dflash_config_value(&gguf)
                .expect_err("out-of-range DFlash metadata must fail");
            assert!(
                error.reason.contains("dflash.block_count") && error.reason.contains("fits u32"),
                "unexpected error for {label}: {}",
                error.reason
            );
        }
    }

    fn valid_muse_target_config() -> serde_json::Value {
        let text = crate::models::muse_glimmer::config::fixtures::text_config_json(52);
        serde_json::from_str(&crate::models::muse_glimmer::config::fixtures::config_json(
            &text,
        ))
        .expect("parse Muse target fixture")
    }

    #[test]
    fn muse_glimmer_mapping_matches_canonical_text_checkpoint() {
        let metadata = muse_glimmer_metadata();
        let cases = [
            (
                "blk.7.attn_gate.weight",
                Some("model.language_model.layers.7.self_attn.gate_proj.weight"),
            ),
            (
                "blk.7.ffn_norm.weight",
                Some("model.language_model.layers.7.pre_feedforward_layernorm.weight"),
            ),
            (
                "blk.7.post_ffw_norm.weight",
                Some("model.language_model.layers.7.post_feedforward_layernorm.weight"),
            ),
            (
                "token_embd.scales",
                Some("model.language_model.embed_tokens.scales"),
            ),
            ("output.weight", Some("lm_head.weight")),
            (
                "output_norm.weight",
                Some("model.language_model.norm.weight"),
            ),
            ("blk.7.attn_q_norm.weight", None),
            ("blk.7.attn_k_norm.weight", None),
        ];
        for (source, expected) in cases {
            assert_eq!(
                gguf_name_to_hf_for_metadata(source, &metadata).as_deref(),
                expected,
                "mapping mismatch for {source}"
            );
        }
    }

    #[test]
    fn muse_glimmer_mmproj_mapping_matches_canonical_checkpoint() {
        let metadata = muse_glimmer_mmproj_metadata();
        let cases = [
            (
                "v.blk.4.attn_q.weight",
                "model.vision_tower.layers.4.attn.q_proj.weight",
            ),
            (
                "v.blk.4.ffn_down.bias",
                "model.vision_tower.layers.4.mlp.fc2.bias",
            ),
            (
                "v.patch_embd.weight",
                "model.vision_tower.patch_embedder.patch_embedding.weight",
            ),
            ("mm.0.weight", "model.vision_adapter.fc1.weight"),
            ("mm.1.weight", "model.vision_adapter.fc2.weight"),
            ("mm.2.weight", "model.vision_projection.weight"),
        ];
        for (source, expected) in cases {
            assert_eq!(
                gguf_name_to_hf_for_metadata(source, &metadata).as_deref(),
                Some(expected),
                "mapping mismatch for {source}"
            );
        }
    }

    #[test]
    fn muse_glimmer_dflash_mapping_matches_runtime_namespace() {
        let metadata = muse_glimmer_dflash_metadata();
        let cases = [
            ("blk.2.attn_q.weight", "layers.2.self_attn.q_proj.weight"),
            (
                "blk.2.attn_q_norm.weight",
                "layers.2.self_attn.q_norm.weight",
            ),
            ("blk.2.ffn_down.weight", "layers.2.mlp.down_proj.weight"),
            (
                "blk.2.ffn_norm.weight",
                "layers.2.post_attention_layernorm.weight",
            ),
            ("enc.output_norm.weight", "hidden_norm.weight"),
            ("output_norm.weight", "norm.weight"),
            ("fc.weight", "fc.weight"),
        ];
        for (source, expected) in cases {
            assert_eq!(
                gguf_name_to_hf_for_metadata(source, &metadata).as_deref(),
                Some(expected),
                "mapping mismatch for {source}"
            );
        }
    }

    #[test]
    fn floating_point_dflash_still_writes_runtime_metadata() {
        let tensors = complete_muse_glimmer_dflash_tensors();
        let gguf = GgufFile {
            version: GGUF_VERSION_3,
            tensor_count: tensors.len() as u64,
            metadata: complete_muse_glimmer_dflash_metadata(),
            tensors,
            alignment: GGUF_DEFAULT_ALIGNMENT,
            data_offset: 0,
        };
        let unique = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("system clock after epoch")
            .as_nanos();
        let config_path = std::env::temp_dir().join(format!(
            "mlx-node-muse-dflash-{}-{unique}.json",
            std::process::id()
        ));
        fs::write(
            &config_path,
            serde_json::to_vec(&valid_muse_target_config()).expect("serialize target config"),
        )
        .expect("write primary config");

        let prepared = prepare_muse_secondary_config(&config_path, &gguf, true)
            .expect("prepare floating-point DFlash metadata")
            .expect("DFlash config update");
        let config: serde_json::Value =
            serde_json::from_str(&prepared).expect("parse prepared config");
        fs::remove_file(&config_path).ok();

        let dflash = config
            .get("dflash_config")
            .expect("floating-point DFlash must still write its config");
        assert_eq!(dflash["block_size"], 16);
        assert_eq!(dflash["target_layers"], serde_json::json!([0, 7, 15]));
        assert_eq!(dflash["mask_token_id"], 201_818);
        assert!(config.get("quantization").is_none());
    }

    #[test]
    fn dflash_preflight_rejects_wrong_architecture_and_target_geometry() {
        let wrong_arch = GgufFile {
            version: GGUF_VERSION_3,
            tensor_count: 0,
            metadata: muse_glimmer_metadata(),
            tensors: Vec::new(),
            alignment: GGUF_DEFAULT_ALIGNMENT,
            data_offset: 0,
        };
        let error = muse_dflash_config_value(&wrong_arch)
            .expect_err("a main-model GGUF cannot be accepted as --draft");
        assert!(error.reason.contains("requires a DFlash GGUF"));

        let mut metadata = complete_muse_glimmer_dflash_metadata();
        metadata.insert(
            "dflash.embedding_length".to_string(),
            GgufMetaValue::Uint32(1),
        );
        let incompatible = GgufFile {
            version: GGUF_VERSION_3,
            tensor_count: 0,
            metadata,
            tensors: Vec::new(),
            alignment: GGUF_DEFAULT_ALIGNMENT,
            data_offset: 0,
        };
        let mut target = valid_muse_target_config();
        target["dflash_config"] =
            muse_dflash_config_value(&incompatible).expect("complete DFlash metadata");
        let error = crate::models::muse_glimmer::config::MuseGlimmerConfig::from_json_str(
            &serde_json::to_string(&target).expect("serialize incompatible target"),
        )
        .expect_err("DFlash hidden size must match the target");
        assert!(error.reason.contains("does not match target hidden_size"));
    }

    #[test]
    fn dflash_descriptor_inventory_matches_runtime_geometry() {
        let config = crate::models::muse_glimmer::config::MuseGlimmerDFlashConfig {
            num_hidden_layers: 5,
            block_size: 16,
            hidden_size: 6656,
            intermediate_size: 1536,
            num_attention_heads: 8,
            num_key_value_heads: 2,
            head_dim: 64,
            sliding_window: 2048,
            max_position_embeddings: 131_072,
            rms_norm_eps: 1e-6,
            rope_theta: 10_000.0,
            target_layers: vec![0, 7, 15],
            mask_token_id: 201_818,
            causal: false,
        };
        let gguf_with = |tensors: Vec<GgufTensorInfo>| GgufFile {
            version: GGUF_VERSION_3,
            tensor_count: tensors.len() as u64,
            metadata: complete_muse_glimmer_dflash_metadata(),
            tensors,
            alignment: GGUF_DEFAULT_ALIGNMENT,
            data_offset: 0,
        };

        validate_muse_dflash_tensor_descriptors(
            &gguf_with(complete_muse_glimmer_dflash_tensors()),
            &config,
        )
        .expect("complete descriptor inventory");

        let mut missing = complete_muse_glimmer_dflash_tensors();
        missing.retain(|tensor| tensor.name != "fc.weight");
        let error = validate_muse_dflash_tensor_descriptors(&gguf_with(missing), &config)
            .expect_err("missing context projection must fail");
        assert!(error.reason.contains("missing required tensor 'fc.weight'"));

        let mut wrong_shape = complete_muse_glimmer_dflash_tensors();
        let output = wrong_shape
            .iter_mut()
            .find(|tensor| tensor.name == "blk.2.attn_output.weight")
            .expect("complete descriptor inventory");
        output.dims[0] -= 1;
        let error = validate_muse_dflash_tensor_descriptors(&gguf_with(wrong_shape), &config)
            .expect_err("wrong output projection shape must fail");
        assert!(
            error.reason.contains("blk.2.attn_output.weight")
                && error.reason.contains("expected [6656, 512]"),
            "unexpected shape error: {}",
            error.reason
        );
    }

    #[test]
    #[ignore = "requires the official Muse-Glimmer DFlash GGUF and target config"]
    fn real_muse_glimmer_dflash_descriptors_pass_preflight() {
        let input = std::env::var("MLX_TEST_MUSE_GLIMMER_DFLASH_GGUF")
            .expect("set MLX_TEST_MUSE_GLIMMER_DFLASH_GGUF");
        let target = std::env::var("MLX_TEST_MUSE_GLIMMER_MODEL_PATH")
            .expect("set MLX_TEST_MUSE_GLIMMER_MODEL_PATH");
        preflight_muse_dflash_gguf(input, target)
            .expect("official DFlash descriptor inventory must pass preflight");
    }

    #[test]
    fn kquant_dflash_initializes_quantization_for_a_dense_target() {
        let mut tensors = complete_muse_glimmer_dflash_tensors();
        tensors
            .iter_mut()
            .find(|tensor| tensor.name == "blk.0.attn_q.weight")
            .expect("complete DFlash tensor inventory")
            .tensor_type = GgufTensorType::Q4K;
        let gguf = GgufFile {
            version: GGUF_VERSION_3,
            tensor_count: tensors.len() as u64,
            metadata: complete_muse_glimmer_dflash_metadata(),
            tensors,
            alignment: GGUF_DEFAULT_ALIGNMENT,
            data_offset: 0,
        };
        let root = std::env::temp_dir().join(format!(
            "mlx-node-muse-dense-target-quant-draft-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .expect("system clock after epoch")
                .as_nanos()
        ));
        fs::create_dir_all(&root).expect("create config directory");
        let config_path = root.join("config.json");
        fs::write(
            &config_path,
            serde_json::to_vec(&valid_muse_target_config()).expect("serialize dense target config"),
        )
        .expect("write dense target config");

        let prepared = prepare_muse_secondary_config(&config_path, &gguf, true)
            .expect("prepare K-quant DFlash with dense target")
            .expect("companion config update");
        let config: serde_json::Value =
            serde_json::from_str(&prepared).expect("parse companion config");
        for block in ["quantization", "quantization_config"] {
            assert_eq!(config[block]["bits"], 4);
            assert_eq!(config[block]["group_size"], 32);
            assert_eq!(config[block]["mode"], "q4k");
            assert_eq!(
                config[block]["language_model.model.layers.0.self_attn.q_proj"]["mode"],
                "q4k"
            );
        }
        assert_eq!(config["dflash_config"]["block_size"], 16);
        fs::remove_dir_all(root).ok();
    }

    #[test]
    fn companion_seed_does_not_rescope_draft_keys_into_the_target_namespace() {
        use crate::models::muse_glimmer::persistence::{
            muse_projection_quant, quant_lookup_prefix,
        };
        use crate::models::quant_dispatch::{
            PerLayerMode, PerLayerQuant, load_quant_settings_from_disk,
        };

        let mut tensors = complete_muse_glimmer_dflash_tensors();
        tensors
            .iter_mut()
            .find(|tensor| tensor.name == "blk.0.attn_q.weight")
            .expect("complete DFlash tensor inventory")
            .tensor_type = GgufTensorType::Q4K;
        let gguf = GgufFile {
            version: GGUF_VERSION_3,
            tensor_count: tensors.len() as u64,
            metadata: complete_muse_glimmer_dflash_metadata(),
            tensors,
            alignment: GGUF_DEFAULT_ALIGNMENT,
            data_offset: 0,
        };
        let root = std::env::temp_dir().join(format!(
            "mlx-node-muse-companion-seed-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .expect("system clock after epoch")
                .as_nanos()
        ));
        fs::create_dir_all(&root).expect("create config directory");
        let config_path = root.join("config.json");
        let primary = valid_muse_target_config();
        assert!(
            primary.get("quantization").is_none() && primary.get("quantization_config").is_none(),
            "ANTI-VACUITY: the fixture must carry NEITHER alias, or the companion never seeds \
             the block and nothing below is exercised"
        );
        fs::write(
            &config_path,
            serde_json::to_vec(&primary).expect("serialize dense target config"),
        )
        .expect("write dense target config");

        let prepared = prepare_muse_secondary_config(&config_path, &gguf, true)
            .expect("prepare K-quant DFlash with dense target")
            .expect("companion config update");
        let config: serde_json::Value =
            serde_json::from_str(&prepared).expect("parse companion config");

        assert_eq!(
            config["quantization"], config["quantization_config"],
            "aliases must agree or the loader refuses the checkpoint"
        );
        for block in ["quantization", "quantization_config"] {
            assert_eq!(
                config[block]["language_model.model.layers.0.self_attn.q_proj"]["mode"], "q4k",
                "the draft's own override must survive in '{block}'"
            );
            assert!(
                config[block]
                    .get("language_model.model.language_model.layers.0.self_attn.q_proj")
                    .is_none(),
                "'{block}' rescoped the draft's own key into the target's namespace: {}",
                config[block]
            );
        }

        fs::write(&config_path, &prepared).expect("write prepared config");
        let (bits, group_size, top_mode, overrides) =
            load_quant_settings_from_disk(&root, 4, 64).expect("load prepared quant settings");
        let default = PerLayerQuant {
            bits,
            group_size,
            mode: top_mode.unwrap_or(PerLayerMode::Affine),
            input_amax: None,
            layout: Default::default(),
        };
        assert_eq!(
            muse_projection_quant("layers.0.self_attn.q_proj", &overrides, default).mode,
            PerLayerMode::Q4K,
            "the draft projection must still resolve to its own K-quant geometry"
        );
        // Spelling-independent: the loader normalizes every config key, so a
        // companion entry under ANY spelling that reduces to a target
        // projection's scoped key silently retypes that projection.
        let layers = config["text_config"]["num_hidden_layers"]
            .as_u64()
            .expect("fixture states the target layer count");
        let mut target_prefixes = vec!["model.language_model.embed_tokens".to_string()];
        for index in 0..layers {
            for projection in [
                "self_attn.q_proj",
                "self_attn.k_proj",
                "self_attn.v_proj",
                "self_attn.o_proj",
                "self_attn.gate_proj",
                "mlp.gate_proj",
                "mlp.up_proj",
                "mlp.down_proj",
            ] {
                target_prefixes.push(format!("model.language_model.layers.{index}.{projection}"));
            }
        }
        for prefix in target_prefixes {
            let scoped = quant_lookup_prefix(&prefix);
            assert!(
                !overrides.contains_key(&scoped),
                "a companion profile resolved onto target projection '{prefix}' as '{scoped}'"
            );
        }
        fs::remove_dir_all(root).ok();
    }

    #[test]
    fn a_second_companion_pass_over_a_merged_config_is_refused() {
        let mut tensors = complete_muse_glimmer_dflash_tensors();
        tensors
            .iter_mut()
            .find(|tensor| tensor.name == "blk.0.attn_q.weight")
            .expect("complete DFlash tensor inventory")
            .tensor_type = GgufTensorType::Q4K;
        let gguf = GgufFile {
            version: GGUF_VERSION_3,
            tensor_count: tensors.len() as u64,
            metadata: complete_muse_glimmer_dflash_metadata(),
            tensors,
            alignment: GGUF_DEFAULT_ALIGNMENT,
            data_offset: 0,
        };
        let root = std::env::temp_dir().join(format!(
            "mlx-node-muse-repeat-companion-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .expect("system clock after epoch")
                .as_nanos()
        ));
        fs::create_dir_all(&root).expect("create config directory");
        let config_path = root.join("config.json");
        fs::write(
            &config_path,
            serde_json::to_vec(&valid_muse_target_config()).expect("serialize dense target config"),
        )
        .expect("write dense target config");

        let first = prepare_muse_secondary_config(&config_path, &gguf, true)
            .expect("first companion pass")
            .expect("companion config update");
        let merged: serde_json::Value =
            serde_json::from_str(&first).expect("parse merged companion config");
        assert!(
            merged.get("dflash_config").is_some(),
            "ANTI-VACUITY: pass 1 must write the marker the guard keys on"
        );
        for block in ["quantization", "quantization_config"] {
            assert_eq!(
                merged[block]["language_model.model.layers.0.self_attn.q_proj"]["mode"], "q4k",
                "ANTI-VACUITY: pass 1 must record the draft profile in '{block}', or the \
                 phantom check below passes on an empty block"
            );
            assert!(
                merged[block]
                    .get("language_model.model.language_model.layers.0.self_attn.q_proj")
                    .is_none(),
                "ANTI-VACUITY: pass 1 already produced the phantom, so a refused pass 2 \
                 would prove nothing: {}",
                merged[block]
            );
        }

        fs::write(&config_path, &first).expect("feed pass 1 output back as the target config");
        let error = prepare_muse_secondary_config(&config_path, &gguf, true)
            .expect_err("a repeated companion merge must be refused");
        assert!(
            error.reason.contains("carries a merged DFlash companion")
                && error
                    .reason
                    .contains("language_model.model.layers.0.self_attn.q_proj"),
            "unexpected error: {}",
            error.reason
        );
        fs::remove_dir_all(root).ok();
    }

    #[tokio::test]
    async fn a_primary_copied_dflash_marker_does_not_refuse_the_draft_pass() {
        if !crate::test_support::in_own_process(
            "utils::gguf::tests::a_primary_copied_dflash_marker_does_not_refuse_the_draft_pass",
        ) {
            return;
        }
        // `--config-dir` at an already converted Muse directory copies that
        // directory's `dflash_config` into the fresh staged output, so the
        // marker on its own does not mean the staged block has been merged.
        let mut tensors = complete_muse_glimmer_dflash_tensors();
        tensors
            .iter_mut()
            .find(|tensor| tensor.name == "blk.0.attn_q.weight")
            .expect("complete DFlash tensor inventory")
            .tensor_type = GgufTensorType::Q4K;
        let draft = GgufFile {
            version: GGUF_VERSION_3,
            tensor_count: tensors.len() as u64,
            metadata: complete_muse_glimmer_dflash_metadata(),
            tensors,
            alignment: GGUF_DEFAULT_ALIGNMENT,
            data_offset: 0,
        };

        let root = std::env::temp_dir().join(format!(
            "mlx-node-muse-copied-marker-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .expect("system clock after epoch")
                .as_nanos()
        ));
        let source = root.join("converted");
        let output = root.join("output");
        fs::create_dir_all(&source).expect("create converted source directory");

        // The `--config-dir` directory is a real previous conversion, so its
        // config is exactly what a completed DFlash merge writes.
        let seed = source.join("config.json");
        fs::write(
            &seed,
            serde_json::to_vec(&valid_muse_target_config()).expect("serialize dense target config"),
        )
        .expect("write dense target config");
        let previous = prepare_muse_secondary_config(&seed, &draft, true)
            .expect("previous companion pass")
            .expect("companion config update");
        fs::write(&seed, &previous).expect("install the previous run's merged config");
        let previous: serde_json::Value =
            serde_json::from_str(&previous).expect("parse the previous merged config");
        assert!(
            previous.get("dflash_config").is_some()
                && previous["quantization"]
                    .get("language_model.model.layers.0.self_attn.q_proj")
                    .is_some(),
            "ANTI-VACUITY: the copied directory must carry both the marker and the previous \
             draft's own override, or nothing below is exercised: {previous}"
        );

        // Two source profiles, so `preserved_source_quantization` names every
        // tensor and the regenerated block is observably in the target
        // namespace rather than merely empty.
        let mut q4_0 = [0u8; 18];
        q4_0[..2].copy_from_slice(&half::f16::from_f32(0.5).to_bits().to_le_bytes());
        q4_0[2..].fill(0x87);
        let mut q4_1 = [0u8; 20];
        q4_1[..2].copy_from_slice(&half::f16::from_f32(0.5).to_bits().to_le_bytes());
        q4_1[2..4].copy_from_slice(&half::f16::from_f32(-0.25).to_bits().to_le_bytes());
        q4_1[4..].fill(0x87);
        let gguf_data = build_minimal_gguf(
            &[(
                "general.architecture",
                GgufMetaValue::String("muse-glimmer".to_string()),
            )],
            &[
                ("blk.0.attn_q.weight", &[32, 1], GgufTensorType::Q4_0, &q4_0),
                ("blk.1.attn_q.weight", &[32, 1], GgufTensorType::Q4_1, &q4_1),
            ],
        );
        let input = root.join("model.gguf");
        fs::write(&input, gguf_data).expect("write Muse main GGUF");

        convert_gguf_to_safetensors(GgufConversionOptions {
            input_path: input.to_string_lossy().into_owned(),
            output_dir: output.to_string_lossy().into_owned(),
            config_source_dir: Some(source.to_string_lossy().into_owned()),
            dtype: None,
            verbose: Some(false),
            quantize: Some(false),
            quant_bits: None,
            quant_group_size: None,
            quant_mode: None,
            quant_recipe: None,
            imatrix_path: None,
            output_filename: None,
            vlm_key_prefix: Some(false),
            quant_mxfp: Some(false),
            import_k_quants: Some(false),
            native_qwen35_layout: None,
        })
        .await
        .expect("primary Muse conversion");

        let staged_path = output.join("config.json");
        let staged: serde_json::Value =
            serde_json::from_slice(&fs::read(&staged_path).expect("read staged config"))
                .expect("parse staged config");
        assert!(
            staged.get("dflash_config").is_some(),
            "ANTI-VACUITY: the primary pass must copy the marker through, or the draft pass \
             below never reaches the guard: {staged}"
        );
        for block in ["quantization", "quantization_config"] {
            assert!(
                staged[block]
                    .as_object()
                    .expect("the primary pass rewrites both aliases")
                    .keys()
                    .all(|key| !key.starts_with("language_model.model.layers.")),
                "the primary pass kept the previous draft's overrides in '{block}': {}",
                staged[block]
            );
            assert_eq!(
                staged[block]["language_model.model.language_model.layers.0.self_attn.q_proj"]["mode"],
                "affine",
                "the regenerated block must describe the new weights in the target namespace"
            );
        }

        let prepared = prepare_muse_secondary_config(&staged_path, &draft, true)
            .expect("a primary-copied marker must not refuse the draft pass")
            .expect("companion config update");
        let merged: serde_json::Value =
            serde_json::from_str(&prepared).expect("parse merged companion config");
        fs::remove_dir_all(root).ok();

        for block in ["quantization", "quantization_config"] {
            assert_eq!(
                merged[block]["language_model.model.layers.0.self_attn.q_proj"]["mode"], "q4k",
                "the draft's own override must land in '{block}'"
            );
            assert_eq!(
                merged[block]["language_model.model.language_model.layers.0.self_attn.q_proj"]["mode"],
                "affine",
                "the target's regenerated override must survive in '{block}'"
            );
        }
    }

    #[tokio::test]
    async fn a_dense_primary_keeps_the_copied_block_so_the_draft_pass_is_refused() {
        if !crate::test_support::in_own_process(
            "utils::gguf::tests::a_dense_primary_keeps_the_copied_block_so_the_draft_pass_is_refused",
        ) {
            return;
        }
        // The sibling test above covers a primary that rebuilds the block. A
        // primary whose GGUF carries no quantized tensor and that is not asked
        // to quantize writes neither alias, so the previous run's block reaches
        // the staged output verbatim — draft overrides included, in the
        // namespace a target override also uses.
        let mut tensors = complete_muse_glimmer_dflash_tensors();
        tensors
            .iter_mut()
            .find(|tensor| tensor.name == "blk.0.attn_q.weight")
            .expect("complete DFlash tensor inventory")
            .tensor_type = GgufTensorType::Q4K;
        let draft = GgufFile {
            version: GGUF_VERSION_3,
            tensor_count: tensors.len() as u64,
            metadata: complete_muse_glimmer_dflash_metadata(),
            tensors,
            alignment: GGUF_DEFAULT_ALIGNMENT,
            data_offset: 0,
        };

        let root = std::env::temp_dir().join(format!(
            "mlx-node-muse-dense-primary-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .expect("system clock after epoch")
                .as_nanos()
        ));
        let source = root.join("converted");
        let output = root.join("output");
        fs::create_dir_all(&source).expect("create converted source directory");

        let seed = source.join("config.json");
        fs::write(
            &seed,
            serde_json::to_vec(&valid_muse_target_config()).expect("serialize dense target config"),
        )
        .expect("write dense target config");
        let previous = prepare_muse_secondary_config(&seed, &draft, true)
            .expect("previous companion pass")
            .expect("companion config update");
        fs::write(&seed, &previous).expect("install the previous run's merged config");
        let previous: serde_json::Value =
            serde_json::from_str(&previous).expect("parse the previous merged config");
        assert!(
            previous.get("dflash_config").is_some()
                && previous["quantization"]
                    .get("language_model.model.layers.0.self_attn.q_proj")
                    .is_some(),
            "ANTI-VACUITY: the copied directory must carry both the marker and the previous \
             draft's own override, or nothing below is exercised: {previous}"
        );

        let f16_weight = vec![0u8; 32 * 2];
        let gguf_data = build_minimal_gguf(
            &[(
                "general.architecture",
                GgufMetaValue::String("muse-glimmer".to_string()),
            )],
            &[(
                "blk.0.attn_q.weight",
                &[32, 1],
                GgufTensorType::F16,
                &f16_weight,
            )],
        );
        let input = root.join("model.gguf");
        fs::write(&input, gguf_data).expect("write Muse main GGUF");

        let primary =
            parse_gguf(input.to_string_lossy().into_owned()).expect("parse Muse main GGUF");
        assert!(
            preserved_source_quantization(&primary, true, &std::collections::BTreeSet::new())
                .expect("primary source quantization")
                .is_none(),
            "ANTI-VACUITY: the primary GGUF must be entirely dense, or the conversion takes \
             the rebuilding arm the sibling test already covers"
        );

        convert_gguf_to_safetensors(GgufConversionOptions {
            input_path: input.to_string_lossy().into_owned(),
            output_dir: output.to_string_lossy().into_owned(),
            config_source_dir: Some(source.to_string_lossy().into_owned()),
            dtype: None,
            verbose: Some(false),
            quantize: Some(false),
            quant_bits: None,
            quant_group_size: None,
            quant_mode: None,
            quant_recipe: None,
            imatrix_path: None,
            output_filename: None,
            vlm_key_prefix: Some(false),
            quant_mxfp: Some(false),
            import_k_quants: Some(false),
            native_qwen35_layout: None,
        })
        .await
        .expect("primary Muse conversion");

        let staged_path = output.join("config.json");
        let staged: serde_json::Value =
            serde_json::from_slice(&fs::read(&staged_path).expect("read staged config"))
                .expect("parse staged config");
        for block in ["quantization", "quantization_config"] {
            assert_eq!(
                staged[block], previous[block],
                "a dense primary must leave '{block}' exactly as --config-dir wrote it"
            );
        }

        let error = prepare_muse_secondary_config(&staged_path, &draft, true)
            .expect_err("a copied draft override must refuse the draft pass");
        fs::remove_dir_all(root).ok();
        assert!(
            error.reason.contains("carries a merged DFlash companion")
                && error
                    .reason
                    .contains("language_model.model.layers.0.self_attn.q_proj"),
            "unexpected error: {}",
            error.reason
        );
    }

    #[test]
    fn a_copied_draft_override_refuses_even_a_vision_companion() {
        // The rescope walks the TARGET block, not the companion's own profiles,
        // so a vision pass over a block that still holds the previous draft's
        // entries invents the same phantom a second draft pass would.
        let mut draft_tensors = complete_muse_glimmer_dflash_tensors();
        draft_tensors
            .iter_mut()
            .find(|tensor| tensor.name == "blk.0.attn_q.weight")
            .expect("complete DFlash tensor inventory")
            .tensor_type = GgufTensorType::Q4K;
        let draft = GgufFile {
            version: GGUF_VERSION_3,
            tensor_count: draft_tensors.len() as u64,
            metadata: complete_muse_glimmer_dflash_metadata(),
            tensors: draft_tensors,
            alignment: GGUF_DEFAULT_ALIGNMENT,
            data_offset: 0,
        };
        let vision = GgufFile {
            version: GGUF_VERSION_3,
            tensor_count: 1,
            metadata: muse_glimmer_mmproj_metadata(),
            tensors: vec![GgufTensorInfo {
                name: "v.blk.0.attn_q.weight".to_string(),
                n_dims: 2,
                dims: vec![1536, 1536],
                tensor_type: GgufTensorType::Q4K,
                offset: 0,
            }],
            alignment: GGUF_DEFAULT_ALIGNMENT,
            data_offset: 0,
        };

        let root = std::env::temp_dir().join(format!(
            "mlx-node-muse-vision-after-merge-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .expect("system clock after epoch")
                .as_nanos()
        ));
        fs::create_dir_all(&root).expect("create config directory");
        let config_path = root.join("config.json");
        fs::write(
            &config_path,
            serde_json::to_vec(&valid_muse_target_config()).expect("serialize dense target config"),
        )
        .expect("write dense target config");
        let merged = prepare_muse_secondary_config(&config_path, &draft, true)
            .expect("draft pass")
            .expect("companion config update");
        fs::write(&config_path, &merged).expect("install the merged config");
        let on_disk: serde_json::Value =
            serde_json::from_slice(&fs::read(&config_path).expect("read back merged config"))
                .expect("parse merged config");
        assert!(
            on_disk.get("dflash_config").is_some()
                && on_disk["quantization"]
                    .get("language_model.model.layers.0.self_attn.q_proj")
                    .is_some(),
            "ANTI-VACUITY: the config this pass reads must carry both the marker and an \
             unattributable entry, or the refusal below proves nothing: {on_disk}"
        );

        let error = prepare_muse_secondary_config(&config_path, &vision, true)
            .expect_err("a vision pass must not rescope the previous draft's overrides");
        fs::remove_dir_all(root).ok();
        assert!(
            error.reason.contains("carries a merged DFlash companion")
                && error
                    .reason
                    .contains("language_model.model.layers.0.self_attn.q_proj"),
            "unexpected error: {}",
            error.reason
        );
    }

    #[test]
    fn a_quantized_mmproj_companion_is_not_refused_by_the_dflash_guard() {
        // The marker alone is not the signal: this block holds no entry under
        // the namespace the rescope walks, so a mixed-quant mmproj must still
        // record its own modes.
        let tensors = vec![
            GgufTensorInfo {
                name: "v.blk.0.attn_q.weight".to_string(),
                n_dims: 2,
                dims: vec![1536, 1536],
                tensor_type: GgufTensorType::Q4K,
                offset: 0,
            },
            GgufTensorInfo {
                name: "v.blk.0.attn_out.weight".to_string(),
                n_dims: 2,
                dims: vec![1536, 1536],
                tensor_type: GgufTensorType::Q6K,
                offset: 0,
            },
        ];
        let gguf = GgufFile {
            version: GGUF_VERSION_3,
            tensor_count: tensors.len() as u64,
            metadata: muse_glimmer_mmproj_metadata(),
            tensors,
            alignment: GGUF_DEFAULT_ALIGNMENT,
            data_offset: 0,
        };
        let root = std::env::temp_dir().join(format!(
            "mlx-node-muse-mmproj-after-dflash-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .expect("system clock after epoch")
                .as_nanos()
        ));
        fs::create_dir_all(&root).expect("create config directory");
        let config_path = root.join("config.json");
        let mut primary = valid_muse_target_config();
        primary["dflash_config"] = serde_json::json!({"block_size": 16});
        fs::write(
            &config_path,
            serde_json::to_vec(&primary).expect("serialize merged target config"),
        )
        .expect("write merged target config");
        let on_disk: serde_json::Value =
            serde_json::from_slice(&fs::read(&config_path).expect("read back target config"))
                .expect("parse target config");
        assert!(
            on_disk.get("dflash_config").is_some(),
            "ANTI-VACUITY: the config this pass reads must carry the marker, or the guard is \
             never reached and the 'is_dflash' conjunct goes unobserved"
        );

        let prepared = prepare_muse_secondary_config(&config_path, &gguf, true)
            .expect("a vision companion writes no draft profiles and must not be refused")
            .expect("companion config update");
        let config: serde_json::Value =
            serde_json::from_str(&prepared).expect("parse companion config");
        fs::remove_dir_all(root).ok();

        for block in ["quantization", "quantization_config"] {
            assert_eq!(
                config[block]["language_model.model.vision_tower.layers.0.attn.q_proj"]["mode"],
                "q4k"
            );
            assert_eq!(
                config[block]["language_model.model.vision_tower.layers.0.attn.proj"]["mode"],
                "q6k"
            );
        }
    }

    #[test]
    fn a_null_dflash_marker_does_not_refuse_the_first_companion_pass() {
        // `dflash_config` is optional, so a config may spell its absence out as
        // an explicit null. The loader reads that as no companion, and the
        // guard has to agree: an unscoped target override beside a null marker
        // is the target's own, not a previous draft pass's.
        let mut tensors = complete_muse_glimmer_dflash_tensors();
        tensors
            .iter_mut()
            .find(|tensor| tensor.name == "blk.0.attn_q.weight")
            .expect("complete DFlash tensor inventory")
            .tensor_type = GgufTensorType::Q4K;
        let gguf = GgufFile {
            version: GGUF_VERSION_3,
            tensor_count: tensors.len() as u64,
            metadata: complete_muse_glimmer_dflash_metadata(),
            tensors,
            alignment: GGUF_DEFAULT_ALIGNMENT,
            data_offset: 0,
        };
        let root = std::env::temp_dir().join(format!(
            "mlx-node-muse-null-dflash-marker-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .expect("system clock after epoch")
                .as_nanos()
        ));
        fs::create_dir_all(&root).expect("create config directory");
        let config_path = root.join("config.json");
        let target = serde_json::json!({"bits": 6, "group_size": 16, "mode": "q6k"});
        let mut primary = valid_muse_target_config();
        primary["dflash_config"] = serde_json::Value::Null;
        for alias in ["quantization", "quantization_config"] {
            primary[alias] = serde_json::json!({
                "bits": 6,
                "group_size": 16,
                "mode": "q6k",
                "language_model.model.layers.0.self_attn.q_proj": target.clone(),
            });
        }
        fs::write(
            &config_path,
            serde_json::to_vec(&primary).expect("serialize primary config"),
        )
        .expect("write primary config");

        let raw = fs::read_to_string(&config_path).expect("read back primary config");
        let on_disk: serde_json::Value = serde_json::from_str(&raw).expect("parse primary config");
        assert_eq!(
            on_disk.get("dflash_config"),
            Some(&serde_json::Value::Null),
            "ANTI-VACUITY: the config this pass reads must carry the marker key with a null \
             value, or key presence and a real companion are indistinguishable here: {on_disk}"
        );
        assert!(
            on_disk["quantization"]
                .get("language_model.model.layers.0.self_attn.q_proj")
                .is_some(),
            "ANTI-VACUITY: the block must hold an unscoped entry, or the guard's second \
             conjunct is never reached: {on_disk}"
        );
        assert!(
            crate::models::muse_glimmer::config::MuseGlimmerConfig::from_json_str(&raw)
                .expect("the null-marker config must still load")
                .dflash_config
                .is_none(),
            "ANTI-VACUITY: the loader must read the null as absent, or this config does \
             describe a merged companion and refusing it is right"
        );

        let prepared = prepare_muse_secondary_config(&config_path, &gguf, true)
            .expect("a null marker is not a merged companion")
            .expect("companion config update");
        let config: serde_json::Value =
            serde_json::from_str(&prepared).expect("parse companion config");
        fs::remove_dir_all(root).ok();

        assert_eq!(
            config["quantization"], config["quantization_config"],
            "aliases must agree or the loader refuses the checkpoint"
        );
        for block in ["quantization", "quantization_config"] {
            assert_eq!(config[block]["mode"], "q6k");
            assert_eq!(
                config[block]["language_model.model.language_model.layers.0.self_attn.q_proj"]["mode"],
                "q6k",
                "the target override must be rescoped, not dropped"
            );
            assert_eq!(
                config[block]["language_model.model.layers.0.self_attn.q_proj"]["mode"], "q4k",
                "the draft profile owns the unscoped namespace after the rescope"
            );
        }
        assert_eq!(config["dflash_config"]["block_size"], 16);
    }

    #[test]
    fn companion_quantization_keeps_target_and_dflash_layers_distinct() {
        let mut tensors = complete_muse_glimmer_dflash_tensors();
        tensors
            .iter_mut()
            .find(|tensor| tensor.name == "blk.0.attn_q.weight")
            .expect("complete DFlash tensor inventory")
            .tensor_type = GgufTensorType::Q4K;
        let gguf = GgufFile {
            version: GGUF_VERSION_3,
            tensor_count: tensors.len() as u64,
            metadata: complete_muse_glimmer_dflash_metadata(),
            tensors,
            alignment: GGUF_DEFAULT_ALIGNMENT,
            data_offset: 0,
        };
        let root = std::env::temp_dir().join(format!(
            "mlx-node-muse-quant-scope-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .expect("system clock after epoch")
                .as_nanos()
        ));
        fs::create_dir_all(&root).expect("create config directory");
        let config_path = root.join("config.json");
        let target = serde_json::json!({"bits": 6, "group_size": 16, "mode": "q6k"});
        let mut primary = valid_muse_target_config();
        primary["quantization"] = serde_json::json!({
            "bits": 6,
            "group_size": 16,
            "mode": "q6k",
            "language_model.model.layers.0.self_attn.q_proj": target.clone(),
        });
        primary["quantization_config"] = serde_json::json!({
            "bits": 6,
            "group_size": 16,
            "mode": "q6k",
            "language_model.model.layers.0.self_attn.q_proj": target,
        });
        fs::write(
            &config_path,
            serde_json::to_vec(&primary).expect("serialize primary config"),
        )
        .expect("write primary config");

        let prepared = prepare_muse_secondary_config(&config_path, &gguf, true)
            .expect("prepare companion quantization")
            .expect("companion config update");
        let config: serde_json::Value =
            serde_json::from_str(&prepared).expect("parse companion config");
        for block in ["quantization", "quantization_config"] {
            assert_eq!(
                config[block]["language_model.model.language_model.layers.0.self_attn.q_proj"]["mode"],
                "q6k"
            );
            assert_eq!(
                config[block]["language_model.model.layers.0.self_attn.q_proj"]["mode"],
                "q4k"
            );
        }
        fs::remove_dir_all(root).ok();
    }

    #[test]
    fn single_alias_target_does_not_produce_disagreeing_companion_aliases() {
        // convert emits only `quantization`. Seeding the absent alias from the
        // companion block instead of the sibling made the two disagree, and
        // `select_quantization_block` rejects that outright — the model would
        // not load at all.
        let mut tensors = complete_muse_glimmer_dflash_tensors();
        tensors
            .iter_mut()
            .find(|tensor| tensor.name == "blk.0.attn_q.weight")
            .expect("complete DFlash tensor inventory")
            .tensor_type = GgufTensorType::Q4K;
        let gguf = GgufFile {
            version: GGUF_VERSION_3,
            tensor_count: tensors.len() as u64,
            metadata: complete_muse_glimmer_dflash_metadata(),
            tensors,
            alignment: GGUF_DEFAULT_ALIGNMENT,
            data_offset: 0,
        };

        let root = std::env::temp_dir().join(format!(
            "mlx-node-muse-single-alias-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .expect("system clock after epoch")
                .as_nanos()
        ));
        fs::create_dir_all(&root).expect("create config directory");
        let config_path = root.join("config.json");
        let mut primary = valid_muse_target_config();
        primary["quantization"] = serde_json::json!({
            "bits": 6,
            "group_size": 16,
            "mode": "q6k",
            "language_model.model.layers.0.self_attn.q_proj": {
                "bits": 6, "group_size": 16, "mode": "q6k"
            },
        });
        assert!(
            primary.get("quantization_config").is_none(),
            "ANTI-VACUITY: the fixture must carry exactly ONE alias, or this \
             test cannot observe the divergence"
        );
        fs::write(
            &config_path,
            serde_json::to_vec(&primary).expect("serialize primary config"),
        )
        .expect("write primary config");

        let prepared = prepare_muse_secondary_config(&config_path, &gguf, true)
            .expect("prepare companion quantization")
            .expect("companion config update");
        let config: serde_json::Value =
            serde_json::from_str(&prepared).expect("parse companion config");

        assert_eq!(
            config["quantization"], config["quantization_config"],
            "aliases must agree or the loader refuses the checkpoint"
        );
        // The seed came from the sibling, so the target's own geometry and its
        // rescoped override survive in both.
        for block in ["quantization", "quantization_config"] {
            assert_eq!(config[block]["mode"], "q6k");
            assert_eq!(
                config[block]["language_model.model.language_model.layers.0.self_attn.q_proj"]["mode"],
                "q6k"
            );
            assert_eq!(
                config[block]["language_model.model.layers.0.self_attn.q_proj"]["mode"],
                "q4k"
            );
        }
        fs::remove_dir_all(root).ok();
    }

    #[tokio::test]
    async fn invalid_dflash_metadata_does_not_replace_an_existing_sidecar() {
        if !crate::test_support::in_own_process(
            "utils::gguf::tests::invalid_dflash_metadata_does_not_replace_an_existing_sidecar",
        ) {
            return;
        }
        let root = std::env::temp_dir().join(format!(
            "mlx-node-muse-dflash-preflight-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .expect("system clock after epoch")
                .as_nanos()
        ));
        let output = root.join("output");
        fs::create_dir_all(&output).expect("create output directory");
        fs::write(output.join("config.json"), "{}").expect("write primary config");
        let sidecar = output.join("draft.safetensors");
        let sentinel = b"previous valid DFlash sidecar";
        fs::write(&sidecar, sentinel).expect("write sidecar sentinel");

        let scalar = 1.0f32.to_le_bytes();
        let gguf = build_minimal_gguf(
            &[(
                "general.architecture",
                GgufMetaValue::String("dflash".to_string()),
            )],
            &[("output_norm.weight", &[1], GgufTensorType::F32, &scalar)],
        );
        let input = root.join("draft.gguf");
        fs::write(&input, gguf).expect("write malformed DFlash GGUF");

        let outcome = convert_gguf_to_safetensors(GgufConversionOptions {
            input_path: input.to_string_lossy().into_owned(),
            output_dir: output.to_string_lossy().into_owned(),
            config_source_dir: None,
            dtype: None,
            verbose: Some(false),
            quantize: Some(false),
            quant_bits: None,
            quant_group_size: None,
            quant_mode: None,
            quant_recipe: None,
            imatrix_path: None,
            output_filename: Some("draft.safetensors".to_string()),
            vlm_key_prefix: Some(false),
            quant_mxfp: Some(false),
            import_k_quants: Some(true),
            native_qwen35_layout: None,
        })
        .await;
        let error = match outcome {
            Ok(_) => panic!("missing DFlash metadata must fail preflight"),
            Err(error) => error,
        };
        assert!(
            error.reason.contains("target_layers"),
            "unexpected preflight error: {}",
            error.reason
        );
        assert_eq!(
            fs::read(&sidecar).expect("read preserved sidecar"),
            sentinel,
            "failed companion validation replaced the existing sidecar"
        );
        fs::remove_dir_all(root).ok();
    }

    #[tokio::test]
    async fn incomplete_dflash_inventory_fails_preflight_and_preserves_sidecar() {
        if !crate::test_support::in_own_process(
            "utils::gguf::tests::incomplete_dflash_inventory_fails_preflight_and_preserves_sidecar",
        ) {
            return;
        }
        let root = std::env::temp_dir().join(format!(
            "mlx-node-muse-dflash-inventory-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .expect("system clock after epoch")
                .as_nanos()
        ));
        let output = root.join("output");
        fs::create_dir_all(&output).expect("create output directory");
        fs::write(
            output.join("config.json"),
            serde_json::to_vec(&valid_muse_target_config()).expect("serialize target config"),
        )
        .expect("write primary config");
        let sidecar = output.join("draft.safetensors");
        let sentinel = b"previous complete DFlash sidecar";
        fs::write(&sidecar, sentinel).expect("write sidecar sentinel");

        let scalar = 1.0f32.to_le_bytes();
        let gguf = build_minimal_gguf(
            &[
                (
                    "general.architecture",
                    GgufMetaValue::String("dflash".to_string()),
                ),
                ("dflash.block_count", GgufMetaValue::Uint32(5)),
                ("dflash.block_size", GgufMetaValue::Uint32(16)),
                ("dflash.embedding_length", GgufMetaValue::Uint32(6656)),
                ("dflash.feed_forward_length", GgufMetaValue::Uint32(1536)),
                ("dflash.attention.head_count", GgufMetaValue::Uint32(8)),
                ("dflash.attention.head_count_kv", GgufMetaValue::Uint32(2)),
                ("dflash.attention.key_length", GgufMetaValue::Uint32(64)),
                (
                    "dflash.attention.sliding_window",
                    GgufMetaValue::Uint32(2048),
                ),
                ("dflash.context_length", GgufMetaValue::Uint32(131_072)),
                (
                    "dflash.target_layers",
                    GgufMetaValue::ArrayI32(vec![1, 8, 16]),
                ),
                (
                    "dflash.attention.layer_norm_rms_epsilon",
                    GgufMetaValue::Float32(1e-6),
                ),
                ("dflash.rope.freq_base", GgufMetaValue::Float32(10_000.0)),
                (
                    "tokenizer.ggml.mask_token_id",
                    GgufMetaValue::Uint32(201_818),
                ),
            ],
            &[("output_norm.weight", &[6656], GgufTensorType::F32, &scalar)],
        );
        let input = root.join("draft.gguf");
        fs::write(&input, gguf).expect("write incomplete DFlash GGUF");

        let error = preflight_muse_dflash_gguf(
            input.to_string_lossy().into_owned(),
            output.to_string_lossy().into_owned(),
        )
        .expect_err("preflight must reject an incomplete tensor inventory");
        assert!(error.reason.contains("missing required tensor 'fc.weight'"));

        let outcome = convert_gguf_to_safetensors(GgufConversionOptions {
            input_path: input.to_string_lossy().into_owned(),
            output_dir: output.to_string_lossy().into_owned(),
            config_source_dir: None,
            dtype: None,
            verbose: Some(false),
            quantize: Some(false),
            quant_bits: None,
            quant_group_size: None,
            quant_mode: None,
            quant_recipe: None,
            imatrix_path: None,
            output_filename: Some("draft.safetensors".to_string()),
            vlm_key_prefix: Some(false),
            quant_mxfp: Some(false),
            import_k_quants: Some(true),
            native_qwen35_layout: None,
        })
        .await;
        let error = match outcome {
            Ok(_) => panic!("direct conversion must reject incomplete DFlash"),
            Err(error) => error,
        };
        assert!(error.reason.contains("missing required tensor 'fc.weight'"));
        assert_eq!(
            fs::read(&sidecar).expect("read preserved sidecar"),
            sentinel,
            "incomplete companion replaced the existing sidecar"
        );
        fs::remove_dir_all(root).ok();
    }

    #[test]
    fn gemma4_mapping_keeps_four_norms_distinct_and_drops_rope_cache() {
        let metadata = gemma4_metadata();
        let cases = [
            (
                "blk.7.attn_norm.weight",
                Some("model.layers.7.input_layernorm.weight"),
            ),
            (
                "blk.7.post_attention_norm.weight",
                Some("model.layers.7.post_attention_layernorm.weight"),
            ),
            (
                "blk.7.ffn_norm.weight",
                Some("model.layers.7.pre_feedforward_layernorm.weight"),
            ),
            (
                "blk.7.post_ffw_norm.weight",
                Some("model.layers.7.post_feedforward_layernorm.weight"),
            ),
            (
                "blk.7.layer_output_scale.weight",
                Some("model.layers.7.layer_scalar"),
            ),
            ("rope_freqs.weight", None),
        ];
        for (source, expected) in cases {
            assert_eq!(
                gguf_name_to_hf_for_metadata(source, &metadata).as_deref(),
                expected,
                "mapping mismatch for {source}"
            );
        }
    }

    #[test]
    fn gemma4_mapping_rejects_destination_collisions() {
        let weights = HashMap::from([
            (
                "blk.0.ffn_norm.weight".to_string(),
                MxArray::from_float32(&[1.0], &[1]).unwrap(),
            ),
            (
                "model.layers.0.pre_feedforward_layernorm.weight".to_string(),
                MxArray::from_float32(&[2.0], &[1]).unwrap(),
            ),
        ]);
        let err = match remap_keys(weights, &gemma4_metadata()) {
            Ok(_) => panic!("colliding Gemma4 keys unexpectedly remapped"),
            Err(err) => err,
        };
        let message = format!("{err}");
        assert!(message.contains("GGUF key remap collision"));
        assert!(message.contains("blk.0.ffn_norm.weight"));
        assert!(message.contains("model.layers.0.pre_feedforward_layernorm.weight"));
        assert!(message.contains("model.layers.0.pre_feedforward_layernorm.weight'"));
    }

    #[test]
    fn gemma4_mmproj_mapping_and_layout_match_unified_checkpoint() {
        let metadata = gemma4_mmproj_metadata();
        let raw = HashMap::from([
            (
                "v.patch_embd.weight".to_string(),
                MxArray::from_float32(&(0..12).map(|v| v as f32).collect::<Vec<_>>(), &[1, 12])
                    .unwrap(),
            ),
            (
                "v.patch_norm.1.weight".to_string(),
                MxArray::from_float32(&(0..12).map(|v| v as f32).collect::<Vec<_>>(), &[12])
                    .unwrap(),
            ),
            (
                "v.position_embd.weight".to_string(),
                MxArray::from_float32(&[0.0, 1.0, 2.0, 3.0], &[2, 2, 1]).unwrap(),
            ),
            (
                "mm.input_projection.weight".to_string(),
                MxArray::from_float32(&[5.0], &[1, 1]).unwrap(),
            ),
            (
                "mm.a.input_projection.weight".to_string(),
                MxArray::from_float32(&[6.0], &[1, 1]).unwrap(),
            ),
        ]);

        let mut weights = remap_keys(raw, &metadata).unwrap();
        fixup_gemma4_mmproj_layout(&mut weights, &metadata).unwrap();

        let patch = weights
            .get("model.vision_embedder.patch_dense.weight")
            .unwrap();
        assert_eq!(patch.shape().unwrap().as_ref(), &[1, 12]);
        assert_eq!(
            patch
                .to_float32()
                .unwrap()
                .iter()
                .copied()
                .collect::<Vec<_>>(),
            vec![0.0, 4.0, 8.0, 1.0, 5.0, 9.0, 2.0, 6.0, 10.0, 3.0, 7.0, 11.0]
        );

        assert_eq!(
            weights
                .get("model.vision_embedder.patch_ln1.weight")
                .unwrap()
                .to_float32()
                .unwrap()
                .iter()
                .copied()
                .collect::<Vec<_>>(),
            vec![0.0, 4.0, 8.0, 1.0, 5.0, 9.0, 2.0, 6.0, 10.0, 3.0, 7.0, 11.0]
        );

        let position = weights.get("model.vision_embedder.pos_embedding").unwrap();
        assert_eq!(position.shape().unwrap().as_ref(), &[2, 2, 1]);
        assert_eq!(
            position
                .to_float32()
                .unwrap()
                .iter()
                .copied()
                .collect::<Vec<_>>(),
            vec![0.0, 2.0, 1.0, 3.0]
        );
        assert!(weights.contains_key("model.embed_vision.embedding_projection.weight"));
        assert!(weights.contains_key("model.embed_audio.embedding_projection.weight"));
    }

    #[test]
    fn gemma4v_mmproj_mapping_covers_the_tower_and_drops_unknown_tensors() {
        let metadata = gemma4v_mmproj_metadata();
        for (suffix, mapped) in [
            ("attn_q.weight", "self_attn.q_proj.weight"),
            ("attn_k.weight", "self_attn.k_proj.weight"),
            ("attn_v.weight", "self_attn.v_proj.weight"),
            ("attn_out.weight", "self_attn.o_proj.weight"),
            ("attn_q_norm.weight", "self_attn.q_norm.weight"),
            ("attn_k_norm.weight", "self_attn.k_norm.weight"),
            ("ln1.weight", "input_layernorm.weight"),
            ("attn_post_norm.weight", "post_attention_layernorm.weight"),
            ("ln2.weight", "pre_feedforward_layernorm.weight"),
            ("ffn_post_norm.weight", "post_feedforward_layernorm.weight"),
            ("ffn_gate.weight", "mlp.gate_proj.weight"),
            ("ffn_up.weight", "mlp.up_proj.weight"),
            ("ffn_down.weight", "mlp.down_proj.weight"),
        ] {
            let source = format!("v.blk.26.{suffix}");
            assert_eq!(
                gguf_name_to_hf_for_metadata(&source, &metadata),
                Some(format!("model.vision_tower.encoder.layers.26.{mapped}")),
                "mapping mismatch for {source}"
            );
        }
        let cases = [
            (
                "v.patch_embd.weight",
                Some("model.vision_tower.patch_embedder.input_proj.weight"),
            ),
            (
                "v.position_embd.weight",
                Some("model.vision_tower.patch_embedder.position_embedding_table"),
            ),
            ("v.std_bias", Some("model.vision_tower.std_bias")),
            ("v.std_scale", Some("model.vision_tower.std_scale")),
            (
                "mm.input_projection.weight",
                Some("model.embed_vision.embedding_projection.weight"),
            ),
            (
                "mm.input_projection.scales",
                Some("model.embed_vision.embedding_projection.scales"),
            ),
            (
                "mm.input_projection.biases",
                Some("model.embed_vision.embedding_projection.biases"),
            ),
            // Outside the tower's fixed inventory: dropped, not mislabeled
            // into the Qwen-VL merger names the generic fallback would emit.
            ("v.blk.0.attn_q.scales", None),
            ("v.blk.0.attn_qkv.weight", None),
            ("v.blk.0", None),
            ("v.pre_ln.weight", None),
            ("v.post_ln.weight", None),
            ("v.patch_embd.bias", None),
            ("mm.0.weight", None),
            ("mm.a.input_projection.weight", None),
            ("token_embd.weight", None),
            ("blk.0.attn_q.weight", None),
        ];
        for (source, expected) in cases {
            assert_eq!(
                gguf_name_to_hf_for_metadata(source, &metadata).as_deref(),
                expected,
                "mapping mismatch for {source}"
            );
        }
    }

    #[test]
    fn gemma4v_mmproj_layout_flattens_the_conv_kernel_and_keeps_positions() {
        let metadata = gemma4v_mmproj_metadata();
        // `parse_gguf` reverses ggml dims (`mlx_shape`), so the file's
        // [2, 2, 3, 1] conv kernel arrives as row-major [1, 3, 2, 2] =
        // [hidden, channels, patch_h, patch_w].
        let mut weights = HashMap::from([
            (
                "model.vision_tower.patch_embedder.input_proj.weight".to_string(),
                MxArray::from_float32(
                    &(0..12).map(|v| v as f32).collect::<Vec<_>>(),
                    &[1, 3, 2, 2],
                )
                .unwrap(),
            ),
            (
                "model.vision_tower.patch_embedder.position_embedding_table".to_string(),
                MxArray::from_float32(&[0.0, 1.0, 2.0, 3.0], &[2, 2, 1]).unwrap(),
            ),
        ]);
        fixup_gemma4v_mmproj_layout(&mut weights, &metadata).unwrap();

        let patch = weights
            .get("model.vision_tower.patch_embedder.input_proj.weight")
            .unwrap();
        // [out, C, H, W] → [out, H, W, C] → flatten to the HWC-ordered
        // [hidden, patch*patch*channels] Linear contract.
        assert_eq!(patch.shape().unwrap().as_ref(), &[1, 12]);
        assert_eq!(
            patch
                .to_float32()
                .unwrap()
                .iter()
                .copied()
                .collect::<Vec<_>>(),
            vec![0.0, 4.0, 8.0, 1.0, 5.0, 9.0, 2.0, 6.0, 10.0, 3.0, 7.0, 11.0]
        );

        // ggml [hidden, positions, 2] already reverses to the checkpoint's
        // [2, positions, hidden] — value order is a strict passthrough.
        let position = weights
            .get("model.vision_tower.patch_embedder.position_embedding_table")
            .unwrap();
        assert_eq!(position.shape().unwrap().as_ref(), &[2, 2, 1]);
        assert_eq!(
            position
                .to_float32()
                .unwrap()
                .iter()
                .copied()
                .collect::<Vec<_>>(),
            vec![0.0, 1.0, 2.0, 3.0]
        );
    }

    #[test]
    fn q4_source_metadata_is_affine_four_bit_group_32_without_requantizing() {
        let gguf = GgufFile {
            version: GGUF_VERSION_3,
            tensor_count: 2,
            metadata: gemma4_metadata(),
            tensors: vec![
                GgufTensorInfo {
                    name: "blk.0.attn_q.weight".to_string(),
                    n_dims: 2,
                    dims: vec![32, 1],
                    tensor_type: GgufTensorType::Q4_0,
                    offset: 0,
                },
                GgufTensorInfo {
                    name: "output_norm.weight".to_string(),
                    n_dims: 1,
                    dims: vec![1],
                    tensor_type: GgufTensorType::F32,
                    offset: 32,
                },
            ],
            alignment: GGUF_DEFAULT_ALIGNMENT,
            data_offset: 0,
        };
        let quant = preserved_source_quantization(&gguf, false, &std::collections::BTreeSet::new())
            .unwrap()
            .unwrap();
        assert_eq!(quant["bits"], 4);
        assert_eq!(quant["group_size"], 32);
        assert_eq!(quant["mode"], "affine");
        // Q4_0 blocks are `d * (q - 8)`, so the config carries the zero point
        // the loader needs to rebuild the omitted `.biases`.
        assert_eq!(quant[SYMMETRIC_ZERO_POINT_KEY], 8);
        // A file of one profile still needs no per-tensor entries.
        assert_eq!(quant.as_object().unwrap().len(), 4);
    }

    /// Tensor descriptors only — `preserved_source_quantization` reads names
    /// and types, never payload bytes.
    fn source_quant_fixture(tensors: &[(&str, GgufTensorType)]) -> GgufFile {
        GgufFile {
            version: GGUF_VERSION_3,
            tensor_count: tensors.len() as u64,
            metadata: HashMap::new(),
            tensors: tensors
                .iter()
                .enumerate()
                .map(|(i, (name, tensor_type))| GgufTensorInfo {
                    name: (*name).to_string(),
                    n_dims: 2,
                    dims: vec![256, 1],
                    tensor_type: *tensor_type,
                    offset: i as u64 * 256,
                })
                .collect(),
            alignment: GGUF_DEFAULT_ALIGNMENT,
            data_offset: 0,
        }
    }

    /// The layers a healthy Gemma4 checkpoint of `n` blocks runs as global: KV
    /// heads drop to 1 on every sixth layer, matching
    /// `gemma-4-12b-it-qat-q4_0.gguf`, whose `head_count_kv` is
    /// `[8,8,8,8,8,1, 8,8,8,8,8,1, …]`.
    fn healthy_global_layers(n: u32) -> Vec<u32> {
        (0..n).filter(|layer| (layer + 1) % 6 == 0).collect()
    }

    /// Layer names for `n` decoder layers, where every layer listed in
    /// `global` is written without an `attn_v` tensor, paired with the header a
    /// healthy `n`-block Gemma4 checkpoint carries.
    ///
    /// The tensor list and the header are supplied independently on purpose:
    /// truncation and corruption remove tensors, they do not rewrite the
    /// header, so a damaged checkpoint is exactly a `global` that disagrees
    /// with `gemma4.attention.head_count_kv`. Tests that need a damaged header
    /// instead mutate `metadata` on the returned file.
    fn kv_layout_fixture(n: u32, global: &[u32]) -> GgufFile {
        let mut names = Vec::new();
        for layer in 0..n {
            names.push(format!("blk.{layer}.attn_q.weight"));
            names.push(format!("blk.{layer}.attn_k.weight"));
            if !global.contains(&layer) {
                names.push(format!("blk.{layer}.attn_v.weight"));
            }
            names.push(format!("blk.{layer}.attn_output.weight"));
        }
        let refs: Vec<(&str, GgufTensorType)> = names
            .iter()
            .map(|n| (n.as_str(), GgufTensorType::Q4_0))
            .collect();
        let mut gguf = source_quant_fixture(&refs);
        let healthy = healthy_global_layers(n);
        let head_count_kv: Vec<i32> = (0..n)
            .map(|layer| if healthy.contains(&layer) { 1 } else { 8 })
            .collect();
        gguf.metadata = HashMap::from([
            (
                "general.architecture".to_string(),
                GgufMetaValue::String("gemma4".to_string()),
            ),
            ("gemma4.block_count".to_string(), GgufMetaValue::Uint32(n)),
            (
                "gemma4.attention.head_count_kv".to_string(),
                GgufMetaValue::ArrayI32(head_count_kv),
            ),
        ]);
        gguf
    }

    /// The shape of Google's `gemma-4-12b-it-qat-q4_0-gguf`: 48 layers, every
    /// sixth one written without `attn_v` because it takes V from the key
    /// projection.
    ///
    /// The positions are the point, not just the count. `attention_k_eq_v` only
    /// applies to layers the config calls `full_attention`, and the loader's
    /// fallback period of 5 puts those at 4, 9, 14 … — so with the flag set but
    /// the array missing, layer 5 reads as sliding, V is demanded anyway, and
    /// the load dies on `layers.5.self_attn.v_proj`. That is the exact failure
    /// this fixture reproduces.
    #[test]
    fn gemma4_missing_attn_v_yields_layer_types_at_the_real_period() {
        let global = healthy_global_layers(48);
        assert_eq!(global.len(), 8, "gemma4 publishes 8 global layers of 48");

        let types = gemma4_layer_types_from_missing_v(&kv_layout_fixture(48, &global))
            .expect("a corroborated checkpoint is not an error")
            .expect("a mixed checkpoint yields layer_types");
        assert_eq!(types.len(), 48);

        let full: Vec<usize> = types
            .iter()
            .enumerate()
            .filter(|(_, t)| *t == "full_attention")
            .map(|(i, _)| i)
            .collect();
        assert_eq!(
            full,
            vec![5, 11, 17, 23, 29, 35, 41, 47],
            "period 6, not the loader's default of 5"
        );
    }

    /// The mutation that matters in the other direction: a detector that always
    /// fires would drop `v_proj` on an ordinary checkpoint and feed attention
    /// the keys as values — silent corruption rather than a load failure. A
    /// checkpoint whose layers all carry `attn_v` must yield nothing, and so
    /// must the degenerate all-missing case, which is not the interleave this
    /// describes. Neither is an error: they are simply not this layout.
    #[test]
    fn gemma4_kv_detection_needs_a_genuine_mix() {
        assert!(
            gemma4_layer_types_from_missing_v(&kv_layout_fixture(48, &[]))
                .unwrap()
                .is_none(),
            "every layer has attn_v: this is an ordinary checkpoint"
        );
        let all: Vec<u32> = (0..48).collect();
        assert!(
            gemma4_layer_types_from_missing_v(&kv_layout_fixture(48, &all))
                .unwrap()
                .is_none(),
            "no layer has attn_v: not the sliding/global interleave"
        );
    }

    /// A partial-V tensor list the header does not corroborate is rejected by
    /// name instead of being read as the key-equals-value layout.
    ///
    /// Both cases are damage, not a layout: one `attn_v` lost to a truncated
    /// download, and a contiguous run lost to a corrupt one. The old acceptance
    /// test was `with_v && without_v`, which is true for every mixture, so both
    /// were reclassified as K=V — and that flag suppresses the loader's
    /// `Missing required weight: layers.N.self_attn.v_proj` check on exactly the
    /// layers whose weights went missing.
    ///
    /// Mutation this catches: drop the `head_count_kv` cross-check (or weaken it
    /// to a count/cadence comparison) and both calls return `Ok(Some(..))` at
    /// the damaged period, failing the `unwrap_err`.
    #[test]
    fn gemma4_kv_detection_rejects_a_tensor_list_the_header_contradicts() {
        let stray = gemma4_layer_types_from_missing_v(&kv_layout_fixture(48, &[37]))
            .expect_err("a single stray missing attn_v is damage, not a layout");
        let stray = format!("{stray}");
        assert!(stray.contains("37"), "{stray}");
        assert!(stray.contains("head_count_kv"), "{stray}");

        let block: Vec<u32> = (15..35).collect();
        let contiguous = gemma4_layer_types_from_missing_v(&kv_layout_fixture(48, &block))
            .expect_err("a contiguous V-less run is not the sliding/global cadence");
        let contiguous = format!("{contiguous}");
        assert!(contiguous.contains("head_count_kv"), "{contiguous}");
    }

    /// The two structural preconditions the set comparison rests on. Without
    /// them the comparison is between a set of layer indices and a set of
    /// positions in an array that need not describe the same layers.
    ///
    /// Mutation this catches: drop either length/range check and the calls
    /// return `Ok(..)` instead of erroring — a 47-entry header would silently
    /// corroborate a 48-block file, and a renumbered tensor list would index the
    /// array at the wrong layers.
    #[test]
    fn gemma4_kv_detection_requires_a_header_that_covers_every_block() {
        let global = healthy_global_layers(48);

        let mut short_header = kv_layout_fixture(48, &global);
        short_header.metadata.insert(
            "gemma4.attention.head_count_kv".to_string(),
            GgufMetaValue::ArrayI32(vec![8; 47]),
        );
        let err = format!(
            "{}",
            gemma4_layer_types_from_missing_v(&short_header)
                .expect_err("a header with fewer entries than layers corroborates nothing")
        );
        assert!(err.contains("47 entries"), "{err}");

        let mut wrong_block_count = kv_layout_fixture(48, &global);
        wrong_block_count
            .metadata
            .insert("gemma4.block_count".to_string(), GgufMetaValue::Uint32(47));
        let err = format!(
            "{}",
            gemma4_layer_types_from_missing_v(&wrong_block_count)
                .expect_err("a block count that disagrees with the tensor list is damage")
        );
        assert!(err.contains("block_count"), "{err}");
    }

    /// A header that says nothing is silence, not a contradiction: the measured
    /// layout stands.
    ///
    /// `head_count_kv` is optional and may be written as a scalar, and
    /// `block_count` may be missing outright. Erroring on any of those rejects a
    /// partial-V checkpoint whose own tensor list is self-consistent — and
    /// `apply_gemma4_attention_geometry`, which reads the very same array,
    /// degrades gracefully on exactly this input, so refusing here also made the
    /// two disagree about how much header they demand. The mistyping this used
    /// to guard against still fails loudly downstream, on the 256-vs-512
    /// `head_dim` split every published Gemma-4 carries.
    ///
    /// Mutation this catches: restore `kv_per_layer.len() != layers.len()` as an
    /// unconditional reject (or require `block_count` to be present) and each of
    /// these three calls returns `Err`, failing the `expect`.
    #[test]
    fn gemma4_kv_detection_accepts_a_header_that_corroborates_nothing() {
        let global = healthy_global_layers(48);
        let expected: Vec<usize> = global.iter().map(|&layer| layer as usize).collect();

        let full_attention = |file: &GgufFile, why: &str| -> Vec<usize> {
            let types = gemma4_layer_types_from_missing_v(file)
                .unwrap_or_else(|e| panic!("{why}: {e}"))
                .unwrap_or_else(|| panic!("{why}: a mixed checkpoint yields layer_types"));
            types
                .iter()
                .enumerate()
                .filter(|(_, t)| *t == "full_attention")
                .map(|(i, _)| i)
                .collect()
        };

        let mut absent = kv_layout_fixture(48, &global);
        absent.metadata.remove("gemma4.attention.head_count_kv");
        assert_eq!(
            full_attention(&absent, "an absent head_count_kv corroborates nothing"),
            expected
        );

        let mut scalar = kv_layout_fixture(48, &global);
        scalar.metadata.insert(
            "gemma4.attention.head_count_kv".to_string(),
            GgufMetaValue::Uint32(8),
        );
        assert_eq!(
            full_attention(&scalar, "a scalar head_count_kv says nothing per layer"),
            expected
        );

        let mut no_block_count = kv_layout_fixture(48, &global);
        no_block_count.metadata.remove("gemma4.block_count");
        assert_eq!(
            full_attention(
                &no_block_count,
                "an absent block_count corroborates nothing"
            ),
            expected
        );
    }

    /// The positional premise the whole comparison rests on: entry `i` of
    /// `head_count_kv` describes block `i`, and `layer_types[i]` is written for
    /// block `i`. A tensor list that does not run `0..N` breaks both, and
    /// tolerating an absent `block_count` must not tolerate that.
    ///
    /// Mutation this catches: replace the contiguity test with a bare
    /// `block_count.is_some_and(...)` check and the renumbered list is accepted,
    /// mislabelling every layer by the offset.
    #[test]
    fn gemma4_kv_detection_rejects_blocks_that_do_not_start_at_zero() {
        let global = healthy_global_layers(48);
        let mut renumbered = kv_layout_fixture(48, &global);
        for tensor in &mut renumbered.tensors {
            if let Some(rest) = tensor.name.strip_prefix("blk.")
                && let Some((idx, tail)) = rest.split_once('.')
                && let Ok(n) = idx.parse::<u32>()
            {
                tensor.name = format!("blk.{}.{tail}", n + 1);
            }
        }
        renumbered.metadata.remove("gemma4.attention.head_count_kv");
        renumbered.metadata.remove("gemma4.block_count");
        let err = format!(
            "{}",
            gemma4_layer_types_from_missing_v(&renumbered)
                .expect_err("blocks that do not start at 0 break the positional mapping")
        );
        assert!(err.contains("truncated or renumbered"), "{err}");
    }

    /// An authoritative config that already states the layout keeps it; one that
    /// says nothing still gets the measured answer.
    ///
    /// `text_config` is checked as well as the top level because that is where
    /// `parse_layer_types` looks first — a top-level write beside a
    /// `text_config.layer_types` is dead weight the loader never reads.
    ///
    /// Mutation this catches: reverting the call site to an unconditional write
    /// makes the first two assertions fail.
    #[test]
    fn an_authoritative_gemma4_config_keeps_the_layout_it_states() {
        let stated = serde_json::json!({
            "attention_k_eq_v": false,
            "text_config": { "layer_types": ["full_attention"] },
        });
        assert!(gemma4_config_states(&stated, "attention_k_eq_v"));
        assert!(gemma4_config_states(&stated, "layer_types"));

        let nested_flag = serde_json::json!({
            "text_config": { "attention_k_eq_v": true },
        });
        assert!(gemma4_config_states(&nested_flag, "attention_k_eq_v"));

        let silent = serde_json::json!({ "text_config": { "head_dim": 256 } });
        assert!(!gemma4_config_states(&silent, "attention_k_eq_v"));
        assert!(!gemma4_config_states(&silent, "layer_types"));
    }

    #[test]
    fn mixed_q4_0_and_q4_k_source_metadata_names_every_tensor() {
        // Q4_0 and Q4_K are both 4-bit and decode completely differently.
        // Comparing bit-widths alone reports this file as uniform, emits no
        // per-tensor entries, and leaves the Q4_K tensor labelled 4-bit affine
        // group 32 — wrong kernel, wrong group size, no error anywhere.
        let gguf = source_quant_fixture(&[
            ("blk.0.attn_q.weight", GgufTensorType::Q4_0),
            ("blk.0.attn_k.weight", GgufTensorType::Q4_0),
            ("blk.0.ffn_down.weight", GgufTensorType::Q4K),
        ]);
        let quant = preserved_source_quantization(&gguf, true, &std::collections::BTreeSet::new())
            .unwrap()
            .unwrap();

        // The modal profile stays the top-level fallback.
        assert_eq!(quant["bits"], 4);
        assert_eq!(quant["group_size"], 32);
        assert_eq!(quant["mode"], "affine");

        assert_eq!(
            quant["language_model.model.layers.0.mlp.down_proj"],
            serde_json::json!({ "bits": 4, "group_size": 32, "mode": "q4k" })
        );
        assert_eq!(
            quant["language_model.model.layers.0.self_attn.q_proj"],
            serde_json::json!({
                "bits": 4, "group_size": 32, "mode": "affine",
                SYMMETRIC_ZERO_POINT_KEY: 8,
            })
        );
        assert_eq!(
            quant["language_model.model.layers.0.self_attn.k_proj"],
            serde_json::json!({
                "bits": 4, "group_size": 32, "mode": "affine",
                SYMMETRIC_ZERO_POINT_KEY: 8,
            })
        );
    }

    #[test]
    fn merged_gdn_resolves_matching_split_q4k_overrides_not_file_default() {
        // Make Q6_K the modal file-wide profile while both halves of the
        // mergeable GDN projection use Q4_K. `preserved_source_quantization`
        // intentionally records the source names; the runtime's merged-prefix
        // resolver must consume those two split entries rather than Q6_K.
        let gguf = source_quant_fixture(&[
            ("blk.0.attn_q.weight", GgufTensorType::Q6K),
            ("blk.0.attn_k.weight", GgufTensorType::Q6K),
            ("blk.0.ffn_down.weight", GgufTensorType::Q6K),
            ("blk.0.attn_qkv.weight", GgufTensorType::Q4K),
            ("blk.0.attn_gate.weight", GgufTensorType::Q4K),
        ]);
        let quant = preserved_source_quantization(&gguf, true, &std::collections::BTreeSet::new())
            .unwrap()
            .unwrap();
        let (bits, group_size, top_level_mode, per_layer) =
            crate::models::quant_dispatch::parse_quant_settings(Some(&quant), 4, 64).unwrap();
        let default = crate::models::quant_dispatch::default_per_layer_quant(
            bits,
            group_size,
            crate::models::quant_dispatch::resolve_default_mode(top_level_mode, false),
        );
        let merged = crate::models::quant_dispatch::effective_plq_for(
            "layers.0.linear_attn.in_proj_qkvz",
            &per_layer,
            default,
            None,
        );

        assert_eq!(
            default.mode,
            crate::models::quant_dispatch::PerLayerMode::Q6K
        );
        assert_eq!(
            merged.mode,
            crate::models::quant_dispatch::PerLayerMode::Q4K
        );
        assert_eq!(merged.bits, 4);
        assert_eq!(merged.group_size, 32);
    }

    #[test]
    fn k_quant_source_metadata_is_named_even_in_a_uniform_file() {
        // Unsloth Dynamic GGUFs are mixed by construction, so a K-quant tensor
        // is named whether or not this particular file happens to look uniform.
        for (format, tensor_type) in k_quant_cases() {
            let gguf = source_quant_fixture(&[("blk.0.ffn_down.weight", tensor_type)]);
            let quant =
                preserved_source_quantization(&gguf, true, &std::collections::BTreeSet::new())
                    .unwrap()
                    .unwrap();
            let expected = serde_json::json!({
                "bits": format.bits(),
                "group_size": format.group_size(),
                "mode": format.mlx_mode(),
            });
            assert_eq!(quant["bits"], expected["bits"], "{}", tensor_type.name());
            assert_eq!(
                quant["group_size"],
                expected["group_size"],
                "{}",
                tensor_type.name()
            );
            assert_eq!(quant["mode"], expected["mode"], "{}", tensor_type.name());
            assert_eq!(
                quant["language_model.model.layers.0.mlp.down_proj"],
                expected,
                "{}",
                tensor_type.name()
            );
        }
    }

    #[test]
    fn tiled_prefixes_are_marked_per_tensor_and_never_promoted_to_the_default() {
        // Two tensors, same q4k profile: one tiled, one not. The tiled one
        // carries `layout: "t64"`, the other does not, and the block default
        // (which a reader that ignores the field falls back to) stays bare.
        let gguf = source_quant_fixture(&[
            ("blk.0.ffn_down.weight", GgufTensorType::Q4K),
            ("blk.0.ffn_up.weight", GgufTensorType::Q4K),
        ]);
        let tiled = std::collections::BTreeSet::from([
            "language_model.model.layers.0.mlp.down_proj".to_string(),
        ]);
        let quant = preserved_source_quantization(&gguf, true, &tiled)
            .unwrap()
            .unwrap();
        assert_eq!(
            quant["language_model.model.layers.0.mlp.down_proj"],
            serde_json::json!({ "bits": 4, "group_size": 32, "mode": "q4k", "layout": "t64" })
        );
        assert_eq!(
            quant["language_model.model.layers.0.mlp.up_proj"],
            serde_json::json!({ "bits": 4, "group_size": 32, "mode": "q4k" })
        );
        assert!(quant.get(KQUANT_LAYOUT_KEY).is_none(), "{quant}");
        assert_eq!(quant["mode"], "q4k");
        // The emitted block parses back with the layout on exactly that tensor.
        let (_, per_layer) =
            crate::models::quant_dispatch::parse_quant_block(Some(&quant), 32).unwrap();
        assert_eq!(
            per_layer["layers.0.mlp.down_proj"].layout,
            KQuantLayout::Tiled64
        );
        assert_eq!(
            per_layer["layers.0.mlp.up_proj"].layout,
            KQuantLayout::RowMajor
        );
    }

    #[test]
    fn tiled_disk_candidates_exclude_embeddings_gates_and_tied_heads() {
        for ok in [
            "model.layers.0.self_attn.q_proj",
            "model.layers.3.mlp.down_proj",
            "model.layers.1.linear_attn.in_proj_qkv",
            "model.layers.1.linear_attn.in_proj_z",
            "model.layers.1.linear_attn.out_proj",
            "model.language_model.layers.0.self_attn.gate_proj",
            "per_layer_model_projection",
            "mtp.fc",
        ] {
            assert!(kquant_tiled_disk_candidate(ok, true), "{ok}");
        }
        for excluded in [
            "model.embed_tokens",
            "token_embd",
            "embedding",
            "embed_tokens_per_layer",
            "model.layers.0.mlp.gate",
            "model.layers.0.mlp.shared_expert_gate",
            "model.layers.0.feed_forward.gate",
            "model.layers.1.linear_attn.in_proj_b",
            "model.layers.1.linear_attn.in_proj_a",
            "model.layers.0.mlp.switch_mlp.down_proj.x",
        ] {
            assert!(!kquant_tiled_disk_candidate(excluded, false), "{excluded}");
        }
        assert!(kquant_tiled_disk_candidate("lm_head", false));
        assert!(!kquant_tiled_disk_candidate("lm_head", true));
    }

    #[test]
    fn native_assets_format_is_v10_and_rejects_older_entries() {
        assert_eq!(NATIVE_GGUF_ASSETS_FORMAT, 10);
        let root = std::env::temp_dir().join(format!(
            "mlx-node-native-cache-format-{}",
            std::process::id()
        ));
        fs::create_dir_all(&root).unwrap();
        fs::write(root.join("config.json"), "{}").unwrap();
        for format in [5, 6, 7, 8, 9] {
            fs::write(
                root.join(".complete"),
                format!(
                    "format={format}\nsource=x\nsource_identity_sha256=abc\nsize=1\nmodified_ns=1\nassets_sha256=def\nlayout=tiled\ncompanion_sha256=none\ndtype=bf16\n"
                ),
            )
            .unwrap();
            assert!(
                !native_gguf_entry_is_current(
                    &root,
                    NATIVE_GGUF_ASSETS_FORMAT,
                    "abc",
                    "def",
                    "bf16",
                    &["config.json"],
                ),
                "v{format} entries must not satisfy the asset reader"
            );
        }
        fs::write(
            root.join(".complete"),
            "format=10\nsource=x\nsource_identity_sha256=abc\nsize=1\nmodified_ns=1\nassets_sha256=def\nlayout=tiled\ncompanion_sha256=none\ndtype=bf16\n",
        )
        .unwrap();
        assert!(native_gguf_entry_is_current(
            &root,
            NATIVE_GGUF_ASSETS_FORMAT,
            "abc",
            "def",
            "bf16",
            &["config.json"],
        ));
        fs::remove_dir_all(&root).ok();
    }

    /// Convert a Q4_K GGUF with one tileable linear (128 x 512) and one that
    /// is not (8 x 256), then prove the on-disk tiled artifact is the same
    /// model as the legacy row-major import: config marks exactly the tiled
    /// tensor, the stored bytes are `kquant_tile_rows` of the row-major
    /// repack, the loader builds the `t64` tensor without permuting, and the
    /// forward of (a) the on-disk tiled projection is bit-identical to (b) a
    /// row-major import tiled at load, for M in {1, 8, 64}.
    #[tokio::test]
    async fn k_quant_convert_stores_tileable_linears_tiled_and_loads_them_bit_identically() {
        if !crate::test_support::in_own_process(
            "utils::gguf::tests::k_quant_convert_stores_tileable_linears_tiled_and_loads_them_bit_identically",
        ) {
            return;
        }
        use crate::models::quant_dispatch::{
            KQuantLayout, PerLayerMode, kquant_tile_rows, parse_quant_block,
        };
        use crate::models::quantized_linear::{
            try_build_kquant_quantized_linear, try_build_kquant_quantized_linear_tiled,
        };

        let (down_rows, down_k) = (128usize, 512usize);
        let (q_rows, q_k) = (8usize, 256usize);
        // Finite, well-conditioned blocks: random bytes would put NaN/inf in
        // the f16 `d`/`dmin`, and NaN never compares bit-equal.
        let block_for = |seed: u64| -> [u8; 144] {
            let bytes = lcg_bytes(seed, 256 + 16);
            let mut codes = [0u8; 256];
            for (c, b) in codes.iter_mut().zip(&bytes[..256]) {
                *c = b & 0x0f;
            }
            let mut sc = [0u8; 8];
            let mut m = [0u8; 8];
            for i in 0..8 {
                sc[i] = 1 + (bytes[256 + i] % 60);
                m[i] = bytes[264 + i] % 60;
            }
            pack_q4k_block(&codes, &sc, &m, 0.01 + (seed % 7) as f32 * 0.001, 0.002)
        };
        let payload = |rows: usize, k: usize, seed: u64| -> Vec<u8> {
            let mut out = Vec::with_capacity(rows * k / 256 * 144);
            for i in 0..rows * k / 256 {
                out.extend_from_slice(&block_for(seed.wrapping_add(i as u64 * 7919)));
            }
            out
        };
        let down_payload = payload(down_rows, down_k, 11);
        let q_payload = payload(q_rows, q_k, 23);
        let norm = 1.0f32.to_le_bytes();
        let data = build_minimal_gguf(
            &[(
                "general.architecture",
                GgufMetaValue::String("llama".to_string()),
            )],
            &[
                (
                    "blk.0.ffn_down.weight",
                    &[down_k as u64, down_rows as u64],
                    GgufTensorType::Q4K,
                    &down_payload,
                ),
                (
                    "blk.0.attn_q.weight",
                    &[q_k as u64, q_rows as u64],
                    GgufTensorType::Q4K,
                    &q_payload,
                ),
                ("output_norm.weight", &[1], GgufTensorType::F32, &norm),
            ],
        );
        let root = std::env::temp_dir().join(format!(
            "mlx-node-kquant-tiled-disk-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir_all(&root).unwrap();
        let input = root.join("model.gguf");
        fs::write(&input, data).unwrap();
        let output = root.join("output");

        convert_gguf_to_safetensors(GgufConversionOptions {
            input_path: input.to_string_lossy().into_owned(),
            output_dir: output.to_string_lossy().into_owned(),
            config_source_dir: None,
            dtype: Some("bfloat16".to_string()),
            verbose: Some(false),
            quantize: Some(false),
            quant_bits: None,
            quant_group_size: None,
            quant_mode: None,
            quant_recipe: None,
            imatrix_path: None,
            output_filename: None,
            vlm_key_prefix: Some(false),
            quant_mxfp: Some(false),
            import_k_quants: Some(true),
            native_qwen35_layout: None,
        })
        .await
        .unwrap();

        // Config: exactly the tileable tensor is marked.
        let config: serde_json::Value =
            serde_json::from_slice(&fs::read(output.join("config.json")).unwrap()).unwrap();
        assert_eq!(
            config["quantization"]["language_model.model.layers.0.mlp.down_proj"],
            serde_json::json!({ "bits": 4, "group_size": 32, "mode": "q4k", "layout": "t64" })
        );
        assert_eq!(
            config["quantization"]["language_model.model.layers.0.self_attn.q_proj"],
            serde_json::json!({ "bits": 4, "group_size": 32, "mode": "q4k" })
        );
        assert_eq!(config["quantization"]["mode"], "q4k");
        assert_eq!(config["quantization"], config["quantization_config"]);
        let (_, per_layer) = parse_quant_block(config.get("quantization"), 32).unwrap();
        assert_eq!(
            per_layer["layers.0.mlp.down_proj"].layout,
            KQuantLayout::Tiled64
        );
        assert_eq!(
            per_layer["layers.0.self_attn.q_proj"].layout,
            KQuantLayout::RowMajor
        );

        // Bytes: the stored arrays are the row-major repack, tile-permuted.
        let gguf = parse_gguf(&input).unwrap();
        let row_major = load_gguf_tensors(
            &input,
            &gguf,
            GgufLoadOptions {
                verbose: false,
                import_k_quants: true,
            },
        )
        .unwrap();
        let on_disk =
            crate::utils::safetensors::load_safetensors_lazy(output.join("model.safetensors"))
                .unwrap();
        let read_u32 = |a: &MxArray| -> Vec<u32> {
            let view = a.astype(DType::Uint32).unwrap();
            view.eval();
            let n = view.size().unwrap();
            (0..n as usize)
                .map(|i| view.item_at_uint32(i).unwrap())
                .collect()
        };
        let read_bits = |a: &MxArray| -> Vec<u32> {
            // Compare companions by their float32 widening (exact for int8 /
            // uint8 / f16 bit patterns that are finite).
            let f = a.to_float32().unwrap();
            f.iter().map(|v| v.to_bits()).collect()
        };
        let disk =
            |suffix: &str| on_disk[&format!("model.layers.0.mlp.down_proj.{suffix}")].clone();
        let rm = |suffix: &str| row_major[&format!("blk.0.ffn_down.{suffix}")].clone();
        assert_eq!(
            read_u32(&disk("weight")),
            read_u32(&kquant_tile_rows(&rm("weight"), 4).unwrap())
        );
        assert_eq!(
            read_bits(&disk("scales")),
            read_bits(&kquant_tile_rows(&rm("scales"), 8 * 2).unwrap())
        );
        assert_eq!(
            read_bits(&disk("biases")),
            read_bits(&kquant_tile_rows(&rm("biases"), 2).unwrap())
        );
        assert_ne!(
            read_u32(&disk("weight")),
            read_u32(&rm("weight")),
            "the tiled bytes must actually differ from row-major"
        );
        // The non-tileable tensor is stored row-major, untouched.
        assert_eq!(
            read_u32(&on_disk["model.layers.0.self_attn.q_proj.weight"]),
            read_u32(&row_major["blk.0.attn_q.weight"])
        );

        // Loader: (a) on-disk tiled, built under the marker — no permute, but
        // recorded for the map release like (b), the legacy row-major import
        // tiled at load.
        let mut tiled_a = Vec::new();
        let a = try_build_kquant_quantized_linear_tiled(
            &on_disk,
            "model.layers.0.mlp.down_proj",
            PerLayerMode::Q4K,
            KQuantLayout::Tiled64,
            "test",
            &mut tiled_a,
        )
        .unwrap()
        .unwrap();
        assert_eq!(tiled_a, vec!["model.layers.0.mlp.down_proj".to_string()]);
        assert!(a.is_kquant_tiled());
        assert_eq!(a.mode(), "q4k@t64");
        let mut tiled_b = Vec::new();
        let b = try_build_kquant_quantized_linear_tiled(
            &row_major,
            "blk.0.ffn_down",
            PerLayerMode::Q4K,
            KQuantLayout::RowMajor,
            "test",
            &mut tiled_b,
        )
        .unwrap()
        .unwrap();
        // Plain row-major (no tiling at all) as the numeric cross-check.
        let c = try_build_kquant_quantized_linear(
            &row_major,
            "blk.0.ffn_down",
            PerLayerMode::Q4K,
            KQuantLayout::RowMajor,
            "test",
        )
        .unwrap()
        .unwrap();
        assert!(!c.is_kquant_tiled());
        // Misdeclaring the tiled artifact as row-major, or the row-major one
        // as tiled with a non-tileable shape, must fail loud, not decode.
        let Err(misdeclared) = try_build_kquant_quantized_linear(
            &on_disk,
            "model.layers.0.self_attn.q_proj",
            PerLayerMode::Q4K,
            KQuantLayout::Tiled64,
            "test",
        ) else {
            panic!("a non-tileable shape under the marker must be refused");
        };
        assert!(
            misdeclared.reason.contains("layout=t64"),
            "{}",
            misdeclared.reason
        );

        for m in [1i64, 8, 64] {
            let x: Vec<f32> = (0..(m as usize) * down_k)
                .map(|i| ((i * 2654435761usize) % 1000) as f32 / 500.0 - 1.0)
                .collect();
            let x = MxArray::from_float32(&x, &[m, down_k as i64])
                .unwrap()
                .astype(DType::BFloat16)
                .unwrap();
            let ya = a.forward(&x).unwrap();
            let yb = b.forward(&x).unwrap();
            let yc = c.forward(&x).unwrap();
            MxArray::eval_arrays(&[&ya, &yb, &yc]).unwrap();
            assert_eq!(ya.shape().unwrap().as_ref(), &[m, down_rows as i64]);
            let (va, vb, vc) = (
                ya.to_float32().unwrap(),
                yb.to_float32().unwrap(),
                yc.to_float32().unwrap(),
            );
            assert!(
                va.iter().all(|v| v.is_finite()),
                "M={m}: tiled forward produced non-finite output"
            );
            assert_eq!(
                va.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                vb.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "M={m}: on-disk tiled vs load-time tiled must be bit-identical"
            );
            // Different kernels (and accumulation order) on each side; the
            // bf16 outputs agree to about an ulp. Absolute + relative budget.
            let worst = va
                .iter()
                .zip(vc.iter())
                .map(|(p, q)| (p - q).abs() / (0.05 + 0.02 * q.abs()))
                .fold(0f32, f32::max);
            assert!(
                worst <= 1.0,
                "M={m}: tiled vs plain row-major diverge (worst budget ratio {worst})"
            );
        }

        fs::remove_dir_all(&root).ok();
    }

    #[test]
    fn k_quant_source_metadata_is_absent_without_the_import() {
        // With the import off the loader rejected Q4_K / Q5_K and dequantized
        // the Gemma4 Q6_K embedding to BF16, so no K-quant tensor survives to
        // be described.
        for (_, tensor_type) in k_quant_cases() {
            let gguf = source_quant_fixture(&[("blk.0.ffn_down.weight", tensor_type)]);
            assert!(
                preserved_source_quantization(&gguf, false, &std::collections::BTreeSet::new())
                    .unwrap()
                    .is_none(),
                "{}",
                tensor_type.name()
            );
        }
    }

    #[test]
    fn source_quantization_collision_names_the_full_triple() {
        let gguf = source_quant_fixture(&[
            ("blk.0.ffn_down.weight", GgufTensorType::Q4_0),
            ("blk.0.ffn_down.weight", GgufTensorType::Q4K),
        ]);
        let message =
            preserved_source_quantization(&gguf, true, &std::collections::BTreeSet::new())
                .unwrap_err()
                .reason
                .clone();
        assert!(
            message.contains("4-bit affine (group_size 32, symmetric zero point 8)"),
            "{message}"
        );
        assert!(message.contains("4-bit q4k (group_size 32)"), "{message}");
    }

    #[tokio::test]
    async fn conversion_uses_authoritative_config_assets_and_preserves_source_dtypes() {
        if !crate::test_support::in_own_process(
            "utils::gguf::tests::conversion_uses_authoritative_config_assets_and_preserves_source_dtypes",
        ) {
            return;
        }
        let unique = format!(
            "mlx-node-gguf-config-test-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        );
        let root = std::env::temp_dir().join(unique);
        let source = root.join("source");
        let output = root.join("output");
        fs::create_dir_all(&source).unwrap();

        let mut q4 = [0u8; 18];
        q4[..2].copy_from_slice(&half::f16::from_f32(0.5).to_bits().to_le_bytes());
        q4[2..].fill(0x87);
        let norm = 3.25f32.to_le_bytes();
        let gguf_data = build_minimal_gguf(
            &[(
                "general.architecture",
                GgufMetaValue::String("gemma4".to_string()),
            )],
            &[
                ("blk.0.attn_q.weight", &[32, 1], GgufTensorType::Q4_0, &q4),
                ("output_norm.weight", &[1], GgufTensorType::F32, &norm),
            ],
        );
        let input = root.join("model.gguf");
        fs::write(&input, gguf_data).unwrap();

        let source_config = serde_json::json!({
            "model_type": "gemma4_unified",
            "architectures": ["Gemma4ForConditionalGeneration"],
            "text_config": {
                "head_dim": 256,
                "layer_types": ["full_attention", "sliding_attention"]
            },
            "conversion_test_sentinel": "preserve-me"
        });
        fs::write(
            source.join("config.json"),
            serde_json::to_vec_pretty(&source_config).unwrap(),
        )
        .unwrap();
        let assets = [
            ("tokenizer.json", "tokenizer-exact"),
            ("tokenizer_config.json", "tokenizer-config-exact"),
            ("chat_template.jinja", "chat-template-exact"),
            ("processor_config.json", "processor-config-exact"),
        ];
        for (name, contents) in assets {
            fs::write(source.join(name), contents).unwrap();
        }

        convert_gguf_to_safetensors(GgufConversionOptions {
            input_path: input.to_string_lossy().into_owned(),
            output_dir: output.to_string_lossy().into_owned(),
            config_source_dir: Some(source.to_string_lossy().into_owned()),
            dtype: None,
            verbose: Some(false),
            quantize: Some(false),
            quant_bits: None,
            quant_group_size: None,
            quant_mode: None,
            quant_recipe: None,
            imatrix_path: None,
            output_filename: None,
            vlm_key_prefix: Some(false),
            quant_mxfp: Some(false),
            import_k_quants: Some(false),
            native_qwen35_layout: None,
        })
        .await
        .unwrap();

        let mut expected_config = source_config;
        // The source tensors are ggml Q4_0 (`d * (q - 8)`), so the block carries
        // the zero point that stands in for the `.biases` array the import no
        // longer writes.
        let expected_quant = serde_json::json!({
            "bits": 4,
            "group_size": 32,
            "mode": "affine",
            SYMMETRIC_ZERO_POINT_KEY: 8,
        });
        expected_config["quantization"] = expected_quant.clone();
        expected_config["quantization_config"] = expected_quant;
        let converted_config: serde_json::Value =
            serde_json::from_slice(&fs::read(output.join("config.json")).unwrap()).unwrap();
        assert_eq!(converted_config, expected_config);
        for (name, contents) in assets {
            assert_eq!(fs::read_to_string(output.join(name)).unwrap(), contents);
        }

        let safetensors =
            crate::utils::safetensors::SafeTensorsFile::load(output.join("model.safetensors"))
                .unwrap();
        assert!(matches!(
            safetensors.tensors["model.norm.weight"].dtype,
            crate::utils::safetensors::SafeTensorDType::F32
        ));
        assert!(matches!(
            safetensors.tensors["model.layers.0.self_attn.q_proj.weight"].dtype,
            crate::utils::safetensors::SafeTensorDType::U32
        ));

        fs::remove_dir_all(root).ok();
    }

    /// A miniature of Google's QAT layout on disk: `layers` decoder blocks in
    /// Q4_0, `global` written without `attn_v`, and the header that corroborates
    /// it — `block_count` plus a `head_count_kv` array whose minimum sits on
    /// exactly those layers.
    fn write_gemma4_kv_layout_gguf(root: &Path, layers: u32, global: &[u32]) -> PathBuf {
        write_gemma4_kv_layout_gguf_with_header(root, layers, global, global)
    }

    /// Writes a gemma4 GGUF whose tensor list and `head_count_kv` header can be
    /// made to disagree: `tensor_global` picks the layers that omit `attn_v`,
    /// `header_global` picks the layers the header marks as low-KV. Passing the
    /// same set for both produces a self-consistent file.
    fn write_gemma4_kv_layout_gguf_with_header(
        root: &Path,
        layers: u32,
        tensor_global: &[u32],
        header_global: &[u32],
    ) -> PathBuf {
        let head_count_kv: Vec<i32> = (0..layers)
            .map(|layer| if header_global.contains(&layer) { 1 } else { 8 })
            .collect();
        write_gemma4_kv_layout_gguf_with_kv_meta(
            root,
            layers,
            tensor_global,
            Some(GgufMetaValue::ArrayI32(head_count_kv)),
        )
    }

    /// The same file with `gemma4.attention.head_count_kv` spelled however the
    /// caller likes — `None` omits the key entirely, a scalar states one count
    /// for the whole model. Both are legal GGUF and neither says which layers
    /// are global.
    fn write_gemma4_kv_layout_gguf_with_kv_meta(
        root: &Path,
        layers: u32,
        tensor_global: &[u32],
        head_count_kv: Option<GgufMetaValue>,
    ) -> PathBuf {
        let global = tensor_global;
        let mut q4 = [0u8; 18];
        q4[..2].copy_from_slice(&half::f16::from_f32(0.5).to_bits().to_le_bytes());
        q4[2..].fill(0x87);

        let mut names = Vec::new();
        for layer in 0..layers {
            names.push(format!("blk.{layer}.attn_q.weight"));
            names.push(format!("blk.{layer}.attn_k.weight"));
            if !global.contains(&layer) {
                names.push(format!("blk.{layer}.attn_v.weight"));
            }
            names.push(format!("blk.{layer}.attn_output.weight"));
        }
        let tensors: Vec<(&str, &[u64], GgufTensorType, &[u8])> = names
            .iter()
            .map(|name| {
                (
                    name.as_str(),
                    &[32u64, 1][..],
                    GgufTensorType::Q4_0,
                    &q4[..],
                )
            })
            .collect();

        let mut metadata = vec![
            (
                "general.architecture",
                GgufMetaValue::String("gemma4".to_string()),
            ),
            ("gemma4.block_count", GgufMetaValue::Uint32(layers)),
        ];
        if let Some(value) = head_count_kv {
            metadata.push(("gemma4.attention.head_count_kv", value));
        }
        let data = build_minimal_gguf(&metadata, &tensors);
        let input = root.join("model.gguf");
        fs::write(&input, data).unwrap();
        input
    }

    /// End-to-end at the call site: an authoritative `--config-dir` config that
    /// already states the attention layout keeps its own answer, and one that
    /// says nothing gets the measured one.
    ///
    /// The helper-level test above cannot see this — the call site could go back
    /// to writing both keys unconditionally and `gemma4_config_states` would
    /// still behave. `layer_types` is stated under `text_config` because that is
    /// where `parse_layer_types` reads it first, so a top-level write beside it
    /// is not merely redundant: it is silently ignored while claiming to have
    /// corrected the config.
    ///
    /// `save_safetensors` opens the destination with `File::create`, which
    /// truncates it before the first byte is written, so a conversion that can
    /// still fail afterwards destroys a previously good output on its way to
    /// reporting the error. The gemma4 layout check reads nothing but tensor
    /// names and metadata, both of which `parse_gguf` has already produced, so
    /// it belongs with the other guards that run before any weight is loaded.
    ///
    /// Mutation this catches: move `gemma4_layer_types_from_missing_v` back
    /// below `save_safetensors` and the prior `model.safetensors` comes back
    /// truncated or replaced, so the byte comparison fails. The conversion
    /// still returns `Err` either way — the error is not what is being pinned,
    /// the survival of the destination is.
    #[tokio::test]
    async fn a_contradicted_gemma4_layout_is_rejected_before_the_output_is_touched() {
        if !crate::test_support::in_own_process(
            "utils::gguf::tests::a_contradicted_gemma4_layout_is_rejected_before_the_output_is_touched",
        ) {
            return;
        }
        let unique = format!(
            "mlx-node-gguf-preflight-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        );
        let root = std::env::temp_dir().join(unique);
        let output = root.join("out");
        fs::create_dir_all(&output).unwrap();

        // Tensors omit `attn_v` on layer 3; the header marks layer 5 as the
        // low-KV one. Exactly the disagreement the cross-check exists to catch.
        let input = write_gemma4_kv_layout_gguf_with_header(&root, 6, &[3], &[5]);

        let existing = output.join("model.safetensors");
        let sentinel = b"a previously converted model that must survive a failed re-convert";
        fs::write(&existing, sentinel).unwrap();

        let converted = convert_gguf_to_safetensors(GgufConversionOptions {
            input_path: input.to_string_lossy().into_owned(),
            output_dir: output.to_string_lossy().into_owned(),
            config_source_dir: None,
            dtype: None,
            verbose: Some(false),
            quantize: Some(false),
            quant_bits: None,
            quant_group_size: None,
            quant_mode: None,
            quant_recipe: None,
            imatrix_path: None,
            output_filename: None,
            vlm_key_prefix: Some(false),
            quant_mxfp: Some(false),
            import_k_quants: Some(false),
            native_qwen35_layout: None,
        })
        .await;
        let Err(err) = converted else {
            panic!("a header that contradicts the tensor list must be rejected");
        };
        assert!(
            err.reason.contains("head_count_kv"),
            "the error must name the header it disagreed with: {}",
            err.reason
        );

        assert_eq!(
            fs::read(&existing).unwrap(),
            sentinel,
            "the destination was written before the layout was validated"
        );

        fs::remove_dir_all(&root).ok();
    }

    /// Detecting the K=V layout proves the sliding and the global layers have
    /// DIFFERENT KV head counts. A synthesized config can only state the global
    /// one when `head_count_kv` is a per-layer array: a scalar leaves
    /// `num_global_key_value_heads` unwritten and the loader reuses the sliding
    /// count, an absent key leaves both unwritten and it falls back to 2. Either
    /// way the conversion and the load both SUCCEED — the quantized path
    /// discards `out_features`, so nothing checks the width — and the process
    /// aborts inside `mlx_array_reshape` at the first token, across an
    /// `extern "C-unwind"` boundary that turns the error into a crash. So the
    /// converter refuses, names the header, and points at `--config-dir`, which
    /// supplies the counts and converts.
    ///
    /// `apply_gemma4_attention_geometry` has no other test: the whole failure
    /// mode is that it degrades quietly.
    ///
    /// Mutations this catches: (1) drop the guard — both conversions return Ok
    /// and the sentinel is gone; (2) put the guard at the geometry call site
    /// instead, which runs after `save_safetensors` — the Err still comes back
    /// but the sentinel assertion fails, exactly the property the pre-write test
    /// above pins; (3) weaken it to `head_count_kv` merely being present — the
    /// scalar case stops failing.
    #[tokio::test]
    async fn a_synthesized_gemma4_config_needs_both_kv_head_counts() {
        if !crate::test_support::in_own_process(
            "utils::gguf::tests::a_synthesized_gemma4_config_needs_both_kv_head_counts",
        ) {
            return;
        }
        for (label, header) in [
            ("an absent", None),
            ("a scalar", Some(GgufMetaValue::Uint32(8))),
        ] {
            let unique = format!(
                "mlx-node-gguf-kv-counts-{}-{}",
                std::process::id(),
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .unwrap()
                    .as_nanos()
            );
            let root = std::env::temp_dir().join(unique);
            let output = root.join("out");
            fs::create_dir_all(&output).unwrap();

            // Layer 5 omits `attn_v` — the same partial-V tensor list the
            // helper writes for the self-consistent case, with only the header
            // changed.
            let input = write_gemma4_kv_layout_gguf_with_kv_meta(&root, 6, &[5], header);

            let existing = output.join("model.safetensors");
            let sentinel = b"a previously converted model that must survive a failed re-convert";
            fs::write(&existing, sentinel).unwrap();

            let options =
                |output_dir: &Path, config_source_dir: Option<String>| GgufConversionOptions {
                    input_path: input.to_string_lossy().into_owned(),
                    output_dir: output_dir.to_string_lossy().into_owned(),
                    config_source_dir,
                    dtype: None,
                    verbose: Some(false),
                    quantize: Some(false),
                    quant_bits: None,
                    quant_group_size: None,
                    quant_mode: None,
                    quant_recipe: None,
                    imatrix_path: None,
                    output_filename: None,
                    vlm_key_prefix: Some(false),
                    quant_mxfp: Some(false),
                    import_k_quants: Some(false),
                    native_qwen35_layout: None,
                };

            let Err(err) = convert_gguf_to_safetensors(options(&output, None)).await else {
                panic!("{label} head_count_kv cannot describe the global layers of a K=V GGUF");
            };
            assert!(
                err.reason.contains("gemma4.attention.head_count_kv"),
                "the error must name the header it needs: {}",
                err.reason
            );
            assert!(
                err.reason.contains("--config-dir"),
                "the error must name the escape hatch: {}",
                err.reason
            );
            assert_eq!(
                fs::read(&existing).unwrap(),
                sentinel,
                "the destination was written before the KV head counts were checked"
            );

            // The escape hatch: an authoritative config states the geometry
            // itself, so the header is never consulted and the same file
            // converts.
            let source = root.join("source");
            fs::create_dir_all(&source).unwrap();
            fs::write(
                source.join("config.json"),
                serde_json::to_vec_pretty(&serde_json::json!({
                    "model_type": "gemma4",
                    "num_key_value_heads": 8,
                    "num_global_key_value_heads": 1,
                }))
                .unwrap(),
            )
            .unwrap();
            let with_config = root.join("with-config");
            fs::create_dir_all(&with_config).unwrap();
            convert_gguf_to_safetensors(options(
                &with_config,
                Some(source.to_string_lossy().into_owned()),
            ))
            .await
            .unwrap_or_else(|e| panic!("--config-dir must still convert {label}: {}", e.reason));
            assert!(with_config.join("model.safetensors").is_file());

            fs::remove_dir_all(&root).ok();
        }
    }

    /// Mutation this catches: drop either `gemma4_config_states` check at the
    /// call site and the first block's assertions fail — `attention_k_eq_v`
    /// flips to `true` and a top-level `layer_types` appears.
    #[tokio::test]
    async fn an_authoritative_config_outranks_the_measured_gemma4_layout() {
        if !crate::test_support::in_own_process(
            "utils::gguf::tests::an_authoritative_config_outranks_the_measured_gemma4_layout",
        ) {
            return;
        }
        let unique = format!(
            "mlx-node-gguf-k-eq-v-scope-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        );
        let root = std::env::temp_dir().join(unique);
        let source = root.join("source");
        fs::create_dir_all(&source).unwrap();
        let input = write_gemma4_kv_layout_gguf(&root, 6, &[5]);

        let convert_with = |config: serde_json::Value, output: PathBuf| {
            fs::write(
                source.join("config.json"),
                serde_json::to_vec_pretty(&config).unwrap(),
            )
            .unwrap();
            let input = input.clone();
            let source = source.clone();
            async move {
                convert_gguf_to_safetensors(GgufConversionOptions {
                    input_path: input.to_string_lossy().into_owned(),
                    output_dir: output.to_string_lossy().into_owned(),
                    config_source_dir: Some(source.to_string_lossy().into_owned()),
                    dtype: None,
                    verbose: Some(false),
                    quantize: Some(false),
                    quant_bits: None,
                    quant_group_size: None,
                    quant_mode: None,
                    quant_recipe: None,
                    imatrix_path: None,
                    output_filename: None,
                    vlm_key_prefix: Some(false),
                    quant_mxfp: Some(false),
                    import_k_quants: Some(false),
                    native_qwen35_layout: None,
                })
                .await
                .unwrap();
                let written: serde_json::Value =
                    serde_json::from_slice(&fs::read(output.join("config.json")).unwrap()).unwrap();
                written
            }
        };

        let stated = convert_with(
            serde_json::json!({
                "model_type": "gemma4",
                "attention_k_eq_v": false,
                "text_config": {
                    "layer_types": vec!["sliding_attention"; 6],
                },
            }),
            root.join("stated"),
        )
        .await;
        assert_eq!(stated["attention_k_eq_v"], serde_json::json!(false));
        assert_eq!(
            stated["text_config"]["layer_types"],
            serde_json::json!(vec!["sliding_attention"; 6])
        );
        assert!(
            stated.get("layer_types").is_none(),
            "a top-level layer_types beside text_config.layer_types is never read: {stated}"
        );

        let silent = convert_with(
            serde_json::json!({ "model_type": "gemma4" }),
            root.join("silent"),
        )
        .await;
        assert_eq!(silent["attention_k_eq_v"], serde_json::json!(true));
        assert_eq!(
            silent["layer_types"],
            serde_json::json!([
                "sliding_attention",
                "sliding_attention",
                "sliding_attention",
                "sliding_attention",
                "sliding_attention",
                "full_attention",
            ])
        );

        fs::remove_dir_all(&root).ok();
    }

    /// `--quantize` on a GGUF that already carries symmetric ggml blocks is
    /// rejected at convert time, not at load time.
    ///
    /// Q4_0/Q8_0 groups arrive already packed, so `quantize_weights_inner` skips
    /// every one of them and records no per-layer override. The config write
    /// then takes the `do_quantize` branch, emits a fresh
    /// `build_quantization_object`, and never reaches the arm that would carry
    /// `preserved_source_quantization` forward — so the `symmetric_zero_point`
    /// that `expand_symmetric_affine_biases` needs to rebuild the omitted
    /// `.biases` is dropped. Before this guard both conversions succeeded and
    /// produced a checkpoint no loader can read.
    ///
    /// Both fixtures are genuine mixtures — a packed symmetric attention
    /// projection beside a float FFN tensor the quantizer really does quantize —
    /// which is why keeping the top-level marker is not an option: it would
    /// claim a derived bias for the freshly quantized tensor that stores a real
    /// one.
    ///
    /// Mutation this catches: delete the guard, or narrow it to K-quants only,
    /// and both conversions succeed again — the `expect_err` fails.
    #[tokio::test]
    async fn quantize_is_rejected_for_a_symmetric_gguf_source() {
        if !crate::test_support::in_own_process(
            "utils::gguf::tests::quantize_is_rejected_for_a_symmetric_gguf_source",
        ) {
            return;
        }
        let mut q4 = [0u8; 18];
        q4[..2].copy_from_slice(&half::f16::from_f32(0.5).to_bits().to_le_bytes());
        q4[2..].fill(0x87);
        let mut q8 = [0u8; 34];
        q8[..2].copy_from_slice(&half::f16::from_f32(0.5).to_bits().to_le_bytes());
        q8[2..].fill(0x11);

        let cases: [(GgufTensorType, &[u8], i32); 2] = [
            (GgufTensorType::Q4_0, &q4, 4),
            (GgufTensorType::Q8_0, &q8, 8),
        ];
        for (tensor_type, block, bits) in cases {
            // A float tensor the quantizer really does quantize, so the output
            // would be a mixture rather than an all-skipped body.
            let ffn = vec![0u8; 64 * 4];
            let norm = 3.25f32.to_le_bytes();
            let data = build_minimal_gguf(
                &[(
                    "general.architecture",
                    GgufMetaValue::String("llama".to_string()),
                )],
                &[
                    ("blk.0.attn_q.weight", &[32, 1], tensor_type, block),
                    ("blk.0.ffn_down.weight", &[64, 1], GgufTensorType::F32, &ffn),
                    ("output_norm.weight", &[1], GgufTensorType::F32, &norm),
                ],
            );
            let root = std::env::temp_dir().join(format!(
                "mlx-node-gguf-symmetric-requantize-{}-{}-{}",
                tensor_type.name(),
                std::process::id(),
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .unwrap()
                    .as_nanos()
            ));
            fs::create_dir_all(&root).unwrap();
            let input = root.join("model.gguf");
            fs::write(&input, data).unwrap();

            let outcome = convert_gguf_to_safetensors(GgufConversionOptions {
                input_path: input.to_string_lossy().into_owned(),
                output_dir: root.join("output").to_string_lossy().into_owned(),
                config_source_dir: None,
                dtype: None,
                verbose: Some(false),
                quantize: Some(true),
                quant_bits: Some(bits),
                quant_group_size: Some(32),
                quant_mode: None,
                quant_recipe: None,
                imatrix_path: None,
                output_filename: None,
                vlm_key_prefix: Some(false),
                quant_mxfp: Some(false),
                import_k_quants: Some(false),
                native_qwen35_layout: None,
            })
            .await;
            fs::remove_dir_all(&root).ok();

            let Err(err) = outcome else {
                panic!(
                    "--quantize on a {} GGUF must be rejected",
                    tensor_type.name()
                );
            };
            let message = format!("{err}");
            assert!(message.contains("blk.0.attn_q.weight"), "{message}");
            assert!(message.contains(tensor_type.name()), "{message}");
            assert!(message.contains("without --quantize"), "{message}");
            assert!(message.contains(SYMMETRIC_ZERO_POINT_KEY), "{message}");
        }
    }

    /// The guard is scoped to the formats whose `.biases` is derived. Q4_1
    /// stores a real per-block minimum no scale can reproduce, so it carries no
    /// `symmetric_zero_point` and is not what this rejects.
    ///
    /// Mutation this catches: widening the guard to
    /// `is_mlx_affine_quantized()` (or to any already-quantized tensor) starts
    /// rejecting Q4_1 too and this assertion fails.
    #[test]
    fn the_symmetric_requantize_guard_does_not_cover_q4_1() {
        assert!(symmetric_zero_point(GgufTensorType::Q4_0).is_some());
        assert!(symmetric_zero_point(GgufTensorType::Q8_0).is_some());
        assert!(symmetric_zero_point(GgufTensorType::Q4_1).is_none());
    }

    /// A float-only source cannot trip the secondary-output guard, because a
    /// float tensor has no quantization metadata to record in the first place.
    ///
    /// This is the blast radius of that guard on the only mmproj Google ships
    /// for the QAT checkpoint: `mmproj-gemma-4-12b-it-qat-q4_0.gguf` holds nine
    /// F32 tensors and two BF16 ones and nothing else, so neither predicate can
    /// fire on it.
    #[test]
    fn float_gguf_types_carry_no_source_quantization_profile() {
        for ty in [
            GgufTensorType::F32,
            GgufTensorType::F16,
            GgufTensorType::BF16,
        ] {
            assert!(
                SourceQuantProfile::for_gguf_type(ty).is_none(),
                "{}",
                ty.name()
            );
        }
    }

    /// A secondary output writes no config.json, so a source carrying tensors
    /// that can only be decoded with a config entry is rejected upfront.
    ///
    /// `--mmproj` runs a second conversion into `vision.safetensors`, and only
    /// the primary `model.safetensors` conversion writes config.json. A
    /// symmetric ggml block landing there loses the `symmetric_zero_point` its
    /// derived `.biases` is rebuilt from; an imported K-quant loses the
    /// mode/bits/group_size that spell out ggml's geometry. Either way the
    /// packed bytes are written correctly and then decoded as generic affine.
    ///
    /// Mutation this catches: drop the guard, or narrow it to one of the two
    /// predicates, and the corresponding `expect_err` fails. The last two cases
    /// are the scope controls — widening the guard to every output breaks the
    /// primary case, and dropping its `import_k_quants` exemption breaks the
    /// dequantized-Q6_K case.
    #[tokio::test]
    async fn a_secondary_output_rejects_tensors_that_need_a_config_entry() {
        if !crate::test_support::in_own_process(
            "utils::gguf::tests::a_secondary_output_rejects_tensors_that_need_a_config_entry",
        ) {
            return;
        }
        let mut q4 = [0u8; 18];
        q4[..2].copy_from_slice(&half::f16::from_f32(0.5).to_bits().to_le_bytes());
        q4[2..].fill(0x87);
        let q6k = pack_q6k_block(&[0; 256], &[1; 16], 1.0);

        fn run(
            name: &str,
            dims: &[u64],
            tensor_type: GgufTensorType,
            payload: &[u8],
            output_filename: Option<&str>,
            import_k_quants: bool,
        ) -> (std::path::PathBuf, GgufConversionOptions) {
            let norm = 3.25f32.to_le_bytes();
            let data = build_minimal_gguf(
                &[(
                    "general.architecture",
                    GgufMetaValue::String("gemma4".to_string()),
                )],
                &[
                    (name, dims, tensor_type, payload),
                    ("output_norm.weight", &[1], GgufTensorType::F32, &norm),
                ],
            );
            let root = std::env::temp_dir().join(format!(
                "mlx-node-gguf-secondary-{}-{}",
                std::process::id(),
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .unwrap()
                    .as_nanos()
            ));
            fs::create_dir_all(&root).unwrap();
            let input = root.join("model.gguf");
            fs::write(&input, data).unwrap();
            let options = GgufConversionOptions {
                input_path: input.to_string_lossy().into_owned(),
                output_dir: root.join("output").to_string_lossy().into_owned(),
                config_source_dir: None,
                dtype: None,
                verbose: Some(false),
                quantize: Some(false),
                quant_bits: None,
                quant_group_size: None,
                quant_mode: None,
                quant_recipe: None,
                imatrix_path: None,
                output_filename: output_filename.map(str::to_string),
                vlm_key_prefix: Some(false),
                quant_mxfp: Some(false),
                import_k_quants: Some(import_k_quants),
                native_qwen35_layout: None,
            };
            (root, options)
        }

        // A symmetric ggml block in a secondary output has nowhere to record
        // `symmetric_zero_point`.
        let (root, options) = run(
            "blk.0.attn_q.weight",
            &[32, 1],
            GgufTensorType::Q4_0,
            &q4,
            Some("vision.safetensors"),
            false,
        );
        let outcome = convert_gguf_to_safetensors(options).await;
        fs::remove_dir_all(&root).ok();
        let Err(err) = outcome else {
            panic!("a symmetric block in a secondary output must be rejected");
        };
        let message = format!("{err}");
        assert!(message.contains("blk.0.attn_q.weight"), "{message}");
        assert!(message.contains("Q4_0"), "{message}");
        assert!(message.contains("vision.safetensors"), "{message}");
        assert!(message.contains("config.json"), "{message}");

        // An imported K-quant has nowhere to record its ggml geometry.
        let (root, options) = run(
            "token_embd.weight",
            &[256, 1],
            GgufTensorType::Q6K,
            &q6k,
            Some("vision.safetensors"),
            true,
        );
        let outcome = convert_gguf_to_safetensors(options).await;
        fs::remove_dir_all(&root).ok();
        let Err(err) = outcome else {
            panic!("an imported K-quant in a secondary output must be rejected");
        };
        let message = format!("{err}");
        assert!(message.contains("token_embd.weight"), "{message}");
        assert!(message.contains("Q6_K"), "{message}");
        assert!(message.contains("q6k"), "{message}");

        // Scope control: the primary output records both, so it stays allowed.
        let (root, options) = run(
            "blk.0.attn_q.weight",
            &[32, 1],
            GgufTensorType::Q4_0,
            &q4,
            None,
            false,
        );
        let outcome = convert_gguf_to_safetensors(options).await;
        fs::remove_dir_all(&root).ok();
        outcome.expect("the primary output writes config.json and keeps working");

        // Scope control: without the import, Q6_K is dequantized to BF16 and
        // needs no config entry — so a secondary output may carry it.
        let (root, options) = run(
            "token_embd.weight",
            &[256, 1],
            GgufTensorType::Q6K,
            &q6k,
            Some("vision.safetensors"),
            false,
        );
        let outcome = convert_gguf_to_safetensors(options).await;
        fs::remove_dir_all(&root).ok();
        outcome.expect("a dequantized Q6_K embedding needs no config entry");
    }

    #[test]
    fn test_key_remapping_standard() {
        // Standard LLM tensor names
        assert_eq!(
            gguf_name_to_hf("blk.0.attn_q.weight"),
            "model.layers.0.self_attn.q_proj.weight"
        );
        assert_eq!(
            gguf_name_to_hf("blk.31.attn_k.weight"),
            "model.layers.31.self_attn.k_proj.weight"
        );
        assert_eq!(
            gguf_name_to_hf("blk.0.attn_v.weight"),
            "model.layers.0.self_attn.v_proj.weight"
        );
        assert_eq!(
            gguf_name_to_hf("blk.0.attn_output.weight"),
            "model.layers.0.self_attn.o_proj.weight"
        );
        assert_eq!(
            gguf_name_to_hf("blk.0.ffn_gate.weight"),
            "model.layers.0.mlp.gate_proj.weight"
        );
        assert_eq!(
            gguf_name_to_hf("blk.0.ffn_down.weight"),
            "model.layers.0.mlp.down_proj.weight"
        );
        assert_eq!(
            gguf_name_to_hf("blk.0.ffn_up.weight"),
            "model.layers.0.mlp.up_proj.weight"
        );
        assert_eq!(
            gguf_name_to_hf("blk.0.attn_norm.weight"),
            "model.layers.0.input_layernorm.weight"
        );
        assert_eq!(
            gguf_name_to_hf("blk.0.ffn_norm.weight"),
            "model.layers.0.post_attention_layernorm.weight"
        );
        assert_eq!(
            gguf_name_to_hf("token_embd.weight"),
            "model.embed_tokens.weight"
        );
        assert_eq!(gguf_name_to_hf("output_norm.weight"), "model.norm.weight");
        assert_eq!(gguf_name_to_hf("output.weight"), "lm_head.weight");
    }

    /// A quantized global tensor ships as a `.weight`/`.scales`/`.biases` trio
    /// (both the affine `load_quantized_tensor` repack and the K-quant
    /// `load_kquant_repack` emit all three). The global renames are whole-string
    /// matches, so before this they moved only `.weight` and stranded the
    /// sidecars under their GGUF names — the loaders probe `embed_tokens.scales`
    /// / `lm_head.scales` to decide a tensor is quantized, so the group silently
    /// degraded to a bare packed weight that then failed the dense dtype guard.
    #[test]
    fn global_renames_carry_the_whole_quant_group() {
        for (gguf, hf) in [("token_embd", "model.embed_tokens"), ("output", "lm_head")] {
            for suffix in [".weight", ".scales", ".biases"] {
                assert_eq!(
                    gguf_name_to_hf(&format!("{gguf}{suffix}")),
                    format!("{hf}{suffix}"),
                    "generic mapper must carry {suffix} for {gguf}"
                );
                assert_eq!(
                    gemma4_name_to_hf(&format!("{gguf}{suffix}")).unwrap(),
                    format!("{hf}{suffix}"),
                    "gemma4 mapper must carry {suffix} for {gguf}"
                );
            }
        }
    }

    /// The quant-group carry must not over-generalize: `output_norm` is a norm
    /// (never quantized) and only its `.weight` is renamed, and a neighbour that
    /// merely shares the `token_embd` / `output` prefix is left alone.
    #[test]
    fn global_renames_do_not_over_generalize() {
        // output_norm.weight keeps its own destination, NOT lm_head.*.
        assert_eq!(gguf_name_to_hf("output_norm.weight"), "model.norm.weight");
        assert_eq!(
            gemma4_name_to_hf("output_norm.weight").unwrap(),
            "model.norm.weight"
        );
        // A non-canonical suffix on a global tensor is not a quant-group member
        // and must pass through unrenamed.
        assert_eq!(gguf_name_to_hf("token_embd.bias"), "token_embd.bias");
        assert_eq!(gguf_name_to_hf("output.bias"), "output.bias");
        // A longer base that merely starts with the same prefix is untouched.
        assert_eq!(
            gguf_name_to_hf("token_embd_extra.weight"),
            "token_embd_extra.weight"
        );
        assert_eq!(
            rename_global_quant_group("output_norm.weight", "output", "lm_head"),
            None,
            "prefix-only match must not rename"
        );
    }

    /// A tied model (only `token_embd.*`) and an untied one (`token_embd.*` plus
    /// `output.*`) must both remap unambiguously now that three keys map where
    /// one did before: the six destinations are pairwise distinct, so
    /// `remap_keys`' injectivity check has nothing to trip on.
    #[test]
    fn tied_and_untied_quant_groups_remap_without_collision() {
        let mut seen = std::collections::HashSet::new();
        for base in ["token_embd", "output"] {
            for suffix in [".weight", ".scales", ".biases"] {
                let dest = gguf_name_to_hf(&format!("{base}{suffix}"));
                assert!(
                    seen.insert(dest.clone()),
                    "duplicate remap destination '{dest}' would collide in remap_keys"
                );
            }
        }
        assert_eq!(seen.len(), 6);
    }

    #[test]
    fn test_key_remapping_qwen35() {
        // Qwen3.5 full-attention layers
        assert_eq!(
            gguf_name_to_hf("blk.3.attn_q_norm.weight"),
            "model.layers.3.self_attn.q_norm.weight"
        );
        assert_eq!(
            gguf_name_to_hf("blk.3.attn_k_norm.weight"),
            "model.layers.3.self_attn.k_norm.weight"
        );

        // Qwen3.5 post_attention_norm (different from ffn_norm)
        assert_eq!(
            gguf_name_to_hf("blk.0.post_attention_norm.weight"),
            "model.layers.0.post_attention_layernorm.weight"
        );

        // Qwen3.5 GatedDeltaNet / linear attention
        assert_eq!(
            gguf_name_to_hf("blk.0.attn_qkv.weight"),
            "model.layers.0.linear_attn.in_proj_qkv.weight"
        );
        assert_eq!(
            gguf_name_to_hf("blk.0.attn_gate.weight"),
            "model.layers.0.linear_attn.in_proj_z.weight"
        );
        assert_eq!(
            gguf_name_to_hf("blk.0.ssm_beta.weight"),
            "model.layers.0.linear_attn.in_proj_b.weight"
        );
        assert_eq!(
            gguf_name_to_hf("blk.0.ssm_alpha.weight"),
            "model.layers.0.linear_attn.in_proj_a.weight"
        );
        assert_eq!(
            gguf_name_to_hf("blk.0.ssm_out.weight"),
            "model.layers.0.linear_attn.out_proj.weight"
        );
        assert_eq!(
            gguf_name_to_hf("blk.0.ssm_conv1d.weight"),
            "model.layers.0.linear_attn.conv1d.weight"
        );
        assert_eq!(
            gguf_name_to_hf("blk.0.ssm_norm.weight"),
            "model.layers.0.linear_attn.norm.weight"
        );
        assert_eq!(
            gguf_name_to_hf("blk.0.ssm_dt.bias"),
            "model.layers.0.linear_attn.dt_bias"
        );
        assert_eq!(
            gguf_name_to_hf("blk.0.ssm_a"),
            "model.layers.0.linear_attn.A_log"
        );
    }

    fn qwen35_hybrid_test_keys() -> Vec<String> {
        [
            "model.layers.0.self_attn.q_proj.weight",
            "model.layers.1.linear_attn.in_proj_qkv.weight",
            "model.layers.1.linear_attn.in_proj_z.weight",
            "model.layers.1.linear_attn.out_proj.weight",
        ]
        .into_iter()
        .map(str::to_string)
        .collect()
    }

    #[test]
    fn official_unsloth_gguf_gate_requires_qwen35_arch_and_hybrid_shape() {
        let keys = qwen35_hybrid_test_keys();
        for arch in ["qwen35", "qwen35moe", "qwen3"] {
            let metadata = HashMap::from([(
                "general.architecture".to_string(),
                GgufMetaValue::String(arch.to_string()),
            )]);
            let is_qwen35_hybrid = is_qwen35_hybrid_gguf(&metadata, &keys);
            assert!(
                is_qwen35_hybrid,
                "{arch} plus the hybrid shape must select the fixed map"
            );
            assert_eq!(
                crate::convert::select_official_unsloth_recipe(
                    "unsloth",
                    true,
                    "affine",
                    is_qwen35_hybrid,
                ),
                Some(crate::convert::OfficialUnslothRecipeKind::QwenMxfp)
            );
            assert_eq!(
                crate::convert::select_official_unsloth_recipe(
                    "unsloth",
                    false,
                    "nvfp4",
                    is_qwen35_hybrid,
                ),
                Some(crate::convert::OfficialUnslothRecipeKind::QwenNvfp4)
            );
        }

        for arch in ["gemma", "llama", "qwen3next"] {
            let metadata = HashMap::from([(
                "general.architecture".to_string(),
                GgufMetaValue::String(arch.to_string()),
            )]);
            assert!(
                !is_qwen35_hybrid_gguf(&metadata, &keys),
                "non-Qwen3.5 arch {arch} must preserve the legacy upgrader"
            );
        }

        let metadata = HashMap::from([(
            "general.architecture".to_string(),
            GgufMetaValue::String("qwen35".to_string()),
        )]);
        assert!(!is_qwen35_hybrid_gguf(
            &metadata,
            &["model.layers.0.self_attn.q_proj.weight".to_string()]
        ));
    }

    #[test]
    fn test_config_extraction() {
        let mut metadata = HashMap::new();
        metadata.insert(
            "general.architecture".to_string(),
            GgufMetaValue::String("qwen3".to_string()),
        );
        metadata.insert(
            "general.name".to_string(),
            GgufMetaValue::String("Qwen3-0.6B".to_string()),
        );
        metadata.insert(
            "qwen3.embedding_length".to_string(),
            GgufMetaValue::Uint32(1024),
        );
        metadata.insert("qwen3.block_count".to_string(), GgufMetaValue::Uint32(28));
        metadata.insert(
            "qwen3.feed_forward_length".to_string(),
            GgufMetaValue::Uint32(3072),
        );
        metadata.insert(
            "qwen3.attention.head_count".to_string(),
            GgufMetaValue::Uint32(16),
        );
        metadata.insert(
            "qwen3.attention.head_count_kv".to_string(),
            GgufMetaValue::Uint32(8),
        );
        metadata.insert(
            "qwen3.attention.layer_norm_rms_epsilon".to_string(),
            GgufMetaValue::Float32(1e-6),
        );

        let config = extract_config(&metadata).unwrap();
        assert_eq!(config["model_type"], "qwen3");
        assert_eq!(config["hidden_size"], 1024);
        assert_eq!(config["num_hidden_layers"], 28);
        assert_eq!(config["intermediate_size"], 3072);
        assert_eq!(config["num_attention_heads"], 16);
        assert_eq!(config["num_key_value_heads"], 8);
        assert_eq!(config["head_dim"], 64); // 1024/16 — no key_length present
    }

    /// Qwen3 decouples head_dim from hidden_size / num_attention_heads:
    /// Qwen3-0.6B has 16 query heads but head_dim 128 (q_proj is [2048, 1024]).
    /// GGUF records this as `attention.key_length`, which must win over the
    /// `hidden / heads` derivation — otherwise every Qwen3 GGUF fails to load
    /// with `q_norm expected [64], got [128]`.
    #[test]
    fn test_config_extraction_honors_key_length_head_dim() {
        let mut metadata = HashMap::new();
        metadata.insert(
            "general.architecture".to_string(),
            GgufMetaValue::String("qwen3".to_string()),
        );
        metadata.insert(
            "qwen3.embedding_length".to_string(),
            GgufMetaValue::Uint32(1024),
        );
        metadata.insert("qwen3.block_count".to_string(), GgufMetaValue::Uint32(28));
        metadata.insert(
            "qwen3.attention.head_count".to_string(),
            GgufMetaValue::Uint32(16),
        );
        metadata.insert(
            "qwen3.attention.head_count_kv".to_string(),
            GgufMetaValue::Uint32(8),
        );
        // The decoupled head_dim: 128, not 1024/16 = 64.
        metadata.insert(
            "qwen3.attention.key_length".to_string(),
            GgufMetaValue::Uint32(128),
        );

        let config = extract_config(&metadata).unwrap();
        assert_eq!(config["head_dim"], 128);
    }

    /// Gemma4 must NOT adopt `attention.key_length` as its top-level head_dim:
    /// its sliding-window layers use head_dim 256 and its global layers 512, so
    /// the GGUF reports key_length=512 alongside key_length_swa=256 and neither
    /// is the single answer. The native Gemma4 loader derives per-layer-type
    /// dims itself and ignores this field, which stays `hidden / heads` = 240
    /// for 12B. This locks in byte-identity with existing Gemma4 K-quant
    /// conversions (the reference artifact carries head_dim 240, not 512).
    #[test]
    fn test_config_extraction_gemma4_ignores_key_length() {
        let mut metadata = HashMap::new();
        metadata.insert(
            "general.architecture".to_string(),
            GgufMetaValue::String("gemma4".to_string()),
        );
        metadata.insert(
            "gemma4.embedding_length".to_string(),
            GgufMetaValue::Uint32(3840),
        );
        metadata.insert(
            "gemma4.attention.head_count".to_string(),
            GgufMetaValue::Uint32(16),
        );
        metadata.insert(
            "gemma4.attention.key_length".to_string(),
            GgufMetaValue::Uint32(512),
        );

        let config = extract_config(&metadata).unwrap();
        assert_eq!(config["head_dim"], 240); // 3840/16 — key_length ignored
    }

    #[test]
    fn test_align_offset() {
        assert_eq!(align_offset(0, 32), 0);
        assert_eq!(align_offset(1, 32), 32);
        assert_eq!(align_offset(32, 32), 32);
        assert_eq!(align_offset(33, 32), 64);
        assert_eq!(align_offset(63, 32), 64);
        assert_eq!(align_offset(64, 32), 64);
    }

    #[test]
    fn test_tensor_info_shapes() {
        let info = GgufTensorInfo {
            name: "test".to_string(),
            n_dims: 2,
            dims: vec![768, 1024], // GGUF order: [cols, rows]
            tensor_type: GgufTensorType::BF16,
            offset: 0,
        };

        // MLX shape should be reversed
        assert_eq!(info.mlx_shape(), vec![1024, 768]);
        assert_eq!(info.num_elements().unwrap(), 786432);
        assert_eq!(info.data_size().unwrap(), 786432 * 2); // BF16 = 2 bytes
    }

    fn prism_sign_values(width: usize) -> Vec<i32> {
        (0..width)
            .map(|i| if i % 3 == 0 { -1 } else { 1 })
            .collect()
    }

    fn prism_metadata() -> Vec<(&'static str, GgufMetaValue)> {
        vec![
            (
                "general.architecture",
                GgufMetaValue::String("qwen35".to_string()),
            ),
            ("general.quantization_version", GgufMetaValue::Uint32(2)),
            ("qwen35.embedding_length", GgufMetaValue::Uint32(64)),
            ("qwen35.block_count", GgufMetaValue::Uint32(1)),
            ("qwen35.ssm.state_size", GgufMetaValue::Uint32(128)),
            ("qwen35.ssm.inner_size", GgufMetaValue::Uint32(6144)),
            ("qwen35.ssm.time_step_rank", GgufMetaValue::Uint32(48)),
            ("qwen35.ssm.group_count", GgufMetaValue::Uint32(16)),
            ("qwen35.ssm.conv_kernel", GgufMetaValue::Uint32(4)),
            ("qwen35.full_attention_interval", GgufMetaValue::Uint32(4)),
            ("prism.hadamard.version", GgufMetaValue::Uint32(1)),
            ("prism.hadamard.block_size", GgufMetaValue::Uint32(1024)),
            (
                "prism.hadamard.transform",
                GgufMetaValue::String("normalized-sylvester-walsh-hadamard".to_string()),
            ),
            (
                "prism.hadamard.axis",
                GgufMetaValue::String("input-last-dimension".to_string()),
            ),
            (
                "prism.hadamard.sign_mode",
                GgufMetaValue::String("explicit".to_string()),
            ),
            (
                "prism.hadamard.weight_names",
                GgufMetaValue::ArrayString(vec!["blk.0.attn_qkv.weight".to_string()]),
            ),
            (
                "prism.hadamard.inverse_weight_names",
                GgufMetaValue::ArrayString(vec!["token_embd.weight".to_string()]),
            ),
            (
                "prism.hadamard.sign_widths",
                GgufMetaValue::ArrayI32(vec![1024]),
            ),
            (
                "prism.hadamard.sign_values",
                GgufMetaValue::ArrayI32(prism_sign_values(1024)),
            ),
            ("prism.hadamard.gdn_v_grouped", GgufMetaValue::Bool(true)),
        ]
    }

    fn pq2_payload(rows: usize, k: usize, fill: impl Fn(usize, usize) -> u8) -> Vec<u8> {
        let mut payload = Vec::with_capacity(rows * k / 128 * 34);
        for block in 0..rows * k / 128 {
            payload.extend_from_slice(&half::f16::from_f32(0.5).to_bits().to_le_bytes());
            for j in 0..32 {
                payload.push(fill(block, j));
            }
        }
        payload
    }

    fn prism_tensors() -> Vec<(&'static str, Vec<u64>, GgufTensorType, Vec<u8>)> {
        vec![
            (
                "blk.0.attn_qkv.weight",
                vec![1024, 2],
                GgufTensorType::PQ2_0,
                pq2_payload(2, 1024, |_, j| j as u8),
            ),
            (
                "token_embd.weight",
                vec![1024, 2],
                GgufTensorType::PQ2_0,
                pq2_payload(2, 1024, |_, j| j as u8),
            ),
            (
                "output_norm.weight",
                vec![64],
                GgufTensorType::BF16,
                vec![0u8; 128],
            ),
            (
                "blk.0.attn_norm.weight",
                vec![64],
                GgufTensorType::F32,
                vec![0u8; 256],
            ),
        ]
    }

    fn write_prism_gguf(
        root: &Path,
        metadata: &[(&str, GgufMetaValue)],
        tensors: &[(&str, Vec<u64>, GgufTensorType, Vec<u8>)],
    ) -> PathBuf {
        let refs: Vec<(&str, &[u64], GgufTensorType, &[u8])> = tensors
            .iter()
            .map(|(name, dims, ty, data)| (*name, dims.as_slice(), *ty, data.as_slice()))
            .collect();
        let input = root.join("Ternary-Bonsai-2-27B-PQ2_0.gguf");
        fs::write(&input, build_minimal_gguf(metadata, &refs)).unwrap();
        input
    }

    fn prism_temp_dir(label: &str) -> PathBuf {
        let root = std::env::temp_dir().join(format!(
            "mlx-node-prism-hadamard-{label}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir_all(&root).unwrap();
        root
    }

    fn pq2_blocks(scales: &[f32], code_byte: impl Fn(usize, usize) -> u8) -> Vec<u8> {
        let mut payload = Vec::with_capacity(scales.len() * 34);
        for (block, &d) in scales.iter().enumerate() {
            payload.extend_from_slice(&half::f16::from_f32(d).to_bits().to_le_bytes());
            for j in 0..32 {
                payload.push(code_byte(block, j));
            }
        }
        payload
    }

    fn assert_pq2_dequant_matches_ggml(
        dims: Vec<u64>,
        scales: &[f32],
        payload: &[u8],
        label: &str,
    ) {
        let tensor = GgufTensorInfo {
            name: "blk.0.attn_qkv.weight".to_string(),
            n_dims: 2,
            dims,
            tensor_type: GgufTensorType::PQ2_0,
            offset: 0,
        };
        let gguf = GgufFile {
            version: GGUF_VERSION_3,
            tensor_count: 1,
            metadata: HashMap::new(),
            tensors: vec![tensor.clone()],
            alignment: GGUF_DEFAULT_ALIGNMENT,
            data_offset: 0,
        };
        let mut cursor = std::io::Cursor::new(payload.to_vec());
        let out = load_quantized_tensor(&mut cursor, &gguf, &tensor).unwrap();
        let by_name: HashMap<String, MxArray> = out.into_iter().collect();
        let weight = &by_name["blk.0.attn_qkv.weight"];
        let scale_arr = &by_name["blk.0.attn_qkv.scales"];
        let bias_arr = &by_name["blk.0.attn_qkv.biases"];
        assert_eq!(weight.dtype().unwrap(), DType::Uint32, "{label}");
        assert_eq!(scale_arr.dtype().unwrap(), DType::Float16, "{label}");
        assert_eq!(bias_arr.dtype().unwrap(), DType::Float16, "{label}");

        let dequantized = dequantize_affine(weight, scale_arr, bias_arr, 2, 128);
        assert_eq!(dequantized.len(), scales.len() * 128, "{label}");
        for (i, &got) in dequantized.iter().enumerate() {
            let block = i / 128;
            let n = i % 128;
            let d = half::f16::from_f32(scales[block]).to_f32();
            let code = (payload[block * 34 + 2 + n / 4] >> (2 * (n % 4))) & 0x3;
            let want = d * (f32::from(code) - 1.0);
            assert_eq!(got, want, "{label} element {i} code {code}");
        }

        let scale_host = scale_arr.astype(DType::Float32).unwrap();
        let bias_host = bias_arr.astype(DType::Float32).unwrap();
        for (block, &d) in scales.iter().enumerate() {
            let d = half::f16::from_f32(d).to_f32();
            assert_eq!(scale_host.item_at_float32(block).unwrap(), d, "{label}");
            assert_eq!(bias_host.item_at_float32(block).unwrap(), -d, "{label}");
        }
    }

    #[test]
    fn prism_hadamard_pq2_0_repacks_blocks_with_ggml_exactness() {
        let scales: [f32; 8] = [1.0, -0.5, 0.0, 2.0, -1.5, 0.25, 3.0, -2.0];
        let payload = pq2_blocks(&scales, |block, j| (block * 32 + j) as u8);
        assert_pq2_dequant_matches_ggml(vec![1024, 1], &scales, &payload, "single-row");

        let row_scales: [f32; 8] = [0.75, -1.25, 2.5, 0.125, -3.0, 1.5, -0.625, 4.0];
        let payload = pq2_blocks(&row_scales, |block, j| (block * 97 + j * 13) as u8);
        assert_pq2_dequant_matches_ggml(vec![512, 2], &row_scales, &payload, "two-row");
    }

    #[test]
    fn prism_hadamard_pq2_0_rejects_malformed_payloads() {
        let gguf = |dims: Vec<u64>| GgufFile {
            version: GGUF_VERSION_3,
            tensor_count: 1,
            metadata: HashMap::new(),
            tensors: vec![GgufTensorInfo {
                name: "blk.0.attn_qkv.weight".to_string(),
                n_dims: dims.len() as u32,
                dims,
                tensor_type: GgufTensorType::PQ2_0,
                offset: 0,
            }],
            alignment: GGUF_DEFAULT_ALIGNMENT,
            data_offset: 0,
        };

        for bits in [0x7C00u16, 0x7E00u16] {
            let file = gguf(vec![128, 1]);
            let tensor = file.tensors[0].clone();
            let mut payload = vec![0u8; 34];
            payload[..2].copy_from_slice(&bits.to_le_bytes());
            let mut cursor = std::io::Cursor::new(payload);
            let err = load_quantized_tensor(&mut cursor, &file, &tensor)
                .err()
                .expect("a non-finite PQ2_0 scale must be rejected");
            assert!(err.reason.contains("finite"), "{}", err.reason);
        }

        let file = gguf(vec![127, 1]);
        let tensor = file.tensors[0].clone();
        let mut cursor = std::io::Cursor::new(vec![0u8; 34]);
        let err = load_quantized_tensor(&mut cursor, &file, &tensor)
            .err()
            .expect("a last dim of 127 is not a PQ2_0 block multiple");
        assert!(
            err.reason.contains("multiple of block size 128"),
            "{}",
            err.reason
        );

        let file = gguf(vec![256, 1]);
        let tensor = file.tensors[0].clone();
        let mut cursor = std::io::Cursor::new(vec![0u8; 34]);
        let err = load_quantized_tensor(&mut cursor, &file, &tensor)
            .err()
            .expect("a truncated PQ2_0 payload must be rejected");
        assert!(err.reason.contains("Failed to read"), "{}", err.reason);
    }

    #[test]
    fn prism_hadamard_pq2_0_declares_affine_2_of_128_without_symmetric_marker() {
        let profile = SourceQuantProfile::for_gguf_type(GgufTensorType::PQ2_0)
            .expect("PQ2_0 must carry a source profile");
        assert_eq!(profile.bits, 2);
        assert_eq!(profile.group_size, 128);
        assert_eq!(profile.mode, "affine");
        assert_eq!(profile.symmetric_zero_point, None);
        assert!(profile.requires_explicit_entry());
        assert!(symmetric_zero_point(GgufTensorType::PQ2_0).is_none());
        assert_eq!(GgufTensorType::PQ2_0.type_size(), 34);
        assert_eq!(GgufTensorType::PQ2_0.block_size(), 128);
        assert_eq!(GgufTensorType::PQ2_0.name(), "PQ2_0");
        assert!(GgufTensorType::PQ2_0.is_mlx_affine_quantized());
        assert!(GgufTensorType::PQ2_0.k_quant_format().is_none());
        let json = profile.to_json();
        assert_eq!(json["bits"], serde_json::json!(2));
        assert_eq!(json["group_size"], serde_json::json!(128));
        assert_eq!(json["mode"], serde_json::json!("affine"));
        assert!(json.get(SYMMETRIC_ZERO_POINT_KEY).is_none());
    }

    #[test]
    fn prism_hadamard_gguf_config_parses_normalized_contract() {
        let root = prism_temp_dir("parse");
        let input = write_prism_gguf(&root, &prism_metadata(), &prism_tensors());
        let gguf = parse_gguf(&input).unwrap();
        let contract = prism_hadamard_config(&gguf)
            .unwrap()
            .expect("a prism.hadamard fixture must produce a contract");
        assert_eq!(contract.version, 1);
        assert_eq!(contract.block_size, 1024);
        assert_eq!(contract.transform, "normalized-sylvester-walsh-hadamard");
        assert_eq!(contract.axis, "input-last-dimension");
        assert_eq!(contract.sign_mode, "explicit");
        assert_eq!(
            contract.weight_names,
            vec!["layers.0.linear_attn.in_proj_qkv.weight".to_string()]
        );
        assert_eq!(
            contract.inverse_weight_names,
            vec!["embedding.weight".to_string()]
        );
        assert_eq!(contract.sign_widths, vec![1024]);
        assert_eq!(contract.sign_values.len(), 1024);
        assert!(contract.gdn_v_grouped);
        fs::remove_dir_all(&root).ok();
    }

    #[test]
    fn prism_hadamard_gguf_config_absent_without_marker() {
        let root = prism_temp_dir("absent");
        let metadata = vec![
            (
                "general.architecture",
                GgufMetaValue::String("qwen35".to_string()),
            ),
            ("qwen35.block_count", GgufMetaValue::Uint32(1)),
        ];
        let input = write_prism_gguf(&root, &metadata, &prism_tensors());
        let gguf = parse_gguf(&input).unwrap();
        assert!(prism_hadamard_config(&gguf).unwrap().is_none());
        fs::remove_dir_all(&root).ok();
    }

    #[test]
    fn prism_hadamard_gguf_config_rejects_header_mutations() {
        let cases: Vec<(
            &str,
            Vec<(&'static str, GgufMetaValue)>,
            Vec<(&'static str, Vec<u64>, GgufTensorType, Vec<u8>)>,
        )> = vec![
            (
                "unknown key",
                prism_metadata()
                    .into_iter()
                    .chain([("prism.hadamard.extra", GgufMetaValue::Uint32(1))])
                    .collect(),
                prism_tensors(),
            ),
            (
                "non-qwen35 architecture",
                prism_metadata()
                    .into_iter()
                    .map(|(k, v)| {
                        if k == "general.architecture" {
                            (k, GgufMetaValue::String("qwen3".to_string()))
                        } else {
                            (k, v)
                        }
                    })
                    .collect(),
                prism_tensors(),
            ),
            (
                "MTP metadata",
                prism_metadata()
                    .into_iter()
                    .chain([("qwen35.nextn_predict_layers", GgufMetaValue::Uint32(1))])
                    .collect(),
                prism_tensors(),
            ),
            (
                "absent declared weight",
                prism_metadata()
                    .into_iter()
                    .map(|(k, v)| {
                        if k == "prism.hadamard.weight_names" {
                            (
                                k,
                                GgufMetaValue::ArrayString(vec![
                                    "blk.0.attn_qkv.weight".to_string(),
                                    "blk.0.ffn_up.weight".to_string(),
                                ]),
                            )
                        } else {
                            (k, v)
                        }
                    })
                    .collect(),
                prism_tensors(),
            ),
            (
                "dense declared weight",
                prism_metadata()
                    .into_iter()
                    .map(|(k, v)| {
                        if k == "prism.hadamard.weight_names" {
                            (
                                k,
                                GgufMetaValue::ArrayString(vec![
                                    "blk.0.attn_qkv.weight".to_string(),
                                    "output_norm.weight".to_string(),
                                ]),
                            )
                        } else {
                            (k, v)
                        }
                    })
                    .collect(),
                prism_tensors(),
            ),
            (
                "uncovered PQ2_0 tensor",
                prism_metadata(),
                prism_tensors()
                    .into_iter()
                    .chain([(
                        "blk.0.ffn_down.weight",
                        vec![1024, 2],
                        GgufTensorType::PQ2_0,
                        pq2_payload(2, 1024, |_, j| j as u8),
                    )])
                    .collect(),
            ),
            (
                "non-PQ2_0 quantized tensor",
                prism_metadata(),
                prism_tensors()
                    .into_iter()
                    .chain([(
                        "blk.0.ffn_down.weight",
                        vec![32, 2],
                        GgufTensorType::Q4_0,
                        vec![0u8; 36],
                    )])
                    .collect(),
            ),
            (
                "nonmatching declared width",
                prism_metadata(),
                prism_tensors()
                    .into_iter()
                    .map(|(name, dims, ty, data)| {
                        if name == "blk.0.attn_qkv.weight" {
                            (
                                name,
                                vec![2048, 1],
                                ty,
                                pq2_payload(1, 2048, |_, j| j as u8),
                            )
                        } else {
                            (name, dims, ty, data)
                        }
                    })
                    .collect(),
            ),
            (
                "bad version",
                prism_metadata()
                    .into_iter()
                    .map(|(k, v)| {
                        if k == "prism.hadamard.version" {
                            (k, GgufMetaValue::Uint32(2))
                        } else {
                            (k, v)
                        }
                    })
                    .collect(),
                prism_tensors(),
            ),
        ];
        for (label, metadata, tensors) in cases {
            let root = prism_temp_dir(&format!("reject-{}", label.replace(' ', "-")));
            let input = write_prism_gguf(&root, &metadata, &tensors);
            let gguf = parse_gguf(&input).unwrap();
            assert!(
                prism_hadamard_config(&gguf).is_err(),
                "mutation '{label}' must be rejected"
            );
            fs::remove_dir_all(&root).ok();
        }
    }

    #[tokio::test]
    async fn prism_hadamard_conversion_rejects_requantization_before_output() {
        if !crate::test_support::in_own_process(
            "utils::gguf::tests::prism_hadamard_conversion_rejects_requantization_before_output",
        ) {
            return;
        }
        for (label, mutate) in [
            (
                "quantize",
                Box::new(|o: &mut GgufConversionOptions| o.quantize = Some(true))
                    as Box<dyn Fn(&mut GgufConversionOptions)>,
            ),
            (
                "q-recipe",
                Box::new(|o: &mut GgufConversionOptions| {
                    o.quant_recipe = Some("default".to_string())
                }),
            ),
            (
                "mxfp",
                Box::new(|o: &mut GgufConversionOptions| o.quant_mxfp = Some(true)),
            ),
            (
                "imatrix",
                Box::new(|o: &mut GgufConversionOptions| {
                    o.imatrix_path = Some("/tmp/imatrix.dat".to_string())
                }),
            ),
            (
                "vlm-key-prefix",
                Box::new(|o: &mut GgufConversionOptions| o.vlm_key_prefix = Some(true)),
            ),
            (
                "secondary output",
                Box::new(|o: &mut GgufConversionOptions| {
                    o.output_filename = Some("vision.safetensors".to_string())
                }),
            ),
        ] {
            let root = prism_temp_dir(&format!("preflight-{label}"));
            let input = write_prism_gguf(&root, &prism_metadata(), &prism_tensors());
            let output = root.join("out");
            fs::create_dir_all(&output).unwrap();
            let existing = output.join("model.safetensors");
            let sentinel = b"a previously converted model that must survive a failed re-convert";
            fs::write(&existing, sentinel).unwrap();
            let mut options = GgufConversionOptions {
                input_path: input.to_string_lossy().into_owned(),
                output_dir: output.to_string_lossy().into_owned(),
                config_source_dir: None,
                dtype: None,
                verbose: Some(false),
                quantize: Some(false),
                quant_bits: None,
                quant_group_size: None,
                quant_mode: None,
                quant_recipe: None,
                imatrix_path: None,
                output_filename: None,
                vlm_key_prefix: Some(false),
                quant_mxfp: Some(false),
                import_k_quants: Some(false),
                native_qwen35_layout: None,
            };
            mutate(&mut options);
            assert!(
                convert_gguf_to_safetensors(options).await.is_err(),
                "{label} must be rejected for a prism.hadamard source"
            );
            assert_eq!(
                fs::read(&existing).unwrap(),
                sentinel,
                "{label}: the destination was written before preflight rejected"
            );
            fs::remove_dir_all(&root).ok();
        }
    }

    #[tokio::test]
    async fn prism_hadamard_conversion_writes_contract_and_preserves_dtypes() {
        if !crate::test_support::in_own_process(
            "utils::gguf::tests::prism_hadamard_conversion_writes_contract_and_preserves_dtypes",
        ) {
            return;
        }
        let root = prism_temp_dir("convert");
        let input = write_prism_gguf(&root, &prism_metadata(), &prism_tensors());
        let output = root.join("out");
        fs::create_dir_all(&output).unwrap();
        convert_gguf_to_safetensors(GgufConversionOptions {
            input_path: input.to_string_lossy().into_owned(),
            output_dir: output.to_string_lossy().into_owned(),
            config_source_dir: None,
            dtype: Some("float16".to_string()),
            verbose: Some(false),
            quantize: Some(false),
            quant_bits: None,
            quant_group_size: None,
            quant_mode: None,
            quant_recipe: None,
            imatrix_path: None,
            output_filename: None,
            vlm_key_prefix: Some(false),
            quant_mxfp: Some(false),
            import_k_quants: Some(false),
            native_qwen35_layout: None,
        })
        .await
        .unwrap_or_else(|e| panic!("prism.hadamard conversion must succeed: {}", e.reason));

        let config: serde_json::Value =
            serde_json::from_slice(&fs::read(output.join("config.json")).unwrap()).unwrap();
        assert_eq!(config["model_type"], serde_json::json!("qwen3_5"));
        assert_eq!(config["qwen35_gguf_gdn_layout"], serde_json::json!("tiled"));
        let contract = &config["prism_hadamard"];
        assert_eq!(contract["version"], serde_json::json!(1));
        assert_eq!(contract["block_size"], serde_json::json!(1024));
        assert_eq!(
            contract["weight_names"],
            serde_json::json!(["layers.0.linear_attn.in_proj_qkv.weight"])
        );
        assert_eq!(
            contract["inverse_weight_names"],
            serde_json::json!(["embedding.weight"])
        );
        assert_eq!(contract["sign_widths"], serde_json::json!([1024]));
        assert_eq!(contract["sign_mode"], serde_json::json!("explicit"));
        assert_eq!(contract["gdn_v_grouped"], serde_json::json!(true));

        let safetensors =
            crate::utils::safetensors::SafeTensorsFile::load(output.join("model.safetensors"))
                .unwrap();
        use crate::utils::safetensors::SafeTensorDType;
        let dtype_of = |key: &str| safetensors.tensors[key].dtype.clone();
        assert!(matches!(
            dtype_of("model.norm.weight"),
            SafeTensorDType::BF16
        ));
        assert!(matches!(
            dtype_of("model.layers.0.input_layernorm.weight"),
            SafeTensorDType::F32
        ));
        assert!(matches!(
            dtype_of("model.layers.0.linear_attn.in_proj_qkv.weight"),
            SafeTensorDType::U32
        ));
        assert!(matches!(
            dtype_of("model.layers.0.linear_attn.in_proj_qkv.scales"),
            SafeTensorDType::F16
        ));
        assert!(matches!(
            dtype_of("model.embed_tokens.weight"),
            SafeTensorDType::U32
        ));
        fs::remove_dir_all(&root).ok();
    }

    #[tokio::test]
    async fn prism_hadamard_conversion_rejects_conflicting_supplied_config() {
        if !crate::test_support::in_own_process(
            "utils::gguf::tests::prism_hadamard_conversion_rejects_conflicting_supplied_config",
        ) {
            return;
        }
        let root = prism_temp_dir("supplied");
        let input = write_prism_gguf(&root, &prism_metadata(), &prism_tensors());
        fs::write(
            root.join("config.json"),
            serde_json::to_vec_pretty(&serde_json::json!({
                "model_type": "qwen3_5",
                "hidden_size": 4096,
            }))
            .unwrap(),
        )
        .unwrap();
        let output = root.join("out");
        fs::create_dir_all(&output).unwrap();
        let existing = output.join("model.safetensors");
        let sentinel = b"a previously converted model that must survive a failed re-convert";
        fs::write(&existing, sentinel).unwrap();
        let err = convert_gguf_to_safetensors(GgufConversionOptions {
            input_path: input.to_string_lossy().into_owned(),
            output_dir: output.to_string_lossy().into_owned(),
            config_source_dir: None,
            dtype: None,
            verbose: Some(false),
            quantize: Some(false),
            quant_bits: None,
            quant_group_size: None,
            quant_mode: None,
            quant_recipe: None,
            imatrix_path: None,
            output_filename: None,
            vlm_key_prefix: Some(false),
            quant_mxfp: Some(false),
            import_k_quants: Some(false),
            native_qwen35_layout: None,
        })
        .await
        .err()
        .expect("a conflicting supplied config must be rejected");
        assert!(err.reason.contains("conflicts"), "{}", err.reason);
        assert_eq!(fs::read(&existing).unwrap(), sentinel);
        fs::remove_dir_all(&root).ok();
    }

    #[tokio::test]
    async fn prism_hadamard_native_cache_marks_source_dtype_and_contract() {
        let root = prism_temp_dir("native-cache");
        let input = write_prism_gguf(&root, &prism_metadata(), &prism_tensors());
        let cache_root = root.join("native-cache");
        let output = prepare_qwen35_asset_dir_for_test(&input, &cache_root)
            .await
            .unwrap_or_else(|e| panic!("native preparation must succeed: {}", e.reason));
        let marker = fs::read_to_string(output.join(".complete")).unwrap();
        assert!(marker.contains("dtype=source\n"), "{marker}");
        let config: serde_json::Value =
            serde_json::from_slice(&fs::read(output.join("config.json")).unwrap()).unwrap();
        assert!(config.get("prism_hadamard").is_some());
        assert_eq!(config["qwen35_gguf_gdn_layout"], serde_json::json!("tiled"));
        assert!(output.join("gguf-source.json").is_file());
        fs::remove_dir_all(&root).ok();
    }

    // ── Native GGUF cache sweep tests (issue 173) ───────────────────────────

    #[cfg(unix)]
    struct NativeSweepTestDir(PathBuf);

    #[cfg(unix)]
    impl NativeSweepTestDir {
        fn new(tag: &str) -> Self {
            let path = std::env::temp_dir().join(format!(
                "mlx-node-native-sweep-{tag}-{}-{}",
                std::process::id(),
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .unwrap()
                    .as_nanos()
            ));
            fs::create_dir_all(&path).unwrap();
            Self(path)
        }
        fn path(&self) -> &Path {
            &self.0
        }
        fn source(&self) -> PathBuf {
            let dir = self.0.join("model");
            fs::create_dir_all(&dir).unwrap();
            fs::write(dir.join("config.json"), r#"{"model_type":"qwen3_5"}"#).unwrap();
            fs::write(dir.join("tokenizer.json"), b"{}").unwrap();
            let input = dir.join("model.gguf");
            fs::write(
                &input,
                build_minimal_gguf(
                    &[
                        (
                            "general.architecture",
                            GgufMetaValue::String("qwen35".to_string()),
                        ),
                        ("qwen35.block_count", GgufMetaValue::Uint32(1)),
                        ("qwen35.full_attention_interval", GgufMetaValue::Uint32(4)),
                    ],
                    &[("output_norm.weight", &[1], GgufTensorType::BF16, &[0, 0])],
                ),
            )
            .unwrap();
            input
        }
    }

    #[cfg(unix)]
    impl Drop for NativeSweepTestDir {
        fn drop(&mut self) {
            fs::remove_dir_all(&self.0).ok();
        }
    }

    /// Write a `.complete` marker for `source`'s current digests. `format` and
    /// `companion` are injectable so stale variants can be produced.
    #[cfg(unix)]
    fn native_sweep_marker(
        source: &Path,
        format: u32,
        companion: Option<&Path>,
        include_companion: bool,
    ) -> String {
        let source = source.canonicalize().unwrap();
        let meta = fs::metadata(&source).unwrap();
        let identity = source_file_identity_digest(&source, &meta);
        let assets = qwen35_native_asset_digest(source.parent().unwrap()).unwrap();
        let (companion_path, companion_digest) = match companion {
            Some(path) => {
                let path = path.canonicalize().unwrap();
                let meta = fs::metadata(&path).unwrap();
                (
                    path.display().to_string(),
                    source_file_identity_digest(&path, &meta),
                )
            }
            None => ("none".to_string(), "none".to_string()),
        };
        format!(
            "format={format}\nsource={}\nsource_identity_sha256={identity}\nsize={}\nmodified_ns=1\nassets_sha256={assets}\nlayout=tiled\n{}companion_sha256={companion_digest}\ndtype=bf16\n",
            source.display(),
            meta.len(),
            if include_companion {
                format!("companion={companion_path}\n")
            } else {
                String::new()
            },
        )
    }

    /// Entry directories can only be aged through their `.complete` mtime
    /// (the dir mtime is just the fallback); temp files age via their own
    /// mtime.
    #[cfg(unix)]
    fn native_sweep_age_file(path: &Path) {
        let past = std::time::SystemTime::now() - std::time::Duration::from_secs(2 * 24 * 3600);
        OpenOptions::new()
            .write(true)
            .open(path)
            .unwrap()
            .set_times(fs::FileTimes::new().set_modified(past))
            .unwrap();
    }

    /// Age a directory itself (for the tmp leftover whose only witness is the
    /// dir mtime). `utimensat` works on a plain path where `File::set_times`
    /// needs a writable fd a directory cannot provide.
    #[cfg(unix)]
    fn native_sweep_age_dir(path: &Path) {
        use std::os::unix::ffi::OsStrExt;
        let seconds = (std::time::SystemTime::now() - std::time::Duration::from_secs(2 * 24 * 3600))
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_secs() as i64;
        let times = [
            libc::timespec {
                tv_sec: seconds,
                tv_nsec: 0,
            },
            libc::timespec {
                tv_sec: seconds,
                tv_nsec: 0,
            },
        ];
        let c_path = std::ffi::CString::new(path.as_os_str().as_bytes()).unwrap();
        // SAFETY: `c_path` is a live NUL-terminated string and `times` points
        // at two valid timespecs for the duration of the call.
        let result = unsafe { libc::utimensat(libc::AT_FDCWD, c_path.as_ptr(), times.as_ptr(), 0) };
        assert_eq!(
            result,
            0,
            "utimensat failed: {:?}",
            std::io::Error::last_os_error()
        );
    }

    /// Largest plausible pid: above the platform pid_max on macOS and Linux,
    /// so `kill(pid, 0)` reports ESRCH and the pid reads as dead.
    #[cfg(unix)]
    fn dead_test_pid() -> u32 {
        i32::MAX as u32
    }

    /// A syntactically valid cache-entry name (`{stem}-{len}-{modified}-v{fmt}-
    /// {64hex}-{64hex}`) so sweep fixtures stay deletion candidates; anything
    /// else under the root is foreign and must survive the sweep.
    #[cfg(unix)]
    fn native_sweep_entry_name(stem: &str) -> String {
        format!(
            "{stem}-1-1-v{NATIVE_GGUF_ASSETS_FORMAT}-{}-{}",
            "a".repeat(64),
            "b".repeat(64)
        )
    }

    // The std Mutex guard must stay held across the awaits below: it
    // serializes sidecar and sweep tests on other threads for the whole test,
    // and `#[tokio::test]`'s current-thread runtime cannot deadlock on it.
    #[allow(clippy::await_holding_lock)]
    #[cfg(unix)]
    #[tokio::test]
    async fn native_gguf_sweep_removes_stale_orphans_and_keeps_live_entries() {
        let _env_guard = sweep_env_lock().lock().unwrap();
        let root = NativeSweepTestDir::new("mixed");
        let input = root.source();
        let cache_root = root.path().join("cache");

        let live = prepare_qwen35_asset_dir_for_test(&input, &cache_root)
            .await
            .unwrap();

        // Orphan: gone source, aged marker → deleted on the next prepare.
        let orphan = cache_root.join(native_sweep_entry_name("orphan"));
        fs::create_dir_all(&orphan).unwrap();
        fs::write(orphan.join("model.safetensors"), b"x").unwrap();
        let orphan_marker = orphan.join(".complete");
        fs::write(
            &orphan_marker,
            format!(
                "format={NATIVE_GGUF_ASSETS_FORMAT}\nsource={}\nsource_identity_sha256=x\nsize=1\nmodified_ns=1\nassets_sha256=x\nlayout=tiled\ncompanion=none\ncompanion_sha256=none\ndtype=bf16\n",
                root.path().join("missing.gguf").display()
            ),
        )
        .unwrap();
        native_sweep_age_file(&orphan_marker);

        // Orphan whose source is gone but still fresh: the mtime grace keeps it.
        let fresh_orphan = cache_root.join(native_sweep_entry_name("fresh-orphan"));
        fs::create_dir_all(&fresh_orphan).unwrap();
        fs::write(
            fresh_orphan.join(".complete"),
            format!(
                "format={NATIVE_GGUF_ASSETS_FORMAT}\nsource={}\nsource_identity_sha256=x\nsize=1\nmodified_ns=1\nassets_sha256=x\nlayout=tiled\ncompanion=none\ncompanion_sha256=none\ndtype=bf16\n",
                root.path().join("missing-fresh.gguf").display()
            ),
        )
        .unwrap();

        // Legacy v7 weight entries are stale once aged.
        let outdated = cache_root.join(native_sweep_entry_name("outdated").replace(
            &format!("-v{NATIVE_GGUF_ASSETS_FORMAT}-"),
            &format!("-v{}-", NATIVE_GGUF_ASSETS_FORMAT - 1),
        ));
        fs::create_dir_all(&outdated).unwrap();
        let outdated_marker = outdated.join(".complete");
        fs::write(&outdated_marker, native_sweep_marker(&input, 7, None, true)).unwrap();
        native_sweep_age_file(&outdated_marker);

        // Pre-fix marker without `companion=`: unverifiable → stale once aged.
        let unverifiable = cache_root.join(native_sweep_entry_name("unverifiable"));
        fs::create_dir_all(&unverifiable).unwrap();
        let unverifiable_marker = unverifiable.join(".complete");
        fs::write(
            &unverifiable_marker,
            native_sweep_marker(&input, NATIVE_GGUF_ASSETS_FORMAT, None, false),
        )
        .unwrap();
        native_sweep_age_file(&unverifiable_marker);

        // Fully valid aged entry stays: a healthy cache is never swept.
        let healthy = cache_root.join(native_sweep_entry_name("healthy"));
        fs::create_dir_all(&healthy).unwrap();
        let healthy_marker = healthy.join(".complete");
        fs::write(
            &healthy_marker,
            native_sweep_marker(&input, NATIVE_GGUF_ASSETS_FORMAT, None, true),
        )
        .unwrap();
        native_sweep_age_file(&healthy_marker);

        // Marker-less aged entry: stale, and its lock file is free.
        let markerless = cache_root.join(native_sweep_entry_name("markerless"));
        fs::create_dir_all(&markerless).unwrap();
        fs::write(markerless.join("model.safetensors"), b"x").unwrap();
        native_sweep_age_dir(&markerless);

        // Stale entry whose lock is held by a live writer: skipped.
        let held_name = native_sweep_entry_name("held");
        let held = cache_root.join(&held_name);
        fs::create_dir_all(&held).unwrap();
        let held_marker = held.join(".complete");
        fs::write(
            &held_marker,
            format!(
                "format={NATIVE_GGUF_ASSETS_FORMAT}\nsource={}\nsource_identity_sha256=x\nsize=1\nmodified_ns=1\nassets_sha256=x\nlayout=tiled\ncompanion=none\ncompanion_sha256=none\ndtype=bf16\n",
                root.path().join("missing-held.gguf").display()
            ),
        )
        .unwrap();
        native_sweep_age_file(&held_marker);
        let held_lock =
            Qwen35NativeCacheLock::acquire(&cache_root.join(format!(".{held_name}.lock"))).unwrap();

        // Leftovers: dead-pid staging + write probe removed; live-pid and
        // fresh leftovers kept; a finished assets sidecar is never an orphan.
        // Suffixes must be producer-valid v4 simple uuids (version nibble at
        // index 12 = '4', variant nibble at index 16 in 89ab).
        let dead_staging = cache_root.join(format!(
            ".{}.staging-{}-{}",
            native_sweep_entry_name("dead"),
            dead_test_pid(),
            "dddddddddddd4dddaddddddddddddddd"
        ));
        fs::create_dir_all(&dead_staging).unwrap();
        let live_staging = cache_root.join(format!(
            ".{}.staging-{}-{}",
            native_sweep_entry_name("live"),
            std::process::id(),
            "eeeeeeeeeeee4eee8eeeeeeeeeeeeeee"
        ));
        fs::create_dir_all(&live_staging).unwrap();
        // A live-pid staging dir WITH `.complete` is a load output an
        // in-process model reopens later: the registry lease keeps it while
        // the pid lives — once released it is reclaimable debris.
        let live_staging_complete = cache_root.join(format!(
            ".{}.staging-{}-{}",
            native_sweep_entry_name("livedone"),
            std::process::id(),
            "aaaaaaaaaaaa4aaa8aaaaaaaaaaaaaaa"
        ));
        fs::create_dir_all(&live_staging_complete).unwrap();
        fs::write(live_staging_complete.join(".complete"), b"marker").unwrap();
        native_sweep_age_dir(&live_staging_complete);
        native_gguf_lease_in_use(&cache_root, &live_staging_complete, None);
        // A live-pid staging dir WITHOUT `.complete` and older than the
        // grace is mid-write/failed debris: still deleted.
        let live_staging_debris = cache_root.join(format!(
            ".{}.staging-{}-{}",
            native_sweep_entry_name("debris"),
            std::process::id(),
            "bbbbbbbbbbbb4bbb8bbbbbbbbbbbbbbb"
        ));
        fs::create_dir_all(&live_staging_debris).unwrap();
        native_sweep_age_dir(&live_staging_debris);
        // Staging dirs the producer cannot emit are foreign and never
        // removed: a malformed embedded key, a missing uuid suffix, or a
        // dead pid followed by trailing junk after the uuid.
        let foreign_staging = cache_root.join(format!(".mybackup.staging-{}", dead_test_pid()));
        fs::create_dir_all(&foreign_staging).unwrap();
        native_sweep_age_dir(&foreign_staging);
        let foreign_staging_nouuid = cache_root.join(format!(
            ".{}.staging-{}",
            native_sweep_entry_name("nouuid"),
            dead_test_pid()
        ));
        fs::create_dir_all(&foreign_staging_nouuid).unwrap();
        native_sweep_age_dir(&foreign_staging_nouuid);
        let foreign_staging_extra = cache_root.join(format!(
            ".{}.staging-{}-{}-extra",
            native_sweep_entry_name("extra"),
            dead_test_pid(),
            "ffffffffffff4fff8fffffffffffffff"
        ));
        fs::create_dir_all(&foreign_staging_extra).unwrap();
        native_sweep_age_dir(&foreign_staging_extra);
        // pid 0 reads as dead on Unix, and process::id() never emits it (or
        // leading-zero renderings) — both stay foreign, never swept.
        let foreign_staging_pid0 = cache_root.join(format!(
            ".{}.staging-{}",
            native_sweep_entry_name("pidzero"),
            "0-dddddddddddd4dddaddddddddddddddd"
        ));
        fs::create_dir_all(&foreign_staging_pid0).unwrap();
        native_sweep_age_dir(&foreign_staging_pid0);
        let foreign_staging_lead0 = cache_root.join(format!(
            ".{}.staging-0{}-{}",
            native_sweep_entry_name("leadzero"),
            dead_test_pid(),
            "dddddddddddd4dddaddddddddddddddd"
        ));
        fs::create_dir_all(&foreign_staging_lead0).unwrap();
        native_sweep_age_dir(&foreign_staging_lead0);
        // Pids above `pid_t::MAX` are foreign even though they parse as u32:
        // `kill(pid as pid_t, 0)` would probe a process group (negative pid)
        // or ESRCH a value no process can own, misreading a foreign dir as
        // dead writer debris. Neither `pid_t::MAX + 1` nor `u32::MAX` is a
        // writer pid.
        let foreign_staging_pidmax = cache_root.join(format!(
            ".{}.staging-{}-{}",
            native_sweep_entry_name("pidmax"),
            i32::MAX as u32 + 1,
            "cccccccccccc4ccc8ccccccccccccccc"
        ));
        fs::create_dir_all(&foreign_staging_pidmax).unwrap();
        native_sweep_age_dir(&foreign_staging_pidmax);
        let foreign_staging_pidu32max = cache_root.join(format!(
            ".{}.staging-{}-{}",
            native_sweep_entry_name("pidu32max"),
            u32::MAX,
            "bbbbbbbbbbbb4bbb8bbbbbbbbbbbbbbb"
        ));
        fs::create_dir_all(&foreign_staging_pidu32max).unwrap();
        native_sweep_age_dir(&foreign_staging_pidu32max);
        let dead_probe = cache_root.join(format!(
            ".write-probe-{}-{}",
            dead_test_pid(),
            "ffffffffffff4fff8fffffffffffffff"
        ));
        fs::write(&dead_probe, b"p").unwrap();
        let live_probe = cache_root.join(format!(
            ".write-probe-{}-{}",
            std::process::id(),
            "aaaaaaaaaaaa4aaa8aaaaaaaaaaaaaaa"
        ));
        fs::write(&live_probe, b"p").unwrap();
        // A probe whose uuid segment is malformed is foreign even when the
        // pid reads as dead.
        let foreign_probe = cache_root.join(format!(".write-probe-{}-x", dead_test_pid()));
        fs::write(&foreign_probe, b"p").unwrap();
        native_sweep_age_file(&foreign_probe);
        let assets_tmp =
            cache_root.join(".mlx-qwen4-assets-tmp-12345678-90ab-4def-8012-456789abcdef");
        fs::create_dir_all(&assets_tmp).unwrap();
        native_sweep_age_dir(&assets_tmp);
        // A FRESH assets temp whose v4 uuid starts with an all-decimal
        // segment must survive: that segment is not a pid (the name embeds
        // none) and must not bypass the mtime grace.
        let live_assets_tmp =
            cache_root.join(".mlx-qwen4-assets-tmp-99999999-aaaa-4aaa-8aaa-aaaaaaaaaaaa");
        fs::create_dir_all(&live_assets_tmp).unwrap();
        // Malformed asset-prefixed names are foreign tooling: never deleted
        // and never counted, however old.
        let foreign_assets = cache_root.join(format!("{NATIVE_GGUF_ASSETS_PREFIX}garbage"));
        fs::create_dir_all(&foreign_assets).unwrap();
        native_sweep_age_dir(&foreign_assets);
        let foreign_assets_tmp = cache_root.join(".mlx-qwen4-assets-tmp-not-a-uuid");
        fs::create_dir_all(&foreign_assets_tmp).unwrap();
        native_sweep_age_dir(&foreign_assets_tmp);
        // A hyphenated 8-4-4-4-12 shape that `Uuid::new_v4` cannot emit
        // (version nibble 'c', variant '8' present but version wrong) is
        // foreign too.
        let foreign_assets_tmp_v3 =
            cache_root.join(".mlx-qwen4-assets-tmp-12345678-90ab-cdef-0123-456789abcdef");
        fs::create_dir_all(&foreign_assets_tmp_v3).unwrap();
        native_sweep_age_dir(&foreign_assets_tmp_v3);
        let assets_sidecar =
            cache_root.join(format!("{NATIVE_GGUF_ASSETS_PREFIX}{}", "c".repeat(64)));
        fs::create_dir_all(&assets_sidecar).unwrap();
        fs::write(assets_sidecar.join("complete"), b"1").unwrap();
        native_sweep_age_file(&assets_sidecar.join("complete"));
        // An `assets-live` fallback is a load output: a live pid keeps it
        // while its lease reference stands, while a dead pid's copy is
        // orphaned debris either way.
        let live_assets = cache_root.join(format!(
            ".mlx-qwen4-assets-live-{}-{}",
            "e".repeat(64),
            std::process::id()
        ));
        fs::create_dir_all(&live_assets).unwrap();
        fs::write(live_assets.join("complete"), b"1").unwrap();
        native_sweep_age_dir(&live_assets);
        native_gguf_lease_in_use(&cache_root, &live_assets, None);
        let dead_assets_live = cache_root.join(format!(
            ".mlx-qwen4-assets-live-{}-{}",
            "f".repeat(64),
            dead_test_pid()
        ));
        fs::create_dir_all(&dead_assets_live).unwrap();
        fs::write(dead_assets_live.join("complete"), b"1").unwrap();
        // A second-generation live dir (`-g{n}`) from a dead pid is swept
        // exactly like the base name; a live-pid generation stays.
        let dead_assets_live_gen = cache_root.join(format!(
            ".mlx-qwen4-assets-live-{}-{}-g3",
            "c".repeat(64),
            dead_test_pid()
        ));
        fs::create_dir_all(&dead_assets_live_gen).unwrap();
        fs::write(dead_assets_live_gen.join("complete"), b"1").unwrap();
        let live_assets_live_gen = cache_root.join(format!(
            ".mlx-qwen4-assets-live-{}-{}-g2",
            "e".repeat(64),
            std::process::id()
        ));
        fs::create_dir_all(&live_assets_live_gen).unwrap();
        fs::write(live_assets_live_gen.join("complete"), b"1").unwrap();
        native_sweep_age_dir(&live_assets_live_gen);
        native_gguf_lease_in_use(&cache_root, &live_assets_live_gen, None);
        // Malformed `assets-live` suffixes are foreign and kept either way.
        let foreign_assets_live = cache_root.join(".mlx-qwen4-assets-live-garbage-123");
        fs::create_dir_all(&foreign_assets_live).unwrap();
        native_sweep_age_dir(&foreign_assets_live);
        // `assets-live` pids beyond `pid_t::MAX` are foreign for the same
        // reason as the staging names above — without the bound the first
        // would read as a dead pid and be removed unconditionally.
        let foreign_assets_live_pidmax = cache_root.join(format!(
            ".mlx-qwen4-assets-live-{}-{}",
            "d".repeat(64),
            i32::MAX as u32 + 1
        ));
        fs::create_dir_all(&foreign_assets_live_pidmax).unwrap();
        fs::write(foreign_assets_live_pidmax.join("complete"), b"1").unwrap();
        let foreign_assets_live_pidu32max = cache_root.join(format!(
            ".mlx-qwen4-assets-live-{}-{}",
            "a".repeat(64),
            u32::MAX
        ));
        fs::create_dir_all(&foreign_assets_live_pidu32max).unwrap();
        fs::write(foreign_assets_live_pidu32max.join("complete"), b"1").unwrap();
        native_sweep_age_dir(&foreign_assets_live_pidu32max);
        // A write probe with an out-of-`pid_t` pid is foreign too.
        let foreign_probe_pidu32max = cache_root.join(format!(
            ".write-probe-{}-{}",
            u32::MAX,
            "9999999999994999899999999999999"
        ));
        fs::write(&foreign_probe_pidu32max, b"p").unwrap();
        native_sweep_age_file(&foreign_probe_pidu32max);
        // Unknown dot-directory: foreign tooling, never touched.
        let foreign = cache_root.join(".unrelated-tooling");
        fs::create_dir_all(&foreign).unwrap();
        native_sweep_age_dir(&foreign);
        // A markerless, aged plain directory whose name is NOT cache-key
        // shaped is foreign data (e.g. MLX_NATIVE_GGUF_CACHE_DIR pointed at
        // a shared dir): never deleted.
        let photos = cache_root.join("my-photos");
        fs::create_dir_all(&photos).unwrap();
        fs::write(photos.join("pic.jpg"), b"x").unwrap();
        native_sweep_age_dir(&photos);

        let prepared = prepare_qwen35_asset_dir_for_test(&input, &cache_root)
            .await
            .unwrap();
        assert_eq!(prepared, live, "the current cache must remain a hit");

        for gone in [
            &orphan,
            &outdated,
            &unverifiable,
            &markerless,
            &live_staging_debris,
            &dead_assets_live,
            &dead_assets_live_gen,
        ] {
            assert!(!gone.exists(), "{} should have been swept", gone.display());
        }
        for kept in [
            &live,
            &fresh_orphan,
            &healthy,
            &held,
            &live_staging,
            &live_staging_complete,
            &foreign_staging,
            &foreign_staging_nouuid,
            &foreign_staging_extra,
            &foreign_staging_pid0,
            &foreign_staging_lead0,
            &foreign_staging_pidmax,
            &foreign_staging_pidu32max,
            &live_probe,
            &foreign_probe,
            &foreign_probe_pidu32max,
            &live_assets_tmp,
            &foreign_assets,
            &foreign_assets_tmp,
            &foreign_assets_tmp_v3,
            &assets_sidecar,
            &live_assets,
            &live_assets_live_gen,
            &foreign_assets_live,
            &foreign_assets_live_pidmax,
            &foreign_assets_live_pidu32max,
            &foreign,
            &photos,
        ] {
            assert!(kept.exists(), "{} should have been kept", kept.display());
        }
        assert!(!dead_staging.exists());
        assert!(!dead_probe.exists());
        assert!(!assets_tmp.exists());
        assert!(
            cache_root.join(format!(".{held_name}.lock")).is_file(),
            "the entry lock file itself is never deleted"
        );
        drop(held_lock);
    }

    // Hold the sweep/sidecar test lock across awaits to serialize try-lock checks.
    #[allow(clippy::await_holding_lock)]
    #[cfg(unix)]
    #[tokio::test]
    async fn native_gguf_sweep_cache_hit_stamps_marker_recency() {
        let _env_guard = sweep_env_lock().lock().unwrap();
        let root = NativeSweepTestDir::new("stamp");
        let input = root.source();
        let cache_root = root.path().join("cache");

        let prepared = prepare_qwen35_asset_dir_for_test(&input, &cache_root)
            .await
            .unwrap();
        let marker = prepared.join(".complete");
        let old = std::time::SystemTime::now() - std::time::Duration::from_secs(3600);
        OpenOptions::new()
            .write(true)
            .open(&marker)
            .unwrap()
            .set_times(fs::FileTimes::new().set_modified(old))
            .unwrap();

        let hit = prepare_qwen35_asset_dir_for_test(&input, &cache_root)
            .await
            .unwrap();
        assert_eq!(hit, prepared);
        let stamped = fs::metadata(&marker).unwrap().modified().unwrap();
        assert!(
            stamped > old + std::time::Duration::from_secs(60),
            "a verified hit must refresh the stale-sweep recency grace"
        );
        let contents = fs::read_to_string(&marker).unwrap();
        assert!(contents.contains("companion=none\n"), "{contents}");
    }

    /// A recency snapshot taken before the entry flock cannot prove the
    /// entry is still dead: `native_gguf_locked_remove` must re-derive the
    /// verdict after the lock is won, so a `.complete` re-stamp from a
    /// concurrent cache hit keeps the entry.
    #[cfg(unix)]
    #[test]
    fn native_gguf_locked_remove_rechecks_recency_under_the_lock() {
        let root = NativeSweepTestDir::new("recheck");
        let cache_root = root.path().join("cache");
        fs::create_dir_all(&cache_root).unwrap();
        let key = native_sweep_entry_name("restamped");
        let entry = cache_root.join(&key);
        fs::create_dir_all(&entry).unwrap();
        // An aged stale-looking dir whose marker is FRESH — the state the
        // sweep would race into when a hit re-stamps between the snapshot
        // and the flock. The post-lock recheck must keep it.
        fs::write(entry.join("model.safetensors"), b"x").unwrap();
        fs::write(entry.join(".complete"), b"stale-shape").unwrap();
        native_sweep_age_dir(&entry);
        assert_eq!(
            native_gguf_locked_remove(&cache_root, &entry, &key, "test", |dir| {
                native_gguf_mtime_older(
                    native_gguf_object_recency(dir, ".complete"),
                    std::time::SystemTime::now(),
                )
            }),
            0
        );
        assert!(
            entry.exists(),
            "a freshly re-stamped entry survives removal"
        );
        // The same entry with the marker aged out is deletable.
        native_sweep_age_file(&entry.join(".complete"));
        assert!(
            native_gguf_locked_remove(&cache_root, &entry, &key, "test", |dir| {
                native_gguf_mtime_older(
                    native_gguf_object_recency(dir, ".complete"),
                    std::time::SystemTime::now(),
                )
            }) > 0
        );
        assert!(!entry.exists());
    }

    /// A published sidecar handed to a loaded model stays in use for the
    /// process lifetime because the model can reopen `tokenizer.json` lazily.
    #[cfg(unix)]
    #[test]
    fn native_gguf_in_use_sidecar_survives_locked_remove() {
        let root = NativeSweepTestDir::new("inuse");
        let cache_root = root.path().join("cache");
        fs::create_dir_all(&cache_root).unwrap();
        let name_a = format!("{NATIVE_GGUF_ASSETS_PREFIX}{}", "a".repeat(64));
        let name_b = format!("{NATIVE_GGUF_ASSETS_PREFIX}{}", "b".repeat(64));
        let dir_a = cache_root.join(&name_a);
        let dir_b = cache_root.join(&name_b);
        for (dir, marker) in [(&dir_a, "complete"), (&dir_b, "complete")] {
            fs::create_dir_all(dir).unwrap();
            fs::write(dir.join("tokenizer.json"), vec![0_u8; 1024]).unwrap();
            let marker = dir.join(marker);
            fs::write(&marker, b"1").unwrap();
            native_sweep_age_file(&marker);
        }
        assert!(native_gguf_lease_in_use(&cache_root, &dir_a, Some(&name_a)));
        assert!(native_gguf_in_use(&dir_a));
        assert!(!native_gguf_in_use(&dir_b));
        // locked_remove skips the leased dir before even trying the flock —
        // and on this platform the held LOCK_SH would defeat the EX try too.
        let still_stale = |_: &Path| true;
        assert_eq!(
            native_gguf_locked_remove(&cache_root, &dir_a, &name_a, "test", still_stale),
            0,
            "a leased in-use sidecar is never deleted"
        );
        assert!(dir_a.exists());
        // The unleased twin is deletable through the same path.
        assert!(native_gguf_locked_remove(&cache_root, &dir_b, &name_b, "test", still_stale) > 0);
        assert!(!dir_b.exists());
        // Releasing the lease makes the sidecar deletable.
        native_gguf_unlease_in_use(&dir_a);
        assert!(!native_gguf_in_use(&dir_a));
        assert!(native_gguf_locked_remove(&cache_root, &dir_a, &name_a, "test", still_stale) > 0);
        assert!(!dir_a.exists());
    }

    #[test]
    fn native_gguf_entry_names_require_the_cache_key_shape() {
        let digest_a = "a".repeat(64);
        let digest_b = "b".repeat(64);
        // Stems may contain hyphens; parse-from-the-right must still hold.
        for name in [
            format!("model-4096-1729-v7-{digest_a}-{digest_b}"),
            format!("a-b-c-1-1-v7-{digest_a}-{digest_b}"),
            // Older/newer format digits stay sweepable.
            format!("model-1-1-v3-{digest_a}-{digest_b}"),
            format!("model-1-1-v12-{digest_a}-{digest_b}"),
        ] {
            assert!(native_gguf_is_entry_name(&name), "{name}");
        }
        for name in [
            "my-photos".to_string(),
            String::new(),
            "-1-1-v7-aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa-bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb".to_string(),
            "model-1-1-v7-abc-def".to_string(),            // short digests
            "model-1-1-v7-AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA-bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb".to_string(), // uppercase hex
            format!("model-1-1-v-{digest_a}-{digest_b}"), // empty fmt digits
            "model-x-1-v7-aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa-bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb".to_string(), // non-digit len
            "model-1-x-v7-aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa-bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb".to_string(), // non-digit modified
            format!("model-1-1-7-{digest_a}-{digest_b}"),  // missing 'v'
            format!("model-1-1-v7-{digest_a}"),            // missing a digest
            // Stems the producer cannot emit: the strict tail still parses,
            // but `.`, unicode, or an overlong stem means foreign data.
            format!("report.txt-1-1-v7-{digest_a}-{digest_b}"),
            format!("mödel-1-1-v7-{digest_a}-{digest_b}"),
            format!("{}-1-1-v7-{digest_a}-{digest_b}", "m".repeat(33)),
        ] {
            assert!(!native_gguf_is_entry_name(&name), "{name}");
        }
    }

    /// Size accounting must never follow links: a symlink inside a cache
    /// object counts only its own link bytes, and a symlinked directory is
    /// never recursed — targets outside the cache root are not cache spend.
    #[cfg(unix)]
    #[test]
    fn native_gguf_path_bytes_never_follows_symlinks() {
        let root = NativeSweepTestDir::new("links");
        let outside = root.path().join("outside");
        fs::create_dir_all(&outside).unwrap();
        fs::write(outside.join("big.bin"), vec![0_u8; 1 << 20]).unwrap();
        let dir = root.path().join("entry");
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join("model.safetensors"), vec![0_u8; 64]).unwrap();
        std::os::unix::fs::symlink(outside.join("big.bin"), dir.join("linked.bin")).unwrap();
        std::os::unix::fs::symlink(&outside, dir.join("linked-dir")).unwrap();
        let link_bytes: u64 = ["linked.bin", "linked-dir"]
            .iter()
            .map(|name| fs::symlink_metadata(dir.join(name)).unwrap().len())
            .sum();
        assert_eq!(native_gguf_path_bytes(&dir), 64 + link_bytes);
        assert!(
            native_gguf_path_bytes(&dir) < 1 << 16,
            "a linked 1 MiB target was counted as cache spend"
        );
    }

    /// A damaged leased output is not replaced. The fresh staged assets are
    /// leased through the post-publish sweep and become reclaimable after the
    /// staging reference and the original keyed lease are released.
    #[allow(clippy::await_holding_lock)]
    #[cfg(unix)]
    #[tokio::test]
    async fn native_gguf_leased_output_staging_fallback_follows_lease() {
        let _env_guard = sweep_env_lock().lock().unwrap();
        let root = NativeSweepTestDir::new("leased-staging");
        let input = root.source();
        let cache_root = root.path().join("cache");

        let output_ckpt = prepare_gguf_assets_in(&input, NativeGgufFamily::Qwen35, &cache_root)
            .await
            .unwrap();
        let output = output_ckpt.asset_dir.clone();
        assert!(output_ckpt.leased);
        fs::remove_file(output.join("gguf-source.json")).unwrap();

        let fallback_ckpt = prepare_gguf_assets_in(&input, NativeGgufFamily::Qwen35, &cache_root)
            .await
            .unwrap();
        let staged = fallback_ckpt.asset_dir.clone();
        assert_ne!(staged, output);
        let name = staged.file_name().unwrap().to_str().unwrap();
        assert!(
            name.starts_with('.') && name.contains(NATIVE_GGUF_STAGING_INFIX),
            "a leased output must fall back to staging, got {}",
            staged.display()
        );
        assert!(staged.join("gguf-source.json").is_file());
        assert!(staged.join(".complete").is_file());
        assert!(output.is_dir());
        assert!(
            !output.join("gguf-source.json").exists(),
            "the damaged but leased output was replaced"
        );

        sweep_native_gguf_cache(&cache_root, "no-such-key");
        assert!(
            staged.join(".complete").is_file(),
            "a leased staging fallback must survive the sweep"
        );
        native_gguf_unlease_in_use(&staged);
        assert!(!native_gguf_in_use_dir(&staged));
        native_gguf_unlease_in_use(&output);
        assert!(
            sweep_until_removed(&cache_root, "no-such-key", &[&staged]),
            "an unleased staging fallback must be reclaimable"
        );
    }

    /// A task cancelled after provisional leasing but before the post-publish
    /// sweep must release that lease through `PreparedDirLease`'s Drop.
    #[allow(clippy::await_holding_lock)]
    #[cfg(unix)]
    #[tokio::test]
    async fn native_gguf_aborted_prepare_releases_provisional_lease() {
        let _env_guard = sweep_env_lock().lock().unwrap();
        let root = NativeSweepTestDir::new("abort-lease");
        let input = root.source();
        let cache_root = root.path().join("cache");

        let (at_pause, paused) = std::sync::mpsc::sync_channel::<()>(1);
        fs::create_dir_all(&cache_root).unwrap();
        *POST_LEASE_SWEEP_PAUSE
            .lock()
            .unwrap_or_else(|poison| poison.into_inner()) =
            Some((cache_root.canonicalize().unwrap(), at_pause));

        let prepare_input = input.clone();
        let prepare_root = cache_root.clone();
        let task = tokio::spawn(async move {
            prepare_qwen35_asset_dir_for_test(&prepare_input, &prepare_root).await
        });
        let reached = tokio::task::spawn_blocking(move || {
            paused.recv_timeout(std::time::Duration::from_secs(30))
        })
        .await
        .expect("pause waiter task failed");
        assert!(reached.is_ok(), "prepare must reach the post-lease pause");
        task.abort();
        let outcome = task.await;
        assert!(
            outcome
                .as_ref()
                .err()
                .is_some_and(|error| error.is_cancelled()),
            "the armed-lease abort must surface as a cancelled task: {outcome:?}"
        );

        let dir = fs::read_dir(&cache_root)
            .unwrap()
            .flatten()
            .map(|entry| entry.path())
            .find(|path| path.is_dir())
            .expect("the aborted prepare published or staged an asset dir");
        assert!(
            !native_gguf_in_use_dir(&dir),
            "an aborted prepare must not leave a registered lease"
        );
        assert!(
            native_gguf_in_use_delete_guard(&dir).is_some(),
            "the aborted prepare's delete guard must be winnable"
        );
    }

    /// Round-11 regression: a concurrent prepare's pre-mutex sweep can reach
    /// a completed staging dir while its own prepare has not leased it yet
    /// (macOS flock does not exclude same-process fds). The in-flight key
    /// registry is the gap's protection: a key mid-conversion keeps its
    /// completed-but-unleased staging output, and only disarming makes it
    /// reclaimable.
    #[allow(clippy::await_holding_lock)]
    #[cfg(unix)]
    #[tokio::test]
    async fn native_gguf_sweep_keeps_staging_of_in_flight_key() {
        let _env_guard = sweep_env_lock().lock().unwrap();
        let root = NativeSweepTestDir::new("in-flight");
        let cache_root = root.path().join("cache");
        fs::create_dir_all(&cache_root).unwrap();

        let entry = native_sweep_entry_name("inflight");
        let staged = cache_root.join(format!(
            ".{entry}.staging-{}-{}",
            std::process::id(),
            "bbbbbbbbbbb24bbb8bbbbbbbbbbbbbbb"
        ));
        fs::create_dir_all(&staged).unwrap();
        fs::write(staged.join(".complete"), b"marker").unwrap();

        let in_flight = InFlightPrepare::arm(entry.to_string());
        sweep_native_gguf_cache(&cache_root, "no-such-key");
        assert!(
            staged.exists(),
            "an in-flight key's completed staging dir must survive a sweep"
        );
        in_flight.disarm();
        assert!(
            sweep_until_removed(&cache_root, "no-such-key", &[&staged]),
            "once disarmed, the unleased staging dir is reclaimable"
        );
    }

    /// Same gate for the qwen4_exp tokenizer fallback: a live-pid
    /// `assets-live` dir whose last lease reference was released is swept;
    /// one that is still leased survives however old it is.
    #[allow(clippy::await_holding_lock)]
    #[cfg(unix)]
    #[tokio::test]
    async fn native_gguf_sweep_drops_unleased_assets_live_dir() {
        let _env_guard = sweep_env_lock().lock().unwrap();
        let root = NativeSweepTestDir::new("live-unlease");
        let cache_root = root.path().join("cache");
        fs::create_dir_all(&cache_root).unwrap();

        let still_leased = cache_root.join(format!(
            ".mlx-qwen4-assets-live-{}-{}",
            "a".repeat(64),
            std::process::id()
        ));
        fs::create_dir_all(&still_leased).unwrap();
        fs::write(still_leased.join("complete"), b"1").unwrap();
        native_sweep_age_dir(&still_leased);
        native_gguf_lease_in_use(&cache_root, &still_leased, None);

        let released = cache_root.join(format!(
            ".mlx-qwen4-assets-live-{}-{}",
            "b".repeat(64),
            std::process::id()
        ));
        fs::create_dir_all(&released).unwrap();
        fs::write(released.join("complete"), b"1").unwrap();
        native_sweep_age_dir(&released);
        native_gguf_lease_in_use(&cache_root, &released, None);
        native_gguf_unlease_in_use(&released);

        assert!(
            sweep_until_removed(&cache_root, "no-such-key", &[&released]),
            "a live-pid live dir whose lease was released is reclaimable"
        );
        assert!(still_leased.exists(), "a leased live dir must survive");
        native_gguf_unlease_in_use(&still_leased);
    }

    /// `Path::display` truncates at a newline and lossy-mangles non-UTF-8
    /// names, so a `source=` text field can point at a file that does not
    /// exist — the sweep would then delete a healthy entry as "source GGUF
    /// is gone". The `source_hex=` twin carries the raw bytes; a
    /// present-but-malformed hex field is a corrupt marker, not license to
    /// trust the lossy text.
    #[cfg(unix)]
    #[test]
    fn native_gguf_marker_hex_paths_survive_newline_source_names() {
        let root = NativeSweepTestDir::new("hex");
        let dir = root.path().join("model");
        fs::create_dir_all(&dir).unwrap();
        // macOS/Linux permit a newline in a filename; the legacy `source=`
        // line then ends mid-path.
        let source = dir.join("multi\nline.gguf");
        fs::write(&source, b"gguf").unwrap();
        let cache_root = root.path().join("cache");
        let entry = cache_root.join(native_sweep_entry_name("hexed"));
        fs::create_dir_all(&entry).unwrap();
        let canonical = source.canonicalize().unwrap();
        let meta = fs::metadata(&canonical).unwrap();
        let identity = source_file_identity_digest(&canonical, &meta);
        let assets = qwen35_native_asset_digest(canonical.parent().unwrap()).unwrap();
        let source_hex = native_gguf_hex_encode(&native_gguf_os_bytes(&canonical));
        let marker = format!(
            "format={NATIVE_GGUF_ASSETS_FORMAT}\nsource={}\nsource_hex={source_hex}\nsource_identity_sha256={identity}\nsize={}\nmodified_ns=1\nassets_sha256={assets}\nlayout=tiled\ncompanion=none\ncompanion_hex=none\ncompanion_sha256=none\ndtype=bf16\n",
            canonical.display(),
            meta.len(),
        );
        fs::write(entry.join(".complete"), &marker).unwrap();

        let mut digests = NativeGgufSweepDigests::default();
        assert_eq!(
            native_gguf_entry_stale_reason(&entry, &mut digests),
            None,
            "the hex field must verify the newline-bearing source path"
        );

        // Drop the hex twins: the truncated text field alone cannot verify.
        let text_only = marker
            .lines()
            .filter(|line| !line.contains("_hex="))
            .collect::<Vec<_>>()
            .join("\n")
            + "\n";
        fs::write(entry.join(".complete"), &text_only).unwrap();
        let mut digests = NativeGgufSweepDigests::default();
        assert_eq!(
            native_gguf_entry_stale_reason(&entry, &mut digests),
            Some("source GGUF is gone"),
            "the lossy text field alone truncates at the newline"
        );

        let corrupt = marker.replace(&format!("source_hex={source_hex}"), "source_hex=zz-not-hex");
        assert_ne!(corrupt, marker);
        fs::write(entry.join(".complete"), corrupt).unwrap();
        let mut digests = NativeGgufSweepDigests::default();
        assert_eq!(
            native_gguf_entry_stale_reason(&entry, &mut digests),
            Some("corrupt source_hex record"),
            "malformed hex fails closed instead of trusting the text field"
        );
    }

    /// A `source=` line carries raw path bytes, and marker fields are read
    /// first-match-wins: a source filename containing
    /// `\nsource_identity_sha256=…` would inject an authoritative-looking
    /// record ABOVE the real one and shadow it. The writer must omit the raw
    /// `source=` line whenever the path bytes contain a newline — the only
    /// byte that can forge a record — and order every authoritative field
    /// first regardless. The hex twin still verifies the real source.
    #[allow(clippy::await_holding_lock)]
    #[cfg(unix)]
    #[tokio::test]
    async fn native_gguf_marker_omits_raw_lines_that_could_inject_records() {
        let _env_guard = sweep_env_lock().lock().unwrap();
        let root = NativeSweepTestDir::new("inject");
        let input = root.source();
        let cache_root = root.path().join("cache");

        // Both a malformed and a valid-looking injected record in one name:
        // `source_hex=zz` (not hex) and a full-width sha256 of zeros.
        let hostile = input.with_file_name(format!(
            "weights\nsource_hex=zz\nsource_identity_sha256={}\ncompanion_hex=00.gguf",
            "0".repeat(64)
        ));
        fs::rename(&input, &hostile).unwrap();

        let prepared = prepare_qwen35_asset_dir_for_test(&hostile, &cache_root)
            .await
            .unwrap();
        let marker = fs::read_to_string(prepared.join(".complete")).unwrap();
        assert!(
            !marker.lines().any(|line| line.starts_with("source=")),
            "a newline-bearing source path must not emit a raw record:\n{marker}"
        );
        assert!(
            !marker.lines().any(|line| line.starts_with("companion="))
                || marker.lines().any(|line| line == "companion=none"),
            "only the `none` sentinel may appear as a raw companion line:\n{marker}"
        );
        // The only `source_hex=` line is the authoritative one — no injected
        // record can sit anywhere in the marker.
        assert_eq!(
            marker
                .lines()
                .filter(|line| line.starts_with("source_hex="))
                .count(),
            1,
            "{marker}"
        );
        let mut digests = NativeGgufSweepDigests::default();
        assert_eq!(
            native_gguf_entry_stale_reason(&prepared, &mut digests),
            None,
            "the real source still verifies through its hex twin"
        );
    }

    /// A keyed lease whose `.lease` sentinel cannot be opened fails closed:
    /// no registry entry, `false`, and the delete guard stays winnable —
    /// a registry-only entry would silently claim cross-process protection
    /// the model does not have.
    #[cfg(unix)]
    #[test]
    fn native_gguf_keyed_lease_fails_closed_on_unopenable_sentinel() {
        let _env_guard = sweep_env_lock().lock().unwrap();
        let root = NativeSweepTestDir::new("sentinel-fail-closed");
        let cache_root = root.path().join("cache");
        fs::create_dir_all(&cache_root).unwrap();

        let entry_name = native_sweep_entry_name("blocked");
        let output = cache_root.join(&entry_name);
        fs::create_dir_all(&output).unwrap();
        // A directory at the sentinel path: opening it for write fails.
        fs::create_dir_all(cache_root.join(native_gguf_lease_name(&entry_name))).unwrap();

        assert!(!native_gguf_lease_in_use(
            &cache_root,
            &output,
            Some(&entry_name)
        ));
        assert!(
            native_gguf_in_use_delete_guard(&output).is_some(),
            "a failed keyed lease must not leave a registry entry behind"
        );
    }

    /// Leases are refcounted: a racing second lease survives the first
    /// caller's release, so a failed recheck can never unpin a dir another
    /// load still owns.
    #[cfg(unix)]
    #[test]
    fn native_gguf_unlease_releases_one_reference_at_a_time() {
        let _env_guard = sweep_env_lock().lock().unwrap();
        let root = NativeSweepTestDir::new("lease-refcount");
        let cache_root = root.path().join("cache");
        fs::create_dir_all(&cache_root).unwrap();

        let entry_name = native_sweep_entry_name("refcounted");
        let output = cache_root.join(&entry_name);
        fs::create_dir_all(&output).unwrap();

        assert!(native_gguf_lease_in_use(
            &cache_root,
            &output,
            Some(&entry_name)
        ));
        assert!(native_gguf_lease_in_use(
            &cache_root,
            &output,
            Some(&entry_name)
        ));

        native_gguf_unlease_in_use(&output);
        assert!(
            native_gguf_in_use_delete_guard(&output).is_none(),
            "one released reference must keep the surviving lease"
        );

        native_gguf_unlease_in_use(&output);
        assert!(
            native_gguf_in_use_delete_guard(&output).is_some(),
            "the last released reference drops the lease"
        );
    }

    // ── MXFP8 (ggml type 43, llama.cpp PR #30817) ──────────────────────────

    unsafe extern "C" {
        fn dequantize_row_mxfp8(x: *const u8, y: *mut f32, k: i64);
        fn ggml_ref_e4m3_to_fp32(x: u8) -> f32;
    }

    fn mxfp8_c(blocks: &[u8]) -> Vec<f32> {
        let mut y = vec![0f32; blocks.len() / 33 * 32];
        // SAFETY: `blocks` holds whole 33-byte block_mxfp8 structs (alignment 1)
        // and `y` has 32 floats per block.
        unsafe { dequantize_row_mxfp8(blocks.as_ptr(), y.as_mut_ptr(), y.len() as i64) };
        y
    }

    fn deepseek_v41_fixture(name: &str) -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/deepseek-v41")
            .join(name)
    }

    /// Every E4M3 code under scales e in {0, 1, 120, 127, 134, 254, 255}:
    /// Rust == the vendored C reference and the oracle vectors (gguf-py)
    /// bit for bit, except NaN, where only NaN-ness is compared. e = 0xFF decodes the whole block to NaN.
    #[test]
    fn mxfp8_codes_match_c_reference_and_oracle_vectors() {
        let ops: serde_json::Value =
            serde_json::from_slice(&fs::read(deepseek_v41_fixture("ops.json")).unwrap()).unwrap();
        let blocks = ops["mxfp8_blocks"].as_array().unwrap();
        let mut seen: HashMap<u8, HashSet<u8>> = HashMap::new();
        let (mut values, mut nans) = (0usize, 0usize);
        for b in blocks {
            let e = b["e"].as_u64().unwrap() as u8;
            let codes: Vec<u8> = b["codes"]
                .as_array()
                .unwrap()
                .iter()
                .map(|c| c.as_u64().unwrap() as u8)
                .collect();
            let want: Vec<u32> = b["f32_bits"]
                .as_array()
                .unwrap()
                .iter()
                .map(|h| u32::from_str_radix(h.as_str().unwrap(), 16).unwrap())
                .collect();
            assert_eq!((codes.len(), want.len()), (32, 32));
            let mut raw = vec![e];
            raw.extend_from_slice(&codes);
            let mut rust = vec![0f32; 32];
            decode_mxfp8_rows(&raw, &mut rust).unwrap();
            let c = mxfp8_c(&raw);
            for j in 0..32 {
                // NaN sign / payload follows operand order (-NaN * NaN), not a value
                assert!(
                    rust[j].to_bits() == c[j].to_bits() || (rust[j].is_nan() && c[j].is_nan()),
                    "e {e} code {:#04x}: Rust {:#010x} vs C {:#010x}",
                    codes[j],
                    rust[j].to_bits(),
                    c[j].to_bits()
                );
                let w = f32::from_bits(want[j]);
                if w.is_nan() {
                    assert!(rust[j].is_nan(), "e {e} code {:#04x}: want NaN", codes[j]);
                    nans += 1;
                } else {
                    assert_eq!(rust[j].to_bits(), want[j], "e {e} code {:#04x}", codes[j]);
                }
                if e == 0xFF {
                    assert!(rust[j].is_nan(), "scale 0xFF must decode to NaN");
                }
                values += 1;
            }
            seen.entry(e).or_default().extend(codes);
        }
        for e in [0u8, 1, 127, 254, 255] {
            assert_eq!(
                seen.get(&e).map(HashSet::len),
                Some(256),
                "scale {e}: all 256 codes"
            );
        }
        for x in 0..=255u8 {
            let (r, c) = (e4m3_to_f32(x), unsafe { ggml_ref_e4m3_to_fp32(x) });
            assert_eq!(r.to_bits(), c.to_bits(), "e4m3 {x:#04x}");
        }
        assert_eq!(e8m0_to_f32(0).to_bits(), 0x0040_0000);
        assert_eq!(e8m0_to_f32(127), 1.0);
        assert_eq!(e8m0_to_f32(254).to_bits(), 0x7F00_0000);
        println!("mxfp8: {values} values ({nans} NaN) over scales {:?}", {
            let mut k: Vec<_> = seen.keys().copied().collect();
            k.sort_unstable();
            k
        });
    }

    #[test]
    fn mxfp8_type_geometry_and_refusals() {
        let t = GgufTensorType::from_u32(43).unwrap();
        assert_eq!(t, GgufTensorType::MXFP8);
        assert_eq!((t.type_size(), t.block_size(), t.name()), (33, 32, "MXFP8"));
        assert!(t.is_quantized());
        assert!(t.is_mlx_mxfp8_quantized());
        assert!(!t.is_mlx_affine_quantized() && !t.is_mlx_mxfp4_quantized());
        assert!(t.k_quant_format().is_none());
        let profile = SourceQuantProfile::for_gguf_type(t).expect("MXFP8 source quant profile");
        assert_eq!(
            (profile.bits, profile.group_size, profile.mode),
            (8, 32, "mxfp8")
        );
        assert!(symmetric_zero_point(t).is_none());
        assert!(GgufTensorType::recognized_list().contains("MXFP8(43)"));
        // the real engram table: [256, 768,022,850] -> 202,758,032,400 bytes
        let info = GgufTensorInfo {
            name: "per_layer_token_embd.weight".into(),
            n_dims: 2,
            dims: vec![256, 768_022_850],
            tensor_type: t,
            offset: 0,
        };
        assert!(is_gather_only_mxfp8(&info));
        let non_engram = GgufTensorInfo {
            name: "blk.20.ffn_down_exps.weight".into(),
            n_dims: 3,
            dims: vec![64, 64, 4],
            tensor_type: t,
            offset: 0,
        };
        assert!(!is_gather_only_mxfp8(&non_engram));
        assert_eq!(info.data_size().unwrap(), 202_758_032_400);
        let mut out = vec![0f32; 32];
        assert!(
            decode_mxfp8_rows(&[0u8; 32], &mut out).is_err(),
            "partial block"
        );
        assert!(
            decode_mxfp8_rows(&[0u8; 66], &mut out).is_err(),
            "wrong output length"
        );
    }

    struct NoRead;
    impl Read for NoRead {
        fn read(&mut self, _: &mut [u8]) -> std::io::Result<usize> {
            panic!("a gather-only MXFP8 tensor must be refused before any read")
        }
    }
    impl Seek for NoRead {
        fn seek(&mut self, _: SeekFrom) -> std::io::Result<u64> {
            panic!("a gather-only MXFP8 tensor must be refused before any seek")
        }
    }

    /// The tiny fixture's engram table: a whole-tensor load is refused before
    /// any byte is read, and its rows decode identically in Rust and C.
    #[test]
    fn mxfp8_tiny_engram_table_gather_only_and_rows_match_c() {
        let path = deepseek_v41_fixture("tiny-q8_0.gguf");
        let gguf = parse_gguf(&path).unwrap();
        let t = gguf
            .tensors
            .iter()
            .find(|t| t.name == "per_layer_token_embd.weight")
            .unwrap();
        assert_eq!(t.tensor_type, GgufTensorType::MXFP8);
        let Err(err) = load_gguf_tensor(&mut NoRead, &gguf, t, GgufLoadOptions::default()) else {
            panic!("a whole MXFP8 load must be refused");
        };
        assert!(err.reason.contains("gather-only"), "{}", err.reason);
        let bytes = fs::read(&path).unwrap();
        let start = (gguf.data_offset + t.offset) as usize;
        let raw = &bytes[start..start + t.data_size().unwrap() as usize];
        let mut rust = vec![0f32; raw.len() / 33 * 32];
        decode_mxfp8_rows(raw, &mut rust).unwrap();
        let c = mxfp8_c(raw);
        assert_eq!(rust.len() as u64, t.num_elements().unwrap());
        assert!(rust.iter().zip(&c).all(|(a, b)| a.to_bits() == b.to_bits()));
        assert!(rust.iter().all(|x| x.is_finite()));
        println!(
            "tiny engram table: {} rows x {} decoded, Rust == C",
            t.dims[1], t.dims[0]
        );
    }

    /// Real file, shard 1 KV only (F_NOCACHE): the GGUF-embedded `joyai-llm`
    /// tokenizer encodes 50 EN/ZH/JA/code/emoji/digit/special strings to the
    /// same ids as HF 1017 `tokenizer.json` (`DSV41_HF_TOKENIZER`) and as the
    /// python `tokenizers` run that wrote `DSV41_TOK_CASES`; its pre-tokenizer
    /// is HF's verbatim.
    #[test]
    #[ignore = "real DeepSeek-V4.1 shard 1 KV; DSV41_DIR, DSV41_HF_TOKENIZER, DSV41_TOK_CASES"]
    fn joyai_tokenizer_matches_hf() {
        let dir = PathBuf::from(std::env::var("DSV41_DIR").unwrap());
        let path = dir.join("DeepSeek-V4.1-Flash-1017-UD-Q4_K_XL-00001-of-00009.gguf");
        let file = crate::moe_stream::io::open_nocache(&path).unwrap();
        let g = parse_gguf_reader(std::io::BufReader::new(file)).unwrap();
        assert_eq!(
            g.metadata
                .get("tokenizer.ggml.pre")
                .and_then(GgufMetaValue::as_str),
            Some("joyai-llm")
        );
        let ours = embedded_gpt2_tokenizer_json(&g.metadata).unwrap().unwrap();
        let hf_path = std::env::var("DSV41_HF_TOKENIZER").unwrap();
        let hf_json: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&hf_path).unwrap()).unwrap();
        assert_eq!(
            ours["pre_tokenizer"], hf_json["pre_tokenizer"],
            "pre_tokenizer"
        );
        let ours = tokenizers::Tokenizer::from_bytes(serde_json::to_vec(&ours).unwrap()).unwrap();
        let hf = tokenizers::Tokenizer::from_file(&hf_path).unwrap();
        let (Some(GgufMetaValue::ArrayString(tokens)), Some(GgufMetaValue::ArrayI32(types))) = (
            g.metadata.get("tokenizer.ggml.tokens"),
            g.metadata.get("tokenizer.ggml.token_type"),
        ) else {
            panic!("tokenizer arrays");
        };
        let mut specials = 0;
        for (id, (t, ty)) in tokens.iter().zip(types).enumerate() {
            if matches!(*ty, 3 | 4) {
                assert_eq!(ours.token_to_id(t), Some(id as u32), "special {t:?}");
                assert_eq!(hf.token_to_id(t), Some(id as u32), "HF special {t:?}");
                specials += 1;
            }
        }
        assert_eq!(ours.get_vocab_size(true), hf.get_vocab_size(true));
        // USER_DEFINED rows decode like HF's (not skipped): the reasoning
        // split finds `</think>` in a skip-special decode.
        for (id, ty) in types.iter().enumerate() {
            if *ty == 4 {
                let ids = [id as u32];
                assert_eq!(
                    ours.decode(&ids, true).unwrap(),
                    hf.decode(&ids, true).unwrap(),
                    "decode {:?}",
                    tokens[id]
                );
            }
        }
        let think_end = ours.token_to_id("</think>").unwrap();
        let text = [
            ours.encode("reasoning", false).unwrap().get_ids(),
            &[think_end],
            ours.encode("answer", false).unwrap().get_ids(),
        ]
        .concat();
        assert_eq!(ours.decode(&text, true).unwrap(), "reasoning</think>answer");
        let cases: serde_json::Value = serde_json::from_slice(
            &std::fs::read(std::env::var("DSV41_TOK_CASES").unwrap()).unwrap(),
        )
        .unwrap();
        let cases = cases["cases"].as_array().unwrap();
        assert_eq!(cases.len(), 50);
        let mut n = 0;
        for c in cases {
            let text = c["text"].as_str().unwrap();
            let want: Vec<u32> = c["ids"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_u64().unwrap() as u32)
                .collect();
            let a = ours.encode(text, false).unwrap().get_ids().to_vec();
            let b = hf.encode(text, false).unwrap().get_ids().to_vec();
            assert_eq!(b, want, "HF (rust) vs python on {text:?}");
            assert_eq!(a, want, "GGUF-embedded vs HF on {text:?}");
            n += a.len();
        }
        println!("joyai tokenizer: {specials} special ids, 50 strings, {n} ids bitwise == HF 1017");
    }

    fn tiny_gpt2_metadata(pre: &str) -> HashMap<String, GgufMetaValue> {
        let strings =
            |v: &[&str]| GgufMetaValue::ArrayString(v.iter().map(|s| s.to_string()).collect());
        HashMap::from([
            (
                "tokenizer.ggml.model".to_string(),
                GgufMetaValue::String("gpt2".to_string()),
            ),
            (
                "tokenizer.ggml.pre".to_string(),
                GgufMetaValue::String(pre.to_string()),
            ),
            (
                "tokenizer.ggml.tokens".to_string(),
                strings(&["a", "b", "ab"]),
            ),
            (
                "tokenizer.ggml.token_type".to_string(),
                GgufMetaValue::ArrayI32(vec![1, 1, 1]),
            ),
            ("tokenizer.ggml.merges".to_string(), strings(&["a b"])),
        ])
    }

    /// `hy_v4` gets the joyai-llm pre-tokenizer (the same HF JSON); every other
    /// field of the synthesized tokenizer equals the joyai-llm one, and an
    /// unknown name still gets the GPT-2 default.
    #[test]
    fn hy_v4_pre_tokenizer_is_joyai() {
        let joyai: serde_json::Value = serde_json::from_str(JOYAI_LLM_PRE_TOKENIZER).unwrap();
        let hy = embedded_gpt2_tokenizer_json(&tiny_gpt2_metadata("hy_v4"))
            .unwrap()
            .unwrap();
        assert_eq!(hy["pre_tokenizer"], joyai);
        let ds = embedded_gpt2_tokenizer_json(&tiny_gpt2_metadata("joyai-llm"))
            .unwrap()
            .unwrap();
        assert_eq!(hy, ds);
        let other = embedded_gpt2_tokenizer_json(&tiny_gpt2_metadata("qwen2"))
            .unwrap()
            .unwrap();
        assert_ne!(other["pre_tokenizer"], joyai);
    }

    /// Real file, shard 1 KV only (F_NOCACHE): the GGUF-embedded `hy_v4`
    /// tokenizer encodes the 50 EN/ZH/JA/code/emoji/digit/special strings of
    /// `tests/fixtures/hy-v4-flash/tokenizer-cases.json` to the ids HF
    /// `tokenizer.json` gives (python `tokenizers` wrote them). The GGUF's
    /// marker rows end in `:6124c78e` where HF's end in `:opensource`, so HF
    /// reads every text and token with that suffix swapped.
    #[test]
    #[ignore = "real Hy4-flash shard 1 KV; HY4_DIR, HY4_HF_TOKENIZER"]
    fn hy4_tokenizer_matches_hf() {
        let dir = PathBuf::from(std::env::var("HY4_DIR").unwrap());
        let path = dir.join("Hy4-flash-Q4_K_M-00001-of-00002.gguf");
        let file = crate::moe_stream::io::open_nocache(&path).unwrap();
        let g = parse_gguf_reader(std::io::BufReader::new(file)).unwrap();
        assert_eq!(
            g.metadata
                .get("tokenizer.ggml.pre")
                .and_then(GgufMetaValue::as_str),
            Some("hy_v4")
        );
        let ours = embedded_gpt2_tokenizer_json(&g.metadata).unwrap().unwrap();
        let hf_path = std::env::var("HY4_HF_TOKENIZER").unwrap();
        let hf_json: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&hf_path).unwrap()).unwrap();
        assert_eq!(
            ours["pre_tokenizer"], hf_json["pre_tokenizer"],
            "pre_tokenizer"
        );
        let ours = tokenizers::Tokenizer::from_bytes(serde_json::to_vec(&ours).unwrap()).unwrap();
        let hf = tokenizers::Tokenizer::from_file(&hf_path).unwrap();
        let cases: serde_json::Value = serde_json::from_slice(
            &std::fs::read(
                PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                    .join("tests/fixtures/hy-v4-flash/tokenizer-cases.json"),
            )
            .unwrap(),
        )
        .unwrap();
        let gguf_suffix = cases["gguf_suffix"].as_str().unwrap();
        let hf_suffix = cases["hf_suffix"].as_str().unwrap();
        let to_hf = |text: &str| text.replace(gguf_suffix, hf_suffix);
        let (Some(GgufMetaValue::ArrayString(tokens)), Some(GgufMetaValue::ArrayI32(types))) = (
            g.metadata.get("tokenizer.ggml.tokens"),
            g.metadata.get("tokenizer.ggml.token_type"),
        ) else {
            panic!("tokenizer arrays");
        };
        let mut specials = 0;
        for (id, (t, ty)) in tokens.iter().zip(types).enumerate() {
            if matches!(*ty, 3 | 4) {
                assert_eq!(ours.token_to_id(t), Some(id as u32), "special {t:?}");
                assert_eq!(
                    hf.token_to_id(&to_hf(t)),
                    Some(id as u32),
                    "HF special {t:?}"
                );
                specials += 1;
            }
        }
        assert_eq!(ours.get_vocab_size(true), hf.get_vocab_size(true));
        for (id, ty) in types.iter().enumerate() {
            if *ty == 4 {
                let ids = [id as u32];
                assert_eq!(
                    to_hf(&ours.decode(&ids, true).unwrap()),
                    hf.decode(&ids, true).unwrap(),
                    "decode {:?}",
                    tokens[id]
                );
            }
        }
        let cases = cases["cases"].as_array().unwrap();
        assert_eq!(cases.len(), 50);
        let mut n = 0;
        for c in cases {
            let text = c["text"].as_str().unwrap();
            let want: Vec<u32> = c["ids"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_u64().unwrap() as u32)
                .collect();
            let a = ours.encode(text, false).unwrap().get_ids().to_vec();
            let b = hf.encode(to_hf(text), false).unwrap().get_ids().to_vec();
            assert_eq!(b, want, "HF (rust) vs python on {text:?}");
            assert_eq!(a, want, "GGUF-embedded vs HF on {text:?}");
            n += a.len();
        }
        println!("hy4 tokenizer: {specials} special ids, 50 strings, {n} ids bitwise == HF");
    }

    /// Real file, shard 1 KV only (F_NOCACHE): the Qwen3.8-Flash-Next
    /// (`qwen35` profile) tokenizer keeps every USER_DEFINED row in a
    /// skip-special decode (as HF's tokenizer.json does when
    /// `QWEN38_HF_TOKENIZER` names one), drops the CONTROL rows, and renders
    /// the GGUF's own template with tools to the same ids as the all-special
    /// build. HF is compared on USER_DEFINED rows only: llama.cpp's converter
    /// types every `<|...|>` row CONTROL, also those HF keeps (`<|fim_*|>`).
    #[test]
    #[ignore = "real Qwen3.8-Flash-Next shard 1 KV; QWEN4_GGUF_SHARD1, optional QWEN38_HF_TOKENIZER"]
    fn qwen4_gguf_tokenizer_keeps_user_defined_tags() {
        let path = PathBuf::from(std::env::var("QWEN4_GGUF_SHARD1").unwrap());
        let file = crate::moe_stream::io::open_nocache(&path).unwrap();
        let g = parse_gguf_reader(std::io::BufReader::new(file)).unwrap();
        assert_eq!(
            g.metadata
                .get("tokenizer.ggml.pre")
                .and_then(GgufMetaValue::as_str),
            Some("qwen35")
        );
        let json = embedded_gpt2_tokenizer_json(&g.metadata).unwrap().unwrap();
        let ours = tokenizers::Tokenizer::from_bytes(serde_json::to_vec(&json).unwrap()).unwrap();
        let (Some(GgufMetaValue::ArrayString(tokens)), Some(GgufMetaValue::ArrayI32(types))) = (
            g.metadata.get("tokenizer.ggml.tokens"),
            g.metadata.get("tokenizer.ggml.token_type"),
        ) else {
            panic!("tokenizer arrays");
        };
        for (tag, id) in [
            ("<tool_call>", 248058),
            ("</tool_call>", 248059),
            ("<think>", 248068),
            ("</think>", 248069),
        ] {
            assert_eq!(ours.token_to_id(tag), Some(id), "{tag}");
            assert_eq!(ours.encode(tag, false).unwrap().get_ids(), &[id], "{tag}");
            assert_eq!(ours.decode(&[id], true).unwrap(), tag);
        }
        assert_eq!(ours.decode(&[248046], true).unwrap(), "");
        let hf = std::env::var("QWEN38_HF_TOKENIZER")
            .ok()
            .map(|p| tokenizers::Tokenizer::from_file(p).unwrap());
        let (mut user_defined, mut control) = (0, 0);
        for (id, ty) in types.iter().enumerate() {
            let ids = [id as u32];
            match *ty {
                4 => {
                    assert_eq!(ours.decode(&ids, true).unwrap(), tokens[id]);
                    if let Some(hf) = &hf {
                        assert_eq!(
                            hf.decode(&ids, true).unwrap(),
                            tokens[id],
                            "HF decode {:?}",
                            tokens[id]
                        );
                    }
                    user_defined += 1;
                }
                3 => {
                    assert_eq!(ours.decode(&ids, true).unwrap(), "", "{}", tokens[id]);
                    control += 1;
                }
                _ => {}
            }
        }
        let Some(GgufMetaValue::String(template)) = g.metadata.get("tokenizer.chat_template")
        else {
            panic!("chat template");
        };
        let messages: Vec<crate::tokenizer::ChatMessage> = serde_json::from_value(serde_json::json!([
            {"role": "system", "content": "Small helper desk."},
            {"role": "user", "content": "Search the web for the release date of the Foobar 9 phone."},
            {"role": "assistant", "content": "", "reasoning_content": "Search first.",
             "tool_calls": [{"id": "c1", "name": "web_search", "arguments": "{\"query\":\"Foobar 9 release date\"}"}]},
            {"role": "tool", "tool_call_id": "c1", "content": "No results."}
        ]))
        .unwrap();
        let tools: Vec<crate::tokenizer::ToolDefinition> = serde_json::from_value(serde_json::json!([
            {"type": "function", "function": {"name": "web_search", "description": "Search the web.",
             "parameters": {"type": "object", "properties": "{\"query\":{\"type\":\"string\"}}", "required": ["query"]}}}
        ]))
        .unwrap();
        let render = |tokenizer: tokenizers::Tokenizer| {
            crate::tokenizer::Qwen3Tokenizer::from_tokenizer(tokenizer, Some(template.clone()))
                .unwrap()
                .apply_chat_template_sync(&messages, Some(true), Some(&tools), Some(true), false)
                .unwrap()
        };
        let ids = render(ours);
        assert_eq!(ids, render(all_added_special(&json)));
        assert!(ids.contains(&248058) && ids.contains(&248069));
        println!(
            "qwen4 GGUF tokenizer: {user_defined} USER_DEFINED rows kept, {control} CONTROL rows dropped, \
             rendered tool prompt {} ids identical under both flag rules, HF compared: {}",
            ids.len(),
            hf.is_some()
        );
    }

    #[test]
    fn check_gguf_headers_reads_header_only_copies() {
        use crate::utils::gguf_test_fixtures::{GgufParts, split_import_fixture, write_split_gguf};
        let work = std::env::temp_dir().join(format!("gguf-headers-{}", uuid::Uuid::new_v4()));
        let full = write_import_fixture("qwen35-dense-untied", &work.join("full")).main;
        let mut case = 0;
        let mut check = |files: &[PathBuf]| -> Result<()> {
            case += 1;
            let dir = work.join(format!("target-{case}"));
            fs::create_dir_all(&dir).unwrap();
            for file in files {
                let header = parse_gguf(file).unwrap();
                let bytes = fs::read(file).unwrap();
                fs::write(
                    dir.join(file.file_name().unwrap()),
                    &bytes[..header.data_offset as usize],
                )
                .unwrap();
            }
            check_gguf_headers(dir.to_string_lossy().into_owned())
        };
        let err = |r: Result<()>| match r {
            Ok(()) => panic!("expected a refusal"),
            Err(e) => e.reason,
        };

        check(std::slice::from_ref(&full)).unwrap();
        let parts = split_import_fixture(&full, &work.join("split"), "m", 3);
        check(&parts).unwrap();
        let text = err(check(&[parts[0].clone(), parts[2].clone()]));
        assert!(text.contains("not the parts of one split GGUF"), "{text}");
        let text = err(check(&parts[..1]));
        assert!(text.contains("part 1 of a split GGUF of 3 parts"), "{text}");

        let mut bias = GgufParts::read(&full);
        bias.add_tensor("blk.1.attn_q.bias", &[512], GgufTensorType::F32);
        let biased = work.join("bias.gguf");
        bias.write(&biased);
        let text = err(check(std::slice::from_ref(&biased)));
        assert!(text.contains("attn_q.bias (unused) in 1 layer"), "{text}");

        let text = err(check(&[full.clone(), biased.clone()]));
        assert!(text.contains("holds more than one GGUF"), "{text}");

        let llama = work.join("llama.gguf");
        let tensor = vec![0u8; 32];
        let second = vec![0u8; 64];
        let llama_tensors: [(&str, &[u64], GgufTensorType, &[u8]); 2] = [
            ("a.weight", &[8], GgufTensorType::F32, &tensor),
            ("b.weight", &[16], GgufTensorType::F32, &second),
        ];
        fs::write(
            &llama,
            build_minimal_gguf(
                &[(
                    "general.architecture",
                    GgufMetaValue::String("llama".into()),
                )],
                &llama_tensors,
            ),
        )
        .unwrap();
        check(std::slice::from_ref(&llama)).unwrap();

        // Alignment 64 over offsets the writer aligned to 32: b.weight sits at 32.
        let misaligned = work.join("misaligned.gguf");
        fs::write(
            &misaligned,
            build_minimal_gguf(
                &[
                    (
                        "general.architecture",
                        GgufMetaValue::String("qwen35".into()),
                    ),
                    ("general.alignment", GgufMetaValue::Uint32(64)),
                ],
                &llama_tensors,
            ),
        )
        .unwrap();
        let dir = work.join("misaligned");
        fs::create_dir_all(&dir).unwrap();
        fs::rename(&misaligned, dir.join("misaligned.gguf")).unwrap();
        let text = err(check_gguf_headers(dir.to_string_lossy().into_owned()));
        assert!(
            text.contains("tensor data is misaligned: b.weight"),
            "{text}"
        );

        let gemma = write_split_gguf(
            &work.join("gemma"),
            "g",
            &[(
                "general.architecture",
                GgufMetaValue::String("gemma4".into()),
            )],
            &[("a.weight", &[4]), ("b.weight", &[4])],
            true,
        );
        let text = err(check(&gemma));
        assert!(text.contains("part 1 of a split GGUF of 2 parts"), "{text}");
        fs::remove_dir_all(&work).ok();
    }

    #[test]
    fn parse_gguf_refuses_what_splash_refuses() {
        let tensor = vec![0u8; 32];
        let parse = |metadata: &[(&str, GgufMetaValue)], dims: &[u64], ty: GgufTensorType| {
            let bytes = build_minimal_gguf(metadata, &[("t.weight", dims, ty, &tensor)]);
            match parse_gguf_reader(std::io::Cursor::new(bytes)) {
                Ok(_) => String::new(),
                Err(e) => e.reason,
            }
        };
        assert_eq!(parse(&[], &[8], GgufTensorType::F32), "");
        assert!(parse(&[], &[0, 8], GgufTensorType::F32).contains("zero tensor dimension"));
        assert!(parse(&[], &[1, 1, 1, 1, 8], GgufTensorType::F32).contains("invalid tensor rank"));
        assert!(parse(&[], &[16], GgufTensorType::Q8_0).contains("not block aligned"));
        for alignment in [0, 48, 131072] {
            let text = parse(
                &[("general.alignment", GgufMetaValue::Uint32(alignment))],
                &[8],
                GgufTensorType::F32,
            );
            assert!(
                text.contains("invalid GGUF alignment"),
                "{alignment}: {text}"
            );
        }
        let twice = parse(
            &[
                ("general.name", GgufMetaValue::String("a".into())),
                ("general.name", GgufMetaValue::String("b".into())),
            ],
            &[8],
            GgufTensorType::F32,
        );
        assert!(
            twice.contains("duplicate GGUF metadata key: general.name"),
            "{twice}"
        );
        let doubled = build_minimal_gguf(
            &[],
            &[
                ("t.weight", &[8], GgufTensorType::F32, &tensor),
                ("t.weight", &[8], GgufTensorType::F32, &tensor),
            ],
        );
        let text = parse_gguf_reader(std::io::Cursor::new(doubled))
            .unwrap_err()
            .reason;
        assert!(text.contains("duplicate GGUF tensor: t.weight"), "{text}");

        let mut many = build_minimal_gguf(&[], &[]);
        many[8..16].copy_from_slice(&16385u64.to_le_bytes());
        let text = parse_gguf_reader(std::io::Cursor::new(many))
            .unwrap_err()
            .reason;
        assert!(text.contains("implausible GGUF header counts"), "{text}");

        // A part of no tensors that ends at its header has its data there.
        let bare = build_minimal_gguf(&[], &[])[..24].to_vec();
        let end = bare.len() as u64;
        let header = parse_gguf_reader(std::io::Cursor::new(bare)).unwrap();
        assert_eq!(header.data_offset, end);
    }

    #[test]
    fn parse_gguf_reads_bool_arrays() {
        let pattern = vec![false, true, true, false, true];
        let bytes = build_minimal_gguf(
            &[
                (
                    "test.sliding_window_pattern",
                    GgufMetaValue::ArrayBool(pattern.clone()),
                ),
                ("test.empty_bools", GgufMetaValue::ArrayBool(Vec::new())),
                ("test.flag", GgufMetaValue::Bool(true)),
                ("test.ints", GgufMetaValue::ArrayU32(vec![1, 0])),
            ],
            &[],
        );
        let parsed = parse_gguf_reader(std::io::Cursor::new(bytes)).unwrap();
        assert_eq!(
            parsed
                .metadata
                .get("test.sliding_window_pattern")
                .and_then(GgufMetaValue::as_bool_array),
            Some(pattern.as_slice())
        );
        assert_eq!(
            parsed
                .metadata
                .get("test.empty_bools")
                .and_then(GgufMetaValue::as_bool_array),
            Some(&[][..])
        );
        assert_eq!(
            parsed
                .metadata
                .get("test.flag")
                .and_then(GgufMetaValue::as_bool_array),
            None
        );
        assert_eq!(
            parsed
                .metadata
                .get("test.ints")
                .and_then(GgufMetaValue::as_bool_array),
            None
        );

        // Verify non-0/1 payload bytes in a GGUF T_BOOL (7) array decode as `byte != 0`.
        let mut raw = Vec::new();
        raw.extend_from_slice(&GGUF_MAGIC.to_le_bytes());
        raw.extend_from_slice(&GGUF_VERSION_3.to_le_bytes());
        raw.extend_from_slice(&0u64.to_le_bytes()); // tensor_count
        raw.extend_from_slice(&1u64.to_le_bytes()); // metadata_kv_count
        let key = b"test.raw_bools";
        raw.extend_from_slice(&(key.len() as u64).to_le_bytes());
        raw.extend_from_slice(key);
        raw.extend_from_slice(&(GgufValueType::Array as u32).to_le_bytes());
        raw.extend_from_slice(&(GgufValueType::Bool as u32).to_le_bytes());
        raw.extend_from_slice(&4u64.to_le_bytes());
        raw.extend_from_slice(&[0u8, 1u8, 2u8, 0xffu8]);
        let raw_parsed = parse_gguf_reader(std::io::Cursor::new(raw)).unwrap();
        assert_eq!(
            raw_parsed
                .metadata
                .get("test.raw_bools")
                .and_then(GgufMetaValue::as_bool_array),
            Some(&[false, true, true, true][..])
        );
    }

    /// The sweep checks every part a split entry's marker lists: a healthy
    /// aged split entry stays, and one whose later part is gone is stale.
    #[allow(clippy::await_holding_lock)]
    #[tokio::test]
    async fn sweep_reads_every_part_of_a_split_entry() {
        use crate::utils::gguf_test_fixtures::split_import_fixture;
        let _env_guard = sweep_env_lock().lock().unwrap();
        let work = std::env::temp_dir().join(format!("gguf-split-sweep-{}", uuid::Uuid::new_v4()));
        let one = write_import_fixture("qwen35-dense-untied", &work.join("one"));
        let parts = split_import_fixture(&one.main, &work.join("split"), "m", 3);
        let ckpt = prepare_gguf_assets_in(&parts[0], NativeGgufFamily::Qwen35, &work.join("cache"))
            .await
            .unwrap_or_else(|e| panic!("{}", e.reason));
        let marker = fs::read_to_string(ckpt.asset_dir.join(".complete")).unwrap();
        assert_eq!(
            marker
                .lines()
                .filter(|l| l.starts_with("part_hex="))
                .count(),
            2,
            "{marker}"
        );
        assert_eq!(
            native_gguf_entry_stale_reason(&ckpt.asset_dir, &mut NativeGgufSweepDigests::default()),
            None,
            "a healthy split entry"
        );
        fs::remove_file(&parts[2]).unwrap();
        assert_eq!(
            native_gguf_entry_stale_reason(&ckpt.asset_dir, &mut NativeGgufSweepDigests::default()),
            Some("source GGUF is gone"),
        );
        native_gguf_unlease_in_use(&ckpt.asset_dir);
        fs::remove_dir_all(&work).ok();
    }

    #[test]
    fn nvfp4_type_geometry_repack_and_profile() {
        let t = GgufTensorType::from_u32(40).expect("GGML type 40 is NVFP4");
        assert_eq!(t, GgufTensorType::NVFP4);
        assert_eq!((t.type_size(), t.block_size(), t.name()), (36, 64, "NVFP4"));
        assert!(t.is_quantized());
        assert!(t.is_mlx_nvfp4_quantized());
        assert!(!t.is_mlx_affine_quantized() && !t.is_mlx_mxfp4_quantized());
        assert!(t.k_quant_format().is_none());
        assert!(symmetric_zero_point(t).is_none());
        assert!(GgufTensorType::recognized_list().contains("NVFP4(40)"));

        let mut block = [0u8; 36];
        block[0..4].copy_from_slice(&[0x38, 0x40, 0x30, 0x48]);
        let mut expected_codes = [0u32; 64];
        for s in 0..4 {
            for j in 0..8 {
                let lo = ((s * 16 + j) * 3 + 1) % 16;
                let hi = ((s * 16 + j + 8) * 3 + 1) % 16;
                expected_codes[s * 16 + j] = lo as u32;
                expected_codes[s * 16 + j + 8] = hi as u32;
                block[4 + s * 8 + j] = (lo as u8) | ((hi as u8) << 4);
            }
        }
        let mut words = [0u32; 8];
        let mut scales = [0u8; 4];
        nvfp4_repack_block(&block, &mut words, &mut scales);
        assert_eq!(scales, [0x38, 0x40, 0x30, 0x48]);
        assert_eq!(unpack_lsb_codes(&words, 4, 64), expected_codes.to_vec());

        // Verify load_quantized_tensor produces weight [1, 8] uint32 + scales [1, 4] uint8, no biases.
        let info = GgufTensorInfo {
            name: "test.weight".to_string(),
            n_dims: 2,
            dims: vec![64, 1],
            tensor_type: GgufTensorType::NVFP4,
            offset: 0,
        };
        let gguf = GgufFile {
            version: 3,
            tensor_count: 1,
            metadata: HashMap::new(),
            tensors: vec![info.clone()],
            alignment: 32,
            data_offset: 0,
        };
        let loaded = load_quantized_tensor(&mut std::io::Cursor::new(&block), &gguf, &info)
            .expect("load NVFP4 block");
        let map: HashMap<String, MxArray> = loaded.into_iter().collect();
        assert_eq!(map.len(), 2);
        assert!(!map.contains_key("test.biases"));
        assert_eq!(map["test.weight"].shape().unwrap().to_vec(), vec![1, 8]);
        assert_eq!(
            map["test.weight"].to_uint32().unwrap().to_vec(),
            words.to_vec()
        );
        assert_eq!(map["test.scales"].shape().unwrap().to_vec(), vec![1, 4]);
        assert_eq!(map["test.scales"].dtype().unwrap(), DType::Uint8);
        assert_eq!(map["test.scales"].to_uint8().unwrap(), scales.to_vec());

        let gguf_q = source_quant_fixture(&[("blk.0.ffn_down_exps.weight", GgufTensorType::NVFP4)]);
        let quant =
            preserved_source_quantization(&gguf_q, false, &std::collections::BTreeSet::new())
                .unwrap()
                .expect("NVFP4 quantization block");
        assert_eq!(quant["bits"], serde_json::json!(4));
        assert_eq!(quant["group_size"], serde_json::json!(16));
        assert_eq!(quant["mode"], serde_json::json!("nvfp4"));
    }

    #[test]
    fn inkling2_dual_schema_config_predicates_and_tensor_mapping() {
        // 1. Unsloth schema (`inkling2`, block_count=48, num_loops=3, core [6, 18), array head counts)
        let mut unsloth = HashMap::new();
        unsloth.insert(
            "general.architecture".into(),
            GgufMetaValue::String("inkling2".into()),
        );
        unsloth.insert("inkling2.block_count".into(), GgufMetaValue::Uint32(48));
        unsloth.insert(
            "inkling2.embedding_length".into(),
            GgufMetaValue::Uint32(2304),
        );
        unsloth.insert(
            "inkling2.attention.head_count".into(),
            GgufMetaValue::ArrayI32(vec![24; 48]),
        );
        unsloth.insert(
            "inkling2.attention.head_count_kv".into(),
            GgufMetaValue::ArrayI32(vec![8; 48]),
        );
        unsloth.insert(
            "inkling2.attention.key_length".into(),
            GgufMetaValue::Uint32(128),
        );
        unsloth.insert(
            "inkling2.attention.value_length".into(),
            GgufMetaValue::Uint32(128),
        );
        unsloth.insert("inkling2.num_loops".into(), GgufMetaValue::Uint32(3));
        unsloth.insert("inkling2.loop.core_start".into(), GgufMetaValue::Uint32(6));
        unsloth.insert("inkling2.loop.core_end".into(), GgufMetaValue::Uint32(18));
        unsloth.insert("inkling2.loop.gate_rank".into(), GgufMetaValue::Uint32(64));
        unsloth.insert("inkling2.vocab_size".into(), GgufMetaValue::Uint32(201024));
        unsloth.insert(
            "inkling2.vocab_size_unpadded".into(),
            GgufMetaValue::Uint32(200058),
        );
        let mut pat48 = vec![true; 48];
        for g in [5, 11, 17, 23, 29, 35, 41, 47] {
            pat48[g] = false;
        }
        unsloth.insert(
            "inkling2.attention.sliding_window_pattern".into(),
            GgufMetaValue::ArrayBool(pat48.clone()),
        );

        // 2. Mainline schema (`inkling2_loop`, block_count=24, loop.start=6, loop.end=18, loop.count=3)
        let mut mainline = HashMap::new();
        mainline.insert(
            "general.architecture".into(),
            GgufMetaValue::String("inkling2_loop".into()),
        );
        mainline.insert(
            "inkling2_loop.block_count".into(),
            GgufMetaValue::Uint32(24),
        );
        mainline.insert(
            "inkling2_loop.embedding_length".into(),
            GgufMetaValue::Uint32(2304),
        );
        mainline.insert(
            "inkling2_loop.attention.head_count".into(),
            GgufMetaValue::Uint32(24),
        );
        mainline.insert(
            "inkling2_loop.attention.head_count_kv".into(),
            GgufMetaValue::Uint32(8),
        );
        mainline.insert(
            "inkling2_loop.attention.key_length".into(),
            GgufMetaValue::Uint32(128),
        );
        mainline.insert(
            "inkling2_loop.attention.value_length".into(),
            GgufMetaValue::Uint32(128),
        );
        mainline.insert("inkling2_loop.loop.start".into(), GgufMetaValue::Uint32(6));
        mainline.insert("inkling2_loop.loop.end".into(), GgufMetaValue::Uint32(18));
        mainline.insert("inkling2_loop.loop.count".into(), GgufMetaValue::Uint32(3));
        mainline.insert(
            "inkling2_loop.loop.gate_rank".into(),
            GgufMetaValue::Uint32(64),
        );
        mainline.insert(
            "inkling2_loop.loop.varying".into(),
            GgufMetaValue::Bool(false),
        );
        mainline.insert(
            "inkling2_loop.vocab_size".into(),
            GgufMetaValue::Uint32(201024),
        );
        mainline.insert(
            "inkling2_loop.vocab_size_unpadded".into(),
            GgufMetaValue::Uint32(200058),
        );
        let mut pat24 = vec![true; 24];
        for g in [5, 11, 17, 23] {
            pat24[g] = false;
        }
        mainline.insert(
            "inkling2_loop.attention.sliding_window_pattern".into(),
            GgufMetaValue::ArrayBool(pat24),
        );

        assert!(is_inkling2_main_gguf(&unsloth));
        assert!(is_inkling2_main_gguf(&mainline));

        let cfg_u = extract_config(&unsloth).unwrap();
        let cfg_m = extract_config(&mainline).unwrap();
        for field in [
            "model_type",
            "num_hidden_layers",
            "num_physical_layers",
            "num_attention_heads",
            "num_key_value_heads",
            "head_dim",
            "vocab_size",
            "unpadded_vocab_size",
            "loop_config",
            "sliding_window_pattern",
            "local_layer_ids",
        ] {
            assert_eq!(
                cfg_u[field], cfg_m[field],
                "field '{field}' differs between schemas"
            );
        }
        assert_eq!(cfg_u["num_hidden_layers"], serde_json::json!(48));
        assert_eq!(cfg_u["num_physical_layers"], serde_json::json!(24));
        assert_eq!(cfg_u["head_dim"], serde_json::json!(128));
        assert_eq!(cfg_u["num_attention_heads"], serde_json::json!(24));
        assert_eq!(cfg_u["num_key_value_heads"], serde_json::json!(8));
        assert_eq!(cfg_u["loop_config"]["core_start"], serde_json::json!(6));
        assert_eq!(cfg_u["loop_config"]["core_end"], serde_json::json!(18));
        assert_eq!(cfg_u["loop_config"]["num_passes"], serde_json::json!(3));
        assert_eq!(cfg_u["loop_config"]["gate_rank"], serde_json::json!(64));

        // Controller tensor names unify across Unsloth and mainline.
        for (u_name, m_name, want) in [
            (
                "blk.6.loop_attn_down.weight",
                "blk.6.loop_q_ctrl_down.weight",
                "model.layers.6.loop_ctrl.q.down_proj.weight",
            ),
            (
                "blk.6.loop_k_gain.weight",
                "blk.6.loop_k_ctrl_gain.weight",
                "model.layers.6.loop_ctrl.k.gain_proj.weight",
            ),
            (
                "blk.6.loop_v_forget.weight",
                "blk.6.loop_v_ctrl_forget.weight",
                "model.layers.6.loop_ctrl.v.forget_proj.weight",
            ),
            (
                "blk.6.loop_mlp_forget.weight",
                "blk.6.loop_ffn_ctrl_forget.weight",
                "model.layers.6.loop_ctrl.mlp.forget_proj.weight",
            ),
        ] {
            assert_eq!(
                gguf_name_to_hf_for_metadata(u_name, &unsloth).as_deref(),
                Some(want)
            );
            assert_eq!(
                gguf_name_to_hf_for_metadata(m_name, &mainline).as_deref(),
                Some(want)
            );
        }
        assert_eq!(
            gguf_name_to_hf_for_metadata("blk.6.loop_msg_query.weight", &mainline).as_deref(),
            Some("model.layers.6.loop_msg_query.weight")
        );
        assert_eq!(
            gguf_name_to_hf_for_metadata("loop_res_query.weight", &unsloth).as_deref(),
            Some("model.loop_res_query.weight")
        );
        assert_eq!(
            gguf_name_to_hf_for_metadata("loop_kv_res_query.weight", &unsloth).as_deref(),
            Some("model.loop_kv_res_query.weight")
        );

        // DSpark predicate does NOT collide with Muse-Glimmer DFlash predicate.
        let mut dspark = HashMap::new();
        dspark.insert(
            "general.architecture".into(),
            GgufMetaValue::String("dflash".into()),
        );
        dspark.insert(
            "dflash.dspark.markov_rank".into(),
            GgufMetaValue::Uint32(256),
        );
        dspark.insert(
            "tokenizer.ggml.pre".into(),
            GgufMetaValue::String("inkling2".into()),
        );
        assert!(is_inkling2_dspark_gguf(&dspark));
        assert!(!is_muse_glimmer_dflash_gguf(&dspark));
    }

    #[test]
    fn inkling2_real_gguf_header_plan_and_tokenizer() {
        let dir = PathBuf::from(
            std::env::var("HOME")
                .map(|h| format!("{h}/.mlx-node/models/inkling-2-mini-gguf"))
                .unwrap_or_default(),
        );
        let main_path = dir.join("Inkling-2-Mini-UD-Q4_K_XL.gguf");
        if !main_path.is_file() {
            eprintln!(
                "skipping real Inkling-2-Mini GGUF test ({} not found)",
                main_path.display()
            );
            return;
        }

        // Directory resolution must pick the main GGUF and ignore dspark + mmproj.
        let resolved = resolve_inkling2_gguf_source(&dir)
            .expect("resolve inkling2 dir")
            .expect("main GGUF found");
        assert_eq!(
            resolved.file_name().unwrap(),
            "Inkling-2-Mini-UD-Q4_K_XL.gguf"
        );

        // Preflight resolves main + optional mmproj-BF16.gguf companion.
        let (parts, companion) = native_gguf_preflight(&resolved, NativeGgufFamily::Inkling2)
            .expect("preflight inkling2");
        assert_eq!(parts.len(), 1);
        let mmproj_path = companion.expect("mmproj-BF16.gguf companion discovered");
        assert_eq!(mmproj_path.file_name().unwrap(), "mmproj-BF16.gguf");

        // Parse main header and verify NVFP4 tensors + zero remap collisions.
        let gguf = parse_gguf(&main_path).expect("parse real Inkling-2-Mini GGUF header");
        assert!(is_inkling2_main_gguf(&gguf.metadata));
        assert_eq!(gguf.tensors.len(), 734);
        let nvfp4_count = gguf
            .tensors
            .iter()
            .filter(|t| t.tensor_type == GgufTensorType::NVFP4)
            .count();
        assert_eq!(
            nvfp4_count, 40,
            "layers 0..20 have 20*2=40 NVFP4 expert stacks"
        );

        let mut mapped = std::collections::BTreeSet::new();
        for t in &gguf.tensors {
            let hf = gguf_name_to_hf_for_metadata(&t.name, &gguf.metadata)
                .unwrap_or_else(|| panic!("unmapped tensor {}", t.name));
            assert!(
                mapped.insert(hf.clone()),
                "collision on {hf} from {}",
                t.name
            );
        }

        // Import plan + imported_dtypes preserve F32 on `.scale` and Uint8 on NVFP4 `.scales`.
        let mmproj = parse_gguf(&mmproj_path).expect("parse mmproj-BF16.gguf");
        assert!(is_inkling2_mmproj_gguf(&mmproj.metadata));
        let (opts, main_plan, companion_plan) =
            crate::engine::checkpoint_source::native_import_plans(
                NativeGgufFamily::Inkling2,
                (&main_path, &gguf),
                Some((&mmproj_path, &mmproj)),
            )
            .expect("plan Inkling2 import");
        assert!(companion_plan.is_some());
        let cfg = main_plan.config.as_ref().expect("synthesized config");
        assert_eq!(cfg["num_hidden_layers"], serde_json::json!(48));
        assert_eq!(cfg["num_physical_layers"], serde_json::json!(24));
        assert_eq!(cfg["head_dim"], serde_json::json!(128));
        assert_eq!(cfg["num_attention_heads"], serde_json::json!(24));
        assert_eq!(cfg["num_key_value_heads"], serde_json::json!(8));
        assert_eq!(
            cfg["quantization"]["language_model.model.layers.0.mlp.experts.gate_up_proj"]["mode"],
            serde_json::json!("nvfp4")
        );
        assert_eq!(
            cfg["quantization"]["language_model.model.layers.0.mlp.experts.gate_up_proj"]["group_size"],
            serde_json::json!(16)
        );
        let (_, _, _, per_layer) =
            crate::models::quant_dispatch::parse_quant_settings(Some(&cfg["quantization"]), 4, 64)
                .expect("published Inkling2 quantization block must parse");
        assert_eq!(
            per_layer["layers.0.mlp.experts.gate_up_proj"].mode,
            crate::models::quant_dispatch::PerLayerMode::Nvfp4
        );
        assert_eq!(
            per_layer["layers.0.mlp.experts.gate_up_proj"].group_size,
            16
        );
        assert_eq!(
            per_layer["layers.20.mlp.experts.gate_up_proj"].mode,
            crate::models::quant_dispatch::PerLayerMode::Affine
        );
        assert_eq!(per_layer["layers.20.mlp.experts.gate_up_proj"].bits, 8);

        let dtypes: HashMap<String, DType> =
            crate::utils::gguf_import::imported_dtypes(&gguf, &main_plan, &opts)
                .into_iter()
                .collect();
        assert_eq!(
            dtypes.get("model.layers.0.mlp.experts.gate_up_proj.scales"),
            Some(&DType::Uint8)
        );
        assert_eq!(
            dtypes.get("model.layers.0.mlp.experts.gate_up_proj.scale"),
            Some(&DType::Float32),
            "singular .scale outer scale must stay Float32, not downcast to BF16"
        );
        assert_eq!(
            dtypes.get("model.layers.0.mlp.experts.down_proj.scale"),
            Some(&DType::Float32)
        );

        // Verify mmproj and dspark headers also remap cleanly with zero collisions.
        let mut mm_mapped = std::collections::BTreeSet::new();
        for t in &mmproj.tensors {
            let hf = gguf_name_to_hf_for_metadata(&t.name, &mmproj.metadata).unwrap();
            assert!(mm_mapped.insert(hf.clone()), "mmproj collision on {hf}");
        }
        let dspark_path = dir.join("dspark-Inkling-2-Mini-Q8_0.gguf");
        if dspark_path.is_file() {
            let dspark = parse_gguf(&dspark_path).expect("parse dspark GGUF");
            assert!(is_inkling2_dspark_gguf(&dspark.metadata));
            assert!(!is_muse_glimmer_dflash_gguf(&dspark.metadata));
            let mut ds_mapped = std::collections::BTreeSet::new();
            for t in &dspark.tensors {
                let hf = gguf_name_to_hf_for_metadata(&t.name, &dspark.metadata).unwrap();
                assert!(ds_mapped.insert(hf.clone()), "dspark collision on {hf}");
            }
        }

        // Embedded GPT-4o / o200k tokenizer compiles and encodes special tokens & digits.
        let tok_json = embedded_gpt2_tokenizer_json(&gguf.metadata)
            .expect("build embedded tokenizer JSON")
            .expect("inkling2 GGUF embeds gpt2 tokenizer");
        let tok = tokenizers::Tokenizer::from_bytes(serde_json::to_vec(&tok_json).unwrap())
            .expect("compile GPT4O pre-tokenizer");
        assert!(tok.token_to_id("<|message_user|>").is_some());
        assert!(tok.token_to_id("<|content_thinking|>").is_some());
        let enc = tok.encode("Hello world 123456!", false).expect("encode");
        assert!(!enc.get_ids().is_empty());
        assert_eq!(
            tok.decode(enc.get_ids(), true).unwrap(),
            "Hello world 123456!"
        );
    }

    #[test]
    fn inkling2_split_gguf_preflight_and_directory_resolution() {
        use super::super::gguf_test_fixtures::build_minimal_gguf;

        let dir =
            std::env::temp_dir().join(format!("mlx-inkling2-split-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create temp dir");
        struct DirGuard(PathBuf);
        impl Drop for DirGuard {
            fn drop(&mut self) {
                let _ = fs::remove_dir_all(&self.0);
            }
        }
        let _guard = DirGuard(dir.clone());
        let part1 = dir.join("Inkling-2-Mini-00001-of-00002.gguf");
        let part2 = dir.join("Inkling-2-Mini-00002-of-00002.gguf");

        let p1_bytes = build_minimal_gguf(
            &[
                (
                    "general.architecture",
                    GgufMetaValue::String("inkling2".into()),
                ),
                ("split.no", GgufMetaValue::Uint16(0)),
                ("split.count", GgufMetaValue::Uint16(2)),
                ("split.tensors.count", GgufMetaValue::Int32(2)),
            ],
            &[(
                "token_embd.weight",
                &[4, 2],
                GgufTensorType::F32,
                &[0u8; 32],
            )],
        );
        let p2_bytes = build_minimal_gguf(
            &[
                ("split.no", GgufMetaValue::Uint16(1)),
                ("split.count", GgufMetaValue::Uint16(2)),
            ],
            &[("output_norm.weight", &[4], GgufTensorType::F32, &[0u8; 16])],
        );
        fs::write(&part1, p1_bytes).unwrap();
        fs::write(&part2, p2_bytes).unwrap();

        // Directory resolution finds part 1 cleanly.
        let resolved = resolve_inkling2_gguf_source(&dir)
            .expect("resolve split inkling2 dir")
            .expect("part 1 resolved");
        assert_eq!(
            resolved.file_name().unwrap(),
            "Inkling-2-Mini-00001-of-00002.gguf"
        );

        // Preflight resolves both shards and merges headers cleanly.
        let (parts, companion) = native_gguf_preflight(&part1, NativeGgufFamily::Inkling2)
            .expect("preflight split inkling2");
        assert_eq!(parts.len(), 2);
        assert!(companion.is_none());

        let main = crate::engine::checkpoint_source::open_gguf_main(&parts)
            .expect("open merged split inkling2 main");
        assert_eq!(main.header.tensors.len(), 2);

        // Missing sibling shard fails preflight cleanly.
        fs::remove_file(&part2).unwrap();
        assert!(
            native_gguf_preflight(&part1, NativeGgufFamily::Inkling2).is_err(),
            "incomplete split set must fail preflight"
        );
    }

    #[test]
    fn inkling2_global_quant_group_remapping_and_loop_ctrl_t64_exclusion() {
        // All 7 global Inkling2 tensors must rename `.weight`, `.scales`, `.biases`, `.scale`.
        let global_pairs = [
            ("token_embd", "model.embed_tokens"),
            ("token_embd_norm", "model.embed_norm"),
            ("output", "lm_head"),
            ("output_norm", "model.norm"),
            ("output_res_query", "model.output_res_query"),
            ("loop_res_query", "model.loop_res_query"),
            ("loop_kv_res_query", "model.loop_kv_res_query"),
        ];
        for (src_base, dst_base) in global_pairs {
            for sfx in [".weight", ".scales", ".biases", ".scale"] {
                let got = inkling2_name_to_hf(&format!("{src_base}{sfx}")).unwrap();
                assert_eq!(got, format!("{dst_base}{sfx}"));
            }
        }

        // Loop controller `down_proj` MUST be excluded from Tiled64 disk candidacy,
        // while ordinary `mlp.down_proj` remains eligible.
        for stream in ["q", "k", "v", "mlp"] {
            assert!(
                !kquant_tiled_disk_candidate(
                    &format!("model.layers.6.loop_ctrl.{stream}.down_proj"),
                    false
                ),
                "loop_ctrl.{stream}.down_proj must be excluded from Tiled64"
            );
        }
        assert!(kquant_tiled_disk_candidate(
            "model.layers.6.mlp.down_proj",
            false
        ));

        // Cross-check `plan_tiled_kquant` agrees on an Inkling2 GGUF header with a 64x4608 K-quant
        // `loop_q_ctrl_down.weight` vs `attn_output.weight`.
        let mut metadata = HashMap::new();
        metadata.insert(
            "general.architecture".to_string(),
            GgufMetaValue::String("inkling2_loop".to_string()),
        );
        let gguf = GgufFile {
            version: 3,
            tensor_count: 2,
            metadata,
            tensors: vec![
                GgufTensorInfo {
                    name: "blk.6.loop_q_ctrl_down.weight".to_string(),
                    n_dims: 2,
                    dims: vec![4608, 64],
                    tensor_type: GgufTensorType::Q4K,
                    offset: 0,
                },
                GgufTensorInfo {
                    name: "blk.6.attn_output.weight".to_string(),
                    n_dims: 2,
                    dims: vec![256, 64],
                    tensor_type: GgufTensorType::Q4K,
                    offset: 0,
                },
            ],
            data_offset: 0,
            alignment: 32,
        };
        let profiles = source_quantization_profiles(&gguf, true).unwrap();
        let (tiled_names, tiled_prefixes) =
            crate::utils::gguf_plan::plan_tiled_kquant(&gguf, &profiles, false).unwrap();
        assert!(!tiled_names.contains("blk.6.loop_q_ctrl_down.weight"));
        assert!(!tiled_prefixes.contains("language_model.model.layers.6.loop_ctrl.q.down_proj"));
        assert!(tiled_names.contains("blk.6.attn_output.weight"));
        assert!(tiled_prefixes.contains("language_model.model.layers.6.self_attn.o_proj"));
    }

    #[tokio::test]
    async fn inkling2_unsupported_q4_0_mmproj_drops_companion_before_cache_identity() {
        use super::super::gguf_test_fixtures::build_minimal_gguf;

        let dir = std::env::temp_dir().join(format!(
            "mlx-inkling2-q40-mmproj-test-{}-{}",
            std::process::id(),
            uuid::Uuid::new_v4().simple()
        ));
        let src = dir.join("src");
        let cache = dir.join("cache");
        fs::create_dir_all(&src).expect("create temp src dir");
        struct DirGuard(PathBuf);
        impl Drop for DirGuard {
            fn drop(&mut self) {
                let _ = fs::remove_dir_all(&self.0);
            }
        }
        let _guard = DirGuard(dir.clone());

        let main_path = src.join("Inkling-2-Mini.gguf");
        let main_bytes = build_minimal_gguf(
            &[
                (
                    "general.architecture",
                    GgufMetaValue::String("inkling2".into()),
                ),
                ("inkling2.embedding_length", GgufMetaValue::Uint32(64)),
                ("inkling2.block_count", GgufMetaValue::Uint32(1)),
                ("inkling2.attention.head_count", GgufMetaValue::Uint32(2)),
                ("inkling2.attention.head_count_kv", GgufMetaValue::Uint32(2)),
                ("inkling2.attention.key_length", GgufMetaValue::Uint32(32)),
                ("inkling2.feed_forward_length", GgufMetaValue::Uint32(64)),
            ],
            &[(
                "token_embd.weight",
                &[64, 4],
                GgufTensorType::F32,
                &[0u8; 64 * 4 * 4],
            )],
        );
        fs::write(&main_path, &main_bytes).expect("write main gguf");

        // Unsupported Q4_0 Inkling2 vision projector beside the text GGUF.
        let bad_mmproj = src.join("mmproj-Q4_0.gguf");
        let mmproj_bytes = build_minimal_gguf(
            &[
                ("general.architecture", GgufMetaValue::String("clip".into())),
                (
                    "clip.vision.projector_type",
                    GgufMetaValue::String("inkling2v".into()),
                ),
            ],
            &[(
                "v.blk.0.attn_q.weight",
                &[64, 4],
                GgufTensorType::Q4_0,
                &[0u8; (64 * 4 / 32) * 18],
            )],
        );
        fs::write(&bad_mmproj, &mmproj_bytes).expect("write unsupported Q4_0 mmproj");

        // Startup must succeed in text-only mode and clear the companion before cache identity.
        let ckpt_with_bad = prepare_gguf_assets_in(&main_path, NativeGgufFamily::Inkling2, &cache)
            .await
            .expect("unsupported Q4_0 companion must not abort Inkling2 text startup");
        assert!(ckpt_with_bad.companion.is_none());
        assert!(ckpt_with_bad.plans.1.is_none());
        let source_json: serde_json::Value = serde_json::from_str(
            &fs::read_to_string(ckpt_with_bad.asset_dir.join("gguf-source.json"))
                .expect("read gguf-source.json"),
        )
        .expect("parse gguf-source.json");
        assert!(
            source_json["companion"].is_null(),
            "dropped companion must be recorded as null in gguf-source.json"
        );
        let dir_with_bad = ckpt_with_bad.asset_dir.clone();
        native_gguf_unlease_in_use(&ckpt_with_bad.asset_dir);

        // Removing the unsupported companion must hash to the exact same text-only cache key.
        fs::remove_file(&bad_mmproj).expect("remove unsupported mmproj");
        let ckpt_text_only = prepare_gguf_assets_in(&main_path, NativeGgufFamily::Inkling2, &cache)
            .await
            .expect("text-only Inkling2 prepare");
        assert_eq!(
            ckpt_text_only.asset_dir, dir_with_bad,
            "dropped companion must not pollute companion_digest / cache key"
        );
        native_gguf_unlease_in_use(&ckpt_text_only.asset_dir);
    }

    #[test]
    fn qwen3_moe_leading_dense_block_count_validation_rejects_invalid_and_bounds_allocation() {
        let base_meta = |block_count: Option<GgufMetaValue>,
                         leading_dense: Option<GgufMetaValue>| {
            let mut m = HashMap::new();
            m.insert(
                "general.architecture".to_string(),
                GgufMetaValue::String("qwen3moe".to_string()),
            );
            if let Some(bc) = block_count {
                m.insert("qwen3moe.block_count".to_string(), bc);
            }
            if let Some(ld) = leading_dense {
                m.insert("qwen3moe.leading_dense_block_count".to_string(), ld);
            }
            m
        };

        // 1. Negative signed integers must return Err cleanly (no wrap to u64::MAX / OOM).
        for neg in [
            GgufMetaValue::Int8(-1),
            GgufMetaValue::Int16(-1),
            GgufMetaValue::Int32(-1),
            GgufMetaValue::Int64(-5),
        ] {
            let meta = base_meta(Some(GgufMetaValue::Uint32(4)), Some(neg));
            let err = extract_config(&meta).expect_err("negative leading_dense must fail");
            assert!(
                err.reason.contains("leading_dense_block_count")
                    && err.reason.contains("non-negative integer"),
                "unexpected error: {}",
                err.reason
            );
        }

        // 2. Non-integer types must return Err cleanly.
        for bad_type in [
            GgufMetaValue::String("2".to_string()),
            GgufMetaValue::Float32(2.0),
            GgufMetaValue::Bool(true),
        ] {
            let meta = base_meta(Some(GgufMetaValue::Uint32(4)), Some(bad_type));
            let err = extract_config(&meta).expect_err("non-integer leading_dense must fail");
            assert!(
                err.reason.contains("leading_dense_block_count"),
                "unexpected error: {}",
                err.reason
            );
        }

        // 3. Huge unsigned counts (both with small block_count and with huge block_count)
        //    must return Err cleanly without allocating.
        for (bc, ld) in [
            (GgufMetaValue::Uint32(4), GgufMetaValue::Uint32(u32::MAX)),
            (
                GgufMetaValue::Uint32(4),
                GgufMetaValue::Uint64(1_000_000_000),
            ),
            (
                GgufMetaValue::Uint64(1_000_000_000),
                GgufMetaValue::Uint64(1_000_000_000),
            ),
        ] {
            let meta = base_meta(Some(bc), Some(ld));
            assert!(
                extract_config(&meta).is_err(),
                "huge block / leading_dense count must fail cleanly"
            );
        }

        // 4. leading_dense_block_count > block_count must fail.
        let exceeds = base_meta(
            Some(GgufMetaValue::Uint32(4)),
            Some(GgufMetaValue::Uint32(5)),
        );
        let err = extract_config(&exceeds).expect_err("5 > 4 must fail");
        assert!(
            err.reason.contains("leading_dense_block_count") && err.reason.contains("exceeds"),
            "unexpected error: {}",
            err.reason
        );

        // 5. Missing, zero, or negative block_count must fail.
        for bad_bc in [
            None,
            Some(GgufMetaValue::Uint32(0)),
            Some(GgufMetaValue::Int32(-1)),
        ] {
            let meta = base_meta(bad_bc, Some(GgufMetaValue::Uint32(1)));
            let err = extract_config(&meta).expect_err("invalid block_count must fail");
            assert!(
                err.reason.contains("qwen3moe.block_count"),
                "unexpected error: {}",
                err.reason
            );
        }

        // 6. Valid leading_dense_block_count = 2 with block_count = 4 -> mlp_only_layers: [0, 1].
        let valid = base_meta(
            Some(GgufMetaValue::Uint32(4)),
            Some(GgufMetaValue::Uint32(2)),
        );
        let cfg = extract_config(&valid).expect("valid qwen3moe config");
        assert_eq!(cfg["mlp_only_layers"], serde_json::json!([0, 1]));

        // 7. Absent leading_dense_block_count with valid block_count -> mlp_only_layers: [].
        let absent = base_meta(Some(GgufMetaValue::Uint32(4)), None);
        let cfg_absent = extract_config(&absent).expect("absent leading_dense must succeed");
        assert_eq!(cfg_absent["mlp_only_layers"], serde_json::json!([]));

        // 8. End-to-end check_gguf_headers must also reject malformed leading_dense_block_count
        //    on disk before planning/allocation.
        use super::super::gguf_test_fixtures::build_minimal_gguf;
        for (tag, bad_ld) in [
            ("neg", GgufMetaValue::Int32(-1)),
            ("huge", GgufMetaValue::Uint32(u32::MAX)),
            ("exceeds", GgufMetaValue::Uint32(5)),
        ] {
            let dir = std::env::temp_dir().join(format!(
                "mlx-qwen3moe-bad-ld-{tag}-{}-{}",
                std::process::id(),
                uuid::Uuid::new_v4().simple()
            ));
            fs::create_dir_all(&dir).expect("create temp dir");
            struct DirGuard(PathBuf);
            impl Drop for DirGuard {
                fn drop(&mut self) {
                    let _ = fs::remove_dir_all(&self.0);
                }
            }
            let _guard = DirGuard(dir.clone());
            let bytes = build_minimal_gguf(
                &[
                    (
                        "general.architecture",
                        GgufMetaValue::String("qwen3moe".into()),
                    ),
                    ("qwen3moe.block_count", GgufMetaValue::Uint32(4)),
                    ("qwen3moe.leading_dense_block_count", bad_ld),
                ],
                &[(
                    "token_embd.weight",
                    &[16, 4],
                    GgufTensorType::F32,
                    &[0u8; 16 * 4 * 4],
                )],
            );
            fs::write(dir.join("malformed.gguf"), bytes).expect("write malformed gguf");
            let err = check_gguf_headers(dir.to_string_lossy().into_owned())
                .expect_err("check_gguf_headers must reject malformed leading_dense_block_count");
            assert!(
                err.reason.contains("leading_dense_block_count"),
                "unexpected check_gguf_headers error ({tag}): {}",
                err.reason
            );
        }
    }

    #[test]
    fn qwen3_dense_block_count_validation_rejects_invalid_and_bounds_allocation() {
        let base_meta = |block_count: Option<GgufMetaValue>| {
            let mut m = HashMap::new();
            m.insert(
                "general.architecture".to_string(),
                GgufMetaValue::String("qwen3".to_string()),
            );
            if let Some(bc) = block_count {
                m.insert("qwen3.block_count".to_string(), bc);
            }
            m
        };

        // 1. Missing block_count must fail cleanly.
        let missing = base_meta(None);
        for res in [
            validate_qwen3_dense_block_count(&missing).map(|_| ()),
            extract_config(&missing).map(|_| ()),
        ] {
            let err = res.expect_err("missing qwen3.block_count must fail");
            assert!(
                err.reason.contains("qwen3.block_count") && err.reason.contains("missing"),
                "unexpected error: {}",
                err.reason
            );
        }

        // 2. Negative signed integers must fail cleanly without wrapping to huge u64.
        for neg in [
            GgufMetaValue::Int8(-1),
            GgufMetaValue::Int16(-1),
            GgufMetaValue::Int32(-1),
            GgufMetaValue::Int64(-5),
        ] {
            let meta = base_meta(Some(neg));
            let err = extract_config(&meta).expect_err("negative qwen3.block_count must fail");
            assert!(
                err.reason.contains("qwen3.block_count")
                    && err.reason.contains("non-negative integer"),
                "unexpected error: {}",
                err.reason
            );
        }

        // 3. Non-integer types must fail cleanly.
        for bad_type in [
            GgufMetaValue::String("28".to_string()),
            GgufMetaValue::Float32(28.0),
            GgufMetaValue::Bool(true),
        ] {
            let meta = base_meta(Some(bad_type));
            let err = extract_config(&meta).expect_err("non-integer qwen3.block_count must fail");
            assert!(
                err.reason.contains("qwen3.block_count"),
                "unexpected error: {}",
                err.reason
            );
        }

        // 4. Zero and huge counts (> GGUF_MAX_BLOCK_COUNT) must fail cleanly.
        for out_of_range in [
            GgufMetaValue::Uint32(0),
            GgufMetaValue::Uint64(GGUF_MAX_BLOCK_COUNT + 1),
            GgufMetaValue::Uint32(u32::MAX),
            GgufMetaValue::Uint64(1_000_000_000),
        ] {
            let meta = base_meta(Some(out_of_range));
            let err = extract_config(&meta).expect_err("out-of-range qwen3.block_count must fail");
            assert!(
                err.reason.contains("qwen3.block_count")
                    && err.reason.contains(&format!("1..={GGUF_MAX_BLOCK_COUNT}")),
                "unexpected error: {}",
                err.reason
            );
        }

        // 5. Valid block counts (including boundary 1 and GGUF_MAX_BLOCK_COUNT, and Int64/Uint8).
        for (val, expected) in [
            (GgufMetaValue::Uint8(1), 1u64),
            (GgufMetaValue::Int64(28), 28u64),
            (
                GgufMetaValue::Uint64(GGUF_MAX_BLOCK_COUNT),
                GGUF_MAX_BLOCK_COUNT,
            ),
        ] {
            let meta = base_meta(Some(val));
            let cfg = extract_config(&meta).expect("valid qwen3.block_count must succeed");
            assert_eq!(cfg["num_hidden_layers"], serde_json::json!(expected));
        }

        // 6. End-to-end check_gguf_headers and NativeGgufFamily::Qwen3::check_main_header
        //    must reject missing, zero, negative, and huge qwen3.block_count on disk before
        //    planning or weight validation.
        use super::super::gguf_test_fixtures::build_minimal_gguf;
        for (tag, bad_bc) in [
            ("missing", None),
            ("zero", Some(GgufMetaValue::Uint32(0))),
            ("neg", Some(GgufMetaValue::Int32(-1))),
            ("u32_max", Some(GgufMetaValue::Uint32(u32::MAX))),
            ("billion", Some(GgufMetaValue::Uint64(1_000_000_000))),
        ] {
            let dir = std::env::temp_dir().join(format!(
                "mlx-qwen3-dense-bad-bc-{tag}-{}-{}",
                std::process::id(),
                uuid::Uuid::new_v4().simple()
            ));
            fs::create_dir_all(&dir).expect("create temp dir");
            struct DirGuard(PathBuf);
            impl Drop for DirGuard {
                fn drop(&mut self) {
                    let _ = fs::remove_dir_all(&self.0);
                }
            }
            let _guard = DirGuard(dir.clone());
            let mut kvs: Vec<(&str, GgufMetaValue)> = vec![(
                "general.architecture",
                GgufMetaValue::String("qwen3".into()),
            )];
            if let Some(bc) = bad_bc {
                kvs.push(("qwen3.block_count", bc));
            }
            let bytes = build_minimal_gguf(
                &kvs,
                &[(
                    "token_embd.weight",
                    &[16, 4],
                    GgufTensorType::F32,
                    &[0u8; 16 * 4 * 4],
                )],
            );
            let file_path = dir.join("malformed.gguf");
            fs::write(&file_path, bytes).expect("write malformed gguf");

            let parsed = parse_gguf(&file_path).expect("parse malformed gguf header");
            let header_err = NativeGgufFamily::Qwen3
                .check_main_header(&parsed, &file_path)
                .expect_err("check_main_header must reject invalid qwen3.block_count");
            assert!(
                header_err.reason.contains("qwen3.block_count"),
                "unexpected check_main_header error ({tag}): {}",
                header_err.reason
            );

            let err = check_gguf_headers(dir.to_string_lossy().into_owned())
                .expect_err("check_gguf_headers must reject invalid qwen3.block_count");
            assert!(
                err.reason.contains("qwen3.block_count"),
                "unexpected check_gguf_headers error ({tag}): {}",
                err.reason
            );
        }
    }

    #[test]
    fn is_gguf_engram_name_matches_expected_filenames() {
        for valid in [
            "Qwen4-35B-A3B-engram-Q8_0.gguf_file",
            "engram-BF16.gguf_file",
            "ENGRAM_Q8_0.GGUF_FILE",
            "model.engram.iq4_nl.gguf_file",
            "engram.gguf_file",
        ] {
            assert!(
                is_gguf_engram_name(valid),
                "expected '{valid}' to match is_gguf_engram_name"
            );
        }
        for invalid in [
            "imatrix_unsloth.gguf_file",
            "README.md",
            "mmproj-BF16.gguf",
            "set_split.py",
            "Qwen4-35B-A3B-engram-Q8_0.gguf",
            "myengram-Q8_0.gguf_file",
            "engram2-Q8_0.gguf_file",
            ".gguf_file",
        ] {
            assert!(
                !is_gguf_engram_name(invalid),
                "expected '{invalid}' NOT to match is_gguf_engram_name"
            );
        }
    }

    #[test]
    fn check_gguf_headers_accepts_qwen4exp_with_engram_sidecar_and_rejects_other_incomplete_splits()
    {
        use super::super::gguf_test_fixtures::build_minimal_gguf;

        struct Cleanup(PathBuf);
        impl Drop for Cleanup {
            fn drop(&mut self) {
                let _ = fs::remove_dir_all(&self.0);
            }
        }

        let work = std::env::temp_dir().join(format!(
            "gguf-headers-engram-{}",
            uuid::Uuid::new_v4().simple()
        ));
        let quant_dir = work.join("UD-Q4_K_XL");
        let engram_dir = work.join("engram");
        fs::create_dir_all(&quant_dir).unwrap();
        fs::create_dir_all(&engram_dir).unwrap();
        let _cleanup = Cleanup(work.clone());

        // Write header-only copies (0 payload bytes after data_offset) just like `check_gguf_headers`
        // receives in practice, verifying `check_bounds = false` works for header-only sidecars.
        let write_header_only = |path: &Path, full_bytes: &[u8]| {
            let parsed = parse_gguf_reader(std::io::Cursor::new(full_bytes)).unwrap();
            fs::write(path, &full_bytes[..parsed.data_offset as usize]).unwrap();
        };

        let tok_payload = vec![0u8; 128 * 4 * 4];
        let shard1_full = build_minimal_gguf(
            &[
                (
                    "general.architecture",
                    GgufMetaValue::String("qwen4exp".into()),
                ),
                ("split.no", GgufMetaValue::Uint16(0)),
                ("split.count", GgufMetaValue::Uint16(2)),
                ("split.tensors.count", GgufMetaValue::Uint32(2)),
                ("qwen4exp.ple.layers", GgufMetaValue::ArrayU32(vec![1])),
                (
                    "qwen4exp.embedding_length_per_layer_input",
                    GgufMetaValue::Uint32(128),
                ),
                (
                    "qwen4exp.ple.head_offsets",
                    GgufMetaValue::ArrayU32(vec![0, 200]),
                ),
                (
                    "qwen4exp.ple.head_vocab_sizes",
                    GgufMetaValue::ArrayU32(vec![200, 300]),
                ),
            ],
            &[(
                "token_embd.weight",
                &[128, 4],
                GgufTensorType::F32,
                &tok_payload,
            )],
        );
        let shard1 = quant_dir.join("Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf");
        write_header_only(&shard1, &shard1_full);

        // Without engram sidecar, incomplete qwen4exp split must fail.
        let missing_err = check_gguf_headers(quant_dir.to_string_lossy().into_owned())
            .expect_err("incomplete qwen4exp split without engram sidecar must fail");
        assert!(
            missing_err
                .reason
                .contains("part 1 of a split GGUF of 2 parts"),
            "{}",
            missing_err.reason
        );

        // With header-only parent `engram/Qwen4-35B-A3B-engram-Q8_0.gguf_file`, check_gguf_headers succeeds.
        let ple_payload = vec![0u8; (128 / 32) * 34 * 512];
        let engram_full = build_minimal_gguf(
            &[
                ("split.no", GgufMetaValue::Uint16(0)),
                ("split.count", GgufMetaValue::Uint16(1)),
                ("split.tensors.count", GgufMetaValue::Int32(882)),
            ],
            &[(
                "per_layer_token_embd.weight",
                &[128, 512],
                GgufTensorType::Q8_0,
                &ple_payload,
            )],
        );
        let engram_path = engram_dir.join("Qwen4-35B-A3B-engram-Q8_0.gguf_file");
        write_header_only(&engram_path, &engram_full);
        check_gguf_headers(quant_dir.to_string_lossy().into_owned())
            .expect("qwen4exp 1-of-2 + parent engram Q8_0 sidecar must pass check_gguf_headers");

        // Mismatched split.tensors.count on shard 1 must still fail even with valid engram sidecar.
        let bad_count_dir = work.join("bad-count");
        fs::create_dir_all(&bad_count_dir).unwrap();
        let bad_shard1 = build_minimal_gguf(
            &[
                (
                    "general.architecture",
                    GgufMetaValue::String("qwen4exp".into()),
                ),
                ("split.no", GgufMetaValue::Uint16(0)),
                ("split.count", GgufMetaValue::Uint16(2)),
                ("split.tensors.count", GgufMetaValue::Uint32(99)),
                ("qwen4exp.ple.layers", GgufMetaValue::ArrayU32(vec![1])),
                (
                    "qwen4exp.embedding_length_per_layer_input",
                    GgufMetaValue::Uint32(128),
                ),
                (
                    "qwen4exp.ple.head_offsets",
                    GgufMetaValue::ArrayU32(vec![0, 200]),
                ),
                (
                    "qwen4exp.ple.head_vocab_sizes",
                    GgufMetaValue::ArrayU32(vec![200, 300]),
                ),
            ],
            &[(
                "token_embd.weight",
                &[128, 4],
                GgufTensorType::F32,
                &tok_payload,
            )],
        );
        write_header_only(
            &bad_count_dir.join("Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"),
            &bad_shard1,
        );
        let count_err = check_gguf_headers(bad_count_dir.to_string_lossy().into_owned())
            .expect_err("split.tensors.count mismatch must fail");
        assert!(
            count_err.reason.contains("split.tensors.count"),
            "{}",
            count_err.reason
        );

        // Non-qwen4exp incomplete split next to the same parent `engram/` sidecar must still fail!
        let other_dir = work.join("other-arch");
        fs::create_dir_all(&other_dir).unwrap();
        let qwen35_shard1 = build_minimal_gguf(
            &[
                (
                    "general.architecture",
                    GgufMetaValue::String("qwen35".into()),
                ),
                ("split.no", GgufMetaValue::Uint16(0)),
                ("split.count", GgufMetaValue::Uint16(2)),
                ("split.tensors.count", GgufMetaValue::Uint32(2)),
            ],
            &[(
                "token_embd.weight",
                &[128, 4],
                GgufTensorType::F32,
                &tok_payload,
            )],
        );
        write_header_only(
            &other_dir.join("Qwen35-00001-of-00002.gguf"),
            &qwen35_shard1,
        );
        let non_qwen4_err = check_gguf_headers(other_dir.to_string_lossy().into_owned())
            .expect_err("non-qwen4exp incomplete split must still fail");
        assert!(
            non_qwen4_err
                .reason
                .contains("part 1 of a split GGUF of 2 parts"),
            "{}",
            non_qwen4_err.reason
        );

        // Unknown architecture ("llama") 1-of-2 split next to parent `engram/` must be rejected!
        let llama_dir = work.join("llama-1of2");
        fs::create_dir_all(&llama_dir).unwrap();
        let llama_shard1 = build_minimal_gguf(
            &[
                (
                    "general.architecture",
                    GgufMetaValue::String("llama".into()),
                ),
                ("split.no", GgufMetaValue::Uint16(0)),
                ("split.count", GgufMetaValue::Uint16(2)),
                ("split.tensors.count", GgufMetaValue::Uint32(2)),
            ],
            &[(
                "token_embd.weight",
                &[128, 4],
                GgufTensorType::F32,
                &tok_payload,
            )],
        );
        write_header_only(&llama_dir.join("Llama-00001-of-00002.gguf"), &llama_shard1);
        let llama_err = check_gguf_headers(llama_dir.to_string_lossy().into_owned())
            .expect_err("llama 1-of-2 split + engram sidecar must be rejected");
        assert!(
            llama_err
                .reason
                .contains("part 1 of a split GGUF of 2 parts"),
            "{}",
            llama_err.reason
        );

        // Unknown architecture ("llama") 2-of-3 split next to parent `engram/` must also be rejected!
        let llama_2of3_dir = work.join("llama-2of3");
        fs::create_dir_all(&llama_2of3_dir).unwrap();
        let llama_3_s1 = build_minimal_gguf(
            &[
                (
                    "general.architecture",
                    GgufMetaValue::String("llama".into()),
                ),
                ("split.no", GgufMetaValue::Uint16(0)),
                ("split.count", GgufMetaValue::Uint16(3)),
                ("split.tensors.count", GgufMetaValue::Uint32(3)),
            ],
            &[(
                "token_embd.weight",
                &[128, 4],
                GgufTensorType::F32,
                &tok_payload,
            )],
        );
        let llama_3_s2 = build_minimal_gguf(
            &[
                ("split.no", GgufMetaValue::Uint16(1)),
                ("split.count", GgufMetaValue::Uint16(3)),
                ("split.tensors.count", GgufMetaValue::Uint32(3)),
            ],
            &[(
                "output.weight",
                &[128, 4],
                GgufTensorType::F32,
                &tok_payload,
            )],
        );
        write_header_only(
            &llama_2of3_dir.join("Llama-00001-of-00003.gguf"),
            &llama_3_s1,
        );
        write_header_only(
            &llama_2of3_dir.join("Llama-00002-of-00003.gguf"),
            &llama_3_s2,
        );
        let llama_2of3_err = check_gguf_headers(llama_2of3_dir.to_string_lossy().into_owned())
            .expect_err("llama 2-of-3 split + engram sidecar must be rejected");
        assert!(
            llama_2of3_err
                .reason
                .contains("split.count does not match its 2 files"),
            "{}",
            llama_2of3_err.reason
        );

        // 3-part qwen4exp split prefix (00001-of-00003 + 00002-of-00003) + engram Q8_0 sidecar
        // succeeds for BOTH parent `engram/` and sibling `target/engram/`.
        let q4_3_s1 = build_minimal_gguf(
            &[
                (
                    "general.architecture",
                    GgufMetaValue::String("qwen4exp".into()),
                ),
                ("split.no", GgufMetaValue::Uint16(0)),
                ("split.count", GgufMetaValue::Uint16(3)),
                ("split.tensors.count", GgufMetaValue::Uint32(3)),
                ("qwen4exp.ple.layers", GgufMetaValue::ArrayU32(vec![1])),
                (
                    "qwen4exp.embedding_length_per_layer_input",
                    GgufMetaValue::Uint32(128),
                ),
                (
                    "qwen4exp.ple.head_offsets",
                    GgufMetaValue::ArrayU32(vec![0, 200]),
                ),
                (
                    "qwen4exp.ple.head_vocab_sizes",
                    GgufMetaValue::ArrayU32(vec![200, 300]),
                ),
            ],
            &[(
                "token_embd.weight",
                &[128, 4],
                GgufTensorType::F32,
                &tok_payload,
            )],
        );
        let q4_3_s2 = build_minimal_gguf(
            &[
                ("split.no", GgufMetaValue::Uint16(1)),
                ("split.count", GgufMetaValue::Uint16(3)),
                ("split.tensors.count", GgufMetaValue::Uint32(3)),
            ],
            &[(
                "output.weight",
                &[128, 4],
                GgufTensorType::F32,
                &tok_payload,
            )],
        );

        // (a) Parent `engram/`
        let q4_3_parent_dir = work.join("qwen4-3part-parent");
        fs::create_dir_all(&q4_3_parent_dir).unwrap();
        write_header_only(
            &q4_3_parent_dir.join("Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00003.gguf"),
            &q4_3_s1,
        );
        write_header_only(
            &q4_3_parent_dir.join("Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00003.gguf"),
            &q4_3_s2,
        );
        check_gguf_headers(q4_3_parent_dir.to_string_lossy().into_owned())
            .expect("qwen4exp 2-of-3 + parent engram Q8_0 sidecar must pass check_gguf_headers");

        // (b) Sibling `target/engram/` (in an isolated parent with no parent `engram/`).
        let sibling_root = std::env::temp_dir().join(format!(
            "gguf-headers-engram-sibling-{}",
            uuid::Uuid::new_v4().simple()
        ));
        let sibling_target = sibling_root.join("target");
        let sibling_engram = sibling_target.join("engram");
        fs::create_dir_all(&sibling_engram).unwrap();
        let _sibling_cleanup = Cleanup(sibling_root.clone());
        write_header_only(
            &sibling_target.join("Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00003.gguf"),
            &q4_3_s1,
        );
        write_header_only(
            &sibling_target.join("Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00003.gguf"),
            &q4_3_s2,
        );
        // Without engram sidecar, 2-of-3 qwen4exp split must fail.
        let no_engram_3_err = check_gguf_headers(sibling_target.to_string_lossy().into_owned())
            .expect_err("qwen4exp 2-of-3 without engram sidecar must fail");
        assert!(
            no_engram_3_err
                .reason
                .contains("split.count does not match its 2 files"),
            "{}",
            no_engram_3_err.reason
        );
        write_header_only(
            &sibling_engram.join("Qwen4-35B-A3B-engram-Q8_0.gguf_file"),
            &engram_full,
        );
        check_gguf_headers(sibling_target.to_string_lossy().into_owned()).expect(
            "qwen4exp 2-of-3 + sibling target/engram Q8_0 sidecar must pass check_gguf_headers",
        );

        // (c) Inconsistent `split.count` on part 2 of 3 must be rejected.
        let bad_part2_dir = work.join("qwen4-3part-bad-part2");
        fs::create_dir_all(&bad_part2_dir).unwrap();
        let bad_s2 = build_minimal_gguf(
            &[
                ("split.no", GgufMetaValue::Uint16(1)),
                ("split.count", GgufMetaValue::Uint16(2)),
                ("split.tensors.count", GgufMetaValue::Uint32(3)),
            ],
            &[(
                "output.weight",
                &[128, 4],
                GgufTensorType::F32,
                &tok_payload,
            )],
        );
        write_header_only(
            &bad_part2_dir.join("Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00003.gguf"),
            &q4_3_s1,
        );
        write_header_only(
            &bad_part2_dir.join("Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00003.gguf"),
            &bad_s2,
        );
        let bad_part2_err = check_gguf_headers(bad_part2_dir.to_string_lossy().into_owned())
            .expect_err("part 2 with mismatched split.count must fail");
        assert!(
            bad_part2_err.reason.contains("split.count"),
            "{}",
            bad_part2_err.reason
        );

        // (d) Two Q8_0 engram sidecars in the same `engram/` dir must be rejected as ambiguous.
        write_header_only(
            &sibling_engram.join("engram-custom.gguf_file"),
            &engram_full,
        );
        let ambig_err = check_gguf_headers(sibling_target.to_string_lossy().into_owned())
            .expect_err("two Q8_0 engram sidecars in the same dir must be rejected as ambiguous");
        assert!(
            ambig_err.reason.contains("Ambiguous Qwen4 engram sidecars"),
            "{}",
            ambig_err.reason
        );
    }
}
