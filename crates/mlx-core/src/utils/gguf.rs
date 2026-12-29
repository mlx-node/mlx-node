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

mod gguf_consts_vis {
    pub const GGUF_MAGIC: u32 = 0x46554747; // "GGUF" in little-endian
    pub const GGUF_VERSION_3: u32 = 3;
    pub const GGUF_DEFAULT_ALIGNMENT: u64 = 32;
}

#[cfg(not(feature = "test-hooks"))]
pub(super) use gguf_consts_vis::{GGUF_DEFAULT_ALIGNMENT, GGUF_MAGIC, GGUF_VERSION_3};
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub use gguf_consts_vis::{GGUF_DEFAULT_ALIGNMENT, GGUF_MAGIC, GGUF_VERSION_3};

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
    #[cfg(not(feature = "test-hooks"))]
    fn from_u32(v: u32) -> Option<Self> {
        Self::from_u32_inner(v)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn from_u32(v: u32) -> Option<Self> {
        Self::from_u32_inner(v)
    }

    fn from_u32_inner(v: u32) -> Option<Self> {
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
    #[cfg(not(feature = "test-hooks"))]
    fn is_quantized(&self) -> bool {
        self.block_size() > 1
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn is_quantized(&self) -> bool {
        self.block_size() > 1
    }

    /// Whether `load_quantized_tensor` can repack the blocks into MLX's affine
    /// `(weight, scales, biases)` triplet. False for the K-quants: their
    /// per-16/32-value sub-scales need the K-quant array contract in
    /// `crate::utils::gguf_kquant`, not affine's one f16 scale per block.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn is_mlx_affine_quantized(&self) -> bool {
        self.is_mlx_affine_quantized_inner()
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn is_mlx_affine_quantized(&self) -> bool {
        self.is_mlx_affine_quantized_inner()
    }

    fn is_mlx_affine_quantized_inner(&self) -> bool {
        matches!(
            self,
            Self::Q4_0 | Self::Q4_1 | Self::Q5_0 | Self::Q5_1 | Self::Q8_0 | Self::PQ2_0
        )
    }

    /// Whether the blocks repack into MLX's native `mxfp4` pair
    /// (`weight`, uint8 E8M0 `scales`, no biases): ggml's MXFP4 is the OCP
    /// MX block MLX already decodes, only with its nibbles interleaved.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn is_mlx_mxfp4_quantized(&self) -> bool {
        matches!(self, Self::MXFP4)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn is_mlx_mxfp4_quantized(&self) -> bool {
        matches!(self, Self::MXFP4)
    }

    /// Whether the blocks repack into MLX's native `nvfp4` pair
    /// (`weight`, uint8 E4M3 `scales`, group_size 16, no biases): ggml's
    /// `block_nvfp4` stores 4x 16-element sub-blocks with split-half nibbles
    /// and UE4M3 scales whose values match MLX `nvfp4` 1:1.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn is_mlx_nvfp4_quantized(&self) -> bool {
        matches!(self, Self::NVFP4)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn is_mlx_nvfp4_quantized(&self) -> bool {
        matches!(self, Self::NVFP4)
    }

    /// Whether the blocks repack into MLX's native `mxfp8` pair
    /// (`weight`, uint8 E8M0 `scales`, group_size 32, no biases): ggml's
    /// `block_mxfp8` (33 bytes / 32 elements: `[u8 e (E8M0 bias 127), u8 qs[32]]`)
    /// matches MLX `mxfp8` bit-for-bit.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn is_mlx_mxfp8_quantized(&self) -> bool {
        matches!(self, Self::MXFP8)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn is_mlx_mxfp8_quantized(&self) -> bool {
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
    #[cfg(not(feature = "test-hooks"))]
    fn recognized_list() -> String {
        Self::recognized_list_inner()
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn recognized_list() -> String {
        Self::recognized_list_inner()
    }

    fn recognized_list_inner() -> String {
        Self::ALL
            .iter()
            .map(|t| format!("{}({})", t.name(), *t as u32))
            .collect::<Vec<_>>()
            .join(", ")
    }

    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn name(&self) -> &'static str {
        self.name_inner()
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn name(&self) -> &'static str {
        self.name_inner()
    }

    fn name_inner(&self) -> &'static str {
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

mod gguf_value_type_vis {
    #[derive(Debug, Clone, Copy)]
    #[repr(u32)]
    pub enum GgufValueType {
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
}

#[cfg(not(feature = "test-hooks"))]
pub(super) use gguf_value_type_vis::GgufValueType;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub use gguf_value_type_vis::GgufValueType;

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

    pub fn as_bool(&self) -> Option<bool> {
        match self {
            Self::Bool(v) => Some(*v),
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

    /// Whether this descriptor is a 1-D zero-element sentinel tensor (e.g.,
    /// `__index_timestep_zero__` in Unsloth Qwen-Image-Edit GGUF files, where
    /// `n_dims = 1`, `dims = [0]`, and payload is 0 bytes).
    pub fn is_empty_sentinel(&self) -> bool {
        self.n_dims == 1 && self.dims.first() == Some(&0)
    }

    /// Total number of elements
    ///
    /// `dims` come straight off the GGUF header, so the product is checked: a
    /// hostile descriptor that overflows u64 is an `Err`, not a panic or a
    /// silently wrapped count.
    pub fn num_elements(&self) -> Result<u64> {
        if self.is_empty_sentinel() {
            return Ok(0);
        }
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

impl GgufFile {
    /// Returns `true` if the GGUF header declares a tensor with the given exact
    /// name (including 0-element sentinel tensors such as `__index_timestep_zero__`).
    pub fn has_tensor(&self, name: &str) -> bool {
        self.tensors.iter().any(|t| t.name == name)
    }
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
            // Multi-dim tensors may never have a zero dimension; 1-D unquantized
            // sentinel tensors (e.g. `__index_timestep_zero__`) are validated
            // below once `tensor_type` is known.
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

        if dims[0] == 0 && tensor_type.is_quantized() {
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

    // Some GGUF writers (e.g. llama-quantize / Unsloth) emit every tensor with
    // GGML_MAX_DIMS = 4 padded with trailing 1s (`[K, N, 1, 1]`, `[H, 1, 1, 1]`).
    // Strip trailing 1s back to canonical rank (matching `ggml_n_dims`) so
    // `plan_tiled_kquant`, embeddings, norms, and 2-D projections see real ranks.
    let file_uses_4d_padding = !tensors.is_empty()
        && tensors.iter().all(|t| t.n_dims == 4)
        && tensors.iter().any(|t| t.dims[2] == 1 && t.dims[3] == 1);
    if file_uses_4d_padding {
        for tensor in &mut tensors {
            while tensor.dims.len() > 1 && tensor.dims.last() == Some(&1) {
                tensor.dims.pop();
            }
            tensor.n_dims = tensor.dims.len() as u32;
        }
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
#[cfg(not(feature = "test-hooks"))]
pub(crate) const GGUF_MAX_BLOCK_COUNT: u64 = 4096;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub const GGUF_MAX_BLOCK_COUNT: u64 = 4096;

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
#[cfg(not(feature = "test-hooks"))]
pub(crate) fn is_gather_only_mxfp8(tensor: &GgufTensorInfo) -> bool {
    is_gather_only_mxfp8_impl(tensor)
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn is_gather_only_mxfp8(tensor: &GgufTensorInfo) -> bool {
    is_gather_only_mxfp8_impl(tensor)
}

#[cfg_attr(not(test), deny(clippy::unwrap_used, clippy::expect_used))]
fn is_gather_only_mxfp8_impl(tensor: &GgufTensorInfo) -> bool {
    tensor.tensor_type == GgufTensorType::MXFP8 && tensor.name == "per_layer_token_embd.weight"
}

/// Repack one 33-byte ggml `block_mxfp8` (`[u8 e (E8M0 bias 127), u8 qs[32]]`)
/// into MLX `mxfp8` layout: 8 little-endian `u32` words (32 sequential OCP FP8
/// E4M3FN bytes) and the verbatim E8M0 scale byte.
#[cfg(not(feature = "test-hooks"))]
pub(crate) fn mxfp8_repack_block(block: &[u8], words: &mut [u32; 8]) -> u8 {
    mxfp8_repack_block_impl(block, words)
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn mxfp8_repack_block(block: &[u8], words: &mut [u32; 8]) -> u8 {
    mxfp8_repack_block_impl(block, words)
}

fn mxfp8_repack_block_impl(block: &[u8], words: &mut [u32; 8]) -> u8 {
    for (j, word) in words.iter_mut().enumerate() {
        let off = 1 + j * 4;
        *word = u32::from_le_bytes([block[off], block[off + 1], block[off + 2], block[off + 3]]);
    }
    block[0]
}

#[cfg(not(feature = "test-hooks"))]
pub(super) fn load_quantized_tensor(
    reader: &mut (impl Read + Seek),
    gguf: &GgufFile,
    tensor: &GgufTensorInfo,
) -> Result<Vec<(String, MxArray)>> {
    load_quantized_tensor_impl(reader, gguf, tensor)
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn load_quantized_tensor(
    reader: &mut (impl Read + Seek),
    gguf: &GgufFile,
    tensor: &GgufTensorInfo,
) -> Result<Vec<(String, MxArray)>> {
    load_quantized_tensor_impl(reader, gguf, tensor)
}

fn load_quantized_tensor_impl(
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
        if tensor.is_empty_sentinel() {
            continue;
        }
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
#[cfg(not(feature = "test-hooks"))]
pub(crate) fn load_gguf_tensor(
    reader: &mut (impl Read + Seek),
    gguf: &GgufFile,
    tensor: &GgufTensorInfo,
    options: GgufLoadOptions,
) -> Result<Vec<(String, MxArray)>> {
    load_gguf_tensor_impl(reader, gguf, tensor, options)
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn load_gguf_tensor(
    reader: &mut (impl Read + Seek),
    gguf: &GgufFile,
    tensor: &GgufTensorInfo,
    options: GgufLoadOptions,
) -> Result<Vec<(String, MxArray)>> {
    load_gguf_tensor_impl(reader, gguf, tensor, options)
}

fn load_gguf_tensor_impl(
    reader: &mut (impl Read + Seek),
    gguf: &GgufFile,
    tensor: &GgufTensorInfo,
    options: GgufLoadOptions,
) -> Result<Vec<(String, MxArray)>> {
    if tensor.is_empty_sentinel() {
        return Ok(Vec::new());
    }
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
#[cfg(not(feature = "test-hooks"))]
pub(crate) fn is_qwen3_dense_main_gguf(gguf: &GgufFile) -> bool {
    is_qwen3_dense_main_gguf_impl(gguf)
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn is_qwen3_dense_main_gguf(gguf: &GgufFile) -> bool {
    is_qwen3_dense_main_gguf_impl(gguf)
}

fn is_qwen3_dense_main_gguf_impl(gguf: &GgufFile) -> bool {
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
        && (metadata
            .get("clip.projector_type")
            .and_then(GgufMetaValue::as_str)
            .is_some_and(|t| matches!(t, "muse-glimmer" | "muse-glimmer-1.5"))
            || metadata
                .get("clip.vision.projector_type")
                .and_then(GgufMetaValue::as_str)
                .is_some_and(|t| matches!(t, "muse-glimmer" | "muse-glimmer-1.5")))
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
#[cfg(not(feature = "test-hooks"))]
pub(crate) fn is_inkling2_dspark_gguf(metadata: &HashMap<String, GgufMetaValue>) -> bool {
    is_inkling2_dspark_gguf_impl(metadata)
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn is_inkling2_dspark_gguf(metadata: &HashMap<String, GgufMetaValue>) -> bool {
    is_inkling2_dspark_gguf_impl(metadata)
}

fn is_inkling2_dspark_gguf_impl(metadata: &HashMap<String, GgufMetaValue>) -> bool {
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

/// The suffixes a quantized tensor group can ship under. Affine / K-quant
/// importers emit `{base}.weight` plus `{base}.scales` / `{base}.biases`, while
/// NVFP4 ModelOpt checkpoints carry optional scalar `{base}.scale` (outer
/// tensor scale) and `{base}.input_scale` sidecars. Loaders probe the sidecar
/// by name to decide a tensor is quantized (e.g. `embed_tokens.scales`), so a
/// rename that moves only `.weight` strands the sidecars under their old names
/// and the group silently degrades to a bare packed weight.
const QUANT_GROUP_SUFFIXES: [&str; 5] = [".weight", ".scales", ".biases", ".scale", ".input_scale"];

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

    if name == "v.patch_embd.weight.1" {
        return Some("model.vision_tower.patch_embedder.patch_embedding.weight.1".to_string());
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

/// Map the companion DFlash / DFlash2 GGUF to a compact, self-contained drafter
/// namespace. The target embedding and lm_head are intentionally absent from
/// this file: Meta's drafter shares both with the target model.
fn muse_glimmer_dflash_name_to_hf(name: &str) -> Option<String> {
    let mut result = name.to_string();
    if result.starts_with("blk.") {
        result = result.replacen("blk.", "layers.", 1);
        if let Some(prefix) = result.strip_suffix(".attn_conv_base") {
            return Some(format!("{prefix}.attention_conv.base_kernel"));
        }
        if let Some(prefix) = result.strip_suffix(".ffn_conv_base") {
            return Some(format!("{prefix}.mlp_conv.base_kernel"));
        }
        result = result.replace(".attn_conv_proj.", ".attention_conv.kernel_projection.");
        result = result.replace(".ffn_conv_proj.", ".mlp_conv.kernel_projection.");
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
    if let Some(renamed) = rename_global_quant_group(
        name,
        "selector_hidden",
        "candidate_selector.hidden_projection",
    ) {
        return Some(renamed);
    }
    if name == "selector_predecessor.weight" {
        return Some("candidate_selector.predecessor_codebook".to_string());
    }
    if let Some(suffix) = name.strip_prefix("selector_predecessor")
        && matches!(suffix, ".scales" | ".biases")
    {
        return Some(format!("candidate_selector.predecessor_codebook{suffix}"));
    }
    if name == "selector_successor.weight" {
        return Some("candidate_selector.successor_codebook".to_string());
    }
    if let Some(suffix) = name.strip_prefix("selector_successor")
        && matches!(suffix, ".scales" | ".biases")
    {
        return Some(format!("candidate_selector.successor_codebook{suffix}"));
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

#[cfg(not(feature = "test-hooks"))]
pub(crate) fn gguf_name_to_hf_for_metadata(
    name: &str,
    metadata: &HashMap<String, GgufMetaValue>,
) -> Option<String> {
    gguf_name_to_hf_for_metadata_impl(name, metadata)
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn gguf_name_to_hf_for_metadata(
    name: &str,
    metadata: &HashMap<String, GgufMetaValue>,
) -> Option<String> {
    gguf_name_to_hf_for_metadata_impl(name, metadata)
}

fn gguf_name_to_hf_for_metadata_impl(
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

#[cfg(not(feature = "test-hooks"))]
pub(super) fn validate_qwen35_standalone_geometry(
    metadata: &HashMap<String, GgufMetaValue>,
) -> Result<()> {
    validate_qwen35_standalone_geometry_impl(metadata)
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn validate_qwen35_standalone_geometry(
    metadata: &HashMap<String, GgufMetaValue>,
) -> Result<()> {
    validate_qwen35_standalone_geometry_impl(metadata)
}

fn validate_qwen35_standalone_geometry_impl(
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
#[cfg(not(feature = "test-hooks"))]
pub(super) fn remap_keys(
    weights: HashMap<String, MxArray>,
    metadata: &HashMap<String, GgufMetaValue>,
) -> Result<HashMap<String, MxArray>> {
    remap_keys_impl(weights, metadata)
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn remap_keys(
    weights: HashMap<String, MxArray>,
    metadata: &HashMap<String, GgufMetaValue>,
) -> Result<HashMap<String, MxArray>> {
    remap_keys_impl(weights, metadata)
}

fn remap_keys_impl(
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
#[cfg(not(feature = "test-hooks"))]
pub(super) fn fixup_qwen35_linear_attn(
    weights: &mut HashMap<String, MxArray>,
    metadata: &HashMap<String, GgufMetaValue>,
    preserve_tiled_layout: bool,
) -> Result<()> {
    fixup_qwen35_linear_attn_impl(weights, metadata, preserve_tiled_layout)
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn fixup_qwen35_linear_attn(
    weights: &mut HashMap<String, MxArray>,
    metadata: &HashMap<String, GgufMetaValue>,
    preserve_tiled_layout: bool,
) -> Result<()> {
    fixup_qwen35_linear_attn_impl(weights, metadata, preserve_tiled_layout)
}

fn fixup_qwen35_linear_attn_impl(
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

#[cfg(not(feature = "test-hooks"))]
pub(super) fn qwen35_mxfp8_dense_fixup_target(
    gguf: &GgufFile,
) -> Option<(&GgufTensorInfo, String)> {
    qwen35_mxfp8_dense_fixup_target_impl(gguf)
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn qwen35_mxfp8_dense_fixup_target(gguf: &GgufFile) -> Option<(&GgufTensorInfo, String)> {
    qwen35_mxfp8_dense_fixup_target_impl(gguf)
}

fn qwen35_mxfp8_dense_fixup_target_impl(gguf: &GgufFile) -> Option<(&GgufTensorInfo, String)> {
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
mod source_quant_profile_vis {
    use crate::models::quant_dispatch::KQuantLayout;

    #[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
    pub struct SourceQuantProfile {
        pub bits: i32,
        pub group_size: i32,
        pub mode: &'static str,
        /// Set when the source block format is symmetric and the converter left the
        /// derived `.biases` companion off disk. Part of the identity, so a
        /// symmetric Q4_0 tensor and an asymmetric Q4_1 tensor no longer collapse
        /// onto one profile and a file holding both is described per tensor.
        pub symmetric_zero_point: Option<i32>,
        /// The byte order the converter WROTE the packed arrays in. `Tiled64` for
        /// the 2-D K-quant linears `tile_kquant_weights_for_disk` permuted before
        /// the save, emitted as the per-tensor `"layout": "t64"` field; the mode
        /// string stays the bare ggml mode. Never set from the GGUF type alone —
        /// it is a property of the written tensor, not of the source block.
        pub(super) layout: KQuantLayout,
    }
}

#[cfg(not(feature = "test-hooks"))]
pub(crate) use source_quant_profile_vis::SourceQuantProfile;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub use source_quant_profile_vis::SourceQuantProfile;

impl SourceQuantProfile {
    /// How the converter writes a tensor of this GGUF type, or `None` when the
    /// tensor lands as a dense float array.
    ///
    /// Deliberately exhaustive — no `_` arm — for the same reason
    /// `GgufTensorType::block_size` is: a quantized type that fell through to
    /// `None` here would be written with no `quantization` entry describing it
    /// and decoded with whatever geometry the runtime happens to default to.
    #[cfg(not(feature = "test-hooks"))]
    pub(super) fn for_gguf_type(ty: GgufTensorType) -> Option<Self> {
        Self::for_gguf_type_inner(ty)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn for_gguf_type(ty: GgufTensorType) -> Option<Self> {
        Self::for_gguf_type_inner(ty)
    }

    fn for_gguf_type_inner(ty: GgufTensorType) -> Option<Self> {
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
    #[cfg(not(feature = "test-hooks"))]
    pub(super) fn is_k_quant(self) -> bool {
        self.is_k_quant_inner()
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn is_k_quant(self) -> bool {
        self.is_k_quant_inner()
    }

    fn is_k_quant_inner(self) -> bool {
        crate::models::quant_dispatch::parse_mode_str(Some(self.mode))
            .is_some_and(crate::models::quant_dispatch::is_kquant_mode)
    }

    /// Whether a tensor with this profile has to be named explicitly in the
    /// config instead of relying on the top-level triple. Affine at group 32 is
    /// the only shape a generic default can reproduce; the K-quant modes carry
    /// ggml geometry no default supplies, and a tiled tensor must say so.
    #[cfg(not(feature = "test-hooks"))]
    pub(super) fn requires_explicit_entry(self) -> bool {
        self.requires_explicit_entry_inner()
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn requires_explicit_entry(self) -> bool {
        self.requires_explicit_entry_inner()
    }

    fn requires_explicit_entry_inner(self) -> bool {
        self.mode != "affine" || self.group_size != 32 || self.layout != KQuantLayout::RowMajor
    }

    #[cfg(not(feature = "test-hooks"))]
    fn to_json(self) -> serde_json::Value {
        self.to_json_inner()
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn to_json(self) -> serde_json::Value {
        self.to_json_inner()
    }

    fn to_json_inner(self) -> serde_json::Value {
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

    #[cfg(not(feature = "test-hooks"))]
    pub(super) fn describe(self) -> String {
        self.describe_inner()
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn describe(self) -> String {
        self.describe_inner()
    }

    fn describe_inner(self) -> String {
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

/// Detect whether a Muse-Glimmer `dflash` GGUF is a DFlash2 drafter (carrying
/// grouped dynamic causal convolutions and a Markov candidate selector) rather
/// than a DFlash-1 drafter. Any DFlash2 metadata key or DFlash2 tensor triggers
/// DFlash2 validation so a partial/corrupt DFlash2 GGUF fails loud instead of
/// silently degrading to DFlash-1.
pub(super) fn is_muse_dflash2_gguf(gguf: &GgufFile) -> bool {
    const DFLASH2_META_KEYS: [&str; 4] = [
        "dflash.conv_kernel_size",
        "dflash.conv_group_size",
        "dflash.selector_rank",
        "dflash.selector_top_k",
    ];
    if DFLASH2_META_KEYS
        .iter()
        .any(|key| gguf.metadata.contains_key(*key))
    {
        return true;
    }
    gguf.tensors.iter().any(|tensor| {
        matches!(
            tensor.name.as_str(),
            "selector_hidden.weight" | "selector_predecessor.weight" | "selector_successor.weight"
        ) || tensor.name.ends_with(".attn_conv_base")
            || tensor.name.ends_with(".attn_conv_proj.weight")
            || tensor.name.ends_with(".ffn_conv_base")
            || tensor.name.ends_with(".ffn_conv_proj.weight")
    })
}

fn read_dflash_u32(gguf: &GgufFile, key: &str) -> Result<u32> {
    let value = gguf
        .metadata
        .get(key)
        .ok_or_else(|| Error::from_reason(format!("DFlash GGUF is missing '{key}'")))?;
    value.as_u32().ok_or_else(|| {
        Error::from_reason(format!(
            "DFlash GGUF metadata '{key}' must be a nonnegative integer that fits u32"
        ))
    })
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
    let read_u32 = |key: &str| read_dflash_u32(gguf, key);
    let target_layers = match gguf.metadata.get("dflash.target_layers") {
        Some(GgufMetaValue::ArrayU32(values)) => values.clone(),
        Some(GgufMetaValue::ArrayI32(values)) => values
            .iter()
            .map(|&value| u32::try_from(value))
            .collect::<std::result::Result<Vec<_>, _>>()
            .map_err(|_| Error::from_reason("DFlash target_layers contains a negative index"))?,
        Some(GgufMetaValue::ArrayU64(values)) => values
            .iter()
            .map(|&value| u32::try_from(value))
            .collect::<std::result::Result<Vec<_>, _>>()
            .map_err(|_| Error::from_reason("DFlash target_layers index exceeds u32"))?,
        Some(GgufMetaValue::ArrayI64(values)) => values
            .iter()
            .map(|&value| u32::try_from(value))
            .collect::<std::result::Result<Vec<_>, _>>()
            .map_err(|_| {
                Error::from_reason("DFlash target_layers contains an out-of-range index")
            })?,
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
    let causal = match gguf.metadata.get("dflash.attention.causal") {
        None => false,
        Some(value) => value.as_bool().ok_or_else(|| {
            Error::from_reason("DFlash GGUF metadata 'dflash.attention.causal' must be a boolean")
        })?,
    };
    let hidden_size = read_u32("dflash.embedding_length")?;
    let mut cfg = serde_json::json!({
        "num_hidden_layers": read_u32("dflash.block_count")?,
        "block_size": read_u32("dflash.block_size")?,
        "hidden_size": hidden_size,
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
        "causal": causal,
    });
    if is_muse_dflash2_gguf(gguf) {
        let conv_kernel_size = read_u32("dflash.conv_kernel_size")?;
        let conv_group_size = read_u32("dflash.conv_group_size")?;
        let selector_rank = read_u32("dflash.selector_rank")?;
        let selector_top_k = read_u32("dflash.selector_top_k")?;
        if conv_kernel_size == 0
            || conv_group_size == 0
            || !hidden_size.is_multiple_of(conv_group_size)
        {
            return Err(Error::from_reason(format!(
                "DFlash2 GGUF has invalid conv geometry: conv_kernel_size={conv_kernel_size}, \
                 conv_group_size={conv_group_size}, hidden_size={hidden_size}"
            )));
        }
        if selector_rank == 0 || selector_top_k == 0 {
            return Err(Error::from_reason(format!(
                "DFlash2 GGUF has invalid selector geometry: selector_rank={selector_rank}, \
                 selector_top_k={selector_top_k}"
            )));
        }
        if let Some(obj) = cfg.as_object_mut() {
            obj.insert(
                "conv_kernel_size".to_string(),
                serde_json::json!(conv_kernel_size),
            );
            obj.insert(
                "conv_group_size".to_string(),
                serde_json::json!(conv_group_size),
            );
            obj.insert(
                "selector_rank".to_string(),
                serde_json::json!(selector_rank),
            );
            obj.insert(
                "selector_top_k".to_string(),
                serde_json::json!(selector_top_k),
            );
            // llama.cpp `LLM_ARCH_DFLASH` (without dsv4_hc_mult / n_lora_kv) uses
            // `LLAMA_ROPE_TYPE_NEOX` (half-split), unlike the target `muse-glimmer`
            // GGUF which uses interleaved `LLAMA_ROPE_TYPE_NORM`.
            obj.insert(
                "rope_layout".to_string(),
                serde_json::Value::String("half_split".to_string()),
            );
        }
    }
    Ok(cfg)
}

#[cfg(any(test, feature = "test-hooks"))]
fn validate_muse_dflash_tensor_descriptors(
    gguf: &GgufFile,
    config: &crate::models::muse_glimmer::config::MuseGlimmerDFlashConfig,
) -> Result<()> {
    validate_muse_dflash_tensor_descriptors_with_vocab(gguf, config, None)
}

fn validate_muse_dflash_tensor_descriptors_with_vocab(
    gguf: &GgufFile,
    config: &crate::models::muse_glimmer::config::MuseGlimmerDFlashConfig,
    target_vocab_size: Option<usize>,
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

    let is_dflash2 = is_muse_dflash2_gguf(gguf);
    let extra_per_layer = if is_dflash2 { 4 } else { 0 };
    let mut required = Vec::<(String, Vec<u64>)>::with_capacity(
        (if is_dflash2 { 6usize } else { 3usize }).saturating_add(
            config
                .num_hidden_layers
                .saturating_mul(11 + extra_per_layer),
        ),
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

    let dflash2_selector = if is_dflash2 {
        let conv_kernel_size = u64::from(read_dflash_u32(gguf, "dflash.conv_kernel_size")?);
        let conv_group_size = u64::from(read_dflash_u32(gguf, "dflash.conv_group_size")?);
        let selector_rank = u64::from(read_dflash_u32(gguf, "dflash.selector_rank")?);
        let selector_top_k = u64::from(read_dflash_u32(gguf, "dflash.selector_top_k")?);
        if conv_kernel_size == 0 || conv_group_size == 0 || !hidden.is_multiple_of(conv_group_size)
        {
            return Err(Error::from_reason(format!(
                "DFlash2 GGUF has invalid conv geometry: conv_kernel_size={conv_kernel_size}, \
                 conv_group_size={conv_group_size}, hidden_size={hidden}"
            )));
        }
        if selector_rank == 0 || selector_top_k == 0 {
            return Err(Error::from_reason(format!(
                "DFlash2 GGUF has invalid selector geometry: selector_rank={selector_rank}, \
                 selector_top_k={selector_top_k}"
            )));
        }
        let groups = hidden / conv_group_size;
        let conv_proj_width = 2u64
            .checked_mul(conv_kernel_size)
            .and_then(|v| v.checked_mul(groups))
            .ok_or_else(|| Error::from_reason("DFlash2 conv projection width overflows u64"))?;
        for index in 0..config.num_hidden_layers {
            let base = format!("blk.{index}");
            required.extend([
                (
                    format!("{base}.attn_conv_base"),
                    vec![2, conv_kernel_size, hidden],
                ),
                (
                    format!("{base}.attn_conv_proj.weight"),
                    vec![conv_proj_width, hidden],
                ),
                (
                    format!("{base}.ffn_conv_base"),
                    vec![2, conv_kernel_size, hidden],
                ),
                (
                    format!("{base}.ffn_conv_proj.weight"),
                    vec![conv_proj_width, hidden],
                ),
            ]);
        }
        required.push((
            "selector_hidden.weight".to_string(),
            vec![selector_rank, hidden],
        ));
        Some((selector_rank, selector_top_k))
    } else {
        None
    };

    let mut descriptors = HashMap::with_capacity(gguf.tensors.len());
    for tensor in &gguf.tensors {
        if descriptors.insert(tensor.name.as_str(), tensor).is_some() {
            return Err(Error::from_reason(format!(
                "DFlash GGUF contains duplicate tensor descriptor '{}'",
                tensor.name
            )));
        }
    }
    let trim_leading_ones = |dims: &[u64], target_rank: usize| -> Vec<u64> {
        let mut actual = dims.iter().rev().copied().collect::<Vec<_>>();
        while actual.len() > target_rank && actual.first() == Some(&1) {
            actual.remove(0);
        }
        actual
    };
    let validate_nvfp4_scalar_sidecars = |weight_name: &str,
                                          tensor: &GgufTensorInfo,
                                          expected_names: &mut std::collections::HashSet<
        String,
    >|
     -> Result<()> {
        if tensor.tensor_type != GgufTensorType::NVFP4 {
            return Ok(());
        }
        let Some(base) = weight_name.strip_suffix(".weight") else {
            return Ok(());
        };
        for suffix in [".scale", ".input_scale"] {
            let sidecar_name = format!("{base}{suffix}");
            let Some(sidecar) = descriptors.get(sidecar_name.as_str()) else {
                continue;
            };
            if !matches!(
                sidecar.tensor_type,
                GgufTensorType::F32 | GgufTensorType::F16 | GgufTensorType::BF16
            ) {
                return Err(Error::from_reason(format!(
                    "DFlash GGUF NVFP4 scale tensor '{sidecar_name}' has unsupported type {:?}; expected F32, F16, or BF16",
                    sidecar.tensor_type
                )));
            }
            let actual = trim_leading_ones(&sidecar.dims, 1);
            if actual != [1] && !actual.is_empty() {
                return Err(Error::from_reason(format!(
                    "DFlash GGUF NVFP4 scale tensor '{sidecar_name}' has MLX shape {actual:?}; expected scalar [1] or []"
                )));
            }
            expected_names.insert(sidecar_name);
        }
        Ok(())
    };

    let mut expected_names = std::collections::HashSet::<String>::with_capacity(
        required.len() + if dflash2_selector.is_some() { 2 } else { 0 },
    );
    for (name, expected) in required {
        let tensor = descriptors.get(name.as_str()).ok_or_else(|| {
            Error::from_reason(format!("DFlash GGUF is missing required tensor '{name}'"))
        })?;
        let actual = trim_leading_ones(&tensor.dims, expected.len());
        if actual != expected {
            return Err(Error::from_reason(format!(
                "DFlash GGUF tensor '{name}' has MLX shape {actual:?}; expected {expected:?} from dflash_config"
            )));
        }
        if !name.ends_with("_norm.weight") {
            validate_nvfp4_scalar_sidecars(&name, tensor, &mut expected_names)?;
        }
        expected_names.insert(name);
    }

    if let Some((selector_rank, selector_top_k)) = dflash2_selector {
        let expected_vocab = target_vocab_size
            .map(|v| dimension("vocab_size", v))
            .transpose()?;
        let mut codebook_vocab: Option<u64> = expected_vocab;
        for name in ["selector_predecessor.weight", "selector_successor.weight"] {
            let tensor = descriptors.get(name).ok_or_else(|| {
                Error::from_reason(format!("DFlash2 GGUF is missing required tensor '{name}'"))
            })?;
            let actual = trim_leading_ones(&tensor.dims, 2);
            if actual.len() != 2 || actual[1] != selector_rank {
                return Err(Error::from_reason(format!(
                    "DFlash2 GGUF tensor '{name}' has MLX shape {actual:?}; expected [vocab_size, {selector_rank}]"
                )));
            }
            let vocab = actual[0];
            if vocab == 0 || vocab <= config.mask_token_id as u64 || vocab < selector_top_k {
                return Err(Error::from_reason(format!(
                    "DFlash2 GGUF tensor '{name}' has invalid vocab dimension {vocab} \
                     (mask_token_id={}, selector_top_k={selector_top_k})",
                    config.mask_token_id
                )));
            }
            if let Some(prev) = codebook_vocab {
                if vocab != prev {
                    return Err(Error::from_reason(format!(
                        "DFlash2 GGUF tensor '{name}' has MLX shape {actual:?}; expected [{prev}, {selector_rank}]"
                    )));
                }
            } else {
                codebook_vocab = Some(vocab);
            }
            // Selector codebooks load via `Embedding` (weight + optional `.scales`/`.biases`),
            // never linear `.scale`/`.input_scale` sidecars, so reject scaled codebooks here
            // rather than passing preflight and failing during DFlash2 load.
            expected_names.insert(name.to_string());
        }
    }

    // Strict tensor accounting: refuse any unknown/unexpected extra tensors so
    // a mismatched or future drafter can never silently drop weights.
    let mut unexpected = descriptors
        .keys()
        .copied()
        .filter(|&name| !expected_names.contains(name))
        .collect::<Vec<_>>();
    if !unexpected.is_empty() {
        unexpected.sort_unstable();
        return Err(Error::from_reason(format!(
            "DFlash GGUF contains unexpected tensors that would be ignored: {unexpected:?}"
        )));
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
        validate_muse_dflash_tensor_descriptors_with_vocab(
            gguf,
            validated
                .dflash_config
                .as_ref()
                .ok_or_else(|| Error::from_reason("validated DFlash config must be present"))?,
            Some(validated.text_config.vocab_size),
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

fn preflight_muse_dflash_gguf_parsed(
    gguf: &GgufFile,
    input_path: &Path,
    target_config_json: &serde_json::Value,
) -> Result<()> {
    super::gguf_source::reject_split(gguf, input_path)?;
    source_quantization_profiles(gguf, true)?;
    let mut target = target_config_json.clone();
    target["dflash_config"] = muse_dflash_config_value(gguf)?;
    let merged = serde_json::to_string(&target).map_err(|error| {
        Error::from_reason(format!("Failed to serialize DFlash preflight: {error}"))
    })?;
    let validated = crate::models::muse_glimmer::config::MuseGlimmerConfig::from_json_str(&merged)?;
    validate_muse_dflash_tensor_descriptors_with_vocab(
        gguf,
        validated
            .dflash_config
            .as_ref()
            .ok_or_else(|| Error::from_reason("validated DFlash config must be present"))?,
        Some(validated.text_config.vocab_size),
    )?;
    Ok(())
}

/// Header-only DFlash validation for the CLI's transactional ordering. This
/// runs before the primary conversion touches its output directory.
#[napi]
pub fn preflight_muse_dflash_gguf(input_path: String, target_config_dir: String) -> Result<()> {
    let gguf = parse_gguf(&input_path)?;
    super::gguf_source::reject_split(&gguf, Path::new(&input_path))?;
    let target: serde_json::Value = serde_json::from_str(
        &fs::read_to_string(Path::new(&target_config_dir).join("config.json")).map_err(
            |error| {
                Error::from_reason(format!(
                    "Muse-Glimmer --draft preflight could not read target config: {error}"
                ))
            },
        )?,
    )
    .map_err(|error| Error::from_reason(format!("Invalid Muse-Glimmer target config: {error}")))?;
    preflight_muse_dflash_gguf_parsed(&gguf, Path::new(&input_path), &target)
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
            if recipe == "nvfp4_mxfp8" {
                return Err(Error::from_reason(
                    "--q-recipe nvfp4_mxfp8 is supported only for SafeTensors checkpoints (requires power-of-two NVFP4 lift)."
                        .to_string(),
                ));
            }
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
#[cfg(not(feature = "test-hooks"))]
pub(crate) const NATIVE_GGUF_ASSETS_FORMAT: u32 = 10;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub const NATIVE_GGUF_ASSETS_FORMAT: u32 = 10;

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

mod qwen35_native_cache_lock_vis {
    pub struct Qwen35NativeCacheLock {
        pub(super) _file: std::fs::File,
    }
}
use qwen35_native_cache_lock_vis::Qwen35NativeCacheLock;

impl Qwen35NativeCacheLock {
    #[cfg(not(feature = "test-hooks"))]
    fn acquire(path: &Path) -> std::io::Result<Self> {
        Self::acquire_inner(path)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn acquire(path: &Path) -> std::io::Result<Self> {
        Self::acquire_inner(path)
    }

    fn acquire_inner(path: &Path) -> std::io::Result<Self> {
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

/// Verify that a cached `native-gguf` directory's `config.json` marks the exact
/// same `"layout": "t64"` prefixes as the current GGUF import plan.
///
/// Older cache entries created before 4-D GGUF shape trimming (or under a
/// different `MLX_DISABLE_KQUANT_TILED` setting) can share the same format
/// version and source/asset digests while marking `0` t64 prefixes; treating
/// those entries as stale triggers a clean rebuild instead of failing later in
/// `GgufCheckpoint::check_asset_config`.
fn native_gguf_cached_t64_matches(
    output_dir: &Path,
    expected_tiled_prefixes: &std::collections::BTreeSet<String>,
) -> bool {
    let Ok(bytes) = fs::read(output_dir.join("config.json")) else {
        return false;
    };
    let Ok(config) = serde_json::from_slice::<serde_json::Value>(&bytes) else {
        return false;
    };
    crate::engine::checkpoint_source::t64_prefixes(&config) == *expected_tiled_prefixes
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
#[cfg(all(any(test, feature = "test-hooks"), unix))]
#[allow(dead_code)]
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
mod in_flight_prepare_vis {
    pub struct InFlightPrepare {
        pub(super) key: String,
        pub(super) armed: bool,
    }
}
use in_flight_prepare_vis::InFlightPrepare;

impl InFlightPrepare {
    #[cfg(not(feature = "test-hooks"))]
    fn arm(key: String) -> Self {
        Self::arm_inner(key)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn arm(key: String) -> Self {
        Self::arm_inner(key)
    }

    fn arm_inner(key: String) -> Self {
        native_gguf_in_flight_keys()
            .lock()
            .unwrap_or_else(|poison| poison.into_inner())
            .insert(key.clone());
        Self { key, armed: true }
    }

    /// The provisional lease now protects the dir: clear the in-flight flag.
    #[cfg(not(feature = "test-hooks"))]
    fn disarm(self) {
        self.disarm_inner();
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn disarm(self) {
        self.disarm_inner();
    }

    fn disarm_inner(mut self) {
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

#[cfg(any(test, feature = "test-hooks"))]
mod test_hook_statics {
    use std::collections::HashMap;
    use std::path::{Path, PathBuf};

    /// Keyed by canonical input so parallel tests cannot consume each other's hook.
    pub static NATIVE_GGUF_POST_PLAN_TEST_HOOKS: std::sync::LazyLock<
        std::sync::Mutex<HashMap<PathBuf, fn(&Path)>>,
    > = std::sync::LazyLock::new(|| std::sync::Mutex::new(HashMap::new()));

    /// Test-only pause inside `prepare_gguf_assets_in`: fires after the
    /// provisional lease registers and before the post-publish sweep — and only
    /// for the prepare running against the expected cache root, so a parallel
    /// cargo-test prepare on a different root cannot steal the pause. The
    /// prepare then sleeps long enough for the test to abort its task — an
    /// async sleep, never a blocking receive, because this future may run on a
    /// single-threaded runtime whose only worker a blocking wait would starve.
    #[cfg(unix)]
    pub static POST_LEASE_SWEEP_PAUSE: std::sync::Mutex<
        Option<(PathBuf, std::sync::mpsc::SyncSender<()>)>,
    > = std::sync::Mutex::new(None);
}

#[cfg(any(test, feature = "test-hooks"))]
fn run_native_gguf_post_plan_test_hook(input: &Path) {
    let hook = test_hook_statics::NATIVE_GGUF_POST_PLAN_TEST_HOOKS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .get(input)
        .copied();
    if let Some(hook) = hook {
        hook(input);
    }
}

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
mod native_gguf_sweep_digests_vis {
    use std::collections::HashMap;
    use std::path::PathBuf;

    #[derive(Default)]
    pub struct NativeGgufSweepDigests {
        pub(super) identities: HashMap<PathBuf, Option<String>>,
        pub(super) assets: HashMap<PathBuf, Option<String>>,
    }
}
use native_gguf_sweep_digests_vis::NativeGgufSweepDigests;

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
#[cfg(not(feature = "test-hooks"))]
pub(crate) fn resolve_gguf_shards(first: &Path, count: u32) -> Result<Vec<PathBuf>> {
    resolve_gguf_shards_impl(first, count)
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn resolve_gguf_shards(first: &Path, count: u32) -> Result<Vec<PathBuf>> {
    resolve_gguf_shards_impl(first, count)
}

#[cfg_attr(not(test), deny(clippy::unwrap_used, clippy::expect_used))]
fn resolve_gguf_shards_impl(first: &Path, count: u32) -> Result<Vec<PathBuf>> {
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

#[cfg_attr(not(feature = "test-hooks"), allow(dead_code))]
pub(crate) fn resolve_muse_glimmer_gguf_source(path: &Path) -> Result<Option<PathBuf>> {
    resolve_muse_glimmer_gguf_source_with_companion(path, true)
}

/// Resolve a Muse-Glimmer GGUF file or directory without overriding an existing
/// SafeTensors checkpoint. When `load_companion_draft` is `false`, ignores
/// `dflash-*.gguf` sibling files during directory scan so a malformed companion
/// cannot block text-only target resolution.
pub(crate) fn resolve_muse_glimmer_gguf_source_with_companion(
    path: &Path,
    load_companion_draft: bool,
) -> Result<Option<PathBuf>> {
    resolve_native_gguf_source_matching_gguf_filtered(
        path,
        |candidate| {
            !load_companion_draft
                && candidate.file_name().is_some_and(|name| {
                    let lower = name.to_string_lossy().to_ascii_lowercase();
                    lower.starts_with("dflash-") && lower.ends_with(".gguf")
                })
        },
        |gguf| {
            gguf.metadata
                .get("general.architecture")
                .and_then(GgufMetaValue::as_str)
                == Some("muse-glimmer")
        },
        "Muse-Glimmer",
    )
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
#[cfg(not(feature = "test-hooks"))]
pub(crate) fn resolve_qwen3_gguf_source(path: &Path) -> Result<Option<PathBuf>> {
    resolve_qwen3_gguf_source_impl(path)
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn resolve_qwen3_gguf_source(path: &Path) -> Result<Option<PathBuf>> {
    resolve_qwen3_gguf_source_impl(path)
}

fn resolve_qwen3_gguf_source_impl(path: &Path) -> Result<Option<PathBuf>> {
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
    resolve_native_gguf_source_matching_gguf_filtered(path, |_| false, matches_main, family)
}

fn resolve_native_gguf_source_matching_gguf_filtered(
    path: &Path,
    skip_candidate: impl Fn(&Path) -> bool,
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
        if candidate.is_file()
            && is_gguf(&candidate)
            && !skip_candidate(&candidate)
            && matches_main(&parse_gguf(&candidate)?)
        {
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
mod gemma4_mmproj_kind_vis {
    #[derive(Clone, Copy)]
    pub enum Gemma4MmprojKind {
        /// Unified encoder-free media projector (`gemma4uv` / `gemma4ua`).
        UnifiedMedia,
        /// Standard SigLIP vision tower (`gemma4v`).
        SigLipVision,
    }
}
use gemma4_mmproj_kind_vis::Gemma4MmprojKind;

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

fn is_gguf_name_separator(b: u8) -> bool {
    matches!(b, b'-' | b'_' | b'.')
}

/// True when ASCII `token` appears in lowercase `base_lower` bounded by the
/// string edge or a GGUF name separator (`-`, `_`, `.`).
fn has_gguf_name_token(base_lower: &str, token: &str) -> bool {
    let haystack = base_lower.as_bytes();
    let needle = token.as_bytes();
    if needle.is_empty() || haystack.len() < needle.len() {
        return false;
    }
    for at in 0..=(haystack.len() - needle.len()) {
        if &haystack[at..at + needle.len()] == needle {
            let left_ok = at == 0 || is_gguf_name_separator(haystack[at - 1]);
            let end = at + needle.len();
            let right_ok = end == haystack.len() || is_gguf_name_separator(haystack[end]);
            if left_ok && right_ok {
                return true;
            }
        }
    }
    false
}

/// Precision tier preference for Muse-Glimmer DFlash companions:
/// - Metal (`prefer_q8 = true`): `Q8_0`/`Q8` > `BF16` > `F16`/`F32` > `NVFP4` > `Q4_K_M`/`Q4_K`/`Q4_0` > other.
/// - CUDA/other (`prefer_q8 = false`): `NVFP4` > `Q8_0`/`Q8` > `BF16` > `F16`/`F32` > `Q4_K_M`/`Q4_K`/`Q4_0` > other.
fn muse_glimmer_dflash_dtype_tier_for(path: &Path, prefer_q8: bool) -> u8 {
    let name = path
        .file_name()
        .unwrap_or_default()
        .to_string_lossy()
        .to_ascii_lowercase();
    let base = name.strip_suffix(".gguf").unwrap_or(&name);
    const METAL_TIERS: &[&[&str]] = &[
        &["q8_0", "q8"],
        &["bf16"],
        &["f16", "f32"],
        &["nvfp4"],
        &["q4_k_m", "q4_k", "q4_0"],
    ];
    const CUDA_TIERS: &[&[&str]] = &[
        &["nvfp4"],
        &["q8_0", "q8"],
        &["bf16"],
        &["f16", "f32"],
        &["q4_k_m", "q4_k", "q4_0"],
    ];
    let tiers = if prefer_q8 { METAL_TIERS } else { CUDA_TIERS };
    for (tier, tokens) in tiers.iter().enumerate() {
        if tokens.iter().any(|token| has_gguf_name_token(base, token)) {
            return tier as u8;
        }
    }
    tiers.len() as u8
}

/// Backend-aware precision tier preference for Muse-Glimmer DFlash companions:
/// Metal prefers `Q8_0`/`Q8` > `BF16` > `F16`/`F32` > `NVFP4` > `Q4_*` (fast
/// load-time `a4g64@t64` requantization); CUDA prefers `NVFP4` > `Q8_0`/`Q8` >
/// `BF16` > `F16`/`F32` > `Q4_*`.
fn muse_glimmer_dflash_dtype_tier(path: &Path) -> u8 {
    let prefer_q8 =
        crate::accelerator::host_has_metal() && !crate::accelerator::cuda_ops_available();
    muse_glimmer_dflash_dtype_tier_for(path, prefer_q8)
}

/// Prefer an explicitly paired draft, then the publisher's shared K-quant
/// draft. Otherwise scan `parent`, `parent/dflash`, and `parent/draft`
/// together and pick the unique highest-priority precision tier for the active
/// backend (`Q8_0`/`Q8` > `BF16` > `F16`/`F32` > `NVFP4` > `Q4_*` on Metal;
/// `NVFP4` > `Q8_0`/`Q8` > `BF16` > `F16`/`F32` > `Q4_*` on CUDA), failing
/// closed on a tie at the best tier. Draft geometry and the complete tensor
/// inventory are validated before any target import.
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
    let mut by_canonical: HashMap<PathBuf, u8> = HashMap::new();
    let mut target_config_json: Option<serde_json::Value> = None;
    let mut config_error: Option<Error> = None;
    let mut scan_dflash_dir = |dir: &Path| {
        if !dir.is_dir() || config_error.is_some() {
            return;
        }
        let entries = match fs::read_dir(dir) {
            Ok(entries) => entries,
            Err(err) => {
                warn!(
                    "Muse-Glimmer: failed to scan '{}' for DFlash companions ({err}); skipping",
                    dir.display()
                );
                return;
            }
        };
        for entry in entries {
            let Ok(entry) = entry else {
                continue;
            };
            let path = entry.path();
            let name = path.file_name().unwrap_or_default().to_string_lossy();
            let lower = name.to_ascii_lowercase();
            if !(path.is_file() && lower.starts_with("dflash-") && lower.ends_with(".gguf")) {
                continue;
            }
            match parse_gguf(&path) {
                Ok(parsed) if is_muse_glimmer_dflash_gguf(&parsed.metadata) => {
                    let target_cfg = match target_config_json.as_ref() {
                        Some(cfg) => cfg,
                        None => {
                            let cfg_path = parent.join("config.json");
                            match fs::read_to_string(&cfg_path)
                                .map_err(|err| {
                                    Error::from_reason(format!(
                                        "Muse-Glimmer draft discovery could not read target config '{}': {err}",
                                        cfg_path.display()
                                    ))
                                })
                                .and_then(|raw| {
                                    serde_json::from_str::<serde_json::Value>(&raw).map_err(|err| {
                                        Error::from_reason(format!(
                                            "Invalid Muse-Glimmer target config '{}': {err}",
                                            cfg_path.display()
                                        ))
                                    })
                                }) {
                                Ok(cfg) => target_config_json.insert(cfg),
                                Err(err) => {
                                    config_error = Some(err);
                                    return;
                                }
                            }
                        }
                    };
                    if let Err(err) = preflight_muse_dflash_gguf_parsed(&parsed, &path, target_cfg)
                    {
                        warn!(
                            "Muse-Glimmer: ignoring incompatible DFlash candidate '{}': {}",
                            path.display(),
                            err.reason
                        );
                        continue;
                    }
                    // Rank by logical filename so symlinked cache blobs keep their
                    // precision token, while deduplicating by canonical path.
                    let tier = muse_glimmer_dflash_dtype_tier(&path);
                    match path.canonicalize() {
                        Ok(canon) => {
                            by_canonical
                                .entry(canon)
                                .and_modify(|existing| *existing = (*existing).min(tier))
                                .or_insert(tier);
                        }
                        Err(err) => warn!(
                            "Muse-Glimmer: failed to canonicalize DFlash candidate '{}': {err}; skipping",
                            path.display()
                        ),
                    }
                }
                Ok(_) => {}
                Err(err) => warn!(
                    "Muse-Glimmer: ignoring unreadable DFlash candidate '{}': {err}",
                    path.display()
                ),
            }
        }
    };
    scan_dflash_dir(parent);
    for sub in ["dflash", "draft"] {
        scan_dflash_dir(&parent.join(sub));
    }
    if let Some(err) = config_error {
        return Err(err);
    }
    if by_canonical.is_empty() {
        return Ok(None);
    }
    let best_tier = by_canonical.values().copied().min().unwrap_or(u8::MAX);
    let mut at_best: Vec<PathBuf> = by_canonical
        .into_iter()
        .filter_map(|(path, tier)| (tier == best_tier).then_some(path))
        .collect();
    if at_best.len() == 1 {
        return Ok(at_best.pop());
    }
    Err(Error::from_reason(format!(
        "Ambiguous Muse-Glimmer DFlash companions beside '{}'; name the matching companion '{}'",
        input.display(),
        exact.display()
    )))
}

fn muse_glimmer_native_preflight(
    input: &Path,
    load_companion_draft: bool,
) -> Result<(PathBuf, Option<PathBuf>)> {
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
    let draft = if load_companion_draft {
        let draft = muse_glimmer_native_draft(&input)?;
        if let Some(draft) = &draft {
            preflight_muse_dflash_gguf(
                draft.to_string_lossy().into_owned(),
                parent.to_string_lossy().into_owned(),
            )?;
        }
        draft
    } else {
        None
    };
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

mod native_gguf_family_vis {
    #[derive(Clone, Copy, PartialEq, Eq, Debug)]
    pub enum NativeGgufFamily {
        Qwen3,
        Qwen35,
        Qwen35Moe,
        Qwen3Moe,
        Clef,
        Gemma4,
        MuseGlimmer,
        Inkling2,
    }
}

#[cfg(not(feature = "test-hooks"))]
pub(crate) use native_gguf_family_vis::NativeGgufFamily;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub use native_gguf_family_vis::NativeGgufFamily;

/// Prepare a leased, small asset directory for a Muse-Glimmer GGUF target
/// without loading or repacking weights. It holds config/tokenizer/template
/// assets and `gguf-source.json`, which records the target and optional DFlash
/// companion; it holds no packed-weight files. Hosts can apply per-session
/// config overlays without modifying sources, but must preserve that source
/// record. Each returned directory carries one lease reference.
#[napi]
pub async fn prepare_muse_glimmer_gguf(
    model_path: String,
    load_companion_draft: Option<bool>,
) -> Result<String> {
    Ok(prepare_gguf_assets_with_companion(
        Path::new(&model_path),
        NativeGgufFamily::MuseGlimmer,
        load_companion_draft.unwrap_or(true),
    )
    .await?
    .asset_dir
    .to_string_lossy()
    .into_owned())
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
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn check_main_header(self, header: &GgufFile, path: &Path) -> Result<()> {
        self.check_main_header_inner(header, path)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn check_main_header(self, header: &GgufFile, path: &Path) -> Result<()> {
        self.check_main_header_inner(header, path)
    }

    fn check_main_header_inner(self, header: &GgufFile, path: &Path) -> Result<()> {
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

    #[cfg(not(feature = "test-hooks"))]
    fn layout(self) -> &'static str {
        self.layout_inner()
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn layout(self) -> &'static str {
        self.layout_inner()
    }

    fn layout_inner(self) -> &'static str {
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
/// Return whether a filename matches a Qwen3-VL / Qwen3.5 mmproj companion
/// (`mmproj-*.gguf` or `*.mmproj-*.gguf`, case-insensitive).
#[cfg(not(feature = "test-hooks"))]
pub(crate) fn is_qwen3vl_mmproj_filename(name: &str) -> bool {
    is_qwen3vl_mmproj_filename_impl(name)
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn is_qwen3vl_mmproj_filename(name: &str) -> bool {
    is_qwen3vl_mmproj_filename_impl(name)
}

fn is_qwen3vl_mmproj_filename_impl(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    (lower.starts_with("mmproj-") || lower.contains(".mmproj-")) && lower.ends_with(".gguf")
}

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
        if path.is_file() && is_qwen3vl_mmproj_filename(&name) {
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

/// Discover a matching Qwen3-VL `mmproj-*.gguf` or `*.mmproj-*.gguf` vision
/// projector inside `dir`.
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

/// Pick a Qwen3.5 `mmproj-*.gguf` vision projector for `input`.
/// When `disable_vision` is `true`, skips sibling auto-discovery and returns
/// `Ok(None)` (rejecting a conflicting `explicit_mmproj`).
/// When `explicit_mmproj` is `Some(path)`, validates and returns that exact
/// projector instead of scanning sibling files. Otherwise opportunistically
/// scans the parent directory: Prism-Hadamard sources remain text-only,
/// mismatched projector widths are ignored, ambiguous ties at the same dtype
/// tier fail closed, and plain text-only directories degrade cleanly to `None`.
fn qwen35_native_mmproj(
    input: &Path,
    explicit_mmproj: Option<&Path>,
    disable_vision: bool,
) -> Result<Option<PathBuf>> {
    if disable_vision {
        if explicit_mmproj.is_some() {
            return Err(Error::from_reason(
                "Qwen3.5: cannot set both disableVision=true and mmprojPath",
            ));
        }
        return Ok(None);
    }
    let main_gguf = parse_gguf(input)?;
    if prism_hadamard_config(&main_gguf)?.is_some() {
        if explicit_mmproj.is_some() {
            return Err(Error::from_reason(
                "prism.hadamard sources are text-only and cannot be paired with a companion GGUF",
            ));
        }
        return Ok(None);
    }
    let backbone_embedding_length = main_gguf
        .metadata
        .get("qwen35.embedding_length")
        .and_then(|value| value.as_u64());
    if let Some(explicit_path) = explicit_mmproj {
        if !explicit_path.is_file() {
            return Err(Error::from_reason(format!(
                "Qwen3.5 mmproj '{}' does not exist or is not a file",
                explicit_path.display()
            )));
        }
        let canonical = explicit_path.canonicalize().map_err(|error| {
            Error::from_reason(format!(
                "Failed to resolve Qwen3.5 mmproj '{}': {error}",
                explicit_path.display()
            ))
        })?;
        let file_len = fs::metadata(&canonical)
            .map_err(|error| {
                Error::from_reason(format!(
                    "Failed to stat Qwen3.5 mmproj '{}': {error}",
                    canonical.display()
                ))
            })?
            .len();
        let parsed = parse_gguf(&canonical).map_err(|error| {
            Error::from_reason(format!(
                "Failed to parse Qwen3.5 mmproj '{}': {}",
                canonical.display(),
                error.reason
            ))
        })?;
        if !is_qwen3vl_mmproj_gguf(&parsed, backbone_embedding_length) {
            let dim_clause = backbone_embedding_length
                .map(|dim| format!(", projection_dim={dim}"))
                .unwrap_or_default();
            return Err(Error::from_reason(format!(
                "Invalid Qwen3.5 mmproj '{}': expected an unsplit float Qwen3-VL vision projector \
                 (architecture=clip, projector_type=qwen3vl_merger, non-DeepStack{dim_clause})",
                canonical.display()
            )));
        }
        super::gguf_source::check_tensor_bounds(&parsed, file_len, &canonical)?;
        return Ok(Some(canonical));
    }
    let parent = input.parent().unwrap_or(Path::new("."));
    discover_qwen3vl_mmproj_in_dir(parent, backbone_embedding_length, "Qwen3.5")
}

/// Family checks that run before any cache work: the main GGUF's architecture,
/// required sibling assets, and the companion pick (Gemma4 media projector,
/// Muse-Glimmer DFlash draft, Qwen3.5 mmproj, Inkling2 vision projector).
/// Returns the canonical main parts: every part of a split qwen35 / qwen35moe
/// GGUF, one file otherwise.
#[cfg(any(test, feature = "test-hooks"))]
#[doc(hidden)]
pub fn native_gguf_preflight(
    input: &Path,
    family: NativeGgufFamily,
) -> Result<(Vec<PathBuf>, Option<PathBuf>)> {
    native_gguf_preflight_impl(input, family, None, false, true)
}

#[cfg(not(feature = "test-hooks"))]
#[allow(dead_code)]
pub(crate) fn native_gguf_preflight_with_mmproj(
    input: &Path,
    family: NativeGgufFamily,
    explicit_mmproj: Option<&Path>,
) -> Result<(Vec<PathBuf>, Option<PathBuf>)> {
    native_gguf_preflight_impl(input, family, explicit_mmproj, false, true)
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn native_gguf_preflight_with_mmproj(
    input: &Path,
    family: NativeGgufFamily,
    explicit_mmproj: Option<&Path>,
) -> Result<(Vec<PathBuf>, Option<PathBuf>)> {
    native_gguf_preflight_impl(input, family, explicit_mmproj, false, true)
}

#[cfg(not(feature = "test-hooks"))]
#[allow(dead_code)]
pub(crate) fn native_gguf_preflight_with_vision_options(
    input: &Path,
    family: NativeGgufFamily,
    explicit_mmproj: Option<&Path>,
    disable_vision: bool,
) -> Result<(Vec<PathBuf>, Option<PathBuf>)> {
    native_gguf_preflight_impl(input, family, explicit_mmproj, disable_vision, true)
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn native_gguf_preflight_with_vision_options(
    input: &Path,
    family: NativeGgufFamily,
    explicit_mmproj: Option<&Path>,
    disable_vision: bool,
) -> Result<(Vec<PathBuf>, Option<PathBuf>)> {
    native_gguf_preflight_impl(input, family, explicit_mmproj, disable_vision, true)
}

fn native_gguf_preflight_impl(
    input: &Path,
    family: NativeGgufFamily,
    explicit_mmproj: Option<&Path>,
    disable_vision: bool,
    load_companion_draft: bool,
) -> Result<(Vec<PathBuf>, Option<PathBuf>)> {
    use super::gguf_source::{merge_split_headers, resolve_main_parts};
    match family {
        NativeGgufFamily::Qwen35 => {
            let parts = resolve_main_parts(input)?;
            let mmproj = qwen35_native_mmproj(&parts[0], explicit_mmproj, disable_vision)?;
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
        NativeGgufFamily::MuseGlimmer => muse_glimmer_native_preflight(input, load_companion_draft)
            .map(|(main, companion)| (vec![main], companion)),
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
#[allow(dead_code)]
pub(crate) async fn prepare_gguf_assets(
    input: &Path,
    family: NativeGgufFamily,
) -> Result<crate::engine::checkpoint_source::GgufCheckpoint> {
    prepare_gguf_assets_with_options(input, family, None, false, true).await
}

#[allow(dead_code)]
pub(crate) async fn prepare_gguf_assets_with_vision_options(
    input: &Path,
    family: NativeGgufFamily,
    explicit_mmproj: Option<&Path>,
    disable_vision: bool,
) -> Result<crate::engine::checkpoint_source::GgufCheckpoint> {
    prepare_gguf_assets_with_options(input, family, explicit_mmproj, disable_vision, true).await
}

#[allow(dead_code)]
pub(crate) async fn prepare_gguf_assets_with_companion(
    input: &Path,
    family: NativeGgufFamily,
    load_companion_draft: bool,
) -> Result<crate::engine::checkpoint_source::GgufCheckpoint> {
    prepare_gguf_assets_with_options(input, family, None, false, load_companion_draft).await
}

pub(crate) async fn prepare_gguf_assets_with_options(
    input: &Path,
    family: NativeGgufFamily,
    explicit_mmproj: Option<&Path>,
    disable_vision: bool,
    load_companion_draft: bool,
) -> Result<crate::engine::checkpoint_source::GgufCheckpoint> {
    let root = native_gguf_cache_root()?;
    prepare_gguf_assets_in_with_options(
        input,
        family,
        &root,
        explicit_mmproj,
        disable_vision,
        load_companion_draft,
    )
    .await
}

#[cfg(any(test, feature = "test-hooks"))]
#[doc(hidden)]
pub async fn prepare_gguf_assets_in(
    input: &Path,
    family: NativeGgufFamily,
    cache_root: &Path,
) -> Result<crate::engine::checkpoint_source::GgufCheckpoint> {
    prepare_gguf_assets_in_impl(input, family, cache_root, None, false, true).await
}

#[allow(dead_code)]
pub(crate) async fn prepare_gguf_assets_in_with_vision_options(
    input: &Path,
    family: NativeGgufFamily,
    cache_root: &Path,
    explicit_mmproj: Option<&Path>,
    disable_vision: bool,
) -> Result<crate::engine::checkpoint_source::GgufCheckpoint> {
    prepare_gguf_assets_in_impl(
        input,
        family,
        cache_root,
        explicit_mmproj,
        disable_vision,
        true,
    )
    .await
}

#[cfg(not(feature = "test-hooks"))]
#[allow(dead_code)]
pub(crate) async fn prepare_gguf_assets_in_with_companion(
    input: &Path,
    family: NativeGgufFamily,
    cache_root: &Path,
    load_companion_draft: bool,
) -> Result<crate::engine::checkpoint_source::GgufCheckpoint> {
    prepare_gguf_assets_in_impl(input, family, cache_root, None, false, load_companion_draft).await
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub async fn prepare_gguf_assets_in_with_companion(
    input: &Path,
    family: NativeGgufFamily,
    cache_root: &Path,
    load_companion_draft: bool,
) -> Result<crate::engine::checkpoint_source::GgufCheckpoint> {
    prepare_gguf_assets_in_impl(input, family, cache_root, None, false, load_companion_draft).await
}

pub(crate) async fn prepare_gguf_assets_in_with_options(
    input: &Path,
    family: NativeGgufFamily,
    cache_root: &Path,
    explicit_mmproj: Option<&Path>,
    disable_vision: bool,
    load_companion_draft: bool,
) -> Result<crate::engine::checkpoint_source::GgufCheckpoint> {
    prepare_gguf_assets_in_impl(
        input,
        family,
        cache_root,
        explicit_mmproj,
        disable_vision,
        load_companion_draft,
    )
    .await
}

async fn prepare_gguf_assets_in_impl(
    input: &Path,
    family: NativeGgufFamily,
    cache_root: &Path,
    explicit_mmproj: Option<&Path>,
    disable_vision: bool,
    load_companion_draft: bool,
) -> Result<crate::engine::checkpoint_source::GgufCheckpoint> {
    use crate::engine::checkpoint_source::{
        GgufCheckpoint, native_import_plans, open_gguf_main, open_gguf_source,
        write_gguf_source_json,
    };

    let (parts, companion) = native_gguf_preflight_impl(
        input,
        family,
        explicit_mmproj,
        disable_vision,
        load_companion_draft,
    )?;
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
    #[cfg(any(test, feature = "test-hooks"))]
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
    } else if family == NativeGgufFamily::Qwen35 && companion.is_none() {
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
        ) && native_gguf_cached_t64_matches(dir, &main_plan.tiled_prefixes)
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

    #[cfg(all(any(test, feature = "test-hooks"), unix))]
    {
        let armed_pause = {
            let mut pause = test_hook_statics::POST_LEASE_SWEEP_PAUSE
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

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
#[cfg_attr(not(test), allow(dead_code, clippy::unwrap_used, clippy::expect_used))]
pub mod gguf_test_hooks {
    use std::collections::{BTreeMap, BTreeSet, HashMap};
    use std::fs;
    use std::io::{Read, Seek};
    use std::path::{Path, PathBuf};

    use napi::bindgen_prelude::Result;

    use crate::array::MxArray;
    use crate::engine::checkpoint_source::GgufCheckpoint;
    use crate::models::muse_glimmer::config::MuseGlimmerDFlashConfig;
    use crate::utils::gguf_kquant::{KQuantArrays, KQuantFormat};
    use crate::utils::imatrix::ImatrixData;

    use super::{GgufFile, GgufMetaValue, GgufTensorInfo, SourceQuantProfile};

    pub const JOYAI_LLM_PRE_TOKENIZER: &str = super::JOYAI_LLM_PRE_TOKENIZER;
    pub const NATIVE_GGUF_STAGING_INFIX: &str = super::NATIVE_GGUF_STAGING_INFIX;
    pub const QWEN35_INLINE_MTP_INDEX_METADATA: &str = super::QWEN35_INLINE_MTP_INDEX_METADATA;

    pub use super::gemma4_mmproj_kind_vis::Gemma4MmprojKind;
    pub use super::in_flight_prepare_vis::InFlightPrepare;
    pub use super::native_gguf_sweep_digests_vis::NativeGgufSweepDigests;
    pub use super::qwen35_native_cache_lock_vis::Qwen35NativeCacheLock;
    pub use super::test_hook_statics::NATIVE_GGUF_POST_PLAN_TEST_HOOKS;
    #[cfg(unix)]
    pub use super::test_hook_statics::POST_LEASE_SWEEP_PAUSE;

    #[derive(Clone, Debug)]
    pub struct TestPrismHadamardConfig {
        pub version: u32,
        pub block_size: i32,
        pub transform: String,
        pub axis: String,
        pub sign_mode: String,
        pub weight_names: Vec<String>,
        pub inverse_weight_names: Vec<String>,
        pub sign_widths: Vec<i32>,
        pub sign_values: Vec<i32>,
        pub gdn_v_grouped: bool,
    }

    pub fn prism_hadamard_config(gguf: &GgufFile) -> Result<Option<TestPrismHadamardConfig>> {
        Ok(
            super::prism_hadamard_config(gguf)?.map(|c| TestPrismHadamardConfig {
                version: c.version,
                block_size: c.block_size,
                transform: c.transform,
                axis: c.axis,
                sign_mode: c.sign_mode,
                weight_names: c.weight_names,
                inverse_weight_names: c.inverse_weight_names,
                sign_widths: c.sign_widths,
                sign_values: c.sign_values,
                gdn_v_grouped: c.gdn_v_grouped,
            }),
        )
    }

    pub struct TestGgufPreload {
        pub main: HashMap<String, MxArray>,
        pub companion: HashMap<String, MxArray>,
    }

    pub fn load_checkpoint_preload(
        ckpt: &GgufCheckpoint,
        load_companion: bool,
    ) -> Result<TestGgufPreload> {
        let preload =
            crate::utils::gguf_import::GgufPreload::load(&ckpt.preload_input(load_companion))?;
        Ok(TestGgufPreload {
            main: preload.main,
            companion: preload.companion,
        })
    }

    pub fn align_offset(offset: u64, alignment: u64) -> u64 {
        super::align_offset(offset, alignment)
    }

    pub fn repack_rows_from_reader(
        reader: &mut impl Read,
        format: KQuantFormat,
        k: usize,
        rows: usize,
        chunk_target_bytes: usize,
        label: &str,
    ) -> Result<KQuantArrays> {
        super::repack_rows_from_reader(reader, format, k, rows, chunk_target_bytes, label)
    }

    pub fn k_quant_output_keys(weight_key: &str) -> [String; 3] {
        super::k_quant_output_keys(weight_key)
    }

    pub fn load_kquant_repack(
        reader: &mut (impl Read + Seek),
        gguf: &GgufFile,
        tensor: &GgufTensorInfo,
        format: KQuantFormat,
    ) -> Result<Vec<(String, MxArray)>> {
        super::load_kquant_repack(reader, gguf, tensor, format)
    }

    pub fn is_qwen35_moe_main_gguf(metadata: &HashMap<String, GgufMetaValue>) -> bool {
        super::is_qwen35_moe_main_gguf(metadata)
    }

    pub fn is_muse_glimmer_mmproj_gguf(metadata: &HashMap<String, GgufMetaValue>) -> bool {
        super::is_muse_glimmer_mmproj_gguf(metadata)
    }

    pub fn is_muse_glimmer_dflash_gguf(metadata: &HashMap<String, GgufMetaValue>) -> bool {
        super::is_muse_glimmer_dflash_gguf(metadata)
    }

    pub fn is_muse_dflash2_gguf(gguf: &GgufFile) -> bool {
        super::is_muse_dflash2_gguf(gguf)
    }

    pub fn is_inkling2_main_gguf(metadata: &HashMap<String, GgufMetaValue>) -> bool {
        super::is_inkling2_main_gguf(metadata)
    }

    pub fn is_inkling2_mmproj_gguf(metadata: &HashMap<String, GgufMetaValue>) -> bool {
        super::is_inkling2_mmproj_gguf(metadata)
    }

    pub fn rename_global_quant_group(name: &str, from_base: &str, to_base: &str) -> Option<String> {
        super::rename_global_quant_group(name, from_base, to_base)
    }

    pub fn gemma4_name_to_hf(name: &str) -> Option<String> {
        super::gemma4_name_to_hf(name)
    }

    pub fn inkling2_name_to_hf(name: &str) -> Option<String> {
        super::inkling2_name_to_hf(name)
    }

    pub fn qwen35_inline_mtp_index(gguf: &GgufFile) -> Result<Option<u64>> {
        super::qwen35_inline_mtp_index(gguf)
    }

    pub fn apply_qwen35_inline_mtp_config(config: &mut serde_json::Value, mtp_index: Option<u64>) {
        super::apply_qwen35_inline_mtp_config(config, mtp_index)
    }

    pub fn fixup_gemma4_mmproj_layout(
        weights: &mut HashMap<String, MxArray>,
        metadata: &HashMap<String, GgufMetaValue>,
    ) -> Result<()> {
        super::fixup_gemma4_mmproj_layout(weights, metadata)
    }

    pub fn fixup_gemma4v_mmproj_layout(
        weights: &mut HashMap<String, MxArray>,
        metadata: &HashMap<String, GgufMetaValue>,
    ) -> Result<()> {
        super::fixup_gemma4v_mmproj_layout(weights, metadata)
    }

    pub fn is_qwen35_hybrid_gguf(
        metadata: &HashMap<String, GgufMetaValue>,
        weight_keys: &[String],
    ) -> bool {
        super::is_qwen35_hybrid_gguf(metadata, weight_keys)
    }

    pub fn validate_qwen3_dense_block_count(
        metadata: &HashMap<String, GgufMetaValue>,
    ) -> Result<u64> {
        super::validate_qwen3_dense_block_count(metadata)
    }

    pub fn gemma4_layer_types_from_missing_v(gguf: &GgufFile) -> Result<Option<Vec<String>>> {
        super::gemma4_layer_types_from_missing_v(gguf)
    }

    pub fn gemma4_config_states(config: &serde_json::Value, key: &str) -> bool {
        super::gemma4_config_states(config, key)
    }

    pub fn kquant_tiled_disk_candidate(prefix: &str, tie_word_embeddings: bool) -> bool {
        super::kquant_tiled_disk_candidate(prefix, tie_word_embeddings)
    }

    pub fn preserved_source_quantization(
        gguf: &GgufFile,
        import_k_quants: bool,
        tiled: &BTreeSet<String>,
    ) -> Result<Option<serde_json::Value>> {
        super::preserved_source_quantization(gguf, import_k_quants, tiled)
    }

    pub fn source_quantization_profiles(
        gguf: &GgufFile,
        import_k_quants: bool,
    ) -> Result<BTreeMap<String, SourceQuantProfile>> {
        super::source_quantization_profiles(gguf, import_k_quants)
    }

    pub fn muse_dflash_config_value(gguf: &GgufFile) -> Result<serde_json::Value> {
        super::muse_dflash_config_value(gguf)
    }

    pub fn validate_muse_dflash_tensor_descriptors(
        gguf: &GgufFile,
        config: &MuseGlimmerDFlashConfig,
    ) -> Result<()> {
        super::validate_muse_dflash_tensor_descriptors(gguf, config)
    }

    pub fn prepare_muse_secondary_config(
        config_path: &Path,
        gguf: &GgufFile,
        import_k_quants: bool,
    ) -> Result<Option<String>> {
        super::prepare_muse_secondary_config(config_path, gguf, import_k_quants)
    }

    pub fn write_embedded_gpt2_tokenizer(
        metadata: &HashMap<String, GgufMetaValue>,
        output_dir: &Path,
    ) -> Result<bool> {
        super::write_embedded_gpt2_tokenizer(metadata, output_dir)
    }

    pub fn apply_gguf_awq_prescaling(
        weights: &mut HashMap<String, MxArray>,
        imatrix: &ImatrixData,
    ) -> Result<()> {
        super::apply_gguf_awq_prescaling(weights, imatrix)
    }

    pub fn native_gguf_cache_candidates_from(
        override_root: Option<PathBuf>,
        xdg_cache_home: Option<PathBuf>,
        home: Option<PathBuf>,
        temp: PathBuf,
    ) -> Vec<PathBuf> {
        super::native_gguf_cache_candidates_from(override_root, xdg_cache_home, home, temp)
    }

    pub fn qwen35_native_asset_digest(parent: &Path) -> Result<String> {
        super::qwen35_native_asset_digest(parent)
    }

    pub fn native_gguf_entry_is_current(
        output_dir: &Path,
        format: u32,
        source_identity_digest: &str,
        asset_digest: &str,
        expected_dtype: &str,
        required_files: &[&str],
    ) -> bool {
        super::native_gguf_entry_is_current(
            output_dir,
            format,
            source_identity_digest,
            asset_digest,
            expected_dtype,
            required_files,
        )
    }

    pub fn native_gguf_mtime_older(
        mtime: Option<std::time::SystemTime>,
        now: std::time::SystemTime,
    ) -> bool {
        super::native_gguf_mtime_older(mtime, now)
    }

    pub fn native_gguf_hex_encode(bytes: &[u8]) -> String {
        super::native_gguf_hex_encode(bytes)
    }

    pub fn native_gguf_os_bytes(path: &Path) -> Vec<u8> {
        super::native_gguf_os_bytes(path)
    }

    pub fn native_gguf_is_entry_name(name: &str) -> bool {
        super::native_gguf_is_entry_name(name)
    }

    pub fn native_gguf_in_use_delete_guard(
        dir: &Path,
    ) -> Option<std::sync::MutexGuard<'static, HashMap<PathBuf, (u64, Option<fs::File>)>>> {
        super::native_gguf_in_use_delete_guard(dir)
    }

    pub fn native_gguf_in_use_dir(dir: &Path) -> bool {
        super::native_gguf_in_use_dir(dir)
    }

    #[cfg(unix)]
    pub fn native_gguf_in_use(dir: &Path) -> bool {
        super::native_gguf_in_use(dir)
    }

    pub fn native_gguf_lease_name(key: &str) -> String {
        super::native_gguf_lease_name(key)
    }

    pub fn native_gguf_lease_in_use(root: &Path, dir: &Path, key: Option<&str>) -> bool {
        super::native_gguf_lease_in_use(root, dir, key)
    }

    pub fn native_gguf_path_bytes(path: &Path) -> u64 {
        super::native_gguf_path_bytes(path)
    }

    pub fn native_gguf_entry_stale_reason(
        dir: &Path,
        digests: &mut NativeGgufSweepDigests,
    ) -> Option<&'static str> {
        super::native_gguf_entry_stale_reason(dir, digests)
    }

    pub fn native_gguf_locked_remove(
        cache_root: &Path,
        path: &Path,
        key: &str,
        reason: &str,
        still_deletable: impl Fn(&Path) -> bool,
    ) -> u64 {
        super::native_gguf_locked_remove(cache_root, path, key, reason, still_deletable)
    }

    pub fn native_gguf_object_recency(
        dir: &Path,
        marker_name: &str,
    ) -> Option<std::time::SystemTime> {
        super::native_gguf_object_recency(dir, marker_name)
    }

    pub fn is_gguf_engram_name(name: &str) -> bool {
        super::is_gguf_engram_name(name)
    }

    pub fn resolve_gemma4_gguf_source(path: &Path) -> Result<Option<PathBuf>> {
        super::resolve_gemma4_gguf_source(path)
    }

    pub fn resolve_muse_glimmer_gguf_source(path: &Path) -> Result<Option<PathBuf>> {
        super::resolve_muse_glimmer_gguf_source(path)
    }

    pub fn resolve_inkling2_gguf_source(path: &Path) -> Result<Option<PathBuf>> {
        super::resolve_inkling2_gguf_source(path)
    }

    pub fn gemma4_native_mmproj(input: &Path, kind: Gemma4MmprojKind) -> Result<Option<PathBuf>> {
        super::gemma4_native_mmproj(input, kind)
    }

    pub fn muse_glimmer_native_draft(input: &Path) -> Result<Option<PathBuf>> {
        super::muse_glimmer_native_draft(input)
    }
}

#[cfg(test)]
mod nvfp4_dflash_tests {
    use super::*;
    use crate::models::muse_glimmer::config::MuseGlimmerDFlashConfig;
    use crate::utils::gguf_test_fixtures::{
        complete_muse_glimmer_dflash_metadata, muse_native_draft_fixture, muse_native_fixture,
    };

    fn test_dflash_config() -> MuseGlimmerDFlashConfig {
        MuseGlimmerDFlashConfig {
            num_hidden_layers: 1,
            block_size: 16,
            hidden_size: 128,
            intermediate_size: 256,
            num_attention_heads: 2,
            num_key_value_heads: 1,
            head_dim: 64,
            sliding_window: 2048,
            max_position_embeddings: 8192,
            rms_norm_eps: 1e-6,
            rope_theta: 10_000.0,
            target_layers: vec![0, 1],
            mask_token_id: 10,
            causal: false,
            conv_kernel_size: None,
            conv_group_size: None,
            selector_rank: None,
            selector_top_k: None,
            rope_layout: None,
        }
    }

    fn tensor_info(name: &str, mlx_shape: &[u64], tensor_type: GgufTensorType) -> GgufTensorInfo {
        let dims: Vec<u64> = mlx_shape.iter().rev().copied().collect();
        GgufTensorInfo {
            name: name.to_string(),
            n_dims: dims.len() as u32,
            dims,
            tensor_type,
            offset: 0,
        }
    }

    fn nvfp4_dflash_gguf(linear_ty: GgufTensorType, extras: Vec<GgufTensorInfo>) -> GgufFile {
        let mut metadata = complete_muse_glimmer_dflash_metadata();
        metadata.insert("dflash.block_count".into(), GgufMetaValue::Uint32(1));
        metadata.insert("dflash.embedding_length".into(), GgufMetaValue::Uint32(128));
        metadata.insert(
            "dflash.feed_forward_length".into(),
            GgufMetaValue::Uint32(256),
        );
        metadata.insert(
            "dflash.attention.head_count".into(),
            GgufMetaValue::Uint32(2),
        );
        metadata.insert(
            "dflash.attention.head_count_kv".into(),
            GgufMetaValue::Uint32(1),
        );
        metadata.insert(
            "dflash.attention.key_length".into(),
            GgufMetaValue::Uint32(64),
        );
        metadata.insert(
            "dflash.target_layer_ids".into(),
            GgufMetaValue::ArrayI32(vec![0, 1]),
        );
        metadata.insert("dflash.mask_token_id".into(), GgufMetaValue::Int32(10));

        let mut tensors = vec![
            tensor_info("fc.weight", &[128, 256], linear_ty),
            tensor_info("enc.output_norm.weight", &[128], GgufTensorType::F32),
            tensor_info("output_norm.weight", &[128], GgufTensorType::F32),
            tensor_info("blk.0.attn_norm.weight", &[128], GgufTensorType::F32),
            tensor_info("blk.0.ffn_norm.weight", &[128], GgufTensorType::F32),
            tensor_info("blk.0.attn_q_norm.weight", &[64], GgufTensorType::F32),
            tensor_info("blk.0.attn_k_norm.weight", &[64], GgufTensorType::F32),
            tensor_info("blk.0.attn_q.weight", &[128, 128], linear_ty),
            tensor_info("blk.0.attn_k.weight", &[64, 128], linear_ty),
            tensor_info("blk.0.attn_v.weight", &[64, 128], linear_ty),
            tensor_info("blk.0.attn_output.weight", &[128, 128], linear_ty),
            tensor_info("blk.0.ffn_gate.weight", &[256, 128], linear_ty),
            tensor_info("blk.0.ffn_up.weight", &[256, 128], linear_ty),
            tensor_info("blk.0.ffn_down.weight", &[128, 256], linear_ty),
        ];
        tensors.extend(extras);
        GgufFile {
            version: GGUF_VERSION_3,
            tensor_count: tensors.len() as u64,
            metadata,
            tensors,
            alignment: GGUF_DEFAULT_ALIGNMENT,
            data_offset: 0,
        }
    }

    #[test]
    fn validate_muse_dflash_accepts_nvfp4_scales_and_rejects_invalid_or_stray_scales() {
        let config = test_dflash_config();

        // Accepts NVFP4 without .scale (unscaled NVFP4).
        validate_muse_dflash_tensor_descriptors_with_vocab(
            &nvfp4_dflash_gguf(GgufTensorType::NVFP4, vec![]),
            &config,
            None,
        )
        .expect("unscaled NVFP4 DFlash tensors should pass");

        // Accepts NVFP4 with scalar [1], [], and [1, 1] .scale and .input_scale sidecars.
        let valid_scales = vec![
            tensor_info("fc.scale", &[1], GgufTensorType::F32),
            tensor_info("fc.input_scale", &[], GgufTensorType::F32),
            tensor_info("blk.0.attn_q.scale", &[1, 1], GgufTensorType::F16),
            tensor_info("blk.0.attn_q.input_scale", &[1], GgufTensorType::BF16),
            tensor_info("blk.0.ffn_down.scale", &[1], GgufTensorType::F32),
        ];
        let gguf = nvfp4_dflash_gguf(GgufTensorType::NVFP4, valid_scales);
        validate_muse_dflash_tensor_descriptors_with_vocab(&gguf, &config, None)
            .expect("NVFP4 DFlash tensors with scalar .scale/.input_scale should pass");

        // Verify source_quantization_profiles emits NVFP4 overrides without colliding on .scale.
        let profiles = source_quantization_profiles(&gguf, true).expect("profiles");
        let q_profile = profiles
            .get("language_model.model.layers.0.self_attn.q_proj")
            .expect("q_proj NVFP4 profile");
        assert_eq!(
            q_profile.to_json(),
            serde_json::json!({ "bits": 4, "group_size": 16, "mode": "nvfp4" })
        );
        let fc_profile = profiles
            .get("language_model.model.fc")
            .expect("fc NVFP4 profile");
        assert_eq!(
            fc_profile.to_json(),
            serde_json::json!({ "bits": 4, "group_size": 16, "mode": "nvfp4" })
        );

        // Rejects non-scalar .scale on NVFP4 weight.
        let bad_shape = nvfp4_dflash_gguf(
            GgufTensorType::NVFP4,
            vec![tensor_info("fc.scale", &[4], GgufTensorType::F32)],
        );
        let err = validate_muse_dflash_tensor_descriptors_with_vocab(&bad_shape, &config, None)
            .expect_err("non-scalar .scale must fail");
        assert!(
            err.reason.contains("fc.scale") && err.reason.contains("expected scalar"),
            "unexpected error: {}",
            err.reason
        );

        // Rejects non-float .scale on NVFP4 weight.
        let bad_type = nvfp4_dflash_gguf(
            GgufTensorType::NVFP4,
            vec![tensor_info("fc.scale", &[1], GgufTensorType::Q8_0)],
        );
        let err = validate_muse_dflash_tensor_descriptors_with_vocab(&bad_type, &config, None)
            .expect_err("non-float .scale must fail");
        assert!(
            err.reason.contains("fc.scale") && err.reason.contains("unsupported type"),
            "unexpected error: {}",
            err.reason
        );

        // Rejects stray .scale on a non-NVFP4 weight (Q8_0).
        let stray_scale = nvfp4_dflash_gguf(
            GgufTensorType::Q8_0,
            vec![tensor_info("blk.0.attn_q.scale", &[1], GgufTensorType::F32)],
        );
        let err = validate_muse_dflash_tensor_descriptors_with_vocab(&stray_scale, &config, None)
            .expect_err("stray .scale on non-NVFP4 tensor must fail");
        assert!(
            err.reason.contains("unexpected tensors") && err.reason.contains("blk.0.attn_q.scale"),
            "unexpected error: {}",
            err.reason
        );
    }

    #[test]
    fn muse_glimmer_name_mappers_preserve_nvfp4_scale_and_input_scale_suffixes() {
        assert_eq!(
            muse_glimmer_dflash_name_to_hf("blk.0.attn_q.scale").as_deref(),
            Some("layers.0.self_attn.q_proj.scale")
        );
        assert_eq!(
            muse_glimmer_dflash_name_to_hf("blk.0.attn_q.input_scale").as_deref(),
            Some("layers.0.self_attn.q_proj.input_scale")
        );
        assert_eq!(
            muse_glimmer_dflash_name_to_hf("fc.scale").as_deref(),
            Some("fc.scale")
        );
        assert_eq!(
            muse_glimmer_dflash_name_to_hf("fc.input_scale").as_deref(),
            Some("fc.input_scale")
        );
        assert_eq!(
            muse_glimmer_dflash_name_to_hf("selector_hidden.input_scale").as_deref(),
            Some("candidate_selector.hidden_projection.input_scale")
        );
        assert_eq!(
            muse_glimmer_name_to_hf("output.scale").as_deref(),
            Some("lm_head.scale")
        );
        assert_eq!(
            muse_glimmer_name_to_hf("output.input_scale").as_deref(),
            Some("lm_head.input_scale")
        );
        assert_eq!(
            muse_glimmer_name_to_hf("blk.0.ffn_down.scale").as_deref(),
            Some("model.language_model.layers.0.mlp.down_proj.scale")
        );
    }

    #[test]
    fn muse_glimmer_dflash_dtype_tier_for_matches_backend_order() {
        let q8 = Path::new("dflash-Muse-Glimmer-1.5-30B-Q8_0.gguf");
        let q8_short = Path::new("dflash-Muse-Glimmer-1.5-30B-Q8.gguf");
        let bf16 = Path::new("dflash-Muse-Glimmer-1.5-30B-BF16.gguf");
        let f16 = Path::new("dflash-Muse-Glimmer-1.5-30B-F16.gguf");
        let f32 = Path::new("dflash-Muse-Glimmer-1.5-30B-F32.gguf");
        let nvfp4 = Path::new("dflash-Muse-Glimmer-1.5-30B-NVFP4.gguf");
        let q4 = Path::new("dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf");
        let other = Path::new("dflash-Muse-Glimmer-1.5-30B-custom.gguf");

        // Metal (`prefer_q8 = true`): Q8_0/Q8 < BF16 < F16/F32 < NVFP4 < Q4_* < other.
        assert_eq!(muse_glimmer_dflash_dtype_tier_for(q8, true), 0);
        assert_eq!(muse_glimmer_dflash_dtype_tier_for(q8_short, true), 0);
        assert_eq!(muse_glimmer_dflash_dtype_tier_for(bf16, true), 1);
        assert_eq!(muse_glimmer_dflash_dtype_tier_for(f16, true), 2);
        assert_eq!(muse_glimmer_dflash_dtype_tier_for(f32, true), 2);
        assert_eq!(muse_glimmer_dflash_dtype_tier_for(nvfp4, true), 3);
        assert_eq!(muse_glimmer_dflash_dtype_tier_for(q4, true), 4);
        assert_eq!(muse_glimmer_dflash_dtype_tier_for(other, true), 5);

        // CUDA/non-Metal (`prefer_q8 = false`): NVFP4 < Q8_0/Q8 < BF16 < F16/F32 < Q4_* < other.
        assert_eq!(muse_glimmer_dflash_dtype_tier_for(nvfp4, false), 0);
        assert_eq!(muse_glimmer_dflash_dtype_tier_for(q8, false), 1);
        assert_eq!(muse_glimmer_dflash_dtype_tier_for(q8_short, false), 1);
        assert_eq!(muse_glimmer_dflash_dtype_tier_for(bf16, false), 2);
        assert_eq!(muse_glimmer_dflash_dtype_tier_for(f16, false), 3);
        assert_eq!(muse_glimmer_dflash_dtype_tier_for(f32, false), 3);
        assert_eq!(muse_glimmer_dflash_dtype_tier_for(q4, false), 4);
        assert_eq!(muse_glimmer_dflash_dtype_tier_for(other, false), 5);
    }

    #[test]
    fn native_gguf_cached_t64_matches_invalidates_stale_zero_t64_cache() {
        let dir = std::env::temp_dir().join(format!(
            "mlx-native-gguf-t64-cache-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir_all(&dir).unwrap();
        let expected: std::collections::BTreeSet<String> =
            ["model.layers.0.self_attn.q_proj".to_string()]
                .into_iter()
                .collect();

        // Missing config.json -> stale.
        assert!(!native_gguf_cached_t64_matches(&dir, &expected));

        // Corrupt JSON -> stale.
        fs::write(dir.join("config.json"), "{not-json").unwrap();
        assert!(!native_gguf_cached_t64_matches(&dir, &expected));

        // Pre-fix 0-t64 config when plan expects tiled prefixes -> stale.
        fs::write(
            dir.join("config.json"),
            r#"{"quantization":{"model.layers.0.self_attn.q_proj":{"bits":4,"group_size":64,"mode":"q4k"}}}"#,
        )
        .unwrap();
        assert!(!native_gguf_cached_t64_matches(&dir, &expected));
        assert!(native_gguf_cached_t64_matches(
            &dir,
            &std::collections::BTreeSet::new()
        ));

        // Updated config marking the exact expected t64 prefix -> current.
        fs::write(
            dir.join("config.json"),
            r#"{"quantization":{"model.layers.0.self_attn.q_proj":{"bits":4,"group_size":64,"mode":"q4k","layout":"t64"}}}"#,
        )
        .unwrap();
        assert!(native_gguf_cached_t64_matches(&dir, &expected));
        assert!(!native_gguf_cached_t64_matches(
            &dir,
            &std::collections::BTreeSet::new()
        ));

        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn muse_glimmer_native_draft_ranks_nvfp4_first_across_root_and_dflash_subdir() {
        let root = std::env::temp_dir().join(format!(
            "mlx-muse-draft-tier-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir_all(&root).unwrap();
        let input = muse_native_fixture(&root);
        let dflash_dir = root.join("dflash");
        fs::create_dir_all(&dflash_dir).unwrap();

        let prefer_q8 =
            crate::accelerator::host_has_metal() && !crate::accelerator::cuda_ops_available();

        // Root has Q4_K_M while dflash/ has NVFP4, Q8_0, BF16.
        let root_q4 = root.join("dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf");
        let sub_q8 = dflash_dir.join("dflash-Muse-Glimmer-1.5-30B-Q8_0.gguf");
        let sub_bf16 = dflash_dir.join("dflash-Muse-Glimmer-1.5-30B-BF16.gguf");
        let sub_nvfp4 = dflash_dir.join("dflash-Muse-Glimmer-1.5-30B-NVFP4.gguf");
        muse_native_draft_fixture(&root_q4);
        fs::copy(&root_q4, &sub_q8).unwrap();
        fs::copy(&root_q4, &sub_bf16).unwrap();
        fs::copy(&root_q4, &sub_nvfp4).unwrap();

        if prefer_q8 {
            // Metal: Q8_0 > BF16 > NVFP4 > root Q4_K_M.
            assert_eq!(
                muse_glimmer_native_draft(&input).unwrap(),
                Some(sub_q8.canonicalize().unwrap())
            );

            fs::remove_file(&sub_q8).unwrap();
            assert_eq!(
                muse_glimmer_native_draft(&input).unwrap(),
                Some(sub_bf16.canonicalize().unwrap())
            );

            fs::remove_file(&sub_bf16).unwrap();
            assert_eq!(
                muse_glimmer_native_draft(&input).unwrap(),
                Some(sub_nvfp4.canonicalize().unwrap())
            );

            // Tie at the best precision tier (two NVFP4 files across root and dflash/) fails closed.
            let root_nvfp4 = root.join("dflash-Muse-Glimmer-1.5-30B-NVFP4.gguf");
            fs::copy(&root_q4, &root_nvfp4).unwrap();
            let err =
                muse_glimmer_native_draft(&input).expect_err("tie at NVFP4 tier must fail closed");
            assert!(
                err.reason.contains("Ambiguous"),
                "unexpected error: {}",
                err.reason
            );
        } else {
            // CUDA / non-Metal: NVFP4 > Q8_0 > BF16 > root Q4_K_M.
            assert_eq!(
                muse_glimmer_native_draft(&input).unwrap(),
                Some(sub_nvfp4.canonicalize().unwrap())
            );

            // Removing NVFP4 falls back to Q8_0 over BF16 and root Q4_K_M.
            fs::remove_file(&sub_nvfp4).unwrap();
            assert_eq!(
                muse_glimmer_native_draft(&input).unwrap(),
                Some(sub_q8.canonicalize().unwrap())
            );

            // Removing Q8_0 falls back to BF16 over root Q4_K_M.
            fs::remove_file(&sub_q8).unwrap();
            assert_eq!(
                muse_glimmer_native_draft(&input).unwrap(),
                Some(sub_bf16.canonicalize().unwrap())
            );

            // Tie at the best precision tier (two NVFP4 files across root and dflash/) fails closed.
            let root_nvfp4 = root.join("dflash-Muse-Glimmer-1.5-30B-NVFP4.gguf");
            fs::copy(&root_q4, &root_nvfp4).unwrap();
            fs::copy(&root_q4, &sub_nvfp4).unwrap();
            let err =
                muse_glimmer_native_draft(&input).expect_err("tie at NVFP4 tier must fail closed");
            assert!(
                err.reason.contains("Ambiguous"),
                "unexpected error: {}",
                err.reason
            );
        }

        fs::remove_dir_all(&root).ok();
    }

    #[test]
    fn validate_muse_dflash2_rejects_scaled_selector_codebooks() {
        let config = test_dflash_config();
        let mut base = nvfp4_dflash_gguf(GgufTensorType::NVFP4, vec![]);
        base.metadata
            .insert("dflash.conv_kernel_size".into(), GgufMetaValue::Uint32(4));
        base.metadata
            .insert("dflash.conv_group_size".into(), GgufMetaValue::Uint32(32));
        base.metadata
            .insert("dflash.selector_rank".into(), GgufMetaValue::Uint32(64));
        base.metadata
            .insert("dflash.selector_top_k".into(), GgufMetaValue::Uint32(16));
        base.tensors.extend([
            tensor_info("blk.0.attn_conv_base", &[2, 4, 128], GgufTensorType::F32),
            tensor_info(
                "blk.0.attn_conv_proj.weight",
                &[32, 128],
                GgufTensorType::NVFP4,
            ),
            tensor_info("blk.0.ffn_conv_base", &[2, 4, 128], GgufTensorType::F32),
            tensor_info(
                "blk.0.ffn_conv_proj.weight",
                &[32, 128],
                GgufTensorType::NVFP4,
            ),
            tensor_info("selector_hidden.weight", &[64, 128], GgufTensorType::NVFP4),
            tensor_info("selector_hidden.scale", &[1], GgufTensorType::F32),
            tensor_info(
                "selector_predecessor.weight",
                &[64, 64],
                GgufTensorType::NVFP4,
            ),
            tensor_info(
                "selector_successor.weight",
                &[64, 64],
                GgufTensorType::NVFP4,
            ),
        ]);
        base.tensor_count = base.tensors.len() as u64;

        // Unscaled codebooks + scaled linear `selector_hidden` pass preflight.
        validate_muse_dflash_tensor_descriptors_with_vocab(&base, &config, Some(64))
            .expect("DFlash2 with unscaled codebooks and scaled linear projection should pass");

        // Adding `.scale` or `.input_scale` to a codebook must fail preflight.
        for bad_sidecar in [
            "selector_predecessor.scale",
            "selector_predecessor.input_scale",
            "selector_successor.scale",
            "selector_successor.input_scale",
        ] {
            base.tensors
                .push(tensor_info(bad_sidecar, &[1], GgufTensorType::F32));
            base.tensor_count = base.tensors.len() as u64;
            let err = validate_muse_dflash_tensor_descriptors_with_vocab(&base, &config, Some(64))
                .expect_err("scaled codebook sidecar must be rejected in preflight");
            assert!(
                err.reason.contains("unexpected tensors") && err.reason.contains(bad_sidecar),
                "unexpected error for {bad_sidecar}: {}",
                err.reason
            );
            base.tensors.pop();
            base.tensor_count = base.tensors.len() as u64;
        }
    }

    #[test]
    fn muse_glimmer_native_draft_skips_corrupt_nested_candidate_and_keeps_valid_root_draft() {
        let root = std::env::temp_dir().join(format!(
            "mlx-muse-draft-corrupt-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir_all(&root).unwrap();
        let input = muse_native_fixture(&root);
        let dflash_dir = root.join("dflash");
        let draft_dir = root.join("draft");
        fs::create_dir_all(&dflash_dir).unwrap();
        fs::create_dir_all(&draft_dir).unwrap();

        let root_valid = root.join("dflash-Muse-Glimmer-1.5-30B-Q8_0.gguf");
        muse_native_draft_fixture(&root_valid);

        // Truncated/corrupt nested files in dflash/ (lower-tier Q4_K_M and higher-tier NVFP4)
        // must be skipped with a warning rather than displacing the valid root draft.
        fs::write(
            dflash_dir.join("dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf"),
            b"GGUF\x03\x00",
        )
        .unwrap();
        fs::write(
            draft_dir.join("dflash-Muse-Glimmer-1.5-30B-NVFP4.gguf"),
            b"not-a-valid-gguf",
        )
        .unwrap();

        assert_eq!(
            muse_glimmer_native_draft(&input).unwrap(),
            Some(root_valid.canonicalize().unwrap())
        );

        // An explicitly paired corrupt draft still fails strictly.
        let exact = root.join(format!(
            "dflash-{}",
            input.file_name().unwrap().to_string_lossy()
        ));
        fs::write(&exact, b"GGUF\x03\x00").unwrap();
        assert!(
            muse_glimmer_native_draft(&input).is_err(),
            "explicitly paired corrupt draft must still fail"
        );

        fs::remove_dir_all(&root).ok();
    }

    #[test]
    fn muse_glimmer_native_draft_skips_incompatible_nested_nvfp4_and_keeps_compatible_root_draft() {
        use super::super::gguf_test_fixtures::build_minimal_gguf;

        let root = std::env::temp_dir().join(format!(
            "mlx-muse-draft-incompat-nvfp4-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir_all(&root).unwrap();
        let input = muse_native_fixture(&root);
        let dflash_dir = root.join("dflash");
        fs::create_dir_all(&dflash_dir).unwrap();

        // Compatible lower-tier root draft (Q4_K_M).
        let root_q4 = root.join("dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf");
        muse_native_draft_fixture(&root_q4);

        // Higher-tier nested NVFP4 draft with valid DFlash metadata, but incompatible/missing
        // tensor descriptors (fails `validate_muse_dflash_tensor_descriptors_with_vocab`).
        let mut bad_meta = complete_muse_glimmer_dflash_metadata();
        for (key, value) in [
            ("dflash.block_count", 1),
            ("dflash.block_size", 2),
            ("dflash.embedding_length", 256),
            ("dflash.feed_forward_length", 512),
            ("dflash.attention.head_count", 2),
            ("dflash.attention.head_count_kv", 1),
            ("dflash.attention.key_length", 128),
        ] {
            bad_meta.insert(key.into(), GgufMetaValue::Uint32(value));
        }
        bad_meta.insert(
            "dflash.target_layers".into(),
            GgufMetaValue::ArrayI32(vec![1]),
        );
        let bad_meta_vec: Vec<_> = bad_meta
            .iter()
            .map(|(k, v)| (k.as_str(), v.clone()))
            .collect();
        // Wrong `fc.weight` shape ([128, 256] instead of [256, 256]) and missing layer tensors.
        let bad_nvfp4_bytes = build_minimal_gguf(
            &bad_meta_vec,
            &[(
                "fc.weight",
                &[128, 256],
                GgufTensorType::NVFP4,
                &vec![0_u8; (128 * 256 / 64) * 36],
            )],
        );
        let nested_bad_nvfp4 = dflash_dir.join("dflash-Muse-Glimmer-1.5-30B-NVFP4.gguf");
        fs::write(&nested_bad_nvfp4, &bad_nvfp4_bytes).unwrap();

        // Automatic discovery must skip the incompatible higher-tier NVFP4 candidate and
        // select the compatible root Q4_K_M draft instead.
        assert_eq!(
            muse_glimmer_native_draft(&input).unwrap(),
            Some(root_q4.canonicalize().unwrap())
        );
        let (_, selected) = muse_glimmer_native_preflight(&input, true).unwrap();
        assert_eq!(selected, Some(root_q4.canonicalize().unwrap()));

        // Placing that same incompatible draft at the explicitly paired filename must still fail
        // strictly during preflight rather than silently falling back.
        let exact = root.join(format!(
            "dflash-{}",
            input.file_name().unwrap().to_string_lossy()
        ));
        fs::write(&exact, &bad_nvfp4_bytes).unwrap();
        assert!(
            muse_glimmer_native_preflight(&input, true).is_err(),
            "explicitly paired target-incompatible draft must still fail strictly"
        );

        fs::remove_dir_all(&root).ok();
    }
}
