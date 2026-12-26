//! Shared per-layer quantization dispatch types and helpers.
//!
//! Mixed-recipe checkpoints (produced by `--q-mxfp` and friends) can carry a
//! different quantization mode for each layer: affine (4/8-bit affine
//! packing), MXFP8 (E8M0 uint8 scales), MXFP4 (E2M1 4-bit format with uint8
//! scales), NVFP4 (E2M1 4-bit format with E4M3 uint8 scales, group_size 16),
//! or plain E4M3 FP8 (raw uint8 weights plus one float dequant scale per output
//! channel). The persistence layer dispatches to the matching `try_build_*`
//! builder per layer based on a `PerLayerQuant` record.
//!
//! This module is family-neutral on purpose: `qwen3_5`, `qwen3_5_moe`, and
//! `gemma4` all import these types from here, instead of cross-importing from
//! one another. That avoids the awkward inter-family coupling that crept in
//! when `gemma4` reached into `qwen3_5::quantized_linear` for the same enum.
//!
//! It also hosts the shared non-MoE loader helpers
//! ([`build_non_moe_ql`], [`load_linear_proj_quantized_or_bf16`],
//! [`load_dense_mlp_variant`], [`load_embedding_affine_or_bf16`]) that the
//! `k2_horizon` and `lfm2` persistence layers used to carry as verbatim
//! copies differing only in the `family` tag inside error strings. The
//! helpers reach into `crate::models::quantized_linear` (the canonical
//! family-neutral module hoisted out of `qwen3_5`) for the concrete
//! `try_build_*` builders / `LinearProj` / `MLPVariant` — the same items both
//! families already imported through the `qwen3_5_moe::quantized_linear`
//! re-export shim.

use std::collections::HashMap;
use std::path::Path;

use napi::bindgen_prelude::{Error, Result};
use serde_json::Value;
use tracing::warn;

use crate::array::{DType, MxArray};
use crate::models::quantized_linear::{
    GATE_QUANT_BITS, GATE_QUANT_GROUP_SIZE, LinearProj, MLPVariant, MXFP4_BITS, MXFP4_GROUP_SIZE,
    MXFP8_BITS, MXFP8_GROUP_SIZE, NVFP4_BITS, NVFP4_GROUP_SIZE, Nvfp4OuterScalePolicy,
    QuantizedLinear, QuantizedSwitchLinear, normalize_scalar_outer_scale_with_value,
    resolve_optional_outer_scale_3d, try_build_affine_quantized_linear_tiled,
    try_build_fp8_e4m3_quantized_linear, try_build_fp8_e4m3_quantized_switch_linear,
    try_build_kquant_quantized_linear, try_build_kquant_quantized_linear_tiled_with_options,
    try_build_kquant_quantized_switch_linear, try_build_mxfp4_quantized_linear,
    try_build_mxfp4_quantized_switch_linear, try_build_mxfp8_quantized_linear,
    try_build_mxfp8_quantized_switch_linear, try_build_nvfp4_quantized_linear_with_policy,
    try_build_nvfp4_quantized_switch_linear_with_policy, try_build_quantized_linear,
    try_build_quantized_switch_linear, try_build_sym8_quantized_linear,
};
use crate::nn::Embedding;

const SYM8_GROUP_SIZE_SENTINEL: i32 = -1;

#[cfg(not(feature = "test-hooks"))]
pub(crate) use test_exposed_types::{PlainFp8Residency, QslBuildSpec, QslFp8Policy, QslSym8Policy};
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub use test_exposed_types::{PlainFp8Residency, QslBuildSpec, QslFp8Policy, QslSym8Policy};

mod test_exposed_types {
    use std::collections::HashMap;

    use napi::bindgen_prelude::Result;

    use super::PerLayerQuant;
    use crate::array::MxArray;

    /// Model-owned BF16 reconstructions retained by the plain-E4M3 correctness
    /// fallback in addition to the serialized Uint8 weight and floating scales.
    ///
    /// Loaders keep this collector alive until their final materialization pass so
    /// first inference cannot inherit a lazy dequantization graph. The checkpoint
    /// tensors remain counted through the params map; [`Self::nbytes`] reports only
    /// these extra arrays. Pointer de-duplication makes the accounting robust when
    /// a loader installs the same retained handle through more than one alias.
    #[derive(Default)]
    pub struct PlainFp8Residency {
        arrays: Vec<MxArray>,
        nbytes: u64,
    }

    impl std::fmt::Debug for PlainFp8Residency {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.debug_struct("PlainFp8Residency")
                .field("arrays", &self.arrays.len())
                .field("nbytes", &self.nbytes)
                .finish()
        }
    }

    impl PlainFp8Residency {
        pub fn track(&mut self, array: Option<&MxArray>) {
            let Some(array) = array else {
                return;
            };
            let ptr = array.as_raw_ptr();
            if self
                .arrays
                .iter()
                .any(|existing| existing.as_raw_ptr() == ptr)
            {
                return;
            }
            self.nbytes = self.nbytes.saturating_add(array.nbytes() as u64);
            self.arrays.push(array.clone());
        }

        pub fn arrays(&self) -> impl Iterator<Item = &MxArray> {
            self.arrays.iter()
        }

        pub fn nbytes(&self) -> u64 {
            self.nbytes
        }
    }

    /// How `build_qsl` handles `PerLayerMode::Fp8E4m3`.
    #[derive(Clone, Copy)]
    pub enum QslFp8Policy {
        Allow,
        RejectDgxOnly,
        RejectGemma4Experts,
        RejectUnsupported,
        ReturnNone,
    }

    /// How `build_qsl` handles `PerLayerMode::Sym8`.
    #[derive(Clone, Copy)]
    pub enum QslSym8Policy<'a> {
        RejectLfm2,
        RejectGemma4,
        /// Allow dense fallback (`Ok(None)`) when `.scales` is absent AND `prefix`
        /// has no explicit override in `per_layer_quant`; fail loud otherwise.
        RejectExplicitOrScaled(&'a HashMap<String, PerLayerQuant>),
        RejectUnsupported,
        ReturnNone,
    }

    /// Per-family policy table for `build_qsl`.
    pub struct QslBuildSpec<'a> {
        pub family: &'a str,
        pub validate_storage: bool,
        pub fp8: QslFp8Policy,
        pub sym8: QslSym8Policy<'a>,
        /// When true, only `PerLayerMode::Nvfp4` builds; all other modes return
        /// `Ok(None)`.
        pub nvfp4_only: bool,
        /// When true, attach optional `{prefix}.scale` as outer scale on Affine.
        pub affine_optional_outer_scale: bool,
        /// Optional hook to resolve and attach a required NVFP4 outer scale.
        pub nvfp4_outer_scale:
            Option<&'a dyn Fn(&HashMap<String, MxArray>, &str) -> Result<MxArray>>,
    }
}

/// Same-binary benchmark escape hatch for measuring the load-time residency
/// pass against the historical first-forward materialization behavior.
/// Accounting intentionally remains unchanged when this is set.
pub(crate) fn defer_plain_fp8_materialization() -> bool {
    std::env::var_os("MLX_DEFER_PLAIN_FP8_MATERIALIZATION").is_some()
}

/// `config.json` field naming the zero point a symmetric affine group subtracts
/// from every code.
///
/// A ggml Q4_0 block is `w = d * (q - 8)` and a Q8_0 block is `w = d * (q - 128)`:
/// one f16 scale per 32 weights and no stored offset. MLX affine is
/// `w = scale * q + bias`, so the GGUF importer used to write a `.biases` array
/// whose every entry was `-Z * scale` — 0.5 bpw of pure redundancy. It now omits
/// that array and records `Z` here instead;
/// [`expand_symmetric_affine_biases`](crate::engine::persistence::expand_symmetric_affine_biases)
/// rebuilds the companion at load, before any builder runs, so everything
/// downstream sees the historical `(weight, scales, biases)` shape.
///
/// Deliberately a field on `mode: "affine"` rather than a new mode string: an
/// unrecognised mode makes [`parse_mode_str`] return `None`, which sends an
/// older build into a checkpoint-content heuristic that would GUESS a decoder.
/// Keeping the mode string stable instead routes an older build onto MLX's
/// deterministic "Biases must be provided for affine quantization" throw.
pub const SYMMETRIC_ZERO_POINT_KEY: &str = "symmetric_zero_point";

/// Per-layer quantization mode discriminator.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PerLayerMode {
    /// Standard affine packing with separate `bits` / `group_size` / biases.
    Affine,
    /// MXFP8 (E8M0 uint8 scales, 8-bit packed weights, group_size 32).
    Mxfp8,
    /// MXFP4 (E2M1 4-bit format with uint8 scales, group_size 32).
    Mxfp4,
    /// NVFP4 (E2M1 4-bit format with E4M3 uint8 scales, group_size 16).
    Nvfp4,
    /// Plain E4M3 FP8 weight storage: uint8 `[...,N,K]` weight plus floating
    /// `[...,N,1]` per-output-channel dequant scale. Runtime reconstructs BF16
    /// weights and keeps activations A16; this is not MLX MXFP8 or native W8A8.
    Fp8E4m3,
    /// sym8: per-output-channel symmetric int8 (int8 `[N,K]` weight + f32
    /// `[N]` scales, no biases, group_size is null/meaningless). Consumed by
    /// the int8 kernels (`int8_w8a16_qmv` decode / `int8_w8a8_matmul`
    /// prefill), NEVER by `mlx_quantized_matmul` (there is no affine pack).
    /// Dispatched by dense qwen3_5, qwen3_5_moe (non-expert sublayers only —
    /// attention q/k/v/o, GDN linear-attention, shared-expert MLP body; the
    /// router gate and shared_expert_gate are accuracy-forced affine-8 by
    /// `compute_moe_defaults` + convert's `is_router_gate`, so they never
    /// dispatch sym8), lfm2/lfm2_moe, and gemma4 (all via the shared
    /// `try_build_sym8_quantized_linear`). The per-expert `switch_mlp.*`
    /// gather path (qwen3_5_moe, lfm2_moe) has no sym8 kernel and always
    /// resolves to a forced-affine per-layer override instead.
    Sym8,
    /// ggml Q6_K: 6-bit symmetric super-block (SUPER=256, sub group_size=16).
    /// Imported from an Unsloth Dynamic GGUF bit-identically to llama.cpp:
    /// uint32 LSB-first 6-bit `.weight`, int8 (SIGNED ggml `sc`) `.scales`, and
    /// float16 (ggml `d`) `.biases`. `.biases` holds a per-super-block SCALE,
    /// not an additive bias — the K-quant kernel recomputes `scale = d[g>>4]*sc[g]`
    /// and `bias = -32*scale` from the two companions. Consumed by
    /// `mlx_quantized_matmul` / `mlx_gather_qmm` with mode string `"q6k"`.
    Q6K,
    /// ggml Q4_K: 4-bit asymmetric super-block (SUPER=256, sub group_size=32).
    /// uint32 `.weight`, uint8 `.scales` holding interleaved `(sc, m)` pairs,
    /// float16 `.biases` holding interleaved `(d, dmin)` pairs. `.biases` holds
    /// scales, not additive biases. Mode string `"q4k"`.
    Q4K,
    /// ggml Q5_K: identical layout to `Q4K` with a 5-bit weight plane. Mode
    /// string `"q5k"`.
    Q5K,
    /// ggml Q2_K: 2-bit codes packed, `Q4K`'s two-level `(sc, m)` decode at
    /// sixteen 16-value groups per super-block (`d*sc*q - dmin*m`); uint8
    /// `.scales` pairs, float16 `(d, dmin)` `.biases`. Mode string `"q2k"`.
    Q2K,
    /// ggml Q3_K: 3-bit symmetric 256-value super-block with signed int8
    /// sub-scales. Codes stay packed at three bits and are decoded in-kernel.
    Q3K,
    /// ggml IQ4_NL: 4-bit indices into ggml's non-linear 16-value grid, with
    /// one float16 scale per 32-value block.
    IQ4NL,
    /// ggml IQ4_XS: IQ4_NL codes with signed sub-scales under a 256-value
    /// float16 super-scale.
    IQ4XS,
    /// ggml IQ3_S: 3.4375 bpw grid format, packed (`bits` = 3 words per
    /// 32-value unit: two of grid-index bytes, one of sign bits; `.scales`
    /// the unit's qh byte and scale nibble). Mode string `"iq3s"`.
    ///
    /// Artifacts converted before the packed form carry the same mode string
    /// with `bits: 8` and every value expanded to a signed int8 code; the
    /// loader recognises those by their int8 `.scales`
    /// ([`kquant_mode_params_for_scales`]) and the bridge reads
    /// (`iq3s`, bits 8) through its legacy `iq3s8` mode.
    IQ3S,
    /// ggml IQ2_XXS: 2.0625 bpw grid format. `.weight` keeps the native
    /// grid-index words (one per 32-value unit, `bits` = 1), `.scales` the
    /// unit's sign / scale word, `.biases` the f16 super-block `d`; decoded
    /// in-kernel through the ggml grid (`kquant_grid.h`). Mode string
    /// `"iq2xxs"`.
    IQ2XXS,
    /// ggml IQ2_XS: 2.3125 bpw grid format (two words per unit, one scale
    /// byte). Mode string `"iq2xs"`.
    IQ2XS,
    /// ggml IQ2_S: 2.5625 bpw grid format (index + sign words, qh + scale
    /// bytes). Mode string `"iq2s"`.
    IQ2S,
    /// ggml IQ3_XXS: 3.0625 bpw grid format (two index words, one sign /
    /// scale word). Mode string `"iq3xxs"`.
    IQ3XXS,
    /// ggml IQ1_S: 1.5625 bpw grid format (one index word, the qh halfword).
    /// Mode string `"iq1s"`.
    IQ1S,
    /// ggml IQ1_M: 1.75 bpw grid format (one index word, qh + scale bytes;
    /// `d` reassembled into `.biases`). Mode string `"iq1m"`.
    IQ1M,
}

/// Per-layer quantization metadata parsed from `config.json`.
///
/// `bits` and `group_size` are the affine packing parameters; for `Mxfp8`,
/// `Mxfp4`, and `Nvfp4` they are forced to the matching constants by the
/// builders and are kept here only for fallback/reporting. `Fp8E4m3` has no
/// K-axis group and uses `group_size = -1` as an in-memory sentinel.
///
/// `input_amax` is the per-tensor static FP8 (E4M3) activation scale calibrated
/// by NVIDIA modelopt's MaxCalibrator (`max|activation|` over the calib mix),
/// read from an optional `"input_amax"` field on the tensor's `config.json`
/// quantization override. It is `None` for every layer whose config carries no
/// such field (all non-`Mxfp8` attention/GDN sites and unquantized layers).
/// Carrying it here lets the attention/GDN `QuantizedLinear` fake-quant its
/// activations to E4M3 for modelopt W8A8 numeric parity (consumed downstream).
//
// NOTE: `Eq` is intentionally NOT derived — `Option<f32>` is not `Eq` (floats
// have no total equality). `PartialEq` is sufficient for the map-value and
// merge-conflict comparisons this type is used in.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PerLayerQuant {
    pub bits: i32,
    pub group_size: i32,
    pub mode: PerLayerMode,
    pub input_amax: Option<f32>,
    /// The on-disk byte order of a K-quant tensor's packed arrays, from the
    /// per-tensor `"layout"` config field (see [`KQuantLayout`]). `RowMajor`
    /// for every non-K-quant mode and for every K-quant tensor the config does
    /// not mark; the loader then tiles eligible projections itself.
    pub layout: KQuantLayout,
}

impl PerLayerQuant {
    /// The same quantization (bits, group_size, mode, amax) regardless of the
    /// on-disk byte order: a row-major and a Tiled64 copy of one tensor decode
    /// to the same values, so comparisons that ask "is this the same
    /// quantization?" (merge decisions, source-vs-target reuse) go through
    /// here rather than `==`.
    pub fn same_quantization(&self, other: &PerLayerQuant) -> bool {
        self.bits == other.bits
            && self.group_size == other.group_size
            && self.mode == other.mode
            && self.input_amax == other.input_amax
    }

    /// `self` with its layout replaced.
    pub fn with_layout(mut self, layout: KQuantLayout) -> Self {
        self.layout = layout;
        self
    }
}

/// The byte order of a K-quant tensor's packed `.weight`/`.scales`/`.biases`
/// arrays, both on disk and in the loaded `QuantizedLinear`.
///
/// `Tiled64` is the 64-row interleaved permutation (`mlx_kquant.h`,
/// `[N/64][K/32][64][unit]` codes with per-super-block companions) that the
/// `_t64` Metal kernels and the CPU reference read. A checkpoint records it per
/// tensor as `"layout": "t64"` in its `quantization` entry — the `mode` string
/// stays the bare ggml mode so readers that do not know the field still parse
/// the entry (and reject the bytes through their own shape checks, since a
/// tiled array has the same 2-D shape). In memory the layout rides on the
/// `QuantizedLinear::mode` string as the [`KQUANT_TILED_SUFFIX`] tag.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum KQuantLayout {
    /// ggml's row-major order, one row's codes then the next.
    #[default]
    RowMajor,
    /// The 64-row tile permutation; only valid for a 2-D tensor with
    /// `N % 64 == 0` and `K % 256 == 0` ([`kquant_tileable`]).
    Tiled64,
}

/// The per-tensor `quantization` entry field that names a tensor's byte
/// order, and the only value it takes today.
pub const KQUANT_LAYOUT_KEY: &str = "layout";
pub const KQUANT_LAYOUT_T64: &str = "t64";

impl KQuantLayout {
    /// The config value for this layout: `Some("t64")` for `Tiled64`, `None`
    /// for row-major (the field is omitted, not written as a default string).
    pub fn config_value(self) -> Option<&'static str> {
        match self {
            Self::RowMajor => None,
            Self::Tiled64 => Some(KQUANT_LAYOUT_T64),
        }
    }

    /// The in-memory mode-string suffix: `"@t64"` or `""`.
    pub fn mode_suffix(self) -> &'static str {
        match self {
            Self::RowMajor => "",
            Self::Tiled64 => KQUANT_TILED_SUFFIX,
        }
    }
}

/// Scan a config's `quantization` / `quantization_config` block for a tensor
/// entry that declares the Tiled64 byte order; returns the first such key.
///
/// For readers that consume packed K-quant bytes row-wise and have no un-tile
/// step (`mlx convert` re-reading a converted directory, the qwen4_exp
/// row-window store): they must refuse such an artifact loudly rather than
/// read tiled bytes as rows. Does not validate the block otherwise.
pub fn config_declares_tiled_kquant_layout(raw: &Value) -> Option<String> {
    for alias in ["quantization", "quantization_config"] {
        let Some(block) = raw.get(alias).and_then(Value::as_object) else {
            continue;
        };
        for (key, entry) in block {
            if entry
                .get(KQUANT_LAYOUT_KEY)
                .and_then(Value::as_str)
                .is_some_and(|v| v == KQUANT_LAYOUT_T64)
            {
                return Some(key.clone());
            }
        }
    }
    None
}

/// Decode a `quantization.mode` string into a `PerLayerMode`.
///
/// Returns `None` when the field is missing or holds an unrecognised value,
/// allowing the caller to fall back to a checkpoint-content heuristic such
/// as `is_mxfp8_checkpoint`.
pub fn parse_mode_str(s: Option<&str>) -> Option<PerLayerMode> {
    match s {
        Some("mxfp4") => Some(PerLayerMode::Mxfp4),
        Some("mxfp8") => Some(PerLayerMode::Mxfp8),
        Some("nvfp4") => Some(PerLayerMode::Nvfp4),
        Some("fp8_e4m3") => Some(PerLayerMode::Fp8E4m3),
        Some("affine") => Some(PerLayerMode::Affine),
        Some("sym8") => Some(PerLayerMode::Sym8),
        Some("q6k") => Some(PerLayerMode::Q6K),
        Some("q4k") => Some(PerLayerMode::Q4K),
        Some("q5k") => Some(PerLayerMode::Q5K),
        Some("q2k") => Some(PerLayerMode::Q2K),
        Some("q3k") => Some(PerLayerMode::Q3K),
        Some("iq4nl") => Some(PerLayerMode::IQ4NL),
        Some("iq4xs") => Some(PerLayerMode::IQ4XS),
        Some("iq3s") => Some(PerLayerMode::IQ3S),
        Some("iq2xxs") => Some(PerLayerMode::IQ2XXS),
        Some("iq2xs") => Some(PerLayerMode::IQ2XS),
        Some("iq2s") => Some(PerLayerMode::IQ2S),
        Some("iq3xxs") => Some(PerLayerMode::IQ3XXS),
        Some("iq1s") => Some(PerLayerMode::IQ1S),
        Some("iq1m") => Some(PerLayerMode::IQ1M),
        _ => None,
    }
}

/// Encode a `PerLayerMode` back into its `quantization.mode` string — the exact
/// inverse of [`parse_mode_str`], and the string every mode-aware MLX entry
/// point is handed.
///
/// Three consumers:
///  - `mlx_quantize` (the MTPLX draft-lm-head quantize helper). C++ has no
///    `sym8` mode at all, and rejects the K-quant strings outright ("can be read
///    but not produced", `ops.cpp:5233`), so a nonsensical draft-head spec in
///    either mode fails loud there instead of mis-packing.
///  - `mlx_dequantize` (the MTPLX source-head dequantize helper). `sym8` still
///    fails loud, but the K-quant strings are IMPLEMENTED (`kq_dequantize`,
///    `ops.cpp:5494`), so a K-quant source head dequantizes rather than throwing.
///  - the mode-aware `Embedding` load in the dense and MoE loaders, which threads
///    the on-disk packing mode of `token_embd` / the tied lm_head through to
///    `mlx_quantized_matmul` so a K-quant embedding is not misread as affine.
pub(crate) fn mode_to_str(mode: PerLayerMode) -> &'static str {
    match mode {
        PerLayerMode::Affine => "affine",
        PerLayerMode::Mxfp8 => "mxfp8",
        PerLayerMode::Mxfp4 => "mxfp4",
        PerLayerMode::Nvfp4 => "nvfp4",
        PerLayerMode::Fp8E4m3 => crate::quant::fp8_weight::FP8_E4M3_MODE,
        PerLayerMode::Sym8 => "sym8",
        PerLayerMode::Q6K => "q6k",
        PerLayerMode::Q4K => "q4k",
        PerLayerMode::Q5K => "q5k",
        PerLayerMode::Q2K => "q2k",
        PerLayerMode::Q3K => "q3k",
        PerLayerMode::IQ4NL => "iq4nl",
        PerLayerMode::IQ4XS => "iq4xs",
        PerLayerMode::IQ3S => "iq3s",
        PerLayerMode::IQ2XXS => "iq2xxs",
        PerLayerMode::IQ2XS => "iq2xs",
        PerLayerMode::IQ2S => "iq2s",
        PerLayerMode::IQ3XXS => "iq3xxs",
        PerLayerMode::IQ1S => "iq1s",
        PerLayerMode::IQ1M => "iq1m",
    }
}

/// The in-memory K-quant weight layout a `QuantizedLinear::mode` string
/// carries after [`crate::models::quantized_linear::QuantizedLinear::tile_kquant_layout`]:
/// `"q4k@t64"` means the packed `.weight`/`.scales`/`.biases` bytes are the
/// 64-row interleaved `Tiled64` permutation (`mlx_kquant.h`), which only the
/// `_t64` Metal kernels and the CPU reference read. The tag never reaches
/// config.json: a checkpoint that stores the tiled bytes says so with the
/// per-tensor `"layout": "t64"` field instead ([`KQuantLayout`]), and the
/// loader turns that into this tag when it builds the projection.
pub const KQUANT_TILED_SUFFIX: &str = "@t64";
/// Rows per Tiled64 tile; a tileable weight has `N % 64 == 0`.
pub const KQUANT_TILE_ROWS: i64 = 64;

/// Split a `QuantizedLinear` mode string into its bare mode and whether it
/// carries the Tiled64 tag: `"q4k@t64"` -> `("q4k", true)`.
pub fn split_kquant_layout(mode: &str) -> (&str, bool) {
    match mode.strip_suffix(KQUANT_TILED_SUFFIX) {
        Some(base) => (base, true),
        None => (mode, false),
    }
}

/// Whether row-major affine/DFlash2 linears are tiled at load: only the `_t64`
/// Metal kernels read `a4g64@t64` / `a8g64@t64`, so a Metal host. (A checkpoint
/// whose bytes are already stored `t64` is tiled regardless.)
#[inline]
pub fn kquant_tiled_enabled() -> bool {
    crate::accelerator::host_has_metal()
}

/// Whether a row-major K-quant linear of `mode` is tiled to `Tiled64` at load.
/// Metal tiles every K-quant mode; CUDA tiles the 6 native K-quant modes that
/// have packed `Tiled64` INT8 Tensor-Core prefill & small-M kernels (`q3k`,
/// `q4k`, `q5k`, `q6k`, `iq4nl`, `iq4xs`), leaving unsupported modes (`q2k`,
/// grid `iq1*`/`iq2*`/`iq3*`) row-major.
#[inline]
pub fn kquant_mode_tiled_enabled(mode: PerLayerMode) -> bool {
    crate::accelerator::host_has_metal()
        || (crate::accelerator::host_has_cuda()
            && matches!(
                mode,
                PerLayerMode::Q3K
                    | PerLayerMode::Q4K
                    | PerLayerMode::Q5K
                    | PerLayerMode::Q6K
                    | PerLayerMode::IQ4NL
                    | PerLayerMode::IQ4XS
            ))
}

/// Whether a 2-D K-quant weight of `n` rows and `k` inputs may be tiled:
/// whole 64-row tiles and whole 256-value super-blocks (`validate_tiled_layout`
/// in `mlx_kquant.cpp` enforces the same).
pub fn kquant_tileable(n: i64, k: i64) -> bool {
    n > 0 && k > 0 && n % KQUANT_TILE_ROWS == 0 && k % 256 == 0
}

/// The smallest `[N, K]` at which an MLX affine linear is repacked into the
/// Tiled64 layout by the generic loaders ([`kquant_affine_tiled_shape`]).
pub const KQUANT_AFFINE_TILED_MIN_N: i64 = 6144;
pub const KQUANT_AFFINE_TILED_MIN_K: i64 = 1536;

/// Whether the generic loaders repack a tileable MLX affine `[n, k]` linear
/// into `a<bits>g<group>@t64`. Measured against MLX's own route (M5 Max,
/// `kquant_small_m_bench`, dependency-chain and DRAM-cold): the tiled M = 1
/// matvec ties MLX from N = 6144 up (0.96-1.09x) and trails it below
/// (N = 2560..4096: 0.92-0.96x), and the M >= 8 tiers win from N = 4096 up
/// (1.1-1.6x) but lose at N <= 3072 (0.8-1.0x); K = 1536 is the smallest
/// input width measured. A narrower linear keeps MLX's row-major route. The
/// K-quant modes and the DFlash2 draft (gated on its own numbers) tile every
/// tileable shape.
pub fn kquant_affine_tiled_shape(n: i64, k: i64) -> bool {
    kquant_tileable(n, k) && n >= KQUANT_AFFINE_TILED_MIN_N && k >= KQUANT_AFFINE_TILED_MIN_K
}

/// Permute a row-major `[N, cols]` K-quant array (weight, scales or biases)
/// into the Tiled64 order: `[N/64][cols/unit][64][unit]`, kept as a 2-D
/// `[N, cols]` array of the same dtype. `unit` is the columns one 32-value
/// unit (weight: `bits` words) or one 256-value super-block (scales:
/// `super_ratio * per_group` entries, biases: `per_group`) occupies. A pure
/// permutation, so a lazy reshape + transpose + reshape; the result is
/// materialised by the caller's eval.
pub fn kquant_tile_rows(a: &MxArray, unit: i64) -> Result<MxArray> {
    let shape = a.shape()?;
    if shape.len() != 2 || shape[0] % KQUANT_TILE_ROWS != 0 || shape[1] % unit != 0 {
        return Err(Error::from_reason(format!(
            "kquant_tile_rows: cannot tile shape {:?} with unit {unit}",
            shape.to_vec()
        )));
    }
    let (n, cols) = (shape[0], shape[1]);
    a.reshape(&[n / KQUANT_TILE_ROWS, KQUANT_TILE_ROWS, cols / unit, unit])?
        .transpose(Some(&[0, 2, 1, 3]))?
        .reshape(&[n, cols])
}

/// The inverse of [`kquant_tile_rows`]: Tiled64 bytes back to row-major.
pub fn kquant_untile_rows(a: &MxArray, unit: i64) -> Result<MxArray> {
    let shape = a.shape()?;
    if shape.len() != 2 || shape[0] % KQUANT_TILE_ROWS != 0 || shape[1] % unit != 0 {
        return Err(Error::from_reason(format!(
            "kquant_untile_rows: cannot untile shape {:?} with unit {unit}",
            shape.to_vec()
        )));
    }
    let (n, cols) = (shape[0], shape[1]);
    a.reshape(&[n / KQUANT_TILE_ROWS, cols / unit, KQUANT_TILE_ROWS, unit])?
        .transpose(Some(&[0, 2, 1, 3]))?
        .reshape(&[n, cols])
}

/// True when `mode` is one of the supported ggml K/IQ packed families.
pub fn is_kquant_mode(mode: PerLayerMode) -> bool {
    KQUANT_MODES.contains(&mode)
}

/// Every K-quant mode (the three-array `.weight/.scales/.biases` contract).
pub const KQUANT_MODES: [PerLayerMode; 14] = [
    PerLayerMode::Q6K,
    PerLayerMode::Q4K,
    PerLayerMode::Q5K,
    PerLayerMode::Q2K,
    PerLayerMode::Q3K,
    PerLayerMode::IQ4NL,
    PerLayerMode::IQ4XS,
    PerLayerMode::IQ3S,
    PerLayerMode::IQ2XXS,
    PerLayerMode::IQ2XS,
    PerLayerMode::IQ2S,
    PerLayerMode::IQ3XXS,
    PerLayerMode::IQ1S,
    PerLayerMode::IQ1M,
];

/// True when the resolved quantization settings reference sym8 anywhere
/// (top-level default mode OR any per-layer override).
///
/// Used by the loaders with sym8 dispatch (dense qwen3_5, qwen3_5_moe,
/// lfm2/lfm2_moe, gemma4) to scope-gate the checkpoint: qwen3_5 pins flat KV
/// and disables MTP/vision; qwen3_5_moe disables its speculative MTP head and
/// vision encoder the same way (the MTP module's own `try_build_ql`/
/// `try_build_qsl` closures have unwired `Sym8 => None` arms, so a sym8 MTP
/// head cannot load — the loader fail-softs to plain AR decode) while its
/// AR-decode non-expert sublayers keep dispatching sym8; lfm2 is eager-FLAT
/// only v1, so it skips the C++ compiled-forward registration (it stores 2-D
/// `.weight` tensors in the [N,K] checkpoint orientation, which the shared
/// `sym8_linear_proj` fail-loud rejects) and forces the flat decode shape;
/// gemma4 has no compiled registry and keeps its eager paged default.
pub fn has_sym8_mode(
    top_level_mode: Option<PerLayerMode>,
    per_layer: &HashMap<String, PerLayerQuant>,
) -> bool {
    top_level_mode == Some(PerLayerMode::Sym8)
        || per_layer.values().any(|p| p.mode == PerLayerMode::Sym8)
}

/// True when the resolved quantization settings reference a supported ggml
/// K/IQ packed mode anywhere — top-level default or a per-layer override.
pub fn has_kquant_mode(
    top_level_mode: Option<PerLayerMode>,
    per_layer: &HashMap<String, PerLayerQuant>,
) -> bool {
    top_level_mode.is_some_and(is_kquant_mode) || per_layer.values().any(|p| is_kquant_mode(p.mode))
}

/// Fail-loud guard for the tensors that are read row-wise and never tiled —
/// embedding tables (row gathers, tied lm_head) and anything else that hands
/// its packed bytes to a row-major reader. A `t64` marker on such a key is a
/// mislabelled checkpoint: the converter never emits it there, and reading
/// tiled bytes as rows decodes garbage with no shape error.
pub fn ensure_row_major_kquant_layout(plq: PerLayerQuant, key: &str, family: &str) -> Result<()> {
    if plq.layout != KQuantLayout::RowMajor {
        return Err(Error::from_reason(format!(
            "{family}: '{key}' declares {KQUANT_LAYOUT_KEY}={KQUANT_LAYOUT_T64}, but this tensor \
             is read row-wise (embedding gather / tied head) and is never stored tiled — \
             mislabelled quantization metadata, refusing to load"
        )));
    }
    Ok(())
}

/// Fail-loud guard for the DENSE (unquantized) weight fallbacks of
/// QUANTIZABLE projections: a weight reaching a dense `set_weight` route must
/// be floating-point. A truncated sym8 group (int8 `.weight` whose mandatory
/// `.scales` sidecar is missing/stripped) makes every `try_build_*` builder
/// return "not quantized", so without this guard the int8 bytes would flow
/// into a dense bf16 matmul — the shape validates, the dtype does not, and
/// the logits are garbage. Same for a packed `Uint32` affine weight orphaned
/// from its `.scales`.
///
/// Apply ONLY at the dense fallbacks of quantizable projections — norms and
/// additive biases are never quantized and do not need it.
pub fn ensure_dense_weight_floating(key: &str, w: &MxArray) -> Result<()> {
    let dtype = w.dtype()?;
    match dtype {
        DType::Float32 | DType::Float16 | DType::BFloat16 => Ok(()),
        other => Err(Error::from_reason(format!(
            "dense weight '{key}' has non-float dtype {other:?} — int8/non-float storage \
             requires a quantized group (its '.scales' sidecar is missing/stripped from the \
             checkpoint); refusing to load it through the dense route"
        ))),
    }
}

/// Fail-loud guard for metadata-skewed checkpoints: `{base}.weight` stored as
/// int8 (sym8 storage) while the per-layer quant metadata resolves to a
/// NON-sym8 mode. Without this, the int8 tensor flows into the affine/mxfp
/// builders (`mlx_quantized_matmul` would read it as a packed pack — garbage)
/// and, on lfm2, could register with the compiled C++ path as affine
/// quant-info (the compiled gate keys on config metadata — `has_sym8_mode` —
/// only). Call BEFORE dispatching on `plq.mode` in every per-layer builder.
pub fn ensure_int8_storage_resolves_sym8(
    params: &HashMap<String, MxArray>,
    base: &str,
    mode: PerLayerMode,
    family: &str,
) -> Result<()> {
    if mode == PerLayerMode::Sym8 {
        return Ok(());
    }
    if let Some(w) = params.get(&format!("{base}.weight"))
        && w.dtype().ok() == Some(DType::Int8)
    {
        return Err(Error::from_reason(format!(
            "{family}: '{base}.weight' is int8 (sym8 storage) but its per-layer quant mode \
             resolves to {mode:?} — config drift / stale quantization metadata, refusing to load"
        )));
    }
    Ok(())
}

/// Fail-loud guard for plain E4M3 storage whose metadata resolves to another
/// mode. MXFP8 may also store its weight bytes as `Uint8`, so weight dtype alone
/// is not sufficient: plain FP8 is identified by `Uint8` weight plus a real
/// floating `.scales` sidecar (MX/NVFP float modes use `Uint8` encoded scales;
/// affine uses a non-Uint8 packed weight). If that pair's per-layer override is
/// missing or stale, handing it to `mlx_quantized_matmul` would silently decode
/// garbage.
pub fn ensure_plain_fp8_storage_resolves_fp8_e4m3(
    params: &HashMap<String, MxArray>,
    base: &str,
    mode: PerLayerMode,
    family: &str,
) -> Result<()> {
    if mode == PerLayerMode::Fp8E4m3 {
        return Ok(());
    }
    if let (Some(w), Some(scales)) = (
        params.get(&format!("{base}.weight")),
        params.get(&format!("{base}.scales")),
    ) && w.dtype().ok() == Some(DType::Uint8)
        && matches!(
            scales.dtype().ok(),
            Some(DType::Float32 | DType::Float16 | DType::BFloat16)
        )
    {
        return Err(Error::from_reason(format!(
            "{family}: '{base}.weight' is Uint8 (plain E4M3 FP8 storage) but its per-layer \
             quant mode resolves to {mode:?} — config drift / missing fp8_e4m3 override, \
             refusing to load"
        )));
    }
    Ok(())
}

/// Fail-loud guard for K-quant storage whose metadata resolves to another
/// mode. A K-quant group is `uint32` `.weight` + `int8` (Q6_K) / `uint8`
/// (Q4_K/Q5_K) `.scales` + mandatory `float16` `.biases`. `int8` scales are
/// unique to Q6_K, and `uint8` scales paired with a `float16` `.biases` sidecar
/// are unique to Q4_K/Q5_K (MXFP8/NVFP4 also use `uint8` scales but never a
/// `.biases` companion; affine uses `float16` scales). So if that signature is
/// present while the per-layer mode resolves to a NON-K-quant mode, the config
/// is stale/skewed and handing the group to the affine/mxfp builders would
/// misdecode it. Call BEFORE dispatching on `plq.mode` in every per-layer
/// builder, paired with the int8/fp8 storage guards.
pub fn ensure_kquant_storage_resolves_kquant(
    params: &HashMap<String, MxArray>,
    base: &str,
    mode: PerLayerMode,
    family: &str,
) -> Result<()> {
    if is_kquant_mode(mode) {
        return Ok(());
    }
    let Some(scales) = params.get(&format!("{base}.scales")) else {
        return Ok(());
    };
    let scales_dtype = scales.dtype().ok();
    let biases_dtype = params
        .get(&format!("{base}.biases"))
        .and_then(|b| b.dtype().ok());
    let looks_q6k = scales_dtype == Some(DType::Int8);
    let looks_q4k_or_q5k =
        scales_dtype == Some(DType::Uint8) && biases_dtype == Some(DType::Float16);
    if looks_q6k || looks_q4k_or_q5k {
        return Err(Error::from_reason(format!(
            "{family}: '{base}' carries K-quant storage ('{base}.scales' is {scales_dtype:?} with \
             a float16 .biases super-block scale) but its per-layer quant mode resolves to \
             {mode:?} — config drift / stale quantization metadata, refusing to load"
        )));
    }
    Ok(())
}

/// Fail-loud guard for an affine group whose `.biases` companion is missing.
///
/// MLX affine decode is `scale * q + bias` and its `validate_mode_with_type`
/// throws "Biases must be provided for affine quantization" on a null bias, so
/// an affine `.scales` with no `.biases` is never loadable — but the builders
/// take the companion as an `Option` and would carry the `None` all the way to
/// that generic C++ throw, long after the model appeared to load.
///
/// The reachable cause is a checkpoint written by a build that omits the derived
/// companion for symmetric groups (see [`SYMMETRIC_ZERO_POINT_KEY`]) being read
/// through a path that never ran
/// [`expand_symmetric_affine_biases`](crate::engine::persistence::expand_symmetric_affine_biases).
/// Naming the tensor at load beats decoding garbage or throwing anonymously
/// later. Call BEFORE dispatching on `plq.mode`, beside the storage guards.
///
/// Scoped to a group that has both a `.weight` and a `.scales`, which is exactly
/// the shape a symmetric checkpoint has on disk. A `.scales` with no `.weight`
/// is an orphaned sidecar, not a truncated group, and the families already
/// report those by name — this must not preempt that with a vaguer message.
pub fn ensure_affine_biases_present(
    params: &HashMap<String, MxArray>,
    base: &str,
    mode: PerLayerMode,
    family: &str,
) -> Result<()> {
    if mode != PerLayerMode::Affine {
        return Ok(());
    }
    if !params.contains_key(&format!("{base}.weight"))
        || !params.contains_key(&format!("{base}.scales"))
    {
        return Ok(());
    }
    if params.contains_key(&format!("{base}.biases")) {
        return Ok(());
    }
    Err(Error::from_reason(format!(
        "{family}: affine group '{base}' has '{base}.scales' but no '{base}.biases' — affine \
         decode is `scale * q + bias` and cannot run without it. A checkpoint whose \
         config.json declares '{SYMMETRIC_ZERO_POINT_KEY}' stores the companion implicitly and \
         needs a build that rebuilds it at load; otherwise the checkpoint is truncated"
    )))
}

/// A validated ggml K-quant sidecar group ready to hand to `QuantizedLinear` /
/// `QuantizedSwitchLinear`. `biases` holds the float16 ggml `d` super-block
/// SCALE (not an additive bias); the K-quant kernel recombines it with the
/// integer `scales` sub-block codes.
pub struct KQuantGroup {
    pub weight: MxArray,
    pub scales: MxArray,
    pub biases: MxArray,
    pub bits: i32,
    pub group_size: i32,
    /// The bare ggml mode (`"q4k"`); see [`Self::mode_string`] for the string
    /// a `QuantizedLinear` is built with.
    pub mode_str: &'static str,
    /// The byte order the arrays are already in (the checkpoint's declared
    /// layout, validated against the shape).
    pub layout: KQuantLayout,
}

impl KQuantGroup {
    /// The `QuantizedLinear::mode` string for these arrays: the bare mode plus
    /// the [`KQUANT_TILED_SUFFIX`] tag when the checkpoint stored them tiled, so
    /// the projection reaches the `_t64` kernels without a load-time permute.
    pub fn mode_string(&self) -> String {
        format!("{}{}", self.mode_str, self.layout.mode_suffix())
    }
}

/// How a K-quant mode's codes turn into values, mirroring `kquant::Kind` in
/// `mlx_kquant.h` and `KQ_LINEAR` .. `KQ_GRID` in `metal/kquant/kquant_mode.h`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KQuantKind {
    /// `scale * code + bias` on a packed integer code (q2k..q6k).
    Linear,
    /// `scale * table[code]` on a 16-entry non-linear codebook (iq4nl/iq4xs).
    Codebook,
    /// `scale * int8` on a code expanded to a signed byte (the legacy
    /// `iq3s8` import of IQ3_S).
    Int8,
    /// `scale * signed grid magnitude` (the IQ1/IQ2/IQ3_XXS grids): `.weight`
    /// holds the native grid-index words, `.scales` the unit's other native
    /// bytes. The C++ / Metal sides key one kind per grid format
    /// (`KQ_GRID_IQ2XXS` ..); here `(bits, scale_bytes_per_group,
    /// scale_shift)` identify the format.
    Grid,
    /// `scale * code + bias` with MLX's own affine companions: one bfloat16
    /// scale and one bfloat16 bias per group, read as stored
    /// ([`kquant_affine_mode_params`]).
    Affine,
}

/// Everything the three-array contract of one K-quant mode fixes, as the
/// MLX FFI's `params_from_mode` / `validate_mode_with_type` (`mlx_kquant.cpp`)
/// and the Metal traits (`kquant_mode.h`) see it, so the Rust load-time
/// validation and the kernel contract cannot drift.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KQuantModeParams {
    pub mode_str: &'static str,
    /// Width of one packed code in `.weight`.
    pub bits: i32,
    /// Values one `.scales` entry (or pair) covers.
    pub group_size: i32,
    /// Groups per super-block, the span of one `.biases` entry (or pair).
    pub super_ratio: i32,
    /// Bytes of `.scales` per group: 2 for the `(sc, m)` modes, else 1. The
    /// per-super-block companion stride of the Tiled64 layout is
    /// `super_ratio * scale_bytes_per_group`; a grid mode that keeps extra
    /// per-group metadata in `.scales` raises this.
    pub scale_bytes_per_group: i32,
    /// `.biases` entries per super-block: 2 for the `(d, dmin)` modes, else
    /// 1; `super_ratio` (one bias per group) for the affine kinds. The
    /// Tiled64 companion unit of `.biases`.
    pub bias_entries_per_super_block: i32,
    pub scales_dtype: DType,
    /// `.biases` dtype: ggml's float16 `d`, or the affine kinds' bfloat16
    /// bias.
    pub biases_dtype: DType,
    pub kind: KQuantKind,
    /// Power-of-two exponent applied to every decoded scale in fp32
    /// (`scale *= 2^scale_shift`, exact): 0 for the affine / codebook / int8
    /// modes and IQ3_S, -3 for IQ2_* / IQ1_* and -2 for IQ3_XXS
    /// (`kquant_grid.h`).
    pub scale_shift: i32,
}

/// The legacy expanded IQ3_S contract: eight-bit signed codes under the
/// `iq3s` mode string, `bits: 8`, int8 `.scales` holding `1 + 2 sc`. Kept so
/// artifacts converted before the packed form (`kquant_mode_params(IQ3S)`)
/// still load. The mode string stays `iq3s`: the bridge resolves
/// (`iq3s`, bits 8) to its `iq3s8` mode (`kquant::resolve_mode`,
/// mlx_kquant.h), so every caller keeps handing it the config's bits.
pub const KQUANT_IQ3S_LEGACY_PARAMS: KQuantModeParams =
    KQuantModeParams::new("iq3s", 8, 32, 8, false, KQuantKind::Int8);

impl KQuantModeParams {
    const fn new(
        mode_str: &'static str,
        bits: i32,
        group_size: i32,
        super_ratio: i32,
        has_min: bool,
        kind: KQuantKind,
    ) -> Self {
        Self {
            mode_str,
            bits,
            group_size,
            super_ratio,
            scale_bytes_per_group: if has_min { 2 } else { 1 },
            bias_entries_per_super_block: if has_min { 2 } else { 1 },
            scales_dtype: if has_min { DType::Uint8 } else { DType::Int8 },
            biases_dtype: DType::Float16,
            kind,
            scale_shift: 0,
        }
    }

    /// A grid format: `bits` words of grid indices per 32-value unit,
    /// `scale_bytes` companion bytes per unit (uint8), one `d` per
    /// super-block, every scale carrying `2^scale_shift`.
    const fn grid(mode_str: &'static str, bits: i32, scale_bytes: i32, scale_shift: i32) -> Self {
        Self {
            mode_str,
            bits,
            group_size: 32,
            super_ratio: 8,
            scale_bytes_per_group: scale_bytes,
            bias_entries_per_super_block: 1,
            scales_dtype: DType::Uint8,
            biases_dtype: DType::Float16,
            kind: KQuantKind::Grid,
            scale_shift,
        }
    }

    /// An MLX affine quantization read through the K-quant kernels: the
    /// packed codes as MLX stores them, one bfloat16 scale (`.scales`) and
    /// one bfloat16 bias (`.biases`) per group, a 256-value super-block.
    const fn affine(mode_str: &'static str, bits: i32, group_size: i32) -> Self {
        Self {
            mode_str,
            bits,
            group_size,
            super_ratio: 256 / group_size,
            scale_bytes_per_group: 2,
            bias_entries_per_super_block: 256 / group_size,
            scales_dtype: DType::BFloat16,
            biases_dtype: DType::BFloat16,
            kind: KQuantKind::Affine,
            scale_shift: 0,
        }
    }

    /// `.scales` bytes per 256-value super-block, the Tiled64 companion
    /// stride of `.scales`.
    pub fn scale_bytes_per_super_block(&self) -> i32 {
        self.super_ratio * self.scale_bytes_per_group
    }

    /// `.scales` array entries per 256-value super-block, the Tiled64
    /// companion unit of `.scales` ([`kquant_tile_rows`] permutes entries):
    /// the bytes for the uint8 / int8 K-quant companions, half as many for
    /// the affine kinds' bfloat16 scales.
    pub fn scale_entries_per_super_block(&self) -> i32 {
        let entry_bytes = match self.scales_dtype {
            DType::BFloat16 | DType::Float16 => 2,
            _ => 1,
        };
        self.scale_bytes_per_super_block() / entry_bytes
    }
}

/// The K-quant contract an MLX affine linear of `(bits, group_size)` can be
/// read through (`mlx_kquant.h` `Mode::A4G64` / `Mode::A8G64`); `None` for a
/// pair the kernels do not carry. These are the two pairs `mlx convert`
/// emits with bfloat16 companions: Q4/g64 bodies and the Q8/g64 routers,
/// lm_heads and embeddings-as-linear of its recipes (GGUF affine imports are
/// f16 + g32 and stay on MLX's route). The mode string is
/// `a<bits>g<group_size>`; the Metal side has these kernels in the Tiled64
/// layout only, so a projection takes this contract through
/// [`QuantizedLinear::tile_kquant_layout`](crate::models::quantized_linear::QuantizedLinear::tile_kquant_layout)
/// and nowhere else.
pub fn kquant_affine_mode_params(bits: i32, group_size: i32) -> Option<KQuantModeParams> {
    Some(match (bits, group_size) {
        (4, 64) => KQuantModeParams::affine("a4g64", 4, 64),
        (8, 64) => KQuantModeParams::affine("a8g64", 8, 64),
        _ => return None,
    })
}

/// Every affine contract of [`kquant_affine_mode_params`].
pub const KQUANT_AFFINE_MODES: [(i32, i32); 2] = [(4, 64), (8, 64)];

/// Whether `base` (a mode string without its layout suffix) is an affine
/// K-quant contract (`a4g64`, `a8g64`): MLX affine bytes read through the
/// K-quant kernels, row-coupled like every K-quant mode.
pub fn is_kquant_affine_mode_str(base: &str) -> bool {
    KQUANT_AFFINE_MODES.iter().any(|&(bits, group)| {
        kquant_affine_mode_params(bits, group).is_some_and(|kq| kq.mode_str == base)
    })
}

/// The contract a resolved K-quant mode demands; `None` for non-K-quant modes.
pub fn kquant_mode_params(mode: PerLayerMode) -> Option<KQuantModeParams> {
    use KQuantKind::*;
    Some(match mode {
        PerLayerMode::Q6K => KQuantModeParams::new("q6k", 6, 16, 16, false, Linear),
        PerLayerMode::Q4K => KQuantModeParams::new("q4k", 4, 32, 8, true, Linear),
        PerLayerMode::Q5K => KQuantModeParams::new("q5k", 5, 32, 8, true, Linear),
        PerLayerMode::Q2K => KQuantModeParams::new("q2k", 2, 16, 16, true, Linear),
        PerLayerMode::Q3K => KQuantModeParams::new("q3k", 3, 16, 16, false, Linear),
        PerLayerMode::IQ4NL => KQuantModeParams::new("iq4nl", 4, 32, 1, false, Codebook),
        PerLayerMode::IQ4XS => KQuantModeParams::new("iq4xs", 4, 32, 8, false, Codebook),
        PerLayerMode::IQ3S => KQuantModeParams::grid("iq3s", 3, 2, 0),
        PerLayerMode::IQ2XXS => KQuantModeParams::grid("iq2xxs", 1, 4, -3),
        PerLayerMode::IQ2XS => KQuantModeParams::grid("iq2xs", 2, 1, -3),
        PerLayerMode::IQ2S => KQuantModeParams::grid("iq2s", 2, 2, -3),
        PerLayerMode::IQ3XXS => KQuantModeParams::grid("iq3xxs", 2, 4, -2),
        PerLayerMode::IQ1S => KQuantModeParams::grid("iq1s", 1, 2, -3),
        PerLayerMode::IQ1M => KQuantModeParams::grid("iq1m", 1, 3, -3),
        _ => return None,
    })
}

/// [`kquant_mode_params`] for the arrays actually on disk: the one place the
/// legacy expanded IQ3_S import is told apart from the packed form. Both sit
/// under `mode: "iq3s"`; the legacy one has int8 `.scales` (its `1 + 2 sc`
/// sub-scales) where the packed one has uint8 companion bytes, so the
/// `.scales` dtype decides. Every other mode has one contract.
pub fn kquant_mode_params_for_scales(
    mode: PerLayerMode,
    scales_dtype: DType,
) -> Option<KQuantModeParams> {
    if mode == PerLayerMode::IQ3S && scales_dtype == DType::Int8 {
        return Some(KQUANT_IQ3S_LEGACY_PARAMS);
    }
    kquant_mode_params(mode)
}

/// Resolve and validate a K-quant `.weight`/`.scales`/`.biases` group under
/// `key_prefix`, the fail-loud template shared by the dense and switch (expert)
/// K-quant builders across all LM families.
///
/// `Ok(None)` ONLY when `{key_prefix}.scales` is absent — the shared "this
/// projection is not quantized" signal (a mixed-precision UD GGUF legitimately
/// carries bf16 tensors with no sidecar). Every other shape is FAIL-LOUD `Err`:
/// a `.weight` or the mandatory `.biases` missing, a wrong companion dtype
/// (`weight` uint32; `scales` int8 for Q6_K / uint8 for Q4_K/Q5_K; `biases`
/// float16), or a rank mismatch (`expected_ndim` is 2 for dense projections, 3
/// for stacked experts). A silent fallback would decode garbage.
///
/// `layout` is the checkpoint's declared byte order for this tensor
/// (`PerLayerQuant::layout`). This is the one place every family's K-quant
/// builder passes through, so the Tiled64 marker is validated here: it is only
/// legal on a 2-D weight whose shape is [`kquant_tileable`] — a 3-D expert
/// stack or an odd width under the marker is a corrupt or mislabelled
/// checkpoint and fails loud (reading tiled bytes row-wise, or vice versa,
/// decodes garbage with no shape error).
pub fn resolve_kquant_group(
    params: &HashMap<String, MxArray>,
    key_prefix: &str,
    mode: PerLayerMode,
    layout: KQuantLayout,
    expected_ndim: usize,
    family: &str,
) -> Result<Option<KQuantGroup>> {
    if kquant_mode_params(mode).is_none() {
        return Err(Error::from_reason(format!(
            "{family}: K-quant builder called for non-K-quant mode {mode:?} at '{key_prefix}'"
        )));
    }
    let Some(scales) = params.get(&format!("{key_prefix}.scales")) else {
        return Ok(None);
    };
    // The legacy expanded IQ3_S import is told apart by its int8 `.scales`.
    let Some(KQuantModeParams {
        mode_str,
        bits,
        group_size,
        scales_dtype,
        biases_dtype,
        ..
    }) = kquant_mode_params_for_scales(mode, scales.dtype()?)
    else {
        unreachable!("kquant_mode_params(mode) is Some");
    };
    let Some(weight) = params.get(&format!("{key_prefix}.weight")) else {
        return Err(Error::from_reason(format!(
            "{family} {mode_str} layer '{key_prefix}': .scales present but .weight missing (corrupt checkpoint)"
        )));
    };
    let Some(biases) = params.get(&format!("{key_prefix}.biases")) else {
        return Err(Error::from_reason(format!(
            "{family} {mode_str} layer '{key_prefix}': .biases missing — K-quants store the ggml \
             `d` super-block scale in .biases and it is mandatory"
        )));
    };
    let w_dtype = weight.dtype()?;
    if w_dtype != DType::Uint32 {
        return Err(Error::from_reason(format!(
            "{family} {mode_str} layer '{key_prefix}': expected uint32 packed .weight, got {w_dtype:?}"
        )));
    }
    let s_dtype = scales.dtype()?;
    if s_dtype != scales_dtype {
        return Err(Error::from_reason(format!(
            "{family} {mode_str} layer '{key_prefix}': expected {scales_dtype:?} .scales, got {s_dtype:?}"
        )));
    }
    let b_dtype = biases.dtype()?;
    if b_dtype != biases_dtype {
        return Err(Error::from_reason(format!(
            "{family} {mode_str} layer '{key_prefix}': expected {biases_dtype:?} .biases (ggml `d`), got {b_dtype:?}"
        )));
    }
    let w_shape = weight.shape()?;
    let w_ndim = w_shape.len();
    if w_ndim != expected_ndim {
        return Err(Error::from_reason(format!(
            "{family} {mode_str} layer '{key_prefix}': expected {expected_ndim}-D packed .weight, got {w_ndim}-D"
        )));
    }
    if layout == KQuantLayout::Tiled64 {
        if w_ndim != 2 {
            return Err(Error::from_reason(format!(
                "{family} {mode_str} layer '{key_prefix}': config declares \
                 {KQUANT_LAYOUT_KEY}={KQUANT_LAYOUT_T64} but the packed .weight is {w_ndim}-D; \
                 the Tiled64 layout exists only for 2-D linears (experts stay row-major) — \
                 corrupt or hand-edited quantization metadata, refusing to load"
            )));
        }
        let n = w_shape[0];
        let k = w_shape[1] * 32 / i64::from(bits);
        if !kquant_tileable(n, k) {
            return Err(Error::from_reason(format!(
                "{family} {mode_str} layer '{key_prefix}': config declares \
                 {KQUANT_LAYOUT_KEY}={KQUANT_LAYOUT_T64} but the packed .weight expands to \
                 N={n}, K={k}; the Tiled64 layout needs N % {KQUANT_TILE_ROWS} == 0 and \
                 K % 256 == 0 — corrupt or hand-edited quantization metadata, refusing to load"
            )));
        }
        let s_shape = scales.shape()?;
        let b_shape = biases.shape()?;
        if s_shape.len() != 2 || b_shape.len() != 2 || s_shape[0] != n || b_shape[0] != n {
            return Err(Error::from_reason(format!(
                "{family} {mode_str} layer '{key_prefix}': config declares \
                 {KQUANT_LAYOUT_KEY}={KQUANT_LAYOUT_T64} but .scales {:?} / .biases {:?} are not \
                 2-D companions of the {n}-row .weight — refusing to load",
                s_shape.to_vec(),
                b_shape.to_vec()
            )));
        }
    }
    Ok(Some(KQuantGroup {
        weight: weight.clone(),
        scales: scales.clone(),
        biases: biases.clone(),
        bits,
        group_size,
        mode_str,
        layout,
    }))
}

/// Build the fallback `PerLayerQuant` used when no per-layer override exists.
///
/// Honors the top-level `quantization.mode` (passed in as `default_mode`)
/// instead of inferring the mode purely from the checkpoint's scales dtype:
/// MXFP4 scales are also `uint8`, so the older `is_mxfp8` heuristic
/// mis-classifies MXFP4 layers as MXFP8 in mixed checkpoints (e.g. unsloth
/// recipe with some MXFP4 layers + some affine 3-bit layers).
pub fn default_per_layer_quant(
    bits: i32,
    group_size: i32,
    default_mode: PerLayerMode,
) -> PerLayerQuant {
    PerLayerQuant {
        bits,
        group_size,
        mode: default_mode,
        // Fallback default for layers without an explicit override never
        // carries a calibrated activation scale.
        input_amax: None,
        // The Tiled64 marker is per tensor; nothing inherits it.
        layout: KQuantLayout::RowMajor,
    }
}

/// Resolve the default `PerLayerMode` for the fallback path.
///
/// Order of precedence (matches the original design intent):
///  1. Top-level `quantization.mode` (post-MXFP4 checkpoints all carry this).
///  2. The `is_mxfp8` heuristic — kept as a tertiary fallback for very old
///     pre-MXFP4 checkpoints where `config.json` has no `mode` field and
///     uint8 scales unambiguously meant MXFP8 at the time.
///  3. `Affine` otherwise.
pub fn resolve_default_mode(top_level_mode: Option<PerLayerMode>, is_mxfp8: bool) -> PerLayerMode {
    if let Some(m) = top_level_mode {
        return m;
    }
    if is_mxfp8 {
        PerLayerMode::Mxfp8
    } else {
        PerLayerMode::Affine
    }
}

/// Normalize a per-layer override key by stripping common HuggingFace prefixes.
///
/// All three model families (qwen3_5, qwen3_5_moe, gemma4) use the same set of
/// prefixes, so this helper delegates to the authoritative longest-first
/// [`strip_wrapper_prefix`](crate::models::mtp_drafter::strip_wrapper_prefix) —
/// keeping convert + load + quant in lockstep on the exact wrapper list and
/// order. A previous hand-rolled chain omitted the longest
/// `model.language_model.model.` variant, so a triple-wrapped per-layer override
/// key mis-normalized (the shorter `model.language_model.` fired first, leaving
/// `model.layers.*`).
pub fn normalize_per_layer_key(k: &str) -> String {
    crate::models::mtp_drafter::strip_wrapper_prefix(k).to_string()
}

fn parse_explicit_mode(value: Option<&Value>, context: &str) -> Result<Option<PerLayerMode>> {
    let Some(value) = value else {
        return Ok(None);
    };
    let mode = value.as_str().ok_or_else(|| {
        Error::from_reason(format!(
            "Invalid quantization mode at {context}: expected a string, got {value}"
        ))
    })?;
    parse_mode_str(Some(mode)).map(Some).ok_or_else(|| {
        Error::from_reason(format!(
            "Unknown quantization mode '{mode}' at {context}; supported modes are affine, \
             mxfp4, mxfp8, nvfp4, fp8_e4m3, sym8, q2k, q3k, q4k, q5k, q6k, \
             iq4nl, iq4xs, iq3s, iq2xxs, iq2xs, iq2s, iq3xxs, iq1s, and iq1m"
        ))
    })
}

fn quant_object(quant_cfg: Option<&Value>) -> Result<Option<&serde_json::Map<String, Value>>> {
    let Some(value) = quant_cfg else {
        return Ok(None);
    };
    value.as_object().map(Some).ok_or_else(|| {
        Error::from_reason(format!(
            "Invalid quantization metadata: expected quantization block to be an object, got {value}"
        ))
    })
}

fn is_non_mlx_upstream_quant_block(obj: &serde_json::Map<String, Value>) -> bool {
    if obj.contains_key("mode") {
        return false;
    }
    match obj.get("quant_method").and_then(Value::as_str) {
        Some("fractional_q4" | "modelopt") => true,
        _ => matches!(
            obj.get("quant_algo").and_then(Value::as_str),
            Some("MIXED_PRECISION" | "W4A16_NVFP4" | "NVFP4")
        ),
    }
}

fn is_upstream_non_mlx_quant_config(obj: &serde_json::Map<String, Value>) -> bool {
    is_non_mlx_upstream_quant_block(obj)
        || (obj.contains_key("quant_method")
            && !obj.contains_key("bits")
            && !obj.contains_key("group_size")
            && !obj.contains_key("mode"))
}

fn is_mlx_quant_block(obj: &serde_json::Map<String, Value>) -> bool {
    obj.contains_key("bits") || obj.contains_key("group_size") || obj.contains_key("mode")
}

/// Select the modern or legacy quantization block without silent alias
/// shadowing. A null/non-object alias or a divergent MLX pair is malformed and
/// must fail before any dtype-based legacy mode heuristic runs.
///
/// Compatibility: MLX converters frequently emit an MLX `"quantization"` block
/// alongside an upstream HuggingFace `"quantization_config"` block (e.g.
/// `{"quant_method": "modelopt", ...}` with no MLX `bits`/`group_size`/`mode`
/// keys). In that specific non-conflicting case, select `"quantization"`.
pub fn select_quantization_block(raw: &Value) -> Result<Option<&Value>> {
    let modern = raw.get("quantization");
    let legacy = raw.get("quantization_config");
    for (name, value) in [("quantization", modern), ("quantization_config", legacy)] {
        if let Some(value) = value
            && !value.is_object()
        {
            return Err(Error::from_reason(format!(
                "Invalid {name} alias: expected an object, got {value}"
            )));
        }
    }
    match (modern, legacy) {
        (Some(modern), Some(legacy)) if modern != legacy => {
            if modern.as_object().is_some_and(is_mlx_quant_block)
                && legacy
                    .as_object()
                    .is_some_and(is_upstream_non_mlx_quant_config)
            {
                return Ok(Some(modern));
            }
            Err(Error::from_reason(
                "Conflicting quantization aliases: 'quantization' and 'quantization_config' must be identical when both are present"
                    .to_string(),
            ))
        }
        (Some(value), _) | (_, Some(value)) => Ok(Some(value)),
        (None, None) => Ok(None),
    }
}

fn parse_i32(value: &Value, context: &str) -> Result<i32> {
    let raw = value.as_i64().ok_or_else(|| {
        Error::from_reason(format!(
            "Invalid {context}: expected an integer, got {value}"
        ))
    })?;
    i32::try_from(raw).map_err(|_| {
        Error::from_reason(format!(
            "Invalid {context}: integer {raw} is outside the supported i32 range"
        ))
    })
}

fn parse_bits(value: &Value, mode: Option<PerLayerMode>, context: &str) -> Result<i32> {
    let bits = parse_i32(value, context)?;
    let valid = match mode {
        Some(PerLayerMode::Mxfp4)
        | Some(PerLayerMode::Nvfp4)
        | Some(PerLayerMode::Q4K)
        | Some(PerLayerMode::IQ4NL)
        | Some(PerLayerMode::IQ4XS) => bits == 4,
        Some(PerLayerMode::Mxfp8) | Some(PerLayerMode::Fp8E4m3) | Some(PerLayerMode::Sym8) => {
            bits == 8
        }
        // 3 words per unit packed; 8 is the legacy expanded import, which
        // the loader still reads (`kquant_mode_params_for_scales`).
        Some(PerLayerMode::IQ3S) => bits == 3 || bits == 8,
        Some(PerLayerMode::Q2K)
        | Some(PerLayerMode::IQ2XS)
        | Some(PerLayerMode::IQ2S)
        | Some(PerLayerMode::IQ3XXS) => bits == 2,
        Some(PerLayerMode::IQ2XXS) | Some(PerLayerMode::IQ1S) | Some(PerLayerMode::IQ1M) => {
            bits == 1
        }
        Some(PerLayerMode::Q3K) => bits == 3,
        Some(PerLayerMode::Q6K) => bits == 6,
        Some(PerLayerMode::Q5K) => bits == 5,
        Some(PerLayerMode::Affine) | None => matches!(bits, 2 | 3 | 4 | 5 | 6 | 8),
    };
    if !valid {
        return Err(Error::from_reason(format!(
            "Invalid {context}={bits} for mode {mode:?}; affine supports bits 2, 3, 4, 5, 6, or 8, \
             while mxfp4/nvfp4/q4k require 4, mxfp8/fp8_e4m3/sym8 require 8, q6k requires 6, q5k requires 5, \
             q3k requires 3, q2k/iq2xs/iq2s/iq3xxs require 2, iq3s 3 (or 8 for the legacy expanded \
             import) and iq2xxs/iq1s/iq1m require 1 (the grid formats' words per 32-value unit)"
        )));
    }
    Ok(bits)
}

fn parse_group_size(value: &Value, mode: Option<PerLayerMode>, context: &str) -> Result<i32> {
    if value.is_null() {
        return match mode {
            Some(PerLayerMode::Fp8E4m3) => Ok(crate::quant::fp8_weight::FP8_E4M3_GROUP_SIZE),
            Some(PerLayerMode::Sym8) => Ok(SYM8_GROUP_SIZE_SENTINEL),
            _ => Err(Error::from_reason(format!(
                "Invalid {context}=null for mode {mode:?}; only fp8_e4m3 and sym8 have no quantization group"
            ))),
        };
    }

    let group_size = parse_i32(value, context)?;
    let valid = match mode {
        Some(PerLayerMode::Mxfp4) | Some(PerLayerMode::Mxfp8) => group_size == 32,
        Some(PerLayerMode::Nvfp4) => group_size == 16,
        Some(PerLayerMode::Q6K) | Some(PerLayerMode::Q3K) | Some(PerLayerMode::Q2K) => {
            group_size == 16
        }
        Some(PerLayerMode::Q4K)
        | Some(PerLayerMode::Q5K)
        | Some(PerLayerMode::IQ4NL)
        | Some(PerLayerMode::IQ4XS)
        | Some(PerLayerMode::IQ3S)
        | Some(PerLayerMode::IQ2XXS)
        | Some(PerLayerMode::IQ2XS)
        | Some(PerLayerMode::IQ2S)
        | Some(PerLayerMode::IQ3XXS)
        | Some(PerLayerMode::IQ1S)
        | Some(PerLayerMode::IQ1M) => group_size == 32,
        Some(PerLayerMode::Fp8E4m3) | Some(PerLayerMode::Sym8) => false,
        Some(PerLayerMode::Affine) | None => matches!(group_size, 32 | 64 | 128),
    };
    if !valid {
        return Err(Error::from_reason(format!(
            "Invalid {context}={group_size} for mode {mode:?}; affine supports 32, 64, or 128, \
             mxfp4/mxfp8/q4k/q5k/iq4nl/iq4xs/iq3s and the grid formats require 32, \
             nvfp4/q6k/q3k/q2k require 16, and fp8_e4m3/sym8 require null"
        )));
    }
    Ok(group_size)
}

/// The only two weight shapes carrying a calibrated static per-tensor FP8
/// (E4M3) activation scale: mxfp8 8/32 (qwen3_5 nvidia recipe attn/GDN) and
/// affine 8/32 (nemotron_h mamba `mixer.{in,out}_proj`, held to affine by
/// `reject_legacy_mxfp8_mamba` — see `convert::fp8_to_affine8`).
///
/// Fail-closed: everything else with an `input_amax` is a stale or hand-edited
/// config. Shared by the config parser below, the modelopt-schema parser in
/// `nemotron_h::persistence`, and the forward-time fake-quant gate in
/// `crate::models::quantized_linear` — the three must not drift.
pub fn admits_static_fp8_activation(mode: PerLayerMode, bits: i32, group_size: i32) -> bool {
    matches!(mode, PerLayerMode::Mxfp8 | PerLayerMode::Affine) && bits == 8 && group_size == 32
}

fn parse_input_amax(
    value: Option<&Value>,
    mode: PerLayerMode,
    bits: i32,
    group_size: i32,
    context: &str,
) -> Result<Option<f32>> {
    let Some(value) = value else {
        return Ok(None);
    };
    if !admits_static_fp8_activation(mode, bits, group_size) {
        return Err(Error::from_reason(format!(
            "Invalid {context}: input_amax is supported only on static-FP8 layers (mxfp8 8/32 or \
             affine 8/32), got mode {mode:?} at {bits} bits / group_size {group_size}"
        )));
    }
    let raw = value.as_f64().ok_or_else(|| {
        Error::from_reason(format!(
            "Invalid {context}: expected a positive finite number, got {value}"
        ))
    })?;
    let cast = raw as f32;
    if !raw.is_finite() || raw <= 0.0 || !cast.is_finite() || cast <= 0.0 {
        return Err(Error::from_reason(format!(
            "Invalid {context}: input_amax must be positive, finite, and representable as f32, got {raw}"
        )));
    }
    Ok(Some(cast))
}

/// Validate a per-tensor `layout` field: `"t64"` on a K-quant mode is the
/// Tiled64 byte order; absent is row-major. Any other value, or the field on a
/// non-K-quant mode, is rejected — a layout the reader does not know means it
/// does not know the byte order either, and guessing row-major would decode
/// garbage with no shape error.
fn parse_layout(value: Option<&Value>, mode: PerLayerMode, context: &str) -> Result<KQuantLayout> {
    let Some(value) = value else {
        return Ok(KQuantLayout::RowMajor);
    };
    let layout = value.as_str().ok_or_else(|| {
        Error::from_reason(format!(
            "Invalid {context}: expected the string \"{KQUANT_LAYOUT_T64}\", got {value}"
        ))
    })?;
    if layout != KQUANT_LAYOUT_T64 {
        return Err(Error::from_reason(format!(
            "Invalid {context}='{layout}': the only known K-quant byte order is \
             \"{KQUANT_LAYOUT_T64}\" (omit the field for row-major)"
        )));
    }
    if !is_kquant_mode(mode) {
        return Err(Error::from_reason(format!(
            "Invalid {context}: {KQUANT_LAYOUT_T64} describes the 64-row tiled order of a ggml \
             K-quant tensor, got mode {mode:?}"
        )));
    }
    Ok(KQuantLayout::Tiled64)
}

/// Validate a `symmetric_zero_point` field and return the zero point it names.
///
/// Legal only on `mode: "affine"`, and only at the one value the algebra
/// permits: a `bits`-wide unsigned code centred at `1 << (bits - 1)`, which is 8
/// for ggml Q4_0 and 128 for Q8_0. Any other value would rebuild every bias in
/// the tensor at the wrong offset — silently, since the shapes still match — so
/// it is rejected rather than clamped.
fn parse_symmetric_zero_point(
    value: Option<&Value>,
    mode: PerLayerMode,
    bits: i32,
    context: &str,
) -> Result<Option<i32>> {
    let Some(value) = value else {
        return Ok(None);
    };
    if mode != PerLayerMode::Affine {
        return Err(Error::from_reason(format!(
            "Invalid {context}: {SYMMETRIC_ZERO_POINT_KEY} describes an affine group whose \
             derived .biases companion was omitted, got mode {mode:?}"
        )));
    }
    let zero_point = parse_i32(value, context)?;
    let expected = 1i32 << (bits - 1);
    if zero_point != expected {
        return Err(Error::from_reason(format!(
            "Invalid {context}={zero_point} for {bits}-bit affine; a symmetric group subtracts \
             {expected}"
        )));
    }
    Ok(Some(zero_point))
}

/// The zero points a checkpoint's `quantization` block declares, resolved the
/// way the loaders resolve any other per-layer setting.
///
/// `per_layer` maps a [`normalize_per_layer_key`]-normalized tensor prefix to
/// its declared zero point; an entry present with value `None` means that
/// tensor has an override which is NOT symmetric, and must therefore shadow the
/// top-level `default` rather than inherit it.
#[derive(Debug, Default, Clone)]
pub struct SymmetricZeroPoints {
    pub default: Option<i32>,
    pub per_layer: HashMap<String, Option<i32>>,
}

impl SymmetricZeroPoints {
    /// The zero point in force for an already-normalized tensor prefix.
    pub fn for_key(&self, normalized_prefix: &str) -> Option<i32> {
        match self.per_layer.get(normalized_prefix) {
            Some(entry) => *entry,
            None => self.default,
        }
    }

    /// True when nothing in the block declares symmetry, so no companion needs
    /// rebuilding and the checkpoint behaves exactly as it did before the field
    /// existed.
    pub fn is_empty(&self) -> bool {
        self.default.is_none() && self.per_layer.values().all(Option::is_none)
    }
}

/// Read the `symmetric_zero_point` declarations out of a `quantization` block.
///
/// Shares [`parse_per_layer_entries`] with the ordinary settings parse, so the
/// two readers cannot disagree about which children are quantization entries or
/// which zero points are legal.
pub fn parse_symmetric_zero_points(
    quant_cfg: Option<&Value>,
    fallback_group_size: i32,
) -> Result<SymmetricZeroPoints> {
    let obj = quant_object(quant_cfg)?;
    let top_level_mode = parse_explicit_mode(
        obj.and_then(|q| q.get("mode")),
        "top-level quantization.mode",
    )?;
    let default = top_level_symmetric_zero_point(obj, top_level_mode)?;
    let (_, per_layer) = parse_per_layer_entries(obj, fallback_group_size)?;
    Ok(SymmetricZeroPoints { default, per_layer })
}

/// Validate the block-level `symmetric_zero_point`, which every tensor without
/// its own override inherits.
fn top_level_symmetric_zero_point(
    obj: Option<&serde_json::Map<String, Value>>,
    top_level_mode: Option<PerLayerMode>,
) -> Result<Option<i32>> {
    let Some(value) = obj.and_then(|q| q.get(SYMMETRIC_ZERO_POINT_KEY)) else {
        return Ok(None);
    };
    let bits_value = obj.and_then(|q| q.get("bits")).ok_or_else(|| {
        Error::from_reason(format!(
            "Invalid top-level quantization.{SYMMETRIC_ZERO_POINT_KEY}: a symmetric group must \
             also declare integer bits"
        ))
    })?;
    let bits = parse_bits(bits_value, top_level_mode, "top-level quantization.bits")?;
    parse_symmetric_zero_point(
        Some(value),
        top_level_mode.unwrap_or(PerLayerMode::Affine),
        bits,
        &format!("top-level quantization.{SYMMETRIC_ZERO_POINT_KEY}"),
    )
}

fn parse_per_layer_overrides(
    obj: Option<&serde_json::Map<String, Value>>,
    fallback_group_size: i32,
) -> Result<HashMap<String, PerLayerQuant>> {
    Ok(parse_per_layer_entries(obj, fallback_group_size)?.0)
}

/// Walk the per-tensor children of a `quantization` block once, yielding both
/// the `PerLayerQuant` overrides and the `symmetric_zero_point` declarations.
#[allow(clippy::type_complexity)]
fn parse_per_layer_entries(
    obj: Option<&serde_json::Map<String, Value>>,
    fallback_group_size: i32,
) -> Result<(HashMap<String, PerLayerQuant>, HashMap<String, Option<i32>>)> {
    let mut per_layer = HashMap::new();
    let mut zero_points = HashMap::new();
    let Some(obj) = obj else {
        return Ok((per_layer, zero_points));
    };

    for (key, value) in obj {
        let Some(child) = value.as_object() else {
            // MLX converters (mlx-lm / mlx-vlm / oMLX) record `"<tensor_path>": false`
            // for intentionally unquantized (dense) projections.
            if value == &Value::Bool(false) {
                continue;
            }
            let normalized = normalize_per_layer_key(key);
            let looks_like_tensor_path = normalized.starts_with("layers.")
                || normalized.starts_with("mtp.")
                || normalized == "lm_head"
                || normalized == "embedding"
                || normalized.starts_with("embed_tokens")
                || key.ends_with(".weight");
            if looks_like_tensor_path {
                return Err(Error::from_reason(format!(
                    "Invalid per-layer quantization override '{key}': expected an object, got {value}"
                )));
            }
            continue;
        };
        let looks_quantized = child.contains_key("bits")
            || child.contains_key("group_size")
            || child.contains_key("mode")
            || child.contains_key("input_amax")
            || child.contains_key(KQUANT_LAYOUT_KEY)
            || child.contains_key(SYMMETRIC_ZERO_POINT_KEY);
        if !looks_quantized {
            // Compatibility: unrelated nested metadata objects with no quant
            // schema fields remain outside the per-layer override map.
            continue;
        }

        let context = format!("per-layer quantization override '{key}'");
        let mode = parse_explicit_mode(child.get("mode"), &format!("{context}.mode"))?
            .unwrap_or(PerLayerMode::Affine);
        let bits_value = child.get("bits").ok_or_else(|| {
            Error::from_reason(format!(
                "Invalid {context}: an object containing mode/group_size must also contain integer bits"
            ))
        })?;
        let bits = parse_bits(bits_value, Some(mode), &format!("{context}.bits"))?;
        let group_size = match child.get("group_size") {
            Some(value) => parse_group_size(value, Some(mode), &format!("{context}.group_size"))?,
            None if matches!(mode, PerLayerMode::Mxfp4 | PerLayerMode::Mxfp8) => 32,
            None if mode == PerLayerMode::Nvfp4 => 16,
            None if matches!(
                mode,
                PerLayerMode::Q6K | PerLayerMode::Q3K | PerLayerMode::Q2K
            ) =>
            {
                16
            }
            None if matches!(
                mode,
                PerLayerMode::Q4K
                    | PerLayerMode::Q5K
                    | PerLayerMode::IQ4NL
                    | PerLayerMode::IQ4XS
                    | PerLayerMode::IQ3S
                    | PerLayerMode::IQ2XXS
                    | PerLayerMode::IQ2XS
                    | PerLayerMode::IQ2S
                    | PerLayerMode::IQ3XXS
                    | PerLayerMode::IQ1S
                    | PerLayerMode::IQ1M
            ) =>
            {
                32
            }
            None if mode == PerLayerMode::Fp8E4m3 => crate::quant::fp8_weight::FP8_E4M3_GROUP_SIZE,
            None if mode == PerLayerMode::Sym8 => SYM8_GROUP_SIZE_SENTINEL,
            None => {
                if !matches!(fallback_group_size, 32 | 64 | 128) {
                    return Err(Error::from_reason(format!(
                        "Invalid {context}: affine override omits group_size but would inherit \
                         unsupported top-level group_size {fallback_group_size}; specify 32, 64, or 128"
                    )));
                }
                fallback_group_size
            }
        };
        let input_amax = parse_input_amax(
            child.get("input_amax"),
            mode,
            bits,
            group_size,
            &format!("{context}.input_amax"),
        )?;
        let zero_point = parse_symmetric_zero_point(
            child.get(SYMMETRIC_ZERO_POINT_KEY),
            mode,
            bits,
            &format!("{context}.{SYMMETRIC_ZERO_POINT_KEY}"),
        )?;
        let layout = parse_layout(
            child.get(KQUANT_LAYOUT_KEY),
            mode,
            &format!("{context}.{KQUANT_LAYOUT_KEY}"),
        )?;
        let normalized = normalize_per_layer_key(key);
        zero_points.insert(normalized.clone(), zero_point);
        per_layer.insert(
            normalized,
            PerLayerQuant {
                bits,
                group_size,
                mode,
                input_amax,
                layout,
            },
        );
    }
    Ok((per_layer, zero_points))
}

/// Parse the `quantization` (or legacy `quantization_config`) block from a
/// pre-loaded JSON value into a `(top_level_mode, per_layer_overrides)` pair.
///
/// `fallback_group_size` is used for per-layer entries that omit `group_size`
/// (it is the affine packing default for that family, e.g. 64). The
/// `top_level_mode` comes from `quantization.mode` and is what should drive
/// the fallback `PerLayerQuant` for layers without an explicit override; if
/// the field is missing, this returns `None` and the caller should fall back to
/// the legacy `is_mxfp8` heuristic. An explicitly present but unknown or
/// non-string mode is rejected; it must never silently select another decoder.
pub fn parse_quant_block(
    quant_cfg: Option<&Value>,
    fallback_group_size: i32,
) -> Result<(Option<PerLayerMode>, HashMap<String, PerLayerQuant>)> {
    let obj = quant_object(quant_cfg)?;
    if obj.is_some_and(is_non_mlx_upstream_quant_block) {
        return Ok((None, HashMap::new()));
    }
    let top_level_mode = parse_explicit_mode(
        obj.and_then(|q| q.get("mode")),
        "top-level quantization.mode",
    )?;
    if let Some(value) = obj.and_then(|q| q.get("bits")) {
        parse_bits(value, top_level_mode, "top-level quantization.bits")?;
    }
    if let Some(value) = obj.and_then(|q| q.get("group_size")) {
        parse_group_size(value, top_level_mode, "top-level quantization.group_size")?;
    }
    if obj.is_some_and(|q| q.contains_key("input_amax")) {
        return Err(Error::from_reason(
            "Invalid top-level quantization.input_amax: activation calibration is supported only \
             on per-layer static-FP8 overrides (mxfp8 8/32 or affine 8/32)"
                .to_string(),
        ));
    }
    reject_top_level_layout(obj)?;
    top_level_symmetric_zero_point(obj, top_level_mode)?;
    let per_layer = parse_per_layer_overrides(obj, fallback_group_size)?;
    Ok((top_level_mode, per_layer))
}

/// The Tiled64 marker is a per-tensor statement about one array's bytes; a
/// block-level `layout` would claim it for tensors whose shapes cannot carry
/// it (embeddings, odd widths, expert stacks). Reject rather than inherit.
fn reject_top_level_layout(obj: Option<&serde_json::Map<String, Value>>) -> Result<()> {
    if obj.is_some_and(|q| q.contains_key(KQUANT_LAYOUT_KEY)) {
        return Err(Error::from_reason(format!(
            "Invalid top-level quantization.{KQUANT_LAYOUT_KEY}: the K-quant byte order is \
             declared per tensor, never for the whole block"
        )));
    }
    Ok(())
}

/// Extract numeric defaults plus fallible mode metadata from an already
/// selected quantization block. This is shared by the in-memory Qwen loaders
/// and the disk-backed Gemma/LFM loaders so explicit-mode validation cannot
/// diverge by family.
pub fn parse_quant_settings(
    quant_cfg: Option<&Value>,
    default_bits: i32,
    default_group_size: i32,
) -> Result<(
    i32,
    i32,
    Option<PerLayerMode>,
    HashMap<String, PerLayerQuant>,
)> {
    let obj = quant_object(quant_cfg)?;
    if obj.is_some_and(is_non_mlx_upstream_quant_block) {
        return Ok((default_bits, default_group_size, None, HashMap::new()));
    }
    let top_level_mode = parse_explicit_mode(
        obj.and_then(|q| q.get("mode")),
        "top-level quantization.mode",
    )?;
    let bits = match obj.and_then(|q| q.get("bits")) {
        Some(value) => parse_bits(value, top_level_mode, "top-level quantization.bits")?,
        None => default_bits,
    };
    let group_size = match obj.and_then(|q| q.get("group_size")) {
        Some(value) => {
            parse_group_size(value, top_level_mode, "top-level quantization.group_size")?
        }
        None => default_group_size,
    };
    if obj.is_some_and(|q| q.contains_key("input_amax")) {
        return Err(Error::from_reason(
            "Invalid top-level quantization.input_amax: activation calibration is supported only \
             on per-layer static-FP8 overrides (mxfp8 8/32 or affine 8/32)"
                .to_string(),
        ));
    }
    reject_top_level_layout(obj)?;
    top_level_symmetric_zero_point(obj, top_level_mode)?;
    let per_layer = parse_per_layer_overrides(obj, group_size)?;
    Ok((bits, group_size, top_level_mode, per_layer))
}

/// Read `config.json` from `model_path` and return the parsed
/// `quantization` (or legacy `quantization_config`) block, along with the
/// extracted `(bits, group_size)` defaults used by the affine packing path.
///
/// Returns `(bits, group_size, top_level_mode, per_layer_overrides)`. When
/// `config.json` is missing/unreadable, returns the supplied
/// `default_bits` / `default_group_size` and empty overrides.
pub fn load_quant_settings_from_disk(
    model_path: &Path,
    default_bits: i32,
    default_group_size: i32,
) -> Result<(
    i32,
    i32,
    Option<PerLayerMode>,
    HashMap<String, PerLayerQuant>,
)> {
    let config_path = model_path.join("config.json");
    let Ok(raw_str) = std::fs::read_to_string(&config_path) else {
        return Ok((default_bits, default_group_size, None, HashMap::new()));
    };
    let Ok(raw) = serde_json::from_str::<Value>(&raw_str) else {
        return Ok((default_bits, default_group_size, None, HashMap::new()));
    };
    let quant_cfg = select_quantization_block(&raw)?;
    parse_quant_settings(quant_cfg, default_bits, default_group_size)
}

/// Resolve the effective `PerLayerQuant` for a sanitized projection prefix.
///
/// This single helper backs both Qwen3.5 dense and MoE persistence so the
/// Rust loaders and the C++ quant-info registry agree on the (mode, bits,
/// group_size) tuple for every quantized projection. Divergence here would
/// corrupt the compiled forward path.
///
/// Resolution order:
///
/// 1. Direct override at `per_layer_quant[prefix]`.
/// 2. The `embedding` prefix aliases to the historical Hugging Face key
///    `embed_tokens` — the Rust loaders' embedding branch consults
///    `per_layer_quant.get("embed_tokens")` even though the sanitized
///    tensor is renamed `embed_tokens.*` -> `embedding.*`. The alias
///    is probed FIRST so the C++ registry sees the same override the
///    loader applied; a direct-key lookup is kept as a defensive
///    fallback for any future config that emits the override under the
///    sanitized key.
/// 3. Merged GDN projections (`*.in_proj_qkvz`, `*.in_proj_ba`) consult
///    the split-side overrides via `merge_per_layer`.
/// 4. Gate-mode prefixes — only meaningful for MoE — fall back to
///    `gate_default` when present; pass `None` from dense callers.
/// 5. Everything else falls back to `default_plq`.
pub fn effective_plq_for(
    prefix: &str,
    per_layer_quant: &HashMap<String, PerLayerQuant>,
    default_plq: PerLayerQuant,
    gate_default: Option<PerLayerQuant>,
) -> PerLayerQuant {
    let fallback = match gate_default {
        Some(gp)
            if prefix.ends_with(".mlp.gate") || prefix.ends_with(".mlp.shared_expert_gate") =>
        {
            gp
        }
        _ => default_plq,
    };

    // Mirror the embedding-loader alias: the loaders look up
    // `per_layer_quant.get("embed_tokens")` because the sanitized tensor
    // is renamed `embed_tokens.*` -> `embedding.*`. The C++ registry keys
    // off the sanitized prefix, so we must alias here.
    let direct = if prefix == "embedding" {
        per_layer_quant
            .get("embed_tokens")
            .or_else(|| per_layer_quant.get(prefix))
    } else {
        per_layer_quant.get(prefix)
    };

    direct
        .copied()
        .or_else(|| {
            if let Some(base) = prefix.strip_suffix(".in_proj_qkvz") {
                let qkv = per_layer_quant.get(&format!("{}.in_proj_qkv", base));
                let z = per_layer_quant.get(&format!("{}.in_proj_z", base));
                merge_per_layer(qkv, z, "in_proj_qkvz", "qkv", "z")
            } else if let Some(base) = prefix.strip_suffix(".in_proj_ba") {
                let b_val = per_layer_quant.get(&format!("{}.in_proj_b", base));
                let a_val = per_layer_quant.get(&format!("{}.in_proj_a", base));
                merge_per_layer(b_val, a_val, "in_proj_ba", "b", "a")
            } else {
                None
            }
        })
        .unwrap_or(fallback)
}

/// Merge two per-layer overrides into one for a fused weight.
///
/// Used when the source checkpoint stores quantization metadata under split
/// keys (e.g. `in_proj_qkv` + `in_proj_z`) but our model expects the merged
/// projection (`in_proj_qkvz`). When the two sides disagree we pick the
/// higher-precision side: higher `bits` wins; on equal bits, prefer
/// `Affine` > `Fp8E4m3` > `Sym8` > `Mxfp8` > `Nvfp4` > `Mxfp4`. (Plain FP8
/// has a floating per-output scale and ranks below affine-8 but above sym8;
/// in practice convert emits the same mode on both GDN split sides.)
pub fn merge_per_layer(
    lhs: Option<&PerLayerQuant>,
    rhs: Option<&PerLayerQuant>,
    merged_label: &str,
    lhs_label: &str,
    rhs_label: &str,
) -> Option<PerLayerQuant> {
    fn mode_rank(m: PerLayerMode) -> u8 {
        match m {
            // K-quants are ggml-native lossless imports; rank them above the
            // requantized affine/MX/NV modes. `mode_rank` is only consulted on
            // EQUAL bits, and the two K-quant families never share a bit width
            // (6 / 5 / 4), so the ordering among them is nominal.
            PerLayerMode::Q6K => 8,
            PerLayerMode::Q5K => 7,
            PerLayerMode::Q4K => 6,
            PerLayerMode::IQ3S => 9,
            PerLayerMode::IQ4XS => 8,
            PerLayerMode::IQ4NL => 7,
            PerLayerMode::Q3K => 6,
            PerLayerMode::Q2K => 6,
            PerLayerMode::IQ2XXS
            | PerLayerMode::IQ2XS
            | PerLayerMode::IQ2S
            | PerLayerMode::IQ3XXS
            | PerLayerMode::IQ1S
            | PerLayerMode::IQ1M => 6,
            PerLayerMode::Affine => 5,
            PerLayerMode::Fp8E4m3 => 4,
            PerLayerMode::Sym8 => 3,
            PerLayerMode::Mxfp8 => 2,
            PerLayerMode::Nvfp4 => 1,
            PerLayerMode::Mxfp4 => 0,
        }
    }
    fn pick(a: PerLayerQuant, b: PerLayerQuant) -> PerLayerQuant {
        if a.bits != b.bits {
            if a.bits > b.bits { a } else { b }
        } else if mode_rank(a.mode) >= mode_rank(b.mode) {
            a
        } else {
            b
        }
    }
    match (lhs, rhs) {
        (Some(&a), Some(&b)) if a != b => {
            warn!(
                "Merged {} has conflicting overrides: {}={:?}, {}={:?}. Using higher precision.",
                merged_label, lhs_label, a, rhs_label, b
            );
            Some(pick(a, b))
        }
        (Some(&a), _) | (_, Some(&a)) => Some(a),
        _ => None,
    }
}

// ============================================
// Shared non-MoE loader helpers (k2_horizon + lfm2)
// ============================================

/// The three dense-MLP projection bases under `prefix`.
///
/// Centralized so the quant-detection helper and the validate-path
/// stray-`.scales` rejection scan the identical key set.
pub(crate) fn dense_mlp_proj_bases(prefix: &str) -> [String; 3] {
    [
        format!("{prefix}.gate_proj"),
        format!("{prefix}.up_proj"),
        format!("{prefix}.down_proj"),
    ]
}

/// Whether the DENSE MLP at `prefix` is quantized.
///
/// A dense MLP is quantized iff ANY of its gate/up/down projections ships a
/// `.scales` companion tensor — not just `gate_proj.scales`. Keying off the
/// single `gate_proj.scales` sentinel let a checkpoint that carried
/// `up_proj.scales` / `down_proj.scales` (plus packed uint32 `.weight`s) but
/// happened to be missing exactly `gate_proj.scales` misclassify as plain
/// bf16 and silently install packed weights through the dense `Linear`
/// setters, producing corrupted output instead of failing loud.
///
/// SHARED between `load_dense_mlp_variant` (the load path) and the families'
/// `validate_mandatory_weights` so the two can never diverge on the
/// dense-vs-quantized determination.
pub(crate) fn dense_mlp_is_quantized(params: &HashMap<String, MxArray>, prefix: &str) -> bool {
    dense_mlp_proj_bases(prefix)
        .iter()
        .any(|base| params.contains_key(&format!("{base}.scales")))
}

// ============================================
// Parameterized QuantizedLinear & QuantizedSwitchLinear dispatch
// ============================================

/// How [`build_ql`] handles `PerLayerMode::Fp8E4m3`.
#[derive(Clone, Copy)]
pub(crate) enum QlFp8Policy {
    Allow,
    /// Reject with the non-Qwen3.5 DGX message naming `role` (e.g.
    /// `"projection"` or `"router gate"`).
    Reject {
        role: &'static str,
    },
    ReturnNone,
}

/// How [`build_ql`] handles `PerLayerMode::Sym8`.
#[derive(Clone, Copy)]
pub(crate) enum QlSym8Policy {
    Allow,
    RejectRouterGate,
    ReturnNone,
}

/// How [`build_ql`] handles `PerLayerMode::Mxfp8`.
#[derive(Clone, Copy)]
pub(crate) enum QlMxfp8Policy<'a> {
    Allow,
    Reject { reason: &'a str },
}

/// Policy for modes that a family either allows normally or ignores (`Ok(None)`).
#[derive(Clone, Copy)]
pub(crate) enum QlModeAllow {
    Allow,
    ReturnNone,
}

/// How [`build_ql`] handles Tiled64 repacking for Affine & K-quant projections.
pub(crate) enum QlTiling<'a> {
    /// Never tile (plain `try_build_quantized_linear` &
    /// `try_build_kquant_quantized_linear`).
    None,
    /// Tile eligible Affine (unless `input_amax.is_some()`) & K-quant
    /// projections, discarding the recorded repacked prefixes (for callers that
    /// borrow `params` by `&`).
    TileDiscard,
    /// Tile eligible Affine (unless `input_amax.is_some()`) & K-quant
    /// projections, appending repacked prefixes to the caller's collector for
    /// later `release_tiled_kquant_sources`.
    TileCollect(&'a mut Vec<String>),
}

/// How [`build_ql`] threads static FP8 activation `input_amax` / `amax_key`.
#[derive(Clone, Copy)]
pub(crate) enum InputAmaxPolicy {
    None,
    /// Only attach `plq.input_amax` and normalized `amax_key` on the recipe's
    /// activation-FP8 sites (`is_activation_fp8_site`).
    ActivationFp8SitesOnly,
    /// Attach `plq.input_amax` unconditionally (no `amax_key`).
    Unconditional,
}

/// Post-build promotion of Affine `.scales`/`.biases` sidecars.
#[derive(Clone, Copy)]
pub(crate) enum AffineSidecarPromotion {
    None,
    ToBf16,
    ToF32For(DType),
}

/// Per-family policy table for [`build_ql`].
pub(crate) struct QlBuildSpec<'a> {
    pub family: &'a str,
    pub validate_storage: bool,
    pub fp8: QlFp8Policy,
    pub sym8: QlSym8Policy,
    pub mxfp8: QlMxfp8Policy<'a>,
    pub mxfp4: QlModeAllow,
    pub kquant: QlModeAllow,
    pub tiling: QlTiling<'a>,
    pub input_amax: InputAmaxPolicy,
    pub promote_affine_sidecars: AffineSidecarPromotion,
    /// Optional NVFP4 post-build guard (e.g. Nemotron-H `.global_scale` gate).
    pub validate_nvfp4: Option<&'a dyn Fn(&str) -> Result<()>>,
    /// Policy governing NVFP4 outer-scale auto-resolution. Defaults to `Standard`;
    /// automatically treated as `ExternalCaller` when `validate_nvfp4` is set.
    pub nvfp4_outer_scale_policy: Nvfp4OuterScalePolicy,
    /// Optional Affine post-build guard (e.g. Nemotron-H `require_affine_sidecars`).
    pub validate_affine: Option<&'a dyn Fn(&HashMap<String, MxArray>, &str) -> Result<()>>,
    /// When `true` on CUDA, preserve tensors already settled in CUDA
    /// host-backed storage (`device < 0`) instead of repacking or promoting
    /// them onto the GPU.
    pub preserve_host_backed: bool,
    /// When `true`, skip eager per-projection `try_compact_q4k_uniform()` so
    /// the caller can compact a whole batch of projections in 2 GPU syncs via
    /// [`QuantizedLinear::try_compact_q4k_uniform_batch`].
    pub defer_q4k_uniform_compact: bool,
}

impl<'a> QlBuildSpec<'a> {
    /// Standard full-mode policy: storage guards on, all modes allowed,
    /// Tiled64 repacking enabled (discarding collector), no activation amax,
    /// no sidecar promotion.
    pub(crate) fn standard(family: &'a str) -> Self {
        Self {
            family,
            validate_storage: true,
            fp8: QlFp8Policy::Allow,
            sym8: QlSym8Policy::Allow,
            mxfp8: QlMxfp8Policy::Allow,
            mxfp4: QlModeAllow::Allow,
            kquant: QlModeAllow::Allow,
            tiling: QlTiling::TileDiscard,
            input_amax: InputAmaxPolicy::None,
            promote_affine_sidecars: AffineSidecarPromotion::None,
            validate_nvfp4: None,
            nvfp4_outer_scale_policy: Nvfp4OuterScalePolicy::Standard,
            validate_affine: None,
            preserve_host_backed: false,
            defer_q4k_uniform_compact: false,
        }
    }
}

/// Build a 2-D [`QuantizedLinear`] for `prefix` from resolved `plq`, governed
/// by `spec`. Centralizes the 20-arm [`PerLayerMode`] switch shared across
/// model families without altering any per-family behavior or error contract.
pub(crate) fn build_ql(
    params: &HashMap<String, MxArray>,
    prefix: &str,
    plq: PerLayerQuant,
    spec: QlBuildSpec<'_>,
) -> Result<Option<QuantizedLinear>> {
    if spec.validate_storage {
        ensure_int8_storage_resolves_sym8(params, prefix, plq.mode, spec.family)?;
        ensure_plain_fp8_storage_resolves_fp8_e4m3(params, prefix, plq.mode, spec.family)?;
        ensure_kquant_storage_resolves_kquant(params, prefix, plq.mode, spec.family)?;
        ensure_affine_biases_present(params, prefix, plq.mode, spec.family)?;
    }

    let (input_amax, amax_key) = match spec.input_amax {
        InputAmaxPolicy::None => (None, None),
        InputAmaxPolicy::ActivationFp8SitesOnly => {
            let nk = normalize_per_layer_key(prefix);
            let is_site = crate::calibration::activation_amax::is_activation_fp8_site(&nk);
            (
                if is_site { plq.input_amax } else { None },
                is_site.then_some(nk),
            )
        }
        InputAmaxPolicy::Unconditional => (plq.input_amax, None),
    };

    let mut discard_tiled = Vec::new();
    let tiled_collector = match spec.tiling {
        QlTiling::None => None,
        QlTiling::TileDiscard => Some(&mut discard_tiled),
        QlTiling::TileCollect(collector) => Some(collector),
    };

    let built = match plq.mode {
        PerLayerMode::Mxfp4 => match spec.mxfp4 {
            QlModeAllow::Allow => try_build_mxfp4_quantized_linear(params, prefix),
            QlModeAllow::ReturnNone => None,
        },
        PerLayerMode::Mxfp8 => match spec.mxfp8 {
            QlMxfp8Policy::Allow => try_build_mxfp8_quantized_linear(params, prefix),
            QlMxfp8Policy::Reject { reason } => {
                return Err(Error::from_reason(reason.to_string()));
            }
        },
        PerLayerMode::Nvfp4 => {
            let policy = if spec.validate_nvfp4.is_some() {
                Nvfp4OuterScalePolicy::ExternalCaller
            } else {
                spec.nvfp4_outer_scale_policy
            };
            let built = try_build_nvfp4_quantized_linear_with_policy(params, prefix, policy)?;
            if built.is_some()
                && let Some(validate) = spec.validate_nvfp4
            {
                validate(prefix)?;
            }
            built
        }
        PerLayerMode::Fp8E4m3 => match spec.fp8 {
            QlFp8Policy::Allow => try_build_fp8_e4m3_quantized_linear(params, prefix)?,
            QlFp8Policy::Reject { role } => {
                return Err(Error::from_reason(format!(
                    "{}: {role} '{prefix}' resolved to fp8_e4m3, but plain per-output \
                     E4M3 storage is supported only by Qwen3.5 DGX artifacts",
                    spec.family
                )));
            }
            QlFp8Policy::ReturnNone => None,
        },
        PerLayerMode::Affine => {
            let built = match tiled_collector {
                Some(tiled) if input_amax.is_none() => try_build_affine_quantized_linear_tiled(
                    params,
                    prefix,
                    plq.group_size,
                    plq.bits,
                    tiled,
                )?,
                _ => try_build_quantized_linear(params, prefix, plq.group_size, plq.bits),
            };
            if built.is_some()
                && let Some(validate) = spec.validate_affine
            {
                validate(params, prefix)?;
            }
            match spec.promote_affine_sidecars {
                AffineSidecarPromotion::None => built,
                AffineSidecarPromotion::ToBf16 => built
                    .map(|mut ql| {
                        ql.promote_affine_sidecars_to_bf16_with_host_policy(
                            spec.preserve_host_backed,
                        )
                        .map(|_| ql)
                    })
                    .transpose()?,
                AffineSidecarPromotion::ToF32For(compute_dtype) => built
                    .map(|mut ql| {
                        ql.promote_affine_sidecars_to_f32_with_host_policy(
                            compute_dtype,
                            spec.preserve_host_backed,
                        )
                        .map(|_| ql)
                    })
                    .transpose()?,
            }
        }
        PerLayerMode::Sym8 => match spec.sym8 {
            QlSym8Policy::Allow => try_build_sym8_quantized_linear(params, prefix)?,
            QlSym8Policy::RejectRouterGate => {
                return Err(Error::from_reason(format!(
                    "{}: router gate '{prefix}' resolved to sym8 quantization, but the router \
                     gate has no sym8 dispatch (convert force-emits an affine-8 override for it \
                     under a sym8 default) — malformed checkpoint, refusing to load",
                    spec.family
                )));
            }
            QlSym8Policy::ReturnNone => None,
        },
        PerLayerMode::Q6K
        | PerLayerMode::Q4K
        | PerLayerMode::Q5K
        | PerLayerMode::Q3K
        | PerLayerMode::Q2K
        | PerLayerMode::IQ4NL
        | PerLayerMode::IQ4XS
        | PerLayerMode::IQ3S
        | PerLayerMode::IQ2XXS
        | PerLayerMode::IQ2XS
        | PerLayerMode::IQ2S
        | PerLayerMode::IQ3XXS
        | PerLayerMode::IQ1S
        | PerLayerMode::IQ1M => match spec.kquant {
            QlModeAllow::ReturnNone => None,
            QlModeAllow::Allow => match tiled_collector {
                Some(tiled) => try_build_kquant_quantized_linear_tiled_with_options(
                    params,
                    prefix,
                    plq.mode,
                    plq.layout,
                    spec.family,
                    tiled,
                    spec.preserve_host_backed,
                    !spec.defer_q4k_uniform_compact,
                )?,
                None => try_build_kquant_quantized_linear(
                    params,
                    prefix,
                    plq.mode,
                    plq.layout,
                    spec.family,
                )?,
            },
        },
    };

    Ok(match spec.input_amax {
        InputAmaxPolicy::None => built,
        InputAmaxPolicy::ActivationFp8SitesOnly => {
            built.map(|ql| ql.with_input_amax(input_amax).with_amax_key(amax_key))
        }
        InputAmaxPolicy::Unconditional => built.map(|ql| ql.with_input_amax(input_amax)),
    })
}

/// Build a 3-D stacked-expert [`QuantizedSwitchLinear`] for `prefix` from
/// resolved `plq`, governed by `spec`.
pub(crate) fn build_qsl(
    params: &HashMap<String, MxArray>,
    prefix: &str,
    plq: PerLayerQuant,
    spec: QslBuildSpec<'_>,
) -> Result<Option<QuantizedSwitchLinear>> {
    if spec.validate_storage {
        ensure_int8_storage_resolves_sym8(params, prefix, plq.mode, spec.family)?;
        ensure_plain_fp8_storage_resolves_fp8_e4m3(params, prefix, plq.mode, spec.family)?;
        ensure_kquant_storage_resolves_kquant(params, prefix, plq.mode, spec.family)?;
        ensure_affine_biases_present(params, prefix, plq.mode, spec.family)?;
    }

    if spec.nvfp4_only && plq.mode != PerLayerMode::Nvfp4 {
        return Ok(None);
    }

    let attach_optional_scale =
        |built: Option<QuantizedSwitchLinear>| -> Result<Option<QuantizedSwitchLinear>> {
            let Some(qsl) = built else {
                return Ok(None);
            };
            let num_experts = qsl.get_weight().shape_at(0)?;
            if let Some(outer) = resolve_optional_outer_scale_3d(params, prefix, num_experts)? {
                Ok(Some(qsl.with_outer_scale(outer)))
            } else {
                Ok(Some(qsl))
            }
        };

    Ok(match plq.mode {
        PerLayerMode::Mxfp4 => {
            attach_optional_scale(try_build_mxfp4_quantized_switch_linear(params, prefix))?
        }
        PerLayerMode::Mxfp8 => {
            attach_optional_scale(try_build_mxfp8_quantized_switch_linear(params, prefix))?
        }
        PerLayerMode::Nvfp4 => {
            let policy = if spec.nvfp4_outer_scale.is_some() {
                Nvfp4OuterScalePolicy::ExternalCaller
            } else {
                Nvfp4OuterScalePolicy::Standard
            };
            let built =
                try_build_nvfp4_quantized_switch_linear_with_policy(params, prefix, policy)?;
            match (built, spec.nvfp4_outer_scale) {
                (Some(qsl), Some(resolve_scale)) => {
                    let gs = resolve_scale(params, prefix)?;
                    Some(qsl.with_outer_scale(gs))
                }
                (built, _) => built,
            }
        }
        PerLayerMode::Fp8E4m3 => match spec.fp8 {
            QslFp8Policy::Allow => try_build_fp8_e4m3_quantized_switch_linear(params, prefix)?,
            QslFp8Policy::RejectDgxOnly => {
                return Err(Error::from_reason(format!(
                    "{}: expert projection '{prefix}' resolved to fp8_e4m3, but plain \
                     per-output E4M3 storage is supported only by Qwen3.5 DGX artifacts",
                    spec.family
                )));
            }
            QslFp8Policy::RejectGemma4Experts => {
                return Err(Error::from_reason(format!(
                    "{} expert layer '{prefix}' resolved to fp8_e4m3, but plain \
                     per-output E4M3 storage is supported only for 2-D attention/linear \
                     tensors; Gemma4 experts must use the upstream NVFP4 low class",
                    spec.family
                )));
            }
            QslFp8Policy::RejectUnsupported => {
                return Err(Error::from_reason(format!(
                    "{}: unsupported MoE expert quantization mode {:?} on '{prefix}'",
                    spec.family, plq.mode
                )));
            }
            QslFp8Policy::ReturnNone => None,
        },
        PerLayerMode::Affine => {
            let built = try_build_quantized_switch_linear(params, prefix, plq.group_size, plq.bits);
            let _ = spec.affine_optional_outer_scale;
            attach_optional_scale(built)?
        }
        PerLayerMode::Q6K
        | PerLayerMode::Q4K
        | PerLayerMode::Q5K
        | PerLayerMode::Q3K
        | PerLayerMode::Q2K
        | PerLayerMode::IQ4NL
        | PerLayerMode::IQ4XS
        | PerLayerMode::IQ3S
        | PerLayerMode::IQ2XXS
        | PerLayerMode::IQ2XS
        | PerLayerMode::IQ2S
        | PerLayerMode::IQ3XXS
        | PerLayerMode::IQ1S
        | PerLayerMode::IQ1M => attach_optional_scale(try_build_kquant_quantized_switch_linear(
            params,
            prefix,
            plq.mode,
            plq.layout,
            spec.family,
        )?)?,
        PerLayerMode::Sym8 => match spec.sym8 {
            QslSym8Policy::RejectLfm2 => {
                return Err(Error::from_reason(format!(
                    "{}: expert projection '{prefix}' resolved to sym8 quantization, but 3-D \
                     stacked experts have no sym8 kernel (convert force-emits affine-8 overrides \
                     for experts under a sym8 default) — malformed checkpoint, refusing to load",
                    spec.family
                )));
            }
            QslSym8Policy::RejectGemma4 => {
                return Err(Error::from_reason(format!(
                    "sym8 expert layer '{prefix}': 3-D switch (expert) tensors cannot be sym8 \
                     (convert forces experts to affine under a sym8 default) — malformed checkpoint"
                )));
            }
            QslSym8Policy::RejectExplicitOrScaled(per_layer_quant) => {
                if !params.contains_key(&format!("{prefix}.scales"))
                    && !per_layer_quant.contains_key(prefix)
                {
                    return Ok(None);
                }
                return Err(Error::from_reason(format!(
                    "sym8 layer '{prefix}': per-expert switch_mlp projections (3-D stacked \
                     experts) have no sym8 kernel; convert forces these to an affine-8 \
                     per-layer override — re-convert the checkpoint"
                )));
            }
            QslSym8Policy::RejectUnsupported => {
                return Err(Error::from_reason(format!(
                    "{}: unsupported MoE expert quantization mode {:?} on '{prefix}'",
                    spec.family, plq.mode
                )));
            }
            QslSym8Policy::ReturnNone => None,
        },
    })
}

/// Build a NON-MoE `QuantizedLinear` for `base`, dispatching on the resolved
/// per-layer quant mode. Shared by `k2_horizon` and `lfm2` (whose copies were
/// verbatim modulo the `family` error-string tag).
pub(crate) fn build_non_moe_ql(
    params: &HashMap<String, MxArray>,
    base: &str,
    per_layer_quant: &HashMap<String, PerLayerQuant>,
    default_plq: PerLayerQuant,
    family: &str,
) -> Result<Option<QuantizedLinear>> {
    let plq = effective_plq_for(base, per_layer_quant, default_plq, None);
    build_ql(
        params,
        base,
        plq,
        QlBuildSpec {
            fp8: QlFp8Policy::Reject { role: "projection" },
            ..QlBuildSpec::standard(family)
        },
    )
}

/// Load a NON-MoE `LinearProj` either quantized (ANY mode) or plain bf16,
/// keyed off the presence of `{base}.scales`.
///
/// A quantized projection installs a `QuantizedLinear` backend whose
/// `forward` threads the resolved mode (affine / mxfp4 / mxfp8 / nvfp4 /
/// sym8 / K-quants) into `mlx_quantized_matmul` or the int8 kernels. There is
/// NO dense `get_weight()` materialization on the forward path — the
/// projection stays packed-only resident.
pub(crate) fn load_linear_proj_quantized_or_bf16(
    proj: &mut LinearProj,
    params: &HashMap<String, MxArray>,
    base: &str,
    per_layer_quant: &HashMap<String, PerLayerQuant>,
    default_plq: PerLayerQuant,
    family: &str,
) -> Result<()> {
    if params.contains_key(&format!("{base}.scales")) {
        // A `.scales` companion marks the tensor quantized. The packed
        // `.weight` MUST be present; `build_non_moe_ql` returns `Ok(None)`
        // otherwise — fail loud naming the tensor rather than leave random
        // init (mirrors the MoE branch's fail-loud contract). The `?`
        // preserves the sym8 builder's own descriptive `Err` (its validation
        // failures must surface verbatim, not be flattened into the generic
        // missing-group message).
        let ql = build_non_moe_ql(params, base, per_layer_quant, default_plq, family)?.ok_or_else(
            || {
                Error::from_reason(format!(
                    "{family}: quantized non-MoE tensor '{base}' has '.scales' but its packed \
                     '.weight' could not be resolved (missing weight/scales) — refusing to load \
                     with random init"
                ))
            },
        )?;
        proj.set_quantized(ql);
    } else if let Some(w) = params.get(&format!("{base}.weight")) {
        // No `.scales` ⇒ dense route. A truncated sym8 group (int8 `.weight`
        // whose `.scales` was stripped) lands HERE — the dtype guard fails
        // loud instead of letting int8 bytes reach a dense bf16 matmul.
        ensure_dense_weight_floating(&format!("{base}.weight"), w)?;
        proj.set_weight(w, base)?;
    }
    Ok(())
}

/// Load a NON-MoE dense `MLPVariant` (gate/up/down projections) either
/// quantized (ANY mode) or plain bf16, keyed off the presence of ANY
/// projection's `.scales` (via the shared [`dense_mlp_is_quantized`] helper).
///
/// Non-MoE quant is PER-TENSOR independent, but a dense MLP's three
/// projections are co-quantized by `mlx_lm.convert` (all or none), so we key
/// the variant swap off ANY of the three `{base}.scales` companions (NOT just
/// `gate_proj.scales` — a checkpoint missing exactly that one sentinel while
/// carrying packed weights + the other `.scales` must NOT misclassify as
/// bf16) and then require the whole group via `build_non_moe_ql` (fail loud
/// on any missing half). When quantized, the `MLPVariant` is swapped in place
/// to `Quantized`, whose forward runs three `QuantizedLinear::forward` +
/// swiglu with NO dense `get_weight()` copy. When not, the existing
/// `Standard(MLP)` arm loads its weights through the eager-dense `Linear`
/// setters (unchanged behavior).
pub(crate) fn load_dense_mlp_variant(
    ff: &mut MLPVariant,
    params: &HashMap<String, MxArray>,
    prefix: &str,
    per_layer_quant: &HashMap<String, PerLayerQuant>,
    default_plq: PerLayerQuant,
    family: &str,
) -> Result<()> {
    let gate_base = format!("{prefix}.gate_proj");
    let up_base = format!("{prefix}.up_proj");
    let down_base = format!("{prefix}.down_proj");

    if dense_mlp_is_quantized(params, prefix) {
        // Quantized dense MLP: build all three projections and swap the
        // variant to `Quantized` in place. A missing half on ANY projection
        // fails loud (validate_mandatory_weights already rejects lone-half
        // groups, but the builder-level guard catches any skew it cannot
        // see). The first `?` preserves the sym8 builder's own descriptive
        // `Err`.
        let gate_proj = build_non_moe_ql(params, &gate_base, per_layer_quant, default_plq, family)?
            .ok_or_else(|| {
                Error::from_reason(format!(
                    "{family}: quantized dense-MLP projection '{gate_base}' could not be \
                         built (missing weight/scales)"
                ))
            })?;
        let up_proj = build_non_moe_ql(params, &up_base, per_layer_quant, default_plq, family)?
            .ok_or_else(|| {
                Error::from_reason(format!(
                    "{family}: quantized dense-MLP projection '{up_base}' could not be built \
                     (missing weight/scales)"
                ))
            })?;
        let down_proj = build_non_moe_ql(params, &down_base, per_layer_quant, default_plq, family)?
            .ok_or_else(|| {
                Error::from_reason(format!(
                    "{family}: quantized dense-MLP projection '{down_base}' could not be \
                         built (missing weight/scales)"
                ))
            })?;
        *ff = MLPVariant::Quantized {
            gate_proj,
            up_proj,
            down_proj,
            gate_up: None,
        };
        ff.finalize_gate_up()?;
    } else {
        // Plain bf16 dense MLP. The variant is `Standard(MLP)` (default at
        // construction); load each projection's weight through the
        // eager-dense `Linear` setters. Each dense load is dtype-guarded: a
        // truncated sym8 group (int8 `.weight`, `.scales` stripped on ALL
        // THREE projections) classifies as dense and would otherwise smuggle
        // int8 bytes into bf16 matmuls.
        if let Some(w) = params.get(&format!("{gate_base}.weight")) {
            ensure_dense_weight_floating(&format!("{gate_base}.weight"), w)?;
            ff.set_gate_proj_weight(w)?;
        }
        if let Some(w) = params.get(&format!("{up_base}.weight")) {
            ensure_dense_weight_floating(&format!("{up_base}.weight"), w)?;
            ff.set_up_proj_weight(w)?;
        }
        if let Some(w) = params.get(&format!("{down_base}.weight")) {
            ensure_dense_weight_floating(&format!("{down_base}.weight"), w)?;
            ff.set_down_proj_weight(w)?;
        }
    }
    Ok(())
}

/// Map a resolved `PerLayerMode` to the MLX quantization mode string threaded
/// into `mlx_dequantize` / `mlx_quantized_matmul` on the packed-load paths
/// (packed embedding, packed quant-info). The per-mode group_size / bits
/// constants are forced by the FP modes (the `.scales` companion encodes the
/// format); affine carries its own `bits` / `group_size` from the PLQ.
///
/// `ctx` names the tensor/prefix in the rejections: sym8 has no MLX pack (its
/// int8 weight is consumed by the dedicated W8A8/W8A16 kernels, never
/// `mlx_quantized_matmul`/`mlx_dequantize`), plain fp8_e4m3 has no packed
/// representation here, and K-quant GGUF imports keep the embedding dense.
/// All three are fail-loud rather than silently mis-decoded.
pub(crate) fn plq_to_packed_params(
    plq: PerLayerQuant,
    ctx: &str,
    family: &str,
) -> Result<(i32, i32, &'static str)> {
    Ok(match plq.mode {
        PerLayerMode::Affine => (plq.group_size, plq.bits, "affine"),
        PerLayerMode::Mxfp8 => (MXFP8_GROUP_SIZE, MXFP8_BITS, "mxfp8"),
        PerLayerMode::Mxfp4 => (MXFP4_GROUP_SIZE, MXFP4_BITS, "mxfp4"),
        PerLayerMode::Nvfp4 => (NVFP4_GROUP_SIZE, NVFP4_BITS, "nvfp4"),
        PerLayerMode::Fp8E4m3 => {
            return Err(Error::from_reason(format!(
                "{family}: '{ctx}' resolved to fp8_e4m3, but the packed embedding/quant-info \
                 path has no plain per-output E4M3 representation"
            )));
        }
        PerLayerMode::Sym8 => {
            return Err(Error::from_reason(format!(
                "{family}: '{ctx}' resolved to sym8 quantization, but this packed-quant path \
                 (embedding / packed quant-info) has no sym8 dispatch — convert never emits \
                 sym8 for these tensors (the {family} embedding stays dense bf16 under a sym8 \
                 default), so this checkpoint is malformed; refusing to load"
            )));
        }
        PerLayerMode::Q6K
        | PerLayerMode::Q4K
        | PerLayerMode::Q5K
        | PerLayerMode::Q2K
        | PerLayerMode::Q3K
        | PerLayerMode::IQ4NL
        | PerLayerMode::IQ4XS
        | PerLayerMode::IQ3S
        | PerLayerMode::IQ2XXS
        | PerLayerMode::IQ2XS
        | PerLayerMode::IQ2S
        | PerLayerMode::IQ3XXS
        | PerLayerMode::IQ1S
        | PerLayerMode::IQ1M => {
            return Err(Error::from_reason(format!(
                "{family}: '{ctx}' resolved to K-quant ({:?}), but the packed embedding / \
                 quant-info path does not support ggml K-quants — a K-quant GGUF import keeps \
                 the {family} embedding dense bf16, so this checkpoint is malformed; refusing \
                 to load",
                plq.mode
            )));
        }
    })
}

/// Load a non-MoE `Embedding` either PACKED-quantized (ANY mode) or plain
/// bf16, keyed off `{base}.scales`.
///
/// The embedding stays PACKED-resident: `nn::Embedding::load_quantized_packed`
/// retains the packed `.weight`/`.scales`/(`.biases`) AS-IS — it does NOT
/// pre-dequantize the table — so a fully-quantized checkpoint (incl. the
/// embedding) saves the full `vocab × hidden × 2` bytes a dense table would
/// cost. `forward` gather-then-dequantizes only the looked-up rows; a tied
/// lm_head's logits path calls `Embedding::as_linear` (a
/// `mlx_quantized_matmul` on the packed tensors), so the dense table is
/// never materialized.
///
/// All four packed modes are supported (affine + mxfp4/mxfp8/nvfp4): the
/// mode is resolved via `effective_plq_for` and threaded into the packed
/// backend via [`plq_to_packed_params`]. mxfp4/mxfp8/nvfp4 groups ship
/// `.weight` + `.scales` only (no `.biases`); affine ships `.weight` +
/// `.scales` + optional `.biases`.
pub(crate) fn load_embedding_affine_or_bf16(
    embedding: &mut Embedding,
    params: &HashMap<String, MxArray>,
    base: &str,
    per_layer_quant: &HashMap<String, PerLayerQuant>,
    default_plq: PerLayerQuant,
    family: &str,
) -> Result<()> {
    if let Some(scales) = params.get(&format!("{base}.scales")) {
        let weight = params.get(&format!("{base}.weight")).ok_or_else(|| {
            Error::from_reason(format!(
                "{family}: quantized embedding '{base}' has '.scales' but is missing its packed \
                 '.weight'"
            ))
        })?;
        let plq = effective_plq_for(base, per_layer_quant, default_plq, None);
        ensure_row_major_kquant_layout(plq, base, family)?;
        // Rejects sym8/fp8_e4m3/K-quants (descriptive Errs): the packed
        // embedding backend feeds `mlx_dequantize`/`mlx_quantized_matmul`,
        // which have no pack for those storage classes.
        let (group_size, bits, mode) = plq_to_packed_params(plq, base, family)?;
        // mxfp4/mxfp8/nvfp4 carry no quant biases; affine may.
        let biases = params.get(&format!("{base}.biases"));
        embedding.load_quantized_packed(weight, scales, biases, group_size, bits, mode)?;
    } else if let Some(w) = params.get(&format!("{base}.weight")) {
        // Dense fallback (no `.scales`): a stripped quant group must never
        // reach the dense lookup / tied-lm_head matmul.
        ensure_dense_weight_floating(&format!("{base}.weight"), w)?;
        embedding.load_weight(w)?;
    }
    Ok(())
}

/// Load an `Embedding` either PACKED-quantized (ggml K/IQ-quant, affine, or
/// MXFP4/MXFP8/NVFP4) or dense floating-point (BF16/F16/F32), keyed off
/// `{base}.scales`.
///
/// Unlike [`load_embedding_affine_or_bf16`] (which rejects K-quant modes for
/// families whose GGUF imports keep dense embeddings), this helper supports
/// packed native K/IQ-quant embeddings (`q4k`/`q5k`/`q6k`/`q2k`/`q3k`/`iq*`)
/// alongside affine and MX/NVFP4 while enforcing every storage and layout
/// safety guard (`ensure_int8_storage_resolves_sym8`,
/// `ensure_plain_fp8_storage_resolves_fp8_e4m3`,
/// `ensure_kquant_storage_resolves_kquant`, `ensure_affine_biases_present`,
/// `ensure_row_major_kquant_layout`, and `ensure_dense_weight_floating`).
#[allow(dead_code)]
pub(crate) fn load_embedding_quantized_or_bf16(
    embedding: &mut Embedding,
    params: &HashMap<String, MxArray>,
    base: &str,
    per_layer_quant: &HashMap<String, PerLayerQuant>,
    default_plq: PerLayerQuant,
    family: &str,
) -> Result<()> {
    if let Some(scales) = params.get(&format!("{base}.scales")) {
        let weight = params.get(&format!("{base}.weight")).ok_or_else(|| {
            Error::from_reason(format!(
                "{family}: quantized embedding '{base}' has '.scales' but is missing its packed \
                 '.weight'"
            ))
        })?;
        let plq = effective_plq_for(base, per_layer_quant, default_plq, None);
        ensure_int8_storage_resolves_sym8(params, base, plq.mode, family)?;
        ensure_plain_fp8_storage_resolves_fp8_e4m3(params, base, plq.mode, family)?;
        ensure_kquant_storage_resolves_kquant(params, base, plq.mode, family)?;
        ensure_affine_biases_present(params, base, plq.mode, family)?;
        ensure_row_major_kquant_layout(plq, base, family)?;
        if is_kquant_mode(plq.mode) {
            let kq = resolve_kquant_group(params, base, plq.mode, plq.layout, 2, family)?
                .ok_or_else(|| {
                    Error::from_reason(format!(
                        "{family}: quantized K-quant embedding '{base}' unexpectedly missing \
                         '.scales'"
                    ))
                })?;
            embedding.load_quantized_packed(
                &kq.weight,
                &kq.scales,
                Some(&kq.biases),
                kq.group_size,
                kq.bits,
                kq.mode_str,
            )?;
        } else {
            let (group_size, bits, mode) = plq_to_packed_params(plq, base, family)?;
            let biases = params.get(&format!("{base}.biases"));
            embedding.load_quantized_packed(weight, scales, biases, group_size, bits, mode)?;
        }
    } else if let Some(w) = params.get(&format!("{base}.weight")) {
        ensure_dense_weight_floating(&format!("{base}.weight"), w)?;
        embedding.load_weight(w)?;
    }
    Ok(())
}

/// Router gate fallback PLQ for a MoE checkpoint given its resolved default
/// quantization mode.
pub(crate) fn compute_moe_gate_default(default_mode: PerLayerMode) -> PerLayerQuant {
    let default_gate_mode = if matches!(default_mode, PerLayerMode::Mxfp8) {
        PerLayerMode::Mxfp8
    } else {
        PerLayerMode::Affine
    };
    let default_gate_group_size = if matches!(default_gate_mode, PerLayerMode::Mxfp8) {
        32
    } else {
        GATE_QUANT_GROUP_SIZE
    };
    default_per_layer_quant(GATE_QUANT_BITS, default_gate_group_size, default_gate_mode)
}

// ============================================
// Meta `fractional_q4` (INT4) & NVIDIA ModelOpt NVFP4 Helpers
// ============================================

fn quant_sub_objects(config_json: &Value) -> impl Iterator<Item = &serde_json::Map<String, Value>> {
    [
        config_json.as_object(),
        config_json
            .get("quantization_config")
            .and_then(Value::as_object),
        config_json.get("quantization").and_then(Value::as_object),
        config_json
            .get("text_config")
            .and_then(|t| t.get("quantization_config"))
            .and_then(Value::as_object),
        config_json
            .get("text_config")
            .and_then(|t| t.get("quantization"))
            .and_then(Value::as_object),
    ]
    .into_iter()
    .flatten()
}

/// Returns `true` when `config_json` declares Meta's `fractional_q4` QAT INT4
/// quantization scheme (`quant_method == "fractional_q4"` at top level, inside
/// `quantization_config` / `quantization`, or under `text_config`).
pub fn is_fractional_q4_config(config_json: &Value) -> bool {
    quant_sub_objects(config_json)
        .any(|obj| obj.get("quant_method").and_then(Value::as_str) == Some("fractional_q4"))
}

/// Returns `true` when `config_json` declares an NVIDIA ModelOpt NVFP4 /
/// `MIXED_PRECISION` quantization scheme (`quant_method == "modelopt"` or
/// `quant_algo` in `{"MIXED_PRECISION", "W4A16_NVFP4", "NVFP4"}`).
pub fn is_modelopt_nvfp4_config(config_json: &Value) -> bool {
    quant_sub_objects(config_json).any(|obj| {
        obj.get("quant_method").and_then(Value::as_str) == Some("modelopt")
            || matches!(
                obj.get("quant_algo").and_then(Value::as_str),
                Some("MIXED_PRECISION" | "W4A16_NVFP4" | "NVFP4")
            )
    })
}

fn promote_float_dtype(a: DType, b: DType) -> DType {
    if a == b { a } else { DType::Float32 }
}

/// Choose the lossless sidecar dtype for repacked `fractional_q4` affine
/// `(scales, biases)` given the source `(weight_scale, weight_offset)` dtypes
/// and the caller's `target_dtype`.
///
/// Follows IEEE / MLX `promote_types`:
/// - `(BF16, BF16)` with `BF16` target -> `BF16` (preserves Metal `a4g64@t64` Tiled64 NAX).
/// - `(F16, F16)` with `F16` target -> `F16` (preserves native F16 precision).
/// - Any `F32` source/target or mixed `F16`/`BF16` -> `F32` (never downcasts F32/F16
///   fractional offsets into 7-bit-mantissa BF16, which can zero out small residuals like
///   `(-7.99) * 1 + 8 * 1 = 0.01`).
fn fractional_q4_sidecar_dtype(scale_dt: DType, offset_dt: DType, target_dtype: DType) -> DType {
    let source_dt = promote_float_dtype(scale_dt, offset_dt);
    promote_float_dtype(source_dt, target_dtype)
}

fn repack_fractional_q4_to_affine_group(
    weight_packed: &MxArray,
    weight_scale: &MxArray,
    weight_offset: &MxArray,
    target_group_size: i32,
    target_dtype: DType,
) -> Result<(MxArray, MxArray, MxArray)> {
    if !matches!(target_group_size, 64 | 128) {
        return Err(Error::from_reason(format!(
            "fractional_q4 repack: unsupported target_group_size {target_group_size} (expected 64 or 128)"
        )));
    }
    if !matches!(
        target_dtype,
        DType::BFloat16 | DType::Float16 | DType::Float32
    ) {
        return Err(Error::from_reason(format!(
            "fractional_q4 repack: target_dtype must be floating point, got {target_dtype:?}"
        )));
    }
    if weight_packed.dtype()? != DType::Uint8 {
        return Err(Error::from_reason(format!(
            "fractional_q4 repack: weight_packed must be Uint8, got {:?}",
            weight_packed.dtype()?
        )));
    }
    let w_shape = weight_packed.shape()?;
    if w_shape.len() != 2 || w_shape[0] <= 0 || w_shape[1] <= 0 {
        return Err(Error::from_reason(format!(
            "fractional_q4 repack: weight_packed must be non-empty 2-D [N, K/2], got {:?}",
            w_shape.as_ref()
        )));
    }
    let (n, k_half) = (w_shape[0], w_shape[1]);
    if k_half % 4 != 0 {
        return Err(Error::from_reason(format!(
            "fractional_q4 repack: weight_packed columns K/2={k_half} must be divisible by 4 to bitcast to Uint32"
        )));
    }
    let k = k_half
        .checked_mul(2)
        .ok_or_else(|| Error::from_reason("fractional_q4 repack: K dimension overflows i64"))?;
    let s_shape = weight_scale.shape()?;
    let o_shape = weight_offset.shape()?;
    if s_shape.len() != 2 || o_shape.len() != 2 || s_shape.as_ref() != o_shape.as_ref() {
        return Err(Error::from_reason(format!(
            "fractional_q4 repack: weight_scale {:?} and weight_offset {:?} must be matching 2-D tensors",
            s_shape.as_ref(),
            o_shape.as_ref()
        )));
    }
    let (s_n, g) = (s_shape[0], s_shape[1]);
    if s_n != n || g <= 0 || k % g != 0 {
        return Err(Error::from_reason(format!(
            "fractional_q4 repack: scale shape [{s_n}, {g}] does not match unpacked weight shape [{n}, {k}]"
        )));
    }
    let src_group_size = k / g;
    let tgt_gs = i64::from(target_group_size);
    if src_group_size < tgt_gs || src_group_size % tgt_gs != 0 {
        return Err(Error::from_reason(format!(
            "fractional_q4 repack: source group_size={src_group_size} is not a positive multiple of target_group_size={target_group_size}"
        )));
    }
    let scale_dt = weight_scale.dtype()?;
    let offset_dt = weight_offset.dtype()?;
    for (label, dt) in [("weight_scale", scale_dt), ("weight_offset", offset_dt)] {
        if !matches!(dt, DType::Float16 | DType::BFloat16 | DType::Float32) {
            return Err(Error::from_reason(format!(
                "fractional_q4 repack: {label} must be floating point, got {dt:?}"
            )));
        }
    }

    // `low_nibble_even_col` packs consecutive nibbles (q0..q7) into 4 bytes in
    // exact little-endian order, matching MLX's 4-bit Uint32 affine layout with
    // zero nibble reshuffling.
    let weight_u32 = weight_packed.view(DType::Uint32)?;

    let sidecar_dtype = fractional_q4_sidecar_dtype(scale_dt, offset_dt, target_dtype);
    let scale_f32 = if scale_dt == DType::Float32 {
        weight_scale.clone()
    } else {
        weight_scale.astype(DType::Float32)?
    };
    let offset_f32 = if offset_dt == DType::Float32 {
        weight_offset.clone()
    } else {
        weight_offset.astype(DType::Float32)?
    };
    let bias_f32 = offset_f32.mul(&scale_f32)?;

    let scales_base = if scale_dt == sidecar_dtype {
        weight_scale.clone()
    } else if sidecar_dtype == DType::Float32 {
        scale_f32
    } else {
        scale_f32.astype(sidecar_dtype)?
    };
    let biases_base = if sidecar_dtype == DType::Float32 {
        bias_f32
    } else {
        bias_f32.astype(sidecar_dtype)?
    };

    let repeat_factor = (src_group_size / tgt_gs) as i32;
    let (scales, biases) = if repeat_factor == 1 {
        (scales_base, biases_base)
    } else {
        (
            scales_base.repeat(repeat_factor, 1)?,
            biases_base.repeat(repeat_factor, 1)?,
        )
    };
    Ok((weight_u32, scales, biases))
}

/// Losslessly repack Meta `fractional_q4` tensors (`weight_packed: Uint8 [N, K/2]`,
/// `weight_scale: F16/BF16/F32 [N, K/256]`, `weight_offset: F16/BF16/F32 [N, K/256]`)
/// into MLX affine `bits=4, group_size=128` `(weight_u32, scales, biases)` with
/// zero re-quantization.
///
/// Exact algebra: `((q + weight_offset) * weight_scale) = q * scales + biases`,
/// with `biases = weight_offset_f32 * weight_scale_f32` cast to the promoted
/// sidecar dtype (`promote(weight_scale.dtype, weight_offset.dtype, target_dtype)`
/// so F32/F16 fractional sidecars are never truncated to BF16), replicated 2×
/// along axis -1 so every 256-element group maps losslessly onto two identical
/// 128-element MLX affine groups.
pub fn repack_fractional_q4_to_affine_128(
    weight_packed: &MxArray,
    weight_scale: &MxArray,
    weight_offset: &MxArray,
    target_dtype: DType,
) -> Result<(MxArray, MxArray, MxArray)> {
    repack_fractional_q4_to_affine_group(
        weight_packed,
        weight_scale,
        weight_offset,
        128,
        target_dtype,
    )
}

/// Losslessly repack Meta `fractional_q4` tensors (`gs=256`) into MLX affine
/// `bits=4, group_size=64` `(weight_u32, scales, biases)` (4× group replication),
/// preserving higher-precision F32/F16 source sidecars and enabling Metal
/// `a4g64@t64` Tiled64 NAX kernels when both source sidecars and `target_dtype`
/// are `DType::BFloat16`.
pub fn repack_fractional_q4_to_affine_64(
    weight_packed: &MxArray,
    weight_scale: &MxArray,
    weight_offset: &MxArray,
    target_dtype: DType,
) -> Result<(MxArray, MxArray, MxArray)> {
    repack_fractional_q4_to_affine_group(
        weight_packed,
        weight_scale,
        weight_offset,
        64,
        target_dtype,
    )
}

fn resolve_fractional_q4_triplet<'a>(
    params: &'a HashMap<String, MxArray>,
    prefix: &str,
) -> Result<Option<(&'a MxArray, &'a MxArray, &'a MxArray)>> {
    let packed = params.get(&format!("{prefix}.weight_packed"));
    let scale = params.get(&format!("{prefix}.weight_scale"));
    let offset = params.get(&format!("{prefix}.weight_offset"));
    match (packed, scale, offset) {
        (None, None, None) => Ok(None),
        (Some(p), Some(s), Some(o)) => Ok(Some((p, s, o))),
        _ => Err(Error::from_reason(format!(
            "fractional_q4 layer '{prefix}': incomplete tensor group (weight_packed={}, weight_scale={}, weight_offset={})",
            packed.is_some(),
            scale.is_some(),
            offset.is_some()
        ))),
    }
}

/// Build an MLX affine `bits=4, group_size=128` [`QuantizedLinear`] from a
/// `fractional_q4` group (`{prefix}.weight_packed`, `{prefix}.weight_scale`,
/// `{prefix}.weight_offset`, optional `{prefix}.bias`).
///
/// Returns `Ok(None)` when none of the three `fractional_q4` tensors exist
/// under `prefix`. Fails loud on a partial or malformed group.
pub fn build_fractional_q4_linear(
    params: &HashMap<String, MxArray>,
    prefix: &str,
    target_dtype: DType,
) -> Result<Option<QuantizedLinear>> {
    let Some((packed, scale, offset)) = resolve_fractional_q4_triplet(params, prefix)? else {
        return Ok(None);
    };
    let (w_u32, scales, biases) =
        repack_fractional_q4_to_affine_128(packed, scale, offset, target_dtype)?;
    let bias = params.get(&format!("{prefix}.bias")).cloned();
    Ok(Some(QuantizedLinear::new(
        w_u32,
        scales,
        Some(biases),
        bias,
        128,
        4,
        "affine".to_string(),
    )))
}

/// Build an MLX affine `bits=4, group_size=64` [`QuantizedLinear`] from a
/// `fractional_q4` group, tiling into Metal `a4g64@t64` when
/// `kquant_tiled_enabled()` holds, the source sidecars are BF16, and the shape
/// is tileable. Higher-precision F32/F16 source sidecars stay un-tiled in
/// row-major MLX affine F32 so fractional offsets are never truncated to BF16.
pub fn build_fractional_q4_linear_tiled64(
    params: &HashMap<String, MxArray>,
    prefix: &str,
) -> Result<Option<QuantizedLinear>> {
    let Some((packed, scale, offset)) = resolve_fractional_q4_triplet(params, prefix)? else {
        return Ok(None);
    };
    let (w_u32, scales, biases) =
        repack_fractional_q4_to_affine_64(packed, scale, offset, DType::BFloat16)?;
    let bias = params.get(&format!("{prefix}.bias")).cloned();
    let mut ql = QuantizedLinear::new(
        w_u32,
        scales,
        Some(biases),
        bias,
        64,
        4,
        "affine".to_string(),
    );
    if kquant_tiled_enabled() {
        let _ = ql.tile_kquant_layout_any_shape()?;
    }
    Ok(Some(ql))
}

/// Load a `fractional_q4` embedding (`{prefix}.weight_packed`,
/// `{prefix}.weight_scale`, `{prefix}.weight_offset`) into `embedding` as a
/// packed affine `bits=4, group_size=128` table with `output_dtype = target_dtype`.
///
/// Returns `Ok(true)` if loaded, `Ok(false)` when no `fractional_q4` tensors
/// are present under `prefix`, or `Err` on a partial/malformed group.
pub fn load_fractional_q4_embedding(
    embedding: &mut Embedding,
    params: &HashMap<String, MxArray>,
    prefix: &str,
    target_dtype: DType,
) -> Result<bool> {
    let Some((packed, scale, offset)) = resolve_fractional_q4_triplet(params, prefix)? else {
        return Ok(false);
    };
    let (w_u32, scales, biases) =
        repack_fractional_q4_to_affine_128(packed, scale, offset, target_dtype)?;
    embedding.load_quantized_packed(&w_u32, &scales, Some(&biases), 128, 4, "affine")?;
    embedding.set_packed_output_dtype(target_dtype);
    Ok(true)
}

fn resolve_modelopt_nvfp4_tensors(
    params: &HashMap<String, MxArray>,
    prefix: &str,
) -> Result<Option<(MxArray, MxArray, MxArray, f32)>> {
    let scale_key = format!("{prefix}.weight_scale");
    let scale2_key = format!("{prefix}.weight_scale_2");
    let Some(scales) = params.get(&scale_key) else {
        if params.contains_key(&scale2_key) {
            return Err(Error::from_reason(format!(
                "ModelOpt NVFP4 layer '{prefix}': '{scale2_key}' present without '{scale_key}'"
            )));
        }
        return Ok(None);
    };
    if params.contains_key(&format!("{prefix}.weight_packed"))
        || params.contains_key(&format!("{prefix}.weight_offset"))
    {
        return Err(Error::from_reason(format!(
            "ModelOpt NVFP4 layer '{prefix}': found fractional_q4 sidecars alongside '{scale_key}'"
        )));
    }
    let weight_key = format!("{prefix}.weight");
    let weight = params.get(&weight_key).ok_or_else(|| {
        Error::from_reason(format!(
            "ModelOpt NVFP4 layer '{prefix}': '{scale_key}' present without '{weight_key}'"
        ))
    })?;
    if scales.dtype()? != DType::Uint8 {
        return Err(Error::from_reason(format!(
            "ModelOpt NVFP4 layer '{prefix}': '{scale_key}' must be Uint8 (F8E4M3), got {:?}",
            scales.dtype()?
        )));
    }
    let w_shape = weight.shape()?;
    let s_shape = scales.shape()?;
    if w_shape.len() != 2 || s_shape.len() != 2 {
        return Err(Error::from_reason(format!(
            "ModelOpt NVFP4 layer '{prefix}': expected 2-D weight and weight_scale, got {:?} and {:?}",
            w_shape.as_ref(),
            s_shape.as_ref()
        )));
    }
    let weight_u32 = match weight.dtype()? {
        DType::Uint8 => {
            if w_shape[1] <= 0 || w_shape[1] % 8 != 0 {
                return Err(Error::from_reason(format!(
                    "ModelOpt NVFP4 layer '{prefix}': Uint8 weight shape {:?} requires K/2 divisible by 8 (K % 16 == 0)",
                    w_shape.as_ref()
                )));
            }
            weight.view(DType::Uint32)?
        }
        DType::Uint32 => {
            if w_shape[1] <= 0 || w_shape[1] % 2 != 0 {
                return Err(Error::from_reason(format!(
                    "ModelOpt NVFP4 layer '{prefix}': Uint32 weight shape {:?} requires K/8 divisible by 2 (K % 16 == 0)",
                    w_shape.as_ref()
                )));
            }
            weight.clone()
        }
        other => {
            return Err(Error::from_reason(format!(
                "ModelOpt NVFP4 layer '{prefix}': '{weight_key}' must be Uint8 or Uint32, got {other:?}"
            )));
        }
    };
    let u32_shape = weight_u32.shape()?;
    if s_shape[0] != u32_shape[0] || s_shape[1] * 2 != u32_shape[1] {
        return Err(Error::from_reason(format!(
            "ModelOpt NVFP4 layer '{prefix}': weight_scale shape {:?} does not match packed Uint32 weight shape {:?} (expected [{}, {}])",
            s_shape.as_ref(),
            u32_shape.as_ref(),
            u32_shape[0],
            u32_shape[1] / 2
        )));
    }
    let s2 = params.get(&scale2_key).ok_or_else(|| {
        Error::from_reason(format!(
            "ModelOpt NVFP4 layer '{prefix}': '{scale_key}' present without required '{scale2_key}'"
        ))
    })?;
    let s2_dtype = s2.dtype()?;
    if !matches!(s2_dtype, DType::Float32 | DType::Float16 | DType::BFloat16) {
        return Err(Error::from_reason(format!(
            "ModelOpt NVFP4 layer '{prefix}': '{scale2_key}' must be a floating-point scalar, got {s2_dtype:?}"
        )));
    }
    let (outer_scale, val) = normalize_scalar_outer_scale_with_value(s2, &scale2_key)?;
    if !val.is_finite() || val <= 0.0 {
        return Err(Error::from_reason(format!(
            "ModelOpt NVFP4 layer '{prefix}': '{scale2_key}' must be finite and strictly positive (> 0), got {val}"
        )));
    }
    Ok(Some((weight_u32, scales.clone(), outer_scale, val)))
}

/// Build a ModelOpt NVFP4 [`QuantizedLinear`] from `{prefix}.weight`
/// (`Uint8 [N, K/2]` or `Uint32 [N, K/8]`), `{prefix}.weight_scale`
/// (`Uint8`/F8E4M3 `[N, K/16]`), required `{prefix}.weight_scale_2` (finite,
/// strictly positive floating scalar outer scale, NO `/ 2688.0`), and optional
/// `{prefix}.bias`.
///
/// Returns `Ok(None)` when neither `.weight_scale` nor `.weight_scale_2` is
/// present under `prefix`. Fails loud on partial or malformed groups.
pub fn build_modelopt_nvfp4_linear(
    params: &HashMap<String, MxArray>,
    prefix: &str,
) -> Result<Option<QuantizedLinear>> {
    let Some((weight_u32, scales, outer_scale, outer_val)) =
        resolve_modelopt_nvfp4_tensors(params, prefix)?
    else {
        return Ok(None);
    };
    let bias = params.get(&format!("{prefix}.bias")).cloned();
    let ql = QuantizedLinear::new(
        weight_u32,
        scales,
        None,
        bias,
        NVFP4_GROUP_SIZE,
        NVFP4_BITS,
        "nvfp4".to_string(),
    )
    .with_outer_scale_with_value(outer_scale, outer_val);
    Ok(Some(ql))
}

/// Load a ModelOpt NVFP4 [`Embedding`] from `{prefix}.weight` (`Uint8 [V, H/2]`
/// or `Uint32 [V, H/8]`), `{prefix}.weight_scale` (`Uint8`/F8E4M3 `[V, H/16]`),
/// and required `{prefix}.weight_scale_2` (finite, strictly positive floating
/// scalar outer scale), setting packed output dtype to `target_dtype` (e.g.
/// `DType::BFloat16`).
///
/// Returns `Ok(true)` if loaded, `Ok(false)` if neither `.weight_scale` nor
/// `.weight_scale_2` is present under `prefix`, or `Err` on a partial/malformed
/// group.
pub fn load_modelopt_nvfp4_embedding(
    embedding: &mut Embedding,
    params: &HashMap<String, MxArray>,
    prefix: &str,
    target_dtype: DType,
) -> Result<bool> {
    let Some((weight_u32, scales, outer_scale, _outer_val)) =
        resolve_modelopt_nvfp4_tensors(params, prefix)?
    else {
        return Ok(false);
    };
    embedding.load_quantized_packed(
        &weight_u32,
        &scales,
        None,
        NVFP4_GROUP_SIZE,
        NVFP4_BITS,
        "nvfp4",
    )?;
    embedding.set_packed_output_dtype(target_dtype);
    embedding.set_outer_scale(outer_scale)?;
    Ok(true)
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub mod test_hooks {
    use super::*;

    pub const SYM8_GROUP_SIZE_SENTINEL: i32 = super::SYM8_GROUP_SIZE_SENTINEL;

    pub fn mode_to_str(mode: PerLayerMode) -> &'static str {
        super::mode_to_str(mode)
    }

    pub fn parse_bits(value: &Value, mode: Option<PerLayerMode>, context: &str) -> Result<i32> {
        super::parse_bits(value, mode, context)
    }

    pub fn build_qsl(
        params: &HashMap<String, MxArray>,
        prefix: &str,
        plq: PerLayerQuant,
        spec: QslBuildSpec<'_>,
    ) -> Result<Option<QuantizedSwitchLinear>> {
        super::build_qsl(params, prefix, plq, spec)
    }

    pub fn load_embedding_quantized_or_bf16(
        embedding: &mut Embedding,
        params: &HashMap<String, MxArray>,
        base: &str,
        per_layer_quant: &HashMap<String, PerLayerQuant>,
        default_plq: PerLayerQuant,
        family: &str,
    ) -> Result<()> {
        super::load_embedding_quantized_or_bf16(
            embedding,
            params,
            base,
            per_layer_quant,
            default_plq,
            family,
        )
    }

    pub fn compute_moe_gate_default(default_mode: PerLayerMode) -> PerLayerQuant {
        super::compute_moe_gate_default(default_mode)
    }

    pub fn load_linear_proj_quantized_or_bf16(
        proj: &mut LinearProj,
        params: &HashMap<String, MxArray>,
        base: &str,
        per_layer_quant: &HashMap<String, PerLayerQuant>,
        default_plq: PerLayerQuant,
        family: &str,
    ) -> Result<()> {
        super::load_linear_proj_quantized_or_bf16(
            proj,
            params,
            base,
            per_layer_quant,
            default_plq,
            family,
        )
    }
}
