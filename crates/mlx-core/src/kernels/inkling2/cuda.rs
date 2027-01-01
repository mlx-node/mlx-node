//! Safe Rust facades for Inkling-2-Mini CUDA primitives
//! (`crates/mlx-sys/src/cuda/inkling2/{ops,sdpa,moe}.cpp`).
//!
//! All functions dispatch only when `active_backend() == ActiveBackend::CudaGpu`
//! (and return `Ok(None)` cleanly off CUDA or on off-contract shapes/dtypes so
//! callers can fall back without panicking).

use mlx_sys as sys;
use napi::bindgen_prelude::*;

use crate::accelerator::{cuda_ops_available, cuda_sym8_available};
use crate::array::MxArray;

/// Whether Inkling-2-Mini CUDA primitives can run on the active device.
#[inline]
pub fn available() -> bool {
    cuda_ops_available()
}

/// Whether Ampere+ (SM >= 8.0) Inkling-2-Mini Tensor Core primitives
/// (`lm_head_softcap_cuda`, `sdpa_*_cuda`, `moe_forward_cuda`) are available.
#[inline]
pub fn sm80_available() -> bool {
    cuda_sym8_available()
}

/// Quantization mode for Inkling-2-Mini MoE expert weight banks.
///
/// Discriminants match the C++ ABI in `crates/mlx-sys/src/cuda/inkling2/moe.cpp`.
#[repr(i32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MoeQuantMode {
    /// NVFP4 (4-bit E2M1, group_size=16, uint8 FP8 E4M3FN scales, optional FP32 outer_scale).
    Nvfp4 = 0,
    /// Symmetric Q8_0 (8-bit XOR-0x80 signed, group_size=32, F16/BF16 scales, biases = None).
    SymQ8 = 1,
    /// Affine Q8_0 (8-bit unsigned, group_size=32, F16/BF16 scales + biases).
    AffineQ8 = 2,
    /// RowMajor Q5_K (5-bit, group_size=32, QK=256 super-blocks; `gate_up` only).
    Q5K = 3,
    /// MXFP8 (8-bit FP8 E4M3FN, group_size=32, uint8 UE8M0 scales).
    Mxfp8 = 4,
}

/// Output mode for [`lm_head_softcap_cuda`].
///
/// Discriminants match the C++ ABI in `crates/mlx-sys/src/cuda/inkling2/ops.cpp`.
#[repr(i32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LmHeadOutMode {
    /// Full `[M, unpadded_vocab]` FP32 logits (with softcap if `softcap > 0`).
    LogitsF32 = 0,
    /// Zero-logit-DRAM greedy argmax `[M]` Int32 (with softcap if `softcap > 0`).
    GreedyArgmax = 1,
    /// Full `[M, unpadded_vocab]` BF16 logits (uncapped when `softcap <= 0`).
    LogitsBf16 = 2,
}

/// Parameters for [`kv_conv_prep_store_cuda`].
pub struct KvConvPrepParams<'a> {
    /// `[T, 3072]` BF16 raw query projection output (`24 * 128`).
    pub q_raw: &'a MxArray,
    /// `[T, 384]` BF16 raw relative-bias query output (`24 * 16`).
    pub r_raw: &'a MxArray,
    /// `[T, 1024]` BF16 raw key projection output (`8 * 128`).
    pub k_raw: &'a MxArray,
    /// `[T, 1024]` BF16 raw value projection output (`8 * 128`).
    pub v_raw: &'a MxArray,
    /// `[1, 24, 128]` (or flat size 3072) FP32 Q L2-clip scale.
    pub q_clip: &'a MxArray,
    /// `[1, 24, 16]` (or flat size 384) FP32 R L2-clip scale.
    pub rel_clip: &'a MxArray,
    /// `[1024, 4]` FP32 static K ShortConv weights (oldest-to-newest).
    pub k_conv_w: &'a MxArray,
    /// `[1024, 4]` FP32 static V ShortConv weights (oldest-to-newest).
    pub v_conv_w: &'a MxArray,
    /// Global-only `[T, 8, 4]` or `[T, 32]` BF16/FP32 dynamic K ShortConv taps (newest-to-oldest).
    pub dyn_k: Option<&'a MxArray>,
    /// Global-only `[T, 8, 4]` or `[T, 32]` BF16/FP32 dynamic V ShortConv taps (newest-to-oldest).
    pub dyn_v: Option<&'a MxArray>,
    /// `[3, 1024]` BF16 rolling pre-conv K history (oldest at row 0).
    pub k_hist_in: &'a MxArray,
    /// `[3, 1024]` BF16 rolling pre-conv V history (oldest at row 0).
    pub v_hist_in: &'a MxArray,
    /// `[1, 8, cap, 128]` BF16 or Int8 preallocated K cache (mutated in-place).
    pub kv_k_cache: &'a MxArray,
    /// `[1, 8, cap, 128]` BF16 or Int8 preallocated V cache (mutated in-place).
    pub kv_v_cache: &'a MxArray,
    /// INT8-only `[1, 8, cap, 1]` or `[1, 8, cap]` FP32 K scale cache (mutated in-place).
    pub kv_k_scales: Option<&'a MxArray>,
    /// INT8-only `[1, 8, cap, 1]` or `[1, 8, cap]` FP32 V scale cache (mutated in-place).
    pub kv_v_scales: Option<&'a MxArray>,
    /// Optional `[T, 4]` Int32 tree ShortConv tap indices (`< 0` reads `hist_in[3 + idx]`).
    pub conv_taps: Option<&'a MxArray>,
    /// Optional `[T]` Int32 tree depths (`pos = start_pos + depths[t]` for Global `tau(p)`).
    pub depths: Option<&'a MxArray>,
    /// Absolute sequence position of token `0` (or tree root).
    pub start_pos: i32,
    /// Starting physical slot index in the KV cache for token `0`.
    pub write_offset: i32,
    /// Circular ring capacity (`0` = linear flat cache, `> 0` = circular ring modulo `ring_cap`).
    pub ring_cap: i32,
    /// Whether this layer is Global (enables `tau(p)` scaling on Q and R).
    pub is_global: bool,
    /// Global log-length scaling floor `n_floor` (e.g. `8192.0`).
    pub log_n_floor: f32,
    /// Global log-length scaling alpha (e.g. `0.1`).
    pub log_alpha: f32,
    /// When `true`, emits updated `[3, 1024]` rolling histories in `k_hist` / `v_hist`.
    pub update_hist: bool,
}

/// Outputs of [`kv_conv_prep_store_cuda`].
pub struct KvConvPrepOutput {
    /// `[1, 24, T, 128]` BF16 clipped (+ Global `tau`-scaled) Q ready for SDPA.
    pub q: MxArray,
    /// `[T, 24, 16]` FP32 clipped (+ Global `tau`-scaled) R ready for SDPA.
    pub r: MxArray,
    /// Updated `[3, 1024]` BF16 K ShortConv history when `update_hist == true`.
    pub k_hist: Option<MxArray>,
    /// Updated `[3, 1024]` BF16 V ShortConv history when `update_hist == true`.
    pub v_hist: Option<MxArray>,
    /// Graph-dependency alias of mutated `kv_k_cache` (must be passed into downstream SDPA).
    pub kv_k_alias: MxArray,
    /// Graph-dependency alias of mutated `kv_v_cache` (must be passed into downstream SDPA).
    pub kv_v_alias: MxArray,
    /// Graph-dependency alias of mutated `kv_k_scales` (present for INT8 KV).
    pub ks_alias: Option<MxArray>,
    /// Graph-dependency alias of mutated `kv_v_scales` (present for INT8 KV).
    pub vs_alias: Option<MxArray>,
}

/// Outputs of [`sconv_k4_residual_cuda`].
pub struct SconvK4Output {
    /// `[T, C]` BF16 output (post-ShortConv + optional residual).
    pub y: MxArray,
    /// Updated `[3, C]` BF16 rolling history when `update_hist == true`.
    pub hist: Option<MxArray>,
}

/// Parameters for [`sdpa_few_cuda`] and [`sdpa_prefill_cuda`].
pub struct SdpaParams<'a> {
    /// `[B, Hq, T, 128]` BF16 queries (typically `B=1, Hq=24`).
    pub q: &'a MxArray,
    /// `[B*T, Hq, 16]` or `[B, T, Hq, 16]` FP32 relative-bias queries.
    pub r: &'a MxArray,
    /// `[B, Hkv, cap, 128]` BF16 or Int8 K cache.
    pub k_cache: &'a MxArray,
    /// `[B, Hkv, cap, 128]` BF16 or Int8 V cache.
    pub v_cache: &'a MxArray,
    /// INT8-only `[B, Hkv, cap, 1]` or `[B, Hkv, cap]` FP32 K scales.
    pub k_scales: Option<&'a MxArray>,
    /// INT8-only `[B, Hkv, cap, 1]` or `[B, Hkv, cap]` FP32 V scales.
    pub v_scales: Option<&'a MxArray>,
    /// `[rel_extent, 16]` FP32 row-contiguous relative bias table.
    pub rel_bias_w: &'a MxArray,
    /// `[B*T, Hq*128]`, `[B, T, Hq*128]`, `[T, Hq, 128]`, or `[B, T, Hq, 128]` BF16 gate.
    pub gate: &'a MxArray,
    /// `[B*T, Hq]` or `[B, T, Hq]` BF16 or FP32 per-token sink logits.
    pub sink: &'a MxArray,
    /// Speculative tree depths `[T]` Int32 (`sdpa_few_cuda` only).
    pub tree_depths: Option<&'a MxArray>,
    /// Speculative tree ancestor bitmasks `[T]` Uint32 (`sdpa_few_cuda` only).
    pub tree_mask: Option<&'a MxArray>,
    /// Absolute sequence position of token `0` (or tree root).
    pub start_pos: i32,
    /// Number of prior prefix tokens already in the cache before the current `T` tokens.
    pub cache_len: i32,
    /// Absolute sequence position of logical prefix token `0`.
    pub kv_start_pos: i32,
    /// Physical ring slot of logical prefix token `0` (ignored when `ring_cap == 0`).
    pub kv_phys_base: i32,
    /// Physical slot where the current `T` tokens were written.
    pub write_offset: i32,
    /// Circular ring capacity (`0` = linear flat cache, `> 0` = circular ring modulo `ring_cap`).
    pub ring_cap: i32,
    /// Whether sliding-window attention (`dist < sliding_window`) is active.
    pub is_local: bool,
    /// Sliding window size (e.g. `1024`).
    pub sliding_window: i32,
}

/// Parameters for [`moe_forward_cuda`].
pub struct MoeForwardParams<'a> {
    /// `[M, 2304]` (or `[..., 2304]`) BF16 normalized MLP input (`M in 1..=65535`).
    pub x: &'a MxArray,
    /// `[128, 2304]` FP32 row-major router weight.
    pub router_w: &'a MxArray,
    /// Optional `[128]` FP32 router selection bias (`e_score_correction_bias`).
    pub router_bias: Option<&'a MxArray>,
    /// `[128, 2304, ...]` Uint32 packed `gate_up_proj` expert weights.
    pub gu_w: &'a MxArray,
    /// `[128, 2304, ...]` `gate_up_proj` group scales.
    pub gu_scales: &'a MxArray,
    /// Optional `[128, 2304, ...]` `gate_up_proj` group biases (`AffineQ8` / `Q5K`).
    pub gu_biases: Option<&'a MxArray>,
    /// Optional `[128]` FP32 per-expert `gate_up_proj` outer scale (NVFP4).
    pub gu_outer_scale: Option<&'a MxArray>,
    /// Quantization format of `gate_up_proj`.
    pub gu_mode: MoeQuantMode,
    /// `true` for interleaved `(g0, u0, g1, u1, ...)` (HF/SafeTensors); `false` for split `[gate, up]` (GGUF).
    pub gu_interleaved: bool,
    /// `[128, 2304, ...]` Uint32 packed `down_proj` expert weights.
    pub dn_w: &'a MxArray,
    /// `[128, 2304, ...]` `down_proj` group scales.
    pub dn_scales: &'a MxArray,
    /// Optional `[128, 2304, ...]` `down_proj` group biases (`AffineQ8`).
    pub dn_biases: Option<&'a MxArray>,
    /// Optional `[128]` FP32 per-expert `down_proj` outer scale (folded into router gamma).
    pub dn_outer_scale: Option<&'a MxArray>,
    /// Quantization format of `down_proj` (`Q5K` is not supported for `down_proj`).
    pub dn_mode: MoeQuantMode,
    /// Router scaling multiplier (`8.0` for Inkling-2-Mini).
    pub route_scale: f32,
    /// Optional `[2304, 4]` FP32 static `ffn_post_conv` weights (fuses ShortConv into combine).
    pub post_conv_w: Option<&'a MxArray>,
    /// `[3, 2304]` BF16 rolling pre-conv history (required when `post_conv_w` is `Some`).
    pub hist_in: Option<&'a MxArray>,
    /// Optional `[M, 2304]` BF16 residual to add after `post_conv` (requires `post_conv_w` is `Some`).
    pub residual: Option<&'a MxArray>,
    /// Optional `[M, 4]` Int32 tree ShortConv tap indices (requires `post_conv_w` is `Some`).
    pub conv_taps: Option<&'a MxArray>,
    /// When `true` (and `post_conv_w` is `Some`), writes updated `[3, 2304]` history to `out.hist`.
    pub update_hist: bool,
    /// When `true`, emits the pre-conv combined `[M, 2304]` BF16 rows in `out.pre_conv` (for rollback tape).
    pub emit_pre_conv: bool,
}

/// Parameters for [`moe_forward_ragged_cuda`].
pub struct MoeForwardRaggedParams<'a> {
    /// `[M, 2304]` (or `[..., 2304]`) BF16 normalized MLP input (`M in 1..=65535`).
    pub x: &'a MxArray,
    /// `[128, 2304]` FP32 row-major router weight.
    pub router_w: &'a MxArray,
    /// Optional `[128]` FP32 router selection bias (`e_score_correction_bias`).
    pub router_bias: Option<&'a MxArray>,
    /// `[128, 2304, ...]` Uint32 packed `gate_up_proj` expert weights.
    pub gu_w: &'a MxArray,
    /// `[128, 2304, ...]` `gate_up_proj` group scales.
    pub gu_scales: &'a MxArray,
    /// Optional `[128, 2304, ...]` `gate_up_proj` group biases (`AffineQ8` / `Q5K`).
    pub gu_biases: Option<&'a MxArray>,
    /// Optional `[128]` FP32 per-expert `gate_up_proj` outer scale (NVFP4).
    pub gu_outer_scale: Option<&'a MxArray>,
    /// Quantization format of `gate_up_proj`.
    pub gu_mode: MoeQuantMode,
    /// `true` for interleaved `(g0, u0, g1, u1, ...)` (HF/SafeTensors); `false` for split `[gate, up]` (GGUF).
    pub gu_interleaved: bool,
    /// `[128, 2304, ...]` Uint32 packed `down_proj` expert weights.
    pub dn_w: &'a MxArray,
    /// `[128, 2304, ...]` `down_proj` group scales.
    pub dn_scales: &'a MxArray,
    /// Optional `[128, 2304, ...]` `down_proj` group biases (`AffineQ8`).
    pub dn_biases: Option<&'a MxArray>,
    /// Optional `[128]` FP32 per-expert `down_proj` outer scale (folded into router gamma).
    pub dn_outer_scale: Option<&'a MxArray>,
    /// Quantization format of `down_proj` (`Q5K` is not supported for `down_proj`).
    pub dn_mode: MoeQuantMode,
    /// Router scaling multiplier (`8.0` for Inkling-2-Mini).
    pub route_scale: f32,
    /// Optional `[2304, 4]` FP32 static `ffn_post_conv` weights (fuses ShortConv into combine).
    pub post_conv_w: Option<&'a MxArray>,
    /// Rolling pre-conv histories: `num_seqs` `[3, 2304]` BF16 arrays when `!packed_hist`, or 1
    /// `[num_seqs, 3, 2304]` BF16 array when `packed_hist` (required when `post_conv_w` is `Some`).
    pub post_conv_hists: &'a [&'a MxArray],
    /// Number of packed sequences (`1..=4` when fused ragged/tree post-conv is active).
    pub num_seqs: u32,
    /// `true` if `post_conv_hists` contains a single `[num_seqs, 3, 2304]` stacked tensor.
    pub packed_hist: bool,
    /// Optional `[num_seqs + 1]` Int32 cumulative sequence lengths (required when `num_seqs > 1`).
    pub cu_seqlens: Option<&'a MxArray>,
    /// Optional `[M, 2]` Uint32 verify-tree metadata (`tree_rows`) for fused tree post-conv.
    pub tree_rows: Option<&'a MxArray>,
    /// Optional `[M, 2304]` BF16 residual to add after `post_conv` (requires `post_conv_w` is `Some`).
    pub residual: Option<&'a MxArray>,
    /// Optional `[M, 4]` Int32 tree ShortConv tap indices (requires `post_conv_w` is `Some`).
    pub conv_taps: Option<&'a MxArray>,
    /// When `true` (and `post_conv_w` is `Some`), writes updated history to `out.hist`.
    pub update_hist: bool,
    /// When `true`, emits the pre-conv combined `[M, 2304]` BF16 rows in `out.pre_conv` (for rollback tape).
    pub emit_pre_conv: bool,
}

/// Outputs of [`moe_forward_cuda`] and [`moe_forward_ragged_cuda`].
pub struct MoeForwardOutput {
    /// `[M, 2304]` (same shape as `x`) BF16 MoE output (after optional `post_conv` + `residual`).
    pub y: MxArray,
    /// Updated `[3, 2304]` BF16 history (present iff `post_conv_w.is_some() && update_hist`).
    pub hist: Option<MxArray>,
    /// Pre-conv `[M, 2304]` BF16 combined MoE rows (present iff `emit_pre_conv`).
    pub pre_conv: Option<MxArray>,
}

#[inline]
unsafe fn delete_if_non_null(ptr: *mut sys::mlx_array) {
    if !ptr.is_null() {
        unsafe { sys::mlx_array_delete(ptr) };
    }
}

/// 1. Block AttnRes over `1..=8` `[T, D]` BF16/FP32 sources + optional fused sublayer RMSNorm.
///
/// - When `norm_weights` is `None`: returns FP32 (`[T, D]` if `Q == 1 && squeeze_q1`, else `[Q, T, D]`).
/// - When `norm_weights` is `Some`: returns BF16 (`[T, D]` if `Q == 1 && squeeze_q1`, else `[Q, T, D]`).
#[inline]
pub fn block_attn_res_norm_cuda(
    sources: &[&MxArray],
    queries: &MxArray,
    norm_weights: Option<&MxArray>,
    eps: f32,
    squeeze_q1: bool,
) -> Result<Option<MxArray>> {
    if !available() || sources.is_empty() || sources.len() > 8 {
        return Ok(None);
    }
    let mut ptrs = [std::ptr::null_mut(); 8];
    for (slot, src) in ptrs.iter_mut().zip(sources.iter()) {
        *slot = src.as_raw_ptr();
    }
    let nw_ptr = norm_weights.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr);
    let handle = unsafe {
        sys::mlx_inkling2_block_attn_res_norm_cuda(
            ptrs.as_ptr(),
            sources.len(),
            queries.as_raw_ptr(),
            nw_ptr,
            eps,
            squeeze_q1,
        )
    };
    if handle.is_null() {
        Ok(None)
    } else {
        Ok(Some(MxArray::from_handle(
            handle,
            "inkling2_block_attn_res_norm_cuda",
        )?))
    }
}

/// 2. Fused rank-64 LoopController + sublayer RMSNorm (`g_count` in `{1, 3}`).
///
/// Returns BF16 `[T, D]` when `g_count == 1 && squeeze_g1`, else `[G, T, D]`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn loop_ctrl_norm_cuda(
    dest: &MxArray,
    msg: &MxArray,
    down_w: &MxArray,
    gain_forget_w: &MxArray,
    norm_w: &MxArray,
    eps: f32,
    g_count: i32,
    squeeze_g1: bool,
) -> Result<Option<MxArray>> {
    if !available() || (g_count != 1 && g_count != 3) {
        return Ok(None);
    }
    let handle = unsafe {
        sys::mlx_inkling2_loop_ctrl_norm_cuda(
            dest.as_raw_ptr(),
            msg.as_raw_ptr(),
            down_w.as_raw_ptr(),
            gain_forget_w.as_raw_ptr(),
            norm_w.as_raw_ptr(),
            eps,
            g_count,
            squeeze_g1,
        )
    };
    if handle.is_null() {
        Ok(None)
    } else {
        Ok(Some(MxArray::from_handle(
            handle,
            "inkling2_loop_ctrl_norm_cuda",
        )?))
    }
}

/// 2a. Prefill LoopController stage 1: fused weightless RMSNorm + concat
/// `[rms_norm(dest, eps), rms_norm(msg, eps)]` -> `[T, 2*D]` (`g_count == 1`) or
/// `[3, T, 2*D]` (`g_count == 3`) in BF16 (`out_is_bf16 == true`) or FP32.
#[inline]
pub fn loop_pair_rms_norm_cuda(
    dest: &MxArray,
    msg: &MxArray,
    g_count: i32,
    eps: f32,
    out_is_bf16: bool,
) -> Result<Option<MxArray>> {
    if !available() || (g_count != 1 && g_count != 3) {
        return Ok(None);
    }
    let handle = unsafe {
        sys::mlx_inkling2_loop_pair_rms_norm_cuda(
            dest.as_raw_ptr(),
            msg.as_raw_ptr(),
            g_count,
            eps,
            i32::from(out_is_bf16),
        )
    };
    if handle.is_null() {
        Ok(None)
    } else {
        Ok(Some(MxArray::from_handle(
            handle,
            "inkling2_loop_pair_rms_norm_cuda",
        )?))
    }
}

/// 2b. Prefill LoopController stage 3: fused `(1 - tanh(forget)) * dest + tanh(gain) * msg`
/// + sublayer RMSNorm -> `[T, D]` (`g_count == 1`) or `[3, T, D]` (`g_count == 3`) BF16.
#[inline]
pub fn loop_blend_rms_norm_cuda(
    dest: &MxArray,
    msg: &MxArray,
    gf: &MxArray,
    norm_w: &MxArray,
    g_count: i32,
    eps: f32,
) -> Result<Option<MxArray>> {
    if !available() || (g_count != 1 && g_count != 3) {
        return Ok(None);
    }
    let handle = unsafe {
        sys::mlx_inkling2_loop_blend_rms_norm_cuda(
            dest.as_raw_ptr(),
            msg.as_raw_ptr(),
            gf.as_raw_ptr(),
            norm_w.as_raw_ptr(),
            g_count,
            eps,
        )
    };
    if handle.is_null() {
        Ok(None)
    } else {
        Ok(Some(MxArray::from_handle(
            handle,
            "inkling2_loop_blend_rms_norm_cuda",
        )?))
    }
}

/// 2c. Prefill LoopController fused stage 2b+3: Tensor Core `h @ gf_w.T` +
/// `(1 - tanh(forget)) * dest + tanh(gain) * msg` + sublayer RMSNorm ->
/// `[T, D]` (`g_count == 1`) or `[3, T, D]` (`g_count == 3`) BF16.
///
/// Eliminates the `[G, T, 2*D]` `gf` DRAM intermediate and second cuBLAS call
/// when `gf_w` is BF16 and `D <= 2304` on SM >= 8.0; returns `Ok(None)` off CUDA
/// or when C++ declines (e.g. FP32 `gf_w` or `D > 2304`).
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn loop_up_blend_rms_norm_cuda(
    dest: &MxArray,
    msg: &MxArray,
    h: &MxArray,
    gf_w: &MxArray,
    norm_w: &MxArray,
    g_count: i32,
    eps: f32,
) -> Result<Option<MxArray>> {
    if !available() || !sm80_available() || (g_count != 1 && g_count != 3) {
        return Ok(None);
    }
    let handle = unsafe {
        sys::mlx_inkling2_loop_up_blend_rms_norm_cuda(
            dest.as_raw_ptr(),
            msg.as_raw_ptr(),
            h.as_raw_ptr(),
            gf_w.as_raw_ptr(),
            norm_w.as_raw_ptr(),
            g_count,
            eps,
        )
    };
    if handle.is_null() {
        Ok(None)
    } else {
        Ok(Some(MxArray::from_handle(
            handle,
            "inkling2_loop_up_blend_rms_norm_cuda",
        )?))
    }
}

/// 3. Fused Q/R L2-clip + K/V ShortConv + K L2-clip + V RMSNorm + Global `tau(p)`
///    + in-place BF16/INT8 KV cache store (linear flat or circular ring, linear or tree).
pub fn kv_conv_prep_store_cuda(params: &KvConvPrepParams<'_>) -> Result<Option<KvConvPrepOutput>> {
    if !available() {
        return Ok(None);
    }
    let is_dyn = params.dyn_k.is_some() || params.dyn_v.is_some();
    if is_dyn && (params.dyn_k.is_none() || params.dyn_v.is_none()) {
        return Ok(None);
    }
    let is_int8 = params.kv_k_scales.is_some() || params.kv_v_scales.is_some();
    if is_int8 && (params.kv_k_scales.is_none() || params.kv_v_scales.is_none()) {
        return Ok(None);
    }

    let dyn_k_ptr = params
        .dyn_k
        .map_or(std::ptr::null_mut(), MxArray::as_raw_ptr);
    let dyn_v_ptr = params
        .dyn_v
        .map_or(std::ptr::null_mut(), MxArray::as_raw_ptr);
    let ks_ptr = params
        .kv_k_scales
        .map_or(std::ptr::null_mut(), MxArray::as_raw_ptr);
    let vs_ptr = params
        .kv_v_scales
        .map_or(std::ptr::null_mut(), MxArray::as_raw_ptr);
    let taps_ptr = params
        .conv_taps
        .map_or(std::ptr::null_mut(), MxArray::as_raw_ptr);
    let depths_ptr = params
        .depths
        .map_or(std::ptr::null_mut(), MxArray::as_raw_ptr);

    let mut out_q = std::ptr::null_mut();
    let mut out_r = std::ptr::null_mut();
    let mut out_k_hist = std::ptr::null_mut();
    let mut out_v_hist = std::ptr::null_mut();
    let mut out_kv_k = std::ptr::null_mut();
    let mut out_kv_v = std::ptr::null_mut();
    let mut out_ks = std::ptr::null_mut();
    let mut out_vs = std::ptr::null_mut();

    let ok = unsafe {
        sys::mlx_inkling2_kv_conv_prep_store_cuda(
            params.q_raw.as_raw_ptr(),
            params.r_raw.as_raw_ptr(),
            params.k_raw.as_raw_ptr(),
            params.v_raw.as_raw_ptr(),
            params.q_clip.as_raw_ptr(),
            params.rel_clip.as_raw_ptr(),
            params.k_conv_w.as_raw_ptr(),
            params.v_conv_w.as_raw_ptr(),
            dyn_k_ptr,
            dyn_v_ptr,
            params.k_hist_in.as_raw_ptr(),
            params.v_hist_in.as_raw_ptr(),
            params.kv_k_cache.as_raw_ptr(),
            params.kv_v_cache.as_raw_ptr(),
            ks_ptr,
            vs_ptr,
            taps_ptr,
            depths_ptr,
            params.start_pos,
            params.write_offset,
            params.ring_cap,
            params.is_global,
            params.log_n_floor,
            params.log_alpha,
            params.update_hist,
            &mut out_q,
            &mut out_r,
            if params.update_hist {
                &mut out_k_hist
            } else {
                std::ptr::null_mut()
            },
            if params.update_hist {
                &mut out_v_hist
            } else {
                std::ptr::null_mut()
            },
            &mut out_kv_k,
            &mut out_kv_v,
            if is_int8 {
                &mut out_ks
            } else {
                std::ptr::null_mut()
            },
            if is_int8 {
                &mut out_vs
            } else {
                std::ptr::null_mut()
            },
        )
    };

    if !ok
        || out_q.is_null()
        || out_r.is_null()
        || out_kv_k.is_null()
        || out_kv_v.is_null()
        || (params.update_hist && (out_k_hist.is_null() || out_v_hist.is_null()))
        || (is_int8 && (out_ks.is_null() || out_vs.is_null()))
    {
        unsafe {
            delete_if_non_null(out_q);
            delete_if_non_null(out_r);
            delete_if_non_null(out_k_hist);
            delete_if_non_null(out_v_hist);
            delete_if_non_null(out_kv_k);
            delete_if_non_null(out_kv_v);
            delete_if_non_null(out_ks);
            delete_if_non_null(out_vs);
        }
        return Ok(None);
    }

    Ok(Some(KvConvPrepOutput {
        q: MxArray::from_handle(out_q, "inkling2_kv_conv_prep_store:q")?,
        r: MxArray::from_handle(out_r, "inkling2_kv_conv_prep_store:r")?,
        k_hist: if params.update_hist {
            Some(MxArray::from_handle(
                out_k_hist,
                "inkling2_kv_conv_prep_store:k_hist",
            )?)
        } else {
            None
        },
        v_hist: if params.update_hist {
            Some(MxArray::from_handle(
                out_v_hist,
                "inkling2_kv_conv_prep_store:v_hist",
            )?)
        } else {
            None
        },
        kv_k_alias: MxArray::from_handle(out_kv_k, "inkling2_kv_conv_prep_store:kv_k")?,
        kv_v_alias: MxArray::from_handle(out_kv_v, "inkling2_kv_conv_prep_store:kv_v")?,
        ks_alias: if is_int8 {
            Some(MxArray::from_handle(
                out_ks,
                "inkling2_kv_conv_prep_store:ks",
            )?)
        } else {
            None
        },
        vs_alias: if is_int8 {
            Some(MxArray::from_handle(
                out_vs,
                "inkling2_kv_conv_prep_store:vs",
            )?)
        } else {
            None
        },
    }))
}

/// 4. Static ShortConv `k=4` + optional FP32/BF16 residual add (linear or tree `conv_taps`).
#[inline]
pub fn sconv_k4_residual_cuda(
    x: &MxArray,
    weight: &MxArray,
    hist_in: &MxArray,
    residual: Option<&MxArray>,
    conv_taps: Option<&MxArray>,
    update_hist: bool,
) -> Result<Option<SconvK4Output>> {
    if !available() {
        return Ok(None);
    }
    let res_ptr = residual.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr);
    let taps_ptr = conv_taps.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr);
    let mut out_y = std::ptr::null_mut();
    let mut out_hist = std::ptr::null_mut();
    let ok = unsafe {
        sys::mlx_inkling2_sconv_k4_residual_cuda(
            x.as_raw_ptr(),
            weight.as_raw_ptr(),
            hist_in.as_raw_ptr(),
            res_ptr,
            taps_ptr,
            update_hist,
            &mut out_y,
            if update_hist {
                &mut out_hist
            } else {
                std::ptr::null_mut()
            },
        )
    };
    if !ok || out_y.is_null() || (update_hist && out_hist.is_null()) {
        unsafe {
            delete_if_non_null(out_y);
            delete_if_non_null(out_hist);
        }
        return Ok(None);
    }
    Ok(Some(SconvK4Output {
        y: MxArray::from_handle(out_y, "inkling2_sconv_k4_residual:y")?,
        hist: if update_hist {
            Some(MxArray::from_handle(
                out_hist,
                "inkling2_sconv_k4_residual:hist",
            )?)
        } else {
            None
        },
    }))
}

/// 5. Fused SymQ8 / AffineQ8 / BF16 LM Head + Softcap (+ zero-DRAM greedy argmax).
///
/// - SymQ8: `scales = Some(...)`, `biases = None`
/// - AffineQ8: `scales = Some(...)`, `biases = Some(...)`
/// - Dense BF16: `scales = None`, `biases = None`
#[inline]
pub fn lm_head_softcap_cuda(
    x: &MxArray,
    w: &MxArray,
    scales: Option<&MxArray>,
    biases: Option<&MxArray>,
    unpadded_vocab: i32,
    softcap: f32,
    out_mode: LmHeadOutMode,
) -> Result<Option<MxArray>> {
    if !sm80_available() {
        return Ok(None);
    }
    if scales.is_none() && biases.is_some() {
        return Ok(None);
    }
    let scales_ptr = scales.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr);
    let biases_ptr = biases.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr);
    let handle = unsafe {
        sys::mlx_inkling2_lm_head_softcap_cuda(
            x.as_raw_ptr(),
            w.as_raw_ptr(),
            scales_ptr,
            biases_ptr,
            unpadded_vocab,
            softcap,
            out_mode as i32,
        )
    };
    if handle.is_null() {
        Ok(None)
    } else {
        Ok(Some(MxArray::from_handle(
            handle,
            "inkling2_lm_head_softcap_cuda",
        )?))
    }
}

/// 6. Inkling-2-Mini Decode / Speculative Verify Split-K Tensor Core SDPA (`T in 1..=16`).
#[inline]
pub fn sdpa_few_cuda(params: &SdpaParams<'_>) -> Result<Option<MxArray>> {
    if !sm80_available() {
        return Ok(None);
    }
    if params.k_scales.is_some() != params.v_scales.is_some()
        || params.tree_depths.is_some() != params.tree_mask.is_some()
    {
        return Ok(None);
    }
    let ks_ptr = params
        .k_scales
        .map_or(std::ptr::null_mut(), MxArray::as_raw_ptr);
    let vs_ptr = params
        .v_scales
        .map_or(std::ptr::null_mut(), MxArray::as_raw_ptr);
    let td_ptr = params
        .tree_depths
        .map_or(std::ptr::null_mut(), MxArray::as_raw_ptr);
    let tm_ptr = params
        .tree_mask
        .map_or(std::ptr::null_mut(), MxArray::as_raw_ptr);
    let handle = unsafe {
        sys::mlx_inkling2_sdpa_few_cuda(
            params.q.as_raw_ptr(),
            params.r.as_raw_ptr(),
            params.k_cache.as_raw_ptr(),
            params.v_cache.as_raw_ptr(),
            ks_ptr,
            vs_ptr,
            params.rel_bias_w.as_raw_ptr(),
            params.gate.as_raw_ptr(),
            params.sink.as_raw_ptr(),
            td_ptr,
            tm_ptr,
            params.start_pos,
            params.cache_len,
            params.kv_start_pos,
            params.kv_phys_base,
            params.write_offset,
            params.ring_cap,
            params.is_local,
            params.sliding_window,
        )
    };
    if handle.is_null() {
        Ok(None)
    } else {
        Ok(Some(MxArray::from_handle(
            handle,
            "inkling2_sdpa_few_cuda",
        )?))
    }
}

/// 7. Inkling-2-Mini FlashAttention Prefill Tensor Core SDPA (`T >= 1`, linear causal/SWA).
///
/// Declines cleanly with `Ok(None)` if tree mask/depths are supplied (use [`sdpa_few_cuda`]
/// for tree verification).
#[inline]
pub fn sdpa_prefill_cuda(params: &SdpaParams<'_>) -> Result<Option<MxArray>> {
    if !sm80_available() {
        return Ok(None);
    }
    if params.k_scales.is_some() != params.v_scales.is_some()
        || params.tree_depths.is_some()
        || params.tree_mask.is_some()
    {
        return Ok(None);
    }
    let ks_ptr = params
        .k_scales
        .map_or(std::ptr::null_mut(), MxArray::as_raw_ptr);
    let vs_ptr = params
        .v_scales
        .map_or(std::ptr::null_mut(), MxArray::as_raw_ptr);
    let handle = unsafe {
        sys::mlx_inkling2_sdpa_prefill_cuda(
            params.q.as_raw_ptr(),
            params.r.as_raw_ptr(),
            params.k_cache.as_raw_ptr(),
            params.v_cache.as_raw_ptr(),
            ks_ptr,
            vs_ptr,
            params.rel_bias_w.as_raw_ptr(),
            params.gate.as_raw_ptr(),
            params.sink.as_raw_ptr(),
            params.start_pos,
            params.cache_len,
            params.kv_start_pos,
            params.kv_phys_base,
            params.write_offset,
            params.ring_cap,
            params.is_local,
            params.sliding_window,
        )
    };
    if handle.is_null() {
        Ok(None)
    } else {
        Ok(Some(MxArray::from_handle(
            handle,
            "inkling2_sdpa_prefill_cuda",
        )?))
    }
}

/// 8. Inkling-2-Mini Fused MoE (`E=128, top_k=8, H=2304, I=1152`): router + top-8 +
///    grouped `gate_up` + SiTU(4, 25) + grouped `down` + combine + optional fused
///    post ShortConv `k=4` (linear or tree) + residual + rollback pre-conv tape.
pub fn moe_forward_cuda(params: &MoeForwardParams<'_>) -> Result<Option<MoeForwardOutput>> {
    if !sm80_available() {
        return Ok(None);
    }
    if params.dn_mode == MoeQuantMode::Q5K {
        return Ok(None);
    }
    // Prevent silent drop of `residual` or `conv_taps` when `post_conv_w` is absent.
    if params.post_conv_w.is_none()
        && (params.hist_in.is_some()
            || params.residual.is_some()
            || params.conv_taps.is_some()
            || params.update_hist)
    {
        return Ok(None);
    }
    if params.post_conv_w.is_some() && params.hist_in.is_none() {
        return Ok(None);
    }

    let router_bias_ptr = params
        .router_bias
        .map_or(std::ptr::null_mut(), MxArray::as_raw_ptr);
    let gu_biases_ptr = params
        .gu_biases
        .map_or(std::ptr::null_mut(), MxArray::as_raw_ptr);
    let gu_outer_ptr = params
        .gu_outer_scale
        .map_or(std::ptr::null_mut(), MxArray::as_raw_ptr);
    let dn_biases_ptr = params
        .dn_biases
        .map_or(std::ptr::null_mut(), MxArray::as_raw_ptr);
    let dn_outer_ptr = params
        .dn_outer_scale
        .map_or(std::ptr::null_mut(), MxArray::as_raw_ptr);
    let post_conv_ptr = params
        .post_conv_w
        .map_or(std::ptr::null_mut(), MxArray::as_raw_ptr);
    let hist_in_ptr = params
        .hist_in
        .map_or(std::ptr::null_mut(), MxArray::as_raw_ptr);
    let residual_ptr = params
        .residual
        .map_or(std::ptr::null_mut(), MxArray::as_raw_ptr);
    let taps_ptr = params
        .conv_taps
        .map_or(std::ptr::null_mut(), MxArray::as_raw_ptr);

    let want_hist = params.post_conv_w.is_some() && params.update_hist;
    let mut out_y = std::ptr::null_mut();
    let mut out_hist = std::ptr::null_mut();
    let mut out_pre_conv = std::ptr::null_mut();

    let ok = unsafe {
        sys::mlx_inkling2_moe_forward_cuda(
            params.x.as_raw_ptr(),
            params.router_w.as_raw_ptr(),
            router_bias_ptr,
            params.gu_w.as_raw_ptr(),
            params.gu_scales.as_raw_ptr(),
            gu_biases_ptr,
            gu_outer_ptr,
            params.gu_mode as i32,
            params.gu_interleaved,
            params.dn_w.as_raw_ptr(),
            params.dn_scales.as_raw_ptr(),
            dn_biases_ptr,
            dn_outer_ptr,
            params.dn_mode as i32,
            params.route_scale,
            post_conv_ptr,
            hist_in_ptr,
            residual_ptr,
            taps_ptr,
            params.update_hist,
            params.emit_pre_conv,
            &mut out_y,
            if want_hist {
                &mut out_hist
            } else {
                std::ptr::null_mut()
            },
            if params.emit_pre_conv {
                &mut out_pre_conv
            } else {
                std::ptr::null_mut()
            },
        )
    };

    if !ok
        || out_y.is_null()
        || (want_hist && out_hist.is_null())
        || (params.emit_pre_conv && out_pre_conv.is_null())
    {
        unsafe {
            delete_if_non_null(out_y);
            delete_if_non_null(out_hist);
            delete_if_non_null(out_pre_conv);
        }
        return Ok(None);
    }

    Ok(Some(MoeForwardOutput {
        y: MxArray::from_handle(out_y, "inkling2_moe_forward_cuda:y")?,
        hist: if want_hist {
            Some(MxArray::from_handle(
                out_hist,
                "inkling2_moe_forward_cuda:hist",
            )?)
        } else {
            None
        },
        pre_conv: if params.emit_pre_conv {
            Some(MxArray::from_handle(
                out_pre_conv,
                "inkling2_moe_forward_cuda:pre_conv",
            )?)
        } else {
            None
        },
    }))
}

/// 8b. Inkling-2-Mini Ragged/Tree Fused MoE (`E=128, top_k=8, H=2304, I=1152`):
///     supports multi-sequence (`num_seqs in 1..=4`) and speculative verify trees (`tree_rows`)
///     with fused `ffn_post_conv` + residual + per-sequence history update + pre-conv tape.
pub fn moe_forward_ragged_cuda(
    params: &MoeForwardRaggedParams<'_>,
) -> Result<Option<MoeForwardOutput>> {
    if !sm80_available() {
        return Ok(None);
    }
    if params.dn_mode == MoeQuantMode::Q5K {
        return Ok(None);
    }
    // Prevent silent drop of `residual`, `tree_rows`, or `conv_taps` when `post_conv_w` is absent.
    if params.post_conv_w.is_none()
        && (!params.post_conv_hists.is_empty()
            || params.residual.is_some()
            || params.conv_taps.is_some()
            || params.tree_rows.is_some()
            || params.update_hist)
    {
        return Ok(None);
    }
    if params.post_conv_w.is_some() {
        let expected_h = if params.packed_hist {
            1usize
        } else {
            params.num_seqs as usize
        };
        if params.num_seqs == 0
            || params.post_conv_hists.len() != expected_h
            || (params.num_seqs > 1 && params.cu_seqlens.is_none())
        {
            return Ok(None);
        }
    }

    let router_bias_ptr = params
        .router_bias
        .map_or(std::ptr::null_mut(), MxArray::as_raw_ptr);
    let gu_biases_ptr = params
        .gu_biases
        .map_or(std::ptr::null_mut(), MxArray::as_raw_ptr);
    let gu_outer_ptr = params
        .gu_outer_scale
        .map_or(std::ptr::null_mut(), MxArray::as_raw_ptr);
    let dn_biases_ptr = params
        .dn_biases
        .map_or(std::ptr::null_mut(), MxArray::as_raw_ptr);
    let dn_outer_ptr = params
        .dn_outer_scale
        .map_or(std::ptr::null_mut(), MxArray::as_raw_ptr);
    let post_conv_ptr = params
        .post_conv_w
        .map_or(std::ptr::null_mut(), MxArray::as_raw_ptr);
    let h_ptrs: Vec<*mut sys::mlx_array> = params
        .post_conv_hists
        .iter()
        .map(|h| h.as_raw_ptr())
        .collect();
    let h_ptrs_ptr = if h_ptrs.is_empty() {
        std::ptr::null()
    } else {
        h_ptrs.as_ptr()
    };
    let cu_seqlens_ptr = params
        .cu_seqlens
        .map_or(std::ptr::null_mut(), MxArray::as_raw_ptr);
    let tree_rows_ptr = params
        .tree_rows
        .map_or(std::ptr::null_mut(), MxArray::as_raw_ptr);
    let residual_ptr = params
        .residual
        .map_or(std::ptr::null_mut(), MxArray::as_raw_ptr);
    let taps_ptr = params
        .conv_taps
        .map_or(std::ptr::null_mut(), MxArray::as_raw_ptr);

    let want_hist = params.post_conv_w.is_some() && params.update_hist;
    let mut out_y = std::ptr::null_mut();
    let mut out_hist = std::ptr::null_mut();
    let mut out_pre_conv = std::ptr::null_mut();

    let ok = unsafe {
        sys::mlx_inkling2_moe_forward_ragged_cuda(
            params.x.as_raw_ptr(),
            params.router_w.as_raw_ptr(),
            router_bias_ptr,
            params.gu_w.as_raw_ptr(),
            params.gu_scales.as_raw_ptr(),
            gu_biases_ptr,
            gu_outer_ptr,
            params.gu_mode as i32,
            params.gu_interleaved,
            params.dn_w.as_raw_ptr(),
            params.dn_scales.as_raw_ptr(),
            dn_biases_ptr,
            dn_outer_ptr,
            params.dn_mode as i32,
            params.route_scale,
            post_conv_ptr,
            h_ptrs_ptr,
            params.num_seqs,
            params.packed_hist,
            cu_seqlens_ptr,
            tree_rows_ptr,
            residual_ptr,
            taps_ptr,
            params.update_hist,
            params.emit_pre_conv,
            &mut out_y,
            if want_hist {
                &mut out_hist
            } else {
                std::ptr::null_mut()
            },
            if params.emit_pre_conv {
                &mut out_pre_conv
            } else {
                std::ptr::null_mut()
            },
        )
    };

    if !ok
        || out_y.is_null()
        || (want_hist && out_hist.is_null())
        || (params.emit_pre_conv && out_pre_conv.is_null())
    {
        unsafe {
            delete_if_non_null(out_y);
            delete_if_non_null(out_hist);
            delete_if_non_null(out_pre_conv);
        }
        return Ok(None);
    }

    Ok(Some(MoeForwardOutput {
        y: MxArray::from_handle(out_y, "inkling2_moe_forward_ragged_cuda:y")?,
        hist: if want_hist {
            Some(MxArray::from_handle(
                out_hist,
                "inkling2_moe_forward_ragged_cuda:hist",
            )?)
        } else {
            None
        },
        pre_conv: if params.emit_pre_conv {
            Some(MxArray::from_handle(
                out_pre_conv,
                "inkling2_moe_forward_ragged_cuda:pre_conv",
            )?)
        } else {
            None
        },
    }))
}

/// 9. High-occupancy small-N BF16 projection (`N in 1..=128`, `M in 1..=32`, `K % 8 == 0`, `K >= 8`).
///
/// Replaces under-occupied 3-CTA `bf16_gemm_few` on `sink_proj [24, 2304]` and Global
/// `{k,v}_conv_proj [32, 2304]` with 1 CTA per output row, cache-streaming 128-bit weight
/// loads, and exact FP32 accumulation -> BF16.
#[inline]
pub fn small_bf16_proj_cuda(x: &MxArray, weight: &MxArray) -> Result<Option<MxArray>> {
    if !available() {
        return Ok(None);
    }
    let handle =
        unsafe { sys::mlx_inkling2_small_bf16_proj_cuda(x.as_raw_ptr(), weight.as_raw_ptr()) };
    if handle.is_null() {
        Ok(None)
    } else {
        Ok(Some(MxArray::from_handle(
            handle,
            "inkling2_small_bf16_proj_cuda",
        )?))
    }
}

/// 10. Batched ShortConv `k=4` rollback tape commit (up to `128` streams; 1 CUDA launch per `<= 96` streams).
///
/// Reads potentially strided `rows_in[s]` (`[T, C]` BF16) and `hists_in[s]` (`[3, C]` BF16)
/// directly and writes contiguous `[3, C]` BF16 rolling histories for every stream:
/// - Tree mode (`accepted_nodes = Some(idx)`): commits `[keep]` arbitrary Int32 node indices.
/// - Linear / contiguous mode (`accepted_nodes = None`): commits prefix `0..contiguous_keep`.
pub fn commit_short_conv_tapes_cuda(
    hists_in: &[&MxArray],
    rows_in: &[&MxArray],
    accepted_nodes: Option<&MxArray>,
    contiguous_keep: usize,
) -> Result<Option<Vec<MxArray>>> {
    let n = hists_in.len();
    if !available() || n == 0 || n != rows_in.len() || n > 128 {
        return Ok(None);
    }
    let keep_i32 = if accepted_nodes.is_some() {
        0
    } else {
        match i32::try_from(contiguous_keep) {
            Ok(v) => v,
            Err(_) => return Ok(None),
        }
    };
    let h_ptrs: Vec<*mut sys::mlx_array> = hists_in.iter().map(|a| a.as_raw_ptr()).collect();
    let r_ptrs: Vec<*mut sys::mlx_array> = rows_in.iter().map(|a| a.as_raw_ptr()).collect();
    let nodes_ptr = accepted_nodes.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr);
    let mut out_ptrs: Vec<*mut sys::mlx_array> = vec![std::ptr::null_mut(); n];

    let ok = unsafe {
        sys::mlx_inkling2_commit_short_conv_tapes_cuda(
            h_ptrs.as_ptr(),
            r_ptrs.as_ptr(),
            n,
            nodes_ptr,
            keep_i32,
            out_ptrs.as_mut_ptr(),
        )
    };
    if !ok || out_ptrs.iter().any(|p| p.is_null()) {
        for ptr in out_ptrs {
            unsafe { delete_if_non_null(ptr) };
        }
        return Ok(None);
    }

    let mut outs = Vec::with_capacity(n);
    for (idx, ptr) in out_ptrs.iter_mut().enumerate() {
        let handle = std::mem::replace(ptr, std::ptr::null_mut());
        match MxArray::from_handle(handle, "inkling2_commit_short_conv_tapes_cuda") {
            Ok(arr) => outs.push(arr),
            Err(err) => {
                for rem in &out_ptrs[idx + 1..] {
                    unsafe { delete_if_non_null(*rem) };
                }
                return Err(err);
            }
        }
    }
    Ok(Some(outs))
}

/// 11. Fused token embedding lookup + precise FP32 RMSNorm -> BF16.
///
/// Supports 1D `[T]` and 2D `[1, T]` Int32/Uint32 `token_ids` across:
/// - Dense BF16 (`scales = None`, `biases = None`)
/// - Symmetric Q8_0 (`bits = 8, group_size = 32`, `scales = Some(...)`, `biases = None`)
/// - Affine Q8_0 (`bits = 8, group_size = 32`, `scales = Some(...)`, `biases = Some(...)`)
#[inline]
pub fn embed_rmsnorm_cuda(
    token_ids: &MxArray,
    weight: &MxArray,
    scales: Option<&MxArray>,
    biases: Option<&MxArray>,
    norm_weight: &MxArray,
    eps: f32,
) -> Result<Option<MxArray>> {
    if !available() || (scales.is_none() && biases.is_some()) {
        return Ok(None);
    }
    let scales_ptr = scales.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr);
    let biases_ptr = biases.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr);
    let handle = unsafe {
        sys::mlx_inkling2_embed_rmsnorm_cuda(
            token_ids.as_raw_ptr(),
            weight.as_raw_ptr(),
            scales_ptr,
            biases_ptr,
            norm_weight.as_raw_ptr(),
            eps,
        )
    };
    if handle.is_null() {
        Ok(None)
    } else {
        Ok(Some(MxArray::from_handle(
            handle,
            "inkling2_embed_rmsnorm_cuda",
        )?))
    }
}

/// 12. Batched race-free in-place KV cache compaction across up to `192` non-overlapping caches
///     (1 CUDA launch per `<= 96` caches; supports mixed BF16/F16/INT8/F32 and 4D `[1, H_kv, cap, D]`
///     or 3D `[1, H_kv, cap]` scale caches sharing `H_kv`).
///
/// Returns `caches.len()` graph-dependency aliases that share each input cache's GPU buffer and
/// must be propagated back into the cache state so downstream reads and `eval_boundary()` observe
/// the compacted rows.
pub fn compact_kv_batch_cuda(
    caches: &[&MxArray],
    write_offsets: &[i32],
    accepted_nodes: &MxArray,
) -> Result<Option<Vec<MxArray>>> {
    let n = caches.len();
    if !available() || n == 0 || n != write_offsets.len() || n > 192 {
        return Ok(None);
    }
    let cache_ptrs: Vec<*mut sys::mlx_array> = caches.iter().map(|c| c.as_raw_ptr()).collect();
    let mut out_ptrs: Vec<*mut sys::mlx_array> = vec![std::ptr::null_mut(); n];
    let ok = unsafe {
        sys::mlx_inkling2_compact_kv_batch_cuda(
            cache_ptrs.as_ptr(),
            n,
            write_offsets.as_ptr(),
            accepted_nodes.as_raw_ptr(),
            out_ptrs.as_mut_ptr(),
        )
    };
    if !ok || out_ptrs.iter().any(|p| p.is_null()) {
        for ptr in out_ptrs {
            unsafe { delete_if_non_null(ptr) };
        }
        return Ok(None);
    }
    let mut outs = Vec::with_capacity(n);
    for (idx, ptr) in out_ptrs.iter_mut().enumerate() {
        let handle = std::mem::replace(ptr, std::ptr::null_mut());
        match MxArray::from_handle(handle, "inkling2_compact_kv_batch_cuda") {
            Ok(arr) => outs.push(arr),
            Err(err) => {
                for rem in &out_ptrs[idx + 1..] {
                    unsafe { delete_if_non_null(*rem) };
                }
                return Err(err);
            }
        }
    }
    Ok(Some(outs))
}
