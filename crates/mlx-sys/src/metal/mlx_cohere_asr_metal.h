#pragma once

#include "mlx/array.h"

#include <cstdint>
#include <optional>
#include <tuple>
#include <utility>
#include <vector>

struct mlx_array;

// Bidirectional Steel / Steel-NAX FlashAttention for head_dim = 160 on Metal.
//
// Inputs:
//   q: [B, H, qL, 160]
//   k: [B, kvH, kL, 160]  (H % kvH == 0)
//   v: [B, kvH, kL, 160]
//   dtype in {bfloat16, float16, float32}
//
// Output:
//   emit_btd_output == true  -> contiguous [B, qL, H * 160]
//   emit_btd_output == false -> transposed-stride [B, H, qL, 160]
//
// Returns std::nullopt on non-Metal platforms, CPU streams, grad tracing, or
// unsupported shapes/dtypes.
std::optional<mlx::core::array> cohere_asr_sdpa_d160_metal(
    const mlx::core::array& q,
    const mlx::core::array& k,
    const mlx::core::array& v,
    float scale,
    bool emit_btd_output,
    bool force_non_nax = false);

// AOT register-cached residual add + optional bias + optional scale + RMSNorm.
// Emits (h_out, norm_out) with exact same shape/dtype as `x`.
// Supports arbitrary row counts (no 4096 cap) and any axis >= 1.
std::optional<std::pair<mlx::core::array, mlx::core::array>>
cohere_asr_add_scaled_bias_rmsnorm_metal(
    const mlx::core::array& x,
    const mlx::core::array& delta,
    const mlx::core::array* bias_opt,
    const mlx::core::array& w,
    float eps_f32,
    float res_scale);

// AOT vectorized stacked SwiGLU / PyTorch GLU + optional bias from [..., 2*I].
std::optional<mlx::core::array> cohere_asr_stacked_gate_bias_metal(
    const mlx::core::array& stacked,
    const mlx::core::array* bias_opt,
    bool is_swiglu);

// AOT fused GLU + K=9 pad=4 depthwise Conv1d + dw_bias + SiLU.
// Inputs:
//   pw1_out:      [B, T, 2*C] (C % 4 == 0)
//   pw1_bias_opt: optional [2*C]
//   dw_weight_kc: contiguous [9, C] (pre-transposed from [C, 9, 1])
//   dw_bias:      [C]
// Output: [B, T, C]
std::optional<mlx::core::array> cohere_asr_glu_dwconv1d_bias_silu_metal(
    const mlx::core::array& pw1_out,
    const mlx::core::array* pw1_bias_opt,
    const mlx::core::array& dw_weight_kc,
    const mlx::core::array& dw_bias);

// AOT standalone K=9 pad=4 depthwise Conv1d + dw_bias + SiLU.
// Inputs:
//   x:            [B, T, C] (C % 4 == 0)
//   dw_weight_kc: contiguous [9, C] (pre-transposed from [C, 9, 1])
//   dw_bias:      [C]
// Output: [B, T, C]
std::optional<mlx::core::array> cohere_asr_dwconv1d_bias_silu_metal(
    const mlx::core::array& x,
    const mlx::core::array& dw_weight_kc,
    const mlx::core::array& dw_bias);

// AOT 0-barrier per-head QK RMSNorm + non-traditional RoPE.
// Inputs:
//   q:       [B, T, HQ, D] (any non-negative outer strides, strides(3) == 1)
//   k:       [B, T, HK, D] (any non-negative outer strides, strides(3) == 1)
//   wq, wk:  [D]
//   offsets: int32 [B]
// Outputs: contiguous ([B, HQ, T, D], [B, HK, T, D])
std::optional<std::pair<mlx::core::array, mlx::core::array>>
cohere_asr_qk_norm_rope_metal(
    const mlx::core::array& q,
    const mlx::core::array& k,
    const mlx::core::array& wq,
    const mlx::core::array& wk,
    const mlx::core::array& offsets,
    float eps,
    float base,
    float scale,
    int32_t rope_dims);

// AOT vectorized T4 silu(x + bias) for last-dim C % 4 == 0.
std::optional<mlx::core::array> cohere_asr_bias_silu_metal(
    const mlx::core::array& x,
    const mlx::core::array& bias);

// AOT fused conv6 silu(x + bias) + transpose({0, 1, 3, 2}) + reshape({B, T, C*F}).
// Inputs: x [B, T, F, C], bias [C]. Output: [B, T, C*F].
std::optional<mlx::core::array> cohere_asr_bias_silu_nchw_flat_metal(
    const mlx::core::array& x,
    const mlx::core::array& bias);

// AOT fused stacked cross-KV split + per-head K RMSNorm into contiguous [B, H, T, D].
// Inputs:
//   stacked_kv: [B, T, 2 * N_dec * H * D] ordered as [K_0..K_{N-1}, V_0..V_{N-1}]
//   k_norm_w:   [N_dec, D]
//   N_dec in [1, 12]
// Outputs: (cross_k[0..N_dec-1], cross_v[0..N_dec-1]), each contiguous [B, H, T, D].
std::optional<std::pair<std::vector<mlx::core::array>, std::vector<mlx::core::array>>>
cohere_asr_split_cross_kv_norm_metal(
    const mlx::core::array& stacked_kv,
    const mlx::core::array& k_norm_w,
    int num_dec_layers,
    int num_heads,
    int head_dim,
    float eps);

// AOT 0-barrier fused QK RMSNorm + non-traditional RoPE + in-place KV cache store.
// Works for both T = 1 decode and T > 1 prefill on BF16/FP16/FP32.
// Inputs:
//   q:          [B, T, HQ, D]  (any non-negative outer strides, strides(3) == 1)
//   k:          [B, T, HKV, D] (any non-negative outer strides, strides(3) == 1)
//   v:          [B, T, HKV, D] (any non-negative outer strides, strides(3) == 1)
//   wq, wk:     [D]
//   k_cache_in: [B, HKV, cap, D] (row-contiguous, offset == 0, exclusive)
//   v_cache_in: [B, HKV, cap, D] (row-contiguous, offset == 0, exclusive, distinct from k_cache_in)
//   offsets:    int32 [B]
// Outputs: (q_out [B, HQ, T, D], k_cache_out [B, HKV, cap, D], v_cache_out [B, HKV, cap, D])
std::optional<std::tuple<mlx::core::array, mlx::core::array, mlx::core::array>>
cohere_asr_qk_norm_rope_kv_store_metal(
    const mlx::core::array& q,
    const mlx::core::array& k,
    const mlx::core::array& v,
    const mlx::core::array& wq,
    const mlx::core::array& wk,
    const mlx::core::array& k_cache_in,
    const mlx::core::array& v_cache_in,
    const mlx::core::array& offsets,
    int32_t cache_offset,
    float eps,
    float base,
    float scale,
    int32_t rope_dims);

// AOT 0-barrier fused per-head RMSNorm + [B, T, H*D] -> contiguous [B, H, T, D].
std::optional<mlx::core::array> cohere_asr_head_rmsnorm_bhtd_metal(
    const mlx::core::array& x,
    const mlx::core::array& w,
    int num_heads,
    int head_dim,
    float eps);

// AOT pure-SIMD BF16 M = 1 GEMV (K % 8 == 0, w_nk [N, K] bound with 0 budget).
std::optional<mlx::core::array> cohere_asr_bf16_linear_m1_metal(
    const mlx::core::array& x,
    const mlx::core::array& w_nk);

// AOT SRAM producer-consumer fused residual add + RMSNorm + BF16 M = 1 GEMV.
// Returns (h_out, y_out) where h_out = bfloat(h_in + delta) and y_out = rmsnorm(h_out, norm_w) @ w_nk.T.
std::optional<std::pair<mlx::core::array, mlx::core::array>>
cohere_asr_bf16_add_rmsnorm_linear_m1_metal(
    const mlx::core::array& h_in,
    const mlx::core::array& delta,
    const mlx::core::array& norm_w,
    const mlx::core::array& w_nk,
    float eps);

// AOT SRAM producer-consumer fused Layer-0 token embedding + RMSNorm + BF16 M = 1 GEMV.
// Returns (h0, y_out) where h0 = take(emb_w, tok_id, 0) and y_out = rmsnorm(h0, norm_w) @ w_nk.T.
std::optional<std::pair<mlx::core::array, mlx::core::array>>
cohere_asr_bf16_embed_rmsnorm_linear_m1_metal(
    const mlx::core::array& tok_id,
    const mlx::core::array& emb_w,
    const mlx::core::array& norm_w,
    const mlx::core::array& w_nk,
    float eps);

// AOT triple-fused residual add + RMSNorm + stacked gate/up BF16 M = 1 GEMV + SwiGLU.
// Returns (h_out, act_out) where w_gate_up_nk is [2*I, K] and act_out has last dim I.
std::optional<std::pair<mlx::core::array, mlx::core::array>>
cohere_asr_bf16_add_rmsnorm_gate_up_swiglu_m1_metal(
    const mlx::core::array& h_in,
    const mlx::core::array& delta,
    const mlx::core::array& norm_w,
    const mlx::core::array& w_gate_up_nk,
    float eps);

// AOT fused final add_rmsnorm + tied lm_head + 2-stage deterministic argmax (M = 1, 0 logits DRAM write).
// Returns uint32 token ID with shape matching h_in with last dim dropped ([1, 1] for [1, 1, K]).
std::optional<mlx::core::array>
cohere_asr_bf16_add_rmsnorm_lm_head_argmax_m1_metal(
    const mlx::core::array& h_in,
    const mlx::core::array& delta,
    const mlx::core::array& norm_w,
    const mlx::core::array& emb_w,
    float eps);

// AOT standalone 2-stage parallel deterministic argmax along last axis (BF16/FP16/FP32 -> uint32).
std::optional<mlx::core::array> cohere_asr_argmax_2stage_metal(
    const mlx::core::array& x);

// AOT fused M=1 D=128 BF16 SDPA with optional per-head Q RMSNorm and direct
// strided KV slab reads (0-budget K/V/q_norm_w binding).
// Inputs:
//   q:            [1, 1, H*128] or [1, H, 1, 128] (bfloat16)
//   k:            [1, kvH, k_cap, 128] (bfloat16, k_cap >= k_len, H % kvH == 0)
//   v:            [1, kvH, v_cap, 128] (bfloat16, v_cap >= k_len)
//   k_len:        valid KV length in [1, min(k_cap, v_cap)]
//   scale:        attention scale (e.g. 1 / sqrt(128))
//   q_norm_w_opt: optional [128] bfloat16 per-head Q RMSNorm weight (nullptr to skip)
//   norm_eps:     RMSNorm epsilon (used when q_norm_w_opt != nullptr)
// Output: row-contiguous [1, 1, H * 128] bfloat16.
std::optional<mlx::core::array> cohere_asr_sdpa_m1_bf16_metal(
    const mlx::core::array& q,
    const mlx::core::array& k,
    const mlx::core::array& v,
    int32_t k_len,
    float scale,
    const mlx::core::array* q_norm_w_opt,
    float norm_eps);

// AOT fused deterministic SplitMix64 Box-Muller dither + pre-emphasis + symmetric zero-pad.
// Input:  pcm [n] (float32)
// Output: padded [n + 2 * pad] (float32)
std::optional<mlx::core::array> cohere_asr_dither_preemph_pad_f32_metal(
    const mlx::core::array& pcm,
    int32_t pad,
    float dither,
    float preemph);

// Returns true when every AOT Metal pipeline and device limit required by the
// dense BF16 M = 1 decoder fast path is available on the active GPU stream.
// Safe when `paged_attn.metallib` is missing or stale (returns false).
bool cohere_asr_bf16_decode_m1_available_metal(
    int hidden_size,
    int intermediate_size,
    int head_dim);

extern "C" {

mlx_array* mlx_cohere_asr_sdpa_d160_metal(
    mlx_array* q,
    mlx_array* k,
    mlx_array* v,
    float scale,
    bool emit_btd_output,
    bool force_non_nax);

bool mlx_cohere_asr_qk_norm_rope_metal(
    mlx_array* q,
    mlx_array* k,
    mlx_array* wq,
    mlx_array* wk,
    mlx_array* offsets,
    float eps,
    float base,
    float scale,
    int32_t rope_dims,
    mlx_array** out_q,
    mlx_array** out_k);

bool mlx_cohere_asr_qk_norm_rope_kv_store_metal(
    mlx_array* q,
    mlx_array* k,
    mlx_array* v,
    mlx_array* wq,
    mlx_array* wk,
    mlx_array* k_cache_in,
    mlx_array* v_cache_in,
    mlx_array* offsets,
    int32_t cache_offset,
    float eps,
    float base,
    float scale,
    int32_t rope_dims,
    mlx_array** out_q,
    mlx_array** out_k_cache,
    mlx_array** out_v_cache);

mlx_array* mlx_cohere_asr_head_rmsnorm_bhtd_metal(
    mlx_array* x,
    mlx_array* w,
    int32_t num_heads,
    int32_t head_dim,
    float eps);

mlx_array* mlx_cohere_asr_bf16_linear_m1_metal(
    mlx_array* x,
    mlx_array* w_nk);

bool mlx_cohere_asr_bf16_add_rmsnorm_linear_m1_metal(
    mlx_array* h_in,
    mlx_array* delta,
    mlx_array* norm_w,
    mlx_array* w_nk,
    float eps,
    mlx_array** out_h,
    mlx_array** out_y);

bool mlx_cohere_asr_bf16_embed_rmsnorm_linear_m1_metal(
    mlx_array* tok_id,
    mlx_array* emb_w,
    mlx_array* norm_w,
    mlx_array* w_nk,
    float eps,
    mlx_array** out_h0,
    mlx_array** out_y);

bool mlx_cohere_asr_bf16_add_rmsnorm_gate_up_swiglu_m1_metal(
    mlx_array* h_in,
    mlx_array* delta,
    mlx_array* norm_w,
    mlx_array* w_gate_up_nk,
    float eps,
    mlx_array** out_h,
    mlx_array** out_act);

mlx_array* mlx_cohere_asr_bf16_add_rmsnorm_lm_head_argmax_m1_metal(
    mlx_array* h_in,
    mlx_array* delta,
    mlx_array* norm_w,
    mlx_array* emb_w,
    float eps);

mlx_array* mlx_cohere_asr_argmax_2stage_metal(mlx_array* x);

mlx_array* mlx_cohere_asr_sdpa_m1_bf16_metal(
    mlx_array* q,
    mlx_array* k,
    mlx_array* v,
    int32_t k_len,
    float scale,
    mlx_array* q_norm_w_opt,
    float norm_eps);

mlx_array* mlx_cohere_asr_glu_dwconv1d_bias_silu_metal(
    mlx_array* pw1_out,
    mlx_array* pw1_bias_opt,
    mlx_array* dw_weight_kc,
    mlx_array* dw_bias);

mlx_array* mlx_cohere_asr_dwconv1d_bias_silu_metal(
    mlx_array* x,
    mlx_array* dw_weight_kc,
    mlx_array* dw_bias);

mlx_array* mlx_cohere_asr_bias_silu_metal(
    mlx_array* x,
    mlx_array* bias);

mlx_array* mlx_cohere_asr_bias_silu_nchw_flat_metal(
    mlx_array* x,
    mlx_array* bias);

mlx_array* mlx_cohere_asr_dither_preemph_pad_f32(
    mlx_array* pcm,
    int32_t pad,
    float dither,
    float preemph);

}  // extern "C"
