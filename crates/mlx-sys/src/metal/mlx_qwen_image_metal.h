#pragma once

#include "mlx/array.h"

#include <cstdint>
#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

struct mlx_array;

#ifdef MLX_NODE_METAL_ENABLED
namespace mlx::core::qwen_image_ops {
const std::vector<std::string>& kernel_names();
}  // namespace mlx::core::qwen_image_ops
#endif

// AOT fused affine-free LayerNorm + AdaLN modulation with optional `zero_cond_t`
// and optional `scale_plus_one` (+1.0f applied in-kernel).
// Computes `LayerNorm(x, eps) * (scale + (scale_plus_one ? 1 : 0)) + shift`,
// selecting `(scale_0, shift_0)` for sequence positions `s >= target_len` when
// both `scale_0` and `shift_0` are provided.
// Returns std::nullopt on non-Metal, CPU streams, grad tracing, or contract mismatch.
std::optional<mlx::core::array> qwen_image_ln_mod_metal(
    const mlx::core::array& x,
    const mlx::core::array& scale_t,
    const mlx::core::array& shift_t,
    const mlx::core::array* scale_0_opt,
    const mlx::core::array* shift_0_opt,
    int64_t target_len,
    float eps,
    bool scale_plus_one);

// AOT fused affine-free LayerNorm + AdaLN modulation + per-64 symmetric INT8
// activation quantization for B == 1, C == 3072, BF16.
// Produces `(optional<out_m>, xq [M_pad, 3072] int8, x_sa [48, M_pad] f32)`
// where `M_pad = ((S + 31) / 32) * 32`, matching `qwen4_tiled64_int8_quantize` bit-for-bit.
std::optional<std::tuple<
    std::optional<mlx::core::array>,
    mlx::core::array,
    mlx::core::array>>
qwen_image_ln_mod_i8_metal(
    const mlx::core::array& x,
    const mlx::core::array& scale_t,
    const mlx::core::array& shift_t,
    const mlx::core::array* scale_0_opt,
    const mlx::core::array* shift_0_opt,
    int64_t target_len,
    float eps,
    bool scale_plus_one,
    bool emit_m_out);

// AOT fused gated residual add (with optional bias, `zero_cond_t`, and optional
// `emit_h_out`) + optional affine-free LayerNorm + AdaLN modulation (`scale_plus_one`)
// in a single pass.
// Computes:
//   h = x + (delta + opt_bias) * gate
//   h_out    = h                                                (when emit_h_out)
//   norm_out = LayerNorm(h, eps) * (scale + (scale_plus_one ? 1 : 0)) + shift
//                                                               (when scale_t & shift_t provided)
// Returns `(optional<h_out>, optional<norm_out>)`, or std::nullopt on fallback.
std::optional<
    std::pair<std::optional<mlx::core::array>, std::optional<mlx::core::array>>>
qwen_image_gated_add_ln_mod_metal(
    const mlx::core::array& x,
    const mlx::core::array& delta,
    const mlx::core::array* bias_opt,
    const mlx::core::array& gate_t,
    const mlx::core::array* gate_0_opt,
    const mlx::core::array* scale_t_opt,
    const mlx::core::array* shift_t_opt,
    const mlx::core::array* scale_0_opt,
    const mlx::core::array* shift_0_opt,
    int64_t target_len,
    float eps,
    bool scale_plus_one,
    bool emit_h_out);

// AOT fused gated residual add + affine-free LayerNorm + AdaLN modulation + per-64
// symmetric INT8 activation quantization for B == 1, C == 3072, BF16, has_bias == 0.
// Produces `(optional<h_out>, optional<out_m>, xq [M_pad, 3072] int8, x_sa [48, M_pad] f32)`.
std::optional<std::tuple<
    std::optional<mlx::core::array>,
    std::optional<mlx::core::array>,
    mlx::core::array,
    mlx::core::array>>
qwen_image_gated_add_ln_mod_i8_metal(
    const mlx::core::array& x,
    const mlx::core::array& delta,
    const mlx::core::array* bias_opt,
    const mlx::core::array& gate_t,
    const mlx::core::array* gate_0_opt,
    const mlx::core::array& scale_t,
    const mlx::core::array& shift_t,
    const mlx::core::array* scale_0_opt,
    const mlx::core::array* shift_0_opt,
    int64_t target_len,
    float eps,
    bool scale_plus_one,
    bool emit_h_out,
    bool emit_m_out);

// AOT 0-barrier fused dual-stream [txt, img] QK RMSNorm + interleaved FP32 3D RoPE +
// layout transpose to contiguous `[B, H, S_txt + S_img, D]`.
std::optional<std::tuple<mlx::core::array, mlx::core::array, mlx::core::array>>
qwen_image_joint_qkv_norm_rope_metal(
    const mlx::core::array& img_q,
    const mlx::core::array& img_k,
    const mlx::core::array& img_v,
    const mlx::core::array& txt_q,
    const mlx::core::array& txt_k,
    const mlx::core::array& txt_v,
    const mlx::core::array& norm_q_w,
    const mlx::core::array& norm_k_w,
    const mlx::core::array& norm_added_q_w,
    const mlx::core::array& norm_added_k_w,
    const mlx::core::array& img_cos,
    const mlx::core::array& img_sin,
    const mlx::core::array& txt_cos,
    const mlx::core::array& txt_sin,
    int32_t num_heads,
    float eps);

// AOT vectorized optional bias + tanh GELU approximation (`gelu_approx(x + opt_bias)`).
std::optional<mlx::core::array> qwen_image_bias_gelu_approx_metal(
    const mlx::core::array& x,
    const mlx::core::array* bias_opt);

// AOT Metal port of Qwen2.5-VL ViT fused 2D split-half FP32 RoPE + QKV split + transpose.
// Inputs: qkv [S, 3*H*D], cos [S, D/2] (f32), sin [S, D/2] (f32), batch_segments = K (S % K == 0).
// Outputs: 3 x [K, H, S/K, D] (same dtype as qkv).
std::optional<std::tuple<mlx::core::array, mlx::core::array, mlx::core::array>>
qwen_image_vision_qkv_rope_split_metal(
    const mlx::core::array& qkv,
    const mlx::core::array& cos_arr,
    const mlx::core::array& sin_arr,
    int32_t num_heads,
    int32_t head_dim,
    int32_t batch_segments);

// AOT Metal 4 NAX (Apple10+ M5) fused LoRA addmm + epilogue in BF16:
//   out = epilogue(base + h @ up_scaled^T)
// where h is [..., R] (R >= 16, R % 16 == 0, supports zero-copy strided slices),
// up_scaled is [N, R] (N >= 64, N % 64 == 0), base is [..., N] (donated when safe),
// epilogue: 0 = ADD, 1 = ADD_GELU_APPROX.
std::optional<mlx::core::array> qwen_image_lora_addmm_nax_metal(
    const mlx::core::array& h,
    const mlx::core::array& up_scaled,
    const mlx::core::array& base,
    int32_t epilogue);

// AOT Metal 4 NAX (Apple10+ M5) INT8-activation LoRA down-projection in BF16:
//   h = (xq * x_sa) @ down_t
// where x_q is 2D int8 [M_pad, K] (M_pad % 32 == 0, K >= 64, K % 64 == 0),
// x_sa is 2D float32 [K / 64, M_pad], down_t is 2D bfloat16 [K, R]
// (R >= 16, R % 16 == 0), orig_m in [1, M_pad], and out_shape has ndim in [2, 8]
// with prod(out_shape[0..out_ndim-1]) == orig_m and out_shape[out_ndim-1] == R.
std::optional<mlx::core::array> qwen_image_int8_lora_down_nax_metal(
    const mlx::core::array& x_q,
    const mlx::core::array& x_sa,
    const mlx::core::array& down_t,
    int32_t orig_m,
    const mlx::core::Shape& out_shape);

// AOT Metal 4 NAX (Apple10+ M5) bidirectional FlashAttention for D in {384, 768, 1152}
// (BF16, VAE MidBlock: v1 D=384, v2.1 encoder D=768, v2.1 decoder D=1152).
// Inputs: q [B, H, Q_len, D], k/v [B, H_kv, KV_len, D] with H % H_kv == 0.
// Output: [B, Q_len, H * D] if `out_bshd` else [B, H, Q_len, D].
std::optional<mlx::core::array> qwen_image_sdpa_nax_metal(
    const mlx::core::array& q,
    const mlx::core::array& k,
    const mlx::core::array& v,
    float scale,
    bool out_bshd);

// AOT Metal 4 NAX (Apple10+ M5) 3x3 Conv2d (NHWC BF16, OHWI weights, stride=1, pad=1)
// with optional 1D bias `[C_out]` and optional NHWC residual `[B, H, W, C_out]`.
std::optional<mlx::core::array> qwen_image_conv2d_3x3_nax_metal(
    const mlx::core::array& x,
    const mlx::core::array& w,
    const mlx::core::array* bias_opt,
    const mlx::core::array* residual_opt);

// AOT Metal 4 NAX (Apple10+ M5) fused Nearest2x upsample + 3x3 Conv2d (pad=1)
// using pre-folded 4-phase 2x2 weights `w_phases [4, C_out, 2, 2, C_in]` BF16
// and optional 1D bias `[C_out]` BF16 (`C_in, C_out >= 32`, multiples of 32).
std::optional<mlx::core::array> qwen_image_upsample2x_conv2d_3x3_nax_metal(
    const mlx::core::array& x_nhwc,
    const mlx::core::array& w_phases,
    const mlx::core::array* bias_opt);

// AOT Metal 4 NAX (Apple10+ M5) 3x3 Conv2d (NHWC BF16, OHWI weights, stride=1, pad=1)
// for small output channels `1 <= C_out <= 32` (`C_in >= 16, C_in % 16 == 0`, e.g. VAE conv_out
// 96->3 or v2.1 144->4), with optional 1D bias `[C_out]` and optional fused `clamp(-1.0, 1.0)`.
std::optional<mlx::core::array> qwen_image_conv2d_3x3_small_out_nax_metal(
    const mlx::core::array& x_nhwc,
    const mlx::core::array& w_ohwi,
    const mlx::core::array* bias_opt,
    bool clamp_unit);

// AOT universal VAE fused optional bias + optional residual + RMSNorm + optional SiLU.
// Returns `(optional<h_out>, norm_out)` when `emit_h_out` is true/false.
std::optional<std::pair<std::optional<mlx::core::array>, mlx::core::array>>
qwen_image_vae_rmsnorm_silu_metal(
    const mlx::core::array& x,
    const mlx::core::array& gamma,
    const mlx::core::array* bias_opt,
    const mlx::core::array* residual_opt,
    float eps,
    bool apply_silu,
    bool emit_h_out);

// AOT universal BF16/F16/F32 [-1, 1] -> [0, 255] uint8 RGB conversion.
std::optional<mlx::core::array> qwen_image_to_rgb_u8_metal(
    const mlx::core::array& x);

// AOT universal Qwen2.5-VL LM fused QKV split + half-split FP32 M-RoPE -> BHSD.
// Inputs: qkv [B, L, (h_q + 2*h_kv)*head_dim], cos/sin FP32 [1 or B, L, head_dim/2 or head_dim].
// Outputs: q [B, h_q, L, head_dim], k [B, h_kv, L, head_dim], v [B, h_kv, L, head_dim].
std::optional<std::tuple<mlx::core::array, mlx::core::array, mlx::core::array>>
qwen_image_lm_qkv_mrope_split_metal(
    const mlx::core::array& qkv,
    const mlx::core::array& cos_arr,
    const mlx::core::array& sin_arr,
    int32_t h_q,
    int32_t h_kv,
    int32_t head_dim);

// AOT universal Qwen-Image-2.1 scale-only AdaLN + LayerNorm:
//   LayerNorm(x, eps) * (1 + scale)
// When `scale_0_opt` is provided, tokens `s < prefix_len` use `scale_0`, `s >= prefix_len` use `scale_t`.
std::optional<mlx::core::array> qwen_image_21_ln_mod_metal(
    const mlx::core::array& x,
    const mlx::core::array& scale_t,
    const mlx::core::array* scale_0_opt,
    int64_t prefix_len,
    float eps,
    bool precomputed = false);

// AOT universal Qwen-Image-2.1 B >= 1, C == 4096, BF16 scale-only AdaLN + LayerNorm +
// per-64 symmetric INT8 activation quantization `(optional<out_m>, xq [M_pad, 4096] i8, x_sa [64, M_pad] f32)`.
std::optional<std::tuple<
    std::optional<mlx::core::array>,
    mlx::core::array,
    mlx::core::array>>
qwen_image_21_ln_mod_4096_i8_metal(
    const mlx::core::array& x,
    const mlx::core::array& scale_t,
    const mlx::core::array* scale_0_opt,
    int64_t prefix_len,
    float eps,
    bool emit_m_out,
    bool precomputed = false);

// AOT universal Qwen-Image-2.1 tanh-gated residual add + optional scale-only AdaLN + LayerNorm:
//   h = x + tanh(gate) * delta
//   norm = LayerNorm(h, eps) * (1 + scale)   (when scale_t_opt != nullptr)
// When `gate_0_opt` (and `scale_0_opt` if `emit_norm`) are provided, tokens `s < prefix_len` use `*_0`.
std::optional<
    std::pair<std::optional<mlx::core::array>, std::optional<mlx::core::array>>>
qwen_image_21_tanh_gated_add_ln_mod_metal(
    const mlx::core::array& x,
    const mlx::core::array& delta,
    const mlx::core::array& gate_t,
    const mlx::core::array* gate_0_opt,
    const mlx::core::array* scale_t_opt,
    const mlx::core::array* scale_0_opt,
    int64_t prefix_len,
    float eps,
    bool emit_h_out,
    bool precomputed = false);

// AOT universal Qwen-Image-2.1 B >= 1, C == 4096, BF16 tanh-gated residual add +
// scale-only AdaLN + LayerNorm + per-64 symmetric INT8 activation quantization.
std::optional<std::tuple<
    std::optional<mlx::core::array>,
    std::optional<mlx::core::array>,
    mlx::core::array,
    mlx::core::array>>
qwen_image_21_tanh_gated_add_ln_mod_4096_i8_metal(
    const mlx::core::array& x,
    const mlx::core::array& delta,
    const mlx::core::array& gate_t,
    const mlx::core::array* gate_0_opt,
    const mlx::core::array& scale_t,
    const mlx::core::array* scale_0_opt,
    int64_t prefix_len,
    float eps,
    bool emit_h_out,
    bool emit_m_out,
    bool precomputed = false);

// AOT universal Qwen-Image-2.1 0-barrier single-stream QKV split + QK RMSNorm +
// interleaved FP32 3D RoPE + BHSD + optional prefix KV splice.
std::optional<std::tuple<mlx::core::array, mlx::core::array, mlx::core::array>>
qwen_image_21_qkv_norm_rope_metal(
    const mlx::core::array& qkv,
    const mlx::core::array& norm_q_w,
    const mlx::core::array& norm_k_w,
    const mlx::core::array& cos_arr,
    const mlx::core::array& sin_arr,
    const mlx::core::array* prefix_k_opt,
    const mlx::core::array* prefix_v_opt,
    int32_t num_heads,
    float eps);

// AOT universal Qwen-Image-2.1 0-barrier SDPA BHSD/BSHD `[B, H, S, 128]` BF16 ->
// per-64 symmetric INT8 `(xq [M_pad, H*128] int8, x_sa [H*2, M_pad] f32)`.
std::optional<std::pair<mlx::core::array, mlx::core::array>>
qwen_image_21_bhsd_to_i8_metal(const mlx::core::array& x);

// Zero-copy pair mode for batched B=2 CFG: fuses two `[1, H, S, 128]` SDPA outputs
// into a single `(xq [M_pad, H*128] int8, x_sa [H*2, M_pad] f32)` with `M = 2*S`.
std::optional<std::pair<mlx::core::array, mlx::core::array>>
qwen_image_21_bhsd_pair_to_i8_metal(
    const mlx::core::array& x0,
    const mlx::core::array& x1);

// AOT universal Qwen3-VL LM split Q/K/V + per-head QK-RMSNorm + half-split FP32 M-RoPE -> BHSD.
std::optional<std::tuple<mlx::core::array, mlx::core::array, mlx::core::array>>
qwen_image_21_lm_qk_norm_mrope_metal(
    const mlx::core::array& q,
    const mlx::core::array& k,
    const mlx::core::array& v,
    const mlx::core::array& q_norm_w,
    const mlx::core::array& k_norm_w,
    const mlx::core::array& cos_arr,
    const mlx::core::array& sin_arr,
    int32_t h_q,
    int32_t h_kv,
    int32_t head_dim,
    float eps);

// AOT universal non-NAX `simdgroup_matrix` BF16 symmetric `Q8_0` GEMM (+ optional SwiGLU).
std::optional<mlx::core::array> qwen_image_21_q8_gemm_simd_metal(
    const mlx::core::array& x,
    const mlx::core::array& w_u32,
    const mlx::core::array& scales,
    const mlx::core::array* gate_opt);

extern "C" {

mlx_array* mlx_qwen_image_ln_mod(
    const mlx_array* x,
    const mlx_array* scale_t,
    const mlx_array* shift_t,
    const mlx_array* scale_0,
    const mlx_array* shift_0,
    int64_t target_len,
    float eps,
    bool scale_plus_one);

bool mlx_qwen_image_ln_mod_i8(
    const mlx_array* x,
    const mlx_array* scale_t,
    const mlx_array* shift_t,
    const mlx_array* scale_0,
    const mlx_array* shift_0,
    int64_t target_len,
    float eps,
    bool scale_plus_one,
    mlx_array** out_m,
    mlx_array** out_xq,
    mlx_array** out_x_sa);

bool mlx_qwen_image_gated_add_ln_mod(
    const mlx_array* x,
    const mlx_array* delta,
    const mlx_array* bias,
    const mlx_array* gate_t,
    const mlx_array* gate_0,
    const mlx_array* scale_t,
    const mlx_array* shift_t,
    const mlx_array* scale_0,
    const mlx_array* shift_0,
    int64_t target_len,
    float eps,
    bool scale_plus_one,
    mlx_array** out_h,
    mlx_array** out_norm);

bool mlx_qwen_image_gated_add_ln_mod_i8(
    const mlx_array* x,
    const mlx_array* delta,
    const mlx_array* bias,
    const mlx_array* gate_t,
    const mlx_array* gate_0,
    const mlx_array* scale_t,
    const mlx_array* shift_t,
    const mlx_array* scale_0,
    const mlx_array* shift_0,
    int64_t target_len,
    float eps,
    bool scale_plus_one,
    mlx_array** out_h,
    mlx_array** out_m,
    mlx_array** out_xq,
    mlx_array** out_x_sa);

bool mlx_qwen_image_joint_qkv_norm_rope(
    const mlx_array* img_q,
    const mlx_array* img_k,
    const mlx_array* img_v,
    const mlx_array* txt_q,
    const mlx_array* txt_k,
    const mlx_array* txt_v,
    const mlx_array* norm_q_w,
    const mlx_array* norm_k_w,
    const mlx_array* norm_added_q_w,
    const mlx_array* norm_added_k_w,
    const mlx_array* img_cos,
    const mlx_array* img_sin,
    const mlx_array* txt_cos,
    const mlx_array* txt_sin,
    int32_t num_heads,
    float eps,
    mlx_array** out_q,
    mlx_array** out_k,
    mlx_array** out_v);

mlx_array* mlx_qwen_image_bias_gelu_approx(
    const mlx_array* x,
    const mlx_array* bias);

bool mlx_qwen_image_vision_qkv_rope_split(
    const mlx_array* qkv,
    const mlx_array* cos,
    const mlx_array* sin,
    int32_t num_heads,
    int32_t head_dim,
    int32_t batch_segments,
    mlx_array** out_q,
    mlx_array** out_k,
    mlx_array** out_v);

bool mlx_qwen_image_lora_addmm_nax_supported();

mlx_array* mlx_qwen_image_lora_addmm_nax(
    const mlx_array* h,
    const mlx_array* up_scaled,
    const mlx_array* base,
    int32_t epilogue);

bool mlx_qwen_image_int8_lora_down_nax_supported();

mlx_array* mlx_qwen_image_int8_lora_down_nax(
    const mlx_array* x_q,
    const mlx_array* x_sa,
    const mlx_array* down_t,
    int32_t orig_m,
    int32_t out_ndim,
    const int32_t* out_shape);

mlx_array* mlx_qwen_image_sdpa_nax(
    const mlx_array* q,
    const mlx_array* k,
    const mlx_array* v,
    float scale,
    bool out_bshd);

mlx_array* mlx_qwen_image_conv2d_3x3_nax(
    const mlx_array* x,
    const mlx_array* w,
    const mlx_array* bias,
    const mlx_array* residual);

mlx_array* mlx_qwen_image_upsample2x_conv2d_3x3_nax(
    const mlx_array* x_nhwc,
    const mlx_array* w_phases,
    const mlx_array* bias_opt);

mlx_array* mlx_qwen_image_conv2d_3x3_small_out_nax(
    const mlx_array* x_nhwc,
    const mlx_array* w_ohwi,
    const mlx_array* bias_opt,
    bool clamp_unit);

bool mlx_qwen_image_vae_rmsnorm_silu(
    const mlx_array* x,
    const mlx_array* gamma,
    const mlx_array* bias,
    const mlx_array* residual,
    float eps,
    bool apply_silu,
    mlx_array** out_h,
    mlx_array** out_norm);

mlx_array* mlx_qwen_image_to_rgb_u8(const mlx_array* x);

bool mlx_qwen_image_lm_qkv_mrope_split(
    const mlx_array* qkv,
    const mlx_array* cos,
    const mlx_array* sin,
    int32_t h_q,
    int32_t h_kv,
    int32_t head_dim,
    mlx_array** out_q,
    mlx_array** out_k,
    mlx_array** out_v);

mlx_array* mlx_qwen_image_21_ln_mod(
    const mlx_array* x,
    const mlx_array* scale_t,
    const mlx_array* scale_0,
    int64_t prefix_len,
    float eps);

bool mlx_qwen_image_21_ln_mod_4096_i8(
    const mlx_array* x,
    const mlx_array* scale_t,
    const mlx_array* scale_0,
    int64_t prefix_len,
    float eps,
    mlx_array** out_m,
    mlx_array** out_xq,
    mlx_array** out_x_sa);

bool mlx_qwen_image_21_tanh_gated_add_ln_mod(
    const mlx_array* x,
    const mlx_array* delta,
    const mlx_array* gate_t,
    const mlx_array* gate_0,
    const mlx_array* scale_t,
    const mlx_array* scale_0,
    int64_t prefix_len,
    float eps,
    mlx_array** out_h,
    mlx_array** out_norm);

bool mlx_qwen_image_21_tanh_gated_add_ln_mod_4096_i8(
    const mlx_array* x,
    const mlx_array* delta,
    const mlx_array* gate_t,
    const mlx_array* gate_0,
    const mlx_array* scale_t,
    const mlx_array* scale_0,
    int64_t prefix_len,
    float eps,
    mlx_array** out_h,
    mlx_array** out_m,
    mlx_array** out_xq,
    mlx_array** out_x_sa);

bool mlx_qwen_image_21_qkv_norm_rope(
    const mlx_array* qkv,
    const mlx_array* norm_q_w,
    const mlx_array* norm_k_w,
    const mlx_array* cos,
    const mlx_array* sin,
    const mlx_array* prefix_k,
    const mlx_array* prefix_v,
    int32_t num_heads,
    float eps,
    mlx_array** out_q,
    mlx_array** out_k,
    mlx_array** out_v);

bool mlx_qwen_image_21_bhsd_to_i8(
    const mlx_array* x,
    mlx_array** out_xq,
    mlx_array** out_x_sa);

bool mlx_qwen_image_21_lm_qk_norm_mrope(
    const mlx_array* q,
    const mlx_array* k,
    const mlx_array* v,
    const mlx_array* q_norm_w,
    const mlx_array* k_norm_w,
    const mlx_array* cos,
    const mlx_array* sin,
    int32_t h_q,
    int32_t h_kv,
    int32_t head_dim,
    float eps,
    mlx_array** out_q,
    mlx_array** out_k,
    mlx_array** out_v);

mlx_array* mlx_qwen_image_21_q8_gemm_simd(
    const mlx_array* x,
    const mlx_array* w_u32,
    const mlx_array* scales,
    const mlx_array* gate_opt);

mlx_array* mlx_qwen_image_21_ln_mod_precomputed(
    const mlx_array* x,
    const mlx_array* scale_t_plus_one,
    const mlx_array* scale_0_plus_one,
    int64_t prefix_len,
    float eps);

bool mlx_qwen_image_21_ln_mod_4096_i8_precomputed(
    const mlx_array* x,
    const mlx_array* scale_t_plus_one,
    const mlx_array* scale_0_plus_one,
    int64_t prefix_len,
    float eps,
    mlx_array** out_m,
    mlx_array** out_xq,
    mlx_array** out_x_sa);

bool mlx_qwen_image_21_tanh_gated_add_ln_mod_precomputed(
    const mlx_array* x,
    const mlx_array* delta,
    const mlx_array* tanh_gate_t,
    const mlx_array* tanh_gate_0,
    const mlx_array* scale_t_plus_one,
    const mlx_array* scale_0_plus_one,
    int64_t prefix_len,
    float eps,
    mlx_array** out_h,
    mlx_array** out_norm);

bool mlx_qwen_image_21_tanh_gated_add_ln_mod_4096_i8_precomputed(
    const mlx_array* x,
    const mlx_array* delta,
    const mlx_array* tanh_gate_t,
    const mlx_array* tanh_gate_0,
    const mlx_array* scale_t_plus_one,
    const mlx_array* scale_0_plus_one,
    int64_t prefix_len,
    float eps,
    mlx_array** out_h,
    mlx_array** out_m,
    mlx_array** out_xq,
    mlx_array** out_x_sa);

bool mlx_qwen_image_21_bhsd_pair_to_i8(
    const mlx_array* x0,
    const mlx_array* x1,
    mlx_array** out_xq,
    mlx_array** out_x_sa);

}  // extern "C"
