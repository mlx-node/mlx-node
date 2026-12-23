#include "mlx_common.h"
#include "mlx_cohere_asr_metal.h"
#include "mlx_qwen35_common.h"

namespace mlx_node_internal {
#ifdef MLX_NODE_CUDA_ENABLED
std::optional<mlx::core::array> fused_gate_binary_cuda(
    const mlx::core::array& gate,
    const mlx::core::array& value,
    bool is_swiglu);
std::optional<std::pair<mlx::core::array, mlx::core::array>>
fused_add_rmsnorm_cuda(
    const mlx::core::array& x,
    const mlx::core::array& res,
    const mlx::core::array& w,
    const mlx::core::array& eps);
std::optional<mlx::core::array> snake_beta_cuda(
    const mlx::core::array& x,
    const mlx::core::array& alpha,
    const mlx::core::array& inv_beta);
std::optional<mlx::core::array> bias_snake_beta_cuda(
    const mlx::core::array& x,
    const mlx::core::array& bias,
    const mlx::core::array& alpha,
    const mlx::core::array& inv_beta);
std::optional<std::pair<mlx::core::array, mlx::core::array>>
add_bias_residual_snake_beta_cuda(
    const mlx::core::array& x,
    const mlx::core::array* bias_opt,
    const mlx::core::array& residual,
    const mlx::core::array& alpha,
    const mlx::core::array& inv_beta);
std::optional<mlx::core::array>
add_bias_residual_snake_beta_only_cuda(
    const mlx::core::array& x,
    const mlx::core::array* bias_opt,
    const mlx::core::array& residual,
    const mlx::core::array& alpha,
    const mlx::core::array& inv_beta);
std::optional<std::pair<mlx::core::array, mlx::core::array>>
fused_add_bias_layernorm_cuda(
    const mlx::core::array& x,
    const mlx::core::array* bias_opt,
    const mlx::core::array& res,
    const mlx::core::array& w,
    const mlx::core::array* ln_bias_opt,
    float eps_f32,
    int rows,
    int axis);
std::optional<std::pair<mlx::core::array, mlx::core::array>>
causal_transpose_overlap_add_cuda(
    const mlx::core::array& y,
    const mlx::core::array* tail_opt,
    const mlx::core::array* bias_opt);
std::optional<std::vector<mlx::core::array>>
causal_transpose_overlap_add_snake_cuda(
    const mlx::core::array& y,
    const mlx::core::array* tail_opt,
    const mlx::core::array* bias_opt,
    const mlx::core::array& alpha,
    const mlx::core::array& inv_alpha,
    bool write_raw_emit);
std::optional<std::pair<mlx::core::array, mlx::core::array>>
causal_im2col_cuda(
    const mlx::core::array& input,
    const mlx::core::array* history_opt,
    int32_t kernel,
    int32_t dilation);
std::optional<std::pair<mlx::core::array, mlx::core::array>>
fused_add_scaled_bias_rmsnorm_cuda(
    const mlx::core::array& x,
    const mlx::core::array& delta,
    const mlx::core::array* bias_opt,
    const mlx::core::array& w,
    float eps_f32,
    float res_scale);
std::optional<mlx::core::array> stacked_gate_bias_cuda(
    const mlx::core::array& stacked,
    const mlx::core::array* bias_opt,
    bool is_swiglu);
std::optional<std::pair<mlx::core::array, mlx::core::array>>
fused_post_norm_add_pre_norm_cuda(
    const mlx::core::array& x,
    const mlx::core::array& delta,
    const mlx::core::array& w_post,
    const mlx::core::array& w_pre,
    float eps_post,
    float eps_pre);
#endif
#ifdef MLX_NODE_METAL_ENABLED
std::optional<std::pair<mlx::core::array, mlx::core::array>>
fused_add_rmsnorm_metal(
    const mlx::core::array& x,
    const mlx::core::array& res,
    const mlx::core::array& w,
    const mlx::core::array& eps,
    int rows,
    int axis);
std::optional<mlx::core::array> snake_beta_metal(
    const mlx::core::array& x,
    const mlx::core::array& alpha,
    const mlx::core::array& inv_beta);
std::optional<mlx::core::array> bias_snake_beta_metal(
    const mlx::core::array& x,
    const mlx::core::array& bias,
    const mlx::core::array& alpha,
    const mlx::core::array& inv_beta);
std::optional<std::pair<mlx::core::array, mlx::core::array>>
add_bias_residual_snake_beta_metal(
    const mlx::core::array& x,
    const mlx::core::array* bias_opt,
    const mlx::core::array& residual,
    const mlx::core::array& alpha,
    const mlx::core::array& inv_beta);
std::optional<std::pair<mlx::core::array, mlx::core::array>>
fused_add_bias_layernorm_metal(
    const mlx::core::array& x,
    const mlx::core::array* bias_opt,
    const mlx::core::array& res,
    const mlx::core::array& w,
    const mlx::core::array* ln_bias_opt,
    float eps_f32,
    int rows,
    int axis);
std::optional<std::pair<mlx::core::array, mlx::core::array>>
causal_transpose_overlap_add_metal(
    const mlx::core::array& y,
    const mlx::core::array* tail_opt,
    const mlx::core::array* bias_opt);
std::optional<std::pair<mlx::core::array, mlx::core::array>>
causal_im2col_metal(
    const mlx::core::array& input,
    const mlx::core::array* history_opt,
    int32_t kernel,
    int32_t dilation);
std::optional<mlx::core::array> swiglu_from_stacked_metal(
    const mlx::core::array& gate_up);
std::optional<std::pair<mlx::core::array, mlx::core::array>>
fused_add_scaled_bias_rmsnorm_metal(
    const mlx::core::array& x,
    const mlx::core::array& delta,
    const mlx::core::array* bias_opt,
    const mlx::core::array& w,
    float eps_f32,
    float res_scale,
    int rows,
    int axis);
std::optional<mlx::core::array> stacked_gate_bias_metal(
    const mlx::core::array& stacked,
    const mlx::core::array* bias_opt,
    bool is_swiglu);
std::optional<std::pair<mlx::core::array, mlx::core::array>>
fused_post_norm_add_pre_norm_metal(
    const mlx::core::array& x,
    const mlx::core::array& delta,
    const mlx::core::array& w_post,
    const mlx::core::array& w_pre,
    float eps_post,
    float eps_pre,
    int rows,
    int axis);
#endif
}  // namespace mlx_node_internal

namespace {

std::vector<array> sigmoid_mul_impl(const std::vector<array>& inputs) {
  return {inputs[1] * sigmoid(inputs[0])};
}

// Gate is upper-clamped only (<= limit); up is symmetrically clamped [-limit, +limit].
std::vector<array> swiglu_clamped_impl(const std::vector<array>& inputs) {
  const auto& gate = inputs[0];
  const auto& up = inputs[1];
  const auto& limit = inputs[2];
  auto gc = minimum(gate, limit);
  auto uc = clip(up, std::optional<array>(negative(limit)),
                 std::optional<array>(limit));
  return {sigmoid(gc) * gc * uc};
}

// Interleaved (traditional) RoPE using precise sin/cos and direct inv_freq
// without the reciprocal round-trip or fast-math trig of mlx::fast::rope.
// Inputs: x0, x1 [n, h, half], pos [n, 1, 1], inv_freq [1, 1, half] (f32).
std::vector<array> rope_precise_impl(const std::vector<array>& inputs) {
  const auto& x0 = inputs[0];
  const auto& x1 = inputs[1];
  const auto& pos = inputs[2];
  const auto& inv = inputs[3];
  auto theta = pos * inv;
  auto c = cos(theta);
  auto s = sin(theta);
  return {x0 * c - x1 * s, x0 * s + x1 * c};
}

std::vector<array> snake_beta_compiled_impl(const std::vector<array>& inputs) {
  const auto& x = inputs[0];
  const auto& alpha = inputs[1];
  const auto& inv_beta = inputs[2];
  auto xf = astype(x, mlx::core::float32);
  auto af = astype(alpha, mlx::core::float32);
  auto ibf = astype(inv_beta, mlx::core::float32);
  auto s = sin(xf * af);
  auto y = xf + (s * s) * ibf;
  return {x.dtype() == mlx::core::float32 ? y : astype(y, x.dtype())};
}

std::vector<array> bias_snake_beta_compiled_impl(const std::vector<array>& inputs) {
  const auto& x = inputs[0];
  const auto& bias = inputs[1];
  const auto& alpha = inputs[2];
  const auto& inv_beta = inputs[3];
  auto with_bias = x + bias;
  auto z = astype(with_bias, mlx::core::float32);
  auto af = astype(alpha, mlx::core::float32);
  auto ibf = astype(inv_beta, mlx::core::float32);
  auto s = sin(z * af);
  auto y = z + (s * s) * ibf;
  return {with_bias.dtype() == mlx::core::float32
              ? y
              : astype(y, with_bias.dtype())};
}

std::vector<array> add_residual_snake_beta_compiled_impl(const std::vector<array>& inputs) {
  const auto& x = inputs[0];
  const auto& res = inputs[1];
  const auto& alpha = inputs[2];
  const auto& inv_beta = inputs[3];
  auto h = x + res;
  auto z = astype(h, mlx::core::float32);
  auto af = astype(alpha, mlx::core::float32);
  auto ibf = astype(inv_beta, mlx::core::float32);
  auto s = sin(z * af);
  auto y = z + (s * s) * ibf;
  return {h, h.dtype() == mlx::core::float32 ? y : astype(y, h.dtype())};
}

std::vector<array> add_bias_residual_snake_beta_compiled_impl(const std::vector<array>& inputs) {
  const auto& x = inputs[0];
  const auto& bias = inputs[1];
  const auto& res = inputs[2];
  const auto& alpha = inputs[3];
  const auto& inv_beta = inputs[4];
  auto h = (x + bias) + res;
  auto z = astype(h, mlx::core::float32);
  auto af = astype(alpha, mlx::core::float32);
  auto ibf = astype(inv_beta, mlx::core::float32);
  auto s = sin(z * af);
  auto y = z + (s * s) * ibf;
  return {h, h.dtype() == mlx::core::float32 ? y : astype(y, h.dtype())};
}

}  // namespace

extern "C" {

mlx_array* mlx_sigmoid_mul_compiled(mlx_array* gate_handle, mlx_array* value_handle) {
  const auto& gate = *reinterpret_cast<array*>(gate_handle);
  const auto& value = *reinterpret_cast<array*>(value_handle);
#ifdef MLX_NODE_CUDA_ENABLED
  if (auto output = mlx_node_internal::fused_gate_binary_cuda(gate, value, false)) {
    return reinterpret_cast<mlx_array*>(new array(std::move(*output)));
  }
#endif
  static auto fn = mlx::core::compile(sigmoid_mul_impl, /*shapeless=*/true);
  auto output = fn({gate, value})[0];
  return reinterpret_cast<mlx_array*>(new array(std::move(output)));
}

// Fuse the activation independently of the projections, which may use
// different native K-quant formats for gate and up.
mlx_array* mlx_swiglu_compiled(mlx_array* gate_handle, mlx_array* up_handle) {
  const auto& gate = *reinterpret_cast<array*>(gate_handle);
  const auto& up = *reinterpret_cast<array*>(up_handle);
#ifdef MLX_NODE_CUDA_ENABLED
  if (auto output = mlx_node_internal::fused_gate_binary_cuda(gate, up, true)) {
    return reinterpret_cast<mlx_array*>(new array(std::move(*output)));
  }
#endif
  auto output = qwen35_common::swiglu(gate, up);
  return reinterpret_cast<mlx_array*>(new array(std::move(output)));
}

// Fused SwiGLU on a stacked `[..., 2 * I]` gate|up tensor (zero Split copies).
mlx_array* mlx_swiglu_from_stacked(mlx_array* gate_up_handle) {
  if (!gate_up_handle) return nullptr;
  try {
    const auto& gate_up = *reinterpret_cast<array*>(gate_up_handle);
    if (gate_up.ndim() < 1) return nullptr;
    const int64_t last_dim = gate_up.shape(-1);
    if (last_dim < 2 || (last_dim % 2) != 0) return nullptr;
    const int64_t inter = last_dim / 2;
    if (gate_up.size() == 0) {
      Shape out_shape = gate_up.shape();
      out_shape.back() = static_cast<ShapeElem>(inter);
      return reinterpret_cast<mlx_array*>(
          new array(zeros(std::move(out_shape), gate_up.dtype())));
    }
#ifdef MLX_NODE_METAL_ENABLED
    if (auto output = mlx_node_internal::swiglu_from_stacked_metal(gate_up)) {
      return reinterpret_cast<mlx_array*>(new array(std::move(*output)));
    }
#endif
#ifdef MLX_NODE_CUDA_ENABLED
    if (auto output = mlx_node_internal::stacked_gate_bias_cuda(
            gate_up, nullptr, /*is_swiglu=*/true)) {
      return reinterpret_cast<mlx_array*>(new array(std::move(*output)));
    }
#endif
    Shape start_g(gate_up.ndim(), 0);
    Shape end_g = gate_up.shape();
    end_g.back() = static_cast<ShapeElem>(inter);
    Shape start_u(gate_up.ndim(), 0);
    start_u.back() = static_cast<ShapeElem>(inter);
    Shape end_u = gate_up.shape();
    auto slice_g = slice(gate_up, start_g, end_g);
    auto slice_u = slice(gate_up, start_u, end_u);
    auto output = qwen35_common::swiglu(slice_g, slice_u);
    return reinterpret_cast<mlx_array*>(new array(std::move(output)));
  } catch (const std::exception& e) {
    std::cerr << "mlx_swiglu_from_stacked error: " << e.what() << std::endl;
    return nullptr;
  } catch (...) {
    std::cerr << "mlx_swiglu_from_stacked error: unknown exception" << std::endl;
    return nullptr;
  }
}

mlx_array* mlx_swiglu_clamped_compiled(mlx_array* gate_handle,
                                       mlx_array* up_handle,
                                       float limit) {
  if (!(limit > 0.0f)) {
    return mlx_swiglu_compiled(gate_handle, up_handle);
  }
  const auto& gate = *reinterpret_cast<array*>(gate_handle);
  const auto& up = *reinterpret_cast<array*>(up_handle);
  auto dt = mlx::core::result_type({gate, up});
  array lim(limit, dt);
  static auto fn = mlx::core::compile(swiglu_clamped_impl, /*shapeless=*/true);
  auto output = fn({gate, up, lim})[0];
  return reinterpret_cast<mlx_array*>(new array(std::move(output)));
}

mlx_array* mlx_rope_precise_compiled(mlx_array* x_handle,
                                     mlx_array* pos_handle,
                                     mlx_array* inv_freq_handle) {
  const auto& x = *reinterpret_cast<array*>(x_handle);
  const auto& pos = *reinterpret_cast<array*>(pos_handle);
  const auto& inv = *reinterpret_cast<array*>(inv_freq_handle);
  int n = x.shape(0);
  int half = inv.shape(0);
  int h = (x.ndim() == 3) ? x.shape(1) : 1;
  auto xr = reshape(x, {n, h, half, 2});
  auto x0 = squeeze(slice(xr, {0, 0, 0, 0}, {n, h, half, 1}), 3);
  auto x1 = squeeze(slice(xr, {0, 0, 0, 1}, {n, h, half, 2}), 3);
  auto p = reshape(pos, {n, 1, 1});
  auto f = reshape(inv, {1, 1, half});
  static auto fn = mlx::core::compile(rope_precise_impl, /*shapeless=*/true);
  auto outs = fn({x0, x1, p, f});
  auto stacked = stack({outs[0], outs[1]}, -1);
  auto output = reshape(stacked, x.shape());
  return reinterpret_cast<mlx_array*>(new array(std::move(output)));
}

// Fused SwiGLU MLP forward pass
// Combines 5 operations into 1 FFI call:
// 1. gate = x @ w_gate.T
// 2. up = x @ w_up.T
// 3. gate_act = silu(gate) = gate * sigmoid(gate)
// 4. gated = gate_act * up
// 5. output = gated @ w_down.T
mlx_array* mlx_swiglu_mlp_forward(mlx_array* x_handle,
                                   mlx_array* w_gate_handle,
                                   mlx_array* w_up_handle,
                                   mlx_array* w_down_handle) {
  auto x = reinterpret_cast<array*>(x_handle);
  auto w_gate = reinterpret_cast<array*>(w_gate_handle);
  auto w_up = reinterpret_cast<array*>(w_up_handle);
  auto w_down = reinterpret_cast<array*>(w_down_handle);

  // Transpose weights: [out, in] -> [in, out] for matmul
  auto w_gate_t = transpose(*w_gate, {1, 0});
  auto w_up_t = transpose(*w_up, {1, 0});
  auto w_down_t = transpose(*w_down, {1, 0});

  // gate = x @ w_gate.T
  auto gate = matmul(*x, w_gate_t);

  // up = x @ w_up.T
  auto up = matmul(*x, w_up_t);

  // silu(gate) = gate * sigmoid(gate)
  auto gate_act = gate * sigmoid(gate);

  // gated = gate_act * up
  auto gated = gate_act * up;

  // output = gated @ w_down.T
  auto output = matmul(gated, w_down_t);

  return reinterpret_cast<mlx_array*>(new array(std::move(output)));
}

// E39: Stacked SwiGLU MLP. Takes pre-stacked + pre-transposed weights computed
// once at model load (see MLP::finalize_gate_up in transformer/mlp.rs):
//   w_gate_up_t: [hidden, 2*intermediate]  (concatenate then transpose)
//   w_down_t:    [intermediate, hidden]    (transpose)
//
// Saves one of the two MLP matmuls (gate and up fused into one [hidden,
// 2*intermediate] matmul). For Qwen3.5-4B: hidden=2560, intermediate=9216, so
// the fused matmul is x @ W [B,T,2560] @ [2560, 18432]. Lookup of W tile/cache
// is amortized vs the two separate matmuls.
mlx_array* mlx_swiglu_mlp_forward_stacked(mlx_array* x_handle,
                                           mlx_array* w_gate_up_t_handle,
                                           mlx_array* w_down_t_handle) {
  auto x = reinterpret_cast<array*>(x_handle);
  auto w_gate_up_t = reinterpret_cast<array*>(w_gate_up_t_handle);
  auto w_down_t = reinterpret_cast<array*>(w_down_t_handle);

  // x: [B, T, hidden]; w_gate_up_t: [hidden, 2*intermediate]
  auto gate_up = matmul(*x, *w_gate_up_t);  // [B, T, 2*intermediate]

  int intermediate = static_cast<int>(gate_up.shape().back()) / 2;
  int B = static_cast<int>(gate_up.shape()[0]);
  int T = static_cast<int>(gate_up.shape()[1]);

  auto gate = slice(gate_up, {0, 0, 0}, {B, T, intermediate});
  auto up   = slice(gate_up, {0, 0, intermediate}, {B, T, 2 * intermediate});

  // E40: fused swiglu via mlx::core::compile (one Metal kernel for
  // sigmoid(gate)*gate*up). Helper is from mlx_qwen35_common.h.
  auto gated = qwen35_common::swiglu(gate, up);

  // down: gated @ w_down_t
  auto output = matmul(gated, *w_down_t);
  return reinterpret_cast<mlx_array*>(new array(std::move(output)));
}

// Combines: norm -> attention -> residual -> norm -> mlp -> residual
// Reduces ~40 FFI calls to 1 per block
mlx_array* mlx_fused_transformer_block_forward(
    mlx_array* x_handle,
    // Layer norm weights
    mlx_array* input_norm_w_handle,
    mlx_array* post_attn_norm_w_handle,
    // Attention weights
    mlx_array* w_q_handle,
    mlx_array* w_k_handle,
    mlx_array* w_v_handle,
    mlx_array* w_o_handle,
    mlx_array* q_norm_w_handle,  // Can be nullptr
    mlx_array* k_norm_w_handle,  // Can be nullptr
    // MLP weights
    mlx_array* w_gate_handle,
    mlx_array* w_up_handle,
    mlx_array* w_down_handle,
    // Config
    int n_heads,
    int n_kv_heads,
    int head_dim,
    float attn_scale,
    float rope_base,
    int rope_dims,
    float norm_eps,
    float qk_norm_eps,
    bool use_causal,
    int rope_offset) {

  auto x = reinterpret_cast<array*>(x_handle);
  auto input_norm_w = reinterpret_cast<array*>(input_norm_w_handle);
  auto post_attn_norm_w = reinterpret_cast<array*>(post_attn_norm_w_handle);
  auto w_q = reinterpret_cast<array*>(w_q_handle);
  auto w_k = reinterpret_cast<array*>(w_k_handle);
  auto w_v = reinterpret_cast<array*>(w_v_handle);
  auto w_o = reinterpret_cast<array*>(w_o_handle);
  auto w_gate = reinterpret_cast<array*>(w_gate_handle);
  auto w_up = reinterpret_cast<array*>(w_up_handle);
  auto w_down = reinterpret_cast<array*>(w_down_handle);

  // Get input shape
  int batch = static_cast<int>(x->shape()[0]);
  int seq_len = static_cast<int>(x->shape()[1]);

  // === Part 1: Self-Attention ===

  // 1. Input layer norm
  auto normed = fast::rms_norm(*x, std::optional<array>(*input_norm_w), norm_eps, {});

  // 2. Q/K/V projections
  auto w_q_t = transpose(*w_q, {1, 0});
  auto w_k_t = transpose(*w_k, {1, 0});
  auto w_v_t = transpose(*w_v, {1, 0});
  auto w_o_t = transpose(*w_o, {1, 0});

  auto queries = matmul(normed, w_q_t);
  auto keys = matmul(normed, w_k_t);
  auto values = matmul(normed, w_v_t);

  // 3. Reshape to multi-head format
  queries = reshape(queries, {batch, seq_len, n_heads, head_dim});
  keys = reshape(keys, {batch, seq_len, n_kv_heads, head_dim});
  values = reshape(values, {batch, seq_len, n_kv_heads, head_dim});

  // 4. QK normalization
  if (q_norm_w_handle) {
    auto q_norm_w = reinterpret_cast<array*>(q_norm_w_handle);
    queries = fast::rms_norm(queries, std::optional<array>(*q_norm_w), qk_norm_eps, {});
  }
  if (k_norm_w_handle) {
    auto k_norm_w = reinterpret_cast<array*>(k_norm_w_handle);
    keys = fast::rms_norm(keys, std::optional<array>(*k_norm_w), qk_norm_eps, {});
  }

  // 5. Transpose to attention layout
  queries = transpose(queries, {0, 2, 1, 3});
  keys = transpose(keys, {0, 2, 1, 3});
  values = transpose(values, {0, 2, 1, 3});

  // 6. Apply RoPE
  bool traditional = false;
  float rope_scale = 1.0f;
  queries = fast::rope(queries, rope_dims, traditional, std::optional<float>(rope_base), rope_scale, rope_offset, std::nullopt, {});
  keys = fast::rope(keys, rope_dims, traditional, std::optional<float>(rope_base), rope_scale, rope_offset, std::nullopt, {});

  // 7. Scaled dot-product attention
  std::string mask_mode = use_causal && seq_len > 1 ? "causal" : "";
  auto attn_output = fast::scaled_dot_product_attention(queries, keys, values, attn_scale, -1, mask_mode, {}, std::nullopt, false, {});
  {
    CudaGraphsEvalReadLock graphs_eval_lock;
    attn_output.eval();  // Force GPU sync after SDPA to prevent timeout
  }

  // 8. Transpose back and reshape
  attn_output = transpose(attn_output, {0, 2, 1, 3});
  attn_output = reshape(attn_output, {batch, seq_len, n_heads * head_dim});

  // 9. Output projection
  attn_output = matmul(attn_output, w_o_t);

  // 10. Attention residual
  auto h = *x + attn_output;

  // === Part 2: MLP ===

  // 11. Post-attention layer norm
  auto mlp_input = fast::rms_norm(h, std::optional<array>(*post_attn_norm_w), norm_eps, {});

  // 12. MLP (SwiGLU)
  auto w_gate_t = transpose(*w_gate, {1, 0});
  auto w_up_t = transpose(*w_up, {1, 0});
  auto w_down_t = transpose(*w_down, {1, 0});

  auto gate = matmul(mlp_input, w_gate_t);
  auto up = matmul(mlp_input, w_up_t);
  auto gate_act = gate * sigmoid(gate);  // SiLU
  auto gated = gate_act * up;
  auto mlp_output = matmul(gated, w_down_t);

  // 13. MLP residual
  auto output = h + mlp_output;

  return reinterpret_cast<mlx_array*>(new array(std::move(output)));
}
// Fused Q/K/V projection with RoPE for cached attention
// Returns Q, K, V in attention layout (B, n_heads, L, head_dim) with RoPE applied
// This fuses: projection -> reshape -> qk_norm -> transpose -> RoPE
void mlx_fused_attention_qkv(
    mlx_array* x_handle,
    mlx_array* w_q_handle,
    mlx_array* w_k_handle,
    mlx_array* w_v_handle,
    mlx_array* q_norm_w_handle,  // Can be null
    mlx_array* k_norm_w_handle,  // Can be null
    int n_heads,
    int n_kv_heads,
    int head_dim,
    float rope_base,
    int rope_dims,
    float qk_norm_eps,
    int rope_offset,
    mlx_array** q_out,
    mlx_array** k_out,
    mlx_array** v_out
) {
    try {
        auto x = reinterpret_cast<array*>(x_handle);
        auto w_q = reinterpret_cast<array*>(w_q_handle);
        auto w_k = reinterpret_cast<array*>(w_k_handle);
        auto w_v = reinterpret_cast<array*>(w_v_handle);

        int batch = static_cast<int>(x->shape()[0]);
        int seq_len = static_cast<int>(x->shape()[1]);

        // Transpose weights for matmul: (hidden, proj) -> (proj, hidden)
        auto w_q_t = transpose(*w_q);
        auto w_k_t = transpose(*w_k);
        auto w_v_t = transpose(*w_v);

        // 1. Q/K/V projections
        auto queries = matmul(*x, w_q_t);  // (B, L, n_heads * head_dim)
        auto keys = matmul(*x, w_k_t);     // (B, L, n_kv_heads * head_dim)
        auto values = matmul(*x, w_v_t);   // (B, L, n_kv_heads * head_dim)

        // 2. Reshape to multi-head format: (B, L, n_heads, head_dim)
        queries = reshape(queries, {batch, seq_len, n_heads, head_dim});
        keys = reshape(keys, {batch, seq_len, n_kv_heads, head_dim});
        values = reshape(values, {batch, seq_len, n_kv_heads, head_dim});

        // 3. Apply QK normalization BEFORE transpose (matching transformers)
        if (q_norm_w_handle) {
            auto q_norm_w = reinterpret_cast<array*>(q_norm_w_handle);
            queries = mlx::core::fast::rms_norm(queries, *q_norm_w, qk_norm_eps);
        }
        if (k_norm_w_handle) {
            auto k_norm_w = reinterpret_cast<array*>(k_norm_w_handle);
            keys = mlx::core::fast::rms_norm(keys, *k_norm_w, qk_norm_eps);
        }

        // 4. Transpose to attention layout: (B, n_heads, L, head_dim)
        queries = transpose(queries, {0, 2, 1, 3});
        keys = transpose(keys, {0, 2, 1, 3});
        values = transpose(values, {0, 2, 1, 3});

        // 5. Apply RoPE
        queries = mlx::core::fast::rope(queries, rope_dims, false, rope_base, 1.0f, rope_offset);
        keys = mlx::core::fast::rope(keys, rope_dims, false, rope_base, 1.0f, rope_offset);

        *q_out = reinterpret_cast<mlx_array*>(new array(std::move(queries)));
        *k_out = reinterpret_cast<mlx_array*>(new array(std::move(keys)));
        *v_out = reinterpret_cast<mlx_array*>(new array(std::move(values)));
    } catch (const std::exception& e) {
        std::cerr << "mlx_fused_attention_qkv error: " << e.what() << std::endl;
        *q_out = nullptr;
        *k_out = nullptr;
        *v_out = nullptr;
    }
}

// Fused Q/K/V projection with one RoPE offset per batch row.
// Returns Q, K, V in attention layout (B, n_heads, L, head_dim).
void mlx_fused_attention_qkv_with_offsets(
    mlx_array* x_handle,
    mlx_array* w_q_handle,
    mlx_array* w_k_handle,
    mlx_array* w_v_handle,
    mlx_array* q_norm_w_handle,
    mlx_array* k_norm_w_handle,
    int n_heads,
    int n_kv_heads,
    int head_dim,
    float rope_base,
    int rope_dims,
    float qk_norm_eps,
    mlx_array* rope_offsets_handle,
    mlx_array** q_out,
    mlx_array** k_out,
    mlx_array** v_out
) {
    try {
        auto x = reinterpret_cast<array*>(x_handle);
        auto w_q = reinterpret_cast<array*>(w_q_handle);
        auto w_k = reinterpret_cast<array*>(w_k_handle);
        auto w_v = reinterpret_cast<array*>(w_v_handle);
        auto rope_offsets = reinterpret_cast<array*>(rope_offsets_handle);

        int batch = static_cast<int>(x->shape()[0]);
        int seq_len = static_cast<int>(x->shape()[1]);

        auto queries = matmul(*x, transpose(*w_q));
        auto keys = matmul(*x, transpose(*w_k));
        auto values = matmul(*x, transpose(*w_v));

        queries = reshape(queries, {batch, seq_len, n_heads, head_dim});
        keys = reshape(keys, {batch, seq_len, n_kv_heads, head_dim});
        values = reshape(values, {batch, seq_len, n_kv_heads, head_dim});

        if (q_norm_w_handle) {
            auto q_norm_w = reinterpret_cast<array*>(q_norm_w_handle);
            queries = mlx::core::fast::rms_norm(queries, *q_norm_w, qk_norm_eps);
        }
        if (k_norm_w_handle) {
            auto k_norm_w = reinterpret_cast<array*>(k_norm_w_handle);
            keys = mlx::core::fast::rms_norm(keys, *k_norm_w, qk_norm_eps);
        }

        queries = transpose(queries, {0, 2, 1, 3});
        keys = transpose(keys, {0, 2, 1, 3});
        values = transpose(values, {0, 2, 1, 3});

        queries = mlx::core::fast::rope(
            queries, rope_dims, false, std::optional<float>(rope_base),
            1.0f, *rope_offsets, std::nullopt, {});
        keys = mlx::core::fast::rope(
            keys, rope_dims, false, std::optional<float>(rope_base),
            1.0f, *rope_offsets, std::nullopt, {});

        *q_out = reinterpret_cast<mlx_array*>(new array(std::move(queries)));
        *k_out = reinterpret_cast<mlx_array*>(new array(std::move(keys)));
        *v_out = reinterpret_cast<mlx_array*>(new array(std::move(values)));
    } catch (const std::exception& e) {
        std::cerr << "mlx_fused_attention_qkv_with_offsets error: " << e.what() << std::endl;
        *q_out = nullptr;
        *k_out = nullptr;
        *v_out = nullptr;
    }
}

// Fused SDPA + output projection for cached attention
// Takes Q (B, n_heads, L, head_dim) and full cached K/V (B, n_kv_heads, total_len, head_dim)
// Returns output (B, L, hidden_size)
mlx_array* mlx_fused_attention_output(
    mlx_array* q_handle,
    mlx_array* k_handle,
    mlx_array* v_handle,
    mlx_array* w_o_handle,
    int n_heads,
    int head_dim,
    float attn_scale,
    bool use_causal,
    bool eval_attention
) {
    try {
        auto queries = reinterpret_cast<array*>(q_handle);
        auto keys = reinterpret_cast<array*>(k_handle);
        auto values = reinterpret_cast<array*>(v_handle);
        auto w_o = reinterpret_cast<array*>(w_o_handle);

        int batch = static_cast<int>(queries->shape()[0]);
        int q_len = static_cast<int>(queries->shape()[2]);
        int hidden_size = n_heads * head_dim;

        // SDPA - determine mask mode (valid modes: "causal", "array", or "" for none)
        std::string mask_mode = (use_causal && q_len > 1) ? "causal" : "";
        auto attn_output = mlx::core::fast::scaled_dot_product_attention(
            *queries, *keys, *values, attn_scale, -1, mask_mode
        );
        if (eval_attention) {
            CudaGraphsEvalReadLock graphs_eval_lock;
            attn_output.eval();  // Force GPU sync after expensive SDPA to prevent timeout
        }

        // Transpose back: (B, n_heads, L, head_dim) -> (B, L, n_heads, head_dim)
        attn_output = transpose(attn_output, {0, 2, 1, 3});

        // Reshape: (B, L, n_heads, head_dim) -> (B, L, hidden_size)
        attn_output = reshape(attn_output, {batch, q_len, hidden_size});

        // Output projection
        auto w_o_t = transpose(*w_o);
        auto output = matmul(attn_output, w_o_t);

        return reinterpret_cast<mlx_array*>(new array(std::move(output)));
    } catch (const std::exception& e) {
        std::cerr << "mlx_fused_attention_output error: " << e.what() << std::endl;
        return nullptr;
    }
}

// Fused residual-add + RMSNorm: h = x + res (rounded to the compute dtype),
// normed = rms_norm(h) * w. One dispatch replaces the [Add + RMSNorm] pair at
// every post-attention and post-MLP norm site, and the kernel emits BOTH
// outputs so the residual stream stays exact. The element mapping mirrors
// MLX's rms_single_row/rms_looped partitioning (contiguous N_READS chunks
// striding lsize*N_READS, same simd_sum folds), so the result is bit-identical
// to the separate ops at the sizes those kernels serve.
//
// Contract: `x` and `res` are contiguous [rows, AXIS] (or flattened
// equivalents) of the same dtype T in {f32, f16, bf16}; `w` is [AXIS] in T;
// `eps` is a scalar f32 array. Outputs are `h` and `normed`, both [rows, AXIS]
// in T.
extern "C" bool mlx_fused_add_rmsnorm(mlx_array* x_handle,
                                    mlx_array* res_handle,
                                    mlx_array* w_handle,
                                    mlx_array* eps_handle,
                                    mlx_array** out_h,
                                    mlx_array** out_normed) {
  if (!x_handle || !res_handle || !w_handle || !eps_handle || !out_h ||
      !out_normed)
    return false;
  *out_h = nullptr;
  *out_normed = nullptr;
  try {
    const auto& x = *reinterpret_cast<array*>(x_handle);
    const auto& res = *reinterpret_cast<array*>(res_handle);
    const auto& w = *reinterpret_cast<array*>(w_handle);
    const auto& eps = *reinterpret_cast<array*>(eps_handle);
    if (x.ndim() < 1 || res.shape() != x.shape() || w.size() != x.shape(-1) ||
        eps.size() != 1 || eps.dtype() != mlx::core::float32)
      return false;
    // The kernel reads x/res/w at flat row-major offsets.
    if (!x.flags().row_contiguous || !res.flags().row_contiguous ||
        !w.flags().row_contiguous)
      return false;
    const auto dt = x.dtype();
    if (dt != res.dtype() || dt != w.dtype())
      return false;
    if (dt != mlx::core::bfloat16 && dt != mlx::core::float16 &&
        dt != mlx::core::float32)
      return false;
    const int64_t axis64 = x.shape(-1);
    if (axis64 < 1 || axis64 > INT32_MAX)
      return false;
    const int axis = static_cast<int>(axis64);
    const size_t total = x.size();
    if (total == 0 || (total % static_cast<size_t>(axis)) != 0 ||
        res.size() != total)
      return false;
    const size_t rows64 = total / static_cast<size_t>(axis);
    if (rows64 < 1 || rows64 > static_cast<size_t>(INT32_MAX))
      return false;
#ifndef MLX_NODE_CUDA_ENABLED
    if (rows64 > 65535)
      return false;
#endif
    const int rows = static_cast<int>(rows64);
    (void)rows;

#ifdef MLX_NODE_CUDA_ENABLED
    if (auto outs = mlx_node_internal::fused_add_rmsnorm_cuda(x, res, w, eps)) {
      *out_h = reinterpret_cast<mlx_array*>(new array(std::move(outs->first)));
      *out_normed = reinterpret_cast<mlx_array*>(new array(std::move(outs->second)));
      return true;
    }
    return false;
#elif defined(MLX_NODE_METAL_ENABLED)
    if (auto outs = mlx_node_internal::fused_add_rmsnorm_metal(
            x, res, w, eps, rows, axis)) {
      *out_h = reinterpret_cast<mlx_array*>(new array(std::move(outs->first)));
      *out_normed = reinterpret_cast<mlx_array*>(new array(std::move(outs->second)));
      return true;
    }
    return false;
#else
    return false;
#endif
  } catch (const std::exception& e) {
    std::cerr << "mlx_fused_add_rmsnorm error: " << e.what() << std::endl;
    return false;
  } catch (...) {
    std::cerr << "mlx_fused_add_rmsnorm error: unknown exception" << std::endl;
    return false;
  }
}

// Fused sandwich norm boundary:
//   h      = x + rms_norm(delta, w_post, eps_post)
//   normed = rms_norm(h, w_pre, eps_pre)
// Emits both `h` and `normed` in one Metal/CUDA dispatch. Returns `false` on
// contract miss or unsupported backend so callers fall back cleanly.
extern "C" bool mlx_fused_post_norm_add_pre_norm(
    mlx_array* x_handle,
    mlx_array* delta_handle,
    mlx_array* w_post_handle,
    mlx_array* w_pre_handle,
    float eps_post,
    float eps_pre,
    mlx_array** out_h,
    mlx_array** out_normed) {
  if (out_h) *out_h = nullptr;
  if (out_normed) *out_normed = nullptr;
  if (!x_handle || !delta_handle || !w_post_handle || !w_pre_handle ||
      !out_h || !out_normed) {
    return false;
  }
  try {
    const auto& x = *reinterpret_cast<array*>(x_handle);
    const auto& delta = *reinterpret_cast<array*>(delta_handle);
    const auto& w_post = *reinterpret_cast<array*>(w_post_handle);
    const auto& w_pre = *reinterpret_cast<array*>(w_pre_handle);
    if (x.ndim() < 1 || delta.shape() != x.shape() ||
        w_post.size() != static_cast<size_t>(x.shape(-1)) ||
        w_pre.size() != static_cast<size_t>(x.shape(-1)) ||
        !std::isfinite(eps_post) || eps_post < 0.0f ||
        !std::isfinite(eps_pre) || eps_pre < 0.0f) {
      return false;
    }
    const auto dt = x.dtype();
    if (delta.dtype() != dt || w_post.dtype() != dt || w_pre.dtype() != dt) {
      return false;
    }
    if (dt != mlx::core::bfloat16 && dt != mlx::core::float16 &&
        dt != mlx::core::float32) {
      return false;
    }
    const int64_t axis64 = x.shape(-1);
    if (axis64 < 1 || axis64 > INT32_MAX) {
      return false;
    }
    const size_t total = x.size();
    if (total == 0 || (total % static_cast<size_t>(axis64)) != 0 ||
        delta.size() != total) {
      return false;
    }
    const size_t rows64 = total / static_cast<size_t>(axis64);
    if (rows64 < 1 || rows64 > static_cast<size_t>(INT32_MAX)) {
      return false;
    }
    static const bool disable_fused_add_rmsnorm =
        (std::getenv("MLX_DISABLE_FUSED_ADD_RMSNORM") != nullptr);
    if (disable_fused_add_rmsnorm) {
      return false;
    }
#ifdef MLX_NODE_CUDA_ENABLED
    if (auto outs = mlx_node_internal::fused_post_norm_add_pre_norm_cuda(
            x, delta, w_post, w_pre, eps_post, eps_pre)) {
      *out_h = reinterpret_cast<mlx_array*>(new array(std::move(outs->first)));
      *out_normed =
          reinterpret_cast<mlx_array*>(new array(std::move(outs->second)));
      return true;
    }
    return false;
#elif defined(MLX_NODE_METAL_ENABLED)
    if (rows64 > 65535) {
      return false;
    }
    if (auto outs = mlx_node_internal::fused_post_norm_add_pre_norm_metal(
            x, delta, w_post, w_pre, eps_post, eps_pre,
            static_cast<int>(rows64), static_cast<int>(axis64))) {
      *out_h = reinterpret_cast<mlx_array*>(new array(std::move(outs->first)));
      *out_normed =
          reinterpret_cast<mlx_array*>(new array(std::move(outs->second)));
      return true;
    }
    return false;
#else
    return false;
#endif
  } catch (const std::exception& e) {
    std::cerr << "mlx_fused_post_norm_add_pre_norm error: " << e.what()
              << std::endl;
    return false;
  } catch (...) {
    std::cerr << "mlx_fused_post_norm_add_pre_norm error: unknown exception"
              << std::endl;
    return false;
  }
}

extern "C" bool mlx_fused_add_scaled_bias_rmsnorm(
    mlx_array* x_handle,
    mlx_array* delta_handle,
    mlx_array* bias_opt_handle,
    mlx_array* w_handle,
    float eps_f32,
    float res_scale,
    mlx_array** out_h,
    mlx_array** out_normed) {
  if (!x_handle || !delta_handle || !w_handle || !out_h || !out_normed) {
    return false;
  }
  *out_h = nullptr;
  *out_normed = nullptr;
  try {
    const auto& x = *reinterpret_cast<array*>(x_handle);
    const auto& delta = *reinterpret_cast<array*>(delta_handle);
    const array* bias_opt =
        bias_opt_handle ? reinterpret_cast<const array*>(bias_opt_handle) : nullptr;
    const auto& w = *reinterpret_cast<array*>(w_handle);
    if (x.ndim() < 1 || delta.shape() != x.shape() || w.size() != x.shape(-1) ||
        !std::isfinite(eps_f32) || eps_f32 < 0.0f || !std::isfinite(res_scale)) {
      return false;
    }
    const auto dt = x.dtype();
    if (delta.dtype() != dt || w.dtype() != dt) {
      return false;
    }
    if (dt != mlx::core::bfloat16 && dt != mlx::core::float16 &&
        dt != mlx::core::float32) {
      return false;
    }
    if (bias_opt != nullptr &&
        (bias_opt->ndim() != 1 || bias_opt->shape(0) != x.shape(-1) ||
         bias_opt->dtype() != dt)) {
      return false;
    }
    const int64_t axis64 = x.shape(-1);
    if (axis64 < 1 || axis64 > INT32_MAX) {
      return false;
    }
    const size_t total = x.size();
    if (total == 0 || (total % static_cast<size_t>(axis64)) != 0) {
      return false;
    }
    const size_t rows64 = total / static_cast<size_t>(axis64);
    if (rows64 < 1) {
      return false;
    }
    static const bool disable_fused_add_rmsnorm =
        (std::getenv("MLX_DISABLE_FUSED_ADD_RMSNORM") != nullptr);
    if (!disable_fused_add_rmsnorm) {
#ifdef MLX_NODE_CUDA_ENABLED
      if (rows64 <= static_cast<size_t>(INT32_MAX)) {
        if (auto outs = mlx_node_internal::fused_add_scaled_bias_rmsnorm_cuda(
                x, delta, bias_opt, w, eps_f32, res_scale)) {
          *out_h = reinterpret_cast<mlx_array*>(new array(std::move(outs->first)));
          *out_normed = reinterpret_cast<mlx_array*>(new array(std::move(outs->second)));
          return true;
        }
      }
#elif defined(MLX_NODE_METAL_ENABLED)
      if (auto outs = cohere_asr_add_scaled_bias_rmsnorm_metal(
              x, delta, bias_opt, w, eps_f32, res_scale)) {
        *out_h = reinterpret_cast<mlx_array*>(new array(std::move(outs->first)));
        *out_normed = reinterpret_cast<mlx_array*>(new array(std::move(outs->second)));
        return true;
      }
      if (rows64 <= 4096) {
        if (auto outs = mlx_node_internal::fused_add_scaled_bias_rmsnorm_metal(
                x, delta, bias_opt, w, eps_f32, res_scale,
                static_cast<int>(rows64), static_cast<int>(axis64))) {
          *out_h = reinterpret_cast<mlx_array*>(new array(std::move(outs->first)));
          *out_normed = reinterpret_cast<mlx_array*>(new array(std::move(outs->second)));
          return true;
        }
      }
#endif
    }
    array d = bias_opt ? add(delta, *bias_opt) : delta;
    if (res_scale != 1.0f) {
      d = multiply(d, array(res_scale, d.dtype()));
    }
    array h = add(x, d);
    array normed = fast::rms_norm(h, std::optional<array>(w), eps_f32, {});
    *out_h = reinterpret_cast<mlx_array*>(new array(std::move(h)));
    *out_normed = reinterpret_cast<mlx_array*>(new array(std::move(normed)));
    return true;
  } catch (const std::exception& e) {
    std::cerr << "mlx_fused_add_scaled_bias_rmsnorm error: " << e.what() << std::endl;
    return false;
  } catch (...) {
    std::cerr << "mlx_fused_add_scaled_bias_rmsnorm error: unknown exception" << std::endl;
    return false;
  }
}

extern "C" mlx_array* mlx_stacked_gate_bias(
    mlx_array* stacked_handle,
    mlx_array* bias_opt_handle,
    bool is_swiglu) {
  if (!stacked_handle) {
    return nullptr;
  }
  try {
    const auto& stacked = *reinterpret_cast<array*>(stacked_handle);
    const array* bias_opt =
        bias_opt_handle ? reinterpret_cast<const array*>(bias_opt_handle) : nullptr;
    if (stacked.ndim() < 1) {
      return nullptr;
    }
    const int64_t last_dim = stacked.shape(-1);
    if (last_dim < 2 || (last_dim % 2) != 0) {
      return nullptr;
    }
    const int64_t inter = last_dim / 2;
    if (stacked.size() == 0) {
      Shape out_shape = stacked.shape();
      out_shape.back() = static_cast<ShapeElem>(inter);
      return reinterpret_cast<mlx_array*>(
          new array(zeros(std::move(out_shape), stacked.dtype())));
    }
#ifdef MLX_NODE_CUDA_ENABLED
    if (auto out = mlx_node_internal::stacked_gate_bias_cuda(
            stacked, bias_opt, is_swiglu)) {
      return reinterpret_cast<mlx_array*>(new array(std::move(*out)));
    }
#elif defined(MLX_NODE_METAL_ENABLED)
    if (auto out = cohere_asr_stacked_gate_bias_metal(
            stacked, bias_opt, is_swiglu)) {
      return reinterpret_cast<mlx_array*>(new array(std::move(*out)));
    }
    if (auto out = mlx_node_internal::stacked_gate_bias_metal(
            stacked, bias_opt, is_swiglu)) {
      return reinterpret_cast<mlx_array*>(new array(std::move(*out)));
    }
#endif
    array x = bias_opt ? add(stacked, *bias_opt) : stacked;
    Shape start_a(x.ndim(), 0);
    Shape end_a = x.shape();
    end_a.back() = static_cast<ShapeElem>(inter);
    Shape start_b(x.ndim(), 0);
    start_b.back() = static_cast<ShapeElem>(inter);
    Shape end_b = x.shape();
    auto a = slice(x, start_a, end_a);
    auto b = slice(x, start_b, end_b);
    if (is_swiglu) {
      return reinterpret_cast<mlx_array*>(new array(qwen35_common::swiglu(a, b)));
    }
    static auto glu_fn = mlx::core::compile(sigmoid_mul_impl, /*shapeless=*/true);
    return reinterpret_cast<mlx_array*>(new array(glu_fn({b, a})[0]));
  } catch (const std::exception& e) {
    std::cerr << "mlx_stacked_gate_bias error: " << e.what() << std::endl;
    return nullptr;
  } catch (...) {
    std::cerr << "mlx_stacked_gate_bias error: unknown exception" << std::endl;
    return nullptr;
  }
}

mlx_array* mlx_snake_beta(mlx_array* x_handle,
                          mlx_array* alpha_handle,
                          mlx_array* inv_beta_handle) {
  if (!x_handle || !alpha_handle || !inv_beta_handle) return nullptr;
  try {
    const auto& x = *reinterpret_cast<array*>(x_handle);
    const auto& alpha = *reinterpret_cast<array*>(alpha_handle);
    const auto& inv_beta = *reinterpret_cast<array*>(inv_beta_handle);
    if (x.ndim() < 1) return nullptr;
    const int64_t ch = x.shape(-1);
    if (ch < 1 || alpha.size() != static_cast<size_t>(ch) ||
        inv_beta.size() != static_cast<size_t>(ch)) {
      return nullptr;
    }
    if (x.size() == 0) {
      return reinterpret_cast<mlx_array*>(new array(x));
    }
#ifdef MLX_NODE_CUDA_ENABLED
    if (auto out = mlx_node_internal::snake_beta_cuda(x, alpha, inv_beta)) {
      return reinterpret_cast<mlx_array*>(new array(std::move(*out)));
    }
#endif
#ifdef MLX_NODE_METAL_ENABLED
    if (auto out = mlx_node_internal::snake_beta_metal(x, alpha, inv_beta)) {
      return reinterpret_cast<mlx_array*>(new array(std::move(*out)));
    }
#endif
    static auto fn = mlx::core::compile(snake_beta_compiled_impl, /*shapeless=*/true);
    auto a1d = alpha.ndim() == 1 ? alpha : reshape(alpha, {static_cast<ShapeElem>(ch)});
    auto ib1d = inv_beta.ndim() == 1 ? inv_beta : reshape(inv_beta, {static_cast<ShapeElem>(ch)});
    auto out = fn({x, a1d, ib1d})[0];
    return reinterpret_cast<mlx_array*>(new array(std::move(out)));
  } catch (const std::exception& e) {
    std::cerr << "mlx_snake_beta error: " << e.what() << std::endl;
    return nullptr;
  } catch (...) {
    std::cerr << "mlx_snake_beta error: unknown exception" << std::endl;
    return nullptr;
  }
}

mlx_array* mlx_bias_snake_beta(mlx_array* x_handle,
                               mlx_array* bias_handle,
                               mlx_array* alpha_handle,
                               mlx_array* inv_beta_handle) {
  if (!x_handle || !bias_handle || !alpha_handle || !inv_beta_handle) return nullptr;
  try {
    const auto& x = *reinterpret_cast<array*>(x_handle);
    const auto& bias = *reinterpret_cast<array*>(bias_handle);
    const auto& alpha = *reinterpret_cast<array*>(alpha_handle);
    const auto& inv_beta = *reinterpret_cast<array*>(inv_beta_handle);
    if (x.ndim() < 1) return nullptr;
    const int64_t ch = x.shape(-1);
    if (ch < 1 || bias.size() != static_cast<size_t>(ch) ||
        alpha.size() != static_cast<size_t>(ch) ||
        inv_beta.size() != static_cast<size_t>(ch)) {
      return nullptr;
    }
    if (x.size() == 0) {
      auto out_dt = mlx::core::result_type({x, bias});
      return reinterpret_cast<mlx_array*>(
          new array(out_dt == x.dtype() ? x : astype(x, out_dt)));
    }
#ifdef MLX_NODE_CUDA_ENABLED
    if (auto out = mlx_node_internal::bias_snake_beta_cuda(x, bias, alpha, inv_beta)) {
      return reinterpret_cast<mlx_array*>(new array(std::move(*out)));
    }
#endif
#ifdef MLX_NODE_METAL_ENABLED
    if (auto out = mlx_node_internal::bias_snake_beta_metal(x, bias, alpha, inv_beta)) {
      return reinterpret_cast<mlx_array*>(new array(std::move(*out)));
    }
#endif
    static auto fn = mlx::core::compile(bias_snake_beta_compiled_impl, /*shapeless=*/true);
    auto b1d = bias.ndim() == 1 ? bias : reshape(bias, {static_cast<ShapeElem>(ch)});
    auto a1d = alpha.ndim() == 1 ? alpha : reshape(alpha, {static_cast<ShapeElem>(ch)});
    auto ib1d = inv_beta.ndim() == 1 ? inv_beta : reshape(inv_beta, {static_cast<ShapeElem>(ch)});
    auto out = fn({x, b1d, a1d, ib1d})[0];
    return reinterpret_cast<mlx_array*>(new array(std::move(out)));
  } catch (const std::exception& e) {
    std::cerr << "mlx_bias_snake_beta error: " << e.what() << std::endl;
    return nullptr;
  } catch (...) {
    std::cerr << "mlx_bias_snake_beta error: unknown exception" << std::endl;
    return nullptr;
  }
}

bool mlx_add_bias_residual_snake_beta(mlx_array* x_handle,
                                      mlx_array* bias_handle,
                                      mlx_array* residual_handle,
                                      mlx_array* alpha_handle,
                                      mlx_array* inv_beta_handle,
                                      mlx_array** out_h,
                                      mlx_array** out_y) {
  if (out_h) *out_h = nullptr;
  if (out_y) *out_y = nullptr;
  if (!x_handle || !residual_handle || !alpha_handle || !inv_beta_handle ||
      !out_h || !out_y) {
    return false;
  }
  try {
    const auto& x = *reinterpret_cast<array*>(x_handle);
    const auto* bias = bias_handle ? reinterpret_cast<const array*>(bias_handle) : nullptr;
    const auto& residual = *reinterpret_cast<array*>(residual_handle);
    const auto& alpha = *reinterpret_cast<array*>(alpha_handle);
    const auto& inv_beta = *reinterpret_cast<array*>(inv_beta_handle);
    if (x.ndim() < 1 || residual.shape() != x.shape()) return false;
    const int64_t ch = x.shape(-1);
    if (ch < 1 || alpha.size() != static_cast<size_t>(ch) ||
        inv_beta.size() != static_cast<size_t>(ch)) {
      return false;
    }
    if (bias && bias->size() != static_cast<size_t>(ch)) {
      return false;
    }
    if (x.size() == 0) {
      auto out_dt = bias ? mlx::core::result_type({x, *bias, residual})
                         : mlx::core::result_type({x, residual});
      auto empty = out_dt == x.dtype() ? x : astype(x, out_dt);
      *out_h = reinterpret_cast<mlx_array*>(new array(empty));
      *out_y = reinterpret_cast<mlx_array*>(new array(empty));
      return true;
    }
#ifdef MLX_NODE_CUDA_ENABLED
    if (auto outs = mlx_node_internal::add_bias_residual_snake_beta_cuda(
            x, bias, residual, alpha, inv_beta)) {
      *out_h = reinterpret_cast<mlx_array*>(new array(std::move(outs->first)));
      *out_y = reinterpret_cast<mlx_array*>(new array(std::move(outs->second)));
      return true;
    }
#endif
#ifdef MLX_NODE_METAL_ENABLED
    if (auto outs = mlx_node_internal::add_bias_residual_snake_beta_metal(
            x, bias, residual, alpha, inv_beta)) {
      *out_h = reinterpret_cast<mlx_array*>(new array(std::move(outs->first)));
      *out_y = reinterpret_cast<mlx_array*>(new array(std::move(outs->second)));
      return true;
    }
#endif
    auto a1d = alpha.ndim() == 1 ? alpha : reshape(alpha, {static_cast<ShapeElem>(ch)});
    auto ib1d = inv_beta.ndim() == 1 ? inv_beta : reshape(inv_beta, {static_cast<ShapeElem>(ch)});
    std::vector<array> outs;
    if (bias) {
      static auto fn = mlx::core::compile(
          add_bias_residual_snake_beta_compiled_impl, /*shapeless=*/true);
      auto b1d = bias->ndim() == 1 ? *bias : reshape(*bias, {static_cast<ShapeElem>(ch)});
      outs = fn({x, b1d, residual, a1d, ib1d});
    } else {
      static auto fn = mlx::core::compile(
          add_residual_snake_beta_compiled_impl, /*shapeless=*/true);
      outs = fn({x, residual, a1d, ib1d});
    }
    *out_h = reinterpret_cast<mlx_array*>(new array(std::move(outs[0])));
    *out_y = reinterpret_cast<mlx_array*>(new array(std::move(outs[1])));
    return true;
  } catch (const std::exception& e) {
    std::cerr << "mlx_add_bias_residual_snake_beta error: " << e.what() << std::endl;
    return false;
  } catch (...) {
    std::cerr << "mlx_add_bias_residual_snake_beta error: unknown exception" << std::endl;
    return false;
  }
}

mlx_array* mlx_add_bias_residual_snake_beta_only(mlx_array* x_handle,
                                                 mlx_array* bias_handle,
                                                 mlx_array* residual_handle,
                                                 mlx_array* alpha_handle,
                                                 mlx_array* inv_beta_handle) {
  if (!x_handle || !residual_handle || !alpha_handle || !inv_beta_handle) {
    return nullptr;
  }
  try {
    const auto& x = *reinterpret_cast<array*>(x_handle);
    const auto* bias =
        bias_handle ? reinterpret_cast<const array*>(bias_handle) : nullptr;
    const auto& residual = *reinterpret_cast<array*>(residual_handle);
    const auto& alpha = *reinterpret_cast<array*>(alpha_handle);
    const auto& inv_beta = *reinterpret_cast<array*>(inv_beta_handle);
    if (x.ndim() < 1 || residual.shape() != x.shape()) return nullptr;
    const int64_t ch = x.shape(-1);
    if (ch < 1 || alpha.size() != static_cast<size_t>(ch) ||
        inv_beta.size() != static_cast<size_t>(ch)) {
      return nullptr;
    }
    if (bias && bias->size() != static_cast<size_t>(ch)) {
      return nullptr;
    }
    if (x.size() == 0) {
      auto out_dt = bias ? mlx::core::result_type({x, *bias, residual})
                         : mlx::core::result_type({x, residual});
      auto empty = out_dt == x.dtype() ? x : astype(x, out_dt);
      return reinterpret_cast<mlx_array*>(new array(std::move(empty)));
    }
#ifdef MLX_NODE_CUDA_ENABLED
    if (auto out = mlx_node_internal::add_bias_residual_snake_beta_only_cuda(
            x, bias, residual, alpha, inv_beta)) {
      return reinterpret_cast<mlx_array*>(new array(std::move(*out)));
    }
#endif
#ifdef MLX_NODE_METAL_ENABLED
    if (auto outs = mlx_node_internal::add_bias_residual_snake_beta_metal(
            x, bias, residual, alpha, inv_beta)) {
      return reinterpret_cast<mlx_array*>(new array(std::move(outs->second)));
    }
#endif
    auto a1d = alpha.ndim() == 1 ? alpha : reshape(alpha, {static_cast<ShapeElem>(ch)});
    auto ib1d = inv_beta.ndim() == 1 ? inv_beta : reshape(inv_beta, {static_cast<ShapeElem>(ch)});
    std::vector<array> outs;
    if (bias) {
      static auto fn = mlx::core::compile(
          add_bias_residual_snake_beta_compiled_impl, /*shapeless=*/true);
      auto b1d = bias->ndim() == 1 ? *bias : reshape(*bias, {static_cast<ShapeElem>(ch)});
      outs = fn({x, b1d, residual, a1d, ib1d});
    } else {
      static auto fn = mlx::core::compile(
          add_residual_snake_beta_compiled_impl, /*shapeless=*/true);
      outs = fn({x, residual, a1d, ib1d});
    }
    return reinterpret_cast<mlx_array*>(new array(std::move(outs[1])));
  } catch (const std::exception& e) {
    std::cerr << "mlx_add_bias_residual_snake_beta_only error: " << e.what() << std::endl;
    return nullptr;
  } catch (...) {
    std::cerr << "mlx_add_bias_residual_snake_beta_only error: unknown exception" << std::endl;
    return nullptr;
  }
}

bool mlx_fused_add_bias_layernorm(mlx_array* x_handle,
                                  mlx_array* bias_handle,
                                  mlx_array* res_handle,
                                  mlx_array* w_handle,
                                  mlx_array* ln_bias_handle,
                                  float eps_f32,
                                  mlx_array** out_h,
                                  mlx_array** out_normed) {
  if (out_h) *out_h = nullptr;
  if (out_normed) *out_normed = nullptr;
  if (!x_handle || !res_handle || !w_handle || !out_h || !out_normed) {
    return false;
  }
  try {
    const auto& x = *reinterpret_cast<array*>(x_handle);
    const auto* bias = bias_handle ? reinterpret_cast<const array*>(bias_handle) : nullptr;
    const auto& res = *reinterpret_cast<array*>(res_handle);
    const auto& w = *reinterpret_cast<array*>(w_handle);
    const auto* ln_bias = ln_bias_handle ? reinterpret_cast<const array*>(ln_bias_handle) : nullptr;
    if (x.ndim() < 1 || res.shape() != x.shape() ||
        w.ndim() != 1 || w.shape(0) != x.shape(-1) ||
        !std::isfinite(eps_f32) || eps_f32 < 0.0f) {
      return false;
    }
    if (!x.flags().row_contiguous || !res.flags().row_contiguous ||
        !w.flags().row_contiguous) {
      return false;
    }
    const auto dt = x.dtype();
    if (dt != res.dtype() || dt != w.dtype()) {
      return false;
    }
    if (dt != mlx::core::bfloat16 && dt != mlx::core::float16 &&
        dt != mlx::core::float32) {
      return false;
    }
    const int64_t axis64 = x.shape(-1);
    if (axis64 < 1 || axis64 > 4096) {
      return false;
    }
    if (bias && (bias->ndim() != 1 || bias->shape(0) != axis64 ||
                 !bias->flags().row_contiguous || bias->dtype() != dt)) {
      return false;
    }
    if (ln_bias && (ln_bias->ndim() != 1 || ln_bias->shape(0) != axis64 ||
                    !ln_bias->flags().row_contiguous || ln_bias->dtype() != dt)) {
      return false;
    }
    const size_t total = x.size();
    if (total == 0 || (total % static_cast<size_t>(axis64)) != 0 || res.size() != total) {
      return false;
    }
    const size_t rows64 = total / static_cast<size_t>(axis64);
    if (rows64 < 1 || rows64 > static_cast<size_t>(INT32_MAX)) {
      return false;
    }
    const int axis = static_cast<int>(axis64);
    const int rows = static_cast<int>(rows64);
    (void)axis;
    (void)rows;
    (void)bias;
    (void)ln_bias;
#ifdef MLX_NODE_CUDA_ENABLED
    if (auto outs = mlx_node_internal::fused_add_bias_layernorm_cuda(
            x, bias, res, w, ln_bias, eps_f32, rows, axis)) {
      *out_h = reinterpret_cast<mlx_array*>(new array(std::move(outs->first)));
      *out_normed = reinterpret_cast<mlx_array*>(new array(std::move(outs->second)));
      return true;
    }
#endif
#ifdef MLX_NODE_METAL_ENABLED
    if (auto outs = mlx_node_internal::fused_add_bias_layernorm_metal(
            x, bias, res, w, ln_bias, eps_f32, rows, axis)) {
      *out_h = reinterpret_cast<mlx_array*>(new array(std::move(outs->first)));
      *out_normed = reinterpret_cast<mlx_array*>(new array(std::move(outs->second)));
      return true;
    }
#endif
    return false;
  } catch (const std::exception& e) {
    std::cerr << "mlx_fused_add_bias_layernorm error: " << e.what() << std::endl;
    return false;
  } catch (...) {
    std::cerr << "mlx_fused_add_bias_layernorm error: unknown exception" << std::endl;
    return false;
  }
}

bool mlx_causal_transpose_overlap_add(mlx_array* y_handle,
                                      mlx_array* tail_handle,
                                      mlx_array* bias_handle,
                                      mlx_array** out_emit,
                                      mlx_array** out_tail) {
  if (out_emit) *out_emit = nullptr;
  if (out_tail) *out_tail = nullptr;
  if (!y_handle || !out_emit || !out_tail) {
    return false;
  }
  try {
    const auto& y = *reinterpret_cast<array*>(y_handle);
    const auto* tail = tail_handle ? reinterpret_cast<const array*>(tail_handle) : nullptr;
    const auto* bias = bias_handle ? reinterpret_cast<const array*>(bias_handle) : nullptr;
    if (bias != nullptr &&
        (y.ndim() != 5 || bias->ndim() != 1 || bias->shape(0) != y.shape(4))) {
      return false;
    }
    (void)y;
    (void)tail;
    (void)bias;
#ifdef MLX_NODE_CUDA_ENABLED
    if (auto outs = mlx_node_internal::causal_transpose_overlap_add_cuda(y, tail, bias)) {
      *out_emit = reinterpret_cast<mlx_array*>(new array(std::move(outs->first)));
      *out_tail = reinterpret_cast<mlx_array*>(new array(std::move(outs->second)));
      return true;
    }
#endif
#ifdef MLX_NODE_METAL_ENABLED
    if (auto outs = mlx_node_internal::causal_transpose_overlap_add_metal(y, tail, bias)) {
      *out_emit = reinterpret_cast<mlx_array*>(new array(std::move(outs->first)));
      *out_tail = reinterpret_cast<mlx_array*>(new array(std::move(outs->second)));
      return true;
    }
#endif
    return false;
  } catch (const std::exception& e) {
    std::cerr << "mlx_causal_transpose_overlap_add error: " << e.what() << std::endl;
    return false;
  } catch (...) {
    std::cerr << "mlx_causal_transpose_overlap_add error: unknown exception" << std::endl;
    return false;
  }
}

bool mlx_causal_transpose_overlap_add_snake(mlx_array* y_handle,
                                            mlx_array* tail_handle,
                                            mlx_array* bias_handle,
                                            mlx_array* alpha_handle,
                                            mlx_array* inv_alpha_handle,
                                            mlx_array** out_emit,
                                            mlx_array** out_snake,
                                            mlx_array** out_tail) {
  if (out_emit) *out_emit = nullptr;
  if (out_snake) *out_snake = nullptr;
  if (out_tail) *out_tail = nullptr;
  if (!y_handle || !alpha_handle || !inv_alpha_handle || !out_snake ||
      !out_tail) {
    return false;
  }
  try {
    const auto& y = *reinterpret_cast<array*>(y_handle);
    const auto* tail =
        tail_handle ? reinterpret_cast<const array*>(tail_handle) : nullptr;
    const auto* bias =
        bias_handle ? reinterpret_cast<const array*>(bias_handle) : nullptr;
    const auto& alpha = *reinterpret_cast<array*>(alpha_handle);
    const auto& inv_alpha = *reinterpret_cast<array*>(inv_alpha_handle);
    if (y.ndim() != 5 || y.shape(2) != 2) {
      return false;
    }
    const int64_t O = y.shape(4);
    if (O < 1 || alpha.size() != static_cast<size_t>(O) ||
        inv_alpha.size() != static_cast<size_t>(O)) {
      return false;
    }
    if (bias != nullptr && (bias->ndim() != 1 || bias->shape(0) != O)) {
      return false;
    }
    (void)tail;
    (void)bias;
#ifdef MLX_NODE_CUDA_ENABLED
    const bool write_raw_emit = out_emit != nullptr;
    if (auto outs = mlx_node_internal::causal_transpose_overlap_add_snake_cuda(
            y, tail, bias, alpha, inv_alpha, write_raw_emit)) {
      if (write_raw_emit) {
        *out_emit = reinterpret_cast<mlx_array*>(new array(std::move((*outs)[0])));
        *out_snake = reinterpret_cast<mlx_array*>(new array(std::move((*outs)[1])));
        *out_tail = reinterpret_cast<mlx_array*>(new array(std::move((*outs)[2])));
      } else {
        *out_snake = reinterpret_cast<mlx_array*>(new array(std::move((*outs)[0])));
        *out_tail = reinterpret_cast<mlx_array*>(new array(std::move((*outs)[1])));
      }
      return true;
    }
#endif
    return false;
  } catch (const std::exception& e) {
    if (out_emit && *out_emit) {
      delete reinterpret_cast<mlx::core::array*>(*out_emit);
      *out_emit = nullptr;
    }
    if (out_snake && *out_snake) {
      delete reinterpret_cast<mlx::core::array*>(*out_snake);
      *out_snake = nullptr;
    }
    if (out_tail && *out_tail) {
      delete reinterpret_cast<mlx::core::array*>(*out_tail);
      *out_tail = nullptr;
    }
    std::cerr << "mlx_causal_transpose_overlap_add_snake error: " << e.what()
              << std::endl;
    return false;
  } catch (...) {
    if (out_emit && *out_emit) {
      delete reinterpret_cast<mlx::core::array*>(*out_emit);
      *out_emit = nullptr;
    }
    if (out_snake && *out_snake) {
      delete reinterpret_cast<mlx::core::array*>(*out_snake);
      *out_snake = nullptr;
    }
    if (out_tail && *out_tail) {
      delete reinterpret_cast<mlx::core::array*>(*out_tail);
      *out_tail = nullptr;
    }
    std::cerr << "mlx_causal_transpose_overlap_add_snake error: unknown exception"
              << std::endl;
    return false;
  }
}

bool mlx_causal_im2col(mlx_array* input_handle,
                       mlx_array* history_handle,
                       int32_t kernel,
                       int32_t dilation,
                       mlx_array** out_columns,
                       mlx_array** out_next_history) {
  if (out_columns) *out_columns = nullptr;
  if (out_next_history) *out_next_history = nullptr;
  if (!input_handle || !out_columns || !out_next_history) {
    return false;
  }
  try {
    const auto& input = *reinterpret_cast<array*>(input_handle);
    const auto* history = history_handle ? reinterpret_cast<const array*>(history_handle) : nullptr;
    (void)input;
    (void)history;
    (void)kernel;
    (void)dilation;
#ifdef MLX_NODE_CUDA_ENABLED
    if (auto outs = mlx_node_internal::causal_im2col_cuda(input, history, kernel, dilation)) {
      *out_columns = reinterpret_cast<mlx_array*>(new array(std::move(outs->first)));
      *out_next_history = reinterpret_cast<mlx_array*>(new array(std::move(outs->second)));
      return true;
    }
#endif
#ifdef MLX_NODE_METAL_ENABLED
    if (auto outs = mlx_node_internal::causal_im2col_metal(input, history, kernel, dilation)) {
      *out_columns = reinterpret_cast<mlx_array*>(new array(std::move(outs->first)));
      *out_next_history = reinterpret_cast<mlx_array*>(new array(std::move(outs->second)));
      return true;
    }
#endif
    return false;
  } catch (const std::exception& e) {
    std::cerr << "mlx_causal_im2col error: " << e.what() << std::endl;
    return false;
  } catch (...) {
    std::cerr << "mlx_causal_im2col error: unknown exception" << std::endl;
    return false;
  }
}

}  // extern "C"
