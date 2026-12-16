#include "mlx_common.h"
#include "mlx_affine_mixed_qmm.h"
#include "mlx_cohere_asr_metal.h"
#include "mlx_kquant.h"
#include "mlx_portable_qmm.h"
#include "mlx_qwen35_common.h"
#include <limits>
#include <memory>
#include <stdexcept>

// ============================================================================
// FUSED QWEN3 GENERATION
// ============================================================================
// This function implements the ENTIRE generation loop in C++, eliminating
// FFI overhead and matching mlx-lm's async pipelining pattern.

// KV cache chunk size for pre-allocation (matches mlx-lm step=256)
constexpr int KV_CACHE_CHUNK_SIZE = 256;

static array qwen_linear(
    const array& x,
    const array& weight,
    const array* scales,
    const array* biases,
    int group_size,
    int bits,
    const std::string& mode
) {
  if (scales != nullptr) {
    const bool is_sym_q8_g32 =
        (biases == nullptr && mode == "affine" && bits == 8 &&
         group_size == 32);
    if (is_sym_q8_g32) {
      auto s_f32 = astype(*scales, mlx::core::float32);
      auto b_f32 = s_f32 * array(-128.0f, mlx::core::float32);
      auto result = quantized_matmul(
          x, weight, s_f32, std::optional<array>(b_f32), true,
          std::optional<int>(32), std::optional<int>(8), "affine");
      return result.dtype() == x.dtype() ? result : astype(result, x.dtype());
    }
    std::optional<array> quant_biases = biases != nullptr
        ? std::optional<array>(*biases)
        : std::nullopt;
    auto kmode = mlx::core::kquant::parse_mode(mode);
    auto result = kmode
        ? mlx::core::kquant::quantized_matmul(
              x, weight, *scales, quant_biases, true,
              std::optional<int>(group_size), std::optional<int>(bits), *kmode)
        : quantized_matmul(
              x, weight, *scales, quant_biases, true,
              std::optional<int>(group_size), std::optional<int>(bits), mode);
    return result.dtype() == x.dtype() ? result : astype(result, x.dtype());
  }
  return matmul(x, transpose(weight, {1, 0}));
}

// ============================================================================
// Compiled SwiGLU activation
// ============================================================================
// Python's nn.silu uses @mx.compile to fuse sigmoid(x)*x into a single Metal
// kernel. We do the same here for the full SwiGLU: silu(gate) * up.
// This avoids 2 extra memory round-trips per layer (18 layers = 36 saved).

static std::vector<array> swiglu_impl(const std::vector<array>& inputs) {
    const auto& gate = inputs[0];
    const auto& up = inputs[1];
    return {mlx::core::sigmoid(gate) * gate * up};
}

static auto& compiled_swiglu() {
    static auto fn = mlx::core::compile(swiglu_impl, /*shapeless=*/true);
    return fn;
}

// Helper: Apply one transformer block with OPTIMIZED KV cache
// Uses pre-allocated buffers with slice_update for O(N) total instead of O(N²)
/// Transformer block forward with array RoPE offsets for batched generation.
///
/// Unlike the scalar offset version, this uses per-sequence offsets for RoPE
/// and takes the step's left-padding-aware causal mask (nullopt = attend to
/// every cached position). This enables correct generation when group_size > 1.
static array transformer_block_forward_cached(
    const array& x,
    // Weights for this layer
    const array& input_norm_w,
    const array& post_attn_norm_w,
    const array& w_q, const array& w_k, const array& w_v, const array& w_o,
    const array* q_norm_w, const array* k_norm_w,
    const array& w_gate, const array& w_up, const array& w_down,
    const array* const* quant_scales,
    const array* const* quant_biases,
    int quant_group_size, int quant_bits, const std::string& quant_mode,
    // Config
    int n_heads, int n_kv_heads, int head_dim,
    float attn_scale, float rope_base, int rope_dims,
    float norm_eps, float qk_norm_eps,
    // KV cache (in/out) - shared across batch
    std::optional<array>& cached_keys, std::optional<array>& cached_values,
    int& cache_idx,  // Current write position in cache (shared)
    // Batched offsets for RoPE
    const array& rope_offsets,  // [batch] - per-sequence RoPE offsets
    const std::optional<array>& mask  // [batch, 1, seq_len, kv_len] bool, shared by all layers
) {
  int batch = static_cast<int>(x.shape()[0]);
  int seq_len = static_cast<int>(x.shape()[1]);

  // === Self-Attention ===
  auto normed = fast::rms_norm(x, std::optional<array>(input_norm_w), norm_eps, {});

  auto qs = [&](int index) -> const array* {
    return quant_scales == nullptr ? nullptr : quant_scales[index];
  };
  auto qb = [&](int index) -> const array* {
    return quant_biases == nullptr ? nullptr : quant_biases[index];
  };

  auto queries = qwen_linear(
      normed, w_q, qs(0), qb(0), quant_group_size, quant_bits, quant_mode);
  auto keys = qwen_linear(
      normed, w_k, qs(1), qb(1), quant_group_size, quant_bits, quant_mode);
  auto values = qwen_linear(
      normed, w_v, qs(2), qb(2), quant_group_size, quant_bits, quant_mode);

  queries = reshape(queries, {batch, seq_len, n_heads, head_dim});
  keys = reshape(keys, {batch, seq_len, n_kv_heads, head_dim});
  values = reshape(values, {batch, seq_len, n_kv_heads, head_dim});

  // QK normalization (optional)
  if (q_norm_w) {
    queries = fast::rms_norm(queries, std::optional<array>(*q_norm_w), qk_norm_eps, {});
  }
  if (k_norm_w) {
    keys = fast::rms_norm(keys, std::optional<array>(*k_norm_w), qk_norm_eps, {});
  }

  queries = transpose(queries, {0, 2, 1, 3});
  keys = transpose(keys, {0, 2, 1, 3});
  values = transpose(values, {0, 2, 1, 3});
  // Shape: [batch, n_kv_heads, seq_len, head_dim]

  // RoPE with per-sequence position offsets
  // Each batch element may have processed different numbers of real tokens due to left-padding.
  // rope_offsets[b] = number of real tokens processed by batch element b = cache_idx - left_padding[b]
  //
  // For example, with cache_idx=14:
  // - Batch 0 (left_padding=0): rope_offset = 14 (14 real tokens)
  // - Batch 2 (left_padding=2): rope_offset = 12 (12 real tokens)
  //
  // We use the array overload of fast::rope to apply different offsets per batch element.
  bool traditional = false;
  float rope_scale = 1.0f;
  queries = fast::rope(queries, rope_dims, traditional, std::optional<float>(rope_base), rope_scale, rope_offsets, std::nullopt, {});
  keys = fast::rope(keys, rope_dims, traditional, std::optional<float>(rope_base), rope_scale, rope_offsets, std::nullopt, {});

  // === KV Cache Update (shared buffer, batch write) ===
  int new_idx = cache_idx + seq_len;

  if (!cached_keys.has_value()) {
    // First call: allocate initial buffer
    int initial_capacity = ((seq_len + KV_CACHE_CHUNK_SIZE - 1) / KV_CACHE_CHUNK_SIZE) * KV_CACHE_CHUNK_SIZE;
    initial_capacity = std::max(initial_capacity, KV_CACHE_CHUNK_SIZE);

    auto buffer_shape = Shape{batch, n_kv_heads, initial_capacity, head_dim};
    cached_keys = zeros(buffer_shape, keys.dtype());
    cached_values = zeros(buffer_shape, values.dtype());

    // Insert initial keys/values at cache_idx
    cached_keys = slice_update(*cached_keys, keys, Shape{0, 0, cache_idx, 0}, Shape{batch, n_kv_heads, new_idx, head_dim});
    cached_values = slice_update(*cached_values, values, Shape{0, 0, cache_idx, 0}, Shape{batch, n_kv_heads, new_idx, head_dim});
  } else {
    // Subsequent calls: check if we need to expand buffer
    int current_capacity = static_cast<int>(cached_keys->shape()[2]);
    if (new_idx > current_capacity) {
      int new_capacity = ((new_idx + KV_CACHE_CHUNK_SIZE - 1) / KV_CACHE_CHUNK_SIZE) * KV_CACHE_CHUNK_SIZE;
      auto new_shape = Shape{batch, n_kv_heads, new_capacity, head_dim};

      auto new_k_buffer = zeros(new_shape, cached_keys->dtype());
      auto new_v_buffer = zeros(new_shape, cached_values->dtype());

      // Copy existing data
      new_k_buffer = slice_update(new_k_buffer, *cached_keys, {0, 0, 0, 0}, cached_keys->shape());
      new_v_buffer = slice_update(new_v_buffer, *cached_values, {0, 0, 0, 0}, cached_values->shape());

      cached_keys = new_k_buffer;
      cached_values = new_v_buffer;
    }

    // Insert new keys/values
    cached_keys = slice_update(*cached_keys, keys, Shape{0, 0, cache_idx, 0}, Shape{batch, n_kv_heads, new_idx, head_dim});
    cached_values = slice_update(*cached_values, values, Shape{0, 0, cache_idx, 0}, Shape{batch, n_kv_heads, new_idx, head_dim});
  }

  // Get valid keys/values up to new_idx
  auto keys_valid = slice(*cached_keys, {0, 0, 0, 0}, {batch, n_kv_heads, new_idx, head_dim});
  auto values_valid = slice(*cached_values, {0, 0, 0, 0}, {batch, n_kv_heads, new_idx, head_dim});

  // Update cache_idx for next call
  cache_idx = new_idx;

  // MLX SDPA: mask where true = attend (keep), false = mask out
  // NOTE: Do NOT call eval() here - this is called per-layer and would destroy pipelining
  auto attn_output = fast::scaled_dot_product_attention(queries, keys_valid, values_valid, attn_scale, -1, "", mask, std::nullopt, false, {});

  attn_output = transpose(attn_output, {0, 2, 1, 3});
  attn_output = reshape(attn_output, {batch, seq_len, n_heads * head_dim});
  attn_output = qwen_linear(attn_output, w_o, qs(3), qb(3), quant_group_size, quant_bits, quant_mode);

  auto h = x + attn_output;

  // === MLP ===
  auto mlp_input = fast::rms_norm(h, std::optional<array>(post_attn_norm_w), norm_eps, {});
  auto gate = qwen_linear(
      mlp_input, w_gate, qs(4), qb(4), quant_group_size, quant_bits, quant_mode);
  auto up = qwen_linear(
      mlp_input, w_up, qs(5), qb(5), quant_group_size, quant_bits, quant_mode);
  auto activated = compiled_swiglu()({gate, up})[0];
  auto mlp_output = qwen_linear(activated, w_down, qs(6), qb(6), quant_group_size, quant_bits, quant_mode);

  auto output = h + mlp_output;
  // NOTE: Do NOT call eval() or synchronize() here - it would be called 28 times per forward!
  // MLX uses lazy evaluation and syncs are handled at appropriate boundaries
  return output;
}



// ============================================================================
// BATCHED FORWARD STEP - True batch generation with array RoPE offsets
// ============================================================================
// This function performs batched forward passes with per-sequence RoPE offsets,
// enabling true parallel batch generation with left-padded sequences.
// Uses BatchKVCache semantics where each sequence can have different offsets.

/// Create a batched causal attention mask that respects left-padding.
///
/// Handles both prefill (seq_len > 1) and decode (seq_len = 1) phases:
/// - Prefill: Creates triangular causal mask where each query attends to positions [left_pad..query_pos]
/// - Decode: Creates single-row mask where query attends to all valid cached positions
///
/// IMPORTANT: Padding positions (q_pos < left_padding) get a special mask that allows
/// them to attend only to position 0 (themselves or other padding), preventing NaN from
/// softmax(all -inf). This doesn't affect output quality since padding positions are ignored.
///
/// Returns: [batch, 1, seq_len, kv_len] boolean mask (true = attend, false = mask)
static array create_batched_causal_mask(
    const array& left_padding,  // [batch] - padding for each sequence
    int seq_len,                // Current query sequence length
    int kv_len,                 // Total KV cache length (cache_idx + seq_len)
    int cache_idx               // Current cache write position (where new tokens start)
) {
    int batch = static_cast<int>(left_padding.shape()[0]);

    // Create KV position indices: [1, 1, 1, kv_len]
    auto kv_positions = arange(0, kv_len, mlx::core::int32);
    kv_positions = reshape(kv_positions, {1, 1, 1, kv_len});

    // Create query positions: [1, 1, seq_len, 1]
    // For prefill (cache_idx=0): query positions are [0, 1, ..., seq_len-1]
    // For decode (seq_len=1): query position is [cache_idx]
    auto q_positions = arange(cache_idx, cache_idx + seq_len, mlx::core::int32);
    q_positions = reshape(q_positions, {1, 1, seq_len, 1});

    // Left padding expanded: [batch, 1, 1, 1]
    auto left_pad = reshape(left_padding, {batch, 1, 1, 1});

    // Mask out positions before left_padding (padded positions)
    // valid_kv = kv_positions >= left_padding
    auto valid_kv = greater_equal(kv_positions, left_pad);

    // Causal constraint: each query can attend to KV positions <= its own position
    // This creates a triangular mask for prefill and a single-row mask for decode
    auto causal_mask = less_equal(kv_positions, q_positions);

    // Combined mask: both valid (not padded) AND causal
    auto mask = logical_and(valid_kv, causal_mask);

    // CRITICAL: For padding query positions (q_pos < left_padding), the mask would be all-false,
    // causing softmax(all -inf) = NaN. To prevent this, let padding queries attend to position 0.
    // This produces a valid softmax output for padding positions (which are ignored anyway).
    //
    // is_padding_query[b, 1, q, 1] = (q_positions < left_pad[b])
    // For q_pos < left_pad: allow attending to kv_pos=0 to avoid NaN
    auto is_padding_query = less(q_positions, left_pad);  // [batch, 1, seq_len, 1]
    auto kv_pos_zero = equal(kv_positions, array(0));     // [1, 1, 1, kv_len] - true only at pos 0
    auto padding_fallback = logical_and(is_padding_query, kv_pos_zero);  // [batch, 1, seq_len, kv_len]
    mask = logical_or(mask, padding_fallback);

    // Broadcast to [batch, 1, seq_len, kv_len] for SDPA
    // The batch dimension broadcasts from left_pad, seq_len from q_positions
    mask = broadcast_to(mask, {batch, 1, seq_len, kv_len});

    return mask;
}


// =============================================================================
// Fused Multimodal Rotary Position Embedding (mRoPE)
// =============================================================================
// Replaces ~38 individual graph ops per call with a single fused operation.
// Called once per transformer layer (28x per decode step), saving ~1000 graph nodes.
//
// Equivalent Python:
//   mrope_section = cumsum(mrope_section * 2)[:-1]
//   cos = concat([m[i%3] for i,m in enumerate(split(cos, mrope_section, -1))], -1)
//   sin = concat([m[i%3] for i,m in enumerate(split(sin, mrope_section, -1))], -1)
//   q_embed = q * cos + rotate_half(q) * sin
//   k_embed = k * cos + rotate_half(k) * sin

// Helper: rotate_half - split last dim in half, negate second half, concatenate reversed
static array rotate_half_impl(const array& x) {
    int ndim = x.ndim();
    ShapeElem last_dim = x.shape(ndim - 1);
    ShapeElem half = last_dim / 2;

    // Build start/end vectors for slice along last axis only
    // slice(array, start, end) where start/end have one entry per dimension
    Shape start_x1(ndim, 0);
    Shape end_x1(x.shape().begin(), x.shape().end());
    end_x1[ndim - 1] = half;

    Shape start_x2(ndim, 0);
    start_x2[ndim - 1] = half;
    Shape end_x2(x.shape().begin(), x.shape().end());

    auto x1 = slice(x, start_x1, end_x1);
    auto x2 = slice(x, start_x2, end_x2);

    // Negate x2 and concatenate: [-x2, x1]
    auto neg_x2 = -x2;
    return concatenate({neg_x2, x1}, ndim - 1);
}

// ============================================================================
// PaddleOCR-VL Fused Forward Pass
// ============================================================================
// Implements the full ERNIE language model forward pass in C++ to eliminate
// ~1400 NAPI FFI calls per decode step, reducing them to ~6.
// Uses mRoPE (multimodal rotary position embedding) instead of standard RoPE.

// Helper: compute mRoPE cos/sin from inv_freq and position_ids
// inv_freq: [1, 1, half_dim, 1], position_ids: [3, batch, seq_len]
// Returns (cos, sin) each [3, batch, seq_len, head_dim]
static std::pair<array, array> compute_mrope_cos_sin(
    const array& inv_freq,
    const array& position_ids,
    int head_dim
) {
    int batch = static_cast<int>(position_ids.shape(1));
    int seq_len = static_cast<int>(position_ids.shape(2));
    int half_dim = head_dim / 2;

    // Broadcast inv_freq to [3, batch, half_dim, 1]
    auto inv_freq_expanded = broadcast_to(inv_freq, {3, batch, half_dim, 1});

    // position_ids: [3, batch, seq_len] -> [3, batch, 1, seq_len]
    auto pos_expanded = astype(reshape(position_ids, {3, batch, 1, seq_len}), mlx::core::float32);

    // freqs = inv_freq @ position_ids -> [3, batch, half_dim, seq_len]
    auto freqs = matmul(inv_freq_expanded, pos_expanded);

    // Transpose to [3, batch, seq_len, half_dim]
    freqs = transpose(freqs, {0, 1, 3, 2});

    // Double the freqs: [3, batch, seq_len, head_dim]
    auto emb = concatenate({freqs, freqs}, -1);

    return {cos(emb), sin(emb)};
}

// Pre-compute sectioned mRoPE cos/sin from raw cos/sin [3, batch, seq_len, head_dim]
// Returns cos_final, sin_final: [batch, 1, seq_len, head_dim] ready for direct multiply
static std::pair<array, array> compute_mrope_sectioned(
    const array& cos_in,
    const array& sin_in,
    const int* mrope_section
) {
    int b0 = mrope_section[0] * 2;
    int b1 = b0 + mrope_section[1] * 2;

    int batch = static_cast<int>(cos_in.shape(1));
    int seq_len = static_cast<int>(cos_in.shape(2));
    int head_dim_full = static_cast<int>(cos_in.shape(3));

    Shape split_indices = {(ShapeElem)b0, (ShapeElem)b1};

    auto cos_parts = split(cos_in, split_indices, -1);
    auto sin_parts = split(sin_in, split_indices, -1);

    std::vector<array> cos_selected, sin_selected;
    for (int i = 0; i < 3; i++) {
        ShapeElem sec_dim = cos_parts[i].shape(3);
        auto ci = slice(cos_parts[i],
                       {(ShapeElem)i, 0, 0, 0},
                       {(ShapeElem)(i + 1), (ShapeElem)batch, (ShapeElem)seq_len, sec_dim});
        auto si = slice(sin_parts[i],
                       {(ShapeElem)i, 0, 0, 0},
                       {(ShapeElem)(i + 1), (ShapeElem)batch, (ShapeElem)seq_len, sec_dim});
        cos_selected.push_back(squeeze(ci, 0));
        sin_selected.push_back(squeeze(si, 0));
    }

    auto cos_final = reshape(concatenate(cos_selected, -1), {batch, 1, seq_len, head_dim_full});
    auto sin_final = reshape(concatenate(sin_selected, -1), {batch, 1, seq_len, head_dim_full});

    return {cos_final, sin_final};
}

// Apply pre-computed mRoPE cos/sin to Q and K
// q, k: [batch, n_heads, seq_len, head_dim]
// cos_final, sin_final: [batch, 1, seq_len, head_dim] (already sectioned)
static std::pair<array, array> apply_mrope_paddleocr(
    const array& q,
    const array& k,
    const array& cos_final,
    const array& sin_final
) {
    auto q_embed = q * cos_final + rotate_half_impl(q) * sin_final;
    auto k_embed = k * cos_final + rotate_half_impl(k) * sin_final;
    return {q_embed, k_embed};
}

// Helper: single PaddleOCR-VL transformer block forward with KV cache
// Takes pre-sectioned cos/sin (no per-layer splitting) and pre-transposed weights
static array paddleocr_vl_block_forward_cached(
    const array& x,
    const array& input_norm_w,
    const array& post_attn_norm_w,
    // Pre-transposed weight matrices [out, in] -> [in, out]
    const array& w_q_t, const array& w_k_t, const array& w_v_t, const array& w_o_t,
    const array& w_gate_t, const array& w_up_t, const array& w_down_t,
    int n_heads, int n_kv_heads, int head_dim,
    float attn_scale, float norm_eps,
    // Pre-sectioned mRoPE: [batch, 1, seq_len, head_dim]
    const array& cos_final, const array& sin_final,
    std::optional<array>& cached_keys, std::optional<array>& cached_values,
    int& cache_idx
) {
    int batch = static_cast<int>(x.shape(0));
    int seq_len = static_cast<int>(x.shape(1));

    // Self-Attention
    auto normed = fast::rms_norm(x, std::optional<array>(input_norm_w), norm_eps, {});

    auto queries = matmul(normed, w_q_t);
    auto keys = matmul(normed, w_k_t);
    auto values = matmul(normed, w_v_t);

    // Reshape + transpose to [batch, n_heads, seq_len, head_dim]
    queries = transpose(reshape(queries, {batch, seq_len, n_heads, head_dim}), {0, 2, 1, 3});
    keys = transpose(reshape(keys, {batch, seq_len, n_kv_heads, head_dim}), {0, 2, 1, 3});
    values = transpose(reshape(values, {batch, seq_len, n_kv_heads, head_dim}), {0, 2, 1, 3});

    // Apply pre-sectioned mRoPE (just multiply, no splitting)
    auto [q_rotated, k_rotated] = apply_mrope_paddleocr(queries, keys, cos_final, sin_final);

    // KV Cache Update
    int new_idx = cache_idx + seq_len;

    if (!cached_keys.has_value()) {
        int initial_capacity = ((seq_len + KV_CACHE_CHUNK_SIZE - 1) / KV_CACHE_CHUNK_SIZE) * KV_CACHE_CHUNK_SIZE;
        initial_capacity = std::max(initial_capacity, KV_CACHE_CHUNK_SIZE);

        auto buffer_shape = Shape{batch, n_kv_heads, initial_capacity, head_dim};
        cached_keys = zeros(buffer_shape, k_rotated.dtype());
        cached_values = zeros(buffer_shape, values.dtype());

        cached_keys = slice_update(*cached_keys, k_rotated, Shape{0, 0, cache_idx, 0}, Shape{batch, n_kv_heads, new_idx, head_dim});
        cached_values = slice_update(*cached_values, values, Shape{0, 0, cache_idx, 0}, Shape{batch, n_kv_heads, new_idx, head_dim});
    } else {
        int current_capacity = static_cast<int>(cached_keys->shape()[2]);
        if (new_idx > current_capacity) {
            int new_capacity = ((new_idx + KV_CACHE_CHUNK_SIZE - 1) / KV_CACHE_CHUNK_SIZE) * KV_CACHE_CHUNK_SIZE;
            auto new_shape = Shape{batch, n_kv_heads, new_capacity, head_dim};
            auto new_k_buffer = zeros(new_shape, cached_keys->dtype());
            auto new_v_buffer = zeros(new_shape, cached_values->dtype());
            new_k_buffer = slice_update(new_k_buffer, *cached_keys, {0, 0, 0, 0}, cached_keys->shape());
            new_v_buffer = slice_update(new_v_buffer, *cached_values, {0, 0, 0, 0}, cached_values->shape());
            cached_keys = new_k_buffer;
            cached_values = new_v_buffer;
        }
        cached_keys = slice_update(*cached_keys, k_rotated, Shape{0, 0, cache_idx, 0}, Shape{batch, n_kv_heads, new_idx, head_dim});
        cached_values = slice_update(*cached_values, values, Shape{0, 0, cache_idx, 0}, Shape{batch, n_kv_heads, new_idx, head_dim});
    }

    auto keys_valid = slice(*cached_keys, {0, 0, 0, 0}, {batch, n_kv_heads, new_idx, head_dim});
    auto values_valid = slice(*cached_values, {0, 0, 0, 0}, {batch, n_kv_heads, new_idx, head_dim});
    cache_idx = new_idx;

    // SDPA: causal for prefill, no mask for decode
    auto attn_output = (seq_len > 1)
        ? fast::scaled_dot_product_attention(q_rotated, keys_valid, values_valid, attn_scale, -1, "causal", std::nullopt, std::nullopt, false, {})
        : fast::scaled_dot_product_attention(q_rotated, keys_valid, values_valid, attn_scale, -1, "", std::nullopt, std::nullopt, false, {});

    // Output projection + residual
    attn_output = transpose(attn_output, {0, 2, 1, 3});
    attn_output = reshape(attn_output, {batch, seq_len, n_heads * head_dim});
    attn_output = matmul(attn_output, w_o_t);
    auto h = x + attn_output;

    // MLP (SwiGLU) + residual
    auto mlp_input = fast::rms_norm(h, std::optional<array>(post_attn_norm_w), norm_eps, {});

    auto gate = matmul(mlp_input, w_gate_t);
    auto up = matmul(mlp_input, w_up_t);
    auto activated = compiled_swiglu()({gate, up})[0];
    auto mlp_output = matmul(activated, w_down_t);

    return h + mlp_output;
}

// Helper: single PaddleOCR-VL transformer block forward with KV cache + batched mask
// Like paddleocr_vl_block_forward_cached but uses create_batched_causal_mask for
// left-padding-aware attention masking needed during batched decode.
static array paddleocr_vl_block_forward_batched(
    const array& x,
    const array& input_norm_w,
    const array& post_attn_norm_w,
    const array& w_q_t, const array& w_k_t, const array& w_v_t, const array& w_o_t,
    const array& w_gate_t, const array& w_up_t, const array& w_down_t,
    int n_heads, int n_kv_heads, int head_dim,
    float attn_scale, float norm_eps,
    const array& cos_final, const array& sin_final,
    std::optional<array>& cached_keys, std::optional<array>& cached_values,
    int& cache_idx,
    const array& left_padding
) {
    int batch = static_cast<int>(x.shape(0));
    int seq_len = static_cast<int>(x.shape(1));

    // Self-Attention
    auto normed = fast::rms_norm(x, std::optional<array>(input_norm_w), norm_eps, {});

    auto queries = matmul(normed, w_q_t);
    auto keys = matmul(normed, w_k_t);
    auto values = matmul(normed, w_v_t);

    queries = transpose(reshape(queries, {batch, seq_len, n_heads, head_dim}), {0, 2, 1, 3});
    keys = transpose(reshape(keys, {batch, seq_len, n_kv_heads, head_dim}), {0, 2, 1, 3});
    values = transpose(reshape(values, {batch, seq_len, n_kv_heads, head_dim}), {0, 2, 1, 3});

    // Apply pre-sectioned mRoPE
    auto [q_rotated, k_rotated] = apply_mrope_paddleocr(queries, keys, cos_final, sin_final);

    // KV Cache Update
    int prev_cache_idx = cache_idx;
    int new_idx = cache_idx + seq_len;

    if (!cached_keys.has_value()) {
        int initial_capacity = ((seq_len + KV_CACHE_CHUNK_SIZE - 1) / KV_CACHE_CHUNK_SIZE) * KV_CACHE_CHUNK_SIZE;
        initial_capacity = std::max(initial_capacity, KV_CACHE_CHUNK_SIZE);

        auto buffer_shape = Shape{batch, n_kv_heads, initial_capacity, head_dim};
        cached_keys = zeros(buffer_shape, k_rotated.dtype());
        cached_values = zeros(buffer_shape, values.dtype());

        cached_keys = slice_update(*cached_keys, k_rotated, Shape{0, 0, cache_idx, 0}, Shape{batch, n_kv_heads, new_idx, head_dim});
        cached_values = slice_update(*cached_values, values, Shape{0, 0, cache_idx, 0}, Shape{batch, n_kv_heads, new_idx, head_dim});
    } else {
        int current_capacity = static_cast<int>(cached_keys->shape()[2]);
        if (new_idx > current_capacity) {
            int new_capacity = ((new_idx + KV_CACHE_CHUNK_SIZE - 1) / KV_CACHE_CHUNK_SIZE) * KV_CACHE_CHUNK_SIZE;
            auto new_shape = Shape{batch, n_kv_heads, new_capacity, head_dim};
            auto new_k_buffer = zeros(new_shape, cached_keys->dtype());
            auto new_v_buffer = zeros(new_shape, cached_values->dtype());
            new_k_buffer = slice_update(new_k_buffer, *cached_keys, {0, 0, 0, 0}, cached_keys->shape());
            new_v_buffer = slice_update(new_v_buffer, *cached_values, {0, 0, 0, 0}, cached_values->shape());
            cached_keys = new_k_buffer;
            cached_values = new_v_buffer;
        }
        cached_keys = slice_update(*cached_keys, k_rotated, Shape{0, 0, cache_idx, 0}, Shape{batch, n_kv_heads, new_idx, head_dim});
        cached_values = slice_update(*cached_values, values, Shape{0, 0, cache_idx, 0}, Shape{batch, n_kv_heads, new_idx, head_dim});
    }

    auto keys_valid = slice(*cached_keys, {0, 0, 0, 0}, {batch, n_kv_heads, new_idx, head_dim});
    auto values_valid = slice(*cached_values, {0, 0, 0, 0}, {batch, n_kv_heads, new_idx, head_dim});
    cache_idx = new_idx;

    // Create left-padding-aware attention mask
    auto mask = create_batched_causal_mask(left_padding, seq_len, new_idx, prev_cache_idx);
    auto attn_output = fast::scaled_dot_product_attention(q_rotated, keys_valid, values_valid, attn_scale, -1, "", mask, std::nullopt, false, {});

    // Output projection + residual
    attn_output = transpose(attn_output, {0, 2, 1, 3});
    attn_output = reshape(attn_output, {batch, seq_len, n_heads * head_dim});
    attn_output = matmul(attn_output, w_o_t);
    auto h = x + attn_output;

    // MLP (SwiGLU) + residual
    auto mlp_input = fast::rms_norm(h, std::optional<array>(post_attn_norm_w), norm_eps, {});
    auto gate = matmul(mlp_input, w_gate_t);
    auto up = matmul(mlp_input, w_up_t);
    auto activated = compiled_swiglu()({gate, up})[0];
    auto mlp_output = matmul(activated, w_down_t);

    return h + mlp_output;
}

// ============================================================================
// Public FFI functions
// ============================================================================

// The Tiled64 K-quant mode `mode` ("q4k@t64") resolved at `bits`, when its
// 8-row call takes the tensor-op tier for (n, k) on this device.
namespace {
std::optional<mlx::core::kquant::Mode> lane_tier_mode(const char* mode, int bits, int n, int k) {
    if (!mode)
        return std::nullopt;
    auto parsed = mlx::core::kquant::parse_mode_layout(mode);
    if (!parsed || parsed->layout != mlx::core::kquant::Layout::Tiled64)
        return std::nullopt;
    auto resolved = mlx::core::kquant::resolve_mode(parsed->mode, bits);
    if (mlx::core::kquant::is_affine(resolved) ||
        !mlx::core::kquant::lane_tier_available(resolved, n, k))
        return std::nullopt;
    return resolved;
}
}  // namespace

extern "C" {


// ============================================================================
// FUSED FORWARD STEP - Single FFI call per token
// ============================================================================
// This function performs ONE forward pass (embedding -> all layers -> logits)
// in a single C++ call, eliminating FFI overhead from the hot path.
//
// For a model with 28 layers, this reduces FFI calls from ~300 to 1 per token!

void mlx_qwen3_forward_step(
    // Input
    mlx_array* input_ids_handle,        // [batch, seq_len]

    // Model weights
    mlx_array* embedding_weight_handle, // [vocab, hidden]
    mlx_array* const* layer_weights,    // [num_layers * 11]
    mlx_array* const* layer_quant_scales, // [num_layers * 7] or null
    mlx_array* const* layer_quant_biases, // [num_layers * 7] or null
    mlx_array* embedding_quant_scales,  // null for dense embedding/head
    mlx_array* embedding_quant_biases,  // nullable for non-affine modes
    int quant_group_size,
    int quant_bits,
    const char* quant_mode,
    int num_layers,
    mlx_array* final_norm_weight_handle,
    mlx_array* lm_head_weight_handle,   // null if tied
    bool tie_word_embeddings,

    // Model config
    int hidden_size, int num_heads, int num_kv_heads, int head_dim,
    float rope_theta, float norm_eps,

    // KV cache inputs (null for prefill without cache)
    mlx_array* const* kv_keys_in,       // [num_layers] or null
    mlx_array* const* kv_values_in,     // [num_layers] or null
    int cache_idx_in,                   // Shared cache write position

    // Array offsets for batched generation
    mlx_array* rope_offsets_handle,     // [batch] - per-sequence RoPE offsets
    mlx_array* left_padding_handle,     // [batch] left padding; null = no row padded, one-token step unmasked

    // Outputs (caller must free)
    mlx_array** out_logits,             // [batch, seq_len, vocab]
    mlx_array** out_kv_keys,            // [num_layers] new key arrays
    mlx_array** out_kv_values,          // [num_layers] new value arrays
    int* out_cache_idx                  // Updated write position
) {
    auto& input_ids = *reinterpret_cast<array*>(input_ids_handle);
    auto& embedding_weight = *reinterpret_cast<array*>(embedding_weight_handle);
    auto& final_norm_w = *reinterpret_cast<array*>(final_norm_weight_handle);
    auto& rope_offsets = *reinterpret_cast<array*>(rope_offsets_handle);
    array* lm_head_w = lm_head_weight_handle ? reinterpret_cast<array*>(lm_head_weight_handle) : nullptr;
    array* embedding_scales = embedding_quant_scales
        ? reinterpret_cast<array*>(embedding_quant_scales) : nullptr;
    array* embedding_biases = embedding_quant_biases
        ? reinterpret_cast<array*>(embedding_quant_biases) : nullptr;
    std::string quant_mode_str(quant_mode ? quant_mode : "affine");

    float attn_scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    int rope_dims = head_dim;

    int batch = static_cast<int>(input_ids.shape()[0]);
    int seq_len = static_cast<int>(input_ids.shape()[1]);

    // Null left_padding runs a one-token step with no mask. Unmasked GQA
    // 8/12/16 decode at 8192+ keys takes the fork's gqa 2-pass SDPA kernel,
    // which sums keys in another order than the masked kernel, so a caller
    // that must keep its bytes for such heads passes an array. Every masked
    // step builds the mask once: all layers share one write position.
    std::optional<array> mask;
    if (left_padding_handle != nullptr || seq_len > 1) {
        array left_padding = left_padding_handle != nullptr
            ? *reinterpret_cast<array*>(left_padding_handle)
            : zeros({batch}, mlx::core::int32);
        mask = create_batched_causal_mask(left_padding, seq_len, cache_idx_in + seq_len, cache_idx_in);
    }

    // Initialize KV cache state with per-layer cache indices
    std::vector<std::optional<array>> kv_keys(num_layers);
    std::vector<std::optional<array>> kv_values(num_layers);
    std::vector<int> cache_indices(num_layers, cache_idx_in);

    if (kv_keys_in != nullptr && kv_values_in != nullptr) {
        for (int i = 0; i < num_layers; i++) {
            if (kv_keys_in[i] != nullptr) {
                kv_keys[i] = *reinterpret_cast<array*>(kv_keys_in[i]);
            }
            if (kv_values_in[i] != nullptr) {
                kv_values[i] = *reinterpret_cast<array*>(kv_values_in[i]);
            }
        }
    }

    // Embedding lookup
    auto hidden = [&]() {
        if (embedding_scales == nullptr) {
            return take(embedding_weight, input_ids, 0);
        }
        auto gathered_weight = take(embedding_weight, input_ids, 0);
        auto gathered_scales = take(*embedding_scales, input_ids, 0);
        const bool is_sym_q8_g32 =
            embedding_biases == nullptr && quant_mode_str == "affine" &&
            quant_bits == 8 && quant_group_size == 32;
        if (is_sym_q8_g32) {
            auto s_f32 = astype(gathered_scales, mlx::core::float32);
            auto b_f32 = s_f32 * array(-128.0f, mlx::core::float32);
            auto emb = dequantize(
                gathered_weight, s_f32, std::optional<array>(b_f32),
                std::optional<int>(32), std::optional<int>(8), "affine");
            if (emb.dtype() != final_norm_w.dtype()) {
                emb = astype(emb, final_norm_w.dtype());
            }
            return emb;
        }
        std::optional<array> gathered_biases = embedding_biases != nullptr
            ? std::optional<array>(take(*embedding_biases, input_ids, 0))
            : std::nullopt;
        if (auto kmode = mlx::core::kquant::parse_mode(quant_mode_str)) {
            return mlx::core::kquant::dequantize(
                gathered_weight, gathered_scales, gathered_biases,
                std::optional<int>(quant_group_size),
                std::optional<int>(quant_bits), *kmode, std::nullopt);
        }
        return dequantize(
            gathered_weight, gathered_scales, gathered_biases,
            std::optional<int>(quant_group_size), std::optional<int>(quant_bits),
            quant_mode_str);
    }();

    // Process each layer with array offsets
    for (int i = 0; i < num_layers; i++) {
        // Extract weights for this layer (11 weights per layer)
        int base = i * 11;
        auto& input_norm_w = *reinterpret_cast<array*>(layer_weights[base + 0]);
        auto& post_attn_norm_w = *reinterpret_cast<array*>(layer_weights[base + 1]);
        auto& w_q = *reinterpret_cast<array*>(layer_weights[base + 2]);
        auto& w_k = *reinterpret_cast<array*>(layer_weights[base + 3]);
        auto& w_v = *reinterpret_cast<array*>(layer_weights[base + 4]);
        auto& w_o = *reinterpret_cast<array*>(layer_weights[base + 5]);
        array* q_norm_w = layer_weights[base + 6] ? reinterpret_cast<array*>(layer_weights[base + 6]) : nullptr;
        array* k_norm_w = layer_weights[base + 7] ? reinterpret_cast<array*>(layer_weights[base + 7]) : nullptr;
        auto& w_gate = *reinterpret_cast<array*>(layer_weights[base + 8]);
        auto& w_up = *reinterpret_cast<array*>(layer_weights[base + 9]);
        auto& w_down = *reinterpret_cast<array*>(layer_weights[base + 10]);
        const array* scales[7] = {};
        const array* biases[7] = {};
        if (layer_quant_scales != nullptr) {
            int quant_base = i * 7;
            for (int j = 0; j < 7; j++) {
                scales[j] = layer_quant_scales[quant_base + j]
                    ? reinterpret_cast<array*>(layer_quant_scales[quant_base + j]) : nullptr;
                biases[j] = layer_quant_biases != nullptr && layer_quant_biases[quant_base + j]
                    ? reinterpret_cast<array*>(layer_quant_biases[quant_base + j]) : nullptr;
            }
        }

        // Each layer has its own cache index (all start at same value, advance independently)
        hidden = transformer_block_forward_cached(
            hidden,
            input_norm_w, post_attn_norm_w,
            w_q, w_k, w_v, w_o, q_norm_w, k_norm_w,
            w_gate, w_up, w_down,
            layer_quant_scales == nullptr ? nullptr : scales,
            layer_quant_biases == nullptr ? nullptr : biases,
            quant_group_size, quant_bits, quant_mode_str,
            num_heads, num_kv_heads, head_dim,
            attn_scale, rope_theta, rope_dims,
            norm_eps, norm_eps,
            kv_keys[i], kv_values[i], cache_indices[i],
            rope_offsets, mask);
    }

    // Final normalization
    hidden = fast::rms_norm(hidden, std::optional<array>(final_norm_w), norm_eps, {});

    // LM head and store output
    // NOTE: Do NOT call eval() or synchronize() here - MLX uses lazy evaluation
    // and the Rust code handles synchronization when needed (e.g., for sampling)
    if (tie_word_embeddings) {
        auto logits = qwen_linear(
            hidden, embedding_weight, embedding_scales, embedding_biases,
            quant_group_size, quant_bits, quant_mode_str);
        *out_logits = reinterpret_cast<mlx_array*>(new array(std::move(logits)));
    } else {
        auto logits = matmul(hidden, transpose(*lm_head_w, {1, 0}));
        *out_logits = reinterpret_cast<mlx_array*>(new array(std::move(logits)));
    }

    // Output KV caches
    for (int i = 0; i < num_layers; i++) {
        if (kv_keys[i].has_value()) {
            out_kv_keys[i] = reinterpret_cast<mlx_array*>(new array(std::move(*kv_keys[i])));
        } else {
            out_kv_keys[i] = nullptr;
        }
        if (kv_values[i].has_value()) {
            out_kv_values[i] = reinterpret_cast<mlx_array*>(new array(std::move(*kv_values[i])));
        } else {
            out_kv_values[i] = nullptr;
        }
    }

    // Output updated cache index (all layers should have same value)
    *out_cache_idx = cache_indices[0];
}

// ============================================================================
// FUSED QWEN3 DECODE PLAN + STEP (opaque weight plan + fused Metal kernels)
// ============================================================================
// Pre-stacks QKV and Gate+Up projections, pre-transposes dense weights, caches
// eps_scalar, and uses fused add_rmsnorm, qk_norm_rope, in-place kv_store_rows,
// and compiled SwiGLU inside a single C++ step. Supports both input_ids (ASR)
// and input_embeds (TTS Talker), dense and quantized weights, and optional
// out_hidden / out_logits with last_token_only slicing before final_norm.

struct mlx_qwen3_fused_plan;
struct mlx_qwen3_tts_predictor_plan;
struct mlx_cohere_asr_encoder_plan;
struct mlx_cohere_asr_decoder_plan;

extern "C" bool mlx_fused_add_rmsnorm(mlx_array* x_handle,
                                      mlx_array* res_handle,
                                      mlx_array* w_handle,
                                      mlx_array* eps_handle,
                                      mlx_array** out_h,
                                      mlx_array** out_normed);
extern "C" bool mlx_fused_add_scaled_bias_rmsnorm(
    mlx_array* x_handle,
    mlx_array* delta_handle,
    mlx_array* bias_opt_handle,
    mlx_array* w_handle,
    float eps_f32,
    float res_scale,
    mlx_array** out_h,
    mlx_array** out_normed);
extern "C" mlx_array* mlx_stacked_gate_bias(
    mlx_array* stacked_handle,
    mlx_array* bias_opt_handle,
    bool is_swiglu);
extern "C" bool mlx_qk_norm_rope(mlx_array* q_handle, mlx_array* k_handle,
                                 mlx_array* wq_handle, mlx_array* wk_handle,
                                 mlx_array* offsets_handle, float eps,
                                 float base, float scale, int32_t rope_dims,
                                 mlx_array** out_q, mlx_array** out_k);
extern "C" bool mlx_kv_store_rows(int32_t tensors, mlx_array* const* dst,
                                  mlx_array* const* src,
                                  const int32_t* offsets, mlx_array** out);
extern "C" mlx_array* mlx_array_sample_logits_with_key(mlx_array* handle,
                                                       mlx_array* key_handle,
                                                       float temperature,
                                                       int32_t top_k,
                                                       float top_p);

}  // extern "C" — close briefly for C++ plan definitions

#ifdef MLX_NODE_METAL_ENABLED
namespace mlx_node_internal {
std::optional<mlx::core::array> swiglu_from_stacked_metal(
    const mlx::core::array& gate_up);
}  // namespace mlx_node_internal

extern "C" {
mlx_array* mlx_inkling2_q8_sym_matmul_bf16(mlx_array* x_ptr,
                                           mlx_array* w_q8_ptr,
                                           mlx_array* scales_f16_ptr,
                                           bool output_f32);
}  // extern "C"
#endif

#ifdef MLX_NODE_CUDA_ENABLED
namespace mlx_node_internal {
std::optional<mlx::core::array> fused_gate_binary_cuda(
    const mlx::core::array& gate,
    const mlx::core::array& value,
    bool is_swiglu);
}  // namespace mlx_node_internal

extern "C" {
mlx_array* mlx_bf16_gemm_few_cuda(mlx_array* x_handle, mlx_array* w_handle);
mlx_array* mlx_affine_q8_few_cuda(mlx_array* x_handle,
                                  mlx_array* w_handle,
                                  mlx_array* scales_handle,
                                  mlx_array* biases_handle);
mlx_array* mlx_qwen4_q8_prefill_cuda(mlx_array* x_h,
                                     mlx_array* w_h,
                                     mlx_array* scales_h,
                                     mlx_array* biases_h,
                                     int32_t gs_shift,
                                     bool general_bias);
mlx_array* mlx_affine_q8_g64_few_cuda(mlx_array* x_handle,
                                      mlx_array* w_handle,
                                      mlx_array* scales_handle,
                                      mlx_array* biases_handle);
mlx_array* mlx_affine_q4_g64_few_cuda(mlx_array* x_handle,
                                      mlx_array* w_handle,
                                      mlx_array* scales_handle,
                                      mlx_array* biases_handle);
bool mlx_qk_norm_rope_cuda(mlx_array* q,
                           mlx_array* k,
                           mlx_array* q_weight,
                           mlx_array* k_weight,
                           mlx_array* offsets,
                           float eps,
                           float rope_base,
                           float rope_scale,
                           int32_t rope_dims,
                           mlx_array** out_q,
                           mlx_array** out_k);
bool mlx_qk_norm_rope_kv_store_positions_cuda(mlx_array* q_handle,
                                              mlx_array* k_handle,
                                              mlx_array* v_handle,
                                              mlx_array* q_norm_w_handle,
                                              mlx_array* k_norm_w_handle,
                                              mlx_array* k_cache_handle,
                                              mlx_array* v_cache_handle,
                                              mlx_array* positions_handle,
                                              int32_t offset,
                                              float eps,
                                              int32_t rope_dims,
                                              float rope_base,
                                              float rope_scale,
                                              bool precise_f32,
                                              mlx_array** out_q,
                                              mlx_array** out_k_cache,
                                              mlx_array** out_v_cache);
}  // extern "C"
#endif

namespace {

struct FusedLinearWeight {
  array weight;
  std::optional<array> weight_nk;
  std::optional<array> scales;
  std::optional<array> biases;
  std::optional<array> linear_bias;
  bool is_dense_transposed = false;
};

struct FusedQwen3Layer {
  array input_norm_w;
  array post_attn_norm_w;
  std::optional<array> q_norm_w;
  std::optional<array> k_norm_w;

  bool qkv_stacked = false;
  std::optional<FusedLinearWeight> w_qkv;
  std::optional<FusedLinearWeight> w_q;
  std::optional<FusedLinearWeight> w_k;
  std::optional<FusedLinearWeight> w_v;

  FusedLinearWeight w_o;

  bool gate_up_stacked = false;
  std::optional<FusedLinearWeight> w_gate_up;
  std::optional<FusedLinearWeight> w_gate;
  std::optional<FusedLinearWeight> w_up;

  FusedLinearWeight w_down;
};

FusedLinearWeight make_single_linear(const array& w,
                                     const array* scales,
                                     const array* biases,
                                     const array* linear_bias = nullptr,
                                     std::vector<array>* to_eval = nullptr) {
  std::optional<array> lb =
      linear_bias ? std::optional<array>(*linear_bias) : std::nullopt;
  if (lb.has_value() && to_eval != nullptr && !lb->is_available()) {
    to_eval->push_back(*lb);
  }
  if (scales != nullptr) {
    if (to_eval != nullptr) {
      if (!w.is_available()) to_eval->push_back(w);
      if (!scales->is_available()) to_eval->push_back(*scales);
      if (biases && !biases->is_available()) to_eval->push_back(*biases);
    }
    return FusedLinearWeight{
        w,
        std::nullopt,
        std::optional<array>(*scales),
        biases ? std::optional<array>(*biases) : std::nullopt,
        std::move(lb),
        /*is_dense_transposed=*/false,
    };
  }
  if (to_eval != nullptr && !w.is_available()) {
    to_eval->push_back(w);
  }
  auto wt = transpose(w, {1, 0});
  if (to_eval != nullptr) {
    to_eval->push_back(wt);
  }
  return FusedLinearWeight{
      std::move(wt),
      std::optional<array>(w),
      std::nullopt,
      std::nullopt,
      std::move(lb),
      /*is_dense_transposed=*/true,
  };
}

bool can_stack_linears(const std::vector<const array*>& ws,
                       const std::vector<const array*>& ss,
                       const std::vector<const array*>& bs,
                       bool is_tiled_kquant) {
  if (ws.empty()) return false;
  const bool any_quant = std::any_of(ss.begin(), ss.end(),
                                     [](const array* p) { return p != nullptr; });
  const bool all_quant = std::all_of(ss.begin(), ss.end(),
                                     [](const array* p) { return p != nullptr; });
  if (any_quant != all_quant) return false;
  if (all_quant && is_tiled_kquant) return false;

  const auto dt = ws[0]->dtype();
  if (ws[0]->ndim() != 2) return false;
  const auto in_dim = ws[0]->shape(1);
  for (size_t i = 1; i < ws.size(); ++i) {
    if (ws[i]->ndim() != 2 || ws[i]->dtype() != dt || ws[i]->shape(1) != in_dim) {
      return false;
    }
  }
  if (all_quant) {
    const auto s_dt = ss[0]->dtype();
    if (ss[0]->ndim() != 2) return false;
    const auto s_in = ss[0]->shape(1);
    const bool any_bias = std::any_of(bs.begin(), bs.end(),
                                      [](const array* p) { return p != nullptr; });
    const bool all_bias = std::all_of(bs.begin(), bs.end(),
                                      [](const array* p) { return p != nullptr; });
    if (any_bias != all_bias) return false;
    for (size_t i = 1; i < ss.size(); ++i) {
      if (ss[i]->ndim() != 2 || ss[i]->dtype() != s_dt || ss[i]->shape(1) != s_in) {
        return false;
      }
    }
    if (all_bias) {
      const auto b_dt = bs[0]->dtype();
      if (bs[0]->ndim() != 2) return false;
      const auto b_in = bs[0]->shape(1);
      for (size_t i = 1; i < bs.size(); ++i) {
        if (bs[i]->ndim() != 2 || bs[i]->dtype() != b_dt || bs[i]->shape(1) != b_in) {
          return false;
        }
      }
    }
  }
  return true;
}

FusedLinearWeight make_stacked_linear(const std::vector<const array*>& ws,
                                      const std::vector<const array*>& ss,
                                      const std::vector<const array*>& bs,
                                      std::vector<array>& to_eval) {
  std::vector<array> w_list;
  w_list.reserve(ws.size());
  for (const auto* p : ws) w_list.push_back(*p);
  auto stacked_w = concatenate(w_list, 0);
  to_eval.push_back(stacked_w);

  if (ss[0] != nullptr) {
    std::vector<array> s_list;
    s_list.reserve(ss.size());
    for (const auto* p : ss) s_list.push_back(*p);
    auto stacked_s = concatenate(s_list, 0);
    to_eval.push_back(stacked_s);

    std::optional<array> stacked_b = std::nullopt;
    if (bs[0] != nullptr) {
      std::vector<array> b_list;
      b_list.reserve(bs.size());
      for (const auto* p : bs) b_list.push_back(*p);
      stacked_b = concatenate(b_list, 0);
      to_eval.push_back(*stacked_b);
    }
    return FusedLinearWeight{
        std::move(stacked_w),
        std::nullopt,
        std::move(stacked_s),
        std::move(stacked_b),
        std::nullopt,
        /*is_dense_transposed=*/false,
    };
  }

  // Dense: keep evaluated zero-copy transposed view over contiguous stacked_w
  // so Metal takes the fast gemv_t path without a redundant transpose node,
  // while weight_nk retains the row-contiguous [N, K] array for CUDA GEMM.
  auto stacked_wt = transpose(stacked_w, {1, 0});
  to_eval.push_back(stacked_wt);
  return FusedLinearWeight{
      std::move(stacked_wt),
      std::optional<array>(std::move(stacked_w)),
      std::nullopt,
      std::nullopt,
      std::nullopt,
      /*is_dense_transposed=*/true,
  };
}

array run_fused_linear(const array& x,
                       const FusedLinearWeight& lw,
                       int group_size,
                       int bits,
                       const std::string& mode) {
  const bool is_sym_q8_g32 =
      (mode == "affine" && bits == 8 && group_size == 32 &&
       !lw.biases.has_value());
  array out = [&]() -> array {
#ifdef MLX_NODE_CUDA_ENABLED
    if (mlx::core::default_device() == mlx::core::Device::gpu &&
        x.dtype() == mlx::core::bfloat16 && x.ndim() >= 2) {
      const int K = x.shape(-1);
      const int64_t M = (K > 0) ? (static_cast<int64_t>(x.size()) / K) : 0;
      mlx_array* cuda_out = nullptr;
      if (lw.scales.has_value()) {
        // Match `Linear::forward`: when a separate additive linear bias is
        // present and MLX's `quantized_matmul` promotes above `x.dtype()`
        // (e.g. BF16 activation + FP16/FP32 sidecar), keep the promoted FP32
        // result through bias addition instead of early-rounding to BF16 in
        // the CUDA few-row kernels.
        const bool promotes_before_bias =
            lw.linear_bias.has_value() &&
            (lw.scales->dtype() != x.dtype() ||
             (lw.biases.has_value() && lw.biases->dtype() != x.dtype()));
        if (!promotes_before_bias) {
          if (mode == "affine" && bits == 8 && group_size == 32 &&
              (lw.biases.has_value() || is_sym_q8_g32)) {
            if (M >= 1 && M <= 32 && K >= 32 && (K % 32) == 0) {
              cuda_out = mlx_affine_q8_few_cuda(
                  reinterpret_cast<mlx_array*>(const_cast<array*>(&x)),
                  reinterpret_cast<mlx_array*>(const_cast<array*>(&lw.weight)),
                  reinterpret_cast<mlx_array*>(const_cast<array*>(&*lw.scales)),
                  lw.biases.has_value()
                      ? reinterpret_cast<mlx_array*>(
                            const_cast<array*>(&*lw.biases))
                      : nullptr);
            } else if (is_sym_q8_g32 && M > 32 && M <= 65535 &&
                       lw.scales->dtype() == mlx::core::float16 && K >= 32 &&
                       (K % 32) == 0 && lw.weight.ndim() == 2 &&
                       lw.weight.shape(0) >= 2 &&
                       (lw.weight.shape(0) & 1) == 0) {
              cuda_out = mlx_qwen4_q8_prefill_cuda(
                  reinterpret_cast<mlx_array*>(const_cast<array*>(&x)),
                  reinterpret_cast<mlx_array*>(const_cast<array*>(&lw.weight)),
                  reinterpret_cast<mlx_array*>(const_cast<array*>(&*lw.scales)),
                  nullptr,
                  /*gs_shift=*/-1,
                  /*general_bias=*/false);
            }
          } else if (mode == "affine" && bits == 8 && group_size == 64 &&
                     lw.biases.has_value() && M >= 1 && M <= 8 && K >= 64 &&
                     (K % 64) == 0) {
            cuda_out = mlx_affine_q8_g64_few_cuda(
                reinterpret_cast<mlx_array*>(const_cast<array*>(&x)),
                reinterpret_cast<mlx_array*>(const_cast<array*>(&lw.weight)),
                reinterpret_cast<mlx_array*>(const_cast<array*>(&*lw.scales)),
                reinterpret_cast<mlx_array*>(const_cast<array*>(&*lw.biases)));
          } else if (mode == "affine" && bits == 4 && group_size == 64 &&
                     M >= 1 && M <= 32 && K >= 1024 && (K % 256) == 0 &&
                     lw.weight.ndim() == 2 && (lw.weight.shape(0) % 16) == 0 &&
                     lw.biases.has_value() &&
                     lw.scales->dtype() == mlx::core::bfloat16 &&
                     lw.biases->dtype() == mlx::core::bfloat16) {
            cuda_out = mlx_affine_q4_g64_few_cuda(
                reinterpret_cast<mlx_array*>(const_cast<array*>(&x)),
                reinterpret_cast<mlx_array*>(const_cast<array*>(&lw.weight)),
                reinterpret_cast<mlx_array*>(const_cast<array*>(&*lw.scales)),
                reinterpret_cast<mlx_array*>(const_cast<array*>(&*lw.biases)));
          }
        }
      } else if (lw.weight_nk.has_value() &&
                 lw.weight_nk->dtype() == mlx::core::bfloat16 &&
                 lw.weight_nk->flags().row_contiguous && M >= 1 && M <= 32 &&
                 K >= 512 && (K % 16) == 0 &&
                 (M >= 2 || lw.weight_nk->shape(0) >= 32768)) {
        cuda_out = mlx_bf16_gemm_few_cuda(
            reinterpret_cast<mlx_array*>(const_cast<array*>(&x)),
            reinterpret_cast<mlx_array*>(const_cast<array*>(&*lw.weight_nk)));
      }
      if (cuda_out != nullptr) {
        std::unique_ptr<array> ptr(reinterpret_cast<array*>(cuda_out));
        return std::move(*ptr);
      }
    }
#endif
#ifdef MLX_NODE_METAL_ENABLED
    if (mlx::core::default_device() == mlx::core::Device::gpu &&
        is_sym_q8_g32 && x.dtype() == mlx::core::bfloat16 && x.ndim() >= 2 &&
        lw.scales.has_value() && lw.scales->dtype() == mlx::core::float16 &&
        lw.weight.ndim() == 2) {
      const bool promotes_before_bias =
          lw.linear_bias.has_value() && lw.scales->dtype() != x.dtype();
      if (!promotes_before_bias) {
        const int K = x.shape(-1);
        const int64_t M = (K > 0) ? (static_cast<int64_t>(x.size()) / K) : 0;
        if (M >= 9 && M <= 2048 && K >= 32 && (K % 32) == 0) {
          array x_2d = (x.ndim() == 2)
              ? x
              : reshape(x, {static_cast<ShapeElem>(M), static_cast<ShapeElem>(K)});
          mlx_array* metal_out = mlx_inkling2_q8_sym_matmul_bf16(
              reinterpret_cast<mlx_array*>(&x_2d),
              reinterpret_cast<mlx_array*>(const_cast<array*>(&lw.weight)),
              reinterpret_cast<mlx_array*>(const_cast<array*>(&*lw.scales)),
              /*output_f32=*/false);
          if (metal_out != nullptr) {
            std::unique_ptr<array> ptr(reinterpret_cast<array*>(metal_out));
            if (x.ndim() == 2) {
              return std::move(*ptr);
            }
            Shape out_shape = x.shape();
            out_shape.back() = lw.weight.shape(0);
            return reshape(std::move(*ptr), out_shape);
          }
        }
      }
    }
#endif
    if (lw.scales.has_value()) {
      if (is_sym_q8_g32) {
        auto s_f32 = astype(*lw.scales, mlx::core::float32);
        auto b_f32 = s_f32 * array(-128.0f, mlx::core::float32);
        return quantized_matmul(
            x, lw.weight, s_f32, std::optional<array>(b_f32), true,
            std::optional<int>(32), std::optional<int>(8), "affine");
      }
      auto kmode = mlx::core::kquant::parse_mode_layout(mode);
      return kmode
          ? mlx::core::kquant::quantized_matmul(
                x, lw.weight, *lw.scales, lw.biases, true,
                std::optional<int>(group_size), std::optional<int>(bits),
                kmode->mode, {}, kmode->layout)
          : quantized_matmul(
                x, lw.weight, *lw.scales, lw.biases, true,
                std::optional<int>(group_size), std::optional<int>(bits), mode);
    }
    return lw.is_dense_transposed ? matmul(x, lw.weight)
                                  : matmul(x, transpose(lw.weight, {1, 0}));
  }();
  if (lw.linear_bias.has_value()) {
    out = out + *lw.linear_bias;
  }
  // Match `Linear::forward`: retain QMM's promoted precision (e.g. FP32 on
  // mixed BF16 activation + FP16 sidecar) through the additive linear bias,
  // then cast back to activation dtype at the projection boundary.
  if (lw.scales.has_value() && out.dtype() != x.dtype()) {
    out = astype(out, x.dtype());
  }
  return out;
}

bool fused_add_rmsnorm_disabled() {
  static const bool disabled =
      (std::getenv("MLX_DISABLE_FUSED_ADD_RMSNORM") != nullptr);
  return disabled;
}

std::pair<array, array> fused_add_rmsnorm_pair(const array& x,
                                               const array& res,
                                               const array& w,
                                               const array& eps_scalar,
                                               float eps_f32) {
  if (!fused_add_rmsnorm_disabled()) {
    mlx_array* out_h = nullptr;
    mlx_array* out_normed = nullptr;
    const bool ok = mlx_fused_add_rmsnorm(
        reinterpret_cast<mlx_array*>(const_cast<array*>(&x)),
        reinterpret_cast<mlx_array*>(const_cast<array*>(&res)),
        reinterpret_cast<mlx_array*>(const_cast<array*>(&w)),
        reinterpret_cast<mlx_array*>(const_cast<array*>(&eps_scalar)),
        &out_h,
        &out_normed);
    if (ok && out_h && out_normed) {
      std::unique_ptr<array> h_ptr(reinterpret_cast<array*>(out_h));
      std::unique_ptr<array> n_ptr(reinterpret_cast<array*>(out_normed));
      return {std::move(*h_ptr), std::move(*n_ptr)};
    }
    if (out_h) delete reinterpret_cast<array*>(out_h);
    if (out_normed) delete reinterpret_cast<array*>(out_normed);
  }
  auto h = x + res;
  auto normed = fast::rms_norm(h, std::optional<array>(w), eps_f32, {});
  return {std::move(h), std::move(normed)};
}

array run_swiglu_from_stacked(const array& gate_up, int intermediate_size) {
#ifdef MLX_NODE_METAL_ENABLED
  if (auto out = mlx_node_internal::swiglu_from_stacked_metal(gate_up)) {
    return std::move(*out);
  }
#endif
  Shape start_g(gate_up.ndim(), 0);
  Shape end_g = gate_up.shape();
  end_g.back() = static_cast<ShapeElem>(intermediate_size);
  Shape start_u(gate_up.ndim(), 0);
  start_u.back() = static_cast<ShapeElem>(intermediate_size);
  Shape end_u = gate_up.shape();
  auto gate = slice(gate_up, start_g, end_g);
  auto up = slice(gate_up, start_u, end_u);
#ifdef MLX_NODE_CUDA_ENABLED
  if (auto out = mlx_node_internal::fused_gate_binary_cuda(gate, up, true)) {
    return std::move(*out);
  }
#endif
  return qwen35_common::swiglu(gate, up);
}

void eval_in_chunks(std::vector<array>& arrays) {
  std::vector<array> pending;
  pending.reserve(arrays.size());
  for (auto& a : arrays) {
    if (!a.is_available()) {
      pending.push_back(a);
    }
  }
  if (pending.empty()) {
    return;
  }
  CudaGraphsEvalReadLock graphs_eval_lock;
  constexpr size_t kChunk = 64;
  for (size_t off = 0; off < pending.size(); off += kChunk) {
    const size_t end = std::min(off + kChunk, pending.size());
    std::vector<array> chunk(pending.begin() + static_cast<ptrdiff_t>(off),
                             pending.begin() + static_cast<ptrdiff_t>(end));
    mlx::core::eval(std::move(chunk));
  }
}

}  // namespace

struct mlx_qwen3_fused_plan {
  std::optional<array> embedding_weight;
  std::optional<array> embedding_scales;
  std::optional<array> embedding_biases;
  std::vector<FusedQwen3Layer> layers;
  array final_norm_w;
  std::optional<FusedLinearWeight> lm_head;
  array eps_scalar;
  int hidden_size;
  int num_heads;
  int num_kv_heads;
  int head_dim;
  int intermediate_size;
  float rope_theta;
  float norm_eps;
  int quant_group_size;
  int quant_bits;
  std::string quant_mode;
  bool tie_word_embeddings;
};

struct mlx_qwen3_tts_predictor_plan {
  std::unique_ptr<mlx_qwen3_fused_plan> decoder;
  std::vector<FusedLinearWeight> lm_heads;
  std::optional<FusedLinearWeight> small_to_mtp_proj;
  array codec_embedding;
  std::vector<array> residual_embeddings;
  std::optional<array> projected_codec_embedding;
  std::vector<array> projected_residual_embeddings;
  std::vector<array> pos_offsets;
  int num_code_groups;
  int vocab_size;
  mlx::core::Dtype decoder_dtype;
  mlx::core::Dtype projected_codec_input_dtype;
};

namespace {

std::unique_ptr<mlx_qwen3_fused_plan> build_qwen3_fused_plan(
    mlx_array* embedding_weight_handle,
    mlx_array* embedding_quant_scales,
    mlx_array* embedding_quant_biases,
    mlx_array* const* layer_weights,
    mlx_array* const* layer_quant_scales,
    mlx_array* const* layer_quant_biases,
    int quant_group_size,
    int quant_bits,
    const char* quant_mode,
    int num_layers,
    mlx_array* final_norm_weight_handle,
    mlx_array* lm_head_weight_handle,
    mlx_array* lm_head_quant_scales,
    mlx_array* lm_head_quant_biases,
    bool tie_word_embeddings,
    int hidden_size,
    int num_heads,
    int num_kv_heads,
    int head_dim,
    int intermediate_size,
    float rope_theta,
    float norm_eps,
    std::vector<array>& to_eval) {
  if (!layer_weights || !final_norm_weight_handle || num_layers <= 0 ||
      hidden_size <= 0 || num_heads <= 0 || num_kv_heads <= 0 ||
      head_dim <= 0 || intermediate_size <= 0) {
    return nullptr;
  }

  std::string quant_mode_str(quant_mode && quant_mode[0] ? quant_mode : "affine");
  auto kmode = mlx::core::kquant::parse_mode_layout(quant_mode_str);
  const bool is_tiled_kquant =
      kmode.has_value() && kmode->layout != mlx::core::kquant::Layout::RowMajor;

  auto plan = std::unique_ptr<mlx_qwen3_fused_plan>(new mlx_qwen3_fused_plan{
      /*embedding_weight=*/std::nullopt,
      /*embedding_scales=*/std::nullopt,
      /*embedding_biases=*/std::nullopt,
      /*layers=*/{},
      /*final_norm_w=*/*reinterpret_cast<array*>(final_norm_weight_handle),
      /*lm_head=*/std::nullopt,
      /*eps_scalar=*/array(norm_eps, mlx::core::float32),
      hidden_size,
      num_heads,
      num_kv_heads,
      head_dim,
      intermediate_size,
      rope_theta,
      norm_eps,
      quant_group_size,
      quant_bits,
      std::move(quant_mode_str),
      tie_word_embeddings,
  });

  if (!plan->final_norm_w.is_available()) {
    to_eval.push_back(plan->final_norm_w);
  }
  to_eval.push_back(plan->eps_scalar);

  if (embedding_weight_handle) {
    plan->embedding_weight = *reinterpret_cast<array*>(embedding_weight_handle);
    if (!plan->embedding_weight->is_available()) {
      to_eval.push_back(*plan->embedding_weight);
    }
  }
  if (embedding_quant_scales) {
    plan->embedding_scales = *reinterpret_cast<array*>(embedding_quant_scales);
    if (!plan->embedding_scales->is_available()) {
      to_eval.push_back(*plan->embedding_scales);
    }
  }
  if (embedding_quant_biases) {
    plan->embedding_biases = *reinterpret_cast<array*>(embedding_quant_biases);
    if (!plan->embedding_biases->is_available()) {
      to_eval.push_back(*plan->embedding_biases);
    }
  }

  if (tie_word_embeddings) {
    if (plan->embedding_weight.has_value()) {
      plan->lm_head = make_single_linear(
          *plan->embedding_weight,
          plan->embedding_scales ? &*plan->embedding_scales : nullptr,
          plan->embedding_biases ? &*plan->embedding_biases : nullptr,
          nullptr,
          &to_eval);
    }
  } else if (lm_head_weight_handle) {
    plan->lm_head = make_single_linear(
        *reinterpret_cast<array*>(lm_head_weight_handle),
        lm_head_quant_scales ? reinterpret_cast<array*>(lm_head_quant_scales) : nullptr,
        lm_head_quant_biases ? reinterpret_cast<array*>(lm_head_quant_biases) : nullptr,
        nullptr,
        &to_eval);
  }

  const int64_t expected_q_dim = static_cast<int64_t>(num_heads) * head_dim;
  const int64_t expected_kv_dim = static_cast<int64_t>(num_kv_heads) * head_dim;
  plan->layers.reserve(static_cast<size_t>(num_layers));

  for (int i = 0; i < num_layers; ++i) {
    const int base = i * 11;
    for (int req : {0, 1, 2, 3, 4, 5, 8, 9, 10}) {
      if (!layer_weights[base + req]) {
        return nullptr;
      }
    }
    const auto& input_norm_w = *reinterpret_cast<array*>(layer_weights[base + 0]);
    const auto& post_attn_norm_w = *reinterpret_cast<array*>(layer_weights[base + 1]);
    const auto& w_q = *reinterpret_cast<array*>(layer_weights[base + 2]);
    const auto& w_k = *reinterpret_cast<array*>(layer_weights[base + 3]);
    const auto& w_v = *reinterpret_cast<array*>(layer_weights[base + 4]);
    const auto& w_o = *reinterpret_cast<array*>(layer_weights[base + 5]);
    std::optional<array> q_norm_w = layer_weights[base + 6]
        ? std::optional<array>(*reinterpret_cast<array*>(layer_weights[base + 6]))
        : std::nullopt;
    std::optional<array> k_norm_w = layer_weights[base + 7]
        ? std::optional<array>(*reinterpret_cast<array*>(layer_weights[base + 7]))
        : std::nullopt;
    const auto& w_gate = *reinterpret_cast<array*>(layer_weights[base + 8]);
    const auto& w_up = *reinterpret_cast<array*>(layer_weights[base + 9]);
    const auto& w_down = *reinterpret_cast<array*>(layer_weights[base + 10]);

    if (!input_norm_w.is_available()) to_eval.push_back(input_norm_w);
    if (!post_attn_norm_w.is_available()) to_eval.push_back(post_attn_norm_w);
    if (q_norm_w && !q_norm_w->is_available()) to_eval.push_back(*q_norm_w);
    if (k_norm_w && !k_norm_w->is_available()) to_eval.push_back(*k_norm_w);

    const array* scales[7] = {};
    const array* biases[7] = {};
    if (layer_quant_scales) {
      const int qbase = i * 7;
      for (int j = 0; j < 7; ++j) {
        scales[j] = layer_quant_scales[qbase + j]
            ? reinterpret_cast<array*>(layer_quant_scales[qbase + j])
            : nullptr;
        biases[j] = (layer_quant_biases && layer_quant_biases[qbase + j])
            ? reinterpret_cast<array*>(layer_quant_biases[qbase + j])
            : nullptr;
      }
    }

    FusedQwen3Layer fl{
        input_norm_w,
        post_attn_norm_w,
        std::move(q_norm_w),
        std::move(k_norm_w),
        /*qkv_stacked=*/false,
        std::nullopt,
        std::nullopt,
        std::nullopt,
        std::nullopt,
        make_single_linear(w_o, scales[3], biases[3], nullptr, &to_eval),
        /*gate_up_stacked=*/false,
        std::nullopt,
        std::nullopt,
        std::nullopt,
        make_single_linear(w_down, scales[6], biases[6], nullptr, &to_eval),
    };

    const std::vector<const array*> qkv_ws = {&w_q, &w_k, &w_v};
    const std::vector<const array*> qkv_ss = {scales[0], scales[1], scales[2]};
    const std::vector<const array*> qkv_bs = {biases[0], biases[1], biases[2]};
    if (can_stack_linears(qkv_ws, qkv_ss, qkv_bs, is_tiled_kquant) &&
        w_q.shape(0) == expected_q_dim && w_k.shape(0) == expected_kv_dim &&
        w_v.shape(0) == expected_kv_dim) {
      fl.qkv_stacked = true;
      fl.w_qkv = make_stacked_linear(qkv_ws, qkv_ss, qkv_bs, to_eval);
    } else {
      fl.w_q = make_single_linear(w_q, scales[0], biases[0], nullptr, &to_eval);
      fl.w_k = make_single_linear(w_k, scales[1], biases[1], nullptr, &to_eval);
      fl.w_v = make_single_linear(w_v, scales[2], biases[2], nullptr, &to_eval);
    }

    const std::vector<const array*> gu_ws = {&w_gate, &w_up};
    const std::vector<const array*> gu_ss = {scales[4], scales[5]};
    const std::vector<const array*> gu_bs = {biases[4], biases[5]};
    if (can_stack_linears(gu_ws, gu_ss, gu_bs, is_tiled_kquant) &&
        w_gate.shape(0) == intermediate_size &&
        w_up.shape(0) == intermediate_size) {
      fl.gate_up_stacked = true;
      fl.w_gate_up = make_stacked_linear(gu_ws, gu_ss, gu_bs, to_eval);
    } else {
      fl.w_gate = make_single_linear(w_gate, scales[4], biases[4], nullptr, &to_eval);
      fl.w_up = make_single_linear(w_up, scales[5], biases[5], nullptr, &to_eval);
    }

    plan->layers.push_back(std::move(fl));
  }

  return plan;
}

array run_fused_qwen3_layers(
    const mlx_qwen3_fused_plan* plan,
    array hidden,
    std::vector<std::optional<array>>& kv_keys,
    std::vector<std::optional<array>>& kv_values,
    int cache_idx_in,
    const array& rope_offsets_i32,
    const std::string& sdpa_mask_mode,
    const std::optional<array>& sdpa_mask,
    bool last_token_only,
    bool kv_buffers_exclusive,
    int kv_alloc_chunk,
    int32_t min_kv_capacity = 0) {
  const int num_layers = static_cast<int>(plan->layers.size());
  const int batch = static_cast<int>(hidden.shape(0));
  const int seq_len = static_cast<int>(hidden.shape(1));
  const int new_idx = cache_idx_in + seq_len;
  const float attn_scale = 1.0f / std::sqrt(static_cast<float>(plan->head_dim));
  const int q_dim = plan->num_heads * plan->head_dim;
  const int kv_dim = plan->num_kv_heads * plan->head_dim;
  const int rope_dims = plan->head_dim;

  // Layer 0 input RMSNorm (layers 1..N-1 & final_norm fuse with previous residual add).
  array normed = fast::rms_norm(
      hidden, std::optional<array>(plan->layers[0].input_norm_w),
      plan->norm_eps, {});
  array final_hidden = normed;

  for (int i = 0; i < num_layers; ++i) {
    const auto& layer = plan->layers[i];

    // QKV projection (stacked with zero-copy slice views when eligible).
    array queries = normed;
    array keys = normed;
    array values = normed;
    if (layer.qkv_stacked && layer.w_qkv.has_value()) {
      auto qkv = run_fused_linear(
          normed, *layer.w_qkv, plan->quant_group_size, plan->quant_bits,
          plan->quant_mode);
      queries = reshape(
          slice(qkv, {0, 0, 0}, {batch, seq_len, q_dim}),
          {batch, seq_len, plan->num_heads, plan->head_dim});
      keys = reshape(
          slice(qkv, {0, 0, q_dim}, {batch, seq_len, q_dim + kv_dim}),
          {batch, seq_len, plan->num_kv_heads, plan->head_dim});
      values = reshape(
          slice(qkv, {0, 0, q_dim + kv_dim}, {batch, seq_len, q_dim + 2 * kv_dim}),
          {batch, seq_len, plan->num_kv_heads, plan->head_dim});
    } else {
      queries = reshape(
          run_fused_linear(normed, *layer.w_q, plan->quant_group_size,
                           plan->quant_bits, plan->quant_mode),
          {batch, seq_len, plan->num_heads, plan->head_dim});
      keys = reshape(
          run_fused_linear(normed, *layer.w_k, plan->quant_group_size,
                           plan->quant_bits, plan->quant_mode),
          {batch, seq_len, plan->num_kv_heads, plan->head_dim});
      values = reshape(
          run_fused_linear(normed, *layer.w_v, plan->quant_group_size,
                           plan->quant_bits, plan->quant_mode),
          {batch, seq_len, plan->num_kv_heads, plan->head_dim});
    }

    // Prepare KV cache buffers before QK-Norm+RoPE so CUDA can fuse QK-Norm,
    // RoPE, V transpose, and in-place KV cache write into a single kernel.
    bool can_store_inplace = false;
    if (!kv_keys[i].has_value() || !kv_values[i].has_value()) {
      const int64_t chunk = kv_alloc_chunk;
      const int64_t req_rows = std::max<int64_t>(
          new_idx, std::max<int64_t>(min_kv_capacity, chunk));
      const int64_t cap64 = ((req_rows + chunk - 1) / chunk) * chunk;
      if (cap64 > std::numeric_limits<int>::max()) {
        throw std::overflow_error("KV cache capacity overflow");
      }
      const int initial_capacity = static_cast<int>(cap64);
      auto buffer_shape =
          Shape{batch, plan->num_kv_heads, initial_capacity, plan->head_dim};
      const auto key_cache_dtype = layer.k_norm_w.has_value()
          ? mlx::core::result_type({keys, *layer.k_norm_w})
          : keys.dtype();
      kv_keys[i] = zeros(buffer_shape, key_cache_dtype);
      kv_values[i] = zeros(buffer_shape, values.dtype());
      can_store_inplace = true;
    } else {
      const int current_capacity = static_cast<int>(
          std::min(kv_keys[i]->shape(2), kv_values[i]->shape(2)));
      const int64_t req_rows = std::max<int64_t>(new_idx, min_kv_capacity);
      if (req_rows > current_capacity) {
        const int64_t chunk = kv_alloc_chunk;
        const int64_t cap64 = ((req_rows + chunk - 1) / chunk) * chunk;
        if (cap64 > std::numeric_limits<int>::max()) {
          throw std::overflow_error("KV cache capacity overflow");
        }
        const int new_capacity = static_cast<int>(cap64);
        auto new_shape =
            Shape{batch, plan->num_kv_heads, new_capacity, plan->head_dim};
        auto new_k = zeros(new_shape, kv_keys[i]->dtype());
        auto new_v = zeros(new_shape, kv_values[i]->dtype());
        const int keep_rows = std::min(cache_idx_in, current_capacity);
        if (keep_rows > 0) {
          auto keep_end =
              Shape{batch, plan->num_kv_heads, keep_rows, plan->head_dim};
          auto old_k = slice(*kv_keys[i], {0, 0, 0, 0}, keep_end);
          auto old_v = slice(*kv_values[i], {0, 0, 0, 0}, keep_end);
          new_k = slice_update(new_k, old_k, {0, 0, 0, 0}, keep_end);
          new_v = slice_update(new_v, old_v, {0, 0, 0, 0}, keep_end);
        }
        kv_keys[i] = std::move(new_k);
        kv_values[i] = std::move(new_v);
        can_store_inplace = true;
      } else {
        can_store_inplace = kv_buffers_exclusive;
      }
    }

    // Fused QK-Norm + transpose + RoPE (+ KV store on CUDA) when eligible, else clean fallback.
    bool used_fused_qk = false;
    bool stored = false;
#ifdef MLX_NODE_CUDA_ENABLED
    if (mlx::core::default_device() == mlx::core::Device::gpu &&
        layer.q_norm_w.has_value() && layer.k_norm_w.has_value()) {
      array positions_arr = (rope_offsets_i32.ndim() == 0)
          ? reshape(rope_offsets_i32, {1})
          : rope_offsets_i32;
      if (can_store_inplace &&
          queries.dtype() == mlx::core::bfloat16 &&
          keys.dtype() == mlx::core::bfloat16 &&
          values.dtype() == mlx::core::bfloat16 &&
          kv_keys[i]->dtype() == mlx::core::bfloat16 &&
          kv_values[i]->dtype() == mlx::core::bfloat16 &&
          layer.q_norm_w->dtype() == mlx::core::bfloat16 &&
          layer.k_norm_w->dtype() == mlx::core::bfloat16) {
        mlx_array* out_q = nullptr;
        mlx_array* out_kc = nullptr;
        mlx_array* out_vc = nullptr;
        if (mlx_qk_norm_rope_kv_store_positions_cuda(
                reinterpret_cast<mlx_array*>(&queries),
                reinterpret_cast<mlx_array*>(&keys),
                reinterpret_cast<mlx_array*>(&values),
                reinterpret_cast<mlx_array*>(const_cast<array*>(&*layer.q_norm_w)),
                reinterpret_cast<mlx_array*>(const_cast<array*>(&*layer.k_norm_w)),
                reinterpret_cast<mlx_array*>(&*kv_keys[i]),
                reinterpret_cast<mlx_array*>(&*kv_values[i]),
                reinterpret_cast<mlx_array*>(&positions_arr),
                cache_idx_in,
                plan->norm_eps,
                rope_dims,
                plan->rope_theta,
                1.0f,
                /*precise_f32=*/false,
                &out_q,
                &out_kc,
                &out_vc) &&
            out_q && out_kc && out_vc) {
          std::unique_ptr<array> q_ptr(reinterpret_cast<array*>(out_q));
          std::unique_ptr<array> kc_ptr(reinterpret_cast<array*>(out_kc));
          std::unique_ptr<array> vc_ptr(reinterpret_cast<array*>(out_vc));
          queries = std::move(*q_ptr);
          kv_keys[i] = std::move(*kc_ptr);
          kv_values[i] = std::move(*vc_ptr);
          used_fused_qk = true;
          stored = true;
        } else {
          if (out_q) delete reinterpret_cast<array*>(out_q);
          if (out_kc) delete reinterpret_cast<array*>(out_kc);
          if (out_vc) delete reinterpret_cast<array*>(out_vc);
        }
      }
      if (!used_fused_qk) {
        mlx_array* out_q = nullptr;
        mlx_array* out_k = nullptr;
        if (mlx_qk_norm_rope_cuda(
                reinterpret_cast<mlx_array*>(&queries),
                reinterpret_cast<mlx_array*>(&keys),
                reinterpret_cast<mlx_array*>(const_cast<array*>(&*layer.q_norm_w)),
                reinterpret_cast<mlx_array*>(const_cast<array*>(&*layer.k_norm_w)),
                reinterpret_cast<mlx_array*>(const_cast<array*>(&rope_offsets_i32)),
                plan->norm_eps,
                plan->rope_theta,
                1.0f,
                rope_dims,
                &out_q,
                &out_k) &&
            out_q && out_k) {
          std::unique_ptr<array> q_ptr(reinterpret_cast<array*>(out_q));
          std::unique_ptr<array> k_ptr(reinterpret_cast<array*>(out_k));
          queries = std::move(*q_ptr);
          keys = std::move(*k_ptr);
          used_fused_qk = true;
        } else {
          if (out_q) delete reinterpret_cast<array*>(out_q);
          if (out_k) delete reinterpret_cast<array*>(out_k);
        }
      }
    }
#endif
    if (!used_fused_qk && layer.q_norm_w.has_value() && layer.k_norm_w.has_value() &&
        (plan->head_dim % 32) == 0) {
      mlx_array* out_q = nullptr;
      mlx_array* out_k = nullptr;
      if (mlx_qk_norm_rope(
              reinterpret_cast<mlx_array*>(&queries),
              reinterpret_cast<mlx_array*>(&keys),
              reinterpret_cast<mlx_array*>(const_cast<array*>(&*layer.q_norm_w)),
              reinterpret_cast<mlx_array*>(const_cast<array*>(&*layer.k_norm_w)),
              reinterpret_cast<mlx_array*>(const_cast<array*>(&rope_offsets_i32)),
              plan->norm_eps,
              plan->rope_theta,
              1.0f,
              rope_dims,
              &out_q,
              &out_k) &&
          out_q && out_k) {
        std::unique_ptr<array> q_ptr(reinterpret_cast<array*>(out_q));
        std::unique_ptr<array> k_ptr(reinterpret_cast<array*>(out_k));
        queries = std::move(*q_ptr);
        keys = std::move(*k_ptr);
        used_fused_qk = true;
      } else {
        if (out_q) delete reinterpret_cast<array*>(out_q);
        if (out_k) delete reinterpret_cast<array*>(out_k);
      }
    }
    if (!used_fused_qk) {
      if (layer.q_norm_w.has_value()) {
        queries = fast::rms_norm(queries, layer.q_norm_w, plan->norm_eps, {});
      }
      if (layer.k_norm_w.has_value()) {
        keys = fast::rms_norm(keys, layer.k_norm_w, plan->norm_eps, {});
      }
      queries = transpose(queries, {0, 2, 1, 3});
      keys = transpose(keys, {0, 2, 1, 3});
      queries = fast::rope(
          queries, rope_dims, false, std::optional<float>(plan->rope_theta),
          1.0f, rope_offsets_i32, std::nullopt, {});
      keys = fast::rope(
          keys, rope_dims, false, std::optional<float>(plan->rope_theta),
          1.0f, rope_offsets_i32, std::nullopt, {});
    }

    if (!stored) {
      values = transpose(values, {0, 2, 1, 3});
      if (can_store_inplace) {
        mlx_array* dst_ptrs[2] = {
            reinterpret_cast<mlx_array*>(&*kv_keys[i]),
            reinterpret_cast<mlx_array*>(&*kv_values[i])};
        mlx_array* src_ptrs[2] = {
            reinterpret_cast<mlx_array*>(&keys),
            reinterpret_cast<mlx_array*>(&values)};
        int32_t offsets[2] = {cache_idx_in, cache_idx_in};
        mlx_array* out_ptrs[2] = {nullptr, nullptr};
        if (mlx_kv_store_rows(2, dst_ptrs, src_ptrs, offsets, out_ptrs) &&
            out_ptrs[0] && out_ptrs[1]) {
          std::unique_ptr<array> k_out(reinterpret_cast<array*>(out_ptrs[0]));
          std::unique_ptr<array> v_out(reinterpret_cast<array*>(out_ptrs[1]));
          kv_keys[i] = std::move(*k_out);
          kv_values[i] = std::move(*v_out);
          stored = true;
        } else {
          if (out_ptrs[0]) delete reinterpret_cast<array*>(out_ptrs[0]);
          if (out_ptrs[1]) delete reinterpret_cast<array*>(out_ptrs[1]);
        }
      }
      if (!stored) {
        kv_keys[i] = slice_update(
            *kv_keys[i], keys, Shape{0, 0, cache_idx_in, 0},
            Shape{batch, plan->num_kv_heads, new_idx, plan->head_dim});
        kv_values[i] = slice_update(
            *kv_values[i], values, Shape{0, 0, cache_idx_in, 0},
            Shape{batch, plan->num_kv_heads, new_idx, plan->head_dim});
      }
    }

    auto keys_valid = slice(
        *kv_keys[i], {0, 0, 0, 0},
        {batch, plan->num_kv_heads, new_idx, plan->head_dim});
    auto values_valid = slice(
        *kv_values[i], {0, 0, 0, 0},
        {batch, plan->num_kv_heads, new_idx, plan->head_dim});

    // SDPA + output projection.
    // Keep MLX's exact FP32 P*V vector SDPA (zero-copy transpose at seq_len=1)
    // to preserve bit-exact softmax/attention precision across ASR & TTS.
    auto attn_out = fast::scaled_dot_product_attention(
        queries, keys_valid, values_valid, attn_scale, -1, sdpa_mask_mode,
        sdpa_mask, std::nullopt, false, {});
    attn_out = transpose(attn_out, {0, 2, 1, 3});
    attn_out = reshape(attn_out, {batch, seq_len, q_dim});
    attn_out = run_fused_linear(
        attn_out, layer.w_o, plan->quant_group_size, plan->quant_bits,
        plan->quant_mode);

    // Fused residual add + post_attn RMSNorm.
    auto [h_mid, mlp_in] = fused_add_rmsnorm_pair(
        hidden, attn_out, layer.post_attn_norm_w, plan->eps_scalar,
        plan->norm_eps);

    // Stacked gate_up + fused SwiGLU + w_down.
    array activated = mlp_in;
    if (layer.gate_up_stacked && layer.w_gate_up.has_value()) {
      auto gate_up = run_fused_linear(
          mlp_in, *layer.w_gate_up, plan->quant_group_size, plan->quant_bits,
          plan->quant_mode);
      activated = run_swiglu_from_stacked(gate_up, plan->intermediate_size);
    } else {
      auto gate = run_fused_linear(
          mlp_in, *layer.w_gate, plan->quant_group_size, plan->quant_bits,
          plan->quant_mode);
      auto up = run_fused_linear(
          mlp_in, *layer.w_up, plan->quant_group_size, plan->quant_bits,
          plan->quant_mode);
#ifdef MLX_NODE_CUDA_ENABLED
      if (auto out = mlx_node_internal::fused_gate_binary_cuda(gate, up, true)) {
        activated = std::move(*out);
      } else {
        activated = qwen35_common::swiglu(gate, up);
      }
#else
      activated = qwen35_common::swiglu(gate, up);
#endif
    }
    auto mlp_out = run_fused_linear(
        activated, layer.w_down, plan->quant_group_size, plan->quant_bits,
        plan->quant_mode);

    // Fused residual add + next layer input_norm (or final_norm after last layer).
    if (i + 1 < num_layers) {
      auto [h_next, normed_next] = fused_add_rmsnorm_pair(
          h_mid, mlp_out, plan->layers[i + 1].input_norm_w, plan->eps_scalar,
          plan->norm_eps);
      hidden = std::move(h_next);
      normed = std::move(normed_next);
    } else {
      if (last_token_only && seq_len > 1) {
        auto h_last = slice(
            h_mid, {0, seq_len - 1, 0},
            {batch, seq_len, plan->hidden_size});
        auto mlp_last = slice(
            mlp_out, {0, seq_len - 1, 0},
            {batch, seq_len, plan->hidden_size});
        auto [_, f_normed] = fused_add_rmsnorm_pair(
            h_last, mlp_last, plan->final_norm_w, plan->eps_scalar,
            plan->norm_eps);
        final_hidden = std::move(f_normed);
      } else {
        auto [_, f_normed] = fused_add_rmsnorm_pair(
            h_mid, mlp_out, plan->final_norm_w, plan->eps_scalar,
            plan->norm_eps);
        final_hidden = std::move(f_normed);
      }
    }
  }

  return final_hidden;
}

}  // namespace

extern "C" {

mlx_qwen3_fused_plan* mlx_qwen3_fused_plan_create(
    mlx_array* embedding_weight_handle,
    mlx_array* embedding_quant_scales,
    mlx_array* embedding_quant_biases,
    mlx_array* const* layer_weights,
    mlx_array* const* layer_quant_scales,
    mlx_array* const* layer_quant_biases,
    int quant_group_size,
    int quant_bits,
    const char* quant_mode,
    int num_layers,
    mlx_array* final_norm_weight_handle,
    mlx_array* lm_head_weight_handle,
    mlx_array* lm_head_quant_scales,
    mlx_array* lm_head_quant_biases,
    bool tie_word_embeddings,
    int hidden_size,
    int num_heads,
    int num_kv_heads,
    int head_dim,
    int intermediate_size,
    float rope_theta,
    float norm_eps) {
  try {
    std::vector<array> to_eval;
    auto plan = build_qwen3_fused_plan(
        embedding_weight_handle, embedding_quant_scales, embedding_quant_biases,
        layer_weights, layer_quant_scales, layer_quant_biases, quant_group_size,
        quant_bits, quant_mode, num_layers, final_norm_weight_handle,
        lm_head_weight_handle, lm_head_quant_scales, lm_head_quant_biases,
        tie_word_embeddings, hidden_size, num_heads, num_kv_heads, head_dim,
        intermediate_size, rope_theta, norm_eps, to_eval);
    if (!plan) {
      return nullptr;
    }
    eval_in_chunks(to_eval);
    return plan.release();
  } catch (const std::exception& e) {
    std::cerr << "mlx_qwen3_fused_plan_create error: " << e.what() << std::endl;
    return nullptr;
  } catch (...) {
    std::cerr << "mlx_qwen3_fused_plan_create error: unknown exception" << std::endl;
    return nullptr;
  }
}

void mlx_qwen3_fused_plan_destroy(mlx_qwen3_fused_plan* plan) {
  try {
    delete plan;
  } catch (const std::exception& e) {
    std::cerr << "mlx_qwen3_fused_plan_destroy error: " << e.what() << std::endl;
  } catch (...) {
    std::cerr << "mlx_qwen3_fused_plan_destroy error: unknown exception" << std::endl;
  }
}

bool mlx_qwen3_fused_decode_step(
    const mlx_qwen3_fused_plan* plan,
    mlx_array* input_ids_opt,
    mlx_array* input_embeds_opt,
    mlx_array* const* kv_keys_in,
    mlx_array* const* kv_values_in,
    int cache_idx_in,
    mlx_array* rope_offsets_handle,
    mlx_array* left_padding_handle,
    bool last_token_only,
    bool kv_buffers_exclusive,
    int32_t min_kv_capacity,
    mlx_array** out_hidden_opt,
    mlx_array** out_logits_opt,
    mlx_array** out_kv_keys,
    mlx_array** out_kv_values,
    int* out_cache_idx) {
  if (out_hidden_opt) *out_hidden_opt = nullptr;
  if (out_logits_opt) *out_logits_opt = nullptr;
  if (!plan || !rope_offsets_handle || !out_kv_keys || !out_kv_values ||
      !out_cache_idx || cache_idx_in < 0 || min_kv_capacity < 0) {
    return false;
  }
  const int num_layers = static_cast<int>(plan->layers.size());
  for (int i = 0; i < num_layers; ++i) {
    out_kv_keys[i] = nullptr;
    out_kv_values[i] = nullptr;
  }
  if ((input_ids_opt == nullptr) == (input_embeds_opt == nullptr)) {
    return false;
  }
  if (input_ids_opt != nullptr && !plan->embedding_weight.has_value()) {
    return false;
  }
  if (out_logits_opt != nullptr && !plan->lm_head.has_value()) {
    return false;
  }

  try {
    const auto& rope_offsets_in = *reinterpret_cast<array*>(rope_offsets_handle);
    auto rope_offsets_i32 = rope_offsets_in.dtype() == mlx::core::int32
        ? rope_offsets_in
        : astype(rope_offsets_in, mlx::core::int32);

    // 1. Obtain initial hidden state [B, T, H].
    array hidden = [&]() -> array {
      if (input_embeds_opt != nullptr) {
        return *reinterpret_cast<array*>(input_embeds_opt);
      }
      const auto& input_ids = *reinterpret_cast<array*>(input_ids_opt);
      const auto& emb_w = *plan->embedding_weight;
      if (!plan->embedding_scales.has_value()) {
        return take(emb_w, input_ids, 0);
      }
      auto gathered_weight = take(emb_w, input_ids, 0);
      auto gathered_scales = take(*plan->embedding_scales, input_ids, 0);
      const bool is_sym_q8_g32 =
          !plan->embedding_biases.has_value() &&
          plan->quant_mode == "affine" && plan->quant_bits == 8 &&
          plan->quant_group_size == 32;
      if (is_sym_q8_g32) {
        auto s_f32 = astype(gathered_scales, mlx::core::float32);
        auto b_f32 = s_f32 * array(-128.0f, mlx::core::float32);
        auto emb = dequantize(
            gathered_weight, s_f32, std::optional<array>(b_f32),
            std::optional<int>(32), std::optional<int>(8), "affine");
        if (emb.dtype() != plan->final_norm_w.dtype()) {
          emb = astype(emb, plan->final_norm_w.dtype());
        }
        return emb;
      }
      std::optional<array> gathered_biases = plan->embedding_biases.has_value()
          ? std::optional<array>(take(*plan->embedding_biases, input_ids, 0))
          : std::nullopt;
      if (auto kmode = mlx::core::kquant::parse_mode(plan->quant_mode)) {
        return mlx::core::kquant::dequantize(
            gathered_weight, gathered_scales, gathered_biases,
            std::optional<int>(plan->quant_group_size),
            std::optional<int>(plan->quant_bits), *kmode, std::nullopt);
      }
      return dequantize(
          gathered_weight, gathered_scales, gathered_biases,
          std::optional<int>(plan->quant_group_size),
          std::optional<int>(plan->quant_bits),
          plan->quant_mode);
    }();

    if (hidden.ndim() != 3) {
      return false;
    }
    const int batch = static_cast<int>(hidden.shape(0));
    const int seq_len = static_cast<int>(hidden.shape(1));
    if (batch < 1 || seq_len < 1 ||
        static_cast<int64_t>(cache_idx_in) + static_cast<int64_t>(seq_len) >
            std::numeric_limits<int>::max()) {
      return false;
    }
    const int new_idx = cache_idx_in + seq_len;

    // 2. Build attention mask mode once for all layers.
    std::string sdpa_mask_mode;
    std::optional<array> sdpa_mask = std::nullopt;
    if (left_padding_handle != nullptr) {
      const auto& left_padding = *reinterpret_cast<array*>(left_padding_handle);
      sdpa_mask = create_batched_causal_mask(
          left_padding, seq_len, new_idx, cache_idx_in);
      sdpa_mask_mode = "array";
    } else if (seq_len > 1) {
      sdpa_mask_mode = "causal";
    } else {
      sdpa_mask_mode = "";
    }

    // 3. Adopt incoming KV cache handles.
    std::vector<std::optional<array>> kv_keys(num_layers);
    std::vector<std::optional<array>> kv_values(num_layers);
    if (kv_keys_in != nullptr && kv_values_in != nullptr) {
      for (int i = 0; i < num_layers; ++i) {
        if (kv_keys_in[i] != nullptr) {
          kv_keys[i] = *reinterpret_cast<array*>(kv_keys_in[i]);
        }
        if (kv_values_in[i] != nullptr) {
          kv_values[i] = *reinterpret_cast<array*>(kv_values_in[i]);
        }
      }
    }

    // 4. Execute all transformer layers + final RMSNorm.
    array final_hidden = run_fused_qwen3_layers(
        plan, std::move(hidden), kv_keys, kv_values, cache_idx_in,
        rope_offsets_i32, sdpa_mask_mode, sdpa_mask, last_token_only,
        kv_buffers_exclusive, KV_CACHE_CHUNK_SIZE, min_kv_capacity);

    // 5. Optional logits projection & outputs.
    std::optional<array> logits_out;
    if (out_logits_opt != nullptr) {
      logits_out = run_fused_linear(
          final_hidden, *plan->lm_head, plan->quant_group_size,
          plan->quant_bits, plan->quant_mode);
    }

    if (out_hidden_opt != nullptr) {
      *out_hidden_opt = reinterpret_cast<mlx_array*>(new array(std::move(final_hidden)));
    }
    if (out_logits_opt != nullptr) {
      *out_logits_opt = reinterpret_cast<mlx_array*>(new array(std::move(*logits_out)));
    }
    for (int i = 0; i < num_layers; ++i) {
      out_kv_keys[i] = kv_keys[i].has_value()
          ? reinterpret_cast<mlx_array*>(new array(std::move(*kv_keys[i])))
          : nullptr;
      out_kv_values[i] = kv_values[i].has_value()
          ? reinterpret_cast<mlx_array*>(new array(std::move(*kv_values[i])))
          : nullptr;
    }
    *out_cache_idx = new_idx;
    return true;
  } catch (const std::exception& e) {
    std::cerr << "mlx_qwen3_fused_decode_step error: " << e.what() << std::endl;
    if (out_hidden_opt && *out_hidden_opt) {
      delete reinterpret_cast<array*>(*out_hidden_opt);
      *out_hidden_opt = nullptr;
    }
    if (out_logits_opt && *out_logits_opt) {
      delete reinterpret_cast<array*>(*out_logits_opt);
      *out_logits_opt = nullptr;
    }
    for (int i = 0; i < num_layers; ++i) {
      if (out_kv_keys[i]) {
        delete reinterpret_cast<array*>(out_kv_keys[i]);
        out_kv_keys[i] = nullptr;
      }
      if (out_kv_values[i]) {
        delete reinterpret_cast<array*>(out_kv_values[i]);
        out_kv_values[i] = nullptr;
      }
    }
    return false;
  } catch (...) {
    std::cerr << "mlx_qwen3_fused_decode_step error: unknown exception" << std::endl;
    return false;
  }
}

// ============================================================================
// FUSED QWEN3-TTS CODE PREDICTOR PLAN + STEP
// ============================================================================
// Runs all (num_code_groups - 1) autoregressive predictor steps in a single FFI
// call using pre-allocated [1, HK, num_code_groups, D] KV buffers updated
// in-place via mlx_kv_store_rows (eliminating all 140 Concatenate copies/frame)
// plus zero-copy QKV slicing and fused Metal SwiGLU.

mlx_qwen3_tts_predictor_plan* mlx_qwen3_tts_predictor_plan_create(
    mlx_array* const* layer_weights,
    mlx_array* const* layer_quant_scales,
    mlx_array* const* layer_quant_biases,
    int quant_group_size,
    int quant_bits,
    const char* quant_mode,
    int num_layers,
    mlx_array* final_norm_weight_handle,
    int hidden_size,
    int num_heads,
    int num_kv_heads,
    int head_dim,
    int intermediate_size,
    float rope_theta,
    float norm_eps,
    int num_code_groups,
    int vocab_size,
    mlx_array* const* lm_head_weights,
    mlx_array* const* lm_head_biases,
    mlx_array* const* lm_head_quant_scales,
    mlx_array* const* lm_head_quant_biases,
    mlx_array* proj_weight_handle,
    mlx_array* proj_bias_handle,
    mlx_array* proj_quant_scales,
    mlx_array* proj_quant_biases,
    mlx_array* codec_embedding_handle,
    mlx_array* const* residual_embeddings_handles,
    mlx_array* projected_codec_embedding_handle,
    mlx_array* const* projected_residual_embeddings_handles,
    int32_t projected_codec_input_dtype) {
  if (!layer_weights || !final_norm_weight_handle || !lm_head_weights ||
      !codec_embedding_handle || !residual_embeddings_handles ||
      num_layers <= 0 || num_code_groups < 2 || vocab_size <= 0) {
    return nullptr;
  }
  const int num_steps = num_code_groups - 1;
  try {
    std::vector<array> to_eval;
    auto decoder = build_qwen3_fused_plan(
        nullptr, nullptr, nullptr,
        layer_weights, layer_quant_scales, layer_quant_biases,
        quant_group_size, quant_bits, quant_mode, num_layers,
        final_norm_weight_handle,
        nullptr, nullptr, nullptr, false,
        hidden_size, num_heads, num_kv_heads, head_dim, intermediate_size,
        rope_theta, norm_eps, to_eval);
    if (!decoder) {
      return nullptr;
    }

    const auto decoder_dtype = decoder->final_norm_w.dtype();
    const auto& codec_emb = *reinterpret_cast<array*>(codec_embedding_handle);
    if (!codec_emb.is_available()) {
      to_eval.push_back(codec_emb);
    }
    const auto proj_codec_in_dtype = (projected_codec_input_dtype >= 0)
        ? to_mlx_dtype(projected_codec_input_dtype)
        : codec_emb.dtype();

    auto plan = std::unique_ptr<mlx_qwen3_tts_predictor_plan>(
        new mlx_qwen3_tts_predictor_plan{
            std::move(decoder),
            /*lm_heads=*/{},
            /*small_to_mtp_proj=*/std::nullopt,
            codec_emb,
            /*residual_embeddings=*/{},
            /*projected_codec_embedding=*/std::nullopt,
            /*projected_residual_embeddings=*/{},
            /*pos_offsets=*/{},
            num_code_groups,
            vocab_size,
            decoder_dtype,
            proj_codec_in_dtype,
        });

    plan->lm_heads.reserve(static_cast<size_t>(num_steps));
    plan->residual_embeddings.reserve(static_cast<size_t>(num_steps));
    plan->pos_offsets.reserve(static_cast<size_t>(num_steps));

    for (int i = 0; i < num_steps; ++i) {
      if (!lm_head_weights[i] || !residual_embeddings_handles[i]) {
        return nullptr;
      }
      std::optional<array> head_bias_3d;
      if (lm_head_biases && lm_head_biases[i]) {
        const auto& hb = *reinterpret_cast<array*>(lm_head_biases[i]);
        head_bias_3d = hb.ndim() == 1
            ? reshape(hb, {1, 1, hb.shape(0)})
            : hb;
      }
      plan->lm_heads.push_back(make_single_linear(
          *reinterpret_cast<array*>(lm_head_weights[i]),
          (lm_head_quant_scales && lm_head_quant_scales[i])
              ? reinterpret_cast<array*>(lm_head_quant_scales[i])
              : nullptr,
          (lm_head_quant_biases && lm_head_quant_biases[i])
              ? reinterpret_cast<array*>(lm_head_quant_biases[i])
              : nullptr,
          head_bias_3d ? &*head_bias_3d : nullptr,
          &to_eval));

      const auto& res_emb = *reinterpret_cast<array*>(residual_embeddings_handles[i]);
      if (!res_emb.is_available()) {
        to_eval.push_back(res_emb);
      }
      plan->residual_embeddings.push_back(res_emb);

      const int32_t pos = (i == 0) ? 0 : (i + 1);
      array pos_arr(&pos, {1}, mlx::core::int32);
      plan->pos_offsets.push_back(std::move(pos_arr));
    }

    if (proj_weight_handle != nullptr) {
      std::optional<array> proj_bias_3d;
      if (proj_bias_handle != nullptr) {
        const auto& pb = *reinterpret_cast<array*>(proj_bias_handle);
        proj_bias_3d = pb.ndim() == 1
            ? reshape(pb, {1, 1, pb.shape(0)})
            : pb;
      }
      plan->small_to_mtp_proj = make_single_linear(
          *reinterpret_cast<array*>(proj_weight_handle),
          proj_quant_scales ? reinterpret_cast<array*>(proj_quant_scales) : nullptr,
          proj_quant_biases ? reinterpret_cast<array*>(proj_quant_biases) : nullptr,
          proj_bias_3d ? &*proj_bias_3d : nullptr,
          &to_eval);
    }

    if (projected_codec_embedding_handle != nullptr) {
      const auto& proj_codec =
          *reinterpret_cast<array*>(projected_codec_embedding_handle);
      if (!proj_codec.is_available()) {
        to_eval.push_back(proj_codec);
      }
      plan->projected_codec_embedding = proj_codec;
    }

    if (projected_residual_embeddings_handles != nullptr && num_steps > 1) {
      plan->projected_residual_embeddings.reserve(static_cast<size_t>(num_steps - 1));
      for (int i = 0; i < num_steps - 1; ++i) {
        if (!projected_residual_embeddings_handles[i]) {
          return nullptr;
        }
        const auto& proj_res =
            *reinterpret_cast<array*>(projected_residual_embeddings_handles[i]);
        if (!proj_res.is_available()) {
          to_eval.push_back(proj_res);
        }
        plan->projected_residual_embeddings.push_back(proj_res);
      }
    }

    eval_in_chunks(to_eval);
    return plan.release();
  } catch (const std::exception& e) {
    std::cerr << "mlx_qwen3_tts_predictor_plan_create error: " << e.what()
              << std::endl;
    return nullptr;
  } catch (...) {
    std::cerr << "mlx_qwen3_tts_predictor_plan_create error: unknown exception"
              << std::endl;
    return nullptr;
  }
}

void mlx_qwen3_tts_predictor_plan_destroy(mlx_qwen3_tts_predictor_plan* plan) {
  try {
    delete plan;
  } catch (const std::exception& e) {
    std::cerr << "mlx_qwen3_tts_predictor_plan_destroy error: " << e.what()
              << std::endl;
  } catch (...) {
    std::cerr << "mlx_qwen3_tts_predictor_plan_destroy error: unknown exception"
              << std::endl;
  }
}

bool mlx_qwen3_tts_code_predictor_step(
    const mlx_qwen3_tts_predictor_plan* plan,
    mlx_array* hidden_handle,
    mlx_array* tok0_handle,
    mlx_array* keys_handle,
    mlx_array* const* kv_keys_in,
    mlx_array* const* kv_values_in,
    bool kv_buffers_exclusive,
    float temperature,
    int32_t top_k,
    float top_p,
    mlx_array** out_all_codes,
    mlx_array** out_summed_embed,
    mlx_array** out_kv_keys,
    mlx_array** out_kv_values) {
  if (out_all_codes) *out_all_codes = nullptr;
  if (out_summed_embed) *out_summed_embed = nullptr;
  if (!plan || !plan->decoder || !hidden_handle || !tok0_handle ||
      !out_all_codes || !out_summed_embed) {
    return false;
  }
  const auto* dec = plan->decoder.get();
  const int num_layers = static_cast<int>(dec->layers.size());
  if (out_kv_keys != nullptr) {
    for (int l = 0; l < num_layers; ++l) out_kv_keys[l] = nullptr;
  }
  if (out_kv_values != nullptr) {
    for (int l = 0; l < num_layers; ++l) out_kv_values[l] = nullptr;
  }
  if (!std::isfinite(temperature) || temperature < 0.0f || std::isnan(top_p)) {
    return false;
  }
  const int num_steps = plan->num_code_groups - 1;
  const bool stochastic = temperature > 1e-6f;
  if (stochastic && !keys_handle) {
    return false;
  }

  try {
    const auto& hidden = *reinterpret_cast<array*>(hidden_handle);
    const auto& tok0 = *reinterpret_cast<array*>(tok0_handle);
    if (hidden.ndim() != 3 || hidden.shape(0) != 1 || hidden.shape(1) != 1 ||
        tok0.ndim() != 2 || tok0.shape(0) != 1 || tok0.shape(1) != 1) {
      return false;
    }
    const array* keys_ptr = nullptr;
    if (stochastic) {
      keys_ptr = reinterpret_cast<const array*>(keys_handle);
      if (keys_ptr->ndim() != 2 || keys_ptr->shape(0) < num_steps ||
          keys_ptr->shape(1) != 2 || keys_ptr->dtype() != mlx::core::uint32) {
        return false;
      }
    }

    // Adopt caller-owned KV buffers when exclusively owned and already
    // scheduled/evaluated on the GPU stream (so prior frame's reads strictly
    // precede this frame's in-place writes). Otherwise allocate fresh buffers
    // on step 0, which are exclusively owned for all steps 0..num_steps-1.
    std::vector<std::optional<array>> kv_keys(num_layers);
    std::vector<std::optional<array>> kv_values(num_layers);
    if (kv_buffers_exclusive && kv_keys_in != nullptr &&
        kv_values_in != nullptr) {
      for (int l = 0; l < num_layers; ++l) {
        if (kv_keys_in[l] != nullptr && kv_values_in[l] != nullptr) {
          const auto& k = *reinterpret_cast<array*>(kv_keys_in[l]);
          const auto& v = *reinterpret_cast<array*>(kv_values_in[l]);
          if (k.ndim() == 4 && v.ndim() == 4 && k.shape(0) == 1 &&
              k.shape(1) == dec->num_kv_heads &&
              k.shape(2) >= plan->num_code_groups &&
              k.shape(3) == dec->head_dim && v.shape(0) == 1 &&
              v.shape(1) == dec->num_kv_heads &&
              v.shape(2) >= plan->num_code_groups &&
              v.shape(3) == dec->head_dim &&
              k.dtype() == plan->decoder_dtype &&
              v.dtype() == plan->decoder_dtype &&
              k.status() != array::Status::unscheduled &&
              v.status() != array::Status::unscheduled) {
            kv_keys[l] = k;
            kv_values[l] = v;
          }
        }
      }
    }

    std::vector<array> tokens;
    tokens.reserve(static_cast<size_t>(plan->num_code_groups));
    tokens.push_back(tok0);

    array embed = take(plan->codec_embedding, tok0, 0);
    const std::string kCausal("causal");
    const std::string kNoMask;

    for (int i = 0; i < num_steps; ++i) {
      array x = [&]() -> array {
        if (i == 0) {
          if (plan->small_to_mtp_proj.has_value() &&
              plan->projected_codec_embedding.has_value() &&
              mlx::core::promote_types(hidden.dtype(), embed.dtype()) ==
                  plan->projected_codec_input_dtype) {
            array h_in = (hidden.dtype() == plan->projected_codec_input_dtype)
                ? hidden
                : astype(hidden, plan->projected_codec_input_dtype);
            auto h_proj = run_fused_linear(
                h_in, *plan->small_to_mtp_proj, dec->quant_group_size,
                dec->quant_bits, dec->quant_mode);
            auto e0_proj = take(*plan->projected_codec_embedding, tok0, 0);
            return concatenate({h_proj, e0_proj}, 1);
          }
          if (plan->small_to_mtp_proj.has_value()) {
            auto combined = concatenate({hidden, embed}, 1);
            return run_fused_linear(
                combined, *plan->small_to_mtp_proj, dec->quant_group_size,
                dec->quant_bits, dec->quant_mode);
          }
          return concatenate({hidden, embed}, 1);
        }
        auto residual = take(plan->residual_embeddings[i - 1], tokens[i], 0);
        embed = embed + residual;
        if (static_cast<size_t>(i - 1) <
            plan->projected_residual_embeddings.size()) {
          return take(plan->projected_residual_embeddings[i - 1], tokens[i], 0);
        }
        if (plan->small_to_mtp_proj.has_value()) {
          return run_fused_linear(
              residual, *plan->small_to_mtp_proj, dec->quant_group_size,
              dec->quant_bits, dec->quant_mode);
        }
        return residual;
      }();

      if (x.dtype() != plan->decoder_dtype) {
        x = astype(x, plan->decoder_dtype);
      }

      const int cache_idx = (i == 0) ? 0 : (i + 1);
      const bool last_only = (i == 0);
      array h = run_fused_qwen3_layers(
          dec, std::move(x), kv_keys, kv_values, cache_idx,
          plan->pos_offsets[i], i == 0 ? kCausal : kNoMask, std::nullopt,
          last_only, /*kv_buffers_exclusive=*/true, plan->num_code_groups);

      auto logits = reshape(
          run_fused_linear(h, plan->lm_heads[i], dec->quant_group_size,
                           dec->quant_bits, dec->quant_mode),
          {1, plan->vocab_size});

      mlx_array* tok_raw = nullptr;
      if (stochastic) {
        auto key_i = reshape(slice(*keys_ptr, {i, 0}, {i + 1, 2}), {2});
        tok_raw = mlx_array_sample_logits_with_key(
            reinterpret_cast<mlx_array*>(&logits),
            reinterpret_cast<mlx_array*>(&key_i),
            temperature, top_k, top_p);
      } else {
        tok_raw = mlx_array_sample_logits_with_key(
            reinterpret_cast<mlx_array*>(&logits),
            nullptr, temperature, top_k, top_p);
      }
      if (!tok_raw) {
        return false;
      }
      std::unique_ptr<array> tok_ptr(reinterpret_cast<array*>(tok_raw));
      tokens.push_back(std::move(*tok_ptr));
    }

    auto last_residual =
        take(plan->residual_embeddings[num_steps - 1], tokens[num_steps], 0);
    embed = embed + last_residual;
    auto all_codes =
        reshape(concatenate(tokens, 1), {1, 1, plan->num_code_groups});

    *out_all_codes =
        reinterpret_cast<mlx_array*>(new array(std::move(all_codes)));
    *out_summed_embed =
        reinterpret_cast<mlx_array*>(new array(std::move(embed)));
    if (out_kv_keys != nullptr) {
      for (int l = 0; l < num_layers; ++l) {
        out_kv_keys[l] = kv_keys[l].has_value()
            ? reinterpret_cast<mlx_array*>(new array(std::move(*kv_keys[l])))
            : nullptr;
      }
    }
    if (out_kv_values != nullptr) {
      for (int l = 0; l < num_layers; ++l) {
        out_kv_values[l] = kv_values[l].has_value()
            ? reinterpret_cast<mlx_array*>(new array(std::move(*kv_values[l])))
            : nullptr;
      }
    }
    return true;
  } catch (const std::exception& e) {
    std::cerr << "mlx_qwen3_tts_code_predictor_step error: " << e.what()
              << std::endl;
    if (*out_all_codes) {
      delete reinterpret_cast<array*>(*out_all_codes);
      *out_all_codes = nullptr;
    }
    if (*out_summed_embed) {
      delete reinterpret_cast<array*>(*out_summed_embed);
      *out_summed_embed = nullptr;
    }
    if (out_kv_keys != nullptr) {
      for (int l = 0; l < num_layers; ++l) {
        if (out_kv_keys[l]) {
          delete reinterpret_cast<array*>(out_kv_keys[l]);
          out_kv_keys[l] = nullptr;
        }
      }
    }
    if (out_kv_values != nullptr) {
      for (int l = 0; l < num_layers; ++l) {
        if (out_kv_values[l]) {
          delete reinterpret_cast<array*>(out_kv_values[l]);
          out_kv_values[l] = nullptr;
        }
      }
    }
    return false;
  } catch (...) {
    std::cerr << "mlx_qwen3_tts_code_predictor_step error: unknown exception"
              << std::endl;
    return false;
  }
}


// ========================================================================
//
// These functions extract Metal buffer pointers from MLX arrays for use
// with external Metal kernel dispatch (e.g., from Rust metal crate).
//
// The extracted pointers are only valid after eval() and before any
// MLX operations that could reallocate the buffer.
//
// IMPORTANT: Only valid when Metal backend is available. On CPU-only
// builds or when GPU is unavailable, buffer pointers are NOT MTLBuffer*.
//
// Note: mlx_metal_is_available() is already defined earlier in this file.

/// Get the raw Metal buffer pointer from an MLX array
/// Returns the MTLBuffer* as a void* for FFI compatibility
/// Returns nullptr if:
///   - handle is null
///   - Metal backend is not available (buffer would not be MTLBuffer*)
///   - array has no data
void* mlx_array_get_metal_buffer(mlx_array* handle) {
    if (!handle) return nullptr;

    // Use Metal-specific availability check (not generic GPU)
    // This ensures we only return pointers when using Metal backend,
    // not when CUDA or other GPU backends might be in use
    if (!mlx::core::metal::is_available()) return nullptr;

    CudaGraphsEvalReadLock graphs_eval_lock;
    auto& arr = *reinterpret_cast<array*>(handle);

    // Ensure array is evaluated
    eval(arr);

    // Check if array has data
    if (arr.data_size() == 0) return nullptr;

    // When Metal backend is available, all MLX buffers use MTLBuffer
    // (Metal uses unified memory architecture on Apple Silicon)
    return const_cast<void*>(arr.buffer().ptr());
}

/// Get the byte offset into the Metal buffer for this array
/// This is needed for sliced/strided arrays that share a buffer
/// Note: offset() already returns bytes (used with char* in MLX internals)
size_t mlx_array_get_buffer_offset(mlx_array* handle) {
    if (!handle) return 0;
    CudaGraphsEvalReadLock graphs_eval_lock;
    auto& arr = *reinterpret_cast<array*>(handle);

    // eval not strictly needed for offset, but ensure consistency
    eval(arr);

    // offset() returns byte offset (see array.h line 374: char* + offset)
    return arr.data_size() > 0 ? static_cast<size_t>(arr.offset()) : 0;
}

/// Get the data size of the array in number of elements (NOT bytes)
/// To get bytes, multiply by itemsize
size_t mlx_array_get_data_size(mlx_array* handle) {
    if (!handle) return 0;
    auto& arr = *reinterpret_cast<array*>(handle);
    return arr.data_size();
}

/// Get the backing allocator buffer size in bytes for an already-available array.
/// Returns 0 if the handle is null, the array is not yet available, has no
/// backing data buffer, or if querying the allocator throws. Never triggers eval.
size_t mlx_array_get_buffer_size(mlx_array* handle) {
    if (!handle) return 0;
    try {
        const auto& arr = *reinterpret_cast<const array*>(handle);
        if (!arr.is_available() || !arr.data_shared_ptr() ||
            arr.buffer().ptr() == nullptr) {
            return 0;
        }
        return arr.buffer_size();
    } catch (...) {
        return 0;
    }
}

/// Get the item size in bytes for the array's dtype
size_t mlx_array_get_itemsize(mlx_array* handle) {
    if (!handle) return 0;
    auto& arr = *reinterpret_cast<array*>(handle);
    return arr.itemsize();
}

/// Synchronize - ensure all MLX operations are complete
/// Call this before dispatching external Metal kernels
void mlx_metal_synchronize() {
    CudaGraphsEvalReadLock graphs_eval_lock;
    mlx::core::synchronize();
}

// ================================================================================
// Quantization Operations (for QuantizedKVCache)
// ================================================================================

/// Quantize a matrix along its last axis using affine quantization.
/// Returns a QuantizeResult struct with pointers to quantized weights, scales, and biases.
/// The caller is responsible for freeing all returned arrays.
///
/// @param w          Input array to quantize
/// @param group_size Number of elements per quantization group (default: 64)
/// @param bits       Number of bits for quantization (4 or 8, default: 4)
/// @param out_quantized  Output: quantized weights (packed uint8/uint32)
/// @param out_scales     Output: per-group scales
/// @param out_biases     Output: per-group biases (zero points)
/// @return true on success, false on error
bool mlx_quantize(
    mlx_array* w,
    int32_t group_size,
    int32_t bits,
    const char* mode,
    mlx_array** out_quantized,
    mlx_array** out_scales,
    mlx_array** out_biases
) {
    if (!w || !out_quantized || !out_scales || !out_biases) {
        return false;
    }

    try {
        auto& w_arr = *reinterpret_cast<array*>(w);

        std::optional<int> gs = group_size > 0 ? std::optional<int>(group_size) : std::nullopt;
        std::optional<int> b = bits > 0 ? std::optional<int>(bits) : std::nullopt;
        std::string mode_str = (mode && mode[0]) ? std::string(mode) : "affine";
        if (mlx::core::kquant::parse_mode(mode_str)) {
            throw std::invalid_argument(
                "[quantize] Quantization mode '" + mode_str +
                "' can be read but not produced.");
        }

        auto result = mlx::core::quantize(w_arr, gs, b, mode_str);

        // FP modes (mxfp4, mxfp8) return 2 arrays [quantized, scales], affine returns 3 [quantized, scales, biases]
        if (result.size() == 2) {
            *out_quantized = reinterpret_cast<mlx_array*>(new array(std::move(result[0])));
            *out_scales = reinterpret_cast<mlx_array*>(new array(std::move(result[1])));
            *out_biases = nullptr;
        } else if (result.size() == 3) {
            *out_quantized = reinterpret_cast<mlx_array*>(new array(std::move(result[0])));
            *out_scales = reinterpret_cast<mlx_array*>(new array(std::move(result[1])));
            *out_biases = reinterpret_cast<mlx_array*>(new array(std::move(result[2])));
        } else {
            std::cerr << "[MLX] quantize returned unexpected number of arrays: " << result.size() << std::endl;
            return false;
        }

        return true;
    } catch (const std::exception& e) {
        std::cerr << "[MLX] Exception in mlx_quantize: " << e.what() << std::endl;
        return false;
    } catch (...) {
        std::cerr << "[MLX] Unknown exception in mlx_quantize" << std::endl;
        return false;
    }
}

/// Dequantize a matrix that was quantized with mlx_quantize.
/// Reconstructs the original values using: value = quantized * scale + bias
///
/// @param quantized  Quantized weights from mlx_quantize
/// @param scales     Per-group scales from mlx_quantize
/// @param biases     Per-group biases from mlx_quantize (nullable for symmetric quant)
/// @param group_size Number of elements per quantization group (must match quantize)
/// @param bits       Number of bits (must match quantize)
/// @param out_dtype  Output dtype (0=float32, 5=bfloat16, 6=float16), -1 for input dtype
/// @return Dequantized array, or nullptr on error
mlx_array* mlx_dequantize(
    mlx_array* quantized,
    mlx_array* scales,
    mlx_array* biases,
    int32_t group_size,
    int32_t bits,
    int32_t out_dtype,
    const char* mode
) {
    if (!quantized || !scales) {
        return nullptr;
    }

    try {
        auto& q_arr = *reinterpret_cast<array*>(quantized);
        auto& s_arr = *reinterpret_cast<array*>(scales);

        std::optional<array> b_opt = std::nullopt;
        if (biases) {
            b_opt = *reinterpret_cast<array*>(biases);
        }

        std::optional<int> gs = group_size > 0 ? std::optional<int>(group_size) : std::nullopt;
        std::optional<int> b = bits > 0 ? std::optional<int>(bits) : std::nullopt;
        std::optional<mlx::core::Dtype> dtype = std::nullopt;
        std::string mode_str = (mode && mode[0]) ? std::string(mode) : "affine";

        if (out_dtype >= 0) {
            dtype = to_mlx_dtype(out_dtype);
        }

        if (auto layout = mlx::core::kquant::parse_mode_layout(mode_str);
            layout && layout->layout != mlx::core::kquant::Layout::RowMajor) {
            throw std::invalid_argument(
                "[dequantize] No dequantize for the " + std::string(mlx::core::kquant::kTiledSuffix) +
                " K-quant layout; dequantize the row-major arrays.");
        }
        auto kmode = mlx::core::kquant::parse_mode(mode_str);
        auto result = kmode
            ? mlx::core::kquant::dequantize(q_arr, s_arr, b_opt, gs, b, *kmode, dtype)
            : mlx::core::dequantize(q_arr, s_arr, b_opt, gs, b, mode_str, std::nullopt, dtype);

        return reinterpret_cast<mlx_array*>(new array(std::move(result)));
    } catch (const std::exception& e) {
        std::cerr << "[MLX] Exception in mlx_dequantize: " << e.what() << std::endl;
        return nullptr;
    } catch (...) {
        std::cerr << "[MLX] Unknown exception in mlx_dequantize" << std::endl;
        return nullptr;
    }
}

// Main PaddleOCR-VL forward step: embedding -> mRoPE cos/sin -> 18 layers -> norm -> LM head
void mlx_paddleocr_vl_forward_step(
    mlx_array* input_embeds_handle,
    mlx_array* const* layer_weights,
    int num_layers,
    mlx_array* final_norm_weight_handle,
    mlx_array* lm_head_weight_handle,
    mlx_array* inv_freq_handle,
    mlx_array* position_ids_handle,
    const int* mrope_section,
    int hidden_size, int num_heads, int num_kv_heads, int head_dim,
    float norm_eps,
    mlx_array* const* kv_keys_in,
    mlx_array* const* kv_values_in,
    int cache_idx_in,
    mlx_array** out_logits,
    mlx_array** out_kv_keys,
    mlx_array** out_kv_values,
    int* out_cache_idx
) {
    auto& input_embeds = *reinterpret_cast<array*>(input_embeds_handle);
    auto& final_norm_w = *reinterpret_cast<array*>(final_norm_weight_handle);
    auto& lm_head_w = *reinterpret_cast<array*>(lm_head_weight_handle);
    auto& inv_freq = *reinterpret_cast<array*>(inv_freq_handle);
    auto& position_ids = *reinterpret_cast<array*>(position_ids_handle);

    float attn_scale = 1.0f / std::sqrt(static_cast<float>(head_dim));

    // Compute mRoPE cos/sin once, then pre-section for all layers (saves ~306 ops)
    auto [mrope_cos, mrope_sin] = compute_mrope_cos_sin(inv_freq, position_ids, head_dim);
    auto [cos_final, sin_final] = compute_mrope_sectioned(mrope_cos, mrope_sin, mrope_section);

    // Cast cos/sin to match input dtype (e.g. float16/bfloat16) to avoid promoting
    // all downstream computations (Q*cos, K*cos, KV cache, SDPA) to float32.
    // Python does: cos.astype(x.dtype), sin.astype(x.dtype)
    cos_final = astype(cos_final, input_embeds.dtype());
    sin_final = astype(sin_final, input_embeds.dtype());

    // Pre-transpose all layer weights once (saves 7 transposes x (num_layers-1) = ~119 ops)
    struct LayerWeightsT {
        array norm_in, norm_post;
        array q_t, k_t, v_t, o_t, gate_t, up_t, down_t;
    };
    std::vector<LayerWeightsT> layer_w;
    layer_w.reserve(num_layers);
    for (int i = 0; i < num_layers; i++) {
        int base = i * 9;
        auto& w_q = *reinterpret_cast<array*>(layer_weights[base + 2]);
        auto& w_k = *reinterpret_cast<array*>(layer_weights[base + 3]);
        auto& w_v = *reinterpret_cast<array*>(layer_weights[base + 4]);
        auto& w_o = *reinterpret_cast<array*>(layer_weights[base + 5]);
        auto& w_gate = *reinterpret_cast<array*>(layer_weights[base + 6]);
        auto& w_up = *reinterpret_cast<array*>(layer_weights[base + 7]);
        auto& w_down = *reinterpret_cast<array*>(layer_weights[base + 8]);
        layer_w.push_back({
            *reinterpret_cast<array*>(layer_weights[base + 0]),
            *reinterpret_cast<array*>(layer_weights[base + 1]),
            transpose(w_q, {1, 0}), transpose(w_k, {1, 0}),
            transpose(w_v, {1, 0}), transpose(w_o, {1, 0}),
            transpose(w_gate, {1, 0}), transpose(w_up, {1, 0}),
            transpose(w_down, {1, 0})
        });
    }

    // Initialize per-layer KV cache state
    std::vector<std::optional<array>> kv_keys(num_layers);
    std::vector<std::optional<array>> kv_values(num_layers);
    std::vector<int> cache_indices(num_layers, cache_idx_in);

    if (kv_keys_in != nullptr && kv_values_in != nullptr) {
        for (int i = 0; i < num_layers; i++) {
            if (kv_keys_in[i] != nullptr) kv_keys[i] = *reinterpret_cast<array*>(kv_keys_in[i]);
            if (kv_values_in[i] != nullptr) kv_values[i] = *reinterpret_cast<array*>(kv_values_in[i]);
        }
    }

    // Forward through all layers
    auto hidden = input_embeds;
    for (int i = 0; i < num_layers; i++) {
        auto& lw = layer_w[i];
        hidden = paddleocr_vl_block_forward_cached(
            hidden, lw.norm_in, lw.norm_post,
            lw.q_t, lw.k_t, lw.v_t, lw.o_t, lw.gate_t, lw.up_t, lw.down_t,
            num_heads, num_kv_heads, head_dim,
            attn_scale, norm_eps,
            cos_final, sin_final,
            kv_keys[i], kv_values[i], cache_indices[i]);
    }

    // Final norm + LM head
    hidden = fast::rms_norm(hidden, std::optional<array>(final_norm_w), norm_eps, {});
    auto logits = matmul(hidden, transpose(lm_head_w, {1, 0}));

    *out_logits = reinterpret_cast<mlx_array*>(new array(std::move(logits)));

    // Output KV caches
    for (int i = 0; i < num_layers; i++) {
        out_kv_keys[i] = kv_keys[i].has_value() ? reinterpret_cast<mlx_array*>(new array(std::move(*kv_keys[i]))) : nullptr;
        out_kv_values[i] = kv_values[i].has_value() ? reinterpret_cast<mlx_array*>(new array(std::move(*kv_values[i]))) : nullptr;
    }
    *out_cache_idx = cache_indices[0];
}

// Batched PaddleOCR-VL forward step: input_embeds -> mRoPE -> layers -> norm -> LM head
// Like mlx_paddleocr_vl_forward_step but with left_padding for batched decode.
void mlx_paddleocr_vl_forward_step_batched(
    mlx_array* input_embeds_handle,
    mlx_array* const* layer_weights,
    int num_layers,
    mlx_array* final_norm_weight_handle,
    mlx_array* lm_head_weight_handle,
    mlx_array* inv_freq_handle,
    mlx_array* position_ids_handle,
    const int* mrope_section,
    int hidden_size, int num_heads, int num_kv_heads, int head_dim,
    float norm_eps,
    mlx_array* left_padding_handle,
    mlx_array* const* kv_keys_in,
    mlx_array* const* kv_values_in,
    int cache_idx_in,
    mlx_array** out_logits,
    mlx_array** out_kv_keys,
    mlx_array** out_kv_values,
    int* out_cache_idx
) {
    auto& input_embeds = *reinterpret_cast<array*>(input_embeds_handle);
    auto& final_norm_w = *reinterpret_cast<array*>(final_norm_weight_handle);
    auto& lm_head_w = *reinterpret_cast<array*>(lm_head_weight_handle);
    auto& inv_freq = *reinterpret_cast<array*>(inv_freq_handle);
    auto& position_ids = *reinterpret_cast<array*>(position_ids_handle);
    auto& left_padding = *reinterpret_cast<array*>(left_padding_handle);

    float attn_scale = 1.0f / std::sqrt(static_cast<float>(head_dim));

    // Compute mRoPE cos/sin once, then pre-section for all layers
    auto [mrope_cos, mrope_sin] = compute_mrope_cos_sin(inv_freq, position_ids, head_dim);
    auto [cos_final, sin_final] = compute_mrope_sectioned(mrope_cos, mrope_sin, mrope_section);

    cos_final = astype(cos_final, input_embeds.dtype());
    sin_final = astype(sin_final, input_embeds.dtype());

    // Pre-transpose all layer weights once
    struct LayerWeightsT {
        array norm_in, norm_post;
        array q_t, k_t, v_t, o_t, gate_t, up_t, down_t;
    };
    std::vector<LayerWeightsT> layer_w;
    layer_w.reserve(num_layers);
    for (int i = 0; i < num_layers; i++) {
        int base = i * 9;
        auto& w_q = *reinterpret_cast<array*>(layer_weights[base + 2]);
        auto& w_k = *reinterpret_cast<array*>(layer_weights[base + 3]);
        auto& w_v = *reinterpret_cast<array*>(layer_weights[base + 4]);
        auto& w_o = *reinterpret_cast<array*>(layer_weights[base + 5]);
        auto& w_gate = *reinterpret_cast<array*>(layer_weights[base + 6]);
        auto& w_up = *reinterpret_cast<array*>(layer_weights[base + 7]);
        auto& w_down = *reinterpret_cast<array*>(layer_weights[base + 8]);
        layer_w.push_back({
            *reinterpret_cast<array*>(layer_weights[base + 0]),
            *reinterpret_cast<array*>(layer_weights[base + 1]),
            transpose(w_q, {1, 0}), transpose(w_k, {1, 0}),
            transpose(w_v, {1, 0}), transpose(w_o, {1, 0}),
            transpose(w_gate, {1, 0}), transpose(w_up, {1, 0}),
            transpose(w_down, {1, 0})
        });
    }

    // Initialize per-layer KV cache state
    std::vector<std::optional<array>> kv_keys(num_layers);
    std::vector<std::optional<array>> kv_values(num_layers);
    std::vector<int> cache_indices(num_layers, cache_idx_in);

    if (kv_keys_in != nullptr && kv_values_in != nullptr) {
        for (int i = 0; i < num_layers; i++) {
            if (kv_keys_in[i] != nullptr) kv_keys[i] = *reinterpret_cast<array*>(kv_keys_in[i]);
            if (kv_values_in[i] != nullptr) kv_values[i] = *reinterpret_cast<array*>(kv_values_in[i]);
        }
    }

    // Forward through all layers with batched mask
    auto hidden = input_embeds;
    for (int i = 0; i < num_layers; i++) {
        auto& lw = layer_w[i];
        hidden = paddleocr_vl_block_forward_batched(
            hidden, lw.norm_in, lw.norm_post,
            lw.q_t, lw.k_t, lw.v_t, lw.o_t, lw.gate_t, lw.up_t, lw.down_t,
            num_heads, num_kv_heads, head_dim,
            attn_scale, norm_eps,
            cos_final, sin_final,
            kv_keys[i], kv_values[i], cache_indices[i],
            left_padding);
    }

    // Final norm + LM head
    hidden = fast::rms_norm(hidden, std::optional<array>(final_norm_w), norm_eps, {});
    auto logits = matmul(hidden, transpose(lm_head_w, {1, 0}));

    *out_logits = reinterpret_cast<mlx_array*>(new array(std::move(logits)));

    for (int i = 0; i < num_layers; i++) {
        out_kv_keys[i] = kv_keys[i].has_value() ? reinterpret_cast<mlx_array*>(new array(std::move(*kv_keys[i]))) : nullptr;
        out_kv_values[i] = kv_values[i].has_value() ? reinterpret_cast<mlx_array*>(new array(std::move(*kv_values[i]))) : nullptr;
    }
    *out_cache_idx = cache_indices[0];
}

mlx_array* mlx_conv2d(
    mlx_array* input,
    mlx_array* weight,
    int stride_h, int stride_w,
    int padding_h, int padding_w,
    int dilation_h, int dilation_w,
    int groups
) {
    auto inp = reinterpret_cast<mlx::core::array*>(input);
    auto wt = reinterpret_cast<mlx::core::array*>(weight);
    mlx::core::array result = mlx::core::conv2d(
        *inp, *wt,
        {stride_h, stride_w},
        {padding_h, padding_w},
        {dilation_h, dilation_w},
        groups
    );
    return reinterpret_cast<mlx_array*>(new mlx::core::array(std::move(result)));
}

mlx_array* mlx_conv3d(
    mlx_array* input,
    mlx_array* weight,
    int stride_d, int stride_h, int stride_w,
    int padding_d, int padding_h, int padding_w,
    int dilation_d, int dilation_h, int dilation_w,
    int groups
) {
    try {
        auto inp = reinterpret_cast<mlx::core::array*>(input);
        auto wt = reinterpret_cast<mlx::core::array*>(weight);
        mlx::core::array result = mlx::core::conv3d(
            *inp, *wt,
            std::tuple<int, int, int>{stride_d, stride_h, stride_w},
            std::tuple<int, int, int>{padding_d, padding_h, padding_w},
            std::tuple<int, int, int>{dilation_d, dilation_h, dilation_w},
            groups
        );
        return reinterpret_cast<mlx_array*>(new mlx::core::array(std::move(result)));
    } catch (const std::exception& e) {
        std::cerr << "mlx_conv3d error: " << e.what() << std::endl;
        return nullptr;
    }
}

mlx_array* mlx_conv_transpose2d(
    mlx_array* input,
    mlx_array* weight,
    int stride_h, int stride_w,
    int padding_h, int padding_w,
    int dilation_h, int dilation_w,
    int groups
) {
    auto inp = reinterpret_cast<mlx::core::array*>(input);
    auto wt = reinterpret_cast<mlx::core::array*>(weight);

    // Output padding is hardcoded to (0, 0) since current usage (DBHead) requires
    // exact upsampling with kernel=2, stride=2, padding=0:
    //   output_h = (input_h - 1) * stride_h - 2*padding_h + kernel_h + output_padding_h
    //            = (input_h - 1) * 2 - 0 + 2 + 0 = 2 * input_h (exact 2x)
    // For future use cases requiring non-zero output_padding, expose as parameter.
    mlx::core::array result = mlx::core::conv_transpose2d(
        *inp, *wt,
        std::pair<int,int>{stride_h, stride_w},
        std::pair<int,int>{padding_h, padding_w},
        std::pair<int,int>{dilation_h, dilation_w},
        std::pair<int,int>{0, 0},
        groups
    );
    return reinterpret_cast<mlx_array*>(new mlx::core::array(std::move(result)));
}

// ============================================
// Conv1d
// ============================================

mlx_array* mlx_conv_transpose1d(
    mlx_array* input, mlx_array* weight, int stride, int padding,
    int dilation, int output_padding, int groups
) {
    try {
        auto& x = *reinterpret_cast<mlx::core::array*>(input);
        auto& w = *reinterpret_cast<mlx::core::array*>(weight);
        return reinterpret_cast<mlx_array*>(new mlx::core::array(
            mlx::core::conv_transpose1d(x, w, stride, padding, dilation, output_padding, groups)));
    } catch (const std::exception& e) {
        std::cerr << "mlx_conv_transpose1d error: " << e.what() << std::endl;
        return nullptr;
    }
}

mlx_array* mlx_conv1d(
    mlx_array* input,
    mlx_array* weight,
    int stride,
    int padding,
    int dilation,
    int groups
) {
    try {
        auto inp = reinterpret_cast<mlx::core::array*>(input);
        auto wt = reinterpret_cast<mlx::core::array*>(weight);
        mlx::core::array result = mlx::core::conv1d(
            *inp, *wt, stride, padding, dilation, groups
        );
        return reinterpret_cast<mlx_array*>(new mlx::core::array(std::move(result)));
    } catch (const std::exception& e) {
        std::cerr << "mlx_conv1d error: " << e.what() << std::endl;
        return nullptr;
    }
}

// ============================================
// Gather MM (for MoE / SwitchLinear)
// ============================================

mlx_array* mlx_gather_mm(
    mlx_array* a,
    mlx_array* b,
    mlx_array* lhs_indices,
    mlx_array* rhs_indices,
    bool sorted_indices
) {
    try {
        auto a_arr = reinterpret_cast<mlx::core::array*>(a);
        auto b_arr = reinterpret_cast<mlx::core::array*>(b);

        // Build optional index arrays - nullptr means no indexing on that side
        std::optional<mlx::core::array> lhs_opt = std::nullopt;
        std::optional<mlx::core::array> rhs_opt = std::nullopt;
        if (lhs_indices != nullptr) {
            lhs_opt = *reinterpret_cast<mlx::core::array*>(lhs_indices);
        }
        if (rhs_indices != nullptr) {
            rhs_opt = *reinterpret_cast<mlx::core::array*>(rhs_indices);
        }

        mlx::core::array result = mlx::core::gather_mm(
            *a_arr, *b_arr, lhs_opt, rhs_opt, sorted_indices
        );
        return reinterpret_cast<mlx_array*>(new mlx::core::array(std::move(result)));
    } catch (const std::exception& e) {
        std::cerr << "mlx_gather_mm error: " << e.what() << std::endl;
        return nullptr;
    }
}

// ============================================
// Quantized Matmul (for QuantizedLinear)
// ============================================

mlx_array* mlx_quantized_matmul(
    mlx_array* x,
    mlx_array* w,
    mlx_array* scales,
    mlx_array* biases,        // nullable
    bool transpose,
    int group_size,
    int bits,
    const char* mode          // "affine" or "none"
) {
    try {
        auto x_arr = reinterpret_cast<mlx::core::array*>(x);
        auto w_arr = reinterpret_cast<mlx::core::array*>(w);
        auto scales_arr = reinterpret_cast<mlx::core::array*>(scales);

        std::optional<mlx::core::array> biases_opt = std::nullopt;
        if (biases != nullptr) {
            biases_opt = *reinterpret_cast<mlx::core::array*>(biases);
        }

        std::string mode_str(mode ? mode : "affine");

        // "q4k" or "q4k@t64" (the Tiled64 weight layout, mlx_kquant.h).
        auto kmode = mlx::core::kquant::parse_mode_layout(mode_str);
        mlx::core::array result = kmode
            ? mlx::core::kquant::quantized_matmul(
                  *x_arr, *w_arr, *scales_arr, biases_opt, transpose,
                  std::optional<int>(group_size), std::optional<int>(bits),
                  kmode->mode, {}, kmode->layout)
            : mlx::core::quantized_matmul(
                  *x_arr, *w_arr, *scales_arr, biases_opt, transpose,
                  std::optional<int>(group_size), std::optional<int>(bits),
                  mode_str);
        // The portable prefill GEMM reads row-major bytes only (it parses the
        // bare mode, so a tiled mode string never matches).
        if (auto portable = mlx::core::portable_kquant_matmul(
                *x_arr, *w_arr, *scales_arr, biases_opt, transpose, group_size, bits, mode_str))
            result = std::move(*portable);
        return reinterpret_cast<mlx_array*>(new mlx::core::array(std::move(result)));
    } catch (const std::exception& e) {
        std::cerr << "mlx_quantized_matmul error: " << e.what() << std::endl;
        return nullptr;
    }
}

bool mlx_kquant_lane_tier_available(const char* mode, int bits, int n, int k) {
    try {
        return lane_tier_mode(mode, bits, n, k).has_value();
    } catch (const std::exception& e) {
        std::cerr << "mlx_kquant_lane_tier_available error: " << e.what() << std::endl;
        return false;
    }
}

// x [16 | 24 | 32, K] bfloat16 of 8-row lanes on the 16/32-row tier: each
// lane's rows get the bits of an 8-row call. Null when the projection or x
// does not fit (mlx_kquant_lane_tier_available asks first).
mlx_array* mlx_quantized_matmul_lane_tier(
    mlx_array* x,
    mlx_array* w,
    mlx_array* scales,
    mlx_array* biases,
    int group_size,
    int bits,
    const char* mode) {
    try {
        if (!x || !w || !scales || !biases)
            return nullptr;
        auto& x_arr = *reinterpret_cast<mlx::core::array*>(x);
        auto& w_arr = *reinterpret_cast<mlx::core::array*>(w);
        if (x_arr.ndim() != 2 || w_arr.ndim() != 2 || x_arr.dtype() != mlx::core::bfloat16)
            return nullptr;
        const int rows = x_arr.shape(0);
        if (rows != 16 && rows != 24 && rows != 32)
            return nullptr;
        auto kmode = lane_tier_mode(mode, bits, w_arr.shape(0), x_arr.shape(1));
        if (!kmode)
            return nullptr;
        auto result = mlx::core::kquant::quantized_matmul(
            x_arr, w_arr, *reinterpret_cast<mlx::core::array*>(scales),
            *reinterpret_cast<mlx::core::array*>(biases), true,
            std::optional<int>(group_size), std::optional<int>(bits), *kmode, {},
            mlx::core::kquant::Layout::Tiled64, true);
        return reinterpret_cast<mlx_array*>(new mlx::core::array(std::move(result)));
    } catch (const std::exception& e) {
        std::cerr << "mlx_quantized_matmul_lane_tier error: " << e.what() << std::endl;
        return nullptr;
    }
}

// BF16 x times an affine projection with F32 scales/biases, BF16 result, no
// F32 copy of x or of the result where the F32 path would run qmv_wide. Null
// unless the operands have exactly that form; the caller then takes
// mlx_quantized_matmul.
mlx_array* mlx_quantized_matmul_affine_bf16(
    mlx_array* x,
    mlx_array* w,
    mlx_array* scales,
    mlx_array* biases,
    int group_size,
    int bits) {
    try {
        if (!x || !w || !scales || !biases)
            return nullptr;
        auto out = mlx::core::affine_mixed::quantized_matmul(
            *reinterpret_cast<mlx::core::array*>(x),
            *reinterpret_cast<mlx::core::array*>(w),
            *reinterpret_cast<mlx::core::array*>(scales),
            *reinterpret_cast<mlx::core::array*>(biases),
            group_size,
            bits,
            mlx::core::Device::gpu);
        if (!out)
            return nullptr;
        return reinterpret_cast<mlx_array*>(new mlx::core::array(std::move(*out)));
    } catch (const std::exception& e) {
        std::cerr << "mlx_quantized_matmul_affine_bf16 error: " << e.what() << std::endl;
        return nullptr;
    }
}

// ============================================
// Gather QMM (for QuantizedSwitchLinear / MoE)
// ============================================

mlx_array* mlx_gather_qmm(
    mlx_array* x,
    mlx_array* w,
    mlx_array* scales,
    mlx_array* biases,        // nullable
    mlx_array* lhs_indices,   // nullable
    mlx_array* rhs_indices,   // nullable
    bool transpose,
    int group_size,
    int bits,
    const char* mode,         // "affine" or "none"
    bool sorted_indices
) {
    try {
        auto x_arr = reinterpret_cast<mlx::core::array*>(x);
        auto w_arr = reinterpret_cast<mlx::core::array*>(w);
        auto scales_arr = reinterpret_cast<mlx::core::array*>(scales);

        std::optional<mlx::core::array> biases_opt = std::nullopt;
        if (biases != nullptr) {
            biases_opt = *reinterpret_cast<mlx::core::array*>(biases);
        }

        std::optional<mlx::core::array> lhs_opt = std::nullopt;
        std::optional<mlx::core::array> rhs_opt = std::nullopt;
        if (lhs_indices != nullptr) {
            lhs_opt = *reinterpret_cast<mlx::core::array*>(lhs_indices);
        }
        if (rhs_indices != nullptr) {
            rhs_opt = *reinterpret_cast<mlx::core::array*>(rhs_indices);
        }

        std::string mode_str(mode ? mode : "affine");

        if (auto layout = mlx::core::kquant::parse_mode_layout(mode_str);
            layout && layout->layout != mlx::core::kquant::Layout::RowMajor) {
            throw std::invalid_argument(
                "[gather_qmm] No gather for the " + std::string(mlx::core::kquant::kTiledSuffix) +
                " K-quant layout; experts stay row-major.");
        }
        auto kmode = mlx::core::kquant::parse_mode(mode_str);
        mlx::core::array result = kmode
            ? mlx::core::kquant::gather_qmm(
                  *x_arr, *w_arr, *scales_arr, biases_opt, lhs_opt, rhs_opt,
                  transpose, std::optional<int>(group_size),
                  std::optional<int>(bits), *kmode, sorted_indices)
            : mlx::core::gather_qmm(
                  *x_arr, *w_arr, *scales_arr, biases_opt, lhs_opt, rhs_opt,
                  transpose, std::optional<int>(group_size),
                  std::optional<int>(bits), mode_str, std::nullopt,
                  sorted_indices);
        return reinterpret_cast<mlx_array*>(new mlx::core::array(std::move(result)));
    } catch (const std::exception& e) {
        std::cerr << "mlx_gather_qmm error: " << e.what() << std::endl;
        return nullptr;
    }
}

// K-quant row-major experts only: x [..B, 1, K] through w[rhs_indices].T,
// rhs_indices [..B] ascending (kquant::gather_qmm_sorted_rhs).
mlx_array* mlx_kquant_gather_qmm_sorted(
    mlx_array* x,
    mlx_array* w,
    mlx_array* scales,
    mlx_array* biases,
    mlx_array* rhs_indices,
    int group_size,
    int bits,
    const char* mode
) {
    try {
        std::string mode_str(mode ? mode : "");
        auto layout = mlx::core::kquant::parse_mode_layout(mode_str);
        auto kmode = mlx::core::kquant::parse_mode(mode_str);
        if (!layout || !kmode || layout->layout != mlx::core::kquant::Layout::RowMajor) {
            throw std::invalid_argument(
                "[gather_qmm_sorted] needs a row-major K-quant mode, got '" + mode_str + "'.");
        }
        if (biases == nullptr) {
            throw std::invalid_argument("[gather_qmm_sorted] K-quant needs biases.");
        }
        auto result = mlx::core::kquant::gather_qmm_sorted_rhs(
            *reinterpret_cast<mlx::core::array*>(x),
            *reinterpret_cast<mlx::core::array*>(w),
            *reinterpret_cast<mlx::core::array*>(scales),
            *reinterpret_cast<mlx::core::array*>(biases),
            *reinterpret_cast<mlx::core::array*>(rhs_indices),
            std::optional<int>(group_size), std::optional<int>(bits), *kmode);
        return reinterpret_cast<mlx_array*>(new mlx::core::array(std::move(result)));
    } catch (const std::exception& e) {
        std::cerr << "mlx_kquant_gather_qmm_sorted error: " << e.what() << std::endl;
        return nullptr;
    }
}

}  // extern "C" — close briefly for Cohere-ASR v2 C++ plans

namespace {

std::vector<array> cohere_silu_impl(const std::vector<array>& inputs) {
  return {inputs[0] * sigmoid(inputs[0])};
}

array cohere_silu(const array& x) {
  static auto fn = mlx::core::compile(cohere_silu_impl, /*shapeless=*/true);
  return fn({x})[0];
}

std::pair<array, array> cohere_fused_add_scaled_bias_rmsnorm(
    const array& x,
    const array& delta,
    const std::optional<array>& bias_opt,
    const array& w,
    float eps_f32,
    float res_scale) {
  if (!fused_add_rmsnorm_disabled()) {
#ifdef MLX_NODE_METAL_ENABLED
    if (auto outs = cohere_asr_add_scaled_bias_rmsnorm_metal(
            x, delta, bias_opt.has_value() ? &*bias_opt : nullptr, w, eps_f32,
            res_scale)) {
      return std::move(*outs);
    }
#endif
    mlx_array* out_h = nullptr;
    mlx_array* out_normed = nullptr;
    const bool ok = mlx_fused_add_scaled_bias_rmsnorm(
        reinterpret_cast<mlx_array*>(const_cast<array*>(&x)),
        reinterpret_cast<mlx_array*>(const_cast<array*>(&delta)),
        bias_opt.has_value()
            ? reinterpret_cast<mlx_array*>(const_cast<array*>(&*bias_opt))
            : nullptr,
        reinterpret_cast<mlx_array*>(const_cast<array*>(&w)),
        eps_f32,
        res_scale,
        &out_h,
        &out_normed);
    if (ok && out_h && out_normed) {
      std::unique_ptr<array> h_ptr(reinterpret_cast<array*>(out_h));
      std::unique_ptr<array> n_ptr(reinterpret_cast<array*>(out_normed));
      return {std::move(*h_ptr), std::move(*n_ptr)};
    }
    if (out_h) delete reinterpret_cast<array*>(out_h);
    if (out_normed) delete reinterpret_cast<array*>(out_normed);
  }
  array d = bias_opt.has_value() ? (delta + *bias_opt) : delta;
  if (res_scale != 1.0f) {
    d = d * array(res_scale, d.dtype());
  }
  auto h = x + d;
  auto normed = fast::rms_norm(h, std::optional<array>(w), eps_f32, {});
  return {std::move(h), std::move(normed)};
}

array cohere_stacked_gate_bias(
    const array& stacked,
    const std::optional<array>& bias_opt,
    bool is_swiglu) {
#ifdef MLX_NODE_METAL_ENABLED
  if (auto out = cohere_asr_stacked_gate_bias_metal(
          stacked, bias_opt.has_value() ? &*bias_opt : nullptr, is_swiglu)) {
    return std::move(*out);
  }
#endif
  mlx_array* out = mlx_stacked_gate_bias(
      reinterpret_cast<mlx_array*>(const_cast<array*>(&stacked)),
      bias_opt.has_value()
          ? reinterpret_cast<mlx_array*>(const_cast<array*>(&*bias_opt))
          : nullptr,
      is_swiglu);
  if (out != nullptr) {
    std::unique_ptr<array> ptr(reinterpret_cast<array*>(out));
    return std::move(*ptr);
  }
  array x = bias_opt.has_value() ? (stacked + *bias_opt) : stacked;
  const int64_t inter = x.shape(-1) / 2;
  Shape start_a(x.ndim(), 0);
  Shape end_a = x.shape();
  end_a.back() = static_cast<ShapeElem>(inter);
  Shape start_b(x.ndim(), 0);
  start_b.back() = static_cast<ShapeElem>(inter);
  Shape end_b = x.shape();
  auto a = slice(x, start_a, end_a);
  auto b = slice(x, start_b, end_b);
  if (is_swiglu) {
    return qwen35_common::swiglu(a, b);
  }
  return a * sigmoid(b);
}

struct FusedCohereEncLayer {
  array norm_ff1_w;
  array norm_self_att_w;
  array norm_conv_w;
  array norm_ff2_w;
  array q_norm_w;
  array k_norm_w;

  // FF1
  bool ff1_stacked = false;
  std::optional<FusedLinearWeight> ff1_gate_up;
  std::optional<array> ff1_gate_up_bias;
  std::optional<FusedLinearWeight> ff1_gate;
  std::optional<FusedLinearWeight> ff1_up;
  FusedLinearWeight ff1_down;
  std::optional<array> ff1_down_bias;

  // Self-attention
  bool qkv_stacked = false;
  std::optional<FusedLinearWeight> w_qkv;
  std::optional<FusedLinearWeight> w_q;
  std::optional<FusedLinearWeight> w_k;
  std::optional<FusedLinearWeight> w_v;
  FusedLinearWeight w_o;
  std::optional<array> o_bias;

  // Conv module (BN1d pre-folded into dw_weight / dw_bias!)
  FusedLinearWeight pw1;
  std::optional<array> pw1_bias;
  array dw_weight;
  std::optional<array> dw_weight_kc;  // pre-transposed contiguous [9, C] for AOT Metal
  array dw_bias;
  FusedLinearWeight pw2;
  std::optional<array> pw2_bias;

  // FF2
  bool ff2_stacked = false;
  std::optional<FusedLinearWeight> ff2_gate_up;
  std::optional<array> ff2_gate_up_bias;
  std::optional<FusedLinearWeight> ff2_gate;
  std::optional<FusedLinearWeight> ff2_up;
  FusedLinearWeight ff2_down;
  std::optional<array> ff2_down_bias;
};

struct FusedCohereCrossKvProj {
  FusedLinearWeight w_k;
  FusedLinearWeight w_v;
  array k_norm_w;
};

struct FusedCohereDecLayer {
  array self_norm_w;
  array cross_norm_w;
  array ffn_norm_w;
  array self_q_norm_w;
  array self_k_norm_w;
  array cross_q_norm_w;

  bool self_qkv_stacked = false;
  std::optional<FusedLinearWeight> self_qkv;
  std::optional<FusedLinearWeight> self_q;
  std::optional<FusedLinearWeight> self_k;
  std::optional<FusedLinearWeight> self_v;
  FusedLinearWeight self_o;

  FusedLinearWeight cross_q;
  FusedLinearWeight cross_o;

  bool ffn_stacked = false;
  std::optional<FusedLinearWeight> ffn_gate_up;
  std::optional<FusedLinearWeight> ffn_gate;
  std::optional<FusedLinearWeight> ffn_up;
  FusedLinearWeight ffn_down;
};

}  // namespace

struct mlx_cohere_asr_encoder_plan {
  array conv0_w, conv0_b;
  array conv2_w, conv2_b;
  array conv3_w, conv3_b;
  std::optional<array> conv3_w_2d_t;  // 1x1 conv3 squeezed to [I, O] transposed view
  array conv5_w, conv5_b;
  array conv6_w, conv6_b;
  std::optional<array> conv6_w_2d_t;  // 1x1 conv6 squeezed to [I, O] transposed view
  FusedLinearWeight subsampler_linear;

  std::vector<FusedCohereEncLayer> layers;
  array out_norm_w;
  FusedLinearWeight bridge;
  bool cross_kv_stacked = false;
  std::optional<FusedLinearWeight> cross_kv_all;
  std::optional<array> cross_k_norm_all;
  std::vector<array> cross_k_norm_weights;
  std::vector<FusedCohereCrossKvProj> cross_kv_projs;
  array zero_offset_i32;

  int num_dec_layers;
  int hidden_size;
  int num_heads;
  int head_dim;
  int intermediate_size;
  int conv_kernel_size;
  int subsampling_channels;
  float rope_theta;
  float norm_eps;
  float ff_residual_scale;
  int word_timestamp_layer;
  int word_boundary_layer;
  int dec_num_heads;
  int dec_head_dim;
  int quant_group_size;
  int quant_bits;
  std::string quant_mode;
};

struct mlx_cohere_asr_decoder_plan {
  array embedding_weight;
  std::optional<array> embedding_scales;
  std::optional<array> embedding_biases;
  std::vector<FusedCohereDecLayer> layers;
  array final_norm_w;
  FusedLinearWeight lm_head;
  std::vector<array> pos_offsets;

  int hidden_size;
  int num_heads;
  int num_kv_heads;
  int head_dim;
  int intermediate_size;
  int vocab_size;
  float rope_theta;
  float norm_eps;
  int quant_group_size;
  int quant_bits;
  std::string quant_mode;
  bool dense_bf16_fused_m1_ready = false;
};

extern "C" {

mlx_cohere_asr_encoder_plan* mlx_cohere_asr_encoder_plan_create(
    mlx_array* const* subsampler_weights,
    mlx_array* subsampler_linear_scales,
    mlx_array* subsampler_linear_biases,
    mlx_array* const* layer_weights,
    mlx_array* const* layer_quant_scales,
    mlx_array* const* layer_quant_biases,
    mlx_array* out_norm_weight,
    mlx_array* bridge_weight,
    mlx_array* bridge_scales,
    mlx_array* bridge_biases,
    mlx_array* const* cross_kv_weights,
    mlx_array* const* cross_kv_scales,
    mlx_array* const* cross_kv_biases,
    int num_layers,
    int num_dec_layers,
    int hidden_size,
    int num_heads,
    int head_dim,
    int intermediate_size,
    int conv_kernel_size,
    int subsampling_channels,
    float rope_theta,
    float norm_eps,
    float ff_residual_scale,
    int word_timestamp_layer,
    int word_boundary_layer,
    int dec_num_heads,
    int dec_head_dim,
    int quant_group_size,
    int quant_bits,
    const char* quant_mode) {
  if (!subsampler_weights || !layer_weights || !out_norm_weight ||
      !bridge_weight || !cross_kv_weights || num_layers <= 0 ||
      num_dec_layers <= 0 || hidden_size <= 0 || num_heads <= 0 ||
      head_dim <= 0 || intermediate_size <= 0 || conv_kernel_size <= 0 ||
      (conv_kernel_size % 2) == 0 || subsampling_channels <= 0 ||
      dec_num_heads <= 0 || dec_head_dim <= 0) {
    return nullptr;
  }
  try {
    for (int j = 0; j < 12; ++j) {
      if (!subsampler_weights[j]) return nullptr;
    }
    const std::string qmode = quant_mode ? std::string(quant_mode) : std::string("affine");
    const auto klayout = mlx::core::kquant::parse_mode_layout(qmode);
    const bool is_tiled_kquant =
        klayout.has_value() && klayout->layout != mlx::core::kquant::Layout::RowMajor;
    std::vector<array> to_eval;
    to_eval.reserve(static_cast<size_t>(num_layers) * 18 + 32);

    auto get_opt = [](mlx_array* const* arr, int idx) -> const array* {
      return (arr && arr[idx]) ? reinterpret_cast<const array*>(arr[idx]) : nullptr;
    };
    auto get_req = [](mlx_array* const* arr, int idx) -> const array& {
      return *reinterpret_cast<const array*>(arr[idx]);
    };

    auto sub_lin = make_single_linear(
        get_req(subsampler_weights, 10),
        subsampler_linear_scales ? reinterpret_cast<const array*>(subsampler_linear_scales) : nullptr,
        subsampler_linear_biases ? reinterpret_cast<const array*>(subsampler_linear_biases) : nullptr,
        &get_req(subsampler_weights, 11),
        &to_eval);

    // Pre-squeeze 1x1 conv3 and conv6 weights [O, 1, 1, I] into 2D transposed [I, O]
    // views over contiguous [O, I] so they execute as fast Steel/NAX 2D GEMMs.
    auto make_1x1_conv_weight_t = [&](const array& w) -> std::optional<array> {
      if (w.ndim() == 4 && w.shape(1) == 1 && w.shape(2) == 1) {
        auto w2d = contiguous(
            reshape(w, {w.shape(0), w.shape(3)}), /*allow_col_major=*/false);
        auto wt = transpose(w2d, {1, 0});
        to_eval.push_back(std::move(w2d));
        to_eval.push_back(wt);
        return wt;
      }
      return std::nullopt;
    };
    auto conv3_w_2d_t = make_1x1_conv_weight_t(get_req(subsampler_weights, 4));
    auto conv6_w_2d_t = make_1x1_conv_weight_t(get_req(subsampler_weights, 8));

    std::vector<FusedCohereEncLayer> layers;
    layers.reserve(static_cast<size_t>(num_layers));
    for (int i = 0; i < num_layers; ++i) {
      const int wb = i * 29;
      const int qb = i * 12;
      for (int j = 0; j < 18; ++j) {
        if (!layer_weights[wb + j]) return nullptr;
      }
      if (!layer_weights[wb + 27] || !layer_weights[wb + 28]) return nullptr;

      auto build_gate_up = [&](int g_w_idx, int u_w_idx, int g_q_idx, int u_q_idx,
                               int g_b_idx, int u_b_idx,
                               bool& stacked_out,
                               std::optional<FusedLinearWeight>& gu_out,
                               std::optional<array>& gu_bias_out,
                               std::optional<FusedLinearWeight>& g_out,
                               std::optional<FusedLinearWeight>& u_out) {
        const array* bg = get_opt(layer_weights, wb + g_b_idx);
        const array* bu = get_opt(layer_weights, wb + u_b_idx);
        std::vector<const array*> ws = {&get_req(layer_weights, wb + g_w_idx),
                                        &get_req(layer_weights, wb + u_w_idx)};
        std::vector<const array*> ss = {get_opt(layer_quant_scales, qb + g_q_idx),
                                        get_opt(layer_quant_scales, qb + u_q_idx)};
        std::vector<const array*> bs = {get_opt(layer_quant_biases, qb + g_q_idx),
                                        get_opt(layer_quant_biases, qb + u_q_idx)};
        const bool bias_compat = (bg != nullptr) == (bu != nullptr);
        if (bias_compat && can_stack_linears(ws, ss, bs, is_tiled_kquant)) {
          stacked_out = true;
          gu_out = make_stacked_linear(ws, ss, bs, to_eval);
          if (bg && bu) {
            auto sb = concatenate({*bg, *bu}, 0);
            to_eval.push_back(sb);
            gu_bias_out = std::move(sb);
          }
        } else {
          stacked_out = false;
          g_out = make_single_linear(*ws[0], ss[0], bs[0], bg, &to_eval);
          u_out = make_single_linear(*ws[1], ss[1], bs[1], bu, &to_eval);
        }
      };

      FusedCohereEncLayer l{
          get_req(layer_weights, wb + 0),
          get_req(layer_weights, wb + 1),
          get_req(layer_weights, wb + 2),
          get_req(layer_weights, wb + 3),
          get_req(layer_weights, wb + 4),
          get_req(layer_weights, wb + 5),
          false, std::nullopt, std::nullopt, std::nullopt, std::nullopt,
          make_single_linear(get_req(layer_weights, wb + 8),
                             get_opt(layer_quant_scales, qb + 2),
                             get_opt(layer_quant_biases, qb + 2),
                             nullptr, &to_eval),
          get_opt(layer_weights, wb + 20)
              ? std::optional<array>(*get_opt(layer_weights, wb + 20))
              : std::nullopt,
          false, std::nullopt, std::nullopt, std::nullopt, std::nullopt,
          make_single_linear(get_req(layer_weights, wb + 12),
                             get_opt(layer_quant_scales, qb + 6),
                             get_opt(layer_quant_biases, qb + 6),
                             nullptr, &to_eval),
          get_opt(layer_weights, wb + 21)
              ? std::optional<array>(*get_opt(layer_weights, wb + 21))
              : std::nullopt,
          make_single_linear(get_req(layer_weights, wb + 13),
                             get_opt(layer_quant_scales, qb + 7),
                             get_opt(layer_quant_biases, qb + 7),
                             nullptr, &to_eval),
          get_opt(layer_weights, wb + 22)
              ? std::optional<array>(*get_opt(layer_weights, wb + 22))
              : std::nullopt,
          get_req(layer_weights, wb + 27),
          std::nullopt,
          get_req(layer_weights, wb + 28),
          make_single_linear(get_req(layer_weights, wb + 14),
                             get_opt(layer_quant_scales, qb + 8),
                             get_opt(layer_quant_biases, qb + 8),
                             nullptr, &to_eval),
          get_opt(layer_weights, wb + 23)
              ? std::optional<array>(*get_opt(layer_weights, wb + 23))
              : std::nullopt,
          false, std::nullopt, std::nullopt, std::nullopt, std::nullopt,
          make_single_linear(get_req(layer_weights, wb + 17),
                             get_opt(layer_quant_scales, qb + 11),
                             get_opt(layer_quant_biases, qb + 11),
                             nullptr, &to_eval),
          get_opt(layer_weights, wb + 26)
              ? std::optional<array>(*get_opt(layer_weights, wb + 26))
              : std::nullopt,
      };

      build_gate_up(6, 7, 0, 1, 18, 19,
                    l.ff1_stacked, l.ff1_gate_up, l.ff1_gate_up_bias, l.ff1_gate, l.ff1_up);
      build_gate_up(15, 16, 9, 10, 24, 25,
                    l.ff2_stacked, l.ff2_gate_up, l.ff2_gate_up_bias, l.ff2_gate, l.ff2_up);

      std::vector<const array*> qkv_ws = {&get_req(layer_weights, wb + 9),
                                          &get_req(layer_weights, wb + 10),
                                          &get_req(layer_weights, wb + 11)};
      std::vector<const array*> qkv_ss = {get_opt(layer_quant_scales, qb + 3),
                                          get_opt(layer_quant_scales, qb + 4),
                                          get_opt(layer_quant_scales, qb + 5)};
      std::vector<const array*> qkv_bs = {get_opt(layer_quant_biases, qb + 3),
                                          get_opt(layer_quant_biases, qb + 4),
                                          get_opt(layer_quant_biases, qb + 5)};
      if (can_stack_linears(qkv_ws, qkv_ss, qkv_bs, is_tiled_kquant)) {
        l.qkv_stacked = true;
        l.w_qkv = make_stacked_linear(qkv_ws, qkv_ss, qkv_bs, to_eval);
      } else {
        l.qkv_stacked = false;
        l.w_q = make_single_linear(*qkv_ws[0], qkv_ss[0], qkv_bs[0], nullptr, &to_eval);
        l.w_k = make_single_linear(*qkv_ws[1], qkv_ss[1], qkv_bs[1], nullptr, &to_eval);
        l.w_v = make_single_linear(*qkv_ws[2], qkv_ss[2], qkv_bs[2], nullptr, &to_eval);
      }
      if (conv_kernel_size == 9 && (hidden_size % 4) == 0 &&
          l.dw_weight.ndim() == 3 && l.dw_weight.shape(0) == hidden_size &&
          l.dw_weight.shape(1) == 9 && l.dw_weight.shape(2) == 1) {
        auto dw_kc = contiguous(
            transpose(reshape(l.dw_weight, {hidden_size, 9}), {1, 0}),
            /*allow_col_major=*/false);
        to_eval.push_back(dw_kc);
        l.dw_weight_kc = std::move(dw_kc);
      }
      layers.push_back(std::move(l));
    }

    auto bridge = make_single_linear(
        *reinterpret_cast<const array*>(bridge_weight),
        bridge_scales ? reinterpret_cast<const array*>(bridge_scales) : nullptr,
        bridge_biases ? reinterpret_cast<const array*>(bridge_biases) : nullptr,
        nullptr,
        &to_eval);

    for (int d = 0; d < num_dec_layers; ++d) {
      if (!cross_kv_weights[d * 3] || !cross_kv_weights[d * 3 + 1] ||
          !cross_kv_weights[d * 3 + 2]) {
        return nullptr;
      }
    }

    bool cross_kv_stacked = false;
    std::optional<FusedLinearWeight> cross_kv_all;
    std::optional<array> cross_k_norm_all;
    std::vector<array> cross_k_norm_weights;
    std::vector<FusedCohereCrossKvProj> cross_kv_projs;

    if (num_dec_layers >= 1 && num_dec_layers <= 12) {
      std::vector<const array*> kv_ws;
      std::vector<const array*> kv_ss;
      std::vector<const array*> kv_bs;
      std::vector<array> kn_ws;
      kv_ws.reserve(static_cast<size_t>(num_dec_layers) * 2u);
      kv_ss.reserve(static_cast<size_t>(num_dec_layers) * 2u);
      kv_bs.reserve(static_cast<size_t>(num_dec_layers) * 2u);
      kn_ws.reserve(static_cast<size_t>(num_dec_layers));
      const int expected_proj_dim = dec_num_heads * dec_head_dim;
      const mlx::core::Dtype kn_dt = get_req(cross_kv_weights, 2).dtype();
      bool shapes_ok = true;
      for (int d = 0; d < num_dec_layers; ++d) {
        const auto& wk = get_req(cross_kv_weights, d * 3);
        const auto& kn = get_req(cross_kv_weights, d * 3 + 2);
        if (wk.ndim() != 2 || wk.shape(0) != expected_proj_dim ||
            kn.ndim() != 1 || kn.shape(0) != dec_head_dim ||
            kn.dtype() != kn_dt) {
          shapes_ok = false;
          break;
        }
        kv_ws.push_back(&wk);
        kv_ss.push_back(get_opt(cross_kv_scales, d * 2));
        kv_bs.push_back(get_opt(cross_kv_biases, d * 2));
        kn_ws.push_back(kn);
      }
      if (shapes_ok) {
        for (int d = 0; d < num_dec_layers; ++d) {
          const auto& wv = get_req(cross_kv_weights, d * 3 + 1);
          if (wv.ndim() != 2 || wv.shape(0) != expected_proj_dim) {
            shapes_ok = false;
            break;
          }
          kv_ws.push_back(&wv);
          kv_ss.push_back(get_opt(cross_kv_scales, d * 2 + 1));
          kv_bs.push_back(get_opt(cross_kv_biases, d * 2 + 1));
        }
      }
      if (shapes_ok && can_stack_linears(kv_ws, kv_ss, kv_bs, is_tiled_kquant)) {
        cross_kv_stacked = true;
        cross_kv_all = make_stacked_linear(kv_ws, kv_ss, kv_bs, to_eval);
        auto kn_stacked = stack(kn_ws, 0);
        to_eval.push_back(kn_stacked);
        cross_k_norm_all = std::move(kn_stacked);
        cross_k_norm_weights = std::move(kn_ws);
      }
    }

    if (!cross_kv_stacked) {
      cross_kv_projs.reserve(static_cast<size_t>(num_dec_layers));
      for (int d = 0; d < num_dec_layers; ++d) {
        cross_kv_projs.push_back(FusedCohereCrossKvProj{
            make_single_linear(get_req(cross_kv_weights, d * 3),
                               get_opt(cross_kv_scales, d * 2),
                               get_opt(cross_kv_biases, d * 2),
                               nullptr, &to_eval),
            make_single_linear(get_req(cross_kv_weights, d * 3 + 1),
                               get_opt(cross_kv_scales, d * 2 + 1),
                               get_opt(cross_kv_biases, d * 2 + 1),
                               nullptr, &to_eval),
            get_req(cross_kv_weights, d * 3 + 2),
        });
      }
    }

    auto zero_offset = zeros({1}, mlx::core::int32);
    to_eval.push_back(zero_offset);
    eval_in_chunks(to_eval);

    return new mlx_cohere_asr_encoder_plan{
        get_req(subsampler_weights, 0),
        get_req(subsampler_weights, 1),
        get_req(subsampler_weights, 2),
        get_req(subsampler_weights, 3),
        get_req(subsampler_weights, 4),
        get_req(subsampler_weights, 5),
        std::move(conv3_w_2d_t),
        get_req(subsampler_weights, 6),
        get_req(subsampler_weights, 7),
        get_req(subsampler_weights, 8),
        get_req(subsampler_weights, 9),
        std::move(conv6_w_2d_t),
        std::move(sub_lin),
        std::move(layers),
        *reinterpret_cast<const array*>(out_norm_weight),
        std::move(bridge),
        cross_kv_stacked,
        std::move(cross_kv_all),
        std::move(cross_k_norm_all),
        std::move(cross_k_norm_weights),
        std::move(cross_kv_projs),
        std::move(zero_offset),
        num_dec_layers,
        hidden_size,
        num_heads,
        head_dim,
        intermediate_size,
        conv_kernel_size,
        subsampling_channels,
        rope_theta,
        norm_eps,
        ff_residual_scale,
        word_timestamp_layer,
        word_boundary_layer,
        dec_num_heads,
        dec_head_dim,
        quant_group_size,
        quant_bits,
        qmode,
    };
  } catch (const std::exception& e) {
    std::cerr << "mlx_cohere_asr_encoder_plan_create error: " << e.what() << std::endl;
    return nullptr;
  }
}

void mlx_cohere_asr_encoder_plan_destroy(mlx_cohere_asr_encoder_plan* plan) {
  delete plan;
}

bool mlx_cohere_asr_encoder_plan_forward(
    const mlx_cohere_asr_encoder_plan* plan,
    mlx_array* mel_handle,
    bool want_timestamp_tap,
    bool want_boundary_tap,
    mlx_array** out_cross_k,
    mlx_array** out_cross_v,
    mlx_array** out_tap_timestamp,
    mlx_array** out_tap_boundary) {
  if (out_tap_timestamp) *out_tap_timestamp = nullptr;
  if (out_tap_boundary) *out_tap_boundary = nullptr;
  if (!plan || !mel_handle || !out_cross_k || !out_cross_v) {
    return false;
  }
  const int num_dec_layers = plan->num_dec_layers;
  for (int d = 0; d < num_dec_layers; ++d) {
    out_cross_k[d] = nullptr;
    out_cross_v[d] = nullptr;
  }
  try {
    const auto& mel = *reinterpret_cast<const array*>(mel_handle);
    if (mel.ndim() != 3) {
      return false;
    }
    const int batch = static_cast<int>(mel.shape(0));
    const int mel_len = static_cast<int>(mel.shape(1));
    const int mel_bins = static_cast<int>(mel.shape(2));
    if (batch != 1 || mel_len < 1 || mel_bins < 1) {
      return false;
    }

    // 1. Depthwise-separable 8x Conv2d subsampler (NHWC: [1, T, F, C]).
    array x = expand_dims(mel, -1);
    x = conv2d(x, plan->conv0_w, {2, 2}, {1, 1}, {1, 1}, 1);
    if (auto fused = cohere_asr_bias_silu_metal(x, plan->conv0_b)) {
      x = std::move(*fused);
    } else {
      x = cohere_silu(x + plan->conv0_b);
    }
    x = conv2d(x, plan->conv2_w, {2, 2}, {1, 1}, {1, 1}, plan->subsampling_channels) +
        plan->conv2_b;
    if (plan->conv3_w_2d_t.has_value()) {
      const int b3 = static_cast<int>(x.shape(0));
      const int t3 = static_cast<int>(x.shape(1));
      const int f3 = static_cast<int>(x.shape(2));
      const int c_in3 = static_cast<int>(x.shape(3));
      const int c_out3 = static_cast<int>(plan->conv3_w_2d_t->shape(1));
      x = matmul(reshape(x, {b3 * t3 * f3, c_in3}), *plan->conv3_w_2d_t);
      if (auto fused = cohere_asr_bias_silu_metal(x, plan->conv3_b)) {
        x = reshape(std::move(*fused), {b3, t3, f3, c_out3});
      } else {
        x = reshape(cohere_silu(x + plan->conv3_b), {b3, t3, f3, c_out3});
      }
    } else {
      x = conv2d(x, plan->conv3_w, {1, 1}, {0, 0}, {1, 1}, 1);
      if (auto fused = cohere_asr_bias_silu_metal(x, plan->conv3_b)) {
        x = std::move(*fused);
      } else {
        x = cohere_silu(x + plan->conv3_b);
      }
    }
    x = conv2d(x, plan->conv5_w, {2, 2}, {1, 1}, {1, 1}, plan->subsampling_channels) +
        plan->conv5_b;
    if (plan->conv6_w_2d_t.has_value()) {
      const int b6 = static_cast<int>(x.shape(0));
      const int t6 = static_cast<int>(x.shape(1));
      const int f6 = static_cast<int>(x.shape(2));
      const int c_in6 = static_cast<int>(x.shape(3));
      const int c_out6 = static_cast<int>(plan->conv6_w_2d_t->shape(1));
      x = reshape(
          matmul(reshape(x, {b6 * t6 * f6, c_in6}), *plan->conv6_w_2d_t),
          {b6, t6, f6, c_out6});
    } else {
      x = conv2d(x, plan->conv6_w, {1, 1}, {0, 0}, {1, 1}, 1);
    }

    // Match PyTorch NCHW flatten (B, C, T', F') -> (B, T', C * F'):
    // fused bias + SiLU + transpose NHWC->(B,T',C,F') + reshape.
    const int t_enc = static_cast<int>(x.shape(1));
    const int f_enc = static_cast<int>(x.shape(2));
    const int c_enc = static_cast<int>(x.shape(3));
    if (auto fused = cohere_asr_bias_silu_nchw_flat_metal(x, plan->conv6_b)) {
      x = std::move(*fused);
    } else {
      x = cohere_silu(x + plan->conv6_b);
      x = transpose(x, {0, 1, 3, 2});
      x = reshape(x, {batch, t_enc, c_enc * f_enc});
    }
    array hidden = (!plan->subsampler_linear.scales.has_value() &&
                    plan->subsampler_linear.is_dense_transposed &&
                    plan->subsampler_linear.linear_bias.has_value())
        ? addmm(
              *plan->subsampler_linear.linear_bias,
              x,
              plan->subsampler_linear.weight)
        : run_fused_linear(
              x, plan->subsampler_linear, plan->quant_group_size,
              plan->quant_bits, plan->quant_mode);

    // 2. 48L (or 24L) Macaron FastConformer blocks.
    const int num_layers = static_cast<int>(plan->layers.size());
    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(plan->head_dim));
    const int conv_pad = plan->conv_kernel_size / 2;
    const int q_dim = plan->num_heads * plan->head_dim;

    array normed = fast::rms_norm(
        hidden, std::optional<array>(plan->layers[0].norm_ff1_w), plan->norm_eps, {});
    std::optional<array> tap_timestamp;
    std::optional<array> tap_boundary;

    for (int i = 0; i < num_layers; ++i) {
      const auto& l = plan->layers[i];

      // 2a. Half-step FF1 (SwiGLU + bias).
      array ff1_act = [&]() -> array {
        if (l.ff1_stacked && l.ff1_gate_up.has_value()) {
          auto gu = run_fused_linear(
              normed, *l.ff1_gate_up, plan->quant_group_size, plan->quant_bits,
              plan->quant_mode);
          return cohere_stacked_gate_bias(gu, l.ff1_gate_up_bias, true);
        }
        auto g = run_fused_linear(
            normed, *l.ff1_gate, plan->quant_group_size, plan->quant_bits,
            plan->quant_mode);
        auto u = run_fused_linear(
            normed, *l.ff1_up, plan->quant_group_size, plan->quant_bits,
            plan->quant_mode);
        return qwen35_common::swiglu(g, u);
      }();
      auto ff1_down = run_fused_linear(
          ff1_act, l.ff1_down, plan->quant_group_size, plan->quant_bits,
          plan->quant_mode);
      auto [h1, n1] = cohere_fused_add_scaled_bias_rmsnorm(
          hidden, ff1_down, l.ff1_down_bias, l.norm_self_att_w,
          plan->norm_eps, plan->ff_residual_scale);

      // 2b. Bidirectional Self-Attention (QK-RMSNorm + RoPE + SDPA).
      array queries = n1;
      array keys = n1;
      array values = n1;
      if (l.qkv_stacked && l.w_qkv.has_value()) {
        auto qkv = run_fused_linear(
            n1, *l.w_qkv, plan->quant_group_size, plan->quant_bits,
            plan->quant_mode);
        queries = slice(qkv, {0, 0, 0}, {batch, t_enc, q_dim});
        keys = slice(qkv, {0, 0, q_dim}, {batch, t_enc, 2 * q_dim});
        values = slice(qkv, {0, 0, 2 * q_dim}, {batch, t_enc, 3 * q_dim});
      } else {
        queries = run_fused_linear(
            n1, *l.w_q, plan->quant_group_size, plan->quant_bits, plan->quant_mode);
        keys = run_fused_linear(
            n1, *l.w_k, plan->quant_group_size, plan->quant_bits, plan->quant_mode);
        values = run_fused_linear(
            n1, *l.w_v, plan->quant_group_size, plan->quant_bits, plan->quant_mode);
      }
      queries = reshape(queries, {batch, t_enc, plan->num_heads, plan->head_dim});
      keys = reshape(keys, {batch, t_enc, plan->num_heads, plan->head_dim});
      values = reshape(values, {batch, t_enc, plan->num_heads, plan->head_dim});

      bool used_fused_qk = false;
#ifdef MLX_NODE_CUDA_ENABLED
      if (mlx::core::default_device() == mlx::core::Device::gpu) {
        mlx_array* oq = nullptr;
        mlx_array* ok = nullptr;
        if (mlx_qk_norm_rope_cuda(
                reinterpret_cast<mlx_array*>(&queries),
                reinterpret_cast<mlx_array*>(&keys),
                reinterpret_cast<mlx_array*>(const_cast<array*>(&l.q_norm_w)),
                reinterpret_cast<mlx_array*>(const_cast<array*>(&l.k_norm_w)),
                reinterpret_cast<mlx_array*>(const_cast<array*>(&plan->zero_offset_i32)),
                plan->norm_eps,
                plan->rope_theta,
                1.0f,
                plan->head_dim,
                &oq,
                &ok) &&
            oq && ok) {
          std::unique_ptr<array> qp(reinterpret_cast<array*>(oq));
          std::unique_ptr<array> kp(reinterpret_cast<array*>(ok));
          queries = std::move(*qp);
          keys = std::move(*kp);
          used_fused_qk = true;
        } else {
          if (oq) delete reinterpret_cast<array*>(oq);
          if (ok) delete reinterpret_cast<array*>(ok);
        }
      }
#endif
      if (!used_fused_qk && (plan->head_dim % 32) == 0) {
        if (auto qk = cohere_asr_qk_norm_rope_metal(
                queries, keys, l.q_norm_w, l.k_norm_w, plan->zero_offset_i32,
                plan->norm_eps, plan->rope_theta, 1.0f, plan->head_dim)) {
          queries = std::move(qk->first);
          keys = std::move(qk->second);
          used_fused_qk = true;
        }
      }
      if (!used_fused_qk && (plan->head_dim % 32) == 0) {
        mlx_array* oq = nullptr;
        mlx_array* ok = nullptr;
        if (mlx_qk_norm_rope(
                reinterpret_cast<mlx_array*>(&queries),
                reinterpret_cast<mlx_array*>(&keys),
                reinterpret_cast<mlx_array*>(const_cast<array*>(&l.q_norm_w)),
                reinterpret_cast<mlx_array*>(const_cast<array*>(&l.k_norm_w)),
                reinterpret_cast<mlx_array*>(const_cast<array*>(&plan->zero_offset_i32)),
                plan->norm_eps,
                plan->rope_theta,
                1.0f,
                plan->head_dim,
                &oq,
                &ok) &&
            oq && ok) {
          std::unique_ptr<array> qp(reinterpret_cast<array*>(oq));
          std::unique_ptr<array> kp(reinterpret_cast<array*>(ok));
          queries = std::move(*qp);
          keys = std::move(*kp);
          used_fused_qk = true;
        } else {
          if (oq) delete reinterpret_cast<array*>(oq);
          if (ok) delete reinterpret_cast<array*>(ok);
        }
      }
      if (!used_fused_qk) {
        queries = fast::rms_norm(queries, std::optional<array>(l.q_norm_w), plan->norm_eps, {});
        keys = fast::rms_norm(keys, std::optional<array>(l.k_norm_w), plan->norm_eps, {});
        queries = transpose(queries, {0, 2, 1, 3});
        keys = transpose(keys, {0, 2, 1, 3});
        queries = fast::rope(
            queries, plan->head_dim, false, std::optional<float>(plan->rope_theta),
            1.0f, plan->zero_offset_i32, std::nullopt, {});
        keys = fast::rope(
            keys, plan->head_dim, false, std::optional<float>(plan->rope_theta),
            1.0f, plan->zero_offset_i32, std::nullopt, {});
      }
      values = transpose(values, {0, 2, 1, 3});
      std::optional<array> fused_sdpa;
      if (plan->head_dim == 160) {
        fused_sdpa = cohere_asr_sdpa_d160_metal(
            queries, keys, values, attn_scale, /*emit_btd_output=*/true);
      }
      array attn = fused_sdpa.has_value()
          ? std::move(*fused_sdpa)
          : reshape(
                transpose(
                    fast::scaled_dot_product_attention(
                        queries, keys, values, attn_scale, -1, "", std::nullopt,
                        std::nullopt, false, {}),
                    {0, 2, 1, 3}),
                {batch, t_enc, q_dim});
      auto o_out = run_fused_linear(
          attn, l.w_o, plan->quant_group_size, plan->quant_bits, plan->quant_mode);
      auto [h2, n2] = cohere_fused_add_scaled_bias_rmsnorm(
          h1, o_out, l.o_bias, l.norm_conv_w, plan->norm_eps, 1.0f);

      // 2c. Conformer Conv module (pw1 GEMM -> fused GLU+DWConv1d+bias+SiLU -> pw2 GEMM).
      auto pw1_out = run_fused_linear(
          n2, l.pw1, plan->quant_group_size, plan->quant_bits, plan->quant_mode);
      array dw_act = [&]() -> array {
        if (l.dw_weight_kc.has_value()) {
          if (auto fused = cohere_asr_glu_dwconv1d_bias_silu_metal(
                  pw1_out,
                  l.pw1_bias.has_value() ? &*l.pw1_bias : nullptr,
                  *l.dw_weight_kc,
                  l.dw_bias)) {
            return std::move(*fused);
          }
        }
        auto glu_out = cohere_stacked_gate_bias(pw1_out, l.pw1_bias, false);
        if (l.dw_weight_kc.has_value()) {
          if (auto fused = cohere_asr_dwconv1d_bias_silu_metal(
                  glu_out, *l.dw_weight_kc, l.dw_bias)) {
            return std::move(*fused);
          }
        }
        auto dw_out = conv1d(glu_out, l.dw_weight, 1, conv_pad, 1, plan->hidden_size) +
            l.dw_bias;
        return cohere_silu(dw_out);
      }();
      auto pw2_out = run_fused_linear(
          dw_act, l.pw2, plan->quant_group_size, plan->quant_bits, plan->quant_mode);
      auto [h3, n3] = cohere_fused_add_scaled_bias_rmsnorm(
          h2, pw2_out, l.pw2_bias, l.norm_ff2_w, plan->norm_eps, 1.0f);

      // 2d. Half-step FF2 + next layer norm (or final out_norm on last layer).
      array ff2_act = [&]() -> array {
        if (l.ff2_stacked && l.ff2_gate_up.has_value()) {
          auto gu = run_fused_linear(
              n3, *l.ff2_gate_up, plan->quant_group_size, plan->quant_bits,
              plan->quant_mode);
          return cohere_stacked_gate_bias(gu, l.ff2_gate_up_bias, true);
        }
        auto g = run_fused_linear(
            n3, *l.ff2_gate, plan->quant_group_size, plan->quant_bits,
            plan->quant_mode);
        auto u = run_fused_linear(
            n3, *l.ff2_up, plan->quant_group_size, plan->quant_bits,
            plan->quant_mode);
        return qwen35_common::swiglu(g, u);
      }();
      auto ff2_down = run_fused_linear(
          ff2_act, l.ff2_down, plan->quant_group_size, plan->quant_bits,
          plan->quant_mode);
      const array& next_norm_w =
          (i + 1 < num_layers) ? plan->layers[i + 1].norm_ff1_w : plan->out_norm_w;
      auto [h4, n4] = cohere_fused_add_scaled_bias_rmsnorm(
          h3, ff2_down, l.ff2_down_bias, next_norm_w,
          plan->norm_eps, plan->ff_residual_scale);

      // Capture pre-out_norm alignment taps cleanly.
      if (want_timestamp_tap && i == plan->word_timestamp_layer) {
        tap_timestamp = h4;
      }
      if (want_boundary_tap && i == plan->word_boundary_layer) {
        tap_boundary = h4;
      }

      hidden = std::move(h4);
      normed = std::move(n4);

#ifdef MLX_NODE_METAL_ENABLED
      // On Metal, periodically submit async_eval every 16 blocks to bound
      // peak graph memory on 35s clips without blocking the CPU.
      if (mlx::core::default_device() == mlx::core::Device::gpu &&
          i + 1 < num_layers && ((i + 1) % 16) == 0) {
        mlx::core::async_eval({hidden, normed});
      }
#endif
    }

    // 3. Encoder bridge + precompute all decoder cross-attention (K_normed, V) once!
    auto enc_mem = run_fused_linear(
        normed, plan->bridge, plan->quant_group_size, plan->quant_bits,
        plan->quant_mode);
    if (plan->cross_kv_stacked && plan->cross_kv_all.has_value() &&
        plan->cross_k_norm_all.has_value()) {
      auto stacked_kv = run_fused_linear(
          enc_mem, *plan->cross_kv_all, plan->quant_group_size, plan->quant_bits,
          plan->quant_mode);
      if (auto split = cohere_asr_split_cross_kv_norm_metal(
              stacked_kv, *plan->cross_k_norm_all, num_dec_layers,
              plan->dec_num_heads, plan->dec_head_dim, plan->norm_eps)) {
        for (int d = 0; d < num_dec_layers; ++d) {
          out_cross_k[d] = reinterpret_cast<mlx_array*>(
              new array(std::move(split->first[static_cast<size_t>(d)])));
          out_cross_v[d] = reinterpret_cast<mlx_array*>(
              new array(std::move(split->second[static_cast<size_t>(d)])));
        }
      } else {
        const int kv_dim = plan->dec_num_heads * plan->dec_head_dim;
        for (int d = 0; d < num_dec_layers; ++d) {
          auto ck = slice(
              stacked_kv, {0, 0, d * kv_dim}, {batch, t_enc, (d + 1) * kv_dim});
          ck = reshape(ck, {batch, t_enc, plan->dec_num_heads, plan->dec_head_dim});
          ck = fast::rms_norm(
              ck,
              std::optional<array>(
                  plan->cross_k_norm_weights[static_cast<size_t>(d)]),
              plan->norm_eps, {});
          ck = transpose(ck, {0, 2, 1, 3});

          const int v_off = (num_dec_layers + d) * kv_dim;
          auto cv = slice(
              stacked_kv, {0, 0, v_off}, {batch, t_enc, v_off + kv_dim});
          cv = reshape(cv, {batch, t_enc, plan->dec_num_heads, plan->dec_head_dim});
          cv = transpose(cv, {0, 2, 1, 3});

          out_cross_k[d] = reinterpret_cast<mlx_array*>(new array(std::move(ck)));
          out_cross_v[d] = reinterpret_cast<mlx_array*>(new array(std::move(cv)));
        }
      }
    } else {
      for (int d = 0; d < num_dec_layers; ++d) {
        const auto& cp = plan->cross_kv_projs[d];
        auto ck = run_fused_linear(
            enc_mem, cp.w_k, plan->quant_group_size, plan->quant_bits,
            plan->quant_mode);
        ck = reshape(ck, {batch, t_enc, plan->dec_num_heads, plan->dec_head_dim});
        ck = fast::rms_norm(ck, std::optional<array>(cp.k_norm_w), plan->norm_eps, {});
        ck = transpose(ck, {0, 2, 1, 3});

        auto cv = run_fused_linear(
            enc_mem, cp.w_v, plan->quant_group_size, plan->quant_bits,
            plan->quant_mode);
        cv = reshape(cv, {batch, t_enc, plan->dec_num_heads, plan->dec_head_dim});
        cv = transpose(cv, {0, 2, 1, 3});

        out_cross_k[d] = reinterpret_cast<mlx_array*>(new array(std::move(ck)));
        out_cross_v[d] = reinterpret_cast<mlx_array*>(new array(std::move(cv)));
      }
    }

    if (out_tap_timestamp && tap_timestamp.has_value()) {
      *out_tap_timestamp =
          reinterpret_cast<mlx_array*>(new array(std::move(*tap_timestamp)));
    }
    if (out_tap_boundary && tap_boundary.has_value()) {
      *out_tap_boundary =
          reinterpret_cast<mlx_array*>(new array(std::move(*tap_boundary)));
    }
    return true;
  } catch (const std::exception& e) {
    for (int d = 0; d < num_dec_layers; ++d) {
      if (out_cross_k[d]) {
        delete reinterpret_cast<array*>(out_cross_k[d]);
        out_cross_k[d] = nullptr;
      }
      if (out_cross_v[d]) {
        delete reinterpret_cast<array*>(out_cross_v[d]);
        out_cross_v[d] = nullptr;
      }
    }
    if (out_tap_timestamp && *out_tap_timestamp) {
      delete reinterpret_cast<array*>(*out_tap_timestamp);
      *out_tap_timestamp = nullptr;
    }
    if (out_tap_boundary && *out_tap_boundary) {
      delete reinterpret_cast<array*>(*out_tap_boundary);
      *out_tap_boundary = nullptr;
    }
    std::cerr << "mlx_cohere_asr_encoder_plan_forward error: " << e.what() << std::endl;
    return false;
  }
}

mlx_cohere_asr_decoder_plan* mlx_cohere_asr_decoder_plan_create(
    mlx_array* embedding_weight,
    mlx_array* embedding_quant_scales,
    mlx_array* embedding_quant_biases,
    mlx_array* const* layer_weights,
    mlx_array* const* layer_quant_scales,
    mlx_array* const* layer_quant_biases,
    mlx_array* final_norm_weight,
    int num_layers,
    int hidden_size,
    int num_heads,
    int num_kv_heads,
    int head_dim,
    int intermediate_size,
    int vocab_size,
    float rope_theta,
    float norm_eps,
    int quant_group_size,
    int quant_bits,
    const char* quant_mode) {
  if (!embedding_weight || !layer_weights || !final_norm_weight ||
      num_layers <= 0 || hidden_size <= 0 || num_heads <= 0 ||
      num_kv_heads <= 0 || head_dim <= 0 || intermediate_size <= 0 ||
      vocab_size <= 0) {
    return nullptr;
  }
  try {
    const std::string qmode = quant_mode ? std::string(quant_mode) : std::string("affine");
    const auto klayout = mlx::core::kquant::parse_mode_layout(qmode);
    const bool is_tiled_kquant =
        klayout.has_value() && klayout->layout != mlx::core::kquant::Layout::RowMajor;
    std::vector<array> to_eval;
    to_eval.reserve(static_cast<size_t>(num_layers) * 10 + 8);

    auto get_opt = [](mlx_array* const* arr, int idx) -> const array* {
      return (arr && arr[idx]) ? reinterpret_cast<const array*>(arr[idx]) : nullptr;
    };
    auto get_req = [](mlx_array* const* arr, int idx) -> const array& {
      return *reinterpret_cast<const array*>(arr[idx]);
    };
    // Ensure persistent dense weights and norms are evaluated, row-contiguous,
    // and 16B-aligned once at plan creation (zero-copy when already satisfied)
    // so hot M=1 Metal decode never copies weights or charges CB budget.
    auto ensure_contig_nk = [&](const array& w) -> array {
      if (w.is_available() && w.flags().row_contiguous && (w.offset() % 16) == 0) {
        return w;
      }
      array c = contiguous(w, /*allow_col_major=*/false);
      to_eval.push_back(c);
      return c;
    };
    auto make_dec_single_linear = [&](const array& w,
                                      const array* s,
                                      const array* b) -> FusedLinearWeight {
      if (s == nullptr) {
        array w_nk = ensure_contig_nk(w);
        return make_single_linear(w_nk, nullptr, nullptr, nullptr, &to_eval);
      }
      return make_single_linear(w, s, b, nullptr, &to_eval);
    };

    const auto& emb_w_raw = *reinterpret_cast<const array*>(embedding_weight);
    const array* emb_s = embedding_quant_scales
        ? reinterpret_cast<const array*>(embedding_quant_scales)
        : nullptr;
    const array* emb_b = embedding_quant_biases
        ? reinterpret_cast<const array*>(embedding_quant_biases)
        : nullptr;
    array emb_w = (emb_s == nullptr) ? ensure_contig_nk(emb_w_raw) : emb_w_raw;
    auto lm_head = make_single_linear(emb_w, emb_s, emb_b, nullptr, &to_eval);
    array final_norm_w =
        ensure_contig_nk(*reinterpret_cast<const array*>(final_norm_weight));

    std::vector<FusedCohereDecLayer> layers;
    layers.reserve(static_cast<size_t>(num_layers));
    for (int i = 0; i < num_layers; ++i) {
      const int wb = i * 15;
      const int qb = i * 9;
      for (int j = 0; j < 15; ++j) {
        if (!layer_weights[wb + j]) return nullptr;
      }

      FusedCohereDecLayer l{
          ensure_contig_nk(get_req(layer_weights, wb + 0)),
          ensure_contig_nk(get_req(layer_weights, wb + 1)),
          ensure_contig_nk(get_req(layer_weights, wb + 2)),
          ensure_contig_nk(get_req(layer_weights, wb + 3)),
          ensure_contig_nk(get_req(layer_weights, wb + 4)),
          ensure_contig_nk(get_req(layer_weights, wb + 5)),
          false, std::nullopt, std::nullopt, std::nullopt, std::nullopt,
          make_dec_single_linear(get_req(layer_weights, wb + 9),
                                 get_opt(layer_quant_scales, qb + 3),
                                 get_opt(layer_quant_biases, qb + 3)),
          make_dec_single_linear(get_req(layer_weights, wb + 10),
                                 get_opt(layer_quant_scales, qb + 4),
                                 get_opt(layer_quant_biases, qb + 4)),
          make_dec_single_linear(get_req(layer_weights, wb + 11),
                                 get_opt(layer_quant_scales, qb + 5),
                                 get_opt(layer_quant_biases, qb + 5)),
          false, std::nullopt, std::nullopt, std::nullopt,
          make_dec_single_linear(get_req(layer_weights, wb + 14),
                                 get_opt(layer_quant_scales, qb + 8),
                                 get_opt(layer_quant_biases, qb + 8)),
      };

      std::vector<const array*> qkv_ws = {&get_req(layer_weights, wb + 6),
                                          &get_req(layer_weights, wb + 7),
                                          &get_req(layer_weights, wb + 8)};
      std::vector<const array*> qkv_ss = {get_opt(layer_quant_scales, qb + 0),
                                          get_opt(layer_quant_scales, qb + 1),
                                          get_opt(layer_quant_scales, qb + 2)};
      std::vector<const array*> qkv_bs = {get_opt(layer_quant_biases, qb + 0),
                                          get_opt(layer_quant_biases, qb + 1),
                                          get_opt(layer_quant_biases, qb + 2)};
      if (can_stack_linears(qkv_ws, qkv_ss, qkv_bs, is_tiled_kquant)) {
        l.self_qkv_stacked = true;
        l.self_qkv = make_stacked_linear(qkv_ws, qkv_ss, qkv_bs, to_eval);
      } else {
        l.self_q = make_dec_single_linear(*qkv_ws[0], qkv_ss[0], qkv_bs[0]);
        l.self_k = make_dec_single_linear(*qkv_ws[1], qkv_ss[1], qkv_bs[1]);
        l.self_v = make_dec_single_linear(*qkv_ws[2], qkv_ss[2], qkv_bs[2]);
      }

      std::vector<const array*> gu_ws = {&get_req(layer_weights, wb + 12),
                                         &get_req(layer_weights, wb + 13)};
      std::vector<const array*> gu_ss = {get_opt(layer_quant_scales, qb + 6),
                                         get_opt(layer_quant_scales, qb + 7)};
      std::vector<const array*> gu_bs = {get_opt(layer_quant_biases, qb + 6),
                                         get_opt(layer_quant_biases, qb + 7)};
      if (can_stack_linears(gu_ws, gu_ss, gu_bs, is_tiled_kquant)) {
        l.ffn_stacked = true;
        l.ffn_gate_up = make_stacked_linear(gu_ws, gu_ss, gu_bs, to_eval);
      } else {
        l.ffn_gate = make_dec_single_linear(*gu_ws[0], gu_ss[0], gu_bs[0]);
        l.ffn_up = make_dec_single_linear(*gu_ws[1], gu_ss[1], gu_bs[1]);
      }
      layers.push_back(std::move(l));
    }

    constexpr int kCohereDecPosOffsets = 2064;
    std::vector<array> pos_offsets;
    pos_offsets.reserve(static_cast<size_t>(kCohereDecPosOffsets));
    for (int p = 0; p < kCohereDecPosOffsets; ++p) {
      array pos({p}, mlx::core::int32);
      to_eval.push_back(pos);
      pos_offsets.push_back(std::move(pos));
    }

    eval_in_chunks(to_eval);

    const int q_dim = num_heads * head_dim;
    const int kv_dim = num_kv_heads * head_dim;
    auto is_dense_bf16_nk = [](const FusedLinearWeight& lw, int exp_n, int exp_k) {
      return lw.weight_nk.has_value() && !lw.scales.has_value() &&
          !lw.linear_bias.has_value() &&
          lw.weight_nk->dtype() == mlx::core::bfloat16 &&
          lw.weight_nk->ndim() == 2 && lw.weight_nk->shape(0) == exp_n &&
          lw.weight_nk->shape(1) == exp_k &&
          lw.weight_nk->flags().row_contiguous &&
          (lw.weight_nk->offset() % 16) == 0;
    };
    auto is_bf16_norm = [](const array& w, int exp_d) {
      return w.dtype() == mlx::core::bfloat16 && w.ndim() == 1 &&
          w.shape(0) == exp_d && w.flags().row_contiguous &&
          (w.offset() % 16) == 0;
    };

    // Note: dense checkpoints pass QuantParams::default() (bits=4) with null
    // scales pointers, so density is verified via `emb_s == nullptr` and
    // `!lw.scales.has_value()` across every projection.
    bool dense_bf16_fused_m1_ready =
        emb_s == nullptr &&
        std::isfinite(norm_eps) && norm_eps >= 0.0f &&
        std::isfinite(rope_theta) && rope_theta > 0.0f &&
        emb_w.dtype() == mlx::core::bfloat16 && emb_w.ndim() == 2 &&
        emb_w.shape(0) == vocab_size && emb_w.shape(1) == hidden_size &&
        emb_w.flags().row_contiguous && (emb_w.offset() % 16) == 0 &&
        is_bf16_norm(final_norm_w, hidden_size) &&
        is_dense_bf16_nk(lm_head, vocab_size, hidden_size) &&
        hidden_size >= 8 && (hidden_size % 8) == 0 && hidden_size <= 4096 &&
        intermediate_size >= 4 && (intermediate_size % 4) == 0 &&
        head_dim >= 4 && (head_dim % 4) == 0 && head_dim <= 4096;

    for (int i = 0; i < num_layers && dense_bf16_fused_m1_ready; ++i) {
      const auto& l = layers[static_cast<size_t>(i)];
      dense_bf16_fused_m1_ready =
          is_bf16_norm(l.self_norm_w, hidden_size) &&
          is_bf16_norm(l.cross_norm_w, hidden_size) &&
          is_bf16_norm(l.ffn_norm_w, hidden_size) &&
          is_bf16_norm(l.self_q_norm_w, head_dim) &&
          is_bf16_norm(l.self_k_norm_w, head_dim) &&
          is_bf16_norm(l.cross_q_norm_w, head_dim) &&
          l.self_qkv_stacked && l.self_qkv.has_value() &&
          is_dense_bf16_nk(*l.self_qkv, q_dim + 2 * kv_dim, hidden_size) &&
          is_dense_bf16_nk(l.self_o, hidden_size, q_dim) &&
          is_dense_bf16_nk(l.cross_q, q_dim, hidden_size) &&
          is_dense_bf16_nk(l.cross_o, hidden_size, q_dim) &&
          l.ffn_stacked && l.ffn_gate_up.has_value() &&
          is_dense_bf16_nk(*l.ffn_gate_up, 2 * intermediate_size, hidden_size) &&
          is_dense_bf16_nk(l.ffn_down, hidden_size, intermediate_size);
    }

    return new mlx_cohere_asr_decoder_plan{
        std::move(emb_w),
        emb_s ? std::optional<array>(*emb_s) : std::nullopt,
        emb_b ? std::optional<array>(*emb_b) : std::nullopt,
        std::move(layers),
        std::move(final_norm_w),
        std::move(lm_head),
        std::move(pos_offsets),
        hidden_size,
        num_heads,
        num_kv_heads,
        head_dim,
        intermediate_size,
        vocab_size,
        rope_theta,
        norm_eps,
        quant_group_size,
        quant_bits,
        qmode,
        dense_bf16_fused_m1_ready,
    };
  } catch (const std::exception& e) {
    std::cerr << "mlx_cohere_asr_decoder_plan_create error: " << e.what() << std::endl;
    return nullptr;
  }
}

void mlx_cohere_asr_decoder_plan_destroy(mlx_cohere_asr_decoder_plan* plan) {
  delete plan;
}

}  // extern "C" — close briefly for C++ decoder step helper

static bool cohere_round_kv_capacity_checked(
    int64_t req_cap64,
    int& out_rounded_cap,
    const char* caller) {
  if (req_cap64 < 0) {
    std::cerr << caller << ": negative KV capacity request (" << req_cap64
              << ")" << std::endl;
    return false;
  }
  constexpr int64_t kMaxInt = std::min<int64_t>(
      static_cast<int64_t>(std::numeric_limits<int>::max()),
      static_cast<int64_t>(std::numeric_limits<int32_t>::max()));
  if (req_cap64 > kMaxInt) {
    std::cerr << caller << ": requested KV capacity (" << req_cap64
              << ") exceeds int32 max" << std::endl;
    return false;
  }
  const int64_t rounded_cap64 = ((req_cap64 + 255) / 256) * 256;
  if (rounded_cap64 > kMaxInt) {
    std::cerr << caller << ": rounded KV capacity (" << rounded_cap64
              << ") exceeds int32 max" << std::endl;
    return false;
  }
  out_rounded_cap = static_cast<int>(rounded_cap64);
  return true;
}

static bool cohere_decoder_step_internal(
    const mlx_cohere_asr_decoder_plan* plan,
    const array& input_ids,
    std::vector<std::optional<array>>& kv_keys,
    std::vector<std::optional<array>>& kv_values,
    const std::vector<const array*>& cross_k_ptrs,
    const std::vector<const array*>& cross_v_ptrs,
    int cache_idx_in,
    const array& rope_offsets_i32,
    bool kv_buffers_exclusive,
    int32_t min_kv_capacity,
    int32_t required_kv_capacity,
    bool return_argmax,
    std::optional<array>& out_result,
    int& out_cache_idx) {
  if (!plan || cache_idx_in < 0 || min_kv_capacity < 0 ||
      required_kv_capacity < 0) {
    std::cerr << "cohere_decoder_step_internal: invalid cache index or KV "
                 "capacity (cache_idx_in="
              << cache_idx_in << ", min_kv_capacity=" << min_kv_capacity
              << ", required_kv_capacity=" << required_kv_capacity << ")"
              << std::endl;
    return false;
  }
  if (input_ids.ndim() != 2) {
    return false;
  }
  constexpr int64_t kMaxInt = std::min<int64_t>(
      static_cast<int64_t>(std::numeric_limits<int>::max()),
      static_cast<int64_t>(std::numeric_limits<int32_t>::max()));
  const int64_t batch64 = static_cast<int64_t>(input_ids.shape(0));
  const int64_t seq_len64 = static_cast<int64_t>(input_ids.shape(1));
  if (batch64 < 1 || seq_len64 < 1 || batch64 > kMaxInt ||
      seq_len64 > kMaxInt) {
    std::cerr << "cohere_decoder_step_internal: invalid input_ids shape ["
              << batch64 << ", " << seq_len64 << "]" << std::endl;
    return false;
  }
  const int64_t new_idx64 = static_cast<int64_t>(cache_idx_in) + seq_len64;
  if (new_idx64 > kMaxInt) {
    std::cerr << "cohere_decoder_step_internal: cache index overflow ("
              << new_idx64 << ")" << std::endl;
    return false;
  }
  const int64_t need_cap64 =
      std::max<int64_t>(new_idx64, static_cast<int64_t>(required_kv_capacity));
  const int64_t req_cap64 =
      std::max<int64_t>(need_cap64, static_cast<int64_t>(min_kv_capacity));
  int rounded_cap = 0;
  if (!cohere_round_kv_capacity_checked(
          req_cap64, rounded_cap, "cohere_decoder_step_internal")) {
    return false;
  }

  const int num_layers = static_cast<int>(plan->layers.size());
  const int batch = static_cast<int>(batch64);
  const int seq_len = static_cast<int>(seq_len64);
  const int new_idx = static_cast<int>(new_idx64);
  const int need_cap = static_cast<int>(need_cap64);

#ifdef MLX_NODE_METAL_ENABLED
  // Fast path: Dense BF16 M=1 SRAM producer-consumer fused Metal decoder
  // (0-budget weights/norms/embeddings/KV + fused M=1 SDPA -> 74 ops/tok on 2.0,
  // 38 ops/tok on Nano -> 1 CB per 2-3 tokens!).
  // Checked BEFORE mutating any KV cache state so missing/stale metallibs or
  // `MLX_DISABLE_FUSED_ADD_RMSNORM` cleanly take the standard fallback path.
  if (plan->dense_bf16_fused_m1_ready &&
      !fused_add_rmsnorm_disabled() &&
      mlx::core::default_device() == mlx::core::Device::gpu &&
      batch == 1 && seq_len == 1 &&
      (input_ids.dtype() == mlx::core::uint32 || input_ids.dtype() == mlx::core::int32) &&
      rope_offsets_i32.ndim() == 1 && rope_offsets_i32.shape(0) == 1 &&
      cohere_asr_bf16_decode_m1_available_metal(
          plan->hidden_size, plan->intermediate_size, plan->head_dim)) {
    const int q_dim = plan->num_heads * plan->head_dim;
    const int kv_dim = plan->num_kv_heads * plan->head_dim;
    bool can_run_fused_m1 = true;
    for (int i = 0; i < num_layers; ++i) {
      const auto& ck = *cross_k_ptrs[static_cast<size_t>(i)];
      const auto& cv = *cross_v_ptrs[static_cast<size_t>(i)];
      if (ck.dtype() != mlx::core::bfloat16 || cv.dtype() != mlx::core::bfloat16) {
        can_run_fused_m1 = false;
        break;
      }
      const array* kc_in = kv_keys[static_cast<size_t>(i)].has_value()
          ? &*kv_keys[static_cast<size_t>(i)]
          : nullptr;
      const array* vc_in = kv_values[static_cast<size_t>(i)].has_value()
          ? &*kv_values[static_cast<size_t>(i)]
          : nullptr;
      const bool will_grow =
          !kc_in || !vc_in || kc_in->ndim() != 4 || vc_in->ndim() != 4 ||
          kc_in->shape(2) < need_cap || vc_in->shape(2) < need_cap;
      if (!will_grow) {
        if (!kv_buffers_exclusive ||
            kc_in->dtype() != mlx::core::bfloat16 ||
            vc_in->dtype() != mlx::core::bfloat16 ||
            kc_in->shape(0) != 1 || kc_in->shape(1) != plan->num_kv_heads ||
            kc_in->shape(3) != plan->head_dim ||
            vc_in->shape() != kc_in->shape()) {
          can_run_fused_m1 = false;
          break;
        }
        if (kc_in->is_available() &&
            (!kc_in->flags().row_contiguous || kc_in->offset() != 0)) {
          can_run_fused_m1 = false;
          break;
        }
        if (vc_in->is_available() &&
            (!vc_in->flags().row_contiguous || vc_in->offset() != 0)) {
          can_run_fused_m1 = false;
          break;
        }
        if (kc_in->is_available() && vc_in->is_available()) {
          const void* kp = kc_in->buffer().ptr();
          const void* vp = vc_in->buffer().ptr();
          if (!kp || !vp || kp == vp) {
            can_run_fused_m1 = false;
            break;
          }
        }
      }
    }

    if (can_run_fused_m1) {
      if (auto emb_qkv = cohere_asr_bf16_embed_rmsnorm_linear_m1_metal(
              input_ids,
              plan->embedding_weight,
              plan->layers[0].self_norm_w,
              *plan->layers[0].self_qkv->weight_nk,
              plan->norm_eps)) {
        const float attn_scale =
            1.0f / std::sqrt(static_cast<float>(plan->head_dim));

        auto run_bf16_lin = [&](const array& x_in,
                                const FusedLinearWeight& lw) -> array {
          if (auto y = cohere_asr_bf16_linear_m1_metal(x_in, *lw.weight_nk)) {
            return std::move(*y);
          }
          return run_fused_linear(
              x_in, lw, plan->quant_group_size, plan->quant_bits,
              plan->quant_mode);
        };

        array hidden = std::move(emb_qkv->first);
        array qkv = std::move(emb_qkv->second);
        std::optional<array> result_arr;

        for (int i = 0; i < num_layers; ++i) {
          const auto& l = plan->layers[static_cast<size_t>(i)];
          const auto& cross_k = *cross_k_ptrs[static_cast<size_t>(i)];
          const auto& cross_v = *cross_v_ptrs[static_cast<size_t>(i)];

          if (!kv_keys[i].has_value() || !kv_values[i].has_value() ||
              kv_keys[i]->shape(2) < need_cap || kv_values[i]->shape(2) < need_cap) {
            auto new_k = zeros(
                {1, plan->num_kv_heads, rounded_cap, plan->head_dim},
                mlx::core::bfloat16);
            auto new_v = zeros(
                {1, plan->num_kv_heads, rounded_cap, plan->head_dim},
                mlx::core::bfloat16);
            if (kv_keys[i].has_value() && kv_values[i].has_value() &&
                cache_idx_in > 0) {
              auto old_k = slice(*kv_keys[i], {0, 0, 0, 0},
                                 {1, plan->num_kv_heads, cache_idx_in, plan->head_dim});
              auto old_v = slice(*kv_values[i], {0, 0, 0, 0},
                                 {1, plan->num_kv_heads, cache_idx_in, plan->head_dim});
              new_k = slice_update(
                  new_k, old_k, Shape{0, 0, 0, 0},
                  Shape{1, plan->num_kv_heads, cache_idx_in, plan->head_dim});
              new_v = slice_update(
                  new_v, old_v, Shape{0, 0, 0, 0},
                  Shape{1, plan->num_kv_heads, cache_idx_in, plan->head_dim});
            }
            kv_keys[i] = std::move(new_k);
            kv_values[i] = std::move(new_v);
          }

          // Strided zero-copy Q/K/V slices -> single-dispatch QK norm + RoPE + KV store.
          auto q_in = reshape(
              slice(qkv, {0, 0, 0}, {1, 1, q_dim}),
              {1, 1, plan->num_heads, plan->head_dim});
          auto k_in = reshape(
              slice(qkv, {0, 0, q_dim}, {1, 1, q_dim + kv_dim}),
              {1, 1, plan->num_kv_heads, plan->head_dim});
          auto v_in = reshape(
              slice(qkv, {0, 0, q_dim + kv_dim}, {1, 1, q_dim + 2 * kv_dim}),
              {1, 1, plan->num_kv_heads, plan->head_dim});

          auto qkv_stored = cohere_asr_qk_norm_rope_kv_store_metal(
              q_in, k_in, v_in, l.self_q_norm_w, l.self_k_norm_w,
              *kv_keys[i], *kv_values[i], rope_offsets_i32,
              cache_idx_in, plan->norm_eps, plan->rope_theta, 1.0f,
              plan->head_dim);
          if (!qkv_stored.has_value()) {
            throw std::runtime_error(
                "cohere_asr_qk_norm_rope_kv_store_metal unavailable on BF16 M=1 path");
          }
          array queries = std::move(std::get<0>(*qkv_stored));
          kv_keys[i] = std::move(std::get<1>(*qkv_stored));
          kv_values[i] = std::move(std::get<2>(*qkv_stored));

          // Self-attention SDPA directly on preallocated KV slabs (1 dispatch, 0-budget KV).
          array self_attn = [&]() -> array {
            if (plan->head_dim == 128) {
              if (auto fused = cohere_asr_sdpa_m1_bf16_metal(
                      queries, *kv_keys[i], *kv_values[i], new_idx, attn_scale,
                      nullptr, 0.0f)) {
                return std::move(*fused);
              }
            }
            auto k_valid = slice(
                *kv_keys[i], {0, 0, 0, 0},
                {1, plan->num_kv_heads, new_idx, plan->head_dim});
            auto v_valid = slice(
                *kv_values[i], {0, 0, 0, 0},
                {1, plan->num_kv_heads, new_idx, plan->head_dim});
            auto sa = fast::scaled_dot_product_attention(
                queries, k_valid, v_valid, attn_scale, -1, "",
                std::nullopt, std::nullopt, false, {});
            return reshape(sa, {1, 1, q_dim});
          }();
          auto self_out = run_bf16_lin(self_attn, l.self_o);

          // Fused residual add + cross_norm + cross_q linear.
          auto h1_cq = cohere_asr_bf16_add_rmsnorm_linear_m1_metal(
              hidden, self_out, l.cross_norm_w, *l.cross_q.weight_nk,
              plan->norm_eps);
          if (!h1_cq.has_value()) {
            throw std::runtime_error(
                "cohere_asr_bf16_add_rmsnorm_linear_m1_metal unavailable for cross_q");
          }
          array h1 = std::move(h1_cq->first);

          // Fused cross_q per-head RMSNorm + cross-attention SDPA (1 dispatch, 0-budget cross KV).
          array cross_attn = [&]() -> array {
            if (plan->head_dim == 128 && cross_k.ndim() == 4 &&
                cross_k.shape(2) >= 1) {
              if (auto fused = cohere_asr_sdpa_m1_bf16_metal(
                      h1_cq->second, cross_k, cross_v,
                      static_cast<int32_t>(cross_k.shape(2)), attn_scale,
                      &l.cross_q_norm_w, plan->norm_eps)) {
                return std::move(*fused);
              }
            }
            array cq = [&]() -> array {
              if (auto cq_bhtd = cohere_asr_head_rmsnorm_bhtd_metal(
                      h1_cq->second, l.cross_q_norm_w, plan->num_heads,
                      plan->head_dim, plan->norm_eps)) {
                return std::move(*cq_bhtd);
              }
              auto q4 = reshape(
                  h1_cq->second, {1, 1, plan->num_heads, plan->head_dim});
              q4 = fast::rms_norm(
                  q4, std::optional<array>(l.cross_q_norm_w), plan->norm_eps, {});
              return transpose(q4, {0, 2, 1, 3});
            }();
            auto ca = fast::scaled_dot_product_attention(
                cq, cross_k, cross_v, attn_scale, -1, "",
                std::nullopt, std::nullopt, false, {});
            return reshape(ca, {1, 1, q_dim});
          }();
          auto cross_out = run_bf16_lin(cross_attn, l.cross_o);

          // Triple-fused residual add + ffn_norm + gate_up + SwiGLU.
          auto h2_act = cohere_asr_bf16_add_rmsnorm_gate_up_swiglu_m1_metal(
              h1, cross_out, l.ffn_norm_w, *l.ffn_gate_up->weight_nk,
              plan->norm_eps);
          if (!h2_act.has_value()) {
            throw std::runtime_error(
                "cohere_asr_bf16_add_rmsnorm_gate_up_swiglu_m1_metal unavailable");
          }
          array h2 = std::move(h2_act->first);
          auto mlp_out = run_bf16_lin(h2_act->second, l.ffn_down);

          if (i + 1 < num_layers) {
            auto next_hqkv = cohere_asr_bf16_add_rmsnorm_linear_m1_metal(
                h2, mlp_out, plan->layers[i + 1].self_norm_w,
                *plan->layers[i + 1].self_qkv->weight_nk, plan->norm_eps);
            if (!next_hqkv.has_value()) {
              throw std::runtime_error(
                  "cohere_asr_bf16_add_rmsnorm_linear_m1_metal unavailable for next self_qkv");
            }
            hidden = std::move(next_hqkv->first);
            qkv = std::move(next_hqkv->second);
          } else if (return_argmax) {
            auto tok = cohere_asr_bf16_add_rmsnorm_lm_head_argmax_m1_metal(
                h2, mlp_out, plan->final_norm_w, *plan->lm_head.weight_nk,
                plan->norm_eps);
            if (!tok.has_value()) {
              throw std::runtime_error(
                  "cohere_asr_bf16_add_rmsnorm_lm_head_argmax_m1_metal unavailable");
            }
            result_arr = std::move(*tok);
          } else {
            auto final_logits = cohere_asr_bf16_add_rmsnorm_linear_m1_metal(
                h2, mlp_out, plan->final_norm_w, *plan->lm_head.weight_nk,
                plan->norm_eps);
            if (!final_logits.has_value()) {
              throw std::runtime_error(
                  "cohere_asr_bf16_add_rmsnorm_linear_m1_metal unavailable for lm_head");
            }
            result_arr = std::move(final_logits->second);
          }
        }

        out_result = std::move(*result_arr);
        out_cache_idx = new_idx;
        return true;
      }
    }
  }
#endif

  // 1. Embedding lookup (dense or quantized).
  array hidden = [&]() -> array {
    const auto& emb_w = plan->embedding_weight;
    if (!plan->embedding_scales.has_value()) {
      return take(emb_w, input_ids, 0);
    }
    auto gathered_weight = take(emb_w, input_ids, 0);
    auto gathered_scales = take(*plan->embedding_scales, input_ids, 0);
    const bool is_sym_q8_g32 =
        !plan->embedding_biases.has_value() &&
        plan->quant_mode == "affine" && plan->quant_bits == 8 &&
        plan->quant_group_size == 32;
    if (is_sym_q8_g32) {
      auto s_f32 = astype(gathered_scales, mlx::core::float32);
      auto b_f32 = s_f32 * array(-128.0f, mlx::core::float32);
      return dequantize(
          gathered_weight, s_f32, std::optional<array>(b_f32),
          std::optional<int>(32), std::optional<int>(8), "affine");
    }
    std::optional<array> gathered_biases = plan->embedding_biases.has_value()
        ? std::optional<array>(take(*plan->embedding_biases, input_ids, 0))
        : std::nullopt;
    if (auto kmode = mlx::core::kquant::parse_mode(plan->quant_mode)) {
      return mlx::core::kquant::dequantize(
          gathered_weight, gathered_scales, gathered_biases,
          std::optional<int>(plan->quant_group_size),
          std::optional<int>(plan->quant_bits), *kmode, std::nullopt);
    }
    return dequantize(
        gathered_weight, gathered_scales, gathered_biases,
        std::optional<int>(plan->quant_group_size),
        std::optional<int>(plan->quant_bits),
        plan->quant_mode);
  }();
  if (hidden.dtype() != plan->final_norm_w.dtype()) {
    hidden = astype(hidden, plan->final_norm_w.dtype());
  }

  if (hidden.ndim() != 3 || static_cast<int>(hidden.shape(0)) != batch ||
      static_cast<int>(hidden.shape(1)) != seq_len) {
    return false;
  }
  const std::string sdpa_mask_mode = (seq_len > 1) ? "causal" : "";
  const float attn_scale = 1.0f / std::sqrt(static_cast<float>(plan->head_dim));
  const int q_dim = plan->num_heads * plan->head_dim;
  const int kv_dim = plan->num_kv_heads * plan->head_dim;

  array normed = fast::rms_norm(
      hidden, std::optional<array>(plan->layers[0].self_norm_w), plan->norm_eps, {});
  array final_hidden = hidden;

  for (int i = 0; i < num_layers; ++i) {
    const auto& l = plan->layers[static_cast<size_t>(i)];
    const auto& cross_k = *cross_k_ptrs[static_cast<size_t>(i)];
    const auto& cross_v = *cross_v_ptrs[static_cast<size_t>(i)];

    // 2a. Causal Self-Attention (GQA 8Q/4KV) + in-place KV cache.
    array queries = normed;
    array keys = normed;
    array values = normed;
    if (l.self_qkv_stacked && l.self_qkv.has_value()) {
      auto qkv = run_fused_linear(
          normed, *l.self_qkv, plan->quant_group_size, plan->quant_bits,
          plan->quant_mode);
      queries = slice(qkv, {0, 0, 0}, {batch, seq_len, q_dim});
      keys = slice(qkv, {0, 0, q_dim}, {batch, seq_len, q_dim + kv_dim});
      values = slice(qkv, {0, 0, q_dim + kv_dim}, {batch, seq_len, q_dim + 2 * kv_dim});
    } else {
      queries = run_fused_linear(
          normed, *l.self_q, plan->quant_group_size, plan->quant_bits, plan->quant_mode);
      keys = run_fused_linear(
          normed, *l.self_k, plan->quant_group_size, plan->quant_bits, plan->quant_mode);
      values = run_fused_linear(
          normed, *l.self_v, plan->quant_group_size, plan->quant_bits, plan->quant_mode);
    }
    queries = reshape(queries, {batch, seq_len, plan->num_heads, plan->head_dim});
    keys = reshape(keys, {batch, seq_len, plan->num_kv_heads, plan->head_dim});
    values = reshape(values, {batch, seq_len, plan->num_kv_heads, plan->head_dim});

    bool grew_kv = false;
    if (!kv_keys[i].has_value() || !kv_values[i].has_value() ||
        kv_keys[i]->shape(2) < need_cap || kv_values[i]->shape(2) < need_cap) {
      auto new_k = zeros({batch, plan->num_kv_heads, rounded_cap, plan->head_dim},
                         keys.dtype());
      auto new_v = zeros({batch, plan->num_kv_heads, rounded_cap, plan->head_dim},
                         values.dtype());
      if (kv_keys[i].has_value() && kv_values[i].has_value() && cache_idx_in > 0) {
        auto old_k = slice(*kv_keys[i], {0, 0, 0, 0},
                           {batch, plan->num_kv_heads, cache_idx_in, plan->head_dim});
        auto old_v = slice(*kv_values[i], {0, 0, 0, 0},
                           {batch, plan->num_kv_heads, cache_idx_in, plan->head_dim});
        new_k = slice_update(new_k, old_k, Shape{0, 0, 0, 0},
                             Shape{batch, plan->num_kv_heads, cache_idx_in, plan->head_dim});
        new_v = slice_update(new_v, old_v, Shape{0, 0, 0, 0},
                             Shape{batch, plan->num_kv_heads, cache_idx_in, plan->head_dim});
      }
      kv_keys[i] = std::move(new_k);
      kv_values[i] = std::move(new_v);
      grew_kv = true;
    }

    const bool can_store_inplace =
        (kv_buffers_exclusive || grew_kv) &&
        kv_keys[i]->shape(2) >= new_idx && kv_values[i]->shape(2) >= new_idx;
    bool stored = false;
    bool used_fused_qk = false;

#ifdef MLX_NODE_CUDA_ENABLED
    if (mlx::core::default_device() == mlx::core::Device::gpu) {
      if (can_store_inplace) {
        mlx_array* oq = nullptr;
        mlx_array* okc = nullptr;
        mlx_array* ovc = nullptr;
        if (mlx_qk_norm_rope_kv_store_positions_cuda(
                reinterpret_cast<mlx_array*>(&queries),
                reinterpret_cast<mlx_array*>(&keys),
                reinterpret_cast<mlx_array*>(&values),
                reinterpret_cast<mlx_array*>(const_cast<array*>(&l.self_q_norm_w)),
                reinterpret_cast<mlx_array*>(const_cast<array*>(&l.self_k_norm_w)),
                reinterpret_cast<mlx_array*>(&*kv_keys[i]),
                reinterpret_cast<mlx_array*>(&*kv_values[i]),
                reinterpret_cast<mlx_array*>(const_cast<array*>(&rope_offsets_i32)),
                cache_idx_in,
                plan->norm_eps,
                plan->head_dim,
                plan->rope_theta,
                1.0f,
                false,
                &oq,
                &okc,
                &ovc) &&
            oq && okc && ovc) {
          std::unique_ptr<array> qp(reinterpret_cast<array*>(oq));
          std::unique_ptr<array> kcp(reinterpret_cast<array*>(okc));
          std::unique_ptr<array> vcp(reinterpret_cast<array*>(ovc));
          queries = std::move(*qp);
          kv_keys[i] = std::move(*kcp);
          kv_values[i] = std::move(*vcp);
          used_fused_qk = true;
          stored = true;
        } else {
          if (oq) delete reinterpret_cast<array*>(oq);
          if (okc) delete reinterpret_cast<array*>(okc);
          if (ovc) delete reinterpret_cast<array*>(ovc);
        }
      }
      if (!used_fused_qk) {
        mlx_array* oq = nullptr;
        mlx_array* ok = nullptr;
        if (mlx_qk_norm_rope_cuda(
                reinterpret_cast<mlx_array*>(&queries),
                reinterpret_cast<mlx_array*>(&keys),
                reinterpret_cast<mlx_array*>(const_cast<array*>(&l.self_q_norm_w)),
                reinterpret_cast<mlx_array*>(const_cast<array*>(&l.self_k_norm_w)),
                reinterpret_cast<mlx_array*>(const_cast<array*>(&rope_offsets_i32)),
                plan->norm_eps,
                plan->rope_theta,
                1.0f,
                plan->head_dim,
                &oq,
                &ok) &&
            oq && ok) {
          std::unique_ptr<array> qp(reinterpret_cast<array*>(oq));
          std::unique_ptr<array> kp(reinterpret_cast<array*>(ok));
          queries = std::move(*qp);
          keys = std::move(*kp);
          used_fused_qk = true;
        } else {
          if (oq) delete reinterpret_cast<array*>(oq);
          if (ok) delete reinterpret_cast<array*>(ok);
        }
      }
    }
#endif
    if (!used_fused_qk && can_store_inplace) {
      if (auto qkv_stored = cohere_asr_qk_norm_rope_kv_store_metal(
              queries, keys, values, l.self_q_norm_w, l.self_k_norm_w,
              *kv_keys[i], *kv_values[i], rope_offsets_i32,
              cache_idx_in, plan->norm_eps, plan->rope_theta, 1.0f,
              plan->head_dim)) {
        queries = std::move(std::get<0>(*qkv_stored));
        kv_keys[i] = std::move(std::get<1>(*qkv_stored));
        kv_values[i] = std::move(std::get<2>(*qkv_stored));
        used_fused_qk = true;
        stored = true;
      }
    }
    if (!used_fused_qk && (plan->head_dim % 32) == 0) {
      if (auto qk = cohere_asr_qk_norm_rope_metal(
              queries, keys, l.self_q_norm_w, l.self_k_norm_w,
              rope_offsets_i32, plan->norm_eps, plan->rope_theta, 1.0f,
              plan->head_dim)) {
        queries = std::move(qk->first);
        keys = std::move(qk->second);
        used_fused_qk = true;
      }
    }
    if (!used_fused_qk && (plan->head_dim % 32) == 0) {
      mlx_array* oq = nullptr;
      mlx_array* ok = nullptr;
      if (mlx_qk_norm_rope(
              reinterpret_cast<mlx_array*>(&queries),
              reinterpret_cast<mlx_array*>(&keys),
              reinterpret_cast<mlx_array*>(const_cast<array*>(&l.self_q_norm_w)),
              reinterpret_cast<mlx_array*>(const_cast<array*>(&l.self_k_norm_w)),
              reinterpret_cast<mlx_array*>(const_cast<array*>(&rope_offsets_i32)),
              plan->norm_eps,
              plan->rope_theta,
              1.0f,
              plan->head_dim,
              &oq,
              &ok) &&
          oq && ok) {
        std::unique_ptr<array> qp(reinterpret_cast<array*>(oq));
        std::unique_ptr<array> kp(reinterpret_cast<array*>(ok));
        queries = std::move(*qp);
        keys = std::move(*kp);
        used_fused_qk = true;
      } else {
        if (oq) delete reinterpret_cast<array*>(oq);
        if (ok) delete reinterpret_cast<array*>(ok);
      }
    }
    if (!used_fused_qk) {
      queries = fast::rms_norm(queries, std::optional<array>(l.self_q_norm_w), plan->norm_eps, {});
      keys = fast::rms_norm(keys, std::optional<array>(l.self_k_norm_w), plan->norm_eps, {});
      queries = transpose(queries, {0, 2, 1, 3});
      keys = transpose(keys, {0, 2, 1, 3});
      queries = fast::rope(
          queries, plan->head_dim, false, std::optional<float>(plan->rope_theta),
          1.0f, rope_offsets_i32, std::nullopt, {});
      keys = fast::rope(
          keys, plan->head_dim, false, std::optional<float>(plan->rope_theta),
          1.0f, rope_offsets_i32, std::nullopt, {});
    }

    if (!stored) {
      values = transpose(values, {0, 2, 1, 3});
      if (can_store_inplace) {
        mlx_array* dst_ptrs[2] = {
            reinterpret_cast<mlx_array*>(&*kv_keys[i]),
            reinterpret_cast<mlx_array*>(&*kv_values[i])};
        mlx_array* src_ptrs[2] = {
            reinterpret_cast<mlx_array*>(&keys),
            reinterpret_cast<mlx_array*>(&values)};
        int32_t offsets[2] = {cache_idx_in, cache_idx_in};
        mlx_array* out_ptrs[2] = {nullptr, nullptr};
        if (mlx_kv_store_rows(2, dst_ptrs, src_ptrs, offsets, out_ptrs) &&
            out_ptrs[0] && out_ptrs[1]) {
          std::unique_ptr<array> k_out(reinterpret_cast<array*>(out_ptrs[0]));
          std::unique_ptr<array> v_out(reinterpret_cast<array*>(out_ptrs[1]));
          kv_keys[i] = std::move(*k_out);
          kv_values[i] = std::move(*v_out);
          stored = true;
        } else {
          if (out_ptrs[0]) delete reinterpret_cast<array*>(out_ptrs[0]);
          if (out_ptrs[1]) delete reinterpret_cast<array*>(out_ptrs[1]);
        }
      }
      if (!stored) {
        kv_keys[i] = slice_update(
            *kv_keys[i], keys, Shape{0, 0, cache_idx_in, 0},
            Shape{batch, plan->num_kv_heads, new_idx, plan->head_dim});
        kv_values[i] = slice_update(
            *kv_values[i], values, Shape{0, 0, cache_idx_in, 0},
            Shape{batch, plan->num_kv_heads, new_idx, plan->head_dim});
      }
    }

    auto k_valid = slice(
        *kv_keys[i], {0, 0, 0, 0},
        {batch, plan->num_kv_heads, new_idx, plan->head_dim});
    auto v_valid = slice(
        *kv_values[i], {0, 0, 0, 0},
        {batch, plan->num_kv_heads, new_idx, plan->head_dim});
    auto self_attn = fast::scaled_dot_product_attention(
        queries, k_valid, v_valid, attn_scale, -1, sdpa_mask_mode,
        std::nullopt, std::nullopt, false, {});
    self_attn = reshape(transpose(self_attn, {0, 2, 1, 3}), {batch, seq_len, q_dim});
    auto self_out = run_fused_linear(
        self_attn, l.self_o, plan->quant_group_size, plan->quant_bits,
        plan->quant_mode);

    auto [h1, n1] = cohere_fused_add_scaled_bias_rmsnorm(
        hidden, self_out, std::nullopt, l.cross_norm_w, plan->norm_eps, 1.0f);

    // 2b. Cross-Attention (Full MHA 8Q/8KV, QK-Norm, NO RoPE, precomputed K/V!).
    auto cq = run_fused_linear(
        n1, l.cross_q, plan->quant_group_size, plan->quant_bits,
        plan->quant_mode);
    if (auto cq_bhtd = cohere_asr_head_rmsnorm_bhtd_metal(
            cq, l.cross_q_norm_w, plan->num_heads, plan->head_dim,
            plan->norm_eps)) {
      cq = std::move(*cq_bhtd);
    } else {
      cq = reshape(cq, {batch, seq_len, plan->num_heads, plan->head_dim});
      cq = fast::rms_norm(cq, std::optional<array>(l.cross_q_norm_w), plan->norm_eps, {});
      cq = transpose(cq, {0, 2, 1, 3});
    }
    auto cross_attn = fast::scaled_dot_product_attention(
        cq, cross_k, cross_v, attn_scale, -1, "", std::nullopt, std::nullopt,
        false, {});
    cross_attn = reshape(transpose(cross_attn, {0, 2, 1, 3}), {batch, seq_len, q_dim});
    auto cross_out = run_fused_linear(
        cross_attn, l.cross_o, plan->quant_group_size, plan->quant_bits,
        plan->quant_mode);

    auto [h2, n2] = cohere_fused_add_scaled_bias_rmsnorm(
        h1, cross_out, std::nullopt, l.ffn_norm_w, plan->norm_eps, 1.0f);

    // 2c. SwiGLU MLP (no bias).
    array activated = n2;
    if (l.ffn_stacked && l.ffn_gate_up.has_value()) {
      auto gu = run_fused_linear(
          n2, *l.ffn_gate_up, plan->quant_group_size, plan->quant_bits,
          plan->quant_mode);
      activated = cohere_stacked_gate_bias(gu, std::nullopt, true);
    } else {
      auto g = run_fused_linear(
          n2, *l.ffn_gate, plan->quant_group_size, plan->quant_bits,
          plan->quant_mode);
      auto u = run_fused_linear(
          n2, *l.ffn_up, plan->quant_group_size, plan->quant_bits,
          plan->quant_mode);
      activated = qwen35_common::swiglu(g, u);
    }
    auto mlp_out = run_fused_linear(
        activated, l.ffn_down, plan->quant_group_size, plan->quant_bits,
        plan->quant_mode);

    if (i + 1 < num_layers) {
      auto [h_next, n_next] = cohere_fused_add_scaled_bias_rmsnorm(
          h2, mlp_out, std::nullopt, plan->layers[i + 1].self_norm_w,
          plan->norm_eps, 1.0f);
      hidden = std::move(h_next);
      normed = std::move(n_next);
    } else {
      if (seq_len > 1) {
        auto h_last = slice(h2, {0, seq_len - 1, 0}, {batch, seq_len, plan->hidden_size});
        auto m_last = slice(mlp_out, {0, seq_len - 1, 0}, {batch, seq_len, plan->hidden_size});
        auto [_, f_normed] = cohere_fused_add_scaled_bias_rmsnorm(
            h_last, m_last, std::nullopt, plan->final_norm_w, plan->norm_eps,
            1.0f);
        final_hidden = std::move(f_normed);
      } else {
        auto [_, f_normed] = cohere_fused_add_scaled_bias_rmsnorm(
            h2, mlp_out, std::nullopt, plan->final_norm_w, plan->norm_eps,
            1.0f);
        final_hidden = std::move(f_normed);
      }
    }
  }

  // 3. Tied LM head (+ optional in-plan greedy argmax -> uint32 [batch, 1]).
  auto logits = run_fused_linear(
      final_hidden, plan->lm_head, plan->quant_group_size, plan->quant_bits,
      plan->quant_mode);
  if (return_argmax) {
    if (auto tok = cohere_asr_argmax_2stage_metal(logits)) {
      out_result = std::move(*tok);
    } else {
      out_result = argmax(logits, -1, false);
    }
  } else {
    out_result = std::move(logits);
  }
  out_cache_idx = new_idx;
  return true;
}

extern "C" {

bool mlx_cohere_asr_decoder_plan_step(
    const mlx_cohere_asr_decoder_plan* plan,
    mlx_array* input_ids_handle,
    mlx_array* const* self_kv_keys_in,
    mlx_array* const* self_kv_values_in,
    mlx_array* const* cross_k_in,
    mlx_array* const* cross_v_in,
    int cache_idx_in,
    mlx_array* rope_offsets_handle,
    bool kv_buffers_exclusive,
    int32_t min_kv_capacity,
    bool return_argmax,
    mlx_array** out_result,
    mlx_array** out_kv_keys,
    mlx_array** out_kv_values,
    int* out_cache_idx) {
  if (out_result) *out_result = nullptr;
  if (!plan || !input_ids_handle || !cross_k_in || !cross_v_in ||
      !rope_offsets_handle || !out_result || !out_kv_keys || !out_kv_values ||
      !out_cache_idx) {
    return false;
  }
  const int num_layers = static_cast<int>(plan->layers.size());
  for (int i = 0; i < num_layers; ++i) {
    out_kv_keys[i] = nullptr;
    out_kv_values[i] = nullptr;
  }
  if (cache_idx_in < 0 || min_kv_capacity < 0) {
    std::cerr << "mlx_cohere_asr_decoder_plan_step: negative cache_idx_in ("
              << cache_idx_in << ") or min_kv_capacity (" << min_kv_capacity
              << ")" << std::endl;
    return false;
  }
  int min_rounded_cap = 0;
  if (!cohere_round_kv_capacity_checked(
          static_cast<int64_t>(min_kv_capacity), min_rounded_cap,
          "mlx_cohere_asr_decoder_plan_step")) {
    return false;
  }
  try {
    const auto& input_ids = *reinterpret_cast<const array*>(input_ids_handle);
    const auto& rope_offsets_in = *reinterpret_cast<const array*>(rope_offsets_handle);
    auto rope_offsets_i32 = rope_offsets_in.dtype() == mlx::core::int32
        ? rope_offsets_in
        : astype(rope_offsets_in, mlx::core::int32);

    std::vector<const array*> cross_k_ptrs(static_cast<size_t>(num_layers));
    std::vector<const array*> cross_v_ptrs(static_cast<size_t>(num_layers));
    for (int i = 0; i < num_layers; ++i) {
      if (!cross_k_in[i] || !cross_v_in[i]) {
        return false;
      }
      cross_k_ptrs[static_cast<size_t>(i)] =
          reinterpret_cast<const array*>(cross_k_in[i]);
      cross_v_ptrs[static_cast<size_t>(i)] =
          reinterpret_cast<const array*>(cross_v_in[i]);
    }

    std::vector<std::optional<array>> kv_keys(static_cast<size_t>(num_layers));
    std::vector<std::optional<array>> kv_values(static_cast<size_t>(num_layers));
    if (self_kv_keys_in && self_kv_values_in) {
      for (int i = 0; i < num_layers; ++i) {
        if (self_kv_keys_in[i]) {
          kv_keys[static_cast<size_t>(i)] =
              *reinterpret_cast<const array*>(self_kv_keys_in[i]);
        }
        if (self_kv_values_in[i]) {
          kv_values[static_cast<size_t>(i)] =
              *reinterpret_cast<const array*>(self_kv_values_in[i]);
        }
      }
    }

    std::optional<array> result_arr;
    int new_idx = 0;
    if (!cohere_decoder_step_internal(
            plan,
            input_ids,
            kv_keys,
            kv_values,
            cross_k_ptrs,
            cross_v_ptrs,
            cache_idx_in,
            rope_offsets_i32,
            kv_buffers_exclusive,
            min_kv_capacity,
            /*required_kv_capacity=*/0,
            return_argmax,
            result_arr,
            new_idx) ||
        !result_arr.has_value()) {
      return false;
    }

    *out_result = reinterpret_cast<mlx_array*>(new array(std::move(*result_arr)));
    for (int i = 0; i < num_layers; ++i) {
      out_kv_keys[i] = reinterpret_cast<mlx_array*>(
          new array(std::move(*kv_keys[static_cast<size_t>(i)])));
      out_kv_values[i] = reinterpret_cast<mlx_array*>(
          new array(std::move(*kv_values[static_cast<size_t>(i)])));
    }
    *out_cache_idx = new_idx;
    return true;
  } catch (const std::exception& e) {
    if (out_result && *out_result) {
      delete reinterpret_cast<array*>(*out_result);
      *out_result = nullptr;
    }
    for (int i = 0; i < num_layers; ++i) {
      if (out_kv_keys[i]) {
        delete reinterpret_cast<array*>(out_kv_keys[i]);
        out_kv_keys[i] = nullptr;
      }
      if (out_kv_values[i]) {
        delete reinterpret_cast<array*>(out_kv_values[i]);
        out_kv_values[i] = nullptr;
      }
    }
    std::cerr << "mlx_cohere_asr_decoder_plan_step error: " << e.what() << std::endl;
    return false;
  }
}

bool mlx_cohere_asr_decoder_plan_decode_steps(
    const mlx_cohere_asr_decoder_plan* plan,
    mlx_array* start_token_handle,
    int32_t num_steps,
    mlx_array* const* self_kv_keys_in,
    mlx_array* const* self_kv_values_in,
    mlx_array* const* cross_k_in,
    mlx_array* const* cross_v_in,
    int cache_idx_in,
    bool kv_buffers_exclusive,
    int32_t min_kv_capacity,
    mlx_array** out_tokens,
    mlx_array** out_kv_keys,
    mlx_array** out_kv_values,
    int* out_cache_idx) {
  if (out_tokens) *out_tokens = nullptr;
  if (!plan || !start_token_handle || !cross_k_in || !cross_v_in ||
      !out_tokens || !out_kv_keys || !out_kv_values || !out_cache_idx) {
    return false;
  }
  const int num_layers = static_cast<int>(plan->layers.size());
  for (int i = 0; i < num_layers; ++i) {
    out_kv_keys[i] = nullptr;
    out_kv_values[i] = nullptr;
  }
  if (num_steps <= 0 || cache_idx_in < 0 || min_kv_capacity < 0) {
    std::cerr << "mlx_cohere_asr_decoder_plan_decode_steps: invalid parameters "
                 "(num_steps="
              << num_steps << ", cache_idx_in=" << cache_idx_in
              << ", min_kv_capacity=" << min_kv_capacity << ")" << std::endl;
    return false;
  }
  constexpr int64_t kMaxInt = std::min<int64_t>(
      static_cast<int64_t>(std::numeric_limits<int>::max()),
      static_cast<int64_t>(std::numeric_limits<int32_t>::max()));
  const int64_t end_idx64 =
      static_cast<int64_t>(cache_idx_in) + static_cast<int64_t>(num_steps);
  if (end_idx64 > kMaxInt) {
    std::cerr << "mlx_cohere_asr_decoder_plan_decode_steps: cache index "
                 "overflow ("
              << end_idx64 << ")" << std::endl;
    return false;
  }
  const int64_t req_total64 =
      std::max<int64_t>(end_idx64, static_cast<int64_t>(min_kv_capacity));
  int wave_rounded_cap = 0;
  if (!cohere_round_kv_capacity_checked(
          req_total64, wave_rounded_cap,
          "mlx_cohere_asr_decoder_plan_decode_steps")) {
    return false;
  }
  try {
    array cur_tok = *reinterpret_cast<const array*>(start_token_handle);
    if (cur_tok.ndim() == 1 && cur_tok.shape(0) == 1) {
      cur_tok = reshape(cur_tok, {1, 1});
    }
    if (cur_tok.ndim() != 2 || cur_tok.shape(0) != 1 || cur_tok.shape(1) != 1) {
      return false;
    }

    std::vector<const array*> cross_k_ptrs(static_cast<size_t>(num_layers));
    std::vector<const array*> cross_v_ptrs(static_cast<size_t>(num_layers));
    for (int i = 0; i < num_layers; ++i) {
      if (!cross_k_in[i] || !cross_v_in[i]) {
        return false;
      }
      cross_k_ptrs[static_cast<size_t>(i)] =
          reinterpret_cast<const array*>(cross_k_in[i]);
      cross_v_ptrs[static_cast<size_t>(i)] =
          reinterpret_cast<const array*>(cross_v_in[i]);
    }

    std::vector<std::optional<array>> kv_keys(static_cast<size_t>(num_layers));
    std::vector<std::optional<array>> kv_values(static_cast<size_t>(num_layers));
    if (self_kv_keys_in && self_kv_values_in) {
      for (int i = 0; i < num_layers; ++i) {
        if (self_kv_keys_in[i]) {
          kv_keys[static_cast<size_t>(i)] =
              *reinterpret_cast<const array*>(self_kv_keys_in[i]);
        }
        if (self_kv_values_in[i]) {
          kv_values[static_cast<size_t>(i)] =
              *reinterpret_cast<const array*>(self_kv_values_in[i]);
        }
      }
    }

    const int end_idx = static_cast<int>(end_idx64);
    const int32_t wave_min_cap = static_cast<int32_t>(req_total64);
    std::vector<array> tokens;
    tokens.reserve(static_cast<size_t>(num_steps));

    int cur_idx = cache_idx_in;
    for (int s = 0; s < num_steps; ++s) {
      const array* pos_ptr = nullptr;
      std::optional<array> fallback_pos;
      if (cur_idx >= 0 &&
          static_cast<size_t>(cur_idx) < plan->pos_offsets.size()) {
        pos_ptr = &plan->pos_offsets[static_cast<size_t>(cur_idx)];
      } else {
        fallback_pos.emplace(array({cur_idx}, mlx::core::int32));
        pos_ptr = &*fallback_pos;
      }

      std::optional<array> step_tok;
      int next_idx = 0;
      const bool step_exclusive = (s > 0) || kv_buffers_exclusive;
      const int32_t required_cap = (s == 0) ? end_idx : (cur_idx + 1);
      if (!cohere_decoder_step_internal(
              plan,
              cur_tok,
              kv_keys,
              kv_values,
              cross_k_ptrs,
              cross_v_ptrs,
              cur_idx,
              *pos_ptr,
              step_exclusive,
              wave_min_cap,
              required_cap,
              /*return_argmax=*/true,
              step_tok,
              next_idx) ||
          !step_tok.has_value()) {
        return false;
      }
      cur_tok = *step_tok;
      tokens.push_back(std::move(*step_tok));
      cur_idx = next_idx;
    }

    array out_arr =
        (num_steps == 1) ? std::move(tokens[0]) : concatenate(tokens, 1);
    *out_tokens = reinterpret_cast<mlx_array*>(new array(std::move(out_arr)));
    for (int i = 0; i < num_layers; ++i) {
      out_kv_keys[i] = reinterpret_cast<mlx_array*>(
          new array(std::move(*kv_keys[static_cast<size_t>(i)])));
      out_kv_values[i] = reinterpret_cast<mlx_array*>(
          new array(std::move(*kv_values[static_cast<size_t>(i)])));
    }
    *out_cache_idx = cur_idx;
    return true;
  } catch (const std::exception& e) {
    if (out_tokens && *out_tokens) {
      delete reinterpret_cast<array*>(*out_tokens);
      *out_tokens = nullptr;
    }
    for (int i = 0; i < num_layers; ++i) {
      if (out_kv_keys[i]) {
        delete reinterpret_cast<array*>(out_kv_keys[i]);
        out_kv_keys[i] = nullptr;
      }
      if (out_kv_values[i]) {
        delete reinterpret_cast<array*>(out_kv_values[i]);
        out_kv_values[i] = nullptr;
      }
    }
    std::cerr << "mlx_cohere_asr_decoder_plan_decode_steps error: " << e.what()
              << std::endl;
    return false;
  }
}

}  // extern "C"
