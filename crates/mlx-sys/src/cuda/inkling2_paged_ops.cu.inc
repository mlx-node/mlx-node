R"cuda(
// Inkling-2-Mini CUDA NVRTC Paged-Path & Helper Ops (100% header-free).
// Shape-generic across arbitrary T, C, dim, num_heads, num_kv_heads, head_dim, d_rel.
// Uses explicit IEEE non-FMA intrinsics (__fmul_rn / __fadd_rn / __fsub_rn / __fdiv_rn)
// to match Metal `#pragma clang fp contract(off)` bit-for-bit.

typedef signed char i8_t;
typedef unsigned char u8_t;
typedef unsigned short u16_t;
typedef int i32_t;
typedef unsigned int u32_t;
typedef long long i64_t;
typedef unsigned long long u64_t;

__device__ __forceinline__ float ink_neg_inf() {
  return __uint_as_float(0xff800000u);
}

__device__ __forceinline__ float ink_bf16_to_f32(u16_t bits) {
  return __uint_as_float(static_cast<u32_t>(bits) << 16);
}

__device__ __forceinline__ u16_t ink_f32_to_bf16(float x) {
  u32_t u = __float_as_uint(x);
  if ((u & 0x7fffffffu) > 0x7f800000u) {
    return static_cast<u16_t>((u >> 16) | 0x0040u);
  }
  u += 0x7fffu + ((u >> 16) & 1u);
  return static_cast<u16_t>(u >> 16);
}

__device__ __forceinline__ float ink_read_f32(
    const u8_t* ptr, u64_t idx, u32_t is_f32) {
  if (is_f32 != 0u) {
    return reinterpret_cast<const float*>(ptr)[idx];
  }
  return ink_bf16_to_f32(reinterpret_cast<const u16_t*>(ptr)[idx]);
}

__device__ __forceinline__ float4 ink_read_f4(
    const u8_t* ptr, u64_t idx4, u32_t is_f32) {
  if (is_f32 != 0u) {
    return reinterpret_cast<const float4*>(ptr)[idx4];
  }
  const uint2 raw = reinterpret_cast<const uint2*>(ptr)[idx4];
  return make_float4(
      ink_bf16_to_f32(static_cast<u16_t>(raw.x & 0xffffu)),
      ink_bf16_to_f32(static_cast<u16_t>(raw.x >> 16)),
      ink_bf16_to_f32(static_cast<u16_t>(raw.y & 0xffffu)),
      ink_bf16_to_f32(static_cast<u16_t>(raw.y >> 16)));
}

template <bool OutF32>
__device__ __forceinline__ float ink_round_as(float v) {
  if constexpr (OutF32) {
    return v;
  } else {
    return ink_bf16_to_f32(ink_f32_to_bf16(v));
  }
}

template <bool OutF32>
__device__ __forceinline__ void ink_store_elem(void* out, u64_t idx, float v) {
  if constexpr (OutF32) {
    reinterpret_cast<float*>(out)[idx] = v;
  } else {
    reinterpret_cast<u16_t*>(out)[idx] = ink_f32_to_bf16(v);
  }
}

template <bool OutF32>
__device__ __forceinline__ void ink_store_vec4(void* out, u64_t idx4, float4 v) {
  if constexpr (OutF32) {
    reinterpret_cast<float4*>(out)[idx4] = v;
  } else {
    const u32_t b0 = static_cast<u32_t>(ink_f32_to_bf16(v.x));
    const u32_t b1 = static_cast<u32_t>(ink_f32_to_bf16(v.y));
    const u32_t b2 = static_cast<u32_t>(ink_f32_to_bf16(v.z));
    const u32_t b3 = static_cast<u32_t>(ink_f32_to_bf16(v.w));
    uint2 packed;
    packed.x = b0 | (b1 << 16);
    packed.y = b2 | (b3 << 16);
    reinterpret_cast<uint2*>(out)[idx4] = packed;
  }
}

__device__ __forceinline__ float ink_sigmoid(float x) {
  return __fdiv_rn(1.0f, __fadd_rn(1.0f, expf(-x)));
}

__device__ __forceinline__ float ink_softcap(float x, float cap) {
  if (cap <= 0.0f) {
    return x;
  }
  const float scaled = fminf(fmaxf(__fdiv_rn(x, cap), -20.0f), 20.0f);
  return __fmul_rn(cap, tanhf(scaled));
}

__device__ __forceinline__ float ink_warp_sum(float v) {
  v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, 16));
  v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, 8));
  v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, 4));
  v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, 2));
  v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, 1));
  return v;
}

__device__ __forceinline__ float ink_warp_max(float v) {
  v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 16));
  v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 8));
  v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 4));
  v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
  v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
  return v;
}

__device__ __forceinline__ i32_t ink_clamp_i8_q(float scaled) {
  float rf = rintf(scaled);
  if (rf > 127.0f) {
    rf = 127.0f;
  } else if (rf < -127.0f) {
    rf = -127.0f;
  }
  return static_cast<i32_t>(rf);
}

__device__ __forceinline__ void ink_find_seq(
    const i32_t* cu_seqlens,
    u32_t num_seqs,
    u32_t total_t,
    u32_t t,
    u32_t& seq_idx,
    u32_t& seq_start,
    u32_t& seq_end) {
  if (num_seqs <= 1u) {
    seq_idx = 0u;
    seq_start = 0u;
    seq_end = total_t;
    return;
  }
  u32_t lo = 0u;
  u32_t hi = num_seqs;
  while (lo + 1u < hi) {
    const u32_t mid = (lo + hi) >> 1u;
    if (static_cast<u32_t>(cu_seqlens[mid]) <= t) {
      lo = mid;
    } else {
      hi = mid;
    }
  }
  seq_idx = lo;
  seq_start = static_cast<u32_t>(cu_seqlens[lo]);
  seq_end = static_cast<u32_t>(cu_seqlens[lo + 1u]);
}

__device__ __forceinline__ u32_t ink_sconv_path_row(u32_t ancestors, u32_t step) {
  u32_t mask = ancestors;
  for (u32_t i = 0u; i < step; ++i) {
    mask &= mask - 1u;
  }
  return static_cast<u32_t>(__ffs(static_cast<int>(mask)) - 1);
}

__device__ __forceinline__ uint4 ink_sconv_tap_indices(
    u32_t local_t, u32_t has_tree, const u32_t* tree_rows, u32_t global_t) {
  if (has_tree != 0u) {
    const u32_t ancestors = tree_rows[static_cast<u64_t>(global_t) * 2ull + 0ull];
    const u32_t word1 = tree_rows[static_cast<u64_t>(global_t) * 2ull + 1ull];
    const u32_t depth = word1 >> 16u;
    const u32_t idx3 = (depth >= 3u)
        ? (3u + ink_sconv_path_row(ancestors, depth - 3u))
        : depth;
    const u32_t idx2 = (depth >= 2u)
        ? (3u + ink_sconv_path_row(ancestors, depth - 2u))
        : (depth + 1u);
    const u32_t idx1 = (depth >= 1u)
        ? (3u + ink_sconv_path_row(ancestors, depth - 1u))
        : (depth + 2u);
    const u32_t idx0 = 3u + local_t;
    return make_uint4(idx3, idx2, idx1, idx0);
  }
  return make_uint4(local_t, local_t + 1u, local_t + 2u, local_t + 3u);
}

template <bool XF32>
__device__ __forceinline__ float ink_sconv_read_full_strided(
    const u8_t* hist_raw,
    u64_t hist_base,
    u32_t hist_row_stride,
    u32_t hist_is_f32,
    const void* x_raw,
    u32_t seq_start,
    u32_t x_stride,
    u32_t local_idx,
    u32_t ch) {
  if (local_idx < 3u) {
    return ink_read_f32(
        hist_raw,
        hist_base + static_cast<u64_t>(local_idx) * static_cast<u64_t>(hist_row_stride) + ch,
        hist_is_f32);
  }
  const u32_t global_t = seq_start + (local_idx - 3u);
  const u64_t x_idx = static_cast<u64_t>(global_t) * static_cast<u64_t>(x_stride) + ch;
  if constexpr (XF32) {
    return reinterpret_cast<const float*>(x_raw)[x_idx];
  } else {
    return ink_bf16_to_f32(reinterpret_cast<const u16_t*>(x_raw)[x_idx]);
  }
}

__device__ __forceinline__ float ink_sconv_eval_acc(
    float x0, float x1, float x2, float x3,
    float w0, float w1, float w2, float w3) {
  float acc = __fadd_rn(x0, __fmul_rn(w3, x3));
  acc = __fadd_rn(acc, __fmul_rn(w2, x2));
  acc = __fadd_rn(acc, __fmul_rn(w1, x1));
  acc = __fadd_rn(acc, __fmul_rn(w0, x0));
  return acc;
}
)cuda"
R"cuda(
// ============================================================================
// 1. ink2_gate_sink_cuda (zero-copy strided gate)
// Grid: dim3(rows, 1, 1), Block: dim3(256, 1, 1)
// ============================================================================
struct Ink2GateSinkParams {
  u32_t rows;
  u32_t head_dim;
  u32_t num_heads;
  u32_t gate_row_stride;
  u32_t gate_is_f32;
  u32_t sink_is_f32;
};

template <bool OutF32>
__global__ void ink2_gate_sink_cuda(
    const void* __restrict__ o_raw,
    const u8_t* __restrict__ gate_raw,
    const float* __restrict__ lse,
    const u8_t* __restrict__ sink_raw,
    void* __restrict__ out,
    Ink2GateSinkParams params) {
  const u32_t row = blockIdx.x;
  if (row >= params.rows) {
    return;
  }
  const float sink_val = ink_read_f32(sink_raw, static_cast<u64_t>(row), params.sink_is_f32);
  const float sink_scale = ink_sigmoid(__fsub_rn(lse[row], sink_val));
  const u64_t base = static_cast<u64_t>(row) * static_cast<u64_t>(params.head_dim);
  const u32_t t = row / params.num_heads;
  const u32_t h = row - t * params.num_heads;
  const u64_t gate_base =
      static_cast<u64_t>(t) * static_cast<u64_t>(params.gate_row_stride) +
      static_cast<u64_t>(h) * static_cast<u64_t>(params.head_dim);
  for (u32_t d = threadIdx.x; d < params.head_dim; d += blockDim.x) {
    const u64_t idx = base + d;
    const float o_val = OutF32
        ? reinterpret_cast<const float*>(o_raw)[idx]
        : ink_bf16_to_f32(reinterpret_cast<const u16_t*>(o_raw)[idx]);
    const float g_val = ink_read_f32(gate_raw, gate_base + d, params.gate_is_f32);
    const float y = __fmul_rn(__fmul_rn(o_val, ink_sigmoid(g_val)), sink_scale);
    ink_store_elem<OutF32>(out, idx, y);
  }
}

// ============================================================================
// 2. ink2_situ_cuda
// Grid: dim3((num_rows * inter_dim + 255) / 256, 1, 1), Block: dim3(256, 1, 1)
// ============================================================================
struct Ink2SituParams {
  u32_t num_rows;
  u32_t inter_dim;
  float gate_softcap;
  float up_softcap;
  u32_t interleaved;
  u32_t has_outer_scale;
  u32_t outer_scale_is_f32;
  u32_t _pad;
};

template <bool OutF32>
__global__ void ink2_situ_cuda(
    const void* __restrict__ gate_up_raw,
    const u8_t* __restrict__ outer_scale_raw,
    const i32_t* __restrict__ expert_indices,
    void* __restrict__ out,
    Ink2SituParams params) {
  const u64_t total = static_cast<u64_t>(params.num_rows) * static_cast<u64_t>(params.inter_dim);
  const u64_t idx = static_cast<u64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) {
    return;
  }
  const u64_t row = idx / static_cast<u64_t>(params.inter_dim);
  const u64_t col = idx - row * static_cast<u64_t>(params.inter_dim);
  const u64_t row_base = row * static_cast<u64_t>(params.inter_dim) * 2ull;
  const u64_t g_idx = (params.interleaved != 0u) ? (row_base + col * 2ull) : (row_base + col);
  const u64_t u_idx = (params.interleaved != 0u)
      ? (row_base + col * 2ull + 1ull)
      : (row_base + static_cast<u64_t>(params.inter_dim) + col);
  float gate_v = OutF32
      ? reinterpret_cast<const float*>(gate_up_raw)[g_idx]
      : ink_bf16_to_f32(reinterpret_cast<const u16_t*>(gate_up_raw)[g_idx]);
  float up_v = OutF32
      ? reinterpret_cast<const float*>(gate_up_raw)[u_idx]
      : ink_bf16_to_f32(reinterpret_cast<const u16_t*>(gate_up_raw)[u_idx]);
  if (params.has_outer_scale != 0u) {
    const i32_t exp_id = expert_indices[row];
    const float s = ink_read_f32(
        outer_scale_raw, static_cast<u64_t>(static_cast<u32_t>(exp_id)),
        params.outer_scale_is_f32);
    gate_v = __fmul_rn(gate_v, s);
    up_v = __fmul_rn(up_v, s);
  }
  const float gate_sc = ink_softcap(gate_v, params.gate_softcap);
  const float up_sc = ink_softcap(up_v, params.up_softcap);
  const float gate_sig = ink_sigmoid(gate_v);
  ink_store_elem<OutF32>(out, idx, __fmul_rn(__fmul_rn(gate_sc, gate_sig), up_sc));
}

// ============================================================================
// 3. ink2_loop_blend_rms_norm_cuda (2D/3D strided, strict FP32 no-FMA)
// Grid: dim3(rows, num_streams, 1), Block: dim3(256, 1, 1)
// ============================================================================
struct Ink2LoopBlendParams {
  u32_t rows;
  u32_t dim;
  u32_t num_streams;
  float eps;
  u32_t dest_row_stride;
  u32_t msg_row_stride;
  u32_t gain_row_stride;
  u32_t forget_row_stride;
  u64_t dest_stream_stride;
  u64_t msg_stream_stride;
  u64_t gain_stream_stride;
  u64_t forget_stream_stride;
  u64_t weight_stream_stride;
  u32_t flags;
  u32_t _pad0;
};

__device__ __forceinline__ float ink_loop_blend_scalar(
    float dest, float msg, float gain_raw, float forget_raw) {
  const float g = tanhf(fminf(fmaxf(gain_raw, -20.0f), 20.0f));
  const float f = tanhf(fminf(fmaxf(forget_raw, -20.0f), 20.0f));
  const float one_minus_f = __fsub_rn(1.0f, f);
  const float kept = __fmul_rn(one_minus_f, dest);
  const float added = __fmul_rn(g, msg);
  return __fadd_rn(kept, added);
}

template <bool OutF32>
__global__ void ink2_loop_blend_rms_norm_cuda(
    const u8_t* __restrict__ dest_raw,
    const u8_t* __restrict__ msg_raw,
    const u8_t* __restrict__ gain_raw,
    const u8_t* __restrict__ forget_raw,
    const u8_t* __restrict__ norm_weight_raw,
    void* __restrict__ out,
    Ink2LoopBlendParams params) {
  constexpr u32_t kThreads = 256u;
  constexpr u32_t kMaxRegs = 16u;
  __shared__ float partial_sums[8];

  const u32_t row = blockIdx.x;
  const u32_t stream = blockIdx.y;
  if (row >= params.rows || stream >= params.num_streams) {
    return;
  }
  const u32_t tid = threadIdx.x;
  const u32_t lane = tid & 31u;
  const u32_t warp = tid >> 5u;
  const u32_t dim = params.dim;

  const u32_t dest_f32 = (params.flags >> 0u) & 1u;
  const u32_t msg_f32 = (params.flags >> 1u) & 1u;
  const u32_t gain_f32 = (params.flags >> 2u) & 1u;
  const u32_t forget_f32 = (params.flags >> 3u) & 1u;
  const u32_t weight_f32 = (params.flags >> 4u) & 1u;

  const u64_t dest_base = static_cast<u64_t>(stream) * params.dest_stream_stride +
      static_cast<u64_t>(row) * params.dest_row_stride;
  const u64_t msg_base = static_cast<u64_t>(stream) * params.msg_stream_stride +
      static_cast<u64_t>(row) * params.msg_row_stride;
  const u64_t gain_base = static_cast<u64_t>(stream) * params.gain_stream_stride +
      static_cast<u64_t>(row) * params.gain_row_stride;
  const u64_t forget_base = static_cast<u64_t>(stream) * params.forget_stream_stride +
      static_cast<u64_t>(row) * params.forget_row_stride;
  const u64_t weight_base = static_cast<u64_t>(stream) * params.weight_stream_stride;
  const u64_t out_base =
      (static_cast<u64_t>(stream) * params.rows + row) * static_cast<u64_t>(dim);

  float regs[kMaxRegs];
  const bool fits_regs = dim <= kThreads * kMaxRegs;
  float sum_sq = 0.0f;
  u32_t reg_i = 0u;
  for (u32_t i = tid; i < dim; i += kThreads) {
    const float d = ink_read_f32(dest_raw, dest_base + i, dest_f32);
    const float m = ink_read_f32(msg_raw, msg_base + i, msg_f32);
    const float g = ink_read_f32(gain_raw, gain_base + i, gain_f32);
    const float f = ink_read_f32(forget_raw, forget_base + i, forget_f32);
    const float b = ink_loop_blend_scalar(d, m, g, f);
    if (fits_regs) {
      regs[reg_i++] = b;
    }
    sum_sq = __fadd_rn(sum_sq, __fmul_rn(b, b));
  }

  sum_sq = ink_warp_sum(sum_sq);
  if (lane == 0u) {
    partial_sums[warp] = sum_sq;
  }
  __syncthreads();
  if (warp == 0u) {
    float v = (lane < 8u) ? partial_sums[lane] : 0.0f;
    v = ink_warp_sum(v);
    if (lane == 0u) {
      partial_sums[0] =
          rsqrtf(__fadd_rn(__fdiv_rn(v, static_cast<float>(dim)), params.eps));
    }
  }
  __syncthreads();
  const float inv_rms = partial_sums[0];

  reg_i = 0u;
  for (u32_t i = tid; i < dim; i += kThreads) {
    float b;
    if (fits_regs) {
      b = regs[reg_i++];
    } else {
      const float d = ink_read_f32(dest_raw, dest_base + i, dest_f32);
      const float m = ink_read_f32(msg_raw, msg_base + i, msg_f32);
      const float g = ink_read_f32(gain_raw, gain_base + i, gain_f32);
      const float f = ink_read_f32(forget_raw, forget_base + i, forget_f32);
      b = ink_loop_blend_scalar(d, m, g, f);
    }
    const float w = ink_read_f32(norm_weight_raw, weight_base + i, weight_f32);
    ink_store_elem<OutF32>(out, out_base + i, __fmul_rn(__fmul_rn(b, inv_rms), w));
  }
}

// ============================================================================
// 4. ink2_pair_rms_norm_cuda
// Grid: dim3(rows, 2 * num_streams, 1), Block: dim3(256, 1, 1)
// ============================================================================
struct Ink2PairRmsNormParams {
  u32_t rows;
  u32_t dim;
  u32_t num_streams;
  float eps;
  u32_t dest_row_stride;
  u32_t msg_row_stride;
  u32_t dest_is_f32;
  u32_t msg_is_f32;
  u64_t dest_stream_stride;
  u64_t msg_stream_stride;
};

template <bool OutF32>
__global__ void ink2_pair_rms_norm_cuda(
    const u8_t* __restrict__ dest_raw,
    const u8_t* __restrict__ msg_raw,
    void* __restrict__ out,
    Ink2PairRmsNormParams params) {
  constexpr u32_t kThreads = 256u;
  constexpr u32_t kMaxRegs = 16u;
  __shared__ float partial_sums[8];

  const u32_t row = blockIdx.x;
  const u32_t stream = blockIdx.y >> 1u;
  const u32_t half_idx = blockIdx.y & 1u;
  if (row >= params.rows || stream >= params.num_streams) {
    return;
  }
  const u32_t tid = threadIdx.x;
  const u32_t lane = tid & 31u;
  const u32_t warp = tid >> 5u;
  const u32_t dim = params.dim;

  const u8_t* in_ptr = (half_idx == 0u) ? dest_raw : msg_raw;
  const u32_t is_f32 = (half_idx == 0u) ? params.dest_is_f32 : params.msg_is_f32;
  const u64_t in_base = (half_idx == 0u)
      ? (static_cast<u64_t>(stream) * params.dest_stream_stride +
         static_cast<u64_t>(row) * params.dest_row_stride)
      : (static_cast<u64_t>(stream) * params.msg_stream_stride +
         static_cast<u64_t>(row) * params.msg_row_stride);
  const u64_t out_base =
      ((static_cast<u64_t>(stream) * params.rows + row) * 2ull + half_idx) *
      static_cast<u64_t>(dim);

  float regs[kMaxRegs];
  const bool fits_regs = dim <= kThreads * kMaxRegs;
  float sum_sq = 0.0f;
  u32_t reg_i = 0u;
  for (u32_t i = tid; i < dim; i += kThreads) {
    const float v = ink_read_f32(in_ptr, in_base + i, is_f32);
    if (fits_regs) {
      regs[reg_i++] = v;
    }
    sum_sq = __fadd_rn(sum_sq, __fmul_rn(v, v));
  }

  sum_sq = ink_warp_sum(sum_sq);
  if (lane == 0u) {
    partial_sums[warp] = sum_sq;
  }
  __syncthreads();
  if (warp == 0u) {
    float v = (lane < 8u) ? partial_sums[lane] : 0.0f;
    v = ink_warp_sum(v);
    if (lane == 0u) {
      partial_sums[0] =
          rsqrtf(__fadd_rn(__fdiv_rn(v, static_cast<float>(dim)), params.eps));
    }
  }
  __syncthreads();
  const float inv_rms = partial_sums[0];

  reg_i = 0u;
  for (u32_t i = tid; i < dim; i += kThreads) {
    const float v = fits_regs ? regs[reg_i++] : ink_read_f32(in_ptr, in_base + i, is_f32);
    ink_store_elem<OutF32>(out, out_base + i, __fmul_rn(v, inv_rms));
  }
}
)cuda"
R"cuda(
// ============================================================================
// 5. ink2_sconv_k4_cuda (single-seq static/dynamic k=4 ShortConv + tree)
// Grid: dim3(seq_len, (channels + 255) / 256, 1), Block: dim3(256, 1, 1)
// ============================================================================
struct Ink2SconvK4Params {
  u32_t seq_len;
  u32_t channels;
  u32_t is_dynamic;
  u32_t num_kv_heads;
  u32_t weight_is_f32;
  u32_t history_is_f32;
  u32_t dyn_is_f32;
  u32_t x_row_stride;
  u32_t has_tree;
  u32_t _pad0;
  u32_t _pad1;
  u32_t _pad2;
};

template <bool OutF32>
__global__ void ink2_sconv_k4_cuda(
    const void* __restrict__ x_raw,
    const u8_t* __restrict__ weight_raw,
    const u8_t* __restrict__ history_in_raw,
    const u8_t* __restrict__ dyn_taps_raw,
    void* __restrict__ y_out,
    void* __restrict__ history_out,
    const u32_t* __restrict__ tree_rows,
    Ink2SconvK4Params params) {
  const u32_t t = blockIdx.x;
  const u32_t ch = blockIdx.y * blockDim.x + threadIdx.x;
  const u32_t C = params.channels;
  const u32_t T_len = params.seq_len;
  if (t >= T_len || ch >= C) {
    return;
  }
  const u32_t x_stride = params.x_row_stride;
  const uint4 taps = ink_sconv_tap_indices(t, params.has_tree, tree_rows, t);

  const float x3 = ink_sconv_read_full_strided<OutF32>(
      history_in_raw, 0ull, C, params.history_is_f32, x_raw, 0u, x_stride, taps.x, ch);
  const float x2 = ink_sconv_read_full_strided<OutF32>(
      history_in_raw, 0ull, C, params.history_is_f32, x_raw, 0u, x_stride, taps.y, ch);
  const float x1 = ink_sconv_read_full_strided<OutF32>(
      history_in_raw, 0ull, C, params.history_is_f32, x_raw, 0u, x_stride, taps.z, ch);
  const float x0 = ink_sconv_read_full_strided<OutF32>(
      history_in_raw, 0ull, C, params.history_is_f32, x_raw, 0u, x_stride, taps.w, ch);

  const u64_t w_base = static_cast<u64_t>(ch) * 4ull;
  float w3 = ink_read_f32(weight_raw, w_base + 0ull, params.weight_is_f32);
  float w2 = ink_read_f32(weight_raw, w_base + 1ull, params.weight_is_f32);
  float w1 = ink_read_f32(weight_raw, w_base + 2ull, params.weight_is_f32);
  float w0 = ink_read_f32(weight_raw, w_base + 3ull, params.weight_is_f32);

  float scale;
  if (params.is_dynamic != 0u) {
    const u32_t head_dim = C / params.num_kv_heads;
    const u32_t h = ch / head_dim;
    const u64_t d_base =
        (static_cast<u64_t>(t) * params.num_kv_heads + h) * 4ull;
    w0 = __fadd_rn(w0, ink_read_f32(dyn_taps_raw, d_base + 0ull, params.dyn_is_f32));
    w1 = __fadd_rn(w1, ink_read_f32(dyn_taps_raw, d_base + 1ull, params.dyn_is_f32));
    w2 = __fadd_rn(w2, ink_read_f32(dyn_taps_raw, d_base + 2ull, params.dyn_is_f32));
    w3 = __fadd_rn(w3, ink_read_f32(dyn_taps_raw, d_base + 3ull, params.dyn_is_f32));
    scale = 1.0f / 3.0f;
  } else {
    scale = 0.44721359549995793f;
  }

  const float acc = ink_sconv_eval_acc(x0, x1, x2, x3, w0, w1, w2, w3);
  ink_store_elem<OutF32>(
      y_out, static_cast<u64_t>(t) * static_cast<u64_t>(C) + ch,
      __fmul_rn(acc, scale));

  if (t == T_len - 1u) {
    ink_store_elem<OutF32>(history_out, 0ull * C + ch, x2);
    ink_store_elem<OutF32>(history_out, 1ull * C + ch, x1);
    ink_store_elem<OutF32>(history_out, 2ull * C + ch, x0);
  }
}

// ============================================================================
// 6. ink2_sconv_k4_ragged_cuda (multi-seq ragged + optional FP32 residuals)
// Grid: dim3(seq_len, (channels + 255) / 256, 1), Block: dim3(256, 1, 1)
// ============================================================================
struct Ink2SconvK4RaggedParams {
  u32_t seq_len;
  u32_t channels;
  u32_t num_seqs;
  u32_t is_dynamic;
  u32_t num_kv_heads;
  u32_t packed_hist;
  u32_t x_row_stride;
  u32_t res_a_stride;
  u32_t res_b_stride;
  u32_t flags;
  u32_t hist_f32_mask;
  u32_t has_tree;
};

template <bool OutF32>
__global__ void ink2_sconv_k4_ragged_cuda(
    const void* __restrict__ x_raw,
    const u8_t* __restrict__ weight_raw,
    const u8_t* __restrict__ dyn_taps_raw,
    const i32_t* __restrict__ cu_seqlens,
    const u8_t* __restrict__ res_a_raw,
    const u8_t* __restrict__ res_b_raw,
    const u8_t* __restrict__ h0,
    const u8_t* __restrict__ h1,
    const u8_t* __restrict__ h2,
    const u8_t* __restrict__ h3,
    void* __restrict__ y_out,
    void* __restrict__ hist_out,
    const u32_t* __restrict__ tree_rows,
    Ink2SconvK4RaggedParams params) {
  const u32_t t = blockIdx.x;
  const u32_t ch = blockIdx.y * blockDim.x + threadIdx.x;
  const u32_t C = params.channels;
  if (t >= params.seq_len || ch >= C) {
    return;
  }

  u32_t seq_idx = 0u;
  u32_t seq_start = 0u;
  u32_t seq_end = params.seq_len;
  ink_find_seq(cu_seqlens, params.num_seqs, params.seq_len, t, seq_idx, seq_start, seq_end);
  const u32_t local_t = t - seq_start;
  const u32_t seq_t_len = seq_end - seq_start;

  const u8_t* h_ptr;
  u64_t h_base;
  u32_t h_f32;
  if (params.packed_hist != 0u) {
    h_ptr = h0;
    h_base = static_cast<u64_t>(seq_idx) * 3ull * static_cast<u64_t>(C);
    h_f32 = params.hist_f32_mask & 1u;
  } else {
    h_ptr = (seq_idx == 0u) ? h0 : (seq_idx == 1u) ? h1 : (seq_idx == 2u) ? h2 : h3;
    h_base = 0ull;
    h_f32 = (params.hist_f32_mask >> seq_idx) & 1u;
  }

  const u32_t x_stride = params.x_row_stride;
  const uint4 taps = ink_sconv_tap_indices(local_t, params.has_tree, tree_rows, t);
  const float x3 = ink_sconv_read_full_strided<OutF32>(
      h_ptr, h_base, C, h_f32, x_raw, seq_start, x_stride, taps.x, ch);
  const float x2 = ink_sconv_read_full_strided<OutF32>(
      h_ptr, h_base, C, h_f32, x_raw, seq_start, x_stride, taps.y, ch);
  const float x1 = ink_sconv_read_full_strided<OutF32>(
      h_ptr, h_base, C, h_f32, x_raw, seq_start, x_stride, taps.z, ch);
  const float x0 = ink_sconv_read_full_strided<OutF32>(
      h_ptr, h_base, C, h_f32, x_raw, seq_start, x_stride, taps.w, ch);

  const u32_t w_f32 = (params.flags >> 0u) & 1u;
  const u64_t w_base = static_cast<u64_t>(ch) * 4ull;
  float w3 = ink_read_f32(weight_raw, w_base + 0ull, w_f32);
  float w2 = ink_read_f32(weight_raw, w_base + 1ull, w_f32);
  float w1 = ink_read_f32(weight_raw, w_base + 2ull, w_f32);
  float w0 = ink_read_f32(weight_raw, w_base + 3ull, w_f32);

  float scale;
  if (params.is_dynamic != 0u) {
    const u32_t dyn_f32 = (params.flags >> 1u) & 1u;
    const u32_t head_dim = C / params.num_kv_heads;
    const u32_t h = ch / head_dim;
    const u64_t d_base =
        (static_cast<u64_t>(t) * params.num_kv_heads + h) * 4ull;
    w0 = __fadd_rn(w0, ink_read_f32(dyn_taps_raw, d_base + 0ull, dyn_f32));
    w1 = __fadd_rn(w1, ink_read_f32(dyn_taps_raw, d_base + 1ull, dyn_f32));
    w2 = __fadd_rn(w2, ink_read_f32(dyn_taps_raw, d_base + 2ull, dyn_f32));
    w3 = __fadd_rn(w3, ink_read_f32(dyn_taps_raw, d_base + 3ull, dyn_f32));
    scale = 1.0f / 3.0f;
  } else {
    scale = 0.44721359549995793f;
  }

  const float acc = ink_sconv_eval_acc(x0, x1, x2, x3, w0, w1, w2, w3);
  const float conv_val = ink_round_as<OutF32>(__fmul_rn(acc, scale));

  const bool has_res_a = ((params.flags >> 2u) & 1u) != 0u;
  const bool has_res_b = ((params.flags >> 4u) & 1u) != 0u;
  const u64_t y_idx = static_cast<u64_t>(t) * static_cast<u64_t>(C) + ch;
  if (has_res_a || has_res_b) {
    float res = 0.0f;
    if (has_res_a) {
      const u32_t ra_f32 = (params.flags >> 3u) & 1u;
      res = __fadd_rn(
          res,
          ink_read_f32(
              res_a_raw, static_cast<u64_t>(t) * params.res_a_stride + ch, ra_f32));
    }
    if (has_res_b) {
      const u32_t rb_f32 = (params.flags >> 5u) & 1u;
      res = __fadd_rn(
          res,
          ink_read_f32(
              res_b_raw, static_cast<u64_t>(t) * params.res_b_stride + ch, rb_f32));
    }
    ink_store_elem<OutF32>(y_out, y_idx, __fadd_rn(res, conv_val));
  } else {
    ink_store_elem<OutF32>(y_out, y_idx, conv_val);
  }

  if (t == 0u && params.num_seqs > 1u) {
    for (u32_t s = 0u; s < params.num_seqs; ++s) {
      if (cu_seqlens[s] == cu_seqlens[s + 1u]) {
        const u8_t* eh_ptr;
        u64_t eh_base;
        u32_t eh_f32;
        if (params.packed_hist != 0u) {
          eh_ptr = h0;
          eh_base = static_cast<u64_t>(s) * 3ull * static_cast<u64_t>(C);
          eh_f32 = params.hist_f32_mask & 1u;
        } else {
          eh_ptr = (s == 0u) ? h0 : (s == 1u) ? h1 : (s == 2u) ? h2 : h3;
          eh_base = 0ull;
          eh_f32 = (params.hist_f32_mask >> s) & 1u;
        }
        const u64_t eout_base =
            static_cast<u64_t>(s) * 3ull * static_cast<u64_t>(C);
        for (u32_t row_k = 0u; row_k < 3u; ++row_k) {
          const float hv = ink_read_f32(
              eh_ptr, eh_base + static_cast<u64_t>(row_k) * C + ch, eh_f32);
          ink_store_elem<OutF32>(
              hist_out, eout_base + static_cast<u64_t>(row_k) * C + ch, hv);
        }
      }
    }
  }

  if (local_t == seq_t_len - 1u) {
    const u64_t ho_base =
        static_cast<u64_t>(seq_idx) * 3ull * static_cast<u64_t>(C);
    ink_store_elem<OutF32>(hist_out, ho_base + 0ull * C + ch, x2);
    ink_store_elem<OutF32>(hist_out, ho_base + 1ull * C + ch, x1);
    ink_store_elem<OutF32>(hist_out, ho_base + 2ull * C + ch, x0);
  }
}
)cuda"
R"cuda(
// ============================================================================
// 7. ink2_qr_clip_cuda (strided Q & R L2-clip + optional global tau)
// Grid: dim3(seq_len, num_heads, 1), Block: dim3(32, 1, 1)
// ============================================================================
struct Ink2QrClipParams {
  u32_t seq_len;
  u32_t num_heads;
  u32_t head_dim;
  u32_t d_rel;
  u32_t q_row_stride;
  u32_t r_row_stride;
  float qk_thresh;
  float rel_thresh;
  float eps;
  u32_t flags;
  u32_t _pad0;
  u32_t _pad1;
};

template <bool QOutF32>
__device__ __forceinline__ void ink2_qr_clip_device(
    const u8_t* q_in_raw,
    const u8_t* r_in_raw,
    const u8_t* q_clip_raw,
    const u8_t* rel_clip_raw,
    const u8_t* tau_raw,
    void* q_out,
    float* r_out,
    const Ink2QrClipParams& params,
    u32_t h,
    u32_t t,
    u32_t lane) {
  if (h >= params.num_heads || t >= params.seq_len) {
    return;
  }
  const u32_t q_f32 = (params.flags >> 0u) & 1u;
  const u32_t r_f32 = (params.flags >> 1u) & 1u;
  const u32_t qc_f32 = (params.flags >> 2u) & 1u;
  const u32_t rc_f32 = (params.flags >> 3u) & 1u;
  const u32_t has_tau = (params.flags >> 4u) & 1u;
  const u32_t tau_f32 = (params.flags >> 5u) & 1u;
  const u32_t r_round_bf16 = (params.flags >> 6u) & 1u;

  const float tau_val =
      (has_tau != 0u) ? ink_read_f32(tau_raw, static_cast<u64_t>(t), tau_f32) : 1.0f;

  // Q head (1 warp = 32 lanes)
  const u32_t hd = params.head_dim;
  const u64_t q_in_base =
      static_cast<u64_t>(t) * params.q_row_stride + static_cast<u64_t>(h) * hd;
  const u64_t q_clip_base = static_cast<u64_t>(h) * hd;
  const u64_t q_out_base =
      (static_cast<u64_t>(t) * params.num_heads + h) * static_cast<u64_t>(hd);

  float q_regs[8];
  float q_norm_sq = 0.0f;
  u32_t reg_i = 0u;
  for (u32_t d = lane; d < hd; d += 32u) {
    const float v = ink_read_f32(q_in_raw, q_in_base + d, q_f32);
    const float w = ink_read_f32(q_clip_raw, q_clip_base + d, qc_f32);
    const float u = __fmul_rn(v, w);
    if (reg_i < 8u) {
      q_regs[reg_i] = u;
    }
    ++reg_i;
    q_norm_sq = __fadd_rn(q_norm_sq, __fmul_rn(u, u));
  }
  q_norm_sq = ink_warp_sum(q_norm_sq);
  const float q_factor =
      fminf(__fdiv_rn(params.qk_thresh, __fadd_rn(sqrtf(q_norm_sq), params.eps)), 1.0f);

  reg_i = 0u;
  for (u32_t d = lane; d < hd; d += 32u) {
    float u;
    if (reg_i < 8u) {
      u = q_regs[reg_i];
    } else {
      u = __fmul_rn(
          ink_read_f32(q_in_raw, q_in_base + d, q_f32),
          ink_read_f32(q_clip_raw, q_clip_base + d, qc_f32));
    }
    ++reg_i;
    float qc = ink_round_as<QOutF32>(__fmul_rn(u, q_factor));
    if (has_tau != 0u) {
      qc = __fmul_rn(qc, tau_val);
    }
    ink_store_elem<QOutF32>(q_out, q_out_base + d, qc);
  }

  // R head
  const u32_t dr = params.d_rel;
  const u64_t r_in_base =
      static_cast<u64_t>(t) * params.r_row_stride + static_cast<u64_t>(h) * dr;
  const u64_t r_clip_base = static_cast<u64_t>(h) * dr;
  const u64_t r_out_base =
      (static_cast<u64_t>(t) * params.num_heads + h) * static_cast<u64_t>(dr);

  float r_regs[4];
  float r_norm_sq = 0.0f;
  reg_i = 0u;
  for (u32_t d = lane; d < dr; d += 32u) {
    const float v = ink_read_f32(r_in_raw, r_in_base + d, r_f32);
    const float w = ink_read_f32(rel_clip_raw, r_clip_base + d, rc_f32);
    const float u = __fmul_rn(v, w);
    if (reg_i < 4u) {
      r_regs[reg_i] = u;
    }
    ++reg_i;
    r_norm_sq = __fadd_rn(r_norm_sq, __fmul_rn(u, u));
  }
  r_norm_sq = ink_warp_sum(r_norm_sq);
  const float r_factor =
      fminf(__fdiv_rn(params.rel_thresh, __fadd_rn(sqrtf(r_norm_sq), params.eps)), 1.0f);

  reg_i = 0u;
  for (u32_t d = lane; d < dr; d += 32u) {
    float u;
    if (reg_i < 4u) {
      u = r_regs[reg_i];
    } else {
      u = __fmul_rn(
          ink_read_f32(r_in_raw, r_in_base + d, r_f32),
          ink_read_f32(rel_clip_raw, r_clip_base + d, rc_f32));
    }
    ++reg_i;
    float rc = __fmul_rn(u, r_factor);
    if (r_round_bf16 != 0u) {
      rc = ink_bf16_to_f32(ink_f32_to_bf16(rc));
    }
    if (has_tau != 0u) {
      rc = __fmul_rn(rc, tau_val);
    }
    r_out[r_out_base + d] = rc;
  }
}

template <bool QOutF32>
__global__ void ink2_qr_clip_cuda(
    const u8_t* __restrict__ q_in_raw,
    const u8_t* __restrict__ r_in_raw,
    const u8_t* __restrict__ q_clip_raw,
    const u8_t* __restrict__ rel_clip_raw,
    const u8_t* __restrict__ tau_raw,
    void* __restrict__ q_out,
    float* __restrict__ r_out,
    Ink2QrClipParams params) {
  ink2_qr_clip_device<QOutF32>(
      q_in_raw, r_in_raw, q_clip_raw, rel_clip_raw, tau_raw,
      q_out, r_out, params, blockIdx.y, blockIdx.x, threadIdx.x);
}

// ============================================================================
// 8. ink2_sconv_k4_kv_prep_cuda (ShortConv + K L2-clip + V RMSNorm)
// Grid: dim3(seq_len, 2 * num_kv_heads, 1), Block: dim3(32, 1, 1)
// ============================================================================
struct Ink2SconvK4KvPrepParams {
  u32_t seq_len;
  u32_t num_kv_heads;
  u32_t head_dim;
  u32_t num_seqs;
  u32_t k_row_stride;
  u32_t v_row_stride;
  float qk_thresh;
  float v_eps;
  float l2_eps;
  u32_t is_dynamic;
  u32_t packed_hist;
  u32_t flags;
  u32_t k_hist_f32_mask;
  u32_t v_hist_f32_mask;
  u32_t has_tree;
  u32_t _pad1;
  u32_t k_hist_strides[4];
  u32_t v_hist_strides[4];
};

template <bool OutF32>
__global__ void ink2_sconv_k4_kv_prep_cuda(
    const void* __restrict__ k_in,
    const void* __restrict__ v_in,
    const u8_t* __restrict__ k_weight,
    const u8_t* __restrict__ v_weight,
    const u8_t* __restrict__ dyn_k,
    const u8_t* __restrict__ dyn_v,
    const i32_t* __restrict__ cu_seqlens,
    const u8_t* __restrict__ kh0,
    const u8_t* __restrict__ kh1,
    const u8_t* __restrict__ kh2,
    const u8_t* __restrict__ kh3,
    const u8_t* __restrict__ vh0,
    const u8_t* __restrict__ vh1,
    const u8_t* __restrict__ vh2,
    const u8_t* __restrict__ vh3,
    void* __restrict__ k_out,
    void* __restrict__ v_out,
    void* __restrict__ k_hist_out,
    void* __restrict__ v_hist_out,
    const u32_t* __restrict__ tree_rows,
    Ink2SconvK4KvPrepParams params) {
  const u32_t t = blockIdx.x;
  const u32_t tg_x = blockIdx.y;
  const u32_t lane = threadIdx.x;
  const u32_t n_kv = params.num_kv_heads;
  if (tg_x >= 2u * n_kv || t >= params.seq_len) {
    return;
  }
  const bool is_v = tg_x >= n_kv;
  const u32_t h = is_v ? (tg_x - n_kv) : tg_x;
  const u32_t hd = params.head_dim;
  const u32_t C = n_kv * hd;

  u32_t seq_idx = 0u;
  u32_t seq_start = 0u;
  u32_t seq_end = params.seq_len;
  ink_find_seq(cu_seqlens, params.num_seqs, params.seq_len, t, seq_idx, seq_start, seq_end);
  const u32_t local_t = t - seq_start;
  const u32_t seq_t_len = seq_end - seq_start;

  const void* x_ptr = is_v ? v_in : k_in;
  const u32_t x_stride = is_v ? params.v_row_stride : params.k_row_stride;
  const u8_t* w_ptr = is_v ? v_weight : k_weight;
  const u32_t w_f32 = is_v ? ((params.flags >> 1u) & 1u) : ((params.flags >> 0u) & 1u);
  const u8_t* dyn_ptr = is_v ? dyn_v : dyn_k;
  const u32_t dyn_f32 = is_v ? ((params.flags >> 3u) & 1u) : ((params.flags >> 2u) & 1u);
  const u32_t hist_mask = is_v ? params.v_hist_f32_mask : params.k_hist_f32_mask;

  const u8_t* h_ptr;
  u64_t h_base;
  u32_t h_row_stride;
  u32_t h_f32;
  if (params.packed_hist != 0u) {
    h_ptr = is_v ? vh0 : kh0;
    h_base = static_cast<u64_t>(seq_idx) * 3ull * C;
    h_row_stride = C;
    h_f32 = hist_mask & 1u;
  } else {
    if (is_v) {
      h_ptr = (seq_idx == 0u) ? vh0 : (seq_idx == 1u) ? vh1 : (seq_idx == 2u) ? vh2 : vh3;
      h_row_stride = params.v_hist_strides[seq_idx];
    } else {
      h_ptr = (seq_idx == 0u) ? kh0 : (seq_idx == 1u) ? kh1 : (seq_idx == 2u) ? kh2 : kh3;
      h_row_stride = params.k_hist_strides[seq_idx];
    }
    h_base = 0ull;
    h_f32 = (hist_mask >> seq_idx) & 1u;
  }

  void* y_ptr = is_v ? v_out : k_out;
  void* h_out_ptr = is_v ? v_hist_out : k_hist_out;
  const u64_t h_out_base = static_cast<u64_t>(seq_idx) * 3ull * C;

  float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
  float scale = 0.44721359549995793f;
  if (params.is_dynamic != 0u) {
    const u64_t d_base = (static_cast<u64_t>(t) * n_kv + h) * 4ull;
    d0 = ink_read_f32(dyn_ptr, d_base + 0ull, dyn_f32);
    d1 = ink_read_f32(dyn_ptr, d_base + 1ull, dyn_f32);
    d2 = ink_read_f32(dyn_ptr, d_base + 2ull, dyn_f32);
    d3 = ink_read_f32(dyn_ptr, d_base + 3ull, dyn_f32);
    scale = 1.0f / 3.0f;
  }

  if (t == 0u && params.num_seqs > 1u) {
    for (u32_t s = 0u; s < params.num_seqs; ++s) {
      if (cu_seqlens[s] == cu_seqlens[s + 1u]) {
        const u8_t* eh_ptr;
        u64_t eh_base;
        u32_t eh_row_stride;
        u32_t eh_f32;
        if (params.packed_hist != 0u) {
          eh_ptr = is_v ? vh0 : kh0;
          eh_base = static_cast<u64_t>(s) * 3ull * C;
          eh_row_stride = C;
          eh_f32 = hist_mask & 1u;
        } else {
          if (is_v) {
            eh_ptr = (s == 0u) ? vh0 : (s == 1u) ? vh1 : (s == 2u) ? vh2 : vh3;
            eh_row_stride = params.v_hist_strides[s];
          } else {
            eh_ptr = (s == 0u) ? kh0 : (s == 1u) ? kh1 : (s == 2u) ? kh2 : kh3;
            eh_row_stride = params.k_hist_strides[s];
          }
          eh_base = 0ull;
          eh_f32 = (hist_mask >> s) & 1u;
        }
        const u64_t eout_base = static_cast<u64_t>(s) * 3ull * C;
        for (u32_t d = lane; d < hd; d += 32u) {
          const u32_t ch = h * hd + d;
          for (u32_t row_k = 0u; row_k < 3u; ++row_k) {
            const float hv = ink_read_f32(
                eh_ptr, eh_base + static_cast<u64_t>(row_k) * eh_row_stride + ch, eh_f32);
            ink_store_elem<OutF32>(
                h_out_ptr, eout_base + static_cast<u64_t>(row_k) * C + ch, hv);
          }
        }
      }
    }
  }

  const bool is_last_tok = (local_t == seq_t_len - 1u);
  const uint4 taps = ink_sconv_tap_indices(local_t, params.has_tree, tree_rows, t);
  float conv_regs[8];
  float sum_sq = 0.0f;
  u32_t reg_i = 0u;
  for (u32_t d = lane; d < hd; d += 32u) {
    const u32_t ch = h * hd + d;
    const float x3 = ink_sconv_read_full_strided<OutF32>(
        h_ptr, h_base, h_row_stride, h_f32, x_ptr, seq_start, x_stride, taps.x, ch);
    const float x2 = ink_sconv_read_full_strided<OutF32>(
        h_ptr, h_base, h_row_stride, h_f32, x_ptr, seq_start, x_stride, taps.y, ch);
    const float x1 = ink_sconv_read_full_strided<OutF32>(
        h_ptr, h_base, h_row_stride, h_f32, x_ptr, seq_start, x_stride, taps.z, ch);
    const float x0 = ink_sconv_read_full_strided<OutF32>(
        h_ptr, h_base, h_row_stride, h_f32, x_ptr, seq_start, x_stride, taps.w, ch);

    if (is_last_tok) {
      ink_store_elem<OutF32>(h_out_ptr, h_out_base + 0ull * C + ch, x2);
      ink_store_elem<OutF32>(h_out_ptr, h_out_base + 1ull * C + ch, x1);
      ink_store_elem<OutF32>(h_out_ptr, h_out_base + 2ull * C + ch, x0);
    }

    const u64_t w_base = static_cast<u64_t>(ch) * 4ull;
    const float w3 = __fadd_rn(ink_read_f32(w_ptr, w_base + 0ull, w_f32), d3);
    const float w2 = __fadd_rn(ink_read_f32(w_ptr, w_base + 1ull, w_f32), d2);
    const float w1 = __fadd_rn(ink_read_f32(w_ptr, w_base + 2ull, w_f32), d1);
    const float w0 = __fadd_rn(ink_read_f32(w_ptr, w_base + 3ull, w_f32), d0);

    const float acc = ink_sconv_eval_acc(x0, x1, x2, x3, w0, w1, w2, w3);
    const float cv = ink_round_as<OutF32>(__fmul_rn(acc, scale));
    if (reg_i < 8u) {
      conv_regs[reg_i] = cv;
    }
    ++reg_i;
    sum_sq = __fadd_rn(sum_sq, __fmul_rn(cv, cv));
  }

  sum_sq = ink_warp_sum(sum_sq);
  const float factor = is_v
      ? rsqrtf(__fadd_rn(__fdiv_rn(sum_sq, static_cast<float>(hd)), params.v_eps))
      : fminf(__fdiv_rn(params.qk_thresh, __fadd_rn(sqrtf(sum_sq), params.l2_eps)), 1.0f);

  const u64_t out_base = (static_cast<u64_t>(t) * n_kv + h) * static_cast<u64_t>(hd);
  reg_i = 0u;
  for (u32_t d = lane; d < hd; d += 32u) {
    ink_store_elem<OutF32>(y_ptr, out_base + d, __fmul_rn(conv_regs[reg_i++], factor));
  }
}
)cuda"
R"cuda(
// ============================================================================
// 9 & 10. ink2_sconv_k4_kv_prep_paged_cuda & ink2_qr_clip_sconv_k4_kv_prep_paged_cuda
// ============================================================================
struct Ink2SconvK4KvPrepPagedParams {
  u32_t seq_len;
  u32_t num_kv_heads;
  u32_t head_dim;
  u32_t num_seqs;
  u32_t k_row_stride;
  u32_t v_row_stride;
  float qk_thresh;
  float v_eps;
  float l2_eps;
  u32_t is_dynamic;
  u32_t packed_hist;
  u32_t flags;
  u32_t k_hist_f32_mask;
  u32_t v_hist_f32_mask;
  u32_t block_size;
  u32_t kv_mode;
  u32_t k_hist_strides[4];
  u32_t v_hist_strides[4];
};

struct Ink2QrClipSconvK4KvPrepPagedParams {
  Ink2QrClipParams qr;
  Ink2SconvK4KvPrepPagedParams kv;
};

__device__ __forceinline__ void ink2_sconv_k4_kv_prep_paged_device(
    const u16_t* k_in,
    const u16_t* v_in,
    const u8_t* k_weight,
    const u8_t* v_weight,
    const u8_t* dyn_k,
    const u8_t* dyn_v,
    const i32_t* cu_seqlens,
    const u8_t* kh0,
    const u8_t* kh1,
    const u8_t* kh2,
    const u8_t* kh3,
    const u8_t* vh0,
    const u8_t* vh1,
    const u8_t* vh2,
    const u8_t* vh3,
    u16_t* k_hist_out,
    u16_t* v_hist_out,
    u8_t* k_pool,
    u8_t* v_pool,
    float* k_scale,
    float* v_scale,
    const i64_t* slot_mapping,
    const u32_t* tree_rows,
    const Ink2SconvK4KvPrepPagedParams& params,
    u32_t tg_x,
    u32_t t,
    u32_t lane) {
  const u32_t n_kv = params.num_kv_heads;
  if (tg_x >= 2u * n_kv || t >= params.seq_len) {
    return;
  }
  const bool is_v = tg_x >= n_kv;
  const u32_t h = is_v ? (tg_x - n_kv) : tg_x;
  const u32_t hd = params.head_dim;
  const u32_t C = n_kv * hd;

  u32_t seq_idx = 0u;
  u32_t seq_start = 0u;
  u32_t seq_end = params.seq_len;
  ink_find_seq(cu_seqlens, params.num_seqs, params.seq_len, t, seq_idx, seq_start, seq_end);
  const u32_t local_t = t - seq_start;
  const u32_t seq_t_len = seq_end - seq_start;

  const void* x_ptr = is_v ? static_cast<const void*>(v_in) : static_cast<const void*>(k_in);
  const u32_t x_stride = is_v ? params.v_row_stride : params.k_row_stride;
  const u8_t* w_ptr = is_v ? v_weight : k_weight;
  const u32_t w_f32 = is_v ? ((params.flags >> 1u) & 1u) : ((params.flags >> 0u) & 1u);
  const u8_t* dyn_ptr = is_v ? dyn_v : dyn_k;
  const u32_t dyn_f32 = is_v ? ((params.flags >> 3u) & 1u) : ((params.flags >> 2u) & 1u);
  const u32_t hist_mask = is_v ? params.v_hist_f32_mask : params.k_hist_f32_mask;

  const u8_t* h_ptr;
  u64_t h_base;
  u32_t h_row_stride;
  u32_t h_f32;
  if (params.packed_hist != 0u) {
    h_ptr = is_v ? vh0 : kh0;
    h_base = static_cast<u64_t>(seq_idx) * 3ull * C;
    h_row_stride = C;
    h_f32 = hist_mask & 1u;
  } else {
    if (is_v) {
      h_ptr = (seq_idx == 0u) ? vh0 : (seq_idx == 1u) ? vh1 : (seq_idx == 2u) ? vh2 : vh3;
      h_row_stride = params.v_hist_strides[seq_idx];
    } else {
      h_ptr = (seq_idx == 0u) ? kh0 : (seq_idx == 1u) ? kh1 : (seq_idx == 2u) ? kh2 : kh3;
      h_row_stride = params.k_hist_strides[seq_idx];
    }
    h_base = 0ull;
    h_f32 = (hist_mask >> seq_idx) & 1u;
  }

  u16_t* h_out_ptr = is_v ? v_hist_out : k_hist_out;
  const u64_t h_out_base = static_cast<u64_t>(seq_idx) * 3ull * C;

  float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
  float scale = 0.44721359549995793f;
  if (params.is_dynamic != 0u) {
    const u64_t d_base = (static_cast<u64_t>(t) * n_kv + h) * 4ull;
    d0 = ink_read_f32(dyn_ptr, d_base + 0ull, dyn_f32);
    d1 = ink_read_f32(dyn_ptr, d_base + 1ull, dyn_f32);
    d2 = ink_read_f32(dyn_ptr, d_base + 2ull, dyn_f32);
    d3 = ink_read_f32(dyn_ptr, d_base + 3ull, dyn_f32);
    scale = 1.0f / 3.0f;
  }

  // Copy empty-sequence histories BEFORE checking slot_mapping[t] < 0!
  if (t == 0u && params.num_seqs > 1u) {
    for (u32_t s = 0u; s < params.num_seqs; ++s) {
      if (cu_seqlens[s] == cu_seqlens[s + 1u]) {
        const u8_t* eh_ptr;
        u64_t eh_base;
        u32_t eh_row_stride;
        u32_t eh_f32;
        if (params.packed_hist != 0u) {
          eh_ptr = is_v ? vh0 : kh0;
          eh_base = static_cast<u64_t>(s) * 3ull * C;
          eh_row_stride = C;
          eh_f32 = hist_mask & 1u;
        } else {
          if (is_v) {
            eh_ptr = (s == 0u) ? vh0 : (s == 1u) ? vh1 : (s == 2u) ? vh2 : vh3;
            eh_row_stride = params.v_hist_strides[s];
          } else {
            eh_ptr = (s == 0u) ? kh0 : (s == 1u) ? kh1 : (s == 2u) ? kh2 : kh3;
            eh_row_stride = params.k_hist_strides[s];
          }
          eh_base = 0ull;
          eh_f32 = (hist_mask >> s) & 1u;
        }
        const u64_t eout_base = static_cast<u64_t>(s) * 3ull * C;
        for (u32_t d = lane; d < hd; d += 32u) {
          const u32_t ch = h * hd + d;
          for (u32_t row_k = 0u; row_k < 3u; ++row_k) {
            const float hv = ink_read_f32(
                eh_ptr, eh_base + static_cast<u64_t>(row_k) * eh_row_stride + ch, eh_f32);
            h_out_ptr[eout_base + static_cast<u64_t>(row_k) * C + ch] = ink_f32_to_bf16(hv);
          }
        }
      }
    }
  }

  const bool is_last_tok = (local_t == seq_t_len - 1u);
  const u32_t has_tree = (params.flags >> 4u) & 1u;
  const uint4 taps = ink_sconv_tap_indices(local_t, has_tree, tree_rows, t);
  float conv_regs[8];
  float sum_sq = 0.0f;
  u32_t reg_count = 0u;
  for (u32_t d = lane; d < hd; d += 32u) {
    const u32_t ch = h * hd + d;
    const float x3 = ink_sconv_read_full_strided<false>(
        h_ptr, h_base, h_row_stride, h_f32, x_ptr, seq_start, x_stride, taps.x, ch);
    const float x2 = ink_sconv_read_full_strided<false>(
        h_ptr, h_base, h_row_stride, h_f32, x_ptr, seq_start, x_stride, taps.y, ch);
    const float x1 = ink_sconv_read_full_strided<false>(
        h_ptr, h_base, h_row_stride, h_f32, x_ptr, seq_start, x_stride, taps.z, ch);
    const float x0 = ink_sconv_read_full_strided<false>(
        h_ptr, h_base, h_row_stride, h_f32, x_ptr, seq_start, x_stride, taps.w, ch);

    // MUST write updated hist_out BEFORE checking `if (slot < 0) return;`!
    if (is_last_tok) {
      h_out_ptr[h_out_base + 0ull * C + ch] = ink_f32_to_bf16(x2);
      h_out_ptr[h_out_base + 1ull * C + ch] = ink_f32_to_bf16(x1);
      h_out_ptr[h_out_base + 2ull * C + ch] = ink_f32_to_bf16(x0);
    }

    const u64_t w_base = static_cast<u64_t>(ch) * 4ull;
    const float w3 = __fadd_rn(ink_read_f32(w_ptr, w_base + 0ull, w_f32), d3);
    const float w2 = __fadd_rn(ink_read_f32(w_ptr, w_base + 1ull, w_f32), d2);
    const float w1 = __fadd_rn(ink_read_f32(w_ptr, w_base + 2ull, w_f32), d1);
    const float w0 = __fadd_rn(ink_read_f32(w_ptr, w_base + 3ull, w_f32), d0);

    const float acc = ink_sconv_eval_acc(x0, x1, x2, x3, w0, w1, w2, w3);
    const float cv = ink_bf16_to_f32(ink_f32_to_bf16(__fmul_rn(acc, scale)));
    if (reg_count < 8u) {
      conv_regs[reg_count] = cv;
    }
    ++reg_count;
    sum_sq = __fadd_rn(sum_sq, __fmul_rn(cv, cv));
  }

  const i64_t slot = slot_mapping[t];
  if (slot < 0) {
    return;
  }

  sum_sq = ink_warp_sum(sum_sq);
  const float factor = is_v
      ? rsqrtf(__fadd_rn(__fdiv_rn(sum_sq, static_cast<float>(hd)), params.v_eps))
      : fminf(__fdiv_rn(params.qk_thresh, __fadd_rn(sqrtf(sum_sq), params.l2_eps)), 1.0f);

  const u64_t bs = static_cast<u64_t>(params.block_size);
  const u64_t block = static_cast<u64_t>(slot / static_cast<i64_t>(params.block_size));
  const u64_t page_token = static_cast<u64_t>(slot % static_cast<i64_t>(params.block_size));
  const u64_t block_head = block * static_cast<u64_t>(n_kv) + static_cast<u64_t>(h);

  if (params.kv_mode == 0u) {
    // INT8-KTM
    float out_regs[8];
    float local_max = 0.0f;
    for (u32_t r = 0u; r < reg_count; ++r) {
      const float val = ink_bf16_to_f32(ink_f32_to_bf16(__fmul_rn(conv_regs[r], factor)));
      out_regs[r] = val;
      local_max = fmaxf(local_max, fabsf(val));
    }
    const float maximum = ink_warp_max(local_max);
    const float q_scale = (maximum == 0.0f) ? 0.0f : __fdiv_rn(maximum, 127.0f);
    const float inv = (maximum == 0.0f) ? 0.0f : __fdiv_rn(127.0f, maximum);
    const u64_t scale_index = block_head * bs + page_token;
    if (is_v) {
      i8_t* v_dst = reinterpret_cast<i8_t*>(v_pool);
      if (lane == 0u) {
        v_scale[scale_index] = q_scale;
      }
      u32_t r = 0u;
      for (u32_t d = lane; d < hd; d += 32u) {
        const float vf = out_regs[r++];
        const i32_t qv = (maximum == 0.0f) ? 0 : ink_clamp_i8_q(vf * inv);
        v_dst[(block_head * static_cast<u64_t>(hd) + d) * bs + page_token] =
            static_cast<i8_t>(qv);
      }
    } else {
      i8_t* k_dst = reinterpret_cast<i8_t*>(k_pool);
      if (lane == 0u) {
        k_scale[scale_index] = q_scale;
      }
      u32_t r = 0u;
      for (u32_t d = lane; d < hd; d += 32u) {
        const float kf = out_regs[r++];
        const i32_t qk = (maximum == 0.0f) ? 0 : ink_clamp_i8_q(kf * inv);
        k_dst[scale_index * static_cast<u64_t>(hd) + d] = static_cast<i8_t>(qk);
      }
    }
  } else if (params.kv_mode == 1u) {
    // BF16 vLLM (x=8): K [nb, H_kv, hd/8, bs, 8], V [nb, H_kv, hd, bs]
    if (is_v) {
      u16_t* v_dst = reinterpret_cast<u16_t*>(v_pool);
      u32_t r = 0u;
      for (u32_t d = lane; d < hd; d += 32u) {
        v_dst[(block_head * static_cast<u64_t>(hd) + d) * bs + page_token] =
            ink_f32_to_bf16(__fmul_rn(conv_regs[r++], factor));
      }
    } else {
      u16_t* k_dst = reinterpret_cast<u16_t*>(k_pool);
      const u64_t chunks = static_cast<u64_t>(hd) >> 3u;
      u32_t r = 0u;
      for (u32_t d = lane; d < hd; d += 32u) {
        const u64_t x_idx = static_cast<u64_t>(d) >> 3u;
        const u64_t x_off = static_cast<u64_t>(d) & 7ull;
        const u64_t tgt =
            (block_head * chunks + x_idx) * bs * 8ull + page_token * 8ull + x_off;
        k_dst[tgt] = ink_f32_to_bf16(__fmul_rn(conv_regs[r++], factor));
      }
    }
  } else {
    // BF16 values_token_major: K & V both [nb, H_kv, bs, hd]
    u16_t* dst = reinterpret_cast<u16_t*>(is_v ? v_pool : k_pool);
    const u64_t row_base = (block_head * bs + page_token) * static_cast<u64_t>(hd);
    u32_t r = 0u;
    for (u32_t d = lane; d < hd; d += 32u) {
      dst[row_base + d] = ink_f32_to_bf16(__fmul_rn(conv_regs[r++], factor));
    }
  }
}

extern "C" __global__ void ink2_sconv_k4_kv_prep_paged_cuda(
    const u16_t* __restrict__ k_in,
    const u16_t* __restrict__ v_in,
    const u8_t* __restrict__ k_weight,
    const u8_t* __restrict__ v_weight,
    const u8_t* __restrict__ dyn_k,
    const u8_t* __restrict__ dyn_v,
    const i32_t* __restrict__ cu_seqlens,
    const u8_t* __restrict__ kh0,
    const u8_t* __restrict__ kh1,
    const u8_t* __restrict__ kh2,
    const u8_t* __restrict__ kh3,
    const u8_t* __restrict__ vh0,
    const u8_t* __restrict__ vh1,
    const u8_t* __restrict__ vh2,
    const u8_t* __restrict__ vh3,
    u16_t* __restrict__ k_hist_out,
    u16_t* __restrict__ v_hist_out,
    u8_t* __restrict__ k_pool,
    u8_t* __restrict__ v_pool,
    float* __restrict__ k_scale,
    float* __restrict__ v_scale,
    const i64_t* __restrict__ slot_mapping,
    const u32_t* __restrict__ tree_rows,
    Ink2SconvK4KvPrepPagedParams params) {
  ink2_sconv_k4_kv_prep_paged_device(
      k_in, v_in, k_weight, v_weight, dyn_k, dyn_v, cu_seqlens,
      kh0, kh1, kh2, kh3, vh0, vh1, vh2, vh3,
      k_hist_out, v_hist_out, k_pool, v_pool, k_scale, v_scale,
      slot_mapping, tree_rows, params, blockIdx.y, blockIdx.x, threadIdx.x);
}

extern "C" __global__ void ink2_qr_clip_sconv_k4_kv_prep_paged_cuda(
    const u8_t* __restrict__ q_in_raw,
    const u8_t* __restrict__ r_in_raw,
    const u8_t* __restrict__ q_clip_raw,
    const u8_t* __restrict__ rel_clip_raw,
    const u8_t* __restrict__ tau_raw,
    void* __restrict__ q_out,
    float* __restrict__ r_out,
    const u16_t* __restrict__ k_in,
    const u16_t* __restrict__ v_in,
    const u8_t* __restrict__ k_weight,
    const u8_t* __restrict__ v_weight,
    const u8_t* __restrict__ dyn_k,
    const u8_t* __restrict__ dyn_v,
    const i32_t* __restrict__ cu_seqlens,
    const u8_t* __restrict__ kh0,
    const u8_t* __restrict__ kh1,
    const u8_t* __restrict__ kh2,
    const u8_t* __restrict__ kh3,
    const u8_t* __restrict__ vh0,
    const u8_t* __restrict__ vh1,
    const u8_t* __restrict__ vh2,
    const u8_t* __restrict__ vh3,
    u16_t* __restrict__ k_hist_out,
    u16_t* __restrict__ v_hist_out,
    u8_t* __restrict__ k_pool,
    u8_t* __restrict__ v_pool,
    float* __restrict__ k_scale,
    float* __restrict__ v_scale,
    const i64_t* __restrict__ slot_mapping,
    const u32_t* __restrict__ tree_rows,
    Ink2QrClipSconvK4KvPrepPagedParams params) {
  if (blockIdx.y < params.qr.num_heads) {
    ink2_qr_clip_device<false>(
        q_in_raw, r_in_raw, q_clip_raw, rel_clip_raw, tau_raw,
        q_out, r_out, params.qr, blockIdx.y, blockIdx.x, threadIdx.x);
  } else {
    ink2_sconv_k4_kv_prep_paged_device(
        k_in, v_in, k_weight, v_weight, dyn_k, dyn_v, cu_seqlens,
        kh0, kh1, kh2, kh3, vh0, vh1, vh2, vh3,
        k_hist_out, v_hist_out, k_pool, v_pool, k_scale, v_scale,
        slot_mapping, tree_rows, params.kv,
        blockIdx.y - params.qr.num_heads, blockIdx.x, threadIdx.x);
  }
}

// ============================================================================
// 11. ink2_paged_kv_path_commit_cuda (sequential race-free slot compaction)
// Grid: dim3(num_kv_heads, 1, 1), Block: dim3(128, 1, 1)
// ============================================================================
)cuda"
R"cuda(
struct Ink2PagedKvPathCommitParams {
  u32_t num_copies;
  u32_t num_kv_heads;
  u32_t head_dim;
  u32_t block_size;
  u32_t kv_mode;
  u32_t _pad0;
  u64_t total_slots;
};

extern "C" __global__ void ink2_paged_kv_path_commit_cuda(
    u8_t* __restrict__ k_pool,
    u8_t* __restrict__ v_pool,
    float* __restrict__ k_scale,
    float* __restrict__ v_scale,
    const i64_t* __restrict__ src_slots,
    const i64_t* __restrict__ dst_slots,
    Ink2PagedKvPathCommitParams params) {
  const u32_t h = blockIdx.x;
  const u32_t tid = threadIdx.x;
  const u32_t tpg = blockDim.x;
  const u32_t n_kv = params.num_kv_heads;
  if (h >= n_kv) {
    return;
  }
  const u64_t hd = static_cast<u64_t>(params.head_dim);
  const u64_t bs = static_cast<u64_t>(params.block_size);
  const i64_t bs_i64 = static_cast<i64_t>(params.block_size);
  const i64_t total_slots = static_cast<i64_t>(params.total_slots);

  // Atomic pre-loop bounds guard: refuse partial mutation if any slot is OOB.
  for (u32_t i = 0u; i < params.num_copies; ++i) {
    const i64_t s_slot = src_slots[i];
    const i64_t d_slot = dst_slots[i];
    if (s_slot < 0 || d_slot < 0 || s_slot >= total_slots || d_slot >= total_slots) {
      return;
    }
  }

  for (u32_t i = 0u; i < params.num_copies; ++i) {
    const i64_t s_slot = src_slots[i];
    const i64_t d_slot = dst_slots[i];
    if (s_slot == d_slot) {
      continue;
    }
    const u64_t s_bh = static_cast<u64_t>(s_slot / bs_i64) * n_kv + h;
    const u64_t s_tok = static_cast<u64_t>(s_slot % bs_i64);
    const u64_t d_bh = static_cast<u64_t>(d_slot / bs_i64) * n_kv + h;
    const u64_t d_tok = static_cast<u64_t>(d_slot % bs_i64);

    if (params.kv_mode == 0u) {
      i8_t* k_buf = reinterpret_cast<i8_t*>(k_pool);
      i8_t* v_buf = reinterpret_cast<i8_t*>(v_pool);
      const u64_t s_sc = s_bh * bs + s_tok;
      const u64_t d_sc = d_bh * bs + d_tok;
      if (tid == 0u) {
        k_scale[d_sc] = k_scale[s_sc];
        v_scale[d_sc] = v_scale[s_sc];
      }
      for (u32_t d = tid; d < params.head_dim; d += tpg) {
        k_buf[d_sc * hd + d] = k_buf[s_sc * hd + d];
        v_buf[(d_bh * hd + d) * bs + d_tok] = v_buf[(s_bh * hd + d) * bs + s_tok];
      }
    } else if (params.kv_mode == 1u) {
      u16_t* k_buf = reinterpret_cast<u16_t*>(k_pool);
      u16_t* v_buf = reinterpret_cast<u16_t*>(v_pool);
      const u64_t chunks = hd >> 3u;
      for (u32_t d = tid; d < params.head_dim; d += tpg) {
        const u64_t x_idx = static_cast<u64_t>(d) >> 3u;
        const u64_t x_off = static_cast<u64_t>(d) & 7ull;
        const u64_t s_k = (s_bh * chunks + x_idx) * bs * 8ull + s_tok * 8ull + x_off;
        const u64_t d_k = (d_bh * chunks + x_idx) * bs * 8ull + d_tok * 8ull + x_off;
        k_buf[d_k] = k_buf[s_k];
        v_buf[(d_bh * hd + d) * bs + d_tok] = v_buf[(s_bh * hd + d) * bs + s_tok];
      }
    } else {
      u16_t* k_buf = reinterpret_cast<u16_t*>(k_pool);
      u16_t* v_buf = reinterpret_cast<u16_t*>(v_pool);
      const u64_t s_base = (s_bh * bs + s_tok) * hd;
      const u64_t d_base = (d_bh * bs + d_tok) * hd;
      for (u32_t d = tid; d < params.head_dim; d += tpg) {
        k_buf[d_base + d] = k_buf[s_base + d];
        v_buf[d_base + d] = v_buf[s_base + d];
      }
    }
    __syncthreads();
  }
}
)cuda"
R"cuda(
// ============================================================================
// 12. ink2_block_attn_res_cuda (1..=8 sources, 1..=4 queries, optional addend & norm)
// Grid: dim3(rows, 1, 1), Block: dim3(256, 1, 1)
// ============================================================================
struct Ink2BlockAttnResParams {
  u32_t rows;
  u32_t dim;
  u32_t num_sources;
  u32_t num_queries;
  float attn_res_eps;
  float norm_eps;
  u32_t src_f32_mask;
  u32_t flags;
  u32_t src_strides[8];
  u32_t addend_stride;
  u32_t _pad0;
  u32_t _pad1;
  u32_t _pad2;
};

__device__ __forceinline__ const u8_t* ink_pick_src8(
    u32_t k,
    const u8_t* s0, const u8_t* s1, const u8_t* s2, const u8_t* s3,
    const u8_t* s4, const u8_t* s5, const u8_t* s6, const u8_t* s7) {
  switch (k) {
    case 0u: return s0;
    case 1u: return s1;
    case 2u: return s2;
    case 3u: return s3;
    case 4u: return s4;
    case 5u: return s5;
    case 6u: return s6;
    default: return s7;
  }
}

__device__ __forceinline__ float ink_bar_read_src(
    const u8_t* s0, const u8_t* s1, const u8_t* s2, const u8_t* s3,
    const u8_t* s4, const u8_t* s5, const u8_t* s6, const u8_t* s7,
    const u8_t* addend,
    const Ink2BlockAttnResParams& params,
    u32_t k, u32_t row, u32_t col) {
  const u8_t* p = ink_pick_src8(k, s0, s1, s2, s3, s4, s5, s6, s7);
  const u32_t is_f32 = (params.src_f32_mask >> k) & 1u;
  float v = ink_read_f32(p, static_cast<u64_t>(row) * params.src_strides[k] + col, is_f32);
  if (k == params.num_sources - 1u && ((params.flags & 1u) != 0u)) {
    const u32_t add_f32 = (params.flags >> 1u) & 1u;
    v = __fadd_rn(
        v, ink_read_f32(addend, static_cast<u64_t>(row) * params.addend_stride + col, add_f32));
  }
  return v;
}

__device__ __forceinline__ float4 ink_bar_read_src4(
    const u8_t* s0, const u8_t* s1, const u8_t* s2, const u8_t* s3,
    const u8_t* s4, const u8_t* s5, const u8_t* s6, const u8_t* s7,
    const u8_t* addend,
    const Ink2BlockAttnResParams& params,
    u32_t k, u32_t row, u32_t col4) {
  const u8_t* p = ink_pick_src8(k, s0, s1, s2, s3, s4, s5, s6, s7);
  const u32_t is_f32 = (params.src_f32_mask >> k) & 1u;
  float4 v = ink_read_f4(
      p, (static_cast<u64_t>(row) * params.src_strides[k] >> 2u) + col4, is_f32);
  if (k == params.num_sources - 1u && ((params.flags & 1u) != 0u)) {
    const u32_t add_f32 = (params.flags >> 1u) & 1u;
    const float4 a = ink_read_f4(
        addend, (static_cast<u64_t>(row) * params.addend_stride >> 2u) + col4, add_f32);
    v.x = __fadd_rn(v.x, a.x);
    v.y = __fadd_rn(v.y, a.y);
    v.z = __fadd_rn(v.z, a.z);
    v.w = __fadd_rn(v.w, a.w);
  }
  return v;
}

template <bool OutF32>
__global__ void ink2_block_attn_res_cuda(
    const u8_t* __restrict__ s0,
    const u8_t* __restrict__ s1,
    const u8_t* __restrict__ s2,
    const u8_t* __restrict__ s3,
    const u8_t* __restrict__ s4,
    const u8_t* __restrict__ s5,
    const u8_t* __restrict__ s6,
    const u8_t* __restrict__ s7,
    const u8_t* __restrict__ addend,
    const float* __restrict__ queries,
    const u8_t* __restrict__ norm_weight,
    void* __restrict__ out,
    Ink2BlockAttnResParams params) {
  constexpr u32_t kThreads = 256u;
  constexpr u32_t kMaxRegs = 10u;
  constexpr u32_t kMaxVec4Regs = 3u;
  __shared__ float tg_reduce[320];
  __shared__ float tg_inv_rms[8];
  __shared__ float tg_probs[32];

  const u32_t row = blockIdx.x;
  if (row >= params.rows) {
    return;
  }
  const u32_t tid = threadIdx.x;
  const u32_t lane = tid & 31u;
  const u32_t warp = tid >> 5u;

  const u32_t D = params.dim;
  const u32_t K = params.num_sources;
  const u32_t Q = params.num_queries;
  const bool has_norm = ((params.flags >> 2u) & 1u) != 0u;
  const u32_t weight_f32 = (params.flags >> 3u) & 1u;
  const bool weight_bcast = ((params.flags >> 4u) & 1u) != 0u;
  const bool vec4_ok = ((params.flags >> 5u) & 1u) != 0u;

  float sum_sq[8];
  float raw_dot[4][8];
  for (u32_t k = 0u; k < K; ++k) {
    sum_sq[k] = 0.0f;
    for (u32_t q = 0u; q < Q; ++q) {
      raw_dot[q][k] = 0.0f;
    }
  }

  if (vec4_ok) {
    const u32_t D4 = D >> 2u;
    const float4* q4 = reinterpret_cast<const float4*>(queries);
    const bool cache_srcs = (K <= 2u) && (D4 <= kThreads * kMaxVec4Regs);
    float4 src_cache[2][kMaxVec4Regs];

    u32_t reg_i = 0u;
    for (u32_t i4 = tid; i4 < D4; i4 += kThreads) {
      float4 qv[4];
      if (K > 1u) {
        for (u32_t q = 0u; q < Q; ++q) {
          qv[q] = q4[static_cast<u64_t>(q) * D4 + i4];
        }
      }
      for (u32_t k = 0u; k < K; ++k) {
        const float4 v = ink_bar_read_src4(
            s0, s1, s2, s3, s4, s5, s6, s7, addend, params, k, row, i4);
        if (cache_srcs) {
          src_cache[k][reg_i] = v;
        }
        const float sq01 = __fadd_rn(__fmul_rn(v.x, v.x), __fmul_rn(v.y, v.y));
        const float sq23 = __fadd_rn(__fmul_rn(v.z, v.z), __fmul_rn(v.w, v.w));
        sum_sq[k] = __fadd_rn(sum_sq[k], __fadd_rn(sq01, sq23));
        if (K > 1u) {
          for (u32_t q = 0u; q < Q; ++q) {
            const float d01 = __fadd_rn(__fmul_rn(qv[q].x, v.x), __fmul_rn(qv[q].y, v.y));
            const float d23 = __fadd_rn(__fmul_rn(qv[q].z, v.z), __fmul_rn(qv[q].w, v.w));
            raw_dot[q][k] = __fadd_rn(raw_dot[q][k], __fadd_rn(d01, d23));
          }
        }
      }
      ++reg_i;
    }

    for (u32_t k = 0u; k < K; ++k) {
      const float s = ink_warp_sum(sum_sq[k]);
      if (lane == 0u) tg_reduce[k * 8u + warp] = s;
    }
    if (K > 1u) {
      for (u32_t q = 0u; q < Q; ++q) {
        for (u32_t k = 0u; k < K; ++k) {
          const float d = ink_warp_sum(raw_dot[q][k]);
          if (lane == 0u) tg_reduce[(8u + q * 8u + k) * 8u + warp] = d;
        }
      }
    }
    __syncthreads();

    if (tid < K) {
      float s = 0.0f;
      for (u32_t w = 0u; w < 8u; ++w) s = __fadd_rn(s, tg_reduce[tid * 8u + w]);
      tg_inv_rms[tid] = rsqrtf(
          __fadd_rn(__fdiv_rn(s, static_cast<float>(D)), params.attn_res_eps));
    }
    __syncthreads();

    if (tid < Q) {
      const u32_t q = tid;
      if (K == 1u) {
        tg_probs[q * 8u + 0u] = 1.0f;
      } else {
        float scores[8];
        float max_s = ink_neg_inf();
        for (u32_t k = 0u; k < K; ++k) {
          float d = 0.0f;
          for (u32_t w = 0u; w < 8u; ++w) {
            d = __fadd_rn(d, tg_reduce[(8u + q * 8u + k) * 8u + w]);
          }
          scores[k] = __fmul_rn(d, tg_inv_rms[k]);
          max_s = fmaxf(max_s, scores[k]);
        }
        float denom = 0.0f;
        for (u32_t k = 0u; k < K; ++k) {
          scores[k] = expf(__fsub_rn(scores[k], max_s));
          denom = __fadd_rn(denom, scores[k]);
        }
        const float inv_denom = __fdiv_rn(1.0f, denom);
        for (u32_t k = 0u; k < K; ++k) {
          tg_probs[q * 8u + k] = __fmul_rn(scores[k], inv_denom);
        }
      }
    }
    __syncthreads();

    float inv_rms[8];
    float probs[4][8];
    for (u32_t k = 0u; k < K; ++k) {
      inv_rms[k] = tg_inv_rms[k];
      for (u32_t q = 0u; q < Q; ++q) probs[q][k] = tg_probs[q * 8u + k];
    }

    if (!has_norm) {
      reg_i = 0u;
      for (u32_t i4 = tid; i4 < D4; i4 += kThreads) {
        float4 mix[4];
        for (u32_t q = 0u; q < Q; ++q) mix[q] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (u32_t k = 0u; k < K; ++k) {
          const float4 raw_v = cache_srcs
              ? src_cache[k][reg_i]
              : ink_bar_read_src4(s0, s1, s2, s3, s4, s5, s6, s7, addend, params, k, row, i4);
          const float ir = inv_rms[k];
          const float4 vk = make_float4(
              __fmul_rn(raw_v.x, ir), __fmul_rn(raw_v.y, ir),
              __fmul_rn(raw_v.z, ir), __fmul_rn(raw_v.w, ir));
          for (u32_t q = 0u; q < Q; ++q) {
            const float pr = probs[q][k];
            mix[q].x = __fadd_rn(mix[q].x, __fmul_rn(pr, vk.x));
            mix[q].y = __fadd_rn(mix[q].y, __fmul_rn(pr, vk.y));
            mix[q].z = __fadd_rn(mix[q].z, __fmul_rn(pr, vk.z));
            mix[q].w = __fadd_rn(mix[q].w, __fmul_rn(pr, vk.w));
          }
        }
        for (u32_t q = 0u; q < Q; ++q) {
          const u64_t out_idx4 =
              (static_cast<u64_t>(q) * params.rows + row) * D4 + i4;
          ink_store_vec4<OutF32>(out, out_idx4, mix[q]);
        }
        ++reg_i;
      }
      return;
    }

    const bool fits_regs = (D4 <= kThreads * kMaxVec4Regs);
    float4 mix_regs[4][kMaxVec4Regs];
    float mix_sq[4];
    for (u32_t q = 0u; q < Q; ++q) mix_sq[q] = 0.0f;

    reg_i = 0u;
    for (u32_t i4 = tid; i4 < D4; i4 += kThreads) {
      float4 mix[4];
      for (u32_t q = 0u; q < Q; ++q) mix[q] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      for (u32_t k = 0u; k < K; ++k) {
        const float4 raw_v = cache_srcs
            ? src_cache[k][reg_i]
            : ink_bar_read_src4(s0, s1, s2, s3, s4, s5, s6, s7, addend, params, k, row, i4);
        const float ir = inv_rms[k];
        const float4 vk = make_float4(
            __fmul_rn(raw_v.x, ir), __fmul_rn(raw_v.y, ir),
            __fmul_rn(raw_v.z, ir), __fmul_rn(raw_v.w, ir));
        for (u32_t q = 0u; q < Q; ++q) {
          const float pr = probs[q][k];
          mix[q].x = __fadd_rn(mix[q].x, __fmul_rn(pr, vk.x));
          mix[q].y = __fadd_rn(mix[q].y, __fmul_rn(pr, vk.y));
          mix[q].z = __fadd_rn(mix[q].z, __fmul_rn(pr, vk.z));
          mix[q].w = __fadd_rn(mix[q].w, __fmul_rn(pr, vk.w));
        }
      }
      for (u32_t q = 0u; q < Q; ++q) {
        if (fits_regs) mix_regs[q][reg_i] = mix[q];
        const float4 m = mix[q];
        const float sq01 = __fadd_rn(__fmul_rn(m.x, m.x), __fmul_rn(m.y, m.y));
        const float sq23 = __fadd_rn(__fmul_rn(m.z, m.z), __fmul_rn(m.w, m.w));
        mix_sq[q] = __fadd_rn(mix_sq[q], __fadd_rn(sq01, sq23));
      }
      ++reg_i;
    }

    for (u32_t q = 0u; q < Q; ++q) {
      const float ms = ink_warp_sum(mix_sq[q]);
      if (lane == 0u) tg_reduce[q * 8u + warp] = ms;
    }
    __syncthreads();
    if (tid < Q) {
      float ms = 0.0f;
      for (u32_t w = 0u; w < 8u; ++w) ms = __fadd_rn(ms, tg_reduce[tid * 8u + w]);
      tg_inv_rms[tid] = rsqrtf(
          __fadd_rn(__fdiv_rn(ms, static_cast<float>(D)), params.norm_eps));
    }
    __syncthreads();

    float mix_inv_rms[4];
    for (u32_t q = 0u; q < Q; ++q) mix_inv_rms[q] = tg_inv_rms[q];

    reg_i = 0u;
    for (u32_t i4 = tid; i4 < D4; i4 += kThreads) {
      for (u32_t q = 0u; q < Q; ++q) {
        float4 mv;
        if (fits_regs) {
          mv = mix_regs[q][reg_i];
        } else {
          mv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
          for (u32_t k = 0u; k < K; ++k) {
            const float4 raw_v = ink_bar_read_src4(
                s0, s1, s2, s3, s4, s5, s6, s7, addend, params, k, row, i4);
            const float ir = inv_rms[k];
            const float pr = probs[q][k];
            mv.x = __fadd_rn(mv.x, __fmul_rn(pr, __fmul_rn(raw_v.x, ir)));
            mv.y = __fadd_rn(mv.y, __fmul_rn(pr, __fmul_rn(raw_v.y, ir)));
            mv.z = __fadd_rn(mv.z, __fmul_rn(pr, __fmul_rn(raw_v.z, ir)));
            mv.w = __fadd_rn(mv.w, __fmul_rn(pr, __fmul_rn(raw_v.w, ir)));
          }
        }
        const u64_t w_idx4 = (weight_bcast ? 0ull : static_cast<u64_t>(q) * D4) + i4;
        const float4 w = ink_read_f4(norm_weight, w_idx4, weight_f32);
        const float mir = mix_inv_rms[q];
        const float4 y = make_float4(
            __fmul_rn(__fmul_rn(mv.x, mir), w.x),
            __fmul_rn(__fmul_rn(mv.y, mir), w.y),
            __fmul_rn(__fmul_rn(mv.z, mir), w.z),
            __fmul_rn(__fmul_rn(mv.w, mir), w.w));
        const u64_t out_idx4 =
            (static_cast<u64_t>(q) * params.rows + row) * D4 + i4;
        ink_store_vec4<OutF32>(out, out_idx4, y);
      }
      ++reg_i;
    }
    return;
  }

  // Scalar path (arbitrary dim / unaligned / non-multiple-of-4 strides)
)cuda"
R"cuda(
  for (u32_t i = tid; i < D; i += kThreads) {
    float qv[4];
    if (K > 1u) {
      for (u32_t q = 0u; q < Q; ++q) qv[q] = queries[static_cast<u64_t>(q) * D + i];
    }
    for (u32_t k = 0u; k < K; ++k) {
      const float v = ink_bar_read_src(
          s0, s1, s2, s3, s4, s5, s6, s7, addend, params, k, row, i);
      sum_sq[k] = __fadd_rn(sum_sq[k], __fmul_rn(v, v));
      if (K > 1u) {
        for (u32_t q = 0u; q < Q; ++q) {
          raw_dot[q][k] = __fadd_rn(raw_dot[q][k], __fmul_rn(qv[q], v));
        }
      }
    }
  }

  for (u32_t k = 0u; k < K; ++k) {
    const float s = ink_warp_sum(sum_sq[k]);
    if (lane == 0u) tg_reduce[k * 8u + warp] = s;
  }
  if (K > 1u) {
    for (u32_t q = 0u; q < Q; ++q) {
      for (u32_t k = 0u; k < K; ++k) {
        const float d = ink_warp_sum(raw_dot[q][k]);
        if (lane == 0u) tg_reduce[(8u + q * 8u + k) * 8u + warp] = d;
      }
    }
  }
  __syncthreads();

  if (tid < K) {
    float s = 0.0f;
    for (u32_t w = 0u; w < 8u; ++w) s = __fadd_rn(s, tg_reduce[tid * 8u + w]);
    tg_inv_rms[tid] = rsqrtf(
        __fadd_rn(__fdiv_rn(s, static_cast<float>(D)), params.attn_res_eps));
  }
  __syncthreads();

  if (tid < Q) {
    const u32_t q = tid;
    if (K == 1u) {
      tg_probs[q * 8u + 0u] = 1.0f;
    } else {
      float scores[8];
      float max_s = ink_neg_inf();
      for (u32_t k = 0u; k < K; ++k) {
        float d = 0.0f;
        for (u32_t w = 0u; w < 8u; ++w) {
          d = __fadd_rn(d, tg_reduce[(8u + q * 8u + k) * 8u + w]);
        }
        scores[k] = __fmul_rn(d, tg_inv_rms[k]);
        max_s = fmaxf(max_s, scores[k]);
      }
      float denom = 0.0f;
      for (u32_t k = 0u; k < K; ++k) {
        scores[k] = expf(__fsub_rn(scores[k], max_s));
        denom = __fadd_rn(denom, scores[k]);
      }
      const float inv_denom = __fdiv_rn(1.0f, denom);
      for (u32_t k = 0u; k < K; ++k) {
        tg_probs[q * 8u + k] = __fmul_rn(scores[k], inv_denom);
      }
    }
  }
  __syncthreads();

  float inv_rms[8];
  float probs[4][8];
  for (u32_t k = 0u; k < K; ++k) {
    inv_rms[k] = tg_inv_rms[k];
    for (u32_t q = 0u; q < Q; ++q) probs[q][k] = tg_probs[q * 8u + k];
  }

  if (!has_norm) {
    for (u32_t i = tid; i < D; i += kThreads) {
      float mix[4];
      for (u32_t q = 0u; q < Q; ++q) mix[q] = 0.0f;
      for (u32_t k = 0u; k < K; ++k) {
        const float vk = __fmul_rn(
            ink_bar_read_src(s0, s1, s2, s3, s4, s5, s6, s7, addend, params, k, row, i),
            inv_rms[k]);
        for (u32_t q = 0u; q < Q; ++q) {
          mix[q] = __fadd_rn(mix[q], __fmul_rn(probs[q][k], vk));
        }
      }
      for (u32_t q = 0u; q < Q; ++q) {
        const u64_t out_idx =
            (static_cast<u64_t>(q) * params.rows + row) * D + i;
        ink_store_elem<OutF32>(out, out_idx, mix[q]);
      }
    }
    return;
  }

  const bool fits_regs = (D <= kThreads * kMaxRegs);
  float mix_regs[4][kMaxRegs];
  float mix_sq[4];
  for (u32_t q = 0u; q < Q; ++q) mix_sq[q] = 0.0f;

  u32_t reg_i = 0u;
  for (u32_t i = tid; i < D; i += kThreads) {
    float mix[4];
    for (u32_t q = 0u; q < Q; ++q) mix[q] = 0.0f;
    for (u32_t k = 0u; k < K; ++k) {
      const float vk = __fmul_rn(
          ink_bar_read_src(s0, s1, s2, s3, s4, s5, s6, s7, addend, params, k, row, i),
          inv_rms[k]);
      for (u32_t q = 0u; q < Q; ++q) {
        mix[q] = __fadd_rn(mix[q], __fmul_rn(probs[q][k], vk));
      }
    }
    for (u32_t q = 0u; q < Q; ++q) {
      if (fits_regs) mix_regs[q][reg_i] = mix[q];
      mix_sq[q] = __fadd_rn(mix_sq[q], __fmul_rn(mix[q], mix[q]));
    }
    ++reg_i;
  }

  for (u32_t q = 0u; q < Q; ++q) {
    const float ms = ink_warp_sum(mix_sq[q]);
    if (lane == 0u) tg_reduce[q * 8u + warp] = ms;
  }
  __syncthreads();
  if (tid < Q) {
    float ms = 0.0f;
    for (u32_t w = 0u; w < 8u; ++w) ms = __fadd_rn(ms, tg_reduce[tid * 8u + w]);
    tg_inv_rms[tid] = rsqrtf(
        __fadd_rn(__fdiv_rn(ms, static_cast<float>(D)), params.norm_eps));
  }
  __syncthreads();

  float mix_inv_rms[4];
  for (u32_t q = 0u; q < Q; ++q) mix_inv_rms[q] = tg_inv_rms[q];

  reg_i = 0u;
  for (u32_t i = tid; i < D; i += kThreads) {
    for (u32_t q = 0u; q < Q; ++q) {
      float mv;
      if (fits_regs) {
        mv = mix_regs[q][reg_i];
      } else {
        mv = 0.0f;
        for (u32_t k = 0u; k < K; ++k) {
          const float vk = __fmul_rn(
              ink_bar_read_src(s0, s1, s2, s3, s4, s5, s6, s7, addend, params, k, row, i),
              inv_rms[k]);
          mv = __fadd_rn(mv, __fmul_rn(probs[q][k], vk));
        }
      }
      const u64_t w_idx = (weight_bcast ? 0ull : static_cast<u64_t>(q) * D) + i;
      const float w = ink_read_f32(norm_weight, w_idx, weight_f32);
      const u64_t out_idx =
          (static_cast<u64_t>(q) * params.rows + row) * D + i;
      ink_store_elem<OutF32>(out, out_idx, __fmul_rn(__fmul_rn(mv, mix_inv_rms[q]), w));
    }
    ++reg_i;
  }
}
)cuda"
R"cuda(
// ============================================================================
// 13 & 14. ink2_lm_head_softcap_cuda (+ 2-stage GPU argmax)
// ============================================================================
struct Ink2LmHeadSoftcapParams {
  u32_t rows;
  u32_t out_cols;
  u32_t logits_stride;
  u32_t bias_stride;
  float softcap;
  u32_t num_splits;
  u32_t flags;
  u32_t _pad;
};

__device__ __forceinline__ float ink_eval_logit(
    const u8_t* logits_raw,
    const u8_t* bias_raw,
    const Ink2LmHeadSoftcapParams& params,
    u32_t row,
    u32_t col) {
  const u32_t logits_f32 = (params.flags >> 0u) & 1u;
  const bool has_bias = ((params.flags >> 1u) & 1u) != 0u;
  const u32_t bias_f32 = (params.flags >> 2u) & 1u;
  const bool bias_round_bf16 = ((params.flags >> 3u) & 1u) != 0u;

  float v = ink_read_f32(
      logits_raw, static_cast<u64_t>(row) * params.logits_stride + col, logits_f32);
  if (has_bias) {
    const u64_t b_idx = static_cast<u64_t>(row) * params.bias_stride + col;
    v = __fadd_rn(v, ink_read_f32(bias_raw, b_idx, bias_f32));
    if (bias_round_bf16) {
      v = ink_bf16_to_f32(ink_f32_to_bf16(v));
    }
  }
  return ink_softcap(v, params.softcap);
}

// Grid: dim3(rows, (out_cols + 255) / 256, 1), Block: dim3(256, 1, 1)
extern "C" __global__ void ink2_lm_head_softcap_cuda(
    const u8_t* __restrict__ logits_raw,
    const u8_t* __restrict__ bias_raw,
    float* __restrict__ out,
    Ink2LmHeadSoftcapParams params) {
  const u32_t row = blockIdx.x;
  const u32_t col = blockIdx.y * blockDim.x + threadIdx.x;
  if (row >= params.rows || col >= params.out_cols) {
    return;
  }
  out[static_cast<u64_t>(row) * params.out_cols + col] =
      ink_eval_logit(logits_raw, bias_raw, params, row, col);
}

// Grid: dim3(rows, num_splits, 1), Block: dim3(256, 1, 1)
extern "C" __global__ void ink2_lm_head_softcap_argmax_stage1_cuda(
    const u8_t* __restrict__ logits_raw,
    const u8_t* __restrict__ bias_raw,
    float* __restrict__ partial_vals,
    i32_t* __restrict__ partial_idxs,
    Ink2LmHeadSoftcapParams params) {
  __shared__ float tg_v[8];
  __shared__ i32_t tg_i[8];

  const u32_t row = blockIdx.x;
  const u32_t split = blockIdx.y;
  if (row >= params.rows || split >= params.num_splits) {
    return;
  }
  const u32_t tid = threadIdx.x;
  const u32_t lane = tid & 31u;
  const u32_t warp = tid >> 5u;

  const u32_t cols = params.out_cols;
  const u32_t chunk = (cols + params.num_splits - 1u) / params.num_splits;
  const u32_t start = split * chunk;
  const u32_t end = (start + chunk < cols) ? (start + chunk) : cols;

  float best_v = ink_neg_inf();
  i32_t best_i = -1;
  for (u32_t col = start + tid; col < end; col += 256u) {
    const float v = ink_eval_logit(logits_raw, bias_raw, params, row, col);
    const i32_t ci = static_cast<i32_t>(col);
    if (best_i < 0 || v > best_v || (v == best_v && ci < best_i)) {
      best_v = v;
      best_i = ci;
    }
  }

  for (u32_t mask = 16u; mask > 0u; mask >>= 1u) {
    const float ov = __shfl_xor_sync(0xffffffffu, best_v, mask);
    const i32_t oi = __shfl_xor_sync(0xffffffffu, best_i, mask);
    if (oi >= 0 && (best_i < 0 || ov > best_v || (ov == best_v && oi < best_i))) {
      best_v = ov;
      best_i = oi;
    }
  }

  if (lane == 0u) {
    tg_v[warp] = best_v;
    tg_i[warp] = best_i;
  }
  __syncthreads();

  if (warp == 0u) {
    float v = (lane < 8u) ? tg_v[lane] : ink_neg_inf();
    i32_t i = (lane < 8u) ? tg_i[lane] : -1;
    for (u32_t mask = 4u; mask > 0u; mask >>= 1u) {
      const float ov = __shfl_xor_sync(0xffffffffu, v, mask);
      const i32_t oi = __shfl_xor_sync(0xffffffffu, i, mask);
      if (oi >= 0 && (i < 0 || ov > v || (ov == v && oi < i))) {
        v = ov;
        i = oi;
      }
    }
    if (lane == 0u) {
      const u64_t out_slot = static_cast<u64_t>(row) * params.num_splits + split;
      partial_vals[out_slot] = v;
      partial_idxs[out_slot] = i;
    }
  }
}

// Grid: dim3(rows, 1, 1), Block: dim3(64, 1, 1)
extern "C" __global__ void ink2_lm_head_softcap_argmax_stage2_cuda(
    const float* __restrict__ partial_vals,
    const i32_t* __restrict__ partial_idxs,
    i32_t* __restrict__ out_ids,
    Ink2LmHeadSoftcapParams params) {
  __shared__ float tg_v[2];
  __shared__ i32_t tg_i[2];

  const u32_t row = blockIdx.x;
  if (row >= params.rows) {
    return;
  }
  const u32_t tid = threadIdx.x;
  const u32_t lane = tid & 31u;
  const u32_t warp = tid >> 5u;

  const u64_t base = static_cast<u64_t>(row) * params.num_splits;
  float best_v = ink_neg_inf();
  i32_t best_i = -1;
  for (u32_t s = tid; s < params.num_splits; s += 64u) {
    const float v = partial_vals[base + s];
    const i32_t i = partial_idxs[base + s];
    if (i >= 0 && (best_i < 0 || v > best_v || (v == best_v && i < best_i))) {
      best_v = v;
      best_i = i;
    }
  }

  for (u32_t mask = 16u; mask > 0u; mask >>= 1u) {
    const float ov = __shfl_xor_sync(0xffffffffu, best_v, mask);
    const i32_t oi = __shfl_xor_sync(0xffffffffu, best_i, mask);
    if (oi >= 0 && (best_i < 0 || ov > best_v || (ov == best_v && oi < best_i))) {
      best_v = ov;
      best_i = oi;
    }
  }

  if (lane == 0u) {
    tg_v[warp] = best_v;
    tg_i[warp] = best_i;
  }
  __syncthreads();

  if (tid == 0u) {
    float v = tg_v[0];
    i32_t i = tg_i[0];
    const float ov = tg_v[1];
    const i32_t oi = tg_i[1];
    if (oi >= 0 && (i < 0 || ov > v || (ov == v && oi < i))) {
      v = ov;
      i = oi;
    }
    out_ids[row] = i;
  }
}
)cuda"
