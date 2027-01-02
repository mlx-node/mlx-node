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

__device__ __forceinline__ void ink_unpack_bf16x8(
    uint4 raw, float4& lo, float4& hi) {
  lo = make_float4(
      ink_bf16_to_f32(static_cast<u16_t>(raw.x & 0xffffu)),
      ink_bf16_to_f32(static_cast<u16_t>(raw.x >> 16)),
      ink_bf16_to_f32(static_cast<u16_t>(raw.y & 0xffffu)),
      ink_bf16_to_f32(static_cast<u16_t>(raw.y >> 16)));
  hi = make_float4(
      ink_bf16_to_f32(static_cast<u16_t>(raw.z & 0xffffu)),
      ink_bf16_to_f32(static_cast<u16_t>(raw.z >> 16)),
      ink_bf16_to_f32(static_cast<u16_t>(raw.w & 0xffffu)),
      ink_bf16_to_f32(static_cast<u16_t>(raw.w >> 16)));
}

__device__ __forceinline__ void ink_read_f8(
    const u8_t* ptr, u64_t idx8, u32_t is_f32, float4& lo, float4& hi) {
  if (is_f32 != 0u) {
    const float4* f4 = reinterpret_cast<const float4*>(ptr);
    lo = f4[idx8 * 2ull];
    hi = f4[idx8 * 2ull + 1ull];
  } else {
    const uint4 raw = reinterpret_cast<const uint4*>(ptr)[idx8];
    ink_unpack_bf16x8(raw, lo, hi);
  }
}

template <bool OutF32>
__device__ __forceinline__ void ink_store_vec8(
    void* out, u64_t idx8, float4 lo, float4 hi) {
  if constexpr (OutF32) {
    float4* f4 = reinterpret_cast<float4*>(out);
    f4[idx8 * 2ull] = lo;
    f4[idx8 * 2ull + 1ull] = hi;
  } else {
    uint4 packed;
    packed.x = static_cast<u32_t>(ink_f32_to_bf16(lo.x)) |
               (static_cast<u32_t>(ink_f32_to_bf16(lo.y)) << 16);
    packed.y = static_cast<u32_t>(ink_f32_to_bf16(lo.z)) |
               (static_cast<u32_t>(ink_f32_to_bf16(lo.w)) << 16);
    packed.z = static_cast<u32_t>(ink_f32_to_bf16(hi.x)) |
               (static_cast<u32_t>(ink_f32_to_bf16(hi.y)) << 16);
    packed.w = static_cast<u32_t>(ink_f32_to_bf16(hi.z)) |
               (static_cast<u32_t>(ink_f32_to_bf16(hi.w)) << 16);
    reinterpret_cast<uint4*>(out)[idx8] = packed;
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

  // Q head (1 warp = 32 lanes; explicit scalar regs for hd <= 128 -> 0 B spills)
  const u32_t hd = params.head_dim;
  const u64_t q_in_base =
      static_cast<u64_t>(t) * params.q_row_stride + static_cast<u64_t>(h) * hd;
  const u64_t q_clip_base = static_cast<u64_t>(h) * hd;
  const u64_t q_out_base =
      (static_cast<u64_t>(t) * params.num_heads + h) * static_cast<u64_t>(hd);

  float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f;
  float q_norm_sq = 0.0f;
  if (hd <= 128u) {
    if (lane < hd) {
      q0 = __fmul_rn(
          ink_read_f32(q_in_raw, q_in_base + lane, q_f32),
          ink_read_f32(q_clip_raw, q_clip_base + lane, qc_f32));
      q_norm_sq = __fadd_rn(q_norm_sq, __fmul_rn(q0, q0));
    }
    if (lane + 32u < hd) {
      q1 = __fmul_rn(
          ink_read_f32(q_in_raw, q_in_base + lane + 32u, q_f32),
          ink_read_f32(q_clip_raw, q_clip_base + lane + 32u, qc_f32));
      q_norm_sq = __fadd_rn(q_norm_sq, __fmul_rn(q1, q1));
    }
    if (lane + 64u < hd) {
      q2 = __fmul_rn(
          ink_read_f32(q_in_raw, q_in_base + lane + 64u, q_f32),
          ink_read_f32(q_clip_raw, q_clip_base + lane + 64u, qc_f32));
      q_norm_sq = __fadd_rn(q_norm_sq, __fmul_rn(q2, q2));
    }
    if (lane + 96u < hd) {
      q3 = __fmul_rn(
          ink_read_f32(q_in_raw, q_in_base + lane + 96u, q_f32),
          ink_read_f32(q_clip_raw, q_clip_base + lane + 96u, qc_f32));
      q_norm_sq = __fadd_rn(q_norm_sq, __fmul_rn(q3, q3));
    }
  } else {
    for (u32_t d = lane; d < hd; d += 32u) {
      const float u = __fmul_rn(
          ink_read_f32(q_in_raw, q_in_base + d, q_f32),
          ink_read_f32(q_clip_raw, q_clip_base + d, qc_f32));
      q_norm_sq = __fadd_rn(q_norm_sq, __fmul_rn(u, u));
    }
  }
  q_norm_sq = ink_warp_sum(q_norm_sq);
  const float q_factor =
      fminf(__fdiv_rn(params.qk_thresh, __fadd_rn(sqrtf(q_norm_sq), params.eps)), 1.0f);

  auto store_q = [&](u32_t d, float u) {
    float qc = ink_round_as<QOutF32>(__fmul_rn(u, q_factor));
    if (has_tau != 0u) {
      qc = __fmul_rn(qc, tau_val);
    }
    ink_store_elem<QOutF32>(q_out, q_out_base + d, qc);
  };
  if (hd <= 128u) {
    if (lane < hd) store_q(lane, q0);
    if (lane + 32u < hd) store_q(lane + 32u, q1);
    if (lane + 64u < hd) store_q(lane + 64u, q2);
    if (lane + 96u < hd) store_q(lane + 96u, q3);
  } else {
    for (u32_t d = lane; d < hd; d += 32u) {
      const float u = __fmul_rn(
          ink_read_f32(q_in_raw, q_in_base + d, q_f32),
          ink_read_f32(q_clip_raw, q_clip_base + d, qc_f32));
      store_q(d, u);
    }
  }

  // R head (explicit scalar reg for dr <= 32 -> 0 B spills)
  const u32_t dr = params.d_rel;
  const u64_t r_in_base =
      static_cast<u64_t>(t) * params.r_row_stride + static_cast<u64_t>(h) * dr;
  const u64_t r_clip_base = static_cast<u64_t>(h) * dr;
  const u64_t r_out_base =
      (static_cast<u64_t>(t) * params.num_heads + h) * static_cast<u64_t>(dr);

  float r0 = 0.0f;
  float r_norm_sq = 0.0f;
  if (dr <= 32u) {
    if (lane < dr) {
      r0 = __fmul_rn(
          ink_read_f32(r_in_raw, r_in_base + lane, r_f32),
          ink_read_f32(rel_clip_raw, r_clip_base + lane, rc_f32));
      r_norm_sq = __fmul_rn(r0, r0);
    }
  } else {
    for (u32_t d = lane; d < dr; d += 32u) {
      const float u = __fmul_rn(
          ink_read_f32(r_in_raw, r_in_base + d, r_f32),
          ink_read_f32(rel_clip_raw, r_clip_base + d, rc_f32));
      r_norm_sq = __fadd_rn(r_norm_sq, __fmul_rn(u, u));
    }
  }
  r_norm_sq = ink_warp_sum(r_norm_sq);
  const float r_factor =
      fminf(__fdiv_rn(params.rel_thresh, __fadd_rn(sqrtf(r_norm_sq), params.eps)), 1.0f);

  auto store_r = [&](u32_t d, float u) {
    float rc = __fmul_rn(u, r_factor);
    if (r_round_bf16 != 0u) {
      rc = ink_bf16_to_f32(ink_f32_to_bf16(rc));
    }
    if (has_tau != 0u) {
      rc = __fmul_rn(rc, tau_val);
    }
    r_out[r_out_base + d] = rc;
  };
  if (dr <= 32u) {
    if (lane < dr) store_r(lane, r0);
  } else {
    for (u32_t d = lane; d < dr; d += 32u) {
      const float u = __fmul_rn(
          ink_read_f32(r_in_raw, r_in_base + d, r_f32),
          ink_read_f32(rel_clip_raw, r_clip_base + d, rc_f32));
      store_r(d, u);
    }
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
)cuda"
R"cuda(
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
      h_row_stride = (seq_idx == 0u) ? params.v_hist_strides[0]
          : (seq_idx == 1u)          ? params.v_hist_strides[1]
          : (seq_idx == 2u)          ? params.v_hist_strides[2]
                                     : params.v_hist_strides[3];
    } else {
      h_ptr = (seq_idx == 0u) ? kh0 : (seq_idx == 1u) ? kh1 : (seq_idx == 2u) ? kh2 : kh3;
      h_row_stride = (seq_idx == 0u) ? params.k_hist_strides[0]
          : (seq_idx == 1u)          ? params.k_hist_strides[1]
          : (seq_idx == 2u)          ? params.k_hist_strides[2]
                                     : params.k_hist_strides[3];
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
            eh_row_stride = (s == 0u) ? params.v_hist_strides[0]
                : (s == 1u)           ? params.v_hist_strides[1]
                : (s == 2u)           ? params.v_hist_strides[2]
                                      : params.v_hist_strides[3];
          } else {
            eh_ptr = (s == 0u) ? kh0 : (s == 1u) ? kh1 : (s == 2u) ? kh2 : kh3;
            eh_row_stride = (s == 0u) ? params.k_hist_strides[0]
                : (s == 1u)           ? params.k_hist_strides[1]
                : (s == 2u)           ? params.k_hist_strides[2]
                                      : params.k_hist_strides[3];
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
      h_row_stride = (seq_idx == 0u) ? params.v_hist_strides[0]
          : (seq_idx == 1u)          ? params.v_hist_strides[1]
          : (seq_idx == 2u)          ? params.v_hist_strides[2]
                                     : params.v_hist_strides[3];
    } else {
      h_ptr = (seq_idx == 0u) ? kh0 : (seq_idx == 1u) ? kh1 : (seq_idx == 2u) ? kh2 : kh3;
      h_row_stride = (seq_idx == 0u) ? params.k_hist_strides[0]
          : (seq_idx == 1u)          ? params.k_hist_strides[1]
          : (seq_idx == 2u)          ? params.k_hist_strides[2]
                                     : params.k_hist_strides[3];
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
            eh_row_stride = (s == 0u) ? params.v_hist_strides[0]
                : (s == 1u)           ? params.v_hist_strides[1]
                : (s == 2u)           ? params.v_hist_strides[2]
                                      : params.v_hist_strides[3];
          } else {
            eh_ptr = (s == 0u) ? kh0 : (s == 1u) ? kh1 : (s == 2u) ? kh2 : kh3;
            eh_row_stride = (s == 0u) ? params.k_hist_strides[0]
                : (s == 1u)           ? params.k_hist_strides[1]
                : (s == 2u)           ? params.k_hist_strides[2]
                                      : params.k_hist_strides[3];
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

  auto eval_conv_elem = [&](u32_t d, bool write_hist) -> float {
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
    if (write_hist && is_last_tok) {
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
    return ink_bf16_to_f32(ink_f32_to_bf16(__fmul_rn(acc, scale)));
  };

  // Explicit scalar regs for hd <= 128 -> ZERO local stack / 0 B spills!
  float cv0 = 0.0f, cv1 = 0.0f, cv2 = 0.0f, cv3 = 0.0f;
  float sum_sq = 0.0f;
  if (hd <= 128u) {
    if (lane < hd) {
      cv0 = eval_conv_elem(lane, true);
      sum_sq = __fadd_rn(sum_sq, __fmul_rn(cv0, cv0));
    }
    if (lane + 32u < hd) {
      cv1 = eval_conv_elem(lane + 32u, true);
      sum_sq = __fadd_rn(sum_sq, __fmul_rn(cv1, cv1));
    }
    if (lane + 64u < hd) {
      cv2 = eval_conv_elem(lane + 64u, true);
      sum_sq = __fadd_rn(sum_sq, __fmul_rn(cv2, cv2));
    }
    if (lane + 96u < hd) {
      cv3 = eval_conv_elem(lane + 96u, true);
      sum_sq = __fadd_rn(sum_sq, __fmul_rn(cv3, cv3));
    }
  } else {
    for (u32_t d = lane; d < hd; d += 32u) {
      const float cv = eval_conv_elem(d, true);
      sum_sq = __fadd_rn(sum_sq, __fmul_rn(cv, cv));
    }
  }
)cuda"
R"cuda(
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
    // INT8-KTM (in-place scalar quantization -> 0 B spills)
    float local_max = 0.0f;
    if (hd <= 128u) {
      if (lane < hd) {
        cv0 = ink_bf16_to_f32(ink_f32_to_bf16(__fmul_rn(cv0, factor)));
        local_max = fmaxf(local_max, fabsf(cv0));
      }
      if (lane + 32u < hd) {
        cv1 = ink_bf16_to_f32(ink_f32_to_bf16(__fmul_rn(cv1, factor)));
        local_max = fmaxf(local_max, fabsf(cv1));
      }
      if (lane + 64u < hd) {
        cv2 = ink_bf16_to_f32(ink_f32_to_bf16(__fmul_rn(cv2, factor)));
        local_max = fmaxf(local_max, fabsf(cv2));
      }
      if (lane + 96u < hd) {
        cv3 = ink_bf16_to_f32(ink_f32_to_bf16(__fmul_rn(cv3, factor)));
        local_max = fmaxf(local_max, fabsf(cv3));
      }
    } else {
      for (u32_t d = lane; d < hd; d += 32u) {
        const float val = ink_bf16_to_f32(ink_f32_to_bf16(__fmul_rn(eval_conv_elem(d, false), factor)));
        local_max = fmaxf(local_max, fabsf(val));
      }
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
      auto store_v_i8 = [&](u32_t d, float vf) {
        const i32_t qv = (maximum == 0.0f) ? 0 : ink_clamp_i8_q(vf * inv);
        v_dst[(block_head * static_cast<u64_t>(hd) + d) * bs + page_token] =
            static_cast<i8_t>(qv);
      };
      if (hd <= 128u) {
        if (lane < hd) store_v_i8(lane, cv0);
        if (lane + 32u < hd) store_v_i8(lane + 32u, cv1);
        if (lane + 64u < hd) store_v_i8(lane + 64u, cv2);
        if (lane + 96u < hd) store_v_i8(lane + 96u, cv3);
      } else {
        for (u32_t d = lane; d < hd; d += 32u) {
          const float vf = ink_bf16_to_f32(ink_f32_to_bf16(__fmul_rn(eval_conv_elem(d, false), factor)));
          store_v_i8(d, vf);
        }
      }
    } else {
      i8_t* k_dst = reinterpret_cast<i8_t*>(k_pool);
      if (lane == 0u) {
        k_scale[scale_index] = q_scale;
      }
      auto store_k_i8 = [&](u32_t d, float kf) {
        const i32_t qk = (maximum == 0.0f) ? 0 : ink_clamp_i8_q(kf * inv);
        k_dst[scale_index * static_cast<u64_t>(hd) + d] = static_cast<i8_t>(qk);
      };
      if (hd <= 128u) {
        if (lane < hd) store_k_i8(lane, cv0);
        if (lane + 32u < hd) store_k_i8(lane + 32u, cv1);
        if (lane + 64u < hd) store_k_i8(lane + 64u, cv2);
        if (lane + 96u < hd) store_k_i8(lane + 96u, cv3);
      } else {
        for (u32_t d = lane; d < hd; d += 32u) {
          const float kf = ink_bf16_to_f32(ink_f32_to_bf16(__fmul_rn(eval_conv_elem(d, false), factor)));
          store_k_i8(d, kf);
        }
      }
    }
  } else if (params.kv_mode == 1u) {
    // BF16 vLLM (x=8): K [nb, H_kv, hd/8, bs, 8], V [nb, H_kv, hd, bs]
    if (is_v) {
      u16_t* v_dst = reinterpret_cast<u16_t*>(v_pool);
      auto store_v_bf16 = [&](u32_t d, float cv) {
        v_dst[(block_head * static_cast<u64_t>(hd) + d) * bs + page_token] =
            ink_f32_to_bf16(__fmul_rn(cv, factor));
      };
      if (hd <= 128u) {
        if (lane < hd) store_v_bf16(lane, cv0);
        if (lane + 32u < hd) store_v_bf16(lane + 32u, cv1);
        if (lane + 64u < hd) store_v_bf16(lane + 64u, cv2);
        if (lane + 96u < hd) store_v_bf16(lane + 96u, cv3);
      } else {
        for (u32_t d = lane; d < hd; d += 32u) {
          store_v_bf16(d, eval_conv_elem(d, false));
        }
      }
    } else {
      u16_t* k_dst = reinterpret_cast<u16_t*>(k_pool);
      const u64_t chunks = static_cast<u64_t>(hd) >> 3u;
      auto store_k_bf16 = [&](u32_t d, float cv) {
        const u64_t x_idx = static_cast<u64_t>(d) >> 3u;
        const u64_t x_off = static_cast<u64_t>(d) & 7ull;
        const u64_t tgt =
            (block_head * chunks + x_idx) * bs * 8ull + page_token * 8ull + x_off;
        k_dst[tgt] = ink_f32_to_bf16(__fmul_rn(cv, factor));
      };
      if (hd <= 128u) {
        if (lane < hd) store_k_bf16(lane, cv0);
        if (lane + 32u < hd) store_k_bf16(lane + 32u, cv1);
        if (lane + 64u < hd) store_k_bf16(lane + 64u, cv2);
        if (lane + 96u < hd) store_k_bf16(lane + 96u, cv3);
      } else {
        for (u32_t d = lane; d < hd; d += 32u) {
          store_k_bf16(d, eval_conv_elem(d, false));
        }
      }
    }
  } else {
    // BF16 values_token_major: K & V both [nb, H_kv, bs, hd]
    u16_t* dst = reinterpret_cast<u16_t*>(is_v ? v_pool : k_pool);
    const u64_t row_base = (block_head * bs + page_token) * static_cast<u64_t>(hd);
    if (hd <= 128u) {
      if (lane < hd) dst[row_base + lane] = ink_f32_to_bf16(__fmul_rn(cv0, factor));
      if (lane + 32u < hd) dst[row_base + lane + 32u] = ink_f32_to_bf16(__fmul_rn(cv1, factor));
      if (lane + 64u < hd) dst[row_base + lane + 64u] = ink_f32_to_bf16(__fmul_rn(cv2, factor));
      if (lane + 96u < hd) dst[row_base + lane + 96u] = ink_f32_to_bf16(__fmul_rn(cv3, factor));
    } else {
      for (u32_t d = lane; d < hd; d += 32u) {
        dst[row_base + d] = ink_f32_to_bf16(__fmul_rn(eval_conv_elem(d, false), factor));
      }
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
)cuda"
R"cuda(
// ============================================================================
// 10b. Coalesced 32-Token Tile INT8-KTM Paged KV Prep (block_size=32, hd=128)
//      Stages 32 tokens' INT8 V[32][128] in 4.2 KB SMEM (s_v[32][132], 0 bank
//      conflicts), then emits 100% coalesced 16-byte uint4 (STG.E.128) stores
//      into v_pool[block_head, d, page_tok] and coalesced v_scale stores.
//      Partial / non-contiguous / negative-slot tiles fall back bit-exactly
//      per token to ink2_sconv_k4_kv_prep_paged_device.
//      Grid: dim3((seq_len + 31) / 32, heads, 1), Block: dim3(32, 8, 1)
// ============================================================================
__device__ __forceinline__ void ink2_sconv_k4_kv_prep_paged_v_i8_tile32_device(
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
    u32_t t0,
    u32_t lane,
    u32_t warp) {
  const u32_t n_kv = params.num_kv_heads;
  if (tg_x >= 2u * n_kv) {
    return;
  }

  __shared__ alignas(16) i8_t s_v[32][132];
  __shared__ float s_vw[128][4];
  __shared__ float s_v_scale[32];
  __shared__ u32_t s_fast_ok;
  __shared__ u64_t s_block_head;

  const bool is_v = tg_x >= n_kv;
  const u32_t h = is_v ? (tg_x - n_kv) : tg_x;
  const u32_t tid = warp * 32u + lane;

  // Warp 0 checks whether all 32 V tokens land contiguously in one full 32-token page.
  if (is_v) {
    if (warp == 0u) {
      const u32_t t_chk = t0 + lane;
      const i64_t sl = (t_chk < params.seq_len) ? slot_mapping[t_chk] : -1ll;
      const i64_t sl0 = __shfl_sync(0xffffffffu, sl, 0);
      const bool ok_lane =
          (t_chk < params.seq_len) &&
          !(t0 == 0u && params.num_seqs > 1u) &&
          (sl0 >= 0ll) &&
          ((sl0 & 31ll) == 0ll) &&
          (sl == sl0 + static_cast<i64_t>(lane));
      const u32_t mask = __ballot_sync(0xffffffffu, ok_lane);
      if (lane == 0u) {
        s_fast_ok = (mask == 0xffffffffu) ? 1u : 0u;
        s_block_head = (mask == 0xffffffffu)
            ? (static_cast<u64_t>(sl0 >> 5) * static_cast<u64_t>(n_kv) + static_cast<u64_t>(h))
            : 0ull;
      }
    }
    // Cooperatively cache static V ShortConv weights [128][4] in 2 KB SMEM (0 extra regs!).
    const u32_t w_f32 = (params.flags >> 1u) & 1u;
    const u64_t w_head_base = static_cast<u64_t>(h) * 512ull;
    const u32_t idx0 = tid;
    const u32_t idx1 = tid + 256u;
    s_vw[idx0 >> 2u][idx0 & 3u] = ink_read_f32(v_weight, w_head_base + idx0, w_f32);
    s_vw[idx1 >> 2u][idx1 & 3u] = ink_read_f32(v_weight, w_head_base + idx1, w_f32);
    __syncthreads();
  }

  // K heads (already coalesced in k_pool) & non-contiguous/partial V tiles share one fallback site.
  if (!is_v || s_fast_ok == 0u) {
#pragma unroll 1
    for (u32_t it = 0u; it < 4u; ++it) {
      const u32_t t = t0 + warp * 4u + it;
      if (t < params.seq_len) {
        ink2_sconv_k4_kv_prep_paged_device(
            k_in, v_in, k_weight, v_weight, dyn_k, dyn_v, cu_seqlens,
            kh0, kh1, kh2, kh3, vh0, vh1, vh2, vh3,
            k_hist_out, v_hist_out, k_pool, v_pool, k_scale, v_scale,
            slot_mapping, tree_rows, params, tg_x, t, lane);
      }
    }
    return;
  }

  // Contiguous full-page INT8-KTM V fast path (head_dim == 128, block_size == 32).
  constexpr u32_t hd = 128u;
  const u32_t C = n_kv * hd;
  const void* x_ptr = static_cast<const void*>(v_in);
  const u32_t x_stride = params.v_row_stride;
  const u32_t dyn_f32 = (params.flags >> 3u) & 1u;
  const u32_t has_tree = (params.flags >> 4u) & 1u;
  const u32_t hist_mask = params.v_hist_f32_mask;
  const float scale = (params.is_dynamic != 0u) ? (1.0f / 3.0f) : 0.44721359549995793f;

#pragma unroll 1
  for (u32_t it = 0u; it < 4u; ++it) {
    const u32_t pt = warp * 4u + it;
    const u32_t t = t0 + pt;

    u32_t seq_idx = 0u;
    u32_t seq_start = 0u;
    u32_t seq_end = params.seq_len;
    ink_find_seq(cu_seqlens, params.num_seqs, params.seq_len, t, seq_idx, seq_start, seq_end);
    const u32_t local_t = t - seq_start;
    const u32_t seq_t_len = seq_end - seq_start;

    const u8_t* h_ptr;
    u64_t h_base;
    u32_t h_row_stride;
    u32_t h_f32;
    if (params.packed_hist != 0u) {
      h_ptr = vh0;
      h_base = static_cast<u64_t>(seq_idx) * 3ull * C;
      h_row_stride = C;
      h_f32 = hist_mask & 1u;
    } else {
      h_ptr = (seq_idx == 0u) ? vh0 : (seq_idx == 1u) ? vh1 : (seq_idx == 2u) ? vh2 : vh3;
      h_row_stride = (seq_idx == 0u) ? params.v_hist_strides[0]
          : (seq_idx == 1u)          ? params.v_hist_strides[1]
          : (seq_idx == 2u)          ? params.v_hist_strides[2]
                                     : params.v_hist_strides[3];
      h_base = 0ull;
      h_f32 = (hist_mask >> seq_idx) & 1u;
    }
    const u64_t h_out_base = static_cast<u64_t>(seq_idx) * 3ull * C;
    const bool is_last_tok = (local_t == seq_t_len - 1u);
    const uint4 taps = ink_sconv_tap_indices(local_t, has_tree, tree_rows, t);

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    if (params.is_dynamic != 0u) {
      const u64_t d_base = (static_cast<u64_t>(t) * n_kv + h) * 4ull;
      d0 = ink_read_f32(dyn_v, d_base + 0ull, dyn_f32);
      d1 = ink_read_f32(dyn_v, d_base + 1ull, dyn_f32);
      d2 = ink_read_f32(dyn_v, d_base + 2ull, dyn_f32);
      d3 = ink_read_f32(dyn_v, d_base + 3ull, dyn_f32);
    }

    auto eval_d = [&](u32_t d_local) -> float {
      const u32_t ch = h * hd + d_local;
      const float x3 = ink_sconv_read_full_strided<false>(
          h_ptr, h_base, h_row_stride, h_f32, x_ptr, seq_start, x_stride, taps.x, ch);
      const float x2 = ink_sconv_read_full_strided<false>(
          h_ptr, h_base, h_row_stride, h_f32, x_ptr, seq_start, x_stride, taps.y, ch);
      const float x1 = ink_sconv_read_full_strided<false>(
          h_ptr, h_base, h_row_stride, h_f32, x_ptr, seq_start, x_stride, taps.z, ch);
      const float x0 = ink_sconv_read_full_strided<false>(
          h_ptr, h_base, h_row_stride, h_f32, x_ptr, seq_start, x_stride, taps.w, ch);
      if (is_last_tok) {
        v_hist_out[h_out_base + 0ull * C + ch] = ink_f32_to_bf16(x2);
        v_hist_out[h_out_base + 1ull * C + ch] = ink_f32_to_bf16(x1);
        v_hist_out[h_out_base + 2ull * C + ch] = ink_f32_to_bf16(x0);
      }
      const float acc = ink_sconv_eval_acc(
          x0, x1, x2, x3,
          __fadd_rn(s_vw[d_local][3], d0), __fadd_rn(s_vw[d_local][2], d1),
          __fadd_rn(s_vw[d_local][1], d2), __fadd_rn(s_vw[d_local][0], d3));
      return ink_bf16_to_f32(ink_f32_to_bf16(__fmul_rn(acc, scale)));
    };

    float cv0 = eval_d(lane);
    float sum_sq = __fmul_rn(cv0, cv0);
    float cv1 = eval_d(lane + 32u);
    sum_sq = __fadd_rn(sum_sq, __fmul_rn(cv1, cv1));
    float cv2 = eval_d(lane + 64u);
    sum_sq = __fadd_rn(sum_sq, __fmul_rn(cv2, cv2));
    float cv3 = eval_d(lane + 96u);
    sum_sq = __fadd_rn(sum_sq, __fmul_rn(cv3, cv3));

    sum_sq = ink_warp_sum(sum_sq);
    const float factor = rsqrtf(__fadd_rn(__fdiv_rn(sum_sq, 128.0f), params.v_eps));

    cv0 = ink_bf16_to_f32(ink_f32_to_bf16(__fmul_rn(cv0, factor)));
    cv1 = ink_bf16_to_f32(ink_f32_to_bf16(__fmul_rn(cv1, factor)));
    cv2 = ink_bf16_to_f32(ink_f32_to_bf16(__fmul_rn(cv2, factor)));
    cv3 = ink_bf16_to_f32(ink_f32_to_bf16(__fmul_rn(cv3, factor)));
    const float local_max = fmaxf(fmaxf(fabsf(cv0), fabsf(cv1)), fmaxf(fabsf(cv2), fabsf(cv3)));
    const float maximum = ink_warp_max(local_max);
    const float q_scale = (maximum == 0.0f) ? 0.0f : __fdiv_rn(maximum, 127.0f);
    const float inv = (maximum == 0.0f) ? 0.0f : __fdiv_rn(127.0f, maximum);
    if (lane == 0u) {
      s_v_scale[pt] = q_scale;
    }
    s_v[pt][lane] = static_cast<i8_t>((maximum == 0.0f) ? 0 : ink_clamp_i8_q(cv0 * inv));
    s_v[pt][lane + 32u] = static_cast<i8_t>((maximum == 0.0f) ? 0 : ink_clamp_i8_q(cv1 * inv));
    s_v[pt][lane + 64u] = static_cast<i8_t>((maximum == 0.0f) ? 0 : ink_clamp_i8_q(cv2 * inv));
    s_v[pt][lane + 96u] = static_cast<i8_t>((maximum == 0.0f) ? 0 : ink_clamp_i8_q(cv3 * inv));
  }
  __syncthreads();

  // Coalesced 128-byte v_scale store + 100% coalesced 16-byte uint4 STG.E.128 v_pool stores!
  const u64_t bh = s_block_head;
  if (tid < 32u) {
    v_scale[bh * 32ull + static_cast<u64_t>(tid)] = s_v_scale[tid];
  }
  const u32_t d = tid >> 1u;
  const u32_t half16 = tid & 1u;
  const u32_t p0 = half16 * 16u;
  auto pack4 = [&](u32_t off) -> u32_t {
    const u32_t b0 = static_cast<u32_t>(static_cast<u8_t>(s_v[p0 + off + 0u][d]));
    const u32_t b1 = static_cast<u32_t>(static_cast<u8_t>(s_v[p0 + off + 1u][d]));
    const u32_t b2 = static_cast<u32_t>(static_cast<u8_t>(s_v[p0 + off + 2u][d]));
    const u32_t b3 = static_cast<u32_t>(static_cast<u8_t>(s_v[p0 + off + 3u][d]));
    return b0 | (b1 << 8u) | (b2 << 16u) | (b3 << 24u);
  };
  const uint4 v16 = make_uint4(pack4(0u), pack4(4u), pack4(8u), pack4(12u));
  reinterpret_cast<uint4*>(v_pool)[(bh * 128ull + static_cast<u64_t>(d)) * 2ull + half16] = v16;
}
)cuda"
R"cuda(
extern "C" __global__ __launch_bounds__(256, 3) void ink2_sconv_k4_kv_prep_paged_i8_tile32_cuda(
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
  ink2_sconv_k4_kv_prep_paged_v_i8_tile32_device(
      k_in, v_in, k_weight, v_weight, dyn_k, dyn_v, cu_seqlens,
      kh0, kh1, kh2, kh3, vh0, vh1, vh2, vh3,
      k_hist_out, v_hist_out, k_pool, v_pool, k_scale, v_scale,
      slot_mapping, tree_rows, params,
      blockIdx.y, blockIdx.x * 32u, threadIdx.x, threadIdx.y);
}

extern "C" __global__ __launch_bounds__(256, 3) void ink2_qr_clip_sconv_k4_kv_prep_paged_i8_tile32_cuda(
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
  const u32_t t0 = blockIdx.x * 32u;
  if (blockIdx.y < params.qr.num_heads) {
#pragma unroll 1
    for (u32_t it = 0u; it < 4u; ++it) {
      const u32_t t = t0 + threadIdx.y * 4u + it;
      if (t < params.qr.seq_len) {
        ink2_qr_clip_device<false>(
            q_in_raw, r_in_raw, q_clip_raw, rel_clip_raw, tau_raw,
            q_out, r_out, params.qr, blockIdx.y, t, threadIdx.x);
      }
    }
  } else {
    ink2_sconv_k4_kv_prep_paged_v_i8_tile32_device(
        k_in, v_in, k_weight, v_weight, dyn_k, dyn_v, cu_seqlens,
        kh0, kh1, kh2, kh3, vh0, vh1, vh2, vh3,
        k_hist_out, v_hist_out, k_pool, v_pool, k_scale, v_scale,
        slot_mapping, tree_rows, params.kv,
        blockIdx.y - params.qr.num_heads, t0, threadIdx.x, threadIdx.y);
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
  u32_t kv_mode; // 0 = INT8-KTM, 1 = BF16 vLLM (x=8), 2 = BF16 VT, 3 = INT8 vLLM (x=16), 4 = INT8 VT
  u32_t _pad0;
  u64_t total_slots;
};

struct Ink2PagedKvPathCommitBatchTable {
  u64_t k_pool[64];
  u64_t v_pool[64];
  u64_t k_scale[64];
  u64_t v_scale[64];
};

struct Ink2PagedKvPathCommitBatchParams {
  u32_t num_copies;
  u32_t num_kv_heads;
  u32_t head_dim;
  u32_t block_size;
  u32_t kv_mode;      // 0 = INT8-KTM, 1 = BF16 vLLM (x=8), 2 = BF16 VT, 3 = INT8 vLLM (x=16), 4 = INT8 VT
  u32_t chunk_layers; // 1..=64
  u64_t total_slots;
};

__device__ __forceinline__ void ink2_paged_kv_path_commit_layer(
    u8_t* __restrict__ k_pool,
    u8_t* __restrict__ v_pool,
    float* __restrict__ k_scale,
    float* __restrict__ v_scale,
    const i64_t* __restrict__ src_slots,
    const i64_t* __restrict__ dst_slots,
    u32_t num_copies,
    u32_t num_kv_heads,
    u32_t head_dim,
    u32_t block_size,
    u32_t kv_mode,
    u64_t total_slots_u64,
    u32_t h,
    u32_t tid,
    u32_t tpg) {
  if (h >= num_kv_heads) {
    return;
  }
  const u64_t hd = static_cast<u64_t>(head_dim);
  const u64_t bs = static_cast<u64_t>(block_size);
  const i64_t bs_i64 = static_cast<i64_t>(block_size);
  const i64_t total_slots = static_cast<i64_t>(total_slots_u64);

  // Atomic pre-loop bounds guard: refuse partial mutation if any slot is OOB.
  for (u32_t i = 0u; i < num_copies; ++i) {
    const i64_t s_slot = src_slots[i];
    const i64_t d_slot = dst_slots[i];
    if (s_slot < 0 || d_slot < 0 || s_slot >= total_slots || d_slot >= total_slots) {
      return;
    }
  }

  for (u32_t i = 0u; i < num_copies; ++i) {
    const i64_t s_slot = src_slots[i];
    const i64_t d_slot = dst_slots[i];
    if (s_slot == d_slot) {
      continue;
    }
    const u64_t s_bh = static_cast<u64_t>(s_slot / bs_i64) * num_kv_heads + h;
    const u64_t s_tok = static_cast<u64_t>(s_slot % bs_i64);
    const u64_t d_bh = static_cast<u64_t>(d_slot / bs_i64) * num_kv_heads + h;
    const u64_t d_tok = static_cast<u64_t>(d_slot % bs_i64);

    if (kv_mode == 0u) {
      i8_t* k_buf = reinterpret_cast<i8_t*>(k_pool);
      i8_t* v_buf = reinterpret_cast<i8_t*>(v_pool);
      const u64_t s_sc = s_bh * bs + s_tok;
      const u64_t d_sc = d_bh * bs + d_tok;
      if (tid == 0u) {
        k_scale[d_sc] = k_scale[s_sc];
        v_scale[d_sc] = v_scale[s_sc];
      }
      for (u32_t d = tid; d < head_dim; d += tpg) {
        k_buf[d_sc * hd + d] = k_buf[s_sc * hd + d];
        v_buf[(d_bh * hd + d) * bs + d_tok] = v_buf[(s_bh * hd + d) * bs + s_tok];
      }
    } else if (kv_mode == 1u) {
      u16_t* k_buf = reinterpret_cast<u16_t*>(k_pool);
      u16_t* v_buf = reinterpret_cast<u16_t*>(v_pool);
      const u64_t chunks = hd >> 3u;
      for (u32_t d = tid; d < head_dim; d += tpg) {
        const u64_t x_idx = static_cast<u64_t>(d) >> 3u;
        const u64_t x_off = static_cast<u64_t>(d) & 7ull;
        const u64_t s_k = (s_bh * chunks + x_idx) * bs * 8ull + s_tok * 8ull + x_off;
        const u64_t d_k = (d_bh * chunks + x_idx) * bs * 8ull + d_tok * 8ull + x_off;
        k_buf[d_k] = k_buf[s_k];
        v_buf[(d_bh * hd + d) * bs + d_tok] = v_buf[(s_bh * hd + d) * bs + s_tok];
      }
    } else if (kv_mode == 3u) {
      // INT8 vLLM (x=16): K [nb, nkv, hd/16, bs, 16] int8, V [nb, nkv, hd, bs] int8,
      // k_scale/v_scale [nb, nkv, bs] f32.
      const u64_t s_sc = s_bh * bs + s_tok;
      const u64_t d_sc = d_bh * bs + d_tok;
      if (tid == 0u) {
        k_scale[d_sc] = k_scale[s_sc];
        v_scale[d_sc] = v_scale[s_sc];
      }
      const u64_t chunks = hd >> 4u;
      if ((reinterpret_cast<u64_t>(k_pool) & 15ull) == 0ull) {
        uint4* k_vec = reinterpret_cast<uint4*>(k_pool);
        for (u32_t c = tid; c < static_cast<u32_t>(chunks); c += tpg) {
          const u64_t s_k = (s_bh * chunks + static_cast<u64_t>(c)) * bs + s_tok;
          const u64_t d_k = (d_bh * chunks + static_cast<u64_t>(c)) * bs + d_tok;
          k_vec[d_k] = k_vec[s_k];
        }
      } else {
        i8_t* k_buf = reinterpret_cast<i8_t*>(k_pool);
        for (u32_t d = tid; d < head_dim; d += tpg) {
          const u64_t x_idx = static_cast<u64_t>(d) >> 4u;
          const u64_t x_off = static_cast<u64_t>(d) & 15ull;
          const u64_t s_k = (s_bh * chunks + x_idx) * bs * 16ull + s_tok * 16ull + x_off;
          const u64_t d_k = (d_bh * chunks + x_idx) * bs * 16ull + d_tok * 16ull + x_off;
          k_buf[d_k] = k_buf[s_k];
        }
      }
      i8_t* v_buf = reinterpret_cast<i8_t*>(v_pool);
      for (u32_t d = tid; d < head_dim; d += tpg) {
        v_buf[(d_bh * hd + d) * bs + d_tok] = v_buf[(s_bh * hd + d) * bs + s_tok];
      }
    } else if (kv_mode == 4u) {
      // INT8 VT: K/V [nb, nkv, bs, hd] int8, k_scale/v_scale [nb, nkv, bs] f32.
      i8_t* k_buf = reinterpret_cast<i8_t*>(k_pool);
      i8_t* v_buf = reinterpret_cast<i8_t*>(v_pool);
      const u64_t s_sc = s_bh * bs + s_tok;
      const u64_t d_sc = d_bh * bs + d_tok;
      if (tid == 0u) {
        k_scale[d_sc] = k_scale[s_sc];
        v_scale[d_sc] = v_scale[s_sc];
      }
      const u64_t s_base = s_sc * hd;
      const u64_t d_base = d_sc * hd;
      for (u32_t d = tid; d < head_dim; d += tpg) {
        k_buf[d_base + d] = k_buf[s_base + d];
        v_buf[d_base + d] = v_buf[s_base + d];
      }
    } else {
      u16_t* k_buf = reinterpret_cast<u16_t*>(k_pool);
      u16_t* v_buf = reinterpret_cast<u16_t*>(v_pool);
      const u64_t s_base = (s_bh * bs + s_tok) * hd;
      const u64_t d_base = (d_bh * bs + d_tok) * hd;
      for (u32_t d = tid; d < head_dim; d += tpg) {
        k_buf[d_base + d] = k_buf[s_base + d];
        v_buf[d_base + d] = v_buf[s_base + d];
      }
    }
    __syncthreads();
  }
}

extern "C" __global__ void ink2_paged_kv_path_commit_cuda(
    u8_t* __restrict__ k_pool,
    u8_t* __restrict__ v_pool,
    float* __restrict__ k_scale,
    float* __restrict__ v_scale,
    const i64_t* __restrict__ src_slots,
    const i64_t* __restrict__ dst_slots,
    Ink2PagedKvPathCommitParams params) {
  ink2_paged_kv_path_commit_layer(
      k_pool,
      v_pool,
      k_scale,
      v_scale,
      src_slots,
      dst_slots,
      params.num_copies,
      params.num_kv_heads,
      params.head_dim,
      params.block_size,
      params.kv_mode,
      params.total_slots,
      blockIdx.x,
      threadIdx.x,
      blockDim.x);
}

extern "C" __global__ void ink2_paged_kv_path_commit_batch_cuda(
    Ink2PagedKvPathCommitBatchTable table,
    const i64_t* __restrict__ src_slots,
    const i64_t* __restrict__ dst_slots,
    Ink2PagedKvPathCommitBatchParams params) {
  const u32_t h = blockIdx.x;
  const u32_t l = blockIdx.y;
  if (h >= params.num_kv_heads || l >= params.chunk_layers) {
    return;
  }
  u8_t* k_pool = reinterpret_cast<u8_t*>(table.k_pool[l]);
  u8_t* v_pool = reinterpret_cast<u8_t*>(table.v_pool[l]);
  float* k_scale = reinterpret_cast<float*>(table.k_scale[l]);
  float* v_scale = reinterpret_cast<float*>(table.v_scale[l]);
  ink2_paged_kv_path_commit_layer(
      k_pool,
      v_pool,
      k_scale,
      v_scale,
      src_slots,
      dst_slots,
      params.num_copies,
      params.num_kv_heads,
      params.head_dim,
      params.block_size,
      params.kv_mode,
      params.total_slots,
      h,
      threadIdx.x,
      blockDim.x);
}
)cuda"
R"cuda(
// ============================================================================
// 12. ink2_block_attn_res_cuda (1..=8 sources, 1..=65535 queries, optional addend & norm)
// Grid: dim3(rows, num_queries, 1), Block: dim3(288 or 256, 1, 1)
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

__device__ __forceinline__ void ink_bar_read_src8(
    const u8_t* s0, const u8_t* s1, const u8_t* s2, const u8_t* s3,
    const u8_t* s4, const u8_t* s5, const u8_t* s6, const u8_t* s7,
    const u8_t* addend,
    const Ink2BlockAttnResParams& params,
    u32_t k, u32_t row, u32_t col8,
    float4& lo, float4& hi) {
  const u8_t* p = ink_pick_src8(k, s0, s1, s2, s3, s4, s5, s6, s7);
  const u32_t is_f32 = (params.src_f32_mask >> k) & 1u;
  ink_read_f8(
      p, (static_cast<u64_t>(row) * params.src_strides[k] >> 3u) + col8,
      is_f32, lo, hi);
  if (k == params.num_sources - 1u && ((params.flags & 1u) != 0u)) {
    const u32_t add_f32 = (params.flags >> 1u) & 1u;
    float4 a_lo, a_hi;
    ink_read_f8(
        addend, (static_cast<u64_t>(row) * params.addend_stride >> 3u) + col8,
        add_f32, a_lo, a_hi);
    lo.x = __fadd_rn(lo.x, a_lo.x);
    lo.y = __fadd_rn(lo.y, a_lo.y);
    lo.z = __fadd_rn(lo.z, a_lo.z);
    lo.w = __fadd_rn(lo.w, a_lo.w);
    hi.x = __fadd_rn(hi.x, a_hi.x);
    hi.y = __fadd_rn(hi.y, a_hi.y);
    hi.z = __fadd_rn(hi.z, a_hi.z);
    hi.w = __fadd_rn(hi.w, a_hi.w);
  }
}

template <bool AllBf16>
struct InkBarCache5;

template <>
struct InkBarCache5<true> {
  uint4 v0, v1, v2, v3, v4;
};

template <>
struct InkBarCache5<false> {
  float4 lo0, hi0, lo1, hi1, lo2, hi2, lo3, hi3, lo4, hi4;
};
)cuda"
R"cuda(
// Fast 288-thread (9-warp) 1-pass uint4 Block AttnRes (D%8==0, D<=2304, Q in 1..=65535).
// Grid: dim3(rows, num_queries, 1), Block: dim3(288, 1, 1).
// Each CTA handles 1 (row, q_idx) pair, caching K<=5 sources in registers (0 Pass-2 reads!)
// and keeping 0-ULP bit-for-bit parity between Q=1 and batched Q>1 (e.g. Q=48 cross-pass).
template <bool OutF32, bool AllBf16>
__global__ __launch_bounds__(288, AllBf16 ? 4 : 2) void ink2_block_attn_res_u8_cuda(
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
  __shared__ float tg_sq[8][9];
  __shared__ float tg_dot[8][9];
  __shared__ float tg_inv_rms[8];
  __shared__ float tg_probs[8];
  __shared__ float tg_msq[9];
  __shared__ float tg_mix_inv;

  const u32_t row = blockIdx.x;
  const u32_t q_idx = blockIdx.y;
  if (row >= params.rows || q_idx >= params.num_queries) {
    return;
  }
  const u32_t tid = threadIdx.x;
  const u32_t lane = tid & 31u;
  const u32_t warp = tid >> 5u;

  const u32_t D = params.dim;
  const u32_t D4 = D >> 2u;
  const u32_t D8 = D >> 3u;
  const u32_t K = params.num_sources;
  const bool active = (tid < D8);
  const bool cache_srcs = (K <= 5u);
  const bool has_norm = ((params.flags >> 2u) & 1u) != 0u;
  const u32_t weight_f32 = (params.flags >> 3u) & 1u;
  const bool weight_bcast = ((params.flags >> 4u) & 1u) != 0u;

  const float4* q4_row =
      reinterpret_cast<const float4*>(queries) + static_cast<u64_t>(q_idx) * D4;
  float4 q_lo = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  float4 q_hi = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  if (active && K > 1u) {
    const u64_t c0 = static_cast<u64_t>(tid) * 2ull;
    q_lo = q4_row[c0];
    q_hi = q4_row[c0 + 1ull];
  }
  InkBarCache5<AllBf16> sc;

  auto dot8_rn = [](float4 a_lo, float4 a_hi, float4 b_lo, float4 b_hi) -> float {
    const float s_lo = __fadd_rn(
        __fadd_rn(__fmul_rn(a_lo.x, b_lo.x), __fmul_rn(a_lo.y, b_lo.y)),
        __fadd_rn(__fmul_rn(a_lo.z, b_lo.z), __fmul_rn(a_lo.w, b_lo.w)));
    const float s_hi = __fadd_rn(
        __fadd_rn(__fmul_rn(a_hi.x, b_hi.x), __fmul_rn(a_hi.y, b_hi.y)),
        __fadd_rn(__fmul_rn(a_hi.z, b_hi.z), __fmul_rn(a_hi.w, b_hi.w)));
    return __fadd_rn(s_lo, s_hi);
  };

  // Pass 1: read each source k ONCE (caching K<=5 in registers).
  for (u32_t k = 0u; k < K; ++k) {
    float sq = 0.0f;
    float rd = 0.0f;
    if (active) {
      float4 lo, hi;
      if constexpr (AllBf16) {
        const u8_t* p = ink_pick_src8(k, s0, s1, s2, s3, s4, s5, s6, s7);
        const u64_t idx8 =
            (static_cast<u64_t>(row) * params.src_strides[k] >> 3u) + tid;
        const uint4 raw = reinterpret_cast<const uint4*>(p)[idx8];
        if (cache_srcs) {
          switch (k) {
            case 0u: sc.v0 = raw; break;
            case 1u: sc.v1 = raw; break;
            case 2u: sc.v2 = raw; break;
            case 3u: sc.v3 = raw; break;
            default: sc.v4 = raw; break;
          }
        }
        ink_unpack_bf16x8(raw, lo, hi);
      } else {
        ink_bar_read_src8(
            s0, s1, s2, s3, s4, s5, s6, s7, addend, params, k, row, tid, lo, hi);
        if (cache_srcs) {
          switch (k) {
            case 0u: sc.lo0 = lo; sc.hi0 = hi; break;
            case 1u: sc.lo1 = lo; sc.hi1 = hi; break;
            case 2u: sc.lo2 = lo; sc.hi2 = hi; break;
            case 3u: sc.lo3 = lo; sc.hi3 = hi; break;
            default: sc.lo4 = lo; sc.hi4 = hi; break;
          }
        }
      }
      sq = dot8_rn(lo, hi, lo, hi);
      if (K > 1u) {
        rd = dot8_rn(q_lo, q_hi, lo, hi);
      }
    }
    const float ws = ink_warp_sum(sq);
    if (lane == 0u) tg_sq[k][warp] = ws;
    if (K > 1u) {
      const float wd = ink_warp_sum(rd);
      if (lane == 0u) tg_dot[k][warp] = wd;
    }
  }
  __syncthreads();

  if (tid == 0u) {
    for (u32_t k = 0u; k < K; ++k) {
      float s = 0.0f;
#pragma unroll
      for (u32_t w = 0u; w < 9u; ++w) s = __fadd_rn(s, tg_sq[k][w]);
      tg_inv_rms[k] = rsqrtf(__fadd_rn(__fdiv_rn(s, static_cast<float>(D)), params.attn_res_eps));
    }
    if (K == 1u) {
      tg_probs[0] = 1.0f;
    } else {
      float max_s = ink_neg_inf();
      for (u32_t k = 0u; k < K; ++k) {
        float d = 0.0f;
#pragma unroll
        for (u32_t w = 0u; w < 9u; ++w) d = __fadd_rn(d, tg_dot[k][w]);
        const float sc_val = __fmul_rn(d, tg_inv_rms[k]);
        tg_probs[k] = sc_val;
        max_s = fmaxf(max_s, sc_val);
      }
      float denom = 0.0f;
      for (u32_t k = 0u; k < K; ++k) {
        const float e = expf(__fsub_rn(tg_probs[k], max_s));
        tg_probs[k] = e;
        denom = __fadd_rn(denom, e);
      }
      const float inv_denom = __fdiv_rn(1.0f, denom);
      for (u32_t k = 0u; k < K; ++k) {
        tg_probs[k] = __fmul_rn(tg_probs[k], inv_denom);
      }
    }
  }
  __syncthreads();

  // Pass 2: mix from cached registers (0 global source reads for K<=5!).
  float4 y_lo = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  float4 y_hi = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  if (active) {
    for (u32_t k = 0u; k < K; ++k) {
      float4 lo, hi;
      if constexpr (AllBf16) {
        uint4 raw;
        if (cache_srcs) {
          switch (k) {
            case 0u: raw = sc.v0; break;
            case 1u: raw = sc.v1; break;
            case 2u: raw = sc.v2; break;
            case 3u: raw = sc.v3; break;
            default: raw = sc.v4; break;
          }
        } else {
          const u8_t* p = ink_pick_src8(k, s0, s1, s2, s3, s4, s5, s6, s7);
          const u64_t idx8 =
              (static_cast<u64_t>(row) * params.src_strides[k] >> 3u) + tid;
          raw = reinterpret_cast<const uint4*>(p)[idx8];
        }
        ink_unpack_bf16x8(raw, lo, hi);
      } else {
        if (cache_srcs) {
          switch (k) {
            case 0u: lo = sc.lo0; hi = sc.hi0; break;
            case 1u: lo = sc.lo1; hi = sc.hi1; break;
            case 2u: lo = sc.lo2; hi = sc.hi2; break;
            case 3u: lo = sc.lo3; hi = sc.hi3; break;
            default: lo = sc.lo4; hi = sc.hi4; break;
          }
        } else {
          ink_bar_read_src8(
              s0, s1, s2, s3, s4, s5, s6, s7, addend, params, k, row, tid, lo, hi);
        }
      }
      const float ir = tg_inv_rms[k];
      const float pr = tg_probs[k];
      y_lo.x = __fadd_rn(y_lo.x, __fmul_rn(pr, __fmul_rn(lo.x, ir)));
      y_lo.y = __fadd_rn(y_lo.y, __fmul_rn(pr, __fmul_rn(lo.y, ir)));
      y_lo.z = __fadd_rn(y_lo.z, __fmul_rn(pr, __fmul_rn(lo.z, ir)));
      y_lo.w = __fadd_rn(y_lo.w, __fmul_rn(pr, __fmul_rn(lo.w, ir)));
      y_hi.x = __fadd_rn(y_hi.x, __fmul_rn(pr, __fmul_rn(hi.x, ir)));
      y_hi.y = __fadd_rn(y_hi.y, __fmul_rn(pr, __fmul_rn(hi.y, ir)));
      y_hi.z = __fadd_rn(y_hi.z, __fmul_rn(pr, __fmul_rn(hi.z, ir)));
      y_hi.w = __fadd_rn(y_hi.w, __fmul_rn(pr, __fmul_rn(hi.w, ir)));
    }
  }

  const u64_t out_row_base8 = (static_cast<u64_t>(q_idx) * params.rows + row) * D8;
  if (!has_norm) {
    if (active) {
      ink_store_vec8<OutF32>(out, out_row_base8 + tid, y_lo, y_hi);
    }
    return;
  }

  const float msq = active ? dot8_rn(y_lo, y_hi, y_lo, y_hi) : 0.0f;
  const float wms = ink_warp_sum(msq);
  if (lane == 0u) tg_msq[warp] = wms;
  __syncthreads();
  if (tid == 0u) {
    float tot = 0.0f;
#pragma unroll
    for (u32_t w = 0u; w < 9u; ++w) tot = __fadd_rn(tot, tg_msq[w]);
    tg_mix_inv = rsqrtf(__fadd_rn(__fdiv_rn(tot, static_cast<float>(D)), params.norm_eps));
  }
  __syncthreads();
  if (active) {
    const float mir = tg_mix_inv;
    const u64_t w_base8 = weight_bcast ? 0ull : static_cast<u64_t>(q_idx) * D8;
    float4 w_lo, w_hi;
    ink_read_f8(norm_weight, w_base8 + tid, weight_f32, w_lo, w_hi);
    const float4 r_lo = make_float4(
        __fmul_rn(__fmul_rn(y_lo.x, mir), w_lo.x),
        __fmul_rn(__fmul_rn(y_lo.y, mir), w_lo.y),
        __fmul_rn(__fmul_rn(y_lo.z, mir), w_lo.z),
        __fmul_rn(__fmul_rn(y_lo.w, mir), w_lo.w));
    const float4 r_hi = make_float4(
        __fmul_rn(__fmul_rn(y_hi.x, mir), w_hi.x),
        __fmul_rn(__fmul_rn(y_hi.y, mir), w_hi.y),
        __fmul_rn(__fmul_rn(y_hi.z, mir), w_hi.z),
        __fmul_rn(__fmul_rn(y_hi.w, mir), w_hi.w));
    ink_store_vec8<OutF32>(out, out_row_base8 + tid, r_lo, r_hi);
  }
}
)cuda"
R"cuda(
template <bool OutF32, bool Vec4>
__global__ __launch_bounds__(256, 4) void ink2_block_attn_res_cuda(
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
  __shared__ float tg_sq[8][8];
  __shared__ float tg_dot[8][8];
  __shared__ float tg_inv_rms[8];
  __shared__ float tg_probs[8];
  __shared__ float tg_mix_inv;

  const u32_t row = blockIdx.x;
  const u32_t q_idx = blockIdx.y;
  if (row >= params.rows || q_idx >= params.num_queries) {
    return;
  }
  const u32_t tid = threadIdx.x;
  const u32_t lane = tid & 31u;
  const u32_t warp = tid >> 5u;

  const u32_t D = params.dim;
  const u32_t K = params.num_sources;
  const bool has_norm = ((params.flags >> 2u) & 1u) != 0u;
  const u32_t weight_f32 = (params.flags >> 3u) & 1u;
  const bool weight_bcast = ((params.flags >> 4u) & 1u) != 0u;

  if constexpr (Vec4) {
    const u32_t D4 = D >> 2u;
    const bool fast3 = (D4 <= 768u);
    const bool cache_srcs = fast3 && (K <= 2u);

    float4 sc0_0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 sc0_1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 sc0_2 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 sc1_0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 sc1_1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 sc1_2 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    // Compute per-source inv_rms ONCE across all Q queries.
    for (u32_t k = 0u; k < K; ++k) {
      float sq = 0.0f;
      if (fast3) {
        if (tid < D4) {
          const float4 v = ink_bar_read_src4(s0, s1, s2, s3, s4, s5, s6, s7, addend, params, k, row, tid);
          if (cache_srcs) { if (k == 0u) sc0_0 = v; else sc1_0 = v; }
          sq = __fadd_rn(sq, __fadd_rn(__fadd_rn(__fmul_rn(v.x, v.x), __fmul_rn(v.y, v.y)),
                                       __fadd_rn(__fmul_rn(v.z, v.z), __fmul_rn(v.w, v.w))));
        }
        if (tid + 256u < D4) {
          const float4 v = ink_bar_read_src4(s0, s1, s2, s3, s4, s5, s6, s7, addend, params, k, row, tid + 256u);
          if (cache_srcs) { if (k == 0u) sc0_1 = v; else sc1_1 = v; }
          sq = __fadd_rn(sq, __fadd_rn(__fadd_rn(__fmul_rn(v.x, v.x), __fmul_rn(v.y, v.y)),
                                       __fadd_rn(__fmul_rn(v.z, v.z), __fmul_rn(v.w, v.w))));
        }
        if (tid + 512u < D4) {
          const float4 v = ink_bar_read_src4(s0, s1, s2, s3, s4, s5, s6, s7, addend, params, k, row, tid + 512u);
          if (cache_srcs) { if (k == 0u) sc0_2 = v; else sc1_2 = v; }
          sq = __fadd_rn(sq, __fadd_rn(__fadd_rn(__fmul_rn(v.x, v.x), __fmul_rn(v.y, v.y)),
                                       __fadd_rn(__fmul_rn(v.z, v.z), __fmul_rn(v.w, v.w))));
        }
      } else {
        for (u32_t i4 = tid; i4 < D4; i4 += kThreads) {
          const float4 v = ink_bar_read_src4(s0, s1, s2, s3, s4, s5, s6, s7, addend, params, k, row, i4);
          sq = __fadd_rn(sq, __fadd_rn(__fadd_rn(__fmul_rn(v.x, v.x), __fmul_rn(v.y, v.y)),
                                       __fadd_rn(__fmul_rn(v.z, v.z), __fmul_rn(v.w, v.w))));
        }
      }
      const float ws = ink_warp_sum(sq);
      if (lane == 0u) tg_sq[k][warp] = ws;
    }
    __syncthreads();

    if (tid < K) {
      float s = 0.0f;
#pragma unroll
      for (u32_t w = 0u; w < 8u; ++w) s = __fadd_rn(s, tg_sq[tid][w]);
      tg_inv_rms[tid] = rsqrtf(__fadd_rn(__fdiv_rn(s, static_cast<float>(D)), params.attn_res_eps));
    }
    __syncthreads();

    const float4* q4_row = reinterpret_cast<const float4*>(queries) + static_cast<u64_t>(q_idx) * D4;

    if (K > 1u) {
      for (u32_t k = 0u; k < K; ++k) {
        float rd = 0.0f;
        if (fast3) {
          if (tid < D4) {
            const float4 v = cache_srcs
                ? ((k == 0u) ? sc0_0 : sc1_0)
                : ink_bar_read_src4(s0, s1, s2, s3, s4, s5, s6, s7, addend, params, k, row, tid);
            const float4 qv = q4_row[tid];
            rd = __fadd_rn(rd, __fadd_rn(__fadd_rn(__fmul_rn(qv.x, v.x), __fmul_rn(qv.y, v.y)),
                                         __fadd_rn(__fmul_rn(qv.z, v.z), __fmul_rn(qv.w, v.w))));
          }
          if (tid + 256u < D4) {
            const float4 v = cache_srcs
                ? ((k == 0u) ? sc0_1 : sc1_1)
                : ink_bar_read_src4(s0, s1, s2, s3, s4, s5, s6, s7, addend, params, k, row, tid + 256u);
            const float4 qv = q4_row[tid + 256u];
            rd = __fadd_rn(rd, __fadd_rn(__fadd_rn(__fmul_rn(qv.x, v.x), __fmul_rn(qv.y, v.y)),
                                         __fadd_rn(__fmul_rn(qv.z, v.z), __fmul_rn(qv.w, v.w))));
          }
          if (tid + 512u < D4) {
            const float4 v = cache_srcs
                ? ((k == 0u) ? sc0_2 : sc1_2)
                : ink_bar_read_src4(s0, s1, s2, s3, s4, s5, s6, s7, addend, params, k, row, tid + 512u);
            const float4 qv = q4_row[tid + 512u];
            rd = __fadd_rn(rd, __fadd_rn(__fadd_rn(__fmul_rn(qv.x, v.x), __fmul_rn(qv.y, v.y)),
                                         __fadd_rn(__fmul_rn(qv.z, v.z), __fmul_rn(qv.w, v.w))));
          }
        } else {
          for (u32_t i4 = tid; i4 < D4; i4 += kThreads) {
            const float4 v = ink_bar_read_src4(s0, s1, s2, s3, s4, s5, s6, s7, addend, params, k, row, i4);
            const float4 qv = q4_row[i4];
            rd = __fadd_rn(rd, __fadd_rn(__fadd_rn(__fmul_rn(qv.x, v.x), __fmul_rn(qv.y, v.y)),
                                         __fadd_rn(__fmul_rn(qv.z, v.z), __fmul_rn(qv.w, v.w))));
          }
        }
        const float wd = ink_warp_sum(rd);
        if (lane == 0u) tg_dot[k][warp] = wd;
      }
      __syncthreads();
    }

    if (tid == 0u) {
      if (K == 1u) {
        tg_probs[0] = 1.0f;
      } else {
        float max_s = ink_neg_inf();
        for (u32_t k = 0u; k < K; ++k) {
          float d = 0.0f;
#pragma unroll
          for (u32_t w = 0u; w < 8u; ++w) d = __fadd_rn(d, tg_dot[k][w]);
          const float sc = __fmul_rn(d, tg_inv_rms[k]);
          tg_probs[k] = sc;
          max_s = fmaxf(max_s, sc);
        }
        float denom = 0.0f;
        for (u32_t k = 0u; k < K; ++k) {
          const float e = expf(__fsub_rn(tg_probs[k], max_s));
          tg_probs[k] = e;
          denom = __fadd_rn(denom, e);
        }
        const float inv_denom = __fdiv_rn(1.0f, denom);
        for (u32_t k = 0u; k < K; ++k) {
          tg_probs[k] = __fmul_rn(tg_probs[k], inv_denom);
        }
      }
    }
    __syncthreads();

    const u64_t out_row_base = (static_cast<u64_t>(q_idx) * params.rows + row) * D4;
)cuda"
R"cuda(
    if (fast3) {
      float4 y0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      float4 y1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      float4 y2 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      for (u32_t k = 0u; k < K; ++k) {
        const float ir = tg_inv_rms[k];
        const float pr = tg_probs[k];
        if (tid < D4) {
          const float4 raw_v = cache_srcs
              ? ((k == 0u) ? sc0_0 : sc1_0)
              : ink_bar_read_src4(s0, s1, s2, s3, s4, s5, s6, s7, addend, params, k, row, tid);
          y0.x = __fadd_rn(y0.x, __fmul_rn(pr, __fmul_rn(raw_v.x, ir)));
          y0.y = __fadd_rn(y0.y, __fmul_rn(pr, __fmul_rn(raw_v.y, ir)));
          y0.z = __fadd_rn(y0.z, __fmul_rn(pr, __fmul_rn(raw_v.z, ir)));
          y0.w = __fadd_rn(y0.w, __fmul_rn(pr, __fmul_rn(raw_v.w, ir)));
        }
        if (tid + 256u < D4) {
          const float4 raw_v = cache_srcs
              ? ((k == 0u) ? sc0_1 : sc1_1)
              : ink_bar_read_src4(s0, s1, s2, s3, s4, s5, s6, s7, addend, params, k, row, tid + 256u);
          y1.x = __fadd_rn(y1.x, __fmul_rn(pr, __fmul_rn(raw_v.x, ir)));
          y1.y = __fadd_rn(y1.y, __fmul_rn(pr, __fmul_rn(raw_v.y, ir)));
          y1.z = __fadd_rn(y1.z, __fmul_rn(pr, __fmul_rn(raw_v.z, ir)));
          y1.w = __fadd_rn(y1.w, __fmul_rn(pr, __fmul_rn(raw_v.w, ir)));
        }
        if (tid + 512u < D4) {
          const float4 raw_v = cache_srcs
              ? ((k == 0u) ? sc0_2 : sc1_2)
              : ink_bar_read_src4(s0, s1, s2, s3, s4, s5, s6, s7, addend, params, k, row, tid + 512u);
          y2.x = __fadd_rn(y2.x, __fmul_rn(pr, __fmul_rn(raw_v.x, ir)));
          y2.y = __fadd_rn(y2.y, __fmul_rn(pr, __fmul_rn(raw_v.y, ir)));
          y2.z = __fadd_rn(y2.z, __fmul_rn(pr, __fmul_rn(raw_v.z, ir)));
          y2.w = __fadd_rn(y2.w, __fmul_rn(pr, __fmul_rn(raw_v.w, ir)));
        }
      }
      if (!has_norm) {
        if (tid < D4) ink_store_vec4<OutF32>(out, out_row_base + tid, y0);
        if (tid + 256u < D4) ink_store_vec4<OutF32>(out, out_row_base + tid + 256u, y1);
        if (tid + 512u < D4) ink_store_vec4<OutF32>(out, out_row_base + tid + 512u, y2);
        return;
      }
      float msq = 0.0f;
      if (tid < D4) {
        msq = __fadd_rn(msq, __fadd_rn(__fadd_rn(__fmul_rn(y0.x, y0.x), __fmul_rn(y0.y, y0.y)),
                                       __fadd_rn(__fmul_rn(y0.z, y0.z), __fmul_rn(y0.w, y0.w))));
      }
      if (tid + 256u < D4) {
        msq = __fadd_rn(msq, __fadd_rn(__fadd_rn(__fmul_rn(y1.x, y1.x), __fmul_rn(y1.y, y1.y)),
                                       __fadd_rn(__fmul_rn(y1.z, y1.z), __fmul_rn(y1.w, y1.w))));
      }
      if (tid + 512u < D4) {
        msq = __fadd_rn(msq, __fadd_rn(__fadd_rn(__fmul_rn(y2.x, y2.x), __fmul_rn(y2.y, y2.y)),
                                       __fadd_rn(__fmul_rn(y2.z, y2.z), __fmul_rn(y2.w, y2.w))));
      }
      const float wms = ink_warp_sum(msq);
      if (lane == 0u) tg_sq[0][warp] = wms;
      __syncthreads();
      if (tid == 0u) {
        float tot = 0.0f;
#pragma unroll
        for (u32_t w = 0u; w < 8u; ++w) tot = __fadd_rn(tot, tg_sq[0][w]);
        tg_mix_inv = rsqrtf(__fadd_rn(__fdiv_rn(tot, static_cast<float>(D)), params.norm_eps));
      }
      __syncthreads();
      const float mir = tg_mix_inv;
      const u64_t w_base = weight_bcast ? 0ull : static_cast<u64_t>(q_idx) * D4;
      if (tid < D4) {
        const float4 w = ink_read_f4(norm_weight, w_base + tid, weight_f32);
        ink_store_vec4<OutF32>(out, out_row_base + tid, make_float4(
            __fmul_rn(__fmul_rn(y0.x, mir), w.x), __fmul_rn(__fmul_rn(y0.y, mir), w.y),
            __fmul_rn(__fmul_rn(y0.z, mir), w.z), __fmul_rn(__fmul_rn(y0.w, mir), w.w)));
      }
      if (tid + 256u < D4) {
        const float4 w = ink_read_f4(norm_weight, w_base + tid + 256u, weight_f32);
        ink_store_vec4<OutF32>(out, out_row_base + tid + 256u, make_float4(
            __fmul_rn(__fmul_rn(y1.x, mir), w.x), __fmul_rn(__fmul_rn(y1.y, mir), w.y),
            __fmul_rn(__fmul_rn(y1.z, mir), w.z), __fmul_rn(__fmul_rn(y1.w, mir), w.w)));
      }
      if (tid + 512u < D4) {
        const float4 w = ink_read_f4(norm_weight, w_base + tid + 512u, weight_f32);
        ink_store_vec4<OutF32>(out, out_row_base + tid + 512u, make_float4(
            __fmul_rn(__fmul_rn(y2.x, mir), w.x), __fmul_rn(__fmul_rn(y2.y, mir), w.y),
            __fmul_rn(__fmul_rn(y2.z, mir), w.z), __fmul_rn(__fmul_rn(y2.w, mir), w.w)));
      }
      return;
    }

    // Large-D Vec4 fallback (D > 3072)
    if (!has_norm) {
      for (u32_t i4 = tid; i4 < D4; i4 += kThreads) {
        float4 mv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (u32_t k = 0u; k < K; ++k) {
          const float4 raw_v = ink_bar_read_src4(s0, s1, s2, s3, s4, s5, s6, s7, addend, params, k, row, i4);
          const float ir = tg_inv_rms[k];
          const float pr = tg_probs[k];
          mv.x = __fadd_rn(mv.x, __fmul_rn(pr, __fmul_rn(raw_v.x, ir)));
          mv.y = __fadd_rn(mv.y, __fmul_rn(pr, __fmul_rn(raw_v.y, ir)));
          mv.z = __fadd_rn(mv.z, __fmul_rn(pr, __fmul_rn(raw_v.z, ir)));
          mv.w = __fadd_rn(mv.w, __fmul_rn(pr, __fmul_rn(raw_v.w, ir)));
        }
        ink_store_vec4<OutF32>(out, out_row_base + i4, mv);
      }
      return;
    }
    float msq = 0.0f;
    for (u32_t i4 = tid; i4 < D4; i4 += kThreads) {
      float4 mv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      for (u32_t k = 0u; k < K; ++k) {
        const float4 raw_v = ink_bar_read_src4(s0, s1, s2, s3, s4, s5, s6, s7, addend, params, k, row, i4);
        const float ir = tg_inv_rms[k];
        const float pr = tg_probs[k];
        mv.x = __fadd_rn(mv.x, __fmul_rn(pr, __fmul_rn(raw_v.x, ir)));
        mv.y = __fadd_rn(mv.y, __fmul_rn(pr, __fmul_rn(raw_v.y, ir)));
        mv.z = __fadd_rn(mv.z, __fmul_rn(pr, __fmul_rn(raw_v.z, ir)));
        mv.w = __fadd_rn(mv.w, __fmul_rn(pr, __fmul_rn(raw_v.w, ir)));
      }
      msq = __fadd_rn(msq, __fadd_rn(__fadd_rn(__fmul_rn(mv.x, mv.x), __fmul_rn(mv.y, mv.y)),
                                     __fadd_rn(__fmul_rn(mv.z, mv.z), __fmul_rn(mv.w, mv.w))));
    }
    const float wms = ink_warp_sum(msq);
    if (lane == 0u) tg_sq[0][warp] = wms;
    __syncthreads();
    if (tid == 0u) {
      float tot = 0.0f;
#pragma unroll
      for (u32_t w = 0u; w < 8u; ++w) tot = __fadd_rn(tot, tg_sq[0][w]);
      tg_mix_inv = rsqrtf(__fadd_rn(__fdiv_rn(tot, static_cast<float>(D)), params.norm_eps));
    }
    __syncthreads();
    const float mir = tg_mix_inv;
    const u64_t w_base = weight_bcast ? 0ull : static_cast<u64_t>(q_idx) * D4;
    for (u32_t i4 = tid; i4 < D4; i4 += kThreads) {
      float4 mv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      for (u32_t k = 0u; k < K; ++k) {
        const float4 raw_v = ink_bar_read_src4(s0, s1, s2, s3, s4, s5, s6, s7, addend, params, k, row, i4);
        const float ir = tg_inv_rms[k];
        const float pr = tg_probs[k];
        mv.x = __fadd_rn(mv.x, __fmul_rn(pr, __fmul_rn(raw_v.x, ir)));
        mv.y = __fadd_rn(mv.y, __fmul_rn(pr, __fmul_rn(raw_v.y, ir)));
        mv.z = __fadd_rn(mv.z, __fmul_rn(pr, __fmul_rn(raw_v.z, ir)));
        mv.w = __fadd_rn(mv.w, __fmul_rn(pr, __fmul_rn(raw_v.w, ir)));
      }
      const float4 w = ink_read_f4(norm_weight, w_base + i4, weight_f32);
      ink_store_vec4<OutF32>(out, out_row_base + i4, make_float4(
          __fmul_rn(__fmul_rn(mv.x, mir), w.x), __fmul_rn(__fmul_rn(mv.y, mir), w.y),
          __fmul_rn(__fmul_rn(mv.z, mir), w.z), __fmul_rn(__fmul_rn(mv.w, mir), w.w)));
    }
  } else {
)cuda"
R"cuda(
  // Scalar path (Vec4 = false: arbitrary dim / unaligned / non-multiple-of-4 strides)
  for (u32_t k = 0u; k < K; ++k) {
    float sq = 0.0f;
    for (u32_t i = tid; i < D; i += kThreads) {
      const float v = ink_bar_read_src(s0, s1, s2, s3, s4, s5, s6, s7, addend, params, k, row, i);
      sq = __fadd_rn(sq, __fmul_rn(v, v));
    }
    const float ws = ink_warp_sum(sq);
    if (lane == 0u) tg_sq[k][warp] = ws;
  }
  __syncthreads();

  if (tid < K) {
    float s = 0.0f;
#pragma unroll
    for (u32_t w = 0u; w < 8u; ++w) s = __fadd_rn(s, tg_sq[tid][w]);
    tg_inv_rms[tid] = rsqrtf(__fadd_rn(__fdiv_rn(s, static_cast<float>(D)), params.attn_res_eps));
  }
  __syncthreads();

  const float* q_row = queries + static_cast<u64_t>(q_idx) * D;
  if (K > 1u) {
    for (u32_t k = 0u; k < K; ++k) {
      float rd = 0.0f;
      for (u32_t i = tid; i < D; i += kThreads) {
        const float v = ink_bar_read_src(s0, s1, s2, s3, s4, s5, s6, s7, addend, params, k, row, i);
        rd = __fadd_rn(rd, __fmul_rn(q_row[i], v));
      }
      const float wd = ink_warp_sum(rd);
      if (lane == 0u) tg_dot[k][warp] = wd;
    }
    __syncthreads();
  }

  if (tid == 0u) {
    if (K == 1u) {
      tg_probs[0] = 1.0f;
    } else {
      float max_s = ink_neg_inf();
      for (u32_t k = 0u; k < K; ++k) {
        float d = 0.0f;
#pragma unroll
        for (u32_t w = 0u; w < 8u; ++w) d = __fadd_rn(d, tg_dot[k][w]);
        const float sc = __fmul_rn(d, tg_inv_rms[k]);
        tg_probs[k] = sc;
        max_s = fmaxf(max_s, sc);
      }
      float denom = 0.0f;
      for (u32_t k = 0u; k < K; ++k) {
        const float e = expf(__fsub_rn(tg_probs[k], max_s));
        tg_probs[k] = e;
        denom = __fadd_rn(denom, e);
      }
      const float inv_denom = __fdiv_rn(1.0f, denom);
      for (u32_t k = 0u; k < K; ++k) {
        tg_probs[k] = __fmul_rn(tg_probs[k], inv_denom);
      }
    }
  }
  __syncthreads();

  const u64_t out_row_base = (static_cast<u64_t>(q_idx) * params.rows + row) * D;
  if (!has_norm) {
    for (u32_t i = tid; i < D; i += kThreads) {
      float mv = 0.0f;
      for (u32_t k = 0u; k < K; ++k) {
        const float vk = __fmul_rn(
            ink_bar_read_src(s0, s1, s2, s3, s4, s5, s6, s7, addend, params, k, row, i),
            tg_inv_rms[k]);
        mv = __fadd_rn(mv, __fmul_rn(tg_probs[k], vk));
      }
      ink_store_elem<OutF32>(out, out_row_base + i, mv);
    }
    return;
  }

  float msq = 0.0f;
  for (u32_t i = tid; i < D; i += kThreads) {
    float mv = 0.0f;
    for (u32_t k = 0u; k < K; ++k) {
      const float vk = __fmul_rn(
          ink_bar_read_src(s0, s1, s2, s3, s4, s5, s6, s7, addend, params, k, row, i),
          tg_inv_rms[k]);
      mv = __fadd_rn(mv, __fmul_rn(tg_probs[k], vk));
    }
    msq = __fadd_rn(msq, __fmul_rn(mv, mv));
  }
  const float wms = ink_warp_sum(msq);
  if (lane == 0u) tg_sq[0][warp] = wms;
  __syncthreads();
  if (tid == 0u) {
    float tot = 0.0f;
#pragma unroll
    for (u32_t w = 0u; w < 8u; ++w) tot = __fadd_rn(tot, tg_sq[0][w]);
    tg_mix_inv = rsqrtf(__fadd_rn(__fdiv_rn(tot, static_cast<float>(D)), params.norm_eps));
  }
  __syncthreads();

  const float mir = tg_mix_inv;
  const u64_t w_base = weight_bcast ? 0ull : static_cast<u64_t>(q_idx) * D;
  for (u32_t i = tid; i < D; i += kThreads) {
    float mv = 0.0f;
    for (u32_t k = 0u; k < K; ++k) {
      const float vk = __fmul_rn(
          ink_bar_read_src(s0, s1, s2, s3, s4, s5, s6, s7, addend, params, k, row, i),
          tg_inv_rms[k]);
      mv = __fadd_rn(mv, __fmul_rn(tg_probs[k], vk));
    }
    const float w = ink_read_f32(norm_weight, w_base + i, weight_f32);
    ink_store_elem<OutF32>(out, out_row_base + i, __fmul_rn(__fmul_rn(mv, mir), w));
  }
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
R"cuda(
// ============================================================================
// 15. ink2_oproj_sconv_k4_ragged_cuda (Single-Kernel Fused o_proj + Static k=4
//     Ragged/Tree ShortConv + Optional FP32/BF16 Residual + Optional Tape)
//     Supports BF16 dense (IS_Q8=false) and SymQ8 (IS_Q8=true, U32^0x80 or I8,
//     F16/BF16/F32 scales), T <= 32, num_seqs in 1..=4, zero proj_out DRAM!
// Grid: dim3(out_dim / 16, 1, 1), Block: dim3(32, 8, 1) (256 threads)
// Requires ptx_helpers.cu.inc prepended before this file.
// ============================================================================
struct Ink2OProjSconvRaggedParams {
  u32_t seq_len;
  u32_t out_dim;
  u32_t in_dim;
  u32_t num_seqs;
  u32_t packed_hist;
  u32_t res_a_stride;
  u32_t flags;
  u32_t hist_f32_mask;
};

__device__ __forceinline__ float ink_f16_to_f32(u16_t bits) {
  float out;
  asm("cvt.f32.f16 %0, %1;" : "=f"(out) : "h"(bits));
  return out;
}

__device__ __forceinline__ u32_t ink_s8x2_to_bf16x2(i8_t s0, i8_t s1) {
  // Every int8 in [-128, 127] is exact in BF16 (low 16 bits of IEEE FP32 are 0).
  const u32_t b0 = __float_as_uint(static_cast<float>(s0)) >> 16;
  const u32_t b1 = __float_as_uint(static_cast<float>(s1)) & 0xffff0000u;
  return b0 | b1;
}

template <bool IS_Q8, int T_TILES>
__global__ __launch_bounds__(256, 3) void ink2_oproj_sconv_k4_ragged_cuda(
    const u16_t* __restrict__ y_in,
    const void* __restrict__ weight_raw,
    const u8_t* __restrict__ scales_raw,
    const u8_t* __restrict__ conv_w_raw,
    const i32_t* __restrict__ cu_seqlens,
    const u8_t* __restrict__ res_a_raw,
    const u8_t* __restrict__ h0,
    const u8_t* __restrict__ h1,
    const u8_t* __restrict__ h2,
    const u8_t* __restrict__ h3,
    const u32_t* __restrict__ tree_rows,
    u16_t* __restrict__ out_y,
    u16_t* __restrict__ out_hist,
    u16_t* __restrict__ out_tape,
    Ink2OProjSconvRaggedParams params) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
  const u32_t T = params.seq_len;
  const u32_t C = params.out_dim;
  const u32_t K = params.in_dim;
  const u32_t col0 = blockIdx.x * 16u;
  if (col0 >= C) {
    return;
  }

  const u32_t lane = threadIdx.x;
  const u32_t warp = threadIdx.y;
  const u32_t tid = warp * 32u + lane;
  const u32_t g = lane >> 2;
  const u32_t t_in_g = lane & 3u;

  struct StageOProj {
    alignas(16) uint4 w[16][17];
    alignas(16) u32_t sc[IS_Q8 ? 16 : 1][8];
  };
  union SharedOProj {
    StageOProj pipe[2];
    float red[8][T_TILES * 8][17];
  };
  __shared__ SharedOProj smem;
  __shared__ u16_t s_proj[32][16];
  __shared__ float s_hist[4][3][16];
  __shared__ i32_t s_cu[5];

  const u32_t scales_dt = (params.flags >> 6u) & 3u;
  const u32_t xor_mask = ((params.flags >> 5u) & 1u) != 0u ? 0u : 0x80808080u;
  const u32_t num_grps = K >> 5;
  const u32_t num_k16 = K >> 4;
  const u32_t k_u4 = IS_Q8 ? (K >> 4) : (K >> 3);
  const u32_t num_chunks = (k_u4 + 15u) >> 4;

  const uint4* w_u4 = reinterpret_cast<const uint4*>(weight_raw);
  const u32_t r_ld = tid >> 4;
  const u32_t c_ld = tid & 15u;

  auto load_chunk = [&](int st, u32_t chunk) {
    const u32_t gc = chunk * 16u + c_ld;
    const bool valid_w = (gc < k_u4);
    ptx_cp_async16_cg_zfill(
        &smem.pipe[st].w[r_ld][c_ld],
        w_u4 + static_cast<u64_t>(col0 + r_ld) * k_u4 + (valid_w ? gc : 0u),
        valid_w);
    if constexpr (IS_Q8) {
      if (scales_dt == 0u) {
        if (tid < 128u) {
          const u32_t sr = tid >> 3;
          const u32_t sg = tid & 7u;
          const u32_t g_idx = chunk * 8u + sg;
          if (g_idx < num_grps) {
            ptx_cp_async4_ca(
                &smem.pipe[st].sc[sr][sg],
                reinterpret_cast<const u32_t*>(scales_raw) +
                    static_cast<u64_t>(col0 + sr) * num_grps + g_idx);
          }
        }
      } else if ((num_grps & 7u) == 0u) {
        if (tid < 16u) {
          ptx_cp_async16_cg(
              smem.pipe[st].sc[tid],
              reinterpret_cast<const uint4*>(scales_raw) +
                  static_cast<u64_t>(col0 + tid) * (num_grps >> 3) + chunk);
        }
      } else if (tid < 128u) {
        const u32_t sr = tid >> 3;
        const u32_t sg = tid & 7u;
        const u32_t g_idx = chunk * 8u + sg;
        reinterpret_cast<u16_t*>(smem.pipe[st].sc[sr])[sg] = (g_idx < num_grps)
            ? reinterpret_cast<const u16_t*>(scales_raw)[
                  static_cast<u64_t>(col0 + sr) * num_grps + g_idx]
            : 0u;
      }
    }
    ptx_cp_commit();
  };

  float acc[T_TILES][4];
#pragma unroll
  for (int mt = 0; mt < T_TILES; ++mt) {
    acc[mt][0] = 0.0f;
    acc[mt][1] = 0.0f;
    acc[mt][2] = 0.0f;
    acc[mt][3] = 0.0f;
  }

  const uint4* x_u4 = reinterpret_cast<const uint4*>(y_in);
  const uint2* x_u2 = reinterpret_cast<const uint2*>(y_in);
  const u64_t x_stride_u4 = static_cast<u64_t>(K >> 3);
  const u64_t x_stride_u2 = static_cast<u64_t>(K >> 2);

  if (num_chunks > 0u) {
    load_chunk(0, 0u);
  }
#pragma unroll 1
  for (u32_t chunk = 0u; chunk < num_chunks; ++chunk) {
    const int cur = static_cast<int>(chunk & 1u);
    const int nxt = cur ^ 1;
    if (chunk + 1u < num_chunks) {
      load_chunk(nxt, chunk + 1u);
      ptx_cp_wait<1>();
    } else {
      ptx_cp_wait<0>();
    }
    __syncthreads();

    if constexpr (IS_Q8) {
      const u32_t grp32 = chunk * 8u + warp;
      if (grp32 < num_grps) {
        const uint2 w0 = reinterpret_cast<const uint2*>(&smem.pipe[cur].w[g][warp * 2u])[t_in_g];
        const uint2 w1 = reinterpret_cast<const uint2*>(&smem.pipe[cur].w[g + 8u][warp * 2u])[t_in_g];
        const u32_t u00 = w0.x ^ xor_mask;
        const u32_t u01 = w0.y ^ xor_mask;
        const u32_t u10 = w1.x ^ xor_mask;
        const u32_t u11 = w1.y ^ xor_mask;

        const u32_t a0_0 = ink_s8x2_to_bf16x2(static_cast<i8_t>(u00), static_cast<i8_t>(u00 >> 8));
        const u32_t a0_1 = ink_s8x2_to_bf16x2(static_cast<i8_t>(u00 >> 16), static_cast<i8_t>(u00 >> 24));
        const u32_t a0_2 = ink_s8x2_to_bf16x2(static_cast<i8_t>(u01), static_cast<i8_t>(u01 >> 8));
        const u32_t a0_3 = ink_s8x2_to_bf16x2(static_cast<i8_t>(u01 >> 16), static_cast<i8_t>(u01 >> 24));

        const u32_t a1_0 = ink_s8x2_to_bf16x2(static_cast<i8_t>(u10), static_cast<i8_t>(u10 >> 8));
        const u32_t a1_1 = ink_s8x2_to_bf16x2(static_cast<i8_t>(u10 >> 16), static_cast<i8_t>(u10 >> 24));
        const u32_t a1_2 = ink_s8x2_to_bf16x2(static_cast<i8_t>(u11), static_cast<i8_t>(u11 >> 8));
        const u32_t a1_3 = ink_s8x2_to_bf16x2(static_cast<i8_t>(u11 >> 16), static_cast<i8_t>(u11 >> 24));

        float sc0, sc1;
        if (scales_dt == 0u) {
          sc0 = reinterpret_cast<const float*>(smem.pipe[cur].sc[g])[warp];
          sc1 = reinterpret_cast<const float*>(smem.pipe[cur].sc[g + 8u])[warp];
        } else if (scales_dt == 1u) {
          sc0 = ink_bf16_to_f32(reinterpret_cast<const u16_t*>(smem.pipe[cur].sc[g])[warp]);
          sc1 = ink_bf16_to_f32(reinterpret_cast<const u16_t*>(smem.pipe[cur].sc[g + 8u])[warp]);
        } else {
          sc0 = ink_f16_to_f32(reinterpret_cast<const u16_t*>(smem.pipe[cur].sc[g])[warp]);
          sc1 = ink_f16_to_f32(reinterpret_cast<const u16_t*>(smem.pipe[cur].sc[g + 8u])[warp]);
        }

#pragma unroll
        for (int mt = 0; mt < T_TILES; ++mt) {
          const u32_t tok = static_cast<u32_t>(mt) * 8u + g;
          const uint4 xv = (tok < T)
              ? x_u4[static_cast<u64_t>(tok) * x_stride_u4 + grp32 * 4u + t_in_g]
              : make_uint4(0u, 0u, 0u, 0u);
          float d0, d1, d2, d3;
          ptx_mma_m16n8k16_bf16_z(d0, d1, d2, d3, a0_0, a1_0, a0_1, a1_1, xv.x, xv.y);
          ptx_mma_m16n8k16_bf16(d0, d1, d2, d3, a0_2, a1_2, a0_3, a1_3, xv.z, xv.w);
          acc[mt][0] = fmaf(sc0, d0, acc[mt][0]);
          acc[mt][1] = fmaf(sc0, d1, acc[mt][1]);
          acc[mt][2] = fmaf(sc1, d2, acc[mt][2]);
          acc[mt][3] = fmaf(sc1, d3, acc[mt][3]);
        }
      }
    } else {
      const u32_t k16 = chunk * 8u + warp;
      if (k16 < num_k16) {
        const uint2 w0 = reinterpret_cast<const uint2*>(&smem.pipe[cur].w[g][warp * 2u])[t_in_g];
        const uint2 w1 = reinterpret_cast<const uint2*>(&smem.pipe[cur].w[g + 8u][warp * 2u])[t_in_g];
#pragma unroll
        for (int mt = 0; mt < T_TILES; ++mt) {
          const u32_t tok = static_cast<u32_t>(mt) * 8u + g;
          const uint2 xv = (tok < T)
              ? x_u2[static_cast<u64_t>(tok) * x_stride_u2 + k16 * 4u + t_in_g]
              : make_uint2(0u, 0u);
          ptx_mma_m16n8k16_bf16(
              acc[mt][0], acc[mt][1], acc[mt][2], acc[mt][3],
              w0.x, w1.x, w0.y, w1.y, xv.x, xv.y);
        }
      }
    }
    __syncthreads();
  }

  // Stage warp partials into smem.red and stage cu_seqlens / histories in parallel.
#pragma unroll
  for (int mt = 0; mt < T_TILES; ++mt) {
    const u32_t row_base = static_cast<u32_t>(mt) * 8u;
    smem.red[warp][row_base + 2u * t_in_g][g] = acc[mt][0];
    smem.red[warp][row_base + 2u * t_in_g + 1u][g] = acc[mt][1];
    smem.red[warp][row_base + 2u * t_in_g][g + 8u] = acc[mt][2];
    smem.red[warp][row_base + 2u * t_in_g + 1u][g + 8u] = acc[mt][3];
  }
  if (tid <= params.num_seqs) {
    s_cu[tid] = (params.num_seqs > 1u && cu_seqlens != nullptr)
        ? cu_seqlens[tid]
        : (tid == 0u ? 0 : static_cast<i32_t>(T));
  }
  const u32_t lc = tid & 15u;
  const u32_t w_id = tid >> 4;
  const u32_t ch = col0 + lc;
  if (w_id < params.num_seqs * 3u) {
    const u32_t s = w_id / 3u;
    const u32_t r = w_id - s * 3u;
    const u8_t* h_ptr;
    u64_t h_base;
    u32_t h_f32;
    if (params.packed_hist != 0u) {
      h_ptr = h0;
      h_base = static_cast<u64_t>(s) * 3ull * static_cast<u64_t>(C);
      h_f32 = params.hist_f32_mask & 1u;
    } else {
      h_ptr = (s == 0u) ? h0 : (s == 1u) ? h1 : (s == 2u) ? h2 : h3;
      h_base = 0ull;
      h_f32 = (params.hist_f32_mask >> s) & 1u;
    }
    s_hist[s][r][lc] =
        ink_read_f32(h_ptr, h_base + static_cast<u64_t>(r) * C + ch, h_f32);
  }
  __syncthreads();

  // Reduce 8 warps into s_proj[T][16] BF16 (+ optional pre-conv tape write).
  const bool emit_tape = ((params.flags >> 4u) & 1u) != 0u;
  for (u32_t tok = w_id; tok < T; tok += 16u) {
    const float s01 = (smem.red[0][tok][lc] + smem.red[1][tok][lc]) +
                      (smem.red[2][tok][lc] + smem.red[3][tok][lc]);
    const float s23 = (smem.red[4][tok][lc] + smem.red[5][tok][lc]) +
                      (smem.red[6][tok][lc] + smem.red[7][tok][lc]);
    const u16_t bf = ink_f32_to_bf16(s01 + s23);
    s_proj[tok][lc] = bf;
    if (emit_tape) {
      out_tape[static_cast<u64_t>(tok) * C + ch] = bf;
    }
  }
  __syncthreads();

  // Phase 3: Static k=4 ragged/tree ShortConv + optional residual + history
  // directly from SMEM (zero proj_out DRAM round-trip!).
  const u32_t w_f32 = params.flags & 1u;
  const bool has_res_a = ((params.flags >> 1u) & 1u) != 0u;
  const u32_t ra_f32 = (params.flags >> 2u) & 1u;
  const u32_t has_tree = (params.flags >> 3u) & 1u;
  const u64_t cw_base = static_cast<u64_t>(ch) * 4ull;
  const float cw3 = ink_read_f32(conv_w_raw, cw_base + 0ull, w_f32);
  const float cw2 = ink_read_f32(conv_w_raw, cw_base + 1ull, w_f32);
  const float cw1 = ink_read_f32(conv_w_raw, cw_base + 2ull, w_f32);
  const float cw0 = ink_read_f32(conv_w_raw, cw_base + 3ull, w_f32);

  for (u32_t tok = w_id; tok < T; tok += 16u) {
    u32_t seq_idx = 0u;
    if (params.num_seqs > 1u) {
      for (u32_t s = 1u; s < params.num_seqs; ++s) {
        if (static_cast<i32_t>(tok) >= s_cu[s]) {
          seq_idx = s;
        }
      }
    }
    const u32_t seq_start = static_cast<u32_t>(s_cu[seq_idx]);
    const u32_t seq_end = static_cast<u32_t>(s_cu[seq_idx + 1u]);
    const u32_t local_t = tok - seq_start;
    const u32_t seq_t_len = seq_end - seq_start;

    const uint4 taps = ink_sconv_tap_indices(local_t, has_tree, tree_rows, tok);
    auto read_full = [&](u32_t idx) -> float {
      if (idx < 3u) {
        return s_hist[seq_idx][idx][lc];
      }
      return ink_bf16_to_f32(s_proj[seq_start + (idx - 3u)][lc]);
    };
    const float x3 = read_full(taps.x);
    const float x2 = read_full(taps.y);
    const float x1 = read_full(taps.z);
    const float x0 = read_full(taps.w);

    const float conv_acc = ink_sconv_eval_acc(x0, x1, x2, x3, cw0, cw1, cw2, cw3);
    const float conv_val = ink_round_as<false>(__fmul_rn(conv_acc, 0.44721359549995793f));
    const u64_t y_idx = static_cast<u64_t>(tok) * C + ch;
    if (has_res_a) {
      const float ra = ink_read_f32(
          res_a_raw, static_cast<u64_t>(tok) * params.res_a_stride + ch, ra_f32);
      out_y[y_idx] = ink_f32_to_bf16(__fadd_rn(ra, conv_val));
    } else {
      out_y[y_idx] = ink_f32_to_bf16(conv_val);
    }

    if (local_t == seq_t_len - 1u) {
      const u64_t ho_base = static_cast<u64_t>(seq_idx) * 3ull * static_cast<u64_t>(C);
      out_hist[ho_base + 0ull * C + ch] = ink_f32_to_bf16(x2);
      out_hist[ho_base + 1ull * C + ch] = ink_f32_to_bf16(x1);
      out_hist[ho_base + 2ull * C + ch] = ink_f32_to_bf16(x0);
    }
  }

  if (w_id < params.num_seqs * 3u) {
    const u32_t s = w_id / 3u;
    if (s_cu[s] == s_cu[s + 1u]) {
      const u32_t r = w_id - s * 3u;
      const u64_t ho_base = static_cast<u64_t>(s) * 3ull * static_cast<u64_t>(C);
      out_hist[ho_base + static_cast<u64_t>(r) * C + ch] =
          ink_f32_to_bf16(s_hist[s][r][lc]);
    }
  }
#endif
}
)cuda"
