R"cuda(
#include <cuda_bf16.h>
#include <cuda_fp16.h>

template <typename T>
__device__ __forceinline__ float vision_rope_to_f32(T v);
template <>
__device__ __forceinline__ float vision_rope_to_f32<nv_bfloat16>(nv_bfloat16 v) {
  return __bfloat162float(v);
}
template <>
__device__ __forceinline__ float vision_rope_to_f32<__half>(__half v) {
  return __half2float(v);
}
template <>
__device__ __forceinline__ float vision_rope_to_f32<float>(float v) {
  return v;
}

template <typename T>
__device__ __forceinline__ T vision_rope_from_f32(float v);
template <>
__device__ __forceinline__ nv_bfloat16 vision_rope_from_f32<nv_bfloat16>(float v) {
  return __float2bfloat16(v);
}
template <>
__device__ __forceinline__ __half vision_rope_from_f32<__half>(float v) {
  return __float2half(v);
}
template <>
__device__ __forceinline__ float vision_rope_from_f32<float>(float v) {
  return v;
}

template <typename T>
struct VisionRopeVec4 {
  using type = uint2;
};
template <>
struct VisionRopeVec4<float> {
  using type = float4;
};

// Exact FP32 2D Vision RoPE pair without FMA contraction so results match
// MLX's unfused (x * cos + rotate_half(x) * sin) op-for-op.
template <typename T>
__device__ __forceinline__ void vision_rope_rotate_elem(
    T x_lo,
    T x_hi,
    float c,
    float s,
    T& out_lo,
    T& out_hi) {
  const float lo = vision_rope_to_f32<T>(x_lo);
  const float hi = vision_rope_to_f32<T>(x_hi);
  out_lo = vision_rope_from_f32<T>(__fadd_rn(__fmul_rn(lo, c), __fmul_rn(-hi, s)));
  out_hi = vision_rope_from_f32<T>(__fadd_rn(__fmul_rn(hi, c), __fmul_rn(lo, s)));
}

template <typename T>
__device__ __forceinline__ void vision_rope_rotate_vec4(
    typename VisionRopeVec4<T>::type v_lo,
    typename VisionRopeVec4<T>::type v_hi,
    float4 c4,
    float4 s4,
    typename VisionRopeVec4<T>::type& o_lo,
    typename VisionRopeVec4<T>::type& o_hi) {
  const T* lo_e = reinterpret_cast<const T*>(&v_lo);
  const T* hi_e = reinterpret_cast<const T*>(&v_hi);
  T* olo_e = reinterpret_cast<T*>(&o_lo);
  T* ohi_e = reinterpret_cast<T*>(&o_hi);
  vision_rope_rotate_elem<T>(lo_e[0], hi_e[0], c4.x, s4.x, olo_e[0], ohi_e[0]);
  vision_rope_rotate_elem<T>(lo_e[1], hi_e[1], c4.y, s4.y, olo_e[1], ohi_e[1]);
  vision_rope_rotate_elem<T>(lo_e[2], hi_e[2], c4.z, s4.z, olo_e[2], ohi_e[2]);
  vision_rope_rotate_elem<T>(lo_e[3], hi_e[3], c4.w, s4.w, olo_e[3], ohi_e[3]);
}

// Fused 2D Vision RoPE + QKV split + layout transpose [S, 3*H*D] -> 3 x [K, H, L, D].
// Vectorized 4-element path for (head_dim / 2) % 4 == 0 and aligned pointers.
// Grid: (S, 1, 1), block: (min(256, align32(H * (head_dim / 8))), 1, 1).
template <typename T, bool BATCH1>
__global__ __launch_bounds__(256) void mlx_vision_qkv_rope_split_vec4_cuda(
    const T* __restrict__ qkv,
    const float* __restrict__ cos_arr,
    const float* __restrict__ sin_arr,
    T* __restrict__ out_q,
    T* __restrict__ out_k,
    T* __restrict__ out_v,
    int seq_len,
    int num_heads,
    int head_dim,
    int seg_len) {
  const unsigned int s = blockIdx.x;
  if (s >= static_cast<unsigned int>(seq_len)) {
    return;
  }

  using Vec4 = typename VisionRopeVec4<T>::type;
  const unsigned int uH = static_cast<unsigned int>(num_heads);
  const unsigned int half = static_cast<unsigned int>(head_dim) >> 1u;
  const unsigned int half4 = half >> 2u;
  const unsigned int d4_stride = half4 << 1u;
  const unsigned int total_work = uH * half4;

  const unsigned int uL = static_cast<unsigned int>(seg_len);
  const unsigned int seg = BATCH1 ? 0u : (s / uL);
  const unsigned int l = BATCH1 ? s : (s - seg * uL);

  const unsigned long long hd4 = static_cast<unsigned long long>(uH) *
      static_cast<unsigned long long>(d4_stride);
  const unsigned long long qkv_s_base =
      static_cast<unsigned long long>(s) * (3ull * hd4);
  const unsigned long long cos_s_base =
      static_cast<unsigned long long>(s) * static_cast<unsigned long long>(half4);
  const unsigned long long seg_h_base =
      BATCH1 ? 0ull
             : (static_cast<unsigned long long>(seg) *
                static_cast<unsigned long long>(uH));

  const Vec4* qkv_v = reinterpret_cast<const Vec4*>(qkv);
  const float4* cos_v = reinterpret_cast<const float4*>(cos_arr);
  const float4* sin_v = reinterpret_cast<const float4*>(sin_arr);
  Vec4* oq_v = reinterpret_cast<Vec4*>(out_q);
  Vec4* ok_v = reinterpret_cast<Vec4*>(out_k);
  Vec4* ov_v = reinterpret_cast<Vec4*>(out_v);

  for (unsigned int p = threadIdx.x; p < total_work; p += blockDim.x) {
    const unsigned int h = p / half4;
    const unsigned int d4 = p - h * half4;

    const float4 c4 = __ldg(&cos_v[cos_s_base + static_cast<unsigned long long>(d4)]);
    const float4 s4 = __ldg(&sin_v[cos_s_base + static_cast<unsigned long long>(d4)]);

    const unsigned long long h_off =
        static_cast<unsigned long long>(h) * static_cast<unsigned long long>(d4_stride);
    const unsigned long long q_in = qkv_s_base + h_off + static_cast<unsigned long long>(d4);
    const unsigned long long k_in = q_in + hd4;
    const unsigned long long v_in = k_in + hd4;

    const unsigned long long out_base =
        ((seg_h_base + static_cast<unsigned long long>(h)) *
             static_cast<unsigned long long>(uL) +
         static_cast<unsigned long long>(l)) *
            static_cast<unsigned long long>(d4_stride) +
        static_cast<unsigned long long>(d4);

    // Q + RoPE
    {
      const Vec4 q_lo = qkv_v[q_in];
      const Vec4 q_hi = qkv_v[q_in + static_cast<unsigned long long>(half4)];
      Vec4 o_lo, o_hi;
      vision_rope_rotate_vec4<T>(q_lo, q_hi, c4, s4, o_lo, o_hi);
      oq_v[out_base] = o_lo;
      oq_v[out_base + static_cast<unsigned long long>(half4)] = o_hi;
    }

    // K + RoPE
    {
      const Vec4 k_lo = qkv_v[k_in];
      const Vec4 k_hi = qkv_v[k_in + static_cast<unsigned long long>(half4)];
      Vec4 o_lo, o_hi;
      vision_rope_rotate_vec4<T>(k_lo, k_hi, c4, s4, o_lo, o_hi);
      ok_v[out_base] = o_lo;
      ok_v[out_base + static_cast<unsigned long long>(half4)] = o_hi;
    }

    // V direct copy
    ov_v[out_base] = qkv_v[v_in];
    ov_v[out_base + static_cast<unsigned long long>(half4)] =
        qkv_v[v_in + static_cast<unsigned long long>(half4)];
  }
}

// Scalar fallback for arbitrary even head_dim or unaligned pointers.
template <typename T, bool BATCH1>
__global__ __launch_bounds__(256) void mlx_vision_qkv_rope_split_cuda(
    const T* __restrict__ qkv,
    const float* __restrict__ cos_arr,
    const float* __restrict__ sin_arr,
    T* __restrict__ out_q,
    T* __restrict__ out_k,
    T* __restrict__ out_v,
    int seq_len,
    int num_heads,
    int head_dim,
    int seg_len) {
  const unsigned int s = blockIdx.x;
  if (s >= static_cast<unsigned int>(seq_len)) {
    return;
  }

  const unsigned int uH = static_cast<unsigned int>(num_heads);
  const unsigned int uD = static_cast<unsigned int>(head_dim);
  const unsigned int half = uD >> 1u;
  const unsigned int total_work = uH * half;

  const unsigned int uL = static_cast<unsigned int>(seg_len);
  const unsigned int seg = BATCH1 ? 0u : (s / uL);
  const unsigned int l = BATCH1 ? s : (s - seg * uL);

  const unsigned long long hd =
      static_cast<unsigned long long>(uH) * static_cast<unsigned long long>(uD);
  const unsigned long long qkv_s_base =
      static_cast<unsigned long long>(s) * (3ull * hd);
  const unsigned long long cos_s_base =
      static_cast<unsigned long long>(s) * static_cast<unsigned long long>(half);
  const unsigned long long seg_h_base =
      BATCH1 ? 0ull
             : (static_cast<unsigned long long>(seg) *
                static_cast<unsigned long long>(uH));

  for (unsigned int p = threadIdx.x; p < total_work; p += blockDim.x) {
    const unsigned int h = p / half;
    const unsigned int d = p - h * half;

    const float c = __ldg(&cos_arr[cos_s_base + static_cast<unsigned long long>(d)]);
    const float sn = __ldg(&sin_arr[cos_s_base + static_cast<unsigned long long>(d)]);

    const unsigned long long h_off =
        static_cast<unsigned long long>(h) * static_cast<unsigned long long>(uD);
    const unsigned long long q_in = qkv_s_base + h_off + static_cast<unsigned long long>(d);
    const unsigned long long k_in = q_in + hd;
    const unsigned long long v_in = k_in + hd;

    const unsigned long long out_base =
        ((seg_h_base + static_cast<unsigned long long>(h)) *
             static_cast<unsigned long long>(uL) +
         static_cast<unsigned long long>(l)) *
            static_cast<unsigned long long>(uD) +
        static_cast<unsigned long long>(d);

    // Q + RoPE
    {
      T o_lo, o_hi;
      vision_rope_rotate_elem<T>(
          qkv[q_in], qkv[q_in + static_cast<unsigned long long>(half)], c, sn, o_lo, o_hi);
      out_q[out_base] = o_lo;
      out_q[out_base + static_cast<unsigned long long>(half)] = o_hi;
    }

    // K + RoPE
    {
      T o_lo, o_hi;
      vision_rope_rotate_elem<T>(
          qkv[k_in], qkv[k_in + static_cast<unsigned long long>(half)], c, sn, o_lo, o_hi);
      out_k[out_base] = o_lo;
      out_k[out_base + static_cast<unsigned long long>(half)] = o_hi;
    }

    // V direct copy
    out_v[out_base] = qkv[v_in];
    out_v[out_base + static_cast<unsigned long long>(half)] =
        qkv[v_in + static_cast<unsigned long long>(half)];
  }
}
)cuda"
