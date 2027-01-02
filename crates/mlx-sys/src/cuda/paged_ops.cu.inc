R"cuda(
#include <cuda_bf16.h>

// Generic CUDA NVRTC Paged-KV & Paged-Attention kernels.
// Expects `ptx_helpers.cu.inc` to be prepended for sm_80+ TC prefill kernels.
// Supports:
//   - PagedKVWrite: vectorized FP16/BF16 (vLLM rank-5, VT rank-4) and warp-only
//     INT8 (vLLM, VT, KTM)
//   - PagedAttention & PagedAttentionVarlen: V1 (<= 512) + V2 Split-K (> 512)
//     for FP16 vLLM, BF16 vLLM, INT8 vLLM, INT8 KTM across D in
//     {32, 64, 80, 96, 112, 120, 128, 192, 256, 512}, block_size in {8, 16, 32},
//     arbitrary GQA, sliding_window, softcapping, optional INT8 score_scales
//   - PagedQueryCodes: exact IEEE INT8 query quantization + score_scales (D=128/256)
//   - PagedPrefillAttention: FlashAttention-2 BF16 Tensor Core (D=256, sm_80+)
//     and warp-tiled split-K + reduce (BF16 vLLM, INT8 vLLM, INT8 KTM, optional
//     INT8 queries and optional fused sigmoid(gate) epilogue)
//   - PagedQkNormRopeKvWrite: single-launch fused QK-norm + partial NeoX RoPE +
//     vectorized paged KV write (D=256, all 5 BF16/INT8 pool layouts)
//   - PagedIndexStore: 16-bit row scatter into paged index plane

typedef signed char i8_t;
typedef unsigned short u16_t;
typedef int i32_t;
typedef unsigned int u32_t;
typedef long long i64_t;
typedef unsigned long long u64_t;

static constexpr i32_t kPagedAttnThreads = 256;
static constexpr i32_t kPagedAttnWarps = 8;
static constexpr i32_t kPagedPartitionSize = 512;

__device__ __forceinline__ bool paged_valid_blk(i32_t blk, i32_t num_blocks) {
  return blk >= 0 && blk < num_blocks;
}

__device__ __forceinline__ float paged_neg_inf() {
  return __uint_as_float(0xff800000u);
}

__device__ __forceinline__ float paged_nan_prop_max(float a, float b) {
  return (a >= b || (a != a)) ? a : b;
}

__device__ __forceinline__ float paged_bf16_to_f32(u16_t bits) {
  return __uint_as_float(static_cast<u32_t>(bits) << 16);
}

__device__ __forceinline__ u16_t paged_f32_to_bf16(float x) {
  u32_t u = __float_as_uint(x);
  if ((u & 0x7fffffffu) > 0x7f800000u) {
    return static_cast<u16_t>((u >> 16) | 0x0040u);
  }
  u += 0x7fffu + ((u >> 16) & 1u);
  return static_cast<u16_t>(u >> 16);
}

__device__ __forceinline__ float paged_fp16_to_f32(u16_t bits) {
  float out;
  asm("cvt.f32.f16 %0, %1;" : "=f"(out) : "h"(bits));
  return out;
}

__device__ __forceinline__ u16_t paged_f32_to_fp16(float x) {
  u16_t out;
  asm("cvt.rn.f16.f32 %0, %1;" : "=h"(out) : "f"(x));
  return out;
}

template <bool IsBf16>
__device__ __forceinline__ float paged_load_f16_or_bf16(u16_t bits) {
  if constexpr (IsBf16) {
    return paged_bf16_to_f32(bits);
  } else {
    return paged_fp16_to_f32(bits);
  }
}

template <bool IsBf16>
__device__ __forceinline__ u16_t paged_store_f16_or_bf16(float x) {
  if constexpr (IsBf16) {
    return paged_f32_to_bf16(x);
  } else {
    return paged_f32_to_fp16(x);
  }
}

__device__ __forceinline__ i32_t paged_dp4a_s32(u32_t a, u32_t b, i32_t c) {
  i32_t d;
  asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
  return d;
}

__device__ __forceinline__ float paged_warp_nan_prop_max(float v) {
  v = paged_nan_prop_max(v, __shfl_xor_sync(0xffffffffu, v, 16));
  v = paged_nan_prop_max(v, __shfl_xor_sync(0xffffffffu, v, 8));
  v = paged_nan_prop_max(v, __shfl_xor_sync(0xffffffffu, v, 4));
  v = paged_nan_prop_max(v, __shfl_xor_sync(0xffffffffu, v, 2));
  v = paged_nan_prop_max(v, __shfl_xor_sync(0xffffffffu, v, 1));
  return v;
}

__device__ __forceinline__ float paged_warp_sum(float v) {
  v += __shfl_xor_sync(0xffffffffu, v, 16);
  v += __shfl_xor_sync(0xffffffffu, v, 8);
  v += __shfl_xor_sync(0xffffffffu, v, 4);
  v += __shfl_xor_sync(0xffffffffu, v, 2);
  v += __shfl_xor_sync(0xffffffffu, v, 1);
  return v;
}

__device__ __forceinline__ i32_t paged_warp_sum_i32(i32_t v) {
  v += __shfl_xor_sync(0xffffffffu, v, 16);
  v += __shfl_xor_sync(0xffffffffu, v, 8);
  v += __shfl_xor_sync(0xffffffffu, v, 4);
  v += __shfl_xor_sync(0xffffffffu, v, 2);
  v += __shfl_xor_sync(0xffffffffu, v, 1);
  return v;
}

__device__ __forceinline__ i32_t paged_clamp_i8_q(float scaled) {
  float rf = rintf(scaled);
  if (rf > 127.0f) {
    rf = 127.0f;
  } else if (rf < -127.0f) {
    rf = -127.0f;
  }
  return static_cast<i32_t>(rf);
}

__device__ __forceinline__ u32_t paged_pack_i8x4(
    i8_t b0, i8_t b1, i8_t b2, i8_t b3) {
  return static_cast<u32_t>(static_cast<unsigned char>(b0)) |
         (static_cast<u32_t>(static_cast<unsigned char>(b1)) << 8) |
         (static_cast<u32_t>(static_cast<unsigned char>(b2)) << 16) |
         (static_cast<u32_t>(static_cast<unsigned char>(b3)) << 24);
}

__device__ __forceinline__ u16_t paged_gate_bf16_scalar(float o_val, u16_t g_bits) {
  const u16_t o_bf = paged_f32_to_bf16(o_val);
  const float g = paged_bf16_to_f32(g_bits);
  const float y = 1.0f / (1.0f + expf(fabsf(g)));
  const u16_t s_bf = paged_f32_to_bf16((g < 0.0f) ? y : (1.0f - y));
  return paged_f32_to_bf16(paged_bf16_to_f32(o_bf) * paged_bf16_to_f32(s_bf));
}

// =============================================================================
// Kernel 1: PagedKVWrite for FP16/BF16 (vectorized uint4 fast path + scalar)
//   ValuesTokenMajor == false (vLLM):
//     k_pool [nb, H_kv, D/8, bs, 8], v_pool [nb, H_kv, D, bs]
//   ValuesTokenMajor == true (VT):
//     k_pool [nb, H_kv, bs, D],      v_pool [nb, H_kv, bs, D]
// Grid: dim3(num_tokens, 1, 1), Block: dim3(256, 1, 1)
// =============================================================================
template <bool ValuesTokenMajor>
__global__ void mlx_paged_kv_write_f16(
    const u16_t* __restrict__ new_k,
    const u16_t* __restrict__ new_v,
    u16_t* __restrict__ k_pool,
    u16_t* __restrict__ v_pool,
    const i64_t* __restrict__ slot_mapping,
    i32_t num_tokens,
    i32_t num_kv_heads,
    i32_t head_size,
    i32_t block_size) {
  const i32_t token_idx = static_cast<i32_t>(blockIdx.x);
  if (token_idx >= num_tokens) {
    return;
  }
  const i64_t slot = slot_mapping[token_idx];
  if (slot < 0) {
    return;
  }
  const i64_t block_idx = slot / block_size;
  const i64_t block_offset = slot % block_size;
  const i32_t elems_per_token = num_kv_heads * head_size;
  const i64_t src_tok_base = static_cast<i64_t>(token_idx) * elems_per_token;

  const bool vec16_ok = ((head_size & 7) == 0) &&
      (((reinterpret_cast<u64_t>(new_k + src_tok_base) |
         reinterpret_cast<u64_t>(new_v + src_tok_base) |
         reinterpret_cast<u64_t>(k_pool) |
         reinterpret_cast<u64_t>(v_pool)) & 15ull) == 0);

  if (vec16_ok) {
    const i32_t chunks_per_head = head_size >> 3;
    const i32_t total_chunks = num_kv_heads * chunks_per_head;
    const uint4* src_k_u4 = reinterpret_cast<const uint4*>(new_k + src_tok_base);
    const uint4* src_v_u4 = reinterpret_cast<const uint4*>(new_v + src_tok_base);
    uint4* k_pool_u4 = reinterpret_cast<uint4*>(k_pool);
    uint4* v_pool_u4 = reinterpret_cast<uint4*>(v_pool);

    for (i32_t c_idx = static_cast<i32_t>(threadIdx.x); c_idx < total_chunks;
         c_idx += static_cast<i32_t>(blockDim.x)) {
      const i32_t head_idx = c_idx / chunks_per_head;
      const i32_t x_idx = c_idx % chunks_per_head;
      const uint4 kv_k = src_k_u4[c_idx];
      const uint4 kv_v = src_v_u4[c_idx];
      const i64_t bh = block_idx * num_kv_heads + head_idx;

      if constexpr (ValuesTokenMajor) {
        const i64_t dst_c =
            (bh * block_size + block_offset) * chunks_per_head + x_idx;
        k_pool_u4[dst_c] = kv_k;
        v_pool_u4[dst_c] = kv_v;
      } else {
        const i64_t k_dst_c =
            (bh * chunks_per_head + x_idx) * block_size + block_offset;
        k_pool_u4[k_dst_c] = kv_k;

        const i64_t v_base =
            (bh * head_size + (static_cast<i64_t>(x_idx) << 3)) * block_size +
            block_offset;
        v_pool[v_base + 0LL * block_size] = static_cast<u16_t>(kv_v.x & 0xffffu);
        v_pool[v_base + 1LL * block_size] = static_cast<u16_t>(kv_v.x >> 16);
        v_pool[v_base + 2LL * block_size] = static_cast<u16_t>(kv_v.y & 0xffffu);
        v_pool[v_base + 3LL * block_size] = static_cast<u16_t>(kv_v.y >> 16);
        v_pool[v_base + 4LL * block_size] = static_cast<u16_t>(kv_v.z & 0xffffu);
        v_pool[v_base + 5LL * block_size] = static_cast<u16_t>(kv_v.z >> 16);
        v_pool[v_base + 6LL * block_size] = static_cast<u16_t>(kv_v.w & 0xffffu);
        v_pool[v_base + 7LL * block_size] = static_cast<u16_t>(kv_v.w >> 16);
      }
    }
    return;
  }

  for (i32_t idx = static_cast<i32_t>(threadIdx.x); idx < elems_per_token;
       idx += static_cast<i32_t>(blockDim.x)) {
    const i32_t head_idx = idx / head_size;
    const i32_t d = idx % head_size;
    const u16_t kv_k = new_k[src_tok_base + idx];
    const u16_t kv_v = new_v[src_tok_base + idx];
    const i64_t bh = block_idx * num_kv_heads + head_idx;

    if constexpr (ValuesTokenMajor) {
      const i64_t dst_idx = (bh * block_size + block_offset) * head_size + d;
      k_pool[dst_idx] = kv_k;
      v_pool[dst_idx] = kv_v;
    } else {
      const i32_t k_chunks = head_size >> 3;
      const i32_t x_idx = d >> 3;
      const i32_t x_off = d & 7;
      const i64_t k_dst =
          ((bh * k_chunks + x_idx) * block_size + block_offset) * 8 + x_off;
      const i64_t v_dst = (bh * head_size + d) * block_size + block_offset;
      k_pool[k_dst] = kv_k;
      v_pool[v_dst] = kv_v;
    }
  }
}

)cuda"
R"cuda(
// =============================================================================
// Kernel 2: PagedKVWrite for INT8 (warp-only vectorized, zero SMEM/syncthreads)
//   LayoutMode 0 (vLLM): K [nb, H_kv, D/16, bs, 16], V [nb, H_kv, D, bs]
//   LayoutMode 1 (VT):   K [nb, H_kv, bs, D],        V [nb, H_kv, bs, D]
//   LayoutMode 2 (KTM):  K [nb, H_kv, bs, D],        V [nb, H_kv, D, bs]
// Grid: dim3((total_rows + warps_per_cta - 1) / warps_per_cta, 1, 1)
// Block: dim3(warps_per_cta * 32, 1, 1), total_rows = num_tokens * num_kv_heads * 2
// Supports head_size == 128 (4 elems/lane) and head_size == 256 (8 elems/lane).
// =============================================================================
template <int LayoutMode>
__global__ void mlx_paged_kv_write_int8(
    const u16_t* __restrict__ new_k,
    const u16_t* __restrict__ new_v,
    i8_t* __restrict__ k_pool,
    i8_t* __restrict__ v_pool,
    const i64_t* __restrict__ slot_mapping,
    float* __restrict__ k_scale,
    float* __restrict__ v_scale,
    i32_t num_tokens,
    i32_t num_kv_heads,
    i32_t head_size,
    i32_t block_size) {
  const i64_t total_rows =
      static_cast<i64_t>(num_tokens) * static_cast<i64_t>(num_kv_heads) * 2LL;
  const i64_t row_id =
      static_cast<i64_t>(blockIdx.x) * static_cast<i64_t>(blockDim.x >> 5) +
      static_cast<i64_t>(threadIdx.x >> 5);
  if (row_id >= total_rows) {
    return;
  }
  const i32_t lane = static_cast<i32_t>(threadIdx.x) & 31;
  const i32_t is_v = static_cast<i32_t>(row_id & 1LL);
  const i64_t th = row_id >> 1;
  const i32_t token_idx = static_cast<i32_t>(th / num_kv_heads);
  const i32_t head_idx = static_cast<i32_t>(th % num_kv_heads);

  const i64_t slot = slot_mapping[token_idx];
  if (slot < 0) {
    return;
  }

  const u16_t* src_row = (is_v ? new_v : new_k) +
      (static_cast<i64_t>(token_idx) * num_kv_heads + head_idx) * head_size;
  const i64_t block_idx = slot / block_size;
  const i64_t block_offset = slot % block_size;
  const i64_t bh = block_idx * num_kv_heads + head_idx;
  const i64_t scale_idx = bh * block_size + block_offset;

  if (head_size == 256) {
    float vf[8];
    if ((reinterpret_cast<u64_t>(src_row) & 15ull) == 0) {
      const uint4 raw = reinterpret_cast<const uint4*>(src_row)[lane];
      vf[0] = paged_bf16_to_f32(static_cast<u16_t>(raw.x & 0xffffu));
      vf[1] = paged_bf16_to_f32(static_cast<u16_t>(raw.x >> 16));
      vf[2] = paged_bf16_to_f32(static_cast<u16_t>(raw.y & 0xffffu));
      vf[3] = paged_bf16_to_f32(static_cast<u16_t>(raw.y >> 16));
      vf[4] = paged_bf16_to_f32(static_cast<u16_t>(raw.z & 0xffffu));
      vf[5] = paged_bf16_to_f32(static_cast<u16_t>(raw.z >> 16));
      vf[6] = paged_bf16_to_f32(static_cast<u16_t>(raw.w & 0xffffu));
      vf[7] = paged_bf16_to_f32(static_cast<u16_t>(raw.w >> 16));
    } else {
      const i32_t d0 = lane << 3;
      #pragma unroll
      for (i32_t j = 0; j < 8; ++j) {
        vf[j] = paged_bf16_to_f32(src_row[d0 + j]);
      }
    }

    float local_max = 0.0f;
    #pragma unroll
    for (i32_t j = 0; j < 8; ++j) {
      local_max = paged_nan_prop_max(local_max, fabsf(vf[j]));
    }
    const float maximum = paged_warp_nan_prop_max(local_max);
    const float scale = (maximum == 0.0f) ? 0.0f : __fdiv_rn(maximum, 127.0f);
    const float inv = (maximum == 0.0f) ? 0.0f : __fdiv_rn(127.0f, maximum);

    i8_t q[8];
    #pragma unroll
    for (i32_t j = 0; j < 8; ++j) {
      q[j] = static_cast<i8_t>(
          (maximum == 0.0f) ? 0 : paged_clamp_i8_q(vf[j] * inv));
    }

    if (is_v) {
      if constexpr (LayoutMode == 1) {
        uint2 packed;
        packed.x = paged_pack_i8x4(q[0], q[1], q[2], q[3]);
        packed.y = paged_pack_i8x4(q[4], q[5], q[6], q[7]);
        reinterpret_cast<uint2*>(v_pool + scale_idx * 256LL)[lane] = packed;
      } else {
        const i64_t v_base =
            (bh * 256LL + static_cast<i64_t>(lane << 3)) * block_size +
            block_offset;
        #pragma unroll
        for (i32_t j = 0; j < 8; ++j) {
          v_pool[v_base + static_cast<i64_t>(j) * block_size] = q[j];
        }
      }
      if (lane == 0) {
        v_scale[scale_idx] = scale;
      }
    } else {
      uint2 packed;
      packed.x = paged_pack_i8x4(q[0], q[1], q[2], q[3]);
      packed.y = paged_pack_i8x4(q[4], q[5], q[6], q[7]);
      if constexpr (LayoutMode == 0) {
        const i32_t x_idx = lane >> 1;
        const i32_t half = lane & 1;
        i8_t* dst = k_pool +
            ((bh * 16LL + x_idx) * block_size + block_offset) * 16LL +
            half * 8LL;
        *reinterpret_cast<uint2*>(dst) = packed;
      } else {
        reinterpret_cast<uint2*>(k_pool + scale_idx * 256LL)[lane] = packed;
      }
      if (lane == 0) {
        k_scale[scale_idx] = scale;
      }
    }
  } else {
    // head_size == 128 (4 elements per lane).
    float vf[4];
    if ((reinterpret_cast<u64_t>(src_row) & 7ull) == 0) {
      const uint2 raw = reinterpret_cast<const uint2*>(src_row)[lane];
      vf[0] = paged_bf16_to_f32(static_cast<u16_t>(raw.x & 0xffffu));
      vf[1] = paged_bf16_to_f32(static_cast<u16_t>(raw.x >> 16));
      vf[2] = paged_bf16_to_f32(static_cast<u16_t>(raw.y & 0xffffu));
      vf[3] = paged_bf16_to_f32(static_cast<u16_t>(raw.y >> 16));
    } else {
      const i32_t d0 = lane << 2;
      #pragma unroll
      for (i32_t j = 0; j < 4; ++j) {
        vf[j] = paged_bf16_to_f32(src_row[d0 + j]);
      }
    }

    float local_max = 0.0f;
    #pragma unroll
    for (i32_t j = 0; j < 4; ++j) {
      local_max = paged_nan_prop_max(local_max, fabsf(vf[j]));
    }
    const float maximum = paged_warp_nan_prop_max(local_max);
    const float scale = (maximum == 0.0f) ? 0.0f : __fdiv_rn(maximum, 127.0f);
    const float inv = (maximum == 0.0f) ? 0.0f : __fdiv_rn(127.0f, maximum);

    i8_t q[4];
    #pragma unroll
    for (i32_t j = 0; j < 4; ++j) {
      q[j] = static_cast<i8_t>(
          (maximum == 0.0f) ? 0 : paged_clamp_i8_q(vf[j] * inv));
    }
    const u32_t packed = paged_pack_i8x4(q[0], q[1], q[2], q[3]);

    if (is_v) {
      if constexpr (LayoutMode == 1) {
        reinterpret_cast<u32_t*>(v_pool + scale_idx * 128LL)[lane] = packed;
      } else {
        const i64_t v_base =
            (bh * 128LL + static_cast<i64_t>(lane << 2)) * block_size +
            block_offset;
        #pragma unroll
        for (i32_t j = 0; j < 4; ++j) {
          v_pool[v_base + static_cast<i64_t>(j) * block_size] = q[j];
        }
      }
      if (lane == 0) {
        v_scale[scale_idx] = scale;
      }
    } else {
      if constexpr (LayoutMode == 0) {
        const i32_t x_idx = lane >> 2;
        const i32_t qtr = lane & 3;
        i8_t* dst = k_pool +
            ((bh * 8LL + x_idx) * block_size + block_offset) * 16LL +
            qtr * 4LL;
        *reinterpret_cast<u32_t*>(dst) = packed;
      } else {
        reinterpret_cast<u32_t*>(k_pool + scale_idx * 128LL)[lane] = packed;
      }
      if (lane == 0) {
        k_scale[scale_idx] = scale;
      }
    }
  }
}
)cuda"
R"cuda(
// =============================================================================
// Kernel 2B: PagedKVWrite for NVFP4 (VT layout, 1 warp per (token, hkv, side))
//   k_pool / v_pool:   [nb, H_kv, bs, D/2]  uint8 (packed E2M1x2)
//   k_scale / v_scale: [nb, H_kv, bs, D/16] uint8 (UE4M3, 1 byte per 16 elems)
//   new_k / new_v:     [num_tokens, H_kv, D] bfloat16 (D > 0, D % 16 == 0)
// Grid:  dim3((total_rows + warps_per_cta - 1) / warps_per_cta, 1, 1)
// Block: dim3(warps_per_cta * 32, 1, 1), total_rows = num_tokens * num_kv_heads * 2
// =============================================================================
extern "C" __global__ void mlx_paged_kv_write_nvfp4(
    const u16_t* __restrict__ new_k,
    const u16_t* __restrict__ new_v,
    unsigned char* __restrict__ k_pool,
    unsigned char* __restrict__ v_pool,
    const i64_t* __restrict__ slot_mapping,
    unsigned char* __restrict__ k_scale,
    unsigned char* __restrict__ v_scale,
    i32_t num_tokens,
    i32_t num_kv_heads,
    i32_t head_size,
    i32_t block_size) {
  const i64_t total_rows =
      static_cast<i64_t>(num_tokens) * static_cast<i64_t>(num_kv_heads) * 2LL;
  const i64_t row_id =
      static_cast<i64_t>(blockIdx.x) * static_cast<i64_t>(blockDim.x >> 5) +
      static_cast<i64_t>(threadIdx.x >> 5);
  if (row_id >= total_rows) {
    return;
  }
  const i32_t lane = static_cast<i32_t>(threadIdx.x) & 31;
  const i32_t is_v = static_cast<i32_t>(row_id & 1LL);
  const i64_t th = row_id >> 1;
  const i32_t token_idx = static_cast<i32_t>(th / num_kv_heads);
  const i32_t head_idx = static_cast<i32_t>(th % num_kv_heads);

  const i64_t slot = slot_mapping[token_idx];
  if (slot < 0) {
    return;
  }

  const u16_t* src_row = (is_v ? new_v : new_k) +
      (static_cast<i64_t>(token_idx) * num_kv_heads + head_idx) * head_size;
  const i64_t block_idx = slot / block_size;
  const i64_t block_offset = slot % block_size;
  const i64_t bh = block_idx * num_kv_heads + head_idx;
  const i64_t row_idx = bh * block_size + block_offset;
  const i32_t num_groups = head_size >> 4;
  unsigned char* dst_pool =
      (is_v ? v_pool : k_pool) + row_idx * static_cast<i64_t>(head_size >> 1);
  unsigned char* dst_scale =
      (is_v ? v_scale : k_scale) + row_idx * static_cast<i64_t>(num_groups);
  const bool src_aligned16 = ((reinterpret_cast<u64_t>(src_row) & 15ull) == 0);
  const bool dst_aligned8 = ((reinterpret_cast<u64_t>(dst_pool) & 7ull) == 0);

  for (i32_t g = lane; g < num_groups; g += 32) {
    float x[16];
    const u16_t* grp_src = src_row + static_cast<i64_t>(g << 4);
    if (src_aligned16) {
      const uint4 raw0 = reinterpret_cast<const uint4*>(grp_src)[0];
      const uint4 raw1 = reinterpret_cast<const uint4*>(grp_src)[1];
      x[0] = paged_bf16_to_f32(static_cast<u16_t>(raw0.x & 0xffffu));
      x[1] = paged_bf16_to_f32(static_cast<u16_t>(raw0.x >> 16));
      x[2] = paged_bf16_to_f32(static_cast<u16_t>(raw0.y & 0xffffu));
      x[3] = paged_bf16_to_f32(static_cast<u16_t>(raw0.y >> 16));
      x[4] = paged_bf16_to_f32(static_cast<u16_t>(raw0.z & 0xffffu));
      x[5] = paged_bf16_to_f32(static_cast<u16_t>(raw0.z >> 16));
      x[6] = paged_bf16_to_f32(static_cast<u16_t>(raw0.w & 0xffffu));
      x[7] = paged_bf16_to_f32(static_cast<u16_t>(raw0.w >> 16));
      x[8] = paged_bf16_to_f32(static_cast<u16_t>(raw1.x & 0xffffu));
      x[9] = paged_bf16_to_f32(static_cast<u16_t>(raw1.x >> 16));
      x[10] = paged_bf16_to_f32(static_cast<u16_t>(raw1.y & 0xffffu));
      x[11] = paged_bf16_to_f32(static_cast<u16_t>(raw1.y >> 16));
      x[12] = paged_bf16_to_f32(static_cast<u16_t>(raw1.z & 0xffffu));
      x[13] = paged_bf16_to_f32(static_cast<u16_t>(raw1.z >> 16));
      x[14] = paged_bf16_to_f32(static_cast<u16_t>(raw1.w & 0xffffu));
      x[15] = paged_bf16_to_f32(static_cast<u16_t>(raw1.w >> 16));
    } else {
      #pragma unroll
      for (i32_t j = 0; j < 16; ++j) {
        x[j] = paged_bf16_to_f32(grp_src[j]);
      }
    }

    uint2 packed;
    unsigned char sf_u8;
    kv_quantize_group16_nvfp4(x, packed, sf_u8);

    if (dst_aligned8) {
      reinterpret_cast<uint2*>(dst_pool)[g] = packed;
    } else {
      unsigned char* p = dst_pool + static_cast<i64_t>(g << 3);
      p[0] = static_cast<unsigned char>(packed.x & 0xFFu);
      p[1] = static_cast<unsigned char>((packed.x >> 8) & 0xFFu);
      p[2] = static_cast<unsigned char>((packed.x >> 16) & 0xFFu);
      p[3] = static_cast<unsigned char>(packed.x >> 24);
      p[4] = static_cast<unsigned char>(packed.y & 0xFFu);
      p[5] = static_cast<unsigned char>((packed.y >> 8) & 0xFFu);
      p[6] = static_cast<unsigned char>((packed.y >> 16) & 0xFFu);
      p[7] = static_cast<unsigned char>(packed.y >> 24);
    }
    dst_scale[g] = sf_u8;
  }
}
)cuda"
R"cuda(
// =============================================================================
// Kernel 3: PagedAttention & PagedAttentionVarlen (V1 & V2 Stage 1)
//   CacheMode 0: FP16 vLLM  (K [nb, Hkv, D/8, bs, 8],  V [nb, Hkv, D, bs])
//   CacheMode 1: BF16 vLLM  (K [nb, Hkv, D/8, bs, 8],  V [nb, Hkv, D, bs])
//   CacheMode 2: INT8 vLLM  (K [nb, Hkv, D/16, bs, 16], V [nb, Hkv, D, bs])
//   CacheMode 3: INT8 KTM   (K [nb, Hkv, bs, D],       V [nb, Hkv, D, bs])
// Grid: dim3(num_rows, num_q_heads, IsV2 ? max_num_partitions : 1)
// Block: dim3(256, 1, 1)
// =============================================================================
template <int CacheMode, bool IsVarlen, bool IsV2>
__global__ void mlx_paged_attention_cuda(
    float* __restrict__ exp_sums,
    float* __restrict__ max_logits,
    float* __restrict__ tmp_out,
    u16_t* __restrict__ out,
    const u16_t* __restrict__ q,
    const void* __restrict__ k_pool_raw,
    const void* __restrict__ v_pool_raw,
    const float* __restrict__ k_scale,
    const float* __restrict__ v_scale,
    const i32_t* __restrict__ block_table,
    const i32_t* __restrict__ seq_lens,
    const i32_t* __restrict__ cu_seqlens_q,
    const float* __restrict__ score_scales,
    i32_t num_seqs,
    i32_t num_q_heads,
    i32_t num_kv_heads,
    i32_t head_size,
    i32_t block_size,
    i32_t max_blocks_per_seq,
    i32_t max_num_partitions,
    i32_t sliding_window,
    float scale,
    float softcapping,
    i32_t partition_size,
    i32_t num_blocks) {
  __shared__ float s_q[512];
  __shared__ float s_logits[512];
  __shared__ float s_red[kPagedAttnWarps];
  __shared__ float s_max_val;
  __shared__ float s_sum_val;

  constexpr bool kIsBf16Io = (CacheMode != 0);
  constexpr bool kIsInt8 = (CacheMode == 2 || CacheMode == 3);

  const i32_t q_row = static_cast<i32_t>(blockIdx.x);
  const i32_t q_head = static_cast<i32_t>(blockIdx.y);
  const i32_t part_idx = IsV2 ? static_cast<i32_t>(blockIdx.z) : 0;
  const i32_t tid = static_cast<i32_t>(threadIdx.x);
  const i32_t warp_id = tid >> 5;
  const i32_t lane_id = tid & 31;
  const i32_t kv_head = q_head / (num_q_heads / num_kv_heads);

  i32_t seq_idx = q_row;
  i32_t eff_len = 0;
  if constexpr (IsVarlen) {
    i32_t lo = 0;
    i32_t hi = num_seqs - 1;
    while (lo < hi) {
      const i32_t mid = (lo + hi + 1) >> 1;
      if (cu_seqlens_q[mid] <= q_row) {
        lo = mid;
      } else {
        hi = mid - 1;
      }
    }
    seq_idx = lo;
    const i32_t q_start = cu_seqlens_q[seq_idx];
    const i32_t q_len = cu_seqlens_q[seq_idx + 1] - q_start;
    const i32_t q_pos = q_row - q_start;
    eff_len = seq_lens[seq_idx] - q_len + q_pos + 1;
  } else {
    eff_len = seq_lens[seq_idx];
  }

  const i32_t sliding_lower =
      (sliding_window > 0 && eff_len > sliding_window) ? (eff_len - sliding_window) : 0;
  const i32_t start_token = IsV2 ? (part_idx * partition_size) : 0;
  const i32_t end_token = IsV2
      ? ((start_token + partition_size < eff_len) ? (start_token + partition_size)
                                                  : eff_len)
      : eff_len;

  // Integer-bound early exit for empty or fully sliding-window-evicted partitions.
  // Never dereference block_table/pools for evicted tokens; preserve NaN on live rows.
  if (start_token >= eff_len || end_token <= sliding_lower) {
    if constexpr (IsV2) {
      const i64_t part_off =
          (static_cast<i64_t>(q_row) * num_q_heads + q_head) * max_num_partitions + part_idx;
      if (tid == 0) {
        max_logits[part_off] = paged_neg_inf();
        exp_sums[part_off] = 0.0f;
      }
      float* part_out = tmp_out + part_off * head_size;
      for (i32_t d = tid; d < head_size; d += kPagedAttnThreads) {
        part_out[d] = 0.0f;
      }
    } else {
      u16_t* row_out =
          out + (static_cast<i64_t>(q_row) * num_q_heads + q_head) * head_size;
      for (i32_t d = tid; d < head_size; d += kPagedAttnThreads) {
        row_out[d] = 0u;
      }
    }
    return;
  }

  // Load query vector into shared memory.
  const i64_t q_base = (static_cast<i64_t>(q_row) * num_q_heads + q_head) * head_size;
  for (i32_t d = tid; d < head_size; d += kPagedAttnThreads) {
    s_q[d] = paged_load_f16_or_bf16<kIsBf16Io>(q[q_base + d]);
  }
  __syncthreads();

  float eff_scale = scale;
  if constexpr (kIsInt8) {
    if (score_scales != nullptr) {
      eff_scale = score_scales[static_cast<i64_t>(q_row) * num_q_heads + q_head];
    }
  }

  const i32_t num_tokens = end_token - start_token;
  const i32_t* seq_bt =
      block_table + static_cast<i64_t>(seq_idx) * max_blocks_per_seq;

  // Phase 1: Q * K^T (8 lanes per token -> 32 tokens processed per step).
  const i32_t sub_group = tid >> 3;
  const i32_t sub_lane = tid & 7;
  const i32_t num_chunks = kIsInt8 ? (head_size >> 4) : (head_size >> 3);
  const i32_t tok_steps = (num_tokens + 31) >> 5;
  const uint4* k_pool_u4 = reinterpret_cast<const uint4*>(k_pool_raw);

  float qk_max = paged_neg_inf();
  for (i32_t step = 0; step < tok_steps; ++step) {
    const i32_t i = step * 32 + sub_group;
    const i32_t tok = start_token + i;
    bool valid_tok =
        (i < num_tokens) && (sliding_window <= 0 || tok >= sliding_lower);
    i32_t blk_idx = -1;
    i32_t tok_in_blk = 0;
    float acc = 0.0f;

    if (valid_tok) {
      blk_idx = seq_bt[tok / block_size];
      valid_tok = paged_valid_blk(blk_idx, num_blocks);
    }
    if (valid_tok) {
      tok_in_blk = tok % block_size;
      const i64_t bh = static_cast<i64_t>(blk_idx) * num_kv_heads + kv_head;

      for (i32_t c = sub_lane; c < num_chunks; c += 8) {
        i64_t vec_idx;
        if constexpr (CacheMode == 3) {
          vec_idx = (bh * block_size + tok_in_blk) * num_chunks + c;
        } else {
          vec_idx = (bh * num_chunks + c) * block_size + tok_in_blk;
        }
        const uint4 kv = k_pool_u4[vec_idx];
        const u32_t words[4] = {kv.x, kv.y, kv.z, kv.w};

        if constexpr (!kIsInt8) {
          const i32_t d0 = c << 3;
          #pragma unroll
          for (i32_t w = 0; w < 4; ++w) {
            const u32_t ww = words[w];
            acc = fmaf(s_q[d0 + 2 * w],
                       paged_load_f16_or_bf16<kIsBf16Io>(static_cast<u16_t>(ww & 0xffffu)),
                       acc);
            acc = fmaf(s_q[d0 + 2 * w + 1],
                       paged_load_f16_or_bf16<kIsBf16Io>(static_cast<u16_t>(ww >> 16)),
                       acc);
          }
        } else {
          const i32_t d0 = c << 4;
          #pragma unroll
          for (i32_t w = 0; w < 4; ++w) {
            const u32_t ww = words[w];
            acc = fmaf(s_q[d0 + 4 * w + 0],
                       static_cast<float>(static_cast<i8_t>(ww & 0xffu)), acc);
            acc = fmaf(s_q[d0 + 4 * w + 1],
                       static_cast<float>(static_cast<i8_t>((ww >> 8) & 0xffu)), acc);
            acc = fmaf(s_q[d0 + 4 * w + 2],
                       static_cast<float>(static_cast<i8_t>((ww >> 16) & 0xffu)), acc);
            acc = fmaf(s_q[d0 + 4 * w + 3],
                       static_cast<float>(static_cast<i8_t>((ww >> 24) & 0xffu)), acc);
          }
        }
      }
    }

    // Sub-warp sum over 8 lanes (all 32 lanes converge).
    acc += __shfl_xor_sync(0xffffffffu, acc, 4);
    acc += __shfl_xor_sync(0xffffffffu, acc, 2);
    acc += __shfl_xor_sync(0xffffffffu, acc, 1);

    if (i < num_tokens && sub_lane == 0) {
      if (!valid_tok) {
        s_logits[i] = paged_neg_inf();
      } else {
        float logit;
        if constexpr (kIsInt8) {
          const i64_t ks_idx =
              (static_cast<i64_t>(blk_idx) * num_kv_heads + kv_head) * block_size +
              tok_in_blk;
          logit = (acc * k_scale[ks_idx]) * eff_scale;
        } else {
          logit = acc * eff_scale;
        }
        if (softcapping != 1.0f) {
          logit = tanhf(logit / softcapping) * softcapping;
        }
        s_logits[i] = logit;
        qk_max = paged_nan_prop_max(qk_max, logit);
      }
    }
  }
)cuda"
R"cuda(
  // Phase 2: Block-wide softmax over s_logits[0..num_tokens-1].
  qk_max = paged_warp_nan_prop_max(qk_max);
  if (lane_id == 0) {
    s_red[warp_id] = qk_max;
  }
  __syncthreads();
  if (warp_id == 0) {
    float wm = (lane_id < kPagedAttnWarps) ? s_red[lane_id] : paged_neg_inf();
    wm = paged_nan_prop_max(wm, __shfl_xor_sync(0xffffffffu, wm, 4));
    wm = paged_nan_prop_max(wm, __shfl_xor_sync(0xffffffffu, wm, 2));
    wm = paged_nan_prop_max(wm, __shfl_xor_sync(0xffffffffu, wm, 1));
    if (lane_id == 0) {
      s_max_val = wm;
    }
  }
  __syncthreads();
  const float max_logit = s_max_val;

  float local_exp_sum = 0.0f;
  for (i32_t i = tid; i < num_tokens; i += kPagedAttnThreads) {
    const i32_t tok = start_token + i;
    bool valid = (sliding_window <= 0) || (tok >= sliding_lower);
    i32_t blk_idx = -1;
    if (valid) {
      blk_idx = seq_bt[tok / block_size];
      valid = paged_valid_blk(blk_idx, num_blocks);
    }
    float p = valid ? expf(s_logits[i] - max_logit) : 0.0f;
    local_exp_sum += p;
    if constexpr (kIsInt8) {
      if (valid) {
        const i64_t vs_idx =
            (static_cast<i64_t>(blk_idx) * num_kv_heads + kv_head) * block_size +
            (tok % block_size);
        p = p * v_scale[vs_idx];
      } else {
        p = 0.0f;
      }
    }
    s_logits[i] = p;
  }

  local_exp_sum = paged_warp_sum(local_exp_sum);
  if (lane_id == 0) {
    s_red[warp_id] = local_exp_sum;
  }
  __syncthreads();
  if (warp_id == 0) {
    float ws = (lane_id < kPagedAttnWarps) ? s_red[lane_id] : 0.0f;
    ws += __shfl_xor_sync(0xffffffffu, ws, 4);
    ws += __shfl_xor_sync(0xffffffffu, ws, 2);
    ws += __shfl_xor_sync(0xffffffffu, ws, 1);
    if (lane_id == 0) {
      s_sum_val = ws;
    }
  }
  __syncthreads();
  const float total_exp_sum = s_sum_val;

  if constexpr (IsV2) {
    if (tid == 0) {
      const i64_t part_off =
          (static_cast<i64_t>(q_row) * num_q_heads + q_head) * max_num_partitions + part_idx;
      max_logits[part_off] = max_logit;
      exp_sums[part_off] = total_exp_sum;
    }
  }

  // Phase 3: P * V (v_pool is [nb, Hkv, D, bs] in all 4 CacheModes).
  // Use v_lanes = (bs * elem_bytes) / 16 (1, 2, or 4) coalesced uint4 lanes per d.
  const i32_t v_lanes = kIsInt8 ? (block_size >> 4) : (block_size >> 3);
  const i32_t d_stride = kPagedAttnThreads / v_lanes;
  const i32_t d_idx0 = tid / v_lanes;
  const i32_t v_lane = tid & (v_lanes - 1);
  const i32_t d_iters = (head_size + d_stride - 1) / d_stride;
  const i32_t start_block = start_token / block_size;
  const i32_t end_block = (end_token + block_size - 1) / block_size;
  const uint4* v_pool_u4 = reinterpret_cast<const uint4*>(v_pool_raw);

  for (i32_t iter = 0; iter < d_iters; ++iter) {
    const i32_t d = d_idx0 + iter * d_stride;
    float acc = 0.0f;
    if (d < head_size) {
      for (i32_t lb = start_block; lb < end_block; ++lb) {
        const i32_t blk_start = lb * block_size;
        if (sliding_window > 0 && blk_start + block_size <= sliding_lower) {
          continue;
        }
        const i32_t blk_idx = seq_bt[lb];
        if (!paged_valid_blk(blk_idx, num_blocks)) {
          continue;
        }
        const i64_t v_vec_idx =
            ((static_cast<i64_t>(blk_idx) * num_kv_heads + kv_head) * head_size + d) *
                v_lanes +
            v_lane;
        const uint4 v4 = v_pool_u4[v_vec_idx];
        const u32_t words[4] = {v4.x, v4.y, v4.z, v4.w};
        const bool boundary = (blk_start < sliding_lower) ||
            (blk_start + block_size > end_token) || (blk_start < start_token);

        if constexpr (!kIsInt8) {
          const i32_t tok_base = blk_start + (v_lane << 3);
          if (!boundary) {
            const i32_t lbase = tok_base - start_token;
            #pragma unroll
            for (i32_t w = 0; w < 4; ++w) {
              const u32_t ww = words[w];
              acc = fmaf(s_logits[lbase + 2 * w],
                         paged_load_f16_or_bf16<kIsBf16Io>(static_cast<u16_t>(ww & 0xffffu)),
                         acc);
              acc = fmaf(s_logits[lbase + 2 * w + 1],
                         paged_load_f16_or_bf16<kIsBf16Io>(static_cast<u16_t>(ww >> 16)),
                         acc);
            }
          } else {
            #pragma unroll
            for (i32_t w = 0; w < 4; ++w) {
              const u32_t ww = words[w];
              const i32_t tok0 = tok_base + 2 * w;
              const i32_t tok1 = tok0 + 1;
              if (tok0 >= start_token && tok0 >= sliding_lower && tok0 < end_token) {
                acc = fmaf(s_logits[tok0 - start_token],
                           paged_load_f16_or_bf16<kIsBf16Io>(static_cast<u16_t>(ww & 0xffffu)),
                           acc);
              }
              if (tok1 >= start_token && tok1 >= sliding_lower && tok1 < end_token) {
                acc = fmaf(s_logits[tok1 - start_token],
                           paged_load_f16_or_bf16<kIsBf16Io>(static_cast<u16_t>(ww >> 16)),
                           acc);
              }
            }
          }
        } else {
          const i32_t tok_base = blk_start + (v_lane << 4);
          if (!boundary) {
            const i32_t lbase = tok_base - start_token;
            #pragma unroll
            for (i32_t w = 0; w < 4; ++w) {
              const u32_t ww = words[w];
              acc = fmaf(s_logits[lbase + 4 * w + 0],
                         static_cast<float>(static_cast<i8_t>(ww & 0xffu)), acc);
              acc = fmaf(s_logits[lbase + 4 * w + 1],
                         static_cast<float>(static_cast<i8_t>((ww >> 8) & 0xffu)), acc);
              acc = fmaf(s_logits[lbase + 4 * w + 2],
                         static_cast<float>(static_cast<i8_t>((ww >> 16) & 0xffu)), acc);
              acc = fmaf(s_logits[lbase + 4 * w + 3],
                         static_cast<float>(static_cast<i8_t>((ww >> 24) & 0xffu)), acc);
            }
          } else {
            #pragma unroll
            for (i32_t w = 0; w < 4; ++w) {
              const u32_t ww = words[w];
              #pragma unroll
              for (i32_t b = 0; b < 4; ++b) {
                const i32_t tok = tok_base + 4 * w + b;
                if (tok >= start_token && tok >= sliding_lower && tok < end_token) {
                  const float vf =
                      static_cast<float>(static_cast<i8_t>((ww >> (8 * b)) & 0xffu));
                  acc = fmaf(s_logits[tok - start_token], vf, acc);
                }
              }
            }
          }
        }
      }
    }

    // Intra-warp reduction across v_lanes (all 32 lanes converge).
    if (v_lanes >= 2) {
      acc += __shfl_xor_sync(0xffffffffu, acc, 1);
    }
    if (v_lanes >= 4) {
      acc += __shfl_xor_sync(0xffffffffu, acc, 2);
    }

    if (d < head_size && v_lane == 0) {
      if constexpr (IsV2) {
        const i64_t part_off =
            (static_cast<i64_t>(q_row) * num_q_heads + q_head) * max_num_partitions +
            part_idx;
        tmp_out[part_off * head_size + d] = acc;
      } else {
        float val;
        if constexpr (!kIsInt8) {
          val = acc / (total_exp_sum + 1e-6f);
        } else {
          val = (total_exp_sum == 0.0f) ? 0.0f : (acc / total_exp_sum);
        }
        out[(static_cast<i64_t>(q_row) * num_q_heads + q_head) * head_size + d] =
            paged_store_f16_or_bf16<kIsBf16Io>(val);
      }
    }
  }
}
)cuda"
R"cuda(
// =============================================================================
// Kernel 3B: Grouped GQA-16 D=128 PagedAttention & Varlen (V1 & V2 Stage 1)
//   One 512-thread CTA (16 warps) per (q_row, kv_head, part_idx) shares K/V
//   global loads in SMEM across all 16 Q heads in the GQA-16 group (16x KV
//   DRAM bandwidth reduction). Online softmax per block emits unnormalized
//   `tmp_out` + `max_logits` + `exp_sums` compatible with Stage-2
//   `mlx_paged_attention_v2_reduce_cuda` when `IsV2 == true`.
//   CacheMode 1: BF16 vLLM  (K [nb, Hkv, 16, bs, 8], V [nb, Hkv, 128, bs])
//   CacheMode 2: INT8 vLLM  (K [nb, Hkv, 8, bs, 16], V [nb, Hkv, 128, bs])
//   CacheMode 3: INT8 KTM   (K [nb, Hkv, bs, 128],   V [nb, Hkv, 128, bs])
// Grid: dim3(num_rows, num_kv_heads, IsV2 ? max_num_partitions : 1)
// Block: dim3(512, 1, 1)
// =============================================================================
template <int CacheMode, bool IsVarlen, bool IsV2>
__global__ __launch_bounds__(512) void mlx_paged_attention_grouped_gqa16_d128_cuda(
    float* __restrict__ exp_sums,
    float* __restrict__ max_logits,
    float* __restrict__ tmp_out,
    u16_t* __restrict__ out,
    const u16_t* __restrict__ q,
    const void* __restrict__ k_pool_raw,
    const void* __restrict__ v_pool_raw,
    const float* __restrict__ k_scale,
    const float* __restrict__ v_scale,
    const i32_t* __restrict__ block_table,
    const i32_t* __restrict__ seq_lens,
    const i32_t* __restrict__ cu_seqlens_q,
    const float* __restrict__ score_scales,
    i32_t num_seqs,
    i32_t num_q_heads,
    i32_t num_kv_heads,
    i32_t head_size,
    i32_t block_size,
    i32_t max_blocks_per_seq,
    i32_t max_num_partitions,
    i32_t sliding_window,
    float scale,
    float softcapping,
    i32_t partition_size,
    i32_t num_blocks) {
  (void)head_size;
  constexpr bool kIsInt8 = (CacheMode == 2 || CacheMode == 3);
  constexpr i32_t kSmemU4 = kIsInt8 ? 256 : 512;

  __shared__ uint4 s_k_u4[kSmemU4];
  __shared__ uint4 s_v_u4[kSmemU4];
  __shared__ float s_k_scale[32];
  __shared__ float s_v_scale[32];
  (void)s_k_scale;
  (void)s_v_scale;

  const i32_t q_row = static_cast<i32_t>(blockIdx.x);
  const i32_t kv_head = static_cast<i32_t>(blockIdx.y);
  const i32_t part_idx = IsV2 ? static_cast<i32_t>(blockIdx.z) : 0;
  const i32_t tid = static_cast<i32_t>(threadIdx.x);
  const i32_t warp_id = tid >> 5;
  const i32_t lane_id = tid & 31;
  const i32_t q_head = kv_head * 16 + warp_id;
  const i32_t d0 = lane_id * 4;

  i32_t seq_idx = q_row;
  i32_t eff_len = 0;
  if constexpr (IsVarlen) {
    i32_t lo = 0;
    i32_t hi = num_seqs - 1;
    while (lo < hi) {
      const i32_t mid = (lo + hi + 1) >> 1;
      if (cu_seqlens_q[mid] <= q_row) {
        lo = mid;
      } else {
        hi = mid - 1;
      }
    }
    seq_idx = lo;
    const i32_t q_start = cu_seqlens_q[seq_idx];
    const i32_t q_len = cu_seqlens_q[seq_idx + 1] - q_start;
    const i32_t q_pos = q_row - q_start;
    eff_len = seq_lens[seq_idx] - q_len + q_pos + 1;
  } else {
    eff_len = seq_lens[seq_idx];
  }

  const i32_t sliding_lower =
      (sliding_window > 0 && eff_len > sliding_window) ? (eff_len - sliding_window) : 0;
  const i32_t start_token = IsV2 ? (part_idx * partition_size) : 0;
  const i32_t end_token = IsV2
      ? ((start_token + partition_size < eff_len) ? (start_token + partition_size)
                                                  : eff_len)
      : eff_len;

  // Early exit for empty or fully sliding-window-evicted partitions.
  if (start_token >= eff_len || end_token <= sliding_lower) {
    if constexpr (IsV2) {
      const i64_t part_off =
          (static_cast<i64_t>(q_row) * num_q_heads + q_head) * max_num_partitions + part_idx;
      if (lane_id == 0) {
        max_logits[part_off] = paged_neg_inf();
        exp_sums[part_off] = 0.0f;
      }
      float* part_out = tmp_out + part_off * 128;
      #pragma unroll
      for (i32_t j = 0; j < 4; ++j) {
        part_out[d0 + j] = 0.0f;
      }
    } else {
      u16_t* row_out =
          out + (static_cast<i64_t>(q_row) * num_q_heads + q_head) * 128;
      #pragma unroll
      for (i32_t j = 0; j < 4; ++j) {
        row_out[d0 + j] = 0u;
      }
    }
    return;
  }

  // Load each warp's Q head vector (128 dims -> 4 dims/lane in registers).
  const i64_t q_base = (static_cast<i64_t>(q_row) * num_q_heads + q_head) * 128;
  float q_reg[4];
  #pragma unroll
  for (i32_t j = 0; j < 4; ++j) {
    q_reg[j] = paged_bf16_to_f32(q[q_base + d0 + j]);
  }

  float eff_scale = scale;
  if constexpr (kIsInt8) {
    if (score_scales != nullptr) {
      eff_scale = score_scales[static_cast<i64_t>(q_row) * num_q_heads + q_head];
    }
  }

  float o_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  float row_max = paged_neg_inf();
  float row_sum = 0.0f;

  u16_t* s_k_u16 = reinterpret_cast<u16_t*>(s_k_u4);
  i8_t* s_k_i8 = reinterpret_cast<i8_t*>(s_k_u4);
  u16_t* s_v_u16 = reinterpret_cast<u16_t*>(s_v_u4);
  i8_t* s_v_i8 = reinterpret_cast<i8_t*>(s_v_u4);
  (void)s_k_u16;
  (void)s_k_i8;
  (void)s_v_u16;
  (void)s_v_i8;

  const uint4* k_pool_u4 = reinterpret_cast<const uint4*>(k_pool_raw);
  const uint4* v_pool_u4 = reinterpret_cast<const uint4*>(v_pool_raw);
  const i32_t* seq_bt =
      block_table + static_cast<i64_t>(seq_idx) * max_blocks_per_seq;

  constexpr i32_t kChunks = kIsInt8 ? 8 : 16;
  const i32_t k_total_vecs = kChunks * block_size;
  const i32_t v_chunks = kIsInt8 ? (block_size >> 4) : (block_size >> 3);
  const i32_t v_total_vecs = 128 * v_chunks;

  const i32_t first_active_tok =
      (start_token > sliding_lower) ? start_token : sliding_lower;
  const i32_t start_block = first_active_tok / block_size;
  const i32_t end_block = (end_token + block_size - 1) / block_size;

  for (i32_t lb = start_block; lb < end_block; ++lb) {
    const i32_t blk_idx = seq_bt[lb];
    if (!paged_valid_blk(blk_idx, num_blocks)) {
      continue;
    }
    const i64_t bh = static_cast<i64_t>(blk_idx) * num_kv_heads + kv_head;
    const i32_t blk_start = lb * block_size;
    const i32_t blk_tokens = (blk_start + block_size <= end_token)
        ? block_size
        : (end_token - blk_start);

    // 1. All 512 threads cooperatively stage K [bs, 128] and transposed V [bs, 128].
    for (i32_t idx = tid; idx < k_total_vecs; idx += 512) {
      if constexpr (CacheMode == 3) {
        s_k_u4[idx] = k_pool_u4[bh * k_total_vecs + idx];
      } else {
        const i32_t c = idx / block_size;
        const i32_t t = idx % block_size;
        s_k_u4[t * kChunks + c] = k_pool_u4[bh * k_total_vecs + idx];
      }
    }
    for (i32_t idx = tid; idx < v_total_vecs; idx += 512) {
      const i32_t d = idx / v_chunks;
      const i32_t vc = idx % v_chunks;
      const uint4 v4 = v_pool_u4[bh * v_total_vecs + idx];
      const u32_t words[4] = {v4.x, v4.y, v4.z, v4.w};
      if constexpr (!kIsInt8) {
        const i32_t t0 = vc << 3;
        #pragma unroll
        for (i32_t w = 0; w < 4; ++w) {
          const u32_t ww = words[w];
          s_v_u16[(t0 + 2 * w) * 128 + d] = static_cast<u16_t>(ww & 0xffffu);
          s_v_u16[(t0 + 2 * w + 1) * 128 + d] = static_cast<u16_t>(ww >> 16);
        }
      } else {
        const i32_t t0 = vc << 4;
        #pragma unroll
        for (i32_t w = 0; w < 4; ++w) {
          const u32_t ww = words[w];
          s_v_i8[(t0 + 4 * w + 0) * 128 + d] = static_cast<i8_t>(ww & 0xffu);
          s_v_i8[(t0 + 4 * w + 1) * 128 + d] = static_cast<i8_t>((ww >> 8) & 0xffu);
          s_v_i8[(t0 + 4 * w + 2) * 128 + d] = static_cast<i8_t>((ww >> 16) & 0xffu);
          s_v_i8[(t0 + 4 * w + 3) * 128 + d] = static_cast<i8_t>((ww >> 24) & 0xffu);
        }
      }
    }
    if constexpr (kIsInt8) {
      if (tid < block_size) {
        const i64_t sc_idx = bh * block_size + tid;
        s_k_scale[tid] = k_scale[sc_idx];
        s_v_scale[tid] = v_scale[sc_idx];
      }
    }
    __syncthreads();

    // 2. Per-warp Q * K^T + online softmax across all 16 Q heads in parallel.
    float my_score = 0.0f;
    for (i32_t t = 0; t < blk_tokens; ++t) {
      if (blk_start + t < first_active_tok) {
        continue;
      }
      float dot;
      if constexpr (!kIsInt8) {
        const uint2 kv =
            reinterpret_cast<const uint2*>(s_k_u16 + t * 128)[lane_id];
        dot = fmaf(q_reg[0], paged_bf16_to_f32(static_cast<u16_t>(kv.x & 0xffffu)), 0.0f);
        dot = fmaf(q_reg[1], paged_bf16_to_f32(static_cast<u16_t>(kv.x >> 16)), dot);
        dot = fmaf(q_reg[2], paged_bf16_to_f32(static_cast<u16_t>(kv.y & 0xffffu)), dot);
        dot = fmaf(q_reg[3], paged_bf16_to_f32(static_cast<u16_t>(kv.y >> 16)), dot);
      } else {
        const u32_t kv =
            reinterpret_cast<const u32_t*>(s_k_i8 + t * 128)[lane_id];
        dot = fmaf(q_reg[0], static_cast<float>(static_cast<i8_t>(kv & 0xffu)), 0.0f);
        dot = fmaf(q_reg[1], static_cast<float>(static_cast<i8_t>((kv >> 8) & 0xffu)), dot);
        dot = fmaf(q_reg[2], static_cast<float>(static_cast<i8_t>((kv >> 16) & 0xffu)), dot);
        dot = fmaf(q_reg[3], static_cast<float>(static_cast<i8_t>((kv >> 24) & 0xffu)), dot);
      }
      dot = paged_warp_sum(dot);
      if (lane_id == t) {
        my_score = dot;
      }
    }

    const bool valid =
        (lane_id < blk_tokens) && (blk_start + lane_id >= first_active_tok);
    float s = paged_neg_inf();
    if (valid) {
      if constexpr (kIsInt8) {
        s = (my_score * s_k_scale[lane_id]) * eff_scale;
      } else {
        s = my_score * eff_scale;
      }
      if (softcapping != 1.0f) {
        s = tanhf(s / softcapping) * softcapping;
      }
    }

    const float blk_max = paged_warp_nan_prop_max(s);
    const float new_max = paged_nan_prop_max(row_max, blk_max);
    float rescale;
    if (row_max != paged_neg_inf() || (row_max != row_max)) {
      rescale = (new_max == row_max) ? 1.0f : expf(row_max - new_max);
    } else {
      rescale = 0.0f;
    }
    float p = valid ? expf(s - new_max) : 0.0f;
    const float blk_sum = paged_warp_sum(p);
    row_sum = row_sum * rescale + blk_sum;
    row_max = new_max;
    if constexpr (kIsInt8) {
      p = valid ? (p * s_v_scale[lane_id]) : 0.0f;
    }

    // 3. Per-warp rescale + P * V accumulation from SMEM.
    if (rescale != 1.0f) {
      #pragma unroll
      for (i32_t j = 0; j < 4; ++j) {
        o_acc[j] *= rescale;
      }
    }
    for (i32_t t = 0; t < blk_tokens; ++t) {
      if (blk_start + t < first_active_tok) {
        continue;
      }
      const float pt = __shfl_sync(0xffffffffu, p, t);
      if (pt == 0.0f) {
        continue;
      }
      if constexpr (!kIsInt8) {
        const uint2 vv =
            reinterpret_cast<const uint2*>(s_v_u16 + t * 128)[lane_id];
        o_acc[0] = fmaf(pt, paged_bf16_to_f32(static_cast<u16_t>(vv.x & 0xffffu)), o_acc[0]);
        o_acc[1] = fmaf(pt, paged_bf16_to_f32(static_cast<u16_t>(vv.x >> 16)), o_acc[1]);
        o_acc[2] = fmaf(pt, paged_bf16_to_f32(static_cast<u16_t>(vv.y & 0xffffu)), o_acc[2]);
        o_acc[3] = fmaf(pt, paged_bf16_to_f32(static_cast<u16_t>(vv.y >> 16)), o_acc[3]);
      } else {
        const u32_t vv =
            reinterpret_cast<const u32_t*>(s_v_i8 + t * 128)[lane_id];
        o_acc[0] = fmaf(pt, static_cast<float>(static_cast<i8_t>(vv & 0xffu)), o_acc[0]);
        o_acc[1] = fmaf(pt, static_cast<float>(static_cast<i8_t>((vv >> 8) & 0xffu)), o_acc[1]);
        o_acc[2] = fmaf(pt, static_cast<float>(static_cast<i8_t>((vv >> 16) & 0xffu)), o_acc[2]);
        o_acc[3] = fmaf(pt, static_cast<float>(static_cast<i8_t>((vv >> 24) & 0xffu)), o_acc[3]);
      }
    }
    __syncthreads();
  }

  // Write V2 unnormalized partials + stats, or V1 normalized BF16 output.
  if constexpr (IsV2) {
    const i64_t part_off =
        (static_cast<i64_t>(q_row) * num_q_heads + q_head) * max_num_partitions + part_idx;
    if (lane_id == 0) {
      max_logits[part_off] = row_max;
      exp_sums[part_off] = row_sum;
    }
    float* part_out = tmp_out + part_off * 128;
    #pragma unroll
    for (i32_t j = 0; j < 4; ++j) {
      part_out[d0 + j] = o_acc[j];
    }
  } else {
    u16_t* row_out =
        out + (static_cast<i64_t>(q_row) * num_q_heads + q_head) * 128;
    #pragma unroll
    for (i32_t j = 0; j < 4; ++j) {
      float val;
      if constexpr (!kIsInt8) {
        val = o_acc[j] / (row_sum + 1e-6f);
      } else {
        val = (row_sum == 0.0f) ? 0.0f : (o_acc[j] / row_sum);
      }
      row_out[d0 + j] = paged_f32_to_bf16(val);
    }
  }
}
)cuda"
R"cuda(
// =============================================================================
// Kernel 4: PagedAttention V2 Stage-2 Reduction
//   OutMode 0: FP16 (divides by den + 1e-6f)
//   OutMode 1: BF16 (divides by den + 1e-6f)
//   OutMode 2: INT8 -> BF16 (den == 0 ? 0 : num / den; propagates NaN)
// Grid: dim3(num_rows, num_q_heads, 1), Block: dim3(256, 1, 1)
// =============================================================================
template <int OutMode, bool IsVarlen>
__global__ void mlx_paged_attention_v2_reduce_cuda(
    u16_t* __restrict__ out,
    const float* __restrict__ exp_sums,
    const float* __restrict__ max_logits,
    const float* __restrict__ tmp_out,
    const i32_t* __restrict__ seq_lens,
    const i32_t* __restrict__ cu_seqlens_q,
    i32_t num_seqs,
    i32_t num_q_heads,
    i32_t head_size,
    i32_t max_num_partitions,
    i32_t partition_size) {
  __shared__ float s_weights[512];
  __shared__ float s_red[kPagedAttnWarps];
  __shared__ float s_max_val;
  __shared__ float s_sum_val;

  constexpr bool kIsBf16Out = (OutMode != 0);
  constexpr bool kIsInt8Out = (OutMode == 2);

  const i32_t q_row = static_cast<i32_t>(blockIdx.x);
  const i32_t q_head = static_cast<i32_t>(blockIdx.y);
  const i32_t tid = static_cast<i32_t>(threadIdx.x);
  const i32_t warp_id = tid >> 5;
  const i32_t lane_id = tid & 31;

  i32_t eff_len = 0;
  if constexpr (IsVarlen) {
    i32_t lo = 0;
    i32_t hi = num_seqs - 1;
    while (lo < hi) {
      const i32_t mid = (lo + hi + 1) >> 1;
      if (cu_seqlens_q[mid] <= q_row) {
        lo = mid;
      } else {
        hi = mid - 1;
      }
    }
    const i32_t q_start = cu_seqlens_q[lo];
    const i32_t q_len = cu_seqlens_q[lo + 1] - q_start;
    const i32_t q_pos = q_row - q_start;
    eff_len = seq_lens[lo] - q_len + q_pos + 1;
  } else {
    eff_len = seq_lens[q_row];
  }

  const i64_t out_row_base =
      (static_cast<i64_t>(q_row) * num_q_heads + q_head) * head_size;
  if (eff_len <= 0) {
    for (i32_t d = tid; d < head_size; d += kPagedAttnThreads) {
      out[out_row_base + d] = 0u;
    }
    return;
  }

  const i32_t num_parts =
      (eff_len + partition_size - 1) / partition_size;
  const i64_t base_part =
      (static_cast<i64_t>(q_row) * num_q_heads + q_head) * max_num_partitions;

  float local_max = paged_neg_inf();
  for (i32_t p = tid; p < num_parts; p += kPagedAttnThreads) {
    local_max = paged_nan_prop_max(local_max, max_logits[base_part + p]);
  }
  local_max = paged_warp_nan_prop_max(local_max);
  if (lane_id == 0) {
    s_red[warp_id] = local_max;
  }
  __syncthreads();
  if (warp_id == 0) {
    float wm = (lane_id < kPagedAttnWarps) ? s_red[lane_id] : paged_neg_inf();
    wm = paged_nan_prop_max(wm, __shfl_xor_sync(0xffffffffu, wm, 4));
    wm = paged_nan_prop_max(wm, __shfl_xor_sync(0xffffffffu, wm, 2));
    wm = paged_nan_prop_max(wm, __shfl_xor_sync(0xffffffffu, wm, 1));
    if (lane_id == 0) {
      s_max_val = wm;
    }
  }
  __syncthreads();
  const float global_max = s_max_val;

  float local_den = 0.0f;
  for (i32_t p = tid; p < num_parts; p += kPagedAttnThreads) {
    const float e = exp_sums[base_part + p];
    const float w =
        (e != 0.0f) ? expf(max_logits[base_part + p] - global_max) : 0.0f;
    if (p < 512) {
      s_weights[p] = w;
    }
    local_den = fmaf(e, w, local_den);
  }
  local_den = paged_warp_sum(local_den);
  if (lane_id == 0) {
    s_red[warp_id] = local_den;
  }
  __syncthreads();
  if (warp_id == 0) {
    float ws = (lane_id < kPagedAttnWarps) ? s_red[lane_id] : 0.0f;
    ws += __shfl_xor_sync(0xffffffffu, ws, 4);
    ws += __shfl_xor_sync(0xffffffffu, ws, 2);
    ws += __shfl_xor_sync(0xffffffffu, ws, 1);
    if (lane_id == 0) {
      s_sum_val = ws;
    }
  }
  __syncthreads();
  const float den = s_sum_val;

  for (i32_t d = tid; d < head_size; d += kPagedAttnThreads) {
    float num = 0.0f;
    const i64_t tmp_base = base_part * head_size + d;
    for (i32_t p = 0; p < num_parts; ++p) {
      float w;
      if (p < 512) {
        w = s_weights[p];
      } else {
        const float e = exp_sums[base_part + p];
        w = (e != 0.0f) ? expf(max_logits[base_part + p] - global_max) : 0.0f;
      }
      if (w != 0.0f) {
        num = fmaf(tmp_out[tmp_base + static_cast<i64_t>(p) * head_size], w, num);
      }
    }
    float val;
    if constexpr (!kIsInt8Out) {
      val = num / (den + 1e-6f);
    } else {
      val = (den == 0.0f) ? 0.0f : (num / den);
    }
    out[out_row_base + d] = paged_store_f16_or_bf16<kIsBf16Out>(val);
  }
}

// =============================================================================
// Kernel 5: PagedQueryCodes (D = 128 or 256, 4 lanes per (row, head))
//   Exact IEEE __fdiv_rn, 0x1p-100f threshold, 0x7f80u finiteness NaN guard,
//   codes stored as BF16 integers [-127..127] (signed-zero -> +0 via int cast),
//   score_scales = (D == 256 ? 0.0625f : 0.08838834764831845f) * row_scale.
// Grid: dim3((rows * query_heads + 63) / 64, 1, 1), Block: dim3(256, 1, 1)
// =============================================================================
template <int HeadDim>
__global__ void mlx_paged_query_codes_cuda(
    const u16_t* __restrict__ q,
    const i32_t* __restrict__ positions,
    u16_t* __restrict__ codes,
    float* __restrict__ score_scales,
    u32_t rows,
    u32_t query_heads,
    u32_t from,
    float scale) {
  constexpr i32_t kQuarter = HeadDim / 4;
  constexpr i32_t kVecs = kQuarter / 4;
  constexpr float kInvSqrtD =
      (HeadDim == 256) ? 0.0625f : 0.08838834764831845f;

  const u64_t total_pairs = static_cast<u64_t>(rows) * query_heads;
  const u64_t lane_global =
      static_cast<u64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const u64_t pair_idx = lane_global >> 2;
  const u32_t sub_lane = static_cast<u32_t>(lane_global & 3u);

  const bool active = pair_idx < total_pairs;
  const u32_t row = active ? static_cast<u32_t>(pair_idx / query_heads) : 0u;
  const u32_t pos = active ? static_cast<u32_t>(positions[row]) : 0u;
  const bool quantize = active && (pos >= from);

  const u64_t first = pair_idx * HeadDim + sub_lane * kQuarter;
  const uint2* src_u2 = reinterpret_cast<const uint2*>(q + first);
  uint2* dst_u2 = reinterpret_cast<uint2*>(codes + first);

  if (active && !quantize) {
    #pragma unroll
    for (i32_t i = 0; i < kVecs; ++i) {
      dst_u2[i] = src_u2[i];
    }
    if (sub_lane == 0u) {
      score_scales[pair_idx] = scale;
    }
  }

  float maximum = 0.0f;
  u32_t finite = 1u;
  if (quantize) {
    #pragma unroll
    for (i32_t i = 0; i < kVecs; ++i) {
      const uint2 v = src_u2[i];
      const u16_t b0 = static_cast<u16_t>(v.x & 0xffffu);
      const u16_t b1 = static_cast<u16_t>(v.x >> 16);
      const u16_t b2 = static_cast<u16_t>(v.y & 0xffffu);
      const u16_t b3 = static_cast<u16_t>(v.y >> 16);
      if ((b0 & 0x7f80u) == 0x7f80u || (b1 & 0x7f80u) == 0x7f80u ||
          (b2 & 0x7f80u) == 0x7f80u || (b3 & 0x7f80u) == 0x7f80u) {
        finite = 0u;
      }
      maximum = fmaxf(maximum, fabsf(paged_bf16_to_f32(b0)));
      maximum = fmaxf(maximum, fabsf(paged_bf16_to_f32(b1)));
      maximum = fmaxf(maximum, fabsf(paged_bf16_to_f32(b2)));
      maximum = fmaxf(maximum, fabsf(paged_bf16_to_f32(b3)));
    }
  }

  // Keep all 32 warp lanes active through the 4-lane XOR shuffles.
  maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffffu, maximum, 1));
  maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffffu, maximum, 2));
  finite &= __shfl_xor_sync(0xffffffffu, finite, 1);
  finite &= __shfl_xor_sync(0xffffffffu, finite, 2);

  if (quantize) {
    const bool coded = maximum > 0x1p-100f;
    const float row_scale = coded ? __fdiv_rn(maximum, 127.0f) : 0.0f;
    const float inv = coded ? __fdiv_rn(127.0f, maximum) : 0.0f;
    #pragma unroll
    for (i32_t i = 0; i < kVecs; ++i) {
      const uint2 v = src_u2[i];
      const u16_t q0 = paged_f32_to_bf16(static_cast<float>(
          paged_clamp_i8_q(paged_bf16_to_f32(static_cast<u16_t>(v.x & 0xffffu)) * inv)));
      const u16_t q1 = paged_f32_to_bf16(static_cast<float>(
          paged_clamp_i8_q(paged_bf16_to_f32(static_cast<u16_t>(v.x >> 16)) * inv)));
      const u16_t q2 = paged_f32_to_bf16(static_cast<float>(
          paged_clamp_i8_q(paged_bf16_to_f32(static_cast<u16_t>(v.y & 0xffffu)) * inv)));
      const u16_t q3 = paged_f32_to_bf16(static_cast<float>(
          paged_clamp_i8_q(paged_bf16_to_f32(static_cast<u16_t>(v.y >> 16)) * inv)));
      uint2 packed;
      packed.x = static_cast<u32_t>(q0) | (static_cast<u32_t>(q1) << 16);
      packed.y = static_cast<u32_t>(q2) | (static_cast<u32_t>(q3) << 16);
      dst_u2[i] = packed;
    }
    if (sub_lane == 0u) {
      const u32_t scale_bits =
          (finite != 0u) ? __float_as_uint(row_scale) : 0x7fc00000u;
      score_scales[pair_idx] = kInvSqrtD * __uint_as_float(scale_bits);
    }
  }
}
)cuda"
R"cuda(
// =============================================================================
// Kernel 6: PagedPrefillAttention Split-K (8 warps per CTA sharing K/V SMEM)
//   CacheMode 0: BF16 vLLM (K [nb, Hkv, D/8, bs, 8],  V [nb, Hkv, D, bs])
//   CacheMode 1: INT8 vLLM (K [nb, Hkv, D/16, bs, 16], V [nb, Hkv, D, bs])
//   CacheMode 2: INT8 KTM  (K [nb, Hkv, bs, D],       V [nb, Hkv, D, bs])
//   Int8Queries: exact paged_int8_activation_block + dp4a.s32.s32 scoring
// Grid:  dim3((rows * group + 7) / 8, num_kv_heads, splits)
// Block: dim3(256, 1, 1), Dynamic SMEM: block_size * head_size * elem_bytes
// =============================================================================
template <int CacheMode, bool Int8Queries>
__global__ void mlx_paged_prefill_split_cuda(
    const u16_t* __restrict__ q,
    const void* __restrict__ k_pool_raw,
    const void* __restrict__ v_pool_raw,
    const float* __restrict__ k_scale,
    const float* __restrict__ v_scale,
    const i32_t* __restrict__ block_table,
    float* __restrict__ workspace,
    u16_t* __restrict__ out,
    const u16_t* __restrict__ gate,
    i64_t stats_offset,
    i64_t gate_row_stride,
    i32_t committed_tokens,
    i32_t rows,
    i32_t splits,
    i32_t block_size,
    i32_t num_q_heads,
    i32_t num_kv_heads,
    i32_t head_size,
    float scale,
    i32_t sliding_window,
    const u32_t* __restrict__ tree_rows,
    i32_t num_blocks) {
  extern __shared__ u32_t s_dyn[];
  __shared__ float s_k_scale[32];
  __shared__ float s_v_scale[32];
  (void)s_k_scale;
  (void)s_v_scale;

  constexpr bool kIsInt8 = (CacheMode == 1 || CacheMode == 2);

  const i32_t fused_tile = static_cast<i32_t>(blockIdx.x);
  const i32_t kv_head = static_cast<i32_t>(blockIdx.y);
  const i32_t split = static_cast<i32_t>(blockIdx.z);
  const i32_t tid = static_cast<i32_t>(threadIdx.x);
  const i32_t warp_id = tid >> 5;
  const i32_t lane_id = tid & 31;

  const i32_t group = num_q_heads / num_kv_heads;
  const i32_t num_fused = rows * group;
  const i32_t fused_idx = fused_tile * 8 + warp_id;
  const bool warp_active = fused_idx < num_fused;
  const i32_t my_row = warp_active ? (fused_idx / group) : 0;
  const i32_t my_q_head =
      warp_active ? (kv_head * group + (fused_idx % group)) : 0;
  const bool has_tree = (tree_rows != nullptr);
  u32_t my_anc_mask = 0u;
  i32_t my_depth = my_row;
  if (has_tree && warp_active) {
    my_anc_mask = __ldg(&tree_rows[my_row * 2]);
    my_depth = static_cast<i32_t>(__ldg(&tree_rows[my_row * 2 + 1]));
  }
  const i32_t my_causal_end = has_tree
      ? (committed_tokens + rows)
      : (committed_tokens + my_row + 1);
  const i32_t my_q_pos_end = has_tree
      ? (committed_tokens + my_depth + 1)
      : my_causal_end;
  const i32_t my_sliding_lower =
      (sliding_window > 0 && my_q_pos_end > sliding_window)
          ? (my_q_pos_end - sliding_window)
          : 0;

  // CTA-uniform active block range across all active warps in this 8-warp tile.
  const i32_t tile_first_row = (fused_tile * 8) / group;
  const i32_t tile_last_fused =
      ((fused_tile * 8 + 7) < (num_fused - 1)) ? (fused_tile * 8 + 7) : (num_fused - 1);
  const i32_t tile_last_row = tile_last_fused / group;
  i32_t tile_min_k = 0;
  if (sliding_window > 0) {
    if (has_tree) {
      i32_t min_d = static_cast<i32_t>(__ldg(&tree_rows[tile_first_row * 2 + 1]));
      for (i32_t r = tile_first_row + 1; r <= tile_last_row; ++r) {
        const i32_t dr = static_cast<i32_t>(__ldg(&tree_rows[r * 2 + 1]));
        if (dr < min_d) {
          min_d = dr;
        }
      }
      const i32_t min_q_end = committed_tokens + min_d + 1;
      tile_min_k = (min_q_end > sliding_window) ? (min_q_end - sliding_window) : 0;
      if (tile_min_k > committed_tokens) {
        tile_min_k = committed_tokens;
      }
    } else {
      const i32_t tile_first_causal_end = committed_tokens + tile_first_row + 1;
      tile_min_k = (tile_first_causal_end > sliding_window)
          ? (tile_first_causal_end - sliding_window)
          : 0;
    }
  }
  const i32_t tile_first_block = tile_min_k / block_size;
  const i32_t tile_visible_tokens = has_tree
      ? (committed_tokens + rows)
      : (committed_tokens + tile_last_row + 1);
  const i32_t tile_blocks = (tile_visible_tokens + block_size - 1) / block_size;
  const i32_t active_blocks =
      (tile_blocks > tile_first_block) ? (tile_blocks - tile_first_block) : 0;
  const i32_t blocks_per_split =
      (active_blocks > 0) ? ((active_blocks + splits - 1) / splits) : 0;
  const i32_t blk_begin = tile_first_block + split * blocks_per_split;
  const i32_t blk_end = (active_blocks > 0 && blk_begin + blocks_per_split < tile_blocks)
      ? (blk_begin + blocks_per_split)
      : tile_blocks;

  float* stats = workspace + stats_offset;

  // CTA-uniform early exit when this split has no blocks for this tile.
  if (blk_begin >= blk_end) {
    if (warp_active) {
      if (splits == 1) {
        u16_t* row_out =
            out + (static_cast<i64_t>(my_row) * num_q_heads + my_q_head) * head_size;
        for (i32_t d = lane_id; d < head_size; d += 32) {
          row_out[d] = 0u;
        }
      } else {
        const i64_t slot =
            (static_cast<i64_t>(my_row) * num_q_heads + my_q_head) * splits + split;
        if (lane_id == 0) {
          stats[slot * 2 + 0] = paged_neg_inf();
          stats[slot * 2 + 1] = 0.0f;
        }
        float* part_out = workspace + slot * head_size;
        for (i32_t d = lane_id; d < head_size; d += 32) {
          part_out[d] = 0.0f;
        }
      }
    }
    return;
  }

  // Load query vector into warp registers (or quantize for Int8Queries).
  const i32_t d_iters = (head_size + 31) >> 5;
  float q_reg[16];
  u32_t q_i8[2];
  q_i8[0] = 0u;
  q_i8[1] = 0u;
  (void)q_reg;
  (void)q_i8;
  float my_score_scale = (head_size == 256)
      ? 0.0625f
      : ((head_size == 128) ? 0.08838834764831845f : scale);

  if (warp_active) {
    const i64_t q_base =
        (static_cast<i64_t>(my_row) * num_q_heads + my_q_head) * head_size;
    if constexpr (Int8Queries) {
      // HeadDim is 128 (4 elems/lane -> 1 u32) or 256 (8 elems/lane -> 2 u32).
      const i32_t n_words = head_size >> 7;
      float qf[8];
      float maximum = 0.0f;
      u32_t finite = 1u;
      #pragma unroll
      for (i32_t w = 0; w < 2; ++w) {
        if (w < n_words) {
          const i32_t d0 = w * 128 + lane_id * 4;
          #pragma unroll
          for (i32_t j = 0; j < 4; ++j) {
            const u16_t bits = q[q_base + d0 + j];
            if ((bits & 0x7f80u) == 0x7f80u) {
              finite = 0u;
            }
            const float vf = paged_bf16_to_f32(bits);
            qf[w * 4 + j] = vf;
            maximum = fmaxf(maximum, fabsf(vf));
          }
        }
      }
      maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffffu, maximum, 16));
      maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffffu, maximum, 8));
      maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffffu, maximum, 4));
      maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffffu, maximum, 2));
      maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffffu, maximum, 1));
      finite &= __shfl_xor_sync(0xffffffffu, finite, 16);
      finite &= __shfl_xor_sync(0xffffffffu, finite, 8);
      finite &= __shfl_xor_sync(0xffffffffu, finite, 4);
      finite &= __shfl_xor_sync(0xffffffffu, finite, 2);
      finite &= __shfl_xor_sync(0xffffffffu, finite, 1);

      const bool coded = maximum > 0x1p-100f;
      const float row_scale = coded ? __fdiv_rn(maximum, 127.0f) : 0.0f;
      const float inv = coded ? __fdiv_rn(127.0f, maximum) : 0.0f;
      const u32_t scale_bits =
          (finite != 0u) ? __float_as_uint(row_scale) : 0x7fc00000u;
      my_score_scale = my_score_scale * __uint_as_float(scale_bits);

      #pragma unroll
      for (i32_t w = 0; w < 2; ++w) {
        if (w < n_words) {
          const u32_t b0 = static_cast<u32_t>(
              static_cast<unsigned char>(static_cast<i8_t>(paged_clamp_i8_q(qf[w * 4 + 0] * inv))));
          const u32_t b1 = static_cast<u32_t>(
              static_cast<unsigned char>(static_cast<i8_t>(paged_clamp_i8_q(qf[w * 4 + 1] * inv))));
          const u32_t b2 = static_cast<u32_t>(
              static_cast<unsigned char>(static_cast<i8_t>(paged_clamp_i8_q(qf[w * 4 + 2] * inv))));
          const u32_t b3 = static_cast<u32_t>(
              static_cast<unsigned char>(static_cast<i8_t>(paged_clamp_i8_q(qf[w * 4 + 3] * inv))));
          q_i8[w] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
        }
      }
    } else {
      for (i32_t k = 0; k < d_iters; ++k) {
        const i32_t d = lane_id + k * 32;
        q_reg[k] = (d < head_size) ? paged_bf16_to_f32(q[q_base + d]) : 0.0f;
      }
    }
  }

  float o_acc[16];
  for (i32_t k = 0; k < d_iters; ++k) {
    o_acc[k] = 0.0f;
  }
  float row_max = paged_neg_inf();
  float row_sum = 0.0f;

  u16_t* s_kv_u16 = reinterpret_cast<u16_t*>(s_dyn);
  i8_t* s_kv_i8 = reinterpret_cast<i8_t*>(s_dyn);
  uint4* s_kv_u4 = reinterpret_cast<uint4*>(s_dyn);
  (void)s_kv_u16;
  (void)s_kv_i8;
  const uint4* k_pool_u4 = reinterpret_cast<const uint4*>(k_pool_raw);
  const uint4* v_pool_u4 = reinterpret_cast<const uint4*>(v_pool_raw);

  const i32_t k_chunks = kIsInt8 ? (head_size >> 4) : (head_size >> 3);
  const i32_t k_total_vecs = k_chunks * block_size;
  const i32_t v_chunks = kIsInt8 ? (block_size >> 4) : (block_size >> 3);
  const i32_t v_total_vecs = head_size * v_chunks;
)cuda"
R"cuda(
  for (i32_t lb = blk_begin; lb < blk_end; ++lb) {
    const i32_t blk_idx = block_table[lb];
    if (!paged_valid_blk(blk_idx, num_blocks)) {
      continue;
    }
    const i64_t bh = static_cast<i64_t>(blk_idx) * num_kv_heads + kv_head;
    const i32_t blk_start = lb * block_size;
    const i32_t blk_tokens = (blk_start + block_size <= tile_visible_tokens)
        ? block_size
        : (tile_visible_tokens - blk_start);

    // 1. All 256 threads cooperatively stage K [block_size, head_size] + scales.
    for (i32_t idx = tid; idx < k_total_vecs; idx += kPagedAttnThreads) {
      if constexpr (CacheMode == 2) {
        s_kv_u4[idx] = k_pool_u4[bh * k_total_vecs + idx];
      } else {
        const i32_t c = idx / block_size;
        const i32_t t = idx % block_size;
        s_kv_u4[t * k_chunks + c] = k_pool_u4[bh * k_total_vecs + idx];
      }
    }
    if constexpr (kIsInt8) {
      if (tid < block_size) {
        const i64_t sc_idx = bh * block_size + tid;
        s_k_scale[tid] = k_scale[sc_idx];
        s_v_scale[tid] = v_scale[sc_idx];
      }
    }
    __syncthreads();

    // 2. Per-warp Q * K^T + online softmax (lane t holds token t's weight p).
    const i32_t blk_min_floor = (has_tree && my_sliding_lower > committed_tokens)
        ? committed_tokens
        : my_sliding_lower;
    const bool has_valid_in_blk = warp_active && (blk_start < my_causal_end) &&
        (blk_start + blk_tokens > blk_min_floor);
    float rescale = 1.0f;
    float p = 0.0f;

    if (has_valid_in_blk) {
      float my_score = 0.0f;
      for (i32_t t = 0; t < blk_tokens; ++t) {
        float dot_f;
        if constexpr (Int8Queries) {
          const u32_t* k_row_u32 =
              reinterpret_cast<const u32_t*>(s_kv_i8 + t * head_size);
          i32_t idot = paged_dp4a_s32(q_i8[0], k_row_u32[lane_id], 0);
          if (head_size == 256) {
            idot = paged_dp4a_s32(q_i8[1], k_row_u32[32 + lane_id], idot);
          }
          dot_f = static_cast<float>(paged_warp_sum_i32(idot));
        } else {
          float dot = 0.0f;
          for (i32_t k = 0; k < d_iters; ++k) {
            const i32_t d = lane_id + k * 32;
            if (d < head_size) {
              float kf;
              if constexpr (kIsInt8) {
                kf = static_cast<float>(s_kv_i8[t * head_size + d]);
              } else {
                kf = paged_bf16_to_f32(s_kv_u16[t * head_size + d]);
              }
              dot = fmaf(q_reg[k], kf, dot);
            }
          }
          dot_f = paged_warp_sum(dot);
        }
        if (lane_id == t) {
          my_score = dot_f;
        }
      }

      bool valid = false;
      if (lane_id < blk_tokens) {
        const i32_t k_pos = blk_start + lane_id;
        if (!has_tree) {
          valid = (k_pos < my_causal_end) && (k_pos >= my_sliding_lower);
        } else if (k_pos < committed_tokens) {
          valid = (k_pos >= my_sliding_lower);
        } else if (k_pos < tile_visible_tokens) {
          const i32_t k_node = k_pos - committed_tokens;
          valid = (k_node < 32) && (((my_anc_mask >> k_node) & 1u) != 0u);
          if (valid && sliding_window > 0 && my_depth >= sliding_window) {
            const i32_t k_dep = static_cast<i32_t>(__ldg(&tree_rows[k_node * 2 + 1]));
            valid = (committed_tokens + k_dep) >= my_sliding_lower;
          }
        }
      }
      float s = paged_neg_inf();
      if (valid) {
        if constexpr (kIsInt8) {
          s = (my_score * s_k_scale[lane_id]) * my_score_scale;
        } else {
          s = my_score * my_score_scale;
        }
      }

      const float blk_max = paged_warp_nan_prop_max(s);
      const float new_max = paged_nan_prop_max(row_max, blk_max);
      if (row_max != paged_neg_inf() || (row_max != row_max)) {
        rescale = (new_max == row_max) ? 1.0f : expf(row_max - new_max);
      } else {
        rescale = 0.0f;
      }
      p = valid ? expf(s - new_max) : 0.0f;
      const float blk_sum = paged_warp_sum(p);
      row_sum = row_sum * rescale + blk_sum;
      row_max = new_max;
      if constexpr (kIsInt8) {
        p = valid ? (p * s_v_scale[lane_id]) : 0.0f;
      }
    }
    __syncthreads();

    // 3. All 256 threads cooperatively stage V transposed to [block_size, head_size].
    for (i32_t idx = tid; idx < v_total_vecs; idx += kPagedAttnThreads) {
      const i32_t d = idx / v_chunks;
      const i32_t vc = idx % v_chunks;
      const uint4 v4 = v_pool_u4[bh * v_total_vecs + idx];
      const u32_t words[4] = {v4.x, v4.y, v4.z, v4.w};
      if constexpr (!kIsInt8) {
        const i32_t t0 = vc << 3;
        #pragma unroll
        for (i32_t w = 0; w < 4; ++w) {
          const u32_t ww = words[w];
          s_kv_u16[(t0 + 2 * w) * head_size + d] =
              static_cast<u16_t>(ww & 0xffffu);
          s_kv_u16[(t0 + 2 * w + 1) * head_size + d] =
              static_cast<u16_t>(ww >> 16);
        }
      } else {
        const i32_t t0 = vc << 4;
        #pragma unroll
        for (i32_t w = 0; w < 4; ++w) {
          const u32_t ww = words[w];
          s_kv_i8[(t0 + 4 * w + 0) * head_size + d] =
              static_cast<i8_t>(ww & 0xffu);
          s_kv_i8[(t0 + 4 * w + 1) * head_size + d] =
              static_cast<i8_t>((ww >> 8) & 0xffu);
          s_kv_i8[(t0 + 4 * w + 2) * head_size + d] =
              static_cast<i8_t>((ww >> 16) & 0xffu);
          s_kv_i8[(t0 + 4 * w + 3) * head_size + d] =
              static_cast<i8_t>((ww >> 24) & 0xffu);
        }
      }
    }
    __syncthreads();

    // 4. Per-warp rescale + P * V accumulation.
    if (has_valid_in_blk) {
      if (rescale != 1.0f) {
        for (i32_t k = 0; k < d_iters; ++k) {
          o_acc[k] *= rescale;
        }
      }
      for (i32_t t = 0; t < blk_tokens; ++t) {
        const float pt = __shfl_sync(0xffffffffu, p, t);
        if (pt == 0.0f) {
          continue;
        }
        for (i32_t k = 0; k < d_iters; ++k) {
          const i32_t d = lane_id + k * 32;
          if (d < head_size) {
            float vf;
            if constexpr (kIsInt8) {
              vf = static_cast<float>(s_kv_i8[t * head_size + d]);
            } else {
              vf = paged_bf16_to_f32(s_kv_u16[t * head_size + d]);
            }
            o_acc[k] = fmaf(pt, vf, o_acc[k]);
          }
        }
      }
    }
    __syncthreads();
  }

  // Write direct BF16 output (splits == 1) or FP32 partials + stats (splits > 1).
  if (warp_active) {
    if (splits == 1) {
      u16_t* row_out =
          out + (static_cast<i64_t>(my_row) * num_q_heads + my_q_head) * head_size;
      const u16_t* g_row = (gate != nullptr)
          ? (gate + static_cast<i64_t>(my_row) * gate_row_stride +
             static_cast<i64_t>(my_q_head) * head_size)
          : nullptr;
      for (i32_t k = 0; k < d_iters; ++k) {
        const i32_t d = lane_id + k * 32;
        if (d < head_size) {
          const float val = (row_sum == 0.0f) ? 0.0f : (o_acc[k] / row_sum);
          row_out[d] = (g_row != nullptr)
              ? paged_gate_bf16_scalar(val, g_row[d])
              : paged_f32_to_bf16(val);
        }
      }
    } else {
      const i64_t slot =
          (static_cast<i64_t>(my_row) * num_q_heads + my_q_head) * splits + split;
      if (lane_id == 0) {
        stats[slot * 2 + 0] = row_max;
        stats[slot * 2 + 1] = row_sum;
      }
      float* part_out = workspace + slot * head_size;
      for (i32_t k = 0; k < d_iters; ++k) {
        const i32_t d = lane_id + k * 32;
        if (d < head_size) {
          part_out[d] = o_acc[k];
        }
      }
    }
  }
}
)cuda"
R"cuda(
// =============================================================================
// Kernel 7: PagedPrefillAttention Split-K Reduction (with optional fused gate)
// Grid: dim3(rows, num_q_heads, 1), Block: dim3(128 or 256, 1, 1)
// =============================================================================
template <bool HasGate>
__global__ void mlx_paged_prefill_reduce_cuda(
    const float* __restrict__ workspace,
    u16_t* __restrict__ out,
    const u16_t* __restrict__ gate,
    i64_t stats_offset,
    i64_t gate_row_stride,
    i32_t rows,
    i32_t splits,
    i32_t num_q_heads,
    i32_t head_size) {
  __shared__ float s_weights[128];
  __shared__ float s_red[kPagedAttnWarps];
  __shared__ float s_max_val;
  __shared__ float s_sum_val;

  const i32_t row = static_cast<i32_t>(blockIdx.x);
  const i32_t q_head = static_cast<i32_t>(blockIdx.y);
  const i32_t tid = static_cast<i32_t>(threadIdx.x);
  const i32_t block_threads = static_cast<i32_t>(blockDim.x);
  const i32_t num_warps = block_threads >> 5;
  const i32_t warp_id = tid >> 5;
  const i32_t lane_id = tid & 31;
  if (row >= rows || q_head >= num_q_heads) {
    return;
  }

  const float* stats = workspace + stats_offset;
  const i64_t base_split =
      (static_cast<i64_t>(row) * num_q_heads + q_head) * splits;

  float local_max = paged_neg_inf();
  for (i32_t sp = tid; sp < splits; sp += block_threads) {
    local_max = paged_nan_prop_max(local_max, stats[(base_split + sp) * 2 + 0]);
  }
  local_max = paged_warp_nan_prop_max(local_max);
  if (lane_id == 0) {
    s_red[warp_id] = local_max;
  }
  __syncthreads();
  if (warp_id == 0) {
    float wm = (lane_id < num_warps) ? s_red[lane_id] : paged_neg_inf();
    wm = paged_nan_prop_max(wm, __shfl_xor_sync(0xffffffffu, wm, 4));
    wm = paged_nan_prop_max(wm, __shfl_xor_sync(0xffffffffu, wm, 2));
    wm = paged_nan_prop_max(wm, __shfl_xor_sync(0xffffffffu, wm, 1));
    if (lane_id == 0) {
      s_max_val = wm;
    }
  }
  __syncthreads();
  const float global_max = s_max_val;

  float local_den = 0.0f;
  for (i32_t sp = tid; sp < splits; sp += block_threads) {
    const float m = stats[(base_split + sp) * 2 + 0];
    const float e = stats[(base_split + sp) * 2 + 1];
    const float w = (e != 0.0f) ? expf(m - global_max) : 0.0f;
    s_weights[sp] = w;
    local_den = fmaf(e, w, local_den);
  }
  local_den = paged_warp_sum(local_den);
  if (lane_id == 0) {
    s_red[warp_id] = local_den;
  }
  __syncthreads();
  if (warp_id == 0) {
    float ws = (lane_id < num_warps) ? s_red[lane_id] : 0.0f;
    ws += __shfl_xor_sync(0xffffffffu, ws, 4);
    ws += __shfl_xor_sync(0xffffffffu, ws, 2);
    ws += __shfl_xor_sync(0xffffffffu, ws, 1);
    if (lane_id == 0) {
      s_sum_val = ws;
    }
  }
  __syncthreads();
  const float den = s_sum_val;

  u16_t* row_out =
      out + (static_cast<i64_t>(row) * num_q_heads + q_head) * head_size;
  const u16_t* g_row = HasGate
      ? (gate + static_cast<i64_t>(row) * gate_row_stride +
         static_cast<i64_t>(q_head) * head_size)
      : nullptr;
  for (i32_t d = tid; d < head_size; d += block_threads) {
    float num = 0.0f;
    const i64_t part_base = base_split * head_size + d;
    for (i32_t sp = 0; sp < splits; ++sp) {
      const float w = s_weights[sp];
      if (w != 0.0f) {
        num = fmaf(workspace[part_base + static_cast<i64_t>(sp) * head_size], w, num);
      }
    }
    const float val = (den == 0.0f) ? 0.0f : (num / den);
    if constexpr (HasGate) {
      row_out[d] = paged_gate_bf16_scalar(val, g_row[d]);
    } else {
      row_out[d] = paged_f32_to_bf16(val);
    }
  }
}

// =============================================================================
// Kernel 8: PagedIndexStore (raw 16-bit scatter into index plane)
// Grid: dim3((count * dim + 255) / 256, 1, 1), Block: dim3(256, 1, 1)
// =============================================================================
extern "C" __global__ void mlx_paged_index_store_cuda(
    u16_t* __restrict__ plane,
    const u16_t* __restrict__ rows,
    const i32_t* __restrict__ slots,
    u32_t dim,
    u32_t count) {
  const u64_t total = static_cast<u64_t>(count) * static_cast<u64_t>(dim);
  const u64_t idx = static_cast<u64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) {
    return;
  }
  const u64_t r = idx / dim;
  const u64_t c = idx % dim;
  plane[static_cast<u64_t>(static_cast<u32_t>(slots[r])) * dim + c] = rows[idx];
}

// =============================================================================
// Kernel 8B: PagedIndexStoreFp8 (fused BF16 -> signed FP8 E4M3 + scatter)
// Grid: dim3((work_items + 255) / 256, 1, 1), Block: dim3(256, 1, 1)
// =============================================================================
extern "C" __global__ void mlx_paged_index_store_fp8_cuda(
    unsigned char* __restrict__ plane,
    const u16_t* __restrict__ rows,
    const i32_t* __restrict__ slots,
    u32_t dim,
    u32_t count) {
  if ((dim & 1u) == 0u) {
    const u32_t half_dim = dim >> 1;
    const u64_t total_pairs = static_cast<u64_t>(count) * static_cast<u64_t>(half_dim);
    const u64_t idx = static_cast<u64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total_pairs) {
      return;
    }
    const u64_t r = idx / half_dim;
    const u64_t c2 = idx % half_dim;
    const u64_t src_off = idx << 1;
    const float x0 = paged_bf16_to_f32(rows[src_off]);
    const float x1 = paged_bf16_to_f32(rows[src_off + 1]);
    const u16_t packed = kv_pack_f32x2_to_e4m3x2_rn(x0, x1);
    const u64_t dst_row = static_cast<u64_t>(static_cast<u32_t>(slots[r]));
    const u64_t dst_off = (dst_row * half_dim + c2) << 1;
    if ((reinterpret_cast<u64_t>(plane + dst_off) & 1ull) == 0ull) {
      *reinterpret_cast<u16_t*>(plane + dst_off) = packed;
    } else {
      plane[dst_off] = static_cast<unsigned char>(packed & 0xFFu);
      plane[dst_off + 1] = static_cast<unsigned char>(packed >> 8);
    }
    return;
  }
  const u64_t total = static_cast<u64_t>(count) * static_cast<u64_t>(dim);
  const u64_t idx = static_cast<u64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) {
    return;
  }
  const u64_t r = idx / dim;
  const u64_t c = idx % dim;
  const float x0 = paged_bf16_to_f32(rows[idx]);
  const u16_t packed = kv_pack_f32x2_to_e4m3x2_rn(x0, 0.0f);
  plane[static_cast<u64_t>(static_cast<u32_t>(slots[r])) * dim + c] =
      static_cast<unsigned char>(packed & 0xFFu);
}

// =============================================================================
// Kernel 8C: PagedIndexDequantFp8 (uint8 signed FP8 E4M3 -> BF16)
// Grid: dim3((work_items + 255) / 256, 1, 1), Block: dim3(256, 1, 1)
// =============================================================================
extern "C" __global__ void mlx_paged_index_dequant_fp8_kernel(
    const unsigned char* __restrict__ src,
    u16_t* __restrict__ dst,
    u64_t total_elems) {
  const bool vec2 = ((total_elems & 1ull) == 0ull) &&
      ((reinterpret_cast<u64_t>(src) & 1ull) == 0ull) &&
      ((reinterpret_cast<u64_t>(dst) & 3ull) == 0ull);
  if (vec2) {
    const u64_t total_pairs = total_elems >> 1;
    const u64_t idx = static_cast<u64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total_pairs) {
      return;
    }
    const u16_t pair = reinterpret_cast<const u16_t*>(src)[idx];
    const __nv_bfloat162 bf2 = kv_e4m3x2_to_bf16x2(pair);
    reinterpret_cast<u32_t*>(dst)[idx] = *reinterpret_cast<const u32_t*>(&bf2);
    return;
  }
  const u64_t idx = static_cast<u64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total_elems) {
    return;
  }
  const __nv_bfloat162 bf2 = kv_e4m3x2_to_bf16x2(static_cast<u16_t>(src[idx]));
  const u32_t raw = *reinterpret_cast<const u32_t*>(&bf2);
  dst[idx] = static_cast<u16_t>(raw & 0xFFFFu);
}
)cuda"
R"cuda(
// =============================================================================
// Kernel 9: Tensor Core FlashAttention-2 Paged Prefill (D=256, sm_80+)
//   Br=64, Bc=32, 4 warps (128 threads), 48 KB static SMEM (2 CTAs/SM).
//   CacheMode 0: BF16 vLLM (K [nb, Hkv, 32, bs, 8],  V [nb, Hkv, 256, bs])
//   CacheMode 1: INT8 vLLM (K [nb, Hkv, 16, bs, 16], V [nb, Hkv, 256, bs])
//   CacheMode 2: INT8 KTM  (K [nb, Hkv, bs, 256],    V [nb, Hkv, 256, bs])
//   HasGate: fuse sigmoid(gate) in BF16 output epilogue (splits == 1).
// Grid:  dim3(ceil(rows / 64) * gqa, num_kv_heads, splits)
// Block: dim3(128, 1, 1)
// =============================================================================
__device__ __forceinline__ int paged_tc_swiz256(int row, int c8) {
  return row * 256 + ((c8 ^ (row & 7)) << 3);
}

__device__ __forceinline__ int paged_tc_swiz128(int row, int c8) {
  return row * 128 + ((c8 ^ (row & 7)) << 3);
}

__device__ __forceinline__ int paged_tc_swiz32(int row, int c8) {
  return row * 32 + ((c8 ^ ((row >> 1) & 3)) << 3);
}

__device__ __forceinline__ u32_t paged_tc_pack_bf16x2(float lo, float hi) {
  __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
  return *reinterpret_cast<const u32_t*>(&v);
}

__device__ __forceinline__ u32_t paged_i8x2_to_bf16x2(i8_t a, i8_t b) {
  __nv_bfloat162 v = __floats2bfloat162_rn(
      static_cast<float>(a), static_cast<float>(b));
  return *reinterpret_cast<const u32_t*>(&v);
}

__device__ __forceinline__ void paged_i8x16_to_bf16x16(
    uint4 raw, uint4& bf_lo, uint4& bf_hi) {
  bf_lo.x = paged_i8x2_to_bf16x2(
      static_cast<i8_t>(raw.x & 0xffu),
      static_cast<i8_t>((raw.x >> 8) & 0xffu));
  bf_lo.y = paged_i8x2_to_bf16x2(
      static_cast<i8_t>((raw.x >> 16) & 0xffu),
      static_cast<i8_t>((raw.x >> 24) & 0xffu));
  bf_lo.z = paged_i8x2_to_bf16x2(
      static_cast<i8_t>(raw.y & 0xffu),
      static_cast<i8_t>((raw.y >> 8) & 0xffu));
  bf_lo.w = paged_i8x2_to_bf16x2(
      static_cast<i8_t>((raw.y >> 16) & 0xffu),
      static_cast<i8_t>((raw.y >> 24) & 0xffu));
  bf_hi.x = paged_i8x2_to_bf16x2(
      static_cast<i8_t>(raw.z & 0xffu),
      static_cast<i8_t>((raw.z >> 8) & 0xffu));
  bf_hi.y = paged_i8x2_to_bf16x2(
      static_cast<i8_t>((raw.z >> 16) & 0xffu),
      static_cast<i8_t>((raw.z >> 24) & 0xffu));
  bf_hi.z = paged_i8x2_to_bf16x2(
      static_cast<i8_t>(raw.w & 0xffu),
      static_cast<i8_t>((raw.w >> 8) & 0xffu));
  bf_hi.w = paged_i8x2_to_bf16x2(
      static_cast<i8_t>((raw.w >> 16) & 0xffu),
      static_cast<i8_t>((raw.w >> 24) & 0xffu));
}

__device__ __forceinline__ u32_t paged_tc_gate_pack_bf16x2(
    float o_lo, float o_hi, __nv_bfloat162 g_bf) {
  const __nv_bfloat162 o_bf = __floats2bfloat162_rn(o_lo, o_hi);
  const float g0 = __low2float(g_bf);
  const float g1 = __high2float(g_bf);
  const float y0 = 1.0f / (1.0f + expf(fabsf(g0)));
  const float y1 = 1.0f / (1.0f + expf(fabsf(g1)));
  const __nv_bfloat162 s_bf = __floats2bfloat162_rn(
      (g0 < 0.0f) ? y0 : (1.0f - y0),
      (g1 < 0.0f) ? y1 : (1.0f - y1));
  return paged_tc_pack_bf16x2(
      __low2float(o_bf) * __low2float(s_bf),
      __high2float(o_bf) * __high2float(s_bf));
}

__device__ __forceinline__ void paged_tc_load_k_bf16_async(
    nv_bfloat16* sK,
    const uint4* __restrict__ k_pool_u4,
    const i32_t* __restrict__ block_table,
    i32_t lb0,
    i32_t blk_end,
    i32_t split_tok_end,
    i32_t hkv,
    i32_t num_kv_heads,
    i32_t block_size,
    i32_t num_blocks,
    i32_t tid) {
  const i32_t r = tid & 31;
  const i32_t c8_base = tid >> 5;
  const i32_t k_start = lb0 * block_size;
  const i32_t lb = (block_size == 32) ? lb0 : (lb0 + (r >> 4));
  const i32_t t_in_blk = (block_size == 32) ? r : (r & 15);
  if (k_start + 32 <= split_tok_end) {
    const i32_t pb = __ldg(&block_table[lb]);
    if (paged_valid_blk(pb, num_blocks)) {
      const i64_t bh = static_cast<i64_t>(pb) * num_kv_heads + hkv;
      const uint4* base = k_pool_u4 + (bh * 32LL + c8_base) * block_size + t_in_blk;
      const i64_t step = 4LL * block_size;
      #pragma unroll
      for (int i = 0; i < 8; ++i) {
        ptx_cp_async16_cg(&sK[paged_tc_swiz256(r, c8_base + i * 4)], base);
        base += step;
      }
    } else {
      #pragma unroll
      for (int i = 0; i < 8; ++i) {
        ptx_cp_async16_cg_zfill(&sK[paged_tc_swiz256(r, c8_base + i * 4)], k_pool_u4, false);
      }
    }
  } else {
    const bool blk_ok = (lb < blk_end);
    const i32_t pb = blk_ok ? __ldg(&block_table[lb]) : -1;
    const bool tok_ok = blk_ok && (k_start + r < split_tok_end) && paged_valid_blk(pb, num_blocks);
    const i64_t bh = tok_ok ? (static_cast<i64_t>(pb) * num_kv_heads + hkv) : 0LL;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int c8 = c8_base + i * 4;
      const void* gptr = tok_ok
          ? static_cast<const void*>(&k_pool_u4[(bh * 32LL + c8) * block_size + t_in_blk])
          : static_cast<const void*>(k_pool_u4);
      ptx_cp_async16_cg_zfill(&sK[paged_tc_swiz256(r, c8)], gptr, tok_ok);
    }
  }
  ptx_cp_commit();
}

__device__ __forceinline__ void paged_tc_load_v_bf16(
    nv_bfloat16* sV,
    const uint4* __restrict__ v_pool_u4,
    const i32_t* __restrict__ block_table,
    i32_t lb0,
    i32_t blk_end,
    i32_t split_tok_end,
    i32_t hkv,
    i32_t num_kv_heads,
    i32_t block_size,
    i32_t num_blocks,
    i32_t warp,
    i32_t lane) {
  const i32_t vc = lane & 3;
  const i32_t d_in_8 = lane >> 2;
  const i32_t is_odd_d = d_in_8 & 1;
  const i32_t d_pair = d_in_8 & ~1;
  const i32_t k_start = lb0 * block_size;
  const bool is_full = (k_start + 32 <= split_tok_end);

  const i32_t pb0 = __ldg(&block_table[lb0]);
  const bool pb0_ok = paged_valid_blk(pb0, num_blocks);
  const i64_t bh0 = pb0_ok ? (static_cast<i64_t>(pb0) * num_kv_heads + hkv) : 0LL;
  const bool has_lb1_raw = (block_size == 16) && (lb0 + 1 < blk_end);
  const i32_t pb1 = has_lb1_raw ? __ldg(&block_table[lb0 + 1]) : -1;
  const bool has_lb1 = has_lb1_raw && paged_valid_blk(pb1, num_blocks);
  const i64_t bh1 = has_lb1 ? (static_cast<i64_t>(pb1) * num_kv_heads + hkv) : 0LL;

  #pragma unroll 2
  for (int i = 0; i < 8; ++i) {
    const int c8 = warp + i * 4;
    const int d = c8 * 8 + d_in_8;
    uint4 v4;
    if (block_size == 32) {
      v4 = pb0_ok ? v_pool_u4[(bh0 * 256LL + d) * 4LL + vc] : make_uint4(0u, 0u, 0u, 0u);
    } else {
      const i32_t half = vc >> 1;
      const i32_t vc_blk = vc & 1;
      if (half == 0) {
        v4 = pb0_ok ? v_pool_u4[(bh0 * 256LL + d) * 2LL + vc_blk] : make_uint4(0u, 0u, 0u, 0u);
      } else if (has_lb1) {
        v4 = v_pool_u4[(bh1 * 256LL + d) * 2LL + vc_blk];
      } else {
        v4 = make_uint4(0u, 0u, 0u, 0u);
      }
    }
    #pragma unroll
    for (int step = 0; step < 4; ++step) {
      const int w = (step + vc) & 3;
      u32_t mine = (w == 0) ? v4.x : ((w == 1) ? v4.y : ((w == 2) ? v4.z : v4.w));
      const int r_even = vc * 8 + w * 2;
      const int r_odd = r_even + 1;
      if (!is_full) {
        if (k_start + r_even >= split_tok_end) {
          mine &= 0xffff0000u;
        }
        if (k_start + r_odd >= split_tok_end) {
          mine &= 0x0000ffffu;
        }
      }
      const u32_t send_v = is_odd_d ? (mine & 0xffffu) : (mine >> 16);
      const u32_t recv_v = __shfl_xor_sync(0xffffffffu, send_v, 4);
      const u32_t packed = is_odd_d
          ? (recv_v | (mine & 0xffff0000u))
          : ((mine & 0xffffu) | (recv_v << 16));
      *reinterpret_cast<u32_t*>(&sV[paged_tc_swiz256(r_even + is_odd_d, c8) + d_pair]) =
          packed;
    }
  }
}

template <int CacheMode>
__device__ __forceinline__ void paged_tc_load_k_int8(
    nv_bfloat16* sK,
    const uint4* __restrict__ k_pool_u4,
    const i32_t* __restrict__ block_table,
    i32_t lb0,
    i32_t blk_end,
    i32_t split_tok_end,
    i32_t hkv,
    i32_t num_kv_heads,
    i32_t block_size,
    i32_t num_blocks,
    i32_t tid) {
  const i32_t k_start = lb0 * block_size;
  if constexpr (CacheMode == 1) {
    // INT8 vLLM: K [nb, Hkv, 16, bs, 16]
    const int r = tid & 31;
    const int c16_base = tid >> 5;
    const i32_t lb = (block_size == 32) ? lb0 : (lb0 + (r >> 4));
    const i32_t t_in_blk = (block_size == 32) ? r : (r & 15);
    const bool blk_ok = (lb < blk_end);
    const i32_t pb = blk_ok ? __ldg(&block_table[lb]) : -1;
    const bool tok_ok = blk_ok && (k_start + r < split_tok_end) && paged_valid_blk(pb, num_blocks);
    const i64_t bh = tok_ok ? (static_cast<i64_t>(pb) * num_kv_heads + hkv) : 0LL;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int c16 = c16_base + i * 4;
      const uint4 raw = tok_ok
          ? k_pool_u4[(bh * 16LL + c16) * block_size + t_in_blk]
          : make_uint4(0u, 0u, 0u, 0u);
      uint4 bf_lo, bf_hi;
      paged_i8x16_to_bf16x16(raw, bf_lo, bf_hi);
      *reinterpret_cast<uint4*>(&sK[paged_tc_swiz256(r, c16 * 2)]) = bf_lo;
      *reinterpret_cast<uint4*>(&sK[paged_tc_swiz256(r, c16 * 2 + 1)]) = bf_hi;
    }
  } else {
    // INT8 KTM: K [nb, Hkv, bs, 256]
    const int c16 = tid & 15;
    const int r_base = tid >> 4;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int r = r_base + i * 8;
      const i32_t lb = (block_size == 32) ? lb0 : (lb0 + (r >> 4));
      const i32_t t_in_blk = (block_size == 32) ? r : (r & 15);
      const bool blk_ok = (lb < blk_end);
      const bool tok_ok = blk_ok && (k_start + r < split_tok_end);
      uint4 raw = make_uint4(0u, 0u, 0u, 0u);
      if (tok_ok) {
        const i32_t pb = __ldg(&block_table[lb]);
        if (paged_valid_blk(pb, num_blocks)) {
          const i64_t bh = static_cast<i64_t>(pb) * num_kv_heads + hkv;
          raw = k_pool_u4[(bh * block_size + t_in_blk) * 16LL + c16];
        }
      }
      uint4 bf_lo, bf_hi;
      paged_i8x16_to_bf16x16(raw, bf_lo, bf_hi);
      *reinterpret_cast<uint4*>(&sK[paged_tc_swiz256(r, c16 * 2)]) = bf_lo;
      *reinterpret_cast<uint4*>(&sK[paged_tc_swiz256(r, c16 * 2 + 1)]) = bf_hi;
    }
  }
}

__device__ __forceinline__ void paged_tc_load_v_int8(
    nv_bfloat16* sV,
    const uint4* __restrict__ v_pool_u4,
    const i32_t* __restrict__ block_table,
    i32_t lb0,
    i32_t blk_end,
    i32_t split_tok_end,
    i32_t hkv,
    i32_t num_kv_heads,
    i32_t block_size,
    i32_t num_blocks,
    i32_t warp,
    i32_t lane) {
  const i32_t vc = lane & 1;
  const i32_t d_sub = lane >> 1;
  const i32_t is_odd_d = d_sub & 1;
  const i32_t d_pair = d_sub & 6;
  const i32_t c8_off = d_sub >> 3;
  const i32_t k_start = lb0 * block_size;
  const bool is_full = (k_start + 32 <= split_tok_end);

  const i32_t pb0 = __ldg(&block_table[lb0]);
  const bool pb0_ok = paged_valid_blk(pb0, num_blocks);
  const i64_t bh0 = pb0_ok ? (static_cast<i64_t>(pb0) * num_kv_heads + hkv) : 0LL;
  const bool has_lb1_raw = (block_size == 16) && (lb0 + 1 < blk_end);
  const i32_t pb1 = has_lb1_raw ? __ldg(&block_table[lb0 + 1]) : -1;
  const bool has_lb1 = has_lb1_raw && paged_valid_blk(pb1, num_blocks);
  const i64_t bh1 = has_lb1 ? (static_cast<i64_t>(pb1) * num_kv_heads + hkv) : 0LL;

  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int c8 = warp * 2 + i * 8 + c8_off;
    const int d = c8 * 8 + (d_sub & 7);
    uint4 v4;
    if (block_size == 32) {
      v4 = pb0_ok ? v_pool_u4[(bh0 * 256LL + d) * 2LL + vc] : make_uint4(0u, 0u, 0u, 0u);
    } else if (vc == 0) {
      v4 = pb0_ok ? v_pool_u4[bh0 * 256LL + d] : make_uint4(0u, 0u, 0u, 0u);
    } else if (has_lb1) {
      v4 = v_pool_u4[bh1 * 256LL + d];
    } else {
      v4 = make_uint4(0u, 0u, 0u, 0u);
    }
    #pragma unroll
    for (int step = 0; step < 8; ++step) {
      const int p_idx = (step + vc * 2 + c8_off) & 7;
      const int w = p_idx >> 1;
      const int half_w = p_idx & 1;
      const u32_t word = (w == 0) ? v4.x : ((w == 1) ? v4.y : ((w == 2) ? v4.z : v4.w));
      const u32_t ww = half_w ? (word >> 16) : word;
      i8_t b_even = static_cast<i8_t>(ww & 0xffu);
      i8_t b_odd = static_cast<i8_t>((ww >> 8) & 0xffu);
      const int r_even = vc * 16 + p_idx * 2;
      const int r_odd = r_even + 1;
      if (!is_full) {
        if (k_start + r_even >= split_tok_end) {
          b_even = 0;
        }
        if (k_start + r_odd >= split_tok_end) {
          b_odd = 0;
        }
      }
      const u32_t bf_pair = paged_i8x2_to_bf16x2(b_even, b_odd);
      const u32_t send_v = is_odd_d ? (bf_pair & 0xffffu) : (bf_pair >> 16);
      const u32_t recv_v = __shfl_xor_sync(0xffffffffu, send_v, 2);
      const u32_t packed = is_odd_d
          ? (recv_v | (bf_pair & 0xffff0000u))
          : ((bf_pair & 0xffffu) | (recv_v << 16));
      *reinterpret_cast<u32_t*>(&sV[paged_tc_swiz256(r_even + is_odd_d, c8) + d_pair]) =
          packed;
    }
  }
}
)cuda"
R"cuda(
template <int CacheMode, bool HasGate>
__global__ __launch_bounds__(128, 2) void mlx_paged_prefill_tc_d256_cuda(
    const nv_bfloat16* __restrict__ Q,
    const void* __restrict__ k_pool_raw,
    const void* __restrict__ v_pool_raw,
    const float* __restrict__ k_scale,
    const float* __restrict__ v_scale,
    const i32_t* __restrict__ block_table,
    float* __restrict__ workspace,
    nv_bfloat16* __restrict__ out,
    const nv_bfloat16* __restrict__ gate,
    i64_t stats_offset,
    i64_t gate_row_stride,
    i32_t committed_tokens,
    i32_t rows,
    i32_t splits,
    i32_t block_size,
    i32_t num_q_heads,
    i32_t num_kv_heads,
    i32_t num_blocks,
    float scale_log2) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
  constexpr int BR = 64;
  constexpr int BC = 32;
  constexpr int D = 256;
  constexpr bool kIsInt8 = (CacheMode == 1 || CacheMode == 2);
  constexpr float kLn2 = 0.6931471805599453f;

  const int gqa = num_q_heads / num_kv_heads;
  const int num_q_blocks = (rows + BR - 1) / BR;
  const int qb_rev = static_cast<int>(blockIdx.x) / gqa;
  const int gqa_idx = static_cast<int>(blockIdx.x) - qb_rev * gqa;
  const int q_block = num_q_blocks - 1 - qb_rev;
  const int hkv = static_cast<int>(blockIdx.y);
  const int split = static_cast<int>(blockIdx.z);
  const int hq = hkv * gqa + gqa_idx;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int group_id = lane >> 2;
  const int tid_in_grp = lane & 3;

  const int q_block_start = q_block * BR;
  const int row0_abs = q_block_start + warp * 16 + group_id;
  const int row1_abs = row0_abs + 8;

  const i32_t tile_last_row =
      ((q_block_start + BR - 1) < (rows - 1)) ? (q_block_start + BR - 1) : (rows - 1);
  const i32_t tile_visible_tokens = committed_tokens + tile_last_row + 1;
  const i32_t tile_blocks = (tile_visible_tokens + block_size - 1) / block_size;
  const i32_t blocks_per_tile = (block_size == 32) ? 1 : 2;
  const i32_t tile_pages = (tile_blocks + blocks_per_tile - 1) / blocks_per_tile;
  const i32_t pages_per_split = (tile_pages + splits - 1) / splits;
  const i32_t blk_begin = split * pages_per_split * blocks_per_tile;
  const i32_t blk_end = ((blk_begin + pages_per_split * blocks_per_tile) < tile_blocks)
      ? (blk_begin + pages_per_split * blocks_per_tile)
      : tile_blocks;

  float* stats = workspace + stats_offset;

  // CTA-uniform early exit when this split has no blocks for this Q block.
  if (blk_begin >= blk_end) {
    if (splits == 1) {
      if (row0_abs < rows) {
        nv_bfloat16* dst0 =
            out + (static_cast<i64_t>(row0_abs) * num_q_heads + hq) * D;
        #pragma unroll
        for (int t = 0; t < 32; ++t) {
          *reinterpret_cast<u32_t*>(&dst0[t * 8 + 2 * tid_in_grp]) = 0u;
        }
      }
      if (row1_abs < rows) {
        nv_bfloat16* dst1 =
            out + (static_cast<i64_t>(row1_abs) * num_q_heads + hq) * D;
        #pragma unroll
        for (int t = 0; t < 32; ++t) {
          *reinterpret_cast<u32_t*>(&dst1[t * 8 + 2 * tid_in_grp]) = 0u;
        }
      }
    } else {
      if (row0_abs < rows) {
        const i64_t slot0 =
            (static_cast<i64_t>(row0_abs) * num_q_heads + hq) * splits + split;
        if (tid_in_grp == 0) {
          stats[slot0 * 2 + 0] = paged_neg_inf();
          stats[slot0 * 2 + 1] = 0.0f;
        }
        float* part0 = workspace + slot0 * D;
        #pragma unroll
        for (int t = 0; t < 32; ++t) {
          *reinterpret_cast<float2*>(&part0[t * 8 + 2 * tid_in_grp]) =
              make_float2(0.0f, 0.0f);
        }
      }
      if (row1_abs < rows) {
        const i64_t slot1 =
            (static_cast<i64_t>(row1_abs) * num_q_heads + hq) * splits + split;
        if (tid_in_grp == 0) {
          stats[slot1 * 2 + 0] = paged_neg_inf();
          stats[slot1 * 2 + 1] = 0.0f;
        }
        float* part1 = workspace + slot1 * D;
        #pragma unroll
        for (int t = 0; t < 32; ++t) {
          *reinterpret_cast<float2*>(&part1[t * 8 + 2 * tid_in_grp]) =
              make_float2(0.0f, 0.0f);
        }
      }
    }
    return;
  }

  // Exactly 48 KB (49,152 B) static SMEM -> 2 CTAs/SM on sm_80+.
  __shared__ alignas(128) nv_bfloat16 sQ_hi[BR * 128]; // 16 KB (Q cols 128..255)
  __shared__ alignas(128) nv_bfloat16 sK[BC * D];      // 16 KB (initially Q cols 0..127)
  __shared__ alignas(128) nv_bfloat16 sV[BC * D];      // 16 KB

  // Stage Q[q_block_start..+63, hq, 0..255]: lo half in sK (then regs), hi half in sQ_hi.
  const nv_bfloat16* Q_head = Q + static_cast<i64_t>(hq) * D;
  const i64_t q_row_stride = static_cast<i64_t>(num_q_heads) * D;
  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int idx = tid + i * 128;
    const int r = idx >> 4;
    const int c8 = idx & 15;
    const int gr = q_block_start + r;
    const bool ok = (gr < rows);
    const nv_bfloat16* row_ptr = ok ? (Q_head + static_cast<i64_t>(gr) * q_row_stride) : Q_head;
    ptx_cp_async16_cg_zfill(&sK[paged_tc_swiz128(r, c8)], row_ptr + c8 * 8, ok);
    ptx_cp_async16_cg_zfill(&sQ_hi[paged_tc_swiz128(r, c8)], row_ptr + (c8 + 16) * 8, ok);
  }
  ptx_cp_commit();
  ptx_cp_wait<0>();
  __syncthreads();

  u32_t q_lo[8][4];
  const int q_ld_r = warp * 16 + (lane & 15);
  const int q_ld_c8_base = (lane >> 4) & 1;
  #pragma unroll
  for (int kt = 0; kt < 8; ++kt) {
    ptx_ldmatrix_x4(
        q_lo[kt][0], q_lo[kt][1], q_lo[kt][2], q_lo[kt][3],
        &sK[paged_tc_swiz128(q_ld_r, q_ld_c8_base + kt * 2)]);
  }
  __syncthreads();

  const uint4* k_pool_u4 = reinterpret_cast<const uint4*>(k_pool_raw);
  const uint4* v_pool_u4 = reinterpret_cast<const uint4*>(v_pool_raw);
  const i32_t split_tok_end = ((blk_end * block_size) < tile_visible_tokens)
      ? (blk_end * block_size)
      : tile_visible_tokens;
  const i32_t num_tiles =
      ((blk_end - blk_begin) + blocks_per_tile - 1) / blocks_per_tile;

  const int warp_first_row = q_block_start + warp * 16;
  const int warp_last_row =
      ((warp_first_row + 15) < (rows - 1)) ? (warp_first_row + 15) : (rows - 1);
  const bool warp_has_rows = (warp_first_row < rows);
  const i32_t warp_min_lim = warp_has_rows
      ? (((committed_tokens + warp_first_row + 1) < split_tok_end)
             ? (committed_tokens + warp_first_row + 1)
             : split_tok_end)
      : 0;
  const i32_t lim0 = (row0_abs < rows)
      ? (((committed_tokens + row0_abs + 1) < split_tok_end)
             ? (committed_tokens + row0_abs + 1)
             : split_tok_end)
      : 0;
  const i32_t lim1 = (row1_abs < rows)
      ? (((committed_tokens + row1_abs + 1) < split_tok_end)
             ? (committed_tokens + row1_abs + 1)
             : split_tok_end)
      : 0;

  if constexpr (!kIsInt8) {
    paged_tc_load_k_bf16_async(
        sK, k_pool_u4, block_table, blk_begin, blk_end, split_tok_end, hkv,
        num_kv_heads, block_size, num_blocks, tid);
  }

  float accO[32][4];
  #pragma unroll
  for (int t = 0; t < 32; ++t) {
    accO[t][0] = 0.0f;
    accO[t][1] = 0.0f;
    accO[t][2] = 0.0f;
    accO[t][3] = 0.0f;
  }
  float m_row0 = paged_neg_inf();
  float m_row1 = paged_neg_inf();
  float l_row0 = 0.0f;
  float l_row1 = 0.0f;

  const int k_ld_r0 = ((lane >> 4) * 8) + (lane & 7);
  const int k_ld_c8_base = (lane >> 3) & 1;
  const int v_ld_r0 = lane & 15;
  const int v_ld_c8_base = (lane >> 4) & 1;

  for (i32_t tile = 0; tile < num_tiles; ++tile) {
)cuda"
R"cuda(
    const i32_t lb0 = blk_begin + tile * blocks_per_tile;
    const i32_t k_start = lb0 * block_size;
    const bool warp_tile_active =
        warp_has_rows && (k_start < committed_tokens + warp_last_row + 1);

    if constexpr (!kIsInt8) {
      ptx_cp_wait<0>();
      __syncthreads();
    } else {
      paged_tc_load_k_int8<CacheMode>(
          sK, k_pool_u4, block_table, lb0, blk_end, split_tok_end, hkv,
          num_kv_heads, block_size, num_blocks, tid);
      __syncthreads();
    }

    u32_t p_frag[2][4];
    if (warp_tile_active) {
      float ks_lane = 0.0f;
      float vs_lane = 0.0f;
      if constexpr (kIsInt8) {
        const i32_t sc_lb = (block_size == 32) ? lb0 : (lb0 + (lane >> 4));
        const i32_t sc_off = (block_size == 32) ? lane : (lane & 15);
        if (sc_lb < blk_end && (k_start + lane) < split_tok_end) {
          const i32_t sc_pb = __ldg(&block_table[sc_lb]);
          if (paged_valid_blk(sc_pb, num_blocks)) {
            const i64_t sc_idx =
                (static_cast<i64_t>(sc_pb) * num_kv_heads + hkv) * block_size + sc_off;
            ks_lane = __ldg(&k_scale[sc_idx]);
            vs_lane = __ldg(&v_scale[sc_idx]);
          }
        }
      }

      float s_acc[4][4] = {};
      #pragma unroll
      for (int kt = 0; kt < 8; ++kt) {
        const int c8 = k_ld_c8_base + kt * 2;
        u32_t b0, b1, b2, b3;
        ptx_ldmatrix_x4(b0, b1, b2, b3, &sK[paged_tc_swiz256(k_ld_r0, c8)]);
        ptx_mma_m16n8k16_bf16_c_v(
            s_acc[0][0], s_acc[0][1], s_acc[0][2], s_acc[0][3],
            q_lo[kt][0], q_lo[kt][1], q_lo[kt][2], q_lo[kt][3],
            b0, b1, s_acc[0][0], s_acc[0][1], s_acc[0][2], s_acc[0][3]);
        ptx_mma_m16n8k16_bf16_c_v(
            s_acc[1][0], s_acc[1][1], s_acc[1][2], s_acc[1][3],
            q_lo[kt][0], q_lo[kt][1], q_lo[kt][2], q_lo[kt][3],
            b2, b3, s_acc[1][0], s_acc[1][1], s_acc[1][2], s_acc[1][3]);
        ptx_ldmatrix_x4(b0, b1, b2, b3, &sK[paged_tc_swiz256(k_ld_r0 + 16, c8)]);
        ptx_mma_m16n8k16_bf16_c_v(
            s_acc[2][0], s_acc[2][1], s_acc[2][2], s_acc[2][3],
            q_lo[kt][0], q_lo[kt][1], q_lo[kt][2], q_lo[kt][3],
            b0, b1, s_acc[2][0], s_acc[2][1], s_acc[2][2], s_acc[2][3]);
        ptx_mma_m16n8k16_bf16_c_v(
            s_acc[3][0], s_acc[3][1], s_acc[3][2], s_acc[3][3],
            q_lo[kt][0], q_lo[kt][1], q_lo[kt][2], q_lo[kt][3],
            b2, b3, s_acc[3][0], s_acc[3][1], s_acc[3][2], s_acc[3][3]);
      }
      #pragma unroll
      for (int kt = 0; kt < 8; ++kt) {
        u32_t a0, a1, a2, a3;
        ptx_ldmatrix_x4(
            a0, a1, a2, a3, &sQ_hi[paged_tc_swiz128(q_ld_r, q_ld_c8_base + kt * 2)]);
        const int c8 = k_ld_c8_base + 16 + kt * 2;
        u32_t b0, b1, b2, b3;
        ptx_ldmatrix_x4(b0, b1, b2, b3, &sK[paged_tc_swiz256(k_ld_r0, c8)]);
        ptx_mma_m16n8k16_bf16_c_v(
            s_acc[0][0], s_acc[0][1], s_acc[0][2], s_acc[0][3],
            a0, a1, a2, a3, b0, b1, s_acc[0][0], s_acc[0][1], s_acc[0][2], s_acc[0][3]);
        ptx_mma_m16n8k16_bf16_c_v(
            s_acc[1][0], s_acc[1][1], s_acc[1][2], s_acc[1][3],
            a0, a1, a2, a3, b2, b3, s_acc[1][0], s_acc[1][1], s_acc[1][2], s_acc[1][3]);
        ptx_ldmatrix_x4(b0, b1, b2, b3, &sK[paged_tc_swiz256(k_ld_r0 + 16, c8)]);
        ptx_mma_m16n8k16_bf16_c_v(
            s_acc[2][0], s_acc[2][1], s_acc[2][2], s_acc[2][3],
            a0, a1, a2, a3, b0, b1, s_acc[2][0], s_acc[2][1], s_acc[2][2], s_acc[2][3]);
        ptx_mma_m16n8k16_bf16_c_v(
            s_acc[3][0], s_acc[3][1], s_acc[3][2], s_acc[3][3],
            a0, a1, a2, a3, b2, b3, s_acc[3][0], s_acc[3][1], s_acc[3][2], s_acc[3][3]);
      }

      float local_max0 = paged_neg_inf();
      float local_max1 = paged_neg_inf();
      const bool full_unmasked = (k_start + BC <= warp_min_lim);
      if (full_unmasked) {
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
          if constexpr (kIsInt8) {
            const int col0 = nt * 8 + 2 * tid_in_grp;
            const float ks0 = __shfl_sync(0xffffffffu, ks_lane, col0);
            const float ks1 = __shfl_sync(0xffffffffu, ks_lane, col0 + 1);
            s_acc[nt][0] = (s_acc[nt][0] * ks0) * scale_log2;
            s_acc[nt][1] = (s_acc[nt][1] * ks1) * scale_log2;
            s_acc[nt][2] = (s_acc[nt][2] * ks0) * scale_log2;
            s_acc[nt][3] = (s_acc[nt][3] * ks1) * scale_log2;
          } else {
            s_acc[nt][0] *= scale_log2;
            s_acc[nt][1] *= scale_log2;
            s_acc[nt][2] *= scale_log2;
            s_acc[nt][3] *= scale_log2;
          }
          local_max0 = fmaxf(local_max0, fmaxf(s_acc[nt][0], s_acc[nt][1]));
          local_max1 = fmaxf(local_max1, fmaxf(s_acc[nt][2], s_acc[nt][3]));
        }
      } else {
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
          const int col0 = nt * 8 + 2 * tid_in_grp;
          const int c0 = k_start + col0;
          const int c1 = c0 + 1;
          float f0 = scale_log2;
          float f1 = scale_log2;
          if constexpr (kIsInt8) {
            const float ks0 = __shfl_sync(0xffffffffu, ks_lane, col0);
            const float ks1 = __shfl_sync(0xffffffffu, ks_lane, col0 + 1);
            s_acc[nt][0] = (c0 < lim0) ? ((s_acc[nt][0] * ks0) * f0) : paged_neg_inf();
            s_acc[nt][1] = (c1 < lim0) ? ((s_acc[nt][1] * ks1) * f1) : paged_neg_inf();
            s_acc[nt][2] = (c0 < lim1) ? ((s_acc[nt][2] * ks0) * f0) : paged_neg_inf();
            s_acc[nt][3] = (c1 < lim1) ? ((s_acc[nt][3] * ks1) * f1) : paged_neg_inf();
          } else {
            s_acc[nt][0] = (c0 < lim0) ? (s_acc[nt][0] * f0) : paged_neg_inf();
            s_acc[nt][1] = (c1 < lim0) ? (s_acc[nt][1] * f1) : paged_neg_inf();
            s_acc[nt][2] = (c0 < lim1) ? (s_acc[nt][2] * f0) : paged_neg_inf();
            s_acc[nt][3] = (c1 < lim1) ? (s_acc[nt][3] * f1) : paged_neg_inf();
          }
          local_max0 = fmaxf(local_max0, fmaxf(s_acc[nt][0], s_acc[nt][1]));
          local_max1 = fmaxf(local_max1, fmaxf(s_acc[nt][2], s_acc[nt][3]));
        }
      }
      local_max0 = fmaxf(local_max0, __shfl_xor_sync(0xffffffffu, local_max0, 1));
      local_max0 = fmaxf(local_max0, __shfl_xor_sync(0xffffffffu, local_max0, 2));
      local_max1 = fmaxf(local_max1, __shfl_xor_sync(0xffffffffu, local_max1, 1));
      local_max1 = fmaxf(local_max1, __shfl_xor_sync(0xffffffffu, local_max1, 2));
)cuda"
R"cuda(
      const bool any0 = (local_max0 != paged_neg_inf());
      const bool any1 = (local_max1 != paged_neg_inf());
      const float new_m0 = any0
          ? ((m_row0 == paged_neg_inf()) ? local_max0 : fmaxf(m_row0, local_max0))
          : m_row0;
      const float new_m1 = any1
          ? ((m_row1 == paged_neg_inf()) ? local_max1 : fmaxf(m_row1, local_max1))
          : m_row1;
      const float alpha0 =
          (any0 && m_row0 != paged_neg_inf()) ? ptx_ex2_approx_ftz(m_row0 - new_m0) : 1.0f;
      const float alpha1 =
          (any1 && m_row1 != paged_neg_inf()) ? ptx_ex2_approx_ftz(m_row1 - new_m1) : 1.0f;

      float local_sum0 = 0.0f;
      float local_sum1 = 0.0f;
      #pragma unroll
      for (int ks = 0; ks < 2; ++ks) {
        const int nt0 = ks * 2;
        const int nt1 = ks * 2 + 1;
        float p00, p01, p10, p11, p02, p03, p12, p13;
        if (full_unmasked) {
          p00 = ptx_ex2_approx_ftz(s_acc[nt0][0] - new_m0);
          p01 = ptx_ex2_approx_ftz(s_acc[nt0][1] - new_m0);
          p10 = ptx_ex2_approx_ftz(s_acc[nt0][2] - new_m1);
          p11 = ptx_ex2_approx_ftz(s_acc[nt0][3] - new_m1);
          p02 = ptx_ex2_approx_ftz(s_acc[nt1][0] - new_m0);
          p03 = ptx_ex2_approx_ftz(s_acc[nt1][1] - new_m0);
          p12 = ptx_ex2_approx_ftz(s_acc[nt1][2] - new_m1);
          p13 = ptx_ex2_approx_ftz(s_acc[nt1][3] - new_m1);
        } else {
          p00 = (s_acc[nt0][0] != paged_neg_inf()) ? ptx_ex2_approx_ftz(s_acc[nt0][0] - new_m0) : 0.0f;
          p01 = (s_acc[nt0][1] != paged_neg_inf()) ? ptx_ex2_approx_ftz(s_acc[nt0][1] - new_m0) : 0.0f;
          p10 = (s_acc[nt0][2] != paged_neg_inf()) ? ptx_ex2_approx_ftz(s_acc[nt0][2] - new_m1) : 0.0f;
          p11 = (s_acc[nt0][3] != paged_neg_inf()) ? ptx_ex2_approx_ftz(s_acc[nt0][3] - new_m1) : 0.0f;
          p02 = (s_acc[nt1][0] != paged_neg_inf()) ? ptx_ex2_approx_ftz(s_acc[nt1][0] - new_m0) : 0.0f;
          p03 = (s_acc[nt1][1] != paged_neg_inf()) ? ptx_ex2_approx_ftz(s_acc[nt1][1] - new_m0) : 0.0f;
          p12 = (s_acc[nt1][2] != paged_neg_inf()) ? ptx_ex2_approx_ftz(s_acc[nt1][2] - new_m1) : 0.0f;
          p13 = (s_acc[nt1][3] != paged_neg_inf()) ? ptx_ex2_approx_ftz(s_acc[nt1][3] - new_m1) : 0.0f;
        }
        local_sum0 += (p00 + p01) + (p02 + p03);
        local_sum1 += (p10 + p11) + (p12 + p13);
        if constexpr (kIsInt8) {
          const int col0 = nt0 * 8 + 2 * tid_in_grp;
          const int col2 = nt1 * 8 + 2 * tid_in_grp;
          const float vs0 = __shfl_sync(0xffffffffu, vs_lane, col0);
          const float vs1 = __shfl_sync(0xffffffffu, vs_lane, col0 + 1);
          const float vs2 = __shfl_sync(0xffffffffu, vs_lane, col2);
          const float vs3 = __shfl_sync(0xffffffffu, vs_lane, col2 + 1);
          p_frag[ks][0] = paged_tc_pack_bf16x2(
              (p00 != 0.0f) ? (p00 * vs0) : 0.0f,
              (p01 != 0.0f) ? (p01 * vs1) : 0.0f);
          p_frag[ks][1] = paged_tc_pack_bf16x2(
              (p10 != 0.0f) ? (p10 * vs0) : 0.0f,
              (p11 != 0.0f) ? (p11 * vs1) : 0.0f);
          p_frag[ks][2] = paged_tc_pack_bf16x2(
              (p02 != 0.0f) ? (p02 * vs2) : 0.0f,
              (p03 != 0.0f) ? (p03 * vs3) : 0.0f);
          p_frag[ks][3] = paged_tc_pack_bf16x2(
              (p12 != 0.0f) ? (p12 * vs2) : 0.0f,
              (p13 != 0.0f) ? (p13 * vs3) : 0.0f);
        } else {
          p_frag[ks][0] = paged_tc_pack_bf16x2(p00, p01);
          p_frag[ks][1] = paged_tc_pack_bf16x2(p10, p11);
          p_frag[ks][2] = paged_tc_pack_bf16x2(p02, p03);
          p_frag[ks][3] = paged_tc_pack_bf16x2(p12, p13);
        }
      }
      local_sum0 += __shfl_xor_sync(0xffffffffu, local_sum0, 1);
      local_sum0 += __shfl_xor_sync(0xffffffffu, local_sum0, 2);
      local_sum1 += __shfl_xor_sync(0xffffffffu, local_sum1, 1);
      local_sum1 += __shfl_xor_sync(0xffffffffu, local_sum1, 2);

      if (alpha0 != 1.0f || alpha1 != 1.0f) {
        #pragma unroll
        for (int t = 0; t < 32; ++t) {
          accO[t][0] *= alpha0;
          accO[t][1] *= alpha0;
          accO[t][2] *= alpha1;
          accO[t][3] *= alpha1;
        }
      }
      l_row0 = l_row0 * alpha0 + local_sum0;
      l_row1 = l_row1 * alpha1 + local_sum1;
      m_row0 = new_m0;
      m_row1 = new_m1;
    }

    if constexpr (!kIsInt8) {
      __syncthreads();
      if (tile + 1 < num_tiles) {
        paged_tc_load_k_bf16_async(
            sK, k_pool_u4, block_table, lb0 + blocks_per_tile, blk_end,
            split_tok_end, hkv, num_kv_heads, block_size, num_blocks, tid);
      }
      paged_tc_load_v_bf16(
          sV, v_pool_u4, block_table, lb0, blk_end, split_tok_end, hkv,
          num_kv_heads, block_size, num_blocks, warp, lane);
      __syncthreads();
    } else {
      paged_tc_load_v_int8(
          sV, v_pool_u4, block_table, lb0, blk_end, split_tok_end, hkv,
          num_kv_heads, block_size, num_blocks, warp, lane);
      __syncthreads();
    }

    if (warp_tile_active) {
      #pragma unroll
      for (int ks = 0; ks < 2; ++ks) {
        const int vr = ks * 16 + v_ld_r0;
        #pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
          const int c8 = v_ld_c8_base + dt * 2;
          u32_t b0, b1, b2, b3;
          ptx_ldmatrix_x4_trans(b0, b1, b2, b3, &sV[paged_tc_swiz256(vr, c8)]);
          const int t0 = dt * 2;
          const int t1 = dt * 2 + 1;
          ptx_mma_m16n8k16_bf16_c_v(
              accO[t0][0], accO[t0][1], accO[t0][2], accO[t0][3],
              p_frag[ks][0], p_frag[ks][1], p_frag[ks][2], p_frag[ks][3],
              b0, b1, accO[t0][0], accO[t0][1], accO[t0][2], accO[t0][3]);
          ptx_mma_m16n8k16_bf16_c_v(
              accO[t1][0], accO[t1][1], accO[t1][2], accO[t1][3],
              p_frag[ks][0], p_frag[ks][1], p_frag[ks][2], p_frag[ks][3],
              b2, b3, accO[t1][0], accO[t1][1], accO[t1][2], accO[t1][3]);
        }
      }
    }
  }

  // Output store: BF16 directly (splits == 1, optional fused gate) or FP32 partials + stats.
  if (splits == 1) {
    const float inv_l0 = (l_row0 > 0.0f) ? (1.0f / l_row0) : 0.0f;
    const float inv_l1 = (l_row1 > 0.0f) ? (1.0f / l_row1) : 0.0f;
    if (row0_abs < rows) {
      nv_bfloat16* dst0 =
          out + (static_cast<i64_t>(row0_abs) * num_q_heads + hq) * D;
      if constexpr (HasGate) {
        const nv_bfloat16* g0 =
            gate + static_cast<i64_t>(row0_abs) * gate_row_stride +
            static_cast<i64_t>(hq) * D;
        #pragma unroll
        for (int t = 0; t < 32; ++t) {
          const int col = t * 8 + 2 * tid_in_grp;
          const __nv_bfloat162 gv = *reinterpret_cast<const __nv_bfloat162*>(&g0[col]);
          *reinterpret_cast<u32_t*>(&dst0[col]) =
              paged_tc_gate_pack_bf16x2(accO[t][0] * inv_l0, accO[t][1] * inv_l0, gv);
        }
      } else {
        #pragma unroll
        for (int t = 0; t < 32; ++t) {
          *reinterpret_cast<u32_t*>(&dst0[t * 8 + 2 * tid_in_grp]) =
              paged_tc_pack_bf16x2(accO[t][0] * inv_l0, accO[t][1] * inv_l0);
        }
      }
    }
    if (row1_abs < rows) {
      nv_bfloat16* dst1 =
          out + (static_cast<i64_t>(row1_abs) * num_q_heads + hq) * D;
      if constexpr (HasGate) {
        const nv_bfloat16* g1 =
            gate + static_cast<i64_t>(row1_abs) * gate_row_stride +
            static_cast<i64_t>(hq) * D;
        #pragma unroll
        for (int t = 0; t < 32; ++t) {
          const int col = t * 8 + 2 * tid_in_grp;
          const __nv_bfloat162 gv = *reinterpret_cast<const __nv_bfloat162*>(&g1[col]);
          *reinterpret_cast<u32_t*>(&dst1[col]) =
              paged_tc_gate_pack_bf16x2(accO[t][2] * inv_l1, accO[t][3] * inv_l1, gv);
        }
      } else {
        #pragma unroll
        for (int t = 0; t < 32; ++t) {
          *reinterpret_cast<u32_t*>(&dst1[t * 8 + 2 * tid_in_grp]) =
              paged_tc_pack_bf16x2(accO[t][2] * inv_l1, accO[t][3] * inv_l1);
        }
      }
    }
  } else {
    if (row0_abs < rows) {
      const i64_t slot0 =
          (static_cast<i64_t>(row0_abs) * num_q_heads + hq) * splits + split;
      if (tid_in_grp == 0) {
        stats[slot0 * 2 + 0] =
            (l_row0 > 0.0f) ? (m_row0 * kLn2) : paged_neg_inf();
        stats[slot0 * 2 + 1] = l_row0;
      }
      float* part0 = workspace + slot0 * D;
      #pragma unroll
      for (int t = 0; t < 32; ++t) {
        *reinterpret_cast<float2*>(&part0[t * 8 + 2 * tid_in_grp]) =
            make_float2(accO[t][0], accO[t][1]);
      }
    }
    if (row1_abs < rows) {
      const i64_t slot1 =
          (static_cast<i64_t>(row1_abs) * num_q_heads + hq) * splits + split;
      if (tid_in_grp == 0) {
        stats[slot1 * 2 + 0] =
            (l_row1 > 0.0f) ? (m_row1 * kLn2) : paged_neg_inf();
        stats[slot1 * 2 + 1] = l_row1;
      }
      float* part1 = workspace + slot1 * D;
      #pragma unroll
      for (int t = 0; t < 32; ++t) {
        *reinterpret_cast<float2*>(&part1[t * 8 + 2 * tid_in_grp]) =
            make_float2(accO[t][2], accO[t][3]);
      }
    }
  }
#else
  (void)Q; (void)k_pool_raw; (void)v_pool_raw; (void)k_scale; (void)v_scale;
  (void)block_table; (void)workspace; (void)out; (void)gate;
  (void)stats_offset; (void)gate_row_stride; (void)committed_tokens;
  (void)rows; (void)splits; (void)block_size; (void)num_q_heads;
  (void)num_kv_heads; (void)num_blocks; (void)scale_log2;
#endif
}
)cuda"
R"cuda(
// =============================================================================
// Kernel 9B: GQA-4 Grouped + cp.async-Overlapped FlashAttention-2 (D=256)
//   Br_tok = 16 tokens x 4 consecutive Q heads (1 warp/Q-head) => 4x fewer KV
//   loads vs Br=64 single-head kernel AND zero causal warp divergence!
//   48.000 KB exact SMEM: sQ_hi (16 KB) + kv_bf (16 KB) + k_i8 (8 KB) + v_i8 (8 KB)
//   => 2 CTAs/SM on sm_80 and sm_121a, with cp.async.cg overlapping INT8 V load
//   during Q@K^T MMA and next-tile INT8 K load during P@V MMA!
// =============================================================================
template <int CacheMode>
__device__ __forceinline__ void paged_tc_prefetch_k_int8_async(
    i8_t* sK_i8,
    const uint4* __restrict__ k_pool_u4,
    const i32_t* __restrict__ block_table,
    i32_t lb0,
    i32_t blk_end,
    i32_t split_tok_end,
    i32_t hkv,
    i32_t num_kv_heads,
    i32_t block_size,
    i32_t num_blocks,
    i32_t tid) {
  uint4* dst_u4 = reinterpret_cast<uint4*>(sK_i8);
  const i32_t k_start = lb0 * block_size;
  if constexpr (CacheMode == 1) {
    // INT8 vLLM: K [nb, Hkv, 16, bs, 16]
    const int r = tid & 31;
    const int c16_base = tid >> 5;
    const i32_t lb = (block_size == 32) ? lb0 : (lb0 + (r >> 4));
    const i32_t t_in_blk = (block_size == 32) ? r : (r & 15);
    const bool blk_ok = (lb < blk_end);
    const i32_t pb = blk_ok ? __ldg(&block_table[lb]) : -1;
    const bool tok_ok = blk_ok && (k_start + r < split_tok_end) && paged_valid_blk(pb, num_blocks);
    const i64_t bh = tok_ok ? (static_cast<i64_t>(pb) * num_kv_heads + hkv) : 0LL;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int c16 = c16_base + i * 4;
      const void* gptr = tok_ok
          ? static_cast<const void*>(&k_pool_u4[(bh * 16LL + c16) * block_size + t_in_blk])
          : static_cast<const void*>(k_pool_u4);
      ptx_cp_async16_cg_zfill(&dst_u4[r * 16 + c16], gptr, tok_ok);
    }
  } else {
    // INT8 KTM: K [nb, Hkv, bs, 256]
    const int c16 = tid & 15;
    const int r_base = tid >> 4;
    if (block_size == 32 && k_start + 32 <= split_tok_end) {
      const i32_t pb = __ldg(&block_table[lb0]);
      if (paged_valid_blk(pb, num_blocks)) {
        const i64_t bh = static_cast<i64_t>(pb) * num_kv_heads + hkv;
        const uint4* base = k_pool_u4 + (bh * 32LL + r_base) * 16LL + c16;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
          const int r = r_base + i * 8;
          ptx_cp_async16_cg(&dst_u4[r * 16 + c16], base + static_cast<i64_t>(i) * 128LL);
        }
      } else {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
          const int r = r_base + i * 8;
          ptx_cp_async16_cg_zfill(&dst_u4[r * 16 + c16], k_pool_u4, false);
        }
      }
    } else {
      #pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int r = r_base + i * 8;
        const i32_t lb = (block_size == 32) ? lb0 : (lb0 + (r >> 4));
        const i32_t t_in_blk = (block_size == 32) ? r : (r & 15);
        const bool blk_ok = (lb < blk_end);
        const i32_t pb = blk_ok ? __ldg(&block_table[lb]) : -1;
        const bool tok_ok = blk_ok && (k_start + r < split_tok_end) && paged_valid_blk(pb, num_blocks);
        const i64_t bh = tok_ok ? (static_cast<i64_t>(pb) * num_kv_heads + hkv) : 0LL;
        const void* gptr = tok_ok
            ? static_cast<const void*>(&k_pool_u4[(bh * block_size + t_in_blk) * 16LL + c16])
            : static_cast<const void*>(k_pool_u4);
        ptx_cp_async16_cg_zfill(&dst_u4[r * 16 + c16], gptr, tok_ok);
      }
    }
  }
  ptx_cp_commit();
}

__device__ __forceinline__ void paged_tc_unpack_k_int8_smem(
    nv_bfloat16* sK_bf,
    const i8_t* sK_i8,
    i32_t tid) {
  const uint4* src_u4 = reinterpret_cast<const uint4*>(sK_i8);
  const int c16 = tid & 15;
  const int r_base = tid >> 4;
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int r = r_base + i * 8;
    const uint4 raw = src_u4[r * 16 + c16];
    uint4 bf_lo, bf_hi;
    paged_i8x16_to_bf16x16(raw, bf_lo, bf_hi);
    *reinterpret_cast<uint4*>(&sK_bf[paged_tc_swiz256(r, c16 * 2)]) = bf_lo;
    *reinterpret_cast<uint4*>(&sK_bf[paged_tc_swiz256(r, c16 * 2 + 1)]) = bf_hi;
  }
}

__device__ __forceinline__ void paged_tc_prefetch_v_int8_async(
    i8_t* sV_i8,
    const uint4* __restrict__ v_pool_u4,
    const i32_t* __restrict__ block_table,
    i32_t lb0,
    i32_t blk_end,
    i32_t hkv,
    i32_t num_kv_heads,
    i32_t block_size,
    i32_t num_blocks,
    i32_t warp,
    i32_t lane) {
  uint4* dst_u4 = reinterpret_cast<uint4*>(sV_i8);
  const i32_t vc = lane & 1;
  const i32_t d_sub = lane >> 1;
  const i32_t c8_off = d_sub >> 3;

  const i32_t pb0 = __ldg(&block_table[lb0]);
  const bool pb0_ok = paged_valid_blk(pb0, num_blocks);
  const i64_t bh0 = pb0_ok ? (static_cast<i64_t>(pb0) * num_kv_heads + hkv) : 0LL;
  const bool has_lb1_raw = (block_size == 16) && (lb0 + 1 < blk_end);
  const i32_t pb1 = has_lb1_raw ? __ldg(&block_table[lb0 + 1]) : -1;
  const bool has_lb1 = has_lb1_raw && paged_valid_blk(pb1, num_blocks);
  const i64_t bh1 = has_lb1 ? (static_cast<i64_t>(pb1) * num_kv_heads + hkv) : 0LL;

  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int c8 = warp * 2 + i * 8 + c8_off;
    const int d = c8 * 8 + (d_sub & 7);
    uint4* dst = &dst_u4[d * 2 + vc];
    if (block_size == 32) {
      if (pb0_ok) {
        ptx_cp_async16_cg(dst, &v_pool_u4[(bh0 * 256LL + d) * 2LL + vc]);
      } else {
        ptx_cp_async16_cg_zfill(dst, v_pool_u4, false);
      }
    } else if (vc == 0) {
      if (pb0_ok) {
        ptx_cp_async16_cg(dst, &v_pool_u4[bh0 * 256LL + d]);
      } else {
        ptx_cp_async16_cg_zfill(dst, v_pool_u4, false);
      }
    } else {
      const void* gptr = has_lb1
          ? static_cast<const void*>(&v_pool_u4[bh1 * 256LL + d])
          : static_cast<const void*>(v_pool_u4);
      ptx_cp_async16_cg_zfill(dst, gptr, has_lb1);
    }
  }
  ptx_cp_commit();
}

__device__ __forceinline__ void paged_tc_unpack_v_int8_smem(
    nv_bfloat16* sV_bf,
    const i8_t* sV_i8,
    i32_t k_start,
    i32_t split_tok_end,
    i32_t warp,
    i32_t lane) {
  const uint4* src_u4 = reinterpret_cast<const uint4*>(sV_i8);
  const i32_t vc = lane & 1;
  const i32_t d_sub = lane >> 1;
  const i32_t is_odd_d = d_sub & 1;
  const i32_t d_pair = d_sub & 6;
  const i32_t c8_off = d_sub >> 3;
  const bool is_full = (k_start + 32 <= split_tok_end);

  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int c8 = warp * 2 + i * 8 + c8_off;
    const int d = c8 * 8 + (d_sub & 7);
    const uint4 v4 = src_u4[d * 2 + vc];
    #pragma unroll
    for (int step = 0; step < 8; ++step) {
      const int p_idx = (step + vc * 2 + c8_off) & 7;
      const int w = p_idx >> 1;
      const int half_w = p_idx & 1;
      const u32_t word = (w == 0) ? v4.x : ((w == 1) ? v4.y : ((w == 2) ? v4.z : v4.w));
      const u32_t ww = half_w ? (word >> 16) : word;
      i8_t b_even = static_cast<i8_t>(ww & 0xffu);
      i8_t b_odd = static_cast<i8_t>((ww >> 8) & 0xffu);
      const int r_even = vc * 16 + p_idx * 2;
      const int r_odd = r_even + 1;
      if (!is_full) {
        if (k_start + r_even >= split_tok_end) {
          b_even = 0;
        }
        if (k_start + r_odd >= split_tok_end) {
          b_odd = 0;
        }
      }
      const u32_t bf_pair = paged_i8x2_to_bf16x2(b_even, b_odd);
      const u32_t send_v = is_odd_d ? (bf_pair & 0xffffu) : (bf_pair >> 16);
      const u32_t recv_v = __shfl_xor_sync(0xffffffffu, send_v, 2);
      const u32_t packed = is_odd_d
          ? (recv_v | (bf_pair & 0xffff0000u))
          : ((bf_pair & 0xffffu) | (recv_v << 16));
      *reinterpret_cast<u32_t*>(&sV_bf[paged_tc_swiz256(r_even + is_odd_d, c8) + d_pair]) =
          packed;
    }
  }
}
)cuda"
R"cuda(
template <int CacheMode, bool HasGate>
__global__ __launch_bounds__(128, 2) void mlx_paged_prefill_tc_d256_gqa4_cuda(
    const nv_bfloat16* __restrict__ Q,
    const void* __restrict__ k_pool_raw,
    const void* __restrict__ v_pool_raw,
    const float* __restrict__ k_scale,
    const float* __restrict__ v_scale,
    const i32_t* __restrict__ block_table,
    float* __restrict__ workspace,
    nv_bfloat16* __restrict__ out,
    const nv_bfloat16* __restrict__ gate,
    i64_t stats_offset,
    i64_t gate_row_stride,
    i32_t committed_tokens,
    i32_t rows,
    i32_t splits,
    i32_t block_size,
    i32_t num_q_heads,
    i32_t num_kv_heads,
    i32_t num_blocks,
    float scale_log2) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
  constexpr int BR_TOK = 16;
  constexpr int BC = 32;
  constexpr int D = 256;
  constexpr bool kIsInt8 = (CacheMode == 1 || CacheMode == 2);
  constexpr float kLn2 = 0.6931471805599453f;

  const int gqa = num_q_heads / num_kv_heads;
  const int num_gqa_groups = gqa >> 2;
  const int num_q_blocks = (rows + BR_TOK - 1) / BR_TOK;
  const int qb_rev = static_cast<int>(blockIdx.x) / num_gqa_groups;
  const int gqa_grp = static_cast<int>(blockIdx.x) - qb_rev * num_gqa_groups;
  const int q_block = num_q_blocks - 1 - qb_rev;
  const int hkv = static_cast<int>(blockIdx.y);
  const int split = static_cast<int>(blockIdx.z);
  const int hq_base = hkv * gqa + gqa_grp * 4;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int group_id = lane >> 2;
  const int tid_in_grp = lane & 3;

  const int q_block_start = q_block * BR_TOK;

  const i32_t tile_last_row =
      ((q_block_start + BR_TOK - 1) < (rows - 1)) ? (q_block_start + BR_TOK - 1) : (rows - 1);
  const i32_t tile_visible_tokens = committed_tokens + tile_last_row + 1;
  const i32_t tile_blocks = (tile_visible_tokens + block_size - 1) / block_size;
  const i32_t blocks_per_tile = (block_size == 32) ? 1 : 2;
  const i32_t tile_pages = (tile_blocks + blocks_per_tile - 1) / blocks_per_tile;
  const i32_t pages_per_split = (tile_pages + splits - 1) / splits;
  const i32_t blk_begin = split * pages_per_split * blocks_per_tile;
  const i32_t blk_end = ((blk_begin + pages_per_split * blocks_per_tile) < tile_blocks)
      ? (blk_begin + pages_per_split * blocks_per_tile)
      : tile_blocks;

  // CTA-uniform early exit when this split has no blocks for this Q block.
  if (blk_begin >= blk_end) {
    const int hq = hq_base + warp;
    const int row0_abs = q_block_start + group_id;
    const int row1_abs = row0_abs + 8;
    float* stats = workspace + stats_offset;
    if (splits == 1) {
      if (row0_abs < rows) {
        nv_bfloat16* dst0 =
            out + (static_cast<i64_t>(row0_abs) * num_q_heads + hq) * D;
        #pragma unroll
        for (int t = 0; t < 32; ++t) {
          *reinterpret_cast<u32_t*>(&dst0[t * 8 + 2 * tid_in_grp]) = 0u;
        }
      }
      if (row1_abs < rows) {
        nv_bfloat16* dst1 =
            out + (static_cast<i64_t>(row1_abs) * num_q_heads + hq) * D;
        #pragma unroll
        for (int t = 0; t < 32; ++t) {
          *reinterpret_cast<u32_t*>(&dst1[t * 8 + 2 * tid_in_grp]) = 0u;
        }
      }
    } else {
      if (row0_abs < rows) {
        const i64_t slot0 =
            (static_cast<i64_t>(row0_abs) * num_q_heads + hq) * splits + split;
        if (tid_in_grp == 0) {
          stats[slot0 * 2 + 0] = paged_neg_inf();
          stats[slot0 * 2 + 1] = 0.0f;
        }
        float* part0 = workspace + slot0 * D;
        #pragma unroll
        for (int t = 0; t < 32; ++t) {
          *reinterpret_cast<float2*>(&part0[t * 8 + 2 * tid_in_grp]) =
              make_float2(0.0f, 0.0f);
        }
      }
      if (row1_abs < rows) {
        const i64_t slot1 =
            (static_cast<i64_t>(row1_abs) * num_q_heads + hq) * splits + split;
        if (tid_in_grp == 0) {
          stats[slot1 * 2 + 0] = paged_neg_inf();
          stats[slot1 * 2 + 1] = 0.0f;
        }
        float* part1 = workspace + slot1 * D;
        #pragma unroll
        for (int t = 0; t < 32; ++t) {
          *reinterpret_cast<float2*>(&part1[t * 8 + 2 * tid_in_grp]) =
              make_float2(0.0f, 0.0f);
        }
      }
    }
    return;
  }

  // Exactly 48.000 KB (49,152 B) static SMEM -> 2 CTAs/SM on sm_80 and sm_121a.
  __shared__ alignas(128) nv_bfloat16 sQ_hi[64 * 128];
  union SharedKV {
    struct {
      alignas(128) nv_bfloat16 kv_bf[BC * D];
      alignas(128) i8_t k_i8[BC * D];
      alignas(128) i8_t v_i8[BC * D];
    } i8;
    struct {
      alignas(128) nv_bfloat16 k[BC * D];
      alignas(128) nv_bfloat16 v[BC * D];
    } bf;
  };
  __shared__ SharedKV sKV;

  // Stage Q[q_block_start..+15, hq_base..+3, 0..255]: lo half in sKV.bf.k (then regs), hi half in sQ_hi.
  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int idx = tid + i * 128;
    const int r = idx >> 4;
    const int c8 = idx & 15;
    const int r_head = r >> 4;
    const int r_tok = r & 15;
    const int gr = q_block_start + r_tok;
    const int gh = hq_base + r_head;
    const bool ok = (gr < rows);
    const nv_bfloat16* row_ptr = ok
        ? (Q + (static_cast<i64_t>(gr) * num_q_heads + gh) * D)
        : Q;
    ptx_cp_async16_cg_zfill(&sKV.bf.k[paged_tc_swiz128(r, c8)], row_ptr + c8 * 8, ok);
    ptx_cp_async16_cg_zfill(&sQ_hi[paged_tc_swiz128(r, c8)], row_ptr + (c8 + 16) * 8, ok);
  }
  ptx_cp_commit();
  ptx_cp_wait<0>();
  __syncthreads();

  u32_t q_lo[8][4];
  {
    const int q_ld_r = warp * 16 + (lane & 15);
    const int q_ld_c8_base = (lane >> 4) & 1;
    #pragma unroll
    for (int kt = 0; kt < 8; ++kt) {
      ptx_ldmatrix_x4(
          q_lo[kt][0], q_lo[kt][1], q_lo[kt][2], q_lo[kt][3],
          &sKV.bf.k[paged_tc_swiz128(q_ld_r, q_ld_c8_base + kt * 2)]);
    }
  }
  __syncthreads();

  const uint4* k_pool_u4 = reinterpret_cast<const uint4*>(k_pool_raw);
  const uint4* v_pool_u4 = reinterpret_cast<const uint4*>(v_pool_raw);
  const i32_t split_tok_end = ((blk_end * block_size) < tile_visible_tokens)
      ? (blk_end * block_size)
      : tile_visible_tokens;
  const i32_t num_tiles =
      ((blk_end - blk_begin) + blocks_per_tile - 1) / blocks_per_tile;

  // All 4 warps share the exact same 16 tokens -> zero causal warp divergence!
  const i32_t warp_min_lim = ((committed_tokens + q_block_start + 1) < split_tok_end)
      ? (committed_tokens + q_block_start + 1)
      : split_tok_end;
  const i32_t lim0 = ((q_block_start + group_id) < rows)
      ? (((committed_tokens + q_block_start + group_id + 1) < split_tok_end)
             ? (committed_tokens + q_block_start + group_id + 1)
             : split_tok_end)
      : 0;
  const i32_t lim1 = ((q_block_start + group_id + 8) < rows)
      ? (((committed_tokens + q_block_start + group_id + 9) < split_tok_end)
             ? (committed_tokens + q_block_start + group_id + 9)
             : split_tok_end)
      : 0;

  if constexpr (!kIsInt8) {
    paged_tc_load_k_bf16_async(
        sKV.bf.k, k_pool_u4, block_table, blk_begin, blk_end, split_tok_end, hkv,
        num_kv_heads, block_size, num_blocks, tid);
  } else {
    paged_tc_prefetch_k_int8_async<CacheMode>(
        sKV.i8.k_i8, k_pool_u4, block_table, blk_begin, blk_end, split_tok_end, hkv,
        num_kv_heads, block_size, num_blocks, tid);
    ptx_cp_wait<0>();
    __syncthreads();
    paged_tc_unpack_k_int8_smem(sKV.i8.kv_bf, sKV.i8.k_i8, tid);
    __syncthreads();
  }

  float accO[32][4];
  #pragma unroll
  for (int t = 0; t < 32; ++t) {
    accO[t][0] = 0.0f;
    accO[t][1] = 0.0f;
    accO[t][2] = 0.0f;
    accO[t][3] = 0.0f;
  }
  float m_row0 = paged_neg_inf();
  float m_row1 = paged_neg_inf();
  float l_row0 = 0.0f;
  float l_row1 = 0.0f;

  for (i32_t tile = 0; tile < num_tiles; ++tile) {
    const i32_t lb0 = blk_begin + tile * blocks_per_tile;
    const i32_t k_start = lb0 * block_size;

    if constexpr (!kIsInt8) {
      ptx_cp_wait<0>();
      __syncthreads();
    } else {
      // Overlap INT8 V prefetch for this tile with Q @ K^T MMA + softmax!
      paged_tc_prefetch_v_int8_async(
          sKV.i8.v_i8, v_pool_u4, block_table, lb0, blk_end, hkv,
          num_kv_heads, block_size, num_blocks, warp, lane);
    }

    u32_t p_frag[2][4];
    {
      float ks_lane = 0.0f;
      float vs_lane = 0.0f;
      if constexpr (kIsInt8) {
        const i32_t sc_lb = (block_size == 32) ? lb0 : (lb0 + (lane >> 4));
        const i32_t sc_off = (block_size == 32) ? lane : (lane & 15);
        if (sc_lb < blk_end && (k_start + lane) < split_tok_end) {
          const i32_t sc_pb = __ldg(&block_table[sc_lb]);
          if (paged_valid_blk(sc_pb, num_blocks)) {
            const i64_t sc_idx =
                (static_cast<i64_t>(sc_pb) * num_kv_heads + hkv) * block_size + sc_off;
            ks_lane = __ldg(&k_scale[sc_idx]);
            vs_lane = __ldg(&v_scale[sc_idx]);
          }
        }
      }

      float s_acc[4][4] = {};
      {
        const int k_ld_r0 = ((lane >> 4) * 8) + (lane & 7);
        const int k_ld_c8_base = (lane >> 3) & 1;
        #pragma unroll
        for (int kt = 0; kt < 8; ++kt) {
          const int c8 = k_ld_c8_base + kt * 2;
          u32_t b0, b1, b2, b3;
          ptx_ldmatrix_x4(b0, b1, b2, b3, &sKV.bf.k[paged_tc_swiz256(k_ld_r0, c8)]);
          ptx_mma_m16n8k16_bf16_c_v(
              s_acc[0][0], s_acc[0][1], s_acc[0][2], s_acc[0][3],
              q_lo[kt][0], q_lo[kt][1], q_lo[kt][2], q_lo[kt][3],
              b0, b1, s_acc[0][0], s_acc[0][1], s_acc[0][2], s_acc[0][3]);
          ptx_mma_m16n8k16_bf16_c_v(
              s_acc[1][0], s_acc[1][1], s_acc[1][2], s_acc[1][3],
              q_lo[kt][0], q_lo[kt][1], q_lo[kt][2], q_lo[kt][3],
              b2, b3, s_acc[1][0], s_acc[1][1], s_acc[1][2], s_acc[1][3]);
          ptx_ldmatrix_x4(b0, b1, b2, b3, &sKV.bf.k[paged_tc_swiz256(k_ld_r0 + 16, c8)]);
          ptx_mma_m16n8k16_bf16_c_v(
              s_acc[2][0], s_acc[2][1], s_acc[2][2], s_acc[2][3],
              q_lo[kt][0], q_lo[kt][1], q_lo[kt][2], q_lo[kt][3],
              b0, b1, s_acc[2][0], s_acc[2][1], s_acc[2][2], s_acc[2][3]);
          ptx_mma_m16n8k16_bf16_c_v(
              s_acc[3][0], s_acc[3][1], s_acc[3][2], s_acc[3][3],
              q_lo[kt][0], q_lo[kt][1], q_lo[kt][2], q_lo[kt][3],
              b2, b3, s_acc[3][0], s_acc[3][1], s_acc[3][2], s_acc[3][3]);
        }
        const int q_ld_r = warp * 16 + (lane & 15);
        const int q_ld_c8_base = (lane >> 4) & 1;
        #pragma unroll
        for (int kt = 0; kt < 8; ++kt) {
          u32_t a0, a1, a2, a3;
          ptx_ldmatrix_x4(
              a0, a1, a2, a3, &sQ_hi[paged_tc_swiz128(q_ld_r, q_ld_c8_base + kt * 2)]);
          const int c8 = k_ld_c8_base + 16 + kt * 2;
          u32_t b0, b1, b2, b3;
          ptx_ldmatrix_x4(b0, b1, b2, b3, &sKV.bf.k[paged_tc_swiz256(k_ld_r0, c8)]);
          ptx_mma_m16n8k16_bf16_c_v(
              s_acc[0][0], s_acc[0][1], s_acc[0][2], s_acc[0][3],
              a0, a1, a2, a3, b0, b1, s_acc[0][0], s_acc[0][1], s_acc[0][2], s_acc[0][3]);
          ptx_mma_m16n8k16_bf16_c_v(
              s_acc[1][0], s_acc[1][1], s_acc[1][2], s_acc[1][3],
              a0, a1, a2, a3, b2, b3, s_acc[1][0], s_acc[1][1], s_acc[1][2], s_acc[1][3]);
          ptx_ldmatrix_x4(b0, b1, b2, b3, &sKV.bf.k[paged_tc_swiz256(k_ld_r0 + 16, c8)]);
          ptx_mma_m16n8k16_bf16_c_v(
              s_acc[2][0], s_acc[2][1], s_acc[2][2], s_acc[2][3],
              a0, a1, a2, a3, b0, b1, s_acc[2][0], s_acc[2][1], s_acc[2][2], s_acc[2][3]);
          ptx_mma_m16n8k16_bf16_c_v(
              s_acc[3][0], s_acc[3][1], s_acc[3][2], s_acc[3][3],
              a0, a1, a2, a3, b2, b3, s_acc[3][0], s_acc[3][1], s_acc[3][2], s_acc[3][3]);
        }
      }
)cuda"
R"cuda(
      float local_max0 = paged_neg_inf();
      float local_max1 = paged_neg_inf();
      const bool full_unmasked = (k_start + BC <= warp_min_lim);
      if (full_unmasked) {
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
          if constexpr (kIsInt8) {
            const int col0 = nt * 8 + 2 * tid_in_grp;
            const float ks0 = __shfl_sync(0xffffffffu, ks_lane, col0);
            const float ks1 = __shfl_sync(0xffffffffu, ks_lane, col0 + 1);
            s_acc[nt][0] = (s_acc[nt][0] * ks0) * scale_log2;
            s_acc[nt][1] = (s_acc[nt][1] * ks1) * scale_log2;
            s_acc[nt][2] = (s_acc[nt][2] * ks0) * scale_log2;
            s_acc[nt][3] = (s_acc[nt][3] * ks1) * scale_log2;
          } else {
            s_acc[nt][0] *= scale_log2;
            s_acc[nt][1] *= scale_log2;
            s_acc[nt][2] *= scale_log2;
            s_acc[nt][3] *= scale_log2;
          }
          local_max0 = fmaxf(local_max0, fmaxf(s_acc[nt][0], s_acc[nt][1]));
          local_max1 = fmaxf(local_max1, fmaxf(s_acc[nt][2], s_acc[nt][3]));
        }
      } else {
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
          const int col0 = nt * 8 + 2 * tid_in_grp;
          const int c0 = k_start + col0;
          const int c1 = c0 + 1;
          if constexpr (kIsInt8) {
            const float ks0 = __shfl_sync(0xffffffffu, ks_lane, col0);
            const float ks1 = __shfl_sync(0xffffffffu, ks_lane, col0 + 1);
            s_acc[nt][0] = (c0 < lim0) ? ((s_acc[nt][0] * ks0) * scale_log2) : paged_neg_inf();
            s_acc[nt][1] = (c1 < lim0) ? ((s_acc[nt][1] * ks1) * scale_log2) : paged_neg_inf();
            s_acc[nt][2] = (c0 < lim1) ? ((s_acc[nt][2] * ks0) * scale_log2) : paged_neg_inf();
            s_acc[nt][3] = (c1 < lim1) ? ((s_acc[nt][3] * ks1) * scale_log2) : paged_neg_inf();
          } else {
            s_acc[nt][0] = (c0 < lim0) ? (s_acc[nt][0] * scale_log2) : paged_neg_inf();
            s_acc[nt][1] = (c1 < lim0) ? (s_acc[nt][1] * scale_log2) : paged_neg_inf();
            s_acc[nt][2] = (c0 < lim1) ? (s_acc[nt][2] * scale_log2) : paged_neg_inf();
            s_acc[nt][3] = (c1 < lim1) ? (s_acc[nt][3] * scale_log2) : paged_neg_inf();
          }
          local_max0 = fmaxf(local_max0, fmaxf(s_acc[nt][0], s_acc[nt][1]));
          local_max1 = fmaxf(local_max1, fmaxf(s_acc[nt][2], s_acc[nt][3]));
        }
      }
      local_max0 = fmaxf(local_max0, __shfl_xor_sync(0xffffffffu, local_max0, 1));
      local_max0 = fmaxf(local_max0, __shfl_xor_sync(0xffffffffu, local_max0, 2));
      local_max1 = fmaxf(local_max1, __shfl_xor_sync(0xffffffffu, local_max1, 1));
      local_max1 = fmaxf(local_max1, __shfl_xor_sync(0xffffffffu, local_max1, 2));

      const bool any0 = (local_max0 != paged_neg_inf());
      const bool any1 = (local_max1 != paged_neg_inf());
      const float new_m0 = any0
          ? ((m_row0 == paged_neg_inf()) ? local_max0 : fmaxf(m_row0, local_max0))
          : m_row0;
      const float new_m1 = any1
          ? ((m_row1 == paged_neg_inf()) ? local_max1 : fmaxf(m_row1, local_max1))
          : m_row1;
      const float alpha0 =
          (any0 && m_row0 != paged_neg_inf()) ? ptx_ex2_approx_ftz(m_row0 - new_m0) : 1.0f;
      const float alpha1 =
          (any1 && m_row1 != paged_neg_inf()) ? ptx_ex2_approx_ftz(m_row1 - new_m1) : 1.0f;

      float local_sum0 = 0.0f;
      float local_sum1 = 0.0f;
      #pragma unroll
      for (int ks = 0; ks < 2; ++ks) {
        const int nt0 = ks * 2;
        const int nt1 = ks * 2 + 1;
        float p00, p01, p10, p11, p02, p03, p12, p13;
        if (full_unmasked) {
          p00 = ptx_ex2_approx_ftz(s_acc[nt0][0] - new_m0);
          p01 = ptx_ex2_approx_ftz(s_acc[nt0][1] - new_m0);
          p10 = ptx_ex2_approx_ftz(s_acc[nt0][2] - new_m1);
          p11 = ptx_ex2_approx_ftz(s_acc[nt0][3] - new_m1);
          p02 = ptx_ex2_approx_ftz(s_acc[nt1][0] - new_m0);
          p03 = ptx_ex2_approx_ftz(s_acc[nt1][1] - new_m0);
          p12 = ptx_ex2_approx_ftz(s_acc[nt1][2] - new_m1);
          p13 = ptx_ex2_approx_ftz(s_acc[nt1][3] - new_m1);
        } else {
          p00 = (s_acc[nt0][0] != paged_neg_inf()) ? ptx_ex2_approx_ftz(s_acc[nt0][0] - new_m0) : 0.0f;
          p01 = (s_acc[nt0][1] != paged_neg_inf()) ? ptx_ex2_approx_ftz(s_acc[nt0][1] - new_m0) : 0.0f;
          p10 = (s_acc[nt0][2] != paged_neg_inf()) ? ptx_ex2_approx_ftz(s_acc[nt0][2] - new_m1) : 0.0f;
          p11 = (s_acc[nt0][3] != paged_neg_inf()) ? ptx_ex2_approx_ftz(s_acc[nt0][3] - new_m1) : 0.0f;
          p02 = (s_acc[nt1][0] != paged_neg_inf()) ? ptx_ex2_approx_ftz(s_acc[nt1][0] - new_m0) : 0.0f;
          p03 = (s_acc[nt1][1] != paged_neg_inf()) ? ptx_ex2_approx_ftz(s_acc[nt1][1] - new_m0) : 0.0f;
          p12 = (s_acc[nt1][2] != paged_neg_inf()) ? ptx_ex2_approx_ftz(s_acc[nt1][2] - new_m1) : 0.0f;
          p13 = (s_acc[nt1][3] != paged_neg_inf()) ? ptx_ex2_approx_ftz(s_acc[nt1][3] - new_m1) : 0.0f;
        }
        local_sum0 += (p00 + p01) + (p02 + p03);
        local_sum1 += (p10 + p11) + (p12 + p13);
        if constexpr (kIsInt8) {
          const int col0 = nt0 * 8 + 2 * tid_in_grp;
          const int col2 = nt1 * 8 + 2 * tid_in_grp;
          const float vs0 = __shfl_sync(0xffffffffu, vs_lane, col0);
          const float vs1 = __shfl_sync(0xffffffffu, vs_lane, col0 + 1);
          const float vs2 = __shfl_sync(0xffffffffu, vs_lane, col2);
          const float vs3 = __shfl_sync(0xffffffffu, vs_lane, col2 + 1);
          p_frag[ks][0] = paged_tc_pack_bf16x2(
              (p00 != 0.0f) ? (p00 * vs0) : 0.0f,
              (p01 != 0.0f) ? (p01 * vs1) : 0.0f);
          p_frag[ks][1] = paged_tc_pack_bf16x2(
              (p10 != 0.0f) ? (p10 * vs0) : 0.0f,
              (p11 != 0.0f) ? (p11 * vs1) : 0.0f);
          p_frag[ks][2] = paged_tc_pack_bf16x2(
              (p02 != 0.0f) ? (p02 * vs2) : 0.0f,
              (p03 != 0.0f) ? (p03 * vs3) : 0.0f);
          p_frag[ks][3] = paged_tc_pack_bf16x2(
              (p12 != 0.0f) ? (p12 * vs2) : 0.0f,
              (p13 != 0.0f) ? (p13 * vs3) : 0.0f);
        } else {
          p_frag[ks][0] = paged_tc_pack_bf16x2(p00, p01);
          p_frag[ks][1] = paged_tc_pack_bf16x2(p10, p11);
          p_frag[ks][2] = paged_tc_pack_bf16x2(p02, p03);
          p_frag[ks][3] = paged_tc_pack_bf16x2(p12, p13);
        }
      }
      local_sum0 += __shfl_xor_sync(0xffffffffu, local_sum0, 1);
      local_sum0 += __shfl_xor_sync(0xffffffffu, local_sum0, 2);
      local_sum1 += __shfl_xor_sync(0xffffffffu, local_sum1, 1);
      local_sum1 += __shfl_xor_sync(0xffffffffu, local_sum1, 2);

      if (alpha0 != 1.0f || alpha1 != 1.0f) {
        #pragma unroll
        for (int t = 0; t < 32; ++t) {
          accO[t][0] *= alpha0;
          accO[t][1] *= alpha0;
          accO[t][2] *= alpha1;
          accO[t][3] *= alpha1;
        }
      }
      l_row0 = l_row0 * alpha0 + local_sum0;
      l_row1 = l_row1 * alpha1 + local_sum1;
      m_row0 = new_m0;
      m_row1 = new_m1;
    }

    if constexpr (!kIsInt8) {
      __syncthreads();
      if (tile + 1 < num_tiles) {
        paged_tc_load_k_bf16_async(
            sKV.bf.k, k_pool_u4, block_table, lb0 + blocks_per_tile, blk_end,
            split_tok_end, hkv, num_kv_heads, block_size, num_blocks, tid);
      }
      paged_tc_load_v_bf16(
          sKV.bf.v, v_pool_u4, block_table, lb0, blk_end, split_tok_end, hkv,
          num_kv_heads, block_size, num_blocks, warp, lane);
      __syncthreads();
    } else {
      // Wait for tile V in v_i8 AND ensure all warps finished reading K from kv_bf.
      ptx_cp_wait<0>();
      __syncthreads();
      // Overlap next-tile INT8 K prefetch into k_i8 with unpack_v + P @ V MMA!
      if (tile + 1 < num_tiles) {
        paged_tc_prefetch_k_int8_async<CacheMode>(
            sKV.i8.k_i8, k_pool_u4, block_table, lb0 + blocks_per_tile, blk_end,
            split_tok_end, hkv, num_kv_heads, block_size, num_blocks, tid);
      }
      paged_tc_unpack_v_int8_smem(
          sKV.i8.kv_bf, sKV.i8.v_i8, k_start, split_tok_end, warp, lane);
      __syncthreads();
    }

    {
      const int v_ld_r0 = lane & 15;
      const int v_ld_c8_base = (lane >> 4) & 1;
      #pragma unroll
      for (int ks = 0; ks < 2; ++ks) {
        const int vr = ks * 16 + v_ld_r0;
        #pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
          const int c8 = v_ld_c8_base + dt * 2;
          u32_t b0, b1, b2, b3;
          if constexpr (kIsInt8) {
            ptx_ldmatrix_x4_trans(b0, b1, b2, b3, &sKV.i8.kv_bf[paged_tc_swiz256(vr, c8)]);
          } else {
            ptx_ldmatrix_x4_trans(b0, b1, b2, b3, &sKV.bf.v[paged_tc_swiz256(vr, c8)]);
          }
          const int t0 = dt * 2;
          const int t1 = dt * 2 + 1;
          ptx_mma_m16n8k16_bf16_c_v(
              accO[t0][0], accO[t0][1], accO[t0][2], accO[t0][3],
              p_frag[ks][0], p_frag[ks][1], p_frag[ks][2], p_frag[ks][3],
              b0, b1, accO[t0][0], accO[t0][1], accO[t0][2], accO[t0][3]);
          ptx_mma_m16n8k16_bf16_c_v(
              accO[t1][0], accO[t1][1], accO[t1][2], accO[t1][3],
              p_frag[ks][0], p_frag[ks][1], p_frag[ks][2], p_frag[ks][3],
              b2, b3, accO[t1][0], accO[t1][1], accO[t1][2], accO[t1][3]);
        }
      }
    }

    if constexpr (kIsInt8) {
      if (tile + 1 < num_tiles) {
        ptx_cp_wait<0>();
        __syncthreads();
        paged_tc_unpack_k_int8_smem(sKV.i8.kv_bf, sKV.i8.k_i8, tid);
        __syncthreads();
      }
    }
  }
)cuda"
R"cuda(
  // Output store: BF16 directly (splits == 1, optional fused gate) or FP32 partials + stats.
  const int hq = (static_cast<int>(blockIdx.y) * (num_q_heads / num_kv_heads)) +
      ((static_cast<int>(blockIdx.x) % ((num_q_heads / num_kv_heads) >> 2)) * 4) + warp;
  const int row0_abs = ((rows + BR_TOK - 1) / BR_TOK - 1 -
      (static_cast<int>(blockIdx.x) / ((num_q_heads / num_kv_heads) >> 2))) * BR_TOK + group_id;
  const int row1_abs = row0_abs + 8;
  float* stats = workspace + stats_offset;
  if (splits == 1) {
    const float inv_l0 = (l_row0 > 0.0f) ? (1.0f / l_row0) : 0.0f;
    const float inv_l1 = (l_row1 > 0.0f) ? (1.0f / l_row1) : 0.0f;
    if (row0_abs < rows) {
      nv_bfloat16* dst0 =
          out + (static_cast<i64_t>(row0_abs) * num_q_heads + hq) * D;
      if constexpr (HasGate) {
        const nv_bfloat16* g0 =
            gate + static_cast<i64_t>(row0_abs) * gate_row_stride +
            static_cast<i64_t>(hq) * D;
        #pragma unroll
        for (int t = 0; t < 32; ++t) {
          const int col = t * 8 + 2 * tid_in_grp;
          const __nv_bfloat162 gv = *reinterpret_cast<const __nv_bfloat162*>(&g0[col]);
          *reinterpret_cast<u32_t*>(&dst0[col]) =
              paged_tc_gate_pack_bf16x2(accO[t][0] * inv_l0, accO[t][1] * inv_l0, gv);
        }
      } else {
        #pragma unroll
        for (int t = 0; t < 32; ++t) {
          *reinterpret_cast<u32_t*>(&dst0[t * 8 + 2 * tid_in_grp]) =
              paged_tc_pack_bf16x2(accO[t][0] * inv_l0, accO[t][1] * inv_l0);
        }
      }
    }
    if (row1_abs < rows) {
      nv_bfloat16* dst1 =
          out + (static_cast<i64_t>(row1_abs) * num_q_heads + hq) * D;
      if constexpr (HasGate) {
        const nv_bfloat16* g1 =
            gate + static_cast<i64_t>(row1_abs) * gate_row_stride +
            static_cast<i64_t>(hq) * D;
        #pragma unroll
        for (int t = 0; t < 32; ++t) {
          const int col = t * 8 + 2 * tid_in_grp;
          const __nv_bfloat162 gv = *reinterpret_cast<const __nv_bfloat162*>(&g1[col]);
          *reinterpret_cast<u32_t*>(&dst1[col]) =
              paged_tc_gate_pack_bf16x2(accO[t][2] * inv_l1, accO[t][3] * inv_l1, gv);
        }
      } else {
        #pragma unroll
        for (int t = 0; t < 32; ++t) {
          *reinterpret_cast<u32_t*>(&dst1[t * 8 + 2 * tid_in_grp]) =
              paged_tc_pack_bf16x2(accO[t][2] * inv_l1, accO[t][3] * inv_l1);
        }
      }
    }
  } else {
    if (row0_abs < rows) {
      const i64_t slot0 =
          (static_cast<i64_t>(row0_abs) * num_q_heads + hq) * splits + split;
      if (tid_in_grp == 0) {
        stats[slot0 * 2 + 0] =
            (l_row0 > 0.0f) ? (m_row0 * kLn2) : paged_neg_inf();
        stats[slot0 * 2 + 1] = l_row0;
      }
      float* part0 = workspace + slot0 * D;
      #pragma unroll
      for (int t = 0; t < 32; ++t) {
        *reinterpret_cast<float2*>(&part0[t * 8 + 2 * tid_in_grp]) =
            make_float2(accO[t][0], accO[t][1]);
      }
    }
    if (row1_abs < rows) {
      const i64_t slot1 =
          (static_cast<i64_t>(row1_abs) * num_q_heads + hq) * splits + split;
      if (tid_in_grp == 0) {
        stats[slot1 * 2 + 0] =
            (l_row1 > 0.0f) ? (m_row1 * kLn2) : paged_neg_inf();
        stats[slot1 * 2 + 1] = l_row1;
      }
      float* part1 = workspace + slot1 * D;
      #pragma unroll
      for (int t = 0; t < 32; ++t) {
        *reinterpret_cast<float2*>(&part1[t * 8 + 2 * tid_in_grp]) =
            make_float2(accO[t][2], accO[t][3]);
      }
    }
  }
#else
  (void)Q; (void)k_pool_raw; (void)v_pool_raw; (void)k_scale; (void)v_scale;
  (void)block_table; (void)workspace; (void)out; (void)gate;
  (void)stats_offset; (void)gate_row_stride; (void)committed_tokens;
  (void)rows; (void)splits; (void)block_size; (void)num_q_heads;
  (void)num_kv_heads; (void)num_blocks; (void)scale_log2;
#endif
}
)cuda"
R"cuda(
// =============================================================================
// Kernel 9C: GQA-Grouped + cp.async-Overlapped FlashAttention-2 (D=128, sm_80+)
//   Br_fused = 128 fused (token, q_head_in_group) rows x Bc = 32 keys (8 warps
//   = 256 threads). For GQA=16 (Muse-Glimmer), 1 warp = 1 token x all 16 Q
//   heads (1 full MMA tile, zero intra-warp causal/SWA/tree divergence!),
//   1 CTA = 8 tokens x 16 Q heads = 128x KV reuse.
//   Both BF16 and INT8 V keep native [D=128, BC=32] swizzled SMEM layout
//   (`paged_tc_swiz32`) with async `cp.async` V prefetch overlapped with
//   `Q @ K^T` + online softmax, eliminating the double-transpose (`shfl_xor` +
//   `ldmatrix.trans`) and using direct non-transposed `ptx_ldmatrix_x4`.
//   32.0 KB static SMEM (`q_stage` overlays `sKV.{bf,i8}`) -> 2 CTAs/SM (512
//   threads/SM, 128 regs/thread, zero spills).
// =============================================================================
__device__ __forceinline__ void paged_tc_d128_load_k_bf16_async(
    nv_bfloat16* sK,
    const uint4* __restrict__ k_pool_u4,
    const i32_t* __restrict__ block_table,
    i32_t lb0,
    i32_t blk_end,
    i32_t split_tok_end,
    i32_t hkv,
    i32_t num_kv_heads,
    i32_t block_size,
    i32_t num_blocks,
    i32_t tid) {
  const i32_t r = tid & 31;
  const i32_t c8_base = tid >> 5;
  const i32_t k_start = lb0 * block_size;
  const i32_t lb = (block_size == 32) ? lb0 : (lb0 + (r >> 4));
  const i32_t t_in_blk = (block_size == 32) ? r : (r & 15);
  if (k_start + 32 <= split_tok_end) {
    const i32_t pb = __ldg(&block_table[lb]);
    if (paged_valid_blk(pb, num_blocks)) {
      const i64_t bh = static_cast<i64_t>(pb) * num_kv_heads + hkv;
      const uint4* base = k_pool_u4 + (bh * 16LL + c8_base) * block_size + t_in_blk;
      const i64_t step = 8LL * block_size;
      #pragma unroll
      for (int i = 0; i < 2; ++i) {
        ptx_cp_async16_cg(&sK[paged_tc_swiz128(r, c8_base + i * 8)], base);
        base += step;
      }
    } else {
      #pragma unroll
      for (int i = 0; i < 2; ++i) {
        ptx_cp_async16_cg_zfill(&sK[paged_tc_swiz128(r, c8_base + i * 8)], k_pool_u4, false);
      }
    }
  } else {
    const bool blk_ok = (lb < blk_end);
    const i32_t pb = blk_ok ? __ldg(&block_table[lb]) : -1;
    const bool tok_ok = blk_ok && (k_start + r < split_tok_end) && paged_valid_blk(pb, num_blocks);
    const i64_t bh = tok_ok ? (static_cast<i64_t>(pb) * num_kv_heads + hkv) : 0LL;
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int c8 = c8_base + i * 8;
      const void* gptr = tok_ok
          ? static_cast<const void*>(&k_pool_u4[(bh * 16LL + c8) * block_size + t_in_blk])
          : static_cast<const void*>(k_pool_u4);
      ptx_cp_async16_cg_zfill(&sK[paged_tc_swiz128(r, c8)], gptr, tok_ok);
    }
  }
  ptx_cp_commit();
}

__device__ __forceinline__ void paged_tc_d128_load_v_bf16_async(
    nv_bfloat16* sV,
    const uint4* __restrict__ v_pool_u4,
    const i32_t* __restrict__ block_table,
    i32_t lb0,
    i32_t blk_end,
    i32_t split_tok_end,
    i32_t hkv,
    i32_t num_kv_heads,
    i32_t block_size,
    i32_t num_blocks,
    i32_t tid) {
  const i32_t vc = tid & 3;
  const i32_t d_base = tid >> 2;
  const i32_t k_start = lb0 * block_size;
  const bool chunk_ok = (k_start + vc * 8 < split_tok_end);

  if (block_size == 32) {
    const bool blk_ok = (lb0 < blk_end) && chunk_ok;
    const i32_t pb0 = blk_ok ? __ldg(&block_table[lb0]) : -1;
    const bool ok = blk_ok && paged_valid_blk(pb0, num_blocks);
    const i64_t bh0 = ok ? (static_cast<i64_t>(pb0) * num_kv_heads + hkv) : 0LL;
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int d = d_base + i * 64;
      const void* gptr = ok
          ? static_cast<const void*>(&v_pool_u4[(bh0 * 128LL + d) * 4LL + vc])
          : static_cast<const void*>(v_pool_u4);
      ptx_cp_async16_cg_zfill(&sV[paged_tc_swiz32(d, vc)], gptr, ok);
    }
  } else {
    const i32_t lb = lb0 + (vc >> 1);
    const i32_t vc_blk = vc & 1;
    const bool blk_ok = (lb < blk_end) && chunk_ok;
    const i32_t pb = blk_ok ? __ldg(&block_table[lb]) : -1;
    const bool ok = blk_ok && paged_valid_blk(pb, num_blocks);
    const i64_t bh = ok ? (static_cast<i64_t>(pb) * num_kv_heads + hkv) : 0LL;
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int d = d_base + i * 64;
      const void* gptr = ok
          ? static_cast<const void*>(&v_pool_u4[(bh * 128LL + d) * 2LL + vc_blk])
          : static_cast<const void*>(v_pool_u4);
      ptx_cp_async16_cg_zfill(&sV[paged_tc_swiz32(d, vc)], gptr, ok);
    }
  }
  ptx_cp_commit();
}

__device__ __forceinline__ void paged_tc_d128_zero_v_bf16_tail(
    nv_bfloat16* sV,
    i32_t k_start,
    i32_t split_tok_end,
    i32_t tid) {
  const i32_t rem = split_tok_end - k_start;
  if (rem > 0 && rem < 32) {
    const i32_t valid_in_chunk = rem & 7;
    if (valid_in_chunk != 0) {
      const i32_t part_vc = rem >> 3;
      if (tid < 128) {
        u16_t* row_chunk =
            reinterpret_cast<u16_t*>(&sV[paged_tc_swiz32(tid, part_vc)]);
        #pragma unroll
        for (int j = 1; j < 8; ++j) {
          if (j >= valid_in_chunk) {
            row_chunk[j] = 0u;
          }
        }
      }
      __syncthreads();
    }
  }
}

template <int CacheMode>
__device__ __forceinline__ void paged_tc_d128_prefetch_k_int8_async(
    i8_t* sK_i8,
    const uint4* __restrict__ k_pool_u4,
    const i32_t* __restrict__ block_table,
    i32_t lb0,
    i32_t blk_end,
    i32_t split_tok_end,
    i32_t hkv,
    i32_t num_kv_heads,
    i32_t block_size,
    i32_t num_blocks,
    i32_t tid) {
  uint4* dst_u4 = reinterpret_cast<uint4*>(sK_i8);
  const i32_t k_start = lb0 * block_size;
  if constexpr (CacheMode == 1) {
    // INT8 vLLM: K [nb, Hkv, 8, bs, 16]
    const int r = tid & 31;
    const int c16 = tid >> 5;
    const i32_t lb = (block_size == 32) ? lb0 : (lb0 + (r >> 4));
    const i32_t t_in_blk = (block_size == 32) ? r : (r & 15);
    const bool blk_ok = (lb < blk_end);
    const i32_t pb = blk_ok ? __ldg(&block_table[lb]) : -1;
    const bool tok_ok = blk_ok && (k_start + r < split_tok_end) && paged_valid_blk(pb, num_blocks);
    const i64_t bh = tok_ok ? (static_cast<i64_t>(pb) * num_kv_heads + hkv) : 0LL;
    const void* gptr = tok_ok
        ? static_cast<const void*>(&k_pool_u4[(bh * 8LL + c16) * block_size + t_in_blk])
        : static_cast<const void*>(k_pool_u4);
    ptx_cp_async16_cg_zfill(&dst_u4[r * 8 + c16], gptr, tok_ok);
  } else {
    // INT8 KTM: K [nb, Hkv, bs, 128]
    const int c16 = tid & 7;
    const int r = tid >> 3;
    const i32_t lb = (block_size == 32) ? lb0 : (lb0 + (r >> 4));
    const i32_t t_in_blk = (block_size == 32) ? r : (r & 15);
    const bool blk_ok = (lb < blk_end);
    const i32_t pb = blk_ok ? __ldg(&block_table[lb]) : -1;
    const bool tok_ok = blk_ok && (k_start + r < split_tok_end) && paged_valid_blk(pb, num_blocks);
    const i64_t bh = tok_ok ? (static_cast<i64_t>(pb) * num_kv_heads + hkv) : 0LL;
    const void* gptr = tok_ok
        ? static_cast<const void*>(&k_pool_u4[(bh * block_size + t_in_blk) * 8LL + c16])
        : static_cast<const void*>(k_pool_u4);
    ptx_cp_async16_cg_zfill(&dst_u4[r * 8 + c16], gptr, tok_ok);
  }
  ptx_cp_commit();
}

__device__ __forceinline__ void paged_tc_d128_unpack_k_int8_smem(
    nv_bfloat16* sK_bf,
    const i8_t* sK_i8,
    i32_t tid) {
  const uint4* src_u4 = reinterpret_cast<const uint4*>(sK_i8);
  const int c16 = tid & 7;
  const int r = tid >> 3;
  const uint4 raw = src_u4[r * 8 + c16];
  uint4 bf_lo, bf_hi;
  paged_i8x16_to_bf16x16(raw, bf_lo, bf_hi);
  *reinterpret_cast<uint4*>(&sK_bf[paged_tc_swiz128(r, c16 * 2)]) = bf_lo;
  *reinterpret_cast<uint4*>(&sK_bf[paged_tc_swiz128(r, c16 * 2 + 1)]) = bf_hi;
}

__device__ __forceinline__ void paged_tc_d128_prefetch_v_int8_async(
    i8_t* sV_i8,
    const uint4* __restrict__ v_pool_u4,
    const i32_t* __restrict__ block_table,
    i32_t lb0,
    i32_t blk_end,
    i32_t hkv,
    i32_t num_kv_heads,
    i32_t block_size,
    i32_t num_blocks,
    i32_t tid) {
  uint4* dst_u4 = reinterpret_cast<uint4*>(sV_i8);
  const i32_t vc16 = tid & 1;
  const i32_t d = tid >> 1;
  uint4* dst = &dst_u4[d * 2 + vc16];

  if (block_size == 32) {
    const bool blk_ok = (lb0 < blk_end);
    const i32_t pb0 = blk_ok ? __ldg(&block_table[lb0]) : -1;
    const bool ok = blk_ok && paged_valid_blk(pb0, num_blocks);
    const i64_t bh0 = ok ? (static_cast<i64_t>(pb0) * num_kv_heads + hkv) : 0LL;
    const void* gptr = ok
        ? static_cast<const void*>(&v_pool_u4[(bh0 * 128LL + d) * 2LL + vc16])
        : static_cast<const void*>(v_pool_u4);
    ptx_cp_async16_cg_zfill(dst, gptr, ok);
  } else {
    const i32_t lb = lb0 + vc16;
    const bool blk_ok = (lb < blk_end);
    const i32_t pb = blk_ok ? __ldg(&block_table[lb]) : -1;
    const bool ok = blk_ok && paged_valid_blk(pb, num_blocks);
    const i64_t bh = ok ? (static_cast<i64_t>(pb) * num_kv_heads + hkv) : 0LL;
    const void* gptr = ok
        ? static_cast<const void*>(&v_pool_u4[bh * 128LL + d])
        : static_cast<const void*>(v_pool_u4);
    ptx_cp_async16_cg_zfill(dst, gptr, ok);
  }
  ptx_cp_commit();
}

__device__ __forceinline__ u32_t paged_tc_mask_i8_word(u32_t w, i32_t rem_b) {
  if (rem_b <= 0) return 0u;
  if (rem_b >= 4) return w;
  return w & ((1u << (rem_b * 8)) - 1u);
}

__device__ __forceinline__ void paged_tc_d128_unpack_v_int8_smem(
    nv_bfloat16* sV_bf,
    const i8_t* sV_i8,
    i32_t k_start,
    i32_t split_tok_end,
    i32_t tid) {
  const uint4* src_u4 = reinterpret_cast<const uint4*>(sV_i8);
  const i32_t vc16 = tid & 1;
  const i32_t d = tid >> 1;
  uint4 raw = src_u4[d * 2 + vc16];
  if (k_start + 32 > split_tok_end) {
    const i32_t valid_bytes = split_tok_end - (k_start + vc16 * 16);
    if (valid_bytes <= 0) {
      raw = make_uint4(0u, 0u, 0u, 0u);
    } else if (valid_bytes < 16) {
      raw.x = paged_tc_mask_i8_word(raw.x, valid_bytes);
      raw.y = paged_tc_mask_i8_word(raw.y, valid_bytes - 4);
      raw.z = paged_tc_mask_i8_word(raw.z, valid_bytes - 8);
      raw.w = paged_tc_mask_i8_word(raw.w, valid_bytes - 12);
    }
  }
  uint4 bf_lo, bf_hi;
  paged_i8x16_to_bf16x16(raw, bf_lo, bf_hi);
  *reinterpret_cast<uint4*>(&sV_bf[paged_tc_swiz32(d, vc16 * 2)]) = bf_lo;
  *reinterpret_cast<uint4*>(&sV_bf[paged_tc_swiz32(d, vc16 * 2 + 1)]) = bf_hi;
}

__device__ __forceinline__ bool paged_tc_tree_col_visible(
    i32_t k_pos,
    i32_t anchor,
    i32_t split_tok_end,
    u32_t anc_mask,
    i32_t depth,
    i32_t row_lo,
    i32_t sliding_window,
    const u32_t* s_tree_depth) {
  if (k_pos < anchor) {
    return (k_pos >= row_lo) && (k_pos < split_tok_end);
  }
  if (k_pos < split_tok_end) {
    const i32_t k_node = k_pos - anchor;
    bool ok = (k_node < 32) && (((anc_mask >> k_node) & 1u) != 0u);
    if (ok && sliding_window > 0 && depth >= sliding_window) {
      ok = (anchor + static_cast<i32_t>(s_tree_depth[k_node])) >= row_lo;
    }
    return ok;
  }
  return false;
}
)cuda"
R"cuda(
template <int CacheMode, bool HasGate, bool HasTree>
__global__ __launch_bounds__(256, 2) void mlx_paged_prefill_tc_d128_gqa16_cuda(
    const nv_bfloat16* __restrict__ Q,
    const void* __restrict__ k_pool_raw,
    const void* __restrict__ v_pool_raw,
    const float* __restrict__ k_scale,
    const float* __restrict__ v_scale,
    const i32_t* __restrict__ block_table,
    float* __restrict__ workspace,
    nv_bfloat16* __restrict__ out,
    const nv_bfloat16* __restrict__ gate,
    const u32_t* __restrict__ tree_rows,
    i64_t stats_offset,
    i64_t gate_row_stride,
    i32_t committed_tokens,
    i32_t rows,
    i32_t splits,
    i32_t block_size,
    i32_t num_q_heads,
    i32_t num_kv_heads,
    i32_t sliding_window,
    i32_t num_blocks,
    float scale_log2) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
  constexpr int BR_FUSED = 128;
  constexpr int BC = 32;
  constexpr int D = 128;
  constexpr bool kIsInt8 = (CacheMode == 1 || CacheMode == 2);
  constexpr float kLn2 = 0.6931471805599453f;

  const int group = num_q_heads / num_kv_heads;
  const int num_fused = rows * group;
  const int num_q_tiles = (num_fused + BR_FUSED - 1) / BR_FUSED;
  const int q_tile = num_q_tiles - 1 - static_cast<int>(blockIdx.x);
  const int hkv = static_cast<int>(blockIdx.y);
  const int split = static_cast<int>(blockIdx.z);

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int group_id = lane >> 2;
  const int tid_in_grp = lane & 3;

  const int fused_base = q_tile * BR_FUSED;
  const int f0 = fused_base + warp * 16 + group_id;
  const int f1 = f0 + 8;
  const bool valid_f0 = (f0 < num_fused);
  const bool valid_f1 = (f1 < num_fused);
  const int row0 = valid_f0 ? (f0 / group) : 0;
  const int hq0 = valid_f0 ? (hkv * group + (f0 % group)) : 0;
  const int row1 = valid_f1 ? (f1 / group) : 0;
  const int hq1 = valid_f1 ? (hkv * group + (f1 % group)) : 0;

  __shared__ u32_t s_tree_depth[32];
  if constexpr (HasTree) {
    if (tid < rows && tid < 32) {
      s_tree_depth[tid] = __ldg(&tree_rows[tid * 2 + 1]);
    }
    __syncthreads();
  }

  const i32_t tile_first_row = fused_base / group;
  const i32_t tile_last_fused =
      ((fused_base + BR_FUSED - 1) < (num_fused - 1)) ? (fused_base + BR_FUSED - 1) : (num_fused - 1);
  const i32_t tile_last_row = tile_last_fused / group;
  const i32_t tile_visible_tokens = HasTree
      ? (committed_tokens + rows)
      : (committed_tokens + tile_last_row + 1);

  i32_t tile_min_k = 0;
  if (sliding_window > 0) {
    if constexpr (HasTree) {
      i32_t min_d = static_cast<i32_t>(s_tree_depth[tile_first_row]);
      for (i32_t r = tile_first_row + 1; r <= tile_last_row; ++r) {
        const i32_t dr = static_cast<i32_t>(s_tree_depth[r]);
        if (dr < min_d) {
          min_d = dr;
        }
      }
      const i32_t min_q_end = committed_tokens + min_d + 1;
      tile_min_k = (min_q_end > sliding_window) ? (min_q_end - sliding_window) : 0;
      if (tile_min_k > committed_tokens) {
        tile_min_k = committed_tokens;
      }
    } else {
      const i32_t first_q_end = committed_tokens + tile_first_row + 1;
      tile_min_k = (first_q_end > sliding_window) ? (first_q_end - sliding_window) : 0;
    }
  }

  const i32_t tile_first_block = tile_min_k / block_size;
  const i32_t tile_blocks = (tile_visible_tokens + block_size - 1) / block_size;
  const i32_t active_blocks =
      (tile_blocks > tile_first_block) ? (tile_blocks - tile_first_block) : 0;
  const i32_t blocks_per_tile = (block_size == 32) ? 1 : 2;
  const i32_t tile_pages = (active_blocks + blocks_per_tile - 1) / blocks_per_tile;
  const i32_t pages_per_split =
      (tile_pages > 0) ? ((tile_pages + splits - 1) / splits) : 0;
  const i32_t blk_begin = tile_first_block + split * pages_per_split * blocks_per_tile;
  const i32_t blk_end =
      (active_blocks > 0 && blk_begin + pages_per_split * blocks_per_tile < tile_blocks)
          ? (blk_begin + pages_per_split * blocks_per_tile)
          : tile_blocks;

  float* stats = workspace + stats_offset;

  // CTA-uniform early exit when this split has no blocks for this Q tile.
  if (blk_begin >= blk_end) {
    if (splits == 1) {
      if (valid_f0) {
        nv_bfloat16* dst0 = out + (static_cast<i64_t>(row0) * num_q_heads + hq0) * D;
        #pragma unroll
        for (int t = 0; t < 16; ++t) {
          *reinterpret_cast<u32_t*>(&dst0[t * 8 + 2 * tid_in_grp]) = 0u;
        }
      }
      if (valid_f1) {
        nv_bfloat16* dst1 = out + (static_cast<i64_t>(row1) * num_q_heads + hq1) * D;
        #pragma unroll
        for (int t = 0; t < 16; ++t) {
          *reinterpret_cast<u32_t*>(&dst1[t * 8 + 2 * tid_in_grp]) = 0u;
        }
      }
    } else {
      if (valid_f0) {
        const i64_t slot0 =
            (static_cast<i64_t>(row0) * num_q_heads + hq0) * splits + split;
        if (tid_in_grp == 0) {
          stats[slot0 * 2 + 0] = paged_neg_inf();
          stats[slot0 * 2 + 1] = 0.0f;
        }
        float* part0 = workspace + slot0 * D;
        #pragma unroll
        for (int t = 0; t < 16; ++t) {
          *reinterpret_cast<float2*>(&part0[t * 8 + 2 * tid_in_grp]) =
              make_float2(0.0f, 0.0f);
        }
      }
      if (valid_f1) {
        const i64_t slot1 =
            (static_cast<i64_t>(row1) * num_q_heads + hq1) * splits + split;
        if (tid_in_grp == 0) {
          stats[slot1 * 2 + 0] = paged_neg_inf();
          stats[slot1 * 2 + 1] = 0.0f;
        }
        float* part1 = workspace + slot1 * D;
        #pragma unroll
        for (int t = 0; t < 16; ++t) {
          *reinterpret_cast<float2*>(&part1[t * 8 + 2 * tid_in_grp]) =
              make_float2(0.0f, 0.0f);
        }
      }
    }
    return;
  }

  // Exactly 32.000 KB static SMEM (q_stage [128, 128] overlays sKV.{bf, i8}
  // [16 KB]) -> 2 CTAs/SM (512 threads/SM, 128 regs/thread, zero spills).
  union SharedMemD128 {
    alignas(128) nv_bfloat16 q_stage[BR_FUSED * D];
    struct {
      alignas(128) nv_bfloat16 k[BC * D];
      alignas(128) nv_bfloat16 v[D * BC];
    } bf;
    struct {
      alignas(128) nv_bfloat16 kv_bf[BC * D];
      alignas(128) i8_t k_i8[BC * D];
      alignas(128) i8_t v_i8[D * BC];
    } i8;
  };
  __shared__ SharedMemD128 sKV;

  // Stage all 128 fused Q rows [128, 128] into sKV.q_stage, then load into registers.
  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int idx = tid + i * 256;
    const int r = idx >> 4;
    const int c8 = idx & 15;
    const int f = fused_base + r;
    const bool ok = (f < num_fused);
    const int gr = ok ? (f / group) : 0;
    const int gh = ok ? (hkv * group + (f % group)) : 0;
    const nv_bfloat16* row_ptr =
        ok ? (Q + (static_cast<i64_t>(gr) * num_q_heads + gh) * D) : Q;
    ptx_cp_async16_cg_zfill(&sKV.q_stage[paged_tc_swiz128(r, c8)], row_ptr + c8 * 8, ok);
  }
  ptx_cp_commit();
  ptx_cp_wait<0>();
  __syncthreads();

  u32_t q_frag[8][4];
  {
    const int q_ld_r = warp * 16 + (lane & 15);
    const int q_ld_c8_base = (lane >> 4) & 1;
    #pragma unroll
    for (int kt = 0; kt < 8; ++kt) {
      ptx_ldmatrix_x4(
          q_frag[kt][0], q_frag[kt][1], q_frag[kt][2], q_frag[kt][3],
          &sKV.q_stage[paged_tc_swiz128(q_ld_r, q_ld_c8_base + kt * 2)]);
    }
  }
  __syncthreads();
)cuda"
R"cuda(
  const uint4* k_pool_u4 = reinterpret_cast<const uint4*>(k_pool_raw);
  const uint4* v_pool_u4 = reinterpret_cast<const uint4*>(v_pool_raw);
  const i32_t split_tok_end = ((blk_end * block_size) < tile_visible_tokens)
      ? (blk_end * block_size)
      : tile_visible_tokens;
  const i32_t num_tiles =
      ((blk_end - blk_begin) + blocks_per_tile - 1) / blocks_per_tile;

  const int warp_first_fused = fused_base + warp * 16;
  const bool warp_has_rows = (warp_first_fused < num_fused);
  const int warp_last_fused =
      ((warp_first_fused + 15) < (num_fused - 1)) ? (warp_first_fused + 15) : (num_fused - 1);
  const int warp_first_row = warp_has_rows ? (warp_first_fused / group) : 0;
  const int warp_last_row = warp_has_rows ? (warp_last_fused / group) : 0;

  u32_t anc0 = 0u, anc1 = 0u;
  i32_t dep0 = 0, dep1 = 0;
  i32_t lim0 = 0, lim1 = 0;
  i32_t lo0 = 0, lo1 = 0;
  i32_t warp_min_lim = 0;
  i32_t warp_min_lo = 0;
  i32_t warp_max_lo = 0;

  if constexpr (HasTree) {
    if (valid_f0) {
      anc0 = __ldg(&tree_rows[row0 * 2]);
      dep0 = static_cast<i32_t>(s_tree_depth[row0]);
      const i32_t q_end0 = committed_tokens + dep0 + 1;
      lo0 = (sliding_window > 0 && q_end0 > sliding_window) ? (q_end0 - sliding_window) : 0;
    }
    if (valid_f1) {
      anc1 = __ldg(&tree_rows[row1 * 2]);
      dep1 = static_cast<i32_t>(s_tree_depth[row1]);
      const i32_t q_end1 = committed_tokens + dep1 + 1;
      lo1 = (sliding_window > 0 && q_end1 > sliding_window) ? (q_end1 - sliding_window) : 0;
    }
    if (warp_has_rows && sliding_window > 0) {
      i32_t d_min = static_cast<i32_t>(s_tree_depth[warp_first_row]);
      i32_t d_max = d_min;
      for (i32_t r = warp_first_row + 1; r <= warp_last_row; ++r) {
        const i32_t dr = static_cast<i32_t>(s_tree_depth[r]);
        if (dr < d_min) d_min = dr;
        if (dr > d_max) d_max = dr;
      }
      const i32_t qe_min = committed_tokens + d_min + 1;
      const i32_t qe_max = committed_tokens + d_max + 1;
      warp_min_lo = (qe_min > sliding_window) ? (qe_min - sliding_window) : 0;
      warp_max_lo = (qe_max > sliding_window) ? (qe_max - sliding_window) : 0;
      if (warp_min_lo > committed_tokens) {
        warp_min_lo = committed_tokens;
      }
    }
  } else {
    if (valid_f0) {
      const i32_t ce0 = committed_tokens + row0 + 1;
      lim0 = (ce0 < split_tok_end) ? ce0 : split_tok_end;
      lo0 = (sliding_window > 0 && ce0 > sliding_window) ? (ce0 - sliding_window) : 0;
    }
    if (valid_f1) {
      const i32_t ce1 = committed_tokens + row1 + 1;
      lim1 = (ce1 < split_tok_end) ? ce1 : split_tok_end;
      lo1 = (sliding_window > 0 && ce1 > sliding_window) ? (ce1 - sliding_window) : 0;
    }
    if (warp_has_rows) {
      const i32_t w_first_ce = committed_tokens + warp_first_row + 1;
      const i32_t w_last_ce = committed_tokens + warp_last_row + 1;
      warp_min_lim = (w_first_ce < split_tok_end) ? w_first_ce : split_tok_end;
      if (sliding_window > 0) {
        warp_min_lo = (w_first_ce > sliding_window) ? (w_first_ce - sliding_window) : 0;
        warp_max_lo = (w_last_ce > sliding_window) ? (w_last_ce - sliding_window) : 0;
      }
    }
  }

  if constexpr (!kIsInt8) {
    paged_tc_d128_load_k_bf16_async(
        sKV.bf.k, k_pool_u4, block_table, blk_begin, blk_end, split_tok_end, hkv,
        num_kv_heads, block_size, num_blocks, tid);
  } else {
    paged_tc_d128_prefetch_k_int8_async<CacheMode>(
        sKV.i8.k_i8, k_pool_u4, block_table, blk_begin, blk_end, split_tok_end, hkv,
        num_kv_heads, block_size, num_blocks, tid);
    ptx_cp_wait<0>();
    __syncthreads();
    paged_tc_d128_unpack_k_int8_smem(sKV.i8.kv_bf, sKV.i8.k_i8, tid);
    __syncthreads();
  }

  float accO[16][4];
  #pragma unroll
  for (int t = 0; t < 16; ++t) {
    accO[t][0] = 0.0f;
    accO[t][1] = 0.0f;
    accO[t][2] = 0.0f;
    accO[t][3] = 0.0f;
  }
  float m_row0 = paged_neg_inf();
  float m_row1 = paged_neg_inf();
  float l_row0 = 0.0f;
  float l_row1 = 0.0f;

  for (i32_t tile = 0; tile < num_tiles; ++tile) {
    const i32_t lb0 = blk_begin + tile * blocks_per_tile;
    const i32_t k_start = lb0 * block_size;
    const bool warp_tile_active = HasTree
        ? (warp_has_rows && (k_start < split_tok_end) && (k_start + BC > warp_min_lo))
        : (warp_has_rows && (k_start < committed_tokens + warp_last_row + 1) &&
           (k_start + BC > warp_min_lo));

    if constexpr (!kIsInt8) {
      ptx_cp_wait<0>();
      __syncthreads();
      paged_tc_d128_load_v_bf16_async(
          sKV.bf.v, v_pool_u4, block_table, lb0, blk_end, split_tok_end, hkv,
          num_kv_heads, block_size, num_blocks, tid);
    } else {
      paged_tc_d128_prefetch_v_int8_async(
          sKV.i8.v_i8, v_pool_u4, block_table, lb0, blk_end, hkv,
          num_kv_heads, block_size, num_blocks, tid);
    }

    u32_t p_frag[2][4];
    if (warp_tile_active) {
      float ks_lane = 0.0f;
      float vs_lane = 0.0f;
      if constexpr (kIsInt8) {
        const i32_t sc_lb = (block_size == 32) ? lb0 : (lb0 + (lane >> 4));
        const i32_t sc_off = (block_size == 32) ? lane : (lane & 15);
        if (sc_lb < blk_end && (k_start + lane) < split_tok_end) {
          const i32_t sc_pb = __ldg(&block_table[sc_lb]);
          if (paged_valid_blk(sc_pb, num_blocks)) {
            const i64_t sc_idx =
                (static_cast<i64_t>(sc_pb) * num_kv_heads + hkv) * block_size + sc_off;
            ks_lane = __ldg(&k_scale[sc_idx]);
            vs_lane = __ldg(&v_scale[sc_idx]);
          }
        }
      }

      float s_acc[4][4] = {};
      {
        const int k_ld_r0 = ((lane >> 4) * 8) + (lane & 7);
        const int k_ld_c8_base = (lane >> 3) & 1;
        const nv_bfloat16* sK_ptr = kIsInt8 ? sKV.i8.kv_bf : sKV.bf.k;
        #pragma unroll
        for (int kt = 0; kt < 8; ++kt) {
          const int c8 = k_ld_c8_base + kt * 2;
          u32_t b0, b1, b2, b3;
          ptx_ldmatrix_x4(b0, b1, b2, b3, &sK_ptr[paged_tc_swiz128(k_ld_r0, c8)]);
          ptx_mma_m16n8k16_bf16_c_v(
              s_acc[0][0], s_acc[0][1], s_acc[0][2], s_acc[0][3],
              q_frag[kt][0], q_frag[kt][1], q_frag[kt][2], q_frag[kt][3],
              b0, b1, s_acc[0][0], s_acc[0][1], s_acc[0][2], s_acc[0][3]);
          ptx_mma_m16n8k16_bf16_c_v(
              s_acc[1][0], s_acc[1][1], s_acc[1][2], s_acc[1][3],
              q_frag[kt][0], q_frag[kt][1], q_frag[kt][2], q_frag[kt][3],
              b2, b3, s_acc[1][0], s_acc[1][1], s_acc[1][2], s_acc[1][3]);
          ptx_ldmatrix_x4(b0, b1, b2, b3, &sK_ptr[paged_tc_swiz128(k_ld_r0 + 16, c8)]);
          ptx_mma_m16n8k16_bf16_c_v(
              s_acc[2][0], s_acc[2][1], s_acc[2][2], s_acc[2][3],
              q_frag[kt][0], q_frag[kt][1], q_frag[kt][2], q_frag[kt][3],
              b0, b1, s_acc[2][0], s_acc[2][1], s_acc[2][2], s_acc[2][3]);
          ptx_mma_m16n8k16_bf16_c_v(
              s_acc[3][0], s_acc[3][1], s_acc[3][2], s_acc[3][3],
              q_frag[kt][0], q_frag[kt][1], q_frag[kt][2], q_frag[kt][3],
              b2, b3, s_acc[3][0], s_acc[3][1], s_acc[3][2], s_acc[3][3]);
        }
      }

      float local_max0 = paged_neg_inf();
      float local_max1 = paged_neg_inf();
      const bool full_unmasked = HasTree
          ? ((k_start >= warp_max_lo) && (k_start + BC <= committed_tokens) &&
             (k_start + BC <= split_tok_end))
          : ((k_start >= warp_max_lo) && (k_start + BC <= warp_min_lim));
)cuda"
R"cuda(
      if (full_unmasked) {
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
          if constexpr (kIsInt8) {
            const int col0 = nt * 8 + 2 * tid_in_grp;
            const float ks0 = __shfl_sync(0xffffffffu, ks_lane, col0);
            const float ks1 = __shfl_sync(0xffffffffu, ks_lane, col0 + 1);
            s_acc[nt][0] = (s_acc[nt][0] * ks0) * scale_log2;
            s_acc[nt][1] = (s_acc[nt][1] * ks1) * scale_log2;
            s_acc[nt][2] = (s_acc[nt][2] * ks0) * scale_log2;
            s_acc[nt][3] = (s_acc[nt][3] * ks1) * scale_log2;
          } else {
            s_acc[nt][0] *= scale_log2;
            s_acc[nt][1] *= scale_log2;
            s_acc[nt][2] *= scale_log2;
            s_acc[nt][3] *= scale_log2;
          }
          local_max0 = fmaxf(local_max0, fmaxf(s_acc[nt][0], s_acc[nt][1]));
          local_max1 = fmaxf(local_max1, fmaxf(s_acc[nt][2], s_acc[nt][3]));
        }
      } else {
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
          const int col0 = nt * 8 + 2 * tid_in_grp;
          const int c0 = k_start + col0;
          const int c1 = c0 + 1;
          bool ok00, ok01, ok10, ok11;
          if constexpr (HasTree) {
            ok00 = valid_f0 && paged_tc_tree_col_visible(
                c0, committed_tokens, split_tok_end, anc0, dep0, lo0, sliding_window, s_tree_depth);
            ok01 = valid_f0 && paged_tc_tree_col_visible(
                c1, committed_tokens, split_tok_end, anc0, dep0, lo0, sliding_window, s_tree_depth);
            ok10 = valid_f1 && paged_tc_tree_col_visible(
                c0, committed_tokens, split_tok_end, anc1, dep1, lo1, sliding_window, s_tree_depth);
            ok11 = valid_f1 && paged_tc_tree_col_visible(
                c1, committed_tokens, split_tok_end, anc1, dep1, lo1, sliding_window, s_tree_depth);
          } else {
            ok00 = (c0 >= lo0) && (c0 < lim0);
            ok01 = (c1 >= lo0) && (c1 < lim0);
            ok10 = (c0 >= lo1) && (c0 < lim1);
            ok11 = (c1 >= lo1) && (c1 < lim1);
          }
          if constexpr (kIsInt8) {
            const float ks0 = __shfl_sync(0xffffffffu, ks_lane, col0);
            const float ks1 = __shfl_sync(0xffffffffu, ks_lane, col0 + 1);
            s_acc[nt][0] = ok00 ? ((s_acc[nt][0] * ks0) * scale_log2) : paged_neg_inf();
            s_acc[nt][1] = ok01 ? ((s_acc[nt][1] * ks1) * scale_log2) : paged_neg_inf();
            s_acc[nt][2] = ok10 ? ((s_acc[nt][2] * ks0) * scale_log2) : paged_neg_inf();
            s_acc[nt][3] = ok11 ? ((s_acc[nt][3] * ks1) * scale_log2) : paged_neg_inf();
          } else {
            s_acc[nt][0] = ok00 ? (s_acc[nt][0] * scale_log2) : paged_neg_inf();
            s_acc[nt][1] = ok01 ? (s_acc[nt][1] * scale_log2) : paged_neg_inf();
            s_acc[nt][2] = ok10 ? (s_acc[nt][2] * scale_log2) : paged_neg_inf();
            s_acc[nt][3] = ok11 ? (s_acc[nt][3] * scale_log2) : paged_neg_inf();
          }
          local_max0 = fmaxf(local_max0, fmaxf(s_acc[nt][0], s_acc[nt][1]));
          local_max1 = fmaxf(local_max1, fmaxf(s_acc[nt][2], s_acc[nt][3]));
        }
      }
      local_max0 = fmaxf(local_max0, __shfl_xor_sync(0xffffffffu, local_max0, 1));
      local_max0 = fmaxf(local_max0, __shfl_xor_sync(0xffffffffu, local_max0, 2));
      local_max1 = fmaxf(local_max1, __shfl_xor_sync(0xffffffffu, local_max1, 1));
      local_max1 = fmaxf(local_max1, __shfl_xor_sync(0xffffffffu, local_max1, 2));

      const bool any0 = (local_max0 != paged_neg_inf());
      const bool any1 = (local_max1 != paged_neg_inf());
      const float new_m0 = any0
          ? ((m_row0 == paged_neg_inf()) ? local_max0 : fmaxf(m_row0, local_max0))
          : m_row0;
      const float new_m1 = any1
          ? ((m_row1 == paged_neg_inf()) ? local_max1 : fmaxf(m_row1, local_max1))
          : m_row1;
      const float alpha0 =
          (any0 && m_row0 != paged_neg_inf()) ? ptx_ex2_approx_ftz(m_row0 - new_m0) : 1.0f;
      const float alpha1 =
          (any1 && m_row1 != paged_neg_inf()) ? ptx_ex2_approx_ftz(m_row1 - new_m1) : 1.0f;

      float local_sum0 = 0.0f;
      float local_sum1 = 0.0f;
      #pragma unroll
      for (int ks = 0; ks < 2; ++ks) {
        const int nt0 = ks * 2;
        const int nt1 = ks * 2 + 1;
        float p00, p01, p10, p11, p02, p03, p12, p13;
        if (full_unmasked) {
          p00 = ptx_ex2_approx_ftz(s_acc[nt0][0] - new_m0);
          p01 = ptx_ex2_approx_ftz(s_acc[nt0][1] - new_m0);
          p10 = ptx_ex2_approx_ftz(s_acc[nt0][2] - new_m1);
          p11 = ptx_ex2_approx_ftz(s_acc[nt0][3] - new_m1);
          p02 = ptx_ex2_approx_ftz(s_acc[nt1][0] - new_m0);
          p03 = ptx_ex2_approx_ftz(s_acc[nt1][1] - new_m0);
          p12 = ptx_ex2_approx_ftz(s_acc[nt1][2] - new_m1);
          p13 = ptx_ex2_approx_ftz(s_acc[nt1][3] - new_m1);
        } else {
          p00 = (s_acc[nt0][0] != paged_neg_inf()) ? ptx_ex2_approx_ftz(s_acc[nt0][0] - new_m0) : 0.0f;
          p01 = (s_acc[nt0][1] != paged_neg_inf()) ? ptx_ex2_approx_ftz(s_acc[nt0][1] - new_m0) : 0.0f;
          p10 = (s_acc[nt0][2] != paged_neg_inf()) ? ptx_ex2_approx_ftz(s_acc[nt0][2] - new_m1) : 0.0f;
          p11 = (s_acc[nt0][3] != paged_neg_inf()) ? ptx_ex2_approx_ftz(s_acc[nt0][3] - new_m1) : 0.0f;
          p02 = (s_acc[nt1][0] != paged_neg_inf()) ? ptx_ex2_approx_ftz(s_acc[nt1][0] - new_m0) : 0.0f;
          p03 = (s_acc[nt1][1] != paged_neg_inf()) ? ptx_ex2_approx_ftz(s_acc[nt1][1] - new_m0) : 0.0f;
          p12 = (s_acc[nt1][2] != paged_neg_inf()) ? ptx_ex2_approx_ftz(s_acc[nt1][2] - new_m1) : 0.0f;
          p13 = (s_acc[nt1][3] != paged_neg_inf()) ? ptx_ex2_approx_ftz(s_acc[nt1][3] - new_m1) : 0.0f;
        }
        local_sum0 += (p00 + p01) + (p02 + p03);
        local_sum1 += (p10 + p11) + (p12 + p13);
        if constexpr (kIsInt8) {
          const int col0 = nt0 * 8 + 2 * tid_in_grp;
          const int col2 = nt1 * 8 + 2 * tid_in_grp;
          const float vs0 = __shfl_sync(0xffffffffu, vs_lane, col0);
          const float vs1 = __shfl_sync(0xffffffffu, vs_lane, col0 + 1);
          const float vs2 = __shfl_sync(0xffffffffu, vs_lane, col2);
          const float vs3 = __shfl_sync(0xffffffffu, vs_lane, col2 + 1);
          p_frag[ks][0] = paged_tc_pack_bf16x2(
              (p00 != 0.0f) ? (p00 * vs0) : 0.0f,
              (p01 != 0.0f) ? (p01 * vs1) : 0.0f);
          p_frag[ks][1] = paged_tc_pack_bf16x2(
              (p10 != 0.0f) ? (p10 * vs0) : 0.0f,
              (p11 != 0.0f) ? (p11 * vs1) : 0.0f);
          p_frag[ks][2] = paged_tc_pack_bf16x2(
              (p02 != 0.0f) ? (p02 * vs2) : 0.0f,
              (p03 != 0.0f) ? (p03 * vs3) : 0.0f);
          p_frag[ks][3] = paged_tc_pack_bf16x2(
              (p12 != 0.0f) ? (p12 * vs2) : 0.0f,
              (p13 != 0.0f) ? (p13 * vs3) : 0.0f);
        } else {
          p_frag[ks][0] = paged_tc_pack_bf16x2(p00, p01);
          p_frag[ks][1] = paged_tc_pack_bf16x2(p10, p11);
          p_frag[ks][2] = paged_tc_pack_bf16x2(p02, p03);
          p_frag[ks][3] = paged_tc_pack_bf16x2(p12, p13);
        }
      }
      local_sum0 += __shfl_xor_sync(0xffffffffu, local_sum0, 1);
      local_sum0 += __shfl_xor_sync(0xffffffffu, local_sum0, 2);
      local_sum1 += __shfl_xor_sync(0xffffffffu, local_sum1, 1);
      local_sum1 += __shfl_xor_sync(0xffffffffu, local_sum1, 2);

      if (alpha0 != 1.0f || alpha1 != 1.0f) {
        #pragma unroll
        for (int t = 0; t < 16; ++t) {
          accO[t][0] *= alpha0;
          accO[t][1] *= alpha0;
          accO[t][2] *= alpha1;
          accO[t][3] *= alpha1;
        }
      }
      l_row0 = l_row0 * alpha0 + local_sum0;
      l_row1 = l_row1 * alpha1 + local_sum1;
      m_row0 = new_m0;
      m_row1 = new_m1;
    }
)cuda"
R"cuda(
    if constexpr (!kIsInt8) {
      ptx_cp_wait<0>();
      __syncthreads();
      paged_tc_d128_zero_v_bf16_tail(sKV.bf.v, k_start, split_tok_end, tid);
      if (tile + 1 < num_tiles) {
        paged_tc_d128_load_k_bf16_async(
            sKV.bf.k, k_pool_u4, block_table, lb0 + blocks_per_tile, blk_end,
            split_tok_end, hkv, num_kv_heads, block_size, num_blocks, tid);
      }
    } else {
      ptx_cp_wait<0>();
      __syncthreads();
      if (tile + 1 < num_tiles) {
        paged_tc_d128_prefetch_k_int8_async<CacheMode>(
            sKV.i8.k_i8, k_pool_u4, block_table, lb0 + blocks_per_tile, blk_end,
            split_tok_end, hkv, num_kv_heads, block_size, num_blocks, tid);
      }
      paged_tc_d128_unpack_v_int8_smem(
          sKV.i8.kv_bf, sKV.i8.v_i8, k_start, split_tok_end, tid);
      __syncthreads();
    }

    if (warp_tile_active) {
      const int v_ld_d0 = ((lane >> 4) * 8) + (lane & 7);
      const int v_ld_c8_base = (lane >> 3) & 1;
      const nv_bfloat16* sV_ptr = kIsInt8 ? sKV.i8.kv_bf : sKV.bf.v;
      #pragma unroll
      for (int ks = 0; ks < 2; ++ks) {
        const int c8 = ks * 2 + v_ld_c8_base;
        #pragma unroll
        for (int dt = 0; dt < 8; ++dt) {
          const int vd = dt * 16 + v_ld_d0;
          u32_t b0, b1, b2, b3;
          ptx_ldmatrix_x4(b0, b1, b2, b3, &sV_ptr[paged_tc_swiz32(vd, c8)]);
          const int t0 = dt * 2;
          const int t1 = dt * 2 + 1;
          ptx_mma_m16n8k16_bf16_c_v(
              accO[t0][0], accO[t0][1], accO[t0][2], accO[t0][3],
              p_frag[ks][0], p_frag[ks][1], p_frag[ks][2], p_frag[ks][3],
              b0, b1, accO[t0][0], accO[t0][1], accO[t0][2], accO[t0][3]);
          ptx_mma_m16n8k16_bf16_c_v(
              accO[t1][0], accO[t1][1], accO[t1][2], accO[t1][3],
              p_frag[ks][0], p_frag[ks][1], p_frag[ks][2], p_frag[ks][3],
              b2, b3, accO[t1][0], accO[t1][1], accO[t1][2], accO[t1][3]);
        }
      }
    }

    if constexpr (kIsInt8) {
      if (tile + 1 < num_tiles) {
        ptx_cp_wait<0>();
        __syncthreads();
        paged_tc_d128_unpack_k_int8_smem(sKV.i8.kv_bf, sKV.i8.k_i8, tid);
        __syncthreads();
      }
    }
  }

  // Output store: BF16 directly (splits == 1, optional fused gate) or FP32 partials + stats.
  if (splits == 1) {
    const float inv_l0 = (l_row0 > 0.0f) ? (1.0f / l_row0) : 0.0f;
    const float inv_l1 = (l_row1 > 0.0f) ? (1.0f / l_row1) : 0.0f;
    if (valid_f0) {
      nv_bfloat16* dst0 = out + (static_cast<i64_t>(row0) * num_q_heads + hq0) * D;
      if constexpr (HasGate) {
        const nv_bfloat16* g0 =
            gate + static_cast<i64_t>(row0) * gate_row_stride +
            static_cast<i64_t>(hq0) * D;
        #pragma unroll
        for (int t = 0; t < 16; ++t) {
          const int col = t * 8 + 2 * tid_in_grp;
          const __nv_bfloat162 gv = *reinterpret_cast<const __nv_bfloat162*>(&g0[col]);
          *reinterpret_cast<u32_t*>(&dst0[col]) =
              paged_tc_gate_pack_bf16x2(accO[t][0] * inv_l0, accO[t][1] * inv_l0, gv);
        }
      } else {
        #pragma unroll
        for (int t = 0; t < 16; ++t) {
          *reinterpret_cast<u32_t*>(&dst0[t * 8 + 2 * tid_in_grp]) =
              paged_tc_pack_bf16x2(accO[t][0] * inv_l0, accO[t][1] * inv_l0);
        }
      }
    }
    if (valid_f1) {
      nv_bfloat16* dst1 = out + (static_cast<i64_t>(row1) * num_q_heads + hq1) * D;
      if constexpr (HasGate) {
        const nv_bfloat16* g1 =
            gate + static_cast<i64_t>(row1) * gate_row_stride +
            static_cast<i64_t>(hq1) * D;
        #pragma unroll
        for (int t = 0; t < 16; ++t) {
          const int col = t * 8 + 2 * tid_in_grp;
          const __nv_bfloat162 gv = *reinterpret_cast<const __nv_bfloat162*>(&g1[col]);
          *reinterpret_cast<u32_t*>(&dst1[col]) =
              paged_tc_gate_pack_bf16x2(accO[t][2] * inv_l1, accO[t][3] * inv_l1, gv);
        }
      } else {
        #pragma unroll
        for (int t = 0; t < 16; ++t) {
          *reinterpret_cast<u32_t*>(&dst1[t * 8 + 2 * tid_in_grp]) =
              paged_tc_pack_bf16x2(accO[t][2] * inv_l1, accO[t][3] * inv_l1);
        }
      }
    }
  } else {
    if (valid_f0) {
      const i64_t slot0 =
          (static_cast<i64_t>(row0) * num_q_heads + hq0) * splits + split;
      if (tid_in_grp == 0) {
        stats[slot0 * 2 + 0] =
            (l_row0 > 0.0f) ? (m_row0 * kLn2) : paged_neg_inf();
        stats[slot0 * 2 + 1] = l_row0;
      }
      float* part0 = workspace + slot0 * D;
      #pragma unroll
      for (int t = 0; t < 16; ++t) {
        *reinterpret_cast<float2*>(&part0[t * 8 + 2 * tid_in_grp]) =
            make_float2(accO[t][0], accO[t][1]);
      }
    }
    if (valid_f1) {
      const i64_t slot1 =
          (static_cast<i64_t>(row1) * num_q_heads + hq1) * splits + split;
      if (tid_in_grp == 0) {
        stats[slot1 * 2 + 0] =
            (l_row1 > 0.0f) ? (m_row1 * kLn2) : paged_neg_inf();
        stats[slot1 * 2 + 1] = l_row1;
      }
      float* part1 = workspace + slot1 * D;
      #pragma unroll
      for (int t = 0; t < 16; ++t) {
        *reinterpret_cast<float2*>(&part1[t * 8 + 2 * tid_in_grp]) =
            make_float2(accO[t][2], accO[t][3]);
      }
    }
  }
#else
  (void)Q; (void)k_pool_raw; (void)v_pool_raw; (void)k_scale; (void)v_scale;
  (void)block_table; (void)workspace; (void)out; (void)gate; (void)tree_rows;
  (void)stats_offset; (void)gate_row_stride; (void)committed_tokens;
  (void)rows; (void)splits; (void)block_size; (void)num_q_heads;
  (void)num_kv_heads; (void)sliding_window; (void)num_blocks; (void)scale_log2;
#endif
}
)cuda"
R"cuda(
// =============================================================================
// Kernel 9D: Batched Multi-Lane GQA-Grouped FlashAttention-2 (D=128, sm_80+)
//   Packs up to 8 VerifyTree / prefill lanes into a single Stage-1 launch and
//   optional single Stage-2 reduction launch. Lanes with `splits[l] == 1` write
//   final BF16 output (with optional fused gate) directly in Stage 1 and are
//   skipped by Stage 2. Runtime CTA-uniform `has_tree = (tree_rows[l] != 0)`.
// =============================================================================
struct PagedPrefillMultiLaneDesc {
  u64_t block_table[8];
  u64_t tree_rows[8];
  i32_t committed[8];
  i32_t rows[8];
  i32_t q_row_offset[8];
  i32_t out_row_offset[8];
  i32_t splits[8];
  i32_t tile_base[8];
  i32_t ws_row_offset[8];
  i32_t num_lanes;
  i32_t total_q_tiles;
  i32_t total_rows;
  i32_t max_splits;
};
static_assert(sizeof(PagedPrefillMultiLaneDesc) == 368);

template <int CacheMode, bool HasGate>
__global__ __launch_bounds__(256, 2) void mlx_paged_prefill_tc_d128_gqa16_multi_lane_cuda(
    const nv_bfloat16* __restrict__ Q,
    const void* __restrict__ k_pool_raw,
    const void* __restrict__ v_pool_raw,
    const float* __restrict__ k_scale,
    const float* __restrict__ v_scale,
    float* __restrict__ workspace,
    nv_bfloat16* __restrict__ out,
    const nv_bfloat16* __restrict__ gate,
    PagedPrefillMultiLaneDesc desc,
    i64_t stats_offset,
    i64_t gate_row_stride,
    i32_t block_size,
    i32_t num_q_heads,
    i32_t num_kv_heads,
    i32_t sliding_window,
    i32_t num_blocks,
    float scale_log2) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
  constexpr int BR_FUSED = 128;
  constexpr int BC = 32;
  constexpr int D = 128;
  constexpr bool kIsInt8 = (CacheMode == 1 || CacheMode == 2);
  constexpr float kLn2 = 0.6931471805599453f;

  const int global_tile = static_cast<int>(blockIdx.x);
  const int hkv = static_cast<int>(blockIdx.y);
  const int split = static_cast<int>(blockIdx.z);
  if (global_tile >= desc.total_q_tiles) {
    return;
  }

  int lane_id = 0;
  #pragma unroll
  for (int l = 0; l < 8; ++l) {
    if (l < desc.num_lanes && global_tile >= desc.tile_base[l]) {
      lane_id = l;
    }
  }
  const i32_t splits = desc.splits[lane_id];
  if (split >= splits) {
    return;
  }

  const i32_t committed_tokens = desc.committed[lane_id];
  const i32_t rows = desc.rows[lane_id];
  const i32_t q_row_off = desc.q_row_offset[lane_id];
  const i32_t out_row_off = desc.out_row_offset[lane_id];
  const i32_t ws_row_off = desc.ws_row_offset[lane_id];
  const i32_t* block_table =
      reinterpret_cast<const i32_t*>(desc.block_table[lane_id]);
  const u32_t* tree_rows =
      reinterpret_cast<const u32_t*>(desc.tree_rows[lane_id]);
  const bool has_tree = (desc.tree_rows[lane_id] != 0ULL);

  const int group = num_q_heads / num_kv_heads;
  const int num_fused = rows * group;
  const int lane_q_tiles = (num_fused + BR_FUSED - 1) / BR_FUSED;
  const int local_tile = global_tile - desc.tile_base[lane_id];
  const int q_tile = lane_q_tiles - 1 - local_tile;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int group_id = lane >> 2;
  const int tid_in_grp = lane & 3;

  const int fused_base = q_tile * BR_FUSED;
  const int f0 = fused_base + warp * 16 + group_id;
  const int f1 = f0 + 8;
  const bool valid_f0 = (f0 < num_fused);
  const bool valid_f1 = (f1 < num_fused);
  const int row0 = valid_f0 ? (f0 / group) : 0;
  const int hq0 = valid_f0 ? (hkv * group + (f0 % group)) : 0;
  const int row1 = valid_f1 ? (f1 / group) : 0;
  const int hq1 = valid_f1 ? (hkv * group + (f1 % group)) : 0;

  __shared__ u32_t s_tree_depth[32];
  if (has_tree) {
    if (tid < rows && tid < 32) {
      s_tree_depth[tid] = __ldg(&tree_rows[tid * 2 + 1]);
    }
    __syncthreads();
  }

  const i32_t tile_first_row = fused_base / group;
  const i32_t tile_last_fused =
      ((fused_base + BR_FUSED - 1) < (num_fused - 1)) ? (fused_base + BR_FUSED - 1) : (num_fused - 1);
  const i32_t tile_last_row = tile_last_fused / group;
  const i32_t tile_visible_tokens = has_tree
      ? (committed_tokens + rows)
      : (committed_tokens + tile_last_row + 1);

  i32_t tile_min_k = 0;
  if (sliding_window > 0) {
    if (has_tree) {
      i32_t min_d = static_cast<i32_t>(s_tree_depth[tile_first_row]);
      for (i32_t r = tile_first_row + 1; r <= tile_last_row; ++r) {
        const i32_t dr = static_cast<i32_t>(s_tree_depth[r]);
        if (dr < min_d) {
          min_d = dr;
        }
      }
      const i32_t min_q_end = committed_tokens + min_d + 1;
      tile_min_k = (min_q_end > sliding_window) ? (min_q_end - sliding_window) : 0;
      if (tile_min_k > committed_tokens) {
        tile_min_k = committed_tokens;
      }
    } else {
      const i32_t first_q_end = committed_tokens + tile_first_row + 1;
      tile_min_k = (first_q_end > sliding_window) ? (first_q_end - sliding_window) : 0;
    }
  }

  const i32_t tile_first_block = tile_min_k / block_size;
  const i32_t tile_blocks = (tile_visible_tokens + block_size - 1) / block_size;
  const i32_t active_blocks =
      (tile_blocks > tile_first_block) ? (tile_blocks - tile_first_block) : 0;
  const i32_t blocks_per_tile = (block_size == 32) ? 1 : 2;
  const i32_t tile_pages = (active_blocks + blocks_per_tile - 1) / blocks_per_tile;
  const i32_t pages_per_split =
      (tile_pages > 0) ? ((tile_pages + splits - 1) / splits) : 0;
  const i32_t blk_begin = tile_first_block + split * pages_per_split * blocks_per_tile;
  const i32_t blk_end =
      (active_blocks > 0 && blk_begin + pages_per_split * blocks_per_tile < tile_blocks)
          ? (blk_begin + pages_per_split * blocks_per_tile)
          : tile_blocks;

  float* stats = workspace + stats_offset;
  const i64_t ws_lane_base = static_cast<i64_t>(ws_row_off) * num_q_heads;

  if (blk_begin >= blk_end) {
    if (splits == 1) {
      if (valid_f0) {
        nv_bfloat16* dst0 =
            out + (static_cast<i64_t>(out_row_off + row0) * num_q_heads + hq0) * D;
        #pragma unroll
        for (int t = 0; t < 16; ++t) {
          *reinterpret_cast<u32_t*>(&dst0[t * 8 + 2 * tid_in_grp]) = 0u;
        }
      }
      if (valid_f1) {
        nv_bfloat16* dst1 =
            out + (static_cast<i64_t>(out_row_off + row1) * num_q_heads + hq1) * D;
        #pragma unroll
        for (int t = 0; t < 16; ++t) {
          *reinterpret_cast<u32_t*>(&dst1[t * 8 + 2 * tid_in_grp]) = 0u;
        }
      }
    } else {
      if (valid_f0) {
        const i64_t slot0 = ws_lane_base +
            (static_cast<i64_t>(row0) * num_q_heads + hq0) * splits + split;
        if (tid_in_grp == 0) {
          stats[slot0 * 2 + 0] = paged_neg_inf();
          stats[slot0 * 2 + 1] = 0.0f;
        }
        float* part0 = workspace + slot0 * D;
        #pragma unroll
        for (int t = 0; t < 16; ++t) {
          *reinterpret_cast<float2*>(&part0[t * 8 + 2 * tid_in_grp]) =
              make_float2(0.0f, 0.0f);
        }
      }
      if (valid_f1) {
        const i64_t slot1 = ws_lane_base +
            (static_cast<i64_t>(row1) * num_q_heads + hq1) * splits + split;
        if (tid_in_grp == 0) {
          stats[slot1 * 2 + 0] = paged_neg_inf();
          stats[slot1 * 2 + 1] = 0.0f;
        }
        float* part1 = workspace + slot1 * D;
        #pragma unroll
        for (int t = 0; t < 16; ++t) {
          *reinterpret_cast<float2*>(&part1[t * 8 + 2 * tid_in_grp]) =
              make_float2(0.0f, 0.0f);
        }
      }
    }
    return;
  }

  union SharedMemD128 {
    alignas(128) nv_bfloat16 q_stage[BR_FUSED * D];
    struct {
      alignas(128) nv_bfloat16 k[BC * D];
      alignas(128) nv_bfloat16 v[D * BC];
    } bf;
    struct {
      alignas(128) nv_bfloat16 kv_bf[BC * D];
      alignas(128) i8_t k_i8[BC * D];
      alignas(128) i8_t v_i8[D * BC];
    } i8;
  };
  __shared__ SharedMemD128 sKV;

  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int idx = tid + i * 256;
    const int r = idx >> 4;
    const int c8 = idx & 15;
    const int f = fused_base + r;
    const bool ok = (f < num_fused);
    const int gr = ok ? (f / group) : 0;
    const int gh = ok ? (hkv * group + (f % group)) : 0;
    const nv_bfloat16* row_ptr =
        ok ? (Q + (static_cast<i64_t>(q_row_off + gr) * num_q_heads + gh) * D) : Q;
    ptx_cp_async16_cg_zfill(&sKV.q_stage[paged_tc_swiz128(r, c8)], row_ptr + c8 * 8, ok);
  }
  ptx_cp_commit();
  ptx_cp_wait<0>();
  __syncthreads();

  u32_t q_frag[8][4];
  {
    const int q_ld_r = warp * 16 + (lane & 15);
    const int q_ld_c8_base = (lane >> 4) & 1;
    #pragma unroll
    for (int kt = 0; kt < 8; ++kt) {
      ptx_ldmatrix_x4(
          q_frag[kt][0], q_frag[kt][1], q_frag[kt][2], q_frag[kt][3],
          &sKV.q_stage[paged_tc_swiz128(q_ld_r, q_ld_c8_base + kt * 2)]);
    }
  }
  __syncthreads();
)cuda"
R"cuda(
  const uint4* k_pool_u4 = reinterpret_cast<const uint4*>(k_pool_raw);
  const uint4* v_pool_u4 = reinterpret_cast<const uint4*>(v_pool_raw);
  const i32_t split_tok_end = ((blk_end * block_size) < tile_visible_tokens)
      ? (blk_end * block_size)
      : tile_visible_tokens;
  const i32_t num_tiles =
      ((blk_end - blk_begin) + blocks_per_tile - 1) / blocks_per_tile;

  const int warp_first_fused = fused_base + warp * 16;
  const bool warp_has_rows = (warp_first_fused < num_fused);
  const int warp_last_fused =
      ((warp_first_fused + 15) < (num_fused - 1)) ? (warp_first_fused + 15) : (num_fused - 1);
  const int warp_first_row = warp_has_rows ? (warp_first_fused / group) : 0;
  const int warp_last_row = warp_has_rows ? (warp_last_fused / group) : 0;

  u32_t anc0 = 0u, anc1 = 0u;
  i32_t dep0 = 0, dep1 = 0;
  i32_t lim0 = 0, lim1 = 0;
  i32_t lo0 = 0, lo1 = 0;
  i32_t warp_min_lim = 0;
  i32_t warp_min_lo = 0;
  i32_t warp_max_lo = 0;

  if (has_tree) {
    if (valid_f0) {
      anc0 = __ldg(&tree_rows[row0 * 2]);
      dep0 = static_cast<i32_t>(s_tree_depth[row0]);
      const i32_t q_end0 = committed_tokens + dep0 + 1;
      lo0 = (sliding_window > 0 && q_end0 > sliding_window) ? (q_end0 - sliding_window) : 0;
    }
    if (valid_f1) {
      anc1 = __ldg(&tree_rows[row1 * 2]);
      dep1 = static_cast<i32_t>(s_tree_depth[row1]);
      const i32_t q_end1 = committed_tokens + dep1 + 1;
      lo1 = (sliding_window > 0 && q_end1 > sliding_window) ? (q_end1 - sliding_window) : 0;
    }
    if (warp_has_rows && sliding_window > 0) {
      i32_t d_min = static_cast<i32_t>(s_tree_depth[warp_first_row]);
      i32_t d_max = d_min;
      for (i32_t r = warp_first_row + 1; r <= warp_last_row; ++r) {
        const i32_t dr = static_cast<i32_t>(s_tree_depth[r]);
        if (dr < d_min) d_min = dr;
        if (dr > d_max) d_max = dr;
      }
      const i32_t qe_min = committed_tokens + d_min + 1;
      const i32_t qe_max = committed_tokens + d_max + 1;
      warp_min_lo = (qe_min > sliding_window) ? (qe_min - sliding_window) : 0;
      warp_max_lo = (qe_max > sliding_window) ? (qe_max - sliding_window) : 0;
      if (warp_min_lo > committed_tokens) {
        warp_min_lo = committed_tokens;
      }
    }
  } else {
    if (valid_f0) {
      const i32_t ce0 = committed_tokens + row0 + 1;
      lim0 = (ce0 < split_tok_end) ? ce0 : split_tok_end;
      lo0 = (sliding_window > 0 && ce0 > sliding_window) ? (ce0 - sliding_window) : 0;
    }
    if (valid_f1) {
      const i32_t ce1 = committed_tokens + row1 + 1;
      lim1 = (ce1 < split_tok_end) ? ce1 : split_tok_end;
      lo1 = (sliding_window > 0 && ce1 > sliding_window) ? (ce1 - sliding_window) : 0;
    }
    if (warp_has_rows) {
      const i32_t w_first_ce = committed_tokens + warp_first_row + 1;
      const i32_t w_last_ce = committed_tokens + warp_last_row + 1;
      warp_min_lim = (w_first_ce < split_tok_end) ? w_first_ce : split_tok_end;
      if (sliding_window > 0) {
        warp_min_lo = (w_first_ce > sliding_window) ? (w_first_ce - sliding_window) : 0;
        warp_max_lo = (w_last_ce > sliding_window) ? (w_last_ce - sliding_window) : 0;
      }
    }
  }

  if constexpr (!kIsInt8) {
    paged_tc_d128_load_k_bf16_async(
        sKV.bf.k, k_pool_u4, block_table, blk_begin, blk_end, split_tok_end, hkv,
        num_kv_heads, block_size, num_blocks, tid);
  } else {
    paged_tc_d128_prefetch_k_int8_async<CacheMode>(
        sKV.i8.k_i8, k_pool_u4, block_table, blk_begin, blk_end, split_tok_end, hkv,
        num_kv_heads, block_size, num_blocks, tid);
    ptx_cp_wait<0>();
    __syncthreads();
    paged_tc_d128_unpack_k_int8_smem(sKV.i8.kv_bf, sKV.i8.k_i8, tid);
    __syncthreads();
  }

  float accO[16][4];
  #pragma unroll
  for (int t = 0; t < 16; ++t) {
    accO[t][0] = 0.0f;
    accO[t][1] = 0.0f;
    accO[t][2] = 0.0f;
    accO[t][3] = 0.0f;
  }
  float m_row0 = paged_neg_inf();
  float m_row1 = paged_neg_inf();
  float l_row0 = 0.0f;
  float l_row1 = 0.0f;

  for (i32_t tile = 0; tile < num_tiles; ++tile) {
    const i32_t lb0 = blk_begin + tile * blocks_per_tile;
    const i32_t k_start = lb0 * block_size;
    const bool warp_tile_active = has_tree
        ? (warp_has_rows && (k_start < split_tok_end) && (k_start + BC > warp_min_lo))
        : (warp_has_rows && (k_start < committed_tokens + warp_last_row + 1) &&
           (k_start + BC > warp_min_lo));

    if constexpr (!kIsInt8) {
      ptx_cp_wait<0>();
      __syncthreads();
      paged_tc_d128_load_v_bf16_async(
          sKV.bf.v, v_pool_u4, block_table, lb0, blk_end, split_tok_end, hkv,
          num_kv_heads, block_size, num_blocks, tid);
    } else {
      paged_tc_d128_prefetch_v_int8_async(
          sKV.i8.v_i8, v_pool_u4, block_table, lb0, blk_end, hkv,
          num_kv_heads, block_size, num_blocks, tid);
    }

    u32_t p_frag[2][4];
    if (warp_tile_active) {
      float ks_lane = 0.0f;
      float vs_lane = 0.0f;
      if constexpr (kIsInt8) {
        const i32_t sc_lb = (block_size == 32) ? lb0 : (lb0 + (lane >> 4));
        const i32_t sc_off = (block_size == 32) ? lane : (lane & 15);
        if (sc_lb < blk_end && (k_start + lane) < split_tok_end) {
          const i32_t sc_pb = __ldg(&block_table[sc_lb]);
          if (paged_valid_blk(sc_pb, num_blocks)) {
            const i64_t sc_idx =
                (static_cast<i64_t>(sc_pb) * num_kv_heads + hkv) * block_size + sc_off;
            ks_lane = __ldg(&k_scale[sc_idx]);
            vs_lane = __ldg(&v_scale[sc_idx]);
          }
        }
      }

      float s_acc[4][4] = {};
      {
        const int k_ld_r0 = ((lane >> 4) * 8) + (lane & 7);
        const int k_ld_c8_base = (lane >> 3) & 1;
        const nv_bfloat16* sK_ptr = kIsInt8 ? sKV.i8.kv_bf : sKV.bf.k;
        #pragma unroll
        for (int kt = 0; kt < 8; ++kt) {
          const int c8 = k_ld_c8_base + kt * 2;
          u32_t b0, b1, b2, b3;
          ptx_ldmatrix_x4(b0, b1, b2, b3, &sK_ptr[paged_tc_swiz128(k_ld_r0, c8)]);
          ptx_mma_m16n8k16_bf16_c_v(
              s_acc[0][0], s_acc[0][1], s_acc[0][2], s_acc[0][3],
              q_frag[kt][0], q_frag[kt][1], q_frag[kt][2], q_frag[kt][3],
              b0, b1, s_acc[0][0], s_acc[0][1], s_acc[0][2], s_acc[0][3]);
          ptx_mma_m16n8k16_bf16_c_v(
              s_acc[1][0], s_acc[1][1], s_acc[1][2], s_acc[1][3],
              q_frag[kt][0], q_frag[kt][1], q_frag[kt][2], q_frag[kt][3],
              b2, b3, s_acc[1][0], s_acc[1][1], s_acc[1][2], s_acc[1][3]);
          ptx_ldmatrix_x4(b0, b1, b2, b3, &sK_ptr[paged_tc_swiz128(k_ld_r0 + 16, c8)]);
          ptx_mma_m16n8k16_bf16_c_v(
              s_acc[2][0], s_acc[2][1], s_acc[2][2], s_acc[2][3],
              q_frag[kt][0], q_frag[kt][1], q_frag[kt][2], q_frag[kt][3],
              b0, b1, s_acc[2][0], s_acc[2][1], s_acc[2][2], s_acc[2][3]);
          ptx_mma_m16n8k16_bf16_c_v(
              s_acc[3][0], s_acc[3][1], s_acc[3][2], s_acc[3][3],
              q_frag[kt][0], q_frag[kt][1], q_frag[kt][2], q_frag[kt][3],
              b2, b3, s_acc[3][0], s_acc[3][1], s_acc[3][2], s_acc[3][3]);
        }
      }

      float local_max0 = paged_neg_inf();
      float local_max1 = paged_neg_inf();
      const bool full_unmasked = has_tree
          ? ((k_start >= warp_max_lo) && (k_start + BC <= committed_tokens) &&
             (k_start + BC <= split_tok_end))
          : ((k_start >= warp_max_lo) && (k_start + BC <= warp_min_lim));
)cuda"
R"cuda(
      if (full_unmasked) {
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
          if constexpr (kIsInt8) {
            const int col0 = nt * 8 + 2 * tid_in_grp;
            const float ks0 = __shfl_sync(0xffffffffu, ks_lane, col0);
            const float ks1 = __shfl_sync(0xffffffffu, ks_lane, col0 + 1);
            s_acc[nt][0] = (s_acc[nt][0] * ks0) * scale_log2;
            s_acc[nt][1] = (s_acc[nt][1] * ks1) * scale_log2;
            s_acc[nt][2] = (s_acc[nt][2] * ks0) * scale_log2;
            s_acc[nt][3] = (s_acc[nt][3] * ks1) * scale_log2;
          } else {
            s_acc[nt][0] *= scale_log2;
            s_acc[nt][1] *= scale_log2;
            s_acc[nt][2] *= scale_log2;
            s_acc[nt][3] *= scale_log2;
          }
          local_max0 = fmaxf(local_max0, fmaxf(s_acc[nt][0], s_acc[nt][1]));
          local_max1 = fmaxf(local_max1, fmaxf(s_acc[nt][2], s_acc[nt][3]));
        }
      } else {
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
          const int col0 = nt * 8 + 2 * tid_in_grp;
          const int c0 = k_start + col0;
          const int c1 = c0 + 1;
          bool ok00, ok01, ok10, ok11;
          if (has_tree) {
            ok00 = valid_f0 && paged_tc_tree_col_visible(
                c0, committed_tokens, split_tok_end, anc0, dep0, lo0, sliding_window, s_tree_depth);
            ok01 = valid_f0 && paged_tc_tree_col_visible(
                c1, committed_tokens, split_tok_end, anc0, dep0, lo0, sliding_window, s_tree_depth);
            ok10 = valid_f1 && paged_tc_tree_col_visible(
                c0, committed_tokens, split_tok_end, anc1, dep1, lo1, sliding_window, s_tree_depth);
            ok11 = valid_f1 && paged_tc_tree_col_visible(
                c1, committed_tokens, split_tok_end, anc1, dep1, lo1, sliding_window, s_tree_depth);
          } else {
            ok00 = (c0 >= lo0) && (c0 < lim0);
            ok01 = (c1 >= lo0) && (c1 < lim0);
            ok10 = (c0 >= lo1) && (c0 < lim1);
            ok11 = (c1 >= lo1) && (c1 < lim1);
          }
          if constexpr (kIsInt8) {
            const float ks0 = __shfl_sync(0xffffffffu, ks_lane, col0);
            const float ks1 = __shfl_sync(0xffffffffu, ks_lane, col0 + 1);
            s_acc[nt][0] = ok00 ? ((s_acc[nt][0] * ks0) * scale_log2) : paged_neg_inf();
            s_acc[nt][1] = ok01 ? ((s_acc[nt][1] * ks1) * scale_log2) : paged_neg_inf();
            s_acc[nt][2] = ok10 ? ((s_acc[nt][2] * ks0) * scale_log2) : paged_neg_inf();
            s_acc[nt][3] = ok11 ? ((s_acc[nt][3] * ks1) * scale_log2) : paged_neg_inf();
          } else {
            s_acc[nt][0] = ok00 ? (s_acc[nt][0] * scale_log2) : paged_neg_inf();
            s_acc[nt][1] = ok01 ? (s_acc[nt][1] * scale_log2) : paged_neg_inf();
            s_acc[nt][2] = ok10 ? (s_acc[nt][2] * scale_log2) : paged_neg_inf();
            s_acc[nt][3] = ok11 ? (s_acc[nt][3] * scale_log2) : paged_neg_inf();
          }
          local_max0 = fmaxf(local_max0, fmaxf(s_acc[nt][0], s_acc[nt][1]));
          local_max1 = fmaxf(local_max1, fmaxf(s_acc[nt][2], s_acc[nt][3]));
        }
      }
      local_max0 = fmaxf(local_max0, __shfl_xor_sync(0xffffffffu, local_max0, 1));
      local_max0 = fmaxf(local_max0, __shfl_xor_sync(0xffffffffu, local_max0, 2));
      local_max1 = fmaxf(local_max1, __shfl_xor_sync(0xffffffffu, local_max1, 1));
      local_max1 = fmaxf(local_max1, __shfl_xor_sync(0xffffffffu, local_max1, 2));

      const bool any0 = (local_max0 != paged_neg_inf());
      const bool any1 = (local_max1 != paged_neg_inf());
      const float new_m0 = any0
          ? ((m_row0 == paged_neg_inf()) ? local_max0 : fmaxf(m_row0, local_max0))
          : m_row0;
      const float new_m1 = any1
          ? ((m_row1 == paged_neg_inf()) ? local_max1 : fmaxf(m_row1, local_max1))
          : m_row1;
      const float alpha0 =
          (any0 && m_row0 != paged_neg_inf()) ? ptx_ex2_approx_ftz(m_row0 - new_m0) : 1.0f;
      const float alpha1 =
          (any1 && m_row1 != paged_neg_inf()) ? ptx_ex2_approx_ftz(m_row1 - new_m1) : 1.0f;

      float local_sum0 = 0.0f;
      float local_sum1 = 0.0f;
      #pragma unroll
      for (int ks = 0; ks < 2; ++ks) {
        const int nt0 = ks * 2;
        const int nt1 = ks * 2 + 1;
        float p00, p01, p10, p11, p02, p03, p12, p13;
        if (full_unmasked) {
          p00 = ptx_ex2_approx_ftz(s_acc[nt0][0] - new_m0);
          p01 = ptx_ex2_approx_ftz(s_acc[nt0][1] - new_m0);
          p10 = ptx_ex2_approx_ftz(s_acc[nt0][2] - new_m1);
          p11 = ptx_ex2_approx_ftz(s_acc[nt0][3] - new_m1);
          p02 = ptx_ex2_approx_ftz(s_acc[nt1][0] - new_m0);
          p03 = ptx_ex2_approx_ftz(s_acc[nt1][1] - new_m0);
          p12 = ptx_ex2_approx_ftz(s_acc[nt1][2] - new_m1);
          p13 = ptx_ex2_approx_ftz(s_acc[nt1][3] - new_m1);
        } else {
          p00 = (s_acc[nt0][0] != paged_neg_inf()) ? ptx_ex2_approx_ftz(s_acc[nt0][0] - new_m0) : 0.0f;
          p01 = (s_acc[nt0][1] != paged_neg_inf()) ? ptx_ex2_approx_ftz(s_acc[nt0][1] - new_m0) : 0.0f;
          p10 = (s_acc[nt0][2] != paged_neg_inf()) ? ptx_ex2_approx_ftz(s_acc[nt0][2] - new_m1) : 0.0f;
          p11 = (s_acc[nt0][3] != paged_neg_inf()) ? ptx_ex2_approx_ftz(s_acc[nt0][3] - new_m1) : 0.0f;
          p02 = (s_acc[nt1][0] != paged_neg_inf()) ? ptx_ex2_approx_ftz(s_acc[nt1][0] - new_m0) : 0.0f;
          p03 = (s_acc[nt1][1] != paged_neg_inf()) ? ptx_ex2_approx_ftz(s_acc[nt1][1] - new_m0) : 0.0f;
          p12 = (s_acc[nt1][2] != paged_neg_inf()) ? ptx_ex2_approx_ftz(s_acc[nt1][2] - new_m1) : 0.0f;
          p13 = (s_acc[nt1][3] != paged_neg_inf()) ? ptx_ex2_approx_ftz(s_acc[nt1][3] - new_m1) : 0.0f;
        }
        local_sum0 += (p00 + p01) + (p02 + p03);
        local_sum1 += (p10 + p11) + (p12 + p13);
        if constexpr (kIsInt8) {
          const int col0 = nt0 * 8 + 2 * tid_in_grp;
          const int col2 = nt1 * 8 + 2 * tid_in_grp;
          const float vs0 = __shfl_sync(0xffffffffu, vs_lane, col0);
          const float vs1 = __shfl_sync(0xffffffffu, vs_lane, col0 + 1);
          const float vs2 = __shfl_sync(0xffffffffu, vs_lane, col2);
          const float vs3 = __shfl_sync(0xffffffffu, vs_lane, col2 + 1);
          p_frag[ks][0] = paged_tc_pack_bf16x2(
              (p00 != 0.0f) ? (p00 * vs0) : 0.0f,
              (p01 != 0.0f) ? (p01 * vs1) : 0.0f);
          p_frag[ks][1] = paged_tc_pack_bf16x2(
              (p10 != 0.0f) ? (p10 * vs0) : 0.0f,
              (p11 != 0.0f) ? (p11 * vs1) : 0.0f);
          p_frag[ks][2] = paged_tc_pack_bf16x2(
              (p02 != 0.0f) ? (p02 * vs2) : 0.0f,
              (p03 != 0.0f) ? (p03 * vs3) : 0.0f);
          p_frag[ks][3] = paged_tc_pack_bf16x2(
              (p12 != 0.0f) ? (p12 * vs2) : 0.0f,
              (p13 != 0.0f) ? (p13 * vs3) : 0.0f);
        } else {
          p_frag[ks][0] = paged_tc_pack_bf16x2(p00, p01);
          p_frag[ks][1] = paged_tc_pack_bf16x2(p10, p11);
          p_frag[ks][2] = paged_tc_pack_bf16x2(p02, p03);
          p_frag[ks][3] = paged_tc_pack_bf16x2(p12, p13);
        }
      }
      local_sum0 += __shfl_xor_sync(0xffffffffu, local_sum0, 1);
      local_sum0 += __shfl_xor_sync(0xffffffffu, local_sum0, 2);
      local_sum1 += __shfl_xor_sync(0xffffffffu, local_sum1, 1);
      local_sum1 += __shfl_xor_sync(0xffffffffu, local_sum1, 2);

      if (alpha0 != 1.0f || alpha1 != 1.0f) {
        #pragma unroll
        for (int t = 0; t < 16; ++t) {
          accO[t][0] *= alpha0;
          accO[t][1] *= alpha0;
          accO[t][2] *= alpha1;
          accO[t][3] *= alpha1;
        }
      }
      l_row0 = l_row0 * alpha0 + local_sum0;
      l_row1 = l_row1 * alpha1 + local_sum1;
      m_row0 = new_m0;
      m_row1 = new_m1;
    }
)cuda"
R"cuda(
    if constexpr (!kIsInt8) {
      ptx_cp_wait<0>();
      __syncthreads();
      paged_tc_d128_zero_v_bf16_tail(sKV.bf.v, k_start, split_tok_end, tid);
      if (tile + 1 < num_tiles) {
        paged_tc_d128_load_k_bf16_async(
            sKV.bf.k, k_pool_u4, block_table, lb0 + blocks_per_tile, blk_end,
            split_tok_end, hkv, num_kv_heads, block_size, num_blocks, tid);
      }
    } else {
      ptx_cp_wait<0>();
      __syncthreads();
      if (tile + 1 < num_tiles) {
        paged_tc_d128_prefetch_k_int8_async<CacheMode>(
            sKV.i8.k_i8, k_pool_u4, block_table, lb0 + blocks_per_tile, blk_end,
            split_tok_end, hkv, num_kv_heads, block_size, num_blocks, tid);
      }
      paged_tc_d128_unpack_v_int8_smem(
          sKV.i8.kv_bf, sKV.i8.v_i8, k_start, split_tok_end, tid);
      __syncthreads();
    }

    if (warp_tile_active) {
      const int v_ld_d0 = ((lane >> 4) * 8) + (lane & 7);
      const int v_ld_c8_base = (lane >> 3) & 1;
      const nv_bfloat16* sV_ptr = kIsInt8 ? sKV.i8.kv_bf : sKV.bf.v;
      #pragma unroll
      for (int ks = 0; ks < 2; ++ks) {
        const int c8 = ks * 2 + v_ld_c8_base;
        #pragma unroll
        for (int dt = 0; dt < 8; ++dt) {
          const int vd = dt * 16 + v_ld_d0;
          u32_t b0, b1, b2, b3;
          ptx_ldmatrix_x4(b0, b1, b2, b3, &sV_ptr[paged_tc_swiz32(vd, c8)]);
          const int t0 = dt * 2;
          const int t1 = dt * 2 + 1;
          ptx_mma_m16n8k16_bf16_c_v(
              accO[t0][0], accO[t0][1], accO[t0][2], accO[t0][3],
              p_frag[ks][0], p_frag[ks][1], p_frag[ks][2], p_frag[ks][3],
              b0, b1, accO[t0][0], accO[t0][1], accO[t0][2], accO[t0][3]);
          ptx_mma_m16n8k16_bf16_c_v(
              accO[t1][0], accO[t1][1], accO[t1][2], accO[t1][3],
              p_frag[ks][0], p_frag[ks][1], p_frag[ks][2], p_frag[ks][3],
              b2, b3, accO[t1][0], accO[t1][1], accO[t1][2], accO[t1][3]);
        }
      }
    }

    if constexpr (kIsInt8) {
      if (tile + 1 < num_tiles) {
        ptx_cp_wait<0>();
        __syncthreads();
        paged_tc_d128_unpack_k_int8_smem(sKV.i8.kv_bf, sKV.i8.k_i8, tid);
        __syncthreads();
      }
    }
  }

  if (splits == 1) {
    const float inv_l0 = (l_row0 > 0.0f) ? (1.0f / l_row0) : 0.0f;
    const float inv_l1 = (l_row1 > 0.0f) ? (1.0f / l_row1) : 0.0f;
    if (valid_f0) {
      const i64_t out_row0 = static_cast<i64_t>(out_row_off + row0);
      nv_bfloat16* dst0 = out + (out_row0 * num_q_heads + hq0) * D;
      if constexpr (HasGate) {
        const nv_bfloat16* g0 =
            gate + out_row0 * gate_row_stride + static_cast<i64_t>(hq0) * D;
        #pragma unroll
        for (int t = 0; t < 16; ++t) {
          const int col = t * 8 + 2 * tid_in_grp;
          const __nv_bfloat162 gv = *reinterpret_cast<const __nv_bfloat162*>(&g0[col]);
          *reinterpret_cast<u32_t*>(&dst0[col]) =
              paged_tc_gate_pack_bf16x2(accO[t][0] * inv_l0, accO[t][1] * inv_l0, gv);
        }
      } else {
        #pragma unroll
        for (int t = 0; t < 16; ++t) {
          *reinterpret_cast<u32_t*>(&dst0[t * 8 + 2 * tid_in_grp]) =
              paged_tc_pack_bf16x2(accO[t][0] * inv_l0, accO[t][1] * inv_l0);
        }
      }
    }
    if (valid_f1) {
      const i64_t out_row1 = static_cast<i64_t>(out_row_off + row1);
      nv_bfloat16* dst1 = out + (out_row1 * num_q_heads + hq1) * D;
      if constexpr (HasGate) {
        const nv_bfloat16* g1 =
            gate + out_row1 * gate_row_stride + static_cast<i64_t>(hq1) * D;
        #pragma unroll
        for (int t = 0; t < 16; ++t) {
          const int col = t * 8 + 2 * tid_in_grp;
          const __nv_bfloat162 gv = *reinterpret_cast<const __nv_bfloat162*>(&g1[col]);
          *reinterpret_cast<u32_t*>(&dst1[col]) =
              paged_tc_gate_pack_bf16x2(accO[t][2] * inv_l1, accO[t][3] * inv_l1, gv);
        }
      } else {
        #pragma unroll
        for (int t = 0; t < 16; ++t) {
          *reinterpret_cast<u32_t*>(&dst1[t * 8 + 2 * tid_in_grp]) =
              paged_tc_pack_bf16x2(accO[t][2] * inv_l1, accO[t][3] * inv_l1);
        }
      }
    }
  } else {
    if (valid_f0) {
      const i64_t slot0 = ws_lane_base +
          (static_cast<i64_t>(row0) * num_q_heads + hq0) * splits + split;
      if (tid_in_grp == 0) {
        stats[slot0 * 2 + 0] =
            (l_row0 > 0.0f) ? (m_row0 * kLn2) : paged_neg_inf();
        stats[slot0 * 2 + 1] = l_row0;
      }
      float* part0 = workspace + slot0 * D;
      #pragma unroll
      for (int t = 0; t < 16; ++t) {
        *reinterpret_cast<float2*>(&part0[t * 8 + 2 * tid_in_grp]) =
            make_float2(accO[t][0], accO[t][1]);
      }
    }
    if (valid_f1) {
      const i64_t slot1 = ws_lane_base +
          (static_cast<i64_t>(row1) * num_q_heads + hq1) * splits + split;
      if (tid_in_grp == 0) {
        stats[slot1 * 2 + 0] =
            (l_row1 > 0.0f) ? (m_row1 * kLn2) : paged_neg_inf();
        stats[slot1 * 2 + 1] = l_row1;
      }
      float* part1 = workspace + slot1 * D;
      #pragma unroll
      for (int t = 0; t < 16; ++t) {
        *reinterpret_cast<float2*>(&part1[t * 8 + 2 * tid_in_grp]) =
            make_float2(accO[t][2], accO[t][3]);
      }
    }
  }
#else
  (void)Q; (void)k_pool_raw; (void)v_pool_raw; (void)k_scale; (void)v_scale;
  (void)workspace; (void)out; (void)gate; (void)desc; (void)stats_offset;
  (void)gate_row_stride; (void)block_size; (void)num_q_heads;
  (void)num_kv_heads; (void)sliding_window; (void)num_blocks; (void)scale_log2;
#endif
}
)cuda"
R"cuda(
// =============================================================================
// Kernel 9E: Batched Multi-Lane Split-K Reduction (D=128, 128 threads/CTA)
//   Grid: dim3(total_rows, num_q_heads, 1), Block: dim3(128, 1, 1)
//   Lanes with `splits[l] == 1` already wrote directly in Stage 1 and return
//   immediately without touching `out`.
// =============================================================================
template <bool HasGate>
__global__ __launch_bounds__(128) void mlx_paged_prefill_reduce_multi_lane_cuda(
    const float* __restrict__ workspace,
    u16_t* __restrict__ out,
    const u16_t* __restrict__ gate,
    PagedPrefillMultiLaneDesc desc,
    i64_t stats_offset,
    i64_t gate_row_stride,
    i32_t num_q_heads) {
  constexpr i32_t kHeadSize = 128;
  constexpr i32_t kThreads = 128;
  constexpr i32_t kWarps = 4;
  __shared__ float s_weights[128];
  __shared__ float s_red[kWarps];
  __shared__ float s_max_val;
  __shared__ float s_sum_val;

  const i32_t global_row = static_cast<i32_t>(blockIdx.x);
  const i32_t q_head = static_cast<i32_t>(blockIdx.y);
  const i32_t tid = static_cast<i32_t>(threadIdx.x);
  const i32_t warp_id = tid >> 5;
  const i32_t lane_id = tid & 31;
  if (global_row >= desc.total_rows || q_head >= num_q_heads) {
    return;
  }

  int lane_idx = 0;
  #pragma unroll
  for (int l = 0; l < 8; ++l) {
    if (l < desc.num_lanes && global_row >= desc.out_row_offset[l]) {
      lane_idx = l;
    }
  }
  const i32_t splits = desc.splits[lane_idx];
  if (splits <= 1) {
    return;
  }

  const i32_t row_in_lane = global_row - desc.out_row_offset[lane_idx];
  const float* stats = workspace + stats_offset;
  const i64_t base_split =
      static_cast<i64_t>(desc.ws_row_offset[lane_idx]) * num_q_heads +
      (static_cast<i64_t>(row_in_lane) * num_q_heads + q_head) * splits;

  float local_max = paged_neg_inf();
  for (i32_t sp = tid; sp < splits; sp += kThreads) {
    local_max = paged_nan_prop_max(local_max, stats[(base_split + sp) * 2 + 0]);
  }
  local_max = paged_warp_nan_prop_max(local_max);
  if (lane_id == 0) {
    s_red[warp_id] = local_max;
  }
  __syncthreads();
  if (warp_id == 0) {
    float wm = (lane_id < kWarps) ? s_red[lane_id] : paged_neg_inf();
    wm = paged_nan_prop_max(wm, __shfl_xor_sync(0xffffffffu, wm, 2));
    wm = paged_nan_prop_max(wm, __shfl_xor_sync(0xffffffffu, wm, 1));
    if (lane_id == 0) {
      s_max_val = wm;
    }
  }
  __syncthreads();
  const float global_max = s_max_val;

  float local_den = 0.0f;
  for (i32_t sp = tid; sp < splits; sp += kThreads) {
    const float m = stats[(base_split + sp) * 2 + 0];
    const float e = stats[(base_split + sp) * 2 + 1];
    const float w = (e != 0.0f) ? expf(m - global_max) : 0.0f;
    s_weights[sp] = w;
    local_den = fmaf(e, w, local_den);
  }
  local_den = paged_warp_sum(local_den);
  if (lane_id == 0) {
    s_red[warp_id] = local_den;
  }
  __syncthreads();
  if (warp_id == 0) {
    float ws = (lane_id < kWarps) ? s_red[lane_id] : 0.0f;
    ws += __shfl_xor_sync(0xffffffffu, ws, 2);
    ws += __shfl_xor_sync(0xffffffffu, ws, 1);
    if (lane_id == 0) {
      s_sum_val = ws;
    }
  }
  __syncthreads();
  const float den = s_sum_val;

  u16_t* row_out =
      out + (static_cast<i64_t>(global_row) * num_q_heads + q_head) * kHeadSize;
  const u16_t* g_row = HasGate
      ? (gate + static_cast<i64_t>(global_row) * gate_row_stride +
         static_cast<i64_t>(q_head) * kHeadSize)
      : nullptr;
  float num = 0.0f;
  const i64_t part_base = base_split * kHeadSize + tid;
  for (i32_t sp = 0; sp < splits; ++sp) {
    const float w = s_weights[sp];
    if (w != 0.0f) {
      num = fmaf(workspace[part_base + static_cast<i64_t>(sp) * kHeadSize], w, num);
    }
  }
  const float val = (den == 0.0f) ? 0.0f : (num / den);
  if constexpr (HasGate) {
    row_out[tid] = paged_gate_bf16_scalar(val, g_row[tid]);
  } else {
    row_out[tid] = paged_f32_to_bf16(val);
  }
}
)cuda"
R"cuda(
// =============================================================================
// Kernel 10: Fused QK-Norm + Partial NeoX RoPE + Paged KV Write (D=256)
//   One warp (32 lanes x 8 elems) per (token, head_role):
//     head_role in [0, Hq):                 Q RMSNorm + RoPE -> q_out [T, Hq, 256]
//     head_role in [Hq, Hq + Hkv):          K RMSNorm + RoPE -> k_pool (+ k_scale)
//     head_role in [Hq + Hkv, Hq + 2*Hkv):  V copy / quant   -> v_pool (+ v_scale)
//   KvMode:
//     0 = INT8 KTM  (K [nb, Hkv, bs, 256],   V [nb, Hkv, 256, bs])
//     1 = BF16 vLLM (K [nb, Hkv, 32, bs, 8], V [nb, Hkv, 256, bs])
//     2 = BF16 VT   (K [nb, Hkv, bs, 256],   V [nb, Hkv, bs, 256])
//     3 = INT8 vLLM (K [nb, Hkv, 16, bs, 16],V [nb, Hkv, 256, bs])
//     4 = INT8 VT   (K [nb, Hkv, bs, 256],   V [nb, Hkv, bs, 256])
//   WIsF32: false = BF16 norm weights (with BF16 intermediate rounding),
//           true  = FP32 norm weights (PreciseF32, no intermediate rounding).
// Grid:  dim3((total_warps + warps_per_cta - 1) / warps_per_cta, 1, 1)
// Block: dim3(warps_per_cta * 32, 1, 1), warps_per_cta in {1, 4}
// =============================================================================
__device__ __forceinline__ void paged_load8_bf16_f32(
    const nv_bfloat16* src_row, i32_t lane, float out[8]) {
  const u64_t addr = reinterpret_cast<u64_t>(src_row);
  if ((addr & 15ull) == 0) {
    const uint4 v = reinterpret_cast<const uint4*>(src_row)[lane];
    const __nv_bfloat162 b0 = *reinterpret_cast<const __nv_bfloat162*>(&v.x);
    const __nv_bfloat162 b1 = *reinterpret_cast<const __nv_bfloat162*>(&v.y);
    const __nv_bfloat162 b2 = *reinterpret_cast<const __nv_bfloat162*>(&v.z);
    const __nv_bfloat162 b3 = *reinterpret_cast<const __nv_bfloat162*>(&v.w);
    out[0] = __low2float(b0); out[1] = __high2float(b0);
    out[2] = __low2float(b1); out[3] = __high2float(b1);
    out[4] = __low2float(b2); out[5] = __high2float(b2);
    out[6] = __low2float(b3); out[7] = __high2float(b3);
  } else if ((addr & 3ull) == 0) {
    const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(src_row) + lane * 4;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      const __nv_bfloat162 bj = p2[j];
      out[2 * j] = __low2float(bj);
      out[2 * j + 1] = __high2float(bj);
    }
  } else {
    const i32_t d0 = lane << 3;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      out[j] = __bfloat162float(src_row[d0 + j]);
    }
  }
}

__device__ __forceinline__ uint4 paged_pack8_bf16_u4(const nv_bfloat16 v[8]) {
  const __nv_bfloat162 b0 = __halves2bfloat162(v[0], v[1]);
  const __nv_bfloat162 b1 = __halves2bfloat162(v[2], v[3]);
  const __nv_bfloat162 b2 = __halves2bfloat162(v[4], v[5]);
  const __nv_bfloat162 b3 = __halves2bfloat162(v[6], v[7]);
  uint4 out;
  out.x = *reinterpret_cast<const u32_t*>(&b0);
  out.y = *reinterpret_cast<const u32_t*>(&b1);
  out.z = *reinterpret_cast<const u32_t*>(&b2);
  out.w = *reinterpret_cast<const u32_t*>(&b3);
  return out;
}

template <bool WIsF32>
__device__ __forceinline__ void paged_rmsnorm_rope_d256_warp(
    const nv_bfloat16* src_row,
    const void* norm_w,
    i32_t t,
    i32_t rope_dims,
    i32_t rope_offset,
    float log2_base,
    float rope_scale,
    float eps,
    i32_t lane,
    nv_bfloat16* s_warp_buf,
    nv_bfloat16 out_bf[8]) {
  float xf[8];
  paged_load8_bf16_f32(src_row, lane, xf);

  float sq = 0.0f;
  #pragma unroll
  for (int j = 0; j < 8; ++j) {
    sq += xf[j] * xf[j];
  }
  #pragma unroll
  for (int shift = 16; shift > 0; shift >>= 1) {
    sq += __shfl_xor_sync(0xffffffffu, sq, shift);
  }
  const float inv_rms = rsqrtf(sq * (1.0f / 256.0f) + eps);

  if constexpr (WIsF32) {
    float wf[8];
    const float* wp = reinterpret_cast<const float*>(norm_w);
    if ((reinterpret_cast<u64_t>(wp) & 15ull) == 0) {
      const float4 w0 = reinterpret_cast<const float4*>(wp)[lane * 2];
      const float4 w1 = reinterpret_cast<const float4*>(wp)[lane * 2 + 1];
      wf[0] = w0.x; wf[1] = w0.y; wf[2] = w0.z; wf[3] = w0.w;
      wf[4] = w1.x; wf[5] = w1.y; wf[6] = w1.z; wf[7] = w1.w;
    } else {
      const i32_t d0 = lane << 3;
      #pragma unroll
      for (int j = 0; j < 8; ++j) {
        wf[j] = wp[d0 + j];
      }
    }
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      out_bf[j] = __float2bfloat16_rn((xf[j] * inv_rms) * wf[j]);
    }
  } else {
    float wf[8];
    paged_load8_bf16_f32(reinterpret_cast<const nv_bfloat16*>(norm_w), lane, wf);
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      const nv_bfloat16 sc = __float2bfloat16_rn(xf[j] * inv_rms);
      out_bf[j] = __float2bfloat16_rn(wf[j] * __bfloat162float(sc));
    }
  }

  if (rope_dims > 0) {
    if ((lane << 3) < rope_dims) {
      reinterpret_cast<uint4*>(s_warp_buf)[lane] = paged_pack8_bf16_u4(out_bf);
    }
    __syncwarp();
    const i32_t half_rope = rope_dims >> 1;
    const float pos_scaled = rope_scale * static_cast<float>(rope_offset + t);
    for (i32_t p = lane; p < half_rope; p += 32) {
      const float d_frac = static_cast<float>(p) / static_cast<float>(half_rope);
      const float inv_freq = exp2f(-d_frac * log2_base);
      const float theta = pos_scaled * inv_freq;
      const float costheta = cosf(theta);
      const float sintheta = sinf(theta);
      const float rx1 = __bfloat162float(s_warp_buf[p]);
      const float rx2 = __bfloat162float(s_warp_buf[p + half_rope]);
      s_warp_buf[p] = __float2bfloat16_rn(rx1 * costheta - rx2 * sintheta);
      s_warp_buf[p + half_rope] = __float2bfloat16_rn(rx1 * sintheta + rx2 * costheta);
    }
    __syncwarp();
    if ((lane << 3) < rope_dims) {
      const nv_bfloat16* s_src = s_warp_buf + (lane << 3);
      #pragma unroll
      for (int j = 0; j < 8; ++j) {
        if ((lane << 3) + j < rope_dims) {
          out_bf[j] = s_src[j];
        }
      }
    }
  }
}

)cuda"
R"cuda(
template <int KvMode, bool WIsF32>
__global__ __launch_bounds__(128) void mlx_paged_qk_norm_rope_kv_write_d256(
    const nv_bfloat16* __restrict__ q_in,
    const nv_bfloat16* __restrict__ k_in,
    const nv_bfloat16* __restrict__ v_in,
    const void* __restrict__ q_norm_w,
    const void* __restrict__ k_norm_w,
    const i64_t* __restrict__ slot_mapping,
    nv_bfloat16* __restrict__ q_out,
    void* __restrict__ k_pool_raw,
    void* __restrict__ v_pool_raw,
    float* __restrict__ k_scale,
    float* __restrict__ v_scale,
    i32_t num_tokens,
    i32_t num_q_heads,
    i32_t num_kv_heads,
    i32_t block_size,
    i32_t rope_dims,
    i32_t rope_offset,
    float eps,
    float log2_base,
    float rope_scale,
    i64_t q_st,
    i64_t q_sh,
    i64_t k_st,
    i64_t k_sh,
    i64_t v_st,
    i64_t v_sh) {
  __shared__ alignas(16) nv_bfloat16 s_buf[4][256];

  const i32_t total_roles = num_q_heads + 2 * num_kv_heads;
  const i64_t total_warps =
      static_cast<i64_t>(num_tokens) * static_cast<i64_t>(total_roles);
  const i32_t warp_in_cta = static_cast<i32_t>(threadIdx.x >> 5);
  const i32_t lane = static_cast<i32_t>(threadIdx.x & 31);
  const i64_t warp_global =
      static_cast<i64_t>(blockIdx.x) * static_cast<i64_t>(blockDim.x >> 5) +
      static_cast<i64_t>(warp_in_cta);
  if (warp_global >= total_warps) {
    return;
  }

  const i32_t t = static_cast<i32_t>(warp_global / total_roles);
  const i32_t role = static_cast<i32_t>(warp_global % total_roles);

  if (role < num_q_heads) {
    const i32_t hq = role;
    const nv_bfloat16* src_row =
        q_in + static_cast<i64_t>(t) * q_st + static_cast<i64_t>(hq) * q_sh;
    nv_bfloat16 q_rot[8];
    paged_rmsnorm_rope_d256_warp<WIsF32>(
        src_row, q_norm_w, t, rope_dims, rope_offset, log2_base, rope_scale,
        eps, lane, s_buf[warp_in_cta], q_rot);
    nv_bfloat16* dst_row =
        q_out + (static_cast<i64_t>(t) * num_q_heads + hq) * 256LL;
    reinterpret_cast<uint4*>(dst_row)[lane] = paged_pack8_bf16_u4(q_rot);
    return;
  }

  const i64_t slot = slot_mapping[t];
  if (slot < 0) {
    return;
  }
  const i64_t block_idx = slot / block_size;
  const i64_t block_offset = slot % block_size;

  const bool is_v = (role >= num_q_heads + num_kv_heads);
  const i32_t hkv = is_v ? (role - num_q_heads - num_kv_heads) : (role - num_q_heads);
  const i64_t bh = block_idx * num_kv_heads + hkv;
  const i64_t scale_idx = bh * block_size + block_offset;

  constexpr bool kIsInt8 = (KvMode == 0 || KvMode == 3 || KvMode == 4);

  if (!is_v) {
    const nv_bfloat16* src_row =
        k_in + static_cast<i64_t>(t) * k_st + static_cast<i64_t>(hkv) * k_sh;
    nv_bfloat16 k_rot[8];
    paged_rmsnorm_rope_d256_warp<WIsF32>(
        src_row, k_norm_w, t, rope_dims, rope_offset, log2_base, rope_scale,
        eps, lane, s_buf[warp_in_cta], k_rot);

    if constexpr (kIsInt8) {
      float vf[8];
      float local_max = 0.0f;
      #pragma unroll
      for (int j = 0; j < 8; ++j) {
        vf[j] = __bfloat162float(k_rot[j]);
        local_max = paged_nan_prop_max(local_max, fabsf(vf[j]));
      }
      const float maximum = paged_warp_nan_prop_max(local_max);
      const float scale = (maximum == 0.0f) ? 0.0f : __fdiv_rn(maximum, 127.0f);
      const float inv = (maximum == 0.0f) ? 0.0f : __fdiv_rn(127.0f, maximum);
      i8_t q[8];
      #pragma unroll
      for (int j = 0; j < 8; ++j) {
        q[j] = static_cast<i8_t>(
            (maximum == 0.0f) ? 0 : paged_clamp_i8_q(vf[j] * inv));
      }
      uint2 packed;
      packed.x = paged_pack_i8x4(q[0], q[1], q[2], q[3]);
      packed.y = paged_pack_i8x4(q[4], q[5], q[6], q[7]);
      i8_t* k_pool = reinterpret_cast<i8_t*>(k_pool_raw);
      if constexpr (KvMode == 3) {
        const i32_t x_idx = lane >> 1;
        const i32_t half = lane & 1;
        *reinterpret_cast<uint2*>(
            k_pool + ((bh * 16LL + x_idx) * block_size + block_offset) * 16LL +
            half * 8LL) = packed;
      } else {
        // KvMode == 0 (INT8 KTM) or KvMode == 4 (INT8 VT)
        reinterpret_cast<uint2*>(k_pool + scale_idx * 256LL)[lane] = packed;
      }
      if (lane == 0) {
        k_scale[scale_idx] = scale;
      }
    } else {
      const uint4 packed = paged_pack8_bf16_u4(k_rot);
      uint4* k_pool_u4 = reinterpret_cast<uint4*>(k_pool_raw);
      if constexpr (KvMode == 1) {
        // BF16 vLLM: [nb, Hkv, 32, bs, 8]
        k_pool_u4[(bh * 32LL + lane) * block_size + block_offset] = packed;
      } else {
        // KvMode == 2 (BF16 VT): [nb, Hkv, bs, 256]
        k_pool_u4[scale_idx * 32LL + lane] = packed;
      }
    }
  } else {
    const nv_bfloat16* src_row =
        v_in + static_cast<i64_t>(t) * v_st + static_cast<i64_t>(hkv) * v_sh;
    if constexpr (kIsInt8) {
      float vf[8];
      paged_load8_bf16_f32(src_row, lane, vf);
      float local_max = 0.0f;
      #pragma unroll
      for (int j = 0; j < 8; ++j) {
        local_max = paged_nan_prop_max(local_max, fabsf(vf[j]));
      }
      const float maximum = paged_warp_nan_prop_max(local_max);
      const float scale = (maximum == 0.0f) ? 0.0f : __fdiv_rn(maximum, 127.0f);
      const float inv = (maximum == 0.0f) ? 0.0f : __fdiv_rn(127.0f, maximum);
      i8_t q[8];
      #pragma unroll
      for (int j = 0; j < 8; ++j) {
        q[j] = static_cast<i8_t>(
            (maximum == 0.0f) ? 0 : paged_clamp_i8_q(vf[j] * inv));
      }
      i8_t* v_pool = reinterpret_cast<i8_t*>(v_pool_raw);
      if constexpr (KvMode == 4) {
        // INT8 VT: [nb, Hkv, bs, 256]
        uint2 packed;
        packed.x = paged_pack_i8x4(q[0], q[1], q[2], q[3]);
        packed.y = paged_pack_i8x4(q[4], q[5], q[6], q[7]);
        reinterpret_cast<uint2*>(v_pool + scale_idx * 256LL)[lane] = packed;
      } else {
        // KvMode == 0 (INT8 KTM) or KvMode == 3 (INT8 vLLM): [nb, Hkv, 256, bs]
        const i64_t v_base =
            (bh * 256LL + static_cast<i64_t>(lane << 3)) * block_size +
            block_offset;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
          v_pool[v_base + static_cast<i64_t>(j) * block_size] = q[j];
        }
      }
      if (lane == 0) {
        v_scale[scale_idx] = scale;
      }
    } else {
      uint4 raw;
      if ((reinterpret_cast<u64_t>(src_row) & 15ull) == 0) {
        raw = reinterpret_cast<const uint4*>(src_row)[lane];
      } else {
        nv_bfloat16 vtmp[8];
        const i32_t d0 = lane << 3;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
          vtmp[j] = src_row[d0 + j];
        }
        raw = paged_pack8_bf16_u4(vtmp);
      }
      if constexpr (KvMode == 2) {
        // BF16 VT: [nb, Hkv, bs, 256]
        reinterpret_cast<uint4*>(v_pool_raw)[scale_idx * 32LL + lane] = raw;
      } else {
        // KvMode == 1 (BF16 vLLM): [nb, Hkv, 256, bs]
        u16_t* v_pool = reinterpret_cast<u16_t*>(v_pool_raw);
        const i64_t v_base =
            (bh * 256LL + static_cast<i64_t>(lane << 3)) * block_size +
            block_offset;
        v_pool[v_base + 0LL * block_size] = static_cast<u16_t>(raw.x & 0xffffu);
        v_pool[v_base + 1LL * block_size] = static_cast<u16_t>(raw.x >> 16);
        v_pool[v_base + 2LL * block_size] = static_cast<u16_t>(raw.y & 0xffffu);
        v_pool[v_base + 3LL * block_size] = static_cast<u16_t>(raw.y >> 16);
        v_pool[v_base + 4LL * block_size] = static_cast<u16_t>(raw.z & 0xffffu);
        v_pool[v_base + 5LL * block_size] = static_cast<u16_t>(raw.z >> 16);
        v_pool[v_base + 6LL * block_size] = static_cast<u16_t>(raw.w & 0xffffu);
        v_pool[v_base + 7LL * block_size] = static_cast<u16_t>(raw.w >> 16);
      }
    }
  }
}
)cuda"
R"cuda(
// =============================================================================
// Kernel 11: Muse-Glimmer 1.5 Fused QK-Norm + Optional RoPE + q_staged +
//            vLLM Paged KV Write (D = 128, BF16 vLLM or INT8 vLLM)
//   One warp (32 lanes x 4 elems = 128 dims) per head work-item, 4 warps/CTA.
//   Weightless RMSNorm (scaled by bfloat(q_scale) for Q, 1.0 for K) + optional
//   interleaved (traditional) or NeoX half-split RoPE at per-row `offsets[t]`.
//   Writes contiguous row-major `q_staged [T, H_q, 128]` BF16 and in-place
//   vLLM K/V pools (+ INT8 scales).
// Grid:  dim3((total_warps + warps_per_cta - 1) / warps_per_cta, 1, 1)
// Block: dim3(warps_per_cta * 32, 1, 1), warps_per_cta in {1, 4}
// =============================================================================
__device__ __forceinline__ void muse_load4_bf16_f32(
    const nv_bfloat16* src_row, i32_t lane, float out[4]) {
  const u64_t addr = reinterpret_cast<u64_t>(src_row);
  if ((addr & 7ull) == 0) {
    const uint2 v = reinterpret_cast<const uint2*>(src_row)[lane];
    const __nv_bfloat162 b0 = *reinterpret_cast<const __nv_bfloat162*>(&v.x);
    const __nv_bfloat162 b1 = *reinterpret_cast<const __nv_bfloat162*>(&v.y);
    out[0] = __low2float(b0);
    out[1] = __high2float(b0);
    out[2] = __low2float(b1);
    out[3] = __high2float(b1);
  } else {
    const i32_t d0 = lane << 2;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      out[j] = __bfloat162float(src_row[d0 + j]);
    }
  }
}

__device__ __forceinline__ uint2 muse_pack4_bf16_u2(const nv_bfloat16 v[4]) {
  const __nv_bfloat162 b0 = __halves2bfloat162(v[0], v[1]);
  const __nv_bfloat162 b1 = __halves2bfloat162(v[2], v[3]);
  uint2 out;
  out.x = *reinterpret_cast<const u32_t*>(&b0);
  out.y = *reinterpret_cast<const u32_t*>(&b1);
  return out;
}

__device__ __forceinline__ void muse_rmsnorm_rope_d128_warp(
    const nv_bfloat16* src_row,
    float scale_f,
    const i32_t* __restrict__ offsets,
    i32_t t,
    i32_t rope_dims,
    float log2_base,
    float rope_scale,
    float eps,
    i32_t traditional_rope,
    i32_t lane,
    nv_bfloat16* s_warp_buf,
    nv_bfloat16 out_bf[4]) {
  float xf[4];
  muse_load4_bf16_f32(src_row, lane, xf);

  float sq = xf[0] * xf[0] + xf[1] * xf[1] + xf[2] * xf[2] + xf[3] * xf[3];
  sq = paged_warp_sum(sq);
  const float inv_rms = rsqrtf(sq * (1.0f / 128.0f) + eps);
  const float scale_bf_f = __bfloat162float(__float2bfloat16_rn(scale_f));

  #pragma unroll
  for (int j = 0; j < 4; ++j) {
    const nv_bfloat16 nb = __float2bfloat16_rn(xf[j] * inv_rms);
    out_bf[j] = __float2bfloat16_rn(scale_bf_f * __bfloat162float(nb));
  }

  if (rope_dims <= 0) {
    return;
  }

  const i32_t half_rot = rope_dims >> 1;
  const float pos_scaled = rope_scale * static_cast<float>(offsets[t]);

  if (traditional_rope != 0) {
    // Interleaved pairs (2*p, 2*p+1) live in the exact same lane (out_bf[0..1], out_bf[2..3]).
    const i32_t d0 = lane << 2;
    #pragma unroll
    for (int pair = 0; pair < 2; ++pair) {
      const i32_t d_even = d0 + pair * 2;
      if (d_even < rope_dims) {
        const i32_t p = d_even >> 1;
        const float dd = __fdiv_rn(static_cast<float>(p), static_cast<float>(half_rot));
        const float inv_freq = exp2f(-dd * log2_base);
        const float theta = pos_scaled * inv_freq;
        float sintheta, costheta;
        sincosf(theta, &sintheta, &costheta);
        const float x1 = __bfloat162float(out_bf[pair * 2]);
        const float x2 = __bfloat162float(out_bf[pair * 2 + 1]);
        out_bf[pair * 2] = __float2bfloat16_rn(x1 * costheta - x2 * sintheta);
        out_bf[pair * 2 + 1] = __float2bfloat16_rn(x1 * sintheta + x2 * costheta);
      }
    }
    return;
  }

  // NeoX half-split RoPE: stage into per-warp SMEM (128 bf16 = 256 B).
  reinterpret_cast<uint2*>(s_warp_buf)[lane] = muse_pack4_bf16_u2(out_bf);
  __syncwarp();
  for (i32_t p = lane; p < half_rot; p += 32) {
    const float dd = __fdiv_rn(static_cast<float>(p), static_cast<float>(half_rot));
    const float inv_freq = exp2f(-dd * log2_base);
    const float theta = pos_scaled * inv_freq;
    float sintheta, costheta;
    sincosf(theta, &sintheta, &costheta);
    const float x1 = __bfloat162float(s_warp_buf[p]);
    const float x2 = __bfloat162float(s_warp_buf[p + half_rot]);
    s_warp_buf[p] = __float2bfloat16_rn(x1 * costheta - x2 * sintheta);
    s_warp_buf[p + half_rot] = __float2bfloat16_rn(x1 * sintheta + x2 * costheta);
  }
  __syncwarp();
  const i32_t d0 = lane << 2;
  if (d0 < rope_dims) {
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      if (d0 + j < rope_dims) {
        out_bf[j] = s_warp_buf[d0 + j];
      }
    }
  }
}

template <bool IsInt8Vllm>
__global__ __launch_bounds__(128) void mlx_muse_qkv_prep_d128_cuda(
    const nv_bfloat16* __restrict__ qkv_gate,
    const i32_t* __restrict__ offsets,
    const i64_t* __restrict__ slot_mapping,
    nv_bfloat16* __restrict__ q_staged,
    void* __restrict__ k_pool_raw,
    void* __restrict__ v_pool_raw,
    float* __restrict__ k_scale,
    float* __restrict__ v_scale,
    i32_t num_tokens,
    i64_t row_stride,
    i32_t num_q_heads,
    i32_t num_kv_heads,
    i32_t block_size,
    i64_t pool_capacity,
    float q_scale,
    float eps,
    i32_t rope_dims,
    float log2_base,
    float rope_scale,
    i32_t traditional_rope) {
  __shared__ alignas(16) nv_bfloat16 s_buf[4][128];

  const i32_t warp_in_cta = static_cast<i32_t>(threadIdx.x >> 5);
  const i32_t lane = static_cast<i32_t>(threadIdx.x & 31);
  const i64_t group_id =
      static_cast<i64_t>(blockIdx.x) * static_cast<i64_t>(blockDim.x >> 5) +
      static_cast<i64_t>(warp_in_cta);

  const i64_t q_groups = static_cast<i64_t>(num_tokens) * num_q_heads;
  const i64_t kv_groups = static_cast<i64_t>(num_tokens) * num_kv_heads;
  const i64_t q_dim = static_cast<i64_t>(num_q_heads) * 128LL;
  const i64_t kv_dim = static_cast<i64_t>(num_kv_heads) * 128LL;

  if (group_id < q_groups) {
    const i32_t t = static_cast<i32_t>(group_id / num_q_heads);
    const i32_t q_head = static_cast<i32_t>(group_id % num_q_heads);
    nv_bfloat16* dst_row = q_staged + group_id * 128LL;
    const nv_bfloat16* src_row =
        qkv_gate + static_cast<i64_t>(t) * row_stride + static_cast<i64_t>(q_head) * 128LL;
    nv_bfloat16 q_rot[4];
    muse_rmsnorm_rope_d128_warp(
        src_row, q_scale, offsets, t, rope_dims, log2_base, rope_scale, eps,
        traditional_rope, lane, s_buf[warp_in_cta], q_rot);
    reinterpret_cast<uint2*>(dst_row)[lane] = muse_pack4_bf16_u2(q_rot);
    return;
  }

  const i64_t kv_id = group_id - q_groups;
  const bool is_value = (kv_id >= kv_groups);
  const i64_t row = is_value ? (kv_id - kv_groups) : kv_id;
  if (row >= kv_groups) {
    return;
  }
  const i32_t t = static_cast<i32_t>(row / num_kv_heads);
  const i32_t kv_head = static_cast<i32_t>(row % num_kv_heads);
  const i64_t slot = slot_mapping[t];
  if (slot < 0 || slot >= pool_capacity) {
    return;
  }
  const i64_t block = slot / block_size;
  const i64_t page_token = slot % block_size;
  const i64_t bh = block * num_kv_heads + kv_head;
  const i64_t scale_idx = bh * block_size + page_token;

  if (!is_value) {
    const nv_bfloat16* src_row =
        qkv_gate + static_cast<i64_t>(t) * row_stride + q_dim +
        static_cast<i64_t>(kv_head) * 128LL;
    nv_bfloat16 k_rot[4];
    muse_rmsnorm_rope_d128_warp(
        src_row, 1.0f, offsets, t, rope_dims, log2_base, rope_scale, eps,
        traditional_rope, lane, s_buf[warp_in_cta], k_rot);
    if constexpr (IsInt8Vllm) {
      float vf[4];
      float local_max = 0.0f;
      #pragma unroll
      for (int j = 0; j < 4; ++j) {
        vf[j] = __bfloat162float(k_rot[j]);
        local_max = paged_nan_prop_max(local_max, fabsf(vf[j]));
      }
      const float maximum = paged_warp_nan_prop_max(local_max);
      const float scale = (maximum == 0.0f) ? 0.0f : __fdiv_rn(maximum, 127.0f);
      i8_t q[4];
      #pragma unroll
      for (int j = 0; j < 4; ++j) {
        q[j] = static_cast<i8_t>(
            (maximum == 0.0f) ? 0 : paged_clamp_i8_q(__fdiv_rn(vf[j] * 127.0f, maximum)));
      }
      const u32_t packed = paged_pack_i8x4(q[0], q[1], q[2], q[3]);
      i8_t* k_pool = reinterpret_cast<i8_t*>(k_pool_raw);
      const i32_t x_idx = lane >> 2;
      const i32_t sub4 = lane & 3;
      *reinterpret_cast<u32_t*>(
          k_pool + ((bh * 8LL + x_idx) * block_size + page_token) * 16LL +
          sub4 * 4LL) = packed;
      if (lane == 0) {
        k_scale[scale_idx] = scale;
      }
    } else {
      const uint2 packed = muse_pack4_bf16_u2(k_rot);
      nv_bfloat16* k_pool = reinterpret_cast<nv_bfloat16*>(k_pool_raw);
      const i32_t x_idx = lane >> 1;
      const i32_t half = lane & 1;
      *reinterpret_cast<uint2*>(
          k_pool + ((bh * 16LL + x_idx) * block_size + page_token) * 8LL +
          half * 4LL) = packed;
    }
  } else {
    const nv_bfloat16* src_row =
        qkv_gate + static_cast<i64_t>(t) * row_stride + q_dim + kv_dim +
        static_cast<i64_t>(kv_head) * 128LL;
    const i64_t v_base =
        (bh * 128LL + static_cast<i64_t>(lane << 2)) * block_size + page_token;
    if constexpr (IsInt8Vllm) {
      float vf[4];
      muse_load4_bf16_f32(src_row, lane, vf);
      float local_max = 0.0f;
      #pragma unroll
      for (int j = 0; j < 4; ++j) {
        local_max = paged_nan_prop_max(local_max, fabsf(vf[j]));
      }
      const float maximum = paged_warp_nan_prop_max(local_max);
      const float scale = (maximum == 0.0f) ? 0.0f : __fdiv_rn(maximum, 127.0f);
      i8_t* v_pool = reinterpret_cast<i8_t*>(v_pool_raw);
      #pragma unroll
      for (int j = 0; j < 4; ++j) {
        const i8_t qj = static_cast<i8_t>(
            (maximum == 0.0f) ? 0 : paged_clamp_i8_q(__fdiv_rn(vf[j] * 127.0f, maximum)));
        v_pool[v_base + static_cast<i64_t>(j) * block_size] = qj;
      }
      if (lane == 0) {
        v_scale[scale_idx] = scale;
      }
    } else {
      u16_t* v_pool = reinterpret_cast<u16_t*>(v_pool_raw);
      const u16_t* src_u16 = reinterpret_cast<const u16_t*>(src_row);
      const i32_t d0 = lane << 2;
      if ((reinterpret_cast<u64_t>(src_row) & 7ull) == 0) {
        const uint2 raw = reinterpret_cast<const uint2*>(src_row)[lane];
        v_pool[v_base + 0LL * block_size] = static_cast<u16_t>(raw.x & 0xffffu);
        v_pool[v_base + 1LL * block_size] = static_cast<u16_t>(raw.x >> 16);
        v_pool[v_base + 2LL * block_size] = static_cast<u16_t>(raw.y & 0xffffu);
        v_pool[v_base + 3LL * block_size] = static_cast<u16_t>(raw.y >> 16);
      } else {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
          v_pool[v_base + static_cast<i64_t>(j) * block_size] = src_u16[d0 + j];
        }
      }
    }
  }
}
)cuda"
