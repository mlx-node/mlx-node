R"cuda(
#include <cuda_bf16.h>

// ============================================================================
// Qwen3.8-Flash-Next (qwen4_exp) Native CUDA Paged QSA Suite
// Pool Layout (LayerKVPool CudaLayerPlanes, values_token_major = true):
//   k_pool, v_pool: [num_blocks, Hkv, block_size=32, D=256] BF16 (or INT8+scale)
//   index_pool:     [num_blocks, index_rows=8, ID=128] BF16
//     (indexer_compress_ratio = 4 -> 32 / 4 = 8 index rows per 32-token page)
// ============================================================================

__device__ __forceinline__ float pqsa_exp2f(float x) {
  return ptx_ex2_approx_ftz(x);
}

// Branch-skipped online-softmax tile rescale for m16n8k16 two-row fragments.
// When `new_m <= m_row` (tile max did not exceed running max, ~90-99% of tiles),
// skips both `pqsa_exp2f` and the `accO *= alpha` loop (`alpha == 1.0f`).
// On the first non-empty tile (`l_row == 0.0f`), `accO` is already 0 so both
// `pqsa_exp2f` and `accO` rescaling are skipped, and empty/masked tiles
// (`new_m == m_row` even if `-INFINITY`) never evaluate `-INF - (-INF)` NaN.
template <int ACC_TILES>
__device__ __forceinline__ void pqsa_online_softmax_rescale(
    float new_m0,
    float new_m1,
    float local_sum0,
    float local_sum1,
    float (&accO)[ACC_TILES][4],
    float& m_row0,
    float& m_row1,
    float& l_row0,
    float& l_row1) {
  if (new_m0 > m_row0) {
    if (l_row0 > 0.0f) {
      const float alpha0 = pqsa_exp2f(m_row0 - new_m0);
#pragma unroll
      for (int t = 0; t < ACC_TILES; ++t) {
        accO[t][0] *= alpha0;
        accO[t][1] *= alpha0;
      }
      l_row0 = fmaf(l_row0, alpha0, local_sum0);
    } else {
      l_row0 = local_sum0;
    }
    m_row0 = new_m0;
  } else {
    l_row0 += local_sum0;
  }
  if (new_m1 > m_row1) {
    if (l_row1 > 0.0f) {
      const float alpha1 = pqsa_exp2f(m_row1 - new_m1);
#pragma unroll
      for (int t = 0; t < ACC_TILES; ++t) {
        accO[t][2] *= alpha1;
        accO[t][3] *= alpha1;
      }
      l_row1 = fmaf(l_row1, alpha1, local_sum1);
    } else {
      l_row1 = local_sum1;
    }
    m_row1 = new_m1;
  } else {
    l_row1 += local_sum1;
  }
}

__device__ __forceinline__ void pqsa_mma_m16n8k16_bf16(
    float& d0, float& d1, float& d2, float& d3,
    unsigned int a0, unsigned int a1, unsigned int a2, unsigned int a3,
    unsigned int b0, unsigned int b1,
    float c0, float c1, float c2, float c3) {
  ptx_mma_m16n8k16_bf16_c_v(
      d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, c0, c1, c2, c3);
}

__device__ __forceinline__ void pqsa_ldmatrix4(
    unsigned int& r0, unsigned int& r1, unsigned int& r2, unsigned int& r3,
    const void* smem_ptr) {
  ptx_ldmatrix_x4(r0, r1, r2, r3, smem_ptr);
}

__device__ __forceinline__ void pqsa_ldmatrix4_trans(
    unsigned int& r0, unsigned int& r1, unsigned int& r2, unsigned int& r3,
    const void* smem_ptr) {
  ptx_ldmatrix_x4_trans(r0, r1, r2, r3, smem_ptr);
}

__device__ __forceinline__ void pqsa_cp16(
    void* smem_ptr, const void* glob_ptr) {
  ptx_cp_async16_cg(smem_ptr, glob_ptr);
}

__device__ __forceinline__ void pqsa_cp16_zfill(
    void* smem_ptr, const void* glob_ptr, bool pred) {
  ptx_cp_async16_cg_zfill(smem_ptr, glob_ptr, pred);
}

__device__ __forceinline__ int pqsa_swiz256(int row, int c8) {
  return row * 256 + ((c8 ^ (row & 7)) << 3);
}

__device__ __forceinline__ int pqsa_swiz128(int row, int c8) {
  return row * 128 + ((c8 ^ (row & 7)) << 3);
}

__device__ __forceinline__ unsigned int pqsa_pack_bf16x2(float lo, float hi) {
  __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
  return *reinterpret_cast<const unsigned int*>(&v);
}

// Bit-exact match to mlx_sigmoid_mul_cuda_kernel<nv_bfloat16>:
// out = bf16(f32(bf16(a)) * f32(bf16(sigmoid_f32(f32(g)))))
__device__ __forceinline__ unsigned int pqsa_gate_pack_bf16x2(
    float a0, float a1, const nv_bfloat16* __restrict__ g_ptr) {
  const __nv_bfloat162 gv = *reinterpret_cast<const __nv_bfloat162*>(g_ptr);
  const float2 gf = __bfloat1622float2(gv);
  const float y0 = 1.0f / (1.0f + expf(fabsf(gf.x)));
  const float y1 = 1.0f / (1.0f + expf(fabsf(gf.y)));
  const __nv_bfloat162 sig = __floats2bfloat162_rn(
      gf.x < 0.0f ? y0 : (1.0f - y0),
      gf.y < 0.0f ? y1 : (1.0f - y1));
  const __nv_bfloat162 av = __floats2bfloat162_rn(a0, a1);
  const float2 af = __bfloat1622float2(av);
  const float2 sf = __bfloat1622float2(sig);
  const __nv_bfloat162 out = __floats2bfloat162_rn(af.x * sf.x, af.y * sf.y);
  return *reinterpret_cast<const unsigned int*>(&out);
}

// Monotonic order-preserving IEEE-754 float -> uint32 (handles negative, +-0,
// positive, +-inf; NaN maps to 0u).
__device__ __forceinline__ unsigned int pqsa_score_to_u32(float v) {
  if (isnan(v)) return 0u;
  unsigned int u = (v == 0.0f) ? 0u : __float_as_uint(v);
  return u ^ ((u & 0x80000000u) ? 0xffffffffu : 0x80000000u);
}

__device__ __forceinline__ unsigned int pqsa_block_excl_scan_256(
    unsigned int val, unsigned int* s_warp, int tid, unsigned int& out_total) {
  const int lane = tid & 31;
  const int warp = tid >> 5;
  unsigned int x = val;
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) {
    unsigned int up = __shfl_up_sync(0xffffffffu, x, d);
    if (lane >= d) x += up;
  }
  if (lane == 31) s_warp[warp] = x;
  __syncthreads();
  if (warp == 0) {
    unsigned int wv = (lane < 8) ? s_warp[lane] : 0u;
#pragma unroll
    for (int d = 1; d < 8; d <<= 1) {
      unsigned int up = __shfl_up_sync(0xffffffffu, wv, d);
      if (lane >= d) wv += up;
    }
    if (lane < 8) s_warp[lane] = wv;
  }
  __syncthreads();
  out_total = s_warp[7];
  const unsigned int res = ((warp > 0) ? s_warp[warp - 1] : 0u) + (x - val);
  __syncthreads();
  return res;
}

template <int NBKT>
__device__ __forceinline__ void pqsa_hist_find_thr(
    const unsigned int* hist, int need, unsigned int* s_warp,
    int* s_res, int tid, int& out_bkt, int& out_gt) {
  constexpr int PER_T = NBKT / 256;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  unsigned int local_sum = 0u;
  const int hi_start = NBKT - 1 - tid * PER_T;
#pragma unroll
  for (int i = 0; i < PER_T; ++i) {
    local_sum += hist[hi_start - i];
  }
  unsigned int x = local_sum;
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) {
    unsigned int up = __shfl_up_sync(0xffffffffu, x, d);
    if (lane >= d) x += up;
  }
  if (lane == 31) s_warp[warp] = x;
  __syncthreads();
  if (warp == 0) {
    unsigned int wv = (lane < 8) ? s_warp[lane] : 0u;
#pragma unroll
    for (int d = 1; d < 8; d <<= 1) {
      unsigned int up = __shfl_up_sync(0xffffffffu, wv, d);
      if (lane >= d) wv += up;
    }
    if (lane < 8) s_warp[lane] = wv;
  }
  __syncthreads();
  const unsigned int excl =
      ((warp > 0) ? s_warp[warp - 1] : 0u) + (x - local_sum);
  const unsigned int incl = excl + local_sum;
  if (excl < static_cast<unsigned int>(need) &&
      incl >= static_cast<unsigned int>(need)) {
    unsigned int cur = excl;
#pragma unroll
    for (int i = 0; i < PER_T; ++i) {
      const int b = hi_start - i;
      const unsigned int c = hist[b];
      if (cur + c >= static_cast<unsigned int>(need)) {
        s_res[0] = b;
        s_res[1] = static_cast<int>(cur);
        break;
      }
      cur += c;
    }
  }
  __syncthreads();
  out_bkt = s_res[0];
  out_gt = s_res[1];
}

__device__ __forceinline__ int pqsa_lower_bound(const int* arr, int n, int val) {
  int lo = 0, hi = n;
  while (lo < hi) {
    const int mid = (lo + hi) >> 1;
    if (arr[mid] < val) lo = mid + 1;
    else hi = mid;
  }
  return lo;
}

__device__ __forceinline__ bool pqsa_bsearch_exists(
    const int* arr, int n, int key) {
  if (n <= 0) return false;
  int lo = 0, hi = n;
  while (lo < hi) {
    const int mid = (lo + hi) >> 1;
    if (arr[mid] < key) lo = mid + 1;
    else hi = mid;
  }
  return (lo < n) && (arr[lo] == key);
}
)cuda"
R"cuda(
// ----------------------------------------------------------------------------
// Kernel 1: qwen4_paged_qk_norm_rope_kv_write_cuda<W_IS_F32, ROPE_MODE, IS_NVFP4>
// Fused Paged QK-Norm (optional centered weight_offset) + Leading Split-Half
// NeoX Partial RoPE (ROPE_MODE: 0=1D base, 1=YaRN inv_freq, 2=BF16 cos/sin) +
// Head-Major Q Output [1, Hq, T, 256] + In-Place KV Pool Write:
//   - IS_NVFP4 == false: BF16 VT [num_blocks, Hkv, block_size, 256]
//   - IS_NVFP4 == true:  NVFP4 VT [num_blocks, Hkv, block_size, 128] uint8
//                        + scales [num_blocks, Hkv, block_size, 16] uint8 (UE4M3)
// Supports arbitrary T >= 1, strided q_in (e.g. q_head_stride=512 straight out
// of gated qg), contiguous prefill/decode, tree verify, and multi-lane batches.
// Grid:  dim3(ceil(T * (Hq + 2 * Hkv) / warps_per_cta), 1, 1)
// Block: dim3(warps_per_cta * 32, 1, 1) (warps_per_cta = 1 or 4)
// ----------------------------------------------------------------------------
template <bool W_IS_F32, int ROPE_MODE, bool IS_NVFP4>
__global__ __launch_bounds__(128) void qwen4_paged_qk_norm_rope_kv_write_cuda(
    const nv_bfloat16* __restrict__ q_in,
    const nv_bfloat16* __restrict__ k_in,
    const nv_bfloat16* __restrict__ v_in,
    const void* __restrict__ q_norm_w,
    const void* __restrict__ k_norm_w,
    const int* __restrict__ slot_mapping,
    const int* __restrict__ positions,
    const float* __restrict__ inv_freq,
    const nv_bfloat16* __restrict__ cos_tbl,
    const nv_bfloat16* __restrict__ sin_tbl,
    nv_bfloat16* __restrict__ q_out,
    void* __restrict__ k_pool_raw,
    void* __restrict__ v_pool_raw,
    unsigned char* __restrict__ k_scales,
    unsigned char* __restrict__ v_scales,
    int T,
    int Hq,
    int Hkv,
    int block_size,
    long long pool_capacity,
    int rope_dims,
    float eps,
    float log2_base,
    float rope_scale,
    float mscale,
    float weight_offset,
    long long q_st,
    long long q_sh,
    long long k_st,
    long long k_sh,
    long long v_st,
    long long v_sh) {
  constexpr int D = 256;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp_in_cta = tid >> 5;
  const int lane = tid & 31;
  const int warps_per_cta = static_cast<int>(blockDim.x) >> 5;
  const long long global_warp =
      static_cast<long long>(blockIdx.x) * warps_per_cta + warp_in_cta;
  const int roles_per_tok = Hq + 2 * Hkv;
  const long long total_warps = static_cast<long long>(T) * roles_per_tok;
  if (global_warp >= total_warps) return;

  const int t = static_cast<int>(global_warp / roles_per_tok);
  const int role = static_cast<int>(global_warp - static_cast<long long>(t) * roles_per_tok);

  __shared__ nv_bfloat16 s_rope[4][D];

  if (role >= Hq + Hkv) {
    // Value warp: write v_in[t, hkv, :] -> v_pool[pg, hkv, off, :]
    const int slot = slot_mapping[t];
    if (slot < 0 || static_cast<long long>(slot) >= pool_capacity) return;
    const int hkv = role - (Hq + Hkv);
    const int pg = slot / block_size;
    const int off = slot - pg * block_size;
    const nv_bfloat16* v_src = v_in + (long long)t * v_st + (long long)hkv * v_sh;
    const long long row_idx = ((long long)pg * Hkv + hkv) * block_size + off;
    if constexpr (IS_NVFP4) {
      if (lane < 16) {
        float vx[16];
        const nv_bfloat16* grp_src = v_src + (lane << 4);
        if ((reinterpret_cast<unsigned long long>(v_src) & 15ull) == 0) {
          const uint4 r0 = reinterpret_cast<const uint4*>(grp_src)[0];
          const uint4 r1 = reinterpret_cast<const uint4*>(grp_src)[1];
          const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&r0);
          const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&r1);
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            const float2 f0 = __bfloat1622float2(p0[i]);
            vx[2 * i] = f0.x;
            vx[2 * i + 1] = f0.y;
            const float2 f1 = __bfloat1622float2(p1[i]);
            vx[8 + 2 * i] = f1.x;
            vx[8 + 2 * i + 1] = f1.y;
          }
        } else {
#pragma unroll
          for (int i = 0; i < 16; ++i) {
            vx[i] = __bfloat162float(grp_src[i]);
          }
        }
        uint2 packed;
        unsigned char sf_u8;
        kv_quantize_group16_nvfp4(vx, packed, sf_u8);
        unsigned char* v_dst =
            reinterpret_cast<unsigned char*>(v_pool_raw) + row_idx * 128LL;
        reinterpret_cast<uint2*>(v_dst)[lane] = packed;
        v_scales[row_idx * 16LL + lane] = sf_u8;
      }
      return;
    } else {
      nv_bfloat16* v_dst =
          reinterpret_cast<nv_bfloat16*>(v_pool_raw) + row_idx * D;
      const bool vec16 =
          (((reinterpret_cast<unsigned long long>(v_src) |
             reinterpret_cast<unsigned long long>(v_dst)) & 15ull) == 0);
      if (vec16) {
        reinterpret_cast<uint4*>(v_dst)[lane] =
            reinterpret_cast<const uint4*>(v_src)[lane];
      } else {
#pragma unroll
        for (int k = 0; k < 8; ++k) {
          const int d = lane + k * 32;
          v_dst[d] = v_src[d];
        }
      }
      return;
    }
  }

  const bool is_q = (role < Hq);
  const nv_bfloat16* src;
  nv_bfloat16* row_dst;
  const void* norm_w;
  long long k_row_idx = 0;
  if (is_q) {
    src = q_in + (long long)t * q_st + (long long)role * q_sh;
    row_dst = q_out + ((long long)role * T + t) * D;
    norm_w = q_norm_w;
  } else {
    const int slot = slot_mapping[t];
    if (slot < 0 || static_cast<long long>(slot) >= pool_capacity) return;
    const int hkv = role - Hq;
    const int pg = slot / block_size;
    const int off = slot - pg * block_size;
    k_row_idx = ((long long)pg * Hkv + hkv) * block_size + off;
    src = k_in + (long long)t * k_st + (long long)hkv * k_sh;
    if constexpr (IS_NVFP4) {
      row_dst = s_rope[warp_in_cta];
    } else {
      row_dst = reinterpret_cast<nv_bfloat16*>(k_pool_raw) + k_row_idx * D;
    }
    norm_w = k_norm_w;
  }

  float x[8];
  float sq = 0.0f;
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    const float v = __bfloat162float(src[lane + k * 32]);
    x[k] = v;
    sq += v * v;
  }
#pragma unroll
  for (int shift = 16; shift > 0; shift >>= 1) {
    sq += __shfl_xor_sync(0xffffffffu, sq, shift);
  }
  const float inv_rms = rsqrtf(sq * (1.0f / 256.0f) + eps);

  nv_bfloat16 n[8];
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    const int d = lane + k * 32;
    if constexpr (W_IS_F32) {
      const float wf = reinterpret_cast<const float*>(norm_w)[d] + weight_offset;
      n[k] = __float2bfloat16_rn((x[k] * inv_rms) * wf);
    } else {
      const float wt =
          __bfloat162float(reinterpret_cast<const nv_bfloat16*>(norm_w)[d]);
      if (weight_offset == 0.0f) {
        const nv_bfloat16 sc = __float2bfloat16_rn(x[k] * inv_rms);
        n[k] = __float2bfloat16_rn(wt * __bfloat162float(sc));
      } else {
        n[k] = __float2bfloat16_rn((x[k] * inv_rms) * (wt + weight_offset));
      }
    }
  }

  if (rope_dims == 64) {
    // Qwen4 fast path: rope_dims=64 -> half_rope=32 -> pair (lane, lane+32)
    // lives in registers n[0] & n[1] of the same lane (0 SMEM for BF16)!
    float costheta, sintheta;
    if constexpr (ROPE_MODE == 2) {
      const size_t cs_idx = static_cast<size_t>(t) * 32 + lane;
      costheta = __bfloat162float(cos_tbl[cs_idx]);
      sintheta = __bfloat162float(sin_tbl[cs_idx]);
    } else if constexpr (ROPE_MODE == 1) {
      const int pos = positions[t];
      const float theta = static_cast<float>(
          static_cast<double>(pos) * static_cast<double>(rope_scale) *
          static_cast<double>(inv_freq[lane]));
      costheta = cosf(theta) * mscale;
      sintheta = sinf(theta) * mscale;
    } else {
      const int pos = positions[t];
      const float d_frac = static_cast<float>(lane) * (1.0f / 32.0f);
      const float theta =
          (rope_scale * static_cast<float>(pos)) * exp2f(-d_frac * log2_base);
      costheta = cosf(theta);
      sintheta = sinf(theta);
    }
    const float x1 = __bfloat162float(n[0]);
    const float x2 = __bfloat162float(n[1]);
    row_dst[lane] = __float2bfloat16_rn(x1 * costheta - x2 * sintheta);
    row_dst[lane + 32] = __float2bfloat16_rn(x1 * sintheta + x2 * costheta);
#pragma unroll
    for (int k = 2; k < 8; ++k) {
      row_dst[lane + k * 32] = n[k];
    }
  } else if (rope_dims > 0) {
    nv_bfloat16* sr = s_rope[warp_in_cta];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const int d = lane + k * 32;
      if (d < rope_dims) sr[d] = n[k];
      else row_dst[d] = n[k];
    }
    __syncwarp();
    const int half_rope = rope_dims >> 1;
    int pos = 0;
    if constexpr (ROPE_MODE != 2) {
      pos = positions[t];
    }
    for (int i = lane; i < half_rope; i += 32) {
      float costheta, sintheta;
      if constexpr (ROPE_MODE == 2) {
        const size_t cs_idx = static_cast<size_t>(t) * half_rope + i;
        costheta = __bfloat162float(cos_tbl[cs_idx]);
        sintheta = __bfloat162float(sin_tbl[cs_idx]);
      } else if constexpr (ROPE_MODE == 1) {
        const float theta = static_cast<float>(
            static_cast<double>(pos) * static_cast<double>(rope_scale) *
            static_cast<double>(inv_freq[i]));
        costheta = cosf(theta) * mscale;
        sintheta = sinf(theta) * mscale;
      } else {
        const float d_frac =
            static_cast<float>(i) / static_cast<float>(half_rope);
        const float theta =
            (rope_scale * static_cast<float>(pos)) * exp2f(-d_frac * log2_base);
        costheta = cosf(theta);
        sintheta = sinf(theta);
      }
      const float x1 = __bfloat162float(sr[i]);
      const float x2 = __bfloat162float(sr[i + half_rope]);
      row_dst[i] = __float2bfloat16_rn(x1 * costheta - x2 * sintheta);
      row_dst[i + half_rope] = __float2bfloat16_rn(x1 * sintheta + x2 * costheta);
    }
  } else {
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      row_dst[lane + k * 32] = n[k];
    }
  }

  if constexpr (IS_NVFP4) {
    if (!is_q) {
      __syncwarp();
      if (lane < 16) {
        const nv_bfloat16* sr = s_rope[warp_in_cta] + (lane << 4);
        float kx[16];
#pragma unroll
        for (int i = 0; i < 16; ++i) {
          kx[i] = __bfloat162float(sr[i]);
        }
        uint2 packed;
        unsigned char sf_u8;
        kv_quantize_group16_nvfp4(kx, packed, sf_u8);
        unsigned char* k_dst =
            reinterpret_cast<unsigned char*>(k_pool_raw) + k_row_idx * 128LL;
        reinterpret_cast<uint2*>(k_dst)[lane] = packed;
        k_scales[k_row_idx * 16LL + lane] = sf_u8;
      }
    }
  }
}
)cuda"
R"cuda(
// ----------------------------------------------------------------------------
// Kernel 2: qwen4_paged_dense_prefill_d256_cuda
// Paged Causal BF16 Tensor-Core FlashAttention-2 (Br=64, Bc=32, D=256, 4 warps,
// 48 KB static SMEM, 2 CTAs/SM). Supports both base_pos == 0 and base_pos > 0.
// Since Bc == 32 == page_size, each 32-token tile reads ONE physical page
// directly from k_pool/v_pool [num_pool_blocks, Hkv, 32, 256] BF16!
// Grid:  dim3(ceil(Q_len / 64) * gqa, Hkv, 1), Block: dim3(128, 1, 1)
// ----------------------------------------------------------------------------
__device__ __forceinline__ void pqsa_load_page_kv256_unchecked(
    nv_bfloat16* dst, const nv_bfloat16* pool_base,
    int pg, int Hkv, int hkv, int num_pool_blocks, int tid) {
  const int r0 = tid >> 5;
  const int c8 = tid & 31;
  const bool page_ok = (pg >= 0 && pg < num_pool_blocks);
  if (page_ok) {
    const nv_bfloat16* gptr =
        pool_base + (((long long)pg * Hkv + hkv) * 32 + r0) * 256 + c8 * 8;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      pqsa_cp16(&dst[pqsa_swiz256(r0 + i * 4, c8)], gptr);
      gptr += 4LL * 256;
    }
  } else {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      pqsa_cp16_zfill(&dst[pqsa_swiz256(r0 + i * 4, c8)], pool_base, false);
    }
  }
  ptx_cp_commit();
}

__device__ __forceinline__ void pqsa_load_page_kv256_checked(
    nv_bfloat16* dst, const nv_bfloat16* pool_base,
    int pg, int Hkv, int hkv, int num_pool_blocks,
    int k_start, int K_len, int tid) {
  const int r0 = tid >> 5;
  const int c8 = tid & 31;
  const bool page_ok = (pg >= 0 && pg < num_pool_blocks);
  const nv_bfloat16* page_ptr =
      page_ok ? (pool_base + ((long long)pg * Hkv + hkv) * 32 * 256) : pool_base;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int r = r0 + i * 4;
    const bool ok = page_ok && (k_start + r < K_len);
    const nv_bfloat16* gptr = ok ? (page_ptr + (long long)r * 256 + c8 * 8) : pool_base;
    pqsa_cp16_zfill(&dst[pqsa_swiz256(r, c8)], gptr, ok);
  }
  ptx_cp_commit();
}

__device__ __forceinline__ void pqsa_load_page_kv256_nvfp4_unchecked(
    nv_bfloat16* dst, const void* pool_base, const unsigned char* scales_base,
    int pg, int Hkv, int hkv, int num_pool_blocks, int tid) {
  const int r0 = tid >> 4;
  const int g = tid & 15;
  const bool page_ok = (pg >= 0 && pg < num_pool_blocks);
  const long long page_row = page_ok ? (((long long)pg * Hkv + hkv) * 32LL) : 0LL;
  const uint2* p_u2 = reinterpret_cast<const uint2*>(pool_base);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int r = r0 + i * 8;
    uint4 lo = make_uint4(0u, 0u, 0u, 0u);
    uint4 hi = make_uint4(0u, 0u, 0u, 0u);
    if (page_ok) {
      const long long g_off = (page_row + r) * 16LL + g;
      kv_dequant_group16_nvfp4_to_bf16_u4x2(
          __ldg(p_u2 + g_off), __ldg(scales_base + g_off), lo, hi);
    }
    *reinterpret_cast<uint4*>(&dst[pqsa_swiz256(r, g * 2)]) = lo;
    *reinterpret_cast<uint4*>(&dst[pqsa_swiz256(r, g * 2 + 1)]) = hi;
  }
}

__device__ __forceinline__ void pqsa_load_page_kv256_nvfp4_checked(
    nv_bfloat16* dst, const void* pool_base, const unsigned char* scales_base,
    int pg, int Hkv, int hkv, int num_pool_blocks,
    int k_start, int K_len, int tid) {
  const int r0 = tid >> 4;
  const int g = tid & 15;
  const bool page_ok = (pg >= 0 && pg < num_pool_blocks);
  const long long page_row = page_ok ? (((long long)pg * Hkv + hkv) * 32LL) : 0LL;
  const uint2* p_u2 = reinterpret_cast<const uint2*>(pool_base);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int r = r0 + i * 8;
    const bool ok = page_ok && (k_start + r < K_len);
    uint4 lo = make_uint4(0u, 0u, 0u, 0u);
    uint4 hi = make_uint4(0u, 0u, 0u, 0u);
    if (ok) {
      const long long g_off = (page_row + r) * 16LL + g;
      kv_dequant_group16_nvfp4_to_bf16_u4x2(
          __ldg(p_u2 + g_off), __ldg(scales_base + g_off), lo, hi);
    }
    *reinterpret_cast<uint4*>(&dst[pqsa_swiz256(r, g * 2)]) = lo;
    *reinterpret_cast<uint4*>(&dst[pqsa_swiz256(r, g * 2 + 1)]) = hi;
  }
}

template <bool IS_NVFP4, bool FUSED_GATE>
__global__ __launch_bounds__(128, 2) void qwen4_paged_dense_prefill_d256_cuda(
    const nv_bfloat16* __restrict__ Q,
    const void* __restrict__ k_pool,
    const void* __restrict__ v_pool,
    const unsigned char* __restrict__ k_scales,
    const unsigned char* __restrict__ v_scales,
    const int* __restrict__ block_table,
    const nv_bfloat16* __restrict__ qg,
    nv_bfloat16* __restrict__ O,
    int Hkv,
    int gqa,
    int Q_len,
    int base_pos,
    int max_pages,
    int num_pool_blocks,
    float scale_log2,
    long long qg_st,
    long long qg_sh) {
  constexpr int BR = 64;
  constexpr int BC = 32;
  constexpr int D = 256;

  const int num_q_blocks = (Q_len + BR - 1) / BR;
  const int qb_rev = static_cast<int>(blockIdx.x) / gqa;
  const int gqa_idx = static_cast<int>(blockIdx.x) - qb_rev * gqa;
  const int q_block = num_q_blocks - 1 - qb_rev;
  const int hkv = static_cast<int>(blockIdx.y);
  const int hq = hkv * gqa + gqa_idx;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int group_id = lane >> 2;
  const int tid_in_grp = lane & 3;

  const int K_len = base_pos + Q_len;
  const int q_block_start = q_block * BR;
  const int q_last = min(q_block_start + BR - 1, Q_len - 1);
  const int num_tiles = (base_pos + q_last) / BC + 1;
  const int num_full_tiles = (base_pos + q_block_start + 1) / BC;

  __shared__ __align__(128) nv_bfloat16 sQ_hi[BR * 128]; // 16 KB
  __shared__ __align__(128) nv_bfloat16 sK[BC * D];      // 16 KB
  __shared__ __align__(128) nv_bfloat16 sV[BC * D];      // 16 KB

  const long long q_head_stride = (long long)Q_len * D;
  const nv_bfloat16* Q_base = Q + (long long)hq * q_head_stride;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int idx = tid + i * 128;
    const int r = idx >> 4;
    const int c8 = idx & 15;
    const int gr = q_block_start + r;
    const bool ok = (gr < Q_len);
    const nv_bfloat16* row_ptr = ok ? (Q_base + (long long)gr * D) : Q_base;
    pqsa_cp16_zfill(&sK[pqsa_swiz128(r, c8)], row_ptr + c8 * 8, ok);
    pqsa_cp16_zfill(&sQ_hi[pqsa_swiz128(r, c8)], row_ptr + (c8 + 16) * 8, ok);
  }
  ptx_cp_commit();
  ptx_cp_wait<0>();
  __syncthreads();

  unsigned int q_lo[8][4];
  const int q_ld_r = warp * 16 + (lane & 15);
  const int q_ld_c8_base = (lane >> 4) & 1;
#pragma unroll
  for (int kt = 0; kt < 8; ++kt) {
    pqsa_ldmatrix4(
        q_lo[kt][0], q_lo[kt][1], q_lo[kt][2], q_lo[kt][3],
        &sK[pqsa_swiz128(q_ld_r, q_ld_c8_base + kt * 2)]);
  }
  __syncthreads();

  auto get_pg = [&](int tile_idx) -> int {
    return (tile_idx < max_pages) ? __ldg(block_table + tile_idx) : -1;
  };

  int cur_pg = get_pg(0);
  if constexpr (IS_NVFP4) {
    if (num_full_tiles > 0) {
      pqsa_load_page_kv256_nvfp4_unchecked(
          sK, k_pool, k_scales, cur_pg, Hkv, hkv, num_pool_blocks, tid);
    } else {
      pqsa_load_page_kv256_nvfp4_checked(
          sK, k_pool, k_scales, cur_pg, Hkv, hkv, num_pool_blocks, 0, K_len, tid);
    }
  } else {
    if (num_full_tiles > 0) {
      pqsa_load_page_kv256_unchecked(
          sK, reinterpret_cast<const nv_bfloat16*>(k_pool),
          cur_pg, Hkv, hkv, num_pool_blocks, tid);
    } else {
      pqsa_load_page_kv256_checked(
          sK, reinterpret_cast<const nv_bfloat16*>(k_pool),
          cur_pg, Hkv, hkv, num_pool_blocks, 0, K_len, tid);
    }
  }

  float accO[32][4];
#pragma unroll
  for (int t = 0; t < 32; ++t) {
    accO[t][0] = 0.0f;
    accO[t][1] = 0.0f;
    accO[t][2] = 0.0f;
    accO[t][3] = 0.0f;
  }
  float m_row0 = -1e30f;
  float m_row1 = -1e30f;
  float l_row0 = 0.0f;
  float l_row1 = 0.0f;

  const int row0_abs = q_block_start + warp * 16 + group_id;
  const int row1_abs = row0_abs + 8;

  const int k_ld_r0 = ((lane >> 4) * 8) + (lane & 7);
  const int k_ld_c8_base = (lane >> 3) & 1;
  const int v_ld_r0 = lane & 15;
  const int v_ld_c8_base = (lane >> 4) & 1;
)cuda"
R"cuda(
  for (int tile = 0; tile < num_tiles; ++tile) {
    const int k_start = tile * BC;
    const int next_pg = (tile + 1 < num_tiles) ? get_pg(tile + 1) : -1;

    if constexpr (!IS_NVFP4) ptx_cp_wait<0>();
    __syncthreads();

    if constexpr (IS_NVFP4) {
      if (tile < num_full_tiles) {
        pqsa_load_page_kv256_nvfp4_unchecked(
            sV, v_pool, v_scales, cur_pg, Hkv, hkv, num_pool_blocks, tid);
      } else {
        pqsa_load_page_kv256_nvfp4_checked(
            sV, v_pool, v_scales, cur_pg, Hkv, hkv, num_pool_blocks, k_start, K_len, tid);
      }
    } else {
      if (tile < num_full_tiles) {
        pqsa_load_page_kv256_unchecked(
            sV, reinterpret_cast<const nv_bfloat16*>(v_pool),
            cur_pg, Hkv, hkv, num_pool_blocks, tid);
      } else {
        pqsa_load_page_kv256_checked(
            sV, reinterpret_cast<const nv_bfloat16*>(v_pool),
            cur_pg, Hkv, hkv, num_pool_blocks, k_start, K_len, tid);
      }
    }

    float s_acc[4][4] = {};
#pragma unroll
    for (int kt = 0; kt < 8; ++kt) {
      const int c8 = k_ld_c8_base + kt * 2;
      unsigned int b0, b1, b2, b3;
      pqsa_ldmatrix4(b0, b1, b2, b3, &sK[pqsa_swiz256(k_ld_r0, c8)]);
      pqsa_mma_m16n8k16_bf16(
          s_acc[0][0], s_acc[0][1], s_acc[0][2], s_acc[0][3],
          q_lo[kt][0], q_lo[kt][1], q_lo[kt][2], q_lo[kt][3],
          b0, b1, s_acc[0][0], s_acc[0][1], s_acc[0][2], s_acc[0][3]);
      pqsa_mma_m16n8k16_bf16(
          s_acc[1][0], s_acc[1][1], s_acc[1][2], s_acc[1][3],
          q_lo[kt][0], q_lo[kt][1], q_lo[kt][2], q_lo[kt][3],
          b2, b3, s_acc[1][0], s_acc[1][1], s_acc[1][2], s_acc[1][3]);
      pqsa_ldmatrix4(b0, b1, b2, b3, &sK[pqsa_swiz256(k_ld_r0 + 16, c8)]);
      pqsa_mma_m16n8k16_bf16(
          s_acc[2][0], s_acc[2][1], s_acc[2][2], s_acc[2][3],
          q_lo[kt][0], q_lo[kt][1], q_lo[kt][2], q_lo[kt][3],
          b0, b1, s_acc[2][0], s_acc[2][1], s_acc[2][2], s_acc[2][3]);
      pqsa_mma_m16n8k16_bf16(
          s_acc[3][0], s_acc[3][1], s_acc[3][2], s_acc[3][3],
          q_lo[kt][0], q_lo[kt][1], q_lo[kt][2], q_lo[kt][3],
          b2, b3, s_acc[3][0], s_acc[3][1], s_acc[3][2], s_acc[3][3]);
    }
#pragma unroll
    for (int kt = 0; kt < 8; ++kt) {
      unsigned int a0, a1, a2, a3;
      pqsa_ldmatrix4(
          a0, a1, a2, a3, &sQ_hi[pqsa_swiz128(q_ld_r, q_ld_c8_base + kt * 2)]);
      const int c8 = k_ld_c8_base + 16 + kt * 2;
      unsigned int b0, b1, b2, b3;
      pqsa_ldmatrix4(b0, b1, b2, b3, &sK[pqsa_swiz256(k_ld_r0, c8)]);
      pqsa_mma_m16n8k16_bf16(
          s_acc[0][0], s_acc[0][1], s_acc[0][2], s_acc[0][3],
          a0, a1, a2, a3, b0, b1,
          s_acc[0][0], s_acc[0][1], s_acc[0][2], s_acc[0][3]);
      pqsa_mma_m16n8k16_bf16(
          s_acc[1][0], s_acc[1][1], s_acc[1][2], s_acc[1][3],
          a0, a1, a2, a3, b2, b3,
          s_acc[1][0], s_acc[1][1], s_acc[1][2], s_acc[1][3]);
      pqsa_ldmatrix4(b0, b1, b2, b3, &sK[pqsa_swiz256(k_ld_r0 + 16, c8)]);
      pqsa_mma_m16n8k16_bf16(
          s_acc[2][0], s_acc[2][1], s_acc[2][2], s_acc[2][3],
          a0, a1, a2, a3, b0, b1,
          s_acc[2][0], s_acc[2][1], s_acc[2][2], s_acc[2][3]);
      pqsa_mma_m16n8k16_bf16(
          s_acc[3][0], s_acc[3][1], s_acc[3][2], s_acc[3][3],
          a0, a1, a2, a3, b2, b3,
          s_acc[3][0], s_acc[3][1], s_acc[3][2], s_acc[3][3]);
    }

    float local_max0 = -1e30f;
    float local_max1 = -1e30f;
    if (tile < num_full_tiles) {
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        s_acc[nt][0] *= scale_log2;
        s_acc[nt][1] *= scale_log2;
        s_acc[nt][2] *= scale_log2;
        s_acc[nt][3] *= scale_log2;
        local_max0 = fmaxf(local_max0, fmaxf(s_acc[nt][0], s_acc[nt][1]));
        local_max1 = fmaxf(local_max1, fmaxf(s_acc[nt][2], s_acc[nt][3]));
      }
    } else {
      const int clim0 = base_pos + ((row0_abs < Q_len) ? row0_abs : (Q_len - 1));
      const int clim1 = base_pos + ((row1_abs < Q_len) ? row1_abs : (Q_len - 1));
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const int c0 = k_start + nt * 8 + 2 * tid_in_grp;
        const int c1 = c0 + 1;
        s_acc[nt][0] = (c0 <= clim0) ? (s_acc[nt][0] * scale_log2) : -1e30f;
        s_acc[nt][1] = (c1 <= clim0) ? (s_acc[nt][1] * scale_log2) : -1e30f;
        s_acc[nt][2] = (c0 <= clim1) ? (s_acc[nt][2] * scale_log2) : -1e30f;
        s_acc[nt][3] = (c1 <= clim1) ? (s_acc[nt][3] * scale_log2) : -1e30f;
        local_max0 = fmaxf(local_max0, fmaxf(s_acc[nt][0], s_acc[nt][1]));
        local_max1 = fmaxf(local_max1, fmaxf(s_acc[nt][2], s_acc[nt][3]));
      }
    }
    local_max0 = fmaxf(local_max0, __shfl_xor_sync(0xffffffffu, local_max0, 1));
    local_max0 = fmaxf(local_max0, __shfl_xor_sync(0xffffffffu, local_max0, 2));
    local_max1 = fmaxf(local_max1, __shfl_xor_sync(0xffffffffu, local_max1, 1));
    local_max1 = fmaxf(local_max1, __shfl_xor_sync(0xffffffffu, local_max1, 2));

    const float new_m0 = fmaxf(m_row0, local_max0);
    const float new_m1 = fmaxf(m_row1, local_max1);
    const float safe_m0 = (new_m0 > -1e20f) ? new_m0 : 0.0f;
    const float safe_m1 = (new_m1 > -1e20f) ? new_m1 : 0.0f;

    float local_sum0 = 0.0f;
    float local_sum1 = 0.0f;
    unsigned int p_frag[2][4];
#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      const int nt0 = ks * 2;
      const int nt1 = ks * 2 + 1;
      const float p00 = pqsa_exp2f(s_acc[nt0][0] - safe_m0);
      const float p01 = pqsa_exp2f(s_acc[nt0][1] - safe_m0);
      const float p10 = pqsa_exp2f(s_acc[nt0][2] - safe_m1);
      const float p11 = pqsa_exp2f(s_acc[nt0][3] - safe_m1);
      const float p02 = pqsa_exp2f(s_acc[nt1][0] - safe_m0);
      const float p03 = pqsa_exp2f(s_acc[nt1][1] - safe_m0);
      const float p12 = pqsa_exp2f(s_acc[nt1][2] - safe_m1);
      const float p13 = pqsa_exp2f(s_acc[nt1][3] - safe_m1);
      local_sum0 += (p00 + p01) + (p02 + p03);
      local_sum1 += (p10 + p11) + (p12 + p13);
      p_frag[ks][0] = pqsa_pack_bf16x2(p00, p01);
      p_frag[ks][1] = pqsa_pack_bf16x2(p10, p11);
      p_frag[ks][2] = pqsa_pack_bf16x2(p02, p03);
      p_frag[ks][3] = pqsa_pack_bf16x2(p12, p13);
    }
    local_sum0 += __shfl_xor_sync(0xffffffffu, local_sum0, 1);
    local_sum0 += __shfl_xor_sync(0xffffffffu, local_sum0, 2);
    local_sum1 += __shfl_xor_sync(0xffffffffu, local_sum1, 1);
    local_sum1 += __shfl_xor_sync(0xffffffffu, local_sum1, 2);

    pqsa_online_softmax_rescale<32>(
        new_m0, new_m1, local_sum0, local_sum1,
        accO, m_row0, m_row1, l_row0, l_row1);

    if constexpr (!IS_NVFP4) ptx_cp_wait<0>();
    __syncthreads();

    if (tile + 1 < num_tiles) {
      if constexpr (IS_NVFP4) {
        if (tile + 1 < num_full_tiles) {
          pqsa_load_page_kv256_nvfp4_unchecked(
              sK, k_pool, k_scales, next_pg, Hkv, hkv, num_pool_blocks, tid);
        } else {
          pqsa_load_page_kv256_nvfp4_checked(
              sK, k_pool, k_scales, next_pg, Hkv, hkv, num_pool_blocks,
              (tile + 1) * BC, K_len, tid);
        }
      } else {
        if (tile + 1 < num_full_tiles) {
          pqsa_load_page_kv256_unchecked(
              sK, reinterpret_cast<const nv_bfloat16*>(k_pool),
              next_pg, Hkv, hkv, num_pool_blocks, tid);
        } else {
          pqsa_load_page_kv256_checked(
              sK, reinterpret_cast<const nv_bfloat16*>(k_pool),
              next_pg, Hkv, hkv, num_pool_blocks,
              (tile + 1) * BC, K_len, tid);
        }
      }
    }
    cur_pg = next_pg;

#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      const int vr = ks * 16 + v_ld_r0;
#pragma unroll
      for (int dt = 0; dt < 16; ++dt) {
        const int c8 = v_ld_c8_base + dt * 2;
        unsigned int b0, b1, b2, b3;
        pqsa_ldmatrix4_trans(b0, b1, b2, b3, &sV[pqsa_swiz256(vr, c8)]);
        const int t0 = dt * 2;
        const int t1 = dt * 2 + 1;
        pqsa_mma_m16n8k16_bf16(
            accO[t0][0], accO[t0][1], accO[t0][2], accO[t0][3],
            p_frag[ks][0], p_frag[ks][1], p_frag[ks][2], p_frag[ks][3],
            b0, b1, accO[t0][0], accO[t0][1], accO[t0][2], accO[t0][3]);
        pqsa_mma_m16n8k16_bf16(
            accO[t1][0], accO[t1][1], accO[t1][2], accO[t1][3],
            p_frag[ks][0], p_frag[ks][1], p_frag[ks][2], p_frag[ks][3],
            b2, b3, accO[t1][0], accO[t1][1], accO[t1][2], accO[t1][3]);
      }
    }
  }

  const float inv0 = (l_row0 > 0.0f) ? (1.0f / l_row0) : 0.0f;
  const float inv1 = (l_row1 > 0.0f) ? (1.0f / l_row1) : 0.0f;
  if constexpr (FUSED_GATE) {
    const long long total_hq = (long long)Hkv * gqa;
    if (row0_abs < Q_len) {
      nv_bfloat16* dst0 = O + ((long long)row0_abs * total_hq + hq) * D;
      const nv_bfloat16* g0 =
          qg + (long long)row0_abs * qg_st + (long long)hq * qg_sh + 256;
#pragma unroll
      for (int t = 0; t < 32; ++t) {
        const int col = t * 8 + 2 * tid_in_grp;
        *reinterpret_cast<unsigned int*>(&dst0[col]) =
            pqsa_gate_pack_bf16x2(accO[t][0] * inv0, accO[t][1] * inv0, g0 + col);
      }
    }
    if (row1_abs < Q_len) {
      nv_bfloat16* dst1 = O + ((long long)row1_abs * total_hq + hq) * D;
      const nv_bfloat16* g1 =
          qg + (long long)row1_abs * qg_st + (long long)hq * qg_sh + 256;
#pragma unroll
      for (int t = 0; t < 32; ++t) {
        const int col = t * 8 + 2 * tid_in_grp;
        *reinterpret_cast<unsigned int*>(&dst1[col]) =
            pqsa_gate_pack_bf16x2(accO[t][2] * inv1, accO[t][3] * inv1, g1 + col);
      }
    }
  } else {
    nv_bfloat16* O_base = O + (long long)hq * q_head_stride;
    if (row0_abs < Q_len) {
      nv_bfloat16* dst0 = O_base + (long long)row0_abs * D;
#pragma unroll
      for (int t = 0; t < 32; ++t) {
        *reinterpret_cast<unsigned int*>(&dst0[t * 8 + 2 * tid_in_grp]) =
            pqsa_pack_bf16x2(accO[t][0] * inv0, accO[t][1] * inv0);
      }
    }
    if (row1_abs < Q_len) {
      nv_bfloat16* dst1 = O_base + (long long)row1_abs * D;
#pragma unroll
      for (int t = 0; t < 32; ++t) {
        *reinterpret_cast<unsigned int*>(&dst1[t * 8 + 2 * tid_in_grp]) =
            pqsa_pack_bf16x2(accO[t][2] * inv1, accO[t][3] * inv1);
      }
    }
  }
}
)cuda"
R"cuda(
// ----------------------------------------------------------------------------
// Kernel 3A: qwen4_qsa_paged_index_score_tc_cuda (BF16 Tensor-Core Paged Scorer)
// Reads pooled K directly from index_pool [num_pool_blocks, 8, 128] BF16 via
// block_table: row = index_pool + ((size_t)block_table[gb >> 3] * 8 + (gb & 7)) * 128.
// Supports iq in [4, Q_len, 128] (iq_is_qhd == 0) or [Q_len, 4, 128] (iq_is_qhd == 1),
// and optional iw [Q_len, 4] (BF16 or FP32; unweighted 1.0 when null).
// Tile: BM=64, BN=64, 8 warps (256 thr), 48 KB SMEM, 2 CTAs/SM.
// Grid: dim3((q_cnt + 63) / 64, (max_complete + 63) / 64, 1), Block: dim3(256, 1, 1)
// (blockIdx.x = q_tile varies fastest so concurrent CTAs share index_pool K-tiles in L2!)
// ----------------------------------------------------------------------------
template <bool IDX_FP8>
__global__ __launch_bounds__(256, 2) void qwen4_qsa_paged_index_score_tc_cuda(
    const nv_bfloat16* __restrict__ iq,
    const void* __restrict__ iw,
    const void* __restrict__ index_pool,
    const int* __restrict__ block_table,
    float* __restrict__ scores,
    int Q_len,
    int q0,
    int q_cnt,
    int max_complete,
    int score_stride,
    int max_pages,
    int num_pool_blocks,
    int iq_is_qhd,
    int iw_is_f32) {
  constexpr int BM = 64;
  constexpr int BN = 64;
  constexpr int ID = 128;
  constexpr float INV_SQRT_ID = 0.08838834764831845f;

  const int q_local_base = static_cast<int>(blockIdx.x) * BM;
  const int b_base = static_cast<int>(blockIdx.y) * BN;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int warp_m = warp >> 1;
  const int warp_n = warp & 1;

  __shared__ __align__(128) nv_bfloat16 sK[BN * ID];    // 16 KB
  __shared__ __align__(128) nv_bfloat16 sQ[2][BM * ID]; // 32 KB

  const int c8 = tid & 15;
  const int r0 = tid >> 4;
  if constexpr (IDX_FP8) {
    const uint2* ip_u2 = reinterpret_cast<const uint2*>(index_pool);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int r = r0 + i * 16;
      const int gb = b_base + r;
      const int page_idx = gb >> 3;
      bool ok = (gb < max_complete) && (page_idx < max_pages);
      int pg = ok ? __ldg(block_table + page_idx) : -1;
      ok = ok && (pg >= 0) && (pg < num_pool_blocks);
      uint4 out_u4 = make_uint4(0u, 0u, 0u, 0u);
      if (ok) {
        const uint2 pk =
            __ldg(ip_u2 + (((size_t)pg * 8 + (gb & 7)) * 16) + c8);
        const __nv_bfloat162 b0 =
            kv_e4m3x2_to_bf16x2(static_cast<unsigned short>(pk.x & 0xFFFFu));
        const __nv_bfloat162 b1 =
            kv_e4m3x2_to_bf16x2(static_cast<unsigned short>(pk.x >> 16));
        const __nv_bfloat162 b2 =
            kv_e4m3x2_to_bf16x2(static_cast<unsigned short>(pk.y & 0xFFFFu));
        const __nv_bfloat162 b3 =
            kv_e4m3x2_to_bf16x2(static_cast<unsigned short>(pk.y >> 16));
        out_u4 = make_uint4(
            *reinterpret_cast<const unsigned int*>(&b0),
            *reinterpret_cast<const unsigned int*>(&b1),
            *reinterpret_cast<const unsigned int*>(&b2),
            *reinterpret_cast<const unsigned int*>(&b3));
      }
      *reinterpret_cast<uint4*>(&sK[pqsa_swiz128(r, c8)]) = out_u4;
    }
  } else {
    const nv_bfloat16* ip_bf16 = reinterpret_cast<const nv_bfloat16*>(index_pool);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int r = r0 + i * 16;
      const int gb = b_base + r;
      const int page_idx = gb >> 3;
      bool ok = (gb < max_complete) && (page_idx < max_pages);
      int pg = ok ? __ldg(block_table + page_idx) : -1;
      ok = ok && (pg >= 0) && (pg < num_pool_blocks);
      const nv_bfloat16* gp = ok
          ? (ip_bf16 + ((size_t)pg * 8 + (gb & 7)) * ID + c8 * 8)
          : ip_bf16;
      pqsa_cp16_zfill(&sK[pqsa_swiz128(r, c8)], gp, ok);
    }
  }
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int r = r0 + i * 16;
    const int ql = q_local_base + r;
    const bool ok = (ql < q_cnt);
    const size_t q_row = ok
        ? (iq_is_qhd ? ((size_t)(q0 + ql) * 4) : (size_t)(q0 + ql))
        : 0;
    const nv_bfloat16* gp = ok ? (iq + q_row * ID + c8 * 8) : iq;
    pqsa_cp16_zfill(&sQ[0][pqsa_swiz128(r, c8)], gp, ok);
  }
  ptx_cp_commit();

  float acc_sum[4][4];
#pragma unroll
  for (int nt = 0; nt < 4; ++nt) {
    acc_sum[nt][0] = 0.0f;
    acc_sum[nt][1] = 0.0f;
    acc_sum[nt][2] = 0.0f;
    acc_sum[nt][3] = 0.0f;
  }

  const int q_ld_r = warp_m * 16 + (lane & 15);
  const int q_ld_c8_base = (lane >> 4) & 1;
  const int k_ld_r0 = ((lane >> 4) * 8) + (lane & 7);
  const int k_ld_c8_base = (lane >> 3) & 1;
  const int k_n_base = warp_n * 32;
  const int group_id = lane >> 2;
  const int tid_in_grp = lane & 3;
  const int ql0 = q_local_base + warp_m * 16 + group_id;
  const int ql1 = ql0 + 8;

#pragma unroll
  for (int h = 0; h < 4; ++h) {
    const int cur = h & 1;
    const int nxt = cur ^ 1;
    ptx_cp_wait<0>();
    __syncthreads();

    if (h + 1 < 4) {
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int r = r0 + i * 16;
        const int ql = q_local_base + r;
        const bool ok = (ql < q_cnt);
        const size_t q_row = ok
            ? (iq_is_qhd
                   ? ((size_t)(q0 + ql) * 4 + (h + 1))
                   : ((size_t)(h + 1) * Q_len + (q0 + ql)))
            : 0;
        const nv_bfloat16* gp = ok ? (iq + q_row * ID + c8 * 8) : iq;
        pqsa_cp16_zfill(&sQ[nxt][pqsa_swiz128(r, c8)], gp, ok);
      }
      ptx_cp_commit();
    }

    float acc_h[4][4];
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      acc_h[nt][0] = 0.0f;
      acc_h[nt][1] = 0.0f;
      acc_h[nt][2] = 0.0f;
      acc_h[nt][3] = 0.0f;
    }
#pragma unroll
    for (int kt = 0; kt < 8; ++kt) {
      unsigned int a0, a1, a2, a3;
      pqsa_ldmatrix4(
          a0, a1, a2, a3, &sQ[cur][pqsa_swiz128(q_ld_r, q_ld_c8_base + kt * 2)]);
      const int kc8 = k_ld_c8_base + kt * 2;
      unsigned int b0, b1, b2, b3;
      pqsa_ldmatrix4(b0, b1, b2, b3, &sK[pqsa_swiz128(k_n_base + k_ld_r0, kc8)]);
      pqsa_mma_m16n8k16_bf16(
          acc_h[0][0], acc_h[0][1], acc_h[0][2], acc_h[0][3],
          a0, a1, a2, a3, b0, b1,
          acc_h[0][0], acc_h[0][1], acc_h[0][2], acc_h[0][3]);
      pqsa_mma_m16n8k16_bf16(
          acc_h[1][0], acc_h[1][1], acc_h[1][2], acc_h[1][3],
          a0, a1, a2, a3, b2, b3,
          acc_h[1][0], acc_h[1][1], acc_h[1][2], acc_h[1][3]);
      pqsa_ldmatrix4(
          b0, b1, b2, b3, &sK[pqsa_swiz128(k_n_base + 16 + k_ld_r0, kc8)]);
      pqsa_mma_m16n8k16_bf16(
          acc_h[2][0], acc_h[2][1], acc_h[2][2], acc_h[2][3],
          a0, a1, a2, a3, b0, b1,
          acc_h[2][0], acc_h[2][1], acc_h[2][2], acc_h[2][3]);
      pqsa_mma_m16n8k16_bf16(
          acc_h[3][0], acc_h[3][1], acc_h[3][2], acc_h[3][3],
          a0, a1, a2, a3, b2, b3,
          acc_h[3][0], acc_h[3][1], acc_h[3][2], acc_h[3][3]);
    }
    float w0 = 1.0f;
    float w1 = 1.0f;
    if (iw != nullptr) {
      if (ql0 < q_cnt) {
        const size_t idx0 = (size_t)(q0 + ql0) * 4 + h;
        w0 = iw_is_f32
            ? reinterpret_cast<const float*>(iw)[idx0]
            : __bfloat162float(reinterpret_cast<const nv_bfloat16*>(iw)[idx0]);
      }
      if (ql1 < q_cnt) {
        const size_t idx1 = (size_t)(q0 + ql1) * 4 + h;
        w1 = iw_is_f32
            ? reinterpret_cast<const float*>(iw)[idx1]
            : __bfloat162float(reinterpret_cast<const nv_bfloat16*>(iw)[idx1]);
      }
    }
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      acc_sum[nt][0] += w0 * fmaxf(acc_h[nt][0], 0.0f);
      acc_sum[nt][1] += w0 * fmaxf(acc_h[nt][1], 0.0f);
      acc_sum[nt][2] += w1 * fmaxf(acc_h[nt][2], 0.0f);
      acc_sum[nt][3] += w1 * fmaxf(acc_h[nt][3], 0.0f);
    }
  }

  const int col_base = b_base + k_n_base + 2 * tid_in_grp;
  if (ql0 < q_cnt) {
    float* dst0 = scores + (size_t)ql0 * score_stride;
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      const int c = col_base + nt * 8;
      if (c < score_stride) {
        *reinterpret_cast<float2*>(dst0 + c) = make_float2(
            acc_sum[nt][0] * INV_SQRT_ID, acc_sum[nt][1] * INV_SQRT_ID);
      }
    }
  }
  if (ql1 < q_cnt) {
    float* dst1 = scores + (size_t)ql1 * score_stride;
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      const int c = col_base + nt * 8;
      if (c < score_stride) {
        *reinterpret_cast<float2*>(dst1 + c) = make_float2(
            acc_sum[nt][2] * INV_SQRT_ID, acc_sum[nt][3] * INV_SQRT_ID);
      }
    }
  }
}
)cuda"
R"cuda(
// ----------------------------------------------------------------------------
// Shared 11+11+10-bit Zero-Sort Radix Top-K Helper (1 <= topk <= 512)
// Exact IEEE-754 order-preserving selection across all finite floats with
// smaller-block-index tie-breaking; emits strictly ascending block_ids.
// Requires score_stride % 4 == 0 so float4 tail reads remain in bounds.
// ----------------------------------------------------------------------------
__device__ __forceinline__ void pqsa_radix_topk_row(
    const float* __restrict__ srow,
    int complete,
    int topk,
    int* __restrict__ out_ids,
    int tid) {
  __shared__ unsigned int hist[2048];
  __shared__ unsigned int tie_u[1024];
  __shared__ int tie_b[1024];
  __shared__ int sA[512];
  __shared__ int sB[512];
  __shared__ unsigned int s_warp[8];
  __shared__ int s_res[4];

#pragma unroll
  for (int i = 0; i < 8; ++i) hist[tid + i * 256] = 0u;
  __syncthreads();

  // ReLU indexer scores produce huge numbers of exact 0.0f entries (which all
  // map to u == 0x80000000u, bkt1 == 1024). Accumulate exact +-0.0f in a
  // thread-local counter to eliminate shared-memory atomic contention on
  // hist[1024], and retain the exact zero count so spills into 0.0f emit in a
  // single pass (staying bit-exact even if tiny positive subnormals share
  // bkt1 == 1024).
  constexpr unsigned int ZERO_ORD = 0x80000000u;
  constexpr int ZERO_BKT = 1024;
  unsigned int local_zero = 0u;
  for (int b0 = 0; b0 < complete; b0 += 1024) {
    const int b = b0 + tid * 4;
    if (b + 3 < complete) {
      const float4 fv = *reinterpret_cast<const float4*>(srow + b);
      if (fv.x == 0.0f) local_zero++; else atomicAdd(&hist[pqsa_score_to_u32(fv.x) >> 21], 1u);
      if (fv.y == 0.0f) local_zero++; else atomicAdd(&hist[pqsa_score_to_u32(fv.y) >> 21], 1u);
      if (fv.z == 0.0f) local_zero++; else atomicAdd(&hist[pqsa_score_to_u32(fv.z) >> 21], 1u);
      if (fv.w == 0.0f) local_zero++; else atomicAdd(&hist[pqsa_score_to_u32(fv.w) >> 21], 1u);
    } else if (b < complete) {
      const float4 fv = *reinterpret_cast<const float4*>(srow + b);
      if (fv.x == 0.0f) local_zero++; else atomicAdd(&hist[pqsa_score_to_u32(fv.x) >> 21], 1u);
      if (b + 1 < complete) {
        if (fv.y == 0.0f) local_zero++; else atomicAdd(&hist[pqsa_score_to_u32(fv.y) >> 21], 1u);
      }
      if (b + 2 < complete) {
        if (fv.z == 0.0f) local_zero++; else atomicAdd(&hist[pqsa_score_to_u32(fv.z) >> 21], 1u);
      }
    }
  }
  const int lane = tid & 31;
  const int warp = tid >> 5;
#pragma unroll
  for (int d = 16; d > 0; d >>= 1) {
    local_zero += __shfl_down_sync(0xffffffffu, local_zero, d);
  }
  if (lane == 0) s_warp[warp] = local_zero;
  __syncthreads();
  if (tid == 0) {
    unsigned int total_zero = 0u;
#pragma unroll
    for (int w = 0; w < 8; ++w) total_zero += s_warp[w];
    s_res[2] = static_cast<int>(total_zero);
    if (total_zero > 0u) hist[ZERO_BKT] += total_zero;
  }
  __syncthreads();
  const int n_zero = s_res[2];

  int bkt1 = 0, gt1 = 0;
  pqsa_hist_find_thr<2048>(hist, topk, s_warp, s_res, tid, bkt1, gt1);
  const int n_tie1 = static_cast<int>(hist[bkt1]);
  __syncthreads();
  const int need1 = topk - gt1;
  const unsigned int b1_u = static_cast<unsigned int>(bkt1);

  const int n_sub1024 = (bkt1 == ZERO_BKT) ? (n_tie1 - n_zero) : 0;
  if (bkt1 == ZERO_BKT && need1 > n_sub1024) {
    // Threshold is exact 0.0f (u_thr == ZERO_ORD): emit all (gt1 + n_sub1024)
    // strictly positive scores plus the earliest (need1 - n_sub1024) exact
    // zero-scored blocks in one pass, avoiding the 4-pass degenerate fallback.
    const int gt_total = gt1 + n_sub1024;
    const int need_eq = need1 - n_sub1024;
    int cur_gt = 0;
    int cur_eq = 0;
    for (int b0 = 0; b0 < complete; b0 += 1024) {
      const int b = b0 + tid * 4;
      unsigned int u0 = 0u, u1 = 0u, u2 = 0u, u3 = 0u;
      const bool v0 = (b + 0 < complete), v1 = (b + 1 < complete);
      const bool v2 = (b + 2 < complete), v3 = (b + 3 < complete);
      if (v0) {
        const float4 fv = *reinterpret_cast<const float4*>(srow + b);
        u0 = pqsa_score_to_u32(fv.x);
        u1 = pqsa_score_to_u32(fv.y);
        u2 = pqsa_score_to_u32(fv.z);
        u3 = pqsa_score_to_u32(fv.w);
      }
      const bool g0 = v0 && (u0 > ZERO_ORD), g1 = v1 && (u1 > ZERO_ORD);
      const bool g2 = v2 && (u2 > ZERO_ORD), g3 = v3 && (u3 > ZERO_ORD);
      const bool e0 = v0 && (u0 == ZERO_ORD), e1 = v1 && (u1 == ZERO_ORD);
      const bool e2 = v2 && (u2 == ZERO_ORD), e3 = v3 && (u3 == ZERO_ORD);
      const unsigned int cG = (unsigned int)g0 + g1 + g2 + g3;
      const unsigned int cE = (unsigned int)e0 + e1 + e2 + e3;
      unsigned int tot_p = 0u;
      const unsigned int off_p = pqsa_block_excl_scan_256(
          (cE << 16) | cG, s_warp, tid, tot_p);
      int gb = cur_gt + static_cast<int>(off_p & 0xffffu);
      int eb = cur_eq + static_cast<int>(off_p >> 16);
      if (g0) { out_ids[gb + (eb < need_eq ? eb : need_eq)] = b + 0; gb++; }
      else if (e0) { if (eb < need_eq) out_ids[gb + eb] = b + 0; eb++; }
      if (g1) { out_ids[gb + (eb < need_eq ? eb : need_eq)] = b + 1; gb++; }
      else if (e1) { if (eb < need_eq) out_ids[gb + eb] = b + 1; eb++; }
      if (g2) { out_ids[gb + (eb < need_eq ? eb : need_eq)] = b + 2; gb++; }
      else if (e2) { if (eb < need_eq) out_ids[gb + eb] = b + 2; eb++; }
      if (g3) { out_ids[gb + (eb < need_eq ? eb : need_eq)] = b + 3; gb++; }
      else if (e3) { if (eb < need_eq) out_ids[gb + eb] = b + 3; eb++; }
      cur_gt += static_cast<int>(tot_p & 0xffffu);
      cur_eq += static_cast<int>(tot_p >> 16);
      if (cur_gt == gt_total && cur_eq >= need_eq) break;
    }
    return;
  }

  if (n_tie1 <= 1024) {
    int cur_A = 0;
    int cur_T = 0;
    for (int b0 = 0; b0 < complete; b0 += 1024) {
      const int b = b0 + tid * 4;
      unsigned int u0 = 0u, u1 = 0u, u2 = 0u, u3 = 0u;
      const bool v0 = (b + 0 < complete), v1 = (b + 1 < complete);
      const bool v2 = (b + 2 < complete), v3 = (b + 3 < complete);
      if (v0) {
        const float4 fv = *reinterpret_cast<const float4*>(srow + b);
        u0 = pqsa_score_to_u32(fv.x);
        u1 = pqsa_score_to_u32(fv.y);
        u2 = pqsa_score_to_u32(fv.z);
        u3 = pqsa_score_to_u32(fv.w);
      }
      const unsigned int k0 = u0 >> 21;
      const unsigned int k1 = u1 >> 21;
      const unsigned int k2 = u2 >> 21;
      const unsigned int k3 = u3 >> 21;
      const bool a0 = v0 && (k0 > b1_u), a1 = v1 && (k1 > b1_u);
      const bool a2 = v2 && (k2 > b1_u), a3 = v3 && (k3 > b1_u);
      const bool t0 = v0 && (k0 == b1_u), t1 = v1 && (k1 == b1_u);
      const bool t2 = v2 && (k2 == b1_u), t3 = v3 && (k3 == b1_u);
      const unsigned int cA = (unsigned int)a0 + a1 + a2 + a3;
      const unsigned int cT = (unsigned int)t0 + t1 + t2 + t3;
      unsigned int tot_pack = 0u;
      const unsigned int off_pack = pqsa_block_excl_scan_256(
          (cT << 16) | cA, s_warp, tid, tot_pack);
      int posA = cur_A + static_cast<int>(off_pack & 0xffffu);
      int posT = cur_T + static_cast<int>(off_pack >> 16);
      if (a0) sA[posA++] = b + 0;
      if (a1) sA[posA++] = b + 1;
      if (a2) sA[posA++] = b + 2;
      if (a3) sA[posA++] = b + 3;
      if (t0) { tie_u[posT] = u0; tie_b[posT] = b + 0; posT++; }
      if (t1) { tie_u[posT] = u1; tie_b[posT] = b + 1; posT++; }
      if (t2) { tie_u[posT] = u2; tie_b[posT] = b + 2; posT++; }
      if (t3) { tie_u[posT] = u3; tie_b[posT] = b + 3; posT++; }
      cur_A += static_cast<int>(tot_pack & 0xffffu);
      cur_T += static_cast<int>(tot_pack >> 16);
    }
    __syncthreads();

    if (need1 == n_tie1) {
      for (int i = tid; i < n_tie1; i += 256) sB[i] = tie_b[i];
      __syncthreads();
    } else {
#pragma unroll
      for (int i = 0; i < 8; ++i) hist[tid + i * 256] = 0u;
      __syncthreads();
      for (int i = tid; i < n_tie1; i += 256) {
        atomicAdd(&hist[(tie_u[i] >> 10) & 2047u], 1u);
      }
      __syncthreads();
      int bkt2 = 0, gt2 = 0;
      pqsa_hist_find_thr<2048>(hist, need1, s_warp, s_res, tid, bkt2, gt2);
      const int need2 = need1 - gt2;
      const unsigned int b2_u = static_cast<unsigned int>(bkt2);

#pragma unroll
      for (int i = 0; i < 4; ++i) hist[tid + i * 256] = 0u;
      __syncthreads();
      for (int i = tid; i < n_tie1; i += 256) {
        if (((tie_u[i] >> 10) & 2047u) == b2_u) {
          atomicAdd(&hist[tie_u[i] & 1023u], 1u);
        }
      }
      __syncthreads();
      int bkt3 = 0, gt3 = 0;
      pqsa_hist_find_thr<1024>(hist, need2, s_warp, s_res, tid, bkt3, gt3);
      const int need3 = need2 - gt3;
      const unsigned int u_thr =
          (b1_u << 21) | (b2_u << 10) | static_cast<unsigned int>(bkt3);

      int cur_gt = 0;
      int cur_eq = 0;
      for (int i0 = 0; i0 < n_tie1; i0 += 256) {
        const int idx = i0 + tid;
        const bool ok = (idx < n_tie1);
        const unsigned int u = ok ? tie_u[idx] : 0u;
        const bool is_gt = ok && (u > u_thr);
        const bool is_eq = ok && (u == u_thr);
        unsigned int tot_p = 0u;
        const unsigned int off_p = pqsa_block_excl_scan_256(
            ((unsigned int)is_eq << 16) | (unsigned int)is_gt,
            s_warp, tid, tot_p);
        const int gt_bef = cur_gt + static_cast<int>(off_p & 0xffffu);
        const int eq_bef = cur_eq + static_cast<int>(off_p >> 16);
        if (is_gt || (is_eq && eq_bef < need3)) {
          const int pos = gt_bef + (eq_bef < need3 ? eq_bef : need3);
          sB[pos] = tie_b[idx];
        }
        cur_gt += static_cast<int>(tot_p & 0xffffu);
        cur_eq += static_cast<int>(tot_p >> 16);
      }
      __syncthreads();
    }

    for (int i = tid; i < gt1; i += 256) {
      const int val = sA[i];
      out_ids[i + pqsa_lower_bound(sB, need1, val)] = val;
    }
    for (int j = tid; j < need1; j += 256) {
      const int val = sB[j];
      out_ids[j + pqsa_lower_bound(sA, gt1, val)] = val;
    }
    return;
  }

  // Degenerate fallback (hist[bkt1] > 1024, e.g., massive ties / all-zero ReLU)
#pragma unroll
  for (int i = 0; i < 8; ++i) hist[tid + i * 256] = 0u;
  __syncthreads();
  for (int b0 = 0; b0 < complete; b0 += 1024) {
    const int b = b0 + tid * 4;
    if (b < complete) {
      const float4 fv = *reinterpret_cast<const float4*>(srow + b);
      const unsigned int u0 = pqsa_score_to_u32(fv.x);
      if ((u0 >> 21) == b1_u) atomicAdd(&hist[(u0 >> 10) & 2047u], 1u);
      if (b + 1 < complete) {
        const unsigned int u1 = pqsa_score_to_u32(fv.y);
        if ((u1 >> 21) == b1_u) atomicAdd(&hist[(u1 >> 10) & 2047u], 1u);
      }
      if (b + 2 < complete) {
        const unsigned int u2 = pqsa_score_to_u32(fv.z);
        if ((u2 >> 21) == b1_u) atomicAdd(&hist[(u2 >> 10) & 2047u], 1u);
      }
      if (b + 3 < complete) {
        const unsigned int u3 = pqsa_score_to_u32(fv.w);
        if ((u3 >> 21) == b1_u) atomicAdd(&hist[(u3 >> 10) & 2047u], 1u);
      }
    }
  }
  __syncthreads();
  int bkt2 = 0, gt2 = 0;
  pqsa_hist_find_thr<2048>(hist, need1, s_warp, s_res, tid, bkt2, gt2);
  const int need2 = need1 - gt2;
  const unsigned int b12_u = (b1_u << 11) | static_cast<unsigned int>(bkt2);

#pragma unroll
  for (int i = 0; i < 4; ++i) hist[tid + i * 256] = 0u;
  __syncthreads();
  for (int b0 = 0; b0 < complete; b0 += 1024) {
    const int b = b0 + tid * 4;
    if (b < complete) {
      const float4 fv = *reinterpret_cast<const float4*>(srow + b);
      const unsigned int u0 = pqsa_score_to_u32(fv.x);
      if ((u0 >> 10) == b12_u) atomicAdd(&hist[u0 & 1023u], 1u);
      if (b + 1 < complete) {
        const unsigned int u1 = pqsa_score_to_u32(fv.y);
        if ((u1 >> 10) == b12_u) atomicAdd(&hist[u1 & 1023u], 1u);
      }
      if (b + 2 < complete) {
        const unsigned int u2 = pqsa_score_to_u32(fv.z);
        if ((u2 >> 10) == b12_u) atomicAdd(&hist[u2 & 1023u], 1u);
      }
      if (b + 3 < complete) {
        const unsigned int u3 = pqsa_score_to_u32(fv.w);
        if ((u3 >> 10) == b12_u) atomicAdd(&hist[u3 & 1023u], 1u);
      }
    }
  }
  __syncthreads();
  int bkt3 = 0, gt3 = 0;
  pqsa_hist_find_thr<1024>(hist, need2, s_warp, s_res, tid, bkt3, gt3);
  const int need3 = need2 - gt3;
  const unsigned int u_thr = (b12_u << 10) | static_cast<unsigned int>(bkt3);

  int cur_gt = 0;
  int cur_eq = 0;
  for (int b0 = 0; b0 < complete; b0 += 1024) {
    const int b = b0 + tid * 4;
    unsigned int u0 = 0u, u1 = 0u, u2 = 0u, u3 = 0u;
    const bool v0 = (b + 0 < complete), v1 = (b + 1 < complete);
    const bool v2 = (b + 2 < complete), v3 = (b + 3 < complete);
    if (v0) {
      const float4 fv = *reinterpret_cast<const float4*>(srow + b);
      u0 = pqsa_score_to_u32(fv.x);
      u1 = pqsa_score_to_u32(fv.y);
      u2 = pqsa_score_to_u32(fv.z);
      u3 = pqsa_score_to_u32(fv.w);
    }
    const bool g0 = v0 && (u0 > u_thr), g1 = v1 && (u1 > u_thr);
    const bool g2 = v2 && (u2 > u_thr), g3 = v3 && (u3 > u_thr);
    const bool e0 = v0 && (u0 == u_thr), e1 = v1 && (u1 == u_thr);
    const bool e2 = v2 && (u2 == u_thr), e3 = v3 && (u3 == u_thr);
    const unsigned int cG = (unsigned int)g0 + g1 + g2 + g3;
    const unsigned int cE = (unsigned int)e0 + e1 + e2 + e3;
    unsigned int tot_p = 0u;
    const unsigned int off_p = pqsa_block_excl_scan_256(
        (cE << 16) | cG, s_warp, tid, tot_p);
    int gb = cur_gt + static_cast<int>(off_p & 0xffffu);
    int eb = cur_eq + static_cast<int>(off_p >> 16);
    if (g0) { out_ids[gb + (eb < need3 ? eb : need3)] = b + 0; gb++; }
    else if (e0) { if (eb < need3) out_ids[gb + eb] = b + 0; eb++; }
    if (g1) { out_ids[gb + (eb < need3 ? eb : need3)] = b + 1; gb++; }
    else if (e1) { if (eb < need3) out_ids[gb + eb] = b + 1; eb++; }
    if (g2) { out_ids[gb + (eb < need3 ? eb : need3)] = b + 2; gb++; }
    else if (e2) { if (eb < need3) out_ids[gb + eb] = b + 2; eb++; }
    if (g3) { out_ids[gb + (eb < need3 ? eb : need3)] = b + 3; gb++; }
    else if (e3) { if (eb < need3) out_ids[gb + eb] = b + 3; eb++; }
    cur_gt += static_cast<int>(tot_p & 0xffffu);
    cur_eq += static_cast<int>(tot_p >> 16);
  }
}

// Kernel 3B: Prefill Radix Top-K (1 <= topk <= 512)
// Grid: dim3(q_cnt, 1, 1), Block: dim3(256, 1, 1)
__global__ __launch_bounds__(256, 4) void qwen4_qsa_paged_topk_radix_cuda(
    const float* __restrict__ scores,
    int* __restrict__ block_ids,
    int* __restrict__ num_selected,
    int q0,
    int num_index_blocks,
    int score_stride,
    int base_pos,
    int topk) {
  const int ql = static_cast<int>(blockIdx.x);
  const int q = q0 + ql;
  const int tid = static_cast<int>(threadIdx.x);

  int complete = (base_pos + q + 1) >> 2;
  if (complete > num_index_blocks) complete = num_index_blocks;
  if (complete < 0) complete = 0;

  int* out_ids = block_ids + (size_t)q * topk;
  if (complete <= topk) {
    for (int i = tid; i < topk; i += 256) out_ids[i] = (i < complete) ? i : -1;
    if (tid == 0) num_selected[q] = complete;
    return;
  }

  const float* srow = scores + (size_t)ql * score_stride;
  pqsa_radix_topk_row(srow, complete, topk, out_ids, tid);
  if (tid == 0) num_selected[q] = topk;
}
)cuda"
R"cuda(
// ----------------------------------------------------------------------------
// Kernel 3C: qwen4_qsa_paged_premerge_bq_cuda<BQ, MAX_TILES>
// BQ-Way Block Union + Cutoff (BQ <= 8, unsigned char per-query bitmask).
// <5, 152>: MAX_UBLK=1216, SMEM=16,372 B (4 CTAs/SM) for GQA=12.
// <8, 192>: MAX_UBLK=1536, SMEM=24,128 B (4 CTAs/SM) for GQA=8.
// Grid: dim3((Q_len + BQ - 1) / BQ, 1, 1), Block: dim3(256, 1, 1)
// ----------------------------------------------------------------------------
template <int BQ, int MAX_TILES>
__global__ __launch_bounds__(256, 4) void qwen4_qsa_paged_premerge_bq_cuda(
    const int* __restrict__ block_ids,
    const int* __restrict__ num_selected,
    int* __restrict__ tile_blks,
    unsigned int* __restrict__ tile_cmask,
    int* __restrict__ tile_counts,
    int Q_len,
    int topk,
    int max_tiles) {
  static_assert(BQ >= 1 && BQ <= 8, "BQ must fit in unsigned char bitmask");
  static_assert(MAX_TILES >= 1, "MAX_TILES must be positive");
  constexpr int MAX_UBLK = MAX_TILES * 8;
  const int qt = static_cast<int>(blockIdx.x);
  const int q_base = qt * BQ;
  const int valid_bq = min(BQ, Q_len - q_base);
  const int tid = static_cast<int>(threadIdx.x);
  const int cap_ublk = min(MAX_UBLK, max_tiles * 8);

  __shared__ int s_lists[BQ][512];
  __shared__ int s_ns[BQ];
  __shared__ int s_ublk[MAX_UBLK];
  __shared__ unsigned char s_umsk[MAX_UBLK];
  __shared__ unsigned int s_warp[8];

  if (tid < BQ) {
    s_ns[tid] = (tid < valid_bq) ? num_selected[q_base + tid] : 0;
  }
  __syncthreads();

#pragma unroll
  for (int r = 0; r < BQ; ++r) {
    const int ns_r = s_ns[r];
    if (ns_r > 0) {
      const int* src = block_ids + (size_t)(q_base + r) * topk;
      for (int i = tid; i < ns_r; i += 256) {
        s_lists[r][i] = src[i];
      }
    }
  }
  __syncthreads();

  int cur_u = 0;
#pragma unroll
  for (int r = 0; r < BQ; ++r) {
    const int ns_r = s_ns[r];
    if (ns_r <= 0) continue;
    for (int i0 = 0; i0 < ns_r; i0 += 256) {
      const int idx = i0 + tid;
      const bool valid = (idx < ns_r);
      const int blk = valid ? s_lists[r][idx] : -1;
      unsigned int mask = 0u;
      bool is_canon = false;
      if (valid && blk >= 0) {
        bool dup = false;
#pragma unroll
        for (int o = 0; o < BQ; ++o) {
          if (o < r) {
            if (pqsa_bsearch_exists(s_lists[o], s_ns[o], blk)) {
              dup = true;
              break;
            }
          }
        }
        if (!dup) {
          is_canon = true;
          mask = 1u << r;
#pragma unroll
          for (int o = 0; o < BQ; ++o) {
            if (o > r) {
              if (pqsa_bsearch_exists(s_lists[o], s_ns[o], blk)) {
                mask |= (1u << o);
              }
            }
          }
        }
      }
      unsigned int tot = 0u;
      const unsigned int off =
          pqsa_block_excl_scan_256(is_canon ? 1u : 0u, s_warp, tid, tot);
      if (cur_u + static_cast<int>(tot) > cap_ublk) {
        if (tid == 0) tile_counts[qt] = -1;
        return;
      }
      if (is_canon) {
        const int pos = cur_u + static_cast<int>(off);
        s_ublk[pos] = blk;
        s_umsk[pos] = static_cast<unsigned char>(mask);
      }
      cur_u += static_cast<int>(tot);
    }
  }
  __syncthreads();

  const int num_tiles = (cur_u + 7) >> 3;
  if (tid == 0) tile_counts[qt] = num_tiles;

  int* out_blks = tile_blks + (size_t)qt * max_tiles * 8;
  unsigned int* out_cm = tile_cmask + (size_t)qt * max_tiles * BQ;

  const int total_slots = num_tiles * 8;
  for (int base = 0; base < total_slots; base += 256) {
    const int slot = base + tid;
    const bool in_slots = (slot < total_slots);
    const bool ok = (slot < cur_u);
    const int blk = ok ? s_ublk[slot] : -1;
    const unsigned int m = ok ? static_cast<unsigned int>(s_umsk[slot]) : 0u;
    if (in_slots) out_blks[slot] = blk;

    const int s = slot & 7;
    const int t = slot >> 3;
    const unsigned int nib = 0xfu << (s * 4);
#pragma unroll
    for (int r = 0; r < BQ; ++r) {
      unsigned int cm = ((m >> r) & 1u) ? nib : 0u;
      cm |= __shfl_xor_sync(0xffffffffu, cm, 1);
      cm |= __shfl_xor_sync(0xffffffffu, cm, 2);
      cm |= __shfl_xor_sync(0xffffffffu, cm, 4);
      if (s == 0 && in_slots) out_cm[t * BQ + r] = cm;
    }
  }
}
)cuda"
R"cuda(
// ----------------------------------------------------------------------------
// Kernel 3D: qwen4_qsa_paged_sdpa_prefill_qtiled_cuda<GQA, BQ>
// BR = GQA * BQ Q-rows (<= 64), 4 warps=128 thr, 2 CTAs/SM via dynamic SMEM:
//   <12, 5>: BR=60, dyn SMEM = 48,128 B + 176 B static = 48,304 B (2 CTAs/SM)
//   <8,  8>: BR=64, dyn SMEM = 49,152 B + 200 B static = 49,352 B (2 CTAs/SM)
// Reads directly from k_pool/v_pool [num_pool_blocks, Hkv, 32, 256] BF16:
// each 4-token QSA block stays inside ONE 32-token page (8 page lookups/tile!).
// Supports both base_pos == 0 and base_pos > 0.
// Grid: dim3((Q_len + BQ - 1) / BQ, Hkv, 1), Block: dim3(128, 1, 1)
// ----------------------------------------------------------------------------
template <int GQA, int BQ, bool IS_NVFP4, bool FUSED_GATE>
__global__ __launch_bounds__(128, 2) void qwen4_qsa_paged_sdpa_prefill_qtiled_cuda(
    const nv_bfloat16* __restrict__ Q,
    const void* __restrict__ k_pool,
    const void* __restrict__ v_pool,
    const unsigned char* __restrict__ k_scales,
    const unsigned char* __restrict__ v_scales,
    const int* __restrict__ block_table,
    const int* __restrict__ tile_blks,
    const unsigned int* __restrict__ tile_cmask,
    const int* __restrict__ tile_counts,
    const nv_bfloat16* __restrict__ qg,
    nv_bfloat16* __restrict__ O,
    int Hkv,
    int Q_len,
    int K_len,
    int base_pos,
    int num_index_blocks,
    int max_tiles,
    int max_pages,
    int num_pool_blocks,
    float scale_log2,
    long long qg_st,
    long long qg_sh) {
  constexpr int BR = GQA * BQ;
  constexpr int BN = 32;
  constexpr int D = 256;
  static_assert(BR > 0 && BR <= 64, "BR = GQA * BQ must be <= 64");
  static_assert(BQ >= 1 && BQ <= 8, "BQ must fit in 8-bit premerge mask");

  const int q_tile = static_cast<int>(blockIdx.x);
  const int num_blk_tiles = tile_counts[q_tile];
  if (num_blk_tiles < 0) return;

  const int q_base = q_tile * BQ;
  const int hkv = static_cast<int>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int group_id = lane >> 2;
  const int tid_in_grp = lane & 3;
  const int valid_bq = min(BQ, Q_len - q_base);

  extern __shared__ __align__(128) unsigned char dyn_smem[];
  nv_bfloat16* sQ_hi = reinterpret_cast<nv_bfloat16*>(dyn_smem); // BR * 128 bf16
  nv_bfloat16* sK = sQ_hi + BR * 128;      // BN * D = 8192 bf16 (16 KB)
  nv_bfloat16* sV = sK + BN * D;           // BN * D = 8192 bf16 (16 KB)
  __shared__ int s_pg[2][8];               // 64 B
  __shared__ int s_off4[2][8];             // 64 B
  __shared__ unsigned int s_cm[2][BQ + 1]; // 48 B (BQ=5) / 72 B (BQ=8)

  const long long q_head_stride = (long long)Q_len * D;
  const nv_bfloat16* Q_hkv = Q + (long long)hkv * GQA * q_head_stride;
  for (int idx = tid; idx < BR * 16; idx += 128) {
    const int r = idx >> 4;
    const int c8 = idx & 15;
    const int ql = r / GQA;
    const int gh = r - ql * GQA;
    const bool ok = (ql < valid_bq);
    const nv_bfloat16* row_ptr = ok
        ? (Q_hkv + (long long)gh * q_head_stride + (long long)(q_base + ql) * D)
        : Q_hkv;
    pqsa_cp16_zfill(&sK[pqsa_swiz128(r, c8)], row_ptr + c8 * 8, ok);
    pqsa_cp16_zfill(&sQ_hi[pqsa_swiz128(r, c8)], row_ptr + (c8 + 16) * 8, ok);
  }
  if (tid == 0) {
    s_cm[0][BQ] = 0u;
    s_cm[1][BQ] = 0u;
  }
  ptx_cp_commit();
  ptx_cp_wait<0>();
  __syncthreads();

  unsigned int q_lo[8][4];
  const int raw_q_r = warp * 16 + (lane & 15);
  const int q_ld_r = (raw_q_r < BR) ? raw_q_r : 0;
  const int q_ld_c8_base = (lane >> 4) & 1;
#pragma unroll
  for (int kt = 0; kt < 8; ++kt) {
    pqsa_ldmatrix4(
        q_lo[kt][0], q_lo[kt][1], q_lo[kt][2], q_lo[kt][3],
        &sK[pqsa_swiz128(q_ld_r, q_ld_c8_base + kt * 2)]);
  }
  __syncthreads();

  const int* my_blks = tile_blks + (size_t)q_tile * max_tiles * 8;
  const unsigned int* my_cms = tile_cmask + (size_t)q_tile * max_tiles * BQ;

  auto fill_tile_meta = [&](int tile_idx, int buf) {
    if (tid < 8) {
      const int blk = my_blks[tile_idx * 8 + tid];
      int pg = -1;
      int off4 = 0;
      if (blk >= 0) {
        const int pidx = blk >> 3;
        if (pidx < max_pages) {
          const int phys = __ldg(block_table + pidx);
          if (phys >= 0 && phys < num_pool_blocks) {
            pg = phys;
            off4 = (blk & 7) << 2;
          }
        }
      }
      s_pg[buf][tid] = pg;
      s_off4[buf][tid] = off4;
    }
    if (tid < BQ) {
      s_cm[buf][tid] = my_cms[tile_idx * BQ + tid];
    }
  };

  auto load_kv_paged = [&](nv_bfloat16* dst, const void* pool_base,
                           const unsigned char* scales_base, int buf) {
    if constexpr (IS_NVFP4) {
      const int s = tid >> 4;
      const int g = tid & 15;
      const int pg = s_pg[buf][s];
      const bool ok = (pg >= 0);
      const long long base_row = ok
          ? (((long long)pg * Hkv + hkv) * 32LL + s_off4[buf][s])
          : 0LL;
      const uint2* p_u2 = reinterpret_cast<const uint2*>(pool_base);
#pragma unroll
      for (int r_in_blk = 0; r_in_blk < 4; ++r_in_blk) {
        uint4 lo = make_uint4(0u, 0u, 0u, 0u);
        uint4 hi = make_uint4(0u, 0u, 0u, 0u);
        if (ok) {
          const long long g_off = (base_row + r_in_blk) * 16LL + g;
          kv_dequant_group16_nvfp4_to_bf16_u4x2(
              __ldg(p_u2 + g_off), __ldg(scales_base + g_off), lo, hi);
        }
        const int row = s * 4 + r_in_blk;
        *reinterpret_cast<uint4*>(&dst[pqsa_swiz256(row, g * 2)]) = lo;
        *reinterpret_cast<uint4*>(&dst[pqsa_swiz256(row, g * 2 + 1)]) = hi;
      }
    } else {
      const nv_bfloat16* p_bf16 = reinterpret_cast<const nv_bfloat16*>(pool_base);
      const int r_in_blk = tid >> 5;
      const int c8 = tid & 31;
#pragma unroll
      for (int s = 0; s < 8; ++s) {
        const int pg = s_pg[buf][s];
        const bool ok = (pg >= 0);
        const int off = s_off4[buf][s] + r_in_blk;
        const nv_bfloat16* gp = ok
            ? (p_bf16 + (((long long)pg * Hkv + hkv) * 32 + off) * D + c8 * 8)
            : p_bf16;
        pqsa_cp16_zfill(&dst[pqsa_swiz256(s * 4 + r_in_blk, c8)], gp, ok);
      }
      ptx_cp_commit();
    }
  };

  if (num_blk_tiles > 0) {
    fill_tile_meta(0, 0);
    __syncthreads();
    load_kv_paged(sK, k_pool, k_scales, 0);
  }

  float accO[32][4];
#pragma unroll
  for (int t = 0; t < 32; ++t) {
    accO[t][0] = 0.0f;
    accO[t][1] = 0.0f;
    accO[t][2] = 0.0f;
    accO[t][3] = 0.0f;
  }
  float m_row0 = -1e30f, m_row1 = -1e30f, l_row0 = 0.0f, l_row1 = 0.0f;

  const int row0_idx = warp * 16 + group_id;
  const int row1_idx = row0_idx + 8;
  const int ql0 = (row0_idx < BR) ? (row0_idx / GQA) : BQ;
  const int ql1 = (row1_idx < BR) ? (row1_idx / GQA) : BQ;
  const int k_ld_r0 = ((lane >> 4) * 8) + (lane & 7);
  const int k_ld_c8_base = (lane >> 3) & 1;
  const int v_ld_r0 = lane & 15;
  const int v_ld_c8_base = (lane >> 4) & 1;
)cuda"
R"cuda(
  for (int tile = 0; tile < num_blk_tiles; ++tile) {
    const int cur = tile & 1;
    const int nxt = cur ^ 1;
    const bool is_last = (tile + 1 == num_blk_tiles);
    if constexpr (!IS_NVFP4) ptx_cp_wait<0>();
    __syncthreads();

    load_kv_paged(sV, v_pool, v_scales, cur);
    if (!is_last) {
      fill_tile_meta(tile + 1, nxt);
    }

    const unsigned int cm0 = s_cm[cur][ql0];
    const unsigned int cm1 = s_cm[cur][ql1];
    const bool warp_active = (__any_sync(0xffffffffu, (cm0 | cm1) != 0u) != 0);

    unsigned int p_frag[2][4];
    if (warp_active) {
      float s_acc[4][4] = {};
#pragma unroll
      for (int kt = 0; kt < 8; ++kt) {
        const int c8 = k_ld_c8_base + kt * 2;
        unsigned int b0, b1, b2, b3;
        pqsa_ldmatrix4(b0, b1, b2, b3, &sK[pqsa_swiz256(k_ld_r0, c8)]);
        pqsa_mma_m16n8k16_bf16(
            s_acc[0][0], s_acc[0][1], s_acc[0][2], s_acc[0][3],
            q_lo[kt][0], q_lo[kt][1], q_lo[kt][2], q_lo[kt][3],
            b0, b1, s_acc[0][0], s_acc[0][1], s_acc[0][2], s_acc[0][3]);
        pqsa_mma_m16n8k16_bf16(
            s_acc[1][0], s_acc[1][1], s_acc[1][2], s_acc[1][3],
            q_lo[kt][0], q_lo[kt][1], q_lo[kt][2], q_lo[kt][3],
            b2, b3, s_acc[1][0], s_acc[1][1], s_acc[1][2], s_acc[1][3]);
        pqsa_ldmatrix4(b0, b1, b2, b3, &sK[pqsa_swiz256(k_ld_r0 + 16, c8)]);
        pqsa_mma_m16n8k16_bf16(
            s_acc[2][0], s_acc[2][1], s_acc[2][2], s_acc[2][3],
            q_lo[kt][0], q_lo[kt][1], q_lo[kt][2], q_lo[kt][3],
            b0, b1, s_acc[2][0], s_acc[2][1], s_acc[2][2], s_acc[2][3]);
        pqsa_mma_m16n8k16_bf16(
            s_acc[3][0], s_acc[3][1], s_acc[3][2], s_acc[3][3],
            q_lo[kt][0], q_lo[kt][1], q_lo[kt][2], q_lo[kt][3],
            b2, b3, s_acc[3][0], s_acc[3][1], s_acc[3][2], s_acc[3][3]);
      }
#pragma unroll
      for (int kt = 0; kt < 8; ++kt) {
        unsigned int a0, a1, a2, a3;
        pqsa_ldmatrix4(
            a0, a1, a2, a3, &sQ_hi[pqsa_swiz128(q_ld_r, q_ld_c8_base + kt * 2)]);
        const int c8 = k_ld_c8_base + 16 + kt * 2;
        unsigned int b0, b1, b2, b3;
        pqsa_ldmatrix4(b0, b1, b2, b3, &sK[pqsa_swiz256(k_ld_r0, c8)]);
        pqsa_mma_m16n8k16_bf16(
            s_acc[0][0], s_acc[0][1], s_acc[0][2], s_acc[0][3],
            a0, a1, a2, a3, b0, b1,
            s_acc[0][0], s_acc[0][1], s_acc[0][2], s_acc[0][3]);
        pqsa_mma_m16n8k16_bf16(
            s_acc[1][0], s_acc[1][1], s_acc[1][2], s_acc[1][3],
            a0, a1, a2, a3, b2, b3,
            s_acc[1][0], s_acc[1][1], s_acc[1][2], s_acc[1][3]);
        pqsa_ldmatrix4(b0, b1, b2, b3, &sK[pqsa_swiz256(k_ld_r0 + 16, c8)]);
        pqsa_mma_m16n8k16_bf16(
            s_acc[2][0], s_acc[2][1], s_acc[2][2], s_acc[2][3],
            a0, a1, a2, a3, b0, b1,
            s_acc[2][0], s_acc[2][1], s_acc[2][2], s_acc[2][3]);
        pqsa_mma_m16n8k16_bf16(
            s_acc[3][0], s_acc[3][1], s_acc[3][2], s_acc[3][3],
            a0, a1, a2, a3, b2, b3,
            s_acc[3][0], s_acc[3][1], s_acc[3][2], s_acc[3][3]);
      }

      float local_max0 = -1e30f, local_max1 = -1e30f;
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const int c0 = nt * 8 + 2 * tid_in_grp;
        s_acc[nt][0] = ((cm0 >> c0) & 1u) ? (s_acc[nt][0] * scale_log2) : -1e30f;
        s_acc[nt][1] = ((cm0 >> (c0 + 1)) & 1u) ? (s_acc[nt][1] * scale_log2) : -1e30f;
        s_acc[nt][2] = ((cm1 >> c0) & 1u) ? (s_acc[nt][2] * scale_log2) : -1e30f;
        s_acc[nt][3] = ((cm1 >> (c0 + 1)) & 1u) ? (s_acc[nt][3] * scale_log2) : -1e30f;
        local_max0 = fmaxf(local_max0, fmaxf(s_acc[nt][0], s_acc[nt][1]));
        local_max1 = fmaxf(local_max1, fmaxf(s_acc[nt][2], s_acc[nt][3]));
      }
      local_max0 = fmaxf(local_max0, __shfl_xor_sync(0xffffffffu, local_max0, 1));
      local_max0 = fmaxf(local_max0, __shfl_xor_sync(0xffffffffu, local_max0, 2));
      local_max1 = fmaxf(local_max1, __shfl_xor_sync(0xffffffffu, local_max1, 1));
      local_max1 = fmaxf(local_max1, __shfl_xor_sync(0xffffffffu, local_max1, 2));

      const float new_m0 = fmaxf(m_row0, local_max0);
      const float new_m1 = fmaxf(m_row1, local_max1);
      const float safe_m0 = (new_m0 > -1e20f) ? new_m0 : 0.0f;
      const float safe_m1 = (new_m1 > -1e20f) ? new_m1 : 0.0f;

      float local_sum0 = 0.0f, local_sum1 = 0.0f;
#pragma unroll
      for (int ks = 0; ks < 2; ++ks) {
        const int nt0 = ks * 2, nt1 = ks * 2 + 1;
        const float p00 = pqsa_exp2f(s_acc[nt0][0] - safe_m0);
        const float p01 = pqsa_exp2f(s_acc[nt0][1] - safe_m0);
        const float p10 = pqsa_exp2f(s_acc[nt0][2] - safe_m1);
        const float p11 = pqsa_exp2f(s_acc[nt0][3] - safe_m1);
        const float p02 = pqsa_exp2f(s_acc[nt1][0] - safe_m0);
        const float p03 = pqsa_exp2f(s_acc[nt1][1] - safe_m0);
        const float p12 = pqsa_exp2f(s_acc[nt1][2] - safe_m1);
        const float p13 = pqsa_exp2f(s_acc[nt1][3] - safe_m1);
        local_sum0 += (p00 + p01) + (p02 + p03);
        local_sum1 += (p10 + p11) + (p12 + p13);
        p_frag[ks][0] = pqsa_pack_bf16x2(p00, p01);
        p_frag[ks][1] = pqsa_pack_bf16x2(p10, p11);
        p_frag[ks][2] = pqsa_pack_bf16x2(p02, p03);
        p_frag[ks][3] = pqsa_pack_bf16x2(p12, p13);
      }
      local_sum0 += __shfl_xor_sync(0xffffffffu, local_sum0, 1);
      local_sum0 += __shfl_xor_sync(0xffffffffu, local_sum0, 2);
      local_sum1 += __shfl_xor_sync(0xffffffffu, local_sum1, 1);
      local_sum1 += __shfl_xor_sync(0xffffffffu, local_sum1, 2);

      pqsa_online_softmax_rescale<32>(
          new_m0, new_m1, local_sum0, local_sum1,
          accO, m_row0, m_row1, l_row0, l_row1);
    }

    if constexpr (!IS_NVFP4) ptx_cp_wait<0>();
    __syncthreads();
    if (!is_last) {
      load_kv_paged(sK, k_pool, k_scales, nxt);
    }

    if (warp_active) {
#pragma unroll
      for (int ks = 0; ks < 2; ++ks) {
        const int vr = ks * 16 + v_ld_r0;
#pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
          const int c8 = v_ld_c8_base + dt * 2;
          unsigned int b0, b1, b2, b3;
          pqsa_ldmatrix4_trans(b0, b1, b2, b3, &sV[pqsa_swiz256(vr, c8)]);
          const int t0 = dt * 2, t1 = dt * 2 + 1;
          pqsa_mma_m16n8k16_bf16(
              accO[t0][0], accO[t0][1], accO[t0][2], accO[t0][3],
              p_frag[ks][0], p_frag[ks][1], p_frag[ks][2], p_frag[ks][3],
              b0, b1, accO[t0][0], accO[t0][1], accO[t0][2], accO[t0][3]);
          pqsa_mma_m16n8k16_bf16(
              accO[t1][0], accO[t1][1], accO[t1][2], accO[t1][3],
              p_frag[ks][0], p_frag[ks][1], p_frag[ks][2], p_frag[ks][3],
              b2, b3, accO[t1][0], accO[t1][1], accO[t1][2], accO[t1][3]);
        }
      }
    }
  }
)cuda"
R"cuda(
  // Final causal incomplete tail (loops in 16-token chunks; runs ONCE normally)
  {
    const int min_comp =
        min(min(base_pos + q_base + 1, K_len) >> 2, num_index_blocks);
    const int min_tail = min_comp << 2;
    const int max_end = min(base_pos + q_base + valid_bq, K_len);
    const int qe0 =
        (ql0 < valid_bq) ? min(base_pos + q_base + ql0 + 1, K_len) : 0;
    const int ts0 = min(qe0 >> 2, num_index_blocks) << 2;
    const int qe1 =
        (ql1 < valid_bq) ? min(base_pos + q_base + ql1 + 1, K_len) : 0;
    const int ts1 = min(qe1 >> 2, num_index_blocks) << 2;

    for (int t0 = min_tail; t0 < max_end; t0 += 16) {
      __syncthreads();
      if constexpr (IS_NVFP4) {
        const uint2* kp_u2 = reinterpret_cast<const uint2*>(k_pool);
        const uint2* vp_u2 = reinterpret_cast<const uint2*>(v_pool);
        const int r0 = tid >> 4;
        const int g = tid & 15;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
          const int r = r0 + i * 8;
          const int kp = t0 + r;
          const int pidx = kp >> 5;
          bool ok = (kp < max_end) && (pidx < max_pages);
          int pg = ok ? __ldg(block_table + pidx) : -1;
          ok = ok && (pg >= 0) && (pg < num_pool_blocks);
          uint4 klo = make_uint4(0u, 0u, 0u, 0u), khi = make_uint4(0u, 0u, 0u, 0u);
          uint4 vlo = make_uint4(0u, 0u, 0u, 0u), vhi = make_uint4(0u, 0u, 0u, 0u);
          if (ok) {
            const long long g_off =
                (((long long)pg * Hkv + hkv) * 32LL + (kp & 31)) * 16LL + g;
            kv_dequant_group16_nvfp4_to_bf16_u4x2(
                __ldg(kp_u2 + g_off), __ldg(k_scales + g_off), klo, khi);
            kv_dequant_group16_nvfp4_to_bf16_u4x2(
                __ldg(vp_u2 + g_off), __ldg(v_scales + g_off), vlo, vhi);
          }
          *reinterpret_cast<uint4*>(&sK[pqsa_swiz256(r, g * 2)]) = klo;
          *reinterpret_cast<uint4*>(&sK[pqsa_swiz256(r, g * 2 + 1)]) = khi;
          *reinterpret_cast<uint4*>(&sV[pqsa_swiz256(r, g * 2)]) = vlo;
          *reinterpret_cast<uint4*>(&sV[pqsa_swiz256(r, g * 2 + 1)]) = vhi;
        }
        __syncthreads();
      } else {
        const nv_bfloat16* kp_bf16 = reinterpret_cast<const nv_bfloat16*>(k_pool);
        const nv_bfloat16* vp_bf16 = reinterpret_cast<const nv_bfloat16*>(v_pool);
        for (int idx = tid; idx < 512; idx += 128) {
          const int r = idx >> 5;
          const int c8 = idx & 31;
          const int kp = t0 + r;
          const int pidx = kp >> 5;
          bool ok = (kp < max_end) && (pidx < max_pages);
          int pg = ok ? __ldg(block_table + pidx) : -1;
          ok = ok && (pg >= 0) && (pg < num_pool_blocks);
          const long long off_el = ok
              ? ((((long long)pg * Hkv + hkv) * 32 + (kp & 31)) * D + c8 * 8)
              : 0;
          pqsa_cp16_zfill(&sK[pqsa_swiz256(r, c8)], ok ? (kp_bf16 + off_el) : kp_bf16, ok);
          pqsa_cp16_zfill(&sV[pqsa_swiz256(r, c8)], ok ? (vp_bf16 + off_el) : vp_bf16, ok);
        }
        ptx_cp_commit();
        ptx_cp_wait<0>();
        __syncthreads();
      }

      float s00 = 0.0f, s01 = 0.0f, s02 = 0.0f, s03 = 0.0f;
      float s10 = 0.0f, s11 = 0.0f, s12 = 0.0f, s13 = 0.0f;
#pragma unroll
      for (int kt = 0; kt < 8; ++kt) {
        const int c8 = k_ld_c8_base + kt * 2;
        unsigned int b0, b1, b2, b3;
        pqsa_ldmatrix4(b0, b1, b2, b3, &sK[pqsa_swiz256(k_ld_r0, c8)]);
        pqsa_mma_m16n8k16_bf16(
            s00, s01, s02, s03, q_lo[kt][0], q_lo[kt][1], q_lo[kt][2], q_lo[kt][3],
            b0, b1, s00, s01, s02, s03);
        pqsa_mma_m16n8k16_bf16(
            s10, s11, s12, s13, q_lo[kt][0], q_lo[kt][1], q_lo[kt][2], q_lo[kt][3],
            b2, b3, s10, s11, s12, s13);
      }
#pragma unroll
      for (int kt = 0; kt < 8; ++kt) {
        unsigned int a0, a1, a2, a3;
        pqsa_ldmatrix4(
            a0, a1, a2, a3, &sQ_hi[pqsa_swiz128(q_ld_r, q_ld_c8_base + kt * 2)]);
        const int c8 = k_ld_c8_base + 16 + kt * 2;
        unsigned int b0, b1, b2, b3;
        pqsa_ldmatrix4(b0, b1, b2, b3, &sK[pqsa_swiz256(k_ld_r0, c8)]);
        pqsa_mma_m16n8k16_bf16(s00, s01, s02, s03, a0, a1, a2, a3, b0, b1, s00, s01, s02, s03);
        pqsa_mma_m16n8k16_bf16(s10, s11, s12, s13, a0, a1, a2, a3, b2, b3, s10, s11, s12, s13);
      }
      const int k0 = t0 + 2 * tid_in_grp;
      const int k2 = t0 + 8 + 2 * tid_in_grp;
      s00 = (k0 >= ts0 && k0 < qe0) ? (s00 * scale_log2) : -1e30f;
      s01 = (k0 + 1 >= ts0 && k0 + 1 < qe0) ? (s01 * scale_log2) : -1e30f;
      s02 = (k0 >= ts1 && k0 < qe1) ? (s02 * scale_log2) : -1e30f;
      s03 = (k0 + 1 >= ts1 && k0 + 1 < qe1) ? (s03 * scale_log2) : -1e30f;
      s10 = (k2 >= ts0 && k2 < qe0) ? (s10 * scale_log2) : -1e30f;
      s11 = (k2 + 1 >= ts0 && k2 + 1 < qe0) ? (s11 * scale_log2) : -1e30f;
      s12 = (k2 >= ts1 && k2 < qe1) ? (s12 * scale_log2) : -1e30f;
      s13 = (k2 + 1 >= ts1 && k2 + 1 < qe1) ? (s13 * scale_log2) : -1e30f;

      float local_max0 = fmaxf(fmaxf(s00, s01), fmaxf(s10, s11));
      float local_max1 = fmaxf(fmaxf(s02, s03), fmaxf(s12, s13));
      local_max0 = fmaxf(local_max0, __shfl_xor_sync(0xffffffffu, local_max0, 1));
      local_max0 = fmaxf(local_max0, __shfl_xor_sync(0xffffffffu, local_max0, 2));
      local_max1 = fmaxf(local_max1, __shfl_xor_sync(0xffffffffu, local_max1, 1));
      local_max1 = fmaxf(local_max1, __shfl_xor_sync(0xffffffffu, local_max1, 2));

      const float new_m0 = fmaxf(m_row0, local_max0);
      const float new_m1 = fmaxf(m_row1, local_max1);
      const float safe_m0 = (new_m0 > -1e20f) ? new_m0 : 0.0f;
      const float safe_m1 = (new_m1 > -1e20f) ? new_m1 : 0.0f;

      const float p00 = pqsa_exp2f(s00 - safe_m0), p01 = pqsa_exp2f(s01 - safe_m0);
      const float p10 = pqsa_exp2f(s02 - safe_m1), p11 = pqsa_exp2f(s03 - safe_m1);
      const float p02 = pqsa_exp2f(s10 - safe_m0), p03 = pqsa_exp2f(s11 - safe_m0);
      const float p12 = pqsa_exp2f(s12 - safe_m1), p13 = pqsa_exp2f(s13 - safe_m1);
      float local_sum0 = (p00 + p01) + (p02 + p03);
      float local_sum1 = (p10 + p11) + (p12 + p13);
      local_sum0 += __shfl_xor_sync(0xffffffffu, local_sum0, 1);
      local_sum0 += __shfl_xor_sync(0xffffffffu, local_sum0, 2);
      local_sum1 += __shfl_xor_sync(0xffffffffu, local_sum1, 1);
      local_sum1 += __shfl_xor_sync(0xffffffffu, local_sum1, 2);
      const unsigned int pf0 = pqsa_pack_bf16x2(p00, p01);
      const unsigned int pf1 = pqsa_pack_bf16x2(p10, p11);
      const unsigned int pf2 = pqsa_pack_bf16x2(p02, p03);
      const unsigned int pf3 = pqsa_pack_bf16x2(p12, p13);

      pqsa_online_softmax_rescale<32>(
          new_m0, new_m1, local_sum0, local_sum1,
          accO, m_row0, m_row1, l_row0, l_row1);

#pragma unroll
      for (int dt = 0; dt < 16; ++dt) {
        const int c8 = v_ld_c8_base + dt * 2;
        unsigned int b0, b1, b2, b3;
        pqsa_ldmatrix4_trans(b0, b1, b2, b3, &sV[pqsa_swiz256(v_ld_r0, c8)]);
        const int t0_o = dt * 2, t1_o = dt * 2 + 1;
        pqsa_mma_m16n8k16_bf16(
            accO[t0_o][0], accO[t0_o][1], accO[t0_o][2], accO[t0_o][3],
            pf0, pf1, pf2, pf3, b0, b1,
            accO[t0_o][0], accO[t0_o][1], accO[t0_o][2], accO[t0_o][3]);
        pqsa_mma_m16n8k16_bf16(
            accO[t1_o][0], accO[t1_o][1], accO[t1_o][2], accO[t1_o][3],
            pf0, pf1, pf2, pf3, b2, b3,
            accO[t1_o][0], accO[t1_o][1], accO[t1_o][2], accO[t1_o][3]);
      }
    }
  }

  const float inv0 = (l_row0 > 0.0f) ? (1.0f / l_row0) : 0.0f;
  const float inv1 = (l_row1 > 0.0f) ? (1.0f / l_row1) : 0.0f;
  const int e_tid = static_cast<int>(threadIdx.x);
  const int e_row0 = (e_tid >> 5) * 16 + ((e_tid & 31) >> 2);
  const int e_row1 = e_row0 + 8;
  const int e_tig = e_tid & 3;
  if constexpr (FUSED_GATE) {
    const long long total_hq = (long long)Hkv * GQA;
    if (ql0 < valid_bq) {
      const int gh0 = e_row0 - ql0 * GQA;
      const int hq0 = hkv * GQA + gh0;
      const int t_pos0 = q_base + ql0;
      nv_bfloat16* dst0 = O + ((long long)t_pos0 * total_hq + hq0) * D;
      const nv_bfloat16* g0 =
          qg + (long long)t_pos0 * qg_st + (long long)hq0 * qg_sh + 256;
#pragma unroll
      for (int t = 0; t < 32; ++t) {
        const int col = t * 8 + 2 * e_tig;
        *reinterpret_cast<unsigned int*>(&dst0[col]) =
            pqsa_gate_pack_bf16x2(accO[t][0] * inv0, accO[t][1] * inv0, g0 + col);
      }
    }
    if (ql1 < valid_bq) {
      const int gh1 = e_row1 - ql1 * GQA;
      const int hq1 = hkv * GQA + gh1;
      const int t_pos1 = q_base + ql1;
      nv_bfloat16* dst1 = O + ((long long)t_pos1 * total_hq + hq1) * D;
      const nv_bfloat16* g1 =
          qg + (long long)t_pos1 * qg_st + (long long)hq1 * qg_sh + 256;
#pragma unroll
      for (int t = 0; t < 32; ++t) {
        const int col = t * 8 + 2 * e_tig;
        *reinterpret_cast<unsigned int*>(&dst1[col]) =
            pqsa_gate_pack_bf16x2(accO[t][2] * inv1, accO[t][3] * inv1, g1 + col);
      }
    }
  } else {
    nv_bfloat16* O_hkv = O + (long long)hkv * GQA * q_head_stride;
    if (ql0 < valid_bq) {
      const int gh0 = e_row0 - ql0 * GQA;
      nv_bfloat16* dst0 =
          O_hkv + (long long)gh0 * q_head_stride + (long long)(q_base + ql0) * D;
#pragma unroll
      for (int t = 0; t < 32; ++t) {
        *reinterpret_cast<unsigned int*>(&dst0[t * 8 + 2 * e_tig]) =
            pqsa_pack_bf16x2(accO[t][0] * inv0, accO[t][1] * inv0);
      }
    }
    if (ql1 < valid_bq) {
      const int gh1 = e_row1 - ql1 * GQA;
      nv_bfloat16* dst1 =
          O_hkv + (long long)gh1 * q_head_stride + (long long)(q_base + ql1) * D;
#pragma unroll
      for (int t = 0; t < 32; ++t) {
        *reinterpret_cast<unsigned int*>(&dst1[t * 8 + 2 * e_tig]) =
            pqsa_pack_bf16x2(accO[t][2] * inv1, accO[t][3] * inv1);
      }
    }
  }
}
)cuda"
R"cuda(
// ----------------------------------------------------------------------------
// Kernel 3E: qwen4_qsa_paged_sdpa_prefill_indep4w_cuda<BQ, MAX_GQA>
// Independent warp-per-query paged fallback (0 CTA barriers!).
// <4, 8>: 40 KB SMEM (2 CTAs/SM) for gqa <= 8;
// <4, 12>: 44 KB SMEM (2 CTAs/SM) for gqa <= 12; <3, 16>: 36 KB for gqa <= 16.
// Grid: dim3((Q_len + BQ - 1) / BQ, Hkv, 1), Block: dim3(BQ * 32, 1, 1)
// ----------------------------------------------------------------------------
template <int BQ, int MAX_GQA, bool IS_NVFP4, bool FUSED_GATE>
__global__ __launch_bounds__(128, 2) void qwen4_qsa_paged_sdpa_prefill_indep4w_cuda(
    const nv_bfloat16* __restrict__ Q,
    const void* __restrict__ k_pool,
    const void* __restrict__ v_pool,
    const unsigned char* __restrict__ k_scales,
    const unsigned char* __restrict__ v_scales,
    const int* __restrict__ block_table,
    const int* __restrict__ block_ids,
    const int* __restrict__ num_selected,
    const int* __restrict__ tile_counts,
    const nv_bfloat16* __restrict__ qg,
    nv_bfloat16* __restrict__ O,
    int Hkv,
    int gqa,
    int Q_len,
    int K_len,
    int topk,
    int base_pos,
    int num_index_blocks,
    int max_pages,
    int num_pool_blocks,
    float scale_log2,
    int qt_bq,
    long long qg_st,
    long long qg_sh) {
  constexpr int BN = 16;
  constexpr int D = 256;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int q = static_cast<int>(blockIdx.x) * BQ + warp;
  if (q >= Q_len) return;
  if (tile_counts && tile_counts[q / qt_bq] >= 0) return;

  const int hkv = static_cast<int>(blockIdx.y);
  const int lane = tid & 31;
  const int group_id = lane >> 2;
  const int tid_in_grp = lane & 3;

  __shared__ __align__(128) nv_bfloat16 sQ_hi[BQ * MAX_GQA * 128];
  __shared__ __align__(128) nv_bfloat16 sKV[BQ][BN * D];

  const long long q_head_stride = (long long)Q_len * D;
  const nv_bfloat16* Q_hkv =
      Q + (long long)hkv * gqa * q_head_stride + (long long)q * D;
  nv_bfloat16* my_sKV = sKV[warp];
  nv_bfloat16* my_sQhi = sQ_hi + warp * MAX_GQA * 128;

  for (int idx = lane; idx < MAX_GQA * 16; idx += 32) {
    const int r = idx >> 4;
    const int c8 = idx & 15;
    const bool ok = (r < gqa);
    const nv_bfloat16* row_ptr = ok ? (Q_hkv + (long long)r * q_head_stride) : Q_hkv;
    pqsa_cp16_zfill(&my_sKV[pqsa_swiz128(r, c8)], row_ptr + c8 * 8, ok);
    pqsa_cp16_zfill(&my_sQhi[pqsa_swiz128(r, c8)], row_ptr + (c8 + 16) * 8, ok);
  }
  ptx_cp_commit();
  ptx_cp_wait<0>();
  __syncwarp();

  unsigned int q_lo[8][4];
  const int l15 = lane & 15;
  const int q_ld_r = (l15 < MAX_GQA) ? l15 : 0;
  const int q_ld_c8_base = (lane >> 4) & 1;
#pragma unroll
  for (int kt = 0; kt < 8; ++kt) {
    pqsa_ldmatrix4(
        q_lo[kt][0], q_lo[kt][1], q_lo[kt][2], q_lo[kt][3],
        &my_sKV[pqsa_swiz128(q_ld_r, q_ld_c8_base + kt * 2)]);
  }
  __syncwarp();

  const int num_sel = num_selected[q];
  const int num_blk_tiles = (num_sel + 3) >> 2;
  const int query_end = min(base_pos + q + 1, K_len);
  const int tail_start = min(query_end >> 2, num_index_blocks) << 2;
  const int comm_tail_len = max(0, query_end - tail_start);
  const int num_tail_tiles = (comm_tail_len + 15) >> 4;
  const int total_tiles = num_blk_tiles + num_tail_tiles;
  const int* blk_row = block_ids + (size_t)q * topk;

  float accO[32][4];
#pragma unroll
  for (int t = 0; t < 32; ++t) {
    accO[t][0] = 0.0f;
    accO[t][1] = 0.0f;
    accO[t][2] = 0.0f;
    accO[t][3] = 0.0f;
  }
  float m_row0 = -1e30f, m_row1 = -1e30f, l_row0 = 0.0f, l_row1 = 0.0f;

  const int k_ld_r0 = ((lane >> 4) * 8) + (lane & 7);
  const int k_ld_c8_base = (lane >> 3) & 1;
  const int v_ld_r0 = lane & 15;
  const int v_ld_c8_base = (lane >> 4) & 1;
)cuda"
R"cuda(
  for (int tile = 0; tile < total_tiles; ++tile) {
    int my_pg = -1;
    int my_off = 0;
    if (lane < 16) {
      int kp = -1;
      if (tile < num_blk_tiles) {
        const int slot = tile * 4 + (lane >> 2);
        if (slot < num_sel) {
          const int blk = __ldg(blk_row + slot);
          if (blk >= 0) {
            const int cand = blk * 4 + (lane & 3);
            if (cand < query_end) kp = cand;
          }
        }
      } else {
        const int t_off = (tile - num_blk_tiles) * 16 + lane;
        if (t_off < comm_tail_len) kp = tail_start + t_off;
      }
      if (kp >= 0) {
        const int pidx = kp >> 5;
        if (pidx < max_pages) {
          const int phys = __ldg(block_table + pidx);
          if (phys >= 0 && phys < num_pool_blocks) {
            my_pg = phys;
            my_off = kp & 31;
          }
        }
      }
    }
    if constexpr (IS_NVFP4) {
      const int half = lane >> 4;
      const int g = lane & 15;
      const uint2* kp_u2 = reinterpret_cast<const uint2*>(k_pool);
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int r = i * 2 + half;
        const int pg = __shfl_sync(0xffffffffu, my_pg, r);
        const int off = __shfl_sync(0xffffffffu, my_off, r);
        uint4 lo = make_uint4(0u, 0u, 0u, 0u);
        uint4 hi = make_uint4(0u, 0u, 0u, 0u);
        if (pg >= 0) {
          const long long g_off =
              (((long long)pg * Hkv + hkv) * 32LL + off) * 16LL + g;
          kv_dequant_group16_nvfp4_to_bf16_u4x2(
              __ldg(kp_u2 + g_off), __ldg(k_scales + g_off), lo, hi);
        }
        *reinterpret_cast<uint4*>(&my_sKV[pqsa_swiz256(r, g * 2)]) = lo;
        *reinterpret_cast<uint4*>(&my_sKV[pqsa_swiz256(r, g * 2 + 1)]) = hi;
      }
      __syncwarp();
    } else {
      const nv_bfloat16* kp_bf16 = reinterpret_cast<const nv_bfloat16*>(k_pool);
#pragma unroll
      for (int r = 0; r < 16; ++r) {
        const int pg = __shfl_sync(0xffffffffu, my_pg, r);
        const int off = __shfl_sync(0xffffffffu, my_off, r);
        const bool ok = (pg >= 0);
        const nv_bfloat16* gp = ok
            ? (kp_bf16 + (((long long)pg * Hkv + hkv) * 32 + off) * D + lane * 8)
            : kp_bf16;
        pqsa_cp16_zfill(&my_sKV[pqsa_swiz256(r, lane)], gp, ok);
      }
      ptx_cp_commit();
      ptx_cp_wait<0>();
      __syncwarp();
    }

    float s00 = 0.0f, s01 = 0.0f, s02 = 0.0f, s03 = 0.0f;
    float s10 = 0.0f, s11 = 0.0f, s12 = 0.0f, s13 = 0.0f;
#pragma unroll
    for (int kt = 0; kt < 8; ++kt) {
      const int c8 = k_ld_c8_base + kt * 2;
      unsigned int b0, b1, b2, b3;
      pqsa_ldmatrix4(b0, b1, b2, b3, &my_sKV[pqsa_swiz256(k_ld_r0, c8)]);
      pqsa_mma_m16n8k16_bf16(
          s00, s01, s02, s03, q_lo[kt][0], q_lo[kt][1], q_lo[kt][2], q_lo[kt][3],
          b0, b1, s00, s01, s02, s03);
      pqsa_mma_m16n8k16_bf16(
          s10, s11, s12, s13, q_lo[kt][0], q_lo[kt][1], q_lo[kt][2], q_lo[kt][3],
          b2, b3, s10, s11, s12, s13);
    }
#pragma unroll
    for (int kt = 0; kt < 8; ++kt) {
      unsigned int a0, a1, a2, a3;
      pqsa_ldmatrix4(
          a0, a1, a2, a3, &my_sQhi[pqsa_swiz128(q_ld_r, q_ld_c8_base + kt * 2)]);
      const int c8 = k_ld_c8_base + 16 + kt * 2;
      unsigned int b0, b1, b2, b3;
      pqsa_ldmatrix4(b0, b1, b2, b3, &my_sKV[pqsa_swiz256(k_ld_r0, c8)]);
      pqsa_mma_m16n8k16_bf16(s00, s01, s02, s03, a0, a1, a2, a3, b0, b1, s00, s01, s02, s03);
      pqsa_mma_m16n8k16_bf16(s10, s11, s12, s13, a0, a1, a2, a3, b2, b3, s10, s11, s12, s13);
    }
    __syncwarp();

    if constexpr (IS_NVFP4) {
      const int half = lane >> 4;
      const int g = lane & 15;
      const uint2* vp_u2 = reinterpret_cast<const uint2*>(v_pool);
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int r = i * 2 + half;
        const int pg = __shfl_sync(0xffffffffu, my_pg, r);
        const int off = __shfl_sync(0xffffffffu, my_off, r);
        uint4 lo = make_uint4(0u, 0u, 0u, 0u);
        uint4 hi = make_uint4(0u, 0u, 0u, 0u);
        if (pg >= 0) {
          const long long g_off =
              (((long long)pg * Hkv + hkv) * 32LL + off) * 16LL + g;
          kv_dequant_group16_nvfp4_to_bf16_u4x2(
              __ldg(vp_u2 + g_off), __ldg(v_scales + g_off), lo, hi);
        }
        *reinterpret_cast<uint4*>(&my_sKV[pqsa_swiz256(r, g * 2)]) = lo;
        *reinterpret_cast<uint4*>(&my_sKV[pqsa_swiz256(r, g * 2 + 1)]) = hi;
      }
    } else {
      const nv_bfloat16* vp_bf16 = reinterpret_cast<const nv_bfloat16*>(v_pool);
#pragma unroll
      for (int r = 0; r < 16; ++r) {
        const int pg = __shfl_sync(0xffffffffu, my_pg, r);
        const int off = __shfl_sync(0xffffffffu, my_off, r);
        const bool ok = (pg >= 0);
        const nv_bfloat16* gp = ok
            ? (vp_bf16 + (((long long)pg * Hkv + hkv) * 32 + off) * D + lane * 8)
            : vp_bf16;
        pqsa_cp16_zfill(&my_sKV[pqsa_swiz256(r, lane)], gp, ok);
      }
      ptx_cp_commit();
    }

    const unsigned int vmask = __ballot_sync(0xffffffffu, my_pg >= 0);
    const int c0 = 2 * tid_in_grp;
    const int c2 = 8 + 2 * tid_in_grp;
    const bool v0 = (vmask >> c0) & 1u, v1 = (vmask >> (c0 + 1)) & 1u;
    const bool v2 = (vmask >> c2) & 1u, v3 = (vmask >> (c2 + 1)) & 1u;
    s00 = v0 ? (s00 * scale_log2) : -1e30f;
    s01 = v1 ? (s01 * scale_log2) : -1e30f;
    s02 = v0 ? (s02 * scale_log2) : -1e30f;
    s03 = v1 ? (s03 * scale_log2) : -1e30f;
    s10 = v2 ? (s10 * scale_log2) : -1e30f;
    s11 = v3 ? (s11 * scale_log2) : -1e30f;
    s12 = v2 ? (s12 * scale_log2) : -1e30f;
    s13 = v3 ? (s13 * scale_log2) : -1e30f;

    float local_max0 = fmaxf(fmaxf(s00, s01), fmaxf(s10, s11));
    float local_max1 = fmaxf(fmaxf(s02, s03), fmaxf(s12, s13));
    local_max0 = fmaxf(local_max0, __shfl_xor_sync(0xffffffffu, local_max0, 1));
    local_max0 = fmaxf(local_max0, __shfl_xor_sync(0xffffffffu, local_max0, 2));
    local_max1 = fmaxf(local_max1, __shfl_xor_sync(0xffffffffu, local_max1, 1));
    local_max1 = fmaxf(local_max1, __shfl_xor_sync(0xffffffffu, local_max1, 2));

    const float new_m0 = fmaxf(m_row0, local_max0);
    const float new_m1 = fmaxf(m_row1, local_max1);
    const float safe_m0 = (new_m0 > -1e20f) ? new_m0 : 0.0f;
    const float safe_m1 = (new_m1 > -1e20f) ? new_m1 : 0.0f;

    const float p00 = pqsa_exp2f(s00 - safe_m0), p01 = pqsa_exp2f(s01 - safe_m0);
    const float p10 = pqsa_exp2f(s02 - safe_m1), p11 = pqsa_exp2f(s03 - safe_m1);
    const float p02 = pqsa_exp2f(s10 - safe_m0), p03 = pqsa_exp2f(s11 - safe_m0);
    const float p12 = pqsa_exp2f(s12 - safe_m1), p13 = pqsa_exp2f(s13 - safe_m1);
    float local_sum0 = (p00 + p01) + (p02 + p03);
    float local_sum1 = (p10 + p11) + (p12 + p13);
    local_sum0 += __shfl_xor_sync(0xffffffffu, local_sum0, 1);
    local_sum0 += __shfl_xor_sync(0xffffffffu, local_sum0, 2);
    local_sum1 += __shfl_xor_sync(0xffffffffu, local_sum1, 1);
    local_sum1 += __shfl_xor_sync(0xffffffffu, local_sum1, 2);
    const unsigned int pf0 = pqsa_pack_bf16x2(p00, p01);
    const unsigned int pf1 = pqsa_pack_bf16x2(p10, p11);
    const unsigned int pf2 = pqsa_pack_bf16x2(p02, p03);
    const unsigned int pf3 = pqsa_pack_bf16x2(p12, p13);

    pqsa_online_softmax_rescale<32>(
        new_m0, new_m1, local_sum0, local_sum1,
        accO, m_row0, m_row1, l_row0, l_row1);

    if constexpr (!IS_NVFP4) ptx_cp_wait<0>();
    __syncwarp();

#pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
      const int c8 = v_ld_c8_base + dt * 2;
      unsigned int b0, b1, b2, b3;
      pqsa_ldmatrix4_trans(b0, b1, b2, b3, &my_sKV[pqsa_swiz256(v_ld_r0, c8)]);
      const int t0 = dt * 2, t1 = dt * 2 + 1;
      pqsa_mma_m16n8k16_bf16(
          accO[t0][0], accO[t0][1], accO[t0][2], accO[t0][3],
          pf0, pf1, pf2, pf3, b0, b1,
          accO[t0][0], accO[t0][1], accO[t0][2], accO[t0][3]);
      pqsa_mma_m16n8k16_bf16(
          accO[t1][0], accO[t1][1], accO[t1][2], accO[t1][3],
          pf0, pf1, pf2, pf3, b2, b3,
          accO[t1][0], accO[t1][1], accO[t1][2], accO[t1][3]);
    }
    __syncwarp();
  }

  const float inv0 = (l_row0 > 0.0f) ? (1.0f / l_row0) : 0.0f;
  const float inv1 = (l_row1 > 0.0f) ? (1.0f / l_row1) : 0.0f;
  const int gh0 = group_id, gh1 = group_id + 8;
  if constexpr (FUSED_GATE) {
    const long long total_hq = (long long)Hkv * gqa;
    if (gh0 < gqa) {
      const int hq0 = hkv * gqa + gh0;
      nv_bfloat16* dst0 = O + ((long long)q * total_hq + hq0) * D;
      const nv_bfloat16* g0 =
          qg + (long long)q * qg_st + (long long)hq0 * qg_sh + 256;
#pragma unroll
      for (int t = 0; t < 32; ++t) {
        const int col = t * 8 + 2 * tid_in_grp;
        *reinterpret_cast<unsigned int*>(&dst0[col]) =
            pqsa_gate_pack_bf16x2(accO[t][0] * inv0, accO[t][1] * inv0, g0 + col);
      }
    }
    if (gh1 < gqa) {
      const int hq1 = hkv * gqa + gh1;
      nv_bfloat16* dst1 = O + ((long long)q * total_hq + hq1) * D;
      const nv_bfloat16* g1 =
          qg + (long long)q * qg_st + (long long)hq1 * qg_sh + 256;
#pragma unroll
      for (int t = 0; t < 32; ++t) {
        const int col = t * 8 + 2 * tid_in_grp;
        *reinterpret_cast<unsigned int*>(&dst1[col]) =
            pqsa_gate_pack_bf16x2(accO[t][2] * inv1, accO[t][3] * inv1, g1 + col);
      }
    }
  } else {
    nv_bfloat16* O_hkv = O + (long long)hkv * gqa * q_head_stride + (long long)q * D;
    if (gh0 < gqa) {
      nv_bfloat16* dst0 = O_hkv + (long long)gh0 * q_head_stride;
#pragma unroll
      for (int t = 0; t < 32; ++t) {
        *reinterpret_cast<unsigned int*>(&dst0[t * 8 + 2 * tid_in_grp]) =
            pqsa_pack_bf16x2(accO[t][0] * inv0, accO[t][1] * inv0);
      }
    }
    if (gh1 < gqa) {
      nv_bfloat16* dst1 = O_hkv + (long long)gh1 * q_head_stride;
#pragma unroll
      for (int t = 0; t < 32; ++t) {
        *reinterpret_cast<unsigned int*>(&dst1[t * 8 + 2 * tid_in_grp]) =
            pqsa_pack_bf16x2(accO[t][2] * inv1, accO[t][3] * inv1);
      }
    }
  }
}
)cuda"
R"cuda(
// ============================================================================
// Unified Paged QSA Batched Decode / Verify / Tree / Multi-Lane (T_tot <= 32)
// ============================================================================

// ----------------------------------------------------------------------------
// Kernel 4A: qwen4_qsa_paged_batch_index_score_cuda
// Scores index_pool blocks (and optional extra tree-completed 4-token blocks)
// for each sparse lane/row. Dense rows and padded trailing blocks exit early.
// Processes up to 32 rows per lane in 16-row SMEM chunks (16 KB sQ, 1 pass
// when nr <= 16, 2 passes when 17 <= nr <= 32).
// Grid: dim3((max_nb + 31) / 32, num_lanes, 1), Block: dim3(256, 1, 1)
// ----------------------------------------------------------------------------
template <bool IDX_FP8>
__global__ __launch_bounds__(256, 2) void qwen4_qsa_paged_batch_index_score_cuda(
    const nv_bfloat16* __restrict__ iq,
    const void* __restrict__ iw,
    const void* __restrict__ index_pool,
    const int* __restrict__ block_table,
    const int* __restrict__ row_to_lane,
    const int* __restrict__ lane_num_blocks,
    const nv_bfloat16* __restrict__ extra_index_keys,
    const int* __restrict__ row_extra_ids,
    const int* __restrict__ row_extra_cnt,
    float* __restrict__ scores,
    int T_tot,
    int max_pages,
    int num_pool_blocks,
    int num_extra,
    int score_stride,
    int topk,
    int iq_is_qhd,
    int iw_is_f32) {
  constexpr int ID = 128;
  constexpr float INV_SQRT_ID = 0.08838834764831845f;

  const int lane = static_cast<int>(blockIdx.y);
  const int lane_nb = min(max(0, lane_num_blocks[lane]), max_pages * 8);
  const bool has_extra = (extra_index_keys != nullptr);
  const int max_lane_nb = lane_nb + (has_extra ? 4 : 0);
  const int b_base = static_cast<int>(blockIdx.x) * 32;
  if (max_lane_nb <= topk || b_base >= max_lane_nb) return;

  const int tid = static_cast<int>(threadIdx.x);
  __shared__ int s_rows[32];
  __shared__ int s_rcnt[32];
  __shared__ int s_nrows;
  __shared__ int s_max_eff;
  __shared__ __align__(16) nv_bfloat16 sQ[16 * 4 * ID];
  __shared__ float sW[16][4];

  if (tid == 0) {
    int nr = 0;
    int max_eff = 0;
    for (int q = 0; q < T_tot; ++q) {
      if (row_to_lane[q] == lane && nr < 32) {
        const int rc = has_extra ? min(4, max(0, row_extra_cnt[q])) : 0;
        const int eff = lane_nb + rc;
        if (eff > topk) {
          s_rows[nr] = q;
          s_rcnt[nr] = rc;
          ++nr;
          if (eff > max_eff) max_eff = eff;
        }
      }
    }
    s_nrows = nr;
    s_max_eff = max_eff;
  }
  __syncthreads();
  const int nr = s_nrows;
  const int max_eff = s_max_eff;
  if (nr == 0 || b_base >= max_eff) return;

  const int hw = tid >> 4;
  const int lane16 = tid & 15;
  const unsigned int hw_mask = (hw & 1) ? 0xffff0000u : 0x0000ffffu;
  const int* bt_row = block_table + (size_t)lane * max_pages;

  for (int r_base = 0; r_base < nr; r_base += 16) {
    const int chunk_nr = min(16, nr - r_base);

    // Stage iq and optional iw for this chunk's sparse rows into SMEM (<= 16 rows)
    const int total_u4 = (chunk_nr * 4 * ID) >> 3;
    for (int idx = tid; idx < total_u4; idx += 256) {
      const int vec = idx >> 4; // lr * 4 + h
      const int d8 = idx & 15;
      const int lr = vec >> 2;
      const int h = vec & 3;
      const int q = s_rows[r_base + lr];
      const size_t q_row = iq_is_qhd
          ? ((size_t)q * 4 + h)
          : ((size_t)h * T_tot + q);
      reinterpret_cast<uint4*>(sQ + (size_t)vec * ID)[d8] =
          reinterpret_cast<const uint4*>(iq + q_row * ID)[d8];
    }
    if (tid < chunk_nr * 4) {
      const int lr = tid >> 2;
      const int h = tid & 3;
      const int q = s_rows[r_base + lr];
      if (iw != nullptr) {
        const size_t idx = (size_t)q * 4 + h;
        sW[lr][h] = iw_is_f32
            ? reinterpret_cast<const float*>(iw)[idx]
            : __bfloat162float(reinterpret_cast<const nv_bfloat16*>(iw)[idx]);
      } else {
        sW[lr][h] = 1.0f;
      }
    }
    __syncthreads();

#pragma unroll
    for (int step = 0; step < 2; ++step) {
      const int b = b_base + step * 16 + hw;
      if (b < lane_nb) {
        const int page_idx = b >> 3;
        const int pg = (page_idx < max_pages) ? __ldg(bt_row + page_idx) : -1;
        float kf[8];
        if (pg >= 0 && pg < num_pool_blocks) {
          if constexpr (IDX_FP8) {
            const uint2 kv = __ldg(
                reinterpret_cast<const uint2*>(index_pool) +
                (((size_t)pg * 8 + (b & 7)) * 16) + lane16);
            const float2 f0 =
                kv_e4m3x2_to_f2(static_cast<unsigned short>(kv.x & 0xFFFFu));
            const float2 f1 =
                kv_e4m3x2_to_f2(static_cast<unsigned short>(kv.x >> 16));
            const float2 f2 =
                kv_e4m3x2_to_f2(static_cast<unsigned short>(kv.y & 0xFFFFu));
            const float2 f3 =
                kv_e4m3x2_to_f2(static_cast<unsigned short>(kv.y >> 16));
            kf[0] = f0.x;
            kf[1] = f0.y;
            kf[2] = f1.x;
            kf[3] = f1.y;
            kf[4] = f2.x;
            kf[5] = f2.y;
            kf[6] = f3.x;
            kf[7] = f3.y;
          } else {
            const uint4 kv = reinterpret_cast<const uint4*>(
                reinterpret_cast<const nv_bfloat16*>(index_pool) +
                ((size_t)pg * 8 + (b & 7)) * ID)[lane16];
            const __nv_bfloat162* kp = reinterpret_cast<const __nv_bfloat162*>(&kv);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
              const float2 f = __bfloat1622float2(kp[j]);
              kf[2 * j] = f.x;
              kf[2 * j + 1] = f.y;
            }
          }
        } else {
#pragma unroll
          for (int j = 0; j < 8; ++j) kf[j] = 0.0f;
        }

        for (int lr = 0; lr < chunk_nr; ++lr) {
          float sum_relu = 0.0f;
#pragma unroll
          for (int h = 0; h < 4; ++h) {
            const uint4 qv = reinterpret_cast<const uint4*>(
                sQ + ((size_t)lr * 4 + h) * ID)[lane16];
            const __nv_bfloat162* qp = reinterpret_cast<const __nv_bfloat162*>(&qv);
            float dot = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
              const float2 f = __bfloat1622float2(qp[j]);
              dot = fmaf(f.x, kf[2 * j], fmaf(f.y, kf[2 * j + 1], dot));
            }
            dot += __shfl_xor_sync(hw_mask, dot, 8, 16);
            dot += __shfl_xor_sync(hw_mask, dot, 4, 16);
            dot += __shfl_xor_sync(hw_mask, dot, 2, 16);
            dot += __shfl_xor_sync(hw_mask, dot, 1, 16);
            sum_relu += sW[lr][h] * fmaxf(dot, 0.0f);
          }
          if (lane16 == 0) {
            scores[(size_t)s_rows[r_base + lr] * score_stride + b] =
                sum_relu * INV_SQRT_ID;
          }
        }
      } else if (has_extra && b < max_eff) {
        const int e_idx = b - lane_nb;
        for (int lr = 0; lr < chunk_nr; ++lr) {
          if (e_idx >= s_rcnt[r_base + lr]) continue;
          const int q = s_rows[r_base + lr];
          const int eid = __ldg(row_extra_ids + q * 4 + e_idx);
          float kf[8];
          if (eid >= 0 && eid < num_extra) {
            const uint4 kv = reinterpret_cast<const uint4*>(
                extra_index_keys + (size_t)eid * ID)[lane16];
            const __nv_bfloat162* kp = reinterpret_cast<const __nv_bfloat162*>(&kv);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
              const float2 f = __bfloat1622float2(kp[j]);
              if constexpr (IDX_FP8) {
                const unsigned short packed =
                    kv_pack_f32x2_to_e4m3x2_rn(f.x, f.y);
                const float2 fq = kv_e4m3x2_to_f2(packed);
                kf[2 * j] = fq.x;
                kf[2 * j + 1] = fq.y;
              } else {
                kf[2 * j] = f.x;
                kf[2 * j + 1] = f.y;
              }
            }
          } else {
#pragma unroll
            for (int j = 0; j < 8; ++j) kf[j] = 0.0f;
          }
          float sum_relu = 0.0f;
#pragma unroll
          for (int h = 0; h < 4; ++h) {
            const uint4 qv = reinterpret_cast<const uint4*>(
                sQ + ((size_t)lr * 4 + h) * ID)[lane16];
            const __nv_bfloat162* qp = reinterpret_cast<const __nv_bfloat162*>(&qv);
            float dot = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
              const float2 f = __bfloat1622float2(qp[j]);
              dot = fmaf(f.x, kf[2 * j], fmaf(f.y, kf[2 * j + 1], dot));
            }
            dot += __shfl_xor_sync(hw_mask, dot, 8, 16);
            dot += __shfl_xor_sync(hw_mask, dot, 4, 16);
            dot += __shfl_xor_sync(hw_mask, dot, 2, 16);
            dot += __shfl_xor_sync(hw_mask, dot, 1, 16);
            sum_relu += sW[lr][h] * fmaxf(dot, 0.0f);
          }
          if (lane16 == 0) {
            scores[(size_t)q * score_stride + b] = sum_relu * INV_SQRT_ID;
          }
        }
      }
    }

    if (r_base + 16 < nr) {
      __syncthreads();
    }
  }
}

__device__ __forceinline__ int pqsa_batch_row_complete(
    const int* __restrict__ row_to_lane,
    const int* __restrict__ query_ends,
    const int* __restrict__ lane_num_blocks,
    const int* __restrict__ row_extra_cnt,
    const int* __restrict__ lane_tree_base_pos,
    int q,
    int num_lanes,
    int max_pages,
    int mask_mode) {
  const int lane = row_to_lane[q];
  const int lane_nb = (lane >= 0 && lane < num_lanes)
      ? min(max(0, lane_num_blocks[lane]), max_pages * 8)
      : 0;
  const int tbase =
      (mask_mode == 1 && lane_tree_base_pos != nullptr && lane >= 0 && lane < num_lanes)
          ? max(0, lane_tree_base_pos[lane])
          : 0;
  if (mask_mode == 1 && row_extra_cnt != nullptr) {
    const int rc = min(4, max(0, row_extra_cnt[q]));
    return (rc > 0) ? (lane_nb + rc) : min(tbase >> 2, lane_nb);
  }
  const int eff_end = (mask_mode == 1) ? tbase : query_ends[q];
  return min(max(0, eff_end) >> 2, lane_nb);
}

// ----------------------------------------------------------------------------
// Kernel 4B: qwen4_qsa_paged_batch_topk_cuda
// Per-row dynamic dense/sparse dispatch + exact radix Top-K (1 <= topk <= 512).
// Grid: dim3(T_tot, 1, 1), Block: dim3(256, 1, 1)
// ----------------------------------------------------------------------------
__global__ __launch_bounds__(256, 4) void qwen4_qsa_paged_batch_topk_cuda(
    const float* __restrict__ scores,
    const int* __restrict__ row_to_lane,
    const int* __restrict__ query_ends,
    const int* __restrict__ lane_num_blocks,
    const int* __restrict__ row_extra_cnt,
    const int* __restrict__ lane_tree_base_pos,
    int* __restrict__ block_ids,
    int* __restrict__ num_selected,
    int* __restrict__ row_is_dense,
    int num_lanes,
    int max_pages,
    int score_stride,
    int topk,
    int mask_mode) {
  const int q = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int complete = pqsa_batch_row_complete(
      row_to_lane, query_ends, lane_num_blocks, row_extra_cnt,
      lane_tree_base_pos, q, num_lanes, max_pages, mask_mode);
  if (complete <= topk) {
    if (tid == 0) {
      row_is_dense[q] = 1;
      num_selected[q] = 0;
    }
    return;
  }
  if (tid == 0) row_is_dense[q] = 0;
  int* out_ids = block_ids + (size_t)q * topk;
  const float* srow = scores + (size_t)q * score_stride;
  pqsa_radix_topk_row(srow, complete, topk, out_ids, tid);
  if (tid == 0) num_selected[q] = topk;
}

)cuda"
R"cuda(
// ----------------------------------------------------------------------------
// Kernel 4B-1: qwen4_qsa_paged_batch_topk_split_stage1_cuda
// 2-Stage Split-K Batch Top-K Stage 1: partitions [0, complete) into num_splits
// 4-float-aligned contiguous slices and extracts each slice's exact local top-K
// (in strictly ascending original block index order). Bit-exact with Kernel 4B!
// Grid: dim3(num_splits, T_tot, 1), Block: dim3(256, 1, 1)
// ----------------------------------------------------------------------------
__global__ __launch_bounds__(256, 4) void qwen4_qsa_paged_batch_topk_split_stage1_cuda(
    const float* __restrict__ scores,
    const int* __restrict__ row_to_lane,
    const int* __restrict__ query_ends,
    const int* __restrict__ lane_num_blocks,
    const int* __restrict__ row_extra_cnt,
    const int* __restrict__ lane_tree_base_pos,
    float* __restrict__ cand_scores,
    int* __restrict__ cand_ids,
    int num_lanes,
    int max_pages,
    int score_stride,
    int cand_row_stride,
    int topk,
    int num_splits,
    int mask_mode) {
  const int split = static_cast<int>(blockIdx.x);
  const int q = static_cast<int>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x);

  const int complete = pqsa_batch_row_complete(
      row_to_lane, query_ends, lane_num_blocks, row_extra_cnt,
      lane_tree_base_pos, q, num_lanes, max_pages, mask_mode);
  const int min_split_complete = max(2048, num_splits * topk);
  if (complete <= min_split_complete) return;

  const int chunk = (((complete + num_splits - 1) / num_splits + 3) & ~3);
  const int start = split * chunk;
  if (start >= complete) return;
  const int end = min(start + chunk, complete);
  const int len = end - start;

  const float* srow = scores + (size_t)q * score_stride;
  const size_t dst_off = (size_t)q * cand_row_stride + (size_t)split * topk;
  float* dst_scores = cand_scores + dst_off;
  int* dst_ids = cand_ids + dst_off;

  if (len <= topk) {
    for (int i = tid; i < len; i += 256) {
      const int orig = start + i;
      dst_scores[i] = srow[orig];
      dst_ids[i] = orig;
    }
    return;
  }

  pqsa_radix_topk_row(srow + start, len, topk, dst_ids, tid);
  __syncthreads();
  for (int i = tid; i < topk; i += 256) {
    const int orig = start + dst_ids[i];
    dst_scores[i] = srow[orig];
    dst_ids[i] = orig;
  }
}

// ----------------------------------------------------------------------------
// Kernel 4B-2: qwen4_qsa_paged_batch_topk_split_stage2_cuda
// 2-Stage Split-K Batch Top-K Stage 2: merges Stage 1's contiguous ascending-ID
// candidate list into the exact final top-K (preserving exact smaller-orig-ID
// tie-breaking and strictly ascending output order). Short/dense rows in a
// mixed multi-lane batch fall back directly to single-pass pqsa_radix_topk_row.
// Grid: dim3(T_tot, 1, 1), Block: dim3(256, 1, 1)
// ----------------------------------------------------------------------------
__global__ __launch_bounds__(256, 4) void qwen4_qsa_paged_batch_topk_split_stage2_cuda(
    const float* __restrict__ scores,
    const float* __restrict__ cand_scores,
    const int* __restrict__ cand_ids,
    const int* __restrict__ row_to_lane,
    const int* __restrict__ query_ends,
    const int* __restrict__ lane_num_blocks,
    const int* __restrict__ row_extra_cnt,
    const int* __restrict__ lane_tree_base_pos,
    int* __restrict__ block_ids,
    int* __restrict__ num_selected,
    int* __restrict__ row_is_dense,
    int num_lanes,
    int max_pages,
    int score_stride,
    int cand_row_stride,
    int topk,
    int num_splits,
    int mask_mode) {
  const int q = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);

  const int complete = pqsa_batch_row_complete(
      row_to_lane, query_ends, lane_num_blocks, row_extra_cnt,
      lane_tree_base_pos, q, num_lanes, max_pages, mask_mode);
  if (complete <= topk) {
    if (tid == 0) {
      row_is_dense[q] = 1;
      num_selected[q] = 0;
    }
    return;
  }
  if (tid == 0) row_is_dense[q] = 0;
  int* out_ids = block_ids + (size_t)q * topk;

  const int min_split_complete = max(2048, num_splits * topk);
  if (complete <= min_split_complete) {
    const float* srow = scores + (size_t)q * score_stride;
    pqsa_radix_topk_row(srow, complete, topk, out_ids, tid);
    if (tid == 0) num_selected[q] = topk;
    return;
  }

  const int chunk = (((complete + num_splits - 1) / num_splits + 3) & ~3);
  const int full_splits = complete / chunk;
  const int rem = complete - full_splits * chunk;
  const int n_cand = full_splits * topk + min(rem, topk);

  const float* c_scores = cand_scores + (size_t)q * cand_row_stride;
  const int* c_ids = cand_ids + (size_t)q * cand_row_stride;
  if (n_cand <= topk) {
    for (int i = tid; i < n_cand; i += 256) {
      out_ids[i] = c_ids[i];
    }
    if (tid == 0) num_selected[q] = n_cand;
    return;
  }

  pqsa_radix_topk_row(c_scores, n_cand, topk, out_ids, tid);
  __syncthreads();
  for (int i = tid; i < topk; i += 256) {
    out_ids[i] = c_ids[out_ids[i]];
  }
  if (tid == 0) num_selected[q] = topk;
}

// ----------------------------------------------------------------------------
// Kernel 4D: qwen4_qsa_paged_batch_reduce_cuda (Split-K online-softmax reduce)
// partial_O [Hkv, num_splits, T_tot, gqa, 256] -> out [1, Hq, T_tot, 256] BF16
// Grid: dim3(T_tot * gqa, Hkv, 1), Block: dim3(32, 1, 1)
// ----------------------------------------------------------------------------
__global__ __launch_bounds__(32, 8) void qwen4_qsa_paged_batch_reduce_cuda(
    const nv_bfloat16* __restrict__ partial_O,
    const float* __restrict__ partial_m,
    const float* __restrict__ partial_l,
    nv_bfloat16* __restrict__ out,
    int Hkv,
    int gqa,
    int T_tot,
    int num_splits) {
  constexpr int D = 256;
  const int mq = static_cast<int>(blockIdx.x);
  const int q = mq / gqa;
  const int gh = mq - q * gqa;
  const int hkv = static_cast<int>(blockIdx.y);
  const int lane = static_cast<int>(threadIdx.x);
  const int M = T_tot * gqa;
  const long long h_base = (long long)hkv * num_splits;

  float max_m = -1e30f;
  for (int s = 0; s < num_splits; ++s) {
    max_m = fmaxf(max_m, partial_m[(h_base + s) * M + mq]);
  }
  float acc[8] = {};
  float total_l = 0.0f;
  for (int s = 0; s < num_splits; ++s) {
    const long long idx = (h_base + s) * M + mq;
    const float ls = partial_l[idx];
    if (ls > 0.0f) {
      const float w = ls * pqsa_exp2f(partial_m[idx] - max_m);
      total_l += w;
      const uint4 ov = reinterpret_cast<const uint4*>(partial_O + idx * D)[lane];
      const __nv_bfloat162* op = reinterpret_cast<const __nv_bfloat162*>(&ov);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float2 f = __bfloat1622float2(op[j]);
        acc[2 * j] = fmaf(w, f.x, acc[2 * j]);
        acc[2 * j + 1] = fmaf(w, f.y, acc[2 * j + 1]);
      }
    }
  }
  const float inv = (total_l > 0.0f) ? (1.0f / total_l) : 0.0f;
  uint4 ov_out;
  __nv_bfloat162* op_out = reinterpret_cast<__nv_bfloat162*>(&ov_out);
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    op_out[j] = __floats2bfloat162_rn(acc[2 * j] * inv, acc[2 * j + 1] * inv);
  }
  const long long out_off =
      ((long long)hkv * gqa + gh) * ((long long)T_tot * D) + (long long)q * D;
  reinterpret_cast<uint4*>(out + out_off)[lane] = ov_out;
}
)cuda"
R"cuda(
// ----------------------------------------------------------------------------
// Kernel 4C: qwen4_qsa_paged_batch_sdpa_cuda<SPLIT_K, MASK_MODE, ALL_DENSE>
// 4-warp D-split BF16 Tensor-Core Split-K Paged SDPA (41.5 KB SMEM, 2 CTAs/SM).
// Handles AR decode (T=1), linear DFlash2 verify (T=2..4), tree DFlash2 verify
// (T=2..32, MASK_MODE=1), and multi-lane batches (L=1..32, mixed dense/sparse)!
// Grid: dim3(num_splits, T_tot, Hkv), Block: dim3(32, 4, 1)
// ----------------------------------------------------------------------------
template <bool IS_NVFP4>
__device__ __forceinline__ void pqsa_load_paged_kv256_tile(
    nv_bfloat16* dst, const void* pool_base, const unsigned char* scales_base,
    int Hkv, int hkv, const int* s_pg, const int* s_off, int tid) {
  if constexpr (IS_NVFP4) {
    const int r0 = tid >> 4;
    const int g = tid & 15;
    const uint2* p_u2 = reinterpret_cast<const uint2*>(pool_base);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int r = r0 + i * 8;
      const int pg = s_pg[r];
      uint4 lo = make_uint4(0u, 0u, 0u, 0u);
      uint4 hi = make_uint4(0u, 0u, 0u, 0u);
      if (pg >= 0) {
        const long long g_off =
            (((long long)pg * Hkv + hkv) * 32LL + s_off[r]) * 16LL + g;
        kv_dequant_group16_nvfp4_to_bf16_u4x2(
            __ldg(p_u2 + g_off), __ldg(scales_base + g_off), lo, hi);
      }
      *reinterpret_cast<uint4*>(&dst[pqsa_swiz256(r, g * 2)]) = lo;
      *reinterpret_cast<uint4*>(&dst[pqsa_swiz256(r, g * 2 + 1)]) = hi;
    }
  } else {
    const nv_bfloat16* p_bf16 = reinterpret_cast<const nv_bfloat16*>(pool_base);
#pragma unroll
    for (int idx = tid; idx < 1024; idx += 128) {
      const int r = idx >> 5;
      const int c8 = idx & 31;
      const int pg = s_pg[r];
      const bool ok = (pg >= 0);
      const nv_bfloat16* gp = ok
          ? (p_bf16 + (((long long)pg * Hkv + hkv) * 32 + s_off[r]) * 256 + c8 * 8)
          : p_bf16;
      pqsa_cp16_zfill(&dst[pqsa_swiz256(r, c8)], gp, ok);
    }
    ptx_cp_commit();
  }
}

template <bool SPLIT_K, int MASK_MODE, bool ALL_DENSE, bool IS_NVFP4>
__global__ __launch_bounds__(128, 2) void qwen4_qsa_paged_batch_sdpa_cuda(
    const nv_bfloat16* __restrict__ Q,
    const void* __restrict__ k_pool,
    const void* __restrict__ v_pool,
    const unsigned char* __restrict__ k_scales,
    const unsigned char* __restrict__ v_scales,
    const int* __restrict__ block_table,
    const int* __restrict__ row_to_lane,
    const int* __restrict__ query_ends,
    const int* __restrict__ lane_num_blocks,
    const int* __restrict__ block_ids,
    const int* __restrict__ num_selected,
    const int* __restrict__ row_is_dense,
    const unsigned int* __restrict__ tree_mask,
    const int* __restrict__ lane_tree_base_pos,
    const int* __restrict__ lane_tree_len,
    const int* __restrict__ extra_kv_slots,
    const int* __restrict__ row_extra_ids,
    const int* __restrict__ row_extra_cnt,
    const unsigned int* __restrict__ tail_mask,
    nv_bfloat16* __restrict__ out_or_po,
    float* __restrict__ partial_m,
    float* __restrict__ partial_l,
    int Hkv,
    int gqa,
    int T_tot,
    int num_lanes,
    int max_pages,
    int num_pool_blocks,
    int num_extra,
    int topk,
    float scale_log2,
    int num_splits) {
  constexpr int D = 256;
  constexpr int BN = 32;
  const int split = static_cast<int>(blockIdx.x);
  const int q = static_cast<int>(blockIdx.y);
  const int hkv = static_cast<int>(blockIdx.z);
  const int lane = static_cast<int>(threadIdx.x);
  const int warp = static_cast<int>(threadIdx.y);
  const int tid = warp * 32 + lane;
  const int group_id = lane >> 2;
  const int tid_in_grp = lane & 3;
  const int row0 = group_id;
  const int row1 = group_id + 8;

  const int req_lane = row_to_lane[q];
  const bool lane_valid = (req_lane >= 0 && req_lane < num_lanes);
  const int* bt_row = lane_valid ? (block_table + (size_t)req_lane * max_pages) : nullptr;
  const int max_kv = max_pages * 32;
  const int q_end = lane_valid ? min(max(0, query_ends[q]), max_kv) : 0;
  const int is_dense = ALL_DENSE ? 1 : row_is_dense[q];
  const unsigned int tmask = (MASK_MODE == 1) ? tree_mask[q] : 0u;
  const int lane_tbase =
      (MASK_MODE == 1 && lane_valid && lane_tree_base_pos != nullptr)
          ? max(0, lane_tree_base_pos[req_lane])
          : 0;
  const int lane_tlen =
      (MASK_MODE == 1 && lane_valid && lane_tree_len != nullptr)
          ? min(32, max(0, lane_tree_len[req_lane]))
          : 0;
  const bool has_extra =
      (MASK_MODE == 1) && (!ALL_DENSE) && (extra_kv_slots != nullptr);
  const int extra_cnt = has_extra ? min(4, max(0, row_extra_cnt[q])) : 0;
  const unsigned int eff_tail_mask = has_extra ? tail_mask[q] : tmask;
  const unsigned int valid_tmask =
      (lane_tlen >= 32)
          ? eff_tail_mask
          : ((lane_tlen > 0) ? (eff_tail_mask & ((1u << lane_tlen) - 1u)) : 0u);
  const int lane_nb =
      lane_valid ? min(max(0, lane_num_blocks[req_lane]), max_pages * 8) : 0;

  int num_blk_tiles = 0;
  int num_sel = 0;
  int tail_start = 0;
  int comm_tail_len = 0;
  int num_comm_tail_tiles = 0;
  bool fused_tree_tail = false;
  int prefix_len = 0;
  int total_tiles = 0;

  if (is_dense) {
    if constexpr (MASK_MODE == 0) {
      prefix_len = q_end;
      num_blk_tiles = (prefix_len + 31) >> 5;
      total_tiles = num_blk_tiles;
    } else {
      prefix_len = min(lane_tbase, max_kv);
      num_blk_tiles = (prefix_len + 31) >> 5;
      total_tiles = num_blk_tiles + (lane_tlen > 0 ? 1 : 0);
    }
  } else {
    num_sel = num_selected[q];
    num_blk_tiles = (num_sel + 7) >> 3;
    if constexpr (MASK_MODE == 0) {
      const int comp = min(q_end >> 2, lane_nb);
      tail_start = comp << 2;
      comm_tail_len = max(0, q_end - tail_start);
      num_comm_tail_tiles = (comm_tail_len + 31) >> 5;
      total_tiles = num_blk_tiles + num_comm_tail_tiles;
    } else {
      prefix_len = min(lane_tbase, max_kv);
      if (has_extra && extra_cnt > 0) {
        tail_start = prefix_len;
        comm_tail_len = 0;
      } else {
        const int comp = min(prefix_len >> 2, lane_nb);
        tail_start = comp << 2;
        comm_tail_len = max(0, prefix_len - tail_start);
      }
      const bool has_tail =
          !(has_extra && comm_tail_len == 0 && valid_tmask == 0u);
      fused_tree_tail = has_tail && (comm_tail_len + lane_tlen <= 32);
      num_comm_tail_tiles =
          (!has_tail || fused_tree_tail) ? 0 : ((comm_tail_len + 31) >> 5);
      total_tiles = num_blk_tiles + num_comm_tail_tiles + (has_tail ? 1 : 0);
    }
  }

  const int tiles_per_split = (total_tiles + num_splits - 1) / num_splits;
  const int tile_start = split * tiles_per_split;
  const int tile_end = min(tile_start + tiles_per_split, total_tiles);
  const int* blk_row = (!ALL_DENSE && !is_dense) ? (block_ids + (size_t)q * topk) : nullptr;

  // Static SMEM: 16384 + 16384 + 8192 + 512 = 41472 B (<= 48 KB -> 2 CTAs/SM)
  __shared__ __align__(128) nv_bfloat16 sK[BN * D];
  __shared__ __align__(128) nv_bfloat16 sV[BN * D];
  __shared__ __align__(16) float sS[4][16][32];
  __shared__ int s_pg[2][32];
  __shared__ int s_off[2][32];

  const long long q_head_stride = (long long)T_tot * D;
  const nv_bfloat16* Q_base =
      Q + (long long)hkv * gqa * q_head_stride + (long long)q * D;
  const nv_bfloat16* q_ptr0 =
      (row0 < gqa) ? (Q_base + (long long)row0 * q_head_stride + warp * 64) : nullptr;
  const nv_bfloat16* q_ptr1 =
      (row1 < gqa) ? (Q_base + (long long)row1 * q_head_stride + warp * 64) : nullptr;
  unsigned int q_reg[4][4];
#pragma unroll
  for (int kt = 0; kt < 4; ++kt) {
    const int k = kt * 16;
    q_reg[kt][0] = q_ptr0 ? __ldg(reinterpret_cast<const unsigned int*>(q_ptr0 + k + 2 * tid_in_grp)) : 0u;
    q_reg[kt][2] = q_ptr0 ? __ldg(reinterpret_cast<const unsigned int*>(q_ptr0 + k + 8 + 2 * tid_in_grp)) : 0u;
    q_reg[kt][1] = q_ptr1 ? __ldg(reinterpret_cast<const unsigned int*>(q_ptr1 + k + 2 * tid_in_grp)) : 0u;
    q_reg[kt][3] = q_ptr1 ? __ldg(reinterpret_cast<const unsigned int*>(q_ptr1 + k + 8 + 2 * tid_in_grp)) : 0u;
  }

  float accO[8][4];
#pragma unroll
  for (int t = 0; t < 8; ++t) {
    accO[t][0] = 0.0f;
    accO[t][1] = 0.0f;
    accO[t][2] = 0.0f;
    accO[t][3] = 0.0f;
  }
  float m_row0 = -1e30f;
  float m_row1 = -1e30f;
  float l_row0 = 0.0f;
  float l_row1 = 0.0f;

  auto fill_kpos = [&](int tile_idx, int buf) {
    if (tid < 32) {
      int kp = -1;
      int pg = -1;
      int off = 0;
      if (is_dense) {
        if (tile_idx < num_blk_tiles) {
          const int cand = tile_idx * 32 + tid;
          if (cand < prefix_len) kp = cand;
        } else if constexpr (MASK_MODE == 1) {
          if (tid < lane_tlen && ((tmask >> tid) & 1u)) {
            const int cand = lane_tbase + tid;
            if (cand >= 0 && cand < q_end) kp = cand;
          }
        }
      } else {
        if (tile_idx < num_blk_tiles) {
          const int slot = tile_idx * 8 + (tid >> 2);
          if (slot < num_sel) {
            const int blk = __ldg(blk_row + slot);
            if (blk >= 0) {
              if constexpr (MASK_MODE == 1) {
                if (has_extra && blk >= lane_nb) {
                  const int e_idx = blk - lane_nb;
                  if (e_idx < extra_cnt) {
                    const int eid = __ldg(row_extra_ids + q * 4 + e_idx);
                    if (eid >= 0 && eid < num_extra) {
                      const int phys_slot =
                          __ldg(extra_kv_slots + eid * 4 + (tid & 3));
                      if (phys_slot >= 0) {
                        const int p = phys_slot >> 5;
                        if (p < num_pool_blocks) {
                          pg = p;
                          off = phys_slot & 31;
                        }
                      }
                    }
                  }
                } else {
                  const int cand = blk * 4 + (tid & 3);
                  if (cand < prefix_len) kp = cand;
                }
              } else {
                const int cand = blk * 4 + (tid & 3);
                if (cand < q_end) kp = cand;
              }
            }
          }
        } else if (tile_idx < num_blk_tiles + num_comm_tail_tiles) {
          const int t_off = (tile_idx - num_blk_tiles) * 32 + tid;
          if (t_off < comm_tail_len) kp = tail_start + t_off;
        } else if constexpr (MASK_MODE == 1) {
          if (fused_tree_tail) {
            if (tid < comm_tail_len) {
              kp = tail_start + tid;
            } else {
              const int j = tid - comm_tail_len;
              if (j < lane_tlen && ((valid_tmask >> j) & 1u)) {
                const int cand = lane_tbase + j;
                if (cand >= 0 && cand < q_end) kp = cand;
              }
            }
          } else {
            if (tid < lane_tlen && ((valid_tmask >> tid) & 1u)) {
              const int cand = lane_tbase + tid;
              if (cand >= 0 && cand < q_end) kp = cand;
            }
          }
        }
      }
      if (kp >= 0 && bt_row != nullptr) {
        const int pidx = kp >> 5;
        if (pidx < max_pages) {
          const int phys = __ldg(bt_row + pidx);
          if (phys >= 0 && phys < num_pool_blocks) {
            pg = phys;
            off = kp & 31;
          }
        }
      }
      s_pg[buf][tid] = pg;
      s_off[buf][tid] = off;
    }
  };

  const int k_ld_r0 = ((lane >> 4) * 8) + (lane & 7);
  const int k_ld_c8_base = warp * 8 + ((lane >> 3) & 1);
  const int v_ld_r0 = lane & 15;
  const int v_ld_c8_base = warp * 8 + ((lane >> 4) & 1);

  if (tile_start < tile_end) {
    fill_kpos(tile_start, tile_start & 1);
    __syncthreads();
    pqsa_load_paged_kv256_tile<IS_NVFP4>(
        sK, k_pool, k_scales, Hkv, hkv, s_pg[tile_start & 1], s_off[tile_start & 1], tid);
  }
)cuda"
R"cuda(
  for (int tile = tile_start; tile < tile_end; ++tile) {
    const int cur = tile & 1;
    const int nxt = cur ^ 1;
    if constexpr (!IS_NVFP4) ptx_cp_wait<0>();
    __syncthreads();

    pqsa_load_paged_kv256_tile<IS_NVFP4>(
        sV, v_pool, v_scales, Hkv, hkv, s_pg[cur], s_off[cur], tid);
    if (tile + 1 < tile_end) {
      fill_kpos(tile + 1, nxt);
    }

    float s_acc[4][4] = {};
#pragma unroll
    for (int kt = 0; kt < 4; ++kt) {
      const int c8 = k_ld_c8_base + kt * 2;
      unsigned int b0, b1, b2, b3;
      pqsa_ldmatrix4(b0, b1, b2, b3, &sK[pqsa_swiz256(k_ld_r0, c8)]);
      pqsa_mma_m16n8k16_bf16(
          s_acc[0][0], s_acc[0][1], s_acc[0][2], s_acc[0][3],
          q_reg[kt][0], q_reg[kt][1], q_reg[kt][2], q_reg[kt][3],
          b0, b1, s_acc[0][0], s_acc[0][1], s_acc[0][2], s_acc[0][3]);
      pqsa_mma_m16n8k16_bf16(
          s_acc[1][0], s_acc[1][1], s_acc[1][2], s_acc[1][3],
          q_reg[kt][0], q_reg[kt][1], q_reg[kt][2], q_reg[kt][3],
          b2, b3, s_acc[1][0], s_acc[1][1], s_acc[1][2], s_acc[1][3]);
      pqsa_ldmatrix4(b0, b1, b2, b3, &sK[pqsa_swiz256(k_ld_r0 + 16, c8)]);
      pqsa_mma_m16n8k16_bf16(
          s_acc[2][0], s_acc[2][1], s_acc[2][2], s_acc[2][3],
          q_reg[kt][0], q_reg[kt][1], q_reg[kt][2], q_reg[kt][3],
          b0, b1, s_acc[2][0], s_acc[2][1], s_acc[2][2], s_acc[2][3]);
      pqsa_mma_m16n8k16_bf16(
          s_acc[3][0], s_acc[3][1], s_acc[3][2], s_acc[3][3],
          q_reg[kt][0], q_reg[kt][1], q_reg[kt][2], q_reg[kt][3],
          b2, b3, s_acc[3][0], s_acc[3][1], s_acc[3][2], s_acc[3][3]);
    }
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      const int c0 = nt * 8 + 2 * tid_in_grp;
      sS[warp][row0][c0] = s_acc[nt][0];
      sS[warp][row0][c0 + 1] = s_acc[nt][1];
      sS[warp][row1][c0] = s_acc[nt][2];
      sS[warp][row1][c0 + 1] = s_acc[nt][3];
    }

    if constexpr (!IS_NVFP4) ptx_cp_wait<0>();
    __syncthreads();

    if (tile + 1 < tile_end) {
      pqsa_load_paged_kv256_tile<IS_NVFP4>(
          sK, k_pool, k_scales, Hkv, hkv, s_pg[nxt], s_off[nxt], tid);
    }

    float local_max0 = -1e30f;
    float local_max1 = -1e30f;
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      const int c0 = nt * 8 + 2 * tid_in_grp;
      const int c1 = c0 + 1;
      const bool v0 = (s_pg[cur][c0] >= 0);
      const bool v1 = (s_pg[cur][c1] >= 0);
      const float r00 = (sS[0][row0][c0] + sS[1][row0][c0]) + (sS[2][row0][c0] + sS[3][row0][c0]);
      const float r01 = (sS[0][row0][c1] + sS[1][row0][c1]) + (sS[2][row0][c1] + sS[3][row0][c1]);
      const float r10 = (sS[0][row1][c0] + sS[1][row1][c0]) + (sS[2][row1][c0] + sS[3][row1][c0]);
      const float r11 = (sS[0][row1][c1] + sS[1][row1][c1]) + (sS[2][row1][c1] + sS[3][row1][c1]);
      s_acc[nt][0] = v0 ? (r00 * scale_log2) : -1e30f;
      s_acc[nt][1] = v1 ? (r01 * scale_log2) : -1e30f;
      s_acc[nt][2] = v0 ? (r10 * scale_log2) : -1e30f;
      s_acc[nt][3] = v1 ? (r11 * scale_log2) : -1e30f;
      local_max0 = fmaxf(local_max0, fmaxf(s_acc[nt][0], s_acc[nt][1]));
      local_max1 = fmaxf(local_max1, fmaxf(s_acc[nt][2], s_acc[nt][3]));
    }
    local_max0 = fmaxf(local_max0, __shfl_xor_sync(0xffffffffu, local_max0, 1));
    local_max0 = fmaxf(local_max0, __shfl_xor_sync(0xffffffffu, local_max0, 2));
    local_max1 = fmaxf(local_max1, __shfl_xor_sync(0xffffffffu, local_max1, 1));
    local_max1 = fmaxf(local_max1, __shfl_xor_sync(0xffffffffu, local_max1, 2));

    const float new_m0 = fmaxf(m_row0, local_max0);
    const float new_m1 = fmaxf(m_row1, local_max1);

    float local_sum0 = 0.0f;
    float local_sum1 = 0.0f;
    unsigned int p_frag[2][4];
#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      const int nt0 = ks * 2;
      const int nt1 = ks * 2 + 1;
      const float p00 = (s_acc[nt0][0] > -1e20f) ? pqsa_exp2f(s_acc[nt0][0] - new_m0) : 0.0f;
      const float p01 = (s_acc[nt0][1] > -1e20f) ? pqsa_exp2f(s_acc[nt0][1] - new_m0) : 0.0f;
      const float p10 = (s_acc[nt0][2] > -1e20f) ? pqsa_exp2f(s_acc[nt0][2] - new_m1) : 0.0f;
      const float p11 = (s_acc[nt0][3] > -1e20f) ? pqsa_exp2f(s_acc[nt0][3] - new_m1) : 0.0f;
      const float p02 = (s_acc[nt1][0] > -1e20f) ? pqsa_exp2f(s_acc[nt1][0] - new_m0) : 0.0f;
      const float p03 = (s_acc[nt1][1] > -1e20f) ? pqsa_exp2f(s_acc[nt1][1] - new_m0) : 0.0f;
      const float p12 = (s_acc[nt1][2] > -1e20f) ? pqsa_exp2f(s_acc[nt1][2] - new_m1) : 0.0f;
      const float p13 = (s_acc[nt1][3] > -1e20f) ? pqsa_exp2f(s_acc[nt1][3] - new_m1) : 0.0f;
      local_sum0 += (p00 + p01) + (p02 + p03);
      local_sum1 += (p10 + p11) + (p12 + p13);
      p_frag[ks][0] = pqsa_pack_bf16x2(p00, p01);
      p_frag[ks][1] = pqsa_pack_bf16x2(p10, p11);
      p_frag[ks][2] = pqsa_pack_bf16x2(p02, p03);
      p_frag[ks][3] = pqsa_pack_bf16x2(p12, p13);
    }
    local_sum0 += __shfl_xor_sync(0xffffffffu, local_sum0, 1);
    local_sum0 += __shfl_xor_sync(0xffffffffu, local_sum0, 2);
    local_sum1 += __shfl_xor_sync(0xffffffffu, local_sum1, 1);
    local_sum1 += __shfl_xor_sync(0xffffffffu, local_sum1, 2);

    pqsa_online_softmax_rescale<8>(
        new_m0, new_m1, local_sum0, local_sum1,
        accO, m_row0, m_row1, l_row0, l_row1);

#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      const int vr = ks * 16 + v_ld_r0;
#pragma unroll
      for (int dt = 0; dt < 4; ++dt) {
        const int c8 = v_ld_c8_base + dt * 2;
        unsigned int b0, b1, b2, b3;
        pqsa_ldmatrix4_trans(b0, b1, b2, b3, &sV[pqsa_swiz256(vr, c8)]);
        const int nt0 = dt * 2;
        const int nt1 = dt * 2 + 1;
        pqsa_mma_m16n8k16_bf16(
            accO[nt0][0], accO[nt0][1], accO[nt0][2], accO[nt0][3],
            p_frag[ks][0], p_frag[ks][1], p_frag[ks][2], p_frag[ks][3],
            b0, b1, accO[nt0][0], accO[nt0][1], accO[nt0][2], accO[nt0][3]);
        pqsa_mma_m16n8k16_bf16(
            accO[nt1][0], accO[nt1][1], accO[nt1][2], accO[nt1][3],
            p_frag[ks][0], p_frag[ks][1], p_frag[ks][2], p_frag[ks][3],
            b2, b3, accO[nt1][0], accO[nt1][1], accO[nt1][2], accO[nt1][3]);
      }
    }
  }

  const float inv0 = (l_row0 > 0.0f) ? (1.0f / l_row0) : 0.0f;
  const float inv1 = (l_row1 > 0.0f) ? (1.0f / l_row1) : 0.0f;
  if constexpr (SPLIT_K) {
    const long long base_split =
        (((long long)hkv * num_splits + split) * T_tot + q) * gqa;
    if (row0 < gqa) {
      if (warp == 0 && tid_in_grp == 0) {
        partial_m[base_split + row0] = m_row0;
        partial_l[base_split + row0] = l_row0;
      }
      nv_bfloat16* dst0 = out_or_po + (base_split + row0) * D + warp * 64;
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) {
        *reinterpret_cast<unsigned int*>(dst0 + nt * 8 + 2 * tid_in_grp) =
            pqsa_pack_bf16x2(accO[nt][0] * inv0, accO[nt][1] * inv0);
      }
    }
    if (row1 < gqa) {
      if (warp == 0 && tid_in_grp == 0) {
        partial_m[base_split + row1] = m_row1;
        partial_l[base_split + row1] = l_row1;
      }
      nv_bfloat16* dst1 = out_or_po + (base_split + row1) * D + warp * 64;
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) {
        *reinterpret_cast<unsigned int*>(dst1 + nt * 8 + 2 * tid_in_grp) =
            pqsa_pack_bf16x2(accO[nt][2] * inv1, accO[nt][3] * inv1);
      }
    }
  } else {
    nv_bfloat16* O_base =
        out_or_po + (long long)hkv * gqa * q_head_stride + (long long)q * D;
    if (row0 < gqa) {
      nv_bfloat16* dst0 = O_base + (long long)row0 * q_head_stride + warp * 64;
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) {
        *reinterpret_cast<unsigned int*>(dst0 + nt * 8 + 2 * tid_in_grp) =
            pqsa_pack_bf16x2(accO[nt][0] * inv0, accO[nt][1] * inv0);
      }
    }
    if (row1 < gqa) {
      nv_bfloat16* dst1 = O_base + (long long)row1 * q_head_stride + warp * 64;
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) {
        *reinterpret_cast<unsigned int*>(dst1 + nt * 8 + 2 * tid_in_grp) =
            pqsa_pack_bf16x2(accO[nt][2] * inv1, accO[nt][3] * inv1);
      }
    }
  }
}
)cuda"
R"cuda(
// ============================================================================
// Paged Gather, Window Gather, and In-Place Row Compaction Helpers
// ============================================================================

// ----------------------------------------------------------------------------
// Kernel 5A: qwen4_gather_pages_cuda<CACHE_MODE, VEC8>
// CACHE_MODE: 0 = BF16, 1 = INT8, 2 = NVFP4 (uint8 packed + uint8 UE4M3 scale)
// Gathers [1, Hkv, N, D] BF16 keys & values from token-major paged KV pools
// by absolute slot index.
// ----------------------------------------------------------------------------
template <int CACHE_MODE, bool VEC8>
__global__ __launch_bounds__(256) void qwen4_gather_pages_cuda(
    const void* __restrict__ k_pool,
    const void* __restrict__ v_pool,
    const void* __restrict__ k_scales,
    const void* __restrict__ v_scales,
    const int* __restrict__ slots,
    nv_bfloat16* __restrict__ out_k,
    nv_bfloat16* __restrict__ out_v,
    int Hkv,
    int N,
    int D,
    int block_size,
    int num_pool_blocks) {
  if constexpr (CACHE_MODE == 2) {
    // 1 thread per 16-element NVFP4 group -> reads uint2 (8B) + uint8 scale -> writes 2x uint4 BF16.
    const int num_groups = D >> 4;
    const size_t total = (size_t)Hkv * N * num_groups;
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int g = static_cast<int>(idx % num_groups);
    const size_t ht = idx / num_groups;
    const int t = static_cast<int>(ht % N);
    const int h = static_cast<int>(ht / N);
    const int slot = slots[t];
    const long long cap = (long long)num_pool_blocks * block_size;
    uint4 k_lo = make_uint4(0u, 0u, 0u, 0u);
    uint4 k_hi = make_uint4(0u, 0u, 0u, 0u);
    uint4 v_lo = make_uint4(0u, 0u, 0u, 0u);
    uint4 v_hi = make_uint4(0u, 0u, 0u, 0u);
    if (slot >= 0 && (long long)slot < cap) {
      const int blk = slot / block_size;
      const int off = slot - blk * block_size;
      const size_t si = ((size_t)blk * Hkv + h) * block_size + off;
      const size_t g_off = si * num_groups + g;
      const uint2 kp = reinterpret_cast<const uint2*>(k_pool)[g_off];
      const uint2 vp = reinterpret_cast<const uint2*>(v_pool)[g_off];
      const unsigned char ks = reinterpret_cast<const unsigned char*>(k_scales)[g_off];
      const unsigned char vs = reinterpret_cast<const unsigned char*>(v_scales)[g_off];
      kv_dequant_group16_nvfp4_to_bf16_u4x2(kp, ks, k_lo, k_hi);
      kv_dequant_group16_nvfp4_to_bf16_u4x2(vp, vs, v_lo, v_hi);
    }
    uint4* ok4 = reinterpret_cast<uint4*>(out_k);
    uint4* ov4 = reinterpret_cast<uint4*>(out_v);
    ok4[idx * 2] = k_lo;
    ok4[idx * 2 + 1] = k_hi;
    ov4[idx * 2] = v_lo;
    ov4[idx * 2 + 1] = v_hi;
    return;
  }

  if constexpr (CACHE_MODE == 0 && VEC8) {
    const int d_u4 = D >> 3;
    const size_t total = (size_t)Hkv * N * d_u4;
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int d8 = static_cast<int>(idx % d_u4);
    const size_t ht = idx / d_u4;
    const int t = static_cast<int>(ht % N);
    const int h = static_cast<int>(ht / N);
    const int slot = slots[t];
    const long long cap = (long long)num_pool_blocks * block_size;
    uint4 kv = make_uint4(0u, 0u, 0u, 0u);
    uint4 vv = make_uint4(0u, 0u, 0u, 0u);
    if (slot >= 0 && (long long)slot < cap) {
      const int blk = slot / block_size;
      const int off = slot - blk * block_size;
      const size_t row_u4 = (((size_t)blk * Hkv + h) * block_size + off) * d_u4;
      kv = reinterpret_cast<const uint4*>(k_pool)[row_u4 + d8];
      vv = reinterpret_cast<const uint4*>(v_pool)[row_u4 + d8];
    }
    reinterpret_cast<uint4*>(out_k)[idx] = kv;
    reinterpret_cast<uint4*>(out_v)[idx] = vv;
    return;
  }

  const size_t total = (size_t)Hkv * N * D;
  const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int d = static_cast<int>(idx % D);
  const size_t ht = idx / D;
  const int t = static_cast<int>(ht % N);
  const int h = static_cast<int>(ht / N);
  const int slot = slots[t];
  const long long cap = (long long)num_pool_blocks * block_size;
  if (slot < 0 || (long long)slot >= cap) {
    out_k[idx] = __float2bfloat16_rn(0.0f);
    out_v[idx] = __float2bfloat16_rn(0.0f);
    return;
  }
  const int blk = slot / block_size;
  const int off = slot - blk * block_size;
  const size_t si = ((size_t)blk * Hkv + h) * block_size + off;
  const size_t ki = si * D + d;
  if constexpr (CACHE_MODE == 1) {
    const signed char kq = reinterpret_cast<const signed char*>(k_pool)[ki];
    const signed char vq = reinterpret_cast<const signed char*>(v_pool)[ki];
    const float* ks_f = reinterpret_cast<const float*>(k_scales);
    const float* vs_f = reinterpret_cast<const float*>(v_scales);
    out_k[idx] = __float2bfloat16_rn(static_cast<float>(kq) * ks_f[si]);
    out_v[idx] = __float2bfloat16_rn(static_cast<float>(vq) * vs_f[si]);
  } else {
    out_k[idx] = reinterpret_cast<const nv_bfloat16*>(k_pool)[ki];
    out_v[idx] = reinterpret_cast<const nv_bfloat16*>(v_pool)[ki];
  }
}
)cuda"
R"cuda(
// ----------------------------------------------------------------------------
// Kernel 5B: qwen4_gather_window_cuda<CACHE_MODE, VEC8>
// CACHE_MODE: 0 = BF16, 1 = INT8, 2 = NVFP4
// Matches Metal mlx_qwen4_gather_window: gathers tokens[N] from paged pool
// (token < base via block table) or fresh_k/fresh_v (base <= token < base+FRESH).
// Out-of-range tokens or invalid block ids zero-fill cleanly.
// ----------------------------------------------------------------------------
template <int CACHE_MODE, bool VEC8>
__global__ __launch_bounds__(256) void qwen4_gather_window_cuda(
    const void* __restrict__ k_pool,
    const void* __restrict__ v_pool,
    const void* __restrict__ k_scales,
    const void* __restrict__ v_scales,
    const int* __restrict__ table,
    const int* __restrict__ tokens,
    const nv_bfloat16* __restrict__ fresh_k,
    const nv_bfloat16* __restrict__ fresh_v,
    nv_bfloat16* __restrict__ out_k,
    nv_bfloat16* __restrict__ out_v,
    int Hkv,
    int N,
    int FRESH,
    int D,
    int base,
    int block_size,
    int table_len,
    int num_pool_blocks) {
  if constexpr (CACHE_MODE == 2) {
    const int num_groups = D >> 4;
    const size_t total = (size_t)Hkv * N * num_groups;
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int g = static_cast<int>(idx % num_groups);
    const size_t ht = idx / num_groups;
    const int t = static_cast<int>(ht % N);
    const int h = static_cast<int>(ht / N);
    const int token = tokens[t];
    uint4 k_lo = make_uint4(0u, 0u, 0u, 0u);
    uint4 k_hi = make_uint4(0u, 0u, 0u, 0u);
    uint4 v_lo = make_uint4(0u, 0u, 0u, 0u);
    uint4 v_hi = make_uint4(0u, 0u, 0u, 0u);
    if (token >= 0 && token < base + FRESH) {
      if (token >= base) {
        const size_t src_g = ((size_t)h * FRESH + (token - base)) * num_groups + g;
        const uint4* fk4 = reinterpret_cast<const uint4*>(fresh_k);
        const uint4* fv4 = reinterpret_cast<const uint4*>(fresh_v);
        k_lo = fk4[src_g * 2];
        k_hi = fk4[src_g * 2 + 1];
        v_lo = fv4[src_g * 2];
        v_hi = fv4[src_g * 2 + 1];
      } else {
        const int pidx = token / block_size;
        if (pidx < table_len) {
          const int blk = table[pidx];
          if (blk >= 0 && blk < num_pool_blocks) {
            const int off = token - pidx * block_size;
            const size_t si = ((size_t)blk * Hkv + h) * block_size + off;
            const size_t g_off = si * num_groups + g;
            const uint2 kp = reinterpret_cast<const uint2*>(k_pool)[g_off];
            const uint2 vp = reinterpret_cast<const uint2*>(v_pool)[g_off];
            const unsigned char ks = reinterpret_cast<const unsigned char*>(k_scales)[g_off];
            const unsigned char vs = reinterpret_cast<const unsigned char*>(v_scales)[g_off];
            kv_dequant_group16_nvfp4_to_bf16_u4x2(kp, ks, k_lo, k_hi);
            kv_dequant_group16_nvfp4_to_bf16_u4x2(vp, vs, v_lo, v_hi);
          }
        }
      }
    }
    uint4* ok4 = reinterpret_cast<uint4*>(out_k);
    uint4* ov4 = reinterpret_cast<uint4*>(out_v);
    ok4[idx * 2] = k_lo;
    ok4[idx * 2 + 1] = k_hi;
    ov4[idx * 2] = v_lo;
    ov4[idx * 2 + 1] = v_hi;
    return;
  }

  if constexpr (CACHE_MODE == 0 && VEC8) {
    const int d_u4 = D >> 3;
    const size_t total = (size_t)Hkv * N * d_u4;
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int d8 = static_cast<int>(idx % d_u4);
    const size_t ht = idx / d_u4;
    const int t = static_cast<int>(ht % N);
    const int h = static_cast<int>(ht / N);
    const int token = tokens[t];
    uint4 kv = make_uint4(0u, 0u, 0u, 0u);
    uint4 vv = make_uint4(0u, 0u, 0u, 0u);
    if (token >= 0 && token < base + FRESH) {
      if (token >= base) {
        const size_t src_u4 = ((size_t)h * FRESH + (token - base)) * d_u4 + d8;
        kv = reinterpret_cast<const uint4*>(fresh_k)[src_u4];
        vv = reinterpret_cast<const uint4*>(fresh_v)[src_u4];
      } else {
        const int pidx = token / block_size;
        if (pidx < table_len) {
          const int blk = table[pidx];
          if (blk >= 0 && blk < num_pool_blocks) {
            const int off = token - pidx * block_size;
            const size_t row_u4 =
                (((size_t)blk * Hkv + h) * block_size + off) * d_u4 + d8;
            kv = reinterpret_cast<const uint4*>(k_pool)[row_u4];
            vv = reinterpret_cast<const uint4*>(v_pool)[row_u4];
          }
        }
      }
    }
    reinterpret_cast<uint4*>(out_k)[idx] = kv;
    reinterpret_cast<uint4*>(out_v)[idx] = vv;
    return;
  }

  const size_t total = (size_t)Hkv * N * D;
  const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int d = static_cast<int>(idx % D);
  const size_t ht = idx / D;
  const int t = static_cast<int>(ht % N);
  const int h = static_cast<int>(ht / N);
  const int token = tokens[t];
  if (token < 0 || token >= base + FRESH) {
    out_k[idx] = __float2bfloat16_rn(0.0f);
    out_v[idx] = __float2bfloat16_rn(0.0f);
    return;
  }
  if (token >= base) {
    const size_t src = ((size_t)h * FRESH + (token - base)) * D + d;
    out_k[idx] = fresh_k[src];
    out_v[idx] = fresh_v[src];
    return;
  }
  const int pidx = token / block_size;
  if (pidx >= table_len) {
    out_k[idx] = __float2bfloat16_rn(0.0f);
    out_v[idx] = __float2bfloat16_rn(0.0f);
    return;
  }
  const int blk = table[pidx];
  if (blk < 0 || blk >= num_pool_blocks) {
    out_k[idx] = __float2bfloat16_rn(0.0f);
    out_v[idx] = __float2bfloat16_rn(0.0f);
    return;
  }
  const int off = token - pidx * block_size;
  const size_t si = ((size_t)blk * Hkv + h) * block_size + off;
  const size_t ki = si * D + d;
  if constexpr (CACHE_MODE == 1) {
    const signed char kq = reinterpret_cast<const signed char*>(k_pool)[ki];
    const signed char vq = reinterpret_cast<const signed char*>(v_pool)[ki];
    const float* ks_f = reinterpret_cast<const float*>(k_scales);
    const float* vs_f = reinterpret_cast<const float*>(v_scales);
    out_k[idx] = __float2bfloat16_rn(static_cast<float>(kq) * ks_f[si]);
    out_v[idx] = __float2bfloat16_rn(static_cast<float>(vq) * vs_f[si]);
  } else {
    out_k[idx] = reinterpret_cast<const nv_bfloat16*>(k_pool)[ki];
    out_v[idx] = reinterpret_cast<const nv_bfloat16*>(v_pool)[ki];
  }
}
)cuda"
R"cuda(
// ----------------------------------------------------------------------------
// Kernel 5C: qwen4_paged_kv_compact_rows_cuda
// In-place compaction of keep <= 16 rows (src_slots[r] -> dst_slots[r]) inside
// BF16 VT k_pool & v_pool [num_blocks, Hkv, block_size, D].
// Stages ALL keep source rows into registers before writing any destination
// row, so arbitrary overlapping chains/permutations/cycles are 100% safe!
// Grid: dim3(2 * Hkv, 1, 1), Block: dim3(threads, 1, 1)
// ----------------------------------------------------------------------------
__global__ __launch_bounds__(256) void qwen4_paged_kv_compact_rows_cuda(
    nv_bfloat16* __restrict__ k_pool,
    nv_bfloat16* __restrict__ v_pool,
    const int* __restrict__ src_slots,
    const int* __restrict__ dst_slots,
    int keep,
    int Hkv,
    int block_size,
    int D,
    long long pool_capacity) {
  const int bh = static_cast<int>(blockIdx.x);
  const bool is_v = (bh >= Hkv);
  const int hkv = is_v ? (bh - Hkv) : bh;
  nv_bfloat16* pool = is_v ? v_pool : k_pool;
  const int tid = static_cast<int>(threadIdx.x);
  const int nthr = static_cast<int>(blockDim.x);

  const bool pool_aligned16 =
      ((reinterpret_cast<unsigned long long>(pool) & 15ull) == 0);
  if (pool_aligned16 && (D & 7) == 0 && (D >> 3) <= nthr) {
    const int d_u4 = D >> 3;
    const bool in_range = (tid < d_u4);
    uint4 staged[16];
    int dst_pg[16];
    int dst_off[16];
    bool active[16];
#pragma unroll
    for (int r = 0; r < 16; ++r) {
      if (in_range && r < keep) {
        const int s = src_slots[r];
        const int d = dst_slots[r];
        if (s >= 0 && (long long)s < pool_capacity &&
            d >= 0 && (long long)d < pool_capacity && s != d) {
          const int spg = s / block_size;
          const int soff = s - spg * block_size;
          const nv_bfloat16* sp =
              pool + (((long long)spg * Hkv + hkv) * block_size + soff) * D;
          staged[r] = reinterpret_cast<const uint4*>(sp)[tid];
          const int dpg = d / block_size;
          dst_pg[r] = dpg;
          dst_off[r] = d - dpg * block_size;
          active[r] = true;
        } else {
          active[r] = false;
        }
      } else {
        active[r] = false;
      }
    }
    __syncthreads();
#pragma unroll
    for (int r = 0; r < 16; ++r) {
      if (active[r]) {
        nv_bfloat16* dp =
            pool + (((long long)dst_pg[r] * Hkv + hkv) * block_size + dst_off[r]) * D;
        reinterpret_cast<uint4*>(dp)[tid] = staged[r];
      }
    }
    return;
  }

  // Generic fallback for non-multiple-of-8, unaligned, or large D
  for (int base = 0; base < D; base += nthr) {
    const int col = base + tid;
    const bool in_range = (col < D);
    nv_bfloat16 staged[16];
    int dst_pg[16];
    int dst_off[16];
    bool active[16];
    for (int r = 0; r < keep; ++r) {
      if (in_range) {
        const int s = src_slots[r];
        const int d = dst_slots[r];
        if (s >= 0 && (long long)s < pool_capacity &&
            d >= 0 && (long long)d < pool_capacity && s != d) {
          const int spg = s / block_size;
          const int soff = s - spg * block_size;
          staged[r] =
              pool[(((long long)spg * Hkv + hkv) * block_size + soff) * D + col];
          const int dpg = d / block_size;
          dst_pg[r] = dpg;
          dst_off[r] = d - dpg * block_size;
          active[r] = true;
        } else {
          active[r] = false;
        }
      } else {
        active[r] = false;
      }
    }
    __syncthreads();
    for (int r = 0; r < keep; ++r) {
      if (active[r]) {
        pool[(((long long)dst_pg[r] * Hkv + hkv) * block_size + dst_off[r]) * D + col] =
            staged[r];
      }
    }
    __syncthreads();
  }
}

// ----------------------------------------------------------------------------
// Kernel 5D: qwen4_paged_kv_compact_rows_nvfp4_cuda
// In-place atomic compaction of keep <= 16 rows across ALL 4 NVFP4 planes:
//   k_pool / v_pool:     [num_blocks, Hkv, block_size, D/2]  uint8 (D/2 = 8 * S_bytes)
//   k_scales / v_scales: [num_blocks, Hkv, block_size, D/16] uint8 (S_bytes)
// 1 warp per (side, hkv): stages ALL keep (uint2 data + uint8 scale) groups in
// warp registers and executes __syncwarp() before any write, making arbitrary
// overlapping permutations and cycles 100% safe!
// Grid: dim3(2 * Hkv, 1, 1), Block: dim3(32, 1, 1)
// ----------------------------------------------------------------------------
__global__ __launch_bounds__(32) void qwen4_paged_kv_compact_rows_nvfp4_cuda(
    unsigned char* __restrict__ k_pool,
    unsigned char* __restrict__ v_pool,
    unsigned char* __restrict__ k_scales,
    unsigned char* __restrict__ v_scales,
    const int* __restrict__ src_slots,
    const int* __restrict__ dst_slots,
    int keep,
    int Hkv,
    int block_size,
    int S_bytes,
    long long pool_capacity) {
  const int bh = static_cast<int>(blockIdx.x);
  const bool is_v = (bh >= Hkv);
  const int hkv = is_v ? (bh - Hkv) : bh;
  unsigned char* pool = is_v ? v_pool : k_pool;
  unsigned char* scales = is_v ? v_scales : k_scales;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const long long D_bytes = static_cast<long long>(S_bytes) << 3;

  for (int g_base = 0; g_base < S_bytes; g_base += 32) {
    const int g = g_base + lane;
    const bool in_range = (g < S_bytes);
    uint2 data_staged[16];
    unsigned char scale_staged[16];
    int dst_pg[16];
    int dst_off[16];
    bool active[16];
#pragma unroll
    for (int r = 0; r < 16; ++r) {
      if (in_range && r < keep) {
        const int s = src_slots[r];
        const int d = dst_slots[r];
        if (s >= 0 && (long long)s < pool_capacity &&
            d >= 0 && (long long)d < pool_capacity && s != d) {
          const int spg = s / block_size;
          const int soff = s - spg * block_size;
          const long long s_row = ((long long)spg * Hkv + hkv) * block_size + soff;
          data_staged[r] = reinterpret_cast<const uint2*>(pool + s_row * D_bytes)[g];
          scale_staged[r] = scales[s_row * S_bytes + g];
          const int dpg = d / block_size;
          dst_pg[r] = dpg;
          dst_off[r] = d - dpg * block_size;
          active[r] = true;
        } else {
          active[r] = false;
        }
      } else {
        active[r] = false;
      }
    }
    __syncwarp();
#pragma unroll
    for (int r = 0; r < 16; ++r) {
      if (active[r]) {
        const long long d_row =
            ((long long)dst_pg[r] * Hkv + hkv) * block_size + dst_off[r];
        reinterpret_cast<uint2*>(pool + d_row * D_bytes)[g] = data_staged[r];
        scales[d_row * S_bytes + g] = scale_staged[r];
      }
    }
    __syncwarp();
  }
}
)cuda"
R"cuda(
// ----------------------------------------------------------------------------
// Kernel 5E: qwen4_paged_kv_compact_rows_batch_cuda
// Batched in-place compaction across num_lanes lanes (each keep_l <= 16 rows)
// inside BF16 VT k_pool & v_pool [num_blocks, Hkv, block_size, D].
// Lanes own disjoint physical slots; within each lane, all keep_l source rows
// are staged into registers before any write, making arbitrary per-lane
// overlapping permutations/cycles 100% safe.
// Grid: dim3(2 * Hkv, num_lanes, 1), Block: dim3(threads, 1, 1)
// ----------------------------------------------------------------------------
struct LaneCompactOffsets {
  int off[17];
};

__global__ __launch_bounds__(256) void qwen4_paged_kv_compact_rows_batch_cuda(
    nv_bfloat16* __restrict__ k_pool,
    nv_bfloat16* __restrict__ v_pool,
    const int* __restrict__ src_slots,
    const int* __restrict__ dst_slots,
    LaneCompactOffsets lane_offsets,
    int total_slots,
    int Hkv,
    int block_size,
    int D,
    long long pool_capacity) {
  const int lane_id = static_cast<int>(blockIdx.y);
  const int off = lane_offsets.off[lane_id];
  const int end_off = lane_offsets.off[lane_id + 1];
  if (off < 0 || end_off <= off || off >= total_slots) {
    return;
  }
  const int clamped_end = (end_off > total_slots) ? total_slots : end_off;
  const int raw_keep = clamped_end - off;
  const int keep_l = (raw_keep > 16) ? 16 : raw_keep;
  if (keep_l <= 0) {
    return;
  }

  const int bh = static_cast<int>(blockIdx.x);
  const bool is_v = (bh >= Hkv);
  const int hkv = is_v ? (bh - Hkv) : bh;
  nv_bfloat16* pool = is_v ? v_pool : k_pool;
  const int tid = static_cast<int>(threadIdx.x);
  const int nthr = static_cast<int>(blockDim.x);

  const bool pool_aligned16 =
      ((reinterpret_cast<unsigned long long>(pool) & 15ull) == 0);
  if (pool_aligned16 && (D & 7) == 0 && (D >> 3) <= nthr) {
    const int d_u4 = D >> 3;
    const bool in_range = (tid < d_u4);
    uint4 staged[16];
    int dst_pg[16];
    int dst_off[16];
    bool active[16];
#pragma unroll
    for (int r = 0; r < 16; ++r) {
      if (in_range && r < keep_l) {
        const int s = src_slots[off + r];
        const int d = dst_slots[off + r];
        if (s >= 0 && (long long)s < pool_capacity &&
            d >= 0 && (long long)d < pool_capacity && s != d) {
          const int spg = s / block_size;
          const int soff = s - spg * block_size;
          const nv_bfloat16* sp =
              pool + (((long long)spg * Hkv + hkv) * block_size + soff) * D;
          staged[r] = reinterpret_cast<const uint4*>(sp)[tid];
          const int dpg = d / block_size;
          dst_pg[r] = dpg;
          dst_off[r] = d - dpg * block_size;
          active[r] = true;
        } else {
          active[r] = false;
        }
      } else {
        active[r] = false;
      }
    }
    __syncthreads();
#pragma unroll
    for (int r = 0; r < 16; ++r) {
      if (active[r]) {
        nv_bfloat16* dp =
            pool + (((long long)dst_pg[r] * Hkv + hkv) * block_size + dst_off[r]) * D;
        reinterpret_cast<uint4*>(dp)[tid] = staged[r];
      }
    }
    return;
  }

  // Generic fallback for non-multiple-of-8, unaligned, or large D
  for (int base = 0; base < D; base += nthr) {
    const int col = base + tid;
    const bool in_range = (col < D);
    nv_bfloat16 staged[16];
    int dst_pg[16];
    int dst_off[16];
    bool active[16];
    for (int r = 0; r < keep_l; ++r) {
      if (in_range) {
        const int s = src_slots[off + r];
        const int d = dst_slots[off + r];
        if (s >= 0 && (long long)s < pool_capacity &&
            d >= 0 && (long long)d < pool_capacity && s != d) {
          const int spg = s / block_size;
          const int soff = s - spg * block_size;
          staged[r] =
              pool[(((long long)spg * Hkv + hkv) * block_size + soff) * D + col];
          const int dpg = d / block_size;
          dst_pg[r] = dpg;
          dst_off[r] = d - dpg * block_size;
          active[r] = true;
        } else {
          active[r] = false;
        }
      } else {
        active[r] = false;
      }
    }
    __syncthreads();
    for (int r = 0; r < keep_l; ++r) {
      if (active[r]) {
        pool[(((long long)dst_pg[r] * Hkv + hkv) * block_size + dst_off[r]) * D + col] =
            staged[r];
      }
    }
    __syncthreads();
  }
}

// ----------------------------------------------------------------------------
// Kernel 5F: qwen4_paged_kv_compact_rows_batch_nvfp4_cuda
// Batched in-place atomic compaction across num_lanes lanes (each keep_l <= 16)
// for ALL 4 NVFP4 planes:
//   k_pool / v_pool:     [num_blocks, Hkv, block_size, D/2]  uint8 (8 * S_bytes)
//   k_scales / v_scales: [num_blocks, Hkv, block_size, D/16] uint8 (S_bytes)
// Grid: dim3(2 * Hkv, num_lanes, 1), Block: dim3(32, 1, 1)
// ----------------------------------------------------------------------------
__global__ __launch_bounds__(32) void qwen4_paged_kv_compact_rows_batch_nvfp4_cuda(
    unsigned char* __restrict__ k_pool,
    unsigned char* __restrict__ v_pool,
    unsigned char* __restrict__ k_scales,
    unsigned char* __restrict__ v_scales,
    const int* __restrict__ src_slots,
    const int* __restrict__ dst_slots,
    LaneCompactOffsets lane_offsets,
    int total_slots,
    int Hkv,
    int block_size,
    int S_bytes,
    long long pool_capacity) {
  const int lane_id = static_cast<int>(blockIdx.y);
  const int off = lane_offsets.off[lane_id];
  const int end_off = lane_offsets.off[lane_id + 1];
  if (off < 0 || end_off <= off || off >= total_slots) {
    return;
  }
  const int clamped_end = (end_off > total_slots) ? total_slots : end_off;
  const int raw_keep = clamped_end - off;
  const int keep_l = (raw_keep > 16) ? 16 : raw_keep;
  if (keep_l <= 0) {
    return;
  }

  const int bh = static_cast<int>(blockIdx.x);
  const bool is_v = (bh >= Hkv);
  const int hkv = is_v ? (bh - Hkv) : bh;
  unsigned char* pool = is_v ? v_pool : k_pool;
  unsigned char* scales = is_v ? v_scales : k_scales;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const long long D_bytes = static_cast<long long>(S_bytes) << 3;

  for (int g_base = 0; g_base < S_bytes; g_base += 32) {
    const int g = g_base + lane;
    const bool in_range = (g < S_bytes);
    uint2 data_staged[16];
    unsigned char scale_staged[16];
    int dst_pg[16];
    int dst_off[16];
    bool active[16];
#pragma unroll
    for (int r = 0; r < 16; ++r) {
      if (in_range && r < keep_l) {
        const int s = src_slots[off + r];
        const int d = dst_slots[off + r];
        if (s >= 0 && (long long)s < pool_capacity &&
            d >= 0 && (long long)d < pool_capacity && s != d) {
          const int spg = s / block_size;
          const int soff = s - spg * block_size;
          const long long s_row = ((long long)spg * Hkv + hkv) * block_size + soff;
          data_staged[r] = reinterpret_cast<const uint2*>(pool + s_row * D_bytes)[g];
          scale_staged[r] = scales[s_row * S_bytes + g];
          const int dpg = d / block_size;
          dst_pg[r] = dpg;
          dst_off[r] = d - dpg * block_size;
          active[r] = true;
        } else {
          active[r] = false;
        }
      } else {
        active[r] = false;
      }
    }
    __syncwarp();
#pragma unroll
    for (int r = 0; r < 16; ++r) {
      if (active[r]) {
        const long long d_row =
            ((long long)dst_pg[r] * Hkv + hkv) * block_size + dst_off[r];
        reinterpret_cast<uint2*>(pool + d_row * D_bytes)[g] = data_staged[r];
        scales[d_row * S_bytes + g] = scale_staged[r];
      }
    }
    __syncwarp();
  }
}

// ----------------------------------------------------------------------------
// Kernel 5G: qwen4_qsa_fill_dense_blocks_cuda
// Graph-safe compute initializer for dense exported block selection buffers:
// zeroes block_ids[0..T_tot*cols) and num_selected[0..T_tot), and sets
// row_is_dense[0..T_tot) = 1 without capturing memset nodes into a CUDA graph.
// Grid: dim3((max(T_tot, T_tot * cols) + 255) / 256, 1, 1), Block: dim3(256, 1, 1)
// ----------------------------------------------------------------------------
__global__ __launch_bounds__(256) void qwen4_qsa_fill_dense_blocks_cuda(
    int* __restrict__ block_ids,
    int* __restrict__ num_selected,
    int* __restrict__ row_is_dense,
    int T_tot,
    int cols) {
  const int tid = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) +
      static_cast<int>(threadIdx.x);
  const int total_ids = T_tot * cols;
  if (tid < total_ids) {
    block_ids[tid] = 0;
  }
  if (tid < T_tot) {
    num_selected[tid] = 0;
    row_is_dense[tid] = 1;
  }
}
)cuda"
R"cuda(
// ----------------------------------------------------------------------------
// Kernel 6: qwen4_build_archive_gather_idx_cuda
// Zero-D2H GPU builder for the DFlash2 long-context archive virtual-window
// gather index vector [window_rows] int32.
// Filters QSA-selected block_ids[row_idx, 0..n_sel) to evicted 4-token blocks
// fully inside [archive_start, archive_end - window_rows), bitonic-sorts
// ascending, deduplicates via 16-warp scan, caps to newest max_blocks (or 0 if
// fewer than min_blocks), and fills gather_indices[0..window_rows) modulo
// archive_cap with retrieved blocks followed by contiguous recent tokens.
// Grid: dim3(1, 1, 1), Block: dim3(512, 1, 1)
// ----------------------------------------------------------------------------
__global__ __launch_bounds__(512, 1) void qwen4_build_archive_gather_idx_cuda(
    const int* __restrict__ block_ids,
    const int* __restrict__ num_selected,
    const int* __restrict__ row_is_dense,
    int* __restrict__ gather_indices,
    int cols,
    int row_idx,
    long long archive_start,
    long long archive_end,
    long long archive_cap,
    int window_rows,
    int max_blocks,
    int min_blocks) {
  __shared__ int s_blk[512];
  __shared__ int s_dedup[512];
  __shared__ int s_wu[16];
  __shared__ int s_n_blks;
  __shared__ int s_drop;

  const int tid = static_cast<int>(threadIdx.x);
  const int dense = row_is_dense[row_idx];
  const int raw_sel = num_selected[row_idx];
  const int n_sel = (raw_sel < 0) ? 0 : ((raw_sel > cols) ? cols : raw_sel);
  const long long evicted_end = archive_end - static_cast<long long>(window_rows);
  const bool skip =
      (dense != 0 || n_sel <= 0 || max_blocks <= 0 || evicted_end <= archive_start);

  if (!skip) {
    constexpr int kSentinel = 0x7FFFFFFF;
    int v = kSentinel;
    if (tid < n_sel) {
      const int b = block_ids[static_cast<size_t>(row_idx) * static_cast<size_t>(cols) +
                              static_cast<size_t>(tid)];
      const long long p0 = static_cast<long long>(b) * 4LL;
      if (b >= 0 && b < kSentinel && p0 >= archive_start && p0 + 4LL <= evicted_end) {
        v = b;
      }
    }
    s_blk[tid] = v;
    __syncthreads();

    // 512-element ascending bitonic sort in shared memory
    for (int k = 2; k <= 512; k <<= 1) {
      for (int j = k >> 1; j > 0; j >>= 1) {
        const int ixj = tid ^ j;
        if (ixj > tid) {
          const bool asc = ((tid & k) == 0);
          const int a = s_blk[tid];
          const int b = s_blk[ixj];
          if (asc ? (a > b) : (a < b)) {
            s_blk[tid] = b;
            s_blk[ixj] = a;
          }
        }
        __syncthreads();
      }
    }

    // Parallel 16-warp deduplication prefix scan
    const int val = s_blk[tid];
    const int is_uniq =
        (val != kSentinel && (tid == 0 || val != s_blk[tid - 1])) ? 1 : 0;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    int w_inc = is_uniq;
#pragma unroll
    for (int delta = 1; delta < 32; delta <<= 1) {
      const int n = __shfl_up_sync(0xFFFFFFFFu, w_inc, delta);
      if (lane >= delta) {
        w_inc += n;
      }
    }
    const int warp_excl = w_inc - is_uniq;
    if (lane == 31) {
      s_wu[warp] = w_inc;
    }
    __syncthreads();

    if (warp == 0) {
      int u = (lane < 16) ? s_wu[lane] : 0;
#pragma unroll
      for (int delta = 1; delta < 16; delta <<= 1) {
        const int n = __shfl_up_sync(0xFFFFFFFFu, u, delta);
        if (lane >= delta) {
          u += n;
        }
      }
      if (lane < 16) {
        s_wu[lane] = u;
      }
    }
    __syncthreads();

    const int excl_u = warp_excl + ((warp > 0) ? s_wu[warp - 1] : 0);
    if (is_uniq) {
      s_dedup[excl_u] = val;
    }
    if (tid == 0) {
      const int tot = s_wu[15];
      const int max_by_win = window_rows / 4;
      const int eff_max = (max_blocks < max_by_win) ? max_blocks : max_by_win;
      if (tot < min_blocks || eff_max <= 0) {
        s_n_blks = 0;
        s_drop = 0;
      } else if (tot > eff_max) {
        s_n_blks = eff_max;
        s_drop = tot - eff_max;
      } else {
        s_n_blks = tot;
        s_drop = 0;
      }
    }
  } else {
    if (tid == 0) {
      s_n_blks = 0;
      s_drop = 0;
    }
  }
  __syncthreads();

  const int n_ret = s_n_blks * 4;
  const int drop = s_drop;
  const long long recent_start =
      archive_end - static_cast<long long>(window_rows - n_ret);
  for (int i = tid; i < window_rows; i += 512) {
    const long long p = (i < n_ret)
        ? (static_cast<long long>(s_dedup[drop + (i >> 2)]) * 4LL +
           static_cast<long long>(i & 3))
        : (recent_start + static_cast<long long>(i - n_ret));
    long long r = p % archive_cap;
    if (r < 0) {
      r += archive_cap;
    }
    gather_indices[i] = static_cast<int>(r);
  }
}
)cuda"
