R"cuda(
#include <cuda_bf16.h>

// ============================================================================
// Qwen3.8-Flash-Next (qwen4_exp) Native CUDA 4-Token SSD-KV QSA Suite
// Pool Layout (SsdKvPlanes, PAGE_SIZE = 4):
//   k_pool, v_pool:
//     NVFP4 (IS_NVFP4 = true):  [num_pool_slots, Hkv, 4, 128] uint8
//                               + k_scales, v_scales: [num_pool_slots, Hkv, 4, 16] uint8
//     BF16  (IS_NVFP4 = false): [num_pool_slots, Hkv, 4, 256] bfloat16
//   index_pool (LINEARLY indexed by logical 4-token block b, NO block_table):
//     FP8   (IDX_FP8 = true):   [num_idx_pages, 8, 128] uint8 (E4M3)
//     BF16  (IDX_FP8 = false):  [num_idx_pages, 8, 128] bfloat16
//   block_table: [max_4tok_blocks] int32 (logical 4-token block b -> hot slot, -1 if cold)
//   resident_bits: [res_words] uint32 (bit (b & 31) of word (b >> 5) == 1 iff resident)
// ============================================================================

__device__ __forceinline__ float ssd_neg_inf() {
  return __int_as_float(0xff800000);
}

__device__ __forceinline__ float ssd_exp2f(float x) {
  return ptx_ex2_approx_ftz(x);
}

__device__ __forceinline__ void ssd_mma_m16n8k16_bf16(
    float& d0, float& d1, float& d2, float& d3,
    unsigned int a0, unsigned int a1, unsigned int a2, unsigned int a3,
    unsigned int b0, unsigned int b1,
    float c0, float c1, float c2, float c3) {
  ptx_mma_m16n8k16_bf16_c_v(
      d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, c0, c1, c2, c3);
}

__device__ __forceinline__ void ssd_ldmatrix4(
    unsigned int& r0, unsigned int& r1, unsigned int& r2, unsigned int& r3,
    const void* smem_ptr) {
  ptx_ldmatrix_x4(r0, r1, r2, r3, smem_ptr);
}

__device__ __forceinline__ void ssd_ldmatrix4_trans(
    unsigned int& r0, unsigned int& r1, unsigned int& r2, unsigned int& r3,
    const void* smem_ptr) {
  ptx_ldmatrix_x4_trans(r0, r1, r2, r3, smem_ptr);
}

__device__ __forceinline__ void ssd_cp16(
    void* smem_ptr, const void* glob_ptr) {
  ptx_cp_async16_cg(smem_ptr, glob_ptr);
}

__device__ __forceinline__ void ssd_cp16_zfill(
    void* smem_ptr, const void* glob_ptr, bool pred) {
  ptx_cp_async16_cg_zfill(smem_ptr, glob_ptr, pred);
}

__device__ __forceinline__ int ssd_swiz256(int row, int c8) {
  return row * 256 + ((c8 ^ (row & 7)) << 3);
}

__device__ __forceinline__ int ssd_swiz128(int row, int c8) {
  return row * 128 + ((c8 ^ (row & 7)) << 3);
}

__device__ __forceinline__ unsigned int ssd_pack_bf16x2(float lo, float hi) {
  __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
  return *reinterpret_cast<const unsigned int*>(&v);
}

// Bit-exact match to mlx_sigmoid_mul_cuda_kernel<nv_bfloat16>
__device__ __forceinline__ unsigned int ssd_gate_pack_bf16x2(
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

__device__ __forceinline__ unsigned int ssd_score_to_u32(float v) {
  if (isnan(v)) return 0u;
  unsigned int u = (v == 0.0f) ? 0u : __float_as_uint(v);
  return u ^ ((u & 0x80000000u) ? 0xffffffffu : 0x80000000u);
}

__device__ __forceinline__ unsigned int ssd_res_word_masked(
    int w, int complete, const unsigned int* __restrict__ resident_bits) {
  unsigned int m = __ldg(resident_bits + w);
  const int rem = complete - (w << 5);
  if (rem < 32) {
    m &= ((1u << rem) - 1u);
  }
  return m;
}

// 4-bit residency mask for 4-aligned block index `b` (`b..b+3` share one uint32 word).
__device__ __forceinline__ unsigned int ssd_res_nibble4(
    int b, const unsigned int* __restrict__ resident_bits, int res_words) {
  const int w = b >> 5;
  if (w < 0 || w >= res_words) return 0u;
  return (__ldg(resident_bits + w) >> (b & 31)) & 0xfu;
}

__device__ __forceinline__ bool ssd_is_resident(
    int b, const unsigned int* __restrict__ resident_bits, int res_words) {
  const int w = b >> 5;
  return (w >= 0 && w < res_words) &&
      (((__ldg(resident_bits + w) >> (b & 31)) & 1u) != 0u);
}

__device__ __forceinline__ unsigned int ssd_block_excl_scan_256(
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
__device__ __forceinline__ void ssd_hist_find_thr(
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

__device__ __forceinline__ int ssd_lower_bound(const int* arr, int n, int val) {
  int lo = 0, hi = n;
  while (lo < hi) {
    const int mid = (lo + hi) >> 1;
    if (arr[mid] < val) lo = mid + 1;
    else hi = mid;
  }
  return lo;
}

__device__ __forceinline__ bool ssd_bsearch_exists(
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

// Deterministic 256-thread row mean -> MFlashKV adaptive residency bonus delta:
//   mean = (sum of finite scores over [0, complete)) / complete
//   delta = residency_bonus * max(mean, 0.1f)
__device__ __forceinline__ float ssd_row_mean_delta_256(
    const float* __restrict__ srow,
    int complete,
    float residency_bonus,
    float* s_f32_warp,
    int tid) {
  if (complete <= 0 || residency_bonus <= 0.0f) return 0.0f;
  float local_sum = 0.0f;
  for (int b0 = 0; b0 < complete; b0 += 1024) {
    const int b = b0 + tid * 4;
    if (b + 3 < complete) {
      const float4 fv = *reinterpret_cast<const float4*>(srow + b);
      if (isfinite(fv.x)) local_sum += fv.x;
      if (isfinite(fv.y)) local_sum += fv.y;
      if (isfinite(fv.z)) local_sum += fv.z;
      if (isfinite(fv.w)) local_sum += fv.w;
    } else if (b < complete) {
      const float4 fv = *reinterpret_cast<const float4*>(srow + b);
      if (isfinite(fv.x)) local_sum += fv.x;
      if (b + 1 < complete && isfinite(fv.y)) local_sum += fv.y;
      if (b + 2 < complete && isfinite(fv.z)) local_sum += fv.z;
    }
  }
  const int lane = tid & 31;
  const int warp = tid >> 5;
#pragma unroll
  for (int d = 16; d > 0; d >>= 1) {
    local_sum += __shfl_down_sync(0xffffffffu, local_sum, d);
  }
  if (lane == 0) s_f32_warp[warp] = local_sum;
  __syncthreads();
  if (tid == 0) {
    float total = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) total += s_f32_warp[w];
    const float mean = total / static_cast<float>(complete);
    s_f32_warp[0] = residency_bonus * fmaxf(mean, 0.1f);
  }
  __syncthreads();
  const float delta = s_f32_warp[0];
  __syncthreads();
  return delta;
}
)cuda"
R"cuda(
// ============================================================================
// 1. Linear-Index Scoring Kernels (ZERO block_table indirection!)
//    index_pool row `b` lives at `index_pool + b * 128` (BF16 or FP8 E4M3).
// ============================================================================

// Kernel 1A: qwen4_ssd_kv_index_score_tc_cuda<IDX_FP8>
// BF16 Tensor-Core linear-index scorer (for Q_len >= 16).
// Tile: BM=64, BN=64, 8 warps (256 thr), 48 KB SMEM, 2 CTAs/SM.
// Grid: dim3((q_cnt + 63) / 64, (max_complete + 63) / 64, 1), Block: dim3(256, 1, 1)
template <bool IDX_FP8>
__global__ __launch_bounds__(256, 2) void qwen4_ssd_kv_index_score_tc_cuda(
    const nv_bfloat16* __restrict__ iq,
    const void* __restrict__ iw,
    const void* __restrict__ index_pool,
    float* __restrict__ scores,
    int Q_len,
    int q0,
    int q_cnt,
    int max_complete,
    int index_cap_blocks,
    int score_stride,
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
  const int eff_lim = min(max_complete, index_cap_blocks);
  if constexpr (IDX_FP8) {
    const uint2* ip_u2 = reinterpret_cast<const uint2*>(index_pool);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int r = r0 + i * 16;
      const int gb = b_base + r;
      uint4 out_u4 = make_uint4(0u, 0u, 0u, 0u);
      if (gb < eff_lim) {
        const uint2 pk = __ldg(ip_u2 + (size_t)gb * 16 + c8);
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
      *reinterpret_cast<uint4*>(&sK[ssd_swiz128(r, c8)]) = out_u4;
    }
  } else {
    const nv_bfloat16* ip_bf16 = reinterpret_cast<const nv_bfloat16*>(index_pool);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int r = r0 + i * 16;
      const int gb = b_base + r;
      const bool ok = (gb < eff_lim);
      const nv_bfloat16* gp = ok ? (ip_bf16 + (size_t)gb * ID + c8 * 8) : ip_bf16;
      ssd_cp16_zfill(&sK[ssd_swiz128(r, c8)], gp, ok);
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
    ssd_cp16_zfill(&sQ[0][ssd_swiz128(r, c8)], gp, ok);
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
        ssd_cp16_zfill(&sQ[nxt][ssd_swiz128(r, c8)], gp, ok);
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
      ssd_ldmatrix4(
          a0, a1, a2, a3, &sQ[cur][ssd_swiz128(q_ld_r, q_ld_c8_base + kt * 2)]);
      const int kc8 = k_ld_c8_base + kt * 2;
      unsigned int b0, b1, b2, b3;
      ssd_ldmatrix4(b0, b1, b2, b3, &sK[ssd_swiz128(k_n_base + k_ld_r0, kc8)]);
      ssd_mma_m16n8k16_bf16(
          acc_h[0][0], acc_h[0][1], acc_h[0][2], acc_h[0][3],
          a0, a1, a2, a3, b0, b1,
          acc_h[0][0], acc_h[0][1], acc_h[0][2], acc_h[0][3]);
      ssd_mma_m16n8k16_bf16(
          acc_h[1][0], acc_h[1][1], acc_h[1][2], acc_h[1][3],
          a0, a1, a2, a3, b2, b3,
          acc_h[1][0], acc_h[1][1], acc_h[1][2], acc_h[1][3]);
      ssd_ldmatrix4(
          b0, b1, b2, b3, &sK[ssd_swiz128(k_n_base + 16 + k_ld_r0, kc8)]);
      ssd_mma_m16n8k16_bf16(
          acc_h[2][0], acc_h[2][1], acc_h[2][2], acc_h[2][3],
          a0, a1, a2, a3, b0, b1,
          acc_h[2][0], acc_h[2][1], acc_h[2][2], acc_h[2][3]);
      ssd_mma_m16n8k16_bf16(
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

// Kernel 1B: qwen4_ssd_kv_index_score_small_cuda<IDX_FP8, ACCUM_SUM>
// Half-warp linear-index scorer for small Q_len (1..32, e.g. decode / verify).
// Processes Q_len rows in 16-row SMEM chunks (16 KB sQ).
// When ACCUM_SUM == true, accumulates finite valid scores over [0, complete(q))
// in FP64 into `row_sum[0..q_cnt)` via one atomicAdd per (CTA, row), eliminating
// the separate `qwen4_ssd_kv_row_mean_delta_cuda` launch.
// Grid: dim3((max_complete + 31) / 32, 1, 1), Block: dim3(256, 1, 1)
template <bool ENABLE>
struct SsdSmallScoreSumSmem {
  __device__ __forceinline__ void init(
      const int*, int, int, int, int, int, int, int, int) {}
  __device__ __forceinline__ void accum(int, int, int, float) {}
  __device__ __forceinline__ void flush(
      double*, int, int, int, int, unsigned int) {}
};

template <>
struct SsdSmallScoreSumSmem<true> {
  int comp[16];
  double sum[16][16];

  __device__ __forceinline__ void init(
      const int* __restrict__ query_ends,
      int q0,
      int r_base,
      int chunk_nr,
      int max_complete,
      int base_pos,
      int tid,
      int hw,
      int lane16) {
    if (tid < chunk_nr) {
      const int q = q0 + r_base + tid;
      const int qe = (query_ends != nullptr) ? query_ends[q] : (base_pos + q + 1);
      int c = (qe > 0) ? (qe >> 2) : 0;
      if (c > max_complete) c = max_complete;
      comp[tid] = c;
    }
    sum[hw][lane16] = 0.0;
  }

  __device__ __forceinline__ void accum(int lr, int hw, int b, float sc) {
    if (b < comp[lr] && isfinite(sc)) {
      sum[lr][hw] += static_cast<double>(sc);
    }
  }

  __device__ __forceinline__ void flush(
      double* __restrict__ row_sum,
      int r_base,
      int chunk_nr,
      int hw,
      int lane16,
      unsigned int hw_mask) {
    __syncthreads();
    if (hw < chunk_nr) {
      double v = sum[hw][lane16];
      v += __shfl_xor_sync(hw_mask, v, 8, 16);
      v += __shfl_xor_sync(hw_mask, v, 4, 16);
      v += __shfl_xor_sync(hw_mask, v, 2, 16);
      v += __shfl_xor_sync(hw_mask, v, 1, 16);
      if (lane16 == 0 && v != 0.0) {
        atomicAdd(row_sum + (r_base + hw), v);
      }
    }
  }
};

template <bool IDX_FP8, bool ACCUM_SUM = false>
__global__ __launch_bounds__(256, 2) void qwen4_ssd_kv_index_score_small_cuda(
    const nv_bfloat16* __restrict__ iq,
    const void* __restrict__ iw,
    const void* __restrict__ index_pool,
    float* __restrict__ scores,
    const int* __restrict__ query_ends,
    double* __restrict__ row_sum,
    int Q_len,
    int q0,
    int q_cnt,
    int max_complete,
    int index_cap_blocks,
    int score_stride,
    int base_pos,
    int iq_is_qhd,
    int iw_is_f32) {
  constexpr int ID = 128;
  constexpr float INV_SQRT_ID = 0.08838834764831845f;

  const int b_base = static_cast<int>(blockIdx.x) * 32;
  if (b_base >= max_complete || q_cnt <= 0) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int hw = tid >> 4;
  const int lane16 = tid & 15;
  const unsigned int hw_mask = (hw & 1) ? 0xffff0000u : 0x0000ffffu;
  const int eff_lim = min(max_complete, index_cap_blocks);

  __shared__ __align__(16) nv_bfloat16 sQ[16 * 4 * ID];
  __shared__ float sW[16][4];
  __shared__ SsdSmallScoreSumSmem<ACCUM_SUM> sSum;

  for (int r_base = 0; r_base < q_cnt; r_base += 16) {
    const int chunk_nr = min(16, q_cnt - r_base);
    const int total_u4 = (chunk_nr * 4 * ID) >> 3;
    for (int idx = tid; idx < total_u4; idx += 256) {
      const int vec = idx >> 4;
      const int d8 = idx & 15;
      const int lr = vec >> 2;
      const int h = vec & 3;
      const int q = q0 + r_base + lr;
      const size_t q_row = iq_is_qhd
          ? ((size_t)q * 4 + h)
          : ((size_t)h * Q_len + q);
      reinterpret_cast<uint4*>(sQ + (size_t)vec * ID)[d8] =
          reinterpret_cast<const uint4*>(iq + q_row * ID)[d8];
    }
    if (tid < chunk_nr * 4) {
      const int lr = tid >> 2;
      const int h = tid & 3;
      const int q = q0 + r_base + lr;
      if (iw != nullptr) {
        const size_t idx = (size_t)q * 4 + h;
        sW[lr][h] = iw_is_f32
            ? reinterpret_cast<const float*>(iw)[idx]
            : __bfloat162float(reinterpret_cast<const nv_bfloat16*>(iw)[idx]);
      } else {
        sW[lr][h] = 1.0f;
      }
    }
    sSum.init(query_ends, q0, r_base, chunk_nr, max_complete, base_pos,
              tid, hw, lane16);
    __syncthreads();

#pragma unroll
    for (int step = 0; step < 2; ++step) {
      const int b = b_base + step * 16 + hw;
      if (b < max_complete) {
        float kf[8];
        if (b < eff_lim) {
          if constexpr (IDX_FP8) {
            const uint2 kv = __ldg(
                reinterpret_cast<const uint2*>(index_pool) +
                (size_t)b * 16 + lane16);
            const float2 f0 =
                kv_e4m3x2_to_f2(static_cast<unsigned short>(kv.x & 0xFFFFu));
            const float2 f1 =
                kv_e4m3x2_to_f2(static_cast<unsigned short>(kv.x >> 16));
            const float2 f2 =
                kv_e4m3x2_to_f2(static_cast<unsigned short>(kv.y & 0xFFFFu));
            const float2 f3 =
                kv_e4m3x2_to_f2(static_cast<unsigned short>(kv.y >> 16));
            kf[0] = f0.x; kf[1] = f0.y;
            kf[2] = f1.x; kf[3] = f1.y;
            kf[4] = f2.x; kf[5] = f2.y;
            kf[6] = f3.x; kf[7] = f3.y;
          } else {
            const uint4 kv = reinterpret_cast<const uint4*>(
                reinterpret_cast<const nv_bfloat16*>(index_pool) +
                (size_t)b * ID)[lane16];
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
            const float sc = sum_relu * INV_SQRT_ID;
            scores[(size_t)(r_base + lr) * score_stride + b] = sc;
            sSum.accum(lr, hw, b, sc);
          }
        }
      }
    }

    sSum.flush(row_sum, r_base, chunk_nr, hw, lane16, hw_mask);

    if (r_base + 16 < q_cnt) {
      __syncthreads();
    }
  }
}
)cuda"
R"cuda(
// ============================================================================
// 2. Exact 11+11+10-Bit Radix Top-K Helpers & Kernels
//    Supports:
//      - FILTER_RESIDENT = true: strictly resident-only selection (`-1` padded
//        if fewer than `topk` resident blocks exist; cold blocks NEVER selected)
//      - APPLY_BONUS = true: MFlashKV adaptive residency bonus `+ delta` on
//        resident blocks in-place while streaming `srow` (zero score copy!)
//      - 1-stage fused dual-output AND 2-stage split-K for long-context decode
// ============================================================================

struct SsdRadixTopkShared {
  unsigned int hist[2048];
  unsigned int tie_u[1024];
  int tie_b[1024];
  int sA[512];
  int sB[512];
  unsigned int s_warp[8];
  int s_res[4];
};

// Emits ascending resident block IDs in `[base_b, base_b + len)` padded with -1.
// `base_b` MUST be a multiple of 4. Returns count of emitted resident IDs.
__device__ __forceinline__ int ssd_emit_all_resident(
    int base_b,
    int len,
    int topk,
    const unsigned int* __restrict__ resident_bits,
    int res_words,
    int* __restrict__ out_ids,
    unsigned int* s_warp,
    int tid) {
  int cur = 0;
  for (int b0 = 0; b0 < len; b0 += 1024) {
    const int lb = b0 + tid * 4;
    const int gb = base_b + lb;
    const unsigned int rmask =
        (lb < len) ? ssd_res_nibble4(gb, resident_bits, res_words) : 0u;
    const bool r0 = (lb + 0 < len) && ((rmask & 1u) != 0u);
    const bool r1 = (lb + 1 < len) && ((rmask & 2u) != 0u);
    const bool r2 = (lb + 2 < len) && ((rmask & 4u) != 0u);
    const bool r3 = (lb + 3 < len) && ((rmask & 8u) != 0u);
    const unsigned int cnt = (unsigned int)r0 + r1 + r2 + r3;
    unsigned int tot = 0u;
    const unsigned int off = ssd_block_excl_scan_256(cnt, s_warp, tid, tot);
    int pos = cur + static_cast<int>(off);
    if (r0 && pos < topk) out_ids[pos++] = gb + 0;
    if (r1 && pos < topk) out_ids[pos++] = gb + 1;
    if (r2 && pos < topk) out_ids[pos++] = gb + 2;
    if (r3 && pos < topk) out_ids[pos++] = gb + 3;
    cur += static_cast<int>(tot);
  }
  const int emitted = (cur < topk) ? cur : topk;
  for (int i = emitted + tid; i < topk; i += 256) {
    out_ids[i] = -1;
  }
  __syncthreads();
  return emitted;
}

// Counts resident blocks in `[base_b, base_b + len)` (`base_b` multiple of 4).
__device__ __forceinline__ int ssd_count_resident_slice(
    int base_b,
    int len,
    const unsigned int* __restrict__ resident_bits,
    int res_words,
    unsigned int* s_warp,
    int* s_res,
    int tid) {
  unsigned int local_cnt = 0u;
  for (int b0 = 0; b0 < len; b0 += 1024) {
    const int lb = b0 + tid * 4;
    if (lb < len) {
      unsigned int rmask = ssd_res_nibble4(base_b + lb, resident_bits, res_words);
      const int rem = len - lb;
      if (rem < 4) rmask &= ((1u << rem) - 1u);
      local_cnt += static_cast<unsigned int>(__popc(rmask));
    }
  }
  const int lane = tid & 31;
  const int warp = tid >> 5;
#pragma unroll
  for (int d = 16; d > 0; d >>= 1) {
    local_cnt += __shfl_down_sync(0xffffffffu, local_cnt, d);
  }
  if (lane == 0) s_warp[warp] = local_cnt;
  __syncthreads();
  if (tid == 0) {
    unsigned int tot = 0u;
#pragma unroll
    for (int w = 0; w < 8; ++w) tot += s_warp[w];
    s_res[3] = static_cast<int>(tot);
  }
  __syncthreads();
  return s_res[3];
}

// Exact 11+11+10-bit radix Top-K over slice `[base_b, base_b + len)`.
// `base_b` MUST be a multiple of 4; `srow` MUST be 16-byte aligned with
// `score_stride % 4 == 0` so float4 reads at `srow + base_b + lb` are in bounds.
// Writes original block IDs `base_b + lb` in strictly ascending order to `out_ids[0..out_cnt)`,
// padding `[out_cnt..topk)` with -1. If `out_scores != nullptr`, also writes
// effective scores (`-INFINITY` for padded `-1` slots).
template <bool FILTER_RESIDENT, bool APPLY_BONUS>
__device__ __forceinline__ int ssd_radix_topk_slice(
    const float* __restrict__ srow,
    int base_b,
    int len,
    int topk,
    float delta,
    const unsigned int* __restrict__ resident_bits,
    int res_words,
    int* __restrict__ out_ids,
    float* __restrict__ out_scores,
    SsdRadixTopkShared& sh,
    int tid) {
  static_assert(!(FILTER_RESIDENT && APPLY_BONUS),
                "FILTER_RESIDENT and APPLY_BONUS are mutually exclusive");

  if constexpr (FILTER_RESIDENT) {
    const int total_res = ssd_count_resident_slice(
        base_b, len, resident_bits, res_words, sh.s_warp, sh.s_res, tid);
    if (total_res <= topk) {
      const int out_cnt = ssd_emit_all_resident(
          base_b, len, topk, resident_bits, res_words, out_ids, sh.s_warp, tid);
      if (out_scores != nullptr) {
        for (int i = tid; i < topk; i += 256) {
          const int id = out_ids[i];
          out_scores[i] = (id >= 0) ? srow[id] : ssd_neg_inf();
        }
        __syncthreads();
      }
      return out_cnt;
    }
  } else {
    if (len <= topk) {
      for (int i = tid; i < topk; i += 256) {
        if (i < len) {
          const int orig = base_b + i;
          out_ids[i] = orig;
          if (out_scores != nullptr) {
            float sc = srow[orig];
            if constexpr (APPLY_BONUS) {
              if (ssd_is_resident(orig, resident_bits, res_words)) sc += delta;
            }
            out_scores[i] = sc;
          }
        } else {
          out_ids[i] = -1;
          if (out_scores != nullptr) out_scores[i] = ssd_neg_inf();
        }
      }
      __syncthreads();
      return len;
    }
  }

  unsigned int* hist = sh.hist;
  unsigned int* tie_u = sh.tie_u;
  int* tie_b = sh.tie_b;
  int* sA = sh.sA;
  int* sB = sh.sB;
  unsigned int* s_warp = sh.s_warp;
  int* s_res = sh.s_res;

  const float* s_base = srow + base_b;

#pragma unroll
  for (int i = 0; i < 8; ++i) hist[tid + i * 256] = 0u;
  __syncthreads();

  constexpr unsigned int ZERO_ORD = 0x80000000u;
  constexpr int ZERO_BKT = 1024;
  unsigned int local_zero = 0u;
  for (int b0 = 0; b0 < len; b0 += 1024) {
    const int lb = b0 + tid * 4;
    if (lb >= len) continue;
    unsigned int rmask = 0xfu;
    if constexpr (FILTER_RESIDENT || APPLY_BONUS) {
      rmask = ssd_res_nibble4(base_b + lb, resident_bits, res_words);
    }
    if constexpr (FILTER_RESIDENT) {
      if (rmask == 0u) continue;
    }
    const float4 fv = *reinterpret_cast<const float4*>(s_base + lb);
    float f0 = fv.x, f1 = fv.y, f2 = fv.z, f3 = fv.w;
    if constexpr (APPLY_BONUS) {
      if (rmask & 1u) f0 += delta;
      if (rmask & 2u) f1 += delta;
      if (rmask & 4u) f2 += delta;
      if (rmask & 8u) f3 += delta;
    }
    const bool v0 = (lb + 0 < len) && (!FILTER_RESIDENT || ((rmask & 1u) != 0u));
    const bool v1 = (lb + 1 < len) && (!FILTER_RESIDENT || ((rmask & 2u) != 0u));
    const bool v2 = (lb + 2 < len) && (!FILTER_RESIDENT || ((rmask & 4u) != 0u));
    const bool v3 = (lb + 3 < len) && (!FILTER_RESIDENT || ((rmask & 8u) != 0u));
    if (v0) { if (f0 == 0.0f) local_zero++; else atomicAdd(&hist[ssd_score_to_u32(f0) >> 21], 1u); }
    if (v1) { if (f1 == 0.0f) local_zero++; else atomicAdd(&hist[ssd_score_to_u32(f1) >> 21], 1u); }
    if (v2) { if (f2 == 0.0f) local_zero++; else atomicAdd(&hist[ssd_score_to_u32(f2) >> 21], 1u); }
    if (v3) { if (f3 == 0.0f) local_zero++; else atomicAdd(&hist[ssd_score_to_u32(f3) >> 21], 1u); }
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
  ssd_hist_find_thr<2048>(hist, topk, s_warp, s_res, tid, bkt1, gt1);
  const int n_tie1 = static_cast<int>(hist[bkt1]);
  __syncthreads();
  const int need1 = topk - gt1;
  const unsigned int b1_u = static_cast<unsigned int>(bkt1);

  const int n_sub1024 = (bkt1 == ZERO_BKT) ? (n_tie1 - n_zero) : 0;
  if (bkt1 == ZERO_BKT && need1 > n_sub1024) {
    const int gt_total = gt1 + n_sub1024;
    const int need_eq = need1 - n_sub1024;
    int cur_gt = 0;
    int cur_eq = 0;
    for (int b0 = 0; b0 < len; b0 += 1024) {
      const int lb = b0 + tid * 4;
      const int gb = base_b + lb;
      unsigned int rmask = 0xfu;
      if constexpr (FILTER_RESIDENT || APPLY_BONUS) {
        rmask = (lb < len) ? ssd_res_nibble4(gb, resident_bits, res_words) : 0u;
      }
      const bool v0 = (lb + 0 < len) && (!FILTER_RESIDENT || ((rmask & 1u) != 0u));
      const bool v1 = (lb + 1 < len) && (!FILTER_RESIDENT || ((rmask & 2u) != 0u));
      const bool v2 = (lb + 2 < len) && (!FILTER_RESIDENT || ((rmask & 4u) != 0u));
      const bool v3 = (lb + 3 < len) && (!FILTER_RESIDENT || ((rmask & 8u) != 0u));
      unsigned int u0 = 0u, u1 = 0u, u2 = 0u, u3 = 0u;
      if (v0 || v1 || v2 || v3) {
        const float4 fv = *reinterpret_cast<const float4*>(s_base + lb);
        float f0 = fv.x, f1 = fv.y, f2 = fv.z, f3 = fv.w;
        if constexpr (APPLY_BONUS) {
          if (rmask & 1u) f0 += delta;
          if (rmask & 2u) f1 += delta;
          if (rmask & 4u) f2 += delta;
          if (rmask & 8u) f3 += delta;
        }
        u0 = ssd_score_to_u32(f0);
        u1 = ssd_score_to_u32(f1);
        u2 = ssd_score_to_u32(f2);
        u3 = ssd_score_to_u32(f3);
      }
      const bool g0 = v0 && (u0 > ZERO_ORD), g1 = v1 && (u1 > ZERO_ORD);
      const bool g2 = v2 && (u2 > ZERO_ORD), g3 = v3 && (u3 > ZERO_ORD);
      const bool e0 = v0 && (u0 == ZERO_ORD), e1 = v1 && (u1 == ZERO_ORD);
      const bool e2 = v2 && (u2 == ZERO_ORD), e3 = v3 && (u3 == ZERO_ORD);
      const unsigned int cG = (unsigned int)g0 + g1 + g2 + g3;
      const unsigned int cE = (unsigned int)e0 + e1 + e2 + e3;
      unsigned int tot_p = 0u;
      const unsigned int off_p = ssd_block_excl_scan_256(
          (cE << 16) | cG, s_warp, tid, tot_p);
      int gpos = cur_gt + static_cast<int>(off_p & 0xffffu);
      int epos = cur_eq + static_cast<int>(off_p >> 16);
      if (g0) { out_ids[gpos + (epos < need_eq ? epos : need_eq)] = gb + 0; gpos++; }
      else if (e0) { if (epos < need_eq) out_ids[gpos + epos] = gb + 0; epos++; }
      if (g1) { out_ids[gpos + (epos < need_eq ? epos : need_eq)] = gb + 1; gpos++; }
      else if (e1) { if (epos < need_eq) out_ids[gpos + epos] = gb + 1; epos++; }
      if (g2) { out_ids[gpos + (epos < need_eq ? epos : need_eq)] = gb + 2; gpos++; }
      else if (e2) { if (epos < need_eq) out_ids[gpos + epos] = gb + 2; epos++; }
      if (g3) { out_ids[gpos + (epos < need_eq ? epos : need_eq)] = gb + 3; gpos++; }
      else if (e3) { if (epos < need_eq) out_ids[gpos + epos] = gb + 3; epos++; }
      cur_gt += static_cast<int>(tot_p & 0xffffu);
      cur_eq += static_cast<int>(tot_p >> 16);
      if (cur_gt == gt_total && cur_eq >= need_eq) break;
    }
    __syncthreads();
    if (out_scores != nullptr) {
      for (int i = tid; i < topk; i += 256) {
        const int orig = out_ids[i];
        float sc = srow[orig];
        if constexpr (APPLY_BONUS) {
          if (ssd_is_resident(orig, resident_bits, res_words)) sc += delta;
        }
        out_scores[i] = sc;
      }
      __syncthreads();
    }
    return topk;
  }

  if (n_tie1 <= 1024) {
)cuda"
R"cuda(
    int cur_A = 0;
    int cur_T = 0;
    for (int b0 = 0; b0 < len; b0 += 1024) {
      const int lb = b0 + tid * 4;
      const int gb = base_b + lb;
      unsigned int rmask = 0xfu;
      if constexpr (FILTER_RESIDENT || APPLY_BONUS) {
        rmask = (lb < len) ? ssd_res_nibble4(gb, resident_bits, res_words) : 0u;
      }
      const bool v0 = (lb + 0 < len) && (!FILTER_RESIDENT || ((rmask & 1u) != 0u));
      const bool v1 = (lb + 1 < len) && (!FILTER_RESIDENT || ((rmask & 2u) != 0u));
      const bool v2 = (lb + 2 < len) && (!FILTER_RESIDENT || ((rmask & 4u) != 0u));
      const bool v3 = (lb + 3 < len) && (!FILTER_RESIDENT || ((rmask & 8u) != 0u));
      unsigned int u0 = 0u, u1 = 0u, u2 = 0u, u3 = 0u;
      if (v0 || v1 || v2 || v3) {
        const float4 fv = *reinterpret_cast<const float4*>(s_base + lb);
        float f0 = fv.x, f1 = fv.y, f2 = fv.z, f3 = fv.w;
        if constexpr (APPLY_BONUS) {
          if (rmask & 1u) f0 += delta;
          if (rmask & 2u) f1 += delta;
          if (rmask & 4u) f2 += delta;
          if (rmask & 8u) f3 += delta;
        }
        u0 = ssd_score_to_u32(f0);
        u1 = ssd_score_to_u32(f1);
        u2 = ssd_score_to_u32(f2);
        u3 = ssd_score_to_u32(f3);
      }
      const unsigned int k0 = u0 >> 21, k1 = u1 >> 21;
      const unsigned int k2 = u2 >> 21, k3 = u3 >> 21;
      const bool a0 = v0 && (k0 > b1_u), a1 = v1 && (k1 > b1_u);
      const bool a2 = v2 && (k2 > b1_u), a3 = v3 && (k3 > b1_u);
      const bool t0 = v0 && (k0 == b1_u), t1 = v1 && (k1 == b1_u);
      const bool t2 = v2 && (k2 == b1_u), t3 = v3 && (k3 == b1_u);
      const unsigned int cA = (unsigned int)a0 + a1 + a2 + a3;
      const unsigned int cT = (unsigned int)t0 + t1 + t2 + t3;
      unsigned int tot_pack = 0u;
      const unsigned int off_pack = ssd_block_excl_scan_256(
          (cT << 16) | cA, s_warp, tid, tot_pack);
      int posA = cur_A + static_cast<int>(off_pack & 0xffffu);
      int posT = cur_T + static_cast<int>(off_pack >> 16);
      if (a0) sA[posA++] = gb + 0;
      if (a1) sA[posA++] = gb + 1;
      if (a2) sA[posA++] = gb + 2;
      if (a3) sA[posA++] = gb + 3;
      if (t0) { tie_u[posT] = u0; tie_b[posT] = gb + 0; posT++; }
      if (t1) { tie_u[posT] = u1; tie_b[posT] = gb + 1; posT++; }
      if (t2) { tie_u[posT] = u2; tie_b[posT] = gb + 2; posT++; }
      if (t3) { tie_u[posT] = u3; tie_b[posT] = gb + 3; posT++; }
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
      ssd_hist_find_thr<2048>(hist, need1, s_warp, s_res, tid, bkt2, gt2);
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
      ssd_hist_find_thr<1024>(hist, need2, s_warp, s_res, tid, bkt3, gt3);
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
        const unsigned int off_p = ssd_block_excl_scan_256(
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
      out_ids[i + ssd_lower_bound(sB, need1, val)] = val;
    }
    for (int j = tid; j < need1; j += 256) {
      const int val = sB[j];
      out_ids[j + ssd_lower_bound(sA, gt1, val)] = val;
    }
    __syncthreads();
    if (out_scores != nullptr) {
      for (int i = tid; i < topk; i += 256) {
        const int orig = out_ids[i];
        float sc = srow[orig];
        if constexpr (APPLY_BONUS) {
          if (ssd_is_resident(orig, resident_bits, res_words)) sc += delta;
        }
        out_scores[i] = sc;
      }
      __syncthreads();
    }
    return topk;
  }

  // Degenerate fallback (hist[bkt1] > 1024)
)cuda"
R"cuda(
#pragma unroll
  for (int i = 0; i < 8; ++i) hist[tid + i * 256] = 0u;
  __syncthreads();
  for (int b0 = 0; b0 < len; b0 += 1024) {
    const int lb = b0 + tid * 4;
    if (lb >= len) continue;
    unsigned int rmask = 0xfu;
    if constexpr (FILTER_RESIDENT || APPLY_BONUS) {
      rmask = ssd_res_nibble4(base_b + lb, resident_bits, res_words);
    }
    if constexpr (FILTER_RESIDENT) {
      if (rmask == 0u) continue;
    }
    const float4 fv = *reinterpret_cast<const float4*>(s_base + lb);
    float f0 = fv.x, f1 = fv.y, f2 = fv.z, f3 = fv.w;
    if constexpr (APPLY_BONUS) {
      if (rmask & 1u) f0 += delta;
      if (rmask & 2u) f1 += delta;
      if (rmask & 4u) f2 += delta;
      if (rmask & 8u) f3 += delta;
    }
    if ((lb + 0 < len) && (!FILTER_RESIDENT || ((rmask & 1u) != 0u))) {
      const unsigned int u0 = ssd_score_to_u32(f0);
      if ((u0 >> 21) == b1_u) atomicAdd(&hist[(u0 >> 10) & 2047u], 1u);
    }
    if ((lb + 1 < len) && (!FILTER_RESIDENT || ((rmask & 2u) != 0u))) {
      const unsigned int u1 = ssd_score_to_u32(f1);
      if ((u1 >> 21) == b1_u) atomicAdd(&hist[(u1 >> 10) & 2047u], 1u);
    }
    if ((lb + 2 < len) && (!FILTER_RESIDENT || ((rmask & 4u) != 0u))) {
      const unsigned int u2 = ssd_score_to_u32(f2);
      if ((u2 >> 21) == b1_u) atomicAdd(&hist[(u2 >> 10) & 2047u], 1u);
    }
    if ((lb + 3 < len) && (!FILTER_RESIDENT || ((rmask & 8u) != 0u))) {
      const unsigned int u3 = ssd_score_to_u32(f3);
      if ((u3 >> 21) == b1_u) atomicAdd(&hist[(u3 >> 10) & 2047u], 1u);
    }
  }
  __syncthreads();
  int bkt2 = 0, gt2 = 0;
  ssd_hist_find_thr<2048>(hist, need1, s_warp, s_res, tid, bkt2, gt2);
  const int need2 = need1 - gt2;
  const unsigned int b12_u = (b1_u << 11) | static_cast<unsigned int>(bkt2);

#pragma unroll
  for (int i = 0; i < 4; ++i) hist[tid + i * 256] = 0u;
  __syncthreads();
  for (int b0 = 0; b0 < len; b0 += 1024) {
    const int lb = b0 + tid * 4;
    if (lb >= len) continue;
    unsigned int rmask = 0xfu;
    if constexpr (FILTER_RESIDENT || APPLY_BONUS) {
      rmask = ssd_res_nibble4(base_b + lb, resident_bits, res_words);
    }
    if constexpr (FILTER_RESIDENT) {
      if (rmask == 0u) continue;
    }
    const float4 fv = *reinterpret_cast<const float4*>(s_base + lb);
    float f0 = fv.x, f1 = fv.y, f2 = fv.z, f3 = fv.w;
    if constexpr (APPLY_BONUS) {
      if (rmask & 1u) f0 += delta;
      if (rmask & 2u) f1 += delta;
      if (rmask & 4u) f2 += delta;
      if (rmask & 8u) f3 += delta;
    }
    if ((lb + 0 < len) && (!FILTER_RESIDENT || ((rmask & 1u) != 0u))) {
      const unsigned int u0 = ssd_score_to_u32(f0);
      if ((u0 >> 10) == b12_u) atomicAdd(&hist[u0 & 1023u], 1u);
    }
    if ((lb + 1 < len) && (!FILTER_RESIDENT || ((rmask & 2u) != 0u))) {
      const unsigned int u1 = ssd_score_to_u32(f1);
      if ((u1 >> 10) == b12_u) atomicAdd(&hist[u1 & 1023u], 1u);
    }
    if ((lb + 2 < len) && (!FILTER_RESIDENT || ((rmask & 4u) != 0u))) {
      const unsigned int u2 = ssd_score_to_u32(f2);
      if ((u2 >> 10) == b12_u) atomicAdd(&hist[u2 & 1023u], 1u);
    }
    if ((lb + 3 < len) && (!FILTER_RESIDENT || ((rmask & 8u) != 0u))) {
      const unsigned int u3 = ssd_score_to_u32(f3);
      if ((u3 >> 10) == b12_u) atomicAdd(&hist[u3 & 1023u], 1u);
    }
  }
  __syncthreads();
  int bkt3 = 0, gt3 = 0;
  ssd_hist_find_thr<1024>(hist, need2, s_warp, s_res, tid, bkt3, gt3);
  const int need3 = need2 - gt3;
  const unsigned int u_thr = (b12_u << 10) | static_cast<unsigned int>(bkt3);

  int cur_gt = 0;
  int cur_eq = 0;
  for (int b0 = 0; b0 < len; b0 += 1024) {
    const int lb = b0 + tid * 4;
    const int gb = base_b + lb;
    unsigned int rmask = 0xfu;
    if constexpr (FILTER_RESIDENT || APPLY_BONUS) {
      rmask = (lb < len) ? ssd_res_nibble4(gb, resident_bits, res_words) : 0u;
    }
    const bool v0 = (lb + 0 < len) && (!FILTER_RESIDENT || ((rmask & 1u) != 0u));
    const bool v1 = (lb + 1 < len) && (!FILTER_RESIDENT || ((rmask & 2u) != 0u));
    const bool v2 = (lb + 2 < len) && (!FILTER_RESIDENT || ((rmask & 4u) != 0u));
    const bool v3 = (lb + 3 < len) && (!FILTER_RESIDENT || ((rmask & 8u) != 0u));
    unsigned int u0 = 0u, u1 = 0u, u2 = 0u, u3 = 0u;
    if (v0 || v1 || v2 || v3) {
      const float4 fv = *reinterpret_cast<const float4*>(s_base + lb);
      float f0 = fv.x, f1 = fv.y, f2 = fv.z, f3 = fv.w;
      if constexpr (APPLY_BONUS) {
        if (rmask & 1u) f0 += delta;
        if (rmask & 2u) f1 += delta;
        if (rmask & 4u) f2 += delta;
        if (rmask & 8u) f3 += delta;
      }
      u0 = ssd_score_to_u32(f0);
      u1 = ssd_score_to_u32(f1);
      u2 = ssd_score_to_u32(f2);
      u3 = ssd_score_to_u32(f3);
    }
    const bool g0 = v0 && (u0 > u_thr), g1 = v1 && (u1 > u_thr);
    const bool g2 = v2 && (u2 > u_thr), g3 = v3 && (u3 > u_thr);
    const bool e0 = v0 && (u0 == u_thr), e1 = v1 && (u1 == u_thr);
    const bool e2 = v2 && (u2 == u_thr), e3 = v3 && (u3 == u_thr);
    const unsigned int cG = (unsigned int)g0 + g1 + g2 + g3;
    const unsigned int cE = (unsigned int)e0 + e1 + e2 + e3;
    unsigned int tot_p = 0u;
    const unsigned int off_p = ssd_block_excl_scan_256(
        (cE << 16) | cG, s_warp, tid, tot_p);
    int gpos = cur_gt + static_cast<int>(off_p & 0xffffu);
    int epos = cur_eq + static_cast<int>(off_p >> 16);
    if (g0) { out_ids[gpos + (epos < need3 ? epos : need3)] = gb + 0; gpos++; }
    else if (e0) { if (epos < need3) out_ids[gpos + epos] = gb + 0; epos++; }
    if (g1) { out_ids[gpos + (epos < need3 ? epos : need3)] = gb + 1; gpos++; }
    else if (e1) { if (epos < need3) out_ids[gpos + epos] = gb + 1; epos++; }
    if (g2) { out_ids[gpos + (epos < need3 ? epos : need3)] = gb + 2; gpos++; }
    else if (e2) { if (epos < need3) out_ids[gpos + epos] = gb + 2; epos++; }
    if (g3) { out_ids[gpos + (epos < need3 ? epos : need3)] = gb + 3; gpos++; }
    else if (e3) { if (epos < need3) out_ids[gpos + epos] = gb + 3; epos++; }
    cur_gt += static_cast<int>(tot_p & 0xffffu);
    cur_eq += static_cast<int>(tot_p >> 16);
  }
  __syncthreads();
  if (out_scores != nullptr) {
    for (int i = tid; i < topk; i += 256) {
      const int orig = out_ids[i];
      float sc = srow[orig];
      if constexpr (APPLY_BONUS) {
        if (ssd_is_resident(orig, resident_bits, res_words)) sc += delta;
      }
      out_scores[i] = sc;
    }
    __syncthreads();
  }
  return topk;
}
)cuda"
R"cuda(
// Stage-2 merge helper: runs exact 11+11+10-bit radix Top-K over `n_cand`
// candidate entries `(cand_scores, cand_ids)`, strictly skipping `cand_ids[i] < 0`.
// Emits ascending original block IDs into `out_ids[0..out_cnt)`, `-1` padded.
__device__ __forceinline__ int ssd_radix_topk_candidates(
    const float* __restrict__ cand_scores,
    const int* __restrict__ cand_ids,
    int n_cand,
    int topk,
    int* __restrict__ out_ids,
    SsdRadixTopkShared& sh,
    int tid) {
  unsigned int local_valid = 0u;
  for (int i = tid; i < n_cand; i += 256) {
    if (cand_ids[i] >= 0) local_valid++;
  }
  const int lane = tid & 31;
  const int warp = tid >> 5;
#pragma unroll
  for (int d = 16; d > 0; d >>= 1) {
    local_valid += __shfl_down_sync(0xffffffffu, local_valid, d);
  }
  if (lane == 0) sh.s_warp[warp] = local_valid;
  __syncthreads();
  if (tid == 0) {
    unsigned int tot = 0u;
#pragma unroll
    for (int w = 0; w < 8; ++w) tot += sh.s_warp[w];
    sh.s_res[3] = static_cast<int>(tot);
  }
  __syncthreads();
  const int total_valid = sh.s_res[3];

  if (total_valid <= topk) {
    int cur = 0;
    for (int i0 = 0; i0 < n_cand; i0 += 256) {
      const int idx = i0 + tid;
      const int id = (idx < n_cand) ? cand_ids[idx] : -1;
      const bool ok = (id >= 0);
      unsigned int tot = 0u;
      const unsigned int off =
          ssd_block_excl_scan_256(ok ? 1u : 0u, sh.s_warp, tid, tot);
      if (ok && cur + static_cast<int>(off) < topk) {
        out_ids[cur + static_cast<int>(off)] = id;
      }
      cur += static_cast<int>(tot);
    }
    for (int i = total_valid + tid; i < topk; i += 256) {
      out_ids[i] = -1;
    }
    __syncthreads();
    return total_valid;
  }

  unsigned int* hist = sh.hist;
  unsigned int* tie_u = sh.tie_u;
  int* tie_b = sh.tie_b;
  int* sA = sh.sA;
  int* sB = sh.sB;
  unsigned int* s_warp = sh.s_warp;
  int* s_res = sh.s_res;

#pragma unroll
  for (int i = 0; i < 8; ++i) hist[tid + i * 256] = 0u;
  __syncthreads();

  constexpr unsigned int ZERO_ORD = 0x80000000u;
  constexpr int ZERO_BKT = 1024;
  unsigned int local_zero = 0u;
  for (int i = tid; i < n_cand; i += 256) {
    if (cand_ids[i] >= 0) {
      const float v = cand_scores[i];
      if (v == 0.0f) local_zero++;
      else atomicAdd(&hist[ssd_score_to_u32(v) >> 21], 1u);
    }
  }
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
  ssd_hist_find_thr<2048>(hist, topk, s_warp, s_res, tid, bkt1, gt1);
  const int n_tie1 = static_cast<int>(hist[bkt1]);
  __syncthreads();
  const int need1 = topk - gt1;
  const unsigned int b1_u = static_cast<unsigned int>(bkt1);

  const int n_sub1024 = (bkt1 == ZERO_BKT) ? (n_tie1 - n_zero) : 0;
  if (bkt1 == ZERO_BKT && need1 > n_sub1024) {
    const int gt_total = gt1 + n_sub1024;
    const int need_eq = need1 - n_sub1024;
    int cur_gt = 0;
    int cur_eq = 0;
    for (int i0 = 0; i0 < n_cand; i0 += 256) {
      const int idx = i0 + tid;
      const int id = (idx < n_cand) ? cand_ids[idx] : -1;
      const bool ok = (id >= 0);
      const unsigned int u = ok ? ssd_score_to_u32(cand_scores[idx]) : 0u;
      const bool is_gt = ok && (u > ZERO_ORD);
      const bool is_eq = ok && (u == ZERO_ORD);
      unsigned int tot_p = 0u;
      const unsigned int off_p = ssd_block_excl_scan_256(
          ((unsigned int)is_eq << 16) | (unsigned int)is_gt,
          s_warp, tid, tot_p);
      const int gt_bef = cur_gt + static_cast<int>(off_p & 0xffffu);
      const int eq_bef = cur_eq + static_cast<int>(off_p >> 16);
      if (is_gt || (is_eq && eq_bef < need_eq)) {
        out_ids[gt_bef + (eq_bef < need_eq ? eq_bef : need_eq)] = id;
      }
      cur_gt += static_cast<int>(tot_p & 0xffffu);
      cur_eq += static_cast<int>(tot_p >> 16);
      if (cur_gt == gt_total && cur_eq >= need_eq) break;
    }
    __syncthreads();
    return topk;
  }

  if (n_tie1 <= 1024) {
)cuda"
R"cuda(
    int cur_A = 0;
    int cur_T = 0;
    for (int i0 = 0; i0 < n_cand; i0 += 256) {
      const int idx = i0 + tid;
      const int id = (idx < n_cand) ? cand_ids[idx] : -1;
      const bool ok = (id >= 0);
      const unsigned int u = ok ? ssd_score_to_u32(cand_scores[idx]) : 0u;
      const unsigned int k = u >> 21;
      const bool is_a = ok && (k > b1_u);
      const bool is_t = ok && (k == b1_u);
      unsigned int tot_p = 0u;
      const unsigned int off_p = ssd_block_excl_scan_256(
          ((unsigned int)is_t << 16) | (unsigned int)is_a,
          s_warp, tid, tot_p);
      const int posA = cur_A + static_cast<int>(off_p & 0xffffu);
      const int posT = cur_T + static_cast<int>(off_p >> 16);
      if (is_a) sA[posA] = id;
      if (is_t) { tie_u[posT] = u; tie_b[posT] = id; }
      cur_A += static_cast<int>(tot_p & 0xffffu);
      cur_T += static_cast<int>(tot_p >> 16);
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
      ssd_hist_find_thr<2048>(hist, need1, s_warp, s_res, tid, bkt2, gt2);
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
      ssd_hist_find_thr<1024>(hist, need2, s_warp, s_res, tid, bkt3, gt3);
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
        const unsigned int off_p = ssd_block_excl_scan_256(
            ((unsigned int)is_eq << 16) | (unsigned int)is_gt,
            s_warp, tid, tot_p);
        const int gt_bef = cur_gt + static_cast<int>(off_p & 0xffffu);
        const int eq_bef = cur_eq + static_cast<int>(off_p >> 16);
        if (is_gt || (is_eq && eq_bef < need3)) {
          sB[gt_bef + (eq_bef < need3 ? eq_bef : need3)] = tie_b[idx];
        }
        cur_gt += static_cast<int>(tot_p & 0xffffu);
        cur_eq += static_cast<int>(tot_p >> 16);
      }
      __syncthreads();
    }

    for (int i = tid; i < gt1; i += 256) {
      const int val = sA[i];
      out_ids[i + ssd_lower_bound(sB, need1, val)] = val;
    }
    for (int j = tid; j < need1; j += 256) {
      const int val = sB[j];
      out_ids[j + ssd_lower_bound(sA, gt1, val)] = val;
    }
    __syncthreads();
    return topk;
  }

  // Degenerate fallback
#pragma unroll
  for (int i = 0; i < 8; ++i) hist[tid + i * 256] = 0u;
  __syncthreads();
  for (int i = tid; i < n_cand; i += 256) {
    if (cand_ids[i] >= 0) {
      const unsigned int u = ssd_score_to_u32(cand_scores[i]);
      if ((u >> 21) == b1_u) atomicAdd(&hist[(u >> 10) & 2047u], 1u);
    }
  }
  __syncthreads();
  int bkt2 = 0, gt2 = 0;
  ssd_hist_find_thr<2048>(hist, need1, s_warp, s_res, tid, bkt2, gt2);
  const int need2 = need1 - gt2;
  const unsigned int b12_u = (b1_u << 11) | static_cast<unsigned int>(bkt2);

#pragma unroll
  for (int i = 0; i < 4; ++i) hist[tid + i * 256] = 0u;
  __syncthreads();
  for (int i = tid; i < n_cand; i += 256) {
    if (cand_ids[i] >= 0) {
      const unsigned int u = ssd_score_to_u32(cand_scores[i]);
      if ((u >> 10) == b12_u) atomicAdd(&hist[u & 1023u], 1u);
    }
  }
  __syncthreads();
  int bkt3 = 0, gt3 = 0;
  ssd_hist_find_thr<1024>(hist, need2, s_warp, s_res, tid, bkt3, gt3);
  const int need3 = need2 - gt3;
  const unsigned int u_thr = (b12_u << 10) | static_cast<unsigned int>(bkt3);

  int cur_gt = 0;
  int cur_eq = 0;
  for (int i0 = 0; i0 < n_cand; i0 += 256) {
    const int idx = i0 + tid;
    const int id = (idx < n_cand) ? cand_ids[idx] : -1;
    const bool ok = (id >= 0);
    const unsigned int u = ok ? ssd_score_to_u32(cand_scores[idx]) : 0u;
    const bool is_gt = ok && (u > u_thr);
    const bool is_eq = ok && (u == u_thr);
    unsigned int tot_p = 0u;
    const unsigned int off_p = ssd_block_excl_scan_256(
        ((unsigned int)is_eq << 16) | (unsigned int)is_gt,
        s_warp, tid, tot_p);
    const int gt_bef = cur_gt + static_cast<int>(off_p & 0xffffu);
    const int eq_bef = cur_eq + static_cast<int>(off_p >> 16);
    if (is_gt || (is_eq && eq_bef < need3)) {
      out_ids[gt_bef + (eq_bef < need3 ? eq_bef : need3)] = id;
    }
    cur_gt += static_cast<int>(tot_p & 0xffffu);
    cur_eq += static_cast<int>(tot_p >> 16);
  }
  __syncthreads();
  return topk;
}

// Kernel 2A: 1-stage single or fused dual-output Top-K.
)cuda"
R"cuda(
// Supports both base_pos mode (query_ends == nullptr) and batch mode (query_ends != nullptr).
// Grid: dim3(q_cnt, 1, 1), Block: dim3(256, 1, 1)
template <bool DUAL, bool APPLY_BONUS>
__global__ __launch_bounds__(256, 4) void qwen4_ssd_kv_topk_radix_cuda(
    const float* __restrict__ scores,
    const int* __restrict__ query_ends,
    const unsigned int* __restrict__ resident_bits,
    int* __restrict__ out_sel_a,
    int* __restrict__ out_sel_b,
    int* __restrict__ out_num_selected,
    int* __restrict__ out_row_is_dense,
    int q0,
    int num_index_blocks,
    int res_words,
    int score_stride,
    int base_pos,
    int topk,
    int dst_a_stride,
    float residency_bonus) {
  const int ql = static_cast<int>(blockIdx.x);
  const int q = q0 + ql;
  const int tid = static_cast<int>(threadIdx.x);

  const int q_end = (query_ends != nullptr) ? query_ends[q] : (base_pos + q + 1);
  int complete = (q_end > 0) ? (q_end >> 2) : 0;
  if (complete > num_index_blocks) complete = num_index_blocks;

  __shared__ SsdRadixTopkShared sh;
  const float* srow = (scores != nullptr) ? (scores + (size_t)ql * score_stride) : nullptr;
  int* dst_a = out_sel_a + (size_t)q * dst_a_stride;

  if constexpr (!DUAL) {
    if (complete <= topk) {
      for (int i = tid; i < topk; i += 256) {
        dst_a[i] = (i < complete) ? i : -1;
      }
      if (tid == 0) {
        if (out_num_selected != nullptr) out_num_selected[q] = complete;
        if (out_row_is_dense != nullptr) out_row_is_dense[q] = 1;
      }
      return;
    }
    const int cnt = ssd_radix_topk_slice<false, false>(
        srow, 0, complete, topk, 0.0f, nullptr, 0, dst_a, nullptr, sh, tid);
    if (tid == 0) {
      if (out_num_selected != nullptr) out_num_selected[q] = cnt;
      if (out_row_is_dense != nullptr) out_row_is_dense[q] = 0;
    }
  } else {
    int* dst_b = out_sel_b + (size_t)q * topk;
    // 1) sel_res: strictly unbiased resident-only top-K (even when complete <= topk!)
    const int res_cnt = ssd_radix_topk_slice<true, false>(
        srow, 0, complete, topk, 0.0f, resident_bits, res_words,
        dst_a, nullptr, sh, tid);
    if (tid == 0) {
      if (out_num_selected != nullptr) out_num_selected[q] = res_cnt;
      if (out_row_is_dense != nullptr) out_row_is_dense[q] = 0;
    }

    // 2) sel_next: all blocks (with MFlashKV adaptive residency bonus if APPLY_BONUS)
    if (complete <= topk) {
      for (int i = tid; i < topk; i += 256) {
        dst_b[i] = (i < complete) ? i : -1;
      }
      return;
    }
    float delta = 0.0f;
    if constexpr (APPLY_BONUS) {
      delta = ssd_row_mean_delta_256(
          srow, complete, residency_bonus,
          reinterpret_cast<float*>(sh.s_warp), tid);
    }
    (void)ssd_radix_topk_slice<false, APPLY_BONUS>(
        srow, 0, complete, topk, delta, resident_bits, res_words,
        dst_b, nullptr, sh, tid);
  }
}

// Kernel 2B: Deterministic row mean -> adaptive residency bonus delta[q]
// Grid: dim3(q_cnt, 1, 1), Block: dim3(256, 1, 1)
__global__ __launch_bounds__(256, 4) void qwen4_ssd_kv_row_mean_delta_cuda(
    const float* __restrict__ scores,
    const int* __restrict__ query_ends,
    float* __restrict__ out_delta,
    int q0,
    int num_index_blocks,
    int score_stride,
    int base_pos,
    int topk,
    float residency_bonus) {
  const int ql = static_cast<int>(blockIdx.x);
  const int q = q0 + ql;
  const int tid = static_cast<int>(threadIdx.x);

  const int q_end = (query_ends != nullptr) ? query_ends[q] : (base_pos + q + 1);
  int complete = (q_end > 0) ? (q_end >> 2) : 0;
  if (complete > num_index_blocks) complete = num_index_blocks;

  if (complete <= topk || residency_bonus <= 0.0f) {
    if (tid == 0) out_delta[ql] = 0.0f;
    return;
  }
  __shared__ float s_f32_warp[8];
  const float delta = ssd_row_mean_delta_256(
      scores + (size_t)ql * score_stride, complete, residency_bonus,
      s_f32_warp, tid);
  if (tid == 0) out_delta[ql] = delta;
}

// Kernel 2C: 2-Stage Split-K Top-K Stage 1
// Grid: dim3(num_splits, q_cnt, 1), Block: dim3(256, 1, 1)
template <bool FILTER_RESIDENT, bool APPLY_BONUS>
__global__ __launch_bounds__(256, 4) void qwen4_ssd_kv_topk_split_stage1_cuda(
    const float* __restrict__ scores,
    const int* __restrict__ query_ends,
    const unsigned int* __restrict__ resident_bits,
    const float* __restrict__ row_delta,
    float* __restrict__ cand_scores,
    int* __restrict__ cand_ids,
    int q0,
    int num_index_blocks,
    int res_words,
    int score_stride,
    int cand_row_stride,
    int base_pos,
    int topk,
    int num_splits) {
  const int split = static_cast<int>(blockIdx.x);
  const int ql = static_cast<int>(blockIdx.y);
  const int q = q0 + ql;
  const int tid = static_cast<int>(threadIdx.x);

  const int q_end = (query_ends != nullptr) ? query_ends[q] : (base_pos + q + 1);
  int complete = (q_end > 0) ? (q_end >> 2) : 0;
  if (complete > num_index_blocks) complete = num_index_blocks;

  const int min_split_complete = max(2048, num_splits * topk);
  if (complete <= min_split_complete) return;

  const size_t dst_off = (size_t)ql * cand_row_stride + (size_t)split * topk;
  float* dst_scores = cand_scores + dst_off;
  int* dst_ids = cand_ids + dst_off;

  const int chunk = (((complete + num_splits - 1) / num_splits + 3) & ~3);
  const int start = split * chunk;
  if (start >= complete) {
    for (int i = tid; i < topk; i += 256) {
      dst_ids[i] = -1;
      dst_scores[i] = ssd_neg_inf();
    }
    return;
  }
  const int end = min(start + chunk, complete);
  const int len = end - start;

  __shared__ SsdRadixTopkShared sh;
  const float delta = (APPLY_BONUS && row_delta != nullptr) ? row_delta[ql] : 0.0f;
  (void)ssd_radix_topk_slice<FILTER_RESIDENT, APPLY_BONUS>(
      scores + (size_t)ql * score_stride, start, len, topk, delta,
      resident_bits, res_words, dst_ids, dst_scores, sh, tid);
}

// Kernel 2D: 2-Stage Split-K Top-K Stage 2
// Grid: dim3(q_cnt, 1, 1), Block: dim3(256, 1, 1)
template <bool FILTER_RESIDENT, bool APPLY_BONUS>
__global__ __launch_bounds__(256, 4) void qwen4_ssd_kv_topk_split_stage2_cuda(
    const float* __restrict__ scores,
    const float* __restrict__ cand_scores,
    const int* __restrict__ cand_ids,
    const int* __restrict__ query_ends,
    const unsigned int* __restrict__ resident_bits,
    const float* __restrict__ row_delta,
    int* __restrict__ out_ids,
    int* __restrict__ out_num_selected,
    int* __restrict__ out_row_is_dense,
    int q0,
    int num_index_blocks,
    int res_words,
    int score_stride,
    int cand_row_stride,
    int base_pos,
    int topk,
    int dst_stride,
    int num_splits) {
  const int ql = static_cast<int>(blockIdx.x);
  const int q = q0 + ql;
  const int tid = static_cast<int>(threadIdx.x);

  const int q_end = (query_ends != nullptr) ? query_ends[q] : (base_pos + q + 1);
  int complete = (q_end > 0) ? (q_end >> 2) : 0;
  if (complete > num_index_blocks) complete = num_index_blocks;

  int* dst = out_ids + (size_t)q * dst_stride;
  __shared__ SsdRadixTopkShared sh;

  if constexpr (!FILTER_RESIDENT) {
    if (complete <= topk) {
      for (int i = tid; i < topk; i += 256) {
        dst[i] = (i < complete) ? i : -1;
      }
      if (tid == 0) {
        if (out_num_selected != nullptr) out_num_selected[q] = complete;
        if (out_row_is_dense != nullptr) out_row_is_dense[q] = 1;
      }
      return;
    }
  }

  const int min_split_complete = max(2048, num_splits * topk);
  if (complete <= min_split_complete) {
    const float delta = (APPLY_BONUS && row_delta != nullptr) ? row_delta[ql] : 0.0f;
    const int cnt = ssd_radix_topk_slice<FILTER_RESIDENT, APPLY_BONUS>(
        (scores != nullptr) ? (scores + (size_t)ql * score_stride) : nullptr,
        0, complete, topk, delta, resident_bits, res_words,
        dst, nullptr, sh, tid);
    if (tid == 0) {
      if (out_num_selected != nullptr) out_num_selected[q] = cnt;
      if (out_row_is_dense != nullptr) out_row_is_dense[q] = 0;
    }
    return;
  }

  const int n_cand = num_splits * topk;
  const int cnt = ssd_radix_topk_candidates(
      cand_scores + (size_t)ql * cand_row_stride,
      cand_ids + (size_t)ql * cand_row_stride,
      n_cand, topk, dst, sh, tid);
  if (tid == 0) {
    if (out_num_selected != nullptr) out_num_selected[q] = cnt;
    if (out_row_is_dense != nullptr) out_row_is_dense[q] = 0;
  }
}
)cuda"
R"cuda(
// Kernel 2A-Dual: 1-stage parallel dual-output Top-K (`sel_res` || `sel_next`).
// Grid: dim3(2, q_cnt, 1), Block: dim3(256, 1, 1)
//   blockIdx.x == 0 -> Pass 0: sel_res (unbiased resident-only) + num_selected/row_is_dense
//   blockIdx.x == 1 -> Pass 1: sel_next (all blocks + optional bonus) + unconditional
//                      row_sum[ql] = 0.0 reset when FROM_SUM == true.
template <bool APPLY_BONUS, bool FROM_SUM>
__global__ __launch_bounds__(256, 4) void qwen4_ssd_kv_topk_radix_dual_cuda(
    const float* __restrict__ scores,
    const int* __restrict__ query_ends,
    const unsigned int* __restrict__ resident_bits,
    double* __restrict__ row_sum,
    int* __restrict__ out_sel_res,
    int* __restrict__ out_sel_next,
    int* __restrict__ out_num_selected,
    int* __restrict__ out_row_is_dense,
    int q0,
    int num_index_blocks,
    int res_words,
    int score_stride,
    int base_pos,
    int topk,
    int dst_res_stride,
    float residency_bonus) {
  const bool pass2 = (blockIdx.x != 0);
  const int ql = static_cast<int>(blockIdx.y);
  const int q = q0 + ql;
  const int tid = static_cast<int>(threadIdx.x);

  const int q_end = (query_ends != nullptr) ? query_ends[q] : (base_pos + q + 1);
  int complete = (q_end > 0) ? (q_end >> 2) : 0;
  if (complete > num_index_blocks) complete = num_index_blocks;

  __shared__ SsdRadixTopkShared sh;
  const float* srow =
      (scores != nullptr) ? (scores + (size_t)ql * score_stride) : nullptr;

  if (!pass2) {
    int* dst_res = out_sel_res + (size_t)q * dst_res_stride;
    const int res_cnt = ssd_radix_topk_slice<true, false>(
        srow, 0, complete, topk, 0.0f, resident_bits, res_words,
        dst_res, nullptr, sh, tid);
    if (tid == 0) {
      if (out_num_selected != nullptr) out_num_selected[q] = res_cnt;
      if (out_row_is_dense != nullptr) out_row_is_dense[q] = 0;
    }
    return;
  }

  float delta = 0.0f;
  if constexpr (APPLY_BONUS && FROM_SUM) {
    if (complete > topk && residency_bonus > 0.0f) {
      const float mean =
          static_cast<float>(row_sum[ql] / static_cast<double>(complete));
      delta = residency_bonus * fmaxf(mean, 0.1f);
    }
  }
  if constexpr (FROM_SUM) {
    __syncthreads();
    if (tid == 0) row_sum[ql] = 0.0;
  }

  int* dst_next = out_sel_next + (size_t)q * topk;
  if (complete <= topk) {
    for (int i = tid; i < topk; i += 256) {
      dst_next[i] = (i < complete) ? i : -1;
    }
    return;
  }

  if constexpr (APPLY_BONUS && !FROM_SUM) {
    delta = ssd_row_mean_delta_256(
        srow, complete, residency_bonus,
        reinterpret_cast<float*>(sh.s_warp), tid);
  }
  (void)ssd_radix_topk_slice<false, APPLY_BONUS>(
      srow, 0, complete, topk, delta, resident_bits, res_words,
      dst_next, nullptr, sh, tid);
}

// Kernel 2C-Dual: Fused Parallel 2-Stage Split-K Top-K Stage 1
// Runs Pass 0 (`sel_res` -> cand plane 0) and Pass 1 (`sel_next` -> cand plane 1)
// in ONE launch with zero WAR barrier between passes!
// Grid: dim3(2 * num_splits, q_cnt, 1), Block: dim3(256, 1, 1)
template <bool APPLY_BONUS, bool FROM_SUM>
__global__ __launch_bounds__(256, 4) void qwen4_ssd_kv_topk_split_stage1_dual_cuda(
    const float* __restrict__ scores,
    const int* __restrict__ query_ends,
    const unsigned int* __restrict__ resident_bits,
    const float* __restrict__ row_delta,
    const double* __restrict__ row_sum,
    float* __restrict__ cand_scores,
    int* __restrict__ cand_ids,
    int q0,
    int q_cnt,
    int num_index_blocks,
    int res_words,
    int score_stride,
    int cand_row_stride,
    int base_pos,
    int topk,
    int num_splits,
    float residency_bonus) {
  const bool pass2 = (static_cast<int>(blockIdx.x) >= num_splits);
  const int split = pass2
      ? (static_cast<int>(blockIdx.x) - num_splits)
      : static_cast<int>(blockIdx.x);
  const int ql = static_cast<int>(blockIdx.y);
  const int q = q0 + ql;
  const int tid = static_cast<int>(threadIdx.x);

  const int q_end = (query_ends != nullptr) ? query_ends[q] : (base_pos + q + 1);
  int complete = (q_end > 0) ? (q_end >> 2) : 0;
  if (complete > num_index_blocks) complete = num_index_blocks;

  const int min_split_complete = max(2048, num_splits * topk);
  if (complete <= min_split_complete) return;

  const size_t plane_off = pass2 ? ((size_t)q_cnt * cand_row_stride) : 0;
  const size_t dst_off =
      plane_off + (size_t)ql * cand_row_stride + (size_t)split * topk;
  float* dst_scores = cand_scores + dst_off;
  int* dst_ids = cand_ids + dst_off;

  const int chunk = (((complete + num_splits - 1) / num_splits + 3) & ~3);
  const int start = split * chunk;
  if (start >= complete) {
    for (int i = tid; i < topk; i += 256) {
      dst_ids[i] = -1;
      dst_scores[i] = ssd_neg_inf();
    }
    return;
  }
  const int end = min(start + chunk, complete);
  const int len = end - start;

  __shared__ SsdRadixTopkShared sh;
  const float* srow = scores + (size_t)ql * score_stride;
  if (!pass2) {
    (void)ssd_radix_topk_slice<true, false>(
        srow, start, len, topk, 0.0f,
        resident_bits, res_words, dst_ids, dst_scores, sh, tid);
  } else {
    float delta = 0.0f;
    if constexpr (APPLY_BONUS) {
      if constexpr (FROM_SUM) {
        if (complete > topk && residency_bonus > 0.0f) {
          const float mean =
              static_cast<float>(row_sum[ql] / static_cast<double>(complete));
          delta = residency_bonus * fmaxf(mean, 0.1f);
        }
      } else {
        delta = (row_delta != nullptr) ? row_delta[ql] : 0.0f;
      }
    }
    (void)ssd_radix_topk_slice<false, APPLY_BONUS>(
        srow, start, len, topk, delta,
        resident_bits, res_words, dst_ids, dst_scores, sh, tid);
  }
}

// Kernel 2D-Dual: Fused Parallel 2-Stage Split-K Top-K Stage 2
// Merges plane 0 -> `out_sel_res` (and `out_num_selected`/`out_row_is_dense`)
// AND plane 1 -> `out_sel_next` in ONE launch, and unconditionally resets
// `row_sum[ql] = 0.0` on Pass 1 when FROM_SUM == true!
// Grid: dim3(2, q_cnt, 1), Block: dim3(256, 1, 1)
template <bool APPLY_BONUS, bool FROM_SUM>
__global__ __launch_bounds__(256, 4) void qwen4_ssd_kv_topk_split_stage2_dual_cuda(
    const float* __restrict__ scores,
    const float* __restrict__ cand_scores,
    const int* __restrict__ cand_ids,
    const int* __restrict__ query_ends,
    const unsigned int* __restrict__ resident_bits,
    const float* __restrict__ row_delta,
    double* __restrict__ row_sum,
    int* __restrict__ out_sel_res,
    int* __restrict__ out_sel_next,
    int* __restrict__ out_num_selected,
    int* __restrict__ out_row_is_dense,
    int q0,
    int q_cnt,
    int num_index_blocks,
    int res_words,
    int score_stride,
    int cand_row_stride,
    int base_pos,
    int topk,
    int dst_res_stride,
    int num_splits,
    float residency_bonus) {
  const bool pass2 = (blockIdx.x != 0);
  const int ql = static_cast<int>(blockIdx.y);
  const int q = q0 + ql;
  const int tid = static_cast<int>(threadIdx.x);

  const int q_end = (query_ends != nullptr) ? query_ends[q] : (base_pos + q + 1);
  int complete = (q_end > 0) ? (q_end >> 2) : 0;
  if (complete > num_index_blocks) complete = num_index_blocks;

  const int min_split_complete = max(2048, num_splits * topk);
  const size_t plane_off = pass2 ? ((size_t)q_cnt * cand_row_stride) : 0;
  __shared__ SsdRadixTopkShared sh;

  if (!pass2) {
    int* dst_res = out_sel_res + (size_t)q * dst_res_stride;
    int cnt = 0;
    if (complete <= min_split_complete) {
      cnt = ssd_radix_topk_slice<true, false>(
          (scores != nullptr) ? (scores + (size_t)ql * score_stride) : nullptr,
          0, complete, topk, 0.0f, resident_bits, res_words,
          dst_res, nullptr, sh, tid);
    } else {
      cnt = ssd_radix_topk_candidates(
          cand_scores + plane_off + (size_t)ql * cand_row_stride,
          cand_ids + plane_off + (size_t)ql * cand_row_stride,
          num_splits * topk, topk, dst_res, sh, tid);
    }
    if (tid == 0) {
      if (out_num_selected != nullptr) out_num_selected[q] = cnt;
      if (out_row_is_dense != nullptr) out_row_is_dense[q] = 0;
    }
    return;
  }

  float delta = 0.0f;
  if constexpr (APPLY_BONUS) {
    if constexpr (FROM_SUM) {
      if (complete > topk && residency_bonus > 0.0f) {
        const float mean =
            static_cast<float>(row_sum[ql] / static_cast<double>(complete));
        delta = residency_bonus * fmaxf(mean, 0.1f);
      }
    } else {
      delta = (row_delta != nullptr) ? row_delta[ql] : 0.0f;
    }
  }
  if constexpr (FROM_SUM) {
    __syncthreads();
    if (tid == 0) row_sum[ql] = 0.0;
  }

  int* dst_next = out_sel_next + (size_t)q * topk;
  if (complete <= topk) {
    for (int i = tid; i < topk; i += 256) {
      dst_next[i] = (i < complete) ? i : -1;
    }
    return;
  }
  if (complete <= min_split_complete) {
    (void)ssd_radix_topk_slice<false, APPLY_BONUS>(
        (scores != nullptr) ? (scores + (size_t)ql * score_stride) : nullptr,
        0, complete, topk, delta, resident_bits, res_words,
        dst_next, nullptr, sh, tid);
    return;
  }
  (void)ssd_radix_topk_candidates(
      cand_scores + plane_off + (size_t)ql * cand_row_stride,
      cand_ids + plane_off + (size_t)ql * cand_row_stride,
      num_splits * topk, topk, dst_next, sh, tid);
}

// Kernel 2E: Compact pre-selected block_ids (removes any -1 padding/holes,
// computes exact num_selected[q], sets row_is_dense[q] = 0).
// Grid: dim3(Q_len, 1, 1), Block: dim3(256, 1, 1)
__global__ __launch_bounds__(256, 4) void qwen4_ssd_kv_compact_selected_cuda(
    const int* __restrict__ src_ids,
    int* __restrict__ dst_ids,
    int* __restrict__ num_selected,
    int* __restrict__ row_is_dense,
    int row_offset,
    int src_topk,
    int dst_stride) {
  const int q = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int* src = src_ids + (size_t)(row_offset + q) * src_topk;
  int* dst = dst_ids + (size_t)q * dst_stride;

  __shared__ unsigned int s_warp[8];
  int cur = 0;
  for (int i0 = 0; i0 < src_topk; i0 += 256) {
    const int idx = i0 + tid;
    const int blk = (idx < src_topk) ? src[idx] : -1;
    const bool ok = (blk >= 0);
    unsigned int tot = 0u;
    const unsigned int off = ssd_block_excl_scan_256(ok ? 1u : 0u, s_warp, tid, tot);
    if (ok) {
      dst[cur + static_cast<int>(off)] = blk;
    }
    cur += static_cast<int>(tot);
  }
  if (tid == 0) {
    num_selected[q] = cur;
    if (row_is_dense != nullptr) row_is_dense[q] = 0;
  }
}
)cuda"
R"cuda(
// ============================================================================
// 3. 4-Token (PAGE_SIZE = 4) Dense Prefill FlashAttention-2
//    qwen4_paged_dense_prefill_d256_p4_cuda<IS_NVFP4, FUSED_GATE>
//    Exact mirror of qwen4_paged_dense_prefill_d256_cuda (Br=64, Bc=32, D=256,
//    4 warps, 48 KB static SMEM, 2 CTAs/SM), loading 8 x 4-token slots per
//    32-token tile and masking any cold/invalid slot (`slot < 0`) cleanly.
// ============================================================================
__device__ __forceinline__ unsigned int ssd_load_p4_tile_kv256_bf16(
    nv_bfloat16* dst, const nv_bfloat16* pool_base,
    const int* __restrict__ block_table,
    int tile_blk0, int Hkv, int hkv,
    int max_4tok_blocks, int num_pool_slots,
    int k_start, int K_len, bool checked, int tid) {
  const int r_in_blk = tid >> 5;
  const int c8 = tid & 31;
  unsigned int valid_slot_mask = 0u;
#pragma unroll
  for (int s = 0; s < 8; ++s) {
    const int b = tile_blk0 + s;
    const int slot = (b < max_4tok_blocks) ? __ldg(block_table + b) : -1;
    const bool slot_ok = (slot >= 0 && slot < num_pool_slots);
    if (slot_ok) valid_slot_mask |= (1u << s);
    const int r = s * 4 + r_in_blk;
    const bool ok = slot_ok && (!checked || (k_start + r < K_len));
    const nv_bfloat16* gptr = ok
        ? (pool_base + (((long long)slot * Hkv + hkv) * 4 + r_in_blk) * 256 + c8 * 8)
        : pool_base;
    ssd_cp16_zfill(&dst[ssd_swiz256(r, c8)], gptr, ok);
  }
  ptx_cp_commit();
  return valid_slot_mask;
}

__device__ __forceinline__ unsigned int ssd_load_p4_tile_kv256_nvfp4(
    nv_bfloat16* dst, const void* pool_base, const unsigned char* scales_base,
    const int* __restrict__ block_table,
    int tile_blk0, int Hkv, int hkv,
    int max_4tok_blocks, int num_pool_slots,
    int k_start, int K_len, bool checked, int tid) {
  const int s = tid >> 4;
  const int g = tid & 15;
  const int b = tile_blk0 + s;
  const int slot = (b < max_4tok_blocks) ? __ldg(block_table + b) : -1;
  const bool slot_ok = (slot >= 0 && slot < num_pool_slots);
  const long long base_row = slot_ok ? (((long long)slot * Hkv + hkv) * 4LL) : 0LL;
  const uint2* p_u2 = reinterpret_cast<const uint2*>(pool_base);
#pragma unroll
  for (int r_in_blk = 0; r_in_blk < 4; ++r_in_blk) {
    const int r = s * 4 + r_in_blk;
    const bool ok = slot_ok && (!checked || (k_start + r < K_len));
    uint4 lo = make_uint4(0u, 0u, 0u, 0u);
    uint4 hi = make_uint4(0u, 0u, 0u, 0u);
    if (ok) {
      const long long g_off = (base_row + r_in_blk) * 16LL + g;
      kv_dequant_group16_nvfp4_to_bf16_u4x2(
          __ldg(p_u2 + g_off), __ldg(scales_base + g_off), lo, hi);
    }
    *reinterpret_cast<uint4*>(&dst[ssd_swiz256(r, g * 2)]) = lo;
    *reinterpret_cast<uint4*>(&dst[ssd_swiz256(r, g * 2 + 1)]) = hi;
  }
  // Build 8-bit valid_slot_mask across all 8 sub-blocks cleanly via __ldg.
  unsigned int valid_slot_mask = 0u;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int bi = tile_blk0 + i;
    const int si = (bi < max_4tok_blocks) ? __ldg(block_table + bi) : -1;
    if (si >= 0 && si < num_pool_slots) valid_slot_mask |= (1u << i);
  }
  return valid_slot_mask;
}

template <bool IS_NVFP4, bool FUSED_GATE>
__global__ __launch_bounds__(128, 2) void qwen4_paged_dense_prefill_d256_p4_cuda(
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
    int max_4tok_blocks,
    int num_pool_slots,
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
    ssd_cp16_zfill(&sK[ssd_swiz128(r, c8)], row_ptr + c8 * 8, ok);
    ssd_cp16_zfill(&sQ_hi[ssd_swiz128(r, c8)], row_ptr + (c8 + 16) * 8, ok);
  }
  ptx_cp_commit();
  ptx_cp_wait<0>();
  __syncthreads();

  unsigned int q_lo[8][4];
  const int q_ld_r = warp * 16 + (lane & 15);
  const int q_ld_c8_base = (lane >> 4) & 1;
#pragma unroll
  for (int kt = 0; kt < 8; ++kt) {
    ssd_ldmatrix4(
        q_lo[kt][0], q_lo[kt][1], q_lo[kt][2], q_lo[kt][3],
        &sK[ssd_swiz128(q_ld_r, q_ld_c8_base + kt * 2)]);
  }
  __syncthreads();

  unsigned int cur_valid_mask = 0u;
  if constexpr (IS_NVFP4) {
    cur_valid_mask = ssd_load_p4_tile_kv256_nvfp4(
        sK, k_pool, k_scales, block_table, 0, Hkv, hkv,
        max_4tok_blocks, num_pool_slots, 0, K_len, num_full_tiles <= 0, tid);
  } else {
    cur_valid_mask = ssd_load_p4_tile_kv256_bf16(
        sK, reinterpret_cast<const nv_bfloat16*>(k_pool), block_table, 0, Hkv, hkv,
        max_4tok_blocks, num_pool_slots, 0, K_len, num_full_tiles <= 0, tid);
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

  for (int tile = 0; tile < num_tiles; ++tile) {
)cuda"
R"cuda(
    const int k_start = tile * BC;
    const int tile_blk0 = tile * 8;

    if constexpr (!IS_NVFP4) ptx_cp_wait<0>();
    __syncthreads();

    if constexpr (IS_NVFP4) {
      (void)ssd_load_p4_tile_kv256_nvfp4(
          sV, v_pool, v_scales, block_table, tile_blk0, Hkv, hkv,
          max_4tok_blocks, num_pool_slots, k_start, K_len, tile >= num_full_tiles, tid);
    } else {
      (void)ssd_load_p4_tile_kv256_bf16(
          sV, reinterpret_cast<const nv_bfloat16*>(v_pool), block_table, tile_blk0, Hkv, hkv,
          max_4tok_blocks, num_pool_slots, k_start, K_len, tile >= num_full_tiles, tid);
    }

    float s_acc[4][4] = {};
#pragma unroll
    for (int kt = 0; kt < 8; ++kt) {
      const int c8 = k_ld_c8_base + kt * 2;
      unsigned int b0, b1, b2, b3;
      ssd_ldmatrix4(b0, b1, b2, b3, &sK[ssd_swiz256(k_ld_r0, c8)]);
      ssd_mma_m16n8k16_bf16(
          s_acc[0][0], s_acc[0][1], s_acc[0][2], s_acc[0][3],
          q_lo[kt][0], q_lo[kt][1], q_lo[kt][2], q_lo[kt][3],
          b0, b1, s_acc[0][0], s_acc[0][1], s_acc[0][2], s_acc[0][3]);
      ssd_mma_m16n8k16_bf16(
          s_acc[1][0], s_acc[1][1], s_acc[1][2], s_acc[1][3],
          q_lo[kt][0], q_lo[kt][1], q_lo[kt][2], q_lo[kt][3],
          b2, b3, s_acc[1][0], s_acc[1][1], s_acc[1][2], s_acc[1][3]);
      ssd_ldmatrix4(b0, b1, b2, b3, &sK[ssd_swiz256(k_ld_r0 + 16, c8)]);
      ssd_mma_m16n8k16_bf16(
          s_acc[2][0], s_acc[2][1], s_acc[2][2], s_acc[2][3],
          q_lo[kt][0], q_lo[kt][1], q_lo[kt][2], q_lo[kt][3],
          b0, b1, s_acc[2][0], s_acc[2][1], s_acc[2][2], s_acc[2][3]);
      ssd_mma_m16n8k16_bf16(
          s_acc[3][0], s_acc[3][1], s_acc[3][2], s_acc[3][3],
          q_lo[kt][0], q_lo[kt][1], q_lo[kt][2], q_lo[kt][3],
          b2, b3, s_acc[3][0], s_acc[3][1], s_acc[3][2], s_acc[3][3]);
    }
#pragma unroll
    for (int kt = 0; kt < 8; ++kt) {
      unsigned int a0, a1, a2, a3;
      ssd_ldmatrix4(
          a0, a1, a2, a3, &sQ_hi[ssd_swiz128(q_ld_r, q_ld_c8_base + kt * 2)]);
      const int c8 = k_ld_c8_base + 16 + kt * 2;
      unsigned int b0, b1, b2, b3;
      ssd_ldmatrix4(b0, b1, b2, b3, &sK[ssd_swiz256(k_ld_r0, c8)]);
      ssd_mma_m16n8k16_bf16(
          s_acc[0][0], s_acc[0][1], s_acc[0][2], s_acc[0][3],
          a0, a1, a2, a3, b0, b1,
          s_acc[0][0], s_acc[0][1], s_acc[0][2], s_acc[0][3]);
      ssd_mma_m16n8k16_bf16(
          s_acc[1][0], s_acc[1][1], s_acc[1][2], s_acc[1][3],
          a0, a1, a2, a3, b2, b3,
          s_acc[1][0], s_acc[1][1], s_acc[1][2], s_acc[1][3]);
      ssd_ldmatrix4(b0, b1, b2, b3, &sK[ssd_swiz256(k_ld_r0 + 16, c8)]);
      ssd_mma_m16n8k16_bf16(
          s_acc[2][0], s_acc[2][1], s_acc[2][2], s_acc[2][3],
          a0, a1, a2, a3, b0, b1,
          s_acc[2][0], s_acc[2][1], s_acc[2][2], s_acc[2][3]);
      ssd_mma_m16n8k16_bf16(
          s_acc[3][0], s_acc[3][1], s_acc[3][2], s_acc[3][3],
          a0, a1, a2, a3, b2, b3,
          s_acc[3][0], s_acc[3][1], s_acc[3][2], s_acc[3][3]);
    }

    float local_max0 = -1e30f;
    float local_max1 = -1e30f;
    if (tile < num_full_tiles && cur_valid_mask == 0xffu) {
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
        const int col0 = nt * 8 + 2 * tid_in_grp;
        const bool slot_ok = ((cur_valid_mask >> (col0 >> 2)) & 1u) != 0u;
        const int c0 = k_start + col0;
        const int c1 = c0 + 1;
        s_acc[nt][0] = (slot_ok && c0 <= clim0) ? (s_acc[nt][0] * scale_log2) : -1e30f;
        s_acc[nt][1] = (slot_ok && c1 <= clim0) ? (s_acc[nt][1] * scale_log2) : -1e30f;
        s_acc[nt][2] = (slot_ok && c0 <= clim1) ? (s_acc[nt][2] * scale_log2) : -1e30f;
        s_acc[nt][3] = (slot_ok && c1 <= clim1) ? (s_acc[nt][3] * scale_log2) : -1e30f;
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
    const float alpha0 = (m_row0 > -1e20f) ? ssd_exp2f(m_row0 - new_m0) : 0.0f;
    const float alpha1 = (m_row1 > -1e20f) ? ssd_exp2f(m_row1 - new_m1) : 0.0f;

    float local_sum0 = 0.0f;
    float local_sum1 = 0.0f;
    unsigned int p_frag[2][4];
#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      const int nt0 = ks * 2;
      const int nt1 = ks * 2 + 1;
      const float p00 = ssd_exp2f(s_acc[nt0][0] - safe_m0);
      const float p01 = ssd_exp2f(s_acc[nt0][1] - safe_m0);
      const float p10 = ssd_exp2f(s_acc[nt0][2] - safe_m1);
      const float p11 = ssd_exp2f(s_acc[nt0][3] - safe_m1);
      const float p02 = ssd_exp2f(s_acc[nt1][0] - safe_m0);
      const float p03 = ssd_exp2f(s_acc[nt1][1] - safe_m0);
      const float p12 = ssd_exp2f(s_acc[nt1][2] - safe_m1);
      const float p13 = ssd_exp2f(s_acc[nt1][3] - safe_m1);
      local_sum0 += (p00 + p01) + (p02 + p03);
      local_sum1 += (p10 + p11) + (p12 + p13);
      p_frag[ks][0] = ssd_pack_bf16x2(p00, p01);
      p_frag[ks][1] = ssd_pack_bf16x2(p10, p11);
      p_frag[ks][2] = ssd_pack_bf16x2(p02, p03);
      p_frag[ks][3] = ssd_pack_bf16x2(p12, p13);
    }
    local_sum0 += __shfl_xor_sync(0xffffffffu, local_sum0, 1);
    local_sum0 += __shfl_xor_sync(0xffffffffu, local_sum0, 2);
    local_sum1 += __shfl_xor_sync(0xffffffffu, local_sum1, 1);
    local_sum1 += __shfl_xor_sync(0xffffffffu, local_sum1, 2);

#pragma unroll
    for (int t = 0; t < 32; ++t) {
      accO[t][0] *= alpha0;
      accO[t][1] *= alpha0;
      accO[t][2] *= alpha1;
      accO[t][3] *= alpha1;
    }
    l_row0 = l_row0 * alpha0 + local_sum0;
    l_row1 = l_row1 * alpha1 + local_sum1;
    m_row0 = new_m0;
    m_row1 = new_m1;

    if constexpr (!IS_NVFP4) ptx_cp_wait<0>();
    __syncthreads();

    if (tile + 1 < num_tiles) {
      const int next_blk0 = (tile + 1) * 8;
      const int next_k_start = (tile + 1) * BC;
      const bool next_checked = (tile + 1 >= num_full_tiles);
      if constexpr (IS_NVFP4) {
        cur_valid_mask = ssd_load_p4_tile_kv256_nvfp4(
            sK, k_pool, k_scales, block_table, next_blk0, Hkv, hkv,
            max_4tok_blocks, num_pool_slots, next_k_start, K_len, next_checked, tid);
      } else {
        cur_valid_mask = ssd_load_p4_tile_kv256_bf16(
            sK, reinterpret_cast<const nv_bfloat16*>(k_pool), block_table, next_blk0, Hkv, hkv,
            max_4tok_blocks, num_pool_slots, next_k_start, K_len, next_checked, tid);
      }
    }

#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      const int vr = ks * 16 + v_ld_r0;
#pragma unroll
      for (int dt = 0; dt < 16; ++dt) {
        const int c8 = v_ld_c8_base + dt * 2;
        unsigned int b0, b1, b2, b3;
        ssd_ldmatrix4_trans(b0, b1, b2, b3, &sV[ssd_swiz256(vr, c8)]);
        const int t0 = dt * 2;
        const int t1 = dt * 2 + 1;
        ssd_mma_m16n8k16_bf16(
            accO[t0][0], accO[t0][1], accO[t0][2], accO[t0][3],
            p_frag[ks][0], p_frag[ks][1], p_frag[ks][2], p_frag[ks][3],
            b0, b1, accO[t0][0], accO[t0][1], accO[t0][2], accO[t0][3]);
        ssd_mma_m16n8k16_bf16(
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
            ssd_gate_pack_bf16x2(accO[t][0] * inv0, accO[t][1] * inv0, g0 + col);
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
            ssd_gate_pack_bf16x2(accO[t][2] * inv1, accO[t][3] * inv1, g1 + col);
      }
    }
  } else {
    nv_bfloat16* O_base = O + (long long)hq * q_head_stride;
    if (row0_abs < Q_len) {
      nv_bfloat16* dst0 = O_base + (long long)row0_abs * D;
#pragma unroll
      for (int t = 0; t < 32; ++t) {
        *reinterpret_cast<unsigned int*>(&dst0[t * 8 + 2 * tid_in_grp]) =
            ssd_pack_bf16x2(accO[t][0] * inv0, accO[t][1] * inv0);
      }
    }
    if (row1_abs < Q_len) {
      nv_bfloat16* dst1 = O_base + (long long)row1_abs * D;
#pragma unroll
      for (int t = 0; t < 32; ++t) {
        *reinterpret_cast<unsigned int*>(&dst1[t * 8 + 2 * tid_in_grp]) =
            ssd_pack_bf16x2(accO[t][2] * inv1, accO[t][3] * inv1);
      }
    }
  }
}
)cuda"
R"cuda(
// ============================================================================
// 4. 4-Token (PAGE_SIZE = 4) Sparse Prefill Suite
//    - qwen4_ssd_kv_premerge_bq_cuda<BQ, MAX_TILES>
//    - qwen4_ssd_kv_sdpa_prefill_qtiled_p4_cuda<GQA, BQ, IS_NVFP4, FUSED_GATE>
//    - qwen4_ssd_kv_sdpa_prefill_indep4w_p4_cuda<BQ, MAX_GQA, IS_NVFP4, FUSED_GATE>
// ============================================================================

template <int BQ, int MAX_TILES>
__global__ __launch_bounds__(256, 4) void qwen4_ssd_kv_premerge_bq_cuda(
    const int* __restrict__ block_ids,
    const int* __restrict__ num_selected,
    int* __restrict__ tile_blks,
    unsigned int* __restrict__ tile_cmask,
    int* __restrict__ tile_counts,
    int Q_len,
    int blk_stride,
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
    const int ns = (tid < valid_bq) ? num_selected[q_base + tid] : 0;
    s_ns[tid] = min(max(ns, 0), 512);
  }
  __syncthreads();

#pragma unroll
  for (int r = 0; r < BQ; ++r) {
    const int ns_r = s_ns[r];
    if (ns_r > 0) {
      const int* src = block_ids + (size_t)(q_base + r) * blk_stride;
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
            if (ssd_bsearch_exists(s_lists[o], s_ns[o], blk)) {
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
              if (ssd_bsearch_exists(s_lists[o], s_ns[o], blk)) {
                mask |= (1u << o);
              }
            }
          }
        }
      }
      unsigned int tot = 0u;
      const unsigned int off =
          ssd_block_excl_scan_256(is_canon ? 1u : 0u, s_warp, tid, tot);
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

template <int GQA, int BQ, bool IS_NVFP4, bool FUSED_GATE>
)cuda"
R"cuda(
__global__ __launch_bounds__(128, 2) void qwen4_ssd_kv_sdpa_prefill_qtiled_p4_cuda(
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
    int max_4tok_blocks,
    int num_pool_slots,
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
  nv_bfloat16* sQ_hi = reinterpret_cast<nv_bfloat16*>(dyn_smem);
  nv_bfloat16* sK = sQ_hi + BR * 128;
  nv_bfloat16* sV = sK + BN * D;
  __shared__ int s_slot[2][8];
  __shared__ unsigned int s_cm[2][BQ + 1];
  __shared__ unsigned int s_tail_valid;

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
    ssd_cp16_zfill(&sK[ssd_swiz128(r, c8)], row_ptr + c8 * 8, ok);
    ssd_cp16_zfill(&sQ_hi[ssd_swiz128(r, c8)], row_ptr + (c8 + 16) * 8, ok);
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
    ssd_ldmatrix4(
        q_lo[kt][0], q_lo[kt][1], q_lo[kt][2], q_lo[kt][3],
        &sK[ssd_swiz128(q_ld_r, q_ld_c8_base + kt * 2)]);
  }
  __syncthreads();

  const int* my_blks = tile_blks + (size_t)q_tile * max_tiles * 8;
  const unsigned int* my_cms = tile_cmask + (size_t)q_tile * max_tiles * BQ;

  auto fill_tile_meta = [&](int tile_idx, int buf) {
    if (tid < 8) {
      const int blk = my_blks[tile_idx * 8 + tid];
      int slot = -1;
      if (blk >= 0 && blk < max_4tok_blocks) {
        const int phys = __ldg(block_table + blk);
        if (phys >= 0 && phys < num_pool_slots) {
          slot = phys;
        }
      }
      s_slot[buf][tid] = slot;
    }
    if (tid < BQ) {
      s_cm[buf][tid] = my_cms[tile_idx * BQ + tid];
    }
  };

  auto load_kv_p4 = [&](nv_bfloat16* dst, const void* pool_base,
                        const unsigned char* scales_base, int buf) {
    if constexpr (IS_NVFP4) {
      const int s = tid >> 4;
      const int g = tid & 15;
      const int slot = s_slot[buf][s];
      const bool ok = (slot >= 0);
      const long long base_row = ok ? (((long long)slot * Hkv + hkv) * 4LL) : 0LL;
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
        *reinterpret_cast<uint4*>(&dst[ssd_swiz256(row, g * 2)]) = lo;
        *reinterpret_cast<uint4*>(&dst[ssd_swiz256(row, g * 2 + 1)]) = hi;
      }
    } else {
      const nv_bfloat16* p_bf16 = reinterpret_cast<const nv_bfloat16*>(pool_base);
      const int r_in_blk = tid >> 5;
      const int c8 = tid & 31;
#pragma unroll
      for (int s = 0; s < 8; ++s) {
        const int slot = s_slot[buf][s];
        const bool ok = (slot >= 0);
        const nv_bfloat16* gp = ok
            ? (p_bf16 + (((long long)slot * Hkv + hkv) * 4 + r_in_blk) * D + c8 * 8)
            : p_bf16;
        ssd_cp16_zfill(&dst[ssd_swiz256(s * 4 + r_in_blk, c8)], gp, ok);
      }
      ptx_cp_commit();
    }
  };

  if (num_blk_tiles > 0) {
    fill_tile_meta(0, 0);
    __syncthreads();
    load_kv_p4(sK, k_pool, k_scales, 0);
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

  for (int tile = 0; tile < num_blk_tiles; ++tile) {
)cuda"
R"cuda(
    const int cur = tile & 1;
    const int nxt = cur ^ 1;
    const bool is_last = (tile + 1 == num_blk_tiles);
    if constexpr (!IS_NVFP4) ptx_cp_wait<0>();
    __syncthreads();

    load_kv_p4(sV, v_pool, v_scales, cur);
    if (!is_last) {
      fill_tile_meta(tile + 1, nxt);
    }

    // Mask out any cold/unmapped 4-token sub-blocks (slot < 0) cleanly!
    unsigned int valid_cols = 0u;
#pragma unroll
    for (int s = 0; s < 8; ++s) {
      if (s_slot[cur][s] >= 0) valid_cols |= (0xfu << (s * 4));
    }
    const unsigned int cm0 = s_cm[cur][ql0] & valid_cols;
    const unsigned int cm1 = s_cm[cur][ql1] & valid_cols;
    const bool warp_active = (__any_sync(0xffffffffu, (cm0 | cm1) != 0u) != 0);

    unsigned int p_frag[2][4];
    if (warp_active) {
      float s_acc[4][4] = {};
#pragma unroll
      for (int kt = 0; kt < 8; ++kt) {
        const int c8 = k_ld_c8_base + kt * 2;
        unsigned int b0, b1, b2, b3;
        ssd_ldmatrix4(b0, b1, b2, b3, &sK[ssd_swiz256(k_ld_r0, c8)]);
        ssd_mma_m16n8k16_bf16(
            s_acc[0][0], s_acc[0][1], s_acc[0][2], s_acc[0][3],
            q_lo[kt][0], q_lo[kt][1], q_lo[kt][2], q_lo[kt][3],
            b0, b1, s_acc[0][0], s_acc[0][1], s_acc[0][2], s_acc[0][3]);
        ssd_mma_m16n8k16_bf16(
            s_acc[1][0], s_acc[1][1], s_acc[1][2], s_acc[1][3],
            q_lo[kt][0], q_lo[kt][1], q_lo[kt][2], q_lo[kt][3],
            b2, b3, s_acc[1][0], s_acc[1][1], s_acc[1][2], s_acc[1][3]);
        ssd_ldmatrix4(b0, b1, b2, b3, &sK[ssd_swiz256(k_ld_r0 + 16, c8)]);
        ssd_mma_m16n8k16_bf16(
            s_acc[2][0], s_acc[2][1], s_acc[2][2], s_acc[2][3],
            q_lo[kt][0], q_lo[kt][1], q_lo[kt][2], q_lo[kt][3],
            b0, b1, s_acc[2][0], s_acc[2][1], s_acc[2][2], s_acc[2][3]);
        ssd_mma_m16n8k16_bf16(
            s_acc[3][0], s_acc[3][1], s_acc[3][2], s_acc[3][3],
            q_lo[kt][0], q_lo[kt][1], q_lo[kt][2], q_lo[kt][3],
            b2, b3, s_acc[3][0], s_acc[3][1], s_acc[3][2], s_acc[3][3]);
      }
#pragma unroll
      for (int kt = 0; kt < 8; ++kt) {
        unsigned int a0, a1, a2, a3;
        ssd_ldmatrix4(
            a0, a1, a2, a3, &sQ_hi[ssd_swiz128(q_ld_r, q_ld_c8_base + kt * 2)]);
        const int c8 = k_ld_c8_base + 16 + kt * 2;
        unsigned int b0, b1, b2, b3;
        ssd_ldmatrix4(b0, b1, b2, b3, &sK[ssd_swiz256(k_ld_r0, c8)]);
        ssd_mma_m16n8k16_bf16(
            s_acc[0][0], s_acc[0][1], s_acc[0][2], s_acc[0][3],
            a0, a1, a2, a3, b0, b1,
            s_acc[0][0], s_acc[0][1], s_acc[0][2], s_acc[0][3]);
        ssd_mma_m16n8k16_bf16(
            s_acc[1][0], s_acc[1][1], s_acc[1][2], s_acc[1][3],
            a0, a1, a2, a3, b2, b3,
            s_acc[1][0], s_acc[1][1], s_acc[1][2], s_acc[1][3]);
        ssd_ldmatrix4(b0, b1, b2, b3, &sK[ssd_swiz256(k_ld_r0 + 16, c8)]);
        ssd_mma_m16n8k16_bf16(
            s_acc[2][0], s_acc[2][1], s_acc[2][2], s_acc[2][3],
            a0, a1, a2, a3, b0, b1,
            s_acc[2][0], s_acc[2][1], s_acc[2][2], s_acc[2][3]);
        ssd_mma_m16n8k16_bf16(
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
      const float alpha0 = (m_row0 > -1e20f) ? ssd_exp2f(m_row0 - new_m0) : 0.0f;
      const float alpha1 = (m_row1 > -1e20f) ? ssd_exp2f(m_row1 - new_m1) : 0.0f;

      float local_sum0 = 0.0f, local_sum1 = 0.0f;
#pragma unroll
      for (int ks = 0; ks < 2; ++ks) {
        const int nt0 = ks * 2, nt1 = ks * 2 + 1;
        const float p00 = ssd_exp2f(s_acc[nt0][0] - safe_m0);
        const float p01 = ssd_exp2f(s_acc[nt0][1] - safe_m0);
        const float p10 = ssd_exp2f(s_acc[nt0][2] - safe_m1);
        const float p11 = ssd_exp2f(s_acc[nt0][3] - safe_m1);
        const float p02 = ssd_exp2f(s_acc[nt1][0] - safe_m0);
        const float p03 = ssd_exp2f(s_acc[nt1][1] - safe_m0);
        const float p12 = ssd_exp2f(s_acc[nt1][2] - safe_m1);
        const float p13 = ssd_exp2f(s_acc[nt1][3] - safe_m1);
        local_sum0 += (p00 + p01) + (p02 + p03);
        local_sum1 += (p10 + p11) + (p12 + p13);
        p_frag[ks][0] = ssd_pack_bf16x2(p00, p01);
        p_frag[ks][1] = ssd_pack_bf16x2(p10, p11);
        p_frag[ks][2] = ssd_pack_bf16x2(p02, p03);
        p_frag[ks][3] = ssd_pack_bf16x2(p12, p13);
      }
      local_sum0 += __shfl_xor_sync(0xffffffffu, local_sum0, 1);
      local_sum0 += __shfl_xor_sync(0xffffffffu, local_sum0, 2);
      local_sum1 += __shfl_xor_sync(0xffffffffu, local_sum1, 1);
      local_sum1 += __shfl_xor_sync(0xffffffffu, local_sum1, 2);

#pragma unroll
      for (int t = 0; t < 32; ++t) {
        accO[t][0] *= alpha0;
        accO[t][1] *= alpha0;
        accO[t][2] *= alpha1;
        accO[t][3] *= alpha1;
      }
      l_row0 = l_row0 * alpha0 + local_sum0;
      l_row1 = l_row1 * alpha1 + local_sum1;
      m_row0 = new_m0;
      m_row1 = new_m1;
    }

    if constexpr (!IS_NVFP4) ptx_cp_wait<0>();
    __syncthreads();
    if (!is_last) {
      load_kv_p4(sK, k_pool, k_scales, nxt);
    }

    if (warp_active) {
#pragma unroll
      for (int ks = 0; ks < 2; ++ks) {
        const int vr = ks * 16 + v_ld_r0;
#pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
          const int c8 = v_ld_c8_base + dt * 2;
          unsigned int b0, b1, b2, b3;
          ssd_ldmatrix4_trans(b0, b1, b2, b3, &sV[ssd_swiz256(vr, c8)]);
          const int t0 = dt * 2, t1 = dt * 2 + 1;
          ssd_mma_m16n8k16_bf16(
              accO[t0][0], accO[t0][1], accO[t0][2], accO[t0][3],
              p_frag[ks][0], p_frag[ks][1], p_frag[ks][2], p_frag[ks][3],
              b0, b1, accO[t0][0], accO[t0][1], accO[t0][2], accO[t0][3]);
          ssd_mma_m16n8k16_bf16(
              accO[t1][0], accO[t1][1], accO[t1][2], accO[t1][3],
              p_frag[ks][0], p_frag[ks][1], p_frag[ks][2], p_frag[ks][3],
              b2, b3, accO[t1][0], accO[t1][1], accO[t1][2], accO[t1][3]);
        }
      }
    }
  }

  // Final causal incomplete tail (4-token slots via bt[kp >> 2], kp & 3)
)cuda"
R"cuda(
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
      if (warp == 0) {
        const int kp = t0 + lane;
        const int b = kp >> 2;
        bool ok = (lane < 16) && (kp < max_end) && (b < max_4tok_blocks);
        int slot = ok ? __ldg(block_table + b) : -1;
        ok = ok && (slot >= 0) && (slot < num_pool_slots);
        const unsigned int tmask = __ballot_sync(0xffffffffu, ok);
        if (lane == 0) s_tail_valid = tmask;
      }
      if constexpr (IS_NVFP4) {
        const uint2* kp_u2 = reinterpret_cast<const uint2*>(k_pool);
        const uint2* vp_u2 = reinterpret_cast<const uint2*>(v_pool);
        const int r0 = tid >> 4;
        const int g = tid & 15;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
          const int r = r0 + i * 8;
          const int kp = t0 + r;
          const int b = kp >> 2;
          bool ok = (kp < max_end) && (b < max_4tok_blocks);
          int slot = ok ? __ldg(block_table + b) : -1;
          ok = ok && (slot >= 0) && (slot < num_pool_slots);
          uint4 klo = make_uint4(0u, 0u, 0u, 0u), khi = make_uint4(0u, 0u, 0u, 0u);
          uint4 vlo = make_uint4(0u, 0u, 0u, 0u), vhi = make_uint4(0u, 0u, 0u, 0u);
          if (ok) {
            const long long g_off =
                (((long long)slot * Hkv + hkv) * 4LL + (kp & 3)) * 16LL + g;
            kv_dequant_group16_nvfp4_to_bf16_u4x2(
                __ldg(kp_u2 + g_off), __ldg(k_scales + g_off), klo, khi);
            kv_dequant_group16_nvfp4_to_bf16_u4x2(
                __ldg(vp_u2 + g_off), __ldg(v_scales + g_off), vlo, vhi);
          }
          *reinterpret_cast<uint4*>(&sK[ssd_swiz256(r, g * 2)]) = klo;
          *reinterpret_cast<uint4*>(&sK[ssd_swiz256(r, g * 2 + 1)]) = khi;
          *reinterpret_cast<uint4*>(&sV[ssd_swiz256(r, g * 2)]) = vlo;
          *reinterpret_cast<uint4*>(&sV[ssd_swiz256(r, g * 2 + 1)]) = vhi;
        }
        __syncthreads();
      } else {
        const nv_bfloat16* kp_bf16 = reinterpret_cast<const nv_bfloat16*>(k_pool);
        const nv_bfloat16* vp_bf16 = reinterpret_cast<const nv_bfloat16*>(v_pool);
        for (int idx = tid; idx < 512; idx += 128) {
          const int r = idx >> 5;
          const int c8 = idx & 31;
          const int kp = t0 + r;
          const int b = kp >> 2;
          bool ok = (kp < max_end) && (b < max_4tok_blocks);
          int slot = ok ? __ldg(block_table + b) : -1;
          ok = ok && (slot >= 0) && (slot < num_pool_slots);
          const long long off_el = ok
              ? ((((long long)slot * Hkv + hkv) * 4 + (kp & 3)) * D + c8 * 8)
              : 0;
          ssd_cp16_zfill(&sK[ssd_swiz256(r, c8)], ok ? (kp_bf16 + off_el) : kp_bf16, ok);
          ssd_cp16_zfill(&sV[ssd_swiz256(r, c8)], ok ? (vp_bf16 + off_el) : vp_bf16, ok);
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
        ssd_ldmatrix4(b0, b1, b2, b3, &sK[ssd_swiz256(k_ld_r0, c8)]);
        ssd_mma_m16n8k16_bf16(
            s00, s01, s02, s03, q_lo[kt][0], q_lo[kt][1], q_lo[kt][2], q_lo[kt][3],
            b0, b1, s00, s01, s02, s03);
        ssd_mma_m16n8k16_bf16(
            s10, s11, s12, s13, q_lo[kt][0], q_lo[kt][1], q_lo[kt][2], q_lo[kt][3],
            b2, b3, s10, s11, s12, s13);
      }
#pragma unroll
      for (int kt = 0; kt < 8; ++kt) {
        unsigned int a0, a1, a2, a3;
        ssd_ldmatrix4(
            a0, a1, a2, a3, &sQ_hi[ssd_swiz128(q_ld_r, q_ld_c8_base + kt * 2)]);
        const int c8 = k_ld_c8_base + 16 + kt * 2;
        unsigned int b0, b1, b2, b3;
        ssd_ldmatrix4(b0, b1, b2, b3, &sK[ssd_swiz256(k_ld_r0, c8)]);
        ssd_mma_m16n8k16_bf16(s00, s01, s02, s03, a0, a1, a2, a3, b0, b1, s00, s01, s02, s03);
        ssd_mma_m16n8k16_bf16(s10, s11, s12, s13, a0, a1, a2, a3, b2, b3, s10, s11, s12, s13);
      }
      const unsigned int tv = s_tail_valid;
      const int c0 = 2 * tid_in_grp;
      const int c2 = 8 + 2 * tid_in_grp;
      const int k0 = t0 + c0;
      const int k2 = t0 + c2;
      const bool tv0 = ((tv >> c0) & 1u) != 0u;
      const bool tv1 = ((tv >> (c0 + 1)) & 1u) != 0u;
      const bool tv2 = ((tv >> c2) & 1u) != 0u;
      const bool tv3 = ((tv >> (c2 + 1)) & 1u) != 0u;
      s00 = (tv0 && k0 >= ts0 && k0 < qe0) ? (s00 * scale_log2) : -1e30f;
      s01 = (tv1 && k0 + 1 >= ts0 && k0 + 1 < qe0) ? (s01 * scale_log2) : -1e30f;
      s02 = (tv0 && k0 >= ts1 && k0 < qe1) ? (s02 * scale_log2) : -1e30f;
      s03 = (tv1 && k0 + 1 >= ts1 && k0 + 1 < qe1) ? (s03 * scale_log2) : -1e30f;
      s10 = (tv2 && k2 >= ts0 && k2 < qe0) ? (s10 * scale_log2) : -1e30f;
      s11 = (tv3 && k2 + 1 >= ts0 && k2 + 1 < qe0) ? (s11 * scale_log2) : -1e30f;
      s12 = (tv2 && k2 >= ts1 && k2 < qe1) ? (s12 * scale_log2) : -1e30f;
      s13 = (tv3 && k2 + 1 >= ts1 && k2 + 1 < qe1) ? (s13 * scale_log2) : -1e30f;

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
      const float alpha0 = (m_row0 > -1e20f) ? ssd_exp2f(m_row0 - new_m0) : 0.0f;
      const float alpha1 = (m_row1 > -1e20f) ? ssd_exp2f(m_row1 - new_m1) : 0.0f;

      const float p00 = ssd_exp2f(s00 - safe_m0), p01 = ssd_exp2f(s01 - safe_m0);
      const float p10 = ssd_exp2f(s02 - safe_m1), p11 = ssd_exp2f(s03 - safe_m1);
      const float p02 = ssd_exp2f(s10 - safe_m0), p03 = ssd_exp2f(s11 - safe_m0);
      const float p12 = ssd_exp2f(s12 - safe_m1), p13 = ssd_exp2f(s13 - safe_m1);
      float local_sum0 = (p00 + p01) + (p02 + p03);
      float local_sum1 = (p10 + p11) + (p12 + p13);
      local_sum0 += __shfl_xor_sync(0xffffffffu, local_sum0, 1);
      local_sum0 += __shfl_xor_sync(0xffffffffu, local_sum0, 2);
      local_sum1 += __shfl_xor_sync(0xffffffffu, local_sum1, 1);
      local_sum1 += __shfl_xor_sync(0xffffffffu, local_sum1, 2);
      const unsigned int pf0 = ssd_pack_bf16x2(p00, p01);
      const unsigned int pf1 = ssd_pack_bf16x2(p10, p11);
      const unsigned int pf2 = ssd_pack_bf16x2(p02, p03);
      const unsigned int pf3 = ssd_pack_bf16x2(p12, p13);

#pragma unroll
      for (int t = 0; t < 32; ++t) {
        accO[t][0] *= alpha0;
        accO[t][1] *= alpha0;
        accO[t][2] *= alpha1;
        accO[t][3] *= alpha1;
      }
      l_row0 = l_row0 * alpha0 + local_sum0;
      l_row1 = l_row1 * alpha1 + local_sum1;
      m_row0 = new_m0;
      m_row1 = new_m1;

#pragma unroll
      for (int dt = 0; dt < 16; ++dt) {
        const int c8 = v_ld_c8_base + dt * 2;
        unsigned int b0, b1, b2, b3;
        ssd_ldmatrix4_trans(b0, b1, b2, b3, &sV[ssd_swiz256(v_ld_r0, c8)]);
        const int t0_o = dt * 2, t1_o = dt * 2 + 1;
        ssd_mma_m16n8k16_bf16(
            accO[t0_o][0], accO[t0_o][1], accO[t0_o][2], accO[t0_o][3],
            pf0, pf1, pf2, pf3, b0, b1,
            accO[t0_o][0], accO[t0_o][1], accO[t0_o][2], accO[t0_o][3]);
        ssd_mma_m16n8k16_bf16(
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
            ssd_gate_pack_bf16x2(accO[t][0] * inv0, accO[t][1] * inv0, g0 + col);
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
            ssd_gate_pack_bf16x2(accO[t][2] * inv1, accO[t][3] * inv1, g1 + col);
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
            ssd_pack_bf16x2(accO[t][0] * inv0, accO[t][1] * inv0);
      }
    }
    if (ql1 < valid_bq) {
      const int gh1 = e_row1 - ql1 * GQA;
      nv_bfloat16* dst1 =
          O_hkv + (long long)gh1 * q_head_stride + (long long)(q_base + ql1) * D;
#pragma unroll
      for (int t = 0; t < 32; ++t) {
        *reinterpret_cast<unsigned int*>(&dst1[t * 8 + 2 * e_tig]) =
            ssd_pack_bf16x2(accO[t][2] * inv1, accO[t][3] * inv1);
      }
    }
  }
}
)cuda"
R"cuda(
template <int BQ, int MAX_GQA, bool IS_NVFP4, bool FUSED_GATE>
__global__ __launch_bounds__(128, 2) void qwen4_ssd_kv_sdpa_prefill_indep4w_p4_cuda(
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
    int blk_stride,
    int base_pos,
    int num_index_blocks,
    int max_4tok_blocks,
    int num_pool_slots,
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
    ssd_cp16_zfill(&my_sKV[ssd_swiz128(r, c8)], row_ptr + c8 * 8, ok);
    ssd_cp16_zfill(&my_sQhi[ssd_swiz128(r, c8)], row_ptr + (c8 + 16) * 8, ok);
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
    ssd_ldmatrix4(
        q_lo[kt][0], q_lo[kt][1], q_lo[kt][2], q_lo[kt][3],
        &my_sKV[ssd_swiz128(q_ld_r, q_ld_c8_base + kt * 2)]);
  }
  __syncwarp();

  const int num_sel = num_selected[q];
  const int num_blk_tiles = (num_sel + 3) >> 2;
  const int query_end = min(base_pos + q + 1, K_len);
  const int tail_start = min(query_end >> 2, num_index_blocks) << 2;
  const int comm_tail_len = max(0, query_end - tail_start);
  const int num_tail_tiles = (comm_tail_len + 15) >> 4;
  const int total_tiles = num_blk_tiles + num_tail_tiles;
  const int* blk_row = block_ids + (size_t)q * blk_stride;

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

  for (int tile = 0; tile < total_tiles; ++tile) {
    int my_slot = -1;
    int my_off = 0;
    if (lane < 16) {
      int kp = -1;
      if (tile < num_blk_tiles) {
        const int slot_idx = tile * 4 + (lane >> 2);
        if (slot_idx < num_sel) {
          const int blk = __ldg(blk_row + slot_idx);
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
        const int b = kp >> 2;
        if (b < max_4tok_blocks) {
          const int phys = __ldg(block_table + b);
          if (phys >= 0 && phys < num_pool_slots) {
            my_slot = phys;
            my_off = kp & 3;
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
        const int slot = __shfl_sync(0xffffffffu, my_slot, r);
        const int off = __shfl_sync(0xffffffffu, my_off, r);
        uint4 lo = make_uint4(0u, 0u, 0u, 0u);
        uint4 hi = make_uint4(0u, 0u, 0u, 0u);
        if (slot >= 0) {
          const long long g_off =
              (((long long)slot * Hkv + hkv) * 4LL + off) * 16LL + g;
          kv_dequant_group16_nvfp4_to_bf16_u4x2(
              __ldg(kp_u2 + g_off), __ldg(k_scales + g_off), lo, hi);
        }
        *reinterpret_cast<uint4*>(&my_sKV[ssd_swiz256(r, g * 2)]) = lo;
        *reinterpret_cast<uint4*>(&my_sKV[ssd_swiz256(r, g * 2 + 1)]) = hi;
      }
      __syncwarp();
    } else {
      const nv_bfloat16* kp_bf16 = reinterpret_cast<const nv_bfloat16*>(k_pool);
#pragma unroll
      for (int r = 0; r < 16; ++r) {
        const int slot = __shfl_sync(0xffffffffu, my_slot, r);
        const int off = __shfl_sync(0xffffffffu, my_off, r);
        const bool ok = (slot >= 0);
        const nv_bfloat16* gp = ok
            ? (kp_bf16 + (((long long)slot * Hkv + hkv) * 4 + off) * D + lane * 8)
            : kp_bf16;
        ssd_cp16_zfill(&my_sKV[ssd_swiz256(r, lane)], gp, ok);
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
      ssd_ldmatrix4(b0, b1, b2, b3, &my_sKV[ssd_swiz256(k_ld_r0, c8)]);
      ssd_mma_m16n8k16_bf16(
          s00, s01, s02, s03, q_lo[kt][0], q_lo[kt][1], q_lo[kt][2], q_lo[kt][3],
          b0, b1, s00, s01, s02, s03);
      ssd_mma_m16n8k16_bf16(
          s10, s11, s12, s13, q_lo[kt][0], q_lo[kt][1], q_lo[kt][2], q_lo[kt][3],
          b2, b3, s10, s11, s12, s13);
    }
#pragma unroll
    for (int kt = 0; kt < 8; ++kt) {
      unsigned int a0, a1, a2, a3;
      ssd_ldmatrix4(
          a0, a1, a2, a3, &my_sQhi[ssd_swiz128(q_ld_r, q_ld_c8_base + kt * 2)]);
      const int c8 = k_ld_c8_base + 16 + kt * 2;
      unsigned int b0, b1, b2, b3;
      ssd_ldmatrix4(b0, b1, b2, b3, &my_sKV[ssd_swiz256(k_ld_r0, c8)]);
      ssd_mma_m16n8k16_bf16(s00, s01, s02, s03, a0, a1, a2, a3, b0, b1, s00, s01, s02, s03);
      ssd_mma_m16n8k16_bf16(s10, s11, s12, s13, a0, a1, a2, a3, b2, b3, s10, s11, s12, s13);
    }
    __syncwarp();

    if constexpr (IS_NVFP4) {
      const int half = lane >> 4;
      const int g = lane & 15;
      const uint2* vp_u2 = reinterpret_cast<const uint2*>(v_pool);
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int r = i * 2 + half;
        const int slot = __shfl_sync(0xffffffffu, my_slot, r);
        const int off = __shfl_sync(0xffffffffu, my_off, r);
        uint4 lo = make_uint4(0u, 0u, 0u, 0u);
        uint4 hi = make_uint4(0u, 0u, 0u, 0u);
        if (slot >= 0) {
          const long long g_off =
              (((long long)slot * Hkv + hkv) * 4LL + off) * 16LL + g;
          kv_dequant_group16_nvfp4_to_bf16_u4x2(
              __ldg(vp_u2 + g_off), __ldg(v_scales + g_off), lo, hi);
        }
        *reinterpret_cast<uint4*>(&my_sKV[ssd_swiz256(r, g * 2)]) = lo;
        *reinterpret_cast<uint4*>(&my_sKV[ssd_swiz256(r, g * 2 + 1)]) = hi;
      }
    } else {
      const nv_bfloat16* vp_bf16 = reinterpret_cast<const nv_bfloat16*>(v_pool);
#pragma unroll
      for (int r = 0; r < 16; ++r) {
        const int slot = __shfl_sync(0xffffffffu, my_slot, r);
        const int off = __shfl_sync(0xffffffffu, my_off, r);
        const bool ok = (slot >= 0);
        const nv_bfloat16* gp = ok
            ? (vp_bf16 + (((long long)slot * Hkv + hkv) * 4 + off) * D + lane * 8)
            : vp_bf16;
        ssd_cp16_zfill(&my_sKV[ssd_swiz256(r, lane)], gp, ok);
      }
      ptx_cp_commit();
    }

    const unsigned int vmask = __ballot_sync(0xffffffffu, my_slot >= 0);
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
    const float alpha0 = (m_row0 > -1e20f) ? ssd_exp2f(m_row0 - new_m0) : 0.0f;
    const float alpha1 = (m_row1 > -1e20f) ? ssd_exp2f(m_row1 - new_m1) : 0.0f;

    const float p00 = ssd_exp2f(s00 - safe_m0), p01 = ssd_exp2f(s01 - safe_m0);
    const float p10 = ssd_exp2f(s02 - safe_m1), p11 = ssd_exp2f(s03 - safe_m1);
    const float p02 = ssd_exp2f(s10 - safe_m0), p03 = ssd_exp2f(s11 - safe_m0);
    const float p12 = ssd_exp2f(s12 - safe_m1), p13 = ssd_exp2f(s13 - safe_m1);
    float local_sum0 = (p00 + p01) + (p02 + p03);
    float local_sum1 = (p10 + p11) + (p12 + p13);
    local_sum0 += __shfl_xor_sync(0xffffffffu, local_sum0, 1);
    local_sum0 += __shfl_xor_sync(0xffffffffu, local_sum0, 2);
    local_sum1 += __shfl_xor_sync(0xffffffffu, local_sum1, 1);
    local_sum1 += __shfl_xor_sync(0xffffffffu, local_sum1, 2);
    const unsigned int pf0 = ssd_pack_bf16x2(p00, p01);
    const unsigned int pf1 = ssd_pack_bf16x2(p10, p11);
    const unsigned int pf2 = ssd_pack_bf16x2(p02, p03);
    const unsigned int pf3 = ssd_pack_bf16x2(p12, p13);

#pragma unroll
    for (int t = 0; t < 32; ++t) {
      accO[t][0] *= alpha0;
      accO[t][1] *= alpha0;
      accO[t][2] *= alpha1;
      accO[t][3] *= alpha1;
    }
    l_row0 = l_row0 * alpha0 + local_sum0;
    l_row1 = l_row1 * alpha1 + local_sum1;
    m_row0 = new_m0;
    m_row1 = new_m1;

    if constexpr (!IS_NVFP4) ptx_cp_wait<0>();
    __syncwarp();

#pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
      const int c8 = v_ld_c8_base + dt * 2;
      unsigned int b0, b1, b2, b3;
      ssd_ldmatrix4_trans(b0, b1, b2, b3, &my_sKV[ssd_swiz256(v_ld_r0, c8)]);
      const int t0 = dt * 2, t1 = dt * 2 + 1;
      ssd_mma_m16n8k16_bf16(
          accO[t0][0], accO[t0][1], accO[t0][2], accO[t0][3],
          pf0, pf1, pf2, pf3, b0, b1,
          accO[t0][0], accO[t0][1], accO[t0][2], accO[t0][3]);
      ssd_mma_m16n8k16_bf16(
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
            ssd_gate_pack_bf16x2(accO[t][0] * inv0, accO[t][1] * inv0, g0 + col);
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
            ssd_gate_pack_bf16x2(accO[t][2] * inv1, accO[t][3] * inv1, g1 + col);
      }
    }
  } else {
    nv_bfloat16* O_hkv = O + (long long)hkv * gqa * q_head_stride + (long long)q * D;
    if (gh0 < gqa) {
      nv_bfloat16* dst0 = O_hkv + (long long)gh0 * q_head_stride;
#pragma unroll
      for (int t = 0; t < 32; ++t) {
        *reinterpret_cast<unsigned int*>(&dst0[t * 8 + 2 * tid_in_grp]) =
            ssd_pack_bf16x2(accO[t][0] * inv0, accO[t][1] * inv0);
      }
    }
    if (gh1 < gqa) {
      nv_bfloat16* dst1 = O_hkv + (long long)gh1 * q_head_stride;
#pragma unroll
      for (int t = 0; t < 32; ++t) {
        *reinterpret_cast<unsigned int*>(&dst1[t * 8 + 2 * tid_in_grp]) =
            ssd_pack_bf16x2(accO[t][2] * inv1, accO[t][3] * inv1);
      }
    }
  }
}
)cuda"
R"cuda(
// ============================================================================
// 5. 4-Token (PAGE_SIZE = 4) Single-Lane Decode & Linear Verify Split-K SDPA
//    - qwen4_qsa_paged_batch_sdpa_p4_cuda<SPLIT_K, ALL_DENSE, IS_NVFP4>
//    - qwen4_ssd_kv_batch_reduce_cuda
// ============================================================================

template <bool IS_NVFP4>
__device__ __forceinline__ void ssd_load_paged_kv256_tile_p4(
    nv_bfloat16* dst, const void* pool_base, const unsigned char* scales_base,
    int Hkv, int hkv, const int* s_slot, const int* s_off, int tid) {
  if constexpr (IS_NVFP4) {
    const int r0 = tid >> 4;
    const int g = tid & 15;
    const uint2* p_u2 = reinterpret_cast<const uint2*>(pool_base);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int r = r0 + i * 8;
      const int slot = s_slot[r];
      uint4 lo = make_uint4(0u, 0u, 0u, 0u);
      uint4 hi = make_uint4(0u, 0u, 0u, 0u);
      if (slot >= 0) {
        const long long g_off =
            (((long long)slot * Hkv + hkv) * 4LL + s_off[r]) * 16LL + g;
        kv_dequant_group16_nvfp4_to_bf16_u4x2(
            __ldg(p_u2 + g_off), __ldg(scales_base + g_off), lo, hi);
      }
      *reinterpret_cast<uint4*>(&dst[ssd_swiz256(r, g * 2)]) = lo;
      *reinterpret_cast<uint4*>(&dst[ssd_swiz256(r, g * 2 + 1)]) = hi;
    }
  } else {
    const nv_bfloat16* p_bf16 = reinterpret_cast<const nv_bfloat16*>(pool_base);
#pragma unroll
    for (int idx = tid; idx < 1024; idx += 128) {
      const int r = idx >> 5;
      const int c8 = idx & 31;
      const int slot = s_slot[r];
      const bool ok = (slot >= 0);
      const nv_bfloat16* gp = ok
          ? (p_bf16 + (((long long)slot * Hkv + hkv) * 4 + s_off[r]) * 256 + c8 * 8)
          : p_bf16;
      ssd_cp16_zfill(&dst[ssd_swiz256(r, c8)], gp, ok);
    }
    ptx_cp_commit();
  }
}

template <bool SPLIT_K, bool ALL_DENSE, bool IS_NVFP4>
__global__ __launch_bounds__(128, 2) void qwen4_qsa_paged_batch_sdpa_p4_cuda(
    const nv_bfloat16* __restrict__ Q,
    const void* __restrict__ k_pool,
    const void* __restrict__ v_pool,
    const unsigned char* __restrict__ k_scales,
    const unsigned char* __restrict__ v_scales,
    const int* __restrict__ block_table,
    const int* __restrict__ query_ends,
    const int* __restrict__ block_ids,
    const int* __restrict__ num_selected,
    const int* __restrict__ row_is_dense,
    nv_bfloat16* __restrict__ out_or_po,
    float* __restrict__ partial_m,
    float* __restrict__ partial_l,
    int Hkv,
    int gqa,
    int T_tot,
    int num_index_blocks,
    int max_4tok_blocks,
    int num_pool_slots,
    int blk_stride,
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

  const int max_kv = max_4tok_blocks * 4;
  const int q_end = min(max(0, query_ends[q]), max_kv);
  const int is_dense = ALL_DENSE ? 1 : row_is_dense[q];

  int num_blk_tiles = 0;
  int num_sel = 0;
  int tail_start = 0;
  int comm_tail_len = 0;
  int total_tiles = 0;

  if (is_dense) {
    num_blk_tiles = (q_end + 31) >> 5;
    total_tiles = num_blk_tiles;
  } else {
    num_sel = num_selected[q];
    num_blk_tiles = (num_sel + 7) >> 3;
    const int comp = min(q_end >> 2, num_index_blocks);
    tail_start = comp << 2;
    comm_tail_len = max(0, q_end - tail_start);
    const int num_comm_tail_tiles = (comm_tail_len + 31) >> 5;
    total_tiles = num_blk_tiles + num_comm_tail_tiles;
  }

  const int tiles_per_split = (total_tiles + num_splits - 1) / num_splits;
  const int tile_start = split * tiles_per_split;
  const int tile_end = min(tile_start + tiles_per_split, total_tiles);
  const int* blk_row =
      (!ALL_DENSE && !is_dense) ? (block_ids + (size_t)q * blk_stride) : nullptr;

  // Static SMEM: 16384 + 16384 + 8192 + 512 = 41472 B (<= 48 KB -> 2 CTAs/SM)
  __shared__ __align__(128) nv_bfloat16 sK[BN * D];
  __shared__ __align__(128) nv_bfloat16 sV[BN * D];
  __shared__ __align__(16) float sS[4][16][32];
  __shared__ int s_slot[2][32];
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
      int slot = -1;
      int off = 0;
      if (is_dense) {
        const int cand = tile_idx * 32 + tid;
        if (cand < q_end) kp = cand;
      } else {
        if (tile_idx < num_blk_tiles) {
          const int slot_idx = tile_idx * 8 + (tid >> 2);
          if (slot_idx < num_sel) {
            const int blk = __ldg(blk_row + slot_idx);
            if (blk >= 0) {
              const int cand = blk * 4 + (tid & 3);
              if (cand < q_end) kp = cand;
            }
          }
        } else {
          const int t_off = (tile_idx - num_blk_tiles) * 32 + tid;
          if (t_off < comm_tail_len) kp = tail_start + t_off;
        }
      }
      if (kp >= 0) {
        const int b = kp >> 2;
        if (b < max_4tok_blocks) {
          const int phys = __ldg(block_table + b);
          if (phys >= 0 && phys < num_pool_slots) {
            slot = phys;
            off = kp & 3;
          }
        }
      }
      s_slot[buf][tid] = slot;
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
    ssd_load_paged_kv256_tile_p4<IS_NVFP4>(
        sK, k_pool, k_scales, Hkv, hkv, s_slot[tile_start & 1], s_off[tile_start & 1], tid);
  }

  for (int tile = tile_start; tile < tile_end; ++tile) {
)cuda"
R"cuda(
    const int cur = tile & 1;
    const int nxt = cur ^ 1;
    if constexpr (!IS_NVFP4) ptx_cp_wait<0>();
    __syncthreads();

    ssd_load_paged_kv256_tile_p4<IS_NVFP4>(
        sV, v_pool, v_scales, Hkv, hkv, s_slot[cur], s_off[cur], tid);
    if (tile + 1 < tile_end) {
      fill_kpos(tile + 1, nxt);
    }

    float s_acc[4][4] = {};
#pragma unroll
    for (int kt = 0; kt < 4; ++kt) {
      const int c8 = k_ld_c8_base + kt * 2;
      unsigned int b0, b1, b2, b3;
      ssd_ldmatrix4(b0, b1, b2, b3, &sK[ssd_swiz256(k_ld_r0, c8)]);
      ssd_mma_m16n8k16_bf16(
          s_acc[0][0], s_acc[0][1], s_acc[0][2], s_acc[0][3],
          q_reg[kt][0], q_reg[kt][1], q_reg[kt][2], q_reg[kt][3],
          b0, b1, s_acc[0][0], s_acc[0][1], s_acc[0][2], s_acc[0][3]);
      ssd_mma_m16n8k16_bf16(
          s_acc[1][0], s_acc[1][1], s_acc[1][2], s_acc[1][3],
          q_reg[kt][0], q_reg[kt][1], q_reg[kt][2], q_reg[kt][3],
          b2, b3, s_acc[1][0], s_acc[1][1], s_acc[1][2], s_acc[1][3]);
      ssd_ldmatrix4(b0, b1, b2, b3, &sK[ssd_swiz256(k_ld_r0 + 16, c8)]);
      ssd_mma_m16n8k16_bf16(
          s_acc[2][0], s_acc[2][1], s_acc[2][2], s_acc[2][3],
          q_reg[kt][0], q_reg[kt][1], q_reg[kt][2], q_reg[kt][3],
          b0, b1, s_acc[2][0], s_acc[2][1], s_acc[2][2], s_acc[2][3]);
      ssd_mma_m16n8k16_bf16(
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
      ssd_load_paged_kv256_tile_p4<IS_NVFP4>(
          sK, k_pool, k_scales, Hkv, hkv, s_slot[nxt], s_off[nxt], tid);
    }

    float local_max0 = -1e30f;
    float local_max1 = -1e30f;
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      const int c0 = nt * 8 + 2 * tid_in_grp;
      const int c1 = c0 + 1;
      const bool v0 = (s_slot[cur][c0] >= 0);
      const bool v1 = (s_slot[cur][c1] >= 0);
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
    const float alpha0 = (m_row0 > -1e20f) ? ssd_exp2f(m_row0 - new_m0) : 0.0f;
    const float alpha1 = (m_row1 > -1e20f) ? ssd_exp2f(m_row1 - new_m1) : 0.0f;

    float local_sum0 = 0.0f;
    float local_sum1 = 0.0f;
    unsigned int p_frag[2][4];
#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      const int nt0 = ks * 2;
      const int nt1 = ks * 2 + 1;
      const float p00 = (s_acc[nt0][0] > -1e20f) ? ssd_exp2f(s_acc[nt0][0] - new_m0) : 0.0f;
      const float p01 = (s_acc[nt0][1] > -1e20f) ? ssd_exp2f(s_acc[nt0][1] - new_m0) : 0.0f;
      const float p10 = (s_acc[nt0][2] > -1e20f) ? ssd_exp2f(s_acc[nt0][2] - new_m1) : 0.0f;
      const float p11 = (s_acc[nt0][3] > -1e20f) ? ssd_exp2f(s_acc[nt0][3] - new_m1) : 0.0f;
      const float p02 = (s_acc[nt1][0] > -1e20f) ? ssd_exp2f(s_acc[nt1][0] - new_m0) : 0.0f;
      const float p03 = (s_acc[nt1][1] > -1e20f) ? ssd_exp2f(s_acc[nt1][1] - new_m0) : 0.0f;
      const float p12 = (s_acc[nt1][2] > -1e20f) ? ssd_exp2f(s_acc[nt1][2] - new_m1) : 0.0f;
      const float p13 = (s_acc[nt1][3] > -1e20f) ? ssd_exp2f(s_acc[nt1][3] - new_m1) : 0.0f;
      local_sum0 += (p00 + p01) + (p02 + p03);
      local_sum1 += (p10 + p11) + (p12 + p13);
      p_frag[ks][0] = ssd_pack_bf16x2(p00, p01);
      p_frag[ks][1] = ssd_pack_bf16x2(p10, p11);
      p_frag[ks][2] = ssd_pack_bf16x2(p02, p03);
      p_frag[ks][3] = ssd_pack_bf16x2(p12, p13);
    }
    local_sum0 += __shfl_xor_sync(0xffffffffu, local_sum0, 1);
    local_sum0 += __shfl_xor_sync(0xffffffffu, local_sum0, 2);
    local_sum1 += __shfl_xor_sync(0xffffffffu, local_sum1, 1);
    local_sum1 += __shfl_xor_sync(0xffffffffu, local_sum1, 2);

#pragma unroll
    for (int t = 0; t < 8; ++t) {
      accO[t][0] *= alpha0;
      accO[t][1] *= alpha0;
      accO[t][2] *= alpha1;
      accO[t][3] *= alpha1;
    }
    l_row0 = l_row0 * alpha0 + local_sum0;
    l_row1 = l_row1 * alpha1 + local_sum1;
    m_row0 = new_m0;
    m_row1 = new_m1;

#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      const int vr = ks * 16 + v_ld_r0;
#pragma unroll
      for (int dt = 0; dt < 4; ++dt) {
        const int c8 = v_ld_c8_base + dt * 2;
        unsigned int b0, b1, b2, b3;
        ssd_ldmatrix4_trans(b0, b1, b2, b3, &sV[ssd_swiz256(vr, c8)]);
        const int nt0 = dt * 2;
        const int nt1 = dt * 2 + 1;
        ssd_mma_m16n8k16_bf16(
            accO[nt0][0], accO[nt0][1], accO[nt0][2], accO[nt0][3],
            p_frag[ks][0], p_frag[ks][1], p_frag[ks][2], p_frag[ks][3],
            b0, b1, accO[nt0][0], accO[nt0][1], accO[nt0][2], accO[nt0][3]);
        ssd_mma_m16n8k16_bf16(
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
            ssd_pack_bf16x2(accO[nt][0] * inv0, accO[nt][1] * inv0);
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
            ssd_pack_bf16x2(accO[nt][2] * inv1, accO[nt][3] * inv1);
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
            ssd_pack_bf16x2(accO[nt][0] * inv0, accO[nt][1] * inv0);
      }
    }
    if (row1 < gqa) {
      nv_bfloat16* dst1 = O_base + (long long)row1 * q_head_stride + warp * 64;
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) {
        *reinterpret_cast<unsigned int*>(dst1 + nt * 8 + 2 * tid_in_grp) =
            ssd_pack_bf16x2(accO[nt][2] * inv1, accO[nt][3] * inv1);
      }
    }
  }
}

__global__ __launch_bounds__(32, 8) void qwen4_ssd_kv_batch_reduce_cuda(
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
      const float w = ls * ssd_exp2f(partial_m[idx] - max_m);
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
