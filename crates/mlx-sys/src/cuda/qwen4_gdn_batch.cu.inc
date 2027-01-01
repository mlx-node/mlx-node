R"cuda(
#include <cuda_bf16.h>

// ============================================================================
// Qwen4 Batched Multi-Lane CUDA GDN Kernels
// Geometry: dynamic (Hk, Hv), Dk=128, Dv=128, W=(2*Hk + Hv)*128, Hv % Hk == 0
//   - Qwen4-35B-A3B:     Hk=16, Hv=32, W=8192,  z_dim=4096
//   - Qwen3.8-Flash-Next: Hk=16, Hv=48, W=10240, z_dim=6144
//   kc in 2..=8 (hist_len = kc - 1 in 1..=7), output_gate = sigmoid.
// Bit-accurate with single-lane CUDA GDN (gdn_prepare.cu.inc + gdn_fused_step.cu.inc):
//   - Conv1d F32 sum -> BF16 -> BF16 SiLU (precise_sigmoid_f32 -> BF16)
//   - Q/K L2 norm (sqrtf(sum_sq + 1e-6f)) + Q scale BF16(1/sqrt(128))
//   - g = expf(softplus(a + dt) * scale), beta = precise_sigmoid_f32(b)
//   - Recurrence: delta = (v - decay * kv) * beta; s = fmaf(k, delta, __fmul_rn(decay, s))
//   - Epilogue: RMSNorm(y, norm_w, eps) -> BF16 * precise_sigmoid_f32(z) -> BF16
// ============================================================================

__device__ __forceinline__ float gdn_b_warp_sum(float v) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    v += __shfl_xor_sync(0xffffffffu, v, offset);
  }
  return v;
}

__device__ __forceinline__ float gdn_b_sum8(float v) {
  v += __shfl_xor_sync(0xffffffffu, v, 4, 8);
  v += __shfl_xor_sync(0xffffffffu, v, 2, 8);
  v += __shfl_xor_sync(0xffffffffu, v, 1, 8);
  return v;
}

__device__ __forceinline__ float gdn_b_precise_sigmoid_f32(float x) {
  const float y = 1.0f / (1.0f + expf(fabsf(x)));
  return (x < 0.0f) ? y : (1.0f - y);
}

__device__ __forceinline__ nv_bfloat16 gdn_b_bf16_silu(nv_bfloat16 raw) {
  const float f = __bfloat162float(raw);
  const float sig = gdn_b_precise_sigmoid_f32(f);
  const nv_bfloat16 sig_bf = __float2bfloat16(sig);
  return __float2bfloat16(__bfloat162float(raw) * __bfloat162float(sig_bf));
}

__device__ __forceinline__ float4 gdn_b_widen_bf16x4(uint2 w) {
  const __nv_bfloat162 a = *reinterpret_cast<const __nv_bfloat162*>(&w.x);
  const __nv_bfloat162 b = *reinterpret_cast<const __nv_bfloat162*>(&w.y);
  return make_float4(
      __low2float(a), __high2float(a), __low2float(b), __high2float(b));
}

__device__ __forceinline__ float4 gdn_b_ldcs_f4(const float* ptr) {
  return __ldcs(reinterpret_cast<const float4*>(ptr));
}

__device__ __forceinline__ void gdn_b_stcs_f4(float* ptr, float4 val) {
  __stcs(reinterpret_cast<float4*>(ptr), val);
}

__device__ __forceinline__ void gdn_b_emit_rmsnorm_sigmoid_warp(
    const nv_bfloat16* y_row,
    const void* w_ptr,
    int w_is_f32,
    const nv_bfloat16* z_row,
    nv_bfloat16* out_row,
    float eps,
    int lane) {
  constexpr int D = 128;
  float values[4];
  float sq = 0.0f;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    values[i] = __bfloat162float(y_row[lane * 4 + i]);
    sq += values[i] * values[i];
  }
  const float denom =
      sqrtf(gdn_b_warp_sum(sq) * (1.0f / static_cast<float>(D)) + eps);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int d = lane * 4 + i;
    const float wf = w_is_f32
        ? reinterpret_cast<const float*>(w_ptr)[d]
        : __bfloat162float(reinterpret_cast<const nv_bfloat16*>(w_ptr)[d]);
    const nv_bfloat16 normed = __float2bfloat16((values[i] / denom) * wf);
    const float sig = gdn_b_precise_sigmoid_f32(__bfloat162float(z_row[d]));
    out_row[d] = __float2bfloat16(sig * __bfloat162float(normed));
  }
}

// ----------------------------------------------------------------------------
// Kernel 1: qwen4_gdn_batch_prepare_cuda<A_BF16, B_BF16, DEFERRED>
// Batched multi-lane depthwise conv1d + SiLU + Q/K L2 norm + g/beta gating.
// Maintains each lane's sliding conv ring in registers across all lane rows.
//   - DEFERRED=true:  advances conv_in by prev_keep[lane] rows from prev_qkv,
//                     writes settled conv_out, then prepares current wave rows.
//   - DEFERRED=false: prepares current wave rows and writes post-wave conv_out.
// Grid:  dim3(20, num_lanes, 1) (20 * 4 = 80 warps/lane = 16 Q + 16 K + 48 V)
// Block: dim3(32, 4, 1)
// ----------------------------------------------------------------------------
template <bool A_BF16, bool B_BF16, bool DEFERRED>
__global__ __launch_bounds__(128, 4) void qwen4_gdn_batch_prepare_cuda(
    const nv_bfloat16* __restrict__ qkv,
    const void* __restrict__ a_ptr,
    const void* __restrict__ b_ptr,
    const float* __restrict__ conv_w,
    const nv_bfloat16* __restrict__ conv_in,
    const float* __restrict__ scale,
    const float* __restrict__ dt,
    const nv_bfloat16* __restrict__ prev_qkv,
    const int* __restrict__ row_offsets,
    const int* __restrict__ prev_row_offsets,
    const int* __restrict__ prev_keep,
    nv_bfloat16* __restrict__ q_out,
    nv_bfloat16* __restrict__ k_out,
    nv_bfloat16* __restrict__ v_out,
    float* __restrict__ g_out,
    float* __restrict__ beta_out,
    nv_bfloat16* __restrict__ conv_out,
    int T_tot,
    int P_tot,
    int kc,
    int Hk,
    int Hv,
    int conv_map_packed,
    int shared_prev_offs) {
  constexpr int D = 128;
  const int num_vecs = 2 * Hk + Hv;
  const int W = num_vecs * D;

  const int lane_t = static_cast<int>(threadIdx.x);
  const int vec = static_cast<int>(blockIdx.x) * 4 + static_cast<int>(threadIdx.y);
  const int lane = static_cast<int>(blockIdx.y);
  if (vec >= num_vecs) return;

  const int hist_len = kc - 1;
  const int ch0 = vec * D + lane_t * 4;

  // Load conv weights once for all rows of this lane
  float cw[4][8];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int ch = ch0 + i;
    for (int tap = 0; tap < kc; ++tap) {
      cw[i][tap] = conv_w[(size_t)ch * kc + tap];
    }
  }

  // Load initial conv history ring [hist_len][4]
  const int conv_lane =
      (conv_map_packed >= 0) ? ((conv_map_packed >> (4 * lane)) & 0xF) : lane;
  nv_bfloat16 ring[7][4];
  for (int hr = 0; hr < hist_len; ++hr) {
    const uint2 packed = *reinterpret_cast<const uint2*>(
        conv_in + ((size_t)conv_lane * hist_len + hr) * W + ch0);
    *reinterpret_cast<uint2*>(ring[hr]) = packed;
  }

  // Phase 1 (DEFERRED): advance conv ring by prev_keep[lane] rows & emit conv_out
  if constexpr (DEFERRED) {
    const int p_start = max(0, min(prev_row_offsets[lane], P_tot));
    const int p_end = shared_prev_offs
        ? P_tot
        : max(p_start, min(prev_row_offsets[lane + 1], P_tot));
    const int pk = max(0, min(prev_keep[lane], p_end - p_start));
    nv_bfloat16 settled[7][4];
    for (int hr = 0; hr < hist_len; ++hr) {
      const int src_idx = pk + hr;
      if (src_idx < hist_len) {
        *reinterpret_cast<uint2*>(settled[hr]) =
            *reinterpret_cast<const uint2*>(ring[src_idx]);
      } else {
        const int prow = p_start + (src_idx - hist_len);
        *reinterpret_cast<uint2*>(settled[hr]) =
            *reinterpret_cast<const uint2*>(prev_qkv + (size_t)prow * W + ch0);
      }
      *reinterpret_cast<uint2*>(
          conv_out + ((size_t)lane * hist_len + hr) * W + ch0) =
          *reinterpret_cast<const uint2*>(settled[hr]);
    }
    for (int hr = 0; hr < hist_len; ++hr) {
      *reinterpret_cast<uint2*>(ring[hr]) =
          *reinterpret_cast<const uint2*>(settled[hr]);
    }
  }

  const int r_start = max(0, min(row_offsets[lane], T_tot));
  const int r_end = max(r_start, min(row_offsets[lane + 1], T_tot));
  const nv_bfloat16 q_scale_bf = __float2bfloat16(0.08838834764831845f);
  const float q_scale_f = __bfloat162float(q_scale_bf);

  for (int r = r_start; r < r_end; ++r) {
    nv_bfloat16 cur_x[4];
    *reinterpret_cast<uint2*>(cur_x) =
        *reinterpret_cast<const uint2*>(qkv + (size_t)r * W + ch0);

    float values[4];
    float squared = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      float total = 0.0f;
      for (int tap = 0; tap < hist_len; ++tap) {
        total += __bfloat162float(ring[tap][i]) * cw[i][tap];
      }
      total += __bfloat162float(cur_x[i]) * cw[i][hist_len];
      const nv_bfloat16 raw = __float2bfloat16(total);
      const nv_bfloat16 activated = gdn_b_bf16_silu(raw);
      const float vf = __bfloat162float(activated);
      values[i] = vf;
      squared += vf * vf;
    }

    // Slide ring by 1 token in registers
    for (int tap = 0; tap + 1 < hist_len; ++tap) {
      *reinterpret_cast<uint2*>(ring[tap]) =
          *reinterpret_cast<const uint2*>(ring[tap + 1]);
    }
    *reinterpret_cast<uint2*>(ring[hist_len - 1]) =
        *reinterpret_cast<const uint2*>(cur_x);

    if (vec < 2 * Hk) {
      const float sum_sq = gdn_b_warp_sum(squared);
      const float divisor = sqrtf(sum_sq + 1e-6f);
      const int head = (vec < Hk) ? vec : (vec - Hk);
      const size_t qk_base =
          ((size_t)r * Hk + head) * D + static_cast<size_t>(lane_t) * 4;
      nv_bfloat16 out4[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const nv_bfloat16 normalized = __float2bfloat16(values[i] / divisor);
        if (vec < Hk) {
          out4[i] = __float2bfloat16(__bfloat162float(normalized) * q_scale_f);
        } else {
          out4[i] = normalized;
        }
      }
      if (vec < Hk) {
        *reinterpret_cast<uint2*>(q_out + qk_base) =
            *reinterpret_cast<const uint2*>(out4);
      } else {
        *reinterpret_cast<uint2*>(k_out + qk_base) =
            *reinterpret_cast<const uint2*>(out4);
      }
    } else {
      const size_t v_base =
          ((size_t)r * Hv + (vec - 2 * Hk)) * D + static_cast<size_t>(lane_t) * 4;
      nv_bfloat16 out4[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        out4[i] = __float2bfloat16(values[i]);
      }
      *reinterpret_cast<uint2*>(v_out + v_base) =
          *reinterpret_cast<const uint2*>(out4);
    }

    if (vec < Hv && lane_t == 0) {
      const size_t h_off = (size_t)r * Hv + vec;
      const float a_val = A_BF16
          ? __bfloat162float(reinterpret_cast<const nv_bfloat16*>(a_ptr)[h_off])
          : reinterpret_cast<const float*>(a_ptr)[h_off];
      const float b_val = B_BF16
          ? __bfloat162float(reinterpret_cast<const nv_bfloat16*>(b_ptr)[h_off])
          : reinterpret_cast<const float*>(b_ptr)[h_off];
      const float ax = a_val + dt[vec];
      const float sp = fmaxf(ax, 0.0f) + log1pf(expf(-fabsf(ax)));
      g_out[h_off] = expf(sp * scale[vec]);
      beta_out[h_off] = gdn_b_precise_sigmoid_f32(b_val);
    }
  }

  // Direct non-deferred mode: write final post-wave conv history
  if constexpr (!DEFERRED) {
    for (int hr = 0; hr < hist_len; ++hr) {
      *reinterpret_cast<uint2*>(
          conv_out + ((size_t)lane * hist_len + hr) * W + ch0) =
          *reinterpret_cast<const uint2*>(ring[hr]);
    }
  }
}
)cuda"
R"cuda(
// ----------------------------------------------------------------------------
// Kernel 2: qwen4_gdn_batch_step_cuda<DEFERRED> &
//           qwen4_gdn_batch_step_lanes_cuda<DEFERRED>
// Batched multi-lane GDN recurrence + RMSNorm + sigmoid output gate.
// 512 threads/CTA (16 warps, 2x64-row software pipelining, 28.25 KB SMEM).
//   - DEFERRED=true:  folds 0..prev_keep[lane] from prev_{k,v,g,beta}, writes
//                     settled state_out[lane, hv] (unless s_out_head == nullptr),
//                     continues in registers over current wave.
//   - DEFERRED=false: runs current wave directly and writes post-wave state_out
//                     (safe in-place when s_out_head == s_in_head).
// Grid: dim3(48, num_lanes, 1), Block: dim3(512, 1, 1)
// ----------------------------------------------------------------------------
struct LaneStatePtrs {
  const float* in[4];
  float* out[4];
};

template <bool DEFERRED>
__device__ __forceinline__ void gdn_b_step_impl(
    const nv_bfloat16* __restrict__ q,
    const nv_bfloat16* __restrict__ k,
    const nv_bfloat16* __restrict__ v,
    const float* __restrict__ g,
    const float* __restrict__ beta,
    const nv_bfloat16* __restrict__ prev_k,
    const nv_bfloat16* __restrict__ prev_v,
    const float* __restrict__ prev_g,
    const float* __restrict__ prev_beta,
    const float* s_in_head,
    float* s_out_head,
    const nv_bfloat16* __restrict__ z,
    const void* __restrict__ norm_w,
    const int* __restrict__ row_offsets,
    const int* __restrict__ prev_row_offsets,
    const int* __restrict__ prev_keep,
    nv_bfloat16* __restrict__ out,
    int T_tot,
    int P_tot,
    float eps,
    int tiled_heads,
    int w_is_f32,
    int Hk,
    int Hv,
    int shared_prev_offs) {
  constexpr int D = 128;
  constexpr int THREADS = 512;
  constexpr int ROWS_PER_BATCH = 64;
  constexpr int CHUNK = 16;

  const int hv = static_cast<int>(blockIdx.x);
  const int lane_id = static_cast<int>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int local_col = warp * 4 + (lane >> 3); // 0..63
  const int lane_in_col = lane & 7;             // 0..7
  const int gqa = Hv / Hk;
  const int hk = tiled_heads ? (hv % Hk) : (hv / gqa);

  const int r_start = max(0, min(row_offsets[lane_id], T_tot));
  const int r_end = max(r_start, min(row_offsets[lane_id + 1], T_tot));
  const int r_l = min(r_end - r_start, 32);

  int p_start = 0;
  int pk = 0;
  if constexpr (DEFERRED) {
    p_start = max(0, min(prev_row_offsets[lane_id], P_tot));
    const int p_end = shared_prev_offs
        ? P_tot
        : max(p_start, min(prev_row_offsets[lane_id + 1], P_tot));
    pk = max(0, min(prev_keep[lane_id], p_end - p_start));
  }

  __shared__ uint2 s_pk[CHUNK * 32];
  __shared__ nv_bfloat16 s_pv[CHUNK * D];
  __shared__ float s_pg[CHUNK];
  __shared__ float s_pbeta[CHUNK];

  __shared__ uint2 s_k[CHUNK * 32];
  __shared__ uint2 s_q[CHUNK * 32];
  __shared__ nv_bfloat16 s_v[CHUNK * D];
  __shared__ float s_g[CHUNK];
  __shared__ float s_beta[CHUNK];

  __shared__ nv_bfloat16 y_shared[32 * D];

  float4 s[4];
#pragma unroll
  for (int r = 0; r < 4; ++r) {
    s[r] = gdn_b_ldcs_f4(
        s_in_head + local_col * D + (r * 8 + lane_in_col) * 4);
  }

  const bool prev_fits = DEFERRED && (pk > 0 && pk <= CHUNK);
  const bool cur_fits = (r_l > 0 && r_l <= CHUNK);

  if (prev_fits) {
    for (int idx = tid; idx < pk * 32; idx += THREADS) {
      const int lt = idx >> 5;
      const int c4 = idx & 31;
      const int prow = p_start + lt;
      s_pk[idx] = *reinterpret_cast<const uint2*>(
          prev_k + ((long long)prow * Hk + hk) * D + c4 * 4);
      *reinterpret_cast<uint2*>(s_pv + idx * 4) = *reinterpret_cast<const uint2*>(
          prev_v + ((long long)prow * Hv + hv) * D + c4 * 4);
    }
    if (tid < pk) {
      const long long pgo = (long long)(p_start + tid) * Hv + hv;
      s_pg[tid] = prev_g[pgo];
      s_pbeta[tid] = prev_beta[pgo];
    }
  }
  if (cur_fits) {
    for (int idx = tid; idx < r_l * 32; idx += THREADS) {
      const int lt = idx >> 5;
      const int c4 = idx & 31;
      const int crow = r_start + lt;
      const long long qk_off = ((long long)crow * Hk + hk) * D + c4 * 4;
      s_k[idx] = *reinterpret_cast<const uint2*>(k + qk_off);
      s_q[idx] = *reinterpret_cast<const uint2*>(q + qk_off);
      *reinterpret_cast<uint2*>(s_v + idx * 4) = *reinterpret_cast<const uint2*>(
          v + ((long long)crow * Hv + hv) * D + c4 * 4);
    }
    if (tid < r_l) {
      const long long go = (long long)(r_start + tid) * Hv + hv;
      s_g[tid] = g[go];
      s_beta[tid] = beta[go];
    }
  }
  __syncthreads();

  for (int batch = 0; batch < 2; ++batch) {
    const int col = batch * ROWS_PER_BATCH + local_col;

    // Phase 1 (DEFERRED): fold 0..pk rows into state_in -> emit settled state_out
    if constexpr (DEFERRED) {
      if (prev_fits) {
        for (int lt = 0; lt < pk; ++lt) {
          const uint2* kt = s_pk + lt * 32;
          float kv = 0.0f;
          float4 kv4[4];
#pragma unroll
          for (int r = 0; r < 4; ++r) {
            kv4[r] = gdn_b_widen_bf16x4(kt[r * 8 + lane_in_col]);
            kv += s[r].x * kv4[r].x + s[r].y * kv4[r].y +
                  s[r].z * kv4[r].z + s[r].w * kv4[r].w;
          }
          kv = gdn_b_sum8(kv);
          const float decay = s_pg[lt];
          const float delta =
              (__bfloat162float(s_pv[lt * D + col]) - decay * kv) * s_pbeta[lt];
#pragma unroll
          for (int r = 0; r < 4; ++r) {
            s[r].x = fmaf(kv4[r].x, delta, __fmul_rn(decay, s[r].x));
            s[r].y = fmaf(kv4[r].y, delta, __fmul_rn(decay, s[r].y));
            s[r].z = fmaf(kv4[r].z, delta, __fmul_rn(decay, s[r].z));
            s[r].w = fmaf(kv4[r].w, delta, __fmul_rn(decay, s[r].w));
          }
        }
      } else if (pk > CHUNK) {
        for (int p0 = 0; p0 < pk; p0 += CHUNK) {
          const int n = min(CHUNK, pk - p0);
          for (int idx = tid; idx < n * 32; idx += THREADS) {
            const int lt = idx >> 5;
            const int c4 = idx & 31;
            const int prow = p_start + p0 + lt;
            s_pk[idx] = *reinterpret_cast<const uint2*>(
                prev_k + ((long long)prow * Hk + hk) * D + c4 * 4);
            *reinterpret_cast<uint2*>(s_pv + idx * 4) =
                *reinterpret_cast<const uint2*>(
                    prev_v + ((long long)prow * Hv + hv) * D + c4 * 4);
          }
          if (tid < n) {
            const long long pgo = (long long)(p_start + p0 + tid) * Hv + hv;
            s_pg[tid] = prev_g[pgo];
            s_pbeta[tid] = prev_beta[pgo];
          }
          __syncthreads();
          for (int lt = 0; lt < n; ++lt) {
            const uint2* kt = s_pk + lt * 32;
            float kv = 0.0f;
            float4 kv4[4];
#pragma unroll
            for (int r = 0; r < 4; ++r) {
              kv4[r] = gdn_b_widen_bf16x4(kt[r * 8 + lane_in_col]);
              kv += s[r].x * kv4[r].x + s[r].y * kv4[r].y +
                    s[r].z * kv4[r].z + s[r].w * kv4[r].w;
            }
            kv = gdn_b_sum8(kv);
            const float decay = s_pg[lt];
            const float delta =
                (__bfloat162float(s_pv[lt * D + col]) - decay * kv) * s_pbeta[lt];
#pragma unroll
            for (int r = 0; r < 4; ++r) {
              s[r].x = fmaf(kv4[r].x, delta, __fmul_rn(decay, s[r].x));
              s[r].y = fmaf(kv4[r].y, delta, __fmul_rn(decay, s[r].y));
              s[r].z = fmaf(kv4[r].z, delta, __fmul_rn(decay, s[r].z));
              s[r].w = fmaf(kv4[r].w, delta, __fmul_rn(decay, s[r].w));
            }
          }
          __syncthreads();
        }
      }
      // Emit settled post-prev_keep state_out (skipped when lane aliased read-only)
      if (s_out_head != nullptr) {
#pragma unroll
        for (int r = 0; r < 4; ++r) {
          gdn_b_stcs_f4(
              s_out_head + col * D + (r * 8 + lane_in_col) * 4, s[r]);
        }
      }
    }

    // Software-pipeline batch 1 state load while computing batch 0 current wave
    float4 next_s[4];
    if (batch == 0) {
      const int ncol = ROWS_PER_BATCH + local_col;
#pragma unroll
      for (int r = 0; r < 4; ++r) {
        next_s[r] = gdn_b_ldcs_f4(
            s_in_head + ncol * D + (r * 8 + lane_in_col) * 4);
      }
    }

    // Phase 2: current wave recurrence (in registers)
    if (cur_fits) {
      for (int lt = 0; lt < r_l; ++lt) {
        const uint2* kt = s_k + lt * 32;
        const uint2* qt = s_q + lt * 32;
        float kv = 0.0f;
        float4 kv4[4];
#pragma unroll
        for (int r = 0; r < 4; ++r) {
          kv4[r] = gdn_b_widen_bf16x4(kt[r * 8 + lane_in_col]);
          kv += s[r].x * kv4[r].x + s[r].y * kv4[r].y +
                s[r].z * kv4[r].z + s[r].w * kv4[r].w;
        }
        kv = gdn_b_sum8(kv);
        const float decay = s_g[lt];
        const float delta =
            (__bfloat162float(s_v[lt * D + col]) - decay * kv) * s_beta[lt];
        float y = 0.0f;
#pragma unroll
        for (int r = 0; r < 4; ++r) {
          const float4 qv4 = gdn_b_widen_bf16x4(qt[r * 8 + lane_in_col]);
          s[r].x = fmaf(kv4[r].x, delta, __fmul_rn(decay, s[r].x));
          s[r].y = fmaf(kv4[r].y, delta, __fmul_rn(decay, s[r].y));
          s[r].z = fmaf(kv4[r].z, delta, __fmul_rn(decay, s[r].z));
          s[r].w = fmaf(kv4[r].w, delta, __fmul_rn(decay, s[r].w));
          y += s[r].x * qv4.x + s[r].y * qv4.y +
               s[r].z * qv4.z + s[r].w * qv4.w;
        }
        y = gdn_b_sum8(y);
        if (lane_in_col == 0) {
          y_shared[lt * D + col] = __float2bfloat16(y);
        }
      }
    } else if (r_l > CHUNK) {
      for (int t0 = 0; t0 < r_l; t0 += CHUNK) {
        const int n = min(CHUNK, r_l - t0);
        for (int idx = tid; idx < n * 32; idx += THREADS) {
          const int lt = idx >> 5;
          const int c4 = idx & 31;
          const int crow = r_start + t0 + lt;
          const long long qk_off = ((long long)crow * Hk + hk) * D + c4 * 4;
          s_k[idx] = *reinterpret_cast<const uint2*>(k + qk_off);
          s_q[idx] = *reinterpret_cast<const uint2*>(q + qk_off);
          *reinterpret_cast<uint2*>(s_v + idx * 4) =
              *reinterpret_cast<const uint2*>(
                  v + ((long long)crow * Hv + hv) * D + c4 * 4);
        }
        if (tid < n) {
          const long long go = (long long)(r_start + t0 + tid) * Hv + hv;
          s_g[tid] = g[go];
          s_beta[tid] = beta[go];
        }
        __syncthreads();
        for (int lt = 0; lt < n; ++lt) {
          const uint2* kt = s_k + lt * 32;
          const uint2* qt = s_q + lt * 32;
          float kv = 0.0f;
          float4 kv4[4];
#pragma unroll
          for (int r = 0; r < 4; ++r) {
            kv4[r] = gdn_b_widen_bf16x4(kt[r * 8 + lane_in_col]);
            kv += s[r].x * kv4[r].x + s[r].y * kv4[r].y +
                  s[r].z * kv4[r].z + s[r].w * kv4[r].w;
          }
          kv = gdn_b_sum8(kv);
          const float decay = s_g[lt];
          const float delta =
              (__bfloat162float(s_v[lt * D + col]) - decay * kv) * s_beta[lt];
          float y = 0.0f;
#pragma unroll
          for (int r = 0; r < 4; ++r) {
            const float4 qv4 = gdn_b_widen_bf16x4(qt[r * 8 + lane_in_col]);
            s[r].x = fmaf(kv4[r].x, delta, __fmul_rn(decay, s[r].x));
            s[r].y = fmaf(kv4[r].y, delta, __fmul_rn(decay, s[r].y));
            s[r].z = fmaf(kv4[r].z, delta, __fmul_rn(decay, s[r].z));
            s[r].w = fmaf(kv4[r].w, delta, __fmul_rn(decay, s[r].w));
            y += s[r].x * qv4.x + s[r].y * qv4.y +
                 s[r].z * qv4.z + s[r].w * qv4.w;
          }
          y = gdn_b_sum8(y);
          if (lane_in_col == 0) {
            y_shared[(t0 + lt) * D + col] = __float2bfloat16(y);
          }
        }
        __syncthreads();
      }
    }

    // Direct non-deferred mode: emit post-wave state_out
    if constexpr (!DEFERRED) {
      if (s_out_head != nullptr) {
#pragma unroll
        for (int r = 0; r < 4; ++r) {
          gdn_b_stcs_f4(
              s_out_head + col * D + (r * 8 + lane_in_col) * 4, s[r]);
        }
      }
    }

    if (batch == 0) {
#pragma unroll
      for (int r = 0; r < 4; ++r) {
        s[r] = next_s[r];
      }
    }
  }
  __syncthreads();

  // Phase 3: Fused RMSNorm + sigmoid(z) epilogue (16 warps cover <= 16 rows in 1 pass!)
  for (int lt = warp; lt < r_l; lt += 16) {
    const int crow = r_start + lt;
    gdn_b_emit_rmsnorm_sigmoid_warp(
        y_shared + lt * D,
        norm_w,
        w_is_f32,
        z + ((long long)crow * Hv + hv) * D,
        out + ((long long)crow * Hv + hv) * D,
        eps,
        lane);
  }
}
)cuda"
R"cuda(
template <bool DEFERRED>
__global__ __launch_bounds__(512, 2) void qwen4_gdn_batch_step_cuda(
    const nv_bfloat16* __restrict__ q,
    const nv_bfloat16* __restrict__ k,
    const nv_bfloat16* __restrict__ v,
    const float* __restrict__ g,
    const float* __restrict__ beta,
    const nv_bfloat16* __restrict__ prev_k,
    const nv_bfloat16* __restrict__ prev_v,
    const float* __restrict__ prev_g,
    const float* __restrict__ prev_beta,
    const float* __restrict__ state_in,
    const nv_bfloat16* __restrict__ z,
    const void* __restrict__ norm_w,
    const int* __restrict__ row_offsets,
    const int* __restrict__ prev_row_offsets,
    const int* __restrict__ prev_keep,
    nv_bfloat16* __restrict__ out,
    float* __restrict__ state_out,
    int T_tot,
    int P_tot,
    float eps,
    int tiled_heads,
    int w_is_f32,
    int Hk,
    int Hv,
    int shared_prev_offs) {
  const int hv = static_cast<int>(blockIdx.x);
  const int lane_id = static_cast<int>(blockIdx.y);
  const long long head_base = ((long long)lane_id * Hv + hv) * 128 * 128;
  gdn_b_step_impl<DEFERRED>(
      q, k, v, g, beta, prev_k, prev_v, prev_g, prev_beta,
      state_in + head_base,
      state_out + head_base,
      z, norm_w, row_offsets, prev_row_offsets, prev_keep,
      out, T_tot, P_tot, eps, tiled_heads, w_is_f32, Hk, Hv, shared_prev_offs);
}

template <bool DEFERRED>
__global__ __launch_bounds__(512, 2) void qwen4_gdn_batch_step_lanes_cuda(
    const nv_bfloat16* __restrict__ q,
    const nv_bfloat16* __restrict__ k,
    const nv_bfloat16* __restrict__ v,
    const float* __restrict__ g,
    const float* __restrict__ beta,
    const nv_bfloat16* __restrict__ prev_k,
    const nv_bfloat16* __restrict__ prev_v,
    const float* __restrict__ prev_g,
    const float* __restrict__ prev_beta,
    LaneStatePtrs state_ptrs,
    const nv_bfloat16* __restrict__ z,
    const void* __restrict__ norm_w,
    const int* __restrict__ row_offsets,
    const int* __restrict__ prev_row_offsets,
    const int* __restrict__ prev_keep,
    nv_bfloat16* __restrict__ out,
    int T_tot,
    int P_tot,
    float eps,
    int tiled_heads,
    int w_is_f32,
    int Hk,
    int Hv,
    int shared_prev_offs) {
  const int hv = static_cast<int>(blockIdx.x);
  const int lane_id = static_cast<int>(blockIdx.y);
  if (lane_id < 0 || lane_id >= 4) return;
  const long long head_off = (long long)hv * 128 * 128;
  const float* s_in_head = state_ptrs.in[lane_id] + head_off;
  float* s_out_head = state_ptrs.out[lane_id]
      ? (state_ptrs.out[lane_id] + head_off)
      : nullptr;
  gdn_b_step_impl<DEFERRED>(
      q, k, v, g, beta, prev_k, prev_v, prev_g, prev_beta,
      s_in_head, s_out_head,
      z, norm_w, row_offsets, prev_row_offsets, prev_keep,
      out, T_tot, P_tot, eps, tiled_heads, w_is_f32, Hk, Hv, shared_prev_offs);
}
)cuda"
R"cuda(
// ----------------------------------------------------------------------------
// Kernel 3A: qwen4_gdn_batch_replay_state_cuda
// Split-Dv (ROW_BLOCKS=4, 256 threads/CTA) multi-lane deferred state settle.
// Folds 0..prev_keep[lane] rows from prev_{k,v,g,beta} into state_in -> state_out.
// Grid: dim3(48 * 4, num_lanes, 1), Block: dim3(256, 1, 1)
// ----------------------------------------------------------------------------
__global__ __launch_bounds__(256, 4) void qwen4_gdn_batch_replay_state_cuda(
    const float* __restrict__ state_in,
    const nv_bfloat16* __restrict__ prev_k,
    const nv_bfloat16* __restrict__ prev_v,
    const float* __restrict__ prev_g,
    const float* __restrict__ prev_beta,
    const int* __restrict__ prev_row_offsets,
    const int* __restrict__ prev_keep,
    float* __restrict__ state_out,
    int P_tot,
    int tiled_heads,
    int Hk,
    int Hv) {
  constexpr int D = 128;
  constexpr int ROW_BLOCKS = 4;
  constexpr int ROWS_PER_BLK = 32;
  constexpr int CHUNK = 16;

  const int rb = static_cast<int>(blockIdx.x) % ROW_BLOCKS;
  const int hv = static_cast<int>(blockIdx.x) / ROW_BLOCKS;
  const int lane_id = static_cast<int>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int local_col = warp * 4 + (lane >> 3);
  const int col = rb * ROWS_PER_BLK + local_col;
  const int lane_in_col = lane & 7;
  const int gqa = Hv / Hk;
  const int hk = tiled_heads ? (hv % Hk) : (hv / gqa);

  const long long state_offset = ((long long)lane_id * Hv + hv) * D * D + col * D;
  float4 s[4];
#pragma unroll
  for (int r = 0; r < 4; ++r) {
    s[r] = gdn_b_ldcs_f4(state_in + state_offset + (r * 8 + lane_in_col) * 4);
  }

  const int p_start = max(0, min(prev_row_offsets[lane_id], P_tot));
  const int p_end = max(p_start, min(prev_row_offsets[lane_id + 1], P_tot));
  const int pk = max(0, min(prev_keep[lane_id], p_end - p_start));

  __shared__ uint2 s_k[CHUNK * 32];
  __shared__ nv_bfloat16 s_v[CHUNK * ROWS_PER_BLK];
  __shared__ float s_g[CHUNK];
  __shared__ float s_beta[CHUNK];

  for (int p0 = 0; p0 < pk; p0 += CHUNK) {
    const int n = min(CHUNK, pk - p0);
    for (int idx = tid; idx < n * 32; idx += 256) {
      const int lt = idx >> 5;
      const int c4 = idx & 31;
      const int prow = p_start + p0 + lt;
      s_k[idx] = *reinterpret_cast<const uint2*>(
          prev_k + ((long long)prow * Hk + hk) * D + c4 * 4);
    }
    for (int idx = tid; idx < n * ROWS_PER_BLK; idx += 256) {
      const int lt = idx / ROWS_PER_BLK;
      const int rr = idx - lt * ROWS_PER_BLK;
      const int prow = p_start + p0 + lt;
      s_v[idx] = prev_v[((long long)prow * Hv + hv) * D + rb * ROWS_PER_BLK + rr];
    }
    if (tid < n) {
      const long long pgo = (long long)(p_start + p0 + tid) * Hv + hv;
      s_g[tid] = prev_g[pgo];
      s_beta[tid] = prev_beta[pgo];
    }
    __syncthreads();

    for (int lt = 0; lt < n; ++lt) {
      const uint2* kt = s_k + lt * 32;
      float kv = 0.0f;
      float4 kv4[4];
#pragma unroll
      for (int r = 0; r < 4; ++r) {
        kv4[r] = gdn_b_widen_bf16x4(kt[r * 8 + lane_in_col]);
        kv += s[r].x * kv4[r].x + s[r].y * kv4[r].y +
              s[r].z * kv4[r].z + s[r].w * kv4[r].w;
      }
      kv = gdn_b_sum8(kv);
      const float decay = s_g[lt];
      const float delta =
          (__bfloat162float(s_v[lt * ROWS_PER_BLK + local_col]) - decay * kv) *
          s_beta[lt];
#pragma unroll
      for (int r = 0; r < 4; ++r) {
        s[r].x = fmaf(kv4[r].x, delta, __fmul_rn(decay, s[r].x));
        s[r].y = fmaf(kv4[r].y, delta, __fmul_rn(decay, s[r].y));
        s[r].z = fmaf(kv4[r].z, delta, __fmul_rn(decay, s[r].z));
        s[r].w = fmaf(kv4[r].w, delta, __fmul_rn(decay, s[r].w));
      }
    }
    __syncthreads();
  }

#pragma unroll
  for (int r = 0; r < 4; ++r) {
    gdn_b_stcs_f4(state_out + state_offset + (r * 8 + lane_in_col) * 4, s[r]);
  }
}

// ----------------------------------------------------------------------------
// Kernel 3B: qwen4_gdn_batch_replay_conv_cuda
// Advances conv_in[lane] by prev_keep[lane] rows from prev_qkv -> conv_out[lane].
// Grid: dim3(20, num_lanes, 1), Block: dim3(32, 4, 1)
// ----------------------------------------------------------------------------
__global__ __launch_bounds__(128, 4) void qwen4_gdn_batch_replay_conv_cuda(
    const nv_bfloat16* __restrict__ conv_in,
    const nv_bfloat16* __restrict__ prev_qkv,
    const int* __restrict__ prev_row_offsets,
    const int* __restrict__ prev_keep,
    nv_bfloat16* __restrict__ conv_out,
    int P_tot,
    int hist_len,
    int num_vecs) {
  constexpr int D = 128;
  const int W = num_vecs * D;

  const int lane_t = static_cast<int>(threadIdx.x);
  const int vec = static_cast<int>(blockIdx.x) * 4 + static_cast<int>(threadIdx.y);
  const int lane = static_cast<int>(blockIdx.y);
  if (vec >= num_vecs) return;

  const int ch0 = vec * D + lane_t * 4;
  const int p_start = max(0, min(prev_row_offsets[lane], P_tot));
  const int p_end = max(p_start, min(prev_row_offsets[lane + 1], P_tot));
  const int pk = max(0, min(prev_keep[lane], p_end - p_start));

  for (int hr = 0; hr < hist_len; ++hr) {
    const int src_idx = pk + hr;
    uint2 val;
    if (src_idx < hist_len) {
      val = *reinterpret_cast<const uint2*>(
          conv_in + ((size_t)lane * hist_len + src_idx) * W + ch0);
    } else {
      const int prow = p_start + (src_idx - hist_len);
      val = *reinterpret_cast<const uint2*>(prev_qkv + (size_t)prow * W + ch0);
    }
    *reinterpret_cast<uint2*>(
        conv_out + ((size_t)lane * hist_len + hr) * W + ch0) = val;
  }
}
)cuda"
R"cuda(
// ============================================================================
// Kernel 4A & 4B: Batched Multi-Lane Speculative Tree GDN
//   - Launch 1: qwen4_gdn_tree_batch_prepare_cuda<A_BF16, B_BF16>
//   - Launch 2: qwen4_gdn_tree_batch_step_lanes_cuda<SIGMOID_GATE>
// 0-ULP bit-exact parity with per-lane GdnPrepareTreeCuda + GdnTreeStepCuda.
// ============================================================================

struct LaneConvPtrs {
  const nv_bfloat16* in[4];
  nv_bfloat16* out[4];
};

struct LanePrevQkvPtrs {
  const nv_bfloat16* qkv[4];
  int len[4];
};

struct LanePrevTreePtrs {
  const nv_bfloat16* k[4];
  const nv_bfloat16* v[4];
  const float* g[4];
  const float* beta[4];
  int len[4];
};

__device__ __forceinline__ nv_bfloat16 gdn_b_bf16_mul(nv_bfloat16 a, nv_bfloat16 b) {
  return __float2bfloat16(__bfloat162float(a) * __bfloat162float(b));
}

template <bool SIGMOID_GATE>
__device__ __forceinline__ void gdn_b_emit_rmsnorm_gated_warp(
    const nv_bfloat16* y_row,
    const void* w_ptr,
    int w_is_f32,
    const nv_bfloat16* z_row,
    nv_bfloat16* out_row,
    float eps,
    int lane) {
  constexpr int D = 128;
  float values[4];
  float sq = 0.0f;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    values[i] = __bfloat162float(y_row[lane * 4 + i]);
    sq += values[i] * values[i];
  }
  if constexpr (SIGMOID_GATE) {
    const float denom =
        sqrtf(gdn_b_warp_sum(sq) * (1.0f / static_cast<float>(D)) + eps);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int d = lane * 4 + i;
      const float wf = w_is_f32
          ? reinterpret_cast<const float*>(w_ptr)[d]
          : __bfloat162float(reinterpret_cast<const nv_bfloat16*>(w_ptr)[d]);
      const nv_bfloat16 normed = __float2bfloat16((values[i] / denom) * wf);
      const float sig = gdn_b_precise_sigmoid_f32(__bfloat162float(z_row[d]));
      out_row[d] = __float2bfloat16(sig * __bfloat162float(normed));
    }
  } else {
    const float inv = rsqrtf(gdn_b_warp_sum(sq) / D + eps);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int d = lane * 4 + i;
      const nv_bfloat16 scaled = __float2bfloat16(values[i] * inv);
      const nv_bfloat16 wt = w_is_f32
          ? __float2bfloat16(reinterpret_cast<const float*>(w_ptr)[d])
          : reinterpret_cast<const nv_bfloat16*>(w_ptr)[d];
      const nv_bfloat16 normed = gdn_b_bf16_mul(wt, scaled);
      const nv_bfloat16 zt = z_row[d];
      const nv_bfloat16 one = __float2bfloat16(1.0f);
      const nv_bfloat16 sigmoid_y = one / (one + hexp(__habs(zt)));
      const nv_bfloat16 sig = zt < __float2bfloat16(0.0f)
          ? sigmoid_y
          : one - sigmoid_y;
      const nv_bfloat16 gated = gdn_b_bf16_mul(sig, zt);
      out_row[d] = gdn_b_bf16_mul(gated, normed);
    }
  }
}

// Grid: dim3((2*Hk + Hv + 3) / 4, T_tot, 1), Block: dim3(32, 4, 1)
template <bool A_BF16, bool B_BF16>
__global__ __launch_bounds__(128, 4) void qwen4_gdn_tree_batch_prepare_cuda(
    const nv_bfloat16* __restrict__ qkv,
    const void* __restrict__ a_ptr,
    const void* __restrict__ b_ptr,
    const float* __restrict__ conv_w,
    LaneConvPtrs conv_ptrs,
    LanePrevQkvPtrs prev_qkv_ptrs,
    const float* __restrict__ scale,
    const float* __restrict__ dt,
    const int* __restrict__ row_offsets,
    const int* __restrict__ conv_taps,
    const int* __restrict__ prev_keep,
    const int* __restrict__ prev_indices,
    nv_bfloat16* __restrict__ q_out,
    nv_bfloat16* __restrict__ k_out,
    nv_bfloat16* __restrict__ v_out,
    float* __restrict__ g_out,
    float* __restrict__ beta_out,
    int T_tot,
    int num_lanes,
    unsigned int active_prev_conv_mask,
    int Hk,
    int Hv) {
  const int num_vecs = 2 * Hk + Hv;
  const int W = num_vecs * 128;
  const int lane_t = static_cast<int>(threadIdx.x);
  const int vec = static_cast<int>(blockIdx.x) * 4 + static_cast<int>(threadIdx.y);
  const int token = static_cast<int>(blockIdx.y);
  if (vec >= num_vecs || token >= T_tot) return;

  int lane = 0;
  for (int l = 1; l < num_lanes; ++l) {
    if (token >= row_offsets[l]) {
      lane = l;
    }
  }
  const int r_start = max(0, min(row_offsets[lane], T_tot));
  const int r_end = max(r_start, min(row_offsets[lane + 1], T_tot));
  const int r_l = r_end - r_start;
  const int local_t = token - r_start;
  if (local_t < 0 || local_t >= r_l) return;

  const nv_bfloat16* history = conv_ptrs.in[lane];
  nv_bfloat16* next_history = conv_ptrs.out[lane];
  const bool has_prev_conv =
      ((active_prev_conv_mask & (1u << lane)) != 0u);

  nv_bfloat16 settled[3][4];
  if (has_prev_conv) {
    const int pk = min(max(prev_keep[lane], 0), 16);
    const nv_bfloat16* pqkv = prev_qkv_ptrs.qkv[lane];
    const int plen = prev_qkv_ptrs.len[lane];
#pragma unroll
    for (int hr = 0; hr < 3; ++hr) {
      const int src = pk + hr;
      const nv_bfloat16* src_row = nullptr;
      if (src < 3) {
        src_row = history + static_cast<size_t>(src) * W;
      } else if (plen > 0 && pqkv != nullptr) {
        const int raw_idx = prev_indices[lane * 16 + (src - 3)];
        const int idx = min(max(raw_idx, 0), plen - 1);
        src_row = pqkv + static_cast<size_t>(idx) * W;
      }
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int ch = vec * 128 + lane_t * 4 + i;
        settled[hr][i] = (src_row != nullptr)
            ? src_row[ch]
            : __float2bfloat16(0.0f);
        if (local_t == 0 && next_history != nullptr) {
          next_history[static_cast<size_t>(hr) * W + ch] = settled[hr][i];
        }
      }
    }
  }

  int taps[4];
#pragma unroll
  for (int tap = 0; tap < 4; ++tap) {
    taps[tap] = conv_taps[token * 4 + tap];
  }

  float values[4];
  float squared = 0.0f;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int ch = vec * 128 + lane_t * 4 + i;
    float total = 0.0f;
#pragma unroll
    for (int tap = 0; tap < 4; ++tap) {
      const int src_idx = taps[tap];
      nv_bfloat16 src;
      if (src_idx < 0) {
        const int hrow = 3 + src_idx;
        if (hrow >= 0 && hrow < 3) {
          src = has_prev_conv
              ? settled[hrow][i]
              : history[static_cast<size_t>(hrow) * W + ch];
        } else {
          src = __float2bfloat16(0.0f);
        }
      } else {
        src = (src_idx < r_l)
            ? qkv[static_cast<size_t>(r_start + src_idx) * W + ch]
            : __float2bfloat16(0.0f);
      }
      total += __bfloat162float(src) * conv_w[static_cast<size_t>(ch) * 4 + tap];
    }
    const nv_bfloat16 raw = __float2bfloat16(total);
    const nv_bfloat16 activated = gdn_b_bf16_silu(raw);
    const float vf = __bfloat162float(activated);
    values[i] = vf;
    squared += vf * vf;
  }

  const size_t qk_stride = static_cast<size_t>(Hk) * 128;
  const size_t v_stride = static_cast<size_t>(Hv) * 128;
  if (vec < 2 * Hk) {
    const float sum_sq = gdn_b_warp_sum(squared);
    const float divisor = sqrtf(sum_sq + 1e-6f);
    const nv_bfloat16 q_scale = __float2bfloat16(0.08838834764831845f);
    const float q_scale_f = __bfloat162float(q_scale);
    const int head_local = (vec < Hk) ? vec : (vec - Hk);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const size_t ch = static_cast<size_t>(head_local) * 128 + lane_t * 4 + i;
      const nv_bfloat16 normalized = __float2bfloat16(values[i] / divisor);
      if (vec < Hk) {
        q_out[static_cast<size_t>(token) * qk_stride + ch] =
            __float2bfloat16(__bfloat162float(normalized) * q_scale_f);
      } else {
        k_out[static_cast<size_t>(token) * qk_stride + ch] = normalized;
      }
    }
  } else {
    const size_t base =
        static_cast<size_t>(token) * v_stride +
        static_cast<size_t>(vec - 2 * Hk) * 128 + lane_t * 4;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      v_out[base + i] = __float2bfloat16(values[i]);
    }
  }

  if (vec < Hv && lane_t == 0) {
    const size_t h_off = static_cast<size_t>(token) * Hv + vec;
    const float a_val = A_BF16
        ? __bfloat162float(reinterpret_cast<const nv_bfloat16*>(a_ptr)[h_off])
        : reinterpret_cast<const float*>(a_ptr)[h_off];
    const float b_val = B_BF16
        ? __bfloat162float(reinterpret_cast<const nv_bfloat16*>(b_ptr)[h_off])
        : reinterpret_cast<const float*>(b_ptr)[h_off];
    const float ax = a_val + dt[vec];
    const float sp = fmaxf(ax, 0.0f) + log1pf(expf(-fabsf(ax)));
    g_out[h_off] = expf(sp * scale[vec]);
    beta_out[h_off] = gdn_b_precise_sigmoid_f32(b_val);
  }
}
)cuda"
R"cuda(
// Grid: dim3(Hv, num_lanes, 1), Block: dim3(512, 1, 1)
template <bool SIGMOID_GATE>
__global__ __launch_bounds__(512, 2) void qwen4_gdn_tree_batch_step_lanes_cuda(
    const nv_bfloat16* __restrict__ q,
    const nv_bfloat16* __restrict__ k,
    const nv_bfloat16* __restrict__ v,
    const float* __restrict__ g,
    const float* __restrict__ beta,
    LaneStatePtrs state_ptrs,
    LanePrevTreePtrs prev_ptrs,
    const nv_bfloat16* __restrict__ z,
    const void* __restrict__ norm_w,
    const int* __restrict__ row_offsets,
    const int* __restrict__ parent,
    const int* __restrict__ prev_keep,
    const int* __restrict__ prev_indices,
    nv_bfloat16* __restrict__ out,
    int T_tot,
    float eps,
    int tiled_heads,
    int w_is_f32,
    int Hk,
    int Hv) {
  constexpr int D = 128;
  constexpr int CHUNK = 16;
  constexpr int THREADS = 512;
  constexpr int ROWS_PER_BATCH = 64;

  const int hv = static_cast<int>(blockIdx.x);
  const int lane_id = static_cast<int>(blockIdx.y);
  if (lane_id < 0 || lane_id >= 4) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int local_col = warp * 4 + (lane >> 3); // 0..63
  const int lane_in_col = lane & 7;             // 0..7
  const int hk = tiled_heads ? (hv % Hk) : (hv / (Hv / Hk));

  const long long head_off = static_cast<long long>(hv) * D * D;
  const float* s_in_head = state_ptrs.in[lane_id] + head_off;
  float* s_out_head = state_ptrs.out[lane_id]
      ? (state_ptrs.out[lane_id] + head_off)
      : nullptr;

  const int r_start = max(0, min(row_offsets[lane_id], T_tot));
  const int r_end = max(r_start, min(row_offsets[lane_id + 1], T_tot));
  const int r_l = min(r_end - r_start, CHUNK);

  const int pk = max(0, min(prev_keep[lane_id], CHUNK));
  const int p_len = max(1, prev_ptrs.len[lane_id]);
  const nv_bfloat16* p_k = prev_ptrs.k[lane_id];
  const nv_bfloat16* p_v = prev_ptrs.v[lane_id];
  const float* p_g = prev_ptrs.g[lane_id];
  const float* p_beta = prev_ptrs.beta[lane_id];

  __shared__ uint2 s_k[CHUNK * 32];
  __shared__ float4 s_z4[CHUNK * 32];
  __shared__ uint2 s_pk[CHUNK * 32];
  __shared__ float s_coeff[CHUNK * CHUNK];
  __shared__ nv_bfloat16 s_v[D * CHUNK];
  __shared__ nv_bfloat16 s_pv[CHUNK * D];
  __shared__ nv_bfloat16 y_shared[CHUNK * D];
  __shared__ float s_g[CHUNK];
  __shared__ float s_beta[CHUNK];
  __shared__ float s_pg[CHUNK];
  __shared__ float s_pbeta[CHUNK];
  __shared__ int s_parent[CHUNK];
  __shared__ int s_pidx[CHUNK];

  float4 s[4];
#pragma unroll
  for (int r = 0; r < 4; ++r) {
    s[r] = gdn_b_ldcs_f4(
        s_in_head + local_col * D + (r * 8 + lane_in_col) * 4);
  }

  for (int idx = tid; idx < r_l * 32; idx += THREADS) {
    const int t = idx >> 5;
    const int c4 = idx & 31;
    const int crow = r_start + t;
    const long long qk_off = ((long long)crow * Hk + hk) * D + c4 * 4;
    s_k[idx] = *reinterpret_cast<const uint2*>(k + qk_off);
    s_z4[idx] = gdn_b_widen_bf16x4(*reinterpret_cast<const uint2*>(q + qk_off));
  }
  for (int idx = tid; idx < r_l * D; idx += THREADS) {
    const int t = idx >> 7;
    const int r = idx & 127;
    const int crow = r_start + t;
    s_v[r * CHUNK + t] = v[((long long)crow * Hv + hv) * D + r];
  }
  if (tid < r_l) {
    const int crow = r_start + tid;
    const long long go = (long long)crow * Hv + hv;
    s_g[tid] = g[go];
    s_beta[tid] = beta[go];
    s_parent[tid] = parent[crow];
  }
  if (pk > 0 && tid < pk) {
    const int raw_idx = prev_indices[lane_id * CHUNK + tid];
    s_pidx[tid] = max(0, min(raw_idx, p_len - 1));
  }
  __syncthreads();

  if (pk > 0) {
    for (int idx = tid; idx < pk * 32; idx += THREADS) {
      const int lt = idx >> 5;
      const int c4 = idx & 31;
      const int src_t = s_pidx[lt];
      s_pk[idx] = *reinterpret_cast<const uint2*>(
          p_k + ((long long)src_t * Hk + hk) * D + c4 * 4);
      *reinterpret_cast<uint2*>(s_pv + idx * 4) = *reinterpret_cast<const uint2*>(
          p_v + ((long long)src_t * Hv + hv) * D + c4 * 4);
    }
    if (tid < pk) {
      const int src_t = s_pidx[tid];
      const long long pgo = (long long)src_t * Hv + hv;
      s_pg[tid] = p_g[pgo];
      s_pbeta[tid] = p_beta[pgo];
    }
  }

  // Backward query pullback across this lane's tree (16 warps cover all r_l <= 16 nodes!)
  if (warp < r_l) {
    float4 zvec = s_z4[warp * 32 + lane];
    float my_coeff = 0.0f;
    int cur = warp;
    for (int step = 0; step < r_l && cur >= 0; ++step) {
      const float4 kv = gdn_b_widen_bf16x4(s_k[cur * 32 + lane]);
      float dot = kv.x * zvec.x + kv.y * zvec.y + kv.z * zvec.z + kv.w * zvec.w;
      dot = gdn_b_warp_sum(dot);
      const float c = s_beta[cur] * dot;
      const float d = s_g[cur];
      zvec.x = d * (zvec.x - c * kv.x);
      zvec.y = d * (zvec.y - c * kv.y);
      zvec.z = d * (zvec.z - c * kv.z);
      zvec.w = d * (zvec.w - c * kv.w);
      if (lane == cur) {
        my_coeff = c;
      }
      cur = s_parent[cur];
    }
    s_z4[warp * 32 + lane] = zvec;
    if (lane < CHUNK) {
      s_coeff[warp * CHUNK + lane] = my_coeff;
    }
  }
  __syncthreads();

  for (int batch = 0; batch < 2; ++batch) {
    const int col = batch * ROWS_PER_BATCH + local_col;
    if (pk > 0) {
      for (int lt = 0; lt < pk; ++lt) {
        const uint2* kt = s_pk + lt * 32;
        float kv = 0.0f;
        float4 kv4[4];
#pragma unroll
        for (int r = 0; r < 4; ++r) {
          kv4[r] = gdn_b_widen_bf16x4(kt[r * 8 + lane_in_col]);
          kv += s[r].x * kv4[r].x + s[r].y * kv4[r].y +
                s[r].z * kv4[r].z + s[r].w * kv4[r].w;
        }
        kv = gdn_b_sum8(kv);
        const float decay = s_pg[lt];
        const float delta =
            (__bfloat162float(s_pv[lt * D + col]) - decay * kv) * s_pbeta[lt];
#pragma unroll
        for (int r = 0; r < 4; ++r) {
          s[r].x = fmaf(kv4[r].x, delta, __fmul_rn(decay, s[r].x));
          s[r].y = fmaf(kv4[r].y, delta, __fmul_rn(decay, s[r].y));
          s[r].z = fmaf(kv4[r].z, delta, __fmul_rn(decay, s[r].z));
          s[r].w = fmaf(kv4[r].w, delta, __fmul_rn(decay, s[r].w));
        }
      }
    }

    float4 next_s[4];
    if (batch == 0) {
      const int ncol = ROWS_PER_BATCH + local_col;
#pragma unroll
      for (int r = 0; r < 4; ++r) {
        next_s[r] = gdn_b_ldcs_f4(
            s_in_head + ncol * D + (r * 8 + lane_in_col) * 4);
      }
    }
    if (s_out_head != nullptr) {
#pragma unroll
      for (int r = 0; r < 4; ++r) {
        gdn_b_stcs_f4(
            s_out_head + col * D + (r * 8 + lane_in_col) * 4, s[r]);
      }
    }

    const float v0 = (lane_in_col < r_l)
        ? __bfloat162float(s_v[col * CHUNK + lane_in_col])
        : 0.0f;
    const float v1 = (lane_in_col + 8 < r_l)
        ? __bfloat162float(s_v[col * CHUNK + lane_in_col + 8])
        : 0.0f;
    for (int node = 0; node < r_l; ++node) {
      const float4* zt = s_z4 + node * 32;
      float y =
          ((lane_in_col < r_l) ? (s_coeff[node * CHUNK + lane_in_col] * v0) : 0.0f) +
          ((lane_in_col + 8 < r_l) ? (s_coeff[node * CHUNK + lane_in_col + 8] * v1) : 0.0f);
#pragma unroll
      for (int r = 0; r < 4; ++r) {
        const float4 zv = zt[r * 8 + lane_in_col];
        y += s[r].x * zv.x + s[r].y * zv.y + s[r].z * zv.z + s[r].w * zv.w;
      }
      y = gdn_b_sum8(y);
      if (lane_in_col == 0) {
        y_shared[node * D + col] = __float2bfloat16(y);
      }
    }
    if (batch == 0) {
#pragma unroll
      for (int r = 0; r < 4; ++r) {
        s[r] = next_s[r];
      }
    }
  }
  __syncthreads();

  if (warp < r_l) {
    const int crow = r_start + warp;
    gdn_b_emit_rmsnorm_gated_warp<SIGMOID_GATE>(
        y_shared + warp * D,
        norm_w,
        w_is_f32,
        z + ((long long)crow * Hv + hv) * D,
        out + ((long long)crow * Hv + hv) * D,
        eps,
        lane);
  }
}
)cuda"
