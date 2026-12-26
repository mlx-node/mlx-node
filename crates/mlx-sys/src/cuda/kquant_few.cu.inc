R"cuda(
#include <cuda_bf16.h>
#include <cuda_fp16.h>

// One eight-thread group quantizes 32 values of one activation row. The packed
// activation stores Q8 codes, then FP32 scales and Q8 sums for each 32-value
// group. Eight rows are padded so one INT8 MMA tile covers every M in 1..8.
extern "C" __global__ void mlx_node_kquant_quantize_few(
    const nv_bfloat16* x, unsigned char* act, int M, int K) {
  const int units = K / 256;
  const int groups = units * 64;
  const int group = (blockIdx.x * blockDim.x + threadIdx.x) / 8;
  const int sub = threadIdx.x % 8;
  if (group >= groups) {
    return;
  }
  const int unit = group / 64;
  const int remainder = group % 64;
  const int row = remainder / 8;
  const int s = remainder % 8;
  float values[4];
  float amax = 0.0f;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int col = unit * 256 + s * 32 + sub * 4 + j;
    values[j] = row < M ? __bfloat162float(x[(size_t)row * K + col]) : 0.0f;
    amax = fmaxf(amax, fabsf(values[j]));
  }
#pragma unroll
  for (int shift = 1; shift < 8; shift <<= 1) {
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, shift, 8));
  }
  const float inverse = amax > 0.0f ? 127.0f / amax : 0.0f;
  int q[4];
  int qsum = 0;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    q[j] = amax > 0.0f ? static_cast<int>(roundf(values[j] * inverse)) : 0;
    qsum += q[j];
  }
#pragma unroll
  for (int shift = 1; shift < 8; shift <<= 1) {
    qsum += __shfl_xor_sync(0xffffffffu, qsum, shift, 8);
  }
  *reinterpret_cast<unsigned int*>(act + group * 32 + sub * 4) =
      static_cast<unsigned int>(q[0] & 0xff) |
      (static_cast<unsigned int>(q[1] & 0xff) << 8) |
      (static_cast<unsigned int>(q[2] & 0xff) << 16) |
      (static_cast<unsigned int>(q[3] & 0xff) << 24);
  float* scales = reinterpret_cast<float*>(act + units * 2048);
  float* sums = scales + groups;
  const float d = amax > 0.0f ? 1.0f / inverse : 0.0f;
  if (sub == 0) {
    scales[group] = d;
    sums[group] = d * static_cast<float>(qsum);
  }
}

// Sixteen-row variant for M in 9..16: packs two 8-row halves (rows 0..7 at
// act[0..units*2560), rows 8..15 at act[units*2560..2*units*2560)) using the
// exact same layout per half as mlx_node_kquant_quantize_few.
extern "C" __global__ void mlx_node_kquant_quantize_few_16(
    const nv_bfloat16* x, unsigned char* act, int M, int K) {
  const int units = K / 256;
  const int groups_per_half = units * 64;
  const int total_groups = groups_per_half * 2;
  const int group_all = (blockIdx.x * blockDim.x + threadIdx.x) / 8;
  const int sub = threadIdx.x % 8;
  if (group_all >= total_groups) {
    return;
  }
  const int half = group_all >= groups_per_half ? 1 : 0;
  const int group = half ? (group_all - groups_per_half) : group_all;
  const int unit = group / 64;
  const int remainder = group % 64;
  const int row = half * 8 + remainder / 8;
  const int s = remainder % 8;
  float values[4];
  float amax = 0.0f;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int col = unit * 256 + s * 32 + sub * 4 + j;
    values[j] = row < M ? __bfloat162float(x[(size_t)row * K + col]) : 0.0f;
    amax = fmaxf(amax, fabsf(values[j]));
  }
#pragma unroll
  for (int shift = 1; shift < 8; shift <<= 1) {
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, shift, 8));
  }
  const float inverse = amax > 0.0f ? 127.0f / amax : 0.0f;
  int q[4];
  int qsum = 0;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    q[j] = amax > 0.0f ? static_cast<int>(roundf(values[j] * inverse)) : 0;
    qsum += q[j];
  }
#pragma unroll
  for (int shift = 1; shift < 8; shift <<= 1) {
    qsum += __shfl_xor_sync(0xffffffffu, qsum, shift, 8);
  }
  unsigned char* act_half = act + (size_t)half * units * 2560;
  *reinterpret_cast<unsigned int*>(act_half + group * 32 + sub * 4) =
      static_cast<unsigned int>(q[0] & 0xff) |
      (static_cast<unsigned int>(q[1] & 0xff) << 8) |
      (static_cast<unsigned int>(q[2] & 0xff) << 16) |
      (static_cast<unsigned int>(q[3] & 0xff) << 24);
  float* scales = reinterpret_cast<float*>(act_half + units * 2048);
  float* sums = scales + groups_per_half;
  const float d = amax > 0.0f ? 1.0f / inverse : 0.0f;
  if (sub == 0) {
    scales[group] = d;
    sums[group] = d * static_cast<float>(qsum);
  }
}

// General N-half variant (num_halves in 1..4, covering M in 1..32):
// packs each 8-row half h at act[h * units * 2560 .. (h + 1) * units * 2560)
// using the exact same layout per half as mlx_node_kquant_quantize_few.
extern "C" __global__ void mlx_node_kquant_quantize_few_nh(
    const nv_bfloat16* x, unsigned char* act, int M, int K, int num_halves) {
  const int units = K / 256;
  const int groups_per_half = units * 64;
  const int total_groups = groups_per_half * num_halves;
  const int group_all = (blockIdx.x * blockDim.x + threadIdx.x) / 8;
  const int sub = threadIdx.x % 8;
  if (group_all >= total_groups) {
    return;
  }
  const int half = group_all / groups_per_half;
  const int group = group_all - half * groups_per_half;
  const int unit = group / 64;
  const int remainder = group % 64;
  const int row = half * 8 + remainder / 8;
  const int s = remainder % 8;
  float values[4];
  float amax = 0.0f;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int col = unit * 256 + s * 32 + sub * 4 + j;
    values[j] = row < M ? __bfloat162float(x[(size_t)row * K + col]) : 0.0f;
    amax = fmaxf(amax, fabsf(values[j]));
  }
#pragma unroll
  for (int shift = 1; shift < 8; shift <<= 1) {
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, shift, 8));
  }
  const float inverse = amax > 0.0f ? 127.0f / amax : 0.0f;
  int q[4];
  int qsum = 0;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    q[j] = amax > 0.0f ? static_cast<int>(roundf(values[j] * inverse)) : 0;
    qsum += q[j];
  }
#pragma unroll
  for (int shift = 1; shift < 8; shift <<= 1) {
    qsum += __shfl_xor_sync(0xffffffffu, qsum, shift, 8);
  }
  unsigned char* act_half = act + (size_t)half * units * 2560;
  *reinterpret_cast<unsigned int*>(act_half + group * 32 + sub * 4) =
      static_cast<unsigned int>(q[0] & 0xff) |
      (static_cast<unsigned int>(q[1] & 0xff) << 8) |
      (static_cast<unsigned int>(q[2] & 0xff) << 16) |
      (static_cast<unsigned int>(q[3] & 0xff) << 24);
  float* scales = reinterpret_cast<float*>(act_half + units * 2048);
  float* sums = scales + groups_per_half;
  const float d = amax > 0.0f ? 1.0f / inverse : 0.0f;
  if (sub == 0) {
    scales[group] = d;
    sums[group] = d * static_cast<float>(qsum);
  }
}

template <int mode>
__device__ __forceinline__ unsigned int kqf_unpack_four(unsigned int u) {
  if constexpr (mode == 0) {
    return (u & 0x0000000fu) | ((u & 0x000000f0u) << 4) |
        ((u & 0x00000f00u) << 8) | ((u & 0x0000f000u) << 12);
  } else if constexpr (mode == 3 || mode == 5) {
    // Decode four IQ4_NL/IQ4_XS indices with byte permutes.
    const unsigned int low = __byte_perm(0xbfad9881u, 0xf6eaddcfu, u);
    const unsigned int high = __byte_perm(0x26190d01u, 0x71594535u, u);
    return __byte_perm(low, high, 0x3210u | ((u & 0x8888u) >> 1));
  } else if constexpr (mode == 1) {
    return (u & 0x0000001fu) | ((u & 0x000003e0u) << 3) |
        ((u & 0x00007c00u) << 6) | ((u & 0x000f8000u) << 9);
  } else if constexpr (mode == 2) {
    const unsigned int v = (u & 0x0000003fu) | ((u & 0x00000fc0u) << 2) |
        ((u & 0x0003f000u) << 4) | ((u & 0x00fc0000u) << 6);
    const unsigned int neg = (~v) & 0x20202020u;
    return (v & 0x1f1f1f1fu) | neg | (neg << 1) | (neg << 2);
  } else {
    const unsigned int v = (u & 0x00000007u) | ((u & 0x00000038u) << 5) |
        ((u & 0x000001c0u) << 10) | ((u & 0x00000e00u) << 15);
    const unsigned int neg = (~v) & 0x04040404u;
    return (v & 0x03030303u) | (neg * 0x3fu);
  }
}

template <int mode>
__device__ __forceinline__ void kqf_load_pair(
    const unsigned int* seg, int t, unsigned int& out0, unsigned int& out1) {
  if constexpr (mode == 0 || mode == 3 || mode == 5) {
    const unsigned short* seg16 = reinterpret_cast<const unsigned short*>(seg);
    out0 = kqf_unpack_four<mode>(seg16[t]);
    out1 = kqf_unpack_four<mode>(seg16[4 + t]);
  } else if constexpr (mode == 1) {
    // Q5_K: 5 uint32 words (160 bits) per 32-weight segment.
    const int bit0 = t * 20;
    const int w0 = bit0 >> 5;
    const int sh0 = bit0 & 31;
    unsigned int u0 = seg[w0];
    if (sh0 > 12) {
      u0 = __funnelshift_r(u0, seg[w0 + 1], sh0);
    } else {
      u0 >>= sh0;
    }

    const int bit1 = 80 + t * 20;
    const int w1 = bit1 >> 5;
    const int sh1 = bit1 & 31;
    unsigned int u1 = seg[w1];
    if (sh1 > 12) {
      u1 = __funnelshift_r(u1, seg[w1 + 1], sh1);
    } else {
      u1 >>= sh1;
    }
    out0 = kqf_unpack_four<1>(u0);
    out1 = kqf_unpack_four<1>(u1);
  }
}

template <int mode>
__device__ __forceinline__ unsigned int kqf_load_k16(
    const unsigned int* seg, int kh, int t) {
  if constexpr (mode == 2) {
    // Q6_K: 6 uint32 words (192 bits) per 32-weight segment.
    const int bit = kh * 96 + t * 24;
    const int wi = bit >> 5;
    const int sh = bit & 31;
    unsigned int u = seg[wi];
    if (sh > 8) {
      u = __funnelshift_r(u, seg[wi + 1], sh);
    } else {
      u >>= sh;
    }
    return kqf_unpack_four<2>(u);
  } else {
    // Q3_K: 3 uint32 words (96 bits) per 32-weight segment.
    const int bit = kh * 48 + t * 12;
    const int wi = bit >> 5;
    const int sh = bit & 31;
    unsigned int u = seg[wi];
    if (sh > 20) {
      u = __funnelshift_r(u, seg[wi + 1], sh);
    } else {
      u >>= sh;
    }
    return kqf_unpack_four<4>(u);
  }
}

__device__ __forceinline__ void kqf_cp_async16(void* smem_ptr, const void* glob_ptr) {
  unsigned int smem_addr = static_cast<unsigned int>(__cvta_generic_to_shared(smem_ptr));
  asm volatile(
      "cp.async.cg.shared.global [%0], [%1], 16;\n"
      :: "r"(smem_addr), "l"(glob_ptr) : "memory");
}

__device__ __forceinline__ void kqf_cp_commit() {
  asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N_WAIT>
__device__ __forceinline__ void kqf_cp_wait() {
  asm volatile("cp.async.wait_group %0;\n" :: "n"(N_WAIT) : "memory");
}

__device__ __forceinline__ void kqf_mma_k16(
    const unsigned int a0, const unsigned int a1, const unsigned int b,
    int& c0, int& c1, int& c2, int& c3) {
  asm("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 "
      "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};"
      : "+r"(c0), "+r"(c1), "+r"(c2), "+r"(c3)
      : "r"(a0), "r"(a1), "r"(b));
}

__device__ __forceinline__ void kqf_mma(
    const unsigned int a0, const unsigned int a1, const unsigned int a2,
    const unsigned int a3, const unsigned int b0, const unsigned int b1,
    int& c0, int& c1, int& c2, int& c3) {
  asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
      : "+r"(c0), "+r"(c1), "+r"(c2), "+r"(c3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
)cuda"
R"cuda(
// Warps split 256-value units. Each warp evaluates a 16-row by (NUM_HALVES*8)-row
// (NUM_HALVES in 1..4 covering M in 1..32) INT8 MMA tile, reusing unpacked weight
// registers across all NUM_HALVES 8-row activation halves with zero extra weight
// DRAM traffic. For tiled=true (Tiled64), weights stream into 2-stage double-
// buffered SMEM via coalesced 128-bit L2-bypassing cp.async.cg.shared.global DMA.
// Modes: 0=Q4_K, 1=Q5_K, 2=Q6_K, 3=IQ4_XS, 4=Q3_K, 5=IQ4_NL.
template <int mode, bool tiled = false, int NUM_WARPS = 4, int NUM_HALVES = 1, bool IS_UNIFORM = false>
__global__ __launch_bounds__(
    NUM_WARPS * 32,
    NUM_WARPS <= 4 ? ((NUM_HALVES >= 3 || (NUM_HALVES == 2 && (mode == 2 || mode == 3 || mode == 4))) ? 3 : 4)
                   : (NUM_WARPS >= 12 ? 1 : 2))
void mlx_node_kquant_matmul_few(
    const unsigned int* __restrict__ w,
    const unsigned char* __restrict__ scales,
    const unsigned char* __restrict__ biases,
    const unsigned char* __restrict__ act,
    nv_bfloat16* __restrict__ out, int M, int N, int K) {
  constexpr bool UNIFORM_Q4K = (mode == 0 && tiled && IS_UNIFORM);
  const int lane = threadIdx.x;
  const int warp = threadIdx.y;
  const int t = lane % 4;
  const int g = lane / 4;
  const int row0 = blockIdx.x * 16;
  const int rows[2] = {min(row0 + g, N - 1), min(row0 + g + 8, N - 1)};
  const int units = K / 256;
  const int units32 = K / 32;
  constexpr int bits = mode == 1 ? 5 : (mode == 2 ? 6 : (mode == 4 ? 3 : 4));
  constexpr int V4 = bits * 2; // 16-byte vectors per 256-weight unit (8, 10, 12, 6)
  constexpr int SEG_V4 = bits * 4; // 16-byte vectors per 16-row Tiled64 segment (12..24)
  constexpr int sc_unit_bytes = mode == 3 ? 8 : 16;
  constexpr int b_unit_entries = (mode == 0 || mode == 1) ? 2 : 1;
  constexpr int M_COLS = NUM_HALVES * 8;

  // Shared memory:
  // - tiled=true double-buffers one 16-row segment via cp.async.cg (<= 6 KB for 8 warps).
  // - tiled=false pads row-major tile stride to V4+1 to avoid 8-way bank conflicts.
  union SharedBuf {
    uint4 t64_seg[2][NUM_WARPS][tiled ? SEG_V4 : 1];
    uint4 w_tile[NUM_WARPS][tiled ? 1 : 16][tiled ? 1 : (V4 + 1)];
    float partials[NUM_WARPS * 16 * M_COLS];
  };
  __shared__ SharedBuf smem;

  const int tile_id = row0 / 64;
  const int base_in_tile = row0 % 64;
  const int tile_ids[2] = {rows[0] / 64, rows[1] / 64};
  const int in_tile[2] = {rows[0] % 64, rows[1] % 64};
  const float* act_scales = reinterpret_cast<const float*>(act + units * 2048);
  const float* act_sums = act_scales + units * 64;
  const size_t act_half_u32 = static_cast<size_t>(units) * 640; // 2560 bytes / 4
  const size_t row_w_stride_u4 = (size_t)units * V4;
  const uint4* w_u4 = reinterpret_cast<const uint4*>(w);

  float total[NUM_HALVES][4];
#pragma unroll
  for (int h = 0; h < NUM_HALVES; ++h) {
    total[h][0] = 0.0f;
    total[h][1] = 0.0f;
    total[h][2] = 0.0f;
    total[h][3] = 0.0f;
  }

  for (int unit = warp; unit < units; unit += NUM_WARPS) {
    if constexpr (!tiled) {
      // Coalesced 128-bit streaming load of 16 rows for this unit into shared memory.
      const size_t unit_off_u4 = (size_t)unit * V4;
      if constexpr (V4 == 8) {
        const int r_in = lane >> 3;
        const int c_in = lane & 7;
#pragma unroll
        for (int rb = 0; rb < 16; rb += 4) {
          const int r = rb + r_in;
          const int rr = min(row0 + r, N - 1);
          smem.w_tile[warp][r][c_in] =
              w_u4[(size_t)rr * row_w_stride_u4 + unit_off_u4 + c_in];
        }
      } else {
        constexpr int total_v4 = 16 * V4;
#pragma unroll
        for (int idx = lane; idx < total_v4; idx += 32) {
          const int r = idx / V4;
          const int c = idx % V4;
          const int rr = min(row0 + r, N - 1);
          smem.w_tile[warp][r][c] =
              w_u4[(size_t)rr * row_w_stride_u4 + unit_off_u4 + c];
        }
      }
      __syncwarp();
    }

    float dot[NUM_HALVES][4];
#pragma unroll
    for (int h = 0; h < NUM_HALVES; ++h) {
      dot[h][0] = 0.0f;
      dot[h][1] = 0.0f;
      dot[h][2] = 0.0f;
      dot[h][3] = 0.0f;
    }

    uint4 sc_vec[2];
    uint2 sc_vec8[2];
    if constexpr (mode != 5 && !UNIFORM_Q4K) {
      const unsigned char* sc_base[2] = {
          scales + (tiled
              ? (((size_t)tile_ids[0] * units + unit) * 64 + in_tile[0]) * sc_unit_bytes
              : ((size_t)rows[0] * units + unit) * sc_unit_bytes),
          scales + (tiled
              ? (((size_t)tile_ids[1] * units + unit) * 64 + in_tile[1]) * sc_unit_bytes
              : ((size_t)rows[1] * units + unit) * sc_unit_bytes)};
      if constexpr (sc_unit_bytes == 16) {
        sc_vec[0] = *reinterpret_cast<const uint4*>(sc_base[0]);
        sc_vec[1] = *reinterpret_cast<const uint4*>(sc_base[1]);
      } else {
        sc_vec8[0] = *reinterpret_cast<const uint2*>(sc_base[0]);
        sc_vec8[1] = *reinterpret_cast<const uint2*>(sc_base[1]);
      }
    }

    const unsigned int* w_base[2] = {
        tiled ? nullptr : reinterpret_cast<const unsigned int*>(smem.w_tile[warp][g]),
        tiled ? nullptr : reinterpret_cast<const unsigned int*>(smem.w_tile[warp][g + 8])};

    if constexpr (tiled) {
      // Prime cp.async stage 0 for segment s = 0.
      if (lane < SEG_V4) {
        const uint4* seg_u4 = reinterpret_cast<const uint4*>(
            w + (((size_t)tile_id * units32 + unit * 8) * 64 + base_in_tile) * bits);
        kqf_cp_async16(&smem.t64_seg[0][warp][lane], seg_u4 + lane);
      }
      kqf_cp_commit();
    }

#pragma unroll
    for (int s = 0; s < 8; ++s) {
      const unsigned int* seg0;
      const unsigned int* seg1;
      if constexpr (tiled) {
        const int cur = s & 1;
        const int nxt = cur ^ 1;
        if (s + 1 < 8) {
          if (lane < SEG_V4) {
            const uint4* nxt_u4 = reinterpret_cast<const uint4*>(
                w + (((size_t)tile_id * units32 + unit * 8 + s + 1) * 64 + base_in_tile) * bits);
            kqf_cp_async16(&smem.t64_seg[nxt][warp][lane], nxt_u4 + lane);
          }
          kqf_cp_commit();
          kqf_cp_wait<1>();
        } else {
          kqf_cp_wait<0>();
        }
        __syncwarp();
        const unsigned int* seg_smem =
            reinterpret_cast<const unsigned int*>(smem.t64_seg[cur][warp]);
        seg0 = seg_smem + g * bits;
        seg1 = seg_smem + (g + 8) * bits;
      } else {
        seg0 = w_base[0] + s * bits;
        seg1 = w_base[1] + s * bits;
      }
      const unsigned int* q32_lo =
          reinterpret_cast<const unsigned int*>(act + (unit * 64 + g * 8 + s) * 32);
      const int sc_idx0 = unit * 64 + (2 * t) * 8 + s;
      const int sc_idx1 = unit * 64 + (2 * t + 1) * 8 + s;
      if constexpr (mode == 2 || mode == 4) {
        const unsigned int sc_w0 = (s < 2) ? sc_vec[0].x : (s < 4 ? sc_vec[0].y : (s < 6 ? sc_vec[0].z : sc_vec[0].w));
        const unsigned int sc_w1 = (s < 2) ? sc_vec[1].x : (s < 4 ? sc_vec[1].y : (s < 6 ? sc_vec[1].z : sc_vec[1].w));
        const int shift_base = (s & 1) * 16;
#pragma unroll
        for (int kh = 0; kh < 2; ++kh) {
          const unsigned int a0 = kqf_load_k16<mode>(seg0, kh, t);
          const unsigned int a1 = kqf_load_k16<mode>(seg1, kh, t);
          const int ws0 = static_cast<signed char>((sc_w0 >> (shift_base + kh * 8)) & 0xff);
          const int ws1 = static_cast<signed char>((sc_w1 >> (shift_base + kh * 8)) & 0xff);
#pragma unroll
          for (int h = 0; h < NUM_HALVES; ++h) {
            const size_t h_off = static_cast<size_t>(h) * act_half_u32;
            int c0 = 0, c1 = 0, c2 = 0, c3 = 0;
            kqf_mma_k16(a0, a1, q32_lo[h_off + kh * 4 + t], c0, c1, c2, c3);
            const float ad0 = act_scales[h_off + sc_idx0];
            const float ad1 = act_scales[h_off + sc_idx1];
            dot[h][0] += ad0 * static_cast<float>(c0 * ws0);
            dot[h][1] += ad1 * static_cast<float>(c1 * ws0);
            dot[h][2] += ad0 * static_cast<float>(c2 * ws1);
            dot[h][3] += ad1 * static_cast<float>(c3 * ws1);
          }
        }
      } else {
        unsigned int a0, a1, a2, a3;
        kqf_load_pair<mode>(seg0, t, a0, a2);
        kqf_load_pair<mode>(seg1, t, a1, a3);
        if constexpr (mode == 5) {
          const size_t idx0 = tiled
              ? (((size_t)tile_ids[0] * units32 + unit * 8 + s) * 64 + in_tile[0])
              : ((size_t)rows[0] * units32 + unit * 8 + s);
          const size_t idx1 = tiled
              ? (((size_t)tile_ids[1] * units32 + unit * 8 + s) * 64 + in_tile[1])
              : ((size_t)rows[1] * units32 + unit * 8 + s);
          const unsigned short* biases_u16 =
              reinterpret_cast<const unsigned short*>(biases);
          const float ds0 = __half2float(__ushort_as_half(biases_u16[idx0])) *
              static_cast<float>(static_cast<signed char>(scales[idx0]));
          const float ds1 = __half2float(__ushort_as_half(biases_u16[idx1])) *
              static_cast<float>(static_cast<signed char>(scales[idx1]));
#pragma unroll
          for (int h = 0; h < NUM_HALVES; ++h) {
            const size_t h_off = static_cast<size_t>(h) * act_half_u32;
            const unsigned int* q32_h = q32_lo + h_off;
            int c0 = 0, c1 = 0, c2 = 0, c3 = 0;
            kqf_mma(a0, a1, a2, a3, q32_h[t], q32_h[4 + t], c0, c1, c2, c3);
            const float ad0 = act_scales[h_off + sc_idx0];
            const float ad1 = act_scales[h_off + sc_idx1];
            total[h][0] += ad0 * ds0 * static_cast<float>(c0);
            total[h][1] += ad1 * ds0 * static_cast<float>(c1);
            total[h][2] += ad0 * ds1 * static_cast<float>(c2);
            total[h][3] += ad1 * ds1 * static_cast<float>(c3);
          }
        } else if constexpr (mode == 3) {
          const unsigned int sw0 = s < 4 ? sc_vec8[0].x : sc_vec8[0].y;
          const unsigned int sw1 = s < 4 ? sc_vec8[1].x : sc_vec8[1].y;
          const int sh = (s & 3) * 8;
          const int ws0 = static_cast<signed char>((sw0 >> sh) & 0xff);
          const int ws1 = static_cast<signed char>((sw1 >> sh) & 0xff);
#pragma unroll
          for (int h = 0; h < NUM_HALVES; ++h) {
            const size_t h_off = static_cast<size_t>(h) * act_half_u32;
            const unsigned int* q32_h = q32_lo + h_off;
            int c0 = 0, c1 = 0, c2 = 0, c3 = 0;
            kqf_mma(a0, a1, a2, a3, q32_h[t], q32_h[4 + t], c0, c1, c2, c3);
            const float ad0 = act_scales[h_off + sc_idx0];
            const float ad1 = act_scales[h_off + sc_idx1];
            dot[h][0] += ad0 * static_cast<float>(c0 * ws0);
            dot[h][1] += ad1 * static_cast<float>(c1 * ws0);
            dot[h][2] += ad0 * static_cast<float>(c2 * ws1);
            dot[h][3] += ad1 * static_cast<float>(c3 * ws1);
          }
        } else if constexpr (UNIFORM_Q4K) {
          // Uniform Q4_KU: sub-block scale is pre-baked into float2 biases.x.
#pragma unroll
          for (int h = 0; h < NUM_HALVES; ++h) {
            const size_t h_off = static_cast<size_t>(h) * act_half_u32;
            const unsigned int* q32_h = q32_lo + h_off;
            int c0 = 0, c1 = 0, c2 = 0, c3 = 0;
            kqf_mma(a0, a1, a2, a3, q32_h[t], q32_h[4 + t], c0, c1, c2, c3);
            const float ad0 = act_scales[h_off + sc_idx0];
            const float ad1 = act_scales[h_off + sc_idx1];
            dot[h][0] = fmaf(ad0, static_cast<float>(c0), dot[h][0]);
            dot[h][1] = fmaf(ad1, static_cast<float>(c1), dot[h][1]);
            dot[h][2] = fmaf(ad0, static_cast<float>(c2), dot[h][2]);
            dot[h][3] = fmaf(ad1, static_cast<float>(c3), dot[h][3]);
          }
        } else {
          // Q4_K / Q5_K: compute dot products here; min_sum is deferred after the
          // MMA loop to free live float registers and avoid spills.
          const unsigned int sw0 = (s < 2) ? sc_vec[0].x : (s < 4 ? sc_vec[0].y : (s < 6 ? sc_vec[0].z : sc_vec[0].w));
          const unsigned int sw1 = (s < 2) ? sc_vec[1].x : (s < 4 ? sc_vec[1].y : (s < 6 ? sc_vec[1].z : sc_vec[1].w));
          const int sh = (s & 1) * 16;
          const int ws0 = (sw0 >> sh) & 0xff;
          const int ws1 = (sw1 >> sh) & 0xff;
#pragma unroll
          for (int h = 0; h < NUM_HALVES; ++h) {
            const size_t h_off = static_cast<size_t>(h) * act_half_u32;
            const unsigned int* q32_h = q32_lo + h_off;
            int c0 = 0, c1 = 0, c2 = 0, c3 = 0;
            kqf_mma(a0, a1, a2, a3, q32_h[t], q32_h[4 + t], c0, c1, c2, c3);
            const float ad0 = act_scales[h_off + sc_idx0];
            const float ad1 = act_scales[h_off + sc_idx1];
            dot[h][0] += ad0 * static_cast<float>(c0 * ws0);
            dot[h][1] += ad1 * static_cast<float>(c1 * ws0);
            dot[h][2] += ad0 * static_cast<float>(c2 * ws1);
            dot[h][3] += ad1 * static_cast<float>(c3 * ws1);
          }
        }
      }
    }
)cuda"
R"cuda(
    if constexpr (UNIFORM_Q4K) {
      float xsum[NUM_HALVES][2];
#pragma unroll
      for (int h = 0; h < NUM_HALVES; ++h) {
        xsum[h][0] = 0.0f;
        xsum[h][1] = 0.0f;
      }
#pragma unroll
      for (int s = 0; s < 8; ++s) {
        const int sc_idx0 = unit * 64 + (2 * t) * 8 + s;
        const int sc_idx1 = unit * 64 + (2 * t + 1) * 8 + s;
#pragma unroll
        for (int h = 0; h < NUM_HALVES; ++h) {
          const size_t h_off = static_cast<size_t>(h) * act_half_u32;
          xsum[h][0] += act_sums[h_off + sc_idx0];
          xsum[h][1] += act_sums[h_off + sc_idx1];
        }
      }
#pragma unroll
      for (int r = 0; r < 2; ++r) {
        const size_t sb_idx =
            ((size_t)tile_ids[r] * units + unit) * 64 + in_tile[r];
        const float2 bf =
            *reinterpret_cast<const float2*>(biases + sb_idx * 8);
#pragma unroll
        for (int h = 0; h < NUM_HALVES; ++h) {
          total[h][r * 2 + 0] =
              fmaf(bf.x, dot[h][r * 2 + 0], fmaf(bf.y, xsum[h][0], total[h][r * 2 + 0]));
          total[h][r * 2 + 1] =
              fmaf(bf.x, dot[h][r * 2 + 1], fmaf(bf.y, xsum[h][1], total[h][r * 2 + 1]));
        }
      }
    } else if constexpr (mode != 5) {
      float min_sum[NUM_HALVES][4];
#pragma unroll
      for (int h = 0; h < NUM_HALVES; ++h) {
        min_sum[h][0] = 0.0f;
        min_sum[h][1] = 0.0f;
        min_sum[h][2] = 0.0f;
        min_sum[h][3] = 0.0f;
      }
      if constexpr (mode == 0 || mode == 1) {
#pragma unroll
        for (int s = 0; s < 8; ++s) {
          const int sc_idx0 = unit * 64 + (2 * t) * 8 + s;
          const int sc_idx1 = unit * 64 + (2 * t + 1) * 8 + s;
          const unsigned int sw0 = (s < 2) ? sc_vec[0].x : (s < 4 ? sc_vec[0].y : (s < 6 ? sc_vec[0].z : sc_vec[0].w));
          const unsigned int sw1 = (s < 2) ? sc_vec[1].x : (s < 4 ? sc_vec[1].y : (s < 6 ? sc_vec[1].z : sc_vec[1].w));
          const int sh = (s & 1) * 16 + 8;
          const float wm0 = static_cast<float>((sw0 >> sh) & 0xff);
          const float wm1 = static_cast<float>((sw1 >> sh) & 0xff);
#pragma unroll
          for (int h = 0; h < NUM_HALVES; ++h) {
            const size_t h_off = static_cast<size_t>(h) * act_half_u32;
            const float as0 = act_sums[h_off + sc_idx0];
            const float as1 = act_sums[h_off + sc_idx1];
            min_sum[h][0] += as0 * wm0;
            min_sum[h][1] += as1 * wm0;
            min_sum[h][2] += as0 * wm1;
            min_sum[h][3] += as1 * wm1;
          }
        }
      }
      const unsigned short* biases_u16 =
          reinterpret_cast<const unsigned short*>(biases);
      for (int r = 0; r < 2; ++r) {
        const size_t bias_index = tiled
            ? (((size_t)tile_ids[r] * units + unit) * 64 + in_tile[r]) * b_unit_entries
            : ((size_t)rows[r] * units + unit) * b_unit_entries;
        const float d = __half2float(__ushort_as_half(biases_u16[bias_index]));
        if constexpr (mode == 0 || mode == 1) {
          const float dmin = __half2float(__ushort_as_half(biases_u16[bias_index + 1]));
#pragma unroll
          for (int h = 0; h < NUM_HALVES; ++h) {
            total[h][r * 2 + 0] += d * dot[h][r * 2 + 0] - dmin * min_sum[h][r * 2 + 0];
            total[h][r * 2 + 1] += d * dot[h][r * 2 + 1] - dmin * min_sum[h][r * 2 + 1];
          }
        } else {
#pragma unroll
          for (int h = 0; h < NUM_HALVES; ++h) {
            total[h][r * 2 + 0] += d * dot[h][r * 2 + 0];
            total[h][r * 2 + 1] += d * dot[h][r * 2 + 1];
          }
        }
      }
    }
  }

  __syncthreads();
  const int columns[2] = {2 * t, 2 * t + 1};
  for (int r = 0; r < 2; ++r) {
    const int row = g + r * 8;
    for (int half = 0; half < 2; ++half) {
#pragma unroll
      for (int h = 0; h < NUM_HALVES; ++h) {
        smem.partials[(warp * 16 + row) * M_COLS + h * 8 + columns[half]] =
            total[h][r * 2 + half];
      }
    }
  }
  __syncthreads();
  const int flat = warp * 32 + lane;
  constexpr int total_out = 16 * M_COLS;
#pragma unroll
  for (int idx = flat; idx < total_out; idx += NUM_WARPS * 32) {
    // Coalesced output stores: 16 adjacent threads write contiguous rows of row0..row0+15.
    const int column = idx >> 4;
    const int row = idx & 15;
    if (row0 + row < N && column < M) {
      float value = 0.0f;
#pragma unroll
      for (int ww = 0; ww < NUM_WARPS; ++ww) {
        value += smem.partials[(ww * 16 + row) * M_COLS + column];
      }
      out[(size_t)column * N + row0 + row] = __float2bfloat16(value);
    }
  }
}
)cuda"
R"cuda(
// ============================================================================
// Single-Launch Direct BF16 Q4_K Tiled64 GEMV (M in 1..4, K % 256 == 0, N % 64 == 0)
//   - Grid: dim3(N / 32), Block: dim3(32, K_WARPS) (K_WARPS in {4, 8})
//   - 32 lanes = 32 contiguous output rows in a Tiled64 tile -> 100% coalesced
//     512-byte streaming (__ldcs) weight loads, zero SMEM weight staging.
//   - Warps split units32 = K / 32 evenly (always divisible by 8) -> 0.0% warp
//     tail idle for every K % 256 == 0 (K=4096, K=6656, K=19968).
//   - Zero quantize_few launch, zero act scratch buffer, zero 8-row padding.
// ============================================================================
template <int M_TILE, int K_WARPS, bool IS_UNIFORM = false>
__global__ __launch_bounds__(K_WARPS * 32, 4)
void mlx_node_kquant_q4k_t64_gemv_bf16(
    const unsigned int* __restrict__ w,
    const unsigned char* __restrict__ scales,
    const unsigned char* __restrict__ biases,
    const nv_bfloat16* __restrict__ x,
    nv_bfloat16* __restrict__ out,
    int N, int K) {
  const int lane = static_cast<int>(threadIdx.x);
  const int warp = static_cast<int>(threadIdx.y);
  const int subtile = static_cast<int>(blockIdx.x);
  const int tile_id = subtile >> 1;
  const int r_in_tile = ((subtile & 1) << 5) + lane;
  const int n_out = subtile * 32 + lane;
  const int units = K >> 8;
  const int units32 = K >> 5;
  const int segs_per_warp = units32 / K_WARPS;
  const int g_start = warp * segs_per_warp;
  const int g_end = g_start + segs_per_warp;

  const uint4* w_u4 = reinterpret_cast<const uint4*>(w);
  float acc[M_TILE];
#pragma unroll
  for (int m = 0; m < M_TILE; ++m) {
    acc[m] = 0.0f;
  }

  int cur_unit = -1;
  uint4 sc_vec = make_uint4(0u, 0u, 0u, 0u);
  float d = 0.0f;
  float dmin = 0.0f;

  for (int g = g_start; g < g_end; ++g) {
    const int unit = g >> 3;
    const int s = g & 7;
    if (unit != cur_unit) {
      cur_unit = unit;
      const size_t sb_idx =
          (static_cast<size_t>(tile_id) * units + unit) * 64 + r_in_tile;
      if constexpr (IS_UNIFORM) {
        const float2 bf =
            *reinterpret_cast<const float2*>(biases + sb_idx * 8);
        d = bf.x;
        dmin = bf.y;
      } else {
        sc_vec = *reinterpret_cast<const uint4*>(scales + sb_idx * 16);
        const unsigned int bi_raw =
            *reinterpret_cast<const unsigned int*>(biases + sb_idx * 4);
        const float2 f2 =
            __half22float2(*reinterpret_cast<const __half2*>(&bi_raw));
        d = f2.x;
        dmin = f2.y;
      }
    }

    float eff_sc, eff_m;
    if constexpr (IS_UNIFORM) {
      eff_sc = d;
      eff_m = dmin;
    } else {
      const unsigned int sw =
          (s < 2) ? sc_vec.x : (s < 4 ? sc_vec.y : (s < 6 ? sc_vec.z : sc_vec.w));
      const int sh = (s & 1) * 16;
      eff_sc = d * static_cast<float>((sw >> sh) & 0xffu);
      eff_m = -dmin * static_cast<float>((sw >> (sh + 8)) & 0xffu);
    }

    const uint4 wq = __ldcs(
        w_u4 + (static_cast<size_t>(tile_id) * units32 + g) * 64 + r_in_tile);
    const unsigned int words[4] = {wq.x, wq.y, wq.z, wq.w};

    float seg_dot[M_TILE];
    float seg_xsum[M_TILE];
#pragma unroll
    for (int m = 0; m < M_TILE; ++m) {
      seg_dot[m] = 0.0f;
      seg_xsum[m] = 0.0f;
    }

#pragma unroll
    for (int wi = 0; wi < 4; ++wi) {
      const unsigned int wd = words[wi];
      const float q0 = static_cast<float>(wd & 0xfu);
      const float q1 = static_cast<float>((wd >> 4) & 0xfu);
      const float q2 = static_cast<float>((wd >> 8) & 0xfu);
      const float q3 = static_cast<float>((wd >> 12) & 0xfu);
      const float q4 = static_cast<float>((wd >> 16) & 0xfu);
      const float q5 = static_cast<float>((wd >> 20) & 0xfu);
      const float q6 = static_cast<float>((wd >> 24) & 0xfu);
      const float q7 = static_cast<float>((wd >> 28) & 0xfu);
      const size_t k_off = static_cast<size_t>(g) * 32 + wi * 8;
#pragma unroll
      for (int m = 0; m < M_TILE; ++m) {
        const uint4 xv = *reinterpret_cast<const uint4*>(
            x + static_cast<size_t>(m) * K + k_off);
        const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
        const float2 f0 = __bfloat1622float2(xp[0]);
        const float2 f1 = __bfloat1622float2(xp[1]);
        const float2 f2 = __bfloat1622float2(xp[2]);
        const float2 f3 = __bfloat1622float2(xp[3]);
        seg_dot[m] = fmaf(q0, f0.x, seg_dot[m]);
        seg_dot[m] = fmaf(q1, f0.y, seg_dot[m]);
        seg_dot[m] = fmaf(q2, f1.x, seg_dot[m]);
        seg_dot[m] = fmaf(q3, f1.y, seg_dot[m]);
        seg_dot[m] = fmaf(q4, f2.x, seg_dot[m]);
        seg_dot[m] = fmaf(q5, f2.y, seg_dot[m]);
        seg_dot[m] = fmaf(q6, f3.x, seg_dot[m]);
        seg_dot[m] = fmaf(q7, f3.y, seg_dot[m]);
        seg_xsum[m] +=
            ((f0.x + f0.y) + (f1.x + f1.y)) + ((f2.x + f2.y) + (f3.x + f3.y));
      }
    }

#pragma unroll
    for (int m = 0; m < M_TILE; ++m) {
      acc[m] = fmaf(eff_sc, seg_dot[m], fmaf(eff_m, seg_xsum[m], acc[m]));
    }
  }

  __shared__ float smem[K_WARPS][M_TILE][32];
#pragma unroll
  for (int m = 0; m < M_TILE; ++m) {
    smem[warp][m][lane] = acc[m];
  }
  __syncthreads();

  if (warp < M_TILE) {
    float sum = 0.0f;
#pragma unroll
    for (int ww = 0; ww < K_WARPS; ++ww) {
      sum += smem[ww][warp][lane];
    }
    out[static_cast<size_t>(warp) * N + n_out] = __float2bfloat16(sum);
  }
}
)cuda"
R"cuda(
// ============================================================================
// Zero-DRAM Q4_K Tiled64 Softcapped Argmax LM Head (M in 1..32, K % 256 == 0)
//   - Supports both standard Q4_K Tiled64 (IS_UNIFORM=false: uint8 scales +
//     fp16 (d, dmin) biases) and uniform Q4_KU Tiled64 (IS_UNIFORM=true:
//     fp32 (scale, bias) biases).
//   - M in 1..4: persistent direct BF16 GEMV argmax (32 rows/subtile, 0% warp idle).
//   - M in 5..32: persistent BF16 Tensor Core m16n8k16.f32.bf16 argmax (16 rows/tile,
//     cp.async.cg double-buffered weights shared across all M rows, 0% warp idle).
//   - NaN-safe total-order uint32 key + lowest-index deterministic tie-breaking.
// ============================================================================
__device__ __forceinline__ float kqf_apply_softcap(float x, float cap) {
  if (cap <= 0.0f) {
    return x;
  }
  const unsigned int ux = __float_as_uint(x);
  const unsigned int mag = ux & 0x7FFFFFFFu;
  if (mag > 0x7F800000u) {
    return x;
  }
  float scaled;
  if (mag == 0x7F800000u) {
    scaled = (ux & 0x80000000u) ? -20.0f : 20.0f;
  } else {
    const float ratio = __fdiv_rn(x, cap);
    scaled = fminf(fmaxf(ratio, -20.0f), 20.0f);
  }
  return __fmul_rn(cap, tanhf(scaled));
}

__device__ __forceinline__ unsigned int kqf_argmax_float_key(float v) {
  const unsigned int u = __float_as_uint(v);
  const unsigned int mag = u & 0x7FFFFFFFu;
  if (mag > 0x7F800000u) {
    return 0xFFFFFFFFu;
  }
  return (u & 0x80000000u) ? (0x80000000u - mag) : (0x80000000u + mag);
}

__device__ __forceinline__ void kqf_argmax_key_update(
    unsigned int& best_k, int& best_i, unsigned int cand_k, int cand_i) {
  if (cand_i >= 0 &&
      (best_i < 0 || cand_k > best_k ||
       (cand_k == best_k && cand_i < best_i))) {
    best_k = cand_k;
    best_i = cand_i;
  }
}

__device__ __forceinline__ unsigned int kqf_q4k_unpack_bf16x2(unsigned char b) {
  const unsigned int ub = static_cast<unsigned int>(b);
  const unsigned int raw =
      0x43004300u | (ub & 0x0fu) | ((ub & 0xf0u) << 12);
  const unsigned int magic_u = 0x43004300u;
  const __nv_bfloat162 v = __hsub2(
      *reinterpret_cast<const __nv_bfloat162*>(&raw),
      *reinterpret_cast<const __nv_bfloat162*>(&magic_u));
  return *reinterpret_cast<const unsigned int*>(&v);
}

__device__ __forceinline__ void kqf_mma_m16n8k16_bf16(
    float& d0, float& d1, float& d2, float& d3,
    unsigned int a0, unsigned int a1, unsigned int a2, unsigned int a3,
    unsigned int b0, unsigned int b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

template <int M_TILE, bool IS_UNIFORM>
__device__ __forceinline__ void kqf_q4k_t64_gemv_kloop(
    const uint4* __restrict__ w_u4,
    const unsigned char* __restrict__ scales,
    const unsigned char* __restrict__ biases,
    const nv_bfloat16* __restrict__ x,
    int tile_id,
    int r_in_tile,
    int units,
    int units32,
    int g_start,
    int g_end,
    int K,
    float (&acc)[M_TILE]) {
#pragma unroll
  for (int m = 0; m < M_TILE; ++m) {
    acc[m] = 0.0f;
  }

  int cur_unit = -1;
  uint4 sc_vec = make_uint4(0u, 0u, 0u, 0u);
  float d = 0.0f;
  float dmin = 0.0f;

  for (int g = g_start; g < g_end; ++g) {
    const int unit = g >> 3;
    const int s = g & 7;
    if (unit != cur_unit) {
      cur_unit = unit;
      const size_t sb_idx =
          (static_cast<size_t>(tile_id) * units + unit) * 64 + r_in_tile;
      if constexpr (IS_UNIFORM) {
        const float2 bf =
            *reinterpret_cast<const float2*>(biases + sb_idx * 8);
        d = bf.x;
        dmin = bf.y;
      } else {
        sc_vec = *reinterpret_cast<const uint4*>(scales + sb_idx * 16);
        const unsigned int bi_raw =
            *reinterpret_cast<const unsigned int*>(biases + sb_idx * 4);
        const float2 f2 =
            __half22float2(*reinterpret_cast<const __half2*>(&bi_raw));
        d = f2.x;
        dmin = f2.y;
      }
    }

    float eff_sc, eff_m;
    if constexpr (IS_UNIFORM) {
      eff_sc = d;
      eff_m = dmin;
    } else {
      const unsigned int sw =
          (s < 2) ? sc_vec.x : (s < 4 ? sc_vec.y : (s < 6 ? sc_vec.z : sc_vec.w));
      const int sh = (s & 1) * 16;
      eff_sc = d * static_cast<float>((sw >> sh) & 0xffu);
      eff_m = -dmin * static_cast<float>((sw >> (sh + 8)) & 0xffu);
    }

    const uint4 wq = __ldcs(
        w_u4 + (static_cast<size_t>(tile_id) * units32 + g) * 64 + r_in_tile);
    const unsigned int words[4] = {wq.x, wq.y, wq.z, wq.w};

    float seg_dot[M_TILE];
    float seg_xsum[M_TILE];
#pragma unroll
    for (int m = 0; m < M_TILE; ++m) {
      seg_dot[m] = 0.0f;
      seg_xsum[m] = 0.0f;
    }

#pragma unroll
    for (int wi = 0; wi < 4; ++wi) {
      const unsigned int wd = words[wi];
      const float q0 = static_cast<float>(wd & 0xfu);
      const float q1 = static_cast<float>((wd >> 4) & 0xfu);
      const float q2 = static_cast<float>((wd >> 8) & 0xfu);
      const float q3 = static_cast<float>((wd >> 12) & 0xfu);
      const float q4 = static_cast<float>((wd >> 16) & 0xfu);
      const float q5 = static_cast<float>((wd >> 20) & 0xfu);
      const float q6 = static_cast<float>((wd >> 24) & 0xfu);
      const float q7 = static_cast<float>((wd >> 28) & 0xfu);
      const size_t k_off = static_cast<size_t>(g) * 32 + wi * 8;
#pragma unroll
      for (int m = 0; m < M_TILE; ++m) {
        const uint4 xv = *reinterpret_cast<const uint4*>(
            x + static_cast<size_t>(m) * K + k_off);
        const __nv_bfloat162* xp =
            reinterpret_cast<const __nv_bfloat162*>(&xv);
        const float2 f0 = __bfloat1622float2(xp[0]);
        const float2 f1 = __bfloat1622float2(xp[1]);
        const float2 f2 = __bfloat1622float2(xp[2]);
        const float2 f3 = __bfloat1622float2(xp[3]);
        seg_dot[m] = fmaf(q0, f0.x, seg_dot[m]);
        seg_dot[m] = fmaf(q1, f0.y, seg_dot[m]);
        seg_dot[m] = fmaf(q2, f1.x, seg_dot[m]);
        seg_dot[m] = fmaf(q3, f1.y, seg_dot[m]);
        seg_dot[m] = fmaf(q4, f2.x, seg_dot[m]);
        seg_dot[m] = fmaf(q5, f2.y, seg_dot[m]);
        seg_dot[m] = fmaf(q6, f3.x, seg_dot[m]);
        seg_dot[m] = fmaf(q7, f3.y, seg_dot[m]);
        seg_xsum[m] +=
            ((f0.x + f0.y) + (f1.x + f1.y)) + ((f2.x + f2.y) + (f3.x + f3.y));
      }
    }

#pragma unroll
    for (int m = 0; m < M_TILE; ++m) {
      acc[m] = fmaf(eff_sc, seg_dot[m], fmaf(eff_m, seg_xsum[m], acc[m]));
    }
  }
}

template <int M_TILE, bool IS_UNIFORM>
__global__ __launch_bounds__(128, 4)
void mlx_node_kquant_q4k_t64_argmax_gemv_stage1(
    const unsigned int* __restrict__ w,
    const unsigned char* __restrict__ scales,
    const unsigned char* __restrict__ biases,
    const nv_bfloat16* __restrict__ x,
    unsigned int* __restrict__ partial_keys,
    int* __restrict__ partial_idxs,
    int V, int K, float softcap) {
  constexpr int K_WARPS = 4;
  const int lane = static_cast<int>(threadIdx.x);
  const int warp = static_cast<int>(threadIdx.y);
  const int bid = static_cast<int>(blockIdx.x);
  const int num_ctas = static_cast<int>(gridDim.x);
  const int num_subtiles = V >> 5;  // V % 64 == 0
  const int subtiles_per_cta = (num_subtiles + num_ctas - 1) / num_ctas;
  const int st_start = bid * subtiles_per_cta;
  const int st_end = min(st_start + subtiles_per_cta, num_subtiles);

  const int units = K >> 8;
  const int units32 = K >> 5;
  const int segs_per_warp = units32 / K_WARPS;
  const int g_start = warp * segs_per_warp;
  const int g_end = g_start + segs_per_warp;
  const uint4* w_u4 = reinterpret_cast<const uint4*>(w);

  __shared__ float smem[K_WARPS][M_TILE][32];
  unsigned int cta_best_k = 0u;
  int cta_best_i = -1;

  for (int st = st_start; st < st_end; ++st) {
    const int tile_id = st >> 1;
    const int r_in_tile = ((st & 1) << 5) + lane;
    const int row_idx = st * 32 + lane;

    float acc[M_TILE];
    kqf_q4k_t64_gemv_kloop<M_TILE, IS_UNIFORM>(
        w_u4, scales, biases, x, tile_id, r_in_tile, units, units32,
        g_start, g_end, K, acc);

#pragma unroll
    for (int m = 0; m < M_TILE; ++m) {
      smem[warp][m][lane] = acc[m];
    }
    __syncthreads();

    if (warp < M_TILE) {
      float sum = 0.0f;
#pragma unroll
      for (int ww = 0; ww < K_WARPS; ++ww) {
        sum += smem[ww][warp][lane];
      }
      unsigned int ck = kqf_argmax_float_key(kqf_apply_softcap(sum, softcap));
      int ci = row_idx;
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        const unsigned int ok = __shfl_xor_sync(0xffffffffu, ck, off);
        const int oi = __shfl_xor_sync(0xffffffffu, ci, off);
        kqf_argmax_key_update(ck, ci, ok, oi);
      }
      if (lane == 0) {
        kqf_argmax_key_update(cta_best_k, cta_best_i, ck, ci);
      }
    }
    __syncthreads();
  }

  if (warp < M_TILE && lane == 0) {
    const size_t slot = static_cast<size_t>(warp) * num_ctas + bid;
    partial_keys[slot] = cta_best_k;
    partial_idxs[slot] = cta_best_i;
  }
}
)cuda"
R"cuda(
template <int M_TILES>
union KqfQ4kMmaSharedTile {
  uint4 t64_seg[2][4][16];
  float partials[4 * 16 * (M_TILES * 8)];
};

template <int M_TILES, bool IS_UNIFORM>
__device__ __forceinline__ void kqf_q4k_t64_mma_kloop(
    const uint4* __restrict__ w_u4,
    const unsigned char* __restrict__ scales,
    const unsigned char* __restrict__ biases,
    const unsigned int* __restrict__ x_u32_base,
    size_t x_stride_u32,
    int M,
    int tile_id,
    int base_in_tile,
    int units,
    int units32,
    int segs_per_warp,
    int g_start,
    int warp,
    int lane,
    int g,
    int t,
    KqfQ4kMmaSharedTile<M_TILES>& smem,
    float (&total)[M_TILES][4]) {
#pragma unroll
  for (int mt = 0; mt < M_TILES; ++mt) {
    total[mt][0] = 0.0f;
    total[mt][1] = 0.0f;
    total[mt][2] = 0.0f;
    total[mt][3] = 0.0f;
  }

  if (segs_per_warp > 0) {
    if (lane < 16) {
      const uint4* seg_u4 = w_u4 +
          (static_cast<size_t>(tile_id) * units32 + g_start) * 64 +
          base_in_tile;
      kqf_cp_async16(&smem.t64_seg[0][warp][lane], seg_u4 + lane);
    }
    kqf_cp_commit();
  }

  int cur_unit = -1;
  uint4 sc_vec0 = make_uint4(0u, 0u, 0u, 0u);
  uint4 sc_vec1 = make_uint4(0u, 0u, 0u, 0u);
  float d0 = 0.0f, dmin0 = 0.0f;
  float d1 = 0.0f, dmin1 = 0.0f;

  for (int step = 0; step < segs_per_warp; ++step) {
    const int g_seg = g_start + step;
    const int cur = step & 1;
    const int nxt = cur ^ 1;
    if (step + 1 < segs_per_warp) {
      if (lane < 16) {
        const uint4* nxt_u4 = w_u4 +
            (static_cast<size_t>(tile_id) * units32 + g_seg + 1) * 64 +
            base_in_tile;
        kqf_cp_async16(&smem.t64_seg[nxt][warp][lane], nxt_u4 + lane);
      }
      kqf_cp_commit();
      kqf_cp_wait<1>();
    } else {
      kqf_cp_wait<0>();
    }
    __syncwarp();

    const int unit = g_seg >> 3;
    const int s = g_seg & 7;
    if (unit != cur_unit) {
      cur_unit = unit;
      const size_t sb_idx0 =
          (static_cast<size_t>(tile_id) * units + unit) * 64 +
          base_in_tile + g;
      const size_t sb_idx1 = sb_idx0 + 8;
      if constexpr (IS_UNIFORM) {
        const float2 b0 =
            *reinterpret_cast<const float2*>(biases + sb_idx0 * 8);
        const float2 b1 =
            *reinterpret_cast<const float2*>(biases + sb_idx1 * 8);
        d0 = b0.x;
        dmin0 = b0.y;
        d1 = b1.x;
        dmin1 = b1.y;
      } else {
        sc_vec0 = *reinterpret_cast<const uint4*>(scales + sb_idx0 * 16);
        sc_vec1 = *reinterpret_cast<const uint4*>(scales + sb_idx1 * 16);
        const unsigned int bi0 =
            *reinterpret_cast<const unsigned int*>(biases + sb_idx0 * 4);
        const unsigned int bi1 =
            *reinterpret_cast<const unsigned int*>(biases + sb_idx1 * 4);
        const float2 f0 =
            __half22float2(*reinterpret_cast<const __half2*>(&bi0));
        const float2 f1 =
            __half22float2(*reinterpret_cast<const __half2*>(&bi1));
        d0 = f0.x;
        dmin0 = f0.y;
        d1 = f1.x;
        dmin1 = f1.y;
      }
    }

    float eff_sc0, eff_m0, eff_sc1, eff_m1;
    if constexpr (IS_UNIFORM) {
      eff_sc0 = d0;
      eff_m0 = dmin0;
      eff_sc1 = d1;
      eff_m1 = dmin1;
    } else {
      const unsigned int sw0 = (s < 2) ? sc_vec0.x : (s < 4 ? sc_vec0.y : (s < 6 ? sc_vec0.z : sc_vec0.w));
      const unsigned int sw1 = (s < 2) ? sc_vec1.x : (s < 4 ? sc_vec1.y : (s < 6 ? sc_vec1.z : sc_vec1.w));
      const int sh = (s & 1) * 16;
      eff_sc0 = d0 * static_cast<float>((sw0 >> sh) & 0xffu);
      eff_m0 = -dmin0 * static_cast<float>((sw0 >> (sh + 8)) & 0xffu);
      eff_sc1 = d1 * static_cast<float>((sw1 >> sh) & 0xffu);
      eff_m1 = -dmin1 * static_cast<float>((sw1 >> (sh + 8)) & 0xffu);
    }

    // Unpack 16 rows x 32 weights ONCE into exact BF16 integers 0..15,
    // then reuse across all M_TILES activation tiles.
    const unsigned char* s0 =
        reinterpret_cast<const unsigned char*>(&smem.t64_seg[cur][warp][g]);
    const unsigned char* s1 =
        reinterpret_cast<const unsigned char*>(&smem.t64_seg[cur][warp][g + 8]);
    const unsigned int a0_0 = kqf_q4k_unpack_bf16x2(s0[t]);
    const unsigned int a1_0 = kqf_q4k_unpack_bf16x2(s1[t]);
    const unsigned int a2_0 = kqf_q4k_unpack_bf16x2(s0[4 + t]);
    const unsigned int a3_0 = kqf_q4k_unpack_bf16x2(s1[4 + t]);
    const unsigned int a0_1 = kqf_q4k_unpack_bf16x2(s0[8 + t]);
    const unsigned int a1_1 = kqf_q4k_unpack_bf16x2(s1[8 + t]);
    const unsigned int a2_1 = kqf_q4k_unpack_bf16x2(s0[12 + t]);
    const unsigned int a3_1 = kqf_q4k_unpack_bf16x2(s1[12 + t]);

    const size_t seg_u32_off = static_cast<size_t>(g_seg) * 16;
#pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
      const int m_idx = mt * 8 + g;
      unsigned int b0_0 = 0u, b1_0 = 0u, b0_1 = 0u, b1_1 = 0u;
      float my_sum = 0.0f;
      if (m_idx < M) {
        const unsigned int* xp =
            x_u32_base + static_cast<size_t>(m_idx) * x_stride_u32 + seg_u32_off;
        b0_0 = xp[t];
        b1_0 = xp[4 + t];
        b0_1 = xp[8 + t];
        b1_1 = xp[12 + t];
        const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&b0_0));
        const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&b1_0));
        const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&b0_1));
        const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&b1_1));
        my_sum = ((f0.x + f0.y) + (f1.x + f1.y)) + ((f2.x + f2.y) + (f3.x + f3.y));
      }
      my_sum += __shfl_xor_sync(0xffffffffu, my_sum, 1);
      my_sum += __shfl_xor_sync(0xffffffffu, my_sum, 2);
      const float xsum_c0 = __shfl_sync(0xffffffffu, my_sum, (2 * t) * 4);
      const float xsum_c1 = __shfl_sync(0xffffffffu, my_sum, (2 * t + 1) * 4);

      float dot0 = 0.0f, dot1 = 0.0f, dot2 = 0.0f, dot3 = 0.0f;
      kqf_mma_m16n8k16_bf16(dot0, dot1, dot2, dot3, a0_0, a1_0, a2_0, a3_0, b0_0, b1_0);
      kqf_mma_m16n8k16_bf16(dot0, dot1, dot2, dot3, a0_1, a1_1, a2_1, a3_1, b0_1, b1_1);

      total[mt][0] = fmaf(eff_sc0, dot0, fmaf(eff_m0, xsum_c0, total[mt][0]));
      total[mt][1] = fmaf(eff_sc0, dot1, fmaf(eff_m0, xsum_c1, total[mt][1]));
      total[mt][2] = fmaf(eff_sc1, dot2, fmaf(eff_m1, xsum_c0, total[mt][2]));
      total[mt][3] = fmaf(eff_sc1, dot3, fmaf(eff_m1, xsum_c1, total[mt][3]));
    }
  }
}

template <int M_TILES, bool IS_UNIFORM>
__global__ __launch_bounds__(128, M_TILES >= 3 ? 3 : 4)
void mlx_node_kquant_q4k_t64_argmax_mma_stage1(
    const unsigned int* __restrict__ w,
    const unsigned char* __restrict__ scales,
    const unsigned char* __restrict__ biases,
    const nv_bfloat16* __restrict__ x,
    unsigned int* __restrict__ partial_keys,
    int* __restrict__ partial_idxs,
    int M, int V, int K, float softcap) {
  constexpr int NUM_WARPS = 4;
  constexpr int M_COLS = M_TILES * 8;
  const int lane = static_cast<int>(threadIdx.x);
  const int warp = static_cast<int>(threadIdx.y);
  const int g = lane >> 2;  // 0..7
  const int t = lane & 3;   // 0..3
  const int bid = static_cast<int>(blockIdx.x);
  const int num_ctas = static_cast<int>(gridDim.x);
  const int num_tiles = V >> 4;  // V % 64 == 0
  const int tiles_per_cta = (num_tiles + num_ctas - 1) / num_ctas;
  const int rt_start = bid * tiles_per_cta;
  const int rt_end = min(rt_start + tiles_per_cta, num_tiles);

  const int units = K >> 8;
  const int units32 = K >> 5;
  const int segs_per_warp = units32 / NUM_WARPS;
  const int g_start = warp * segs_per_warp;
  const uint4* w_u4 = reinterpret_cast<const uint4*>(w);
  const unsigned int* x_u32_base = reinterpret_cast<const unsigned int*>(x);
  const size_t x_stride_u32 = static_cast<size_t>(K >> 1);

  __shared__ KqfQ4kMmaSharedTile<M_TILES> smem;
  __shared__ unsigned int cta_best_k[M_COLS];
  __shared__ int cta_best_i[M_COLS];

  const int flat = warp * 32 + lane;
  if (flat < M_COLS) {
    cta_best_k[flat] = 0u;
    cta_best_i[flat] = -1;
  }
  __syncthreads();

  for (int rt = rt_start; rt < rt_end; ++rt) {
    const int row0 = rt * 16;
    const int tile_id = row0 >> 6;
    const int base_in_tile = row0 & 63;

    float total[M_TILES][4];
    kqf_q4k_t64_mma_kloop<M_TILES, IS_UNIFORM>(
        w_u4, scales, biases, x_u32_base, x_stride_u32, M, tile_id,
        base_in_tile, units, units32, segs_per_warp, g_start, warp, lane, g, t,
        smem, total);

    __syncthreads();
    const int c0_col = 2 * t;
    const int c1_col = 2 * t + 1;
#pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
      smem.partials[(warp * 16 + g) * M_COLS + mt * 8 + c0_col] = total[mt][0];
      smem.partials[(warp * 16 + g) * M_COLS + mt * 8 + c1_col] = total[mt][1];
      smem.partials[(warp * 16 + g + 8) * M_COLS + mt * 8 + c0_col] = total[mt][2];
      smem.partials[(warp * 16 + g + 8) * M_COLS + mt * 8 + c1_col] = total[mt][3];
    }
    __syncthreads();

    for (int m = warp; m < M; m += NUM_WARPS) {
      unsigned int ck = 0u;
      int ci = -1;
      if (lane < 16) {
        float sum = 0.0f;
#pragma unroll
        for (int ww = 0; ww < NUM_WARPS; ++ww) {
          sum += smem.partials[(ww * 16 + lane) * M_COLS + m];
        }
        ck = kqf_argmax_float_key(kqf_apply_softcap(sum, softcap));
        ci = row0 + lane;
      }
#pragma unroll
      for (int off = 8; off > 0; off >>= 1) {
        const unsigned int ok = __shfl_xor_sync(0xffffffffu, ck, off);
        const int oi = __shfl_xor_sync(0xffffffffu, ci, off);
        kqf_argmax_key_update(ck, ci, ok, oi);
      }
      if (lane == 0) {
        unsigned int bk = cta_best_k[m];
        int bi = cta_best_i[m];
        kqf_argmax_key_update(bk, bi, ck, ci);
        cta_best_k[m] = bk;
        cta_best_i[m] = bi;
      }
    }
    __syncthreads();
  }

  if (flat < M) {
    const size_t slot = static_cast<size_t>(flat) * num_ctas + bid;
    partial_keys[slot] = cta_best_k[flat];
    partial_idxs[slot] = cta_best_i[flat];
  }
}

extern "C" __global__ __launch_bounds__(256, 4)
void mlx_node_kquant_q4k_argmax_stage2(
    const unsigned int* __restrict__ partial_keys,
    const int* __restrict__ partial_idxs,
    int* __restrict__ out_ids,
    int num_ctas) {
  const int m = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;

  const size_t base = static_cast<size_t>(m) * num_ctas;
  unsigned int bk = 0u;
  int bi = -1;
  for (int i = tid; i < num_ctas; i += 256) {
    kqf_argmax_key_update(bk, bi, partial_keys[base + i], partial_idxs[base + i]);
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    const unsigned int ok = __shfl_xor_sync(0xffffffffu, bk, off);
    const int oi = __shfl_xor_sync(0xffffffffu, bi, off);
    kqf_argmax_key_update(bk, bi, ok, oi);
  }
  __shared__ unsigned int sk[8];
  __shared__ int si[8];
  if (lane == 0) {
    sk[warp] = bk;
    si[warp] = bi;
  }
  __syncthreads();
  if (warp == 0) {
    unsigned int fk = (lane < 8) ? sk[lane] : 0u;
    int fi = (lane < 8) ? si[lane] : -1;
#pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
      const unsigned int ok = __shfl_xor_sync(0xffffffffu, fk, off);
      const int oi = __shfl_xor_sync(0xffffffffu, fi, off);
      kqf_argmax_key_update(fk, fi, ok, oi);
    }
    if (lane == 0) {
      out_ids[m] = fi;
    }
  }
}
)cuda"
R"cuda(
// ============================================================================
// Direct FP32-Output Q4_K Tiled64 LM Head (M in 1..32, N % 64 == 0, K % 256 == 0)
//   Shares `kqf_q4k_t64_gemv_kloop` (M = 1..4) and `kqf_q4k_t64_mma_kloop`
//   (M = 5..32) + exact 4-warp reduction order with the zero-DRAM argmax
//   kernels so materialized FP32 logits and fused argmax agree bit-for-bit.
// ============================================================================
template <int M_TILE, bool IS_UNIFORM>
__global__ __launch_bounds__(128, 4)
void mlx_node_kquant_q4k_t64_f32_gemv(
    const unsigned int* __restrict__ w,
    const unsigned char* __restrict__ scales,
    const unsigned char* __restrict__ biases,
    const nv_bfloat16* __restrict__ x,
    float* __restrict__ out,
    int N, int K) {
  constexpr int K_WARPS = 4;
  const int lane = static_cast<int>(threadIdx.x);
  const int warp = static_cast<int>(threadIdx.y);
  const int st = static_cast<int>(blockIdx.x);
  const int tile_id = st >> 1;
  const int r_in_tile = ((st & 1) << 5) + lane;
  const int row_idx = st * 32 + lane;

  const int units = K >> 8;
  const int units32 = K >> 5;
  const int segs_per_warp = units32 / K_WARPS;
  const int g_start = warp * segs_per_warp;
  const int g_end = g_start + segs_per_warp;
  const uint4* w_u4 = reinterpret_cast<const uint4*>(w);

  float acc[M_TILE];
  kqf_q4k_t64_gemv_kloop<M_TILE, IS_UNIFORM>(
      w_u4, scales, biases, x, tile_id, r_in_tile, units, units32,
      g_start, g_end, K, acc);

  __shared__ float smem[K_WARPS][M_TILE][32];
#pragma unroll
  for (int m = 0; m < M_TILE; ++m) {
    smem[warp][m][lane] = acc[m];
  }
  __syncthreads();

  if (warp < M_TILE) {
    float sum = 0.0f;
#pragma unroll
    for (int ww = 0; ww < K_WARPS; ++ww) {
      sum += smem[ww][warp][lane];
    }
    out[static_cast<size_t>(warp) * N + row_idx] = sum;
  }
}

template <int M_TILES, bool IS_UNIFORM>
__global__ __launch_bounds__(128, M_TILES >= 3 ? 3 : 4)
void mlx_node_kquant_q4k_t64_f32_mma(
    const unsigned int* __restrict__ w,
    const unsigned char* __restrict__ scales,
    const unsigned char* __restrict__ biases,
    const nv_bfloat16* __restrict__ x,
    float* __restrict__ out,
    int M, int N, int K) {
  constexpr int NUM_WARPS = 4;
  constexpr int M_COLS = M_TILES * 8;
  const int lane = static_cast<int>(threadIdx.x);
  const int warp = static_cast<int>(threadIdx.y);
  const int g = lane >> 2;  // 0..7
  const int t = lane & 3;   // 0..3
  const int row0 = static_cast<int>(blockIdx.x) * 16;
  const int tile_id = row0 >> 6;
  const int base_in_tile = row0 & 63;

  const int units = K >> 8;
  const int units32 = K >> 5;
  const int segs_per_warp = units32 / NUM_WARPS;
  const int g_start = warp * segs_per_warp;
  const uint4* w_u4 = reinterpret_cast<const uint4*>(w);
  const unsigned int* x_u32_base = reinterpret_cast<const unsigned int*>(x);
  const size_t x_stride_u32 = static_cast<size_t>(K >> 1);

  __shared__ KqfQ4kMmaSharedTile<M_TILES> smem;

  float total[M_TILES][4];
  kqf_q4k_t64_mma_kloop<M_TILES, IS_UNIFORM>(
      w_u4, scales, biases, x_u32_base, x_stride_u32, M, tile_id, base_in_tile,
      units, units32, segs_per_warp, g_start, warp, lane, g, t, smem, total);

  __syncthreads();
  const int c0_col = 2 * t;
  const int c1_col = 2 * t + 1;
#pragma unroll
  for (int mt = 0; mt < M_TILES; ++mt) {
    smem.partials[(warp * 16 + g) * M_COLS + mt * 8 + c0_col] = total[mt][0];
    smem.partials[(warp * 16 + g) * M_COLS + mt * 8 + c1_col] = total[mt][1];
    smem.partials[(warp * 16 + g + 8) * M_COLS + mt * 8 + c0_col] = total[mt][2];
    smem.partials[(warp * 16 + g + 8) * M_COLS + mt * 8 + c1_col] = total[mt][3];
  }
  __syncthreads();

  for (int m = warp; m < M; m += NUM_WARPS) {
    if (lane < 16) {
      float sum = 0.0f;
#pragma unroll
      for (int ww = 0; ww < NUM_WARPS; ++ww) {
        sum += smem.partials[(ww * 16 + lane) * M_COLS + m];
      }
      out[static_cast<size_t>(m) * N + (row0 + lane)] = sum;
    }
  }
}
)cuda"
R"cuda(
// ============================================================================
// Zero-DRAM Q6_K RowMajor Greedy Argmax LM Head (M in 1..=16, K % 256 == 0)
//   Stage 1: Persistent CTAs sweep contiguous 16-row tiles of V, run the exact
//            Q6_K m16n8k16.s8 MMA kernel, and reduce each tile in registers to
//            per-CTA (best_val, best_idx) — NEVER materializing [M, V] logits!
//   Stage 2: 1 CTA/row reduces num_ctas candidates -> final (i32 [M], f32 [M]).
// ============================================================================
__device__ __forceinline__ void kqf_argmax_update(
    float& best_v, int& best_i, float cand_v, int cand_i) {
  if (cand_i >= 0 &&
      (best_i < 0 || cand_v > best_v || (cand_v == best_v && cand_i < best_i))) {
    best_v = cand_v;
    best_i = cand_i;
  }
}

template <int NUM_WARPS, bool M16>
__global__ __launch_bounds__(NUM_WARPS * 32, 2)
void mlx_node_kquant_q6k_lm_head_argmax_stage1(
    const unsigned int* __restrict__ w,
    const unsigned char* __restrict__ scales,
    const unsigned short* __restrict__ biases,
    const unsigned char* __restrict__ act,
    float* __restrict__ partial_vals,
    int* __restrict__ partial_idxs,
    int M, int V, int K) {
  const int lane = static_cast<int>(threadIdx.x);
  const int warp = static_cast<int>(threadIdx.y);
  const int t = lane & 3;
  const int g = lane >> 2;
  const int units = K / 256;
  constexpr int bits = 6;
  constexpr int V4 = 12; // 48 u32 = 12 uint4 per 256-weight unit
  constexpr int M_COLS = M16 ? 16 : 8;

  const int num_tiles = (V + 15) / 16;
  const int num_ctas = static_cast<int>(gridDim.x);
  const int bid = static_cast<int>(blockIdx.x);
  const int tiles_per_cta = (num_tiles + num_ctas - 1) / num_ctas;
  const int rt_start = bid * tiles_per_cta;
  const int rt_end = min(rt_start + tiles_per_cta, num_tiles);

  union SharedArgmax {
    uint4 w_tile[NUM_WARPS][16][V4 + 1];
    float partials[NUM_WARPS * 16 * M_COLS];
  };
  __shared__ SharedArgmax smem;

  const float* act_scales = reinterpret_cast<const float*>(act + units * 2048);
  const int act_half_u32 = units * 640;
  const size_t row_w_stride_u4 = static_cast<size_t>(units) * V4;
  const uint4* w_u4 = reinterpret_cast<const uint4*>(w);

  float best_v0 = -__int_as_float(0x7f800000);
  int best_i0 = -1;
  [[maybe_unused]] float best_v1 = -__int_as_float(0x7f800000);
  [[maybe_unused]] int best_i1 = -1;

  for (int rt = rt_start; rt < rt_end; ++rt) {
    const int row0 = rt * 16;
    const int rows[2] = {min(row0 + g, V - 1), min(row0 + g + 8, V - 1)};

    float total_lo[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float total_hi[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int unit = warp; unit < units; unit += NUM_WARPS) {
      const size_t unit_off_u4 = static_cast<size_t>(unit) * V4;
      constexpr int total_v4 = 16 * V4;
#pragma unroll
      for (int idx = lane; idx < total_v4; idx += 32) {
        const int r = idx / V4;
        const int c = idx % V4;
        const int rr = min(row0 + r, V - 1);
        smem.w_tile[warp][r][c] =
            __ldcs(w_u4 + static_cast<size_t>(rr) * row_w_stride_u4 + unit_off_u4 + c);
      }
      __syncwarp();

      float dot_lo[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      float dot_hi[4] = {0.0f, 0.0f, 0.0f, 0.0f};

      const uint4 sc_vec0 = *reinterpret_cast<const uint4*>(
          scales + (static_cast<size_t>(rows[0]) * units + unit) * 16);
      const uint4 sc_vec1 = *reinterpret_cast<const uint4*>(
          scales + (static_cast<size_t>(rows[1]) * units + unit) * 16);
      const unsigned int* w_base0 = reinterpret_cast<const unsigned int*>(smem.w_tile[warp][g]);
      const unsigned int* w_base1 = reinterpret_cast<const unsigned int*>(smem.w_tile[warp][g + 8]);

#pragma unroll
      for (int s = 0; s < 8; ++s) {
        const unsigned int* seg0 = w_base0 + s * bits;
        const unsigned int* seg1 = w_base1 + s * bits;
        const unsigned int* q32_lo =
            reinterpret_cast<const unsigned int*>(act + (unit * 64 + g * 8 + s) * 32);
        const int sc_idx0 = unit * 64 + (2 * t) * 8 + s;
        const int sc_idx1 = unit * 64 + (2 * t + 1) * 8 + s;
        const unsigned int sc_w0 = (s < 2) ? sc_vec0.x : (s < 4 ? sc_vec0.y : (s < 6 ? sc_vec0.z : sc_vec0.w));
        const unsigned int sc_w1 = (s < 2) ? sc_vec1.x : (s < 4 ? sc_vec1.y : (s < 6 ? sc_vec1.z : sc_vec1.w));
        const int shift_base = (s & 1) * 16;
#pragma unroll
        for (int kh = 0; kh < 2; ++kh) {
          const unsigned int a0 = kqf_load_k16<2>(seg0, kh, t);
          const unsigned int a1 = kqf_load_k16<2>(seg1, kh, t);
          const int ws0 = static_cast<signed char>((sc_w0 >> (shift_base + kh * 8)) & 0xff);
          const int ws1 = static_cast<signed char>((sc_w1 >> (shift_base + kh * 8)) & 0xff);
          {
            int c0 = 0, c1 = 0, c2 = 0, c3 = 0;
            kqf_mma_k16(a0, a1, q32_lo[kh * 4 + t], c0, c1, c2, c3);
            const float ad0 = act_scales[sc_idx0];
            const float ad1 = act_scales[sc_idx1];
            dot_lo[0] += ad0 * static_cast<float>(c0 * ws0);
            dot_lo[1] += ad1 * static_cast<float>(c1 * ws0);
            dot_lo[2] += ad0 * static_cast<float>(c2 * ws1);
            dot_lo[3] += ad1 * static_cast<float>(c3 * ws1);
          }
          if constexpr (M16) {
            int h0 = 0, h1 = 0, h2 = 0, h3 = 0;
            kqf_mma_k16(a0, a1, q32_lo[act_half_u32 + kh * 4 + t], h0, h1, h2, h3);
            const float ad0 = act_scales[sc_idx0 + act_half_u32];
            const float ad1 = act_scales[sc_idx1 + act_half_u32];
            dot_hi[0] += ad0 * static_cast<float>(h0 * ws0);
            dot_hi[1] += ad1 * static_cast<float>(h1 * ws0);
            dot_hi[2] += ad0 * static_cast<float>(h2 * ws1);
            dot_hi[3] += ad1 * static_cast<float>(h3 * ws1);
          }
        }
      }

      const float d0 = __half2float(__ushort_as_half(biases[static_cast<size_t>(rows[0]) * units + unit]));
      const float d1 = __half2float(__ushort_as_half(biases[static_cast<size_t>(rows[1]) * units + unit]));
      total_lo[0] += d0 * dot_lo[0];
      total_lo[1] += d0 * dot_lo[1];
      total_lo[2] += d1 * dot_lo[2];
      total_lo[3] += d1 * dot_lo[3];
      if constexpr (M16) {
        total_hi[0] += d0 * dot_hi[0];
        total_hi[1] += d0 * dot_hi[1];
        total_hi[2] += d1 * dot_hi[2];
        total_hi[3] += d1 * dot_hi[3];
      }
    }

    __syncthreads();
    const int c0_col = 2 * t;
    const int c1_col = 2 * t + 1;
    smem.partials[(warp * 16 + g) * M_COLS + c0_col] = total_lo[0];
    smem.partials[(warp * 16 + g) * M_COLS + c1_col] = total_lo[1];
    smem.partials[(warp * 16 + g + 8) * M_COLS + c0_col] = total_lo[2];
    smem.partials[(warp * 16 + g + 8) * M_COLS + c1_col] = total_lo[3];
    if constexpr (M16) {
      smem.partials[(warp * 16 + g) * M_COLS + 8 + c0_col] = total_hi[0];
      smem.partials[(warp * 16 + g) * M_COLS + 8 + c1_col] = total_hi[1];
      smem.partials[(warp * 16 + g + 8) * M_COLS + 8 + c0_col] = total_hi[2];
      smem.partials[(warp * 16 + g + 8) * M_COLS + 8 + c1_col] = total_hi[3];
    }
    __syncthreads();

    // Warp `warp` reduces row0..row0+15 for token `warp` (and `warp + 8` when M16)
    if (warp < M) {
      float v = -__int_as_float(0x7f800000);
      int idx = -1;
      if (lane < 16 && row0 + lane < V) {
        float sum = 0.0f;
#pragma unroll
        for (int ww = 0; ww < NUM_WARPS; ++ww) {
          sum += smem.partials[(ww * 16 + lane) * M_COLS + warp];
        }
        // Round to BF16 before ranking so ties break identically to
        // `mlx_kquant_few` (which stores BF16 logits) + `argmax` (lowest ID wins).
        v = __bfloat162float(__float2bfloat16(sum));
        idx = row0 + lane;
      }
#pragma unroll
      for (int off = 8; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, v, off);
        const int oi = __shfl_xor_sync(0xffffffffu, idx, off);
        kqf_argmax_update(v, idx, ov, oi);
      }
      if (lane == 0) {
        kqf_argmax_update(best_v0, best_i0, v, idx);
      }
    }
    if constexpr (M16) {
      if (warp + 8 < M) {
        float v = -__int_as_float(0x7f800000);
        int idx = -1;
        if (lane < 16 && row0 + lane < V) {
          float sum = 0.0f;
#pragma unroll
          for (int ww = 0; ww < NUM_WARPS; ++ww) {
            sum += smem.partials[(ww * 16 + lane) * M_COLS + (warp + 8)];
          }
          v = __bfloat162float(__float2bfloat16(sum));
          idx = row0 + lane;
        }
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
          const float ov = __shfl_xor_sync(0xffffffffu, v, off);
          const int oi = __shfl_xor_sync(0xffffffffu, idx, off);
          kqf_argmax_update(v, idx, ov, oi);
        }
        if (lane == 0) {
          kqf_argmax_update(best_v1, best_i1, v, idx);
        }
      }
    }
    __syncthreads();
  }

  if (lane == 0) {
    if (warp < M) {
      const size_t slot = static_cast<size_t>(warp) * num_ctas + bid;
      partial_vals[slot] = best_v0;
      partial_idxs[slot] = best_i0;
    }
    if constexpr (M16) {
      if (warp + 8 < M) {
        const size_t slot = static_cast<size_t>(warp + 8) * num_ctas + bid;
        partial_vals[slot] = best_v1;
        partial_idxs[slot] = best_i1;
      }
    }
  }
}

extern "C" __global__ __launch_bounds__(256, 4)
void mlx_node_kquant_q6k_lm_head_argmax_stage2(
    const float* __restrict__ partial_vals,
    const int* __restrict__ partial_idxs,
    int* __restrict__ out_ids,
    float* __restrict__ out_vals,
    int num_ctas) {
  const int m = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;

  const size_t base = static_cast<size_t>(m) * num_ctas;
  float bv = -__int_as_float(0x7f800000);
  int bi = -1;
  for (int i = tid; i < num_ctas; i += 256) {
    kqf_argmax_update(bv, bi, partial_vals[base + i], partial_idxs[base + i]);
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
    const int oi = __shfl_xor_sync(0xffffffffu, bi, off);
    kqf_argmax_update(bv, bi, ov, oi);
  }
  __shared__ float sv[8];
  __shared__ int si[8];
  if (lane == 0) {
    sv[warp] = bv;
    si[warp] = bi;
  }
  __syncthreads();
  if (warp == 0) {
    float fv = (lane < 8) ? sv[lane] : -__int_as_float(0x7f800000);
    int fi = (lane < 8) ? si[lane] : -1;
#pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, fv, off);
      const int oi = __shfl_xor_sync(0xffffffffu, fi, off);
      kqf_argmax_update(fv, fi, ov, oi);
    }
    if (lane == 0) {
      out_ids[m] = fi;
      out_vals[m] = fv;
    }
  }
}
)cuda"
R"cuda(
// ============================================================================
// Fused Stacked `gate_up` SwiGLU (`silu(gate) * up`) for Q4_K / Q4_KU Tiled64:
//   - Weight layout: [2 * I, K / 8] Tiled64 where rows [0..I) are `gate` and
//     rows [I..2*I) are `up`, with I > 0 && I % 64 == 0, K >= 256 && K % 256 == 0.
//   - Output: [M, I] BF16 written directly without materializing [M, 2 * I].
//   - Part A (M in 1..4): Single-launch direct BF16 GEMV SwiGLU, grid dim3(I / 32).
// ============================================================================
__device__ __forceinline__ float kqf_swiglu_f32(float gate, float up) {
  return (gate * (1.0f / (1.0f + expf(-gate)))) * up;
}

template <int M_TILE, int K_WARPS, bool IS_UNIFORM = false>
__global__ __launch_bounds__(K_WARPS * 32, 4)
void mlx_node_kquant_q4k_t64_gemv_swiglu_bf16(
    const unsigned int* __restrict__ w,
    const unsigned char* __restrict__ scales,
    const unsigned char* __restrict__ biases,
    const nv_bfloat16* __restrict__ x,
    nv_bfloat16* __restrict__ out,
    int I, int K) {
  const int lane = static_cast<int>(threadIdx.x);
  const int warp = static_cast<int>(threadIdx.y);
  const int subtile = static_cast<int>(blockIdx.x);
  const int tile_stride = I >> 6;
  const int tile_id_g = subtile >> 1;
  const int tile_id_u = tile_id_g + tile_stride;
  const int r_in_tile = ((subtile & 1) << 5) + lane;
  const int i_out = subtile * 32 + lane;
  const int units = K >> 8;
  const int units32 = K >> 5;
  const int segs_per_warp = units32 / K_WARPS;
  const int g_start = warp * segs_per_warp;
  const int g_end = g_start + segs_per_warp;

  const uint4* w_u4 = reinterpret_cast<const uint4*>(w);
  float acc_g[M_TILE];
  float acc_u[M_TILE];
#pragma unroll
  for (int m = 0; m < M_TILE; ++m) {
    acc_g[m] = 0.0f;
    acc_u[m] = 0.0f;
  }

  int cur_unit = -1;
  uint4 sc_vec_g = make_uint4(0u, 0u, 0u, 0u);
  uint4 sc_vec_u = make_uint4(0u, 0u, 0u, 0u);
  float d_g = 0.0f, dmin_g = 0.0f;
  float d_u = 0.0f, dmin_u = 0.0f;

  for (int g = g_start; g < g_end; ++g) {
    const int unit = g >> 3;
    const int s = g & 7;
    if (unit != cur_unit) {
      cur_unit = unit;
      const size_t sb_idx_g =
          (static_cast<size_t>(tile_id_g) * units + unit) * 64 + r_in_tile;
      const size_t sb_idx_u =
          (static_cast<size_t>(tile_id_u) * units + unit) * 64 + r_in_tile;
      if constexpr (IS_UNIFORM) {
        const float2 bf_g =
            *reinterpret_cast<const float2*>(biases + sb_idx_g * 8);
        const float2 bf_u =
            *reinterpret_cast<const float2*>(biases + sb_idx_u * 8);
        d_g = bf_g.x;
        dmin_g = bf_g.y;
        d_u = bf_u.x;
        dmin_u = bf_u.y;
      } else {
        sc_vec_g = *reinterpret_cast<const uint4*>(scales + sb_idx_g * 16);
        sc_vec_u = *reinterpret_cast<const uint4*>(scales + sb_idx_u * 16);
        const unsigned int bi_g =
            *reinterpret_cast<const unsigned int*>(biases + sb_idx_g * 4);
        const unsigned int bi_u =
            *reinterpret_cast<const unsigned int*>(biases + sb_idx_u * 4);
        const float2 f2_g =
            __half22float2(*reinterpret_cast<const __half2*>(&bi_g));
        const float2 f2_u =
            __half22float2(*reinterpret_cast<const __half2*>(&bi_u));
        d_g = f2_g.x;
        dmin_g = f2_g.y;
        d_u = f2_u.x;
        dmin_u = f2_u.y;
      }
    }

    float eff_sc_g, eff_m_g, eff_sc_u, eff_m_u;
    if constexpr (IS_UNIFORM) {
      eff_sc_g = d_g;
      eff_m_g = dmin_g;
      eff_sc_u = d_u;
      eff_m_u = dmin_u;
    } else {
      const unsigned int sw_g = (s < 2) ? sc_vec_g.x : (s < 4 ? sc_vec_g.y : (s < 6 ? sc_vec_g.z : sc_vec_g.w));
      const unsigned int sw_u = (s < 2) ? sc_vec_u.x : (s < 4 ? sc_vec_u.y : (s < 6 ? sc_vec_u.z : sc_vec_u.w));
      const int sh = (s & 1) * 16;
      eff_sc_g = d_g * static_cast<float>((sw_g >> sh) & 0xffu);
      eff_m_g = -dmin_g * static_cast<float>((sw_g >> (sh + 8)) & 0xffu);
      eff_sc_u = d_u * static_cast<float>((sw_u >> sh) & 0xffu);
      eff_m_u = -dmin_u * static_cast<float>((sw_u >> (sh + 8)) & 0xffu);
    }

    const uint4 wq_g = __ldcs(
        w_u4 + (static_cast<size_t>(tile_id_g) * units32 + g) * 64 + r_in_tile);
    const uint4 wq_u = __ldcs(
        w_u4 + (static_cast<size_t>(tile_id_u) * units32 + g) * 64 + r_in_tile);
    const unsigned int words_g[4] = {wq_g.x, wq_g.y, wq_g.z, wq_g.w};
    const unsigned int words_u[4] = {wq_u.x, wq_u.y, wq_u.z, wq_u.w};

    float seg_dot_g[M_TILE];
    float seg_dot_u[M_TILE];
    float seg_xsum[M_TILE];
#pragma unroll
    for (int m = 0; m < M_TILE; ++m) {
      seg_dot_g[m] = 0.0f;
      seg_dot_u[m] = 0.0f;
      seg_xsum[m] = 0.0f;
    }

#pragma unroll
    for (int wi = 0; wi < 4; ++wi) {
      const unsigned int wg = words_g[wi];
      const unsigned int wu = words_u[wi];
      const float qg0 = static_cast<float>(wg & 0xfu);
      const float qg1 = static_cast<float>((wg >> 4) & 0xfu);
      const float qg2 = static_cast<float>((wg >> 8) & 0xfu);
      const float qg3 = static_cast<float>((wg >> 12) & 0xfu);
      const float qg4 = static_cast<float>((wg >> 16) & 0xfu);
      const float qg5 = static_cast<float>((wg >> 20) & 0xfu);
      const float qg6 = static_cast<float>((wg >> 24) & 0xfu);
      const float qg7 = static_cast<float>((wg >> 28) & 0xfu);
      const float qu0 = static_cast<float>(wu & 0xfu);
      const float qu1 = static_cast<float>((wu >> 4) & 0xfu);
      const float qu2 = static_cast<float>((wu >> 8) & 0xfu);
      const float qu3 = static_cast<float>((wu >> 12) & 0xfu);
      const float qu4 = static_cast<float>((wu >> 16) & 0xfu);
      const float qu5 = static_cast<float>((wu >> 20) & 0xfu);
      const float qu6 = static_cast<float>((wu >> 24) & 0xfu);
      const float qu7 = static_cast<float>((wu >> 28) & 0xfu);
      const size_t k_off = static_cast<size_t>(g) * 32 + wi * 8;
#pragma unroll
      for (int m = 0; m < M_TILE; ++m) {
        const uint4 xv = *reinterpret_cast<const uint4*>(
            x + static_cast<size_t>(m) * K + k_off);
        const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
        const float2 f0 = __bfloat1622float2(xp[0]);
        const float2 f1 = __bfloat1622float2(xp[1]);
        const float2 f2 = __bfloat1622float2(xp[2]);
        const float2 f3 = __bfloat1622float2(xp[3]);
        seg_dot_g[m] = fmaf(qg0, f0.x, seg_dot_g[m]);
        seg_dot_g[m] = fmaf(qg1, f0.y, seg_dot_g[m]);
        seg_dot_g[m] = fmaf(qg2, f1.x, seg_dot_g[m]);
        seg_dot_g[m] = fmaf(qg3, f1.y, seg_dot_g[m]);
        seg_dot_g[m] = fmaf(qg4, f2.x, seg_dot_g[m]);
        seg_dot_g[m] = fmaf(qg5, f2.y, seg_dot_g[m]);
        seg_dot_g[m] = fmaf(qg6, f3.x, seg_dot_g[m]);
        seg_dot_g[m] = fmaf(qg7, f3.y, seg_dot_g[m]);
        seg_dot_u[m] = fmaf(qu0, f0.x, seg_dot_u[m]);
        seg_dot_u[m] = fmaf(qu1, f0.y, seg_dot_u[m]);
        seg_dot_u[m] = fmaf(qu2, f1.x, seg_dot_u[m]);
        seg_dot_u[m] = fmaf(qu3, f1.y, seg_dot_u[m]);
        seg_dot_u[m] = fmaf(qu4, f2.x, seg_dot_u[m]);
        seg_dot_u[m] = fmaf(qu5, f2.y, seg_dot_u[m]);
        seg_dot_u[m] = fmaf(qu6, f3.x, seg_dot_u[m]);
        seg_dot_u[m] = fmaf(qu7, f3.y, seg_dot_u[m]);
        seg_xsum[m] +=
            ((f0.x + f0.y) + (f1.x + f1.y)) + ((f2.x + f2.y) + (f3.x + f3.y));
      }
    }

#pragma unroll
    for (int m = 0; m < M_TILE; ++m) {
      acc_g[m] = fmaf(eff_sc_g, seg_dot_g[m], fmaf(eff_m_g, seg_xsum[m], acc_g[m]));
      acc_u[m] = fmaf(eff_sc_u, seg_dot_u[m], fmaf(eff_m_u, seg_xsum[m], acc_u[m]));
    }
  }

  __shared__ float smem_g[K_WARPS][M_TILE][32];
  __shared__ float smem_u[K_WARPS][M_TILE][32];
#pragma unroll
  for (int m = 0; m < M_TILE; ++m) {
    smem_g[warp][m][lane] = acc_g[m];
    smem_u[warp][m][lane] = acc_u[m];
  }
  __syncthreads();

  if (warp < M_TILE) {
    float sum_g = 0.0f;
    float sum_u = 0.0f;
#pragma unroll
    for (int ww = 0; ww < K_WARPS; ++ww) {
      sum_g += smem_g[ww][warp][lane];
      sum_u += smem_u[ww][warp][lane];
    }
    out[static_cast<size_t>(warp) * I + i_out] =
        __float2bfloat16(kqf_swiglu_f32(sum_g, sum_u));
  }
}
)cuda"
R"cuda(
// Part B (M in 5..32): Fused Stacked `gate_up` SwiGLU INT8-MMA kernel for
// Q4_K / Q4_KU Tiled64. Grid dim3(I / 16): each CTA computes 16 rows of `gate`
// (row0..row0+15) and 16 rows of `up` (I+row0..I+row0+15) while loading `act`
// ONCE per K-step and keeping all 32 lanes active on cp.async.cg weight DMA.
template <int NUM_WARPS, int NUM_HALVES, bool IS_UNIFORM = false>
__global__ __launch_bounds__(
    NUM_WARPS * 32,
    NUM_WARPS <= 4 ? 3 : (NUM_HALVES >= 3 ? 1 : 2))
void mlx_node_kquant_matmul_few_swiglu(
    const unsigned int* __restrict__ w,
    const unsigned char* __restrict__ scales,
    const unsigned char* __restrict__ biases,
    const unsigned char* __restrict__ act,
    nv_bfloat16* __restrict__ out,
    int M, int I, int K) {
  const int lane = static_cast<int>(threadIdx.x);
  const int warp = static_cast<int>(threadIdx.y);
  const int t = lane & 3;
  const int g = lane >> 2;
  const int row0 = static_cast<int>(blockIdx.x) * 16;
  const int units = K >> 8;
  const int units32 = K >> 5;
  constexpr int M_COLS = NUM_HALVES * 8;

  union SharedBuf {
    uint4 t64_seg[2][2][NUM_WARPS][16];
    float partials[2][NUM_WARPS * 16 * M_COLS];
  };
  __shared__ SharedBuf smem;

  const int tile_stride = I >> 6;
  const int tile_id_g = row0 >> 6;
  const int tile_id_u = tile_id_g + tile_stride;
  const int base_in_tile = row0 & 63;
  const int in_tile0 = base_in_tile + g;
  const int in_tile1 = base_in_tile + g + 8;
  const float* act_scales = reinterpret_cast<const float*>(act + units * 2048);
  const float* act_sums = act_scales + units * 64;
  const size_t act_half_u32 = static_cast<size_t>(units) * 640;

  const int dma_is_u = lane >> 4;
  const int dma_loc = lane & 15;
  const int dma_tile = dma_is_u ? tile_id_u : tile_id_g;

  float total_g[NUM_HALVES][4];
  float total_u[NUM_HALVES][4];
#pragma unroll
  for (int h = 0; h < NUM_HALVES; ++h) {
    total_g[h][0] = total_g[h][1] = total_g[h][2] = total_g[h][3] = 0.0f;
    total_u[h][0] = total_u[h][1] = total_u[h][2] = total_u[h][3] = 0.0f;
  }

  for (int unit = warp; unit < units; unit += NUM_WARPS) {
    float dot_g[NUM_HALVES][4];
    float dot_u[NUM_HALVES][4];
#pragma unroll
    for (int h = 0; h < NUM_HALVES; ++h) {
      dot_g[h][0] = dot_g[h][1] = dot_g[h][2] = dot_g[h][3] = 0.0f;
      dot_u[h][0] = dot_u[h][1] = dot_u[h][2] = dot_u[h][3] = 0.0f;
    }

    uint4 sc_g[2];
    uint4 sc_u[2];
    if constexpr (!IS_UNIFORM) {
      const size_t sc_g0 = ((size_t)tile_id_g * units + unit) * 64 + in_tile0;
      const size_t sc_u0 = ((size_t)tile_id_u * units + unit) * 64 + in_tile0;
      sc_g[0] = *reinterpret_cast<const uint4*>(scales + sc_g0 * 16);
      sc_g[1] = *reinterpret_cast<const uint4*>(scales + (sc_g0 + 8) * 16);
      sc_u[0] = *reinterpret_cast<const uint4*>(scales + sc_u0 * 16);
      sc_u[1] = *reinterpret_cast<const uint4*>(scales + (sc_u0 + 8) * 16);
    }

    {
      const uint4* seg_u4 = reinterpret_cast<const uint4*>(
          w + (((size_t)dma_tile * units32 + unit * 8) * 64 + base_in_tile) * 4);
      kqf_cp_async16(&smem.t64_seg[0][dma_is_u][warp][dma_loc], seg_u4 + dma_loc);
      kqf_cp_commit();
    }

#pragma unroll
    for (int s = 0; s < 8; ++s) {
      const int cur = s & 1;
      const int nxt = cur ^ 1;
      if (s + 1 < 8) {
        const uint4* nxt_u4 = reinterpret_cast<const uint4*>(
            w + (((size_t)dma_tile * units32 + unit * 8 + s + 1) * 64 + base_in_tile) * 4);
        kqf_cp_async16(&smem.t64_seg[nxt][dma_is_u][warp][dma_loc], nxt_u4 + dma_loc);
        kqf_cp_commit();
        kqf_cp_wait<1>();
      } else {
        kqf_cp_wait<0>();
      }
      __syncwarp();

      const unsigned int* seg_smem_g =
          reinterpret_cast<const unsigned int*>(smem.t64_seg[cur][0][warp]);
      const unsigned int* seg_smem_u =
          reinterpret_cast<const unsigned int*>(smem.t64_seg[cur][1][warp]);
      unsigned int ag0, ag1, ag2, ag3;
      unsigned int au0, au1, au2, au3;
      kqf_load_pair<0>(seg_smem_g + g * 4, t, ag0, ag2);
      kqf_load_pair<0>(seg_smem_g + (g + 8) * 4, t, ag1, ag3);
      kqf_load_pair<0>(seg_smem_u + g * 4, t, au0, au2);
      kqf_load_pair<0>(seg_smem_u + (g + 8) * 4, t, au1, au3);

      const unsigned int* q32_lo =
          reinterpret_cast<const unsigned int*>(act + (unit * 64 + g * 8 + s) * 32);
      const int sc_idx0 = unit * 64 + (2 * t) * 8 + s;
      const int sc_idx1 = unit * 64 + (2 * t + 1) * 8 + s;

      if constexpr (IS_UNIFORM) {
#pragma unroll
        for (int h = 0; h < NUM_HALVES; ++h) {
          const size_t h_off = static_cast<size_t>(h) * act_half_u32;
          const unsigned int* q32_h = q32_lo + h_off;
          const unsigned int qb0 = q32_h[t];
          const unsigned int qb1 = q32_h[4 + t];
          const float ad0 = act_scales[h_off + sc_idx0];
          const float ad1 = act_scales[h_off + sc_idx1];
          int cg0 = 0, cg1 = 0, cg2 = 0, cg3 = 0;
          int cu0 = 0, cu1 = 0, cu2 = 0, cu3 = 0;
          kqf_mma(ag0, ag1, ag2, ag3, qb0, qb1, cg0, cg1, cg2, cg3);
          kqf_mma(au0, au1, au2, au3, qb0, qb1, cu0, cu1, cu2, cu3);
          dot_g[h][0] = fmaf(ad0, static_cast<float>(cg0), dot_g[h][0]);
          dot_g[h][1] = fmaf(ad1, static_cast<float>(cg1), dot_g[h][1]);
          dot_g[h][2] = fmaf(ad0, static_cast<float>(cg2), dot_g[h][2]);
          dot_g[h][3] = fmaf(ad1, static_cast<float>(cg3), dot_g[h][3]);
          dot_u[h][0] = fmaf(ad0, static_cast<float>(cu0), dot_u[h][0]);
          dot_u[h][1] = fmaf(ad1, static_cast<float>(cu1), dot_u[h][1]);
          dot_u[h][2] = fmaf(ad0, static_cast<float>(cu2), dot_u[h][2]);
          dot_u[h][3] = fmaf(ad1, static_cast<float>(cu3), dot_u[h][3]);
        }
      } else {
        const unsigned int sw_g0 = (s < 2) ? sc_g[0].x : (s < 4 ? sc_g[0].y : (s < 6 ? sc_g[0].z : sc_g[0].w));
        const unsigned int sw_g1 = (s < 2) ? sc_g[1].x : (s < 4 ? sc_g[1].y : (s < 6 ? sc_g[1].z : sc_g[1].w));
        const unsigned int sw_u0 = (s < 2) ? sc_u[0].x : (s < 4 ? sc_u[0].y : (s < 6 ? sc_u[0].z : sc_u[0].w));
        const unsigned int sw_u1 = (s < 2) ? sc_u[1].x : (s < 4 ? sc_u[1].y : (s < 6 ? sc_u[1].z : sc_u[1].w));
        const int sh = (s & 1) * 16;
        const int wsg0 = (sw_g0 >> sh) & 0xff;
        const int wsg1 = (sw_g1 >> sh) & 0xff;
        const int wsu0 = (sw_u0 >> sh) & 0xff;
        const int wsu1 = (sw_u1 >> sh) & 0xff;
#pragma unroll
        for (int h = 0; h < NUM_HALVES; ++h) {
          const size_t h_off = static_cast<size_t>(h) * act_half_u32;
          const unsigned int* q32_h = q32_lo + h_off;
          const unsigned int qb0 = q32_h[t];
          const unsigned int qb1 = q32_h[4 + t];
          const float ad0 = act_scales[h_off + sc_idx0];
          const float ad1 = act_scales[h_off + sc_idx1];
          int cg0 = 0, cg1 = 0, cg2 = 0, cg3 = 0;
          int cu0 = 0, cu1 = 0, cu2 = 0, cu3 = 0;
          kqf_mma(ag0, ag1, ag2, ag3, qb0, qb1, cg0, cg1, cg2, cg3);
          kqf_mma(au0, au1, au2, au3, qb0, qb1, cu0, cu1, cu2, cu3);
          dot_g[h][0] += ad0 * static_cast<float>(cg0 * wsg0);
          dot_g[h][1] += ad1 * static_cast<float>(cg1 * wsg0);
          dot_g[h][2] += ad0 * static_cast<float>(cg2 * wsg1);
          dot_g[h][3] += ad1 * static_cast<float>(cg3 * wsg1);
          dot_u[h][0] += ad0 * static_cast<float>(cu0 * wsu0);
          dot_u[h][1] += ad1 * static_cast<float>(cu1 * wsu0);
          dot_u[h][2] += ad0 * static_cast<float>(cu2 * wsu1);
          dot_u[h][3] += ad1 * static_cast<float>(cu3 * wsu1);
        }
      }
    }
)cuda"
R"cuda(
    if constexpr (IS_UNIFORM) {
      float xsum[NUM_HALVES][2];
#pragma unroll
      for (int h = 0; h < NUM_HALVES; ++h) {
        xsum[h][0] = 0.0f;
        xsum[h][1] = 0.0f;
      }
#pragma unroll
      for (int s = 0; s < 8; ++s) {
        const int sc_idx0 = unit * 64 + (2 * t) * 8 + s;
        const int sc_idx1 = unit * 64 + (2 * t + 1) * 8 + s;
#pragma unroll
        for (int h = 0; h < NUM_HALVES; ++h) {
          const size_t h_off = static_cast<size_t>(h) * act_half_u32;
          xsum[h][0] += act_sums[h_off + sc_idx0];
          xsum[h][1] += act_sums[h_off + sc_idx1];
        }
      }
      const int in_tiles[2] = {in_tile0, in_tile1};
#pragma unroll
      for (int r = 0; r < 2; ++r) {
        const size_t sb_g = ((size_t)tile_id_g * units + unit) * 64 + in_tiles[r];
        const size_t sb_u = ((size_t)tile_id_u * units + unit) * 64 + in_tiles[r];
        const float2 bfg = *reinterpret_cast<const float2*>(biases + sb_g * 8);
        const float2 bfu = *reinterpret_cast<const float2*>(biases + sb_u * 8);
#pragma unroll
        for (int h = 0; h < NUM_HALVES; ++h) {
          total_g[h][r * 2 + 0] = fmaf(bfg.x, dot_g[h][r * 2 + 0], fmaf(bfg.y, xsum[h][0], total_g[h][r * 2 + 0]));
          total_g[h][r * 2 + 1] = fmaf(bfg.x, dot_g[h][r * 2 + 1], fmaf(bfg.y, xsum[h][1], total_g[h][r * 2 + 1]));
          total_u[h][r * 2 + 0] = fmaf(bfu.x, dot_u[h][r * 2 + 0], fmaf(bfu.y, xsum[h][0], total_u[h][r * 2 + 0]));
          total_u[h][r * 2 + 1] = fmaf(bfu.x, dot_u[h][r * 2 + 1], fmaf(bfu.y, xsum[h][1], total_u[h][r * 2 + 1]));
        }
      }
    } else {
      float min_g[NUM_HALVES][4];
      float min_u[NUM_HALVES][4];
#pragma unroll
      for (int h = 0; h < NUM_HALVES; ++h) {
        min_g[h][0] = min_g[h][1] = min_g[h][2] = min_g[h][3] = 0.0f;
        min_u[h][0] = min_u[h][1] = min_u[h][2] = min_u[h][3] = 0.0f;
      }
#pragma unroll
      for (int s = 0; s < 8; ++s) {
        const int sc_idx0 = unit * 64 + (2 * t) * 8 + s;
        const int sc_idx1 = unit * 64 + (2 * t + 1) * 8 + s;
        const unsigned int sw_g0 = (s < 2) ? sc_g[0].x : (s < 4 ? sc_g[0].y : (s < 6 ? sc_g[0].z : sc_g[0].w));
        const unsigned int sw_g1 = (s < 2) ? sc_g[1].x : (s < 4 ? sc_g[1].y : (s < 6 ? sc_g[1].z : sc_g[1].w));
        const unsigned int sw_u0 = (s < 2) ? sc_u[0].x : (s < 4 ? sc_u[0].y : (s < 6 ? sc_u[0].z : sc_u[0].w));
        const unsigned int sw_u1 = (s < 2) ? sc_u[1].x : (s < 4 ? sc_u[1].y : (s < 6 ? sc_u[1].z : sc_u[1].w));
        const int sh = (s & 1) * 16 + 8;
        const float wmg0 = static_cast<float>((sw_g0 >> sh) & 0xff);
        const float wmg1 = static_cast<float>((sw_g1 >> sh) & 0xff);
        const float wmu0 = static_cast<float>((sw_u0 >> sh) & 0xff);
        const float wmu1 = static_cast<float>((sw_u1 >> sh) & 0xff);
#pragma unroll
        for (int h = 0; h < NUM_HALVES; ++h) {
          const size_t h_off = static_cast<size_t>(h) * act_half_u32;
          const float as0 = act_sums[h_off + sc_idx0];
          const float as1 = act_sums[h_off + sc_idx1];
          min_g[h][0] += as0 * wmg0;
          min_g[h][1] += as1 * wmg0;
          min_g[h][2] += as0 * wmg1;
          min_g[h][3] += as1 * wmg1;
          min_u[h][0] += as0 * wmu0;
          min_u[h][1] += as1 * wmu0;
          min_u[h][2] += as0 * wmu1;
          min_u[h][3] += as1 * wmu1;
        }
      }
      const unsigned short* biases_u16 =
          reinterpret_cast<const unsigned short*>(biases);
      const int in_tiles[2] = {in_tile0, in_tile1};
#pragma unroll
      for (int r = 0; r < 2; ++r) {
        const size_t bi_g = (((size_t)tile_id_g * units + unit) * 64 + in_tiles[r]) * 2;
        const size_t bi_u = (((size_t)tile_id_u * units + unit) * 64 + in_tiles[r]) * 2;
        const float dg = __half2float(__ushort_as_half(biases_u16[bi_g]));
        const float dming = __half2float(__ushort_as_half(biases_u16[bi_g + 1]));
        const float du = __half2float(__ushort_as_half(biases_u16[bi_u]));
        const float dminu = __half2float(__ushort_as_half(biases_u16[bi_u + 1]));
#pragma unroll
        for (int h = 0; h < NUM_HALVES; ++h) {
          total_g[h][r * 2 + 0] += dg * dot_g[h][r * 2 + 0] - dming * min_g[h][r * 2 + 0];
          total_g[h][r * 2 + 1] += dg * dot_g[h][r * 2 + 1] - dming * min_g[h][r * 2 + 1];
          total_u[h][r * 2 + 0] += du * dot_u[h][r * 2 + 0] - dminu * min_u[h][r * 2 + 0];
          total_u[h][r * 2 + 1] += du * dot_u[h][r * 2 + 1] - dminu * min_u[h][r * 2 + 1];
        }
      }
    }
  }

  __syncthreads();
  const int columns[2] = {2 * t, 2 * t + 1};
#pragma unroll
  for (int r = 0; r < 2; ++r) {
    const int row = g + r * 8;
#pragma unroll
    for (int half = 0; half < 2; ++half) {
#pragma unroll
      for (int h = 0; h < NUM_HALVES; ++h) {
        smem.partials[0][(warp * 16 + row) * M_COLS + h * 8 + columns[half]] =
            total_g[h][r * 2 + half];
        smem.partials[1][(warp * 16 + row) * M_COLS + h * 8 + columns[half]] =
            total_u[h][r * 2 + half];
      }
    }
  }
  __syncthreads();
  const int flat = warp * 32 + lane;
  constexpr int total_out = 16 * M_COLS;
#pragma unroll
  for (int idx = flat; idx < total_out; idx += NUM_WARPS * 32) {
    const int column = idx >> 4;
    const int row = idx & 15;
    if (row0 + row < I && column < M) {
      float vg = 0.0f;
      float vu = 0.0f;
#pragma unroll
      for (int ww = 0; ww < NUM_WARPS; ++ww) {
        vg += smem.partials[0][(ww * 16 + row) * M_COLS + column];
        vu += smem.partials[1][(ww * 16 + row) * M_COLS + column];
      }
      out[(size_t)column * I + row0 + row] =
          __float2bfloat16(kqf_swiglu_f32(vg, vu));
    }
  }
}
)cuda"
R"cuda(
// ============================================================================
// Uniform Q4_K (`q4ku@t64`) Segment-Major W4A8 INT8-TC Few Kernels (M = 9..32)
//   - Vectorized uint4 quantizer (GS=256) writing segment-major xq
//     `[units32, M_pad, 32]` int8 followed immediately by `x_meta[units, M_pad]`
//     `float2(scale, qsum_tot)` in the same pooled `act` buffer.
//   - Full-warp 2-seg/stage `cp.async.cg`, K=256 INT32 accum, 0% warp tail idle
//     (requires `K % 512 == 0` for 8-warp GEMM), 0 B spills, `carveout = 50`.
// ============================================================================
__device__ __forceinline__ void kqf_mma_v(
    const unsigned int a0, const unsigned int a1, const unsigned int a2,
    const unsigned int a3, const unsigned int b0, const unsigned int b1,
    int& c0, int& c1, int& c2, int& c3) {
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+r"(c0), "+r"(c1), "+r"(c2), "+r"(c3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

extern "C" __global__ __launch_bounds__(256)
void mlx_node_kquant_quantize_few_q4ku_segmajor(
    const nv_bfloat16* __restrict__ x,
    unsigned char* __restrict__ act,
    int M, int M_pad, int K) {
  const int units = K >> 8;
  const int total_groups = units * M_pad;
  const int group = (static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
  const int lane = threadIdx.x & 31;
  if (group >= total_groups) return;
  const int unit = group / M_pad;
  const int row = group - unit * M_pad;
  const int s = lane >> 2;
  const int sub = lane & 3;
  const size_t dst_off =
      ((static_cast<size_t>(unit * 8 + s) * M_pad + row) << 5) + sub * 8;
  float2* x_meta = reinterpret_cast<float2*>(act + static_cast<size_t>(M_pad) * K);
  if (row >= M) {
    *reinterpret_cast<uint2*>(act + dst_off) = make_uint2(0u, 0u);
    if (lane == 0) x_meta[group] = make_float2(0.0f, 0.0f);
    return;
  }
  const uint4 raw = *reinterpret_cast<const uint4*>(
      x + static_cast<size_t>(row) * K + static_cast<size_t>(unit) * 256 + lane * 8);
  const __nv_bfloat162* pairs = reinterpret_cast<const __nv_bfloat162*>(&raw);
  float v[8];
  float amax = 0.0f;
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const float2 f = __bfloat1622float2(pairs[k]);
    v[2 * k] = f.x;
    v[2 * k + 1] = f.y;
    amax = fmaxf(amax, fmaxf(fabsf(f.x), fabsf(f.y)));
  }
#pragma unroll
  for (int shift = 1; shift < 32; shift <<= 1) {
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, shift, 32));
  }
  const bool valid = (amax > 1e-17f) && isfinite(amax);
  const float inv = valid ? (127.0f / amax) : 0.0f;
  int q[8];
  int qsum = 0;
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    q[k] = valid ? static_cast<int>(rintf(v[k] * inv)) : 0;
    qsum += q[k];
  }
#pragma unroll
  for (int shift = 1; shift < 32; shift <<= 1) {
    qsum += __shfl_xor_sync(0xffffffffu, qsum, shift, 32);
  }
  uint2 packed;
  packed.x = static_cast<unsigned int>(q[0] & 0xff) |
      (static_cast<unsigned int>(q[1] & 0xff) << 8) |
      (static_cast<unsigned int>(q[2] & 0xff) << 16) |
      (static_cast<unsigned int>(q[3] & 0xff) << 24);
  packed.y = static_cast<unsigned int>(q[4] & 0xff) |
      (static_cast<unsigned int>(q[5] & 0xff) << 8) |
      (static_cast<unsigned int>(q[6] & 0xff) << 16) |
      (static_cast<unsigned int>(q[7] & 0xff) << 24);
  *reinterpret_cast<uint2*>(act + dst_off) = packed;
  if (lane == 0) {
    x_meta[group] =
        make_float2(valid ? (amax * (1.0f / 127.0f)) : 0.0f, static_cast<float>(qsum));
  }
}

template <int M_TILES>
__device__ __forceinline__ void kqf_q4ku_d2a_int8_kloop(
    const uint4* __restrict__ w_u4,
    const unsigned char* __restrict__ biases,
    const unsigned int* __restrict__ xq_u32,
    const float2* __restrict__ x_meta,
    int M_pad,
    int tile_id, int base_in_tile,
    int units, int units32, int segs_per_warp, int g_start,
    int lane, int g, int t,
    uint4 (*s_seg)[2][16],
    float (&total)[M_TILES][4]) {
  int iacc[M_TILES][4];
#pragma unroll
  for (int mt = 0; mt < M_TILES; ++mt) {
    total[mt][0] = total[mt][1] = total[mt][2] = total[mt][3] = 0.0f;
    iacc[mt][0] = iacc[mt][1] = iacc[mt][2] = iacc[mt][3] = 0;
  }
  const int dma_sub = lane >> 4;
  const int dma_row = lane & 15;
  const int n_pairs = segs_per_warp >> 1;
  auto load_pair_dma = [&](int st, int g_base) {
    const uint4* src = w_u4 +
        (static_cast<size_t>(tile_id) * units32 + g_base + dma_sub) * 64 +
        base_in_tile;
    kqf_cp_async16(&s_seg[st][dma_sub][dma_row], src + dma_row);
    kqf_cp_commit();
  };
  if (n_pairs > 0) load_pair_dma(0, g_start);

  int cur_unit = -1;
  float d0 = 0.0f, dmin0 = 0.0f, d1 = 0.0f, dmin1 = 0.0f;
  for (int pair = 0; pair < n_pairs; ++pair) {
    const int cur = pair & 1;
    const int nxt = cur ^ 1;
    if (pair + 1 < n_pairs) {
      load_pair_dma(nxt, g_start + (pair + 1) * 2);
      kqf_cp_wait<1>();
    } else {
      kqf_cp_wait<0>();
    }
    __syncwarp();
#pragma unroll
    for (int sub = 0; sub < 2; ++sub) {
      const int step = pair * 2 + sub;
      const int g_seg = g_start + step;
      const int unit = g_seg >> 3;
      const int s = g_seg & 7;
      if (unit != cur_unit) {
        cur_unit = unit;
        const size_t sb0 =
            (static_cast<size_t>(tile_id) * units + unit) * 64 + base_in_tile + g;
        const float2 b0 = *reinterpret_cast<const float2*>(biases + sb0 * 8);
        const float2 b1 = *reinterpret_cast<const float2*>(biases + (sb0 + 8) * 8);
        d0 = b0.x; dmin0 = b0.y; d1 = b1.x; dmin1 = b1.y;
        if (s == 0) {
          const float2* xm_row = x_meta + static_cast<size_t>(unit) * M_pad;
#pragma unroll
          for (int mt = 0; mt < M_TILES; ++mt) {
            const float2 m0 = xm_row[mt * 8 + 2 * t];
            const float2 m1 = xm_row[mt * 8 + 2 * t + 1];
            const float xs0 = m0.x * m0.y;
            const float xs1 = m1.x * m1.y;
            total[mt][0] = fmaf(dmin0, xs0, total[mt][0]);
            total[mt][1] = fmaf(dmin0, xs1, total[mt][1]);
            total[mt][2] = fmaf(dmin1, xs0, total[mt][2]);
            total[mt][3] = fmaf(dmin1, xs1, total[mt][3]);
          }
        }
      }
      const unsigned int* seg_smem =
          reinterpret_cast<const unsigned int*>(s_seg[cur][sub]);
      unsigned int a0, a1, a2, a3;
      kqf_load_pair<0>(seg_smem + g * 4, t, a0, a2);
      kqf_load_pair<0>(seg_smem + (g + 8) * 4, t, a1, a3);
      const unsigned int* xseg =
          xq_u32 + (static_cast<size_t>(g_seg) * M_pad + g) * 8;
#pragma unroll
      for (int mt = 0; mt < M_TILES; ++mt) {
        const unsigned int* xp = xseg + mt * 64;
        kqf_mma_v(
            a0, a1, a2, a3, xp[t], xp[4 + t],
            iacc[mt][0], iacc[mt][1], iacc[mt][2], iacc[mt][3]);
      }
      if (s == 7 || step + 1 == segs_per_warp) {
        const float2* xm_row = x_meta + static_cast<size_t>(unit) * M_pad;
#pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
          const float ra0 = xm_row[mt * 8 + 2 * t].x;
          const float ra1 = xm_row[mt * 8 + 2 * t + 1].x;
          total[mt][0] = fmaf(d0 * ra0, static_cast<float>(iacc[mt][0]), total[mt][0]);
          total[mt][1] = fmaf(d0 * ra1, static_cast<float>(iacc[mt][1]), total[mt][1]);
          total[mt][2] = fmaf(d1 * ra0, static_cast<float>(iacc[mt][2]), total[mt][2]);
          total[mt][3] = fmaf(d1 * ra1, static_cast<float>(iacc[mt][3]), total[mt][3]);
          iacc[mt][0] = iacc[mt][1] = iacc[mt][2] = iacc[mt][3] = 0;
        }
      }
    }
  }
}

template <int M_TILES>
__global__ __launch_bounds__(256, 2)
void mlx_node_kquant_q4ku_int8_b16_gemm(
    const unsigned int* __restrict__ w,
    const unsigned char* __restrict__ biases,
    const unsigned char* __restrict__ act,
    nv_bfloat16* __restrict__ out,
    int M, int N, int K) {
  constexpr int NUM_WARPS = 8;
  constexpr int M_COLS = M_TILES * 8;
  const int lane = static_cast<int>(threadIdx.x);
  const int warp = static_cast<int>(threadIdx.y);
  const int g = lane >> 2;
  const int t = lane & 3;
  const int row0 = static_cast<int>(blockIdx.x) * 16;
  const int units = K >> 8;
  const int units32 = K >> 5;
  const int segs_per_warp = units32 / NUM_WARPS;
  union SharedBuf {
    uint4 t64_seg[NUM_WARPS][2][2][16];
    float partials[NUM_WARPS * 16 * 16];
  };
  __shared__ SharedBuf smem;
  const unsigned int* xq_u32 = reinterpret_cast<const unsigned int*>(act);
  const float2* x_meta =
      reinterpret_cast<const float2*>(act + static_cast<size_t>(M_COLS) * K);
  float total[M_TILES][4];
  kqf_q4ku_d2a_int8_kloop<M_TILES>(
      reinterpret_cast<const uint4*>(w), biases, xq_u32, x_meta,
      M_COLS, row0 >> 6, row0 & 63, units, units32,
      segs_per_warp, warp * segs_per_warp, lane, g, t, smem.t64_seg[warp], total);
  constexpr int PASSES = (M_TILES + 1) / 2;
  const int flat = warp * 32 + lane;
#pragma unroll
  for (int pass = 0; pass < PASSES; ++pass) {
    __syncthreads();
    const int mt0 = pass * 2;
    const int mt_cnt = min(2, M_TILES - mt0);
#pragma unroll
    for (int dm = 0; dm < 2; ++dm) {
      if (dm < mt_cnt) {
        const int mt = mt0 + dm;
        smem.partials[(warp * 16 + g) * 16 + dm * 8 + 2 * t] = total[mt][0];
        smem.partials[(warp * 16 + g) * 16 + dm * 8 + 2 * t + 1] = total[mt][1];
        smem.partials[(warp * 16 + g + 8) * 16 + dm * 8 + 2 * t] = total[mt][2];
        smem.partials[(warp * 16 + g + 8) * 16 + dm * 8 + 2 * t + 1] = total[mt][3];
      }
    }
    __syncthreads();
    const int cl = flat >> 4;
    const int row = flat & 15;
    const int col = pass * 16 + cl;
    if (cl < mt_cnt * 8 && col < M && row0 + row < N) {
      float sum = 0.0f;
#pragma unroll
      for (int ww = 0; ww < NUM_WARPS; ++ww) {
        sum += smem.partials[(ww * 16 + row) * 16 + cl];
      }
      out[static_cast<size_t>(col) * N + row0 + row] = __float2bfloat16(sum);
    }
  }
}
)cuda"
R"cuda(
template <int M_TILES>
__global__ __launch_bounds__(256, 2)
void mlx_node_kquant_q4ku_int8_b16_swiglu(
    const unsigned int* __restrict__ w,
    const unsigned char* __restrict__ biases,
    const unsigned char* __restrict__ act,
    nv_bfloat16* __restrict__ out,
    int M, int I, int K) {
  constexpr int M_COLS = M_TILES * 8;
  const int lane = static_cast<int>(threadIdx.x);
  const int warp = static_cast<int>(threadIdx.y);
  const int g = lane >> 2;
  const int t = lane & 3;
  const int row0 = static_cast<int>(blockIdx.x) * 16;
  const int units = K >> 8;
  const int units32 = K >> 5;
  const unsigned int* xq_u32 = reinterpret_cast<const unsigned int*>(act);
  const float2* x_meta =
      reinterpret_cast<const float2*>(act + static_cast<size_t>(M_COLS) * K);

  if constexpr (M_TILES <= 2) {
    constexpr int NUM_WARPS = 8;
    const int tile_g = row0 >> 6;
    const int tile_u = tile_g + (I >> 6);
    const int base_in_tile = row0 & 63;
    const int segs_per_warp = units32 / NUM_WARPS;
    const int g_start = warp * segs_per_warp;
    union SharedBuf {
      uint4 t64_seg[2][2][NUM_WARPS][16];
      float partials[2][NUM_WARPS * 16 * M_COLS];
    };
    __shared__ SharedBuf smem;
    const uint4* w_u4 = reinterpret_cast<const uint4*>(w);
    const int dma_is_u = lane >> 4;
    const int dma_loc = lane & 15;
    const int dma_tile = dma_is_u ? tile_u : tile_g;
    float total_g[M_TILES][4], total_u[M_TILES][4];
    int iacc_g[M_TILES][4], iacc_u[M_TILES][4];
#pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
      total_g[mt][0] = total_g[mt][1] = total_g[mt][2] = total_g[mt][3] = 0.0f;
      total_u[mt][0] = total_u[mt][1] = total_u[mt][2] = total_u[mt][3] = 0.0f;
      iacc_g[mt][0] = iacc_g[mt][1] = iacc_g[mt][2] = iacc_g[mt][3] = 0;
      iacc_u[mt][0] = iacc_u[mt][1] = iacc_u[mt][2] = iacc_u[mt][3] = 0;
    }
    if (segs_per_warp > 0) {
      const uint4* src = w_u4 +
          (static_cast<size_t>(dma_tile) * units32 + g_start) * 64 + base_in_tile;
      kqf_cp_async16(&smem.t64_seg[0][dma_is_u][warp][dma_loc], src + dma_loc);
      kqf_cp_commit();
    }
    int cur_unit = -1;
    float dg0 = 0.0f, dmg0 = 0.0f, dg1 = 0.0f, dmg1 = 0.0f;
    float du0 = 0.0f, dmu0 = 0.0f, du1 = 0.0f, dmu1 = 0.0f;
    for (int step = 0; step < segs_per_warp; ++step) {
      const int g_seg = g_start + step;
      const int cur = step & 1;
      const int nxt = cur ^ 1;
      if (step + 1 < segs_per_warp) {
        const uint4* src = w_u4 +
            (static_cast<size_t>(dma_tile) * units32 + g_seg + 1) * 64 + base_in_tile;
        kqf_cp_async16(&smem.t64_seg[nxt][dma_is_u][warp][dma_loc], src + dma_loc);
        kqf_cp_commit();
        kqf_cp_wait<1>();
      } else {
        kqf_cp_wait<0>();
      }
      __syncwarp();
      const int unit = g_seg >> 3;
      const int s = g_seg & 7;
      if (unit != cur_unit) {
        cur_unit = unit;
        const size_t sbg =
            (static_cast<size_t>(tile_g) * units + unit) * 64 + base_in_tile + g;
        const size_t sbu =
            (static_cast<size_t>(tile_u) * units + unit) * 64 + base_in_tile + g;
        const float2 bg0 = *reinterpret_cast<const float2*>(biases + sbg * 8);
        const float2 bg1 = *reinterpret_cast<const float2*>(biases + (sbg + 8) * 8);
        const float2 bu0 = *reinterpret_cast<const float2*>(biases + sbu * 8);
        const float2 bu1 = *reinterpret_cast<const float2*>(biases + (sbu + 8) * 8);
        dg0 = bg0.x; dmg0 = bg0.y; dg1 = bg1.x; dmg1 = bg1.y;
        du0 = bu0.x; dmu0 = bu0.y; du1 = bu1.x; dmu1 = bu1.y;
        if (s == 0) {
          const float2* xm_row = x_meta + static_cast<size_t>(unit) * M_COLS;
#pragma unroll
          for (int mt = 0; mt < M_TILES; ++mt) {
            const float2 m0 = xm_row[mt * 8 + 2 * t];
            const float2 m1 = xm_row[mt * 8 + 2 * t + 1];
            const float xs0 = m0.x * m0.y;
            const float xs1 = m1.x * m1.y;
            total_g[mt][0] = fmaf(dmg0, xs0, total_g[mt][0]);
            total_g[mt][1] = fmaf(dmg0, xs1, total_g[mt][1]);
            total_g[mt][2] = fmaf(dmg1, xs0, total_g[mt][2]);
            total_g[mt][3] = fmaf(dmg1, xs1, total_g[mt][3]);
            total_u[mt][0] = fmaf(dmu0, xs0, total_u[mt][0]);
            total_u[mt][1] = fmaf(dmu0, xs1, total_u[mt][1]);
            total_u[mt][2] = fmaf(dmu1, xs0, total_u[mt][2]);
            total_u[mt][3] = fmaf(dmu1, xs1, total_u[mt][3]);
          }
        }
      }
      const unsigned int* sg =
          reinterpret_cast<const unsigned int*>(smem.t64_seg[cur][0][warp]);
      const unsigned int* su =
          reinterpret_cast<const unsigned int*>(smem.t64_seg[cur][1][warp]);
      unsigned int ag0, ag1, ag2, ag3, au0, au1, au2, au3;
      kqf_load_pair<0>(sg + g * 4, t, ag0, ag2);
      kqf_load_pair<0>(sg + (g + 8) * 4, t, ag1, ag3);
      kqf_load_pair<0>(su + g * 4, t, au0, au2);
      kqf_load_pair<0>(su + (g + 8) * 4, t, au1, au3);
      const unsigned int* xseg =
          xq_u32 + (static_cast<size_t>(g_seg) * M_COLS + g) * 8;
#pragma unroll
      for (int mt = 0; mt < M_TILES; ++mt) {
        const unsigned int* xp = xseg + mt * 64;
        const unsigned int qb0 = xp[t];
        const unsigned int qb1 = xp[4 + t];
        kqf_mma_v(
            ag0, ag1, ag2, ag3, qb0, qb1,
            iacc_g[mt][0], iacc_g[mt][1], iacc_g[mt][2], iacc_g[mt][3]);
        kqf_mma_v(
            au0, au1, au2, au3, qb0, qb1,
            iacc_u[mt][0], iacc_u[mt][1], iacc_u[mt][2], iacc_u[mt][3]);
      }
      if (s == 7 || step + 1 == segs_per_warp) {
        const float2* xm_row = x_meta + static_cast<size_t>(unit) * M_COLS;
#pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
          const float ra0 = xm_row[mt * 8 + 2 * t].x;
          const float ra1 = xm_row[mt * 8 + 2 * t + 1].x;
          total_g[mt][0] = fmaf(dg0 * ra0, static_cast<float>(iacc_g[mt][0]), total_g[mt][0]);
          total_g[mt][1] = fmaf(dg0 * ra1, static_cast<float>(iacc_g[mt][1]), total_g[mt][1]);
          total_g[mt][2] = fmaf(dg1 * ra0, static_cast<float>(iacc_g[mt][2]), total_g[mt][2]);
          total_g[mt][3] = fmaf(dg1 * ra1, static_cast<float>(iacc_g[mt][3]), total_g[mt][3]);
          total_u[mt][0] = fmaf(du0 * ra0, static_cast<float>(iacc_u[mt][0]), total_u[mt][0]);
          total_u[mt][1] = fmaf(du0 * ra1, static_cast<float>(iacc_u[mt][1]), total_u[mt][1]);
          total_u[mt][2] = fmaf(du1 * ra0, static_cast<float>(iacc_u[mt][2]), total_u[mt][2]);
          total_u[mt][3] = fmaf(du1 * ra1, static_cast<float>(iacc_u[mt][3]), total_u[mt][3]);
          iacc_g[mt][0] = iacc_g[mt][1] = iacc_g[mt][2] = iacc_g[mt][3] = 0;
          iacc_u[mt][0] = iacc_u[mt][1] = iacc_u[mt][2] = iacc_u[mt][3] = 0;
        }
      }
    }
    __syncthreads();
#pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
      smem.partials[0][(warp * 16 + g) * M_COLS + mt * 8 + 2 * t] = total_g[mt][0];
      smem.partials[0][(warp * 16 + g) * M_COLS + mt * 8 + 2 * t + 1] = total_g[mt][1];
      smem.partials[0][(warp * 16 + g + 8) * M_COLS + mt * 8 + 2 * t] = total_g[mt][2];
      smem.partials[0][(warp * 16 + g + 8) * M_COLS + mt * 8 + 2 * t + 1] = total_g[mt][3];
      smem.partials[1][(warp * 16 + g) * M_COLS + mt * 8 + 2 * t] = total_u[mt][0];
      smem.partials[1][(warp * 16 + g) * M_COLS + mt * 8 + 2 * t + 1] = total_u[mt][1];
      smem.partials[1][(warp * 16 + g + 8) * M_COLS + mt * 8 + 2 * t] = total_u[mt][2];
      smem.partials[1][(warp * 16 + g + 8) * M_COLS + mt * 8 + 2 * t + 1] = total_u[mt][3];
    }
    __syncthreads();
    const int flat = warp * 32 + lane;
    constexpr int total_out = 16 * M_COLS;
    if (flat < total_out) {
      const int col = flat >> 4;
      const int row = flat & 15;
      if (col < M && row0 + row < I) {
        float vg = 0.0f, vu = 0.0f;
#pragma unroll
        for (int ww = 0; ww < NUM_WARPS; ++ww) {
          vg += smem.partials[0][(ww * 16 + row) * M_COLS + col];
          vu += smem.partials[1][(ww * 16 + row) * M_COLS + col];
        }
        out[static_cast<size_t>(col) * I + row0 + row] =
            __float2bfloat16(kqf_swiglu_f32(vg, vu));
      }
    }
  } else {
    constexpr int K_WARPS = 4;
    const int is_up = warp >> 2;
    const int kw = warp & 3;
    const int tile_id = (row0 >> 6) + is_up * (I >> 6);
    const int segs_per_warp = units32 / K_WARPS;
    union SharedBuf {
      uint4 t64_seg[8][2][2][16];
      float partials[2][4 * 16 * 16];
    };
    __shared__ SharedBuf smem;
    float total[M_TILES][4];
    kqf_q4ku_d2a_int8_kloop<M_TILES>(
        reinterpret_cast<const uint4*>(w), biases, xq_u32, x_meta,
        M_COLS, tile_id, row0 & 63, units, units32,
        segs_per_warp, kw * segs_per_warp, lane, g, t, smem.t64_seg[warp], total);
    constexpr int PASSES = (M_TILES + 1) / 2;
    const int flat = warp * 32 + lane;
#pragma unroll
    for (int pass = 0; pass < PASSES; ++pass) {
      __syncthreads();
      const int mt0 = pass * 2;
      const int mt_cnt = min(2, M_TILES - mt0);
#pragma unroll
      for (int dm = 0; dm < 2; ++dm) {
        if (dm < mt_cnt) {
          const int mt = mt0 + dm;
          smem.partials[is_up][(kw * 16 + g) * 16 + dm * 8 + 2 * t] = total[mt][0];
          smem.partials[is_up][(kw * 16 + g) * 16 + dm * 8 + 2 * t + 1] = total[mt][1];
          smem.partials[is_up][(kw * 16 + g + 8) * 16 + dm * 8 + 2 * t] = total[mt][2];
          smem.partials[is_up][(kw * 16 + g + 8) * 16 + dm * 8 + 2 * t + 1] = total[mt][3];
        }
      }
      __syncthreads();
      const int cl = flat >> 4;
      const int row = flat & 15;
      const int col = pass * 16 + cl;
      if (cl < mt_cnt * 8 && col < M && row0 + row < I) {
        float vg = 0.0f, vu = 0.0f;
#pragma unroll
        for (int ww = 0; ww < K_WARPS; ++ww) {
          vg += smem.partials[0][(ww * 16 + row) * 16 + cl];
          vu += smem.partials[1][(ww * 16 + row) * 16 + cl];
        }
        out[static_cast<size_t>(col) * I + row0 + row] =
            __float2bfloat16(kqf_swiglu_f32(vg, vu));
      }
    }
  }
}
)cuda"
R"cuda(
// ============================================================================
// Exact W4A16 Direct-BF16 `q4ku@t64` LM Head Kernels (`Cand D-1a`, M = 5..32)
//   - Pre-sum helper computes `xsum[unit, m]` once across K (<= 3.3 KB -> L1).
//   - 8 warps, BN=16, full-warp 2-seg/stage `cp.async.cg`, K=256 single-scale
//     accum, `carveout = 50`, 0 B spills, exact W4A16 bit-for-bit match between
//     `lm_f32` and `lm_argmax`.
// ============================================================================
extern "C" __global__ __launch_bounds__(256)
void mlx_node_kquant_q4ku_xsum_bf16(
    const nv_bfloat16* __restrict__ x,
    float* __restrict__ xsum_u,
    int M, int M_pad, int K) {
  const int units = K >> 8;
  const int group = (static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
  const int lane = threadIdx.x & 31;
  if (group >= units * M_pad) return;
  const int unit = group / M_pad;
  const int row = group - unit * M_pad;
  if (row >= M) {
    if (lane == 0) xsum_u[group] = 0.0f;
    return;
  }
  const uint4 raw = *reinterpret_cast<const uint4*>(
      x + static_cast<size_t>(row) * K + static_cast<size_t>(unit) * 256 + lane * 8);
  const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&raw);
  const float2 f0 = __bfloat1622float2(p[0]);
  const float2 f1 = __bfloat1622float2(p[1]);
  const float2 f2 = __bfloat1622float2(p[2]);
  const float2 f3 = __bfloat1622float2(p[3]);
  float s = ((f0.x + f0.y) + (f1.x + f1.y)) + ((f2.x + f2.y) + (f3.x + f3.y));
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    s += __shfl_xor_sync(0xffffffffu, s, off);
  }
  if (lane == 0) xsum_u[group] = s;
}

template <int M_TILES>
__device__ __forceinline__ void kqf_q4ku_d1a_bf16_lm_kloop(
    const uint4* __restrict__ w_u4,
    const unsigned char* __restrict__ biases,
    const unsigned int* __restrict__ x_u32_base,
    const float* __restrict__ xsum_u,
    size_t x_stride_u32, int M, int M_pad,
    int tile_id, int base_in_tile,
    int units, int units32, int segs_per_warp, int g_start,
    int lane, int g, int t,
    uint4 (*s_seg)[2][16],
    float (&total)[M_TILES][4]) {
#pragma unroll
  for (int mt = 0; mt < M_TILES; ++mt) {
    total[mt][0] = total[mt][1] = total[mt][2] = total[mt][3] = 0.0f;
  }
  const int dma_sub = lane >> 4;
  const int dma_row = lane & 15;
  const int n_pairs = segs_per_warp >> 1;
  auto load_pair_dma = [&](int st, int g_base) {
    const uint4* src = w_u4 +
        (static_cast<size_t>(tile_id) * units32 + g_base + dma_sub) * 64 +
        base_in_tile;
    kqf_cp_async16(&s_seg[st][dma_sub][dma_row], src + dma_row);
    kqf_cp_commit();
  };
  if (n_pairs > 0) load_pair_dma(0, g_start);

  int cur_unit = -1;
  float d0 = 0.0f, dmin0 = 0.0f, d1 = 0.0f, dmin1 = 0.0f;
  float udot[M_TILES][4];
#pragma unroll
  for (int mt = 0; mt < M_TILES; ++mt) {
    udot[mt][0] = udot[mt][1] = udot[mt][2] = udot[mt][3] = 0.0f;
  }

  for (int pair = 0; pair < n_pairs; ++pair) {
    const int cur = pair & 1;
    const int nxt = cur ^ 1;
    if (pair + 1 < n_pairs) {
      load_pair_dma(nxt, g_start + (pair + 1) * 2);
      kqf_cp_wait<1>();
    } else {
      kqf_cp_wait<0>();
    }
    __syncwarp();
#pragma unroll
    for (int sub = 0; sub < 2; ++sub) {
      const int step = pair * 2 + sub;
      const int g_seg = g_start + step;
      const int unit = g_seg >> 3;
      const int s = g_seg & 7;
      if (unit != cur_unit) {
        cur_unit = unit;
        const size_t sb0 =
            (static_cast<size_t>(tile_id) * units + unit) * 64 + base_in_tile + g;
        const float2 b0 = *reinterpret_cast<const float2*>(biases + sb0 * 8);
        const float2 b1 = *reinterpret_cast<const float2*>(biases + (sb0 + 8) * 8);
        d0 = b0.x; dmin0 = b0.y; d1 = b1.x; dmin1 = b1.y;
        if (s == 0) {
          const float* xs_row = xsum_u + static_cast<size_t>(unit) * M_pad;
#pragma unroll
          for (int mt = 0; mt < M_TILES; ++mt) {
            const float xs0 = xs_row[mt * 8 + 2 * t];
            const float xs1 = xs_row[mt * 8 + 2 * t + 1];
            total[mt][0] = fmaf(dmin0, xs0, total[mt][0]);
            total[mt][1] = fmaf(dmin0, xs1, total[mt][1]);
            total[mt][2] = fmaf(dmin1, xs0, total[mt][2]);
            total[mt][3] = fmaf(dmin1, xs1, total[mt][3]);
          }
        }
      }
      const unsigned char* s0 =
          reinterpret_cast<const unsigned char*>(&s_seg[cur][sub][g]);
      const unsigned char* s1 =
          reinterpret_cast<const unsigned char*>(&s_seg[cur][sub][g + 8]);
      const unsigned int a0_0 = kqf_q4k_unpack_bf16x2(s0[t]);
      const unsigned int a1_0 = kqf_q4k_unpack_bf16x2(s1[t]);
      const unsigned int a2_0 = kqf_q4k_unpack_bf16x2(s0[4 + t]);
      const unsigned int a3_0 = kqf_q4k_unpack_bf16x2(s1[4 + t]);
      const unsigned int a0_1 = kqf_q4k_unpack_bf16x2(s0[8 + t]);
      const unsigned int a1_1 = kqf_q4k_unpack_bf16x2(s1[8 + t]);
      const unsigned int a2_1 = kqf_q4k_unpack_bf16x2(s0[12 + t]);
      const unsigned int a3_1 = kqf_q4k_unpack_bf16x2(s1[12 + t]);
      const size_t seg_u32_off = static_cast<size_t>(g_seg) * 16;
#pragma unroll
      for (int mt = 0; mt < M_TILES; ++mt) {
        const int m_idx = mt * 8 + g;
        unsigned int b0_0 = 0u, b1_0 = 0u, b0_1 = 0u, b1_1 = 0u;
        if (m_idx < M) {
          const unsigned int* xp =
              x_u32_base + static_cast<size_t>(m_idx) * x_stride_u32 + seg_u32_off;
          b0_0 = xp[t]; b1_0 = xp[4 + t]; b0_1 = xp[8 + t]; b1_1 = xp[12 + t];
        }
        kqf_mma_m16n8k16_bf16(
            udot[mt][0], udot[mt][1], udot[mt][2], udot[mt][3],
            a0_0, a1_0, a2_0, a3_0, b0_0, b1_0);
        kqf_mma_m16n8k16_bf16(
            udot[mt][0], udot[mt][1], udot[mt][2], udot[mt][3],
            a0_1, a1_1, a2_1, a3_1, b0_1, b1_1);
      }
      if (s == 7 || step + 1 == segs_per_warp) {
#pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
          total[mt][0] = fmaf(d0, udot[mt][0], total[mt][0]);
          total[mt][1] = fmaf(d0, udot[mt][1], total[mt][1]);
          total[mt][2] = fmaf(d1, udot[mt][2], total[mt][2]);
          total[mt][3] = fmaf(d1, udot[mt][3], total[mt][3]);
          udot[mt][0] = udot[mt][1] = udot[mt][2] = udot[mt][3] = 0.0f;
        }
      }
    }
  }
}

template <int M_TILES>
__global__ __launch_bounds__(256, 2)
void mlx_node_kquant_q4ku_bf16_b16_lm_f32(
    const unsigned int* __restrict__ w,
    const unsigned char* __restrict__ biases,
    const nv_bfloat16* __restrict__ x,
    const float* __restrict__ xsum_u,
    float* __restrict__ out,
    int M, int N, int K) {
  constexpr int NUM_WARPS = 8;
  constexpr int M_COLS = M_TILES * 8;
  const int lane = static_cast<int>(threadIdx.x);
  const int warp = static_cast<int>(threadIdx.y);
  const int g = lane >> 2;
  const int t = lane & 3;
  const int row0 = static_cast<int>(blockIdx.x) * 16;
  const int units = K >> 8;
  const int units32 = K >> 5;
  const int segs_per_warp = units32 / NUM_WARPS;
  union SharedBuf {
    uint4 t64_seg[NUM_WARPS][2][2][16];
    float partials[NUM_WARPS * 16 * 16];
  };
  __shared__ SharedBuf smem;
  float total[M_TILES][4];
  kqf_q4ku_d1a_bf16_lm_kloop<M_TILES>(
      reinterpret_cast<const uint4*>(w), biases, reinterpret_cast<const unsigned int*>(x),
      xsum_u, static_cast<size_t>(K >> 1), M, M_COLS, row0 >> 6, row0 & 63,
      units, units32, segs_per_warp, warp * segs_per_warp, lane, g, t,
      smem.t64_seg[warp], total);
  constexpr int PASSES = (M_TILES + 1) / 2;
  const int flat = warp * 32 + lane;
#pragma unroll
  for (int pass = 0; pass < PASSES; ++pass) {
    __syncthreads();
    const int mt0 = pass * 2;
    const int mt_cnt = min(2, M_TILES - mt0);
#pragma unroll
    for (int dm = 0; dm < 2; ++dm) {
      if (dm < mt_cnt) {
        const int mt = mt0 + dm;
        smem.partials[(warp * 16 + g) * 16 + dm * 8 + 2 * t] = total[mt][0];
        smem.partials[(warp * 16 + g) * 16 + dm * 8 + 2 * t + 1] = total[mt][1];
        smem.partials[(warp * 16 + g + 8) * 16 + dm * 8 + 2 * t] = total[mt][2];
        smem.partials[(warp * 16 + g + 8) * 16 + dm * 8 + 2 * t + 1] = total[mt][3];
      }
    }
    __syncthreads();
    const int cl = flat >> 4;
    const int row = flat & 15;
    const int col = pass * 16 + cl;
    if (cl < mt_cnt * 8 && col < M && row0 + row < N) {
      float sum = 0.0f;
#pragma unroll
      for (int ww = 0; ww < NUM_WARPS; ++ww) {
        sum += smem.partials[(ww * 16 + row) * 16 + cl];
      }
      out[static_cast<size_t>(col) * N + row0 + row] = sum;
    }
  }
}

template <int M_TILES>
__global__ __launch_bounds__(256, 2)
void mlx_node_kquant_q4ku_bf16_b16_lm_argmax(
    const unsigned int* __restrict__ w,
    const unsigned char* __restrict__ biases,
    const nv_bfloat16* __restrict__ x,
    const float* __restrict__ xsum_u,
    unsigned int* __restrict__ partial_keys,
    int* __restrict__ partial_idxs,
    int M, int V, int K, float softcap) {
  constexpr int NUM_WARPS = 8;
  constexpr int M_COLS = M_TILES * 8;
  const int lane = static_cast<int>(threadIdx.x);
  const int warp = static_cast<int>(threadIdx.y);
  const int g = lane >> 2;
  const int t = lane & 3;
  const int bid = static_cast<int>(blockIdx.x);
  const int num_ctas = static_cast<int>(gridDim.x);
  const int num_tiles = V >> 4;
  const int tiles_per_cta = (num_tiles + num_ctas - 1) / num_ctas;
  const int rt_start = bid * tiles_per_cta;
  const int rt_end = min(rt_start + tiles_per_cta, num_tiles);
  const int units = K >> 8;
  const int units32 = K >> 5;
  const int segs_per_warp = units32 / NUM_WARPS;
  union SharedBuf {
    uint4 t64_seg[NUM_WARPS][2][2][16];
    float partials[NUM_WARPS * 16 * 16];
  };
  __shared__ SharedBuf smem;
  __shared__ unsigned int cta_best_k[M_COLS];
  __shared__ int cta_best_i[M_COLS];
  const int flat = warp * 32 + lane;
  if (flat < M_COLS) {
    cta_best_k[flat] = 0u;
    cta_best_i[flat] = -1;
  }
  __syncthreads();
  for (int rt = rt_start; rt < rt_end; ++rt) {
    const int row0 = rt * 16;
    float total[M_TILES][4];
    kqf_q4ku_d1a_bf16_lm_kloop<M_TILES>(
        reinterpret_cast<const uint4*>(w), biases, reinterpret_cast<const unsigned int*>(x),
        xsum_u, static_cast<size_t>(K >> 1), M, M_COLS, row0 >> 6, row0 & 63,
        units, units32, segs_per_warp, warp * segs_per_warp, lane, g, t,
        smem.t64_seg[warp], total);
    constexpr int PASSES = (M_TILES + 1) / 2;
#pragma unroll
    for (int pass = 0; pass < PASSES; ++pass) {
      __syncthreads();
      const int mt0 = pass * 2;
      const int mt_cnt = min(2, M_TILES - mt0);
#pragma unroll
      for (int dm = 0; dm < 2; ++dm) {
        if (dm < mt_cnt) {
          const int mt = mt0 + dm;
          smem.partials[(warp * 16 + g) * 16 + dm * 8 + 2 * t] = total[mt][0];
          smem.partials[(warp * 16 + g) * 16 + dm * 8 + 2 * t + 1] = total[mt][1];
          smem.partials[(warp * 16 + g + 8) * 16 + dm * 8 + 2 * t] = total[mt][2];
          smem.partials[(warp * 16 + g + 8) * 16 + dm * 8 + 2 * t + 1] = total[mt][3];
        }
      }
      __syncthreads();
      for (int cl = warp; cl < mt_cnt * 8; cl += NUM_WARPS) {
        const int m = pass * 16 + cl;
        if (m < M) {
          unsigned int ck = 0u;
          int ci = -1;
          if (lane < 16) {
            float sum = 0.0f;
#pragma unroll
            for (int ww = 0; ww < NUM_WARPS; ++ww) {
              sum += smem.partials[(ww * 16 + lane) * 16 + cl];
            }
            ck = kqf_argmax_float_key(kqf_apply_softcap(sum, softcap));
            ci = row0 + lane;
          }
#pragma unroll
          for (int off = 8; off > 0; off >>= 1) {
            const unsigned int ok = __shfl_xor_sync(0xffffffffu, ck, off);
            const int oi = __shfl_xor_sync(0xffffffffu, ci, off);
            kqf_argmax_key_update(ck, ci, ok, oi);
          }
          if (lane == 0) {
            unsigned int bk = cta_best_k[m];
            int bi = cta_best_i[m];
            kqf_argmax_key_update(bk, bi, ck, ci);
            cta_best_k[m] = bk;
            cta_best_i[m] = bi;
          }
        }
      }
    }
    __syncthreads();
  }
  if (flat < M) {
    partial_keys[static_cast<size_t>(flat) * num_ctas + bid] = cta_best_k[flat];
    partial_idxs[static_cast<size_t>(flat) * num_ctas + bid] = cta_best_i[flat];
  }
}
)cuda"