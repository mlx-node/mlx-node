#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

#include "cuda/hy4/common.h"

#ifdef MLX_NODE_CUDA_ENABLED

#include "cuda/cuda_workspace_registry.h"
#include "mlx/backend/cuda/cublas_utils.h"
#include "mlx/backend/cuda/quantized/qqmm_utils.h"

#include <algorithm>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cwchar>
#include <deque>
#include <list>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace mlx::core::mxfp8_dense_cuda {
namespace {

using namespace mlx_node::hy4_cuda;

static const char mxfp8_dense_source[] =
#include "cuda/ptx_helpers.cu.inc"
#include "cuda/hy4_fp4_helpers.cu.inc"
#include "cuda/mxfp8_dense.cu.inc"
R"cuda(
// ============================================================================
// 2c. High-Occupancy BF16-Activation x MXFP8-Weight Prefill GEMM
//     (BM=32, BN=64, BK=64, 4 warps = 128 thr, 16.25 KB SMEM, optional Split-K)
//     Fills all 48 SMs for short-prefill M=33..128 / narrow N=512..2048 without
//     BM=64 padding waste; 16 FP32 acc regs/thread -> 0 spills, 4-6 CTAs/SM.
//     Grid: dim3(ceil(M / 32) * ceil(N / 64), split_k, 1), Block: dim3(32, 4, 1)
// ============================================================================
template <bool SPLIT_K>
__global__ __launch_bounds__(128, 4) void mxfp8_prefill_bf16_bm32_bn64(
    const nv_bfloat16* __restrict__ x,
    const unsigned int* __restrict__ w,
    const unsigned char* __restrict__ scales,
    void* __restrict__ out,
    int M, int N, int K) {
  constexpr int BM = 32;
  constexpr int BN = 64;

  const int num_m_tiles = (M + BM - 1) / BM;
  const int num_n_tiles = (N + BN - 1) / BN;
  constexpr int BAND_M = 4;
  const int lin = static_cast<int>(blockIdx.x);
  const int tiles_per_band = BAND_M * num_n_tiles;
  const int band = lin / tiles_per_band;
  const int in_band = lin - band * tiles_per_band;
  const int band_m0 = band * BAND_M;
  const int band_rows = min(BAND_M, num_m_tiles - band_m0);
  const int n_tile = in_band / band_rows;
  const int m_tile = band_m0 + (in_band - n_tile * band_rows);
  if (n_tile >= num_n_tiles || m_tile >= num_m_tiles) {
    return;
  }

  const int m0 = m_tile * BM;
  const int n0 = n_tile * BN;
  const int cnt = min(BM, M - m0);
  if (cnt <= 0) {
    return;
  }

  const int lane = static_cast<int>(threadIdx.x);
  const int warp = static_cast<int>(threadIdx.y);
  const int tid = warp * 32 + lane;
  const int g = lane >> 2;
  const int t = lane & 3;

  const int split_idx = SPLIT_K ? static_cast<int>(blockIdx.y) : 0;
  const int num_splits = SPLIT_K ? static_cast<int>(gridDim.y) : 1;

  union SharedBuf {
    struct {
      alignas(16) uint4 w[2][BN][4];           // 8,192 B (4 u4s = 64 E4M3 / row)
      alignas(16) uint4 x[2][BM][8];           // 8,192 B (8 u4s = 64 BF16 / row)
      alignas(16) unsigned char sc[2][BN][2];  // 256 B (2 UE8M0 / row)
    } pipe;
    alignas(16) nv_bfloat16 s_out[4][16][16];  // 2,048 B
    alignas(16) float s_out_f32[4][16][17];    // 4,352 B (+1 padded)
  };
  __shared__ SharedBuf sh;

  const int k_steps = K >> 6;  // full 64-elem steps
  const bool has_tail32 = ((K & 63) != 0);
  const int step_start =
      static_cast<int>((static_cast<long long>(k_steps) * split_idx) / num_splits);
  const int step_end =
      static_cast<int>((static_cast<long long>(k_steps) * (split_idx + 1)) / num_splits);
  const int n_steps = step_end - step_start;

  const size_t w_stride_u4 = static_cast<size_t>(K) >> 4;  // K / 16
  const size_t x_stride_u4 = static_cast<size_t>(K) >> 3;  // K / 8
  const size_t sc_stride = static_cast<size_t>(K) >> 5;    // K / 32

  const uint4* w_u4 = reinterpret_cast<const uint4*>(w);
  const uint4* x_u4 = reinterpret_cast<const uint4*>(x);

  const int n_slices = (cnt + 7) >> 3;
  const int load_x_rows = n_slices * 8;

  auto load_stage = [&](int st, int step) {
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int idx = i * 128 + tid;
      const int r = idx >> 2;  // 0..63
      const int c = idx & 3;   // 0..3
      const int gn = n0 + r;
      uint4* dst = &sh.pipe.w[st][r][c ^ (r & 2)];
      if (gn < N) {
        ptx_cp_async16_cg(
            dst, w_u4 + static_cast<size_t>(gn) * w_stride_u4 + static_cast<size_t>(step) * 4 + c);
      } else {
        *dst = make_uint4(0u, 0u, 0u, 0u);
      }
    }
    const int total_x = load_x_rows * 8;
    for (int idx = tid; idx < total_x; idx += 128) {
      const int r = idx >> 3;  // 0..31
      const int c = idx & 7;   // 0..7
      const int gm = m0 + r;
      uint4* dst = &sh.pipe.x[st][r][c ^ ((r & 1) << 2)];
      if (gm < M) {
        ptx_cp_async16_ca(
            dst, x_u4 + static_cast<size_t>(gm) * x_stride_u4 + static_cast<size_t>(step) * 8 + c);
      } else {
        *dst = make_uint4(0u, 0u, 0u, 0u);
      }
    }
    ptx_cp_commit();
    {
      const int sc_r = tid >> 1;  // 0..63
      const int sc_c = tid & 1;   // 0..1
      const int gn = n0 + sc_r;
      sh.pipe.sc[st][sc_r][sc_c] = (gn < N)
          ? scales[static_cast<size_t>(gn) * sc_stride + static_cast<size_t>(step) * 2 + sc_c]
          : 0u;
    }
  };

  float tot[4][4];
#pragma unroll
  for (int ms = 0; ms < 4; ++ms) {
    tot[ms][0] = tot[ms][1] = tot[ms][2] = tot[ms][3] = 0.0f;
  }

  if (n_steps > 0) {
    load_stage(0, step_start);
  }

  const int r0 = warp * 16 + g;
  const int r1 = r0 + 8;
  const int sw0 = r0 & 2;
  const int sw1 = r1 & 2;
  const int half_u2 = t & 1;

#pragma unroll 1
  for (int i = 0; i < n_steps; ++i) {
    const int cur = i & 1;
    const int nxt = i + 1;
    ptx_cp_wait<0>();
    __syncthreads();
    if (nxt < n_steps) {
      load_stage(nxt & 1, step_start + nxt);
    }

#pragma unroll
    for (int grp = 0; grp < 2; ++grp) {
      const int wc = grp * 2 + (t >> 1);
      const uint2 w0 =
          reinterpret_cast<const uint2*>(&sh.pipe.w[cur][r0][wc ^ sw0])[half_u2];
      const uint2 w1 =
          reinterpret_cast<const uint2*>(&sh.pipe.w[cur][r1][wc ^ sw1])[half_u2];

      unsigned int a_lo[4], a_hi[4];
      mxfp8_unpack_w_g32(w0.x, w0.y, w1.x, w1.y, a_lo, a_hi);

      const float sc0 = mxfp8_decode_ue8m0(sh.pipe.sc[cur][r0][grp]);
      const float sc1 = mxfp8_decode_ue8m0(sh.pipe.sc[cur][r1][grp]);
      const int x_col = (grp * 4 + t) ^ ((g & 1) << 2);

#pragma unroll
      for (int ms = 0; ms < 4; ++ms) {
        if (ms < n_slices) {
          const uint4 xv = sh.pipe.x[cur][ms * 8 + g][x_col];
          float d0, d1, d2, d3;
          ptx_mma_m16n8k16_bf16_z(
              d0, d1, d2, d3, a_lo[0], a_lo[1], a_lo[2], a_lo[3], xv.x, xv.y);
          ptx_mma_m16n8k16_bf16(
              d0, d1, d2, d3, a_hi[0], a_hi[1], a_hi[2], a_hi[3], xv.z, xv.w);
          tot[ms][0] = fmaf(sc0, d0, tot[ms][0]);
          tot[ms][1] = fmaf(sc0, d1, tot[ms][1]);
          tot[ms][2] = fmaf(sc1, d2, tot[ms][2]);
          tot[ms][3] = fmaf(sc1, d3, tot[ms][3]);
        }
      }
    }
  }
)cuda"
R"cuda(
  // Handle optional 32-element tail when K % 64 == 32 on the final split.
  if (has_tail32 && split_idx == num_splits - 1) {
    const int grp_global = k_steps * 2;
    const int gn0 = n0 + r0;
    const int gn1 = n0 + r1;
    const size_t w_stride_u2 = static_cast<size_t>(K) >> 3;
    const uint2* w_u2 = reinterpret_cast<const uint2*>(w);
    const uint2 w0 = (gn0 < N)
        ? w_u2[static_cast<size_t>(gn0) * w_stride_u2 + static_cast<size_t>(grp_global) * 4 + t]
        : make_uint2(0u, 0u);
    const uint2 w1 = (gn1 < N)
        ? w_u2[static_cast<size_t>(gn1) * w_stride_u2 + static_cast<size_t>(grp_global) * 4 + t]
        : make_uint2(0u, 0u);

    unsigned int a_lo[4], a_hi[4];
    mxfp8_unpack_w_g32(w0.x, w0.y, w1.x, w1.y, a_lo, a_hi);

    const float sc0 = (gn0 < N)
        ? mxfp8_decode_ue8m0(scales[static_cast<size_t>(gn0) * sc_stride + grp_global])
        : 0.0f;
    const float sc1 = (gn1 < N)
        ? mxfp8_decode_ue8m0(scales[static_cast<size_t>(gn1) * sc_stride + grp_global])
        : 0.0f;
    const size_t x_off = static_cast<size_t>(grp_global) * 4 + t;

#pragma unroll
    for (int ms = 0; ms < 4; ++ms) {
      if (ms < n_slices) {
        const int gm = m0 + ms * 8 + g;
        const uint4 xv = (gm < M)
            ? x_u4[static_cast<size_t>(gm) * x_stride_u4 + x_off]
            : make_uint4(0u, 0u, 0u, 0u);
        float d0, d1, d2, d3;
        ptx_mma_m16n8k16_bf16_z(
            d0, d1, d2, d3, a_lo[0], a_lo[1], a_lo[2], a_lo[3], xv.x, xv.y);
        ptx_mma_m16n8k16_bf16(
            d0, d1, d2, d3, a_hi[0], a_hi[1], a_hi[2], a_hi[3], xv.z, xv.w);
        tot[ms][0] = fmaf(sc0, d0, tot[ms][0]);
        tot[ms][1] = fmaf(sc0, d1, tot[ms][1]);
        tot[ms][2] = fmaf(sc1, d2, tot[ms][2]);
        tot[ms][3] = fmaf(sc1, d3, tot[ms][3]);
      }
    }
  }
  __syncthreads();

  const int w_col0 = n0 + warp * 16;
  const int n_passes = (cnt + 15) >> 4;
  if constexpr (SPLIT_K) {
    float* out_f32 =
        reinterpret_cast<float*>(out) + static_cast<size_t>(split_idx) * M * N;
    const bool full_n16 = (w_col0 + 16 <= N) && ((N & 3) == 0);
#pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
      if (pass < n_passes) {
        const int s0 = pass * 2;
        const int s1 = s0 + 1;
        sh.s_out_f32[warp][2 * t][g]         = tot[s0][0];
        sh.s_out_f32[warp][2 * t + 1][g]     = tot[s0][1];
        sh.s_out_f32[warp][2 * t][g + 8]     = tot[s0][2];
        sh.s_out_f32[warp][2 * t + 1][g + 8] = tot[s0][3];
        if (s1 < n_slices) {
          sh.s_out_f32[warp][8 + 2 * t][g]         = tot[s1][0];
          sh.s_out_f32[warp][8 + 2 * t + 1][g]     = tot[s1][1];
          sh.s_out_f32[warp][8 + 2 * t][g + 8]     = tot[s1][2];
          sh.s_out_f32[warp][8 + 2 * t + 1][g + 8] = tot[s1][3];
        }
        __syncwarp();
        if (full_n16) {
#pragma unroll
          for (int it = 0; it < 2; ++it) {
            const int idx = it * 32 + lane;
            const int r_in = idx >> 2;
            const int c4 = idx & 3;
            const int r_loc = pass * 16 + r_in;
            if (r_loc < cnt) {
              const float* src = &sh.s_out_f32[warp][r_in][c4 * 4];
              *reinterpret_cast<float4*>(
                  out_f32 + static_cast<size_t>(m0 + r_loc) * N + w_col0 + c4 * 4) =
                  make_float4(src[0], src[1], src[2], src[3]);
            }
          }
        } else {
          for (int i = lane; i < 256; i += 32) {
            const int r_in = i >> 4;
            const int c_in = i & 15;
            const int r_loc = pass * 16 + r_in;
            const int gn = w_col0 + c_in;
            if (r_loc < cnt && gn < N) {
              out_f32[static_cast<size_t>(m0 + r_loc) * N + gn] =
                  sh.s_out_f32[warp][r_in][c_in];
            }
          }
        }
        __syncwarp();
      }
    }
  } else {
    nv_bfloat16* out_bf16 = reinterpret_cast<nv_bfloat16*>(out);
    const bool full_n16 = (w_col0 + 16 <= N) && ((N & 7) == 0);
#pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
      if (pass < n_passes) {
        const int s0 = pass * 2;
        const int s1 = s0 + 1;
        sh.s_out[warp][2 * t][g]         = __float2bfloat16_rn(tot[s0][0]);
        sh.s_out[warp][2 * t + 1][g]     = __float2bfloat16_rn(tot[s0][1]);
        sh.s_out[warp][2 * t][g + 8]     = __float2bfloat16_rn(tot[s0][2]);
        sh.s_out[warp][2 * t + 1][g + 8] = __float2bfloat16_rn(tot[s0][3]);
        if (s1 < n_slices) {
          sh.s_out[warp][8 + 2 * t][g]         = __float2bfloat16_rn(tot[s1][0]);
          sh.s_out[warp][8 + 2 * t + 1][g]     = __float2bfloat16_rn(tot[s1][1]);
          sh.s_out[warp][8 + 2 * t][g + 8]     = __float2bfloat16_rn(tot[s1][2]);
          sh.s_out[warp][8 + 2 * t + 1][g + 8] = __float2bfloat16_rn(tot[s1][3]);
        }
        __syncwarp();
        if (full_n16) {
          const int r_in = lane >> 1;
          const int half = lane & 1;
          const int r_loc = pass * 16 + r_in;
          if (r_loc < cnt) {
            ptx_st_cs_u4(
                reinterpret_cast<uint4*>(
                    out_bf16 + static_cast<size_t>(m0 + r_loc) * N + w_col0) + half,
                reinterpret_cast<const uint4*>(sh.s_out[warp][r_in])[half]);
          }
        } else {
          for (int i = lane; i < 256; i += 32) {
            const int r_in = i >> 4;
            const int c_in = i & 15;
            const int r_loc = pass * 16 + r_in;
            const int gn = w_col0 + c_in;
            if (r_loc < cnt && gn < N) {
              out_bf16[static_cast<size_t>(m0 + r_loc) * N + gn] =
                  sh.s_out[warp][r_in][c_in];
            }
          }
        }
        __syncwarp();
      }
    }
  }
}
)cuda"
    ;

bool mxfp8_cuda_disk_cache_enabled() {
  static const bool enabled = []() {
#if defined(_WIN32)
    wchar_t buf[16] = {};
    DWORD len = GetEnvironmentVariableW(L"MLX_CUDA_DISK_CACHE", buf, 16);
    if (len == 1 && buf[0] == L'0') {
      return false;
    }
    return true;
#else
    const char* v = std::getenv("MLX_CUDA_DISK_CACHE");
    return !(v && v[0] == '0' && v[1] == '\0');
#endif
  }();
  return enabled;
}

int mxfp8_cublas_min_m() {
  static const int min_m = []() {
    int val = 128;
#if defined(_WIN32)
    wchar_t buf[32] = {};
    DWORD len = GetEnvironmentVariableW(L"MLX_MXFP8_CUBLAS_MIN_M", buf, 32);
    if (len > 0 && len < 32) {
      wchar_t* end = nullptr;
      long parsed = std::wcstol(buf, &end, 10);
      while (end && (*end == L' ' || *end == L'\t' || *end == L'\r' || *end == L'\n')) {
        ++end;
      }
      if (end != buf && end && *end == L'\0') {
        val = static_cast<int>(std::clamp<long>(parsed, 33, INT32_MAX));
      }
    }
#else
    if (const char* v = std::getenv("MLX_MXFP8_CUBLAS_MIN_M")) {
      char* end = nullptr;
      long parsed = std::strtol(v, &end, 10);
      while (end && (*end == ' ' || *end == '\t' || *end == '\r' || *end == '\n')) {
        ++end;
      }
      if (end != v && end && *end == '\0') {
        val = static_cast<int>(std::clamp<long>(parsed, 33, INT32_MAX));
      }
    }
#endif
    return std::max(33, val);
  }();
  return min_m;
}

// Compile/load ALL kernels from `mxfp8_dense_source` in a single shared
// `JitModule` per device (respecting `MLX_CUDA_DISK_CACHE` and
// `cu::jit_cache_signature`). One thread resolves all `CUfunction` handles
// under a mutex and publishes an immutable per-device table; each thread
// caches a `shared_ptr` to that table for lock-free lookups with zero
// concurrent `JitModule::get_kernel` calls.
CUfunction mxfp8_dense_kernel(cu::Device& device, std::string_view entry) {
  struct DeviceKernelTable {
    std::deque<std::string> entry_storage;
    std::unordered_map<std::string_view, CUfunction> kernels;
  };

  const int dev_id = device.cuda_device();
  thread_local std::unordered_map<int, std::shared_ptr<const DeviceKernelTable>>
      tl_tables;

  if (auto it = tl_tables.find(dev_id); it != tl_tables.end()) {
    const auto& kernels = it->second->kernels;
    if (auto kit = kernels.find(entry); kit != kernels.end()) {
      return kit->second;
    }
  }

  static std::mutex mu;
  // Intentionally leaked so CUDA driver handles are not destroyed during
  // teardown under loader lock.
  static auto* dev_tables =
      new std::unordered_map<int, std::shared_ptr<const DeviceKernelTable>>();

  std::shared_ptr<const DeviceKernelTable> table;
  {
    std::lock_guard<std::mutex> lk(mu);
    if (auto it = dev_tables->find(dev_id); it != dev_tables->end()) {
      table = it->second;
    } else {
      static constexpr const char* kAllEntries[] = {
          "mxfp8_few_u4_1warp<1, 4>",
          "mxfp8_few_u4_1warp<2, 4>",
          "mxfp8_few_u4_1warp<3, 8>",
          "mxfp8_few_u4_1warp<4, 8>",
          "mxfp8_few_u4_1row<1, 4>",
          "mxfp8_few_u4_1row<1, 8>",
          "mxfp8_few_u4_1row<2, 4>",
          "mxfp8_few_u4_1row<2, 8>",
          "mxfp8_few_u4_1row<4, 4>",
          "mxfp8_few_u4_1row<4, 8>",
          "mxfp8_few_u4_1row<8, 4>",
          "mxfp8_few_u4_1row<8, 8>",
          "mxfp8_few_u4_1row<16, 4>",
          "mxfp8_few_u4_1row<32, 4>",
          "mxfp8_few_mma<1, false>",
          "mxfp8_few_mma<1, true>",
          "mxfp8_few_mma<2, false>",
          "mxfp8_few_mma<2, true>",
          "mxfp8_few_mma<3, false>",
          "mxfp8_few_mma<3, true>",
          "mxfp8_few_mma<4, false>",
          "mxfp8_few_mma<4, true>",
          "mxfp8_splitk_reduce_f32_to_bf16",
          "mxfp8_quantize_x_swizzled",
          "mxfp8_prefill_bf16_bm64",
          "mxfp8_prefill_bf16_bm32_bn64<false>",
          "mxfp8_prefill_bf16_bm32_bn64<true>",
      };

      const std::string_view src(
          mxfp8_dense_source, sizeof(mxfp8_dense_source) - 1);
      static const uint64_t module_hash = [&]() {
        uint64_t h = cu::fnv1a_64(src);
        for (const char* name : kAllEntries) {
          h ^= cu::fnv1a_64(name) + 0x9e3779b97f4a7c15ULL + (h << 6) +
              (h >> 2);
        }
        return h;
      }();
      const bool use_disk_cache = mxfp8_cuda_disk_cache_enabled();
      const std::string module_name = use_disk_cache
          ? ("mlx_node_mxfp8_dense_" + std::to_string(module_hash) + "_" +
             cu::jit_cache_signature(device))
          : ("mlx_node_mxfp8_dense_" + std::to_string(module_hash) + "_" +
             std::to_string(device.compute_capability_major()) + "_" +
             std::to_string(device.compute_capability_minor()));

      auto& module = cu::get_jit_module(
          device,
          module_name,
          [&] {
            std::vector<std::string> names;
            names.reserve(std::size(kAllEntries));
            for (const char* name : kAllEntries) {
              names.emplace_back(name);
            }
            return std::make_tuple(false, std::string(src), std::move(names));
          },
          /*use_disk_cache=*/use_disk_cache);

      auto built = std::make_shared<DeviceKernelTable>();
      built->kernels.reserve(std::size(kAllEntries));
      for (const char* name : kAllEntries) {
        CUfunction fn = module.get_kernel(name);
        built->entry_storage.emplace_back(name);
        built->kernels.emplace(
            std::string_view(built->entry_storage.back()), fn);
      }
      table = std::move(built);
      dev_tables->emplace(dev_id, table);
    }
  }

  tl_tables[dev_id] = table;
  if (auto kit = table->kernels.find(entry); kit != table->kernels.end()) {
    return kit->second;
  }
  throw std::runtime_error(
      "mxfp8_dense_kernel: unknown kernel entry '" + std::string(entry) + "'");
}

inline array alloc_persistent(
    Shape shape, Dtype dtype, cu::CommandEncoder& encoder) {
  array a(std::move(shape), dtype, nullptr, {});
  a.set_data(cu::malloc_async(a.nbytes(), encoder));
  return a;
}

constexpr size_t kMxfp8LtWorkspaceBytes = 32u << 20;

// Persistent per-(device, stream) workspace for direct cublasLtMatmul MXFP8
// prefill. Eliminates per-projection cudaMallocAsync + 32 MiB workspace churn
// that otherwise trips sm_121's 25 MB graph limit on every single projection,
// and releases all buffers back to the allocator when the stream goes idle.
struct Mxfp8PrefillWorkspace {
  std::mutex mu;
  uint64_t use_gen = 0;
  size_t cap_xq = 0;  // uint32 elements
  size_t cap_xs = 0;  // uint8 bytes
  size_t cap_lt_ws = 0;  // uint8 bytes
  std::optional<array> x_q;
  std::optional<array> x_s_swizzled;
  std::optional<array> lt_ws;

  static size_t bucket_size(
      size_t need, size_t b0, size_t b1, size_t b2, size_t b3, size_t step) {
    if (need <= b0) return b0;
    if (need <= b1) return b1;
    if (need <= b2) return b2;
    if (need <= b3) return b3;
    return ((need + step - 1) / step) * step;
  }

  void reset_locked() {
    x_q.reset();
    x_s_swizzled.reset();
    lt_ws.reset();
    cap_xq = 0;
    cap_xs = 0;
    cap_lt_ws = 0;
  }

  void ensure_locked(
      size_t need_xq,
      size_t need_xs,
      size_t need_lt_ws,
      cu::CommandEncoder& encoder) {
    const bool alloc_xq = (need_xq > cap_xq || !x_q);
    const bool alloc_xs = (need_xs > cap_xs || !x_s_swizzled);
    const bool alloc_lt = (need_lt_ws > 0) && (need_lt_ws > cap_lt_ws || !lt_ws);
    if (!alloc_xq && !alloc_xs && !alloc_lt) {
      return;
    }

    // Allocate into locals first so OOM leaves existing workspace intact.
    size_t new_cap_xq = cap_xq;
    size_t new_cap_xs = cap_xs;
    size_t new_cap_lt_ws = cap_lt_ws;
    std::optional<array> new_xq;
    std::optional<array> new_xs;
    std::optional<array> new_lt;

    if (alloc_xq) {
      new_cap_xq = bucket_size(
          need_xq, 1u << 20, 4u << 20, 12u << 20, 24u << 20, 4u << 20);
      if (new_cap_xq > static_cast<size_t>(INT32_MAX)) {
        throw std::overflow_error("Mxfp8PrefillWorkspace: x_q size overflow");
      }
      new_xq.emplace(
          alloc_persistent({static_cast<int>(new_cap_xq)}, uint32, encoder));
    }
    if (alloc_xs) {
      new_cap_xs =
          bucket_size(need_xs, 131072, 524288, 2097152, 4194304, 1048576);
      if (new_cap_xs > static_cast<size_t>(INT32_MAX)) {
        throw std::overflow_error(
            "Mxfp8PrefillWorkspace: x_s_swizzled size overflow");
      }
      new_xs.emplace(
          alloc_persistent({static_cast<int>(new_cap_xs)}, uint8, encoder));
    }
    if (alloc_lt) {
      if (need_lt_ws > kMxfp8LtWorkspaceBytes) {
        throw std::overflow_error(
            "Mxfp8PrefillWorkspace: lt_ws size exceeds max workspace");
      }
      new_cap_lt_ws = std::min(
          kMxfp8LtWorkspaceBytes,
          bucket_size(
              need_lt_ws, 4u << 20, 8u << 20, 16u << 20, 32u << 20, 4u << 20));
      new_lt.emplace(
          alloc_persistent({static_cast<int>(new_cap_lt_ws)}, uint8, encoder));
    }

    auto retire = [&](std::optional<array>& opt) {
      if (opt) {
        encoder.add_temporary(std::move(*opt));
        opt.reset();
      }
    };
    if (alloc_xq) {
      retire(x_q);
      x_q = std::move(new_xq);
      cap_xq = new_cap_xq;
    }
    if (alloc_xs) {
      retire(x_s_swizzled);
      x_s_swizzled = std::move(new_xs);
      cap_xs = new_cap_xs;
    }
    if (alloc_lt) {
      retire(lt_ws);
      lt_ws = std::move(new_lt);
      cap_lt_ws = new_cap_lt_ws;
    }
  }
};

Mxfp8PrefillWorkspace& get_mxfp8_prefill_workspace(int dev, int stream_idx) {
  static std::mutex mu;
  // Intentionally leaked so GPU buffers are not destroyed during teardown.
  static auto* map = new std::unordered_map<uint64_t, Mxfp8PrefillWorkspace>();
  static const bool registered = []() {
    mlx_cuda_register_workspace_cleaner([]() {
      std::vector<Mxfp8PrefillWorkspace*> entries;
      {
        std::lock_guard<std::mutex> lk(mu);
        entries.reserve(map->size());
        for (auto& kv : *map) {
          entries.push_back(&kv.second);
        }
      }
      for (auto* ws : entries) {
        std::lock_guard<std::mutex> lk(ws->mu);
        ++ws->use_gen;
        ws->reset_locked();
      }
    });
    return true;
  }();
  (void)registered;
  uint64_t key = (static_cast<uint64_t>(static_cast<uint32_t>(dev)) << 32) |
      static_cast<uint32_t>(stream_idx);
  std::lock_guard<std::mutex> lk(mu);
  return map->try_emplace(key).first->second;
}

inline uint8_t mxfp8_ptr_align_bucket(const void* ptr) {
  if (!ptr) {
    return 0;
  }
  const auto addr = reinterpret_cast<std::uintptr_t>(ptr);
  if ((addr & 15u) == 0) {
    return 3;
  }
  if ((addr & 7u) == 0) {
    return 2;
  }
  return 1;
}

std::pair<cublasLtHandle_t, cublasLtMatmulPreference_t> get_mxfp8_lt_handles(
    cu::Device& device) {
  const int dev_id = device.cuda_device();
  thread_local std::vector<
      std::pair<cublasLtHandle_t, cublasLtMatmulPreference_t>>
      tl_cache;
  if (dev_id >= 0 && static_cast<size_t>(dev_id) < tl_cache.size() &&
      tl_cache[static_cast<size_t>(dev_id)].first) {
    return tl_cache[static_cast<size_t>(dev_id)];
  }
  static std::mutex init_mu;
  // Intentionally leaked so cuBLASLt handles are not torn down inside loader
  // lock on process exit.
  static auto* dev_handles = new std::unordered_map<
      int, std::pair<cublasLtHandle_t, cublasLtMatmulPreference_t>>();
  std::pair<cublasLtHandle_t, cublasLtMatmulPreference_t> result{
      nullptr, nullptr};
  {
    std::lock_guard<std::mutex> lk(init_mu);
    if (auto it = dev_handles->find(dev_id); it != dev_handles->end()) {
      result = it->second;
    } else {
      device.make_current();
      cublasLtHandle_t handle = nullptr;
      cublasLtMatmulPreference_t pref = nullptr;
      if (cublasLtCreate(&handle) != CUBLAS_STATUS_SUCCESS) {
        return {nullptr, nullptr};
      }
      if (cublasLtMatmulPreferenceCreate(&pref) != CUBLAS_STATUS_SUCCESS) {
        (void)cublasLtDestroy(handle);
        return {nullptr, nullptr};
      }
      uint64_t ws_bytes = kMxfp8LtWorkspaceBytes;
      if (cublasLtMatmulPreferenceSetAttribute(
              pref,
              CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
              &ws_bytes,
              sizeof(ws_bytes)) != CUBLAS_STATUS_SUCCESS) {
        (void)cublasLtMatmulPreferenceDestroy(pref);
        (void)cublasLtDestroy(handle);
        return {nullptr, nullptr};
      }
      result = {handle, pref};
      dev_handles->emplace(dev_id, result);
    }
  }
  if (dev_id >= 0) {
    if (static_cast<size_t>(dev_id) >= tl_cache.size()) {
      tl_cache.resize(static_cast<size_t>(dev_id) + 1, {nullptr, nullptr});
    }
    tl_cache[static_cast<size_t>(dev_id)] = result;
  }
  return result;
}

struct Mxfp8LtPlanKey {
  int dev;
  int M;
  int N;
  int K;
  uint8_t align_bits;

  bool operator==(const Mxfp8LtPlanKey& o) const noexcept {
    return dev == o.dev && M == o.M && N == o.N && K == o.K &&
        align_bits == o.align_bits;
  }
};

struct Mxfp8LtPlanKeyHash {
  size_t operator()(const Mxfp8LtPlanKey& k) const noexcept {
    size_t h = std::hash<int>{}(k.dev);
    h ^= std::hash<int>{}(k.M) + 0x9e3779b9 + (h << 6) + (h >> 2);
    h ^= std::hash<int>{}(k.N) + 0x9e3779b9 + (h << 6) + (h >> 2);
    h ^= std::hash<int>{}(k.K) + 0x9e3779b9 + (h << 6) + (h >> 2);
    h ^= std::hash<uint8_t>{}(k.align_bits) + 0x9e3779b9 + (h << 6) + (h >> 2);
    return h;
  }
};

struct Mxfp8LtPlan {
  cublasLtMatmulDesc_t matmul_desc{nullptr};
  cublasLtMatrixLayout_t a_desc{nullptr};
  cublasLtMatrixLayout_t b_desc{nullptr};
  cublasLtMatrixLayout_t out_desc{nullptr};
  cublasLtMatmulHeuristicResult_t heuristic{};
  bool has_heuristic{false};
  bool unsupported{false};
  std::string subgraph_key;
  bool is_updatable{true};
  bool has_subgraph_key{false};

  Mxfp8LtPlan() = default;
  Mxfp8LtPlan(const Mxfp8LtPlan&) = delete;
  Mxfp8LtPlan& operator=(const Mxfp8LtPlan&) = delete;

  ~Mxfp8LtPlan() {
    if (a_desc) (void)cublasLtMatrixLayoutDestroy(a_desc);
    if (b_desc) (void)cublasLtMatrixLayoutDestroy(b_desc);
    if (out_desc) (void)cublasLtMatrixLayoutDestroy(out_desc);
    if (matmul_desc) (void)cublasLtMatmulDescDestroy(matmul_desc);
  }
};

class Mxfp8LtPlanCache {
 public:
  static constexpr size_t kMaxEntries = 512;

  Mxfp8LtPlan* get_or_create(
      const Mxfp8LtPlanKey& key,
      cublasLtHandle_t handle,
      cublasLtMatmulPreference_t pref,
      const void* aligned_scale_placeholder) {
    if (auto it = map_.find(key); it != map_.end()) {
      lru_.splice(lru_.begin(), lru_, it->second);
      return &it->second->second;
    }

    if (lru_.size() >= kMaxEntries) {
      map_.erase(lru_.back().first);
      lru_.pop_back();
    }

    lru_.emplace_front();
    lru_.front().first = key;
    Mxfp8LtPlan& plan = lru_.front().second;
    map_.emplace(key, lru_.begin());

    auto fail_plan = [&]() -> Mxfp8LtPlan* {
      plan.unsupported = true;
      plan.has_heuristic = false;
      return &plan;
    };

    if (cublasLtMatmulDescCreate(
            &plan.matmul_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) !=
        CUBLAS_STATUS_SUCCESS) {
      return fail_plan();
    }

    // Row-major swap: out^T [N, M] = W [N, K] @ x_q^T [K, M]
    //   A_col = W   stored [K, N] col-major, OP_T -> [N, K]
    //   B_col = x_q stored [K, M] col-major, OP_N -> [K, M]
    //   D_col = out stored [N, M] col-major       -> [N, M]
    cublasOperation_t a_op = CUBLAS_OP_T;
    cublasOperation_t b_op = CUBLAS_OP_N;
    cublasLtMatmulMatrixScale_t scale_mode =
        CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0;
    cublasLtPointerMode_t ptr_mode = CUBLASLT_POINTER_MODE_HOST;

    if (cublasLtMatmulDescSetAttribute(
            plan.matmul_desc, CUBLASLT_MATMUL_DESC_TRANSA, &a_op,
            sizeof(a_op)) != CUBLAS_STATUS_SUCCESS ||
        cublasLtMatmulDescSetAttribute(
            plan.matmul_desc, CUBLASLT_MATMUL_DESC_TRANSB, &b_op,
            sizeof(b_op)) != CUBLAS_STATUS_SUCCESS ||
        cublasLtMatmulDescSetAttribute(
            plan.matmul_desc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &scale_mode,
            sizeof(scale_mode)) != CUBLAS_STATUS_SUCCESS ||
        cublasLtMatmulDescSetAttribute(
            plan.matmul_desc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &scale_mode,
            sizeof(scale_mode)) != CUBLAS_STATUS_SUCCESS ||
        cublasLtMatmulDescSetAttribute(
            plan.matmul_desc, CUBLASLT_MATMUL_DESC_POINTER_MODE, &ptr_mode,
            sizeof(ptr_mode)) != CUBLAS_STATUS_SUCCESS ||
        cublasLtMatmulDescSetAttribute(
            plan.matmul_desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER,
            &aligned_scale_placeholder, sizeof(aligned_scale_placeholder)) !=
            CUBLAS_STATUS_SUCCESS ||
        cublasLtMatmulDescSetAttribute(
            plan.matmul_desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER,
            &aligned_scale_placeholder, sizeof(aligned_scale_placeholder)) !=
            CUBLAS_STATUS_SUCCESS) {
      return fail_plan();
    }

    if (cublasLtMatrixLayoutCreate(
            &plan.a_desc, CUDA_R_8F_E4M3, static_cast<uint64_t>(key.K),
            static_cast<uint64_t>(key.N), key.K) != CUBLAS_STATUS_SUCCESS ||
        cublasLtMatrixLayoutCreate(
            &plan.b_desc, CUDA_R_8F_E4M3, static_cast<uint64_t>(key.K),
            static_cast<uint64_t>(key.M), key.K) != CUBLAS_STATUS_SUCCESS ||
        cublasLtMatrixLayoutCreate(
            &plan.out_desc, CUDA_R_16BF, static_cast<uint64_t>(key.N),
            static_cast<uint64_t>(key.M), key.N) != CUBLAS_STATUS_SUCCESS) {
      return fail_plan();
    }

    cublasLtMatmulHeuristicResult_t candidates[8]{};
    int returned = 0;
    cublasStatus_t st = cublasLtMatmulAlgoGetHeuristic(
        handle,
        plan.matmul_desc,
        plan.a_desc,
        plan.b_desc,
        plan.out_desc,
        plan.out_desc,
        pref,
        8,
        candidates,
        &returned);
    if (st == CUBLAS_STATUS_SUCCESS && returned > 0) {
      for (int i = 0; i < returned; ++i) {
        if (candidates[i].state == CUBLAS_STATUS_SUCCESS &&
            candidates[i].workspaceSize <= kMxfp8LtWorkspaceBytes) {
          plan.heuristic = candidates[i];
          plan.has_heuristic = true;
          return &plan;
        }
      }
    }
    return fail_plan();
  }

 private:
  using Entry = std::pair<Mxfp8LtPlanKey, Mxfp8LtPlan>;
  std::list<Entry> lru_;
  std::unordered_map<Mxfp8LtPlanKey, std::list<Entry>::iterator, Mxfp8LtPlanKeyHash>
      map_;
};

Mxfp8LtPlanCache& get_mxfp8_lt_plan_cache() {
  thread_local Mxfp8LtPlanCache cache;
  return cache;
}

// ============================================================================
// 1. MXFP8 Dense Few-Row Linear (M = 1..32, K % 32 == 0, arbitrary N >= 1)
// ============================================================================
class Mxfp8FewCuda final : public UnaryPrimitive {
 public:
  explicit Mxfp8FewCuda(Stream stream) : UnaryPrimitive(stream) {}

  void eval_cpu(const std::vector<array>&, array&) override {
    throw std::runtime_error("Mxfp8FewCuda requires CUDA");
  }

  void eval_gpu(const std::vector<array>& inputs, array& out) override {
    auto& encoder = cu::get_command_encoder(stream());
    array x = cu::ensure_row_contiguous_aligned<16>(inputs[0], stream(), encoder);
    array w = cu::ensure_row_contiguous_aligned<16>(inputs[1], stream(), encoder);
    array scales = cu::ensure_row_contiguous_aligned<8>(inputs[2], stream(), encoder);

    const int K = x.shape(-1);
    const int M = (K > 0) ? static_cast<int>(x.size() / static_cast<size_t>(K)) : 0;
    const int N = w.shape(0);
    if (M < 1 || M > 32 || N < 1 || K < 32 || (K % 32) != 0) {
      throw std::invalid_argument("Mxfp8FewCuda: unsupported shape");
    }

    out.set_data(cu::malloc_async(out.nbytes(), encoder));
    const bool has_mma = encoder.device().compute_capability_major() >= 8;

    auto bind_and_build_args = [&](const array& target_out) {
      encoder.set_input_array(x);
      encoder.set_input_array(w);
      encoder.set_input_array(scales);
      encoder.set_output_array(target_out);
      cu::KernelArgs args;
      args.append(x);
      args.append(w);
      args.append(scales);
      args.append(target_out);
      args.append<int32_t>(M);
      args.append<int32_t>(N);
      args.append<int32_t>(K);
      return args;
    };

    // Path 1: M <= 4, wide N >= 128, K >= 512 -> zero-SMEM 1-warp/row streaming uint4
    if (M <= 4 && N >= 128 && K >= 512) {
      static constexpr const char* kU4WarpEntries[4] = {
          "mxfp8_few_u4_1warp<1, 4>",
          "mxfp8_few_u4_1warp<2, 4>",
          "mxfp8_few_u4_1warp<3, 8>",
          "mxfp8_few_u4_1warp<4, 8>",
      };
      const int num_warps = (M <= 2) ? 4 : 8;
      auto fn = mxfp8_dense_kernel(encoder.device(), kU4WarpEntries[M - 1]);
      ensure_smem_carveout(fn, 0);
      auto args = bind_and_build_args(out);
      encoder.add_kernel_node_raw(
          fn,
          dim3(static_cast<uint32_t>((N + num_warps - 1) / num_warps), 1, 1),
          dim3(32, static_cast<uint32_t>(num_warps), 1),
          {},
          0,
          args.args());
      return;
    }

    // Path 2: M <= 4 narrow/short or pre-Ampere fallback (cc < 8) -> 1-row/CTA uint4
    if (M <= 4 || !has_mma) {
      static constexpr const char* kU4OneRowEntries[6][2] = {
          {"mxfp8_few_u4_1row<1, 4>", "mxfp8_few_u4_1row<1, 8>"},
          {"mxfp8_few_u4_1row<2, 4>", "mxfp8_few_u4_1row<2, 8>"},
          {"mxfp8_few_u4_1row<4, 4>", "mxfp8_few_u4_1row<4, 8>"},
          {"mxfp8_few_u4_1row<8, 4>", "mxfp8_few_u4_1row<8, 8>"},
          {"mxfp8_few_u4_1row<16, 4>", "mxfp8_few_u4_1row<16, 4>"},
          {"mxfp8_few_u4_1row<32, 4>", "mxfp8_few_u4_1row<32, 4>"},
      };
      const int m_bucket = (M == 1)
          ? 0
          : (M == 2 ? 1 : (M <= 4 ? 2 : (M <= 8 ? 3 : (M <= 16 ? 4 : 5))));
      const bool use_8w = (M <= 4 && N <= 128);
      const int num_warps = use_8w ? 8 : 4;
      auto fn = mxfp8_dense_kernel(
          encoder.device(), kU4OneRowEntries[m_bucket][use_8w ? 1 : 0]);
      auto args = bind_and_build_args(out);
      encoder.add_kernel_node_raw(
          fn,
          dim3(static_cast<uint32_t>(N), 1, 1),
          dim3(32, static_cast<uint32_t>(num_warps), 1),
          {},
          0,
          args.args());
      return;
    }

    // Path 3: M in 5..=32 on sm_80+ -> 2-stage BK=256 cp.async.cg + BF16 TC MMA (+ Split-K)
    static constexpr const char* kMmaEntries[4][2] = {
        {"mxfp8_few_mma<1, false>", "mxfp8_few_mma<1, true>"},
        {"mxfp8_few_mma<2, false>", "mxfp8_few_mma<2, true>"},
        {"mxfp8_few_mma<3, false>", "mxfp8_few_mma<3, true>"},
        {"mxfp8_few_mma<4, false>", "mxfp8_few_mma<4, true>"},
    };
    const int m_tile_idx = (M - 1) >> 3;
    const int row_blocks = (N + 15) / 16;
    const int num_tiles = (K >> 5) >> 3;  // full 256-elem (8-group) tiles
    int split_k = 1;
    if (N <= 1024 && K >= 2048 && num_tiles >= 6) {
      if ((num_tiles % 3) == 0) {
        split_k = 3;
      } else if (row_blocks <= 48 && (num_tiles % 4) == 0) {
        split_k = 4;
      } else if ((num_tiles % 2) == 0) {
        split_k = 2;
      }
    }

    if (split_k > 1) {
      array partials = alloc_temp({split_k, M, N}, float32, encoder);
      auto fn = mxfp8_dense_kernel(encoder.device(), kMmaEntries[m_tile_idx][1]);
      auto args = bind_and_build_args(partials);
      encoder.add_kernel_node_raw(
          fn,
          dim3(static_cast<uint32_t>(row_blocks), static_cast<uint32_t>(split_k), 1),
          dim3(32, 8, 1),
          {},
          0,
          args.args());

      auto red_fn = mxfp8_dense_kernel(
          encoder.device(), "mxfp8_splitk_reduce_f32_to_bf16");
      encoder.set_input_array(partials);
      encoder.set_output_array(out);
      cu::KernelArgs red_args;
      red_args.append(partials);
      red_args.append(out);
      red_args.append<int32_t>(M);
      red_args.append<int32_t>(N);
      red_args.append<int32_t>(split_k);
      const int total = M * N;
      const int work = ((total & 3) == 0) ? (total >> 2) : total;
      encoder.add_kernel_node_raw(
          red_fn,
          dim3(static_cast<uint32_t>((work + 63) / 64), 1, 1),
          dim3(64, 1, 1),
          {},
          0,
          red_args.args());
      return;
    }

    auto fn = mxfp8_dense_kernel(encoder.device(), kMmaEntries[m_tile_idx][0]);
    auto args = bind_and_build_args(out);
    encoder.add_kernel_node_raw(
        fn,
        dim3(static_cast<uint32_t>(row_blocks), 1, 1),
        dim3(32, 8, 1),
        {},
        0,
        args.args());
  }

  DEFINE_NAME(Mxfp8FewCuda)
  bool is_equivalent(const Primitive& other) const override {
    return dynamic_cast<const Mxfp8FewCuda*>(&other) != nullptr;
  }
  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    auto shape = inputs[0].shape();
    shape.back() = inputs[1].shape(0);
    return {std::move(shape)};
  }
};

// ============================================================================
// 2. MXFP8 Dense Prefill Linear (CublasQQMM FP8xFP8 or BM=64 BN=128 BF16 TC)
// ============================================================================
class Mxfp8PrefillCuda final : public UnaryPrimitive {
 public:
  Mxfp8PrefillCuda(Stream stream, int mode, bool has_swizzled_scales)
      : UnaryPrimitive(stream),
        mode_(mode),
        has_swizzled_scales_(has_swizzled_scales) {}

  void eval_cpu(const std::vector<array>&, array&) override {
    throw std::runtime_error("Mxfp8PrefillCuda requires CUDA");
  }

  void eval_gpu(const std::vector<array>& inputs, array& out) override {
    auto& encoder = cu::get_command_encoder(stream());
    array x = cu::ensure_row_contiguous_aligned<16>(inputs[0], stream(), encoder);
    array w = cu::ensure_row_contiguous_aligned<16>(inputs[1], stream(), encoder);
    array scales = cu::ensure_row_contiguous_aligned<4>(inputs[2], stream(), encoder);

    const int K = x.shape(-1);
    const int64_t rows64 = (K > 0) ? (static_cast<int64_t>(x.size()) / K) : 0;
    const int N = w.shape(0);
    if (rows64 < 1 || rows64 > INT32_MAX || N < 1 || K < 32 || (K % 32) != 0) {
      throw std::invalid_argument("Mxfp8PrefillCuda: unsupported shape");
    }
    const int M = static_cast<int>(rows64);

    out.set_data(cu::malloc_async(out.nbytes(), encoder));
    const int cc_major = encoder.device().compute_capability_major();

    const bool use_cublas_mxfp8 =
        (mode_ == 0 && cc_major >= 10 && M >= mxfp8_cublas_min_m() &&
         N >= 128 && (N % 128) == 0 && K >= 128 && (K % 128) == 0) ||
        (mode_ == 2 && cc_major >= 10 && M >= 2 && N >= 16 &&
         (N % 16) == 0 && K >= 128 && (K % 128) == 0);

    if (use_cublas_mxfp8) {
      // Path A: Blackwell native MXFP8 x MXFP8 direct cached cublasLtMatmul
      // backed by a persistent per-(device, stream) workspace.
      auto [lt_handle, lt_pref] = get_mxfp8_lt_handles(encoder.device());
      if (lt_handle && lt_pref) {
        const int dev_id = encoder.device().cuda_device();
        void* out_ptr = gpu_ptr<void>(out);
        const void* w_ptr = gpu_ptr<void>(w);
        const uint8_t out_align = mxfp8_ptr_align_bucket(out_ptr);
        const uint8_t w_align = mxfp8_ptr_align_bucket(w_ptr);

        // Persistent x_q buffer is >= 4 MiB (page-aligned -> bucket 3).
        // Query plan cache BEFORE allocating workspace or encoding quantize so
        // unsupported shapes fall through cleanly to Path B.
        Mxfp8LtPlanKey plan_key{
            dev_id,
            M,
            N,
            K,
            static_cast<uint8_t>(out_align | (3u << 2) | (w_align << 4))};
        auto& plan_cache = get_mxfp8_lt_plan_cache();
        Mxfp8LtPlan* plan =
            plan_cache.get_or_create(plan_key, lt_handle, lt_pref, w_ptr);

        if (plan && plan->has_heuristic && !plan->unsupported) {
          auto [pad_m, pad_k32] = mlx::core::get_padded_scale_dims(M, K / 32);
          const size_t need_xq =
              static_cast<size_t>(M) * static_cast<size_t>(K / 4);
          const size_t need_xs =
              static_cast<size_t>(pad_m) * static_cast<size_t>(pad_k32);
          size_t need_lt_ws = plan->heuristic.workspaceSize;

          auto& ws = get_mxfp8_prefill_workspace(dev_id, stream().index);
          uint64_t my_gen = 0;
          bool has_gen = false;
          std::optional<array> xq_ref;
          std::optional<array> xs_ref;
          std::optional<array> lt_ws_ref;
          bool reserved = false;
          try {
            std::lock_guard<std::mutex> lk(ws.mu);
            ws.ensure_locked(need_xq, need_xs, need_lt_ws, encoder);
            my_gen = ++ws.use_gen;
            has_gen = true;
            xq_ref = ws.x_q;
            xs_ref = ws.x_s_swizzled;
            if (need_lt_ws > 0) {
              lt_ws_ref = ws.lt_ws;
            }
            reserved = true;
          } catch (const std::exception&) {
            // Fall back cleanly to zero-scratch BF16 prefill under OOM.
            (void)cudaGetLastError();
          }

          if (reserved) {
            const void* xq_ptr_init = gpu_ptr<void>(*xq_ref);
            const uint8_t xq_align = mxfp8_ptr_align_bucket(xq_ptr_init);
            if (xq_align != 3u) {
              plan_key.align_bits = static_cast<uint8_t>(
                  out_align | (xq_align << 2) | (w_align << 4));
              plan = plan_cache.get_or_create(
                  plan_key, lt_handle, lt_pref, gpu_ptr<void>(*xs_ref));
              if (plan && plan->has_heuristic && !plan->unsupported) {
                const size_t new_need_lt_ws = plan->heuristic.workspaceSize;
                if (new_need_lt_ws > need_lt_ws) {
                  try {
                    std::lock_guard<std::mutex> lk(ws.mu);
                    ws.ensure_locked(need_xq, need_xs, new_need_lt_ws, encoder);
                    my_gen = ++ws.use_gen;
                    xq_ref = ws.x_q;
                    xs_ref = ws.x_s_swizzled;
                    lt_ws_ref = ws.lt_ws;
                    need_lt_ws = new_need_lt_ws;
                  } catch (const std::exception&) {
                    (void)cudaGetLastError();
                    reserved = false;
                  }
                } else {
                  need_lt_ws = new_need_lt_ws;
                  if (need_lt_ws == 0) {
                    lt_ws_ref.reset();
                  }
                }
              } else {
                reserved = false;
              }
            }
          }

          if (has_gen) {
            encoder.add_completed_handler([&ws, my_gen]() {
              std::lock_guard<std::mutex> lk(ws.mu);
              if (ws.use_gen == my_gen) {
                ws.reset_locked();
              }
            });
          }

          if (reserved && plan && plan->has_heuristic && !plan->unsupported) {
            encoder.add_temporary(*xq_ref);
            encoder.add_temporary(*xs_ref);
            if (lt_ws_ref) {
              encoder.add_temporary(*lt_ws_ref);
            }

            const array& x_q = *xq_ref;
            const array& x_s_swizzled = *xs_ref;
            const void* xq_ptr = gpu_ptr<void>(x_q);

            auto qfn = mxfp8_dense_kernel(
                encoder.device(), "mxfp8_quantize_x_swizzled");
            encoder.set_input_array(x);
            encoder.set_output_array(x_q);
            encoder.set_output_array(x_s_swizzled);
            cu::KernelArgs qargs;
            qargs.append(x);
            qargs.append(x_q);
            qargs.append(x_s_swizzled);
            qargs.append<int32_t>(M);
            qargs.append<int32_t>(K);
            encoder.add_kernel_node_raw(
                qfn,
                dim3(static_cast<uint32_t>(K / 128),
                     static_cast<uint32_t>(pad_m / 128),
                     1),
                dim3(256, 1, 1),
                {},
                0,
                qargs.args());

            array w_s_swizzled = has_swizzled_scales_
                ? cu::ensure_row_contiguous_aligned<16>(
                      inputs[3], stream(), encoder)
                : mlx::core::pad_and_swizzle_scales(scales, encoder, stream());

            const void* a_scale_ptr = gpu_ptr<void>(w_s_swizzled);
            const void* b_scale_ptr = gpu_ptr<void>(x_s_swizzled);
            cublasStatus_t st = cublasLtMatmulDescSetAttribute(
                plan->matmul_desc,
                CUBLASLT_MATMUL_DESC_A_SCALE_POINTER,
                &a_scale_ptr,
                sizeof(a_scale_ptr));
            if (st == CUBLAS_STATUS_SUCCESS) {
              st = cublasLtMatmulDescSetAttribute(
                  plan->matmul_desc,
                  CUBLASLT_MATMUL_DESC_B_SCALE_POINTER,
                  &b_scale_ptr,
                  sizeof(b_scale_ptr));
            }

            if (st == CUBLAS_STATUS_SUCCESS) {
              const float alpha = 1.0f;
              const float beta = 0.0f;
              const size_t ws_bytes = plan->heuristic.workspaceSize;
              void* ws_ptr = (ws_bytes > 0 && lt_ws_ref)
                  ? gpu_ptr<void>(*lt_ws_ref)
                  : nullptr;

              auto capture = encoder.capture_context();
              st = cublasLtMatmul(
                  lt_handle,
                  plan->matmul_desc,
                  &alpha,
                  w_ptr,       // A_col = W (OP_T)
                  plan->a_desc,
                  xq_ptr,      // B_col = x_q (OP_N)
                  plan->b_desc,
                  &beta,
                  out_ptr,
                  plan->out_desc,
                  out_ptr,
                  plan->out_desc,
                  &plan->heuristic.algo,
                  ws_ptr,
                  ws_bytes,
                  encoder.stream());
              if (st == CUBLAS_STATUS_SUCCESS) {
                encoder.set_input_array(x_q);
                encoder.set_input_array(w);
                encoder.set_input_array(x_s_swizzled);
                encoder.set_input_array(w_s_swizzled);
                encoder.set_output_array(out);
                // Mark persistent workspace buffers as outputs of the GEMM so
                // CUDA Graph dependency tracking enforces happens-before
                // before the next projection reuses them.
                encoder.set_output_array(x_q);
                encoder.set_output_array(x_s_swizzled);
                if (ws_ptr) {
                  encoder.set_output_array(*lt_ws_ref);
                }
                capture.discard = true;
                encoder.add_captured_graph_cached(
                    capture.graph,
                    plan->subgraph_key,
                    plan->is_updatable,
                    plan->has_subgraph_key);
                return;
              }
              capture.discard = true;
              plan->unsupported = true;
              plan->has_heuristic = false;
            }
          }
        }
      }
    }

    // Path B1: High-occupancy BM=32 BN=64 BK=64 BF16 TC MMA (+ optional Split-K)
    // for short-prefill M <= 128 or narrow N where BM=64 BN=128 starves SMs.
    const int sm_count = device_sm_count(encoder.device().cuda_device());
    const uint32_t num_m_tiles64 =
        static_cast<uint32_t>((static_cast<int64_t>(M) + 63) / 64);
    const uint32_t num_n_tiles128 =
        static_cast<uint32_t>((static_cast<int64_t>(N) + 127) / 128);
    const int64_t bm64_ctas =
        static_cast<int64_t>(num_m_tiles64) * static_cast<int64_t>(num_n_tiles128);
    const uint32_t m32_tiles =
        static_cast<uint32_t>((static_cast<int64_t>(M) + 31) / 32);
    const uint32_t n64_tiles =
        static_cast<uint32_t>((static_cast<int64_t>(N) + 63) / 64);
    const int64_t base_ctas64 =
        static_cast<int64_t>(m32_tiles) * static_cast<int64_t>(n64_tiles);

    if ((M <= 128 || bm64_ctas < sm_count) && base_ctas64 <= INT32_MAX) {
      const int k_steps = K >> 6;
      int split_k = 1;
      if (base_ctas64 > 0 && base_ctas64 < sm_count && k_steps >= 8 &&
          static_cast<int64_t>(M) * static_cast<int64_t>(N) <= (INT32_MAX / 8)) {
        const int target = static_cast<int>(
            (static_cast<int64_t>(sm_count) + base_ctas64 - 1) / base_ctas64);
        const int max_by_k = k_steps / 4;
        split_k = std::min({target, max_by_k, 8});
        if (split_k < 2) {
          split_k = 1;
        }
      }

      if (split_k > 1) {
        array partials = alloc_temp({split_k, M, N}, float32, encoder);
        auto fn = mxfp8_dense_kernel(
            encoder.device(), "mxfp8_prefill_bf16_bm32_bn64<true>");
        encoder.set_input_array(x);
        encoder.set_input_array(w);
        encoder.set_input_array(scales);
        encoder.set_output_array(partials);
        cu::KernelArgs args;
        args.append(x);
        args.append(w);
        args.append(scales);
        args.append(partials);
        args.append<int32_t>(M);
        args.append<int32_t>(N);
        args.append<int32_t>(K);
        encoder.add_kernel_node_raw(
            fn,
            dim3(static_cast<uint32_t>(base_ctas64),
                 static_cast<uint32_t>(split_k),
                 1),
            dim3(32, 4, 1),
            {},
            0,
            args.args());

        auto red_fn = mxfp8_dense_kernel(
            encoder.device(), "mxfp8_splitk_reduce_f32_to_bf16");
        encoder.set_input_array(partials);
        encoder.set_output_array(out);
        cu::KernelArgs red_args;
        red_args.append(partials);
        red_args.append(out);
        red_args.append<int32_t>(M);
        red_args.append<int32_t>(N);
        red_args.append<int32_t>(split_k);
        const int total = M * N;
        const int work = ((total & 3) == 0) ? (total >> 2) : total;
        encoder.add_kernel_node_raw(
            red_fn,
            dim3(static_cast<uint32_t>((work + 63) / 64), 1, 1),
            dim3(64, 1, 1),
            {},
            0,
            red_args.args());
        return;
      }

      auto fn = mxfp8_dense_kernel(
          encoder.device(), "mxfp8_prefill_bf16_bm32_bn64<false>");
      encoder.set_input_array(x);
      encoder.set_input_array(w);
      encoder.set_input_array(scales);
      encoder.set_output_array(out);
      cu::KernelArgs args;
      args.append(x);
      args.append(w);
      args.append(scales);
      args.append(out);
      args.append<int32_t>(M);
      args.append<int32_t>(N);
      args.append<int32_t>(K);
      encoder.add_kernel_node_raw(
          fn,
          dim3(static_cast<uint32_t>(base_ctas64), 1, 1),
          dim3(32, 4, 1),
          {},
          0,
          args.args());
      return;
    }

    // Path B2: Exact BF16-activation x MXFP8-weight BM=64 BN=128 BK=64 TC MMA
    auto fn = mxfp8_dense_kernel(encoder.device(), "mxfp8_prefill_bf16_bm64");
    encoder.set_input_array(x);
    encoder.set_input_array(w);
    encoder.set_input_array(scales);
    encoder.set_output_array(out);
    cu::KernelArgs args;
    args.append(x);
    args.append(w);
    args.append(scales);
    args.append(out);
    args.append<int32_t>(M);
    args.append<int32_t>(N);
    args.append<int32_t>(K);
    encoder.add_kernel_node_raw(
        fn,
        dim3(num_m_tiles64 * num_n_tiles128, 1, 1),
        dim3(32, 8, 1),
        {},
        0,
        args.args());
  }

  DEFINE_NAME(Mxfp8PrefillCuda)
  bool is_equivalent(const Primitive& other) const override {
    const auto* rhs = dynamic_cast<const Mxfp8PrefillCuda*>(&other);
    return rhs && rhs->mode_ == mode_ &&
        rhs->has_swizzled_scales_ == has_swizzled_scales_;
  }
  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    auto shape = inputs[0].shape();
    shape.back() = inputs[1].shape(0);
    return {std::move(shape)};
  }

 private:
  int mode_;
  bool has_swizzled_scales_;
};

}  // namespace
}  // namespace mlx::core::mxfp8_dense_cuda

// ============================================================================
// Exported C FFI Entry Points
// ============================================================================

extern "C" mlx_array* mlx_mxfp8_few_cuda(
    mlx_array* x,
    mlx_array* w,
    mlx_array* scales) {
  try {
    using namespace mlx::core;
    using namespace mlx::core::mxfp8_dense_cuda;
    if (!x || !w || !scales || default_device() != Device::gpu) {
      return nullptr;
    }
    const auto& xa = *reinterpret_cast<array*>(x);
    const auto& wa = *reinterpret_cast<array*>(w);
    const auto& sa = *reinterpret_cast<array*>(scales);
    if (xa.dtype() != bfloat16 || xa.ndim() < 2 ||
        wa.dtype() != uint32 || wa.ndim() != 2 ||
        sa.dtype() != uint8 || sa.ndim() != 2) {
      return nullptr;
    }
    const int K = xa.shape(-1);
    const int N = wa.shape(0);
    if (K < 32 || (K % 32) != 0 || N < 1 ||
        wa.shape(1) != K / 4 ||
        sa.shape(0) != N || sa.shape(1) != K / 32) {
      return nullptr;
    }
    const int64_t rows = static_cast<int64_t>(xa.size()) / K;
    if (rows < 1 || rows > 32) {
      return nullptr;
    }
    auto out_shape = xa.shape();
    out_shape.back() = N;
    auto result = array(
        std::move(out_shape),
        bfloat16,
        std::make_shared<Mxfp8FewCuda>(default_stream(Device::gpu)),
        {xa, wa, sa});
    return reinterpret_cast<mlx_array*>(new array(std::move(result)));
  } catch (const std::exception& e) {
    std::fprintf(stderr, "mlx_mxfp8_few_cuda: %s\n", e.what());
    return nullptr;
  } catch (...) {
    std::fprintf(stderr, "mlx_mxfp8_few_cuda: unknown exception\n");
    return nullptr;
  }
}

extern "C" mlx_array* mlx_mxfp8_prefill_cuda(
    mlx_array* x,
    mlx_array* w,
    mlx_array* scales,
    mlx_array* swizzled_scales_opt,
    int32_t mode) {
  try {
    using namespace mlx::core;
    using namespace mlx::core::mxfp8_dense_cuda;
    if (!x || !w || !scales || mode < 0 || mode > 2 ||
        default_device() != Device::gpu ||
        cu::device(Device::gpu).compute_capability_major() < 8) {
      return nullptr;
    }
    const auto& xa = *reinterpret_cast<array*>(x);
    const auto& wa = *reinterpret_cast<array*>(w);
    const auto& sa = *reinterpret_cast<array*>(scales);
    if (xa.dtype() != bfloat16 || xa.ndim() < 2 ||
        wa.dtype() != uint32 || wa.ndim() != 2 ||
        sa.dtype() != uint8 || sa.ndim() != 2) {
      return nullptr;
    }
    const int K = xa.shape(-1);
    const int N = wa.shape(0);
    if (K < 32 || (K % 32) != 0 || N < 1 ||
        wa.shape(1) != K / 4 ||
        sa.shape(0) != N || sa.shape(1) != K / 32) {
      return nullptr;
    }
    const int64_t rows = static_cast<int64_t>(xa.size()) / K;
    if (rows < 1 || rows > INT32_MAX) {
      return nullptr;
    }
    std::vector<array> inputs;
    inputs.reserve(swizzled_scales_opt ? 4u : 3u);
    inputs.push_back(xa);
    inputs.push_back(wa);
    inputs.push_back(sa);
    const bool has_swz = (swizzled_scales_opt != nullptr);
    if (has_swz) {
      const auto& swza = *reinterpret_cast<array*>(swizzled_scales_opt);
      auto [pad_n, pad_k32] = get_padded_scale_dims(N, K / 32);
      if (swza.dtype() != uint8 || swza.ndim() != 2 ||
          swza.shape(0) != pad_n || swza.shape(1) != pad_k32) {
        return nullptr;
      }
      inputs.push_back(swza);
    }
    auto out_shape = xa.shape();
    out_shape.back() = N;
    auto result = array(
        std::move(out_shape),
        bfloat16,
        std::make_shared<Mxfp8PrefillCuda>(
            default_stream(Device::gpu), mode, has_swz),
        std::move(inputs));
    return reinterpret_cast<mlx_array*>(new array(std::move(result)));
  } catch (const std::exception& e) {
    std::fprintf(stderr, "mlx_mxfp8_prefill_cuda: %s\n", e.what());
    return nullptr;
  } catch (...) {
    std::fprintf(stderr, "mlx_mxfp8_prefill_cuda: unknown exception\n");
    return nullptr;
  }
}

#else

// ============================================================================
// Non-CUDA Stubs (macOS / CPU-only builds)
// ============================================================================

extern "C" mlx_array* mlx_mxfp8_few_cuda(
    mlx_array* x,
    mlx_array* w,
    mlx_array* scales) {
  (void)x;
  (void)w;
  (void)scales;
  return nullptr;
}

extern "C" mlx_array* mlx_mxfp8_prefill_cuda(
    mlx_array* x,
    mlx_array* w,
    mlx_array* scales,
    mlx_array* swizzled_scales_opt,
    int32_t mode) {
  (void)x;
  (void)w;
  (void)scales;
  (void)swizzled_scales_opt;
  (void)mode;
  return nullptr;
}

#endif  // MLX_NODE_CUDA_ENABLED
