// The DFlash2 draft context window (Splash `prefill_draft_context_store` /
// `prefill_draft_context_load`, Apache-2.0; see THIRD_PARTY_NOTICES):
// per ring slot the draft's fused context row in 4-bit codes over groups of
// 64 values, all slots' codes first, then each group's fp16 (scale, minimum).
// Row p lives in slot p % slots. One 32-lane warp per row and group, eight
// warps (256 threads) per CTA: lane l holds the group's values 2l and 2l + 1,
// which share one byte of codes (low nibble first).
R"cuda(
#include <cuda_bf16.h>
#include <cuda_fp16.h>

#define DRAFT_CONTEXT_GROUP 64u
#define DRAFT_CONTEXT_WARPS 8u

extern "C" __global__ __launch_bounds__(256) void mlx_node_draft_context_store(
    const nv_bfloat16* __restrict__ context,
    unsigned char* __restrict__ window,
    unsigned int rows,
    unsigned int start_position,
    unsigned int width,
    unsigned int slots) {
  const unsigned int lane = threadIdx.x & 31u;
  const unsigned int warp = threadIdx.x >> 5u;
  const unsigned long long task =
      static_cast<unsigned long long>(blockIdx.x) * DRAFT_CONTEXT_WARPS + warp;
  const unsigned int groups = width / DRAFT_CONTEXT_GROUP;
  const unsigned long long row = task / groups;
  if (row >= rows) {
    return;
  }
  const unsigned int group = static_cast<unsigned int>(task % groups);
  const unsigned int slot = static_cast<unsigned int>(
      (static_cast<unsigned long long>(start_position) + row) % slots);

  const nv_bfloat16* values =
      context + row * width + group * DRAFT_CONTEXT_GROUP + 2u * lane;
  const float x0 = __bfloat162float(values[0]);
  const float x1 = __bfloat162float(values[1]);

  float low = fminf(x0, x1);
  float high = fmaxf(x0, x1);
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    low = fminf(low, __shfl_xor_sync(0xffffffffu, low, offset));
    high = fmaxf(high, __shfl_xor_sync(0xffffffffu, high, offset));
  }

  const __half scale = __float2half_rn(__fdiv_rn(high - low, 15.0f));
  const __half minimum = __float2half_rn(low);
  const float scale_f = __half2float(scale);
  const float min_f = __half2float(minimum);

  unsigned int c0 = 0u;
  unsigned int c1 = 0u;
  if (scale_f > 0.0f) {
    const float s0 = __fdiv_rn(x0 - min_f, scale_f);
    const float s1 = __fdiv_rn(x1 - min_f, scale_f);
    c0 = static_cast<unsigned int>(fminf(fmaxf(rintf(s0), 0.0f), 15.0f));
    c1 = static_cast<unsigned int>(fminf(fmaxf(rintf(s1), 0.0f), 15.0f));
  }

  unsigned char* codes =
      window + static_cast<unsigned long long>(slot) * (width / 2u);
  codes[group * (DRAFT_CONTEXT_GROUP / 2u) + lane] =
      static_cast<unsigned char>(c0 | (c1 << 4u));

  if (lane == 0u) {
    const unsigned long long codes_bytes =
        static_cast<unsigned long long>(slots) * (width / 2u);
    __half2* group_meta = reinterpret_cast<__half2*>(window + codes_bytes);
    group_meta[static_cast<unsigned long long>(slot) * groups + group] =
        __halves2half2(scale, minimum);
  }
}

extern "C" __global__ __launch_bounds__(256) void mlx_node_draft_context_load(
    const unsigned char* __restrict__ window,
    nv_bfloat16* __restrict__ context,
    unsigned int rows,
    unsigned int start_position,
    unsigned int width,
    unsigned int slots) {
  const unsigned int lane = threadIdx.x & 31u;
  const unsigned int warp = threadIdx.x >> 5u;
  const unsigned long long task =
      static_cast<unsigned long long>(blockIdx.x) * DRAFT_CONTEXT_WARPS + warp;
  const unsigned int groups = width / DRAFT_CONTEXT_GROUP;
  const unsigned long long row = task / groups;
  if (row >= rows) {
    return;
  }
  const unsigned int group = static_cast<unsigned int>(task % groups);
  const unsigned int slot = static_cast<unsigned int>(
      (static_cast<unsigned long long>(start_position) + row) % slots);

  const unsigned long long codes_bytes =
      static_cast<unsigned long long>(slots) * (width / 2u);
  const __half2* group_meta =
      reinterpret_cast<const __half2*>(window + codes_bytes);
  const __half2 gm =
      group_meta[static_cast<unsigned long long>(slot) * groups + group];
  const float scale = __half2float(__low2half(gm));
  const float minimum = __half2float(__high2half(gm));

  const unsigned char byte =
      window[static_cast<unsigned long long>(slot) * (width / 2u) +
             group * (DRAFT_CONTEXT_GROUP / 2u) + lane];
  nv_bfloat16* values =
      context + row * width + group * DRAFT_CONTEXT_GROUP + 2u * lane;
  values[0] = __float2bfloat16_rn(
      fmaf(static_cast<float>(byte & 15u), scale, minimum));
  values[1] = __float2bfloat16_rn(
      fmaf(static_cast<float>(byte >> 4u), scale, minimum));
}

extern "C" __global__ __launch_bounds__(256) void mlx_node_draft_context_copy(
    const unsigned int* __restrict__ source,
    unsigned int* __restrict__ destination,
    unsigned int words) {
  const unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < words) {
    destination[idx] = source[idx];
  }
}
)cuda"
