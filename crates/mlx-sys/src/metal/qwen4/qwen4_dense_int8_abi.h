#pragma once
#ifdef __METAL_VERSION__
#include <metal_stdlib>
#else
#include <cstdint>
#endif

// Shared ABI between crates/mlx-sys/src/metal/mlx_qwen4_prefill_ops.cpp and
// crates/mlx-sys/src/metal/qwen4/qwen4_dense_int8_nax.metal.
struct Qwen4Int8QuantParams {
  uint32_t M;      // actual rows
  uint32_t M_pad;  // ceil(M / 32) * 32
  uint32_t K;      // multiple of 64 (covers 320, 640, 2560, 6144, 10240)
  uint32_t pad0;
};
static_assert(sizeof(Qwen4Int8QuantParams) == 16, "Qwen4Int8QuantParams ABI");

struct Qwen4Int8GemmParams {
  uint32_t M;
  uint32_t M_pad;
  uint32_t N;        // multiple of 64
  uint32_t K;        // multiple of 64
  uint32_t epilogue; // 0 = plain BF16, 1 = silu(y / 4.0f), 2 = swiglu(aux, y)
  uint32_t pad[3];
};
static_assert(sizeof(Qwen4Int8GemmParams) == 32, "Qwen4Int8GemmParams ABI");
