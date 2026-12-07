#pragma once
#ifdef __METAL_VERSION__
#include <metal_stdlib>
#else
#include <cstdint>
#endif

// Shared ABI between crates/mlx-sys/src/metal/mlx_qwen4_prefill_ops.cpp and
// crates/mlx-sys/src/metal/qwen4/qwen4_ple.metal.
struct Qwen4PleGateParams {
  uint32_t rows;         // T
  uint32_t hidden_size;  // H (e.g. 2560, <= 4096)
  uint32_t hc_count;     // 4 (compile-time max 4)
  float eps;             // rms_norm_eps (1e-6)
  float weight_offset;   // 0.0f for GGUF, 1.0f for HF centered norm
  uint32_t pad[3];
};
static_assert(sizeof(Qwen4PleGateParams) == 32, "Qwen4PleGateParams ABI");

struct Qwen4PleConvParams {
  uint32_t rows;          // T
  uint32_t width;         // hc_count * H = 10240
  uint32_t has_history;   // 0 (implicit zeros) or 1
  uint32_t fuse_residual; // 0 or 1 (+ x[t, c])
  uint32_t kernel_size;   // 4
  uint32_t dilation;      // 3 (keep = (4 - 1) * 3 = 9)
  uint32_t ckpt_row;      // 0 = off; else in-pass checkpoint row (0 < ckpt_row < rows)
  uint32_t pad;
};
static_assert(sizeof(Qwen4PleConvParams) == 32, "Qwen4PleConvParams ABI");
