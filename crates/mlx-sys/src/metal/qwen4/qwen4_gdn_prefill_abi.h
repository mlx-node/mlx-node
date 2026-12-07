#pragma once
#ifdef __METAL_VERSION__
#include <metal_stdlib>
#else
#include <cstdint>
#endif

// Shared ABI between crates/mlx-sys/src/metal/mlx_qwen4_prefill_ops.cpp and
// crates/mlx-sys/src/metal/qwen4/qwen4_gdn_prefill.metal.
struct Qwen4GdnPrefillParams {
  uint32_t T;
  uint32_t hk;             // 16
  uint32_t hv;             // 48
  uint32_t tiled_heads;    // 1 (GGUF: hv % hk) or 0 (HF: hv / (hv / hk))
  uint32_t has_state;      // 0 (in-kernel zero init) or 1
  uint32_t has_history;    // 0 (in-kernel zero init) or 1
  uint32_t sigmoid_gate;   // 1 ("sigmoid") or 0 ("silu")
  uint32_t qkv_stride_t;   // token stride in elements (allows strided split views)
  uint32_t hist_stride_r;  // row stride in elements for history_in
  uint32_t a_stride_t;     // token stride in elements for a
  uint32_t b_stride_t;     // token stride in elements for b
  uint32_t z_stride_t;     // token stride in elements for z
  uint32_t a_is_bf16;      // 1 = BF16 a/b (skip F32 casts), 0 = FP32 a/b
  float eps;               // rms_norm_eps (1e-6)
  uint32_t use_wy_nax;     // 1 = emit raw g_log for wy_scan_nax, 0 = exp(g_log) for scan
  uint32_t ckpt_row;       // 0 = off; else in-pass checkpoint row (0 < ckpt_row < T, ckpt_row % 16 == 0)
};
static_assert(sizeof(Qwen4GdnPrefillParams) == 64, "Qwen4GdnPrefillParams ABI");
