#pragma once
#ifdef __METAL_VERSION__
#include <metal_stdlib>
#else
#include <cstdint>
#endif

// Shared ABI between crates/mlx-sys/src/metal/mlx_qwen4_tiled64.cpp and
// crates/mlx-sys/src/metal/qwen4/qwen4_tiled64_linear.metal.
//
// Splash exact Q8_0 Tiled64 weight layout (N % 64 == 0, K % 64 == 0, G = K / 32):
//   plane0: uint8   [N / 64, K / 32, 64, 32]  (signed int8_t in lane-owned chunk order)
//   meta:   float16 [N / 64, K / 32, 64]      (64 contiguous half scales = 128B cache line)
//
// Chunk order inside each 32-byte plane0 record (element e in 0..31):
//   quant_slot(e) = 8 * ((e >> 2) & 3) + 4 * (e >> 4) + (e & 3)
//   chunk c (0..3) at bytes 8c..8c+7:
//     uint2.x (bytes 8c..8c+3)   = elements 4c..4c+3
//     uint2.y (bytes 8c+4..8c+7) = elements 16+4c..16+4c+3

#define QWEN4_TILED64_EP_NONE 0u
#define QWEN4_TILED64_EP_SILU_DIV4 1u
#define QWEN4_TILED64_EP_SWIGLU 2u
#define QWEN4_TILED64_EP_HCMIX 3u

struct Qwen4Tiled64RepackParams {
  uint32_t N;       // output rows, multiple of 64
  uint32_t K;       // input cols, multiple of 64
  uint32_t groups;  // K / 32
  uint32_t pad0;
};
static_assert(
    sizeof(Qwen4Tiled64RepackParams) == 16,
    "Qwen4Tiled64RepackParams ABI");

struct Qwen4Tiled64QuantParams {
  uint32_t M;      // live rows
  uint32_t M_pad;  // ceil(M / 32) * 32
  uint32_t K;      // multiple of 64
  uint32_t pad0;
};
static_assert(
    sizeof(Qwen4Tiled64QuantParams) == 16,
    "Qwen4Tiled64QuantParams ABI");

struct Qwen4Tiled64LinearParams {
  uint32_t M;         // live rows
  uint32_t M_pad;     // ceil(M / 32) * 32 (used by prefill_int8; 0 otherwise)
  uint32_t N;         // weight rows (multiple of 64; multiple of 256 for epilogue 3)
  uint32_t K;         // input cols (multiple of 64)
  uint32_t splits;    // K partitions (grid.y); 1 = single dispatch
  uint32_t epilogue;  // QWEN4_TILED64_EP_*
  uint32_t pad0;
  uint32_t pad1;
};
static_assert(
    sizeof(Qwen4Tiled64LinearParams) == 32,
    "Qwen4Tiled64LinearParams ABI");
