#pragma once
#ifdef __METAL_VERSION__
#include <metal_stdlib>
#define SPLASH_MOE_FLAG static constant constexpr uint32_t
#else
#include <cstdint>
#define SPLASH_MOE_FLAG inline constexpr uint32_t
#endif

// Flag bits packed into SplashMoeParams::normalize:
//   Bit  0 (1 << 0):  normalize top-k routing weights to sum to 1 (norm_topk_prob)
//   Bit  1 (1 << 1):  BF16 router logits (BF16 softmax, renorm, per-add combine)
//   Bit  2 (1 << 2):  BF16 shared gate logits (shared-expert path only)
//   Bit  3 (1 << 3):  device-resident scalar int32 row budget active
//   Bit  4 (1 << 4):  register expert experiment (shared-expert path only)
//   Bit  5 (1 << 5):  paired-stage experiment
//   Bit  6 (1 << 6):  hybrid column experiment for register experts (shared only)
//   Bit  7 (1 << 7):  host scheduling logical budget
//   Bits 8..15:       test-only stage probe view (mask 0xff after >> 8)
//   Bits 16..18:      research-only dispatch cutoff (mask 0x7 after >> 16)
//   Bit 19 (1 << 19): routed-only mode (no shared expert; routes per row = top_k)
//   Bit 20 (1 << 20): write final combined output as bfloat16 (independent of
//                     bit 1, so F32 precise softmax + F32 combine writes BF16)
//   Bit 21 (1 << 21): promote BF16 router logits (bit 1) to F32 on read so
//                     softmax, top-k, renorm, and combine run in exact F32
SPLASH_MOE_FLAG SPLASH_MOE_NO_SHARED = 1u << 19;
SPLASH_MOE_FLAG SPLASH_MOE_OUT_BF16 = 1u << 20;
SPLASH_MOE_FLAG SPLASH_MOE_ROUTER_F32_MATH = 1u << 21;
SPLASH_MOE_FLAG SPLASH_MOE_PROBE_MASK = 0xffu;
SPLASH_MOE_FLAG SPLASH_MOE_PROFILE_MASK = 0x7u;
#undef SPLASH_MOE_FLAG

inline bool splash_moe_has_shared(uint32_t flags) {
  return (flags & SPLASH_MOE_NO_SHARED) == 0u;
}
inline bool splash_moe_out_bf16(uint32_t flags) {
  return (flags & SPLASH_MOE_OUT_BF16) != 0u ||
         (splash_moe_has_shared(flags) && (flags & 6u) == 6u);
}
inline bool splash_moe_router_bf16_math(uint32_t flags) {
  return (flags & 2u) != 0u && (flags & SPLASH_MOE_ROUTER_F32_MATH) == 0u;
}

// The grouping contract follows Splash 1482f6bbc2abf12375332725302019594150b6cb
// runtime/metal/abi/MoE.h. See THIRD_PARTY_NOTICES (Apache-2.0).
struct SplashMoeTile { uint32_t expert, rows; };
struct SplashMoeTileCount {
  uint32_t count;
  uint32_t gate_up_grid[3];
  uint32_t down_grid[3];
};
struct SplashMoeParams {
  uint32_t rows, hidden, intermediate, experts, top_k, tile_rows;
  // Packed flag bitfield; see SPLASH_MOE_* bit layout above.
  uint32_t normalize;
  // Six projections: routed gate/up/down, shared gate/up/down. Each format
  // is 4, 5 or 6 (GGML K-quant); bit 8 denotes the lossless Tiled64 layout.
  // Entries [3..5] are unused when SPLASH_MOE_NO_SHARED is set.
  uint32_t formats[6];
};
static_assert(sizeof(SplashMoeTile) == 8, "shared tile ABI");
static_assert(sizeof(SplashMoeTileCount) == 28, "shared indirect grid ABI");
static_assert(sizeof(SplashMoeParams) == 52, "shared parameter ABI");
