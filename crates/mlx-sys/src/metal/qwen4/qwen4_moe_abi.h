#pragma once
#ifdef __METAL_VERSION__
#include <metal_stdlib>
#else
#include <cstdint>
#endif

// Shared ABI between crates/mlx-sys/src/metal/mlx_qwen4_moe.cpp and
// crates/mlx-sys/src/metal/qwen4/qwen4_moe.metal.
struct Q4MoeTile {
  uint32_t expert;    // 0..E-1 for routed experts; E for unified shared expert
  uint32_t rows;      // 1..tile_rows live rows in this tile (8 or 16)
  uint32_t slot_base; // packed offset in [0, total_routes + R) for routes[] & projected[]
  uint32_t aux_base;  // unified modes: slot_base; legacy modes: padded hidden/gathered base
};

struct Q4MoeTileCount {
  uint32_t total_tiles;
  uint32_t col_tiles;
  uint32_t nax_tiles;
  uint32_t gather_grid[3];
  uint32_t col_gu_grid[3];
  uint32_t nax_gu_grid[3];
  uint32_t col_dn_grid[3];
  uint32_t nax_dn_grid[3];
};

struct Q4MoeParams {
  uint32_t rows;          // R (1..32)
  uint32_t hidden;        // H (e.g. 2560, multiple of 256)
  uint32_t intermediate;  // I (e.g. 640, multiple of 32)
  uint32_t experts;       // E (1..512)
  uint32_t top_k;         // K (e.g. 10, <= 16)
  uint32_t tile_rows;     // 8 (m8k1/m8k2/col) or 16 (m16_unified)
  uint32_t max_tiles;     // stride separating tile_lists sections
  uint32_t max_nax_tiles; // reserved NAX tile slots (legacy path)
  uint32_t col_cutoff;    // routed tile SIMD/NAX cutoff
  uint32_t shared_active; // 1 = include unified expert == E shared tiles
  uint32_t flags;         // bit 0 = enable_lpt_sort
  uint32_t k_part_gu;     // 1 or 2
  uint32_t k_part_dn;     // 1 or 2
  uint32_t _pad0;
  uint32_t _pad1;
  uint32_t _pad2;
};

static_assert(sizeof(Q4MoeTile) == 16, "Q4MoeTile ABI");
static_assert(sizeof(Q4MoeTileCount) == 72, "Q4MoeTileCount ABI");
static_assert(sizeof(Q4MoeParams) == 64, "Q4MoeParams ABI");
