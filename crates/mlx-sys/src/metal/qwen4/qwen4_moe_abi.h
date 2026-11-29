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
  uint32_t rows;      // 1..8 live rows in this tile
  uint32_t slot_base; // packed offset in [0, total_routes + R) for routes[] & projected[]
  uint32_t aux_base;  // NAX tiles: nax_pos * 8 (in gathered & hidden); COL tiles: max_nax_tiles * 8 + slot_base (in hidden)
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
  uint32_t rows;          // R (1..32, typically 5..16)
  uint32_t hidden;        // H (e.g. 2560, multiple of 256)
  uint32_t intermediate;  // I (e.g. 640, multiple of 32)
  uint32_t experts;       // E (1..512)
  uint32_t top_k;         // K (e.g. 10, <= 16)
  uint32_t tile_rows;     // 8
  uint32_t max_tiles;     // stride separating col_list and nax_list inside tile_lists[2*max_tiles]
  uint32_t max_nax_tiles; // reserved NAX tile slots in gathered/hidden
  uint32_t col_cutoff;    // 2 (routed tiles with live <= 2 -> col; >= 3 -> nax; shared -> always nax)
  uint32_t flags;         // reserved (0)
  uint32_t _pad0;
  uint32_t _pad1;
};

static_assert(sizeof(Q4MoeTile) == 16, "Q4MoeTile ABI");
static_assert(sizeof(Q4MoeTileCount) == 72, "Q4MoeTileCount ABI");
static_assert(sizeof(Q4MoeParams) == 48, "Q4MoeParams ABI");
