#pragma once
#ifdef __METAL_VERSION__
#include <metal_stdlib>
#else
#include <cstdint>
#endif

// Shared ABI between crates/mlx-sys/src/metal/mlx_qwen4_moe_prefill.cpp and
// crates/mlx-sys/src/metal/qwen4/qwen4_moe_prefill.metal.
//
// Row-major quantization formats operating directly on existing ExpertSlots
// and MLX quantized banks (zero repacking; 100% compatible with SSD streaming
// and decode Qwen4GroupedMoe).

// Quantization format IDs (low 8 bits of format word).
// Bit 8 (`Q4_PF_FMT_BF16_SCALES`) selects bfloat16 scales/biases for affine
// and symmetric Q8_0 formats (0 = float16).
enum : uint32_t {
  Q4_PF_FMT_Q4K           = 0u, // K-quant Q4_K (4b, gs=32, sb=256, u8 (sc,m), f16 (d,dmin))
  Q4_PF_FMT_Q5K           = 1u, // K-quant Q5_K (5b, gs=32, sb=256, u8 (sc,m), f16 (d,dmin))
  Q4_PF_FMT_Q6K           = 2u, // K-quant Q6_K (6b, gs=16, sb=256, i8 sc, f16 d)
  Q4_PF_FMT_AFFINE_Q4_G32 = 3u, // MLX affine 4b, gs=32 (f16 or bf16 scales+biases)
  Q4_PF_FMT_AFFINE_Q5_G32 = 4u, // MLX affine 5b, gs=32 (Q5_1 in UD-Q4_K_XL)
  Q4_PF_FMT_AFFINE_Q8_G32 = 5u, // MLX affine 8b, gs=32 (Q8_0 in UD-Q4_K_XL)
  Q4_PF_FMT_AFFINE_Q4_G64 = 6u, // MLX affine 4b, gs=64 (f16 or bf16 scales+biases)
  Q4_PF_FMT_AFFINE_Q5_G64 = 7u, // MLX affine 5b, gs=64 (f16 or bf16 scales+biases)
  Q4_PF_FMT_AFFINE_Q8_G64 = 8u, // MLX affine 8b, gs=64 (f16 or bf16 scales+biases)
  Q4_PF_FMT_Q8_0_SYM_G32  = 9u, // Symmetric Q8_0 (8b, gs=32, bias=-128*scale, f16/bf16 scales)
  Q4_PF_FMT_COUNT         = 10u,

  Q4_PF_FMT_MASK          = 0xFFu,
  Q4_PF_FMT_BF16_SCALES   = 1u << 8,
};

// Per-tile flags in Q4PrefillMoeTile::flags.
enum : uint32_t {
  Q4_PF_TILE_SHARED       = 1u << 0, // Unified shared-expert tile
  Q4_PF_TILE_ALLOW_COL    = 1u << 1, // Expert's sole tile has <= 2 rows -> register col GEMV
  Q4_PF_TILE_SHARED_TAIL  = 1u << 2, // Partial shared tail tile copied into grouped_x
};

// Dispatch flags in Q4PrefillMoeParams::flags.
enum : uint32_t {
  Q4_PF_FLAG_HAS_SHARED      = 1u << 0, // Unified shared expert tiles enabled
  Q4_PF_FLAG_HAS_SHARED_GATE = 1u << 1, // Multiply shared output by sigmoid(shared_gate_logit)
  Q4_PF_FLAG_SHARED_GATE_F32 = 1u << 2, // shared_gate_logit is float32 (else bfloat16)
  Q4_PF_FLAG_HAS_SLOT_TABLE  = 1u << 3, // Map logical route_indices through int32 slot_table
  Q4_PF_FLAG_ROUTED_FUSED_GU = 1u << 4, // Routed gate+up packed [E, 2*D_ff, ...] in rg_*
  Q4_PF_FLAG_SHARED_FUSED_GU = 1u << 5, // Shared gate+up packed [2*D_shexp, ...] in sg_*
  Q4_PF_FLAG_ALLOW_COL_TILES = 1u << 6, // Enable <=2 row register column GEMV specialization
  Q4_PF_FLAG_LPT_ORDER       = 1u << 7, // Schedule heavy tiles first, light tiles last
};

struct Q4PrefillMoeTile {
  uint32_t expert_slot; // [0, physical_experts) for routed; physical_experts for shared
  uint32_t row_start;   // Row base in grouped_x/mid_routed/down_routed (or x/mid_shared/down_shared)
  uint32_t live_rows;   // 1..=32 live rows in this BM=32 tile
  uint32_t flags;       // Q4_PF_TILE_* bitmask
};

struct Q4PrefillMoeTileCount {
  uint32_t total_tiles;
  uint32_t routed_tiles;
  uint32_t routed_rows;
  uint32_t shared_tail_start; // Starting token row in x for copied shared tail
  uint32_t shared_tail_rows;  // 1..=31 if shared tail needs copy, else 0
  uint32_t _pad0;
  uint32_t _pad1;
  uint32_t _pad2;
  uint32_t gather_grid[3]; // MTLDispatchThreadgroupsIndirectArguments for gather
  uint32_t _pad3;
  uint32_t gu_grid[3];     // MTLDispatchThreadgroupsIndirectArguments for gate_up
  uint32_t _pad4;
  uint32_t dn_grid[3];     // MTLDispatchThreadgroupsIndirectArguments for down
  uint32_t _pad5;
};

struct Q4PrefillMoeParams {
  uint32_t rows;                // M (1..=4096)
  uint32_t hidden;              // H (multiple of 32; 256 for K-quant gate/up)
  uint32_t intermediate;        // D_ff (multiple of 32)
  uint32_t shared_intermediate; // D_shexp (multiple of 32, or 0 when !HAS_SHARED)
  uint32_t physical_experts;    // E_phys (1..=512)
  uint32_t logical_experts;     // E_log (slot_table length when HAS_SLOT_TABLE, else E_phys)
  uint32_t top_k;               // K_top (1..=16)
  uint32_t max_tiles;           // Allocated capacity of tiles[]
  uint32_t routed_gu_fmt;       // Q4PrefillQuantFmt | optional Q4_PF_FMT_BF16_SCALES
  uint32_t routed_dn_fmt;       // Q4PrefillQuantFmt | optional Q4_PF_FMT_BF16_SCALES
  uint32_t shared_gu_fmt;       // Q4PrefillQuantFmt | optional Q4_PF_FMT_BF16_SCALES
  uint32_t shared_dn_fmt;       // Q4PrefillQuantFmt | optional Q4_PF_FMT_BF16_SCALES
  uint32_t gu_col_tiles;        // ceil(max(D_ff, D_shexp) / 32)
  uint32_t dn_col_tiles;        // ceil(H / 64)
  uint32_t shared_tail_base;    // Row offset in grouped_x reserved for shared tail (R + 32)
  uint32_t flags;               // Q4_PF_FLAG_* bitmask
};

static_assert(sizeof(Q4PrefillMoeTile) == 16, "Q4PrefillMoeTile ABI");
static_assert(sizeof(Q4PrefillMoeTileCount) == 80, "Q4PrefillMoeTileCount ABI");
static_assert(sizeof(Q4PrefillMoeParams) == 64, "Q4PrefillMoeParams ABI");
