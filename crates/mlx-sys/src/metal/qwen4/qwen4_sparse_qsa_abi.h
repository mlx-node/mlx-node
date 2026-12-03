#pragma once
#ifdef __METAL_VERSION__
#include <metal_stdlib>
#else
#include <cstdint>
#endif

// Shared ABI between crates/mlx-sys/src/metal/mlx_qwen4_prefill_ops.cpp and
// crates/mlx-sys/src/metal/qwen4/qwen4_sparse_qsa.metal.
struct Qwen4QsaQkvPrepParams {
  uint32_t rows;          // T
  uint32_t chunk_stride;  // T_pad = ceil(T / 8) * 8
  uint32_t base;          // start logical position
  uint32_t page_size;     // 32
  uint32_t rope_dims;     // 64 (must be even, <= 256)
  uint32_t is_int8;       // 1 = Int8 KV pool, 0 = BF16 KV pool
  float eps;              // rms_norm_eps
  float weight_offset;    // 0.0f (GGUF) or 1.0f (HF)
  uint32_t pool_blocks;   // total physical blocks in k_pool/v_pool
  uint32_t max_pages;     // entries in block_table
  uint32_t qg_stride;     // row stride of qg in elements (typically 12288)
  uint32_t pad0;
};
static_assert(sizeof(Qwen4QsaQkvPrepParams) == 48, "Qwen4QsaQkvPrepParams ABI");

struct Qwen4SparseBlockListParams {
  uint32_t rows;          // T
  uint32_t topk;          // 512 (selected.shape(-1))
  uint32_t total_blocks;  // ceil((base + T) / ratio)
  uint32_t block_stride;  // max entries per 8-row tile: min(total_blocks, 8 * (topk + 1))
  uint32_t ratio;         // 4 (indexer_compress_ratio)
  uint32_t pad[3];
};
static_assert(sizeof(Qwen4SparseBlockListParams) == 32, "Qwen4SparseBlockListParams ABI");

struct Qwen4SparseAttnParams {
  uint32_t base;          // committed_tokens (start logical pos of chunk)
  uint32_t rows;          // T
  uint32_t chunk_stride;  // T_pad = ceil(T / 8) * 8
  uint32_t kv_heads;      // 2
  uint32_t page_size;     // 32
  uint32_t total_blocks;  // ceil((base + T) / 4)
  uint32_t block_stride;  // 0 = dense causal over 0..total_blocks; >0 = sparse list stride
  uint32_t split_count;   // S >= 1 (1 = direct-store fast path, skips reduce!)
  uint32_t total_tiles;   // ceil(T / 8)
  uint32_t has_gate;      // 1 = fuse sigmoid(gate) * out into store/reduce
  uint32_t gate_stride;   // row stride of qg (= 12288; head h gate at h*512 + 256..511)
  float scale;            // 1.0f / sqrt(256.0f) = 0.0625f
  uint32_t pool_blocks;   // physical pool block count for bounds safety
  uint32_t max_pages;     // block_table length for bounds safety
  uint32_t pad[2];
};
static_assert(sizeof(Qwen4SparseAttnParams) == 64, "Qwen4SparseAttnParams ABI");
