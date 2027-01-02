// MLX `Custom` primitives for block-paged KV cache write + attention.
//
// Declares two MLX `Custom` primitive subclasses (`PagedKVWrite`,
// `PagedAttention`) and the matching public free functions that emit
// them. Their `eval_gpu` paths dispatch onto MLX's own command encoder,
// so MLX's dependency tracking is correct: callers do not need to
// `eval()` ancestors before invoking the primitives nor `eval()` the
// outputs before reading them inside an MLX graph.

#pragma once

#include <array>
#include <cstdint>
#include <optional>
#include <sstream>
#include <stdexcept>

#include "mlx/fast_primitives.h"
#include "mlx/utils.h" // StreamOrDevice

namespace mlx::core::fast {

/// On-cache storage element type. Must match the `u8` kv_dtype codes passed
/// across the `mlx-sys` C ABI (`Fp16 = 0`, `Bf16 = 1`, `Int8 = 3`,
/// `Nvfp4 = 4`; code `2` is retired).
enum class KvDtype : uint8_t {
  Fp16 = 0,
  Bf16 = 1,
  Int8 = 3,
  Nvfp4 = 4,
};

/// Every C ABI entry takes the dtype as a raw byte; one outside the enum
/// would misroute the kernel template selection.
inline void require_known_kv_dtype(uint8_t kv_dtype_raw) {
  if (kv_dtype_raw == 2 || kv_dtype_raw > static_cast<uint8_t>(KvDtype::Nvfp4)) {
    std::ostringstream msg;
    msg << "invalid kv_dtype_raw " << static_cast<int>(kv_dtype_raw)
        << "; expected 0 (Fp16), 1 (Bf16), 3 (Int8) or 4 (Nvfp4)";
    throw std::invalid_argument(msg.str());
  }
}

/// `PagedKVWrite` writes a chunk of new K/V tokens into the per-layer
/// block-paged K/V pool at positions specified by `slot_mapping`.
///
/// Inputs (in order):
///   0: `k_pool`    — `[num_blocks, num_kv_heads, head_size/x, block_size, x]`
///   1: `v_pool`    — `[num_blocks, num_kv_heads, head_size, block_size]`
///                    (`values_token_major`: both `[num_blocks, num_kv_heads,
///                    block_size, head_size]`, Splash `splash_kv_key_element`)
///   2: `new_k`     — `[num_tokens, num_kv_heads, head_size]`
///   3: `new_v`     — `[num_tokens, num_kv_heads, head_size]`
///   4: `slot_mapping` — `[num_tokens]` of int64
///   5: `k_scale`   — Int8: `[num_blocks, num_kv_heads, block_size]` fp32
///                    scale plane (Splash `splash_q8_scale_index`);
///                    Fp16/Bf16: `[1]` placeholder
///   6: `v_scale`   — same, for the value side
///
/// Outputs (in order), each sharing its input's allocation (in-place):
///   0: `k_pool'`   — input 0
///   1: `v_pool'`   — input 1
///   2: `k_scale'`  — input 5 (Int8 writes one scale per stored row)
///   3: `v_scale'`  — input 6
///
/// The primitive's scalar state participates in the compile cache key:
/// re-tracing with different `block_size` / `kv_dtype` etc. yields a
/// new compiled graph; re-tracing with the same scalars but different
/// runtime tensor contents reuses the cached graph.
class PagedKVWrite : public Custom {
 public:
  PagedKVWrite(
      Stream stream,
      std::function<std::vector<array>(std::vector<array>)> fallback,
      int block_size,
      int num_kv_heads,
      int head_size,
      int x_pack,
      KvDtype kv_dtype,
      bool values_token_major = false)
      : Custom(stream, std::move(fallback)),
        block_size_(block_size),
        num_kv_heads_(num_kv_heads),
        head_size_(head_size),
        x_pack_(x_pack),
        kv_dtype_(kv_dtype),
        values_token_major_(values_token_major) {}

  void eval_cpu(const std::vector<array>& inputs, std::vector<array>& outputs)
      override {
    throw std::runtime_error("PagedKVWrite CPU NYI");
  }

  void eval_gpu(const std::vector<array>& inputs, std::vector<array>& outputs)
      override;

  // Inference-only. Override vjp so the diagnostic points at this
  // primitive rather than falling through to the generic `Custom::vjp`
  // (which would silently re-run the fallback for gradient computation).
  std::vector<array> vjp(
      const std::vector<array>& primals,
      const std::vector<array>& cotangents,
      const std::vector<int>& argnums,
      const std::vector<array>& outputs) override;

  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override;

  bool is_equivalent(const Primitive& other) const override;

  DEFINE_NAME(PagedKVWrite);

  auto state() const {
    return std::make_tuple(
        nullptr,
        block_size_,
        num_kv_heads_,
        head_size_,
        x_pack_,
        static_cast<uint8_t>(kv_dtype_),
        values_token_major_);
  }

 private:
  int block_size_;
  int num_kv_heads_;
  int head_size_;
  int x_pack_;
  KvDtype kv_dtype_;
  bool values_token_major_;
};

/// `PagedAttention` computes attention with K/V gathered from
/// block-paged storage via `block_table` + `seq_lens`. Auto-picks
/// V1/V2 kernels based on the runtime `max_context_len` (see
/// `dispatch_paged_attention_auto`).
///
/// Inputs (in order):
///   0: `q`          — `[num_seqs, num_q_heads, head_size]`
///   1: `k_pool`     — same as PagedKVWrite
///   2: `v_pool`     — same as PagedKVWrite
///   3: `block_table` — `[num_seqs, max_blocks_per_seq]` int32
///   4: `seq_lens`   — `[num_seqs]` int32
///   5: `k_scale`    — Int8: the pool's scale plane; else `[1]` placeholder
///   6: `v_scale`    — same, for the value side
///
/// Outputs (in order):
///   0: `attn_out`   — `[num_seqs, num_q_heads, head_size]` in io dtype
///                     (Fp16/Bf16; Bf16 for Int8)
class PagedAttention : public Custom {
 public:
  PagedAttention(
      Stream stream,
      std::function<std::vector<array>(std::vector<array>)> fallback,
      float scale,
      float softcap,
      int block_size,
      int num_q_heads,
      int num_kv_heads,
      int head_size,
      int sliding_window,
      KvDtype kv_dtype,
      uint8_t route_hint = 0,
      uint32_t grouped_stripes = 0)
      : Custom(stream, std::move(fallback)),
        scale_(scale),
        softcap_(softcap),
        block_size_(block_size),
        num_q_heads_(num_q_heads),
        num_kv_heads_(num_kv_heads),
        head_size_(head_size),
        sliding_window_(sliding_window),
        kv_dtype_(kv_dtype),
        route_hint_(route_hint),
        grouped_stripes_(grouped_stripes) {}

  void eval_cpu(const std::vector<array>& inputs, std::vector<array>& outputs)
      override {
    throw std::runtime_error("PagedAttention CPU NYI");
  }

  void eval_gpu(const std::vector<array>& inputs, std::vector<array>& outputs)
      override;

  std::vector<array> vjp(
      const std::vector<array>& primals,
      const std::vector<array>& cotangents,
      const std::vector<int>& argnums,
      const std::vector<array>& outputs) override;

  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override;

  bool is_equivalent(const Primitive& other) const override;

  DEFINE_NAME(PagedAttention);

  auto state() const {
    return std::make_tuple(
        nullptr,
        scale_,
        softcap_,
        block_size_,
        num_q_heads_,
        num_kv_heads_,
        head_size_,
        sliding_window_,
        static_cast<uint8_t>(kv_dtype_),
        route_hint_,
        grouped_stripes_);
  }

 private:
  float scale_;
  float softcap_;
  int block_size_;
  int num_q_heads_;
  int num_kv_heads_;
  int head_size_;
  int sliding_window_;
  KvDtype kv_dtype_;
  uint8_t route_hint_;
  // Captured per primitive, never a mutable process-wide dispatch override.
  uint32_t grouped_stripes_;
};

// =============================================================================
// Public free functions (the user-facing API for emitting these primitives)
// =============================================================================

/// Emit a `PagedKVWrite` primitive. Returns `(k_pool', v_pool',
/// k_scale', v_scale')` — arrays that alias inputs 0, 1, 5, 6 (the
/// primitive writes in place). Int8 scales are the pool's
/// `[num_blocks, num_kv_heads, block_size]` fp32 planes; every other
/// dtype takes `[1]` fp32 `array(1.0f)` placeholders.
///
/// Strict input contract — every dimension and dtype is validated at
/// the factory and a mismatch throws `std::invalid_argument`:
///
///   - `k_pool` rank 5 `[num_blocks, num_kv_heads, head_size/x_pack,
///     block_size, x_pack]`. `x_pack = 16 / sizeof(kv_dtype)`
///     (Fp16/Bf16 → 8, Int8 → 16). `x_pack` arg must equal that.
///   - `v_pool` rank 4 `[num_blocks, num_kv_heads, head_size, block_size]`.
///   - `k_pool.shape(0) == v_pool.shape(0)` (num_blocks parity).
///   - `new_k`/`new_v` rank 3 `[num_tokens, num_kv_heads, head_size]`,
///     identical shape, identical dtype.
///   - `slot_mapping` rank 1 `[num_tokens]`, dtype `int64`,
///     `shape(0) == new_k.shape(0)`. The kernel reads
///     `slot_mapping[token_idx]` as `int64_t*` and uses
///     `block_idx = slot_idx / block_size`; a mismatch reads/writes
///     past the K/V allocation.
///   - `slot_mapping`'s max value MUST be `< num_blocks * block_size`.
///     The factory eval-checks this (skipped during MLX tracing).
///   - `k_scale`/`v_scale` dtype `float32`: Int8 `[num_blocks,
///     num_kv_heads, block_size]` with `head_size` 128 or 256, else size 1.
///   - Int8 `new_k`/`new_v` are bfloat16.
///   - All inputs are row-contiguous. Read-only `new_k`/`new_v` may
///     have nonzero byte offsets; pools and metadata require offset zero.
std::array<array, 4> paged_kv_write(
    const array& k_pool,
    const array& v_pool,
    const array& new_k,
    const array& new_v,
    const array& slot_mapping,
    const array& k_scale,
    const array& v_scale,
    int block_size,
    int num_kv_heads,
    int head_size,
    int x_pack,
    KvDtype kv_dtype,
    StreamOrDevice s = {},
    bool values_token_major = false);

/// Emit a `PagedAttention` primitive. Returns the attention output.
/// `softcap = 0.0` disables soft-capping (translated to the kernel's
/// `softcapping = 1.0` "disabled" sentinel).
/// `sliding_window`: 0 = disabled; nonzero masks K positions older than
/// `context_len - sliding_window`. The factory throws
/// `std::invalid_argument` for negative values.
///
/// Strict input contract — every dimension and dtype is validated at
/// the factory and a mismatch throws `std::invalid_argument`:
///
///   - `q` rank 3 `[num_seqs, num_q_heads, head_size]`.
///   - `k_pool` rank 5 `[num_blocks, num_kv_heads, head_size/x_pack,
///     block_size, x_pack]`, with `x_pack` derived from `kv_dtype`
///     (Fp16/Bf16 → 8, Int8 → 16). `head_size` must be divisible by
///     `x_pack`.
///   - `v_pool` rank 4 `[num_blocks, num_kv_heads, head_size, block_size]`.
///   - `k_pool.shape(0) == v_pool.shape(0)` (num_blocks parity).
///   - `block_table` rank 2 `[num_seqs, max_blocks_per_seq]`, dtype
///     `int32`, with `shape(0) == q.shape(0)`. The kernel addresses
///     `block_tables + seq_idx * max_blocks_per_seq` and reads each
///     entry as a 32-bit block index.
///   - `seq_lens` rank 1 `[num_seqs]`, dtype `int32`, with
///     `shape(0) == q.shape(0)`. The kernel reads
///     `context_lens[seq_idx]` for every dispatched sequence.
///   - `k_scale`/`v_scale` size 1, dtype `float32`.
array paged_attention(
    const array& q,
    const array& k_pool,
    const array& v_pool,
    const array& block_table,
    const array& seq_lens,
    const array& k_scale,
    const array& v_scale,
    float scale,
    float softcap,
    int sliding_window,
    int block_size,
    int num_q_heads,
    int num_kv_heads,
    int head_size,
    KvDtype kv_dtype,
    StreamOrDevice s = {});

/// Emit `PagedAttention` with an explicit compute-route hint:
/// 0=automatic, 1=force the supported grouped D512 kernel, 2=force generic.
/// Route 1 retains its legacy "staged" identifier but selects the canonical
/// direct-read pipeline. The hint affects only the compute kernel; the paged
/// K/V layout and block table remain authoritative.
array paged_attention_with_route_hint(
    const array& q,
    const array& k_pool,
    const array& v_pool,
    const array& block_table,
    const array& seq_lens,
    const array& k_scale,
    const array& v_scale,
    float scale,
    float softcap,
    int sliding_window,
    int block_size,
    int num_q_heads,
    int num_kv_heads,
    int head_size,
    KvDtype kv_dtype,
    uint8_t route_hint,
    StreamOrDevice s = {},
    uint32_t grouped_stripes = 0,
    const std::optional<array>& score_scales = std::nullopt);

/// Ragged-Q sibling of `PagedAttention`. Accepts a flat
/// `[total_queries, num_q_heads, head_size]` Q tensor and a
/// `[num_seqs + 1]` int32 `cu_seqlens_q` array (FlashAttention-style
/// cumulative query lengths). Each query token's effective causal
/// context is `context_lens[seq] - q_len[seq] + q_pos_in_seq + 1`,
/// which is what the MTP verify path needs: draft token `t` sees the
/// committed prefix plus `t` ancestors but NOT the speculative tail.
///
/// Used by the compile-traceable MTP verify forward. Kernel-name
/// selection mirrors the single-row `PagedAttention` primitive but
/// routes to the `paged_attention_varlen[_v2_reduce]` kernels in
/// `paged_attn.metallib`.
class PagedAttentionVarlen : public Custom {
 public:
  PagedAttentionVarlen(
      Stream stream,
      std::function<std::vector<array>(std::vector<array>)> fallback,
      float scale,
      float softcap,
      int block_size,
      int num_q_heads,
      int num_kv_heads,
      int head_size,
      int sliding_window,
      KvDtype kv_dtype)
      : Custom(stream, std::move(fallback)),
        scale_(scale),
        softcap_(softcap),
        block_size_(block_size),
        num_q_heads_(num_q_heads),
        num_kv_heads_(num_kv_heads),
        head_size_(head_size),
        sliding_window_(sliding_window),
        kv_dtype_(kv_dtype) {}

  void eval_cpu(const std::vector<array>& inputs, std::vector<array>& outputs)
      override {
    throw std::runtime_error("PagedAttentionVarlen CPU NYI");
  }

  void eval_gpu(const std::vector<array>& inputs, std::vector<array>& outputs)
      override;

  std::vector<array> vjp(
      const std::vector<array>& primals,
      const std::vector<array>& cotangents,
      const std::vector<int>& argnums,
      const std::vector<array>& outputs) override;

  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override;

  bool is_equivalent(const Primitive& other) const override;

  DEFINE_NAME(PagedAttentionVarlen);

  auto state() const {
    return std::make_tuple(
        nullptr,
        scale_,
        softcap_,
        block_size_,
        num_q_heads_,
        num_kv_heads_,
        head_size_,
        sliding_window_,
        static_cast<uint8_t>(kv_dtype_));
  }

 private:
  float scale_;
  float softcap_;
  int block_size_;
  int num_q_heads_;
  int num_kv_heads_;
  int head_size_;
  int sliding_window_;
  KvDtype kv_dtype_;
};

/// Emit a `PagedAttentionVarlen` primitive. Returns the attention
/// output of shape `[total_queries, num_q_heads, head_size]`.
///
/// Strict input contract:
///   - `q` rank 3 `[total_queries, num_q_heads, head_size]`.
///   - `k_pool` / `v_pool` follow the same layout as `paged_attention`.
///   - `block_table` rank 2 `[num_seqs, max_blocks_per_seq]` int32.
///   - `seq_lens` rank 1 `[num_seqs]` int32.
///   - `cu_seqlens_q` rank 1 `[num_seqs + 1]` int32 with
///     `cu_seqlens_q[0] == 0` and `cu_seqlens_q[num_seqs] == total_queries`.
///   - `k_scale` / `v_scale` size 1 float32.
array paged_attention_varlen(
    const array& q,
    const array& k_pool,
    const array& v_pool,
    const array& block_table,
    const array& seq_lens,
    const array& cu_seqlens_q,
    const array& k_scale,
    const array& v_scale,
    float scale,
    float softcap,
    int sliding_window,
    int block_size,
    int num_q_heads,
    int num_kv_heads,
    int head_size,
    KvDtype kv_dtype,
    StreamOrDevice s = {},
    const std::optional<array>& score_scales = std::nullopt);

/// `PagedPrefillAttention`: one prefill chunk or verify block of one
/// sequence attends in place over the block-paged pool (Splash
/// `PagedAttention::addPrefill`, split then reduce). The chunk's rows must
/// already be stored; every row, the chunk's own included, is read back from
/// the pool pages.
///
/// Inputs: `q_staged` bf16 [kv heads][stride][group][head_size] (stride =
/// rows rounded up to 32, padding rows zero), `k_pool`, `v_pool`, `k_scale`,
/// `v_scale` (the pool planes), `block_table` int32 holding at least
/// ceil((committed + rows) / block_size) entries, `workspace` f32 of at least
/// `paged_prefill_workspace_floats(rows, splits, ...)`. `int8_queries`
/// (INT8 pages only) scores INT8 query codes against the INT8 keys (Splash
/// `q8q`); the caller selects it (`mlx_paged_attn::prefill_plan`).
/// Outputs: [rows, num_q_heads, head_size] bf16, and the workspace (same
/// buffer), so the next launch that takes it is ordered after this one.
class PagedPrefillAttention : public Custom {
 public:
  PagedPrefillAttention(
      Stream stream,
      std::function<std::vector<array>(std::vector<array>)> fallback,
      int committed_tokens,
      int rows,
      int splits,
      int max_splits,
      int block_size,
      int num_q_heads,
      int num_kv_heads,
      int head_size,
      KvDtype kv_dtype,
      bool int8_queries,
      int sliding_window = 0)
      : Custom(stream, std::move(fallback)),
        committed_tokens_(committed_tokens),
        rows_(rows),
        splits_(splits),
        max_splits_(max_splits),
        block_size_(block_size),
        num_q_heads_(num_q_heads),
        num_kv_heads_(num_kv_heads),
        head_size_(head_size),
        kv_dtype_(kv_dtype),
        int8_queries_(int8_queries),
        sliding_window_(sliding_window) {}

  void eval_cpu(const std::vector<array>& inputs, std::vector<array>& outputs)
      override {
    throw std::runtime_error("PagedPrefillAttention CPU NYI");
  }

  void eval_gpu(const std::vector<array>& inputs, std::vector<array>& outputs)
      override;

  std::vector<array> vjp(
      const std::vector<array>& primals,
      const std::vector<array>& cotangents,
      const std::vector<int>& argnums,
      const std::vector<array>& outputs) override;

  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override;

  bool is_equivalent(const Primitive& other) const override;

  DEFINE_NAME(PagedPrefillAttention);

  auto state() const {
    return std::make_tuple(
        nullptr,
        committed_tokens_,
        rows_,
        splits_,
        max_splits_,
        block_size_,
        num_q_heads_,
        num_kv_heads_,
        head_size_,
        static_cast<uint8_t>(kv_dtype_),
        int8_queries_,
        sliding_window_);
  }

 private:
  int committed_tokens_;
  int rows_;
  int splits_;
  int max_splits_;
  int block_size_;
  int num_q_heads_;
  int num_kv_heads_;
  int head_size_;
  KvDtype kv_dtype_;
  bool int8_queries_;
  int sliding_window_;
};

/// `PagedQueryCodes`: the decode kernels' INT8 query codes by the tile's
/// quantizer. Inputs: `q` [rows, num_q_heads, head_size] bf16, `positions`
/// [rows] int32 (each row's KV index). Outputs: codes [rows, num_q_heads,
/// head_size] bf16 (rows below `from` copy `q`), score scales [rows,
/// num_q_heads] f32 (the tile's 1/sqrt(D) literal x the row scale; `scale`
/// below `from`).
class PagedQueryCodes : public Custom {
 public:
  PagedQueryCodes(
      Stream stream,
      std::function<std::vector<array>(std::vector<array>)> fallback,
      int num_q_heads,
      int head_size,
      uint32_t from,
      float scale)
      : Custom(stream, std::move(fallback)),
        num_q_heads_(num_q_heads),
        head_size_(head_size),
        from_(from),
        scale_(scale) {}

  void eval_cpu(const std::vector<array>& inputs, std::vector<array>& outputs)
      override {
    throw std::runtime_error("PagedQueryCodes CPU NYI");
  }

  void eval_gpu(const std::vector<array>& inputs, std::vector<array>& outputs)
      override;

  std::vector<array> vjp(
      const std::vector<array>& primals,
      const std::vector<array>& cotangents,
      const std::vector<int>& argnums,
      const std::vector<array>& outputs) override;

  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override;

  bool is_equivalent(const Primitive& other) const override;

  DEFINE_NAME(PagedQueryCodes);

  auto state() const {
    return std::make_tuple(nullptr, num_q_heads_, head_size_, from_, scale_);
  }

 private:
  int num_q_heads_;
  int head_size_;
  uint32_t from_;
  float scale_;
};

/// Emits `PagedQueryCodes`: {codes, score scales}.
std::array<array, 2> paged_query_codes(
    const array& q,
    const array& positions,
    uint32_t from,
    float scale,
    StreamOrDevice s = {});

/// Stages `q` [rows, num_q_heads, head_size] KV-head-major and emits a
/// `PagedPrefillAttention`. Returns {attention [rows, num_q_heads,
/// head_size] bf16, workspace'}.
std::array<array, 2> paged_prefill_attention(
    const array& q,
    const array& k_pool,
    const array& v_pool,
    const array& k_scale,
    const array& v_scale,
    const array& block_table,
    const array& workspace,
    int committed_tokens,
    int splits,
    int max_splits,
    int block_size,
    int num_q_heads,
    int num_kv_heads,
    int head_size,
    KvDtype kv_dtype,
    bool int8_queries,
    float scale,
    StreamOrDevice s = {},
    int sliding_window = 0);

/// `Inkling2PagedAttention`: relative-bias + natural-log LSE varlen paged
/// attention for Inkling-2-Mini (INT8 32-token KTM and BF16 vLLM pools,
/// head_size=128), with optional on-the-fly `r @ rel_bias_w^T` and optional
/// fused gate+sink epilogue.
/// Returns `{out}` when `write_lse == false`, else `{out, lse}`.
class Inkling2PagedAttention : public Custom {
 public:
  Inkling2PagedAttention(
      Stream stream,
      std::function<std::vector<array>(std::vector<array>)> fallback,
      float scale,
      int block_size,
      int num_q_heads,
      int num_kv_heads,
      int head_size,
      int sliding_window,
      int rel_extent,
      KvDtype kv_dtype,
      bool has_rel_bias,
      bool has_rel_bias_w,
      bool has_gate_sink,
      bool write_lse,
      bool has_score_scales,
      bool has_tree = false,
      int live_blocks_override = -1)
      : Custom(stream, std::move(fallback)),
        scale_(scale),
        block_size_(block_size),
        num_q_heads_(num_q_heads),
        num_kv_heads_(num_kv_heads),
        head_size_(head_size),
        sliding_window_(sliding_window),
        rel_extent_(rel_extent),
        kv_dtype_(kv_dtype),
        has_rel_bias_(has_rel_bias),
        has_rel_bias_w_(has_rel_bias_w),
        has_gate_sink_(has_gate_sink),
        write_lse_(write_lse),
        has_score_scales_(has_score_scales),
        has_tree_(has_tree),
        live_blocks_override_(live_blocks_override) {}

  void eval_cpu(const std::vector<array>& inputs, std::vector<array>& outputs)
      override {
    throw std::runtime_error("Inkling2PagedAttention CPU NYI");
  }

  void eval_gpu(const std::vector<array>& inputs, std::vector<array>& outputs)
      override;

  std::vector<array> vjp(
      const std::vector<array>& primals,
      const std::vector<array>& cotangents,
      const std::vector<int>& argnums,
      const std::vector<array>& outputs) override;

  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override;

  bool is_equivalent(const Primitive& other) const override;

  DEFINE_NAME(Inkling2PagedAttention);

  auto state() const {
    return std::make_tuple(
        nullptr,
        scale_,
        block_size_,
        num_q_heads_,
        num_kv_heads_,
        head_size_,
        sliding_window_,
        rel_extent_,
        static_cast<uint8_t>(kv_dtype_),
        has_rel_bias_,
        has_rel_bias_w_,
        has_gate_sink_,
        write_lse_,
        has_score_scales_,
        has_tree_,
        live_blocks_override_);
  }

 private:
  float scale_;
  int block_size_;
  int num_q_heads_;
  int num_kv_heads_;
  int head_size_;
  int sliding_window_;
  int rel_extent_;
  KvDtype kv_dtype_;
  bool has_rel_bias_;
  bool has_rel_bias_w_;
  bool has_gate_sink_;
  bool write_lse_;
  bool has_score_scales_;
  bool has_tree_;
  int live_blocks_override_;
};

/// `Inkling2PagedPrefillAttention`: in-place MPP paged prefill / verify for
/// Inkling-2-Mini (G=3, D=128, INT8 32-token KTM `q8`/`q8q` and BF16 vLLM),
/// with SWA tile skip, relative bias (precomputed or on-the-fly `r @ rel_bias_w^T`),
/// optional fused gate+sink epilogue, optional natural-log LSE, and optional verify tree.
class Inkling2PagedPrefillAttention : public Custom {
 public:
  Inkling2PagedPrefillAttention(
      Stream stream,
      std::function<std::vector<array>(std::vector<array>)> fallback,
      int committed_tokens,
      int rows,
      int splits,
      int max_splits,
      int block_size,
      int num_q_heads,
      int num_kv_heads,
      int head_size,
      int sliding_window,
      int rel_extent,
      KvDtype kv_dtype,
      bool int8_queries,
      bool has_rel_bias,
      bool has_rel_bias_w,
      bool has_gate_sink,
      bool write_lse,
      bool has_tree = false,
      int live_blocks_override = -1)
      : Custom(stream, std::move(fallback)),
        committed_tokens_(committed_tokens),
        rows_(rows),
        splits_(splits),
        max_splits_(max_splits),
        block_size_(block_size),
        num_q_heads_(num_q_heads),
        num_kv_heads_(num_kv_heads),
        head_size_(head_size),
        sliding_window_(sliding_window),
        rel_extent_(rel_extent),
        kv_dtype_(kv_dtype),
        int8_queries_(int8_queries),
        has_rel_bias_(has_rel_bias),
        has_rel_bias_w_(has_rel_bias_w),
        has_gate_sink_(has_gate_sink),
        write_lse_(write_lse),
        has_tree_(has_tree),
        live_blocks_override_(live_blocks_override) {}

  void eval_cpu(const std::vector<array>& inputs, std::vector<array>& outputs)
      override {
    throw std::runtime_error("Inkling2PagedPrefillAttention CPU NYI");
  }

  void eval_gpu(const std::vector<array>& inputs, std::vector<array>& outputs)
      override;

  std::vector<array> vjp(
      const std::vector<array>& primals,
      const std::vector<array>& cotangents,
      const std::vector<int>& argnums,
      const std::vector<array>& outputs) override;

  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override;

  bool is_equivalent(const Primitive& other) const override;

  DEFINE_NAME(Inkling2PagedPrefillAttention);

  auto state() const {
    return std::make_tuple(
        nullptr,
        committed_tokens_,
        rows_,
        splits_,
        max_splits_,
        block_size_,
        num_q_heads_,
        num_kv_heads_,
        head_size_,
        sliding_window_,
        rel_extent_,
        static_cast<uint8_t>(kv_dtype_),
        int8_queries_,
        has_rel_bias_,
        has_rel_bias_w_,
        has_gate_sink_,
        write_lse_,
        has_tree_,
        live_blocks_override_);
  }

 private:
  int committed_tokens_;
  int rows_;
  int splits_;
  int max_splits_;
  int block_size_;
  int num_q_heads_;
  int num_kv_heads_;
  int head_size_;
  int sliding_window_;
  int rel_extent_;
  KvDtype kv_dtype_;
  bool int8_queries_;
  bool has_rel_bias_;
  bool has_rel_bias_w_;
  bool has_gate_sink_;
  bool write_lse_;
  bool has_tree_;
  int live_blocks_override_;
};

std::vector<array> inkling2_paged_attention(
    const array& q,
    const array& k_pool,
    const array& v_pool,
    const array& block_table,
    const array& seq_lens,
    const array& cu_seqlens_q,
    const array& k_scale,
    const array& v_scale,
    const std::optional<array>& rel_bias,
    float scale,
    int sliding_window,
    int rel_extent,
    int block_size,
    int num_q_heads,
    int num_kv_heads,
    int head_size,
    KvDtype kv_dtype,
    StreamOrDevice s = {},
    const std::optional<array>& score_scales = std::nullopt,
    const std::optional<array>& rel_bias_w = std::nullopt,
    const std::optional<array>& gate = std::nullopt,
    const std::optional<array>& sink = std::nullopt,
    bool write_lse = true,
    const std::optional<array>& tree_rows = std::nullopt,
    int live_blocks_override = -1);

std::vector<array> inkling2_paged_prefill_attention(
    const array& q,
    const array& k_pool,
    const array& v_pool,
    const array& k_scale,
    const array& v_scale,
    const array& block_table,
    const array& workspace,
    const std::optional<array>& rel_bias,
    int committed_tokens,
    int splits,
    int max_splits,
    int block_size,
    int num_q_heads,
    int num_kv_heads,
    int head_size,
    int sliding_window,
    int rel_extent,
    KvDtype kv_dtype,
    bool int8_queries,
    float scale,
    StreamOrDevice s = {},
    const std::optional<array>& rel_bias_w = std::nullopt,
    const std::optional<array>& gate = std::nullopt,
    const std::optional<array>& sink = std::nullopt,
    bool write_lse = true,
    const std::optional<array>& tree_rows = std::nullopt,
    int live_blocks_override = -1);

} // namespace mlx::core::fast

// C ABI bridge for Rust callers that need the graph-native ragged-Q primitive.
// The returned `mlx_array` owns a lazy `PagedAttentionVarlen` graph node and
// must be released through the normal MLX array lifetime API.
struct mlx_array;

extern "C" mlx_array* mlx_paged_attention_forward_with_plan(
    mlx_array* q,
    mlx_array* k_pool,
    mlx_array* v_pool,
    mlx_array* block_table,
    mlx_array* seq_lens,
    mlx_array* k_scale,
    mlx_array* v_scale,
    float scale,
    float softcap,
    int sliding_window,
    int block_size,
    int num_q_heads,
    int num_kv_heads,
    int head_size,
    uint8_t kv_dtype,
    uint8_t route_hint,
    uint32_t grouped_stripes,
    mlx_array* score_scales);

extern "C" mlx_array* mlx_paged_attention_forward(
    mlx_array* q,
    mlx_array* k_pool,
    mlx_array* v_pool,
    mlx_array* block_table,
    mlx_array* seq_lens,
    mlx_array* k_scale,
    mlx_array* v_scale,
    float scale,
    float softcap,
    int sliding_window,
    int block_size,
    int num_q_heads,
    int num_kv_heads,
    int head_size,
    uint8_t kv_dtype);

extern "C" bool mlx_paged_kv_write_forward(
    mlx_array* k_pool,
    mlx_array* v_pool,
    mlx_array* new_k,
    mlx_array* new_v,
    mlx_array* slot_mapping,
    mlx_array* k_scale,
    mlx_array* v_scale,
    int block_size,
    int num_kv_heads,
    int head_size,
    uint8_t kv_dtype,
    bool values_token_major,
    mlx_array** out_k_pool,
    mlx_array** out_v_pool,
    mlx_array** out_k_scale,
    mlx_array** out_v_scale);

extern "C" mlx_array* mlx_paged_attention_varlen_forward(
    mlx_array* q,
    mlx_array* k_pool,
    mlx_array* v_pool,
    mlx_array* block_table,
    mlx_array* seq_lens,
    mlx_array* cu_seqlens_q,
    mlx_array* k_scale,
    mlx_array* v_scale,
    float scale,
    float softcap,
    int sliding_window,
    int block_size,
    int num_q_heads,
    int num_kv_heads,
    int head_size,
    uint8_t kv_dtype,
    mlx_array* score_scales);

// The decode kernels' INT8 query codes (`PagedQueryCodes`). False on a
// validation error; both outputs are then null.
extern "C" bool mlx_paged_query_codes_forward(
    mlx_array* q,
    mlx_array* positions,
    uint32_t from,
    float scale,
    mlx_array** out_codes,
    mlx_array** out_score_scales);

// In-place prefill / verify attention (`PagedPrefillAttention`). False on a
// validation error; both outputs are then null.
extern "C" bool mlx_paged_prefill_attention_forward(
    mlx_array* q,
    mlx_array* k_pool,
    mlx_array* v_pool,
    mlx_array* k_scale,
    mlx_array* v_scale,
    mlx_array* block_table,
    mlx_array* workspace,
    int committed_tokens,
    int splits,
    int max_splits,
    int block_size,
    int num_q_heads,
    int num_kv_heads,
    int head_size,
    uint8_t kv_dtype,
    bool int8_queries,
    float scale,
    mlx_array** out_attention,
    mlx_array** out_workspace);

// Sliding-window variant of `mlx_paged_prefill_attention_forward`
// (`sliding_window == 0` is full causal attention; `> 0` masks keys older than
// `q_pos + 1 - sliding_window` and skips evicted pages/blocks).
extern "C" bool mlx_paged_prefill_attention_forward_with_window(
    mlx_array* q,
    mlx_array* k_pool,
    mlx_array* v_pool,
    mlx_array* k_scale,
    mlx_array* v_scale,
    mlx_array* block_table,
    mlx_array* workspace,
    int committed_tokens,
    int splits,
    int max_splits,
    int block_size,
    int num_q_heads,
    int num_kv_heads,
    int head_size,
    int sliding_window,
    uint8_t kv_dtype,
    bool int8_queries,
    float scale,
    mlx_array** out_attention,
    mlx_array** out_workspace);

// Lightweight probe for sliding-window (`sliding_window > 0`) support in
// `mlx_paged_prefill_attention_forward_with_window` (separated from the base
// full-attention pipeline probe so stale Metal libraries keep full-attention
// paged prefill enabled).
extern "C" bool mlx_paged_prefill_swa_supported();

// Tree-masked variant of `mlx_paged_prefill_attention_forward_with_window`
// for speculative verify trees (`1 <= rows <= 16`).
// `tree_rows` may be null (linear causal chain) or a `[rows, 2]` uint32
// array where `tree_rows[r, 0] = ancestors_mask[r]` and
// `tree_rows[r, 1] = depth[r]`. Honors any armed `mlx_paged_prefill_scope_arm`
// (gate fusion and/or pre-staged `q_staged`).
extern "C" bool mlx_paged_prefill_attention_forward_tree(
    mlx_array* q,
    mlx_array* k_pool,
    mlx_array* v_pool,
    mlx_array* k_scale,
    mlx_array* v_scale,
    mlx_array* block_table,
    mlx_array* workspace,
    mlx_array* tree_rows,
    int committed_tokens,
    int splits,
    int max_splits,
    int block_size,
    int num_q_heads,
    int num_kv_heads,
    int head_size,
    int sliding_window,
    uint8_t kv_dtype,
    bool int8_queries,
    float scale,
    mlx_array** out_attention,
    mlx_array** out_workspace);

// Muse-Glimmer 1.5 single-dispatch fused Q-norm*q_scale + K-norm + optional RoPE
// + KV-head-major `q_staged` write + vLLM paged KV write (`D = 128`,
// `kv_dtype`: 1 = BF16 vLLM, 3 = INT8 vLLM).
// `qkv_gate`: `[T, row_stride]` or `[1, T, row_stride]` BF16 with
// `q` at `0..H_q*128`, `k` at `H_q*128..+H_kv*128`, `v` at `..+H_kv*128`.
// `offsets`: `[T]` int32 per-row RoPE positions (may be null when `rope_dims == 0`).
// `slot_mapping`: `[T]` int64 paged KV slots (`slot < 0` skips KV write).
extern "C" bool mlx_muse_qkv_prep_d128(
    mlx_array* qkv_gate,
    mlx_array* offsets,
    mlx_array* slot_mapping,
    mlx_array* k_pool,
    mlx_array* v_pool,
    mlx_array* k_scale,
    mlx_array* v_scale,
    int num_q_heads,
    int num_kv_heads,
    int block_size,
    float q_scale,
    float eps,
    int rope_dims,
    float rope_base,
    float rope_scale,
    bool traditional_rope,
    uint8_t kv_dtype,
    mlx_array** out_q_staged,
    mlx_array** out_k_pool,
    mlx_array** out_v_pool,
    mlx_array** out_k_scale,
    mlx_array** out_v_scale);

extern "C" bool mlx_muse_verify_batch_supported();

extern "C" bool mlx_paged_prefill_attention_multi_lane(
    mlx_array* q_staged,
    mlx_array* k_pool,
    mlx_array* v_pool,
    mlx_array* k_scale,
    mlx_array* v_scale,
    mlx_array* workspace,
    mlx_array* gate,
    int num_lanes,
    mlx_array* const* block_tables,
    mlx_array* const* tree_rows,
    const int* committed_tokens,
    const int* rows,
    const int* q_row_offsets,
    const int* splits,
    const uint8_t* int8_queries,
    int block_size,
    int num_q_heads,
    int num_kv_heads,
    int head_size,
    int sliding_window,
    uint8_t kv_dtype,
    float scale,
    mlx_array** out_attention,
    mlx_array** out_workspace);

// Inkling-2-Mini relative-bias + LSE varlen paged attention (KTM INT8 & BF16),
// with optional on-the-fly `rel_bias_w [rel_extent, 16]` and optional fused `gate`/`sink`.
// `out_lse` may be null when `gate` & `sink` are provided (skips LSE allocation & write).
extern "C" bool mlx_inkling2_paged_attention_forward(
    mlx_array* q,
    mlx_array* k_pool,
    mlx_array* v_pool,
    mlx_array* block_table,
    mlx_array* seq_lens,
    mlx_array* cu_seqlens_q,
    mlx_array* k_scale,
    mlx_array* v_scale,
    mlx_array* rel_bias,
    mlx_array* rel_bias_w,
    mlx_array* gate,
    mlx_array* sink,
    float scale,
    int sliding_window,
    int rel_extent,
    int block_size,
    int num_q_heads,
    int num_kv_heads,
    int head_size,
    uint8_t kv_dtype,
    mlx_array* score_scales,
    mlx_array* tree_rows,
    int live_blocks,
    mlx_array** out_attention,
    mlx_array** out_lse);

// Inkling-2-Mini in-place MPP paged prefill (with portable non-MPP fallback),
// with optional on-the-fly `rel_bias_w [rel_extent, 16]` and optional fused `gate`/`sink`.
// `out_lse` may be null when `gate` & `sink` are provided.
extern "C" bool mlx_inkling2_paged_prefill_attention_forward(
    mlx_array* q,
    mlx_array* k_pool,
    mlx_array* v_pool,
    mlx_array* k_scale,
    mlx_array* v_scale,
    mlx_array* block_table,
    mlx_array* workspace,
    mlx_array* rel_bias,
    mlx_array* rel_bias_w,
    mlx_array* gate,
    mlx_array* sink,
    int committed_tokens,
    int splits,
    int max_splits,
    int block_size,
    int num_q_heads,
    int num_kv_heads,
    int head_size,
    int sliding_window,
    int rel_extent,
    uint8_t kv_dtype,
    bool int8_queries,
    float scale,
    mlx_array* tree_rows,
    int live_blocks,
    mlx_array** out_attention,
    mlx_array** out_lse,
    mlx_array** out_workspace);

extern "C" bool mlx_inkling2_paged_prefill_mpp_supported();

// CUDA-only thread-local gate fusion scope for `mlx_paged_prefill_attention_forward`.
// Defined with `#else` stubs in `mlx_paged_ops_cuda.cpp` on non-CUDA builds.
extern "C" bool mlx_paged_prefill_gate_scope_arm_cuda(
    mlx_array* gate,
    int base_committed,
    int total_rows,
    int num_q_heads,
    int num_kv_heads,
    int head_size);

extern "C" int32_t mlx_paged_prefill_gate_scope_disarm_cuda();

// Single-launch fused CUDA QK-Norm + partial NeoX RoPE + paged KV write (D=256).
// `kv_mode`: 0=INT8-KTM, 1=BF16-vLLM, 2=BF16-VT, 3=INT8-vLLM, 4=INT8-VT.
extern "C" bool mlx_paged_qk_norm_rope_kv_write_cuda(
    mlx_array* q_raw,
    mlx_array* k_raw,
    mlx_array* v_raw,
    mlx_array* wq,
    mlx_array* wk,
    mlx_array* slot_mapping,
    mlx_array* k_pool,
    mlx_array* v_pool,
    mlx_array* k_scale,
    mlx_array* v_scale,
    int num_q_heads,
    int num_kv_heads,
    int head_size,
    int block_size,
    int rope_dims,
    int rope_offset,
    float eps,
    float rope_base,
    float rope_scale,
    uint32_t kv_mode,
    bool precise_f32,
    mlx_array** out_q,
    mlx_array** out_k_pool,
    mlx_array** out_v_pool,
    mlx_array** out_k_scale,
    mlx_array** out_v_scale);
