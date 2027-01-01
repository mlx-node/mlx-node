#include "cuda/qwen4/common.h"

#ifdef MLX_NODE_CUDA_ENABLED
#include "cuda/cuda_workspace_registry.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <unordered_map>
#include <vector>

namespace mlx_node::inkling2_cuda {
void record_kv_pool_read(
    mlx::core::cu::CommandEncoder& encoder,
    const mlx::core::array& k_pool,
    const mlx::core::array& v_pool,
    const mlx::core::array* k_scale,
    const mlx::core::array* v_scale);
void record_pool_ptr_read(
    mlx::core::cu::CommandEncoder& encoder, const mlx::core::array& buf);
void commit_if_kv_pool_read(
    mlx::core::cu::CommandEncoder& encoder,
    const mlx::core::array& k_pool,
    const mlx::core::array& v_pool,
    const mlx::core::array* k_scale,
    const mlx::core::array* v_scale);
}  // namespace mlx_node::inkling2_cuda

namespace mlx::core::qwen4_ops {
namespace {

using namespace mlx_node::qwen4_cuda;

static const char qwen4_qsa_paged_source[] =
#include "cuda/ptx_helpers.cu.inc"
#include "cuda/qwen4_kv_nvfp4.cu.inc"
#include "cuda/qwen4_qsa_paged.cu.inc"
    ;

static const char qwen4_ssd_kv_source[] =
#include "cuda/ptx_helpers.cu.inc"
#include "cuda/qwen4_kv_nvfp4.cu.inc"
#include "cuda/qwen4_ssd_kv.cu.inc"
    ;

// Persistent per-(device, stream) workspace for paged QSA prefill and batched
// decode/verify/tree attention. OOM-safe staged reallocation; keeps the
// compact 32 MiB prefill workspace resident across ResumablePrefill pause
// drains and interleaved decode turns so back-to-back prefill/decode never
// cold-reallocates, shedding only oversized decode-only scratch (> 32 MiB) on
// idle and reclaiming everything explicitly via release_all_locked() /
// release_qsa_paged_workspaces().
struct Qwen4QsaPagedWorkspace {
  std::mutex mu;
  uint64_t use_gen = 0;

  int cap_q = 0;
  std::optional<array> block_ids;     // [cap_q, 512] int32
  std::optional<array> num_selected;  // [cap_q] int32
  std::optional<array> row_is_dense;  // [cap_q] int32

  size_t cap_scores_dec = 0;
  std::optional<array> scores_dec;    // [cap_scores_dec] float32

  size_t cap_topk_cand = 0;
  std::optional<array> topk_cand_scores;  // [cap_topk_cand] float32
  std::optional<array> topk_cand_ids;     // [cap_topk_cand] int32

  size_t cap_part = 0;
  std::optional<array> partial_o;     // [cap_part * 256] bfloat16
  std::optional<array> partial_m;     // [cap_part] float32
  std::optional<array> partial_l;     // [cap_part] float32

  size_t cap_scores_pre = 0;
  std::optional<array> scores_pre;    // [cap_scores_pre] float32

  size_t cap_tile_blks = 0;
  size_t cap_tile_cmask = 0;
  int cap_tile_counts = 0;
  std::optional<array> tile_blks;     // [cap_tile_blks] int32 (>= qt * max_tiles * 8)
  std::optional<array> tile_cmask;    // [cap_tile_cmask] uint32 (>= qt * max_tiles * qt_bq)
  std::optional<array> tile_counts;   // [cap_tile_counts] int32 (>= qt)

  int cap_row_delta = 0;
  std::optional<array> row_delta;     // [cap_row_delta] float32 (SSD-KV TC split-K bonus)
  int cap_row_sum = 0;
  std::optional<array> row_sum;       // [cap_row_sum] float64 (SSD-KV fused score sum; kept 0.0)

  static constexpr size_t kMaxResidentDecodeBytes = 32ull * 1024ull * 1024ull;

  static int bucket_q(int q) {
    if (q <= 32) return 32;
    if (q <= 64) return 64;
    if (q <= 512) return 512;
    if (q <= 2048) return 2048;
    if (q <= 4096) return 4096;
    if (q <= 8192) return 8192;
    return ((q + 1023) / 1024) * 1024;
  }

  static size_t bucket_elems(size_t need, size_t b0, size_t step) {
    if (need <= b0) return b0;
    return ((need + step - 1) / step) * step;
  }

  size_t allocated_bytes_locked() const {
    size_t total = 0;
    if (block_ids) total += block_ids->nbytes();
    if (num_selected) total += num_selected->nbytes();
    if (row_is_dense) total += row_is_dense->nbytes();
    if (scores_dec) total += scores_dec->nbytes();
    if (topk_cand_scores) total += topk_cand_scores->nbytes();
    if (topk_cand_ids) total += topk_cand_ids->nbytes();
    if (partial_o) total += partial_o->nbytes();
    if (partial_m) total += partial_m->nbytes();
    if (partial_l) total += partial_l->nbytes();
    if (scores_pre) total += scores_pre->nbytes();
    if (tile_blks) total += tile_blks->nbytes();
    if (tile_cmask) total += tile_cmask->nbytes();
    if (tile_counts) total += tile_counts->nbytes();
    if (row_delta) total += row_delta->nbytes();
    if (row_sum) total += row_sum->nbytes();
    return total;
  }

  size_t decode_only_bytes_locked() const {
    size_t total = 0;
    if (scores_dec) total += scores_dec->nbytes();
    if (topk_cand_scores) total += topk_cand_scores->nbytes();
    if (topk_cand_ids) total += topk_cand_ids->nbytes();
    if (partial_o) total += partial_o->nbytes();
    if (partial_m) total += partial_m->nbytes();
    if (partial_l) total += partial_l->nbytes();
    if (row_delta) total += row_delta->nbytes();
    if (row_sum) total += row_sum->nbytes();
    return total;
  }

  bool needs_idle_release_locked() const {
    // Keep the compact prefill scratch (`scores_pre`, `tile_*`, `block_ids`,
    // etc.) resident across brief stream-idle boundaries (`ResumablePrefill`
    // pauses and interleaved decode steps). Only shed oversized decode-only
    // scratch on idle; full reclamation runs via `release_all_locked()` on
    // unload.
    return decode_only_bytes_locked() > kMaxResidentDecodeBytes;
  }

  void reset_locked() {
    block_ids.reset();
    num_selected.reset();
    row_is_dense.reset();
    scores_dec.reset();
    topk_cand_scores.reset();
    topk_cand_ids.reset();
    partial_o.reset();
    partial_m.reset();
    partial_l.reset();
    scores_pre.reset();
    tile_blks.reset();
    tile_cmask.reset();
    tile_counts.reset();
    row_delta.reset();
    row_sum.reset();
    cap_q = 0;
    cap_scores_dec = 0;
    cap_topk_cand = 0;
    cap_part = 0;
    cap_scores_pre = 0;
    cap_tile_blks = 0;
    cap_tile_cmask = 0;
    cap_tile_counts = 0;
    cap_row_delta = 0;
    cap_row_sum = 0;
  }

  // Explicit full reclamation (e.g. model unload / workspace cleaner registry).
  void release_all_locked() {
    reset_locked();
  }

  void release_idle_locked() {
    // Keep prefill buffers and small decode workspaces (<= 32 MiB) resident so
    // `ResumablePrefill` pause/resume and decode CUDA graphs avoid cold
    // cudaMallocAsync thrashing. Only shed oversized decode-only buffers here.
    if (decode_only_bytes_locked() > kMaxResidentDecodeBytes) {
      scores_dec.reset();
      topk_cand_scores.reset();
      topk_cand_ids.reset();
      partial_o.reset();
      partial_m.reset();
      partial_l.reset();
      row_delta.reset();
      row_sum.reset();
      cap_scores_dec = 0;
      cap_topk_cand = 0;
      cap_part = 0;
      cap_row_delta = 0;
      cap_row_sum = 0;
    }
  }

  void ensure_row_delta_locked(int need_n, cu::CommandEncoder& encoder) {
    if (need_n <= 0 || (need_n <= cap_row_delta && row_delta)) {
      return;
    }
    const int new_cap = (need_n <= 32) ? 32 : ((need_n + 31) & ~31);
    array fresh = alloc_persistent({new_cap}, float32, encoder);
    if (row_delta) {
      encoder.add_temporary(std::move(*row_delta));
      row_delta.reset();
    }
    row_delta.emplace(std::move(fresh));
    cap_row_delta = new_cap;
  }

  void ensure_row_sum_locked(int need_n, cu::CommandEncoder& encoder) {
    if (need_n <= 0 || (need_n <= cap_row_sum && row_sum)) {
      return;
    }
    const int new_cap = (need_n <= 32) ? 32 : ((need_n + 31) & ~31);
    array fresh = alloc_persistent({new_cap}, float64, encoder);
    if (cu::get_use_cuda_graphs()) {
      auto capture = encoder.capture_context();
      CHECK_CUDA_ERROR(cudaMemsetAsync(
          gpu_ptr<void>(fresh), 0, fresh.nbytes(), encoder.stream()));
      encoder.set_output_array(fresh);
    } else {
      CHECK_CUDA_ERROR(cudaMemsetAsync(
          gpu_ptr<void>(fresh), 0, fresh.nbytes(), encoder.stream()));
    }
    if (row_sum) {
      encoder.add_temporary(std::move(*row_sum));
      row_sum.reset();
    }
    row_sum.emplace(std::move(fresh));
    cap_row_sum = new_cap;
  }

  void ensure_locked(
      int Q_len,
      size_t need_scores_dec,
      size_t need_topk_cand,
      size_t need_part,
      size_t need_scores_pre,
      size_t need_tile_blks,
      size_t need_tile_cmask,
      int need_tile_counts,
      cu::CommandEncoder& encoder) {
    const bool alloc_q =
        (Q_len > 0 &&
         (Q_len > cap_q || !block_ids || !num_selected || !row_is_dense));
    const bool alloc_sdec =
        (need_scores_dec > 0 && (need_scores_dec > cap_scores_dec || !scores_dec));
    const bool alloc_tkc =
        (need_topk_cand > 0 &&
         (need_topk_cand > cap_topk_cand || !topk_cand_scores || !topk_cand_ids));
    const bool alloc_part =
        (need_part > 0 &&
         (need_part > cap_part || !partial_o || !partial_m || !partial_l));
    const bool alloc_spre =
        (need_scores_pre > 0 && (need_scores_pre > cap_scores_pre || !scores_pre));
    const bool alloc_tblks =
        (need_tile_blks > 0 && (need_tile_blks > cap_tile_blks || !tile_blks));
    const bool alloc_tcm =
        (need_tile_cmask > 0 && (need_tile_cmask > cap_tile_cmask || !tile_cmask));
    const bool alloc_tcnt =
        (need_tile_counts > 0 &&
         (need_tile_counts > cap_tile_counts || !tile_counts));
    if (!alloc_q && !alloc_sdec && !alloc_tkc && !alloc_part && !alloc_spre &&
        !alloc_tblks && !alloc_tcm && !alloc_tcnt) {
      return;
    }

    int new_cap_q = cap_q;
    size_t new_cap_sdec = cap_scores_dec;
    size_t new_cap_tkc = cap_topk_cand;
    size_t new_cap_part = cap_part;
    size_t new_cap_spre = cap_scores_pre;
    size_t new_cap_tblks = cap_tile_blks;
    size_t new_cap_tcm = cap_tile_cmask;
    int new_cap_tcnt = cap_tile_counts;

    std::optional<array> new_block_ids, new_num_selected, new_row_is_dense;
    std::optional<array> new_scores_dec;
    std::optional<array> new_topk_cand_scores, new_topk_cand_ids;
    std::optional<array> new_partial_o, new_partial_m, new_partial_l;
    std::optional<array> new_scores_pre;
    std::optional<array> new_tile_blks, new_tile_cmask, new_tile_counts;

    if (alloc_q) {
      new_cap_q = bucket_q(Q_len);
      new_block_ids.emplace(alloc_persistent({new_cap_q, 512}, int32, encoder));
      new_num_selected.emplace(alloc_persistent({new_cap_q}, int32, encoder));
      new_row_is_dense.emplace(alloc_persistent({new_cap_q}, int32, encoder));
    }
    if (alloc_sdec) {
      // Pre-size generously (2M float32 = 8 MiB floor, 1M growth step) so
      // 26K->128K context growth across up to 64 decode/tree rows (or 256K x 32
      // rows) never reallocates `scores_dec` mid-decode and changes device
      // pointers (which otherwise forces recurring 600-720 ms CUDA Graph
      // re-captures). Stays well below `kMaxResidentDecodeBytes` (32 MiB).
      new_cap_sdec = bucket_elems(need_scores_dec, 2 * 1024 * 1024, 1024 * 1024);
      new_scores_dec.emplace(
          alloc_persistent({static_cast<int>(new_cap_sdec)}, float32, encoder));
    }
    if (alloc_tkc) {
      // Pre-size generously (512K elements = 4 MiB combined for scores+ids,
      // 256K growth step) to keep decode top-k candidate pointers stable across
      // long-context decode/tree-verify growth without exceeding the 32 MiB
      // resident decode cap.
      new_cap_tkc = bucket_elems(need_topk_cand, 512 * 1024, 256 * 1024);
      new_topk_cand_scores.emplace(
          alloc_persistent({static_cast<int>(new_cap_tkc)}, float32, encoder));
      new_topk_cand_ids.emplace(
          alloc_persistent({static_cast<int>(new_cap_tkc)}, int32, encoder));
    }
    if (alloc_part) {
      new_cap_part = bucket_elems(need_part, 2048, 2048);
      new_partial_o.emplace(alloc_persistent(
          {static_cast<int>(new_cap_part * 256)}, bfloat16, encoder));
      new_partial_m.emplace(
          alloc_persistent({static_cast<int>(new_cap_part)}, float32, encoder));
      new_partial_l.emplace(
          alloc_persistent({static_cast<int>(new_cap_part)}, float32, encoder));
    }
    if (alloc_spre) {
      new_cap_spre = bucket_elems(need_scores_pre, 2 * 1024 * 1024, 1024 * 1024);
      new_scores_pre.emplace(
          alloc_persistent({static_cast<int>(new_cap_spre)}, float32, encoder));
    }
    if (alloc_tblks) {
      new_cap_tblks = bucket_elems(need_tile_blks, 256 * 1024, 256 * 1024);
      new_tile_blks.emplace(
          alloc_persistent({static_cast<int>(new_cap_tblks)}, int32, encoder));
    }
    if (alloc_tcm) {
      new_cap_tcm = bucket_elems(need_tile_cmask, 256 * 1024, 256 * 1024);
      new_tile_cmask.emplace(
          alloc_persistent({static_cast<int>(new_cap_tcm)}, uint32, encoder));
    }
    if (alloc_tcnt) {
      new_cap_tcnt = need_tile_counts <= 128 ? 128
          : (need_tile_counts <= 512 ? 512
          : (need_tile_counts <= 1024 ? 1024
          : (need_tile_counts <= 2048
                 ? 2048
                 : ((need_tile_counts + 255) / 256) * 256)));
      new_tile_counts.emplace(alloc_persistent({new_cap_tcnt}, int32, encoder));
    }

    auto retire = [&](std::optional<array>& opt) {
      if (opt) {
        encoder.add_temporary(std::move(*opt));
        opt.reset();
      }
    };
    if (alloc_q) {
      retire(block_ids);
      retire(num_selected);
      retire(row_is_dense);
      block_ids = std::move(new_block_ids);
      num_selected = std::move(new_num_selected);
      row_is_dense = std::move(new_row_is_dense);
      cap_q = new_cap_q;
    }
    if (alloc_sdec) {
      retire(scores_dec);
      scores_dec = std::move(new_scores_dec);
      cap_scores_dec = new_cap_sdec;
    }
    if (alloc_tkc) {
      retire(topk_cand_scores);
      retire(topk_cand_ids);
      topk_cand_scores = std::move(new_topk_cand_scores);
      topk_cand_ids = std::move(new_topk_cand_ids);
      cap_topk_cand = new_cap_tkc;
    }
    if (alloc_part) {
      retire(partial_o);
      retire(partial_m);
      retire(partial_l);
      partial_o = std::move(new_partial_o);
      partial_m = std::move(new_partial_m);
      partial_l = std::move(new_partial_l);
      cap_part = new_cap_part;
    }
    if (alloc_spre) {
      retire(scores_pre);
      scores_pre = std::move(new_scores_pre);
      cap_scores_pre = new_cap_spre;
    }
    if (alloc_tblks) {
      retire(tile_blks);
      tile_blks = std::move(new_tile_blks);
      cap_tile_blks = new_cap_tblks;
    }
    if (alloc_tcm) {
      retire(tile_cmask);
      tile_cmask = std::move(new_tile_cmask);
      cap_tile_cmask = new_cap_tcm;
    }
    if (alloc_tcnt) {
      retire(tile_counts);
      tile_counts = std::move(new_tile_counts);
      cap_tile_counts = new_cap_tcnt;
    }
  }
};

struct QsaPagedWorkspaceRegistry {
  std::mutex mu;
  std::unordered_map<uint64_t, Qwen4QsaPagedWorkspace> map;
};

QsaPagedWorkspaceRegistry& qsa_paged_workspace_registry() {
  // Intentionally leaked on process exit so static destruction never races CUDA
  // driver unload.
  static auto* reg = new QsaPagedWorkspaceRegistry();
  return *reg;
}

Qwen4QsaPagedWorkspace& get_qsa_paged_workspace(int dev, int stream_idx) {
  auto& reg = qsa_paged_workspace_registry();
  static const bool registered = []() {
    mlx_cuda_register_workspace_cleaner(
        mlx_node::qwen4_cuda::release_qsa_paged_workspaces);
    return true;
  }();
  (void)registered;
  uint64_t key = (static_cast<uint64_t>(static_cast<uint32_t>(dev)) << 32) |
      static_cast<uint32_t>(stream_idx);
  std::lock_guard<std::mutex> lk(reg.mu);
  return reg.map.try_emplace(key).first->second;
}

inline array ensure_pool_aligned16(
    const array& a, Stream s, cu::CommandEncoder& encoder) {
  if (a.flags().row_contiguous &&
      (reinterpret_cast<uintptr_t>(gpu_ptr<void>(a)) % 16 == 0)) {
    return a;
  }
  auto copy = contiguous_copy_gpu(a, s);
  encoder.add_temporary(copy);
  return copy;
}

inline bool is_int8_scales_valid(
    const array& pool, const array& ks, const array& vs) {
  return ks.dtype() == float32 && vs.dtype() == float32 && ks.ndim() == 3 &&
      vs.ndim() == 3 && ks.shape(0) == pool.shape(0) &&
      ks.shape(1) == pool.shape(1) && ks.shape(2) == pool.shape(2) &&
      vs.shape() == ks.shape();
}

inline bool is_nvfp4_scales_valid(
    const array& pool, const array& ks, const array& vs, int dim) {
  return dim > 0 && (dim % 16) == 0 && ks.dtype() == uint8 &&
      vs.dtype() == uint8 && ks.ndim() == 4 && vs.ndim() == 4 &&
      ks.shape(0) == pool.shape(0) && ks.shape(1) == pool.shape(1) &&
      ks.shape(2) == pool.shape(2) && ks.shape(3) == (dim / 16) &&
      vs.shape() == ks.shape() && ks.flags().row_contiguous &&
      vs.flags().row_contiguous;
}

// ============================================================================
// 1. Paged QK-Norm + RoPE + In-Place KV Pool Write
// ============================================================================
class Qwen4PagedQkNormRopeKvWriteCuda final : public Primitive {
 public:
  Qwen4PagedQkNormRopeKvWriteCuda(
      Stream stream,
      int rope_mode,
      bool is_nvfp4,
      int Hq,
      int Hkv,
      int q_head_stride,
      float eps,
      int rope_dims,
      float rope_base,
      float rope_scale,
      float mscale,
      float weight_offset)
      : Primitive(stream),
        rope_mode_(rope_mode),
        is_nvfp4_(is_nvfp4),
        Hq_(Hq),
        Hkv_(Hkv),
        q_head_stride_(q_head_stride),
        eps_(eps),
        rope_dims_(rope_dims),
        rope_base_(rope_base),
        rope_scale_(rope_scale),
        mscale_(mscale),
        weight_offset_(weight_offset) {}

  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error("Qwen4PagedQkNormRopeKvWriteCuda requires CUDA");
  }

  void eval_gpu(
      const std::vector<array>& inputs,
      std::vector<array>& outputs) override {
    auto& encoder = cu::get_command_encoder(stream());
    const array& q_raw = inputs[0];
    const array& k_raw = inputs[1];
    const array& v_raw = inputs[2];
    const array& qw_raw = inputs[3];
    const array& kw_raw = inputs[4];
    const array& k_pool = inputs[5];
    const array& v_pool = inputs[6];
    const array& slots_raw = inputs[7];
    const size_t scale_base = (rope_mode_ == 0) ? 9u : 10u;
    const array* k_scales_in = is_nvfp4_ ? &inputs[scale_base] : nullptr;
    const array* v_scales_in = is_nvfp4_ ? &inputs[scale_base + 1u] : nullptr;

    const void* kp_buf = k_pool.buffer().ptr();
    const void* vp_buf = v_pool.buffer().ptr();
    if (kp_buf == vp_buf || kp_buf == q_raw.buffer().ptr() ||
        kp_buf == k_raw.buffer().ptr() || kp_buf == v_raw.buffer().ptr() ||
        vp_buf == q_raw.buffer().ptr() || vp_buf == k_raw.buffer().ptr() ||
        vp_buf == v_raw.buffer().ptr() ||
        (rope_mode_ == 2 &&
         (kp_buf == inputs[8].buffer().ptr() ||
          kp_buf == inputs[9].buffer().ptr() ||
          vp_buf == inputs[8].buffer().ptr() ||
          vp_buf == inputs[9].buffer().ptr()))) {
      throw std::invalid_argument(
          "Qwen4PagedQkNormRopeKvWriteCuda: pool buffer aliases input");
    }
    if (is_nvfp4_) {
      const void* ks_buf = k_scales_in->buffer().ptr();
      const void* vs_buf = v_scales_in->buffer().ptr();
      if (ks_buf == vs_buf || ks_buf == kp_buf || ks_buf == vp_buf ||
          vs_buf == kp_buf || vs_buf == vp_buf ||
          ks_buf == q_raw.buffer().ptr() || ks_buf == k_raw.buffer().ptr() ||
          ks_buf == v_raw.buffer().ptr() || vs_buf == q_raw.buffer().ptr() ||
          vs_buf == k_raw.buffer().ptr() || vs_buf == v_raw.buffer().ptr() ||
          (rope_mode_ == 2 &&
           (ks_buf == inputs[8].buffer().ptr() ||
            ks_buf == inputs[9].buffer().ptr() ||
            vs_buf == inputs[8].buffer().ptr() ||
            vs_buf == inputs[9].buffer().ptr()))) {
        throw std::invalid_argument(
            "Qwen4PagedQkNormRopeKvWriteCuda: scale plane aliases pool or input");
      }
    }

    // WAR safety: flush any pending CUDA graph that read k_pool / v_pool (or
    // scale planes) before mutating the pools in-place.
    mlx_node::inkling2_cuda::commit_if_kv_pool_read(
        encoder, k_pool, v_pool, k_scales_in, v_scales_in);

    auto ensure_last_contig = [&](const array& a) -> array {
      const int last = a.ndim() - 1;
      if (a.strides(last) == 1 && a.strides(1) >= 0 &&
          (a.ndim() == 3 || a.strides(2) >= 0)) {
        return a;
      }
      auto copy = contiguous_copy_gpu(a, stream());
      encoder.add_temporary(copy);
      return copy;
    };

    array q_in = ensure_last_contig(q_raw);
    array k_in = ensure_last_contig(k_raw);
    array v_in = ensure_last_contig(v_raw);
    array qw = cu::ensure_row_contiguous_aligned<4>(qw_raw, stream(), encoder);
    array kw = cu::ensure_row_contiguous_aligned<4>(kw_raw, stream(), encoder);
    array slots =
        cu::ensure_row_contiguous_aligned<4>(slots_raw, stream(), encoder);
    std::optional<array> positions_opt;
    CUdeviceptr positions_ptr = 0;
    std::optional<array> inv_freq_opt;
    CUdeviceptr inv_freq_ptr = 0;
    std::optional<array> cos_tbl_opt;
    std::optional<array> sin_tbl_opt;
    CUdeviceptr cos_tbl_ptr = 0;
    CUdeviceptr sin_tbl_ptr = 0;
    if (rope_mode_ == 2) {
      cos_tbl_opt.emplace(
          cu::ensure_row_contiguous_aligned<2>(inputs[8], stream(), encoder));
      sin_tbl_opt.emplace(
          cu::ensure_row_contiguous_aligned<2>(inputs[9], stream(), encoder));
      cos_tbl_ptr = reinterpret_cast<CUdeviceptr>(gpu_ptr<void>(*cos_tbl_opt));
      sin_tbl_ptr = reinterpret_cast<CUdeviceptr>(gpu_ptr<void>(*sin_tbl_opt));
    } else {
      positions_opt.emplace(
          cu::ensure_row_contiguous_aligned<4>(inputs[8], stream(), encoder));
      positions_ptr =
          reinterpret_cast<CUdeviceptr>(gpu_ptr<void>(*positions_opt));
      if (rope_mode_ == 1) {
        inv_freq_opt.emplace(
            cu::ensure_row_contiguous_aligned<4>(inputs[9], stream(), encoder));
        inv_freq_ptr =
            reinterpret_cast<CUdeviceptr>(gpu_ptr<void>(*inv_freq_opt));
      }
    }

    const int T = q_in.shape(1);
    const int num_blocks = k_pool.shape(0);
    const int block_size = k_pool.shape(2);
    const int64_t pool_capacity =
        static_cast<int64_t>(num_blocks) * static_cast<int64_t>(block_size);

    const int64_t q_st = q_in.strides(1);
    const int64_t q_sh =
        (q_in.ndim() == 4) ? q_in.strides(2) : static_cast<int64_t>(q_head_stride_);
    const int64_t k_st = k_in.strides(1);
    const int64_t k_sh = (k_in.ndim() == 4) ? k_in.strides(2) : 256;
    const int64_t v_st = v_in.strides(1);
    const int64_t v_sh = (v_in.ndim() == 4) ? v_in.strides(2) : 256;

    outputs[0].set_data(cu::malloc_async(outputs[0].nbytes(), encoder));
    outputs[1].copy_shared_buffer(k_pool);
    outputs[2].copy_shared_buffer(v_pool);
    if (is_nvfp4_) {
      outputs[3].copy_shared_buffer(*k_scales_in);
      outputs[4].copy_shared_buffer(*v_scales_in);
    }

    encoder.set_input_array(q_in);
    encoder.set_input_array(k_in);
    encoder.set_input_array(v_in);
    encoder.set_input_array(qw);
    encoder.set_input_array(kw);
    encoder.set_input_array(slots);
    if (positions_opt) {
      encoder.set_input_array(*positions_opt);
    }
    if (inv_freq_opt) {
      encoder.set_input_array(*inv_freq_opt);
    }
    if (cos_tbl_opt) {
      encoder.set_input_array(*cos_tbl_opt);
      encoder.set_input_array(*sin_tbl_opt);
    }
    encoder.set_output_array(outputs[0]);
    encoder.set_output_array(outputs[1]);
    encoder.set_output_array(outputs[2]);
    if (is_nvfp4_) {
      encoder.set_output_array(outputs[3]);
      encoder.set_output_array(outputs[4]);
    }

    const bool w_is_f32 = (qw.dtype() == float32);
    static constexpr const char* kEntries[2][3][2] = {
        {
            {"qwen4_paged_qk_norm_rope_kv_write_cuda<false, 0, false>",
             "qwen4_paged_qk_norm_rope_kv_write_cuda<false, 0, true>"},
            {"qwen4_paged_qk_norm_rope_kv_write_cuda<false, 1, false>",
             "qwen4_paged_qk_norm_rope_kv_write_cuda<false, 1, true>"},
            {"qwen4_paged_qk_norm_rope_kv_write_cuda<false, 2, false>",
             "qwen4_paged_qk_norm_rope_kv_write_cuda<false, 2, true>"},
        },
        {
            {"qwen4_paged_qk_norm_rope_kv_write_cuda<true, 0, false>",
             "qwen4_paged_qk_norm_rope_kv_write_cuda<true, 0, true>"},
            {"qwen4_paged_qk_norm_rope_kv_write_cuda<true, 1, false>",
             "qwen4_paged_qk_norm_rope_kv_write_cuda<true, 1, true>"},
            {"qwen4_paged_qk_norm_rope_kv_write_cuda<true, 2, false>",
             "qwen4_paged_qk_norm_rope_kv_write_cuda<true, 2, true>"},
        },
    };
    auto kernel = cu::jit_kernel(
        encoder.device(), qwen4_qsa_paged_source,
        kEntries[w_is_f32 ? 1 : 0][rope_mode_][is_nvfp4_ ? 1 : 0]);

    const float log2_base = (rope_dims_ > 0 && rope_mode_ == 0)
        ? std::log2(rope_base_)
        : 0.0f;
    const int64_t total_warps =
        static_cast<int64_t>(T) * static_cast<int64_t>(Hq_ + 2 * Hkv_);
    const int warps_per_cta = (total_warps <= 64) ? 1 : 4;
    const int64_t grid_x = (total_warps + warps_per_cta - 1) / warps_per_cta;
    if (grid_x > static_cast<int64_t>(std::numeric_limits<uint32_t>::max())) {
      throw std::runtime_error(
          "Qwen4PagedQkNormRopeKvWriteCuda: grid size overflow");
    }

    const CUdeviceptr ks_out_ptr = is_nvfp4_
        ? reinterpret_cast<CUdeviceptr>(gpu_ptr<void>(outputs[3]))
        : 0;
    const CUdeviceptr vs_out_ptr = is_nvfp4_
        ? reinterpret_cast<CUdeviceptr>(gpu_ptr<void>(outputs[4]))
        : 0;

    cu::KernelArgs args;
    args.append(q_in);
    args.append(k_in);
    args.append(v_in);
    args.append(qw);
    args.append(kw);
    args.append(slots);
    args.append<CUdeviceptr>(positions_ptr);
    args.append<CUdeviceptr>(inv_freq_ptr);
    args.append<CUdeviceptr>(cos_tbl_ptr);
    args.append<CUdeviceptr>(sin_tbl_ptr);
    args.append(outputs[0]);
    args.append(outputs[1]);
    args.append(outputs[2]);
    args.append<CUdeviceptr>(ks_out_ptr);
    args.append<CUdeviceptr>(vs_out_ptr);
    args.append<int32_t>(T);
    args.append<int32_t>(Hq_);
    args.append<int32_t>(Hkv_);
    args.append<int32_t>(block_size);
    args.append<int64_t>(pool_capacity);
    args.append<int32_t>(rope_dims_);
    args.append<float>(eps_);
    args.append<float>(log2_base);
    args.append<float>(rope_scale_);
    args.append<float>(mscale_);
    args.append<float>(weight_offset_);
    args.append<int64_t>(q_st);
    args.append<int64_t>(q_sh);
    args.append<int64_t>(k_st);
    args.append<int64_t>(k_sh);
    args.append<int64_t>(v_st);
    args.append<int64_t>(v_sh);

    encoder.add_kernel_node_raw(
        kernel, dim3(static_cast<uint32_t>(grid_x), 1, 1),
        dim3(warps_per_cta * 32, 1, 1), {}, 0, args.args());
  }

  DEFINE_NAME(Qwen4PagedQkNormRopeKvWriteCuda)

  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    const int T = inputs[0].shape(1);
    if (is_nvfp4_) {
      const size_t scale_base = (rope_mode_ == 0) ? 9u : 10u;
      return {
          Shape{1, Hq_, T, 256},
          inputs[5].shape(),
          inputs[6].shape(),
          inputs[scale_base].shape(),
          inputs[scale_base + 1u].shape(),
      };
    }
    return {Shape{1, Hq_, T, 256}, inputs[5].shape(), inputs[6].shape()};
  }

  bool is_equivalent(const Primitive& other) const override {
    const auto* rhs =
        dynamic_cast<const Qwen4PagedQkNormRopeKvWriteCuda*>(&other);
    return rhs && rope_mode_ == rhs->rope_mode_ &&
        is_nvfp4_ == rhs->is_nvfp4_ && Hq_ == rhs->Hq_ && Hkv_ == rhs->Hkv_ &&
        q_head_stride_ == rhs->q_head_stride_ && eps_ == rhs->eps_ &&
        rope_dims_ == rhs->rope_dims_ && rope_base_ == rhs->rope_base_ &&
        rope_scale_ == rhs->rope_scale_ && mscale_ == rhs->mscale_ &&
        weight_offset_ == rhs->weight_offset_;
  }

  std::vector<array> vjp(
      const std::vector<array>&,
      const std::vector<array>&,
      const std::vector<int>&,
      const std::vector<array>&) override {
    throw std::runtime_error(
        "Qwen4PagedQkNormRopeKvWriteCuda is inference-only");
  }

 private:
  int rope_mode_;
  bool is_nvfp4_;
  int Hq_;
  int Hkv_;
  int q_head_stride_;
  float eps_;
  int rope_dims_;
  float rope_base_;
  float rope_scale_;
  float mscale_;
  float weight_offset_;
};

// ============================================================================
// 2. Paged QSA Prefill (Dense FlashAttention-2 + Sparse TC Indexer/qtiled)
// ============================================================================
class Qwen4PagedQsaPrefillCuda final : public UnaryPrimitive {
 public:
  Qwen4PagedQsaPrefillCuda(
      Stream stream,
      int base_pos,
      int num_index_blocks,
      float scale,
      int top_k_blocks,
      bool sparse_mode,
      bool has_iw,
      bool iq_is_qhd,
      bool is_nvfp4,
      bool idx_fp8,
      bool has_gate)
      : UnaryPrimitive(stream),
        base_pos_(base_pos),
        num_index_blocks_(num_index_blocks),
        scale_(scale),
        top_k_blocks_(top_k_blocks),
        sparse_mode_(sparse_mode),
        has_iw_(has_iw),
        iq_is_qhd_(iq_is_qhd),
        is_nvfp4_(is_nvfp4),
        idx_fp8_(idx_fp8),
        has_gate_(has_gate) {}

  void eval_cpu(const std::vector<array>&, array&) override {
    throw std::runtime_error("Qwen4PagedQsaPrefillCuda requires CUDA");
  }

  void eval_gpu(const std::vector<array>& inputs, array& out) override {
    auto& encoder = cu::get_command_encoder(stream());
    array q = cu::ensure_row_contiguous_aligned<16>(inputs[0], stream(), encoder);
    array k_pool = ensure_pool_aligned16(inputs[1], stream(), encoder);
    array v_pool = ensure_pool_aligned16(inputs[2], stream(), encoder);
    array bt = cu::ensure_row_contiguous_aligned<4>(inputs[3], stream(), encoder);

    size_t idx = 4;
    std::optional<array> ks_opt;
    std::optional<array> vs_opt;
    CUdeviceptr ks_ptr = 0;
    CUdeviceptr vs_ptr = 0;
    if (is_nvfp4_) {
      ks_opt.emplace(
          cu::ensure_row_contiguous_aligned<4>(inputs[idx++], stream(), encoder));
      vs_opt.emplace(
          cu::ensure_row_contiguous_aligned<4>(inputs[idx++], stream(), encoder));
      ks_ptr = reinterpret_cast<CUdeviceptr>(gpu_ptr<void>(*ks_opt));
      vs_ptr = reinterpret_cast<CUdeviceptr>(gpu_ptr<void>(*vs_opt));
    }

    std::optional<array> qg_opt;
    CUdeviceptr qg_ptr = 0;
    int64_t qg_st = 0;
    int64_t qg_sh = 0;
    if (has_gate_) {
      const array& qg_raw = inputs[idx++];
      if (qg_raw.strides(3) == 1 && qg_raw.strides(1) >= 0 &&
          qg_raw.strides(2) >= 0 && (qg_raw.strides(1) & 1) == 0 &&
          (qg_raw.strides(2) & 1) == 0 &&
          (reinterpret_cast<uintptr_t>(gpu_ptr<void>(qg_raw)) & 3u) == 0) {
        qg_opt.emplace(qg_raw);
      } else {
        auto copy = contiguous_copy_gpu(qg_raw, stream());
        encoder.add_temporary(copy);
        qg_opt.emplace(std::move(copy));
      }
      qg_ptr = reinterpret_cast<CUdeviceptr>(gpu_ptr<void>(*qg_opt));
      qg_st = qg_opt->strides(1);
      qg_sh = qg_opt->strides(2);
    }

    mlx_node::inkling2_cuda::record_kv_pool_read(
        encoder, k_pool, v_pool,
        is_nvfp4_ ? &(*ks_opt) : nullptr,
        is_nvfp4_ ? &(*vs_opt) : nullptr);

    const int Hq = q.shape(1);
    const int Q_len = q.shape(2);
    const int num_pool_blocks = k_pool.shape(0);
    const int Hkv = k_pool.shape(1);
    const int gqa = Hq / Hkv;
    const int max_pages = static_cast<int>(bt.size());
    const float scale_log2 = scale_ * kLog2E;

    out.set_data(cu::malloc_async(out.nbytes(), encoder));

    if (!sparse_mode_) {
      encoder.set_input_array(q);
      encoder.set_input_array(k_pool);
      encoder.set_input_array(v_pool);
      if (is_nvfp4_) {
        encoder.set_input_array(*ks_opt);
        encoder.set_input_array(*vs_opt);
      }
      if (qg_opt) {
        encoder.set_input_array(*qg_opt);
      }
      encoder.set_input_array(bt);
      encoder.set_output_array(out);

      static constexpr const char* kDenseEntries[2][2] = {
          {"qwen4_paged_dense_prefill_d256_cuda<false, false>",
           "qwen4_paged_dense_prefill_d256_cuda<false, true>"},
          {"qwen4_paged_dense_prefill_d256_cuda<true, false>",
           "qwen4_paged_dense_prefill_d256_cuda<true, true>"},
      };
      auto kernel = cu::jit_kernel(
          encoder.device(), qwen4_qsa_paged_source,
          kDenseEntries[is_nvfp4_ ? 1 : 0][has_gate_ ? 1 : 0]);
      const int num_q_blocks = (Q_len + 63) / 64;
      cu::KernelArgs args;
      args.append(q);
      args.append(k_pool);
      args.append(v_pool);
      args.append<CUdeviceptr>(ks_ptr);
      args.append<CUdeviceptr>(vs_ptr);
      args.append(bt);
      args.append<CUdeviceptr>(qg_ptr);
      args.append(out);
      args.append<int32_t>(Hkv);
      args.append<int32_t>(gqa);
      args.append<int32_t>(Q_len);
      args.append<int32_t>(base_pos_);
      args.append<int32_t>(max_pages);
      args.append<int32_t>(num_pool_blocks);
      args.append<float>(scale_log2);
      args.append<int64_t>(qg_st);
      args.append<int64_t>(qg_sh);
      encoder.add_kernel_node_raw(
          kernel, dim3(num_q_blocks * gqa, Hkv, 1), dim3(128, 1, 1), {}, 0,
          args.args());
      return;
    }

    // Sparse path: iq, index_pool, optional iw
    array iq = cu::ensure_row_contiguous_aligned<16>(inputs[idx++], stream(), encoder);
    array index_pool = ensure_pool_aligned16(inputs[idx++], stream(), encoder);
    mlx_node::inkling2_cuda::record_pool_ptr_read(encoder, index_pool);
    std::optional<array> iw_opt;
    CUdeviceptr iw_ptr = 0;
    int iw_is_f32 = 0;
    if (has_iw_) {
      iw_opt.emplace(
          cu::ensure_row_contiguous_aligned<4>(inputs[idx++], stream(), encoder));
      iw_ptr = reinterpret_cast<CUdeviceptr>(gpu_ptr<void>(*iw_opt));
      iw_is_f32 = (iw_opt->dtype() == float32) ? 1 : 0;
    }

    const int K_len = base_pos_ + Q_len;
    const int eff_nb = std::min(num_index_blocks_, max_pages * 8);
    const int full_stride = (eff_nb + 7) & ~7;
    constexpr size_t kTargetScratchFloats = 8 * 1024 * 1024;  // 32 MiB (L2-resident; freed on unload)
    int q_chunk = (full_stride > 0)
        ? static_cast<int>(kTargetScratchFloats / static_cast<size_t>(full_stride))
        : Q_len;
    q_chunk = (q_chunk / 64) * 64;
    if (q_chunk < 64) q_chunk = 64;
    if (q_chunk > Q_len) q_chunk = Q_len;
    const size_t need_scores_pre =
        static_cast<size_t>(q_chunk) * static_cast<size_t>(std::max(8, full_stride));
    const bool use_qtiled = (gqa == 12 || gqa == 8);
    const int qt_bq = (gqa == 8) ? 8 : 5;
    const int max_tiles = (gqa == 8) ? 192 : 152;
    const int qt_count = use_qtiled ? ((Q_len + qt_bq - 1) / qt_bq) : 0;
    const size_t need_tile_blks = use_qtiled
        ? (static_cast<size_t>(qt_count) * static_cast<size_t>(max_tiles) * 8ull)
        : 0;
    const size_t need_tile_cmask = use_qtiled
        ? (static_cast<size_t>(qt_count) * static_cast<size_t>(max_tiles) *
           static_cast<size_t>(qt_bq))
        : 0;

    auto& ws = get_qsa_paged_workspace(
        encoder.device().cuda_device(), stream().index);
    std::optional<array> block_ids_ref;
    std::optional<array> num_selected_ref;
    std::optional<array> scores_pre_ref;
    std::optional<array> tile_blks_ref;
    std::optional<array> tile_cmask_ref;
    std::optional<array> tile_counts_ref;
    {
      std::lock_guard<std::mutex> lk(ws.mu);
      ws.ensure_locked(
          Q_len, 0, 0, 0, need_scores_pre, need_tile_blks, need_tile_cmask,
          qt_count, encoder);
      ++ws.use_gen;
      block_ids_ref = ws.block_ids;
      num_selected_ref = ws.num_selected;
      scores_pre_ref = ws.scores_pre;
      if (qt_count > 0) {
        tile_blks_ref = ws.tile_blks;
        tile_cmask_ref = ws.tile_cmask;
        tile_counts_ref = ws.tile_counts;
      }
    }

    const array& block_ids = *block_ids_ref;
    const array& num_selected = *num_selected_ref;
    const array& scores = *scores_pre_ref;
    encoder.add_temporary(block_ids);
    encoder.add_temporary(num_selected);
    encoder.add_temporary(scores);
    if (tile_blks_ref) {
      encoder.add_temporary(*tile_blks_ref);
      encoder.add_temporary(*tile_cmask_ref);
      encoder.add_temporary(*tile_counts_ref);
    }

    auto k_score = cu::jit_kernel(
        encoder.device(), qwen4_qsa_paged_source,
        idx_fp8_ ? "qwen4_qsa_paged_index_score_tc_cuda<true>"
                 : "qwen4_qsa_paged_index_score_tc_cuda<false>");
    auto k_topk = cu::jit_kernel(
        encoder.device(), qwen4_qsa_paged_source,
        "qwen4_qsa_paged_topk_radix_cuda");

    for (int q0 = 0; q0 < Q_len; q0 += q_chunk) {
      const int q_cnt = std::min(q_chunk, Q_len - q0);
      const int max_comp =
          std::min((base_pos_ + q0 + q_cnt) >> 2, eff_nb);
      const int s_stride = std::max(8, (max_comp + 7) & ~7);

      if (max_comp > top_k_blocks_) {
        encoder.set_input_array(iq);
        if (iw_opt) encoder.set_input_array(*iw_opt);
        encoder.set_input_array(index_pool);
        encoder.set_input_array(bt);
        encoder.set_output_array(scores);

        cu::KernelArgs sargs;
        sargs.append(iq);
        sargs.append<CUdeviceptr>(iw_ptr);
        sargs.append(index_pool);
        sargs.append(bt);
        sargs.append(scores);
        sargs.append<int32_t>(Q_len);
        sargs.append<int32_t>(q0);
        sargs.append<int32_t>(q_cnt);
        sargs.append<int32_t>(max_comp);
        sargs.append<int32_t>(s_stride);
        sargs.append<int32_t>(max_pages);
        sargs.append<int32_t>(num_pool_blocks);
        sargs.append<int32_t>(iq_is_qhd_ ? 1 : 0);
        sargs.append<int32_t>(iw_is_f32);
        const uint32_t q_tiles = static_cast<uint32_t>((q_cnt + 63) / 64);
        const uint32_t k_tiles = static_cast<uint32_t>((max_comp + 63) / 64);
        if (k_tiles > 65535u) {
          throw std::runtime_error(
              "Qwen4PagedQsaPrefillCuda: index_score k_tiles exceeds gridDim.y limit");
        }
        encoder.add_kernel_node_raw(
            k_score, dim3(q_tiles, k_tiles, 1),
            dim3(256, 1, 1), {}, 0, sargs.args());
      }

      encoder.set_input_array(scores);
      encoder.set_output_array(scores);
      encoder.set_output_array(block_ids);
      encoder.set_output_array(num_selected);

      cu::KernelArgs targs;
      targs.append(scores);
      targs.append(block_ids);
      targs.append(num_selected);
      targs.append<int32_t>(q0);
      targs.append<int32_t>(eff_nb);
      targs.append<int32_t>(s_stride);
      targs.append<int32_t>(base_pos_);
      targs.append<int32_t>(top_k_blocks_);
      encoder.add_kernel_node_raw(
          k_topk, dim3(q_cnt, 1, 1), dim3(256, 1, 1), {}, 0, targs.args());
    }

    static constexpr const char* kIndEntries[3][2][2] = {
        {
            {"qwen4_qsa_paged_sdpa_prefill_indep4w_cuda<4, 8, false, false>",
             "qwen4_qsa_paged_sdpa_prefill_indep4w_cuda<4, 8, false, true>"},
            {"qwen4_qsa_paged_sdpa_prefill_indep4w_cuda<4, 8, true, false>",
             "qwen4_qsa_paged_sdpa_prefill_indep4w_cuda<4, 8, true, true>"},
        },
        {
            {"qwen4_qsa_paged_sdpa_prefill_indep4w_cuda<4, 12, false, false>",
             "qwen4_qsa_paged_sdpa_prefill_indep4w_cuda<4, 12, false, true>"},
            {"qwen4_qsa_paged_sdpa_prefill_indep4w_cuda<4, 12, true, false>",
             "qwen4_qsa_paged_sdpa_prefill_indep4w_cuda<4, 12, true, true>"},
        },
        {
            {"qwen4_qsa_paged_sdpa_prefill_indep4w_cuda<3, 16, false, false>",
             "qwen4_qsa_paged_sdpa_prefill_indep4w_cuda<3, 16, false, true>"},
            {"qwen4_qsa_paged_sdpa_prefill_indep4w_cuda<3, 16, true, false>",
             "qwen4_qsa_paged_sdpa_prefill_indep4w_cuda<3, 16, true, true>"},
        },
    };
    const int nv_idx = is_nvfp4_ ? 1 : 0;
    const int gate_idx = has_gate_ ? 1 : 0;

    if (use_qtiled) {
      const array& tile_blks = *tile_blks_ref;
      const array& tile_cmask = *tile_cmask_ref;
      const array& tile_counts = *tile_counts_ref;
      const char* pm_entry = (gqa == 8)
          ? "qwen4_qsa_paged_premerge_bq_cuda<8, 192>"
          : "qwen4_qsa_paged_premerge_bq_cuda<5, 152>";
      static constexpr const char* kQtEntries[2][2][2] = {
          {
              {"qwen4_qsa_paged_sdpa_prefill_qtiled_cuda<12, 5, false, false>",
               "qwen4_qsa_paged_sdpa_prefill_qtiled_cuda<12, 5, false, true>"},
              {"qwen4_qsa_paged_sdpa_prefill_qtiled_cuda<12, 5, true, false>",
               "qwen4_qsa_paged_sdpa_prefill_qtiled_cuda<12, 5, true, true>"},
          },
          {
              {"qwen4_qsa_paged_sdpa_prefill_qtiled_cuda<8, 8, false, false>",
               "qwen4_qsa_paged_sdpa_prefill_qtiled_cuda<8, 8, false, true>"},
              {"qwen4_qsa_paged_sdpa_prefill_qtiled_cuda<8, 8, true, false>",
               "qwen4_qsa_paged_sdpa_prefill_qtiled_cuda<8, 8, true, true>"},
          },
      };
      const char* qt_entry = kQtEntries[gqa == 8 ? 1 : 0][nv_idx][gate_idx];
      const char* ind_entry = kIndEntries[gqa == 8 ? 0 : 1][nv_idx][gate_idx];
      const int qt_br = gqa * qt_bq;
      const int qt_smem_bytes =
          (qt_br * 128 + 2 * 32 * 256) * static_cast<int>(sizeof(uint16_t));

      encoder.set_input_array(block_ids);
      encoder.set_input_array(num_selected);
      encoder.set_output_array(tile_blks);
      encoder.set_output_array(tile_cmask);
      encoder.set_output_array(tile_counts);
      auto k_pm = cu::jit_kernel(
          encoder.device(), qwen4_qsa_paged_source, pm_entry);
      cu::KernelArgs pargs;
      pargs.append(block_ids);
      pargs.append(num_selected);
      pargs.append(tile_blks);
      pargs.append(tile_cmask);
      pargs.append(tile_counts);
      pargs.append<int32_t>(Q_len);
      pargs.append<int32_t>(top_k_blocks_);
      pargs.append<int32_t>(max_tiles);
      encoder.add_kernel_node_raw(
          k_pm, dim3(qt_count, 1, 1), dim3(256, 1, 1), {}, 0, pargs.args());

      encoder.set_input_array(q);
      encoder.set_input_array(k_pool);
      encoder.set_input_array(v_pool);
      if (is_nvfp4_) {
        encoder.set_input_array(*ks_opt);
        encoder.set_input_array(*vs_opt);
      }
      if (qg_opt) {
        encoder.set_input_array(*qg_opt);
      }
      encoder.set_input_array(bt);
      encoder.set_input_array(tile_blks);
      encoder.set_input_array(tile_cmask);
      encoder.set_input_array(tile_counts);
      encoder.set_output_array(out);
      auto k_qt = cu::jit_kernel(
          encoder.device(), qwen4_qsa_paged_source, qt_entry);
      ensure_dynamic_smem(k_qt, qt_smem_bytes);
      cu::KernelArgs qargs;
      qargs.append(q);
      qargs.append(k_pool);
      qargs.append(v_pool);
      qargs.append<CUdeviceptr>(ks_ptr);
      qargs.append<CUdeviceptr>(vs_ptr);
      qargs.append(bt);
      qargs.append(tile_blks);
      qargs.append(tile_cmask);
      qargs.append(tile_counts);
      qargs.append<CUdeviceptr>(qg_ptr);
      qargs.append(out);
      qargs.append<int32_t>(Hkv);
      qargs.append<int32_t>(Q_len);
      qargs.append<int32_t>(K_len);
      qargs.append<int32_t>(base_pos_);
      qargs.append<int32_t>(eff_nb);
      qargs.append<int32_t>(max_tiles);
      qargs.append<int32_t>(max_pages);
      qargs.append<int32_t>(num_pool_blocks);
      qargs.append<float>(scale_log2);
      qargs.append<int64_t>(qg_st);
      qargs.append<int64_t>(qg_sh);
      encoder.add_kernel_node_raw(
          k_qt, dim3(qt_count, Hkv, 1), dim3(128, 1, 1), {},
          static_cast<uint32_t>(qt_smem_bytes), qargs.args());

      encoder.set_input_array(q);
      encoder.set_input_array(k_pool);
      encoder.set_input_array(v_pool);
      if (is_nvfp4_) {
        encoder.set_input_array(*ks_opt);
        encoder.set_input_array(*vs_opt);
      }
      if (qg_opt) {
        encoder.set_input_array(*qg_opt);
      }
      encoder.set_input_array(bt);
      encoder.set_input_array(block_ids);
      encoder.set_input_array(num_selected);
      encoder.set_input_array(tile_counts);
      encoder.set_output_array(out);
      encoder.set_output_array(block_ids);
      encoder.set_output_array(num_selected);
      encoder.set_output_array(scores);
      encoder.set_output_array(tile_blks);
      encoder.set_output_array(tile_cmask);
      encoder.set_output_array(tile_counts);
      auto k_ind = cu::jit_kernel(
          encoder.device(), qwen4_qsa_paged_source, ind_entry);
      cu::KernelArgs iargs;
      iargs.append(q);
      iargs.append(k_pool);
      iargs.append(v_pool);
      iargs.append<CUdeviceptr>(ks_ptr);
      iargs.append<CUdeviceptr>(vs_ptr);
      iargs.append(bt);
      iargs.append(block_ids);
      iargs.append(num_selected);
      iargs.append(tile_counts);
      iargs.append<CUdeviceptr>(qg_ptr);
      iargs.append(out);
      iargs.append<int32_t>(Hkv);
      iargs.append<int32_t>(gqa);
      iargs.append<int32_t>(Q_len);
      iargs.append<int32_t>(K_len);
      iargs.append<int32_t>(top_k_blocks_);
      iargs.append<int32_t>(base_pos_);
      iargs.append<int32_t>(eff_nb);
      iargs.append<int32_t>(max_pages);
      iargs.append<int32_t>(num_pool_blocks);
      iargs.append<float>(scale_log2);
      iargs.append<int32_t>(qt_bq);
      iargs.append<int64_t>(qg_st);
      iargs.append<int64_t>(qg_sh);
      encoder.add_kernel_node_raw(
          k_ind, dim3((Q_len + 3) / 4, Hkv, 1), dim3(128, 1, 1), {}, 0,
          iargs.args());
    } else {
      const int bq = (gqa <= 12) ? 4 : 3;
      const int gqa_bucket = (gqa <= 8) ? 0 : (gqa <= 12 ? 1 : 2);
      const char* entry = kIndEntries[gqa_bucket][nv_idx][gate_idx];
      encoder.set_input_array(q);
      encoder.set_input_array(k_pool);
      encoder.set_input_array(v_pool);
      if (is_nvfp4_) {
        encoder.set_input_array(*ks_opt);
        encoder.set_input_array(*vs_opt);
      }
      if (qg_opt) {
        encoder.set_input_array(*qg_opt);
      }
      encoder.set_input_array(bt);
      encoder.set_input_array(block_ids);
      encoder.set_input_array(num_selected);
      encoder.set_output_array(out);
      encoder.set_output_array(block_ids);
      encoder.set_output_array(num_selected);
      encoder.set_output_array(scores);

      auto k_ind = cu::jit_kernel(
          encoder.device(), qwen4_qsa_paged_source, entry);
      cu::KernelArgs iargs;
      iargs.append(q);
      iargs.append(k_pool);
      iargs.append(v_pool);
      iargs.append<CUdeviceptr>(ks_ptr);
      iargs.append<CUdeviceptr>(vs_ptr);
      iargs.append(bt);
      iargs.append(block_ids);
      iargs.append(num_selected);
      iargs.append<CUdeviceptr>(0);
      iargs.append<CUdeviceptr>(qg_ptr);
      iargs.append(out);
      iargs.append<int32_t>(Hkv);
      iargs.append<int32_t>(gqa);
      iargs.append<int32_t>(Q_len);
      iargs.append<int32_t>(K_len);
      iargs.append<int32_t>(top_k_blocks_);
      iargs.append<int32_t>(base_pos_);
      iargs.append<int32_t>(eff_nb);
      iargs.append<int32_t>(max_pages);
      iargs.append<int32_t>(num_pool_blocks);
      iargs.append<float>(scale_log2);
      iargs.append<int32_t>(1);
      iargs.append<int64_t>(qg_st);
      iargs.append<int64_t>(qg_sh);
      encoder.add_kernel_node_raw(
          k_ind, dim3((Q_len + bq - 1) / bq, Hkv, 1), dim3(bq * 32, 1, 1), {},
          0, iargs.args());
    }
  }

  DEFINE_NAME(Qwen4PagedQsaPrefillCuda)

  bool is_equivalent(const Primitive& other) const override {
    const auto* rhs = dynamic_cast<const Qwen4PagedQsaPrefillCuda*>(&other);
    return rhs && base_pos_ == rhs->base_pos_ &&
        num_index_blocks_ == rhs->num_index_blocks_ && scale_ == rhs->scale_ &&
        top_k_blocks_ == rhs->top_k_blocks_ &&
        sparse_mode_ == rhs->sparse_mode_ && has_iw_ == rhs->has_iw_ &&
        iq_is_qhd_ == rhs->iq_is_qhd_ && is_nvfp4_ == rhs->is_nvfp4_ &&
        idx_fp8_ == rhs->idx_fp8_ && has_gate_ == rhs->has_gate_;
  }

  std::vector<array> vjp(
      const std::vector<array>&,
      const std::vector<array>&,
      const std::vector<int>&,
      const std::vector<array>&) override {
    throw std::runtime_error("Qwen4PagedQsaPrefillCuda is inference-only");
  }

 private:
  int base_pos_;
  int num_index_blocks_;
  float scale_;
  int top_k_blocks_;
  bool sparse_mode_;
  bool has_iw_;
  bool iq_is_qhd_;
  bool is_nvfp4_;
  bool idx_fp8_;
  bool has_gate_;
};

// ============================================================================
// 3. Unified Paged QSA Batched Decode / Verify / Tree / Multi-Lane (T <= 32)
// ============================================================================
class Qwen4PagedQsaAttentionBatchCuda final : public Primitive {
 public:
  Qwen4PagedQsaAttentionBatchCuda(
      Stream stream,
      int num_lanes,
      int max_pages,
      int mask_mode,
      float scale,
      int top_k_blocks,
      bool all_dense,
      bool has_iw,
      bool iq_is_qhd,
      bool has_tree_extra,
      bool is_nvfp4,
      bool idx_fp8,
      bool export_blocks = false)
      : Primitive(stream),
        num_lanes_(num_lanes),
        max_pages_(max_pages),
        mask_mode_(mask_mode),
        scale_(scale),
        top_k_blocks_(top_k_blocks),
        all_dense_(all_dense),
        has_iw_(has_iw),
        iq_is_qhd_(iq_is_qhd),
        has_tree_extra_(has_tree_extra),
        is_nvfp4_(is_nvfp4),
        idx_fp8_(idx_fp8),
        export_blocks_(export_blocks) {}

  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error("Qwen4PagedQsaAttentionBatchCuda requires CUDA");
  }

  void eval_gpu(
      const std::vector<array>& inputs,
      std::vector<array>& outputs) override {
    array& out = outputs[0];
    auto& encoder = cu::get_command_encoder(stream());
    // Fixed prefix inputs:
    //   0: q [1, Hq, T_tot, 256]
    //   1: k_pool [num_blocks, Hkv, 32, 256] BF16 or [num_blocks, Hkv, 32, 128] U8
    //   2: v_pool [num_blocks, Hkv, 32, 256] BF16 or [num_blocks, Hkv, 32, 128] U8
    //   3: block_table [L, max_pages] (or [max_pages] when L==1)
    //   4: row_to_lane [T_tot]
    //   5: query_ends [T_tot]
    //   6: lane_num_blocks [L]
    // Optional tail inputs in order:
    //   if is_nvfp4_: k_scales, v_scales
    //   if !all_dense_: iq, index_pool
    //   if !all_dense_ && has_iw_: iw
    //   if mask_mode_ == 1: tree_mask, lane_tree_base_pos, lane_tree_len
    //   if has_tree_extra_: extra_index_keys, extra_kv_slots, row_extra_ids,
    //                       row_extra_cnt, tail_mask
    array q = cu::ensure_row_contiguous_aligned<16>(inputs[0], stream(), encoder);
    array k_pool = ensure_pool_aligned16(inputs[1], stream(), encoder);
    array v_pool = ensure_pool_aligned16(inputs[2], stream(), encoder);
    array bt = cu::ensure_row_contiguous_aligned<4>(inputs[3], stream(), encoder);
    array row_to_lane =
        cu::ensure_row_contiguous_aligned<4>(inputs[4], stream(), encoder);
    array query_ends =
        cu::ensure_row_contiguous_aligned<4>(inputs[5], stream(), encoder);
    array lane_nb =
        cu::ensure_row_contiguous_aligned<4>(inputs[6], stream(), encoder);

    size_t idx = 7;
    std::optional<array> ks_opt;
    std::optional<array> vs_opt;
    CUdeviceptr ks_ptr = 0;
    CUdeviceptr vs_ptr = 0;
    if (is_nvfp4_) {
      ks_opt.emplace(
          cu::ensure_row_contiguous_aligned<4>(inputs[idx++], stream(), encoder));
      vs_opt.emplace(
          cu::ensure_row_contiguous_aligned<4>(inputs[idx++], stream(), encoder));
      ks_ptr = reinterpret_cast<CUdeviceptr>(gpu_ptr<void>(*ks_opt));
      vs_ptr = reinterpret_cast<CUdeviceptr>(gpu_ptr<void>(*vs_opt));
    }

    mlx_node::inkling2_cuda::record_kv_pool_read(
        encoder, k_pool, v_pool,
        is_nvfp4_ ? &(*ks_opt) : nullptr,
        is_nvfp4_ ? &(*vs_opt) : nullptr);
    std::optional<array> iq_opt;
    std::optional<array> index_pool_opt;
    std::optional<array> iw_opt;
    CUdeviceptr iw_ptr = 0;
    int iw_is_f32 = 0;
    if (!all_dense_) {
      iq_opt.emplace(
          cu::ensure_row_contiguous_aligned<16>(inputs[idx++], stream(), encoder));
      index_pool_opt.emplace(
          ensure_pool_aligned16(inputs[idx++], stream(), encoder));
      mlx_node::inkling2_cuda::record_pool_ptr_read(encoder, *index_pool_opt);
      if (has_iw_) {
        iw_opt.emplace(
            cu::ensure_row_contiguous_aligned<4>(inputs[idx++], stream(), encoder));
        iw_ptr = reinterpret_cast<CUdeviceptr>(gpu_ptr<void>(*iw_opt));
        iw_is_f32 = (iw_opt->dtype() == float32) ? 1 : 0;
      }
    }
    std::optional<array> tree_mask_opt;
    std::optional<array> lane_tree_base_pos_opt;
    std::optional<array> lane_tree_len_opt;
    CUdeviceptr tree_mask_ptr = 0;
    CUdeviceptr lane_tree_base_pos_ptr = 0;
    CUdeviceptr lane_tree_len_ptr = 0;
    if (mask_mode_ == 1) {
      tree_mask_opt.emplace(
          cu::ensure_row_contiguous_aligned<4>(inputs[idx++], stream(), encoder));
      lane_tree_base_pos_opt.emplace(
          cu::ensure_row_contiguous_aligned<4>(inputs[idx++], stream(), encoder));
      lane_tree_len_opt.emplace(
          cu::ensure_row_contiguous_aligned<4>(inputs[idx++], stream(), encoder));
      tree_mask_ptr = reinterpret_cast<CUdeviceptr>(gpu_ptr<void>(*tree_mask_opt));
      lane_tree_base_pos_ptr =
          reinterpret_cast<CUdeviceptr>(gpu_ptr<void>(*lane_tree_base_pos_opt));
      lane_tree_len_ptr =
          reinterpret_cast<CUdeviceptr>(gpu_ptr<void>(*lane_tree_len_opt));
    }

    std::optional<array> extra_index_keys_opt;
    std::optional<array> extra_kv_slots_opt;
    std::optional<array> row_extra_ids_opt;
    std::optional<array> row_extra_cnt_opt;
    std::optional<array> tail_mask_opt;
    CUdeviceptr extra_index_keys_ptr = 0;
    CUdeviceptr extra_kv_slots_ptr = 0;
    CUdeviceptr row_extra_ids_ptr = 0;
    CUdeviceptr row_extra_cnt_ptr = 0;
    CUdeviceptr tail_mask_ptr = 0;
    int num_extra = 0;
    if (has_tree_extra_) {
      extra_index_keys_opt.emplace(
          cu::ensure_row_contiguous_aligned<16>(inputs[idx++], stream(), encoder));
      extra_kv_slots_opt.emplace(
          cu::ensure_row_contiguous_aligned<4>(inputs[idx++], stream(), encoder));
      row_extra_ids_opt.emplace(
          cu::ensure_row_contiguous_aligned<4>(inputs[idx++], stream(), encoder));
      row_extra_cnt_opt.emplace(
          cu::ensure_row_contiguous_aligned<4>(inputs[idx++], stream(), encoder));
      tail_mask_opt.emplace(
          cu::ensure_row_contiguous_aligned<4>(inputs[idx++], stream(), encoder));
      extra_index_keys_ptr =
          reinterpret_cast<CUdeviceptr>(gpu_ptr<void>(*extra_index_keys_opt));
      extra_kv_slots_ptr =
          reinterpret_cast<CUdeviceptr>(gpu_ptr<void>(*extra_kv_slots_opt));
      row_extra_ids_ptr =
          reinterpret_cast<CUdeviceptr>(gpu_ptr<void>(*row_extra_ids_opt));
      row_extra_cnt_ptr =
          reinterpret_cast<CUdeviceptr>(gpu_ptr<void>(*row_extra_cnt_opt));
      tail_mask_ptr =
          reinterpret_cast<CUdeviceptr>(gpu_ptr<void>(*tail_mask_opt));
      num_extra = extra_index_keys_opt->shape(0);
    }

    const int Hq = q.shape(1);
    const int T_tot = q.shape(2);
    const int num_pool_blocks = k_pool.shape(0);
    const int Hkv = k_pool.shape(1);
    const int gqa = Hq / Hkv;
    const int max_nb = max_pages_ * 8 + (has_tree_extra_ ? 4 : 0);
    const int score_stride = std::max(8, (max_nb + 7) & ~7);

    const int est_tiles = all_dense_
        ? (max_pages_ + (mask_mode_ == 1 ? 1 : 0))
        : ((top_k_blocks_ + 7) / 8 + 1);
    const int base_ctas = std::max(1, T_tot * Hkv);
    int num_splits = 96 / base_ctas;
    const int max_useful_splits = std::max(1, est_tiles / 2);
    num_splits = std::max(1, std::min(32, std::min(num_splits, max_useful_splits)));

    int topk_splits = 1;
    if (!all_dense_ && max_nb > 4096 && max_nb > top_k_blocks_) {
      const int min_per_split = std::max(1024, top_k_blocks_ * 2);
      const int max_s_by_nb = max_nb / min_per_split;
      const int target_s = (192 + T_tot - 1) / T_tot;
      topk_splits = std::max(1, std::min(16, std::min(target_s, max_s_by_nb)));
    }
    const int cand_row_stride =
        (topk_splits > 1) ? ((topk_splits * top_k_blocks_ + 3) & ~3) : 0;

    const size_t need_scores_dec = all_dense_
        ? 0
        : (static_cast<size_t>(T_tot) * static_cast<size_t>(score_stride));
    const size_t need_topk_cand = (topk_splits > 1)
        ? (static_cast<size_t>(T_tot) * static_cast<size_t>(cand_row_stride))
        : 0;
    const size_t need_part = (num_splits > 1)
        ? (static_cast<size_t>(Hkv) * static_cast<size_t>(num_splits) *
           static_cast<size_t>(T_tot) * static_cast<size_t>(gqa))
        : 0;
    const int need_q = (all_dense_ || export_blocks_) ? 0 : T_tot;

    out.set_data(cu::malloc_async(out.nbytes(), encoder));
    if (export_blocks_) {
      outputs[1].set_data(cu::malloc_async(outputs[1].nbytes(), encoder));
      outputs[2].set_data(cu::malloc_async(outputs[2].nbytes(), encoder));
      outputs[3].set_data(cu::malloc_async(outputs[3].nbytes(), encoder));
    }

    auto& ws = get_qsa_paged_workspace(
        encoder.device().cuda_device(), stream().index);
    uint64_t my_gen = 0;
    std::optional<array> block_ids_ref;
    std::optional<array> num_selected_ref;
    std::optional<array> row_is_dense_ref;
    std::optional<array> scores_dec_ref;
    std::optional<array> topk_cand_scores_ref;
    std::optional<array> topk_cand_ids_ref;
    std::optional<array> partial_o_ref;
    std::optional<array> partial_m_ref;
    std::optional<array> partial_l_ref;
    const bool use_ws =
        (need_q > 0 || need_scores_dec > 0 || need_topk_cand > 0 || need_part > 0);
    if (use_ws) {
      bool schedule_release = false;
      {
        std::lock_guard<std::mutex> lk(ws.mu);
        ws.ensure_locked(
            need_q, need_scores_dec, need_topk_cand, need_part, 0, 0, 0, 0,
            encoder);
        my_gen = ++ws.use_gen;
        if (need_q > 0) {
          block_ids_ref = ws.block_ids;
          num_selected_ref = ws.num_selected;
          row_is_dense_ref = ws.row_is_dense;
        }
        if (need_scores_dec > 0) scores_dec_ref = ws.scores_dec;
        if (need_topk_cand > 0) {
          topk_cand_scores_ref = ws.topk_cand_scores;
          topk_cand_ids_ref = ws.topk_cand_ids;
        }
        if (need_part > 0) {
          partial_o_ref = ws.partial_o;
          partial_m_ref = ws.partial_m;
          partial_l_ref = ws.partial_l;
        }
        schedule_release = ws.needs_idle_release_locked();
      }
      if (schedule_release) {
        encoder.add_completed_handler([&ws, my_gen]() {
          std::lock_guard<std::mutex> lk(ws.mu);
          if (ws.use_gen == my_gen) {
            ws.release_idle_locked();
          }
        });
      }
      if (block_ids_ref) {
        encoder.add_temporary(*block_ids_ref);
        encoder.add_temporary(*num_selected_ref);
        encoder.add_temporary(*row_is_dense_ref);
      }
      if (scores_dec_ref) encoder.add_temporary(*scores_dec_ref);
      if (topk_cand_scores_ref) {
        encoder.add_temporary(*topk_cand_scores_ref);
        encoder.add_temporary(*topk_cand_ids_ref);
      }
      if (partial_o_ref) {
        encoder.add_temporary(*partial_o_ref);
        encoder.add_temporary(*partial_m_ref);
        encoder.add_temporary(*partial_l_ref);
      }
    }

    auto mark_ws_outputs = [&]() {
      if (block_ids_ref) {
        encoder.set_output_array(*block_ids_ref);
        encoder.set_output_array(*num_selected_ref);
        encoder.set_output_array(*row_is_dense_ref);
      }
      if (scores_dec_ref) encoder.set_output_array(*scores_dec_ref);
      if (topk_cand_scores_ref) {
        encoder.set_output_array(*topk_cand_scores_ref);
        encoder.set_output_array(*topk_cand_ids_ref);
      }
      if (partial_o_ref) {
        encoder.set_output_array(*partial_o_ref);
        encoder.set_output_array(*partial_m_ref);
        encoder.set_output_array(*partial_l_ref);
      }
    };

    CUdeviceptr block_ids_ptr = 0;
    CUdeviceptr num_sel_ptr = 0;
    CUdeviceptr row_dense_ptr = 0;
    if (!all_dense_) {
      const array& scores = *scores_dec_ref;
      const array& block_ids = export_blocks_ ? outputs[1] : *block_ids_ref;
      const array& num_selected = export_blocks_ ? outputs[2] : *num_selected_ref;
      const array& row_is_dense = export_blocks_ ? outputs[3] : *row_is_dense_ref;
      block_ids_ptr = reinterpret_cast<CUdeviceptr>(gpu_ptr<void>(block_ids));
      num_sel_ptr = reinterpret_cast<CUdeviceptr>(gpu_ptr<void>(num_selected));
      row_dense_ptr = reinterpret_cast<CUdeviceptr>(gpu_ptr<void>(row_is_dense));

      encoder.set_input_array(*iq_opt);
      if (iw_opt) encoder.set_input_array(*iw_opt);
      encoder.set_input_array(*index_pool_opt);
      encoder.set_input_array(bt);
      encoder.set_input_array(row_to_lane);
      encoder.set_input_array(lane_nb);
      if (has_tree_extra_) {
        encoder.set_input_array(*extra_index_keys_opt);
        encoder.set_input_array(*row_extra_ids_opt);
        encoder.set_input_array(*row_extra_cnt_opt);
      }
      encoder.set_output_array(scores);

      auto k_score = cu::jit_kernel(
          encoder.device(), qwen4_qsa_paged_source,
          idx_fp8_ ? "qwen4_qsa_paged_batch_index_score_cuda<true>"
                   : "qwen4_qsa_paged_batch_index_score_cuda<false>");
      cu::KernelArgs sargs;
      sargs.append(*iq_opt);
      sargs.append<CUdeviceptr>(iw_ptr);
      sargs.append(*index_pool_opt);
      sargs.append(bt);
      sargs.append(row_to_lane);
      sargs.append(lane_nb);
      sargs.append<CUdeviceptr>(extra_index_keys_ptr);
      sargs.append<CUdeviceptr>(row_extra_ids_ptr);
      sargs.append<CUdeviceptr>(row_extra_cnt_ptr);
      sargs.append(scores);
      sargs.append<int32_t>(T_tot);
      sargs.append<int32_t>(max_pages_);
      sargs.append<int32_t>(num_pool_blocks);
      sargs.append<int32_t>(num_extra);
      sargs.append<int32_t>(score_stride);
      sargs.append<int32_t>(top_k_blocks_);
      sargs.append<int32_t>(iq_is_qhd_ ? 1 : 0);
      sargs.append<int32_t>(iw_is_f32);
      encoder.add_kernel_node_raw(
          k_score, dim3((max_nb + 31) / 32, num_lanes_, 1), dim3(256, 1, 1),
          {}, 0, sargs.args());

      if (topk_splits > 1) {
        const array& cand_scores = *topk_cand_scores_ref;
        const array& cand_ids = *topk_cand_ids_ref;

        encoder.set_input_array(scores);
        encoder.set_input_array(row_to_lane);
        encoder.set_input_array(query_ends);
        encoder.set_input_array(lane_nb);
        if (has_tree_extra_) {
          encoder.set_input_array(*row_extra_cnt_opt);
        }
        if (lane_tree_base_pos_opt) {
          encoder.set_input_array(*lane_tree_base_pos_opt);
        }
        encoder.set_output_array(cand_scores);
        encoder.set_output_array(cand_ids);
        auto k_topk1 = cu::jit_kernel(
            encoder.device(), qwen4_qsa_paged_source,
            "qwen4_qsa_paged_batch_topk_split_stage1_cuda");
        cu::KernelArgs t1args;
        t1args.append(scores);
        t1args.append(row_to_lane);
        t1args.append(query_ends);
        t1args.append(lane_nb);
        t1args.append<CUdeviceptr>(row_extra_cnt_ptr);
        t1args.append<CUdeviceptr>(lane_tree_base_pos_ptr);
        t1args.append(cand_scores);
        t1args.append(cand_ids);
        t1args.append<int32_t>(num_lanes_);
        t1args.append<int32_t>(max_pages_);
        t1args.append<int32_t>(score_stride);
        t1args.append<int32_t>(cand_row_stride);
        t1args.append<int32_t>(top_k_blocks_);
        t1args.append<int32_t>(topk_splits);
        t1args.append<int32_t>(mask_mode_);
        encoder.add_kernel_node_raw(
            k_topk1, dim3(static_cast<uint32_t>(topk_splits), static_cast<uint32_t>(T_tot), 1),
            dim3(256, 1, 1), {}, 0, t1args.args());

        encoder.set_input_array(scores);
        encoder.set_input_array(cand_scores);
        encoder.set_input_array(cand_ids);
        encoder.set_input_array(row_to_lane);
        encoder.set_input_array(query_ends);
        encoder.set_input_array(lane_nb);
        if (has_tree_extra_) {
          encoder.set_input_array(*row_extra_cnt_opt);
        }
        if (lane_tree_base_pos_opt) {
          encoder.set_input_array(*lane_tree_base_pos_opt);
        }
        encoder.set_output_array(block_ids);
        encoder.set_output_array(num_selected);
        encoder.set_output_array(row_is_dense);
        auto k_topk2 = cu::jit_kernel(
            encoder.device(), qwen4_qsa_paged_source,
            "qwen4_qsa_paged_batch_topk_split_stage2_cuda");
        cu::KernelArgs t2args;
        t2args.append(scores);
        t2args.append(cand_scores);
        t2args.append(cand_ids);
        t2args.append(row_to_lane);
        t2args.append(query_ends);
        t2args.append(lane_nb);
        t2args.append<CUdeviceptr>(row_extra_cnt_ptr);
        t2args.append<CUdeviceptr>(lane_tree_base_pos_ptr);
        t2args.append(block_ids);
        t2args.append(num_selected);
        t2args.append(row_is_dense);
        t2args.append<int32_t>(num_lanes_);
        t2args.append<int32_t>(max_pages_);
        t2args.append<int32_t>(score_stride);
        t2args.append<int32_t>(cand_row_stride);
        t2args.append<int32_t>(top_k_blocks_);
        t2args.append<int32_t>(topk_splits);
        t2args.append<int32_t>(mask_mode_);
        encoder.add_kernel_node_raw(
            k_topk2, dim3(static_cast<uint32_t>(T_tot), 1, 1),
            dim3(256, 1, 1), {}, 0, t2args.args());
      } else {
        encoder.set_input_array(scores);
        encoder.set_input_array(row_to_lane);
        encoder.set_input_array(query_ends);
        encoder.set_input_array(lane_nb);
        if (has_tree_extra_) {
          encoder.set_input_array(*row_extra_cnt_opt);
        }
        if (lane_tree_base_pos_opt) {
          encoder.set_input_array(*lane_tree_base_pos_opt);
        }
        encoder.set_output_array(block_ids);
        encoder.set_output_array(num_selected);
        encoder.set_output_array(row_is_dense);
        auto k_topk = cu::jit_kernel(
            encoder.device(), qwen4_qsa_paged_source,
            "qwen4_qsa_paged_batch_topk_cuda");
        cu::KernelArgs targs;
        targs.append(scores);
        targs.append(row_to_lane);
        targs.append(query_ends);
        targs.append(lane_nb);
        targs.append<CUdeviceptr>(row_extra_cnt_ptr);
        targs.append<CUdeviceptr>(lane_tree_base_pos_ptr);
        targs.append(block_ids);
        targs.append(num_selected);
        targs.append(row_is_dense);
        targs.append<int32_t>(num_lanes_);
        targs.append<int32_t>(max_pages_);
        targs.append<int32_t>(score_stride);
        targs.append<int32_t>(top_k_blocks_);
        targs.append<int32_t>(mask_mode_);
        encoder.add_kernel_node_raw(
            k_topk, dim3(T_tot, 1, 1), dim3(256, 1, 1), {}, 0, targs.args());
      }
    } else if (export_blocks_) {
      encoder.set_output_array(outputs[1]);
      encoder.set_output_array(outputs[2]);
      encoder.set_output_array(outputs[3]);
      auto k_fill = cu::jit_kernel(
          encoder.device(), qwen4_qsa_paged_source,
          "qwen4_qsa_fill_dense_blocks_cuda");
      const int cols = outputs[1].shape(1);
      const int total_elems = std::max(T_tot, T_tot * cols);
      const uint32_t grid_x =
          static_cast<uint32_t>(std::max(1, (total_elems + 255) / 256));
      cu::KernelArgs fargs;
      fargs.append(outputs[1]);
      fargs.append(outputs[2]);
      fargs.append(outputs[3]);
      fargs.append<int32_t>(T_tot);
      fargs.append<int32_t>(cols);
      encoder.add_kernel_node_raw(
          k_fill, dim3(grid_x, 1, 1), dim3(256, 1, 1), {}, 0, fargs.args());
    }

    const float scale_log2 = scale_ * kLog2E;
    static constexpr const char* kSdpaEntries[2][2][2][2] = {
        {{{"qwen4_qsa_paged_batch_sdpa_cuda<false, 0, false, false>",
           "qwen4_qsa_paged_batch_sdpa_cuda<false, 0, false, true>"},
          {"qwen4_qsa_paged_batch_sdpa_cuda<false, 0, true, false>",
           "qwen4_qsa_paged_batch_sdpa_cuda<false, 0, true, true>"}},
         {{"qwen4_qsa_paged_batch_sdpa_cuda<false, 1, false, false>",
           "qwen4_qsa_paged_batch_sdpa_cuda<false, 1, false, true>"},
          {"qwen4_qsa_paged_batch_sdpa_cuda<false, 1, true, false>",
           "qwen4_qsa_paged_batch_sdpa_cuda<false, 1, true, true>"}}},
        {{{"qwen4_qsa_paged_batch_sdpa_cuda<true, 0, false, false>",
           "qwen4_qsa_paged_batch_sdpa_cuda<true, 0, false, true>"},
          {"qwen4_qsa_paged_batch_sdpa_cuda<true, 0, true, false>",
           "qwen4_qsa_paged_batch_sdpa_cuda<true, 0, true, true>"}},
         {{"qwen4_qsa_paged_batch_sdpa_cuda<true, 1, false, false>",
           "qwen4_qsa_paged_batch_sdpa_cuda<true, 1, false, true>"},
          {"qwen4_qsa_paged_batch_sdpa_cuda<true, 1, true, false>",
           "qwen4_qsa_paged_batch_sdpa_cuda<true, 1, true, true>"}}},
    };
    const bool split_k = (num_splits > 1);
    auto k_sdpa = cu::jit_kernel(
        encoder.device(), qwen4_qsa_paged_source,
        kSdpaEntries[split_k ? 1 : 0][mask_mode_ == 1 ? 1 : 0]
                    [all_dense_ ? 1 : 0][is_nvfp4_ ? 1 : 0]);

    encoder.set_input_array(q);
    encoder.set_input_array(k_pool);
    encoder.set_input_array(v_pool);
    if (is_nvfp4_) {
      encoder.set_input_array(*ks_opt);
      encoder.set_input_array(*vs_opt);
    }
    encoder.set_input_array(bt);
    encoder.set_input_array(row_to_lane);
    encoder.set_input_array(query_ends);
    encoder.set_input_array(lane_nb);
    if (!all_dense_) {
      if (export_blocks_) {
        // Register exported buffers as outputs of k_sdpa as well so
        // CommandEncoder::node_map_ tracks k_sdpa (preventing WAR races if a
        // downstream op donates outputs[1..3] in-place inside a CUDA graph).
        encoder.set_output_array(outputs[1]);
        encoder.set_output_array(outputs[2]);
        encoder.set_output_array(outputs[3]);
      } else {
        encoder.set_input_array(*block_ids_ref);
        encoder.set_input_array(*num_selected_ref);
        encoder.set_input_array(*row_is_dense_ref);
      }
    }
    if (tree_mask_opt) {
      encoder.set_input_array(*tree_mask_opt);
      encoder.set_input_array(*lane_tree_base_pos_opt);
      encoder.set_input_array(*lane_tree_len_opt);
    }
    if (has_tree_extra_) {
      encoder.set_input_array(*extra_kv_slots_opt);
      encoder.set_input_array(*row_extra_ids_opt);
      encoder.set_input_array(*row_extra_cnt_opt);
      encoder.set_input_array(*tail_mask_opt);
    }
    if (split_k) {
      encoder.set_output_array(*partial_o_ref);
      encoder.set_output_array(*partial_m_ref);
      encoder.set_output_array(*partial_l_ref);
    } else {
      encoder.set_output_array(out);
      mark_ws_outputs();
    }

    cu::KernelArgs args;
    args.append(q);
    args.append(k_pool);
    args.append(v_pool);
    args.append<CUdeviceptr>(ks_ptr);
    args.append<CUdeviceptr>(vs_ptr);
    args.append(bt);
    args.append(row_to_lane);
    args.append(query_ends);
    args.append(lane_nb);
    args.append<CUdeviceptr>(block_ids_ptr);
    args.append<CUdeviceptr>(num_sel_ptr);
    args.append<CUdeviceptr>(row_dense_ptr);
    args.append<CUdeviceptr>(tree_mask_ptr);
    args.append<CUdeviceptr>(lane_tree_base_pos_ptr);
    args.append<CUdeviceptr>(lane_tree_len_ptr);
    args.append<CUdeviceptr>(extra_kv_slots_ptr);
    args.append<CUdeviceptr>(row_extra_ids_ptr);
    args.append<CUdeviceptr>(row_extra_cnt_ptr);
    args.append<CUdeviceptr>(tail_mask_ptr);
    if (split_k) {
      args.append(*partial_o_ref);
      args.append(*partial_m_ref);
      args.append(*partial_l_ref);
    } else {
      args.append(out);
      args.append<CUdeviceptr>(0);
      args.append<CUdeviceptr>(0);
    }
    args.append<int32_t>(Hkv);
    args.append<int32_t>(gqa);
    args.append<int32_t>(T_tot);
    args.append<int32_t>(num_lanes_);
    args.append<int32_t>(max_pages_);
    args.append<int32_t>(num_pool_blocks);
    args.append<int32_t>(num_extra);
    args.append<int32_t>(top_k_blocks_);
    args.append<float>(scale_log2);
    args.append<int32_t>(num_splits);
    encoder.add_kernel_node_raw(
        k_sdpa, dim3(num_splits, T_tot, Hkv), dim3(32, 4, 1), {}, 0,
        args.args());

    if (split_k) {
      encoder.set_input_array(*partial_o_ref);
      encoder.set_input_array(*partial_m_ref);
      encoder.set_input_array(*partial_l_ref);
      encoder.set_output_array(out);
      mark_ws_outputs();

      auto k_red = cu::jit_kernel(
          encoder.device(), qwen4_qsa_paged_source,
          "qwen4_qsa_paged_batch_reduce_cuda");
      cu::KernelArgs rargs;
      rargs.append(*partial_o_ref);
      rargs.append(*partial_m_ref);
      rargs.append(*partial_l_ref);
      rargs.append(out);
      rargs.append<int32_t>(Hkv);
      rargs.append<int32_t>(gqa);
      rargs.append<int32_t>(T_tot);
      rargs.append<int32_t>(num_splits);
      encoder.add_kernel_node_raw(
          k_red, dim3(T_tot * gqa, Hkv, 1), dim3(32, 1, 1), {}, 0,
          rargs.args());
    }
  }

  DEFINE_NAME(Qwen4PagedQsaAttentionBatchCuda)

  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    if (!export_blocks_) {
      return {inputs[0].shape()};
    }
    const int T_tot = inputs[0].shape(2);
    return {
        inputs[0].shape(),
        Shape{T_tot, top_k_blocks_},
        Shape{T_tot},
        Shape{T_tot},
    };
  }

  bool is_equivalent(const Primitive& other) const override {
    const auto* rhs =
        dynamic_cast<const Qwen4PagedQsaAttentionBatchCuda*>(&other);
    return rhs && num_lanes_ == rhs->num_lanes_ &&
        max_pages_ == rhs->max_pages_ && mask_mode_ == rhs->mask_mode_ &&
        scale_ == rhs->scale_ &&
        top_k_blocks_ == rhs->top_k_blocks_ && all_dense_ == rhs->all_dense_ &&
        has_iw_ == rhs->has_iw_ && iq_is_qhd_ == rhs->iq_is_qhd_ &&
        has_tree_extra_ == rhs->has_tree_extra_ &&
        is_nvfp4_ == rhs->is_nvfp4_ && idx_fp8_ == rhs->idx_fp8_ &&
        export_blocks_ == rhs->export_blocks_;
  }

  std::vector<array> vjp(
      const std::vector<array>&,
      const std::vector<array>&,
      const std::vector<int>&,
      const std::vector<array>&) override {
    throw std::runtime_error(
        "Qwen4PagedQsaAttentionBatchCuda is inference-only");
  }

 private:
  int num_lanes_;
  int max_pages_;
  int mask_mode_;
  float scale_;
  int top_k_blocks_;
  bool all_dense_;
  bool has_iw_;
  bool iq_is_qhd_;
  bool has_tree_extra_;
  bool is_nvfp4_;
  bool idx_fp8_;
  bool export_blocks_;
};

// ============================================================================
// 4. Paged Gather (`mlx_qwen4_gather_pages_cuda`)
// ============================================================================
class Qwen4GatherPagesCuda final : public Primitive {
 public:
  Qwen4GatherPagesCuda(
      Stream stream, int heads, int dim, int block_size, int cache_mode)
      : Primitive(stream),
        heads_(heads),
        dim_(dim),
        block_size_(block_size),
        cache_mode_(cache_mode) {}

  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error("Qwen4GatherPagesCuda requires CUDA");
  }

  void eval_gpu(
      const std::vector<array>& inputs,
      std::vector<array>& outputs) override {
    auto& encoder = cu::get_command_encoder(stream());
    array k_pool = ensure_pool_aligned16(inputs[0], stream(), encoder);
    array v_pool = ensure_pool_aligned16(inputs[1], stream(), encoder);
    array slots =
        cu::ensure_row_contiguous_aligned<4>(inputs[2], stream(), encoder);
    const bool has_scales = (cache_mode_ != 0);
    std::optional<array> ks_opt, vs_opt;
    CUdeviceptr ks_ptr = 0, vs_ptr = 0;
    if (has_scales) {
      ks_opt.emplace(
          cu::ensure_row_contiguous_aligned<4>(inputs[3], stream(), encoder));
      vs_opt.emplace(
          cu::ensure_row_contiguous_aligned<4>(inputs[4], stream(), encoder));
      ks_ptr = reinterpret_cast<CUdeviceptr>(gpu_ptr<void>(*ks_opt));
      vs_ptr = reinterpret_cast<CUdeviceptr>(gpu_ptr<void>(*vs_opt));
    }

    mlx_node::inkling2_cuda::record_kv_pool_read(
        encoder, k_pool, v_pool,
        has_scales ? &(*ks_opt) : nullptr,
        has_scales ? &(*vs_opt) : nullptr);

    outputs[0].set_data(cu::malloc_async(outputs[0].nbytes(), encoder));
    outputs[1].set_data(cu::malloc_async(outputs[1].nbytes(), encoder));

    const int N = static_cast<int>(slots.shape(0));
    if (N == 0) {
      return;
    }

    encoder.set_input_array(k_pool);
    encoder.set_input_array(v_pool);
    encoder.set_input_array(slots);
    if (has_scales) {
      encoder.set_input_array(*ks_opt);
      encoder.set_input_array(*vs_opt);
    }
    encoder.set_output_array(outputs[0]);
    encoder.set_output_array(outputs[1]);

    const bool vec8 = (cache_mode_ == 0) && ((dim_ & 7) == 0) &&
        ((reinterpret_cast<uintptr_t>(gpu_ptr<void>(k_pool)) & 15u) == 0) &&
        ((reinterpret_cast<uintptr_t>(gpu_ptr<void>(v_pool)) & 15u) == 0) &&
        ((reinterpret_cast<uintptr_t>(gpu_ptr<void>(outputs[0])) & 15u) == 0) &&
        ((reinterpret_cast<uintptr_t>(gpu_ptr<void>(outputs[1])) & 15u) == 0);
    const char* entry = (cache_mode_ == 2)
        ? "qwen4_gather_pages_cuda<2, false>"
        : (cache_mode_ == 1)
            ? "qwen4_gather_pages_cuda<1, false>"
            : (vec8 ? "qwen4_gather_pages_cuda<0, true>"
                    : "qwen4_gather_pages_cuda<0, false>");
    auto kernel = cu::jit_kernel(
        encoder.device(), qwen4_qsa_paged_source, entry);

    const size_t dim_work = (cache_mode_ == 2)
        ? static_cast<size_t>(dim_ >> 4)
        : static_cast<size_t>(vec8 ? (dim_ >> 3) : dim_);
    const size_t total =
        static_cast<size_t>(heads_) * static_cast<size_t>(N) * dim_work;
    const uint32_t grid_x = static_cast<uint32_t>((total + 255) / 256);

    cu::KernelArgs args;
    args.append(k_pool);
    args.append(v_pool);
    args.append<CUdeviceptr>(ks_ptr);
    args.append<CUdeviceptr>(vs_ptr);
    args.append(slots);
    args.append(outputs[0]);
    args.append(outputs[1]);
    args.append<int32_t>(heads_);
    args.append<int32_t>(N);
    args.append<int32_t>(dim_);
    args.append<int32_t>(block_size_);
    args.append<int32_t>(k_pool.shape(0));
    encoder.add_kernel_node_raw(
        kernel, dim3(grid_x, 1, 1), dim3(256, 1, 1), {}, 0, args.args());
  }

  DEFINE_NAME(Qwen4GatherPagesCuda)

  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    const int N = inputs[2].shape(0);
    return {Shape{1, heads_, N, dim_}, Shape{1, heads_, N, dim_}};
  }

  bool is_equivalent(const Primitive& other) const override {
    const auto* rhs = dynamic_cast<const Qwen4GatherPagesCuda*>(&other);
    return rhs && heads_ == rhs->heads_ && dim_ == rhs->dim_ &&
        block_size_ == rhs->block_size_ && cache_mode_ == rhs->cache_mode_;
  }

  std::vector<array> vjp(
      const std::vector<array>&,
      const std::vector<array>&,
      const std::vector<int>&,
      const std::vector<array>&) override {
    throw std::runtime_error("Qwen4GatherPagesCuda is inference-only");
  }

 private:
  int heads_;
  int dim_;
  int block_size_;
  int cache_mode_;
};

// ============================================================================
// 5. Paged Window Gather (`mlx_qwen4_gather_window_cuda`)
// ============================================================================
class Qwen4GatherWindowCuda final : public Primitive {
 public:
  Qwen4GatherWindowCuda(
      Stream stream, int heads, int dim, int base, int block_size, int cache_mode)
      : Primitive(stream),
        heads_(heads),
        dim_(dim),
        base_(base),
        block_size_(block_size),
        cache_mode_(cache_mode) {}

  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error("Qwen4GatherWindowCuda requires CUDA");
  }

  void eval_gpu(
      const std::vector<array>& inputs,
      std::vector<array>& outputs) override {
    auto& encoder = cu::get_command_encoder(stream());
    array k_pool = ensure_pool_aligned16(inputs[0], stream(), encoder);
    array v_pool = ensure_pool_aligned16(inputs[1], stream(), encoder);
    array table =
        cu::ensure_row_contiguous_aligned<4>(inputs[2], stream(), encoder);
    array tokens =
        cu::ensure_row_contiguous_aligned<4>(inputs[3], stream(), encoder);
    array fresh_k =
        cu::ensure_row_contiguous_aligned<16>(inputs[4], stream(), encoder);
    array fresh_v =
        cu::ensure_row_contiguous_aligned<16>(inputs[5], stream(), encoder);
    const bool has_scales = (cache_mode_ != 0);
    std::optional<array> ks_opt, vs_opt;
    CUdeviceptr ks_ptr = 0, vs_ptr = 0;
    if (has_scales) {
      ks_opt.emplace(
          cu::ensure_row_contiguous_aligned<4>(inputs[6], stream(), encoder));
      vs_opt.emplace(
          cu::ensure_row_contiguous_aligned<4>(inputs[7], stream(), encoder));
      ks_ptr = reinterpret_cast<CUdeviceptr>(gpu_ptr<void>(*ks_opt));
      vs_ptr = reinterpret_cast<CUdeviceptr>(gpu_ptr<void>(*vs_opt));
    }

    mlx_node::inkling2_cuda::record_kv_pool_read(
        encoder, k_pool, v_pool,
        has_scales ? &(*ks_opt) : nullptr,
        has_scales ? &(*vs_opt) : nullptr);

    outputs[0].set_data(cu::malloc_async(outputs[0].nbytes(), encoder));
    outputs[1].set_data(cu::malloc_async(outputs[1].nbytes(), encoder));

    const int N = static_cast<int>(tokens.shape(0));
    if (N == 0) {
      return;
    }

    encoder.set_input_array(k_pool);
    encoder.set_input_array(v_pool);
    encoder.set_input_array(table);
    encoder.set_input_array(tokens);
    encoder.set_input_array(fresh_k);
    encoder.set_input_array(fresh_v);
    if (has_scales) {
      encoder.set_input_array(*ks_opt);
      encoder.set_input_array(*vs_opt);
    }
    encoder.set_output_array(outputs[0]);
    encoder.set_output_array(outputs[1]);

    const bool vec8 = (cache_mode_ == 0) && ((dim_ & 7) == 0) &&
        ((reinterpret_cast<uintptr_t>(gpu_ptr<void>(k_pool)) & 15u) == 0) &&
        ((reinterpret_cast<uintptr_t>(gpu_ptr<void>(v_pool)) & 15u) == 0) &&
        ((reinterpret_cast<uintptr_t>(gpu_ptr<void>(fresh_k)) & 15u) == 0) &&
        ((reinterpret_cast<uintptr_t>(gpu_ptr<void>(fresh_v)) & 15u) == 0) &&
        ((reinterpret_cast<uintptr_t>(gpu_ptr<void>(outputs[0])) & 15u) == 0) &&
        ((reinterpret_cast<uintptr_t>(gpu_ptr<void>(outputs[1])) & 15u) == 0);
    const char* entry = (cache_mode_ == 2)
        ? "qwen4_gather_window_cuda<2, false>"
        : (cache_mode_ == 1)
            ? "qwen4_gather_window_cuda<1, false>"
            : (vec8 ? "qwen4_gather_window_cuda<0, true>"
                    : "qwen4_gather_window_cuda<0, false>");
    auto kernel = cu::jit_kernel(
        encoder.device(), qwen4_qsa_paged_source, entry);

    const size_t dim_work = (cache_mode_ == 2)
        ? static_cast<size_t>(dim_ >> 4)
        : static_cast<size_t>(vec8 ? (dim_ >> 3) : dim_);
    const size_t total =
        static_cast<size_t>(heads_) * static_cast<size_t>(N) * dim_work;
    const uint32_t grid_x = static_cast<uint32_t>((total + 255) / 256);

    cu::KernelArgs args;
    args.append(k_pool);
    args.append(v_pool);
    args.append<CUdeviceptr>(ks_ptr);
    args.append<CUdeviceptr>(vs_ptr);
    args.append(table);
    args.append(tokens);
    args.append(fresh_k);
    args.append(fresh_v);
    args.append(outputs[0]);
    args.append(outputs[1]);
    args.append<int32_t>(heads_);
    args.append<int32_t>(N);
    args.append<int32_t>(fresh_k.shape(2));
    args.append<int32_t>(dim_);
    args.append<int32_t>(base_);
    args.append<int32_t>(block_size_);
    args.append<int32_t>(table.shape(0));
    args.append<int32_t>(k_pool.shape(0));
    encoder.add_kernel_node_raw(
        kernel, dim3(grid_x, 1, 1), dim3(256, 1, 1), {}, 0, args.args());
  }

  DEFINE_NAME(Qwen4GatherWindowCuda)

  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    const int N = inputs[3].shape(0);
    return {Shape{1, heads_, N, dim_}, Shape{1, heads_, N, dim_}};
  }

  bool is_equivalent(const Primitive& other) const override {
    const auto* rhs = dynamic_cast<const Qwen4GatherWindowCuda*>(&other);
    return rhs && heads_ == rhs->heads_ && dim_ == rhs->dim_ &&
        base_ == rhs->base_ && block_size_ == rhs->block_size_ &&
        cache_mode_ == rhs->cache_mode_;
  }

  std::vector<array> vjp(
      const std::vector<array>&,
      const std::vector<array>&,
      const std::vector<int>&,
      const std::vector<array>&) override {
    throw std::runtime_error("Qwen4GatherWindowCuda is inference-only");
  }

 private:
  int heads_;
  int dim_;
  int base_;
  int block_size_;
  int cache_mode_;
};

// ============================================================================
// 6. Paged KV Row Compaction (`mlx_qwen4_paged_kv_compact_rows_cuda`)
// ============================================================================
class Qwen4PagedKvCompactRowsCuda final : public Primitive {
 public:
  Qwen4PagedKvCompactRowsCuda(Stream stream, int keep, bool is_nvfp4)
      : Primitive(stream), keep_(keep), is_nvfp4_(is_nvfp4) {}

  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error("Qwen4PagedKvCompactRowsCuda requires CUDA");
  }

  void eval_gpu(
      const std::vector<array>& inputs,
      std::vector<array>& outputs) override {
    auto& encoder = cu::get_command_encoder(stream());
    const array& k_pool = inputs[0];
    const array& v_pool = inputs[1];
    const array* k_scales = is_nvfp4_ ? &inputs[2] : nullptr;
    const array* v_scales = is_nvfp4_ ? &inputs[3] : nullptr;
    const array& src_raw = is_nvfp4_ ? inputs[4] : inputs[2];
    const array& dst_raw = is_nvfp4_ ? inputs[5] : inputs[3];

    const void* kp_buf = k_pool.buffer().ptr();
    const void* vp_buf = v_pool.buffer().ptr();
    if (kp_buf == vp_buf) {
      throw std::invalid_argument(
          "Qwen4PagedKvCompactRowsCuda: k_pool and v_pool alias");
    }
    if (is_nvfp4_) {
      const void* ks_buf = k_scales->buffer().ptr();
      const void* vs_buf = v_scales->buffer().ptr();
      if (ks_buf == vs_buf || ks_buf == kp_buf || ks_buf == vp_buf ||
          vs_buf == kp_buf || vs_buf == vp_buf) {
        throw std::invalid_argument(
            "Qwen4PagedKvCompactRowsCuda: scale planes alias pool planes");
      }
    }

    mlx_node::inkling2_cuda::commit_if_kv_pool_read(
        encoder, k_pool, v_pool, k_scales, v_scales);

    outputs[0].copy_shared_buffer(k_pool);
    outputs[1].copy_shared_buffer(v_pool);
    if (is_nvfp4_) {
      outputs[2].copy_shared_buffer(*k_scales);
      outputs[3].copy_shared_buffer(*v_scales);
    }
    if (keep_ <= 0) {
      return;
    }

    array src_slots =
        cu::ensure_row_contiguous_aligned<4>(src_raw, stream(), encoder);
    array dst_slots =
        cu::ensure_row_contiguous_aligned<4>(dst_raw, stream(), encoder);

    encoder.set_input_array(src_slots);
    encoder.set_input_array(dst_slots);
    encoder.set_output_array(outputs[0]);
    encoder.set_output_array(outputs[1]);
    if (is_nvfp4_) {
      encoder.set_output_array(outputs[2]);
      encoder.set_output_array(outputs[3]);
    }

    const int num_blocks = k_pool.shape(0);
    const int Hkv = k_pool.shape(1);
    const int block_size = k_pool.shape(2);
    const int64_t pool_capacity =
        static_cast<int64_t>(num_blocks) * static_cast<int64_t>(block_size);

    if (is_nvfp4_) {
      const int S_bytes = k_scales->shape(3);
      auto kernel = cu::jit_kernel(
          encoder.device(), qwen4_qsa_paged_source,
          "qwen4_paged_kv_compact_rows_nvfp4_cuda");
      cu::KernelArgs args;
      args.append(outputs[0]);
      args.append(outputs[1]);
      args.append(outputs[2]);
      args.append(outputs[3]);
      args.append(src_slots);
      args.append(dst_slots);
      args.append<int32_t>(keep_);
      args.append<int32_t>(Hkv);
      args.append<int32_t>(block_size);
      args.append<int32_t>(S_bytes);
      args.append<int64_t>(pool_capacity);
      encoder.add_kernel_node_raw(
          kernel, dim3(2 * Hkv, 1, 1), dim3(32, 1, 1), {}, 0, args.args());
      return;
    }

    const int D = k_pool.shape(3);
    int threads = 256;
    if ((D & 7) == 0 && (D >> 3) <= 256) {
      const int d_u4 = D >> 3;
      threads = std::max(32, ((d_u4 + 31) / 32) * 32);
    }

    auto kernel = cu::jit_kernel(
        encoder.device(), qwen4_qsa_paged_source,
        "qwen4_paged_kv_compact_rows_cuda");
    cu::KernelArgs args;
    args.append(outputs[0]);
    args.append(outputs[1]);
    args.append(src_slots);
    args.append(dst_slots);
    args.append<int32_t>(keep_);
    args.append<int32_t>(Hkv);
    args.append<int32_t>(block_size);
    args.append<int32_t>(D);
    args.append<int64_t>(pool_capacity);
    encoder.add_kernel_node_raw(
        kernel, dim3(2 * Hkv, 1, 1), dim3(threads, 1, 1), {}, 0, args.args());
  }

  DEFINE_NAME(Qwen4PagedKvCompactRowsCuda)

  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    if (is_nvfp4_) {
      return {
          inputs[0].shape(), inputs[1].shape(), inputs[2].shape(),
          inputs[3].shape()};
    }
    return {inputs[0].shape(), inputs[1].shape()};
  }

  bool is_equivalent(const Primitive& other) const override {
    const auto* rhs = dynamic_cast<const Qwen4PagedKvCompactRowsCuda*>(&other);
    return rhs && keep_ == rhs->keep_ && is_nvfp4_ == rhs->is_nvfp4_;
  }

  std::vector<array> vjp(
      const std::vector<array>&,
      const std::vector<array>&,
      const std::vector<int>&,
      const std::vector<array>&) override {
    throw std::runtime_error("Qwen4PagedKvCompactRowsCuda is inference-only");
  }

 private:
  int keep_;
  bool is_nvfp4_;
};

// ============================================================================
// 6B. Batched Paged KV Row Compaction (`mlx_qwen4_paged_kv_compact_rows_batch_cuda`)
// ============================================================================
struct LaneCompactOffsets {
  int32_t off[17];
};
static_assert(sizeof(LaneCompactOffsets) == 68);

class Qwen4PagedKvCompactRowsBatchCuda final : public Primitive {
 public:
  Qwen4PagedKvCompactRowsBatchCuda(
      Stream stream,
      int num_lanes,
      LaneCompactOffsets offsets,
      bool is_nvfp4)
      : Primitive(stream),
        num_lanes_(num_lanes),
        offsets_(offsets),
        is_nvfp4_(is_nvfp4) {}

  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error("Qwen4PagedKvCompactRowsBatchCuda requires CUDA");
  }

  void eval_gpu(
      const std::vector<array>& inputs,
      std::vector<array>& outputs) override {
    auto& encoder = cu::get_command_encoder(stream());
    const array& k_pool = inputs[0];
    const array& v_pool = inputs[1];
    const array* k_scales = is_nvfp4_ ? &inputs[2] : nullptr;
    const array* v_scales = is_nvfp4_ ? &inputs[3] : nullptr;
    const array& src_raw = is_nvfp4_ ? inputs[4] : inputs[2];
    const array& dst_raw = is_nvfp4_ ? inputs[5] : inputs[3];

    const void* kp_buf = k_pool.buffer().ptr();
    const void* vp_buf = v_pool.buffer().ptr();
    if (kp_buf == vp_buf) {
      throw std::invalid_argument(
          "Qwen4PagedKvCompactRowsBatchCuda: k_pool and v_pool alias");
    }
    if (is_nvfp4_) {
      const void* ks_buf = k_scales->buffer().ptr();
      const void* vs_buf = v_scales->buffer().ptr();
      if (ks_buf == vs_buf || ks_buf == kp_buf || ks_buf == vp_buf ||
          vs_buf == kp_buf || vs_buf == vp_buf) {
        throw std::invalid_argument(
            "Qwen4PagedKvCompactRowsBatchCuda: scale planes alias pool planes");
      }
    }

    mlx_node::inkling2_cuda::commit_if_kv_pool_read(
        encoder, k_pool, v_pool, k_scales, v_scales);

    outputs[0].copy_shared_buffer(k_pool);
    outputs[1].copy_shared_buffer(v_pool);
    if (is_nvfp4_) {
      outputs[2].copy_shared_buffer(*k_scales);
      outputs[3].copy_shared_buffer(*v_scales);
    }
    const int total_slots = static_cast<int>(src_raw.shape(0));
    if (num_lanes_ <= 0 || total_slots <= 0) {
      return;
    }

    array src_slots =
        cu::ensure_row_contiguous_aligned<4>(src_raw, stream(), encoder);
    array dst_slots =
        cu::ensure_row_contiguous_aligned<4>(dst_raw, stream(), encoder);

    encoder.set_input_array(src_slots);
    encoder.set_input_array(dst_slots);
    encoder.set_output_array(outputs[0]);
    encoder.set_output_array(outputs[1]);
    if (is_nvfp4_) {
      encoder.set_output_array(outputs[2]);
      encoder.set_output_array(outputs[3]);
    }

    const int num_blocks = k_pool.shape(0);
    const int Hkv = k_pool.shape(1);
    const int block_size = k_pool.shape(2);
    const int64_t pool_capacity =
        static_cast<int64_t>(num_blocks) * static_cast<int64_t>(block_size);

    if (is_nvfp4_) {
      const int S_bytes = k_scales->shape(3);
      auto kernel = cu::jit_kernel(
          encoder.device(), qwen4_qsa_paged_source,
          "qwen4_paged_kv_compact_rows_batch_nvfp4_cuda");
      cu::KernelArgs args;
      args.append(outputs[0]);
      args.append(outputs[1]);
      args.append(outputs[2]);
      args.append(outputs[3]);
      args.append(src_slots);
      args.append(dst_slots);
      args.append_ptr(&offsets_);
      args.append<int32_t>(total_slots);
      args.append<int32_t>(Hkv);
      args.append<int32_t>(block_size);
      args.append<int32_t>(S_bytes);
      args.append<int64_t>(pool_capacity);
      encoder.add_kernel_node_raw(
          kernel, dim3(2 * Hkv, num_lanes_, 1), dim3(32, 1, 1), {}, 0,
          args.args());
      return;
    }

    const int D = k_pool.shape(3);
    int threads = 256;
    if ((D & 7) == 0 && (D >> 3) <= 256) {
      const int d_u4 = D >> 3;
      threads = std::max(32, ((d_u4 + 31) / 32) * 32);
    }

    auto kernel = cu::jit_kernel(
        encoder.device(), qwen4_qsa_paged_source,
        "qwen4_paged_kv_compact_rows_batch_cuda");
    cu::KernelArgs args;
    args.append(outputs[0]);
    args.append(outputs[1]);
    args.append(src_slots);
    args.append(dst_slots);
    args.append_ptr(&offsets_);
    args.append<int32_t>(total_slots);
    args.append<int32_t>(Hkv);
    args.append<int32_t>(block_size);
    args.append<int32_t>(D);
    args.append<int64_t>(pool_capacity);
    encoder.add_kernel_node_raw(
        kernel, dim3(2 * Hkv, num_lanes_, 1), dim3(threads, 1, 1), {}, 0,
        args.args());
  }

  DEFINE_NAME(Qwen4PagedKvCompactRowsBatchCuda)

  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    if (is_nvfp4_) {
      return {
          inputs[0].shape(), inputs[1].shape(), inputs[2].shape(),
          inputs[3].shape()};
    }
    return {inputs[0].shape(), inputs[1].shape()};
  }

  bool is_equivalent(const Primitive& other) const override {
    const auto* rhs =
        dynamic_cast<const Qwen4PagedKvCompactRowsBatchCuda*>(&other);
    return rhs && num_lanes_ == rhs->num_lanes_ &&
        is_nvfp4_ == rhs->is_nvfp4_ &&
        std::memcmp(offsets_.off, rhs->offsets_.off, sizeof(offsets_.off)) == 0;
  }

  std::vector<array> vjp(
      const std::vector<array>&,
      const std::vector<array>&,
      const std::vector<int>&,
      const std::vector<array>&) override {
    throw std::runtime_error(
        "Qwen4PagedKvCompactRowsBatchCuda is inference-only");
  }

 private:
  int num_lanes_;
  LaneCompactOffsets offsets_;
  bool is_nvfp4_;
};

// ============================================================================
// 6C. Zero-D2H Archive Gather Index Builder (`mlx_qwen4_build_archive_gather_idx_cuda`)
// ============================================================================
class Qwen4BuildArchiveGatherIdxCuda final : public Primitive {
 public:
  Qwen4BuildArchiveGatherIdxCuda(
      Stream stream,
      int row_idx,
      int64_t archive_start,
      int64_t archive_end,
      int64_t archive_cap,
      int window_rows,
      int max_blocks,
      int min_blocks)
      : Primitive(stream),
        row_idx_(row_idx),
        archive_start_(archive_start),
        archive_end_(archive_end),
        archive_cap_(archive_cap),
        window_rows_(window_rows),
        max_blocks_(max_blocks),
        min_blocks_(min_blocks) {}

  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error("Qwen4BuildArchiveGatherIdxCuda requires CUDA");
  }

  void eval_gpu(
      const std::vector<array>& inputs,
      std::vector<array>& outputs) override {
    auto& encoder = cu::get_command_encoder(stream());
    array block_ids =
        cu::ensure_row_contiguous_aligned<4>(inputs[0], stream(), encoder);
    array num_selected =
        cu::ensure_row_contiguous_aligned<4>(inputs[1], stream(), encoder);
    array row_is_dense =
        cu::ensure_row_contiguous_aligned<4>(inputs[2], stream(), encoder);

    array& out = outputs[0];
    out.set_data(cu::malloc_async(out.nbytes(), encoder));

    encoder.set_input_array(block_ids);
    encoder.set_input_array(num_selected);
    encoder.set_input_array(row_is_dense);
    encoder.set_output_array(out);

    const int cols = block_ids.shape(1);
    auto kernel = cu::jit_kernel(
        encoder.device(), qwen4_qsa_paged_source,
        "qwen4_build_archive_gather_idx_cuda");
    cu::KernelArgs args;
    args.append(block_ids);
    args.append(num_selected);
    args.append(row_is_dense);
    args.append(out);
    args.append<int32_t>(cols);
    args.append<int32_t>(row_idx_);
    args.append<int64_t>(archive_start_);
    args.append<int64_t>(archive_end_);
    args.append<int64_t>(archive_cap_);
    args.append<int32_t>(window_rows_);
    args.append<int32_t>(max_blocks_);
    args.append<int32_t>(min_blocks_);
    encoder.add_kernel_node_raw(
        kernel, dim3(1, 1, 1), dim3(512, 1, 1), {}, 0, args.args());
  }

  DEFINE_NAME(Qwen4BuildArchiveGatherIdxCuda)

  std::vector<Shape> output_shapes(const std::vector<array>&) override {
    return {Shape{window_rows_}};
  }

  bool is_equivalent(const Primitive& other) const override {
    const auto* rhs =
        dynamic_cast<const Qwen4BuildArchiveGatherIdxCuda*>(&other);
    return rhs && row_idx_ == rhs->row_idx_ &&
        archive_start_ == rhs->archive_start_ &&
        archive_end_ == rhs->archive_end_ &&
        archive_cap_ == rhs->archive_cap_ &&
        window_rows_ == rhs->window_rows_ &&
        max_blocks_ == rhs->max_blocks_ &&
        min_blocks_ == rhs->min_blocks_;
  }

  std::vector<array> vjp(
      const std::vector<array>&,
      const std::vector<array>&,
      const std::vector<int>&,
      const std::vector<array>&) override {
    throw std::runtime_error(
        "Qwen4BuildArchiveGatherIdxCuda is inference-only");
  }

 private:
  int row_idx_;
  int64_t archive_start_;
  int64_t archive_end_;
  int64_t archive_cap_;
  int window_rows_;
  int max_blocks_;
  int min_blocks_;
};

// Helper: parse iq tensor layout -> sets iq_is_qhd and validates dims against Q.
bool validate_iq_layout(const array& iq, int Q_len, bool& iq_is_qhd) {
  if (iq.dtype() != bfloat16) return false;
  if (iq.ndim() == 4 && iq.shape(0) == 1 && iq.shape(1) == 4 &&
      iq.shape(2) == Q_len && iq.shape(3) == 128) {
    iq_is_qhd = false;
    return true;
  }
  if (iq.ndim() == 3 && iq.shape(0) == 4 && iq.shape(1) == Q_len &&
      iq.shape(2) == 128) {
    iq_is_qhd = false;
    return true;
  }
  if (iq.ndim() == 3 && iq.shape(0) == Q_len && iq.shape(1) == 4 &&
      iq.shape(2) == 128) {
    iq_is_qhd = true;
    return true;
  }
  if (iq.ndim() == 4 && iq.shape(0) == 1 && iq.shape(1) == Q_len &&
      iq.shape(2) == 4 && iq.shape(3) == 128) {
    iq_is_qhd = true;
    return true;
  }
  return false;
}

bool validate_iw_layout(const array& iw, int Q_len) {
  if (iw.dtype() != bfloat16 && iw.dtype() != float32) return false;
  if (iw.ndim() == 2 && iw.shape(0) == Q_len && iw.shape(1) == 4) return true;
  if (iw.ndim() == 3 && iw.shape(0) == 1 && iw.shape(1) == Q_len &&
      iw.shape(2) == 4) {
    return true;
  }
  return false;
}

// Parse standalone SSD-KV iq layout unambiguously even when Q_len == 4:
//   - 4D [1, 4, Q_len, 128] -> iq_is_qhd = false
//   - 4D [1, Q_len, 4, 128] -> iq_is_qhd = true (when Q_len != 4)
//   - 3D [Q_len, 4, 128]    -> iq_is_qhd = true
//   - 3D [4, Q_len, 128]    -> iq_is_qhd = false (when Q_len != 4)
bool parse_ssd_iq_layout(const array& iq, int& Q_len, bool& iq_is_qhd) {
  if (iq.dtype() != bfloat16) return false;
  if (iq.ndim() == 4 && iq.shape(0) == 1 && iq.shape(3) == 128) {
    if (iq.shape(1) == 4 && iq.shape(2) >= 1) {
      Q_len = iq.shape(2);
      iq_is_qhd = false;
      return true;
    }
    if (iq.shape(2) == 4 && iq.shape(1) >= 1) {
      Q_len = iq.shape(1);
      iq_is_qhd = true;
      return true;
    }
    return false;
  }
  if (iq.ndim() == 3 && iq.shape(2) == 128) {
    if (iq.shape(1) == 4 && iq.shape(0) >= 1) {
      Q_len = iq.shape(0);
      iq_is_qhd = true;
      return true;
    }
    if (iq.shape(0) == 4 && iq.shape(1) >= 1) {
      Q_len = iq.shape(1);
      iq_is_qhd = false;
      return true;
    }
    return false;
  }
  return false;
}

// Validate linear SSD-KV index_pool: [num_idx_pages, rpp, 128] or [cap_blocks, 128]
// (uint8 FP8 E4M3 when idx_fp8, bfloat16 otherwise).
bool parse_ssd_index_pool(
    const array& ip, bool& idx_fp8, int& index_cap_blocks) {
  if (ip.dtype() != bfloat16 && ip.dtype() != uint8) return false;
  idx_fp8 = (ip.dtype() == uint8);
  if (ip.ndim() == 3 && ip.shape(0) >= 1 && ip.shape(1) >= 1 &&
      ip.shape(2) == 128) {
    const int64_t cap =
        static_cast<int64_t>(ip.shape(0)) * static_cast<int64_t>(ip.shape(1));
    if (cap > static_cast<int64_t>(std::numeric_limits<int>::max())) {
      return false;
    }
    index_cap_blocks = static_cast<int>(cap);
    return true;
  }
  if (ip.ndim() == 2 && ip.shape(0) >= 1 && ip.shape(1) == 128) {
    index_cap_blocks = ip.shape(0);
    return true;
  }
  return false;
}

bool validate_resident_bits(const array& rb, int& res_words) {
  if ((rb.dtype() != uint32 && rb.dtype() != int32) || rb.ndim() != 1 ||
      rb.shape(0) < 1) {
    return false;
  }
  res_words = rb.shape(0);
  return true;
}

// ============================================================================
// 7. SSD-KV Linear-Index Top-K Selector (`Qwen4SsdKvIndexSelectCuda`)
//    Single-output (`sel_all`) or Dual-output (`sel_res`, `sel_next` with
//    MFlashKV adaptive residency bonus). Reads linear `index_pool[b]` directly!
// ============================================================================
class Qwen4SsdKvIndexSelectCuda final : public Primitive {
 public:
  Qwen4SsdKvIndexSelectCuda(
      Stream stream,
      int base_pos,
      int num_index_blocks,
      int top_k_blocks,
      bool has_iw,
      bool iq_is_qhd,
      bool idx_fp8,
      bool dual,
      float residency_bonus)
      : Primitive(stream),
        base_pos_(base_pos),
        num_index_blocks_(num_index_blocks),
        top_k_blocks_(top_k_blocks),
        has_iw_(has_iw),
        iq_is_qhd_(iq_is_qhd),
        idx_fp8_(idx_fp8),
        dual_(dual),
        residency_bonus_(residency_bonus) {}

  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error("Qwen4SsdKvIndexSelectCuda requires CUDA");
  }

  void eval_gpu(
      const std::vector<array>& inputs,
      std::vector<array>& outputs) override {
    auto& encoder = cu::get_command_encoder(stream());
    array iq = cu::ensure_row_contiguous_aligned<16>(inputs[0], stream(), encoder);
    array index_pool = ensure_pool_aligned16(inputs[1], stream(), encoder);
    mlx_node::inkling2_cuda::record_pool_ptr_read(encoder, index_pool);

    size_t idx = 2;
    std::optional<array> iw_opt;
    CUdeviceptr iw_ptr = 0;
    int iw_is_f32 = 0;
    if (has_iw_) {
      iw_opt.emplace(
          cu::ensure_row_contiguous_aligned<4>(inputs[idx++], stream(), encoder));
      iw_ptr = reinterpret_cast<CUdeviceptr>(gpu_ptr<void>(*iw_opt));
      iw_is_f32 = (iw_opt->dtype() == float32) ? 1 : 0;
    }
    std::optional<array> res_opt;
    CUdeviceptr res_ptr = 0;
    int res_words = 0;
    if (dual_) {
      res_opt.emplace(
          cu::ensure_row_contiguous_aligned<4>(inputs[idx++], stream(), encoder));
      res_ptr = reinterpret_cast<CUdeviceptr>(gpu_ptr<void>(*res_opt));
      res_words = res_opt->shape(0);
    }

    int Q_len = 0;
    bool dummy_qhd = false;
    parse_ssd_iq_layout(iq, Q_len, dummy_qhd);
    bool dummy_fp8 = false;
    int index_cap_blocks = 0;
    parse_ssd_index_pool(index_pool, dummy_fp8, index_cap_blocks);
    const int eff_nb = std::min(num_index_blocks_, index_cap_blocks);
    const int max_total_comp = std::min((base_pos_ + Q_len) >> 2, eff_nb);
    const bool apply_bonus = dual_ && (residency_bonus_ > 0.0f);

    outputs[0].set_data(cu::malloc_async(outputs[0].nbytes(), encoder));
    if (dual_) {
      outputs[1].set_data(cu::malloc_async(outputs[1].nbytes(), encoder));
    }

    // Fast path: every query row has complete <= top_k_blocks -> no scoring needed!
    if (max_total_comp <= top_k_blocks_) {
      if (res_opt) encoder.set_input_array(*res_opt);
      encoder.set_output_array(outputs[0]);
      if (dual_) encoder.set_output_array(outputs[1]);
      auto k_topk = cu::jit_kernel(
          encoder.device(), qwen4_ssd_kv_source,
          dual_ ? "qwen4_ssd_kv_topk_radix_cuda<true, false>"
                : "qwen4_ssd_kv_topk_radix_cuda<false, false>");
      cu::KernelArgs targs;
      targs.append<CUdeviceptr>(0);
      targs.append<CUdeviceptr>(0);
      targs.append<CUdeviceptr>(res_ptr);
      targs.append(outputs[0]);
      targs.append<CUdeviceptr>(
          dual_ ? reinterpret_cast<CUdeviceptr>(gpu_ptr<void>(outputs[1])) : 0);
      targs.append<CUdeviceptr>(0);
      targs.append<CUdeviceptr>(0);
      targs.append<int32_t>(0);
      targs.append<int32_t>(eff_nb);
      targs.append<int32_t>(res_words);
      targs.append<int32_t>(0);
      targs.append<int32_t>(base_pos_);
      targs.append<int32_t>(top_k_blocks_);
      targs.append<int32_t>(top_k_blocks_);
      targs.append<float>(0.0f);
      encoder.add_kernel_node_raw(
          k_topk, dim3(Q_len, 1, 1), dim3(256, 1, 1), {}, 0, targs.args());
      return;
    }

    const bool small_q = (Q_len <= 32);
    const int full_stride = std::max(8, (max_total_comp + 7) & ~7);

    int topk_splits = 1;
    if (small_q && max_total_comp > 4096) {
      const int min_per_split = std::max(1024, top_k_blocks_ * 2);
      const int max_s_by_nb = max_total_comp / min_per_split;
      const int target_s = (192 + Q_len - 1) / Q_len;
      topk_splits = std::max(1, std::min(16, std::min(target_s, max_s_by_nb)));
    }
    const int cand_row_stride =
        (topk_splits > 1) ? ((topk_splits * top_k_blocks_ + 3) & ~3) : 0;

    int q_chunk = Q_len;
    size_t need_scores_dec = 0;
    size_t need_scores_pre = 0;
    if (small_q) {
      need_scores_dec =
          static_cast<size_t>(Q_len) * static_cast<size_t>(full_stride);
    } else {
      constexpr size_t kTargetScratchFloats = 8 * 1024 * 1024;
      q_chunk = static_cast<int>(
          kTargetScratchFloats / static_cast<size_t>(full_stride));
      q_chunk = (q_chunk / 64) * 64;
      if (q_chunk < 64) q_chunk = 64;
      if (q_chunk > Q_len) q_chunk = Q_len;
      need_scores_pre =
          static_cast<size_t>(q_chunk) * static_cast<size_t>(full_stride);
    }
    const size_t cand_planes = dual_ ? 2ull : 1ull;
    const size_t need_topk_cand = (topk_splits > 1)
        ? (cand_planes * static_cast<size_t>(Q_len) *
           static_cast<size_t>(cand_row_stride))
        : 0;
    const bool any_small_chunk =
        (Q_len < 16) || ((Q_len % q_chunk) != 0 && (Q_len % q_chunk) < 16);
    const int need_row_sum = (apply_bonus && any_small_chunk)
        ? std::min(Q_len, 16)
        : 0;
    const int need_row_delta =
        (topk_splits > 1 && apply_bonus && Q_len >= 16) ? Q_len : 0;

    auto& ws = get_qsa_paged_workspace(
        encoder.device().cuda_device(), stream().index);
    uint64_t my_gen = 0;
    bool schedule_release = false;
    std::optional<array> scores_ref;
    std::optional<array> cand_scores_ref;
    std::optional<array> cand_ids_ref;
    std::optional<array> row_delta_ref;
    std::optional<array> row_sum_ref;
    {
      std::lock_guard<std::mutex> lk(ws.mu);
      ws.ensure_locked(
          0, need_scores_dec, need_topk_cand, 0, need_scores_pre, 0, 0, 0,
          encoder);
      if (need_row_delta > 0) {
        ws.ensure_row_delta_locked(need_row_delta, encoder);
        row_delta_ref = ws.row_delta;
      }
      if (need_row_sum > 0) {
        ws.ensure_row_sum_locked(need_row_sum, encoder);
        row_sum_ref = ws.row_sum;
      }
      my_gen = ++ws.use_gen;
      scores_ref = small_q ? ws.scores_dec : ws.scores_pre;
      if (need_topk_cand > 0) {
        cand_scores_ref = ws.topk_cand_scores;
        cand_ids_ref = ws.topk_cand_ids;
      }
      schedule_release = ws.needs_idle_release_locked();
    }
    if (schedule_release) {
      encoder.add_completed_handler([&ws, my_gen]() {
        std::lock_guard<std::mutex> lk(ws.mu);
        if (ws.use_gen == my_gen) {
          ws.release_idle_locked();
        }
      });
    }
    const array& scores = *scores_ref;
    encoder.add_temporary(scores);
    if (cand_scores_ref) {
      encoder.add_temporary(*cand_scores_ref);
      encoder.add_temporary(*cand_ids_ref);
    }
    if (row_delta_ref) encoder.add_temporary(*row_delta_ref);
    if (row_sum_ref) encoder.add_temporary(*row_sum_ref);

    auto mark_ws_outputs = [&]() {
      encoder.set_output_array(scores);
      if (cand_scores_ref) {
        encoder.set_output_array(*cand_scores_ref);
        encoder.set_output_array(*cand_ids_ref);
      }
      if (row_delta_ref) encoder.set_output_array(*row_delta_ref);
      if (row_sum_ref) encoder.set_output_array(*row_sum_ref);
    };

    for (int q0 = 0; q0 < Q_len; q0 += q_chunk) {
      const int q_cnt = std::min(q_chunk, Q_len - q0);
      const int max_comp = std::min((base_pos_ + q0 + q_cnt) >> 2, eff_nb);
      const int s_stride = std::max(8, (max_comp + 7) & ~7);
      const bool use_tc = (q_cnt >= 16);
      const bool accum_sum = (max_comp > top_k_blocks_) && !use_tc && apply_bonus;
      const CUdeviceptr row_sum_ptr = accum_sum
          ? reinterpret_cast<CUdeviceptr>(gpu_ptr<void>(*row_sum_ref))
          : 0;

      if (max_comp > top_k_blocks_) {
        encoder.set_input_array(iq);
        if (iw_opt) encoder.set_input_array(*iw_opt);
        encoder.set_input_array(index_pool);
        if (accum_sum) {
          encoder.set_input_array(*row_sum_ref);
          encoder.set_output_array(*row_sum_ref);
        }
        encoder.set_output_array(scores);

        if (use_tc) {
          auto k_score = cu::jit_kernel(
              encoder.device(), qwen4_ssd_kv_source,
              idx_fp8_ ? "qwen4_ssd_kv_index_score_tc_cuda<true>"
                       : "qwen4_ssd_kv_index_score_tc_cuda<false>");
          cu::KernelArgs sargs;
          sargs.append(iq);
          sargs.append<CUdeviceptr>(iw_ptr);
          sargs.append(index_pool);
          sargs.append(scores);
          sargs.append<int32_t>(Q_len);
          sargs.append<int32_t>(q0);
          sargs.append<int32_t>(q_cnt);
          sargs.append<int32_t>(max_comp);
          sargs.append<int32_t>(index_cap_blocks);
          sargs.append<int32_t>(s_stride);
          sargs.append<int32_t>(iq_is_qhd_ ? 1 : 0);
          sargs.append<int32_t>(iw_is_f32);
          const uint32_t q_tiles = static_cast<uint32_t>((q_cnt + 63) / 64);
          const uint32_t k_tiles = static_cast<uint32_t>((max_comp + 63) / 64);
          if (k_tiles > 65535u) {
            throw std::runtime_error(
                "Qwen4SsdKvIndexSelectCuda: k_tiles exceeds gridDim.y limit");
          }
          encoder.add_kernel_node_raw(
              k_score, dim3(q_tiles, k_tiles, 1), dim3(256, 1, 1), {}, 0,
              sargs.args());
        } else {
          static constexpr const char* kSmallScoreEntries[2][2] = {
              {"qwen4_ssd_kv_index_score_small_cuda<false, false>",
               "qwen4_ssd_kv_index_score_small_cuda<false, true>"},
              {"qwen4_ssd_kv_index_score_small_cuda<true, false>",
               "qwen4_ssd_kv_index_score_small_cuda<true, true>"},
          };
          auto k_score = cu::jit_kernel(
              encoder.device(), qwen4_ssd_kv_source,
              kSmallScoreEntries[idx_fp8_ ? 1 : 0][accum_sum ? 1 : 0]);
          cu::KernelArgs sargs;
          sargs.append(iq);
          sargs.append<CUdeviceptr>(iw_ptr);
          sargs.append(index_pool);
          sargs.append(scores);
          sargs.append<CUdeviceptr>(0);
          sargs.append<CUdeviceptr>(row_sum_ptr);
          sargs.append<int32_t>(Q_len);
          sargs.append<int32_t>(q0);
          sargs.append<int32_t>(q_cnt);
          sargs.append<int32_t>(max_comp);
          sargs.append<int32_t>(index_cap_blocks);
          sargs.append<int32_t>(s_stride);
          sargs.append<int32_t>(base_pos_);
          sargs.append<int32_t>(iq_is_qhd_ ? 1 : 0);
          sargs.append<int32_t>(iw_is_f32);
          const uint32_t k_tiles = static_cast<uint32_t>((max_comp + 31) / 32);
          encoder.add_kernel_node_raw(
              k_score, dim3(k_tiles, 1, 1), dim3(256, 1, 1), {}, 0,
              sargs.args());
        }
      }

      if (topk_splits > 1 && max_comp > top_k_blocks_) {
        const array& cand_scores = *cand_scores_ref;
        const array& cand_ids = *cand_ids_ref;
        CUdeviceptr delta_ptr = 0;
        if (apply_bonus && !accum_sum) {
          delta_ptr = reinterpret_cast<CUdeviceptr>(gpu_ptr<void>(*row_delta_ref));
          encoder.set_input_array(scores);
          encoder.set_output_array(*row_delta_ref);
          auto k_mean = cu::jit_kernel(
              encoder.device(), qwen4_ssd_kv_source,
              "qwen4_ssd_kv_row_mean_delta_cuda");
          cu::KernelArgs margs;
          margs.append(scores);
          margs.append<CUdeviceptr>(0);
          margs.append(*row_delta_ref);
          margs.append<int32_t>(q0);
          margs.append<int32_t>(eff_nb);
          margs.append<int32_t>(s_stride);
          margs.append<int32_t>(base_pos_);
          margs.append<int32_t>(top_k_blocks_);
          margs.append<float>(residency_bonus_);
          encoder.add_kernel_node_raw(
              k_mean, dim3(q_cnt, 1, 1), dim3(256, 1, 1), {}, 0, margs.args());
        }

        if (dual_) {
          static constexpr const char* kDualS1[2][2] = {
              {"qwen4_ssd_kv_topk_split_stage1_dual_cuda<false, false>",
               "qwen4_ssd_kv_topk_split_stage1_dual_cuda<false, false>"},
              {"qwen4_ssd_kv_topk_split_stage1_dual_cuda<true, false>",
               "qwen4_ssd_kv_topk_split_stage1_dual_cuda<true, true>"},
          };
          static constexpr const char* kDualS2[2][2] = {
              {"qwen4_ssd_kv_topk_split_stage2_dual_cuda<false, false>",
               "qwen4_ssd_kv_topk_split_stage2_dual_cuda<false, false>"},
              {"qwen4_ssd_kv_topk_split_stage2_dual_cuda<true, false>",
               "qwen4_ssd_kv_topk_split_stage2_dual_cuda<true, true>"},
          };
          const int b_i = apply_bonus ? 1 : 0;
          const int f_i = accum_sum ? 1 : 0;

          encoder.set_input_array(scores);
          if (res_opt) encoder.set_input_array(*res_opt);
          if (apply_bonus && !accum_sum) encoder.set_input_array(*row_delta_ref);
          if (accum_sum) encoder.set_input_array(*row_sum_ref);
          encoder.set_output_array(cand_scores);
          encoder.set_output_array(cand_ids);
          auto k1 = cu::jit_kernel(
              encoder.device(), qwen4_ssd_kv_source, kDualS1[b_i][f_i]);
          cu::KernelArgs a1;
          a1.append(scores);
          a1.append<CUdeviceptr>(0);
          a1.append<CUdeviceptr>(res_ptr);
          a1.append<CUdeviceptr>(delta_ptr);
          a1.append<CUdeviceptr>(row_sum_ptr);
          a1.append(cand_scores);
          a1.append(cand_ids);
          a1.append<int32_t>(q0);
          a1.append<int32_t>(q_cnt);
          a1.append<int32_t>(eff_nb);
          a1.append<int32_t>(res_words);
          a1.append<int32_t>(s_stride);
          a1.append<int32_t>(cand_row_stride);
          a1.append<int32_t>(base_pos_);
          a1.append<int32_t>(top_k_blocks_);
          a1.append<int32_t>(topk_splits);
          a1.append<float>(residency_bonus_);
          encoder.add_kernel_node_raw(
              k1,
              dim3(static_cast<uint32_t>(2 * topk_splits),
                   static_cast<uint32_t>(q_cnt), 1),
              dim3(256, 1, 1), {}, 0, a1.args());

          encoder.set_input_array(scores);
          encoder.set_input_array(cand_scores);
          encoder.set_input_array(cand_ids);
          if (res_opt) encoder.set_input_array(*res_opt);
          if (apply_bonus && !accum_sum) encoder.set_input_array(*row_delta_ref);
          if (accum_sum) encoder.set_input_array(*row_sum_ref);
          encoder.set_output_array(outputs[0]);
          encoder.set_output_array(outputs[1]);
          mark_ws_outputs();
          auto k2 = cu::jit_kernel(
              encoder.device(), qwen4_ssd_kv_source, kDualS2[b_i][f_i]);
          cu::KernelArgs a2;
          a2.append(scores);
          a2.append(cand_scores);
          a2.append(cand_ids);
          a2.append<CUdeviceptr>(0);
          a2.append<CUdeviceptr>(res_ptr);
          a2.append<CUdeviceptr>(delta_ptr);
          a2.append<CUdeviceptr>(row_sum_ptr);
          a2.append(outputs[0]);
          a2.append(outputs[1]);
          a2.append<CUdeviceptr>(0);
          a2.append<CUdeviceptr>(0);
          a2.append<int32_t>(q0);
          a2.append<int32_t>(q_cnt);
          a2.append<int32_t>(eff_nb);
          a2.append<int32_t>(res_words);
          a2.append<int32_t>(s_stride);
          a2.append<int32_t>(cand_row_stride);
          a2.append<int32_t>(base_pos_);
          a2.append<int32_t>(top_k_blocks_);
          a2.append<int32_t>(top_k_blocks_);
          a2.append<int32_t>(topk_splits);
          a2.append<float>(residency_bonus_);
          encoder.add_kernel_node_raw(
              k2, dim3(2u, static_cast<uint32_t>(q_cnt), 1), dim3(256, 1, 1),
              {}, 0, a2.args());
        } else {
          encoder.set_input_array(scores);
          encoder.set_output_array(cand_scores);
          encoder.set_output_array(cand_ids);
          auto k1 = cu::jit_kernel(
              encoder.device(), qwen4_ssd_kv_source,
              "qwen4_ssd_kv_topk_split_stage1_cuda<false, false>");
          cu::KernelArgs a1;
          a1.append(scores);
          a1.append<CUdeviceptr>(0);
          a1.append<CUdeviceptr>(0);
          a1.append<CUdeviceptr>(0);
          a1.append(cand_scores);
          a1.append(cand_ids);
          a1.append<int32_t>(q0);
          a1.append<int32_t>(eff_nb);
          a1.append<int32_t>(0);
          a1.append<int32_t>(s_stride);
          a1.append<int32_t>(cand_row_stride);
          a1.append<int32_t>(base_pos_);
          a1.append<int32_t>(top_k_blocks_);
          a1.append<int32_t>(topk_splits);
          encoder.add_kernel_node_raw(
              k1,
              dim3(static_cast<uint32_t>(topk_splits),
                   static_cast<uint32_t>(q_cnt), 1),
              dim3(256, 1, 1), {}, 0, a1.args());

          encoder.set_input_array(scores);
          encoder.set_input_array(cand_scores);
          encoder.set_input_array(cand_ids);
          encoder.set_output_array(outputs[0]);
          mark_ws_outputs();
          auto k2 = cu::jit_kernel(
              encoder.device(), qwen4_ssd_kv_source,
              "qwen4_ssd_kv_topk_split_stage2_cuda<false, false>");
          cu::KernelArgs a2;
          a2.append(scores);
          a2.append(cand_scores);
          a2.append(cand_ids);
          a2.append<CUdeviceptr>(0);
          a2.append<CUdeviceptr>(0);
          a2.append<CUdeviceptr>(0);
          a2.append(outputs[0]);
          a2.append<CUdeviceptr>(0);
          a2.append<CUdeviceptr>(0);
          a2.append<int32_t>(q0);
          a2.append<int32_t>(eff_nb);
          a2.append<int32_t>(0);
          a2.append<int32_t>(s_stride);
          a2.append<int32_t>(cand_row_stride);
          a2.append<int32_t>(base_pos_);
          a2.append<int32_t>(top_k_blocks_);
          a2.append<int32_t>(top_k_blocks_);
          a2.append<int32_t>(topk_splits);
          encoder.add_kernel_node_raw(
              k2, dim3(static_cast<uint32_t>(q_cnt), 1, 1), dim3(256, 1, 1),
              {}, 0, a2.args());
        }
      } else if (dual_) {
        const bool bonus_here = apply_bonus && (max_comp > top_k_blocks_);
        encoder.set_input_array(scores);
        if (res_opt) encoder.set_input_array(*res_opt);
        if (accum_sum) encoder.set_input_array(*row_sum_ref);
        encoder.set_output_array(outputs[0]);
        encoder.set_output_array(outputs[1]);
        mark_ws_outputs();
        static constexpr const char* kDualSingle[2][2] = {
            {"qwen4_ssd_kv_topk_radix_dual_cuda<false, false>",
             "qwen4_ssd_kv_topk_radix_dual_cuda<false, false>"},
            {"qwen4_ssd_kv_topk_radix_dual_cuda<true, false>",
             "qwen4_ssd_kv_topk_radix_dual_cuda<true, true>"},
        };
        auto k_topk = cu::jit_kernel(
            encoder.device(), qwen4_ssd_kv_source,
            kDualSingle[bonus_here ? 1 : 0][accum_sum ? 1 : 0]);
        cu::KernelArgs targs;
        targs.append(scores);
        targs.append<CUdeviceptr>(0);
        targs.append<CUdeviceptr>(res_ptr);
        targs.append<CUdeviceptr>(row_sum_ptr);
        targs.append(outputs[0]);
        targs.append(outputs[1]);
        targs.append<CUdeviceptr>(0);
        targs.append<CUdeviceptr>(0);
        targs.append<int32_t>(q0);
        targs.append<int32_t>(eff_nb);
        targs.append<int32_t>(res_words);
        targs.append<int32_t>(s_stride);
        targs.append<int32_t>(base_pos_);
        targs.append<int32_t>(top_k_blocks_);
        targs.append<int32_t>(top_k_blocks_);
        targs.append<float>(residency_bonus_);
        encoder.add_kernel_node_raw(
            k_topk, dim3(2u, static_cast<uint32_t>(q_cnt), 1), dim3(256, 1, 1),
            {}, 0, targs.args());
      } else {
        encoder.set_input_array(scores);
        encoder.set_output_array(outputs[0]);
        mark_ws_outputs();
        auto k_topk = cu::jit_kernel(
            encoder.device(), qwen4_ssd_kv_source,
            "qwen4_ssd_kv_topk_radix_cuda<false, false>");
        cu::KernelArgs targs;
        targs.append(scores);
        targs.append<CUdeviceptr>(0);
        targs.append<CUdeviceptr>(0);
        targs.append(outputs[0]);
        targs.append<CUdeviceptr>(0);
        targs.append<CUdeviceptr>(0);
        targs.append<CUdeviceptr>(0);
        targs.append<int32_t>(q0);
        targs.append<int32_t>(eff_nb);
        targs.append<int32_t>(0);
        targs.append<int32_t>(s_stride);
        targs.append<int32_t>(base_pos_);
        targs.append<int32_t>(top_k_blocks_);
        targs.append<int32_t>(top_k_blocks_);
        targs.append<float>(0.0f);
        encoder.add_kernel_node_raw(
            k_topk, dim3(q_cnt, 1, 1), dim3(256, 1, 1), {}, 0, targs.args());
      }
    }
  }

  DEFINE_NAME(Qwen4SsdKvIndexSelectCuda)

  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    int Q_len = 0;
    bool dummy_qhd = false;
    parse_ssd_iq_layout(inputs[0], Q_len, dummy_qhd);
    if (dual_) {
      return {Shape{Q_len, top_k_blocks_}, Shape{Q_len, top_k_blocks_}};
    }
    return {Shape{Q_len, top_k_blocks_}};
  }

  bool is_equivalent(const Primitive& other) const override {
    const auto* rhs = dynamic_cast<const Qwen4SsdKvIndexSelectCuda*>(&other);
    return rhs && base_pos_ == rhs->base_pos_ &&
        num_index_blocks_ == rhs->num_index_blocks_ &&
        top_k_blocks_ == rhs->top_k_blocks_ && has_iw_ == rhs->has_iw_ &&
        iq_is_qhd_ == rhs->iq_is_qhd_ && idx_fp8_ == rhs->idx_fp8_ &&
        dual_ == rhs->dual_ && residency_bonus_ == rhs->residency_bonus_;
  }

  std::vector<array> vjp(
      const std::vector<array>&,
      const std::vector<array>&,
      const std::vector<int>&,
      const std::vector<array>&) override {
    throw std::runtime_error("Qwen4SsdKvIndexSelectCuda is inference-only");
  }

 private:
  int base_pos_;
  int num_index_blocks_;
  int top_k_blocks_;
  bool has_iw_;
  bool iq_is_qhd_;
  bool idx_fp8_;
  bool dual_;
  float residency_bonus_;
};

// ============================================================================
// 8. 4-Token SSD-KV Prefill (`Qwen4SsdKvPrefillCuda`)
//    Modes:
//      1) Dense (`!sparse_mode_ && !has_preselected_`)
//      2) Sparse inline linear index (`sparse_mode_ && !has_preselected_`)
//      3) Sparse pre-selected block_ids (`has_preselected_`)
// ============================================================================
class Qwen4SsdKvPrefillCuda final : public UnaryPrimitive {
 public:
  Qwen4SsdKvPrefillCuda(
      Stream stream,
      int base_pos,
      int num_index_blocks,
      float scale,
      int top_k_blocks,
      int sel_row_offset,
      bool sparse_mode,
      bool has_preselected,
      bool has_iw,
      bool iq_is_qhd,
      bool is_nvfp4,
      bool idx_fp8,
      bool has_gate)
      : UnaryPrimitive(stream),
        base_pos_(base_pos),
        num_index_blocks_(num_index_blocks),
        scale_(scale),
        top_k_blocks_(top_k_blocks),
        sel_row_offset_(sel_row_offset),
        sparse_mode_(sparse_mode),
        has_preselected_(has_preselected),
        has_iw_(has_iw),
        iq_is_qhd_(iq_is_qhd),
        is_nvfp4_(is_nvfp4),
        idx_fp8_(idx_fp8),
        has_gate_(has_gate) {}

  void eval_cpu(const std::vector<array>&, array&) override {
    throw std::runtime_error("Qwen4SsdKvPrefillCuda requires CUDA");
  }

  void eval_gpu(const std::vector<array>& inputs, array& out) override {
    auto& encoder = cu::get_command_encoder(stream());
    array q = cu::ensure_row_contiguous_aligned<16>(inputs[0], stream(), encoder);
    array k_pool = ensure_pool_aligned16(inputs[1], stream(), encoder);
    array v_pool = ensure_pool_aligned16(inputs[2], stream(), encoder);
    array bt = cu::ensure_row_contiguous_aligned<4>(inputs[3], stream(), encoder);

    size_t idx = 4;
    std::optional<array> ks_opt;
    std::optional<array> vs_opt;
    CUdeviceptr ks_ptr = 0;
    CUdeviceptr vs_ptr = 0;
    if (is_nvfp4_) {
      ks_opt.emplace(
          cu::ensure_row_contiguous_aligned<4>(inputs[idx++], stream(), encoder));
      vs_opt.emplace(
          cu::ensure_row_contiguous_aligned<4>(inputs[idx++], stream(), encoder));
      ks_ptr = reinterpret_cast<CUdeviceptr>(gpu_ptr<void>(*ks_opt));
      vs_ptr = reinterpret_cast<CUdeviceptr>(gpu_ptr<void>(*vs_opt));
    }

    std::optional<array> qg_opt;
    CUdeviceptr qg_ptr = 0;
    int64_t qg_st = 0;
    int64_t qg_sh = 0;
    if (has_gate_) {
      const array& qg_raw = inputs[idx++];
      if (qg_raw.strides(3) == 1 && qg_raw.strides(1) >= 0 &&
          qg_raw.strides(2) >= 0 && (qg_raw.strides(1) & 1) == 0 &&
          (qg_raw.strides(2) & 1) == 0 &&
          (reinterpret_cast<uintptr_t>(gpu_ptr<void>(qg_raw)) & 3u) == 0) {
        qg_opt.emplace(qg_raw);
      } else {
        auto copy = contiguous_copy_gpu(qg_raw, stream());
        encoder.add_temporary(copy);
        qg_opt.emplace(std::move(copy));
      }
      qg_ptr = reinterpret_cast<CUdeviceptr>(gpu_ptr<void>(*qg_opt));
      qg_st = qg_opt->strides(1);
      qg_sh = qg_opt->strides(2);
    }

    mlx_node::inkling2_cuda::record_kv_pool_read(
        encoder, k_pool, v_pool,
        is_nvfp4_ ? &(*ks_opt) : nullptr,
        is_nvfp4_ ? &(*vs_opt) : nullptr);

    const int Hq = q.shape(1);
    const int Q_len = q.shape(2);
    const int num_pool_slots = k_pool.shape(0);
    const int Hkv = k_pool.shape(1);
    const int gqa = Hq / Hkv;
    const int max_4tok_blocks = static_cast<int>(bt.size());
    const float scale_log2 = scale_ * kLog2E;

    out.set_data(cu::malloc_async(out.nbytes(), encoder));

    // Mode 1: Dense 4-token prefill
    if (!sparse_mode_ && !has_preselected_) {
      encoder.set_input_array(q);
      encoder.set_input_array(k_pool);
      encoder.set_input_array(v_pool);
      if (is_nvfp4_) {
        encoder.set_input_array(*ks_opt);
        encoder.set_input_array(*vs_opt);
      }
      if (qg_opt) encoder.set_input_array(*qg_opt);
      encoder.set_input_array(bt);
      encoder.set_output_array(out);

      static constexpr const char* kDenseEntries[2][2] = {
          {"qwen4_paged_dense_prefill_d256_p4_cuda<false, false>",
           "qwen4_paged_dense_prefill_d256_p4_cuda<false, true>"},
          {"qwen4_paged_dense_prefill_d256_p4_cuda<true, false>",
           "qwen4_paged_dense_prefill_d256_p4_cuda<true, true>"},
      };
      auto kernel = cu::jit_kernel(
          encoder.device(), qwen4_ssd_kv_source,
          kDenseEntries[is_nvfp4_ ? 1 : 0][has_gate_ ? 1 : 0]);
      const int num_q_blocks = (Q_len + 63) / 64;
      cu::KernelArgs args;
      args.append(q);
      args.append(k_pool);
      args.append(v_pool);
      args.append<CUdeviceptr>(ks_ptr);
      args.append<CUdeviceptr>(vs_ptr);
      args.append(bt);
      args.append<CUdeviceptr>(qg_ptr);
      args.append(out);
      args.append<int32_t>(Hkv);
      args.append<int32_t>(gqa);
      args.append<int32_t>(Q_len);
      args.append<int32_t>(base_pos_);
      args.append<int32_t>(max_4tok_blocks);
      args.append<int32_t>(num_pool_slots);
      args.append<float>(scale_log2);
      args.append<int64_t>(qg_st);
      args.append<int64_t>(qg_sh);
      encoder.add_kernel_node_raw(
          kernel, dim3(num_q_blocks * gqa, Hkv, 1), dim3(128, 1, 1), {}, 0,
          args.args());
      return;
    }

    // Mode 2 (inline linear index) or Mode 3 (preselected block_ids)
    std::optional<array> presel_opt;
    std::optional<array> iq_opt;
    std::optional<array> index_pool_opt;
    std::optional<array> iw_opt;
    CUdeviceptr iw_ptr = 0;
    int iw_is_f32 = 0;
    int index_cap_blocks = max_4tok_blocks;
    int src_topk = top_k_blocks_;
    if (has_preselected_) {
      presel_opt.emplace(
          cu::ensure_row_contiguous_aligned<4>(inputs[idx++], stream(), encoder));
      src_topk = presel_opt->shape(1);
    } else {
      iq_opt.emplace(
          cu::ensure_row_contiguous_aligned<16>(inputs[idx++], stream(), encoder));
      index_pool_opt.emplace(
          ensure_pool_aligned16(inputs[idx++], stream(), encoder));
      mlx_node::inkling2_cuda::record_pool_ptr_read(encoder, *index_pool_opt);
      bool dummy_fp8 = false;
      parse_ssd_index_pool(*index_pool_opt, dummy_fp8, index_cap_blocks);
      if (has_iw_) {
        iw_opt.emplace(
            cu::ensure_row_contiguous_aligned<4>(inputs[idx++], stream(), encoder));
        iw_ptr = reinterpret_cast<CUdeviceptr>(gpu_ptr<void>(*iw_opt));
        iw_is_f32 = (iw_opt->dtype() == float32) ? 1 : 0;
      }
    }

    const int K_len = base_pos_ + Q_len;
    const int eff_nb = has_preselected_
        ? num_index_blocks_
        : std::min(num_index_blocks_, index_cap_blocks);
    const int blk_stride = has_preselected_ ? src_topk : top_k_blocks_;

    int q_chunk = Q_len;
    size_t need_scores_pre = 0;
    if (!has_preselected_) {
      const int full_stride = (eff_nb + 7) & ~7;
      constexpr size_t kTargetScratchFloats = 8 * 1024 * 1024;
      q_chunk = (full_stride > 0)
          ? static_cast<int>(kTargetScratchFloats / static_cast<size_t>(full_stride))
          : Q_len;
      q_chunk = (q_chunk / 64) * 64;
      if (q_chunk < 64) q_chunk = 64;
      if (q_chunk > Q_len) q_chunk = Q_len;
      need_scores_pre =
          static_cast<size_t>(q_chunk) * static_cast<size_t>(std::max(8, full_stride));
    }

    const bool use_qtiled = (gqa == 12 || gqa == 8);
    const int qt_bq = (gqa == 8) ? 8 : 5;
    const int max_tiles = (gqa == 8) ? 192 : 152;
    const int qt_count = use_qtiled ? ((Q_len + qt_bq - 1) / qt_bq) : 0;
    const size_t need_tile_blks = use_qtiled
        ? (static_cast<size_t>(qt_count) * static_cast<size_t>(max_tiles) * 8ull)
        : 0;
    const size_t need_tile_cmask = use_qtiled
        ? (static_cast<size_t>(qt_count) * static_cast<size_t>(max_tiles) *
           static_cast<size_t>(qt_bq))
        : 0;

    auto& ws = get_qsa_paged_workspace(
        encoder.device().cuda_device(), stream().index);
    uint64_t my_gen = 0;
    bool schedule_release = false;
    std::optional<array> block_ids_ref;
    std::optional<array> num_selected_ref;
    std::optional<array> scores_pre_ref;
    std::optional<array> tile_blks_ref;
    std::optional<array> tile_cmask_ref;
    std::optional<array> tile_counts_ref;
    {
      std::lock_guard<std::mutex> lk(ws.mu);
      ws.ensure_locked(
          Q_len, 0, 0, 0, need_scores_pre, need_tile_blks, need_tile_cmask,
          qt_count, encoder);
      my_gen = ++ws.use_gen;
      block_ids_ref = ws.block_ids;
      num_selected_ref = ws.num_selected;
      if (need_scores_pre > 0) scores_pre_ref = ws.scores_pre;
      if (qt_count > 0) {
        tile_blks_ref = ws.tile_blks;
        tile_cmask_ref = ws.tile_cmask;
        tile_counts_ref = ws.tile_counts;
      }
      schedule_release = ws.needs_idle_release_locked();
    }
    if (schedule_release) {
      encoder.add_completed_handler([&ws, my_gen]() {
        std::lock_guard<std::mutex> lk(ws.mu);
        if (ws.use_gen == my_gen) {
          ws.release_idle_locked();
        }
      });
    }

    const array& block_ids = *block_ids_ref;
    const array& num_selected = *num_selected_ref;
    encoder.add_temporary(block_ids);
    encoder.add_temporary(num_selected);
    if (scores_pre_ref) encoder.add_temporary(*scores_pre_ref);
    if (tile_blks_ref) {
      encoder.add_temporary(*tile_blks_ref);
      encoder.add_temporary(*tile_cmask_ref);
      encoder.add_temporary(*tile_counts_ref);
    }

    if (has_preselected_) {
      encoder.set_input_array(*presel_opt);
      encoder.set_output_array(block_ids);
      encoder.set_output_array(num_selected);
      auto k_cmp = cu::jit_kernel(
          encoder.device(), qwen4_ssd_kv_source,
          "qwen4_ssd_kv_compact_selected_cuda");
      cu::KernelArgs cargs;
      cargs.append(*presel_opt);
      cargs.append(block_ids);
      cargs.append(num_selected);
      cargs.append<CUdeviceptr>(0);
      cargs.append<int32_t>(sel_row_offset_);
      cargs.append<int32_t>(src_topk);
      cargs.append<int32_t>(blk_stride);
      encoder.add_kernel_node_raw(
          k_cmp, dim3(Q_len, 1, 1), dim3(256, 1, 1), {}, 0, cargs.args());
    } else {
      const array& scores = *scores_pre_ref;
      auto k_topk = cu::jit_kernel(
          encoder.device(), qwen4_ssd_kv_source,
          "qwen4_ssd_kv_topk_radix_cuda<false, false>");
      for (int q0 = 0; q0 < Q_len; q0 += q_chunk) {
        const int q_cnt = std::min(q_chunk, Q_len - q0);
        const int max_comp = std::min((base_pos_ + q0 + q_cnt) >> 2, eff_nb);
        const int s_stride = std::max(8, (max_comp + 7) & ~7);

        if (max_comp > top_k_blocks_) {
          encoder.set_input_array(*iq_opt);
          if (iw_opt) encoder.set_input_array(*iw_opt);
          encoder.set_input_array(*index_pool_opt);
          encoder.set_output_array(scores);

          const bool use_tc = (q_cnt >= 16);
          if (use_tc) {
            auto k_score = cu::jit_kernel(
                encoder.device(), qwen4_ssd_kv_source,
                idx_fp8_ ? "qwen4_ssd_kv_index_score_tc_cuda<true>"
                         : "qwen4_ssd_kv_index_score_tc_cuda<false>");
            cu::KernelArgs sargs;
            sargs.append(*iq_opt);
            sargs.append<CUdeviceptr>(iw_ptr);
            sargs.append(*index_pool_opt);
            sargs.append(scores);
            sargs.append<int32_t>(Q_len);
            sargs.append<int32_t>(q0);
            sargs.append<int32_t>(q_cnt);
            sargs.append<int32_t>(max_comp);
            sargs.append<int32_t>(index_cap_blocks);
            sargs.append<int32_t>(s_stride);
            sargs.append<int32_t>(iq_is_qhd_ ? 1 : 0);
            sargs.append<int32_t>(iw_is_f32);
            const uint32_t q_tiles = static_cast<uint32_t>((q_cnt + 63) / 64);
            const uint32_t k_tiles = static_cast<uint32_t>((max_comp + 63) / 64);
            if (k_tiles > 65535u) {
              throw std::runtime_error(
                  "Qwen4SsdKvPrefillCuda: index_score k_tiles exceeds gridDim.y limit");
            }
            encoder.add_kernel_node_raw(
                k_score, dim3(q_tiles, k_tiles, 1), dim3(256, 1, 1), {}, 0,
                sargs.args());
          } else {
            auto k_score = cu::jit_kernel(
                encoder.device(), qwen4_ssd_kv_source,
                idx_fp8_ ? "qwen4_ssd_kv_index_score_small_cuda<true, false>"
                         : "qwen4_ssd_kv_index_score_small_cuda<false, false>");
            cu::KernelArgs sargs;
            sargs.append(*iq_opt);
            sargs.append<CUdeviceptr>(iw_ptr);
            sargs.append(*index_pool_opt);
            sargs.append(scores);
            sargs.append<CUdeviceptr>(0);
            sargs.append<CUdeviceptr>(0);
            sargs.append<int32_t>(Q_len);
            sargs.append<int32_t>(q0);
            sargs.append<int32_t>(q_cnt);
            sargs.append<int32_t>(max_comp);
            sargs.append<int32_t>(index_cap_blocks);
            sargs.append<int32_t>(s_stride);
            sargs.append<int32_t>(base_pos_);
            sargs.append<int32_t>(iq_is_qhd_ ? 1 : 0);
            sargs.append<int32_t>(iw_is_f32);
            const uint32_t k_tiles = static_cast<uint32_t>((max_comp + 31) / 32);
            encoder.add_kernel_node_raw(
                k_score, dim3(k_tiles, 1, 1), dim3(256, 1, 1), {}, 0,
                sargs.args());
          }
        }

        encoder.set_input_array(scores);
        encoder.set_output_array(scores);
        encoder.set_output_array(block_ids);
        encoder.set_output_array(num_selected);
        cu::KernelArgs targs;
        targs.append(scores);
        targs.append<CUdeviceptr>(0);
        targs.append<CUdeviceptr>(0);
        targs.append(block_ids);
        targs.append<CUdeviceptr>(0);
        targs.append(num_selected);
        targs.append<CUdeviceptr>(0);
        targs.append<int32_t>(q0);
        targs.append<int32_t>(eff_nb);
        targs.append<int32_t>(0);
        targs.append<int32_t>(s_stride);
        targs.append<int32_t>(base_pos_);
        targs.append<int32_t>(top_k_blocks_);
        targs.append<int32_t>(blk_stride);
        targs.append<float>(0.0f);
        encoder.add_kernel_node_raw(
            k_topk, dim3(q_cnt, 1, 1), dim3(256, 1, 1), {}, 0, targs.args());
      }
    }

    static constexpr const char* kIndEntries[3][2][2] = {
        {
            {"qwen4_ssd_kv_sdpa_prefill_indep4w_p4_cuda<4, 8, false, false>",
             "qwen4_ssd_kv_sdpa_prefill_indep4w_p4_cuda<4, 8, false, true>"},
            {"qwen4_ssd_kv_sdpa_prefill_indep4w_p4_cuda<4, 8, true, false>",
             "qwen4_ssd_kv_sdpa_prefill_indep4w_p4_cuda<4, 8, true, true>"},
        },
        {
            {"qwen4_ssd_kv_sdpa_prefill_indep4w_p4_cuda<4, 12, false, false>",
             "qwen4_ssd_kv_sdpa_prefill_indep4w_p4_cuda<4, 12, false, true>"},
            {"qwen4_ssd_kv_sdpa_prefill_indep4w_p4_cuda<4, 12, true, false>",
             "qwen4_ssd_kv_sdpa_prefill_indep4w_p4_cuda<4, 12, true, true>"},
        },
        {
            {"qwen4_ssd_kv_sdpa_prefill_indep4w_p4_cuda<3, 16, false, false>",
             "qwen4_ssd_kv_sdpa_prefill_indep4w_p4_cuda<3, 16, false, true>"},
            {"qwen4_ssd_kv_sdpa_prefill_indep4w_p4_cuda<3, 16, true, false>",
             "qwen4_ssd_kv_sdpa_prefill_indep4w_p4_cuda<3, 16, true, true>"},
        },
    };
    const int nv_idx = is_nvfp4_ ? 1 : 0;
    const int gate_idx = has_gate_ ? 1 : 0;

    if (use_qtiled) {
      const array& tile_blks = *tile_blks_ref;
      const array& tile_cmask = *tile_cmask_ref;
      const array& tile_counts = *tile_counts_ref;
      const char* pm_entry = (gqa == 8)
          ? "qwen4_ssd_kv_premerge_bq_cuda<8, 192>"
          : "qwen4_ssd_kv_premerge_bq_cuda<5, 152>";
      static constexpr const char* kQtEntries[2][2][2] = {
          {
              {"qwen4_ssd_kv_sdpa_prefill_qtiled_p4_cuda<12, 5, false, false>",
               "qwen4_ssd_kv_sdpa_prefill_qtiled_p4_cuda<12, 5, false, true>"},
              {"qwen4_ssd_kv_sdpa_prefill_qtiled_p4_cuda<12, 5, true, false>",
               "qwen4_ssd_kv_sdpa_prefill_qtiled_p4_cuda<12, 5, true, true>"},
          },
          {
              {"qwen4_ssd_kv_sdpa_prefill_qtiled_p4_cuda<8, 8, false, false>",
               "qwen4_ssd_kv_sdpa_prefill_qtiled_p4_cuda<8, 8, false, true>"},
              {"qwen4_ssd_kv_sdpa_prefill_qtiled_p4_cuda<8, 8, true, false>",
               "qwen4_ssd_kv_sdpa_prefill_qtiled_p4_cuda<8, 8, true, true>"},
          },
      };
      const char* qt_entry = kQtEntries[gqa == 8 ? 1 : 0][nv_idx][gate_idx];
      const char* ind_entry = kIndEntries[gqa == 8 ? 0 : 1][nv_idx][gate_idx];
      const int qt_br = gqa * qt_bq;
      const int qt_smem_bytes =
          (qt_br * 128 + 2 * 32 * 256) * static_cast<int>(sizeof(uint16_t));

      encoder.set_input_array(block_ids);
      encoder.set_input_array(num_selected);
      encoder.set_output_array(tile_blks);
      encoder.set_output_array(tile_cmask);
      encoder.set_output_array(tile_counts);
      auto k_pm = cu::jit_kernel(
          encoder.device(), qwen4_ssd_kv_source, pm_entry);
      cu::KernelArgs pargs;
      pargs.append(block_ids);
      pargs.append(num_selected);
      pargs.append(tile_blks);
      pargs.append(tile_cmask);
      pargs.append(tile_counts);
      pargs.append<int32_t>(Q_len);
      pargs.append<int32_t>(blk_stride);
      pargs.append<int32_t>(max_tiles);
      encoder.add_kernel_node_raw(
          k_pm, dim3(qt_count, 1, 1), dim3(256, 1, 1), {}, 0, pargs.args());

      encoder.set_input_array(q);
      encoder.set_input_array(k_pool);
      encoder.set_input_array(v_pool);
      if (is_nvfp4_) {
        encoder.set_input_array(*ks_opt);
        encoder.set_input_array(*vs_opt);
      }
      if (qg_opt) encoder.set_input_array(*qg_opt);
      encoder.set_input_array(bt);
      encoder.set_input_array(tile_blks);
      encoder.set_input_array(tile_cmask);
      encoder.set_input_array(tile_counts);
      encoder.set_output_array(out);
      auto k_qt = cu::jit_kernel(
          encoder.device(), qwen4_ssd_kv_source, qt_entry);
      ensure_dynamic_smem(k_qt, qt_smem_bytes);
      cu::KernelArgs qargs;
      qargs.append(q);
      qargs.append(k_pool);
      qargs.append(v_pool);
      qargs.append<CUdeviceptr>(ks_ptr);
      qargs.append<CUdeviceptr>(vs_ptr);
      qargs.append(bt);
      qargs.append(tile_blks);
      qargs.append(tile_cmask);
      qargs.append(tile_counts);
      qargs.append<CUdeviceptr>(qg_ptr);
      qargs.append(out);
      qargs.append<int32_t>(Hkv);
      qargs.append<int32_t>(Q_len);
      qargs.append<int32_t>(K_len);
      qargs.append<int32_t>(base_pos_);
      qargs.append<int32_t>(eff_nb);
      qargs.append<int32_t>(max_tiles);
      qargs.append<int32_t>(max_4tok_blocks);
      qargs.append<int32_t>(num_pool_slots);
      qargs.append<float>(scale_log2);
      qargs.append<int64_t>(qg_st);
      qargs.append<int64_t>(qg_sh);
      encoder.add_kernel_node_raw(
          k_qt, dim3(qt_count, Hkv, 1), dim3(128, 1, 1), {},
          static_cast<uint32_t>(qt_smem_bytes), qargs.args());

      encoder.set_input_array(q);
      encoder.set_input_array(k_pool);
      encoder.set_input_array(v_pool);
      if (is_nvfp4_) {
        encoder.set_input_array(*ks_opt);
        encoder.set_input_array(*vs_opt);
      }
      if (qg_opt) encoder.set_input_array(*qg_opt);
      encoder.set_input_array(bt);
      encoder.set_input_array(block_ids);
      encoder.set_input_array(num_selected);
      encoder.set_input_array(tile_counts);
      encoder.set_output_array(out);
      encoder.set_output_array(block_ids);
      encoder.set_output_array(num_selected);
      if (scores_pre_ref) encoder.set_output_array(*scores_pre_ref);
      encoder.set_output_array(tile_blks);
      encoder.set_output_array(tile_cmask);
      encoder.set_output_array(tile_counts);
      auto k_ind = cu::jit_kernel(
          encoder.device(), qwen4_ssd_kv_source, ind_entry);
      cu::KernelArgs iargs;
      iargs.append(q);
      iargs.append(k_pool);
      iargs.append(v_pool);
      iargs.append<CUdeviceptr>(ks_ptr);
      iargs.append<CUdeviceptr>(vs_ptr);
      iargs.append(bt);
      iargs.append(block_ids);
      iargs.append(num_selected);
      iargs.append(tile_counts);
      iargs.append<CUdeviceptr>(qg_ptr);
      iargs.append(out);
      iargs.append<int32_t>(Hkv);
      iargs.append<int32_t>(gqa);
      iargs.append<int32_t>(Q_len);
      iargs.append<int32_t>(K_len);
      iargs.append<int32_t>(blk_stride);
      iargs.append<int32_t>(base_pos_);
      iargs.append<int32_t>(eff_nb);
      iargs.append<int32_t>(max_4tok_blocks);
      iargs.append<int32_t>(num_pool_slots);
      iargs.append<float>(scale_log2);
      iargs.append<int32_t>(qt_bq);
      iargs.append<int64_t>(qg_st);
      iargs.append<int64_t>(qg_sh);
      encoder.add_kernel_node_raw(
          k_ind, dim3((Q_len + 3) / 4, Hkv, 1), dim3(128, 1, 1), {}, 0,
          iargs.args());
    } else {
      const int bq = (gqa <= 12) ? 4 : 3;
      const int gqa_bucket = (gqa <= 8) ? 0 : (gqa <= 12 ? 1 : 2);
      const char* entry = kIndEntries[gqa_bucket][nv_idx][gate_idx];
      encoder.set_input_array(q);
      encoder.set_input_array(k_pool);
      encoder.set_input_array(v_pool);
      if (is_nvfp4_) {
        encoder.set_input_array(*ks_opt);
        encoder.set_input_array(*vs_opt);
      }
      if (qg_opt) encoder.set_input_array(*qg_opt);
      encoder.set_input_array(bt);
      encoder.set_input_array(block_ids);
      encoder.set_input_array(num_selected);
      encoder.set_output_array(out);
      encoder.set_output_array(block_ids);
      encoder.set_output_array(num_selected);
      if (scores_pre_ref) encoder.set_output_array(*scores_pre_ref);
      auto k_ind = cu::jit_kernel(
          encoder.device(), qwen4_ssd_kv_source, entry);
      cu::KernelArgs iargs;
      iargs.append(q);
      iargs.append(k_pool);
      iargs.append(v_pool);
      iargs.append<CUdeviceptr>(ks_ptr);
      iargs.append<CUdeviceptr>(vs_ptr);
      iargs.append(bt);
      iargs.append(block_ids);
      iargs.append(num_selected);
      iargs.append<CUdeviceptr>(0);
      iargs.append<CUdeviceptr>(qg_ptr);
      iargs.append(out);
      iargs.append<int32_t>(Hkv);
      iargs.append<int32_t>(gqa);
      iargs.append<int32_t>(Q_len);
      iargs.append<int32_t>(K_len);
      iargs.append<int32_t>(blk_stride);
      iargs.append<int32_t>(base_pos_);
      iargs.append<int32_t>(eff_nb);
      iargs.append<int32_t>(max_4tok_blocks);
      iargs.append<int32_t>(num_pool_slots);
      iargs.append<float>(scale_log2);
      iargs.append<int32_t>(1);
      iargs.append<int64_t>(qg_st);
      iargs.append<int64_t>(qg_sh);
      encoder.add_kernel_node_raw(
          k_ind, dim3((Q_len + bq - 1) / bq, Hkv, 1), dim3(bq * 32, 1, 1), {},
          0, iargs.args());
    }
  }

  DEFINE_NAME(Qwen4SsdKvPrefillCuda)

  bool is_equivalent(const Primitive& other) const override {
    const auto* rhs = dynamic_cast<const Qwen4SsdKvPrefillCuda*>(&other);
    return rhs && base_pos_ == rhs->base_pos_ &&
        num_index_blocks_ == rhs->num_index_blocks_ && scale_ == rhs->scale_ &&
        top_k_blocks_ == rhs->top_k_blocks_ &&
        sel_row_offset_ == rhs->sel_row_offset_ &&
        sparse_mode_ == rhs->sparse_mode_ &&
        has_preselected_ == rhs->has_preselected_ &&
        has_iw_ == rhs->has_iw_ && iq_is_qhd_ == rhs->iq_is_qhd_ &&
        is_nvfp4_ == rhs->is_nvfp4_ && idx_fp8_ == rhs->idx_fp8_ &&
        has_gate_ == rhs->has_gate_;
  }

  std::vector<array> vjp(
      const std::vector<array>&,
      const std::vector<array>&,
      const std::vector<int>&,
      const std::vector<array>&) override {
    throw std::runtime_error("Qwen4SsdKvPrefillCuda is inference-only");
  }

 private:
  int base_pos_;
  int num_index_blocks_;
  float scale_;
  int top_k_blocks_;
  int sel_row_offset_;
  bool sparse_mode_;
  bool has_preselected_;
  bool has_iw_;
  bool iq_is_qhd_;
  bool is_nvfp4_;
  bool idx_fp8_;
  bool has_gate_;
};

// ============================================================================
// 9. 4-Token Single-Lane SSD-KV Decode & Linear Verify
//    (`Qwen4SsdKvAttentionBatchCuda`, L = 1, T_tot in 1..=32)
//    Modes:
//      0 = Dense (`all_dense`)
//      1 = Sparse with pre-selected `block_ids`
//      2 = Sparse inline linear index (single-output)
//      3 = Fused Dual-Output Step-Ahead (`resident_bits != null`, returns
//          `(out, sel_next)` with MFlashKV adaptive residency bonus)
// ============================================================================
class Qwen4SsdKvAttentionBatchCuda final : public Primitive {
 public:
  static constexpr int kModeDense = 0;
  static constexpr int kModePreselected = 1;
  static constexpr int kModeInlineSparse = 2;
  static constexpr int kModeDual = 3;

  Qwen4SsdKvAttentionBatchCuda(
      Stream stream,
      int mode,
      int num_index_blocks,
      float scale,
      int top_k_blocks,
      float residency_bonus,
      bool has_iw,
      bool iq_is_qhd,
      bool is_nvfp4,
      bool idx_fp8)
      : Primitive(stream),
        mode_(mode),
        num_index_blocks_(num_index_blocks),
        scale_(scale),
        top_k_blocks_(top_k_blocks),
        residency_bonus_(residency_bonus),
        has_iw_(has_iw),
        iq_is_qhd_(iq_is_qhd),
        is_nvfp4_(is_nvfp4),
        idx_fp8_(idx_fp8) {}

  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error("Qwen4SsdKvAttentionBatchCuda requires CUDA");
  }

  void eval_gpu(
      const std::vector<array>& inputs,
      std::vector<array>& outputs) override {
    auto& encoder = cu::get_command_encoder(stream());
    array q = cu::ensure_row_contiguous_aligned<16>(inputs[0], stream(), encoder);
    array k_pool = ensure_pool_aligned16(inputs[1], stream(), encoder);
    array v_pool = ensure_pool_aligned16(inputs[2], stream(), encoder);
    array bt = cu::ensure_row_contiguous_aligned<4>(inputs[3], stream(), encoder);
    array query_ends =
        cu::ensure_row_contiguous_aligned<4>(inputs[4], stream(), encoder);

    size_t idx = 5;
    std::optional<array> ks_opt;
    std::optional<array> vs_opt;
    CUdeviceptr ks_ptr = 0;
    CUdeviceptr vs_ptr = 0;
    if (is_nvfp4_) {
      ks_opt.emplace(
          cu::ensure_row_contiguous_aligned<4>(inputs[idx++], stream(), encoder));
      vs_opt.emplace(
          cu::ensure_row_contiguous_aligned<4>(inputs[idx++], stream(), encoder));
      ks_ptr = reinterpret_cast<CUdeviceptr>(gpu_ptr<void>(*ks_opt));
      vs_ptr = reinterpret_cast<CUdeviceptr>(gpu_ptr<void>(*vs_opt));
    }

    mlx_node::inkling2_cuda::record_kv_pool_read(
        encoder, k_pool, v_pool,
        is_nvfp4_ ? &(*ks_opt) : nullptr,
        is_nvfp4_ ? &(*vs_opt) : nullptr);

    std::optional<array> presel_opt;
    std::optional<array> iq_opt;
    std::optional<array> index_pool_opt;
    std::optional<array> iw_opt;
    std::optional<array> res_opt;
    CUdeviceptr iw_ptr = 0;
    CUdeviceptr res_ptr = 0;
    int iw_is_f32 = 0;
    int res_words = 0;
    int index_cap_blocks = 0;
    int src_topk = top_k_blocks_;

    if (mode_ == kModePreselected) {
      presel_opt.emplace(
          cu::ensure_row_contiguous_aligned<4>(inputs[idx++], stream(), encoder));
      src_topk = (presel_opt->ndim() == 2) ? presel_opt->shape(1) : presel_opt->shape(0);
    } else if (mode_ == kModeInlineSparse || mode_ == kModeDual) {
      iq_opt.emplace(
          cu::ensure_row_contiguous_aligned<16>(inputs[idx++], stream(), encoder));
      index_pool_opt.emplace(
          ensure_pool_aligned16(inputs[idx++], stream(), encoder));
      mlx_node::inkling2_cuda::record_pool_ptr_read(encoder, *index_pool_opt);
      bool dummy_fp8 = false;
      parse_ssd_index_pool(*index_pool_opt, dummy_fp8, index_cap_blocks);
      if (has_iw_) {
        iw_opt.emplace(
            cu::ensure_row_contiguous_aligned<4>(inputs[idx++], stream(), encoder));
        iw_ptr = reinterpret_cast<CUdeviceptr>(gpu_ptr<void>(*iw_opt));
        iw_is_f32 = (iw_opt->dtype() == float32) ? 1 : 0;
      }
      if (mode_ == kModeDual) {
        res_opt.emplace(
            cu::ensure_row_contiguous_aligned<4>(inputs[idx++], stream(), encoder));
        res_ptr = reinterpret_cast<CUdeviceptr>(gpu_ptr<void>(*res_opt));
        res_words = res_opt->shape(0);
      }
    }

    const int Hq = q.shape(1);
    const int T_tot = q.shape(2);
    const int num_pool_slots = k_pool.shape(0);
    const int Hkv = k_pool.shape(1);
    const int gqa = Hq / Hkv;
    const int max_4tok_blocks = static_cast<int>(bt.size());
    const bool all_dense = (mode_ == kModeDense);
    const bool is_dual = (mode_ == kModeDual);
    const int eff_nb = (mode_ == kModeInlineSparse || is_dual)
        ? std::min(num_index_blocks_, index_cap_blocks)
        : num_index_blocks_;
    const bool needs_scoring =
        (mode_ == kModeInlineSparse || is_dual) && (eff_nb > top_k_blocks_);
    const bool apply_bonus = is_dual && (residency_bonus_ > 0.0f);
    const int blk_stride = (mode_ == kModePreselected) ? src_topk : top_k_blocks_;
    const int score_stride = std::max(8, (eff_nb + 7) & ~7);

    const int est_tiles = all_dense
        ? std::max(1, (max_4tok_blocks + 7) / 8)
        : ((top_k_blocks_ + 7) / 8 + 1);
    const int base_ctas = std::max(1, T_tot * Hkv);
    int num_splits = 96 / base_ctas;
    const int max_useful_splits = std::max(1, est_tiles / 2);
    num_splits = std::max(1, std::min(32, std::min(num_splits, max_useful_splits)));

    int topk_splits = 1;
    if (needs_scoring && eff_nb > 4096) {
      const int min_per_split = std::max(1024, top_k_blocks_ * 2);
      const int max_s_by_nb = eff_nb / min_per_split;
      const int target_s = (192 + T_tot - 1) / T_tot;
      topk_splits = std::max(1, std::min(16, std::min(target_s, max_s_by_nb)));
    }
    const int cand_row_stride =
        (topk_splits > 1) ? ((topk_splits * top_k_blocks_ + 3) & ~3) : 0;

    const bool use_tc = (T_tot >= 16);
    const bool accum_sum = needs_scoring && !use_tc && apply_bonus;
    const size_t cand_planes = is_dual ? 2ull : 1ull;
    const size_t need_scores_dec = needs_scoring
        ? (static_cast<size_t>(T_tot) * static_cast<size_t>(score_stride))
        : 0;
    const size_t need_topk_cand = (topk_splits > 1)
        ? (cand_planes * static_cast<size_t>(T_tot) *
           static_cast<size_t>(cand_row_stride))
        : 0;
    const size_t need_part = (num_splits > 1)
        ? (static_cast<size_t>(Hkv) * static_cast<size_t>(num_splits) *
           static_cast<size_t>(T_tot) * static_cast<size_t>(gqa))
        : 0;
    const int need_q = all_dense ? 0 : T_tot;
    const int need_row_delta =
        (topk_splits > 1 && apply_bonus && use_tc) ? T_tot : 0;
    const int need_row_sum = accum_sum ? T_tot : 0;

    outputs[0].set_data(cu::malloc_async(outputs[0].nbytes(), encoder));
    if (is_dual) {
      outputs[1].set_data(cu::malloc_async(outputs[1].nbytes(), encoder));
    }

    auto& ws = get_qsa_paged_workspace(
        encoder.device().cuda_device(), stream().index);
    uint64_t my_gen = 0;
    std::optional<array> block_ids_ref;
    std::optional<array> num_selected_ref;
    std::optional<array> row_is_dense_ref;
    std::optional<array> scores_dec_ref;
    std::optional<array> topk_cand_scores_ref;
    std::optional<array> topk_cand_ids_ref;
    std::optional<array> partial_o_ref;
    std::optional<array> partial_m_ref;
    std::optional<array> partial_l_ref;
    std::optional<array> row_delta_ref;
    std::optional<array> row_sum_ref;
    const bool use_ws = (need_q > 0 || need_scores_dec > 0 ||
                         need_topk_cand > 0 || need_part > 0 ||
                         need_row_delta > 0 || need_row_sum > 0);
    if (use_ws) {
      bool schedule_release = false;
      {
        std::lock_guard<std::mutex> lk(ws.mu);
        ws.ensure_locked(
            need_q, need_scores_dec, need_topk_cand, need_part, 0, 0, 0, 0,
            encoder);
        if (need_row_delta > 0) {
          ws.ensure_row_delta_locked(need_row_delta, encoder);
          row_delta_ref = ws.row_delta;
        }
        if (need_row_sum > 0) {
          ws.ensure_row_sum_locked(need_row_sum, encoder);
          row_sum_ref = ws.row_sum;
        }
        my_gen = ++ws.use_gen;
        if (need_q > 0) {
          block_ids_ref = ws.block_ids;
          num_selected_ref = ws.num_selected;
          row_is_dense_ref = ws.row_is_dense;
        }
        if (need_scores_dec > 0) scores_dec_ref = ws.scores_dec;
        if (need_topk_cand > 0) {
          topk_cand_scores_ref = ws.topk_cand_scores;
          topk_cand_ids_ref = ws.topk_cand_ids;
        }
        if (need_part > 0) {
          partial_o_ref = ws.partial_o;
          partial_m_ref = ws.partial_m;
          partial_l_ref = ws.partial_l;
        }
        schedule_release = ws.needs_idle_release_locked();
      }
      if (schedule_release) {
        encoder.add_completed_handler([&ws, my_gen]() {
          std::lock_guard<std::mutex> lk(ws.mu);
          if (ws.use_gen == my_gen) {
            ws.release_idle_locked();
          }
        });
      }
      if (block_ids_ref) {
        encoder.add_temporary(*block_ids_ref);
        encoder.add_temporary(*num_selected_ref);
        encoder.add_temporary(*row_is_dense_ref);
      }
      if (scores_dec_ref) encoder.add_temporary(*scores_dec_ref);
      if (topk_cand_scores_ref) {
        encoder.add_temporary(*topk_cand_scores_ref);
        encoder.add_temporary(*topk_cand_ids_ref);
      }
      if (partial_o_ref) {
        encoder.add_temporary(*partial_o_ref);
        encoder.add_temporary(*partial_m_ref);
        encoder.add_temporary(*partial_l_ref);
      }
      if (row_delta_ref) encoder.add_temporary(*row_delta_ref);
      if (row_sum_ref) encoder.add_temporary(*row_sum_ref);
    }

    auto mark_ws_outputs = [&]() {
      if (block_ids_ref) {
        encoder.set_output_array(*block_ids_ref);
        encoder.set_output_array(*num_selected_ref);
        encoder.set_output_array(*row_is_dense_ref);
      }
      if (scores_dec_ref) encoder.set_output_array(*scores_dec_ref);
      if (topk_cand_scores_ref) {
        encoder.set_output_array(*topk_cand_scores_ref);
        encoder.set_output_array(*topk_cand_ids_ref);
      }
      if (partial_o_ref) {
        encoder.set_output_array(*partial_o_ref);
        encoder.set_output_array(*partial_m_ref);
        encoder.set_output_array(*partial_l_ref);
      }
      if (row_delta_ref) encoder.set_output_array(*row_delta_ref);
      if (row_sum_ref) encoder.set_output_array(*row_sum_ref);
    };

    CUdeviceptr block_ids_ptr = 0;
    CUdeviceptr num_sel_ptr = 0;
    CUdeviceptr row_dense_ptr = 0;
    if (!all_dense) {
      const array& block_ids = *block_ids_ref;
      const array& num_selected = *num_selected_ref;
      const array& row_is_dense = *row_is_dense_ref;
      block_ids_ptr = reinterpret_cast<CUdeviceptr>(gpu_ptr<void>(block_ids));
      num_sel_ptr = reinterpret_cast<CUdeviceptr>(gpu_ptr<void>(num_selected));
      row_dense_ptr = reinterpret_cast<CUdeviceptr>(gpu_ptr<void>(row_is_dense));

      if (mode_ == kModePreselected) {
        encoder.set_input_array(*presel_opt);
        encoder.set_output_array(block_ids);
        encoder.set_output_array(num_selected);
        encoder.set_output_array(row_is_dense);
        auto k_cmp = cu::jit_kernel(
            encoder.device(), qwen4_ssd_kv_source,
            "qwen4_ssd_kv_compact_selected_cuda");
        cu::KernelArgs cargs;
        cargs.append(*presel_opt);
        cargs.append(block_ids);
        cargs.append(num_selected);
        cargs.append(row_is_dense);
        cargs.append<int32_t>(0);
        cargs.append<int32_t>(src_topk);
        cargs.append<int32_t>(blk_stride);
        encoder.add_kernel_node_raw(
            k_cmp, dim3(T_tot, 1, 1), dim3(256, 1, 1), {}, 0, cargs.args());
      } else {
        // Inline sparse or Fused Dual-Output Step-Ahead
        const CUdeviceptr row_sum_ptr = accum_sum
            ? reinterpret_cast<CUdeviceptr>(gpu_ptr<void>(*row_sum_ref))
            : 0;
        if (needs_scoring) {
          const array& scores = *scores_dec_ref;
          encoder.set_input_array(*iq_opt);
          if (iw_opt) encoder.set_input_array(*iw_opt);
          encoder.set_input_array(*index_pool_opt);
          if (accum_sum) {
            encoder.set_input_array(query_ends);
            encoder.set_input_array(*row_sum_ref);
            encoder.set_output_array(*row_sum_ref);
          }
          encoder.set_output_array(scores);

          if (use_tc) {
            auto k_score = cu::jit_kernel(
                encoder.device(), qwen4_ssd_kv_source,
                idx_fp8_ ? "qwen4_ssd_kv_index_score_tc_cuda<true>"
                         : "qwen4_ssd_kv_index_score_tc_cuda<false>");
            cu::KernelArgs sargs;
            sargs.append(*iq_opt);
            sargs.append<CUdeviceptr>(iw_ptr);
            sargs.append(*index_pool_opt);
            sargs.append(scores);
            sargs.append<int32_t>(T_tot);
            sargs.append<int32_t>(0);
            sargs.append<int32_t>(T_tot);
            sargs.append<int32_t>(eff_nb);
            sargs.append<int32_t>(index_cap_blocks);
            sargs.append<int32_t>(score_stride);
            sargs.append<int32_t>(iq_is_qhd_ ? 1 : 0);
            sargs.append<int32_t>(iw_is_f32);
            const uint32_t q_tiles = static_cast<uint32_t>((T_tot + 63) / 64);
            const uint32_t k_tiles = static_cast<uint32_t>((eff_nb + 63) / 64);
            if (k_tiles > 65535u) {
              throw std::runtime_error(
                  "Qwen4SsdKvAttentionBatchCuda: k_tiles exceeds gridDim.y limit");
            }
            encoder.add_kernel_node_raw(
                k_score, dim3(q_tiles, k_tiles, 1), dim3(256, 1, 1), {}, 0,
                sargs.args());
          } else {
            static constexpr const char* kSmallScoreEntries[2][2] = {
                {"qwen4_ssd_kv_index_score_small_cuda<false, false>",
                 "qwen4_ssd_kv_index_score_small_cuda<false, true>"},
                {"qwen4_ssd_kv_index_score_small_cuda<true, false>",
                 "qwen4_ssd_kv_index_score_small_cuda<true, true>"},
            };
            auto k_score = cu::jit_kernel(
                encoder.device(), qwen4_ssd_kv_source,
                kSmallScoreEntries[idx_fp8_ ? 1 : 0][accum_sum ? 1 : 0]);
            cu::KernelArgs sargs;
            sargs.append(*iq_opt);
            sargs.append<CUdeviceptr>(iw_ptr);
            sargs.append(*index_pool_opt);
            sargs.append(scores);
            sargs.append<CUdeviceptr>(
                accum_sum
                    ? reinterpret_cast<CUdeviceptr>(gpu_ptr<void>(query_ends))
                    : 0);
            sargs.append<CUdeviceptr>(row_sum_ptr);
            sargs.append<int32_t>(T_tot);
            sargs.append<int32_t>(0);
            sargs.append<int32_t>(T_tot);
            sargs.append<int32_t>(eff_nb);
            sargs.append<int32_t>(index_cap_blocks);
            sargs.append<int32_t>(score_stride);
            sargs.append<int32_t>(0);
            sargs.append<int32_t>(iq_is_qhd_ ? 1 : 0);
            sargs.append<int32_t>(iw_is_f32);
            const uint32_t k_tiles = static_cast<uint32_t>((eff_nb + 31) / 32);
            encoder.add_kernel_node_raw(
                k_score, dim3(k_tiles, 1, 1), dim3(256, 1, 1), {}, 0,
                sargs.args());
          }
        }

        if (topk_splits > 1) {
          const array& scores = *scores_dec_ref;
          const array& cand_scores = *topk_cand_scores_ref;
          const array& cand_ids = *topk_cand_ids_ref;
          CUdeviceptr delta_ptr = 0;
          if (apply_bonus && !accum_sum) {
            delta_ptr =
                reinterpret_cast<CUdeviceptr>(gpu_ptr<void>(*row_delta_ref));
            encoder.set_input_array(scores);
            encoder.set_input_array(query_ends);
            encoder.set_output_array(*row_delta_ref);
            auto k_mean = cu::jit_kernel(
                encoder.device(), qwen4_ssd_kv_source,
                "qwen4_ssd_kv_row_mean_delta_cuda");
            cu::KernelArgs margs;
            margs.append(scores);
            margs.append(query_ends);
            margs.append(*row_delta_ref);
            margs.append<int32_t>(0);
            margs.append<int32_t>(eff_nb);
            margs.append<int32_t>(score_stride);
            margs.append<int32_t>(0);
            margs.append<int32_t>(top_k_blocks_);
            margs.append<float>(residency_bonus_);
            encoder.add_kernel_node_raw(
                k_mean, dim3(T_tot, 1, 1), dim3(256, 1, 1), {}, 0,
                margs.args());
          }

          if (is_dual) {
            static constexpr const char* kDualS1[2][2] = {
                {"qwen4_ssd_kv_topk_split_stage1_dual_cuda<false, false>",
                 "qwen4_ssd_kv_topk_split_stage1_dual_cuda<false, false>"},
                {"qwen4_ssd_kv_topk_split_stage1_dual_cuda<true, false>",
                 "qwen4_ssd_kv_topk_split_stage1_dual_cuda<true, true>"},
            };
            static constexpr const char* kDualS2[2][2] = {
                {"qwen4_ssd_kv_topk_split_stage2_dual_cuda<false, false>",
                 "qwen4_ssd_kv_topk_split_stage2_dual_cuda<false, false>"},
                {"qwen4_ssd_kv_topk_split_stage2_dual_cuda<true, false>",
                 "qwen4_ssd_kv_topk_split_stage2_dual_cuda<true, true>"},
            };
            const int b_i = apply_bonus ? 1 : 0;
            const int f_i = accum_sum ? 1 : 0;

            encoder.set_input_array(scores);
            encoder.set_input_array(query_ends);
            if (res_opt) encoder.set_input_array(*res_opt);
            if (apply_bonus && !accum_sum) encoder.set_input_array(*row_delta_ref);
            if (accum_sum) encoder.set_input_array(*row_sum_ref);
            encoder.set_output_array(cand_scores);
            encoder.set_output_array(cand_ids);
            auto k1 = cu::jit_kernel(
                encoder.device(), qwen4_ssd_kv_source, kDualS1[b_i][f_i]);
            cu::KernelArgs a1;
            a1.append(scores);
            a1.append(query_ends);
            a1.append<CUdeviceptr>(res_ptr);
            a1.append<CUdeviceptr>(delta_ptr);
            a1.append<CUdeviceptr>(row_sum_ptr);
            a1.append(cand_scores);
            a1.append(cand_ids);
            a1.append<int32_t>(0);
            a1.append<int32_t>(T_tot);
            a1.append<int32_t>(eff_nb);
            a1.append<int32_t>(res_words);
            a1.append<int32_t>(score_stride);
            a1.append<int32_t>(cand_row_stride);
            a1.append<int32_t>(0);
            a1.append<int32_t>(top_k_blocks_);
            a1.append<int32_t>(topk_splits);
            a1.append<float>(residency_bonus_);
            encoder.add_kernel_node_raw(
                k1,
                dim3(static_cast<uint32_t>(2 * topk_splits),
                     static_cast<uint32_t>(T_tot), 1),
                dim3(256, 1, 1), {}, 0, a1.args());

            encoder.set_input_array(scores);
            encoder.set_input_array(cand_scores);
            encoder.set_input_array(cand_ids);
            encoder.set_input_array(query_ends);
            if (res_opt) encoder.set_input_array(*res_opt);
            if (apply_bonus && !accum_sum) encoder.set_input_array(*row_delta_ref);
            if (accum_sum) encoder.set_input_array(*row_sum_ref);
            encoder.set_output_array(block_ids);
            encoder.set_output_array(outputs[1]);
            encoder.set_output_array(num_selected);
            encoder.set_output_array(row_is_dense);
            // WAR: claim cand_*, scores, and row_delta/row_sum so k_sdpa/k_red's
            // mark_ws_outputs() waits for stage2_dual (including row_sum=0.0 reset)
            // before the next layer reuses the workspace.
            encoder.set_output_array(cand_scores);
            encoder.set_output_array(cand_ids);
            encoder.set_output_array(scores);
            if (apply_bonus && !accum_sum) encoder.set_output_array(*row_delta_ref);
            if (accum_sum) encoder.set_output_array(*row_sum_ref);
            auto k2 = cu::jit_kernel(
                encoder.device(), qwen4_ssd_kv_source, kDualS2[b_i][f_i]);
            cu::KernelArgs a2;
            a2.append(scores);
            a2.append(cand_scores);
            a2.append(cand_ids);
            a2.append(query_ends);
            a2.append<CUdeviceptr>(res_ptr);
            a2.append<CUdeviceptr>(delta_ptr);
            a2.append<CUdeviceptr>(row_sum_ptr);
            a2.append(block_ids);
            a2.append(outputs[1]);
            a2.append(num_selected);
            a2.append(row_is_dense);
            a2.append<int32_t>(0);
            a2.append<int32_t>(T_tot);
            a2.append<int32_t>(eff_nb);
            a2.append<int32_t>(res_words);
            a2.append<int32_t>(score_stride);
            a2.append<int32_t>(cand_row_stride);
            a2.append<int32_t>(0);
            a2.append<int32_t>(top_k_blocks_);
            a2.append<int32_t>(blk_stride);
            a2.append<int32_t>(topk_splits);
            a2.append<float>(residency_bonus_);
            encoder.add_kernel_node_raw(
                k2, dim3(2u, static_cast<uint32_t>(T_tot), 1), dim3(256, 1, 1),
                {}, 0, a2.args());
          } else {
            encoder.set_input_array(scores);
            encoder.set_input_array(query_ends);
            encoder.set_output_array(cand_scores);
            encoder.set_output_array(cand_ids);
            auto k1 = cu::jit_kernel(
                encoder.device(), qwen4_ssd_kv_source,
                "qwen4_ssd_kv_topk_split_stage1_cuda<false, false>");
            cu::KernelArgs a1;
            a1.append(scores);
            a1.append(query_ends);
            a1.append<CUdeviceptr>(0);
            a1.append<CUdeviceptr>(0);
            a1.append(cand_scores);
            a1.append(cand_ids);
            a1.append<int32_t>(0);
            a1.append<int32_t>(eff_nb);
            a1.append<int32_t>(0);
            a1.append<int32_t>(score_stride);
            a1.append<int32_t>(cand_row_stride);
            a1.append<int32_t>(0);
            a1.append<int32_t>(top_k_blocks_);
            a1.append<int32_t>(topk_splits);
            encoder.add_kernel_node_raw(
                k1,
                dim3(static_cast<uint32_t>(topk_splits),
                     static_cast<uint32_t>(T_tot), 1),
                dim3(256, 1, 1), {}, 0, a1.args());

            encoder.set_input_array(scores);
            encoder.set_input_array(cand_scores);
            encoder.set_input_array(cand_ids);
            encoder.set_input_array(query_ends);
            encoder.set_output_array(block_ids);
            encoder.set_output_array(num_selected);
            encoder.set_output_array(row_is_dense);
            encoder.set_output_array(cand_scores);
            encoder.set_output_array(cand_ids);
            encoder.set_output_array(scores);
            auto k2 = cu::jit_kernel(
                encoder.device(), qwen4_ssd_kv_source,
                "qwen4_ssd_kv_topk_split_stage2_cuda<false, false>");
            cu::KernelArgs a2;
            a2.append(scores);
            a2.append(cand_scores);
            a2.append(cand_ids);
            a2.append(query_ends);
            a2.append<CUdeviceptr>(0);
            a2.append<CUdeviceptr>(0);
            a2.append(block_ids);
            a2.append(num_selected);
            a2.append(row_is_dense);
            a2.append<int32_t>(0);
            a2.append<int32_t>(eff_nb);
            a2.append<int32_t>(0);
            a2.append<int32_t>(score_stride);
            a2.append<int32_t>(cand_row_stride);
            a2.append<int32_t>(0);
            a2.append<int32_t>(top_k_blocks_);
            a2.append<int32_t>(blk_stride);
            a2.append<int32_t>(topk_splits);
            encoder.add_kernel_node_raw(
                k2, dim3(static_cast<uint32_t>(T_tot), 1, 1), dim3(256, 1, 1),
                {}, 0, a2.args());
          }
        } else if (is_dual) {
          const bool bonus_here = needs_scoring && apply_bonus;
          if (scores_dec_ref) encoder.set_input_array(*scores_dec_ref);
          encoder.set_input_array(query_ends);
          if (res_opt) encoder.set_input_array(*res_opt);
          if (accum_sum) {
            encoder.set_input_array(*row_sum_ref);
            encoder.set_output_array(*row_sum_ref);
          }
          if (scores_dec_ref) encoder.set_output_array(*scores_dec_ref);
          encoder.set_output_array(block_ids);
          encoder.set_output_array(outputs[1]);
          encoder.set_output_array(num_selected);
          encoder.set_output_array(row_is_dense);

          static constexpr const char* kDualSingle[2][2] = {
              {"qwen4_ssd_kv_topk_radix_dual_cuda<false, false>",
               "qwen4_ssd_kv_topk_radix_dual_cuda<false, false>"},
              {"qwen4_ssd_kv_topk_radix_dual_cuda<true, false>",
               "qwen4_ssd_kv_topk_radix_dual_cuda<true, true>"},
          };
          auto k_topk = cu::jit_kernel(
              encoder.device(), qwen4_ssd_kv_source,
              kDualSingle[bonus_here ? 1 : 0][accum_sum ? 1 : 0]);
          cu::KernelArgs targs;
          targs.append<CUdeviceptr>(
              scores_dec_ref
                  ? reinterpret_cast<CUdeviceptr>(gpu_ptr<void>(*scores_dec_ref))
                  : 0);
          targs.append(query_ends);
          targs.append<CUdeviceptr>(res_ptr);
          targs.append<CUdeviceptr>(row_sum_ptr);
          targs.append(block_ids);
          targs.append(outputs[1]);
          targs.append(num_selected);
          targs.append(row_is_dense);
          targs.append<int32_t>(0);
          targs.append<int32_t>(eff_nb);
          targs.append<int32_t>(res_words);
          targs.append<int32_t>(needs_scoring ? score_stride : 0);
          targs.append<int32_t>(0);
          targs.append<int32_t>(top_k_blocks_);
          targs.append<int32_t>(blk_stride);
          targs.append<float>(residency_bonus_);
          encoder.add_kernel_node_raw(
              k_topk, dim3(2u, static_cast<uint32_t>(T_tot), 1),
              dim3(256, 1, 1), {}, 0, targs.args());
        } else {
          if (scores_dec_ref) {
            encoder.set_input_array(*scores_dec_ref);
            encoder.set_output_array(*scores_dec_ref);
          }
          encoder.set_input_array(query_ends);
          encoder.set_output_array(block_ids);
          encoder.set_output_array(num_selected);
          encoder.set_output_array(row_is_dense);

          auto k_topk = cu::jit_kernel(
              encoder.device(), qwen4_ssd_kv_source,
              "qwen4_ssd_kv_topk_radix_cuda<false, false>");
          cu::KernelArgs targs;
          targs.append<CUdeviceptr>(
              scores_dec_ref
                  ? reinterpret_cast<CUdeviceptr>(gpu_ptr<void>(*scores_dec_ref))
                  : 0);
          targs.append(query_ends);
          targs.append<CUdeviceptr>(0);
          targs.append(block_ids);
          targs.append<CUdeviceptr>(0);
          targs.append(num_selected);
          targs.append(row_is_dense);
          targs.append<int32_t>(0);
          targs.append<int32_t>(eff_nb);
          targs.append<int32_t>(0);
          targs.append<int32_t>(needs_scoring ? score_stride : 0);
          targs.append<int32_t>(0);
          targs.append<int32_t>(top_k_blocks_);
          targs.append<int32_t>(blk_stride);
          targs.append<float>(0.0f);
          encoder.add_kernel_node_raw(
              k_topk, dim3(T_tot, 1, 1), dim3(256, 1, 1), {}, 0, targs.args());
        }
      }
    }

    const float scale_log2 = scale_ * kLog2E;
    static constexpr const char* kSdpaEntries[2][2][2] = {
        {{"qwen4_qsa_paged_batch_sdpa_p4_cuda<false, false, false>",
          "qwen4_qsa_paged_batch_sdpa_p4_cuda<false, false, true>"},
         {"qwen4_qsa_paged_batch_sdpa_p4_cuda<false, true, false>",
          "qwen4_qsa_paged_batch_sdpa_p4_cuda<false, true, true>"}},
        {{"qwen4_qsa_paged_batch_sdpa_p4_cuda<true, false, false>",
          "qwen4_qsa_paged_batch_sdpa_p4_cuda<true, false, true>"},
         {"qwen4_qsa_paged_batch_sdpa_p4_cuda<true, true, false>",
          "qwen4_qsa_paged_batch_sdpa_p4_cuda<true, true, true>"}},
    };
    const bool split_k = (num_splits > 1);
    auto k_sdpa = cu::jit_kernel(
        encoder.device(), qwen4_ssd_kv_source,
        kSdpaEntries[split_k ? 1 : 0][all_dense ? 1 : 0][is_nvfp4_ ? 1 : 0]);

    encoder.set_input_array(q);
    encoder.set_input_array(k_pool);
    encoder.set_input_array(v_pool);
    if (is_nvfp4_) {
      encoder.set_input_array(*ks_opt);
      encoder.set_input_array(*vs_opt);
    }
    encoder.set_input_array(bt);
    encoder.set_input_array(query_ends);
    if (!all_dense) {
      encoder.set_input_array(*block_ids_ref);
      encoder.set_input_array(*num_selected_ref);
      encoder.set_input_array(*row_is_dense_ref);
    }
    if (split_k) {
      encoder.set_output_array(*partial_o_ref);
      encoder.set_output_array(*partial_m_ref);
      encoder.set_output_array(*partial_l_ref);
    } else {
      encoder.set_output_array(outputs[0]);
      mark_ws_outputs();
    }

    cu::KernelArgs args;
    args.append(q);
    args.append(k_pool);
    args.append(v_pool);
    args.append<CUdeviceptr>(ks_ptr);
    args.append<CUdeviceptr>(vs_ptr);
    args.append(bt);
    args.append(query_ends);
    args.append<CUdeviceptr>(block_ids_ptr);
    args.append<CUdeviceptr>(num_sel_ptr);
    args.append<CUdeviceptr>(row_dense_ptr);
    if (split_k) {
      args.append(*partial_o_ref);
      args.append(*partial_m_ref);
      args.append(*partial_l_ref);
    } else {
      args.append(outputs[0]);
      args.append<CUdeviceptr>(0);
      args.append<CUdeviceptr>(0);
    }
    args.append<int32_t>(Hkv);
    args.append<int32_t>(gqa);
    args.append<int32_t>(T_tot);
    args.append<int32_t>(eff_nb);
    args.append<int32_t>(max_4tok_blocks);
    args.append<int32_t>(num_pool_slots);
    args.append<int32_t>(blk_stride);
    args.append<float>(scale_log2);
    args.append<int32_t>(num_splits);
    encoder.add_kernel_node_raw(
        k_sdpa, dim3(num_splits, T_tot, Hkv), dim3(32, 4, 1), {}, 0,
        args.args());

    if (split_k) {
      encoder.set_input_array(*partial_o_ref);
      encoder.set_input_array(*partial_m_ref);
      encoder.set_input_array(*partial_l_ref);
      encoder.set_output_array(outputs[0]);
      mark_ws_outputs();

      auto k_red = cu::jit_kernel(
          encoder.device(), qwen4_ssd_kv_source,
          "qwen4_ssd_kv_batch_reduce_cuda");
      cu::KernelArgs rargs;
      rargs.append(*partial_o_ref);
      rargs.append(*partial_m_ref);
      rargs.append(*partial_l_ref);
      rargs.append(outputs[0]);
      rargs.append<int32_t>(Hkv);
      rargs.append<int32_t>(gqa);
      rargs.append<int32_t>(T_tot);
      rargs.append<int32_t>(num_splits);
      encoder.add_kernel_node_raw(
          k_red, dim3(T_tot * gqa, Hkv, 1), dim3(32, 1, 1), {}, 0,
          rargs.args());
    }
  }

  DEFINE_NAME(Qwen4SsdKvAttentionBatchCuda)

  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    if (mode_ == kModeDual) {
      const int T_tot = inputs[0].shape(2);
      return {inputs[0].shape(), Shape{T_tot, top_k_blocks_}};
    }
    return {inputs[0].shape()};
  }

  bool is_equivalent(const Primitive& other) const override {
    const auto* rhs = dynamic_cast<const Qwen4SsdKvAttentionBatchCuda*>(&other);
    return rhs && mode_ == rhs->mode_ &&
        num_index_blocks_ == rhs->num_index_blocks_ && scale_ == rhs->scale_ &&
        top_k_blocks_ == rhs->top_k_blocks_ &&
        residency_bonus_ == rhs->residency_bonus_ && has_iw_ == rhs->has_iw_ &&
        iq_is_qhd_ == rhs->iq_is_qhd_ && is_nvfp4_ == rhs->is_nvfp4_ &&
        idx_fp8_ == rhs->idx_fp8_;
  }

  std::vector<array> vjp(
      const std::vector<array>&,
      const std::vector<array>&,
      const std::vector<int>&,
      const std::vector<array>&) override {
    throw std::runtime_error("Qwen4SsdKvAttentionBatchCuda is inference-only");
  }

 private:
  int mode_;
  int num_index_blocks_;
  float scale_;
  int top_k_blocks_;
  float residency_bonus_;
  bool has_iw_;
  bool iq_is_qhd_;
  bool is_nvfp4_;
  bool idx_fp8_;
};

}  // namespace

void release_all_qsa_paged_workspaces_impl() {
  auto& reg = qsa_paged_workspace_registry();
  std::vector<Qwen4QsaPagedWorkspace*> entries;
  {
    std::lock_guard<std::mutex> reg_lk(reg.mu);
    entries.reserve(reg.map.size());
    for (auto& kv : reg.map) {
      entries.push_back(&kv.second);
    }
  }
  for (auto* ws : entries) {
    std::lock_guard<std::mutex> ws_lk(ws->mu);
    ++ws->use_gen;
    ws->release_all_locked();
  }
}

}  // namespace mlx::core::qwen4_ops

namespace mlx_node::qwen4_cuda {

void release_qsa_paged_workspaces() {
  mlx::core::qwen4_ops::release_all_qsa_paged_workspaces_impl();
}

}  // namespace mlx_node::qwen4_cuda

// ============================================================================
// C ABI Exports
// ============================================================================

extern "C" bool mlx_qwen4_paged_qk_norm_rope_kv_write_cuda(
    mlx_array* q_in_h,
    mlx_array* k_in_h,
    mlx_array* v_in_h,
    mlx_array* q_norm_w_h,
    mlx_array* k_norm_w_h,
    mlx_array* k_pool_h,
    mlx_array* v_pool_h,
    mlx_array* k_scales_h,
    mlx_array* v_scales_h,
    mlx_array* slot_mapping_h,
    mlx_array* positions_h,
    mlx_array* inv_freq_h,
    float eps,
    int32_t rope_dims,
    float rope_base,
    float rope_scale,
    float mscale,
    int32_t q_head_stride,
    float weight_offset,
    mlx_array** out_q,
    mlx_array** out_k_pool,
    mlx_array** out_v_pool,
    mlx_array** out_k_scales,
    mlx_array** out_v_scales,
    mlx_array* cos_tbl_h,
    mlx_array* sin_tbl_h) {
  if (out_q) *out_q = nullptr;
  if (out_k_pool) *out_k_pool = nullptr;
  if (out_v_pool) *out_v_pool = nullptr;
  if (out_k_scales) *out_k_scales = nullptr;
  if (out_v_scales) *out_v_scales = nullptr;
  try {
    using namespace mlx::core;
    using namespace mlx::core::qwen4_ops;
    const bool has_cos = (cos_tbl_h != nullptr);
    const bool has_sin = (sin_tbl_h != nullptr);
    if (has_cos != has_sin) {
      return false;
    }
    const bool has_cos_sin = has_cos;
    const bool has_yarn = (inv_freq_h != nullptr);
    if (has_yarn && has_cos_sin) {
      return false;
    }
    const int rope_mode = has_cos_sin ? 2 : (has_yarn ? 1 : 0);

    if (!q_in_h || !k_in_h || !v_in_h || !q_norm_w_h || !k_norm_w_h ||
        !k_pool_h || !v_pool_h || !slot_mapping_h ||
        (rope_mode != 2 && !positions_h) ||
        !out_q || !out_k_pool || !out_v_pool ||
        default_device() != Device::gpu ||
        !std::isfinite(eps) || eps < 0.0f ||
        !std::isfinite(rope_scale) || !std::isfinite(weight_offset)) {
      return false;
    }
    const auto& qa = *reinterpret_cast<array*>(q_in_h);
    const auto& ka = *reinterpret_cast<array*>(k_in_h);
    const auto& va = *reinterpret_cast<array*>(v_in_h);
    const auto& qw = *reinterpret_cast<array*>(q_norm_w_h);
    const auto& kw = *reinterpret_cast<array*>(k_norm_w_h);
    const auto& kp = *reinterpret_cast<array*>(k_pool_h);
    const auto& vp = *reinterpret_cast<array*>(v_pool_h);
    const auto& slots = *reinterpret_cast<array*>(slot_mapping_h);

    const bool is_nvfp4 = (kp.dtype() == uint8);
    const bool w_ok = (qw.dtype() == kw.dtype()) &&
        (qw.dtype() == bfloat16 || qw.dtype() == float32);
    const bool pool_dtype_ok = is_nvfp4
        ? (kp.dtype() == uint8 && vp.dtype() == uint8)
        : (kp.dtype() == bfloat16 && vp.dtype() == bfloat16);
    if (qa.dtype() != bfloat16 || ka.dtype() != bfloat16 ||
        va.dtype() != bfloat16 || !w_ok || !pool_dtype_ok ||
        slots.dtype() != int32) {
      return false;
    }
    const int expected_pool_d = is_nvfp4 ? 128 : 256;
    if (kp.ndim() != 4 || vp.ndim() != 4 || kp.shape() != vp.shape() ||
        !kp.flags().row_contiguous || !vp.flags().row_contiguous ||
        kp.shape(0) < 1 || kp.shape(1) < 1 || kp.shape(2) < 1 ||
        kp.shape(3) != expected_pool_d || qw.ndim() != 1 || kw.ndim() != 1 ||
        qw.shape(0) != 256 || kw.shape(0) != 256) {
      return false;
    }
    const int Hkv = kp.shape(1);
    int T = 0;
    int Hq = 0;
    int eff_q_head_stride = 256;
    if (qa.ndim() == 3 && qa.shape(0) == 1 && qa.shape(1) >= 1) {
      T = qa.shape(1);
      eff_q_head_stride = (q_head_stride > 0) ? q_head_stride : 256;
      if (eff_q_head_stride < 256 || qa.shape(2) % eff_q_head_stride != 0) {
        return false;
      }
      Hq = qa.shape(2) / eff_q_head_stride;
    } else if (qa.ndim() == 4 && qa.shape(0) == 1 && qa.shape(1) >= 1 &&
               (qa.shape(3) == 256 ||
                (q_head_stride >= 256 && qa.shape(3) == q_head_stride))) {
      T = qa.shape(1);
      Hq = qa.shape(2);
      eff_q_head_stride = (q_head_stride > 0)
          ? q_head_stride
          : static_cast<int>(qa.strides(2));
    } else {
      return false;
    }
    if (Hq < 1) return false;

    auto kv_ok = [&](const array& a) -> bool {
      if (a.ndim() == 3) {
        return a.shape(0) == 1 && a.shape(1) == T && a.shape(2) == Hkv * 256;
      }
      if (a.ndim() == 4) {
        return a.shape(0) == 1 && a.shape(1) == T && a.shape(2) == Hkv &&
            a.shape(3) == 256;
      }
      return false;
    };
    if (!kv_ok(ka) || !kv_ok(va) || slots.ndim() != 1 || slots.shape(0) != T) {
      return false;
    }
    if (rope_dims < 0 || rope_dims > 256 || (rope_dims & 1) != 0) {
      return false;
    }

    std::vector<array> inputs{qa, ka, va, qw, kw, kp, vp, slots};
    if (rope_mode == 2) {
      if (rope_dims < 2) {
        return false;
      }
      const auto& cos_tbl = *reinterpret_cast<array*>(cos_tbl_h);
      const auto& sin_tbl = *reinterpret_cast<array*>(sin_tbl_h);
      if (cos_tbl.dtype() != bfloat16 || sin_tbl.dtype() != bfloat16 ||
          cos_tbl.ndim() != 2 || sin_tbl.ndim() != 2 ||
          cos_tbl.shape(0) != T || cos_tbl.shape(1) != rope_dims / 2 ||
          sin_tbl.shape() != cos_tbl.shape()) {
        return false;
      }
      inputs.push_back(cos_tbl);
      inputs.push_back(sin_tbl);
    } else {
      const auto& pos = *reinterpret_cast<array*>(positions_h);
      if (pos.dtype() != int32 || pos.ndim() != 1 || pos.shape(0) != T) {
        return false;
      }
      inputs.push_back(pos);
      if (rope_mode == 1) {
        if (rope_dims < 2 || !(mscale > 0.0f) || !std::isfinite(mscale)) {
          return false;
        }
        const auto& inv_freq = *reinterpret_cast<array*>(inv_freq_h);
        if (inv_freq.dtype() != float32 || inv_freq.ndim() != 1 ||
            inv_freq.shape(0) != rope_dims / 2) {
          return false;
        }
        inputs.push_back(inv_freq);
      } else {
        if (rope_dims > 0 && (!(rope_base > 0.0f) || !std::isfinite(rope_base))) {
          return false;
        }
      }
    }

    std::vector<Shape> out_shapes{Shape{1, Hq, T, 256}, kp.shape(), vp.shape()};
    std::vector<Dtype> out_dtypes{bfloat16, kp.dtype(), vp.dtype()};
    if (is_nvfp4) {
      if (!k_scales_h || !v_scales_h || !out_k_scales || !out_v_scales) {
        return false;
      }
      const auto& ks = *reinterpret_cast<array*>(k_scales_h);
      const auto& vs = *reinterpret_cast<array*>(v_scales_h);
      if (!is_nvfp4_scales_valid(kp, ks, vs, 256)) {
        return false;
      }
      inputs.push_back(ks);
      inputs.push_back(vs);
      out_shapes.push_back(ks.shape());
      out_shapes.push_back(vs.shape());
      out_dtypes.push_back(uint8);
      out_dtypes.push_back(uint8);
    }

    auto stream = default_stream(Device::gpu);
    auto outputs = array::make_arrays(
        std::move(out_shapes),
        std::move(out_dtypes),
        std::make_shared<Qwen4PagedQkNormRopeKvWriteCuda>(
            stream, rope_mode, is_nvfp4, Hq, Hkv, eff_q_head_stride, eps,
            rope_dims, rope_base, rope_scale, mscale, weight_offset),
        std::move(inputs));
    *out_q = reinterpret_cast<mlx_array*>(new array(std::move(outputs[0])));
    *out_k_pool = reinterpret_cast<mlx_array*>(new array(std::move(outputs[1])));
    *out_v_pool = reinterpret_cast<mlx_array*>(new array(std::move(outputs[2])));
    if (is_nvfp4) {
      *out_k_scales =
          reinterpret_cast<mlx_array*>(new array(std::move(outputs[3])));
      *out_v_scales =
          reinterpret_cast<mlx_array*>(new array(std::move(outputs[4])));
    }
    return true;
  } catch (const std::exception& e) {
    std::fprintf(
        stderr, "mlx_qwen4_paged_qk_norm_rope_kv_write_cuda: %s\n", e.what());
    return false;
  }
}

extern "C" mlx_array* mlx_qwen4_paged_qsa_prefill_cuda(
    mlx_array* q_h,
    mlx_array* iq_h,
    mlx_array* iw_h,
    mlx_array* k_pool_h,
    mlx_array* v_pool_h,
    mlx_array* k_scales_h,
    mlx_array* v_scales_h,
    mlx_array* index_pool_h,
    mlx_array* block_table_h,
    int32_t base_pos,
    int32_t num_index_blocks,
    float scale,
    int32_t top_k_blocks,
    mlx_array* qg_h) {
  try {
    using namespace mlx::core;
    using namespace mlx::core::qwen4_ops;
    if (!q_h || !k_pool_h || !v_pool_h || !block_table_h ||
        default_device() != Device::gpu || base_pos < 0 ||
        !std::isfinite(scale) || top_k_blocks < 1 || top_k_blocks > 512) {
      return nullptr;
    }
    const auto& q = *reinterpret_cast<array*>(q_h);
    const auto& kp = *reinterpret_cast<array*>(k_pool_h);
    const auto& vp = *reinterpret_cast<array*>(v_pool_h);
    const auto& bt = *reinterpret_cast<array*>(block_table_h);

    const bool is_nvfp4 = (kp.dtype() == uint8);
    const bool pool_dtype_ok = is_nvfp4
        ? (kp.dtype() == uint8 && vp.dtype() == uint8)
        : (kp.dtype() == bfloat16 && vp.dtype() == bfloat16);
    if (q.dtype() != bfloat16 || !pool_dtype_ok || bt.dtype() != int32) {
      return nullptr;
    }
    const int expected_pool_d = is_nvfp4 ? 128 : 256;
    if (q.ndim() != 4 || q.shape(0) != 1 || q.shape(2) < 1 ||
        q.shape(3) != 256 || kp.ndim() != 4 || vp.ndim() != 4 ||
        kp.shape() != vp.shape() || kp.shape(0) < 1 || kp.shape(1) < 1 ||
        kp.shape(2) != 32 || kp.shape(3) != expected_pool_d) {
      return nullptr;
    }
    const int Hq = q.shape(1);
    const int Q_len = q.shape(2);
    const int Hkv = kp.shape(1);
    if (Hq % Hkv != 0) return nullptr;
    const int gqa = Hq / Hkv;
    if (gqa < 1 || gqa > 16) return nullptr;

    int max_pages = 0;
    if (bt.ndim() == 1 && bt.shape(0) >= 1) {
      max_pages = bt.shape(0);
    } else if (bt.ndim() == 2 && bt.shape(0) == 1 && bt.shape(1) >= 1) {
      max_pages = bt.shape(1);
    } else {
      return nullptr;
    }

    const int K_len = base_pos + Q_len;
    const int eff_nb = (num_index_blocks < 0) ? (K_len >> 2) : num_index_blocks;
    const bool sparse_mode =
        (K_len > top_k_blocks * 4) && (eff_nb > top_k_blocks);

    std::vector<array> inputs{q, kp, vp, bt};
    if (is_nvfp4) {
      if (!k_scales_h || !v_scales_h) return nullptr;
      const auto& ks = *reinterpret_cast<array*>(k_scales_h);
      const auto& vs = *reinterpret_cast<array*>(v_scales_h);
      if (!is_nvfp4_scales_valid(kp, ks, vs, 256)) return nullptr;
      inputs.push_back(ks);
      inputs.push_back(vs);
    } else if (k_scales_h != nullptr || v_scales_h != nullptr) {
      return nullptr;
    }

    bool has_gate = false;
    if (qg_h != nullptr) {
      const auto& qg = *reinterpret_cast<array*>(qg_h);
      if (qg.dtype() != bfloat16 || qg.ndim() != 4 || qg.shape(0) != 1 ||
          qg.shape(1) != Q_len || qg.shape(2) != Hq || qg.shape(3) != 512) {
        return nullptr;
      }
      inputs.push_back(qg);
      has_gate = true;
    }

    bool has_iw = false;
    bool iq_is_qhd = false;
    bool idx_fp8 = false;
    if (sparse_mode) {
      if (!iq_h || !index_pool_h) return nullptr;
      const auto& iq = *reinterpret_cast<array*>(iq_h);
      const auto& ip = *reinterpret_cast<array*>(index_pool_h);
      if (!validate_iq_layout(iq, Q_len, iq_is_qhd) ||
          (ip.dtype() != bfloat16 && ip.dtype() != uint8) || ip.ndim() != 3 ||
          ip.shape(0) != kp.shape(0) || ip.shape(1) != 8 ||
          ip.shape(2) != 128) {
        return nullptr;
      }
      idx_fp8 = (ip.dtype() == uint8);
      inputs.push_back(iq);
      inputs.push_back(ip);
      if (iw_h != nullptr) {
        const auto& iw = *reinterpret_cast<array*>(iw_h);
        if (!validate_iw_layout(iw, Q_len)) return nullptr;
        inputs.push_back(iw);
        has_iw = true;
      }
    }

    Shape out_shape = has_gate ? Shape{1, Q_len, Hq * 256} : q.shape();
    auto result = array(
        std::move(out_shape),
        bfloat16,
        std::make_shared<Qwen4PagedQsaPrefillCuda>(
            default_stream(Device::gpu),
            base_pos,
            eff_nb,
            scale,
            top_k_blocks,
            sparse_mode,
            has_iw,
            iq_is_qhd,
            is_nvfp4,
            idx_fp8,
            has_gate),
        std::move(inputs));
    return reinterpret_cast<mlx_array*>(new array(std::move(result)));
  } catch (const std::exception& e) {
    std::fprintf(stderr, "mlx_qwen4_paged_qsa_prefill_cuda: %s\n", e.what());
    return nullptr;
  }
}

static bool paged_qsa_attention_batch_cuda_impl(
    mlx_array* q_h,
    mlx_array* iq_h,
    mlx_array* iw_h,
    mlx_array* k_pool_h,
    mlx_array* v_pool_h,
    mlx_array* k_scales_h,
    mlx_array* v_scales_h,
    mlx_array* index_pool_h,
    mlx_array* block_table_h,
    mlx_array* row_to_lane_h,
    mlx_array* query_ends_h,
    mlx_array* lane_num_blocks_h,
    mlx_array* tree_mask_h,
    mlx_array* lane_tree_base_pos_h,
    mlx_array* lane_tree_len_h,
    float scale,
    int32_t top_k_blocks,
    mlx_array* extra_index_keys_h,
    mlx_array* extra_kv_slots_h,
    mlx_array* row_extra_ids_h,
    mlx_array* row_extra_cnt_h,
    mlx_array* tail_mask_h,
    bool export_blocks,
    mlx_array** out_attn,
    mlx_array** out_block_ids,
    mlx_array** out_num_selected,
    mlx_array** out_row_is_dense) {
  using namespace mlx::core;
  using namespace mlx::core::qwen4_ops;
  if (!q_h || !k_pool_h || !v_pool_h || !block_table_h || !row_to_lane_h ||
      !query_ends_h || !lane_num_blocks_h || !out_attn ||
      (export_blocks &&
       (!out_block_ids || !out_num_selected || !out_row_is_dense)) ||
      default_device() != Device::gpu || !std::isfinite(scale) ||
      top_k_blocks < 1 || top_k_blocks > 512) {
    return false;
  }
  const auto& q = *reinterpret_cast<array*>(q_h);
  const auto& kp = *reinterpret_cast<array*>(k_pool_h);
  const auto& vp = *reinterpret_cast<array*>(v_pool_h);
  const auto& bt = *reinterpret_cast<array*>(block_table_h);
  const auto& r2l = *reinterpret_cast<array*>(row_to_lane_h);
  const auto& qends = *reinterpret_cast<array*>(query_ends_h);
  const auto& lane_nb = *reinterpret_cast<array*>(lane_num_blocks_h);

  const bool is_nvfp4 = (kp.dtype() == uint8);
  const bool pool_dtype_ok = is_nvfp4
      ? (kp.dtype() == uint8 && vp.dtype() == uint8)
      : (kp.dtype() == bfloat16 && vp.dtype() == bfloat16);
  if (q.dtype() != bfloat16 || !pool_dtype_ok || bt.dtype() != int32 ||
      r2l.dtype() != int32 || qends.dtype() != int32 ||
      lane_nb.dtype() != int32) {
    return false;
  }
  const int expected_pool_d = is_nvfp4 ? 128 : 256;
  if (q.ndim() != 4 || q.shape(0) != 1 || q.shape(2) < 1 ||
      q.shape(2) > 32 || q.shape(3) != 256 || kp.ndim() != 4 ||
      vp.ndim() != 4 || kp.shape() != vp.shape() || kp.shape(0) < 1 ||
      kp.shape(1) < 1 || kp.shape(2) != 32 ||
      kp.shape(3) != expected_pool_d) {
    return false;
  }
  const int Hq = q.shape(1);
  const int T_tot = q.shape(2);
  const int Hkv = kp.shape(1);
  if (Hq % Hkv != 0) return false;
  const int gqa = Hq / Hkv;
  if (gqa < 1 || gqa > 16) return false;

  int num_lanes = 0;
  int max_pages = 0;
  if (bt.ndim() == 2 && bt.shape(0) >= 1 && bt.shape(0) <= 32 &&
      bt.shape(1) >= 1) {
    num_lanes = bt.shape(0);
    max_pages = bt.shape(1);
  } else if (bt.ndim() == 1 && bt.shape(0) >= 1) {
    num_lanes = 1;
    max_pages = bt.shape(0);
  } else {
    return false;
  }
  if (r2l.ndim() != 1 || r2l.shape(0) != T_tot || qends.ndim() != 1 ||
      qends.shape(0) != T_tot || lane_nb.ndim() != 1 ||
      lane_nb.shape(0) != num_lanes) {
    return false;
  }

  const int tree_non_null =
      (tree_mask_h != nullptr ? 1 : 0) +
      (lane_tree_base_pos_h != nullptr ? 1 : 0) +
      (lane_tree_len_h != nullptr ? 1 : 0);
  if (tree_non_null != 0 && tree_non_null != 3) {
    return false;
  }
  const int mask_mode = (tree_non_null == 3) ? 1 : 0;

  const int extra_non_null =
      (extra_index_keys_h != nullptr ? 1 : 0) +
      (extra_kv_slots_h != nullptr ? 1 : 0) +
      (row_extra_ids_h != nullptr ? 1 : 0) +
      (row_extra_cnt_h != nullptr ? 1 : 0) +
      (tail_mask_h != nullptr ? 1 : 0);
  if (extra_non_null != 0 && extra_non_null != 5) {
    return false;
  }
  const bool has_tree_extra = (extra_non_null == 5);
  if (has_tree_extra && mask_mode != 1) {
    return false;
  }

  const bool all_dense = !has_tree_extra && (max_pages * 8 <= top_k_blocks);
  std::vector<array> inputs{q, kp, vp, bt, r2l, qends, lane_nb};
  if (is_nvfp4) {
    if (!k_scales_h || !v_scales_h) return false;
    const auto& ks = *reinterpret_cast<array*>(k_scales_h);
    const auto& vs = *reinterpret_cast<array*>(v_scales_h);
    if (!is_nvfp4_scales_valid(kp, ks, vs, 256)) return false;
    inputs.push_back(ks);
    inputs.push_back(vs);
  } else if (k_scales_h != nullptr || v_scales_h != nullptr) {
    return false;
  }

  bool has_iw = false;
  bool iq_is_qhd = true;
  bool idx_fp8 = false;
  if (!all_dense) {
    if (!iq_h || !index_pool_h) return false;
    const auto& iq = *reinterpret_cast<array*>(iq_h);
    const auto& ip = *reinterpret_cast<array*>(index_pool_h);
    if (!validate_iq_layout(iq, T_tot, iq_is_qhd) ||
        (ip.dtype() != bfloat16 && ip.dtype() != uint8) || ip.ndim() != 3 ||
        ip.shape(0) != kp.shape(0) || ip.shape(1) != 8 ||
        ip.shape(2) != 128) {
      return false;
    }
    idx_fp8 = (ip.dtype() == uint8);
    inputs.push_back(iq);
    inputs.push_back(ip);
    if (iw_h != nullptr) {
      const auto& iw = *reinterpret_cast<array*>(iw_h);
      if (!validate_iw_layout(iw, T_tot)) return false;
      inputs.push_back(iw);
      has_iw = true;
    }
  }
  if (mask_mode == 1) {
    const auto& tm = *reinterpret_cast<array*>(tree_mask_h);
    const auto& ltbase = *reinterpret_cast<array*>(lane_tree_base_pos_h);
    const auto& ltlen = *reinterpret_cast<array*>(lane_tree_len_h);
    if ((tm.dtype() != uint32 && tm.dtype() != int32) || tm.ndim() != 1 ||
        tm.shape(0) != T_tot || ltbase.dtype() != int32 ||
        ltbase.ndim() != 1 || ltbase.shape(0) != num_lanes ||
        ltlen.dtype() != int32 || ltlen.ndim() != 1 ||
        ltlen.shape(0) != num_lanes) {
      return false;
    }
    inputs.push_back(tm);
    inputs.push_back(ltbase);
    inputs.push_back(ltlen);
  }
  if (has_tree_extra) {
    const auto& eik = *reinterpret_cast<array*>(extra_index_keys_h);
    const auto& eks = *reinterpret_cast<array*>(extra_kv_slots_h);
    const auto& reid = *reinterpret_cast<array*>(row_extra_ids_h);
    const auto& rcnt = *reinterpret_cast<array*>(row_extra_cnt_h);
    const auto& tlm = *reinterpret_cast<array*>(tail_mask_h);
    if (eik.dtype() != bfloat16 || eik.ndim() != 2 || eik.shape(0) < 1 ||
        eik.shape(0) > 32 || eik.shape(1) != 128 || eks.dtype() != int32 ||
        eks.ndim() != 2 || eks.shape(0) != eik.shape(0) ||
        eks.shape(1) != 4 || reid.dtype() != int32 || reid.ndim() != 2 ||
        reid.shape(0) != T_tot || reid.shape(1) != 4 ||
        rcnt.dtype() != int32 || rcnt.ndim() != 1 ||
        rcnt.shape(0) != T_tot ||
        (tlm.dtype() != uint32 && tlm.dtype() != int32) || tlm.ndim() != 1 ||
        tlm.shape(0) != T_tot) {
      return false;
    }
    inputs.push_back(eik);
    inputs.push_back(eks);
    inputs.push_back(reid);
    inputs.push_back(rcnt);
    inputs.push_back(tlm);
  }

  auto prim = std::make_shared<Qwen4PagedQsaAttentionBatchCuda>(
      default_stream(Device::gpu),
      num_lanes,
      max_pages,
      mask_mode,
      scale,
      top_k_blocks,
      all_dense,
      has_iw,
      iq_is_qhd,
      has_tree_extra,
      is_nvfp4,
      idx_fp8,
      export_blocks);
  if (!export_blocks) {
    auto result = array(q.shape(), bfloat16, std::move(prim), std::move(inputs));
    *out_attn = reinterpret_cast<mlx_array*>(new array(std::move(result)));
    return true;
  }

  auto outputs = array::make_arrays(
      {q.shape(), Shape{T_tot, top_k_blocks}, Shape{T_tot}, Shape{T_tot}},
      {bfloat16, int32, int32, int32},
      std::move(prim),
      std::move(inputs));
  auto a0 = std::make_unique<array>(std::move(outputs[0]));
  auto a1 = std::make_unique<array>(std::move(outputs[1]));
  auto a2 = std::make_unique<array>(std::move(outputs[2]));
  auto a3 = std::make_unique<array>(std::move(outputs[3]));
  *out_attn = reinterpret_cast<mlx_array*>(a0.release());
  *out_block_ids = reinterpret_cast<mlx_array*>(a1.release());
  *out_num_selected = reinterpret_cast<mlx_array*>(a2.release());
  *out_row_is_dense = reinterpret_cast<mlx_array*>(a3.release());
  return true;
}

extern "C" mlx_array* mlx_qwen4_paged_qsa_attention_batch_cuda(
    mlx_array* q_h,
    mlx_array* iq_h,
    mlx_array* iw_h,
    mlx_array* k_pool_h,
    mlx_array* v_pool_h,
    mlx_array* k_scales_h,
    mlx_array* v_scales_h,
    mlx_array* index_pool_h,
    mlx_array* block_table_h,
    mlx_array* row_to_lane_h,
    mlx_array* query_ends_h,
    mlx_array* lane_num_blocks_h,
    mlx_array* tree_mask_h,
    mlx_array* lane_tree_base_pos_h,
    mlx_array* lane_tree_len_h,
    float scale,
    int32_t top_k_blocks,
    mlx_array* extra_index_keys_h,
    mlx_array* extra_kv_slots_h,
    mlx_array* row_extra_ids_h,
    mlx_array* row_extra_cnt_h,
    mlx_array* tail_mask_h) {
  try {
    mlx_array* out_attn = nullptr;
    if (!paged_qsa_attention_batch_cuda_impl(
            q_h, iq_h, iw_h, k_pool_h, v_pool_h, k_scales_h, v_scales_h,
            index_pool_h, block_table_h, row_to_lane_h, query_ends_h,
            lane_num_blocks_h, tree_mask_h, lane_tree_base_pos_h,
            lane_tree_len_h, scale, top_k_blocks, extra_index_keys_h,
            extra_kv_slots_h, row_extra_ids_h, row_extra_cnt_h, tail_mask_h,
            /*export_blocks=*/false, &out_attn, nullptr, nullptr, nullptr)) {
      return nullptr;
    }
    return out_attn;
  } catch (const std::exception& e) {
    std::fprintf(
        stderr, "mlx_qwen4_paged_qsa_attention_batch_cuda: %s\n", e.what());
    return nullptr;
  }
}

extern "C" bool mlx_qwen4_paged_qsa_attention_batch_with_blocks_cuda(
    mlx_array* q_h,
    mlx_array* iq_h,
    mlx_array* iw_h,
    mlx_array* k_pool_h,
    mlx_array* v_pool_h,
    mlx_array* k_scales_h,
    mlx_array* v_scales_h,
    mlx_array* index_pool_h,
    mlx_array* block_table_h,
    mlx_array* row_to_lane_h,
    mlx_array* query_ends_h,
    mlx_array* lane_num_blocks_h,
    mlx_array* tree_mask_h,
    mlx_array* lane_tree_base_pos_h,
    mlx_array* lane_tree_len_h,
    float scale,
    int32_t top_k_blocks,
    mlx_array* extra_index_keys_h,
    mlx_array* extra_kv_slots_h,
    mlx_array* row_extra_ids_h,
    mlx_array* row_extra_cnt_h,
    mlx_array* tail_mask_h,
    mlx_array** out_attn,
    mlx_array** out_block_ids,
    mlx_array** out_num_selected,
    mlx_array** out_row_is_dense) {
  if (out_attn) *out_attn = nullptr;
  if (out_block_ids) *out_block_ids = nullptr;
  if (out_num_selected) *out_num_selected = nullptr;
  if (out_row_is_dense) *out_row_is_dense = nullptr;
  try {
    return paged_qsa_attention_batch_cuda_impl(
        q_h, iq_h, iw_h, k_pool_h, v_pool_h, k_scales_h, v_scales_h,
        index_pool_h, block_table_h, row_to_lane_h, query_ends_h,
        lane_num_blocks_h, tree_mask_h, lane_tree_base_pos_h,
        lane_tree_len_h, scale, top_k_blocks, extra_index_keys_h,
        extra_kv_slots_h, row_extra_ids_h, row_extra_cnt_h, tail_mask_h,
        /*export_blocks=*/true, out_attn, out_block_ids, out_num_selected,
        out_row_is_dense);
  } catch (const std::exception& e) {
    std::fprintf(
        stderr,
        "mlx_qwen4_paged_qsa_attention_batch_with_blocks_cuda: %s\n",
        e.what());
    return false;
  }
}

extern "C" bool mlx_qwen4_gather_pages_cuda(
    mlx_array* keys_h,
    mlx_array* values_h,
    mlx_array* key_scales_h,
    mlx_array* value_scales_h,
    mlx_array* slots_h,
    int32_t heads,
    int32_t dim,
    int32_t block_size,
    mlx_array** out_keys,
    mlx_array** out_values) {
  if (out_keys) *out_keys = nullptr;
  if (out_values) *out_values = nullptr;
  try {
    using namespace mlx::core;
    using namespace mlx::core::qwen4_ops;
    if (!keys_h || !values_h || !slots_h || !out_keys || !out_values ||
        default_device() != Device::gpu || heads <= 0 || dim <= 0 ||
        block_size <= 0) {
      return false;
    }
    const auto& kp = *reinterpret_cast<array*>(keys_h);
    const auto& vp = *reinterpret_cast<array*>(values_h);
    const auto& slots = *reinterpret_cast<array*>(slots_h);
    if (kp.ndim() != 4 || vp.ndim() != 4 || kp.shape() != vp.shape() ||
        kp.dtype() != vp.dtype() || kp.shape(0) < 1 || kp.shape(1) != heads ||
        kp.shape(2) != block_size || slots.ndim() != 1 ||
        slots.dtype() != int32) {
      return false;
    }
    int cache_mode = -1;
    if (kp.dtype() == bfloat16 && kp.shape(3) == dim) {
      cache_mode = 0;
    } else if (kp.dtype() == int8 && kp.shape(3) == dim) {
      cache_mode = 1;
    } else if (kp.dtype() == uint8 && (dim % 16) == 0 && kp.shape(3) == dim / 2) {
      cache_mode = 2;
    } else {
      return false;
    }
    std::vector<array> inputs{kp, vp, slots};
    if (cache_mode == 1) {
      if (!key_scales_h || !value_scales_h) return false;
      const auto& ks = *reinterpret_cast<array*>(key_scales_h);
      const auto& vs = *reinterpret_cast<array*>(value_scales_h);
      if (!is_int8_scales_valid(kp, ks, vs)) return false;
      inputs.push_back(ks);
      inputs.push_back(vs);
    } else if (cache_mode == 2) {
      if (!key_scales_h || !value_scales_h) return false;
      const auto& ks = *reinterpret_cast<array*>(key_scales_h);
      const auto& vs = *reinterpret_cast<array*>(value_scales_h);
      if (!is_nvfp4_scales_valid(kp, ks, vs, dim)) return false;
      inputs.push_back(ks);
      inputs.push_back(vs);
    }

    const int N = slots.shape(0);
    auto stream = default_stream(Device::gpu);
    auto outputs = array::make_arrays(
        {Shape{1, heads, N, dim}, Shape{1, heads, N, dim}},
        {bfloat16, bfloat16},
        std::make_shared<Qwen4GatherPagesCuda>(
            stream, heads, dim, block_size, cache_mode),
        std::move(inputs));
    *out_keys = reinterpret_cast<mlx_array*>(new array(std::move(outputs[0])));
    *out_values = reinterpret_cast<mlx_array*>(new array(std::move(outputs[1])));
    return true;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "mlx_qwen4_gather_pages_cuda: %s\n", e.what());
    return false;
  }
}

extern "C" bool mlx_qwen4_gather_window_cuda(
    mlx_array* keys_h,
    mlx_array* values_h,
    mlx_array* key_scales_h,
    mlx_array* value_scales_h,
    mlx_array* table_h,
    mlx_array* tokens_h,
    mlx_array* fresh_k_h,
    mlx_array* fresh_v_h,
    int32_t base,
    int32_t block_size,
    mlx_array** out_keys,
    mlx_array** out_values) {
  if (out_keys) *out_keys = nullptr;
  if (out_values) *out_values = nullptr;
  try {
    using namespace mlx::core;
    using namespace mlx::core::qwen4_ops;
    if (!keys_h || !values_h || !table_h || !tokens_h || !fresh_k_h ||
        !fresh_v_h || !out_keys || !out_values ||
        default_device() != Device::gpu || base < 0 || block_size <= 0) {
      return false;
    }
    const auto& kp = *reinterpret_cast<array*>(keys_h);
    const auto& vp = *reinterpret_cast<array*>(values_h);
    const auto& table = *reinterpret_cast<array*>(table_h);
    const auto& tokens = *reinterpret_cast<array*>(tokens_h);
    const auto& fk = *reinterpret_cast<array*>(fresh_k_h);
    const auto& fv = *reinterpret_cast<array*>(fresh_v_h);

    if (kp.ndim() != 4 || vp.ndim() != 4 || kp.shape() != vp.shape() ||
        kp.dtype() != vp.dtype() || kp.shape(0) < 1 || kp.shape(1) < 1 ||
        kp.shape(2) != block_size || kp.shape(3) < 1 ||
        table.ndim() != 1 || table.dtype() != int32 ||
        tokens.ndim() != 1 || tokens.dtype() != int32 ||
        fk.ndim() != 4 || fv.ndim() != 4 || fk.shape() != fv.shape() ||
        fk.dtype() != bfloat16 || fv.dtype() != bfloat16 ||
        fk.shape(0) != 1 || fk.shape(1) != kp.shape(1) || fk.shape(3) < 1) {
      return false;
    }
    const int heads = kp.shape(1);
    const int dim = fk.shape(3);
    int cache_mode = -1;
    if (kp.dtype() == bfloat16 && kp.shape(3) == dim) {
      cache_mode = 0;
    } else if (kp.dtype() == int8 && kp.shape(3) == dim) {
      cache_mode = 1;
    } else if (kp.dtype() == uint8 && (dim % 16) == 0 && kp.shape(3) == dim / 2) {
      cache_mode = 2;
    } else {
      return false;
    }
    std::vector<array> inputs{kp, vp, table, tokens, fk, fv};
    if (cache_mode == 1) {
      if (!key_scales_h || !value_scales_h) return false;
      const auto& ks = *reinterpret_cast<array*>(key_scales_h);
      const auto& vs = *reinterpret_cast<array*>(value_scales_h);
      if (!is_int8_scales_valid(kp, ks, vs)) return false;
      inputs.push_back(ks);
      inputs.push_back(vs);
    } else if (cache_mode == 2) {
      if (!key_scales_h || !value_scales_h) return false;
      const auto& ks = *reinterpret_cast<array*>(key_scales_h);
      const auto& vs = *reinterpret_cast<array*>(value_scales_h);
      if (!is_nvfp4_scales_valid(kp, ks, vs, dim)) return false;
      inputs.push_back(ks);
      inputs.push_back(vs);
    }

    const int N = tokens.shape(0);
    auto stream = default_stream(Device::gpu);
    auto outputs = array::make_arrays(
        {Shape{1, heads, N, dim}, Shape{1, heads, N, dim}},
        {bfloat16, bfloat16},
        std::make_shared<Qwen4GatherWindowCuda>(
            stream, heads, dim, base, block_size, cache_mode),
        std::move(inputs));
    *out_keys = reinterpret_cast<mlx_array*>(new array(std::move(outputs[0])));
    *out_values = reinterpret_cast<mlx_array*>(new array(std::move(outputs[1])));
    return true;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "mlx_qwen4_gather_window_cuda: %s\n", e.what());
    return false;
  }
}

extern "C" bool mlx_qwen4_paged_kv_compact_rows_cuda(
    mlx_array* k_pool_h,
    mlx_array* v_pool_h,
    mlx_array* k_scales_h,
    mlx_array* v_scales_h,
    mlx_array* src_slots_h,
    mlx_array* dst_slots_h,
    int32_t keep,
    mlx_array** out_k_pool,
    mlx_array** out_v_pool,
    mlx_array** out_k_scales,
    mlx_array** out_v_scales) {
  if (out_k_pool) *out_k_pool = nullptr;
  if (out_v_pool) *out_v_pool = nullptr;
  if (out_k_scales) *out_k_scales = nullptr;
  if (out_v_scales) *out_v_scales = nullptr;
  try {
    using namespace mlx::core;
    using namespace mlx::core::qwen4_ops;
    if (!k_pool_h || !v_pool_h || !src_slots_h || !dst_slots_h ||
        !out_k_pool || !out_v_pool || default_device() != Device::gpu ||
        keep < 0 || keep > 16) {
      return false;
    }
    const auto& kp = *reinterpret_cast<array*>(k_pool_h);
    const auto& vp = *reinterpret_cast<array*>(v_pool_h);
    const auto& src = *reinterpret_cast<array*>(src_slots_h);
    const auto& dst = *reinterpret_cast<array*>(dst_slots_h);

    const bool is_nvfp4 = (kp.dtype() == uint8);
    const bool pool_dtype_ok = is_nvfp4
        ? (kp.dtype() == uint8 && vp.dtype() == uint8)
        : (kp.dtype() == bfloat16 && vp.dtype() == bfloat16);
    if (!pool_dtype_ok || kp.ndim() != 4 || vp.ndim() != 4 ||
        kp.shape() != vp.shape() || !kp.flags().row_contiguous ||
        !vp.flags().row_contiguous || kp.shape(0) < 1 || kp.shape(1) < 1 ||
        kp.shape(2) < 1 || kp.shape(3) < 1 || src.ndim() != 1 ||
        dst.ndim() != 1 || src.dtype() != int32 || dst.dtype() != int32 ||
        src.shape(0) < keep || dst.shape(0) < keep) {
      return false;
    }

    auto stream = default_stream(Device::gpu);
    if (is_nvfp4) {
      if (!k_scales_h || !v_scales_h || !out_k_scales || !out_v_scales ||
          (kp.shape(3) % 8) != 0) {
        return false;
      }
      const auto& ks = *reinterpret_cast<array*>(k_scales_h);
      const auto& vs = *reinterpret_cast<array*>(v_scales_h);
      const int logical_dim = kp.shape(3) * 2;
      if (!is_nvfp4_scales_valid(kp, ks, vs, logical_dim)) {
        return false;
      }
      auto outputs = array::make_arrays(
          {kp.shape(), vp.shape(), ks.shape(), vs.shape()},
          {uint8, uint8, uint8, uint8},
          std::make_shared<Qwen4PagedKvCompactRowsCuda>(
              stream, keep, /*is_nvfp4=*/true),
          {kp, vp, ks, vs, src, dst});
      *out_k_pool = reinterpret_cast<mlx_array*>(new array(std::move(outputs[0])));
      *out_v_pool = reinterpret_cast<mlx_array*>(new array(std::move(outputs[1])));
      *out_k_scales =
          reinterpret_cast<mlx_array*>(new array(std::move(outputs[2])));
      *out_v_scales =
          reinterpret_cast<mlx_array*>(new array(std::move(outputs[3])));
      return true;
    }

    auto outputs = array::make_arrays(
        {kp.shape(), vp.shape()},
        {bfloat16, bfloat16},
        std::make_shared<Qwen4PagedKvCompactRowsCuda>(
            stream, keep, /*is_nvfp4=*/false),
        {kp, vp, src, dst});
    *out_k_pool = reinterpret_cast<mlx_array*>(new array(std::move(outputs[0])));
    *out_v_pool = reinterpret_cast<mlx_array*>(new array(std::move(outputs[1])));
    return true;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "mlx_qwen4_paged_kv_compact_rows_cuda: %s\n", e.what());
    return false;
  }
}

extern "C" bool mlx_qwen4_paged_kv_compact_rows_batch_cuda(
    mlx_array* k_pool_h,
    mlx_array* v_pool_h,
    mlx_array* k_scales_h,
    mlx_array* v_scales_h,
    mlx_array* src_slots_h,
    mlx_array* dst_slots_h,
    const int32_t* lane_offsets,
    int32_t num_lanes,
    mlx_array** out_k_pool,
    mlx_array** out_v_pool,
    mlx_array** out_k_scales,
    mlx_array** out_v_scales) {
  if (out_k_pool) *out_k_pool = nullptr;
  if (out_v_pool) *out_v_pool = nullptr;
  if (out_k_scales) *out_k_scales = nullptr;
  if (out_v_scales) *out_v_scales = nullptr;
  try {
    using namespace mlx::core;
    using namespace mlx::core::qwen4_ops;
    if (!k_pool_h || !v_pool_h || !src_slots_h || !dst_slots_h ||
        !lane_offsets || num_lanes < 1 || num_lanes > 16 ||
        !out_k_pool || !out_v_pool ||
        default_device() != Device::gpu) {
      return false;
    }
    const auto& kp = *reinterpret_cast<array*>(k_pool_h);
    const auto& vp = *reinterpret_cast<array*>(v_pool_h);
    const auto& src = *reinterpret_cast<array*>(src_slots_h);
    const auto& dst = *reinterpret_cast<array*>(dst_slots_h);

    const bool is_nvfp4 = (kp.dtype() == uint8);
    const bool pool_dtype_ok = is_nvfp4
        ? (kp.dtype() == uint8 && vp.dtype() == uint8)
        : (kp.dtype() == bfloat16 && vp.dtype() == bfloat16);
    if (!pool_dtype_ok || kp.ndim() != 4 || vp.ndim() != 4 ||
        kp.shape() != vp.shape() || !kp.flags().row_contiguous ||
        !vp.flags().row_contiguous || kp.shape(0) < 1 || kp.shape(1) < 1 ||
        kp.shape(2) < 1 || kp.shape(3) < 1 || src.ndim() != 1 ||
        dst.ndim() != 1 || src.dtype() != int32 || dst.dtype() != int32 ||
        src.shape(0) != dst.shape(0)) {
      return false;
    }
    if (lane_offsets[0] != 0) {
      return false;
    }
    LaneCompactOffsets host_offsets{};
    host_offsets.off[0] = 0;
    for (int l = 0; l < num_lanes; ++l) {
      const int32_t a = lane_offsets[l];
      const int32_t b = lane_offsets[l + 1];
      if (b < a || (b - a) > 16) {
        return false;
      }
      host_offsets.off[l + 1] = b;
    }
    if (static_cast<int64_t>(host_offsets.off[num_lanes]) >
        static_cast<int64_t>(src.shape(0))) {
      return false;
    }

    auto stream = default_stream(Device::gpu);
    if (is_nvfp4) {
      if (!k_scales_h || !v_scales_h || !out_k_scales || !out_v_scales ||
          (kp.shape(3) % 8) != 0) {
        return false;
      }
      const auto& ks = *reinterpret_cast<array*>(k_scales_h);
      const auto& vs = *reinterpret_cast<array*>(v_scales_h);
      const int logical_dim = kp.shape(3) * 2;
      if (!is_nvfp4_scales_valid(kp, ks, vs, logical_dim) ||
          !ks.flags().row_contiguous || !vs.flags().row_contiguous) {
        return false;
      }
      auto outputs = array::make_arrays(
          {kp.shape(), vp.shape(), ks.shape(), vs.shape()},
          {uint8, uint8, uint8, uint8},
          std::make_shared<Qwen4PagedKvCompactRowsBatchCuda>(
              stream, num_lanes, host_offsets, /*is_nvfp4=*/true),
          {kp, vp, ks, vs, src, dst});
      *out_k_pool = reinterpret_cast<mlx_array*>(new array(std::move(outputs[0])));
      *out_v_pool = reinterpret_cast<mlx_array*>(new array(std::move(outputs[1])));
      *out_k_scales =
          reinterpret_cast<mlx_array*>(new array(std::move(outputs[2])));
      *out_v_scales =
          reinterpret_cast<mlx_array*>(new array(std::move(outputs[3])));
      return true;
    }

    if (k_scales_h != nullptr || v_scales_h != nullptr) {
      return false;
    }
    auto outputs = array::make_arrays(
        {kp.shape(), vp.shape()},
        {bfloat16, bfloat16},
        std::make_shared<Qwen4PagedKvCompactRowsBatchCuda>(
            stream, num_lanes, host_offsets, /*is_nvfp4=*/false),
        {kp, vp, src, dst});
    *out_k_pool = reinterpret_cast<mlx_array*>(new array(std::move(outputs[0])));
    *out_v_pool = reinterpret_cast<mlx_array*>(new array(std::move(outputs[1])));
    return true;
  } catch (const std::exception& e) {
    std::fprintf(
        stderr, "mlx_qwen4_paged_kv_compact_rows_batch_cuda: %s\n", e.what());
    return false;
  }
}

extern "C" mlx_array* mlx_qwen4_build_archive_gather_idx_cuda(
    mlx_array* block_ids_h,
    mlx_array* num_selected_h,
    mlx_array* row_is_dense_h,
    int32_t row_idx,
    int64_t archive_start,
    int64_t archive_end,
    int64_t archive_cap,
    int32_t window_rows,
    int32_t max_blocks,
    int32_t min_blocks) {
  try {
    using namespace mlx::core;
    using namespace mlx::core::qwen4_ops;
    if (!block_ids_h || !num_selected_h || !row_is_dense_h ||
        default_device() != Device::gpu || archive_start < 0 ||
        archive_end <= archive_start || archive_cap <= 0 ||
        archive_cap > static_cast<int64_t>(std::numeric_limits<int32_t>::max()) ||
        window_rows <= 0 ||
        archive_end < static_cast<int64_t>(window_rows) ||
        max_blocks < 0 || max_blocks > 512 || min_blocks < 0) {
      return nullptr;
    }
    const auto& block_ids = *reinterpret_cast<array*>(block_ids_h);
    const auto& num_selected = *reinterpret_cast<array*>(num_selected_h);
    const auto& row_is_dense = *reinterpret_cast<array*>(row_is_dense_h);

    if (block_ids.dtype() != int32 || num_selected.dtype() != int32 ||
        row_is_dense.dtype() != int32 || block_ids.ndim() != 2 ||
        num_selected.ndim() != 1 || row_is_dense.ndim() != 1) {
      return nullptr;
    }
    const int T_tot = block_ids.shape(0);
    const int cols = block_ids.shape(1);
    if (T_tot < 1 || cols < 1 || cols > 512 ||
        num_selected.shape(0) != T_tot || row_is_dense.shape(0) != T_tot ||
        row_idx < 0 || row_idx >= T_tot) {
      return nullptr;
    }

    auto result = array(
        Shape{window_rows},
        int32,
        std::make_shared<Qwen4BuildArchiveGatherIdxCuda>(
            default_stream(Device::gpu),
            row_idx,
            archive_start,
            archive_end,
            archive_cap,
            window_rows,
            max_blocks,
            min_blocks),
        {block_ids, num_selected, row_is_dense});
    return reinterpret_cast<mlx_array*>(new array(std::move(result)));
  } catch (const std::exception& e) {
    std::fprintf(
        stderr, "mlx_qwen4_build_archive_gather_idx_cuda: %s\n", e.what());
    return nullptr;
  }
}

extern "C" bool mlx_qwen4_ssd_kv_index_select_cuda(
    mlx_array* iq_h,
    mlx_array* iw_h,
    mlx_array* index_pool_h,
    mlx_array* resident_bits_h,
    int32_t base_pos,
    int32_t num_index_blocks,
    int32_t top_k_blocks,
    bool idx_fp8,
    float residency_bonus,
    mlx_array** out_sel_a,
    mlx_array** out_sel_b) {
  if (out_sel_a) *out_sel_a = nullptr;
  if (out_sel_b) *out_sel_b = nullptr;
  try {
    using namespace mlx::core;
    using namespace mlx::core::qwen4_ops;
    const bool dual = (resident_bits_h != nullptr);
    if (!iq_h || !index_pool_h || !out_sel_a || (dual && !out_sel_b) ||
        default_device() != Device::gpu || base_pos < 0 ||
        num_index_blocks < 0 || top_k_blocks < 1 || top_k_blocks > 512 ||
        !std::isfinite(residency_bonus) || residency_bonus < 0.0f) {
      return false;
    }
    const auto& iq = *reinterpret_cast<array*>(iq_h);
    const auto& ip = *reinterpret_cast<array*>(index_pool_h);

    int Q_len = 0;
    bool iq_is_qhd = false;
    if (!parse_ssd_iq_layout(iq, Q_len, iq_is_qhd)) {
      return false;
    }
    bool actual_fp8 = false;
    int index_cap_blocks = 0;
    if (!parse_ssd_index_pool(ip, actual_fp8, index_cap_blocks) ||
        actual_fp8 != idx_fp8) {
      return false;
    }

    std::vector<array> inputs{iq, ip};
    bool has_iw = false;
    if (iw_h != nullptr) {
      const auto& iw = *reinterpret_cast<array*>(iw_h);
      if (!validate_iw_layout(iw, Q_len)) return false;
      inputs.push_back(iw);
      has_iw = true;
    }
    if (dual) {
      const auto& rb = *reinterpret_cast<array*>(resident_bits_h);
      int res_words = 0;
      if (!validate_resident_bits(rb, res_words)) return false;
      inputs.push_back(rb);
    }

    auto stream = default_stream(Device::gpu);
    std::vector<Shape> out_shapes = dual
        ? std::vector<Shape>{Shape{Q_len, top_k_blocks}, Shape{Q_len, top_k_blocks}}
        : std::vector<Shape>{Shape{Q_len, top_k_blocks}};
    std::vector<Dtype> out_dtypes = dual
        ? std::vector<Dtype>{int32, int32}
        : std::vector<Dtype>{int32};
    auto outputs = array::make_arrays(
        std::move(out_shapes),
        std::move(out_dtypes),
        std::make_shared<Qwen4SsdKvIndexSelectCuda>(
            stream, base_pos, num_index_blocks, top_k_blocks, has_iw,
            iq_is_qhd, idx_fp8, dual, residency_bonus),
        std::move(inputs));
    *out_sel_a = reinterpret_cast<mlx_array*>(new array(std::move(outputs[0])));
    if (dual) {
      *out_sel_b = reinterpret_cast<mlx_array*>(new array(std::move(outputs[1])));
    }
    return true;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "mlx_qwen4_ssd_kv_index_select_cuda: %s\n", e.what());
    return false;
  }
}

extern "C" mlx_array* mlx_qwen4_ssd_kv_prefill_cuda(
    mlx_array* q_h,
    mlx_array* iq_h,
    mlx_array* iw_h,
    mlx_array* k_pool_h,
    mlx_array* v_pool_h,
    mlx_array* k_scales_h,
    mlx_array* v_scales_h,
    mlx_array* index_pool_h,
    mlx_array* block_table_h,
    mlx_array* preselected_block_ids_h,
    int32_t sel_row_offset,
    int32_t base_pos,
    int32_t num_index_blocks,
    float scale,
    int32_t top_k_blocks,
    mlx_array* qg_h) {
  try {
    using namespace mlx::core;
    using namespace mlx::core::qwen4_ops;
    if (!q_h || !k_pool_h || !v_pool_h || !block_table_h ||
        default_device() != Device::gpu || base_pos < 0 || sel_row_offset < 0 ||
        !std::isfinite(scale) || top_k_blocks < 1 || top_k_blocks > 512) {
      return nullptr;
    }
    const auto& q = *reinterpret_cast<array*>(q_h);
    const auto& kp = *reinterpret_cast<array*>(k_pool_h);
    const auto& vp = *reinterpret_cast<array*>(v_pool_h);
    const auto& bt = *reinterpret_cast<array*>(block_table_h);

    const bool is_nvfp4 = (kp.dtype() == uint8);
    const bool pool_dtype_ok = is_nvfp4
        ? (kp.dtype() == uint8 && vp.dtype() == uint8)
        : (kp.dtype() == bfloat16 && vp.dtype() == bfloat16);
    if (q.dtype() != bfloat16 || !pool_dtype_ok || bt.dtype() != int32) {
      return nullptr;
    }
    const int expected_pool_d = is_nvfp4 ? 128 : 256;
    if (q.ndim() != 4 || q.shape(0) != 1 || q.shape(2) < 1 ||
        q.shape(3) != 256 || kp.ndim() != 4 || vp.ndim() != 4 ||
        kp.shape() != vp.shape() || kp.shape(0) < 1 || kp.shape(1) < 1 ||
        kp.shape(2) != 4 || kp.shape(3) != expected_pool_d) {
      return nullptr;
    }
    const int Hq = q.shape(1);
    const int Q_len = q.shape(2);
    const int Hkv = kp.shape(1);
    if (Hq % Hkv != 0) return nullptr;
    const int gqa = Hq / Hkv;
    if (gqa < 1 || gqa > 16) return nullptr;

    if (!((bt.ndim() == 1 && bt.shape(0) >= 1) ||
          (bt.ndim() == 2 && bt.shape(0) == 1 && bt.shape(1) >= 1))) {
      return nullptr;
    }

    const int K_len = base_pos + Q_len;
    const int eff_nb = (num_index_blocks < 0) ? (K_len >> 2) : num_index_blocks;
    const bool has_preselected = (preselected_block_ids_h != nullptr);
    const bool sparse_mode = has_preselected ||
        ((K_len > top_k_blocks * 4) && (eff_nb > top_k_blocks));

    std::vector<array> inputs{q, kp, vp, bt};
    if (is_nvfp4) {
      if (!k_scales_h || !v_scales_h) return nullptr;
      const auto& ks = *reinterpret_cast<array*>(k_scales_h);
      const auto& vs = *reinterpret_cast<array*>(v_scales_h);
      if (!is_nvfp4_scales_valid(kp, ks, vs, 256)) return nullptr;
      inputs.push_back(ks);
      inputs.push_back(vs);
    } else if (k_scales_h != nullptr || v_scales_h != nullptr) {
      return nullptr;
    }

    bool has_gate = false;
    if (qg_h != nullptr) {
      const auto& qg = *reinterpret_cast<array*>(qg_h);
      if (qg.dtype() != bfloat16 || qg.ndim() != 4 || qg.shape(0) != 1 ||
          qg.shape(1) != Q_len || qg.shape(2) != Hq || qg.shape(3) != 512) {
        return nullptr;
      }
      inputs.push_back(qg);
      has_gate = true;
    }

    bool has_iw = false;
    bool iq_is_qhd = false;
    bool idx_fp8 = false;
    if (has_preselected) {
      const auto& presel = *reinterpret_cast<array*>(preselected_block_ids_h);
      if (presel.dtype() != int32 || presel.ndim() != 2 ||
          presel.shape(1) < 1 || presel.shape(1) > 512 ||
          static_cast<int64_t>(sel_row_offset) + static_cast<int64_t>(Q_len) >
              static_cast<int64_t>(presel.shape(0))) {
        return nullptr;
      }
      inputs.push_back(presel);
    } else if (sparse_mode) {
      if (!iq_h || !index_pool_h) return nullptr;
      const auto& iq = *reinterpret_cast<array*>(iq_h);
      const auto& ip = *reinterpret_cast<array*>(index_pool_h);
      int iq_q_len = 0;
      int index_cap_blocks = 0;
      if (!parse_ssd_iq_layout(iq, iq_q_len, iq_is_qhd) || iq_q_len != Q_len ||
          !parse_ssd_index_pool(ip, idx_fp8, index_cap_blocks)) {
        return nullptr;
      }
      inputs.push_back(iq);
      inputs.push_back(ip);
      if (iw_h != nullptr) {
        const auto& iw = *reinterpret_cast<array*>(iw_h);
        if (!validate_iw_layout(iw, Q_len)) return nullptr;
        inputs.push_back(iw);
        has_iw = true;
      }
    }

    Shape out_shape = has_gate ? Shape{1, Q_len, Hq * 256} : q.shape();
    auto result = array(
        std::move(out_shape),
        bfloat16,
        std::make_shared<Qwen4SsdKvPrefillCuda>(
            default_stream(Device::gpu),
            base_pos,
            eff_nb,
            scale,
            top_k_blocks,
            sel_row_offset,
            sparse_mode,
            has_preselected,
            has_iw,
            iq_is_qhd,
            is_nvfp4,
            idx_fp8,
            has_gate),
        std::move(inputs));
    return reinterpret_cast<mlx_array*>(new array(std::move(result)));
  } catch (const std::exception& e) {
    std::fprintf(stderr, "mlx_qwen4_ssd_kv_prefill_cuda: %s\n", e.what());
    return nullptr;
  }
}

extern "C" bool mlx_qwen4_ssd_kv_attention_batch_cuda(
    mlx_array* q_h,
    mlx_array* iq_h,
    mlx_array* iw_h,
    mlx_array* k_pool_h,
    mlx_array* v_pool_h,
    mlx_array* k_scales_h,
    mlx_array* v_scales_h,
    mlx_array* index_pool_h,
    mlx_array* block_table_h,
    mlx_array* query_ends_h,
    mlx_array* preselected_block_ids_h,
    mlx_array* resident_bits_h,
    int32_t num_index_blocks,
    float scale,
    int32_t top_k_blocks,
    float residency_bonus,
    mlx_array** out_attn,
    mlx_array** out_sel_next) {
  if (out_attn) *out_attn = nullptr;
  if (out_sel_next) *out_sel_next = nullptr;
  try {
    using namespace mlx::core;
    using namespace mlx::core::qwen4_ops;
    const bool has_presel = (preselected_block_ids_h != nullptr);
    const bool has_res = (resident_bits_h != nullptr);
    if (!q_h || !k_pool_h || !v_pool_h || !block_table_h || !query_ends_h ||
        !out_attn || (has_presel && has_res) || (has_res && !out_sel_next) ||
        default_device() != Device::gpu || num_index_blocks < 0 ||
        !std::isfinite(scale) || top_k_blocks < 1 || top_k_blocks > 512 ||
        !std::isfinite(residency_bonus) || residency_bonus < 0.0f) {
      return false;
    }
    const auto& q = *reinterpret_cast<array*>(q_h);
    const auto& kp = *reinterpret_cast<array*>(k_pool_h);
    const auto& vp = *reinterpret_cast<array*>(v_pool_h);
    const auto& bt = *reinterpret_cast<array*>(block_table_h);
    const auto& qends = *reinterpret_cast<array*>(query_ends_h);

    const bool is_nvfp4 = (kp.dtype() == uint8);
    const bool pool_dtype_ok = is_nvfp4
        ? (kp.dtype() == uint8 && vp.dtype() == uint8)
        : (kp.dtype() == bfloat16 && vp.dtype() == bfloat16);
    if (q.dtype() != bfloat16 || !pool_dtype_ok || bt.dtype() != int32 ||
        qends.dtype() != int32) {
      return false;
    }
    const int expected_pool_d = is_nvfp4 ? 128 : 256;
    if (q.ndim() != 4 || q.shape(0) != 1 || q.shape(2) < 1 ||
        q.shape(2) > 32 || q.shape(3) != 256 || kp.ndim() != 4 ||
        vp.ndim() != 4 || kp.shape() != vp.shape() || kp.shape(0) < 1 ||
        kp.shape(1) < 1 || kp.shape(2) != 4 ||
        kp.shape(3) != expected_pool_d) {
      return false;
    }
    const int Hq = q.shape(1);
    const int T_tot = q.shape(2);
    const int Hkv = kp.shape(1);
    if (Hq % Hkv != 0) return false;
    const int gqa = Hq / Hkv;
    if (gqa < 1 || gqa > 16) return false;

    if (!((bt.ndim() == 1 && bt.shape(0) >= 1) ||
          (bt.ndim() == 2 && bt.shape(0) == 1 && bt.shape(1) >= 1))) {
      return false;
    }
    if (qends.ndim() != 1 || qends.shape(0) != T_tot) {
      return false;
    }

    int mode = Qwen4SsdKvAttentionBatchCuda::kModeDense;
    if (has_res) {
      mode = Qwen4SsdKvAttentionBatchCuda::kModeDual;
    } else if (has_presel) {
      mode = Qwen4SsdKvAttentionBatchCuda::kModePreselected;
    } else if (iq_h != nullptr && index_pool_h != nullptr &&
               num_index_blocks > top_k_blocks) {
      mode = Qwen4SsdKvAttentionBatchCuda::kModeInlineSparse;
    }

    std::vector<array> inputs{q, kp, vp, bt, qends};
    if (is_nvfp4) {
      if (!k_scales_h || !v_scales_h) return false;
      const auto& ks = *reinterpret_cast<array*>(k_scales_h);
      const auto& vs = *reinterpret_cast<array*>(v_scales_h);
      if (!is_nvfp4_scales_valid(kp, ks, vs, 256)) return false;
      inputs.push_back(ks);
      inputs.push_back(vs);
    } else if (k_scales_h != nullptr || v_scales_h != nullptr) {
      return false;
    }

    bool has_iw = false;
    bool iq_is_qhd = true;
    bool idx_fp8 = false;
    if (mode == Qwen4SsdKvAttentionBatchCuda::kModePreselected) {
      const auto& presel = *reinterpret_cast<array*>(preselected_block_ids_h);
      if (presel.dtype() != int32) return false;
      if (presel.ndim() == 2) {
        if (presel.shape(0) != T_tot || presel.shape(1) < 1 ||
            presel.shape(1) > 512) {
          return false;
        }
      } else if (presel.ndim() == 1) {
        if (T_tot != 1 || presel.shape(0) < 1 || presel.shape(0) > 512) {
          return false;
        }
      } else {
        return false;
      }
      inputs.push_back(presel);
    } else if (mode == Qwen4SsdKvAttentionBatchCuda::kModeInlineSparse ||
               mode == Qwen4SsdKvAttentionBatchCuda::kModeDual) {
      if (!iq_h || !index_pool_h) return false;
      const auto& iq = *reinterpret_cast<array*>(iq_h);
      const auto& ip = *reinterpret_cast<array*>(index_pool_h);
      int iq_t = 0;
      int index_cap_blocks = 0;
      if (!parse_ssd_iq_layout(iq, iq_t, iq_is_qhd) || iq_t != T_tot ||
          !parse_ssd_index_pool(ip, idx_fp8, index_cap_blocks)) {
        return false;
      }
      inputs.push_back(iq);
      inputs.push_back(ip);
      if (iw_h != nullptr) {
        const auto& iw = *reinterpret_cast<array*>(iw_h);
        if (!validate_iw_layout(iw, T_tot)) return false;
        inputs.push_back(iw);
        has_iw = true;
      }
      if (mode == Qwen4SsdKvAttentionBatchCuda::kModeDual) {
        const auto& rb = *reinterpret_cast<array*>(resident_bits_h);
        int res_words = 0;
        if (!validate_resident_bits(rb, res_words)) return false;
        inputs.push_back(rb);
      }
    }

    auto stream = default_stream(Device::gpu);
    const bool is_dual = (mode == Qwen4SsdKvAttentionBatchCuda::kModeDual);
    std::vector<Shape> out_shapes = is_dual
        ? std::vector<Shape>{q.shape(), Shape{T_tot, top_k_blocks}}
        : std::vector<Shape>{q.shape()};
    std::vector<Dtype> out_dtypes = is_dual
        ? std::vector<Dtype>{bfloat16, int32}
        : std::vector<Dtype>{bfloat16};
    auto outputs = array::make_arrays(
        std::move(out_shapes),
        std::move(out_dtypes),
        std::make_shared<Qwen4SsdKvAttentionBatchCuda>(
            stream, mode, num_index_blocks, scale, top_k_blocks,
            residency_bonus, has_iw, iq_is_qhd, is_nvfp4, idx_fp8),
        std::move(inputs));
    *out_attn = reinterpret_cast<mlx_array*>(new array(std::move(outputs[0])));
    if (is_dual) {
      *out_sel_next =
          reinterpret_cast<mlx_array*>(new array(std::move(outputs[1])));
    }
    return true;
  } catch (const std::exception& e) {
    std::fprintf(
        stderr, "mlx_qwen4_ssd_kv_attention_batch_cuda: %s\n", e.what());
    return false;
  }
}

#else

extern "C" bool mlx_qwen4_paged_qk_norm_rope_kv_write_cuda(
    mlx_array* q_in_h,
    mlx_array* k_in_h,
    mlx_array* v_in_h,
    mlx_array* q_norm_w_h,
    mlx_array* k_norm_w_h,
    mlx_array* k_pool_h,
    mlx_array* v_pool_h,
    mlx_array* k_scales_h,
    mlx_array* v_scales_h,
    mlx_array* slot_mapping_h,
    mlx_array* positions_h,
    mlx_array* inv_freq_h,
    float eps,
    int32_t rope_dims,
    float rope_base,
    float rope_scale,
    float mscale,
    int32_t q_head_stride,
    float weight_offset,
    mlx_array** out_q,
    mlx_array** out_k_pool,
    mlx_array** out_v_pool,
    mlx_array** out_k_scales,
    mlx_array** out_v_scales,
    mlx_array* cos_tbl_h,
    mlx_array* sin_tbl_h) {
  if (out_q) *out_q = nullptr;
  if (out_k_pool) *out_k_pool = nullptr;
  if (out_v_pool) *out_v_pool = nullptr;
  if (out_k_scales) *out_k_scales = nullptr;
  if (out_v_scales) *out_v_scales = nullptr;
  (void)q_in_h; (void)k_in_h; (void)v_in_h; (void)q_norm_w_h; (void)k_norm_w_h;
  (void)k_pool_h; (void)v_pool_h; (void)k_scales_h; (void)v_scales_h;
  (void)slot_mapping_h; (void)positions_h; (void)inv_freq_h; (void)eps;
  (void)rope_dims; (void)rope_base; (void)rope_scale; (void)mscale;
  (void)q_head_stride; (void)weight_offset; (void)cos_tbl_h; (void)sin_tbl_h;
  return false;
}

extern "C" mlx_array* mlx_qwen4_paged_qsa_prefill_cuda(
    mlx_array* q_h,
    mlx_array* iq_h,
    mlx_array* iw_h,
    mlx_array* k_pool_h,
    mlx_array* v_pool_h,
    mlx_array* k_scales_h,
    mlx_array* v_scales_h,
    mlx_array* index_pool_h,
    mlx_array* block_table_h,
    int32_t base_pos,
    int32_t num_index_blocks,
    float scale,
    int32_t top_k_blocks,
    mlx_array* qg_h) {
  (void)q_h; (void)iq_h; (void)iw_h; (void)k_pool_h; (void)v_pool_h;
  (void)k_scales_h; (void)v_scales_h; (void)index_pool_h; (void)block_table_h;
  (void)base_pos; (void)num_index_blocks; (void)scale; (void)top_k_blocks;
  (void)qg_h;
  return nullptr;
}

extern "C" mlx_array* mlx_qwen4_paged_qsa_attention_batch_cuda(
    mlx_array* q_h,
    mlx_array* iq_h,
    mlx_array* iw_h,
    mlx_array* k_pool_h,
    mlx_array* v_pool_h,
    mlx_array* k_scales_h,
    mlx_array* v_scales_h,
    mlx_array* index_pool_h,
    mlx_array* block_table_h,
    mlx_array* row_to_lane_h,
    mlx_array* query_ends_h,
    mlx_array* lane_num_blocks_h,
    mlx_array* tree_mask_h,
    mlx_array* lane_tree_base_pos_h,
    mlx_array* lane_tree_len_h,
    float scale,
    int32_t top_k_blocks,
    mlx_array* extra_index_keys_h,
    mlx_array* extra_kv_slots_h,
    mlx_array* row_extra_ids_h,
    mlx_array* row_extra_cnt_h,
    mlx_array* tail_mask_h) {
  (void)q_h; (void)iq_h; (void)iw_h; (void)k_pool_h; (void)v_pool_h;
  (void)k_scales_h; (void)v_scales_h; (void)index_pool_h; (void)block_table_h;
  (void)row_to_lane_h; (void)query_ends_h; (void)lane_num_blocks_h;
  (void)tree_mask_h; (void)lane_tree_base_pos_h; (void)lane_tree_len_h;
  (void)scale; (void)top_k_blocks; (void)extra_index_keys_h;
  (void)extra_kv_slots_h; (void)row_extra_ids_h; (void)row_extra_cnt_h;
  (void)tail_mask_h;
  return nullptr;
}

extern "C" bool mlx_qwen4_paged_qsa_attention_batch_with_blocks_cuda(
    mlx_array* q_h,
    mlx_array* iq_h,
    mlx_array* iw_h,
    mlx_array* k_pool_h,
    mlx_array* v_pool_h,
    mlx_array* k_scales_h,
    mlx_array* v_scales_h,
    mlx_array* index_pool_h,
    mlx_array* block_table_h,
    mlx_array* row_to_lane_h,
    mlx_array* query_ends_h,
    mlx_array* lane_num_blocks_h,
    mlx_array* tree_mask_h,
    mlx_array* lane_tree_base_pos_h,
    mlx_array* lane_tree_len_h,
    float scale,
    int32_t top_k_blocks,
    mlx_array* extra_index_keys_h,
    mlx_array* extra_kv_slots_h,
    mlx_array* row_extra_ids_h,
    mlx_array* row_extra_cnt_h,
    mlx_array* tail_mask_h,
    mlx_array** out_attn,
    mlx_array** out_block_ids,
    mlx_array** out_num_selected,
    mlx_array** out_row_is_dense) {
  if (out_attn) *out_attn = nullptr;
  if (out_block_ids) *out_block_ids = nullptr;
  if (out_num_selected) *out_num_selected = nullptr;
  if (out_row_is_dense) *out_row_is_dense = nullptr;
  (void)q_h; (void)iq_h; (void)iw_h; (void)k_pool_h; (void)v_pool_h;
  (void)k_scales_h; (void)v_scales_h; (void)index_pool_h; (void)block_table_h;
  (void)row_to_lane_h; (void)query_ends_h; (void)lane_num_blocks_h;
  (void)tree_mask_h; (void)lane_tree_base_pos_h; (void)lane_tree_len_h;
  (void)scale; (void)top_k_blocks; (void)extra_index_keys_h;
  (void)extra_kv_slots_h; (void)row_extra_ids_h; (void)row_extra_cnt_h;
  (void)tail_mask_h;
  return false;
}

extern "C" bool mlx_qwen4_gather_pages_cuda(
    mlx_array* keys_h,
    mlx_array* values_h,
    mlx_array* key_scales_h,
    mlx_array* value_scales_h,
    mlx_array* slots_h,
    int32_t heads,
    int32_t dim,
    int32_t block_size,
    mlx_array** out_keys,
    mlx_array** out_values) {
  if (out_keys) *out_keys = nullptr;
  if (out_values) *out_values = nullptr;
  (void)keys_h; (void)values_h; (void)key_scales_h; (void)value_scales_h;
  (void)slots_h; (void)heads; (void)dim; (void)block_size;
  return false;
}

extern "C" bool mlx_qwen4_gather_window_cuda(
    mlx_array* keys_h,
    mlx_array* values_h,
    mlx_array* key_scales_h,
    mlx_array* value_scales_h,
    mlx_array* table_h,
    mlx_array* tokens_h,
    mlx_array* fresh_k_h,
    mlx_array* fresh_v_h,
    int32_t base,
    int32_t block_size,
    mlx_array** out_keys,
    mlx_array** out_values) {
  if (out_keys) *out_keys = nullptr;
  if (out_values) *out_values = nullptr;
  (void)keys_h; (void)values_h; (void)key_scales_h; (void)value_scales_h;
  (void)table_h; (void)tokens_h; (void)fresh_k_h; (void)fresh_v_h;
  (void)base; (void)block_size;
  return false;
}

extern "C" bool mlx_qwen4_paged_kv_compact_rows_cuda(
    mlx_array* k_pool_h,
    mlx_array* v_pool_h,
    mlx_array* k_scales_h,
    mlx_array* v_scales_h,
    mlx_array* src_slots_h,
    mlx_array* dst_slots_h,
    int32_t keep,
    mlx_array** out_k_pool,
    mlx_array** out_v_pool,
    mlx_array** out_k_scales,
    mlx_array** out_v_scales) {
  if (out_k_pool) *out_k_pool = nullptr;
  if (out_v_pool) *out_v_pool = nullptr;
  if (out_k_scales) *out_k_scales = nullptr;
  if (out_v_scales) *out_v_scales = nullptr;
  (void)k_pool_h; (void)v_pool_h; (void)k_scales_h; (void)v_scales_h;
  (void)src_slots_h; (void)dst_slots_h; (void)keep;
  return false;
}

extern "C" bool mlx_qwen4_paged_kv_compact_rows_batch_cuda(
    mlx_array* k_pool_h,
    mlx_array* v_pool_h,
    mlx_array* k_scales_h,
    mlx_array* v_scales_h,
    mlx_array* src_slots_h,
    mlx_array* dst_slots_h,
    const int32_t* lane_offsets,
    int32_t num_lanes,
    mlx_array** out_k_pool,
    mlx_array** out_v_pool,
    mlx_array** out_k_scales,
    mlx_array** out_v_scales) {
  if (out_k_pool) *out_k_pool = nullptr;
  if (out_v_pool) *out_v_pool = nullptr;
  if (out_k_scales) *out_k_scales = nullptr;
  if (out_v_scales) *out_v_scales = nullptr;
  (void)k_pool_h; (void)v_pool_h; (void)k_scales_h; (void)v_scales_h;
  (void)src_slots_h; (void)dst_slots_h; (void)lane_offsets; (void)num_lanes;
  return false;
}

extern "C" mlx_array* mlx_qwen4_build_archive_gather_idx_cuda(
    mlx_array* block_ids_h,
    mlx_array* num_selected_h,
    mlx_array* row_is_dense_h,
    int32_t row_idx,
    int64_t archive_start,
    int64_t archive_end,
    int64_t archive_cap,
    int32_t window_rows,
    int32_t max_blocks,
    int32_t min_blocks) {
  (void)block_ids_h; (void)num_selected_h; (void)row_is_dense_h;
  (void)row_idx; (void)archive_start; (void)archive_end;
  (void)archive_cap; (void)window_rows; (void)max_blocks; (void)min_blocks;
  return nullptr;
}

extern "C" bool mlx_qwen4_ssd_kv_index_select_cuda(
    mlx_array* iq_h,
    mlx_array* iw_h,
    mlx_array* index_pool_h,
    mlx_array* resident_bits_h,
    int32_t base_pos,
    int32_t num_index_blocks,
    int32_t top_k_blocks,
    bool idx_fp8,
    float residency_bonus,
    mlx_array** out_sel_a,
    mlx_array** out_sel_b) {
  if (out_sel_a) *out_sel_a = nullptr;
  if (out_sel_b) *out_sel_b = nullptr;
  (void)iq_h; (void)iw_h; (void)index_pool_h; (void)resident_bits_h;
  (void)base_pos; (void)num_index_blocks; (void)top_k_blocks;
  (void)idx_fp8; (void)residency_bonus;
  return false;
}

extern "C" mlx_array* mlx_qwen4_ssd_kv_prefill_cuda(
    mlx_array* q_h,
    mlx_array* iq_h,
    mlx_array* iw_h,
    mlx_array* k_pool_h,
    mlx_array* v_pool_h,
    mlx_array* k_scales_h,
    mlx_array* v_scales_h,
    mlx_array* index_pool_h,
    mlx_array* block_table_h,
    mlx_array* preselected_block_ids_h,
    int32_t sel_row_offset,
    int32_t base_pos,
    int32_t num_index_blocks,
    float scale,
    int32_t top_k_blocks,
    mlx_array* qg_h) {
  (void)q_h; (void)iq_h; (void)iw_h; (void)k_pool_h; (void)v_pool_h;
  (void)k_scales_h; (void)v_scales_h; (void)index_pool_h; (void)block_table_h;
  (void)preselected_block_ids_h; (void)sel_row_offset; (void)base_pos;
  (void)num_index_blocks; (void)scale; (void)top_k_blocks; (void)qg_h;
  return nullptr;
}

extern "C" bool mlx_qwen4_ssd_kv_attention_batch_cuda(
    mlx_array* q_h,
    mlx_array* iq_h,
    mlx_array* iw_h,
    mlx_array* k_pool_h,
    mlx_array* v_pool_h,
    mlx_array* k_scales_h,
    mlx_array* v_scales_h,
    mlx_array* index_pool_h,
    mlx_array* block_table_h,
    mlx_array* query_ends_h,
    mlx_array* preselected_block_ids_h,
    mlx_array* resident_bits_h,
    int32_t num_index_blocks,
    float scale,
    int32_t top_k_blocks,
    float residency_bonus,
    mlx_array** out_attn,
    mlx_array** out_sel_next) {
  if (out_attn) *out_attn = nullptr;
  if (out_sel_next) *out_sel_next = nullptr;
  (void)q_h; (void)iq_h; (void)iw_h; (void)k_pool_h; (void)v_pool_h;
  (void)k_scales_h; (void)v_scales_h; (void)index_pool_h; (void)block_table_h;
  (void)query_ends_h; (void)preselected_block_ids_h; (void)resident_bits_h;
  (void)num_index_blocks; (void)scale; (void)top_k_blocks;
  (void)residency_bonus;
  return false;
}

#endif
