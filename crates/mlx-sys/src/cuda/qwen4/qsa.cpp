#include "cuda/qwen4/common.h"

#ifdef MLX_NODE_CUDA_ENABLED
#include "cuda/cuda_workspace_registry.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <unordered_map>
#include <vector>

namespace mlx::core::qwen4_ops {
namespace {

using namespace mlx_node::qwen4_cuda;

static const char qwen4_qsa_source[] =
#include "cuda/ptx_helpers.cu.inc"
#include "cuda/qwen4_qsa_cuda.cu.inc"
    ;

static const char qwen4_qk_norm_rope_kv_source[] =
#include "cuda/qk_norm_rope_kv.cu.inc"
    ;

// Persistent per-(device, stream) workspace for Qwen4QsaSparseSdpaCuda.
// Eliminates 6 cudaMallocAsync calls x 12 layers during sparse decode/verify
// and prefill scratch churn, releasing all buffers when the stream goes idle.
struct Qwen4QsaWorkspace {
  std::mutex mu;
  uint64_t use_gen = 0;

  int cap_q = 0;
  std::optional<array> block_ids;     // [cap_q, 512] int32
  std::optional<array> num_selected;  // [cap_q] int32

  size_t cap_scores_dec = 0;
  std::optional<array> scores_dec;    // [cap_scores_dec] float32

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

  static int bucket_q(int q) {
    if (q <= 16) return 16;
    if (q <= 64) return 64;
    if (q <= 512) return 512;
    if (q <= 2048) return 2048;
    if (q <= 8192) return 8192;
    return ((q + 1023) / 1024) * 1024;
  }

  static size_t bucket_elems(size_t need, size_t b0, size_t step) {
    if (need <= b0) return b0;
    return ((need + step - 1) / step) * step;
  }

  void reset_locked() {
    block_ids.reset();
    num_selected.reset();
    scores_dec.reset();
    partial_o.reset();
    partial_m.reset();
    partial_l.reset();
    scores_pre.reset();
    tile_blks.reset();
    tile_cmask.reset();
    tile_counts.reset();
    cap_q = 0;
    cap_scores_dec = 0;
    cap_part = 0;
    cap_scores_pre = 0;
    cap_tile_blks = 0;
    cap_tile_cmask = 0;
    cap_tile_counts = 0;
  }

  void ensure_locked(
      int Q_len,
      size_t need_scores_dec,
      size_t need_part,
      size_t need_scores_pre,
      size_t need_tile_blks,
      size_t need_tile_cmask,
      int need_tile_counts,
      cu::CommandEncoder& encoder) {
    const bool alloc_q = (Q_len > cap_q || !block_ids || !num_selected);
    const bool alloc_sdec =
        (need_scores_dec > 0 && (need_scores_dec > cap_scores_dec || !scores_dec));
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
    if (!alloc_q && !alloc_sdec && !alloc_part && !alloc_spre && !alloc_tblks &&
        !alloc_tcm && !alloc_tcnt) {
      return;
    }

    int new_cap_q = cap_q;
    size_t new_cap_sdec = cap_scores_dec;
    size_t new_cap_part = cap_part;
    size_t new_cap_spre = cap_scores_pre;
    size_t new_cap_tblks = cap_tile_blks;
    size_t new_cap_tcm = cap_tile_cmask;
    int new_cap_tcnt = cap_tile_counts;

    std::optional<array> new_block_ids, new_num_selected, new_scores_dec;
    std::optional<array> new_partial_o, new_partial_m, new_partial_l;
    std::optional<array> new_scores_pre;
    std::optional<array> new_tile_blks, new_tile_cmask, new_tile_counts;

    if (alloc_q) {
      new_cap_q = bucket_q(Q_len);
      new_block_ids.emplace(alloc_persistent({new_cap_q, 512}, int32, encoder));
      new_num_selected.emplace(alloc_persistent({new_cap_q}, int32, encoder));
    }
    if (alloc_sdec) {
      new_cap_sdec = bucket_elems(need_scores_dec, 65536, 65536);
      new_scores_dec.emplace(
          alloc_persistent({static_cast<int>(new_cap_sdec)}, float32, encoder));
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
      block_ids = std::move(new_block_ids);
      num_selected = std::move(new_num_selected);
      cap_q = new_cap_q;
    }
    if (alloc_sdec) {
      retire(scores_dec);
      scores_dec = std::move(new_scores_dec);
      cap_scores_dec = new_cap_sdec;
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

Qwen4QsaWorkspace& get_qsa_workspace(int dev, int stream_idx) {
  static std::mutex mu;
  static auto* map = new std::unordered_map<uint64_t, Qwen4QsaWorkspace>();
  static const bool registered = []() {
    mlx_cuda_register_workspace_cleaner([]() {
      std::vector<Qwen4QsaWorkspace*> entries;
      {
        std::lock_guard<std::mutex> lk(mu);
        entries.reserve(map->size());
        for (auto& kv : *map) {
          entries.push_back(&kv.second);
        }
      }
      for (auto* ws : entries) {
        std::lock_guard<std::mutex> lk(ws->mu);
        ++ws->use_gen;
        ws->reset_locked();
      }
    });
    return true;
  }();
  (void)registered;
  uint64_t key = (static_cast<uint64_t>(static_cast<uint32_t>(dev)) << 32) |
      static_cast<uint32_t>(stream_idx);
  std::lock_guard<std::mutex> lk(mu);
  return map->try_emplace(key).first->second;
}

// ============================================================================
// 4. QSA Sparse Indexer + Zero-KV-Gather Sparse SDPA
// ============================================================================
class Qwen4QsaSparseSdpaCuda final : public UnaryPrimitive {
 public:
  Qwen4QsaSparseSdpaCuda(
      Stream stream, int kv_len, int num_blocks, float scale, int mask_mode)
      : UnaryPrimitive(stream),
        kv_len_(kv_len),
        num_blocks_(num_blocks),
        scale_(scale),
        mask_mode_(mask_mode) {}

  void eval_cpu(const std::vector<array>&, array&) override {
    throw std::runtime_error("Qwen4QsaSparseSdpaCuda requires CUDA");
  }

  void eval_gpu(const std::vector<array>& inputs, array& out) override {
    auto& encoder = cu::get_command_encoder(stream());
    auto ensure_kv_aligned = [&](const array& a) -> array {
      const bool ok = a.strides(3) == 1 && (a.strides(2) % 8 == 0) &&
          (a.strides(1) % 8 == 0) && (a.strides(0) % 8 == 0) &&
          (reinterpret_cast<uintptr_t>(gpu_ptr<void>(a)) % 16 == 0);
      if (ok) {
        return a;
      }
      auto copy = contiguous_copy_gpu(a, stream());
      encoder.add_temporary(copy);
      return copy;
    };

    array q = cu::ensure_row_contiguous_aligned<16>(inputs[0], stream(), encoder);
    array k = ensure_kv_aligned(inputs[1]);
    array v = ensure_kv_aligned(inputs[2]);
    array iq = cu::ensure_row_contiguous_aligned<16>(inputs[3], stream(), encoder);

    const int B = q.shape(0);
    const int Hq = q.shape(1);
    const int Q_len = q.shape(2);
    const int D = q.shape(3);
    const int Hkv = k.shape(1);
    const int gqa = Hq / Hkv;
    const int base_pos = kv_len_ - Q_len;
    if (B != 1 || D != 256 || gqa < 1 || gqa > 16 || Q_len < 1 ||
        Q_len > 65535 || base_pos < 0 || kv_len_ > k.shape(2) ||
        num_blocks_ < 0) {
      throw std::invalid_argument("Qwen4QsaSparseSdpaCuda: unsupported replay shape");
    }

    out.set_data(cu::malloc_async(out.nbytes(), encoder));

    CUdeviceptr tree_mask_ptr = 0;
    std::optional<array> tree_mask_owned;
    if (mask_mode_ == 1) {
      tree_mask_owned.emplace(
          cu::ensure_row_contiguous_aligned<4>(inputs[5], stream(), encoder));
      tree_mask_ptr =
          reinterpret_cast<CUdeviceptr>(gpu_ptr<void>(*tree_mask_owned));
    }

    const bool use_split_k = (Q_len <= 16);
    const bool use_qtiled =
        (!use_split_k && (gqa == 12 || gqa == 8) && mask_mode_ == 0);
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

    int num_splits = 1;
    size_t need_scores_dec = 0;
    size_t need_part = 0;
    size_t need_scores_pre = 0;
    int full_stride = 0;
    int q_chunk = 0;
    if (use_split_k) {
      if (num_blocks_ > 0) {
        need_scores_dec =
            static_cast<size_t>(Q_len) * static_cast<size_t>(num_blocks_);
      }
      const int target_splits = std::max(2, 24 / Q_len);
      const int max_tiles_bound = (std::min(num_blocks_, 512) + 7) / 8 + 1;
      num_splits = std::min(target_splits, std::max(1, max_tiles_bound));
      need_part = static_cast<size_t>(B) * static_cast<size_t>(Hkv) *
          static_cast<size_t>(num_splits) * static_cast<size_t>(Q_len) *
          static_cast<size_t>(gqa);
    } else if (num_blocks_ > 512) {
      full_stride = (num_blocks_ + 7) & ~7;
      constexpr size_t kTargetScratchFloats = 2 * 1024 * 1024;  // 8 MB L2-resident
      q_chunk = static_cast<int>(
          kTargetScratchFloats / static_cast<size_t>(full_stride));
      q_chunk = (q_chunk / 64) * 64;
      if (q_chunk < 64) q_chunk = 64;
      if (q_chunk > Q_len) q_chunk = Q_len;
      need_scores_pre =
          static_cast<size_t>(q_chunk) * static_cast<size_t>(full_stride);
    }

    auto& ws = get_qsa_workspace(
        encoder.device().cuda_device(), stream().index);
    uint64_t my_gen = 0;
    std::optional<array> block_ids_ref;
    std::optional<array> num_selected_ref;
    std::optional<array> scores_dec_ref;
    std::optional<array> partial_o_ref;
    std::optional<array> partial_m_ref;
    std::optional<array> partial_l_ref;
    std::optional<array> scores_pre_ref;
    std::optional<array> tile_blks_ref;
    std::optional<array> tile_cmask_ref;
    std::optional<array> tile_counts_ref;
    {
      std::lock_guard<std::mutex> lk(ws.mu);
      ws.ensure_locked(
          Q_len, need_scores_dec, need_part, need_scores_pre, need_tile_blks,
          need_tile_cmask, qt_count, encoder);
      my_gen = ++ws.use_gen;
      block_ids_ref = ws.block_ids;
      num_selected_ref = ws.num_selected;
      if (need_scores_dec > 0) scores_dec_ref = ws.scores_dec;
      if (need_part > 0) {
        partial_o_ref = ws.partial_o;
        partial_m_ref = ws.partial_m;
        partial_l_ref = ws.partial_l;
      }
      if (need_scores_pre > 0) scores_pre_ref = ws.scores_pre;
      if (qt_count > 0) {
        tile_blks_ref = ws.tile_blks;
        tile_cmask_ref = ws.tile_cmask;
        tile_counts_ref = ws.tile_counts;
      }
    }
    encoder.add_completed_handler([&ws, my_gen]() {
      std::lock_guard<std::mutex> lk(ws.mu);
      if (ws.use_gen == my_gen) {
        ws.reset_locked();
      }
    });

    const array& block_ids = *block_ids_ref;
    const array& num_selected = *num_selected_ref;
    encoder.add_temporary(block_ids);
    encoder.add_temporary(num_selected);
    if (scores_dec_ref) encoder.add_temporary(*scores_dec_ref);
    if (partial_o_ref) {
      encoder.add_temporary(*partial_o_ref);
      encoder.add_temporary(*partial_m_ref);
      encoder.add_temporary(*partial_l_ref);
    }
    if (scores_pre_ref) encoder.add_temporary(*scores_pre_ref);
    if (tile_blks_ref) {
      encoder.add_temporary(*tile_blks_ref);
      encoder.add_temporary(*tile_cmask_ref);
      encoder.add_temporary(*tile_counts_ref);
    }

    auto mark_ws_outputs = [&]() {
      encoder.set_output_array(block_ids);
      encoder.set_output_array(num_selected);
      if (scores_dec_ref) encoder.set_output_array(*scores_dec_ref);
      if (partial_o_ref) {
        encoder.set_output_array(*partial_o_ref);
        encoder.set_output_array(*partial_m_ref);
        encoder.set_output_array(*partial_l_ref);
      }
      if (scores_pre_ref) encoder.set_output_array(*scores_pre_ref);
      if (tile_blks_ref) {
        encoder.set_output_array(*tile_blks_ref);
        encoder.set_output_array(*tile_cmask_ref);
        encoder.set_output_array(*tile_counts_ref);
      }
    };

    // Stage 1: Indexer Top-512 selection
    if (use_split_k) {
      if (num_blocks_ > 0) {
        array pooled_k =
            cu::ensure_row_contiguous_aligned<16>(inputs[4], stream(), encoder);
        const array& scores = *scores_dec_ref;

        encoder.set_input_array(iq);
        encoder.set_input_array(pooled_k);
        encoder.set_output_array(scores);
        auto k_score = cu::jit_kernel(
            encoder.device(), qwen4_qsa_source, "qwen4_qsa_index_score_cuda");
        cu::KernelArgs sargs;
        sargs.append(iq);
        sargs.append(pooled_k);
        sargs.append(scores);
        sargs.append<int32_t>(Q_len);
        sargs.append<int32_t>(num_blocks_);
        encoder.add_kernel_node_raw(
            k_score, dim3((num_blocks_ + 31) / 32, 1, 1), dim3(256, 1, 1), {}, 0,
            sargs.args());

        encoder.set_input_array(scores);
        encoder.set_output_array(block_ids);
        encoder.set_output_array(num_selected);
        auto k_topk = cu::jit_kernel(
            encoder.device(), qwen4_qsa_source, "qwen4_qsa_index_topk512_cuda");
        cu::KernelArgs targs;
        targs.append(scores);
        targs.append(block_ids);
        targs.append(num_selected);
        targs.append<int32_t>(num_blocks_);
        targs.append<int32_t>(base_pos);
        targs.append<int32_t>(mask_mode_);
        encoder.add_kernel_node_raw(
            k_topk, dim3(Q_len, 1, 1), dim3(256, 1, 1), {}, 0, targs.args());
      } else {
        encoder.set_output_array(block_ids);
        encoder.set_output_array(num_selected);
        auto k_topk = cu::jit_kernel(
            encoder.device(), qwen4_qsa_source, "qwen4_qsa_index_topk512_cuda");
        cu::KernelArgs targs;
        targs.append<CUdeviceptr>(0);
        targs.append(block_ids);
        targs.append(num_selected);
        targs.append<int32_t>(0);
        targs.append<int32_t>(base_pos);
        targs.append<int32_t>(mask_mode_);
        encoder.add_kernel_node_raw(
            k_topk, dim3(Q_len, 1, 1), dim3(256, 1, 1), {}, 0, targs.args());
      }
    } else {
      if (num_blocks_ <= 512) {
        encoder.set_output_array(block_ids);
        encoder.set_output_array(num_selected);
        auto k_topk = cu::jit_kernel(
            encoder.device(), qwen4_qsa_source,
            "qwen4_qsa_index_topk512_radix_cuda");
        cu::KernelArgs targs;
        targs.append<CUdeviceptr>(0);
        targs.append(block_ids);
        targs.append(num_selected);
        targs.append<int32_t>(0);
        targs.append<int32_t>(num_blocks_);
        targs.append<int32_t>(0);
        targs.append<int32_t>(base_pos);
        targs.append<int32_t>(mask_mode_);
        encoder.add_kernel_node_raw(
            k_topk, dim3(Q_len, 1, 1), dim3(256, 1, 1), {}, 0, targs.args());
      } else {
        array pooled_k =
            cu::ensure_row_contiguous_aligned<16>(inputs[4], stream(), encoder);
        const array& scores = *scores_pre_ref;
        auto k_score = cu::jit_kernel(
            encoder.device(), qwen4_qsa_source,
            "qwen4_qsa_index_score_tc_cuda");
        auto k_topk = cu::jit_kernel(
            encoder.device(), qwen4_qsa_source,
            "qwen4_qsa_index_topk512_radix_cuda");

        for (int q0 = 0; q0 < Q_len; q0 += q_chunk) {
          const int q_cnt = std::min(q_chunk, Q_len - q0);
          int max_comp = (mask_mode_ != 0)
              ? (base_pos >> 2)
              : ((base_pos + q0 + q_cnt) >> 2);
          if (max_comp > num_blocks_) max_comp = num_blocks_;
          if (max_comp <= 512) {
            encoder.set_output_array(block_ids);
            encoder.set_output_array(num_selected);
            cu::KernelArgs targs;
            targs.append<CUdeviceptr>(0);
            targs.append(block_ids);
            targs.append(num_selected);
            targs.append<int32_t>(q0);
            targs.append<int32_t>(num_blocks_);
            targs.append<int32_t>(0);
            targs.append<int32_t>(base_pos);
            targs.append<int32_t>(mask_mode_);
            encoder.add_kernel_node_raw(
                k_topk, dim3(q_cnt, 1, 1), dim3(256, 1, 1), {}, 0, targs.args());
          } else {
            const int s_stride = (max_comp + 7) & ~7;
            encoder.set_input_array(iq);
            encoder.set_input_array(pooled_k);
            encoder.set_output_array(scores);
            cu::KernelArgs sargs;
            sargs.append(iq);
            sargs.append(pooled_k);
            sargs.append(scores);
            sargs.append<int32_t>(Q_len);
            sargs.append<int32_t>(q0);
            sargs.append<int32_t>(q_cnt);
            sargs.append<int32_t>(max_comp);
            sargs.append<int32_t>(s_stride);
            encoder.add_kernel_node_raw(
                k_score, dim3((max_comp + 63) / 64, (q_cnt + 63) / 64, 1),
                dim3(256, 1, 1), {}, 0, sargs.args());

            encoder.set_input_array(scores);
            encoder.set_output_array(scores);
            encoder.set_output_array(block_ids);
            encoder.set_output_array(num_selected);
            cu::KernelArgs targs;
            targs.append(scores);
            targs.append(block_ids);
            targs.append(num_selected);
            targs.append<int32_t>(q0);
            targs.append<int32_t>(num_blocks_);
            targs.append<int32_t>(s_stride);
            targs.append<int32_t>(base_pos);
            targs.append<int32_t>(mask_mode_);
            encoder.add_kernel_node_raw(
                k_topk, dim3(q_cnt, 1, 1), dim3(256, 1, 1), {}, 0, targs.args());
          }
        }
      }
    }

    // Stage 2: Zero-gather Sparse SDPA (+ Split-K reduce for Q_len <= 16)
    const float scale_log2 = scale_ * kLog2E;
    if (use_split_k) {
      const array& partial_o = *partial_o_ref;
      const array& partial_m = *partial_m_ref;
      const array& partial_l = *partial_l_ref;

      encoder.set_input_array(q);
      encoder.set_input_array(k);
      encoder.set_input_array(v);
      encoder.set_input_array(block_ids);
      encoder.set_input_array(num_selected);
      if (mask_mode_ == 1) {
        encoder.set_input_array(*tree_mask_owned);
      }
      encoder.set_output_array(partial_o);
      encoder.set_output_array(partial_m);
      encoder.set_output_array(partial_l);

      const char* entry = (mask_mode_ == 1)
          ? "qwen4_qsa_sparse_sdpa_cuda<true, 1>"
          : "qwen4_qsa_sparse_sdpa_cuda<true, 0>";
      auto k_sdpa = cu::jit_kernel(encoder.device(), qwen4_qsa_source, entry);
      cu::KernelArgs args;
      args.append(q);
      args.append(k);
      args.append(v);
      args.append(block_ids);
      args.append(num_selected);
      args.append<CUdeviceptr>(tree_mask_ptr);
      args.append(partial_o);
      args.append(partial_m);
      args.append(partial_l);
      args.append<int32_t>(Hkv);
      args.append<int32_t>(gqa);
      args.append<int32_t>(Q_len);
      args.append<int32_t>(kv_len_);
      args.append<int32_t>(512);
      args.append<int32_t>(base_pos);
      args.append<int64_t>(k.strides(0));
      args.append<int64_t>(k.strides(1));
      args.append<int64_t>(k.strides(2));
      args.append<int64_t>(v.strides(0));
      args.append<int64_t>(v.strides(1));
      args.append<int64_t>(v.strides(2));
      args.append<float>(scale_log2);
      args.append<int32_t>(num_splits);
      encoder.add_kernel_node_raw(
          k_sdpa, dim3(num_splits, Q_len, B * Hkv), dim3(32, 4, 1), {}, 0,
          args.args());

      encoder.set_input_array(partial_o);
      encoder.set_input_array(partial_m);
      encoder.set_input_array(partial_l);
      encoder.set_output_array(out);
      mark_ws_outputs();
      auto k_red = cu::jit_kernel(
          encoder.device(), qwen4_qsa_source, "qwen4_qsa_sparse_reduce_cuda");
      cu::KernelArgs rargs;
      rargs.append(partial_o);
      rargs.append(partial_m);
      rargs.append(partial_l);
      rargs.append(out);
      rargs.append<int32_t>(Hkv);
      rargs.append<int32_t>(gqa);
      rargs.append<int32_t>(Q_len);
      rargs.append<int32_t>(num_splits);
      encoder.add_kernel_node_raw(
          k_red, dim3(Q_len * gqa, Hkv, B), dim3(32, 1, 1), {}, 0,
          rargs.args());
    } else if (use_qtiled) {
      const int qt4 = (Q_len + 3) / 4;
      const char* pm_entry = (gqa == 8)
          ? "qwen4_qsa_premerge_bq_cuda<8, 192>"
          : "qwen4_qsa_premerge_bq_cuda<5, 152>";
      const char* qt_entry = (gqa == 8)
          ? "qwen4_qsa_sdpa_prefill_qtiled_cuda<8, 8>"
          : "qwen4_qsa_sdpa_prefill_qtiled_cuda<12, 5>";
      const char* ind_entry = (gqa == 8)
          ? "qwen4_qsa_sdpa_prefill_indep4w_cuda<4, 8>"
          : "qwen4_qsa_sdpa_prefill_indep4w_cuda<4, 12>";
      const int qt_br = gqa * qt_bq;
      const int qt_smem_bytes =
          (qt_br * 128 + 2 * 32 * 256) * static_cast<int>(sizeof(uint16_t));

      const array& tile_blks = *tile_blks_ref;
      const array& tile_cmask = *tile_cmask_ref;
      const array& tile_counts = *tile_counts_ref;

      // 2A: Parallel BQ-way block union + adaptive disjoint detection
      encoder.set_input_array(block_ids);
      encoder.set_input_array(num_selected);
      encoder.set_output_array(tile_blks);
      encoder.set_output_array(tile_cmask);
      encoder.set_output_array(tile_counts);
      auto k_pm = cu::jit_kernel(encoder.device(), qwen4_qsa_source, pm_entry);
      cu::KernelArgs pargs;
      pargs.append(block_ids);
      pargs.append(num_selected);
      pargs.append(tile_blks);
      pargs.append(tile_cmask);
      pargs.append(tile_counts);
      pargs.append<int32_t>(Q_len);
      pargs.append<int32_t>(512);
      pargs.append<int32_t>(max_tiles);
      encoder.add_kernel_node_raw(
          k_pm, dim3(qt_count, 1, 1), dim3(256, 1, 1), {}, 0, pargs.args());

      // 2B: Q-Tiled Sparse SDPA (<12, 5>: 60 rows / <8, 8>: 64 rows, 4w=128 thr, 2 CTAs/SM)
      encoder.set_input_array(q);
      encoder.set_input_array(k);
      encoder.set_input_array(v);
      encoder.set_input_array(tile_blks);
      encoder.set_input_array(tile_cmask);
      encoder.set_input_array(tile_counts);
      encoder.set_output_array(out);
      auto k_qt = cu::jit_kernel(encoder.device(), qwen4_qsa_source, qt_entry);
      ensure_dynamic_smem(k_qt, qt_smem_bytes);
      cu::KernelArgs qargs;
      qargs.append(q);
      qargs.append(k);
      qargs.append(v);
      qargs.append(tile_blks);
      qargs.append(tile_cmask);
      qargs.append(tile_counts);
      qargs.append(out);
      qargs.append<int32_t>(Hkv);
      qargs.append<int32_t>(Q_len);
      qargs.append<int32_t>(kv_len_);
      qargs.append<int32_t>(base_pos);
      qargs.append<int32_t>(num_blocks_);
      qargs.append<int32_t>(max_tiles);
      qargs.append<int64_t>(k.strides(1));
      qargs.append<int64_t>(k.strides(2));
      qargs.append<int64_t>(v.strides(1));
      qargs.append<int64_t>(v.strides(2));
      qargs.append<float>(scale_log2);
      encoder.add_kernel_node_raw(
          k_qt, dim3(qt_count, Hkv, 1), dim3(128, 1, 1), {},
          static_cast<uint32_t>(qt_smem_bytes), qargs.args());

      // 2C: Disjoint Fallback (4 independent warps, BN=16, 0 barriers; instant return if tile_counts>=0)
      encoder.set_input_array(q);
      encoder.set_input_array(k);
      encoder.set_input_array(v);
      encoder.set_input_array(block_ids);
      encoder.set_input_array(num_selected);
      encoder.set_input_array(tile_counts);
      encoder.set_output_array(out);
      mark_ws_outputs();
      auto k_ind = cu::jit_kernel(
          encoder.device(), qwen4_qsa_source, ind_entry);
      cu::KernelArgs iargs;
      iargs.append(q);
      iargs.append(k);
      iargs.append(v);
      iargs.append(block_ids);
      iargs.append(num_selected);
      iargs.append(tile_counts);
      iargs.append(out);
      iargs.append<int32_t>(Hkv);
      iargs.append<int32_t>(gqa);
      iargs.append<int32_t>(Q_len);
      iargs.append<int32_t>(kv_len_);
      iargs.append<int32_t>(512);
      iargs.append<int32_t>(base_pos);
      iargs.append<int32_t>(num_blocks_);
      iargs.append<int64_t>(k.strides(1));
      iargs.append<int64_t>(k.strides(2));
      iargs.append<int64_t>(v.strides(1));
      iargs.append<int64_t>(v.strides(2));
      iargs.append<float>(scale_log2);
      iargs.append<int32_t>(qt_bq);
      encoder.add_kernel_node_raw(
          k_ind, dim3(qt4, Hkv, 1), dim3(128, 1, 1), {}, 0, iargs.args());
    } else {
      encoder.set_input_array(q);
      encoder.set_input_array(k);
      encoder.set_input_array(v);
      encoder.set_input_array(block_ids);
      encoder.set_input_array(num_selected);
      if (mask_mode_ == 1) {
        encoder.set_input_array(*tree_mask_owned);
      }
      encoder.set_output_array(out);
      mark_ws_outputs();

      const char* entry = (mask_mode_ == 1)
          ? "qwen4_qsa_sparse_sdpa_cuda<false, 1>"
          : "qwen4_qsa_sparse_sdpa_cuda<false, 0>";
      auto k_sdpa = cu::jit_kernel(encoder.device(), qwen4_qsa_source, entry);
      cu::KernelArgs args;
      args.append(q);
      args.append(k);
      args.append(v);
      args.append(block_ids);
      args.append(num_selected);
      args.append<CUdeviceptr>(tree_mask_ptr);
      args.append(out);
      args.append<CUdeviceptr>(0);
      args.append<CUdeviceptr>(0);
      args.append<int32_t>(Hkv);
      args.append<int32_t>(gqa);
      args.append<int32_t>(Q_len);
      args.append<int32_t>(kv_len_);
      args.append<int32_t>(512);
      args.append<int32_t>(base_pos);
      args.append<int64_t>(k.strides(0));
      args.append<int64_t>(k.strides(1));
      args.append<int64_t>(k.strides(2));
      args.append<int64_t>(v.strides(0));
      args.append<int64_t>(v.strides(1));
      args.append<int64_t>(v.strides(2));
      args.append<float>(scale_log2);
      args.append<int32_t>(1);
      encoder.add_kernel_node_raw(
          k_sdpa, dim3(1, Q_len, B * Hkv), dim3(32, 4, 1), {}, 0, args.args());
    }
  }

  DEFINE_NAME(Qwen4QsaSparseSdpaCuda)
  bool is_equivalent(const Primitive& other) const override {
    const auto* rhs = dynamic_cast<const Qwen4QsaSparseSdpaCuda*>(&other);
    return rhs && rhs->kv_len_ == kv_len_ && rhs->num_blocks_ == num_blocks_ &&
        rhs->scale_ == scale_ && rhs->mask_mode_ == mask_mode_;
  }
  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    return {inputs[0].shape()};
  }

 private:
  int kv_len_;
  int num_blocks_;
  float scale_;
  int mask_mode_;
};

// ============================================================================
// 5. Fused Indexer K-Pool Compression (mean-of-4 -> RMSNorm -> partial RoPE)
// ============================================================================
class Qwen4IndexKpoolCompressCuda final : public UnaryPrimitive {
 public:
  Qwen4IndexKpoolCompressCuda(
      Stream stream,
      int rope_mode,
      int rope_dims,
      float rope_base,
      float mscale,
      float eps,
      float weight_offset,
      int start_pos,
      int pos_stride)
      : UnaryPrimitive(stream),
        rope_mode_(rope_mode),
        rope_dims_(rope_dims),
        rope_base_(rope_base),
        mscale_(mscale),
        eps_(eps),
        weight_offset_(weight_offset),
        start_pos_(start_pos),
        pos_stride_(pos_stride) {}

  void eval_cpu(const std::vector<array>&, array&) override {
    throw std::runtime_error("Qwen4IndexKpoolCompressCuda requires CUDA");
  }

  void eval_gpu(const std::vector<array>& inputs, array& out) override {
    auto& encoder = cu::get_command_encoder(stream());
    array raw = cu::ensure_row_contiguous_aligned<4>(inputs[0], stream(), encoder);
    array norm_w =
        cu::ensure_row_contiguous_aligned<4>(inputs[1], stream(), encoder);
    std::optional<array> inv_freq;
    std::optional<array> cos_tbl;
    std::optional<array> sin_tbl;
    if (rope_mode_ == 1) {
      inv_freq.emplace(
          cu::ensure_row_contiguous_aligned<4>(inputs[2], stream(), encoder));
    } else if (rope_mode_ == 2) {
      cos_tbl.emplace(
          cu::ensure_row_contiguous_aligned<2>(inputs[2], stream(), encoder));
      sin_tbl.emplace(
          cu::ensure_row_contiguous_aligned<2>(inputs[3], stream(), encoder));
    }

    const int rows = raw.shape(0);
    const int D = raw.shape(1);
    const int blocks = rows / 4;
    if (rows <= 0 || (rows % 4) != 0 || blocks > 65535 || D < 2 || D > 512) {
      throw std::invalid_argument("Qwen4IndexKpoolCompressCuda: invalid shape");
    }

    out.set_data(cu::malloc_async(out.nbytes(), encoder));
    encoder.set_input_array(raw);
    encoder.set_input_array(norm_w);
    if (rope_mode_ == 1) {
      encoder.set_input_array(*inv_freq);
    } else if (rope_mode_ == 2) {
      encoder.set_input_array(*cos_tbl);
      encoder.set_input_array(*sin_tbl);
    }
    encoder.set_output_array(out);

    const bool w_fp32 = (norm_w.dtype() == float32);
    static constexpr const char* kEntries[2][3] = {
        {"qwen4_index_kpool_compress_cuda<false, 0>",
         "qwen4_index_kpool_compress_cuda<false, 1>",
         "qwen4_index_kpool_compress_cuda<false, 2>"},
        {"qwen4_index_kpool_compress_cuda<true, 0>",
         "qwen4_index_kpool_compress_cuda<true, 1>",
         "qwen4_index_kpool_compress_cuda<true, 2>"},
    };
    auto kernel = cu::jit_kernel(
        encoder.device(), qwen4_qsa_source,
        kEntries[w_fp32 ? 1 : 0][rope_mode_]);
    const float log2_base = (rope_mode_ == 0 && rope_dims_ > 0)
        ? std::log2(rope_base_)
        : 0.0f;
    cu::KernelArgs args;
    args.append(raw);
    args.append(norm_w);
    if (rope_mode_ == 1) {
      args.append(*inv_freq);
    } else {
      args.append<CUdeviceptr>(0);
    }
    if (rope_mode_ == 2) {
      args.append(*cos_tbl);
      args.append(*sin_tbl);
    } else {
      args.append<CUdeviceptr>(0);
      args.append<CUdeviceptr>(0);
    }
    args.append(out);
    args.append<int32_t>(blocks);
    args.append<int32_t>(D);
    args.append<int32_t>(rope_dims_);
    args.append<float>(log2_base);
    args.append<float>(mscale_);
    args.append<float>(eps_);
    args.append<float>(weight_offset_);
    args.append<int32_t>(start_pos_);
    args.append<int32_t>(pos_stride_);
    encoder.add_kernel_node_raw(
        kernel, dim3(blocks, 1, 1), dim3(128, 1, 1), {}, 0, args.args());
  }

  DEFINE_NAME(Qwen4IndexKpoolCompressCuda)
  bool is_equivalent(const Primitive& other) const override {
    const auto* rhs = dynamic_cast<const Qwen4IndexKpoolCompressCuda*>(&other);
    return rhs && rhs->rope_mode_ == rope_mode_ &&
        rhs->rope_dims_ == rope_dims_ && rhs->rope_base_ == rope_base_ &&
        rhs->mscale_ == mscale_ && rhs->eps_ == eps_ &&
        rhs->weight_offset_ == weight_offset_ &&
        rhs->start_pos_ == start_pos_ && rhs->pos_stride_ == pos_stride_;
  }
  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    return {Shape{inputs[0].shape(0) / 4, inputs[0].shape(1)}};
  }

 private:
  int rope_mode_;
  int rope_dims_;
  float rope_base_;
  float mscale_;
  float eps_;
  float weight_offset_;
  int start_pos_;
  int pos_stride_;
};

struct IndexTailPtrs {
  CUdeviceptr ptr[12];
};
static_assert(sizeof(IndexTailPtrs) == 96 && alignof(IndexTailPtrs) == 8);

// ============================================================================
// 5B. Batched Gather Indexer K-Pool Compression (1 launch for all E blocks)
// ============================================================================
class Qwen4IndexKpoolCompressGatherCuda final : public UnaryPrimitive {
 public:
  Qwen4IndexKpoolCompressGatherCuda(
      Stream stream,
      bool has_yarn,
      int num_tail_slots,
      int rope_dims,
      float rope_base,
      float mscale,
      float eps,
      float weight_offset)
      : UnaryPrimitive(stream),
        has_yarn_(has_yarn),
        num_tail_slots_(num_tail_slots),
        rope_dims_(rope_dims),
        rope_base_(rope_base),
        mscale_(mscale),
        eps_(eps),
        weight_offset_(weight_offset) {}

  void eval_cpu(const std::vector<array>&, array&) override {
    throw std::runtime_error("Qwen4IndexKpoolCompressGatherCuda requires CUDA");
  }

  void eval_gpu(const std::vector<array>& inputs, array& out) override {
    auto& encoder = cu::get_command_encoder(stream());
    array ik_all =
        cu::ensure_row_contiguous_aligned<4>(inputs[0], stream(), encoder);
    array src_indices =
        cu::ensure_row_contiguous_aligned<4>(inputs[1], stream(), encoder);
    array block_positions =
        cu::ensure_row_contiguous_aligned<4>(inputs[2], stream(), encoder);
    array norm_w =
        cu::ensure_row_contiguous_aligned<4>(inputs[3], stream(), encoder);

    IndexTailPtrs tail_ptrs{};
    std::vector<array> tail_rows;
    tail_rows.reserve(num_tail_slots_);
    for (int s = 0; s < num_tail_slots_; ++s) {
      array t = cu::ensure_row_contiguous_aligned<4>(
          inputs[4 + s], stream(), encoder);
      tail_ptrs.ptr[s] = reinterpret_cast<CUdeviceptr>(gpu_ptr<void>(t));
      tail_rows.push_back(std::move(t));
    }

    std::optional<array> inv_freq;
    if (has_yarn_) {
      inv_freq.emplace(cu::ensure_row_contiguous_aligned<4>(
          inputs[4 + num_tail_slots_], stream(), encoder));
    }

    const int T_tot = ik_all.shape(0);
    const int D = ik_all.shape(1);
    const int E = src_indices.shape(0);
    if (T_tot <= 0 || E <= 0 || E > 65535 || D < 2 || D > 512) {
      throw std::invalid_argument(
          "Qwen4IndexKpoolCompressGatherCuda: invalid shape");
    }

    out.set_data(cu::malloc_async(out.nbytes(), encoder));
    encoder.set_input_array(ik_all);
    encoder.set_input_array(src_indices);
    encoder.set_input_array(block_positions);
    encoder.set_input_array(norm_w);
    for (int s = 0; s < num_tail_slots_; ++s) {
      encoder.set_input_array(tail_rows[s]);
    }
    if (has_yarn_) {
      encoder.set_input_array(*inv_freq);
    }
    encoder.set_output_array(out);

    const bool w_fp32 = (norm_w.dtype() == float32);
    static constexpr const char* kEntries[2][2] = {
        {"qwen4_index_kpool_compress_gather_cuda<false, false>",
         "qwen4_index_kpool_compress_gather_cuda<false, true>"},
        {"qwen4_index_kpool_compress_gather_cuda<true, false>",
         "qwen4_index_kpool_compress_gather_cuda<true, true>"},
    };
    auto kernel = cu::jit_kernel(
        encoder.device(), qwen4_qsa_source,
        kEntries[w_fp32 ? 1 : 0][has_yarn_ ? 1 : 0]);
    cu::KernelArgs args;
    args.append(ik_all);
    args.append_ptr(&tail_ptrs);
    args.append(src_indices);
    args.append(block_positions);
    args.append(norm_w);
    if (has_yarn_) {
      args.append(*inv_freq);
    } else {
      args.append<CUdeviceptr>(0);
    }
    args.append(out);
    args.append<int32_t>(E);
    args.append<int32_t>(T_tot);
    args.append<int32_t>(num_tail_slots_);
    args.append<int32_t>(D);
    args.append<int32_t>(rope_dims_);
    args.append<float>(std::log2(rope_base_));
    args.append<float>(mscale_);
    args.append<float>(eps_);
    args.append<float>(weight_offset_);
    encoder.add_kernel_node_raw(
        kernel, dim3(static_cast<uint32_t>(E), 1, 1), dim3(128, 1, 1), {}, 0,
        args.args());
  }

  DEFINE_NAME(Qwen4IndexKpoolCompressGatherCuda)
  bool is_equivalent(const Primitive& other) const override {
    const auto* rhs =
        dynamic_cast<const Qwen4IndexKpoolCompressGatherCuda*>(&other);
    return rhs && rhs->has_yarn_ == has_yarn_ &&
        rhs->num_tail_slots_ == num_tail_slots_ &&
        rhs->rope_dims_ == rope_dims_ && rhs->rope_base_ == rope_base_ &&
        rhs->mscale_ == mscale_ && rhs->eps_ == eps_ &&
        rhs->weight_offset_ == weight_offset_;
  }
  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    return {Shape{inputs[1].shape(0), inputs[0].shape(1)}};
  }

 private:
  bool has_yarn_;
  int num_tail_slots_;
  int rope_dims_;
  float rope_base_;
  float mscale_;
  float eps_;
  float weight_offset_;
};

// ============================================================================
// 6. YaRN Fused QK-Norm + Non-Traditional Partial RoPE + In-Place KV Store
// ============================================================================
class Qwen4QkNormRopeKvStoreYarnCuda final : public Primitive {
 public:
  Qwen4QkNormRopeKvStoreYarnCuda(
      Stream stream,
      int rope_mode,
      bool has_depths,
      float eps,
      int32_t rope_dims,
      float rope_scale,
      float mscale,
      int32_t offset)
      : Primitive(stream),
        rope_mode_(rope_mode),
        has_depths_(has_depths),
        eps_(eps),
        rope_dims_(rope_dims),
        rope_scale_(rope_scale),
        mscale_(mscale),
        offset_(offset) {}

  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error("Qwen4QkNormRopeKvStoreYarnCuda requires CUDA");
  }

  void eval_gpu(
      const std::vector<array>& inputs, std::vector<array>& outputs) override {
    auto& encoder = cu::get_command_encoder(stream());
    auto ensure_last_contiguous = [&](const array& x) {
      if (x.strides(3) == 1) {
        return x;
      }
      auto copy = contiguous_copy_gpu(x, stream());
      encoder.add_temporary(copy);
      return copy;
    };

    const array q_in = ensure_last_contiguous(inputs[0]);
    const array k_in = ensure_last_contiguous(inputs[1]);
    const array v_in = ensure_last_contiguous(inputs[2]);
    const array q_w =
        cu::ensure_row_contiguous_aligned<4>(inputs[3], stream(), encoder);
    const array k_w =
        cu::ensure_row_contiguous_aligned<4>(inputs[4], stream(), encoder);
    const array& k_cache = inputs[5];
    const array& v_cache = inputs[6];
    std::optional<array> inv_freq;
    std::optional<array> cos_tbl;
    std::optional<array> sin_tbl;
    std::optional<array> depths;
    if (rope_mode_ == 1) {
      inv_freq.emplace(
          cu::ensure_row_contiguous_aligned<4>(inputs[7], stream(), encoder));
      if (has_depths_) {
        depths.emplace(
            cu::ensure_row_contiguous_aligned<4>(inputs[8], stream(), encoder));
      }
    } else {
      cos_tbl.emplace(
          cu::ensure_row_contiguous_aligned<2>(inputs[7], stream(), encoder));
      sin_tbl.emplace(
          cu::ensure_row_contiguous_aligned<2>(inputs[8], stream(), encoder));
    }

    const int B = q_in.shape(0);
    const int T = q_in.shape(1);
    const int Hq = q_in.shape(2);
    const int D = q_in.shape(3);
    const int Hkv = k_in.shape(2);
    const int cap = k_cache.shape(2);
    const bool rope_inputs_ok = (rope_mode_ == 1)
        ? (inv_freq->ndim() == 1 && inv_freq->shape(0) == rope_dims_ / 2 &&
           inv_freq->dtype() == float32 &&
           (!has_depths_ ||
            (depths->ndim() == 1 && depths->shape(0) == T &&
             depths->dtype() == int32)))
        : (cos_tbl->ndim() == 2 && sin_tbl->ndim() == 2 &&
           cos_tbl->shape(0) == T && cos_tbl->shape(1) == rope_dims_ / 2 &&
           sin_tbl->shape() == cos_tbl->shape() &&
           cos_tbl->dtype() == bfloat16 && sin_tbl->dtype() == bfloat16);
    if (B < 1 || T < 1 || Hq < 1 || Hkv < 1 || D < 2 || D > 1024 ||
        (D & 1) != 0 || k_in.shape() != Shape{B, T, Hkv, D} ||
        v_in.shape() != Shape{B, T, Hkv, D} ||
        k_cache.shape() != Shape{B, Hkv, cap, D} ||
        v_cache.shape() != Shape{B, Hkv, cap, D} || k_cache.strides(3) != 1 ||
        v_cache.strides(3) != 1 || offset_ < 0 || int64_t(offset_) + T > cap ||
        rope_dims_ < 2 || rope_dims_ > D || (rope_dims_ & 1) != 0 ||
        !rope_inputs_ok) {
      throw std::invalid_argument(
          "Qwen4QkNormRopeKvStoreYarnCuda: invalid shape or bounds");
    }

    const void* kc_ptr = k_cache.buffer().ptr();
    const void* vc_ptr = v_cache.buffer().ptr();
    bool alias = (kc_ptr == vc_ptr || kc_ptr == q_in.buffer().ptr() ||
                  kc_ptr == k_in.buffer().ptr() ||
                  kc_ptr == v_in.buffer().ptr() ||
                  vc_ptr == q_in.buffer().ptr() ||
                  vc_ptr == k_in.buffer().ptr() ||
                  vc_ptr == v_in.buffer().ptr());
    if (rope_mode_ == 1) {
      alias = alias || kc_ptr == inv_freq->buffer().ptr() ||
          vc_ptr == inv_freq->buffer().ptr() ||
          (has_depths_ &&
           (kc_ptr == depths->buffer().ptr() ||
            vc_ptr == depths->buffer().ptr()));
    } else {
      alias = alias || kc_ptr == cos_tbl->buffer().ptr() ||
          kc_ptr == sin_tbl->buffer().ptr() ||
          vc_ptr == cos_tbl->buffer().ptr() ||
          vc_ptr == sin_tbl->buffer().ptr();
    }
    if (alias) {
      throw std::invalid_argument(
          "Qwen4QkNormRopeKvStoreYarnCuda: cache buffer aliases input");
    }

    auto& q_out = outputs[0];
    auto& k_cache_out = outputs[1];
    auto& v_cache_out = outputs[2];
    q_out.set_data(cu::malloc_async(q_out.nbytes(), encoder));
    k_cache_out.copy_shared_buffer(k_cache);
    v_cache_out.copy_shared_buffer(v_cache);

    encoder.set_input_array(q_in);
    encoder.set_input_array(k_in);
    encoder.set_input_array(v_in);
    encoder.set_input_array(q_w);
    encoder.set_input_array(k_w);
    if (rope_mode_ == 1) {
      encoder.set_input_array(*inv_freq);
      if (has_depths_) {
        encoder.set_input_array(*depths);
      }
    } else {
      encoder.set_input_array(*cos_tbl);
      encoder.set_input_array(*sin_tbl);
    }
    encoder.set_output_array(q_out);
    encoder.set_output_array(k_cache_out);
    encoder.set_output_array(v_cache_out);

    const bool w_is_f32 = (q_w.dtype() == float32);
    const bool is_d256 = (D == 256);
    static constexpr const char* kSeqEntries[2][2][2] = {
        {
            {"mlx_qk_norm_rope_kv_store_yarn_cuda_kernel<false, false, 1>",
             "mlx_qk_norm_rope_kv_store_yarn_cuda_kernel<false, false, 2>"},
            {"mlx_qk_norm_rope_kv_store_yarn_cuda_kernel<false, true, 1>",
             "mlx_qk_norm_rope_kv_store_yarn_cuda_kernel<false, true, 2>"},
        },
        {
            {"mlx_qk_norm_rope_kv_store_yarn_cuda_kernel<true, false, 1>",
             "mlx_qk_norm_rope_kv_store_yarn_cuda_kernel<true, false, 2>"},
            {"mlx_qk_norm_rope_kv_store_yarn_cuda_kernel<true, true, 1>",
             "mlx_qk_norm_rope_kv_store_yarn_cuda_kernel<true, true, 2>"},
        },
    };
    static constexpr const char* kTreeEntries[2][2] = {
        {"mlx_qk_norm_rope_kv_store_tree_yarn_cuda_kernel<false, false, 1>",
         "mlx_qk_norm_rope_kv_store_tree_yarn_cuda_kernel<false, true, 1>"},
        {"mlx_qk_norm_rope_kv_store_tree_yarn_cuda_kernel<true, false, 1>",
         "mlx_qk_norm_rope_kv_store_tree_yarn_cuda_kernel<true, true, 1>"},
    };
    const bool use_tree_kernel = (rope_mode_ == 1 && has_depths_);
    const char* entry = use_tree_kernel
        ? kTreeEntries[is_d256 ? 1 : 0][w_is_f32 ? 1 : 0]
        : kSeqEntries[is_d256 ? 1 : 0][w_is_f32 ? 1 : 0][rope_mode_ == 2 ? 1 : 0];
    auto kernel = cu::jit_kernel(
        encoder.device(), qwen4_qk_norm_rope_kv_source, entry);

    cu::KernelArgs args;
    args.append(q_in);
    args.append(k_in);
    args.append(v_in);
    args.append(q_w);
    args.append(k_w);
    if (rope_mode_ == 1) {
      args.append(*inv_freq);
      args.append<CUdeviceptr>(0);
      args.append<CUdeviceptr>(0);
      if (has_depths_) {
        args.append(*depths);
      }
    } else {
      args.append<CUdeviceptr>(0);
      args.append(*cos_tbl);
      args.append(*sin_tbl);
    }
    args.append(q_out);
    args.append(k_cache_out);
    args.append(v_cache_out);
    args.append<int32_t>(T);
    args.append<int32_t>(Hq);
    args.append<int32_t>(D);
    args.append<int32_t>(rope_dims_);
    args.append<float>(rope_scale_);
    args.append<float>(mscale_);
    args.append<float>(eps_);
    args.append<int32_t>(offset_);
    args.append<int64_t>(q_in.strides(0));
    args.append<int64_t>(q_in.strides(1));
    args.append<int64_t>(q_in.strides(2));
    args.append<int64_t>(k_in.strides(0));
    args.append<int64_t>(k_in.strides(1));
    args.append<int64_t>(k_in.strides(2));
    args.append<int64_t>(v_in.strides(0));
    args.append<int64_t>(v_in.strides(1));
    args.append<int64_t>(v_in.strides(2));
    args.append<int64_t>(k_cache.strides(0));
    args.append<int64_t>(k_cache.strides(1));
    args.append<int64_t>(k_cache.strides(2));
    args.append<int64_t>(v_cache.strides(0));
    args.append<int64_t>(v_cache.strides(1));
    args.append<int64_t>(v_cache.strides(2));

    encoder.add_kernel_node_raw(
        kernel, dim3(T, Hq + Hkv, B), dim3(128, 1, 1), {}, 0, args.args());
  }

  DEFINE_NAME(Qwen4QkNormRopeKvStoreYarnCuda)
  bool is_equivalent(const Primitive& other) const override {
    const auto* rhs =
        dynamic_cast<const Qwen4QkNormRopeKvStoreYarnCuda*>(&other);
    return rhs && rhs->rope_mode_ == rope_mode_ &&
        rhs->has_depths_ == has_depths_ && rhs->eps_ == eps_ &&
        rhs->rope_dims_ == rope_dims_ && rhs->rope_scale_ == rope_scale_ &&
        rhs->mscale_ == mscale_ && rhs->offset_ == offset_;
  }
  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    const auto& q_in = inputs[0];
    return {
        Shape{q_in.shape(0), q_in.shape(2), q_in.shape(1), q_in.shape(3)},
        inputs[5].shape(),
        inputs[6].shape(),
    };
  }

 private:
  int rope_mode_;
  bool has_depths_;
  float eps_;
  int32_t rope_dims_;
  float rope_scale_;
  float mscale_;
  int32_t offset_;
};

}  // namespace
}  // namespace mlx::core::qwen4_ops

extern "C" mlx_array* mlx_qwen4_qsa_sparse_sdpa_cuda(
    mlx_array* q_h, mlx_array* k_h, mlx_array* v_h,
    mlx_array* iq_h, mlx_array* pooled_k_h, mlx_array* tree_mask_h,
    int32_t kv_len, int32_t num_blocks, float scale, float idx_scale,
    int32_t mask_mode) {
  try {
    using namespace mlx::core;
    using namespace mlx::core::qwen4_ops;
    if (!q_h || !k_h || !v_h || !iq_h || !pooled_k_h ||
        !(idx_scale > 0.0f) || (mask_mode != 0 && mask_mode != 1) ||
        default_device() != Device::gpu ||
        cu::device(Device::gpu).compute_capability_major() < 8) {
      return nullptr;
    }
    const auto& q = *reinterpret_cast<array*>(q_h);
    const auto& k = *reinterpret_cast<array*>(k_h);
    const auto& v = *reinterpret_cast<array*>(v_h);
    const auto& iq = *reinterpret_cast<array*>(iq_h);
    const auto& pooled_k = *reinterpret_cast<array*>(pooled_k_h);
    if (q.dtype() != bfloat16 || k.dtype() != bfloat16 || v.dtype() != bfloat16 ||
        iq.dtype() != bfloat16 || pooled_k.dtype() != bfloat16 ||
        q.ndim() != 4 || k.ndim() != 4 || v.ndim() != 4) {
      return nullptr;
    }
    const int B = q.shape(0);
    const int Hq = q.shape(1);
    const int Q_len = q.shape(2);
    const int D = q.shape(3);
    const int Hkv = k.shape(1);
    if (B != 1 || Hkv <= 0 || Hq < Hkv || Hq % Hkv != 0 || D != 256 ||
        Q_len < 1 || Q_len > 65535 ||
        k.shape(0) != 1 || k.shape(3) != 256 || v.shape() != k.shape() ||
        kv_len < Q_len || kv_len > k.shape(2) || num_blocks < 0) {
      return nullptr;
    }
    const int gqa = Hq / Hkv;
    if (gqa < 1 || gqa > 16) {
      return nullptr;
    }
    const bool iq_ok =
        (iq.ndim() == 4 && iq.shape(0) == 1 && iq.shape(1) == 4 &&
         iq.shape(2) == Q_len && iq.shape(3) == 128) ||
        (iq.ndim() == 3 && iq.shape(0) == 4 && iq.shape(1) == Q_len &&
         iq.shape(2) == 128);
    const bool pk_ok =
        (pooled_k.ndim() == 2 && pooled_k.shape(0) >= num_blocks &&
         pooled_k.shape(1) == 128) ||
        (pooled_k.ndim() == 3 && pooled_k.shape(0) == 1 &&
         pooled_k.shape(1) >= num_blocks && pooled_k.shape(2) == 128);
    if (!iq_ok || !pk_ok) {
      return nullptr;
    }

    std::vector<array> inputs{q, k, v, iq, pooled_k};
    if (mask_mode == 1) {
      if (!tree_mask_h || Q_len > 16) {
        return nullptr;
      }
      const auto& tm = *reinterpret_cast<array*>(tree_mask_h);
      if (tm.dtype() != uint32 || tm.ndim() != 1 || tm.shape(0) != Q_len) {
        return nullptr;
      }
      inputs.push_back(tm);
    } else if (tree_mask_h != nullptr) {
      return nullptr;
    }

    auto result = array(
        q.shape(), bfloat16,
        std::make_shared<Qwen4QsaSparseSdpaCuda>(
            default_stream(Device::gpu), kv_len, num_blocks, scale, mask_mode),
        std::move(inputs));
    return reinterpret_cast<mlx_array*>(new array(std::move(result)));
  } catch (const std::exception& e) {
    std::fprintf(stderr, "mlx_qwen4_qsa_sparse_sdpa_cuda: %s\n", e.what());
    return nullptr;
  }
}

extern "C" mlx_array* mlx_qwen4_index_kpool_compress_cuda(
    mlx_array* raw_h,
    mlx_array* norm_w_h,
    mlx_array* inv_freq_h,
    int32_t rope_dims,
    float rope_base,
    float mscale,
    float eps,
    float weight_offset,
    int32_t start_pos,
    int32_t pos_stride,
    mlx_array* cos_tbl_h,
    mlx_array* sin_tbl_h) {
  try {
    using namespace mlx::core;
    using namespace mlx::core::qwen4_ops;
    const bool has_cos = (cos_tbl_h != nullptr);
    const bool has_sin = (sin_tbl_h != nullptr);
    if (has_cos != has_sin) {
      return nullptr;
    }
    const bool has_cos_sin = has_cos;
    const bool has_yarn = (inv_freq_h != nullptr);
    if (has_yarn && has_cos_sin) {
      return nullptr;
    }
    const int rope_mode = has_cos_sin ? 2 : (has_yarn ? 1 : 0);

    if (!raw_h || !norm_w_h || default_device() != Device::gpu ||
        !(eps > 0.0f) || !std::isfinite(eps) || !std::isfinite(weight_offset) ||
        (rope_mode != 2 && pos_stride < 0)) {
      return nullptr;
    }
    const auto& raw = *reinterpret_cast<array*>(raw_h);
    const auto& norm_w = *reinterpret_cast<array*>(norm_w_h);
    if (raw.dtype() != bfloat16 || raw.ndim() != 2 ||
        (norm_w.dtype() != float32 && norm_w.dtype() != bfloat16) ||
        norm_w.ndim() != 1) {
      return nullptr;
    }
    const int rows = raw.shape(0);
    const int D = raw.shape(1);
    const int blocks = rows / 4;
    if (rows <= 0 || (rows % 4) != 0 || blocks > 65535 || D < 2 || D > 512 ||
        norm_w.shape(0) != D || rope_dims < 0 || rope_dims > D ||
        (rope_dims & 1) != 0) {
      return nullptr;
    }
    std::vector<array> inputs;
    inputs.reserve(rope_mode == 2 ? 4 : (rope_mode == 1 ? 3 : 2));
    inputs.push_back(raw);
    inputs.push_back(norm_w);
    if (rope_mode == 2) {
      if (rope_dims < 2) {
        return nullptr;
      }
      const auto& cos_tbl = *reinterpret_cast<array*>(cos_tbl_h);
      const auto& sin_tbl = *reinterpret_cast<array*>(sin_tbl_h);
      if (cos_tbl.dtype() != bfloat16 || sin_tbl.dtype() != bfloat16 ||
          cos_tbl.ndim() != 2 || sin_tbl.ndim() != 2 ||
          cos_tbl.shape(0) != blocks || cos_tbl.shape(1) != rope_dims / 2 ||
          sin_tbl.shape() != cos_tbl.shape()) {
        return nullptr;
      }
      inputs.push_back(cos_tbl);
      inputs.push_back(sin_tbl);
    } else if (rope_mode == 1) {
      const auto& inv_freq = *reinterpret_cast<array*>(inv_freq_h);
      if (rope_dims < 2 || inv_freq.dtype() != float32 ||
          inv_freq.ndim() != 1 || inv_freq.shape(0) != rope_dims / 2 ||
          !(mscale > 0.0f) || !std::isfinite(mscale)) {
        return nullptr;
      }
      inputs.push_back(inv_freq);
    } else {
      if (rope_dims > 0 && (!(rope_base > 0.0f) || !std::isfinite(rope_base))) {
        return nullptr;
      }
    }

    auto result = array(
        Shape{blocks, D},
        bfloat16,
        std::make_shared<Qwen4IndexKpoolCompressCuda>(
            default_stream(Device::gpu),
            rope_mode,
            rope_dims,
            rope_base,
            mscale,
            eps,
            weight_offset,
            start_pos,
            pos_stride),
        std::move(inputs));
    return reinterpret_cast<mlx_array*>(new array(std::move(result)));
  } catch (const std::exception& e) {
    std::fprintf(stderr, "mlx_qwen4_index_kpool_compress_cuda: %s\n", e.what());
    return nullptr;
  }
}

extern "C" mlx_array* mlx_qwen4_index_kpool_compress_gather_cuda(
    mlx_array* ik_all_h,
    const mlx_array* const* tail_rows_h,
    int32_t num_tail_slots,
    mlx_array* src_indices_h,
    mlx_array* block_positions_h,
    mlx_array* norm_w_h,
    mlx_array* inv_freq_h,
    int32_t rope_dims,
    float rope_base,
    float mscale,
    float eps,
    float weight_offset) {
  try {
    using namespace mlx::core;
    using namespace mlx::core::qwen4_ops;
    if (!ik_all_h || !src_indices_h || !block_positions_h || !norm_w_h ||
        num_tail_slots < 0 || num_tail_slots > 12 ||
        (num_tail_slots > 0 && !tail_rows_h) ||
        default_device() != Device::gpu || !(rope_base > 0.0f) ||
        !(eps > 0.0f)) {
      return nullptr;
    }
    const auto& ik_all = *reinterpret_cast<array*>(ik_all_h);
    const auto& src_indices = *reinterpret_cast<array*>(src_indices_h);
    const auto& block_positions = *reinterpret_cast<array*>(block_positions_h);
    const auto& norm_w = *reinterpret_cast<array*>(norm_w_h);
    if (ik_all.dtype() != bfloat16 || ik_all.ndim() != 2 ||
        src_indices.dtype() != int32 || src_indices.ndim() != 2 ||
        src_indices.shape(1) != 4 || block_positions.dtype() != int32 ||
        block_positions.ndim() != 1 ||
        (norm_w.dtype() != float32 && norm_w.dtype() != bfloat16) ||
        norm_w.ndim() != 1) {
      return nullptr;
    }
    const int T_tot = ik_all.shape(0);
    const int D = ik_all.shape(1);
    const int E = src_indices.shape(0);
    if (T_tot <= 0 || E <= 0 || E > 65535 || block_positions.shape(0) != E ||
        D < 2 || D > 512 || norm_w.shape(0) != D || rope_dims < 0 ||
        rope_dims > D || (rope_dims & 1) != 0) {
      return nullptr;
    }
    const bool has_yarn = (inv_freq_h != nullptr);
    std::vector<array> inputs;
    inputs.reserve(4 + num_tail_slots + (has_yarn ? 1 : 0));
    inputs.push_back(ik_all);
    inputs.push_back(src_indices);
    inputs.push_back(block_positions);
    inputs.push_back(norm_w);
    for (int s = 0; s < num_tail_slots; ++s) {
      if (!tail_rows_h[s]) return nullptr;
      const auto& t = *reinterpret_cast<const array*>(tail_rows_h[s]);
      const bool t_ok = t.dtype() == bfloat16 &&
          ((t.ndim() == 1 && t.shape(0) == D) ||
           (t.ndim() == 2 && t.shape(0) == 1 && t.shape(1) == D));
      if (!t_ok) return nullptr;
      inputs.push_back(reshape(t, {D}));
    }
    if (has_yarn) {
      const auto& inv_freq = *reinterpret_cast<array*>(inv_freq_h);
      if (rope_dims < 2 || inv_freq.dtype() != float32 ||
          inv_freq.ndim() != 1 || inv_freq.shape(0) != rope_dims / 2 ||
          !(mscale > 0.0f) || !std::isfinite(mscale)) {
        return nullptr;
      }
      inputs.push_back(inv_freq);
    }

    auto result = array(
        Shape{E, D},
        bfloat16,
        std::make_shared<Qwen4IndexKpoolCompressGatherCuda>(
            default_stream(Device::gpu),
            has_yarn,
            num_tail_slots,
            rope_dims,
            rope_base,
            mscale,
            eps,
            weight_offset),
        std::move(inputs));
    return reinterpret_cast<mlx_array*>(new array(std::move(result)));
  } catch (const std::exception& e) {
    std::fprintf(
        stderr, "mlx_qwen4_index_kpool_compress_gather_cuda: %s\n", e.what());
    return nullptr;
  }
}

extern "C" bool mlx_qwen4_qk_norm_rope_kv_store_yarn_cuda(
    mlx_array* q_in_h,
    mlx_array* k_in_h,
    mlx_array* v_in_h,
    mlx_array* q_norm_w_h,
    mlx_array* k_norm_w_h,
    mlx_array* inv_freq_h,
    mlx_array* depths_h,
    mlx_array* k_cache_h,
    mlx_array* v_cache_h,
    float eps,
    int32_t rope_dims,
    float rope_scale,
    float mscale,
    int32_t offset,
    mlx_array** out_q,
    mlx_array** out_k_cache,
    mlx_array** out_v_cache,
    mlx_array* cos_tbl_h,
    mlx_array* sin_tbl_h) {
  if (out_q) *out_q = nullptr;
  if (out_k_cache) *out_k_cache = nullptr;
  if (out_v_cache) *out_v_cache = nullptr;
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
    if (has_yarn == has_cos_sin) {
      return false;
    }
    const int rope_mode = has_cos_sin ? 2 : 1;

    if (!q_in_h || !k_in_h || !v_in_h || !q_norm_w_h || !k_norm_w_h ||
        !k_cache_h || !v_cache_h || !out_q || !out_k_cache ||
        !out_v_cache || default_device() != Device::gpu ||
        (rope_mode == 1 && (!(mscale > 0.0f) || !std::isfinite(mscale)))) {
      return false;
    }
    const auto& qa = *reinterpret_cast<array*>(q_in_h);
    const auto& ka = *reinterpret_cast<array*>(k_in_h);
    const auto& va = *reinterpret_cast<array*>(v_in_h);
    const auto& qw = *reinterpret_cast<array*>(q_norm_w_h);
    const auto& kw = *reinterpret_cast<array*>(k_norm_w_h);
    const auto& kc = *reinterpret_cast<array*>(k_cache_h);
    const auto& vc = *reinterpret_cast<array*>(v_cache_h);
    const bool w_ok = (qw.dtype() == kw.dtype()) &&
        (qw.dtype() == bfloat16 || qw.dtype() == float32);
    if (qa.dtype() != bfloat16 || ka.dtype() != bfloat16 ||
        va.dtype() != bfloat16 || !w_ok ||
        kc.dtype() != bfloat16 || vc.dtype() != bfloat16) {
      return false;
    }
    if (qa.ndim() != 4 || ka.ndim() != 4 || va.ndim() != 4 || qw.ndim() != 1 ||
        kw.ndim() != 1 || kc.ndim() != 4 || vc.ndim() != 4) {
      return false;
    }
    const int B = qa.shape(0);
    const int T = qa.shape(1);
    const int Hq = qa.shape(2);
    const int D = qa.shape(3);
    const int Hkv = ka.shape(2);
    const int cap = kc.shape(2);
    if (B < 1 || T < 1 || Hq < 1 || Hkv < 1 || D < 2 || D > 1024 ||
        (D & 1) != 0 || ka.shape() != Shape{B, T, Hkv, D} ||
        va.shape() != Shape{B, T, Hkv, D} || qw.shape() != Shape{D} ||
        kw.shape() != Shape{D} || kc.shape() != Shape{B, Hkv, cap, D} ||
        vc.shape() != Shape{B, Hkv, cap, D} || kc.strides(3) != 1 ||
        vc.strides(3) != 1 || offset < 0 || int64_t(offset) + T > cap ||
        rope_dims < 2 || rope_dims > D || (rope_dims & 1) != 0) {
      return false;
    }
    bool has_depths = false;
    std::vector<array> inputs{qa, ka, va, qw, kw, kc, vc};
    if (rope_mode == 1) {
      const auto& inv_freq = *reinterpret_cast<array*>(inv_freq_h);
      if (inv_freq.dtype() != float32 || inv_freq.ndim() != 1 ||
          inv_freq.shape(0) != rope_dims / 2) {
        return false;
      }
      inputs.push_back(inv_freq);
      if (depths_h != nullptr) {
        const auto& depths = *reinterpret_cast<array*>(depths_h);
        if (depths.dtype() != int32 || depths.ndim() != 1 ||
            depths.shape(0) != T) {
          return false;
        }
        inputs.push_back(depths);
        has_depths = true;
      }
    } else {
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
    }

    auto stream = default_stream(Device::gpu);
    auto outputs = array::make_arrays(
        {Shape{B, Hq, T, D}, kc.shape(), vc.shape()},
        {bfloat16, bfloat16, bfloat16},
        std::make_shared<Qwen4QkNormRopeKvStoreYarnCuda>(
            stream, rope_mode, has_depths, eps, rope_dims, rope_scale, mscale,
            offset),
        std::move(inputs));
    *out_q = reinterpret_cast<mlx_array*>(new array(std::move(outputs[0])));
    *out_k_cache = reinterpret_cast<mlx_array*>(new array(std::move(outputs[1])));
    *out_v_cache = reinterpret_cast<mlx_array*>(new array(std::move(outputs[2])));
    return true;
  } catch (const std::exception& e) {
    std::fprintf(
        stderr, "mlx_qwen4_qk_norm_rope_kv_store_yarn_cuda: %s\n", e.what());
    return false;
  }
}

#else

extern "C" mlx_array* mlx_qwen4_qsa_sparse_sdpa_cuda(
    mlx_array* q_h, mlx_array* k_h, mlx_array* v_h,
    mlx_array* iq_h, mlx_array* pooled_k_h, mlx_array* tree_mask_h,
    int32_t kv_len, int32_t num_blocks, float scale, float idx_scale,
    int32_t mask_mode) {
  (void)q_h; (void)k_h; (void)v_h; (void)iq_h; (void)pooled_k_h;
  (void)tree_mask_h; (void)kv_len; (void)num_blocks; (void)scale;
  (void)idx_scale; (void)mask_mode;
  return nullptr;
}

extern "C" mlx_array* mlx_qwen4_index_kpool_compress_cuda(
    mlx_array* raw_h,
    mlx_array* norm_w_h,
    mlx_array* inv_freq_h,
    int32_t rope_dims,
    float rope_base,
    float mscale,
    float eps,
    float weight_offset,
    int32_t start_pos,
    int32_t pos_stride,
    mlx_array* cos_tbl_h,
    mlx_array* sin_tbl_h) {
  (void)raw_h; (void)norm_w_h; (void)inv_freq_h; (void)rope_dims;
  (void)rope_base; (void)mscale; (void)eps; (void)weight_offset;
  (void)start_pos; (void)pos_stride; (void)cos_tbl_h; (void)sin_tbl_h;
  return nullptr;
}

extern "C" mlx_array* mlx_qwen4_index_kpool_compress_gather_cuda(
    mlx_array* ik_all_h,
    const mlx_array* const* tail_rows_h,
    int32_t num_tail_slots,
    mlx_array* src_indices_h,
    mlx_array* block_positions_h,
    mlx_array* norm_w_h,
    mlx_array* inv_freq_h,
    int32_t rope_dims,
    float rope_base,
    float mscale,
    float eps,
    float weight_offset) {
  (void)ik_all_h; (void)tail_rows_h; (void)num_tail_slots;
  (void)src_indices_h; (void)block_positions_h; (void)norm_w_h;
  (void)inv_freq_h; (void)rope_dims; (void)rope_base; (void)mscale;
  (void)eps; (void)weight_offset;
  return nullptr;
}

extern "C" bool mlx_qwen4_qk_norm_rope_kv_store_yarn_cuda(
    mlx_array* q_in_h,
    mlx_array* k_in_h,
    mlx_array* v_in_h,
    mlx_array* q_norm_w_h,
    mlx_array* k_norm_w_h,
    mlx_array* inv_freq_h,
    mlx_array* depths_h,
    mlx_array* k_cache_h,
    mlx_array* v_cache_h,
    float eps,
    int32_t rope_dims,
    float rope_scale,
    float mscale,
    int32_t offset,
    mlx_array** out_q,
    mlx_array** out_k_cache,
    mlx_array** out_v_cache,
    mlx_array* cos_tbl_h,
    mlx_array* sin_tbl_h) {
  if (out_q) *out_q = nullptr;
  if (out_k_cache) *out_k_cache = nullptr;
  if (out_v_cache) *out_v_cache = nullptr;
  (void)q_in_h; (void)k_in_h; (void)v_in_h; (void)q_norm_w_h; (void)k_norm_w_h;
  (void)inv_freq_h; (void)depths_h; (void)k_cache_h; (void)v_cache_h;
  (void)eps; (void)rope_dims; (void)rope_scale; (void)mscale; (void)offset;
  (void)cos_tbl_h; (void)sin_tbl_h;
  return false;
}

#endif
