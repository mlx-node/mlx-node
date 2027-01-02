#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

#include "cuda/nemochonk/common.h"

#ifdef MLX_NODE_CUDA_ENABLED

#include <cstdlib>
#include <deque>
#include <iostream>
#include <string>
#include <string_view>
#include <typeinfo>

namespace mlx_node::nemochonk_cuda {

namespace {

using namespace mlx::core;

static const char kNemochonkDsaCudaSrc[] =
#include "cuda/ptx_helpers.cu.inc"
#include "cuda/nemochonk/dsa.cu.inc"
    ;

bool dsa_disk_cache_enabled() {
  static const bool enabled = []() {
#if defined(_WIN32)
    wchar_t buf[16] = {};
    DWORD len = GetEnvironmentVariableW(L"MLX_CUDA_DISK_CACHE", buf, 16);
    if (len == 1 && buf[0] == L'0') {
      return false;
    }
    return true;
#else
    const char* v = std::getenv("MLX_CUDA_DISK_CACHE");
    return !(v && v[0] == '0' && v[1] == '\0');
#endif
  }();
  return enabled;
}

CUfunction dsa_kernel(cu::Device& device, std::string_view entry) {
  struct DeviceKernelTable {
    std::deque<std::string> entry_storage;
    std::unordered_map<std::string_view, CUfunction> kernels;
  };

  const int dev_id = device.cuda_device();
  thread_local std::unordered_map<int, std::shared_ptr<const DeviceKernelTable>>
      tl_tables;

  if (auto it = tl_tables.find(dev_id); it != tl_tables.end()) {
    const auto& kernels = it->second->kernels;
    if (auto kit = kernels.find(entry); kit != kernels.end()) {
      return kit->second;
    }
  }

  static auto* mu = new std::mutex();
  static auto* dev_tables =
      new std::unordered_map<int, std::shared_ptr<const DeviceKernelTable>>();

  std::shared_ptr<const DeviceKernelTable> table;
  {
    std::lock_guard<std::mutex> lk(*mu);
    if (auto it = dev_tables->find(dev_id); it != dev_tables->end()) {
      table = it->second;
    } else {
      static constexpr const char* kAllDsaEntries[] = {
          // 1. FP8 E4M3FN + UE8M0 round-trip & quantize
          "nc_dsa_fp8_roundtrip_128_cuda",
          "nc_dsa_fp8_quantize_128_cuda",
          // 2. Fused KV (0=BF16, 1=INT8, 2=FP8) + Indexer Key (0=BF16, 1=FP8RT, 2=FP8) store
          "nc_dsa_kv_index_store_cuda<0, 0>",
          "nc_dsa_kv_index_store_cuda<0, 1>",
          "nc_dsa_kv_index_store_cuda<0, 2>",
          "nc_dsa_kv_index_store_cuda<1, 0>",
          "nc_dsa_kv_index_store_cuda<1, 1>",
          "nc_dsa_kv_index_store_cuda<1, 2>",
          "nc_dsa_kv_index_store_cuda<2, 0>",
          "nc_dsa_kv_index_store_cuda<2, 1>",
          "nc_dsa_kv_index_store_cuda<2, 2>",
          // 2b. Decoupled Paged Hot-KV + Optional Linear VRAM Index store (-1=KV-only)
          "nc_dsa_kv_index_store_decoupled_cuda<0, -1>",
          "nc_dsa_kv_index_store_decoupled_cuda<0, 0>",
          "nc_dsa_kv_index_store_decoupled_cuda<0, 1>",
          "nc_dsa_kv_index_store_decoupled_cuda<0, 2>",
          "nc_dsa_kv_index_store_decoupled_cuda<1, -1>",
          "nc_dsa_kv_index_store_decoupled_cuda<1, 0>",
          "nc_dsa_kv_index_store_decoupled_cuda<1, 1>",
          "nc_dsa_kv_index_store_decoupled_cuda<1, 2>",
          "nc_dsa_kv_index_store_decoupled_cuda<2, -1>",
          "nc_dsa_kv_index_store_decoupled_cuda<2, 0>",
          "nc_dsa_kv_index_store_decoupled_cuda<2, 1>",
          "nc_dsa_kv_index_store_decoupled_cuda<2, 2>",
          // 3. Indexer SIMD scorer <W_F32, HAS_OVERLAY, IDX_FP8>
          "nc_dsa_indexer_score_simd_cuda<false, false, false>",
          "nc_dsa_indexer_score_simd_cuda<false, false, true>",
          "nc_dsa_indexer_score_simd_cuda<false, true, false>",
          "nc_dsa_indexer_score_simd_cuda<false, true, true>",
          "nc_dsa_indexer_score_simd_cuda<true, false, false>",
          "nc_dsa_indexer_score_simd_cuda<true, false, true>",
          "nc_dsa_indexer_score_simd_cuda<true, true, false>",
          "nc_dsa_indexer_score_simd_cuda<true, true, true>",
          // 4. Indexer Shared-K multi-query decode/verify scorer <W_F32, HAS_OVERLAY, IDX_FP8>
          "nc_dsa_indexer_score_decode_sharedk_cuda<false, false, false>",
          "nc_dsa_indexer_score_decode_sharedk_cuda<false, false, true>",
          "nc_dsa_indexer_score_decode_sharedk_cuda<false, true, false>",
          "nc_dsa_indexer_score_decode_sharedk_cuda<false, true, true>",
          "nc_dsa_indexer_score_decode_sharedk_cuda<true, false, false>",
          "nc_dsa_indexer_score_decode_sharedk_cuda<true, false, true>",
          "nc_dsa_indexer_score_decode_sharedk_cuda<true, true, false>",
          "nc_dsa_indexer_score_decode_sharedk_cuda<true, true, true>",
          // 5. Indexer Tensor Core m16n8k16 BF16 scorer
          "nc_dsa_indexer_score_tc_cuda<false, false, 1>",
          "nc_dsa_indexer_score_tc_cuda<false, false, 2>",
          "nc_dsa_indexer_score_tc_cuda<false, false, 4>",
          "nc_dsa_indexer_score_tc_cuda<false, false, 8>",
          "nc_dsa_indexer_score_tc_cuda<false, false, 16>",
          "nc_dsa_indexer_score_tc_cuda<false, true, 1>",
          "nc_dsa_indexer_score_tc_cuda<false, true, 2>",
          "nc_dsa_indexer_score_tc_cuda<false, true, 4>",
          "nc_dsa_indexer_score_tc_cuda<false, true, 8>",
          "nc_dsa_indexer_score_tc_cuda<false, true, 16>",
          "nc_dsa_indexer_score_tc_cuda<true, false, 1>",
          "nc_dsa_indexer_score_tc_cuda<true, false, 2>",
          "nc_dsa_indexer_score_tc_cuda<true, false, 4>",
          "nc_dsa_indexer_score_tc_cuda<true, false, 8>",
          "nc_dsa_indexer_score_tc_cuda<true, false, 16>",
          "nc_dsa_indexer_score_tc_cuda<true, true, 1>",
          "nc_dsa_indexer_score_tc_cuda<true, true, 2>",
          "nc_dsa_indexer_score_tc_cuda<true, true, 4>",
          "nc_dsa_indexer_score_tc_cuda<true, true, 8>",
          "nc_dsa_indexer_score_tc_cuda<true, true, 16>",
          // 5b. Indexer Tensor Core m16n8k32.e4m3 FP8 scorer
          "nc_dsa_indexer_score_tc_fp8_cuda<false, false, 1>",
          "nc_dsa_indexer_score_tc_fp8_cuda<false, false, 2>",
          "nc_dsa_indexer_score_tc_fp8_cuda<false, false, 4>",
          "nc_dsa_indexer_score_tc_fp8_cuda<false, false, 8>",
          "nc_dsa_indexer_score_tc_fp8_cuda<false, false, 16>",
          "nc_dsa_indexer_score_tc_fp8_cuda<false, true, 1>",
          "nc_dsa_indexer_score_tc_fp8_cuda<false, true, 2>",
          "nc_dsa_indexer_score_tc_fp8_cuda<false, true, 4>",
          "nc_dsa_indexer_score_tc_fp8_cuda<false, true, 8>",
          "nc_dsa_indexer_score_tc_fp8_cuda<false, true, 16>",
          "nc_dsa_indexer_score_tc_fp8_cuda<true, false, 1>",
          "nc_dsa_indexer_score_tc_fp8_cuda<true, false, 2>",
          "nc_dsa_indexer_score_tc_fp8_cuda<true, false, 4>",
          "nc_dsa_indexer_score_tc_fp8_cuda<true, false, 8>",
          "nc_dsa_indexer_score_tc_fp8_cuda<true, false, 16>",
          "nc_dsa_indexer_score_tc_fp8_cuda<true, true, 1>",
          "nc_dsa_indexer_score_tc_fp8_cuda<true, true, 2>",
          "nc_dsa_indexer_score_tc_fp8_cuda<true, true, 4>",
          "nc_dsa_indexer_score_tc_fp8_cuda<true, true, 8>",
          "nc_dsa_indexer_score_tc_fp8_cuda<true, true, 16>",
          // 6-8. Signed-float 11-bit radix top-K (1-stage & 2-stage, single & dual SSD-KV)
          "nc_dsa_indexer_select_radix11_cuda",
          "nc_dsa_indexer_select_radix11_part_cuda",
          "nc_dsa_indexer_select_radix11_merge_cuda",
          "nc_dsa_score_mean_cuda",
          "nc_dsa_indexer_select_radix11_res_cuda",
          "nc_dsa_indexer_select_radix11_part_res_cuda",
          "nc_dsa_indexer_select_radix11_merge_res_cuda",
          "nc_dsa_indexer_select_radix11_bonus_cuda",
          "nc_dsa_indexer_select_radix11_part_bonus_cuda",
          // 9. Paged Split-K MQA <KV_FMT, USE_SPARSE>
          "nc_dsa_paged_mqa_splitk_cuda<0, false>",
          "nc_dsa_paged_mqa_splitk_cuda<0, true>",
          "nc_dsa_paged_mqa_splitk_cuda<1, false>",
          "nc_dsa_paged_mqa_splitk_cuda<1, true>",
          "nc_dsa_paged_mqa_splitk_cuda<2, false>",
          "nc_dsa_paged_mqa_splitk_cuda<2, true>",
          // 10. Flat + Overlay Split-K MQA
          "nc_dsa_flat_overlay_mqa_splitk_cuda<false>",
          "nc_dsa_flat_overlay_mqa_splitk_cuda<true>",
          // 11. Split-K MQA Reduce
          "nc_dsa_mqa_reduce_cuda",
          // 12-13. Tensor Core MQA (16-head Split-K Sparse & Dense + 4Q Dense Prefill)
          "nc_dsa_paged_mqa_prefill_sparse_tc_cuda<0, false>",
          "nc_dsa_paged_mqa_prefill_sparse_tc_cuda<0, true>",
          "nc_dsa_paged_mqa_prefill_sparse_tc_cuda<1, false>",
          "nc_dsa_paged_mqa_prefill_sparse_tc_cuda<1, true>",
          "nc_dsa_paged_mqa_prefill_sparse_tc_cuda<2, false>",
          "nc_dsa_paged_mqa_prefill_sparse_tc_cuda<2, true>",
          "nc_dsa_paged_mqa_prefill_dense_tc_cuda<0>",
          "nc_dsa_paged_mqa_prefill_dense_tc_cuda<1>",
          "nc_dsa_paged_mqa_prefill_dense_tc_cuda<2>",
          // 14-16. Multi-Lane Flat+Overlay DSA Indexer & MQA (MTP Draft)
          "nc_dsa_flat_overlay_indexer_score_lanes_cuda<false, false>",
          "nc_dsa_flat_overlay_indexer_score_lanes_cuda<false, true>",
          "nc_dsa_flat_overlay_indexer_score_lanes_cuda<true, false>",
          "nc_dsa_flat_overlay_indexer_score_lanes_cuda<true, true>",
          "nc_dsa_indexer_select_radix11_lanes_cuda",
          "nc_dsa_indexer_select_radix11_part_lanes_cuda",
          "nc_dsa_indexer_select_radix11_merge_lanes_cuda",
          "nc_dsa_flat_overlay_mqa_lanes_splitk_cuda<false>",
          "nc_dsa_flat_overlay_mqa_lanes_splitk_cuda<true>",
      };

      const std::string_view src(
          kNemochonkDsaCudaSrc, sizeof(kNemochonkDsaCudaSrc) - 1);
      static const uint64_t module_hash = [&]() {
        uint64_t h = cu::fnv1a_64(src);
        for (const char* name : kAllDsaEntries) {
          h ^= cu::fnv1a_64(name) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        }
        return h;
      }();
      const bool use_disk_cache = dsa_disk_cache_enabled();
      const std::string module_name = use_disk_cache
          ? ("mlx_node_nemochonk_dsa_" + std::to_string(module_hash) + "_" +
             cu::jit_cache_signature(device))
          : ("mlx_node_nemochonk_dsa_" + std::to_string(module_hash) + "_" +
             std::to_string(device.compute_capability_major()) + "_" +
             std::to_string(device.compute_capability_minor()));

      auto& module = cu::get_jit_module(
          device,
          module_name,
          [&] {
            std::vector<std::string> names;
            names.reserve(std::size(kAllDsaEntries));
            for (const char* name : kAllDsaEntries) {
              names.emplace_back(name);
            }
            return std::make_tuple(false, std::string(src), std::move(names));
          },
          /*use_disk_cache=*/use_disk_cache);

      auto built = std::make_shared<DeviceKernelTable>();
      built->kernels.reserve(std::size(kAllDsaEntries));
      for (const char* name : kAllDsaEntries) {
        CUfunction fn = module.get_kernel(name);
        built->entry_storage.emplace_back(name);
        built->kernels.emplace(
            std::string_view(built->entry_storage.back()), fn);
      }
      table = std::move(built);
      dev_tables->emplace(dev_id, table);
    }
  }

  tl_tables[dev_id] = table;
  if (auto kit = table->kernels.find(entry); kit != table->kernels.end()) {
    return kit->second;
  }
  throw std::runtime_error(
      "nemochonk_cuda dsa_kernel: unknown entry '" + std::string(entry) + "'");
}

// ============================================================================
// Persistent Per-(Device, Stream) DSA Workspace
// ============================================================================
struct NemochonkDsaWorkspace {
  std::mutex mu;
  uint64_t use_gen = 0;

  size_t cap_scores = 0;
  std::optional<array> scores;       // [cap_scores] float32

  size_t cap_cand = 0;
  std::optional<array> cand_ids;     // [cap_cand] int32
  std::optional<array> cand_scores;  // [cap_cand] uint32 (ordered radix keys)

  size_t cap_q_round = 0;
  std::optional<array> q_round;      // [cap_q_round, 128] bfloat16

  size_t cap_q_fp8 = 0;
  std::optional<array> q_fp8;        // [cap_q_fp8, 128] uint8
  std::optional<array> q_fp8_scales; // [cap_q_fp8] uint8

  size_t cap_mqa_part = 0;
  std::optional<array> partial_o;    // [cap_mqa_part, 256] float32
  std::optional<array> partial_m;    // [cap_mqa_part] float32
  std::optional<array> partial_l;    // [cap_mqa_part] float32

  size_t cap_row_delta = 0;
  std::optional<array> row_delta;    // [cap_row_delta] float32 (dual top-K bonus)

  static size_t bucket_elems(size_t need, size_t b0, size_t step) {
    if (need <= b0) {
      return b0;
    }
    return ((need + step - 1u) / step) * step;
  }

  size_t allocated_bytes_locked() const {
    size_t total = 0;
    if (scores) total += scores->nbytes();
    if (cand_ids) total += cand_ids->nbytes();
    if (cand_scores) total += cand_scores->nbytes();
    if (q_round) total += q_round->nbytes();
    if (q_fp8) total += q_fp8->nbytes();
    if (q_fp8_scales) total += q_fp8_scales->nbytes();
    if (partial_o) total += partial_o->nbytes();
    if (partial_m) total += partial_m->nbytes();
    if (partial_l) total += partial_l->nbytes();
    if (row_delta) total += row_delta->nbytes();
    return total;
  }

  void reset_locked() {
    scores.reset();
    cand_ids.reset();
    cand_scores.reset();
    q_round.reset();
    q_fp8.reset();
    q_fp8_scales.reset();
    partial_o.reset();
    partial_m.reset();
    partial_l.reset();
    row_delta.reset();
    cap_scores = 0;
    cap_cand = 0;
    cap_q_round = 0;
    cap_q_fp8 = 0;
    cap_mqa_part = 0;
    cap_row_delta = 0;
  }

  // Release oversized prefill buffers on idle while keeping small decode/verify
  // scratch (<= keep_bytes total) resident so CUDA Graph addresses stay invariant.
  // Release `cand_ids` + `cand_scores` BEFORE `scores` so large prefill candidate
  // buffers (32-64 MiB) free first, then oversized `scores` (> 4 MiB) also frees
  // while decode `partial_o/m/l` (~1 MiB) and small decode `scores`/`cand` stay warm.
  void release_oversized_locked(size_t keep_bytes = kWorkspaceIdleResidentBytes) {
    if (allocated_bytes_locked() <= keep_bytes) {
      return;
    }
    if (cand_ids && allocated_bytes_locked() > keep_bytes) {
      cand_ids.reset();
      cand_scores.reset();
      cap_cand = 0;
    }
    if (scores &&
        (allocated_bytes_locked() > keep_bytes ||
         scores->nbytes() > (4ULL << 20))) {
      scores.reset();
      cap_scores = 0;
    }
    if (q_round && allocated_bytes_locked() > keep_bytes) {
      q_round.reset();
      cap_q_round = 0;
    }
    if (q_fp8 && allocated_bytes_locked() > keep_bytes) {
      q_fp8.reset();
      q_fp8_scales.reset();
      cap_q_fp8 = 0;
    }
    if (partial_o && allocated_bytes_locked() > keep_bytes) {
      partial_o.reset();
      partial_m.reset();
      partial_l.reset();
      cap_mqa_part = 0;
    }
    if (row_delta && allocated_bytes_locked() > keep_bytes) {
      row_delta.reset();
      cap_row_delta = 0;
    }
  }

  void ensure_locked(
      size_t need_scores,
      size_t need_cand,
      size_t need_q_round_rows,
      size_t need_mqa_part,
      cu::CommandEncoder& encoder,
      size_t need_q_fp8_rows = 0u,
      size_t need_row_delta = 0u) {
    const bool alloc_scores =
        (need_scores > 0 && (need_scores > cap_scores || !scores));
    const bool alloc_cand =
        (need_cand > 0 && (need_cand > cap_cand || !cand_ids || !cand_scores));
    const bool alloc_q_round =
        (need_q_round_rows > 0 && (need_q_round_rows > cap_q_round || !q_round));
    const bool alloc_q_fp8 =
        (need_q_fp8_rows > 0 &&
         (need_q_fp8_rows > cap_q_fp8 || !q_fp8 || !q_fp8_scales));
    const bool alloc_part =
        (need_mqa_part > 0 &&
         (need_mqa_part > cap_mqa_part || !partial_o || !partial_m || !partial_l));
    const bool alloc_row_delta =
        (need_row_delta > 0 && (need_row_delta > cap_row_delta || !row_delta));
    if (!alloc_scores && !alloc_cand && !alloc_q_round && !alloc_q_fp8 &&
        !alloc_part && !alloc_row_delta) {
      return;
    }

    size_t new_cap_scores = cap_scores;
    size_t new_cap_cand = cap_cand;
    size_t new_cap_q_round = cap_q_round;
    size_t new_cap_q_fp8 = cap_q_fp8;
    size_t new_cap_part = cap_mqa_part;
    size_t new_cap_row_delta = cap_row_delta;

    std::optional<array> new_scores;
    std::optional<array> new_cand_ids;
    std::optional<array> new_cand_scores;
    std::optional<array> new_q_round;
    std::optional<array> new_q_fp8;
    std::optional<array> new_q_fp8_scales;
    std::optional<array> new_partial_o;
    std::optional<array> new_partial_m;
    std::optional<array> new_partial_l;
    std::optional<array> new_row_delta;

    if (alloc_scores) {
      new_cap_scores = bucket_elems(need_scores, 65536u, 65536u);
      new_scores.emplace(alloc_persistent(
          {static_cast<int>(new_cap_scores)}, float32, encoder));
    }
    if (alloc_cand) {
      new_cap_cand = bucket_elems(need_cand, 65536u, 65536u);
      new_cand_ids.emplace(
          alloc_persistent({static_cast<int>(new_cap_cand)}, int32, encoder));
      new_cand_scores.emplace(
          alloc_persistent({static_cast<int>(new_cap_cand)}, uint32, encoder));
    }
    if (alloc_q_round) {
      new_cap_q_round = bucket_elems(need_q_round_rows, 64u, 1024u);
      new_q_round.emplace(alloc_persistent(
          {static_cast<int>(new_cap_q_round), 128}, bfloat16, encoder));
    }
    if (alloc_q_fp8) {
      new_cap_q_fp8 = bucket_elems(need_q_fp8_rows, 64u, 1024u);
      new_q_fp8.emplace(alloc_persistent(
          {static_cast<int>(new_cap_q_fp8), 128}, uint8, encoder));
      new_q_fp8_scales.emplace(alloc_persistent(
          {static_cast<int>(new_cap_q_fp8)}, uint8, encoder));
    }
    if (alloc_part) {
      new_cap_part = bucket_elems(need_mqa_part, 1024u, 512u);
      new_partial_o.emplace(alloc_persistent(
          {static_cast<int>(new_cap_part), 256}, float32, encoder));
      new_partial_m.emplace(
          alloc_persistent({static_cast<int>(new_cap_part)}, float32, encoder));
      new_partial_l.emplace(
          alloc_persistent({static_cast<int>(new_cap_part)}, float32, encoder));
    }
    if (alloc_row_delta) {
      new_cap_row_delta = bucket_elems(need_row_delta, 32u, 32u);
      new_row_delta.emplace(alloc_persistent(
          {static_cast<int>(new_cap_row_delta)}, float32, encoder));
    }

    auto retire = [&](std::optional<array>& opt) {
      if (opt) {
        encoder.add_temporary(std::move(*opt));
        opt.reset();
      }
    };
    if (alloc_scores) {
      retire(scores);
      scores = std::move(new_scores);
      cap_scores = new_cap_scores;
    }
    if (alloc_cand) {
      retire(cand_ids);
      retire(cand_scores);
      cand_ids = std::move(new_cand_ids);
      cand_scores = std::move(new_cand_scores);
      cap_cand = new_cap_cand;
    }
    if (alloc_q_round) {
      retire(q_round);
      q_round = std::move(new_q_round);
      cap_q_round = new_cap_q_round;
    }
    if (alloc_q_fp8) {
      retire(q_fp8);
      retire(q_fp8_scales);
      q_fp8 = std::move(new_q_fp8);
      q_fp8_scales = std::move(new_q_fp8_scales);
      cap_q_fp8 = new_cap_q_fp8;
    }
    if (alloc_part) {
      retire(partial_o);
      retire(partial_m);
      retire(partial_l);
      partial_o = std::move(new_partial_o);
      partial_m = std::move(new_partial_m);
      partial_l = std::move(new_partial_l);
      cap_mqa_part = new_cap_part;
    }
    if (alloc_row_delta) {
      retire(row_delta);
      row_delta = std::move(new_row_delta);
      cap_row_delta = new_cap_row_delta;
    }
  }
};

struct DsaWorkspaceRegistry {
  std::mutex mu;
  std::unordered_map<uint64_t, NemochonkDsaWorkspace> map;
};

DsaWorkspaceRegistry& dsa_workspace_registry() {
  static auto* reg = new DsaWorkspaceRegistry();
  return *reg;
}

void release_dsa_workspaces() {
  auto& reg = dsa_workspace_registry();
  std::vector<NemochonkDsaWorkspace*> entries;
  {
    std::lock_guard<std::mutex> lk(reg.mu);
    entries.reserve(reg.map.size());
    for (auto& kv : reg.map) {
      entries.push_back(&kv.second);
    }
  }
  for (auto* ws : entries) {
    std::lock_guard<std::mutex> wlk(ws->mu);
    ++ws->use_gen;
    ws->reset_locked();
  }
}

NemochonkDsaWorkspace& get_dsa_workspace(int dev, int stream_idx) {
  auto& reg = dsa_workspace_registry();
  static const bool registered = []() {
    mlx_cuda_register_workspace_cleaner(release_dsa_workspaces);
    return true;
  }();
  (void)registered;
  const uint64_t key =
      (static_cast<uint64_t>(static_cast<uint32_t>(dev)) << 32) |
      static_cast<uint32_t>(stream_idx);
  std::lock_guard<std::mutex> lk(reg.mu);
  return reg.map.try_emplace(key).first->second;
}

// Keep steady-state decode scratch (<= 16 MiB, matching kWorkspaceIdleResidentBytes)
// resident across idle periods so CUDA Graph buffer addresses stay pointer-invariant.
// Oversized prefill scratch (> 16 MiB) trims back cleanly on idle completion
// (freeing large candidate + prefill score buffers first).
constexpr size_t kDsaMaxResidentBytes = kWorkspaceIdleResidentBytes;

inline void schedule_dsa_idle_release(
    NemochonkDsaWorkspace& ws,
    uint64_t my_gen,
    size_t allocated_bytes,
    cu::CommandEncoder& encoder) {
  if (allocated_bytes <= kDsaMaxResidentBytes) {
    return;
  }
  encoder.add_completed_handler([&ws, my_gen]() {
    std::lock_guard<std::mutex> lk(ws.mu);
    if (ws.use_gen == my_gen &&
        ws.allocated_bytes_locked() > kDsaMaxResidentBytes) {
      ws.release_oversized_locked(kDsaMaxResidentBytes);
    }
  });
}

inline uint32_t round_up_32(uint32_t n) {
  return (n + 31u) & ~31u;
}

// Coarse power-of-2 bucketing for `max_keys` (`<= 2048 -> 2048`, then next
// power of 2, always clamped to `cap_keys`) so per-token `+1` context growth
// does not churn CUDA Graph launch dims, kernel variants, or workspaces.
inline uint32_t bucket_dsa_max_keys(uint32_t raw_max_keys, uint32_t cap_keys) {
  if (cap_keys == 0u) {
    return 0u;
  }
  uint32_t b = 2048u;
  if (raw_max_keys > 2048u) {
    while (b < raw_max_keys && b < (1u << 30)) {
      b <<= 1u;
    }
    if (b < raw_max_keys) {
      b = cap_keys;
    }
  }
  return std::min(b, cap_keys);
}

inline uint32_t choose_mqa_k_splits(
    uint32_t Q, uint32_t head_groups, uint32_t bucket_work_keys, int sm_count) {
  const uint32_t base_blocks = Q * head_groups;
  const uint32_t target_blocks =
      std::max<uint32_t>(96u, static_cast<uint32_t>(sm_count) * 2u);
  if (base_blocks >= target_blocks || bucket_work_keys < 256u) {
    return 1u;
  }
  // Fixed high-saturation split counts by Q so k_splits stays invariant across
  // growing decode contexts (no CUDA Graph topology churn or 1 <-> >1 flips).
  if (Q <= 2u) {
    return 16u;
  }
  if (Q <= 8u) {
    return 8u;
  }
  if (Q <= 16u) {
    return 4u;
  }
  const uint32_t min_splits =
      (target_blocks + base_blocks - 1u) / base_blocks;
  return std::max<uint32_t>(2u, std::min<uint32_t>(4u, min_splits));
}

inline uint32_t choose_tc_mqa_k_splits(
    uint32_t Q, uint32_t h_tiles, uint32_t work_keys, int sm_count) {
  const uint32_t base_blocks = Q * h_tiles;
  const uint32_t target_blocks =
      std::max<uint32_t>(48u, static_cast<uint32_t>(sm_count));
  if (Q >= 64u || work_keys < 128u || base_blocks >= target_blocks) {
    return 1u;
  }
  uint32_t want = 1u;
  if (base_blocks == 1u) {
    want = 32u;
  } else if (base_blocks == 2u) {
    want = 16u;
  } else if (base_blocks <= 4u) {
    want = 12u;
  } else if (base_blocks <= 8u) {
    want = 8u;
  } else if (base_blocks <= 16u) {
    want = 4u;
  } else {
    const uint32_t min_splits =
        (target_blocks + base_blocks - 1u) / base_blocks;
    want = std::max<uint32_t>(2u, std::min<uint32_t>(4u, min_splits));
  }
  const uint32_t max_by_keys = std::max<uint32_t>(1u, (work_keys + 63u) / 64u);
  return std::min(want, max_by_keys);
}

// Zero-copy strided-row check: trailing dims [1 .. ndim-1] must be tightly
// row-contiguous with product == inner_elems, and both the base pointer and
// outer row stride (in bytes, when shape(0) > 1) must meet `align_bytes`.
inline bool can_use_row_strided(
    const array& a, size_t inner_elems, size_t align_bytes) {
  if (a.ndim() < 2) {
    return false;
  }
  const size_t itemsize = a.itemsize();
  const uintptr_t ptr = reinterpret_cast<uintptr_t>(gpu_ptr<void>(a));
  if (a.nbytes() > 0 && (ptr & (align_bytes - 1u)) != 0u) {
    return false;
  }
  size_t expected_stride = 1u;
  for (int d = a.ndim() - 1; d >= 1; --d) {
    const int64_t dim = a.shape(d);
    if (dim <= 0) {
      return false;
    }
    if (dim > 1 && a.strides(d) != static_cast<int64_t>(expected_stride)) {
      return false;
    }
    expected_stride *= static_cast<size_t>(dim);
  }
  if (expected_stride != inner_elems) {
    return false;
  }
  if (a.shape(0) <= 1) {
    return true;
  }
  const int64_t s0 = a.strides(0);
  if (s0 < 0) {
    return false;
  }
  const uint64_t row_bytes = static_cast<uint64_t>(s0) * itemsize;
  return (row_bytes & (align_bytes - 1u)) == 0u;
}

template <size_t Align>
inline array prepare_row_strided(
    const array& in,
    size_t inner_elems,
    uint64_t& row_stride,
    Stream stream,
    cu::CommandEncoder& encoder) {
  if (can_use_row_strided(in, inner_elems, Align)) {
    row_stride = (in.shape(0) > 1)
        ? static_cast<uint64_t>(in.strides(0))
        : static_cast<uint64_t>(inner_elems);
    return in;
  }
  array c = cu::ensure_row_contiguous_aligned<Align>(in, stream, encoder);
  row_stride = static_cast<uint64_t>(inner_elems);
  return c;
}

// ============================================================================
// 1. FP8 E4M3FN + UE8M0 Round-Trip Primitive
// ============================================================================
class NemochonkFp8Roundtrip128Cuda final : public UnaryPrimitive {
 public:
  explicit NemochonkFp8Roundtrip128Cuda(Stream stream)
      : UnaryPrimitive(stream) {}

  DEFINE_NAME(NemochonkFp8Roundtrip128Cuda)

  bool is_equivalent(const Primitive& other) const override {
    return typeid(*this) == typeid(other);
  }

  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    return {inputs[0].shape()};
  }

  void eval_cpu(const std::vector<array>&, array&) override {
    throw std::runtime_error("NemochonkFp8Roundtrip128Cuda requires CUDA");
  }

  void eval_gpu(const std::vector<array>& inputs, array& out) override {
    auto& encoder = cu::get_command_encoder(stream());
    array x_b = cu::ensure_row_contiguous_aligned<16>(inputs[0], stream(), encoder);
    out.set_data(cu::malloc_async(out.nbytes(), encoder));

    const uint32_t total_rows = static_cast<uint32_t>(x_b.size() / 128u);
    if (total_rows == 0u) {
      return;
    }

    encoder.set_input_array(x_b);
    encoder.set_output_array(out);
    auto fn = dsa_kernel(encoder.device(), "nc_dsa_fp8_roundtrip_128_cuda");
    cu::KernelArgs args;
    args.append(x_b);
    args.append(out);
    args.append<uint32_t>(total_rows);
    encoder.add_kernel_node_raw(
        fn, dim3((total_rows + 3u) / 4u, 1, 1), dim3(128, 1, 1), {}, 0,
        args.args());
  }
};

// ============================================================================
// 1b. Per-128 FP8 E4M3FN + Upward-Pow2 UE8M0 Quantize Primitive
// ============================================================================
class NemochonkFp8Quantize128Cuda final : public Primitive {
 public:
  explicit NemochonkFp8Quantize128Cuda(Stream stream)
      : Primitive(stream) {}

  DEFINE_NAME(NemochonkFp8Quantize128Cuda)

  bool is_equivalent(const Primitive& other) const override {
    return typeid(*this) == typeid(other);
  }

  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    Shape sc_shape = inputs[0].shape();
    sc_shape.back() = 1;
    return {inputs[0].shape(), std::move(sc_shape)};
  }

  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error("NemochonkFp8Quantize128Cuda requires CUDA");
  }

  std::vector<array> vjp(
      const std::vector<array>&,
      const std::vector<array>&,
      const std::vector<int>&,
      const std::vector<array>&) override {
    throw std::runtime_error(
        "NemochonkFp8Quantize128Cuda is inference-only");
  }

  void eval_gpu(
      const std::vector<array>& inputs,
      std::vector<array>& outputs) override {
    auto& encoder = cu::get_command_encoder(stream());
    array x_b = cu::ensure_row_contiguous_aligned<16>(inputs[0], stream(), encoder);
    outputs[0].set_data(cu::malloc_async(outputs[0].nbytes(), encoder));
    outputs[1].set_data(cu::malloc_async(outputs[1].nbytes(), encoder));

    const uint32_t total_rows = static_cast<uint32_t>(x_b.size() / 128u);
    if (total_rows == 0u) {
      return;
    }

    encoder.set_input_array(x_b);
    encoder.set_output_array(outputs[0]);
    encoder.set_output_array(outputs[1]);
    auto fn = dsa_kernel(encoder.device(), "nc_dsa_fp8_quantize_128_cuda");
    cu::KernelArgs args;
    args.append(x_b);
    args.append(outputs[0]);
    args.append(outputs[1]);
    args.append<uint32_t>(total_rows);
    encoder.add_kernel_node_raw(
        fn, dim3((total_rows + 3u) / 4u, 1, 1), dim3(128, 1, 1), {}, 0,
        args.args());
  }
};

// ============================================================================
// 2. Fused In-Place Paged KV (BF16 / INT8 / FP8) + Indexer Key Store Primitive
// ============================================================================
class NemochonkDsaKvIndexStoreCuda final : public Primitive {
 public:
  NemochonkDsaKvIndexStoreCuda(Stream stream, uint32_t kv_fmt, uint32_t idx_fmt)
      : Primitive(stream),
        kv_fmt_(kv_fmt),
        idx_fmt_(idx_fmt) {}

  DEFINE_NAME(NemochonkDsaKvIndexStoreCuda)

  bool is_equivalent(const Primitive& other) const override {
    const auto* rhs = dynamic_cast<const NemochonkDsaKvIndexStoreCuda*>(&other);
    return rhs && kv_fmt_ == rhs->kv_fmt_ && idx_fmt_ == rhs->idx_fmt_;
  }

  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    // inputs: [k, v, k_idx, slot_mapping, key_cache, value_cache, index_cache,
    //          (k_scales, v_scales if kv_fmt_ != 0),
    //          (index_scales if idx_fmt_ == 2)]
    std::vector<Shape> shapes{
        inputs[4].shape(), inputs[5].shape(), inputs[6].shape()};
    size_t idx = 7u;
    if (kv_fmt_ != 0u) {
      shapes.push_back(inputs[idx++].shape());
      shapes.push_back(inputs[idx++].shape());
    }
    if (idx_fmt_ == 2u) {
      shapes.push_back(inputs[idx++].shape());
    }
    return shapes;
  }

  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error("NemochonkDsaKvIndexStoreCuda requires CUDA");
  }

  std::vector<array> vjp(
      const std::vector<array>&,
      const std::vector<array>&,
      const std::vector<int>&,
      const std::vector<array>&) override {
    throw std::runtime_error(
        "NemochonkDsaKvIndexStoreCuda is inference-only");
  }

  void eval_gpu(
      const std::vector<array>& inputs,
      std::vector<array>& outputs) override {
    const bool has_kv_scales = (kv_fmt_ != 0u);
    const bool has_idx_scales = (idx_fmt_ == 2u);
    const size_t ks_in_idx = 7u;
    const size_t vs_in_idx = 8u;
    const size_t is_in_idx = has_kv_scales ? 9u : 7u;
    const size_t num_dst =
        3u + (has_kv_scales ? 2u : 0u) + (has_idx_scales ? 1u : 0u);

    // Validate ALL destination cache planes upfront BEFORE aliasing ANY plane
    // or encoding work so a mixed-layout cache never partially mutates shared planes.
    for (size_t i = 0u; i < num_dst; ++i) {
      const array& dst_in = inputs[4u + i];
      size_t align = 16u;
      if (i >= 3u) {
        if (has_kv_scales && (i == 3u || i == 4u)) {
          align = (kv_fmt_ == 1u) ? 4u : 2u;
        } else {
          align = 1u;
        }
      }
      if (!dst_in.flags().row_contiguous ||
          (dst_in.nbytes() > 0 &&
           (reinterpret_cast<uintptr_t>(gpu_ptr<void>(dst_in)) &
            (align - 1u)) != 0u)) {
        throw std::runtime_error(
            "NemochonkDsaKvIndexStoreCuda: all destination cache planes must "
            "be aligned and row-contiguous for in-place update");
      }
    }

    // Verify no destination cache plane aliases another destination plane or any
    // read input.
    for (size_t i = 0u; i < num_dst; ++i) {
      const void* dp = gpu_ptr<void>(inputs[4u + i]);
      for (size_t j = i + 1u; j < num_dst; ++j) {
        if (dp == gpu_ptr<void>(inputs[4u + j])) {
          throw std::invalid_argument(
              "NemochonkDsaKvIndexStoreCuda: destination cache planes alias "
              "each other");
        }
      }
      for (size_t r = 0u; r < 4u; ++r) {
        if (dp == gpu_ptr<void>(inputs[r])) {
          throw std::invalid_argument(
              "NemochonkDsaKvIndexStoreCuda: destination cache plane aliases "
              "read input");
        }
      }
    }

    auto& encoder = cu::get_command_encoder(stream());
    const array& kc_in = inputs[4];
    const array& vc_in = inputs[5];
    const array& ic_in = inputs[6];
    const array* ks_ptr = has_kv_scales ? &inputs[ks_in_idx] : nullptr;
    const array* vs_ptr = has_kv_scales ? &inputs[vs_in_idx] : nullptr;
    const array* is_ptr = has_idx_scales ? &inputs[is_in_idx] : nullptr;

    // WAR safety: flush any uncommitted CUDA graph that read KV/scale/index
    // pools before mutating them in-place.
    mlx_node::inkling2_cuda::commit_if_kv_pool_read(
        encoder, kc_in, vc_in, ks_ptr, vs_ptr);
    mlx_node::inkling2_cuda::commit_if_pool_ptr_read(encoder, ic_in);
    if (is_ptr) {
      mlx_node::inkling2_cuda::commit_if_pool_ptr_read(encoder, *is_ptr);
    }

    uint64_t k_row_stride = 256ull;
    uint64_t v_row_stride = 256ull;
    uint64_t ki_row_stride = 128ull;
    array k_b = prepare_row_strided<16>(
        inputs[0], 256u, k_row_stride, stream(), encoder);
    array v_b = prepare_row_strided<16>(
        inputs[1], 256u, v_row_stride, stream(), encoder);
    array ki_b = prepare_row_strided<8>(
        inputs[2], 128u, ki_row_stride, stream(), encoder);
    array sm_b = cu::ensure_row_contiguous_aligned<4>(inputs[3], stream(), encoder);

    // Zero-copy in-place aliasing so LayerKVPool, VMM grow/shrink, and
    // PrefixDisk see the updated KV+index blocks directly.
    outputs[0].copy_shared_buffer(kc_in);
    outputs[1].copy_shared_buffer(vc_in);
    outputs[2].copy_shared_buffer(ic_in);
    const size_t is_out_idx = has_kv_scales ? 5u : 3u;
    if (has_kv_scales) {
      outputs[3].copy_shared_buffer(*ks_ptr);
      outputs[4].copy_shared_buffer(*vs_ptr);
    }
    if (has_idx_scales) {
      outputs[is_out_idx].copy_shared_buffer(*is_ptr);
    }

    const uint32_t T = static_cast<uint32_t>(k_b.shape(0));
    const uint32_t nb = static_cast<uint32_t>(kc_in.shape(0));
    const uint32_t block_size = static_cast<uint32_t>(kc_in.shape(2));

    encoder.set_input_array(k_b);
    encoder.set_input_array(v_b);
    encoder.set_input_array(ki_b);
    encoder.set_input_array(sm_b);
    encoder.set_output_array(outputs[0]);
    encoder.set_output_array(outputs[1]);
    encoder.set_output_array(outputs[2]);
    if (has_kv_scales) {
      encoder.set_output_array(outputs[3]);
      encoder.set_output_array(outputs[4]);
    }
    if (has_idx_scales) {
      encoder.set_output_array(outputs[is_out_idx]);
    }

    static constexpr const char* kEntries[3][3] = {
        {"nc_dsa_kv_index_store_cuda<0, 0>",
         "nc_dsa_kv_index_store_cuda<0, 1>",
         "nc_dsa_kv_index_store_cuda<0, 2>"},
        {"nc_dsa_kv_index_store_cuda<1, 0>",
         "nc_dsa_kv_index_store_cuda<1, 1>",
         "nc_dsa_kv_index_store_cuda<1, 2>"},
        {"nc_dsa_kv_index_store_cuda<2, 0>",
         "nc_dsa_kv_index_store_cuda<2, 1>",
         "nc_dsa_kv_index_store_cuda<2, 2>"},
    };
    auto fn = dsa_kernel(encoder.device(), kEntries[kv_fmt_][idx_fmt_]);

    cu::KernelArgs args;
    args.append(k_b);
    args.append(v_b);
    args.append(ki_b);
    args.append(sm_b);
    args.append(outputs[0]);
    args.append(outputs[1]);
    if (has_kv_scales) {
      args.append(outputs[3]);
      args.append(outputs[4]);
    } else {
      args.append<CUdeviceptr>(0);
      args.append<CUdeviceptr>(0);
    }
    args.append(outputs[2]);
    if (has_idx_scales) {
      args.append(outputs[is_out_idx]);
    } else {
      args.append<CUdeviceptr>(0);
    }
    args.append<uint32_t>(T);
    args.append<uint32_t>(nb);
    args.append<uint32_t>(block_size);
    args.append<uint64_t>(k_row_stride);
    args.append<uint64_t>(v_row_stride);
    args.append<uint64_t>(ki_row_stride);
    encoder.add_kernel_node_raw(
        fn, dim3(T, 1, 1), dim3(96, 1, 1), {}, 0, args.args());
  }

 private:
  uint32_t kv_fmt_;
  uint32_t idx_fmt_;
};

// ============================================================================
// 2b. Decoupled In-Place Paged Hot-KV + Optional Linear VRAM Index Store
// ============================================================================
class NemochonkDsaKvIndexStoreDecoupledCuda final : public Primitive {
 public:
  NemochonkDsaKvIndexStoreDecoupledCuda(
      Stream stream, uint32_t kv_fmt, int32_t idx_fmt)
      : Primitive(stream),
        kv_fmt_(kv_fmt),
        idx_fmt_(idx_fmt) {}

  DEFINE_NAME(NemochonkDsaKvIndexStoreDecoupledCuda)

  bool is_equivalent(const Primitive& other) const override {
    const auto* rhs =
        dynamic_cast<const NemochonkDsaKvIndexStoreDecoupledCuda*>(&other);
    return rhs && kv_fmt_ == rhs->kv_fmt_ && idx_fmt_ == rhs->idx_fmt_;
  }

  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    // inputs: [k, v, kv_slot_mapping, key_cache, value_cache,
    //          (k_scales, v_scales if kv_fmt_ != 0),
    //          (k_idx, idx_slot_mapping, index_cache if idx_fmt_ >= 0),
    //          (index_scales if idx_fmt_ == 2)]
    const bool has_kv_scales = (kv_fmt_ != 0u);
    const bool has_index = (idx_fmt_ >= 0);
    const bool has_idx_scales = (idx_fmt_ == 2);
    std::vector<Shape> shapes{inputs[3].shape(), inputs[4].shape()};
    size_t idx = 5u;
    if (has_kv_scales) {
      shapes.push_back(inputs[idx++].shape());
      shapes.push_back(inputs[idx++].shape());
    }
    if (has_index) {
      idx += 2u;  // skip k_idx, idx_slot_mapping
      shapes.push_back(inputs[idx++].shape());
      if (has_idx_scales) {
        shapes.push_back(inputs[idx++].shape());
      }
    }
    return shapes;
  }

  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error(
        "NemochonkDsaKvIndexStoreDecoupledCuda requires CUDA");
  }

  std::vector<array> vjp(
      const std::vector<array>&,
      const std::vector<array>&,
      const std::vector<int>&,
      const std::vector<array>&) override {
    throw std::runtime_error(
        "NemochonkDsaKvIndexStoreDecoupledCuda is inference-only");
  }

  void eval_gpu(
      const std::vector<array>& inputs,
      std::vector<array>& outputs) override {
    const bool has_kv_scales = (kv_fmt_ != 0u);
    const bool has_index = (idx_fmt_ >= 0);
    const bool has_idx_scales = (idx_fmt_ == 2);

    size_t cur = 5u;
    const size_t ks_in_idx = has_kv_scales ? cur++ : 0u;
    const size_t vs_in_idx = has_kv_scales ? cur++ : 0u;
    const size_t ki_in_idx = has_index ? cur++ : 0u;
    const size_t ism_in_idx = has_index ? cur++ : 0u;
    const size_t ic_in_idx = has_index ? cur++ : 0u;
    const size_t is_in_idx = has_idx_scales ? cur++ : 0u;

    std::vector<size_t> dst_indices{3u, 4u};
    std::vector<size_t> dst_aligns{16u, 16u};
    if (has_kv_scales) {
      const size_t sc_align = (kv_fmt_ == 1u) ? 4u : 2u;
      dst_indices.push_back(ks_in_idx);
      dst_indices.push_back(vs_in_idx);
      dst_aligns.push_back(sc_align);
      dst_aligns.push_back(sc_align);
    }
    if (has_index) {
      dst_indices.push_back(ic_in_idx);
      dst_aligns.push_back(16u);
      if (has_idx_scales) {
        dst_indices.push_back(is_in_idx);
        dst_aligns.push_back(1u);
      }
    }

    std::vector<size_t> read_indices{0u, 1u, 2u};
    if (has_index) {
      read_indices.push_back(ki_in_idx);
      read_indices.push_back(ism_in_idx);
    }

    for (size_t i = 0u; i < dst_indices.size(); ++i) {
      const array& dst_in = inputs[dst_indices[i]];
      const size_t align = dst_aligns[i];
      if (!dst_in.flags().row_contiguous ||
          (dst_in.nbytes() > 0 &&
           (reinterpret_cast<uintptr_t>(gpu_ptr<void>(dst_in)) &
            (align - 1u)) != 0u)) {
        throw std::runtime_error(
            "NemochonkDsaKvIndexStoreDecoupledCuda: all destination cache "
            "planes must be aligned and row-contiguous for in-place update");
      }
    }
    for (size_t i = 0u; i < dst_indices.size(); ++i) {
      const void* dp = gpu_ptr<void>(inputs[dst_indices[i]]);
      for (size_t j = i + 1u; j < dst_indices.size(); ++j) {
        if (dp == gpu_ptr<void>(inputs[dst_indices[j]])) {
          throw std::invalid_argument(
              "NemochonkDsaKvIndexStoreDecoupledCuda: destination cache "
              "planes alias each other");
        }
      }
      for (size_t r : read_indices) {
        if (dp == gpu_ptr<void>(inputs[r])) {
          throw std::invalid_argument(
              "NemochonkDsaKvIndexStoreDecoupledCuda: destination cache "
              "plane aliases read input");
        }
      }
    }

    auto& encoder = cu::get_command_encoder(stream());
    const array& kc_in = inputs[3];
    const array& vc_in = inputs[4];
    const array* ks_ptr = has_kv_scales ? &inputs[ks_in_idx] : nullptr;
    const array* vs_ptr = has_kv_scales ? &inputs[vs_in_idx] : nullptr;
    const array* ic_ptr = has_index ? &inputs[ic_in_idx] : nullptr;
    const array* is_ptr = has_idx_scales ? &inputs[is_in_idx] : nullptr;

    mlx_node::inkling2_cuda::commit_if_kv_pool_read(
        encoder, kc_in, vc_in, ks_ptr, vs_ptr);
    if (ic_ptr) {
      mlx_node::inkling2_cuda::commit_if_pool_ptr_read(encoder, *ic_ptr);
    }
    if (is_ptr) {
      mlx_node::inkling2_cuda::commit_if_pool_ptr_read(encoder, *is_ptr);
    }

    uint64_t k_row_stride = 256ull;
    uint64_t v_row_stride = 256ull;
    uint64_t ki_row_stride = 128ull;
    array k_b = prepare_row_strided<16>(
        inputs[0], 256u, k_row_stride, stream(), encoder);
    array v_b = prepare_row_strided<16>(
        inputs[1], 256u, v_row_stride, stream(), encoder);
    array kv_sm_b =
        cu::ensure_row_contiguous_aligned<4>(inputs[2], stream(), encoder);
    std::optional<array> ki_b;
    std::optional<array> idx_sm_b;
    if (has_index) {
      ki_b.emplace(prepare_row_strided<8>(
          inputs[ki_in_idx], 128u, ki_row_stride, stream(), encoder));
      idx_sm_b.emplace(cu::ensure_row_contiguous_aligned<4>(
          inputs[ism_in_idx], stream(), encoder));
    }

    outputs[0].copy_shared_buffer(kc_in);
    outputs[1].copy_shared_buffer(vc_in);
    size_t out_cur = 2u;
    const size_t ks_out_idx = has_kv_scales ? out_cur++ : 0u;
    const size_t vs_out_idx = has_kv_scales ? out_cur++ : 0u;
    const size_t ic_out_idx = has_index ? out_cur++ : 0u;
    const size_t is_out_idx = has_idx_scales ? out_cur++ : 0u;
    if (has_kv_scales) {
      outputs[ks_out_idx].copy_shared_buffer(*ks_ptr);
      outputs[vs_out_idx].copy_shared_buffer(*vs_ptr);
    }
    if (has_index) {
      outputs[ic_out_idx].copy_shared_buffer(*ic_ptr);
      if (has_idx_scales) {
        outputs[is_out_idx].copy_shared_buffer(*is_ptr);
      }
    }

    const uint32_t T = static_cast<uint32_t>(k_b.shape(0));
    const uint64_t kv_total_slots =
        static_cast<uint64_t>(kc_in.shape(0)) *
        static_cast<uint64_t>(kc_in.shape(2));
    const uint64_t idx_total_slots = has_index
        ? static_cast<uint64_t>(
              (ic_ptr->ndim() == 2) ? ic_ptr->shape(0) : ic_ptr->shape(1))
        : 0ull;

    encoder.set_input_array(k_b);
    encoder.set_input_array(v_b);
    encoder.set_input_array(kv_sm_b);
    if (has_index) {
      encoder.set_input_array(*ki_b);
      encoder.set_input_array(*idx_sm_b);
    }
    encoder.set_output_array(outputs[0]);
    encoder.set_output_array(outputs[1]);
    if (has_kv_scales) {
      encoder.set_output_array(outputs[ks_out_idx]);
      encoder.set_output_array(outputs[vs_out_idx]);
    }
    if (has_index) {
      encoder.set_output_array(outputs[ic_out_idx]);
      if (has_idx_scales) {
        encoder.set_output_array(outputs[is_out_idx]);
      }
    }

    static constexpr const char* kEntries[3][4] = {
        {"nc_dsa_kv_index_store_decoupled_cuda<0, -1>",
         "nc_dsa_kv_index_store_decoupled_cuda<0, 0>",
         "nc_dsa_kv_index_store_decoupled_cuda<0, 1>",
         "nc_dsa_kv_index_store_decoupled_cuda<0, 2>"},
        {"nc_dsa_kv_index_store_decoupled_cuda<1, -1>",
         "nc_dsa_kv_index_store_decoupled_cuda<1, 0>",
         "nc_dsa_kv_index_store_decoupled_cuda<1, 1>",
         "nc_dsa_kv_index_store_decoupled_cuda<1, 2>"},
        {"nc_dsa_kv_index_store_decoupled_cuda<2, -1>",
         "nc_dsa_kv_index_store_decoupled_cuda<2, 0>",
         "nc_dsa_kv_index_store_decoupled_cuda<2, 1>",
         "nc_dsa_kv_index_store_decoupled_cuda<2, 2>"},
    };
    auto fn = dsa_kernel(encoder.device(), kEntries[kv_fmt_][idx_fmt_ + 1]);

    cu::KernelArgs args;
    args.append(k_b);
    args.append(v_b);
    if (has_index) {
      args.append(*ki_b);
    } else {
      args.append<CUdeviceptr>(0);
    }
    args.append(kv_sm_b);
    if (has_index) {
      args.append(*idx_sm_b);
    } else {
      args.append<CUdeviceptr>(0);
    }
    args.append(outputs[0]);
    args.append(outputs[1]);
    if (has_kv_scales) {
      args.append(outputs[ks_out_idx]);
      args.append(outputs[vs_out_idx]);
    } else {
      args.append<CUdeviceptr>(0);
      args.append<CUdeviceptr>(0);
    }
    if (has_index) {
      args.append(outputs[ic_out_idx]);
      if (has_idx_scales) {
        args.append(outputs[is_out_idx]);
      } else {
        args.append<CUdeviceptr>(0);
      }
    } else {
      args.append<CUdeviceptr>(0);
      args.append<CUdeviceptr>(0);
    }
    args.append<uint32_t>(T);
    args.append<uint64_t>(kv_total_slots);
    args.append<uint64_t>(idx_total_slots);
    args.append<uint64_t>(k_row_stride);
    args.append<uint64_t>(v_row_stride);
    args.append<uint64_t>(ki_row_stride);
    encoder.add_kernel_node_raw(
        fn, dim3(T, 1, 1), dim3(has_index ? 96u : 64u, 1, 1), {}, 0,
        args.args());
  }

 private:
  uint32_t kv_fmt_;
  int32_t idx_fmt_;
};

static bool dsa_plane_is_aliasable_evaluated(const array& plane, size_t align) {
  return plane.flags().row_contiguous && ((plane.offset() & (align - 1u)) == 0u);
}

static bool dsa_plane_can_update_in_place_eager(
    const array& plane, size_t align) {
  if (plane.status() != array::Status::unscheduled || !plane.has_primitive()) {
    return dsa_plane_is_aliasable_evaluated(plane, align);
  }
  const auto& prim = plane.primitive();
  if (typeid(prim) == typeid(NemochonkDsaKvIndexStoreCuda) ||
      typeid(prim) == typeid(NemochonkDsaKvIndexStoreDecoupledCuda)) {
    return true;
  }
  if (typeid(prim) == typeid(mlx::core::StopGradient) ||
      typeid(prim) == typeid(mlx::core::Depends)) {
    return !plane.inputs().empty() &&
        dsa_plane_can_update_in_place_eager(plane.inputs()[0], align);
  }
  // Reject unevaluated view/layout primitives whose realized flags/offset are
  // unknown until eval and may be non-contiguous, strided, or unaligned.
  if (typeid(prim) == typeid(mlx::core::Transpose) ||
      typeid(prim) == typeid(mlx::core::Slice) ||
      typeid(prim) == typeid(mlx::core::Broadcast) ||
      typeid(prim) == typeid(mlx::core::BroadcastAxes) ||
      typeid(prim) == typeid(mlx::core::AsStrided) ||
      typeid(prim) == typeid(mlx::core::Split) ||
      typeid(prim) == typeid(mlx::core::View) ||
      typeid(prim) == typeid(mlx::core::Reshape) ||
      typeid(prim) == typeid(mlx::core::Squeeze) ||
      typeid(prim) == typeid(mlx::core::ExpandDims) ||
      typeid(prim) == typeid(mlx::core::Flatten) ||
      typeid(prim) == typeid(mlx::core::Unflatten) ||
      typeid(prim) == typeid(mlx::core::DynamicSlice)) {
    return false;
  }
  return true;
}

// ============================================================================
// 3. Lightning Indexer Score + 11-Bit Signed-Float Radix Top-K Primitive
// ============================================================================
class NemochonkDsaIndexerTopkCuda final : public UnaryPrimitive {
 public:
  NemochonkDsaIndexerTopkCuda(
      Stream stream,
      uint32_t topk,
      float scale,
      bool fp8_round_q,
      uint32_t max_seq_len_hint,
      bool has_overlay,
      bool idx_is_fp8,
      bool linear_index = false)
      : UnaryPrimitive(stream),
        topk_(topk),
        scale_(scale),
        fp8_round_q_(fp8_round_q),
        max_seq_len_hint_(max_seq_len_hint),
        has_overlay_(has_overlay),
        idx_is_fp8_(idx_is_fp8),
        linear_index_(linear_index) {}

  DEFINE_NAME(NemochonkDsaIndexerTopkCuda)

  bool is_equivalent(const Primitive& other) const override {
    const auto* rhs = dynamic_cast<const NemochonkDsaIndexerTopkCuda*>(&other);
    return rhs && topk_ == rhs->topk_ && scale_ == rhs->scale_ &&
        fp8_round_q_ == rhs->fp8_round_q_ &&
        max_seq_len_hint_ == rhs->max_seq_len_hint_ &&
        has_overlay_ == rhs->has_overlay_ &&
        idx_is_fp8_ == rhs->idx_is_fp8_ &&
        linear_index_ == rhs->linear_index_;
  }

  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    return {Shape{inputs[0].shape(0), static_cast<int>(topk_)}};
  }

  void eval_cpu(const std::vector<array>&, array&) override {
    throw std::runtime_error("NemochonkDsaIndexerTopkCuda requires CUDA");
  }

  void eval_gpu(const std::vector<array>& inputs, array& out) override {
    auto& encoder = cu::get_command_encoder(stream());

    // Paged/overlay inputs: [q_idx, weights, index_cache, block_tables, q_seq_ids, q_positions,
    //                        (overlay_index_keys), (index_scales), (overlay_index_scales)]
    // Linear inputs:        [q_idx, weights, index_cache, q_positions, (index_scales)]
    const size_t pos_idx = linear_index_ ? 3u : 5u;
    size_t opt_idx = linear_index_ ? 4u : 6u;
    const size_t ov_k_idx = (!linear_index_ && has_overlay_) ? opt_idx++ : 0u;
    const size_t is_idx = idx_is_fp8_ ? opt_idx++ : 0u;
    const size_t ov_s_idx =
        (!linear_index_ && has_overlay_ && idx_is_fp8_) ? opt_idx++ : 0u;

    // WAR safety: record index_cache (and index_scales) reads before launching readers.
    mlx_node::inkling2_cuda::record_pool_ptr_read(encoder, inputs[2]);
    if (idx_is_fp8_) {
      mlx_node::inkling2_cuda::record_pool_ptr_read(encoder, inputs[is_idx]);
    }

    array q_idx =
        cu::ensure_row_contiguous_aligned<16>(inputs[0], stream(), encoder);
    const uint32_t H_idx_in = static_cast<uint32_t>(inputs[0].shape(1));
    uint64_t w_row_stride = static_cast<uint64_t>(H_idx_in);
    array weights = (inputs[1].dtype() == float32)
        ? prepare_row_strided<4>(
              inputs[1], H_idx_in, w_row_stride, stream(), encoder)
        : prepare_row_strided<2>(
              inputs[1], H_idx_in, w_row_stride, stream(), encoder);
    array index_cache =
        cu::ensure_row_contiguous_aligned<16>(inputs[2], stream(), encoder);
    std::optional<array> block_tables;
    std::optional<array> q_seq_ids;
    if (!linear_index_) {
      block_tables.emplace(
          cu::ensure_row_contiguous_aligned<4>(inputs[3], stream(), encoder));
      q_seq_ids.emplace(
          cu::ensure_row_contiguous_aligned<4>(inputs[4], stream(), encoder));
    }
    array q_positions =
        cu::ensure_row_contiguous_aligned<4>(inputs[pos_idx], stream(), encoder);
    std::optional<array> overlay_keys;
    if (!linear_index_ && has_overlay_) {
      overlay_keys.emplace(
          cu::ensure_row_contiguous_aligned<16>(inputs[ov_k_idx], stream(), encoder));
    }
    std::optional<array> index_scales;
    std::optional<array> overlay_scales;
    if (idx_is_fp8_) {
      index_scales.emplace(
          cu::ensure_row_contiguous_aligned<1>(inputs[is_idx], stream(), encoder));
      if (!linear_index_ && has_overlay_) {
        overlay_scales.emplace(
            cu::ensure_row_contiguous_aligned<1>(inputs[ov_s_idx], stream(), encoder));
      }
    }

    out.set_data(cu::malloc_async(out.nbytes(), encoder));

    const uint32_t Q = static_cast<uint32_t>(q_idx.shape(0));
    const uint32_t H_idx = static_cast<uint32_t>(q_idx.shape(1));
    const uint32_t num_pages = linear_index_
        ? 1u
        : static_cast<uint32_t>(index_cache.shape(0));
    const uint32_t block_size = linear_index_
        ? static_cast<uint32_t>(
              (index_cache.ndim() == 2) ? index_cache.shape(0) : index_cache.shape(1))
        : static_cast<uint32_t>(index_cache.shape(1));
    const uint32_t num_seqs = linear_index_
        ? 1u
        : static_cast<uint32_t>(block_tables->shape(0));
    const uint32_t max_blocks = linear_index_
        ? 1u
        : static_cast<uint32_t>(block_tables->shape(1));
    const bool use_linear_or_overlay = linear_index_ || has_overlay_;
    const uint32_t base_len = use_linear_or_overlay ? block_size : 0u;
    const uint32_t overlay_len =
        (!linear_index_ && has_overlay_)
            ? static_cast<uint32_t>(overlay_keys->shape(0))
            : 0u;

    const uint64_t cap_keys64 = use_linear_or_overlay
        ? (static_cast<uint64_t>(base_len) + static_cast<uint64_t>(overlay_len))
        : (static_cast<uint64_t>(max_blocks) * static_cast<uint64_t>(block_size));
    const uint32_t cap_keys =
        static_cast<uint32_t>(std::min<uint64_t>(cap_keys64, 1000000000ull));
    uint32_t raw_max_keys = cap_keys;
    if (max_seq_len_hint_ > 0u && max_seq_len_hint_ < raw_max_keys) {
      raw_max_keys = max_seq_len_hint_;
    }
    // For decode/verify (`Q <= 24`), use coarse power-of-2 bucketing so CUDA
    // Graph keys stay stable across growing contexts. For prefill (`Q >= 25`,
    // where CUDA Graphs are disabled), round to 16,384-key steps above 32K so
    // contexts like 154K don't over-allocate `score_stride` to 262K and lose
    // 2x K-reuse / Tensor Core tiling.
    const uint32_t max_keys = (Q >= 25u && raw_max_keys > 32768u)
        ? std::min<uint32_t>(cap_keys, ((raw_max_keys + 16383u) / 16384u) * 16384u)
        : bucket_dsa_max_keys(raw_max_keys, cap_keys);
    const uint32_t score_stride = std::max<uint32_t>(32u, round_up_32(max_keys));
    const bool need_score = (max_keys > topk_);

    const int cuda_dev = encoder.device().cuda_device();
    const int sm_count = device_sm_count(cuda_dev);
    const int sm_major = encoder.device().compute_capability_major();
    const int sm_minor = encoder.device().compute_capability_minor();
    const uint32_t sm_u = static_cast<uint32_t>(std::max(1, sm_count));

    const bool use_fp8_tc =
        idx_is_fp8_ && fp8_round_q_ &&
        (sm_major > 8 || (sm_major == 8 && sm_minor >= 9));
    const bool tc_arch_ok = (!idx_is_fp8_) || use_fp8_tc;
    const uint32_t tc_bn = use_fp8_tc ? 128u : 64u;

    const bool h_divides_16 =
        (H_idx == 1u || H_idx == 2u || H_idx == 4u || H_idx == 8u || H_idx == 16u);
    const uint32_t score_grid_x_32 = (max_keys + 31u) / 32u;
    const uint32_t score_grid_x_tc = (max_keys + tc_bn - 1u) / tc_bn;

    constexpr uint32_t kNcPass1RegCacheElemsHost = 20u;
    constexpr uint32_t kKPartSize = 16384u;
    const bool use_k_partitioned =
        need_score && h_divides_16 && tc_arch_ok && (max_keys > kKPartSize) &&
        (Q >= 64u) && (topk_ <= 8192u);
    const uint32_t k_num_parts = use_k_partitioned
        ? ((max_keys + kKPartSize - 1u) / kKPartSize)
        : 1u;

    // Tile Q:
    // - In K-partitioned mode (`max_keys > 16384 && Q >= 64`): keep tile_q up
    //   to 256 so compact [tile_q, 16384] scores (<= 16 MiB) + 16,384 keys
    //   stay resident in L2 between score_tc and radix11_part!
    // - Otherwise: bound temporary FP32 scores to <= 20 MiB.
    uint32_t max_tile_q = 1u;
    if (use_k_partitioned) {
      constexpr size_t kKPartCandBudgetElems = 8ULL << 20; // 64 MiB across ids+scores
      const size_t cand_per_q =
          static_cast<size_t>(k_num_parts) * static_cast<size_t>(topk_);
      max_tile_q = std::max<uint32_t>(
          1u,
          static_cast<uint32_t>(std::min<size_t>(
              256u, kKPartCandBudgetElems / std::max<size_t>(1u, cand_per_q))));
    } else {
      const size_t bytes_per_row = static_cast<size_t>(score_stride) * sizeof(float);
      constexpr size_t kScoreBudgetBytes = 20ULL << 20;
      max_tile_q = std::max<uint32_t>(
          1u,
          static_cast<uint32_t>(std::min<size_t>(
              256u, kScoreBudgetBytes / std::max<size_t>(1u, bytes_per_row))));
    }

    // Determine multi-wave super_bq for TC scoring (up to 4 waves reusing staged K).
    const uint32_t tc_wave_q = h_divides_16 ? (4u * (16u / H_idx)) : 0u;
    uint32_t tc_super_bq = tc_wave_q;
    const bool prefill_tc_eligible = h_divides_16 && tc_arch_ok && (Q >= 25u);
    const uint32_t score_grid_x_tc_eff =
        use_k_partitioned ? (kKPartSize / tc_bn) : score_grid_x_tc;
    if (prefill_tc_eligible && std::min<uint32_t>(Q, max_tile_q) >= 8u) {
      uint32_t waves = 4u;
      while (waves > 1u) {
        const uint32_t sbq = waves * tc_wave_q;
        if (max_tile_q >= sbq && Q >= sbq) {
          const uint32_t aligned_max =
              (Q > max_tile_q) ? ((max_tile_q / sbq) * sbq) : max_tile_q;
          const uint32_t eff_tile_q = std::min<uint32_t>(Q, aligned_max);
          const uint32_t grid_q = (eff_tile_q + sbq - 1u) / sbq;
          if (static_cast<uint64_t>(grid_q) *
                  static_cast<uint64_t>(score_grid_x_tc_eff) >=
              static_cast<uint64_t>(sm_u) * 4ull) {
            break;
          }
        }
        waves >>= 1u;
      }
      tc_super_bq = waves * tc_wave_q;
      if (Q > max_tile_q && max_tile_q >= tc_super_bq) {
        max_tile_q = (max_tile_q / tc_super_bq) * tc_super_bq;
      }
    } else if (Q > max_tile_q && max_tile_q >= 4u) {
      max_tile_q = (max_tile_q / 4u) * 4u;
    }
    const uint32_t tile_q = std::min<uint32_t>(Q, max_tile_q);

    struct Stage2Plan {
      bool active = false;
      uint32_t num_parts = 1u;
      uint32_t tg_part = 256u;
      uint32_t tg_merge = 256u;
    };
    auto plan_2stage = [&](uint32_t nq) -> Stage2Plan {
      Stage2Plan pl;
      if (!need_score || topk_ > 8192u ||
          max_keys <= std::max<uint32_t>(16384u, 2u * topk_)) {
        return pl;
      }
      // Require every partition to filter (`chunk >= 2 * topk_`) and cap
      // `num_parts` so `total_cands = num_parts * topk_` stays within Stage-2's
      // register-cache capacity (`kNcPass1RegCacheElems * 1024`).
      const uint32_t max_p_filter = max_keys / (2u * topk_);
      const uint32_t max_p_cache = std::max<uint32_t>(
          2u, (kNcPass1RegCacheElemsHost * 1024u) / topk_);
      const uint32_t max_p = std::min<uint32_t>(
          32u,
          std::min<uint32_t>(
              65536u / topk_, std::min(max_p_filter, max_p_cache)));
      const uint32_t cache_p = (max_keys + 16383u) / 16384u;
      uint32_t want_p = std::max<uint32_t>(2u, cache_p);
      if (nq < sm_u) {
        const uint32_t occ_p = (sm_u + nq - 1u) / nq;
        want_p = std::max(want_p, occ_p);
      }
      const uint32_t num_parts = std::min(max_p, want_p);
      constexpr uint64_t kMaxCandElems = 4ull << 20; // 32 MiB cap across ids+scores
      if (num_parts < 2u ||
          static_cast<uint64_t>(nq) * static_cast<uint64_t>(num_parts) *
                  static_cast<uint64_t>(topk_) >
              kMaxCandElems) {
        return pl;
      }
      const uint32_t max_chunk = (max_keys + num_parts - 1u) / num_parts;
      const uint32_t total_cands = num_parts * topk_;
      pl.active = true;
      pl.num_parts = num_parts;
      pl.tg_part =
          (max_chunk <= 4096u) ? 256u : ((max_chunk <= 8192u) ? 512u : 1024u);
      pl.tg_merge =
          (total_cands <= 4096u) ? 256u : ((total_cands <= 8192u) ? 512u : 1024u);
      return pl;
    };

    size_t max_cand_elems = 0;
    if (use_k_partitioned) {
      max_cand_elems = static_cast<size_t>(tile_q) *
          static_cast<size_t>(k_num_parts) * static_cast<size_t>(topk_);
    } else {
      for (uint32_t q0 = 0u; q0 < Q; q0 += tile_q) {
        const uint32_t nq = std::min<uint32_t>(tile_q, Q - q0);
        const auto pl = plan_2stage(nq);
        if (pl.active) {
          max_cand_elems = std::max<size_t>(
              max_cand_elems,
              static_cast<size_t>(nq) * static_cast<size_t>(pl.num_parts) *
                  static_cast<size_t>(topk_));
        }
      }
    }

    const size_t need_scores = need_score
        ? (use_k_partitioned
               ? (static_cast<size_t>(tile_q) * static_cast<size_t>(kKPartSize))
               : (static_cast<size_t>(tile_q) * static_cast<size_t>(score_stride)))
        : 0u;
    const bool any_tc_tile = use_k_partitioned ||
        (need_score && h_divides_16 && tc_arch_ok &&
         (prefill_tc_eligible ? (tile_q >= 8u) : (tile_q >= 25u)));
    const bool need_q_round_pass =
        need_score && fp8_round_q_ && any_tc_tile && (!use_fp8_tc);
    const bool need_q_fp8_pass = need_score && any_tc_tile && use_fp8_tc;
    const size_t need_q_round_rows = need_q_round_pass
        ? (static_cast<size_t>(Q) * static_cast<size_t>(H_idx))
        : 0u;
    const size_t need_q_fp8_rows = need_q_fp8_pass
        ? (static_cast<size_t>(Q) * static_cast<size_t>(H_idx))
        : 0u;

    std::optional<array> scores_ws;
    std::optional<array> cand_ids_ws;
    std::optional<array> cand_scores_ws;
    std::optional<array> q_round_ws;
    std::optional<array> q_fp8_ws;
    std::optional<array> q_fp8_scales_ws;
    if (need_scores > 0 || max_cand_elems > 0 || need_q_round_rows > 0 ||
        need_q_fp8_rows > 0) {
      auto& ws = get_dsa_workspace(cuda_dev, stream().index);
      uint64_t my_gen = 0;
      size_t alloc_bytes = 0;
      {
        std::lock_guard<std::mutex> lk(ws.mu);
        my_gen = ++ws.use_gen;
        ws.ensure_locked(
            need_scores, max_cand_elems, need_q_round_rows, 0u, encoder,
            need_q_fp8_rows);
        if (need_scores > 0) scores_ws.emplace(*ws.scores);
        if (max_cand_elems > 0) {
          cand_ids_ws.emplace(*ws.cand_ids);
          cand_scores_ws.emplace(*ws.cand_scores);
        }
        if (need_q_round_rows > 0) q_round_ws.emplace(*ws.q_round);
        if (need_q_fp8_rows > 0) {
          q_fp8_ws.emplace(*ws.q_fp8);
          q_fp8_scales_ws.emplace(*ws.q_fp8_scales);
        }
        alloc_bytes = ws.allocated_bytes_locked();
      }
      if (scores_ws) encoder.add_temporary(*scores_ws);
      if (cand_ids_ws) encoder.add_temporary(*cand_ids_ws);
      if (cand_scores_ws) encoder.add_temporary(*cand_scores_ws);
      if (q_round_ws) encoder.add_temporary(*q_round_ws);
      if (q_fp8_ws) {
        encoder.add_temporary(*q_fp8_ws);
        encoder.add_temporary(*q_fp8_scales_ws);
      }
      schedule_dsa_idle_release(ws, my_gen, alloc_bytes, encoder);
    }

    // 1-shot FP8 E4M3FN + UE8M0 query pre-round (BF16 TC) or pre-quantize (FP8 TC).
    if (q_round_ws) {
      const uint32_t total_q_rows = Q * H_idx;
      encoder.set_input_array(q_idx);
      encoder.set_output_array(*q_round_ws);
      auto fn_fp8 =
          dsa_kernel(encoder.device(), "nc_dsa_fp8_roundtrip_128_cuda");
      cu::KernelArgs fargs;
      fargs.append(q_idx);
      fargs.append(*q_round_ws);
      fargs.append<uint32_t>(total_q_rows);
      encoder.add_kernel_node_raw(
          fn_fp8, dim3((total_q_rows + 3u) / 4u, 1, 1), dim3(128, 1, 1), {}, 0,
          fargs.args());
    } else if (q_fp8_ws) {
      const uint32_t total_q_rows = Q * H_idx;
      encoder.set_input_array(q_idx);
      encoder.set_output_array(*q_fp8_ws);
      encoder.set_output_array(*q_fp8_scales_ws);
      auto fn_qfp8 =
          dsa_kernel(encoder.device(), "nc_dsa_fp8_quantize_128_cuda");
      cu::KernelArgs fargs;
      fargs.append(q_idx);
      fargs.append(*q_fp8_ws);
      fargs.append(*q_fp8_scales_ws);
      fargs.append<uint32_t>(total_q_rows);
      encoder.add_kernel_node_raw(
          fn_qfp8, dim3((total_q_rows + 3u) / 4u, 1, 1), dim3(128, 1, 1), {}, 0,
          fargs.args());
    }
    const array& q_score_src = q_round_ws ? *q_round_ws : q_idx;
    const uint32_t fuse_fp8_round_q =
        (fp8_round_q_ && !q_round_ws) ? 1u : 0u;

    const bool w_f32 = (weights.dtype() == float32);
    const uint32_t tg_1stage =
        (max_keys <= 4096u) ? 256u : ((max_keys <= 8192u) ? 512u : 1024u);

    auto fn_select_1 =
        dsa_kernel(encoder.device(), "nc_dsa_indexer_select_radix11_cuda");
    ensure_smem_carveout(fn_select_1, 100);
    CUfunction fn_part = nullptr;
    CUfunction fn_merge = nullptr;
    if (max_cand_elems > 0) {
      fn_part = dsa_kernel(
          encoder.device(), "nc_dsa_indexer_select_radix11_part_cuda");
      fn_merge = dsa_kernel(
          encoder.device(), "nc_dsa_indexer_select_radix11_merge_cuda");
      ensure_smem_carveout(fn_part, 100);
      ensure_smem_carveout(fn_merge, 100);
    }

    auto get_tc_entry = [&](uint32_t h, bool fp8_tc) -> const char* {
      static constexpr const char* kTcBf16[2][2][5] = {
          {
              {"nc_dsa_indexer_score_tc_cuda<false, false, 1>",
               "nc_dsa_indexer_score_tc_cuda<false, false, 2>",
               "nc_dsa_indexer_score_tc_cuda<false, false, 4>",
               "nc_dsa_indexer_score_tc_cuda<false, false, 8>",
               "nc_dsa_indexer_score_tc_cuda<false, false, 16>"},
              {"nc_dsa_indexer_score_tc_cuda<false, true, 1>",
               "nc_dsa_indexer_score_tc_cuda<false, true, 2>",
               "nc_dsa_indexer_score_tc_cuda<false, true, 4>",
               "nc_dsa_indexer_score_tc_cuda<false, true, 8>",
               "nc_dsa_indexer_score_tc_cuda<false, true, 16>"},
          },
          {
              {"nc_dsa_indexer_score_tc_cuda<true, false, 1>",
               "nc_dsa_indexer_score_tc_cuda<true, false, 2>",
               "nc_dsa_indexer_score_tc_cuda<true, false, 4>",
               "nc_dsa_indexer_score_tc_cuda<true, false, 8>",
               "nc_dsa_indexer_score_tc_cuda<true, false, 16>"},
              {"nc_dsa_indexer_score_tc_cuda<true, true, 1>",
               "nc_dsa_indexer_score_tc_cuda<true, true, 2>",
               "nc_dsa_indexer_score_tc_cuda<true, true, 4>",
               "nc_dsa_indexer_score_tc_cuda<true, true, 8>",
               "nc_dsa_indexer_score_tc_cuda<true, true, 16>"},
          },
      };
      static constexpr const char* kTcFp8[2][2][5] = {
          {
              {"nc_dsa_indexer_score_tc_fp8_cuda<false, false, 1>",
               "nc_dsa_indexer_score_tc_fp8_cuda<false, false, 2>",
               "nc_dsa_indexer_score_tc_fp8_cuda<false, false, 4>",
               "nc_dsa_indexer_score_tc_fp8_cuda<false, false, 8>",
               "nc_dsa_indexer_score_tc_fp8_cuda<false, false, 16>"},
              {"nc_dsa_indexer_score_tc_fp8_cuda<false, true, 1>",
               "nc_dsa_indexer_score_tc_fp8_cuda<false, true, 2>",
               "nc_dsa_indexer_score_tc_fp8_cuda<false, true, 4>",
               "nc_dsa_indexer_score_tc_fp8_cuda<false, true, 8>",
               "nc_dsa_indexer_score_tc_fp8_cuda<false, true, 16>"},
          },
          {
              {"nc_dsa_indexer_score_tc_fp8_cuda<true, false, 1>",
               "nc_dsa_indexer_score_tc_fp8_cuda<true, false, 2>",
               "nc_dsa_indexer_score_tc_fp8_cuda<true, false, 4>",
               "nc_dsa_indexer_score_tc_fp8_cuda<true, false, 8>",
               "nc_dsa_indexer_score_tc_fp8_cuda<true, false, 16>"},
              {"nc_dsa_indexer_score_tc_fp8_cuda<true, true, 1>",
               "nc_dsa_indexer_score_tc_fp8_cuda<true, true, 2>",
               "nc_dsa_indexer_score_tc_fp8_cuda<true, true, 4>",
               "nc_dsa_indexer_score_tc_fp8_cuda<true, true, 8>",
               "nc_dsa_indexer_score_tc_fp8_cuda<true, true, 16>"},
          },
      };
      int hi = 0;
      if (h == 2u) hi = 1;
      else if (h == 4u) hi = 2;
      else if (h == 8u) hi = 3;
      else if (h == 16u) hi = 4;
      return fp8_tc
          ? kTcFp8[w_f32 ? 1 : 0][use_linear_or_overlay ? 1 : 0][hi]
          : kTcBf16[w_f32 ? 1 : 0][use_linear_or_overlay ? 1 : 0][hi];
    };

    static constexpr const char* kSimdEntries[2][2][2] = {
        {{"nc_dsa_indexer_score_simd_cuda<false, false, false>",
          "nc_dsa_indexer_score_simd_cuda<false, false, true>"},
         {"nc_dsa_indexer_score_simd_cuda<false, true, false>",
          "nc_dsa_indexer_score_simd_cuda<false, true, true>"}},
        {{"nc_dsa_indexer_score_simd_cuda<true, false, false>",
          "nc_dsa_indexer_score_simd_cuda<true, false, true>"},
         {"nc_dsa_indexer_score_simd_cuda<true, true, false>",
          "nc_dsa_indexer_score_simd_cuda<true, true, true>"}},
    };
    static constexpr const char* kSharedKEntries[2][2][2] = {
        {{"nc_dsa_indexer_score_decode_sharedk_cuda<false, false, false>",
          "nc_dsa_indexer_score_decode_sharedk_cuda<false, false, true>"},
         {"nc_dsa_indexer_score_decode_sharedk_cuda<false, true, false>",
          "nc_dsa_indexer_score_decode_sharedk_cuda<false, true, true>"}},
        {{"nc_dsa_indexer_score_decode_sharedk_cuda<true, false, false>",
          "nc_dsa_indexer_score_decode_sharedk_cuda<true, false, true>"},
         {"nc_dsa_indexer_score_decode_sharedk_cuda<true, true, false>",
          "nc_dsa_indexer_score_decode_sharedk_cuda<true, true, true>"}},
    };

    auto launch_tc_score = [&](uint32_t q0, uint32_t nq, uint32_t k_lo,
                               uint32_t k_hi, uint32_t stride,
                               uint32_t grid_x, uint32_t grid_y) {
      auto fn_tc = dsa_kernel(encoder.device(), get_tc_entry(H_idx, use_fp8_tc));
      ensure_smem_carveout(fn_tc, 100);
      if (use_fp8_tc) {
        encoder.set_input_array(*q_fp8_ws);
        encoder.set_input_array(*q_fp8_scales_ws);
        encoder.set_input_array(q_idx);
        encoder.set_input_array(weights);
        encoder.set_input_array(index_cache);
        encoder.set_input_array(*index_scales);
        if (overlay_keys) encoder.set_input_array(*overlay_keys);
        if (overlay_scales) encoder.set_input_array(*overlay_scales);
        if (block_tables) encoder.set_input_array(*block_tables);
        if (q_seq_ids) encoder.set_input_array(*q_seq_ids);
        encoder.set_input_array(q_positions);
        encoder.set_output_array(*scores_ws);

        cu::KernelArgs sargs;
        sargs.append(*q_fp8_ws);
        sargs.append(*q_fp8_scales_ws);
        sargs.append(q_idx);
        sargs.append(weights);
        sargs.append(index_cache);
        sargs.append(*index_scales);
        if (overlay_keys) {
          sargs.append(*overlay_keys);
          sargs.append(*overlay_scales);
        } else {
          sargs.append<CUdeviceptr>(0);
          sargs.append<CUdeviceptr>(0);
        }
        if (block_tables) {
          sargs.append(*block_tables);
          sargs.append(*q_seq_ids);
        } else {
          sargs.append<CUdeviceptr>(0);
          sargs.append<CUdeviceptr>(0);
        }
        sargs.append(q_positions);
        sargs.append(*scores_ws);
        sargs.append<uint32_t>(nq);
        sargs.append<uint32_t>(q0);
        sargs.append<uint32_t>(tc_super_bq);
        sargs.append<uint32_t>(topk_);
        sargs.append<uint32_t>(max_keys);
        sargs.append<uint32_t>(k_lo);
        sargs.append<uint32_t>(k_hi);
        sargs.append<uint32_t>(stride);
        sargs.append<uint32_t>(block_size);
        sargs.append<uint32_t>(num_pages);
        sargs.append<uint32_t>(max_blocks);
        sargs.append<uint32_t>(num_seqs);
        sargs.append<uint32_t>(base_len);
        sargs.append<uint32_t>(overlay_len);
        sargs.append<float>(scale_);
        sargs.append<uint64_t>(w_row_stride);
        encoder.add_kernel_node_raw(
            fn_tc, dim3(grid_x, grid_y, 1), dim3(256, 1, 1), {}, 0,
            sargs.args());
      } else {
        encoder.set_input_array(q_score_src);
        encoder.set_input_array(weights);
        encoder.set_input_array(index_cache);
        if (overlay_keys) encoder.set_input_array(*overlay_keys);
        if (block_tables) encoder.set_input_array(*block_tables);
        if (q_seq_ids) encoder.set_input_array(*q_seq_ids);
        encoder.set_input_array(q_positions);
        encoder.set_output_array(*scores_ws);

        cu::KernelArgs sargs;
        sargs.append(q_score_src);
        sargs.append(weights);
        sargs.append(index_cache);
        if (overlay_keys) {
          sargs.append(*overlay_keys);
        } else {
          sargs.append<CUdeviceptr>(0);
        }
        if (block_tables) {
          sargs.append(*block_tables);
          sargs.append(*q_seq_ids);
        } else {
          sargs.append<CUdeviceptr>(0);
          sargs.append<CUdeviceptr>(0);
        }
        sargs.append(q_positions);
        sargs.append(*scores_ws);
        sargs.append<uint32_t>(nq);
        sargs.append<uint32_t>(q0);
        sargs.append<uint32_t>(tc_super_bq);
        sargs.append<uint32_t>(topk_);
        sargs.append<uint32_t>(max_keys);
        sargs.append<uint32_t>(k_lo);
        sargs.append<uint32_t>(k_hi);
        sargs.append<uint32_t>(stride);
        sargs.append<uint32_t>(block_size);
        sargs.append<uint32_t>(num_pages);
        sargs.append<uint32_t>(max_blocks);
        sargs.append<uint32_t>(num_seqs);
        sargs.append<uint32_t>(base_len);
        sargs.append<uint32_t>(overlay_len);
        sargs.append<float>(scale_);
        sargs.append<uint64_t>(w_row_stride);
        encoder.add_kernel_node_raw(
            fn_tc, dim3(grid_x, grid_y, 1), dim3(256, 1, 1), {}, 0,
            sargs.args());
      }
    };

    for (uint32_t q0 = 0u; q0 < Q; q0 += tile_q) {
      const uint32_t nq = std::min<uint32_t>(tile_q, Q - q0);

      if (use_k_partitioned) {
        const uint32_t tc_grid_x = (nq + tc_super_bq - 1u) / tc_super_bq;

        for (uint32_t p = 0u; p < k_num_parts; ++p) {
          const uint32_t k_lo = p * kKPartSize;
          const uint32_t k_hi = std::min<uint32_t>(k_lo + kKPartSize, max_keys);
          const uint32_t part_len = k_hi - k_lo;
          const uint32_t part_stride =
              std::max<uint32_t>(32u, round_up_32(part_len));
          const uint32_t part_grid_y = (part_len + tc_bn - 1u) / tc_bn;
          const uint32_t tg_part =
              (part_len <= 4096u) ? 256u : ((part_len <= 8192u) ? 512u : 1024u);

          launch_tc_score(q0, nq, k_lo, k_hi, part_stride, tc_grid_x, part_grid_y);

          encoder.set_input_array(*scores_ws);
          encoder.set_input_array(q_positions);
          encoder.set_output_array(*cand_ids_ws);
          encoder.set_output_array(*cand_scores_ws);
          // WAR barrier on scores_ws before the next K-partition overwrites it.
          encoder.set_output_array(*scores_ws);

          cu::KernelArgs pargs;
          pargs.append(*scores_ws);
          pargs.append(q_positions);
          pargs.append(*cand_ids_ws);
          pargs.append(*cand_scores_ws);
          pargs.append<uint32_t>(nq);
          pargs.append<uint32_t>(q0);
          pargs.append<uint32_t>(topk_);
          pargs.append<uint32_t>(max_keys);
          pargs.append<uint32_t>(part_stride);
          pargs.append<uint32_t>(k_num_parts);
          pargs.append<uint32_t>(p);
          pargs.append<uint32_t>(k_lo);
          pargs.append<uint32_t>(k_hi);
          encoder.add_kernel_node_raw(
              fn_part, dim3(nq, 1, 1), dim3(tg_part, 1, 1), {}, 0,
              pargs.args());
        }

        const uint32_t total_cands = k_num_parts * topk_;
        const uint32_t tg_merge = (total_cands <= 4096u)
            ? 256u
            : ((total_cands <= 8192u) ? 512u : 1024u);

        encoder.set_input_array(*cand_ids_ws);
        encoder.set_input_array(*cand_scores_ws);
        encoder.set_input_array(q_positions);
        encoder.set_output_array(out);
        // WAR barriers on all reusable workspace buffers consumed in this tile.
        encoder.set_output_array(*scores_ws);
        encoder.set_output_array(*cand_ids_ws);
        encoder.set_output_array(*cand_scores_ws);
        if (q_round_ws) encoder.set_output_array(*q_round_ws);
        if (q_fp8_ws) {
          encoder.set_output_array(*q_fp8_ws);
          encoder.set_output_array(*q_fp8_scales_ws);
        }

        cu::KernelArgs margs;
        margs.append(*cand_ids_ws);
        margs.append(*cand_scores_ws);
        margs.append(q_positions);
        margs.append(out);
        margs.append<uint32_t>(nq);
        margs.append<uint32_t>(q0);
        margs.append<uint32_t>(topk_);
        margs.append<uint32_t>(max_keys);
        margs.append<uint32_t>(k_num_parts);
        encoder.add_kernel_node_raw(
            fn_merge, dim3(nq, 1, 1), dim3(tg_merge, 1, 1), {}, 0,
            margs.args());
        continue;
      }

      // Dispatch 1: Score
      if (need_score) {
        const bool use_tc = h_divides_16 && tc_arch_ok &&
            (prefill_tc_eligible ? (nq >= 8u) : (nq >= 25u));
        const bool use_sharedk = !use_tc && (nq >= 2u) && (nq <= 24u);

        if (use_tc) {
          launch_tc_score(
              q0, nq, 0u, max_keys, score_stride,
              (nq + tc_super_bq - 1u) / tc_super_bq, score_grid_x_tc);
        } else {
          encoder.set_input_array(q_score_src);
          encoder.set_input_array(weights);
          encoder.set_input_array(index_cache);
          if (index_scales) encoder.set_input_array(*index_scales);
          if (overlay_keys) encoder.set_input_array(*overlay_keys);
          if (overlay_scales) encoder.set_input_array(*overlay_scales);
          if (block_tables) encoder.set_input_array(*block_tables);
          if (q_seq_ids) encoder.set_input_array(*q_seq_ids);
          encoder.set_input_array(q_positions);
          encoder.set_output_array(*scores_ws);

          cu::KernelArgs sargs;
          sargs.append(q_score_src);
          sargs.append(weights);
          sargs.append(index_cache);
          if (index_scales) {
            sargs.append(*index_scales);
          } else {
            sargs.append<CUdeviceptr>(0);
          }
          if (overlay_keys) {
            sargs.append(*overlay_keys);
          } else {
            sargs.append<CUdeviceptr>(0);
          }
          if (overlay_scales) {
            sargs.append(*overlay_scales);
          } else {
            sargs.append<CUdeviceptr>(0);
          }
          if (block_tables) {
            sargs.append(*block_tables);
            sargs.append(*q_seq_ids);
          } else {
            sargs.append<CUdeviceptr>(0);
            sargs.append<CUdeviceptr>(0);
          }
          sargs.append(q_positions);
          sargs.append(*scores_ws);
          sargs.append<uint32_t>(nq);
          sargs.append<uint32_t>(q0);
          if (use_sharedk) {
            auto fn_sk = dsa_kernel(
                encoder.device(),
                kSharedKEntries[w_f32 ? 1 : 0][use_linear_or_overlay ? 1 : 0]
                               [idx_is_fp8_ ? 1 : 0]);
            ensure_smem_carveout(fn_sk, 0);
            const uint32_t q_group_size = linear_index_
                ? std::min<uint32_t>(8u, nq)
                : std::max<uint32_t>(
                      1u,
                      (num_seqs == 1u && nq <= 8u)
                          ? nq
                          : ((nq % num_seqs == 0u && (nq / num_seqs) <= 8u)
                                 ? (nq / num_seqs)
                                 : 4u));
            const uint32_t sk_grid_y =
                (nq + q_group_size - 1u) / q_group_size;
            sargs.append<uint32_t>(q_group_size);
            sargs.append<uint32_t>(H_idx);
            sargs.append<uint32_t>(topk_);
            sargs.append<uint32_t>(max_keys);
            sargs.append<uint32_t>(score_stride);
            sargs.append<uint32_t>(block_size);
            sargs.append<uint32_t>(num_pages);
            sargs.append<uint32_t>(max_blocks);
            sargs.append<uint32_t>(num_seqs);
            sargs.append<uint32_t>(base_len);
            sargs.append<uint32_t>(overlay_len);
            sargs.append<float>(scale_);
            sargs.append<uint64_t>(w_row_stride);
            sargs.append<uint32_t>(fuse_fp8_round_q);
            encoder.add_kernel_node_raw(
                fn_sk, dim3(score_grid_x_32, sk_grid_y, 1), dim3(256, 1, 1), {},
                0, sargs.args());
          } else {
            auto fn_simd = dsa_kernel(
                encoder.device(),
                kSimdEntries[w_f32 ? 1 : 0][use_linear_or_overlay ? 1 : 0]
                            [idx_is_fp8_ ? 1 : 0]);
            ensure_smem_carveout(fn_simd, 0);
            sargs.append<uint32_t>(H_idx);
            sargs.append<uint32_t>(topk_);
            sargs.append<uint32_t>(max_keys);
            sargs.append<uint32_t>(score_stride);
            sargs.append<uint32_t>(block_size);
            sargs.append<uint32_t>(num_pages);
            sargs.append<uint32_t>(max_blocks);
            sargs.append<uint32_t>(num_seqs);
            sargs.append<uint32_t>(base_len);
            sargs.append<uint32_t>(overlay_len);
            sargs.append<float>(scale_);
            sargs.append<uint64_t>(w_row_stride);
            sargs.append<uint32_t>(fuse_fp8_round_q);
            encoder.add_kernel_node_raw(
                fn_simd, dim3(score_grid_x_32, nq, 1), dim3(256, 1, 1), {}, 0,
                sargs.args());
          }
        }
      }

      // Dispatch 2: Signed-Float 11-Bit Radix Top-K (2-Stage or 1-Stage)
      const auto pl = plan_2stage(nq);
      if (pl.active) {
        encoder.set_input_array(*scores_ws);
        encoder.set_input_array(q_positions);
        encoder.set_output_array(*cand_ids_ws);
        encoder.set_output_array(*cand_scores_ws);
        cu::KernelArgs pargs;
        pargs.append(*scores_ws);
        pargs.append(q_positions);
        pargs.append(*cand_ids_ws);
        pargs.append(*cand_scores_ws);
        pargs.append<uint32_t>(nq);
        pargs.append<uint32_t>(q0);
        pargs.append<uint32_t>(topk_);
        pargs.append<uint32_t>(max_keys);
        pargs.append<uint32_t>(score_stride);
        pargs.append<uint32_t>(pl.num_parts);
        pargs.append<uint32_t>(0xFFFFFFFFu);
        pargs.append<uint32_t>(0u);
        pargs.append<uint32_t>(0u);
        encoder.add_kernel_node_raw(
            fn_part, dim3(nq, pl.num_parts, 1), dim3(pl.tg_part, 1, 1), {}, 0,
            pargs.args());

        encoder.set_input_array(*cand_ids_ws);
        encoder.set_input_array(*cand_scores_ws);
        encoder.set_input_array(q_positions);
        encoder.set_output_array(out);
        // WAR barriers on all reusable workspace buffers consumed in this tile.
        if (scores_ws) encoder.set_output_array(*scores_ws);
        encoder.set_output_array(*cand_ids_ws);
        encoder.set_output_array(*cand_scores_ws);
        if (q_round_ws) encoder.set_output_array(*q_round_ws);
        if (q_fp8_ws) {
          encoder.set_output_array(*q_fp8_ws);
          encoder.set_output_array(*q_fp8_scales_ws);
        }
        cu::KernelArgs margs;
        margs.append(*cand_ids_ws);
        margs.append(*cand_scores_ws);
        margs.append(q_positions);
        margs.append(out);
        margs.append<uint32_t>(nq);
        margs.append<uint32_t>(q0);
        margs.append<uint32_t>(topk_);
        margs.append<uint32_t>(max_keys);
        margs.append<uint32_t>(pl.num_parts);
        encoder.add_kernel_node_raw(
            fn_merge, dim3(nq, 1, 1), dim3(pl.tg_merge, 1, 1), {}, 0,
            margs.args());
      } else {
        if (scores_ws) encoder.set_input_array(*scores_ws);
        encoder.set_input_array(q_positions);
        encoder.set_output_array(out);
        // WAR barriers on all reusable workspace buffers consumed in this tile.
        if (scores_ws) encoder.set_output_array(*scores_ws);
        if (cand_ids_ws) encoder.set_output_array(*cand_ids_ws);
        if (cand_scores_ws) encoder.set_output_array(*cand_scores_ws);
        if (q_round_ws) encoder.set_output_array(*q_round_ws);
        if (q_fp8_ws) {
          encoder.set_output_array(*q_fp8_ws);
          encoder.set_output_array(*q_fp8_scales_ws);
        }
        cu::KernelArgs targs;
        if (scores_ws) {
          targs.append(*scores_ws);
        } else {
          targs.append<CUdeviceptr>(0);
        }
        targs.append(q_positions);
        targs.append(out);
        targs.append<uint32_t>(nq);
        targs.append<uint32_t>(q0);
        targs.append<uint32_t>(topk_);
        targs.append<uint32_t>(max_keys);
        targs.append<uint32_t>(score_stride);
        encoder.add_kernel_node_raw(
            fn_select_1, dim3(nq, 1, 1), dim3(tg_1stage, 1, 1), {}, 0,
            targs.args());
      }
    }
  }

 private:
  uint32_t topk_;
  float scale_;
  bool fp8_round_q_;
  uint32_t max_seq_len_hint_;
  bool has_overlay_;
  bool idx_is_fp8_;
  bool linear_index_;
};

// ============================================================================
// 3b. Fused Linear-Index Dual-Mode Radix11 Top-K Primitive (SSD-KV ReadWave)
//     Computes exact token scores ONCE into `scores_ws` and emits:
//       outputs[0] = sel_res  [Q, topk] int32 (unbiased resident-only top-K)
//       outputs[1] = sel_next [Q, topk] int32 (all-tokens top-K + optional bonus)
// ============================================================================
class NemochonkDsaIndexerDualTopkCuda final : public Primitive {
 public:
  NemochonkDsaIndexerDualTopkCuda(
      Stream stream,
      uint32_t block_size,
      uint32_t max_keys_hint,
      uint32_t topk,
      float scale,
      bool fp8_round_q,
      float residency_bonus,
      bool idx_is_fp8)
      : Primitive(stream),
        block_size_(block_size),
        max_keys_hint_(max_keys_hint),
        topk_(topk),
        scale_(scale),
        fp8_round_q_(fp8_round_q),
        residency_bonus_(residency_bonus),
        idx_is_fp8_(idx_is_fp8) {}

  DEFINE_NAME(NemochonkDsaIndexerDualTopkCuda)

  bool is_equivalent(const Primitive& other) const override {
    const auto* rhs =
        dynamic_cast<const NemochonkDsaIndexerDualTopkCuda*>(&other);
    return rhs && block_size_ == rhs->block_size_ &&
        max_keys_hint_ == rhs->max_keys_hint_ && topk_ == rhs->topk_ &&
        scale_ == rhs->scale_ && fp8_round_q_ == rhs->fp8_round_q_ &&
        residency_bonus_ == rhs->residency_bonus_ &&
        idx_is_fp8_ == rhs->idx_is_fp8_;
  }

  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    Shape s{inputs[0].shape(0), static_cast<int>(topk_)};
    return {s, s};
  }

  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error("NemochonkDsaIndexerDualTopkCuda requires CUDA");
  }

  std::vector<array> vjp(
      const std::vector<array>&,
      const std::vector<array>&,
      const std::vector<int>&,
      const std::vector<array>&) override {
    throw std::runtime_error(
        "NemochonkDsaIndexerDualTopkCuda is inference-only");
  }

  void eval_gpu(
      const std::vector<array>& inputs,
      std::vector<array>& outputs) override {
    auto& encoder = cu::get_command_encoder(stream());

    // inputs: [q_idx, weights, index_cache, q_positions, res_bits,
    //          (index_scales if idx_is_fp8_)]
    const size_t is_idx = 5u;

    // WAR safety: record index_cache, index_scales, and res_bits reads so
    // subsequent in-place store or H2D delta-patch flushes any open CUDA graph.
    mlx_node::inkling2_cuda::record_pool_ptr_read(encoder, inputs[2]);
    if (idx_is_fp8_) {
      mlx_node::inkling2_cuda::record_pool_ptr_read(encoder, inputs[is_idx]);
    }
    mlx_node::inkling2_cuda::record_pool_ptr_read(encoder, inputs[4]);

    array q_idx =
        cu::ensure_row_contiguous_aligned<16>(inputs[0], stream(), encoder);
    const uint32_t H_idx_in = static_cast<uint32_t>(inputs[0].shape(1));
    uint64_t w_row_stride = static_cast<uint64_t>(H_idx_in);
    array weights = (inputs[1].dtype() == float32)
        ? prepare_row_strided<4>(
              inputs[1], H_idx_in, w_row_stride, stream(), encoder)
        : prepare_row_strided<2>(
              inputs[1], H_idx_in, w_row_stride, stream(), encoder);
    array index_cache =
        cu::ensure_row_contiguous_aligned<16>(inputs[2], stream(), encoder);
    array q_positions =
        cu::ensure_row_contiguous_aligned<4>(inputs[3], stream(), encoder);
    array res_bits =
        cu::ensure_row_contiguous_aligned<4>(inputs[4], stream(), encoder);
    std::optional<array> index_scales;
    if (idx_is_fp8_) {
      index_scales.emplace(
          cu::ensure_row_contiguous_aligned<1>(inputs[is_idx], stream(), encoder));
    }

    outputs[0].set_data(cu::malloc_async(outputs[0].nbytes(), encoder));
    outputs[1].set_data(cu::malloc_async(outputs[1].nbytes(), encoder));

    const uint32_t Q = static_cast<uint32_t>(q_idx.shape(0));
    const uint32_t H_idx = static_cast<uint32_t>(q_idx.shape(1));
    const uint32_t cap_keys = static_cast<uint32_t>(
        (index_cache.ndim() == 2) ? index_cache.shape(0) : index_cache.shape(1));
    const uint32_t res_words = static_cast<uint32_t>(res_bits.shape(0));
    uint32_t b_shift = 0u;
    while ((1u << b_shift) < block_size_) {
      ++b_shift;
    }

    const uint32_t raw_max_keys =
        (max_keys_hint_ > 0u && max_keys_hint_ < cap_keys)
            ? max_keys_hint_
            : cap_keys;
    const uint32_t max_keys = (Q >= 25u && raw_max_keys > 32768u)
        ? std::min<uint32_t>(cap_keys, ((raw_max_keys + 16383u) / 16384u) * 16384u)
        : bucket_dsa_max_keys(raw_max_keys, cap_keys);
    const uint32_t score_stride = std::max<uint32_t>(32u, round_up_32(max_keys));
    const bool need_score = (max_keys > topk_);
    const bool apply_bonus = need_score && (residency_bonus_ > 0.0f);

    const int cuda_dev = encoder.device().cuda_device();
    const int sm_count = device_sm_count(cuda_dev);
    const int sm_major = encoder.device().compute_capability_major();
    const int sm_minor = encoder.device().compute_capability_minor();
    const uint32_t sm_u = static_cast<uint32_t>(std::max(1, sm_count));

    const bool use_fp8_tc =
        idx_is_fp8_ && fp8_round_q_ &&
        (sm_major > 8 || (sm_major == 8 && sm_minor >= 9));
    const bool tc_arch_ok = (!idx_is_fp8_) || use_fp8_tc;
    const uint32_t tc_bn = use_fp8_tc ? 128u : 64u;
    const bool h_divides_16 =
        (H_idx == 1u || H_idx == 2u || H_idx == 4u || H_idx == 8u || H_idx == 16u);
    const uint32_t score_grid_x_32 = (max_keys + 31u) / 32u;
    const uint32_t score_grid_x_tc = (max_keys + tc_bn - 1u) / tc_bn;

    constexpr uint32_t kNcPass1RegCacheElemsHost = 20u;

    const size_t bytes_per_row = static_cast<size_t>(score_stride) * sizeof(float);
    constexpr size_t kScoreBudgetBytes = 20ULL << 20;
    uint32_t max_tile_q = std::max<uint32_t>(
        1u,
        static_cast<uint32_t>(std::min<size_t>(
            256u, kScoreBudgetBytes / std::max<size_t>(1u, bytes_per_row))));

    const uint32_t tc_wave_q = h_divides_16 ? (4u * (16u / H_idx)) : 0u;
    uint32_t tc_super_bq = tc_wave_q;
    const bool prefill_tc_eligible = h_divides_16 && tc_arch_ok && (Q >= 25u);
    if (prefill_tc_eligible && std::min<uint32_t>(Q, max_tile_q) >= 8u) {
      uint32_t waves = 4u;
      while (waves > 1u) {
        const uint32_t sbq = waves * tc_wave_q;
        if (max_tile_q >= sbq && Q >= sbq) {
          const uint32_t aligned_max =
              (Q > max_tile_q) ? ((max_tile_q / sbq) * sbq) : max_tile_q;
          const uint32_t eff_tile_q = std::min<uint32_t>(Q, aligned_max);
          const uint32_t grid_q = (eff_tile_q + sbq - 1u) / sbq;
          if (static_cast<uint64_t>(grid_q) *
                  static_cast<uint64_t>(score_grid_x_tc) >=
              static_cast<uint64_t>(sm_u) * 4ull) {
            break;
          }
        }
        waves >>= 1u;
      }
      tc_super_bq = waves * tc_wave_q;
      if (Q > max_tile_q && max_tile_q >= tc_super_bq) {
        max_tile_q = (max_tile_q / tc_super_bq) * tc_super_bq;
      }
    } else if (Q > max_tile_q && max_tile_q >= 4u) {
      max_tile_q = (max_tile_q / 4u) * 4u;
    }
    const uint32_t tile_q = std::min<uint32_t>(Q, max_tile_q);

    struct Stage2Plan {
      bool active = false;
      uint32_t num_parts = 1u;
      uint32_t tg_part = 256u;
      uint32_t tg_merge = 256u;
    };
    auto plan_2stage = [&](uint32_t nq) -> Stage2Plan {
      Stage2Plan pl;
      if (!need_score || topk_ > 8192u ||
          max_keys <= std::max<uint32_t>(16384u, 2u * topk_)) {
        return pl;
      }
      const uint32_t max_p_filter = max_keys / (2u * topk_);
      const uint32_t max_p_cache = std::max<uint32_t>(
          2u, (kNcPass1RegCacheElemsHost * 1024u) / topk_);
      const uint32_t max_p = std::min<uint32_t>(
          32u,
          std::min<uint32_t>(
              65536u / topk_, std::min(max_p_filter, max_p_cache)));
      const uint32_t cache_p = (max_keys + 16383u) / 16384u;
      uint32_t want_p = std::max<uint32_t>(2u, cache_p);
      if (nq < sm_u) {
        const uint32_t occ_p = (sm_u + nq - 1u) / nq;
        want_p = std::max(want_p, occ_p);
      }
      const uint32_t num_parts = std::min(max_p, want_p);
      constexpr uint64_t kMaxCandElems = 4ull << 20;
      if (num_parts < 2u ||
          static_cast<uint64_t>(nq) * static_cast<uint64_t>(num_parts) *
                  static_cast<uint64_t>(topk_) >
              kMaxCandElems) {
        return pl;
      }
      const uint32_t max_chunk = (max_keys + num_parts - 1u) / num_parts;
      const uint32_t total_cands = num_parts * topk_;
      pl.active = true;
      pl.num_parts = num_parts;
      pl.tg_part =
          (max_chunk <= 4096u) ? 256u : ((max_chunk <= 8192u) ? 512u : 1024u);
      pl.tg_merge =
          (total_cands <= 4096u) ? 256u : ((total_cands <= 8192u) ? 512u : 1024u);
      return pl;
    };

    size_t max_cand_elems = 0;
    for (uint32_t q0 = 0u; q0 < Q; q0 += tile_q) {
      const uint32_t nq = std::min<uint32_t>(tile_q, Q - q0);
      const auto pl = plan_2stage(nq);
      if (pl.active) {
        max_cand_elems = std::max<size_t>(
            max_cand_elems,
            static_cast<size_t>(nq) * static_cast<size_t>(pl.num_parts) *
                static_cast<size_t>(topk_));
      }
    }

    const size_t need_scores = need_score
        ? (static_cast<size_t>(tile_q) * static_cast<size_t>(score_stride))
        : 0u;
    const bool any_tc_tile = need_score && h_divides_16 && tc_arch_ok &&
        (prefill_tc_eligible ? (tile_q >= 8u) : (tile_q >= 25u));
    const bool need_q_round_pass =
        need_score && fp8_round_q_ && any_tc_tile && (!use_fp8_tc);
    const bool need_q_fp8_pass = need_score && any_tc_tile && use_fp8_tc;
    const size_t need_q_round_rows = need_q_round_pass
        ? (static_cast<size_t>(Q) * static_cast<size_t>(H_idx))
        : 0u;
    const size_t need_q_fp8_rows = need_q_fp8_pass
        ? (static_cast<size_t>(Q) * static_cast<size_t>(H_idx))
        : 0u;
    const size_t need_row_delta =
        apply_bonus ? static_cast<size_t>(tile_q) : 0u;

    std::optional<array> scores_ws;
    std::optional<array> cand_ids_ws;
    std::optional<array> cand_scores_ws;
    std::optional<array> q_round_ws;
    std::optional<array> q_fp8_ws;
    std::optional<array> q_fp8_scales_ws;
    std::optional<array> row_delta_ws;
    if (need_scores > 0 || max_cand_elems > 0 || need_q_round_rows > 0 ||
        need_q_fp8_rows > 0 || need_row_delta > 0) {
      auto& ws = get_dsa_workspace(cuda_dev, stream().index);
      uint64_t my_gen = 0;
      size_t alloc_bytes = 0;
      {
        std::lock_guard<std::mutex> lk(ws.mu);
        my_gen = ++ws.use_gen;
        ws.ensure_locked(
            need_scores, max_cand_elems, need_q_round_rows, 0u, encoder,
            need_q_fp8_rows, need_row_delta);
        if (need_scores > 0) scores_ws.emplace(*ws.scores);
        if (max_cand_elems > 0) {
          cand_ids_ws.emplace(*ws.cand_ids);
          cand_scores_ws.emplace(*ws.cand_scores);
        }
        if (need_q_round_rows > 0) q_round_ws.emplace(*ws.q_round);
        if (need_q_fp8_rows > 0) {
          q_fp8_ws.emplace(*ws.q_fp8);
          q_fp8_scales_ws.emplace(*ws.q_fp8_scales);
        }
        if (need_row_delta > 0) row_delta_ws.emplace(*ws.row_delta);
        alloc_bytes = ws.allocated_bytes_locked();
      }
      if (scores_ws) encoder.add_temporary(*scores_ws);
      if (cand_ids_ws) encoder.add_temporary(*cand_ids_ws);
      if (cand_scores_ws) encoder.add_temporary(*cand_scores_ws);
      if (q_round_ws) encoder.add_temporary(*q_round_ws);
      if (q_fp8_ws) {
        encoder.add_temporary(*q_fp8_ws);
        encoder.add_temporary(*q_fp8_scales_ws);
      }
      if (row_delta_ws) encoder.add_temporary(*row_delta_ws);
      schedule_dsa_idle_release(ws, my_gen, alloc_bytes, encoder);
    }

    if (q_round_ws) {
      const uint32_t total_q_rows = Q * H_idx;
      encoder.set_input_array(q_idx);
      encoder.set_output_array(*q_round_ws);
      auto fn_fp8 =
          dsa_kernel(encoder.device(), "nc_dsa_fp8_roundtrip_128_cuda");
      cu::KernelArgs fargs;
      fargs.append(q_idx);
      fargs.append(*q_round_ws);
      fargs.append<uint32_t>(total_q_rows);
      encoder.add_kernel_node_raw(
          fn_fp8, dim3((total_q_rows + 3u) / 4u, 1, 1), dim3(128, 1, 1), {}, 0,
          fargs.args());
    } else if (q_fp8_ws) {
      const uint32_t total_q_rows = Q * H_idx;
      encoder.set_input_array(q_idx);
      encoder.set_output_array(*q_fp8_ws);
      encoder.set_output_array(*q_fp8_scales_ws);
      auto fn_qfp8 =
          dsa_kernel(encoder.device(), "nc_dsa_fp8_quantize_128_cuda");
      cu::KernelArgs fargs;
      fargs.append(q_idx);
      fargs.append(*q_fp8_ws);
      fargs.append(*q_fp8_scales_ws);
      fargs.append<uint32_t>(total_q_rows);
      encoder.add_kernel_node_raw(
          fn_qfp8, dim3((total_q_rows + 3u) / 4u, 1, 1), dim3(128, 1, 1), {}, 0,
          fargs.args());
    }
    const array& q_score_src = q_round_ws ? *q_round_ws : q_idx;
    const uint32_t fuse_fp8_round_q =
        (fp8_round_q_ && !q_round_ws) ? 1u : 0u;

    const bool w_f32 = (weights.dtype() == float32);
    const uint32_t tg_1stage =
        (max_keys <= 4096u) ? 256u : ((max_keys <= 8192u) ? 512u : 1024u);

    auto fn_select_res =
        dsa_kernel(encoder.device(), "nc_dsa_indexer_select_radix11_res_cuda");
    auto fn_select_next = dsa_kernel(
        encoder.device(),
        apply_bonus ? "nc_dsa_indexer_select_radix11_bonus_cuda"
                    : "nc_dsa_indexer_select_radix11_cuda");
    ensure_smem_carveout(fn_select_res, 100);
    ensure_smem_carveout(fn_select_next, 100);

    CUfunction fn_mean = nullptr;
    if (apply_bonus) {
      fn_mean = dsa_kernel(encoder.device(), "nc_dsa_score_mean_cuda");
      ensure_smem_carveout(fn_mean, 0);
    }

    CUfunction fn_part_res = nullptr;
    CUfunction fn_merge_res = nullptr;
    CUfunction fn_part_next = nullptr;
    CUfunction fn_merge_next = nullptr;
    if (max_cand_elems > 0) {
      fn_part_res = dsa_kernel(
          encoder.device(), "nc_dsa_indexer_select_radix11_part_res_cuda");
      fn_merge_res = dsa_kernel(
          encoder.device(), "nc_dsa_indexer_select_radix11_merge_res_cuda");
      fn_part_next = dsa_kernel(
          encoder.device(),
          apply_bonus ? "nc_dsa_indexer_select_radix11_part_bonus_cuda"
                      : "nc_dsa_indexer_select_radix11_part_cuda");
      fn_merge_next = dsa_kernel(
          encoder.device(), "nc_dsa_indexer_select_radix11_merge_cuda");
      ensure_smem_carveout(fn_part_res, 100);
      ensure_smem_carveout(fn_merge_res, 100);
      ensure_smem_carveout(fn_part_next, 100);
      ensure_smem_carveout(fn_merge_next, 100);
    }

    auto get_tc_linear_entry = [&](uint32_t h, bool fp8_tc) -> const char* {
      static constexpr const char* kTcBf16[2][5] = {
          {"nc_dsa_indexer_score_tc_cuda<false, true, 1>",
           "nc_dsa_indexer_score_tc_cuda<false, true, 2>",
           "nc_dsa_indexer_score_tc_cuda<false, true, 4>",
           "nc_dsa_indexer_score_tc_cuda<false, true, 8>",
           "nc_dsa_indexer_score_tc_cuda<false, true, 16>"},
          {"nc_dsa_indexer_score_tc_cuda<true, true, 1>",
           "nc_dsa_indexer_score_tc_cuda<true, true, 2>",
           "nc_dsa_indexer_score_tc_cuda<true, true, 4>",
           "nc_dsa_indexer_score_tc_cuda<true, true, 8>",
           "nc_dsa_indexer_score_tc_cuda<true, true, 16>"},
      };
      static constexpr const char* kTcFp8[2][5] = {
          {"nc_dsa_indexer_score_tc_fp8_cuda<false, true, 1>",
           "nc_dsa_indexer_score_tc_fp8_cuda<false, true, 2>",
           "nc_dsa_indexer_score_tc_fp8_cuda<false, true, 4>",
           "nc_dsa_indexer_score_tc_fp8_cuda<false, true, 8>",
           "nc_dsa_indexer_score_tc_fp8_cuda<false, true, 16>"},
          {"nc_dsa_indexer_score_tc_fp8_cuda<true, true, 1>",
           "nc_dsa_indexer_score_tc_fp8_cuda<true, true, 2>",
           "nc_dsa_indexer_score_tc_fp8_cuda<true, true, 4>",
           "nc_dsa_indexer_score_tc_fp8_cuda<true, true, 8>",
           "nc_dsa_indexer_score_tc_fp8_cuda<true, true, 16>"},
      };
      int hi = 0;
      if (h == 2u) hi = 1;
      else if (h == 4u) hi = 2;
      else if (h == 8u) hi = 3;
      else if (h == 16u) hi = 4;
      return fp8_tc ? kTcFp8[w_f32 ? 1 : 0][hi] : kTcBf16[w_f32 ? 1 : 0][hi];
    };

    static constexpr const char* kSimdLin[2][2] = {
        {"nc_dsa_indexer_score_simd_cuda<false, true, false>",
         "nc_dsa_indexer_score_simd_cuda<false, true, true>"},
        {"nc_dsa_indexer_score_simd_cuda<true, true, false>",
         "nc_dsa_indexer_score_simd_cuda<true, true, true>"},
    };
    static constexpr const char* kSharedKLin[2][2] = {
        {"nc_dsa_indexer_score_decode_sharedk_cuda<false, true, false>",
         "nc_dsa_indexer_score_decode_sharedk_cuda<false, true, true>"},
        {"nc_dsa_indexer_score_decode_sharedk_cuda<true, true, false>",
         "nc_dsa_indexer_score_decode_sharedk_cuda<true, true, true>"},
    };

    auto mark_all_ws_war = [&]() {
      if (scores_ws) encoder.set_output_array(*scores_ws);
      if (cand_ids_ws) encoder.set_output_array(*cand_ids_ws);
      if (cand_scores_ws) encoder.set_output_array(*cand_scores_ws);
      if (row_delta_ws) encoder.set_output_array(*row_delta_ws);
      if (q_round_ws) encoder.set_output_array(*q_round_ws);
      if (q_fp8_ws) {
        encoder.set_output_array(*q_fp8_ws);
        encoder.set_output_array(*q_fp8_scales_ws);
      }
    };

    for (uint32_t q0 = 0u; q0 < Q; q0 += tile_q) {
      const uint32_t nq = std::min<uint32_t>(tile_q, Q - q0);

      // 1. Score ONCE into `scores_ws`
      if (need_score) {
        const bool use_tc = h_divides_16 && tc_arch_ok &&
            (prefill_tc_eligible ? (nq >= 8u) : (nq >= 25u));
        const bool use_sharedk = !use_tc && (nq >= 2u) && (nq <= 24u);

        if (use_tc) {
          auto fn_tc =
              dsa_kernel(encoder.device(), get_tc_linear_entry(H_idx, use_fp8_tc));
          ensure_smem_carveout(fn_tc, 100);
          const uint32_t grid_x = (nq + tc_super_bq - 1u) / tc_super_bq;
          if (use_fp8_tc) {
            encoder.set_input_array(*q_fp8_ws);
            encoder.set_input_array(*q_fp8_scales_ws);
            encoder.set_input_array(q_idx);
            encoder.set_input_array(weights);
            encoder.set_input_array(index_cache);
            encoder.set_input_array(*index_scales);
            encoder.set_input_array(q_positions);
            encoder.set_output_array(*scores_ws);

            cu::KernelArgs sargs;
            sargs.append(*q_fp8_ws);
            sargs.append(*q_fp8_scales_ws);
            sargs.append(q_idx);
            sargs.append(weights);
            sargs.append(index_cache);
            sargs.append(*index_scales);
            sargs.append<CUdeviceptr>(0);
            sargs.append<CUdeviceptr>(0);
            sargs.append<CUdeviceptr>(0);
            sargs.append<CUdeviceptr>(0);
            sargs.append(q_positions);
            sargs.append(*scores_ws);
            sargs.append<uint32_t>(nq);
            sargs.append<uint32_t>(q0);
            sargs.append<uint32_t>(tc_super_bq);
            sargs.append<uint32_t>(topk_);
            sargs.append<uint32_t>(max_keys);
            sargs.append<uint32_t>(0u);
            sargs.append<uint32_t>(max_keys);
            sargs.append<uint32_t>(score_stride);
            sargs.append<uint32_t>(cap_keys);
            sargs.append<uint32_t>(1u);
            sargs.append<uint32_t>(1u);
            sargs.append<uint32_t>(1u);
            sargs.append<uint32_t>(cap_keys);
            sargs.append<uint32_t>(0u);
            sargs.append<float>(scale_);
            sargs.append<uint64_t>(w_row_stride);
            encoder.add_kernel_node_raw(
                fn_tc, dim3(grid_x, score_grid_x_tc, 1), dim3(256, 1, 1), {}, 0,
                sargs.args());
          } else {
            encoder.set_input_array(q_score_src);
            encoder.set_input_array(weights);
            encoder.set_input_array(index_cache);
            encoder.set_input_array(q_positions);
            encoder.set_output_array(*scores_ws);

            cu::KernelArgs sargs;
            sargs.append(q_score_src);
            sargs.append(weights);
            sargs.append(index_cache);
            sargs.append<CUdeviceptr>(0);
            sargs.append<CUdeviceptr>(0);
            sargs.append<CUdeviceptr>(0);
            sargs.append(q_positions);
            sargs.append(*scores_ws);
            sargs.append<uint32_t>(nq);
            sargs.append<uint32_t>(q0);
            sargs.append<uint32_t>(tc_super_bq);
            sargs.append<uint32_t>(topk_);
            sargs.append<uint32_t>(max_keys);
            sargs.append<uint32_t>(0u);
            sargs.append<uint32_t>(max_keys);
            sargs.append<uint32_t>(score_stride);
            sargs.append<uint32_t>(cap_keys);
            sargs.append<uint32_t>(1u);
            sargs.append<uint32_t>(1u);
            sargs.append<uint32_t>(1u);
            sargs.append<uint32_t>(cap_keys);
            sargs.append<uint32_t>(0u);
            sargs.append<float>(scale_);
            sargs.append<uint64_t>(w_row_stride);
            encoder.add_kernel_node_raw(
                fn_tc, dim3(grid_x, score_grid_x_tc, 1), dim3(256, 1, 1), {}, 0,
                sargs.args());
          }
        } else {
          encoder.set_input_array(q_score_src);
          encoder.set_input_array(weights);
          encoder.set_input_array(index_cache);
          if (index_scales) encoder.set_input_array(*index_scales);
          encoder.set_input_array(q_positions);
          encoder.set_output_array(*scores_ws);

          cu::KernelArgs sargs;
          sargs.append(q_score_src);
          sargs.append(weights);
          sargs.append(index_cache);
          if (index_scales) {
            sargs.append(*index_scales);
          } else {
            sargs.append<CUdeviceptr>(0);
          }
          sargs.append<CUdeviceptr>(0);
          sargs.append<CUdeviceptr>(0);
          sargs.append<CUdeviceptr>(0);
          sargs.append<CUdeviceptr>(0);
          sargs.append(q_positions);
          sargs.append(*scores_ws);
          sargs.append<uint32_t>(nq);
          sargs.append<uint32_t>(q0);
          if (use_sharedk) {
            auto fn_sk = dsa_kernel(
                encoder.device(),
                kSharedKLin[w_f32 ? 1 : 0][idx_is_fp8_ ? 1 : 0]);
            ensure_smem_carveout(fn_sk, 0);
            const uint32_t q_group_size = std::min<uint32_t>(8u, nq);
            const uint32_t sk_grid_y =
                (nq + q_group_size - 1u) / q_group_size;
            sargs.append<uint32_t>(q_group_size);
            sargs.append<uint32_t>(H_idx);
            sargs.append<uint32_t>(topk_);
            sargs.append<uint32_t>(max_keys);
            sargs.append<uint32_t>(score_stride);
            sargs.append<uint32_t>(cap_keys);
            sargs.append<uint32_t>(1u);
            sargs.append<uint32_t>(1u);
            sargs.append<uint32_t>(1u);
            sargs.append<uint32_t>(cap_keys);
            sargs.append<uint32_t>(0u);
            sargs.append<float>(scale_);
            sargs.append<uint64_t>(w_row_stride);
            sargs.append<uint32_t>(fuse_fp8_round_q);
            encoder.add_kernel_node_raw(
                fn_sk, dim3(score_grid_x_32, sk_grid_y, 1), dim3(256, 1, 1), {},
                0, sargs.args());
          } else {
            auto fn_simd = dsa_kernel(
                encoder.device(),
                kSimdLin[w_f32 ? 1 : 0][idx_is_fp8_ ? 1 : 0]);
            ensure_smem_carveout(fn_simd, 0);
            sargs.append<uint32_t>(H_idx);
            sargs.append<uint32_t>(topk_);
            sargs.append<uint32_t>(max_keys);
            sargs.append<uint32_t>(score_stride);
            sargs.append<uint32_t>(cap_keys);
            sargs.append<uint32_t>(1u);
            sargs.append<uint32_t>(1u);
            sargs.append<uint32_t>(1u);
            sargs.append<uint32_t>(cap_keys);
            sargs.append<uint32_t>(0u);
            sargs.append<float>(scale_);
            sargs.append<uint64_t>(w_row_stride);
            sargs.append<uint32_t>(fuse_fp8_round_q);
            encoder.add_kernel_node_raw(
                fn_simd, dim3(score_grid_x_32, nq, 1), dim3(256, 1, 1), {}, 0,
                sargs.args());
          }
        }
      }

      const auto pl = plan_2stage(nq);

      // 2. Pass A (`sel_res` -> outputs[0]): unbiased resident-only top-K
      if (pl.active) {
        encoder.set_input_array(*scores_ws);
        encoder.set_input_array(q_positions);
        encoder.set_input_array(res_bits);
        encoder.set_output_array(*cand_ids_ws);
        encoder.set_output_array(*cand_scores_ws);
        cu::KernelArgs pargs;
        pargs.append(*scores_ws);
        pargs.append(q_positions);
        pargs.append(res_bits);
        pargs.append(*cand_ids_ws);
        pargs.append(*cand_scores_ws);
        pargs.append<uint32_t>(nq);
        pargs.append<uint32_t>(q0);
        pargs.append<uint32_t>(topk_);
        pargs.append<uint32_t>(max_keys);
        pargs.append<uint32_t>(score_stride);
        pargs.append<uint32_t>(pl.num_parts);
        pargs.append<uint32_t>(res_words);
        pargs.append<uint32_t>(b_shift);
        encoder.add_kernel_node_raw(
            fn_part_res, dim3(nq, pl.num_parts, 1), dim3(pl.tg_part, 1, 1), {},
            0, pargs.args());

        encoder.set_input_array(*cand_ids_ws);
        encoder.set_input_array(*cand_scores_ws);
        encoder.set_input_array(q_positions);
        encoder.set_input_array(res_bits);
        encoder.set_output_array(outputs[0]);
        // WAR barrier on cand_* so Pass B's Stage-1 waits before reusing them,
        // while keeping `scores_ws` strictly read-only across both passes.
        encoder.set_output_array(*cand_ids_ws);
        encoder.set_output_array(*cand_scores_ws);
        cu::KernelArgs margs;
        margs.append(*cand_ids_ws);
        margs.append(*cand_scores_ws);
        margs.append(q_positions);
        margs.append(res_bits);
        margs.append(outputs[0]);
        margs.append<uint32_t>(nq);
        margs.append<uint32_t>(q0);
        margs.append<uint32_t>(topk_);
        margs.append<uint32_t>(max_keys);
        margs.append<uint32_t>(pl.num_parts);
        margs.append<uint32_t>(res_words);
        margs.append<uint32_t>(b_shift);
        encoder.add_kernel_node_raw(
            fn_merge_res, dim3(nq, 1, 1), dim3(pl.tg_merge, 1, 1), {}, 0,
            margs.args());
      } else {
        if (scores_ws) encoder.set_input_array(*scores_ws);
        encoder.set_input_array(q_positions);
        encoder.set_input_array(res_bits);
        encoder.set_output_array(outputs[0]);
        cu::KernelArgs targs;
        if (scores_ws) {
          targs.append(*scores_ws);
        } else {
          targs.append<CUdeviceptr>(0);
        }
        targs.append(q_positions);
        targs.append(res_bits);
        targs.append(outputs[0]);
        targs.append<uint32_t>(nq);
        targs.append<uint32_t>(q0);
        targs.append<uint32_t>(topk_);
        targs.append<uint32_t>(max_keys);
        targs.append<uint32_t>(score_stride);
        targs.append<uint32_t>(res_words);
        targs.append<uint32_t>(b_shift);
        encoder.add_kernel_node_raw(
            fn_select_res, dim3(nq, 1, 1), dim3(tg_1stage, 1, 1), {}, 0,
            targs.args());
      }

      // 3. Optional deterministic FP64 score mean -> row_delta for Pass B
      if (apply_bonus) {
        encoder.set_input_array(*scores_ws);
        encoder.set_input_array(q_positions);
        encoder.set_output_array(*row_delta_ws);
        cu::KernelArgs margs;
        margs.append(*scores_ws);
        margs.append(q_positions);
        margs.append(*row_delta_ws);
        margs.append<uint32_t>(nq);
        margs.append<uint32_t>(q0);
        margs.append<uint32_t>(topk_);
        margs.append<uint32_t>(max_keys);
        margs.append<uint32_t>(score_stride);
        margs.append<float>(residency_bonus_);
        encoder.add_kernel_node_raw(
            fn_mean, dim3(nq, 1, 1), dim3(1024, 1, 1), {}, 0, margs.args());
      }

      // 4. Pass B (`sel_next` -> outputs[1]): all-tokens top-K + optional bonus
      if (pl.active) {
        encoder.set_input_array(*scores_ws);
        encoder.set_input_array(q_positions);
        if (apply_bonus) {
          encoder.set_input_array(res_bits);
          encoder.set_input_array(*row_delta_ws);
        }
        encoder.set_output_array(*cand_ids_ws);
        encoder.set_output_array(*cand_scores_ws);
        cu::KernelArgs pargs;
        pargs.append(*scores_ws);
        pargs.append(q_positions);
        if (apply_bonus) {
          pargs.append(res_bits);
          pargs.append(*row_delta_ws);
        }
        pargs.append(*cand_ids_ws);
        pargs.append(*cand_scores_ws);
        pargs.append<uint32_t>(nq);
        pargs.append<uint32_t>(q0);
        pargs.append<uint32_t>(topk_);
        pargs.append<uint32_t>(max_keys);
        pargs.append<uint32_t>(score_stride);
        pargs.append<uint32_t>(pl.num_parts);
        if (apply_bonus) {
          pargs.append<uint32_t>(res_words);
          pargs.append<uint32_t>(b_shift);
        } else {
          pargs.append<uint32_t>(0xFFFFFFFFu);
          pargs.append<uint32_t>(0u);
          pargs.append<uint32_t>(0u);
        }
        encoder.add_kernel_node_raw(
            fn_part_next, dim3(nq, pl.num_parts, 1), dim3(pl.tg_part, 1, 1), {},
            0, pargs.args());

        encoder.set_input_array(*cand_ids_ws);
        encoder.set_input_array(*cand_scores_ws);
        encoder.set_input_array(q_positions);
        encoder.set_output_array(outputs[1]);
        mark_all_ws_war();
        cu::KernelArgs margs;
        margs.append(*cand_ids_ws);
        margs.append(*cand_scores_ws);
        margs.append(q_positions);
        margs.append(outputs[1]);
        margs.append<uint32_t>(nq);
        margs.append<uint32_t>(q0);
        margs.append<uint32_t>(topk_);
        margs.append<uint32_t>(max_keys);
        margs.append<uint32_t>(pl.num_parts);
        encoder.add_kernel_node_raw(
            fn_merge_next, dim3(nq, 1, 1), dim3(pl.tg_merge, 1, 1), {}, 0,
            margs.args());
      } else {
        if (scores_ws) encoder.set_input_array(*scores_ws);
        encoder.set_input_array(q_positions);
        if (apply_bonus) {
          encoder.set_input_array(res_bits);
          encoder.set_input_array(*row_delta_ws);
        }
        encoder.set_output_array(outputs[1]);
        mark_all_ws_war();
        cu::KernelArgs targs;
        if (scores_ws) {
          targs.append(*scores_ws);
        } else {
          targs.append<CUdeviceptr>(0);
        }
        targs.append(q_positions);
        if (apply_bonus) {
          targs.append(res_bits);
          targs.append(*row_delta_ws);
        }
        targs.append(outputs[1]);
        targs.append<uint32_t>(nq);
        targs.append<uint32_t>(q0);
        targs.append<uint32_t>(topk_);
        targs.append<uint32_t>(max_keys);
        targs.append<uint32_t>(score_stride);
        if (apply_bonus) {
          targs.append<uint32_t>(res_words);
          targs.append<uint32_t>(b_shift);
        }
        encoder.add_kernel_node_raw(
            fn_select_next, dim3(nq, 1, 1), dim3(tg_1stage, 1, 1), {}, 0,
            targs.args());
      }
    }
  }

 private:
  uint32_t block_size_;
  uint32_t max_keys_hint_;
  uint32_t topk_;
  float scale_;
  bool fp8_round_q_;
  float residency_bonus_;
  bool idx_is_fp8_;
};

// ============================================================================
// 4. Paged Sparse / Dense MQA Primitive (H_kv = 1, D = 256, BF16 / Int8 / FP8)
// ============================================================================
class NemochonkDsaPagedMqaCuda final : public UnaryPrimitive {
 public:
  NemochonkDsaPagedMqaCuda(
      Stream stream,
      float sm_scale,
      uint32_t kv_fmt,
      bool use_sparse,
      uint32_t max_seq_len_hint)
      : UnaryPrimitive(stream),
        sm_scale_(sm_scale),
        kv_fmt_(kv_fmt),
        use_sparse_(use_sparse),
        max_seq_len_hint_(max_seq_len_hint) {}

  DEFINE_NAME(NemochonkDsaPagedMqaCuda)

  bool is_equivalent(const Primitive& other) const override {
    const auto* rhs = dynamic_cast<const NemochonkDsaPagedMqaCuda*>(&other);
    return rhs && sm_scale_ == rhs->sm_scale_ && kv_fmt_ == rhs->kv_fmt_ &&
        use_sparse_ == rhs->use_sparse_ &&
        max_seq_len_hint_ == rhs->max_seq_len_hint_;
  }

  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    return {inputs[0].shape()};
  }

  void eval_cpu(const std::vector<array>&, array&) override {
    throw std::runtime_error("NemochonkDsaPagedMqaCuda requires CUDA");
  }

  void eval_gpu(const std::vector<array>& inputs, array& out) override {
    auto& encoder = cu::get_command_encoder(stream());

    // inputs: [q, key_cache, value_cache, block_tables, q_seq_ids, q_positions,
    //          (k_scales, v_scales if kv_fmt_ != 0), (topk_indices if use_sparse_)]
    const bool has_scales = (kv_fmt_ != 0u);
    size_t idx = 6u;
    const size_t ks_idx = has_scales ? idx++ : 0u;
    const size_t vs_idx = has_scales ? idx++ : 0u;
    const size_t tk_idx = use_sparse_ ? idx++ : 0u;

    const array* ks_in_ptr = has_scales ? &inputs[ks_idx] : nullptr;
    const array* vs_in_ptr = has_scales ? &inputs[vs_idx] : nullptr;

    // WAR safety: record KV + scale pool reads before dispatching any reader.
    mlx_node::inkling2_cuda::record_kv_pool_read(
        encoder, inputs[1], inputs[2], ks_in_ptr, vs_in_ptr);

    const uint32_t H_q_in = static_cast<uint32_t>(inputs[0].shape(1));
    uint64_t q_row_stride = static_cast<uint64_t>(H_q_in) * 256ull;
    array q_b = prepare_row_strided<16>(
        inputs[0], static_cast<size_t>(H_q_in) * 256u, q_row_stride,
        stream(), encoder);
    array kc_b = cu::ensure_row_contiguous_aligned<16>(inputs[1], stream(), encoder);
    array vc_b = cu::ensure_row_contiguous_aligned<16>(inputs[2], stream(), encoder);
    array bt_b = cu::ensure_row_contiguous_aligned<4>(inputs[3], stream(), encoder);
    array sid_b = cu::ensure_row_contiguous_aligned<4>(inputs[4], stream(), encoder);
    array pos_b = cu::ensure_row_contiguous_aligned<4>(inputs[5], stream(), encoder);
    std::optional<array> ks_b;
    std::optional<array> vs_b;
    std::optional<array> tk_b;
    if (kv_fmt_ == 1u) {
      ks_b.emplace(
          cu::ensure_row_contiguous_aligned<4>(inputs[ks_idx], stream(), encoder));
      vs_b.emplace(
          cu::ensure_row_contiguous_aligned<4>(inputs[vs_idx], stream(), encoder));
    } else if (kv_fmt_ == 2u) {
      ks_b.emplace(
          cu::ensure_row_contiguous_aligned<2>(inputs[ks_idx], stream(), encoder));
      vs_b.emplace(
          cu::ensure_row_contiguous_aligned<2>(inputs[vs_idx], stream(), encoder));
    }
    if (use_sparse_) {
      tk_b.emplace(
          cu::ensure_row_contiguous_aligned<4>(inputs[tk_idx], stream(), encoder));
    }

    out.set_data(cu::malloc_async(out.nbytes(), encoder));

    const uint32_t Q = static_cast<uint32_t>(q_b.shape(0));
    const uint32_t H_q = static_cast<uint32_t>(q_b.shape(1));
    const uint32_t head_groups = (H_q + 1u) / 2u;
    const uint32_t num_pages = static_cast<uint32_t>(kc_b.shape(0));
    const uint32_t block_size = static_cast<uint32_t>(kc_b.shape(2));
    const uint32_t num_seqs = static_cast<uint32_t>(bt_b.shape(0));
    const uint32_t max_blocks = static_cast<uint32_t>(bt_b.shape(1));
    const uint32_t topk =
        use_sparse_ ? static_cast<uint32_t>(tk_b->shape(1)) : 0u;

    const uint64_t cap_keys64 =
        static_cast<uint64_t>(max_blocks) * static_cast<uint64_t>(block_size);
    const uint32_t cap_keys =
        static_cast<uint32_t>(std::min<uint64_t>(cap_keys64, 1000000000ull));
    uint32_t raw_max_keys = cap_keys;
    if (max_seq_len_hint_ > 0u && max_seq_len_hint_ < raw_max_keys) {
      raw_max_keys = max_seq_len_hint_;
    }
    const uint32_t max_keys = (Q >= 25u && raw_max_keys > 32768u)
        ? std::min<uint32_t>(cap_keys, ((raw_max_keys + 16383u) / 16384u) * 16384u)
        : bucket_dsa_max_keys(raw_max_keys, cap_keys);

    const int cuda_dev = encoder.device().cuda_device();
    const int sm_count = device_sm_count(cuda_dev);
    const int sm_major = encoder.device().compute_capability_major();
    const uint32_t h_tiles = (H_q + 15u) / 16u;

    const bool use_dense_4q_tc =
        (!use_sparse_) && (sm_major >= 8) && (Q >= 192u) && (Q >= num_seqs * 16u);
    if (use_dense_4q_tc) {
      encoder.set_input_array(q_b);
      encoder.set_input_array(kc_b);
      encoder.set_input_array(vc_b);
      if (has_scales) {
        encoder.set_input_array(*ks_b);
        encoder.set_input_array(*vs_b);
      }
      encoder.set_input_array(bt_b);
      encoder.set_input_array(sid_b);
      encoder.set_input_array(pos_b);
      encoder.set_output_array(out);

      static constexpr const char* kDenseTcEntries[3] = {
          "nc_dsa_paged_mqa_prefill_dense_tc_cuda<0>",
          "nc_dsa_paged_mqa_prefill_dense_tc_cuda<1>",
          "nc_dsa_paged_mqa_prefill_dense_tc_cuda<2>",
      };
      auto fn = dsa_kernel(encoder.device(), kDenseTcEntries[kv_fmt_]);
      constexpr int kDenseSmemBytes = 49664;
      ensure_dynamic_smem(fn, kDenseSmemBytes);
      ensure_smem_carveout(fn, 100);
      cu::KernelArgs args;
      args.append(q_b);
      args.append(kc_b);
      args.append(vc_b);
      if (has_scales) {
        args.append(*ks_b);
        args.append(*vs_b);
      } else {
        args.append<CUdeviceptr>(0);
        args.append<CUdeviceptr>(0);
      }
      args.append(bt_b);
      args.append(sid_b);
      args.append(pos_b);
      args.append(out);
      args.append<uint32_t>(Q);
      args.append<uint32_t>(H_q);
      args.append<uint32_t>(block_size);
      args.append<uint32_t>(num_pages);
      args.append<uint32_t>(max_blocks);
      args.append<uint32_t>(num_seqs);
      args.append<uint32_t>(max_keys);
      args.append<float>(sm_scale_);
      args.append<uint64_t>(q_row_stride);
      encoder.add_kernel_node_raw(
          fn, dim3((Q + 3u) / 4u, h_tiles, 1), dim3(128, 1, 1), {},
          kDenseSmemBytes, args.args());
      return;
    }

    const uint32_t work_keys = use_sparse_ ? topk : max_keys;
    if (sm_major >= 8 && H_q >= 8u) {
      static constexpr const char* kTc16hEntries[3][2] = {
          {"nc_dsa_paged_mqa_prefill_sparse_tc_cuda<0, false>",
           "nc_dsa_paged_mqa_prefill_sparse_tc_cuda<0, true>"},
          {"nc_dsa_paged_mqa_prefill_sparse_tc_cuda<1, false>",
           "nc_dsa_paged_mqa_prefill_sparse_tc_cuda<1, true>"},
          {"nc_dsa_paged_mqa_prefill_sparse_tc_cuda<2, false>",
           "nc_dsa_paged_mqa_prefill_sparse_tc_cuda<2, true>"},
      };
      auto fn = dsa_kernel(
          encoder.device(),
          kTc16hEntries[kv_fmt_][use_sparse_ ? 1 : 0]);
      ensure_smem_carveout(fn, 100);

      const uint32_t k_splits =
          choose_tc_mqa_k_splits(Q, h_tiles, work_keys, sm_count);

      if (k_splits == 1u) {
        encoder.set_input_array(q_b);
        encoder.set_input_array(kc_b);
        encoder.set_input_array(vc_b);
        if (has_scales) {
          encoder.set_input_array(*ks_b);
          encoder.set_input_array(*vs_b);
        }
        encoder.set_input_array(bt_b);
        encoder.set_input_array(sid_b);
        encoder.set_input_array(pos_b);
        if (use_sparse_) encoder.set_input_array(*tk_b);
        encoder.set_output_array(out);

        cu::KernelArgs args;
        args.append(q_b);
        args.append(kc_b);
        args.append(vc_b);
        if (has_scales) {
          args.append(*ks_b);
          args.append(*vs_b);
        } else {
          args.append<CUdeviceptr>(0);
          args.append<CUdeviceptr>(0);
        }
        args.append(bt_b);
        args.append(sid_b);
        args.append(pos_b);
        if (use_sparse_) {
          args.append(*tk_b);
        } else {
          args.append<CUdeviceptr>(0);
        }
        args.append(out);
        args.append<CUdeviceptr>(0);
        args.append<CUdeviceptr>(0);
        args.append<CUdeviceptr>(0);
        args.append<uint32_t>(Q);
        args.append<uint32_t>(H_q);
        args.append<uint32_t>(block_size);
        args.append<uint32_t>(num_pages);
        args.append<uint32_t>(max_blocks);
        args.append<uint32_t>(num_seqs);
        args.append<uint32_t>(topk);
        args.append<uint32_t>(1u);
        args.append<uint32_t>(max_keys);
        args.append<float>(sm_scale_);
        args.append<uint64_t>(q_row_stride);
        encoder.add_kernel_node_raw(
            fn, dim3(Q, h_tiles, 1), dim3(128, 1, 1), {}, 0, args.args());
        return;
      }

      const size_t need_part = static_cast<size_t>(Q) * static_cast<size_t>(H_q) *
          static_cast<size_t>(k_splits);
      auto& ws = get_dsa_workspace(cuda_dev, stream().index);
      uint64_t my_gen = 0;
      size_t alloc_bytes = 0;
      std::optional<array> po_ws;
      std::optional<array> pm_ws;
      std::optional<array> pl_ws;
      {
        std::lock_guard<std::mutex> lk(ws.mu);
        my_gen = ++ws.use_gen;
        ws.ensure_locked(0u, 0u, 0u, need_part, encoder);
        po_ws.emplace(*ws.partial_o);
        pm_ws.emplace(*ws.partial_m);
        pl_ws.emplace(*ws.partial_l);
        alloc_bytes = ws.allocated_bytes_locked();
      }
      encoder.add_temporary(*po_ws);
      encoder.add_temporary(*pm_ws);
      encoder.add_temporary(*pl_ws);
      schedule_dsa_idle_release(ws, my_gen, alloc_bytes, encoder);

      encoder.set_input_array(q_b);
      encoder.set_input_array(kc_b);
      encoder.set_input_array(vc_b);
      if (has_scales) {
        encoder.set_input_array(*ks_b);
        encoder.set_input_array(*vs_b);
      }
      encoder.set_input_array(bt_b);
      encoder.set_input_array(sid_b);
      encoder.set_input_array(pos_b);
      if (use_sparse_) encoder.set_input_array(*tk_b);
      encoder.set_output_array(*po_ws);
      encoder.set_output_array(*pm_ws);
      encoder.set_output_array(*pl_ws);

      cu::KernelArgs s1args;
      s1args.append(q_b);
      s1args.append(kc_b);
      s1args.append(vc_b);
      if (has_scales) {
        s1args.append(*ks_b);
        s1args.append(*vs_b);
      } else {
        s1args.append<CUdeviceptr>(0);
        s1args.append<CUdeviceptr>(0);
      }
      s1args.append(bt_b);
      s1args.append(sid_b);
      s1args.append(pos_b);
      if (use_sparse_) {
        s1args.append(*tk_b);
      } else {
        s1args.append<CUdeviceptr>(0);
      }
      s1args.append<CUdeviceptr>(0);
      s1args.append(*po_ws);
      s1args.append(*pm_ws);
      s1args.append(*pl_ws);
      s1args.append<uint32_t>(Q);
      s1args.append<uint32_t>(H_q);
      s1args.append<uint32_t>(block_size);
      s1args.append<uint32_t>(num_pages);
      s1args.append<uint32_t>(max_blocks);
      s1args.append<uint32_t>(num_seqs);
      s1args.append<uint32_t>(topk);
      s1args.append<uint32_t>(k_splits);
      s1args.append<uint32_t>(max_keys);
      s1args.append<float>(sm_scale_);
      s1args.append<uint64_t>(q_row_stride);
      encoder.add_kernel_node_raw(
          fn, dim3(Q, h_tiles, k_splits), dim3(128, 1, 1), {}, 0, s1args.args());

      auto fn_s2 = dsa_kernel(encoder.device(), "nc_dsa_mqa_reduce_cuda");
      ensure_smem_carveout(fn_s2, 0);
      encoder.set_input_array(*po_ws);
      encoder.set_input_array(*pm_ws);
      encoder.set_input_array(*pl_ws);
      encoder.set_output_array(out);
      // WAR barriers on reusable split-K workspace buffers.
      encoder.set_output_array(*po_ws);
      encoder.set_output_array(*pm_ws);
      encoder.set_output_array(*pl_ws);
      cu::KernelArgs s2args;
      s2args.append(*po_ws);
      s2args.append(*pm_ws);
      s2args.append(*pl_ws);
      s2args.append(out);
      s2args.append<uint32_t>(Q);
      s2args.append<uint32_t>(H_q);
      s2args.append<uint32_t>(k_splits);
      encoder.add_kernel_node_raw(
          fn_s2, dim3(Q, H_q, 1), dim3(256, 1, 1), {}, 0, s2args.args());
      return;
    }

    // Fallback: Scalar/SIMD Split-K MQA (H_q < 8 or SM < 80)
    const uint32_t k_splits =
        choose_mqa_k_splits(Q, head_groups, work_keys, sm_count);

    static constexpr const char* kSplitkEntries[3][2] = {
        {"nc_dsa_paged_mqa_splitk_cuda<0, false>",
         "nc_dsa_paged_mqa_splitk_cuda<0, true>"},
        {"nc_dsa_paged_mqa_splitk_cuda<1, false>",
         "nc_dsa_paged_mqa_splitk_cuda<1, true>"},
        {"nc_dsa_paged_mqa_splitk_cuda<2, false>",
         "nc_dsa_paged_mqa_splitk_cuda<2, true>"},
    };
    auto fn_s1 = dsa_kernel(
        encoder.device(),
        kSplitkEntries[kv_fmt_][use_sparse_ ? 1 : 0]);
    ensure_smem_carveout(fn_s1, 0);

    if (k_splits == 1u) {
      encoder.set_input_array(q_b);
      encoder.set_input_array(kc_b);
      encoder.set_input_array(vc_b);
      if (has_scales) {
        encoder.set_input_array(*ks_b);
        encoder.set_input_array(*vs_b);
      }
      encoder.set_input_array(bt_b);
      encoder.set_input_array(sid_b);
      encoder.set_input_array(pos_b);
      if (use_sparse_) encoder.set_input_array(*tk_b);
      encoder.set_output_array(out);

      cu::KernelArgs args;
      args.append(q_b);
      args.append(kc_b);
      args.append(vc_b);
      if (has_scales) {
        args.append(*ks_b);
        args.append(*vs_b);
      } else {
        args.append<CUdeviceptr>(0);
        args.append<CUdeviceptr>(0);
      }
      args.append(bt_b);
      args.append(sid_b);
      args.append(pos_b);
      if (use_sparse_) {
        args.append(*tk_b);
      } else {
        args.append<CUdeviceptr>(0);
      }
      args.append(out);
      args.append<CUdeviceptr>(0);
      args.append<CUdeviceptr>(0);
      args.append<CUdeviceptr>(0);
      args.append<uint32_t>(Q);
      args.append<uint32_t>(H_q);
      args.append<uint32_t>(head_groups);
      args.append<uint32_t>(block_size);
      args.append<uint32_t>(num_pages);
      args.append<uint32_t>(max_blocks);
      args.append<uint32_t>(num_seqs);
      args.append<uint32_t>(topk);
      args.append<uint32_t>(1u);
      args.append<uint32_t>(max_keys);
      args.append<float>(sm_scale_);
      args.append<uint64_t>(q_row_stride);
      encoder.add_kernel_node_raw(
          fn_s1, dim3(Q, head_groups, 1), dim3(256, 1, 1), {}, 0, args.args());
      return;
    }

    const size_t need_part = static_cast<size_t>(Q) * static_cast<size_t>(H_q) *
        static_cast<size_t>(k_splits);
    auto& ws = get_dsa_workspace(cuda_dev, stream().index);
    uint64_t my_gen = 0;
    size_t alloc_bytes = 0;
    std::optional<array> po_ws;
    std::optional<array> pm_ws;
    std::optional<array> pl_ws;
    {
      std::lock_guard<std::mutex> lk(ws.mu);
      my_gen = ++ws.use_gen;
      ws.ensure_locked(0u, 0u, 0u, need_part, encoder);
      po_ws.emplace(*ws.partial_o);
      pm_ws.emplace(*ws.partial_m);
      pl_ws.emplace(*ws.partial_l);
      alloc_bytes = ws.allocated_bytes_locked();
    }
    encoder.add_temporary(*po_ws);
    encoder.add_temporary(*pm_ws);
    encoder.add_temporary(*pl_ws);
    schedule_dsa_idle_release(ws, my_gen, alloc_bytes, encoder);

    encoder.set_input_array(q_b);
    encoder.set_input_array(kc_b);
    encoder.set_input_array(vc_b);
    if (has_scales) {
      encoder.set_input_array(*ks_b);
      encoder.set_input_array(*vs_b);
    }
    encoder.set_input_array(bt_b);
    encoder.set_input_array(sid_b);
    encoder.set_input_array(pos_b);
    if (use_sparse_) encoder.set_input_array(*tk_b);
    encoder.set_output_array(*po_ws);
    encoder.set_output_array(*pm_ws);
    encoder.set_output_array(*pl_ws);

    cu::KernelArgs s1args;
    s1args.append(q_b);
    s1args.append(kc_b);
    s1args.append(vc_b);
    if (has_scales) {
      s1args.append(*ks_b);
      s1args.append(*vs_b);
    } else {
      s1args.append<CUdeviceptr>(0);
      s1args.append<CUdeviceptr>(0);
    }
    s1args.append(bt_b);
    s1args.append(sid_b);
    s1args.append(pos_b);
    if (use_sparse_) {
      s1args.append(*tk_b);
    } else {
      s1args.append<CUdeviceptr>(0);
    }
    s1args.append<CUdeviceptr>(0);
    s1args.append(*po_ws);
    s1args.append(*pm_ws);
    s1args.append(*pl_ws);
    s1args.append<uint32_t>(Q);
    s1args.append<uint32_t>(H_q);
    s1args.append<uint32_t>(head_groups);
    s1args.append<uint32_t>(block_size);
    s1args.append<uint32_t>(num_pages);
    s1args.append<uint32_t>(max_blocks);
    s1args.append<uint32_t>(num_seqs);
    s1args.append<uint32_t>(topk);
    s1args.append<uint32_t>(k_splits);
    s1args.append<uint32_t>(max_keys);
    s1args.append<float>(sm_scale_);
    s1args.append<uint64_t>(q_row_stride);
    encoder.add_kernel_node_raw(
        fn_s1, dim3(Q, head_groups, k_splits), dim3(256, 1, 1), {}, 0,
        s1args.args());

    auto fn_s2 = dsa_kernel(encoder.device(), "nc_dsa_mqa_reduce_cuda");
    ensure_smem_carveout(fn_s2, 0);
    encoder.set_input_array(*po_ws);
    encoder.set_input_array(*pm_ws);
    encoder.set_input_array(*pl_ws);
    encoder.set_output_array(out);
    // WAR barriers on reusable split-K workspace buffers.
    encoder.set_output_array(*po_ws);
    encoder.set_output_array(*pm_ws);
    encoder.set_output_array(*pl_ws);
    cu::KernelArgs s2args;
    s2args.append(*po_ws);
    s2args.append(*pm_ws);
    s2args.append(*pl_ws);
    s2args.append(out);
    s2args.append<uint32_t>(Q);
    s2args.append<uint32_t>(H_q);
    s2args.append<uint32_t>(k_splits);
    encoder.add_kernel_node_raw(
        fn_s2, dim3(Q, H_q, 1), dim3(256, 1, 1), {}, 0, s2args.args());
  }

 private:
  float sm_scale_;
  uint32_t kv_fmt_;
  bool use_sparse_;
  uint32_t max_seq_len_hint_;
};

// ============================================================================
// 4b. Paged Sparse Prefill MQA with LSE Statistics (out, out_m, out_l)
//     Used by KV-Partitioned Online-Softmax Flash-SSD Prefill.
// ============================================================================
class NemochonkDsaPagedMqaPrefillLseCuda final : public Primitive {
 public:
  NemochonkDsaPagedMqaPrefillLseCuda(
      Stream stream,
      float sm_scale,
      uint32_t kv_fmt,
      uint32_t max_seq_len_hint)
      : Primitive(stream),
        sm_scale_(sm_scale),
        kv_fmt_(kv_fmt),
        max_seq_len_hint_(max_seq_len_hint) {}

  DEFINE_NAME(NemochonkDsaPagedMqaPrefillLseCuda)

  bool is_equivalent(const Primitive& other) const override {
    const auto* rhs =
        dynamic_cast<const NemochonkDsaPagedMqaPrefillLseCuda*>(&other);
    return rhs && sm_scale_ == rhs->sm_scale_ && kv_fmt_ == rhs->kv_fmt_ &&
        max_seq_len_hint_ == rhs->max_seq_len_hint_;
  }

  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    const auto& q_shape = inputs[0].shape();
    Shape ml_shape{q_shape[0], q_shape[1]};
    return {q_shape, ml_shape, ml_shape};
  }

  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error(
        "NemochonkDsaPagedMqaPrefillLseCuda requires CUDA");
  }

  std::vector<array> vjp(
      const std::vector<array>&,
      const std::vector<array>&,
      const std::vector<int>&,
      const std::vector<array>&) override {
    throw std::runtime_error(
        "NemochonkDsaPagedMqaPrefillLseCuda is inference-only");
  }

  void eval_gpu(
      const std::vector<array>& inputs,
      std::vector<array>& outputs) override {
    auto& encoder = cu::get_command_encoder(stream());

    // inputs: [q, key_cache, value_cache, block_tables, q_seq_ids, q_positions,
    //          (k_scales, v_scales if kv_fmt_ != 0), topk_indices]
    const bool has_scales = (kv_fmt_ != 0u);
    size_t idx = 6u;
    const size_t ks_idx = has_scales ? idx++ : 0u;
    const size_t vs_idx = has_scales ? idx++ : 0u;
    const size_t tk_idx = idx;

    const array* ks_in_ptr = has_scales ? &inputs[ks_idx] : nullptr;
    const array* vs_in_ptr = has_scales ? &inputs[vs_idx] : nullptr;

    mlx_node::inkling2_cuda::record_kv_pool_read(
        encoder, inputs[1], inputs[2], ks_in_ptr, vs_in_ptr);

    const uint32_t H_q_in = static_cast<uint32_t>(inputs[0].shape(1));
    uint64_t q_row_stride = static_cast<uint64_t>(H_q_in) * 256ull;
    array q_b = prepare_row_strided<16>(
        inputs[0], static_cast<size_t>(H_q_in) * 256u, q_row_stride,
        stream(), encoder);
    array kc_b =
        cu::ensure_row_contiguous_aligned<16>(inputs[1], stream(), encoder);
    array vc_b =
        cu::ensure_row_contiguous_aligned<16>(inputs[2], stream(), encoder);
    array bt_b =
        cu::ensure_row_contiguous_aligned<4>(inputs[3], stream(), encoder);
    array sid_b =
        cu::ensure_row_contiguous_aligned<4>(inputs[4], stream(), encoder);
    array pos_b =
        cu::ensure_row_contiguous_aligned<4>(inputs[5], stream(), encoder);
    std::optional<array> ks_b;
    std::optional<array> vs_b;
    if (kv_fmt_ == 1u) {
      ks_b.emplace(
          cu::ensure_row_contiguous_aligned<4>(inputs[ks_idx], stream(), encoder));
      vs_b.emplace(
          cu::ensure_row_contiguous_aligned<4>(inputs[vs_idx], stream(), encoder));
    } else if (kv_fmt_ == 2u) {
      ks_b.emplace(
          cu::ensure_row_contiguous_aligned<2>(inputs[ks_idx], stream(), encoder));
      vs_b.emplace(
          cu::ensure_row_contiguous_aligned<2>(inputs[vs_idx], stream(), encoder));
    }
    array tk_b =
        cu::ensure_row_contiguous_aligned<4>(inputs[tk_idx], stream(), encoder);

    outputs[0].set_data(cu::malloc_async(outputs[0].nbytes(), encoder));
    outputs[1].set_data(cu::malloc_async(outputs[1].nbytes(), encoder));
    outputs[2].set_data(cu::malloc_async(outputs[2].nbytes(), encoder));

    const uint32_t Q = static_cast<uint32_t>(q_b.shape(0));
    const uint32_t H_q = static_cast<uint32_t>(q_b.shape(1));
    const uint32_t head_groups = (H_q + 1u) / 2u;
    const uint32_t num_pages = static_cast<uint32_t>(kc_b.shape(0));
    const uint32_t block_size = static_cast<uint32_t>(kc_b.shape(2));
    const uint32_t num_seqs = static_cast<uint32_t>(bt_b.shape(0));
    const uint32_t max_blocks = static_cast<uint32_t>(bt_b.shape(1));
    const uint32_t topk = static_cast<uint32_t>(tk_b.shape(1));

    const uint64_t cap_keys64 =
        static_cast<uint64_t>(max_blocks) * static_cast<uint64_t>(block_size);
    const uint32_t cap_keys =
        static_cast<uint32_t>(std::min<uint64_t>(cap_keys64, 1000000000ull));
    uint32_t raw_max_keys = cap_keys;
    if (max_seq_len_hint_ > 0u && max_seq_len_hint_ < raw_max_keys) {
      raw_max_keys = max_seq_len_hint_;
    }
    const uint32_t max_keys = (Q >= 25u && raw_max_keys > 32768u)
        ? std::min<uint32_t>(cap_keys, ((raw_max_keys + 16383u) / 16384u) * 16384u)
        : bucket_dsa_max_keys(raw_max_keys, cap_keys);

    const int sm_major = encoder.device().compute_capability_major();
    const uint32_t h_tiles = (H_q + 15u) / 16u;

    encoder.set_input_array(q_b);
    encoder.set_input_array(kc_b);
    encoder.set_input_array(vc_b);
    if (has_scales) {
      encoder.set_input_array(*ks_b);
      encoder.set_input_array(*vs_b);
    }
    encoder.set_input_array(bt_b);
    encoder.set_input_array(sid_b);
    encoder.set_input_array(pos_b);
    encoder.set_input_array(tk_b);
    encoder.set_output_array(outputs[0]);
    encoder.set_output_array(outputs[1]);
    encoder.set_output_array(outputs[2]);

    if (sm_major >= 8 && H_q >= 8u) {
      static constexpr const char* kTcEntries[3] = {
          "nc_dsa_paged_mqa_prefill_sparse_tc_cuda<0, true>",
          "nc_dsa_paged_mqa_prefill_sparse_tc_cuda<1, true>",
          "nc_dsa_paged_mqa_prefill_sparse_tc_cuda<2, true>",
      };
      auto fn = dsa_kernel(encoder.device(), kTcEntries[kv_fmt_]);
      ensure_smem_carveout(fn, 100);

      cu::KernelArgs args;
      args.append(q_b);
      args.append(kc_b);
      args.append(vc_b);
      if (has_scales) {
        args.append(*ks_b);
        args.append(*vs_b);
      } else {
        args.append<CUdeviceptr>(0);
        args.append<CUdeviceptr>(0);
      }
      args.append(bt_b);
      args.append(sid_b);
      args.append(pos_b);
      args.append(tk_b);
      args.append<CUdeviceptr>(0);
      args.append(outputs[0]);
      args.append(outputs[1]);
      args.append(outputs[2]);
      args.append<uint32_t>(Q);
      args.append<uint32_t>(H_q);
      args.append<uint32_t>(block_size);
      args.append<uint32_t>(num_pages);
      args.append<uint32_t>(max_blocks);
      args.append<uint32_t>(num_seqs);
      args.append<uint32_t>(topk);
      args.append<uint32_t>(1u);
      args.append<uint32_t>(max_keys);
      args.append<float>(sm_scale_);
      args.append<uint64_t>(q_row_stride);
      encoder.add_kernel_node_raw(
          fn, dim3(Q, h_tiles, 1), dim3(128, 1, 1), {}, 0, args.args());
    } else {
      static constexpr const char* kSplitkEntries[3] = {
          "nc_dsa_paged_mqa_splitk_cuda<0, true>",
          "nc_dsa_paged_mqa_splitk_cuda<1, true>",
          "nc_dsa_paged_mqa_splitk_cuda<2, true>",
      };
      auto fn = dsa_kernel(encoder.device(), kSplitkEntries[kv_fmt_]);
      ensure_smem_carveout(fn, 0);

      cu::KernelArgs args;
      args.append(q_b);
      args.append(kc_b);
      args.append(vc_b);
      if (has_scales) {
        args.append(*ks_b);
        args.append(*vs_b);
      } else {
        args.append<CUdeviceptr>(0);
        args.append<CUdeviceptr>(0);
      }
      args.append(bt_b);
      args.append(sid_b);
      args.append(pos_b);
      args.append(tk_b);
      args.append<CUdeviceptr>(0);
      args.append(outputs[0]);
      args.append(outputs[1]);
      args.append(outputs[2]);
      args.append<uint32_t>(Q);
      args.append<uint32_t>(H_q);
      args.append<uint32_t>(head_groups);
      args.append<uint32_t>(block_size);
      args.append<uint32_t>(num_pages);
      args.append<uint32_t>(max_blocks);
      args.append<uint32_t>(num_seqs);
      args.append<uint32_t>(topk);
      args.append<uint32_t>(1u);
      args.append<uint32_t>(max_keys);
      args.append<float>(sm_scale_);
      args.append<uint64_t>(q_row_stride);
      encoder.add_kernel_node_raw(
          fn, dim3(Q, head_groups, 1), dim3(256, 1, 1), {}, 0, args.args());
    }
  }

 private:
  float sm_scale_;
  uint32_t kv_fmt_;
  uint32_t max_seq_len_hint_;
};

struct DsaPtrArray8 {
  uint64_t p[8];
};
struct DsaU32Array8 {
  uint32_t v[8];
};
static_assert(sizeof(DsaPtrArray8) == 64 && alignof(DsaPtrArray8) == 8);
static_assert(sizeof(DsaU32Array8) == 32 && alignof(DsaU32Array8) == 4);

inline uint64_t dsa_dev_ptr_u64(const array& a) {
  return static_cast<uint64_t>(
      reinterpret_cast<uintptr_t>(mlx::core::gpu_ptr<void>(a)));
}

// ============================================================================
// 5b. Multi-Lane Flat Base + Overlay Indexer Top-K Primitive (MTP Draft)
// ============================================================================
class NemochonkDsaFlatOverlayIndexerTopkLanesCuda final
    : public UnaryPrimitive {
 public:
  NemochonkDsaFlatOverlayIndexerTopkLanesCuda(
      Stream stream,
      uint32_t B,
      uint32_t ov_len,
      uint32_t topk,
      bool is_fp8,
      std::vector<uint32_t> base_lens)
      : UnaryPrimitive(stream),
        B_(B),
        ov_len_(ov_len),
        topk_(topk),
        is_fp8_(is_fp8),
        base_lens_(std::move(base_lens)) {}

  DEFINE_NAME(NemochonkDsaFlatOverlayIndexerTopkLanesCuda)

  bool is_equivalent(const Primitive& other) const override {
    const auto* rhs =
        dynamic_cast<const NemochonkDsaFlatOverlayIndexerTopkLanesCuda*>(&other);
    return rhs && B_ == rhs->B_ && ov_len_ == rhs->ov_len_ &&
        topk_ == rhs->topk_ && is_fp8_ == rhs->is_fp8_ &&
        base_lens_ == rhs->base_lens_;
  }

  std::vector<Shape> output_shapes(const std::vector<array>&) override {
    return {Shape{static_cast<int>(B_), static_cast<int>(topk_)}};
  }

  void eval_cpu(const std::vector<array>&, array&) override {
    throw std::runtime_error(
        "NemochonkDsaFlatOverlayIndexerTopkLanesCuda requires CUDA");
  }

  void eval_gpu(const std::vector<array>& inputs, array& out) override {
    auto& encoder = cu::get_command_encoder(stream());

    // inputs layout:
    //   [0]: q_idx [B, H_idx, 128] BF16
    //   [1]: weights [B, H_idx] BF16/F32
    //   [..]: k_base[li] for each li with base_lens_[li] > 0
    //   [..]: ks_base[li] for each li with base_lens_[li] > 0 (only if is_fp8_)
    //   [..]: ov_k_steps[0..ov_len_]
    //   [..]: ov_ks_steps[0..ov_len_] (only if is_fp8_)
    const bool w_f32 = (inputs[1].dtype() == float32);
    array q_b = cu::ensure_row_contiguous_aligned<16>(inputs[0], stream(), encoder);
    array w_b = w_f32
        ? cu::ensure_row_contiguous_aligned<4>(inputs[1], stream(), encoder)
        : cu::ensure_row_contiguous_aligned<2>(inputs[1], stream(), encoder);

    size_t idx = 2u;
    std::vector<std::optional<array>> kb_ins(B_);
    std::vector<std::optional<array>> ksb_ins(B_);
    for (uint32_t i = 0u; i < B_; ++i) {
      if (base_lens_[i] > 0u) {
        kb_ins[i].emplace(
            cu::ensure_row_contiguous_aligned<16>(inputs[idx++], stream(), encoder));
      }
    }
    if (is_fp8_) {
      for (uint32_t i = 0u; i < B_; ++i) {
        if (base_lens_[i] > 0u) {
          ksb_ins[i].emplace(
              cu::ensure_row_contiguous_aligned<1>(inputs[idx++], stream(), encoder));
        }
      }
    }
    std::vector<array> ovk_ins;
    std::vector<array> ovks_ins;
    ovk_ins.reserve(ov_len_);
    for (uint32_t s = 0u; s < ov_len_; ++s) {
      ovk_ins.push_back(
          cu::ensure_row_contiguous_aligned<16>(inputs[idx++], stream(), encoder));
    }
    if (is_fp8_) {
      ovks_ins.reserve(ov_len_);
      for (uint32_t s = 0u; s < ov_len_; ++s) {
        ovks_ins.push_back(
            cu::ensure_row_contiguous_aligned<1>(inputs[idx++], stream(), encoder));
      }
    }

    out.set_data(cu::malloc_async(out.nbytes(), encoder));

    const uint32_t H_idx = static_cast<uint32_t>(q_b.shape(1));
    const float idx_scale =
        1.0f / std::sqrt(static_cast<float>(128u * H_idx));
    const uint32_t fp8_round_q = is_fp8_ ? 1u : 0u;

    uint32_t max_sparse_keys = 0u;
    for (uint32_t i = 0u; i < B_; ++i) {
      const uint32_t tot = base_lens_[i] + ov_len_;
      if (tot > topk_) {
        max_sparse_keys = std::max(max_sparse_keys, tot);
      }
    }

    const int cuda_dev = encoder.device().cuda_device();
    const int sm_count = device_sm_count(cuda_dev);
    const uint32_t sm_u = static_cast<uint32_t>(std::max(1, sm_count));
    constexpr uint32_t kNcPass1RegCacheElemsHost = 20u;

    struct Stage2Plan {
      bool active = false;
      uint32_t num_parts = 1u;
      uint32_t tg_part = 256u;
      uint32_t tg_merge = 256u;
    };
    auto plan_2stage = [&](uint32_t n_lanes,
                           uint32_t chunk_max_keys) -> Stage2Plan {
      Stage2Plan pl;
      if (chunk_max_keys == 0u || topk_ == 0u || topk_ > 8192u ||
          chunk_max_keys <= std::max<uint32_t>(16384u, 2u * topk_)) {
        return pl;
      }
      const uint32_t max_p_filter = chunk_max_keys / (2u * topk_);
      const uint32_t max_p_cache = std::max<uint32_t>(
          2u, (kNcPass1RegCacheElemsHost * 1024u) / topk_);
      const uint32_t max_p = std::min<uint32_t>(
          32u,
          std::min<uint32_t>(
              65536u / topk_, std::min(max_p_filter, max_p_cache)));
      const uint32_t cache_p = (chunk_max_keys + 16383u) / 16384u;
      uint32_t want_p = std::max<uint32_t>(2u, cache_p);
      if (n_lanes < sm_u) {
        const uint32_t occ_p = (sm_u + n_lanes - 1u) / n_lanes;
        want_p = std::max(want_p, occ_p);
      }
      const uint32_t num_parts = std::min(max_p, want_p);
      constexpr uint64_t kMaxCandElems = 4ull << 20; // 32 MiB cap across ids+scores
      if (num_parts < 2u ||
          static_cast<uint64_t>(n_lanes) * static_cast<uint64_t>(num_parts) *
                  static_cast<uint64_t>(topk_) >
              kMaxCandElems) {
        return pl;
      }
      const uint32_t max_chunk = (chunk_max_keys + num_parts - 1u) / num_parts;
      const uint32_t total_cands = num_parts * topk_;
      pl.active = true;
      pl.num_parts = num_parts;
      pl.tg_part =
          (max_chunk <= 4096u) ? 256u : ((max_chunk <= 8192u) ? 512u : 1024u);
      pl.tg_merge =
          (total_cands <= 4096u) ? 256u : ((total_cands <= 8192u) ? 512u : 1024u);
      return pl;
    };

    size_t max_cand_elems = 0u;
    if (max_sparse_keys > 0u) {
      for (uint32_t b0 = 0u; b0 < B_; b0 += 8u) {
        const uint32_t L = std::min<uint32_t>(8u, B_ - b0);
        uint32_t chunk_max_sparse = 0u;
        for (uint32_t li = 0u; li < L; ++li) {
          const uint32_t tot = base_lens_[b0 + li] + ov_len_;
          if (tot > topk_) {
            chunk_max_sparse = std::max(chunk_max_sparse, tot);
          }
        }
        const auto pl = plan_2stage(L, chunk_max_sparse);
        if (pl.active) {
          max_cand_elems = std::max<size_t>(
              max_cand_elems,
              static_cast<size_t>(L) * static_cast<size_t>(pl.num_parts) *
                  static_cast<size_t>(topk_));
        }
      }
    }

    const uint32_t score_stride = (max_sparse_keys > 0u)
        ? std::max<uint32_t>(32u, round_up_32(max_sparse_keys))
        : 0u;
    std::optional<array> scores_ws;
    std::optional<array> cand_ids_ws;
    std::optional<array> cand_scores_ws;
    if (max_sparse_keys > 0u) {
      const size_t need_scores =
          static_cast<size_t>(B_) * static_cast<size_t>(score_stride);
      auto& ws = get_dsa_workspace(cuda_dev, stream().index);
      uint64_t my_gen = 0;
      size_t alloc_bytes = 0;
      {
        std::lock_guard<std::mutex> lk(ws.mu);
        my_gen = ++ws.use_gen;
        ws.ensure_locked(need_scores, max_cand_elems, 0u, 0u, encoder);
        scores_ws.emplace(*ws.scores);
        if (max_cand_elems > 0u) {
          cand_ids_ws.emplace(*ws.cand_ids);
          cand_scores_ws.emplace(*ws.cand_scores);
        }
        alloc_bytes = ws.allocated_bytes_locked();
      }
      encoder.add_temporary(*scores_ws);
      if (cand_ids_ws) {
        encoder.add_temporary(*cand_ids_ws);
        encoder.add_temporary(*cand_scores_ws);
      }
      schedule_dsa_idle_release(ws, my_gen, alloc_bytes, encoder);

      static constexpr const char* kScoreEntries[2][2] = {
          {"nc_dsa_flat_overlay_indexer_score_lanes_cuda<false, false>",
           "nc_dsa_flat_overlay_indexer_score_lanes_cuda<false, true>"},
          {"nc_dsa_flat_overlay_indexer_score_lanes_cuda<true, false>",
           "nc_dsa_flat_overlay_indexer_score_lanes_cuda<true, true>"},
      };
      auto fn_score = dsa_kernel(
          encoder.device(), kScoreEntries[w_f32 ? 1 : 0][is_fp8_ ? 1 : 0]);
      ensure_smem_carveout(fn_score, 0);

      DsaPtrArray8 ov_k_ptrs{};
      DsaPtrArray8 ov_ks_ptrs{};
      for (uint32_t s = 0u; s < ov_len_; ++s) {
        ov_k_ptrs.p[s] = dsa_dev_ptr_u64(ovk_ins[s]);
        if (is_fp8_) {
          ov_ks_ptrs.p[s] = dsa_dev_ptr_u64(ovks_ins[s]);
        }
      }

      for (uint32_t b0 = 0u; b0 < B_; b0 += 8u) {
        const uint32_t L = std::min<uint32_t>(8u, B_ - b0);
        uint32_t chunk_max_sparse = 0u;
        DsaPtrArray8 k_base_ptrs{};
        DsaPtrArray8 ks_base_ptrs{};
        DsaU32Array8 base_lens_chunk{};

        for (uint32_t li = 0u; li < L; ++li) {
          const uint32_t lane = b0 + li;
          const uint32_t bl = base_lens_[lane];
          base_lens_chunk.v[li] = bl;
          if (bl + ov_len_ > topk_) {
            chunk_max_sparse = std::max(chunk_max_sparse, bl + ov_len_);
          }
          if (bl > 0u) {
            k_base_ptrs.p[li] = dsa_dev_ptr_u64(*kb_ins[lane]);
            if (is_fp8_) {
              ks_base_ptrs.p[li] = dsa_dev_ptr_u64(*ksb_ins[lane]);
            }
          }
        }
        if (chunk_max_sparse == 0u) {
          continue;
        }

        encoder.set_input_array(q_b);
        encoder.set_input_array(w_b);
        for (uint32_t li = 0u; li < L; ++li) {
          const uint32_t lane = b0 + li;
          if (base_lens_[lane] > 0u) {
            encoder.set_input_array(*kb_ins[lane]);
            if (is_fp8_) {
              encoder.set_input_array(*ksb_ins[lane]);
            }
          }
        }
        for (uint32_t s = 0u; s < ov_len_; ++s) {
          encoder.set_input_array(ovk_ins[s]);
          if (is_fp8_) {
            encoder.set_input_array(ovks_ins[s]);
          }
        }
        encoder.set_output_array(*scores_ws);

        cu::KernelArgs args;
        args.append(q_b);
        args.append(w_b);
        args.append_ptr(&k_base_ptrs);
        args.append_ptr(&ks_base_ptrs);
        args.append_ptr(&ov_k_ptrs);
        args.append_ptr(&ov_ks_ptrs);
        args.append_ptr(&base_lens_chunk);
        args.append(*scores_ws);
        args.append<uint32_t>(L);
        args.append<uint32_t>(b0);
        args.append<uint32_t>(ov_len_);
        args.append<uint32_t>(H_idx);
        args.append<uint32_t>(topk_);
        args.append<uint32_t>(score_stride);
        args.append<float>(idx_scale);
        args.append<uint32_t>(fp8_round_q);
        const uint32_t grid_x = (chunk_max_sparse + 31u) / 32u;
        encoder.add_kernel_node_raw(
            fn_score, dim3(grid_x, L, 1), dim3(256, 1, 1), {}, 0, args.args());
      }
    }

    auto fn_select = dsa_kernel(
        encoder.device(), "nc_dsa_indexer_select_radix11_lanes_cuda");
    ensure_smem_carveout(fn_select, 100);
    CUfunction fn_part = nullptr;
    CUfunction fn_merge = nullptr;
    if (max_cand_elems > 0u) {
      fn_part = dsa_kernel(
          encoder.device(), "nc_dsa_indexer_select_radix11_part_lanes_cuda");
      fn_merge = dsa_kernel(
          encoder.device(), "nc_dsa_indexer_select_radix11_merge_lanes_cuda");
      ensure_smem_carveout(fn_part, 100);
      ensure_smem_carveout(fn_merge, 100);
    }

    for (uint32_t b0 = 0u; b0 < B_; b0 += 8u) {
      const uint32_t L = std::min<uint32_t>(8u, B_ - b0);
      uint32_t chunk_max_sparse = 0u;
      DsaU32Array8 total_lens_chunk{};
      for (uint32_t li = 0u; li < L; ++li) {
        const uint32_t tot = base_lens_[b0 + li] + ov_len_;
        total_lens_chunk.v[li] = tot;
        if (tot > topk_) {
          chunk_max_sparse = std::max(chunk_max_sparse, tot);
        }
      }

      const auto pl = plan_2stage(L, chunk_max_sparse);
      if (pl.active) {
        encoder.set_input_array(*scores_ws);
        encoder.set_output_array(*cand_ids_ws);
        encoder.set_output_array(*cand_scores_ws);

        cu::KernelArgs pargs;
        pargs.append(*scores_ws);
        pargs.append(*cand_ids_ws);
        pargs.append(*cand_scores_ws);
        pargs.append_ptr(&total_lens_chunk);
        pargs.append<uint32_t>(L);
        pargs.append<uint32_t>(b0);
        pargs.append<uint32_t>(topk_);
        pargs.append<uint32_t>(chunk_max_sparse);
        pargs.append<uint32_t>(score_stride);
        pargs.append<uint32_t>(pl.num_parts);
        encoder.add_kernel_node_raw(
            fn_part, dim3(L, pl.num_parts, 1), dim3(pl.tg_part, 1, 1), {}, 0,
            pargs.args());

        encoder.set_input_array(*cand_ids_ws);
        encoder.set_input_array(*cand_scores_ws);
        encoder.set_output_array(out);
        // WAR barriers on all reusable workspace buffers consumed in this chunk.
        encoder.set_output_array(*scores_ws);
        encoder.set_output_array(*cand_ids_ws);
        encoder.set_output_array(*cand_scores_ws);

        cu::KernelArgs margs;
        margs.append(*cand_ids_ws);
        margs.append(*cand_scores_ws);
        margs.append(out);
        margs.append_ptr(&total_lens_chunk);
        margs.append<uint32_t>(L);
        margs.append<uint32_t>(b0);
        margs.append<uint32_t>(topk_);
        margs.append<uint32_t>(pl.num_parts);
        encoder.add_kernel_node_raw(
            fn_merge, dim3(L, 1, 1), dim3(pl.tg_merge, 1, 1), {}, 0,
            margs.args());
      } else {
        const uint32_t tg_select = (chunk_max_sparse <= 4096u)
            ? 256u
            : ((chunk_max_sparse <= 8192u) ? 512u : 1024u);
        if (scores_ws) {
          encoder.set_input_array(*scores_ws);
          // WAR barrier on reusable workspace buffer before any subsequent op writes it.
          encoder.set_output_array(*scores_ws);
        }
        if (cand_ids_ws) {
          encoder.set_output_array(*cand_ids_ws);
          encoder.set_output_array(*cand_scores_ws);
        }
        encoder.set_output_array(out);

        cu::KernelArgs args;
        if (scores_ws) {
          args.append(*scores_ws);
        } else {
          args.append<CUdeviceptr>(0);
        }
        args.append(out);
        args.append_ptr(&total_lens_chunk);
        args.append<uint32_t>(L);
        args.append<uint32_t>(b0);
        args.append<uint32_t>(topk_);
        args.append<uint32_t>(score_stride);
        encoder.add_kernel_node_raw(
            fn_select, dim3(L, 1, 1), dim3(tg_select, 1, 1), {}, 0, args.args());
      }
    }
  }

 private:
  uint32_t B_;
  uint32_t ov_len_;
  uint32_t topk_;
  bool is_fp8_;
  std::vector<uint32_t> base_lens_;
};

// ============================================================================
// 5c. Multi-Lane Flat Base + Overlay Split-K MQA Primitive (MTP Draft)
// ============================================================================
class NemochonkDsaFlatOverlayMqaLanesCuda final : public UnaryPrimitive {
 public:
  NemochonkDsaFlatOverlayMqaLanesCuda(
      Stream stream,
      uint32_t B,
      uint32_t ov_len,
      uint32_t topk,
      float sm_scale,
      bool has_topk,
      std::vector<uint32_t> base_lens)
      : UnaryPrimitive(stream),
        B_(B),
        ov_len_(ov_len),
        topk_(topk),
        sm_scale_(sm_scale),
        has_topk_(has_topk),
        base_lens_(std::move(base_lens)) {}

  DEFINE_NAME(NemochonkDsaFlatOverlayMqaLanesCuda)

  bool is_equivalent(const Primitive& other) const override {
    const auto* rhs =
        dynamic_cast<const NemochonkDsaFlatOverlayMqaLanesCuda*>(&other);
    return rhs && B_ == rhs->B_ && ov_len_ == rhs->ov_len_ &&
        topk_ == rhs->topk_ && sm_scale_ == rhs->sm_scale_ &&
        has_topk_ == rhs->has_topk_ && base_lens_ == rhs->base_lens_;
  }

  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    return {inputs[0].shape()};
  }

  void eval_cpu(const std::vector<array>&, array&) override {
    throw std::runtime_error(
        "NemochonkDsaFlatOverlayMqaLanesCuda requires CUDA");
  }

  void eval_gpu(const std::vector<array>& inputs, array& out) override {
    auto& encoder = cu::get_command_encoder(stream());

    // inputs layout:
    //   [0]: q [B, H_q, 256] BF16
    //   [..]: (k_base[li], v_base[li]) for each li with base_lens_[li] > 0
    //   [..]: (ov_k_steps[s], ov_v_steps[s]) for s = 0..ov_len_-1
    //   [last]: topk_indices [B, topk] Int32 (if has_topk_)
    const uint32_t H_q_in = static_cast<uint32_t>(inputs[0].shape(1));
    uint64_t q_row_stride = static_cast<uint64_t>(H_q_in) * 256ull;
    array q_b = prepare_row_strided<16>(
        inputs[0], static_cast<size_t>(H_q_in) * 256u, q_row_stride,
        stream(), encoder);

    size_t idx = 1u;
    std::vector<std::optional<array>> kb_ins(B_);
    std::vector<std::optional<array>> vb_ins(B_);
    for (uint32_t i = 0u; i < B_; ++i) {
      if (base_lens_[i] > 0u) {
        kb_ins[i].emplace(
            cu::ensure_row_contiguous_aligned<16>(inputs[idx++], stream(), encoder));
        vb_ins[i].emplace(
            cu::ensure_row_contiguous_aligned<16>(inputs[idx++], stream(), encoder));
      }
    }
    std::vector<array> ovk_ins;
    std::vector<array> ovv_ins;
    ovk_ins.reserve(ov_len_);
    ovv_ins.reserve(ov_len_);
    for (uint32_t s = 0u; s < ov_len_; ++s) {
      ovk_ins.push_back(
          cu::ensure_row_contiguous_aligned<16>(inputs[idx++], stream(), encoder));
      ovv_ins.push_back(
          cu::ensure_row_contiguous_aligned<16>(inputs[idx++], stream(), encoder));
    }
    std::optional<array> tk_b;
    if (has_topk_) {
      tk_b.emplace(
          cu::ensure_row_contiguous_aligned<4>(inputs[idx++], stream(), encoder));
    }

    out.set_data(cu::malloc_async(out.nbytes(), encoder));

    const uint32_t H_q = static_cast<uint32_t>(q_b.shape(1));
    const uint32_t head_groups = (H_q + 1u) / 2u;

    uint32_t max_work_keys = 0u;
    bool any_sparse_lane = false;
    for (uint32_t i = 0u; i < B_; ++i) {
      const uint32_t tot = base_lens_[i] + ov_len_;
      if (has_topk_ && tot > topk_) {
        any_sparse_lane = true;
        max_work_keys = std::max(max_work_keys, topk_);
      } else {
        max_work_keys = std::max(max_work_keys, tot);
      }
    }
    const bool use_sparse_kernel = has_topk_ && any_sparse_lane;

    const int cuda_dev = encoder.device().cuda_device();
    const int sm_count = device_sm_count(cuda_dev);
    const uint32_t k_splits =
        choose_mqa_k_splits(B_, head_groups, max_work_keys, sm_count);

    auto fn_s1 = dsa_kernel(
        encoder.device(),
        use_sparse_kernel
            ? "nc_dsa_flat_overlay_mqa_lanes_splitk_cuda<true>"
            : "nc_dsa_flat_overlay_mqa_lanes_splitk_cuda<false>");
    ensure_smem_carveout(fn_s1, 0);

    DsaPtrArray8 ov_k_ptrs{};
    DsaPtrArray8 ov_v_ptrs{};
    for (uint32_t s = 0u; s < ov_len_; ++s) {
      ov_k_ptrs.p[s] = dsa_dev_ptr_u64(ovk_ins[s]);
      ov_v_ptrs.p[s] = dsa_dev_ptr_u64(ovv_ins[s]);
    }

    std::optional<array> po_ws;
    std::optional<array> pm_ws;
    std::optional<array> pl_ws;
    if (k_splits > 1u) {
      const size_t need_part = static_cast<size_t>(B_) *
          static_cast<size_t>(H_q) * static_cast<size_t>(k_splits);
      auto& ws = get_dsa_workspace(cuda_dev, stream().index);
      uint64_t my_gen = 0;
      size_t alloc_bytes = 0;
      {
        std::lock_guard<std::mutex> lk(ws.mu);
        my_gen = ++ws.use_gen;
        ws.ensure_locked(0u, 0u, 0u, need_part, encoder);
        po_ws.emplace(*ws.partial_o);
        pm_ws.emplace(*ws.partial_m);
        pl_ws.emplace(*ws.partial_l);
        alloc_bytes = ws.allocated_bytes_locked();
      }
      encoder.add_temporary(*po_ws);
      encoder.add_temporary(*pm_ws);
      encoder.add_temporary(*pl_ws);
      schedule_dsa_idle_release(ws, my_gen, alloc_bytes, encoder);
    }

    for (uint32_t b0 = 0u; b0 < B_; b0 += 8u) {
      const uint32_t L = std::min<uint32_t>(8u, B_ - b0);
      DsaPtrArray8 k_base_ptrs{};
      DsaPtrArray8 v_base_ptrs{};
      DsaU32Array8 base_lens_chunk{};

      encoder.set_input_array(q_b);
      for (uint32_t li = 0u; li < L; ++li) {
        const uint32_t lane = b0 + li;
        const uint32_t bl = base_lens_[lane];
        base_lens_chunk.v[li] = bl;
        if (bl > 0u) {
          encoder.set_input_array(*kb_ins[lane]);
          encoder.set_input_array(*vb_ins[lane]);
          k_base_ptrs.p[li] = dsa_dev_ptr_u64(*kb_ins[lane]);
          v_base_ptrs.p[li] = dsa_dev_ptr_u64(*vb_ins[lane]);
        }
      }
      for (uint32_t s = 0u; s < ov_len_; ++s) {
        encoder.set_input_array(ovk_ins[s]);
        encoder.set_input_array(ovv_ins[s]);
      }
      if (use_sparse_kernel) {
        encoder.set_input_array(*tk_b);
      }
      if (k_splits == 1u) {
        encoder.set_output_array(out);
      } else {
        encoder.set_output_array(*po_ws);
        encoder.set_output_array(*pm_ws);
        encoder.set_output_array(*pl_ws);
      }

      cu::KernelArgs args;
      args.append(q_b);
      args.append_ptr(&k_base_ptrs);
      args.append_ptr(&v_base_ptrs);
      args.append_ptr(&ov_k_ptrs);
      args.append_ptr(&ov_v_ptrs);
      if (use_sparse_kernel) {
        args.append(*tk_b);
      } else {
        args.append<CUdeviceptr>(0);
      }
      args.append_ptr(&base_lens_chunk);
      if (k_splits == 1u) {
        args.append(out);
        args.append<CUdeviceptr>(0);
        args.append<CUdeviceptr>(0);
        args.append<CUdeviceptr>(0);
      } else {
        args.append<CUdeviceptr>(0);
        args.append(*po_ws);
        args.append(*pm_ws);
        args.append(*pl_ws);
      }
      args.append<uint32_t>(L);
      args.append<uint32_t>(b0);
      args.append<uint32_t>(H_q);
      args.append<uint32_t>(head_groups);
      args.append<uint32_t>(ov_len_);
      args.append<uint32_t>(topk_);
      args.append<uint32_t>(k_splits);
      args.append<float>(sm_scale_);
      args.append<uint64_t>(q_row_stride);
      encoder.add_kernel_node_raw(
          fn_s1, dim3(L, head_groups, k_splits), dim3(256, 1, 1), {}, 0,
          args.args());
    }

    if (k_splits > 1u) {
      auto fn_red = dsa_kernel(encoder.device(), "nc_dsa_mqa_reduce_cuda");
      ensure_smem_carveout(fn_red, 0);
      encoder.set_input_array(*po_ws);
      encoder.set_input_array(*pm_ws);
      encoder.set_input_array(*pl_ws);
      encoder.set_output_array(out);
      // WAR barriers on reusable split-K workspace buffers.
      encoder.set_output_array(*po_ws);
      encoder.set_output_array(*pm_ws);
      encoder.set_output_array(*pl_ws);

      cu::KernelArgs rargs;
      rargs.append(*po_ws);
      rargs.append(*pm_ws);
      rargs.append(*pl_ws);
      rargs.append(out);
      rargs.append<uint32_t>(B_);
      rargs.append<uint32_t>(H_q);
      rargs.append<uint32_t>(k_splits);
      encoder.add_kernel_node_raw(
          fn_red, dim3(B_, H_q, 1), dim3(256, 1, 1), {}, 0, rargs.args());
    }
  }

 private:
  uint32_t B_;
  uint32_t ov_len_;
  uint32_t topk_;
  float sm_scale_;
  bool has_topk_;
  std::vector<uint32_t> base_lens_;
};

// ============================================================================
// 5. Flat Base + Overlay Split-K MQA Primitive (MTP Drafting, Dense & Sparse)
// ============================================================================
class NemochonkDsaFlatOverlayMqaCuda final : public UnaryPrimitive {
 public:
  NemochonkDsaFlatOverlayMqaCuda(
      Stream stream,
      uint32_t start_pos,
      float sm_scale,
      bool has_ov,
      bool use_sparse)
      : UnaryPrimitive(stream),
        start_pos_(start_pos),
        sm_scale_(sm_scale),
        has_ov_(has_ov),
        use_sparse_(use_sparse) {}

  DEFINE_NAME(NemochonkDsaFlatOverlayMqaCuda)

  bool is_equivalent(const Primitive& other) const override {
    const auto* rhs =
        dynamic_cast<const NemochonkDsaFlatOverlayMqaCuda*>(&other);
    return rhs && start_pos_ == rhs->start_pos_ &&
        sm_scale_ == rhs->sm_scale_ && has_ov_ == rhs->has_ov_ &&
        use_sparse_ == rhs->use_sparse_;
  }

  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    return {inputs[0].shape()};
  }

  void eval_cpu(const std::vector<array>&, array&) override {
    throw std::runtime_error("NemochonkDsaFlatOverlayMqaCuda requires CUDA");
  }

  void eval_gpu(const std::vector<array>& inputs, array& out) override {
    auto& encoder = cu::get_command_encoder(stream());

    // inputs: [q, k_base, v_base, (k_ov, v_ov if has_ov_), (topk if use_sparse_)]
    size_t idx = 3u;
    const size_t kov_idx = has_ov_ ? idx++ : 0u;
    const size_t vov_idx = has_ov_ ? idx++ : 0u;
    const size_t tk_idx = use_sparse_ ? idx++ : 0u;

    const uint32_t H_q_in = static_cast<uint32_t>(inputs[0].shape(1));
    uint64_t q_row_stride = static_cast<uint64_t>(H_q_in) * 256ull;
    array q_b = prepare_row_strided<16>(
        inputs[0], static_cast<size_t>(H_q_in) * 256u, q_row_stride,
        stream(), encoder);
    array kb_b = cu::ensure_row_contiguous_aligned<16>(inputs[1], stream(), encoder);
    array vb_b = cu::ensure_row_contiguous_aligned<16>(inputs[2], stream(), encoder);
    std::optional<array> kov_b;
    std::optional<array> vov_b;
    std::optional<array> tk_b;
    if (has_ov_) {
      kov_b.emplace(
          cu::ensure_row_contiguous_aligned<16>(inputs[kov_idx], stream(), encoder));
      vov_b.emplace(
          cu::ensure_row_contiguous_aligned<16>(inputs[vov_idx], stream(), encoder));
    }
    if (use_sparse_) {
      tk_b.emplace(
          cu::ensure_row_contiguous_aligned<4>(inputs[tk_idx], stream(), encoder));
    }

    out.set_data(cu::malloc_async(out.nbytes(), encoder));

    const uint32_t Q = static_cast<uint32_t>(q_b.shape(0));
    const uint32_t H_q = static_cast<uint32_t>(q_b.shape(1));
    const uint32_t head_groups = (H_q + 1u) / 2u;
    const uint32_t base_len = static_cast<uint32_t>(kb_b.shape(0));
    const uint32_t ov_len =
        has_ov_ ? static_cast<uint32_t>(kov_b->shape(0)) : 0u;
    const uint32_t topk =
        use_sparse_ ? static_cast<uint32_t>(tk_b->shape(1)) : 0u;
    const uint32_t total_len = base_len + ov_len;
    const uint32_t raw_work_keys =
        use_sparse_ ? topk : std::min(total_len, start_pos_ + Q);
    const uint32_t work_keys = use_sparse_
        ? topk
        : bucket_dsa_max_keys(raw_work_keys, total_len);

    const int cuda_dev = encoder.device().cuda_device();
    const int sm_count = device_sm_count(cuda_dev);
    const uint32_t k_splits =
        choose_mqa_k_splits(Q, head_groups, work_keys, sm_count);

    auto fn_s1 = dsa_kernel(
        encoder.device(),
        use_sparse_ ? "nc_dsa_flat_overlay_mqa_splitk_cuda<true>"
                    : "nc_dsa_flat_overlay_mqa_splitk_cuda<false>");
    ensure_smem_carveout(fn_s1, 0);

    if (k_splits == 1u) {
      encoder.set_input_array(q_b);
      encoder.set_input_array(kb_b);
      encoder.set_input_array(vb_b);
      if (has_ov_) {
        encoder.set_input_array(*kov_b);
        encoder.set_input_array(*vov_b);
      }
      if (use_sparse_) encoder.set_input_array(*tk_b);
      encoder.set_output_array(out);

      cu::KernelArgs args;
      args.append(q_b);
      args.append(kb_b);
      args.append(vb_b);
      if (has_ov_) {
        args.append(*kov_b);
        args.append(*vov_b);
      } else {
        args.append<CUdeviceptr>(0);
        args.append<CUdeviceptr>(0);
      }
      if (use_sparse_) {
        args.append(*tk_b);
      } else {
        args.append<CUdeviceptr>(0);
      }
      args.append(out);
      args.append<CUdeviceptr>(0);
      args.append<CUdeviceptr>(0);
      args.append<CUdeviceptr>(0);
      args.append<uint32_t>(Q);
      args.append<uint32_t>(H_q);
      args.append<uint32_t>(head_groups);
      args.append<uint32_t>(base_len);
      args.append<uint32_t>(ov_len);
      args.append<uint32_t>(topk);
      args.append<uint32_t>(1u);
      args.append<uint32_t>(start_pos_);
      args.append<float>(sm_scale_);
      args.append<uint64_t>(q_row_stride);
      encoder.add_kernel_node_raw(
          fn_s1, dim3(Q, head_groups, 1), dim3(256, 1, 1), {}, 0, args.args());
      return;
    }

    const size_t need_part = static_cast<size_t>(Q) * static_cast<size_t>(H_q) *
        static_cast<size_t>(k_splits);
    auto& ws = get_dsa_workspace(cuda_dev, stream().index);
    uint64_t my_gen = 0;
    size_t alloc_bytes = 0;
    std::optional<array> po_ws;
    std::optional<array> pm_ws;
    std::optional<array> pl_ws;
    {
      std::lock_guard<std::mutex> lk(ws.mu);
      my_gen = ++ws.use_gen;
      ws.ensure_locked(0u, 0u, 0u, need_part, encoder);
      po_ws.emplace(*ws.partial_o);
      pm_ws.emplace(*ws.partial_m);
      pl_ws.emplace(*ws.partial_l);
      alloc_bytes = ws.allocated_bytes_locked();
    }
    encoder.add_temporary(*po_ws);
    encoder.add_temporary(*pm_ws);
    encoder.add_temporary(*pl_ws);
    schedule_dsa_idle_release(ws, my_gen, alloc_bytes, encoder);

    encoder.set_input_array(q_b);
    encoder.set_input_array(kb_b);
    encoder.set_input_array(vb_b);
    if (has_ov_) {
      encoder.set_input_array(*kov_b);
      encoder.set_input_array(*vov_b);
    }
    if (use_sparse_) encoder.set_input_array(*tk_b);
    encoder.set_output_array(*po_ws);
    encoder.set_output_array(*pm_ws);
    encoder.set_output_array(*pl_ws);

    cu::KernelArgs s1args;
    s1args.append(q_b);
    s1args.append(kb_b);
    s1args.append(vb_b);
    if (has_ov_) {
      s1args.append(*kov_b);
      s1args.append(*vov_b);
    } else {
      s1args.append<CUdeviceptr>(0);
      s1args.append<CUdeviceptr>(0);
    }
    if (use_sparse_) {
      s1args.append(*tk_b);
    } else {
      s1args.append<CUdeviceptr>(0);
    }
    s1args.append<CUdeviceptr>(0);
    s1args.append(*po_ws);
    s1args.append(*pm_ws);
    s1args.append(*pl_ws);
    s1args.append<uint32_t>(Q);
    s1args.append<uint32_t>(H_q);
    s1args.append<uint32_t>(head_groups);
    s1args.append<uint32_t>(base_len);
    s1args.append<uint32_t>(ov_len);
    s1args.append<uint32_t>(topk);
    s1args.append<uint32_t>(k_splits);
    s1args.append<uint32_t>(start_pos_);
    s1args.append<float>(sm_scale_);
    s1args.append<uint64_t>(q_row_stride);
    encoder.add_kernel_node_raw(
        fn_s1, dim3(Q, head_groups, k_splits), dim3(256, 1, 1), {}, 0,
        s1args.args());

    auto fn_s2 = dsa_kernel(encoder.device(), "nc_dsa_mqa_reduce_cuda");
    ensure_smem_carveout(fn_s2, 0);
    encoder.set_input_array(*po_ws);
    encoder.set_input_array(*pm_ws);
    encoder.set_input_array(*pl_ws);
    encoder.set_output_array(out);
    // WAR barriers on reusable split-K workspace buffers.
    encoder.set_output_array(*po_ws);
    encoder.set_output_array(*pm_ws);
    encoder.set_output_array(*pl_ws);
    cu::KernelArgs s2args;
    s2args.append(*po_ws);
    s2args.append(*pm_ws);
    s2args.append(*pl_ws);
    s2args.append(out);
    s2args.append<uint32_t>(Q);
    s2args.append<uint32_t>(H_q);
    s2args.append<uint32_t>(k_splits);
    encoder.add_kernel_node_raw(
        fn_s2, dim3(Q, H_q, 1), dim3(256, 1, 1), {}, 0, s2args.args());
  }

 private:
  uint32_t start_pos_;
  float sm_scale_;
  bool has_ov_;
  bool use_sparse_;
};

}  // namespace

// ============================================================================
// Public C++ Entry Points (`namespace mlx_node::nemochonk_cuda`)
// ============================================================================

void precompile_dsa_module(mlx::core::cu::Device& device) {
  (void)dsa_kernel(device, "nc_dsa_fp8_roundtrip_128_cuda");
}

bool dsa_kv_index_store(
    mlx_array* k,
    mlx_array* v,
    mlx_array* k_idx,
    mlx_array* slot_mapping,
    mlx_array* key_cache,
    mlx_array* value_cache,
    mlx_array* k_scales,
    mlx_array* v_scales,
    mlx_array* index_cache,
    mlx_array* index_scales,
    uint32_t kv_fmt,
    bool fp8_round_idx,
    mlx_array** out_key_cache,
    mlx_array** out_value_cache,
    mlx_array** out_k_scales,
    mlx_array** out_v_scales,
    mlx_array** out_index_cache,
    mlx_array** out_index_scales) {
  if (!out_key_cache || !out_value_cache || !out_index_cache) return false;
  *out_key_cache = nullptr;
  *out_value_cache = nullptr;
  *out_index_cache = nullptr;
  if (out_k_scales) *out_k_scales = nullptr;
  if (out_v_scales) *out_v_scales = nullptr;
  if (out_index_scales) *out_index_scales = nullptr;

  try {
    if (!cuda_gpu_active() || !k || !v || !k_idx || !slot_mapping ||
        !key_cache || !value_cache || !index_cache || kv_fmt > 2u) {
      return false;
    }
    const bool has_kv_scales = (kv_fmt != 0u);
    if (has_kv_scales && (!k_scales || !v_scales || !out_k_scales || !out_v_scales)) {
      return false;
    }
    auto k_a = *reinterpret_cast<array*>(k);
    auto v_a = *reinterpret_cast<array*>(v);
    auto ki_a = *reinterpret_cast<array*>(k_idx);
    const auto& sm_a = *reinterpret_cast<array*>(slot_mapping);
    const auto& kc_a = *reinterpret_cast<array*>(key_cache);
    const auto& vc_a = *reinterpret_cast<array*>(value_cache);
    const auto& ic_a = *reinterpret_cast<array*>(index_cache);

    if (k_a.dtype() != bfloat16 || v_a.dtype() != bfloat16 ||
        ki_a.dtype() != bfloat16 || sm_a.dtype() != int32) {
      return false;
    }
    uint32_t idx_fmt = 0u;
    if (ic_a.dtype() == uint8) {
      if (!index_scales || !out_index_scales) {
        return false;
      }
      idx_fmt = 2u;
    } else if (ic_a.dtype() == bfloat16) {
      if (index_scales != nullptr) {
        return false;
      }
      idx_fmt = fp8_round_idx ? 1u : 0u;
    } else {
      return false;
    }

    const Dtype expected_kv_dt =
        (kv_fmt == 0u) ? bfloat16 : ((kv_fmt == 1u) ? int8 : uint8);
    if (kc_a.dtype() != expected_kv_dt || vc_a.dtype() != expected_kv_dt) {
      return false;
    }
    if (sm_a.ndim() != 1 || sm_a.shape(0) < 1) {
      return false;
    }
    const int T = sm_a.shape(0);
    auto valid_src_shape = [T](const array& a, int d) -> bool {
      return (a.ndim() == 2 && a.shape(0) == T && a.shape(1) == d) ||
          (a.ndim() == 3 && a.shape(0) == T && a.shape(1) == 1 && a.shape(2) == d);
    };
    if (!valid_src_shape(k_a, 256) || !valid_src_shape(v_a, 256) ||
        !valid_src_shape(ki_a, 128)) {
      return false;
    }

    if (kc_a.ndim() != 4 || vc_a.shape() != kc_a.shape() ||
        kc_a.shape(0) < 1 || kc_a.shape(1) != 1 || kc_a.shape(2) < 1 ||
        kc_a.shape(3) != 256 || ic_a.ndim() != 3 ||
        ic_a.shape(0) != kc_a.shape(0) || ic_a.shape(1) != kc_a.shape(2) ||
        ic_a.shape(2) != 128) {
      return false;
    }
    // Validate ALL destination planes upfront BEFORE constructing or dispatching
    // the primitive so a mixed-layout cache never partially updates shared planes.
    if (!dsa_plane_can_update_in_place_eager(kc_a, 16u) ||
        !dsa_plane_can_update_in_place_eager(vc_a, 16u) ||
        !dsa_plane_can_update_in_place_eager(ic_a, 16u)) {
      return false;
    }

    std::vector<array> in{k_a, v_a, ki_a, sm_a, kc_a, vc_a, ic_a};
    std::vector<Shape> out_shapes{kc_a.shape(), vc_a.shape(), ic_a.shape()};
    std::vector<Dtype> out_dtypes{kc_a.dtype(), vc_a.dtype(), ic_a.dtype()};

    if (kv_fmt == 1u) {
      const auto& ks_a = *reinterpret_cast<array*>(k_scales);
      const auto& vs_a = *reinterpret_cast<array*>(v_scales);
      if (ks_a.dtype() != float32 || vs_a.dtype() != float32 ||
          ks_a.ndim() != 3 || ks_a.shape() != vs_a.shape() ||
          ks_a.shape(0) != kc_a.shape(0) || ks_a.shape(1) != 1 ||
          ks_a.shape(2) != kc_a.shape(2) ||
          !dsa_plane_can_update_in_place_eager(ks_a, 4u) ||
          !dsa_plane_can_update_in_place_eager(vs_a, 4u)) {
        return false;
      }
      in.push_back(ks_a);
      in.push_back(vs_a);
      out_shapes.push_back(ks_a.shape());
      out_shapes.push_back(vs_a.shape());
      out_dtypes.push_back(float32);
      out_dtypes.push_back(float32);
    } else if (kv_fmt == 2u) {
      const auto& ks_a = *reinterpret_cast<array*>(k_scales);
      const auto& vs_a = *reinterpret_cast<array*>(v_scales);
      const size_t expected_sc_elems =
          static_cast<size_t>(kc_a.shape(0)) *
          static_cast<size_t>(kc_a.shape(2)) * 2u;
      if (ks_a.dtype() != uint8 || vs_a.dtype() != uint8 ||
          ks_a.shape() != vs_a.shape() ||
          ks_a.size() != expected_sc_elems ||
          !dsa_plane_can_update_in_place_eager(ks_a, 2u) ||
          !dsa_plane_can_update_in_place_eager(vs_a, 2u)) {
        return false;
      }
      in.push_back(ks_a);
      in.push_back(vs_a);
      out_shapes.push_back(ks_a.shape());
      out_shapes.push_back(vs_a.shape());
      out_dtypes.push_back(uint8);
      out_dtypes.push_back(uint8);
    }

    if (idx_fmt == 2u) {
      const auto& is_a = *reinterpret_cast<array*>(index_scales);
      const bool valid_is_shape =
          (is_a.ndim() == 2 && is_a.shape(0) == ic_a.shape(0) &&
           is_a.shape(1) == ic_a.shape(1)) ||
          (is_a.ndim() == 3 && is_a.shape(0) == ic_a.shape(0) &&
           is_a.shape(1) == ic_a.shape(1) && is_a.shape(2) == 1);
      if (is_a.dtype() != uint8 || !valid_is_shape ||
          !dsa_plane_can_update_in_place_eager(is_a, 1u)) {
        return false;
      }
      in.push_back(is_a);
      out_shapes.push_back(is_a.shape());
      out_dtypes.push_back(uint8);
    }

    auto stream = default_stream(Device::gpu);
    auto prim = std::make_shared<NemochonkDsaKvIndexStoreCuda>(
        stream, kv_fmt, idx_fmt);
    auto res = array::make_arrays(
        std::move(out_shapes), std::move(out_dtypes), prim, std::move(in));
    auto okc = std::make_unique<array>(std::move(res[0]));
    auto ovc = std::make_unique<array>(std::move(res[1]));
    auto oic = std::make_unique<array>(std::move(res[2]));
    std::unique_ptr<array> oks;
    std::unique_ptr<array> ovs;
    std::unique_ptr<array> ois;
    size_t r_idx = 3u;
    if (has_kv_scales) {
      oks = std::make_unique<array>(std::move(res[r_idx++]));
      ovs = std::make_unique<array>(std::move(res[r_idx++]));
    }
    if (idx_fmt == 2u) {
      ois = std::make_unique<array>(std::move(res[r_idx++]));
    }
    *out_key_cache = reinterpret_cast<mlx_array*>(okc.release());
    *out_value_cache = reinterpret_cast<mlx_array*>(ovc.release());
    *out_index_cache = reinterpret_cast<mlx_array*>(oic.release());
    if (has_kv_scales) {
      *out_k_scales = reinterpret_cast<mlx_array*>(oks.release());
      *out_v_scales = reinterpret_cast<mlx_array*>(ovs.release());
    }
    if (idx_fmt == 2u) {
      *out_index_scales = reinterpret_cast<mlx_array*>(ois.release());
    }
    return true;
  } catch (const std::exception& e) {
    std::cerr << "nemochonk_cuda::dsa_kv_index_store: " << e.what() << std::endl;
    return false;
  } catch (...) {
    return false;
  }
}

mlx_array* dsa_indexer_topk_overlay(
    mlx_array* q_idx,
    mlx_array* weights,
    mlx_array* index_cache,
    mlx_array* index_scales,
    mlx_array* overlay_index_keys,
    mlx_array* overlay_index_scales,
    mlx_array* block_tables,
    mlx_array* q_seq_ids,
    mlx_array* q_positions,
    uint32_t topk,
    float scale,
    bool fp8_round_q,
    uint32_t max_seq_len_hint) {
  try {
    if (!cuda_gpu_active() || !q_idx || !weights || !index_cache ||
        !block_tables || !q_seq_ids || !q_positions || topk < 1u ||
        !std::isfinite(scale)) {
      return nullptr;
    }
    const auto& qi_a = *reinterpret_cast<array*>(q_idx);
    const auto& w_a = *reinterpret_cast<array*>(weights);
    const auto& ic_a = *reinterpret_cast<array*>(index_cache);
    const auto& bt_a = *reinterpret_cast<array*>(block_tables);
    const auto& sid_a = *reinterpret_cast<array*>(q_seq_ids);
    const auto& pos_a = *reinterpret_cast<array*>(q_positions);

    const bool idx_is_fp8 = (ic_a.dtype() == uint8);
    if (!idx_is_fp8 && ic_a.dtype() != bfloat16) {
      return nullptr;
    }
    if (qi_a.ndim() != 3 || qi_a.dtype() != bfloat16 || qi_a.shape(0) < 1 ||
        qi_a.shape(1) < 1 || qi_a.shape(2) != 128 || w_a.ndim() != 2 ||
        !is_bf16_or_f32(w_a.dtype()) || w_a.shape(0) != qi_a.shape(0) ||
        w_a.shape(1) != qi_a.shape(1) || ic_a.ndim() != 3 ||
        ic_a.shape(0) < 1 || ic_a.shape(1) < 1 || ic_a.shape(2) != 128 ||
        bt_a.ndim() != 2 || bt_a.dtype() != int32 || bt_a.shape(0) < 1 ||
        bt_a.shape(1) < 1 || sid_a.ndim() != 1 || sid_a.dtype() != int32 ||
        sid_a.shape(0) != qi_a.shape(0) || pos_a.ndim() != 1 ||
        pos_a.dtype() != int32 || pos_a.shape(0) != qi_a.shape(0)) {
      return nullptr;
    }

    const bool has_overlay = (overlay_index_keys != nullptr);
    if (!has_overlay && overlay_index_scales != nullptr) {
      return nullptr;
    }
    if (idx_is_fp8 && !index_scales) {
      return nullptr;
    }
    if (!idx_is_fp8 && (index_scales != nullptr || overlay_index_scales != nullptr)) {
      return nullptr;
    }

    std::vector<array> prim_inputs{qi_a, w_a, ic_a, bt_a, sid_a, pos_a};
    if (has_overlay) {
      const auto& ov_a = *reinterpret_cast<array*>(overlay_index_keys);
      if (ic_a.shape(0) != 1 || bt_a.shape(0) != 1 || bt_a.shape(1) != 1 ||
          ov_a.ndim() != 2 || ov_a.dtype() != ic_a.dtype() ||
          ov_a.shape(0) < 1 || ov_a.shape(1) != 128) {
        return nullptr;
      }
      prim_inputs.push_back(ov_a);
    }
    if (idx_is_fp8) {
      const auto& is_a = *reinterpret_cast<array*>(index_scales);
      const bool valid_is_shape =
          (is_a.ndim() == 2 && is_a.shape(0) == ic_a.shape(0) &&
           is_a.shape(1) == ic_a.shape(1)) ||
          (is_a.ndim() == 3 && is_a.shape(0) == ic_a.shape(0) &&
           is_a.shape(1) == ic_a.shape(1) && is_a.shape(2) == 1) ||
          (has_overlay &&
           ((is_a.ndim() == 1 && is_a.shape(0) == ic_a.shape(1)) ||
            (is_a.ndim() == 2 && is_a.shape(0) == ic_a.shape(1) &&
             is_a.shape(1) == 1)));
      if (is_a.dtype() != uint8 || !valid_is_shape) {
        return nullptr;
      }
      prim_inputs.push_back(is_a);
      if (has_overlay) {
        if (!overlay_index_scales) {
          return nullptr;
        }
        const auto& ov_a = *reinterpret_cast<array*>(overlay_index_keys);
        const auto& ovs_a = *reinterpret_cast<array*>(overlay_index_scales);
        const bool valid_ovs_shape =
            (ovs_a.ndim() == 1 && ovs_a.shape(0) == ov_a.shape(0)) ||
            (ovs_a.ndim() == 2 && ovs_a.shape(0) == ov_a.shape(0) &&
             ovs_a.shape(1) == 1);
        if (ovs_a.dtype() != uint8 || !valid_ovs_shape) {
          return nullptr;
        }
        prim_inputs.push_back(ovs_a);
      }
    }

    auto stream = default_stream(Device::gpu);
    auto prim = std::make_shared<NemochonkDsaIndexerTopkCuda>(
        stream, topk, scale, fp8_round_q, max_seq_len_hint, has_overlay,
        idx_is_fp8);
    auto res = array::make_arrays(
        {Shape{qi_a.shape(0), static_cast<int>(topk)}},
        {int32},
        prim,
        std::move(prim_inputs));
    return reinterpret_cast<mlx_array*>(new array(std::move(res[0])));
  } catch (const std::exception& e) {
    std::cerr << "nemochonk_cuda::dsa_indexer_topk_overlay: " << e.what()
              << std::endl;
    return nullptr;
  } catch (...) {
    return nullptr;
  }
}

mlx_array* dsa_indexer_topk(
    mlx_array* q_idx,
    mlx_array* weights,
    mlx_array* index_cache,
    mlx_array* index_scales,
    mlx_array* block_tables,
    mlx_array* q_seq_ids,
    mlx_array* q_positions,
    uint32_t topk,
    float scale,
    bool fp8_round_q,
    uint32_t max_seq_len_hint) {
  return dsa_indexer_topk_overlay(
      q_idx, weights, index_cache, index_scales, nullptr, nullptr, block_tables,
      q_seq_ids, q_positions, topk, scale, fp8_round_q, max_seq_len_hint);
}

mlx_array* dsa_paged_mqa(
    mlx_array* q,
    mlx_array* key_cache,
    mlx_array* value_cache,
    mlx_array* k_scales,
    mlx_array* v_scales,
    mlx_array* block_tables,
    mlx_array* q_seq_ids,
    mlx_array* q_positions,
    mlx_array* topk_indices,
    float sm_scale,
    uint32_t kv_fmt,
    bool use_sparse,
    uint32_t max_seq_len_hint) {
  try {
    if (!cuda_gpu_active() || !q || !key_cache || !value_cache ||
        !block_tables || !q_seq_ids || !q_positions ||
        !std::isfinite(sm_scale) || kv_fmt > 2u) {
      return nullptr;
    }
    const bool has_scales = (kv_fmt != 0u);
    if (has_scales && (!k_scales || !v_scales)) return nullptr;
    if (use_sparse && !topk_indices) return nullptr;

    const auto& q_a = *reinterpret_cast<array*>(q);
    const auto& kc_a = *reinterpret_cast<array*>(key_cache);
    const auto& vc_a = *reinterpret_cast<array*>(value_cache);
    const auto& bt_a = *reinterpret_cast<array*>(block_tables);
    const auto& sid_a = *reinterpret_cast<array*>(q_seq_ids);
    const auto& pos_a = *reinterpret_cast<array*>(q_positions);

    const Dtype kv_dt =
        (kv_fmt == 0u) ? bfloat16 : ((kv_fmt == 1u) ? int8 : uint8);
    if (q_a.ndim() != 3 || q_a.dtype() != bfloat16 || q_a.shape(0) < 1 ||
        q_a.shape(1) < 1 || q_a.shape(2) != 256 || kc_a.ndim() != 4 ||
        kc_a.dtype() != kv_dt || vc_a.dtype() != kv_dt ||
        kc_a.shape() != vc_a.shape() || kc_a.shape(0) < 1 ||
        kc_a.shape(1) != 1 || kc_a.shape(2) < 1 || kc_a.shape(3) != 256 ||
        bt_a.ndim() != 2 || bt_a.dtype() != int32 || bt_a.shape(0) < 1 ||
        bt_a.shape(1) < 1 || sid_a.ndim() != 1 || sid_a.dtype() != int32 ||
        sid_a.shape(0) != q_a.shape(0) || pos_a.ndim() != 1 ||
        pos_a.dtype() != int32 || pos_a.shape(0) != q_a.shape(0)) {
      return nullptr;
    }

    std::vector<array> in{q_a, kc_a, vc_a, bt_a, sid_a, pos_a};
    if (kv_fmt == 1u) {
      const auto& ks_a = *reinterpret_cast<array*>(k_scales);
      const auto& vs_a = *reinterpret_cast<array*>(v_scales);
      if (ks_a.dtype() != float32 || vs_a.dtype() != float32 ||
          ks_a.shape() != vs_a.shape() ||
          ks_a.size() !=
              static_cast<size_t>(kc_a.shape(0)) *
                  static_cast<size_t>(kc_a.shape(2))) {
        return nullptr;
      }
      in.push_back(ks_a);
      in.push_back(vs_a);
    } else if (kv_fmt == 2u) {
      const auto& ks_a = *reinterpret_cast<array*>(k_scales);
      const auto& vs_a = *reinterpret_cast<array*>(v_scales);
      if (ks_a.dtype() != uint8 || vs_a.dtype() != uint8 ||
          ks_a.shape() != vs_a.shape() ||
          ks_a.size() !=
              static_cast<size_t>(kc_a.shape(0)) *
                  static_cast<size_t>(kc_a.shape(2)) * 2u) {
        return nullptr;
      }
      in.push_back(ks_a);
      in.push_back(vs_a);
    }
    if (use_sparse) {
      const auto& tk_a = *reinterpret_cast<array*>(topk_indices);
      if (tk_a.ndim() != 2 || tk_a.dtype() != int32 ||
          tk_a.shape(0) != q_a.shape(0) || tk_a.shape(1) < 1) {
        return nullptr;
      }
      in.push_back(tk_a);
    }

    auto stream = default_stream(Device::gpu);
    auto prim = std::make_shared<NemochonkDsaPagedMqaCuda>(
        stream, sm_scale, kv_fmt, use_sparse, max_seq_len_hint);
    auto res = array::make_arrays(
        {q_a.shape()}, {bfloat16}, prim, std::move(in));
    return reinterpret_cast<mlx_array*>(new array(std::move(res[0])));
  } catch (const std::exception& e) {
    std::cerr << "nemochonk_cuda::dsa_paged_mqa: " << e.what() << std::endl;
    return nullptr;
  } catch (...) {
    return nullptr;
  }
}

mlx_array* dsa_flat_overlay_mqa(
    mlx_array* q,
    mlx_array* k_base,
    mlx_array* v_base,
    mlx_array* k_ov,
    mlx_array* v_ov,
    mlx_array* topk_indices,
    uint32_t start_pos,
    float sm_scale,
    bool use_sparse) {
  try {
    if (!cuda_gpu_active() || !q || !k_base || !v_base ||
        !std::isfinite(sm_scale)) {
      return nullptr;
    }
    const bool has_ov = (k_ov != nullptr || v_ov != nullptr);
    if (has_ov && (!k_ov || !v_ov)) return nullptr;
    if (use_sparse && !topk_indices) return nullptr;

    const auto& q_a = *reinterpret_cast<array*>(q);
    const auto& kb_a = *reinterpret_cast<array*>(k_base);
    const auto& vb_a = *reinterpret_cast<array*>(v_base);
    if (q_a.ndim() != 3 || q_a.dtype() != bfloat16 || q_a.shape(0) < 1 ||
        q_a.shape(1) < 1 || q_a.shape(2) != 256 || kb_a.ndim() != 2 ||
        kb_a.dtype() != bfloat16 || kb_a.shape(1) != 256 || vb_a.ndim() != 2 ||
        vb_a.dtype() != bfloat16 || vb_a.shape() != kb_a.shape()) {
      return nullptr;
    }
    std::vector<array> in{q_a, kb_a, vb_a};
    bool effective_ov = false;
    if (has_ov) {
      const auto& ko_a = *reinterpret_cast<array*>(k_ov);
      const auto& vo_a = *reinterpret_cast<array*>(v_ov);
      if (ko_a.ndim() != 2 || ko_a.dtype() != bfloat16 || ko_a.shape(1) != 256 ||
          vo_a.ndim() != 2 || vo_a.dtype() != bfloat16 ||
          vo_a.shape() != ko_a.shape()) {
        return nullptr;
      }
      if (ko_a.shape(0) > 0) {
        effective_ov = true;
        in.push_back(ko_a);
        in.push_back(vo_a);
      }
    }
    if (use_sparse) {
      const auto& tk_a = *reinterpret_cast<array*>(topk_indices);
      if (tk_a.ndim() != 2 || tk_a.dtype() != int32 ||
          tk_a.shape(0) != q_a.shape(0) || tk_a.shape(1) < 1) {
        return nullptr;
      }
      in.push_back(tk_a);
    }

    auto stream = default_stream(Device::gpu);
    auto prim = std::make_shared<NemochonkDsaFlatOverlayMqaCuda>(
        stream, start_pos, sm_scale, effective_ov, use_sparse);
    auto res = array::make_arrays(
        {q_a.shape()}, {bfloat16}, prim, std::move(in));
    return reinterpret_cast<mlx_array*>(new array(std::move(res[0])));
  } catch (const std::exception& e) {
    std::cerr << "nemochonk_cuda::dsa_flat_overlay_mqa: " << e.what()
              << std::endl;
    return nullptr;
  } catch (...) {
    return nullptr;
  }
}

mlx_array* fp8_roundtrip_128(mlx_array* x) {
  try {
    if (!cuda_gpu_active() || !x) {
      return nullptr;
    }
    const auto& x_a = *reinterpret_cast<array*>(x);
    if (x_a.ndim() < 1 || x_a.dtype() != bfloat16 || x_a.shape(-1) != 128 ||
        x_a.size() == 0) {
      return nullptr;
    }
    const uint64_t total_rows = static_cast<uint64_t>(x_a.size()) / 128ull;
    if (total_rows > 0xFFFFFFFFull) {
      return nullptr;
    }
    auto stream = default_stream(Device::gpu);
    auto prim = std::make_shared<NemochonkFp8Roundtrip128Cuda>(stream);
    auto res = array::make_arrays({x_a.shape()}, {bfloat16}, prim, {x_a});
    return reinterpret_cast<mlx_array*>(new array(std::move(res[0])));
  } catch (const std::exception& e) {
    std::cerr << "nemochonk_cuda::fp8_roundtrip_128: " << e.what() << std::endl;
    return nullptr;
  } catch (...) {
    return nullptr;
  }
}

bool fp8_quantize_128(
    mlx_array* x,
    mlx_array** out_q,
    mlx_array** out_scales) {
  if (!out_q || !out_scales) return false;
  *out_q = nullptr;
  *out_scales = nullptr;
  try {
    if (!cuda_gpu_active() || !x) {
      return false;
    }
    const auto& x_a = *reinterpret_cast<array*>(x);
    if (x_a.ndim() < 1 || x_a.dtype() != bfloat16 || x_a.shape(-1) != 128 ||
        x_a.size() == 0) {
      return false;
    }
    const uint64_t total_rows = static_cast<uint64_t>(x_a.size()) / 128ull;
    if (total_rows > 0xFFFFFFFFull) {
      return false;
    }
    Shape sc_shape = x_a.shape();
    sc_shape.back() = 1;
    auto stream = default_stream(Device::gpu);
    auto prim = std::make_shared<NemochonkFp8Quantize128Cuda>(stream);
    auto res = array::make_arrays(
        {x_a.shape(), std::move(sc_shape)}, {uint8, uint8}, prim, {x_a});
    auto oq = std::make_unique<array>(std::move(res[0]));
    auto os = std::make_unique<array>(std::move(res[1]));
    *out_q = reinterpret_cast<mlx_array*>(oq.release());
    *out_scales = reinterpret_cast<mlx_array*>(os.release());
    return true;
  } catch (const std::exception& e) {
    std::cerr << "nemochonk_cuda::fp8_quantize_128: " << e.what() << std::endl;
    return false;
  } catch (...) {
    return false;
  }
}

}  // namespace mlx_node::nemochonk_cuda

extern "C" bool mlx_nemochonk_dsa_kv_index_store_decoupled_cuda(
    mlx_array* k,
    mlx_array* v,
    mlx_array* k_idx,
    mlx_array* kv_slot_mapping,
    mlx_array* idx_slot_mapping,
    mlx_array* key_cache,
    mlx_array* value_cache,
    mlx_array* k_scales,
    mlx_array* v_scales,
    mlx_array* index_cache,
    mlx_array* index_scales,
    uint32_t kv_fmt,
    bool fp8_round_idx,
    mlx_array** out_key_cache,
    mlx_array** out_value_cache,
    mlx_array** out_k_scales,
    mlx_array** out_v_scales,
    mlx_array** out_index_cache,
    mlx_array** out_index_scales) {
  if (!out_key_cache || !out_value_cache) return false;
  *out_key_cache = nullptr;
  *out_value_cache = nullptr;
  if (out_k_scales) *out_k_scales = nullptr;
  if (out_v_scales) *out_v_scales = nullptr;
  if (out_index_cache) *out_index_cache = nullptr;
  if (out_index_scales) *out_index_scales = nullptr;

  try {
    using namespace mlx::core;
    using namespace mlx_node::nemochonk_cuda;
    if (!cuda_gpu_active() || !k || !v || !kv_slot_mapping || !key_cache ||
        !value_cache || kv_fmt > 2u) {
      return false;
    }
    const bool has_kv_scales = (kv_fmt != 0u);
    if (has_kv_scales &&
        (!k_scales || !v_scales || !out_k_scales || !out_v_scales)) {
      return false;
    }
    const bool has_index = (k_idx != nullptr);
    if (has_index) {
      if (!idx_slot_mapping || !index_cache || !out_index_cache) {
        return false;
      }
    } else if (idx_slot_mapping != nullptr || index_cache != nullptr ||
               index_scales != nullptr) {
      return false;
    }

    const auto& k_a = *reinterpret_cast<array*>(k);
    const auto& v_a = *reinterpret_cast<array*>(v);
    const auto& kv_sm_a = *reinterpret_cast<array*>(kv_slot_mapping);
    const auto& kc_a = *reinterpret_cast<array*>(key_cache);
    const auto& vc_a = *reinterpret_cast<array*>(value_cache);

    if (k_a.dtype() != bfloat16 || v_a.dtype() != bfloat16 ||
        kv_sm_a.dtype() != int32 || kv_sm_a.ndim() != 1 ||
        kv_sm_a.shape(0) < 1) {
      return false;
    }
    const Dtype expected_kv_dt =
        (kv_fmt == 0u) ? bfloat16 : ((kv_fmt == 1u) ? int8 : uint8);
    if (kc_a.dtype() != expected_kv_dt || vc_a.dtype() != expected_kv_dt) {
      return false;
    }
    const int T = kv_sm_a.shape(0);
    auto valid_src_shape = [T](const array& a, int d) -> bool {
      return (a.ndim() == 2 && a.shape(0) == T && a.shape(1) == d) ||
          (a.ndim() == 3 && a.shape(0) == T && a.shape(1) == 1 && a.shape(2) == d);
    };
    if (!valid_src_shape(k_a, 256) || !valid_src_shape(v_a, 256)) {
      return false;
    }
    if (kc_a.ndim() != 4 || vc_a.shape() != kc_a.shape() ||
        kc_a.shape(0) < 1 || kc_a.shape(1) != 1 || kc_a.shape(2) < 1 ||
        kc_a.shape(3) != 256) {
      return false;
    }
    if (!dsa_plane_can_update_in_place_eager(kc_a, 16u) ||
        !dsa_plane_can_update_in_place_eager(vc_a, 16u)) {
      return false;
    }

    std::vector<array> in{k_a, v_a, kv_sm_a, kc_a, vc_a};
    std::vector<Shape> out_shapes{kc_a.shape(), vc_a.shape()};
    std::vector<Dtype> out_dtypes{kc_a.dtype(), vc_a.dtype()};

    if (kv_fmt == 1u) {
      const auto& ks_a = *reinterpret_cast<array*>(k_scales);
      const auto& vs_a = *reinterpret_cast<array*>(v_scales);
      if (ks_a.dtype() != float32 || vs_a.dtype() != float32 ||
          ks_a.ndim() != 3 || ks_a.shape() != vs_a.shape() ||
          ks_a.shape(0) != kc_a.shape(0) || ks_a.shape(1) != 1 ||
          ks_a.shape(2) != kc_a.shape(2) ||
          !dsa_plane_can_update_in_place_eager(ks_a, 4u) ||
          !dsa_plane_can_update_in_place_eager(vs_a, 4u)) {
        return false;
      }
      in.push_back(ks_a);
      in.push_back(vs_a);
      out_shapes.push_back(ks_a.shape());
      out_shapes.push_back(vs_a.shape());
      out_dtypes.push_back(float32);
      out_dtypes.push_back(float32);
    } else if (kv_fmt == 2u) {
      const auto& ks_a = *reinterpret_cast<array*>(k_scales);
      const auto& vs_a = *reinterpret_cast<array*>(v_scales);
      const size_t expected_sc_elems =
          static_cast<size_t>(kc_a.shape(0)) *
          static_cast<size_t>(kc_a.shape(2)) * 2u;
      if (ks_a.dtype() != uint8 || vs_a.dtype() != uint8 ||
          ks_a.shape() != vs_a.shape() ||
          ks_a.size() != expected_sc_elems ||
          !dsa_plane_can_update_in_place_eager(ks_a, 2u) ||
          !dsa_plane_can_update_in_place_eager(vs_a, 2u)) {
        return false;
      }
      in.push_back(ks_a);
      in.push_back(vs_a);
      out_shapes.push_back(ks_a.shape());
      out_shapes.push_back(vs_a.shape());
      out_dtypes.push_back(uint8);
      out_dtypes.push_back(uint8);
    }

    int32_t idx_fmt = -1;
    if (has_index) {
      const auto& ki_a = *reinterpret_cast<array*>(k_idx);
      const auto& ism_a = *reinterpret_cast<array*>(idx_slot_mapping);
      const auto& ic_a = *reinterpret_cast<array*>(index_cache);
      if (ki_a.dtype() != bfloat16 || !valid_src_shape(ki_a, 128) ||
          ism_a.dtype() != int32 || ism_a.ndim() != 1 || ism_a.shape(0) != T) {
        return false;
      }
      const bool valid_ic_shape =
          (ic_a.ndim() == 2 && ic_a.shape(0) >= 1 && ic_a.shape(1) == 128) ||
          (ic_a.ndim() == 3 && ic_a.shape(0) == 1 && ic_a.shape(1) >= 1 &&
           ic_a.shape(2) == 128);
      if (!valid_ic_shape || !dsa_plane_can_update_in_place_eager(ic_a, 16u)) {
        return false;
      }
      const int max_tokens = (ic_a.ndim() == 2) ? ic_a.shape(0) : ic_a.shape(1);
      if (ic_a.dtype() == uint8) {
        if (!index_scales || !out_index_scales) {
          return false;
        }
        idx_fmt = 2;
      } else if (ic_a.dtype() == bfloat16) {
        if (index_scales != nullptr) {
          return false;
        }
        idx_fmt = fp8_round_idx ? 1 : 0;
      } else {
        return false;
      }

      in.push_back(ki_a);
      in.push_back(ism_a);
      in.push_back(ic_a);
      out_shapes.push_back(ic_a.shape());
      out_dtypes.push_back(ic_a.dtype());

      if (idx_fmt == 2) {
        const auto& is_a = *reinterpret_cast<array*>(index_scales);
        const bool valid_is_shape =
            (is_a.ndim() == 1 && is_a.shape(0) == max_tokens) ||
            (is_a.ndim() == 2 && is_a.shape(0) == max_tokens &&
             is_a.shape(1) == 1) ||
            (is_a.ndim() == 2 && is_a.shape(0) == 1 &&
             is_a.shape(1) == max_tokens) ||
            (is_a.ndim() == 3 && is_a.shape(0) == 1 &&
             is_a.shape(1) == max_tokens && is_a.shape(2) == 1);
        if (is_a.dtype() != uint8 || !valid_is_shape ||
            !dsa_plane_can_update_in_place_eager(is_a, 1u)) {
          return false;
        }
        in.push_back(is_a);
        out_shapes.push_back(is_a.shape());
        out_dtypes.push_back(uint8);
      }
    }

    auto stream = default_stream(Device::gpu);
    auto prim = std::make_shared<NemochonkDsaKvIndexStoreDecoupledCuda>(
        stream, kv_fmt, idx_fmt);
    auto res = array::make_arrays(
        std::move(out_shapes), std::move(out_dtypes), prim, std::move(in));
    size_t r_idx = 0u;
    auto okc = std::make_unique<array>(std::move(res[r_idx++]));
    auto ovc = std::make_unique<array>(std::move(res[r_idx++]));
    std::unique_ptr<array> oks;
    std::unique_ptr<array> ovs;
    std::unique_ptr<array> oic;
    std::unique_ptr<array> ois;
    if (has_kv_scales) {
      oks = std::make_unique<array>(std::move(res[r_idx++]));
      ovs = std::make_unique<array>(std::move(res[r_idx++]));
    }
    if (has_index) {
      oic = std::make_unique<array>(std::move(res[r_idx++]));
      if (idx_fmt == 2) {
        ois = std::make_unique<array>(std::move(res[r_idx++]));
      }
    }
    *out_key_cache = reinterpret_cast<mlx_array*>(okc.release());
    *out_value_cache = reinterpret_cast<mlx_array*>(ovc.release());
    if (has_kv_scales) {
      *out_k_scales = reinterpret_cast<mlx_array*>(oks.release());
      *out_v_scales = reinterpret_cast<mlx_array*>(ovs.release());
    }
    if (has_index) {
      *out_index_cache = reinterpret_cast<mlx_array*>(oic.release());
      if (idx_fmt == 2) {
        *out_index_scales = reinterpret_cast<mlx_array*>(ois.release());
      }
    }
    return true;
  } catch (const std::exception& e) {
    std::cerr << "mlx_nemochonk_dsa_kv_index_store_decoupled_cuda: " << e.what()
              << std::endl;
    return false;
  } catch (...) {
    return false;
  }
}

extern "C" mlx_array* mlx_nemochonk_dsa_indexer_topk_linear_cuda(
    mlx_array* q_idx,
    mlx_array* weights,
    mlx_array* index_cache,
    mlx_array* index_scales,
    mlx_array* q_positions,
    uint32_t topk,
    float scale,
    bool fp8_round_q,
    uint32_t max_seq_len_hint) {
  try {
    using namespace mlx::core;
    using namespace mlx_node::nemochonk_cuda;
    if (!cuda_gpu_active() || !q_idx || !weights || !index_cache ||
        !q_positions || topk < 1u || !std::isfinite(scale)) {
      return nullptr;
    }
    const auto& qi_a = *reinterpret_cast<array*>(q_idx);
    const auto& w_a = *reinterpret_cast<array*>(weights);
    const auto& ic_a = *reinterpret_cast<array*>(index_cache);
    const auto& pos_a = *reinterpret_cast<array*>(q_positions);

    const bool idx_is_fp8 = (ic_a.dtype() == uint8);
    if (!idx_is_fp8 && ic_a.dtype() != bfloat16) {
      return nullptr;
    }
    const bool valid_ic_shape =
        (ic_a.ndim() == 2 && ic_a.shape(0) >= 1 && ic_a.shape(1) == 128) ||
        (ic_a.ndim() == 3 && ic_a.shape(0) == 1 && ic_a.shape(1) >= 1 &&
         ic_a.shape(2) == 128);
    if (qi_a.ndim() != 3 || qi_a.dtype() != bfloat16 || qi_a.shape(0) < 1 ||
        qi_a.shape(1) < 1 || qi_a.shape(2) != 128 || w_a.ndim() != 2 ||
        !is_bf16_or_f32(w_a.dtype()) || w_a.shape(0) != qi_a.shape(0) ||
        w_a.shape(1) != qi_a.shape(1) || !valid_ic_shape ||
        pos_a.ndim() != 1 || pos_a.dtype() != int32 ||
        pos_a.shape(0) != qi_a.shape(0)) {
      return nullptr;
    }
    if (idx_is_fp8 && !index_scales) {
      return nullptr;
    }
    if (!idx_is_fp8 && index_scales != nullptr) {
      return nullptr;
    }

    const int max_tokens = (ic_a.ndim() == 2) ? ic_a.shape(0) : ic_a.shape(1);
    std::vector<array> prim_inputs{qi_a, w_a, ic_a, pos_a};
    if (idx_is_fp8) {
      const auto& is_a = *reinterpret_cast<array*>(index_scales);
      const bool valid_is_shape =
          (is_a.ndim() == 1 && is_a.shape(0) == max_tokens) ||
          (is_a.ndim() == 2 && is_a.shape(0) == max_tokens &&
           is_a.shape(1) == 1) ||
          (is_a.ndim() == 2 && is_a.shape(0) == 1 &&
           is_a.shape(1) == max_tokens) ||
          (is_a.ndim() == 3 && is_a.shape(0) == 1 &&
           is_a.shape(1) == max_tokens && is_a.shape(2) == 1);
      if (is_a.dtype() != uint8 || !valid_is_shape) {
        return nullptr;
      }
      prim_inputs.push_back(is_a);
    }

    auto stream = default_stream(Device::gpu);
    auto prim = std::make_shared<NemochonkDsaIndexerTopkCuda>(
        stream, topk, scale, fp8_round_q, max_seq_len_hint,
        /*has_overlay=*/false, idx_is_fp8, /*linear_index=*/true);
    auto res = array::make_arrays(
        {Shape{qi_a.shape(0), static_cast<int>(topk)}},
        {int32},
        prim,
        std::move(prim_inputs));
    return reinterpret_cast<mlx_array*>(new array(std::move(res[0])));
  } catch (const std::exception& e) {
    std::cerr << "mlx_nemochonk_dsa_indexer_topk_linear_cuda: " << e.what()
              << std::endl;
    return nullptr;
  } catch (...) {
    return nullptr;
  }
}

extern "C" bool mlx_nemochonk_dsa_indexer_dual_topk_linear_cuda(
    mlx_array* q_idx,
    mlx_array* weights,
    mlx_array* index_cache,
    mlx_array* index_scales,
    mlx_array* q_positions,
    mlx_array* res_bits,
    uint32_t block_size,
    uint32_t max_keys,
    uint32_t topk,
    float scale,
    bool fp8_round_q,
    float residency_bonus,
    mlx_array** out_sel_res,
    mlx_array** out_sel_next) {
  if (out_sel_res) *out_sel_res = nullptr;
  if (out_sel_next) *out_sel_next = nullptr;
  try {
    using namespace mlx::core;
    using namespace mlx_node::nemochonk_cuda;
    if (!cuda_gpu_active() || !q_idx || !weights || !index_cache ||
        !q_positions || !res_bits || !out_sel_res || !out_sel_next ||
        block_size < 1u || (block_size & (block_size - 1u)) != 0u ||
        max_keys < 1u || topk < 1u || !std::isfinite(scale) ||
        !std::isfinite(residency_bonus) || residency_bonus < 0.0f) {
      return false;
    }
    const auto& qi_a = *reinterpret_cast<array*>(q_idx);
    const auto& w_a = *reinterpret_cast<array*>(weights);
    const auto& ic_a = *reinterpret_cast<array*>(index_cache);
    const auto& pos_a = *reinterpret_cast<array*>(q_positions);
    const auto& rb_a = *reinterpret_cast<array*>(res_bits);

    const bool idx_is_fp8 = (ic_a.dtype() == uint8);
    if (!idx_is_fp8 && ic_a.dtype() != bfloat16) {
      return false;
    }
    const bool valid_ic_shape =
        (ic_a.ndim() == 2 && ic_a.shape(0) >= 1 && ic_a.shape(1) == 128) ||
        (ic_a.ndim() == 3 && ic_a.shape(0) == 1 && ic_a.shape(1) >= 1 &&
         ic_a.shape(2) == 128);
    if (qi_a.ndim() != 3 || qi_a.dtype() != bfloat16 || qi_a.shape(0) < 1 ||
        qi_a.shape(1) < 1 || qi_a.shape(2) != 128 || w_a.ndim() != 2 ||
        !is_bf16_or_f32(w_a.dtype()) || w_a.shape(0) != qi_a.shape(0) ||
        w_a.shape(1) != qi_a.shape(1) || !valid_ic_shape ||
        pos_a.ndim() != 1 || pos_a.dtype() != int32 ||
        pos_a.shape(0) != qi_a.shape(0) || rb_a.ndim() != 1 ||
        (rb_a.dtype() != uint32 && rb_a.dtype() != int32) ||
        rb_a.shape(0) < 1) {
      return false;
    }
    if (idx_is_fp8 && !index_scales) {
      return false;
    }
    if (!idx_is_fp8 && index_scales != nullptr) {
      return false;
    }

    const int max_tokens = (ic_a.ndim() == 2) ? ic_a.shape(0) : ic_a.shape(1);
    std::vector<array> prim_inputs{qi_a, w_a, ic_a, pos_a, rb_a};
    if (idx_is_fp8) {
      const auto& is_a = *reinterpret_cast<array*>(index_scales);
      const bool valid_is_shape =
          (is_a.ndim() == 1 && is_a.shape(0) == max_tokens) ||
          (is_a.ndim() == 2 && is_a.shape(0) == max_tokens &&
           is_a.shape(1) == 1) ||
          (is_a.ndim() == 2 && is_a.shape(0) == 1 &&
           is_a.shape(1) == max_tokens) ||
          (is_a.ndim() == 3 && is_a.shape(0) == 1 &&
           is_a.shape(1) == max_tokens && is_a.shape(2) == 1);
      if (is_a.dtype() != uint8 || !valid_is_shape) {
        return false;
      }
      prim_inputs.push_back(is_a);
    }

    auto stream = default_stream(Device::gpu);
    auto prim = std::make_shared<NemochonkDsaIndexerDualTopkCuda>(
        stream, block_size, max_keys, topk, scale, fp8_round_q,
        residency_bonus, idx_is_fp8);
    Shape out_shape{qi_a.shape(0), static_cast<int>(topk)};
    auto res = array::make_arrays(
        {out_shape, out_shape},
        {int32, int32},
        prim,
        std::move(prim_inputs));
    auto o_res = std::make_unique<array>(std::move(res[0]));
    auto o_next = std::make_unique<array>(std::move(res[1]));
    *out_sel_res = reinterpret_cast<mlx_array*>(o_res.release());
    *out_sel_next = reinterpret_cast<mlx_array*>(o_next.release());
    return true;
  } catch (const std::exception& e) {
    std::cerr << "mlx_nemochonk_dsa_indexer_dual_topk_linear_cuda: " << e.what()
              << std::endl;
    return false;
  } catch (...) {
    return false;
  }
}

extern "C" bool mlx_nemochonk_dsa_paged_mqa_prefill_sparse_lse_cuda(
    mlx_array* q,
    mlx_array* key_cache,
    mlx_array* value_cache,
    mlx_array* k_scales,
    mlx_array* v_scales,
    mlx_array* block_tables,
    mlx_array* q_seq_ids,
    mlx_array* q_positions,
    mlx_array* topk_indices,
    float sm_scale,
    uint32_t kv_fmt,
    uint32_t max_seq_len_hint,
    mlx_array** out,
    mlx_array** out_m,
    mlx_array** out_l) {
  if (out) *out = nullptr;
  if (out_m) *out_m = nullptr;
  if (out_l) *out_l = nullptr;
  try {
    using namespace mlx::core;
    using namespace mlx_node::nemochonk_cuda;
    if (!cuda_gpu_active() || !q || !key_cache || !value_cache ||
        !block_tables || !q_seq_ids || !q_positions || !topk_indices ||
        !out || !out_m || !out_l || !std::isfinite(sm_scale) || kv_fmt > 2u) {
      return false;
    }
    const bool has_scales = (kv_fmt != 0u);
    if (has_scales && (!k_scales || !v_scales)) {
      return false;
    }

    const auto& q_a = *reinterpret_cast<array*>(q);
    const auto& kc_a = *reinterpret_cast<array*>(key_cache);
    const auto& vc_a = *reinterpret_cast<array*>(value_cache);
    const auto& bt_a = *reinterpret_cast<array*>(block_tables);
    const auto& sid_a = *reinterpret_cast<array*>(q_seq_ids);
    const auto& pos_a = *reinterpret_cast<array*>(q_positions);
    const auto& tk_a = *reinterpret_cast<array*>(topk_indices);

    const Dtype kv_dt =
        (kv_fmt == 0u) ? bfloat16 : ((kv_fmt == 1u) ? int8 : uint8);
    if (q_a.ndim() != 3 || q_a.dtype() != bfloat16 || q_a.shape(0) < 1 ||
        q_a.shape(1) < 1 || q_a.shape(2) != 256 || kc_a.ndim() != 4 ||
        kc_a.dtype() != kv_dt || vc_a.dtype() != kv_dt ||
        kc_a.shape() != vc_a.shape() || kc_a.shape(0) < 1 ||
        kc_a.shape(1) != 1 || kc_a.shape(2) < 1 || kc_a.shape(3) != 256 ||
        bt_a.ndim() != 2 || bt_a.dtype() != int32 || bt_a.shape(0) < 1 ||
        bt_a.shape(1) < 1 || sid_a.ndim() != 1 || sid_a.dtype() != int32 ||
        sid_a.shape(0) != q_a.shape(0) || pos_a.ndim() != 1 ||
        pos_a.dtype() != int32 || pos_a.shape(0) != q_a.shape(0) ||
        tk_a.ndim() != 2 || tk_a.dtype() != int32 ||
        tk_a.shape(0) != q_a.shape(0) || tk_a.shape(1) < 1) {
      return false;
    }

    std::vector<array> in{q_a, kc_a, vc_a, bt_a, sid_a, pos_a};
    if (kv_fmt == 1u) {
      const auto& ks_a = *reinterpret_cast<array*>(k_scales);
      const auto& vs_a = *reinterpret_cast<array*>(v_scales);
      if (ks_a.dtype() != float32 || vs_a.dtype() != float32 ||
          ks_a.shape() != vs_a.shape() ||
          ks_a.size() !=
              static_cast<size_t>(kc_a.shape(0)) *
                  static_cast<size_t>(kc_a.shape(2))) {
        return false;
      }
      in.push_back(ks_a);
      in.push_back(vs_a);
    } else if (kv_fmt == 2u) {
      const auto& ks_a = *reinterpret_cast<array*>(k_scales);
      const auto& vs_a = *reinterpret_cast<array*>(v_scales);
      if (ks_a.dtype() != uint8 || vs_a.dtype() != uint8 ||
          ks_a.shape() != vs_a.shape() ||
          ks_a.size() !=
              static_cast<size_t>(kc_a.shape(0)) *
                  static_cast<size_t>(kc_a.shape(2)) * 2u) {
        return false;
      }
      in.push_back(ks_a);
      in.push_back(vs_a);
    }
    in.push_back(tk_a);

    auto stream = default_stream(Device::gpu);
    auto prim = std::make_shared<NemochonkDsaPagedMqaPrefillLseCuda>(
        stream, sm_scale, kv_fmt, max_seq_len_hint);
    Shape ml_shape{q_a.shape(0), q_a.shape(1)};
    auto res = array::make_arrays(
        {q_a.shape(), ml_shape, ml_shape},
        {float32, float32, float32},
        prim,
        std::move(in));
    auto o_out = std::make_unique<array>(std::move(res[0]));
    auto o_m = std::make_unique<array>(std::move(res[1]));
    auto o_l = std::make_unique<array>(std::move(res[2]));
    *out = reinterpret_cast<mlx_array*>(o_out.release());
    *out_m = reinterpret_cast<mlx_array*>(o_m.release());
    *out_l = reinterpret_cast<mlx_array*>(o_l.release());
    return true;
  } catch (const std::exception& e) {
    std::cerr << "mlx_nemochonk_dsa_paged_mqa_prefill_sparse_lse_cuda: "
              << e.what() << std::endl;
    return false;
  } catch (...) {
    return false;
  }
}

extern "C" bool mlx_nemochonk_dsa_flat_overlay_indexer_topk_lanes_cuda(
    mlx_array* q_idx,
    mlx_array* weights,
    mlx_array* const* k_base_ptrs,
    mlx_array* const* ks_base_ptrs,
    mlx_array* const* ov_k_steps,
    mlx_array* const* ov_ks_steps,
    const int32_t* base_lens,
    int32_t ov_len,
    int32_t num_lanes,
    int32_t topk,
    bool is_fp8,
    mlx_array** out_indices) {
  if (out_indices) *out_indices = nullptr;
  try {
    using namespace mlx::core;
    using namespace mlx_node::nemochonk_cuda;
    if (!cuda_gpu_active() || !q_idx || !weights || !base_lens || !out_indices ||
        num_lanes < 1 || ov_len < 0 || ov_len > 8 || topk < 1) {
      return false;
    }
    const auto& qi_a = *reinterpret_cast<array*>(q_idx);
    const auto& w_a = *reinterpret_cast<array*>(weights);
    if (qi_a.ndim() != 3 || qi_a.dtype() != bfloat16 ||
        qi_a.shape(0) != num_lanes || qi_a.shape(1) < 1 ||
        qi_a.shape(2) != 128 || w_a.ndim() != 2 ||
        !is_bf16_or_f32(w_a.dtype()) || w_a.shape(0) != num_lanes ||
        w_a.shape(1) != qi_a.shape(1)) {
      return false;
    }

    const Dtype k_dt = is_fp8 ? uint8 : bfloat16;
    const uint32_t B = static_cast<uint32_t>(num_lanes);
    const uint32_t ov_u = static_cast<uint32_t>(ov_len);

    std::vector<uint32_t> blens(B);
    uint32_t num_nonempty_base = 0u;
    for (uint32_t i = 0u; i < B; ++i) {
      if (base_lens[i] < 0) {
        return false;
      }
      blens[i] = static_cast<uint32_t>(base_lens[i]);
      if (blens[i] > 0u) {
        ++num_nonempty_base;
      }
    }
    if (num_nonempty_base > 0u && !k_base_ptrs) {
      return false;
    }
    if (is_fp8 && num_nonempty_base > 0u && !ks_base_ptrs) {
      return false;
    }
    if (ov_u > 0u && !ov_k_steps) {
      return false;
    }
    if (is_fp8 && ov_u > 0u && !ov_ks_steps) {
      return false;
    }

    std::vector<array> prim_inputs;
    prim_inputs.reserve(
        2u + num_nonempty_base * (is_fp8 ? 2u : 1u) + ov_u * (is_fp8 ? 2u : 1u));
    prim_inputs.push_back(qi_a);
    prim_inputs.push_back(w_a);

    for (uint32_t i = 0u; i < B; ++i) {
      if (blens[i] == 0u) continue;
      if (!k_base_ptrs[i]) return false;
      const auto& kb = *reinterpret_cast<array*>(k_base_ptrs[i]);
      const bool valid_kb =
          (kb.ndim() == 2 && kb.shape(0) >= base_lens[i] && kb.shape(1) == 128) ||
          (kb.ndim() == 3 && kb.shape(0) == 1 && kb.shape(1) >= base_lens[i] &&
           kb.shape(2) == 128);
      if (kb.dtype() != k_dt || !valid_kb) {
        return false;
      }
      prim_inputs.push_back(kb);
    }
    if (is_fp8) {
      for (uint32_t i = 0u; i < B; ++i) {
        if (blens[i] == 0u) continue;
        if (!ks_base_ptrs[i]) return false;
        const auto& ksb = *reinterpret_cast<array*>(ks_base_ptrs[i]);
        const bool valid_ksb =
            (ksb.ndim() == 1 && ksb.shape(0) >= base_lens[i]) ||
            (ksb.ndim() == 2 && ksb.shape(0) >= base_lens[i] &&
             ksb.shape(1) == 1) ||
            (ksb.ndim() == 2 && ksb.shape(0) == 1 &&
             ksb.shape(1) >= base_lens[i]) ||
            (ksb.ndim() == 3 && ksb.shape(0) == 1 &&
             ksb.shape(1) >= base_lens[i] && ksb.shape(2) == 1);
        if (ksb.dtype() != uint8 || !valid_ksb) {
          return false;
        }
        prim_inputs.push_back(ksb);
      }
    }
    for (uint32_t s = 0u; s < ov_u; ++s) {
      if (!ov_k_steps[s]) return false;
      const auto& ovk = *reinterpret_cast<array*>(ov_k_steps[s]);
      const bool valid_ovk =
          (ovk.ndim() == 2 && ovk.shape(0) == num_lanes && ovk.shape(1) == 128) ||
          (ovk.ndim() == 3 && ovk.shape(0) == num_lanes && ovk.shape(1) == 1 &&
           ovk.shape(2) == 128);
      if (ovk.dtype() != k_dt || !valid_ovk) {
        return false;
      }
      prim_inputs.push_back(ovk);
    }
    if (is_fp8) {
      for (uint32_t s = 0u; s < ov_u; ++s) {
        if (!ov_ks_steps[s]) return false;
        const auto& ovks = *reinterpret_cast<array*>(ov_ks_steps[s]);
        const bool valid_ovks =
            (ovks.ndim() == 1 && ovks.shape(0) == num_lanes) ||
            (ovks.ndim() == 2 && ovks.shape(0) == num_lanes &&
             ovks.shape(1) == 1) ||
            (ovks.ndim() == 3 && ovks.shape(0) == num_lanes &&
             ovks.shape(1) == 1 && ovks.shape(2) == 1);
        if (ovks.dtype() != uint8 || !valid_ovks) {
          return false;
        }
        prim_inputs.push_back(ovks);
      }
    }

    auto stream = default_stream(Device::gpu);
    auto prim = std::make_shared<NemochonkDsaFlatOverlayIndexerTopkLanesCuda>(
        stream, B, ov_u, static_cast<uint32_t>(topk), is_fp8, std::move(blens));
    auto res = array::make_arrays(
        {Shape{num_lanes, topk}}, {int32}, prim, std::move(prim_inputs));
    *out_indices = reinterpret_cast<mlx_array*>(new array(std::move(res[0])));
    return true;
  } catch (const std::exception& e) {
    std::cerr << "mlx_nemochonk_dsa_flat_overlay_indexer_topk_lanes_cuda: "
              << e.what() << std::endl;
    return false;
  } catch (...) {
    return false;
  }
}

extern "C" bool mlx_nemochonk_dsa_flat_overlay_mqa_lanes_cuda(
    mlx_array* q,
    mlx_array* const* k_base_ptrs,
    mlx_array* const* v_base_ptrs,
    mlx_array* const* ov_k_steps,
    mlx_array* const* ov_v_steps,
    mlx_array* topk_indices,
    const int32_t* base_lens,
    int32_t ov_len,
    int32_t num_lanes,
    int32_t topk,
    float scale,
    mlx_array** out) {
  if (out) *out = nullptr;
  try {
    using namespace mlx::core;
    using namespace mlx_node::nemochonk_cuda;
    if (!cuda_gpu_active() || !q || !base_lens || !out || num_lanes < 1 ||
        ov_len < 0 || ov_len > 8 || topk < 0 || !std::isfinite(scale)) {
      return false;
    }
    const auto& q_a = *reinterpret_cast<array*>(q);
    if (q_a.ndim() != 3 || q_a.dtype() != bfloat16 ||
        q_a.shape(0) != num_lanes || q_a.shape(1) < 1 || q_a.shape(2) != 256) {
      return false;
    }

    const uint32_t B = static_cast<uint32_t>(num_lanes);
    const uint32_t ov_u = static_cast<uint32_t>(ov_len);
    const bool has_topk = (topk_indices != nullptr);
    if (has_topk && topk < 1) {
      return false;
    }

    std::vector<uint32_t> blens(B);
    uint32_t num_nonempty_base = 0u;
    for (uint32_t i = 0u; i < B; ++i) {
      if (base_lens[i] < 0) {
        return false;
      }
      blens[i] = static_cast<uint32_t>(base_lens[i]);
      if (blens[i] > 0u) {
        ++num_nonempty_base;
      }
    }
    if (num_nonempty_base > 0u && (!k_base_ptrs || !v_base_ptrs)) {
      return false;
    }
    if (ov_u > 0u && (!ov_k_steps || !ov_v_steps)) {
      return false;
    }

    std::vector<array> prim_inputs;
    prim_inputs.reserve(1u + num_nonempty_base * 2u + ov_u * 2u + (has_topk ? 1u : 0u));
    prim_inputs.push_back(q_a);

    for (uint32_t i = 0u; i < B; ++i) {
      if (blens[i] == 0u) continue;
      if (!k_base_ptrs[i] || !v_base_ptrs[i]) return false;
      const auto& kb = *reinterpret_cast<array*>(k_base_ptrs[i]);
      const auto& vb = *reinterpret_cast<array*>(v_base_ptrs[i]);
      if (kb.ndim() != 2 || kb.dtype() != bfloat16 ||
          kb.shape(0) < base_lens[i] || kb.shape(1) != 256 ||
          vb.ndim() != 2 || vb.dtype() != bfloat16 ||
          vb.shape(0) < base_lens[i] || vb.shape(1) != 256) {
        return false;
      }
      prim_inputs.push_back(kb);
      prim_inputs.push_back(vb);
    }
    for (uint32_t s = 0u; s < ov_u; ++s) {
      if (!ov_k_steps[s] || !ov_v_steps[s]) return false;
      const auto& ovk = *reinterpret_cast<array*>(ov_k_steps[s]);
      const auto& ovv = *reinterpret_cast<array*>(ov_v_steps[s]);
      const bool valid_ovk =
          (ovk.ndim() == 2 && ovk.shape(0) == num_lanes && ovk.shape(1) == 256) ||
          (ovk.ndim() == 3 && ovk.shape(0) == num_lanes && ovk.shape(1) == 1 &&
           ovk.shape(2) == 256);
      const bool valid_ovv =
          (ovv.ndim() == 2 && ovv.shape(0) == num_lanes && ovv.shape(1) == 256) ||
          (ovv.ndim() == 3 && ovv.shape(0) == num_lanes && ovv.shape(1) == 1 &&
           ovv.shape(2) == 256);
      if (ovk.dtype() != bfloat16 || !valid_ovk || ovv.dtype() != bfloat16 ||
          !valid_ovv) {
        return false;
      }
      prim_inputs.push_back(ovk);
      prim_inputs.push_back(ovv);
    }
    if (has_topk) {
      const auto& tk_a = *reinterpret_cast<array*>(topk_indices);
      if (tk_a.ndim() != 2 || tk_a.dtype() != int32 ||
          tk_a.shape(0) != num_lanes || tk_a.shape(1) != topk) {
        return false;
      }
      prim_inputs.push_back(tk_a);
    }

    auto stream = default_stream(Device::gpu);
    auto prim = std::make_shared<NemochonkDsaFlatOverlayMqaLanesCuda>(
        stream, B, ov_u, static_cast<uint32_t>(topk), scale, has_topk,
        std::move(blens));
    auto res = array::make_arrays(
        {q_a.shape()}, {bfloat16}, prim, std::move(prim_inputs));
    *out = reinterpret_cast<mlx_array*>(new array(std::move(res[0])));
    return true;
  } catch (const std::exception& e) {
    std::cerr << "mlx_nemochonk_dsa_flat_overlay_mqa_lanes_cuda: " << e.what()
              << std::endl;
    return false;
  } catch (...) {
    return false;
  }
}

#else

extern "C" bool mlx_nemochonk_dsa_kv_index_store_decoupled_cuda(
    mlx_array* k,
    mlx_array* v,
    mlx_array* k_idx,
    mlx_array* kv_slot_mapping,
    mlx_array* idx_slot_mapping,
    mlx_array* key_cache,
    mlx_array* value_cache,
    mlx_array* k_scales,
    mlx_array* v_scales,
    mlx_array* index_cache,
    mlx_array* index_scales,
    uint32_t kv_fmt,
    bool fp8_round_idx,
    mlx_array** out_key_cache,
    mlx_array** out_value_cache,
    mlx_array** out_k_scales,
    mlx_array** out_v_scales,
    mlx_array** out_index_cache,
    mlx_array** out_index_scales) {
  if (out_key_cache) *out_key_cache = nullptr;
  if (out_value_cache) *out_value_cache = nullptr;
  if (out_k_scales) *out_k_scales = nullptr;
  if (out_v_scales) *out_v_scales = nullptr;
  if (out_index_cache) *out_index_cache = nullptr;
  if (out_index_scales) *out_index_scales = nullptr;
  (void)k; (void)v; (void)k_idx; (void)kv_slot_mapping; (void)idx_slot_mapping;
  (void)key_cache; (void)value_cache; (void)k_scales; (void)v_scales;
  (void)index_cache; (void)index_scales; (void)kv_fmt; (void)fp8_round_idx;
  return false;
}

extern "C" mlx_array* mlx_nemochonk_dsa_indexer_topk_linear_cuda(
    mlx_array* q_idx,
    mlx_array* weights,
    mlx_array* index_cache,
    mlx_array* index_scales,
    mlx_array* q_positions,
    uint32_t topk,
    float scale,
    bool fp8_round_q,
    uint32_t max_seq_len_hint) {
  (void)q_idx; (void)weights; (void)index_cache; (void)index_scales;
  (void)q_positions; (void)topk; (void)scale; (void)fp8_round_q;
  (void)max_seq_len_hint;
  return nullptr;
}

extern "C" bool mlx_nemochonk_dsa_indexer_dual_topk_linear_cuda(
    mlx_array* q_idx,
    mlx_array* weights,
    mlx_array* index_cache,
    mlx_array* index_scales,
    mlx_array* q_positions,
    mlx_array* res_bits,
    uint32_t block_size,
    uint32_t max_keys,
    uint32_t topk,
    float scale,
    bool fp8_round_q,
    float residency_bonus,
    mlx_array** out_sel_res,
    mlx_array** out_sel_next) {
  if (out_sel_res) *out_sel_res = nullptr;
  if (out_sel_next) *out_sel_next = nullptr;
  (void)q_idx; (void)weights; (void)index_cache; (void)index_scales;
  (void)q_positions; (void)res_bits; (void)block_size; (void)max_keys;
  (void)topk; (void)scale; (void)fp8_round_q; (void)residency_bonus;
  return false;
}

extern "C" bool mlx_nemochonk_dsa_paged_mqa_prefill_sparse_lse_cuda(
    mlx_array* q,
    mlx_array* key_cache,
    mlx_array* value_cache,
    mlx_array* k_scales,
    mlx_array* v_scales,
    mlx_array* block_tables,
    mlx_array* q_seq_ids,
    mlx_array* q_positions,
    mlx_array* topk_indices,
    float sm_scale,
    uint32_t kv_fmt,
    uint32_t max_seq_len_hint,
    mlx_array** out,
    mlx_array** out_m,
    mlx_array** out_l) {
  if (out) *out = nullptr;
  if (out_m) *out_m = nullptr;
  if (out_l) *out_l = nullptr;
  (void)q; (void)key_cache; (void)value_cache; (void)k_scales; (void)v_scales;
  (void)block_tables; (void)q_seq_ids; (void)q_positions; (void)topk_indices;
  (void)sm_scale; (void)kv_fmt; (void)max_seq_len_hint;
  return false;
}

extern "C" bool mlx_nemochonk_dsa_flat_overlay_indexer_topk_lanes_cuda(
    mlx_array* q_idx,
    mlx_array* weights,
    mlx_array* const* k_base_ptrs,
    mlx_array* const* ks_base_ptrs,
    mlx_array* const* ov_k_steps,
    mlx_array* const* ov_ks_steps,
    const int32_t* base_lens,
    int32_t ov_len,
    int32_t num_lanes,
    int32_t topk,
    bool is_fp8,
    mlx_array** out_indices) {
  if (out_indices) *out_indices = nullptr;
  (void)q_idx; (void)weights; (void)k_base_ptrs; (void)ks_base_ptrs;
  (void)ov_k_steps; (void)ov_ks_steps; (void)base_lens; (void)ov_len;
  (void)num_lanes; (void)topk; (void)is_fp8;
  return false;
}

extern "C" bool mlx_nemochonk_dsa_flat_overlay_mqa_lanes_cuda(
    mlx_array* q,
    mlx_array* const* k_base_ptrs,
    mlx_array* const* v_base_ptrs,
    mlx_array* const* ov_k_steps,
    mlx_array* const* ov_v_steps,
    mlx_array* topk_indices,
    const int32_t* base_lens,
    int32_t ov_len,
    int32_t num_lanes,
    int32_t topk,
    float scale,
    mlx_array** out) {
  if (out) *out = nullptr;
  (void)q; (void)k_base_ptrs; (void)v_base_ptrs; (void)ov_k_steps;
  (void)ov_v_steps; (void)topk_indices; (void)base_lens; (void)ov_len;
  (void)num_lanes; (void)topk; (void)scale;
  return false;
}

#endif  // MLX_NODE_CUDA_ENABLED
