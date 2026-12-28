// MLX `Custom` primitives and C FFI wrappers for Mistral 5 / NemoChonk AOT Metal kernels
// (`src/metal/nemochonk/*.metal`, compiled into `paged_attn.metallib`).

#include "mlx_common.h"
#include "mlx/allocator.h"
#include "mlx/primitives.h"

#ifdef MLX_NODE_METAL_ENABLED
#include "mlx/backend/gpu/copy.h"
#include "mlx/backend/metal/device.h"
#include "mlx/fast_primitives.h"
#include "mlx_metal_helpers.h"
#include "mlx_paged_metallib.h"
#include "nemochonk/nemochonk_abi.h"
#elif defined(MLX_NODE_CUDA_ENABLED)
#include "cuda/nemochonk/common.h"
#include <thread>
#endif

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <typeinfo>
#include <unordered_map>
#include <utility>
#include <vector>

namespace {

#ifdef MLX_NODE_METAL_ENABLED

using mlx::core::array;
using mlx::core::Dtype;
using mlx::core::Shape;
using mlx::core::Stream;
using mlx::core::Strides;

enum class NcKernel : uint8_t {
  WideReadNorm = 0,
  WideDualReadNorm,
  WideWrite,
  WideWriteReadNorm,
  WideWriteDualReadNorm,
  GdpDecodeVsplit4,
  GdpDecodeLanesVsplit4,
  GdpDecodeBatch,
  GdpVerifyDeferred,
  GdpVerifyDeferredLanes,
  GdpReplayCommit,
  GdpReplayCommitLanes,
  GdpPrefillConvPrep,
  GdpPrefillScan,
  GdpPrefillWyScanNax,
  GdpPrefillGateNorm,
  DsaKvIndexStore,
  DsaIndexerFp8RoundQ,
  DsaIndexerScore,
  DsaIndexerScoreNax,
  DsaIndexerScoreNaxQ4,
  DsaIndexerSelectRadix11,
  DsaIndexerSelectRadix11Part,
  DsaIndexerSelectRadix11Merge,
  DsaPagedMqaSplitkBf16,
  DsaPagedMqaSplitkI8,
  DsaPagedMqaReduce,
  DsaPagedMqaPrefillDenseNaxBf16,
  DsaPagedMqaPrefillDenseNaxBf16Direct,
  DsaPagedMqaPrefillDenseNaxI8,
  DsaPagedMqaPrefillSparseNaxBf16,
  DsaPagedMqaPrefillSparseNaxI8,
  DsaFlatOverlayMqaSplitk,
  ClampedRelu2,
  MoeRouter,
  Mxfp4MoeW1ActR4,
  Mxfp4MoeW2CombineNormT1,
  Mxfp4MoeW2Combine,
  Mxfp4MoeNorm,
  MoeGroupPlan,
  Mxfp4MoeGroupedW1Act,
  Mxfp4MoeGroupedW2,
  Mxfp4MoeCombineNorm,
  MoePrefillPlan,
  MoePrefillGather,
  Mxfp4MoePrefillNaxW1ActBm64,
  Mxfp4MoePrefillNaxW1ActBm32,
  Mxfp4MoePrefillNaxW2Bm64,
  Mxfp4MoePrefillNaxW2Bm32,
  Mxfp4MoeCombineNormSorted,
  Mxfp8PackWithScale,
  Mxfp8Quantize,
  Mxfp4Quantize,
  Bf16LinearM1,
  Bf16LinearSimd,
  Bf16LinearNax,
  Bf16LinearSplit2M1,
  Bf16LinearSplit2Simd,
  Bf16LinearSplit2NaxM32,
  Bf16LinearSplit2NaxBm64,
  LmHeadF32M1,
  LmHeadF32Simd,
  LmHeadF32Nax,
  LmHeadArgmaxS1M1,
  LmHeadArgmaxS1Simd,
  LmHeadArgmaxS1Nax,
  Mxfp8LmHeadArgmaxS1,
  Mxfp4LmHeadArgmaxS1,
  Mxfp4LmHeadTopk16S1,
  Mxfp4LmHeadTopk16S2,
  SparseTopk16Sample,
  Mxfp8LinearM1,
  Mxfp8Linear,
  Mxfp8LinearNaxBm16,
  Mxfp8LinearNaxBm32,
  Mxfp8LinearNaxBm64,
  LmHeadArgmaxS2,
  Count,
};

struct NcPipeEntry {
  MTL::ComputePipelineState* pipe = nullptr;
  uint32_t max_tg_threads = 0u;
  uint32_t simd_width = 0u;
  bool initialized = false;
};

const char* nc_kernel_symbol(NcKernel k) {
  switch (k) {
    case NcKernel::WideReadNorm:
      return "nemochonk_wide_read_norm";
    case NcKernel::WideDualReadNorm:
      return "nemochonk_wide_dual_read_norm";
    case NcKernel::WideWrite:
      return "nemochonk_wide_write";
    case NcKernel::WideWriteReadNorm:
      return "nemochonk_wide_write_read_norm";
    case NcKernel::WideWriteDualReadNorm:
      return "nemochonk_wide_write_dual_read_norm";
    case NcKernel::GdpDecodeVsplit4:
      return "nemochonk_gdp_decode_vsplit4";
    case NcKernel::GdpDecodeLanesVsplit4:
      return "nemochonk_gdp_decode_lanes_vsplit4";
    case NcKernel::GdpDecodeBatch:
      return "nemochonk_gdp_decode_batch";
    case NcKernel::GdpVerifyDeferred:
      return "nemochonk_gdp_verify_deferred";
    case NcKernel::GdpVerifyDeferredLanes:
      return "nemochonk_gdp_verify_deferred_lanes";
    case NcKernel::GdpReplayCommit:
      return "nemochonk_gdp_replay_commit";
    case NcKernel::GdpReplayCommitLanes:
      return "nemochonk_gdp_replay_commit_lanes";
    case NcKernel::GdpPrefillConvPrep:
      return "nemochonk_gdp_prefill_conv_prep";
    case NcKernel::GdpPrefillScan:
      return "nemochonk_gdp_prefill_scan";
    case NcKernel::GdpPrefillWyScanNax:
      return "nemochonk_gdp_prefill_wy_scan_nax";
    case NcKernel::GdpPrefillGateNorm:
      return "nemochonk_gdp_prefill_gate_norm";
    case NcKernel::DsaKvIndexStore:
      return "nemochonk_dsa_kv_index_store";
    case NcKernel::DsaIndexerFp8RoundQ:
      return "nemochonk_dsa_indexer_fp8_round_q";
    case NcKernel::DsaIndexerScore:
      return "nemochonk_dsa_indexer_score";
    case NcKernel::DsaIndexerScoreNax:
      return "nemochonk_dsa_indexer_score_nax";
    case NcKernel::DsaIndexerScoreNaxQ4:
      return "nemochonk_dsa_indexer_score_nax_q4";
    case NcKernel::DsaIndexerSelectRadix11:
      return "nemochonk_dsa_indexer_select_radix11";
    case NcKernel::DsaIndexerSelectRadix11Part:
      return "nemochonk_dsa_indexer_select_radix11_part";
    case NcKernel::DsaIndexerSelectRadix11Merge:
      return "nemochonk_dsa_indexer_select_radix11_merge";
    case NcKernel::DsaPagedMqaSplitkBf16:
      return "nemochonk_dsa_paged_mqa_splitk_bf16";
    case NcKernel::DsaPagedMqaSplitkI8:
      return "nemochonk_dsa_paged_mqa_splitk_i8";
    case NcKernel::DsaPagedMqaReduce:
      return "nemochonk_dsa_paged_mqa_reduce";
    case NcKernel::DsaPagedMqaPrefillDenseNaxBf16:
      return "nemochonk_dsa_paged_mqa_prefill_dense_nax_bf16";
    case NcKernel::DsaPagedMqaPrefillDenseNaxBf16Direct:
      return "nemochonk_dsa_paged_mqa_prefill_dense_nax_bf16_direct";
    case NcKernel::DsaPagedMqaPrefillDenseNaxI8:
      return "nemochonk_dsa_paged_mqa_prefill_dense_nax_i8";
    case NcKernel::DsaPagedMqaPrefillSparseNaxBf16:
      return "nemochonk_dsa_paged_mqa_prefill_sparse_nax_bf16";
    case NcKernel::DsaPagedMqaPrefillSparseNaxI8:
      return "nemochonk_dsa_paged_mqa_prefill_sparse_nax_i8";
    case NcKernel::DsaFlatOverlayMqaSplitk:
      return "nemochonk_dsa_flat_overlay_mqa_splitk";
    case NcKernel::ClampedRelu2:
      return "nemochonk_clamped_relu2";
    case NcKernel::MoeRouter:
      return "nemochonk_moe_router";
    case NcKernel::Mxfp4MoeW1ActR4:
      return "nemochonk_mxfp4_moe_w1_act_r4_v2";
    case NcKernel::Mxfp4MoeW2CombineNormT1:
      return "nemochonk_mxfp4_moe_w2_combine_norm_t1_v2";
    case NcKernel::Mxfp4MoeW2Combine:
      return "nemochonk_mxfp4_moe_w2_combine";
    case NcKernel::Mxfp4MoeNorm:
      return "nemochonk_mxfp4_moe_norm";
    case NcKernel::MoeGroupPlan:
      return "nemochonk_moe_group_plan";
    case NcKernel::Mxfp4MoeGroupedW1Act:
      return "nemochonk_mxfp4_moe_grouped_w1_act";
    case NcKernel::Mxfp4MoeGroupedW2:
      return "nemochonk_mxfp4_moe_grouped_w2";
    case NcKernel::Mxfp4MoeCombineNorm:
      return "nemochonk_mxfp4_moe_combine_norm";
    case NcKernel::MoePrefillPlan:
      return "nemochonk_moe_prefill_plan";
    case NcKernel::MoePrefillGather:
      return "nemochonk_moe_prefill_gather";
    case NcKernel::Mxfp4MoePrefillNaxW1ActBm64:
      return "nemochonk_mxfp4_moe_prefill_nax_w1_act_bm64";
    case NcKernel::Mxfp4MoePrefillNaxW1ActBm32:
      return "nemochonk_mxfp4_moe_prefill_nax_w1_act_bm32";
    case NcKernel::Mxfp4MoePrefillNaxW2Bm64:
      return "nemochonk_mxfp4_moe_prefill_nax_w2_bm64";
    case NcKernel::Mxfp4MoePrefillNaxW2Bm32:
      return "nemochonk_mxfp4_moe_prefill_nax_w2_bm32";
    case NcKernel::Mxfp4MoeCombineNormSorted:
      return "nemochonk_mxfp4_moe_combine_norm_sorted";
    case NcKernel::Mxfp8PackWithScale:
      return "nemochonk_mxfp8_pack_with_scale";
    case NcKernel::Mxfp8Quantize:
      return "nemochonk_mxfp8_quantize";
    case NcKernel::Mxfp4Quantize:
      return "nemochonk_mxfp4_quantize";
    case NcKernel::Bf16LinearM1:
      return "nemochonk_bf16_linear_m1";
    case NcKernel::Bf16LinearSimd:
      return "nemochonk_bf16_linear_simd";
    case NcKernel::Bf16LinearNax:
      return "nemochonk_bf16_linear_nax";
    case NcKernel::Bf16LinearSplit2M1:
      return "nemochonk_bf16_linear_split2_m1";
    case NcKernel::Bf16LinearSplit2Simd:
      return "nemochonk_bf16_linear_split2_simd";
    case NcKernel::Bf16LinearSplit2NaxM32:
      return "nemochonk_bf16_linear_split2_nax_m32";
    case NcKernel::Bf16LinearSplit2NaxBm64:
      return "nemochonk_bf16_linear_split2_nax_bm64";
    case NcKernel::LmHeadF32M1:
      return "nemochonk_lm_head_f32_m1";
    case NcKernel::LmHeadF32Simd:
      return "nemochonk_lm_head_f32_simd";
    case NcKernel::LmHeadF32Nax:
      return "nemochonk_lm_head_f32_nax";
    case NcKernel::LmHeadArgmaxS1M1:
      return "nemochonk_lm_head_argmax_s1_m1";
    case NcKernel::LmHeadArgmaxS1Simd:
      return "nemochonk_lm_head_argmax_s1_simd";
    case NcKernel::LmHeadArgmaxS1Nax:
      return "nemochonk_lm_head_argmax_s1_nax";
    case NcKernel::Mxfp8LmHeadArgmaxS1:
      return "nemochonk_mxfp8_lm_head_argmax_s1";
    case NcKernel::Mxfp4LmHeadArgmaxS1:
      return "nemochonk_mxfp4_lm_head_argmax_s1";
    case NcKernel::Mxfp4LmHeadTopk16S1:
      return "nemochonk_mxfp4_lm_head_topk16_s1";
    case NcKernel::Mxfp4LmHeadTopk16S2:
      return "nemochonk_mxfp4_lm_head_topk16_s2";
    case NcKernel::SparseTopk16Sample:
      return "nemochonk_sparse_topk16_sample";
    case NcKernel::Mxfp8LinearM1:
      return "nemochonk_mxfp8_linear_m1";
    case NcKernel::Mxfp8Linear:
      return "nemochonk_mxfp8_linear";
    case NcKernel::Mxfp8LinearNaxBm16:
      return "nemochonk_mxfp8_linear_nax_bm16";
    case NcKernel::Mxfp8LinearNaxBm32:
      return "nemochonk_mxfp8_linear_nax_bm32";
    case NcKernel::Mxfp8LinearNaxBm64:
      return "nemochonk_mxfp8_linear_nax_bm64";
    case NcKernel::LmHeadArgmaxS2:
      return "nemochonk_lm_head_argmax_s2";
    case NcKernel::Count:
      return "";
  }
  return "";
}

NcPipeEntry& nc_pipe_slot(mlx::core::metal::Device& d, NcKernel k) {
  static constexpr size_t kCount = static_cast<size_t>(NcKernel::Count);
  thread_local const void* cached_dev = nullptr;
  thread_local std::array<NcPipeEntry, kCount> cache{};
  const void* cur_dev = static_cast<const void*>(d.mtl_device());
  if (cached_dev != cur_dev) {
    cache = {};
    cached_dev = cur_dev;
  }
  return cache[static_cast<size_t>(k)];
}

const NcPipeEntry& get_nc_pipe(mlx::core::metal::Device& d, NcKernel k) {
  auto& entry = nc_pipe_slot(d, k);
  if (!entry.initialized) {
    auto* pipe = mlx::core::fast::paged::get_prebuilt_kernel(
        d, "nemochonk", "nemochonk", nc_kernel_symbol(k));
    entry.pipe = pipe;
    if (pipe) {
      entry.max_tg_threads =
          static_cast<uint32_t>(pipe->maxTotalThreadsPerThreadgroup());
      entry.simd_width = static_cast<uint32_t>(pipe->threadExecutionWidth());
    }
    entry.initialized = true;
  }
  if (!entry.pipe) {
    throw std::runtime_error(
        std::string("[nemochonk] Missing required Metal pipeline: ") + nc_kernel_symbol(k));
  }
  return entry;
}

// Non-throwing lookup for optional NAX / fast-path pipelines. Caches missing
// entries as `nullptr` without poisoning sibling slots or failing valid SIMD paths.
const NcPipeEntry* try_get_nc_pipe_entry(mlx::core::metal::Device& d, NcKernel k) {
  auto& entry = nc_pipe_slot(d, k);
  if (entry.initialized) {
    return entry.pipe ? &entry : nullptr;
  }
  try {
    return &get_nc_pipe(d, k);
  } catch (...) {
    entry.pipe = nullptr;
    entry.max_tg_threads = 0u;
    entry.simd_width = 0u;
    entry.initialized = true;
    return nullptr;
  }
}

MTL::ComputePipelineState* try_get_nc_pipe(mlx::core::metal::Device& d, NcKernel k) {
  const auto* entry = try_get_nc_pipe_entry(d, k);
  return entry ? entry->pipe : nullptr;
}

inline bool metal_gpu_active() {
  return mlx::core::metal::is_available() &&
         mlx::core::default_device() == mlx::core::Device::gpu;
}

inline bool is_bf16_or_f32(Dtype dt) {
  return dt == mlx::core::bfloat16 || dt == mlx::core::float32;
}

inline void bind_resident_input(
    mlx::core::metal::CommandEncoder& enc,
    const array& bound,
    const array& raw,
    int slot) {
  if (bound.buffer().ptr() == raw.buffer().ptr()) {
    enc.set_input_array_with_budget(bound, slot, 0);
  } else {
    enc.set_input_array(bound, slot);
  }
}

inline array make_zero_budget_view(const array& arr) {
  array view(Shape{0}, arr.dtype(), nullptr, {});
  view.copy_shared_buffer(arr, Strides{1}, arr.flags(), /*data_size=*/0, /*offset=*/0);
  return view;
}

inline uint32_t round_up_32(uint32_t x) {
  return (x + 31u) & ~31u;
}

inline uint32_t choose_pow2_threads(uint32_t max_tg, uint32_t target) {
  uint32_t t = 32u;
  while ((t * 2u) <= max_tg && (t * 2u) <= target && (t * 2u) <= 1024u) {
    t *= 2u;
  }
  return t;
}

bool nemochonk_encoder_alive(int stream_index) {
  auto& local = mlx::core::metal::get_command_encoders();
  if (local.find(stream_index) != local.end()) {
    return true;
  }
  auto& global = mlx::core::metal::get_global_command_encoders();
  return global.find(stream_index) != global.end();
}

template <typename Map>
void reap_destroyed_nemochonk_scratch(Map& entries) {
  for (auto it = entries.begin(); it != entries.end();) {
    // A missing encoder has already synchronized in its destructor.
    if (nemochonk_encoder_alive(it->first)) {
      ++it;
    } else {
      it = entries.erase(it);
    }
  }
}

struct NemochonkMoeT1Scratch {
  array h_mid;
  array z_comb;
  array tg_sq_buf;
  array done_cnt;
};

struct NemochonkMoeT1ScratchEntry {
  // Owns `{h_mid, z_comb, tg_sq_buf, done_cnt}` in `owner.inputs()` so
  // `enc.retain_inputs(owner)` pins all four Metal buffers safely without
  // stripping cross-CB fences via `temporaries_`.
  array owner;
};

std::unordered_map<int, NemochonkMoeT1ScratchEntry>& nemochonk_moe_t1_scratch_pool() {
  static thread_local std::unordered_map<int, NemochonkMoeT1ScratchEntry> by_stream;
  return by_stream;
}

constexpr size_t kNemochonkMaxMoeT1ScratchBytes = size_t(4) << 20; // 4 MiB total

// Persistent per-stream scratch arena (`h_mid`, coherent FP32 `z_comb`,
// `tg_sq_buf`, `done_cnt`) for `NemochonkMxfp4MoeDecode` T=1 2-dispatch fast
// path (~84 KiB at D_lat=768, I_exp=4096, top_k=10). All buffers are pinned via
// `enc.retain_inputs(owner)` before encoding; Dispatch 1 (`w1_act_r4`) resets
// `done_cnt[0] = 0u` before Dispatch 2 on every invocation (so an aborted
// command buffer can never poison the counter), and Dispatch 2 also resets it
// via `split_release`.
NemochonkMoeT1Scratch nemochonk_moe_t1_scratch(
    const Stream& s,
    mlx::core::metal::CommandEncoder& enc,
    size_t min_h,
    size_t min_z,
    size_t min_sq) {
  const size_t req_bytes = min_h * sizeof(uint16_t) + min_z * sizeof(float) +
      min_sq * sizeof(float) + sizeof(uint32_t);
  if (req_bytes > kNemochonkMaxMoeT1ScratchBytes) {
    auto mk = [&](size_t n, Dtype dt) {
      array tmp(Shape{static_cast<int>(std::max<size_t>(n, 1u))}, dt, nullptr, {});
      tmp.set_data(mlx::core::allocator::malloc(tmp.nbytes()));
      enc.add_temporary(tmp);
      return tmp;
    };
    return {
        mk(min_h, mlx::core::bfloat16),
        mk(min_z, mlx::core::float32),
        mk(min_sq, mlx::core::float32),
        mk(1u, mlx::core::uint32)};
  }
  auto& by_stream = nemochonk_moe_t1_scratch_pool();
  auto it = by_stream.find(s.index);
  size_t prev_h = 0u;
  size_t prev_z = 0u;
  size_t prev_sq = 0u;
  if (it != by_stream.end()) {
    const auto& slots = it->second.owner.inputs();
    prev_h = slots[0].size();
    prev_z = slots[1].size();
    prev_sq = slots[2].size();
    if (prev_h >= min_h && prev_z >= min_z && prev_sq >= min_sq) {
      enc.retain_inputs(it->second.owner);
      return {slots[0], slots[1], slots[2], slots[3]};
    }
  } else {
    reap_destroyed_nemochonk_scratch(by_stream);
  }
  const size_t alloc_h = std::max({min_h, prev_h, size_t(10u) * 4096u});
  const size_t alloc_z = std::max({min_z, prev_z, size_t(768u)});
  const size_t alloc_sq = std::max({min_sq, prev_sq, size_t(192u)});
  auto mk_persist = [](size_t n, Dtype dt) {
    array buf(Shape{static_cast<int>(n)}, dt, nullptr, {});
    buf.set_data(mlx::core::allocator::malloc(buf.nbytes()));
    return buf;
  };
  array h_mid = mk_persist(alloc_h, mlx::core::bfloat16);
  array z_comb = mk_persist(alloc_z, mlx::core::float32);
  array tg_sq_buf = mk_persist(alloc_sq, mlx::core::float32);
  array done_cnt = mk_persist(1u, mlx::core::uint32);
  array owner(
      Shape{},
      mlx::core::uint8,
      nullptr,
      std::vector<array>{h_mid, z_comb, tg_sq_buf, done_cnt});
  enc.retain_inputs(owner);
  if (it != by_stream.end()) {
    // Previous dispatches on `enc` already pinned the old buffers via
    // `enc.retain_inputs(old_owner)`, so replacing the entry is safe.
    it->second.owner = std::move(owner);
  } else {
    by_stream.emplace(s.index, NemochonkMoeT1ScratchEntry{std::move(owner)});
  }
  return {std::move(h_mid), std::move(z_comb), std::move(tg_sq_buf), std::move(done_cnt)};
}

// ============================================================================
// 1. Wide Residual Primitives
// ============================================================================

class NemochonkWideReadNorm final : public mlx::core::fast::Custom {
 public:
  NemochonkWideReadNorm(Stream s, float eps)
      : Custom(s, [](std::vector<array>) -> std::vector<array> {
          throw std::runtime_error("NemochonkWideReadNorm has no fallback");
        }),
        eps_(eps) {}

  DEFINE_NAME(NemochonkWideReadNorm)

  bool is_equivalent(const mlx::core::Primitive& other) const override {
    if (typeid(*this) != typeid(other)) {
      return false;
    }
    return eps_ == static_cast<const NemochonkWideReadNorm&>(other).eps_;
  }

  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    return {Shape{inputs[0].shape(0), inputs[0].shape(2)}};
  }

  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error("NemochonkWideReadNorm requires Metal");
  }

  std::vector<array> vjp(
      const std::vector<array>&,
      const std::vector<array>&,
      const std::vector<int>&,
      const std::vector<array>&) override {
    throw std::runtime_error("NemochonkWideReadNorm is inference-only");
  }

  void eval_gpu(const std::vector<array>& inputs, std::vector<array>& outputs) override {
    auto& s = stream();
    auto& d = mlx::core::metal::device(s.device);
    auto& enc = mlx::core::metal::get_command_encoder(s);

    std::vector<array> scratch;
    const auto& bound =
        mlx::core::metal_helpers::ensure_aligned_contiguous_ref(inputs, scratch, s, enc);
    outputs[0].set_data(mlx::core::allocator::malloc(outputs[0].nbytes()));

    const uint32_t T = static_cast<uint32_t>(bound[0].shape(0));
    const uint32_t S = static_cast<uint32_t>(bound[0].shape(1));
    const uint32_t D = static_cast<uint32_t>(bound[0].shape(2));
    uint32_t flags = 0u;
    if (bound[0].dtype() == mlx::core::float32) flags |= (1u << 0u);
    if (bound[1].dtype() == mlx::core::float32) flags |= (1u << 1u);
    if (bound[2].dtype() == mlx::core::float32) flags |= (1u << 2u);

    const NemochonkWideReadNormParams params{T, S, D, eps_, flags, 0u, 0u, 0u};
    auto* pipe = get_nc_pipe(d, NcKernel::WideReadNorm).pipe;
    enc.set_compute_pipeline_state(pipe);
    enc.set_input_array(bound[0], 0);
    bind_resident_input(enc, bound[1], inputs[1], 1);
    bind_resident_input(enc, bound[2], inputs[2], 2);
    enc.set_output_array(outputs[0], 3);
    enc.set_bytes(params, 4);
    enc.dispatch_threadgroups(MTL::Size(T, 1, 1), MTL::Size(256, 1, 1));
  }

 private:
  float eps_;
};

class NemochonkWideDualReadNorm final : public mlx::core::fast::Custom {
 public:
  NemochonkWideDualReadNorm(Stream s, float eps)
      : Custom(s, [](std::vector<array>) -> std::vector<array> {
          throw std::runtime_error("NemochonkWideDualReadNorm has no fallback");
        }),
        eps_(eps) {}

  DEFINE_NAME(NemochonkWideDualReadNorm)

  bool is_equivalent(const mlx::core::Primitive& other) const override {
    if (typeid(*this) != typeid(other)) {
      return false;
    }
    return eps_ == static_cast<const NemochonkWideDualReadNorm&>(other).eps_;
  }

  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    Shape out_s{inputs[0].shape(0), inputs[0].shape(2)};
    return {out_s, out_s};
  }

  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error("NemochonkWideDualReadNorm requires Metal");
  }

  std::vector<array> vjp(
      const std::vector<array>&,
      const std::vector<array>&,
      const std::vector<int>&,
      const std::vector<array>&) override {
    throw std::runtime_error("NemochonkWideDualReadNorm is inference-only");
  }

  void eval_gpu(const std::vector<array>& inputs, std::vector<array>& outputs) override {
    auto& s = stream();
    auto& d = mlx::core::metal::device(s.device);
    auto& enc = mlx::core::metal::get_command_encoder(s);

    std::vector<array> scratch;
    const auto& bound =
        mlx::core::metal_helpers::ensure_aligned_contiguous_ref(inputs, scratch, s, enc);
    outputs[0].set_data(mlx::core::allocator::malloc(outputs[0].nbytes()));
    outputs[1].set_data(mlx::core::allocator::malloc(outputs[1].nbytes()));

    const uint32_t T = static_cast<uint32_t>(bound[0].shape(0));
    const uint32_t S = static_cast<uint32_t>(bound[0].shape(1));
    const uint32_t D = static_cast<uint32_t>(bound[0].shape(2));
    uint32_t flags = 0u;
    if (bound[0].dtype() == mlx::core::float32) flags |= (1u << 0u);
    if (bound[1].dtype() == mlx::core::float32) flags |= (1u << 1u);
    if (bound[2].dtype() == mlx::core::float32) flags |= (1u << 2u);
    if (bound[3].dtype() == mlx::core::float32) flags |= (1u << 3u);
    if (bound[4].dtype() == mlx::core::float32) flags |= (1u << 4u);

    const NemochonkWideReadNormParams params{T, S, D, eps_, flags, 0u, 0u, 0u};
    auto* pipe = get_nc_pipe(d, NcKernel::WideDualReadNorm).pipe;
    enc.set_compute_pipeline_state(pipe);
    enc.set_input_array(bound[0], 0);
    bind_resident_input(enc, bound[1], inputs[1], 1);
    bind_resident_input(enc, bound[2], inputs[2], 2);
    bind_resident_input(enc, bound[3], inputs[3], 3);
    bind_resident_input(enc, bound[4], inputs[4], 4);
    enc.set_output_array(outputs[0], 5);
    enc.set_output_array(outputs[1], 6);
    enc.set_bytes(params, 7);
    enc.dispatch_threadgroups(MTL::Size(T, 1, 1), MTL::Size(256, 1, 1));
  }

 private:
  float eps_;
};

class NemochonkWideWrite final : public mlx::core::fast::Custom {
 public:
  NemochonkWideWrite(Stream s, float max_forget, bool has_u_b)
      : Custom(s, [](std::vector<array>) -> std::vector<array> {
          throw std::runtime_error("NemochonkWideWrite has no fallback");
        }),
        max_forget_(max_forget),
        has_u_b_(has_u_b) {}

  DEFINE_NAME(NemochonkWideWrite)

  bool is_equivalent(const mlx::core::Primitive& other) const override {
    if (typeid(*this) != typeid(other)) {
      return false;
    }
    const auto& o = static_cast<const NemochonkWideWrite&>(other);
    return max_forget_ == o.max_forget_ && has_u_b_ == o.has_u_b_;
  }

  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    return {inputs[0].shape()};
  }

  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error("NemochonkWideWrite requires Metal");
  }

  std::vector<array> vjp(
      const std::vector<array>&,
      const std::vector<array>&,
      const std::vector<int>&,
      const std::vector<array>&) override {
    throw std::runtime_error("NemochonkWideWrite is inference-only");
  }

  void eval_gpu(const std::vector<array>& inputs, std::vector<array>& outputs) override {
    auto& s = stream();
    auto& d = mlx::core::metal::device(s.device);
    auto& enc = mlx::core::metal::get_command_encoder(s);

    std::vector<array> scratch;
    const auto& bound =
        mlx::core::metal_helpers::ensure_aligned_contiguous_ref(inputs, scratch, s, enc);
    outputs[0].set_data(mlx::core::allocator::malloc(outputs[0].nbytes()));

    const uint32_t T = static_cast<uint32_t>(bound[0].shape(0));
    const uint32_t S = static_cast<uint32_t>(bound[0].shape(1));
    const uint32_t D = static_cast<uint32_t>(bound[0].shape(2));
    // inputs: [R, u_a, write_logit, retention_logit, (optional u_b)]
    uint32_t flags = 0u;
    if (bound[0].dtype() == mlx::core::float32) flags |= (1u << 0u);
    if (has_u_b_) flags |= (1u << 1u);
    if (bound[1].dtype() == mlx::core::float32) flags |= (1u << 2u);
    if (has_u_b_ && bound[4].dtype() == mlx::core::float32) flags |= (1u << 3u);
    if (bound[2].dtype() == mlx::core::float32) flags |= (1u << 4u);
    if (bound[3].dtype() == mlx::core::float32) flags |= (1u << 5u);

    const NemochonkWideWriteParams params{T, S, D, max_forget_, flags, 0u, 0u, 0u};
    const uint32_t dummy = 0u;
    auto* pipe = get_nc_pipe(d, NcKernel::WideWrite).pipe;
    enc.set_compute_pipeline_state(pipe);
    enc.set_input_array(bound[0], 0);
    enc.set_input_array(bound[1], 1);
    if (has_u_b_) {
      enc.set_input_array(bound[4], 2);
    } else {
      enc.set_bytes(dummy, 2);
    }
    bind_resident_input(enc, bound[2], inputs[2], 3);
    bind_resident_input(enc, bound[3], inputs[3], 4);
    enc.set_output_array(outputs[0], 5);
    enc.set_bytes(params, 6);
    const uint32_t grid_x = ((D & 3u) == 0u) ? (((D >> 2u) + 255u) / 256u) : ((D + 255u) / 256u);
    enc.dispatch_threadgroups(MTL::Size(grid_x, T, 1), MTL::Size(256, 1, 1));
  }

 private:
  float max_forget_;
  bool has_u_b_;
};

class NemochonkWideWriteReadNorm final : public mlx::core::fast::Custom {
 public:
  NemochonkWideWriteReadNorm(Stream s, float max_forget, float eps, bool has_u_b)
      : Custom(s, [](std::vector<array>) -> std::vector<array> {
          throw std::runtime_error("NemochonkWideWriteReadNorm has no fallback");
        }),
        max_forget_(max_forget),
        eps_(eps),
        has_u_b_(has_u_b) {}

  DEFINE_NAME(NemochonkWideWriteReadNorm)

  bool is_equivalent(const mlx::core::Primitive& other) const override {
    if (typeid(*this) != typeid(other)) {
      return false;
    }
    const auto& o = static_cast<const NemochonkWideWriteReadNorm&>(other);
    return max_forget_ == o.max_forget_ && eps_ == o.eps_ && has_u_b_ == o.has_u_b_;
  }

  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    return {inputs[0].shape(), Shape{inputs[0].shape(0), inputs[0].shape(2)}};
  }

  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error("NemochonkWideWriteReadNorm requires Metal");
  }

  std::vector<array> vjp(
      const std::vector<array>&,
      const std::vector<array>&,
      const std::vector<int>&,
      const std::vector<array>&) override {
    throw std::runtime_error("NemochonkWideWriteReadNorm is inference-only");
  }

  void eval_gpu(const std::vector<array>& inputs, std::vector<array>& outputs) override {
    auto& s = stream();
    auto& d = mlx::core::metal::device(s.device);
    auto& enc = mlx::core::metal::get_command_encoder(s);

    // inputs: [R, u_a, write_logit, retention_logit, next_read_logit, next_norm_w, (optional u_b)]
    std::vector<array> scratch;
    const auto& bound =
        mlx::core::metal_helpers::ensure_aligned_contiguous_ref(inputs, scratch, s, enc);
    outputs[0].set_data(mlx::core::allocator::malloc(outputs[0].nbytes()));
    outputs[1].set_data(mlx::core::allocator::malloc(outputs[1].nbytes()));

    const uint32_t T = static_cast<uint32_t>(bound[0].shape(0));
    const uint32_t S = static_cast<uint32_t>(bound[0].shape(1));
    const uint32_t D = static_cast<uint32_t>(bound[0].shape(2));
    uint32_t flags = 0u;
    if (bound[0].dtype() == mlx::core::float32) flags |= (1u << 0u);
    if (has_u_b_) flags |= (1u << 1u);
    if (bound[1].dtype() == mlx::core::float32) flags |= (1u << 2u);
    if (has_u_b_ && bound[6].dtype() == mlx::core::float32) flags |= (1u << 3u);
    if (bound[2].dtype() == mlx::core::float32) flags |= (1u << 4u);
    if (bound[3].dtype() == mlx::core::float32) flags |= (1u << 5u);
    if (bound[4].dtype() == mlx::core::float32) flags |= (1u << 6u);
    if (bound[5].dtype() == mlx::core::float32) flags |= (1u << 7u);

    const NemochonkWideWriteReadNormParams params{T, S, D, max_forget_, eps_, flags, 0u, 0u};
    const uint32_t dummy = 0u;
    auto* pipe = get_nc_pipe(d, NcKernel::WideWriteReadNorm).pipe;
    enc.set_compute_pipeline_state(pipe);
    enc.set_input_array(bound[0], 0);
    enc.set_input_array(bound[1], 1);
    if (has_u_b_) {
      enc.set_input_array(bound[6], 2);
    } else {
      enc.set_bytes(dummy, 2);
    }
    bind_resident_input(enc, bound[2], inputs[2], 3);
    bind_resident_input(enc, bound[3], inputs[3], 4);
    bind_resident_input(enc, bound[4], inputs[4], 5);
    bind_resident_input(enc, bound[5], inputs[5], 6);
    enc.set_output_array(outputs[0], 7);
    enc.set_output_array(outputs[1], 8);
    enc.set_bytes(params, 9);
    enc.dispatch_threadgroups(MTL::Size(T, 1, 1), MTL::Size(256, 1, 1));
  }

 private:
  float max_forget_;
  float eps_;
  bool has_u_b_;
};

class NemochonkWideWriteDualReadNorm final : public mlx::core::fast::Custom {
 public:
  NemochonkWideWriteDualReadNorm(Stream s, float max_forget, float eps, bool has_u_b)
      : Custom(s, [](std::vector<array>) -> std::vector<array> {
          throw std::runtime_error("NemochonkWideWriteDualReadNorm has no fallback");
        }),
        max_forget_(max_forget),
        eps_(eps),
        has_u_b_(has_u_b) {}

  DEFINE_NAME(NemochonkWideWriteDualReadNorm)

  bool is_equivalent(const mlx::core::Primitive& other) const override {
    if (typeid(*this) != typeid(other)) {
      return false;
    }
    const auto& o = static_cast<const NemochonkWideWriteDualReadNorm&>(other);
    return max_forget_ == o.max_forget_ && eps_ == o.eps_ && has_u_b_ == o.has_u_b_;
  }

  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    Shape x_s{inputs[0].shape(0), inputs[0].shape(2)};
    return {inputs[0].shape(), x_s, x_s};
  }

  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error("NemochonkWideWriteDualReadNorm requires Metal");
  }

  std::vector<array> vjp(
      const std::vector<array>&,
      const std::vector<array>&,
      const std::vector<int>&,
      const std::vector<array>&) override {
    throw std::runtime_error("NemochonkWideWriteDualReadNorm is inference-only");
  }

  void eval_gpu(const std::vector<array>& inputs, std::vector<array>& outputs) override {
    auto& s = stream();
    auto& d = mlx::core::metal::device(s.device);
    auto& enc = mlx::core::metal::get_command_encoder(s);

    // inputs: [R, u_a, write_logit, retention_logit, read_logit_a, norm_w_a,
    //          read_logit_b, norm_w_b, (optional u_b)]
    std::vector<array> scratch;
    const auto& bound =
        mlx::core::metal_helpers::ensure_aligned_contiguous_ref(inputs, scratch, s, enc);
    outputs[0].set_data(mlx::core::allocator::malloc(outputs[0].nbytes()));
    outputs[1].set_data(mlx::core::allocator::malloc(outputs[1].nbytes()));
    outputs[2].set_data(mlx::core::allocator::malloc(outputs[2].nbytes()));

    const uint32_t T = static_cast<uint32_t>(bound[0].shape(0));
    const uint32_t S = static_cast<uint32_t>(bound[0].shape(1));
    const uint32_t D = static_cast<uint32_t>(bound[0].shape(2));
    uint32_t flags = 0u;
    if (bound[0].dtype() == mlx::core::float32) flags |= (1u << 0u);
    if (has_u_b_) flags |= (1u << 1u);
    if (bound[1].dtype() == mlx::core::float32) flags |= (1u << 2u);
    if (has_u_b_ && bound[8].dtype() == mlx::core::float32) flags |= (1u << 3u);
    if (bound[2].dtype() == mlx::core::float32) flags |= (1u << 4u);
    if (bound[3].dtype() == mlx::core::float32) flags |= (1u << 5u);
    if (bound[4].dtype() == mlx::core::float32) flags |= (1u << 6u);
    if (bound[5].dtype() == mlx::core::float32) flags |= (1u << 7u);
    if (bound[6].dtype() == mlx::core::float32) flags |= (1u << 8u);
    if (bound[7].dtype() == mlx::core::float32) flags |= (1u << 9u);

    const NemochonkWideWriteReadNormParams params{T, S, D, max_forget_, eps_, flags, 0u, 0u};
    const uint32_t dummy = 0u;
    auto* pipe = get_nc_pipe(d, NcKernel::WideWriteDualReadNorm).pipe;
    enc.set_compute_pipeline_state(pipe);
    enc.set_input_array(bound[0], 0);
    enc.set_input_array(bound[1], 1);
    if (has_u_b_) {
      enc.set_input_array(bound[8], 2);
    } else {
      enc.set_bytes(dummy, 2);
    }
    bind_resident_input(enc, bound[2], inputs[2], 3);
    bind_resident_input(enc, bound[3], inputs[3], 4);
    bind_resident_input(enc, bound[4], inputs[4], 5);
    bind_resident_input(enc, bound[5], inputs[5], 6);
    bind_resident_input(enc, bound[6], inputs[6], 7);
    bind_resident_input(enc, bound[7], inputs[7], 8);
    enc.set_output_array(outputs[0], 9);
    enc.set_output_array(outputs[1], 10);
    enc.set_output_array(outputs[2], 11);
    enc.set_bytes(params, 12);
    enc.dispatch_threadgroups(MTL::Size(T, 1, 1), MTL::Size(256, 1, 1));
  }

 private:
  float max_forget_;
  float eps_;
  bool has_u_b_;
};

// ============================================================================
// 2. Gated DeltaProduct Primitives (Decode Batch, Multi-Lane Decode & Prefill)
// ============================================================================

inline void dispatch_gdp_gate_norm(
    mlx::core::metal::CommandEncoder& enc,
    MTL::ComputePipelineState* pipe_gate,
    const array& o_tmp,
    const array& qkv_bound,
    const array& onorm_bound,
    const array& onorm_raw,
    array& out_y,
    const NemochonkGdpParams& params,
    uint32_t H,
    uint32_t tc,
    uint32_t B) {
  enc.set_compute_pipeline_state(pipe_gate);
  enc.set_input_array(o_tmp, 0);
  enc.set_input_array(qkv_bound, 1);
  bind_resident_input(enc, onorm_bound, onorm_raw, 2);
  enc.set_output_array(out_y, 3);
  enc.set_bytes(params, 4);
  enc.dispatch_threadgroups(MTL::Size((H * tc + 3u) / 4u, B, 1), MTL::Size(128, 1, 1));
}

class NemochonkGdpDecodeBatch final : public mlx::core::fast::Custom {
 public:
  NemochonkGdpDecodeBatch(
      Stream s,
      uint32_t H,
      uint32_t n_H,
      float decay_lower_bound,
      float norm_eps,
      bool save_tape,
      bool norm_shared)
      : Custom(s, [](std::vector<array>) -> std::vector<array> {
          throw std::runtime_error("NemochonkGdpDecodeBatch has no fallback");
        }),
        H_(H),
        n_H_(n_H),
        decay_lower_bound_(decay_lower_bound),
        norm_eps_(norm_eps),
        save_tape_(save_tape),
        norm_shared_(norm_shared) {}

  DEFINE_NAME(NemochonkGdpDecodeBatch)

  bool is_equivalent(const mlx::core::Primitive& other) const override {
    if (typeid(*this) != typeid(other)) {
      return false;
    }
    const auto& o = static_cast<const NemochonkGdpDecodeBatch&>(other);
    return H_ == o.H_ && n_H_ == o.n_H_ && decay_lower_bound_ == o.decay_lower_bound_ &&
           norm_eps_ == o.norm_eps_ && save_tape_ == o.save_tape_ &&
           norm_shared_ == o.norm_shared_;
  }

  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    const int B = inputs[0].shape(0);
    const int K = inputs[0].shape(1);
    const int H = static_cast<int>(H_);
    const int C_conv = inputs[6].shape(2);
    std::vector<Shape> out{
        Shape{B, K, H * 64},
        Shape{B, 3, C_conv},
        Shape{B, H, 64, 128},
    };
    if (save_tape_) {
      out.push_back(Shape{B, K, H, 64, 128});
      out.push_back(Shape{B, K, 3, C_conv});
    }
    return out;
  }

  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error("NemochonkGdpDecodeBatch requires Metal");
  }

  std::vector<array> vjp(
      const std::vector<array>&,
      const std::vector<array>&,
      const std::vector<int>&,
      const std::vector<array>&) override {
    throw std::runtime_error("NemochonkGdpDecodeBatch is inference-only");
  }

  void eval_gpu(const std::vector<array>& inputs, std::vector<array>& outputs) override {
    auto& s = stream();
    auto& d = mlx::core::metal::device(s.device);
    auto& enc = mlx::core::metal::get_command_encoder(s);

    std::vector<array> scratch;
    const auto& bound =
        mlx::core::metal_helpers::ensure_aligned_contiguous_ref(inputs, scratch, s, enc);
    for (auto& o : outputs) {
      o.set_data(mlx::core::allocator::malloc(o.nbytes()));
    }

    const uint32_t B = static_cast<uint32_t>(bound[0].shape(0));
    const uint32_t K = static_cast<uint32_t>(bound[0].shape(1));
    const uint32_t C_all = static_cast<uint32_t>(bound[0].shape(2));
    const uint32_t C_conv = static_cast<uint32_t>(bound[6].shape(2));

    uint32_t flags = (1u << 1u) | (1u << 2u) | (1u << 7u);
    if (save_tape_) flags |= (1u << 0u);
    if (bound[1].dtype() == mlx::core::float32) flags |= (1u << 3u);
    if (bound[2].dtype() == mlx::core::float32) flags |= (1u << 4u);
    if (bound[5].dtype() == mlx::core::float32) flags |= (1u << 5u);
    if (norm_shared_) flags |= (1u << 6u);

    const NemochonkGdpParams params{
        B, K, H_, n_H_, 128u, 64u, C_conv, C_all, K, 0u,
        decay_lower_bound_, norm_eps_, flags, 0u, 0u, 0u};

    if (K == 1u && !save_tape_) {
      auto* pipe_v4 = try_get_nc_pipe(d, NcKernel::GdpDecodeVsplit4);
      auto* pipe_gate = try_get_nc_pipe(d, NcKernel::GdpPrefillGateNorm);
      if (pipe_v4 && pipe_gate) {
        array o_tmp({static_cast<int>(B), 1, static_cast<int>(H_), 64},
                    mlx::core::float32, nullptr, {});
        o_tmp.set_data(mlx::core::allocator::malloc(o_tmp.nbytes()));
        enc.add_temporary(o_tmp);

        enc.set_compute_pipeline_state(pipe_v4);
        enc.set_input_array(bound[0], 0);
        enc.set_input_array(bound[1], 1);
        bind_resident_input(enc, bound[2], inputs[2], 2);
        bind_resident_input(enc, bound[3], inputs[3], 3);
        bind_resident_input(enc, bound[4], inputs[4], 4);
        enc.set_input_array(bound[6], 5);
        bind_resident_input(enc, bound[7], inputs[7], 6);
        enc.set_output_array(o_tmp, 7);
        enc.set_output_array(outputs[1], 8);
        enc.set_output_array(outputs[2], 9);
        enc.set_bytes(params, 10);
        enc.dispatch_threadgroups(MTL::Size(H_ * 4u, B, 1), MTL::Size(128, 1, 1));

        dispatch_gdp_gate_norm(
            enc, pipe_gate, o_tmp, bound[0], bound[5], inputs[5], outputs[0], params, H_, 1u, B);
        return;
      }
    }

    const uint32_t dummy = 0u;
    auto* pipe = get_nc_pipe(d, NcKernel::GdpDecodeBatch).pipe;
    enc.set_compute_pipeline_state(pipe);
    enc.set_input_array(bound[0], 0);
    enc.set_input_array(bound[1], 1);
    bind_resident_input(enc, bound[2], inputs[2], 2);
    bind_resident_input(enc, bound[3], inputs[3], 3);
    bind_resident_input(enc, bound[4], inputs[4], 4);
    bind_resident_input(enc, bound[5], inputs[5], 5);
    enc.set_input_array(bound[6], 6);
    bind_resident_input(enc, bound[7], inputs[7], 7);
    enc.set_output_array(outputs[0], 8);
    enc.set_output_array(outputs[1], 9);
    enc.set_output_array(outputs[2], 10);
    if (save_tape_) {
      enc.set_output_array(outputs[3], 11);
      enc.set_output_array(outputs[4], 12);
    } else {
      enc.set_bytes(dummy, 11);
      enc.set_bytes(dummy, 12);
    }
    enc.set_bytes(params, 13);
    enc.dispatch_threadgroups(MTL::Size(H_, B, 1), MTL::Size(256, 1, 1));
  }

 private:
  uint32_t H_;
  uint32_t n_H_;
  float decay_lower_bound_;
  float norm_eps_;
  bool save_tape_;
  bool norm_shared_;
};

class NemochonkGdpDecodeLanes final : public mlx::core::fast::Custom {
 public:
  NemochonkGdpDecodeLanes(
      Stream s,
      uint32_t B,
      uint32_t H,
      uint32_t n_H,
      float decay_lower_bound,
      float norm_eps,
      bool norm_shared)
      : Custom(s, [](std::vector<array>) -> std::vector<array> {
          throw std::runtime_error("NemochonkGdpDecodeLanes has no fallback");
        }),
        B_(B),
        H_(H),
        n_H_(n_H),
        decay_lower_bound_(decay_lower_bound),
        norm_eps_(norm_eps),
        norm_shared_(norm_shared) {}

  DEFINE_NAME(NemochonkGdpDecodeLanes)

  bool is_equivalent(const mlx::core::Primitive& other) const override {
    if (typeid(*this) != typeid(other)) {
      return false;
    }
    const auto& o = static_cast<const NemochonkGdpDecodeLanes&>(other);
    return B_ == o.B_ && H_ == o.H_ && n_H_ == o.n_H_ &&
           decay_lower_bound_ == o.decay_lower_bound_ &&
           norm_eps_ == o.norm_eps_ && norm_shared_ == o.norm_shared_;
  }

  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    // inputs: [qkv_gate, decay_beta, conv_w, a_log, dt_bias, o_norm_w,
    //          conv_in_0..B-1, rec_in_0..B-1]
    const int B = static_cast<int>(B_);
    const int H = static_cast<int>(H_);
    const int C_conv = inputs[6].shape(1);
    std::vector<Shape> out;
    out.reserve(1u + 2u * B_);
    out.push_back(Shape{B, 1, H * 64});
    for (uint32_t i = 0u; i < B_; ++i) {
      out.push_back(Shape{3, C_conv});
    }
    for (uint32_t i = 0u; i < B_; ++i) {
      out.push_back(Shape{H, 64, 128});
    }
    return out;
  }

  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error("NemochonkGdpDecodeLanes requires Metal");
  }

  std::vector<array> vjp(
      const std::vector<array>&,
      const std::vector<array>&,
      const std::vector<int>&,
      const std::vector<array>&) override {
    throw std::runtime_error("NemochonkGdpDecodeLanes is inference-only");
  }

  void eval_gpu(const std::vector<array>& inputs, std::vector<array>& outputs) override {
    auto& s = stream();
    auto& d = mlx::core::metal::device(s.device);
    auto& enc = mlx::core::metal::get_command_encoder(s);

    std::vector<array> scratch;
    const auto& bound =
        mlx::core::metal_helpers::ensure_aligned_contiguous_ref(inputs, scratch, s, enc);
    for (auto& o : outputs) {
      o.set_data(mlx::core::allocator::malloc(o.nbytes()));
    }

    const uint32_t C_all = static_cast<uint32_t>(bound[0].shape(2));
    const uint32_t C_conv = static_cast<uint32_t>(bound[6].shape(1));

    uint32_t flags = (1u << 1u) | (1u << 2u) | (1u << 7u);
    if (bound[1].dtype() == mlx::core::float32) flags |= (1u << 3u);
    if (bound[2].dtype() == mlx::core::float32) flags |= (1u << 4u);
    if (bound[5].dtype() == mlx::core::float32) flags |= (1u << 5u);
    if (norm_shared_) flags |= (1u << 6u);

    array o_tmp({static_cast<int>(B_), 1, static_cast<int>(H_), 64},
                mlx::core::float32, nullptr, {});
    o_tmp.set_data(mlx::core::allocator::malloc(o_tmp.nbytes()));
    enc.add_temporary(o_tmp);

    const uint32_t dummy = 0u;
    auto* pipe_lanes = get_nc_pipe(d, NcKernel::GdpDecodeLanesVsplit4).pipe;
    for (uint32_t b0 = 0u; b0 < B_; b0 += 4u) {
      const uint32_t L = std::min<uint32_t>(4u, B_ - b0);
      const NemochonkGdpParams lane_params{
          L, 1u, H_, n_H_, 128u, 64u, C_conv, C_all, 1u, b0,
          decay_lower_bound_, norm_eps_, flags, 0u, 0u, 0u};

      enc.set_compute_pipeline_state(pipe_lanes);
      enc.set_input_array(bound[0], 0);
      enc.set_input_array(bound[1], 1);
      bind_resident_input(enc, bound[2], inputs[2], 2);
      bind_resident_input(enc, bound[3], inputs[3], 3);
      bind_resident_input(enc, bound[4], inputs[4], 4);
      enc.set_output_array(o_tmp, 5);
      for (uint32_t li = 0u; li < 4u; ++li) {
        if (li < L) {
          const size_t lane = static_cast<size_t>(b0 + li);
          enc.set_input_array(bound[6u + lane], 6 + li);
          bind_resident_input(enc, bound[6u + B_ + lane], inputs[6u + B_ + lane], 10 + li);
          enc.set_output_array(outputs[1u + lane], 14 + li);
          enc.set_output_array(outputs[1u + B_ + lane], 18 + li);
        } else {
          enc.set_bytes(dummy, 6 + li);
          enc.set_bytes(dummy, 10 + li);
          enc.set_bytes(dummy, 14 + li);
          enc.set_bytes(dummy, 18 + li);
        }
      }
      enc.set_bytes(lane_params, 22);
      enc.dispatch_threadgroups(MTL::Size(H_ * 4u, L, 1), MTL::Size(128, 1, 1));
    }

    const NemochonkGdpParams gate_params{
        B_, 1u, H_, n_H_, 128u, 64u, C_conv, C_all, 1u, 0u,
        decay_lower_bound_, norm_eps_, flags, 0u, 0u, 0u};
    auto* pipe_gate = get_nc_pipe(d, NcKernel::GdpPrefillGateNorm).pipe;
    dispatch_gdp_gate_norm(
        enc, pipe_gate, o_tmp, bound[0], bound[5], inputs[5], outputs[0], gate_params, H_, 1u, B_);
  }

 private:
  uint32_t B_;
  uint32_t H_;
  uint32_t n_H_;
  float decay_lower_bound_;
  float norm_eps_;
  bool norm_shared_;
};

class NemochonkGdpVerifyDeferred final : public mlx::core::fast::Custom {
 public:
  NemochonkGdpVerifyDeferred(
      Stream s,
      uint32_t H,
      uint32_t n_H,
      float decay_lower_bound,
      float norm_eps,
      bool norm_shared)
      : Custom(s, [](std::vector<array>) -> std::vector<array> {
          throw std::runtime_error("NemochonkGdpVerifyDeferred has no fallback");
        }),
        H_(H),
        n_H_(n_H),
        decay_lower_bound_(decay_lower_bound),
        norm_eps_(norm_eps),
        norm_shared_(norm_shared) {}

  DEFINE_NAME(NemochonkGdpVerifyDeferred)

  bool is_equivalent(const mlx::core::Primitive& other) const override {
    if (typeid(*this) != typeid(other)) {
      return false;
    }
    const auto& o = static_cast<const NemochonkGdpVerifyDeferred&>(other);
    return H_ == o.H_ && n_H_ == o.n_H_ && decay_lower_bound_ == o.decay_lower_bound_ &&
           norm_eps_ == o.norm_eps_ && norm_shared_ == o.norm_shared_;
  }

  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    const int B = inputs[0].shape(0);
    const int K = inputs[0].shape(1);
    const int H = static_cast<int>(H_);
    const int n_H = static_cast<int>(n_H_);
    const int C_conv = inputs[6].shape(2);
    return {
        Shape{B, K, H * 64},
        Shape{B, K, H, n_H, 128},
        Shape{B, K, H, n_H, 64},
        Shape{B, K, H, 1 + n_H},
        Shape{B, K, 3, C_conv},
    };
  }

  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error("NemochonkGdpVerifyDeferred requires Metal");
  }

  std::vector<array> vjp(
      const std::vector<array>&,
      const std::vector<array>&,
      const std::vector<int>&,
      const std::vector<array>&) override {
    throw std::runtime_error("NemochonkGdpVerifyDeferred is inference-only");
  }

  void eval_gpu(const std::vector<array>& inputs, std::vector<array>& outputs) override {
    auto& s = stream();
    auto& d = mlx::core::metal::device(s.device);
    auto& enc = mlx::core::metal::get_command_encoder(s);

    std::vector<array> scratch;
    const auto& bound =
        mlx::core::metal_helpers::ensure_aligned_contiguous_ref(inputs, scratch, s, enc);
    for (auto& o : outputs) {
      o.set_data(mlx::core::allocator::malloc(o.nbytes()));
    }

    const uint32_t B = static_cast<uint32_t>(bound[0].shape(0));
    const uint32_t K = static_cast<uint32_t>(bound[0].shape(1));
    const uint32_t C_all = static_cast<uint32_t>(bound[0].shape(2));
    const uint32_t C_conv = static_cast<uint32_t>(bound[6].shape(2));

    uint32_t flags = (1u << 1u) | (1u << 2u);
    if (bound[1].dtype() == mlx::core::float32) flags |= (1u << 3u);
    if (bound[2].dtype() == mlx::core::float32) flags |= (1u << 4u);
    if (bound[5].dtype() == mlx::core::float32) flags |= (1u << 5u);
    if (norm_shared_) flags |= (1u << 6u);

    const NemochonkGdpParams params{
        B, K, H_, n_H_, 128u, 64u, C_conv, C_all, K, 0u,
        decay_lower_bound_, norm_eps_, flags, 0u, 0u, 0u};

    array o_tmp({static_cast<int>(B), static_cast<int>(K), static_cast<int>(H_), 64},
                mlx::core::float32, nullptr, {});
    o_tmp.set_data(mlx::core::allocator::malloc(o_tmp.nbytes()));
    enc.add_temporary(o_tmp);

    auto* pipe_v = get_nc_pipe(d, NcKernel::GdpVerifyDeferred).pipe;
    enc.set_compute_pipeline_state(pipe_v);
    enc.set_input_array(bound[0], 0);
    enc.set_input_array(bound[1], 1);
    bind_resident_input(enc, bound[2], inputs[2], 2);
    bind_resident_input(enc, bound[3], inputs[3], 3);
    bind_resident_input(enc, bound[4], inputs[4], 4);
    enc.set_input_array(bound[6], 5);
    bind_resident_input(enc, bound[7], inputs[7], 6);
    enc.set_output_array(o_tmp, 7);
    enc.set_output_array(outputs[1], 8);
    enc.set_output_array(outputs[2], 9);
    enc.set_output_array(outputs[3], 10);
    enc.set_output_array(outputs[4], 11);
    enc.set_bytes(params, 12);
    enc.dispatch_threadgroups(MTL::Size(H_ * 4u, B, 1), MTL::Size(128, 1, 1));

    auto* pipe_gate = get_nc_pipe(d, NcKernel::GdpPrefillGateNorm).pipe;
    dispatch_gdp_gate_norm(
        enc, pipe_gate, o_tmp, bound[0], bound[5], inputs[5], outputs[0], params, H_, K, B);
  }

 private:
  uint32_t H_;
  uint32_t n_H_;
  float decay_lower_bound_;
  float norm_eps_;
  bool norm_shared_;
};

class NemochonkGdpVerifyDeferredLanes final : public mlx::core::fast::Custom {
 public:
  NemochonkGdpVerifyDeferredLanes(
      Stream s,
      uint32_t B,
      uint32_t H,
      uint32_t n_H,
      float decay_lower_bound,
      float norm_eps,
      bool has_conv_in,
      bool has_rec_in,
      bool norm_shared)
      : Custom(s, [](std::vector<array>) -> std::vector<array> {
          throw std::runtime_error("NemochonkGdpVerifyDeferredLanes has no fallback");
        }),
        B_(B),
        H_(H),
        n_H_(n_H),
        decay_lower_bound_(decay_lower_bound),
        norm_eps_(norm_eps),
        has_conv_in_(has_conv_in),
        has_rec_in_(has_rec_in),
        norm_shared_(norm_shared) {}

  DEFINE_NAME(NemochonkGdpVerifyDeferredLanes)

  bool is_equivalent(const mlx::core::Primitive& other) const override {
    if (typeid(*this) != typeid(other)) {
      return false;
    }
    const auto& o = static_cast<const NemochonkGdpVerifyDeferredLanes&>(other);
    return B_ == o.B_ && H_ == o.H_ && n_H_ == o.n_H_ &&
           decay_lower_bound_ == o.decay_lower_bound_ && norm_eps_ == o.norm_eps_ &&
           has_conv_in_ == o.has_conv_in_ && has_rec_in_ == o.has_rec_in_ &&
           norm_shared_ == o.norm_shared_;
  }

  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    const int B = static_cast<int>(B_);
    const int K = inputs[0].shape(1);
    const int H = static_cast<int>(H_);
    const int n_H = static_cast<int>(n_H_);
    const int C_conv = static_cast<int>(H_ * (128u + n_H_ * 128u + n_H_ * 64u));
    return {
        Shape{B, K, H * 64},
        Shape{B, K, H, n_H, 128},
        Shape{B, K, H, n_H, 64},
        Shape{B, K, H, 1 + n_H},
        Shape{B, K, 3, C_conv},
    };
  }

  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error("NemochonkGdpVerifyDeferredLanes requires Metal");
  }

  std::vector<array> vjp(
      const std::vector<array>&,
      const std::vector<array>&,
      const std::vector<int>&,
      const std::vector<array>&) override {
    throw std::runtime_error("NemochonkGdpVerifyDeferredLanes is inference-only");
  }

  void eval_gpu(const std::vector<array>& inputs, std::vector<array>& outputs) override {
    auto& s = stream();
    auto& d = mlx::core::metal::device(s.device);
    auto& enc = mlx::core::metal::get_command_encoder(s);

    // inputs: [qkv_gate, decay_beta, conv_w, a_log, dt_bias, o_norm_w,
    //          (conv_in_0..B-1 if has_conv_in_), (rec_in_0..B-1 if has_rec_in_)]
    std::vector<array> scratch;
    const auto& bound =
        mlx::core::metal_helpers::ensure_aligned_contiguous_ref(inputs, scratch, s, enc);
    for (auto& o : outputs) {
      o.set_data(mlx::core::allocator::malloc(o.nbytes()));
    }

    const uint32_t K = static_cast<uint32_t>(bound[0].shape(1));
    const uint32_t C_all = static_cast<uint32_t>(bound[0].shape(2));
    const uint32_t C_conv = H_ * (128u + n_H_ * 128u + n_H_ * 64u);

    uint32_t flags = 0u;
    if (has_conv_in_) flags |= (1u << 1u);
    if (has_rec_in_) flags |= (1u << 2u);
    if (bound[1].dtype() == mlx::core::float32) flags |= (1u << 3u);
    if (bound[2].dtype() == mlx::core::float32) flags |= (1u << 4u);
    if (bound[5].dtype() == mlx::core::float32) flags |= (1u << 5u);
    if (norm_shared_) flags |= (1u << 6u);

    array o_tmp({static_cast<int>(B_), static_cast<int>(K), static_cast<int>(H_), 64},
                mlx::core::float32, nullptr, {});
    o_tmp.set_data(mlx::core::allocator::malloc(o_tmp.nbytes()));
    enc.add_temporary(o_tmp);

    const size_t conv_base = 6u;
    const size_t rec_base = conv_base + (has_conv_in_ ? static_cast<size_t>(B_) : 0u);

    const uint32_t dummy = 0u;
    auto* pipe_lanes = get_nc_pipe(d, NcKernel::GdpVerifyDeferredLanes).pipe;
    for (uint32_t b0 = 0u; b0 < B_; b0 += 8u) {
      const uint32_t L = std::min<uint32_t>(8u, B_ - b0);
      const NemochonkGdpParams lane_params{
          L, K, H_, n_H_, 128u, 64u, C_conv, C_all, K, b0,
          decay_lower_bound_, norm_eps_, flags, 0u, 0u, 0u};

      enc.set_compute_pipeline_state(pipe_lanes);
      enc.set_input_array(bound[0], 0);
      enc.set_input_array(bound[1], 1);
      bind_resident_input(enc, bound[2], inputs[2], 2);
      bind_resident_input(enc, bound[3], inputs[3], 3);
      bind_resident_input(enc, bound[4], inputs[4], 4);
      for (uint32_t li = 0u; li < 8u; ++li) {
        if (has_conv_in_ && li < L) {
          const size_t lane = static_cast<size_t>(b0 + li);
          enc.set_input_array(bound[conv_base + lane], 5 + static_cast<int>(li));
        } else {
          enc.set_bytes(dummy, 5 + static_cast<int>(li));
        }
        if (has_rec_in_ && li < L) {
          const size_t lane = static_cast<size_t>(b0 + li);
          bind_resident_input(
              enc, bound[rec_base + lane], inputs[rec_base + lane], 13 + static_cast<int>(li));
        } else {
          enc.set_bytes(dummy, 13 + static_cast<int>(li));
        }
      }
      enc.set_output_array(o_tmp, 21);
      enc.set_output_array(outputs[1], 22);
      enc.set_output_array(outputs[2], 23);
      enc.set_output_array(outputs[3], 24);
      enc.set_output_array(outputs[4], 25);
      enc.set_bytes(lane_params, 26);
      enc.dispatch_threadgroups(MTL::Size(H_ * 4u, L, 1), MTL::Size(128, 1, 1));
    }

    const NemochonkGdpParams gate_params{
        B_, K, H_, n_H_, 128u, 64u, C_conv, C_all, K, 0u,
        decay_lower_bound_, norm_eps_, flags, 0u, 0u, 0u};
    auto* pipe_gate = get_nc_pipe(d, NcKernel::GdpPrefillGateNorm).pipe;
    dispatch_gdp_gate_norm(
        enc, pipe_gate, o_tmp, bound[0], bound[5], inputs[5], outputs[0], gate_params, H_, K, B_);
  }

 private:
  uint32_t B_;
  uint32_t H_;
  uint32_t n_H_;
  float decay_lower_bound_;
  float norm_eps_;
  bool has_conv_in_;
  bool has_rec_in_;
  bool norm_shared_;
};

class NemochonkGdpReplayCommit final : public mlx::core::fast::Custom {
 public:
  NemochonkGdpReplayCommit(
      Stream s,
      bool single_lane,
      uint32_t lane_idx,
      uint32_t keep_steps)
      : Custom(s, [](std::vector<array>) -> std::vector<array> {
          throw std::runtime_error("NemochonkGdpReplayCommit has no fallback");
        }),
        single_lane_(single_lane),
        lane_idx_(lane_idx),
        keep_steps_(keep_steps) {}

  DEFINE_NAME(NemochonkGdpReplayCommit)

  bool is_equivalent(const mlx::core::Primitive& other) const override {
    if (typeid(*this) != typeid(other)) {
      return false;
    }
    const auto& o = static_cast<const NemochonkGdpReplayCommit&>(other);
    return single_lane_ == o.single_lane_ && lane_idx_ == o.lane_idx_ &&
           keep_steps_ == o.keep_steps_;
  }

  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    if (single_lane_) {
      return {Shape{inputs[0].shape(1), 64, 128}};
    }
    return {inputs[0].shape()};
  }

  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error("NemochonkGdpReplayCommit requires Metal");
  }

  std::vector<array> vjp(
      const std::vector<array>&,
      const std::vector<array>&,
      const std::vector<int>&,
      const std::vector<array>&) override {
    throw std::runtime_error("NemochonkGdpReplayCommit is inference-only");
  }

  void eval_gpu(const std::vector<array>& inputs, std::vector<array>& outputs) override {
    auto& s = stream();
    auto& d = mlx::core::metal::device(s.device);
    auto& enc = mlx::core::metal::get_command_encoder(s);

    // inputs: [rec_state_in, k_hat_tape, v_tape, g_beta_tape, (keep_steps if !single_lane_)]
    std::vector<array> scratch;
    const auto& bound =
        mlx::core::metal_helpers::ensure_aligned_contiguous_ref(inputs, scratch, s, enc);
    outputs[0].set_data(mlx::core::allocator::malloc(outputs[0].nbytes()));

    const uint32_t B = static_cast<uint32_t>(bound[0].shape(0));
    const uint32_t H = static_cast<uint32_t>(bound[0].shape(1));
    const uint32_t K = static_cast<uint32_t>(bound[1].shape(1));
    const uint32_t n_H = static_cast<uint32_t>(bound[1].shape(3));
    const uint32_t flags = single_lane_ ? (1u << 9u) : 0u;
    const NemochonkGdpParams params{
        B, K, H, n_H, 128u, 64u, 0u, 0u, K, lane_idx_,
        0.0f, 0.0f, flags, keep_steps_, 0u, 0u};

    const uint32_t dummy = 0u;
    auto* pipe = get_nc_pipe(d, NcKernel::GdpReplayCommit).pipe;
    enc.set_compute_pipeline_state(pipe);
    bind_resident_input(enc, bound[0], inputs[0], 0);
    enc.set_input_array(bound[1], 1);
    enc.set_input_array(bound[2], 2);
    enc.set_input_array(bound[3], 3);
    if (single_lane_) {
      enc.set_bytes(dummy, 4);
    } else {
      enc.set_input_array(bound[4], 4);
    }
    enc.set_output_array(outputs[0], 5);
    enc.set_bytes(params, 6);
    const uint32_t b_out = single_lane_ ? 1u : B;
    enc.dispatch_threadgroups(MTL::Size(H * 4u, b_out, 1), MTL::Size(128, 1, 1));
  }

 private:
  bool single_lane_;
  uint32_t lane_idx_;
  uint32_t keep_steps_;
};

class NemochonkGdpReplayCommitLanes final : public mlx::core::fast::Custom {
 public:
  NemochonkGdpReplayCommitLanes(
      Stream s,
      uint32_t B,
      uint32_t H,
      uint32_t K,
      uint32_t n_H,
      uint32_t C_conv,
      std::vector<uint32_t> keep_steps)
      : Custom(s, [](std::vector<array>) -> std::vector<array> {
          throw std::runtime_error("NemochonkGdpReplayCommitLanes has no fallback");
        }),
        B_(B),
        H_(H),
        K_(K),
        n_H_(n_H),
        C_conv_(C_conv),
        keep_steps_(std::move(keep_steps)) {}

  DEFINE_NAME(NemochonkGdpReplayCommitLanes)

  bool is_equivalent(const mlx::core::Primitive& other) const override {
    if (typeid(*this) != typeid(other)) {
      return false;
    }
    const auto& o = static_cast<const NemochonkGdpReplayCommitLanes&>(other);
    return B_ == o.B_ && H_ == o.H_ && K_ == o.K_ && n_H_ == o.n_H_ &&
           C_conv_ == o.C_conv_ && keep_steps_ == o.keep_steps_;
  }

  std::vector<Shape> output_shapes(const std::vector<array>&) override {
    const int H = static_cast<int>(H_);
    const int C_conv = static_cast<int>(C_conv_);
    std::vector<Shape> out;
    out.reserve(2u * B_);
    for (uint32_t i = 0u; i < B_; ++i) {
      out.push_back(Shape{3, C_conv});
    }
    for (uint32_t i = 0u; i < B_; ++i) {
      out.push_back(Shape{H, 64, 128});
    }
    return out;
  }

  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error("NemochonkGdpReplayCommitLanes requires Metal");
  }

  std::vector<array> vjp(
      const std::vector<array>&,
      const std::vector<array>&,
      const std::vector<int>&,
      const std::vector<array>&) override {
    throw std::runtime_error("NemochonkGdpReplayCommitLanes is inference-only");
  }

  void eval_gpu(const std::vector<array>& inputs, std::vector<array>& outputs) override {
    auto& s = stream();
    auto& d = mlx::core::metal::device(s.device);
    auto& enc = mlx::core::metal::get_command_encoder(s);

    // inputs: [k_hat_tape, v_tape, g_beta_tape, conv_state_tape,
    //          conv_in_0..B-1, rec_in_0..B-1]
    // outputs: [conv_out_0..B-1, rec_out_0..B-1]
    std::vector<array> scratch;
    const auto& bound =
        mlx::core::metal_helpers::ensure_aligned_contiguous_ref(inputs, scratch, s, enc);
    for (auto& o : outputs) {
      o.set_data(mlx::core::allocator::malloc(o.nbytes()));
    }

    const uint32_t dummy = 0u;
    auto* pipe = get_nc_pipe(d, NcKernel::GdpReplayCommitLanes).pipe;
    for (uint32_t b0 = 0u; b0 < B_; b0 += 4u) {
      const uint32_t L = std::min<uint32_t>(4u, B_ - b0);
      uint32_t keep4[4] = {0u, 0u, 0u, 0u};
      for (uint32_t li = 0u; li < L; ++li) {
        keep4[li] = keep_steps_[b0 + li];
      }
      const NemochonkGdpParams lane_params{
          L, K_, H_, n_H_, 128u, 64u, C_conv_, 0u, K_, b0,
          0.0f, 0.0f, 0u, 0u, 0u, 0u};

      enc.set_compute_pipeline_state(pipe);
      enc.set_input_array(bound[0], 0);
      enc.set_input_array(bound[1], 1);
      enc.set_input_array(bound[2], 2);
      enc.set_input_array(bound[3], 3);
      for (uint32_t li = 0u; li < 4u; ++li) {
        if (li < L) {
          const size_t lane = static_cast<size_t>(b0 + li);
          enc.set_input_array(bound[4u + lane], 4 + static_cast<int>(li));
          bind_resident_input(
              enc, bound[4u + B_ + lane], inputs[4u + B_ + lane], 8 + static_cast<int>(li));
          enc.set_output_array(outputs[lane], 12 + static_cast<int>(li));
          enc.set_output_array(outputs[B_ + lane], 16 + static_cast<int>(li));
        } else {
          enc.set_bytes(dummy, 4 + static_cast<int>(li));
          enc.set_bytes(dummy, 8 + static_cast<int>(li));
          enc.set_bytes(dummy, 12 + static_cast<int>(li));
          enc.set_bytes(dummy, 16 + static_cast<int>(li));
        }
      }
      enc.set_bytes(keep4, 20);
      enc.set_bytes(lane_params, 21);
      enc.dispatch_threadgroups(MTL::Size(H_ * 4u, L, 1), MTL::Size(128, 1, 1));
    }
  }

 private:
  uint32_t B_;
  uint32_t H_;
  uint32_t K_;
  uint32_t n_H_;
  uint32_t C_conv_;
  std::vector<uint32_t> keep_steps_;
};

class NemochonkGdpPrefill final : public mlx::core::fast::Custom {
 public:
  NemochonkGdpPrefill(
      Stream s,
      uint32_t H,
      uint32_t n_H,
      float decay_lower_bound,
      float norm_eps,
      bool has_conv_in,
      bool has_rec_in,
      bool norm_shared)
      : Custom(s, [](std::vector<array>) -> std::vector<array> {
          throw std::runtime_error("NemochonkGdpPrefill has no fallback");
        }),
        H_(H),
        n_H_(n_H),
        decay_lower_bound_(decay_lower_bound),
        norm_eps_(norm_eps),
        has_conv_in_(has_conv_in),
        has_rec_in_(has_rec_in),
        norm_shared_(norm_shared) {}

  DEFINE_NAME(NemochonkGdpPrefill)

  bool is_equivalent(const mlx::core::Primitive& other) const override {
    if (typeid(*this) != typeid(other)) {
      return false;
    }
    const auto& o = static_cast<const NemochonkGdpPrefill&>(other);
    return H_ == o.H_ && n_H_ == o.n_H_ && decay_lower_bound_ == o.decay_lower_bound_ &&
           norm_eps_ == o.norm_eps_ && has_conv_in_ == o.has_conv_in_ &&
           has_rec_in_ == o.has_rec_in_ && norm_shared_ == o.norm_shared_;
  }

  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    const int B = inputs[0].shape(0);
    const int T = inputs[0].shape(1);
    const int H = static_cast<int>(H_);
    const int C_conv = static_cast<int>(H_ * (128u + n_H_ * 128u + n_H_ * 64u));
    return {
        Shape{B, T, H * 64},
        Shape{B, 3, C_conv},
        Shape{B, H, 64, 128},
    };
  }

  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error("NemochonkGdpPrefill requires Metal");
  }

  std::vector<array> vjp(
      const std::vector<array>&,
      const std::vector<array>&,
      const std::vector<int>&,
      const std::vector<array>&) override {
    throw std::runtime_error("NemochonkGdpPrefill is inference-only");
  }

  void eval_gpu(const std::vector<array>& inputs, std::vector<array>& outputs) override {
    auto& s = stream();
    auto& d = mlx::core::metal::device(s.device);
    auto& enc = mlx::core::metal::get_command_encoder(s);

    std::vector<array> scratch;
    const auto& bound =
        mlx::core::metal_helpers::ensure_aligned_contiguous_ref(inputs, scratch, s, enc);
    for (auto& o : outputs) {
      o.set_data(mlx::core::allocator::malloc(o.nbytes()));
    }

    const uint32_t B = static_cast<uint32_t>(bound[0].shape(0));
    const uint32_t T = static_cast<uint32_t>(bound[0].shape(1));
    const uint32_t C_all = static_cast<uint32_t>(bound[0].shape(2));
    const uint32_t C_conv = H_ * (128u + n_H_ * 128u + n_H_ * 64u);

    // Optional state inputs follow the 6 mandatory inputs:
    //   [qkv_gate, decay_beta, conv_w, a_log, dt_bias, o_norm_w, (conv_in?), (rec_in?)]
    size_t next_idx = 6u;
    const size_t conv_in_idx = has_conv_in_ ? next_idx++ : 0u;
    const size_t rec_in_idx = has_rec_in_ ? next_idx++ : 0u;

    // Fast 1-dispatch FP32 exact path for short sequences T < 32 (zero temp DRAM,
    // bit-exact parity with `gdp_decode_batch` across T=1..31; matches qwen4 GDN
    // where WY-form NAX activates only once multi-chunk prefill amortizes overhead!).
    if (T < 32u) {
      uint32_t flags = (1u << 7u);
      if (has_conv_in_) flags |= (1u << 1u);
      if (has_rec_in_) flags |= (1u << 2u);
      if (bound[1].dtype() == mlx::core::float32) flags |= (1u << 3u);
      if (bound[2].dtype() == mlx::core::float32) flags |= (1u << 4u);
      if (bound[5].dtype() == mlx::core::float32) flags |= (1u << 5u);
      if (norm_shared_) flags |= (1u << 6u);

      const NemochonkGdpParams params{
          B, T, H_, n_H_, 128u, 64u, C_conv, C_all, T, 0u,
          decay_lower_bound_, norm_eps_, flags, 0u, 0u, 0u};
      const uint32_t dummy = 0u;

      if (T == 1u) {
        auto* pipe_v4 = try_get_nc_pipe(d, NcKernel::GdpDecodeVsplit4);
        auto* pipe_gate = try_get_nc_pipe(d, NcKernel::GdpPrefillGateNorm);
        if (pipe_v4 && pipe_gate) {
          array o_tmp({static_cast<int>(B), 1, static_cast<int>(H_), 64},
                      mlx::core::float32, nullptr, {});
          o_tmp.set_data(mlx::core::allocator::malloc(o_tmp.nbytes()));
          enc.add_temporary(o_tmp);

          enc.set_compute_pipeline_state(pipe_v4);
          enc.set_input_array(bound[0], 0);
          enc.set_input_array(bound[1], 1);
          bind_resident_input(enc, bound[2], inputs[2], 2);
          bind_resident_input(enc, bound[3], inputs[3], 3);
          bind_resident_input(enc, bound[4], inputs[4], 4);
          if (has_conv_in_) {
            enc.set_input_array(bound[conv_in_idx], 5);
          } else {
            enc.set_bytes(dummy, 5);
          }
          if (has_rec_in_) {
            bind_resident_input(enc, bound[rec_in_idx], inputs[rec_in_idx], 6);
          } else {
            enc.set_bytes(dummy, 6);
          }
          enc.set_output_array(o_tmp, 7);
          enc.set_output_array(outputs[1], 8);
          enc.set_output_array(outputs[2], 9);
          enc.set_bytes(params, 10);
          enc.dispatch_threadgroups(MTL::Size(H_ * 4u, B, 1), MTL::Size(128, 1, 1));

          dispatch_gdp_gate_norm(
              enc, pipe_gate, o_tmp, bound[0], bound[5], inputs[5], outputs[0], params, H_, 1u, B);
          return;
        }
      }

      auto* pipe_dec = try_get_nc_pipe(d, NcKernel::GdpDecodeBatch);
      if (pipe_dec) {
        enc.set_compute_pipeline_state(pipe_dec);
        enc.set_input_array(bound[0], 0);
        enc.set_input_array(bound[1], 1);
        bind_resident_input(enc, bound[2], inputs[2], 2);
        bind_resident_input(enc, bound[3], inputs[3], 3);
        bind_resident_input(enc, bound[4], inputs[4], 4);
        bind_resident_input(enc, bound[5], inputs[5], 5);
        if (has_conv_in_) {
          enc.set_input_array(bound[conv_in_idx], 6);
        } else {
          enc.set_bytes(dummy, 6);
        }
        if (has_rec_in_) {
          bind_resident_input(enc, bound[rec_in_idx], inputs[rec_in_idx], 7);
        } else {
          enc.set_bytes(dummy, 7);
        }
        enc.set_output_array(outputs[0], 8);
        enc.set_output_array(outputs[1], 9);
        enc.set_output_array(outputs[2], 10);
        enc.set_bytes(dummy, 11);
        enc.set_bytes(dummy, 12);
        enc.set_bytes(params, 13);
        enc.dispatch_threadgroups(MTL::Size(H_, B, 1), MTL::Size(256, 1, 1));
        return;
      }
    }

    // Single-pass up to 2048 tokens for B=1 (avoids 4x state ping-pong & wave-2 tails!);
    // scales down for larger B so temp DRAM stays bounded (~82.6 MB at B=1, T=2048).
    const uint32_t chunk_cap =
        std::min<uint32_t>(T, std::max<uint32_t>(512u, 2048u / std::max<uint32_t>(1u, B)));
    array q_hat({static_cast<int>(B), static_cast<int>(chunk_cap), static_cast<int>(H_), 128},
                mlx::core::float16, nullptr, {});
    array k_hat({static_cast<int>(B), static_cast<int>(chunk_cap), static_cast<int>(H_),
                 static_cast<int>(n_H_), 128},
                mlx::core::float16, nullptr, {});
    array v_act({static_cast<int>(B), static_cast<int>(chunk_cap), static_cast<int>(H_),
                 static_cast<int>(n_H_), 64},
                mlx::core::float16, nullptr, {});
    array g_buf({static_cast<int>(B), static_cast<int>(chunk_cap), static_cast<int>(H_)},
                mlx::core::float32, nullptr, {});
    array beta_buf({static_cast<int>(B), static_cast<int>(chunk_cap), static_cast<int>(H_),
                    static_cast<int>(n_H_)},
                   mlx::core::float32, nullptr, {});
    array o_tmp({static_cast<int>(B), static_cast<int>(chunk_cap), static_cast<int>(H_), 64},
                mlx::core::float32, nullptr, {});
    for (array* tmp : {&q_hat, &k_hat, &v_act, &g_buf, &beta_buf, &o_tmp}) {
      tmp->set_data(mlx::core::allocator::malloc(tmp->nbytes()));
      enc.add_temporary(*tmp);
    }

    auto* pipe_prep = get_nc_pipe(d, NcKernel::GdpPrefillConvPrep).pipe;
    auto* pipe_scan = get_nc_pipe(d, NcKernel::GdpPrefillScan).pipe;
    auto* pipe_gate = get_nc_pipe(d, NcKernel::GdpPrefillGateNorm).pipe;
    const bool apple10 = mlx::core::metal_helpers::supports_apple10_cached(d);
    // WY-NAX exponentiates cumulative 16-token log decay exp(sum_{1..16} g),
    // which requires g <= 0 so exp(g_cum) stays in (0, 1] without FP32 overflow.
    // Fall back to the sequential SIMD scan when decay_lower_bound_ > 0.
    auto* pipe_wy_nax =
        (apple10 && n_H_ == 3u && decay_lower_bound_ <= 0.0f)
            ? try_get_nc_pipe(d, NcKernel::GdpPrefillWyScanNax)
            : nullptr;

    const uint32_t total_vecs = H_ * (1u + n_H_) + (H_ * n_H_ + 1u) / 2u;
    uint32_t base_flags = 0u;
    if (has_conv_in_) base_flags |= (1u << 1u);
    if (bound[1].dtype() == mlx::core::float32) base_flags |= (1u << 3u);
    if (bound[2].dtype() == mlx::core::float32) base_flags |= (1u << 4u);
    if (bound[5].dtype() == mlx::core::float32) base_flags |= (1u << 5u);
    if (norm_shared_) base_flags |= (1u << 6u);

    uint32_t num_chunks = 0u;
    for (uint32_t t_scan = 0u; t_scan < T;) {
      uint32_t tc = std::min<uint32_t>(chunk_cap, T - t_scan);
      if (pipe_wy_nax != nullptr && tc > 16u && (tc & 15u) != 0u) {
        tc &= ~15u;
      }
      t_scan += tc;
      ++num_chunks;
    }

    std::optional<array> state_ping;
    std::optional<array> state_pong;
    if (num_chunks > 1u) {
      state_ping.emplace(outputs[2].shape(), mlx::core::float32, nullptr, std::vector<array>{});
      state_ping->set_data(mlx::core::allocator::malloc(state_ping->nbytes()));
      enc.add_temporary(*state_ping);
      if (num_chunks > 2u) {
        state_pong.emplace(outputs[2].shape(), mlx::core::float32, nullptr, std::vector<array>{});
        state_pong->set_data(mlx::core::allocator::malloc(state_pong->nbytes()));
        enc.add_temporary(*state_pong);
      }
    }

    const uint32_t dummy = 0u;
    uint32_t chunk_idx = 0u;
    for (uint32_t t0 = 0u; t0 < T; ++chunk_idx) {
      uint32_t tc = std::min<uint32_t>(chunk_cap, T - t0);
      if (pipe_wy_nax != nullptr && tc > 16u && (tc & 15u) != 0u) {
        tc &= ~15u;
      }
      const bool is_first = (t0 == 0u);
      const bool is_last = (t0 + tc == T);
      const bool use_wy_nax = (pipe_wy_nax != nullptr) && (tc >= 16u);

      uint32_t chunk_flags = base_flags;
      if (!is_first || has_rec_in_) {
        chunk_flags |= (1u << 2u);
      }
      if (is_last) {
        chunk_flags |= (1u << 7u);
      }
      if (use_wy_nax) {
        chunk_flags |= (1u << 8u); // emit raw g_log <= 0 for WY NAX scan
      }

      const NemochonkGdpParams params{
          B, tc, H_, n_H_, 128u, 64u, C_conv, C_all, T, t0,
          decay_lower_bound_, norm_eps_, chunk_flags, 0u, 0u, 0u};

      // Dispatch 1: Conv + SiLU + L2-norm + Gate prep (kGdpPrefillTileT = 32)
      const uint32_t num_t_tiles = (tc + 31u) / 32u;
      const uint32_t prep_tgs = std::max<uint32_t>(
          (total_vecs * num_t_tiles + 7u) / 8u, (tc * H_ + 255u) / 256u);
      enc.set_compute_pipeline_state(pipe_prep);
      enc.set_input_array(bound[0], 0);
      enc.set_input_array(bound[1], 1);
      bind_resident_input(enc, bound[2], inputs[2], 2);
      bind_resident_input(enc, bound[3], inputs[3], 3);
      bind_resident_input(enc, bound[4], inputs[4], 4);
      if (has_conv_in_) {
        enc.set_input_array(bound[conv_in_idx], 5);
      } else {
        enc.set_bytes(dummy, 5);
      }
      enc.set_output_array(q_hat, 6);
      enc.set_output_array(k_hat, 7);
      enc.set_output_array(v_act, 8);
      enc.set_output_array(g_buf, 9);
      enc.set_output_array(beta_buf, 10);
      if (is_last) {
        enc.set_output_array(outputs[1], 11);
      } else {
        enc.set_bytes(dummy, 11);
      }
      enc.set_bytes(params, 12);
      enc.dispatch_threadgroups(MTL::Size(prep_tgs, B, 1), MTL::Size(256, 1, 1));

      // Dispatch 2: WY-form Apple10 NAX scan (tc >= 16, n_H == 3) or v_splits=4 SIMD scan
      array& scan_out = is_last
          ? outputs[2]
          : ((chunk_idx & 1u) == 0u ? *state_ping : *state_pong);
      enc.set_compute_pipeline_state(use_wy_nax ? pipe_wy_nax : pipe_scan);
      enc.set_input_array(q_hat, 0);
      enc.set_input_array(k_hat, 1);
      enc.set_input_array(v_act, 2);
      enc.set_input_array(g_buf, 3);
      enc.set_input_array(beta_buf, 4);
      if (is_first) {
        if (has_rec_in_) {
          bind_resident_input(enc, bound[rec_in_idx], inputs[rec_in_idx], 5);
        } else {
          enc.set_bytes(dummy, 5);
        }
      } else {
        const array& scan_in = ((chunk_idx - 1u) & 1u) == 0u ? *state_ping : *state_pong;
        enc.set_input_array(scan_in, 5);
      }
      enc.set_output_array(o_tmp, 6);
      enc.set_output_array(scan_out, 7);
      enc.set_bytes(params, 8);
      enc.dispatch_threadgroups(MTL::Size(H_ * 4u, B, 1), MTL::Size(128, 1, 1));

      // Dispatch 3: Mamba2 output gate + per-head RMSNorm epilogue
      dispatch_gdp_gate_norm(
          enc, pipe_gate, o_tmp, bound[0], bound[5], inputs[5], outputs[0], params, H_, tc, B);
      t0 += tc;
    }
  }

 private:
  uint32_t H_;
  uint32_t n_H_;
  float decay_lower_bound_;
  float norm_eps_;
  bool has_conv_in_;
  bool has_rec_in_;
  bool norm_shared_;
};

// ============================================================================
// 3. DSA Primitives: KV+Index Store, Indexer Top-K, Paged MQA
// ============================================================================

static bool dsa_plane_is_aliasable_evaluated(const array& plane) {
  return mlx::core::metal_helpers::is_aligned_contiguous(plane);
}

class NemochonkDsaKvIndexStore final : public mlx::core::fast::Custom {
 public:
  NemochonkDsaKvIndexStore(Stream s, bool is_int8, bool fp8_round_idx)
      : Custom(s, [](std::vector<array>) -> std::vector<array> {
          throw std::runtime_error("NemochonkDsaKvIndexStore has no fallback");
        }),
        is_int8_(is_int8),
        fp8_round_idx_(fp8_round_idx) {}

  DEFINE_NAME(NemochonkDsaKvIndexStore)

  bool is_equivalent(const mlx::core::Primitive& other) const override {
    if (typeid(*this) != typeid(other)) {
      return false;
    }
    const auto& o = static_cast<const NemochonkDsaKvIndexStore&>(other);
    return is_int8_ == o.is_int8_ && fp8_round_idx_ == o.fp8_round_idx_;
  }

  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    // inputs: [k, v, k_idx, slot_mapping, key_cache, value_cache, index_cache, (k_scales, v_scales)?]
    std::vector<Shape> shapes{inputs[4].shape(), inputs[5].shape(), inputs[6].shape()};
    if (is_int8_) {
      shapes.push_back(inputs[7].shape());
      shapes.push_back(inputs[8].shape());
    }
    return shapes;
  }

  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error("NemochonkDsaKvIndexStore requires Metal");
  }

  std::vector<array> vjp(
      const std::vector<array>&,
      const std::vector<array>&,
      const std::vector<int>&,
      const std::vector<array>&) override {
    throw std::runtime_error("NemochonkDsaKvIndexStore is inference-only");
  }

  void eval_gpu(const std::vector<array>& inputs, std::vector<array>& outputs) override {
    auto& s = stream();
    auto& d = mlx::core::metal::device(s.device);

    // Validate ALL destination cache planes upfront BEFORE aliasing ANY plane
    // or encoding work so a mixed-layout cache never partially mutates shared planes.
    const size_t num_dst = is_int8_ ? 5u : 3u;
    for (size_t i = 0u; i < num_dst; ++i) {
      if (!dsa_plane_is_aliasable_evaluated(inputs[4u + i])) {
        throw std::runtime_error(
            "NemochonkDsaKvIndexStore: all destination cache planes must be "
            "16-byte aligned and row-contiguous for in-place update");
      }
    }

    auto& enc = mlx::core::metal::get_command_encoder(s);

    const array k_b = mlx::core::metal_helpers::ensure_aligned_contiguous(inputs[0], s, enc);
    const array v_b = mlx::core::metal_helpers::ensure_aligned_contiguous(inputs[1], s, enc);
    const array ki_b = mlx::core::metal_helpers::ensure_aligned_contiguous(inputs[2], s, enc);
    const array sm_b = mlx::core::metal_helpers::ensure_aligned_contiguous(inputs[3], s, enc);

    auto alias_pool_out = [&](const array& src, array& dst) -> array {
      dst.copy_shared_buffer(src);
      return make_zero_budget_view(dst);
    };

    array k_view = alias_pool_out(inputs[4], outputs[0]);
    array v_view = alias_pool_out(inputs[5], outputs[1]);
    array idx_view = alias_pool_out(inputs[6], outputs[2]);
    std::optional<array> ks_view;
    std::optional<array> vs_view;
    if (is_int8_) {
      ks_view.emplace(alias_pool_out(inputs[7], outputs[3]));
      vs_view.emplace(alias_pool_out(inputs[8], outputs[4]));
    }

    const uint32_t T = static_cast<uint32_t>(k_b.shape(0));
    const uint32_t nb = static_cast<uint32_t>(inputs[4].shape(0));
    const uint32_t block_size = static_cast<uint32_t>(inputs[4].shape(2));
    uint32_t flags = 0u;
    if (is_int8_) flags |= (1u << 0u);
    if (fp8_round_idx_) flags |= (1u << 1u);

    const NemochonkDsaStoreParams params{T, nb, block_size, 256u, 128u, flags, 0u, 0u};
    const uint32_t dummy = 0u;
    auto* pipe = get_nc_pipe(d, NcKernel::DsaKvIndexStore).pipe;
    enc.set_compute_pipeline_state(pipe);
    enc.set_input_array(k_b, 0);
    enc.set_input_array(v_b, 1);
    enc.set_input_array(ki_b, 2);
    enc.set_input_array(sm_b, 3);
    enc.set_output_array(k_view, 4);
    enc.set_output_array(v_view, 5);
    if (is_int8_) {
      enc.set_output_array(*ks_view, 6);
      enc.set_output_array(*vs_view, 7);
    } else {
      enc.set_bytes(dummy, 6);
      enc.set_bytes(dummy, 7);
    }
    enc.set_output_array(idx_view, 8);
    enc.set_bytes(params, 9);
    enc.dispatch_threadgroups(MTL::Size(T, 1, 1), MTL::Size(96, 1, 1));
  }

 private:
  bool is_int8_;
  bool fp8_round_idx_;
};

static bool dsa_plane_can_update_in_place_eager(const array& plane) {
  if (plane.status() != array::Status::unscheduled || !plane.has_primitive()) {
    return dsa_plane_is_aliasable_evaluated(plane);
  }
  const auto& prim = plane.primitive();
  if (typeid(prim) == typeid(NemochonkDsaKvIndexStore)) {
    return true;
  }
  if (typeid(prim) == typeid(mlx::core::StopGradient) ||
      typeid(prim) == typeid(mlx::core::Depends)) {
    return !plane.inputs().empty() &&
           dsa_plane_can_update_in_place_eager(plane.inputs()[0]);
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

class NemochonkDsaIndexerTopk final : public mlx::core::fast::Custom {
 public:
  NemochonkDsaIndexerTopk(
      Stream s,
      uint32_t topk,
      float scale,
      bool fp8_round_q,
      uint32_t max_seq_len_hint,
      bool has_overlay = false)
      : Custom(s, [](std::vector<array>) -> std::vector<array> {
          throw std::runtime_error("NemochonkDsaIndexerTopk has no fallback");
        }),
        topk_(topk),
        scale_(scale),
        fp8_round_q_(fp8_round_q),
        max_seq_len_hint_(max_seq_len_hint),
        has_overlay_(has_overlay) {}

  DEFINE_NAME(NemochonkDsaIndexerTopk)

  bool is_equivalent(const mlx::core::Primitive& other) const override {
    if (typeid(*this) != typeid(other)) {
      return false;
    }
    const auto& o = static_cast<const NemochonkDsaIndexerTopk&>(other);
    return topk_ == o.topk_ && scale_ == o.scale_ && fp8_round_q_ == o.fp8_round_q_ &&
           max_seq_len_hint_ == o.max_seq_len_hint_ && has_overlay_ == o.has_overlay_;
  }

  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    return {Shape{inputs[0].shape(0), static_cast<int>(topk_)}};
  }

  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error("NemochonkDsaIndexerTopk requires Metal");
  }

  std::vector<array> vjp(
      const std::vector<array>&,
      const std::vector<array>&,
      const std::vector<int>&,
      const std::vector<array>&) override {
    throw std::runtime_error("NemochonkDsaIndexerTopk is inference-only");
  }

  void eval_gpu(const std::vector<array>& inputs, std::vector<array>& outputs) override {
    auto& s = stream();
    auto& d = mlx::core::metal::device(s.device);
    auto& enc = mlx::core::metal::get_command_encoder(s);

    // inputs: [q_idx, weights, index_cache, block_tables, q_seq_ids, q_positions,
    //          (overlay_index_keys if has_overlay_)]
    std::vector<array> scratch;
    const auto& bound =
        mlx::core::metal_helpers::ensure_aligned_contiguous_ref(inputs, scratch, s, enc);
    outputs[0].set_data(mlx::core::allocator::malloc(outputs[0].nbytes()));

    const uint32_t Q = static_cast<uint32_t>(bound[0].shape(0));
    const uint32_t H_idx = static_cast<uint32_t>(bound[0].shape(1));
    const uint32_t num_pages = static_cast<uint32_t>(bound[2].shape(0));
    const uint32_t block_size = static_cast<uint32_t>(bound[2].shape(1));
    const uint32_t num_seqs = static_cast<uint32_t>(bound[3].shape(0));
    const uint32_t max_blocks = static_cast<uint32_t>(bound[3].shape(1));
    const uint32_t base_len = has_overlay_ ? block_size : 0u;
    const uint32_t overlay_len =
        has_overlay_ ? static_cast<uint32_t>(bound[6].shape(0)) : 0u;

    const uint64_t cap_keys64 = has_overlay_
        ? (static_cast<uint64_t>(base_len) + static_cast<uint64_t>(overlay_len))
        : (static_cast<uint64_t>(max_blocks) * static_cast<uint64_t>(block_size));
    uint32_t max_keys = static_cast<uint32_t>(std::min<uint64_t>(cap_keys64, 1000000000ull));
    if (max_seq_len_hint_ > 0u && max_seq_len_hint_ < max_keys) {
      max_keys = max_seq_len_hint_;
    }
    const uint32_t score_stride = std::max<uint32_t>(32u, round_up_32(max_keys));

    const auto& score_e = get_nc_pipe(d, NcKernel::DsaIndexerScore);
    const auto& select_e = get_nc_pipe(d, NcKernel::DsaIndexerSelectRadix11);
    const auto* part_e = try_get_nc_pipe_entry(d, NcKernel::DsaIndexerSelectRadix11Part);
    const auto* merge_e = try_get_nc_pipe_entry(d, NcKernel::DsaIndexerSelectRadix11Merge);
    const bool can_2stage =
        (part_e != nullptr && part_e->max_tg_threads >= 32u &&
         merge_e != nullptr && merge_e->max_tg_threads >= 32u);

    const bool apple10 = mlx::core::metal_helpers::supports_apple10_cached(d);
    const bool h_divides_16 =
        (H_idx == 1u || H_idx == 2u || H_idx == 4u || H_idx == 8u || H_idx == 16u);
    const uint32_t score_grid_x = (max_keys + 31u) / 32u;

    // Tile Q so the temporary FP32 scores buffer stays SLC-resident (<= 42 MiB -> tile_q = 192)
    // in the mid-context regime (`32K < max_keys <= 55K`), and <= 192 MiB elsewhere (tile_q = 256).
    const size_t bytes_per_row = static_cast<size_t>(score_stride) * sizeof(float);
    const size_t score_budget =
        (max_keys > 32768u && max_keys <= 55000u) ? (42ull << 20) : (192ull << 20);
    uint32_t max_tile_q = std::max<uint32_t>(
        1u, static_cast<uint32_t>(std::min<size_t>(256u, score_budget / bytes_per_row)));

    auto* pipe_fp8_round =
        fp8_round_q_ ? try_get_nc_pipe(d, NcKernel::DsaIndexerFp8RoundQ) : nullptr;
    const bool nax_eligible =
        apple10 && h_divides_16 && (!fp8_round_q_ || pipe_fp8_round != nullptr);
    auto* pipe_score_nax =
        nax_eligible ? try_get_nc_pipe(d, NcKernel::DsaIndexerScoreNax) : nullptr;
    auto* pipe_score_nax_q4 =
        nax_eligible ? try_get_nc_pipe(d, NcKernel::DsaIndexerScoreNaxQ4) : nullptr;

    const uint32_t nax_sg_bq = (pipe_score_nax != nullptr) ? (16u / H_idx) : 0u;
    const uint32_t nax_wave_q = 4u * nax_sg_bq; // 1 full 4-SG parallel wave (16 for H_idx=4)
    uint32_t nax_q_per_tg = nax_wave_q;
    if (pipe_score_nax != nullptr && std::min<uint32_t>(Q, max_tile_q) >= 48u) {
      // Reuse each staged 8 KiB `index_cache` tile across up to 4 parallel 4-SG waves
      // (up to 64 queries/TG for H_idx=4 -> 8x index_cache bandwidth reduction vs bq=8!)
      // while keeping >= 128 TGs (>= 3.2 TGs/core on 40-core M5 Max) for full saturation.
      uint32_t waves = 4u;
      while (waves > 1u) {
        const uint32_t super_bq = waves * nax_wave_q;
        if (max_tile_q >= super_bq && Q > (super_bq >> 1u)) {
          const uint32_t aligned_max =
              (Q > max_tile_q) ? ((max_tile_q / super_bq) * super_bq) : max_tile_q;
          const uint32_t eff_tile_q = std::min<uint32_t>(Q, aligned_max);
          const uint32_t grid_q = (eff_tile_q + super_bq - 1u) / super_bq;
          if (static_cast<uint64_t>(grid_q) * static_cast<uint64_t>(score_grid_x) >= 128ull) {
            break;
          }
        }
        waves >>= 1u;
      }
      nax_q_per_tg = waves * nax_wave_q;
      // Align `max_tile_q` down to a multiple of `nax_q_per_tg` on multi-tile
      // prefills so intermediate tiles never leave ragged query tails.
      if (Q > max_tile_q && max_tile_q >= nax_q_per_tg) {
        max_tile_q = (max_tile_q / nax_q_per_tg) * nax_q_per_tg;
      }
    }
    const uint32_t tile_q = std::min<uint32_t>(Q, max_tile_q);
    const bool need_score = (score_grid_x > 0u) && (max_keys > topk_);

    array scores_tmp({static_cast<int>(need_score ? tile_q : 1u),
                      static_cast<int>(need_score ? score_stride : 1u)},
                     mlx::core::float32, nullptr, {});
    scores_tmp.set_data(mlx::core::allocator::malloc(scores_tmp.nbytes()));
    enc.add_temporary(scores_tmp);

    const uint32_t desired_threads = (max_keys <= 4096u) ? 256u : ((max_keys <= 16384u) ? 512u : 1024u);
    const uint32_t tg_threads = choose_pow2_threads(select_e.max_tg_threads, desired_threads);

    uint32_t flags = 0u;
    if (bound[1].dtype() == mlx::core::float32) flags |= (1u << 0u);
    if (fp8_round_q_) flags |= (1u << 1u);

    const bool any_nax_possible =
        (pipe_score_nax_q4 != nullptr && tile_q >= 4u) ||
        (pipe_score_nax != nullptr && tile_q >= 8u);

    // 1-shot FP8 E4M3FN + UE8M0 pre-round for NAX and long-context SIMD scoring
    // (~2-4.5 us total, avoiding thousands of redundant FP8 round-trips per key tile).
    std::optional<array> q_rounded;
    if (need_score && fp8_round_q_ && pipe_fp8_round != nullptr &&
        (any_nax_possible || score_grid_x > 16u)) {
      array q_tmp(bound[0].shape(), mlx::core::bfloat16, nullptr, {});
      q_tmp.set_data(mlx::core::allocator::malloc(q_tmp.nbytes()));
      enc.add_temporary(q_tmp);
      const uint32_t total_q_rows = Q * H_idx;
      enc.set_compute_pipeline_state(pipe_fp8_round);
      enc.set_input_array(bound[0], 0);
      enc.set_output_array(q_tmp, 1);
      enc.set_bytes(total_q_rows, 2);
      enc.dispatch_threadgroups(MTL::Size((total_q_rows + 3u) / 4u, 1, 1), MTL::Size(128, 1, 1));
      q_rounded.emplace(std::move(q_tmp));
    }

    const uint32_t dummy = 0u;

    struct Stage2Plan {
      bool active = false;
      uint32_t num_parts = 1u;
      uint32_t tg_part = 256u;
      uint32_t tg_merge = 256u;
    };
    const uint32_t part_max_tg =
        can_2stage ? choose_pow2_threads(part_e->max_tg_threads, 1024u) : 0u;
    const uint32_t part_cache_cap = 16u * part_max_tg;
    auto plan_2stage = [&](uint32_t nq) -> Stage2Plan {
      Stage2Plan pl;
      if (!need_score || !can_2stage || max_keys < 2u * topk_ || topk_ > 8192u) {
        return pl;
      }
      //   - Decode/verify (`nq < 40 && max_keys > 16384`): parallelize across 2..8 parts
      //     to saturate 40 GPU cores and keep partitions in register/SRAM caches.
      //   - Mid/long prefill (`max_keys > 32768`):
      //     * For `max_keys <= 126976`: partition into `clamp(ceil(max_keys / part_cache_cap), 2, 8)`
      //       so every partition fits in `pass1_keys` registers (`cache_pass1 = true`, 1 read of
      //       `scores_tmp` instead of 3!) and Stage 2 fits 100% in TG SRAM.
      //     * For `max_keys > 126976`: partition so every chunk <= 126,976 (zero scatter spill!).
      //   - Keep `num_parts <= 8` and `num_parts * topk <= 16384` so Stage 2 always fits
      //     100% inside register `pass1_keys` and TG SRAM `cache_scatter`.
      const bool is_decode_2stage = (nq < 40u && max_keys > 16384u);
      const bool is_prefill_2stage = (max_keys > 126976u);
      if (!is_decode_2stage && !is_prefill_2stage) {
        return pl;
      }
      const uint32_t max_p = std::min<uint32_t>(
          8u, std::min<uint32_t>(16384u / topk_, max_keys / topk_));
      uint32_t want_p = 2u;
      if (is_decode_2stage) {
        const uint32_t cache_p =
            (part_cache_cap > 0u) ? ((max_keys + part_cache_cap - 1u) / part_cache_cap) : 2u;
        const uint32_t occ_p = (40u + nq - 1u) / nq;
        want_p = std::max<uint32_t>(2u, std::max(cache_p, occ_p));
      } else if (max_keys <= 126976u && part_cache_cap > 0u) {
        want_p = std::clamp<uint32_t>(
            (max_keys + part_cache_cap - 1u) / part_cache_cap, 2u, 8u);
      } else {
        want_p = std::max<uint32_t>(2u, (max_keys + 65535u) / 65536u);
      }
      const uint32_t num_parts = std::min(max_p, want_p);
      constexpr uint64_t kMaxCandElems = 4ull << 20; // 32 MiB cap across ids+scores (reused!)
      if (num_parts < 2u ||
          static_cast<uint64_t>(nq) * static_cast<uint64_t>(num_parts) *
                  static_cast<uint64_t>(topk_) >
              kMaxCandElems) {
        return pl;
      }
      const uint32_t max_chunk = (max_keys + num_parts - 1u) / num_parts;
      const uint32_t desired_part =
          (max_chunk <= 4096u) ? 256u : ((max_chunk <= 8192u) ? 512u : 1024u);
      const uint32_t total_cands = num_parts * topk_;
      const uint32_t desired_merge =
          (total_cands <= 4096u) ? 256u : ((total_cands <= 8192u) ? 512u : 1024u);
      pl.active = true;
      pl.num_parts = num_parts;
      pl.tg_part = choose_pow2_threads(part_e->max_tg_threads, desired_part);
      pl.tg_merge = choose_pow2_threads(merge_e->max_tg_threads, desired_merge);
      return pl;
    };

    // Allocate ONE reusable candidate pair across all query tiles (no per-tile growth!).
    uint64_t max_cand_elems = 0ull;
    for (uint32_t q0 = 0u; q0 < Q; q0 += tile_q) {
      const uint32_t nq = std::min<uint32_t>(tile_q, Q - q0);
      const auto pl = plan_2stage(nq);
      if (pl.active) {
        max_cand_elems = std::max<uint64_t>(
            max_cand_elems,
            static_cast<uint64_t>(nq) * static_cast<uint64_t>(pl.num_parts) *
                static_cast<uint64_t>(topk_));
      }
    }
    std::optional<array> cand_ids_tmp;
    std::optional<array> cand_scores_tmp;
    if (max_cand_elems > 0ull) {
      array c_ids({static_cast<int>(max_cand_elems)}, mlx::core::int32, nullptr, {});
      array c_scores({static_cast<int>(max_cand_elems)}, mlx::core::float32, nullptr, {});
      c_ids.set_data(mlx::core::allocator::malloc(c_ids.nbytes()));
      c_scores.set_data(mlx::core::allocator::malloc(c_scores.nbytes()));
      enc.add_temporary(c_ids);
      enc.add_temporary(c_scores);
      cand_ids_tmp.emplace(std::move(c_ids));
      cand_scores_tmp.emplace(std::move(c_scores));
    }

    for (uint32_t q0 = 0u; q0 < Q; q0 += tile_q) {
      const uint32_t nq = std::min<uint32_t>(tile_q, Q - q0);
      const bool use_nax_prefill =
          (pipe_score_nax != nullptr) &&
          (nq >= 48u || (pipe_score_nax_q4 == nullptr && nq >= 8u));
      const bool use_nax_q4 =
          !use_nax_prefill && (pipe_score_nax_q4 != nullptr) && (nq >= 4u);
      const uint32_t q4_bq = use_nax_q4 ? std::min<uint32_t>(4u, 16u / H_idx) : 0u;
      const uint32_t nax_bq = use_nax_prefill ? nax_sg_bq : q4_bq;
      const uint32_t super_bq = use_nax_prefill ? nax_q_per_tg : q4_bq;
      const uint32_t score_grid_y = use_nax_q4
          ? ((score_grid_x <= 160u)
                 ? score_grid_x
                 : std::max<uint32_t>(160u, (score_grid_x + 7u) / 8u))
          : 0u;
      const uint32_t score_flags =
          q_rounded.has_value() ? (flags & ~(1u << 1u)) : flags;
      const NemochonkDsaIndexerParams params{
          nq, q0, H_idx, 128u, topk_, max_keys, score_stride, block_size,
          num_pages, max_blocks, num_seqs, tg_threads, scale_, score_flags,
          nax_bq, super_bq, 0u, base_len, overlay_len, score_grid_y};

      // Dispatch 1: Score
      //   - nq >= 48: Apple10 NAX Prefill (`super_bq` up to 64, 4-SG shared tile.k)
      //   - 4 <= nq < 48: Apple10 NAX Q4 (`q4_bq` <= 4, persistent Q-resident per-seq NAX)
      //   - nq < 4: Coalesced 8-SG SIMD scorer
      if (need_score) {
        auto* score_pipe = use_nax_prefill
            ? pipe_score_nax
            : (use_nax_q4 ? pipe_score_nax_q4 : score_e.pipe);
        enc.set_compute_pipeline_state(score_pipe);
        enc.set_input_array(q_rounded.has_value() ? *q_rounded : bound[0], 0);
        enc.set_input_array(bound[1], 1);
        bind_resident_input(enc, bound[2], inputs[2], 2);
        enc.set_input_array(bound[3], 3);
        enc.set_input_array(bound[4], 4);
        enc.set_input_array(bound[5], 5);
        enc.set_output_array(scores_tmp, 6);
        enc.set_bytes(params, 7);
        if (has_overlay_) {
          enc.set_input_array(bound[6], 8);
        } else {
          enc.set_bytes(dummy, 8);
        }
        if (use_nax_prefill) {
          enc.dispatch_threadgroups(
              MTL::Size((nq + super_bq - 1u) / super_bq, score_grid_x, 1),
              MTL::Size(128, 1, 1));
        } else if (use_nax_q4) {
          enc.dispatch_threadgroups(
              MTL::Size((nq + q4_bq - 1u) / q4_bq, score_grid_y, 1),
              MTL::Size(128, 1, 1));
        } else {
          enc.dispatch_threadgroups(MTL::Size(score_grid_x, nq, 1), MTL::Size(256, 1, 1));
        }
      }

      // Dispatch 2: Signed-Float 11-bit Radix Top-K Selection (2-stage parallel or 1-stage)
      const auto pl = plan_2stage(nq);
      if (pl.active) {
        NemochonkDsaIndexerParams part_params = params;
        part_params.tg_threads = pl.tg_part;
        part_params.num_parts = pl.num_parts;
        enc.set_compute_pipeline_state(part_e->pipe);
        enc.set_input_array(scores_tmp, 0);
        enc.set_input_array(bound[5], 1);
        enc.set_output_array(*cand_ids_tmp, 2);
        enc.set_output_array(*cand_scores_tmp, 3);
        enc.set_bytes(part_params, 4);
        enc.dispatch_threadgroups(
            MTL::Size(nq, pl.num_parts, 1), MTL::Size(pl.tg_part, 1, 1));

        NemochonkDsaIndexerParams merge_params = params;
        merge_params.tg_threads = pl.tg_merge;
        merge_params.num_parts = pl.num_parts;
        enc.set_compute_pipeline_state(merge_e->pipe);
        enc.set_input_array(*cand_ids_tmp, 0);
        enc.set_input_array(*cand_scores_tmp, 1);
        enc.set_input_array(bound[5], 2);
        enc.set_output_array(outputs[0], 3);
        enc.set_bytes(merge_params, 4);
        enc.dispatch_threadgroups(MTL::Size(nq, 1, 1), MTL::Size(pl.tg_merge, 1, 1));
      } else {
        enc.set_compute_pipeline_state(select_e.pipe);
        enc.set_input_array(scores_tmp, 0);
        enc.set_input_array(bound[5], 1);
        enc.set_output_array(outputs[0], 2);
        enc.set_bytes(params, 3);
        enc.dispatch_threadgroups(MTL::Size(nq, 1, 1), MTL::Size(tg_threads, 1, 1));
      }
    }
  }

 private:
  uint32_t topk_;
  float scale_;
  bool fp8_round_q_;
  uint32_t max_seq_len_hint_;
  bool has_overlay_;
};

class NemochonkDsaPagedMqa final : public mlx::core::fast::Custom {
 public:
  NemochonkDsaPagedMqa(
      Stream s,
      float sm_scale,
      bool is_int8,
      bool use_sparse,
      uint32_t max_seq_len_hint)
      : Custom(s, [](std::vector<array>) -> std::vector<array> {
          throw std::runtime_error("NemochonkDsaPagedMqa has no fallback");
        }),
        sm_scale_(sm_scale),
        is_int8_(is_int8),
        use_sparse_(use_sparse),
        max_seq_len_hint_(max_seq_len_hint) {}

  DEFINE_NAME(NemochonkDsaPagedMqa)

  bool is_equivalent(const mlx::core::Primitive& other) const override {
    if (typeid(*this) != typeid(other)) {
      return false;
    }
    const auto& o = static_cast<const NemochonkDsaPagedMqa&>(other);
    return sm_scale_ == o.sm_scale_ && is_int8_ == o.is_int8_ &&
           use_sparse_ == o.use_sparse_ && max_seq_len_hint_ == o.max_seq_len_hint_;
  }

  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    return {inputs[0].shape()};
  }

  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error("NemochonkDsaPagedMqa requires Metal");
  }

  std::vector<array> vjp(
      const std::vector<array>&,
      const std::vector<array>&,
      const std::vector<int>&,
      const std::vector<array>&) override {
    throw std::runtime_error("NemochonkDsaPagedMqa is inference-only");
  }

  void eval_gpu(const std::vector<array>& inputs, std::vector<array>& outputs) override {
    auto& s = stream();
    auto& d = mlx::core::metal::device(s.device);
    auto& enc = mlx::core::metal::get_command_encoder(s);

    // inputs: [q, key_cache, value_cache, block_tables, q_seq_ids, q_positions,
    //          (k_scales, v_scales if is_int8), (topk_indices if use_sparse)]
    std::vector<array> scratch;
    const auto& bound =
        mlx::core::metal_helpers::ensure_aligned_contiguous_ref(inputs, scratch, s, enc);
    outputs[0].set_data(mlx::core::allocator::malloc(outputs[0].nbytes()));

    size_t idx = 6u;
    const size_t ks_idx = is_int8_ ? idx++ : 0u;
    const size_t vs_idx = is_int8_ ? idx++ : 0u;
    const size_t tk_idx = use_sparse_ ? idx++ : 0u;

    const uint32_t Q = static_cast<uint32_t>(bound[0].shape(0));
    const uint32_t H_q = static_cast<uint32_t>(bound[0].shape(1));
    const uint32_t head_groups = (H_q + 1u) / 2u; // 2 Q-heads/TG -> 8 head groups for H_q=16
    const uint32_t num_pages = static_cast<uint32_t>(bound[1].shape(0));
    const uint32_t block_size = static_cast<uint32_t>(bound[1].shape(2));
    const uint32_t num_seqs = static_cast<uint32_t>(bound[3].shape(0));
    const uint32_t max_blocks = static_cast<uint32_t>(bound[3].shape(1));
    const uint32_t topk = use_sparse_ ? static_cast<uint32_t>(bound[tk_idx].shape(1)) : 0u;

    const uint64_t cap_keys64 = static_cast<uint64_t>(max_blocks) * static_cast<uint64_t>(block_size);
    uint32_t max_keys = static_cast<uint32_t>(std::min<uint64_t>(cap_keys64, 1000000000ull));
    if (max_seq_len_hint_ > 0u && max_seq_len_hint_ < max_keys) {
      max_keys = max_seq_len_hint_;
    }

    uint32_t flags = 0u;
    if (is_int8_) flags |= (1u << 0u);
    if (use_sparse_) flags |= (1u << 1u);
    const uint32_t dummy = 0u;

    // Apple10+ NAX Tiled Prefill MQA only above the measured M5 Max crossover vs Split-K:
    //   - Sparse NAX (Q TGs, 128t, 19.5 KiB): Split-K wins 1.34x-3.70x at Q=8..24
    //     (96..192 TGs vs 8..24 TGs); Sparse NAX takes over at Q >= 32 (1.08x-2.35x+ faster).
    //   - Dense NAX (ceil(Q/4) TGs, 256t, 29 KiB): Split-K wins 1.28x-2.67x at Q=8..24
    //     and beats Dense NAX's serial mixed-seq fallback whenever average queries/seq < 16;
    //     Dense NAX takes over at Q >= 48 with Q >= num_seqs * 16 (1.41x-3.58x+ faster).
    const bool use_nax_prefill = (H_q == 16u) &&
        (use_sparse_ ? (Q >= 32u) : (Q >= 48u && Q >= num_seqs * 16u)) &&
        mlx::core::metal_helpers::supports_apple10_cached(d);
    if (use_nax_prefill) {
      // When every 32-token tile fits inside one contiguous physical page
      // (`block_size % 32 == 0` for paged pools or `max_blocks == 1` for flat
      // single-page views), BF16 dense prefill reads K/V directly from device
      // memory (13.1 KiB TG -> 2 TGs/core, 3 barriers/tile vs 29.7 KiB / 5).
      const bool use_direct_bf16_kv =
          !use_sparse_ && !is_int8_ &&
          ((block_size % 32u) == 0u || max_blocks == 1u);
      const NcKernel nax_k = use_sparse_
          ? (is_int8_ ? NcKernel::DsaPagedMqaPrefillSparseNaxI8
                      : NcKernel::DsaPagedMqaPrefillSparseNaxBf16)
          : (is_int8_ ? NcKernel::DsaPagedMqaPrefillDenseNaxI8
                      : (use_direct_bf16_kv
                             ? NcKernel::DsaPagedMqaPrefillDenseNaxBf16Direct
                             : NcKernel::DsaPagedMqaPrefillDenseNaxBf16));
      auto* pipe_nax = try_get_nc_pipe(d, nax_k);
      if (!pipe_nax && use_direct_bf16_kv) {
        pipe_nax = try_get_nc_pipe(d, NcKernel::DsaPagedMqaPrefillDenseNaxBf16);
      }
      if (pipe_nax) {
        const NemochonkDsaMqaParams params{
            Q, H_q, head_groups, 256u, block_size, num_pages, max_blocks, num_seqs,
            topk, 1u, max_keys, sm_scale_, flags, 0u, 0u, 0u};
        enc.set_compute_pipeline_state(pipe_nax);
        enc.set_input_array(bound[0], 0);
        bind_resident_input(enc, bound[1], inputs[1], 1);
        bind_resident_input(enc, bound[2], inputs[2], 2);
        if (is_int8_) {
          bind_resident_input(enc, bound[ks_idx], inputs[ks_idx], 3);
          bind_resident_input(enc, bound[vs_idx], inputs[vs_idx], 4);
        } else {
          enc.set_bytes(dummy, 3);
          enc.set_bytes(dummy, 4);
        }
        enc.set_input_array(bound[3], 5);
        enc.set_input_array(bound[4], 6);
        enc.set_input_array(bound[5], 7);
        if (use_sparse_) {
          enc.set_input_array(bound[tk_idx], 8);
          enc.set_output_array(outputs[0], 9);
          enc.set_bytes(params, 10);
          enc.dispatch_threadgroups(MTL::Size(Q, 1, 1), MTL::Size(128, 1, 1));
        } else {
          enc.set_output_array(outputs[0], 8);
          enc.set_bytes(params, 9);
          enc.dispatch_threadgroups(MTL::Size((Q + 3u) / 4u, 1, 1), MTL::Size(256, 1, 1));
        }
        return;
      }
    }

    const uint32_t work_keys = use_sparse_ ? topk : max_keys;
    uint32_t k_splits = 1u;
    if (Q * head_groups < 80u && work_keys >= 128u) {
      const uint32_t min_splits = (80u + Q * head_groups - 1u) / (Q * head_groups);
      const uint32_t max_splits = std::max(2u, work_keys / 32u);
      k_splits = std::max(2u, std::min({16u, min_splits, max_splits}));
      if (Q == 1u && work_keys >= 512u) {
        k_splits = std::max(k_splits, std::min(16u, work_keys / 128u));
      }
    }

    const NemochonkDsaMqaParams params{
        Q, H_q, head_groups, 256u, block_size, num_pages, max_blocks, num_seqs,
        topk, k_splits, max_keys, sm_scale_, flags, 0u, 0u, 0u};

    auto* pipe_s1 =
        get_nc_pipe(d, is_int8_ ? NcKernel::DsaPagedMqaSplitkI8 : NcKernel::DsaPagedMqaSplitkBf16)
            .pipe;

    if (k_splits == 1u) {
      enc.set_compute_pipeline_state(pipe_s1);
      enc.set_input_array(bound[0], 0);
      bind_resident_input(enc, bound[1], inputs[1], 1);
      bind_resident_input(enc, bound[2], inputs[2], 2);
      if (is_int8_) {
        bind_resident_input(enc, bound[ks_idx], inputs[ks_idx], 3);
        bind_resident_input(enc, bound[vs_idx], inputs[vs_idx], 4);
      } else {
        enc.set_bytes(dummy, 3);
        enc.set_bytes(dummy, 4);
      }
      enc.set_input_array(bound[3], 5);
      enc.set_input_array(bound[4], 6);
      enc.set_input_array(bound[5], 7);
      if (use_sparse_) {
        enc.set_input_array(bound[tk_idx], 8);
      } else {
        enc.set_bytes(dummy, 8);
      }
      enc.set_output_array(outputs[0], 9);
      enc.set_bytes(dummy, 10);
      enc.set_bytes(dummy, 11);
      enc.set_bytes(dummy, 12);
      enc.set_bytes(params, 13);
      enc.dispatch_threadgroups(MTL::Size(Q, head_groups, 1), MTL::Size(256, 1, 1));
    } else {
      array partial_o({static_cast<int>(Q), static_cast<int>(H_q), static_cast<int>(k_splits), 256},
                      mlx::core::float32, nullptr, {});
      array partial_m({static_cast<int>(Q), static_cast<int>(H_q), static_cast<int>(k_splits)},
                      mlx::core::float32, nullptr, {});
      array partial_l({static_cast<int>(Q), static_cast<int>(H_q), static_cast<int>(k_splits)},
                      mlx::core::float32, nullptr, {});
      for (array* tmp : {&partial_o, &partial_m, &partial_l}) {
        tmp->set_data(mlx::core::allocator::malloc(tmp->nbytes()));
        enc.add_temporary(*tmp);
      }

      enc.set_compute_pipeline_state(pipe_s1);
      enc.set_input_array(bound[0], 0);
      bind_resident_input(enc, bound[1], inputs[1], 1);
      bind_resident_input(enc, bound[2], inputs[2], 2);
      if (is_int8_) {
        bind_resident_input(enc, bound[ks_idx], inputs[ks_idx], 3);
        bind_resident_input(enc, bound[vs_idx], inputs[vs_idx], 4);
      } else {
        enc.set_bytes(dummy, 3);
        enc.set_bytes(dummy, 4);
      }
      enc.set_input_array(bound[3], 5);
      enc.set_input_array(bound[4], 6);
      enc.set_input_array(bound[5], 7);
      if (use_sparse_) {
        enc.set_input_array(bound[tk_idx], 8);
      } else {
        enc.set_bytes(dummy, 8);
      }
      enc.set_bytes(dummy, 9);
      enc.set_output_array(partial_o, 10);
      enc.set_output_array(partial_m, 11);
      enc.set_output_array(partial_l, 12);
      enc.set_bytes(params, 13);
      enc.dispatch_threadgroups(MTL::Size(Q, head_groups, k_splits), MTL::Size(256, 1, 1));

      auto* pipe_s2 = get_nc_pipe(d, NcKernel::DsaPagedMqaReduce).pipe;
      enc.set_compute_pipeline_state(pipe_s2);
      enc.set_input_array(partial_o, 0);
      enc.set_input_array(partial_m, 1);
      enc.set_input_array(partial_l, 2);
      enc.set_output_array(outputs[0], 3);
      enc.set_bytes(params, 4);
      enc.dispatch_threadgroups(MTL::Size(Q, H_q, 1), MTL::Size(256, 1, 1));
    }
  }

 private:
  float sm_scale_;
  bool is_int8_;
  bool use_sparse_;
  uint32_t max_seq_len_hint_;
};

class NemochonkDsaFlatOverlayMqa final : public mlx::core::fast::Custom {
 public:
  NemochonkDsaFlatOverlayMqa(
      Stream s,
      uint32_t start_pos,
      float sm_scale,
      bool has_ov,
      bool use_sparse)
      : Custom(s, [](std::vector<array>) -> std::vector<array> {
          throw std::runtime_error("NemochonkDsaFlatOverlayMqa has no fallback");
        }),
        start_pos_(start_pos),
        sm_scale_(sm_scale),
        has_ov_(has_ov),
        use_sparse_(use_sparse) {}

  DEFINE_NAME(NemochonkDsaFlatOverlayMqa)

  bool is_equivalent(const mlx::core::Primitive& other) const override {
    if (typeid(*this) != typeid(other)) {
      return false;
    }
    const auto& o = static_cast<const NemochonkDsaFlatOverlayMqa&>(other);
    return start_pos_ == o.start_pos_ && sm_scale_ == o.sm_scale_ &&
           has_ov_ == o.has_ov_ && use_sparse_ == o.use_sparse_;
  }

  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    return {inputs[0].shape()};
  }

  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error("NemochonkDsaFlatOverlayMqa requires Metal");
  }

  std::vector<array> vjp(
      const std::vector<array>&,
      const std::vector<array>&,
      const std::vector<int>&,
      const std::vector<array>&) override {
    throw std::runtime_error("NemochonkDsaFlatOverlayMqa is inference-only");
  }

  void eval_gpu(const std::vector<array>& inputs, std::vector<array>& outputs) override {
    auto& s = stream();
    auto& d = mlx::core::metal::device(s.device);
    auto& enc = mlx::core::metal::get_command_encoder(s);

    // inputs: [q, k_base, v_base, (k_ov, v_ov if has_ov_), (topk_indices if use_sparse_)]
    std::vector<array> scratch;
    const auto& bound =
        mlx::core::metal_helpers::ensure_aligned_contiguous_ref(inputs, scratch, s, enc);
    outputs[0].set_data(mlx::core::allocator::malloc(outputs[0].nbytes()));

    size_t idx = 3u;
    const size_t kov_idx = has_ov_ ? idx++ : 0u;
    const size_t vov_idx = has_ov_ ? idx++ : 0u;
    const size_t tk_idx = use_sparse_ ? idx++ : 0u;

    const uint32_t Q = static_cast<uint32_t>(bound[0].shape(0));
    const uint32_t H_q = static_cast<uint32_t>(bound[0].shape(1));
    const uint32_t head_groups = (H_q + 1u) / 2u;
    const uint32_t base_len = static_cast<uint32_t>(bound[1].shape(0));
    const uint32_t ov_len = has_ov_ ? static_cast<uint32_t>(bound[kov_idx].shape(0)) : 0u;
    const uint32_t topk = use_sparse_ ? static_cast<uint32_t>(bound[tk_idx].shape(1)) : 0u;
    const uint32_t total_len = base_len + ov_len;
    const uint32_t work_keys = use_sparse_ ? topk : std::min(total_len, start_pos_ + Q);

    uint32_t k_splits = 1u;
    if (Q * head_groups < 80u && work_keys >= 128u) {
      const uint32_t min_splits = (80u + Q * head_groups - 1u) / (Q * head_groups);
      const uint32_t max_splits = std::max(2u, work_keys / 32u);
      k_splits = std::max(2u, std::min({16u, min_splits, max_splits}));
      if (Q == 1u && work_keys >= 512u) {
        k_splits = std::max(k_splits, std::min(16u, work_keys / 128u));
      }
    }

    const uint32_t flags = use_sparse_ ? 1u : 0u;
    const NemochonkDsaFlatOverlayParams params{
        Q, H_q, head_groups, 256u, base_len, ov_len, topk, k_splits, start_pos_, sm_scale_,
        flags, 0u};
    const uint32_t dummy = 0u;

    auto* pipe_s1 = get_nc_pipe(d, NcKernel::DsaFlatOverlayMqaSplitk).pipe;
    if (k_splits == 1u) {
      enc.set_compute_pipeline_state(pipe_s1);
      enc.set_input_array(bound[0], 0);
      bind_resident_input(enc, bound[1], inputs[1], 1);
      bind_resident_input(enc, bound[2], inputs[2], 2);
      if (has_ov_) {
        enc.set_input_array(bound[kov_idx], 3);
        enc.set_input_array(bound[vov_idx], 4);
      } else {
        enc.set_bytes(dummy, 3);
        enc.set_bytes(dummy, 4);
      }
      if (use_sparse_) {
        enc.set_input_array(bound[tk_idx], 5);
      } else {
        enc.set_bytes(dummy, 5);
      }
      enc.set_output_array(outputs[0], 6);
      enc.set_bytes(dummy, 7);
      enc.set_bytes(dummy, 8);
      enc.set_bytes(dummy, 9);
      enc.set_bytes(params, 10);
      enc.dispatch_threadgroups(MTL::Size(Q, head_groups, 1), MTL::Size(256, 1, 1));
    } else {
      array partial_o({static_cast<int>(Q), static_cast<int>(H_q), static_cast<int>(k_splits), 256},
                      mlx::core::float32, nullptr, {});
      array partial_m({static_cast<int>(Q), static_cast<int>(H_q), static_cast<int>(k_splits)},
                      mlx::core::float32, nullptr, {});
      array partial_l({static_cast<int>(Q), static_cast<int>(H_q), static_cast<int>(k_splits)},
                      mlx::core::float32, nullptr, {});
      for (array* tmp : {&partial_o, &partial_m, &partial_l}) {
        tmp->set_data(mlx::core::allocator::malloc(tmp->nbytes()));
        enc.add_temporary(*tmp);
      }

      enc.set_compute_pipeline_state(pipe_s1);
      enc.set_input_array(bound[0], 0);
      bind_resident_input(enc, bound[1], inputs[1], 1);
      bind_resident_input(enc, bound[2], inputs[2], 2);
      if (has_ov_) {
        enc.set_input_array(bound[kov_idx], 3);
        enc.set_input_array(bound[vov_idx], 4);
      } else {
        enc.set_bytes(dummy, 3);
        enc.set_bytes(dummy, 4);
      }
      if (use_sparse_) {
        enc.set_input_array(bound[tk_idx], 5);
      } else {
        enc.set_bytes(dummy, 5);
      }
      enc.set_bytes(dummy, 6);
      enc.set_output_array(partial_o, 7);
      enc.set_output_array(partial_m, 8);
      enc.set_output_array(partial_l, 9);
      enc.set_bytes(params, 10);
      enc.dispatch_threadgroups(MTL::Size(Q, head_groups, k_splits), MTL::Size(256, 1, 1));

      const NemochonkDsaMqaParams red_params{
          Q, H_q, head_groups, 256u, 0u, 0u, 0u, 0u, topk, k_splits, total_len,
          sm_scale_, 0u, 0u, 0u, 0u};
      auto* pipe_s2 = get_nc_pipe(d, NcKernel::DsaPagedMqaReduce).pipe;
      enc.set_compute_pipeline_state(pipe_s2);
      enc.set_input_array(partial_o, 0);
      enc.set_input_array(partial_m, 1);
      enc.set_input_array(partial_l, 2);
      enc.set_output_array(outputs[0], 3);
      enc.set_bytes(red_params, 4);
      enc.dispatch_threadgroups(MTL::Size(Q, H_q, 1), MTL::Size(256, 1, 1));
    }
  }

 private:
  uint32_t start_pos_;
  float sm_scale_;
  bool has_ov_;
  bool use_sparse_;
};

// ============================================================================
// 4. MoE Primitives: ClampedReLU2, Router, MXFP4 MoE Decode
// ============================================================================

class NemochonkClampedRelu2 final : public mlx::core::fast::Custom {
 public:
  NemochonkClampedRelu2(Stream s, float scale, bool round_tanh_bf16)
      : Custom(s, [](std::vector<array>) -> std::vector<array> {
          throw std::runtime_error("NemochonkClampedRelu2 has no fallback");
        }),
        scale_(scale),
        round_tanh_bf16_(round_tanh_bf16) {}

  DEFINE_NAME(NemochonkClampedRelu2)

  bool is_equivalent(const mlx::core::Primitive& other) const override {
    if (typeid(*this) != typeid(other)) {
      return false;
    }
    const auto& o = static_cast<const NemochonkClampedRelu2&>(other);
    return scale_ == o.scale_ && round_tanh_bf16_ == o.round_tanh_bf16_;
  }

  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    return {inputs[0].shape()};
  }

  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error("NemochonkClampedRelu2 requires Metal");
  }

  std::vector<array> vjp(
      const std::vector<array>&,
      const std::vector<array>&,
      const std::vector<int>&,
      const std::vector<array>&) override {
    throw std::runtime_error("NemochonkClampedRelu2 is inference-only");
  }

  void eval_gpu(const std::vector<array>& inputs, std::vector<array>& outputs) override {
    auto& s = stream();
    auto& d = mlx::core::metal::device(s.device);
    auto& enc = mlx::core::metal::get_command_encoder(s);

    const array x_b = mlx::core::metal_helpers::ensure_aligned_contiguous(inputs[0], s, enc);
    outputs[0].set_data(mlx::core::allocator::malloc(outputs[0].nbytes()));

    const uint32_t count = static_cast<uint32_t>(x_b.size());
    if (count == 0u) {
      return;
    }
    uint32_t flags = 0u;
    if (round_tanh_bf16_) flags |= (1u << 0u);
    if (x_b.dtype() == mlx::core::float32) flags |= (1u << 1u);

    const NemochonkClampedRelu2Params params{count, scale_, flags, 0u};
    auto* pipe = get_nc_pipe(d, NcKernel::ClampedRelu2).pipe;
    enc.set_compute_pipeline_state(pipe);
    enc.set_input_array(x_b, 0);
    enc.set_output_array(outputs[0], 1);
    enc.set_bytes(params, 2);
    const uint32_t vec_threads = (count + 3u) / 4u;
    const uint32_t tgs = (vec_threads + 255u) / 256u;
    enc.dispatch_threadgroups(MTL::Size(tgs, 1, 1), MTL::Size(256, 1, 1));
  }

 private:
  float scale_;
  bool round_tanh_bf16_;
};

class NemochonkMoeRouter final : public mlx::core::fast::Custom {
 public:
  NemochonkMoeRouter(
      Stream s,
      uint32_t top_k,
      float routed_scale,
      bool bias_in_logit_space,
      bool has_bias)
      : Custom(s, [](std::vector<array>) -> std::vector<array> {
          throw std::runtime_error("NemochonkMoeRouter has no fallback");
        }),
        top_k_(top_k),
        routed_scale_(routed_scale),
        bias_in_logit_space_(bias_in_logit_space),
        has_bias_(has_bias) {}

  DEFINE_NAME(NemochonkMoeRouter)

  bool is_equivalent(const mlx::core::Primitive& other) const override {
    if (typeid(*this) != typeid(other)) {
      return false;
    }
    const auto& o = static_cast<const NemochonkMoeRouter&>(other);
    return top_k_ == o.top_k_ && routed_scale_ == o.routed_scale_ &&
           bias_in_logit_space_ == o.bias_in_logit_space_ && has_bias_ == o.has_bias_;
  }

  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    const int T = inputs[0].shape(0);
    const int K = static_cast<int>(top_k_);
    return {Shape{T, K}, Shape{T, K}};
  }

  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error("NemochonkMoeRouter requires Metal");
  }

  std::vector<array> vjp(
      const std::vector<array>&,
      const std::vector<array>&,
      const std::vector<int>&,
      const std::vector<array>&) override {
    throw std::runtime_error("NemochonkMoeRouter is inference-only");
  }

  void eval_gpu(const std::vector<array>& inputs, std::vector<array>& outputs) override {
    auto& s = stream();
    auto& d = mlx::core::metal::device(s.device);
    auto& enc = mlx::core::metal::get_command_encoder(s);

    std::vector<array> scratch;
    const auto& bound =
        mlx::core::metal_helpers::ensure_aligned_contiguous_ref(inputs, scratch, s, enc);
    outputs[0].set_data(mlx::core::allocator::malloc(outputs[0].nbytes()));
    outputs[1].set_data(mlx::core::allocator::malloc(outputs[1].nbytes()));

    const uint32_t T = static_cast<uint32_t>(bound[0].shape(0));
    const uint32_t E = static_cast<uint32_t>(bound[0].shape(1));

    uint32_t flags = 0u;
    if (bias_in_logit_space_) flags |= (1u << 0u);
    if (bound[0].dtype() == mlx::core::float32) flags |= (1u << 1u);
    if (has_bias_) flags |= (1u << 2u);
    if (has_bias_ && bound[1].dtype() == mlx::core::float32) flags |= (1u << 3u);

    const NemochonkMoeRouterParams params{T, E, top_k_, routed_scale_, flags, 0u, 0u, 0u};
    const uint32_t dummy = 0u;
    auto* pipe = get_nc_pipe(d, NcKernel::MoeRouter).pipe;
    enc.set_compute_pipeline_state(pipe);
    enc.set_input_array(bound[0], 0);
    if (has_bias_) {
      bind_resident_input(enc, bound[1], inputs[1], 1);
    } else {
      enc.set_bytes(dummy, 1);
    }
    enc.set_output_array(outputs[0], 2);
    enc.set_output_array(outputs[1], 3);
    enc.set_bytes(params, 4);
    enc.dispatch_threadgroups(MTL::Size(T, 1, 1), MTL::Size(256, 1, 1));
  }

 private:
  uint32_t top_k_;
  float routed_scale_;
  bool bias_in_logit_space_;
  bool has_bias_;
};

class NemochonkMxfp4MoeDecode final : public mlx::core::fast::Custom {
 public:
  NemochonkMxfp4MoeDecode(Stream s, float clamp_scale, float norm_eps, bool round_tanh_bf16)
      : Custom(s, [](std::vector<array>) -> std::vector<array> {
          throw std::runtime_error("NemochonkMxfp4MoeDecode has no fallback");
        }),
        clamp_scale_(clamp_scale),
        norm_eps_(norm_eps),
        round_tanh_bf16_(round_tanh_bf16) {}

  DEFINE_NAME(NemochonkMxfp4MoeDecode)

  bool is_equivalent(const mlx::core::Primitive& other) const override {
    if (typeid(*this) != typeid(other)) {
      return false;
    }
    const auto& o = static_cast<const NemochonkMxfp4MoeDecode&>(other);
    return clamp_scale_ == o.clamp_scale_ && norm_eps_ == o.norm_eps_ &&
           round_tanh_bf16_ == o.round_tanh_bf16_;
  }

  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    return {inputs[0].shape()};
  }

  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error("NemochonkMxfp4MoeDecode requires Metal");
  }

  std::vector<array> vjp(
      const std::vector<array>&,
      const std::vector<array>&,
      const std::vector<int>&,
      const std::vector<array>&) override {
    throw std::runtime_error("NemochonkMxfp4MoeDecode is inference-only");
  }

  void eval_gpu(const std::vector<array>& inputs, std::vector<array>& outputs) override {
    auto& s = stream();
    auto& d = mlx::core::metal::device(s.device);
    auto& enc = mlx::core::metal::get_command_encoder(s);

    // inputs: [z_in, w1_q, w1_s, w2_q, w2_s, indices, weights, norm_w]
    std::vector<array> scratch;
    const auto& bound =
        mlx::core::metal_helpers::ensure_aligned_contiguous_ref(inputs, scratch, s, enc);
    outputs[0].set_data(mlx::core::allocator::malloc(outputs[0].nbytes()));

    const uint32_t T = static_cast<uint32_t>(bound[0].shape(0));
    const uint32_t D_lat = static_cast<uint32_t>(bound[0].shape(1));
    const uint32_t E = static_cast<uint32_t>(bound[1].shape(0));
    const uint32_t I_exp = static_cast<uint32_t>(bound[1].shape(1));
    const uint32_t top_k = static_cast<uint32_t>(bound[5].shape(1));

    uint32_t flags = 0u;
    if (round_tanh_bf16_) flags |= (1u << 0u);
    if (bound[7].dtype() == mlx::core::float32) flags |= (1u << 1u);
    if (bound[6].dtype() == mlx::core::bfloat16) flags |= (1u << 2u);

    const NemochonkMxfp4MoeParams params{
        T, E, D_lat, I_exp, top_k, clamp_scale_, norm_eps_, flags, 0u, 0u, 0u, 0u};

    if (T >= 2u && E <= 1024u) {
      auto* pipe_plan = try_get_nc_pipe(d, NcKernel::MoeGroupPlan);
      auto* pipe_gw1 = try_get_nc_pipe(d, NcKernel::Mxfp4MoeGroupedW1Act);
      auto* pipe_gw2 = try_get_nc_pipe(d, NcKernel::Mxfp4MoeGroupedW2);
      auto* pipe_cn = try_get_nc_pipe(d, NcKernel::Mxfp4MoeCombineNorm);
      if (pipe_plan && pipe_gw1 && pipe_gw2 && pipe_cn) {
        const uint32_t total_routes = T * top_k;
        const uint32_t max_active = std::min(E, total_routes);
        // Single-pass register-cached `combine_norm` beats 2-pass split+atomic on M5 Max
        // at T=4..16 (zero `z_comb` DRAM write and zero `seq_cst` atomic fence overhead).

        array active_experts({static_cast<int>(max_active)}, mlx::core::uint32, nullptr, {});
        array expert_offsets({static_cast<int>(max_active + 1u)}, mlx::core::uint32, nullptr, {});
        array sorted_tok_slot({static_cast<int>(total_routes)}, mlx::core::uint32, nullptr, {});
        array tiles({static_cast<int>(total_routes * 4u)}, mlx::core::uint32, nullptr, {});
        array plan({static_cast<int>(sizeof(NemochonkMoeGroupPlan) / sizeof(uint32_t))},
                   mlx::core::uint32, nullptr, {});
        array h_mid({static_cast<int>(total_routes), static_cast<int>(I_exp)},
                    mlx::core::bfloat16, nullptr, {});
        array h2_out({static_cast<int>(total_routes), static_cast<int>(D_lat)},
                     mlx::core::bfloat16, nullptr, {});
        for (array* tmp : {&active_experts, &expert_offsets, &sorted_tok_slot, &tiles,
                           &plan, &h_mid, &h2_out}) {
          tmp->set_data(mlx::core::allocator::malloc(tmp->nbytes()));
          enc.add_temporary(*tmp);
        }

        // Stage 1: GPU-only counting sort + 8-token expert tile plan (0 CPU sync!)
        enc.set_compute_pipeline_state(pipe_plan);
        enc.set_input_array(bound[5], 0);
        enc.set_output_array(active_experts, 1);
        enc.set_output_array(expert_offsets, 2);
        enc.set_output_array(sorted_tok_slot, 3);
        enc.set_output_array(tiles, 4);
        enc.set_output_array(plan, 5);
        enc.set_bytes(params, 6);
        enc.dispatch_threadgroups(MTL::Size(1, 1, 1), MTL::Size(256, 1, 1));

        auto* plan_buf = static_cast<const MTL::Buffer*>(plan.buffer().ptr());

        // Stage 2: Grouped MXFP4 w1 + ClampedReLU2 (reads each active expert ONCE per <=8 tokens!)
        enc.set_compute_pipeline_state(pipe_gw1);
        enc.set_input_array(bound[0], 0);
        bind_resident_input(enc, bound[1], inputs[1], 1);
        bind_resident_input(enc, bound[2], inputs[2], 2);
        enc.set_input_array(sorted_tok_slot, 3);
        enc.set_input_array(tiles, 4);
        enc.set_input_array(plan, 5);
        enc.set_output_array(h_mid, 6);
        enc.set_bytes(params, 7);
        enc.dispatch_threadgroups_indirect(
            plan_buf,
            plan.offset() + offsetof(NemochonkMoeGroupPlan, w1_grid),
            MTL::Size(128, 1, 1));

        // Stage 3: Grouped MXFP4 w2 (16 rows/TG, reads each active expert ONCE per <=8 tokens!)
        enc.set_compute_pipeline_state(pipe_gw2);
        enc.set_input_array(h_mid, 0);
        bind_resident_input(enc, bound[3], inputs[3], 1);
        bind_resident_input(enc, bound[4], inputs[4], 2);
        enc.set_input_array(sorted_tok_slot, 3);
        enc.set_input_array(tiles, 4);
        enc.set_input_array(plan, 5);
        enc.set_output_array(h2_out, 6);
        enc.set_bytes(params, 7);
        enc.dispatch_threadgroups_indirect(
            plan_buf,
            plan.offset() + offsetof(NemochonkMoeGroupPlan, w2_grid),
            MTL::Size(128, 1, 1));

        // Stage 4: Single-pass register-cached deterministic weighted combine + latent RMSNorm
        enc.set_compute_pipeline_state(pipe_cn);
        enc.set_input_array(h2_out, 0);
        enc.set_input_array(bound[5], 1);
        enc.set_input_array(bound[6], 2);
        bind_resident_input(enc, bound[7], inputs[7], 3);
        enc.set_output_array(outputs[0], 4);
        enc.set_bytes(params, 5);
        enc.dispatch_threadgroups(MTL::Size(T, 1, 1), MTL::Size(256, 1, 1));
        return;
      }
    }

    // C3a fast path (T == 1): 2 dispatches (64-row/TG r4 w1_act + 192-TG 4-SG w2 + fused last-TG norm).
    if (T == 1u && (D_lat % 4u) == 0u && top_k <= 32u) {
      auto* pipe_w1 = try_get_nc_pipe(d, NcKernel::Mxfp4MoeW1ActR4);
      auto* pipe_w2n = try_get_nc_pipe(d, NcKernel::Mxfp4MoeW2CombineNormT1);
      if (pipe_w1 && pipe_w2n) {
        const uint32_t num_tgs = D_lat >> 2u;
        auto moe_scratch = nemochonk_moe_t1_scratch(
            s,
            enc,
            static_cast<size_t>(top_k) * static_cast<size_t>(I_exp),
            static_cast<size_t>(D_lat),
            static_cast<size_t>(num_tgs));
        array& h_mid = moe_scratch.h_mid;
        array& z_comb = moe_scratch.z_comb;
        array& tg_sq_buf = moe_scratch.tg_sq_buf;
        array& done_cnt = moe_scratch.done_cnt;

        // Dispatch 1: 4-row-parallel MXFP4 w1 + ClampedReLU2 (640 TGs, resets done_cnt[0] = 0)
        NemochonkMxfp4MoeParams params_t1 = params;
        params_t1.flags |= (1u << 4u);
        enc.set_compute_pipeline_state(pipe_w1);
        enc.set_input_array(bound[0], 0);
        bind_resident_input(enc, bound[1], inputs[1], 1);
        bind_resident_input(enc, bound[2], inputs[2], 2);
        enc.set_input_array(bound[5], 3);
        enc.set_output_array(h_mid, 4);
        enc.set_output_array(done_cnt, 5);
        enc.set_bytes(params_t1, 6);
        enc.dispatch_threadgroups(MTL::Size((I_exp + 63u) / 64u, top_k, 1), MTL::Size(128, 1, 1));

        // Dispatch 2: 192-TG 4-SG x 4-row/SG MXFP4 w2 + combine + fused last-TG coherent RMSNorm
        enc.set_compute_pipeline_state(pipe_w2n);
        enc.set_input_array(h_mid, 0);
        bind_resident_input(enc, bound[3], inputs[3], 1);
        bind_resident_input(enc, bound[4], inputs[4], 2);
        enc.set_input_array(bound[5], 3);
        enc.set_input_array(bound[6], 4);
        bind_resident_input(enc, bound[7], inputs[7], 5);
        enc.set_output_array(z_comb, 6);
        enc.set_output_array(tg_sq_buf, 7);
        enc.set_output_array(done_cnt, 8);
        enc.set_output_array(outputs[0], 9);
        enc.set_bytes(params, 10);
        enc.dispatch_threadgroups(MTL::Size(num_tgs, 1, 1), MTL::Size(128, 1, 1));
        return;
      }
    }

    array h_mid({static_cast<int>(T), static_cast<int>(top_k), static_cast<int>(I_exp)},
                mlx::core::bfloat16, nullptr, {});
    h_mid.set_data(mlx::core::allocator::malloc(h_mid.nbytes()));
    enc.add_temporary(h_mid);

    array z_comb({static_cast<int>(T), static_cast<int>(D_lat)},
                 mlx::core::bfloat16, nullptr, {});
    z_comb.set_data(mlx::core::allocator::malloc(z_comb.nbytes()));
    enc.add_temporary(z_comb);

    // Fallback Dispatch 1: 4-row-parallel MXFP4 w1 GEMV + ClampedReLU2 -> h_mid [T, top_k, I_exp]
    // (`params.flags` bit 4 is 0, so `done_cnt` slot is never written.)
    const uint32_t dummy_done = 0u;
    auto* pipe_w1 = get_nc_pipe(d, NcKernel::Mxfp4MoeW1ActR4).pipe;
    enc.set_compute_pipeline_state(pipe_w1);
    enc.set_input_array(bound[0], 0);
    bind_resident_input(enc, bound[1], inputs[1], 1);
    bind_resident_input(enc, bound[2], inputs[2], 2);
    enc.set_input_array(bound[5], 3);
    enc.set_output_array(h_mid, 4);
    enc.set_bytes(dummy_done, 5);
    enc.set_bytes(params, 6);
    enc.dispatch_threadgroups(MTL::Size((I_exp + 63u) / 64u, top_k, T), MTL::Size(128, 1, 1));

    // Fallback Dispatch 2: 4-row/TG MXFP4 w2 GEMV + weighted BF16 combine -> z_comb [T, D_lat] BF16
    auto* pipe_w2 = get_nc_pipe(d, NcKernel::Mxfp4MoeW2Combine).pipe;
    enc.set_compute_pipeline_state(pipe_w2);
    enc.set_input_array(h_mid, 0);
    bind_resident_input(enc, bound[3], inputs[3], 1);
    bind_resident_input(enc, bound[4], inputs[4], 2);
    enc.set_input_array(bound[5], 3);
    enc.set_input_array(bound[6], 4);
    enc.set_output_array(z_comb, 5);
    enc.set_bytes(params, 6);
    enc.dispatch_threadgroups(MTL::Size((D_lat + 3u) / 4u, T, 1), MTL::Size(128, 1, 1));

    // Fallback Dispatch 3: Vectorized BF16 Latent RMSNorm -> z_normed [T, D_lat]
    auto* pipe_norm = get_nc_pipe(d, NcKernel::Mxfp4MoeNorm).pipe;
    enc.set_compute_pipeline_state(pipe_norm);
    enc.set_input_array(z_comb, 0);
    bind_resident_input(enc, bound[7], inputs[7], 1);
    enc.set_output_array(outputs[0], 2);
    enc.set_bytes(params, 3);
    enc.dispatch_threadgroups(MTL::Size(T, 1, 1), MTL::Size(256, 1, 1));
  }

 private:
  float clamp_scale_;
  float norm_eps_;
  bool round_tanh_bf16_;
};

// C3c: Apple10 Metal 4 NAX Grouped MXFP4 MoE Prefill (5 dispatches, 0 CB budget).
class NemochonkMxfp4MoePrefill final : public mlx::core::fast::Custom {
 public:
  NemochonkMxfp4MoePrefill(Stream s, float clamp_scale, float norm_eps, bool round_tanh_bf16)
      : Custom(s, [](std::vector<array>) -> std::vector<array> {
          throw std::runtime_error("NemochonkMxfp4MoePrefill has no fallback");
        }),
        clamp_scale_(clamp_scale),
        norm_eps_(norm_eps),
        round_tanh_bf16_(round_tanh_bf16) {}

  DEFINE_NAME(NemochonkMxfp4MoePrefill)

  bool is_equivalent(const mlx::core::Primitive& other) const override {
    if (typeid(*this) != typeid(other)) {
      return false;
    }
    const auto& o = static_cast<const NemochonkMxfp4MoePrefill&>(other);
    return clamp_scale_ == o.clamp_scale_ && norm_eps_ == o.norm_eps_ &&
           round_tanh_bf16_ == o.round_tanh_bf16_;
  }

  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    return {inputs[0].shape()};
  }

  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error("NemochonkMxfp4MoePrefill requires Metal");
  }

  std::vector<array> vjp(
      const std::vector<array>&,
      const std::vector<array>&,
      const std::vector<int>&,
      const std::vector<array>&) override {
    throw std::runtime_error("NemochonkMxfp4MoePrefill is inference-only");
  }

  void eval_gpu(const std::vector<array>& inputs, std::vector<array>& outputs) override {
    auto& s = stream();
    auto& d = mlx::core::metal::device(s.device);
    auto& enc = mlx::core::metal::get_command_encoder(s);

    // inputs: [z_in, w1_q, w1_s, w2_q, w2_s, indices, weights, norm_w]
    std::vector<array> scratch;
    const auto& bound =
        mlx::core::metal_helpers::ensure_aligned_contiguous_ref(inputs, scratch, s, enc);
    outputs[0].set_data(mlx::core::allocator::malloc(outputs[0].nbytes()));

    const uint32_t T = static_cast<uint32_t>(bound[0].shape(0));
    const uint32_t D_lat = static_cast<uint32_t>(bound[0].shape(1));
    const uint32_t E = static_cast<uint32_t>(bound[1].shape(0));
    const uint32_t I_exp = static_cast<uint32_t>(bound[1].shape(1));
    const uint32_t top_k = static_cast<uint32_t>(bound[5].shape(1));
    const uint32_t total_routes = T * top_k;
    const bool use_bm64 = (total_routes / E) >= 20u;

    uint32_t flags = 0u;
    if (round_tanh_bf16_) flags |= (1u << 0u);
    if (bound[7].dtype() == mlx::core::float32) flags |= (1u << 1u);
    if (bound[6].dtype() == mlx::core::bfloat16) flags |= (1u << 2u);
    if (use_bm64) flags |= (1u << 3u);

    const NemochonkMxfp4MoeParams params{
        T, E, D_lat, I_exp, top_k, clamp_scale_, norm_eps_, flags, 0u, 0u, 0u, 0u};

    array sorted_tok_slot({static_cast<int>(total_routes)}, mlx::core::uint32, nullptr, {});
    array route_to_sorted({static_cast<int>(total_routes)}, mlx::core::uint32, nullptr, {});
    array tiles({static_cast<int>(total_routes * 4u)}, mlx::core::uint32, nullptr, {});
    array plan({static_cast<int>(sizeof(NemochonkMoeGroupPlan) / sizeof(uint32_t))},
               mlx::core::uint32, nullptr, {});
    array x_sorted({static_cast<int>(total_routes + 64u), static_cast<int>(D_lat)},
                   mlx::core::bfloat16, nullptr, {});
    array h_mid_sorted({static_cast<int>(total_routes + 64u), static_cast<int>(I_exp)},
                       mlx::core::bfloat16, nullptr, {});
    array h2_sorted({static_cast<int>(total_routes), static_cast<int>(D_lat)},
                    mlx::core::bfloat16, nullptr, {});
    for (array* tmp : {&sorted_tok_slot, &route_to_sorted, &tiles, &plan,
                       &x_sorted, &h_mid_sorted, &h2_sorted}) {
      tmp->set_data(mlx::core::allocator::malloc(tmp->nbytes()));
      enc.add_temporary(*tmp);
    }

    // Stage 1: Counting sort + inverse map + BM=32/64 tile plan
    auto* pipe_plan = get_nc_pipe(d, NcKernel::MoePrefillPlan).pipe;
    enc.set_compute_pipeline_state(pipe_plan);
    enc.set_input_array(bound[5], 0);
    enc.set_output_array(sorted_tok_slot, 1);
    enc.set_output_array(route_to_sorted, 2);
    enc.set_output_array(tiles, 3);
    enc.set_output_array(plan, 4);
    enc.set_bytes(params, 5);
    enc.dispatch_threadgroups(MTL::Size(1, 1, 1), MTL::Size(256, 1, 1));

    // Stage 2: Contiguous token gather into x_sorted + zero-pad tail rows of x_sorted & h_mid_sorted
    auto* pipe_gather = get_nc_pipe(d, NcKernel::MoePrefillGather).pipe;
    const uint64_t x_u4_work =
        static_cast<uint64_t>(total_routes + 64u) * static_cast<uint64_t>(D_lat >> 3u);
    const uint64_t h_pad_work = 64ull * static_cast<uint64_t>(I_exp >> 3u);
    const uint64_t gather_tgs = (std::max(x_u4_work, h_pad_work) + 255ull) / 256ull;
    enc.set_compute_pipeline_state(pipe_gather);
    enc.set_input_array(bound[0], 0);
    enc.set_input_array(sorted_tok_slot, 1);
    enc.set_input_array(plan, 2);
    enc.set_output_array(x_sorted, 3);
    enc.set_output_array(h_mid_sorted, 4);
    enc.set_bytes(params, 5);
    enc.dispatch_threadgroups(MTL::Size(static_cast<size_t>(gather_tgs), 1, 1), MTL::Size(256, 1, 1));

    auto* plan_buf = static_cast<const MTL::Buffer*>(plan.buffer().ptr());

    // Stage 3: Apple10 NAX grouped MXFP4 w1 + fused ClampedReLU2 (2 SGs = 64 threads, BN=64)
    auto* pipe_w1 = get_nc_pipe(
        d, use_bm64 ? NcKernel::Mxfp4MoePrefillNaxW1ActBm64 : NcKernel::Mxfp4MoePrefillNaxW1ActBm32).pipe;
    enc.set_compute_pipeline_state(pipe_w1);
    enc.set_input_array(x_sorted, 0);
    bind_resident_input(enc, bound[1], inputs[1], 1);
    bind_resident_input(enc, bound[2], inputs[2], 2);
    enc.set_input_array(tiles, 3);
    enc.set_input_array(plan, 4);
    enc.set_output_array(h_mid_sorted, 5);
    enc.set_bytes(params, 6);
    enc.dispatch_threadgroups_indirect(
        plan_buf,
        plan.offset() + offsetof(NemochonkMoeGroupPlan, w1_grid),
        MTL::Size(64, 1, 1));

    // Stage 4: Apple10 NAX grouped MXFP4 w2 (2 SGs = 64 threads, BN=64)
    auto* pipe_w2 = get_nc_pipe(
        d, use_bm64 ? NcKernel::Mxfp4MoePrefillNaxW2Bm64 : NcKernel::Mxfp4MoePrefillNaxW2Bm32).pipe;
    enc.set_compute_pipeline_state(pipe_w2);
    enc.set_input_array(h_mid_sorted, 0);
    bind_resident_input(enc, bound[3], inputs[3], 1);
    bind_resident_input(enc, bound[4], inputs[4], 2);
    enc.set_input_array(tiles, 3);
    enc.set_input_array(plan, 4);
    enc.set_output_array(h2_sorted, 5);
    enc.set_bytes(params, 6);
    enc.dispatch_threadgroups_indirect(
        plan_buf,
        plan.offset() + offsetof(NemochonkMoeGroupPlan, w2_grid),
        MTL::Size(64, 1, 1));

    // Stage 5: Direct sorted gather + deterministic combine + latent RMSNorm
    auto* pipe_cn = get_nc_pipe(d, NcKernel::Mxfp4MoeCombineNormSorted).pipe;
    enc.set_compute_pipeline_state(pipe_cn);
    enc.set_input_array(h2_sorted, 0);
    enc.set_input_array(route_to_sorted, 1);
    enc.set_input_array(bound[6], 2);
    bind_resident_input(enc, bound[7], inputs[7], 3);
    enc.set_output_array(outputs[0], 4);
    enc.set_bytes(params, 5);
    enc.dispatch_threadgroups(MTL::Size(T, 1, 1), MTL::Size(256, 1, 1));
  }

 private:
  float clamp_scale_;
  float norm_eps_;
  bool round_tanh_bf16_;
};

// ============================================================================
// 5. Quant & LM Head Primitives
// ============================================================================

class NemochonkMxfp8PackWithScale final : public mlx::core::fast::Custom {
 public:
  explicit NemochonkMxfp8PackWithScale(Stream s)
      : Custom(s, [](std::vector<array>) -> std::vector<array> {
          throw std::runtime_error("NemochonkMxfp8PackWithScale has no fallback");
        }) {}

  DEFINE_NAME(NemochonkMxfp8PackWithScale)

  bool is_equivalent(const mlx::core::Primitive& other) const override {
    return typeid(*this) == typeid(other);
  }

  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    Shape wp = inputs[0].shape();
    wp.back() /= 4;
    Shape sc = inputs[0].shape();
    sc.back() /= 32;
    return {wp, sc};
  }

  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error("NemochonkMxfp8PackWithScale requires Metal");
  }

  std::vector<array> vjp(
      const std::vector<array>&,
      const std::vector<array>&,
      const std::vector<int>&,
      const std::vector<array>&) override {
    throw std::runtime_error("NemochonkMxfp8PackWithScale is inference-only");
  }

  void eval_gpu(const std::vector<array>& inputs, std::vector<array>& outputs) override {
    auto& s = stream();
    auto& d = mlx::core::metal::device(s.device);
    auto& enc = mlx::core::metal::get_command_encoder(s);

    std::vector<array> scratch;
    const auto& bound =
        mlx::core::metal_helpers::ensure_aligned_contiguous_ref(inputs, scratch, s, enc);
    outputs[0].set_data(mlx::core::allocator::malloc(outputs[0].nbytes()));
    outputs[1].set_data(mlx::core::allocator::malloc(outputs[1].nbytes()));

    const uint32_t K = static_cast<uint32_t>(bound[0].shape(-1));
    const uint32_t N_rows = static_cast<uint32_t>(bound[0].size() / K);
    uint32_t flags = 0u;
    if (bound[0].dtype() == mlx::core::float32) flags |= (1u << 0u);

    const NemochonkMxfp8PackParams params{N_rows, K, flags, 0u};
    auto* pipe = get_nc_pipe(d, NcKernel::Mxfp8PackWithScale).pipe;
    enc.set_compute_pipeline_state(pipe);
    bind_resident_input(enc, bound[0], inputs[0], 0);
    enc.set_input_array(bound[1], 1);
    enc.set_output_array(outputs[0], 2);
    enc.set_output_array(outputs[1], 3);
    enc.set_bytes(params, 4);
    const uint64_t total_words = static_cast<uint64_t>(N_rows) * static_cast<uint64_t>(K >> 2u);
    const uint64_t tgs = (total_words + 255ull) / 256ull;
    enc.dispatch_threadgroups(MTL::Size(static_cast<size_t>(tgs), 1, 1), MTL::Size(256, 1, 1));
  }
};

class NemochonkMxfp8Quantize final : public mlx::core::fast::Custom {
 public:
  explicit NemochonkMxfp8Quantize(Stream s)
      : Custom(s, [](std::vector<array>) -> std::vector<array> {
          throw std::runtime_error("NemochonkMxfp8Quantize has no fallback");
        }) {}

  DEFINE_NAME(NemochonkMxfp8Quantize)

  bool is_equivalent(const mlx::core::Primitive& other) const override {
    return typeid(*this) == typeid(other);
  }

  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    Shape wp = inputs[0].shape();
    wp.back() /= 4;
    Shape sc = inputs[0].shape();
    sc.back() /= 32;
    return {wp, sc};
  }

  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error("NemochonkMxfp8Quantize requires Metal");
  }

  std::vector<array> vjp(
      const std::vector<array>&,
      const std::vector<array>&,
      const std::vector<int>&,
      const std::vector<array>&) override {
    throw std::runtime_error("NemochonkMxfp8Quantize is inference-only");
  }

  void eval_gpu(const std::vector<array>& inputs, std::vector<array>& outputs) override {
    auto& s = stream();
    auto& d = mlx::core::metal::device(s.device);
    auto& enc = mlx::core::metal::get_command_encoder(s);

    std::vector<array> scratch;
    const auto& bound =
        mlx::core::metal_helpers::ensure_aligned_contiguous_ref(inputs, scratch, s, enc);
    outputs[0].set_data(mlx::core::allocator::malloc(outputs[0].nbytes()));
    outputs[1].set_data(mlx::core::allocator::malloc(outputs[1].nbytes()));

    const uint32_t K = static_cast<uint32_t>(bound[0].shape(-1));
    const uint32_t N_rows = static_cast<uint32_t>(bound[0].size() / K);
    uint32_t flags = 0u;
    if (bound[0].dtype() == mlx::core::float32) flags |= (1u << 0u);

    const NemochonkMxfp8PackParams params{N_rows, K, flags, 0u};
    auto* pipe = get_nc_pipe(d, NcKernel::Mxfp8Quantize).pipe;
    enc.set_compute_pipeline_state(pipe);
    bind_resident_input(enc, bound[0], inputs[0], 0);
    enc.set_output_array(outputs[0], 1);
    enc.set_output_array(outputs[1], 2);
    enc.set_bytes(params, 3);
    const uint64_t total_groups = static_cast<uint64_t>(N_rows) * static_cast<uint64_t>(K >> 5u);
    const uint64_t tgs = (total_groups + 31ull) / 32ull;
    enc.dispatch_threadgroups(MTL::Size(static_cast<size_t>(tgs), 1, 1), MTL::Size(256, 1, 1));
  }
};

class NemochonkBf16Linear final : public mlx::core::fast::Custom {
 public:
  NemochonkBf16Linear(Stream s, float clamp_relu2_scale)
      : Custom(s, [](std::vector<array>) -> std::vector<array> {
          throw std::runtime_error("NemochonkBf16Linear has no fallback");
        }),
        clamp_relu2_scale_(clamp_relu2_scale) {}

  DEFINE_NAME(NemochonkBf16Linear)

  bool is_equivalent(const mlx::core::Primitive& other) const override {
    if (typeid(*this) != typeid(other)) {
      return false;
    }
    return clamp_relu2_scale_ == static_cast<const NemochonkBf16Linear&>(other).clamp_relu2_scale_;
  }

  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    Shape out_s = inputs[0].shape();
    out_s.back() = inputs[1].shape(0);
    return {out_s};
  }

  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error("NemochonkBf16Linear requires Metal");
  }

  std::vector<array> vjp(
      const std::vector<array>&,
      const std::vector<array>&,
      const std::vector<int>&,
      const std::vector<array>&) override {
    throw std::runtime_error("NemochonkBf16Linear is inference-only");
  }

  void eval_gpu(const std::vector<array>& inputs, std::vector<array>& outputs) override {
    auto& s = stream();
    auto& d = mlx::core::metal::device(s.device);
    auto& enc = mlx::core::metal::get_command_encoder(s);

    std::vector<array> scratch;
    const auto& bound =
        mlx::core::metal_helpers::ensure_aligned_contiguous_ref(inputs, scratch, s, enc);
    outputs[0].set_data(mlx::core::allocator::malloc(outputs[0].nbytes()));

    const uint32_t K = static_cast<uint32_t>(bound[0].shape(-1));
    const uint32_t M = static_cast<uint32_t>(bound[0].size() / K);
    const uint32_t N = static_cast<uint32_t>(bound[1].shape(0));

    if (M == 1u) {
      const uint32_t rows_per_tg = (N >= 16384u) ? 64u : 4u;
      const NemochonkLmHeadParams params{M, N, K, rows_per_tg, clamp_relu2_scale_, 0u, 0u, 0u};
      auto* pipe = get_nc_pipe(d, NcKernel::Bf16LinearM1).pipe;
      enc.set_compute_pipeline_state(pipe);
      enc.set_input_array(bound[0], 0);
      bind_resident_input(enc, bound[1], inputs[1], 1);
      enc.set_output_array(outputs[0], 2);
      enc.set_bytes(params, 3);
      enc.dispatch_threadgroups(
          MTL::Size((N + rows_per_tg - 1u) / rows_per_tg, 1, 1), MTL::Size(128, 1, 1));
      return;
    }

    const bool use_nax =
        (M >= 4u) && ((K % 32u) == 0u) && mlx::core::metal_helpers::supports_apple10_cached(d);
    if (use_nax) {
      auto* pipe = try_get_nc_pipe(d, NcKernel::Bf16LinearNax);
      if (pipe) {
        const bool bm32 = (M > 16u);
        const uint32_t flags = bm32 ? 1u : 0u;
        const NemochonkLmHeadParams params{M, N, K, 0u, clamp_relu2_scale_, 0u, flags, 0u};
        enc.set_compute_pipeline_state(pipe);
        enc.set_input_array(bound[0], 0);
        bind_resident_input(enc, bound[1], inputs[1], 1);
        enc.set_output_array(outputs[0], 2);
        enc.set_bytes(params, 3);
        if (bm32) {
          enc.dispatch_threadgroups(
              MTL::Size((N + 63u) / 64u, (M + 31u) / 32u, 1), MTL::Size(128, 1, 1));
        } else {
          enc.dispatch_threadgroups(MTL::Size((N + 127u) / 128u, 1, 1), MTL::Size(128, 1, 1));
        }
        return;
      }
    }

    const NemochonkLmHeadParams params{M, N, K, 0u, clamp_relu2_scale_, 0u, 0u, 0u};
    auto* pipe = get_nc_pipe(d, NcKernel::Bf16LinearSimd).pipe;
    enc.set_compute_pipeline_state(pipe);
    enc.set_input_array(bound[0], 0);
    bind_resident_input(enc, bound[1], inputs[1], 1);
    enc.set_output_array(outputs[0], 2);
    enc.set_bytes(params, 3);
    enc.dispatch_threadgroups(
        MTL::Size((N + 3u) / 4u, (M + 3u) / 4u, 1), MTL::Size(128, 1, 1));
  }

 private:
  float clamp_relu2_scale_;
};

class NemochonkBf16LinearSplit2 final : public mlx::core::fast::Custom {
 public:
  NemochonkBf16LinearSplit2(Stream s, uint32_t split_n)
      : Custom(s, [](std::vector<array>) -> std::vector<array> {
          throw std::runtime_error("NemochonkBf16LinearSplit2 has no fallback");
        }),
        split_n_(split_n) {}

  DEFINE_NAME(NemochonkBf16LinearSplit2)

  bool is_equivalent(const mlx::core::Primitive& other) const override {
    if (typeid(*this) != typeid(other)) {
      return false;
    }
    return split_n_ == static_cast<const NemochonkBf16LinearSplit2&>(other).split_n_;
  }

  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    const int N = inputs[1].shape(0);
    Shape out0 = inputs[0].shape();
    out0.back() = static_cast<int>(split_n_);
    Shape out1 = inputs[0].shape();
    out1.back() = N - static_cast<int>(split_n_);
    return {std::move(out0), std::move(out1)};
  }

  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error("NemochonkBf16LinearSplit2 requires Metal");
  }

  std::vector<array> vjp(
      const std::vector<array>&,
      const std::vector<array>&,
      const std::vector<int>&,
      const std::vector<array>&) override {
    throw std::runtime_error("NemochonkBf16LinearSplit2 is inference-only");
  }

  void eval_gpu(const std::vector<array>& inputs, std::vector<array>& outputs) override {
    auto& s = stream();
    auto& d = mlx::core::metal::device(s.device);
    auto& enc = mlx::core::metal::get_command_encoder(s);

    std::vector<array> scratch;
    const auto& bound =
        mlx::core::metal_helpers::ensure_aligned_contiguous_ref(inputs, scratch, s, enc);
    outputs[0].set_data(mlx::core::allocator::malloc(outputs[0].nbytes()));
    outputs[1].set_data(mlx::core::allocator::malloc(outputs[1].nbytes()));

    const uint32_t K = static_cast<uint32_t>(bound[0].shape(-1));
    const uint32_t M = static_cast<uint32_t>(bound[0].size() / K);
    const uint32_t N = static_cast<uint32_t>(bound[1].shape(0));

    if (M == 1u) {
      const uint32_t rows_per_tg = (N >= 16384u) ? 64u : 4u;
      const NemochonkLmHeadParams params{M, N, K, rows_per_tg, 0.0f, 0u, 0u, split_n_};
      auto* pipe = get_nc_pipe(d, NcKernel::Bf16LinearSplit2M1).pipe;
      enc.set_compute_pipeline_state(pipe);
      enc.set_input_array(bound[0], 0);
      bind_resident_input(enc, bound[1], inputs[1], 1);
      enc.set_output_array(outputs[0], 2);
      enc.set_output_array(outputs[1], 3);
      enc.set_bytes(params, 4);
      enc.dispatch_threadgroups(
          MTL::Size((N + rows_per_tg - 1u) / rows_per_tg, 1, 1), MTL::Size(128, 1, 1));
      return;
    }

    const bool use_nax =
        (M >= 4u) && ((K % 32u) == 0u) && mlx::core::metal_helpers::supports_apple10_cached(d);
    if (use_nax) {
      const NemochonkLmHeadParams params{M, N, K, 0u, 0.0f, 0u, 0u, split_n_};
      if (M <= 32u) {
        if (auto* pipe = try_get_nc_pipe(d, NcKernel::Bf16LinearSplit2NaxM32)) {
          const bool use_m32 = (M > 16u);
          const NemochonkLmHeadParams sk_params{
              M, N, K, 0u, 0.0f, 0u, use_m32 ? 1u : 0u, split_n_};
          const uint32_t tsm = use_m32 ? 32u : 16u;
          const uint32_t tsn = use_m32 ? 16u : 32u;
          enc.set_compute_pipeline_state(pipe);
          enc.set_input_array(bound[0], 0);
          bind_resident_input(enc, bound[1], inputs[1], 1);
          enc.set_output_array(outputs[0], 2);
          enc.set_output_array(outputs[1], 3);
          enc.set_bytes(sk_params, 4);
          enc.dispatch_threadgroups(
              MTL::Size((N + tsn - 1u) / tsn, (M + tsm - 1u) / tsm, 1), MTL::Size(128, 1, 1));
          return;
        }
      } else {
        if (auto* pipe = try_get_nc_pipe(d, NcKernel::Bf16LinearSplit2NaxBm64)) {
          const bool use_bm128 = (M > 64u);
          const NemochonkLmHeadParams bm_params{
              M, N, K, 0u, 0.0f, 0u, use_bm128 ? 1u : 0u, split_n_};
          const uint32_t bm = use_bm128 ? 128u : 64u;
          enc.set_compute_pipeline_state(pipe);
          enc.set_input_array(bound[0], 0);
          bind_resident_input(enc, bound[1], inputs[1], 1);
          enc.set_output_array(outputs[0], 2);
          enc.set_output_array(outputs[1], 3);
          enc.set_bytes(bm_params, 4);
          enc.dispatch_threadgroups(
              MTL::Size((N + 63u) / 64u, (M + bm - 1u) / bm, 1), MTL::Size(128, 1, 1));
          return;
        }
      }
    }

    const NemochonkLmHeadParams params{M, N, K, 0u, 0.0f, 0u, 0u, split_n_};
    auto* pipe = get_nc_pipe(d, NcKernel::Bf16LinearSplit2Simd).pipe;
    enc.set_compute_pipeline_state(pipe);
    enc.set_input_array(bound[0], 0);
    bind_resident_input(enc, bound[1], inputs[1], 1);
    enc.set_output_array(outputs[0], 2);
    enc.set_output_array(outputs[1], 3);
    enc.set_bytes(params, 4);
    enc.dispatch_threadgroups(
        MTL::Size((N + 3u) / 4u, (M + 3u) / 4u, 1), MTL::Size(128, 1, 1));
  }

 private:
  uint32_t split_n_;
};

class NemochonkLmHeadF32 final : public mlx::core::fast::Custom {
 public:
  explicit NemochonkLmHeadF32(Stream s)
      : Custom(s, [](std::vector<array>) -> std::vector<array> {
          throw std::runtime_error("NemochonkLmHeadF32 has no fallback");
        }) {}

  DEFINE_NAME(NemochonkLmHeadF32)

  bool is_equivalent(const mlx::core::Primitive& other) const override {
    return typeid(*this) == typeid(other);
  }

  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    Shape out_s = inputs[0].shape();
    out_s.back() = inputs[1].shape(0);
    return {out_s};
  }

  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error("NemochonkLmHeadF32 requires Metal");
  }

  std::vector<array> vjp(
      const std::vector<array>&,
      const std::vector<array>&,
      const std::vector<int>&,
      const std::vector<array>&) override {
    throw std::runtime_error("NemochonkLmHeadF32 is inference-only");
  }

  void eval_gpu(const std::vector<array>& inputs, std::vector<array>& outputs) override {
    auto& s = stream();
    auto& d = mlx::core::metal::device(s.device);
    auto& enc = mlx::core::metal::get_command_encoder(s);

    std::vector<array> scratch;
    const auto& bound =
        mlx::core::metal_helpers::ensure_aligned_contiguous_ref(inputs, scratch, s, enc);
    outputs[0].set_data(mlx::core::allocator::malloc(outputs[0].nbytes()));

    const uint32_t K = static_cast<uint32_t>(bound[0].shape(-1));
    const uint32_t M = static_cast<uint32_t>(bound[0].size() / K);
    const uint32_t V = static_cast<uint32_t>(bound[1].shape(0));
    const NemochonkLmHeadParams params{M, V, K, 0u, 0.0f, 0u, 0u, 0u};

    if (M == 1u) {
      const uint32_t rows_per_tg = (V >= 16384u) ? 64u : 4u;
      const NemochonkLmHeadParams m1_params{M, V, K, rows_per_tg, 0.0f, 0u, 0u, 0u};
      auto* pipe = get_nc_pipe(d, NcKernel::LmHeadF32M1).pipe;
      enc.set_compute_pipeline_state(pipe);
      enc.set_input_array(bound[0], 0);
      bind_resident_input(enc, bound[1], inputs[1], 1);
      enc.set_output_array(outputs[0], 2);
      enc.set_bytes(m1_params, 3);
      enc.dispatch_threadgroups(
          MTL::Size((V + rows_per_tg - 1u) / rows_per_tg, 1, 1), MTL::Size(128, 1, 1));
      return;
    }

    // M <= 4 uses 1-pass coalesced SIMD (545 GB/s at M=4 vs 436 GB/s for dynamic-extents NAX);
    // M >= 5 switches to Apple10 NAX (avoids 2-pass SIMD weight re-reads).
    auto* pipe_nax =
        (M >= 5u && mlx::core::metal_helpers::supports_apple10_cached(d))
            ? try_get_nc_pipe(d, NcKernel::LmHeadF32Nax)
            : nullptr;

    if (pipe_nax) {
      enc.set_compute_pipeline_state(pipe_nax);
      enc.set_input_array(bound[0], 0);
      bind_resident_input(enc, bound[1], inputs[1], 1);
      enc.set_output_array(outputs[0], 2);
      enc.set_bytes(params, 3);
      enc.dispatch_threadgroups(
          MTL::Size((V + 127u) / 128u, (M + 15u) / 16u, 1), MTL::Size(128, 1, 1));
    } else {
      auto* pipe = get_nc_pipe(d, NcKernel::LmHeadF32Simd).pipe;
      enc.set_compute_pipeline_state(pipe);
      enc.set_input_array(bound[0], 0);
      bind_resident_input(enc, bound[1], inputs[1], 1);
      enc.set_output_array(outputs[0], 2);
      enc.set_bytes(params, 3);
      enc.dispatch_threadgroups(
          MTL::Size((V + 3u) / 4u, (M + 3u) / 4u, 1), MTL::Size(128, 1, 1));
    }
  }
};

class NemochonkLmHeadArgmax final : public mlx::core::fast::Custom {
 public:
  explicit NemochonkLmHeadArgmax(Stream s)
      : Custom(s, [](std::vector<array>) -> std::vector<array> {
          throw std::runtime_error("NemochonkLmHeadArgmax has no fallback");
        }) {}

  DEFINE_NAME(NemochonkLmHeadArgmax)

  bool is_equivalent(const mlx::core::Primitive& other) const override {
    return typeid(*this) == typeid(other);
  }

  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    Shape out_s = inputs[0].shape();
    out_s.pop_back();
    return {out_s};
  }

  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error("NemochonkLmHeadArgmax requires Metal");
  }

  std::vector<array> vjp(
      const std::vector<array>&,
      const std::vector<array>&,
      const std::vector<int>&,
      const std::vector<array>&) override {
    throw std::runtime_error("NemochonkLmHeadArgmax is inference-only");
  }

  void eval_gpu(const std::vector<array>& inputs, std::vector<array>& outputs) override {
    auto& s = stream();
    auto& d = mlx::core::metal::device(s.device);
    auto& enc = mlx::core::metal::get_command_encoder(s);

    std::vector<array> scratch;
    const auto& bound =
        mlx::core::metal_helpers::ensure_aligned_contiguous_ref(inputs, scratch, s, enc);
    outputs[0].set_data(mlx::core::allocator::malloc(outputs[0].nbytes()));

    const uint32_t K = static_cast<uint32_t>(bound[0].shape(-1));
    const uint32_t M = static_cast<uint32_t>(bound[0].size() / K);
    const uint32_t V = static_cast<uint32_t>(bound[1].shape(0));

    // M <= 4 uses 1-pass coalesced SIMD (535 GB/s at M=4 vs 438 GB/s for dynamic-extents NAX);
    // M >= 5 switches to Apple10 NAX (avoids 2-pass SIMD weight re-reads).
    auto* pipe_nax =
        (M >= 5u && mlx::core::metal_helpers::supports_apple10_cached(d))
            ? try_get_nc_pipe(d, NcKernel::LmHeadArgmaxS1Nax)
            : nullptr;
    const bool use_nax = (pipe_nax != nullptr);
    const uint32_t num_splits = use_nax ? ((V + 127u) / 128u) : ((V + 63u) / 64u);

    const auto& s2_e = get_nc_pipe(d, NcKernel::LmHeadArgmaxS2);
    const uint32_t s2_threads = choose_pow2_threads(
        s2_e.max_tg_threads, std::min<uint32_t>(1024u, std::max<uint32_t>(32u, num_splits)));

    array partial_vals({static_cast<int>(M), static_cast<int>(num_splits)},
                       mlx::core::float32, nullptr, {});
    array partial_idxs({static_cast<int>(M), static_cast<int>(num_splits)},
                       mlx::core::int32, nullptr, {});
    partial_vals.set_data(mlx::core::allocator::malloc(partial_vals.nbytes()));
    partial_idxs.set_data(mlx::core::allocator::malloc(partial_idxs.nbytes()));
    enc.add_temporary(partial_vals);
    enc.add_temporary(partial_idxs);

    const NemochonkLmHeadParams params{M, V, K, num_splits, 0.0f, s2_threads, 0u, 0u};

    if (M == 1u) {
      auto* pipe = get_nc_pipe(d, NcKernel::LmHeadArgmaxS1M1).pipe;
      enc.set_compute_pipeline_state(pipe);
      enc.set_input_array(bound[0], 0);
      bind_resident_input(enc, bound[1], inputs[1], 1);
      enc.set_output_array(partial_vals, 2);
      enc.set_output_array(partial_idxs, 3);
      enc.set_bytes(params, 4);
      enc.dispatch_threadgroups(MTL::Size(num_splits, 1, 1), MTL::Size(128, 1, 1));
    } else if (use_nax) {
      enc.set_compute_pipeline_state(pipe_nax);
      enc.set_input_array(bound[0], 0);
      bind_resident_input(enc, bound[1], inputs[1], 1);
      enc.set_output_array(partial_vals, 2);
      enc.set_output_array(partial_idxs, 3);
      enc.set_bytes(params, 4);
      enc.dispatch_threadgroups(
          MTL::Size(num_splits, (M + 15u) / 16u, 1), MTL::Size(128, 1, 1));
    } else {
      auto* pipe = get_nc_pipe(d, NcKernel::LmHeadArgmaxS1Simd).pipe;
      enc.set_compute_pipeline_state(pipe);
      enc.set_input_array(bound[0], 0);
      bind_resident_input(enc, bound[1], inputs[1], 1);
      enc.set_output_array(partial_vals, 2);
      enc.set_output_array(partial_idxs, 3);
      enc.set_bytes(params, 4);
      enc.dispatch_threadgroups(
          MTL::Size(num_splits, (M + 3u) / 4u, 1), MTL::Size(128, 1, 1));
    }

    enc.set_compute_pipeline_state(s2_e.pipe);
    enc.set_input_array(partial_vals, 0);
    enc.set_input_array(partial_idxs, 1);
    enc.set_output_array(outputs[0], 2);
    enc.set_bytes(params, 3);
    enc.dispatch_threadgroups(MTL::Size(M, 1, 1), MTL::Size(s2_threads, 1, 1));
  }
};

class NemochonkMxfp8LmHeadArgmax final : public mlx::core::fast::Custom {
 public:
  explicit NemochonkMxfp8LmHeadArgmax(Stream s)
      : Custom(s, [](std::vector<array>) -> std::vector<array> {
          throw std::runtime_error("NemochonkMxfp8LmHeadArgmax has no fallback");
        }) {}

  DEFINE_NAME(NemochonkMxfp8LmHeadArgmax)

  bool is_equivalent(const mlx::core::Primitive& other) const override {
    return typeid(*this) == typeid(other);
  }

  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    Shape out_s = inputs[0].shape();
    out_s.pop_back();
    return {out_s};
  }

  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error("NemochonkMxfp8LmHeadArgmax requires Metal");
  }

  std::vector<array> vjp(
      const std::vector<array>&,
      const std::vector<array>&,
      const std::vector<int>&,
      const std::vector<array>&) override {
    throw std::runtime_error("NemochonkMxfp8LmHeadArgmax is inference-only");
  }

  void eval_gpu(const std::vector<array>& inputs, std::vector<array>& outputs) override {
    auto& s = stream();
    auto& d = mlx::core::metal::device(s.device);
    auto& enc = mlx::core::metal::get_command_encoder(s);

    // inputs: [x [..., K] BF16, w_u32 [V, K/4] U32, s_u8 [V, K/32] U8]
    std::vector<array> scratch;
    const auto& bound =
        mlx::core::metal_helpers::ensure_aligned_contiguous_ref(inputs, scratch, s, enc);
    outputs[0].set_data(mlx::core::allocator::malloc(outputs[0].nbytes()));

    const uint32_t K = static_cast<uint32_t>(bound[0].shape(-1));
    const uint32_t M = static_cast<uint32_t>(bound[0].size() / K);
    const uint32_t V = static_cast<uint32_t>(bound[1].shape(0));
    const uint32_t num_splits = (V + 63u) / 64u;

    const auto& s2_e = get_nc_pipe(d, NcKernel::LmHeadArgmaxS2);
    const uint32_t s2_threads = choose_pow2_threads(
        s2_e.max_tg_threads, std::min<uint32_t>(1024u, std::max<uint32_t>(32u, num_splits)));

    array partial_vals({static_cast<int>(M), static_cast<int>(num_splits)},
                       mlx::core::float32, nullptr, {});
    array partial_idxs({static_cast<int>(M), static_cast<int>(num_splits)},
                       mlx::core::int32, nullptr, {});
    partial_vals.set_data(mlx::core::allocator::malloc(partial_vals.nbytes()));
    partial_idxs.set_data(mlx::core::allocator::malloc(partial_idxs.nbytes()));
    enc.add_temporary(partial_vals);
    enc.add_temporary(partial_idxs);

    const NemochonkLmHeadParams params{M, V, K, num_splits, 0.0f, s2_threads, 0u, 0u};
    auto* pipe_s1 = get_nc_pipe(d, NcKernel::Mxfp8LmHeadArgmaxS1).pipe;
    enc.set_compute_pipeline_state(pipe_s1);
    enc.set_input_array(bound[0], 0);
    bind_resident_input(enc, bound[1], inputs[1], 1);
    bind_resident_input(enc, bound[2], inputs[2], 2);
    enc.set_output_array(partial_vals, 3);
    enc.set_output_array(partial_idxs, 4);
    enc.set_bytes(params, 5);
    enc.dispatch_threadgroups(
        MTL::Size(num_splits, (M + 3u) / 4u, 1), MTL::Size(128, 1, 1));

    enc.set_compute_pipeline_state(s2_e.pipe);
    enc.set_input_array(partial_vals, 0);
    enc.set_input_array(partial_idxs, 1);
    enc.set_output_array(outputs[0], 2);
    enc.set_bytes(params, 3);
    enc.dispatch_threadgroups(MTL::Size(M, 1, 1), MTL::Size(s2_threads, 1, 1));
  }
};

class NemochonkMxfp8Linear final : public mlx::core::fast::Custom {
 public:
  NemochonkMxfp8Linear(Stream s, float clamp_relu2_scale)
      : Custom(s, [](std::vector<array>) -> std::vector<array> {
          throw std::runtime_error("NemochonkMxfp8Linear has no fallback");
        }),
        clamp_relu2_scale_(clamp_relu2_scale) {}

  DEFINE_NAME(NemochonkMxfp8Linear)

  bool is_equivalent(const mlx::core::Primitive& other) const override {
    if (typeid(*this) != typeid(other)) {
      return false;
    }
    return clamp_relu2_scale_ ==
           static_cast<const NemochonkMxfp8Linear&>(other).clamp_relu2_scale_;
  }

  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    Shape out_s = inputs[0].shape();
    out_s.back() = inputs[1].shape(0);
    return {out_s};
  }

  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error("NemochonkMxfp8Linear requires Metal");
  }

  std::vector<array> vjp(
      const std::vector<array>&,
      const std::vector<array>&,
      const std::vector<int>&,
      const std::vector<array>&) override {
    throw std::runtime_error("NemochonkMxfp8Linear is inference-only");
  }

  void eval_gpu(const std::vector<array>& inputs, std::vector<array>& outputs) override {
    auto& s = stream();
    auto& d = mlx::core::metal::device(s.device);
    auto& enc = mlx::core::metal::get_command_encoder(s);

    // inputs: [x [..., K] BF16, w_u32 [N, K/4] U32, s_u8 [N, K/32] U8]
    std::vector<array> scratch;
    const auto& bound =
        mlx::core::metal_helpers::ensure_aligned_contiguous_ref(inputs, scratch, s, enc);
    outputs[0].set_data(mlx::core::allocator::malloc(outputs[0].nbytes()));

    const uint32_t K = static_cast<uint32_t>(bound[0].shape(-1));
    const uint32_t M = static_cast<uint32_t>(bound[0].size() / K);
    const uint32_t N = static_cast<uint32_t>(bound[1].shape(0));

    const NemochonkLmHeadParams params{M, N, K, 0u, clamp_relu2_scale_, 0u, 0u, 0u};
    if (M == 1u) {
      auto* pipe = get_nc_pipe(d, NcKernel::Mxfp8LinearM1).pipe;
      enc.set_compute_pipeline_state(pipe);
      enc.set_input_array(bound[0], 0);
      bind_resident_input(enc, bound[1], inputs[1], 1);
      bind_resident_input(enc, bound[2], inputs[2], 2);
      enc.set_output_array(outputs[0], 3);
      enc.set_bytes(params, 4);
      enc.dispatch_threadgroups(MTL::Size((N + 7u) / 8u, 1, 1), MTL::Size(64, 1, 1));
      return;
    }
    if (M >= 6u && mlx::core::metal_helpers::supports_apple10_cached(d)) {
      const bool use_bm16 = (M <= 16u) && ((K % 64u) == 0u);
      const bool use_bm64 = (M > 32u) && ((K % 64u) == 0u);
      const NcKernel nk = use_bm16
          ? NcKernel::Mxfp8LinearNaxBm16
          : (use_bm64 ? NcKernel::Mxfp8LinearNaxBm64 : NcKernel::Mxfp8LinearNaxBm32);
      if (auto* pipe = try_get_nc_pipe(d, nk)) {
        const uint32_t bm = use_bm16 ? 16u : (use_bm64 ? 64u : 32u);
        const uint32_t bn = use_bm16 ? 32u : 64u;
        const uint32_t tg = (use_bm16 || use_bm64) ? 128u : 64u;
        enc.set_compute_pipeline_state(pipe);
        enc.set_input_array(bound[0], 0);
        bind_resident_input(enc, bound[1], inputs[1], 1);
        bind_resident_input(enc, bound[2], inputs[2], 2);
        enc.set_output_array(outputs[0], 3);
        enc.set_bytes(params, 4);
        enc.dispatch_threadgroups(
            MTL::Size((N + bn - 1u) / bn, (M + bm - 1u) / bm, 1), MTL::Size(tg, 1, 1));
        return;
      }
    }
    auto* pipe = get_nc_pipe(d, NcKernel::Mxfp8Linear).pipe;
    enc.set_compute_pipeline_state(pipe);
    enc.set_input_array(bound[0], 0);
    bind_resident_input(enc, bound[1], inputs[1], 1);
    bind_resident_input(enc, bound[2], inputs[2], 2);
    enc.set_output_array(outputs[0], 3);
    enc.set_bytes(params, 4);
    enc.dispatch_threadgroups(
        MTL::Size((N + 3u) / 4u, (M + 3u) / 4u, 1), MTL::Size(64, 1, 1));
  }

 private:
  float clamp_relu2_scale_;
};

class NemochonkFp8Roundtrip128 final : public mlx::core::fast::Custom {
 public:
  explicit NemochonkFp8Roundtrip128(Stream s)
      : Custom(s, [](std::vector<array>) -> std::vector<array> {
          throw std::runtime_error("NemochonkFp8Roundtrip128 has no fallback");
        }) {}

  DEFINE_NAME(NemochonkFp8Roundtrip128)

  bool is_equivalent(const mlx::core::Primitive& other) const override {
    return typeid(*this) == typeid(other);
  }

  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    return {inputs[0].shape()};
  }

  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error("NemochonkFp8Roundtrip128 requires Metal");
  }

  std::vector<array> vjp(
      const std::vector<array>&,
      const std::vector<array>&,
      const std::vector<int>&,
      const std::vector<array>&) override {
    throw std::runtime_error("NemochonkFp8Roundtrip128 is inference-only");
  }

  void eval_gpu(const std::vector<array>& inputs, std::vector<array>& outputs) override {
    auto& s = stream();
    auto& d = mlx::core::metal::device(s.device);
    auto& enc = mlx::core::metal::get_command_encoder(s);

    std::vector<array> scratch;
    const auto& bound =
        mlx::core::metal_helpers::ensure_aligned_contiguous_ref(inputs, scratch, s, enc);
    outputs[0].set_data(mlx::core::allocator::malloc(outputs[0].nbytes()));

    const uint32_t total_rows = static_cast<uint32_t>(bound[0].size() / 128u);
    auto* pipe = get_nc_pipe(d, NcKernel::DsaIndexerFp8RoundQ).pipe;
    enc.set_compute_pipeline_state(pipe);
    enc.set_input_array(bound[0], 0);
    enc.set_output_array(outputs[0], 1);
    enc.set_bytes(total_rows, 2);
    enc.dispatch_threadgroups(MTL::Size((total_rows + 3u) / 4u, 1, 1), MTL::Size(128, 1, 1));
  }
};

class NemochonkMxfp4Quantize final : public mlx::core::fast::Custom {
 public:
  explicit NemochonkMxfp4Quantize(Stream s)
      : Custom(s, [](std::vector<array>) -> std::vector<array> {
          throw std::runtime_error("NemochonkMxfp4Quantize has no fallback");
        }) {}

  DEFINE_NAME(NemochonkMxfp4Quantize)

  bool is_equivalent(const mlx::core::Primitive& other) const override {
    return typeid(*this) == typeid(other);
  }

  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    Shape wp = inputs[0].shape();
    wp.back() = inputs[0].shape(-1) / 2;
    Shape sc = inputs[0].shape();
    sc.back() = inputs[0].shape(-1) / 32;
    return {std::move(wp), std::move(sc)};
  }

  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error("NemochonkMxfp4Quantize requires Metal");
  }

  std::vector<array> vjp(
      const std::vector<array>&,
      const std::vector<array>&,
      const std::vector<int>&,
      const std::vector<array>&) override {
    throw std::runtime_error("NemochonkMxfp4Quantize is inference-only");
  }

  void eval_gpu(const std::vector<array>& inputs, std::vector<array>& outputs) override {
    auto& s = stream();
    auto& d = mlx::core::metal::device(s.device);
    auto& enc = mlx::core::metal::get_command_encoder(s);

    std::vector<array> scratch;
    const auto& bound =
        mlx::core::metal_helpers::ensure_aligned_contiguous_ref(inputs, scratch, s, enc);
    outputs[0].set_data(mlx::core::allocator::malloc(outputs[0].nbytes()));
    outputs[1].set_data(mlx::core::allocator::malloc(outputs[1].nbytes()));

    const uint32_t K = static_cast<uint32_t>(bound[0].shape(-1));
    const uint32_t N_rows = static_cast<uint32_t>(bound[0].size() / K);
    uint32_t flags = 0u;
    if (bound[0].dtype() == mlx::core::float32) flags |= (1u << 0u);

    const NemochonkMxfp8PackParams params{N_rows, K, flags, 0u};
    auto* pipe = get_nc_pipe(d, NcKernel::Mxfp4Quantize).pipe;
    enc.set_compute_pipeline_state(pipe);
    bind_resident_input(enc, bound[0], inputs[0], 0);
    enc.set_output_array(outputs[0], 1);
    enc.set_output_array(outputs[1], 2);
    enc.set_bytes(params, 3);
    const uint64_t total_groups = static_cast<uint64_t>(N_rows) * static_cast<uint64_t>(K >> 5u);
    const uint64_t tgs = (total_groups + 63ull) / 64ull;
    enc.dispatch_threadgroups(MTL::Size(static_cast<size_t>(tgs), 1, 1), MTL::Size(256, 1, 1));
  }
};

class NemochonkMxfp4LmHeadArgmax final : public mlx::core::fast::Custom {
 public:
  explicit NemochonkMxfp4LmHeadArgmax(Stream s)
      : Custom(s, [](std::vector<array>) -> std::vector<array> {
          throw std::runtime_error("NemochonkMxfp4LmHeadArgmax has no fallback");
        }) {}

  DEFINE_NAME(NemochonkMxfp4LmHeadArgmax)

  bool is_equivalent(const mlx::core::Primitive& other) const override {
    return typeid(*this) == typeid(other);
  }

  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    Shape out_s = inputs[0].shape();
    out_s.pop_back();
    return {out_s};
  }

  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error("NemochonkMxfp4LmHeadArgmax requires Metal");
  }

  std::vector<array> vjp(
      const std::vector<array>&,
      const std::vector<array>&,
      const std::vector<int>&,
      const std::vector<array>&) override {
    throw std::runtime_error("NemochonkMxfp4LmHeadArgmax is inference-only");
  }

  void eval_gpu(const std::vector<array>& inputs, std::vector<array>& outputs) override {
    auto& s = stream();
    auto& d = mlx::core::metal::device(s.device);
    auto& enc = mlx::core::metal::get_command_encoder(s);

    // inputs: [x [..., K] BF16, w_q [V, K/2] U8, w_s [V, K/32] U8]
    std::vector<array> scratch;
    const auto& bound =
        mlx::core::metal_helpers::ensure_aligned_contiguous_ref(inputs, scratch, s, enc);
    outputs[0].set_data(mlx::core::allocator::malloc(outputs[0].nbytes()));

    const uint32_t K = static_cast<uint32_t>(bound[0].shape(-1));
    const uint32_t M = static_cast<uint32_t>(bound[0].size() / K);
    const uint32_t V = static_cast<uint32_t>(bound[1].shape(0));
    const uint32_t num_splits = (V + 63u) / 64u;

    const auto& s2_e = get_nc_pipe(d, NcKernel::LmHeadArgmaxS2);
    const uint32_t s2_threads = choose_pow2_threads(
        s2_e.max_tg_threads, std::min<uint32_t>(1024u, std::max<uint32_t>(32u, num_splits)));

    array partial_vals({static_cast<int>(M), static_cast<int>(num_splits)},
                       mlx::core::float32, nullptr, {});
    array partial_idxs({static_cast<int>(M), static_cast<int>(num_splits)},
                       mlx::core::int32, nullptr, {});
    partial_vals.set_data(mlx::core::allocator::malloc(partial_vals.nbytes()));
    partial_idxs.set_data(mlx::core::allocator::malloc(partial_idxs.nbytes()));
    enc.add_temporary(partial_vals);
    enc.add_temporary(partial_idxs);

    const NemochonkLmHeadParams params{M, V, K, num_splits, 0.0f, s2_threads, 0u, 0u};
    auto* pipe_s1 = get_nc_pipe(d, NcKernel::Mxfp4LmHeadArgmaxS1).pipe;
    enc.set_compute_pipeline_state(pipe_s1);
    enc.set_input_array(bound[0], 0);
    bind_resident_input(enc, bound[1], inputs[1], 1);
    bind_resident_input(enc, bound[2], inputs[2], 2);
    enc.set_output_array(partial_vals, 3);
    enc.set_output_array(partial_idxs, 4);
    enc.set_bytes(params, 5);
    enc.dispatch_threadgroups(
        MTL::Size(num_splits, (M + 3u) / 4u, 1), MTL::Size(128, 1, 1));

    enc.set_compute_pipeline_state(s2_e.pipe);
    enc.set_input_array(partial_vals, 0);
    enc.set_input_array(partial_idxs, 1);
    enc.set_output_array(outputs[0], 2);
    enc.set_bytes(params, 3);
    enc.dispatch_threadgroups(MTL::Size(M, 1, 1), MTL::Size(s2_threads, 1, 1));
  }
};

class NemochonkMxfp4LmHeadTopk16 final : public mlx::core::fast::Custom {
 public:
  explicit NemochonkMxfp4LmHeadTopk16(Stream s)
      : Custom(s, [](std::vector<array>) -> std::vector<array> {
          throw std::runtime_error("NemochonkMxfp4LmHeadTopk16 has no fallback");
        }) {}

  DEFINE_NAME(NemochonkMxfp4LmHeadTopk16)

  bool is_equivalent(const mlx::core::Primitive& other) const override {
    return typeid(*this) == typeid(other);
  }

  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    Shape ids_s = inputs[0].shape();
    ids_s.back() = 16;
    Shape vals_s = ids_s;
    Shape nan_s = inputs[0].shape();
    nan_s.pop_back();
    return {std::move(ids_s), std::move(vals_s), std::move(nan_s)};
  }

  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error("NemochonkMxfp4LmHeadTopk16 requires Metal");
  }

  std::vector<array> vjp(
      const std::vector<array>&,
      const std::vector<array>&,
      const std::vector<int>&,
      const std::vector<array>&) override {
    throw std::runtime_error("NemochonkMxfp4LmHeadTopk16 is inference-only");
  }

  void eval_gpu(const std::vector<array>& inputs, std::vector<array>& outputs) override {
    auto& s = stream();
    auto& d = mlx::core::metal::device(s.device);
    auto& enc = mlx::core::metal::get_command_encoder(s);

    // inputs: [x [..., K] BF16, w_q [V, K/2] U8, w_s [V, K/32] U8]
    std::vector<array> scratch;
    const auto& bound =
        mlx::core::metal_helpers::ensure_aligned_contiguous_ref(inputs, scratch, s, enc);
    outputs[0].set_data(mlx::core::allocator::malloc(outputs[0].nbytes()));
    outputs[1].set_data(mlx::core::allocator::malloc(outputs[1].nbytes()));
    outputs[2].set_data(mlx::core::allocator::malloc(outputs[2].nbytes()));

    const uint32_t K = static_cast<uint32_t>(bound[0].shape(-1));
    const uint32_t M = static_cast<uint32_t>(bound[0].size() / K);
    const uint32_t V = static_cast<uint32_t>(bound[1].shape(0));

    const auto& s2_e = get_nc_pipe(d, NcKernel::Mxfp4LmHeadTopk16S2);
    const uint32_t s2_max_tg = choose_pow2_threads(s2_e.max_tg_threads, 1024u);
    const uint32_t max_splits = std::min<uint32_t>(4096u, 4u * s2_max_tg);
    const uint32_t num_splits = std::max<uint32_t>(
        1u, std::min<uint32_t>(max_splits, (V + 63u) / 64u));
    const uint32_t min_s2_threads = (num_splits + 3u) / 4u;
    uint32_t s2_threads = 32u;
    while (s2_threads < min_s2_threads && s2_threads < s2_max_tg) {
      s2_threads <<= 1u;
    }

    array partial_vals({static_cast<int>(M), static_cast<int>(num_splits), 16},
                       mlx::core::float32, nullptr, {});
    array partial_ids({static_cast<int>(M), static_cast<int>(num_splits), 16},
                      mlx::core::int32, nullptr, {});
    array partial_has_nan({static_cast<int>(M), static_cast<int>(num_splits)},
                          mlx::core::uint32, nullptr, {});
    for (array* tmp : {&partial_vals, &partial_ids, &partial_has_nan}) {
      tmp->set_data(mlx::core::allocator::malloc(tmp->nbytes()));
      enc.add_temporary(*tmp);
    }

    const NemochonkLmHeadParams params{M, V, K, num_splits, 0.0f, s2_threads, 0u, 0u};
    auto* pipe_s1 = get_nc_pipe(d, NcKernel::Mxfp4LmHeadTopk16S1).pipe;
    enc.set_compute_pipeline_state(pipe_s1);
    enc.set_input_array(bound[0], 0);
    bind_resident_input(enc, bound[1], inputs[1], 1);
    bind_resident_input(enc, bound[2], inputs[2], 2);
    enc.set_output_array(partial_vals, 3);
    enc.set_output_array(partial_ids, 4);
    enc.set_output_array(partial_has_nan, 5);
    enc.set_bytes(params, 6);
    enc.dispatch_threadgroups(
        MTL::Size(num_splits, (M + 3u) / 4u, 1), MTL::Size(128, 1, 1));

    enc.set_compute_pipeline_state(s2_e.pipe);
    enc.set_input_array(partial_vals, 0);
    enc.set_input_array(partial_ids, 1);
    enc.set_input_array(partial_has_nan, 2);
    enc.set_output_array(outputs[0], 3);
    enc.set_output_array(outputs[1], 4);
    enc.set_output_array(outputs[2], 5);
    enc.set_bytes(params, 6);
    enc.dispatch_threadgroups(MTL::Size(M, 1, 1), MTL::Size(s2_threads, 1, 1));
  }
};

class NemochonkSparseTopk16Sample final : public mlx::core::fast::Custom {
 public:
  NemochonkSparseTopk16Sample(
      Stream s,
      uint32_t eff_k,
      int32_t vocab_size,
      float temperature,
      float top_p,
      float min_p,
      bool is_greedy,
      bool temperature_first)
      : Custom(s, [](std::vector<array>) -> std::vector<array> {
          throw std::runtime_error("NemochonkSparseTopk16Sample has no fallback");
        }),
        eff_k_(eff_k),
        vocab_size_(vocab_size),
        temperature_(temperature),
        top_p_(top_p),
        min_p_(min_p),
        is_greedy_(is_greedy),
        temperature_first_(temperature_first) {}

  DEFINE_NAME(NemochonkSparseTopk16Sample)

  bool is_equivalent(const mlx::core::Primitive& other) const override {
    if (typeid(*this) != typeid(other)) {
      return false;
    }
    const auto& o = static_cast<const NemochonkSparseTopk16Sample&>(other);
    return eff_k_ == o.eff_k_ && vocab_size_ == o.vocab_size_ &&
           temperature_ == o.temperature_ && top_p_ == o.top_p_ && min_p_ == o.min_p_ &&
           is_greedy_ == o.is_greedy_ && temperature_first_ == o.temperature_first_;
  }

  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    const int M = (inputs[0].ndim() == 1) ? 1 : inputs[0].shape(0);
    return {
        Shape{M},
        Shape{M, static_cast<int>(eff_k_)},
        Shape{M, static_cast<int>(eff_k_)},
    };
  }

  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error("NemochonkSparseTopk16Sample requires Metal");
  }

  std::vector<array> vjp(
      const std::vector<array>&,
      const std::vector<array>&,
      const std::vector<int>&,
      const std::vector<array>&) override {
    throw std::runtime_error("NemochonkSparseTopk16Sample is inference-only");
  }

  void eval_gpu(const std::vector<array>& inputs, std::vector<array>& outputs) override {
    auto& s = stream();
    auto& d = mlx::core::metal::device(s.device);
    auto& enc = mlx::core::metal::get_command_encoder(s);

    // inputs: [top16_ids, top16_vals, no_nan, uniforms]
    std::vector<array> scratch;
    const auto& bound =
        mlx::core::metal_helpers::ensure_aligned_contiguous_ref(inputs, scratch, s, enc);
    outputs[0].set_data(mlx::core::allocator::malloc(outputs[0].nbytes()));
    outputs[1].set_data(mlx::core::allocator::malloc(outputs[1].nbytes()));
    outputs[2].set_data(mlx::core::allocator::malloc(outputs[2].nbytes()));

    const uint32_t M =
        (bound[0].ndim() == 1) ? 1u : static_cast<uint32_t>(bound[0].shape(0));
    uint32_t flags = 0u;
    if (is_greedy_) flags |= (1u << 0u);
    if (temperature_first_) flags |= (1u << 1u);
    const NemochonkSparseTopk16SampleParams params{
        M, eff_k_, vocab_size_, temperature_, top_p_, min_p_, flags, 0u};

    auto* pipe = get_nc_pipe(d, NcKernel::SparseTopk16Sample).pipe;
    enc.set_compute_pipeline_state(pipe);
    enc.set_input_array(bound[0], 0);
    enc.set_input_array(bound[1], 1);
    enc.set_input_array(bound[2], 2);
    enc.set_input_array(bound[3], 3);
    enc.set_output_array(outputs[0], 4);
    enc.set_output_array(outputs[1], 5);
    enc.set_output_array(outputs[2], 6);
    enc.set_bytes(params, 7);
    enc.dispatch_threadgroups(MTL::Size(M, 1, 1), MTL::Size(32, 1, 1));
  }

 private:
  uint32_t eff_k_;
  int32_t vocab_size_;
  float temperature_;
  float top_p_;
  float min_p_;
  bool is_greedy_;
  bool temperature_first_;
};

#endif // MLX_NODE_METAL_ENABLED

} // namespace

namespace mlx::core::nemochonk_ops {

void clear_nemochonk_ops_scratch() {
#ifdef MLX_NODE_METAL_ENABLED
  nemochonk_moe_t1_scratch_pool().clear();
#endif
}

} // namespace mlx::core::nemochonk_ops

// ============================================================================
// C FFI Entry Points (all exceptions caught; non-Metal builds return null/false)
// ============================================================================

extern "C" bool mlx_nemochonk_metal_available() {
#ifdef MLX_NODE_METAL_ENABLED
  try {
    if (!metal_gpu_active()) {
      return false;
    }
    auto stream = mlx::core::default_stream(mlx::core::Device::gpu);
    auto& dev = mlx::core::metal::device(stream.device);
    return try_get_nc_pipe(dev, NcKernel::WideReadNorm) != nullptr &&
           try_get_nc_pipe(dev, NcKernel::Mxfp4MoeW1ActR4) != nullptr &&
           try_get_nc_pipe(dev, NcKernel::Mxfp4MoeW2CombineNormT1) != nullptr;
  } catch (...) {
    return false;
  }
#else
  return false;
#endif
}

extern "C" bool mlx_nemochonk_cuda_available() {
#ifdef MLX_NODE_CUDA_ENABLED
  return mlx_node::nemochonk_cuda::nemochonk_cuda_available();
#else
  return false;
#endif
}

extern "C" mlx_array* mlx_nemochonk_wide_read_norm(
    mlx_array* r,
    mlx_array* read_logit,
    mlx_array* norm_w,
    float eps) {
#ifdef MLX_NODE_METAL_ENABLED
  try {
    if (!metal_gpu_active() || !r || !read_logit || !norm_w ||
        !std::isfinite(eps) || eps < 0.0f) {
      return nullptr;
    }
    const auto& r_a = *reinterpret_cast<array*>(r);
    const auto& l_a = *reinterpret_cast<array*>(read_logit);
    const auto& w_a = *reinterpret_cast<array*>(norm_w);
    if (r_a.ndim() != 3 || r_a.shape(0) < 1 || r_a.shape(1) < 1 || r_a.shape(2) < 1 ||
        !is_bf16_or_f32(r_a.dtype()) || !is_bf16_or_f32(l_a.dtype()) ||
        !is_bf16_or_f32(w_a.dtype()) ||
        l_a.size() != static_cast<size_t>(r_a.shape(1)) ||
        w_a.size() != static_cast<size_t>(r_a.shape(2))) {
      return nullptr;
    }
    auto stream = mlx::core::default_stream(mlx::core::Device::gpu);
    auto& dev = mlx::core::metal::device(stream.device);
    if (!get_nc_pipe(dev, NcKernel::WideReadNorm).pipe) {
      return nullptr;
    }
    auto prim = std::make_shared<NemochonkWideReadNorm>(stream, eps);
    auto res = array::make_arrays(
        {Shape{r_a.shape(0), r_a.shape(2)}},
        {mlx::core::bfloat16},
        prim,
        {r_a, l_a, w_a});
    return reinterpret_cast<mlx_array*>(new array(std::move(res[0])));
  } catch (const std::exception& e) {
    std::cerr << "mlx_nemochonk_wide_read_norm: " << e.what() << std::endl;
    return nullptr;
  } catch (...) {
    return nullptr;
  }
#elif defined(MLX_NODE_CUDA_ENABLED)
  return mlx_node::nemochonk_cuda::wide_read_norm(r, read_logit, norm_w, eps);
#else
  (void)r;
  (void)read_logit;
  (void)norm_w;
  (void)eps;
  return nullptr;
#endif
}

extern "C" bool mlx_nemochonk_wide_dual_read_norm(
    mlx_array* r,
    mlx_array* read_logit_a,
    mlx_array* norm_w_a,
    mlx_array* read_logit_b,
    mlx_array* norm_w_b,
    float eps,
    mlx_array** out_a,
    mlx_array** out_b) {
  if (!out_a || !out_b) return false;
  *out_a = nullptr;
  *out_b = nullptr;
#ifdef MLX_NODE_METAL_ENABLED
  try {
    if (!metal_gpu_active() || !r || !read_logit_a || !norm_w_a ||
        !read_logit_b || !norm_w_b || !std::isfinite(eps) || eps < 0.0f) {
      return false;
    }
    const auto& r_a = *reinterpret_cast<array*>(r);
    const auto& la = *reinterpret_cast<array*>(read_logit_a);
    const auto& wa = *reinterpret_cast<array*>(norm_w_a);
    const auto& lb = *reinterpret_cast<array*>(read_logit_b);
    const auto& wb = *reinterpret_cast<array*>(norm_w_b);
    if (r_a.ndim() != 3 || r_a.shape(0) < 1 || r_a.shape(1) < 1 || r_a.shape(2) < 1 ||
        !is_bf16_or_f32(r_a.dtype()) || !is_bf16_or_f32(la.dtype()) ||
        !is_bf16_or_f32(wa.dtype()) || !is_bf16_or_f32(lb.dtype()) ||
        !is_bf16_or_f32(wb.dtype()) ||
        la.size() != static_cast<size_t>(r_a.shape(1)) ||
        lb.size() != static_cast<size_t>(r_a.shape(1)) ||
        wa.size() != static_cast<size_t>(r_a.shape(2)) ||
        wb.size() != static_cast<size_t>(r_a.shape(2))) {
      return false;
    }
    auto stream = mlx::core::default_stream(mlx::core::Device::gpu);
    auto& dev = mlx::core::metal::device(stream.device);
    if (!get_nc_pipe(dev, NcKernel::WideDualReadNorm).pipe) {
      return false;
    }
    auto prim = std::make_shared<NemochonkWideDualReadNorm>(stream, eps);
    Shape out_s{r_a.shape(0), r_a.shape(2)};
    auto res = array::make_arrays(
        {out_s, out_s},
        {mlx::core::bfloat16, mlx::core::bfloat16},
        prim,
        {r_a, la, wa, lb, wb});
    auto oa = std::make_unique<array>(std::move(res[0]));
    auto ob = std::make_unique<array>(std::move(res[1]));
    *out_a = reinterpret_cast<mlx_array*>(oa.release());
    *out_b = reinterpret_cast<mlx_array*>(ob.release());
    return true;
  } catch (const std::exception& e) {
    std::cerr << "mlx_nemochonk_wide_dual_read_norm: " << e.what() << std::endl;
    return false;
  } catch (...) {
    return false;
  }
#elif defined(MLX_NODE_CUDA_ENABLED)
  return mlx_node::nemochonk_cuda::wide_dual_read_norm(
      r, read_logit_a, norm_w_a, read_logit_b, norm_w_b, eps, out_a, out_b);
#else
  (void)r;
  (void)read_logit_a;
  (void)norm_w_a;
  (void)read_logit_b;
  (void)norm_w_b;
  (void)eps;
  return false;
#endif
}

extern "C" mlx_array* mlx_nemochonk_wide_write(
    mlx_array* r,
    mlx_array* u_a,
    mlx_array* u_b,
    mlx_array* write_logit,
    mlx_array* retention_logit,
    float max_forget) {
#ifdef MLX_NODE_METAL_ENABLED
  try {
    if (!metal_gpu_active() || !r || !u_a || !write_logit || !retention_logit ||
        !std::isfinite(max_forget)) {
      return nullptr;
    }
    const auto& r_a = *reinterpret_cast<array*>(r);
    const auto& ua = *reinterpret_cast<array*>(u_a);
    const auto& wl = *reinterpret_cast<array*>(write_logit);
    const auto& rl = *reinterpret_cast<array*>(retention_logit);
    if (r_a.ndim() != 3 || r_a.shape(0) < 1 || r_a.shape(1) < 1 || r_a.shape(2) < 1 ||
        !is_bf16_or_f32(r_a.dtype()) || !is_bf16_or_f32(ua.dtype()) ||
        !is_bf16_or_f32(wl.dtype()) || !is_bf16_or_f32(rl.dtype()) ||
        ua.ndim() != 2 || ua.shape(0) != r_a.shape(0) || ua.shape(1) != r_a.shape(2) ||
        wl.size() != static_cast<size_t>(r_a.shape(1)) ||
        rl.size() != static_cast<size_t>(r_a.shape(1))) {
      return nullptr;
    }
    std::vector<array> in{r_a, ua, wl, rl};
    const bool has_u_b = (u_b != nullptr);
    if (has_u_b) {
      const auto& ub = *reinterpret_cast<array*>(u_b);
      if (!is_bf16_or_f32(ub.dtype()) || ub.ndim() != 2 ||
          ub.shape(0) != r_a.shape(0) || ub.shape(1) != r_a.shape(2)) {
        return nullptr;
      }
      in.push_back(ub);
    }
    auto stream = mlx::core::default_stream(mlx::core::Device::gpu);
    auto& dev = mlx::core::metal::device(stream.device);
    if (!get_nc_pipe(dev, NcKernel::WideWrite).pipe) {
      return nullptr;
    }
    auto prim = std::make_shared<NemochonkWideWrite>(stream, max_forget, has_u_b);
    auto res = array::make_arrays({r_a.shape()}, {r_a.dtype()}, prim, std::move(in));
    return reinterpret_cast<mlx_array*>(new array(std::move(res[0])));
  } catch (const std::exception& e) {
    std::cerr << "mlx_nemochonk_wide_write: " << e.what() << std::endl;
    return nullptr;
  } catch (...) {
    return nullptr;
  }
#elif defined(MLX_NODE_CUDA_ENABLED)
  return mlx_node::nemochonk_cuda::wide_write(
      r, u_a, u_b, write_logit, retention_logit, max_forget);
#else
  (void)r;
  (void)u_a;
  (void)u_b;
  (void)write_logit;
  (void)retention_logit;
  (void)max_forget;
  return nullptr;
#endif
}

extern "C" bool mlx_nemochonk_gdp_decode_batch(
    mlx_array* qkv_gate,
    mlx_array* decay_beta,
    mlx_array* conv_w,
    mlx_array* a_log,
    mlx_array* dt_bias,
    mlx_array* o_norm_w,
    mlx_array* conv_state_in,
    mlx_array* rec_state_in,
    uint32_t num_householder,
    float decay_lower_bound,
    float norm_eps,
    bool save_tape,
    mlx_array** out_y,
    mlx_array** out_conv_state,
    mlx_array** out_rec_state,
    mlx_array** out_rec_tape,
    mlx_array** out_conv_tape) {
  if (!out_y || !out_conv_state || !out_rec_state) return false;
  *out_y = nullptr;
  *out_conv_state = nullptr;
  *out_rec_state = nullptr;
  if (out_rec_tape) *out_rec_tape = nullptr;
  if (out_conv_tape) *out_conv_tape = nullptr;
#ifdef MLX_NODE_METAL_ENABLED
  try {
    if (!metal_gpu_active() || !qkv_gate || !decay_beta || !conv_w || !a_log ||
        !dt_bias || !o_norm_w || !conv_state_in || !rec_state_in ||
        num_householder < 1u || num_householder > 8u ||
        !std::isfinite(decay_lower_bound) || !std::isfinite(norm_eps) || norm_eps < 0.0f) {
      return false;
    }
    if (save_tape && (!out_rec_tape || !out_conv_tape)) {
      return false;
    }
    const auto& qkv_a = *reinterpret_cast<array*>(qkv_gate);
    const auto& db_a = *reinterpret_cast<array*>(decay_beta);
    const auto& cw_a = *reinterpret_cast<array*>(conv_w);
    const auto& alog_a = *reinterpret_cast<array*>(a_log);
    const auto& dt_a = *reinterpret_cast<array*>(dt_bias);
    const auto& nw_a = *reinterpret_cast<array*>(o_norm_w);
    const auto& cin_a = *reinterpret_cast<array*>(conv_state_in);
    const auto& rin_a = *reinterpret_cast<array*>(rec_state_in);

    if (qkv_a.ndim() != 3 || qkv_a.dtype() != mlx::core::bfloat16 ||
        db_a.ndim() != 3 || !is_bf16_or_f32(db_a.dtype()) ||
        !is_bf16_or_f32(cw_a.dtype()) ||
        alog_a.dtype() != mlx::core::float32 ||
        dt_a.dtype() != mlx::core::float32 ||
        !is_bf16_or_f32(nw_a.dtype()) ||
        cin_a.ndim() != 3 || cin_a.dtype() != mlx::core::bfloat16 ||
        rin_a.ndim() != 4 || rin_a.dtype() != mlx::core::float32) {
      return false;
    }

    const int B = qkv_a.shape(0);
    const int K = qkv_a.shape(1);
    const int H = rin_a.shape(1);
    const int n_H = static_cast<int>(num_householder);
    const int C_conv = H * (128 + n_H * 128 + n_H * 64);
    const int C_all = C_conv + H * 64;

    if (B < 1 || K < 1 || H < 1 || qkv_a.shape(2) != C_all ||
        db_a.shape(0) != B || db_a.shape(1) != K || db_a.shape(2) != H * (1 + n_H) ||
        cw_a.size() != static_cast<size_t>(C_conv) * 4u ||
        alog_a.size() != static_cast<size_t>(H) ||
        dt_a.size() != static_cast<size_t>(H) ||
        cin_a.shape(0) != B || cin_a.shape(1) != 3 || cin_a.shape(2) != C_conv ||
        rin_a.shape(0) != B || rin_a.shape(2) != 64 || rin_a.shape(3) != 128) {
      return false;
    }
    const bool norm_shared = (nw_a.size() == 64u);
    if (!norm_shared && nw_a.size() != static_cast<size_t>(H) * 64u) {
      return false;
    }

    auto stream = mlx::core::default_stream(mlx::core::Device::gpu);
    auto& dev = mlx::core::metal::device(stream.device);
    if (!get_nc_pipe(dev, NcKernel::GdpDecodeBatch).pipe) {
      return false;
    }

    std::vector<Shape> out_shapes{
        Shape{B, K, H * 64},
        Shape{B, 3, C_conv},
        Shape{B, H, 64, 128},
    };
    std::vector<Dtype> out_dtypes{
        mlx::core::bfloat16,
        mlx::core::bfloat16,
        mlx::core::float32,
    };
    if (save_tape) {
      out_shapes.push_back(Shape{B, K, H, 64, 128});
      out_shapes.push_back(Shape{B, K, 3, C_conv});
      out_dtypes.push_back(mlx::core::float32);
      out_dtypes.push_back(mlx::core::bfloat16);
    }

    auto prim = std::make_shared<NemochonkGdpDecodeBatch>(
        stream, static_cast<uint32_t>(H), num_householder,
        decay_lower_bound, norm_eps, save_tape, norm_shared);
    auto res = array::make_arrays(
        std::move(out_shapes), std::move(out_dtypes), prim,
        {qkv_a, db_a, cw_a, alog_a, dt_a, nw_a, cin_a, rin_a});

    auto oy = std::make_unique<array>(std::move(res[0]));
    auto oc = std::make_unique<array>(std::move(res[1]));
    auto or_s = std::make_unique<array>(std::move(res[2]));
    std::unique_ptr<array> ort;
    std::unique_ptr<array> oct;
    if (save_tape) {
      ort = std::make_unique<array>(std::move(res[3]));
      oct = std::make_unique<array>(std::move(res[4]));
    }
    *out_y = reinterpret_cast<mlx_array*>(oy.release());
    *out_conv_state = reinterpret_cast<mlx_array*>(oc.release());
    *out_rec_state = reinterpret_cast<mlx_array*>(or_s.release());
    if (save_tape) {
      *out_rec_tape = reinterpret_cast<mlx_array*>(ort.release());
      *out_conv_tape = reinterpret_cast<mlx_array*>(oct.release());
    }
    return true;
  } catch (const std::exception& e) {
    std::cerr << "mlx_nemochonk_gdp_decode_batch: " << e.what() << std::endl;
    return false;
  } catch (...) {
    return false;
  }
#elif defined(MLX_NODE_CUDA_ENABLED)
  return mlx_node::nemochonk_cuda::gdp_decode_batch(
      qkv_gate, decay_beta, conv_w, a_log, dt_bias, o_norm_w, conv_state_in,
      rec_state_in, num_householder, decay_lower_bound, norm_eps, save_tape,
      out_y, out_conv_state, out_rec_state, out_rec_tape, out_conv_tape);
#else
  (void)qkv_gate; (void)decay_beta; (void)conv_w; (void)a_log; (void)dt_bias;
  (void)o_norm_w; (void)conv_state_in; (void)rec_state_in;
  (void)num_householder; (void)decay_lower_bound; (void)norm_eps; (void)save_tape;
  return false;
#endif
}

extern "C" bool mlx_nemochonk_gdp_decode_lanes(
    mlx_array* qkv_gate,
    mlx_array* decay_beta,
    mlx_array* conv_w,
    mlx_array* a_log,
    mlx_array* dt_bias,
    mlx_array* o_norm_w,
    mlx_array* const* conv_states_in,
    mlx_array* const* rec_states_in,
    size_t b,
    uint32_t num_householder,
    float decay_lower_bound,
    float norm_eps,
    mlx_array** out_y,
    mlx_array** out_conv_states,
    mlx_array** out_rec_states) {
  if (!out_y || !out_conv_states || !out_rec_states || b == 0u) return false;
  *out_y = nullptr;
  for (size_t i = 0u; i < b; ++i) {
    out_conv_states[i] = nullptr;
    out_rec_states[i] = nullptr;
  }
#ifdef MLX_NODE_METAL_ENABLED
  try {
    if (!metal_gpu_active() || !qkv_gate || !decay_beta || !conv_w || !a_log ||
        !dt_bias || !o_norm_w || !conv_states_in || !rec_states_in ||
        b > static_cast<size_t>(INT32_MAX) ||
        num_householder < 1u || num_householder > 8u ||
        !std::isfinite(decay_lower_bound) || !std::isfinite(norm_eps) || norm_eps < 0.0f) {
      return false;
    }
    const auto& qkv_a = *reinterpret_cast<array*>(qkv_gate);
    const auto& db_a = *reinterpret_cast<array*>(decay_beta);
    const auto& cw_a = *reinterpret_cast<array*>(conv_w);
    const auto& alog_a = *reinterpret_cast<array*>(a_log);
    const auto& dt_a = *reinterpret_cast<array*>(dt_bias);
    const auto& nw_a = *reinterpret_cast<array*>(o_norm_w);

    if (qkv_a.ndim() != 3 || qkv_a.dtype() != mlx::core::bfloat16 ||
        db_a.ndim() != 3 || !is_bf16_or_f32(db_a.dtype()) ||
        !is_bf16_or_f32(cw_a.dtype()) ||
        alog_a.dtype() != mlx::core::float32 ||
        dt_a.dtype() != mlx::core::float32 ||
        !is_bf16_or_f32(nw_a.dtype())) {
      return false;
    }

    const int B = static_cast<int>(b);
    const int H = static_cast<int>(alog_a.size());
    const int n_H = static_cast<int>(num_householder);
    const int C_conv = H * (128 + n_H * 128 + n_H * 64);
    const int C_all = C_conv + H * 64;

    if (B < 1 || H < 1 ||
        qkv_a.shape(0) != B || qkv_a.shape(1) != 1 || qkv_a.shape(2) != C_all ||
        db_a.shape(0) != B || db_a.shape(1) != 1 || db_a.shape(2) != H * (1 + n_H) ||
        cw_a.size() != static_cast<size_t>(C_conv) * 4u ||
        dt_a.size() != static_cast<size_t>(H)) {
      return false;
    }
    const bool norm_shared = (nw_a.size() == 64u);
    if (!norm_shared && nw_a.size() != static_cast<size_t>(H) * 64u) {
      return false;
    }

    std::vector<array> in;
    in.reserve(6u + 2u * b);
    in.push_back(qkv_a);
    in.push_back(db_a);
    in.push_back(cw_a);
    in.push_back(alog_a);
    in.push_back(dt_a);
    in.push_back(nw_a);

    for (size_t i = 0u; i < b; ++i) {
      if (!conv_states_in[i]) return false;
      const auto& cin = *reinterpret_cast<array*>(conv_states_in[i]);
      if (cin.ndim() != 2 || cin.dtype() != mlx::core::bfloat16 ||
          cin.shape(0) != 3 || cin.shape(1) != C_conv) {
        return false;
      }
      in.push_back(cin);
    }
    for (size_t i = 0u; i < b; ++i) {
      if (!rec_states_in[i]) return false;
      const auto& rin = *reinterpret_cast<array*>(rec_states_in[i]);
      if (rin.ndim() != 3 || rin.dtype() != mlx::core::float32 ||
          rin.shape(0) != H || rin.shape(1) != 64 || rin.shape(2) != 128) {
        return false;
      }
      in.push_back(rin);
    }

    auto stream = mlx::core::default_stream(mlx::core::Device::gpu);
    auto& dev = mlx::core::metal::device(stream.device);
    if (!get_nc_pipe(dev, NcKernel::GdpDecodeLanesVsplit4).pipe ||
        !get_nc_pipe(dev, NcKernel::GdpPrefillGateNorm).pipe) {
      return false;
    }

    std::vector<Shape> out_shapes;
    std::vector<Dtype> out_dtypes;
    out_shapes.reserve(1u + 2u * b);
    out_dtypes.reserve(1u + 2u * b);
    out_shapes.push_back(Shape{B, 1, H * 64});
    out_dtypes.push_back(mlx::core::bfloat16);
    for (size_t i = 0u; i < b; ++i) {
      out_shapes.push_back(Shape{3, C_conv});
      out_dtypes.push_back(mlx::core::bfloat16);
    }
    for (size_t i = 0u; i < b; ++i) {
      out_shapes.push_back(Shape{H, 64, 128});
      out_dtypes.push_back(mlx::core::float32);
    }

    auto prim = std::make_shared<NemochonkGdpDecodeLanes>(
        stream, static_cast<uint32_t>(b), static_cast<uint32_t>(H), num_householder,
        decay_lower_bound, norm_eps, norm_shared);
    auto res = array::make_arrays(
        std::move(out_shapes), std::move(out_dtypes), prim, std::move(in));

    auto oy = std::make_unique<array>(std::move(res[0]));
    std::vector<std::unique_ptr<array>> ocs;
    std::vector<std::unique_ptr<array>> ors;
    ocs.reserve(b);
    ors.reserve(b);
    for (size_t i = 0u; i < b; ++i) {
      ocs.push_back(std::make_unique<array>(std::move(res[1u + i])));
      ors.push_back(std::make_unique<array>(std::move(res[1u + b + i])));
    }

    *out_y = reinterpret_cast<mlx_array*>(oy.release());
    for (size_t i = 0u; i < b; ++i) {
      out_conv_states[i] = reinterpret_cast<mlx_array*>(ocs[i].release());
      out_rec_states[i] = reinterpret_cast<mlx_array*>(ors[i].release());
    }
    return true;
  } catch (const std::exception& e) {
    std::cerr << "mlx_nemochonk_gdp_decode_lanes: " << e.what() << std::endl;
    return false;
  } catch (...) {
    return false;
  }
#elif defined(MLX_NODE_CUDA_ENABLED)
  return mlx_node::nemochonk_cuda::gdp_decode_lanes(
      qkv_gate, decay_beta, conv_w, a_log, dt_bias, o_norm_w, conv_states_in,
      rec_states_in, b, num_householder, decay_lower_bound, norm_eps, out_y,
      out_conv_states, out_rec_states);
#else
  (void)qkv_gate; (void)decay_beta; (void)conv_w; (void)a_log; (void)dt_bias;
  (void)o_norm_w; (void)conv_states_in; (void)rec_states_in; (void)b;
  (void)num_householder; (void)decay_lower_bound; (void)norm_eps;
  return false;
#endif
}

extern "C" bool mlx_nemochonk_gdp_prefill(
    mlx_array* qkv_gate,
    mlx_array* decay_beta,
    mlx_array* conv_w,
    mlx_array* a_log,
    mlx_array* dt_bias,
    mlx_array* o_norm_w,
    mlx_array* conv_state_in,
    mlx_array* rec_state_in,
    uint32_t num_householder,
    float decay_lower_bound,
    float norm_eps,
    mlx_array** out_y,
    mlx_array** out_conv_state,
    mlx_array** out_rec_state) {
  if (!out_y || !out_conv_state || !out_rec_state) return false;
  *out_y = nullptr;
  *out_conv_state = nullptr;
  *out_rec_state = nullptr;
#ifdef MLX_NODE_METAL_ENABLED
  try {
    if (!metal_gpu_active() || !qkv_gate || !decay_beta || !conv_w || !a_log ||
        !dt_bias || !o_norm_w || num_householder < 1u || num_householder > 8u ||
        !std::isfinite(decay_lower_bound) || !std::isfinite(norm_eps) || norm_eps < 0.0f) {
      return false;
    }
    auto qkv_a = *reinterpret_cast<array*>(qkv_gate);
    auto db_a = *reinterpret_cast<array*>(decay_beta);
    const auto& cw_a = *reinterpret_cast<array*>(conv_w);
    const auto& alog_a = *reinterpret_cast<array*>(a_log);
    const auto& dt_a = *reinterpret_cast<array*>(dt_bias);
    const auto& nw_a = *reinterpret_cast<array*>(o_norm_w);

    if (qkv_a.dtype() != mlx::core::bfloat16 || !is_bf16_or_f32(db_a.dtype()) ||
        !is_bf16_or_f32(cw_a.dtype()) || alog_a.dtype() != mlx::core::float32 ||
        dt_a.dtype() != mlx::core::float32 || !is_bf16_or_f32(nw_a.dtype())) {
      return false;
    }

    const bool was_2d = (qkv_a.ndim() == 2);
    if (was_2d) {
      qkv_a = mlx::core::reshape(qkv_a, {1, qkv_a.shape(0), qkv_a.shape(1)});
    } else if (qkv_a.ndim() != 3) {
      return false;
    }
    if (db_a.ndim() == 2) {
      db_a = mlx::core::reshape(db_a, {1, db_a.shape(0), db_a.shape(1)});
    } else if (db_a.ndim() != 3) {
      return false;
    }

    const int B = qkv_a.shape(0);
    const int T = qkv_a.shape(1);
    const int H = static_cast<int>(alog_a.size());
    const int n_H = static_cast<int>(num_householder);
    const int C_conv = H * (128 + n_H * 128 + n_H * 64);
    const int C_all = C_conv + H * 64;

    if (B < 1 || T < 1 || H < 1 || qkv_a.shape(2) != C_all ||
        db_a.shape(0) != B || db_a.shape(1) != T || db_a.shape(2) != H * (1 + n_H) ||
        cw_a.size() != static_cast<size_t>(C_conv) * 4u ||
        dt_a.size() != static_cast<size_t>(H)) {
      return false;
    }
    const bool norm_shared = (nw_a.size() == 64u);
    if (!norm_shared && nw_a.size() != static_cast<size_t>(H) * 64u) {
      return false;
    }

    std::vector<array> in{qkv_a, db_a, cw_a, alog_a, dt_a, nw_a};
    const bool has_conv_in = (conv_state_in != nullptr);
    if (has_conv_in) {
      auto cin = *reinterpret_cast<array*>(conv_state_in);
      if (cin.dtype() != mlx::core::bfloat16) return false;
      if (cin.ndim() == 2 && B == 1 && cin.shape(0) == 3 && cin.shape(1) == C_conv) {
        cin = mlx::core::reshape(cin, {1, 3, C_conv});
      } else if (cin.ndim() != 3 || cin.shape(0) != B || cin.shape(1) != 3 ||
                 cin.shape(2) != C_conv) {
        return false;
      }
      in.push_back(std::move(cin));
    }
    const bool has_rec_in = (rec_state_in != nullptr);
    if (has_rec_in) {
      auto rin = *reinterpret_cast<array*>(rec_state_in);
      if (rin.dtype() != mlx::core::float32) return false;
      if (rin.ndim() == 3 && B == 1 && rin.shape(0) == H && rin.shape(1) == 64 &&
          rin.shape(2) == 128) {
        rin = mlx::core::reshape(rin, {1, H, 64, 128});
      } else if (rin.ndim() != 4 || rin.shape(0) != B || rin.shape(1) != H ||
                 rin.shape(2) != 64 || rin.shape(3) != 128) {
        return false;
      }
      in.push_back(std::move(rin));
    }

    auto stream = mlx::core::default_stream(mlx::core::Device::gpu);
    auto& dev = mlx::core::metal::device(stream.device);
    if (!get_nc_pipe(dev, NcKernel::GdpPrefillConvPrep).pipe ||
        !get_nc_pipe(dev, NcKernel::GdpPrefillScan).pipe ||
        !get_nc_pipe(dev, NcKernel::GdpPrefillGateNorm).pipe) {
      return false;
    }

    auto prim = std::make_shared<NemochonkGdpPrefill>(
        stream, static_cast<uint32_t>(H), num_householder,
        decay_lower_bound, norm_eps, has_conv_in, has_rec_in, norm_shared);
    auto res = array::make_arrays(
        {Shape{B, T, H * 64}, Shape{B, 3, C_conv}, Shape{B, H, 64, 128}},
        {mlx::core::bfloat16, mlx::core::bfloat16, mlx::core::float32},
        prim, std::move(in));

    array y_arr = was_2d ? mlx::core::reshape(res[0], {T, H * 64}) : res[0];
    array c_arr = was_2d ? mlx::core::reshape(res[1], {3, C_conv}) : res[1];
    array r_arr = was_2d ? mlx::core::reshape(res[2], {H, 64, 128}) : res[2];
    auto oy = std::make_unique<array>(std::move(y_arr));
    auto oc = std::make_unique<array>(std::move(c_arr));
    auto or_s = std::make_unique<array>(std::move(r_arr));
    *out_y = reinterpret_cast<mlx_array*>(oy.release());
    *out_conv_state = reinterpret_cast<mlx_array*>(oc.release());
    *out_rec_state = reinterpret_cast<mlx_array*>(or_s.release());
    return true;
  } catch (const std::exception& e) {
    std::cerr << "mlx_nemochonk_gdp_prefill: " << e.what() << std::endl;
    return false;
  } catch (...) {
    return false;
  }
#elif defined(MLX_NODE_CUDA_ENABLED)
  return mlx_node::nemochonk_cuda::gdp_prefill(
      qkv_gate, decay_beta, conv_w, a_log, dt_bias, o_norm_w, conv_state_in,
      rec_state_in, num_householder, decay_lower_bound, norm_eps, out_y,
      out_conv_state, out_rec_state);
#else
  (void)qkv_gate; (void)decay_beta; (void)conv_w; (void)a_log; (void)dt_bias;
  (void)o_norm_w; (void)conv_state_in; (void)rec_state_in;
  (void)num_householder; (void)decay_lower_bound; (void)norm_eps;
  return false;
#endif
}

extern "C" bool mlx_nemochonk_dsa_kv_index_store(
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
#ifdef MLX_NODE_METAL_ENABLED
  try {
    if (!metal_gpu_active() || !k || !v || !k_idx || !slot_mapping ||
        !key_cache || !value_cache || !index_cache) {
      return false;
    }
    if (kv_fmt > 1u || index_scales != nullptr) {
      return false;
    }
    const bool is_int8 = (kv_fmt == 1u);
    if (is_int8 && (!k_scales || !v_scales || !out_k_scales || !out_v_scales)) {
      return false;
    }
    auto k_a = *reinterpret_cast<array*>(k);
    auto v_a = *reinterpret_cast<array*>(v);
    auto ki_a = *reinterpret_cast<array*>(k_idx);
    const auto& sm_a = *reinterpret_cast<array*>(slot_mapping);
    const auto& kc_a = *reinterpret_cast<array*>(key_cache);
    const auto& vc_a = *reinterpret_cast<array*>(value_cache);
    const auto& ic_a = *reinterpret_cast<array*>(index_cache);

    if (k_a.dtype() != mlx::core::bfloat16 || v_a.dtype() != mlx::core::bfloat16 ||
        ki_a.dtype() != mlx::core::bfloat16 || sm_a.dtype() != mlx::core::int32 ||
        ic_a.dtype() != mlx::core::bfloat16) {
      return false;
    }
    const Dtype expected_kv_dt = is_int8 ? mlx::core::int8 : mlx::core::bfloat16;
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
    if (!valid_src_shape(k_a, 256) || !valid_src_shape(v_a, 256) || !valid_src_shape(ki_a, 128)) {
      return false;
    }
    k_a = (k_a.ndim() == 2) ? k_a : mlx::core::reshape(k_a, {T, 256});
    v_a = (v_a.ndim() == 2) ? v_a : mlx::core::reshape(v_a, {T, 256});
    ki_a = (ki_a.ndim() == 2) ? ki_a : mlx::core::reshape(ki_a, {T, 128});

    if (kc_a.ndim() != 4 || vc_a.shape() != kc_a.shape() ||
        kc_a.shape(0) < 1 || kc_a.shape(1) != 1 || kc_a.shape(2) < 1 || kc_a.shape(3) != 256 ||
        ic_a.ndim() != 3 || ic_a.shape(0) != kc_a.shape(0) ||
        ic_a.shape(1) != kc_a.shape(2) || ic_a.shape(2) != 128) {
      return false;
    }
    // Validate ALL destination planes upfront BEFORE constructing or dispatching
    // the primitive so a mixed-layout cache never partially updates shared planes.
    if (!dsa_plane_can_update_in_place_eager(kc_a) ||
        !dsa_plane_can_update_in_place_eager(vc_a) ||
        !dsa_plane_can_update_in_place_eager(ic_a)) {
      return false;
    }

    std::vector<array> in{k_a, v_a, ki_a, sm_a, kc_a, vc_a, ic_a};
    std::vector<Shape> out_shapes{kc_a.shape(), vc_a.shape(), ic_a.shape()};
    std::vector<Dtype> out_dtypes{kc_a.dtype(), vc_a.dtype(), ic_a.dtype()};

    if (is_int8) {
      const auto& ks_a = *reinterpret_cast<array*>(k_scales);
      const auto& vs_a = *reinterpret_cast<array*>(v_scales);
      if (ks_a.dtype() != mlx::core::float32 || vs_a.dtype() != mlx::core::float32 ||
          ks_a.ndim() != 3 || ks_a.shape() != vs_a.shape() ||
          ks_a.shape(0) != kc_a.shape(0) || ks_a.shape(1) != 1 ||
          ks_a.shape(2) != kc_a.shape(2) ||
          !dsa_plane_can_update_in_place_eager(ks_a) ||
          !dsa_plane_can_update_in_place_eager(vs_a)) {
        return false;
      }
      in.push_back(ks_a);
      in.push_back(vs_a);
      out_shapes.push_back(ks_a.shape());
      out_shapes.push_back(vs_a.shape());
      out_dtypes.push_back(mlx::core::float32);
      out_dtypes.push_back(mlx::core::float32);
    }

    auto stream = mlx::core::default_stream(mlx::core::Device::gpu);
    auto& dev = mlx::core::metal::device(stream.device);
    if (!get_nc_pipe(dev, NcKernel::DsaKvIndexStore).pipe) {
      return false;
    }

    auto prim = std::make_shared<NemochonkDsaKvIndexStore>(stream, is_int8, fp8_round_idx);
    auto res = array::make_arrays(std::move(out_shapes), std::move(out_dtypes), prim, std::move(in));
    auto okc = std::make_unique<array>(std::move(res[0]));
    auto ovc = std::make_unique<array>(std::move(res[1]));
    auto oic = std::make_unique<array>(std::move(res[2]));
    std::unique_ptr<array> oks;
    std::unique_ptr<array> ovs;
    if (is_int8) {
      oks = std::make_unique<array>(std::move(res[3]));
      ovs = std::make_unique<array>(std::move(res[4]));
    }
    *out_key_cache = reinterpret_cast<mlx_array*>(okc.release());
    *out_value_cache = reinterpret_cast<mlx_array*>(ovc.release());
    *out_index_cache = reinterpret_cast<mlx_array*>(oic.release());
    if (is_int8) {
      *out_k_scales = reinterpret_cast<mlx_array*>(oks.release());
      *out_v_scales = reinterpret_cast<mlx_array*>(ovs.release());
    }
    return true;
  } catch (const std::exception& e) {
    std::cerr << "mlx_nemochonk_dsa_kv_index_store: " << e.what() << std::endl;
    return false;
  } catch (...) {
    return false;
  }
#elif defined(MLX_NODE_CUDA_ENABLED)
  return mlx_node::nemochonk_cuda::dsa_kv_index_store(
      k, v, k_idx, slot_mapping, key_cache, value_cache, k_scales, v_scales,
      index_cache, index_scales, kv_fmt, fp8_round_idx, out_key_cache,
      out_value_cache, out_k_scales, out_v_scales, out_index_cache,
      out_index_scales);
#else
  (void)k; (void)v; (void)k_idx; (void)slot_mapping;
  (void)key_cache; (void)value_cache; (void)k_scales; (void)v_scales;
  (void)index_cache; (void)index_scales; (void)kv_fmt; (void)fp8_round_idx;
  return false;
#endif
}

extern "C" mlx_array* mlx_nemochonk_dsa_indexer_topk_overlay(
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
#ifdef MLX_NODE_METAL_ENABLED
  try {
    if (!metal_gpu_active() || !q_idx || !weights || !index_cache || !block_tables ||
        !q_seq_ids || !q_positions || topk < 1u || !std::isfinite(scale)) {
      return nullptr;
    }
    if (index_scales != nullptr || overlay_index_scales != nullptr) {
      return nullptr;
    }
    const auto& qi_a = *reinterpret_cast<array*>(q_idx);
    const auto& w_a = *reinterpret_cast<array*>(weights);
    const auto& ic_a = *reinterpret_cast<array*>(index_cache);
    const auto& bt_a = *reinterpret_cast<array*>(block_tables);
    const auto& sid_a = *reinterpret_cast<array*>(q_seq_ids);
    const auto& pos_a = *reinterpret_cast<array*>(q_positions);

    if (qi_a.ndim() != 3 || qi_a.dtype() != mlx::core::bfloat16 ||
        qi_a.shape(0) < 1 || qi_a.shape(1) < 1 || qi_a.shape(2) != 128 ||
        w_a.ndim() != 2 || !is_bf16_or_f32(w_a.dtype()) ||
        w_a.shape(0) != qi_a.shape(0) || w_a.shape(1) != qi_a.shape(1) ||
        ic_a.ndim() != 3 || ic_a.dtype() != mlx::core::bfloat16 ||
        ic_a.shape(0) < 1 || ic_a.shape(1) < 1 || ic_a.shape(2) != 128 ||
        bt_a.ndim() != 2 || bt_a.dtype() != mlx::core::int32 ||
        bt_a.shape(0) < 1 || bt_a.shape(1) < 1 ||
        sid_a.ndim() != 1 || sid_a.dtype() != mlx::core::int32 ||
        sid_a.shape(0) != qi_a.shape(0) ||
        pos_a.ndim() != 1 || pos_a.dtype() != mlx::core::int32 ||
        pos_a.shape(0) != qi_a.shape(0)) {
      return nullptr;
    }

    const bool has_overlay = (overlay_index_keys != nullptr);
    std::vector<array> prim_inputs{qi_a, w_a, ic_a, bt_a, sid_a, pos_a};
    if (has_overlay) {
      const auto& ov_a = *reinterpret_cast<array*>(overlay_index_keys);
      if (ic_a.shape(0) != 1 || bt_a.shape(0) != 1 || bt_a.shape(1) != 1 ||
          ov_a.ndim() != 2 || ov_a.dtype() != mlx::core::bfloat16 ||
          ov_a.shape(0) < 1 || ov_a.shape(1) != 128) {
        return nullptr;
      }
      prim_inputs.push_back(ov_a);
    }

    auto stream = mlx::core::default_stream(mlx::core::Device::gpu);
    auto& dev = mlx::core::metal::device(stream.device);
    if (!get_nc_pipe(dev, NcKernel::DsaIndexerScore).pipe ||
        !get_nc_pipe(dev, NcKernel::DsaIndexerSelectRadix11).pipe) {
      return nullptr;
    }

    auto prim = std::make_shared<NemochonkDsaIndexerTopk>(
        stream, topk, scale, fp8_round_q, max_seq_len_hint, has_overlay);
    auto res = array::make_arrays(
        {Shape{qi_a.shape(0), static_cast<int>(topk)}},
        {mlx::core::int32},
        prim,
        std::move(prim_inputs));
    return reinterpret_cast<mlx_array*>(new array(std::move(res[0])));
  } catch (const std::exception& e) {
    std::cerr << "mlx_nemochonk_dsa_indexer_topk_overlay: " << e.what() << std::endl;
    return nullptr;
  } catch (...) {
    return nullptr;
  }
#elif defined(MLX_NODE_CUDA_ENABLED)
  return mlx_node::nemochonk_cuda::dsa_indexer_topk_overlay(
      q_idx, weights, index_cache, index_scales, overlay_index_keys,
      overlay_index_scales, block_tables, q_seq_ids, q_positions, topk, scale,
      fp8_round_q, max_seq_len_hint);
#else
  (void)q_idx; (void)weights; (void)index_cache; (void)index_scales;
  (void)overlay_index_keys; (void)overlay_index_scales;
  (void)block_tables; (void)q_seq_ids; (void)q_positions; (void)topk;
  (void)scale; (void)fp8_round_q; (void)max_seq_len_hint;
  return nullptr;
#endif
}

extern "C" mlx_array* mlx_nemochonk_dsa_indexer_topk(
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
#ifdef MLX_NODE_CUDA_ENABLED
  return mlx_node::nemochonk_cuda::dsa_indexer_topk(
      q_idx, weights, index_cache, index_scales, block_tables, q_seq_ids,
      q_positions, topk, scale, fp8_round_q, max_seq_len_hint);
#else
  return mlx_nemochonk_dsa_indexer_topk_overlay(
      q_idx, weights, index_cache, index_scales, nullptr, nullptr,
      block_tables, q_seq_ids, q_positions, topk, scale, fp8_round_q,
      max_seq_len_hint);
#endif
}

extern "C" mlx_array* mlx_nemochonk_dsa_paged_mqa(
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
#ifdef MLX_NODE_METAL_ENABLED
  try {
    if (!metal_gpu_active() || !q || !key_cache || !value_cache || !block_tables ||
        !q_seq_ids || !q_positions || !std::isfinite(sm_scale)) {
      return nullptr;
    }
    if (kv_fmt > 1u) {
      return nullptr;
    }
    const bool is_int8 = (kv_fmt == 1u);
    if (is_int8 && (!k_scales || !v_scales)) return nullptr;
    if (use_sparse && !topk_indices) return nullptr;

    const auto& q_a = *reinterpret_cast<array*>(q);
    const auto& kc_a = *reinterpret_cast<array*>(key_cache);
    const auto& vc_a = *reinterpret_cast<array*>(value_cache);
    const auto& bt_a = *reinterpret_cast<array*>(block_tables);
    const auto& sid_a = *reinterpret_cast<array*>(q_seq_ids);
    const auto& pos_a = *reinterpret_cast<array*>(q_positions);

    const Dtype kv_dt = is_int8 ? mlx::core::int8 : mlx::core::bfloat16;
    if (q_a.ndim() != 3 || q_a.dtype() != mlx::core::bfloat16 ||
        q_a.shape(0) < 1 || q_a.shape(1) < 1 || q_a.shape(2) != 256 ||
        kc_a.ndim() != 4 || kc_a.dtype() != kv_dt || vc_a.dtype() != kv_dt ||
        kc_a.shape() != vc_a.shape() ||
        kc_a.shape(0) < 1 || kc_a.shape(1) != 1 || kc_a.shape(2) < 1 || kc_a.shape(3) != 256 ||
        bt_a.ndim() != 2 || bt_a.dtype() != mlx::core::int32 ||
        bt_a.shape(0) < 1 || bt_a.shape(1) < 1 ||
        sid_a.ndim() != 1 || sid_a.dtype() != mlx::core::int32 ||
        sid_a.shape(0) != q_a.shape(0) ||
        pos_a.ndim() != 1 || pos_a.dtype() != mlx::core::int32 ||
        pos_a.shape(0) != q_a.shape(0)) {
      return nullptr;
    }

    std::vector<array> in{q_a, kc_a, vc_a, bt_a, sid_a, pos_a};
    if (is_int8) {
      const auto& ks_a = *reinterpret_cast<array*>(k_scales);
      const auto& vs_a = *reinterpret_cast<array*>(v_scales);
      if (ks_a.dtype() != mlx::core::float32 || vs_a.dtype() != mlx::core::float32 ||
          ks_a.shape() != vs_a.shape() ||
          ks_a.size() != static_cast<size_t>(kc_a.shape(0)) * static_cast<size_t>(kc_a.shape(2))) {
        return nullptr;
      }
      in.push_back(ks_a);
      in.push_back(vs_a);
    }
    if (use_sparse) {
      const auto& tk_a = *reinterpret_cast<array*>(topk_indices);
      if (tk_a.ndim() != 2 || tk_a.dtype() != mlx::core::int32 ||
          tk_a.shape(0) != q_a.shape(0) || tk_a.shape(1) < 1) {
        return nullptr;
      }
      in.push_back(tk_a);
    }

    auto stream = mlx::core::default_stream(mlx::core::Device::gpu);
    auto& dev = mlx::core::metal::device(stream.device);
    if (!get_nc_pipe(dev, is_int8 ? NcKernel::DsaPagedMqaSplitkI8 : NcKernel::DsaPagedMqaSplitkBf16)
             .pipe ||
        !get_nc_pipe(dev, NcKernel::DsaPagedMqaReduce).pipe) {
      return nullptr;
    }

    auto prim = std::make_shared<NemochonkDsaPagedMqa>(
        stream, sm_scale, is_int8, use_sparse, max_seq_len_hint);
    auto res = array::make_arrays({q_a.shape()}, {mlx::core::bfloat16}, prim, std::move(in));
    return reinterpret_cast<mlx_array*>(new array(std::move(res[0])));
  } catch (const std::exception& e) {
    std::cerr << "mlx_nemochonk_dsa_paged_mqa: " << e.what() << std::endl;
    return nullptr;
  } catch (...) {
    return nullptr;
  }
#elif defined(MLX_NODE_CUDA_ENABLED)
  return mlx_node::nemochonk_cuda::dsa_paged_mqa(
      q, key_cache, value_cache, k_scales, v_scales, block_tables, q_seq_ids,
      q_positions, topk_indices, sm_scale, kv_fmt, use_sparse,
      max_seq_len_hint);
#else
  (void)q; (void)key_cache; (void)value_cache; (void)k_scales; (void)v_scales;
  (void)block_tables; (void)q_seq_ids; (void)q_positions; (void)topk_indices;
  (void)sm_scale; (void)kv_fmt; (void)use_sparse; (void)max_seq_len_hint;
  return nullptr;
#endif
}

extern "C" mlx_array* mlx_nemochonk_clamped_relu2(
    mlx_array* x,
    float scale,
    bool round_tanh_bf16) {
#ifdef MLX_NODE_METAL_ENABLED
  try {
    if (!metal_gpu_active() || !x || !std::isfinite(scale) || scale <= 0.0f) {
      return nullptr;
    }
    const auto& x_a = *reinterpret_cast<array*>(x);
    if (!is_bf16_or_f32(x_a.dtype()) || x_a.size() > static_cast<size_t>(UINT32_MAX)) {
      return nullptr;
    }
    auto stream = mlx::core::default_stream(mlx::core::Device::gpu);
    auto& dev = mlx::core::metal::device(stream.device);
    if (!get_nc_pipe(dev, NcKernel::ClampedRelu2).pipe) {
      return nullptr;
    }
    auto prim = std::make_shared<NemochonkClampedRelu2>(stream, scale, round_tanh_bf16);
    auto res = array::make_arrays({x_a.shape()}, {mlx::core::bfloat16}, prim, {x_a});
    return reinterpret_cast<mlx_array*>(new array(std::move(res[0])));
  } catch (const std::exception& e) {
    std::cerr << "mlx_nemochonk_clamped_relu2: " << e.what() << std::endl;
    return nullptr;
  } catch (...) {
    return nullptr;
  }
#elif defined(MLX_NODE_CUDA_ENABLED)
  return mlx_node::nemochonk_cuda::clamped_relu2(x, scale, round_tanh_bf16);
#else
  (void)x; (void)scale; (void)round_tanh_bf16;
  return nullptr;
#endif
}

extern "C" bool mlx_nemochonk_moe_router(
    mlx_array* logits,
    mlx_array* bias,
    uint32_t top_k,
    float routed_scale,
    bool bias_in_logit_space,
    mlx_array** out_indices,
    mlx_array** out_weights) {
  if (!out_indices || !out_weights) return false;
  *out_indices = nullptr;
  *out_weights = nullptr;
#ifdef MLX_NODE_METAL_ENABLED
  try {
    if (!metal_gpu_active() || !logits || top_k < 1u || top_k > 32u ||
        !std::isfinite(routed_scale)) {
      return false;
    }
    const auto& l_a = *reinterpret_cast<array*>(logits);
    if (l_a.ndim() != 2 || !is_bf16_or_f32(l_a.dtype()) ||
        l_a.shape(0) < 1 || l_a.shape(1) < static_cast<int>(top_k) ||
        l_a.shape(1) > 2048) {
      return false;
    }
    std::vector<array> in{l_a};
    const bool has_bias = (bias != nullptr);
    if (has_bias) {
      const auto& b_a = *reinterpret_cast<array*>(bias);
      if (!is_bf16_or_f32(b_a.dtype()) || b_a.size() != static_cast<size_t>(l_a.shape(1))) {
        return false;
      }
      in.push_back(b_a);
    }
    auto stream = mlx::core::default_stream(mlx::core::Device::gpu);
    auto& dev = mlx::core::metal::device(stream.device);
    if (!get_nc_pipe(dev, NcKernel::MoeRouter).pipe) {
      return false;
    }
    auto prim = std::make_shared<NemochonkMoeRouter>(
        stream, top_k, routed_scale, bias_in_logit_space, has_bias);
    Shape out_s{l_a.shape(0), static_cast<int>(top_k)};
    auto res = array::make_arrays(
        {out_s, out_s}, {mlx::core::uint32, mlx::core::float32}, prim, std::move(in));
    auto oi = std::make_unique<array>(std::move(res[0]));
    auto ow = std::make_unique<array>(std::move(res[1]));
    *out_indices = reinterpret_cast<mlx_array*>(oi.release());
    *out_weights = reinterpret_cast<mlx_array*>(ow.release());
    return true;
  } catch (const std::exception& e) {
    std::cerr << "mlx_nemochonk_moe_router: " << e.what() << std::endl;
    return false;
  } catch (...) {
    return false;
  }
#elif defined(MLX_NODE_CUDA_ENABLED)
  return mlx_node::nemochonk_cuda::moe_router(
      logits, bias, top_k, routed_scale, bias_in_logit_space, out_indices,
      out_weights);
#else
  (void)logits; (void)bias; (void)top_k; (void)routed_scale; (void)bias_in_logit_space;
  return false;
#endif
}

extern "C" mlx_array* mlx_nemochonk_mxfp4_moe_decode(
    mlx_array* z_in,
    mlx_array* w1_q,
    mlx_array* w1_s,
    mlx_array* w2_q,
    mlx_array* w2_s,
    mlx_array* indices,
    mlx_array* weights,
    mlx_array* norm_w,
    float clamp_scale,
    float norm_eps,
    bool round_tanh_bf16) {
#ifdef MLX_NODE_METAL_ENABLED
  try {
    if (!metal_gpu_active() || !z_in || !w1_q || !w1_s || !w2_q || !w2_s ||
        !indices || !weights || !norm_w ||
        !std::isfinite(clamp_scale) || clamp_scale <= 0.0f ||
        !std::isfinite(norm_eps) || norm_eps < 0.0f) {
      return nullptr;
    }
    const auto& z_a = *reinterpret_cast<array*>(z_in);
    const auto& w1q_a = *reinterpret_cast<array*>(w1_q);
    const auto& w1s_a = *reinterpret_cast<array*>(w1_s);
    const auto& w2q_a = *reinterpret_cast<array*>(w2_q);
    const auto& w2s_a = *reinterpret_cast<array*>(w2_s);
    auto idx_a = *reinterpret_cast<array*>(indices);
    const auto& wt_a = *reinterpret_cast<array*>(weights);
    const auto& nw_a = *reinterpret_cast<array*>(norm_w);

    if (z_a.ndim() != 2 || z_a.dtype() != mlx::core::bfloat16 ||
        z_a.shape(0) < 1 || z_a.shape(1) < 32 || (z_a.shape(1) % 32) != 0 ||
        w1q_a.ndim() != 3 || w1q_a.dtype() != mlx::core::uint32 ||
        w1s_a.ndim() != 3 || w1s_a.dtype() != mlx::core::uint8 ||
        w2q_a.ndim() != 3 || w2q_a.dtype() != mlx::core::uint32 ||
        w2s_a.ndim() != 3 || w2s_a.dtype() != mlx::core::uint8 ||
        idx_a.ndim() != 2 ||
        (idx_a.dtype() != mlx::core::uint32 && idx_a.dtype() != mlx::core::int32) ||
        wt_a.ndim() != 2 || !is_bf16_or_f32(wt_a.dtype()) ||
        !is_bf16_or_f32(nw_a.dtype())) {
      return nullptr;
    }

    const int T = z_a.shape(0);
    const int D_lat = z_a.shape(1);
    const int E = w1q_a.shape(0);
    const int I_exp = w1q_a.shape(1);
    const int top_k = idx_a.shape(1);

    if (E < 1 || I_exp < 32 || (I_exp % 32) != 0 || top_k < 1 ||
        w1q_a.shape(2) != D_lat / 8 ||
        w1s_a.shape(0) != E || w1s_a.shape(1) != I_exp || w1s_a.shape(2) != D_lat / 32 ||
        w2q_a.shape(0) != E || w2q_a.shape(1) != D_lat || w2q_a.shape(2) != I_exp / 8 ||
        w2s_a.shape(0) != E || w2s_a.shape(1) != D_lat || w2s_a.shape(2) != I_exp / 32 ||
        idx_a.shape(0) != T || wt_a.shape(0) != T || wt_a.shape(1) != top_k ||
        nw_a.size() != static_cast<size_t>(D_lat)) {
      return nullptr;
    }
    if (idx_a.dtype() == mlx::core::int32) {
      idx_a = mlx::core::astype(idx_a, mlx::core::uint32);
    }

    auto stream = mlx::core::default_stream(mlx::core::Device::gpu);
    auto& dev = mlx::core::metal::device(stream.device);
    if (!get_nc_pipe(dev, NcKernel::Mxfp4MoeW1ActR4).pipe ||
        !get_nc_pipe(dev, NcKernel::Mxfp4MoeW2Combine).pipe ||
        !get_nc_pipe(dev, NcKernel::Mxfp4MoeNorm).pipe) {
      return nullptr;
    }

    auto prim = std::make_shared<NemochonkMxfp4MoeDecode>(
        stream, clamp_scale, norm_eps, round_tanh_bf16);
    auto res = array::make_arrays(
        {z_a.shape()}, {mlx::core::bfloat16}, prim,
        {z_a, w1q_a, w1s_a, w2q_a, w2s_a, idx_a, wt_a, nw_a});
    return reinterpret_cast<mlx_array*>(new array(std::move(res[0])));
  } catch (const std::exception& e) {
    std::cerr << "mlx_nemochonk_mxfp4_moe_decode: " << e.what() << std::endl;
    return nullptr;
  } catch (...) {
    return nullptr;
  }
#elif defined(MLX_NODE_CUDA_ENABLED)
  return mlx_node::nemochonk_cuda::mxfp4_moe_decode(
      z_in, w1_q, w1_s, w2_q, w2_s, indices, weights, norm_w, clamp_scale,
      norm_eps, round_tanh_bf16);
#else
  (void)z_in; (void)w1_q; (void)w1_s; (void)w2_q; (void)w2_s;
  (void)indices; (void)weights; (void)norm_w;
  (void)clamp_scale; (void)norm_eps; (void)round_tanh_bf16;
  return nullptr;
#endif
}

extern "C" bool mlx_nemochonk_mxfp8_pack_with_scale(
    mlx_array* w,
    mlx_array* qscale_weight,
    mlx_array** out_packed,
    mlx_array** out_scales) {
  if (!out_packed || !out_scales) return false;
  *out_packed = nullptr;
  *out_scales = nullptr;
#ifdef MLX_NODE_METAL_ENABLED
  try {
    if (!metal_gpu_active() || !w || !qscale_weight) {
      return false;
    }
    const auto& w_a = *reinterpret_cast<array*>(w);
    const auto& qs_a = *reinterpret_cast<array*>(qscale_weight);
    if (w_a.ndim() < 2 || !is_bf16_or_f32(w_a.dtype()) ||
        qs_a.dtype() != mlx::core::float32 || qs_a.ndim() != w_a.ndim()) {
      return false;
    }
    const int K = w_a.shape(-1);
    if (K < 32 || (K % 32) != 0) {
      return false;
    }
    for (int i = 0; i + 1 < w_a.ndim(); ++i) {
      if (qs_a.shape(i) != w_a.shape(i) || w_a.shape(i) < 1) {
        return false;
      }
    }
    if (qs_a.shape(-1) != K / 32) {
      return false;
    }

    auto stream = mlx::core::default_stream(mlx::core::Device::gpu);
    auto& dev = mlx::core::metal::device(stream.device);
    if (!get_nc_pipe(dev, NcKernel::Mxfp8PackWithScale).pipe) {
      return false;
    }

    Shape wp_shape = w_a.shape();
    wp_shape.back() = K / 4;
    Shape sc_shape = qs_a.shape();
    auto prim = std::make_shared<NemochonkMxfp8PackWithScale>(stream);
    auto res = array::make_arrays(
        {std::move(wp_shape), std::move(sc_shape)},
        {mlx::core::uint32, mlx::core::uint8},
        prim, {w_a, qs_a});
    auto op = std::make_unique<array>(std::move(res[0]));
    auto os = std::make_unique<array>(std::move(res[1]));
    *out_packed = reinterpret_cast<mlx_array*>(op.release());
    *out_scales = reinterpret_cast<mlx_array*>(os.release());
    return true;
  } catch (const std::exception& e) {
    std::cerr << "mlx_nemochonk_mxfp8_pack_with_scale: " << e.what() << std::endl;
    return false;
  } catch (...) {
    return false;
  }
#elif defined(MLX_NODE_CUDA_ENABLED)
  return mlx_node::nemochonk_cuda::mxfp8_pack_with_scale(
      w, qscale_weight, out_packed, out_scales);
#else
  (void)w; (void)qscale_weight;
  return false;
#endif
}

extern "C" mlx_array* mlx_nemochonk_lm_head_f32(mlx_array* x, mlx_array* w) {
#ifdef MLX_NODE_METAL_ENABLED
  try {
    if (!metal_gpu_active() || !x || !w) {
      return nullptr;
    }
    const auto& x_a = *reinterpret_cast<array*>(x);
    const auto& w_a = *reinterpret_cast<array*>(w);
    if (x_a.ndim() < 2 || x_a.dtype() != mlx::core::bfloat16 ||
        w_a.ndim() != 2 || w_a.dtype() != mlx::core::bfloat16) {
      return nullptr;
    }
    const int K = x_a.shape(-1);
    const int V = w_a.shape(0);
    if (K < 32 || (K % 32) != 0 || w_a.shape(1) != K || V < 1 || x_a.size() == 0) {
      return nullptr;
    }

    auto stream = mlx::core::default_stream(mlx::core::Device::gpu);
    auto& dev = mlx::core::metal::device(stream.device);
    if (!get_nc_pipe(dev, NcKernel::LmHeadF32M1).pipe ||
        !get_nc_pipe(dev, NcKernel::LmHeadF32Simd).pipe) {
      return nullptr;
    }

    Shape out_s = x_a.shape();
    out_s.back() = V;
    auto prim = std::make_shared<NemochonkLmHeadF32>(stream);
    auto res = array::make_arrays({std::move(out_s)}, {mlx::core::float32}, prim, {x_a, w_a});
    return reinterpret_cast<mlx_array*>(new array(std::move(res[0])));
  } catch (const std::exception& e) {
    std::cerr << "mlx_nemochonk_lm_head_f32: " << e.what() << std::endl;
    return nullptr;
  } catch (...) {
    return nullptr;
  }
#elif defined(MLX_NODE_CUDA_ENABLED)
  return mlx_node::nemochonk_cuda::lm_head_f32(x, w);
#else
  (void)x; (void)w;
  return nullptr;
#endif
}

// ============================================================================
// Wave A C FFI Entry Points
// ============================================================================

extern "C" bool mlx_nemochonk_wide_write_read_norm(
    mlx_array* r,
    mlx_array* u_a,
    mlx_array* u_b,
    mlx_array* write_logit,
    mlx_array* retention_logit,
    float max_forget,
    mlx_array* next_read_logit,
    mlx_array* next_norm_w,
    float eps,
    mlx_array** out_r,
    mlx_array** out_x) {
  if (!out_r || !out_x) return false;
  *out_r = nullptr;
  *out_x = nullptr;
#ifdef MLX_NODE_METAL_ENABLED
  try {
    if (!metal_gpu_active() || !r || !u_a || !write_logit || !retention_logit ||
        !next_read_logit || !next_norm_w || !std::isfinite(max_forget) ||
        !std::isfinite(eps) || eps < 0.0f) {
      return false;
    }
    const auto& r_a = *reinterpret_cast<array*>(r);
    const auto& ua = *reinterpret_cast<array*>(u_a);
    const auto& wl = *reinterpret_cast<array*>(write_logit);
    const auto& rl = *reinterpret_cast<array*>(retention_logit);
    const auto& nl = *reinterpret_cast<array*>(next_read_logit);
    const auto& nw = *reinterpret_cast<array*>(next_norm_w);
    if (r_a.ndim() != 3 || r_a.shape(0) < 1 || r_a.shape(1) < 1 || r_a.shape(2) < 1 ||
        !is_bf16_or_f32(r_a.dtype()) || !is_bf16_or_f32(ua.dtype()) ||
        !is_bf16_or_f32(wl.dtype()) || !is_bf16_or_f32(rl.dtype()) ||
        !is_bf16_or_f32(nl.dtype()) || !is_bf16_or_f32(nw.dtype()) ||
        ua.ndim() != 2 || ua.shape(0) != r_a.shape(0) || ua.shape(1) != r_a.shape(2) ||
        wl.size() != static_cast<size_t>(r_a.shape(1)) ||
        rl.size() != static_cast<size_t>(r_a.shape(1)) ||
        nl.size() != static_cast<size_t>(r_a.shape(1)) ||
        nw.size() != static_cast<size_t>(r_a.shape(2))) {
      return false;
    }
    std::vector<array> in{r_a, ua, wl, rl, nl, nw};
    const bool has_u_b = (u_b != nullptr);
    if (has_u_b) {
      const auto& ub = *reinterpret_cast<array*>(u_b);
      if (!is_bf16_or_f32(ub.dtype()) || ub.ndim() != 2 ||
          ub.shape(0) != r_a.shape(0) || ub.shape(1) != r_a.shape(2)) {
        return false;
      }
      in.push_back(ub);
    }
    auto stream = mlx::core::default_stream(mlx::core::Device::gpu);
    auto& dev = mlx::core::metal::device(stream.device);
    if (!get_nc_pipe(dev, NcKernel::WideWriteReadNorm).pipe) {
      return false;
    }
    auto prim = std::make_shared<NemochonkWideWriteReadNorm>(stream, max_forget, eps, has_u_b);
    auto res = array::make_arrays(
        {r_a.shape(), Shape{r_a.shape(0), r_a.shape(2)}},
        {r_a.dtype(), mlx::core::bfloat16},
        prim, std::move(in));
    auto or_a = std::make_unique<array>(std::move(res[0]));
    auto ox_a = std::make_unique<array>(std::move(res[1]));
    *out_r = reinterpret_cast<mlx_array*>(or_a.release());
    *out_x = reinterpret_cast<mlx_array*>(ox_a.release());
    return true;
  } catch (const std::exception& e) {
    std::cerr << "mlx_nemochonk_wide_write_read_norm: " << e.what() << std::endl;
    return false;
  } catch (...) {
    return false;
  }
#elif defined(MLX_NODE_CUDA_ENABLED)
  return mlx_node::nemochonk_cuda::wide_write_read_norm(
      r, u_a, u_b, write_logit, retention_logit, max_forget, next_read_logit,
      next_norm_w, eps, out_r, out_x);
#else
  (void)r; (void)u_a; (void)u_b; (void)write_logit; (void)retention_logit;
  (void)max_forget; (void)next_read_logit; (void)next_norm_w; (void)eps;
  return false;
#endif
}

extern "C" bool mlx_nemochonk_wide_write_dual_read_norm(
    mlx_array* r,
    mlx_array* u_a,
    mlx_array* u_b,
    mlx_array* write_logit,
    mlx_array* retention_logit,
    float max_forget,
    mlx_array* read_logit_a,
    mlx_array* norm_w_a,
    mlx_array* read_logit_b,
    mlx_array* norm_w_b,
    float eps,
    mlx_array** out_r,
    mlx_array** out_a,
    mlx_array** out_b) {
  if (!out_r || !out_a || !out_b) return false;
  *out_r = nullptr;
  *out_a = nullptr;
  *out_b = nullptr;
#ifdef MLX_NODE_METAL_ENABLED
  try {
    if (!metal_gpu_active() || !r || !u_a || !write_logit || !retention_logit ||
        !read_logit_a || !norm_w_a || !read_logit_b || !norm_w_b ||
        !std::isfinite(max_forget) || !std::isfinite(eps) || eps < 0.0f) {
      return false;
    }
    const auto& r_a = *reinterpret_cast<array*>(r);
    const auto& ua = *reinterpret_cast<array*>(u_a);
    const auto& wl = *reinterpret_cast<array*>(write_logit);
    const auto& rl = *reinterpret_cast<array*>(retention_logit);
    const auto& la = *reinterpret_cast<array*>(read_logit_a);
    const auto& wa = *reinterpret_cast<array*>(norm_w_a);
    const auto& lb = *reinterpret_cast<array*>(read_logit_b);
    const auto& wb = *reinterpret_cast<array*>(norm_w_b);
    if (r_a.ndim() != 3 || r_a.shape(0) < 1 || r_a.shape(1) < 1 || r_a.shape(2) < 1 ||
        !is_bf16_or_f32(r_a.dtype()) || !is_bf16_or_f32(ua.dtype()) ||
        !is_bf16_or_f32(wl.dtype()) || !is_bf16_or_f32(rl.dtype()) ||
        !is_bf16_or_f32(la.dtype()) || !is_bf16_or_f32(wa.dtype()) ||
        !is_bf16_or_f32(lb.dtype()) || !is_bf16_or_f32(wb.dtype()) ||
        ua.ndim() != 2 || ua.shape(0) != r_a.shape(0) || ua.shape(1) != r_a.shape(2) ||
        wl.size() != static_cast<size_t>(r_a.shape(1)) ||
        rl.size() != static_cast<size_t>(r_a.shape(1)) ||
        la.size() != static_cast<size_t>(r_a.shape(1)) ||
        lb.size() != static_cast<size_t>(r_a.shape(1)) ||
        wa.size() != static_cast<size_t>(r_a.shape(2)) ||
        wb.size() != static_cast<size_t>(r_a.shape(2))) {
      return false;
    }
    std::vector<array> in{r_a, ua, wl, rl, la, wa, lb, wb};
    const bool has_u_b = (u_b != nullptr);
    if (has_u_b) {
      const auto& ub = *reinterpret_cast<array*>(u_b);
      if (!is_bf16_or_f32(ub.dtype()) || ub.ndim() != 2 ||
          ub.shape(0) != r_a.shape(0) || ub.shape(1) != r_a.shape(2)) {
        return false;
      }
      in.push_back(ub);
    }
    auto stream = mlx::core::default_stream(mlx::core::Device::gpu);
    auto& dev = mlx::core::metal::device(stream.device);
    if (!get_nc_pipe(dev, NcKernel::WideWriteDualReadNorm).pipe) {
      return false;
    }
    auto prim = std::make_shared<NemochonkWideWriteDualReadNorm>(stream, max_forget, eps, has_u_b);
    Shape x_s{r_a.shape(0), r_a.shape(2)};
    auto res = array::make_arrays(
        {r_a.shape(), x_s, x_s},
        {r_a.dtype(), mlx::core::bfloat16, mlx::core::bfloat16},
        prim, std::move(in));
    auto or_a = std::make_unique<array>(std::move(res[0]));
    auto oa = std::make_unique<array>(std::move(res[1]));
    auto ob = std::make_unique<array>(std::move(res[2]));
    *out_r = reinterpret_cast<mlx_array*>(or_a.release());
    *out_a = reinterpret_cast<mlx_array*>(oa.release());
    *out_b = reinterpret_cast<mlx_array*>(ob.release());
    return true;
  } catch (const std::exception& e) {
    std::cerr << "mlx_nemochonk_wide_write_dual_read_norm: " << e.what() << std::endl;
    return false;
  } catch (...) {
    return false;
  }
#elif defined(MLX_NODE_CUDA_ENABLED)
  return mlx_node::nemochonk_cuda::wide_write_dual_read_norm(
      r, u_a, u_b, write_logit, retention_logit, max_forget, read_logit_a,
      norm_w_a, read_logit_b, norm_w_b, eps, out_r, out_a, out_b);
#else
  (void)r; (void)u_a; (void)u_b; (void)write_logit; (void)retention_logit;
  (void)max_forget; (void)read_logit_a; (void)norm_w_a; (void)read_logit_b;
  (void)norm_w_b; (void)eps;
  return false;
#endif
}

extern "C" bool mlx_nemochonk_gdp_verify_deferred(
    mlx_array* qkv_gate,
    mlx_array* decay_beta,
    mlx_array* conv_w,
    mlx_array* a_log,
    mlx_array* dt_bias,
    mlx_array* o_norm_w,
    mlx_array* conv_state_in,
    mlx_array* rec_state_in,
    uint32_t num_householder,
    float decay_lower_bound,
    float norm_eps,
    mlx_array** out_y,
    mlx_array** out_k_hat_tape,
    mlx_array** out_v_tape,
    mlx_array** out_g_beta_tape,
    mlx_array** out_conv_tape) {
  if (!out_y || !out_k_hat_tape || !out_v_tape || !out_g_beta_tape || !out_conv_tape) return false;
  *out_y = nullptr;
  *out_k_hat_tape = nullptr;
  *out_v_tape = nullptr;
  *out_g_beta_tape = nullptr;
  *out_conv_tape = nullptr;
#ifdef MLX_NODE_METAL_ENABLED
  try {
    if (!metal_gpu_active() || !qkv_gate || !decay_beta || !conv_w || !a_log ||
        !dt_bias || !o_norm_w || !conv_state_in || !rec_state_in ||
        num_householder < 1u || num_householder > 8u ||
        !std::isfinite(decay_lower_bound) || !std::isfinite(norm_eps) || norm_eps < 0.0f) {
      return false;
    }
    const auto& qkv_a = *reinterpret_cast<array*>(qkv_gate);
    const auto& db_a = *reinterpret_cast<array*>(decay_beta);
    const auto& cw_a = *reinterpret_cast<array*>(conv_w);
    const auto& alog_a = *reinterpret_cast<array*>(a_log);
    const auto& dt_a = *reinterpret_cast<array*>(dt_bias);
    const auto& nw_a = *reinterpret_cast<array*>(o_norm_w);
    const auto& cin_a = *reinterpret_cast<array*>(conv_state_in);
    const auto& rin_a = *reinterpret_cast<array*>(rec_state_in);

    if (qkv_a.ndim() != 3 || qkv_a.dtype() != mlx::core::bfloat16 ||
        db_a.ndim() != 3 || !is_bf16_or_f32(db_a.dtype()) ||
        !is_bf16_or_f32(cw_a.dtype()) ||
        alog_a.dtype() != mlx::core::float32 ||
        dt_a.dtype() != mlx::core::float32 ||
        !is_bf16_or_f32(nw_a.dtype()) ||
        cin_a.ndim() != 3 || cin_a.dtype() != mlx::core::bfloat16 ||
        rin_a.ndim() != 4 || rin_a.dtype() != mlx::core::float32) {
      return false;
    }

    const int B = qkv_a.shape(0);
    const int K = qkv_a.shape(1);
    const int H = rin_a.shape(1);
    const int n_H = static_cast<int>(num_householder);
    const int C_conv = H * (128 + n_H * 128 + n_H * 64);
    const int C_all = C_conv + H * 64;

    if (B < 1 || K < 1 || H < 1 || qkv_a.shape(2) != C_all ||
        db_a.shape(0) != B || db_a.shape(1) != K || db_a.shape(2) != H * (1 + n_H) ||
        cw_a.size() != static_cast<size_t>(C_conv) * 4u ||
        alog_a.size() != static_cast<size_t>(H) ||
        dt_a.size() != static_cast<size_t>(H) ||
        cin_a.shape(0) != B || cin_a.shape(1) != 3 || cin_a.shape(2) != C_conv ||
        rin_a.shape(0) != B || rin_a.shape(2) != 64 || rin_a.shape(3) != 128) {
      return false;
    }
    const bool norm_shared = (nw_a.size() == 64u);
    if (!norm_shared && nw_a.size() != static_cast<size_t>(H) * 64u) {
      return false;
    }

    auto stream = mlx::core::default_stream(mlx::core::Device::gpu);
    auto& dev = mlx::core::metal::device(stream.device);
    if (!get_nc_pipe(dev, NcKernel::GdpVerifyDeferred).pipe ||
        !get_nc_pipe(dev, NcKernel::GdpPrefillGateNorm).pipe) {
      return false;
    }

    auto prim = std::make_shared<NemochonkGdpVerifyDeferred>(
        stream, static_cast<uint32_t>(H), num_householder,
        decay_lower_bound, norm_eps, norm_shared);
    auto res = array::make_arrays(
        {Shape{B, K, H * 64},
         Shape{B, K, H, n_H, 128},
         Shape{B, K, H, n_H, 64},
         Shape{B, K, H, 1 + n_H},
         Shape{B, K, 3, C_conv}},
        {mlx::core::bfloat16,
         mlx::core::float32,
         mlx::core::float32,
         mlx::core::float32,
         mlx::core::bfloat16},
        prim,
        {qkv_a, db_a, cw_a, alog_a, dt_a, nw_a, cin_a, rin_a});

    auto oy = std::make_unique<array>(std::move(res[0]));
    auto okt = std::make_unique<array>(std::move(res[1]));
    auto ovt = std::make_unique<array>(std::move(res[2]));
    auto ogbt = std::make_unique<array>(std::move(res[3]));
    auto oct = std::make_unique<array>(std::move(res[4]));
    *out_y = reinterpret_cast<mlx_array*>(oy.release());
    *out_k_hat_tape = reinterpret_cast<mlx_array*>(okt.release());
    *out_v_tape = reinterpret_cast<mlx_array*>(ovt.release());
    *out_g_beta_tape = reinterpret_cast<mlx_array*>(ogbt.release());
    *out_conv_tape = reinterpret_cast<mlx_array*>(oct.release());
    return true;
  } catch (const std::exception& e) {
    std::cerr << "mlx_nemochonk_gdp_verify_deferred: " << e.what() << std::endl;
    return false;
  } catch (...) {
    return false;
  }
#elif defined(MLX_NODE_CUDA_ENABLED)
  return mlx_node::nemochonk_cuda::gdp_verify_deferred(
      qkv_gate, decay_beta, conv_w, a_log, dt_bias, o_norm_w, conv_state_in,
      rec_state_in, num_householder, decay_lower_bound, norm_eps, out_y,
      out_k_hat_tape, out_v_tape, out_g_beta_tape, out_conv_tape);
#else
  (void)qkv_gate; (void)decay_beta; (void)conv_w; (void)a_log; (void)dt_bias;
  (void)o_norm_w; (void)conv_state_in; (void)rec_state_in;
  (void)num_householder; (void)decay_lower_bound; (void)norm_eps;
  return false;
#endif
}

extern "C" mlx_array* mlx_nemochonk_gdp_replay_commit(
    mlx_array* rec_state_in,
    mlx_array* k_hat_tape,
    mlx_array* v_tape,
    mlx_array* g_beta_tape,
    mlx_array* keep_steps) {
#ifdef MLX_NODE_METAL_ENABLED
  try {
    if (!metal_gpu_active() || !rec_state_in || !k_hat_tape || !v_tape ||
        !g_beta_tape || !keep_steps) {
      return nullptr;
    }
    const auto& rin = *reinterpret_cast<array*>(rec_state_in);
    const auto& kt = *reinterpret_cast<array*>(k_hat_tape);
    const auto& vt = *reinterpret_cast<array*>(v_tape);
    const auto& gbt = *reinterpret_cast<array*>(g_beta_tape);
    const auto& ks = *reinterpret_cast<array*>(keep_steps);

    if (rin.ndim() != 4 || rin.dtype() != mlx::core::float32 ||
        kt.ndim() != 5 || kt.dtype() != mlx::core::float32 ||
        vt.ndim() != 5 || vt.dtype() != mlx::core::float32 ||
        gbt.ndim() != 4 || gbt.dtype() != mlx::core::float32 ||
        ks.ndim() != 1 || ks.dtype() != mlx::core::int32) {
      return nullptr;
    }
    const int B = rin.shape(0);
    const int H = rin.shape(1);
    const int K = kt.shape(1);
    const int n_H = kt.shape(3);
    if (B < 1 || H < 1 || K < 1 || n_H < 1 || n_H > 8 ||
        rin.shape(2) != 64 || rin.shape(3) != 128 ||
        kt.shape(0) != B || kt.shape(2) != H || kt.shape(4) != 128 ||
        vt.shape(0) != B || vt.shape(1) != K || vt.shape(2) != H ||
        vt.shape(3) != n_H || vt.shape(4) != 64 ||
        gbt.shape(0) != B || gbt.shape(1) != K || gbt.shape(2) != H ||
        gbt.shape(3) != 1 + n_H || ks.shape(0) != B) {
      return nullptr;
    }
    auto stream = mlx::core::default_stream(mlx::core::Device::gpu);
    auto& dev = mlx::core::metal::device(stream.device);
    if (!get_nc_pipe(dev, NcKernel::GdpReplayCommit).pipe) {
      return nullptr;
    }
    auto prim = std::make_shared<NemochonkGdpReplayCommit>(stream, false, 0u, 0u);
    auto res = array::make_arrays(
        {rin.shape()}, {mlx::core::float32}, prim, {rin, kt, vt, gbt, ks});
    return reinterpret_cast<mlx_array*>(new array(std::move(res[0])));
  } catch (const std::exception& e) {
    std::cerr << "mlx_nemochonk_gdp_replay_commit: " << e.what() << std::endl;
    return nullptr;
  } catch (...) {
    return nullptr;
  }
#elif defined(MLX_NODE_CUDA_ENABLED)
  return mlx_node::nemochonk_cuda::gdp_replay_commit(
      rec_state_in, k_hat_tape, v_tape, g_beta_tape, keep_steps);
#else
  (void)rec_state_in; (void)k_hat_tape; (void)v_tape; (void)g_beta_tape; (void)keep_steps;
  return nullptr;
#endif
}

extern "C" mlx_array* mlx_nemochonk_gdp_replay_commit_lane(
    mlx_array* rec_state_in,
    mlx_array* k_hat_tape,
    mlx_array* v_tape,
    mlx_array* g_beta_tape,
    uint32_t lane_idx,
    uint32_t keep_steps) {
#ifdef MLX_NODE_METAL_ENABLED
  try {
    if (!metal_gpu_active() || !rec_state_in || !k_hat_tape || !v_tape || !g_beta_tape) {
      return nullptr;
    }
    const auto& rin = *reinterpret_cast<array*>(rec_state_in);
    const auto& kt = *reinterpret_cast<array*>(k_hat_tape);
    const auto& vt = *reinterpret_cast<array*>(v_tape);
    const auto& gbt = *reinterpret_cast<array*>(g_beta_tape);

    if (rin.ndim() != 4 || rin.dtype() != mlx::core::float32 ||
        kt.ndim() != 5 || kt.dtype() != mlx::core::float32 ||
        vt.ndim() != 5 || vt.dtype() != mlx::core::float32 ||
        gbt.ndim() != 4 || gbt.dtype() != mlx::core::float32) {
      return nullptr;
    }
    const int B = rin.shape(0);
    const int H = rin.shape(1);
    const int K = kt.shape(1);
    const int n_H = kt.shape(3);
    if (B < 1 || H < 1 || K < 1 || n_H < 1 || n_H > 8 ||
        lane_idx >= static_cast<uint32_t>(B) ||
        rin.shape(2) != 64 || rin.shape(3) != 128 ||
        kt.shape(0) != B || kt.shape(2) != H || kt.shape(4) != 128 ||
        vt.shape(0) != B || vt.shape(1) != K || vt.shape(2) != H ||
        vt.shape(3) != n_H || vt.shape(4) != 64 ||
        gbt.shape(0) != B || gbt.shape(1) != K || gbt.shape(2) != H ||
        gbt.shape(3) != 1 + n_H) {
      return nullptr;
    }
    auto stream = mlx::core::default_stream(mlx::core::Device::gpu);
    auto& dev = mlx::core::metal::device(stream.device);
    if (!get_nc_pipe(dev, NcKernel::GdpReplayCommit).pipe) {
      return nullptr;
    }
    auto prim = std::make_shared<NemochonkGdpReplayCommit>(stream, true, lane_idx, keep_steps);
    auto res = array::make_arrays(
        {Shape{H, 64, 128}}, {mlx::core::float32}, prim, {rin, kt, vt, gbt});
    return reinterpret_cast<mlx_array*>(new array(std::move(res[0])));
  } catch (const std::exception& e) {
    std::cerr << "mlx_nemochonk_gdp_replay_commit_lane: " << e.what() << std::endl;
    return nullptr;
  } catch (...) {
    return nullptr;
  }
#elif defined(MLX_NODE_CUDA_ENABLED)
  return mlx_node::nemochonk_cuda::gdp_replay_commit_lane(
      rec_state_in, k_hat_tape, v_tape, g_beta_tape, lane_idx, keep_steps);
#else
  (void)rec_state_in; (void)k_hat_tape; (void)v_tape; (void)g_beta_tape;
  (void)lane_idx; (void)keep_steps;
  return nullptr;
#endif
}

extern "C" mlx_array* mlx_nemochonk_dsa_flat_overlay_mqa(
    mlx_array* q,
    mlx_array* k_base,
    mlx_array* v_base,
    mlx_array* k_ov,
    mlx_array* v_ov,
    mlx_array* topk_indices,
    uint32_t start_pos,
    float sm_scale,
    bool use_sparse) {
#ifdef MLX_NODE_METAL_ENABLED
  try {
    if (!metal_gpu_active() || !q || !k_base || !v_base || !std::isfinite(sm_scale)) {
      return nullptr;
    }
    const bool has_ov = (k_ov != nullptr || v_ov != nullptr);
    if (has_ov && (!k_ov || !v_ov)) return nullptr;
    if (use_sparse && !topk_indices) return nullptr;

    const auto& q_a = *reinterpret_cast<array*>(q);
    const auto& kb_a = *reinterpret_cast<array*>(k_base);
    const auto& vb_a = *reinterpret_cast<array*>(v_base);
    if (q_a.ndim() != 3 || q_a.dtype() != mlx::core::bfloat16 ||
        q_a.shape(0) < 1 || q_a.shape(1) < 1 || q_a.shape(2) != 256 ||
        kb_a.ndim() != 2 || kb_a.dtype() != mlx::core::bfloat16 || kb_a.shape(1) != 256 ||
        vb_a.ndim() != 2 || vb_a.dtype() != mlx::core::bfloat16 ||
        vb_a.shape() != kb_a.shape()) {
      return nullptr;
    }
    std::vector<array> in{q_a, kb_a, vb_a};
    bool effective_ov = false;
    if (has_ov) {
      const auto& ko_a = *reinterpret_cast<array*>(k_ov);
      const auto& vo_a = *reinterpret_cast<array*>(v_ov);
      if (ko_a.ndim() != 2 || ko_a.dtype() != mlx::core::bfloat16 || ko_a.shape(1) != 256 ||
          vo_a.ndim() != 2 || vo_a.dtype() != mlx::core::bfloat16 ||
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
      if (tk_a.ndim() != 2 || tk_a.dtype() != mlx::core::int32 ||
          tk_a.shape(0) != q_a.shape(0) || tk_a.shape(1) < 1) {
        return nullptr;
      }
      in.push_back(tk_a);
    }

    auto stream = mlx::core::default_stream(mlx::core::Device::gpu);
    auto& dev = mlx::core::metal::device(stream.device);
    if (!get_nc_pipe(dev, NcKernel::DsaFlatOverlayMqaSplitk).pipe ||
        !get_nc_pipe(dev, NcKernel::DsaPagedMqaReduce).pipe) {
      return nullptr;
    }

    auto prim = std::make_shared<NemochonkDsaFlatOverlayMqa>(
        stream, start_pos, sm_scale, effective_ov, use_sparse);
    auto res = array::make_arrays({q_a.shape()}, {mlx::core::bfloat16}, prim, std::move(in));
    return reinterpret_cast<mlx_array*>(new array(std::move(res[0])));
  } catch (const std::exception& e) {
    std::cerr << "mlx_nemochonk_dsa_flat_overlay_mqa: " << e.what() << std::endl;
    return nullptr;
  } catch (...) {
    return nullptr;
  }
#elif defined(MLX_NODE_CUDA_ENABLED)
  return mlx_node::nemochonk_cuda::dsa_flat_overlay_mqa(
      q, k_base, v_base, k_ov, v_ov, topk_indices, start_pos, sm_scale,
      use_sparse);
#else
  (void)q; (void)k_base; (void)v_base; (void)k_ov; (void)v_ov;
  (void)topk_indices; (void)start_pos; (void)sm_scale; (void)use_sparse;
  return nullptr;
#endif
}

extern "C" mlx_array* mlx_nemochonk_mxfp4_moe_grouped(
    mlx_array* z_in,
    mlx_array* w1_q,
    mlx_array* w1_s,
    mlx_array* w2_q,
    mlx_array* w2_s,
    mlx_array* indices,
    mlx_array* weights,
    mlx_array* norm_w,
    float clamp_scale,
    float norm_eps,
    bool round_tanh_bf16) {
#ifdef MLX_NODE_CUDA_ENABLED
  return mlx_node::nemochonk_cuda::mxfp4_moe_grouped(
      z_in, w1_q, w1_s, w2_q, w2_s, indices, weights, norm_w, clamp_scale,
      norm_eps, round_tanh_bf16);
#else
  return mlx_nemochonk_mxfp4_moe_decode(
      z_in, w1_q, w1_s, w2_q, w2_s, indices, weights, norm_w,
      clamp_scale, norm_eps, round_tanh_bf16);
#endif
}

extern "C" mlx_array* mlx_nemochonk_mxfp4_moe_prefill(
    mlx_array* z_in,
    mlx_array* w1_q,
    mlx_array* w1_s,
    mlx_array* w2_q,
    mlx_array* w2_s,
    mlx_array* indices,
    mlx_array* weights,
    mlx_array* norm_w,
    float clamp_scale,
    float norm_eps,
    bool round_tanh_bf16) {
#ifdef MLX_NODE_METAL_ENABLED
  try {
    if (!metal_gpu_active() || !z_in || !w1_q || !w1_s || !w2_q || !w2_s ||
        !indices || !weights || !norm_w ||
        !std::isfinite(clamp_scale) || clamp_scale <= 0.0f ||
        !std::isfinite(norm_eps) || norm_eps < 0.0f) {
      return nullptr;
    }
    const auto& z_a = *reinterpret_cast<array*>(z_in);
    const auto& w1q_a = *reinterpret_cast<array*>(w1_q);
    const auto& w1s_a = *reinterpret_cast<array*>(w1_s);
    const auto& w2q_a = *reinterpret_cast<array*>(w2_q);
    const auto& w2s_a = *reinterpret_cast<array*>(w2_s);
    auto idx_a = *reinterpret_cast<array*>(indices);
    const auto& wt_a = *reinterpret_cast<array*>(weights);
    const auto& nw_a = *reinterpret_cast<array*>(norm_w);

    if (z_a.ndim() != 2 || z_a.dtype() != mlx::core::bfloat16 ||
        z_a.shape(0) < 1 || z_a.shape(1) < 64 || (z_a.shape(1) % 64) != 0 ||
        w1q_a.ndim() != 3 || w1q_a.dtype() != mlx::core::uint32 ||
        w1s_a.ndim() != 3 || w1s_a.dtype() != mlx::core::uint8 ||
        w2q_a.ndim() != 3 || w2q_a.dtype() != mlx::core::uint32 ||
        w2s_a.ndim() != 3 || w2s_a.dtype() != mlx::core::uint8 ||
        idx_a.ndim() != 2 ||
        (idx_a.dtype() != mlx::core::uint32 && idx_a.dtype() != mlx::core::int32) ||
        wt_a.ndim() != 2 || !is_bf16_or_f32(wt_a.dtype()) ||
        !is_bf16_or_f32(nw_a.dtype())) {
      return nullptr;
    }

    const int T = z_a.shape(0);
    const int D_lat = z_a.shape(1);
    const int E = w1q_a.shape(0);
    const int I_exp = w1q_a.shape(1);
    const int top_k = idx_a.shape(1);

    if (E < 1 || E > 1024 || I_exp < 64 || (I_exp % 64) != 0 || top_k < 1 ||
        w1q_a.shape(2) != D_lat / 8 ||
        w1s_a.shape(0) != E || w1s_a.shape(1) != I_exp || w1s_a.shape(2) != D_lat / 32 ||
        w2q_a.shape(0) != E || w2q_a.shape(1) != D_lat || w2q_a.shape(2) != I_exp / 8 ||
        w2s_a.shape(0) != E || w2s_a.shape(1) != D_lat || w2s_a.shape(2) != I_exp / 32 ||
        idx_a.shape(0) != T || wt_a.shape(0) != T || wt_a.shape(1) != top_k ||
        nw_a.size() != static_cast<size_t>(D_lat)) {
      return nullptr;
    }
    if (static_cast<uint64_t>(T) * static_cast<uint64_t>(top_k) > 0x0FFFFFFFull) {
      return nullptr;
    }
    if (idx_a.dtype() == mlx::core::int32) {
      idx_a = mlx::core::astype(idx_a, mlx::core::uint32);
    }

    auto stream = mlx::core::default_stream(mlx::core::Device::gpu);
    auto& dev = mlx::core::metal::device(stream.device);
    if (!mlx::core::metal_helpers::supports_apple10_cached(dev)) {
      return nullptr;
    }
    if (!try_get_nc_pipe(dev, NcKernel::MoePrefillPlan) ||
        !try_get_nc_pipe(dev, NcKernel::MoePrefillGather) ||
        !try_get_nc_pipe(dev, NcKernel::Mxfp4MoePrefillNaxW1ActBm64) ||
        !try_get_nc_pipe(dev, NcKernel::Mxfp4MoePrefillNaxW1ActBm32) ||
        !try_get_nc_pipe(dev, NcKernel::Mxfp4MoePrefillNaxW2Bm64) ||
        !try_get_nc_pipe(dev, NcKernel::Mxfp4MoePrefillNaxW2Bm32) ||
        !try_get_nc_pipe(dev, NcKernel::Mxfp4MoeCombineNormSorted)) {
      return nullptr;
    }

    auto prim = std::make_shared<NemochonkMxfp4MoePrefill>(
        stream, clamp_scale, norm_eps, round_tanh_bf16);
    auto res = array::make_arrays(
        {z_a.shape()}, {mlx::core::bfloat16}, prim,
        {z_a, w1q_a, w1s_a, w2q_a, w2s_a, idx_a, wt_a, nw_a});
    return reinterpret_cast<mlx_array*>(new array(std::move(res[0])));
  } catch (const std::exception& e) {
    std::cerr << "mlx_nemochonk_mxfp4_moe_prefill: " << e.what() << std::endl;
    return nullptr;
  } catch (...) {
    return nullptr;
  }
#elif defined(MLX_NODE_CUDA_ENABLED)
  return mlx_node::nemochonk_cuda::mxfp4_moe_prefill(
      z_in, w1_q, w1_s, w2_q, w2_s, indices, weights, norm_w, clamp_scale,
      norm_eps, round_tanh_bf16);
#else
  (void)z_in; (void)w1_q; (void)w1_s; (void)w2_q; (void)w2_s;
  (void)indices; (void)weights; (void)norm_w;
  (void)clamp_scale; (void)norm_eps; (void)round_tanh_bf16;
  return nullptr;
#endif
}

extern "C" bool mlx_nemochonk_mxfp8_quantize(
    mlx_array* w,
    mlx_array** out_packed,
    mlx_array** out_scales) {
  if (!out_packed || !out_scales) return false;
  *out_packed = nullptr;
  *out_scales = nullptr;
#ifdef MLX_NODE_METAL_ENABLED
  try {
    if (!metal_gpu_active() || !w) {
      return false;
    }
    const auto& w_a = *reinterpret_cast<array*>(w);
    if (w_a.ndim() < 2 || !is_bf16_or_f32(w_a.dtype()) || w_a.size() == 0) {
      return false;
    }
    const int K = w_a.shape(-1);
    if (K < 32 || (K % 32) != 0) {
      return false;
    }
    auto stream = mlx::core::default_stream(mlx::core::Device::gpu);
    auto& dev = mlx::core::metal::device(stream.device);
    if (!get_nc_pipe(dev, NcKernel::Mxfp8Quantize).pipe) {
      return false;
    }
    Shape wp_shape = w_a.shape();
    wp_shape.back() = K / 4;
    Shape sc_shape = w_a.shape();
    sc_shape.back() = K / 32;
    auto prim = std::make_shared<NemochonkMxfp8Quantize>(stream);
    auto res = array::make_arrays(
        {std::move(wp_shape), std::move(sc_shape)},
        {mlx::core::uint32, mlx::core::uint8},
        prim, {w_a});
    auto op = std::make_unique<array>(std::move(res[0]));
    auto os = std::make_unique<array>(std::move(res[1]));
    *out_packed = reinterpret_cast<mlx_array*>(op.release());
    *out_scales = reinterpret_cast<mlx_array*>(os.release());
    return true;
  } catch (const std::exception& e) {
    std::cerr << "mlx_nemochonk_mxfp8_quantize: " << e.what() << std::endl;
    return false;
  } catch (...) {
    return false;
  }
#elif defined(MLX_NODE_CUDA_ENABLED)
  return mlx_node::nemochonk_cuda::mxfp8_quantize(w, out_packed, out_scales);
#else
  (void)w;
  return false;
#endif
}

extern "C" mlx_array* mlx_nemochonk_bf16_linear(
    mlx_array* x,
    mlx_array* w,
    float clamp_relu2_scale) {
#ifdef MLX_NODE_METAL_ENABLED
  try {
    if (!metal_gpu_active() || !x || !w || !std::isfinite(clamp_relu2_scale) ||
        clamp_relu2_scale < 0.0f) {
      return nullptr;
    }
    const auto& x_a = *reinterpret_cast<array*>(x);
    const auto& w_a = *reinterpret_cast<array*>(w);
    if (x_a.ndim() < 2 || x_a.dtype() != mlx::core::bfloat16 ||
        w_a.ndim() != 2 || w_a.dtype() != mlx::core::bfloat16) {
      return nullptr;
    }
    const int K = x_a.shape(-1);
    const int N = w_a.shape(0);
    if (K < 8 || (K % 8) != 0 || w_a.shape(1) != K || N < 1 || x_a.size() == 0) {
      return nullptr;
    }
    auto stream = mlx::core::default_stream(mlx::core::Device::gpu);
    auto& dev = mlx::core::metal::device(stream.device);
    if (!get_nc_pipe(dev, NcKernel::Bf16LinearM1).pipe ||
        !get_nc_pipe(dev, NcKernel::Bf16LinearSimd).pipe) {
      return nullptr;
    }
    Shape out_s = x_a.shape();
    out_s.back() = N;
    auto prim = std::make_shared<NemochonkBf16Linear>(stream, clamp_relu2_scale);
    auto res = array::make_arrays({std::move(out_s)}, {mlx::core::bfloat16}, prim, {x_a, w_a});
    return reinterpret_cast<mlx_array*>(new array(std::move(res[0])));
  } catch (const std::exception& e) {
    std::cerr << "mlx_nemochonk_bf16_linear: " << e.what() << std::endl;
    return nullptr;
  } catch (...) {
    return nullptr;
  }
#elif defined(MLX_NODE_CUDA_ENABLED)
  return mlx_node::nemochonk_cuda::bf16_linear(x, w, clamp_relu2_scale);
#else
  (void)x; (void)w; (void)clamp_relu2_scale;
  return nullptr;
#endif
}

extern "C" mlx_array* mlx_nemochonk_lm_head_argmax(mlx_array* x, mlx_array* w) {
#ifdef MLX_NODE_METAL_ENABLED
  try {
    if (!metal_gpu_active() || !x || !w) {
      return nullptr;
    }
    const auto& x_a = *reinterpret_cast<array*>(x);
    const auto& w_a = *reinterpret_cast<array*>(w);
    if (x_a.ndim() < 2 || x_a.dtype() != mlx::core::bfloat16 ||
        w_a.ndim() != 2 || w_a.dtype() != mlx::core::bfloat16) {
      return nullptr;
    }
    const int K = x_a.shape(-1);
    const int V = w_a.shape(0);
    if (K < 32 || (K % 32) != 0 || w_a.shape(1) != K || V < 1 || x_a.size() == 0) {
      return nullptr;
    }
    auto stream = mlx::core::default_stream(mlx::core::Device::gpu);
    auto& dev = mlx::core::metal::device(stream.device);
    if (!get_nc_pipe(dev, NcKernel::LmHeadArgmaxS1M1).pipe ||
        !get_nc_pipe(dev, NcKernel::LmHeadArgmaxS1Simd).pipe ||
        !get_nc_pipe(dev, NcKernel::LmHeadArgmaxS2).pipe) {
      return nullptr;
    }
    Shape out_s = x_a.shape();
    out_s.pop_back();
    auto prim = std::make_shared<NemochonkLmHeadArgmax>(stream);
    auto res = array::make_arrays({std::move(out_s)}, {mlx::core::int32}, prim, {x_a, w_a});
    return reinterpret_cast<mlx_array*>(new array(std::move(res[0])));
  } catch (const std::exception& e) {
    std::cerr << "mlx_nemochonk_lm_head_argmax: " << e.what() << std::endl;
    return nullptr;
  } catch (...) {
    return nullptr;
  }
#elif defined(MLX_NODE_CUDA_ENABLED)
  return mlx_node::nemochonk_cuda::lm_head_argmax(x, w);
#else
  (void)x; (void)w;
  return nullptr;
#endif
}

extern "C" mlx_array* mlx_nemochonk_mxfp8_lm_head_argmax(
    mlx_array* x,
    mlx_array* w_u32,
    mlx_array* s_u8) {
#ifdef MLX_NODE_METAL_ENABLED
  try {
    if (!metal_gpu_active() || !x || !w_u32 || !s_u8) {
      return nullptr;
    }
    const auto& x_a = *reinterpret_cast<array*>(x);
    const auto& w_a = *reinterpret_cast<array*>(w_u32);
    const auto& s_a = *reinterpret_cast<array*>(s_u8);
    if (x_a.ndim() < 2 || x_a.dtype() != mlx::core::bfloat16 ||
        w_a.ndim() != 2 || w_a.dtype() != mlx::core::uint32 ||
        s_a.ndim() != 2 || s_a.dtype() != mlx::core::uint8) {
      return nullptr;
    }
    const int K = x_a.shape(-1);
    const int V = w_a.shape(0);
    if (K < 32 || (K % 32) != 0 || V < 1 || x_a.size() == 0 ||
        w_a.shape(1) != K / 4 || s_a.shape(0) != V || s_a.shape(1) != K / 32) {
      return nullptr;
    }
    auto stream = mlx::core::default_stream(mlx::core::Device::gpu);
    auto& dev = mlx::core::metal::device(stream.device);
    if (!get_nc_pipe(dev, NcKernel::Mxfp8LmHeadArgmaxS1).pipe ||
        !get_nc_pipe(dev, NcKernel::LmHeadArgmaxS2).pipe) {
      return nullptr;
    }
    Shape out_s = x_a.shape();
    out_s.pop_back();
    auto prim = std::make_shared<NemochonkMxfp8LmHeadArgmax>(stream);
    auto res = array::make_arrays({std::move(out_s)}, {mlx::core::int32}, prim, {x_a, w_a, s_a});
    return reinterpret_cast<mlx_array*>(new array(std::move(res[0])));
  } catch (const std::exception& e) {
    std::cerr << "mlx_nemochonk_mxfp8_lm_head_argmax: " << e.what() << std::endl;
    return nullptr;
  } catch (...) {
    return nullptr;
  }
#elif defined(MLX_NODE_CUDA_ENABLED)
  return mlx_node::nemochonk_cuda::mxfp8_lm_head_argmax(x, w_u32, s_u8);
#else
  (void)x; (void)w_u32; (void)s_u8;
  return nullptr;
#endif
}

extern "C" mlx_array* mlx_nemochonk_mxfp8_linear(
    mlx_array* x,
    mlx_array* w_u32,
    mlx_array* s_u8,
    float clamp_relu2_scale) {
#ifdef MLX_NODE_METAL_ENABLED
  try {
    if (!metal_gpu_active() || !x || !w_u32 || !s_u8 ||
        !std::isfinite(clamp_relu2_scale) || clamp_relu2_scale < 0.0f) {
      return nullptr;
    }
    const auto& x_a = *reinterpret_cast<array*>(x);
    const auto& w_a = *reinterpret_cast<array*>(w_u32);
    const auto& s_a = *reinterpret_cast<array*>(s_u8);
    if (x_a.ndim() < 2 || x_a.dtype() != mlx::core::bfloat16 ||
        w_a.ndim() != 2 || w_a.dtype() != mlx::core::uint32 ||
        s_a.ndim() != 2 || s_a.dtype() != mlx::core::uint8) {
      return nullptr;
    }
    const int K = x_a.shape(-1);
    const int N = w_a.shape(0);
    if (K < 32 || (K % 32) != 0 || N < 1 || x_a.size() == 0 ||
        w_a.shape(1) != K / 4 || s_a.shape(0) != N || s_a.shape(1) != K / 32) {
      return nullptr;
    }
    auto stream = mlx::core::default_stream(mlx::core::Device::gpu);
    auto& dev = mlx::core::metal::device(stream.device);
    if (!get_nc_pipe(dev, NcKernel::Mxfp8LinearM1).pipe ||
        !get_nc_pipe(dev, NcKernel::Mxfp8Linear).pipe) {
      return nullptr;
    }
    Shape out_s = x_a.shape();
    out_s.back() = N;
    auto prim = std::make_shared<NemochonkMxfp8Linear>(stream, clamp_relu2_scale);
    auto res = array::make_arrays(
        {std::move(out_s)}, {mlx::core::bfloat16}, prim, {x_a, w_a, s_a});
    return reinterpret_cast<mlx_array*>(new array(std::move(res[0])));
  } catch (const std::exception& e) {
    std::cerr << "mlx_nemochonk_mxfp8_linear: " << e.what() << std::endl;
    return nullptr;
  } catch (...) {
    return nullptr;
  }
#elif defined(MLX_NODE_CUDA_ENABLED)
  return mlx_node::nemochonk_cuda::mxfp8_linear(
      x, w_u32, s_u8, clamp_relu2_scale);
#else
  (void)x; (void)w_u32; (void)s_u8; (void)clamp_relu2_scale;
  return nullptr;
#endif
}

extern "C" mlx_array* mlx_nemochonk_fp8_roundtrip_128(mlx_array* x) {
#ifdef MLX_NODE_METAL_ENABLED
  try {
    if (!metal_gpu_active() || !x) {
      return nullptr;
    }
    const auto& x_a = *reinterpret_cast<array*>(x);
    if (x_a.ndim() < 1 || x_a.dtype() != mlx::core::bfloat16 ||
        x_a.shape(-1) != 128 || x_a.size() == 0) {
      return nullptr;
    }
    const uint64_t total_rows = static_cast<uint64_t>(x_a.size()) / 128ull;
    if (total_rows > 0xFFFFFFFFull) {
      return nullptr;
    }
    auto stream = mlx::core::default_stream(mlx::core::Device::gpu);
    auto& dev = mlx::core::metal::device(stream.device);
    if (!try_get_nc_pipe(dev, NcKernel::DsaIndexerFp8RoundQ)) {
      return nullptr;
    }
    auto prim = std::make_shared<NemochonkFp8Roundtrip128>(stream);
    auto res = array::make_arrays({x_a.shape()}, {mlx::core::bfloat16}, prim, {x_a});
    return reinterpret_cast<mlx_array*>(new array(std::move(res[0])));
  } catch (const std::exception& e) {
    std::cerr << "mlx_nemochonk_fp8_roundtrip_128: " << e.what() << std::endl;
    return nullptr;
  } catch (...) {
    return nullptr;
  }
#elif defined(MLX_NODE_CUDA_ENABLED)
  return mlx_node::nemochonk_cuda::fp8_roundtrip_128(x);
#else
  (void)x;
  return nullptr;
#endif
}

extern "C" bool mlx_nemochonk_fp8_quantize_128(
    mlx_array* x,
    mlx_array** out_q,
    mlx_array** out_scales) {
  if (!out_q || !out_scales) return false;
  *out_q = nullptr;
  *out_scales = nullptr;
#if !defined(MLX_NODE_METAL_ENABLED) && defined(MLX_NODE_CUDA_ENABLED)
  return mlx_node::nemochonk_cuda::fp8_quantize_128(x, out_q, out_scales);
#else
  (void)x;
  return false;
#endif
}

extern "C" bool mlx_nemochonk_mxfp4_quantize(
    mlx_array* w,
    mlx_array** out_packed,
    mlx_array** out_scales) {
  if (!out_packed || !out_scales) return false;
  *out_packed = nullptr;
  *out_scales = nullptr;
#ifdef MLX_NODE_METAL_ENABLED
  try {
    if (!metal_gpu_active() || !w) {
      return false;
    }
    const auto& w_a = *reinterpret_cast<array*>(w);
    if (w_a.ndim() < 2 || !is_bf16_or_f32(w_a.dtype()) || w_a.size() == 0) {
      return false;
    }
    const int K = w_a.shape(-1);
    if (K < 32 || (K % 32) != 0) {
      return false;
    }
    const uint64_t n_rows = static_cast<uint64_t>(w_a.size()) / static_cast<uint64_t>(K);
    if (n_rows > 0xFFFFFFFFull) {
      return false;
    }
    auto stream = mlx::core::default_stream(mlx::core::Device::gpu);
    auto& dev = mlx::core::metal::device(stream.device);
    if (!try_get_nc_pipe(dev, NcKernel::Mxfp4Quantize)) {
      return false;
    }
    Shape wp_shape = w_a.shape();
    wp_shape.back() = K / 2;
    Shape sc_shape = w_a.shape();
    sc_shape.back() = K / 32;
    auto prim = std::make_shared<NemochonkMxfp4Quantize>(stream);
    auto res = array::make_arrays(
        {std::move(wp_shape), std::move(sc_shape)},
        {mlx::core::uint8, mlx::core::uint8},
        prim, {w_a});
    auto op = std::make_unique<array>(std::move(res[0]));
    auto os = std::make_unique<array>(std::move(res[1]));
    *out_packed = reinterpret_cast<mlx_array*>(op.release());
    *out_scales = reinterpret_cast<mlx_array*>(os.release());
    return true;
  } catch (const std::exception& e) {
    std::cerr << "mlx_nemochonk_mxfp4_quantize: " << e.what() << std::endl;
    return false;
  } catch (...) {
    return false;
  }
#elif defined(MLX_NODE_CUDA_ENABLED)
  return mlx_node::nemochonk_cuda::mxfp4_quantize(w, out_packed, out_scales);
#else
  (void)w;
  return false;
#endif
}

extern "C" mlx_array* mlx_nemochonk_mxfp4_lm_head_argmax(
    mlx_array* x,
    mlx_array* w_q,
    mlx_array* w_s) {
#ifdef MLX_NODE_METAL_ENABLED
  try {
    if (!metal_gpu_active() || !x || !w_q || !w_s) {
      return nullptr;
    }
    const auto& x_a = *reinterpret_cast<array*>(x);
    const auto& w_a = *reinterpret_cast<array*>(w_q);
    const auto& s_a = *reinterpret_cast<array*>(w_s);
    if (x_a.ndim() < 2 || x_a.dtype() != mlx::core::bfloat16 ||
        w_a.ndim() != 2 || w_a.dtype() != mlx::core::uint8 ||
        s_a.ndim() != 2 || s_a.dtype() != mlx::core::uint8) {
      return nullptr;
    }
    const int K = x_a.shape(-1);
    const int V = w_a.shape(0);
    if (K < 32 || (K % 32) != 0 || V < 1 || x_a.size() == 0 ||
        w_a.shape(1) != K / 2 || s_a.shape(0) != V || s_a.shape(1) != K / 32) {
      return nullptr;
    }
    const uint64_t M = static_cast<uint64_t>(x_a.size()) / static_cast<uint64_t>(K);
    if (M > 0xFFFFFFFFull) {
      return nullptr;
    }
    auto stream = mlx::core::default_stream(mlx::core::Device::gpu);
    auto& dev = mlx::core::metal::device(stream.device);
    if (!try_get_nc_pipe(dev, NcKernel::Mxfp4LmHeadArgmaxS1) ||
        !try_get_nc_pipe(dev, NcKernel::LmHeadArgmaxS2)) {
      return nullptr;
    }
    Shape out_s = x_a.shape();
    out_s.pop_back();
    auto prim = std::make_shared<NemochonkMxfp4LmHeadArgmax>(stream);
    auto res = array::make_arrays({std::move(out_s)}, {mlx::core::int32}, prim, {x_a, w_a, s_a});
    return reinterpret_cast<mlx_array*>(new array(std::move(res[0])));
  } catch (const std::exception& e) {
    std::cerr << "mlx_nemochonk_mxfp4_lm_head_argmax: " << e.what() << std::endl;
    return nullptr;
  } catch (...) {
    return nullptr;
  }
#elif defined(MLX_NODE_CUDA_ENABLED)
  return mlx_node::nemochonk_cuda::mxfp4_lm_head_argmax(x, w_q, w_s);
#else
  (void)x; (void)w_q; (void)w_s;
  return nullptr;
#endif
}

extern "C" bool mlx_nemochonk_mxfp4_lm_head_topk16(
    mlx_array* x,
    mlx_array* w_q,
    mlx_array* w_s,
    mlx_array** out_ids,
    mlx_array** out_vals,
    mlx_array** out_no_nan) {
  if (!out_ids || !out_vals || !out_no_nan) return false;
  *out_ids = nullptr;
  *out_vals = nullptr;
  *out_no_nan = nullptr;
#ifdef MLX_NODE_METAL_ENABLED
  try {
    if (!metal_gpu_active() || !x || !w_q || !w_s) {
      return false;
    }
    const auto& x_a = *reinterpret_cast<array*>(x);
    const auto& w_a = *reinterpret_cast<array*>(w_q);
    const auto& s_a = *reinterpret_cast<array*>(w_s);
    if (x_a.ndim() < 2 || x_a.dtype() != mlx::core::bfloat16 ||
        w_a.ndim() != 2 || w_a.dtype() != mlx::core::uint8 ||
        s_a.ndim() != 2 || s_a.dtype() != mlx::core::uint8) {
      return false;
    }
    const int K = x_a.shape(-1);
    const int V = w_a.shape(0);
    if (K < 32 || (K % 32) != 0 || V < 1 || x_a.size() == 0 ||
        w_a.shape(1) != K / 2 || s_a.shape(0) != V || s_a.shape(1) != K / 32) {
      return false;
    }
    const uint64_t M = static_cast<uint64_t>(x_a.size()) / static_cast<uint64_t>(K);
    if (M > 0xFFFFFFFFull) {
      return false;
    }
    auto stream = mlx::core::default_stream(mlx::core::Device::gpu);
    auto& dev = mlx::core::metal::device(stream.device);
    if (!try_get_nc_pipe(dev, NcKernel::Mxfp4LmHeadTopk16S1) ||
        !try_get_nc_pipe(dev, NcKernel::Mxfp4LmHeadTopk16S2)) {
      return false;
    }
    Shape ids_s = x_a.shape();
    ids_s.back() = 16;
    Shape vals_s = ids_s;
    Shape nan_s = x_a.shape();
    nan_s.pop_back();
    auto prim = std::make_shared<NemochonkMxfp4LmHeadTopk16>(stream);
    auto res = array::make_arrays(
        {std::move(ids_s), std::move(vals_s), std::move(nan_s)},
        {mlx::core::int32, mlx::core::float32, mlx::core::bool_},
        prim, {x_a, w_a, s_a});
    auto oi = std::make_unique<array>(std::move(res[0]));
    auto ov = std::make_unique<array>(std::move(res[1]));
    auto on = std::make_unique<array>(std::move(res[2]));
    *out_ids = reinterpret_cast<mlx_array*>(oi.release());
    *out_vals = reinterpret_cast<mlx_array*>(ov.release());
    *out_no_nan = reinterpret_cast<mlx_array*>(on.release());
    return true;
  } catch (const std::exception& e) {
    std::cerr << "mlx_nemochonk_mxfp4_lm_head_topk16: " << e.what() << std::endl;
    return false;
  } catch (...) {
    return false;
  }
#elif defined(MLX_NODE_CUDA_ENABLED)
  return mlx_node::nemochonk_cuda::mxfp4_lm_head_topk16(
      x, w_q, w_s, out_ids, out_vals, out_no_nan);
#else
  (void)x; (void)w_q; (void)w_s;
  return false;
#endif
}

extern "C" bool mlx_nemochonk_sparse_topk16_sample(
    mlx_array* top16_ids,
    mlx_array* top16_vals,
    mlx_array* no_nan,
    mlx_array* uniforms,
    float temperature,
    int32_t top_k,
    float top_p,
    float min_p,
    int32_t vocab_size,
    bool temperature_first,
    mlx_array** out_sampled,
    mlx_array** out_sparse_ids,
    mlx_array** out_sparse_probs) {
  if (!out_sampled || !out_sparse_ids || !out_sparse_probs) return false;
  *out_sampled = nullptr;
  *out_sparse_ids = nullptr;
  *out_sparse_probs = nullptr;
#ifdef MLX_NODE_METAL_ENABLED
  try {
    if (!metal_gpu_active() || !top16_ids || !top16_vals || !no_nan || !uniforms ||
        !std::isfinite(temperature) || !std::isfinite(top_p) || !std::isfinite(min_p) ||
        vocab_size < 1) {
      return false;
    }
    const auto& ids_a = *reinterpret_cast<array*>(top16_ids);
    const auto& vals_a = *reinterpret_cast<array*>(top16_vals);
    const auto& nan_a = *reinterpret_cast<array*>(no_nan);
    const auto& uni_a = *reinterpret_cast<array*>(uniforms);
    const bool valid_shape =
        (ids_a.ndim() == 1 && ids_a.shape(0) == 16) ||
        (ids_a.ndim() == 2 && ids_a.shape(0) >= 1 && ids_a.shape(1) == 16);
    if (!valid_shape || ids_a.dtype() != mlx::core::int32 ||
        vals_a.dtype() != mlx::core::float32 || vals_a.shape() != ids_a.shape() ||
        nan_a.dtype() != mlx::core::bool_ || uni_a.dtype() != mlx::core::float32) {
      return false;
    }
    const int M = (ids_a.ndim() == 1) ? 1 : ids_a.shape(0);
    if (nan_a.size() != static_cast<size_t>(M) || uni_a.size() != static_cast<size_t>(M)) {
      return false;
    }
    const bool is_greedy = (temperature <= 1e-6f);
    const int max_k = std::min<int>(16, vocab_size);
    const uint32_t eff_k = is_greedy
        ? 1u
        : static_cast<uint32_t>((top_k > 0) ? std::min<int>(top_k, max_k) : max_k);
    if (eff_k < 1u || eff_k > 16u) {
      return false;
    }
    auto stream = mlx::core::default_stream(mlx::core::Device::gpu);
    auto& dev = mlx::core::metal::device(stream.device);
    if (!try_get_nc_pipe(dev, NcKernel::SparseTopk16Sample)) {
      return false;
    }
    auto prim = std::make_shared<NemochonkSparseTopk16Sample>(
        stream, eff_k, vocab_size, temperature, top_p, min_p, is_greedy, temperature_first);
    auto res = array::make_arrays(
        {Shape{M}, Shape{M, static_cast<int>(eff_k)}, Shape{M, static_cast<int>(eff_k)}},
        {mlx::core::int32, mlx::core::int32, mlx::core::float32},
        prim, {ids_a, vals_a, nan_a, uni_a});
    auto os = std::make_unique<array>(std::move(res[0]));
    auto oi = std::make_unique<array>(std::move(res[1]));
    auto op = std::make_unique<array>(std::move(res[2]));
    *out_sampled = reinterpret_cast<mlx_array*>(os.release());
    *out_sparse_ids = reinterpret_cast<mlx_array*>(oi.release());
    *out_sparse_probs = reinterpret_cast<mlx_array*>(op.release());
    return true;
  } catch (const std::exception& e) {
    std::cerr << "mlx_nemochonk_sparse_topk16_sample: " << e.what() << std::endl;
    return false;
  } catch (...) {
    return false;
  }
#elif defined(MLX_NODE_CUDA_ENABLED)
  return mlx_node::nemochonk_cuda::sparse_topk16_sample(
      top16_ids, top16_vals, no_nan, uniforms, temperature, top_k, top_p,
      min_p, vocab_size, temperature_first, out_sampled, out_sparse_ids,
      out_sparse_probs);
#else
  (void)top16_ids; (void)top16_vals; (void)no_nan; (void)uniforms;
  (void)temperature; (void)top_k; (void)top_p; (void)min_p;
  (void)vocab_size; (void)temperature_first;
  return false;
#endif
}

extern "C" bool mlx_nemochonk_gdp_verify_deferred_lanes(
    mlx_array* qkv_gate,
    mlx_array* decay_beta,
    mlx_array* conv_w,
    mlx_array* a_log,
    mlx_array* dt_bias,
    mlx_array* o_norm_w,
    mlx_array* const* conv_states_in,
    mlx_array* const* rec_states_in,
    size_t b,
    uint32_t num_householder,
    float decay_lower_bound,
    float norm_eps,
    mlx_array** out_y,
    mlx_array** out_k_hat_tape,
    mlx_array** out_v_tape,
    mlx_array** out_g_beta_tape,
    mlx_array** out_conv_tape) {
  if (!out_y || !out_k_hat_tape || !out_v_tape || !out_g_beta_tape || !out_conv_tape || b == 0u) {
    return false;
  }
  *out_y = nullptr;
  *out_k_hat_tape = nullptr;
  *out_v_tape = nullptr;
  *out_g_beta_tape = nullptr;
  *out_conv_tape = nullptr;
#ifdef MLX_NODE_METAL_ENABLED
  try {
    if (!metal_gpu_active() || !qkv_gate || !decay_beta || !conv_w || !a_log ||
        !dt_bias || !o_norm_w || b > static_cast<size_t>(INT32_MAX) ||
        num_householder < 1u || num_householder > 8u ||
        !std::isfinite(decay_lower_bound) || !std::isfinite(norm_eps) || norm_eps < 0.0f) {
      return false;
    }
    const auto& qkv_a = *reinterpret_cast<array*>(qkv_gate);
    const auto& db_a = *reinterpret_cast<array*>(decay_beta);
    const auto& cw_a = *reinterpret_cast<array*>(conv_w);
    const auto& alog_a = *reinterpret_cast<array*>(a_log);
    const auto& dt_a = *reinterpret_cast<array*>(dt_bias);
    const auto& nw_a = *reinterpret_cast<array*>(o_norm_w);

    if (qkv_a.ndim() != 3 || qkv_a.dtype() != mlx::core::bfloat16 ||
        db_a.ndim() != 3 || !is_bf16_or_f32(db_a.dtype()) ||
        !is_bf16_or_f32(cw_a.dtype()) ||
        alog_a.dtype() != mlx::core::float32 ||
        dt_a.dtype() != mlx::core::float32 ||
        !is_bf16_or_f32(nw_a.dtype())) {
      return false;
    }

    const int B = static_cast<int>(b);
    const int K = qkv_a.shape(1);
    const int H = static_cast<int>(alog_a.size());
    const int n_H = static_cast<int>(num_householder);
    const int C_conv = H * (128 + n_H * 128 + n_H * 64);
    const int C_all = C_conv + H * 64;

    if (B < 1 || K < 1 || H < 1 ||
        qkv_a.shape(0) != B || qkv_a.shape(2) != C_all ||
        db_a.shape(0) != B || db_a.shape(1) != K || db_a.shape(2) != H * (1 + n_H) ||
        cw_a.size() != static_cast<size_t>(C_conv) * 4u ||
        dt_a.size() != static_cast<size_t>(H)) {
      return false;
    }
    const bool norm_shared = (nw_a.size() == 64u);
    if (!norm_shared && nw_a.size() != static_cast<size_t>(H) * 64u) {
      return false;
    }

    const bool has_conv_in = (conv_states_in != nullptr);
    const bool has_rec_in = (rec_states_in != nullptr);

    std::vector<array> in;
    in.reserve(6u + (has_conv_in ? b : 0u) + (has_rec_in ? b : 0u));
    in.push_back(qkv_a);
    in.push_back(db_a);
    in.push_back(cw_a);
    in.push_back(alog_a);
    in.push_back(dt_a);
    in.push_back(nw_a);

    if (has_conv_in) {
      for (size_t i = 0u; i < b; ++i) {
        if (!conv_states_in[i]) return false;
        const auto& cin = *reinterpret_cast<array*>(conv_states_in[i]);
        if (cin.ndim() != 2 || cin.dtype() != mlx::core::bfloat16 ||
            cin.shape(0) != 3 || cin.shape(1) != C_conv) {
          return false;
        }
        in.push_back(cin);
      }
    }
    if (has_rec_in) {
      for (size_t i = 0u; i < b; ++i) {
        if (!rec_states_in[i]) return false;
        const auto& rin = *reinterpret_cast<array*>(rec_states_in[i]);
        if (rin.ndim() != 3 || rin.dtype() != mlx::core::float32 ||
            rin.shape(0) != H || rin.shape(1) != 64 || rin.shape(2) != 128) {
          return false;
        }
        in.push_back(rin);
      }
    }

    auto stream = mlx::core::default_stream(mlx::core::Device::gpu);
    auto& dev = mlx::core::metal::device(stream.device);
    if (!get_nc_pipe(dev, NcKernel::GdpVerifyDeferredLanes).pipe ||
        !get_nc_pipe(dev, NcKernel::GdpPrefillGateNorm).pipe) {
      return false;
    }

    auto prim = std::make_shared<NemochonkGdpVerifyDeferredLanes>(
        stream, static_cast<uint32_t>(b), static_cast<uint32_t>(H), num_householder,
        decay_lower_bound, norm_eps, has_conv_in, has_rec_in, norm_shared);
    auto res = array::make_arrays(
        {Shape{B, K, H * 64},
         Shape{B, K, H, n_H, 128},
         Shape{B, K, H, n_H, 64},
         Shape{B, K, H, 1 + n_H},
         Shape{B, K, 3, C_conv}},
        {mlx::core::bfloat16,
         mlx::core::float32,
         mlx::core::float32,
         mlx::core::float32,
         mlx::core::bfloat16},
        prim, std::move(in));

    auto oy = std::make_unique<array>(std::move(res[0]));
    auto okt = std::make_unique<array>(std::move(res[1]));
    auto ovt = std::make_unique<array>(std::move(res[2]));
    auto ogbt = std::make_unique<array>(std::move(res[3]));
    auto oct = std::make_unique<array>(std::move(res[4]));
    *out_y = reinterpret_cast<mlx_array*>(oy.release());
    *out_k_hat_tape = reinterpret_cast<mlx_array*>(okt.release());
    *out_v_tape = reinterpret_cast<mlx_array*>(ovt.release());
    *out_g_beta_tape = reinterpret_cast<mlx_array*>(ogbt.release());
    *out_conv_tape = reinterpret_cast<mlx_array*>(oct.release());
    return true;
  } catch (const std::exception& e) {
    std::cerr << "mlx_nemochonk_gdp_verify_deferred_lanes: " << e.what() << std::endl;
    return false;
  } catch (...) {
    return false;
  }
#elif defined(MLX_NODE_CUDA_ENABLED)
  return mlx_node::nemochonk_cuda::gdp_verify_deferred_lanes(
      qkv_gate, decay_beta, conv_w, a_log, dt_bias, o_norm_w, conv_states_in,
      rec_states_in, b, num_householder, decay_lower_bound, norm_eps, out_y,
      out_k_hat_tape, out_v_tape, out_g_beta_tape, out_conv_tape);
#else
  (void)qkv_gate; (void)decay_beta; (void)conv_w; (void)a_log; (void)dt_bias;
  (void)o_norm_w; (void)conv_states_in; (void)rec_states_in; (void)b;
  (void)num_householder; (void)decay_lower_bound; (void)norm_eps;
  return false;
#endif
}

extern "C" bool mlx_nemochonk_gdp_replay_commit_lanes(
    mlx_array* const* rec_states_in,
    mlx_array* const* conv_states_in,
    mlx_array* k_hat_tape,
    mlx_array* v_tape,
    mlx_array* g_beta_tape,
    mlx_array* conv_state_tape,
    const uint32_t* keep_steps,
    size_t b,
    mlx_array** out_conv_states,
    mlx_array** out_rec_states) {
  if (!out_conv_states || !out_rec_states || b == 0u) return false;
  for (size_t i = 0u; i < b; ++i) {
    out_conv_states[i] = nullptr;
    out_rec_states[i] = nullptr;
  }
#ifdef MLX_NODE_METAL_ENABLED
  try {
    if (!metal_gpu_active() || !rec_states_in || !conv_states_in || !k_hat_tape ||
        !v_tape || !g_beta_tape || !conv_state_tape || !keep_steps ||
        b > static_cast<size_t>(INT32_MAX)) {
      return false;
    }
    const auto& kt = *reinterpret_cast<array*>(k_hat_tape);
    const auto& vt = *reinterpret_cast<array*>(v_tape);
    const auto& gbt = *reinterpret_cast<array*>(g_beta_tape);
    const auto& ct = *reinterpret_cast<array*>(conv_state_tape);

    if (kt.ndim() != 5 || kt.dtype() != mlx::core::float32 ||
        vt.ndim() != 5 || vt.dtype() != mlx::core::float32 ||
        gbt.ndim() != 4 || gbt.dtype() != mlx::core::float32 ||
        ct.ndim() != 4 || ct.dtype() != mlx::core::bfloat16) {
      return false;
    }

    const int B = static_cast<int>(b);
    const int K = kt.shape(1);
    const int H = kt.shape(2);
    const int n_H = kt.shape(3);
    const int C_conv = H * (128 + n_H * 128 + n_H * 64);

    if (B < 1 || K < 1 || H < 1 || n_H < 1 || n_H > 8 ||
        kt.shape(0) != B || kt.shape(4) != 128 ||
        vt.shape(0) != B || vt.shape(1) != K || vt.shape(2) != H ||
        vt.shape(3) != n_H || vt.shape(4) != 64 ||
        gbt.shape(0) != B || gbt.shape(1) != K || gbt.shape(2) != H ||
        gbt.shape(3) != 1 + n_H ||
        ct.shape(0) != B || ct.shape(1) != K || ct.shape(2) != 3 ||
        ct.shape(3) != C_conv) {
      return false;
    }

    std::vector<array> in;
    in.reserve(4u + 2u * b);
    in.push_back(kt);
    in.push_back(vt);
    in.push_back(gbt);
    in.push_back(ct);

    for (size_t i = 0u; i < b; ++i) {
      if (!conv_states_in[i]) return false;
      const auto& cin = *reinterpret_cast<array*>(conv_states_in[i]);
      if (cin.ndim() != 2 || cin.dtype() != mlx::core::bfloat16 ||
          cin.shape(0) != 3 || cin.shape(1) != C_conv) {
        return false;
      }
      in.push_back(cin);
    }
    for (size_t i = 0u; i < b; ++i) {
      if (!rec_states_in[i]) return false;
      const auto& rin = *reinterpret_cast<array*>(rec_states_in[i]);
      if (rin.ndim() != 3 || rin.dtype() != mlx::core::float32 ||
          rin.shape(0) != H || rin.shape(1) != 64 || rin.shape(2) != 128) {
        return false;
      }
      in.push_back(rin);
    }

    auto stream = mlx::core::default_stream(mlx::core::Device::gpu);
    auto& dev = mlx::core::metal::device(stream.device);
    if (!get_nc_pipe(dev, NcKernel::GdpReplayCommitLanes).pipe) {
      return false;
    }

    std::vector<uint32_t> keeps(keep_steps, keep_steps + b);
    std::vector<Shape> out_shapes;
    std::vector<Dtype> out_dtypes;
    out_shapes.reserve(2u * b);
    out_dtypes.reserve(2u * b);
    for (size_t i = 0u; i < b; ++i) {
      out_shapes.push_back(Shape{3, C_conv});
      out_dtypes.push_back(mlx::core::bfloat16);
    }
    for (size_t i = 0u; i < b; ++i) {
      out_shapes.push_back(Shape{H, 64, 128});
      out_dtypes.push_back(mlx::core::float32);
    }

    auto prim = std::make_shared<NemochonkGdpReplayCommitLanes>(
        stream, static_cast<uint32_t>(b), static_cast<uint32_t>(H),
        static_cast<uint32_t>(K), static_cast<uint32_t>(n_H),
        static_cast<uint32_t>(C_conv), std::move(keeps));
    auto res = array::make_arrays(
        std::move(out_shapes), std::move(out_dtypes), prim, std::move(in));

    std::vector<std::unique_ptr<array>> ocs;
    std::vector<std::unique_ptr<array>> ors;
    ocs.reserve(b);
    ors.reserve(b);
    for (size_t i = 0u; i < b; ++i) {
      ocs.push_back(std::make_unique<array>(std::move(res[i])));
      ors.push_back(std::make_unique<array>(std::move(res[b + i])));
    }
    for (size_t i = 0u; i < b; ++i) {
      out_conv_states[i] = reinterpret_cast<mlx_array*>(ocs[i].release());
      out_rec_states[i] = reinterpret_cast<mlx_array*>(ors[i].release());
    }
    return true;
  } catch (const std::exception& e) {
    std::cerr << "mlx_nemochonk_gdp_replay_commit_lanes: " << e.what() << std::endl;
    return false;
  } catch (...) {
    return false;
  }
#elif defined(MLX_NODE_CUDA_ENABLED)
  return mlx_node::nemochonk_cuda::gdp_replay_commit_lanes(
      rec_states_in, conv_states_in, k_hat_tape, v_tape, g_beta_tape,
      conv_state_tape, keep_steps, b, out_conv_states, out_rec_states);
#else
  (void)rec_states_in; (void)conv_states_in; (void)k_hat_tape; (void)v_tape;
  (void)g_beta_tape; (void)conv_state_tape; (void)keep_steps; (void)b;
  return false;
#endif
}

extern "C" bool mlx_nemochonk_bf16_linear_split2(
    mlx_array* x,
    mlx_array* w,
    uint32_t split_n,
    mlx_array** out0,
    mlx_array** out1) {
  if (!out0 || !out1) return false;
  *out0 = nullptr;
  *out1 = nullptr;
#ifdef MLX_NODE_METAL_ENABLED
  try {
    if (!metal_gpu_active() || !x || !w) {
      return false;
    }
    const auto& x_a = *reinterpret_cast<array*>(x);
    const auto& w_a = *reinterpret_cast<array*>(w);
    if (x_a.ndim() < 2 || x_a.dtype() != mlx::core::bfloat16 ||
        w_a.ndim() != 2 || w_a.dtype() != mlx::core::bfloat16) {
      return false;
    }
    const int K = x_a.shape(-1);
    const int N = w_a.shape(0);
    if (K < 8 || (K % 8) != 0 || w_a.shape(1) != K || N < 2 || x_a.size() == 0 ||
        split_n < 1u || split_n >= static_cast<uint32_t>(N)) {
      return false;
    }
    auto stream = mlx::core::default_stream(mlx::core::Device::gpu);
    auto& dev = mlx::core::metal::device(stream.device);
    if (!get_nc_pipe(dev, NcKernel::Bf16LinearSplit2M1).pipe ||
        !get_nc_pipe(dev, NcKernel::Bf16LinearSplit2Simd).pipe) {
      return false;
    }
    Shape out0_s = x_a.shape();
    out0_s.back() = static_cast<int>(split_n);
    Shape out1_s = x_a.shape();
    out1_s.back() = N - static_cast<int>(split_n);
    auto prim = std::make_shared<NemochonkBf16LinearSplit2>(stream, split_n);
    auto res = array::make_arrays(
        {std::move(out0_s), std::move(out1_s)},
        {mlx::core::bfloat16, mlx::core::bfloat16},
        prim, {x_a, w_a});
    auto o0 = std::make_unique<array>(std::move(res[0]));
    auto o1 = std::make_unique<array>(std::move(res[1]));
    *out0 = reinterpret_cast<mlx_array*>(o0.release());
    *out1 = reinterpret_cast<mlx_array*>(o1.release());
    return true;
  } catch (const std::exception& e) {
    std::cerr << "mlx_nemochonk_bf16_linear_split2: " << e.what() << std::endl;
    return false;
  } catch (...) {
    return false;
  }
#elif defined(MLX_NODE_CUDA_ENABLED)
  return mlx_node::nemochonk_cuda::bf16_linear_split2(
      x, w, split_n, out0, out1);
#else
  (void)x; (void)w; (void)split_n;
  return false;
#endif
}

extern "C" void mlx_nemochonk_cuda_precompile() {
#if !defined(MLX_NODE_METAL_ENABLED) && defined(MLX_NODE_CUDA_ENABLED)
  try {
    if (!mlx::core::cu::is_available() || mlx::core::gpu::device_count() <= 0 ||
        mlx::core::default_device() != mlx::core::Device::gpu) {
      return;
    }
    auto& dev = mlx::core::cu::device(mlx::core::Device::gpu);
    if (dev.compute_capability_major() < 8) {
      return;
    }
    // Ensure primary CUDA context is initialized on the calling thread before
    // spawning parallel NVRTC compilation workers.
    dev.make_current();

    using PrecompileFn = void (*)(mlx::core::cu::Device&);
    constexpr PrecompileFn kFns[] = {
        &mlx_node::nemochonk_cuda::precompile_dsa_module,
        &mlx_node::nemochonk_cuda::precompile_lm_head_module,
        &mlx_node::nemochonk_cuda::precompile_moe_module,
        &mlx_node::nemochonk_cuda::precompile_gdp_module,
        &mlx_node::nemochonk_cuda::precompile_wide_residual_module,
    };

    struct ThreadJoiner {
      std::vector<std::thread> threads;
      ~ThreadJoiner() noexcept {
        for (auto& t : threads) {
          if (t.joinable()) {
            t.join();
          }
        }
      }
    };

    ThreadJoiner joiner;
    joiner.threads.reserve(sizeof(kFns) / sizeof(kFns[0]));
    for (PrecompileFn fn : kFns) {
      joiner.threads.emplace_back([&dev, fn]() {
        try {
          dev.make_current();
          fn(dev);
        } catch (const std::exception& e) {
          std::cerr << "[nemochonk] CUDA module precompile warning: "
                    << e.what() << std::endl;
        } catch (...) {
          std::cerr << "[nemochonk] CUDA module precompile unknown error"
                    << std::endl;
        }
      });
    }
  } catch (const std::exception& e) {
    std::cerr << "[nemochonk] mlx_nemochonk_cuda_precompile: " << e.what()
              << std::endl;
  } catch (...) {
  }
#endif
}
