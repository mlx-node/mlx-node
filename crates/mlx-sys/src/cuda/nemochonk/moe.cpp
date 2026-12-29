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
#include <string>
#include <string_view>

namespace mlx_node::nemochonk_cuda {
namespace {

using namespace mlx::core;

constexpr uint32_t kMaxRouterExperts = 2048u;
constexpr uint32_t kMaxRouterTopK = 32u;
constexpr uint32_t kMaxGroupedExperts = 2048u;
constexpr uint32_t kRegimeCPrefillMinT = 12u;
constexpr uint32_t kRegimeBMaxT = 24u;

static const char nemochonk_moe_source[] =
#include "cuda/ptx_helpers.cu.inc"
#include "cuda/nemochonk/moe.cu.inc"
    ;

bool moe_disk_cache_enabled() {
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

CUfunction moe_kernel(cu::Device& device, std::string_view entry) {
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
      static constexpr const char* kAllEntries[] = {
          "nc_clamped_relu2_kernel",
          "nc_moe_router_kernel",
          "nc_moe_router_warp_kernel",
          "nc_moe_plan",
          "nc_mxfp4_moe_w1_act_r4",
          "nc_mxfp4_moe_w2_combine_norm_t1<4>",
          "nc_mxfp4_moe_w2_combine_norm_t1<5>",
          "nc_mxfp4_moe_grouped_w1_act",
          "nc_mxfp4_moe_grouped_w2",
          "nc_mxfp4_moe_combine_norm",
          "nc_mxfp4_moe_prefill_mma<32, true>",
          "nc_mxfp4_moe_prefill_mma<32, false>",
          "nc_mxfp4_moe_prefill_mma<64, true>",
          "nc_mxfp4_moe_prefill_mma<64, false>",
          "nc_mxfp4_moe_combine_norm_sorted",
          "nc_mxfp4_moe_w2_combine",
          "nc_mxfp4_moe_norm",
      };

      const std::string_view src(
          nemochonk_moe_source, sizeof(nemochonk_moe_source) - 1);
      static const uint64_t module_hash = [&]() {
        uint64_t h = cu::fnv1a_64(src);
        for (const char* name : kAllEntries) {
          h ^= cu::fnv1a_64(name) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        }
        return h;
      }();
      const bool use_disk_cache = moe_disk_cache_enabled();
      const std::string module_name = use_disk_cache
          ? ("mlx_node_nemochonk_moe_" + std::to_string(module_hash) + "_" +
             cu::jit_cache_signature(device))
          : ("mlx_node_nemochonk_moe_" + std::to_string(module_hash) + "_" +
             std::to_string(device.compute_capability_major()) + "_" +
             std::to_string(device.compute_capability_minor()));

      auto& module = cu::get_jit_module(
          device,
          module_name,
          [&] {
            std::vector<std::string> names;
            names.reserve(std::size(kAllEntries));
            for (const char* name : kAllEntries) {
              names.emplace_back(name);
            }
            return std::make_tuple(false, std::string(src), std::move(names));
          },
          /*use_disk_cache=*/use_disk_cache);

      auto built = std::make_shared<DeviceKernelTable>();
      built->kernels.reserve(std::size(kAllEntries));
      for (const char* name : kAllEntries) {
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
      "nemochonk_cuda moe_kernel: unknown entry '" + std::string(entry) + "'");
}

inline void retire_opt(
    std::optional<array>& opt, cu::CommandEncoder& encoder) {
  if (opt) {
    encoder.add_temporary(std::move(*opt));
    opt.reset();
  }
}

// ============================================================================
// Persistent Workspaces (per-(cuda_dev, stream_idx), CUDA Graph safe)
// ============================================================================

struct NemochonkMoeT1Workspace {
  std::mutex mu;
  uint64_t use_gen = 0;
  size_t cap_h = 0;
  size_t cap_d = 0;
  size_t cap_tgs = 0;
  std::optional<array> h_mid;
  std::optional<array> z_comb;
  std::optional<array> tg_sq_buf;
  std::optional<array> done_cnt;

  void reset_locked() {
    h_mid.reset();
    z_comb.reset();
    tg_sq_buf.reset();
    done_cnt.reset();
    cap_h = 0;
    cap_d = 0;
    cap_tgs = 0;
  }

  void ensure_locked(
      size_t need_h,
      size_t need_d,
      size_t need_tgs,
      cu::CommandEncoder& encoder) {
    if (h_mid && z_comb && tg_sq_buf && done_cnt &&
        need_h <= cap_h && need_d <= cap_d && need_tgs <= cap_tgs) {
      return;
    }
    const size_t bh = std::max(cap_h, need_h);
    const size_t bd = std::max(cap_d, need_d);
    const size_t bt = std::max(cap_tgs, need_tgs);

    auto fresh_h = alloc_persistent({static_cast<int>(bh)}, bfloat16, encoder);
    auto fresh_z = alloc_persistent({static_cast<int>(bd)}, float32, encoder);
    auto fresh_sq = alloc_persistent({static_cast<int>(bt)}, float32, encoder);
    auto fresh_dc = alloc_persistent({1}, uint32, encoder);

    retire_opt(h_mid, encoder);
    retire_opt(z_comb, encoder);
    retire_opt(tg_sq_buf, encoder);
    retire_opt(done_cnt, encoder);

    h_mid = std::move(fresh_h);
    z_comb = std::move(fresh_z);
    tg_sq_buf = std::move(fresh_sq);
    done_cnt = std::move(fresh_dc);
    cap_h = bh;
    cap_d = bd;
    cap_tgs = bt;
  }
};

NemochonkMoeT1Workspace& get_t1_workspace(int dev, int stream_idx) {
  static auto* map_mu = new std::mutex();
  static auto* map =
      new std::unordered_map<uint64_t, NemochonkMoeT1Workspace>();
  static const bool registered = []() {
    mlx_cuda_register_workspace_cleaner([]() {
      std::vector<NemochonkMoeT1Workspace*> entries;
      {
        std::lock_guard<std::mutex> lk(*map_mu);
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
  const uint64_t key =
      (static_cast<uint64_t>(static_cast<uint32_t>(dev)) << 32) |
      static_cast<uint32_t>(stream_idx);
  std::lock_guard<std::mutex> lk(*map_mu);
  return map->try_emplace(key).first->second;
}

struct NemochonkMoeGroupedWorkspace {
  std::mutex mu;
  uint64_t use_gen = 0;
  uint32_t cap_r = 0;
  uint32_t cap_i = 0;
  uint32_t cap_d = 0;
  std::optional<array> sorted_tok_slot;
  std::optional<array> tiles;
  std::optional<array> plan;
  std::optional<array> h_mid;
  std::optional<array> h2_out;

  void reset_locked() {
    sorted_tok_slot.reset();
    tiles.reset();
    plan.reset();
    h_mid.reset();
    h2_out.reset();
    cap_r = 0;
    cap_i = 0;
    cap_d = 0;
  }

  void ensure_locked(
      uint32_t need_r,
      uint32_t need_i,
      uint32_t need_d,
      cu::CommandEncoder& encoder) {
    if (sorted_tok_slot && tiles && plan && h_mid && h2_out &&
        need_r <= cap_r && need_i <= cap_i && need_d <= cap_d) {
      return;
    }
    const uint32_t br =
        std::max(cap_r, std::max(64u, ((need_r + 63u) / 64u) * 64u));
    const uint32_t bi = std::max(cap_i, need_i);
    const uint32_t bd = std::max(cap_d, need_d);

    auto f_sts = alloc_persistent({static_cast<int>(br)}, uint32, encoder);
    auto f_tiles =
        alloc_persistent({static_cast<int>(br * 4u)}, uint32, encoder);
    auto f_plan = alloc_persistent({4}, uint32, encoder);
    auto f_mid = alloc_persistent(
        {static_cast<int>(br), static_cast<int>(bi)}, bfloat16, encoder);
    auto f_h2 = alloc_persistent(
        {static_cast<int>(br), static_cast<int>(bd)}, bfloat16, encoder);

    retire_opt(sorted_tok_slot, encoder);
    retire_opt(tiles, encoder);
    retire_opt(plan, encoder);
    retire_opt(h_mid, encoder);
    retire_opt(h2_out, encoder);

    sorted_tok_slot = std::move(f_sts);
    tiles = std::move(f_tiles);
    plan = std::move(f_plan);
    h_mid = std::move(f_mid);
    h2_out = std::move(f_h2);
    cap_r = br;
    cap_i = bi;
    cap_d = bd;
  }
};

NemochonkMoeGroupedWorkspace& get_grouped_workspace(int dev, int stream_idx) {
  static auto* map_mu = new std::mutex();
  static auto* map =
      new std::unordered_map<uint64_t, NemochonkMoeGroupedWorkspace>();
  static const bool registered = []() {
    mlx_cuda_register_workspace_cleaner([]() {
      std::vector<NemochonkMoeGroupedWorkspace*> entries;
      {
        std::lock_guard<std::mutex> lk(*map_mu);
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
  const uint64_t key =
      (static_cast<uint64_t>(static_cast<uint32_t>(dev)) << 32) |
      static_cast<uint32_t>(stream_idx);
  std::lock_guard<std::mutex> lk(*map_mu);
  return map->try_emplace(key).first->second;
}

struct NemochonkMoePrefillWorkspace {
  std::mutex mu;
  uint64_t use_gen = 0;
  uint32_t cap_r = 0;
  uint32_t cap_i = 0;
  uint32_t cap_d = 0;
  std::optional<array> sorted_tok_slot;
  std::optional<array> route_to_sorted;
  std::optional<array> tiles;
  std::optional<array> plan;
  std::optional<array> h_mid_sorted;
  std::optional<array> h2_sorted;

  size_t allocated_bytes_locked() const noexcept {
    size_t total = 0;
    if (sorted_tok_slot) total += sorted_tok_slot->nbytes();
    if (route_to_sorted) total += route_to_sorted->nbytes();
    if (tiles) total += tiles->nbytes();
    if (plan) total += plan->nbytes();
    if (h_mid_sorted) total += h_mid_sorted->nbytes();
    if (h2_sorted) total += h2_sorted->nbytes();
    return total;
  }

  void reset_locked() {
    sorted_tok_slot.reset();
    route_to_sorted.reset();
    tiles.reset();
    plan.reset();
    h_mid_sorted.reset();
    h2_sorted.reset();
    cap_r = 0;
    cap_i = 0;
    cap_d = 0;
  }

  void ensure_locked(
      uint32_t need_r,
      uint32_t need_i,
      uint32_t need_d,
      cu::CommandEncoder& encoder) {
    if (sorted_tok_slot && route_to_sorted && tiles && plan && h_mid_sorted &&
        h2_sorted && need_r <= cap_r && need_i <= cap_i && need_d <= cap_d) {
      return;
    }
    const uint32_t bucket = (need_r <= 2048u)
        ? std::max(256u, ((need_r + 255u) / 256u) * 256u)
        : (((need_r + 2047u) / 2048u) * 2048u);
    const uint32_t br = std::max(cap_r, bucket);
    const uint32_t bi = std::max(cap_i, need_i);
    const uint32_t bd = std::max(cap_d, need_d);

    auto f_sts = alloc_persistent({static_cast<int>(br)}, uint32, encoder);
    auto f_r2s = alloc_persistent({static_cast<int>(br)}, uint32, encoder);
    auto f_tiles =
        alloc_persistent({static_cast<int>(br * 4u)}, uint32, encoder);
    auto f_plan = alloc_persistent({4}, uint32, encoder);
    auto f_mid = alloc_persistent(
        {static_cast<int>(br), static_cast<int>(bi)}, bfloat16, encoder);
    auto f_h2 = alloc_persistent(
        {static_cast<int>(br), static_cast<int>(bd)}, bfloat16, encoder);

    retire_opt(sorted_tok_slot, encoder);
    retire_opt(route_to_sorted, encoder);
    retire_opt(tiles, encoder);
    retire_opt(plan, encoder);
    retire_opt(h_mid_sorted, encoder);
    retire_opt(h2_sorted, encoder);

    sorted_tok_slot = std::move(f_sts);
    route_to_sorted = std::move(f_r2s);
    tiles = std::move(f_tiles);
    plan = std::move(f_plan);
    h_mid_sorted = std::move(f_mid);
    h2_sorted = std::move(f_h2);
    cap_r = br;
    cap_i = bi;
    cap_d = bd;
  }
};

NemochonkMoePrefillWorkspace& get_prefill_workspace(int dev, int stream_idx) {
  static auto* map_mu = new std::mutex();
  static auto* map =
      new std::unordered_map<uint64_t, NemochonkMoePrefillWorkspace>();
  static const bool registered = []() {
    mlx_cuda_register_workspace_cleaner([]() {
      std::vector<NemochonkMoePrefillWorkspace*> entries;
      {
        std::lock_guard<std::mutex> lk(*map_mu);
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
  const uint64_t key =
      (static_cast<uint64_t>(static_cast<uint32_t>(dev)) << 32) |
      static_cast<uint32_t>(stream_idx);
  std::lock_guard<std::mutex> lk(*map_mu);
  return map->try_emplace(key).first->second;
}

// ============================================================================
// 1. ClampedReLU2 Primitive
// ============================================================================

class NemochonkClampedRelu2Cuda final : public UnaryPrimitive {
 public:
  NemochonkClampedRelu2Cuda(Stream s, float scale, bool round_tanh_bf16)
      : UnaryPrimitive(s), scale_(scale), round_tanh_bf16_(round_tanh_bf16) {}

  DEFINE_NAME(NemochonkClampedRelu2Cuda)

  bool is_equivalent(const Primitive& other) const override {
    const auto* rhs = dynamic_cast<const NemochonkClampedRelu2Cuda*>(&other);
    return rhs && rhs->scale_ == scale_ &&
        rhs->round_tanh_bf16_ == round_tanh_bf16_;
  }

  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    return {inputs[0].shape()};
  }

  void eval_cpu(const std::vector<array>&, array&) override {
    throw std::runtime_error("NemochonkClampedRelu2Cuda requires CUDA");
  }

  void eval_gpu(const std::vector<array>& inputs, array& out) override {
    auto& encoder = cu::get_command_encoder(stream());
    array x =
        cu::ensure_row_contiguous_aligned<16>(inputs[0], stream(), encoder);
    out.set_data(cu::malloc_async(out.nbytes(), encoder));

    const uint32_t count = static_cast<uint32_t>(x.size());
    if (count == 0u) {
      return;
    }

    uint32_t flags = 0u;
    if (round_tanh_bf16_) flags |= (1u << 0u);
    if (x.dtype() == float32) flags |= (1u << 1u);

    encoder.set_input_array(x);
    encoder.set_output_array(out);

    auto fn = moe_kernel(encoder.device(), "nc_clamped_relu2_kernel");
    cu::KernelArgs args;
    args.append(x);
    args.append(out);
    args.append<uint32_t>(count);
    args.append<float>(scale_);
    args.append<uint32_t>(flags);

    const uint32_t vec_threads = (count + 3u) / 4u;
    const uint32_t blocks = (vec_threads + 255u) / 256u;
    encoder.add_kernel_node_raw(
        fn, dim3(blocks, 1, 1), dim3(256, 1, 1), {}, 0, args.args());
  }

 private:
  float scale_;
  bool round_tanh_bf16_;
};

// ============================================================================
// 2. MoE Router Primitive
// ============================================================================

class NemochonkMoeRouterCuda final : public Primitive {
 public:
  NemochonkMoeRouterCuda(
      Stream s,
      uint32_t top_k,
      float routed_scale,
      bool bias_in_logit_space,
      bool has_bias)
      : Primitive(s),
        top_k_(top_k),
        routed_scale_(routed_scale),
        bias_in_logit_space_(bias_in_logit_space),
        has_bias_(has_bias) {}

  DEFINE_NAME(NemochonkMoeRouterCuda)

  bool is_equivalent(const Primitive& other) const override {
    const auto* rhs = dynamic_cast<const NemochonkMoeRouterCuda*>(&other);
    return rhs && rhs->top_k_ == top_k_ && rhs->routed_scale_ == routed_scale_ &&
        rhs->bias_in_logit_space_ == bias_in_logit_space_ &&
        rhs->has_bias_ == has_bias_;
  }

  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    const int T = inputs[0].shape(0);
    const int K = static_cast<int>(top_k_);
    return {Shape{T, K}, Shape{T, K}};
  }

  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error("NemochonkMoeRouterCuda requires CUDA");
  }

  void eval_gpu(
      const std::vector<array>& inputs,
      std::vector<array>& outputs) override {
    auto& encoder = cu::get_command_encoder(stream());
    array logits =
        cu::ensure_row_contiguous_aligned<4>(inputs[0], stream(), encoder);
    std::optional<array> bias;
    if (has_bias_) {
      bias.emplace(
          cu::ensure_row_contiguous_aligned<4>(inputs[1], stream(), encoder));
    }

    array& out_indices = outputs[0];
    array& out_weights = outputs[1];
    out_indices.set_data(cu::malloc_async(out_indices.nbytes(), encoder));
    out_weights.set_data(cu::malloc_async(out_weights.nbytes(), encoder));

    const uint32_t T = static_cast<uint32_t>(logits.shape(0));
    const uint32_t E = static_cast<uint32_t>(logits.shape(1));
    uint32_t flags = 0u;
    if (bias_in_logit_space_) flags |= (1u << 0u);
    if (logits.dtype() == float32) flags |= (1u << 1u);
    if (has_bias_) flags |= (1u << 2u);
    if (has_bias_ && bias->dtype() == float32) flags |= (1u << 3u);

    const CUdeviceptr bias_ptr =
        has_bias_ ? reinterpret_cast<CUdeviceptr>(gpu_ptr<void>(*bias)) : 0u;

    encoder.set_input_array(logits);
    if (has_bias_) encoder.set_input_array(*bias);
    encoder.set_output_array(out_indices);
    encoder.set_output_array(out_weights);

    cu::KernelArgs args;
    args.append(logits);
    args.append<CUdeviceptr>(bias_ptr);
    args.append(out_indices);
    args.append(out_weights);
    args.append<uint32_t>(T);
    args.append<uint32_t>(E);
    args.append<uint32_t>(top_k_);
    args.append<float>(routed_scale_);
    args.append<uint32_t>(flags);

    if (E <= 512u) {
      auto fn = moe_kernel(encoder.device(), "nc_moe_router_warp_kernel");
      ensure_smem_carveout(fn, 0);
      const uint32_t warps_per_cta = std::min<uint32_t>(T, 8u);
      const uint32_t blocks = (T + warps_per_cta - 1u) / warps_per_cta;
      encoder.add_kernel_node_raw(
          fn,
          dim3(blocks, 1, 1),
          dim3(warps_per_cta * 32u, 1, 1),
          {},
          0,
          args.args());
    } else {
      auto fn = moe_kernel(encoder.device(), "nc_moe_router_kernel");
      encoder.add_kernel_node_raw(
          fn, dim3(T, 1, 1), dim3(256, 1, 1), {}, 0, args.args());
    }
  }

 private:
  uint32_t top_k_;
  float routed_scale_;
  bool bias_in_logit_space_;
  bool has_bias_;
};

// ============================================================================
// 3. MXFP4 LatentMoE Primitive (Regime A, Regime B, Regime C, Fallback)
// ============================================================================

class NemochonkMxfp4MoeCuda final : public UnaryPrimitive {
 public:
  NemochonkMxfp4MoeCuda(
      Stream s,
      float clamp_scale,
      float norm_eps,
      bool round_tanh_bf16,
      bool force_prefill)
      : UnaryPrimitive(s),
        clamp_scale_(clamp_scale),
        norm_eps_(norm_eps),
        round_tanh_bf16_(round_tanh_bf16),
        force_prefill_(force_prefill) {}

  DEFINE_NAME(NemochonkMxfp4MoeCuda)

  bool is_equivalent(const Primitive& other) const override {
    const auto* rhs = dynamic_cast<const NemochonkMxfp4MoeCuda*>(&other);
    return rhs && rhs->clamp_scale_ == clamp_scale_ &&
        rhs->norm_eps_ == norm_eps_ &&
        rhs->round_tanh_bf16_ == round_tanh_bf16_ &&
        rhs->force_prefill_ == force_prefill_;
  }

  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    return {inputs[0].shape()};
  }

  void eval_cpu(const std::vector<array>&, array&) override {
    throw std::runtime_error("NemochonkMxfp4MoeCuda requires CUDA");
  }

  void eval_gpu(const std::vector<array>& inputs, array& out) override {
    auto& encoder = cu::get_command_encoder(stream());

    // inputs: [z_in, w1_q, w1_s, w2_q, w2_s, indices, weights, norm_w]
    array z_in =
        cu::ensure_row_contiguous_aligned<16>(inputs[0], stream(), encoder);
    array w1_q =
        cu::ensure_row_contiguous_aligned<16>(inputs[1], stream(), encoder);
    array w1_s =
        cu::ensure_row_contiguous_aligned<4>(inputs[2], stream(), encoder);
    array w2_q =
        cu::ensure_row_contiguous_aligned<16>(inputs[3], stream(), encoder);
    array w2_s =
        cu::ensure_row_contiguous_aligned<4>(inputs[4], stream(), encoder);
    array indices =
        cu::ensure_row_contiguous_aligned<4>(inputs[5], stream(), encoder);
    array weights =
        cu::ensure_row_contiguous_aligned<4>(inputs[6], stream(), encoder);
    array norm_w =
        cu::ensure_row_contiguous_aligned<16>(inputs[7], stream(), encoder);

    out.set_data(cu::malloc_async(out.nbytes(), encoder));

    const uint32_t T = static_cast<uint32_t>(z_in.shape(0));
    const uint32_t D_lat = static_cast<uint32_t>(z_in.shape(1));
    const uint32_t E = static_cast<uint32_t>(w1_q.shape(0));
    const uint32_t I_exp = static_cast<uint32_t>(w1_q.shape(1));
    const uint32_t top_k = static_cast<uint32_t>(indices.shape(1));

    uint32_t flags = 0u;
    if (round_tanh_bf16_) flags |= (1u << 0u);
    if (norm_w.dtype() == float32) flags |= (1u << 1u);
    if (weights.dtype() == bfloat16) flags |= (1u << 2u);

    auto& dev = encoder.device();
    const int cuda_dev = dev.cuda_device();
    const bool prefill_aligned =
        ((D_lat & 63u) == 0u) && ((I_exp & 63u) == 0u) &&
        (E <= kMaxGroupedExperts) &&
        (static_cast<uint64_t>(T) * static_cast<uint64_t>(top_k) <=
         0x0FFFFFFFull);

    // ========================================================================
    // REGIME C: Prefill & Batched Verify (explicit mxfp4_moe_prefill, or T >= 12)
    //   4 launches, 0 CPU sync, 2-stage cp.async BF16-TC MMA + cold GEMV!
    // ========================================================================
    if ((force_prefill_ || T >= kRegimeCPrefillMinT) && prefill_aligned) {
      const uint32_t total_routes = T * top_k;
      const bool use_bm64 = (total_routes / E) >= 20u;
      const uint32_t tile_bm = use_bm64 ? 64u : 32u;
      const int mma_threads = use_bm64 ? 256 : 128;

      auto& ws = get_prefill_workspace(cuda_dev, stream().index);
      uint64_t my_gen = 0;
      size_t total_bytes = 0;
      std::optional<array> sts_ref, r2s_ref, tiles_ref, plan_ref, mid_ref,
          h2_ref;
      {
        std::lock_guard<std::mutex> lk(ws.mu);
        ws.ensure_locked(total_routes, I_exp, D_lat, encoder);
        my_gen = ++ws.use_gen;
        total_bytes = ws.allocated_bytes_locked();
        sts_ref = ws.sorted_tok_slot;
        r2s_ref = ws.route_to_sorted;
        tiles_ref = ws.tiles;
        plan_ref = ws.plan;
        mid_ref = ws.h_mid_sorted;
        h2_ref = ws.h2_sorted;
      }

      const array& sorted_tok_slot = *sts_ref;
      const array& route_to_sorted = *r2s_ref;
      const array& tiles = *tiles_ref;
      const array& plan = *plan_ref;
      const array& h_mid_sorted = *mid_ref;
      const array& h2_sorted = *h2_ref;
      encoder.add_temporary(sorted_tok_slot);
      encoder.add_temporary(route_to_sorted);
      encoder.add_temporary(tiles);
      encoder.add_temporary(plan);
      encoder.add_temporary(h_mid_sorted);
      encoder.add_temporary(h2_sorted);
      schedule_idle_release(ws, my_gen, total_bytes, encoder);

      const uint64_t max_tiles = std::min<uint64_t>(
          total_routes, static_cast<uint64_t>(E) + total_routes / tile_bm);

      // Stage 1: GPU counting sort + inverse map + tile plan (0 CPU sync)
      {
        encoder.set_input_array(indices);
        encoder.set_output_array(sorted_tok_slot);
        encoder.set_output_array(route_to_sorted);
        encoder.set_output_array(tiles);
        encoder.set_output_array(plan);

        auto fn = moe_kernel(dev, "nc_moe_plan");
        cu::KernelArgs args;
        args.append(indices);
        args.append(sorted_tok_slot);
        args.append(route_to_sorted);
        args.append(tiles);
        args.append(plan);
        args.append<uint32_t>(total_routes);
        args.append<uint32_t>(E);
        args.append<uint32_t>(tile_bm);
        args.append<uint32_t>(1u);
        encoder.add_kernel_node_raw(
            fn, dim3(1, 1, 1), dim3(256, 1, 1), {}, 0, args.args());
      }

      // Stage 2: Persistent BF16-TC MMA grouped w1 + fused ClampedReLU2
      {
        encoder.set_input_array(z_in);
        encoder.set_input_array(w1_q);
        encoder.set_input_array(w1_s);
        encoder.set_input_array(sorted_tok_slot);
        encoder.set_input_array(tiles);
        encoder.set_input_array(plan);
        encoder.set_output_array(h_mid_sorted);

        const char* entry = use_bm64 ? "nc_mxfp4_moe_prefill_mma<64, true>"
                                     : "nc_mxfp4_moe_prefill_mma<32, true>";
        auto fn = moe_kernel(dev, entry);
        ensure_smem_carveout(fn, 100);
        const int max_units = static_cast<int>(std::min<uint64_t>(
            max_tiles * static_cast<uint64_t>(I_exp >> 6u),
            static_cast<uint64_t>(std::numeric_limits<int>::max())));
        const uint32_t gx =
            persistent_grid(fn, cuda_dev, max_units, mma_threads);
        cu::KernelArgs args;
        args.append(z_in);
        args.append(w1_q);
        args.append(w1_s);
        args.append(sorted_tok_slot);
        args.append(tiles);
        args.append(plan);
        args.append(h_mid_sorted);
        args.append<uint32_t>(D_lat);
        args.append<uint32_t>(I_exp);
        args.append<uint32_t>(top_k);
        args.append<float>(clamp_scale_);
        args.append<uint32_t>(flags);
        encoder.add_kernel_node_raw(
            fn, dim3(gx, 1, 1), dim3(static_cast<uint32_t>(mma_threads), 1, 1),
            {}, 0, args.args());
      }

      // Stage 3: Persistent BF16-TC MMA grouped w2
      {
        encoder.set_input_array(h_mid_sorted);
        encoder.set_input_array(w2_q);
        encoder.set_input_array(w2_s);
        encoder.set_input_array(sorted_tok_slot);
        encoder.set_input_array(tiles);
        encoder.set_input_array(plan);
        encoder.set_output_array(h2_sorted);

        const char* entry = use_bm64 ? "nc_mxfp4_moe_prefill_mma<64, false>"
                                     : "nc_mxfp4_moe_prefill_mma<32, false>";
        auto fn = moe_kernel(dev, entry);
        ensure_smem_carveout(fn, 100);
        const int max_units = static_cast<int>(std::min<uint64_t>(
            max_tiles * static_cast<uint64_t>(D_lat >> 6u),
            static_cast<uint64_t>(std::numeric_limits<int>::max())));
        const uint32_t gx =
            persistent_grid(fn, cuda_dev, max_units, mma_threads);
        cu::KernelArgs args;
        args.append(h_mid_sorted);
        args.append(w2_q);
        args.append(w2_s);
        args.append(sorted_tok_slot);
        args.append(tiles);
        args.append(plan);
        args.append(h2_sorted);
        args.append<uint32_t>(I_exp);
        args.append<uint32_t>(D_lat);
        args.append<uint32_t>(top_k);
        args.append<float>(0.0f);
        args.append<uint32_t>(flags);
        encoder.add_kernel_node_raw(
            fn, dim3(gx, 1, 1), dim3(static_cast<uint32_t>(mma_threads), 1, 1),
            {}, 0, args.args());
      }

      // Stage 4: Direct sorted gather + weighted combine + latent RMSNorm
      {
        encoder.set_input_array(h2_sorted);
        encoder.set_input_array(route_to_sorted);
        encoder.set_input_array(weights);
        encoder.set_input_array(norm_w);
        encoder.set_output_array(out);
        // Workspace CUDA Graph dependency barriers
        encoder.set_output_array(sorted_tok_slot);
        encoder.set_output_array(route_to_sorted);
        encoder.set_output_array(tiles);
        encoder.set_output_array(plan);
        encoder.set_output_array(h_mid_sorted);
        encoder.set_output_array(h2_sorted);

        auto fn = moe_kernel(dev, "nc_mxfp4_moe_combine_norm_sorted");
        ensure_smem_carveout(fn, 0);
        cu::KernelArgs args;
        args.append(h2_sorted);
        args.append(route_to_sorted);
        args.append(weights);
        args.append(norm_w);
        args.append(out);
        args.append<uint32_t>(T);
        args.append<uint32_t>(D_lat);
        args.append<uint32_t>(top_k);
        args.append<float>(norm_eps_);
        args.append<uint32_t>(flags);
        const uint32_t d4 = D_lat >> 2u;
        const uint32_t combine_threads =
            (d4 == 0u) ? 32u : std::min<uint32_t>(256u, ((d4 + 31u) & ~31u));
        encoder.add_kernel_node_raw(
            fn, dim3(T, 1, 1), dim3(combine_threads, 1, 1), {}, 0, args.args());
      }
      return;
    }

    // ========================================================================
    // REGIME A: T == 1 AR Decode (2 launches total, fused atomic-arrive norm!)
    // ========================================================================
    if (T == 1u && top_k <= 32u) {
      const uint32_t num_tgs = D_lat >> 2u;
      auto& ws = get_t1_workspace(cuda_dev, stream().index);
      std::optional<array> h_ref, z_ref, sq_ref, dc_ref;
      {
        std::lock_guard<std::mutex> lk(ws.mu);
        ws.ensure_locked(
            static_cast<size_t>(top_k) * static_cast<size_t>(I_exp),
            static_cast<size_t>(D_lat),
            static_cast<size_t>(num_tgs),
            encoder);
        ++ws.use_gen;
        h_ref = ws.h_mid;
        z_ref = ws.z_comb;
        sq_ref = ws.tg_sq_buf;
        dc_ref = ws.done_cnt;
      }

      const array& h_mid = *h_ref;
      const array& z_comb = *z_ref;
      const array& tg_sq_buf = *sq_ref;
      const array& done_cnt = *dc_ref;
      encoder.add_temporary(h_mid);
      encoder.add_temporary(z_comb);
      encoder.add_temporary(tg_sq_buf);
      encoder.add_temporary(done_cnt);

      // Launch 1: 4-row-parallel MXFP4 w1 + ClampedReLU2 (resets done_cnt[0] = 0)
      {
        encoder.set_input_array(z_in);
        encoder.set_input_array(w1_q);
        encoder.set_input_array(w1_s);
        encoder.set_input_array(indices);
        encoder.set_output_array(h_mid);
        encoder.set_output_array(done_cnt);

        auto fn = moe_kernel(dev, "nc_mxfp4_moe_w1_act_r4");
        ensure_smem_carveout(fn, 0);
        const uint32_t flags_t1 = flags | (1u << 4u);
        cu::KernelArgs args;
        args.append(z_in);
        args.append(w1_q);
        args.append(w1_s);
        args.append(indices);
        args.append(h_mid);
        args.append(done_cnt);
        args.append<uint32_t>(1u);
        args.append<uint32_t>(E);
        args.append<uint32_t>(D_lat);
        args.append<uint32_t>(I_exp);
        args.append<uint32_t>(top_k);
        args.append<float>(clamp_scale_);
        args.append<uint32_t>(flags_t1);
        encoder.add_kernel_node_raw(
            fn, dim3((I_exp + 63u) / 64u, top_k, 1u), dim3(32, 4, 1), {}, 0,
            args.args());
      }

      // Launch 2: NUM_WARPS x 4-row MXFP4 w2 + combine + fused last-CTA RMSNorm
      {
        encoder.set_input_array(h_mid);
        encoder.set_input_array(w2_q);
        encoder.set_input_array(w2_s);
        encoder.set_input_array(indices);
        encoder.set_input_array(weights);
        encoder.set_input_array(norm_w);
        encoder.set_input_array(done_cnt);
        encoder.set_output_array(out);
        // Workspace CUDA Graph dependency barriers
        encoder.set_output_array(h_mid);
        encoder.set_output_array(z_comb);
        encoder.set_output_array(tg_sq_buf);
        encoder.set_output_array(done_cnt);

        const bool use_5warps = (top_k % 5u == 0u) && (top_k % 4u != 0u);
        const uint32_t num_warps = use_5warps ? 5u : 4u;
        const char* entry = use_5warps
            ? "nc_mxfp4_moe_w2_combine_norm_t1<5>"
            : "nc_mxfp4_moe_w2_combine_norm_t1<4>";
        auto fn = moe_kernel(dev, entry);
        ensure_smem_carveout(fn, 0);
        cu::KernelArgs args;
        args.append(h_mid);
        args.append(w2_q);
        args.append(w2_s);
        args.append(indices);
        args.append(weights);
        args.append(norm_w);
        args.append(z_comb);
        args.append(tg_sq_buf);
        args.append(done_cnt);
        args.append(out);
        args.append<uint32_t>(E);
        args.append<uint32_t>(D_lat);
        args.append<uint32_t>(I_exp);
        args.append<uint32_t>(top_k);
        args.append<float>(norm_eps_);
        args.append<uint32_t>(flags);
        encoder.add_kernel_node_raw(
            fn, dim3(num_tgs, 1, 1), dim3(32, num_warps, 1), {}, 0,
            args.args());
      }
      return;
    }

    // ========================================================================
    // REGIME B: T == 2..=11 (or non-64-aligned T <= 24) Batched Decode / Verify
    // ========================================================================
    if (T >= 2u && T <= kRegimeBMaxT && E <= kMaxGroupedExperts) {
      const uint32_t total_routes = T * top_k;
      auto& ws = get_grouped_workspace(cuda_dev, stream().index);
      std::optional<array> sts_ref, tiles_ref, plan_ref, mid_ref, h2_ref;
      {
        std::lock_guard<std::mutex> lk(ws.mu);
        ws.ensure_locked(total_routes, I_exp, D_lat, encoder);
        ++ws.use_gen;
        sts_ref = ws.sorted_tok_slot;
        tiles_ref = ws.tiles;
        plan_ref = ws.plan;
        mid_ref = ws.h_mid;
        h2_ref = ws.h2_out;
      }

      const array& sorted_tok_slot = *sts_ref;
      const array& tiles = *tiles_ref;
      const array& plan = *plan_ref;
      const array& h_mid = *mid_ref;
      const array& h2_out = *h2_ref;
      encoder.add_temporary(sorted_tok_slot);
      encoder.add_temporary(tiles);
      encoder.add_temporary(plan);
      encoder.add_temporary(h_mid);
      encoder.add_temporary(h2_out);

      const uint64_t max_tiles = std::min<uint64_t>(
          total_routes, static_cast<uint64_t>(E) + total_routes / 8u);

      // Stage 1: GPU counting sort + MAX_TILE=8 tile plan
      {
        encoder.set_input_array(indices);
        encoder.set_output_array(sorted_tok_slot);
        encoder.set_output_array(tiles);
        encoder.set_output_array(plan);

        auto fn = moe_kernel(dev, "nc_moe_plan");
        cu::KernelArgs args;
        args.append(indices);
        args.append(sorted_tok_slot);
        args.append<CUdeviceptr>(0u);
        args.append(tiles);
        args.append(plan);
        args.append<uint32_t>(total_routes);
        args.append<uint32_t>(E);
        args.append<uint32_t>(8u);
        args.append<uint32_t>(0u);
        encoder.add_kernel_node_raw(
            fn, dim3(1, 1, 1), dim3(256, 1, 1), {}, 0, args.args());
      }

      // Stage 2: Persistent grouped MXFP4 w1 + ClampedReLU2
      {
        encoder.set_input_array(z_in);
        encoder.set_input_array(w1_q);
        encoder.set_input_array(w1_s);
        encoder.set_input_array(sorted_tok_slot);
        encoder.set_input_array(tiles);
        encoder.set_input_array(plan);
        encoder.set_output_array(h_mid);

        auto fn = moe_kernel(dev, "nc_mxfp4_moe_grouped_w1_act");
        ensure_smem_carveout(fn, 0);
        const uint32_t n_blocks = (I_exp + 63u) >> 6u;
        const int max_units = static_cast<int>(std::min<uint64_t>(
            max_tiles * n_blocks,
            static_cast<uint64_t>(std::numeric_limits<int>::max())));
        const uint32_t gx = persistent_grid(fn, cuda_dev, max_units, 128);
        cu::KernelArgs args;
        args.append(z_in);
        args.append(w1_q);
        args.append(w1_s);
        args.append(sorted_tok_slot);
        args.append(tiles);
        args.append(plan);
        args.append(h_mid);
        args.append<uint32_t>(D_lat);
        args.append<uint32_t>(I_exp);
        args.append<uint32_t>(top_k);
        args.append<float>(clamp_scale_);
        args.append<uint32_t>(flags);
        encoder.add_kernel_node_raw(
            fn, dim3(gx, 1, 1), dim3(32, 4, 1), {}, 0, args.args());
      }

      // Stage 3: Persistent grouped MXFP4 w2
      {
        encoder.set_input_array(h_mid);
        encoder.set_input_array(w2_q);
        encoder.set_input_array(w2_s);
        encoder.set_input_array(sorted_tok_slot);
        encoder.set_input_array(tiles);
        encoder.set_input_array(plan);
        encoder.set_output_array(h2_out);

        auto fn = moe_kernel(dev, "nc_mxfp4_moe_grouped_w2");
        ensure_smem_carveout(fn, 0);
        const uint32_t n_blocks = (D_lat + 15u) >> 4u;
        const int max_units = static_cast<int>(std::min<uint64_t>(
            max_tiles * n_blocks,
            static_cast<uint64_t>(std::numeric_limits<int>::max())));
        const uint32_t gx = persistent_grid(fn, cuda_dev, max_units, 128);
        cu::KernelArgs args;
        args.append(h_mid);
        args.append(w2_q);
        args.append(w2_s);
        args.append(sorted_tok_slot);
        args.append(tiles);
        args.append(plan);
        args.append(h2_out);
        args.append<uint32_t>(D_lat);
        args.append<uint32_t>(I_exp);
        encoder.add_kernel_node_raw(
            fn, dim3(gx, 1, 1), dim3(32, 4, 1), {}, 0, args.args());
      }

      // Stage 4: Fused deterministic weighted combine + latent RMSNorm
      {
        encoder.set_input_array(h2_out);
        encoder.set_input_array(indices);
        encoder.set_input_array(weights);
        encoder.set_input_array(norm_w);
        encoder.set_output_array(out);
        // Workspace CUDA Graph dependency barriers
        encoder.set_output_array(sorted_tok_slot);
        encoder.set_output_array(tiles);
        encoder.set_output_array(plan);
        encoder.set_output_array(h_mid);
        encoder.set_output_array(h2_out);

        auto fn = moe_kernel(dev, "nc_mxfp4_moe_combine_norm");
        ensure_smem_carveout(fn, 0);
        cu::KernelArgs args;
        args.append(h2_out);
        args.append(indices);
        args.append(weights);
        args.append(norm_w);
        args.append(out);
        args.append<uint32_t>(T);
        args.append<uint32_t>(E);
        args.append<uint32_t>(D_lat);
        args.append<uint32_t>(top_k);
        args.append<float>(norm_eps_);
        args.append<uint32_t>(flags);
        const uint32_t d4 = D_lat >> 2u;
        const uint32_t combine_threads =
            (d4 == 0u) ? 32u : std::min<uint32_t>(256u, ((d4 + 31u) & ~31u));
        encoder.add_kernel_node_raw(
            fn, dim3(T, 1, 1), dim3(combine_threads, 1, 1), {}, 0, args.args());
      }
      return;
    }

    // ========================================================================
    // FALLBACK: General 3-launch path (top_k > 32, E > 2048, or non-64 dims)
    // ========================================================================
    array h_mid = alloc_temp(
        {static_cast<int>(T), static_cast<int>(top_k), static_cast<int>(I_exp)},
        bfloat16, encoder);
    array z_comb = alloc_temp(
        {static_cast<int>(T), static_cast<int>(D_lat)}, bfloat16, encoder);

    // Fallback 1: w1 + ClampedReLU2
    {
      encoder.set_input_array(z_in);
      encoder.set_input_array(w1_q);
      encoder.set_input_array(w1_s);
      encoder.set_input_array(indices);
      encoder.set_output_array(h_mid);

      auto fn = moe_kernel(dev, "nc_mxfp4_moe_w1_act_r4");
      ensure_smem_carveout(fn, 0);
      cu::KernelArgs args;
      args.append(z_in);
      args.append(w1_q);
      args.append(w1_s);
      args.append(indices);
      args.append(h_mid);
      args.append<CUdeviceptr>(0u);
      args.append<uint32_t>(T);
      args.append<uint32_t>(E);
      args.append<uint32_t>(D_lat);
      args.append<uint32_t>(I_exp);
      args.append<uint32_t>(top_k);
      args.append<float>(clamp_scale_);
      args.append<uint32_t>(flags);
      encoder.add_kernel_node_raw(
          fn, dim3((I_exp + 63u) / 64u, top_k, T), dim3(32, 4, 1), {}, 0,
          args.args());
    }

    // Fallback 2: w2 + weighted BF16 combine
    {
      encoder.set_input_array(h_mid);
      encoder.set_input_array(w2_q);
      encoder.set_input_array(w2_s);
      encoder.set_input_array(indices);
      encoder.set_input_array(weights);
      encoder.set_output_array(z_comb);

      auto fn = moe_kernel(dev, "nc_mxfp4_moe_w2_combine");
      ensure_smem_carveout(fn, 0);
      cu::KernelArgs args;
      args.append(h_mid);
      args.append(w2_q);
      args.append(w2_s);
      args.append(indices);
      args.append(weights);
      args.append(z_comb);
      args.append<uint32_t>(T);
      args.append<uint32_t>(E);
      args.append<uint32_t>(D_lat);
      args.append<uint32_t>(I_exp);
      args.append<uint32_t>(top_k);
      args.append<uint32_t>(flags);
      encoder.add_kernel_node_raw(
          fn, dim3((D_lat + 3u) / 4u, T, 1), dim3(32, 4, 1), {}, 0,
          args.args());
    }

    // Fallback 3: Latent RMSNorm
    {
      encoder.set_input_array(z_comb);
      encoder.set_input_array(norm_w);
      encoder.set_output_array(out);

      auto fn = moe_kernel(dev, "nc_mxfp4_moe_norm");
      cu::KernelArgs args;
      args.append(z_comb);
      args.append(norm_w);
      args.append(out);
      args.append<uint32_t>(T);
      args.append<uint32_t>(D_lat);
      args.append<float>(norm_eps_);
      args.append<uint32_t>(flags);
      encoder.add_kernel_node_raw(
          fn, dim3(T, 1, 1), dim3(256, 1, 1), {}, 0, args.args());
    }
  }

 private:
  float clamp_scale_;
  float norm_eps_;
  bool round_tanh_bf16_;
  bool force_prefill_;
};

mlx_array* dispatch_mxfp4_moe(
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
    bool round_tanh_bf16,
    bool prefill_only,
    const char* fn_name) {
  try {
    if (!cuda_gpu_active() || !z_in || !w1_q || !w1_s || !w2_q || !w2_s ||
        !indices || !weights || !norm_w || !std::isfinite(clamp_scale) ||
        clamp_scale <= 0.0f || !std::isfinite(norm_eps) || norm_eps < 0.0f) {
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

    const int dim_align = prefill_only ? 64 : 32;
    if (z_a.ndim() != 2 || z_a.dtype() != bfloat16 || z_a.shape(0) < 1 ||
        z_a.shape(1) < dim_align || (z_a.shape(1) % dim_align) != 0 ||
        w1q_a.ndim() != 3 || w1q_a.dtype() != uint32 || w1s_a.ndim() != 3 ||
        w1s_a.dtype() != uint8 || w2q_a.ndim() != 3 ||
        w2q_a.dtype() != uint32 || w2s_a.ndim() != 3 ||
        w2s_a.dtype() != uint8 || idx_a.ndim() != 2 ||
        (idx_a.dtype() != uint32 && idx_a.dtype() != int32) ||
        wt_a.ndim() != 2 || !is_bf16_or_f32(wt_a.dtype()) ||
        !is_bf16_or_f32(nw_a.dtype())) {
      return nullptr;
    }

    const int T = z_a.shape(0);
    const int D_lat = z_a.shape(1);
    const int E = w1q_a.shape(0);
    const int I_exp = w1q_a.shape(1);
    const int top_k = idx_a.shape(1);

    if (E < 1 || I_exp < dim_align || (I_exp % dim_align) != 0 || top_k < 1 ||
        w1q_a.shape(2) != D_lat / 8 || w1s_a.shape(0) != E ||
        w1s_a.shape(1) != I_exp || w1s_a.shape(2) != D_lat / 32 ||
        w2q_a.shape(0) != E || w2q_a.shape(1) != D_lat ||
        w2q_a.shape(2) != I_exp / 8 || w2s_a.shape(0) != E ||
        w2s_a.shape(1) != D_lat || w2s_a.shape(2) != I_exp / 32 ||
        idx_a.shape(0) != T || wt_a.shape(0) != T || wt_a.shape(1) != top_k ||
        nw_a.size() != static_cast<size_t>(D_lat)) {
      return nullptr;
    }
    if (prefill_only &&
        (E > static_cast<int>(kMaxGroupedExperts) ||
         static_cast<uint64_t>(T) * static_cast<uint64_t>(top_k) >
             0x0FFFFFFFull)) {
      return nullptr;
    }

    if (idx_a.dtype() == int32) {
      idx_a = astype(idx_a, uint32);
    }

    auto stream = default_stream(Device::gpu);
    auto prim = std::make_shared<NemochonkMxfp4MoeCuda>(
        stream, clamp_scale, norm_eps, round_tanh_bf16, prefill_only);
    auto result = array(
        z_a.shape(),
        bfloat16,
        std::move(prim),
        {z_a, w1q_a, w1s_a, w2q_a, w2s_a, idx_a, wt_a, nw_a});
    return reinterpret_cast<mlx_array*>(new array(std::move(result)));
  } catch (const std::exception& e) {
    std::fprintf(stderr, "nemochonk_cuda::%s: %s\n", fn_name, e.what());
    return nullptr;
  } catch (...) {
    return nullptr;
  }
}

}  // namespace

// ============================================================================
// Public Entry Points (declared in cuda/nemochonk/common.h)
// ============================================================================

void precompile_moe_module(mlx::core::cu::Device& device) {
  (void)moe_kernel(device, "nc_clamped_relu2_kernel");
}

mlx_array* clamped_relu2(mlx_array* x, float scale, bool round_tanh_bf16) {
  try {
    if (!cuda_gpu_active() || !x || !std::isfinite(scale) || scale <= 0.0f) {
      return nullptr;
    }
    const auto& x_a = *reinterpret_cast<array*>(x);
    if (!is_bf16_or_f32(x_a.dtype()) ||
        x_a.size() > static_cast<size_t>(std::numeric_limits<uint32_t>::max())) {
      return nullptr;
    }
    auto stream = default_stream(Device::gpu);
    auto prim = std::make_shared<NemochonkClampedRelu2Cuda>(
        stream, scale, round_tanh_bf16);
    auto result = array(x_a.shape(), bfloat16, std::move(prim), {x_a});
    return reinterpret_cast<mlx_array*>(new array(std::move(result)));
  } catch (const std::exception& e) {
    std::fprintf(stderr, "nemochonk_cuda::clamped_relu2: %s\n", e.what());
    return nullptr;
  } catch (...) {
    return nullptr;
  }
}

bool moe_router(
    mlx_array* logits,
    mlx_array* bias,
    uint32_t top_k,
    float routed_scale,
    bool bias_in_logit_space,
    mlx_array** out_indices,
    mlx_array** out_weights) {
  if (!out_indices || !out_weights) {
    return false;
  }
  *out_indices = nullptr;
  *out_weights = nullptr;
  try {
    if (!cuda_gpu_active() || !logits || top_k < 1u ||
        top_k > kMaxRouterTopK || !std::isfinite(routed_scale)) {
      return false;
    }
    const auto& l_a = *reinterpret_cast<array*>(logits);
    if (l_a.ndim() != 2 || !is_bf16_or_f32(l_a.dtype()) || l_a.shape(0) < 1 ||
        l_a.shape(1) < static_cast<int>(top_k) ||
        l_a.shape(1) > static_cast<int>(kMaxRouterExperts)) {
      return false;
    }

    std::vector<array> in{l_a};
    const bool has_bias = (bias != nullptr);
    if (has_bias) {
      const auto& b_a = *reinterpret_cast<array*>(bias);
      if (!is_bf16_or_f32(b_a.dtype()) ||
          b_a.size() != static_cast<size_t>(l_a.shape(1))) {
        return false;
      }
      in.push_back(b_a);
    }

    auto stream = default_stream(Device::gpu);
    auto prim = std::make_shared<NemochonkMoeRouterCuda>(
        stream, top_k, routed_scale, bias_in_logit_space, has_bias);
    Shape out_s{l_a.shape(0), static_cast<int>(top_k)};
    auto res = array::make_arrays(
        {out_s, out_s}, {uint32, float32}, std::move(prim), std::move(in));
    auto oi = std::make_unique<array>(std::move(res[0]));
    auto ow = std::make_unique<array>(std::move(res[1]));
    *out_indices = reinterpret_cast<mlx_array*>(oi.release());
    *out_weights = reinterpret_cast<mlx_array*>(ow.release());
    return true;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "nemochonk_cuda::moe_router: %s\n", e.what());
    return false;
  } catch (...) {
    return false;
  }
}

mlx_array* mxfp4_moe_decode(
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
  return dispatch_mxfp4_moe(
      z_in,
      w1_q,
      w1_s,
      w2_q,
      w2_s,
      indices,
      weights,
      norm_w,
      clamp_scale,
      norm_eps,
      round_tanh_bf16,
      /*prefill_only=*/false,
      "mxfp4_moe_decode");
}

mlx_array* mxfp4_moe_grouped(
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
  return dispatch_mxfp4_moe(
      z_in,
      w1_q,
      w1_s,
      w2_q,
      w2_s,
      indices,
      weights,
      norm_w,
      clamp_scale,
      norm_eps,
      round_tanh_bf16,
      /*prefill_only=*/false,
      "mxfp4_moe_grouped");
}

mlx_array* mxfp4_moe_prefill(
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
  return dispatch_mxfp4_moe(
      z_in,
      w1_q,
      w1_s,
      w2_q,
      w2_s,
      indices,
      weights,
      norm_w,
      clamp_scale,
      norm_eps,
      round_tanh_bf16,
      /*prefill_only=*/true,
      "mxfp4_moe_prefill");
}

}  // namespace mlx_node::nemochonk_cuda

#endif  // MLX_NODE_CUDA_ENABLED
