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

#include "mlx/backend/common/utils.h"

#include <climits>
#include <cstdlib>
#include <deque>
#include <iostream>
#include <string>
#include <string_view>
#include <typeinfo>

namespace mlx_node::nemochonk_cuda {
namespace {

using mlx::core::array;
using mlx::core::Dtype;
using mlx::core::Primitive;
using mlx::core::Shape;
using mlx::core::Stream;
namespace cu = mlx::core::cu;

static const char kGdpSource[] =
#include "cuda/nemochonk/gdp.cu.inc"
    ;

bool gdp_disk_cache_enabled() {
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

CUfunction gdp_kernel(cu::Device& device, std::string_view entry) {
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
          "nemochonk_gdp_decode_vsplit4",
          "nemochonk_gdp_decode_lanes_vsplit4",
          "nemochonk_gdp_decode_lanes_fused",
          "nemochonk_gdp_decode_batch",
          "nemochonk_gdp_verify_deferred",
          "nemochonk_gdp_verify_deferred_lanes",
          "nemochonk_gdp_verify_deferred_lanes_fused",
          "nemochonk_gdp_replay_commit",
          "nemochonk_gdp_replay_commit_lanes",
          "nemochonk_gdp_prefill_conv_prep",
          "nemochonk_gdp_prefill_scan",
          "nemochonk_gdp_prefill_wy_scan_tc",
          "nemochonk_gdp_prefill_gate_norm",
      };

      const std::string_view src(kGdpSource, sizeof(kGdpSource) - 1);
      static const uint64_t module_hash = [&]() {
        uint64_t h = cu::fnv1a_64(src);
        for (const char* name : kAllEntries) {
          h ^= cu::fnv1a_64(name) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        }
        return h;
      }();
      const bool use_disk_cache = gdp_disk_cache_enabled();
      const std::string module_name = use_disk_cache
          ? ("mlx_node_nemochonk_gdp_" + std::to_string(module_hash) + "_" +
             cu::jit_cache_signature(device))
          : ("mlx_node_nemochonk_gdp_" + std::to_string(module_hash) + "_" +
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
      "nemochonk_cuda gdp_kernel: unknown entry '" + std::string(entry) + "'");
}

struct PtrArray8 {
  uint64_t p[8];
};
struct U32Array8 {
  uint32_t v[8];
};
static_assert(sizeof(PtrArray8) == 64 && alignof(PtrArray8) == 8);
static_assert(sizeof(U32Array8) == 32 && alignof(U32Array8) == 4);

inline uint64_t dev_ptr_u64(const array& a) {
  return static_cast<uint64_t>(reinterpret_cast<uintptr_t>(mlx::core::gpu_ptr<void>(a)));
}

inline array align_bf16_or_f32_scalar(
    const array& a, const Stream& s, cu::CommandEncoder& enc) {
  return (a.dtype() == mlx::core::float32)
      ? cu::ensure_row_contiguous_aligned<4>(a, s, enc)
      : cu::ensure_row_contiguous_aligned<2>(a, s, enc);
}

inline array align_conv_w(
    const array& a, const Stream& s, cu::CommandEncoder& enc) {
  return (a.dtype() == mlx::core::float32)
      ? cu::ensure_row_contiguous_aligned<16>(a, s, enc)
      : cu::ensure_row_contiguous_aligned<8>(a, s, enc);
}

inline bool clear_sibling_inputs_if_not_tracer(
    const std::vector<array>& inputs, std::vector<array>& outputs) {
  bool any_tracer = false;
  for (const auto& o : outputs) {
    if (o.is_tracer()) {
      any_tracer = true;
      break;
    }
  }
  if (!any_tracer) {
    for (auto& o : outputs) {
      if (&o.inputs() != &inputs) {
        o.inputs().clear();
      }
    }
  }
  return any_tracer;
}

inline bool is_device_resident(const array& a, cu::CommandEncoder& enc) {
  const auto* cbuf =
      a.data_shared_ptr() != nullptr
          ? static_cast<const cu::CudaBuffer*>(a.buffer().ptr())
          : nullptr;
  return cbuf != nullptr &&
      (cbuf->device == enc.device().cuda_device() ||
       (cbuf->device == -1 && enc.device().concurrent_managed_access()));
}

inline bool is_dense_gpu_aligned16(
    const array& raw, const array& dst, bool any_tracer, cu::CommandEncoder& enc) {
  if (any_tracer || raw.is_tracer()) return false;
  if (!raw.flags().row_contiguous || raw.offset() != 0 ||
      raw.shape() != dst.shape() || raw.dtype() != dst.dtype()) {
    return false;
  }
  if (!is_device_resident(raw, enc)) return false;
  return (reinterpret_cast<uintptr_t>(mlx::core::gpu_ptr<void>(raw)) & 15u) == 0u;
}

inline bool can_donate_inplace(
    const array& raw, const array& dst, bool any_tracer, cu::CommandEncoder& enc) {
  return is_dense_gpu_aligned16(raw, dst, any_tracer, enc) &&
      mlx::core::is_donatable(raw, dst);
}

// Accept zero-copy row-strided 2D [T, C_all] or 3D [B, T, C_all] BF16 slices
// (e.g. fused wqkv_gate_db GEMM output) when every row is 8-byte aligned for uint2 loads.
inline std::pair<array, uint32_t> prepare_prefill_qkv(
    const array& raw,
    uint32_t B,
    uint32_t T,
    uint32_t C_all,
    const Stream& s,
    cu::CommandEncoder& enc) {
  if (is_device_resident(raw, enc)) {
    const uintptr_t ptr =
        reinterpret_cast<uintptr_t>(mlx::core::gpu_ptr<void>(raw));
    if ((ptr & 7u) == 0u) {
      if (raw.ndim() == 2 && raw.strides(1) == 1 &&
          raw.strides(0) >= static_cast<int64_t>(C_all) &&
          raw.strides(0) <= static_cast<int64_t>(UINT32_MAX)) {
        const uint32_t ld = static_cast<uint32_t>(raw.strides(0));
        if ((ld & 3u) == 0u || T <= 1u) {
          return {raw, ld};
        }
      } else if (raw.ndim() == 3 && raw.strides(2) == 1 &&
                 raw.strides(1) >= static_cast<int64_t>(C_all) &&
                 raw.strides(1) <= static_cast<int64_t>(UINT32_MAX) &&
                 (B <= 1u ||
                  raw.strides(0) == static_cast<int64_t>(T) * raw.strides(1))) {
        const uint32_t ld = static_cast<uint32_t>(raw.strides(1));
        if ((ld & 3u) == 0u || (B <= 1u && T <= 1u)) {
          return {raw, ld};
        }
      }
    }
  }
  return {cu::ensure_row_contiguous_aligned<16>(raw, s, enc), C_all};
}

// Accept zero-copy row-strided 2D [T, C_db] or 3D [B, T, C_db] BF16/FP32 slices
// when scalar-aligned (2B for BF16, 4B for FP32).
inline std::pair<array, uint32_t> prepare_prefill_db(
    const array& raw,
    uint32_t B,
    uint32_t T,
    uint32_t C_db,
    const Stream& s,
    cu::CommandEncoder& enc) {
  if (is_device_resident(raw, enc)) {
    const uintptr_t align = (raw.dtype() == mlx::core::float32) ? 4u : 2u;
    const uintptr_t ptr =
        reinterpret_cast<uintptr_t>(mlx::core::gpu_ptr<void>(raw));
    if ((ptr & (align - 1u)) == 0u) {
      if (raw.ndim() == 2 && raw.strides(1) == 1 &&
          raw.strides(0) >= static_cast<int64_t>(C_db) &&
          raw.strides(0) <= static_cast<int64_t>(UINT32_MAX)) {
        return {raw, static_cast<uint32_t>(raw.strides(0))};
      } else if (raw.ndim() == 3 && raw.strides(2) == 1 &&
                 raw.strides(1) >= static_cast<int64_t>(C_db) &&
                 raw.strides(1) <= static_cast<int64_t>(UINT32_MAX) &&
                 (B <= 1u ||
                  raw.strides(0) == static_cast<int64_t>(T) * raw.strides(1))) {
        return {raw, static_cast<uint32_t>(raw.strides(1))};
      }
    }
  }
  return {align_bf16_or_f32_scalar(raw, s, enc), C_db};
}

// Persistent per-(device, stream) workspace for GDP decode/verify/prefill.
// Stays warm across consecutive prefill chunks and decode steps for CUDA Graph
// pointer stability and zero per-chunk cudaMallocAsync churn; released cleanly
// on idle / memory-trim via `mlx_cuda_register_workspace_cleaner`.
struct GdpWorkspace {
  std::mutex mu;
  uint64_t use_gen = 0;
  uint64_t prefill_use_gen = 0;

  // Decode / verify resident scratch (small, <= 128 KiB, CUDA Graph pointer invariant).
  size_t cap_o = 0;
  std::optional<array> o_tmp;

  size_t cap_done = 0;
  std::optional<array> done_cnt;

  // Prefill-only scratch (T >= 32; released on idle without touching decode o_tmp/done_cnt).
  size_t cap_prefill_o = 0;
  std::optional<array> prefill_o_tmp;

  size_t cap_bth = 0;
  size_t cap_bthn = 0;
  size_t cap_bh = 0;
  std::optional<array> q_hat;
  std::optional<array> k_hat;
  std::optional<array> v_act;
  std::optional<array> g_buf;
  std::optional<array> beta_buf;
  std::optional<array> state_ping;
  std::optional<array> state_pong;

  static void retire(std::optional<array>& opt, cu::CommandEncoder& enc) {
    if (opt) {
      enc.add_temporary(std::move(*opt));
      opt.reset();
    }
  }

  size_t prefill_allocated_bytes_locked() const noexcept {
    size_t total = 0;
    if (prefill_o_tmp) total += prefill_o_tmp->nbytes();
    if (q_hat) total += q_hat->nbytes();
    if (k_hat) total += k_hat->nbytes();
    if (v_act) total += v_act->nbytes();
    if (g_buf) total += g_buf->nbytes();
    if (beta_buf) total += beta_buf->nbytes();
    if (state_ping) total += state_ping->nbytes();
    if (state_pong) total += state_pong->nbytes();
    return total;
  }

  void release_prefill_locked() {
    prefill_o_tmp.reset();
    q_hat.reset();
    k_hat.reset();
    v_act.reset();
    g_buf.reset();
    beta_buf.reset();
    state_ping.reset();
    state_pong.reset();
    cap_prefill_o = 0;
    cap_bth = 0;
    cap_bthn = 0;
    cap_bh = 0;
  }

  void reset_locked() {
    o_tmp.reset();
    done_cnt.reset();
    cap_o = 0;
    cap_done = 0;
    release_prefill_locked();
  }

  static size_t bucket(size_t need, size_t min_sz, size_t step) {
    if (need <= min_sz) return min_sz;
    return ((need + step - 1) / step) * step;
  }

  array ensure_o_tmp_locked(size_t need_elems, cu::CommandEncoder& enc) {
    if (!o_tmp || need_elems > cap_o) {
      const size_t new_cap = bucket(std::max(need_elems, cap_o), 4096, 4096);
      auto next = alloc_persistent(
          {static_cast<int>(new_cap)}, mlx::core::float32, enc);
      retire(o_tmp, enc);
      o_tmp.emplace(std::move(next));
      cap_o = new_cap;
    }
    return *o_tmp;
  }

  array ensure_prefill_o_tmp_locked(size_t need_elems, cu::CommandEncoder& enc) {
    if (!prefill_o_tmp || need_elems > cap_prefill_o) {
      const size_t new_cap = bucket(std::max(need_elems, cap_prefill_o), 4096, 4096);
      auto next = alloc_persistent(
          {static_cast<int>(new_cap)}, mlx::core::float32, enc);
      retire(prefill_o_tmp, enc);
      prefill_o_tmp.emplace(std::move(next));
      cap_prefill_o = new_cap;
    }
    return *prefill_o_tmp;
  }

  // Zero-initialized once on allocation/growth via cudaMemsetAsync on enc.stream().
  // Kernels self-reset done_cnt[bh] = 0 on the last arriving split so no per-call
  // memset is ever needed (CUDA Graph replay safe).
  array ensure_done_cnt_locked(size_t need_elems, cu::CommandEncoder& enc) {
    if (!done_cnt || need_elems > cap_done) {
      const size_t new_cap = bucket(std::max(need_elems, cap_done), 256, 256);
      auto next = alloc_persistent(
          {static_cast<int>(new_cap)}, mlx::core::int32, enc);
      enc.device().make_current();
      mlx::core::check_cuda_error(
          "cudaMemsetAsync(gdp done_cnt)",
          cudaMemsetAsync(
              mlx::core::gpu_ptr<void>(next), 0, next.nbytes(), enc.stream()));
      retire(done_cnt, enc);
      done_cnt.emplace(std::move(next));
      cap_done = new_cap;
    }
    return *done_cnt;
  }

  void ensure_prefill_locked(
      size_t need_bth,
      size_t need_bthn,
      size_t need_bh,
      bool need_ping,
      bool need_pong,
      cu::CommandEncoder& enc) {
    const size_t need_o = need_bth * 64u;
    ensure_prefill_o_tmp_locked(need_o, enc);

    if (!q_hat || need_bth > cap_bth) {
      const size_t nc = bucket(std::max(need_bth, cap_bth), 4096, 4096);
      auto nq = alloc_persistent({static_cast<int>(nc), 128}, mlx::core::float16, enc);
      auto ng = alloc_persistent({static_cast<int>(nc)}, mlx::core::float32, enc);
      retire(q_hat, enc);
      retire(g_buf, enc);
      q_hat.emplace(std::move(nq));
      g_buf.emplace(std::move(ng));
      cap_bth = nc;
    }
    if (!k_hat || need_bthn > cap_bthn) {
      const size_t nc = bucket(std::max(need_bthn, cap_bthn), 12288, 12288);
      auto nk = alloc_persistent({static_cast<int>(nc), 128}, mlx::core::float16, enc);
      auto nv = alloc_persistent({static_cast<int>(nc), 64}, mlx::core::float16, enc);
      auto nb = alloc_persistent({static_cast<int>(nc)}, mlx::core::float32, enc);
      retire(k_hat, enc);
      retire(v_act, enc);
      retire(beta_buf, enc);
      k_hat.emplace(std::move(nk));
      v_act.emplace(std::move(nv));
      beta_buf.emplace(std::move(nb));
      cap_bthn = nc;
    }
    if (need_ping && (!state_ping || need_bh > cap_bh)) {
      const size_t nc = std::max(need_bh, cap_bh);
      auto np = alloc_persistent({static_cast<int>(nc), 64, 128}, mlx::core::float32, enc);
      std::optional<array> np2;
      if (need_pong || state_pong) {
        np2.emplace(alloc_persistent({static_cast<int>(nc), 64, 128}, mlx::core::float32, enc));
      }
      retire(state_ping, enc);
      retire(state_pong, enc);
      state_ping.emplace(std::move(np));
      if (np2) state_pong.emplace(std::move(*np2));
      cap_bh = nc;
    } else if (need_pong && !state_pong) {
      const size_t nc = std::max(need_bh, cap_bh);
      state_pong.emplace(
          alloc_persistent({static_cast<int>(nc), 64, 128}, mlx::core::float32, enc));
    }
  }
};

GdpWorkspace& get_gdp_workspace(int cuda_dev, int stream_idx) {
  static auto* mu = new std::mutex();
  static auto* map = new std::unordered_map<uint64_t, GdpWorkspace>();
  static const bool registered = []() {
    mlx_cuda_register_workspace_cleaner([]() {
      std::vector<GdpWorkspace*> entries;
      {
        std::lock_guard<std::mutex> lk(*mu);
        entries.reserve(map->size());
        for (auto& kv : *map) {
          entries.push_back(&kv.second);
        }
      }
      for (auto* ws : entries) {
        std::lock_guard<std::mutex> lk(ws->mu);
        ++ws->use_gen;
        ++ws->prefill_use_gen;
        ws->reset_locked();
      }
    });
    return true;
  }();
  (void)registered;
  const uint64_t key =
      (static_cast<uint64_t>(static_cast<uint32_t>(cuda_dev)) << 32) |
      static_cast<uint32_t>(stream_idx);
  std::lock_guard<std::mutex> lk(*mu);
  return map->try_emplace(key).first->second;
}

inline void schedule_gdp_prefill_idle_release(
    GdpWorkspace& ws,
    uint64_t my_prefill_gen,
    size_t prefill_bytes,
    cu::CommandEncoder& enc,
    size_t keep_resident_bytes = kWorkspaceIdleResidentBytes) {
  if (prefill_bytes <= keep_resident_bytes) {
    return;
  }
  enc.add_completed_handler([&ws, my_prefill_gen, keep_resident_bytes]() {
    std::lock_guard<std::mutex> lk(ws.mu);
    if (ws.prefill_use_gen == my_prefill_gen &&
        ws.prefill_allocated_bytes_locked() > keep_resident_bytes) {
      ws.release_prefill_locked();
    }
  });
}

inline array borrow_o_tmp(
    cu::CommandEncoder& enc, const Stream& s, size_t need_elems) {
  auto& ws = get_gdp_workspace(enc.device().cuda_device(), s.index);
  array o_tmp(0.0f);
  {
    std::lock_guard<std::mutex> lk(ws.mu);
    o_tmp = ws.ensure_o_tmp_locked(need_elems, enc);
    ++ws.use_gen;
  }
  enc.add_temporary(o_tmp);
  return o_tmp;
}

inline std::pair<array, array> borrow_o_tmp_and_done_cnt(
    cu::CommandEncoder& enc,
    const Stream& s,
    size_t need_o_elems,
    size_t need_done_elems) {
  auto& ws = get_gdp_workspace(enc.device().cuda_device(), s.index);
  array o_tmp(0.0f);
  array done_cnt(0);
  {
    std::lock_guard<std::mutex> lk(ws.mu);
    o_tmp = ws.ensure_o_tmp_locked(need_o_elems, enc);
    done_cnt = ws.ensure_done_cnt_locked(need_done_elems, enc);
    ++ws.use_gen;
  }
  enc.add_temporary(o_tmp);
  enc.add_temporary(done_cnt);
  return {std::move(o_tmp), std::move(done_cnt)};
}

inline void dispatch_gdp_gate_norm(
    cu::CommandEncoder& enc,
    const array& o_tmp,
    const array& qkv_bound,
    const array& onorm_bound,
    array& out_y,
    uint32_t B,
    uint32_t tc,
    uint32_t t0,
    uint32_t total_T,
    uint32_t H,
    uint32_t C_conv,
    uint32_t ld_qkv,
    float norm_eps,
    uint32_t flags) {
  auto fn = gdp_kernel(enc.device(), "nemochonk_gdp_prefill_gate_norm");
  ensure_smem_carveout(fn, 0);

  enc.set_input_array(o_tmp);
  enc.set_input_array(qkv_bound);
  enc.set_input_array(onorm_bound);
  enc.set_output_array(out_y);
  // Advance CUDA Graph dependency on persistent workspace `o_tmp` so the next
  // layer/chunk cannot overwrite `o_tmp` before `gate_norm` finishes reading.
  enc.set_output_array(o_tmp);

  cu::KernelArgs args;
  args.append(o_tmp);
  args.append(qkv_bound);
  args.append(onorm_bound);
  args.append(out_y);
  args.append<uint32_t>(B);
  args.append<uint32_t>(tc);
  args.append<uint32_t>(t0);
  args.append<uint32_t>(total_T);
  args.append<uint32_t>(H);
  args.append<uint32_t>(C_conv);
  args.append<uint32_t>(ld_qkv);
  args.append<float>(norm_eps);
  args.append<uint32_t>(flags);
  enc.add_kernel_node_raw(
      fn, dim3((H * tc + 3u) / 4u, B, 1), dim3(128, 1, 1), {}, 0, args.args());
}

// ============================================================================
// 1. GdpDecodeBatchCuda
// ============================================================================
class GdpDecodeBatchCuda final : public Primitive {
 public:
  GdpDecodeBatchCuda(
      Stream s,
      uint32_t H,
      uint32_t n_H,
      float decay_lower_bound,
      float norm_eps,
      bool save_tape,
      bool norm_shared)
      : Primitive(s),
        H_(H),
        n_H_(n_H),
        decay_lower_bound_(decay_lower_bound),
        norm_eps_(norm_eps),
        save_tape_(save_tape),
        norm_shared_(norm_shared) {}
  DEFINE_NAME(GdpDecodeBatchCuda)

  bool is_equivalent(const Primitive& other) const override {
    if (typeid(*this) != typeid(other)) return false;
    const auto& o = static_cast<const GdpDecodeBatchCuda&>(other);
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
    throw std::runtime_error("GdpDecodeBatchCuda requires CUDA GPU");
  }

  void eval_gpu(const std::vector<array>& inputs, std::vector<array>& outputs) override {
    auto& s = stream();
    auto& enc = cu::get_command_encoder(s);

    const bool any_tracer = clear_sibling_inputs_if_not_tracer(inputs, outputs);

    array qkv = cu::ensure_row_contiguous_aligned<16>(inputs[0], s, enc);
    array db = align_bf16_or_f32_scalar(inputs[1], s, enc);
    array cw = align_conv_w(inputs[2], s, enc);
    array alog = cu::ensure_row_contiguous_aligned<4>(inputs[3], s, enc);
    array dtb = cu::ensure_row_contiguous_aligned<4>(inputs[4], s, enc);
    array onw = align_bf16_or_f32_scalar(inputs[5], s, enc);

    const uint32_t B = static_cast<uint32_t>(qkv.shape(0));
    const uint32_t K = static_cast<uint32_t>(qkv.shape(1));
    const uint32_t C_all = static_cast<uint32_t>(qkv.shape(2));
    const uint32_t C_db = H_ * (1u + n_H_);
    const bool use_vsplit4 = (K == 1u && !save_tape_);

    outputs[0].set_data(cu::malloc_async(outputs[0].nbytes(), enc));

    // conv_state in-place donation is ONLY safe for v_splits == 1 (decode_batch).
    // NEVER donate conv_state when v_splits == 4 (4 CTAs read same Q/K conv rows concurrently).
    const array& raw_c = inputs[6];
    const bool conv_donated =
        !use_vsplit4 && can_donate_inplace(raw_c, outputs[1], any_tracer, enc);
    array cin = conv_donated
        ? raw_c
        : cu::ensure_row_contiguous_aligned<16>(raw_c, s, enc);
    if (conv_donated) {
      outputs[1].copy_shared_buffer(raw_c);
    } else {
      outputs[1].set_data(cu::malloc_async(outputs[1].nbytes(), enc));
    }

    // rec_state in-place donation is 100% alias-safe for both v_splits == 4 and v_splits == 1:
    // each CTA/warp owns strictly disjoint d_v rows loaded into registers before writeback.
    const array& raw_r = inputs[7];
    const bool rec_donated =
        can_donate_inplace(raw_r, outputs[2], any_tracer, enc);
    array rin = rec_donated
        ? raw_r
        : cu::ensure_row_contiguous_aligned<16>(raw_r, s, enc);
    if (rec_donated) {
      outputs[2].copy_shared_buffer(raw_r);
    } else {
      outputs[2].set_data(cu::malloc_async(outputs[2].nbytes(), enc));
    }

    if (save_tape_) {
      outputs[3].set_data(cu::malloc_async(outputs[3].nbytes(), enc));
      outputs[4].set_data(cu::malloc_async(outputs[4].nbytes(), enc));
    }

    const uint32_t C_conv = static_cast<uint32_t>(cin.shape(2));

    uint32_t flags = (1u << 1u) | (1u << 2u) | (1u << 7u);
    if (save_tape_) flags |= (1u << 0u);
    if (db.dtype() == mlx::core::float32) flags |= (1u << 3u);
    if (cw.dtype() == mlx::core::float32) flags |= (1u << 4u);
    if (onw.dtype() == mlx::core::float32) flags |= (1u << 5u);
    if (norm_shared_) flags |= (1u << 6u);

    if (use_vsplit4) {
      auto [o_tmp, done_cnt] = borrow_o_tmp_and_done_cnt(
          enc, s, static_cast<size_t>(B) * H_ * 64u, static_cast<size_t>(B) * H_);
      auto fn = gdp_kernel(enc.device(), "nemochonk_gdp_decode_vsplit4");
      ensure_smem_carveout(fn, 0);

      enc.set_input_array(qkv);
      enc.set_input_array(db);
      enc.set_input_array(cw);
      enc.set_input_array(alog);
      enc.set_input_array(dtb);
      enc.set_input_array(onw);
      enc.set_input_array(cin);
      if (!rec_donated) enc.set_input_array(rin);
      enc.set_output_array(o_tmp);
      enc.set_output_array(done_cnt);
      enc.set_output_array(outputs[0]);
      enc.set_output_array(outputs[1]);
      enc.set_output_array(outputs[2]);

      cu::KernelArgs args;
      args.append(qkv);
      args.append(db);
      args.append(cw);
      args.append(alog);
      args.append(dtb);
      args.append(onw);
      args.append(cin);
      args.append(rin);
      args.append(o_tmp);
      args.append(done_cnt);
      args.append(outputs[0]);
      args.append(outputs[1]);
      args.append(outputs[2]);
      args.append<uint32_t>(B);
      args.append<uint32_t>(H_);
      args.append<uint32_t>(n_H_);
      args.append<uint32_t>(C_conv);
      args.append<uint32_t>(C_all);
      args.append<uint32_t>(C_db);
      args.append<float>(decay_lower_bound_);
      args.append<float>(norm_eps_);
      args.append<uint32_t>(flags);
      enc.add_kernel_node_raw(
          fn, dim3(H_ * 4u, B, 1), dim3(128, 1, 1), {}, 0, args.args());
      return;
    }

    auto fn = gdp_kernel(enc.device(), "nemochonk_gdp_decode_batch");
    ensure_smem_carveout(fn, 0);

    enc.set_input_array(qkv);
    enc.set_input_array(db);
    enc.set_input_array(cw);
    enc.set_input_array(alog);
    enc.set_input_array(dtb);
    enc.set_input_array(onw);
    if (!conv_donated) enc.set_input_array(cin);
    if (!rec_donated) enc.set_input_array(rin);
    enc.set_output_array(outputs[0]);
    enc.set_output_array(outputs[1]);
    enc.set_output_array(outputs[2]);
    if (save_tape_) {
      enc.set_output_array(outputs[3]);
      enc.set_output_array(outputs[4]);
    }

    cu::KernelArgs args;
    args.append(qkv);
    args.append(db);
    args.append(cw);
    args.append(alog);
    args.append(dtb);
    args.append(onw);
    args.append(cin);
    args.append(rin);
    args.append(outputs[0]);
    args.append(outputs[1]);
    args.append(outputs[2]);
    if (save_tape_) {
      args.append(outputs[3]);
      args.append(outputs[4]);
    } else {
      args.append<CUdeviceptr>(0);
      args.append<CUdeviceptr>(0);
    }
    args.append<uint32_t>(B);
    args.append<uint32_t>(K);
    args.append<uint32_t>(H_);
    args.append<uint32_t>(n_H_);
    args.append<uint32_t>(C_conv);
    args.append<uint32_t>(C_all);
    args.append<uint32_t>(C_db);
    args.append<float>(decay_lower_bound_);
    args.append<float>(norm_eps_);
    args.append<uint32_t>(flags);
    enc.add_kernel_node_raw(fn, dim3(H_, B, 1), dim3(256, 1, 1), {}, 0, args.args());
  }

 private:
  uint32_t H_;
  uint32_t n_H_;
  float decay_lower_bound_;
  float norm_eps_;
  bool save_tape_;
  bool norm_shared_;
};

// ============================================================================
// 2. GdpDecodeLanesCuda (zero-copy multi-lane, 8 lanes per launch)
// ============================================================================
class GdpDecodeLanesCuda final : public Primitive {
 public:
  GdpDecodeLanesCuda(
      Stream s,
      uint32_t B,
      uint32_t H,
      uint32_t n_H,
      float decay_lower_bound,
      float norm_eps,
      bool norm_shared)
      : Primitive(s),
        B_(B),
        H_(H),
        n_H_(n_H),
        decay_lower_bound_(decay_lower_bound),
        norm_eps_(norm_eps),
        norm_shared_(norm_shared) {}
  DEFINE_NAME(GdpDecodeLanesCuda)

  bool is_equivalent(const Primitive& other) const override {
    if (typeid(*this) != typeid(other)) return false;
    const auto& o = static_cast<const GdpDecodeLanesCuda&>(other);
    return B_ == o.B_ && H_ == o.H_ && n_H_ == o.n_H_ &&
        decay_lower_bound_ == o.decay_lower_bound_ &&
        norm_eps_ == o.norm_eps_ && norm_shared_ == o.norm_shared_;
  }

  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    const int B = static_cast<int>(B_);
    const int H = static_cast<int>(H_);
    const int C_conv = inputs[6].shape(1);
    std::vector<Shape> out;
    out.reserve(1u + 2u * B_);
    out.push_back(Shape{B, 1, H * 64});
    for (uint32_t i = 0u; i < B_; ++i) out.push_back(Shape{3, C_conv});
    for (uint32_t i = 0u; i < B_; ++i) out.push_back(Shape{H, 64, 128});
    return out;
  }

  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error("GdpDecodeLanesCuda requires CUDA GPU");
  }

  void eval_gpu(const std::vector<array>& inputs, std::vector<array>& outputs) override {
    // inputs: [qkv_gate, decay_beta, conv_w, a_log, dt_bias, o_norm_w,
    //          conv_in_0..B-1, rec_in_0..B-1]
    auto& s = stream();
    auto& enc = cu::get_command_encoder(s);

    const bool any_tracer = clear_sibling_inputs_if_not_tracer(inputs, outputs);

    array qkv = cu::ensure_row_contiguous_aligned<16>(inputs[0], s, enc);
    array db = align_bf16_or_f32_scalar(inputs[1], s, enc);
    array cw = align_conv_w(inputs[2], s, enc);
    array alog = cu::ensure_row_contiguous_aligned<4>(inputs[3], s, enc);
    array dtb = cu::ensure_row_contiguous_aligned<4>(inputs[4], s, enc);
    array onw = align_bf16_or_f32_scalar(inputs[5], s, enc);

    const uint64_t sm_count =
        static_cast<uint64_t>(device_sm_count(enc.device().cuda_device()));
    const bool use_fused =
        static_cast<uint64_t>(H_) * static_cast<uint64_t>(B_) >= sm_count;

    outputs[0].set_data(cu::malloc_async(outputs[0].nbytes(), enc));

    std::vector<array> conv_ins;
    std::vector<array> rec_ins;
    std::vector<uint8_t> conv_donated(B_, 0u);
    std::vector<uint8_t> rec_donated(B_, 0u);
    conv_ins.reserve(B_);
    rec_ins.reserve(B_);
    for (uint32_t i = 0u; i < B_; ++i) {
      const array& raw_c = inputs[6u + i];
      const array& raw_r = inputs[6u + B_ + i];

      // conv_state in-place donation is ONLY safe for v_splits == 1 (decode_lanes_fused).
      // NEVER donate conv_state when v_splits == 4 (4 CTAs read same Q/K conv rows concurrently).
      if (use_fused && can_donate_inplace(raw_c, outputs[1u + i], any_tracer, enc)) {
        outputs[1u + i].copy_shared_buffer(raw_c);
        conv_ins.push_back(raw_c);
        conv_donated[i] = 1u;
      } else {
        conv_ins.push_back(cu::ensure_row_contiguous_aligned<16>(raw_c, s, enc));
        outputs[1u + i].set_data(cu::malloc_async(outputs[1u + i].nbytes(), enc));
      }

      // rec_state in-place donation is 100% alias-safe for both fused and v_splits == 4.
      if (can_donate_inplace(raw_r, outputs[1u + B_ + i], any_tracer, enc)) {
        outputs[1u + B_ + i].copy_shared_buffer(raw_r);
        rec_ins.push_back(raw_r);
        rec_donated[i] = 1u;
      } else {
        rec_ins.push_back(cu::ensure_row_contiguous_aligned<16>(raw_r, s, enc));
        outputs[1u + B_ + i].set_data(cu::malloc_async(outputs[1u + B_ + i].nbytes(), enc));
      }
    }

    const uint32_t C_all = static_cast<uint32_t>(qkv.shape(2));
    const uint32_t C_conv = static_cast<uint32_t>(conv_ins[0].shape(1));

    uint32_t flags = (1u << 1u) | (1u << 2u) | (1u << 7u);
    if (db.dtype() == mlx::core::float32) flags |= (1u << 3u);
    if (cw.dtype() == mlx::core::float32) flags |= (1u << 4u);
    if (onw.dtype() == mlx::core::float32) flags |= (1u << 5u);
    if (norm_shared_) flags |= (1u << 6u);

    if (use_fused) {
      auto fn = gdp_kernel(enc.device(), "nemochonk_gdp_decode_lanes_fused");
      ensure_smem_carveout(fn, 0);

      for (uint32_t b0 = 0u; b0 < B_; b0 += 8u) {
        const uint32_t L = std::min<uint32_t>(8u, B_ - b0);
        PtrArray8 conv_in_ptrs{};
        PtrArray8 rec_in_ptrs{};
        PtrArray8 conv_out_ptrs{};
        PtrArray8 rec_out_ptrs{};

        enc.set_input_array(qkv);
        enc.set_input_array(db);
        enc.set_input_array(cw);
        enc.set_input_array(alog);
        enc.set_input_array(dtb);
        enc.set_input_array(onw);
        enc.set_output_array(outputs[0]);

        for (uint32_t li = 0u; li < L; ++li) {
          const size_t lane = static_cast<size_t>(b0 + li);
          if (!conv_donated[lane]) enc.set_input_array(conv_ins[lane]);
          if (!rec_donated[lane]) enc.set_input_array(rec_ins[lane]);
          enc.set_output_array(outputs[1u + lane]);
          enc.set_output_array(outputs[1u + B_ + lane]);
          conv_in_ptrs.p[li] = dev_ptr_u64(conv_ins[lane]);
          rec_in_ptrs.p[li] = dev_ptr_u64(rec_ins[lane]);
          conv_out_ptrs.p[li] = dev_ptr_u64(outputs[1u + lane]);
          rec_out_ptrs.p[li] = dev_ptr_u64(outputs[1u + B_ + lane]);
        }

        cu::KernelArgs args;
        args.append(qkv);
        args.append(db);
        args.append(cw);
        args.append(alog);
        args.append(dtb);
        args.append(onw);
        args.append_ptr(&conv_in_ptrs);
        args.append_ptr(&rec_in_ptrs);
        args.append(outputs[0]);
        args.append_ptr(&conv_out_ptrs);
        args.append_ptr(&rec_out_ptrs);
        args.append<uint32_t>(L);
        args.append<uint32_t>(b0);
        args.append<uint32_t>(H_);
        args.append<uint32_t>(n_H_);
        args.append<uint32_t>(C_conv);
        args.append<uint32_t>(C_all);
        args.append<float>(decay_lower_bound_);
        args.append<float>(norm_eps_);
        args.append<uint32_t>(flags);
        enc.add_kernel_node_raw(
            fn, dim3(H_, L, 1), dim3(256, 1, 1), {}, 0, args.args());
      }
      return;
    }

    auto [o_tmp, done_cnt] = borrow_o_tmp_and_done_cnt(
        enc, s, static_cast<size_t>(B_) * H_ * 64u, static_cast<size_t>(B_) * H_);
    auto fn = gdp_kernel(enc.device(), "nemochonk_gdp_decode_lanes_vsplit4");
    ensure_smem_carveout(fn, 0);

    for (uint32_t b0 = 0u; b0 < B_; b0 += 8u) {
      const uint32_t L = std::min<uint32_t>(8u, B_ - b0);
      PtrArray8 conv_in_ptrs{};
      PtrArray8 rec_in_ptrs{};
      PtrArray8 conv_out_ptrs{};
      PtrArray8 rec_out_ptrs{};

      enc.set_input_array(qkv);
      enc.set_input_array(db);
      enc.set_input_array(cw);
      enc.set_input_array(alog);
      enc.set_input_array(dtb);
      enc.set_input_array(onw);
      enc.set_output_array(o_tmp);
      enc.set_output_array(done_cnt);
      enc.set_output_array(outputs[0]);

      for (uint32_t li = 0u; li < L; ++li) {
        const size_t lane = static_cast<size_t>(b0 + li);
        enc.set_input_array(conv_ins[lane]);
        if (!rec_donated[lane]) enc.set_input_array(rec_ins[lane]);
        enc.set_output_array(outputs[1u + lane]);
        enc.set_output_array(outputs[1u + B_ + lane]);
        conv_in_ptrs.p[li] = dev_ptr_u64(conv_ins[lane]);
        rec_in_ptrs.p[li] = dev_ptr_u64(rec_ins[lane]);
        conv_out_ptrs.p[li] = dev_ptr_u64(outputs[1u + lane]);
        rec_out_ptrs.p[li] = dev_ptr_u64(outputs[1u + B_ + lane]);
      }

      cu::KernelArgs args;
      args.append(qkv);
      args.append(db);
      args.append(cw);
      args.append(alog);
      args.append(dtb);
      args.append(onw);
      args.append(o_tmp);
      args.append(done_cnt);
      args.append(outputs[0]);
      args.append_ptr(&conv_in_ptrs);
      args.append_ptr(&rec_in_ptrs);
      args.append_ptr(&conv_out_ptrs);
      args.append_ptr(&rec_out_ptrs);
      args.append<uint32_t>(L);
      args.append<uint32_t>(b0);
      args.append<uint32_t>(H_);
      args.append<uint32_t>(n_H_);
      args.append<uint32_t>(C_conv);
      args.append<uint32_t>(C_all);
      args.append<float>(decay_lower_bound_);
      args.append<float>(norm_eps_);
      args.append<uint32_t>(flags);
      enc.add_kernel_node_raw(
          fn, dim3(H_ * 4u, L, 1), dim3(128, 1, 1), {}, 0, args.args());
    }
  }

 private:
  uint32_t B_;
  uint32_t H_;
  uint32_t n_H_;
  float decay_lower_bound_;
  float norm_eps_;
  bool norm_shared_;
};

// ============================================================================
// 3. GdpVerifyDeferredCuda
// ============================================================================
class GdpVerifyDeferredCuda final : public Primitive {
 public:
  GdpVerifyDeferredCuda(
      Stream s,
      uint32_t H,
      uint32_t n_H,
      float decay_lower_bound,
      float norm_eps,
      bool norm_shared)
      : Primitive(s),
        H_(H),
        n_H_(n_H),
        decay_lower_bound_(decay_lower_bound),
        norm_eps_(norm_eps),
        norm_shared_(norm_shared) {}
  DEFINE_NAME(GdpVerifyDeferredCuda)

  bool is_equivalent(const Primitive& other) const override {
    if (typeid(*this) != typeid(other)) return false;
    const auto& o = static_cast<const GdpVerifyDeferredCuda&>(other);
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
    throw std::runtime_error("GdpVerifyDeferredCuda requires CUDA GPU");
  }

  void eval_gpu(const std::vector<array>& inputs, std::vector<array>& outputs) override {
    auto& s = stream();
    auto& enc = cu::get_command_encoder(s);

    array qkv = cu::ensure_row_contiguous_aligned<16>(inputs[0], s, enc);
    array db = align_bf16_or_f32_scalar(inputs[1], s, enc);
    array cw = align_conv_w(inputs[2], s, enc);
    array alog = cu::ensure_row_contiguous_aligned<4>(inputs[3], s, enc);
    array dtb = cu::ensure_row_contiguous_aligned<4>(inputs[4], s, enc);
    array onw = align_bf16_or_f32_scalar(inputs[5], s, enc);
    array cin = cu::ensure_row_contiguous_aligned<16>(inputs[6], s, enc);
    array rin = cu::ensure_row_contiguous_aligned<16>(inputs[7], s, enc);

    for (auto& o : outputs) {
      o.set_data(cu::malloc_async(o.nbytes(), enc));
    }

    const uint32_t B = static_cast<uint32_t>(qkv.shape(0));
    const uint32_t K = static_cast<uint32_t>(qkv.shape(1));
    const uint32_t C_all = static_cast<uint32_t>(qkv.shape(2));
    const uint32_t C_conv = static_cast<uint32_t>(cin.shape(2));

    uint32_t flags = (1u << 1u) | (1u << 2u);
    if (db.dtype() == mlx::core::float32) flags |= (1u << 3u);
    if (cw.dtype() == mlx::core::float32) flags |= (1u << 4u);
    if (onw.dtype() == mlx::core::float32) flags |= (1u << 5u);
    if (norm_shared_) flags |= (1u << 6u);

    array o_tmp = borrow_o_tmp(enc, s, static_cast<size_t>(B) * K * H_ * 64u);
    auto fn = gdp_kernel(enc.device(), "nemochonk_gdp_verify_deferred");
    ensure_smem_carveout(fn, 0);

    enc.set_input_array(qkv);
    enc.set_input_array(db);
    enc.set_input_array(cw);
    enc.set_input_array(alog);
    enc.set_input_array(dtb);
    enc.set_input_array(cin);
    enc.set_input_array(rin);
    enc.set_output_array(o_tmp);
    enc.set_output_array(outputs[1]);
    enc.set_output_array(outputs[2]);
    enc.set_output_array(outputs[3]);
    enc.set_output_array(outputs[4]);

    cu::KernelArgs args;
    args.append(qkv);
    args.append(db);
    args.append(cw);
    args.append(alog);
    args.append(dtb);
    args.append(cin);
    args.append(rin);
    args.append(o_tmp);
    args.append(outputs[1]);
    args.append(outputs[2]);
    args.append(outputs[3]);
    args.append(outputs[4]);
    args.append<uint32_t>(B);
    args.append<uint32_t>(K);
    args.append<uint32_t>(H_);
    args.append<uint32_t>(n_H_);
    args.append<uint32_t>(C_conv);
    args.append<uint32_t>(C_all);
    args.append<float>(decay_lower_bound_);
    args.append<uint32_t>(flags);
    enc.add_kernel_node_raw(
        fn, dim3(H_ * 4u, B, 1), dim3(128, 1, 1), {}, 0, args.args());

    dispatch_gdp_gate_norm(
        enc, o_tmp, qkv, onw, outputs[0], B, K, 0u, K, H_, C_conv, C_all, norm_eps_, flags);
  }

 private:
  uint32_t H_;
  uint32_t n_H_;
  float decay_lower_bound_;
  float norm_eps_;
  bool norm_shared_;
};

// ============================================================================
// 4. GdpVerifyDeferredLanesCuda (zero-copy multi-lane, 8 lanes per launch)
// ============================================================================
class GdpVerifyDeferredLanesCuda final : public Primitive {
 public:
  GdpVerifyDeferredLanesCuda(
      Stream s,
      uint32_t B,
      uint32_t H,
      uint32_t n_H,
      float decay_lower_bound,
      float norm_eps,
      bool has_conv_in,
      bool has_rec_in,
      bool norm_shared)
      : Primitive(s),
        B_(B),
        H_(H),
        n_H_(n_H),
        decay_lower_bound_(decay_lower_bound),
        norm_eps_(norm_eps),
        has_conv_in_(has_conv_in),
        has_rec_in_(has_rec_in),
        norm_shared_(norm_shared) {}
  DEFINE_NAME(GdpVerifyDeferredLanesCuda)

  bool is_equivalent(const Primitive& other) const override {
    if (typeid(*this) != typeid(other)) return false;
    const auto& o = static_cast<const GdpVerifyDeferredLanesCuda&>(other);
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
    throw std::runtime_error("GdpVerifyDeferredLanesCuda requires CUDA GPU");
  }

  void eval_gpu(const std::vector<array>& inputs, std::vector<array>& outputs) override {
    auto& s = stream();
    auto& enc = cu::get_command_encoder(s);

    array qkv = cu::ensure_row_contiguous_aligned<16>(inputs[0], s, enc);
    array db = align_bf16_or_f32_scalar(inputs[1], s, enc);
    array cw = align_conv_w(inputs[2], s, enc);
    array alog = cu::ensure_row_contiguous_aligned<4>(inputs[3], s, enc);
    array dtb = cu::ensure_row_contiguous_aligned<4>(inputs[4], s, enc);
    array onw = align_bf16_or_f32_scalar(inputs[5], s, enc);

    const size_t conv_base = 6u;
    const size_t rec_base = conv_base + (has_conv_in_ ? static_cast<size_t>(B_) : 0u);
    std::vector<array> conv_ins;
    std::vector<array> rec_ins;
    if (has_conv_in_) {
      conv_ins.reserve(B_);
      for (uint32_t i = 0u; i < B_; ++i) {
        conv_ins.push_back(cu::ensure_row_contiguous_aligned<16>(inputs[conv_base + i], s, enc));
      }
    }
    if (has_rec_in_) {
      rec_ins.reserve(B_);
      for (uint32_t i = 0u; i < B_; ++i) {
        rec_ins.push_back(cu::ensure_row_contiguous_aligned<16>(inputs[rec_base + i], s, enc));
      }
    }

    for (auto& o : outputs) {
      o.set_data(cu::malloc_async(o.nbytes(), enc));
    }

    const uint32_t K = static_cast<uint32_t>(qkv.shape(1));
    const uint32_t C_all = static_cast<uint32_t>(qkv.shape(2));
    const uint32_t C_conv = H_ * (128u + n_H_ * 128u + n_H_ * 64u);

    uint32_t flags = 0u;
    if (has_conv_in_) flags |= (1u << 1u);
    if (has_rec_in_) flags |= (1u << 2u);
    if (db.dtype() == mlx::core::float32) flags |= (1u << 3u);
    if (cw.dtype() == mlx::core::float32) flags |= (1u << 4u);
    if (onw.dtype() == mlx::core::float32) flags |= (1u << 5u);
    if (norm_shared_) flags |= (1u << 6u);

    const uint64_t sm_count =
        static_cast<uint64_t>(device_sm_count(enc.device().cuda_device()));
    const bool use_fused =
        static_cast<uint64_t>(H_) * static_cast<uint64_t>(B_) >= sm_count;

    if (use_fused) {
      auto fn = gdp_kernel(enc.device(), "nemochonk_gdp_verify_deferred_lanes_fused");
      ensure_smem_carveout(fn, 0);

      for (uint32_t b0 = 0u; b0 < B_; b0 += 8u) {
        const uint32_t L = std::min<uint32_t>(8u, B_ - b0);
        PtrArray8 conv_in_ptrs{};
        PtrArray8 rec_in_ptrs{};

        enc.set_input_array(qkv);
        enc.set_input_array(db);
        enc.set_input_array(cw);
        enc.set_input_array(alog);
        enc.set_input_array(dtb);
        enc.set_input_array(onw);
        for (uint32_t li = 0u; li < L; ++li) {
          const size_t lane = static_cast<size_t>(b0 + li);
          if (has_conv_in_) {
            enc.set_input_array(conv_ins[lane]);
            conv_in_ptrs.p[li] = dev_ptr_u64(conv_ins[lane]);
          }
          if (has_rec_in_) {
            enc.set_input_array(rec_ins[lane]);
            rec_in_ptrs.p[li] = dev_ptr_u64(rec_ins[lane]);
          }
        }
        enc.set_output_array(outputs[0]);
        enc.set_output_array(outputs[1]);
        enc.set_output_array(outputs[2]);
        enc.set_output_array(outputs[3]);
        enc.set_output_array(outputs[4]);

        cu::KernelArgs args;
        args.append(qkv);
        args.append(db);
        args.append(cw);
        args.append(alog);
        args.append(dtb);
        args.append(onw);
        args.append_ptr(&conv_in_ptrs);
        args.append_ptr(&rec_in_ptrs);
        args.append(outputs[0]);
        args.append(outputs[1]);
        args.append(outputs[2]);
        args.append(outputs[3]);
        args.append(outputs[4]);
        args.append<uint32_t>(L);
        args.append<uint32_t>(b0);
        args.append<uint32_t>(K);
        args.append<uint32_t>(H_);
        args.append<uint32_t>(n_H_);
        args.append<uint32_t>(C_conv);
        args.append<uint32_t>(C_all);
        args.append<float>(decay_lower_bound_);
        args.append<float>(norm_eps_);
        args.append<uint32_t>(flags);
        enc.add_kernel_node_raw(
            fn, dim3(H_, L, 1), dim3(256, 1, 1), {}, 0, args.args());
      }
      return;
    }

    array o_tmp = borrow_o_tmp(enc, s, static_cast<size_t>(B_) * K * H_ * 64u);
    auto fn = gdp_kernel(enc.device(), "nemochonk_gdp_verify_deferred_lanes");
    ensure_smem_carveout(fn, 0);

    for (uint32_t b0 = 0u; b0 < B_; b0 += 8u) {
      const uint32_t L = std::min<uint32_t>(8u, B_ - b0);
      PtrArray8 conv_in_ptrs{};
      PtrArray8 rec_in_ptrs{};

      enc.set_input_array(qkv);
      enc.set_input_array(db);
      enc.set_input_array(cw);
      enc.set_input_array(alog);
      enc.set_input_array(dtb);
      for (uint32_t li = 0u; li < L; ++li) {
        const size_t lane = static_cast<size_t>(b0 + li);
        if (has_conv_in_) {
          enc.set_input_array(conv_ins[lane]);
          conv_in_ptrs.p[li] = dev_ptr_u64(conv_ins[lane]);
        }
        if (has_rec_in_) {
          enc.set_input_array(rec_ins[lane]);
          rec_in_ptrs.p[li] = dev_ptr_u64(rec_ins[lane]);
        }
      }
      enc.set_output_array(o_tmp);
      enc.set_output_array(outputs[1]);
      enc.set_output_array(outputs[2]);
      enc.set_output_array(outputs[3]);
      enc.set_output_array(outputs[4]);

      cu::KernelArgs args;
      args.append(qkv);
      args.append(db);
      args.append(cw);
      args.append(alog);
      args.append(dtb);
      args.append_ptr(&conv_in_ptrs);
      args.append_ptr(&rec_in_ptrs);
      args.append(o_tmp);
      args.append(outputs[1]);
      args.append(outputs[2]);
      args.append(outputs[3]);
      args.append(outputs[4]);
      args.append<uint32_t>(L);
      args.append<uint32_t>(b0);
      args.append<uint32_t>(K);
      args.append<uint32_t>(H_);
      args.append<uint32_t>(n_H_);
      args.append<uint32_t>(C_conv);
      args.append<uint32_t>(C_all);
      args.append<float>(decay_lower_bound_);
      args.append<uint32_t>(flags);
      enc.add_kernel_node_raw(
          fn, dim3(H_ * 4u, L, 1), dim3(128, 1, 1), {}, 0, args.args());
    }

    dispatch_gdp_gate_norm(
        enc, o_tmp, qkv, onw, outputs[0], B_, K, 0u, K, H_, C_conv, C_all, norm_eps_, flags);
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

// ============================================================================
// 5. GdpReplayCommitCuda
// ============================================================================
class GdpReplayCommitCuda final : public Primitive {
 public:
  GdpReplayCommitCuda(Stream s, bool single_lane, uint32_t lane_idx, uint32_t keep_steps)
      : Primitive(s),
        single_lane_(single_lane),
        lane_idx_(lane_idx),
        keep_steps_(keep_steps) {}
  DEFINE_NAME(GdpReplayCommitCuda)

  bool is_equivalent(const Primitive& other) const override {
    if (typeid(*this) != typeid(other)) return false;
    const auto& o = static_cast<const GdpReplayCommitCuda&>(other);
    return single_lane_ == o.single_lane_ && lane_idx_ == o.lane_idx_ &&
        keep_steps_ == o.keep_steps_;
  }

  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    if (single_lane_) return {Shape{inputs[0].shape(1), 64, 128}};
    return {inputs[0].shape()};
  }

  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error("GdpReplayCommitCuda requires CUDA GPU");
  }

  void eval_gpu(const std::vector<array>& inputs, std::vector<array>& outputs) override {
    auto& s = stream();
    auto& enc = cu::get_command_encoder(s);

    array rin = cu::ensure_row_contiguous_aligned<16>(inputs[0], s, enc);
    array kt = cu::ensure_row_contiguous_aligned<16>(inputs[1], s, enc);
    array vt = cu::ensure_row_contiguous_aligned<16>(inputs[2], s, enc);
    array gbt = cu::ensure_row_contiguous_aligned<4>(inputs[3], s, enc);
    std::optional<array> ks;
    if (!single_lane_) {
      ks.emplace(cu::ensure_row_contiguous_aligned<4>(inputs[4], s, enc));
    }

    outputs[0].set_data(cu::malloc_async(outputs[0].nbytes(), enc));

    enc.set_input_array(rin);
    enc.set_input_array(kt);
    enc.set_input_array(vt);
    enc.set_input_array(gbt);
    if (!single_lane_) enc.set_input_array(*ks);
    enc.set_output_array(outputs[0]);

    const uint32_t B = static_cast<uint32_t>(rin.shape(0));
    const uint32_t H = static_cast<uint32_t>(rin.shape(1));
    const uint32_t K = static_cast<uint32_t>(kt.shape(1));
    const uint32_t n_H = static_cast<uint32_t>(kt.shape(3));

    auto fn = gdp_kernel(enc.device(), "nemochonk_gdp_replay_commit");
    ensure_smem_carveout(fn, 0);

    cu::KernelArgs args;
    args.append(rin);
    args.append(kt);
    args.append(vt);
    args.append(gbt);
    if (single_lane_) {
      args.append<CUdeviceptr>(0);
    } else {
      args.append(*ks);
    }
    args.append(outputs[0]);
    args.append<uint32_t>(B);
    args.append<uint32_t>(K);
    args.append<uint32_t>(H);
    args.append<uint32_t>(n_H);
    args.append<uint32_t>(lane_idx_);
    args.append<uint32_t>(keep_steps_);
    args.append<uint32_t>(single_lane_ ? 1u : 0u);
    const uint32_t b_out = single_lane_ ? 1u : B;
    enc.add_kernel_node_raw(
        fn, dim3(H * 4u, b_out, 1), dim3(128, 1, 1), {}, 0, args.args());
  }

 private:
  bool single_lane_;
  uint32_t lane_idx_;
  uint32_t keep_steps_;
};

// ============================================================================
// 6. GdpReplayCommitLanesCuda (zero-copy multi-lane, 8 lanes per launch)
// ============================================================================
class GdpReplayCommitLanesCuda final : public Primitive {
 public:
  GdpReplayCommitLanesCuda(
      Stream s,
      uint32_t B,
      uint32_t H,
      uint32_t K,
      uint32_t n_H,
      uint32_t C_conv,
      std::vector<uint32_t> keep_steps)
      : Primitive(s),
        B_(B),
        H_(H),
        K_(K),
        n_H_(n_H),
        C_conv_(C_conv),
        keep_steps_(std::move(keep_steps)) {}
  DEFINE_NAME(GdpReplayCommitLanesCuda)

  bool is_equivalent(const Primitive& other) const override {
    if (typeid(*this) != typeid(other)) return false;
    const auto& o = static_cast<const GdpReplayCommitLanesCuda&>(other);
    return B_ == o.B_ && H_ == o.H_ && K_ == o.K_ && n_H_ == o.n_H_ &&
        C_conv_ == o.C_conv_ && keep_steps_ == o.keep_steps_;
  }

  std::vector<Shape> output_shapes(const std::vector<array>&) override {
    const int H = static_cast<int>(H_);
    const int C_conv = static_cast<int>(C_conv_);
    std::vector<Shape> out;
    out.reserve(2u * B_);
    for (uint32_t i = 0u; i < B_; ++i) out.push_back(Shape{3, C_conv});
    for (uint32_t i = 0u; i < B_; ++i) out.push_back(Shape{H, 64, 128});
    return out;
  }

  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error("GdpReplayCommitLanesCuda requires CUDA GPU");
  }

  void eval_gpu(const std::vector<array>& inputs, std::vector<array>& outputs) override {
    // inputs: [k_hat_tape, v_tape, g_beta_tape, conv_state_tape,
    //          conv_in_0..B-1, rec_in_0..B-1]
    // outputs: [conv_out_0..B-1, rec_out_0..B-1]
    auto& s = stream();
    auto& enc = cu::get_command_encoder(s);

    array kt = cu::ensure_row_contiguous_aligned<16>(inputs[0], s, enc);
    array vt = cu::ensure_row_contiguous_aligned<16>(inputs[1], s, enc);
    array gbt = cu::ensure_row_contiguous_aligned<4>(inputs[2], s, enc);
    array ct = cu::ensure_row_contiguous_aligned<16>(inputs[3], s, enc);

    // Multi-output `array::make_arrays` stores a copy of `inputs` on every sibling,
    // which inflates `array_desc_.use_count()` to `>= 2 * B` and would otherwise force
    // `is_donatable()` to false even when no external handle/checkpoint retains the
    // input. When no output is a tracer, clear sibling copies of `inputs` (keeping the
    // primary `inputs` vector intact) so `mlx::core::is_donatable()` reflects true
    // external ownership.
    bool any_tracer = false;
    for (const auto& o : outputs) {
      if (o.is_tracer()) {
        any_tracer = true;
        break;
      }
    }
    if (!any_tracer) {
      for (auto& o : outputs) {
        if (&o.inputs() != &inputs) {
          o.inputs().clear();
        }
      }
    }

    auto is_dense_gpu_aligned16 = [&](const array& raw, const array& dst) -> bool {
      if (any_tracer || raw.is_tracer()) return false;
      if (!raw.flags().row_contiguous || raw.offset() != 0 ||
          raw.shape() != dst.shape() || raw.dtype() != dst.dtype()) {
        return false;
      }
      const auto* cbuf =
          raw.data_shared_ptr() != nullptr
              ? static_cast<const cu::CudaBuffer*>(raw.buffer().ptr())
              : nullptr;
      const bool device_resident =
          cbuf != nullptr &&
          (cbuf->device == enc.device().cuda_device() ||
           (cbuf->device == -1 && enc.device().concurrent_managed_access()));
      if (!device_resident) return false;
      return (reinterpret_cast<uintptr_t>(mlx::core::gpu_ptr<void>(raw)) & 15u) == 0u;
    };

    auto can_readonly_alias = [&](const array& raw, const array& dst) -> bool {
      return is_dense_gpu_aligned16(raw, dst) &&
          raw.buffer_size() <= mlx::core::max_reusable_buffer_size(dst.nbytes());
    };

    auto can_donate_inplace = [&](const array& raw, const array& dst) -> bool {
      return is_dense_gpu_aligned16(raw, dst) && mlx::core::is_donatable(raw, dst);
    };

    std::vector<array> conv_ins;
    std::vector<array> rec_ins;
    std::vector<uint8_t> conv_mode(B_, 0u);  // 0=fresh, 1=donated inplace, 2=keep0 readonly alias
    std::vector<uint8_t> rec_mode(B_, 0u);   // 0=fresh, 1=donated inplace, 2=keep0 readonly alias
    conv_ins.reserve(B_);
    rec_ins.reserve(B_);
    for (uint32_t i = 0u; i < B_; ++i) {
      const array& raw_c = inputs[4u + i];
      const array& raw_r = inputs[4u + B_ + i];
      const uint32_t keep = std::min<uint32_t>(keep_steps_[i], K_);

      if (keep == 0u && can_readonly_alias(raw_c, outputs[i])) {
        outputs[i].copy_shared_buffer(raw_c);
        conv_ins.push_back(raw_c);
        conv_mode[i] = 2u;
      } else if (keep > 0u && can_donate_inplace(raw_c, outputs[i])) {
        outputs[i].copy_shared_buffer(raw_c);
        conv_ins.push_back(raw_c);
        conv_mode[i] = 1u;
      } else {
        conv_ins.push_back(cu::ensure_row_contiguous_aligned<16>(raw_c, s, enc));
        outputs[i].set_data(cu::malloc_async(outputs[i].nbytes(), enc));
      }

      if (keep == 0u && can_readonly_alias(raw_r, outputs[B_ + i])) {
        outputs[B_ + i].copy_shared_buffer(raw_r);
        rec_ins.push_back(raw_r);
        rec_mode[i] = 2u;
      } else if (keep > 0u && can_donate_inplace(raw_r, outputs[B_ + i])) {
        outputs[B_ + i].copy_shared_buffer(raw_r);
        rec_ins.push_back(raw_r);
        rec_mode[i] = 1u;
      } else {
        rec_ins.push_back(cu::ensure_row_contiguous_aligned<16>(raw_r, s, enc));
        outputs[B_ + i].set_data(cu::malloc_async(outputs[B_ + i].nbytes(), enc));
      }
    }

    auto fn = gdp_kernel(enc.device(), "nemochonk_gdp_replay_commit_lanes");
    ensure_smem_carveout(fn, 0);

    for (uint32_t b0 = 0u; b0 < B_; b0 += 8u) {
      const uint32_t L = std::min<uint32_t>(8u, B_ - b0);
      bool all_noop = true;
      for (uint32_t li = 0u; li < L; ++li) {
        const size_t lane = static_cast<size_t>(b0 + li);
        if (conv_mode[lane] != 2u || rec_mode[lane] != 2u) {
          all_noop = false;
          break;
        }
      }
      if (all_noop) continue;

      PtrArray8 conv_in_ptrs{};
      PtrArray8 rec_in_ptrs{};
      PtrArray8 conv_out_ptrs{};
      PtrArray8 rec_out_ptrs{};
      U32Array8 keep_chunk{};

      enc.set_input_array(kt);
      enc.set_input_array(vt);
      enc.set_input_array(gbt);
      enc.set_input_array(ct);
      for (uint32_t li = 0u; li < L; ++li) {
        const size_t lane = static_cast<size_t>(b0 + li);
        if (conv_mode[lane] == 0u) {
          enc.set_input_array(conv_ins[lane]);
          enc.set_output_array(outputs[lane]);
        } else if (conv_mode[lane] == 1u) {
          enc.set_output_array(outputs[lane]);
        }
        if (rec_mode[lane] == 0u) {
          enc.set_input_array(rec_ins[lane]);
          enc.set_output_array(outputs[B_ + lane]);
        } else if (rec_mode[lane] == 1u) {
          enc.set_output_array(outputs[B_ + lane]);
        }
        conv_in_ptrs.p[li] = dev_ptr_u64(conv_ins[lane]);
        rec_in_ptrs.p[li] = dev_ptr_u64(rec_ins[lane]);
        conv_out_ptrs.p[li] = dev_ptr_u64(outputs[lane]);
        rec_out_ptrs.p[li] = dev_ptr_u64(outputs[B_ + lane]);
        keep_chunk.v[li] = keep_steps_[lane];
      }

      cu::KernelArgs args;
      args.append(kt);
      args.append(vt);
      args.append(gbt);
      args.append(ct);
      args.append_ptr(&conv_in_ptrs);
      args.append_ptr(&rec_in_ptrs);
      args.append_ptr(&conv_out_ptrs);
      args.append_ptr(&rec_out_ptrs);
      args.append_ptr(&keep_chunk);
      args.append<uint32_t>(L);
      args.append<uint32_t>(b0);
      args.append<uint32_t>(K_);
      args.append<uint32_t>(H_);
      args.append<uint32_t>(n_H_);
      args.append<uint32_t>(C_conv_);
      enc.add_kernel_node_raw(
          fn, dim3(H_ * 4u, L, 1), dim3(128, 1, 1), {}, 0, args.args());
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

// ============================================================================
// 7. GdpPrefillCuda (short-T exact FP32 + long-T chunked Tensor Core WY scan)
// ============================================================================
class GdpPrefillCuda final : public Primitive {
 public:
  GdpPrefillCuda(
      Stream s,
      uint32_t H,
      uint32_t n_H,
      float decay_lower_bound,
      float norm_eps,
      bool has_conv_in,
      bool has_rec_in,
      bool norm_shared,
      bool out_2d)
      : Primitive(s),
        H_(H),
        n_H_(n_H),
        decay_lower_bound_(decay_lower_bound),
        norm_eps_(norm_eps),
        has_conv_in_(has_conv_in),
        has_rec_in_(has_rec_in),
        norm_shared_(norm_shared),
        out_2d_(out_2d) {}
  DEFINE_NAME(GdpPrefillCuda)

  bool is_equivalent(const Primitive& other) const override {
    if (typeid(*this) != typeid(other)) return false;
    const auto& o = static_cast<const GdpPrefillCuda&>(other);
    return H_ == o.H_ && n_H_ == o.n_H_ && decay_lower_bound_ == o.decay_lower_bound_ &&
        norm_eps_ == o.norm_eps_ && has_conv_in_ == o.has_conv_in_ &&
        has_rec_in_ == o.has_rec_in_ && norm_shared_ == o.norm_shared_ &&
        out_2d_ == o.out_2d_;
  }

  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    const int H = static_cast<int>(H_);
    const int C_conv = static_cast<int>(H_ * (128u + n_H_ * 128u + n_H_ * 64u));
    if (out_2d_) {
      const int T = inputs[0].shape(0);
      return {
          Shape{T, H * 64},
          Shape{3, C_conv},
          Shape{H, 64, 128},
      };
    }
    const int B = inputs[0].shape(0);
    const int T = inputs[0].shape(1);
    return {
        Shape{B, T, H * 64},
        Shape{B, 3, C_conv},
        Shape{B, H, 64, 128},
    };
  }

  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error("GdpPrefillCuda requires CUDA GPU");
  }

  void eval_gpu(const std::vector<array>& inputs, std::vector<array>& outputs) override {
    auto& s = stream();
    auto& enc = cu::get_command_encoder(s);

    const bool any_tracer = clear_sibling_inputs_if_not_tracer(inputs, outputs);

    const uint32_t B = out_2d_ ? 1u : static_cast<uint32_t>(inputs[0].shape(0));
    const uint32_t T = out_2d_
        ? static_cast<uint32_t>(inputs[0].shape(0))
        : static_cast<uint32_t>(inputs[0].shape(1));
    const uint32_t C_all = static_cast<uint32_t>(
        out_2d_ ? inputs[0].shape(1) : inputs[0].shape(2));
    const uint32_t C_conv = H_ * (128u + n_H_ * 128u + n_H_ * 64u);
    const uint32_t C_db = H_ * (1u + n_H_);

    auto [qkv, ld_qkv] = prepare_prefill_qkv(inputs[0], B, T, C_all, s, enc);
    auto [db, ld_db] = prepare_prefill_db(inputs[1], B, T, C_db, s, enc);
    array cw = align_conv_w(inputs[2], s, enc);
    array alog = cu::ensure_row_contiguous_aligned<4>(inputs[3], s, enc);
    array dtb = cu::ensure_row_contiguous_aligned<4>(inputs[4], s, enc);
    array onw = align_bf16_or_f32_scalar(inputs[5], s, enc);

    const uint32_t chunk_cap = (T >= 32u)
        ? std::min<uint32_t>(T, std::max<uint32_t>(512u, 2048u / std::max<uint32_t>(1u, B)))
        : T;
    const uint32_t num_chunks = (T >= 32u) ? ((T + chunk_cap - 1u) / chunk_cap) : 1u;

    // conv_state donation is safe ONLY when no two CTAs concurrently read conv_state_in
    // and write conv_state_out:
    //   - T == 1: decode_vsplit4 (v_splits == 4) -> NEVER donate conv_state
    //   - 2 <= T < 32: decode_batch (v_splits == 1) -> safe
    //   - T >= 32: safe when single 32-token prep tile (T == 32) or multi-chunk
    //     (chunk 0 reads conv_state_in while last chunk writes conv_state_out at t0 >= 512).
    const bool allow_conv_donate =
        has_conv_in_ &&
        ((T >= 2u && T < 32u) || (T >= 32u && (T <= 32u || num_chunks > 1u)));

    outputs[0].set_data(cu::malloc_async(outputs[0].nbytes(), enc));

    size_t next_idx = 6u;
    std::optional<array> cin;
    std::optional<array> rin;
    bool conv_donated = false;
    bool rec_donated = false;
    if (has_conv_in_) {
      const array& raw_c = inputs[next_idx++];
      if (allow_conv_donate && can_donate_inplace(raw_c, outputs[1], any_tracer, enc)) {
        outputs[1].copy_shared_buffer(raw_c);
        cin.emplace(raw_c);
        conv_donated = true;
      } else {
        cin.emplace(cu::ensure_row_contiguous_aligned<16>(raw_c, s, enc));
        outputs[1].set_data(cu::malloc_async(outputs[1].nbytes(), enc));
      }
    } else {
      outputs[1].set_data(cu::malloc_async(outputs[1].nbytes(), enc));
    }
    if (has_rec_in_) {
      const array& raw_r = inputs[next_idx++];
      // rec_state in-place donation is 100% alias-safe across T == 1, short-T, and long-T.
      if (can_donate_inplace(raw_r, outputs[2], any_tracer, enc)) {
        outputs[2].copy_shared_buffer(raw_r);
        rin.emplace(raw_r);
        rec_donated = true;
      } else {
        rin.emplace(cu::ensure_row_contiguous_aligned<16>(raw_r, s, enc));
        outputs[2].set_data(cu::malloc_async(outputs[2].nbytes(), enc));
      }
    } else {
      outputs[2].set_data(cu::malloc_async(outputs[2].nbytes(), enc));
    }

    // Fast exact FP32 path for short sequences T < 32 (zero prefill scratch DRAM).
    if (T < 32u) {
      uint32_t flags = (1u << 7u);
      if (has_conv_in_) flags |= (1u << 1u);
      if (has_rec_in_) flags |= (1u << 2u);
      if (db.dtype() == mlx::core::float32) flags |= (1u << 3u);
      if (cw.dtype() == mlx::core::float32) flags |= (1u << 4u);
      if (onw.dtype() == mlx::core::float32) flags |= (1u << 5u);
      if (norm_shared_) flags |= (1u << 6u);

      if (T == 1u) {
        auto [o_tmp, done_cnt] = borrow_o_tmp_and_done_cnt(
            enc, s, static_cast<size_t>(B) * H_ * 64u, static_cast<size_t>(B) * H_);
        auto fn = gdp_kernel(enc.device(), "nemochonk_gdp_decode_vsplit4");
        ensure_smem_carveout(fn, 0);

        enc.set_input_array(qkv);
        enc.set_input_array(db);
        enc.set_input_array(cw);
        enc.set_input_array(alog);
        enc.set_input_array(dtb);
        enc.set_input_array(onw);
        if (has_conv_in_) enc.set_input_array(*cin);
        if (has_rec_in_ && !rec_donated) enc.set_input_array(*rin);
        enc.set_output_array(o_tmp);
        enc.set_output_array(done_cnt);
        enc.set_output_array(outputs[0]);
        enc.set_output_array(outputs[1]);
        enc.set_output_array(outputs[2]);

        cu::KernelArgs args;
        args.append(qkv);
        args.append(db);
        args.append(cw);
        args.append(alog);
        args.append(dtb);
        args.append(onw);
        if (has_conv_in_) args.append(*cin); else args.append<CUdeviceptr>(0);
        if (has_rec_in_) args.append(*rin); else args.append<CUdeviceptr>(0);
        args.append(o_tmp);
        args.append(done_cnt);
        args.append(outputs[0]);
        args.append(outputs[1]);
        args.append(outputs[2]);
        args.append<uint32_t>(B);
        args.append<uint32_t>(H_);
        args.append<uint32_t>(n_H_);
        args.append<uint32_t>(C_conv);
        args.append<uint32_t>(ld_qkv);
        args.append<uint32_t>(ld_db);
        args.append<float>(decay_lower_bound_);
        args.append<float>(norm_eps_);
        args.append<uint32_t>(flags);
        enc.add_kernel_node_raw(
            fn, dim3(H_ * 4u, B, 1), dim3(128, 1, 1), {}, 0, args.args());
        return;
      }

      auto fn = gdp_kernel(enc.device(), "nemochonk_gdp_decode_batch");
      ensure_smem_carveout(fn, 0);

      enc.set_input_array(qkv);
      enc.set_input_array(db);
      enc.set_input_array(cw);
      enc.set_input_array(alog);
      enc.set_input_array(dtb);
      enc.set_input_array(onw);
      if (has_conv_in_ && !conv_donated) enc.set_input_array(*cin);
      if (has_rec_in_ && !rec_donated) enc.set_input_array(*rin);
      enc.set_output_array(outputs[0]);
      enc.set_output_array(outputs[1]);
      enc.set_output_array(outputs[2]);

      cu::KernelArgs args;
      args.append(qkv);
      args.append(db);
      args.append(cw);
      args.append(alog);
      args.append(dtb);
      args.append(onw);
      if (has_conv_in_) args.append(*cin); else args.append<CUdeviceptr>(0);
      if (has_rec_in_) args.append(*rin); else args.append<CUdeviceptr>(0);
      args.append(outputs[0]);
      args.append(outputs[1]);
      args.append(outputs[2]);
      args.append<CUdeviceptr>(0);
      args.append<CUdeviceptr>(0);
      args.append<uint32_t>(B);
      args.append<uint32_t>(T);
      args.append<uint32_t>(H_);
      args.append<uint32_t>(n_H_);
      args.append<uint32_t>(C_conv);
      args.append<uint32_t>(ld_qkv);
      args.append<uint32_t>(ld_db);
      args.append<float>(decay_lower_bound_);
      args.append<float>(norm_eps_);
      args.append<uint32_t>(flags);
      enc.add_kernel_node_raw(fn, dim3(H_, B, 1), dim3(256, 1, 1), {}, 0, args.args());
      return;
    }

    // Long-T path (T >= 32): chunked Tensor Core WY scan (n_H == 3 && decay_lb <= 0)
    // or v_splits = 4 register-resident scan fallback.
    const bool use_wy_tc = (n_H_ == 3u && decay_lower_bound_ <= 0.0f &&
                            enc.device().compute_capability_major() >= 8);

    const size_t need_bth = static_cast<size_t>(B) * chunk_cap * H_;
    const size_t need_bthn = need_bth * n_H_;
    const size_t need_bh = static_cast<size_t>(B) * H_;

    auto& ws = get_gdp_workspace(enc.device().cuda_device(), s.index);
    uint64_t my_prefill_gen = 0;
    size_t prefill_bytes = 0;
    std::optional<array> q_hat_ref, k_hat_ref, v_act_ref, g_buf_ref, beta_buf_ref, o_tmp_ref;
    std::optional<array> ping_ref, pong_ref;
    {
      std::lock_guard<std::mutex> lk(ws.mu);
      ws.ensure_prefill_locked(
          need_bth, need_bthn, need_bh, num_chunks > 1u, num_chunks > 2u, enc);
      my_prefill_gen = ++ws.prefill_use_gen;
      prefill_bytes = ws.prefill_allocated_bytes_locked();
      q_hat_ref = ws.q_hat;
      k_hat_ref = ws.k_hat;
      v_act_ref = ws.v_act;
      g_buf_ref = ws.g_buf;
      beta_buf_ref = ws.beta_buf;
      o_tmp_ref = ws.prefill_o_tmp;
      if (num_chunks > 1u) ping_ref = ws.state_ping;
      if (num_chunks > 2u) pong_ref = ws.state_pong;
    }

    const array& q_hat = *q_hat_ref;
    const array& k_hat = *k_hat_ref;
    const array& v_act = *v_act_ref;
    const array& g_buf = *g_buf_ref;
    const array& beta_buf = *beta_buf_ref;
    const array& o_tmp = *o_tmp_ref;
    enc.add_temporary(q_hat);
    enc.add_temporary(k_hat);
    enc.add_temporary(v_act);
    enc.add_temporary(g_buf);
    enc.add_temporary(beta_buf);
    enc.add_temporary(o_tmp);
    if (ping_ref) enc.add_temporary(*ping_ref);
    if (pong_ref) enc.add_temporary(*pong_ref);
    schedule_gdp_prefill_idle_release(ws, my_prefill_gen, prefill_bytes, enc);

    auto fn_prep = gdp_kernel(enc.device(), "nemochonk_gdp_prefill_conv_prep");
    ensure_smem_carveout(fn_prep, 0);
    auto fn_scan = gdp_kernel(
        enc.device(),
        use_wy_tc ? "nemochonk_gdp_prefill_wy_scan_tc" : "nemochonk_gdp_prefill_scan");
    ensure_smem_carveout(fn_scan, use_wy_tc ? 100 : 0);

    const uint32_t total_vecs = H_ * (1u + n_H_) + (H_ * n_H_ + 1u) / 2u;
    uint32_t base_flags = 0u;
    if (has_conv_in_) base_flags |= (1u << 1u);
    if (db.dtype() == mlx::core::float32) base_flags |= (1u << 3u);
    if (cw.dtype() == mlx::core::float32) base_flags |= (1u << 4u);
    if (onw.dtype() == mlx::core::float32) base_flags |= (1u << 5u);
    if (norm_shared_) base_flags |= (1u << 6u);

    uint32_t chunk_idx = 0u;
    for (uint32_t t0 = 0u; t0 < T; ++chunk_idx) {
      const uint32_t tc = std::min<uint32_t>(chunk_cap, T - t0);
      const bool is_first = (t0 == 0u);
      const bool is_last = (t0 + tc == T);

      uint32_t chunk_flags = base_flags;
      if (!is_first || has_rec_in_) chunk_flags |= (1u << 2u);
      if (is_last) chunk_flags |= (1u << 7u);
      if (use_wy_tc) chunk_flags |= (1u << 8u);  // emit raw g_log <= 0 for WY TC scan

      // Dispatch 1: Conv + SiLU + L2-norm + Gate prep
      {
        const uint32_t num_t_tiles = (tc + 31u) / 32u;
        const uint32_t prep_tgs = std::max<uint32_t>(
            (total_vecs * num_t_tiles + 7u) / 8u, (tc * H_ + 255u) / 256u);

        enc.set_input_array(qkv);
        enc.set_input_array(db);
        enc.set_input_array(cw);
        enc.set_input_array(alog);
        enc.set_input_array(dtb);
        // Only chunk 0 reads conv_state_in (subsequent chunks start at t0 >= 512 >= 3).
        if (is_first && has_conv_in_ && !(is_last && conv_donated)) {
          enc.set_input_array(*cin);
        }
        enc.set_output_array(q_hat);
        enc.set_output_array(k_hat);
        enc.set_output_array(v_act);
        enc.set_output_array(g_buf);
        enc.set_output_array(beta_buf);
        if (is_last) enc.set_output_array(outputs[1]);

        cu::KernelArgs args;
        args.append(qkv);
        args.append(db);
        args.append(cw);
        args.append(alog);
        args.append(dtb);
        if (is_first && has_conv_in_) args.append(*cin); else args.append<CUdeviceptr>(0);
        args.append(q_hat);
        args.append(k_hat);
        args.append(v_act);
        args.append(g_buf);
        args.append(beta_buf);
        if (is_last) args.append(outputs[1]); else args.append<CUdeviceptr>(0);
        args.append<uint32_t>(B);
        args.append<uint32_t>(tc);
        args.append<uint32_t>(t0);
        args.append<uint32_t>(T);
        args.append<uint32_t>(H_);
        args.append<uint32_t>(n_H_);
        args.append<uint32_t>(C_conv);
        args.append<uint32_t>(ld_qkv);
        args.append<uint32_t>(ld_db);
        args.append<float>(decay_lower_bound_);
        args.append<uint32_t>(chunk_flags);
        enc.add_kernel_node_raw(
            fn_prep, dim3(prep_tgs, B, 1), dim3(256, 1, 1), {}, 0, args.args());
      }

      // Dispatch 2: WY Tensor Core scan or v_splits = 4 SIMD scan
      {
        const array& scan_out = is_last
            ? outputs[2]
            : (((chunk_idx & 1u) == 0u) ? *ping_ref : *pong_ref);
        const array* scan_in_ptr = nullptr;
        if (is_first) {
          if (has_rec_in_) scan_in_ptr = &(*rin);
        } else {
          scan_in_ptr = (((chunk_idx - 1u) & 1u) == 0u) ? &(*ping_ref) : &(*pong_ref);
        }

        // Mark scratch inputs as output dependencies too so subsequent chunks/layers
        // cannot overwrite them before Dispatch 2 finishes reading.
        enc.set_output_array(q_hat);
        enc.set_output_array(k_hat);
        enc.set_output_array(v_act);
        enc.set_output_array(g_buf);
        enc.set_output_array(beta_buf);
        if (scan_in_ptr) {
          if (!is_first) {
            enc.set_output_array(*scan_in_ptr);
          } else if (!(is_last && rec_donated)) {
            enc.set_input_array(*scan_in_ptr);
          }
        }
        enc.set_output_array(o_tmp);
        enc.set_output_array(scan_out);

        cu::KernelArgs args;
        args.append(q_hat);
        args.append(k_hat);
        args.append(v_act);
        args.append(g_buf);
        args.append(beta_buf);
        if (scan_in_ptr) args.append(*scan_in_ptr); else args.append<CUdeviceptr>(0);
        args.append(o_tmp);
        args.append(scan_out);
        args.append<uint32_t>(B);
        args.append<uint32_t>(tc);
        args.append<uint32_t>(H_);
        if (!use_wy_tc) {
          args.append<uint32_t>(n_H_);
        }
        args.append<uint32_t>(chunk_flags);
        enc.add_kernel_node_raw(
            fn_scan, dim3(H_ * 4u, B, 1), dim3(128, 1, 1), {}, 0, args.args());
      }

      // Dispatch 3: Mamba2 output gate + per-head RMSNorm epilogue
      dispatch_gdp_gate_norm(
          enc, o_tmp, qkv, onw, outputs[0], B, tc, t0, T, H_, C_conv, ld_qkv,
          norm_eps_, chunk_flags);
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
  bool out_2d_;
};

}  // namespace

// ============================================================================
// Public C++ Entry Points (declared in cuda/nemochonk/common.h)
// ============================================================================

void precompile_gdp_module(mlx::core::cu::Device& device) {
  (void)gdp_kernel(device, "nemochonk_gdp_decode_vsplit4");
}

bool gdp_decode_batch(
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
  try {
    if (!cuda_gpu_active() || !qkv_gate || !decay_beta || !conv_w || !a_log ||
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

    auto prim = std::make_shared<GdpDecodeBatchCuda>(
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
    std::cerr << "nemochonk_cuda::gdp_decode_batch: " << e.what() << std::endl;
    return false;
  } catch (...) {
    return false;
  }
}

bool gdp_decode_lanes(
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
  try {
    if (!cuda_gpu_active() || !qkv_gate || !decay_beta || !conv_w || !a_log ||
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

    auto prim = std::make_shared<GdpDecodeLanesCuda>(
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
    std::cerr << "nemochonk_cuda::gdp_decode_lanes: " << e.what() << std::endl;
    return false;
  } catch (...) {
    return false;
  }
}

bool gdp_prefill(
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
  try {
    if (!cuda_gpu_active() || !qkv_gate || !decay_beta || !conv_w || !a_log ||
        !dt_bias || !o_norm_w || num_householder < 1u || num_householder > 8u ||
        !std::isfinite(decay_lower_bound) || !std::isfinite(norm_eps) || norm_eps < 0.0f) {
      return false;
    }
    const auto& qkv_a = *reinterpret_cast<array*>(qkv_gate);
    const auto& db_a = *reinterpret_cast<array*>(decay_beta);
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
    if (!was_2d && qkv_a.ndim() != 3) {
      return false;
    }

    const int B = was_2d ? 1 : qkv_a.shape(0);
    const int T = was_2d ? qkv_a.shape(0) : qkv_a.shape(1);
    const int qkv_C = was_2d ? qkv_a.shape(1) : qkv_a.shape(2);
    const int H = static_cast<int>(alog_a.size());
    const int n_H = static_cast<int>(num_householder);
    const int C_conv = H * (128 + n_H * 128 + n_H * 64);
    const int C_all = C_conv + H * 64;
    const int C_db = H * (1 + n_H);

    if (B < 1 || T < 1 || H < 1 || qkv_C != C_all ||
        cw_a.size() != static_cast<size_t>(C_conv) * 4u ||
        dt_a.size() != static_cast<size_t>(H)) {
      return false;
    }
    if (db_a.ndim() == 2) {
      if (B != 1 || db_a.shape(0) != T || db_a.shape(1) != C_db) return false;
    } else if (db_a.ndim() == 3) {
      if (db_a.shape(0) != B || db_a.shape(1) != T || db_a.shape(2) != C_db) return false;
    } else {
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
      if (was_2d) {
        if (cin.ndim() == 2 && cin.shape(0) == 3 && cin.shape(1) == C_conv) {
          // Keep direct 2D array for zero-reshape in-place donation.
        } else if (cin.ndim() == 3 && cin.shape(0) == 1 && cin.shape(1) == 3 &&
                   cin.shape(2) == C_conv) {
          cin = mlx::core::reshape(cin, {3, C_conv});
        } else {
          return false;
        }
      } else {
        if (cin.ndim() == 2 && B == 1 && cin.shape(0) == 3 && cin.shape(1) == C_conv) {
          cin = mlx::core::reshape(cin, {1, 3, C_conv});
        } else if (cin.ndim() != 3 || cin.shape(0) != B || cin.shape(1) != 3 ||
                   cin.shape(2) != C_conv) {
          return false;
        }
      }
      in.push_back(std::move(cin));
    }
    const bool has_rec_in = (rec_state_in != nullptr);
    if (has_rec_in) {
      auto rin = *reinterpret_cast<array*>(rec_state_in);
      if (rin.dtype() != mlx::core::float32) return false;
      if (was_2d) {
        if (rin.ndim() == 3 && rin.shape(0) == H && rin.shape(1) == 64 &&
            rin.shape(2) == 128) {
          // Keep direct 3D array for zero-reshape in-place donation.
        } else if (rin.ndim() == 4 && rin.shape(0) == 1 && rin.shape(1) == H &&
                   rin.shape(2) == 64 && rin.shape(3) == 128) {
          rin = mlx::core::reshape(rin, {H, 64, 128});
        } else {
          return false;
        }
      } else {
        if (rin.ndim() == 3 && B == 1 && rin.shape(0) == H && rin.shape(1) == 64 &&
            rin.shape(2) == 128) {
          rin = mlx::core::reshape(rin, {1, H, 64, 128});
        } else if (rin.ndim() != 4 || rin.shape(0) != B || rin.shape(1) != H ||
                   rin.shape(2) != 64 || rin.shape(3) != 128) {
          return false;
        }
      }
      in.push_back(std::move(rin));
    }

    auto stream = mlx::core::default_stream(mlx::core::Device::gpu);
    auto prim = std::make_shared<GdpPrefillCuda>(
        stream, static_cast<uint32_t>(H), num_householder,
        decay_lower_bound, norm_eps, has_conv_in, has_rec_in, norm_shared, was_2d);
    std::vector<Shape> out_shapes = was_2d
        ? std::vector<Shape>{Shape{T, H * 64}, Shape{3, C_conv}, Shape{H, 64, 128}}
        : std::vector<Shape>{Shape{B, T, H * 64}, Shape{B, 3, C_conv}, Shape{B, H, 64, 128}};
    auto res = array::make_arrays(
        std::move(out_shapes),
        {mlx::core::bfloat16, mlx::core::bfloat16, mlx::core::float32},
        prim, std::move(in));

    auto oy = std::make_unique<array>(std::move(res[0]));
    auto oc = std::make_unique<array>(std::move(res[1]));
    auto or_s = std::make_unique<array>(std::move(res[2]));
    *out_y = reinterpret_cast<mlx_array*>(oy.release());
    *out_conv_state = reinterpret_cast<mlx_array*>(oc.release());
    *out_rec_state = reinterpret_cast<mlx_array*>(or_s.release());
    return true;
  } catch (const std::exception& e) {
    std::cerr << "nemochonk_cuda::gdp_prefill: " << e.what() << std::endl;
    return false;
  } catch (...) {
    return false;
  }
}

bool gdp_verify_deferred(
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
  try {
    if (!cuda_gpu_active() || !qkv_gate || !decay_beta || !conv_w || !a_log ||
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
    auto prim = std::make_shared<GdpVerifyDeferredCuda>(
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
    std::cerr << "nemochonk_cuda::gdp_verify_deferred: " << e.what() << std::endl;
    return false;
  } catch (...) {
    return false;
  }
}

bool gdp_verify_deferred_lanes(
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
  try {
    if (!cuda_gpu_active() || !qkv_gate || !decay_beta || !conv_w || !a_log ||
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
    auto prim = std::make_shared<GdpVerifyDeferredLanesCuda>(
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
    std::cerr << "nemochonk_cuda::gdp_verify_deferred_lanes: " << e.what() << std::endl;
    return false;
  } catch (...) {
    return false;
  }
}

mlx_array* gdp_replay_commit(
    mlx_array* rec_state_in,
    mlx_array* k_hat_tape,
    mlx_array* v_tape,
    mlx_array* g_beta_tape,
    mlx_array* keep_steps) {
  try {
    if (!cuda_gpu_active() || !rec_state_in || !k_hat_tape || !v_tape ||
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
    auto prim = std::make_shared<GdpReplayCommitCuda>(stream, false, 0u, 0u);
    auto res = array::make_arrays(
        {rin.shape()}, {mlx::core::float32}, prim, {rin, kt, vt, gbt, ks});
    return reinterpret_cast<mlx_array*>(new array(std::move(res[0])));
  } catch (const std::exception& e) {
    std::cerr << "nemochonk_cuda::gdp_replay_commit: " << e.what() << std::endl;
    return nullptr;
  } catch (...) {
    return nullptr;
  }
}

mlx_array* gdp_replay_commit_lane(
    mlx_array* rec_state_in,
    mlx_array* k_hat_tape,
    mlx_array* v_tape,
    mlx_array* g_beta_tape,
    uint32_t lane_idx,
    uint32_t keep_steps) {
  try {
    if (!cuda_gpu_active() || !rec_state_in || !k_hat_tape || !v_tape || !g_beta_tape) {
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
    auto prim = std::make_shared<GdpReplayCommitCuda>(stream, true, lane_idx, keep_steps);
    auto res = array::make_arrays(
        {Shape{H, 64, 128}}, {mlx::core::float32}, prim, {rin, kt, vt, gbt});
    return reinterpret_cast<mlx_array*>(new array(std::move(res[0])));
  } catch (const std::exception& e) {
    std::cerr << "nemochonk_cuda::gdp_replay_commit_lane: " << e.what() << std::endl;
    return nullptr;
  } catch (...) {
    return nullptr;
  }
}

bool gdp_replay_commit_lanes(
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
  try {
    if (!cuda_gpu_active() || !rec_states_in || !conv_states_in || !k_hat_tape ||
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

    auto prim = std::make_shared<GdpReplayCommitLanesCuda>(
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
    std::cerr << "nemochonk_cuda::gdp_replay_commit_lanes: " << e.what() << std::endl;
    return false;
  } catch (...) {
    return false;
  }
}

}  // namespace mlx_node::nemochonk_cuda

#endif  // MLX_NODE_CUDA_ENABLED
