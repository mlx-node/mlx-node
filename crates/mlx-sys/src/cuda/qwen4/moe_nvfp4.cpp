#include "cuda/qwen4/common.h"

#ifdef MLX_NODE_CUDA_ENABLED
#include "cuda/cuda_workspace_registry.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <unordered_map>
#include <vector>

namespace mlx::core::qwen4_ops {
namespace {

using namespace mlx_node::qwen4_cuda;

constexpr int kNvMaxExperts = 512;
constexpr int kNvMaxTopK = 16;
constexpr int kRegime2BaseMaxM = 32;
constexpr int kRegime2SparseMaxM = 64; // Sparse short prefill (P <= 2*E -> avg <= 2 tok/expert)
constexpr int kPrefillHotThresh = 32;  // Hot bucket: cnt > 32 (BM=128), Cold: 1..32 (BM=32)
constexpr size_t kNvIdleResidentBytes = 32ULL << 20;

static const char qwen4_moe_nvfp4_source[] =
#include "cuda/ptx_helpers.cu.inc"
#include "cuda/qwen4_moe_nvfp4.cu.inc"
    ;

inline void ensure_smem_carveout(CUfunction fn, int carveout_pct) {
  static std::mutex mu;
  static auto* done = new std::unordered_map<CUfunction, int>();
  std::lock_guard<std::mutex> lk(mu);
  auto it = done->find(fn);
  if (it != done->end() && it->second == carveout_pct) {
    return;
  }
  cuFuncSetAttribute(
      fn, CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT, carveout_pct);
  (*done)[fn] = carveout_pct;
}

inline int nv_device_sm_count(int cuda_dev) {
  static std::mutex mu;
  static auto* cache = new std::unordered_map<int, int>();
  std::lock_guard<std::mutex> lk(mu);
  auto it = cache->find(cuda_dev);
  if (it != cache->end()) {
    return it->second;
  }
  int sm = 0;
  CUdevice dev = 0;
  if (cuDeviceGet(&dev, cuda_dev) != CUDA_SUCCESS ||
      cuDeviceGetAttribute(
          &sm, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, dev) != CUDA_SUCCESS ||
      sm <= 0) {
    sm = 48;
  }
  (*cache)[cuda_dev] = sm;
  return sm;
}

inline uint32_t nv_persistent_grid(
    CUfunction fn, int cuda_dev, int threads, int max_units) {
  if (max_units <= 0) return 1u;
  static std::mutex mu;
  static auto* occ_cache = new std::unordered_map<CUfunction, int>();
  int bpsm = 0;
  {
    std::lock_guard<std::mutex> lk(mu);
    auto it = occ_cache->find(fn);
    if (it != occ_cache->end()) {
      bpsm = it->second;
    } else {
      if (cuOccupancyMaxActiveBlocksPerMultiprocessor(&bpsm, fn, threads, 0) !=
              CUDA_SUCCESS ||
          bpsm <= 0) {
        bpsm = (threads >= 256) ? 2 : 4;
      }
      (*occ_cache)[fn] = bpsm;
    }
  }
  const int sm = nv_device_sm_count(cuda_dev);
  return static_cast<uint32_t>(std::min(max_units, std::max(1, sm * bpsm)));
}

// Persistent per-(device, stream) workspace for Qwen4MoeNvfp4Cuda.
// Keeps decode/verify workspaces (`m1_*`, `few_*`) and moderate prefill
// workspaces (`<= 32 MiB`) resident for CUDA Graph pointer stability and zero
// cold-realloc churn across back-to-back prefills, releasing only oversized
// burst prefill buffers (`> 32 MiB`) on stream idle.
struct Qwen4MoeNvfp4Workspace {
  std::mutex mu;
  uint64_t use_gen = 0;
  uint64_t pf_use_gen = 0;

  // M == 1 decode buffer
  int cap_m1_k = 0;
  int cap_m1_i = 0;
  std::optional<array> m1_mid;

  // M in 2..=32 (or 33..=64 when P <= 2*E) few-token buffers
  int cap_few_e = 0;
  int cap_few_p = 0;
  int cap_few_h = 0;
  int cap_few_i = 0;
  std::optional<array> few_unique_experts;
  std::optional<array> few_bucket_offsets;
  std::optional<array> few_pair_indices;
  std::optional<array> few_pair_tokens;
  std::optional<array> few_num_unique;
  std::optional<array> few_mid;
  std::optional<array> few_down_out;

  // M > 32 prefill buffers
  int cap_pf_m = 0;
  int cap_pf_p = 0;
  int cap_pf_h = 0;
  int cap_pf_i = 0;
  int cap_pf_tiles = 0;
  bool cap_pf_fp4 = false;
  std::optional<array> pf_sorted_tokens;
  std::optional<array> pf_sorted_weights;
  std::optional<array> pf_pair_to_sorted;
  std::optional<array> pf_tile_expert;
  std::optional<array> pf_tile_begin;
  std::optional<array> pf_tile_end;
  std::optional<array> pf_num_tiles;
  std::optional<array> pf_xq;
  std::optional<array> pf_xs;
  std::optional<array> pf_x_inv_g;
  std::optional<array> pf_mid_q;
  std::optional<array> pf_mid_s;
  std::optional<array> pf_accum_f32;
  std::optional<array> pf_mid_bf16;
  std::optional<array> pf_down_out;

  static size_t opt_bytes(const std::optional<array>& a) {
    return a ? a->nbytes() : 0;
  }

  size_t prefill_bytes_locked() const {
    return opt_bytes(pf_sorted_tokens) + opt_bytes(pf_sorted_weights) +
        opt_bytes(pf_pair_to_sorted) + opt_bytes(pf_tile_expert) +
        opt_bytes(pf_tile_begin) + opt_bytes(pf_tile_end) +
        opt_bytes(pf_num_tiles) + opt_bytes(pf_xq) + opt_bytes(pf_xs) +
        opt_bytes(pf_x_inv_g) + opt_bytes(pf_mid_q) + opt_bytes(pf_mid_s) +
        opt_bytes(pf_accum_f32) + opt_bytes(pf_mid_bf16) +
        opt_bytes(pf_down_out);
  }

  void reset_prefill_locked() {
    pf_sorted_tokens.reset();
    pf_sorted_weights.reset();
    pf_pair_to_sorted.reset();
    pf_tile_expert.reset();
    pf_tile_begin.reset();
    pf_tile_end.reset();
    pf_num_tiles.reset();
    pf_xq.reset();
    pf_xs.reset();
    pf_x_inv_g.reset();
    pf_mid_q.reset();
    pf_mid_s.reset();
    pf_accum_f32.reset();
    pf_mid_bf16.reset();
    pf_down_out.reset();
    cap_pf_m = 0;
    cap_pf_p = 0;
    cap_pf_h = 0;
    cap_pf_i = 0;
    cap_pf_tiles = 0;
    cap_pf_fp4 = false;
  }

  void release_idle_locked() {
    if (prefill_bytes_locked() > kNvIdleResidentBytes) {
      reset_prefill_locked();
    }
  }

  void reset_all_locked() {
    m1_mid.reset();
    cap_m1_k = 0;
    cap_m1_i = 0;
    few_unique_experts.reset();
    few_bucket_offsets.reset();
    few_pair_indices.reset();
    few_pair_tokens.reset();
    few_num_unique.reset();
    few_mid.reset();
    few_down_out.reset();
    cap_few_e = 0;
    cap_few_p = 0;
    cap_few_h = 0;
    cap_few_i = 0;
    reset_prefill_locked();
  }

  static void retire(std::optional<array>& opt, cu::CommandEncoder& encoder) {
    if (opt) {
      encoder.add_temporary(std::move(*opt));
      opt.reset();
    }
  }

  void ensure_m1_locked(int top_k, int I, cu::CommandEncoder& encoder) {
    if (m1_mid && top_k <= cap_m1_k && I <= cap_m1_i) return;
    const int bk = std::max(top_k, 16);
    const int bi = std::max(I, cap_m1_i);
    auto fresh = alloc_persistent({bk, bi}, bfloat16, encoder);
    retire(m1_mid, encoder);
    m1_mid = std::move(fresh);
    cap_m1_k = bk;
    cap_m1_i = bi;
  }

  void ensure_few_locked(
      int E, int P, int H, int I, cu::CommandEncoder& encoder) {
    if (few_down_out && E <= cap_few_e && P <= cap_few_p && H <= cap_few_h &&
        I <= cap_few_i) {
      return;
    }
    const int be = std::max(E, std::max(cap_few_e, 256));
    const int bp = std::max(P, std::max(cap_few_p, 512));
    const int bh = std::max(H, cap_few_h);
    const int bi = std::max(I, cap_few_i);

    auto ue = alloc_persistent({be}, int32, encoder);
    auto bo = alloc_persistent({be + 1}, int32, encoder);
    auto pi = alloc_persistent({bp}, int32, encoder);
    auto pt = alloc_persistent({bp}, int32, encoder);
    auto nu = alloc_persistent({1}, int32, encoder);
    auto md = alloc_persistent({bp, bi}, bfloat16, encoder);
    auto dn = alloc_persistent({bp, bh}, bfloat16, encoder);

    retire(few_unique_experts, encoder);
    retire(few_bucket_offsets, encoder);
    retire(few_pair_indices, encoder);
    retire(few_pair_tokens, encoder);
    retire(few_num_unique, encoder);
    retire(few_mid, encoder);
    retire(few_down_out, encoder);

    few_unique_experts = std::move(ue);
    few_bucket_offsets = std::move(bo);
    few_pair_indices = std::move(pi);
    few_pair_tokens = std::move(pt);
    few_num_unique = std::move(nu);
    few_mid = std::move(md);
    few_down_out = std::move(dn);
    cap_few_e = be;
    cap_few_p = bp;
    cap_few_h = bh;
    cap_few_i = bi;
  }

  void ensure_prefill_locked(
      int M, int P, int H, int I, int max_tiles, bool use_fp4,
      cu::CommandEncoder& encoder) {
    const bool has_out_buf =
        use_fp4 ? pf_accum_f32.has_value() : pf_down_out.has_value();
    const bool fits = has_out_buf && M <= cap_pf_m && P <= cap_pf_p &&
        H == cap_pf_h && I == cap_pf_i && max_tiles <= cap_pf_tiles &&
        use_fp4 == cap_pf_fp4;
    if (fits) return;

    const int bm = (M <= 128) ? 128 : ((M <= 512) ? 512 : ((M + 255) / 256) * 256);
    const int bp = std::max(P, bm * 8);
    const int bt = std::max(max_tiles, 512);

    auto st = alloc_persistent({bp}, int32, encoder);
    auto te = alloc_persistent({bt}, int32, encoder);
    auto tb = alloc_persistent({bt}, int32, encoder);
    auto tnd = alloc_persistent({bt}, int32, encoder);
    auto nt = alloc_persistent({2}, int32, encoder);

    std::optional<array> sw, p2s, xq, xs, xig, mq, ms, acc, mbf, dn;
    if (use_fp4) {
      sw.emplace(alloc_persistent({bp}, float32, encoder));
      xq.emplace(alloc_persistent({bm, H / 8}, uint32, encoder));
      xs.emplace(alloc_persistent({bm, H / 16}, uint8, encoder));
      xig.emplace(alloc_persistent({bm}, float32, encoder));
      mq.emplace(alloc_persistent({bp, I / 8}, uint32, encoder));
      ms.emplace(alloc_persistent({bp, I / 16}, uint8, encoder));
      acc.emplace(alloc_persistent({H / 128, bm, 128}, float32, encoder));
    } else {
      p2s.emplace(alloc_persistent({bp}, int32, encoder));
      mbf.emplace(alloc_persistent({bp, I}, bfloat16, encoder));
      dn.emplace(alloc_persistent({bp, H}, bfloat16, encoder));
    }

    retire(pf_sorted_tokens, encoder);
    retire(pf_sorted_weights, encoder);
    retire(pf_pair_to_sorted, encoder);
    retire(pf_tile_expert, encoder);
    retire(pf_tile_begin, encoder);
    retire(pf_tile_end, encoder);
    retire(pf_num_tiles, encoder);
    retire(pf_xq, encoder);
    retire(pf_xs, encoder);
    retire(pf_x_inv_g, encoder);
    retire(pf_mid_q, encoder);
    retire(pf_mid_s, encoder);
    retire(pf_accum_f32, encoder);
    retire(pf_mid_bf16, encoder);
    retire(pf_down_out, encoder);

    pf_sorted_tokens = std::move(st);
    pf_sorted_weights = std::move(sw);
    pf_pair_to_sorted = std::move(p2s);
    pf_tile_expert = std::move(te);
    pf_tile_begin = std::move(tb);
    pf_tile_end = std::move(tnd);
    pf_num_tiles = std::move(nt);
    pf_xq = std::move(xq);
    pf_xs = std::move(xs);
    pf_x_inv_g = std::move(xig);
    pf_mid_q = std::move(mq);
    pf_mid_s = std::move(ms);
    pf_accum_f32 = std::move(acc);
    pf_mid_bf16 = std::move(mbf);
    pf_down_out = std::move(dn);

    cap_pf_m = bm;
    cap_pf_p = bp;
    cap_pf_h = H;
    cap_pf_i = I;
    cap_pf_tiles = bt;
    cap_pf_fp4 = use_fp4;
  }
};

Qwen4MoeNvfp4Workspace& get_nv_workspace(int dev, int stream_idx) {
  static std::mutex mu;
  static auto* map = new std::unordered_map<uint64_t, Qwen4MoeNvfp4Workspace>();
  static const bool registered = []() {
    mlx_cuda_register_workspace_cleaner([]() {
      std::vector<Qwen4MoeNvfp4Workspace*> entries;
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
        ++ws->pf_use_gen;
        ws->reset_all_locked();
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

class Qwen4MoeNvfp4Cuda final : public UnaryPrimitive {
 public:
  Qwen4MoeNvfp4Cuda(
      Stream stream, int E, int H, int I, int top_k,
      bool has_shared, bool has_shared_logits, bool shared_logits_is_bf16,
      bool has_g_outer, int g_outer_stride,
      bool has_u_outer, int u_outer_stride,
      bool has_d_outer, int d_outer_stride)
      : UnaryPrimitive(stream),
        E_(E),
        H_(H),
        I_(I),
        top_k_(top_k),
        has_shared_(has_shared),
        has_shared_logits_(has_shared_logits),
        shared_logits_is_bf16_(shared_logits_is_bf16),
        has_g_outer_(has_g_outer),
        g_outer_stride_(g_outer_stride),
        has_u_outer_(has_u_outer),
        u_outer_stride_(u_outer_stride),
        has_d_outer_(has_d_outer),
        d_outer_stride_(d_outer_stride) {}

  void eval_cpu(const std::vector<array>&, array&) override {
    throw std::runtime_error("Qwen4MoeNvfp4Cuda requires CUDA");
  }

  void eval_gpu(const std::vector<array>& inputs, array& out) override {
    auto& encoder = cu::get_command_encoder(stream());
    size_t idx = 0;
    array x = cu::ensure_row_contiguous_aligned<16>(inputs[idx++], stream(), encoder);
    array top_ids = cu::ensure_row_contiguous_aligned<4>(inputs[idx++], stream(), encoder);
    array top_w = cu::ensure_row_contiguous_aligned<4>(inputs[idx++], stream(), encoder);
    array wg = cu::ensure_row_contiguous_aligned<16>(inputs[idx++], stream(), encoder);
    array sg = cu::ensure_row_contiguous_aligned<16>(inputs[idx++], stream(), encoder);
    array wu = cu::ensure_row_contiguous_aligned<16>(inputs[idx++], stream(), encoder);
    array su = cu::ensure_row_contiguous_aligned<16>(inputs[idx++], stream(), encoder);
    array wd = cu::ensure_row_contiguous_aligned<16>(inputs[idx++], stream(), encoder);
    array sd = cu::ensure_row_contiguous_aligned<16>(inputs[idx++], stream(), encoder);

    std::optional<array> shared_out;
    if (has_shared_) {
      shared_out.emplace(
          cu::ensure_row_contiguous_aligned<16>(inputs[idx++], stream(), encoder));
    }
    std::optional<array> shared_logits;
    if (has_shared_logits_) {
      shared_logits.emplace(
          shared_logits_is_bf16_
              ? cu::ensure_row_contiguous_aligned<2>(inputs[idx++], stream(), encoder)
              : cu::ensure_row_contiguous_aligned<4>(inputs[idx++], stream(), encoder));
    }
    std::optional<array> g_outer, u_outer, d_outer;
    if (has_g_outer_) {
      g_outer.emplace(
          cu::ensure_row_contiguous_aligned<4>(inputs[idx++], stream(), encoder));
    }
    if (has_u_outer_) {
      u_outer.emplace(
          cu::ensure_row_contiguous_aligned<4>(inputs[idx++], stream(), encoder));
    }
    if (has_d_outer_) {
      d_outer.emplace(
          cu::ensure_row_contiguous_aligned<4>(inputs[idx++], stream(), encoder));
    }

    const int M = static_cast<int>(x.size() / static_cast<size_t>(H_));
    if (M < 1) {
      throw std::invalid_argument("Qwen4MoeNvfp4Cuda: empty input");
    }

    out.set_data(cu::malloc_async(out.nbytes(), encoder));

    const CUdeviceptr go_ptr = g_outer
        ? reinterpret_cast<CUdeviceptr>(gpu_ptr<void>(*g_outer)) : 0;
    const CUdeviceptr uo_ptr = u_outer
        ? reinterpret_cast<CUdeviceptr>(gpu_ptr<void>(*u_outer)) : 0;
    const CUdeviceptr do_ptr = d_outer
        ? reinterpret_cast<CUdeviceptr>(gpu_ptr<void>(*d_outer)) : 0;
    const CUdeviceptr sh_ptr = shared_out
        ? reinterpret_cast<CUdeviceptr>(gpu_ptr<void>(*shared_out)) : 0;
    const CUdeviceptr sl_ptr = shared_logits
        ? reinterpret_cast<CUdeviceptr>(gpu_ptr<void>(*shared_logits)) : 0;
    const int shared_mode = !has_shared_
        ? 0
        : (!has_shared_logits_ ? 1 : (shared_logits_is_bf16_ ? 2 : 3));

    auto& dev = encoder.device();
    const int cuda_dev = dev.cuda_device();
    auto& ws = get_nv_workspace(cuda_dev, stream().index);

    // ========================================================================
    // REGIME 1: M == 1 (AR Decode — 2 launches total!)
    // ========================================================================
    if (M == 1) {
      std::optional<array> mid_ref;
      {
        std::lock_guard<std::mutex> lk(ws.mu);
        ws.ensure_m1_locked(top_k_, I_, encoder);
        ++ws.use_gen;
        mid_ref = ws.m1_mid;
      }
      const array& mid = *mid_ref;
      encoder.add_temporary(mid);

      // Launch 1: Gate+Up SwiGLU
      {
        encoder.set_input_array(x);
        encoder.set_input_array(top_ids);
        encoder.set_input_array(wg);
        encoder.set_input_array(sg);
        if (g_outer) encoder.set_input_array(*g_outer);
        encoder.set_input_array(wu);
        encoder.set_input_array(su);
        if (u_outer) encoder.set_input_array(*u_outer);
        encoder.set_output_array(mid);

        auto fn = cu::jit_kernel(
            dev, qwen4_moe_nvfp4_source, "q4nv_m1_gate_up_swiglu");
        ensure_smem_carveout(fn, 0);
        cu::KernelArgs args;
        args.append(x);
        args.append(top_ids);
        args.append(wg);
        args.append(sg);
        args.append<CUdeviceptr>(go_ptr);
        args.append<int32_t>(g_outer_stride_);
        args.append(wu);
        args.append(su);
        args.append<CUdeviceptr>(uo_ptr);
        args.append<int32_t>(u_outer_stride_);
        args.append(mid);
        args.append<int32_t>(H_);
        args.append<int32_t>(I_);
        args.append<int32_t>(E_);
        encoder.add_kernel_node_raw(
            fn, dim3(static_cast<uint32_t>(I_ / 4), static_cast<uint32_t>(top_k_), 1),
            dim3(32, 2, 1), {}, 0, args.args());
      }

      // Launch 2: Fused Down + Combine (+ optional sigmoid(shared_logits)*shared_out)
      {
        encoder.set_input_array(mid);
        encoder.set_input_array(top_ids);
        encoder.set_input_array(top_w);
        if (shared_out) encoder.set_input_array(*shared_out);
        if (shared_logits) encoder.set_input_array(*shared_logits);
        encoder.set_input_array(wd);
        encoder.set_input_array(sd);
        if (d_outer) encoder.set_input_array(*d_outer);
        encoder.set_output_array(out);
        encoder.set_output_array(mid); // Graph dependency barrier on workspace

        static constexpr const char* kM1DownEntries[4] = {
            "q4nv_m1_down_combine<0>",
            "q4nv_m1_down_combine<1>",
            "q4nv_m1_down_combine<2>",
            "q4nv_m1_down_combine<3>",
        };
        auto fn = cu::jit_kernel(
            dev, qwen4_moe_nvfp4_source, kM1DownEntries[shared_mode]);
        ensure_smem_carveout(fn, 0);
        cu::KernelArgs args;
        args.append(mid);
        args.append(top_ids);
        args.append(top_w);
        args.append<CUdeviceptr>(sh_ptr);
        args.append<CUdeviceptr>(sl_ptr);
        args.append(wd);
        args.append(sd);
        args.append<CUdeviceptr>(do_ptr);
        args.append<int32_t>(d_outer_stride_);
        args.append(out);
        args.append<int32_t>(H_);
        args.append<int32_t>(I_);
        args.append<int32_t>(top_k_);
        args.append<int32_t>(E_);
        encoder.add_kernel_node_raw(
            fn, dim3(static_cast<uint32_t>(H_ / 8), 1, 1),
            dim3(32, 4, 1), {}, 0, args.args());
      }
      return;
    }

    // ========================================================================
    // REGIME 2: M in 2..=32, or sparse short prefill M in 33..=64 with P <= 2*E
    // (DFlash2 Verify Tree, Multi-Lane Decode, and low-density short prefill:
    //  4 launches/layer, zero hot-expert launches, zero quant/zero_accum!)
    // ========================================================================
    const int P = M * top_k_;
    const bool use_regime2 =
        (M <= kRegime2BaseMaxM) ||
        (M <= kRegime2SparseMaxM && P <= 2 * E_);
    if (use_regime2) {
      std::optional<array> ue_ref, bo_ref, pi_ref, pt_ref, nu_ref, mid_ref, dn_ref;
      {
        std::lock_guard<std::mutex> lk(ws.mu);
        ws.ensure_few_locked(E_, P, H_, I_, encoder);
        ++ws.use_gen;
        ue_ref = ws.few_unique_experts;
        bo_ref = ws.few_bucket_offsets;
        pi_ref = ws.few_pair_indices;
        pt_ref = ws.few_pair_tokens;
        nu_ref = ws.few_num_unique;
        mid_ref = ws.few_mid;
        dn_ref = ws.few_down_out;
      }
      const array& ue = *ue_ref;
      const array& bo = *bo_ref;
      const array& pi = *pi_ref;
      const array& pt = *pt_ref;
      const array& nu = *nu_ref;
      const array& mid = *mid_ref;
      const array& dn = *dn_ref;
      encoder.add_temporary(ue);
      encoder.add_temporary(bo);
      encoder.add_temporary(pi);
      encoder.add_temporary(pt);
      encoder.add_temporary(nu);
      encoder.add_temporary(mid);
      encoder.add_temporary(dn);
      const uint32_t p_max = static_cast<uint32_t>(std::min(P, E_));

      // Launch 1: 1-CTA LPT heavy-first bitonic sort + prefix-scan expert grouping planner
      {
        encoder.set_input_array(top_ids);
        encoder.set_output_array(ue);
        encoder.set_output_array(bo);
        encoder.set_output_array(pi);
        encoder.set_output_array(pt);
        encoder.set_output_array(nu);
        auto fn = cu::jit_kernel(dev, qwen4_moe_nvfp4_source, "q4nv_plan_few");
        cu::KernelArgs args;
        args.append(top_ids);
        args.append(ue);
        args.append(bo);
        args.append(pi);
        args.append(pt);
        args.append(nu);
        args.append<int32_t>(M);
        args.append<int32_t>(top_k_);
        args.append<int32_t>(E_);
        encoder.add_kernel_node_raw(
            fn, dim3(1, 1, 1), dim3(512, 1, 1), {}, 0, args.args());
      }

      // Launch 2: Persistent 1D BN=64 BK=64 BF16-TC Gate+Up SwiGLU
      {
        encoder.set_input_array(x);
        encoder.set_input_array(ue);
        encoder.set_input_array(bo);
        encoder.set_input_array(pi);
        encoder.set_input_array(pt);
        encoder.set_input_array(nu);
        encoder.set_input_array(wg);
        encoder.set_input_array(sg);
        if (g_outer) encoder.set_input_array(*g_outer);
        encoder.set_input_array(wu);
        encoder.set_input_array(su);
        if (u_outer) encoder.set_input_array(*u_outer);
        encoder.set_output_array(mid);
        auto fn = cu::jit_kernel(
            dev, qwen4_moe_nvfp4_source, "q4nv_few_gate_up_mma");
        ensure_smem_carveout(fn, 100);
        const uint32_t grid_x = nv_persistent_grid(
            fn, cuda_dev, 128, static_cast<int>(p_max) * (I_ / 64));
        cu::KernelArgs args;
        args.append(x);
        args.append(ue);
        args.append(bo);
        args.append(pi);
        args.append(pt);
        args.append(nu);
        args.append(wg);
        args.append(sg);
        args.append<CUdeviceptr>(go_ptr);
        args.append<int32_t>(g_outer_stride_);
        args.append(wu);
        args.append(su);
        args.append<CUdeviceptr>(uo_ptr);
        args.append<int32_t>(u_outer_stride_);
        args.append(mid);
        args.append<int32_t>(H_);
        args.append<int32_t>(I_);
        encoder.add_kernel_node_raw(
            fn, dim3(grid_x, 1, 1), dim3(32, 4, 1), {}, 0, args.args());
      }

      // Launch 3: Persistent 1D BN=64 BK=64 BF16-TC Down
      {
        encoder.set_input_array(mid);
        encoder.set_input_array(ue);
        encoder.set_input_array(bo);
        encoder.set_input_array(pi);
        encoder.set_input_array(nu);
        encoder.set_input_array(wd);
        encoder.set_input_array(sd);
        if (d_outer) encoder.set_input_array(*d_outer);
        encoder.set_output_array(dn);
        auto fn = cu::jit_kernel(
            dev, qwen4_moe_nvfp4_source, "q4nv_few_down_mma");
        ensure_smem_carveout(fn, 100);
        const uint32_t grid_x = nv_persistent_grid(
            fn, cuda_dev, 128, static_cast<int>(p_max) * (H_ / 64));
        cu::KernelArgs args;
        args.append(mid);
        args.append(ue);
        args.append(bo);
        args.append(pi);
        args.append(nu);
        args.append(wd);
        args.append(sd);
        args.append<CUdeviceptr>(do_ptr);
        args.append<int32_t>(d_outer_stride_);
        args.append(dn);
        args.append<int32_t>(H_);
        args.append<int32_t>(I_);
        encoder.add_kernel_node_raw(
            fn, dim3(grid_x, 1, 1), dim3(32, 4, 1), {}, 0, args.args());
      }

      // Launch 4: Zero-atomic Combine (+ optional sigmoid(shared_logits)*shared_out)
      {
        encoder.set_input_array(dn);
        encoder.set_input_array(top_w);
        encoder.set_input_array(top_ids);
        if (shared_out) encoder.set_input_array(*shared_out);
        if (shared_logits) encoder.set_input_array(*shared_logits);
        encoder.set_output_array(out);
        // Workspace CUDA Graph dependency barriers
        encoder.set_output_array(ue);
        encoder.set_output_array(bo);
        encoder.set_output_array(pi);
        encoder.set_output_array(pt);
        encoder.set_output_array(nu);
        encoder.set_output_array(mid);
        encoder.set_output_array(dn);

        static constexpr const char* kFewCombineEntries[4] = {
            "q4nv_combine<0, false>",
            "q4nv_combine<1, false>",
            "q4nv_combine<2, false>",
            "q4nv_combine<3, false>",
        };
        auto fn = cu::jit_kernel(
            dev, qwen4_moe_nvfp4_source, kFewCombineEntries[shared_mode]);
        cu::KernelArgs args;
        args.append(dn);
        args.append(top_w);
        args.append<CUdeviceptr>(0);
        args.append(top_ids);
        args.append<CUdeviceptr>(sh_ptr);
        args.append<CUdeviceptr>(sl_ptr);
        args.append(out);
        args.append<int32_t>(M);
        args.append<int32_t>(H_);
        args.append<int32_t>(top_k_);
        args.append<int32_t>(E_);
        const uint32_t gx = static_cast<uint32_t>(((H_ / 8) + 255) / 256);
        encoder.add_kernel_node_raw(
            fn, dim3(gx, static_cast<uint32_t>(M), 1),
            dim3(256, 1, 1), {}, 0, args.args());
      }
      return;
    }

    // ========================================================================
    // REGIME 3: Prefill (Blackwell sm_120a/sm_121a FP4xFP4 or BF16-TC)
    // ========================================================================
    const bool use_fp4 =
        (dev.compute_capability_major() >= 12) && ((H_ & 127) == 0);
    // Skip hot BM=128 launches completely when P <= kPrefillHotThresh (num_hot == 0 guaranteed).
    const int max_hot = (P > kPrefillHotThresh)
        ? (std::min(E_, P / (kPrefillHotThresh + 1)) + P / 128 + 1)
        : 0;
    const int max_cold = std::min(E_, P) + 1;
    const int max_tiles = max_hot + max_cold;

    uint64_t my_pf_gen = 0;
    size_t pf_bytes = 0;
    std::optional<array> st_ref, sw_ref, p2s_ref, te_ref, tb_ref, tnd_ref, nt_ref;
    std::optional<array> xq_ref, xs_ref, xig_ref, mq_ref, ms_ref, acc_ref;
    std::optional<array> mbf_ref, dn_ref;
    {
      std::lock_guard<std::mutex> lk(ws.mu);
      ws.ensure_prefill_locked(M, P, H_, I_, max_tiles, use_fp4, encoder);
      ++ws.use_gen;
      my_pf_gen = ++ws.pf_use_gen;
      pf_bytes = ws.prefill_bytes_locked();
      st_ref = ws.pf_sorted_tokens;
      sw_ref = ws.pf_sorted_weights;
      p2s_ref = ws.pf_pair_to_sorted;
      te_ref = ws.pf_tile_expert;
      tb_ref = ws.pf_tile_begin;
      tnd_ref = ws.pf_tile_end;
      nt_ref = ws.pf_num_tiles;
      xq_ref = ws.pf_xq;
      xs_ref = ws.pf_xs;
      xig_ref = ws.pf_x_inv_g;
      mq_ref = ws.pf_mid_q;
      ms_ref = ws.pf_mid_s;
      acc_ref = ws.pf_accum_f32;
      mbf_ref = ws.pf_mid_bf16;
      dn_ref = ws.pf_down_out;
    }
    if (pf_bytes > kNvIdleResidentBytes) {
      encoder.add_completed_handler([&ws, my_pf_gen]() {
        std::lock_guard<std::mutex> lk(ws.mu);
        if (ws.pf_use_gen == my_pf_gen) {
          ws.release_idle_locked();
        }
      });
    }

    const array& st = *st_ref;
    const array& te = *te_ref;
    const array& tb = *tb_ref;
    const array& tnd = *tnd_ref;
    const array& nt = *nt_ref;
    encoder.add_temporary(st);
    encoder.add_temporary(te);
    encoder.add_temporary(tb);
    encoder.add_temporary(tnd);
    encoder.add_temporary(nt);
    if (sw_ref) encoder.add_temporary(*sw_ref);
    if (p2s_ref) encoder.add_temporary(*p2s_ref);
    if (xq_ref) encoder.add_temporary(*xq_ref);
    if (xs_ref) encoder.add_temporary(*xs_ref);
    if (xig_ref) encoder.add_temporary(*xig_ref);
    if (mq_ref) encoder.add_temporary(*mq_ref);
    if (ms_ref) encoder.add_temporary(*ms_ref);
    if (acc_ref) encoder.add_temporary(*acc_ref);
    if (mbf_ref) encoder.add_temporary(*mbf_ref);
    if (dn_ref) encoder.add_temporary(*dn_ref);

    // Launch 1: LPT descending-cnt 2-bucket route sort (Hot BM=128, Cold BM=32)
    {
      const CUdeviceptr sw_ptr = sw_ref
          ? reinterpret_cast<CUdeviceptr>(gpu_ptr<void>(*sw_ref)) : 0;
      const CUdeviceptr p2s_ptr = p2s_ref
          ? reinterpret_cast<CUdeviceptr>(gpu_ptr<void>(*p2s_ref)) : 0;
      encoder.set_input_array(top_ids);
      encoder.set_input_array(top_w);
      encoder.set_output_array(st);
      if (sw_ref) encoder.set_output_array(*sw_ref);
      if (p2s_ref) encoder.set_output_array(*p2s_ref);
      encoder.set_output_array(te);
      encoder.set_output_array(tb);
      encoder.set_output_array(tnd);
      encoder.set_output_array(nt);
      auto fn = cu::jit_kernel(
          dev, qwen4_moe_nvfp4_source, "q4nv_route_sort_prefill");
      cu::KernelArgs args;
      args.append(top_ids);
      args.append(top_w);
      args.append(st);
      args.append<CUdeviceptr>(sw_ptr);
      args.append<CUdeviceptr>(p2s_ptr);
      args.append(te);
      args.append(tb);
      args.append(tnd);
      args.append(nt);
      args.append<int32_t>(P);
      args.append<int32_t>(top_k_);
      args.append<int32_t>(E_);
      encoder.add_kernel_node_raw(
          fn, dim3(1, 1, 1), dim3(512, 1, 1), {}, 0, args.args());
    }

    if (use_fp4) {
      const array& sw = *sw_ref;
      const array& xq = *xq_ref;
      const array& xs = *xs_ref;
      const array& xig = *xig_ref;
      const array& mq = *mq_ref;
      const array& ms = *ms_ref;
      const array& acc = *acc_ref;

      // Launch 2: Dynamic per-row BF16 -> NVFP4 quantization of x
      // Single-pass 128-thread kernel when H <= 2048 (no 2nd DRAM read of x).
      {
        encoder.set_input_array(x);
        encoder.set_output_array(xq);
        encoder.set_output_array(xs);
        encoder.set_output_array(xig);
        const bool single_pass = (H_ <= 2048);
        auto fn = cu::jit_kernel(
            dev, qwen4_moe_nvfp4_source,
            single_pass ? "q4nv_quant_bf16_to_nvfp4_1pass"
                        : "q4nv_quant_bf16_to_nvfp4");
        cu::KernelArgs args;
        args.append(x);
        args.append(xq);
        args.append(xs);
        args.append(xig);
        args.append<int32_t>(H_);
        encoder.add_kernel_node_raw(
            fn, dim3(static_cast<uint32_t>(M), 1, 1),
            dim3(single_pass ? 128u : 256u, 1, 1), {}, 0, args.args());
      }

      // Launch 3A & 3B: Persistent Tile-major FP4xFP4 Gate+Up + SwiGLU + Mid Quant
      const int n_blocks_gu = I_ / 64;
      auto launch_fp4_gu = [&](bool is_cold, int max_t) {
        const char* entry = is_cold
            ? "q4nv_fp4_gate_up_swiglu<32, true>"
            : "q4nv_fp4_gate_up_swiglu<128, false>";
        const int threads = is_cold ? 128 : 256;
        auto fn = cu::jit_kernel(dev, qwen4_moe_nvfp4_source, entry);
        ensure_smem_carveout(fn, 100);
        const uint32_t grid_x =
            nv_persistent_grid(fn, cuda_dev, threads, max_t * n_blocks_gu);

        encoder.set_input_array(wg);
        encoder.set_input_array(sg);
        if (g_outer) encoder.set_input_array(*g_outer);
        encoder.set_input_array(wu);
        encoder.set_input_array(su);
        if (u_outer) encoder.set_input_array(*u_outer);
        encoder.set_input_array(xq);
        encoder.set_input_array(xs);
        encoder.set_input_array(xig);
        encoder.set_input_array(st);
        encoder.set_input_array(te);
        encoder.set_input_array(tb);
        encoder.set_input_array(tnd);
        encoder.set_input_array(nt);
        encoder.set_output_array(mq);
        encoder.set_output_array(ms);

        cu::KernelArgs args;
        args.append(wg);
        args.append(sg);
        args.append<CUdeviceptr>(go_ptr);
        args.append<int32_t>(g_outer_stride_);
        args.append(wu);
        args.append(su);
        args.append<CUdeviceptr>(uo_ptr);
        args.append<int32_t>(u_outer_stride_);
        args.append(xq);
        args.append(xs);
        args.append(xig);
        args.append(st);
        args.append(te);
        args.append(tb);
        args.append(tnd);
        args.append(nt);
        args.append(mq);
        args.append(ms);
        args.append<int32_t>(H_);
        args.append<int32_t>(I_);
        encoder.add_kernel_node_raw(
            fn, dim3(grid_x, 1, 1), dim3(static_cast<uint32_t>(threads), 1, 1),
            {}, 0, args.args());
      };
      if (max_hot > 0) launch_fp4_gu(/*is_cold=*/false, max_hot);
      launch_fp4_gu(/*is_cold=*/true, max_cold);

      // Launch 4: Reverse-slab compute zeroing of accum_f32[H/128, M, 128]
      // Ordered after Gate+Up (via mq dependency) so n_block = 0..7 stays L2-warm for Down!
      const int n_blocks_dn = H_ / 128;
      {
        encoder.set_input_array(mq);
        encoder.set_output_array(acc);
        auto fn = cu::jit_kernel(
            dev, qwen4_moe_nvfp4_source, "q4nv_zero_accum_f32");
        cu::KernelArgs args;
        args.append(acc);
        args.append<int32_t>(M);
        args.append<int32_t>(H_);
        const uint32_t gx = static_cast<uint32_t>(((M * 32) + 255) / 256);
        encoder.add_kernel_node_raw(
            fn, dim3(gx, static_cast<uint32_t>(n_blocks_dn), 1),
            dim3(256, 1, 1), {}, 0, args.args());
      }

      // Launch 5A & 5B: Persistent N-block-major BN=128 FP4xFP4 Down + Fused Atomic Scatter
      auto launch_fp4_dn = [&](bool is_cold, int max_t) {
        const char* entry = is_cold
            ? "q4nv_fp4_down<32, true>"
            : "q4nv_fp4_down<128, false>";
        const int threads = is_cold ? 128 : 256;
        auto fn = cu::jit_kernel(dev, qwen4_moe_nvfp4_source, entry);
        ensure_smem_carveout(fn, 100);
        const uint32_t grid_x =
            nv_persistent_grid(fn, cuda_dev, threads, max_t * n_blocks_dn);

        encoder.set_input_array(wd);
        encoder.set_input_array(sd);
        if (d_outer) encoder.set_input_array(*d_outer);
        encoder.set_input_array(mq);
        encoder.set_input_array(ms);
        encoder.set_input_array(st);
        encoder.set_input_array(sw);
        encoder.set_input_array(te);
        encoder.set_input_array(tb);
        encoder.set_input_array(tnd);
        encoder.set_input_array(nt);
        encoder.set_input_array(acc);
        encoder.set_output_array(acc);

        cu::KernelArgs args;
        args.append(wd);
        args.append(sd);
        args.append<CUdeviceptr>(do_ptr);
        args.append<int32_t>(d_outer_stride_);
        args.append(mq);
        args.append(ms);
        args.append(st);
        args.append(sw);
        args.append(te);
        args.append(tb);
        args.append(tnd);
        args.append(nt);
        args.append(acc);
        args.append<int32_t>(M);
        args.append<int32_t>(H_);
        args.append<int32_t>(I_);
        encoder.add_kernel_node_raw(
            fn, dim3(grid_x, 1, 1),
            dim3(static_cast<uint32_t>(threads), 1, 1), {}, 0, args.args());
      };
      if (max_hot > 0) launch_fp4_dn(/*is_cold=*/false, max_hot);
      launch_fp4_dn(/*is_cold=*/true, max_cold);

      // Launch 6: Reverse-slab FP32->BF16 Finalize (+ optional sigmoid(shared_logits)*shared_out)
      {
        encoder.set_input_array(acc);
        if (shared_out) encoder.set_input_array(*shared_out);
        if (shared_logits) encoder.set_input_array(*shared_logits);
        encoder.set_output_array(out);
        // Workspace CUDA Graph dependency barriers on all reused persistent arrays
        encoder.set_output_array(st);
        encoder.set_output_array(sw);
        encoder.set_output_array(te);
        encoder.set_output_array(tb);
        encoder.set_output_array(tnd);
        encoder.set_output_array(nt);
        encoder.set_output_array(xq);
        encoder.set_output_array(xs);
        encoder.set_output_array(xig);
        encoder.set_output_array(mq);
        encoder.set_output_array(ms);
        encoder.set_output_array(acc);

        static constexpr const char* kPfFinalizeEntries[4] = {
            "q4nv_finalize_shared<0>",
            "q4nv_finalize_shared<1>",
            "q4nv_finalize_shared<2>",
            "q4nv_finalize_shared<3>",
        };
        auto fn = cu::jit_kernel(
            dev, qwen4_moe_nvfp4_source, kPfFinalizeEntries[shared_mode]);
        cu::KernelArgs args;
        args.append(acc);
        args.append<CUdeviceptr>(sh_ptr);
        args.append<CUdeviceptr>(sl_ptr);
        args.append(out);
        args.append<int32_t>(M);
        args.append<int32_t>(H_);
        const uint32_t gx = static_cast<uint32_t>((M + 15) / 16);
        encoder.add_kernel_node_raw(
            fn, dim3(gx, static_cast<uint32_t>(n_blocks_dn), 1),
            dim3(256, 1, 1), {}, 0, args.args());
      }
      return;
    }

    // Pre-Blackwell (!use_fp4) fallback: BF16-TC Gate+Up, Down, and q4nv_combine
    const array& p2s = *p2s_ref;
    const array& mbf = *mbf_ref;
    const array& dn = *dn_ref;
    {
      // Pre-Blackwell BF16-TC Gate+Up SwiGLU
      {
        encoder.set_input_array(x);
        encoder.set_input_array(st);
        encoder.set_input_array(te);
        encoder.set_input_array(tb);
        encoder.set_input_array(tnd);
        encoder.set_input_array(nt);
        encoder.set_input_array(wg);
        encoder.set_input_array(sg);
        if (g_outer) encoder.set_input_array(*g_outer);
        encoder.set_input_array(wu);
        encoder.set_input_array(su);
        if (u_outer) encoder.set_input_array(*u_outer);
        encoder.set_output_array(mbf);
        auto fn = cu::jit_kernel(
            dev, qwen4_moe_nvfp4_source, "q4nv_prefill_bf16_gate_up_mma");
        cu::KernelArgs args;
        args.append(x);
        args.append(st);
        args.append(te);
        args.append(tb);
        args.append(tnd);
        args.append(nt);
        args.append(wg);
        args.append(sg);
        args.append<CUdeviceptr>(go_ptr);
        args.append<int32_t>(g_outer_stride_);
        args.append(wu);
        args.append(su);
        args.append<CUdeviceptr>(uo_ptr);
        args.append<int32_t>(u_outer_stride_);
        args.append(mbf);
        args.append<int32_t>(H_);
        args.append<int32_t>(I_);
        encoder.add_kernel_node_raw(
            fn,
            dim3(static_cast<uint32_t>(I_ / 16), static_cast<uint32_t>(max_tiles), 1),
            dim3(32, 4, 1), {}, 0, args.args());
      }
      // Pre-Blackwell BF16-TC Down
      {
        encoder.set_input_array(mbf);
        encoder.set_input_array(te);
        encoder.set_input_array(tb);
        encoder.set_input_array(tnd);
        encoder.set_input_array(nt);
        encoder.set_input_array(wd);
        encoder.set_input_array(sd);
        if (d_outer) encoder.set_input_array(*d_outer);
        encoder.set_output_array(dn);
        auto fn = cu::jit_kernel(
            dev, qwen4_moe_nvfp4_source, "q4nv_prefill_bf16_down_mma");
        cu::KernelArgs args;
        args.append(mbf);
        args.append(te);
        args.append(tb);
        args.append(tnd);
        args.append(nt);
        args.append(wd);
        args.append(sd);
        args.append<CUdeviceptr>(do_ptr);
        args.append<int32_t>(d_outer_stride_);
        args.append(dn);
        args.append<int32_t>(H_);
        args.append<int32_t>(I_);
        encoder.add_kernel_node_raw(
            fn,
            dim3(static_cast<uint32_t>(H_ / 16), static_cast<uint32_t>(max_tiles), 1),
            dim3(32, 4, 1), {}, 0, args.args());
      }
    }

    // Final Launch (!use_fp4): Zero-atomic Combine (+ optional sigmoid(shared_logits)*shared_out)
    {
      encoder.set_input_array(dn);
      encoder.set_input_array(top_w);
      encoder.set_input_array(p2s);
      if (shared_out) encoder.set_input_array(*shared_out);
      if (shared_logits) encoder.set_input_array(*shared_logits);
      encoder.set_output_array(out);
      // Workspace CUDA Graph dependency barriers
      encoder.set_output_array(st);
      encoder.set_output_array(p2s);
      encoder.set_output_array(te);
      encoder.set_output_array(tb);
      encoder.set_output_array(tnd);
      encoder.set_output_array(nt);
      encoder.set_output_array(dn);
      encoder.set_output_array(mbf);

      static constexpr const char* kPfCombineEntries[4] = {
          "q4nv_combine<0, true>",
          "q4nv_combine<1, true>",
          "q4nv_combine<2, true>",
          "q4nv_combine<3, true>",
      };
      auto fn = cu::jit_kernel(
          dev, qwen4_moe_nvfp4_source, kPfCombineEntries[shared_mode]);
      cu::KernelArgs args;
      args.append(dn);
      args.append(top_w);
      args.append(p2s);
      args.append<CUdeviceptr>(0);
      args.append<CUdeviceptr>(sh_ptr);
      args.append<CUdeviceptr>(sl_ptr);
      args.append(out);
      args.append<int32_t>(M);
      args.append<int32_t>(H_);
      args.append<int32_t>(top_k_);
      args.append<int32_t>(E_);
      const uint32_t gx = static_cast<uint32_t>(((H_ / 8) + 255) / 256);
      encoder.add_kernel_node_raw(
          fn, dim3(gx, static_cast<uint32_t>(M), 1),
          dim3(256, 1, 1), {}, 0, args.args());
    }
  }

  DEFINE_NAME(Qwen4MoeNvfp4Cuda)
  bool is_equivalent(const Primitive& other) const override {
    const auto* rhs = dynamic_cast<const Qwen4MoeNvfp4Cuda*>(&other);
    return rhs && rhs->E_ == E_ && rhs->H_ == H_ && rhs->I_ == I_ &&
        rhs->top_k_ == top_k_ && rhs->has_shared_ == has_shared_ &&
        rhs->has_shared_logits_ == has_shared_logits_ &&
        rhs->shared_logits_is_bf16_ == shared_logits_is_bf16_ &&
        rhs->has_g_outer_ == has_g_outer_ &&
        rhs->g_outer_stride_ == g_outer_stride_ &&
        rhs->has_u_outer_ == has_u_outer_ &&
        rhs->u_outer_stride_ == u_outer_stride_ &&
        rhs->has_d_outer_ == has_d_outer_ &&
        rhs->d_outer_stride_ == d_outer_stride_;
  }
  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    return {inputs[0].shape()};
  }

 private:
  int E_;
  int H_;
  int I_;
  int top_k_;
  bool has_shared_;
  bool has_shared_logits_;
  bool shared_logits_is_bf16_;
  bool has_g_outer_;
  int g_outer_stride_;
  bool has_u_outer_;
  int u_outer_stride_;
  bool has_d_outer_;
  int d_outer_stride_;
};

}  // namespace
}  // namespace mlx::core::qwen4_ops

extern "C" mlx_array* mlx_qwen4_moe_nvfp4_cuda(
    mlx_array* x_h,
    mlx_array* top_ids_h,
    mlx_array* top_w_h,
    mlx_array* shared_out_h,
    mlx_array* shared_logits_h,
    mlx_array* wg_h,
    mlx_array* sg_h,
    mlx_array* g_outer_h,
    mlx_array* wu_h,
    mlx_array* su_h,
    mlx_array* u_outer_h,
    mlx_array* wd_h,
    mlx_array* sd_h,
    mlx_array* d_outer_h,
    int32_t top_k) {
  try {
    using namespace mlx::core;
    using namespace mlx::core::qwen4_ops;
    if (!x_h || !top_ids_h || !top_w_h || !wg_h || !sg_h || !wu_h || !su_h ||
        !wd_h || !sd_h || default_device() != Device::gpu ||
        cu::device(Device::gpu).compute_capability_major() < 8) {
      return nullptr;
    }

    const auto& x = *reinterpret_cast<array*>(x_h);
    const auto& top_ids = *reinterpret_cast<array*>(top_ids_h);
    const auto& top_w = *reinterpret_cast<array*>(top_w_h);
    const auto& wg = *reinterpret_cast<array*>(wg_h);
    const auto& sg = *reinterpret_cast<array*>(sg_h);
    const auto& wu = *reinterpret_cast<array*>(wu_h);
    const auto& su = *reinterpret_cast<array*>(su_h);
    const auto& wd = *reinterpret_cast<array*>(wd_h);
    const auto& sd = *reinterpret_cast<array*>(sd_h);

    if (x.dtype() != bfloat16 || x.ndim() < 2 ||
        (top_ids.dtype() != int32 && top_ids.dtype() != uint32) ||
        top_w.dtype() != float32 ||
        wg.dtype() != uint32 || sg.dtype() != uint8 ||
        wu.dtype() != uint32 || su.dtype() != uint8 ||
        wd.dtype() != uint32 || sd.dtype() != uint8 ||
        wg.ndim() != 3 || sg.ndim() != 3 ||
        wu.ndim() != 3 || su.ndim() != 3 ||
        wd.ndim() != 3 || sd.ndim() != 3) {
      return nullptr;
    }

    const int E = wg.shape(0);
    const int I = wg.shape(1);
    const int H = x.shape(-1);
    if (E < 1 || E > kNvMaxExperts || top_k < 1 || top_k > kNvMaxTopK ||
        top_k > E || H < 128 || (H & 127) != 0 || I < 64 || (I & 63) != 0) {
      return nullptr;
    }

    const int64_t m64 = static_cast<int64_t>(x.size()) / static_cast<int64_t>(H);
    if (m64 < 1 || m64 > 65535 ||
        top_ids.size() != static_cast<size_t>(m64) * static_cast<size_t>(top_k) ||
        top_w.size() != static_cast<size_t>(m64) * static_cast<size_t>(top_k)) {
      return nullptr;
    }

    if (wg.shape() != Shape{E, I, H / 8} ||
        sg.shape() != Shape{E, I, H / 16} ||
        wu.shape() != Shape{E, I, H / 8} ||
        su.shape() != Shape{E, I, H / 16} ||
        wd.shape() != Shape{E, H, I / 8} ||
        sd.shape() != Shape{E, H, I / 16}) {
      return nullptr;
    }

    std::vector<array> inputs{x, top_ids, top_w, wg, sg, wu, su, wd, sd};

    const bool has_shared = (shared_out_h != nullptr);
    bool has_shared_logits = false;
    bool shared_logits_is_bf16 = false;
    if (has_shared) {
      const auto& sh = *reinterpret_cast<array*>(shared_out_h);
      if (sh.dtype() != bfloat16 || sh.size() != x.size()) {
        return nullptr;
      }
      inputs.push_back(sh);
      if (shared_logits_h != nullptr) {
        const auto& sl = *reinterpret_cast<array*>(shared_logits_h);
        if ((sl.dtype() != bfloat16 && sl.dtype() != float32) ||
            sl.size() != static_cast<size_t>(m64)) {
          return nullptr;
        }
        has_shared_logits = true;
        shared_logits_is_bf16 = (sl.dtype() == bfloat16);
        inputs.push_back(sl);
      }
    }

    auto parse_outer = [&](mlx_array* h, bool& has_o, int& stride) -> bool {
      if (!h) {
        has_o = false;
        stride = 0;
        return true;
      }
      const auto& a = *reinterpret_cast<array*>(h);
      if (a.dtype() != float32) return false;
      if (a.size() == static_cast<size_t>(E)) {
        has_o = true;
        stride = 1;
        inputs.push_back(a);
        return true;
      }
      if (a.size() == 1) {
        has_o = true;
        stride = 0;
        inputs.push_back(a);
        return true;
      }
      return false;
    };

    bool has_go = false, has_uo = false, has_do = false;
    int go_stride = 0, uo_stride = 0, do_stride = 0;
    if (!parse_outer(g_outer_h, has_go, go_stride) ||
        !parse_outer(u_outer_h, has_uo, uo_stride) ||
        !parse_outer(d_outer_h, has_do, do_stride)) {
      return nullptr;
    }

    auto stream = default_stream(Device::gpu);
    auto result = array(
        x.shape(), bfloat16,
        std::make_shared<Qwen4MoeNvfp4Cuda>(
            stream, E, H, I, top_k, has_shared, has_shared_logits,
            shared_logits_is_bf16, has_go, go_stride, has_uo, uo_stride,
            has_do, do_stride),
        std::move(inputs));
    return reinterpret_cast<mlx_array*>(new array(std::move(result)));
  } catch (const std::exception& e) {
    std::fprintf(stderr, "mlx_qwen4_moe_nvfp4_cuda: %s\n", e.what());
    return nullptr;
  }
}

#else

extern "C" mlx_array* mlx_qwen4_moe_nvfp4_cuda(
    mlx_array* x_h,
    mlx_array* top_ids_h,
    mlx_array* top_w_h,
    mlx_array* shared_out_h,
    mlx_array* shared_logits_h,
    mlx_array* wg_h,
    mlx_array* sg_h,
    mlx_array* g_outer_h,
    mlx_array* wu_h,
    mlx_array* su_h,
    mlx_array* u_outer_h,
    mlx_array* wd_h,
    mlx_array* sd_h,
    mlx_array* d_outer_h,
    int32_t top_k) {
  (void)x_h; (void)top_ids_h; (void)top_w_h; (void)shared_out_h;
  (void)shared_logits_h;
  (void)wg_h; (void)sg_h; (void)g_outer_h;
  (void)wu_h; (void)su_h; (void)u_outer_h;
  (void)wd_h; (void)sd_h; (void)d_outer_h; (void)top_k;
  return nullptr;
}

#endif
