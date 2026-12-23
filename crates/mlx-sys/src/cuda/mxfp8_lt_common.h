#pragma once

#ifdef MLX_NODE_CUDA_ENABLED

#include "cuda/cuda_workspace_registry.h"
#include "mlx/backend/cuda/cublas_utils.h"
#include "mlx/backend/cuda/device.h"

#include <algorithm>
#include <climits>
#include <cstdint>
#include <exception>
#include <list>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace mlx_node_mxfp8_lt {

constexpr size_t kMxfp8LtWorkspaceBytes = 32u << 20;
constexpr size_t kMxfp8LtIdleResidentBytes = 16u << 20;

inline uint8_t mxfp8_ptr_align_bucket(const void* ptr) {
  if (!ptr) {
    return 0;
  }
  const auto addr = reinterpret_cast<std::uintptr_t>(ptr);
  if ((addr & 15u) == 0) {
    return 3;
  }
  if ((addr & 7u) == 0) {
    return 2;
  }
  return 1;
}

inline std::pair<cublasLtHandle_t, cublasLtMatmulPreference_t>
get_mxfp8_lt_handles(mlx::core::cu::Device& device) {
  const int dev_id = device.cuda_device();
  thread_local std::vector<
      std::pair<cublasLtHandle_t, cublasLtMatmulPreference_t>>
      tl_cache;
  if (dev_id >= 0 && static_cast<size_t>(dev_id) < tl_cache.size() &&
      tl_cache[static_cast<size_t>(dev_id)].first) {
    return tl_cache[static_cast<size_t>(dev_id)];
  }
  static std::mutex init_mu;
  // Intentionally leaked so cuBLASLt handles are not torn down inside loader
  // lock on process exit.
  static auto* dev_handles = new std::unordered_map<
      int,
      std::pair<cublasLtHandle_t, cublasLtMatmulPreference_t>>();
  std::pair<cublasLtHandle_t, cublasLtMatmulPreference_t> result{
      nullptr, nullptr};
  {
    std::lock_guard<std::mutex> lk(init_mu);
    if (auto it = dev_handles->find(dev_id); it != dev_handles->end()) {
      result = it->second;
    } else {
      device.make_current();
      cublasLtHandle_t handle = nullptr;
      cublasLtMatmulPreference_t pref = nullptr;
      if (cublasLtCreate(&handle) != CUBLAS_STATUS_SUCCESS) {
        return {nullptr, nullptr};
      }
      if (cublasLtMatmulPreferenceCreate(&pref) != CUBLAS_STATUS_SUCCESS) {
        (void)cublasLtDestroy(handle);
        return {nullptr, nullptr};
      }
      uint64_t ws_bytes = kMxfp8LtWorkspaceBytes;
      if (cublasLtMatmulPreferenceSetAttribute(
              pref,
              CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
              &ws_bytes,
              sizeof(ws_bytes)) != CUBLAS_STATUS_SUCCESS) {
        (void)cublasLtMatmulPreferenceDestroy(pref);
        (void)cublasLtDestroy(handle);
        return {nullptr, nullptr};
      }
      result = {handle, pref};
      dev_handles->emplace(dev_id, result);
    }
  }
  if (dev_id >= 0) {
    if (static_cast<size_t>(dev_id) >= tl_cache.size()) {
      tl_cache.resize(static_cast<size_t>(dev_id) + 1, {nullptr, nullptr});
    }
    tl_cache[static_cast<size_t>(dev_id)] = result;
  }
  return result;
}

struct Mxfp8LtPlanKey {
  int dev;
  int M;
  int N;
  int K;
  uint8_t align_bits;

  bool operator==(const Mxfp8LtPlanKey& o) const noexcept {
    return dev == o.dev && M == o.M && N == o.N && K == o.K &&
        align_bits == o.align_bits;
  }
};

struct Mxfp8LtPlanKeyHash {
  size_t operator()(const Mxfp8LtPlanKey& k) const noexcept {
    size_t h = std::hash<int>{}(k.dev);
    h ^= std::hash<int>{}(k.M) + 0x9e3779b9 + (h << 6) + (h >> 2);
    h ^= std::hash<int>{}(k.N) + 0x9e3779b9 + (h << 6) + (h >> 2);
    h ^= std::hash<int>{}(k.K) + 0x9e3779b9 + (h << 6) + (h >> 2);
    h ^= std::hash<uint8_t>{}(k.align_bits) + 0x9e3779b9 + (h << 6) + (h >> 2);
    return h;
  }
};

struct Mxfp8LtPlan {
  cublasLtMatmulDesc_t matmul_desc{nullptr};
  cublasLtMatrixLayout_t a_desc{nullptr};
  cublasLtMatrixLayout_t b_desc{nullptr};
  cublasLtMatrixLayout_t out_desc{nullptr};
  cublasLtMatmulHeuristicResult_t heuristic{};
  bool has_heuristic{false};
  bool unsupported{false};
  cublasStatus_t last_status{CUBLAS_STATUS_SUCCESS};
  std::string subgraph_key;
  bool is_updatable{true};
  bool has_subgraph_key{false};

  Mxfp8LtPlan() = default;
  Mxfp8LtPlan(const Mxfp8LtPlan&) = delete;
  Mxfp8LtPlan& operator=(const Mxfp8LtPlan&) = delete;

  ~Mxfp8LtPlan() {
    if (a_desc) (void)cublasLtMatrixLayoutDestroy(a_desc);
    if (b_desc) (void)cublasLtMatrixLayoutDestroy(b_desc);
    if (out_desc) (void)cublasLtMatrixLayoutDestroy(out_desc);
    if (matmul_desc) (void)cublasLtMatmulDescDestroy(matmul_desc);
  }
};

class Mxfp8LtPlanCache {
 public:
  static constexpr size_t kMaxEntries = 512;

  Mxfp8LtPlan* get_or_create(
      const Mxfp8LtPlanKey& key,
      cublasLtHandle_t handle,
      cublasLtMatmulPreference_t pref,
      const void* aligned_scale_placeholder) {
    if (auto it = map_.find(key); it != map_.end()) {
      lru_.splice(lru_.begin(), lru_, it->second);
      return &it->second->second;
    }

    if (lru_.size() >= kMaxEntries) {
      map_.erase(lru_.back().first);
      lru_.pop_back();
    }

    lru_.emplace_front();
    lru_.front().first = key;
    Mxfp8LtPlan& plan = lru_.front().second;
    map_.emplace(key, lru_.begin());

    auto fail_transient = [&]() -> Mxfp8LtPlan* {
      // Do NOT cache transient descriptor/layout creation failures (e.g.
      // CUBLAS_STATUS_ALLOC_FAILED) as permanently unsupported; erase the
      // partial entry so subsequent calls retry cleanly after memory recovers.
      map_.erase(key);
      lru_.pop_front();
      return nullptr;
    };

    auto fail_unsupported = [&]() -> Mxfp8LtPlan* {
      plan.unsupported = true;
      plan.has_heuristic = false;
      return &plan;
    };

    if (cublasLtMatmulDescCreate(
            &plan.matmul_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) !=
        CUBLAS_STATUS_SUCCESS) {
      return fail_transient();
    }

    // Ensure non-null 16B-aligned placeholder for cuBLASLt heuristic lookup.
    const void* scale_placeholder = aligned_scale_placeholder;
    if (!scale_placeholder ||
        (reinterpret_cast<std::uintptr_t>(scale_placeholder) & 15u) != 0) {
      scale_placeholder = reinterpret_cast<const void*>(std::uintptr_t{16});
    }

    // Row-major swap: out^T [N, M] = W [N, K] @ x_q^T [K, M]
    //   A_col = W   stored [K, N] col-major, OP_T -> [N, K]
    //   B_col = x_q stored [K, M] col-major, OP_N -> [K, M]
    //   D_col = out stored [N, M] col-major       -> [N, M]
    cublasOperation_t a_op = CUBLAS_OP_T;
    cublasOperation_t b_op = CUBLAS_OP_N;
    cublasLtMatmulMatrixScale_t scale_mode =
        CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0;
    cublasLtPointerMode_t ptr_mode = CUBLASLT_POINTER_MODE_HOST;

    if (cublasLtMatmulDescSetAttribute(
            plan.matmul_desc,
            CUBLASLT_MATMUL_DESC_TRANSA,
            &a_op,
            sizeof(a_op)) != CUBLAS_STATUS_SUCCESS ||
        cublasLtMatmulDescSetAttribute(
            plan.matmul_desc,
            CUBLASLT_MATMUL_DESC_TRANSB,
            &b_op,
            sizeof(b_op)) != CUBLAS_STATUS_SUCCESS ||
        cublasLtMatmulDescSetAttribute(
            plan.matmul_desc,
            CUBLASLT_MATMUL_DESC_A_SCALE_MODE,
            &scale_mode,
            sizeof(scale_mode)) != CUBLAS_STATUS_SUCCESS ||
        cublasLtMatmulDescSetAttribute(
            plan.matmul_desc,
            CUBLASLT_MATMUL_DESC_B_SCALE_MODE,
            &scale_mode,
            sizeof(scale_mode)) != CUBLAS_STATUS_SUCCESS ||
        cublasLtMatmulDescSetAttribute(
            plan.matmul_desc,
            CUBLASLT_MATMUL_DESC_POINTER_MODE,
            &ptr_mode,
            sizeof(ptr_mode)) != CUBLAS_STATUS_SUCCESS ||
        cublasLtMatmulDescSetAttribute(
            plan.matmul_desc,
            CUBLASLT_MATMUL_DESC_A_SCALE_POINTER,
            &scale_placeholder,
            sizeof(scale_placeholder)) != CUBLAS_STATUS_SUCCESS ||
        cublasLtMatmulDescSetAttribute(
            plan.matmul_desc,
            CUBLASLT_MATMUL_DESC_B_SCALE_POINTER,
            &scale_placeholder,
            sizeof(scale_placeholder)) != CUBLAS_STATUS_SUCCESS) {
      return fail_transient();
    }

    if (cublasLtMatrixLayoutCreate(
            &plan.a_desc,
            CUDA_R_8F_E4M3,
            static_cast<uint64_t>(key.K),
            static_cast<uint64_t>(key.N),
            key.K) != CUBLAS_STATUS_SUCCESS ||
        cublasLtMatrixLayoutCreate(
            &plan.b_desc,
            CUDA_R_8F_E4M3,
            static_cast<uint64_t>(key.K),
            static_cast<uint64_t>(key.M),
            key.K) != CUBLAS_STATUS_SUCCESS ||
        cublasLtMatrixLayoutCreate(
            &plan.out_desc,
            CUDA_R_16BF,
            static_cast<uint64_t>(key.N),
            static_cast<uint64_t>(key.M),
            key.N) != CUBLAS_STATUS_SUCCESS) {
      return fail_transient();
    }

    cublasLtMatmulHeuristicResult_t candidates[8]{};
    int returned = 0;
    cublasStatus_t st = cublasLtMatmulAlgoGetHeuristic(
        handle,
        plan.matmul_desc,
        plan.a_desc,
        plan.b_desc,
        plan.out_desc,
        plan.out_desc,
        pref,
        8,
        candidates,
        &returned);
    if (st == CUBLAS_STATUS_SUCCESS && returned > 0) {
      for (int i = 0; i < returned; ++i) {
        if (candidates[i].state == CUBLAS_STATUS_SUCCESS &&
            candidates[i].workspaceSize <= kMxfp8LtWorkspaceBytes) {
          plan.heuristic = candidates[i];
          plan.has_heuristic = true;
          return &plan;
        }
      }
      return fail_unsupported();
    }
    if (st == CUBLAS_STATUS_SUCCESS || st == CUBLAS_STATUS_NOT_SUPPORTED) {
      return fail_unsupported();
    }
    return fail_transient();
  }

 private:
  using Entry = std::pair<Mxfp8LtPlanKey, Mxfp8LtPlan>;
  std::list<Entry> lru_;
  std::unordered_map<
      Mxfp8LtPlanKey,
      std::list<Entry>::iterator,
      Mxfp8LtPlanKeyHash>
      map_;
};

inline Mxfp8LtPlanCache& get_mxfp8_lt_plan_cache() {
  thread_local Mxfp8LtPlanCache cache;
  return cache;
}

// Persistent per-(device, stream) cuBLASLt workspace (up to 32 MiB) shared
// across all MXFP8 cublasLtMatmul callers. Avoids per-projection cudaMallocAsync
// churn that otherwise trips sm_121's 25 MB graph limit, and releases the
// buffer back to the allocator when the stream goes idle or static workspaces
// are drained.
struct Mxfp8LtWorkspace {
  std::mutex mu;
  uint64_t use_gen = 0;
  size_t cap_lt_ws = 0;
  std::optional<mlx::core::array> lt_ws;

  static size_t bucket_size(
      size_t need, size_t b0, size_t b1, size_t b2, size_t b3, size_t step) {
    if (need <= b0) return b0;
    if (need <= b1) return b1;
    if (need <= b2) return b2;
    if (need <= b3) return b3;
    return ((need + step - 1) / step) * step;
  }

  size_t allocated_bytes_locked() const noexcept {
    return lt_ws ? lt_ws->nbytes() : 0;
  }

  void reset_locked() {
    lt_ws.reset();
    cap_lt_ws = 0;
  }

  void ensure_locked(size_t need_lt_ws, mlx::core::cu::CommandEncoder& encoder) {
    if (need_lt_ws == 0 || (need_lt_ws <= cap_lt_ws && lt_ws)) {
      return;
    }
    if (need_lt_ws > kMxfp8LtWorkspaceBytes) {
      throw std::overflow_error(
          "Mxfp8LtWorkspace: lt_ws size exceeds max workspace");
    }
    const size_t new_cap = std::min(
        kMxfp8LtWorkspaceBytes,
        bucket_size(
            need_lt_ws, 4u << 20, 8u << 20, 16u << 20, 32u << 20, 4u << 20));
    mlx::core::array new_lt(
        mlx::core::Shape{static_cast<int>(new_cap)},
        mlx::core::uint8,
        nullptr,
        {});
    new_lt.set_data(mlx::core::cu::malloc_async(new_lt.nbytes(), encoder));
    if (lt_ws) {
      encoder.add_temporary(std::move(*lt_ws));
      lt_ws.reset();
    }
    lt_ws.emplace(std::move(new_lt));
    cap_lt_ws = new_cap;
  }
};

inline Mxfp8LtWorkspace& get_mxfp8_lt_workspace(int dev, int stream_idx) {
  static std::mutex mu;
  // Intentionally leaked so GPU buffers are not destroyed during teardown.
  static auto* map = new std::unordered_map<uint64_t, Mxfp8LtWorkspace>();
  static const bool registered = []() {
    mlx_cuda_register_workspace_cleaner([]() {
      std::vector<Mxfp8LtWorkspace*> entries;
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
  const uint64_t key =
      (static_cast<uint64_t>(static_cast<uint32_t>(dev)) << 32) |
      static_cast<uint32_t>(stream_idx);
  std::lock_guard<std::mutex> lk(mu);
  return map->try_emplace(key).first->second;
}

template <typename Workspace>
inline void schedule_idle_release(
    Workspace& ws,
    uint64_t my_gen,
    size_t allocated_bytes,
    mlx::core::cu::CommandEncoder& encoder,
    size_t keep_resident_bytes = kMxfp8LtIdleResidentBytes) {
  if (allocated_bytes <= keep_resident_bytes) {
    return;
  }
  encoder.add_completed_handler([&ws, my_gen, keep_resident_bytes]() {
    std::lock_guard<std::mutex> lk(ws.mu);
    if (ws.use_gen == my_gen &&
        ws.allocated_bytes_locked() > keep_resident_bytes) {
      ws.reset_locked();
    }
  });
}

// Launch Blackwell native MXFP8 x MXFP8 cublasLtMatmul (VEC32_UE8M0) on
// pre-quantized E4M3 tensors with F8_128x4 swizzled UE8M0 scales:
//   out [M, N] (BF16) = x_q [M, K] (E4M3) @ w^T [K, N] (E4M3)
// Set `mark_x_as_output = true` when `x_q` / `x_s_swz` live in a persistent
// per-stream scratch workspace that will be overwritten by the next projection
// so CUDA Graph dependency tracking enforces happens-before.
inline bool try_launch_mxfp8_cublaslt_prequant(
    mlx::core::cu::CommandEncoder& encoder,
    mlx::core::Stream s,
    const mlx::core::array& x_q,
    const mlx::core::array& x_s_swz,
    const mlx::core::array& w,
    const mlx::core::array& w_s_swz,
    mlx::core::array& out,
    int M,
    int N,
    int K,
    bool mark_x_as_output = false) {
  if (encoder.device().compute_capability_major() < 10 || M < 1 || N < 16 ||
      (N % 16) != 0 || K < 128 || (K % 128) != 0) {
    return false;
  }

  const void* xq_ptr = mlx::core::gpu_ptr<void>(x_q);
  const void* w_ptr = mlx::core::gpu_ptr<void>(w);
  void* out_ptr = mlx::core::gpu_ptr<void>(out);
  const void* a_scale_ptr = mlx::core::gpu_ptr<void>(w_s_swz);
  const void* b_scale_ptr = mlx::core::gpu_ptr<void>(x_s_swz);
  if (!xq_ptr || !w_ptr || !out_ptr || !a_scale_ptr || !b_scale_ptr) {
    return false;
  }
  if (((reinterpret_cast<std::uintptr_t>(a_scale_ptr) |
        reinterpret_cast<std::uintptr_t>(b_scale_ptr)) &
       15u) != 0) {
    return false;
  }

  auto [lt_handle, lt_pref] = get_mxfp8_lt_handles(encoder.device());
  if (!lt_handle || !lt_pref) {
    return false;
  }

  const int dev_id = encoder.device().cuda_device();
  const uint8_t align_bits = static_cast<uint8_t>(
      mxfp8_ptr_align_bucket(out_ptr) |
      (mxfp8_ptr_align_bucket(xq_ptr) << 2) |
      (mxfp8_ptr_align_bucket(w_ptr) << 4));
  Mxfp8LtPlanKey plan_key{dev_id, M, N, K, align_bits};
  Mxfp8LtPlan* plan = get_mxfp8_lt_plan_cache().get_or_create(
      plan_key, lt_handle, lt_pref, a_scale_ptr);
  if (!plan || !plan->has_heuristic || plan->unsupported) {
    return false;
  }

  const size_t ws_bytes = plan->heuristic.workspaceSize;
  std::optional<mlx::core::array> lt_ws_ref;
  if (ws_bytes > 0) {
    auto& lt_ws = get_mxfp8_lt_workspace(dev_id, s.index);
    uint64_t my_gen = 0;
    size_t alloc_bytes = 0;
    try {
      std::lock_guard<std::mutex> lk(lt_ws.mu);
      lt_ws.ensure_locked(ws_bytes, encoder);
      my_gen = ++lt_ws.use_gen;
      alloc_bytes = lt_ws.allocated_bytes_locked();
      lt_ws_ref = lt_ws.lt_ws;
    } catch (const std::exception&) {
      (void)cudaGetLastError();
      return false;
    }
    encoder.add_temporary(*lt_ws_ref);
    schedule_idle_release(
        lt_ws, my_gen, alloc_bytes, encoder, kMxfp8LtIdleResidentBytes);
  }

  cublasStatus_t st = cublasLtMatmulDescSetAttribute(
      plan->matmul_desc,
      CUBLASLT_MATMUL_DESC_A_SCALE_POINTER,
      &a_scale_ptr,
      sizeof(a_scale_ptr));
  if (st == CUBLAS_STATUS_SUCCESS) {
    st = cublasLtMatmulDescSetAttribute(
        plan->matmul_desc,
        CUBLASLT_MATMUL_DESC_B_SCALE_POINTER,
        &b_scale_ptr,
        sizeof(b_scale_ptr));
  }
  if (st != CUBLAS_STATUS_SUCCESS) {
    return false;
  }

  const float alpha = 1.0f;
  const float beta = 0.0f;
  void* ws_ptr =
      (ws_bytes > 0 && lt_ws_ref) ? mlx::core::gpu_ptr<void>(*lt_ws_ref) : nullptr;

  auto capture = encoder.capture_context();
  st = cublasLtMatmul(
      lt_handle,
      plan->matmul_desc,
      &alpha,
      w_ptr,       // A_col = W (OP_T)
      plan->a_desc,
      xq_ptr,      // B_col = x_q (OP_N)
      plan->b_desc,
      &beta,
      out_ptr,
      plan->out_desc,
      out_ptr,
      plan->out_desc,
      &plan->heuristic.algo,
      ws_ptr,
      ws_bytes,
      encoder.stream());
  if (st == CUBLAS_STATUS_SUCCESS) {
    plan->last_status = CUBLAS_STATUS_SUCCESS;
    encoder.set_input_array(x_q);
    encoder.set_input_array(w);
    encoder.set_input_array(x_s_swz);
    encoder.set_input_array(w_s_swz);
    encoder.set_output_array(out);
    if (mark_x_as_output) {
      // Mark persistent activation workspace buffers as outputs of the GEMM so
      // CUDA Graph dependency tracking enforces happens-before before reuse.
      encoder.set_output_array(x_q);
      encoder.set_output_array(x_s_swz);
    }
    if (ws_ptr) {
      // Mark persistent cuBLASLt workspace as output for CUDA Graph safety.
      encoder.set_output_array(*lt_ws_ref);
    }
    capture.discard = true;
    encoder.add_captured_graph_cached(
        capture.graph,
        plan->subgraph_key,
        plan->is_updatable,
        plan->has_subgraph_key);
    return true;
  }
  // Keep the known-good heuristic plan intact on a transient runtime launch
  // failure so subsequent calls can retry; only heuristic lookup failures
  // permanently mark a plan unsupported.
  capture.discard = true;
  plan->last_status = st;
  return false;
}

}  // namespace mlx_node_mxfp8_lt

#endif  // MLX_NODE_CUDA_ENABLED
