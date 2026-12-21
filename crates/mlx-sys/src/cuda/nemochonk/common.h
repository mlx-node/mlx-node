#pragma once

#include "mlx_common.h"

#ifdef MLX_NODE_CUDA_ENABLED

#include "cuda/cuda_workspace_registry.h"
#include "mlx/backend/cuda/allocator.h"
#include "mlx/backend/cuda/cuda.h"
#include "mlx/backend/cuda/device.h"
#include "mlx/backend/cuda/utils.h"
#include "mlx/backend/gpu/copy.h"
#include "mlx/primitives.h"
#include "mlx_cuda_ops.h"

#include <cuda.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <unordered_map>
#include <utility>
#include <vector>

// Cross-TU CUDA Graph WAR hazard tracker defined in `cuda/inkling2/paged_attn.cpp`.
namespace mlx_node::inkling2_cuda {
void record_kv_pool_read(
    mlx::core::cu::CommandEncoder& encoder,
    const mlx::core::array& k_pool,
    const mlx::core::array& v_pool,
    const mlx::core::array* k_scale,
    const mlx::core::array* v_scale);
void record_pool_ptr_read(
    mlx::core::cu::CommandEncoder& encoder,
    const mlx::core::array& buf);
void commit_if_kv_pool_read(
    mlx::core::cu::CommandEncoder& encoder,
    const mlx::core::array& k_pool,
    const mlx::core::array& v_pool,
    const mlx::core::array* k_scale,
    const mlx::core::array* v_scale);
void commit_if_pool_ptr_read(
    mlx::core::cu::CommandEncoder& encoder,
    const mlx::core::array& buf);
}  // namespace mlx_node::inkling2_cuda

namespace mlx_node::nemochonk_cuda {

// Keep small decode/verify workspaces (<= 16 MiB) resident across idle periods
// so CUDA Graph buffer addresses stay stable and decode avoids per-step alloc churn.
constexpr size_t kWorkspaceIdleResidentBytes = 16ULL << 20;

inline bool cuda_gpu_active() {
  return mlx::core::default_device() == mlx::core::Device::gpu &&
         mlx::core::cu::device(mlx::core::Device::gpu)
                 .compute_capability_major() >= 8;
}

inline bool is_bf16_or_f32(mlx::core::Dtype dt) {
  return dt == mlx::core::bfloat16 || dt == mlx::core::float32;
}

inline mlx::core::array alloc_temp(
    mlx::core::Shape shape,
    mlx::core::Dtype dtype,
    mlx::core::cu::CommandEncoder& encoder) {
  mlx::core::array a(std::move(shape), dtype, nullptr, {});
  a.set_data(mlx::core::cu::malloc_async(a.nbytes(), encoder));
  encoder.add_temporary(a);
  return a;
}

inline mlx::core::array alloc_persistent(
    mlx::core::Shape shape,
    mlx::core::Dtype dtype,
    mlx::core::cu::CommandEncoder& encoder) {
  mlx::core::array a(std::move(shape), dtype, nullptr, {});
  a.set_data(mlx::core::cu::malloc_async(a.nbytes(), encoder));
  return a;
}

inline void ensure_dynamic_smem(CUfunction fn, int smem_bytes) {
  if (smem_bytes <= 48 * 1024) {
    return;
  }
  static auto* mu = new std::mutex();
  static auto* configured = new std::unordered_map<CUfunction, int>();
  std::lock_guard<std::mutex> lk(*mu);
  auto it = configured->find(fn);
  if (it != configured->end() && it->second >= smem_bytes) {
    return;
  }
  CUresult rc = cuFuncSetAttribute(
      fn, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, smem_bytes);
  if (rc != CUDA_SUCCESS) {
    throw std::runtime_error(
        "nemochonk_cuda: cuFuncSetAttribute(MAX_DYNAMIC_SHARED_SIZE_BYTES) failed");
  }
  (*configured)[fn] = smem_bytes;
}

inline void ensure_smem_carveout(CUfunction fn, int pct) {
  static auto* mu = new std::mutex();
  static auto* done = new std::unordered_map<CUfunction, int>();
  std::lock_guard<std::mutex> lk(*mu);
  auto it = done->find(fn);
  if (it != done->end() && it->second == pct) {
    return;
  }
  (void)cuFuncSetAttribute(
      fn, CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT, pct);
  (*done)[fn] = pct;
}

inline int device_sm_count(int cuda_dev) {
  static auto* mu = new std::mutex();
  static auto* cache = new std::unordered_map<int, int>();
  std::lock_guard<std::mutex> lk(*mu);
  auto it = cache->find(cuda_dev);
  if (it != cache->end()) {
    return it->second;
  }
  int count = 0;
  if (cuDeviceGetAttribute(
          &count, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, cuda_dev) !=
          CUDA_SUCCESS ||
      count <= 0) {
    count = 48;
  }
  (*cache)[cuda_dev] = count;
  return count;
}

inline uint32_t persistent_grid(
    CUfunction fn, int cuda_dev, int max_units, int threads, int smem_bytes = 0) {
  if (max_units <= 0) {
    return 0;
  }
  static auto* mu = new std::mutex();
  static auto* occ_cache = new std::unordered_map<uint64_t, int>();
  const uint64_t key =
      (reinterpret_cast<uintptr_t>(fn) ^ (static_cast<uint64_t>(threads) << 48) ^
       (static_cast<uint64_t>(smem_bytes) << 16));
  int active_blocks = 0;
  {
    std::lock_guard<std::mutex> lk(*mu);
    auto it = occ_cache->find(key);
    if (it != occ_cache->end()) {
      active_blocks = it->second;
    } else {
      if (cuOccupancyMaxActiveBlocksPerMultiprocessor(
              &active_blocks, fn, threads, static_cast<size_t>(smem_bytes)) !=
              CUDA_SUCCESS ||
          active_blocks <= 0) {
        active_blocks = 2;
      }
      (*occ_cache)[key] = active_blocks;
    }
  }
  const int sm_count = device_sm_count(cuda_dev);
  const int persistent = std::max(1, active_blocks * sm_count);
  return static_cast<uint32_t>(std::min(max_units, persistent));
}

template <typename Workspace>
inline void schedule_idle_release(
    Workspace& ws,
    uint64_t my_gen,
    size_t allocated_bytes,
    mlx::core::cu::CommandEncoder& encoder,
    size_t keep_resident_bytes = kWorkspaceIdleResidentBytes) {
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

inline bool nemochonk_cuda_available() {
  return cuda_gpu_active();
}

// ============================================================================
// 1. Wide Residual (wide_residual.cpp)
// ============================================================================
mlx_array* wide_read_norm(
    mlx_array* r,
    mlx_array* read_logit,
    mlx_array* norm_w,
    float eps);

bool wide_dual_read_norm(
    mlx_array* r,
    mlx_array* read_logit_a,
    mlx_array* norm_w_a,
    mlx_array* read_logit_b,
    mlx_array* norm_w_b,
    float eps,
    mlx_array** out_a,
    mlx_array** out_b);

mlx_array* wide_write(
    mlx_array* r,
    mlx_array* u_a,
    mlx_array* u_b,
    mlx_array* write_logit,
    mlx_array* retention_logit,
    float max_forget);

bool wide_write_read_norm(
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
    mlx_array** out_x);

bool wide_write_dual_read_norm(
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
    mlx_array** out_b);

// ============================================================================
// 2. Gated DeltaProduct (gdp.cpp)
// ============================================================================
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
    mlx_array** out_conv_tape);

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
    mlx_array** out_rec_states);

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
    mlx_array** out_rec_state);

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
    mlx_array** out_conv_tape);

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
    mlx_array** out_conv_tape);

mlx_array* gdp_replay_commit(
    mlx_array* rec_state_in,
    mlx_array* k_hat_tape,
    mlx_array* v_tape,
    mlx_array* g_beta_tape,
    mlx_array* keep_steps);

mlx_array* gdp_replay_commit_lane(
    mlx_array* rec_state_in,
    mlx_array* k_hat_tape,
    mlx_array* v_tape,
    mlx_array* g_beta_tape,
    uint32_t lane_idx,
    uint32_t keep_steps);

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
    mlx_array** out_rec_states);

// ============================================================================
// 3. DeepSeek Sparse Attention & Lightning Indexer (dsa.cpp)
// ============================================================================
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
    mlx_array** out_index_scales);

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
    uint32_t max_seq_len_hint);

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
    uint32_t max_seq_len_hint);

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
    uint32_t max_seq_len_hint);

mlx_array* dsa_flat_overlay_mqa(
    mlx_array* q,
    mlx_array* k_base,
    mlx_array* v_base,
    mlx_array* k_ov,
    mlx_array* v_ov,
    mlx_array* topk_indices,
    uint32_t start_pos,
    float sm_scale,
    bool use_sparse);

mlx_array* fp8_roundtrip_128(mlx_array* x);

bool fp8_quantize_128(
    mlx_array* x,
    mlx_array** out_q,
    mlx_array** out_scales);

// ============================================================================
// 4. MXFP4 LatentMoE & Router (moe.cpp)
// ============================================================================
mlx_array* clamped_relu2(mlx_array* x, float scale, bool round_tanh_bf16);

bool moe_router(
    mlx_array* logits,
    mlx_array* bias,
    uint32_t top_k,
    float routed_scale,
    bool bias_in_logit_space,
    mlx_array** out_indices,
    mlx_array** out_weights);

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
    bool round_tanh_bf16);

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
    bool round_tanh_bf16);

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
    bool round_tanh_bf16);

// ============================================================================
// 5. Quantizers, Linear, LM Head, TopK16 & Sparse Sampler (lm_head.cpp)
// ============================================================================
bool mxfp8_pack_with_scale(
    mlx_array* w,
    mlx_array* qscale_weight,
    mlx_array** out_packed,
    mlx_array** out_scales);

bool mxfp8_quantize(
    mlx_array* w,
    mlx_array** out_packed,
    mlx_array** out_scales);

bool mxfp4_quantize(
    mlx_array* w,
    mlx_array** out_packed,
    mlx_array** out_scales);

mlx_array* bf16_linear(mlx_array* x, mlx_array* w, float clamp_relu2_scale);

bool bf16_linear_split2(
    mlx_array* x,
    mlx_array* w,
    uint32_t split_n,
    mlx_array** out0,
    mlx_array** out1);

mlx_array* mxfp8_linear(
    mlx_array* x,
    mlx_array* w_u32,
    mlx_array* s_u8,
    float clamp_relu2_scale);

mlx_array* lm_head_f32(mlx_array* x, mlx_array* w);

mlx_array* lm_head_argmax(mlx_array* x, mlx_array* w);

mlx_array* mxfp8_lm_head_argmax(
    mlx_array* x,
    mlx_array* w_u32,
    mlx_array* s_u8);

mlx_array* mxfp4_lm_head_argmax(
    mlx_array* x,
    mlx_array* w_q,
    mlx_array* w_s);

bool mxfp4_lm_head_topk16(
    mlx_array* x,
    mlx_array* w_q,
    mlx_array* w_s,
    mlx_array** out_ids,
    mlx_array** out_vals,
    mlx_array** out_no_nan);

bool sparse_topk16_sample(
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
    mlx_array** out_sparse_probs);

// ============================================================================
// 6. Parallel Cold NVRTC Module Precompilation
// ============================================================================
void precompile_dsa_module(mlx::core::cu::Device& device);
void precompile_lm_head_module(mlx::core::cu::Device& device);
void precompile_moe_module(mlx::core::cu::Device& device);
void precompile_gdp_module(mlx::core::cu::Device& device);
void precompile_wide_residual_module(mlx::core::cu::Device& device);

}  // namespace mlx_node::nemochonk_cuda

#endif  // MLX_NODE_CUDA_ENABLED
