#pragma once

#include "mlx_common.h"

#ifdef MLX_NODE_CUDA_ENABLED

#include "mlx_cuda_ops.h"
#include "mlx/backend/gpu/copy.h"
#include "mlx/primitives.h"

#include <mutex>
#include <stdexcept>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace mlx_node::inkling2_cuda {

// Multi-entry NVRTC module bundler with thread-local zero-lock lookup,
// `MLX_CUDA_DISK_CACHE` + `cu::jit_cache_signature(device)` caching, and
// automatic fallback to `cu::jit_kernel` for entries outside the hot bundle.
CUfunction ink2_jit_bundled_kernel(
    mlx::core::cu::Device& device,
    const char* tag,
    std::string_view src,
    const std::vector<const char*>& entries,
    std::string_view entry);

// Warm (compile or load from disk cache) a bundled NVRTC module upfront.
void ink2_jit_warm_bundle(
    mlx::core::cu::Device& device,
    const char* tag,
    std::string_view src,
    const std::vector<const char*>& entries);

constexpr int kHidden = 2304;
constexpr int kNumHeads = 24;
constexpr int kNumKvHeads = 8;
constexpr int kHeadDim = 128;
constexpr int kGqa = 3;
constexpr int kRelDim = 16;
constexpr int kRelExtent = 1024;
constexpr int kSlidingWindow = 1024;
constexpr int kNumExperts = 128;
constexpr int kTopK = 8;
constexpr int kInter = 1152;
constexpr int kLoopRank = 64;
constexpr float kLog2E = 1.4426950408889634f;
constexpr float kLn2 = 0.6931471805599453f;
constexpr float kRmsEps = 1e-6f;
constexpr float kQkClip = 22.627416997969522f;
constexpr float kRelClip = 8.0f;
constexpr float kStaticConvScale = 0.44721359549995793f;
constexpr float kDynConvScale = 0.3333333333333333f;

inline mlx::core::array alloc_temp(
    mlx::core::Shape shape,
    mlx::core::Dtype dtype,
    mlx::core::cu::CommandEncoder& encoder) {
  mlx::core::array a(std::move(shape), dtype, nullptr, {});
  a.set_data(mlx::core::cu::malloc_async(a.nbytes(), encoder));
  encoder.add_temporary(a);
  return a;
}

inline void ensure_dynamic_smem(CUfunction fn, int smem_bytes) {
  static std::mutex mu;
  static std::unordered_map<CUfunction, int> configured;
  std::lock_guard<std::mutex> lock(mu);
  auto it = configured.find(fn);
  if (it != configured.end() && it->second >= smem_bytes) {
    return;
  }
  int static_smem = 0;
  cuFuncGetAttribute(&static_smem, CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES, fn);
  if (smem_bytes > 49152 - static_smem) {
    CUresult rc = cuFuncSetAttribute(
        fn, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, smem_bytes);
    if (rc != CUDA_SUCCESS) {
      throw std::runtime_error(
          "cuFuncSetAttribute(CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES) failed");
    }
  }
  configured[fn] = smem_bytes;
}

// ============================================================================
// Paged-path & generic Inkling-2-Mini helper ops (`src/cuda/inkling2/paged_ops.cpp`)
// Forwarded from `src/metal/mlx_inkling2_ops.cpp` when `MLX_NODE_CUDA_ENABLED`.
// ============================================================================

mlx_array* gate_sink_cuda(
    mlx_array* o_ptr,
    mlx_array* gate_ptr,
    mlx_array* lse_ptr,
    mlx_array* sink_ptr);

mlx_array* situ_cuda(
    mlx_array* gate_up_ptr,
    mlx_array* outer_scale_ptr,
    mlx_array* expert_indices_ptr,
    float gate_softcap,
    float up_softcap,
    bool interleaved);

mlx_array* loop_blend_rms_norm_cuda(
    mlx_array* dest_ptr,
    mlx_array* msg_ptr,
    mlx_array* gain_raw_ptr,
    mlx_array* forget_raw_ptr,
    mlx_array* norm_weight_ptr,
    float eps,
    bool output_f32);

bool sconv_k4_cuda(
    mlx_array* x_ptr,
    mlx_array* weight_ptr,
    mlx_array* history_in_ptr,
    mlx_array* dyn_taps_ptr,
    mlx_array* tree_rows_ptr,
    mlx_array** out_y,
    mlx_array** out_history);

bool qr_clip_cuda(
    mlx_array* q_in_ptr,
    mlx_array* r_in_ptr,
    mlx_array* q_clip_ptr,
    mlx_array* rel_clip_ptr,
    mlx_array* tau_ptr,
    uint32_t num_heads,
    uint32_t head_dim,
    uint32_t d_rel,
    float qk_thresh,
    float rel_thresh,
    float eps,
    bool output_f32,
    bool r_round_bf16,
    mlx_array** out_q,
    mlx_array** out_r);

bool sconv_k4_kv_prep_cuda(
    mlx_array* k_in_ptr,
    mlx_array* v_in_ptr,
    mlx_array* k_weight_ptr,
    mlx_array* v_weight_ptr,
    mlx_array* dyn_k_ptr,
    mlx_array* dyn_v_ptr,
    mlx_array* cu_seqlens_ptr,
    mlx_array* const* k_hists_ptr,
    mlx_array* const* v_hists_ptr,
    uint32_t num_seqs,
    bool packed_hist,
    uint32_t num_kv_heads,
    uint32_t head_dim,
    float qk_thresh,
    float v_eps,
    float l2_eps,
    mlx_array* tree_rows_ptr,
    mlx_array** out_k,
    mlx_array** out_v,
    mlx_array** out_k_hist,
    mlx_array** out_v_hist);

bool sconv_k4_kv_prep_paged_cuda(
    mlx_array* k_in_ptr,
    mlx_array* v_in_ptr,
    mlx_array* k_weight_ptr,
    mlx_array* v_weight_ptr,
    mlx_array* dyn_k_ptr,
    mlx_array* dyn_v_ptr,
    mlx_array* cu_seqlens_ptr,
    mlx_array* const* k_hists_ptr,
    mlx_array* const* v_hists_ptr,
    mlx_array* k_pool_ptr,
    mlx_array* v_pool_ptr,
    mlx_array* k_scale_ptr,
    mlx_array* v_scale_ptr,
    mlx_array* slot_mapping_ptr,
    uint32_t num_seqs,
    bool packed_hist,
    uint32_t num_kv_heads,
    uint32_t head_dim,
    uint32_t block_size,
    uint32_t kv_mode,
    float qk_thresh,
    float v_eps,
    float l2_eps,
    mlx_array* tree_rows_ptr,
    mlx_array** out_k_pool,
    mlx_array** out_v_pool,
    mlx_array** out_k_scale,
    mlx_array** out_v_scale,
    mlx_array** out_k_hist,
    mlx_array** out_v_hist);

bool qr_clip_sconv_k4_kv_prep_paged_cuda(
    mlx_array* q_in_ptr,
    mlx_array* r_in_ptr,
    mlx_array* q_clip_ptr,
    mlx_array* rel_clip_ptr,
    mlx_array* tau_ptr,
    mlx_array* k_in_ptr,
    mlx_array* v_in_ptr,
    mlx_array* k_weight_ptr,
    mlx_array* v_weight_ptr,
    mlx_array* dyn_k_ptr,
    mlx_array* dyn_v_ptr,
    mlx_array* cu_seqlens_ptr,
    mlx_array* const* k_hists_ptr,
    mlx_array* const* v_hists_ptr,
    mlx_array* k_pool_ptr,
    mlx_array* v_pool_ptr,
    mlx_array* k_scale_ptr,
    mlx_array* v_scale_ptr,
    mlx_array* slot_mapping_ptr,
    uint32_t num_seqs,
    bool packed_hist,
    uint32_t num_q_heads,
    uint32_t num_kv_heads,
    uint32_t head_dim,
    uint32_t d_rel,
    uint32_t block_size,
    uint32_t kv_mode,
    float qk_thresh,
    float rel_thresh,
    float v_eps,
    float l2_eps,
    bool r_round_bf16,
    mlx_array* tree_rows_ptr,
    mlx_array** out_q,
    mlx_array** out_r,
    mlx_array** out_k_pool,
    mlx_array** out_v_pool,
    mlx_array** out_k_scale,
    mlx_array** out_v_scale,
    mlx_array** out_k_hist,
    mlx_array** out_v_hist);

bool paged_kv_path_commit_cuda(
    mlx_array* k_pool_ptr,
    mlx_array* v_pool_ptr,
    mlx_array* k_scale_ptr,
    mlx_array* v_scale_ptr,
    mlx_array* src_slots_ptr,
    mlx_array* dst_slots_ptr,
    uint32_t num_kv_heads,
    uint32_t head_dim,
    uint32_t block_size,
    uint32_t kv_mode,
    mlx_array** out_k_pool,
    mlx_array** out_v_pool,
    mlx_array** out_k_scale,
    mlx_array** out_v_scale);

mlx_array* block_attn_res_cuda(
    mlx_array* const* sources_ptr,
    uint32_t num_sources,
    mlx_array* addend_ptr,
    mlx_array* queries_ptr,
    mlx_array* norm_weight_ptr,
    float attn_res_eps,
    float norm_eps,
    bool squeeze_q1,
    bool output_f32);

mlx_array* pair_rms_norm_cuda(
    mlx_array* dest_ptr,
    mlx_array* msg_ptr,
    float eps,
    bool output_f32);

bool sconv_k4_ragged_cuda(
    mlx_array* x_ptr,
    mlx_array* weight_ptr,
    mlx_array* dyn_taps_ptr,
    mlx_array* cu_seqlens_ptr,
    mlx_array* res_a_ptr,
    mlx_array* res_b_ptr,
    mlx_array* const* hists_ptr,
    uint32_t num_seqs,
    bool packed_hist,
    mlx_array* tree_rows_ptr,
    mlx_array** out_y,
    mlx_array** out_history);

bool oproj_sconv_k4_ragged_cuda(
    mlx_array* y_ptr,
    mlx_array* weight_ptr,
    mlx_array* scales_ptr,
    mlx_array* conv_weight_ptr,
    mlx_array* cu_seqlens_ptr,
    mlx_array* res_a_ptr,
    mlx_array* const* hists_ptr,
    uint32_t num_seqs,
    bool packed_hist,
    mlx_array* tree_rows_ptr,
    mlx_array** out_y,
    mlx_array** out_history,
    mlx_array** out_tape);

mlx_array* lm_head_softcap_cuda_generic(
    mlx_array* logits_ptr,
    mlx_array* bias_ptr,
    uint32_t out_cols,
    float softcap,
    bool bias_round_bf16);

mlx_array* lm_head_softcap_argmax_cuda_generic(
    mlx_array* logits_ptr,
    mlx_array* bias_ptr,
    uint32_t out_cols,
    float softcap,
    bool bias_round_bf16);

}  // namespace mlx_node::inkling2_cuda

#endif  // MLX_NODE_CUDA_ENABLED
