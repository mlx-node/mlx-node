#include "cuda/qwen4/common.h"

#ifdef MLX_NODE_CUDA_ENABLED

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <optional>
#include <stdexcept>
#include <vector>

namespace mlx::core::qwen4_ops {
namespace {

using namespace mlx_node::qwen4_cuda;

static const char qwen4_gdn_batch_source[] =
#include "cuda/qwen4_gdn_batch.cu.inc"
    ;

inline bool infer_gdn_heads(int W, int Hv, int& Hk) {
  if (Hv < 1 || (W & 127) != 0) {
    return false;
  }
  const int rem_vecs = (W / 128) - Hv;
  if (rem_vecs <= 0 || (rem_vecs & 1) != 0) {
    return false;
  }
  Hk = rem_vecs / 2;
  return (Hv % Hk) == 0;
}

// ============================================================================
// 1. Batched Multi-Lane CUDA GDN Verify / Direct Step
// ============================================================================
class Qwen4GdnVerifyBatchCuda final : public Primitive {
 public:
  Qwen4GdnVerifyBatchCuda(
      Stream stream,
      float eps,
      bool tiled_heads,
      bool deferred,
      int total_rows,
      int num_lanes,
      int hist_len,
      int num_k_heads,
      int num_v_heads)
      : Primitive(stream),
        eps_(eps),
        tiled_heads_(tiled_heads),
        deferred_(deferred),
        total_rows_(total_rows),
        num_lanes_(num_lanes),
        hist_len_(hist_len),
        num_k_heads_(num_k_heads),
        num_v_heads_(num_v_heads) {}

  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error("Qwen4GdnVerifyBatchCuda requires CUDA");
  }

  void eval_gpu(
      const std::vector<array>& inputs,
      std::vector<array>& outputs) override {
    auto& encoder = cu::get_command_encoder(stream());
    // Common inputs [0..10]:
    //   0: qkv [T_tot, 10240] bf16
    //   1: z   [T_tot, 6144] bf16
    //   2: a   [T_tot, 48] f32 or bf16
    //   3: b   [T_tot, 48] f32 or bf16
    //   4: conv_w [10240, kc] f32
    //   5: scale  [48] f32
    //   6: dt     [48] f32
    //   7: norm_w [128] f32 or bf16
    //   8: state_in [L, 48, 128, 128] f32
    //   9: conv_in  [L, hist_len, 10240] bf16
    //  10: row_offsets [L + 1] i32
    // Deferred-only inputs [11..17]:
    //  11: prev_qkv [P_tot, 10240] bf16
    //  12: prev_k   [P_tot, 16, 128] bf16
    //  13: prev_v   [P_tot, 48, 128] bf16
    //  14: prev_g   [P_tot, 48] f32
    //  15: prev_beta [P_tot, 48] f32
    //  16: prev_row_offsets [L + 1] i32
    //  17: prev_keep [L] i32
    array qkv = cu::ensure_row_contiguous_aligned<16>(inputs[0], stream(), encoder);
    array z = cu::ensure_row_contiguous_aligned<16>(inputs[1], stream(), encoder);
    array a = cu::ensure_row_contiguous_aligned<4>(inputs[2], stream(), encoder);
    array b = cu::ensure_row_contiguous_aligned<4>(inputs[3], stream(), encoder);
    array conv_w = cu::ensure_row_contiguous_aligned<4>(inputs[4], stream(), encoder);
    array scale = cu::ensure_row_contiguous_aligned<4>(inputs[5], stream(), encoder);
    array dt = cu::ensure_row_contiguous_aligned<4>(inputs[6], stream(), encoder);
    array norm_w = cu::ensure_row_contiguous_aligned<4>(inputs[7], stream(), encoder);
    array state_in =
        cu::ensure_row_contiguous_aligned<16>(inputs[8], stream(), encoder);
    array conv_in =
        cu::ensure_row_contiguous_aligned<16>(inputs[9], stream(), encoder);
    array row_offsets =
        cu::ensure_row_contiguous_aligned<4>(inputs[10], stream(), encoder);

    std::optional<array> prev_qkv, prev_k, prev_v, prev_g, prev_beta;
    std::optional<array> prev_row_offsets, prev_keep;
    int p_tot = 0;
    CUdeviceptr pqkv_ptr = 0, pk_ptr = 0, pv_ptr = 0, pg_ptr = 0, pb_ptr = 0;
    CUdeviceptr proff_ptr = 0, pkeep_ptr = 0;
    if (deferred_) {
      prev_qkv.emplace(
          cu::ensure_row_contiguous_aligned<16>(inputs[11], stream(), encoder));
      prev_k.emplace(
          cu::ensure_row_contiguous_aligned<16>(inputs[12], stream(), encoder));
      prev_v.emplace(
          cu::ensure_row_contiguous_aligned<16>(inputs[13], stream(), encoder));
      prev_g.emplace(
          cu::ensure_row_contiguous_aligned<4>(inputs[14], stream(), encoder));
      prev_beta.emplace(
          cu::ensure_row_contiguous_aligned<4>(inputs[15], stream(), encoder));
      prev_row_offsets.emplace(
          cu::ensure_row_contiguous_aligned<4>(inputs[16], stream(), encoder));
      prev_keep.emplace(
          cu::ensure_row_contiguous_aligned<4>(inputs[17], stream(), encoder));
      p_tot = prev_qkv->shape(0);
      pqkv_ptr = reinterpret_cast<CUdeviceptr>(gpu_ptr<void>(*prev_qkv));
      pk_ptr = reinterpret_cast<CUdeviceptr>(gpu_ptr<void>(*prev_k));
      pv_ptr = reinterpret_cast<CUdeviceptr>(gpu_ptr<void>(*prev_v));
      pg_ptr = reinterpret_cast<CUdeviceptr>(gpu_ptr<void>(*prev_g));
      pb_ptr = reinterpret_cast<CUdeviceptr>(gpu_ptr<void>(*prev_beta));
      proff_ptr =
          reinterpret_cast<CUdeviceptr>(gpu_ptr<void>(*prev_row_offsets));
      pkeep_ptr = reinterpret_cast<CUdeviceptr>(gpu_ptr<void>(*prev_keep));
    }

    for (auto& out_arr : outputs) {
      out_arr.set_data(cu::malloc_async(out_arr.nbytes(), encoder));
    }

    array q_tmp = alloc_temp({total_rows_, num_k_heads_, 128}, bfloat16, encoder);
    std::optional<array> k_tmp, v_tmp, g_tmp, beta_tmp;
    if (!deferred_) {
      k_tmp.emplace(alloc_temp({total_rows_, num_k_heads_, 128}, bfloat16, encoder));
      v_tmp.emplace(alloc_temp({total_rows_, num_v_heads_, 128}, bfloat16, encoder));
      g_tmp.emplace(alloc_temp({total_rows_, num_v_heads_}, float32, encoder));
      beta_tmp.emplace(alloc_temp({total_rows_, num_v_heads_}, float32, encoder));
    }
    const array& k_buf = deferred_ ? outputs[3] : *k_tmp;
    const array& v_buf = deferred_ ? outputs[4] : *v_tmp;
    const array& g_buf = deferred_ ? outputs[5] : *g_tmp;
    const array& beta_buf = deferred_ ? outputs[6] : *beta_tmp;

    // Launch 1: Batched multi-lane Conv1d + SiLU + L2 + g/beta prepare
    const bool a_bf16 = (a.dtype() == bfloat16);
    const bool b_bf16 = (b.dtype() == bfloat16);
    static constexpr const char* kPrepEntries[2][2][2] = {
        {{"qwen4_gdn_batch_prepare_cuda<false, false, false>",
          "qwen4_gdn_batch_prepare_cuda<false, false, true>"},
         {"qwen4_gdn_batch_prepare_cuda<false, true, false>",
          "qwen4_gdn_batch_prepare_cuda<false, true, true>"}},
        {{"qwen4_gdn_batch_prepare_cuda<true, false, false>",
          "qwen4_gdn_batch_prepare_cuda<true, false, true>"},
         {"qwen4_gdn_batch_prepare_cuda<true, true, false>",
          "qwen4_gdn_batch_prepare_cuda<true, true, true>"}},
    };
    auto k_prep = cu::jit_kernel(
        encoder.device(), qwen4_gdn_batch_source,
        kPrepEntries[a_bf16 ? 1 : 0][b_bf16 ? 1 : 0][deferred_ ? 1 : 0]);

    encoder.set_input_array(qkv);
    encoder.set_input_array(a);
    encoder.set_input_array(b);
    encoder.set_input_array(conv_w);
    encoder.set_input_array(conv_in);
    encoder.set_input_array(scale);
    encoder.set_input_array(dt);
    encoder.set_input_array(row_offsets);
    if (deferred_) {
      encoder.set_input_array(*prev_qkv);
      encoder.set_input_array(*prev_row_offsets);
      encoder.set_input_array(*prev_keep);
    }
    encoder.set_output_array(q_tmp);
    encoder.set_output_array(k_buf);
    encoder.set_output_array(v_buf);
    encoder.set_output_array(g_buf);
    encoder.set_output_array(beta_buf);
    encoder.set_output_array(outputs[2]);

    const int kc = hist_len_ + 1;
    cu::KernelArgs pargs;
    pargs.append(qkv);
    pargs.append(a);
    pargs.append(b);
    pargs.append(conv_w);
    pargs.append(conv_in);
    pargs.append(scale);
    pargs.append(dt);
    pargs.append<CUdeviceptr>(pqkv_ptr);
    pargs.append(row_offsets);
    pargs.append<CUdeviceptr>(proff_ptr);
    pargs.append<CUdeviceptr>(pkeep_ptr);
    pargs.append(q_tmp);
    pargs.append(k_buf);
    pargs.append(v_buf);
    pargs.append(g_buf);
    pargs.append(beta_buf);
    pargs.append(outputs[2]);
    pargs.append<int32_t>(total_rows_);
    pargs.append<int32_t>(p_tot);
    pargs.append<int32_t>(kc);
    pargs.append<int32_t>(num_k_heads_);
    pargs.append<int32_t>(num_v_heads_);
    pargs.append<int32_t>(-1);  // conv_map_packed: identity lane indexing
    pargs.append<int32_t>(0);   // shared_prev_offs: packed monotonic offsets
    const uint32_t grid_prep_x =
        static_cast<uint32_t>((2 * num_k_heads_ + num_v_heads_ + 3) / 4);
    encoder.add_kernel_node_raw(
        k_prep, dim3(grid_prep_x, num_lanes_, 1), dim3(32, 4, 1), {}, 0,
        pargs.args());

    // Launch 2: Batched multi-lane GDN recurrence + RMSNorm + sigmoid gate
    const char* step_entry = deferred_
        ? "qwen4_gdn_batch_step_cuda<true>"
        : "qwen4_gdn_batch_step_cuda<false>";
    auto k_step = cu::jit_kernel(
        encoder.device(), qwen4_gdn_batch_source, step_entry);

    encoder.set_input_array(q_tmp);
    encoder.set_input_array(k_buf);
    encoder.set_input_array(v_buf);
    encoder.set_input_array(g_buf);
    encoder.set_input_array(beta_buf);
    if (deferred_) {
      encoder.set_input_array(*prev_k);
      encoder.set_input_array(*prev_v);
      encoder.set_input_array(*prev_g);
      encoder.set_input_array(*prev_beta);
      encoder.set_input_array(*prev_row_offsets);
      encoder.set_input_array(*prev_keep);
    }
    encoder.set_input_array(state_in);
    encoder.set_input_array(z);
    encoder.set_input_array(norm_w);
    encoder.set_input_array(row_offsets);
    encoder.set_output_array(outputs[0]);
    encoder.set_output_array(outputs[1]);

    const int w_is_f32 = (norm_w.dtype() == float32) ? 1 : 0;
    cu::KernelArgs sargs;
    sargs.append(q_tmp);
    sargs.append(k_buf);
    sargs.append(v_buf);
    sargs.append(g_buf);
    sargs.append(beta_buf);
    sargs.append<CUdeviceptr>(pk_ptr);
    sargs.append<CUdeviceptr>(pv_ptr);
    sargs.append<CUdeviceptr>(pg_ptr);
    sargs.append<CUdeviceptr>(pb_ptr);
    sargs.append(state_in);
    sargs.append(z);
    sargs.append(norm_w);
    sargs.append(row_offsets);
    sargs.append<CUdeviceptr>(proff_ptr);
    sargs.append<CUdeviceptr>(pkeep_ptr);
    sargs.append(outputs[0]);
    sargs.append(outputs[1]);
    sargs.append<int32_t>(total_rows_);
    sargs.append<int32_t>(p_tot);
    sargs.append<float>(eps_);
    sargs.append<int32_t>(tiled_heads_ ? 1 : 0);
    sargs.append<int32_t>(w_is_f32);
    sargs.append<int32_t>(num_k_heads_);
    sargs.append<int32_t>(num_v_heads_);
    sargs.append<int32_t>(0);  // shared_prev_offs: packed monotonic offsets
    encoder.add_kernel_node_raw(
        k_step, dim3(static_cast<uint32_t>(num_v_heads_), num_lanes_, 1),
        dim3(512, 1, 1), {}, 0, sargs.args());
  }

  DEFINE_NAME(Qwen4GdnVerifyBatchCuda)

  std::vector<Shape> output_shapes(const std::vector<array>&) override {
    const int z_dim = num_v_heads_ * 128;
    const int w_dim = (2 * num_k_heads_ + num_v_heads_) * 128;
    if (deferred_) {
      return {
          Shape{1, total_rows_, z_dim},
          Shape{num_lanes_, num_v_heads_, 128, 128},
          Shape{num_lanes_, hist_len_, w_dim},
          Shape{total_rows_, num_k_heads_, 128},
          Shape{total_rows_, num_v_heads_, 128},
          Shape{total_rows_, num_v_heads_},
          Shape{total_rows_, num_v_heads_},
      };
    }
    return {
        Shape{1, total_rows_, z_dim},
        Shape{num_lanes_, num_v_heads_, 128, 128},
        Shape{num_lanes_, hist_len_, w_dim},
    };
  }

  bool is_equivalent(const Primitive& other) const override {
    const auto* rhs = dynamic_cast<const Qwen4GdnVerifyBatchCuda*>(&other);
    return rhs && eps_ == rhs->eps_ && tiled_heads_ == rhs->tiled_heads_ &&
        deferred_ == rhs->deferred_ && total_rows_ == rhs->total_rows_ &&
        num_lanes_ == rhs->num_lanes_ && hist_len_ == rhs->hist_len_ &&
        num_k_heads_ == rhs->num_k_heads_ && num_v_heads_ == rhs->num_v_heads_;
  }

  std::vector<array> vjp(
      const std::vector<array>&,
      const std::vector<array>&,
      const std::vector<int>&,
      const std::vector<array>&) override {
    throw std::runtime_error("Qwen4GdnVerifyBatchCuda is inference-only");
  }

 private:
  float eps_;
  bool tiled_heads_;
  bool deferred_;
  int total_rows_;
  int num_lanes_;
  int hist_len_;
  int num_k_heads_;
  int num_v_heads_;
};

static constexpr uint32_t kGdnLanesFlagConvIdxMap = 1u << 4;
static constexpr uint32_t kGdnLanesFlagSharedPrevOffs = 1u << 5;
static constexpr uint32_t kGdnLanesInplaceStateShift = 8u;
static constexpr uint32_t kGdnLanesInplaceStateMask = 0x0F00u;

struct LaneStatePtrs {
  CUdeviceptr in[4];
  CUdeviceptr out[4];
};
static_assert(sizeof(LaneStatePtrs) == 64 && alignof(LaneStatePtrs) == 8);

// ============================================================================
// 1B. Zero-Copy Per-Lane Multi-Pointer CUDA GDN Verify / Direct Step
// ============================================================================
class Qwen4GdnVerifyBatchLanesCuda final : public Primitive {
 public:
  Qwen4GdnVerifyBatchLanesCuda(
      Stream stream,
      float eps,
      bool tiled_heads,
      bool deferred,
      uint32_t active_prev_mask,
      uint32_t inplace_state_mask,
      int total_rows,
      int num_lanes,
      int hist_len,
      int num_k_heads,
      int num_v_heads)
      : Primitive(stream),
        eps_(eps),
        tiled_heads_(tiled_heads),
        deferred_(deferred),
        active_prev_mask_(active_prev_mask),
        inplace_state_mask_(inplace_state_mask),
        total_rows_(total_rows),
        num_lanes_(num_lanes),
        hist_len_(hist_len),
        num_k_heads_(num_k_heads),
        num_v_heads_(num_v_heads) {}

  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error("Qwen4GdnVerifyBatchLanesCuda requires CUDA");
  }

  void eval_gpu(
      const std::vector<array>& inputs,
      std::vector<array>& outputs) override {
    auto& encoder = cu::get_command_encoder(stream());
    // Common prefix inputs [0..9]:
    //   0: qkv [T_tot, 10240] bf16
    //   1: z   [T_tot, 6144] bf16
    //   2: a   [T_tot, 48] f32 or bf16
    //   3: b   [T_tot, 48] f32 or bf16
    //   4: conv_w [10240, kc] f32
    //   5: scale  [48] f32
    //   6: dt     [48] f32
    //   7: norm_w [128] f32 or bf16
    //   8: conv_in [L, hist_len, 10240] bf16
    //   9: row_offsets [L + 1] i32
    // Deferred-only inputs [10..16]:
    //  10: prev_qkv [P_tot, 10240] bf16
    //  11: prev_k   [P_tot, 16, 128] bf16
    //  12: prev_v   [P_tot, 48, 128] bf16
    //  13: prev_g   [P_tot, 48] f32
    //  14: prev_beta [P_tot, 48] f32
    //  15: prev_row_offsets [L + 1] i32
    //  16: prev_keep [L] i32
    // Per-lane state inputs [state_in_base .. state_in_base + L - 1]:
    //  state_in[l]: [1, 48, 128, 128] f32
    array qkv = cu::ensure_row_contiguous_aligned<16>(inputs[0], stream(), encoder);
    array z = cu::ensure_row_contiguous_aligned<16>(inputs[1], stream(), encoder);
    array a = cu::ensure_row_contiguous_aligned<4>(inputs[2], stream(), encoder);
    array b = cu::ensure_row_contiguous_aligned<4>(inputs[3], stream(), encoder);
    array conv_w = cu::ensure_row_contiguous_aligned<4>(inputs[4], stream(), encoder);
    array scale = cu::ensure_row_contiguous_aligned<4>(inputs[5], stream(), encoder);
    array dt = cu::ensure_row_contiguous_aligned<4>(inputs[6], stream(), encoder);
    array norm_w = cu::ensure_row_contiguous_aligned<4>(inputs[7], stream(), encoder);
    array conv_in =
        cu::ensure_row_contiguous_aligned<16>(inputs[8], stream(), encoder);
    array row_offsets =
        cu::ensure_row_contiguous_aligned<4>(inputs[9], stream(), encoder);

    std::optional<array> prev_qkv, prev_k, prev_v, prev_g, prev_beta;
    std::optional<array> prev_row_offsets, prev_keep;
    int p_tot = 0;
    CUdeviceptr pqkv_ptr = 0, pk_ptr = 0, pv_ptr = 0, pg_ptr = 0, pb_ptr = 0;
    CUdeviceptr proff_ptr = 0, pkeep_ptr = 0;
    if (deferred_) {
      prev_qkv.emplace(
          cu::ensure_row_contiguous_aligned<16>(inputs[10], stream(), encoder));
      prev_k.emplace(
          cu::ensure_row_contiguous_aligned<16>(inputs[11], stream(), encoder));
      prev_v.emplace(
          cu::ensure_row_contiguous_aligned<16>(inputs[12], stream(), encoder));
      prev_g.emplace(
          cu::ensure_row_contiguous_aligned<4>(inputs[13], stream(), encoder));
      prev_beta.emplace(
          cu::ensure_row_contiguous_aligned<4>(inputs[14], stream(), encoder));
      prev_row_offsets.emplace(
          cu::ensure_row_contiguous_aligned<4>(inputs[15], stream(), encoder));
      prev_keep.emplace(
          cu::ensure_row_contiguous_aligned<4>(inputs[16], stream(), encoder));
      p_tot = prev_qkv->shape(0);
      pqkv_ptr = reinterpret_cast<CUdeviceptr>(gpu_ptr<void>(*prev_qkv));
      pk_ptr = reinterpret_cast<CUdeviceptr>(gpu_ptr<void>(*prev_k));
      pv_ptr = reinterpret_cast<CUdeviceptr>(gpu_ptr<void>(*prev_v));
      pg_ptr = reinterpret_cast<CUdeviceptr>(gpu_ptr<void>(*prev_g));
      pb_ptr = reinterpret_cast<CUdeviceptr>(gpu_ptr<void>(*prev_beta));
      proff_ptr =
          reinterpret_cast<CUdeviceptr>(gpu_ptr<void>(*prev_row_offsets));
      pkeep_ptr = reinterpret_cast<CUdeviceptr>(gpu_ptr<void>(*prev_keep));
    }

    const int state_in_base = deferred_ ? 17 : 10;
    const int state_out_base = deferred_ ? 6 : 2;
    for (int i = 0; i < state_out_base; ++i) {
      outputs[i].set_data(cu::malloc_async(outputs[i].nbytes(), encoder));
    }

    bool distinct_buf[4] = {true, true, true, true};
    if (!deferred_ || inplace_state_mask_ != 0u) {
      const size_t total_inputs = inputs.size();
      for (int l = 0; l < num_lanes_; ++l) {
        const size_t self_idx = static_cast<size_t>(state_in_base + l);
        const void* bp = inputs[self_idx].data_shared_ptr()
            ? inputs[self_idx].buffer().ptr()
            : nullptr;
        if (bp == nullptr) {
          distinct_buf[l] = false;
          continue;
        }
        for (size_t j = 0; j < total_inputs; ++j) {
          if (j == self_idx) continue;
          const void* other_bp = inputs[j].data_shared_ptr()
              ? inputs[j].buffer().ptr()
              : nullptr;
          if (other_bp == bp) {
            distinct_buf[l] = false;
            break;
          }
        }
      }
    }

    auto can_donate_lane =
        [&](int l, const array& raw, const array& dst, bool allow_mlx_fallback) {
          const auto* cbuf =
              raw.data_shared_ptr() != nullptr
                  ? static_cast<const cu::CudaBuffer*>(raw.buffer().ptr())
                  : nullptr;
          // Require device-resident memory on the encoder's GPU so a host-pinned
          // buffer (`device == -1` without concurrent managed access) promotes to
          // VRAM via `cu::malloc_async` instead of sticking in host memory. On
          // devices with `concurrent_managed_access()`, `cu::malloc_async` shares
          // its pool with managed (`device == -1`) buffers, which are GPU-resident
          // and eligible for in-place donation.
          const bool device_resident =
              cbuf != nullptr &&
              (cbuf->device == encoder.device().cuda_device() ||
               (cbuf->device == -1 &&
                encoder.device().concurrent_managed_access()));
          const bool dense_aligned =
              raw.flags().row_contiguous &&
              raw.dtype() == float32 &&
              raw.shape() == dst.shape() &&
              raw.offset() == 0 &&
              device_resident &&
              !raw.is_tracer() &&
              (reinterpret_cast<uintptr_t>(gpu_ptr<void>(raw)) & 15) == 0;
          // Multi-output `array::make_arrays` copies `inputs` into every sibling
          // output, so `mlx::core::is_donatable(raw, dst)` is always false here.
          // Instead, `run_gdn_verify_batch_lanes_cuda` verified `is_donatable()`
          // (unique `array_desc_` + unique owned `Data`, no lazy consumers or
          // views, offset == 0) before `make_arrays`, the Rust owned wrapper
          // consumed and dropped owned `state_ins` before returning lazy outputs,
          // and here we re-verify native buffer ownership & size on `raw` before
          // donating.
          const bool native_unique_buf =
              raw.data_shared_ptr() != nullptr &&
              raw.data_shared_ptr().use_count() == 1 &&
              raw.data_shared_ptr()->is_owned() &&
              raw.buffer_size() <= dst.nbytes() + 16384;
          const bool allow_inplace =
              (l < 32) && ((inplace_state_mask_ & (1u << l)) != 0u) &&
              native_unique_buf;
          return dense_aligned && distinct_buf[l] &&
              (allow_inplace ||
               (allow_mlx_fallback && mlx::core::is_donatable(raw, dst)));
        };

    LaneStatePtrs state_ptrs{};
    std::vector<array> lane_state_ins;
    lane_state_ins.reserve(num_lanes_);
    for (int l = 0; l < num_lanes_; ++l) {
      const array& raw = inputs[state_in_base + l];
      array& dst = outputs[state_out_base + l];
      if (!deferred_) {
        if (can_donate_lane(l, raw, dst, /*allow_mlx_fallback=*/true)) {
          // 100% in-place mutation: zero allocation, zero copy, zero graph split.
          dst.copy_shared_buffer(raw);
          lane_state_ins.push_back(raw);
          const CUdeviceptr p =
              reinterpret_cast<CUdeviceptr>(gpu_ptr<void>(raw));
          state_ptrs.in[l] = p;
          state_ptrs.out[l] = p;
        } else {
          array s_in =
              cu::ensure_row_contiguous_aligned<16>(raw, stream(), encoder);
          dst.set_data(cu::malloc_async(dst.nbytes(), encoder));
          state_ptrs.in[l] = reinterpret_cast<CUdeviceptr>(gpu_ptr<void>(s_in));
          state_ptrs.out[l] = reinterpret_cast<CUdeviceptr>(gpu_ptr<void>(dst));
          lane_state_ins.push_back(std::move(s_in));
        }
      } else {
        const bool skip_write =
            (l < 32) && ((active_prev_mask_ & (1u << l)) == 0u);
        if (skip_write) {
          // prev_keep[l] == 0: zero-copy read-only alias; kernel skips write.
          array s_in =
              cu::ensure_row_contiguous_aligned<16>(raw, stream(), encoder);
          dst.copy_shared_buffer(s_in);
          state_ptrs.in[l] = reinterpret_cast<CUdeviceptr>(gpu_ptr<void>(s_in));
          state_ptrs.out[l] = 0;
          lane_state_ins.push_back(std::move(s_in));
        } else if (can_donate_lane(l, raw, dst, /*allow_mlx_fallback=*/false)) {
          // 100% in-place deferred fold for owned donated state_in[l]: folds
          // already-committed `0..prev_keep[l]` into `state_in[l]` in-place
          // (zero allocation, zero copy, zero sm_121 graph split).
          dst.copy_shared_buffer(raw);
          lane_state_ins.push_back(raw);
          const CUdeviceptr p =
              reinterpret_cast<CUdeviceptr>(gpu_ptr<void>(raw));
          state_ptrs.in[l] = p;
          state_ptrs.out[l] = p;
        } else {
          // Borrowed entrypoint (`inplace_state_mask_ == 0`) or shared/unowned
          // lane: allocate a fresh buffer so `state_in[l]` is preserved.
          array s_in =
              cu::ensure_row_contiguous_aligned<16>(raw, stream(), encoder);
          dst.set_data(cu::malloc_async(dst.nbytes(), encoder));
          state_ptrs.in[l] = reinterpret_cast<CUdeviceptr>(gpu_ptr<void>(s_in));
          state_ptrs.out[l] = reinterpret_cast<CUdeviceptr>(gpu_ptr<void>(dst));
          lane_state_ins.push_back(std::move(s_in));
        }
      }
    }

    array q_tmp = alloc_temp({total_rows_, num_k_heads_, 128}, bfloat16, encoder);
    std::optional<array> k_tmp, v_tmp, g_tmp, beta_tmp;
    if (!deferred_) {
      k_tmp.emplace(alloc_temp({total_rows_, num_k_heads_, 128}, bfloat16, encoder));
      v_tmp.emplace(alloc_temp({total_rows_, num_v_heads_, 128}, bfloat16, encoder));
      g_tmp.emplace(alloc_temp({total_rows_, num_v_heads_}, float32, encoder));
      beta_tmp.emplace(alloc_temp({total_rows_, num_v_heads_}, float32, encoder));
    }
    const array& conv_out = outputs[1];
    const array& k_buf = deferred_ ? outputs[2] : *k_tmp;
    const array& v_buf = deferred_ ? outputs[3] : *v_tmp;
    const array& g_buf = deferred_ ? outputs[4] : *g_tmp;
    const array& beta_buf = deferred_ ? outputs[5] : *beta_tmp;

    // Launch 1: Batched multi-lane Conv1d + SiLU + L2 + g/beta prepare
    const bool a_bf16 = (a.dtype() == bfloat16);
    const bool b_bf16 = (b.dtype() == bfloat16);
    static constexpr const char* kPrepEntries[2][2][2] = {
        {{"qwen4_gdn_batch_prepare_cuda<false, false, false>",
          "qwen4_gdn_batch_prepare_cuda<false, false, true>"},
         {"qwen4_gdn_batch_prepare_cuda<false, true, false>",
          "qwen4_gdn_batch_prepare_cuda<false, true, true>"}},
        {{"qwen4_gdn_batch_prepare_cuda<true, false, false>",
          "qwen4_gdn_batch_prepare_cuda<true, false, true>"},
         {"qwen4_gdn_batch_prepare_cuda<true, true, false>",
          "qwen4_gdn_batch_prepare_cuda<true, true, true>"}},
    };
    auto k_prep = cu::jit_kernel(
        encoder.device(), qwen4_gdn_batch_source,
        kPrepEntries[a_bf16 ? 1 : 0][b_bf16 ? 1 : 0][deferred_ ? 1 : 0]);

    encoder.set_input_array(qkv);
    encoder.set_input_array(a);
    encoder.set_input_array(b);
    encoder.set_input_array(conv_w);
    encoder.set_input_array(conv_in);
    encoder.set_input_array(scale);
    encoder.set_input_array(dt);
    encoder.set_input_array(row_offsets);
    if (deferred_) {
      encoder.set_input_array(*prev_qkv);
      encoder.set_input_array(*prev_row_offsets);
      encoder.set_input_array(*prev_keep);
    }
    encoder.set_output_array(q_tmp);
    encoder.set_output_array(k_buf);
    encoder.set_output_array(v_buf);
    encoder.set_output_array(g_buf);
    encoder.set_output_array(beta_buf);
    encoder.set_output_array(conv_out);

    const int kc = hist_len_ + 1;
    const bool has_conv_map =
        deferred_ && ((active_prev_mask_ & kGdnLanesFlagConvIdxMap) != 0u);
    const int32_t conv_map_packed =
        has_conv_map ? static_cast<int32_t>((active_prev_mask_ >> 16) & 0xFFFFu)
                     : -1;
    const int32_t shared_prev_offs =
        (deferred_ && ((active_prev_mask_ & kGdnLanesFlagSharedPrevOffs) != 0u))
            ? 1
            : 0;
    cu::KernelArgs pargs;
    pargs.append(qkv);
    pargs.append(a);
    pargs.append(b);
    pargs.append(conv_w);
    pargs.append(conv_in);
    pargs.append(scale);
    pargs.append(dt);
    pargs.append<CUdeviceptr>(pqkv_ptr);
    pargs.append(row_offsets);
    pargs.append<CUdeviceptr>(proff_ptr);
    pargs.append<CUdeviceptr>(pkeep_ptr);
    pargs.append(q_tmp);
    pargs.append(k_buf);
    pargs.append(v_buf);
    pargs.append(g_buf);
    pargs.append(beta_buf);
    pargs.append(conv_out);
    pargs.append<int32_t>(total_rows_);
    pargs.append<int32_t>(p_tot);
    pargs.append<int32_t>(kc);
    pargs.append<int32_t>(num_k_heads_);
    pargs.append<int32_t>(num_v_heads_);
    pargs.append<int32_t>(conv_map_packed);
    pargs.append<int32_t>(shared_prev_offs);
    const uint32_t grid_prep_x =
        static_cast<uint32_t>((2 * num_k_heads_ + num_v_heads_ + 3) / 4);
    encoder.add_kernel_node_raw(
        k_prep, dim3(grid_prep_x, num_lanes_, 1), dim3(32, 4, 1), {}, 0,
        pargs.args());

    // Launch 2: Zero-copy per-lane multi-pointer GDN recurrence + epilogue
    const char* step_entry = deferred_
        ? "qwen4_gdn_batch_step_lanes_cuda<true>"
        : "qwen4_gdn_batch_step_lanes_cuda<false>";
    auto k_step = cu::jit_kernel(
        encoder.device(), qwen4_gdn_batch_source, step_entry);

    encoder.set_input_array(q_tmp);
    encoder.set_input_array(k_buf);
    encoder.set_input_array(v_buf);
    encoder.set_input_array(g_buf);
    encoder.set_input_array(beta_buf);
    if (deferred_) {
      encoder.set_input_array(*prev_k);
      encoder.set_input_array(*prev_v);
      encoder.set_input_array(*prev_g);
      encoder.set_input_array(*prev_beta);
      encoder.set_input_array(*prev_row_offsets);
      encoder.set_input_array(*prev_keep);
    }
    for (int l = 0; l < num_lanes_; ++l) {
      encoder.set_input_array(lane_state_ins[l]);
    }
    encoder.set_input_array(z);
    encoder.set_input_array(norm_w);
    encoder.set_input_array(row_offsets);
    encoder.set_output_array(outputs[0]);
    for (int l = 0; l < num_lanes_; ++l) {
      encoder.set_output_array(outputs[state_out_base + l]);
    }

    const int w_is_f32 = (norm_w.dtype() == float32) ? 1 : 0;
    cu::KernelArgs sargs;
    sargs.append(q_tmp);
    sargs.append(k_buf);
    sargs.append(v_buf);
    sargs.append(g_buf);
    sargs.append(beta_buf);
    sargs.append<CUdeviceptr>(pk_ptr);
    sargs.append<CUdeviceptr>(pv_ptr);
    sargs.append<CUdeviceptr>(pg_ptr);
    sargs.append<CUdeviceptr>(pb_ptr);
    sargs.append_ptr(&state_ptrs);
    sargs.append(z);
    sargs.append(norm_w);
    sargs.append(row_offsets);
    sargs.append<CUdeviceptr>(proff_ptr);
    sargs.append<CUdeviceptr>(pkeep_ptr);
    sargs.append(outputs[0]);
    sargs.append<int32_t>(total_rows_);
    sargs.append<int32_t>(p_tot);
    sargs.append<float>(eps_);
    sargs.append<int32_t>(tiled_heads_ ? 1 : 0);
    sargs.append<int32_t>(w_is_f32);
    sargs.append<int32_t>(num_k_heads_);
    sargs.append<int32_t>(num_v_heads_);
    sargs.append<int32_t>(shared_prev_offs);
    encoder.add_kernel_node_raw(
        k_step, dim3(static_cast<uint32_t>(num_v_heads_), num_lanes_, 1),
        dim3(512, 1, 1), {}, 0, sargs.args());
  }

  DEFINE_NAME(Qwen4GdnVerifyBatchLanesCuda)

  std::vector<Shape> output_shapes(const std::vector<array>&) override {
    const int z_dim = num_v_heads_ * 128;
    const int w_dim = (2 * num_k_heads_ + num_v_heads_) * 128;
    std::vector<Shape> s;
    if (deferred_) {
      s = {
          Shape{1, total_rows_, z_dim},
          Shape{num_lanes_, hist_len_, w_dim},
          Shape{total_rows_, num_k_heads_, 128},
          Shape{total_rows_, num_v_heads_, 128},
          Shape{total_rows_, num_v_heads_},
          Shape{total_rows_, num_v_heads_},
      };
    } else {
      s = {
          Shape{1, total_rows_, z_dim},
          Shape{num_lanes_, hist_len_, w_dim},
      };
    }
    for (int l = 0; l < num_lanes_; ++l) {
      s.push_back(Shape{1, num_v_heads_, 128, 128});
    }
    return s;
  }

  bool is_equivalent(const Primitive& other) const override {
    const auto* rhs =
        dynamic_cast<const Qwen4GdnVerifyBatchLanesCuda*>(&other);
    return rhs && eps_ == rhs->eps_ && tiled_heads_ == rhs->tiled_heads_ &&
        deferred_ == rhs->deferred_ &&
        active_prev_mask_ == rhs->active_prev_mask_ &&
        inplace_state_mask_ == rhs->inplace_state_mask_ &&
        total_rows_ == rhs->total_rows_ && num_lanes_ == rhs->num_lanes_ &&
        hist_len_ == rhs->hist_len_ && num_k_heads_ == rhs->num_k_heads_ &&
        num_v_heads_ == rhs->num_v_heads_;
  }

  std::vector<array> vjp(
      const std::vector<array>&,
      const std::vector<array>&,
      const std::vector<int>&,
      const std::vector<array>&) override {
    throw std::runtime_error("Qwen4GdnVerifyBatchLanesCuda is inference-only");
  }

 private:
  float eps_;
  bool tiled_heads_;
  bool deferred_;
  uint32_t active_prev_mask_;
  uint32_t inplace_state_mask_;
  int total_rows_;
  int num_lanes_;
  int hist_len_;
  int num_k_heads_;
  int num_v_heads_;
};

// ============================================================================
// 2. Batched Multi-Lane CUDA GDN Deferred Replay Settle
// ============================================================================
class Qwen4GdnReplaySettleCuda final : public Primitive {
 public:
  Qwen4GdnReplaySettleCuda(
      Stream stream, bool tiled_heads, int num_k_heads, int num_v_heads)
      : Primitive(stream),
        tiled_heads_(tiled_heads),
        num_k_heads_(num_k_heads),
        num_v_heads_(num_v_heads) {}

  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error("Qwen4GdnReplaySettleCuda requires CUDA");
  }

  void eval_gpu(
      const std::vector<array>& inputs,
      std::vector<array>& outputs) override {
    auto& encoder = cu::get_command_encoder(stream());
    array state_in =
        cu::ensure_row_contiguous_aligned<16>(inputs[0], stream(), encoder);
    array conv_in =
        cu::ensure_row_contiguous_aligned<16>(inputs[1], stream(), encoder);
    array prev_qkv =
        cu::ensure_row_contiguous_aligned<16>(inputs[2], stream(), encoder);
    array prev_k =
        cu::ensure_row_contiguous_aligned<16>(inputs[3], stream(), encoder);
    array prev_v =
        cu::ensure_row_contiguous_aligned<16>(inputs[4], stream(), encoder);
    array prev_g =
        cu::ensure_row_contiguous_aligned<4>(inputs[5], stream(), encoder);
    array prev_beta =
        cu::ensure_row_contiguous_aligned<4>(inputs[6], stream(), encoder);
    array prev_row_offsets =
        cu::ensure_row_contiguous_aligned<4>(inputs[7], stream(), encoder);
    array prev_keep =
        cu::ensure_row_contiguous_aligned<4>(inputs[8], stream(), encoder);

    outputs[0].set_data(cu::malloc_async(outputs[0].nbytes(), encoder));
    outputs[1].set_data(cu::malloc_async(outputs[1].nbytes(), encoder));

    const int num_lanes = state_in.shape(0);
    const int hist_len = conv_in.shape(1);
    const int p_tot = prev_qkv.shape(0);

    // Kernel 3A: State settle (Split-Dv = 4 -> 192 * num_lanes CTAs)
    encoder.set_input_array(state_in);
    encoder.set_input_array(prev_k);
    encoder.set_input_array(prev_v);
    encoder.set_input_array(prev_g);
    encoder.set_input_array(prev_beta);
    encoder.set_input_array(prev_row_offsets);
    encoder.set_input_array(prev_keep);
    encoder.set_output_array(outputs[0]);

    auto k_state = cu::jit_kernel(
        encoder.device(), qwen4_gdn_batch_source,
        "qwen4_gdn_batch_replay_state_cuda");
    cu::KernelArgs sargs;
    sargs.append(state_in);
    sargs.append(prev_k);
    sargs.append(prev_v);
    sargs.append(prev_g);
    sargs.append(prev_beta);
    sargs.append(prev_row_offsets);
    sargs.append(prev_keep);
    sargs.append(outputs[0]);
    sargs.append<int32_t>(p_tot);
    sargs.append<int32_t>(tiled_heads_ ? 1 : 0);
    sargs.append<int32_t>(num_k_heads_);
    sargs.append<int32_t>(num_v_heads_);
    encoder.add_kernel_node_raw(
        k_state, dim3(static_cast<uint32_t>(num_v_heads_ * 4), num_lanes, 1),
        dim3(256, 1, 1), {}, 0, sargs.args());

    // Kernel 3B: Conv history settle
    encoder.set_input_array(conv_in);
    encoder.set_input_array(prev_qkv);
    encoder.set_input_array(prev_row_offsets);
    encoder.set_input_array(prev_keep);
    encoder.set_output_array(outputs[1]);

    auto k_conv = cu::jit_kernel(
        encoder.device(), qwen4_gdn_batch_source,
        "qwen4_gdn_batch_replay_conv_cuda");
    const int num_vecs = 2 * num_k_heads_ + num_v_heads_;
    cu::KernelArgs cargs;
    cargs.append(conv_in);
    cargs.append(prev_qkv);
    cargs.append(prev_row_offsets);
    cargs.append(prev_keep);
    cargs.append(outputs[1]);
    cargs.append<int32_t>(p_tot);
    cargs.append<int32_t>(hist_len);
    cargs.append<int32_t>(num_vecs);
    const uint32_t grid_conv_x = static_cast<uint32_t>((num_vecs + 3) / 4);
    encoder.add_kernel_node_raw(
        k_conv, dim3(grid_conv_x, num_lanes, 1), dim3(32, 4, 1), {}, 0,
        cargs.args());
  }

  DEFINE_NAME(Qwen4GdnReplaySettleCuda)

  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    return {inputs[0].shape(), inputs[1].shape()};
  }

  bool is_equivalent(const Primitive& other) const override {
    const auto* rhs = dynamic_cast<const Qwen4GdnReplaySettleCuda*>(&other);
    return rhs && tiled_heads_ == rhs->tiled_heads_ &&
        num_k_heads_ == rhs->num_k_heads_ && num_v_heads_ == rhs->num_v_heads_;
  }

  std::vector<array> vjp(
      const std::vector<array>&,
      const std::vector<array>&,
      const std::vector<int>&,
      const std::vector<array>&) override {
    throw std::runtime_error("Qwen4GdnReplaySettleCuda is inference-only");
  }

 private:
  bool tiled_heads_;
  int num_k_heads_;
  int num_v_heads_;
};

struct LaneConvPtrs {
  CUdeviceptr in[4];
  CUdeviceptr out[4];
};
static_assert(sizeof(LaneConvPtrs) == 64 && alignof(LaneConvPtrs) == 8);

struct LanePrevQkvPtrs {
  CUdeviceptr qkv[4];
  int32_t len[4];
};
static_assert(sizeof(LanePrevQkvPtrs) == 48 && alignof(LanePrevQkvPtrs) == 8);

struct LanePrevTreePtrs {
  CUdeviceptr k[4];
  CUdeviceptr v[4];
  CUdeviceptr g[4];
  CUdeviceptr beta[4];
  int32_t len[4];
};
static_assert(sizeof(LanePrevTreePtrs) == 144 && alignof(LanePrevTreePtrs) == 8);

// ============================================================================
// 3. Batched Multi-Lane Speculative Tree CUDA GDN (2 launches/layer)
// ============================================================================
class Qwen4GdnTreeBatchLanesCuda final : public Primitive {
 public:
  Qwen4GdnTreeBatchLanesCuda(
      Stream stream,
      float eps,
      bool tiled_heads,
      bool sigmoid_gate,
      uint32_t active_prev_mask,
      uint32_t active_prev_conv_mask,
      uint32_t inplace_state_mask,
      int total_rows,
      int num_lanes,
      int num_k_heads,
      int num_v_heads)
      : Primitive(stream),
        eps_(eps),
        tiled_heads_(tiled_heads),
        sigmoid_gate_(sigmoid_gate),
        active_prev_mask_(active_prev_mask),
        active_prev_conv_mask_(active_prev_conv_mask),
        inplace_state_mask_(inplace_state_mask),
        total_rows_(total_rows),
        num_lanes_(num_lanes),
        num_k_heads_(num_k_heads),
        num_v_heads_(num_v_heads) {}

  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error("Qwen4GdnTreeBatchLanesCuda requires CUDA");
  }

  void eval_gpu(
      const std::vector<array>& inputs,
      std::vector<array>& outputs) override {
    auto& encoder = cu::get_command_encoder(stream());
    // Common inputs [0..12]:
    //   0: qkv [1, T_tot, W] | [T_tot, W] bf16
    //   1: z   [1, T_tot, Hv*128] | [T_tot, Hv*128] bf16
    //   2: a   [1, T_tot, Hv] | [T_tot, Hv] bf16|f32
    //   3: b   [1, T_tot, Hv] | [T_tot, Hv] bf16|f32
    //   4: conv_w [W, 4] | [W, 1, 4] f32
    //   5: scale  [Hv] f32
    //   6: dt     [Hv] f32
    //   7: norm_w [128] f32|bf16
    //   8: row_offsets [L + 1] i32
    //   9: conv_taps   [T_tot, 4] i32
    //  10: parent      [T_tot] i32
    //  11: prev_keep   [L] i32
    //  12: prev_indices [L, 16] i32
    // Per-lane inputs [13 .. 13 + 7*L - 1]:
    //  [13 + 0*L + l]: state_ins[l]  [1, Hv, 128, 128] f32
    //  [13 + 1*L + l]: conv_ins[l]   [3, W] bf16
    //  [13 + 2*L + l]: prev_qkvs[l]  [1, Sq_l, W] | [Sq_l, W] bf16
    //  [13 + 3*L + l]: prev_ks[l]    [1, S_l, Hk, 128] | [S_l, Hk, 128] bf16
    //  [13 + 4*L + l]: prev_vs[l]    [1, S_l, Hv, 128] | [S_l, Hv, 128] bf16
    //  [13 + 5*L + l]: prev_gs[l]    [1, S_l, Hv] | [S_l, Hv] f32
    //  [13 + 6*L + l]: prev_betas[l] [1, S_l, Hv] | [S_l, Hv] f32
    array qkv = cu::ensure_row_contiguous_aligned<16>(inputs[0], stream(), encoder);
    array z = cu::ensure_row_contiguous_aligned<16>(inputs[1], stream(), encoder);
    array a = cu::ensure_row_contiguous_aligned<4>(inputs[2], stream(), encoder);
    array b = cu::ensure_row_contiguous_aligned<4>(inputs[3], stream(), encoder);
    array conv_w = cu::ensure_row_contiguous_aligned<4>(inputs[4], stream(), encoder);
    array scale = cu::ensure_row_contiguous_aligned<4>(inputs[5], stream(), encoder);
    array dt = cu::ensure_row_contiguous_aligned<4>(inputs[6], stream(), encoder);
    array norm_w = cu::ensure_row_contiguous_aligned<4>(inputs[7], stream(), encoder);
    array row_offsets =
        cu::ensure_row_contiguous_aligned<4>(inputs[8], stream(), encoder);
    array conv_taps =
        cu::ensure_row_contiguous_aligned<4>(inputs[9], stream(), encoder);
    array parent =
        cu::ensure_row_contiguous_aligned<4>(inputs[10], stream(), encoder);
    array prev_keep =
        cu::ensure_row_contiguous_aligned<4>(inputs[11], stream(), encoder);
    array prev_indices =
        cu::ensure_row_contiguous_aligned<4>(inputs[12], stream(), encoder);

    const int state_in_base = 13;
    const int conv_in_base = 13 + num_lanes_;
    const int prev_qkv_base = 13 + 2 * num_lanes_;
    const int prev_k_base = 13 + 3 * num_lanes_;
    const int prev_v_base = 13 + 4 * num_lanes_;
    const int prev_g_base = 13 + 5 * num_lanes_;
    const int prev_b_base = 13 + 6 * num_lanes_;

    const int conv_out_base = 5;
    const int state_out_base = 5 + num_lanes_;

    // Allocate out, k_tape, v_tape, g_tape, beta_tape.
    // conv_out[l] is allocated fresh ONLY when `(active_prev_conv_mask_ & (1u << l)) != 0u`
    // (never aliased in-place because all r_l CTAs read conv_in[l] concurrently while
    // local_t == 0 writes conv_out[l]); otherwise zero-copy read-only alias of conv_in[l].
    for (int i = 0; i < conv_out_base; ++i) {
      outputs[i].set_data(cu::malloc_async(outputs[i].nbytes(), encoder));
    }

    LaneConvPtrs conv_ptrs{};
    std::vector<array> lane_conv_ins;
    lane_conv_ins.reserve(num_lanes_);
    for (int l = 0; l < num_lanes_; ++l) {
      array c_in = cu::ensure_row_contiguous_aligned<4>(
          inputs[conv_in_base + l], stream(), encoder);
      conv_ptrs.in[l] = reinterpret_cast<CUdeviceptr>(gpu_ptr<void>(c_in));
      if ((active_prev_conv_mask_ & (1u << l)) != 0u) {
        outputs[conv_out_base + l].set_data(
            cu::malloc_async(outputs[conv_out_base + l].nbytes(), encoder));
        conv_ptrs.out[l] = reinterpret_cast<CUdeviceptr>(
            gpu_ptr<void>(outputs[conv_out_base + l]));
      } else {
        outputs[conv_out_base + l].copy_shared_buffer(c_in);
        conv_ptrs.out[l] = 0;
      }
      lane_conv_ins.push_back(std::move(c_in));
    }

    LanePrevQkvPtrs prev_qkv_ptrs{};
    std::vector<array> lane_prev_qkvs;
    lane_prev_qkvs.reserve(num_lanes_);
    for (int l = 0; l < num_lanes_; ++l) {
      array pqkv = cu::ensure_row_contiguous_aligned<4>(
          inputs[prev_qkv_base + l], stream(), encoder);
      prev_qkv_ptrs.qkv[l] =
          reinterpret_cast<CUdeviceptr>(gpu_ptr<void>(pqkv));
      prev_qkv_ptrs.len[l] =
          (pqkv.ndim() == 3) ? pqkv.shape(1) : pqkv.shape(0);
      lane_prev_qkvs.push_back(std::move(pqkv));
    }

    LanePrevTreePtrs prev_ptrs{};
    std::vector<array> lane_prev_ks, lane_prev_vs, lane_prev_gs, lane_prev_bs;
    lane_prev_ks.reserve(num_lanes_);
    lane_prev_vs.reserve(num_lanes_);
    lane_prev_gs.reserve(num_lanes_);
    lane_prev_bs.reserve(num_lanes_);
    for (int l = 0; l < num_lanes_; ++l) {
      array pk = cu::ensure_row_contiguous_aligned<8>(
          inputs[prev_k_base + l], stream(), encoder);
      array pv = cu::ensure_row_contiguous_aligned<8>(
          inputs[prev_v_base + l], stream(), encoder);
      array pg = cu::ensure_row_contiguous_aligned<4>(
          inputs[prev_g_base + l], stream(), encoder);
      array pb = cu::ensure_row_contiguous_aligned<4>(
          inputs[prev_b_base + l], stream(), encoder);
      prev_ptrs.k[l] = reinterpret_cast<CUdeviceptr>(gpu_ptr<void>(pk));
      prev_ptrs.v[l] = reinterpret_cast<CUdeviceptr>(gpu_ptr<void>(pv));
      prev_ptrs.g[l] = reinterpret_cast<CUdeviceptr>(gpu_ptr<void>(pg));
      prev_ptrs.beta[l] = reinterpret_cast<CUdeviceptr>(gpu_ptr<void>(pb));
      prev_ptrs.len[l] = (pk.ndim() == 4) ? pk.shape(1) : pk.shape(0);
      lane_prev_ks.push_back(std::move(pk));
      lane_prev_vs.push_back(std::move(pv));
      lane_prev_gs.push_back(std::move(pg));
      lane_prev_bs.push_back(std::move(pb));
    }

    // Check buffer disjointness for in-place state_out donation
    bool distinct_buf[4] = {true, true, true, true};
    const size_t total_inputs = inputs.size();
    for (int l = 0; l < num_lanes_; ++l) {
      const size_t self_idx = static_cast<size_t>(state_in_base + l);
      const void* bp = inputs[self_idx].data_shared_ptr()
          ? inputs[self_idx].buffer().ptr()
          : nullptr;
      if (bp == nullptr) {
        distinct_buf[l] = false;
        continue;
      }
      for (size_t j = 0; j < total_inputs; ++j) {
        if (j == self_idx) continue;
        const void* other_bp = inputs[j].data_shared_ptr()
            ? inputs[j].buffer().ptr()
            : nullptr;
        if (other_bp == bp) {
          distinct_buf[l] = false;
          break;
        }
      }
    }

    LaneStatePtrs state_ptrs{};
    std::vector<array> lane_state_ins;
    lane_state_ins.reserve(num_lanes_);
    for (int l = 0; l < num_lanes_; ++l) {
      const array& raw = inputs[state_in_base + l];
      array& dst = outputs[state_out_base + l];
      if ((active_prev_mask_ & (1u << l)) == 0u) {
        // prev_keep[l] == 0: zero-copy read-only alias; kernel skips state write.
        array s_in = cu::ensure_row_contiguous_aligned<16>(raw, stream(), encoder);
        dst.copy_shared_buffer(s_in);
        state_ptrs.in[l] = reinterpret_cast<CUdeviceptr>(gpu_ptr<void>(s_in));
        state_ptrs.out[l] = 0;
        lane_state_ins.push_back(std::move(s_in));
      } else {
        const bool dense_aligned =
            raw.flags().row_contiguous &&
            raw.dtype() == float32 &&
            raw.data_shared_ptr() != nullptr &&
            !raw.is_tracer() &&
            raw.buffer().ptr() != nullptr &&
            (reinterpret_cast<uintptr_t>(gpu_ptr<void>(raw)) & 15) == 0;
        // Multi-output `array::make_arrays` copies `inputs` into every sibling
        // output, so `mlx::core::is_donatable(raw, dst)` is always false here.
        // Instead, the caller passes `inplace_state_mask_` verified via unique
        // `Arc::strong_count == 1` + `mlx_array_is_available` ownership.
        const bool allow_inplace =
            ((inplace_state_mask_ & (1u << l)) != 0u) &&
            dense_aligned &&
            distinct_buf[l];
        if (allow_inplace) {
          // 100% in-place deferred fold: zero allocation, zero graph split.
          dst.copy_shared_buffer(raw);
          const CUdeviceptr p =
              reinterpret_cast<CUdeviceptr>(gpu_ptr<void>(raw));
          state_ptrs.in[l] = p;
          state_ptrs.out[l] = p;
          lane_state_ins.push_back(raw);
        } else {
          array s_in =
              cu::ensure_row_contiguous_aligned<16>(raw, stream(), encoder);
          dst.set_data(cu::malloc_async(dst.nbytes(), encoder));
          state_ptrs.in[l] = reinterpret_cast<CUdeviceptr>(gpu_ptr<void>(s_in));
          state_ptrs.out[l] = reinterpret_cast<CUdeviceptr>(gpu_ptr<void>(dst));
          lane_state_ins.push_back(std::move(s_in));
        }
      }
    }

    array q_tmp = alloc_temp({total_rows_, num_k_heads_, 128}, bfloat16, encoder);
    const array& k_buf = outputs[1];
    const array& v_buf = outputs[2];
    const array& g_buf = outputs[3];
    const array& beta_buf = outputs[4];

    // Launch 1: Batched multi-lane tree Conv1d + SiLU + Q/K L2 norm + g/beta prepare
    const bool a_bf16 = (a.dtype() == bfloat16);
    const bool b_bf16 = (b.dtype() == bfloat16);
    static constexpr const char* kTreePrepEntries[2][2] = {
        {"qwen4_gdn_tree_batch_prepare_cuda<false, false>",
         "qwen4_gdn_tree_batch_prepare_cuda<false, true>"},
        {"qwen4_gdn_tree_batch_prepare_cuda<true, false>",
         "qwen4_gdn_tree_batch_prepare_cuda<true, true>"},
    };
    auto k_prep = cu::jit_kernel(
        encoder.device(), qwen4_gdn_batch_source,
        kTreePrepEntries[a_bf16 ? 1 : 0][b_bf16 ? 1 : 0]);

    encoder.set_input_array(qkv);
    encoder.set_input_array(a);
    encoder.set_input_array(b);
    encoder.set_input_array(conv_w);
    encoder.set_input_array(scale);
    encoder.set_input_array(dt);
    encoder.set_input_array(row_offsets);
    encoder.set_input_array(conv_taps);
    encoder.set_input_array(prev_keep);
    encoder.set_input_array(prev_indices);
    for (int l = 0; l < num_lanes_; ++l) {
      encoder.set_input_array(lane_conv_ins[l]);
      encoder.set_input_array(lane_prev_qkvs[l]);
    }
    encoder.set_output_array(q_tmp);
    encoder.set_output_array(k_buf);
    encoder.set_output_array(v_buf);
    encoder.set_output_array(g_buf);
    encoder.set_output_array(beta_buf);
    for (int l = 0; l < num_lanes_; ++l) {
      if ((active_prev_conv_mask_ & (1u << l)) != 0u) {
        encoder.set_output_array(outputs[conv_out_base + l]);
      }
    }

    cu::KernelArgs pargs;
    pargs.append(qkv);
    pargs.append(a);
    pargs.append(b);
    pargs.append(conv_w);
    pargs.append_ptr(&conv_ptrs);
    pargs.append_ptr(&prev_qkv_ptrs);
    pargs.append(scale);
    pargs.append(dt);
    pargs.append(row_offsets);
    pargs.append(conv_taps);
    pargs.append(prev_keep);
    pargs.append(prev_indices);
    pargs.append(q_tmp);
    pargs.append(k_buf);
    pargs.append(v_buf);
    pargs.append(g_buf);
    pargs.append(beta_buf);
    pargs.append<int32_t>(total_rows_);
    pargs.append<int32_t>(num_lanes_);
    pargs.append<uint32_t>(active_prev_conv_mask_);
    pargs.append<int32_t>(num_k_heads_);
    pargs.append<int32_t>(num_v_heads_);
    const uint32_t grid_prep_x =
        static_cast<uint32_t>((2 * num_k_heads_ + num_v_heads_ + 3) / 4);
    encoder.add_kernel_node_raw(
        k_prep, dim3(grid_prep_x, static_cast<uint32_t>(total_rows_), 1),
        dim3(32, 4, 1), {}, 0, pargs.args());

    // Launch 2: Batched multi-lane tree GDN deferred fold + Splash pullback + epilogue
    const char* step_entry = sigmoid_gate_
        ? "qwen4_gdn_tree_batch_step_lanes_cuda<true>"
        : "qwen4_gdn_tree_batch_step_lanes_cuda<false>";
    auto k_step = cu::jit_kernel(
        encoder.device(), qwen4_gdn_batch_source, step_entry);

    encoder.set_input_array(q_tmp);
    encoder.set_input_array(k_buf);
    encoder.set_input_array(v_buf);
    encoder.set_input_array(g_buf);
    encoder.set_input_array(beta_buf);
    encoder.set_input_array(z);
    encoder.set_input_array(norm_w);
    encoder.set_input_array(row_offsets);
    encoder.set_input_array(parent);
    encoder.set_input_array(prev_keep);
    encoder.set_input_array(prev_indices);
    for (int l = 0; l < num_lanes_; ++l) {
      encoder.set_input_array(lane_state_ins[l]);
      encoder.set_input_array(lane_prev_ks[l]);
      encoder.set_input_array(lane_prev_vs[l]);
      encoder.set_input_array(lane_prev_gs[l]);
      encoder.set_input_array(lane_prev_bs[l]);
    }
    encoder.set_output_array(outputs[0]);
    for (int l = 0; l < num_lanes_; ++l) {
      encoder.set_output_array(outputs[state_out_base + l]);
    }

    const int w_is_f32 = (norm_w.dtype() == float32) ? 1 : 0;
    cu::KernelArgs sargs;
    sargs.append(q_tmp);
    sargs.append(k_buf);
    sargs.append(v_buf);
    sargs.append(g_buf);
    sargs.append(beta_buf);
    sargs.append_ptr(&state_ptrs);
    sargs.append_ptr(&prev_ptrs);
    sargs.append(z);
    sargs.append(norm_w);
    sargs.append(row_offsets);
    sargs.append(parent);
    sargs.append(prev_keep);
    sargs.append(prev_indices);
    sargs.append(outputs[0]);
    sargs.append<int32_t>(total_rows_);
    sargs.append<float>(eps_);
    sargs.append<int32_t>(tiled_heads_ ? 1 : 0);
    sargs.append<int32_t>(w_is_f32);
    sargs.append<int32_t>(num_k_heads_);
    sargs.append<int32_t>(num_v_heads_);
    encoder.add_kernel_node_raw(
        k_step, dim3(static_cast<uint32_t>(num_v_heads_), static_cast<uint32_t>(num_lanes_), 1),
        dim3(512, 1, 1), {}, 0, sargs.args());
  }

  DEFINE_NAME(Qwen4GdnTreeBatchLanesCuda)

  std::vector<Shape> output_shapes(const std::vector<array>&) override {
    const int z_dim = num_v_heads_ * 128;
    const int w_dim = (2 * num_k_heads_ + num_v_heads_) * 128;
    std::vector<Shape> s{
        Shape{1, total_rows_, z_dim},
        Shape{total_rows_, num_k_heads_, 128},
        Shape{total_rows_, num_v_heads_, 128},
        Shape{total_rows_, num_v_heads_},
        Shape{total_rows_, num_v_heads_},
    };
    s.reserve(5 + 2 * num_lanes_);
    for (int l = 0; l < num_lanes_; ++l) {
      s.push_back(Shape{3, w_dim});
    }
    for (int l = 0; l < num_lanes_; ++l) {
      s.push_back(Shape{1, num_v_heads_, 128, 128});
    }
    return s;
  }

  bool is_equivalent(const Primitive& other) const override {
    const auto* rhs = dynamic_cast<const Qwen4GdnTreeBatchLanesCuda*>(&other);
    return rhs && eps_ == rhs->eps_ && tiled_heads_ == rhs->tiled_heads_ &&
        sigmoid_gate_ == rhs->sigmoid_gate_ &&
        active_prev_mask_ == rhs->active_prev_mask_ &&
        active_prev_conv_mask_ == rhs->active_prev_conv_mask_ &&
        inplace_state_mask_ == rhs->inplace_state_mask_ &&
        total_rows_ == rhs->total_rows_ && num_lanes_ == rhs->num_lanes_ &&
        num_k_heads_ == rhs->num_k_heads_ && num_v_heads_ == rhs->num_v_heads_;
  }

  std::vector<array> vjp(
      const std::vector<array>&,
      const std::vector<array>&,
      const std::vector<int>&,
      const std::vector<array>&) override {
    throw std::runtime_error("Qwen4GdnTreeBatchLanesCuda is inference-only");
  }

 private:
  float eps_;
  bool tiled_heads_;
  bool sigmoid_gate_;
  uint32_t active_prev_mask_;
  uint32_t active_prev_conv_mask_;
  uint32_t inplace_state_mask_;
  int total_rows_;
  int num_lanes_;
  int num_k_heads_;
  int num_v_heads_;
};

}  // namespace
}  // namespace mlx::core::qwen4_ops

// ============================================================================
// C ABI Exports
// ============================================================================

namespace {

inline mlx::core::array ensure_shape(
    mlx::core::array arr, const mlx::core::Shape& target) {
  if (arr.shape() == target) {
    return arr;
  }
  return mlx::core::reshape(arr, target);
}

}  // namespace

extern "C" bool mlx_qwen4_gdn_verify_batch_cuda(
    mlx_array* qkv_h,
    mlx_array* z_h,
    mlx_array* a_h,
    mlx_array* b_h,
    mlx_array* conv_w_h,
    mlx_array* scale_h,
    mlx_array* dt_h,
    mlx_array* norm_w_h,
    mlx_array* state_in_h,
    mlx_array* conv_in_h,
    mlx_array* prev_qkv_h,
    mlx_array* prev_k_h,
    mlx_array* prev_v_h,
    mlx_array* prev_g_h,
    mlx_array* prev_beta_h,
    mlx_array* row_offsets_h,
    mlx_array* prev_row_offsets_h,
    mlx_array* prev_keep_h,
    double eps,
    bool tiled_heads,
    mlx_array** outputs) {
  const bool deferred = (prev_qkv_h != nullptr);
  const int n_out = deferred ? 7 : 3;
  if (!outputs) return false;
  for (int i = 0; i < n_out; ++i) outputs[i] = nullptr;
  try {
    using namespace mlx::core;
    using namespace mlx::core::qwen4_ops;
    if (default_device() != Device::gpu || !std::isfinite(eps) || eps <= 0.0) {
      return false;
    }
    if (!qkv_h || !z_h || !a_h || !b_h || !conv_w_h || !scale_h || !dt_h ||
        !norm_w_h || !state_in_h || !conv_in_h || !row_offsets_h) {
      return false;
    }
    if (deferred &&
        (!prev_k_h || !prev_v_h || !prev_g_h || !prev_beta_h ||
         !prev_row_offsets_h || !prev_keep_h)) {
      return false;
    }

    auto qkv_a = *reinterpret_cast<array*>(qkv_h);
    auto z_a = *reinterpret_cast<array*>(z_h);
    auto a_a = *reinterpret_cast<array*>(a_h);
    auto b_a = *reinterpret_cast<array*>(b_h);
    auto conv_a = *reinterpret_cast<array*>(conv_w_h);
    auto scale_a = *reinterpret_cast<array*>(scale_h);
    auto dt_a = *reinterpret_cast<array*>(dt_h);
    auto norm_a = *reinterpret_cast<array*>(norm_w_h);
    auto state_a = *reinterpret_cast<array*>(state_in_h);
    auto cin_a = *reinterpret_cast<array*>(conv_in_h);
    auto roff_a = *reinterpret_cast<array*>(row_offsets_h);

    if (qkv_a.dtype() != bfloat16 || z_a.dtype() != bfloat16 ||
        (a_a.dtype() != float32 && a_a.dtype() != bfloat16) ||
        (b_a.dtype() != float32 && b_a.dtype() != bfloat16) ||
        conv_a.dtype() != float32 || scale_a.dtype() != float32 ||
        dt_a.dtype() != float32 ||
        (norm_a.dtype() != float32 && norm_a.dtype() != bfloat16) ||
        state_a.dtype() != float32 || cin_a.dtype() != bfloat16 ||
        roff_a.dtype() != int32) {
      return false;
    }

    int t_tot = 0;
    int W = 0;
    if (qkv_a.ndim() == 3 && qkv_a.shape(0) == 1) {
      t_tot = qkv_a.shape(1);
      W = qkv_a.shape(2);
    } else if (qkv_a.ndim() == 2) {
      t_tot = qkv_a.shape(0);
      W = qkv_a.shape(1);
    } else {
      return false;
    }
    if (state_a.ndim() != 4 || state_a.shape(0) < 1 ||
        state_a.shape(2) != 128 || state_a.shape(3) != 128) {
      return false;
    }
    const int num_lanes = state_a.shape(0);
    const int Hv = state_a.shape(1);
    int Hk = 0;
    if (!infer_gdn_heads(W, Hv, Hk)) {
      return false;
    }
    const int z_dim = Hv * 128;
    if (t_tot < 1 || t_tot > 32 ||
        z_a.size() != static_cast<size_t>(t_tot) * static_cast<size_t>(z_dim) ||
        a_a.size() != static_cast<size_t>(t_tot) * static_cast<size_t>(Hv) ||
        b_a.size() != static_cast<size_t>(t_tot) * static_cast<size_t>(Hv)) {
      return false;
    }
    if (cin_a.ndim() != 3 || cin_a.shape(0) != num_lanes ||
        cin_a.shape(1) < 1 || cin_a.shape(1) > 7 || cin_a.shape(2) != W) {
      return false;
    }
    const int hist_len = cin_a.shape(1);
    const int kc = hist_len + 1;
    if (conv_a.size() != static_cast<size_t>(W) * static_cast<size_t>(kc) ||
        scale_a.size() != static_cast<size_t>(Hv) ||
        dt_a.size() != static_cast<size_t>(Hv) || norm_a.size() != 128 ||
        roff_a.shape() != Shape{num_lanes + 1}) {
      return false;
    }

    qkv_a = ensure_shape(std::move(qkv_a), {t_tot, W});
    z_a = ensure_shape(std::move(z_a), {t_tot, z_dim});
    a_a = ensure_shape(std::move(a_a), {t_tot, Hv});
    b_a = ensure_shape(std::move(b_a), {t_tot, Hv});
    conv_a = ensure_shape(std::move(conv_a), {W, kc});
    scale_a = ensure_shape(std::move(scale_a), {Hv});
    dt_a = ensure_shape(std::move(dt_a), {Hv});
    norm_a = ensure_shape(std::move(norm_a), {128});

    std::vector<array> inputs{
        std::move(qkv_a),  std::move(z_a),     std::move(a_a),
        std::move(b_a),    std::move(conv_a),  std::move(scale_a),
        std::move(dt_a),   std::move(norm_a),  std::move(state_a),
        std::move(cin_a),  std::move(roff_a),
    };

    if (deferred) {
      auto pqkv_a = *reinterpret_cast<array*>(prev_qkv_h);
      auto pk_a = *reinterpret_cast<array*>(prev_k_h);
      auto pv_a = *reinterpret_cast<array*>(prev_v_h);
      auto pg_a = *reinterpret_cast<array*>(prev_g_h);
      auto pb_a = *reinterpret_cast<array*>(prev_beta_h);
      auto proff_a = *reinterpret_cast<array*>(prev_row_offsets_h);
      auto pkeep_a = *reinterpret_cast<array*>(prev_keep_h);

      if (pqkv_a.dtype() != bfloat16 || pk_a.dtype() != bfloat16 ||
          pv_a.dtype() != bfloat16 || pg_a.dtype() != float32 ||
          pb_a.dtype() != float32 || proff_a.dtype() != int32 ||
          pkeep_a.dtype() != int32 || pqkv_a.ndim() != 2 ||
          pqkv_a.shape(0) < 1 || pqkv_a.shape(1) != W) {
        return false;
      }
      const int p_tot = pqkv_a.shape(0);
      if (pk_a.shape() != Shape{p_tot, Hk, 128} ||
          pv_a.shape() != Shape{p_tot, Hv, 128} ||
          pg_a.shape() != Shape{p_tot, Hv} ||
          pb_a.shape() != Shape{p_tot, Hv} ||
          proff_a.shape() != Shape{num_lanes + 1} ||
          pkeep_a.shape() != Shape{num_lanes}) {
        return false;
      }
      inputs.push_back(std::move(pqkv_a));
      inputs.push_back(std::move(pk_a));
      inputs.push_back(std::move(pv_a));
      inputs.push_back(std::move(pg_a));
      inputs.push_back(std::move(pb_a));
      inputs.push_back(std::move(proff_a));
      inputs.push_back(std::move(pkeep_a));
    }

    auto stream = default_stream(Device::gpu);
    auto prim = std::make_shared<Qwen4GdnVerifyBatchCuda>(
        stream, static_cast<float>(eps), tiled_heads, deferred, t_tot,
        num_lanes, hist_len, Hk, Hv);

    std::vector<Shape> shapes;
    std::vector<Dtype> dtypes;
    if (deferred) {
      shapes = {
          Shape{1, t_tot, z_dim},
          Shape{num_lanes, Hv, 128, 128},
          Shape{num_lanes, hist_len, W},
          Shape{t_tot, Hk, 128},
          Shape{t_tot, Hv, 128},
          Shape{t_tot, Hv},
          Shape{t_tot, Hv},
      };
      dtypes = {bfloat16, float32, bfloat16, bfloat16, bfloat16, float32, float32};
    } else {
      shapes = {
          Shape{1, t_tot, z_dim},
          Shape{num_lanes, Hv, 128, 128},
          Shape{num_lanes, hist_len, W},
      };
      dtypes = {bfloat16, float32, bfloat16};
    }

    auto res = array::make_arrays(
        std::move(shapes), std::move(dtypes), std::move(prim),
        std::move(inputs));
    std::vector<std::unique_ptr<array>> owned;
    owned.reserve(n_out);
    for (int i = 0; i < n_out; ++i) {
      owned.push_back(std::make_unique<array>(std::move(res[i])));
    }
    for (int i = 0; i < n_out; ++i) {
      outputs[i] = reinterpret_cast<mlx_array*>(owned[i].release());
    }
    return true;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "mlx_qwen4_gdn_verify_batch_cuda: %s\n", e.what());
    return false;
  }
}

namespace {

bool run_gdn_verify_batch_lanes_cuda(
    mlx_array* qkv_h,
    mlx_array* z_h,
    mlx_array* a_h,
    mlx_array* b_h,
    mlx_array* conv_w_h,
    mlx_array* scale_h,
    mlx_array* dt_h,
    mlx_array* norm_w_h,
    const mlx_array* const* state_ins_h,
    int32_t num_lanes,
    mlx_array* conv_in_h,
    mlx_array* prev_qkv_h,
    mlx_array* prev_k_h,
    mlx_array* prev_v_h,
    mlx_array* prev_g_h,
    mlx_array* prev_beta_h,
    mlx_array* row_offsets_h,
    mlx_array* prev_row_offsets_h,
    mlx_array* prev_keep_h,
    uint32_t active_prev_mask,
    uint32_t inplace_state_mask,
    double eps,
    bool tiled_heads,
    bool deferred,
    mlx_array** outputs,
    const char* fn_name) {
  if (!outputs || num_lanes < 1 || num_lanes > 4) return false;
  const int n_out = (deferred ? 6 : 2) + num_lanes;
  for (int i = 0; i < n_out; ++i) outputs[i] = nullptr;
  try {
    using namespace mlx::core;
    using namespace mlx::core::qwen4_ops;
    if (default_device() != Device::gpu || !std::isfinite(eps) || eps <= 0.0) {
      return false;
    }
    if (!qkv_h || !z_h || !a_h || !b_h || !conv_w_h || !scale_h || !dt_h ||
        !norm_w_h || !state_ins_h || !conv_in_h || !row_offsets_h) {
      return false;
    }
    if (deferred &&
        (!prev_qkv_h || !prev_k_h || !prev_v_h || !prev_g_h || !prev_beta_h ||
         !prev_row_offsets_h || !prev_keep_h)) {
      return false;
    }

    auto qkv_a = *reinterpret_cast<array*>(qkv_h);
    auto z_a = *reinterpret_cast<array*>(z_h);
    auto a_a = *reinterpret_cast<array*>(a_h);
    auto b_a = *reinterpret_cast<array*>(b_h);
    auto conv_a = *reinterpret_cast<array*>(conv_w_h);
    auto scale_a = *reinterpret_cast<array*>(scale_h);
    auto dt_a = *reinterpret_cast<array*>(dt_h);
    auto norm_a = *reinterpret_cast<array*>(norm_w_h);
    auto cin_a = *reinterpret_cast<array*>(conv_in_h);
    auto roff_a = *reinterpret_cast<array*>(row_offsets_h);

    if (qkv_a.dtype() != bfloat16 || z_a.dtype() != bfloat16 ||
        (a_a.dtype() != float32 && a_a.dtype() != bfloat16) ||
        (b_a.dtype() != float32 && b_a.dtype() != bfloat16) ||
        conv_a.dtype() != float32 || scale_a.dtype() != float32 ||
        dt_a.dtype() != float32 ||
        (norm_a.dtype() != float32 && norm_a.dtype() != bfloat16) ||
        cin_a.dtype() != bfloat16 || roff_a.dtype() != int32) {
      return false;
    }

    int t_tot = 0;
    int W = 0;
    if (qkv_a.ndim() == 3 && qkv_a.shape(0) == 1) {
      t_tot = qkv_a.shape(1);
      W = qkv_a.shape(2);
    } else if (qkv_a.ndim() == 2) {
      t_tot = qkv_a.shape(0);
      W = qkv_a.shape(1);
    } else {
      return false;
    }
    if (!state_ins_h[0]) return false;
    const auto& s0_a = *reinterpret_cast<const array*>(state_ins_h[0]);
    if (s0_a.dtype() != float32 || s0_a.ndim() != 4 || s0_a.shape(0) != 1 ||
        s0_a.shape(2) != 128 || s0_a.shape(3) != 128) {
      return false;
    }
    const int Hv = s0_a.shape(1);
    int Hk = 0;
    if (!infer_gdn_heads(W, Hv, Hk)) {
      return false;
    }
    const int z_dim = Hv * 128;
    if (t_tot < 1 || t_tot > 32 ||
        z_a.size() != static_cast<size_t>(t_tot) * static_cast<size_t>(z_dim) ||
        a_a.size() != static_cast<size_t>(t_tot) * static_cast<size_t>(Hv) ||
        b_a.size() != static_cast<size_t>(t_tot) * static_cast<size_t>(Hv)) {
      return false;
    }
    const bool has_conv_map =
        deferred && ((active_prev_mask & kGdnLanesFlagConvIdxMap) != 0u);
    if (cin_a.ndim() != 3 || cin_a.shape(0) < 1 ||
        (!has_conv_map && cin_a.shape(0) != num_lanes) ||
        cin_a.shape(1) < 1 || cin_a.shape(1) > 7 || cin_a.shape(2) != W) {
      return false;
    }
    if (has_conv_map) {
      for (int l = 0; l < num_lanes; ++l) {
        const int slot =
            static_cast<int>((active_prev_mask >> (16 + 4 * l)) & 0xFu);
        if (slot >= cin_a.shape(0)) {
          return false;
        }
      }
    }
    const int hist_len = cin_a.shape(1);
    const int kc = hist_len + 1;
    if (conv_a.size() != static_cast<size_t>(W) * static_cast<size_t>(kc) ||
        scale_a.size() != static_cast<size_t>(Hv) ||
        dt_a.size() != static_cast<size_t>(Hv) || norm_a.size() != 128 ||
        roff_a.shape() != Shape{num_lanes + 1}) {
      return false;
    }

    // Verify native MLX donatability per lane BEFORE copying any state handle
    // into `lane_states`, `inputs`, or `array::make_arrays` (which bumps
    // `array_desc_.use_count()` across sibling outputs). Inspecting `s_ref`
    // strictly by reference ensures `s_ref.is_donatable()` is true iff no
    // lazy graph consumer, evaluated view/reshape/slice, or extra handle
    // shares the descriptor or underlying storage buffer.
    uint32_t verified_inplace_mask = 0u;
    for (int l = 0; l < num_lanes; ++l) {
      if (!state_ins_h[l]) return false;
      const auto& s_ref = *reinterpret_cast<const array*>(state_ins_h[l]);
      if (s_ref.dtype() != float32 || s_ref.shape() != Shape{1, Hv, 128, 128}) {
        return false;
      }
      const bool lane_wants_inplace =
          l < 32 && ((inplace_state_mask & (1u << l)) != 0u) &&
          (!deferred || ((active_prev_mask & (1u << l)) != 0u));
      if (lane_wants_inplace) {
        bool dup_lane = false;
        for (int k = 0; k < num_lanes; ++k) {
          if (k != l &&
              (state_ins_h[k] == state_ins_h[l] ||
               (state_ins_h[k] != nullptr &&
                reinterpret_cast<const array*>(state_ins_h[k])->id() ==
                    s_ref.id()))) {
            dup_lane = true;
            break;
          }
        }
        if (!dup_lane && s_ref.is_available() &&
            s_ref.data_shared_ptr() != nullptr && s_ref.is_donatable() &&
            s_ref.offset() == 0) {
          verified_inplace_mask |= (1u << l);
        }
      }
    }

    std::vector<array> lane_states;
    lane_states.reserve(num_lanes);
    for (int l = 0; l < num_lanes; ++l) {
      lane_states.push_back(*reinterpret_cast<const array*>(state_ins_h[l]));
    }

    qkv_a = ensure_shape(std::move(qkv_a), {t_tot, W});
    z_a = ensure_shape(std::move(z_a), {t_tot, z_dim});
    a_a = ensure_shape(std::move(a_a), {t_tot, Hv});
    b_a = ensure_shape(std::move(b_a), {t_tot, Hv});
    conv_a = ensure_shape(std::move(conv_a), {W, kc});
    scale_a = ensure_shape(std::move(scale_a), {Hv});
    dt_a = ensure_shape(std::move(dt_a), {Hv});
    norm_a = ensure_shape(std::move(norm_a), {128});

    std::vector<array> inputs{
        std::move(qkv_a),  std::move(z_a),    std::move(a_a),
        std::move(b_a),    std::move(conv_a), std::move(scale_a),
        std::move(dt_a),   std::move(norm_a), std::move(cin_a),
        std::move(roff_a),
    };

    if (deferred) {
      auto pqkv_a = *reinterpret_cast<array*>(prev_qkv_h);
      auto pk_a = *reinterpret_cast<array*>(prev_k_h);
      auto pv_a = *reinterpret_cast<array*>(prev_v_h);
      auto pg_a = *reinterpret_cast<array*>(prev_g_h);
      auto pb_a = *reinterpret_cast<array*>(prev_beta_h);
      auto proff_a = *reinterpret_cast<array*>(prev_row_offsets_h);
      auto pkeep_a = *reinterpret_cast<array*>(prev_keep_h);

      if (pqkv_a.dtype() != bfloat16 || pk_a.dtype() != bfloat16 ||
          pv_a.dtype() != bfloat16 || pg_a.dtype() != float32 ||
          pb_a.dtype() != float32 || proff_a.dtype() != int32 ||
          pkeep_a.dtype() != int32 || pqkv_a.ndim() != 2 ||
          pqkv_a.shape(0) < 1 || pqkv_a.shape(1) != W) {
        return false;
      }
      const int p_tot = pqkv_a.shape(0);
      if (pk_a.shape() != Shape{p_tot, Hk, 128} ||
          pv_a.shape() != Shape{p_tot, Hv, 128} ||
          pg_a.shape() != Shape{p_tot, Hv} ||
          pb_a.shape() != Shape{p_tot, Hv} ||
          proff_a.shape() != Shape{num_lanes + 1} ||
          pkeep_a.shape() != Shape{num_lanes}) {
        return false;
      }
      inputs.push_back(std::move(pqkv_a));
      inputs.push_back(std::move(pk_a));
      inputs.push_back(std::move(pv_a));
      inputs.push_back(std::move(pg_a));
      inputs.push_back(std::move(pb_a));
      inputs.push_back(std::move(proff_a));
      inputs.push_back(std::move(pkeep_a));
    }
    for (int l = 0; l < num_lanes; ++l) {
      inputs.push_back(std::move(lane_states[l]));
    }

    auto stream = default_stream(Device::gpu);
    auto prim = std::make_shared<Qwen4GdnVerifyBatchLanesCuda>(
        stream, static_cast<float>(eps), tiled_heads, deferred,
        deferred ? active_prev_mask : 0u, verified_inplace_mask, t_tot,
        num_lanes, hist_len, Hk, Hv);

    std::vector<Shape> shapes;
    std::vector<Dtype> dtypes;
    if (deferred) {
      shapes = {
          Shape{1, t_tot, z_dim},
          Shape{num_lanes, hist_len, W},
          Shape{t_tot, Hk, 128},
          Shape{t_tot, Hv, 128},
          Shape{t_tot, Hv},
          Shape{t_tot, Hv},
      };
      dtypes = {bfloat16, bfloat16, bfloat16, bfloat16, float32, float32};
    } else {
      shapes = {
          Shape{1, t_tot, z_dim},
          Shape{num_lanes, hist_len, W},
      };
      dtypes = {bfloat16, bfloat16};
    }
    for (int l = 0; l < num_lanes; ++l) {
      shapes.push_back(Shape{1, Hv, 128, 128});
      dtypes.push_back(float32);
    }

    auto res = array::make_arrays(
        std::move(shapes), std::move(dtypes), std::move(prim),
        std::move(inputs));
    std::vector<std::unique_ptr<array>> owned;
    owned.reserve(n_out);
    for (int i = 0; i < n_out; ++i) {
      owned.push_back(std::make_unique<array>(std::move(res[i])));
    }
    for (int i = 0; i < n_out; ++i) {
      outputs[i] = reinterpret_cast<mlx_array*>(owned[i].release());
    }
    return true;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "%s: %s\n", fn_name, e.what());
    return false;
  }
}

}  // namespace

extern "C" bool mlx_qwen4_gdn_verify_batch_lanes_cuda(
    mlx_array* qkv_h,
    mlx_array* z_h,
    mlx_array* a_h,
    mlx_array* b_h,
    mlx_array* conv_w_h,
    mlx_array* scale_h,
    mlx_array* dt_h,
    mlx_array* norm_w_h,
    const mlx_array* const* state_ins_h,
    int32_t num_lanes,
    mlx_array* conv_in_h,
    mlx_array* prev_qkv_h,
    mlx_array* prev_k_h,
    mlx_array* prev_v_h,
    mlx_array* prev_g_h,
    mlx_array* prev_beta_h,
    mlx_array* row_offsets_h,
    mlx_array* prev_row_offsets_h,
    mlx_array* prev_keep_h,
    uint32_t active_prev_mask,
    double eps,
    bool tiled_heads,
    mlx_array** outputs) {
  using namespace mlx::core::qwen4_ops;
  const uint32_t inplace_state_mask =
      (active_prev_mask & kGdnLanesInplaceStateMask) >>
      kGdnLanesInplaceStateShift;
  const uint32_t clean_active_mask =
      active_prev_mask & ~kGdnLanesInplaceStateMask;
  return run_gdn_verify_batch_lanes_cuda(
      qkv_h, z_h, a_h, b_h, conv_w_h, scale_h, dt_h, norm_w_h,
      state_ins_h, num_lanes, conv_in_h, prev_qkv_h, prev_k_h, prev_v_h,
      prev_g_h, prev_beta_h, row_offsets_h, prev_row_offsets_h, prev_keep_h,
      clean_active_mask, inplace_state_mask, eps, tiled_heads,
      /*deferred=*/true, outputs, "mlx_qwen4_gdn_verify_batch_lanes_cuda");
}

extern "C" bool mlx_qwen4_gdn_verify_batch_direct_lanes_cuda(
    mlx_array* qkv_h,
    mlx_array* z_h,
    mlx_array* a_h,
    mlx_array* b_h,
    mlx_array* conv_w_h,
    mlx_array* scale_h,
    mlx_array* dt_h,
    mlx_array* norm_w_h,
    const mlx_array* const* state_ins_h,
    int32_t num_lanes,
    mlx_array* conv_in_h,
    mlx_array* row_offsets_h,
    uint32_t inplace_state_mask,
    double eps,
    bool tiled_heads,
    mlx_array** outputs) {
  return run_gdn_verify_batch_lanes_cuda(
      qkv_h, z_h, a_h, b_h, conv_w_h, scale_h, dt_h, norm_w_h,
      state_ins_h, num_lanes, conv_in_h, nullptr, nullptr, nullptr,
      nullptr, nullptr, row_offsets_h, nullptr, nullptr,
      /*active_prev_mask=*/0u, inplace_state_mask, eps, tiled_heads,
      /*deferred=*/false, outputs,
      "mlx_qwen4_gdn_verify_batch_direct_lanes_cuda");
}

extern "C" bool mlx_qwen4_gdn_replay_settle_cuda(
    mlx_array* state_in_h,
    mlx_array* conv_in_h,
    mlx_array* prev_qkv_h,
    mlx_array* prev_k_h,
    mlx_array* prev_v_h,
    mlx_array* prev_g_h,
    mlx_array* prev_beta_h,
    mlx_array* prev_row_offsets_h,
    mlx_array* prev_keep_h,
    bool tiled_heads,
    mlx_array** outputs) {
  if (!outputs) return false;
  outputs[0] = nullptr;
  outputs[1] = nullptr;
  try {
    using namespace mlx::core;
    using namespace mlx::core::qwen4_ops;
    if (default_device() != Device::gpu || !state_in_h || !conv_in_h ||
        !prev_qkv_h || !prev_k_h || !prev_v_h || !prev_g_h || !prev_beta_h ||
        !prev_row_offsets_h || !prev_keep_h) {
      return false;
    }
    auto state_a = *reinterpret_cast<array*>(state_in_h);
    auto cin_a = *reinterpret_cast<array*>(conv_in_h);
    auto pqkv_a = *reinterpret_cast<array*>(prev_qkv_h);
    auto pk_a = *reinterpret_cast<array*>(prev_k_h);
    auto pv_a = *reinterpret_cast<array*>(prev_v_h);
    auto pg_a = *reinterpret_cast<array*>(prev_g_h);
    auto pb_a = *reinterpret_cast<array*>(prev_beta_h);
    auto proff_a = *reinterpret_cast<array*>(prev_row_offsets_h);
    auto pkeep_a = *reinterpret_cast<array*>(prev_keep_h);

    if (state_a.dtype() != float32 || cin_a.dtype() != bfloat16 ||
        pqkv_a.dtype() != bfloat16 || pk_a.dtype() != bfloat16 ||
        pv_a.dtype() != bfloat16 || pg_a.dtype() != float32 ||
        pb_a.dtype() != float32 || proff_a.dtype() != int32 ||
        pkeep_a.dtype() != int32) {
      return false;
    }
    if (state_a.ndim() != 4 || state_a.shape(0) < 1 ||
        state_a.shape(2) != 128 || state_a.shape(3) != 128) {
      return false;
    }
    const int num_lanes = state_a.shape(0);
    const int Hv = state_a.shape(1);
    if (cin_a.ndim() != 3 || cin_a.shape(0) != num_lanes ||
        cin_a.shape(1) < 1 || cin_a.shape(1) > 7) {
      return false;
    }
    const int W = cin_a.shape(2);
    int Hk = 0;
    if (!infer_gdn_heads(W, Hv, Hk)) {
      return false;
    }
    if (pqkv_a.ndim() != 2 || pqkv_a.shape(0) < 1 || pqkv_a.shape(1) != W) {
      return false;
    }
    const int p_tot = pqkv_a.shape(0);
    if (pk_a.shape() != Shape{p_tot, Hk, 128} ||
        pv_a.shape() != Shape{p_tot, Hv, 128} ||
        pg_a.shape() != Shape{p_tot, Hv} ||
        pb_a.shape() != Shape{p_tot, Hv} ||
        proff_a.shape() != Shape{num_lanes + 1} ||
        pkeep_a.shape() != Shape{num_lanes}) {
      return false;
    }

    const Shape state_shape = state_a.shape();
    const Shape conv_shape = cin_a.shape();
    std::vector<array> inputs{
        std::move(state_a), std::move(cin_a),   std::move(pqkv_a),
        std::move(pk_a),    std::move(pv_a),    std::move(pg_a),
        std::move(pb_a),    std::move(proff_a), std::move(pkeep_a),
    };
    auto stream = default_stream(Device::gpu);
    auto res = array::make_arrays(
        {state_shape, conv_shape},
        {float32, bfloat16},
        std::make_shared<Qwen4GdnReplaySettleCuda>(stream, tiled_heads, Hk, Hv),
        std::move(inputs));
    auto s_out = std::make_unique<array>(std::move(res[0]));
    auto c_out = std::make_unique<array>(std::move(res[1]));
    outputs[0] = reinterpret_cast<mlx_array*>(s_out.release());
    outputs[1] = reinterpret_cast<mlx_array*>(c_out.release());
    return true;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "mlx_qwen4_gdn_replay_settle_cuda: %s\n", e.what());
    return false;
  }
}

extern "C" bool mlx_qwen4_gdn_tree_batch_lanes_cuda(
    mlx_array* qkv_h,
    mlx_array* z_h,
    mlx_array* a_h,
    mlx_array* b_h,
    mlx_array* conv_w_h,
    mlx_array* scale_h,
    mlx_array* dt_h,
    mlx_array* norm_w_h,
    mlx_array* row_offsets_h,
    mlx_array* conv_taps_h,
    mlx_array* parent_h,
    mlx_array* prev_keep_h,
    mlx_array* prev_indices_h,
    const mlx_array* const* state_ins_h,
    const mlx_array* const* conv_ins_h,
    const mlx_array* const* prev_qkvs_h,
    const mlx_array* const* prev_ks_h,
    const mlx_array* const* prev_vs_h,
    const mlx_array* const* prev_gs_h,
    const mlx_array* const* prev_betas_h,
    int32_t num_lanes,
    uint32_t active_prev_mask,
    uint32_t active_prev_conv_mask,
    uint32_t inplace_state_mask,
    double eps,
    bool tiled_heads,
    bool sigmoid_gate,
    mlx_array** outputs) {
  if (!outputs || num_lanes < 1 || num_lanes > 4) return false;
  const int n_out = 5 + 2 * num_lanes;
  for (int i = 0; i < n_out; ++i) outputs[i] = nullptr;
  try {
    using namespace mlx::core;
    using namespace mlx::core::qwen4_ops;
    if (default_device() != Device::gpu || !std::isfinite(eps) || eps <= 0.0) {
      return false;
    }
    if (!qkv_h || !z_h || !a_h || !b_h || !conv_w_h || !scale_h || !dt_h ||
        !norm_w_h || !row_offsets_h || !conv_taps_h || !parent_h ||
        !prev_keep_h || !prev_indices_h || !state_ins_h || !conv_ins_h ||
        !prev_qkvs_h || !prev_ks_h || !prev_vs_h || !prev_gs_h ||
        !prev_betas_h) {
      return false;
    }

    auto qkv_a = *reinterpret_cast<array*>(qkv_h);
    auto z_a = *reinterpret_cast<array*>(z_h);
    auto a_a = *reinterpret_cast<array*>(a_h);
    auto b_a = *reinterpret_cast<array*>(b_h);
    auto conv_a = *reinterpret_cast<array*>(conv_w_h);
    auto scale_a = *reinterpret_cast<array*>(scale_h);
    auto dt_a = *reinterpret_cast<array*>(dt_h);
    auto norm_a = *reinterpret_cast<array*>(norm_w_h);
    auto roff_a = *reinterpret_cast<array*>(row_offsets_h);
    auto taps_a = *reinterpret_cast<array*>(conv_taps_h);
    auto parent_a = *reinterpret_cast<array*>(parent_h);
    auto pkeep_a = *reinterpret_cast<array*>(prev_keep_h);
    auto pidx_a = *reinterpret_cast<array*>(prev_indices_h);

    if (qkv_a.dtype() != bfloat16 || z_a.dtype() != bfloat16 ||
        (a_a.dtype() != float32 && a_a.dtype() != bfloat16) ||
        (b_a.dtype() != float32 && b_a.dtype() != bfloat16) ||
        conv_a.dtype() != float32 || scale_a.dtype() != float32 ||
        dt_a.dtype() != float32 ||
        (norm_a.dtype() != float32 && norm_a.dtype() != bfloat16) ||
        roff_a.dtype() != int32 || taps_a.dtype() != int32 ||
        parent_a.dtype() != int32 || pkeep_a.dtype() != int32 ||
        pidx_a.dtype() != int32) {
      return false;
    }

    int t_tot = 0;
    int W = 0;
    if (qkv_a.ndim() == 3 && qkv_a.shape(0) == 1) {
      t_tot = qkv_a.shape(1);
      W = qkv_a.shape(2);
    } else if (qkv_a.ndim() == 2) {
      t_tot = qkv_a.shape(0);
      W = qkv_a.shape(1);
    } else {
      return false;
    }
    if (!state_ins_h[0]) return false;
    const auto& s0_a = *reinterpret_cast<const array*>(state_ins_h[0]);
    if (s0_a.dtype() != float32 || s0_a.ndim() != 4 || s0_a.shape(0) != 1 ||
        s0_a.shape(2) != 128 || s0_a.shape(3) != 128) {
      return false;
    }
    const int Hv = s0_a.shape(1);
    int Hk = 0;
    if (!infer_gdn_heads(W, Hv, Hk)) {
      return false;
    }
    const int z_dim = Hv * 128;
    if (t_tot < 1 || t_tot > 32 ||
        z_a.size() != static_cast<size_t>(t_tot) * static_cast<size_t>(z_dim) ||
        a_a.size() != static_cast<size_t>(t_tot) * static_cast<size_t>(Hv) ||
        b_a.size() != static_cast<size_t>(t_tot) * static_cast<size_t>(Hv) ||
        conv_a.size() != static_cast<size_t>(W) * 4 ||
        scale_a.size() != static_cast<size_t>(Hv) ||
        dt_a.size() != static_cast<size_t>(Hv) || norm_a.size() != 128 ||
        roff_a.shape() != Shape{num_lanes + 1} ||
        taps_a.shape() != Shape{t_tot, 4} ||
        parent_a.shape() != Shape{t_tot} ||
        pkeep_a.shape() != Shape{num_lanes} ||
        pidx_a.shape() != Shape{num_lanes, 16}) {
      return false;
    }

    std::vector<array> lane_states, lane_convs, lane_prev_qkvs;
    std::vector<array> lane_pks, lane_pvs, lane_pgs, lane_pbs;
    lane_states.reserve(num_lanes);
    lane_convs.reserve(num_lanes);
    lane_prev_qkvs.reserve(num_lanes);
    lane_pks.reserve(num_lanes);
    lane_pvs.reserve(num_lanes);
    lane_pgs.reserve(num_lanes);
    lane_pbs.reserve(num_lanes);

    for (int l = 0; l < num_lanes; ++l) {
      if (!state_ins_h[l] || !conv_ins_h[l] || !prev_qkvs_h[l] || !prev_ks_h[l] ||
          !prev_vs_h[l] || !prev_gs_h[l] || !prev_betas_h[l]) {
        return false;
      }
      const auto& s_a = *reinterpret_cast<const array*>(state_ins_h[l]);
      if (s_a.dtype() != float32 || s_a.shape() != Shape{1, Hv, 128, 128}) {
        return false;
      }
      lane_states.push_back(s_a);

      auto c_a = *reinterpret_cast<const array*>(conv_ins_h[l]);
      const bool conv_ok = c_a.dtype() == bfloat16 &&
          ((c_a.ndim() == 2 && c_a.shape() == Shape{3, W}) ||
           (c_a.ndim() == 3 && c_a.shape() == Shape{1, 3, W}));
      if (!conv_ok) return false;
      lane_convs.push_back(ensure_shape(std::move(c_a), {3, W}));

      auto pqkv_a = *reinterpret_cast<const array*>(prev_qkvs_h[l]);
      if (pqkv_a.dtype() != bfloat16) return false;
      int sq_l = 0;
      if (pqkv_a.ndim() == 2 && pqkv_a.shape(1) == W) {
        sq_l = pqkv_a.shape(0);
      } else if (
          pqkv_a.ndim() == 3 && pqkv_a.shape(0) == 1 && pqkv_a.shape(2) == W) {
        sq_l = pqkv_a.shape(1);
      } else {
        return false;
      }
      if (sq_l < 1) return false;
      lane_prev_qkvs.push_back(std::move(pqkv_a));

      auto pk_a = *reinterpret_cast<const array*>(prev_ks_h[l]);
      auto pv_a = *reinterpret_cast<const array*>(prev_vs_h[l]);
      auto pg_a = *reinterpret_cast<const array*>(prev_gs_h[l]);
      auto pb_a = *reinterpret_cast<const array*>(prev_betas_h[l]);
      if (pk_a.dtype() != bfloat16 || pv_a.dtype() != bfloat16 ||
          pg_a.dtype() != float32 || pb_a.dtype() != float32) {
        return false;
      }
      int s_l = 0;
      if (pk_a.ndim() == 3 && pk_a.shape(1) == Hk && pk_a.shape(2) == 128) {
        s_l = pk_a.shape(0);
      } else if (
          pk_a.ndim() == 4 && pk_a.shape(0) == 1 && pk_a.shape(2) == Hk &&
          pk_a.shape(3) == 128) {
        s_l = pk_a.shape(1);
      } else {
        return false;
      }
      if (s_l < 1) return false;
      const bool pv_ok =
          (pv_a.ndim() == 3 && pv_a.shape() == Shape{s_l, Hv, 128}) ||
          (pv_a.ndim() == 4 && pv_a.shape() == Shape{1, s_l, Hv, 128});
      const bool pg_ok =
          (pg_a.ndim() == 2 && pg_a.shape() == Shape{s_l, Hv}) ||
          (pg_a.ndim() == 3 && pg_a.shape() == Shape{1, s_l, Hv});
      const bool pb_ok =
          (pb_a.ndim() == 2 && pb_a.shape() == Shape{s_l, Hv}) ||
          (pb_a.ndim() == 3 && pb_a.shape() == Shape{1, s_l, Hv});
      if (!pv_ok || !pg_ok || !pb_ok) return false;

      lane_pks.push_back(std::move(pk_a));
      lane_pvs.push_back(std::move(pv_a));
      lane_pgs.push_back(std::move(pg_a));
      lane_pbs.push_back(std::move(pb_a));
    }

    std::vector<array> inputs;
    inputs.reserve(13 + 7 * num_lanes);
    inputs.push_back(std::move(qkv_a));
    inputs.push_back(std::move(z_a));
    inputs.push_back(std::move(a_a));
    inputs.push_back(std::move(b_a));
    inputs.push_back(std::move(conv_a));
    inputs.push_back(std::move(scale_a));
    inputs.push_back(std::move(dt_a));
    inputs.push_back(std::move(norm_a));
    inputs.push_back(std::move(roff_a));
    inputs.push_back(std::move(taps_a));
    inputs.push_back(std::move(parent_a));
    inputs.push_back(std::move(pkeep_a));
    inputs.push_back(std::move(pidx_a));
    for (int l = 0; l < num_lanes; ++l) inputs.push_back(std::move(lane_states[l]));
    for (int l = 0; l < num_lanes; ++l) inputs.push_back(std::move(lane_convs[l]));
    for (int l = 0; l < num_lanes; ++l) inputs.push_back(std::move(lane_prev_qkvs[l]));
    for (int l = 0; l < num_lanes; ++l) inputs.push_back(std::move(lane_pks[l]));
    for (int l = 0; l < num_lanes; ++l) inputs.push_back(std::move(lane_pvs[l]));
    for (int l = 0; l < num_lanes; ++l) inputs.push_back(std::move(lane_pgs[l]));
    for (int l = 0; l < num_lanes; ++l) inputs.push_back(std::move(lane_pbs[l]));

    auto stream = default_stream(Device::gpu);
    auto prim = std::make_shared<Qwen4GdnTreeBatchLanesCuda>(
        stream, static_cast<float>(eps), tiled_heads, sigmoid_gate,
        active_prev_mask, active_prev_conv_mask, inplace_state_mask, t_tot,
        num_lanes, Hk, Hv);

    std::vector<Shape> shapes{
        Shape{1, t_tot, z_dim},
        Shape{t_tot, Hk, 128},
        Shape{t_tot, Hv, 128},
        Shape{t_tot, Hv},
        Shape{t_tot, Hv},
    };
    std::vector<Dtype> dtypes{
        bfloat16, bfloat16, bfloat16, float32, float32,
    };
    shapes.reserve(n_out);
    dtypes.reserve(n_out);
    for (int l = 0; l < num_lanes; ++l) {
      shapes.push_back(Shape{3, W});
      dtypes.push_back(bfloat16);
    }
    for (int l = 0; l < num_lanes; ++l) {
      shapes.push_back(Shape{1, Hv, 128, 128});
      dtypes.push_back(float32);
    }

    auto res = array::make_arrays(
        std::move(shapes), std::move(dtypes), std::move(prim),
        std::move(inputs));
    std::vector<std::unique_ptr<array>> owned;
    owned.reserve(n_out);
    for (int i = 0; i < n_out; ++i) {
      owned.push_back(std::make_unique<array>(std::move(res[i])));
    }
    for (int i = 0; i < n_out; ++i) {
      outputs[i] = reinterpret_cast<mlx_array*>(owned[i].release());
    }
    return true;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "mlx_qwen4_gdn_tree_batch_lanes_cuda: %s\n", e.what());
    return false;
  }
}

#else

extern "C" bool mlx_qwen4_gdn_verify_batch_cuda(
    mlx_array* qkv_h,
    mlx_array* z_h,
    mlx_array* a_h,
    mlx_array* b_h,
    mlx_array* conv_w_h,
    mlx_array* scale_h,
    mlx_array* dt_h,
    mlx_array* norm_w_h,
    mlx_array* state_in_h,
    mlx_array* conv_in_h,
    mlx_array* prev_qkv_h,
    mlx_array* prev_k_h,
    mlx_array* prev_v_h,
    mlx_array* prev_g_h,
    mlx_array* prev_beta_h,
    mlx_array* row_offsets_h,
    mlx_array* prev_row_offsets_h,
    mlx_array* prev_keep_h,
    double eps,
    bool tiled_heads,
    mlx_array** outputs) {
  if (outputs) {
    const int n_out = (prev_qkv_h != nullptr) ? 7 : 3;
    for (int i = 0; i < n_out; ++i) outputs[i] = nullptr;
  }
  (void)qkv_h; (void)z_h; (void)a_h; (void)b_h; (void)conv_w_h;
  (void)scale_h; (void)dt_h; (void)norm_w_h; (void)state_in_h;
  (void)conv_in_h; (void)prev_qkv_h; (void)prev_k_h; (void)prev_v_h;
  (void)prev_g_h; (void)prev_beta_h; (void)row_offsets_h;
  (void)prev_row_offsets_h; (void)prev_keep_h; (void)eps; (void)tiled_heads;
  return false;
}

extern "C" bool mlx_qwen4_gdn_verify_batch_lanes_cuda(
    mlx_array* qkv_h,
    mlx_array* z_h,
    mlx_array* a_h,
    mlx_array* b_h,
    mlx_array* conv_w_h,
    mlx_array* scale_h,
    mlx_array* dt_h,
    mlx_array* norm_w_h,
    const mlx_array* const* state_ins_h,
    int32_t num_lanes,
    mlx_array* conv_in_h,
    mlx_array* prev_qkv_h,
    mlx_array* prev_k_h,
    mlx_array* prev_v_h,
    mlx_array* prev_g_h,
    mlx_array* prev_beta_h,
    mlx_array* row_offsets_h,
    mlx_array* prev_row_offsets_h,
    mlx_array* prev_keep_h,
    uint32_t active_prev_mask,
    double eps,
    bool tiled_heads,
    mlx_array** outputs) {
  if (outputs && num_lanes >= 1 && num_lanes <= 4) {
    const int n_out = 6 + num_lanes;
    for (int i = 0; i < n_out; ++i) outputs[i] = nullptr;
  }
  (void)qkv_h; (void)z_h; (void)a_h; (void)b_h; (void)conv_w_h;
  (void)scale_h; (void)dt_h; (void)norm_w_h; (void)state_ins_h;
  (void)num_lanes; (void)conv_in_h; (void)prev_qkv_h; (void)prev_k_h;
  (void)prev_v_h; (void)prev_g_h; (void)prev_beta_h; (void)row_offsets_h;
  (void)prev_row_offsets_h; (void)prev_keep_h; (void)active_prev_mask;
  (void)eps; (void)tiled_heads;
  return false;
}

extern "C" bool mlx_qwen4_gdn_verify_batch_direct_lanes_cuda(
    mlx_array* qkv_h,
    mlx_array* z_h,
    mlx_array* a_h,
    mlx_array* b_h,
    mlx_array* conv_w_h,
    mlx_array* scale_h,
    mlx_array* dt_h,
    mlx_array* norm_w_h,
    const mlx_array* const* state_ins_h,
    int32_t num_lanes,
    mlx_array* conv_in_h,
    mlx_array* row_offsets_h,
    uint32_t inplace_state_mask,
    double eps,
    bool tiled_heads,
    mlx_array** outputs) {
  if (outputs && num_lanes >= 1 && num_lanes <= 4) {
    const int n_out = 2 + num_lanes;
    for (int i = 0; i < n_out; ++i) outputs[i] = nullptr;
  }
  (void)qkv_h; (void)z_h; (void)a_h; (void)b_h; (void)conv_w_h;
  (void)scale_h; (void)dt_h; (void)norm_w_h; (void)state_ins_h;
  (void)num_lanes; (void)conv_in_h; (void)row_offsets_h;
  (void)inplace_state_mask; (void)eps; (void)tiled_heads;
  return false;
}

extern "C" bool mlx_qwen4_gdn_replay_settle_cuda(
    mlx_array* state_in_h,
    mlx_array* conv_in_h,
    mlx_array* prev_qkv_h,
    mlx_array* prev_k_h,
    mlx_array* prev_v_h,
    mlx_array* prev_g_h,
    mlx_array* prev_beta_h,
    mlx_array* prev_row_offsets_h,
    mlx_array* prev_keep_h,
    bool tiled_heads,
    mlx_array** outputs) {
  if (outputs) {
    outputs[0] = nullptr;
    outputs[1] = nullptr;
  }
  (void)state_in_h; (void)conv_in_h; (void)prev_qkv_h; (void)prev_k_h;
  (void)prev_v_h; (void)prev_g_h; (void)prev_beta_h; (void)prev_row_offsets_h;
  (void)prev_keep_h; (void)tiled_heads;
  return false;
}

extern "C" bool mlx_qwen4_gdn_tree_batch_lanes_cuda(
    mlx_array* qkv_h,
    mlx_array* z_h,
    mlx_array* a_h,
    mlx_array* b_h,
    mlx_array* conv_w_h,
    mlx_array* scale_h,
    mlx_array* dt_h,
    mlx_array* norm_w_h,
    mlx_array* row_offsets_h,
    mlx_array* conv_taps_h,
    mlx_array* parent_h,
    mlx_array* prev_keep_h,
    mlx_array* prev_indices_h,
    const mlx_array* const* state_ins_h,
    const mlx_array* const* conv_ins_h,
    const mlx_array* const* prev_qkvs_h,
    const mlx_array* const* prev_ks_h,
    const mlx_array* const* prev_vs_h,
    const mlx_array* const* prev_gs_h,
    const mlx_array* const* prev_betas_h,
    int32_t num_lanes,
    uint32_t active_prev_mask,
    uint32_t active_prev_conv_mask,
    uint32_t inplace_state_mask,
    double eps,
    bool tiled_heads,
    bool sigmoid_gate,
    mlx_array** outputs) {
  if (outputs && num_lanes >= 1 && num_lanes <= 4) {
    const int n_out = 5 + 2 * num_lanes;
    for (int i = 0; i < n_out; ++i) outputs[i] = nullptr;
  }
  (void)qkv_h; (void)z_h; (void)a_h; (void)b_h; (void)conv_w_h;
  (void)scale_h; (void)dt_h; (void)norm_w_h; (void)row_offsets_h;
  (void)conv_taps_h; (void)parent_h; (void)prev_keep_h; (void)prev_indices_h;
  (void)state_ins_h; (void)conv_ins_h; (void)prev_qkvs_h; (void)prev_ks_h;
  (void)prev_vs_h; (void)prev_gs_h; (void)prev_betas_h; (void)num_lanes;
  (void)active_prev_mask; (void)active_prev_conv_mask; (void)inplace_state_mask;
  (void)eps; (void)tiled_heads; (void)sigmoid_gate;
  return false;
}

#endif
