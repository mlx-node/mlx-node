#include "cuda/hy4/common.h"

#ifdef MLX_NODE_CUDA_ENABLED

#include "mlx/backend/common/utils.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <optional>
#include <stdexcept>
#include <vector>

namespace mlx_node::inkling2_cuda {
void record_kv_pool_read(
    mlx::core::cu::CommandEncoder& encoder,
    const mlx::core::array& k_pool,
    const mlx::core::array& v_pool,
    const mlx::core::array* k_scale,
    const mlx::core::array* v_scale);
void commit_if_kv_pool_read(
    mlx::core::cu::CommandEncoder& encoder,
    const mlx::core::array& k_pool,
    const mlx::core::array& v_pool,
    const mlx::core::array* k_scale,
    const mlx::core::array* v_scale);
}  // namespace mlx_node::inkling2_cuda

namespace mlx::core::hy4_ops {
namespace {

using namespace mlx_node::hy4_cuda;

inline array prepare_strided_2d_aligned16(
    const array& in,
    int64_t& row_stride,
    Stream stream,
    cu::CommandEncoder& encoder) {
  const bool ptr_aligned16 =
      (reinterpret_cast<uintptr_t>(gpu_ptr<void>(in)) & 15) == 0;
  if (in.ndim() == 2 && in.strides(1) == 1 && ptr_aligned16) {
    if (in.shape(0) == 1) {
      row_stride = in.shape(1);
      return in;
    }
    if (in.strides(0) >= 0 && (in.strides(0) % 8) == 0) {
      row_stride = in.strides(0);
      return in;
    }
  }
  array c = cu::ensure_row_contiguous_aligned<16>(in, stream, encoder);
  row_stride = c.shape(1);
  return c;
}

inline bool validate_split_kv_pools(
    const array& p0,
    const array& p1,
    int64_t half,
    int64_t& cap_out) {
  if (p0.dtype() != float16 || p1.dtype() != float16 ||
      !p0.flags().row_contiguous || !p1.flags().row_contiguous ||
      p0.shape() != p1.shape()) {
    return false;
  }
  if (p0.ndim() == 4) {
    if (p0.shape(0) < 1 || p0.shape(1) != 1 || p0.shape(2) < 1 ||
        p0.shape(3) != half) {
      return false;
    }
  } else if (p0.ndim() == 2) {
    if (p0.shape(0) < 1 || p0.shape(1) != half) {
      return false;
    }
  } else {
    return false;
  }
  const int64_t cap = static_cast<int64_t>(p0.size()) / half;
  if (cap < 1) {
    return false;
  }
  cap_out = cap;
  return true;
}

static const char hy4_mla_few_source[] =
#include "cuda/ptx_helpers.cu.inc"
#include "cuda/hy4_fp4_helpers.cu.inc"
#include "cuda/hy4_mla_few.cu.inc"
    ;

static const char hy4_mla_prefill_source[] =
#include "cuda/ptx_helpers.cu.inc"
#include "cuda/hy4_fp4_helpers.cu.inc"
#include "cuda/hy4_mla_prefill.cu.inc"
    ;

static const char hy4_dfly2_source[] =
#include "cuda/ptx_helpers.cu.inc"
#include "cuda/hy4_fp4_helpers.cu.inc"
#include "cuda/hy4_dfly2.cu.inc"
    ;

// ============================================================================
// 1. GPU Ring Write (in-place aliased buffer write, CUDA Graph safe)
// ============================================================================
class Hy4RingWriteCuda final : public UnaryPrimitive {
 public:
  Hy4RingWriteCuda(
      Stream stream,
      int64_t start_pos,
      int32_t ring_cap,
      bool force_in_place)
      : UnaryPrimitive(stream),
        start_pos_(start_pos),
        ring_cap_(ring_cap),
        force_in_place_(force_in_place) {}

  void eval_cpu(const std::vector<array>&, array&) override {
    throw std::runtime_error("Hy4RingWriteCuda requires CUDA");
  }

  void eval_gpu(const std::vector<array>& inputs, array& out) override {
    auto& encoder = cu::get_command_encoder(stream());
    const array& buf = inputs[0];
    if (!buf.flags().row_contiguous) {
      throw std::invalid_argument("Hy4RingWriteCuda: buf must be row-contiguous");
    }
    array rows = cu::ensure_row_contiguous_aligned<16>(inputs[1], stream(), encoder);
    if (rows.buffer().ptr() == buf.buffer().ptr()) {
      rows = contiguous_copy_gpu(rows, stream());
      encoder.add_temporary(rows);
    }

    const int M = static_cast<int>(rows.shape(0));
    const int cols = static_cast<int>(rows.shape(1));
    const int row_bytes = cols * static_cast<int>(buf.itemsize());

    const bool buf_dense = buf.flags().row_contiguous &&
                           buf.size() == buf.data_size() && buf.offset() == 0;
    // Preserve MLX copy-on-write semantics by default so generic `ops::ring_write`
    // never mutates a shared/aliased buffer. Explicit CUDA fast-path callers that
    // guarantee exclusive ownership or bounded rollback slack pass `force_in_place=true`.
    if (buf_dense && (force_in_place_ || mlx::core::is_donatable(buf, out))) {
      out.copy_shared_buffer(buf);
    } else {
      copy_gpu(buf, out, CopyType::General, stream());
    }
    encoder.set_input_array(rows);
    encoder.set_output_array(out);

    cu::KernelArgs args;
    args.append(out);
    args.append(rows);
    args.append<int32_t>(M);
    args.append<int32_t>(row_bytes);
    args.append<int64_t>(start_pos_);
    args.append<int32_t>(ring_cap_);

    auto fn = cu::jit_kernel(
        encoder.device(), hy4_mla_few_source, "hy4_ring_write_cuda");
    encoder.add_kernel_node_raw(
        fn, dim3(M, 1, 1), dim3(256, 1, 1), {}, 0, args.args());
  }

  DEFINE_NAME(Hy4RingWriteCuda)
  bool is_equivalent(const Primitive& other) const override {
    const auto* rhs = dynamic_cast<const Hy4RingWriteCuda*>(&other);
    return rhs && rhs->start_pos_ == start_pos_ && rhs->ring_cap_ == ring_cap_ &&
        rhs->force_in_place_ == force_in_place_;
  }
  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    return {inputs[0].shape()};
  }

 private:
  int64_t start_pos_;
  int32_t ring_cap_;
  bool force_in_place_;
};

// ============================================================================
// 2. MLA Prep + In-Place KV Store
// ============================================================================
class Hy4MlaPrepKvStoreCuda final : public Primitive {
 public:
  Hy4MlaPrepKvStoreCuda(
      Stream stream,
      bool has_q,
      int64_t slot_start,
      int64_t rope_start,
      int32_t ring_cap,
      float norm_eps)
      : Primitive(stream),
        has_q_(has_q),
        slot_start_(slot_start),
        rope_start_(rope_start),
        ring_cap_(ring_cap),
        norm_eps_(norm_eps) {}

  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error("Hy4MlaPrepKvStoreCuda requires CUDA");
  }

  void eval_gpu(
      const std::vector<array>& inputs, std::vector<array>& outputs) override {
    auto& encoder = cu::get_command_encoder(stream());
    size_t idx = 0;
    int64_t q_a_stride = 0;
    int64_t kv_a_stride = 0;
    std::optional<array> q_a;
    std::optional<array> q_a_norm;
    if (has_q_) {
      q_a.emplace(
          prepare_strided_2d_aligned16(inputs[idx++], q_a_stride, stream(), encoder));
    }
    array kv_a =
        prepare_strided_2d_aligned16(inputs[idx++], kv_a_stride, stream(), encoder);
    if (has_q_) {
      q_a_norm.emplace(cu::ensure_row_contiguous_aligned<4>(inputs[idx++], stream(), encoder));
    }
    array kv_a_norm = cu::ensure_row_contiguous_aligned<4>(inputs[idx++], stream(), encoder);
    array inv_freq = cu::ensure_row_contiguous_aligned<4>(inputs[idx++], stream(), encoder);
    const array& kv_buf = inputs[idx++];

    if (!kv_buf.flags().row_contiguous) {
      throw std::invalid_argument("Hy4MlaPrepKvStoreCuda: kv_buf must be row-contiguous");
    }
    const void* kv_ptr = kv_buf.buffer().ptr();
    auto check_no_alias = [&](const array& a) {
      if (a.buffer().ptr() == kv_ptr) {
        throw std::invalid_argument("Hy4MlaPrepKvStoreCuda: kv_buf aliases read input");
      }
    };
    if (q_a) check_no_alias(*q_a);
    check_no_alias(kv_a);
    if (q_a_norm) check_no_alias(*q_a_norm);
    check_no_alias(kv_a_norm);
    check_no_alias(inv_freq);

    const int M = static_cast<int>(kv_a.shape(0));
    const int q_lora = has_q_ ? static_cast<int>(q_a->shape(1)) : 0;
    const int kv_lora = static_cast<int>(kv_a_norm.shape(0));
    const int half_rope = static_cast<int>(inv_freq.shape(0));

    array& out_kv = has_q_ ? outputs[1] : outputs[0];
    out_kv.copy_shared_buffer(kv_buf);

    if (q_a) encoder.set_input_array(*q_a);
    encoder.set_input_array(kv_a);
    if (q_a_norm) encoder.set_input_array(*q_a_norm);
    encoder.set_input_array(kv_a_norm);
    encoder.set_input_array(inv_freq);

    cu::KernelArgs args;
    if (has_q_) {
      array& out_qr = outputs[0];
      out_qr.set_data(cu::malloc_async(out_qr.nbytes(), encoder));
      encoder.set_output_array(out_qr);
      encoder.set_output_array(out_kv);
      args.append(*q_a);
      args.append(kv_a);
      args.append(*q_a_norm);
      args.append(kv_a_norm);
      args.append(inv_freq);
      args.append(out_qr);
      args.append(out_kv);
    } else {
      encoder.set_output_array(out_kv);
      args.append<CUdeviceptr>(0);
      args.append(kv_a);
      args.append<CUdeviceptr>(0);
      args.append(kv_a_norm);
      args.append(inv_freq);
      args.append<CUdeviceptr>(0);
      args.append(out_kv);
    }

    args.append<int32_t>(M);
    args.append<int32_t>(q_lora);
    args.append<int32_t>(kv_lora);
    args.append<int32_t>(half_rope);
    args.append<int64_t>(q_a_stride);
    args.append<int64_t>(kv_a_stride);
    args.append<int64_t>(slot_start_);
    args.append<int64_t>(rope_start_);
    args.append<int32_t>(ring_cap_);
    args.append<float>(norm_eps_);

    auto fn = cu::jit_kernel(
        encoder.device(), hy4_mla_few_source,
        has_q_ ? "hy4_mla_prep_kv_store_cuda<true>"
               : "hy4_mla_prep_kv_store_cuda<false>");
    encoder.add_kernel_node_raw(
        fn, dim3(M, 1, 1), dim3(256, 1, 1), {}, 0, args.args());
  }

  DEFINE_NAME(Hy4MlaPrepKvStoreCuda)
  bool is_equivalent(const Primitive& other) const override {
    const auto* rhs = dynamic_cast<const Hy4MlaPrepKvStoreCuda*>(&other);
    return rhs && rhs->has_q_ == has_q_ && rhs->slot_start_ == slot_start_ &&
        rhs->rope_start_ == rope_start_ && rhs->ring_cap_ == ring_cap_ &&
        rhs->norm_eps_ == norm_eps_;
  }
  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    if (has_q_) {
      return {inputs[0].shape(), inputs[5].shape()};
    }
    return {inputs[3].shape()};
  }

 private:
  bool has_q_;
  int64_t slot_start_;
  int64_t rope_start_;
  int32_t ring_cap_;
  float norm_eps_;
};

// ============================================================================
// 2b. MLA Prep + In-Place Paged Split-Plane KV Store
// ============================================================================
class Hy4MlaPrepKvStorePagedCuda final : public Primitive {
 public:
  Hy4MlaPrepKvStorePagedCuda(Stream stream, bool has_q, float norm_eps)
      : Primitive(stream), has_q_(has_q), norm_eps_(norm_eps) {}

  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error("Hy4MlaPrepKvStorePagedCuda requires CUDA");
  }

  void eval_gpu(
      const std::vector<array>& inputs, std::vector<array>& outputs) override {
    auto& encoder = cu::get_command_encoder(stream());
    size_t idx = 0;
    const array* q_a_in = has_q_ ? &inputs[idx++] : nullptr;
    const array& kv_a_in = inputs[idx++];
    const array* q_a_norm_in = has_q_ ? &inputs[idx++] : nullptr;
    const array& kv_a_norm_in = inputs[idx++];
    const array& inv_freq_in = inputs[idx++];
    const array& k_pool = inputs[idx++];
    const array& v_pool = inputs[idx++];
    const array& slot_mapping_in = inputs[idx++];
    const array& rope_pos_in = inputs[idx++];

    if (!k_pool.flags().row_contiguous || !v_pool.flags().row_contiguous) {
      throw std::invalid_argument(
          "Hy4MlaPrepKvStorePagedCuda: k_pool and v_pool must be row-contiguous");
    }
    const void* kp_ptr = k_pool.buffer().ptr();
    const void* vp_ptr = v_pool.buffer().ptr();
    if (kp_ptr == vp_ptr) {
      throw std::invalid_argument(
          "Hy4MlaPrepKvStorePagedCuda: k_pool and v_pool must not alias");
    }
    auto check_no_alias = [&](const array& a) {
      const void* p = a.buffer().ptr();
      if (p == kp_ptr || p == vp_ptr) {
        throw std::invalid_argument(
            "Hy4MlaPrepKvStorePagedCuda: k_pool or v_pool aliases read input");
      }
    };
    if (q_a_in) check_no_alias(*q_a_in);
    check_no_alias(kv_a_in);
    if (q_a_norm_in) check_no_alias(*q_a_norm_in);
    check_no_alias(kv_a_norm_in);
    check_no_alias(inv_freq_in);
    check_no_alias(slot_mapping_in);
    check_no_alias(rope_pos_in);

    // WAR safety: flush any pending CUDA graph that read k_pool / v_pool before
    // mutating the pools in-place.
    mlx_node::inkling2_cuda::commit_if_kv_pool_read(
        encoder, k_pool, v_pool, nullptr, nullptr);

    int64_t q_a_stride = 0;
    int64_t kv_a_stride = 0;
    std::optional<array> q_a;
    std::optional<array> q_a_norm;
    if (has_q_) {
      q_a.emplace(
          prepare_strided_2d_aligned16(*q_a_in, q_a_stride, stream(), encoder));
    }
    array kv_a =
        prepare_strided_2d_aligned16(kv_a_in, kv_a_stride, stream(), encoder);
    if (has_q_) {
      q_a_norm.emplace(
          cu::ensure_row_contiguous_aligned<4>(*q_a_norm_in, stream(), encoder));
    }
    array kv_a_norm =
        cu::ensure_row_contiguous_aligned<4>(kv_a_norm_in, stream(), encoder);
    array inv_freq =
        cu::ensure_row_contiguous_aligned<4>(inv_freq_in, stream(), encoder);
    array slot_mapping =
        cu::ensure_row_contiguous_aligned<8>(slot_mapping_in, stream(), encoder);
    array rope_pos =
        cu::ensure_row_contiguous_aligned<8>(rope_pos_in, stream(), encoder);

    const int M = static_cast<int>(kv_a.shape(0));
    const int q_lora = has_q_ ? static_cast<int>(q_a->shape(1)) : 0;
    const int kv_lora = static_cast<int>(kv_a_norm.shape(0));
    const int half_rope = static_cast<int>(inv_freq.shape(0));
    const int64_t half = static_cast<int64_t>(kv_lora + half_rope * 2) / 2;
    const int64_t pool_capacity = static_cast<int64_t>(k_pool.size()) / half;

    array& out_k = has_q_ ? outputs[1] : outputs[0];
    array& out_v = has_q_ ? outputs[2] : outputs[1];
    out_k.copy_shared_buffer(k_pool);
    out_v.copy_shared_buffer(v_pool);

    if (q_a) encoder.set_input_array(*q_a);
    encoder.set_input_array(kv_a);
    if (q_a_norm) encoder.set_input_array(*q_a_norm);
    encoder.set_input_array(kv_a_norm);
    encoder.set_input_array(inv_freq);
    encoder.set_input_array(slot_mapping);
    encoder.set_input_array(rope_pos);

    cu::KernelArgs args;
    if (has_q_) {
      array& out_qr = outputs[0];
      out_qr.set_data(cu::malloc_async(out_qr.nbytes(), encoder));
      encoder.set_output_array(out_qr);
      encoder.set_output_array(out_k);
      encoder.set_output_array(out_v);
      args.append(*q_a);
      args.append(kv_a);
      args.append(*q_a_norm);
      args.append(kv_a_norm);
      args.append(inv_freq);
      args.append(slot_mapping);
      args.append(rope_pos);
      args.append(out_qr);
      args.append(out_k);
      args.append(out_v);
    } else {
      encoder.set_output_array(out_k);
      encoder.set_output_array(out_v);
      args.append<CUdeviceptr>(0);
      args.append(kv_a);
      args.append<CUdeviceptr>(0);
      args.append(kv_a_norm);
      args.append(inv_freq);
      args.append(slot_mapping);
      args.append(rope_pos);
      args.append<CUdeviceptr>(0);
      args.append(out_k);
      args.append(out_v);
    }

    args.append<int32_t>(M);
    args.append<int32_t>(q_lora);
    args.append<int32_t>(kv_lora);
    args.append<int32_t>(half_rope);
    args.append<int64_t>(q_a_stride);
    args.append<int64_t>(kv_a_stride);
    args.append<int64_t>(pool_capacity);
    args.append<float>(norm_eps_);

    auto fn = cu::jit_kernel(
        encoder.device(), hy4_mla_few_source,
        has_q_ ? "hy4_mla_prep_kv_store_paged_cuda<true>"
               : "hy4_mla_prep_kv_store_paged_cuda<false>");
    encoder.add_kernel_node_raw(
        fn, dim3(M, 1, 1), dim3(256, 1, 1), {}, 0, args.args());
  }

  DEFINE_NAME(Hy4MlaPrepKvStorePagedCuda)
  bool is_equivalent(const Primitive& other) const override {
    const auto* rhs = dynamic_cast<const Hy4MlaPrepKvStorePagedCuda*>(&other);
    return rhs && rhs->has_q_ == has_q_ && rhs->norm_eps_ == norm_eps_;
  }
  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    if (has_q_) {
      return {inputs[0].shape(), inputs[5].shape(), inputs[6].shape()};
    }
    return {inputs[3].shape(), inputs[4].shape()};
  }

 private:
  bool has_q_;
  float norm_eps_;
};

// ============================================================================
// 3. RoPE Q + Concat
// ============================================================================
class Hy4RopeNormQCuda final : public UnaryPrimitive {
 public:
  Hy4RopeNormQCuda(
      Stream stream,
      int64_t rope_start,
      int32_t nope_dim,
      bool has_rope_pos = false)
      : UnaryPrimitive(stream),
        rope_start_(rope_start),
        nope_dim_(nope_dim),
        has_rope_pos_(has_rope_pos) {}

  void eval_cpu(const std::vector<array>&, array&) override {
    throw std::runtime_error("Hy4RopeNormQCuda requires CUDA");
  }

  void eval_gpu(const std::vector<array>& inputs, array& out) override {
    auto& encoder = cu::get_command_encoder(stream());
    array q_abs = cu::ensure_row_contiguous_aligned<16>(inputs[0], stream(), encoder);
    array q_raw = cu::ensure_row_contiguous_aligned<16>(inputs[1], stream(), encoder);
    array inv_freq = cu::ensure_row_contiguous_aligned<4>(inputs[2], stream(), encoder);
    std::optional<array> rope_pos;
    if (has_rope_pos_) {
      rope_pos.emplace(
          cu::ensure_row_contiguous_aligned<8>(inputs[3], stream(), encoder));
    }

    const int M = static_cast<int>(q_abs.shape(0));
    const int H = static_cast<int>(q_abs.shape(1));
    const int kv_lora = static_cast<int>(q_abs.shape(2));
    const int half_rope = static_cast<int>(inv_freq.shape(0));

    out.set_data(cu::malloc_async(out.nbytes(), encoder));
    encoder.set_input_array(q_abs);
    encoder.set_input_array(q_raw);
    encoder.set_input_array(inv_freq);
    if (rope_pos) encoder.set_input_array(*rope_pos);
    encoder.set_output_array(out);

    cu::KernelArgs args;
    args.append(q_abs);
    args.append(q_raw);
    args.append(inv_freq);
    if (rope_pos) {
      args.append(*rope_pos);
    } else {
      args.append<CUdeviceptr>(0);
    }
    args.append(out);
    args.append<int32_t>(M);
    args.append<int32_t>(H);
    args.append<int32_t>(kv_lora);
    args.append<int32_t>(nope_dim_);
    args.append<int32_t>(half_rope);
    args.append<int64_t>(rope_start_);

    auto fn = cu::jit_kernel(
        encoder.device(), hy4_mla_few_source, "hy4_rope_norm_q_cuda");
    encoder.add_kernel_node_raw(
        fn, dim3(H, M, 1), dim3(128, 1, 1), {}, 0, args.args());
  }

  DEFINE_NAME(Hy4RopeNormQCuda)
  bool is_equivalent(const Primitive& other) const override {
    const auto* rhs = dynamic_cast<const Hy4RopeNormQCuda*>(&other);
    return rhs && rhs->rope_start_ == rope_start_ &&
        rhs->nope_dim_ == nope_dim_ && rhs->has_rope_pos_ == has_rope_pos_;
  }
  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    const int M = inputs[0].shape(0);
    const int H = inputs[0].shape(1);
    const int kv_lora = inputs[0].shape(2);
    const int rope = inputs[2].shape(0) * 2;
    return {Shape{M, H, kv_lora + rope}};
  }

 private:
  int64_t rope_start_;
  int32_t nope_dim_;
  bool has_rope_pos_;
};

// ============================================================================
// 4. Absorbed MLA Sink Softmax SDPA (Decode Split-K + Prefill TC / Generic)
// ============================================================================
class Hy4MlaSdpaCuda final : public UnaryPrimitive {
 public:
  Hy4MlaSdpaCuda(
      Stream stream,
      bool has_idx,
      int64_t slot_start,
      int32_t total_len,
      int32_t ring_cap,
      int32_t window,
      float scale,
      int32_t kv_lora)
      : UnaryPrimitive(stream),
        has_idx_(has_idx),
        slot_start_(slot_start),
        total_len_(total_len),
        ring_cap_(ring_cap),
        window_(window),
        scale_(scale),
        kv_lora_(kv_lora) {}

  void eval_cpu(const std::vector<array>&, array&) override {
    throw std::runtime_error("Hy4MlaSdpaCuda requires CUDA");
  }

  void eval_gpu(const std::vector<array>& inputs, array& out) override {
    auto& encoder = cu::get_command_encoder(stream());
    array q = cu::ensure_row_contiguous_aligned<16>(inputs[0], stream(), encoder);
    array kv_buf = cu::ensure_row_contiguous_aligned<16>(inputs[1], stream(), encoder);
    array sinks = cu::ensure_row_contiguous_aligned<4>(inputs[2], stream(), encoder);
    std::optional<array> idx_arr;
    if (has_idx_) {
      idx_arr.emplace(
          cu::ensure_row_contiguous_aligned<4>(inputs[3], stream(), encoder));
    }

    const int M = static_cast<int>(q.shape(0));
    const int H = static_cast<int>(q.shape(1));
    const int kv_row = static_cast<int>(q.shape(2));
    const int rope = kv_row - kv_lora_;
    const int cap = static_cast<int>(kv_buf.shape(0));
    const int kmax = has_idx_ ? static_cast<int>(idx_arr->shape(1)) : 0;

    out.set_data(cu::malloc_async(out.nbytes(), encoder));

    const bool is_512_64 = (kv_lora_ == 512 && rope == 64);

    if (M <= 16) {
      // Decode / few-token Split-K path
      const int max_keys = has_idx_
          ? kmax
          : ((window_ > 0) ? std::min(window_, total_len_) : total_len_);
      const int sm_count = device_sm_count(encoder.device().cuda_device());
      const int head_blocks = is_512_64 ? ((H + 15) / 16) : H;
      const int base_ctas = std::max(1, M * head_blocks);
      int num_splits = std::max(1, (sm_count * 2 + base_ctas - 1) / base_ctas);
      const int max_useful_splits = std::max(1, (max_keys + 31) / 32);
      num_splits = std::min(num_splits, max_useful_splits);
      const int split_cap = (max_keys <= 512) ? 8 : 24;
      num_splits = std::min(num_splits, split_cap);
      if (num_splits < 1) num_splits = 1;

      array partial_o = alloc_temp({M, H, num_splits, kv_lora_}, float32, encoder);
      array partial_m = alloc_temp({M, H, num_splits}, float32, encoder);
      array partial_l = alloc_temp({M, H, num_splits}, float32, encoder);

      encoder.set_input_array(q);
      encoder.set_input_array(kv_buf);
      if (idx_arr) encoder.set_input_array(*idx_arr);
      encoder.set_output_array(partial_o);
      encoder.set_output_array(partial_m);
      encoder.set_output_array(partial_l);

      if (is_512_64) {
        auto fn_sp = cu::jit_kernel(
            encoder.device(), hy4_mla_few_source,
            has_idx_ ? "hy4_mla_few_split_512_64<true, false>"
                     : "hy4_mla_few_split_512_64<false, false>");
        cu::KernelArgs sargs;
        sargs.append(q);
        sargs.append(kv_buf);
        sargs.append<CUdeviceptr>(0);
        if (idx_arr) sargs.append(*idx_arr);
        else sargs.append<CUdeviceptr>(0);
        sargs.append(partial_o);
        sargs.append(partial_m);
        sargs.append(partial_l);
        sargs.append<int32_t>(M);
        sargs.append<int32_t>(H);
        sargs.append<int32_t>(cap);
        sargs.append<int32_t>(kmax);
        sargs.append<int64_t>(slot_start_);
        sargs.append<int32_t>(total_len_);
        sargs.append<int32_t>(ring_cap_);
        sargs.append<int32_t>(window_);
        sargs.append<float>(scale_);
        sargs.append<int32_t>(num_splits);
        encoder.add_kernel_node_raw(
            fn_sp, dim3(num_splits, (H + 15) / 16, M), dim3(32, 8, 1), {}, 0,
            sargs.args());
      } else {
        auto fn_sp = cu::jit_kernel(
            encoder.device(), hy4_mla_few_source,
            has_idx_ ? "hy4_mla_few_split_generic<true, false>"
                     : "hy4_mla_few_split_generic<false, false>");
        const int smem_bytes = kv_lora_ * static_cast<int>(sizeof(float));
        ensure_dynamic_smem(fn_sp, smem_bytes);
        cu::KernelArgs sargs;
        sargs.append(q);
        sargs.append(kv_buf);
        sargs.append<CUdeviceptr>(0);
        if (idx_arr) sargs.append(*idx_arr);
        else sargs.append<CUdeviceptr>(0);
        sargs.append(partial_o);
        sargs.append(partial_m);
        sargs.append(partial_l);
        sargs.append<int32_t>(M);
        sargs.append<int32_t>(H);
        sargs.append<int32_t>(kv_lora_);
        sargs.append<int32_t>(kv_row);
        sargs.append<int32_t>(cap);
        sargs.append<int32_t>(kmax);
        sargs.append<int64_t>(slot_start_);
        sargs.append<int32_t>(total_len_);
        sargs.append<int32_t>(ring_cap_);
        sargs.append<int32_t>(window_);
        sargs.append<float>(scale_);
        sargs.append<int32_t>(num_splits);
        encoder.add_kernel_node_raw(
            fn_sp, dim3(num_splits, H, M), dim3(32, 1, 1), {}, smem_bytes,
            sargs.args());
      }

      encoder.set_input_array(partial_o);
      encoder.set_input_array(partial_m);
      encoder.set_input_array(partial_l);
      encoder.set_input_array(sinks);
      encoder.set_output_array(out);
      auto fn_red = cu::jit_kernel(
          encoder.device(), hy4_mla_few_source, "hy4_mla_few_reduce");
      cu::KernelArgs rargs;
      rargs.append(partial_o);
      rargs.append(partial_m);
      rargs.append(partial_l);
      rargs.append(sinks);
      rargs.append(out);
      rargs.append<int32_t>(M);
      rargs.append<int32_t>(H);
      rargs.append<int32_t>(kv_lora_);
      rargs.append<int32_t>(num_splits);
      encoder.add_kernel_node_raw(
          fn_red, dim3(H, M, 1), dim3(256, 1, 1), {}, 0, rargs.args());
      return;
    }

    // Prefill path (M >= 17)
    encoder.set_input_array(q);
    encoder.set_input_array(kv_buf);
    encoder.set_input_array(sinks);
    if (idx_arr) encoder.set_input_array(*idx_arr);
    encoder.set_output_array(out);

    if (is_512_64) {
      if (has_idx_) {
        auto fn_pre = cu::jit_kernel(
            encoder.device(), hy4_mla_prefill_source,
            "hy4_mla_prefill_tc_512_64<true, false>");
        cu::KernelArgs args;
        args.append(q);
        args.append(kv_buf);
        args.append<CUdeviceptr>(0);
        args.append(sinks);
        args.append(*idx_arr);
        args.append(out);
        args.append<int32_t>(M);
        args.append<int32_t>(H);
        args.append<int32_t>(cap);
        args.append<int32_t>(kmax);
        args.append<int64_t>(slot_start_);
        args.append<int32_t>(total_len_);
        args.append<int32_t>(ring_cap_);
        args.append<int32_t>(window_);
        args.append<float>(scale_);
        encoder.add_kernel_node_raw(
            fn_pre, dim3((H + 15) / 16, M, 1), dim3(32, 8, 1), {}, 0, args.args());
      } else {
        auto fn_pre = cu::jit_kernel(
            encoder.device(), hy4_mla_prefill_source,
            "hy4_mla_prefill_swa_q16_512_64");
        cu::KernelArgs args;
        args.append(q);
        args.append(kv_buf);
        args.append(sinks);
        args.append(out);
        args.append<int32_t>(M);
        args.append<int32_t>(H);
        args.append<int32_t>(cap);
        args.append<int64_t>(slot_start_);
        args.append<int32_t>(total_len_);
        args.append<int32_t>(ring_cap_);
        args.append<int32_t>(window_);
        args.append<float>(scale_);
        encoder.add_kernel_node_raw(
            fn_pre, dim3(H, (M + 15) / 16, 1), dim3(32, 8, 1), {}, 0, args.args());
      }
    } else {
      auto fn_pre = cu::jit_kernel(
          encoder.device(), hy4_mla_prefill_source,
          has_idx_ ? "hy4_mla_prefill_generic<true, false>"
                   : "hy4_mla_prefill_generic<false, false>");
      const int smem_bytes = kv_lora_ * static_cast<int>(sizeof(float));
      ensure_dynamic_smem(fn_pre, smem_bytes);
      cu::KernelArgs args;
      args.append(q);
      args.append(kv_buf);
      args.append<CUdeviceptr>(0);
      args.append(sinks);
      if (idx_arr) args.append(*idx_arr);
      else args.append<CUdeviceptr>(0);
      args.append(out);
      args.append<int32_t>(M);
      args.append<int32_t>(H);
      args.append<int32_t>(kv_lora_);
      args.append<int32_t>(kv_row);
      args.append<int32_t>(cap);
      args.append<int32_t>(kmax);
      args.append<int64_t>(slot_start_);
      args.append<int32_t>(total_len_);
      args.append<int32_t>(ring_cap_);
      args.append<int32_t>(window_);
      args.append<float>(scale_);
      encoder.add_kernel_node_raw(
          fn_pre, dim3(H, M, 1), dim3(32, 1, 1), {}, smem_bytes, args.args());
    }
  }

  DEFINE_NAME(Hy4MlaSdpaCuda)
  bool is_equivalent(const Primitive& other) const override {
    const auto* rhs = dynamic_cast<const Hy4MlaSdpaCuda*>(&other);
    return rhs && rhs->has_idx_ == has_idx_ && rhs->slot_start_ == slot_start_ &&
        rhs->total_len_ == total_len_ && rhs->ring_cap_ == ring_cap_ &&
        rhs->window_ == window_ && rhs->scale_ == scale_ &&
        rhs->kv_lora_ == kv_lora_;
  }
  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    return {Shape{inputs[0].shape(0), inputs[0].shape(1), kv_lora_}};
  }

 private:
  bool has_idx_;
  int64_t slot_start_;
  int32_t total_len_;
  int32_t ring_cap_;
  int32_t window_;
  float scale_;
  int32_t kv_lora_;
};

// ============================================================================
// 5. Paged Split-Plane Absorbed MLA Sink Softmax SDPA
// ============================================================================
class Hy4MlaSdpaPagedCuda final : public UnaryPrimitive {
 public:
  Hy4MlaSdpaPagedCuda(Stream stream, float scale, int32_t kv_lora)
      : UnaryPrimitive(stream), scale_(scale), kv_lora_(kv_lora) {}

  void eval_cpu(const std::vector<array>&, array&) override {
    throw std::runtime_error("Hy4MlaSdpaPagedCuda requires CUDA");
  }

  void eval_gpu(const std::vector<array>& inputs, array& out) override {
    auto& encoder = cu::get_command_encoder(stream());
    array q = cu::ensure_row_contiguous_aligned<16>(inputs[0], stream(), encoder);
    const int M = static_cast<int>(q.shape(0));
    const int H = static_cast<int>(q.shape(1));
    const int kv_row = static_cast<int>(q.shape(2));
    const int rope = kv_row - kv_lora_;
    const int half = kv_row / 2;
    const bool is_512_64 = (kv_lora_ == 512 && rope == 64);

    array k0_pool = is_512_64
        ? cu::ensure_row_contiguous_aligned<16>(inputs[1], stream(), encoder)
        : cu::ensure_row_contiguous_aligned<2>(inputs[1], stream(), encoder);
    array k1_pool = is_512_64
        ? cu::ensure_row_contiguous_aligned<16>(inputs[2], stream(), encoder)
        : cu::ensure_row_contiguous_aligned<2>(inputs[2], stream(), encoder);
    array sinks = cu::ensure_row_contiguous_aligned<4>(inputs[3], stream(), encoder);
    array slots = cu::ensure_row_contiguous_aligned<4>(inputs[4], stream(), encoder);

    // WAR safety: record pool read before dispatching so a subsequent in-place
    // pool write commits the graph first.
    mlx_node::inkling2_cuda::record_kv_pool_read(
        encoder, inputs[1], inputs[2], nullptr, nullptr);
    if (k0_pool.buffer().ptr() != inputs[1].buffer().ptr() ||
        k1_pool.buffer().ptr() != inputs[2].buffer().ptr()) {
      mlx_node::inkling2_cuda::record_kv_pool_read(
          encoder, k0_pool, k1_pool, nullptr, nullptr);
    }

    const int cap = static_cast<int>(static_cast<int64_t>(k0_pool.size()) / half);
    const int kmax = static_cast<int>(slots.shape(1));

    out.set_data(cu::malloc_async(out.nbytes(), encoder));

    if (M <= 16) {
      // Decode / few-token Split-K path
      const int max_keys = kmax;
      const int sm_count = device_sm_count(encoder.device().cuda_device());
      const int head_blocks = is_512_64 ? ((H + 15) / 16) : H;
      const int base_ctas = std::max(1, M * head_blocks);
      int num_splits = std::max(1, (sm_count * 2 + base_ctas - 1) / base_ctas);
      const int max_useful_splits = std::max(1, (max_keys + 31) / 32);
      num_splits = std::min(num_splits, max_useful_splits);
      const int split_cap = (max_keys <= 512) ? 8 : 24;
      num_splits = std::min(num_splits, split_cap);
      if (num_splits < 1) num_splits = 1;

      array partial_o = alloc_temp({M, H, num_splits, kv_lora_}, float32, encoder);
      array partial_m = alloc_temp({M, H, num_splits}, float32, encoder);
      array partial_l = alloc_temp({M, H, num_splits}, float32, encoder);

      encoder.set_input_array(q);
      encoder.set_input_array(k0_pool);
      encoder.set_input_array(k1_pool);
      encoder.set_input_array(slots);
      encoder.set_output_array(partial_o);
      encoder.set_output_array(partial_m);
      encoder.set_output_array(partial_l);

      if (is_512_64) {
        auto fn_sp = cu::jit_kernel(
            encoder.device(), hy4_mla_few_source,
            "hy4_mla_few_split_512_64<true, true>");
        cu::KernelArgs sargs;
        sargs.append(q);
        sargs.append(k0_pool);
        sargs.append(k1_pool);
        sargs.append(slots);
        sargs.append(partial_o);
        sargs.append(partial_m);
        sargs.append(partial_l);
        sargs.append<int32_t>(M);
        sargs.append<int32_t>(H);
        sargs.append<int32_t>(cap);
        sargs.append<int32_t>(kmax);
        sargs.append<int64_t>(0);
        sargs.append<int32_t>(0);
        sargs.append<int32_t>(0);
        sargs.append<int32_t>(0);
        sargs.append<float>(scale_);
        sargs.append<int32_t>(num_splits);
        encoder.add_kernel_node_raw(
            fn_sp, dim3(num_splits, (H + 15) / 16, M), dim3(32, 8, 1), {}, 0,
            sargs.args());
      } else {
        auto fn_sp = cu::jit_kernel(
            encoder.device(), hy4_mla_few_source,
            "hy4_mla_few_split_generic<true, true>");
        const int smem_bytes = kv_lora_ * static_cast<int>(sizeof(float));
        ensure_dynamic_smem(fn_sp, smem_bytes);
        cu::KernelArgs sargs;
        sargs.append(q);
        sargs.append(k0_pool);
        sargs.append(k1_pool);
        sargs.append(slots);
        sargs.append(partial_o);
        sargs.append(partial_m);
        sargs.append(partial_l);
        sargs.append<int32_t>(M);
        sargs.append<int32_t>(H);
        sargs.append<int32_t>(kv_lora_);
        sargs.append<int32_t>(kv_row);
        sargs.append<int32_t>(cap);
        sargs.append<int32_t>(kmax);
        sargs.append<int64_t>(0);
        sargs.append<int32_t>(0);
        sargs.append<int32_t>(0);
        sargs.append<int32_t>(0);
        sargs.append<float>(scale_);
        sargs.append<int32_t>(num_splits);
        encoder.add_kernel_node_raw(
            fn_sp, dim3(num_splits, H, M), dim3(32, 1, 1), {}, smem_bytes,
            sargs.args());
      }

      encoder.set_input_array(partial_o);
      encoder.set_input_array(partial_m);
      encoder.set_input_array(partial_l);
      encoder.set_input_array(sinks);
      encoder.set_output_array(out);
      auto fn_red = cu::jit_kernel(
          encoder.device(), hy4_mla_few_source, "hy4_mla_few_reduce");
      cu::KernelArgs rargs;
      rargs.append(partial_o);
      rargs.append(partial_m);
      rargs.append(partial_l);
      rargs.append(sinks);
      rargs.append(out);
      rargs.append<int32_t>(M);
      rargs.append<int32_t>(H);
      rargs.append<int32_t>(kv_lora_);
      rargs.append<int32_t>(num_splits);
      encoder.add_kernel_node_raw(
          fn_red, dim3(H, M, 1), dim3(256, 1, 1), {}, 0, rargs.args());
      return;
    }

    // Prefill path (M >= 17)
    encoder.set_input_array(q);
    encoder.set_input_array(k0_pool);
    encoder.set_input_array(k1_pool);
    encoder.set_input_array(sinks);
    encoder.set_input_array(slots);
    encoder.set_output_array(out);

    if (is_512_64) {
      auto fn_pre = cu::jit_kernel(
          encoder.device(), hy4_mla_prefill_source,
          "hy4_mla_prefill_tc_512_64<true, true>");
      cu::KernelArgs args;
      args.append(q);
      args.append(k0_pool);
      args.append(k1_pool);
      args.append(sinks);
      args.append(slots);
      args.append(out);
      args.append<int32_t>(M);
      args.append<int32_t>(H);
      args.append<int32_t>(cap);
      args.append<int32_t>(kmax);
      args.append<int64_t>(0);
      args.append<int32_t>(0);
      args.append<int32_t>(0);
      args.append<int32_t>(0);
      args.append<float>(scale_);
      encoder.add_kernel_node_raw(
          fn_pre, dim3((H + 15) / 16, M, 1), dim3(32, 8, 1), {}, 0, args.args());
    } else {
      auto fn_pre = cu::jit_kernel(
          encoder.device(), hy4_mla_prefill_source,
          "hy4_mla_prefill_generic<true, true>");
      const int smem_bytes = kv_lora_ * static_cast<int>(sizeof(float));
      ensure_dynamic_smem(fn_pre, smem_bytes);
      cu::KernelArgs args;
      args.append(q);
      args.append(k0_pool);
      args.append(k1_pool);
      args.append(sinks);
      args.append(slots);
      args.append(out);
      args.append<int32_t>(M);
      args.append<int32_t>(H);
      args.append<int32_t>(kv_lora_);
      args.append<int32_t>(kv_row);
      args.append<int32_t>(cap);
      args.append<int32_t>(kmax);
      args.append<int64_t>(0);
      args.append<int32_t>(0);
      args.append<int32_t>(0);
      args.append<int32_t>(0);
      args.append<float>(scale_);
      encoder.add_kernel_node_raw(
          fn_pre, dim3(H, M, 1), dim3(32, 1, 1), {}, smem_bytes, args.args());
    }
  }

  DEFINE_NAME(Hy4MlaSdpaPagedCuda)
  bool is_equivalent(const Primitive& other) const override {
    const auto* rhs = dynamic_cast<const Hy4MlaSdpaPagedCuda*>(&other);
    return rhs && rhs->scale_ == scale_ && rhs->kv_lora_ == kv_lora_;
  }
  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    return {Shape{inputs[0].shape(0), inputs[0].shape(1), kv_lora_}};
  }

 private:
  float scale_;
  int32_t kv_lora_;
};

// ============================================================================
// 6. DFly2 Fused MLA Prep (q_a_norm + kv_a_norm + GPT-J RoPE -> bf16 qr, f16 blk_kv)
// ============================================================================
class Hy4Dfly2MlaPrepQKvCuda final : public Primitive {
 public:
  Hy4Dfly2MlaPrepQKvCuda(
      Stream stream,
      int32_t q_lora,
      int32_t kv_lora,
      int32_t rope_dim,
      float norm_eps)
      : Primitive(stream),
        q_lora_(q_lora),
        kv_lora_(kv_lora),
        rope_dim_(rope_dim),
        norm_eps_(norm_eps) {}

  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error("Hy4Dfly2MlaPrepQKvCuda requires CUDA");
  }

  void eval_gpu(
      const std::vector<array>& inputs, std::vector<array>& outputs) override {
    auto& encoder = cu::get_command_encoder(stream());
    const bool has_q = (q_lora_ > 0);
    size_t idx = 0;

    array q_a_kv = inputs[idx++];
    int64_t in_stride = 0;
    if (q_a_kv.ndim() == 2 && q_a_kv.strides(1) == 1 &&
        (q_a_kv.shape(0) == 1 || q_a_kv.strides(0) >= 0)) {
      in_stride = (q_a_kv.shape(0) == 1) ? q_a_kv.shape(1) : q_a_kv.strides(0);
    } else {
      q_a_kv = cu::ensure_row_contiguous_aligned<16>(q_a_kv, stream(), encoder);
      in_stride = q_a_kv.shape(1);
    }

    std::optional<array> q_a_norm;
    if (has_q) {
      q_a_norm.emplace(
          cu::ensure_row_contiguous_aligned<4>(inputs[idx++], stream(), encoder));
    }
    array kv_a_norm =
        cu::ensure_row_contiguous_aligned<4>(inputs[idx++], stream(), encoder);
    array inv_freq =
        cu::ensure_row_contiguous_aligned<4>(inputs[idx++], stream(), encoder);
    array rope_pos =
        cu::ensure_row_contiguous_aligned<8>(inputs[idx++], stream(), encoder);

    const int M = static_cast<int>(q_a_kv.shape(0));
    const int half_rope = rope_dim_ / 2;

    array& out_qr = outputs[0];
    array& out_blk_kv = outputs[1];
    out_qr.set_data(cu::malloc_async(out_qr.nbytes(), encoder));
    out_blk_kv.set_data(cu::malloc_async(out_blk_kv.nbytes(), encoder));

    encoder.set_input_array(q_a_kv);
    if (q_a_norm) encoder.set_input_array(*q_a_norm);
    encoder.set_input_array(kv_a_norm);
    encoder.set_input_array(inv_freq);
    encoder.set_input_array(rope_pos);
    encoder.set_output_array(out_qr);
    encoder.set_output_array(out_blk_kv);

    cu::KernelArgs args;
    args.append(q_a_kv);
    if (q_a_norm) {
      args.append(*q_a_norm);
    } else {
      args.append<CUdeviceptr>(0);
    }
    args.append(kv_a_norm);
    args.append(inv_freq);
    args.append(rope_pos);
    args.append(out_qr);
    args.append(out_blk_kv);
    args.append<int32_t>(M);
    args.append<int32_t>(q_lora_);
    args.append<int32_t>(kv_lora_);
    args.append<int32_t>(half_rope);
    args.append<int64_t>(in_stride);
    args.append<float>(norm_eps_);

    auto fn = cu::jit_kernel(
        encoder.device(), hy4_dfly2_source,
        has_q ? "hy4_dfly2_mla_prep_q_kv_cuda<true>"
              : "hy4_dfly2_mla_prep_q_kv_cuda<false>");
    encoder.add_kernel_node_raw(
        fn, dim3(M, 1, 1), dim3(256, 1, 1), {}, 0, args.args());
  }

  DEFINE_NAME(Hy4Dfly2MlaPrepQKvCuda)
  bool is_equivalent(const Primitive& other) const override {
    const auto* rhs = dynamic_cast<const Hy4Dfly2MlaPrepQKvCuda*>(&other);
    return rhs && rhs->q_lora_ == q_lora_ && rhs->kv_lora_ == kv_lora_ &&
        rhs->rope_dim_ == rope_dim_ && rhs->norm_eps_ == norm_eps_;
  }
  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    const int M = static_cast<int>(inputs[0].shape(0));
    return {
        Shape{M, std::max(q_lora_, 1)},
        Shape{M, kv_lora_ + rope_dim_},
    };
  }

 private:
  int32_t q_lora_;
  int32_t kv_lora_;
  int32_t rope_dim_;
  float norm_eps_;
};

// ============================================================================
// 7. DFly2 Batched N-Lane Dual-Source Split-K BF16 TC MLA Attention
// ============================================================================
class Hy4Dfly2MlaAttnCuda final : public UnaryPrimitive {
 public:
  Hy4Dfly2MlaAttnCuda(
      Stream stream,
      int32_t n_lanes,
      int32_t block_size,
      bool has_target,
      bool is_split,
      bool causal_block,
      float scale)
      : UnaryPrimitive(stream),
        n_lanes_(n_lanes),
        block_size_(block_size),
        has_target_(has_target),
        is_split_(is_split),
        causal_block_(causal_block),
        scale_(scale) {}

  void eval_cpu(const std::vector<array>&, array&) override {
    throw std::runtime_error("Hy4Dfly2MlaAttnCuda requires CUDA");
  }

  void eval_gpu(const std::vector<array>& inputs, array& out) override {
    auto& encoder = cu::get_command_encoder(stream());
    array q = cu::ensure_row_contiguous_aligned<16>(inputs[0], stream(), encoder);
    array blk_kv = cu::ensure_row_contiguous_aligned<16>(inputs[1], stream(), encoder);
    array sinks = cu::ensure_row_contiguous_aligned<4>(inputs[2], stream(), encoder);

    const int M = n_lanes_ * block_size_;
    const int H = static_cast<int>(q.shape(1));
    constexpr int D_V = 512;

    out.set_data(cu::malloc_async(out.nbytes(), encoder));

    int num_splits = 0;
    std::optional<array> partial_o;
    std::optional<array> partial_m;
    std::optional<array> partial_l;

    if (has_target_) {
      array idx_arr = cu::ensure_row_contiguous_aligned<4>(inputs[3], stream(), encoder);
      array k0_pool = cu::ensure_row_contiguous_aligned<16>(inputs[4], stream(), encoder);
      std::optional<array> k1_pool;
      if (is_split_) {
        k1_pool.emplace(
            cu::ensure_row_contiguous_aligned<16>(inputs[5], stream(), encoder));
        mlx_node::inkling2_cuda::record_kv_pool_read(
            encoder, inputs[4], inputs[5], nullptr, nullptr);
        if (k0_pool.buffer().ptr() != inputs[4].buffer().ptr() ||
            k1_pool->buffer().ptr() != inputs[5].buffer().ptr()) {
          mlx_node::inkling2_cuda::record_kv_pool_read(
              encoder, k0_pool, *k1_pool, nullptr, nullptr);
        }
      } else {
        mlx_node::inkling2_cuda::record_kv_pool_read(
            encoder, inputs[4], inputs[4], nullptr, nullptr);
        if (k0_pool.buffer().ptr() != inputs[4].buffer().ptr()) {
          mlx_node::inkling2_cuda::record_kv_pool_read(
              encoder, k0_pool, k0_pool, nullptr, nullptr);
        }
      }

      const int cap = is_split_
          ? static_cast<int>(static_cast<int64_t>(k0_pool.size()) / 288)
          : static_cast<int>(k0_pool.shape(0));
      const int kmax = static_cast<int>(idx_arr.shape(1));

      const int sm_count = device_sm_count(encoder.device().cuda_device());
      const int head_blocks = (H + 7) / 8;
      const int base_ctas = std::max(1, n_lanes_ * head_blocks);
      num_splits = std::max(1, (sm_count * 2 + base_ctas - 1) / base_ctas);
      const int max_useful_splits = std::max(1, (kmax + 31) / 32);
      num_splits = std::min(num_splits, max_useful_splits);
      const int split_cap = (kmax <= 512) ? 8 : 24;
      num_splits = std::min(num_splits, split_cap);
      if (num_splits < 1) num_splits = 1;

      partial_o.emplace(alloc_temp({M, H, num_splits, D_V}, float32, encoder));
      partial_m.emplace(alloc_temp({M, H, num_splits}, float32, encoder));
      partial_l.emplace(alloc_temp({M, H, num_splits}, float32, encoder));

      encoder.set_input_array(q);
      encoder.set_input_array(k0_pool);
      if (k1_pool) encoder.set_input_array(*k1_pool);
      encoder.set_input_array(idx_arr);
      encoder.set_output_array(*partial_o);
      encoder.set_output_array(*partial_m);
      encoder.set_output_array(*partial_l);

      const int num_pairs = (block_size_ + 1) / 2;
      const char* kname = nullptr;
      if (is_split_) {
        switch (num_pairs) {
          case 1: kname = "hy4_dfly2_mla_split_512_64<true, 1>"; break;
          case 2: kname = "hy4_dfly2_mla_split_512_64<true, 2>"; break;
          case 3: kname = "hy4_dfly2_mla_split_512_64<true, 3>"; break;
          default: kname = "hy4_dfly2_mla_split_512_64<true, 4>"; break;
        }
      } else {
        switch (num_pairs) {
          case 1: kname = "hy4_dfly2_mla_split_512_64<false, 1>"; break;
          case 2: kname = "hy4_dfly2_mla_split_512_64<false, 2>"; break;
          case 3: kname = "hy4_dfly2_mla_split_512_64<false, 3>"; break;
          default: kname = "hy4_dfly2_mla_split_512_64<false, 4>"; break;
        }
      }
      auto fn_sp = cu::jit_kernel(encoder.device(), hy4_dfly2_source, kname);
      cu::KernelArgs sargs;
      sargs.append(q);
      sargs.append(k0_pool);
      if (k1_pool) sargs.append(*k1_pool);
      else sargs.append<CUdeviceptr>(0);
      sargs.append(idx_arr);
      sargs.append(*partial_o);
      sargs.append(*partial_m);
      sargs.append(*partial_l);
      sargs.append<int32_t>(n_lanes_);
      sargs.append<int32_t>(block_size_);
      sargs.append<int32_t>(H);
      sargs.append<int32_t>(cap);
      sargs.append<int32_t>(kmax);
      sargs.append<float>(scale_);
      sargs.append<int32_t>(num_splits);
      encoder.add_kernel_node_raw(
          fn_sp, dim3(num_splits, head_blocks, n_lanes_), dim3(32, 8, 1), {}, 0,
          sargs.args());
    }

    encoder.set_input_array(q);
    encoder.set_input_array(blk_kv);
    if (partial_o) {
      encoder.set_input_array(*partial_o);
      encoder.set_input_array(*partial_m);
      encoder.set_input_array(*partial_l);
    }
    encoder.set_input_array(sinks);
    encoder.set_output_array(out);

    auto fn_red = cu::jit_kernel(
        encoder.device(), hy4_dfly2_source, "hy4_dfly2_mla_reduce");
    cu::KernelArgs rargs;
    rargs.append(q);
    rargs.append(blk_kv);
    if (partial_o) {
      rargs.append(*partial_o);
      rargs.append(*partial_m);
      rargs.append(*partial_l);
    } else {
      rargs.append<CUdeviceptr>(0);
      rargs.append<CUdeviceptr>(0);
      rargs.append<CUdeviceptr>(0);
    }
    rargs.append(sinks);
    rargs.append(out);
    rargs.append<int32_t>(M);
    rargs.append<int32_t>(block_size_);
    rargs.append<int32_t>(H);
    rargs.append<int32_t>(num_splits);
    rargs.append<int32_t>(causal_block_ ? 1 : 0);
    rargs.append<float>(scale_);
    encoder.add_kernel_node_raw(
        fn_red, dim3(H, M, 1), dim3(256, 1, 1), {}, 0, rargs.args());
  }

  DEFINE_NAME(Hy4Dfly2MlaAttnCuda)
  bool is_equivalent(const Primitive& other) const override {
    const auto* rhs = dynamic_cast<const Hy4Dfly2MlaAttnCuda*>(&other);
    return rhs && rhs->n_lanes_ == n_lanes_ && rhs->block_size_ == block_size_ &&
        rhs->has_target_ == has_target_ && rhs->is_split_ == is_split_ &&
        rhs->causal_block_ == causal_block_ && rhs->scale_ == scale_;
  }
  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    return {Shape{n_lanes_ * block_size_, static_cast<int>(inputs[0].shape(1)), 512}};
  }

 private:
  int32_t n_lanes_;
  int32_t block_size_;
  bool has_target_;
  bool is_split_;
  bool causal_block_;
  float scale_;
};

// ============================================================================
// 8. DFly2 Fused AttentiveCorrection Context + Causal Gated Block Attention
// ============================================================================
class Hy4Dfly2AcorrAttendCuda final : public UnaryPrimitive {
 public:
  Hy4Dfly2AcorrAttendCuda(
      Stream stream,
      int32_t n_lanes,
      int32_t s_len,
      bool has_target,
      bool is_split,
      float scale)
      : UnaryPrimitive(stream),
        n_lanes_(n_lanes),
        s_len_(s_len),
        has_target_(has_target),
        is_split_(is_split),
        scale_(scale) {}

  void eval_cpu(const std::vector<array>&, array&) override {
    throw std::runtime_error("Hy4Dfly2AcorrAttendCuda requires CUDA");
  }

  void eval_gpu(const std::vector<array>& inputs, array& out) override {
    auto& encoder = cu::get_command_encoder(stream());
    array q = cu::ensure_row_contiguous_aligned<16>(inputs[0], stream(), encoder);
    array blk_kv = cu::ensure_row_contiguous_aligned<16>(inputs[1], stream(), encoder);
    array gate_lin = cu::ensure_row_contiguous_aligned<4>(inputs[2], stream(), encoder);
    array gate_bias = cu::ensure_row_contiguous_aligned<4>(inputs[3], stream(), encoder);
    array rel_bias = cu::ensure_row_contiguous_aligned<4>(inputs[4], stream(), encoder);
    array blk_sink = cu::ensure_row_contiguous_aligned<4>(inputs[5], stream(), encoder);

    const int H = static_cast<int>(q.shape(1));
    constexpr int D_V = 512;

    out.set_data(cu::malloc_async(out.nbytes(), encoder));

    int num_splits = 0;
    std::optional<array> ctx_sink;
    std::optional<array> partial_o;
    std::optional<array> partial_m;
    std::optional<array> partial_l;

    if (has_target_) {
      array idx_arr = cu::ensure_row_contiguous_aligned<4>(inputs[6], stream(), encoder);
      ctx_sink.emplace(
          cu::ensure_row_contiguous_aligned<4>(inputs[7], stream(), encoder));
      array k0_pool = cu::ensure_row_contiguous_aligned<16>(inputs[8], stream(), encoder);
      std::optional<array> k1_pool;
      if (is_split_) {
        k1_pool.emplace(
            cu::ensure_row_contiguous_aligned<16>(inputs[9], stream(), encoder));
        mlx_node::inkling2_cuda::record_kv_pool_read(
            encoder, inputs[8], inputs[9], nullptr, nullptr);
        if (k0_pool.buffer().ptr() != inputs[8].buffer().ptr() ||
            k1_pool->buffer().ptr() != inputs[9].buffer().ptr()) {
          mlx_node::inkling2_cuda::record_kv_pool_read(
              encoder, k0_pool, *k1_pool, nullptr, nullptr);
        }
      } else {
        mlx_node::inkling2_cuda::record_kv_pool_read(
            encoder, inputs[8], inputs[8], nullptr, nullptr);
        if (k0_pool.buffer().ptr() != inputs[8].buffer().ptr()) {
          mlx_node::inkling2_cuda::record_kv_pool_read(
              encoder, k0_pool, k0_pool, nullptr, nullptr);
        }
      }

      const int cap = is_split_
          ? static_cast<int>(static_cast<int64_t>(k0_pool.size()) / 288)
          : static_cast<int>(k0_pool.shape(0));
      const int kmax = static_cast<int>(idx_arr.shape(1));

      const int sm_count = device_sm_count(encoder.device().cuda_device());
      const int head_blocks = (H + 15) / 16;
      const int base_ctas = std::max(1, n_lanes_ * head_blocks);
      num_splits = std::max(1, (sm_count * 2 + base_ctas - 1) / base_ctas);
      const int max_useful_splits = std::max(1, (kmax + 31) / 32);
      num_splits = std::min(num_splits, max_useful_splits);
      const int split_cap = (kmax <= 512) ? 8 : 24;
      num_splits = std::min(num_splits, split_cap);
      if (num_splits < 1) num_splits = 1;

      partial_o.emplace(alloc_temp({n_lanes_, H, num_splits, D_V}, float32, encoder));
      partial_m.emplace(alloc_temp({n_lanes_, H, num_splits}, float32, encoder));
      partial_l.emplace(alloc_temp({n_lanes_, H, num_splits}, float32, encoder));

      encoder.set_input_array(q);
      encoder.set_input_array(k0_pool);
      if (k1_pool) encoder.set_input_array(*k1_pool);
      encoder.set_input_array(idx_arr);
      encoder.set_output_array(*partial_o);
      encoder.set_output_array(*partial_m);
      encoder.set_output_array(*partial_l);

      auto fn_sp = cu::jit_kernel(
          encoder.device(), hy4_mla_few_source,
          is_split_ ? "hy4_mla_few_split_512_64<true, true>"
                    : "hy4_mla_few_split_512_64<true, false>");
      cu::KernelArgs sargs;
      sargs.append(q);
      sargs.append(k0_pool);
      if (k1_pool) sargs.append(*k1_pool);
      else sargs.append<CUdeviceptr>(0);
      sargs.append(idx_arr);
      sargs.append(*partial_o);
      sargs.append(*partial_m);
      sargs.append(*partial_l);
      sargs.append<int32_t>(n_lanes_);
      sargs.append<int32_t>(H);
      sargs.append<int32_t>(cap);
      sargs.append<int32_t>(kmax);
      sargs.append<int64_t>(0);
      sargs.append<int32_t>(0);
      sargs.append<int32_t>(0);
      sargs.append<int32_t>(0);
      sargs.append<float>(scale_);
      sargs.append<int32_t>(num_splits);
      encoder.add_kernel_node_raw(
          fn_sp, dim3(num_splits, head_blocks, n_lanes_), dim3(32, 8, 1), {}, 0,
          sargs.args());
    }

    encoder.set_input_array(q);
    encoder.set_input_array(blk_kv);
    encoder.set_input_array(gate_lin);
    encoder.set_input_array(gate_bias);
    encoder.set_input_array(rel_bias);
    if (ctx_sink) encoder.set_input_array(*ctx_sink);
    encoder.set_input_array(blk_sink);
    if (partial_o) {
      encoder.set_input_array(*partial_o);
      encoder.set_input_array(*partial_m);
      encoder.set_input_array(*partial_l);
    }
    encoder.set_output_array(out);

    auto fn_merge = cu::jit_kernel(
        encoder.device(), hy4_dfly2_source, "hy4_dfly2_acorr_reduce_merge");
    cu::KernelArgs margs;
    margs.append(q);
    margs.append(blk_kv);
    margs.append(gate_lin);
    margs.append(gate_bias);
    margs.append(rel_bias);
    if (ctx_sink) margs.append(*ctx_sink);
    else margs.append<CUdeviceptr>(0);
    margs.append(blk_sink);
    if (partial_o) {
      margs.append(*partial_o);
      margs.append(*partial_m);
      margs.append(*partial_l);
    } else {
      margs.append<CUdeviceptr>(0);
      margs.append<CUdeviceptr>(0);
      margs.append<CUdeviceptr>(0);
    }
    margs.append(out);
    margs.append<int32_t>(n_lanes_);
    margs.append<int32_t>(H);
    margs.append<int32_t>(s_len_);
    margs.append<int32_t>(num_splits);
    margs.append<float>(scale_);
    encoder.add_kernel_node_raw(
        fn_merge, dim3(H, n_lanes_, 1), dim3(256, 1, 1), {}, 0, margs.args());
  }

  DEFINE_NAME(Hy4Dfly2AcorrAttendCuda)
  bool is_equivalent(const Primitive& other) const override {
    const auto* rhs = dynamic_cast<const Hy4Dfly2AcorrAttendCuda*>(&other);
    return rhs && rhs->n_lanes_ == n_lanes_ && rhs->s_len_ == s_len_ &&
        rhs->has_target_ == has_target_ && rhs->is_split_ == is_split_ &&
        rhs->scale_ == scale_;
  }
  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    return {Shape{n_lanes_, static_cast<int>(inputs[0].shape(1)), 512}};
  }

 private:
  int32_t n_lanes_;
  int32_t s_len_;
  bool has_target_;
  bool is_split_;
  float scale_;
};

}  // namespace
}  // namespace mlx::core::hy4_ops

extern "C" mlx_array* mlx_hy4_ring_write_cuda(
    mlx_array* buf_h,
    mlx_array* rows_h,
    int64_t start_pos,
    int32_t ring_cap,
    bool force_in_place) {
  try {
    using namespace mlx::core;
    using namespace mlx::core::hy4_ops;
    if (!buf_h || !rows_h || start_pos < 0 ||
        default_device() != Device::gpu ||
        cu::device(Device::gpu).compute_capability_major() < 8) {
      return nullptr;
    }
    const auto& buf = *reinterpret_cast<array*>(buf_h);
    const auto& rows = *reinterpret_cast<array*>(rows_h);
    if ((buf.dtype() != float16 && buf.dtype() != float32 && buf.dtype() != bfloat16) ||
        rows.dtype() != buf.dtype() || buf.ndim() != 2 || rows.ndim() != 2 ||
        !buf.flags().row_contiguous) {
      return nullptr;
    }
    const int64_t cap = buf.shape(0);
    const int64_t cols = buf.shape(1);
    const int64_t M = rows.shape(0);
    if (M < 1 || M > 65535 || cols < 1 || rows.shape(1) != cols) {
      return nullptr;
    }
    if (ring_cap > 0) {
      if (ring_cap > cap) return nullptr;
    } else {
      if (start_pos + M > cap) return nullptr;
    }
    auto res = array(
        buf.shape(), buf.dtype(),
        std::make_shared<Hy4RingWriteCuda>(
            default_stream(Device::gpu), start_pos, ring_cap, force_in_place),
        {buf, rows});
    return reinterpret_cast<mlx_array*>(new array(std::move(res)));
  } catch (const std::exception& e) {
    std::fprintf(stderr, "mlx_hy4_ring_write_cuda: %s\n", e.what());
    return nullptr;
  }
}

extern "C" bool mlx_hy4_mla_prep_kv_store_cuda(
    mlx_array* q_a_opt_h,
    mlx_array* kv_a_h,
    mlx_array* q_a_norm_opt_h,
    mlx_array* kv_a_norm_h,
    mlx_array* inv_freq_h,
    mlx_array* kv_buf_h,
    int64_t slot_start,
    int64_t rope_start,
    int32_t ring_cap,
    float norm_eps,
    mlx_array** out_qr,
    mlx_array** out_kv_buf) {
  if (out_qr) *out_qr = nullptr;
  if (out_kv_buf) *out_kv_buf = nullptr;
  try {
    using namespace mlx::core;
    using namespace mlx::core::hy4_ops;
    const bool has_q = (q_a_opt_h != nullptr);
    if (!kv_a_h || !kv_a_norm_h || !inv_freq_h || !kv_buf_h || !out_kv_buf ||
        (has_q && (!q_a_norm_opt_h || !out_qr)) ||
        (!has_q && q_a_norm_opt_h != nullptr) ||
        slot_start < 0 || rope_start < 0 ||
        default_device() != Device::gpu ||
        cu::device(Device::gpu).compute_capability_major() < 8) {
      return false;
    }
    const auto& kv_a = *reinterpret_cast<array*>(kv_a_h);
    const auto& kv_a_norm = *reinterpret_cast<array*>(kv_a_norm_h);
    const auto& inv_freq = *reinterpret_cast<array*>(inv_freq_h);
    const auto& kv_buf = *reinterpret_cast<array*>(kv_buf_h);
    if (kv_a.dtype() != bfloat16 || kv_a_norm.dtype() != float32 ||
        inv_freq.dtype() != float32 || kv_buf.dtype() != float16 ||
        kv_a.ndim() != 2 || kv_a_norm.ndim() != 1 || inv_freq.ndim() != 1 ||
        kv_buf.ndim() != 2 || !kv_buf.flags().row_contiguous) {
      return false;
    }
    const int64_t M = kv_a.shape(0);
    const int64_t kv_row = kv_a.shape(1);
    const int64_t kv_lora = kv_a_norm.shape(0);
    const int64_t half_rope = inv_freq.shape(0);
    const int64_t cap = kv_buf.shape(0);
    if (M < 1 || M > 65535 || kv_lora < 1 || half_rope < 1 ||
        kv_row != kv_lora + half_rope * 2 || kv_buf.shape(1) != kv_row) {
      return false;
    }
    if (ring_cap > 0) {
      if (ring_cap > cap) return false;
    } else {
      if (slot_start + M > cap) return false;
    }

    std::vector<array> inputs;
    inputs.reserve(6);
    if (has_q) {
      const auto& q_a = *reinterpret_cast<array*>(q_a_opt_h);
      const auto& q_a_norm = *reinterpret_cast<array*>(q_a_norm_opt_h);
      if (q_a.dtype() != bfloat16 || q_a_norm.dtype() != float32 ||
          q_a.ndim() != 2 || q_a_norm.ndim() != 1 ||
          q_a.shape(0) != M || q_a.shape(1) < 1 ||
          q_a_norm.shape(0) != q_a.shape(1)) {
        return false;
      }
      inputs.push_back(q_a);
      inputs.push_back(kv_a);
      inputs.push_back(q_a_norm);
      inputs.push_back(kv_a_norm);
      inputs.push_back(inv_freq);
      inputs.push_back(kv_buf);
      auto results = array::make_arrays(
          {q_a.shape(), kv_buf.shape()}, {bfloat16, float16},
          std::make_shared<Hy4MlaPrepKvStoreCuda>(
              default_stream(Device::gpu), true,
              slot_start, rope_start, ring_cap, norm_eps),
          std::move(inputs));
      *out_qr = reinterpret_cast<mlx_array*>(new array(std::move(results[0])));
      *out_kv_buf = reinterpret_cast<mlx_array*>(new array(std::move(results[1])));
    } else {
      inputs.push_back(kv_a);
      inputs.push_back(kv_a_norm);
      inputs.push_back(inv_freq);
      inputs.push_back(kv_buf);
      auto res = array(
          kv_buf.shape(), float16,
          std::make_shared<Hy4MlaPrepKvStoreCuda>(
              default_stream(Device::gpu), false,
              slot_start, rope_start, ring_cap, norm_eps),
          std::move(inputs));
      *out_kv_buf = reinterpret_cast<mlx_array*>(new array(std::move(res)));
    }
    return true;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "mlx_hy4_mla_prep_kv_store_cuda: %s\n", e.what());
    return false;
  }
}

extern "C" bool mlx_hy4_mla_prep_kv_store_paged_cuda(
    mlx_array* q_a_opt_h,
    mlx_array* kv_a_h,
    mlx_array* q_a_norm_opt_h,
    mlx_array* kv_a_norm_h,
    mlx_array* inv_freq_h,
    mlx_array* k_pool_h,
    mlx_array* v_pool_h,
    mlx_array* slot_mapping_h,
    mlx_array* rope_pos_h,
    float norm_eps,
    mlx_array** out_qr,
    mlx_array** out_k_pool,
    mlx_array** out_v_pool) {
  if (out_qr) *out_qr = nullptr;
  if (out_k_pool) *out_k_pool = nullptr;
  if (out_v_pool) *out_v_pool = nullptr;
  try {
    using namespace mlx::core;
    using namespace mlx::core::hy4_ops;
    const bool has_q = (q_a_opt_h != nullptr);
    if (!kv_a_h || !kv_a_norm_h || !inv_freq_h || !k_pool_h || !v_pool_h ||
        !slot_mapping_h || !rope_pos_h || !out_k_pool || !out_v_pool ||
        (has_q && (!q_a_norm_opt_h || !out_qr)) ||
        (!has_q && q_a_norm_opt_h != nullptr) ||
        default_device() != Device::gpu ||
        cu::device(Device::gpu).compute_capability_major() < 8) {
      return false;
    }
    const auto& kv_a = *reinterpret_cast<array*>(kv_a_h);
    const auto& kv_a_norm = *reinterpret_cast<array*>(kv_a_norm_h);
    const auto& inv_freq = *reinterpret_cast<array*>(inv_freq_h);
    const auto& k_pool = *reinterpret_cast<array*>(k_pool_h);
    const auto& v_pool = *reinterpret_cast<array*>(v_pool_h);
    const auto& slot_mapping = *reinterpret_cast<array*>(slot_mapping_h);
    const auto& rope_pos = *reinterpret_cast<array*>(rope_pos_h);
    if (kv_a.dtype() != bfloat16 || kv_a_norm.dtype() != float32 ||
        inv_freq.dtype() != float32 || slot_mapping.dtype() != int64 ||
        rope_pos.dtype() != int64 || kv_a.ndim() != 2 ||
        kv_a_norm.ndim() != 1 || inv_freq.ndim() != 1 ||
        slot_mapping.ndim() != 1 || rope_pos.ndim() != 1) {
      return false;
    }
    const int64_t M = kv_a.shape(0);
    const int64_t kv_row = kv_a.shape(1);
    const int64_t kv_lora = kv_a_norm.shape(0);
    const int64_t half_rope = inv_freq.shape(0);
    if (M < 1 || M > 65535 || kv_lora < 1 || half_rope < 1 ||
        (kv_row & 1) != 0 || kv_row != kv_lora + half_rope * 2 ||
        slot_mapping.shape(0) != M || rope_pos.shape(0) != M) {
      return false;
    }
    const int64_t half = kv_row / 2;
    int64_t cap = 0;
    if (!validate_split_kv_pools(k_pool, v_pool, half, cap)) {
      return false;
    }

    std::vector<array> inputs;
    inputs.reserve(9);
    if (has_q) {
      const auto& q_a = *reinterpret_cast<array*>(q_a_opt_h);
      const auto& q_a_norm = *reinterpret_cast<array*>(q_a_norm_opt_h);
      if (q_a.dtype() != bfloat16 || q_a_norm.dtype() != float32 ||
          q_a.ndim() != 2 || q_a_norm.ndim() != 1 ||
          q_a.shape(0) != M || q_a.shape(1) < 1 ||
          q_a_norm.shape(0) != q_a.shape(1)) {
        return false;
      }
      inputs.push_back(q_a);
      inputs.push_back(kv_a);
      inputs.push_back(q_a_norm);
      inputs.push_back(kv_a_norm);
      inputs.push_back(inv_freq);
      inputs.push_back(k_pool);
      inputs.push_back(v_pool);
      inputs.push_back(slot_mapping);
      inputs.push_back(rope_pos);
      auto results = array::make_arrays(
          {q_a.shape(), k_pool.shape(), v_pool.shape()},
          {bfloat16, float16, float16},
          std::make_shared<Hy4MlaPrepKvStorePagedCuda>(
              default_stream(Device::gpu), true, norm_eps),
          std::move(inputs));
      *out_qr = reinterpret_cast<mlx_array*>(new array(std::move(results[0])));
      *out_k_pool = reinterpret_cast<mlx_array*>(new array(std::move(results[1])));
      *out_v_pool = reinterpret_cast<mlx_array*>(new array(std::move(results[2])));
    } else {
      inputs.push_back(kv_a);
      inputs.push_back(kv_a_norm);
      inputs.push_back(inv_freq);
      inputs.push_back(k_pool);
      inputs.push_back(v_pool);
      inputs.push_back(slot_mapping);
      inputs.push_back(rope_pos);
      auto results = array::make_arrays(
          {k_pool.shape(), v_pool.shape()}, {float16, float16},
          std::make_shared<Hy4MlaPrepKvStorePagedCuda>(
              default_stream(Device::gpu), false, norm_eps),
          std::move(inputs));
      *out_k_pool = reinterpret_cast<mlx_array*>(new array(std::move(results[0])));
      *out_v_pool = reinterpret_cast<mlx_array*>(new array(std::move(results[1])));
    }
    return true;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "mlx_hy4_mla_prep_kv_store_paged_cuda: %s\n", e.what());
    return false;
  }
}

extern "C" mlx_array* mlx_hy4_rope_norm_q_cuda(
    mlx_array* q_abs_h,
    mlx_array* q_raw_h,
    mlx_array* inv_freq_h,
    int64_t rope_start,
    int32_t nope_dim) {
  try {
    using namespace mlx::core;
    using namespace mlx::core::hy4_ops;
    if (!q_abs_h || !q_raw_h || !inv_freq_h || rope_start < 0 || nope_dim < 0 ||
        default_device() != Device::gpu ||
        cu::device(Device::gpu).compute_capability_major() < 8) {
      return nullptr;
    }
    const auto& q_abs = *reinterpret_cast<array*>(q_abs_h);
    const auto& q_raw = *reinterpret_cast<array*>(q_raw_h);
    const auto& inv_freq = *reinterpret_cast<array*>(inv_freq_h);
    if (q_abs.dtype() != bfloat16 || q_raw.dtype() != bfloat16 ||
        inv_freq.dtype() != float32 || q_abs.ndim() != 3 || inv_freq.ndim() != 1) {
      return nullptr;
    }
    const int64_t M = q_abs.shape(0);
    const int64_t H = q_abs.shape(1);
    const int64_t kv_lora = q_abs.shape(2);
    const int64_t half_rope = inv_freq.shape(0);
    const int64_t rope = half_rope * 2;
    const int64_t q_head = static_cast<int64_t>(nope_dim) + rope;
    if (M < 1 || M > 65535 || H < 1 || H > 65535 || kv_lora < 1 || half_rope < 1) {
      return nullptr;
    }
    const bool qraw_ok =
        (q_raw.ndim() == 3 && q_raw.shape(0) == M && q_raw.shape(1) == H &&
         q_raw.shape(2) == q_head) ||
        (q_raw.ndim() == 2 && q_raw.shape(0) == M && q_raw.shape(1) == H * q_head);
    if (!qraw_ok) {
      return nullptr;
    }
    auto res = array(
        Shape{static_cast<int>(M), static_cast<int>(H), static_cast<int>(kv_lora + rope)},
        bfloat16,
        std::make_shared<Hy4RopeNormQCuda>(
            default_stream(Device::gpu), rope_start, nope_dim),
        {q_abs, q_raw, inv_freq});
    return reinterpret_cast<mlx_array*>(new array(std::move(res)));
  } catch (const std::exception& e) {
    std::fprintf(stderr, "mlx_hy4_rope_norm_q_cuda: %s\n", e.what());
    return nullptr;
  }
}

extern "C" mlx_array* mlx_hy4_rope_norm_q_pos_cuda(
    mlx_array* q_abs_h,
    mlx_array* q_raw_h,
    mlx_array* inv_freq_h,
    mlx_array* rope_pos_h,
    int32_t nope_dim) {
  try {
    using namespace mlx::core;
    using namespace mlx::core::hy4_ops;
    if (!q_abs_h || !q_raw_h || !inv_freq_h || !rope_pos_h || nope_dim < 0 ||
        default_device() != Device::gpu ||
        cu::device(Device::gpu).compute_capability_major() < 8) {
      return nullptr;
    }
    const auto& q_abs = *reinterpret_cast<array*>(q_abs_h);
    const auto& q_raw = *reinterpret_cast<array*>(q_raw_h);
    const auto& inv_freq = *reinterpret_cast<array*>(inv_freq_h);
    const auto& rope_pos = *reinterpret_cast<array*>(rope_pos_h);
    if (q_abs.dtype() != bfloat16 || q_raw.dtype() != bfloat16 ||
        inv_freq.dtype() != float32 || rope_pos.dtype() != int64 ||
        q_abs.ndim() != 3 || inv_freq.ndim() != 1 || rope_pos.ndim() != 1) {
      return nullptr;
    }
    const int64_t M = q_abs.shape(0);
    const int64_t H = q_abs.shape(1);
    const int64_t kv_lora = q_abs.shape(2);
    const int64_t half_rope = inv_freq.shape(0);
    const int64_t rope = half_rope * 2;
    const int64_t q_head = static_cast<int64_t>(nope_dim) + rope;
    if (M < 1 || M > 65535 || H < 1 || H > 65535 || kv_lora < 1 ||
        half_rope < 1 || rope_pos.shape(0) != M) {
      return nullptr;
    }
    const bool qraw_ok =
        (q_raw.ndim() == 3 && q_raw.shape(0) == M && q_raw.shape(1) == H &&
         q_raw.shape(2) == q_head) ||
        (q_raw.ndim() == 2 && q_raw.shape(0) == M && q_raw.shape(1) == H * q_head);
    if (!qraw_ok) {
      return nullptr;
    }
    auto res = array(
        Shape{static_cast<int>(M), static_cast<int>(H), static_cast<int>(kv_lora + rope)},
        bfloat16,
        std::make_shared<Hy4RopeNormQCuda>(
            default_stream(Device::gpu), 0, nope_dim, true),
        {q_abs, q_raw, inv_freq, rope_pos});
    return reinterpret_cast<mlx_array*>(new array(std::move(res)));
  } catch (const std::exception& e) {
    std::fprintf(stderr, "mlx_hy4_rope_norm_q_pos_cuda: %s\n", e.what());
    return nullptr;
  }
}

extern "C" mlx_array* mlx_hy4_mla_sdpa_cuda(
    mlx_array* q_h,
    mlx_array* kv_buf_h,
    mlx_array* sinks_h,
    mlx_array* idx_opt_h,
    int64_t slot_start,
    int32_t total_len,
    int32_t ring_cap,
    int32_t window,
    float scale,
    int32_t kv_lora) {
  try {
    using namespace mlx::core;
    using namespace mlx::core::hy4_ops;
    if (!q_h || !kv_buf_h || !sinks_h || slot_start < 0 || total_len < 0 ||
        kv_lora < 1 || default_device() != Device::gpu ||
        cu::device(Device::gpu).compute_capability_major() < 8) {
      return nullptr;
    }
    const auto& q = *reinterpret_cast<array*>(q_h);
    const auto& kv_buf = *reinterpret_cast<array*>(kv_buf_h);
    const auto& sinks = *reinterpret_cast<array*>(sinks_h);
    if (q.dtype() != bfloat16 || kv_buf.dtype() != float16 ||
        sinks.dtype() != float32 || q.ndim() != 3 || kv_buf.ndim() != 2 ||
        sinks.ndim() != 1) {
      return nullptr;
    }
    const int64_t M = q.shape(0);
    const int64_t H = q.shape(1);
    const int64_t kv_row = q.shape(2);
    const int64_t cap = kv_buf.shape(0);
    if (M < 1 || M > 65535 || H < 1 || H > 65535 || kv_lora > kv_row ||
        kv_buf.shape(1) != kv_row || sinks.shape(0) != H || cap < 1) {
      return nullptr;
    }
    if (ring_cap > 0 && ring_cap > cap) {
      return nullptr;
    }

    std::vector<array> inputs{q, kv_buf, sinks};
    const bool has_idx = (idx_opt_h != nullptr);
    if (has_idx) {
      const auto& idx = *reinterpret_cast<array*>(idx_opt_h);
      if (idx.dtype() != int32 || idx.ndim() != 2 ||
          idx.shape(0) != M || idx.shape(1) < 1) {
        return nullptr;
      }
      inputs.push_back(idx);
    }

    auto res = array(
        Shape{static_cast<int>(M), static_cast<int>(H), kv_lora}, bfloat16,
        std::make_shared<Hy4MlaSdpaCuda>(
            default_stream(Device::gpu), has_idx, slot_start, total_len,
            ring_cap, window, scale, kv_lora),
        std::move(inputs));
    return reinterpret_cast<mlx_array*>(new array(std::move(res)));
  } catch (const std::exception& e) {
    std::fprintf(stderr, "mlx_hy4_mla_sdpa_cuda: %s\n", e.what());
    return nullptr;
  }
}

extern "C" mlx_array* mlx_hy4_mla_sdpa_paged_cuda(
    mlx_array* q_h,
    mlx_array* k0_pool_h,
    mlx_array* k1_pool_h,
    mlx_array* sinks_h,
    mlx_array* slots_h,
    float scale,
    int32_t kv_lora) {
  try {
    using namespace mlx::core;
    using namespace mlx::core::hy4_ops;
    if (!q_h || !k0_pool_h || !k1_pool_h || !sinks_h || !slots_h ||
        kv_lora < 1 || default_device() != Device::gpu ||
        cu::device(Device::gpu).compute_capability_major() < 8) {
      return nullptr;
    }
    const auto& q = *reinterpret_cast<array*>(q_h);
    const auto& k0_pool = *reinterpret_cast<array*>(k0_pool_h);
    const auto& k1_pool = *reinterpret_cast<array*>(k1_pool_h);
    const auto& sinks = *reinterpret_cast<array*>(sinks_h);
    const auto& slots = *reinterpret_cast<array*>(slots_h);
    if (q.dtype() != bfloat16 || sinks.dtype() != float32 ||
        slots.dtype() != int32 || q.ndim() != 3 || sinks.ndim() != 1 ||
        slots.ndim() != 2) {
      return nullptr;
    }
    const int64_t M = q.shape(0);
    const int64_t H = q.shape(1);
    const int64_t kv_row = q.shape(2);
    if (M < 1 || M > 65535 || H < 1 || H > 65535 || kv_lora > kv_row ||
        (kv_row & 1) != 0 || sinks.shape(0) != H ||
        slots.shape(0) != M || slots.shape(1) < 1) {
      return nullptr;
    }
    const int64_t half = kv_row / 2;
    int64_t cap = 0;
    if (!validate_split_kv_pools(k0_pool, k1_pool, half, cap) ||
        cap > std::numeric_limits<int32_t>::max()) {
      return nullptr;
    }

    auto res = array(
        Shape{static_cast<int>(M), static_cast<int>(H), kv_lora}, bfloat16,
        std::make_shared<Hy4MlaSdpaPagedCuda>(
            default_stream(Device::gpu), scale, kv_lora),
        {q, k0_pool, k1_pool, sinks, slots});
    return reinterpret_cast<mlx_array*>(new array(std::move(res)));
  } catch (const std::exception& e) {
    std::fprintf(stderr, "mlx_hy4_mla_sdpa_paged_cuda: %s\n", e.what());
    return nullptr;
  }
}

extern "C" bool mlx_hy4_dfly2_mla_prep_q_kv_cuda(
    mlx_array* q_a_kv_h,
    mlx_array* q_a_norm_h,
    mlx_array* kv_a_norm_h,
    mlx_array* inv_freq_h,
    mlx_array* rope_pos_h,
    int32_t q_lora,
    int32_t kv_lora,
    int32_t rope_dim,
    float eps,
    mlx_array** out_qr,
    mlx_array** out_blk_kv) {
  if (out_qr) *out_qr = nullptr;
  if (out_blk_kv) *out_blk_kv = nullptr;
  try {
    using namespace mlx::core;
    using namespace mlx::core::hy4_ops;
    if (!q_a_kv_h || !kv_a_norm_h || !inv_freq_h || !rope_pos_h ||
        !out_qr || !out_blk_kv || q_lora < 0 || kv_lora < 1 ||
        rope_dim < 2 || (rope_dim & 1) != 0 ||
        (q_lora > 0 && !q_a_norm_h) ||
        default_device() != Device::gpu ||
        cu::device(Device::gpu).compute_capability_major() < 8) {
      return false;
    }
    const auto& q_a_kv = *reinterpret_cast<array*>(q_a_kv_h);
    const auto& kv_a_norm = *reinterpret_cast<array*>(kv_a_norm_h);
    const auto& inv_freq = *reinterpret_cast<array*>(inv_freq_h);
    const auto& rope_pos = *reinterpret_cast<array*>(rope_pos_h);
    if (q_a_kv.dtype() != bfloat16 || kv_a_norm.dtype() != float32 ||
        inv_freq.dtype() != float32 || rope_pos.dtype() != int64 ||
        q_a_kv.ndim() != 2 || kv_a_norm.ndim() != 1 ||
        inv_freq.ndim() != 1 || rope_pos.ndim() != 1) {
      return false;
    }
    const int64_t M = q_a_kv.shape(0);
    const int64_t kv_row = static_cast<int64_t>(kv_lora) + static_cast<int64_t>(rope_dim);
    if (M < 1 || M > 65535 ||
        q_a_kv.shape(1) < static_cast<int64_t>(q_lora) + kv_row ||
        kv_a_norm.shape(0) != kv_lora ||
        inv_freq.shape(0) != (rope_dim / 2) ||
        rope_pos.shape(0) != M) {
      return false;
    }

    std::vector<array> inputs;
    inputs.reserve(5);
    inputs.push_back(q_a_kv);
    if (q_lora > 0) {
      const auto& q_a_norm = *reinterpret_cast<array*>(q_a_norm_h);
      if (q_a_norm.dtype() != float32 || q_a_norm.ndim() != 1 ||
          q_a_norm.shape(0) != q_lora) {
        return false;
      }
      inputs.push_back(q_a_norm);
    } else if (q_a_norm_h) {
      const auto& q_a_norm = *reinterpret_cast<array*>(q_a_norm_h);
      if (q_a_norm.dtype() != float32 || q_a_norm.ndim() != 1) {
        return false;
      }
    }
    inputs.push_back(kv_a_norm);
    inputs.push_back(inv_freq);
    inputs.push_back(rope_pos);

    auto results = array::make_arrays(
        {Shape{static_cast<int>(M), std::max(q_lora, 1)},
         Shape{static_cast<int>(M), static_cast<int>(kv_row)}},
        {bfloat16, float16},
        std::make_shared<Hy4Dfly2MlaPrepQKvCuda>(
            default_stream(Device::gpu), q_lora, kv_lora, rope_dim, eps),
        std::move(inputs));
    *out_qr = reinterpret_cast<mlx_array*>(new array(std::move(results[0])));
    *out_blk_kv = reinterpret_cast<mlx_array*>(new array(std::move(results[1])));
    return true;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "mlx_hy4_dfly2_mla_prep_q_kv_cuda: %s\n", e.what());
    return false;
  }
}

extern "C" mlx_array* mlx_hy4_dfly2_mla_attn_cuda(
    mlx_array* q_h,
    mlx_array* k_pool_h,
    mlx_array* v_pool_h,
    mlx_array* idx_h,
    mlx_array* blk_kv_h,
    mlx_array* sink_h,
    int32_t n_lanes,
    int32_t block_size,
    int32_t is_split,
    int32_t causal_block,
    float scale) {
  try {
    using namespace mlx::core;
    using namespace mlx::core::hy4_ops;
    if (!q_h || !blk_kv_h || !sink_h ||
        n_lanes < 1 || n_lanes > 65535 ||
        block_size < 1 || block_size > 8 ||
        default_device() != Device::gpu ||
        cu::device(Device::gpu).compute_capability_major() < 8) {
      return nullptr;
    }
    const auto& q = *reinterpret_cast<array*>(q_h);
    const auto& blk_kv = *reinterpret_cast<array*>(blk_kv_h);
    const auto& sink = *reinterpret_cast<array*>(sink_h);
    if (q.dtype() != bfloat16 || blk_kv.dtype() != float16 ||
        sink.dtype() != float32 || q.ndim() != 3 || blk_kv.ndim() != 2 ||
        sink.ndim() != 1) {
      return nullptr;
    }
    const int64_t M = static_cast<int64_t>(n_lanes) * static_cast<int64_t>(block_size);
    const int64_t H = q.shape(1);
    if (M > 65535 || q.shape(0) != M || H < 1 || H > 65535 || q.shape(2) != 576 ||
        blk_kv.shape(0) != M || blk_kv.shape(1) != 576 || sink.shape(0) != H) {
      return nullptr;
    }

    bool has_target = false;
    const bool split_mode = (is_split != 0);
    std::vector<array> inputs;
    inputs.reserve(6);
    inputs.push_back(q);
    inputs.push_back(blk_kv);
    inputs.push_back(sink);

    if (idx_h != nullptr) {
      const auto& idx = *reinterpret_cast<array*>(idx_h);
      if (idx.dtype() != int32 || idx.ndim() != 2 || idx.shape(0) != n_lanes) {
        return nullptr;
      }
      if (idx.shape(1) > 0) {
        has_target = true;
        if (!k_pool_h) {
          return nullptr;
        }
        const auto& k_pool = *reinterpret_cast<array*>(k_pool_h);
        if (split_mode) {
          if (!v_pool_h) {
            return nullptr;
          }
          const auto& v_pool = *reinterpret_cast<array*>(v_pool_h);
          int64_t cap = 0;
          if (!validate_split_kv_pools(k_pool, v_pool, 288, cap) ||
              cap > std::numeric_limits<int32_t>::max()) {
            return nullptr;
          }
          inputs.push_back(idx);
          inputs.push_back(k_pool);
          inputs.push_back(v_pool);
        } else {
          if (k_pool.dtype() != float16 || k_pool.ndim() != 2 ||
              k_pool.shape(0) < 1 || k_pool.shape(1) != 576 ||
              k_pool.shape(0) > std::numeric_limits<int32_t>::max()) {
            return nullptr;
          }
          inputs.push_back(idx);
          inputs.push_back(k_pool);
        }
      }
    }

    auto res = array(
        Shape{static_cast<int>(M), static_cast<int>(H), 512}, bfloat16,
        std::make_shared<Hy4Dfly2MlaAttnCuda>(
            default_stream(Device::gpu), n_lanes, block_size, has_target,
            split_mode, causal_block != 0, scale),
        std::move(inputs));
    return reinterpret_cast<mlx_array*>(new array(std::move(res)));
  } catch (const std::exception& e) {
    std::fprintf(stderr, "mlx_hy4_dfly2_mla_attn_cuda: %s\n", e.what());
    return nullptr;
  }
}

extern "C" mlx_array* mlx_hy4_dfly2_acorr_attend_cuda(
    mlx_array* q_h,
    mlx_array* k_pool_h,
    mlx_array* v_pool_h,
    mlx_array* idx_h,
    mlx_array* blk_kv_h,
    mlx_array* gate_lin_h,
    mlx_array* gate_bias_h,
    mlx_array* rel_bias_h,
    mlx_array* ctx_sink_h,
    mlx_array* blk_sink_h,
    int32_t n_lanes,
    int32_t s_len,
    int32_t is_split,
    float scale) {
  try {
    using namespace mlx::core;
    using namespace mlx::core::hy4_ops;
    if (!q_h || !blk_kv_h || !gate_lin_h || !gate_bias_h || !rel_bias_h ||
        !blk_sink_h || n_lanes < 1 || n_lanes > 65535 ||
        s_len < 1 || s_len > 8 ||
        default_device() != Device::gpu ||
        cu::device(Device::gpu).compute_capability_major() < 8) {
      return nullptr;
    }
    const auto& q = *reinterpret_cast<array*>(q_h);
    const auto& blk_kv = *reinterpret_cast<array*>(blk_kv_h);
    const auto& gate_lin = *reinterpret_cast<array*>(gate_lin_h);
    const auto& gate_bias = *reinterpret_cast<array*>(gate_bias_h);
    const auto& rel_bias = *reinterpret_cast<array*>(rel_bias_h);
    const auto& blk_sink = *reinterpret_cast<array*>(blk_sink_h);
    if (q.dtype() != bfloat16 || blk_kv.dtype() != float16 ||
        gate_lin.dtype() != bfloat16 || gate_bias.dtype() != float32 ||
        rel_bias.dtype() != float32 || blk_sink.dtype() != float32 ||
        q.ndim() != 3 || blk_kv.ndim() != 3 || gate_lin.ndim() != 2 ||
        gate_bias.ndim() != 1 || rel_bias.ndim() != 2 || blk_sink.ndim() != 1) {
      return nullptr;
    }
    const int64_t H = q.shape(1);
    if (q.shape(0) != n_lanes || H < 1 || H > 65535 || q.shape(2) != 576 ||
        blk_kv.shape(0) != n_lanes || blk_kv.shape(1) != s_len || blk_kv.shape(2) != 576 ||
        gate_lin.shape(0) != n_lanes || gate_lin.shape(1) != H ||
        gate_bias.shape(0) != H ||
        rel_bias.shape(0) != H || rel_bias.shape(1) != s_len ||
        blk_sink.shape(0) != H) {
      return nullptr;
    }

    bool has_target = false;
    const bool split_mode = (is_split != 0);
    std::vector<array> inputs;
    inputs.reserve(10);
    inputs.push_back(q);
    inputs.push_back(blk_kv);
    inputs.push_back(gate_lin);
    inputs.push_back(gate_bias);
    inputs.push_back(rel_bias);
    inputs.push_back(blk_sink);

    if (idx_h != nullptr) {
      const auto& idx = *reinterpret_cast<array*>(idx_h);
      if (idx.dtype() != int32 || idx.ndim() != 2 || idx.shape(0) != n_lanes) {
        return nullptr;
      }
      if (idx.shape(1) > 0) {
        has_target = true;
        if (!k_pool_h || !ctx_sink_h) {
          return nullptr;
        }
        const auto& ctx_sink = *reinterpret_cast<array*>(ctx_sink_h);
        if (ctx_sink.dtype() != float32 || ctx_sink.ndim() != 1 ||
            ctx_sink.shape(0) != H) {
          return nullptr;
        }
        const auto& k_pool = *reinterpret_cast<array*>(k_pool_h);
        if (split_mode) {
          if (!v_pool_h) {
            return nullptr;
          }
          const auto& v_pool = *reinterpret_cast<array*>(v_pool_h);
          int64_t cap = 0;
          if (!validate_split_kv_pools(k_pool, v_pool, 288, cap) ||
              cap > std::numeric_limits<int32_t>::max()) {
            return nullptr;
          }
          inputs.push_back(idx);
          inputs.push_back(ctx_sink);
          inputs.push_back(k_pool);
          inputs.push_back(v_pool);
        } else {
          if (k_pool.dtype() != float16 || k_pool.ndim() != 2 ||
              k_pool.shape(0) < 1 || k_pool.shape(1) != 576 ||
              k_pool.shape(0) > std::numeric_limits<int32_t>::max()) {
            return nullptr;
          }
          inputs.push_back(idx);
          inputs.push_back(ctx_sink);
          inputs.push_back(k_pool);
        }
      }
    }

    auto res = array(
        Shape{n_lanes, static_cast<int>(H), 512}, bfloat16,
        std::make_shared<Hy4Dfly2AcorrAttendCuda>(
            default_stream(Device::gpu), n_lanes, s_len, has_target,
            split_mode, scale),
        std::move(inputs));
    return reinterpret_cast<mlx_array*>(new array(std::move(res)));
  } catch (const std::exception& e) {
    std::fprintf(stderr, "mlx_hy4_dfly2_acorr_attend_cuda: %s\n", e.what());
    return nullptr;
  }
}

#else

extern "C" mlx_array* mlx_hy4_ring_write_cuda(
    mlx_array* buf_h,
    mlx_array* rows_h,
    int64_t start_pos,
    int32_t ring_cap,
    bool force_in_place) {
  (void)buf_h; (void)rows_h; (void)start_pos; (void)ring_cap;
  (void)force_in_place;
  return nullptr;
}

extern "C" bool mlx_hy4_mla_prep_kv_store_cuda(
    mlx_array* q_a_opt_h,
    mlx_array* kv_a_h,
    mlx_array* q_a_norm_opt_h,
    mlx_array* kv_a_norm_h,
    mlx_array* inv_freq_h,
    mlx_array* kv_buf_h,
    int64_t slot_start,
    int64_t rope_start,
    int32_t ring_cap,
    float norm_eps,
    mlx_array** out_qr,
    mlx_array** out_kv_buf) {
  (void)q_a_opt_h; (void)kv_a_h; (void)q_a_norm_opt_h; (void)kv_a_norm_h;
  (void)inv_freq_h; (void)kv_buf_h; (void)slot_start; (void)rope_start;
  (void)ring_cap; (void)norm_eps;
  if (out_qr) *out_qr = nullptr;
  if (out_kv_buf) *out_kv_buf = nullptr;
  return false;
}

extern "C" bool mlx_hy4_mla_prep_kv_store_paged_cuda(
    mlx_array* q_a_opt_h,
    mlx_array* kv_a_h,
    mlx_array* q_a_norm_opt_h,
    mlx_array* kv_a_norm_h,
    mlx_array* inv_freq_h,
    mlx_array* k_pool_h,
    mlx_array* v_pool_h,
    mlx_array* slot_mapping_h,
    mlx_array* rope_pos_h,
    float norm_eps,
    mlx_array** out_qr,
    mlx_array** out_k_pool,
    mlx_array** out_v_pool) {
  (void)q_a_opt_h; (void)kv_a_h; (void)q_a_norm_opt_h; (void)kv_a_norm_h;
  (void)inv_freq_h; (void)k_pool_h; (void)v_pool_h; (void)slot_mapping_h;
  (void)rope_pos_h; (void)norm_eps;
  if (out_qr) *out_qr = nullptr;
  if (out_k_pool) *out_k_pool = nullptr;
  if (out_v_pool) *out_v_pool = nullptr;
  return false;
}

extern "C" mlx_array* mlx_hy4_rope_norm_q_cuda(
    mlx_array* q_abs_h,
    mlx_array* q_raw_h,
    mlx_array* inv_freq_h,
    int64_t rope_start,
    int32_t nope_dim) {
  (void)q_abs_h; (void)q_raw_h; (void)inv_freq_h;
  (void)rope_start; (void)nope_dim;
  return nullptr;
}

extern "C" mlx_array* mlx_hy4_rope_norm_q_pos_cuda(
    mlx_array* q_abs_h,
    mlx_array* q_raw_h,
    mlx_array* inv_freq_h,
    mlx_array* rope_pos_h,
    int32_t nope_dim) {
  (void)q_abs_h; (void)q_raw_h; (void)inv_freq_h; (void)rope_pos_h;
  (void)nope_dim;
  return nullptr;
}

extern "C" mlx_array* mlx_hy4_mla_sdpa_cuda(
    mlx_array* q_h,
    mlx_array* kv_buf_h,
    mlx_array* sinks_h,
    mlx_array* idx_opt_h,
    int64_t slot_start,
    int32_t total_len,
    int32_t ring_cap,
    int32_t window,
    float scale,
    int32_t kv_lora) {
  (void)q_h; (void)kv_buf_h; (void)sinks_h; (void)idx_opt_h;
  (void)slot_start; (void)total_len; (void)ring_cap; (void)window;
  (void)scale; (void)kv_lora;
  return nullptr;
}

extern "C" mlx_array* mlx_hy4_mla_sdpa_paged_cuda(
    mlx_array* q_h,
    mlx_array* k0_pool_h,
    mlx_array* k1_pool_h,
    mlx_array* sinks_h,
    mlx_array* slots_h,
    float scale,
    int32_t kv_lora) {
  (void)q_h; (void)k0_pool_h; (void)k1_pool_h; (void)sinks_h;
  (void)slots_h; (void)scale; (void)kv_lora;
  return nullptr;
}

extern "C" bool mlx_hy4_dfly2_mla_prep_q_kv_cuda(
    mlx_array* q_a_kv_h,
    mlx_array* q_a_norm_h,
    mlx_array* kv_a_norm_h,
    mlx_array* inv_freq_h,
    mlx_array* rope_pos_h,
    int32_t q_lora,
    int32_t kv_lora,
    int32_t rope_dim,
    float eps,
    mlx_array** out_qr,
    mlx_array** out_blk_kv) {
  (void)q_a_kv_h; (void)q_a_norm_h; (void)kv_a_norm_h; (void)inv_freq_h;
  (void)rope_pos_h; (void)q_lora; (void)kv_lora; (void)rope_dim; (void)eps;
  if (out_qr) *out_qr = nullptr;
  if (out_blk_kv) *out_blk_kv = nullptr;
  return false;
}

extern "C" mlx_array* mlx_hy4_dfly2_mla_attn_cuda(
    mlx_array* q_h,
    mlx_array* k_pool_h,
    mlx_array* v_pool_h,
    mlx_array* idx_h,
    mlx_array* blk_kv_h,
    mlx_array* sink_h,
    int32_t n_lanes,
    int32_t block_size,
    int32_t is_split,
    int32_t causal_block,
    float scale) {
  (void)q_h; (void)k_pool_h; (void)v_pool_h; (void)idx_h; (void)blk_kv_h;
  (void)sink_h; (void)n_lanes; (void)block_size; (void)is_split;
  (void)causal_block; (void)scale;
  return nullptr;
}

extern "C" mlx_array* mlx_hy4_dfly2_acorr_attend_cuda(
    mlx_array* q_h,
    mlx_array* k_pool_h,
    mlx_array* v_pool_h,
    mlx_array* idx_h,
    mlx_array* blk_kv_h,
    mlx_array* gate_lin_h,
    mlx_array* gate_bias_h,
    mlx_array* rel_bias_h,
    mlx_array* ctx_sink_h,
    mlx_array* blk_sink_h,
    int32_t n_lanes,
    int32_t s_len,
    int32_t is_split,
    float scale) {
  (void)q_h; (void)k_pool_h; (void)v_pool_h; (void)idx_h; (void)blk_kv_h;
  (void)gate_lin_h; (void)gate_bias_h; (void)rel_bias_h; (void)ctx_sink_h;
  (void)blk_sink_h; (void)n_lanes; (void)s_len; (void)is_split; (void)scale;
  return nullptr;
}

#endif
