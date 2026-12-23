// Splash's draft M32/D128 tensor-op schedule, adapted to explicit MLX views.
#include "mlx_common.h"
#include "mlx/allocator.h"
#include "mlx/fast_primitives.h"
#include "mlx/transforms_impl.h"
#include "metal/dflash2_attention/abi.h"
#include <array>
#include <limits>
#include <memory>
#include <optional>

#ifdef MLX_NODE_METAL_ENABLED
#include "mlx/backend/gpu/copy.h"
#include "mlx/backend/metal/device.h"
#include "mlx/backend/metal/utils.h"
#include "mlx_paged_metallib.h"
#endif

namespace mlx::core::dflash2_attention {
bool available() {
#ifdef MLX_NODE_METAL_ENABLED
  return !detail::in_grad_tracing() && default_device() == Device::gpu &&
      is_available(Device::gpu) && metal::is_nax_available();
#else
  return false;
#endif
}

bool supported(const std::vector<array>& a) {
  if (a.size() != 3 && a.size() != 4) return false;
  if (a[0].ndim() != 4 || a[1].ndim() != 4) return false;
  const int hq = a[0].shape(1);
  const int hk = a[1].shape(1);
  const int q_rows = a[0].shape(2);
  if (q_rows != 8 && q_rows != 16) return false;
  const int heads_per_group = 32 / q_rows;
  if (a[0].shape(0) != 1 || hq <= 0 || (hq % heads_per_group) != 0 ||
      a[0].shape(3) != 128 ||
      a[1].shape(0) != 1 || hk <= 0 || (hq % hk) != 0 ||
      ((hq / hk) % heads_per_group) != 0 || a[1].shape(2) < q_rows ||
      a[1].shape(2) > 2112 || a[1].shape(3) != 128 || a[2].shape() != a[1].shape())
    return false;
  // MPP operands retain 16-byte row/base alignment. Arbitrary element-offset
  // views use generic SDPA instead of relying on undocumented tensor alignment.
  for (size_t i = 0; i < 3; ++i) {
    if (a[i].dtype() != bfloat16 || a[i].strides(3) != 1 ||
        a[i].strides(2) < 128 || a[i].strides(2) > std::numeric_limits<int>::max() ||
        a[i].offset() % 16 || a[i].strides(1) % 8 || a[i].strides(2) % 8)
      return false;
  }
  if (a[0].strides(1) != q_rows * a[0].strides(2)) return false;
  if (a.size() == 4 && (a[3].dtype() != bool_ ||
      (a[3].shape() != Shape{1, 1, q_rows, a[1].shape(2)} &&
       a[3].shape() != Shape{q_rows, a[1].shape(2)}))) return false;
  return true;
}

class DraftAttention : public fast::Custom {
 public:
  DraftAttention(Stream s, float scale, bool mask)
      : Custom(s, [](std::vector<array>) -> std::vector<array> {
          throw std::runtime_error("DFlash2 tensor-op attention requires Metal");
        }), scale_(scale), has_mask_(mask) {}
  DEFINE_NAME(DraftAttention)
  bool is_equivalent(const Primitive& other) const override {
    const auto& rhs = static_cast<const DraftAttention&>(other);
    return scale_ == rhs.scale_ && has_mask_ == rhs.has_mask_;
  }
  std::vector<Shape> output_shapes(const std::vector<array>& a) override {
    return {{1, a[0].shape(2), a[0].shape(1), 128}};
  }
  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error("DFlash2 tensor-op attention requires Metal");
  }
  void eval_gpu(const std::vector<array>& a, std::vector<array>& outputs) override {
#ifdef MLX_NODE_METAL_ENABLED
    if (!supported(a) || (a.size() == 4) != has_mask_)
      throw std::invalid_argument("DFlash2 tensor-op attention replay changed its contract");
    auto& s = stream();
    auto& device = metal::device(s.device);
    auto& enc = metal::get_command_encoder(s);
    auto& out = outputs[0];
    out.set_data(allocator::malloc(out.nbytes()));
    const int q_rows = a[0].shape(2);
    const unsigned heads_per_group = static_cast<unsigned>(32 / q_rows);
    const unsigned num_heads = static_cast<unsigned>(a[0].shape(1));
    const unsigned num_kv_heads = static_cast<unsigned>(a[1].shape(1));
    const unsigned num_q_groups = num_heads / heads_per_group;
    const unsigned q_groups_per_kv = (num_heads / num_kv_heads) / heads_per_group;
    // Four splits x num_q_groups (4 query heads per group for Q=8, 2 for Q=16).
    array partials({static_cast<int>(num_q_groups), 4, 32 * 128 + 2 * 32}, float32, nullptr, {});
    partials.set_data(allocator::malloc(partials.nbytes()));
    enc.add_temporary(partials);
    array mask = has_mask_ ? a[3] : a[0];
    if (has_mask_ && !mask.flags().row_contiguous) {
      array contiguous(mask.shape(), mask.dtype(), nullptr, {});
      contiguous.set_data(allocator::malloc(contiguous.nbytes()));
      copy_gpu(mask, contiguous, CopyType::General, s);
      enc.add_temporary(contiguous);
      mask = std::move(contiguous);
    }
    DraftAttentionParams p{};
    p.query_head_stride = a[0].strides(1);
    p.query_row_stride = a[0].strides(2);
    p.key_head_stride = a[1].strides(1);
    p.key_row_stride = a[1].strides(2);
    p.value_head_stride = a[2].strides(1);
    p.value_row_stride = a[2].strides(2);
    p.key_rows = a[1].shape(2);
    p.has_mask = has_mask_;
    p.scale = scale_;
    p.num_heads = num_heads;
    p.q_groups_per_kv = q_groups_per_kv;
    p.reserved = 0;
    const char* split_name =
        q_rows == 16 ? "dflash2_attention_split_r16" : "dflash2_attention_split";
    const char* reduce_name =
        q_rows == 16 ? "dflash2_attention_reduce_r16" : "dflash2_attention_reduce";
    enc.set_compute_pipeline_state(fast::paged::get_prebuilt_kernel(
        device, "dflash2_attention", "split", split_name));
    for (unsigned i = 0; i < 3; ++i) enc.set_input_array(a[i], i);
    enc.set_input_array(mask, 3);
    enc.set_output_array(partials, 4);
    enc.set_bytes(p, 5);
    enc.dispatch_threadgroups(MTL::Size(num_q_groups, 4, 1), MTL::Size(256, 1, 1));
    enc.set_compute_pipeline_state(fast::paged::get_prebuilt_kernel(
        device, "dflash2_attention", "reduce", reduce_name));
    enc.set_input_array(partials, 0);
    enc.set_output_array(out, 1);
    enc.set_bytes(p, 2);
    enc.dispatch_threadgroups(MTL::Size(num_q_groups, 1, 1), MTL::Size(256, 1, 1));
#else
    throw std::runtime_error("DFlash2 tensor-op attention requires Metal");
#endif
  }
 private:
  float scale_;
  bool has_mask_;
};

struct DraftAttentionLaneParams {
  DFlashStride key_head_stride;
  DFlashStride key_row_stride;
  DFlashStride value_head_stride;
  DFlashStride value_row_stride;
  unsigned key_rows;
  unsigned has_mask;
  unsigned _pad0;
  unsigned _pad1;
};
static_assert(sizeof(DraftAttentionLaneParams) == 48, "DraftAttentionLaneParams ABI");

struct DraftAttentionBatchParams {
  DFlashStride query_batch_stride;
  DFlashStride query_head_stride;
  DFlashStride query_row_stride;
  float scale;
  unsigned num_heads;
  unsigned q_groups_per_kv;
  unsigned num_lanes;
  unsigned _pad0;
  unsigned _pad1;
  DraftAttentionLaneParams lanes[8];
};
static_assert(sizeof(DraftAttentionBatchParams) == 432, "DraftAttentionBatchParams ABI");

bool supported_batched(const std::vector<array>& a, uint32_t num_lanes, uint8_t mask_bitmask) {
  if (num_lanes < 1u || num_lanes > 8u) return false;
  if (num_lanes < 8u && (mask_bitmask >> num_lanes) != 0u) return false;
  size_t mask_count = 0;
  for (uint32_t b = 0; b < num_lanes; ++b) {
    if ((mask_bitmask >> b) & 1u) ++mask_count;
  }
  if (a.size() != 1u + 2u * num_lanes + mask_count) return false;
  const auto& q = a[0];
  if (q.ndim() != 4 || q.shape(0) != static_cast<int>(num_lanes) ||
      q.shape(3) != 128)
    return false;
  const int q_rows = q.shape(2);
  if (q_rows != 8 && q_rows != 16) return false;
  const int heads_per_group = 32 / q_rows;
  const int hq = q.shape(1);
  if (hq <= 0 || (hq % heads_per_group) != 0) return false;
  if (q.dtype() != bfloat16 || q.strides(3) != 1 ||
      q.strides(2) < 128 || q.strides(2) > std::numeric_limits<int>::max() ||
      q.offset() % 16 || q.strides(1) % 8 || q.strides(2) % 8 ||
      q.strides(1) != q_rows * q.strides(2))
    return false;
  if (num_lanes > 1u && (q.strides(0) % 8 != 0)) return false;

  int hk0 = 0;
  size_t mask_idx = 1u + 2u * num_lanes;
  for (uint32_t b = 0; b < num_lanes; ++b) {
    const auto& k = a[1u + b];
    const auto& v = a[1u + num_lanes + b];
    if (k.ndim() != 4 || v.ndim() != 4 || k.shape(0) != 1 || k.shape() != v.shape())
      return false;
    const int hk = k.shape(1);
    if (b == 0) {
      hk0 = hk;
      if (hk0 <= 0 || (hq % hk0) != 0 || ((hq / hk0) % heads_per_group) != 0) return false;
    } else if (hk != hk0) {
      return false;
    }
    if (k.shape(2) < q_rows || k.shape(2) > 2112 || k.shape(3) != 128) return false;
    for (const array* kv : {&k, &v}) {
      if (kv->dtype() != bfloat16 || kv->strides(3) != 1 ||
          kv->strides(2) < 128 || kv->strides(2) > std::numeric_limits<int>::max() ||
          kv->offset() % 16 || kv->strides(1) % 8 || kv->strides(2) % 8)
        return false;
    }
    if ((mask_bitmask >> b) & 1u) {
      const auto& m = a[mask_idx++];
      if (m.dtype() != bool_ ||
          (m.shape() != Shape{1, 1, q_rows, k.shape(2)} &&
           m.shape() != Shape{q_rows, k.shape(2)}))
        return false;
    }
  }
  return true;
}

class DraftAttentionBatched : public fast::Custom {
 public:
  DraftAttentionBatched(Stream s, float scale, uint32_t num_lanes, uint8_t mask_bitmask)
      : Custom(s, [](std::vector<array>) -> std::vector<array> {
          throw std::runtime_error("DFlash2 batched tensor-op attention requires Metal");
        }), scale_(scale), num_lanes_(num_lanes), mask_bitmask_(mask_bitmask) {}
  DEFINE_NAME(DraftAttentionBatched)
  bool is_equivalent(const Primitive& other) const override {
    if (typeid(*this) != typeid(other)) return false;
    const auto& rhs = static_cast<const DraftAttentionBatched&>(other);
    return scale_ == rhs.scale_ && num_lanes_ == rhs.num_lanes_ &&
        mask_bitmask_ == rhs.mask_bitmask_;
  }
  std::vector<Shape> output_shapes(const std::vector<array>& a) override {
    return {{static_cast<int>(num_lanes_), a[0].shape(2), a[0].shape(1), 128}};
  }
  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error("DFlash2 batched tensor-op attention requires Metal");
  }
  void eval_gpu(const std::vector<array>& a, std::vector<array>& outputs) override {
#ifdef MLX_NODE_METAL_ENABLED
    if (!supported_batched(a, num_lanes_, mask_bitmask_))
      throw std::invalid_argument("DFlash2 batched tensor-op attention replay changed its contract");
    auto& s = stream();
    auto& device = metal::device(s.device);
    auto& enc = metal::get_command_encoder(s);
    auto& out = outputs[0];
    out.set_data(allocator::malloc(out.nbytes()));
    const int q_rows = a[0].shape(2);
    const unsigned heads_per_group = static_cast<unsigned>(32 / q_rows);
    const unsigned num_heads = static_cast<unsigned>(a[0].shape(1));
    const unsigned num_kv_heads = static_cast<unsigned>(a[1].shape(1));
    const unsigned num_q_groups = num_heads / heads_per_group;
    const unsigned q_groups_per_kv = (num_heads / num_kv_heads) / heads_per_group;

    array partials(
        {static_cast<int>(num_lanes_), static_cast<int>(num_q_groups), 4, 32 * 128 + 2 * 32},
        float32, nullptr, {});
    partials.set_data(allocator::malloc(partials.nbytes()));
    enc.add_temporary(partials);

    DraftAttentionBatchParams bp{};
    bp.query_batch_stride = num_lanes_ > 1u ? static_cast<DFlashStride>(a[0].strides(0)) : 0u;
    bp.query_head_stride = static_cast<DFlashStride>(a[0].strides(1));
    bp.query_row_stride = static_cast<DFlashStride>(a[0].strides(2));
    bp.scale = scale_;
    bp.num_heads = num_heads;
    bp.q_groups_per_kv = q_groups_per_kv;
    bp.num_lanes = num_lanes_;

    std::vector<array> mask_bound;
    mask_bound.reserve(8);
    size_t mask_idx = 1u + 2u * num_lanes_;
    for (uint32_t b = 0; b < num_lanes_; ++b) {
      const auto& k = a[1u + b];
      const auto& v = a[1u + num_lanes_ + b];
      const bool has_m = ((mask_bitmask_ >> b) & 1u) != 0u;
      bp.lanes[b].key_head_stride = static_cast<DFlashStride>(k.strides(1));
      bp.lanes[b].key_row_stride = static_cast<DFlashStride>(k.strides(2));
      bp.lanes[b].value_head_stride = static_cast<DFlashStride>(v.strides(1));
      bp.lanes[b].value_row_stride = static_cast<DFlashStride>(v.strides(2));
      bp.lanes[b].key_rows = static_cast<unsigned>(k.shape(2));
      bp.lanes[b].has_mask = has_m ? 1u : 0u;
      if (has_m) {
        array m = a[mask_idx++];
        if (!m.flags().row_contiguous) {
          array contiguous(m.shape(), m.dtype(), nullptr, {});
          contiguous.set_data(allocator::malloc(contiguous.nbytes()));
          copy_gpu(m, contiguous, CopyType::General, s);
          enc.add_temporary(contiguous);
          m = std::move(contiguous);
        }
        mask_bound.push_back(std::move(m));
      } else {
        mask_bound.push_back(a[0]);
      }
    }
    for (uint32_t b = num_lanes_; b < 8u; ++b) {
      mask_bound.push_back(a[0]);
    }

    const char* split_name =
        q_rows == 16 ? "dflash2_attention_split_batched_r16" : "dflash2_attention_split_batched";
    const char* reduce_name =
        q_rows == 16 ? "dflash2_attention_reduce_batched_r16" : "dflash2_attention_reduce_batched";
    enc.set_compute_pipeline_state(fast::paged::get_prebuilt_kernel(
        device, "dflash2_attention", "split_batched", split_name));
    enc.set_input_array(a[0], 0);
    for (uint32_t b = 0; b < 8u; ++b) {
      enc.set_input_array(a[1u + (b < num_lanes_ ? b : 0u)], 1 + static_cast<int>(b));
    }
    for (uint32_t b = 0; b < 8u; ++b) {
      enc.set_input_array(a[1u + num_lanes_ + (b < num_lanes_ ? b : 0u)], 9 + static_cast<int>(b));
    }
    for (uint32_t b = 0; b < 8u; ++b) {
      enc.set_input_array(mask_bound[b], 17 + static_cast<int>(b));
    }
    enc.set_output_array(partials, 25);
    enc.set_bytes(bp, 26);
    enc.dispatch_threadgroups(MTL::Size(num_q_groups, 4, num_lanes_), MTL::Size(256, 1, 1));

    enc.set_compute_pipeline_state(fast::paged::get_prebuilt_kernel(
        device, "dflash2_attention", "reduce_batched", reduce_name));
    enc.set_input_array(partials, 0);
    enc.set_output_array(out, 1);
    enc.set_bytes(bp, 2);
    enc.dispatch_threadgroups(MTL::Size(num_q_groups, num_lanes_, 1), MTL::Size(256, 1, 1));
#else
    (void)a;
    (void)outputs;
    throw std::runtime_error("DFlash2 batched tensor-op attention requires Metal");
#endif
  }
 private:
  float scale_;
  uint32_t num_lanes_;
  uint8_t mask_bitmask_;
};
}

// 1: constructed; 0: unsupported (use generic SDPA); -1: invalid argument or
// construction error. The primitive is read-only and performs no host readback.
extern "C" int mlx_dflash2_attention_with_policy(mlx_array* queries, mlx_array* keys,
    mlx_array* values, mlx_array* mask, float scale, bool enabled, mlx_array** output) {
  if (output) *output = nullptr;
  try {
    if (!queries || !keys || !values || !output || !std::isfinite(scale) || scale <= 0)
      return -1;
    using namespace mlx::core;
    if (!enabled || !dflash2_attention::available()) return 0;
    std::vector<array> a{*reinterpret_cast<array*>(queries),
                         *reinterpret_cast<array*>(keys), *reinterpret_cast<array*>(values)};
    if (mask) a.push_back(*reinterpret_cast<array*>(mask));
    if (!dflash2_attention::supported(a)) return 0;
    const int hq = a[0].shape(1);
    const int q_rows = a[0].shape(2);
    auto result = array(Shape{1, q_rows, hq, 128}, bfloat16,
        std::make_shared<dflash2_attention::DraftAttention>(to_stream(Device::gpu), scale, mask != nullptr),
        std::move(a));
    // Reduce writes token-major storage so the shared Rust BHQD -> BQHD
    // flatten is a view. The public attention contract remains BHQD.
    result = transpose(result, {0, 2, 1, 3});
    *output = reinterpret_cast<mlx_array*>(new array(std::move(result)));
    return 1;
  } catch (const std::exception& e) {
    std::cerr << "DFlash2 tensor-op attention: " << e.what() << '\n';
    return -1;
  }
}

// Retain the environment-driven diagnostic ABI. Loaded models use the explicit
// policy entrypoint above, so a process-wide flag change cannot alter replay.
extern "C" int mlx_dflash2_attention(mlx_array* queries, mlx_array* keys,
    mlx_array* values, mlx_array* mask, float scale, mlx_array** output) {
  const char* value = std::getenv("MLX_DFLASH2_ATTENTION_NAX");
  const bool enabled = value && std::strcmp(value, "1") == 0;
  return mlx_dflash2_attention_with_policy(queries, keys, values, mask, scale, enabled, output);
}

// 1: constructed (output is token-major [N, 8, HQ, 128] BF16, zero transpose/concat);
// 0: unsupported (caller falls back per lane); -1: invalid argument or error.
extern "C" int mlx_dflash2_attention_batched_with_policy(
    mlx_array* queries,
    mlx_array* const* keys,
    mlx_array* const* values,
    mlx_array* const* masks,
    int num_lanes,
    float scale,
    bool enabled,
    mlx_array** output) {
  if (output) *output = nullptr;
  try {
    if (!queries || !keys || !values || !output || num_lanes < 1 || num_lanes > 8 ||
        !std::isfinite(scale) || scale <= 0)
      return -1;
    for (int b = 0; b < num_lanes; ++b) {
      if (!keys[b] || !values[b]) return -1;
    }
    using namespace mlx::core;
    if (!enabled || !dflash2_attention::available()) return 0;
    const uint32_t n = static_cast<uint32_t>(num_lanes);
    std::vector<array> a;
    a.reserve(1u + 3u * n);
    a.push_back(*reinterpret_cast<array*>(queries));
    for (uint32_t b = 0; b < n; ++b) {
      a.push_back(*reinterpret_cast<array*>(keys[b]));
    }
    for (uint32_t b = 0; b < n; ++b) {
      a.push_back(*reinterpret_cast<array*>(values[b]));
    }
    uint8_t mask_bitmask = 0u;
    for (uint32_t b = 0; b < n; ++b) {
      if (masks && masks[b]) {
        mask_bitmask |= static_cast<uint8_t>(1u << b);
        a.push_back(*reinterpret_cast<array*>(masks[b]));
      }
    }
    if (!dflash2_attention::supported_batched(a, n, mask_bitmask)) return 0;
    const int hq = a[0].shape(1);
    const int q_rows = a[0].shape(2);
    auto result = array(
        Shape{num_lanes, q_rows, hq, 128}, bfloat16,
        std::make_shared<dflash2_attention::DraftAttentionBatched>(
            to_stream(Device::gpu), scale, n, mask_bitmask),
        std::move(a));
    *output = reinterpret_cast<mlx_array*>(new array(std::move(result)));
    return 1;
  } catch (const std::exception& e) {
    std::cerr << "DFlash2 batched tensor-op attention: " << e.what() << '\n';
    return -1;
  }
}
