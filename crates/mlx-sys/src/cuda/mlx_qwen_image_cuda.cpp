#include "mlx_common.h"
#include "mlx_qwen_image_metal.h"

#ifdef MLX_NODE_CUDA_ENABLED
#include "cuda/cuda_workspace_registry.h"
#include "cuda/mxfp8_lt_common.h"
#include "mlx_cuda_ops.h"
#include "mlx/backend/gpu/copy.h"
#include "mlx/primitives.h"
#include "mlx/transforms_impl.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <iostream>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <typeinfo>
#include <unordered_map>
#include <utility>
#include <vector>

extern "C" mlx_array* mlx_qwen4_q8_prefill_cuda(
    mlx_array* x_h,
    mlx_array* w_h,
    mlx_array* scales_h,
    mlx_array* biases_h,
    int32_t gs_shift,
    bool general_bias);

namespace mlx::core::qwen_image_cuda_ops {
namespace {

// ============================================================================
// Embedded NVRTC Kernel Sources
// ============================================================================

static const char kQwenImageOpsSource[] =
#include "cuda/qwen_image_ops.cu.inc"
    ;

static const char kQwenImageQ8Source[] =
#include "cuda/ptx_helpers.cu.inc"
#include "cuda/qwen_image_q8_cuda.cu.inc"
    ;

static const char kQwenImageVaeSdpaSource[] =
#include "cuda/ptx_helpers.cu.inc"
#include "cuda/qwen_image_vae_sdpa.cu.inc"
    ;

static const char kQwenImageMxfp8Source[] =
#include "cuda/qwen_image_mxfp8_cuda.cu.inc"
    ;

static const char kQwenImageDitSdpaSource[] =
#include "cuda/ptx_helpers.cu.inc"
#include "cuda/qwen_image_dit_sdpa.cu.inc"
    ;

static const char kQwenImageVaeConvSource[] =
#include "cuda/ptx_helpers.cu.inc"
#include "cuda/qwen_image_vae_conv.cu.inc"
    ;

std::string_view qwen_image_ops_source() {
  return std::string_view(kQwenImageOpsSource, sizeof(kQwenImageOpsSource) - 1);
}

std::string_view qwen_image_q8_source() {
  return std::string_view(kQwenImageQ8Source, sizeof(kQwenImageQ8Source) - 1);
}

std::string_view qwen_image_vae_sdpa_source() {
  return std::string_view(
      kQwenImageVaeSdpaSource, sizeof(kQwenImageVaeSdpaSource) - 1);
}

std::string_view qwen_image_mxfp8_source() {
  return std::string_view(
      kQwenImageMxfp8Source, sizeof(kQwenImageMxfp8Source) - 1);
}

std::string_view qwen_image_dit_sdpa_source() {
  return std::string_view(
      kQwenImageDitSdpaSource, sizeof(kQwenImageDitSdpaSource) - 1);
}

std::string_view qwen_image_vae_conv_source() {
  return std::string_view(
      kQwenImageVaeConvSource, sizeof(kQwenImageVaeConvSource) - 1);
}

constexpr int64_t pad_up(int64_t v, int64_t align) {
  return ((v + align - 1) / align) * align;
}

constexpr int kQ8DynamicSmem128 = 81920;
constexpr int kQ8StaticSmem128 = 0;
constexpr int kQ8MinOptinSmem128 = kQ8DynamicSmem128 + kQ8StaticSmem128;

constexpr int64_t kMaxI32 =
    static_cast<int64_t>(std::numeric_limits<int32_t>::max());
// Safe upper bound for signed int32 grid-stride loops (`s += gridDim.x`,
// where `gridDim.x <= 1048576`).
constexpr int64_t kMaxGridStrideI32 = kMaxI32 - 1048576;
// Safe upper bound for signed int32 tile rounding (`(dim + 127) / 128`,
// `(dim + 255) / 256`, `(N_kv + 15) / 16`, `c += 256`, etc.).
constexpr int64_t kMaxTileI32 = kMaxI32 - 256;

inline ShapeElem checked_shape_elem(
    int64_t val, int64_t max_val, const char* op_name) {
  if (val < 0 || val > max_val) {
    throw std::invalid_argument(
        std::string(op_name) + ": output dimension overflow");
  }
  return static_cast<ShapeElem>(val);
}

inline int64_t checked_add_i64(
    int64_t a, int64_t b, int64_t max_val, const char* op_name) {
  if (a < 0 || b < 0 || a > max_val - b) {
    throw std::invalid_argument(
        std::string(op_name) + ": output dimension overflow");
  }
  return a + b;
}

inline int64_t checked_mul_i64(
    int64_t a, int64_t b, int64_t max_val, const char* op_name) {
  if (a < 0 || b < 0 || (b != 0 && a > max_val / b)) {
    throw std::invalid_argument(
        std::string(op_name) + ": output dimension overflow");
  }
  return a * b;
}

inline int64_t checked_pad_up(
    int64_t v, int64_t align, int64_t max_val, const char* op_name) {
  if (v < 0 || align <= 0 || v > max_val - (align - 1)) {
    throw std::invalid_argument(
        std::string(op_name) + ": output dimension overflow");
  }
  const int64_t padded = pad_up(v, align);
  if (padded > max_val) {
    throw std::invalid_argument(
        std::string(op_name) + ": output dimension overflow");
  }
  return padded;
}

// ============================================================================
// Device / Dtype / Validation Helpers
// ============================================================================

bool is_supported_float_dtype(Dtype dt) {
  return dt == bfloat16 || dt == float16 || dt == float32;
}

int float_dtype_idx(Dtype dt) {
  if (dt == bfloat16) return 0;
  if (dt == float16) return 1;
  return 2;
}

bool try_get_cuda_stream(Stream& out_stream, bool require_sm80 = false) {
  if (detail::in_grad_tracing()) {
    return false;
  }
  if (!cu::is_available()) {
    return false;
  }
  Stream s = to_stream({});
  if (s.device.type != Device::gpu) {
    return false;
  }
  if (require_sm80 && cu::device(s.device).compute_capability_major() < 8) {
    return false;
  }
  out_stream = s;
  return true;
}

int device_max_optin_smem(cu::Device& dev) {
  static std::mutex mu;
  static auto* cache = new std::unordered_map<int, int>();
  const int cuda_dev = dev.cuda_device();
  {
    std::lock_guard<std::mutex> lk(mu);
    auto it = cache->find(cuda_dev);
    if (it != cache->end()) {
      return it->second;
    }
  }
  int val = 0;
  CUresult rc = cuDeviceGetAttribute(
      &val, CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN, cuda_dev);
  if (rc != CUDA_SUCCESS) {
    val = 0;
  }
  {
    std::lock_guard<std::mutex> lk(mu);
    (*cache)[cuda_dev] = val;
  }
  return val;
}

void ensure_dynamic_smem(CUfunction fn, int smem_bytes) {
  thread_local std::unordered_map<CUfunction, int> configured;
  auto it = configured.find(fn);
  if (it != configured.end() && it->second >= smem_bytes) {
    return;
  }
  CUresult rc = cuFuncSetAttribute(
      fn, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, smem_bytes);
  if (rc != CUDA_SUCCESS) {
    throw std::runtime_error(
        "cuFuncSetAttribute(CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES) failed");
  }
  configured[fn] = smem_bytes;
}

array alloc_persistent(Shape shape, Dtype dtype, cu::CommandEncoder& encoder) {
  array a(std::move(shape), dtype, nullptr, {});
  a.set_data(cu::malloc_async(a.nbytes(), encoder));
  return a;
}

bool decompose_bsc(
    const array& x,
    int32_t& out_B,
    int32_t& out_S,
    int32_t& out_C) {
  if (x.ndim() < 1 || x.size() == 0) {
    return false;
  }
  const int64_t C = x.shape(-1);
  const int64_t S = (x.ndim() >= 2) ? x.shape(-2) : 1;
  if (C < 1 || S < 1 || C > kMaxTileI32 || S > kMaxGridStrideI32) {
    return false;
  }
  const uint64_t sc = static_cast<uint64_t>(S) * static_cast<uint64_t>(C);
  if (sc == 0u || (x.size() % sc) != 0u) {
    return false;
  }
  const uint64_t B = static_cast<uint64_t>(x.size()) / sc;
  if (B < 1u || B > 65535u) {
    return false;
  }
  out_B = static_cast<int32_t>(B);
  out_S = static_cast<int32_t>(S);
  out_C = static_cast<int32_t>(C);
  return true;
}

bool validate_mod_size(const array& m, int32_t B, int32_t C, bool batched) {
  const size_t expected = batched
      ? (static_cast<size_t>(B) * static_cast<size_t>(C))
      : static_cast<size_t>(C);
  return m.size() == expected;
}

bool validate_mod_tensor(
    const array& m,
    const array& x,
    Dtype dt,
    int32_t B,
    int32_t C,
    bool& out_batched) {
  if (m.dtype() != dt || m.ndim() < 1 || m.shape(-1) != static_cast<int64_t>(C)) {
    return false;
  }
  if (m.size() == static_cast<size_t>(C)) {
    out_batched = false;
    return true;
  }
  if (B > 1 && m.size() == static_cast<size_t>(B) * static_cast<size_t>(C)) {
    if (m.ndim() == x.ndim() && m.shape(-2) == 1) {
      for (size_t i = 0; i < x.ndim() - 2; ++i) {
        if (m.shape(static_cast<int>(i)) != x.shape(static_cast<int>(i))) {
          return false;
        }
      }
      out_batched = true;
      return true;
    }
    if (m.ndim() == 2 && m.shape(0) == static_cast<int64_t>(B)) {
      out_batched = true;
      return true;
    }
  }
  return false;
}

bool validate_stream_qkv(
    const array& t,
    Dtype dt,
    int64_t B,
    int64_t S,
    int64_t H,
    int64_t D) {
  if (t.dtype() != dt) {
    return false;
  }
  if (t.ndim() == 3) {
    return t.shape(0) == B && t.shape(1) == S && t.shape(2) == H * D;
  }
  if (t.ndim() == 4) {
    return t.shape(0) == B && t.shape(1) == S && t.shape(2) == H &&
        t.shape(3) == D;
  }
  return false;
}

bool validate_rope_table(const array& t, int64_t S, int64_t half_d) {
  if (t.dtype() != float32) {
    return false;
  }
  if (t.size() != static_cast<size_t>(S) * static_cast<size_t>(half_d)) {
    return false;
  }
  if (t.ndim() == 2) {
    return t.shape(0) == S && t.shape(1) == half_d;
  }
  if (t.ndim() == 3) {
    return t.shape(0) == 1 && t.shape(1) == S && t.shape(2) == half_d;
  }
  if (t.ndim() == 4) {
    return t.shape(0) == 1 && t.shape(1) == S && t.shape(2) == 1 &&
        t.shape(3) == half_d;
  }
  if (t.ndim() == 5) {
    return t.shape(0) == 1 && t.shape(1) == S && t.shape(2) == 1 &&
        t.shape(3) == half_d && t.shape(4) == 1;
  }
  return false;
}

bool validate_lm_rope_table(
    const array& t,
    int64_t B,
    int64_t L,
    int64_t D,
    bool& out_batched,
    bool& out_full_table) {
  if (t.dtype() != float32) {
    return false;
  }
  const int64_t half_d = D / 2;
  int64_t b_dim = 1;
  int64_t l_dim = 0;
  int64_t c_dim = 0;
  if (t.ndim() == 2) {
    l_dim = t.shape(0);
    c_dim = t.shape(1);
  } else if (t.ndim() == 3) {
    b_dim = t.shape(0);
    l_dim = t.shape(1);
    c_dim = t.shape(2);
  } else if (t.ndim() == 4) {
    if (t.shape(1) != 1) {
      return false;
    }
    b_dim = t.shape(0);
    l_dim = t.shape(2);
    c_dim = t.shape(3);
  } else {
    return false;
  }
  if ((b_dim != 1 && b_dim != B) || l_dim != L ||
      (c_dim != half_d && c_dim != D)) {
    return false;
  }
  out_batched = (b_dim == B && B > 1);
  out_full_table = (c_dim == D);
  return true;
}

bool validate_split_rope_table(
    const array& t,
    int64_t B,
    int64_t S,
    int64_t half_d,
    bool& out_batched) {
  if (t.dtype() != float32) {
    return false;
  }
  int64_t b_dim = 1;
  int64_t s_dim = 0;
  int64_t c_dim = 0;
  if (t.ndim() == 2) {
    s_dim = t.shape(0);
    c_dim = t.shape(1);
  } else if (t.ndim() == 3) {
    b_dim = t.shape(0);
    s_dim = t.shape(1);
    c_dim = t.shape(2);
  } else if (t.ndim() == 4) {
    if (t.shape(2) != 1) {
      return false;
    }
    b_dim = t.shape(0);
    s_dim = t.shape(1);
    c_dim = t.shape(3);
  } else {
    return false;
  }
  if ((b_dim != 1 && b_dim != B) || s_dim != S || c_dim != half_d) {
    return false;
  }
  out_batched = (b_dim == B && B > 1);
  return true;
}

bool is_sm89_or_newer(cu::Device& dev) {
  const int maj = dev.compute_capability_major();
  const int min = dev.compute_capability_minor();
  return (maj > 8) || (maj == 8 && min >= 9);
}

bool is_physical_bshd_128(const array& arr) {
  if (arr.ndim() != 4 || arr.shape(3) != 128) {
    return false;
  }
  if ((reinterpret_cast<uintptr_t>(gpu_ptr<void>(arr)) & 15u) != 0u) {
    return false;
  }
  const int64_t B = arr.shape(0);
  const int64_t H = arr.shape(1);
  const int64_t S = arr.shape(2);
  if (arr.strides(3) != 1) {
    return false;
  }
  if (H > 1 && arr.strides(1) != 128) {
    return false;
  }
  if (S > 1 && arr.strides(2) != H * 128) {
    return false;
  }
  if (B > 1 && arr.strides(0) != S * H * 128) {
    return false;
  }
  return true;
}

bool parse_and_validate_out_shape(
    int32_t out_ndim,
    const int32_t* out_shape_ptr,
    int64_t expected_M,
    int64_t expected_N,
    Shape& out_shape) {
  if (!out_shape_ptr || out_ndim < 2 || out_ndim > 8) {
    return false;
  }
  out_shape.clear();
  out_shape.reserve(static_cast<size_t>(out_ndim));
  int64_t prod_m = 1;
  for (int32_t i = 0; i < out_ndim; ++i) {
    const int64_t dim = static_cast<int64_t>(out_shape_ptr[i]);
    if (dim <= 0) {
      return false;
    }
    if (i < out_ndim - 1) {
      if (prod_m > std::numeric_limits<int64_t>::max() / dim) {
        return false;
      }
      prod_m *= dim;
    } else if (dim != expected_N) {
      return false;
    }
    out_shape.push_back(static_cast<ShapeElem>(dim));
  }
  return prod_m == expected_M;
}

// Shapeless-replay-safe output layout descriptor for 2D/3D+ prefill GEMMs.
// 2D outputs `[M, N]` resolve dynamically from `inputs[0] [M, K]` and `W [N, ...]`.
// Any `out_ndim >= 3` cannot safely infer multi-dim leading shapes from flat 2D `inputs[0]`
// alone, so it pins `fixed_leading_dims` + `expected_m` and rejects replayed `M != expected_m`.
struct PrefillOutLayout {
  int32_t out_ndim = 2;
  int64_t expected_m = 0;
  Shape fixed_leading_dims;

  static PrefillOutLayout from_shape(const Shape& s) {
    PrefillOutLayout l;
    if (s.empty()) {
      return l;
    }
    l.out_ndim = static_cast<int32_t>(s.size());
    if (l.out_ndim >= 3) {
      int64_t prod = 1;
      for (size_t i = 0; i + 1 < s.size(); ++i) {
        l.fixed_leading_dims.push_back(s[i]);
        prod *= static_cast<int64_t>(s[i]);
      }
      l.expected_m = prod;
    }
    return l;
  }

  bool operator==(const PrefillOutLayout& rhs) const {
    return out_ndim == rhs.out_ndim &&
        expected_m == rhs.expected_m &&
        fixed_leading_dims == rhs.fixed_leading_dims;
  }

  Shape resolve(int64_t M, int64_t N, const char* op_name) const {
    if (out_ndim == 2) {
      return Shape{static_cast<ShapeElem>(M), static_cast<ShapeElem>(N)};
    }
    if (M != expected_m) {
      throw std::invalid_argument(
          std::string(op_name) +
          ": cannot replay fixed multi-dim output shape with changed M");
    }
    Shape out = fixed_leading_dims;
    out.push_back(static_cast<ShapeElem>(N));
    return out;
  }
};

// Zero-copy strided view for LM `[B, L, H*D]` or `[B, L, H, D]` Q/K/V inputs.
array prepare_lm_stream_view(
    const array& input,
    int64_t B,
    int64_t L,
    int64_t H,
    int64_t D,
    const Stream& s,
    cu::CommandEncoder& encoder,
    int64_t& out_batch_stride,
    int64_t& out_row_stride) {
  const int64_t hd = H * D;
  bool zero_copy_ok = false;
  int64_t rs = hd;
  int64_t bs = L * hd;
  if (input.ndim() == 3 && input.strides(2) == 1) {
    rs = (L > 1) ? input.strides(1) : hd;
    bs = (B > 1) ? input.strides(0) : (L * rs);
    zero_copy_ok = (rs >= 0 && bs >= 0);
  } else if (
      input.ndim() == 4 && input.strides(3) == 1 &&
      (H == 1 || input.strides(2) == D)) {
    rs = (L > 1) ? input.strides(1) : hd;
    bs = (B > 1) ? input.strides(0) : (L * rs);
    zero_copy_ok = (rs >= 0 && bs >= 0);
  }
  if (zero_copy_ok) {
    out_row_stride = rs;
    out_batch_stride = bs;
    return input;
  }
  array c = cu::ensure_row_contiguous_aligned<16>(input, s, encoder);
  out_row_stride = hd;
  out_batch_stride = L * hd;
  return c;
}

// ============================================================================
// Persistent Per-(Device, Stream) Workspace for Q8_0 Prefill (GS = 64)
// ============================================================================

struct Qi21Q8PrefillWorkspace {
  std::mutex mu;
  uint64_t use_gen = 0;
  size_t cap_mk = 0;
  size_t cap_sc = 0;
  std::optional<array> xq;
  std::optional<array> x_sc;

  static size_t bucket_size(
      size_t need, size_t b0, size_t b1, size_t b2, size_t b3, size_t step) {
    if (need <= b0) return b0;
    if (need <= b1) return b1;
    if (need <= b2) return b2;
    if (need <= b3) return b3;
    return ((need + step - 1) / step) * step;
  }

  void reset_locked() {
    xq.reset();
    x_sc.reset();
    cap_mk = 0;
    cap_sc = 0;
  }

  void ensure_locked(
      size_t need_mk, size_t need_sc, cu::CommandEncoder& encoder) {
    const bool alloc_mk = (need_mk > cap_mk || !xq);
    const bool alloc_sc = (need_sc > cap_sc || !x_sc);
    if (!alloc_mk && !alloc_sc) {
      return;
    }

    size_t new_cap_mk = cap_mk;
    size_t new_cap_sc = cap_sc;
    std::optional<array> new_xq;
    std::optional<array> new_x_sc;

    if (alloc_mk) {
      new_cap_mk = bucket_size(
          need_mk, 4u << 20, 16u << 20, 48u << 20, 96u << 20, 16u << 20);
      new_xq.emplace(
          alloc_persistent({static_cast<int>(new_cap_mk)}, int8, encoder));
    }
    if (alloc_sc) {
      new_cap_sc = bucket_size(need_sc, 65536, 262144, 524288, 1048576, 262144);
      new_x_sc.emplace(
          alloc_persistent({static_cast<int>(new_cap_sc)}, float32, encoder));
    }

    auto retire = [&](std::optional<array>& opt) {
      if (opt) {
        encoder.add_temporary(std::move(*opt));
        opt.reset();
      }
    };
    if (alloc_mk) {
      retire(xq);
      xq = std::move(new_xq);
      cap_mk = new_cap_mk;
    }
    if (alloc_sc) {
      retire(x_sc);
      x_sc = std::move(new_x_sc);
      cap_sc = new_cap_sc;
    }
  }
};

Qi21Q8PrefillWorkspace& get_qi21_q8_workspace(int dev, int stream_idx) {
  static std::mutex mu;
  // Intentionally leaked so GPU buffers are not destroyed during teardown.
  static auto* map = new std::unordered_map<uint64_t, Qi21Q8PrefillWorkspace>();
  static const bool registered = []() {
    mlx_cuda_register_workspace_cleaner([]() {
      std::vector<Qi21Q8PrefillWorkspace*> entries;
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

// ============================================================================
// 1. Qi21LnModCuda
// ============================================================================

class Qi21LnModCuda final : public Primitive {
 public:
  Qi21LnModCuda(
      Stream stream,
      int64_t prefix_len,
      float eps,
      bool has_prefix,
      bool precomputed,
      bool st_batched,
      bool s0_batched)
      : Primitive(stream),
        prefix_len_(prefix_len),
        eps_(eps),
        has_prefix_(has_prefix),
        precomputed_(precomputed),
        st_batched_(st_batched),
        s0_batched_(s0_batched) {}

  DEFINE_NAME(Qi21LnModCuda)

  bool is_equivalent(const Primitive& other) const override {
    const auto* rhs = dynamic_cast<const Qi21LnModCuda*>(&other);
    return rhs && rhs->prefix_len_ == prefix_len_ && rhs->eps_ == eps_ &&
        rhs->has_prefix_ == has_prefix_ && rhs->precomputed_ == precomputed_ &&
        rhs->st_batched_ == st_batched_ && rhs->s0_batched_ == s0_batched_;
  }

  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    return {inputs[0].shape()};
  }

  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error("Qi21LnModCuda requires CUDA");
  }

  void eval_gpu(
      const std::vector<array>& inputs,
      std::vector<array>& outputs) override {
    if (inputs.size() < (has_prefix_ ? 3u : 2u) || outputs.size() != 1u ||
        !is_supported_float_dtype(inputs[0].dtype())) {
      throw std::invalid_argument("Qi21LnModCuda: invalid inputs/outputs");
    }
    int32_t B = 0, S = 0, C = 0;
    if (!decompose_bsc(inputs[0], B, S, C) ||
        !validate_mod_size(inputs[1], B, C, st_batched_) ||
        (has_prefix_ && !validate_mod_size(inputs[2], B, C, s0_batched_)) ||
        outputs[0].size() != inputs[0].size()) {
      throw std::invalid_argument("Qi21LnModCuda: invalid shape");
    }

    auto& encoder = cu::get_command_encoder(stream());
    static constexpr const char* kEntries[3][2][2] = {
        {
            {"qi21_ln_mod<nv_bfloat16, false, false>",
             "qi21_ln_mod<nv_bfloat16, false, true>"},
            {"qi21_ln_mod<nv_bfloat16, true, false>",
             "qi21_ln_mod<nv_bfloat16, true, true>"},
        },
        {
            {"qi21_ln_mod<__half, false, false>",
             "qi21_ln_mod<__half, false, true>"},
            {"qi21_ln_mod<__half, true, false>",
             "qi21_ln_mod<__half, true, true>"},
        },
        {
            {"qi21_ln_mod<float, false, false>",
             "qi21_ln_mod<float, false, true>"},
            {"qi21_ln_mod<float, true, false>",
             "qi21_ln_mod<float, true, true>"},
        },
    };
    const char* entry = kEntries[float_dtype_idx(inputs[0].dtype())]
                                [has_prefix_ ? 1 : 0][precomputed_ ? 1 : 0];
    auto fn = cu::jit_kernel(encoder.device(), qwen_image_ops_source(), entry);

    array x = cu::ensure_row_contiguous_aligned<16>(inputs[0], stream(), encoder);
    array scale_t =
        cu::ensure_row_contiguous_aligned<16>(inputs[1], stream(), encoder);
    std::optional<array> scale_0;
    if (has_prefix_) {
      scale_0 =
          cu::ensure_row_contiguous_aligned<16>(inputs[2], stream(), encoder);
    }

    auto& out = outputs[0];
    out.set_data(cu::malloc_async(out.nbytes(), encoder));
    encoder.set_input_array(x);
    encoder.set_input_array(scale_t);
    if (scale_0) {
      encoder.set_input_array(*scale_0);
    }
    encoder.set_output_array(out);

    cu::KernelArgs args;
    args.append(x);
    args.append(scale_t);
    if (scale_0) {
      args.append(*scale_0);
    } else {
      args.append<CUdeviceptr>(0);
    }
    const int32_t eff_prefix = has_prefix_
        ? static_cast<int32_t>(
              std::min<int64_t>(prefix_len_, static_cast<int64_t>(S)))
        : 0;
    args.append(out);
    args.append<int32_t>(B);
    args.append<int32_t>(S);
    args.append<int32_t>(C);
    args.append<int32_t>(eff_prefix);
    args.append<int32_t>(st_batched_ ? C : 0);
    args.append<int32_t>((has_prefix_ && s0_batched_) ? C : 0);
    args.append<float>(eps_);

    const uint32_t gx = static_cast<uint32_t>(std::min<int32_t>(S, 1048576));
    encoder.add_kernel_node_raw(
        fn, dim3(gx, static_cast<uint32_t>(B), 1), dim3(256, 1, 1), {}, 0,
        args.args());
  }

 private:
  int64_t prefix_len_;
  float eps_;
  bool has_prefix_;
  bool precomputed_;
  bool st_batched_;
  bool s0_batched_;
};

// ============================================================================
// 2. Qi21LnMod4096I8Cuda
// ============================================================================

class Qi21LnMod4096I8Cuda final : public Primitive {
 public:
  Qi21LnMod4096I8Cuda(
      Stream stream,
      int64_t prefix_len,
      float eps,
      bool has_prefix,
      bool precomputed,
      bool emit_m,
      bool st_batched,
      bool s0_batched)
      : Primitive(stream),
        prefix_len_(prefix_len),
        eps_(eps),
        has_prefix_(has_prefix),
        precomputed_(precomputed),
        emit_m_(emit_m),
        st_batched_(st_batched),
        s0_batched_(s0_batched) {}

  DEFINE_NAME(Qi21LnMod4096I8Cuda)

  bool is_equivalent(const Primitive& other) const override {
    const auto* rhs = dynamic_cast<const Qi21LnMod4096I8Cuda*>(&other);
    return rhs && rhs->prefix_len_ == prefix_len_ && rhs->eps_ == eps_ &&
        rhs->has_prefix_ == has_prefix_ && rhs->precomputed_ == precomputed_ &&
        rhs->emit_m_ == emit_m_ && rhs->st_batched_ == st_batched_ &&
        rhs->s0_batched_ == s0_batched_;
  }

  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    if (inputs.empty()) {
      throw std::invalid_argument("Qi21LnMod4096I8Cuda: invalid inputs");
    }
    const uint64_t m_u64 = static_cast<uint64_t>(inputs[0].size()) / 4096u;
    if (m_u64 > static_cast<uint64_t>(kMaxTileI32)) {
      throw std::invalid_argument(
          "Qi21LnMod4096I8Cuda: output dimension overflow");
    }
    const int64_t M = static_cast<int64_t>(m_u64);
    Shape xq_shape{static_cast<ShapeElem>(M), static_cast<ShapeElem>(4096)};
    Shape sc_shape{static_cast<ShapeElem>(M), static_cast<ShapeElem>(64)};
    if (emit_m_) {
      return {inputs[0].shape(), std::move(xq_shape), std::move(sc_shape)};
    }
    return {std::move(xq_shape), std::move(sc_shape)};
  }

  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error("Qi21LnMod4096I8Cuda requires CUDA");
  }

  void eval_gpu(
      const std::vector<array>& inputs,
      std::vector<array>& outputs) override {
    if (inputs.size() < (has_prefix_ ? 3u : 2u) ||
        outputs.size() != (emit_m_ ? 3u : 2u) ||
        inputs[0].dtype() != bfloat16) {
      throw std::invalid_argument("Qi21LnMod4096I8Cuda: invalid inputs/outputs");
    }
    int32_t B = 0, S = 0, C = 0;
    if (!decompose_bsc(inputs[0], B, S, C) || C != 4096 ||
        !validate_mod_size(inputs[1], B, 4096, st_batched_) ||
        (has_prefix_ && !validate_mod_size(inputs[2], B, 4096, s0_batched_))) {
      throw std::invalid_argument("Qi21LnMod4096I8Cuda: invalid shape");
    }
    const int64_t M64 = static_cast<int64_t>(B) * static_cast<int64_t>(S);
    size_t out_idx = 0;
    array* out_m = emit_m_ ? &outputs[out_idx++] : nullptr;
    array& out_xq = outputs[out_idx++];
    array& out_x_sc = outputs[out_idx++];
    if (M64 < 1 || M64 > kMaxTileI32 ||
        (out_m && out_m->size() != inputs[0].size()) ||
        out_xq.size() != static_cast<size_t>(M64) * 4096u ||
        out_x_sc.size() != static_cast<size_t>(M64) * 64u) {
      throw std::invalid_argument("Qi21LnMod4096I8Cuda: output size mismatch");
    }

    auto& encoder = cu::get_command_encoder(stream());
    static constexpr const char* kEntries[2][2][2] = {
        {
            {"qi21_ln_mod_4096_i8<false, false, false>",
             "qi21_ln_mod_4096_i8<false, false, true>"},
            {"qi21_ln_mod_4096_i8<false, true, false>",
             "qi21_ln_mod_4096_i8<false, true, true>"},
        },
        {
            {"qi21_ln_mod_4096_i8<true, false, false>",
             "qi21_ln_mod_4096_i8<true, false, true>"},
            {"qi21_ln_mod_4096_i8<true, true, false>",
             "qi21_ln_mod_4096_i8<true, true, true>"},
        },
    };
    const char* entry =
        kEntries[has_prefix_ ? 1 : 0][precomputed_ ? 1 : 0][emit_m_ ? 1 : 0];
    auto fn = cu::jit_kernel(encoder.device(), qwen_image_ops_source(), entry);

    array x = cu::ensure_row_contiguous_aligned<16>(inputs[0], stream(), encoder);
    array scale_t =
        cu::ensure_row_contiguous_aligned<16>(inputs[1], stream(), encoder);
    std::optional<array> scale_0;
    if (has_prefix_) {
      scale_0 =
          cu::ensure_row_contiguous_aligned<16>(inputs[2], stream(), encoder);
    }

    if (out_m) {
      out_m->set_data(cu::malloc_async(out_m->nbytes(), encoder));
    }
    out_xq.set_data(cu::malloc_async(out_xq.nbytes(), encoder));
    out_x_sc.set_data(cu::malloc_async(out_x_sc.nbytes(), encoder));

    encoder.set_input_array(x);
    encoder.set_input_array(scale_t);
    if (scale_0) {
      encoder.set_input_array(*scale_0);
    }
    if (out_m) {
      encoder.set_output_array(*out_m);
    }
    encoder.set_output_array(out_xq);
    encoder.set_output_array(out_x_sc);

    cu::KernelArgs args;
    args.append(x);
    args.append(scale_t);
    if (scale_0) {
      args.append(*scale_0);
    } else {
      args.append<CUdeviceptr>(0);
    }
    if (out_m) {
      args.append(*out_m);
    } else {
      args.append<CUdeviceptr>(0);
    }
    const int32_t eff_prefix = has_prefix_
        ? static_cast<int32_t>(
              std::min<int64_t>(prefix_len_, static_cast<int64_t>(S)))
        : 0;
    args.append(out_xq);
    args.append(out_x_sc);
    args.append<int32_t>(B);
    args.append<int32_t>(S);
    args.append<int32_t>(eff_prefix);
    args.append<int32_t>(st_batched_ ? 4096 : 0);
    args.append<int32_t>((has_prefix_ && s0_batched_) ? 4096 : 0);
    args.append<float>(eps_);

    const uint32_t gx = static_cast<uint32_t>(std::min<int32_t>(S, 1048576));
    encoder.add_kernel_node_raw(
        fn, dim3(gx, static_cast<uint32_t>(B), 1), dim3(256, 1, 1), {}, 0,
        args.args());
  }

 private:
  int64_t prefix_len_;
  float eps_;
  bool has_prefix_;
  bool precomputed_;
  bool emit_m_;
  bool st_batched_;
  bool s0_batched_;
};

// ============================================================================
// 3. Qi21TanhGatedAddLnModCuda
// ============================================================================

class Qi21TanhGatedAddLnModCuda final : public Primitive {
 public:
  Qi21TanhGatedAddLnModCuda(
      Stream stream,
      int64_t prefix_len,
      float eps,
      bool has_prefix,
      bool precomputed,
      bool emit_h,
      bool emit_norm,
      uint32_t batch_flags)
      : Primitive(stream),
        prefix_len_(prefix_len),
        eps_(eps),
        has_prefix_(has_prefix),
        precomputed_(precomputed),
        emit_h_(emit_h),
        emit_norm_(emit_norm),
        batch_flags_(batch_flags) {}

  DEFINE_NAME(Qi21TanhGatedAddLnModCuda)

  bool is_equivalent(const Primitive& other) const override {
    const auto* rhs = dynamic_cast<const Qi21TanhGatedAddLnModCuda*>(&other);
    return rhs && rhs->prefix_len_ == prefix_len_ && rhs->eps_ == eps_ &&
        rhs->has_prefix_ == has_prefix_ && rhs->precomputed_ == precomputed_ &&
        rhs->emit_h_ == emit_h_ && rhs->emit_norm_ == emit_norm_ &&
        rhs->batch_flags_ == batch_flags_;
  }

  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    if (emit_h_ && emit_norm_) {
      return {inputs[0].shape(), inputs[0].shape()};
    }
    return {inputs[0].shape()};
  }

  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error("Qi21TanhGatedAddLnModCuda requires CUDA");
  }

  void eval_gpu(
      const std::vector<array>& inputs,
      std::vector<array>& outputs) override {
    const size_t expected_in = 3u + (has_prefix_ ? 1u : 0u) +
        (emit_norm_ ? (has_prefix_ ? 2u : 1u) : 0u);
    const size_t expected_out = (emit_h_ ? 1u : 0u) + (emit_norm_ ? 1u : 0u);
    if (inputs.size() != expected_in || outputs.size() != expected_out ||
        !is_supported_float_dtype(inputs[0].dtype())) {
      throw std::invalid_argument(
          "Qi21TanhGatedAddLnModCuda: invalid inputs/outputs");
    }
    int32_t B = 0, S = 0, C = 0;
    if (!decompose_bsc(inputs[0], B, S, C) ||
        inputs[1].size() != inputs[0].size()) {
      throw std::invalid_argument("Qi21TanhGatedAddLnModCuda: invalid shape");
    }
    size_t chk_idx = 2;
    if (!validate_mod_size(inputs[chk_idx++], B, C, (batch_flags_ & 1u) != 0u)) {
      throw std::invalid_argument("Qi21TanhGatedAddLnModCuda: invalid gate_t");
    }
    if (has_prefix_ &&
        !validate_mod_size(inputs[chk_idx++], B, C, (batch_flags_ & 2u) != 0u)) {
      throw std::invalid_argument("Qi21TanhGatedAddLnModCuda: invalid gate_0");
    }
    if (emit_norm_) {
      if (!validate_mod_size(
              inputs[chk_idx++], B, C, (batch_flags_ & 4u) != 0u)) {
        throw std::invalid_argument(
            "Qi21TanhGatedAddLnModCuda: invalid scale_t");
      }
      if (has_prefix_ &&
          !validate_mod_size(
              inputs[chk_idx++], B, C, (batch_flags_ & 8u) != 0u)) {
        throw std::invalid_argument(
            "Qi21TanhGatedAddLnModCuda: invalid scale_0");
      }
    }
    size_t out_idx = 0;
    array* h_out = emit_h_ ? &outputs[out_idx++] : nullptr;
    array* norm_out = emit_norm_ ? &outputs[out_idx++] : nullptr;
    if ((h_out && h_out->size() != inputs[0].size()) ||
        (norm_out && norm_out->size() != inputs[0].size())) {
      throw std::invalid_argument(
          "Qi21TanhGatedAddLnModCuda: output size mismatch");
    }

    auto& encoder = cu::get_command_encoder(stream());
    static constexpr const char* kEntries[3][2][2][3] = {
        {
            {
                {"qi21_tanh_gated_add_ln_mod<nv_bfloat16, false, false, true, false>",
                 "qi21_tanh_gated_add_ln_mod<nv_bfloat16, false, false, false, true>",
                 "qi21_tanh_gated_add_ln_mod<nv_bfloat16, false, false, true, true>"},
                {"qi21_tanh_gated_add_ln_mod<nv_bfloat16, false, true, true, false>",
                 "qi21_tanh_gated_add_ln_mod<nv_bfloat16, false, true, false, true>",
                 "qi21_tanh_gated_add_ln_mod<nv_bfloat16, false, true, true, true>"},
            },
            {
                {"qi21_tanh_gated_add_ln_mod<nv_bfloat16, true, false, true, false>",
                 "qi21_tanh_gated_add_ln_mod<nv_bfloat16, true, false, false, true>",
                 "qi21_tanh_gated_add_ln_mod<nv_bfloat16, true, false, true, true>"},
                {"qi21_tanh_gated_add_ln_mod<nv_bfloat16, true, true, true, false>",
                 "qi21_tanh_gated_add_ln_mod<nv_bfloat16, true, true, false, true>",
                 "qi21_tanh_gated_add_ln_mod<nv_bfloat16, true, true, true, true>"},
            },
        },
        {
            {
                {"qi21_tanh_gated_add_ln_mod<__half, false, false, true, false>",
                 "qi21_tanh_gated_add_ln_mod<__half, false, false, false, true>",
                 "qi21_tanh_gated_add_ln_mod<__half, false, false, true, true>"},
                {"qi21_tanh_gated_add_ln_mod<__half, false, true, true, false>",
                 "qi21_tanh_gated_add_ln_mod<__half, false, true, false, true>",
                 "qi21_tanh_gated_add_ln_mod<__half, false, true, true, true>"},
            },
            {
                {"qi21_tanh_gated_add_ln_mod<__half, true, false, true, false>",
                 "qi21_tanh_gated_add_ln_mod<__half, true, false, false, true>",
                 "qi21_tanh_gated_add_ln_mod<__half, true, false, true, true>"},
                {"qi21_tanh_gated_add_ln_mod<__half, true, true, true, false>",
                 "qi21_tanh_gated_add_ln_mod<__half, true, true, false, true>",
                 "qi21_tanh_gated_add_ln_mod<__half, true, true, true, true>"},
            },
        },
        {
            {
                {"qi21_tanh_gated_add_ln_mod<float, false, false, true, false>",
                 "qi21_tanh_gated_add_ln_mod<float, false, false, false, true>",
                 "qi21_tanh_gated_add_ln_mod<float, false, false, true, true>"},
                {"qi21_tanh_gated_add_ln_mod<float, false, true, true, false>",
                 "qi21_tanh_gated_add_ln_mod<float, false, true, false, true>",
                 "qi21_tanh_gated_add_ln_mod<float, false, true, true, true>"},
            },
            {
                {"qi21_tanh_gated_add_ln_mod<float, true, false, true, false>",
                 "qi21_tanh_gated_add_ln_mod<float, true, false, false, true>",
                 "qi21_tanh_gated_add_ln_mod<float, true, false, true, true>"},
                {"qi21_tanh_gated_add_ln_mod<float, true, true, true, false>",
                 "qi21_tanh_gated_add_ln_mod<float, true, true, false, true>",
                 "qi21_tanh_gated_add_ln_mod<float, true, true, true, true>"},
            },
        },
    };
    const int mode = (emit_h_ && emit_norm_) ? 2 : (emit_norm_ ? 1 : 0);
    const char* entry = kEntries[float_dtype_idx(inputs[0].dtype())]
                                [has_prefix_ ? 1 : 0][precomputed_ ? 1 : 0]
                                [mode];
    auto fn = cu::jit_kernel(encoder.device(), qwen_image_ops_source(), entry);

    size_t in_idx = 0;
    array x = cu::ensure_row_contiguous_aligned<16>(
        inputs[in_idx++], stream(), encoder);
    array delta = cu::ensure_row_contiguous_aligned<16>(
        inputs[in_idx++], stream(), encoder);
    array gate_t = cu::ensure_row_contiguous_aligned<16>(
        inputs[in_idx++], stream(), encoder);
    std::optional<array> gate_0;
    if (has_prefix_) {
      gate_0 = cu::ensure_row_contiguous_aligned<16>(
          inputs[in_idx++], stream(), encoder);
    }
    std::optional<array> scale_t;
    std::optional<array> scale_0;
    if (emit_norm_) {
      scale_t = cu::ensure_row_contiguous_aligned<16>(
          inputs[in_idx++], stream(), encoder);
      if (has_prefix_) {
        scale_0 = cu::ensure_row_contiguous_aligned<16>(
            inputs[in_idx++], stream(), encoder);
      }
    }

    if (h_out) {
      h_out->set_data(cu::malloc_async(h_out->nbytes(), encoder));
    }
    if (norm_out) {
      norm_out->set_data(cu::malloc_async(norm_out->nbytes(), encoder));
    }

    encoder.set_input_array(x);
    encoder.set_input_array(delta);
    encoder.set_input_array(gate_t);
    if (gate_0) encoder.set_input_array(*gate_0);
    if (scale_t) encoder.set_input_array(*scale_t);
    if (scale_0) encoder.set_input_array(*scale_0);
    if (h_out) encoder.set_output_array(*h_out);
    if (norm_out) encoder.set_output_array(*norm_out);

    cu::KernelArgs args;
    args.append(x);
    args.append(delta);
    args.append(gate_t);
    if (gate_0) {
      args.append(*gate_0);
    } else {
      args.append<CUdeviceptr>(0);
    }
    if (scale_t) {
      args.append(*scale_t);
    } else {
      args.append<CUdeviceptr>(0);
    }
    if (scale_0) {
      args.append(*scale_0);
    } else {
      args.append<CUdeviceptr>(0);
    }
    if (h_out) {
      args.append(*h_out);
    } else {
      args.append<CUdeviceptr>(0);
    }
    if (norm_out) {
      args.append(*norm_out);
    } else {
      args.append<CUdeviceptr>(0);
    }
    const int32_t eff_prefix = has_prefix_
        ? static_cast<int32_t>(
              std::min<int64_t>(prefix_len_, static_cast<int64_t>(S)))
        : 0;
    args.append<int32_t>(B);
    args.append<int32_t>(S);
    args.append<int32_t>(C);
    args.append<int32_t>(eff_prefix);
    args.append<int32_t>((batch_flags_ & 1u) ? C : 0);
    args.append<int32_t>((has_prefix_ && (batch_flags_ & 2u)) ? C : 0);
    args.append<int32_t>((emit_norm_ && (batch_flags_ & 4u)) ? C : 0);
    args.append<int32_t>(
        (emit_norm_ && has_prefix_ && (batch_flags_ & 8u)) ? C : 0);
    args.append<float>(eps_);

    const uint32_t gx = static_cast<uint32_t>(std::min<int32_t>(S, 1048576));
    encoder.add_kernel_node_raw(
        fn, dim3(gx, static_cast<uint32_t>(B), 1), dim3(256, 1, 1), {}, 0,
        args.args());
  }

 private:
  int64_t prefix_len_;
  float eps_;
  bool has_prefix_;
  bool precomputed_;
  bool emit_h_;
  bool emit_norm_;
  uint32_t batch_flags_;
};

// ============================================================================
// 4. Qi21TanhGatedAddLnMod4096I8Cuda
// ============================================================================

class Qi21TanhGatedAddLnMod4096I8Cuda final : public Primitive {
 public:
  Qi21TanhGatedAddLnMod4096I8Cuda(
      Stream stream,
      int64_t prefix_len,
      float eps,
      bool has_prefix,
      bool precomputed,
      bool emit_h,
      bool emit_m,
      uint32_t batch_flags)
      : Primitive(stream),
        prefix_len_(prefix_len),
        eps_(eps),
        has_prefix_(has_prefix),
        precomputed_(precomputed),
        emit_h_(emit_h),
        emit_m_(emit_m),
        batch_flags_(batch_flags) {}

  DEFINE_NAME(Qi21TanhGatedAddLnMod4096I8Cuda)

  bool is_equivalent(const Primitive& other) const override {
    const auto* rhs =
        dynamic_cast<const Qi21TanhGatedAddLnMod4096I8Cuda*>(&other);
    return rhs && rhs->prefix_len_ == prefix_len_ && rhs->eps_ == eps_ &&
        rhs->has_prefix_ == has_prefix_ && rhs->precomputed_ == precomputed_ &&
        rhs->emit_h_ == emit_h_ && rhs->emit_m_ == emit_m_ &&
        rhs->batch_flags_ == batch_flags_;
  }

  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    if (inputs.empty()) {
      throw std::invalid_argument(
          "Qi21TanhGatedAddLnMod4096I8Cuda: invalid inputs");
    }
    const uint64_t m_u64 = static_cast<uint64_t>(inputs[0].size()) / 4096u;
    if (m_u64 > static_cast<uint64_t>(kMaxTileI32)) {
      throw std::invalid_argument(
          "Qi21TanhGatedAddLnMod4096I8Cuda: output dimension overflow");
    }
    const int64_t M = static_cast<int64_t>(m_u64);
    std::vector<Shape> shapes;
    shapes.reserve(4);
    if (emit_h_) shapes.push_back(inputs[0].shape());
    if (emit_m_) shapes.push_back(inputs[0].shape());
    shapes.push_back(
        Shape{static_cast<ShapeElem>(M), static_cast<ShapeElem>(4096)});
    shapes.push_back(
        Shape{static_cast<ShapeElem>(M), static_cast<ShapeElem>(64)});
    return shapes;
  }

  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error("Qi21TanhGatedAddLnMod4096I8Cuda requires CUDA");
  }

  void eval_gpu(
      const std::vector<array>& inputs,
      std::vector<array>& outputs) override {
    const size_t expected_in = has_prefix_ ? 6u : 4u;
    const size_t expected_out = 2u + (emit_h_ ? 1u : 0u) + (emit_m_ ? 1u : 0u);
    if (inputs.size() != expected_in || outputs.size() != expected_out ||
        inputs[0].dtype() != bfloat16) {
      throw std::invalid_argument(
          "Qi21TanhGatedAddLnMod4096I8Cuda: invalid inputs/outputs");
    }
    int32_t B = 0, S = 0, C = 0;
    if (!decompose_bsc(inputs[0], B, S, C) || C != 4096 ||
        inputs[1].size() != inputs[0].size()) {
      throw std::invalid_argument(
          "Qi21TanhGatedAddLnMod4096I8Cuda: invalid shape");
    }
    size_t chk_idx = 2;
    if (!validate_mod_size(
            inputs[chk_idx++], B, 4096, (batch_flags_ & 1u) != 0u)) {
      throw std::invalid_argument(
          "Qi21TanhGatedAddLnMod4096I8Cuda: invalid gate_t");
    }
    if (has_prefix_ &&
        !validate_mod_size(
            inputs[chk_idx++], B, 4096, (batch_flags_ & 2u) != 0u)) {
      throw std::invalid_argument(
          "Qi21TanhGatedAddLnMod4096I8Cuda: invalid gate_0");
    }
    if (!validate_mod_size(
            inputs[chk_idx++], B, 4096, (batch_flags_ & 4u) != 0u)) {
      throw std::invalid_argument(
          "Qi21TanhGatedAddLnMod4096I8Cuda: invalid scale_t");
    }
    if (has_prefix_ &&
        !validate_mod_size(
            inputs[chk_idx++], B, 4096, (batch_flags_ & 8u) != 0u)) {
      throw std::invalid_argument(
          "Qi21TanhGatedAddLnMod4096I8Cuda: invalid scale_0");
    }
    const int64_t M64 = static_cast<int64_t>(B) * static_cast<int64_t>(S);
    size_t out_idx = 0;
    array* h_out = emit_h_ ? &outputs[out_idx++] : nullptr;
    array* m_out = emit_m_ ? &outputs[out_idx++] : nullptr;
    array& out_xq = outputs[out_idx++];
    array& out_x_sc = outputs[out_idx++];
    if (M64 < 1 || M64 > kMaxTileI32 ||
        (h_out && h_out->size() != inputs[0].size()) ||
        (m_out && m_out->size() != inputs[0].size()) ||
        out_xq.size() != static_cast<size_t>(M64) * 4096u ||
        out_x_sc.size() != static_cast<size_t>(M64) * 64u) {
      throw std::invalid_argument(
          "Qi21TanhGatedAddLnMod4096I8Cuda: output size mismatch");
    }

    auto& encoder = cu::get_command_encoder(stream());
    static constexpr const char* kEntries[2][2][2][2] = {
        {
            {
                {"qi21_tanh_gated_add_ln_mod_4096_i8<false, false, false, false>",
                 "qi21_tanh_gated_add_ln_mod_4096_i8<false, false, false, true>"},
                {"qi21_tanh_gated_add_ln_mod_4096_i8<false, false, true, false>",
                 "qi21_tanh_gated_add_ln_mod_4096_i8<false, false, true, true>"},
            },
            {
                {"qi21_tanh_gated_add_ln_mod_4096_i8<false, true, false, false>",
                 "qi21_tanh_gated_add_ln_mod_4096_i8<false, true, false, true>"},
                {"qi21_tanh_gated_add_ln_mod_4096_i8<false, true, true, false>",
                 "qi21_tanh_gated_add_ln_mod_4096_i8<false, true, true, true>"},
            },
        },
        {
            {
                {"qi21_tanh_gated_add_ln_mod_4096_i8<true, false, false, false>",
                 "qi21_tanh_gated_add_ln_mod_4096_i8<true, false, false, true>"},
                {"qi21_tanh_gated_add_ln_mod_4096_i8<true, false, true, false>",
                 "qi21_tanh_gated_add_ln_mod_4096_i8<true, false, true, true>"},
            },
            {
                {"qi21_tanh_gated_add_ln_mod_4096_i8<true, true, false, false>",
                 "qi21_tanh_gated_add_ln_mod_4096_i8<true, true, false, true>"},
                {"qi21_tanh_gated_add_ln_mod_4096_i8<true, true, true, false>",
                 "qi21_tanh_gated_add_ln_mod_4096_i8<true, true, true, true>"},
            },
        },
    };
    const char* entry = kEntries[has_prefix_ ? 1 : 0][precomputed_ ? 1 : 0]
                                [emit_h_ ? 1 : 0][emit_m_ ? 1 : 0];
    auto fn = cu::jit_kernel(encoder.device(), qwen_image_ops_source(), entry);

    size_t in_idx = 0;
    array x = cu::ensure_row_contiguous_aligned<16>(
        inputs[in_idx++], stream(), encoder);
    array delta = cu::ensure_row_contiguous_aligned<16>(
        inputs[in_idx++], stream(), encoder);
    array gate_t = cu::ensure_row_contiguous_aligned<16>(
        inputs[in_idx++], stream(), encoder);
    std::optional<array> gate_0;
    if (has_prefix_) {
      gate_0 = cu::ensure_row_contiguous_aligned<16>(
          inputs[in_idx++], stream(), encoder);
    }
    array scale_t = cu::ensure_row_contiguous_aligned<16>(
        inputs[in_idx++], stream(), encoder);
    std::optional<array> scale_0;
    if (has_prefix_) {
      scale_0 = cu::ensure_row_contiguous_aligned<16>(
          inputs[in_idx++], stream(), encoder);
    }

    if (h_out) h_out->set_data(cu::malloc_async(h_out->nbytes(), encoder));
    if (m_out) m_out->set_data(cu::malloc_async(m_out->nbytes(), encoder));
    out_xq.set_data(cu::malloc_async(out_xq.nbytes(), encoder));
    out_x_sc.set_data(cu::malloc_async(out_x_sc.nbytes(), encoder));

    encoder.set_input_array(x);
    encoder.set_input_array(delta);
    encoder.set_input_array(gate_t);
    if (gate_0) encoder.set_input_array(*gate_0);
    encoder.set_input_array(scale_t);
    if (scale_0) encoder.set_input_array(*scale_0);
    if (h_out) encoder.set_output_array(*h_out);
    if (m_out) encoder.set_output_array(*m_out);
    encoder.set_output_array(out_xq);
    encoder.set_output_array(out_x_sc);

    cu::KernelArgs args;
    args.append(x);
    args.append(delta);
    args.append(gate_t);
    if (gate_0) {
      args.append(*gate_0);
    } else {
      args.append<CUdeviceptr>(0);
    }
    args.append(scale_t);
    if (scale_0) {
      args.append(*scale_0);
    } else {
      args.append<CUdeviceptr>(0);
    }
    if (h_out) {
      args.append(*h_out);
    } else {
      args.append<CUdeviceptr>(0);
    }
    if (m_out) {
      args.append(*m_out);
    } else {
      args.append<CUdeviceptr>(0);
    }
    const int32_t eff_prefix = has_prefix_
        ? static_cast<int32_t>(
              std::min<int64_t>(prefix_len_, static_cast<int64_t>(S)))
        : 0;
    args.append(out_xq);
    args.append(out_x_sc);
    args.append<int32_t>(B);
    args.append<int32_t>(S);
    args.append<int32_t>(eff_prefix);
    args.append<int32_t>((batch_flags_ & 1u) ? 4096 : 0);
    args.append<int32_t>((has_prefix_ && (batch_flags_ & 2u)) ? 4096 : 0);
    args.append<int32_t>((batch_flags_ & 4u) ? 4096 : 0);
    args.append<int32_t>((has_prefix_ && (batch_flags_ & 8u)) ? 4096 : 0);
    args.append<float>(eps_);

    const uint32_t gx = static_cast<uint32_t>(std::min<int32_t>(S, 1048576));
    encoder.add_kernel_node_raw(
        fn, dim3(gx, static_cast<uint32_t>(B), 1), dim3(256, 1, 1), {}, 0,
        args.args());
  }

 private:
  int64_t prefix_len_;
  float eps_;
  bool has_prefix_;
  bool precomputed_;
  bool emit_h_;
  bool emit_m_;
  uint32_t batch_flags_;
};

// ============================================================================
// 5. Qi21QkvNormRopeCuda
// ============================================================================

class Qi21QkvNormRopeCuda final : public Primitive {
 public:
  Qi21QkvNormRopeCuda(
      Stream stream,
      int32_t num_heads,
      int32_t head_dim,
      float eps,
      bool has_prefix_kv)
      : Primitive(stream),
        num_heads_(num_heads),
        head_dim_(head_dim),
        eps_(eps),
        has_prefix_kv_(has_prefix_kv) {}

  DEFINE_NAME(Qi21QkvNormRopeCuda)

  bool is_equivalent(const Primitive& other) const override {
    const auto* rhs = dynamic_cast<const Qi21QkvNormRopeCuda*>(&other);
    return rhs && rhs->num_heads_ == num_heads_ &&
        rhs->head_dim_ == head_dim_ && rhs->eps_ == eps_ &&
        rhs->has_prefix_kv_ == has_prefix_kv_;
  }

  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    if (inputs.size() != (has_prefix_kv_ ? 7u : 5u) || inputs[0].ndim() != 3 ||
        (has_prefix_kv_ && inputs[5].ndim() != 4)) {
      throw std::invalid_argument("Qi21QkvNormRopeCuda: invalid inputs");
    }
    const auto B = inputs[0].shape(0);
    const auto S = inputs[0].shape(1);
    const int64_t S64 = static_cast<int64_t>(S);
    const int64_t S_prefix64 =
        has_prefix_kv_ ? static_cast<int64_t>(inputs[5].shape(2)) : 0;
    const int64_t total_s =
        checked_add_i64(S_prefix64, S64, kMaxTileI32, "Qi21QkvNormRopeCuda");
    Shape q_shape{
        B,
        static_cast<ShapeElem>(num_heads_),
        S,
        static_cast<ShapeElem>(head_dim_),
    };
    Shape kv_shape{
        B,
        static_cast<ShapeElem>(num_heads_),
        static_cast<ShapeElem>(total_s),
        static_cast<ShapeElem>(head_dim_),
    };
    return {std::move(q_shape), kv_shape, std::move(kv_shape)};
  }

  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error("Qi21QkvNormRopeCuda requires CUDA");
  }

  void eval_gpu(
      const std::vector<array>& inputs,
      std::vector<array>& outputs) override {
    const Dtype dt = inputs.empty() ? float32 : inputs[0].dtype();
    if (inputs.size() != (has_prefix_kv_ ? 7u : 5u) || outputs.size() != 3u ||
        inputs[0].ndim() != 3 || !is_supported_float_dtype(dt)) {
      throw std::invalid_argument(
          "Qi21QkvNormRopeCuda: invalid inputs/outputs");
    }
    const int64_t B64 = inputs[0].shape(0);
    const int64_t S64 = inputs[0].shape(1);
    const int64_t H64 = static_cast<int64_t>(num_heads_);
    const int64_t D64 = static_cast<int64_t>(head_dim_);
    int64_t S_prefix64 = 0;
    if (has_prefix_kv_) {
      if (inputs[5].dtype() != dt || inputs[6].dtype() != dt ||
          inputs[5].ndim() != 4 || inputs[6].ndim() != 4 ||
          inputs[5].shape() != inputs[6].shape() ||
          inputs[5].shape(0) != B64 || inputs[5].shape(1) != H64 ||
          inputs[5].shape(3) != D64) {
        throw std::invalid_argument(
            "Qi21QkvNormRopeCuda: invalid prefix KV shape or dtype");
      }
      S_prefix64 = inputs[5].shape(2);
    }
    if (B64 < 1 || B64 > 65535 || S64 < 1 || S64 > kMaxTileI32 ||
        S_prefix64 < 0 || S_prefix64 > kMaxTileI32 - S64 ||
        inputs[0].shape(2) != 3LL * H64 * D64 || inputs[1].dtype() != dt ||
        inputs[1].ndim() != 1 || inputs[1].shape(0) != D64 ||
        inputs[2].dtype() != dt || inputs[2].ndim() != 1 ||
        inputs[2].shape(0) != D64 ||
        !validate_rope_table(inputs[3], S64, D64 / 2) ||
        !validate_rope_table(inputs[4], S64, D64 / 2)) {
      throw std::invalid_argument("Qi21QkvNormRopeCuda: invalid shape");
    }
    const size_t q_elems = static_cast<size_t>(B64) * static_cast<size_t>(H64) *
        static_cast<size_t>(S64) * static_cast<size_t>(D64);
    const size_t kv_elems = static_cast<size_t>(B64) * static_cast<size_t>(H64) *
        static_cast<size_t>(S_prefix64 + S64) * static_cast<size_t>(D64);
    if (outputs[0].size() != q_elems || outputs[1].size() != kv_elems ||
        outputs[2].size() != kv_elems) {
      throw std::invalid_argument("Qi21QkvNormRopeCuda: output size mismatch");
    }

    const bool splice_prefix = has_prefix_kv_ && S_prefix64 > 0;
    auto& encoder = cu::get_command_encoder(stream());
    static constexpr const char* kEntries[3][2] = {
        {"qi21_qkv_norm_rope<nv_bfloat16, false>",
         "qi21_qkv_norm_rope<nv_bfloat16, true>"},
        {"qi21_qkv_norm_rope<__half, false>",
         "qi21_qkv_norm_rope<__half, true>"},
        {"qi21_qkv_norm_rope<float, false>",
         "qi21_qkv_norm_rope<float, true>"},
    };
    const char* entry =
        kEntries[float_dtype_idx(dt)][splice_prefix ? 1 : 0];
    auto fn = cu::jit_kernel(encoder.device(), qwen_image_ops_source(), entry);

    array qkv =
        cu::ensure_row_contiguous_aligned<16>(inputs[0], stream(), encoder);
    array norm_q_w =
        cu::ensure_row_contiguous_aligned<16>(inputs[1], stream(), encoder);
    array norm_k_w =
        cu::ensure_row_contiguous_aligned<16>(inputs[2], stream(), encoder);
    array cos_arr =
        cu::ensure_row_contiguous_aligned<16>(inputs[3], stream(), encoder);
    array sin_arr =
        cu::ensure_row_contiguous_aligned<16>(inputs[4], stream(), encoder);
    std::optional<array> prefix_k;
    std::optional<array> prefix_v;
    if (splice_prefix) {
      prefix_k =
          cu::ensure_row_contiguous_aligned<16>(inputs[5], stream(), encoder);
      prefix_v =
          cu::ensure_row_contiguous_aligned<16>(inputs[6], stream(), encoder);
    }

    for (auto& o : outputs) {
      o.set_data(cu::malloc_async(o.nbytes(), encoder));
    }

    encoder.set_input_array(qkv);
    encoder.set_input_array(norm_q_w);
    encoder.set_input_array(norm_k_w);
    encoder.set_input_array(cos_arr);
    encoder.set_input_array(sin_arr);
    if (splice_prefix) {
      encoder.set_input_array(*prefix_k);
      encoder.set_input_array(*prefix_v);
    }
    encoder.set_output_array(outputs[0]);
    encoder.set_output_array(outputs[1]);
    encoder.set_output_array(outputs[2]);

    const int32_t B = static_cast<int32_t>(B64);
    const int32_t S = static_cast<int32_t>(S64);
    const int32_t S_prefix = static_cast<int32_t>(S_prefix64);

    cu::KernelArgs args;
    args.append(qkv);
    args.append(norm_q_w);
    args.append(norm_k_w);
    args.append(cos_arr);
    args.append(sin_arr);
    if (splice_prefix) {
      args.append(*prefix_k);
      args.append(*prefix_v);
    } else {
      args.append<CUdeviceptr>(0);
      args.append<CUdeviceptr>(0);
    }
    args.append(outputs[0]);
    args.append(outputs[1]);
    args.append(outputs[2]);
    args.append<int32_t>(B);
    args.append<int32_t>(num_heads_);
    args.append<int32_t>(head_dim_);
    args.append<int32_t>(S);
    args.append<int32_t>(S_prefix);
    args.append<float>(eps_);

    const uint32_t gx = static_cast<uint32_t>(S_prefix + S);
    const uint32_t gy = static_cast<uint32_t>((num_heads_ + 3) / 4);
    encoder.add_kernel_node_raw(
        fn, dim3(gx, gy, static_cast<uint32_t>(B)), dim3(128, 1, 1), {}, 0,
        args.args());
  }

 private:
  int32_t num_heads_;
  int32_t head_dim_;
  float eps_;
  bool has_prefix_kv_;
};

// ============================================================================
// 6. Qi21BhsdToI8Cuda (Single & Pair Mode, Zero-Copy BSHD Detection)
// ============================================================================

class Qi21BhsdToI8Cuda final : public Primitive {
 public:
  Qi21BhsdToI8Cuda(Stream stream, bool pair_mode)
      : Primitive(stream), pair_mode_(pair_mode) {}

  DEFINE_NAME(Qi21BhsdToI8Cuda)

  bool is_equivalent(const Primitive& other) const override {
    const auto* rhs = dynamic_cast<const Qi21BhsdToI8Cuda*>(&other);
    return rhs && rhs->pair_mode_ == pair_mode_;
  }

  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    if (inputs.empty() || inputs[0].ndim() != 4) {
      throw std::invalid_argument("Qi21BhsdToI8Cuda: invalid inputs");
    }
    const int64_t B = pair_mode_ ? 2 : inputs[0].shape(0);
    const int64_t H = inputs[0].shape(1);
    const int64_t S = inputs[0].shape(2);
    const int64_t M = checked_mul_i64(B, S, kMaxTileI32, "Qi21BhsdToI8Cuda");
    const int64_t H128 = checked_mul_i64(H, 128, kMaxI32, "Qi21BhsdToI8Cuda");
    const int64_t H2 = checked_mul_i64(H, 2, kMaxI32, "Qi21BhsdToI8Cuda");
    return {
        Shape{static_cast<ShapeElem>(M), static_cast<ShapeElem>(H128)},
        Shape{static_cast<ShapeElem>(M), static_cast<ShapeElem>(H2)},
    };
  }

  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error("Qi21BhsdToI8Cuda requires CUDA");
  }

  void eval_gpu(
      const std::vector<array>& inputs,
      std::vector<array>& outputs) override {
    if (inputs.size() < (pair_mode_ ? 2u : 1u) || outputs.size() != 2u ||
        inputs[0].ndim() != 4 || inputs[0].shape(3) != 128 ||
        inputs[0].dtype() != bfloat16) {
      throw std::invalid_argument("Qi21BhsdToI8Cuda: invalid inputs/outputs");
    }
    const int64_t B64 = inputs[0].shape(0);
    const int64_t H64 = inputs[0].shape(1);
    const int64_t S64 = inputs[0].shape(2);
    if (H64 < 1 || H64 > std::min<int64_t>(kMaxI32 / 128, 65535LL * 4LL) ||
        S64 < 1 || S64 > kMaxGridStrideI32) {
      throw std::invalid_argument("Qi21BhsdToI8Cuda: invalid shape");
    }
    if (pair_mode_) {
      if (B64 != 1 || S64 > kMaxGridStrideI32 / 2 ||
          inputs[1].shape() != inputs[0].shape() ||
          inputs[1].dtype() != bfloat16) {
        throw std::invalid_argument("Qi21BhsdToI8Cuda: invalid pair shape");
      }
    } else if (B64 < 1 || B64 > kMaxGridStrideI32 / S64) {
      throw std::invalid_argument("Qi21BhsdToI8Cuda: invalid batch shape");
    }
    const int64_t M64 = pair_mode_ ? (2 * S64) : (B64 * S64);
    auto& out_xq = outputs[0];
    auto& out_x_sc = outputs[1];
    if (out_xq.size() != static_cast<size_t>(M64) * static_cast<size_t>(H64) * 128u ||
        out_x_sc.size() != static_cast<size_t>(M64) * static_cast<size_t>(H64) * 2u) {
      throw std::invalid_argument("Qi21BhsdToI8Cuda: output size mismatch");
    }

    auto& encoder = cu::get_command_encoder(stream());
    const bool x0_is_bshd = is_physical_bshd_128(inputs[0]);
    static constexpr const char* kEntries[2][2] = {
        {"qi21_bhsd_to_i8<false, false>", "qi21_bhsd_to_i8<false, true>"},
        {"qi21_bhsd_to_i8<true, false>", "qi21_bhsd_to_i8<true, true>"},
    };
    const char* entry = kEntries[pair_mode_ ? 1 : 0][x0_is_bshd ? 1 : 0];
    auto fn = cu::jit_kernel(encoder.device(), qwen_image_ops_source(), entry);

    array x0 = x0_is_bshd
        ? inputs[0]
        : cu::ensure_row_contiguous_aligned<16>(inputs[0], stream(), encoder);

    bool x1_is_bshd = false;
    std::optional<array> x1;
    if (pair_mode_) {
      x1_is_bshd = is_physical_bshd_128(inputs[1]);
      x1 = x1_is_bshd
          ? inputs[1]
          : cu::ensure_row_contiguous_aligned<16>(inputs[1], stream(), encoder);
    }

    out_xq.set_data(cu::malloc_async(out_xq.nbytes(), encoder));
    out_x_sc.set_data(cu::malloc_async(out_x_sc.nbytes(), encoder));

    encoder.set_input_array(x0);
    if (x1) {
      encoder.set_input_array(*x1);
    }
    encoder.set_output_array(out_xq);
    encoder.set_output_array(out_x_sc);

    const int32_t B = static_cast<int32_t>(B64);
    const int32_t H = static_cast<int32_t>(H64);
    const int32_t S = static_cast<int32_t>(S64);
    const int32_t M = static_cast<int32_t>(M64);

    cu::KernelArgs args;
    args.append(x0);
    if (x1) {
      args.append(*x1);
    } else {
      args.append<CUdeviceptr>(0);
    }
    args.append(out_xq);
    args.append(out_x_sc);
    args.append<int32_t>(B);
    args.append<int32_t>(H);
    args.append<int32_t>(S);
    args.append<int32_t>(x1_is_bshd ? 1 : 0);

    const uint32_t gx = static_cast<uint32_t>(std::min<int32_t>(M, 1048576));
    const uint32_t gy = static_cast<uint32_t>((H + 3) / 4);
    encoder.add_kernel_node_raw(
        fn, dim3(gx, gy, 1), dim3(128, 1, 1), {}, 0, args.args());
  }

 private:
  bool pair_mode_;
};

// ============================================================================
// 7. Qi21LmQkNormMropeCuda (Zero-Copy Strided Q/K/V)
// ============================================================================

class Qi21LmQkNormMropeCuda final : public Primitive {
 public:
  Qi21LmQkNormMropeCuda(
      Stream stream,
      int32_t h_q,
      int32_t h_kv,
      int32_t head_dim,
      float eps)
      : Primitive(stream),
        h_q_(h_q),
        h_kv_(h_kv),
        head_dim_(head_dim),
        eps_(eps) {}

  DEFINE_NAME(Qi21LmQkNormMropeCuda)

  bool is_equivalent(const Primitive& other) const override {
    const auto* rhs = dynamic_cast<const Qi21LmQkNormMropeCuda*>(&other);
    return rhs && rhs->h_q_ == h_q_ && rhs->h_kv_ == h_kv_ &&
        rhs->head_dim_ == head_dim_ && rhs->eps_ == eps_;
  }

  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    const auto B = inputs[0].shape(0);
    const auto L = inputs[0].shape(1);
    Shape q_shape{
        B,
        static_cast<ShapeElem>(h_q_),
        L,
        static_cast<ShapeElem>(head_dim_),
    };
    Shape kv_shape{
        B,
        static_cast<ShapeElem>(h_kv_),
        L,
        static_cast<ShapeElem>(head_dim_),
    };
    return {std::move(q_shape), kv_shape, std::move(kv_shape)};
  }

  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error("Qi21LmQkNormMropeCuda requires CUDA");
  }

  void eval_gpu(
      const std::vector<array>& inputs,
      std::vector<array>& outputs) override {
    if (inputs.size() != 7u || outputs.size() != 3u ||
        !is_supported_float_dtype(inputs[0].dtype())) {
      throw std::invalid_argument(
          "Qi21LmQkNormMropeCuda: invalid inputs/outputs");
    }
    const int64_t B64 = inputs[0].shape(0);
    const int64_t L64 = inputs[0].shape(1);
    const int64_t Hq64 = static_cast<int64_t>(h_q_);
    const int64_t Hkv64 = static_cast<int64_t>(h_kv_);
    const int64_t D64 = static_cast<int64_t>(head_dim_);
    const Dtype dt = inputs[0].dtype();
    if (B64 < 1 || B64 > 65535 || L64 < 1 || L64 > kMaxTileI32 ||
        !validate_stream_qkv(inputs[0], dt, B64, L64, Hq64, D64) ||
        !validate_stream_qkv(inputs[1], dt, B64, L64, Hkv64, D64) ||
        !validate_stream_qkv(inputs[2], dt, B64, L64, Hkv64, D64) ||
        inputs[3].dtype() != dt || inputs[3].ndim() != 1 ||
        inputs[3].shape(0) != D64 || inputs[4].dtype() != dt ||
        inputs[4].ndim() != 1 || inputs[4].shape(0) != D64) {
      throw std::invalid_argument("Qi21LmQkNormMropeCuda: invalid shape");
    }
    bool cos_batched = false;
    bool full_table = false;
    if (inputs[5].shape() != inputs[6].shape() ||
        inputs[6].dtype() != float32 ||
        !validate_lm_rope_table(
            inputs[5], B64, L64, D64, cos_batched, full_table)) {
      throw std::invalid_argument(
          "Qi21LmQkNormMropeCuda: invalid cos/sin RoPE table");
    }
    const size_t q_elems = static_cast<size_t>(B64) * static_cast<size_t>(Hq64) *
        static_cast<size_t>(L64) * static_cast<size_t>(D64);
    const size_t kv_elems = static_cast<size_t>(B64) *
        static_cast<size_t>(Hkv64) * static_cast<size_t>(L64) *
        static_cast<size_t>(D64);
    if (outputs[0].size() != q_elems || outputs[1].size() != kv_elems ||
        outputs[2].size() != kv_elems) {
      throw std::invalid_argument(
          "Qi21LmQkNormMropeCuda: output size mismatch");
    }

    auto& encoder = cu::get_command_encoder(stream());
    static constexpr const char* kEntries[3][2] = {
        {"qi21_lm_qk_norm_mrope<nv_bfloat16, false>",
         "qi21_lm_qk_norm_mrope<nv_bfloat16, true>"},
        {"qi21_lm_qk_norm_mrope<__half, false>",
         "qi21_lm_qk_norm_mrope<__half, true>"},
        {"qi21_lm_qk_norm_mrope<float, false>",
         "qi21_lm_qk_norm_mrope<float, true>"},
    };
    const char* entry =
        kEntries[float_dtype_idx(dt)][full_table ? 1 : 0];
    auto fn = cu::jit_kernel(encoder.device(), qwen_image_ops_source(), entry);

    int64_t q_bs = 0, q_rs = 0;
    int64_t k_bs = 0, k_rs = 0;
    int64_t v_bs = 0, v_rs = 0;
    array q = prepare_lm_stream_view(
        inputs[0], B64, L64, h_q_, head_dim_, stream(), encoder, q_bs, q_rs);
    array k = prepare_lm_stream_view(
        inputs[1], B64, L64, h_kv_, head_dim_, stream(), encoder, k_bs, k_rs);
    array v = prepare_lm_stream_view(
        inputs[2], B64, L64, h_kv_, head_dim_, stream(), encoder, v_bs, v_rs);
    array q_norm_w =
        cu::ensure_row_contiguous_aligned<16>(inputs[3], stream(), encoder);
    array k_norm_w =
        cu::ensure_row_contiguous_aligned<16>(inputs[4], stream(), encoder);
    array cos_arr =
        cu::ensure_row_contiguous_aligned<16>(inputs[5], stream(), encoder);
    array sin_arr =
        cu::ensure_row_contiguous_aligned<16>(inputs[6], stream(), encoder);

    for (auto& o : outputs) {
      o.set_data(cu::malloc_async(o.nbytes(), encoder));
    }

    encoder.set_input_array(q);
    encoder.set_input_array(k);
    encoder.set_input_array(v);
    encoder.set_input_array(q_norm_w);
    encoder.set_input_array(k_norm_w);
    encoder.set_input_array(cos_arr);
    encoder.set_input_array(sin_arr);
    encoder.set_output_array(outputs[0]);
    encoder.set_output_array(outputs[1]);
    encoder.set_output_array(outputs[2]);

    cu::KernelArgs args;
    args.append(q);
    args.append(k);
    args.append(v);
    args.append(q_norm_w);
    args.append(k_norm_w);
    args.append(cos_arr);
    args.append(sin_arr);
    args.append(outputs[0]);
    args.append(outputs[1]);
    args.append(outputs[2]);
    args.append<int32_t>(static_cast<int32_t>(B64));
    args.append<int32_t>(static_cast<int32_t>(L64));
    args.append<int32_t>(h_q_);
    args.append<int32_t>(h_kv_);
    args.append<int32_t>(head_dim_);
    args.append<int32_t>(cos_batched ? 1 : 0);
    args.append<int64_t>(q_bs);
    args.append<int64_t>(q_rs);
    args.append<int64_t>(k_bs);
    args.append<int64_t>(k_rs);
    args.append<int64_t>(v_bs);
    args.append<int64_t>(v_rs);
    args.append<float>(eps_);

    const uint32_t gy = static_cast<uint32_t>((h_q_ + h_kv_ + 3) / 4);
    encoder.add_kernel_node_raw(
        fn,
        dim3(static_cast<uint32_t>(L64), gy, static_cast<uint32_t>(B64)),
        dim3(128, 1, 1),
        {},
        0,
        args.args());
  }

 private:
  int32_t h_q_;
  int32_t h_kv_;
  int32_t head_dim_;
  float eps_;
};

// ============================================================================
// 8. Qi21BiasGeluApproxCuda
// ============================================================================

class Qi21BiasGeluApproxCuda final : public Primitive {
 public:
  Qi21BiasGeluApproxCuda(Stream stream, bool has_bias)
      : Primitive(stream), has_bias_(has_bias) {}

  DEFINE_NAME(Qi21BiasGeluApproxCuda)

  bool is_equivalent(const Primitive& other) const override {
    const auto* rhs = dynamic_cast<const Qi21BiasGeluApproxCuda*>(&other);
    return rhs && rhs->has_bias_ == has_bias_;
  }

  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    return {inputs[0].shape()};
  }

  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error("Qi21BiasGeluApproxCuda requires CUDA");
  }

  void eval_gpu(
      const std::vector<array>& inputs,
      std::vector<array>& outputs) override {
    if (inputs.size() < (has_bias_ ? 2u : 1u) || outputs.size() != 1u ||
        inputs[0].ndim() < 1 || inputs[0].size() == 0 ||
        !is_supported_float_dtype(inputs[0].dtype())) {
      throw std::invalid_argument(
          "Qi21BiasGeluApproxCuda: invalid inputs/outputs");
    }
    const int64_t N64 = inputs[0].shape(-1);
    if (N64 < 1 || N64 > kMaxTileI32 / 2 ||
        (inputs[0].size() % static_cast<size_t>(N64)) != 0u ||
        (has_bias_ && inputs[1].size() != static_cast<size_t>(N64)) ||
        outputs[0].size() != inputs[0].size()) {
      throw std::invalid_argument("Qi21BiasGeluApproxCuda: invalid shape");
    }

    auto& encoder = cu::get_command_encoder(stream());
    static constexpr const char* kEntries[3][2] = {
        {"qi21_bias_gelu_approx<nv_bfloat16, false>",
         "qi21_bias_gelu_approx<nv_bfloat16, true>"},
        {"qi21_bias_gelu_approx<__half, false>",
         "qi21_bias_gelu_approx<__half, true>"},
        {"qi21_bias_gelu_approx<float, false>",
         "qi21_bias_gelu_approx<float, true>"},
    };
    const char* entry =
        kEntries[float_dtype_idx(inputs[0].dtype())][has_bias_ ? 1 : 0];
    auto fn = cu::jit_kernel(encoder.device(), qwen_image_ops_source(), entry);

    array x = cu::ensure_row_contiguous_aligned<16>(inputs[0], stream(), encoder);
    std::optional<array> bias;
    if (has_bias_) {
      bias =
          cu::ensure_row_contiguous_aligned<16>(inputs[1], stream(), encoder);
    }

    auto& out = outputs[0];
    out.set_data(cu::malloc_async(out.nbytes(), encoder));
    encoder.set_input_array(x);
    if (bias) {
      encoder.set_input_array(*bias);
    }
    encoder.set_output_array(out);

    const int32_t N = static_cast<int32_t>(N64);
    const int64_t M =
        static_cast<int64_t>(x.size() / static_cast<size_t>(N));

    cu::KernelArgs args;
    args.append(x);
    if (bias) {
      args.append(*bias);
    } else {
      args.append<CUdeviceptr>(0);
    }
    args.append(out);
    args.append<int64_t>(M);
    args.append<int32_t>(N);

    const Dtype dt = x.dtype();
    int32_t n_vec = N;
    if ((dt == bfloat16 || dt == float16) && (N & 7) == 0) {
      n_vec = N >> 3;
    } else if (dt == float32 && (N & 3) == 0) {
      n_vec = N >> 2;
    }
    const uint32_t gx =
        static_cast<uint32_t>(std::max<int32_t>(1, (n_vec + 255) / 256));
    const uint32_t gy =
        static_cast<uint32_t>(std::min<int64_t>(M, 65535));
    encoder.add_kernel_node_raw(
        fn, dim3(gx, gy, 1), dim3(256, 1, 1), {}, 0, args.args());
  }

 private:
  bool has_bias_;
};

// ============================================================================
// 9. Qi21VaeRmsNormSiluCuda
// ============================================================================

class Qi21VaeRmsNormSiluCuda final : public Primitive {
 public:
  Qi21VaeRmsNormSiluCuda(
      Stream stream,
      float eps,
      bool has_bias,
      bool has_residual,
      bool apply_silu,
      bool emit_h)
      : Primitive(stream),
        eps_(eps),
        has_bias_(has_bias),
        has_residual_(has_residual),
        apply_silu_(apply_silu),
        emit_h_(emit_h) {}

  DEFINE_NAME(Qi21VaeRmsNormSiluCuda)

  bool is_equivalent(const Primitive& other) const override {
    const auto* rhs = dynamic_cast<const Qi21VaeRmsNormSiluCuda*>(&other);
    return rhs && rhs->eps_ == eps_ && rhs->has_bias_ == has_bias_ &&
        rhs->has_residual_ == has_residual_ &&
        rhs->apply_silu_ == apply_silu_ && rhs->emit_h_ == emit_h_;
  }

  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    if (emit_h_) {
      return {inputs[0].shape(), inputs[0].shape()};
    }
    return {inputs[0].shape()};
  }

  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error("Qi21VaeRmsNormSiluCuda requires CUDA");
  }

  void eval_gpu(
      const std::vector<array>& inputs,
      std::vector<array>& outputs) override {
    const size_t expected_in =
        2u + (has_bias_ ? 1u : 0u) + (has_residual_ ? 1u : 0u);
    const size_t expected_out = emit_h_ ? 2u : 1u;
    if (inputs.size() != expected_in || outputs.size() != expected_out ||
        inputs[0].ndim() < 1 || inputs[0].size() == 0 ||
        !is_supported_float_dtype(inputs[0].dtype())) {
      throw std::invalid_argument(
          "Qi21VaeRmsNormSiluCuda: invalid inputs/outputs");
    }
    const int64_t C64 = inputs[0].shape(-1);
    if (C64 < 1 || C64 > kMaxTileI32 ||
        (inputs[0].size() % static_cast<size_t>(C64)) != 0u ||
        inputs[1].size() != static_cast<size_t>(C64)) {
      throw std::invalid_argument("Qi21VaeRmsNormSiluCuda: invalid shape");
    }
    size_t chk_idx = 2;
    if (has_bias_ && inputs[chk_idx++].size() != static_cast<size_t>(C64)) {
      throw std::invalid_argument("Qi21VaeRmsNormSiluCuda: invalid bias");
    }
    if (has_residual_ && inputs[chk_idx++].size() != inputs[0].size()) {
      throw std::invalid_argument("Qi21VaeRmsNormSiluCuda: invalid residual");
    }
    array* h_out = emit_h_ ? &outputs[0] : nullptr;
    array& norm_out = emit_h_ ? outputs[1] : outputs[0];
    if ((h_out && h_out->size() != inputs[0].size()) ||
        norm_out.size() != inputs[0].size()) {
      throw std::invalid_argument(
          "Qi21VaeRmsNormSiluCuda: output size mismatch");
    }

    auto& encoder = cu::get_command_encoder(stream());
    static constexpr const char* kEntries[3][2][2][2][2] = {
        {
            {
                {
                    {"qi21_vae_rmsnorm_silu<nv_bfloat16, false, false, false, false>",
                     "qi21_vae_rmsnorm_silu<nv_bfloat16, false, false, false, true>"},
                    {"qi21_vae_rmsnorm_silu<nv_bfloat16, false, false, true, false>",
                     "qi21_vae_rmsnorm_silu<nv_bfloat16, false, false, true, true>"},
                },
                {
                    {"qi21_vae_rmsnorm_silu<nv_bfloat16, false, true, false, false>",
                     "qi21_vae_rmsnorm_silu<nv_bfloat16, false, true, false, true>"},
                    {"qi21_vae_rmsnorm_silu<nv_bfloat16, false, true, true, false>",
                     "qi21_vae_rmsnorm_silu<nv_bfloat16, false, true, true, true>"},
                },
            },
            {
                {
                    {"qi21_vae_rmsnorm_silu<nv_bfloat16, true, false, false, false>",
                     "qi21_vae_rmsnorm_silu<nv_bfloat16, true, false, false, true>"},
                    {"qi21_vae_rmsnorm_silu<nv_bfloat16, true, false, true, false>",
                     "qi21_vae_rmsnorm_silu<nv_bfloat16, true, false, true, true>"},
                },
                {
                    {"qi21_vae_rmsnorm_silu<nv_bfloat16, true, true, false, false>",
                     "qi21_vae_rmsnorm_silu<nv_bfloat16, true, true, false, true>"},
                    {"qi21_vae_rmsnorm_silu<nv_bfloat16, true, true, true, false>",
                     "qi21_vae_rmsnorm_silu<nv_bfloat16, true, true, true, true>"},
                },
            },
        },
        {
            {
                {
                    {"qi21_vae_rmsnorm_silu<__half, false, false, false, false>",
                     "qi21_vae_rmsnorm_silu<__half, false, false, false, true>"},
                    {"qi21_vae_rmsnorm_silu<__half, false, false, true, false>",
                     "qi21_vae_rmsnorm_silu<__half, false, false, true, true>"},
                },
                {
                    {"qi21_vae_rmsnorm_silu<__half, false, true, false, false>",
                     "qi21_vae_rmsnorm_silu<__half, false, true, false, true>"},
                    {"qi21_vae_rmsnorm_silu<__half, false, true, true, false>",
                     "qi21_vae_rmsnorm_silu<__half, false, true, true, true>"},
                },
            },
            {
                {
                    {"qi21_vae_rmsnorm_silu<__half, true, false, false, false>",
                     "qi21_vae_rmsnorm_silu<__half, true, false, false, true>"},
                    {"qi21_vae_rmsnorm_silu<__half, true, false, true, false>",
                     "qi21_vae_rmsnorm_silu<__half, true, false, true, true>"},
                },
                {
                    {"qi21_vae_rmsnorm_silu<__half, true, true, false, false>",
                     "qi21_vae_rmsnorm_silu<__half, true, true, false, true>"},
                    {"qi21_vae_rmsnorm_silu<__half, true, true, true, false>",
                     "qi21_vae_rmsnorm_silu<__half, true, true, true, true>"},
                },
            },
        },
        {
            {
                {
                    {"qi21_vae_rmsnorm_silu<float, false, false, false, false>",
                     "qi21_vae_rmsnorm_silu<float, false, false, false, true>"},
                    {"qi21_vae_rmsnorm_silu<float, false, false, true, false>",
                     "qi21_vae_rmsnorm_silu<float, false, false, true, true>"},
                },
                {
                    {"qi21_vae_rmsnorm_silu<float, false, true, false, false>",
                     "qi21_vae_rmsnorm_silu<float, false, true, false, true>"},
                    {"qi21_vae_rmsnorm_silu<float, false, true, true, false>",
                     "qi21_vae_rmsnorm_silu<float, false, true, true, true>"},
                },
            },
            {
                {
                    {"qi21_vae_rmsnorm_silu<float, true, false, false, false>",
                     "qi21_vae_rmsnorm_silu<float, true, false, false, true>"},
                    {"qi21_vae_rmsnorm_silu<float, true, false, true, false>",
                     "qi21_vae_rmsnorm_silu<float, true, false, true, true>"},
                },
                {
                    {"qi21_vae_rmsnorm_silu<float, true, true, false, false>",
                     "qi21_vae_rmsnorm_silu<float, true, true, false, true>"},
                    {"qi21_vae_rmsnorm_silu<float, true, true, true, false>",
                     "qi21_vae_rmsnorm_silu<float, true, true, true, true>"},
                },
            },
        },
    };
    const char* entry = kEntries[float_dtype_idx(inputs[0].dtype())]
                                [has_bias_ ? 1 : 0][has_residual_ ? 1 : 0]
                                [apply_silu_ ? 1 : 0][emit_h_ ? 1 : 0];
    auto fn = cu::jit_kernel(encoder.device(), qwen_image_ops_source(), entry);

    size_t in_idx = 0;
    array x = cu::ensure_row_contiguous_aligned<16>(
        inputs[in_idx++], stream(), encoder);
    array gamma = cu::ensure_row_contiguous_aligned<16>(
        inputs[in_idx++], stream(), encoder);
    std::optional<array> bias;
    if (has_bias_) {
      bias = cu::ensure_row_contiguous_aligned<16>(
          inputs[in_idx++], stream(), encoder);
    }
    std::optional<array> res;
    if (has_residual_) {
      res = cu::ensure_row_contiguous_aligned<16>(
          inputs[in_idx++], stream(), encoder);
    }

    if (h_out) {
      h_out->set_data(cu::malloc_async(h_out->nbytes(), encoder));
    }
    norm_out.set_data(cu::malloc_async(norm_out.nbytes(), encoder));

    encoder.set_input_array(x);
    encoder.set_input_array(gamma);
    if (bias) encoder.set_input_array(*bias);
    if (res) encoder.set_input_array(*res);
    if (h_out) encoder.set_output_array(*h_out);
    encoder.set_output_array(norm_out);

    const int32_t C = static_cast<int32_t>(C64);
    const int64_t N =
        static_cast<int64_t>(x.size() / static_cast<size_t>(C));

    cu::KernelArgs args;
    args.append(x);
    args.append(gamma);
    if (bias) {
      args.append(*bias);
    } else {
      args.append<CUdeviceptr>(0);
    }
    if (res) {
      args.append(*res);
    } else {
      args.append<CUdeviceptr>(0);
    }
    if (h_out) {
      args.append(*h_out);
    } else {
      args.append<CUdeviceptr>(0);
    }
    args.append(norm_out);
    args.append<int64_t>(N);
    args.append<int32_t>(C);
    args.append<float>(eps_);

    if (C <= 1152) {
      const uint32_t gx = static_cast<uint32_t>(
          std::min<int64_t>((N + 3) / 4, 1048576));
      encoder.add_kernel_node_raw(
          fn, dim3(gx, 1, 1), dim3(128, 1, 1), {}, 0, args.args());
    } else {
      const uint32_t gx =
          static_cast<uint32_t>(std::min<int64_t>(N, 1048576));
      encoder.add_kernel_node_raw(
          fn, dim3(gx, 1, 1), dim3(256, 1, 1), {}, 0, args.args());
    }
  }

 private:
  float eps_;
  bool has_bias_;
  bool has_residual_;
  bool apply_silu_;
  bool emit_h_;
};

// ============================================================================
// 10. Qi21ToRgbU8Cuda
// ============================================================================

class Qi21ToRgbU8Cuda final : public Primitive {
 public:
  explicit Qi21ToRgbU8Cuda(Stream stream) : Primitive(stream) {}

  DEFINE_NAME(Qi21ToRgbU8Cuda)

  bool is_equivalent(const Primitive& other) const override {
    return typeid(*this) == typeid(other);
  }

  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    return {inputs[0].shape()};
  }

  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error("Qi21ToRgbU8Cuda requires CUDA");
  }

  void eval_gpu(
      const std::vector<array>& inputs,
      std::vector<array>& outputs) override {
    if (inputs.size() != 1u || outputs.size() != 1u || inputs[0].size() == 0 ||
        !is_supported_float_dtype(inputs[0].dtype()) ||
        outputs[0].size() != inputs[0].size()) {
      throw std::invalid_argument("Qi21ToRgbU8Cuda: invalid inputs/outputs");
    }

    auto& encoder = cu::get_command_encoder(stream());
    static constexpr const char* kEntries[3] = {
        "qi21_to_rgb_u8<nv_bfloat16>",
        "qi21_to_rgb_u8<__half>",
        "qi21_to_rgb_u8<float>",
    };
    auto fn = cu::jit_kernel(
        encoder.device(), qwen_image_ops_source(),
        kEntries[float_dtype_idx(inputs[0].dtype())]);

    array x = cu::ensure_row_contiguous_aligned<16>(inputs[0], stream(), encoder);
    auto& out = outputs[0];
    out.set_data(cu::malloc_async(out.nbytes(), encoder));
    encoder.set_input_array(x);
    encoder.set_output_array(out);

    const int64_t count = static_cast<int64_t>(x.size());
    cu::KernelArgs args;
    args.append(x);
    args.append(out);
    args.append<int64_t>(count);

    const int64_t vec4s = (count + 3) / 4;
    const uint32_t gx = static_cast<uint32_t>(
        std::max<int64_t>(1, std::min<int64_t>((vec4s + 255) / 256, 1048576)));
    encoder.add_kernel_node_raw(
        fn, dim3(gx, 1, 1), dim3(256, 1, 1), {}, 0, args.args());
  }
};

// ============================================================================
// 10b. Qi21Q8XorSignCuda (Load-Time Biased <-> Signed INT8 XOR ^ 0x80808080u)
// ============================================================================

class Qi21Q8XorSignCuda final : public Primitive {
 public:
  explicit Qi21Q8XorSignCuda(Stream stream) : Primitive(stream) {}

  DEFINE_NAME(Qi21Q8XorSignCuda)

  bool is_equivalent(const Primitive& other) const override {
    return typeid(*this) == typeid(other);
  }

  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    return {inputs[0].shape()};
  }

  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error("Qi21Q8XorSignCuda requires CUDA");
  }

  void eval_gpu(
      const std::vector<array>& inputs,
      std::vector<array>& outputs) override {
    if (inputs.size() != 1u || outputs.size() != 1u ||
        inputs[0].dtype() != uint32 || outputs[0].size() != inputs[0].size()) {
      throw std::invalid_argument("Qi21Q8XorSignCuda: invalid inputs/outputs");
    }
    auto& encoder = cu::get_command_encoder(stream());
    const int64_t n_u32 = static_cast<int64_t>(inputs[0].size());
    if (n_u32 == 0) {
      outputs[0].set_data(cu::malloc_async(0, encoder));
      return;
    }

    auto fn = cu::jit_kernel(
        encoder.device(), qwen_image_q8_source(), "qi21_q8_xor_sign_u32");

    array copy = contiguous_copy_gpu(inputs[0], stream());
    auto& out = outputs[0];
    out.copy_shared_buffer(copy);
    encoder.set_output_array(out);

    cu::KernelArgs args;
    args.append(out);
    args.append<int64_t>(n_u32);

    const int64_t n_u4 = std::max<int64_t>(1, n_u32 >> 2);
    const uint32_t gx = static_cast<uint32_t>(
        std::max<int64_t>(1, std::min<int64_t>((n_u4 + 255) / 256, 65535)));
    encoder.add_kernel_node_raw(
        fn, dim3(gx, 1, 1), dim3(256, 1, 1), {}, 0, args.args());
  }
};

// ============================================================================
// 11. Qi21Q8PrefillFusedQuantCuda (BF16 X -> Per-64 INT8 Workspace -> IMMA GEMM)
// ============================================================================

class Qi21Q8PrefillFusedQuantCuda final : public Primitive {
 public:
  explicit Qi21Q8PrefillFusedQuantCuda(Stream stream) : Primitive(stream) {}

  DEFINE_NAME(Qi21Q8PrefillFusedQuantCuda)

  bool is_equivalent(const Primitive& other) const override {
    return typeid(*this) == typeid(other);
  }

  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    Shape s = inputs[0].shape();
    s.back() = inputs[1].shape(0);
    return {std::move(s)};
  }

  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error("Qi21Q8PrefillFusedQuantCuda requires CUDA");
  }

  void eval_gpu(
      const std::vector<array>& inputs,
      std::vector<array>& outputs) override {
    if (inputs.size() != 3u || outputs.size() != 1u || inputs[0].ndim() < 2 ||
        inputs[1].ndim() != 2 || inputs[2].ndim() != 2) {
      throw std::invalid_argument(
          "Qi21Q8PrefillFusedQuantCuda: invalid inputs/outputs");
    }
    const int64_t N64 = inputs[1].shape(0);
    const int64_t w_cols = inputs[1].shape(1);
    if (w_cols < 16 || w_cols > kMaxTileI32 / 4) {
      throw std::invalid_argument(
          "Qi21Q8PrefillFusedQuantCuda: unsupported K");
    }
    const int64_t K64 = w_cols * 4;
    if (N64 < 2 || (N64 & 1) != 0 || N64 > kMaxTileI32 || K64 < 64 ||
        (K64 % 64) != 0 || K64 > kMaxTileI32 || inputs[0].shape(-1) != K64 ||
        inputs[2].shape(0) != N64 || inputs[2].shape(1) != (K64 >> 5)) {
      throw std::invalid_argument(
          "Qi21Q8PrefillFusedQuantCuda: unsupported shape");
    }
    const int64_t M64 = static_cast<int64_t>(inputs[0].size()) / K64;
    if (M64 < 1 || M64 > 65535 ||
        static_cast<uint64_t>(M64) * static_cast<uint64_t>(K64) >
            static_cast<uint64_t>(kMaxI32) - (16ull << 20)) {
      throw std::invalid_argument(
          "Qi21Q8PrefillFusedQuantCuda: unsupported M");
    }
    const int64_t m_tiles64 = (M64 + 127) / 128;
    const int64_t n_tiles_64 = (N64 + 63) / 64;
    const int64_t n_tiles_128 = (N64 + 127) / 128;
    if (m_tiles64 > kMaxI32 / n_tiles_64 ||
        outputs[0].size() != static_cast<size_t>(M64) * static_cast<size_t>(N64)) {
      throw std::invalid_argument(
          "Qi21Q8PrefillFusedQuantCuda: grid overflow or output size mismatch");
    }

    auto& encoder = cu::get_command_encoder(stream());
    const int32_t M = static_cast<int32_t>(M64);
    const int32_t N = static_cast<int32_t>(N64);
    const int32_t K = static_cast<int32_t>(K64);
    const int32_t m_tiles = static_cast<int32_t>(m_tiles64);
    const bool optin_ok =
        device_max_optin_smem(encoder.device()) >= kQ8MinOptinSmem128;
    const bool use_128x128 = optin_ok && (K % 128 == 0) && (N >= 128) &&
        ((N & 127) == 0 || N >= 1024) && (m_tiles64 * n_tiles_128 >= 48);

    // Resolve all JIT kernels and dynamic SMEM attributes BEFORE allocating
    // outputs/workspaces or registering arrays on the command encoder.
    auto k_quant = cu::jit_kernel(
        encoder.device(), qwen_image_q8_source(), "qi21_q8_quantize_x_g64");
    auto fn_gemm = cu::jit_kernel(
        encoder.device(),
        qwen_image_q8_source(),
        use_128x128 ? "qi21_q8_prefill_int8_128x128_g64<false, false>"
                    : "qi21_q8_prefill_int8_128x64_g64<false, false>");
    if (use_128x128) {
      ensure_dynamic_smem(fn_gemm, kQ8DynamicSmem128);
    }

    array x = cu::ensure_row_contiguous_aligned<16>(inputs[0], stream(), encoder);
    array w = cu::ensure_row_contiguous_aligned<16>(inputs[1], stream(), encoder);
    array sc =
        cu::ensure_row_contiguous_aligned<16>(inputs[2], stream(), encoder);

    auto& out = outputs[0];
    out.set_data(cu::malloc_async(out.nbytes(), encoder));

    const size_t need_mk = static_cast<size_t>(M) * static_cast<size_t>(K);
    const size_t need_sc =
        static_cast<size_t>(M) * static_cast<size_t>(K >> 6);
    auto& ws = get_qi21_q8_workspace(
        encoder.device().cuda_device(), stream().index);
    uint64_t my_gen = 0;
    std::optional<array> xq_ref;
    std::optional<array> x_sc_ref;
    {
      std::lock_guard<std::mutex> lk(ws.mu);
      ws.ensure_locked(need_mk, need_sc, encoder);
      my_gen = ++ws.use_gen;
      xq_ref = ws.xq;
      x_sc_ref = ws.x_sc;
    }
    encoder.add_temporary(*xq_ref);
    encoder.add_temporary(*x_sc_ref);
    encoder.add_completed_handler([&ws, my_gen]() {
      std::lock_guard<std::mutex> lk(ws.mu);
      if (ws.use_gen == my_gen) {
        ws.reset_locked();
      }
    });
    const array& xq = *xq_ref;
    const array& x_sc = *x_sc_ref;

    // 1. Quantize BF16 activations -> row-major INT8 [M, K] + FP32 scale [M, K/64]
    {
      encoder.set_input_array(x);
      encoder.set_output_array(xq);
      encoder.set_output_array(x_sc);
      cu::KernelArgs args;
      args.append(x);
      args.append(xq);
      args.append(x_sc);
      args.append<int32_t>(M);
      args.append<int32_t>(K);
      const uint32_t grid_q = static_cast<uint32_t>(
          (static_cast<uint64_t>(M) * static_cast<uint64_t>(K >> 6) * 8ull +
           255ull) /
          256ull);
      encoder.add_kernel_node_raw(
          k_quant, dim3(grid_q, 1, 1), dim3(256, 1, 1), {}, 0, args.args());
    }

    // 2. Direct Symmetric Q8_0 INT8 Tensor-Core GEMM (GS=64)
    {
      encoder.set_input_array(xq);
      encoder.set_input_array(x_sc);
      encoder.set_input_array(w);
      encoder.set_input_array(sc);
      encoder.set_output_array(out);
      // Mark persistent workspace buffers as outputs of the GEMM so CUDA Graph
      // dependency tracking enforces strict happens-before before reuse.
      encoder.set_output_array(xq);
      encoder.set_output_array(x_sc);

      cu::KernelArgs args;
      args.append(xq);
      args.append(x_sc);
      args.append(w);
      args.append(sc);
      args.append(out);
      args.append<int32_t>(M);
      args.append<int32_t>(N);
      args.append<int32_t>(K);
      args.append<CUdeviceptr>(0);
      args.append<CUdeviceptr>(0);
      args.append<CUdeviceptr>(0);
      args.append<int32_t>(0);
      args.append<int32_t>(0);

      if (use_128x128) {
        const uint32_t g128 =
            static_cast<uint32_t>(m_tiles * static_cast<int32_t>(n_tiles_128));
        encoder.add_kernel_node_raw(
            fn_gemm, dim3(g128, 1, 1), dim3(512, 1, 1), {},
            static_cast<uint32_t>(kQ8DynamicSmem128), args.args());
      } else {
        const uint32_t g64 =
            static_cast<uint32_t>(m_tiles * static_cast<int32_t>(n_tiles_64));
        encoder.add_kernel_node_raw(
            fn_gemm, dim3(g64, 1, 1), dim3(256, 1, 1), {}, 0, args.args());
      }
    }
  }
};

// ============================================================================
// 12. Qi21Q8PrefillInt8Cuda (Pre-Quantized INT8 Activations -> Q8_0 IMMA GEMM
//     with optional SIGNED_W and optional FUSED_GATED_ADD epilogue)
// ============================================================================

class Qi21Q8PrefillInt8Cuda final : public Primitive {
 public:
  Qi21Q8PrefillInt8Cuda(
      Stream stream,
      const Shape& out_shape,
      bool w_is_signed = false,
      bool fused_gated_add = false,
      bool has_gate_0 = false,
      int64_t prefix_len = 0,
      int32_t seq_len = 0)
      : Primitive(stream),
        out_layout_(PrefillOutLayout::from_shape(out_shape)),
        w_is_signed_(w_is_signed),
        fused_gated_add_(fused_gated_add),
        has_gate_0_(has_gate_0),
        prefix_len_(prefix_len),
        seq_len_(seq_len) {}

  DEFINE_NAME(Qi21Q8PrefillInt8Cuda)

  bool is_equivalent(const Primitive& other) const override {
    const auto* rhs = dynamic_cast<const Qi21Q8PrefillInt8Cuda*>(&other);
    return rhs && rhs->out_layout_ == out_layout_ &&
        rhs->w_is_signed_ == w_is_signed_ &&
        rhs->fused_gated_add_ == fused_gated_add_ &&
        rhs->has_gate_0_ == has_gate_0_ && rhs->prefix_len_ == prefix_len_ &&
        rhs->seq_len_ == seq_len_;
  }

  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    const size_t expected_in =
        fused_gated_add_ ? (has_gate_0_ ? 7u : 6u) : 4u;
    if (inputs.size() != expected_in || inputs[0].ndim() != 2 ||
        inputs[2].ndim() != 2) {
      throw std::invalid_argument("Qi21Q8PrefillInt8Cuda: invalid inputs");
    }
    return {out_layout_.resolve(
        inputs[0].shape(0), inputs[2].shape(0), "Qi21Q8PrefillInt8Cuda")};
  }

  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error("Qi21Q8PrefillInt8Cuda requires CUDA");
  }

  void eval_gpu(
      const std::vector<array>& inputs,
      std::vector<array>& outputs) override {
    const size_t expected_in =
        fused_gated_add_ ? (has_gate_0_ ? 7u : 6u) : 4u;
    if (inputs.size() != expected_in || outputs.size() != 1u ||
        inputs[0].ndim() != 2 || inputs[1].ndim() != 2 ||
        inputs[2].ndim() != 2 || inputs[3].ndim() != 2) {
      throw std::invalid_argument(
          "Qi21Q8PrefillInt8Cuda: invalid inputs/outputs");
    }
    const int64_t M64 = inputs[0].shape(0);
    const int64_t K64 = inputs[0].shape(1);
    const int64_t N64 = inputs[2].shape(0);
    if (M64 < 1 || M64 > kMaxTileI32 || K64 < 64 || (K64 % 64) != 0 ||
        K64 > kMaxTileI32 || N64 < 2 || (N64 & 1) != 0 || N64 > kMaxTileI32 ||
        inputs[2].shape(1) != (K64 >> 2) || inputs[3].shape(0) != N64 ||
        inputs[3].shape(1) != (K64 >> 5) || inputs[1].shape(0) != M64 ||
        inputs[1].shape(1) != (K64 >> 6)) {
      throw std::invalid_argument("Qi21Q8PrefillInt8Cuda: invalid shape");
    }
    if (fused_gated_add_) {
      if (seq_len_ <= 0 || (M64 % static_cast<int64_t>(seq_len_)) != 0 ||
          inputs[4].dtype() != bfloat16 ||
          inputs[4].size() != static_cast<size_t>(M64) * static_cast<size_t>(N64) ||
          inputs[5].dtype() != float32 || inputs[5].ndim() < 1 ||
          inputs[5].shape(-1) != N64 ||
          inputs[5].size() != static_cast<size_t>(N64)) {
        throw std::invalid_argument(
            "Qi21Q8PrefillInt8Cuda: invalid fused gated add inputs");
      }
      if (has_gate_0_ &&
          (inputs[6].dtype() != float32 || inputs[6].ndim() < 1 ||
           inputs[6].shape(-1) != N64 ||
           inputs[6].size() != static_cast<size_t>(N64))) {
        throw std::invalid_argument(
            "Qi21Q8PrefillInt8Cuda: invalid fused tanh_gate_0");
      }
    }
    const int64_t m_tiles64 = (M64 + 127) / 128;
    const int64_t n_tiles_64 = (N64 + 63) / 64;
    const int64_t n_tiles_128 = (N64 + 127) / 128;
    if (m_tiles64 > kMaxI32 / n_tiles_64 ||
        outputs[0].size() != static_cast<size_t>(M64) * static_cast<size_t>(N64)) {
      throw std::invalid_argument(
          "Qi21Q8PrefillInt8Cuda: grid overflow or output size mismatch");
    }

    auto& encoder = cu::get_command_encoder(stream());
    const int32_t M = static_cast<int32_t>(M64);
    const int32_t K = static_cast<int32_t>(K64);
    const int32_t N = static_cast<int32_t>(N64);
    const int32_t m_tiles = static_cast<int32_t>(m_tiles64);
    const bool optin_ok =
        device_max_optin_smem(encoder.device()) >= kQ8MinOptinSmem128;
    const bool use_128x128 = optin_ok && (K % 128 == 0) && (N >= 128) &&
        ((N & 127) == 0 || N >= 1024) && (m_tiles64 * n_tiles_128 >= 48);

    static constexpr const char* kEntries128[2][2] = {
        {"qi21_q8_prefill_int8_128x128_g64<false, false>",
         "qi21_q8_prefill_int8_128x128_g64<false, true>"},
        {"qi21_q8_prefill_int8_128x128_g64<true, false>",
         "qi21_q8_prefill_int8_128x128_g64<true, true>"},
    };
    static constexpr const char* kEntries64[2][2] = {
        {"qi21_q8_prefill_int8_128x64_g64<false, false>",
         "qi21_q8_prefill_int8_128x64_g64<false, true>"},
        {"qi21_q8_prefill_int8_128x64_g64<true, false>",
         "qi21_q8_prefill_int8_128x64_g64<true, true>"},
    };
    const int sw = w_is_signed_ ? 1 : 0;
    const int fg = fused_gated_add_ ? 1 : 0;
    auto fn = cu::jit_kernel(
        encoder.device(),
        qwen_image_q8_source(),
        use_128x128 ? kEntries128[sw][fg] : kEntries64[sw][fg]);
    if (use_128x128) {
      ensure_dynamic_smem(fn, kQ8DynamicSmem128);
    }

    array xq =
        cu::ensure_row_contiguous_aligned<16>(inputs[0], stream(), encoder);
    array x_sc =
        cu::ensure_row_contiguous_aligned<4>(inputs[1], stream(), encoder);
    array w =
        cu::ensure_row_contiguous_aligned<16>(inputs[2], stream(), encoder);
    array sc =
        cu::ensure_row_contiguous_aligned<16>(inputs[3], stream(), encoder);
    std::optional<array> residual;
    std::optional<array> gate_t;
    std::optional<array> gate_0;
    if (fused_gated_add_) {
      residual =
          cu::ensure_row_contiguous_aligned<16>(inputs[4], stream(), encoder);
      gate_t =
          cu::ensure_row_contiguous_aligned<16>(inputs[5], stream(), encoder);
      if (has_gate_0_) {
        gate_0 =
            cu::ensure_row_contiguous_aligned<16>(inputs[6], stream(), encoder);
      }
    }

    auto& out = outputs[0];
    out.set_data(cu::malloc_async(out.nbytes(), encoder));
    encoder.set_input_array(xq);
    encoder.set_input_array(x_sc);
    encoder.set_input_array(w);
    encoder.set_input_array(sc);
    if (residual) encoder.set_input_array(*residual);
    if (gate_t) encoder.set_input_array(*gate_t);
    if (gate_0) encoder.set_input_array(*gate_0);
    encoder.set_output_array(out);

    const int32_t eff_prefix = (fused_gated_add_ && has_gate_0_)
        ? static_cast<int32_t>(std::clamp<int64_t>(
              prefix_len_, 0, static_cast<int64_t>(seq_len_)))
        : 0;

    cu::KernelArgs args;
    args.append(xq);
    args.append(x_sc);
    args.append(w);
    args.append(sc);
    args.append(out);
    args.append<int32_t>(M);
    args.append<int32_t>(N);
    args.append<int32_t>(K);
    if (residual) {
      args.append(*residual);
      args.append(*gate_t);
      if (gate_0) {
        args.append(*gate_0);
      } else {
        args.append<CUdeviceptr>(0);
      }
      args.append<int32_t>(eff_prefix);
      args.append<int32_t>(seq_len_);
    } else {
      args.append<CUdeviceptr>(0);
      args.append<CUdeviceptr>(0);
      args.append<CUdeviceptr>(0);
      args.append<int32_t>(0);
      args.append<int32_t>(0);
    }

    if (use_128x128) {
      const uint32_t g128 =
          static_cast<uint32_t>(m_tiles * static_cast<int32_t>(n_tiles_128));
      encoder.add_kernel_node_raw(
          fn, dim3(g128, 1, 1), dim3(512, 1, 1), {},
          static_cast<uint32_t>(kQ8DynamicSmem128), args.args());
    } else {
      const uint32_t g64 =
          static_cast<uint32_t>(m_tiles * static_cast<int32_t>(n_tiles_64));
      encoder.add_kernel_node_raw(
          fn, dim3(g64, 1, 1), dim3(256, 1, 1), {}, 0, args.args());
    }
  }

 private:
  PrefillOutLayout out_layout_;
  bool w_is_signed_;
  bool fused_gated_add_;
  bool has_gate_0_;
  int64_t prefix_len_;
  int32_t seq_len_;
};

// ============================================================================
// 13. Qi21Q8PrefillInt8GateUpSwigluCuda
// ============================================================================

class Qi21Q8PrefillInt8GateUpSwigluCuda final : public Primitive {
 public:
  Qi21Q8PrefillInt8GateUpSwigluCuda(
      Stream stream,
      bool emit_i8,
      const Shape& bf16_out_shape,
      bool w_is_signed = false)
      : Primitive(stream),
        emit_i8_(emit_i8),
        bf16_layout_(PrefillOutLayout::from_shape(bf16_out_shape)),
        w_is_signed_(w_is_signed) {}

  DEFINE_NAME(Qi21Q8PrefillInt8GateUpSwigluCuda)

  bool is_equivalent(const Primitive& other) const override {
    const auto* rhs =
        dynamic_cast<const Qi21Q8PrefillInt8GateUpSwigluCuda*>(&other);
    return rhs && rhs->emit_i8_ == emit_i8_ &&
        rhs->w_is_signed_ == w_is_signed_ &&
        (emit_i8_ || rhs->bf16_layout_ == bf16_layout_);
  }

  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    if (inputs.size() < 6u || inputs[0].ndim() != 2 || inputs[2].ndim() != 2) {
      throw std::invalid_argument(
          "Qi21Q8PrefillInt8GateUpSwigluCuda: invalid inputs");
    }
    const int64_t M = inputs[0].shape(0);
    const int64_t N = inputs[2].shape(0);
    if (N < 64 || (N % 64) != 0) {
      throw std::invalid_argument(
          "Qi21Q8PrefillInt8GateUpSwigluCuda: N must be a positive multiple of 64");
    }
    if (emit_i8_) {
      return {
          Shape{static_cast<ShapeElem>(M), static_cast<ShapeElem>(N)},
          Shape{static_cast<ShapeElem>(M), static_cast<ShapeElem>(N / 64)},
      };
    }
    return {bf16_layout_.resolve(M, N, "Qi21Q8PrefillInt8GateUpSwigluCuda")};
  }

  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error("Qi21Q8PrefillInt8GateUpSwigluCuda requires CUDA");
  }

  void eval_gpu(
      const std::vector<array>& inputs,
      std::vector<array>& outputs) override {
    if (inputs.size() != 6u || outputs.size() != (emit_i8_ ? 2u : 1u) ||
        inputs[0].ndim() != 2 || inputs[1].ndim() != 2 ||
        inputs[2].ndim() != 2 || inputs[3].ndim() != 2 ||
        inputs[4].ndim() != 2 || inputs[5].ndim() != 2) {
      throw std::invalid_argument(
          "Qi21Q8PrefillInt8GateUpSwigluCuda: invalid inputs/outputs");
    }
    const int64_t M64 = inputs[0].shape(0);
    const int64_t K64 = inputs[0].shape(1);
    const int64_t N64 = inputs[2].shape(0);
    if (M64 < 1 || M64 > kMaxTileI32 || K64 < 128 || (K64 % 128) != 0 ||
        K64 > kMaxTileI32 || N64 < 64 || (N64 % 64) != 0 || N64 > kMaxTileI32 ||
        inputs[2].shape(1) != (K64 >> 2) ||
        inputs[4].shape() != inputs[2].shape() || inputs[3].shape(0) != N64 ||
        inputs[3].shape(1) != (K64 >> 5) ||
        inputs[5].shape() != inputs[3].shape() || inputs[1].shape(0) != M64 ||
        inputs[1].shape(1) != (K64 >> 6)) {
      throw std::invalid_argument(
          "Qi21Q8PrefillInt8GateUpSwigluCuda: invalid shape");
    }
    const int64_t m_tiles64 = (M64 + 127) / 128;
    const int64_t n_tiles64 = N64 / 64;
    if (m_tiles64 > kMaxI32 / n_tiles64) {
      throw std::invalid_argument(
          "Qi21Q8PrefillInt8GateUpSwigluCuda: grid overflow");
    }
    const size_t expected_mn = static_cast<size_t>(M64) * static_cast<size_t>(N64);
    if (emit_i8_) {
      if (outputs[0].size() != expected_mn ||
          outputs[1].size() !=
              static_cast<size_t>(M64) * static_cast<size_t>(N64 >> 6)) {
        throw std::invalid_argument(
            "Qi21Q8PrefillInt8GateUpSwigluCuda: output size mismatch");
      }
    } else if (outputs[0].size() != expected_mn) {
      throw std::invalid_argument(
          "Qi21Q8PrefillInt8GateUpSwigluCuda: output size mismatch");
    }

    auto& encoder = cu::get_command_encoder(stream());
    if (device_max_optin_smem(encoder.device()) < kQ8MinOptinSmem128) {
      throw std::runtime_error(
          "Qi21Q8PrefillInt8GateUpSwigluCuda: insufficient device opt-in SMEM");
    }
    static constexpr const char* kEntries[2][2] = {
        {"qi21_q8_prefill_int8_gate_up_swiglu_g64<false, false>",
         "qi21_q8_prefill_int8_gate_up_swiglu_g64<false, true>"},
        {"qi21_q8_prefill_int8_gate_up_swiglu_g64<true, false>",
         "qi21_q8_prefill_int8_gate_up_swiglu_g64<true, true>"},
    };
    const char* entry = kEntries[emit_i8_ ? 1 : 0][w_is_signed_ ? 1 : 0];
    auto fn = cu::jit_kernel(encoder.device(), qwen_image_q8_source(), entry);
    ensure_dynamic_smem(fn, kQ8DynamicSmem128);

    array xq =
        cu::ensure_row_contiguous_aligned<16>(inputs[0], stream(), encoder);
    array x_sc =
        cu::ensure_row_contiguous_aligned<4>(inputs[1], stream(), encoder);
    array w_gate =
        cu::ensure_row_contiguous_aligned<16>(inputs[2], stream(), encoder);
    array ws_gate =
        cu::ensure_row_contiguous_aligned<16>(inputs[3], stream(), encoder);
    array w_up =
        cu::ensure_row_contiguous_aligned<16>(inputs[4], stream(), encoder);
    array ws_up =
        cu::ensure_row_contiguous_aligned<16>(inputs[5], stream(), encoder);

    for (auto& o : outputs) {
      o.set_data(cu::malloc_async(o.nbytes(), encoder));
    }

    encoder.set_input_array(xq);
    encoder.set_input_array(x_sc);
    encoder.set_input_array(w_gate);
    encoder.set_input_array(ws_gate);
    encoder.set_input_array(w_up);
    encoder.set_input_array(ws_up);
    for (auto& o : outputs) {
      encoder.set_output_array(o);
    }

    const int32_t M = static_cast<int32_t>(M64);
    const int32_t K = static_cast<int32_t>(K64);
    const int32_t N = static_cast<int32_t>(N64);

    cu::KernelArgs args;
    args.append(xq);
    args.append(x_sc);
    args.append(w_gate);
    args.append(ws_gate);
    args.append(w_up);
    args.append(ws_up);
    if (emit_i8_) {
      args.append(outputs[0]);
      args.append(outputs[1]);
      args.append<CUdeviceptr>(0);
    } else {
      args.append<CUdeviceptr>(0);
      args.append<CUdeviceptr>(0);
      args.append(outputs[0]);
    }
    args.append<int32_t>(M);
    args.append<int32_t>(N);
    args.append<int32_t>(K);

    const uint32_t grid = static_cast<uint32_t>(m_tiles64 * n_tiles64);
    encoder.add_kernel_node_raw(
        fn, dim3(grid, 1, 1), dim3(512, 1, 1), {},
        static_cast<uint32_t>(kQ8DynamicSmem128), args.args());
  }

 private:
  bool emit_i8_;
  PrefillOutLayout bf16_layout_;
  bool w_is_signed_;
};

// ============================================================================
// 14. Qi21Q8PrefillBf16GateUpSwigluCuda
// ============================================================================

class Qi21Q8PrefillBf16GateUpSwigluCuda final : public Primitive {
 public:
  explicit Qi21Q8PrefillBf16GateUpSwigluCuda(
      Stream stream, bool w_is_signed = false)
      : Primitive(stream), w_is_signed_(w_is_signed) {}

  DEFINE_NAME(Qi21Q8PrefillBf16GateUpSwigluCuda)

  bool is_equivalent(const Primitive& other) const override {
    const auto* rhs =
        dynamic_cast<const Qi21Q8PrefillBf16GateUpSwigluCuda*>(&other);
    return rhs && rhs->w_is_signed_ == w_is_signed_;
  }

  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    Shape s = inputs[0].shape();
    s.back() = inputs[1].shape(0);
    return {std::move(s)};
  }

  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error("Qi21Q8PrefillBf16GateUpSwigluCuda requires CUDA");
  }

  void eval_gpu(
      const std::vector<array>& inputs,
      std::vector<array>& outputs) override {
    if (inputs.size() != 5u || outputs.size() != 1u || inputs[0].ndim() < 2 ||
        inputs[1].ndim() != 2 || inputs[2].ndim() != 2 ||
        inputs[3].ndim() != 2 || inputs[4].ndim() != 2) {
      throw std::invalid_argument(
          "Qi21Q8PrefillBf16GateUpSwigluCuda: invalid inputs/outputs");
    }
    const int64_t K64 = inputs[0].shape(-1);
    const int64_t N64 = inputs[1].shape(0);
    if (K64 < 32 || (K64 % 32) != 0 || K64 > kMaxTileI32 || N64 < 32 ||
        (N64 % 32) != 0 || N64 > kMaxTileI32 ||
        inputs[1].shape(1) != (K64 >> 2) ||
        inputs[3].shape() != inputs[1].shape() || inputs[2].shape(0) != N64 ||
        inputs[2].shape(1) != (K64 >> 5) ||
        inputs[4].shape() != inputs[2].shape()) {
      throw std::invalid_argument(
          "Qi21Q8PrefillBf16GateUpSwigluCuda: invalid shape");
    }
    const int64_t M64 = static_cast<int64_t>(inputs[0].size()) / K64;
    const int64_t m_tiles64 = (M64 + 127) / 128;
    const int64_t n_tiles64 = N64 / 32;
    if (M64 < 1 || M64 > kMaxTileI32 || m_tiles64 > kMaxI32 / n_tiles64 ||
        outputs[0].size() != static_cast<size_t>(M64) * static_cast<size_t>(N64)) {
      throw std::invalid_argument(
          "Qi21Q8PrefillBf16GateUpSwigluCuda: grid overflow or output size mismatch");
    }

    auto& encoder = cu::get_command_encoder(stream());
    auto fn = cu::jit_kernel(
        encoder.device(),
        qwen_image_q8_source(),
        w_is_signed_ ? "qi21_q8_prefill_bf16_gate_up_swiglu<true>"
                     : "qi21_q8_prefill_bf16_gate_up_swiglu<false>");

    array x =
        cu::ensure_row_contiguous_aligned<16>(inputs[0], stream(), encoder);
    array w_gate =
        cu::ensure_row_contiguous_aligned<16>(inputs[1], stream(), encoder);
    array ws_gate =
        cu::ensure_row_contiguous_aligned<16>(inputs[2], stream(), encoder);
    array w_up =
        cu::ensure_row_contiguous_aligned<16>(inputs[3], stream(), encoder);
    array ws_up =
        cu::ensure_row_contiguous_aligned<16>(inputs[4], stream(), encoder);

    auto& out = outputs[0];
    out.set_data(cu::malloc_async(out.nbytes(), encoder));
    encoder.set_input_array(x);
    encoder.set_input_array(w_gate);
    encoder.set_input_array(ws_gate);
    encoder.set_input_array(w_up);
    encoder.set_input_array(ws_up);
    encoder.set_output_array(out);

    const int32_t M = static_cast<int32_t>(M64);
    const int32_t N = static_cast<int32_t>(N64);
    const int32_t K = static_cast<int32_t>(K64);

    cu::KernelArgs args;
    args.append(x);
    args.append(w_gate);
    args.append(ws_gate);
    args.append(w_up);
    args.append(ws_up);
    args.append(out);
    args.append<int32_t>(M);
    args.append<int32_t>(N);
    args.append<int32_t>(K);

    const uint32_t grid = static_cast<uint32_t>(m_tiles64 * n_tiles64);
    encoder.add_kernel_node_raw(
        fn, dim3(grid, 1, 1), dim3(256, 1, 1), {}, 0, args.args());
  }

 private:
  bool w_is_signed_;
};

// ============================================================================
// 15. Qi21VaeSdpaCuda (BF16 Tensor-Core FlashAttention for D in {384,768,1152})
// ============================================================================

class Qi21VaeSdpaCuda final : public Primitive {
 public:
  Qi21VaeSdpaCuda(Stream stream, float scale, bool out_bshd)
      : Primitive(stream), scale_(scale), out_bshd_(out_bshd) {}

  DEFINE_NAME(Qi21VaeSdpaCuda)

  bool is_equivalent(const Primitive& other) const override {
    const auto* rhs = dynamic_cast<const Qi21VaeSdpaCuda*>(&other);
    return rhs && rhs->scale_ == scale_ && rhs->out_bshd_ == out_bshd_;
  }

  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    if (inputs.empty() || inputs[0].ndim() != 4) {
      throw std::invalid_argument("Qi21VaeSdpaCuda: invalid inputs");
    }
    const auto B = inputs[0].shape(0);
    const auto H = inputs[0].shape(1);
    const auto N_q = inputs[0].shape(2);
    const auto D = inputs[0].shape(3);
    if (out_bshd_) {
      const int64_t HD = checked_mul_i64(
          static_cast<int64_t>(H), static_cast<int64_t>(D), kMaxI32,
          "Qi21VaeSdpaCuda");
      return {Shape{B, N_q, static_cast<ShapeElem>(HD)}};
    }
    return {Shape{B, H, N_q, D}};
  }

  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error("Qi21VaeSdpaCuda requires CUDA");
  }

  void eval_gpu(
      const std::vector<array>& inputs,
      std::vector<array>& outputs) override {
    if (inputs.size() != 3u || outputs.size() != 1u ||
        inputs[0].ndim() != 4 || inputs[1].ndim() != 4 ||
        inputs[2].ndim() != 4 || inputs[0].dtype() != bfloat16 ||
        inputs[1].dtype() != bfloat16 || inputs[2].dtype() != bfloat16) {
      throw std::invalid_argument("Qi21VaeSdpaCuda: invalid inputs/outputs");
    }
    const int64_t B64 = inputs[0].shape(0);
    const int64_t H64 = inputs[0].shape(1);
    const int64_t N_q64 = inputs[0].shape(2);
    const int64_t D64 = inputs[0].shape(3);
    const int64_t H_kv64 = inputs[1].shape(1);
    const int64_t N_kv64 = inputs[1].shape(2);
    if ((D64 != 384 && D64 != 768 && D64 != 1152) || B64 < 1 || B64 > 65535 ||
        H64 < 1 || H64 > 65535 || H_kv64 < 1 || (H64 % H_kv64) != 0 ||
        N_q64 < 1 || N_q64 > kMaxTileI32 || N_kv64 < 1 || N_kv64 > kMaxTileI32 ||
        inputs[1].shape(0) != B64 || inputs[2].shape(0) != B64 ||
        inputs[2].shape(1) != H_kv64 || inputs[2].shape(2) != N_kv64 ||
        inputs[1].shape(3) != D64 || inputs[2].shape(3) != D64 ||
        outputs[0].size() != static_cast<size_t>(B64) *
                static_cast<size_t>(H64) * static_cast<size_t>(N_q64) *
                static_cast<size_t>(D64)) {
      throw std::invalid_argument(
          "Qi21VaeSdpaCuda: invalid shape or output size mismatch");
    }

    auto& encoder = cu::get_command_encoder(stream());
    const int d_idx = (D64 == 384) ? 0 : (D64 == 768 ? 1 : 2);
    static constexpr const char* kEntries[3][2] = {
        {"qwen_image_vae_sdpa_bf16<384, false>",
         "qwen_image_vae_sdpa_bf16<384, true>"},
        {"qwen_image_vae_sdpa_bf16<768, false>",
         "qwen_image_vae_sdpa_bf16<768, true>"},
        {"qwen_image_vae_sdpa_bf16<1152, false>",
         "qwen_image_vae_sdpa_bf16<1152, true>"},
    };
    auto fn = cu::jit_kernel(
        encoder.device(), qwen_image_vae_sdpa_source(),
        kEntries[d_idx][out_bshd_ ? 1 : 0]);

    auto prepare_qkv = [&](const array& t,
                           int64_t& sb,
                           int64_t& sh,
                           int64_t& ss) -> array {
      const uintptr_t ptr =
          reinterpret_cast<uintptr_t>(gpu_ptr<void>(t));
      const int64_t s0 = (t.shape(0) > 1) ? t.strides(0) : 0;
      const int64_t s1 = (t.shape(1) > 1) ? t.strides(1) : 0;
      const int64_t s2 = (t.shape(2) > 1) ? t.strides(2) : 0;
      const bool zero_copy_ok =
          t.strides(3) == 1 && (ptr & 15u) == 0u &&
          s0 >= 0 && (s0 & 7) == 0 &&
          s1 >= 0 && (s1 & 7) == 0 &&
          s2 >= 0 && (s2 & 7) == 0;
      if (zero_copy_ok) {
        sb = s0;
        sh = s1;
        ss = s2;
        return t;
      }
      array c = cu::ensure_row_contiguous_aligned<16>(t, stream(), encoder);
      const int64_t d_dim = c.shape(3);
      const int64_t n_dim = c.shape(2);
      const int64_t h_dim = c.shape(1);
      ss = d_dim;
      sh = n_dim * d_dim;
      sb = h_dim * sh;
      return c;
    };

    int64_t q_sb = 0, q_sh = 0, q_ss = 0;
    int64_t k_sb = 0, k_sh = 0, k_ss = 0;
    int64_t v_sb = 0, v_sh = 0, v_ss = 0;
    array q = prepare_qkv(inputs[0], q_sb, q_sh, q_ss);
    array k = prepare_qkv(inputs[1], k_sb, k_sh, k_ss);
    array v = prepare_qkv(inputs[2], v_sb, v_sh, v_ss);

    auto& out = outputs[0];
    out.set_data(cu::malloc_async(out.nbytes(), encoder));
    encoder.set_input_array(q);
    encoder.set_input_array(k);
    encoder.set_input_array(v);
    encoder.set_output_array(out);

    const int32_t B = static_cast<int32_t>(B64);
    const int32_t H = static_cast<int32_t>(H64);
    const int32_t N_q = static_cast<int32_t>(N_q64);
    const int32_t D = static_cast<int32_t>(D64);
    const int32_t H_kv = static_cast<int32_t>(H_kv64);
    const int32_t N_kv = static_cast<int32_t>(N_kv64);

    cu::KernelArgs args;
    args.append(q);
    args.append(k);
    args.append(v);
    args.append(out);
    args.append<int32_t>(H);
    args.append<int32_t>(H_kv);
    args.append<int32_t>(N_q);
    args.append<int32_t>(N_kv);
    args.append<int64_t>(q_sb);
    args.append<int64_t>(q_sh);
    args.append<int64_t>(q_ss);
    args.append<int64_t>(k_sb);
    args.append<int64_t>(k_sh);
    args.append<int64_t>(k_ss);
    args.append<int64_t>(v_sb);
    args.append<int64_t>(v_sh);
    args.append<int64_t>(v_ss);
    args.append<float>(scale_);

    const int32_t bq = (D == 384) ? 64 : 32;
    const uint32_t gx = static_cast<uint32_t>((N_q + bq - 1) / bq);
    encoder.add_kernel_node_raw(
        fn,
        dim3(gx, static_cast<uint32_t>(H), static_cast<uint32_t>(B)),
        dim3(256, 1, 1),
        {},
        0,
        args.args());
  }

 private:
  float scale_;
  bool out_bshd_;
};

// ============================================================================
// 16. Qi21Q8ToMxfp8RepackCuda (Single & Pair Q8_0 -> MXFP8 E4M3 + F8_128x4)
// ============================================================================

class Qi21Q8ToMxfp8RepackCuda final : public Primitive {
 public:
  Qi21Q8ToMxfp8RepackCuda(Stream stream, bool w_is_signed, bool pair_mode)
      : Primitive(stream), w_is_signed_(w_is_signed), pair_mode_(pair_mode) {}

  DEFINE_NAME(Qi21Q8ToMxfp8RepackCuda)

  bool is_equivalent(const Primitive& other) const override {
    const auto* rhs = dynamic_cast<const Qi21Q8ToMxfp8RepackCuda*>(&other);
    return rhs && rhs->w_is_signed_ == w_is_signed_ &&
        rhs->pair_mode_ == pair_mode_;
  }

  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    if (inputs.size() != (pair_mode_ ? 4u : 2u) || inputs[0].ndim() != 2 ||
        (pair_mode_ && inputs[2].ndim() != 2)) {
      throw std::invalid_argument("Qi21Q8ToMxfp8RepackCuda: invalid inputs");
    }
    const int64_t N0 = inputs[0].shape(0);
    const int64_t N_tot = pair_mode_
        ? checked_add_i64(
              N0, inputs[2].shape(0), kMaxTileI32, "Qi21Q8ToMxfp8RepackCuda")
        : static_cast<int64_t>(
              checked_shape_elem(N0, kMaxTileI32, "Qi21Q8ToMxfp8RepackCuda"));
    const int64_t w_cols = inputs[0].shape(1);
    const int64_t K =
        checked_mul_i64(w_cols, 4, kMaxTileI32, "Qi21Q8ToMxfp8RepackCuda");
    const int64_t pad_n =
        checked_pad_up(N_tot, 128, kMaxI32, "Qi21Q8ToMxfp8RepackCuda");
    const int64_t pad_kg =
        checked_pad_up(K >> 5, 4, kMaxI32, "Qi21Q8ToMxfp8RepackCuda");
    return {
        Shape{static_cast<ShapeElem>(N_tot), static_cast<ShapeElem>(w_cols)},
        Shape{static_cast<ShapeElem>(pad_n), static_cast<ShapeElem>(pad_kg)},
    };
  }

  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error("Qi21Q8ToMxfp8RepackCuda requires CUDA");
  }

  void eval_gpu(
      const std::vector<array>& inputs,
      std::vector<array>& outputs) override {
    if (inputs.size() != (pair_mode_ ? 4u : 2u) || outputs.size() != 2u ||
        inputs[0].ndim() != 2 || inputs[1].ndim() != 2 ||
        inputs[0].dtype() != uint32 || inputs[1].dtype() != float16) {
      throw std::invalid_argument(
          "Qi21Q8ToMxfp8RepackCuda: invalid inputs/outputs");
    }
    const int64_t N0 = inputs[0].shape(0);
    const int64_t w_cols = inputs[0].shape(1);
    if (w_cols < 8 || (w_cols % 8) != 0 || w_cols > kMaxTileI32 / 4) {
      throw std::invalid_argument("Qi21Q8ToMxfp8RepackCuda: unsupported K");
    }
    const int64_t K64 = w_cols * 4;
    const int64_t k_groups = K64 >> 5;
    if (N0 < 1 || inputs[1].shape(0) != N0 || inputs[1].shape(1) != k_groups) {
      throw std::invalid_argument("Qi21Q8ToMxfp8RepackCuda: invalid w0 shape");
    }
    int64_t N1 = 0;
    if (pair_mode_) {
      if (inputs[2].ndim() != 2 || inputs[3].ndim() != 2 ||
          inputs[2].dtype() != uint32 || inputs[3].dtype() != float16) {
        throw std::invalid_argument(
            "Qi21Q8ToMxfp8RepackCuda: invalid pair dtypes");
      }
      N1 = inputs[2].shape(0);
      if ((N0 % 128) != 0 || N1 < 1 || inputs[2].shape(1) != w_cols ||
          inputs[3].shape(0) != N1 || inputs[3].shape(1) != k_groups) {
        throw std::invalid_argument(
            "Qi21Q8ToMxfp8RepackCuda: invalid pair shape (requires N0 % 128 == 0)");
      }
    }
    const int64_t N_tot = N0 + N1;
    const int64_t pad_n = pad_up(N_tot, 128);
    const int64_t pad_kg = pad_up(k_groups, 4);
    const int64_t cbg_cnt = pad_kg / 4;
    if (N_tot > kMaxTileI32 || (pad_n / 128) > 65535 || cbg_cnt > 65535 ||
        outputs[0].size() !=
            static_cast<size_t>(N_tot) * static_cast<size_t>(w_cols) ||
        outputs[1].size() !=
            static_cast<size_t>(pad_n) * static_cast<size_t>(pad_kg)) {
      throw std::invalid_argument(
          "Qi21Q8ToMxfp8RepackCuda: grid overflow or output size mismatch");
    }

    auto& encoder = cu::get_command_encoder(stream());
    auto fn = cu::jit_kernel(
        encoder.device(), qwen_image_mxfp8_source(), "qi21_q8_to_mxfp8_repack");

    array w0 =
        cu::ensure_row_contiguous_aligned<16>(inputs[0], stream(), encoder);
    array sc0 =
        cu::ensure_row_contiguous_aligned<16>(inputs[1], stream(), encoder);
    std::optional<array> w1;
    std::optional<array> sc1;
    if (pair_mode_) {
      w1 = cu::ensure_row_contiguous_aligned<16>(inputs[2], stream(), encoder);
      sc1 = cu::ensure_row_contiguous_aligned<16>(inputs[3], stream(), encoder);
    }

    auto& out_w = outputs[0];
    auto& out_s = outputs[1];
    out_w.set_data(cu::malloc_async(out_w.nbytes(), encoder));
    out_s.set_data(cu::malloc_async(out_s.nbytes(), encoder));

    const int32_t K = static_cast<int32_t>(K64);
    const int32_t signed_flag = w_is_signed_ ? 1 : 0;

    auto launch_slice = [&](const array& w_in,
                            const array& sc_in,
                            int64_t n_rows,
                            int64_t row_off) {
      encoder.set_input_array(w_in);
      encoder.set_input_array(sc_in);
      encoder.set_output_array(out_w);
      encoder.set_output_array(out_s);
      cu::KernelArgs args;
      args.append(w_in);
      args.append(sc_in);
      args.append(out_w);
      args.append(out_s);
      args.append<int32_t>(static_cast<int32_t>(n_rows));
      args.append<int32_t>(K);
      args.append<int32_t>(signed_flag);
      args.append<int32_t>(static_cast<int32_t>(row_off));
      const uint32_t gy = static_cast<uint32_t>((n_rows + 127) / 128);
      encoder.add_kernel_node_raw(
          fn, dim3(static_cast<uint32_t>(cbg_cnt), gy, 1), dim3(256, 1, 1), {},
          0, args.args());
    };

    launch_slice(w0, sc0, N0, 0);
    if (pair_mode_) {
      launch_slice(*w1, *sc1, N1, N0);
    }
  }

 private:
  bool w_is_signed_;
  bool pair_mode_;
};

// ============================================================================
// 17. Qi21Mxfp8PrefillCuda (Blackwell cuBLASLt MXFP8 x MXFP8 -> BF16)
// ============================================================================

class Qi21Mxfp8PrefillCuda final : public Primitive {
 public:
  Qi21Mxfp8PrefillCuda(Stream stream, const Shape& out_shape)
      : Primitive(stream), out_layout_(PrefillOutLayout::from_shape(out_shape)) {}

  DEFINE_NAME(Qi21Mxfp8PrefillCuda)

  bool is_equivalent(const Primitive& other) const override {
    const auto* rhs = dynamic_cast<const Qi21Mxfp8PrefillCuda*>(&other);
    return rhs && rhs->out_layout_ == out_layout_;
  }

  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    if (inputs.size() != 4u || inputs[0].ndim() != 2 || inputs[2].ndim() != 2) {
      throw std::invalid_argument("Qi21Mxfp8PrefillCuda: invalid inputs");
    }
    return {out_layout_.resolve(
        inputs[0].shape(0), inputs[2].shape(0), "Qi21Mxfp8PrefillCuda")};
  }

  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error("Qi21Mxfp8PrefillCuda requires CUDA");
  }

  void eval_gpu(
      const std::vector<array>& inputs,
      std::vector<array>& outputs) override {
    if (inputs.size() != 4u || outputs.size() != 1u || inputs[0].ndim() != 2 ||
        inputs[1].ndim() != 2 || inputs[2].ndim() != 2 ||
        inputs[3].ndim() != 2 || inputs[0].dtype() != uint32 ||
        inputs[1].dtype() != uint8 || inputs[2].dtype() != uint32 ||
        inputs[3].dtype() != uint8) {
      throw std::invalid_argument(
          "Qi21Mxfp8PrefillCuda: invalid inputs/outputs");
    }
    const int64_t M64 = inputs[0].shape(0);
    const int64_t k_u32 = inputs[0].shape(1);
    const int64_t N64 = inputs[2].shape(0);
    if (k_u32 < 32 || (k_u32 % 32) != 0 || k_u32 > kMaxTileI32 / 4) {
      throw std::invalid_argument("Qi21Mxfp8PrefillCuda: unsupported K");
    }
    const int64_t K64 = k_u32 * 4;
    const int64_t kg = K64 >> 5;
    if (M64 < 1 || M64 > kMaxTileI32 || N64 < 16 || (N64 % 16) != 0 ||
        N64 > kMaxTileI32 || inputs[2].shape(1) != k_u32 ||
        inputs[1].shape(0) != pad_up(M64, 128) || inputs[1].shape(1) != kg ||
        inputs[3].shape(0) != pad_up(N64, 128) || inputs[3].shape(1) != kg ||
        outputs[0].size() != static_cast<size_t>(M64) * static_cast<size_t>(N64)) {
      throw std::invalid_argument(
          "Qi21Mxfp8PrefillCuda: invalid shape or output size mismatch");
    }

    auto& encoder = cu::get_command_encoder(stream());
    if (encoder.device().compute_capability_major() < 10) {
      throw std::runtime_error(
          "Qi21Mxfp8PrefillCuda: requires Blackwell (SM >= 10)");
    }

    array x_q =
        cu::ensure_row_contiguous_aligned<16>(inputs[0], stream(), encoder);
    array x_s =
        cu::ensure_row_contiguous_aligned<16>(inputs[1], stream(), encoder);
    array w =
        cu::ensure_row_contiguous_aligned<16>(inputs[2], stream(), encoder);
    array w_s =
        cu::ensure_row_contiguous_aligned<16>(inputs[3], stream(), encoder);

    auto& out = outputs[0];
    out.set_data(cu::malloc_async(out.nbytes(), encoder));

    if (!mlx_node_mxfp8_lt::try_launch_mxfp8_cublaslt_prequant(
            encoder,
            stream(),
            x_q,
            x_s,
            w,
            w_s,
            out,
            static_cast<int>(M64),
            static_cast<int>(N64),
            static_cast<int>(K64))) {
      throw std::runtime_error(
          "Qi21Mxfp8PrefillCuda: cuBLASLt MXFP8 matmul launch failed");
    }
  }

 private:
  PrefillOutLayout out_layout_;
};

// ============================================================================
// 18. Qi21LnMod4096Mxfp8Cuda (AdaLN + LN + MXFP8 Quantize, C == 4096)
// ============================================================================

class Qi21LnMod4096Mxfp8Cuda final : public Primitive {
 public:
  Qi21LnMod4096Mxfp8Cuda(
      Stream stream,
      int64_t prefix_len,
      float eps,
      bool has_prefix,
      bool precomputed,
      bool emit_m,
      bool st_batched,
      bool s0_batched)
      : Primitive(stream),
        prefix_len_(prefix_len),
        eps_(eps),
        has_prefix_(has_prefix),
        precomputed_(precomputed),
        emit_m_(emit_m),
        st_batched_(st_batched),
        s0_batched_(s0_batched) {}

  DEFINE_NAME(Qi21LnMod4096Mxfp8Cuda)

  bool is_equivalent(const Primitive& other) const override {
    const auto* rhs = dynamic_cast<const Qi21LnMod4096Mxfp8Cuda*>(&other);
    return rhs && rhs->prefix_len_ == prefix_len_ && rhs->eps_ == eps_ &&
        rhs->has_prefix_ == has_prefix_ && rhs->precomputed_ == precomputed_ &&
        rhs->emit_m_ == emit_m_ && rhs->st_batched_ == st_batched_ &&
        rhs->s0_batched_ == s0_batched_;
  }

  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    if (inputs.empty()) {
      throw std::invalid_argument("Qi21LnMod4096Mxfp8Cuda: invalid inputs");
    }
    const uint64_t m_u64 = static_cast<uint64_t>(inputs[0].size()) / 4096u;
    if (m_u64 > static_cast<uint64_t>(kMaxTileI32)) {
      throw std::invalid_argument(
          "Qi21LnMod4096Mxfp8Cuda: output dimension overflow");
    }
    const int64_t M = static_cast<int64_t>(m_u64);
    const int64_t pad_m =
        checked_pad_up(M, 128, kMaxI32, "Qi21LnMod4096Mxfp8Cuda");
    Shape xq_shape{static_cast<ShapeElem>(M), static_cast<ShapeElem>(1024)};
    Shape xs_shape{static_cast<ShapeElem>(pad_m), static_cast<ShapeElem>(128)};
    if (emit_m_) {
      return {inputs[0].shape(), std::move(xq_shape), std::move(xs_shape)};
    }
    return {std::move(xq_shape), std::move(xs_shape)};
  }

  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error("Qi21LnMod4096Mxfp8Cuda requires CUDA");
  }

  void eval_gpu(
      const std::vector<array>& inputs,
      std::vector<array>& outputs) override {
    if (inputs.size() != (has_prefix_ ? 3u : 2u) ||
        outputs.size() != (emit_m_ ? 3u : 2u) ||
        inputs[0].dtype() != bfloat16) {
      throw std::invalid_argument(
          "Qi21LnMod4096Mxfp8Cuda: invalid inputs/outputs");
    }
    int32_t B = 0, S = 0, C = 0;
    if (!decompose_bsc(inputs[0], B, S, C) || C != 4096 ||
        !validate_mod_size(inputs[1], B, 4096, st_batched_) ||
        (has_prefix_ && !validate_mod_size(inputs[2], B, 4096, s0_batched_))) {
      throw std::invalid_argument("Qi21LnMod4096Mxfp8Cuda: invalid shape");
    }
    const int64_t M64 = static_cast<int64_t>(B) * static_cast<int64_t>(S);
    const int64_t pad_m = pad_up(M64, 128);
    size_t out_idx = 0;
    array* out_m = emit_m_ ? &outputs[out_idx++] : nullptr;
    array& out_xq = outputs[out_idx++];
    array& out_xs = outputs[out_idx++];
    if (M64 < 1 || M64 > kMaxTileI32 ||
        (out_m && out_m->size() != inputs[0].size()) ||
        out_xq.size() != static_cast<size_t>(M64) * 1024u ||
        out_xs.size() != static_cast<size_t>(pad_m) * 128u) {
      throw std::invalid_argument(
          "Qi21LnMod4096Mxfp8Cuda: output size mismatch");
    }

    auto& encoder = cu::get_command_encoder(stream());
    static constexpr const char* kEntries[2][2][2] = {
        {
            {"qi21_ln_mod_4096_mxfp8<0, 0, 0>",
             "qi21_ln_mod_4096_mxfp8<0, 0, 1>"},
            {"qi21_ln_mod_4096_mxfp8<0, 1, 0>",
             "qi21_ln_mod_4096_mxfp8<0, 1, 1>"},
        },
        {
            {"qi21_ln_mod_4096_mxfp8<1, 0, 0>",
             "qi21_ln_mod_4096_mxfp8<1, 0, 1>"},
            {"qi21_ln_mod_4096_mxfp8<1, 1, 0>",
             "qi21_ln_mod_4096_mxfp8<1, 1, 1>"},
        },
    };
    const char* entry =
        kEntries[has_prefix_ ? 1 : 0][precomputed_ ? 1 : 0][emit_m_ ? 1 : 0];
    auto fn = cu::jit_kernel(encoder.device(), qwen_image_mxfp8_source(), entry);

    array x = cu::ensure_row_contiguous_aligned<16>(inputs[0], stream(), encoder);
    array scale_t =
        cu::ensure_row_contiguous_aligned<16>(inputs[1], stream(), encoder);
    std::optional<array> scale_0;
    if (has_prefix_) {
      scale_0 =
          cu::ensure_row_contiguous_aligned<16>(inputs[2], stream(), encoder);
    }

    if (out_m) {
      out_m->set_data(cu::malloc_async(out_m->nbytes(), encoder));
    }
    out_xq.set_data(cu::malloc_async(out_xq.nbytes(), encoder));
    out_xs.set_data(cu::malloc_async(out_xs.nbytes(), encoder));

    encoder.set_input_array(x);
    encoder.set_input_array(scale_t);
    if (scale_0) encoder.set_input_array(*scale_0);
    if (out_m) encoder.set_output_array(*out_m);
    encoder.set_output_array(out_xq);
    encoder.set_output_array(out_xs);

    const int32_t eff_prefix = has_prefix_
        ? static_cast<int32_t>(
              std::min<int64_t>(prefix_len_, static_cast<int64_t>(S)))
        : 0;
    cu::KernelArgs args;
    args.append(x);
    args.append(scale_t);
    if (scale_0) {
      args.append(*scale_0);
    } else {
      args.append<CUdeviceptr>(0);
    }
    if (out_m) {
      args.append(*out_m);
    } else {
      args.append<CUdeviceptr>(0);
    }
    args.append(out_xq);
    args.append(out_xs);
    args.append<int32_t>(B);
    args.append<int32_t>(S);
    args.append<int32_t>(eff_prefix);
    args.append<int32_t>(st_batched_ ? 4096 : 0);
    args.append<int32_t>((has_prefix_ && s0_batched_) ? 4096 : 0);
    args.append<float>(eps_);

    const uint32_t gx =
        static_cast<uint32_t>(std::min<int64_t>(pad_m, 1048576));
    encoder.add_kernel_node_raw(
        fn, dim3(gx, 1, 1), dim3(256, 1, 1), {}, 0, args.args());
  }

 private:
  int64_t prefix_len_;
  float eps_;
  bool has_prefix_;
  bool precomputed_;
  bool emit_m_;
  bool st_batched_;
  bool s0_batched_;
};

// ============================================================================
// 19. Qi21TanhGatedAddLnMod4096Mxfp8Cuda (Gated Add + AdaLN + LN + MXFP8)
// ============================================================================

class Qi21TanhGatedAddLnMod4096Mxfp8Cuda final : public Primitive {
 public:
  Qi21TanhGatedAddLnMod4096Mxfp8Cuda(
      Stream stream,
      int64_t prefix_len,
      float eps,
      bool has_prefix,
      bool precomputed,
      bool emit_h,
      bool emit_m,
      uint32_t batch_flags)
      : Primitive(stream),
        prefix_len_(prefix_len),
        eps_(eps),
        has_prefix_(has_prefix),
        precomputed_(precomputed),
        emit_h_(emit_h),
        emit_m_(emit_m),
        batch_flags_(batch_flags) {}

  DEFINE_NAME(Qi21TanhGatedAddLnMod4096Mxfp8Cuda)

  bool is_equivalent(const Primitive& other) const override {
    const auto* rhs =
        dynamic_cast<const Qi21TanhGatedAddLnMod4096Mxfp8Cuda*>(&other);
    return rhs && rhs->prefix_len_ == prefix_len_ && rhs->eps_ == eps_ &&
        rhs->has_prefix_ == has_prefix_ && rhs->precomputed_ == precomputed_ &&
        rhs->emit_h_ == emit_h_ && rhs->emit_m_ == emit_m_ &&
        rhs->batch_flags_ == batch_flags_;
  }

  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    if (inputs.empty()) {
      throw std::invalid_argument(
          "Qi21TanhGatedAddLnMod4096Mxfp8Cuda: invalid inputs");
    }
    const uint64_t m_u64 = static_cast<uint64_t>(inputs[0].size()) / 4096u;
    if (m_u64 > static_cast<uint64_t>(kMaxTileI32)) {
      throw std::invalid_argument(
          "Qi21TanhGatedAddLnMod4096Mxfp8Cuda: output dimension overflow");
    }
    const int64_t M = static_cast<int64_t>(m_u64);
    const int64_t pad_m =
        checked_pad_up(M, 128, kMaxI32, "Qi21TanhGatedAddLnMod4096Mxfp8Cuda");
    std::vector<Shape> shapes;
    shapes.reserve(4);
    if (emit_h_) shapes.push_back(inputs[0].shape());
    if (emit_m_) shapes.push_back(inputs[0].shape());
    shapes.push_back(
        Shape{static_cast<ShapeElem>(M), static_cast<ShapeElem>(1024)});
    shapes.push_back(
        Shape{static_cast<ShapeElem>(pad_m), static_cast<ShapeElem>(128)});
    return shapes;
  }

  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error("Qi21TanhGatedAddLnMod4096Mxfp8Cuda requires CUDA");
  }

  void eval_gpu(
      const std::vector<array>& inputs,
      std::vector<array>& outputs) override {
    const size_t expected_in = has_prefix_ ? 6u : 4u;
    const size_t expected_out = 2u + (emit_h_ ? 1u : 0u) + (emit_m_ ? 1u : 0u);
    if (inputs.size() != expected_in || outputs.size() != expected_out ||
        inputs[0].dtype() != bfloat16 || inputs[1].dtype() != bfloat16) {
      throw std::invalid_argument(
          "Qi21TanhGatedAddLnMod4096Mxfp8Cuda: invalid inputs/outputs");
    }
    int32_t B = 0, S = 0, C = 0;
    if (!decompose_bsc(inputs[0], B, S, C) || C != 4096 ||
        inputs[1].size() != inputs[0].size()) {
      throw std::invalid_argument(
          "Qi21TanhGatedAddLnMod4096Mxfp8Cuda: invalid shape");
    }
    size_t chk_idx = 2;
    if (!validate_mod_size(
            inputs[chk_idx++], B, 4096, (batch_flags_ & 1u) != 0u)) {
      throw std::invalid_argument(
          "Qi21TanhGatedAddLnMod4096Mxfp8Cuda: invalid gate_t");
    }
    if (has_prefix_ &&
        !validate_mod_size(
            inputs[chk_idx++], B, 4096, (batch_flags_ & 2u) != 0u)) {
      throw std::invalid_argument(
          "Qi21TanhGatedAddLnMod4096Mxfp8Cuda: invalid gate_0");
    }
    if (!validate_mod_size(
            inputs[chk_idx++], B, 4096, (batch_flags_ & 4u) != 0u)) {
      throw std::invalid_argument(
          "Qi21TanhGatedAddLnMod4096Mxfp8Cuda: invalid scale_t");
    }
    if (has_prefix_ &&
        !validate_mod_size(
            inputs[chk_idx++], B, 4096, (batch_flags_ & 8u) != 0u)) {
      throw std::invalid_argument(
          "Qi21TanhGatedAddLnMod4096Mxfp8Cuda: invalid scale_0");
    }
    const int64_t M64 = static_cast<int64_t>(B) * static_cast<int64_t>(S);
    const int64_t pad_m = pad_up(M64, 128);
    size_t out_idx = 0;
    array* h_out = emit_h_ ? &outputs[out_idx++] : nullptr;
    array* m_out = emit_m_ ? &outputs[out_idx++] : nullptr;
    array& out_xq = outputs[out_idx++];
    array& out_xs = outputs[out_idx++];
    if (M64 < 1 || M64 > kMaxTileI32 ||
        (h_out && h_out->size() != inputs[0].size()) ||
        (m_out && m_out->size() != inputs[0].size()) ||
        out_xq.size() != static_cast<size_t>(M64) * 1024u ||
        out_xs.size() != static_cast<size_t>(pad_m) * 128u) {
      throw std::invalid_argument(
          "Qi21TanhGatedAddLnMod4096Mxfp8Cuda: output size mismatch");
    }

    auto& encoder = cu::get_command_encoder(stream());
    static constexpr const char* kEntries[2][2][2][2] = {
        {
            {
                {"qi21_tanh_gated_add_ln_mod_4096_mxfp8<0, 0, 0, 0>",
                 "qi21_tanh_gated_add_ln_mod_4096_mxfp8<0, 0, 0, 1>"},
                {"qi21_tanh_gated_add_ln_mod_4096_mxfp8<0, 0, 1, 0>",
                 "qi21_tanh_gated_add_ln_mod_4096_mxfp8<0, 0, 1, 1>"},
            },
            {
                {"qi21_tanh_gated_add_ln_mod_4096_mxfp8<0, 1, 0, 0>",
                 "qi21_tanh_gated_add_ln_mod_4096_mxfp8<0, 1, 0, 1>"},
                {"qi21_tanh_gated_add_ln_mod_4096_mxfp8<0, 1, 1, 0>",
                 "qi21_tanh_gated_add_ln_mod_4096_mxfp8<0, 1, 1, 1>"},
            },
        },
        {
            {
                {"qi21_tanh_gated_add_ln_mod_4096_mxfp8<1, 0, 0, 0>",
                 "qi21_tanh_gated_add_ln_mod_4096_mxfp8<1, 0, 0, 1>"},
                {"qi21_tanh_gated_add_ln_mod_4096_mxfp8<1, 0, 1, 0>",
                 "qi21_tanh_gated_add_ln_mod_4096_mxfp8<1, 0, 1, 1>"},
            },
            {
                {"qi21_tanh_gated_add_ln_mod_4096_mxfp8<1, 1, 0, 0>",
                 "qi21_tanh_gated_add_ln_mod_4096_mxfp8<1, 1, 0, 1>"},
                {"qi21_tanh_gated_add_ln_mod_4096_mxfp8<1, 1, 1, 0>",
                 "qi21_tanh_gated_add_ln_mod_4096_mxfp8<1, 1, 1, 1>"},
            },
        },
    };
    const char* entry = kEntries[has_prefix_ ? 1 : 0][precomputed_ ? 1 : 0]
                                [emit_h_ ? 1 : 0][emit_m_ ? 1 : 0];
    auto fn = cu::jit_kernel(encoder.device(), qwen_image_mxfp8_source(), entry);

    size_t in_idx = 0;
    array x = cu::ensure_row_contiguous_aligned<16>(
        inputs[in_idx++], stream(), encoder);
    array delta = cu::ensure_row_contiguous_aligned<16>(
        inputs[in_idx++], stream(), encoder);
    array gate_t = cu::ensure_row_contiguous_aligned<16>(
        inputs[in_idx++], stream(), encoder);
    std::optional<array> gate_0;
    if (has_prefix_) {
      gate_0 = cu::ensure_row_contiguous_aligned<16>(
          inputs[in_idx++], stream(), encoder);
    }
    array scale_t = cu::ensure_row_contiguous_aligned<16>(
        inputs[in_idx++], stream(), encoder);
    std::optional<array> scale_0;
    if (has_prefix_) {
      scale_0 = cu::ensure_row_contiguous_aligned<16>(
          inputs[in_idx++], stream(), encoder);
    }

    if (h_out) h_out->set_data(cu::malloc_async(h_out->nbytes(), encoder));
    if (m_out) m_out->set_data(cu::malloc_async(m_out->nbytes(), encoder));
    out_xq.set_data(cu::malloc_async(out_xq.nbytes(), encoder));
    out_xs.set_data(cu::malloc_async(out_xs.nbytes(), encoder));

    encoder.set_input_array(x);
    encoder.set_input_array(delta);
    encoder.set_input_array(gate_t);
    if (gate_0) encoder.set_input_array(*gate_0);
    encoder.set_input_array(scale_t);
    if (scale_0) encoder.set_input_array(*scale_0);
    if (h_out) encoder.set_output_array(*h_out);
    if (m_out) encoder.set_output_array(*m_out);
    encoder.set_output_array(out_xq);
    encoder.set_output_array(out_xs);

    const int32_t eff_prefix = has_prefix_
        ? static_cast<int32_t>(
              std::min<int64_t>(prefix_len_, static_cast<int64_t>(S)))
        : 0;
    cu::KernelArgs args;
    args.append(x);
    args.append(delta);
    args.append(gate_t);
    if (gate_0) {
      args.append(*gate_0);
    } else {
      args.append<CUdeviceptr>(0);
    }
    args.append(scale_t);
    if (scale_0) {
      args.append(*scale_0);
    } else {
      args.append<CUdeviceptr>(0);
    }
    if (h_out) {
      args.append(*h_out);
    } else {
      args.append<CUdeviceptr>(0);
    }
    if (m_out) {
      args.append(*m_out);
    } else {
      args.append<CUdeviceptr>(0);
    }
    args.append(out_xq);
    args.append(out_xs);
    args.append<int32_t>(B);
    args.append<int32_t>(S);
    args.append<int32_t>(eff_prefix);
    args.append<int32_t>((batch_flags_ & 1u) ? 4096 : 0);
    args.append<int32_t>((has_prefix_ && (batch_flags_ & 2u)) ? 4096 : 0);
    args.append<int32_t>((batch_flags_ & 4u) ? 4096 : 0);
    args.append<int32_t>((has_prefix_ && (batch_flags_ & 8u)) ? 4096 : 0);
    args.append<float>(eps_);

    const uint32_t gx =
        static_cast<uint32_t>(std::min<int64_t>(pad_m, 1048576));
    encoder.add_kernel_node_raw(
        fn, dim3(gx, 1, 1), dim3(256, 1, 1), {}, 0, args.args());
  }

 private:
  int64_t prefix_len_;
  float eps_;
  bool has_prefix_;
  bool precomputed_;
  bool emit_h_;
  bool emit_m_;
  uint32_t batch_flags_;
};

// ============================================================================
// 20. Qi21BhsdToMxfp8Cuda (Single & Pair BHSD/BSHD -> MXFP8)
// ============================================================================

class Qi21BhsdToMxfp8Cuda final : public Primitive {
 public:
  Qi21BhsdToMxfp8Cuda(Stream stream, bool pair_mode)
      : Primitive(stream), pair_mode_(pair_mode) {}

  DEFINE_NAME(Qi21BhsdToMxfp8Cuda)

  bool is_equivalent(const Primitive& other) const override {
    const auto* rhs = dynamic_cast<const Qi21BhsdToMxfp8Cuda*>(&other);
    return rhs && rhs->pair_mode_ == pair_mode_;
  }

  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    if (inputs.empty() || inputs[0].ndim() != 4) {
      throw std::invalid_argument("Qi21BhsdToMxfp8Cuda: invalid inputs");
    }
    const int64_t B = pair_mode_ ? 2 : inputs[0].shape(0);
    const int64_t H = inputs[0].shape(1);
    const int64_t S = inputs[0].shape(2);
    const int64_t M =
        checked_mul_i64(B, S, kMaxTileI32, "Qi21BhsdToMxfp8Cuda");
    const int64_t pad_m =
        checked_pad_up(M, 128, kMaxI32, "Qi21BhsdToMxfp8Cuda");
    const int64_t H32 = checked_mul_i64(H, 32, kMaxI32, "Qi21BhsdToMxfp8Cuda");
    const int64_t H4 = checked_mul_i64(H, 4, kMaxI32, "Qi21BhsdToMxfp8Cuda");
    return {
        Shape{static_cast<ShapeElem>(M), static_cast<ShapeElem>(H32)},
        Shape{static_cast<ShapeElem>(pad_m), static_cast<ShapeElem>(H4)},
    };
  }

  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error("Qi21BhsdToMxfp8Cuda requires CUDA");
  }

  void eval_gpu(
      const std::vector<array>& inputs,
      std::vector<array>& outputs) override {
    if (inputs.size() != (pair_mode_ ? 2u : 1u) || outputs.size() != 2u ||
        inputs[0].ndim() != 4 || inputs[0].shape(3) != 128 ||
        inputs[0].dtype() != bfloat16) {
      throw std::invalid_argument("Qi21BhsdToMxfp8Cuda: invalid inputs/outputs");
    }
    const int64_t B64 = inputs[0].shape(0);
    const int64_t H64 = inputs[0].shape(1);
    const int64_t S64 = inputs[0].shape(2);
    if (H64 < 1 || H64 > std::min<int64_t>(kMaxI32 / 128, 65535LL * 4LL) ||
        S64 < 1 || S64 > kMaxGridStrideI32) {
      throw std::invalid_argument("Qi21BhsdToMxfp8Cuda: invalid shape");
    }
    if (pair_mode_) {
      if (B64 != 1 || S64 > kMaxGridStrideI32 / 2 ||
          inputs[1].shape() != inputs[0].shape() ||
          inputs[1].dtype() != bfloat16) {
        throw std::invalid_argument("Qi21BhsdToMxfp8Cuda: invalid pair shape");
      }
    } else if (B64 < 1 || B64 > kMaxGridStrideI32 / S64) {
      throw std::invalid_argument("Qi21BhsdToMxfp8Cuda: invalid batch shape");
    }
    const int64_t M64 = pair_mode_ ? (2 * S64) : (B64 * S64);
    const int64_t pad_m = pad_up(M64, 128);
    if (outputs[0].size() !=
            static_cast<size_t>(M64) * static_cast<size_t>(H64) * 32u ||
        outputs[1].size() !=
            static_cast<size_t>(pad_m) * static_cast<size_t>(H64) * 4u) {
      throw std::invalid_argument("Qi21BhsdToMxfp8Cuda: output size mismatch");
    }

    auto& encoder = cu::get_command_encoder(stream());
    const char* entry =
        pair_mode_ ? "qi21_bhsd_to_mxfp8<1>" : "qi21_bhsd_to_mxfp8<0>";
    auto fn = cu::jit_kernel(encoder.device(), qwen_image_mxfp8_source(), entry);

    const bool x0_is_bshd = is_physical_bshd_128(inputs[0]);
    array x0 = x0_is_bshd
        ? inputs[0]
        : cu::ensure_row_contiguous_aligned<16>(inputs[0], stream(), encoder);
    bool x1_is_bshd = false;
    std::optional<array> x1;
    if (pair_mode_) {
      x1_is_bshd = is_physical_bshd_128(inputs[1]);
      x1 = x1_is_bshd
          ? inputs[1]
          : cu::ensure_row_contiguous_aligned<16>(inputs[1], stream(), encoder);
    }

    auto& out_xq = outputs[0];
    auto& out_xs = outputs[1];
    out_xq.set_data(cu::malloc_async(out_xq.nbytes(), encoder));
    out_xs.set_data(cu::malloc_async(out_xs.nbytes(), encoder));

    encoder.set_input_array(x0);
    if (x1) encoder.set_input_array(*x1);
    encoder.set_output_array(out_xq);
    encoder.set_output_array(out_xs);

    cu::KernelArgs args;
    args.append(x0);
    if (x1) {
      args.append(*x1);
    } else {
      args.append<CUdeviceptr>(0);
    }
    args.append(out_xq);
    args.append(out_xs);
    args.append<int32_t>(static_cast<int32_t>(B64));
    args.append<int32_t>(static_cast<int32_t>(H64));
    args.append<int32_t>(static_cast<int32_t>(S64));
    args.append<int32_t>(x0_is_bshd ? 1 : 0);
    args.append<int32_t>(x1_is_bshd ? 1 : 0);

    const uint32_t gx =
        static_cast<uint32_t>(std::min<int64_t>(pad_m, 1048576));
    const uint32_t gy = static_cast<uint32_t>((H64 + 3) / 4);
    encoder.add_kernel_node_raw(
        fn, dim3(gx, gy, 1), dim3(128, 1, 1), {}, 0, args.args());
  }

 private:
  bool pair_mode_;
};

// ============================================================================
// 21. Qi21SwigluToMxfp8Cuda (Fused SwiGLU + MXFP8 Quantize)
// ============================================================================

class Qi21SwigluToMxfp8Cuda final : public Primitive {
 public:
  explicit Qi21SwigluToMxfp8Cuda(Stream stream) : Primitive(stream) {}

  DEFINE_NAME(Qi21SwigluToMxfp8Cuda)

  bool is_equivalent(const Primitive& other) const override {
    return typeid(*this) == typeid(other);
  }

  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    if (inputs.size() != 1u || inputs[0].ndim() < 2) {
      throw std::invalid_argument("Qi21SwigluToMxfp8Cuda: invalid inputs");
    }
    const int64_t two_n = inputs[0].shape(-1);
    if (two_n < 256 || (two_n % 256) != 0 || two_n > kMaxTileI32) {
      throw std::invalid_argument(
          "Qi21SwigluToMxfp8Cuda: last dim must be 2*N with N % 128 == 0");
    }
    const int64_t N = two_n / 2;
    const uint64_t m_u64 =
        static_cast<uint64_t>(inputs[0].size()) / static_cast<uint64_t>(two_n);
    if (m_u64 > static_cast<uint64_t>(kMaxTileI32)) {
      throw std::invalid_argument(
          "Qi21SwigluToMxfp8Cuda: output dimension overflow");
    }
    const int64_t M = static_cast<int64_t>(m_u64);
    const int64_t pad_m =
        checked_pad_up(M, 128, kMaxI32, "Qi21SwigluToMxfp8Cuda");
    const int64_t pad_ng =
        checked_pad_up(N >> 5, 4, kMaxI32, "Qi21SwigluToMxfp8Cuda");
    return {
        Shape{static_cast<ShapeElem>(M), static_cast<ShapeElem>(N >> 2)},
        Shape{static_cast<ShapeElem>(pad_m), static_cast<ShapeElem>(pad_ng)},
    };
  }

  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error("Qi21SwigluToMxfp8Cuda requires CUDA");
  }

  void eval_gpu(
      const std::vector<array>& inputs,
      std::vector<array>& outputs) override {
    if (inputs.size() != 1u || outputs.size() != 2u || inputs[0].ndim() < 2 ||
        inputs[0].dtype() != bfloat16) {
      throw std::invalid_argument(
          "Qi21SwigluToMxfp8Cuda: invalid inputs/outputs");
    }
    const int64_t two_n = inputs[0].shape(-1);
    if (two_n < 256 || (two_n % 256) != 0 || two_n > kMaxTileI32) {
      throw std::invalid_argument("Qi21SwigluToMxfp8Cuda: unsupported N");
    }
    const int64_t N64 = two_n / 2;
    const int64_t M64 = static_cast<int64_t>(inputs[0].size()) / two_n;
    const int64_t pad_m = pad_up(M64, 128);
    const int64_t pad_ng = pad_up(N64 >> 5, 4);
    const int64_t cbg_cnt = pad_ng / 4;
    const int64_t rb_cnt = pad_m / 128;
    if (M64 < 1 || M64 > kMaxTileI32 || rb_cnt > 65535 || cbg_cnt > 65535 ||
        outputs[0].size() !=
            static_cast<size_t>(M64) * static_cast<size_t>(N64 >> 2) ||
        outputs[1].size() !=
            static_cast<size_t>(pad_m) * static_cast<size_t>(pad_ng)) {
      throw std::invalid_argument(
          "Qi21SwigluToMxfp8Cuda: grid overflow or output size mismatch");
    }

    auto& encoder = cu::get_command_encoder(stream());
    auto fn = cu::jit_kernel(
        encoder.device(), qwen_image_mxfp8_source(), "qi21_swiglu_to_mxfp8");

    array gu =
        cu::ensure_row_contiguous_aligned<16>(inputs[0], stream(), encoder);
    auto& out_xq = outputs[0];
    auto& out_xs = outputs[1];
    out_xq.set_data(cu::malloc_async(out_xq.nbytes(), encoder));
    out_xs.set_data(cu::malloc_async(out_xs.nbytes(), encoder));

    encoder.set_input_array(gu);
    encoder.set_output_array(out_xq);
    encoder.set_output_array(out_xs);

    cu::KernelArgs args;
    args.append(gu);
    args.append(out_xq);
    args.append(out_xs);
    args.append<int32_t>(static_cast<int32_t>(M64));
    args.append<int32_t>(static_cast<int32_t>(N64));

    encoder.add_kernel_node_raw(
        fn,
        dim3(static_cast<uint32_t>(cbg_cnt), static_cast<uint32_t>(rb_cnt), 1),
        dim3(256, 1, 1), {}, 0, args.args());
  }
};

// ============================================================================
// 22. Qi21QkvNormRopeSplitCuda (Split-KV Batched QKV + QK-RMSNorm + RoPE)
// ============================================================================

class Qi21QkvNormRopeSplitCuda final : public Primitive {
 public:
  Qi21QkvNormRopeSplitCuda(
      Stream stream, int32_t num_heads, int32_t head_dim, float eps)
      : Primitive(stream),
        num_heads_(num_heads),
        head_dim_(head_dim),
        eps_(eps) {}

  DEFINE_NAME(Qi21QkvNormRopeSplitCuda)

  bool is_equivalent(const Primitive& other) const override {
    const auto* rhs = dynamic_cast<const Qi21QkvNormRopeSplitCuda*>(&other);
    return rhs && rhs->num_heads_ == num_heads_ &&
        rhs->head_dim_ == head_dim_ && rhs->eps_ == eps_;
  }

  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    if (inputs.size() != 5u || inputs[0].ndim() != 3) {
      throw std::invalid_argument("Qi21QkvNormRopeSplitCuda: invalid inputs");
    }
    Shape qkv_out{
        inputs[0].shape(0),
        static_cast<ShapeElem>(num_heads_),
        inputs[0].shape(1),
        static_cast<ShapeElem>(head_dim_),
    };
    return {qkv_out, qkv_out, std::move(qkv_out)};
  }

  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error("Qi21QkvNormRopeSplitCuda requires CUDA");
  }

  void eval_gpu(
      const std::vector<array>& inputs,
      std::vector<array>& outputs) override {
    const Dtype dt = inputs.empty() ? float32 : inputs[0].dtype();
    if (inputs.size() != 5u || outputs.size() != 3u || inputs[0].ndim() != 3 ||
        !is_supported_float_dtype(dt)) {
      throw std::invalid_argument(
          "Qi21QkvNormRopeSplitCuda: invalid inputs/outputs");
    }
    const int64_t B64 = inputs[0].shape(0);
    const int64_t S64 = inputs[0].shape(1);
    const int64_t H64 = static_cast<int64_t>(num_heads_);
    const int64_t D64 = static_cast<int64_t>(head_dim_);
    bool cos_batched = false;
    bool sin_batched = false;
    if (B64 < 1 || B64 > 65535 || S64 < 1 || S64 > kMaxTileI32 || H64 < 1 ||
        H64 > 65535LL * 4LL || D64 < 2 || (D64 & 1) != 0 || D64 > kMaxTileI32 ||
        inputs[0].shape(2) != 3LL * H64 * D64 || inputs[1].dtype() != dt ||
        inputs[1].ndim() != 1 || inputs[1].shape(0) != D64 ||
        inputs[2].dtype() != dt || inputs[2].ndim() != 1 ||
        inputs[2].shape(0) != D64 ||
        !validate_split_rope_table(inputs[3], B64, S64, D64 / 2, cos_batched) ||
        !validate_split_rope_table(inputs[4], B64, S64, D64 / 2, sin_batched) ||
        cos_batched != sin_batched) {
      throw std::invalid_argument("Qi21QkvNormRopeSplitCuda: invalid shape");
    }
    const size_t out_elems = static_cast<size_t>(B64) *
        static_cast<size_t>(H64) * static_cast<size_t>(S64) *
        static_cast<size_t>(D64);
    if (outputs[0].size() != out_elems || outputs[1].size() != out_elems ||
        outputs[2].size() != out_elems) {
      throw std::invalid_argument(
          "Qi21QkvNormRopeSplitCuda: output size mismatch");
    }

    auto& encoder = cu::get_command_encoder(stream());
    static constexpr const char* kEntries[3] = {
        "qi21_qkv_norm_rope_b2_split<nv_bfloat16>",
        "qi21_qkv_norm_rope_b2_split<__half>",
        "qi21_qkv_norm_rope_b2_split<float>",
    };
    auto fn = cu::jit_kernel(
        encoder.device(), qwen_image_ops_source(), kEntries[float_dtype_idx(dt)]);

    array qkv =
        cu::ensure_row_contiguous_aligned<16>(inputs[0], stream(), encoder);
    array norm_q_w =
        cu::ensure_row_contiguous_aligned<16>(inputs[1], stream(), encoder);
    array norm_k_w =
        cu::ensure_row_contiguous_aligned<16>(inputs[2], stream(), encoder);
    array cos_arr =
        cu::ensure_row_contiguous_aligned<16>(inputs[3], stream(), encoder);
    array sin_arr =
        cu::ensure_row_contiguous_aligned<16>(inputs[4], stream(), encoder);

    for (auto& o : outputs) {
      o.set_data(cu::malloc_async(o.nbytes(), encoder));
    }
    encoder.set_input_array(qkv);
    encoder.set_input_array(norm_q_w);
    encoder.set_input_array(norm_k_w);
    encoder.set_input_array(cos_arr);
    encoder.set_input_array(sin_arr);
    encoder.set_output_array(outputs[0]);
    encoder.set_output_array(outputs[1]);
    encoder.set_output_array(outputs[2]);

    cu::KernelArgs args;
    args.append(qkv);
    args.append(norm_q_w);
    args.append(norm_k_w);
    args.append(cos_arr);
    args.append(sin_arr);
    args.append(outputs[0]);
    args.append(outputs[1]);
    args.append(outputs[2]);
    args.append<int32_t>(static_cast<int32_t>(B64));
    args.append<int32_t>(num_heads_);
    args.append<int32_t>(head_dim_);
    args.append<int32_t>(static_cast<int32_t>(S64));
    args.append<int32_t>(cos_batched ? 1 : 0);
    args.append<float>(eps_);

    const uint32_t gx = static_cast<uint32_t>(S64);
    const uint32_t gy = static_cast<uint32_t>((num_heads_ + 3) / 4);
    encoder.add_kernel_node_raw(
        fn, dim3(gx, gy, static_cast<uint32_t>(B64)), dim3(128, 1, 1), {}, 0,
        args.args());
  }

 private:
  int32_t num_heads_;
  int32_t head_dim_;
  float eps_;
};

// ============================================================================
// 23. Qi21QkvNormRopeSageCuda (Split-KV QKV Norm/RoPE -> Sage1 or Sage2)
// ============================================================================

class Qi21QkvNormRopeSageCuda final : public Primitive {
 public:
  Qi21QkvNormRopeSageCuda(
      Stream stream, int32_t num_heads, float eps, int32_t sage_mode)
      : Primitive(stream),
        num_heads_(num_heads),
        eps_(eps),
        sage_mode_(sage_mode) {}

  DEFINE_NAME(Qi21QkvNormRopeSageCuda)

  bool is_equivalent(const Primitive& other) const override {
    const auto* rhs = dynamic_cast<const Qi21QkvNormRopeSageCuda*>(&other);
    return rhs && rhs->num_heads_ == num_heads_ && rhs->eps_ == eps_ &&
        rhs->sage_mode_ == sage_mode_;
  }

  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    if (inputs.size() != 5u || inputs[0].ndim() != 3) {
      throw std::invalid_argument("Qi21QkvNormRopeSageCuda: invalid inputs");
    }
    const int64_t B = inputs[0].shape(0);
    const int64_t S = inputs[0].shape(1);
    const int64_t H = static_cast<int64_t>(num_heads_);
    if (S < 0 || S > kMaxTileI32) {
      throw std::invalid_argument(
          "Qi21QkvNormRopeSageCuda: output dimension overflow");
    }
    const int64_t S_pad = checked_pad_up(
        S, (sage_mode_ == 2) ? 128 : 64, kMaxI32, "Qi21QkvNormRopeSageCuda");
    Shape q_i8{static_cast<ShapeElem>(B), static_cast<ShapeElem>(H),
               static_cast<ShapeElem>(S), 128};
    Shape q_sc{static_cast<ShapeElem>(B), static_cast<ShapeElem>(H),
               static_cast<ShapeElem>((S + 15) / 16)};
    Shape k_i8{static_cast<ShapeElem>(B), static_cast<ShapeElem>(H),
               static_cast<ShapeElem>(S_pad), 128};
    Shape k_sc{static_cast<ShapeElem>(B), static_cast<ShapeElem>(H),
               static_cast<ShapeElem>(S_pad / 64)};
    Shape k_mean{static_cast<ShapeElem>(B), static_cast<ShapeElem>(H), 128};
    if (sage_mode_ == 2) {
      Shape vt{static_cast<ShapeElem>(B), static_cast<ShapeElem>(H), 128,
               static_cast<ShapeElem>(S_pad)};
      Shape v_sc{static_cast<ShapeElem>(B), static_cast<ShapeElem>(H), 128};
      return {std::move(q_i8),   std::move(q_sc), std::move(k_i8),
              std::move(k_sc),   std::move(k_mean), std::move(vt),
              std::move(v_sc)};
    }
    Shape v_bf16{static_cast<ShapeElem>(B), static_cast<ShapeElem>(H),
                 static_cast<ShapeElem>(S), 128};
    return {std::move(q_i8), std::move(q_sc),   std::move(k_i8),
            std::move(k_sc), std::move(k_mean), std::move(v_bf16)};
  }

  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error("Qi21QkvNormRopeSageCuda requires CUDA");
  }

  void eval_gpu(
      const std::vector<array>& inputs,
      std::vector<array>& outputs) override {
    const size_t expected_out = (sage_mode_ == 2) ? 7u : 6u;
    if (inputs.size() != 5u || outputs.size() != expected_out ||
        (sage_mode_ != 1 && sage_mode_ != 2) || inputs[0].ndim() != 3 ||
        inputs[0].dtype() != bfloat16) {
      throw std::invalid_argument(
          "Qi21QkvNormRopeSageCuda: invalid inputs/outputs");
    }
    const int64_t B64 = inputs[0].shape(0);
    const int64_t S64 = inputs[0].shape(1);
    const int64_t H64 = static_cast<int64_t>(num_heads_);
    const int64_t S_pad64 = pad_up(S64, (sage_mode_ == 2) ? 128 : 64);
    bool cos_batched = false;
    bool sin_batched = false;
    if (B64 < 1 || B64 > 65535 || S64 < 1 || S64 > kMaxTileI32 || H64 < 1 ||
        H64 > 65535 || inputs[0].shape(2) != 3LL * H64 * 128LL ||
        inputs[1].dtype() != bfloat16 || inputs[1].ndim() != 1 ||
        inputs[1].shape(0) != 128 || inputs[2].dtype() != bfloat16 ||
        inputs[2].ndim() != 1 || inputs[2].shape(0) != 128 ||
        !validate_split_rope_table(inputs[3], B64, S64, 64, cos_batched) ||
        !validate_split_rope_table(inputs[4], B64, S64, 64, sin_batched) ||
        cos_batched != sin_batched) {
      throw std::invalid_argument("Qi21QkvNormRopeSageCuda: invalid shape");
    }
    const size_t bh = static_cast<size_t>(B64) * static_cast<size_t>(H64);
    if (outputs[0].size() != bh * static_cast<size_t>(S64) * 128u ||
        outputs[1].size() != bh * static_cast<size_t>((S64 + 15) / 16) ||
        outputs[2].size() != bh * static_cast<size_t>(S_pad64) * 128u ||
        outputs[3].size() != bh * static_cast<size_t>(S_pad64 / 64) ||
        outputs[4].size() != bh * 128u) {
      throw std::invalid_argument(
          "Qi21QkvNormRopeSageCuda: Q/K output size mismatch");
    }
    if (sage_mode_ == 2) {
      if (outputs[5].size() != bh * 128u * static_cast<size_t>(S_pad64) ||
          outputs[6].size() != bh * 128u) {
        throw std::invalid_argument(
            "Qi21QkvNormRopeSageCuda: Sage2 V output size mismatch");
      }
    } else if (outputs[5].size() != bh * static_cast<size_t>(S64) * 128u) {
      throw std::invalid_argument(
          "Qi21QkvNormRopeSageCuda: Sage1 V output size mismatch");
    }

    auto& encoder = cu::get_command_encoder(stream());
    auto fn_scale = cu::jit_kernel(
        encoder.device(), qwen_image_ops_source(), "qi21_qkv_v_ch_scale<true>");
    auto fn_quant = cu::jit_kernel(
        encoder.device(),
        qwen_image_ops_source(),
        (sage_mode_ == 2) ? "qi21_qkv_norm_rope_sage_quant<true, true>"
                          : "qi21_qkv_norm_rope_sage_quant<false, false>");

    array qkv =
        cu::ensure_row_contiguous_aligned<16>(inputs[0], stream(), encoder);
    array norm_q_w =
        cu::ensure_row_contiguous_aligned<16>(inputs[1], stream(), encoder);
    array norm_k_w =
        cu::ensure_row_contiguous_aligned<16>(inputs[2], stream(), encoder);
    array cos_arr =
        cu::ensure_row_contiguous_aligned<16>(inputs[3], stream(), encoder);
    array sin_arr =
        cu::ensure_row_contiguous_aligned<16>(inputs[4], stream(), encoder);

    for (auto& o : outputs) {
      o.set_data(cu::malloc_async(o.nbytes(), encoder));
    }

    const int32_t B = static_cast<int32_t>(B64);
    const int32_t H = static_cast<int32_t>(H64);
    const int32_t S = static_cast<int32_t>(S64);
    const int32_t S_pad = static_cast<int32_t>(S_pad64);
    const int32_t cb_flag = cos_batched ? 1 : 0;

    // Pass 1: compute K channel mean (+ V channel FP8 scale for Sage2)
    {
      encoder.set_input_array(qkv);
      encoder.set_input_array(norm_k_w);
      encoder.set_input_array(cos_arr);
      encoder.set_input_array(sin_arr);
      encoder.set_output_array(outputs[4]);
      if (sage_mode_ == 2) {
        encoder.set_output_array(outputs[6]);
      }

      cu::KernelArgs args;
      args.append(qkv);
      args.append(norm_k_w);
      args.append(cos_arr);
      args.append(sin_arr);
      if (sage_mode_ == 2) {
        args.append(outputs[6]);
      } else {
        args.append<CUdeviceptr>(0);
      }
      args.append(outputs[4]);
      args.append<int32_t>(B);
      args.append<int32_t>(H);
      args.append<int32_t>(S);
      args.append<int32_t>(cb_flag);
      args.append<float>(eps_);

      encoder.add_kernel_node_raw(
          fn_scale,
          dim3(static_cast<uint32_t>(H), static_cast<uint32_t>(B), 1),
          dim3(256, 1, 1), {}, 0, args.args());
    }

    // Pass 2: fused Q/K norm + RoPE + INT8 quant + V BF16 copy or FP8 transpose
    {
      encoder.set_input_array(qkv);
      encoder.set_input_array(norm_q_w);
      encoder.set_input_array(norm_k_w);
      encoder.set_input_array(cos_arr);
      encoder.set_input_array(sin_arr);
      encoder.set_input_array(outputs[4]);
      if (sage_mode_ == 2) {
        encoder.set_input_array(outputs[6]);
      }
      encoder.set_output_array(outputs[0]);
      encoder.set_output_array(outputs[1]);
      encoder.set_output_array(outputs[2]);
      encoder.set_output_array(outputs[3]);
      encoder.set_output_array(outputs[5]);

      cu::KernelArgs args;
      args.append(qkv);
      args.append(norm_q_w);
      args.append(norm_k_w);
      args.append(cos_arr);
      args.append(sin_arr);
      args.append(outputs[4]);
      if (sage_mode_ == 2) {
        args.append(outputs[6]);
      } else {
        args.append<CUdeviceptr>(0);
      }
      args.append(outputs[0]);
      args.append(outputs[1]);
      args.append(outputs[2]);
      args.append(outputs[3]);
      if (sage_mode_ == 2) {
        args.append<CUdeviceptr>(0);
        args.append(outputs[5]);
      } else {
        args.append(outputs[5]);
        args.append<CUdeviceptr>(0);
      }
      args.append<int32_t>(B);
      args.append<int32_t>(H);
      args.append<int32_t>(S);
      args.append<int32_t>(S_pad);
      args.append<int32_t>(cb_flag);
      args.append<float>(eps_);

      const uint32_t gx = static_cast<uint32_t>(S_pad / 64);
      encoder.add_kernel_node_raw(
          fn_quant,
          dim3(gx, static_cast<uint32_t>(H), static_cast<uint32_t>(B)),
          dim3(128, 1, 1), {}, 0, args.args());
    }
  }

 private:
  int32_t num_heads_;
  float eps_;
  int32_t sage_mode_;
};

// ============================================================================
// 24. Qi21KvPrefixToSageCuda (One-Shot Prefix KV -> Sage1 / Sage2)
// ============================================================================

class Qi21KvPrefixToSageCuda final : public Primitive {
 public:
  Qi21KvPrefixToSageCuda(Stream stream, int32_t sage_mode)
      : Primitive(stream), sage_mode_(sage_mode) {}

  DEFINE_NAME(Qi21KvPrefixToSageCuda)

  bool is_equivalent(const Primitive& other) const override {
    const auto* rhs = dynamic_cast<const Qi21KvPrefixToSageCuda*>(&other);
    return rhs && rhs->sage_mode_ == sage_mode_;
  }

  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    if (inputs.size() != (sage_mode_ == 2 ? 2u : 1u) || inputs[0].ndim() != 4) {
      throw std::invalid_argument("Qi21KvPrefixToSageCuda: invalid inputs");
    }
    const int64_t H = inputs[0].shape(1);
    const int64_t S_pre = inputs[0].shape(2);
    if (S_pre < 0 || S_pre > kMaxTileI32) {
      throw std::invalid_argument(
          "Qi21KvPrefixToSageCuda: output dimension overflow");
    }
    const int64_t S_pad = checked_pad_up(
        S_pre, (sage_mode_ == 2) ? 128 : 64, kMaxI32, "Qi21KvPrefixToSageCuda");
    Shape k_i8{1, static_cast<ShapeElem>(H), static_cast<ShapeElem>(S_pad), 128};
    Shape k_sc{1, static_cast<ShapeElem>(H), static_cast<ShapeElem>(S_pad / 64)};
    Shape k_mean{1, static_cast<ShapeElem>(H), 128};
    if (sage_mode_ == 2) {
      Shape vt{1, static_cast<ShapeElem>(H), 128, static_cast<ShapeElem>(S_pad)};
      Shape v_sc{1, static_cast<ShapeElem>(H), 128};
      return {std::move(k_i8), std::move(k_sc), std::move(k_mean),
              std::move(vt), std::move(v_sc)};
    }
    return {std::move(k_i8), std::move(k_sc), std::move(k_mean)};
  }

  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error("Qi21KvPrefixToSageCuda requires CUDA");
  }

  void eval_gpu(
      const std::vector<array>& inputs,
      std::vector<array>& outputs) override {
    const bool is_s2 = (sage_mode_ == 2);
    if ((sage_mode_ != 1 && sage_mode_ != 2) ||
        inputs.size() != (is_s2 ? 2u : 1u) ||
        outputs.size() != (is_s2 ? 5u : 3u) || inputs[0].ndim() != 4 ||
        inputs[0].dtype() != bfloat16 || inputs[0].shape(0) != 1 ||
        inputs[0].shape(3) != 128) {
      throw std::invalid_argument(
          "Qi21KvPrefixToSageCuda: invalid inputs/outputs");
    }
    const int64_t H64 = inputs[0].shape(1);
    const int64_t S_pre64 = inputs[0].shape(2);
    if (H64 < 1 || H64 > kMaxTileI32 || S_pre64 < 1 || S_pre64 > kMaxTileI32) {
      throw std::invalid_argument("Qi21KvPrefixToSageCuda: invalid shape");
    }
    if (is_s2 &&
        (inputs[1].dtype() != bfloat16 || inputs[1].shape() != inputs[0].shape())) {
      throw std::invalid_argument("Qi21KvPrefixToSageCuda: invalid prefix_v");
    }
    const int64_t S_pad64 = pad_up(S_pre64, is_s2 ? 128 : 64);
    if (outputs[0].size() !=
            static_cast<size_t>(H64) * static_cast<size_t>(S_pad64) * 128u ||
        outputs[1].size() !=
            static_cast<size_t>(H64) * static_cast<size_t>(S_pad64 / 64) ||
        outputs[2].size() != static_cast<size_t>(H64) * 128u ||
        (is_s2 &&
         (outputs[3].size() !=
              static_cast<size_t>(H64) * 128u * static_cast<size_t>(S_pad64) ||
          outputs[4].size() != static_cast<size_t>(H64) * 128u))) {
      throw std::invalid_argument(
          "Qi21KvPrefixToSageCuda: output size mismatch");
    }

    auto& encoder = cu::get_command_encoder(stream());
    auto fn = cu::jit_kernel(
        encoder.device(),
        qwen_image_ops_source(),
        is_s2 ? "qi21_kv_prefix_to_sage<true, true>"
              : "qi21_kv_prefix_to_sage<false, false>");

    array pk =
        cu::ensure_row_contiguous_aligned<16>(inputs[0], stream(), encoder);
    std::optional<array> pv;
    if (is_s2) {
      pv = cu::ensure_row_contiguous_aligned<16>(inputs[1], stream(), encoder);
    }

    for (auto& o : outputs) {
      o.set_data(cu::malloc_async(o.nbytes(), encoder));
    }
    encoder.set_input_array(pk);
    if (pv) encoder.set_input_array(*pv);
    for (auto& o : outputs) {
      encoder.set_output_array(o);
    }

    cu::KernelArgs args;
    args.append(pk);
    if (pv) {
      args.append(*pv);
    } else {
      args.append<CUdeviceptr>(0);
    }
    args.append(outputs[0]);
    args.append(outputs[1]);
    args.append(outputs[2]);
    if (is_s2) {
      args.append(outputs[3]);
      args.append(outputs[4]);
    } else {
      args.append<CUdeviceptr>(0);
      args.append<CUdeviceptr>(0);
    }
    args.append<int32_t>(static_cast<int32_t>(H64));
    args.append<int32_t>(static_cast<int32_t>(S_pre64));
    args.append<int32_t>(static_cast<int32_t>(S_pad64));

    encoder.add_kernel_node_raw(
        fn, dim3(static_cast<uint32_t>(H64), 1, 1), dim3(256, 1, 1), {}, 0,
        args.args());
  }

 private:
  int32_t sage_mode_;
};

// ============================================================================
// 25. Qi21DitSdpaBf16Cuda (Split-KV BF16 FlashAttention-2, 3 Epilogue Modes)
// ============================================================================

class Qi21DitSdpaBf16Cuda final : public Primitive {
 public:
  Qi21DitSdpaBf16Cuda(
      Stream stream, float scale, int32_t out_mode, bool has_pre0, bool has_pre1)
      : Primitive(stream),
        scale_(scale),
        out_mode_(out_mode),
        has_pre0_(has_pre0),
        has_pre1_(has_pre1) {}

  DEFINE_NAME(Qi21DitSdpaBf16Cuda)

  bool is_equivalent(const Primitive& other) const override {
    const auto* rhs = dynamic_cast<const Qi21DitSdpaBf16Cuda*>(&other);
    return rhs && rhs->scale_ == scale_ && rhs->out_mode_ == out_mode_ &&
        rhs->has_pre0_ == has_pre0_ && rhs->has_pre1_ == has_pre1_;
  }

  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    if (inputs.size() < 3u || inputs[0].ndim() != 4) {
      throw std::invalid_argument("Qi21DitSdpaBf16Cuda: invalid inputs");
    }
    const int64_t B = inputs[0].shape(0);
    const int64_t H = inputs[0].shape(1);
    const int64_t S_q = inputs[0].shape(2);
    if (out_mode_ == 0) {
      return {Shape{static_cast<ShapeElem>(B), static_cast<ShapeElem>(H),
                    static_cast<ShapeElem>(S_q), 128}};
    }
    const int64_t M =
        checked_mul_i64(B, S_q, kMaxTileI32, "Qi21DitSdpaBf16Cuda");
    if (out_mode_ == 1) {
      const int64_t H128 =
          checked_mul_i64(H, 128, kMaxI32, "Qi21DitSdpaBf16Cuda");
      const int64_t H2 = checked_mul_i64(H, 2, kMaxI32, "Qi21DitSdpaBf16Cuda");
      return {
          Shape{static_cast<ShapeElem>(M), static_cast<ShapeElem>(H128)},
          Shape{static_cast<ShapeElem>(M), static_cast<ShapeElem>(H2)},
      };
    }
    const int64_t pad_m =
        checked_pad_up(M, 128, kMaxI32, "Qi21DitSdpaBf16Cuda");
    const int64_t H32 = checked_mul_i64(H, 32, kMaxI32, "Qi21DitSdpaBf16Cuda");
    const int64_t H4 = checked_mul_i64(H, 4, kMaxI32, "Qi21DitSdpaBf16Cuda");
    return {
        Shape{static_cast<ShapeElem>(M), static_cast<ShapeElem>(H32)},
        Shape{static_cast<ShapeElem>(pad_m), static_cast<ShapeElem>(H4)},
    };
  }

  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error("Qi21DitSdpaBf16Cuda requires CUDA");
  }

  void eval_gpu(
      const std::vector<array>& inputs,
      std::vector<array>& outputs) override {
    const size_t expected_in =
        3u + (has_pre0_ ? 2u : 0u) + (has_pre1_ ? 2u : 0u);
    const size_t expected_out = (out_mode_ == 0) ? 1u : 2u;
    if (inputs.size() != expected_in || outputs.size() != expected_out ||
        out_mode_ < 0 || out_mode_ > 2 || inputs[0].ndim() != 4 ||
        inputs[0].dtype() != bfloat16 || inputs[1].dtype() != bfloat16 ||
        inputs[2].dtype() != bfloat16 || inputs[1].shape() != inputs[0].shape() ||
        inputs[2].shape() != inputs[0].shape() || inputs[0].shape(3) != 128) {
      throw std::invalid_argument(
          "Qi21DitSdpaBf16Cuda: invalid inputs/outputs");
    }
    const int64_t B64 = inputs[0].shape(0);
    const int64_t H64 = inputs[0].shape(1);
    const int64_t S_q64 = inputs[0].shape(2);
    if (B64 < 1 || B64 > 65535 || H64 < 1 || H64 > 65535 || S_q64 < 1 ||
        S_q64 > kMaxTileI32) {
      throw std::invalid_argument("Qi21DitSdpaBf16Cuda: invalid shape");
    }
    if ((has_pre0_ || has_pre1_) && B64 > 2) {
      throw std::invalid_argument(
          "Qi21DitSdpaBf16Cuda: prefix KV requires B <= 2");
    }
    if (has_pre1_ && B64 != 2) {
      throw std::invalid_argument(
          "Qi21DitSdpaBf16Cuda: pre_k1/v1 requires B == 2");
    }

    size_t idx = 3;
    int64_t S_pre0 = 0;
    size_t pre0_k_idx = 0, pre0_v_idx = 0;
    if (has_pre0_) {
      pre0_k_idx = idx++;
      pre0_v_idx = idx++;
      const auto& pk0 = inputs[pre0_k_idx];
      const auto& pv0 = inputs[pre0_v_idx];
      if (pk0.dtype() != bfloat16 || pv0.dtype() != bfloat16 || pk0.ndim() != 4 ||
          pv0.ndim() != 4 || pk0.shape() != pv0.shape() || pk0.shape(0) != 1 ||
          pk0.shape(1) != H64 || pk0.shape(3) != 128 || pk0.shape(2) < 0 ||
          pk0.shape(2) > kMaxTileI32) {
        throw std::invalid_argument("Qi21DitSdpaBf16Cuda: invalid pre0 KV");
      }
      S_pre0 = pk0.shape(2);
    }
    int64_t S_pre1 = 0;
    size_t pre1_k_idx = 0, pre1_v_idx = 0;
    if (has_pre1_) {
      pre1_k_idx = idx++;
      pre1_v_idx = idx++;
      const auto& pk1 = inputs[pre1_k_idx];
      const auto& pv1 = inputs[pre1_v_idx];
      if (pk1.dtype() != bfloat16 || pv1.dtype() != bfloat16 || pk1.ndim() != 4 ||
          pv1.ndim() != 4 || pk1.shape() != pv1.shape() || pk1.shape(0) != 1 ||
          pk1.shape(1) != H64 || pk1.shape(3) != 128 || pk1.shape(2) < 0 ||
          pk1.shape(2) > kMaxTileI32) {
        throw std::invalid_argument("Qi21DitSdpaBf16Cuda: invalid pre1 KV");
      }
      S_pre1 = pk1.shape(2);
    }

    const int64_t M64 = B64 * S_q64;
    if (out_mode_ == 0) {
      if (outputs[0].size() != static_cast<size_t>(M64) *
              static_cast<size_t>(H64) * 128u) {
        throw std::invalid_argument(
            "Qi21DitSdpaBf16Cuda: mode 0 output size mismatch");
      }
    } else {
      if (M64 > kMaxTileI32 || H64 > kMaxI32 / 128) {
        throw std::invalid_argument(
            "Qi21DitSdpaBf16Cuda: quantized output dimension overflow");
      }
      if (out_mode_ == 1) {
        if (outputs[0].size() !=
                static_cast<size_t>(M64) * static_cast<size_t>(H64) * 128u ||
            outputs[1].size() !=
                static_cast<size_t>(M64) * static_cast<size_t>(H64) * 2u) {
          throw std::invalid_argument(
              "Qi21DitSdpaBf16Cuda: mode 1 output size mismatch");
        }
      } else {
        const int64_t pad_m = pad_up(M64, 128);
        if (outputs[0].size() !=
                static_cast<size_t>(M64) * static_cast<size_t>(H64) * 32u ||
            outputs[1].size() !=
                static_cast<size_t>(pad_m) * static_cast<size_t>(H64) * 4u) {
          throw std::invalid_argument(
              "Qi21DitSdpaBf16Cuda: mode 2 output size mismatch");
        }
      }
    }

    auto& encoder = cu::get_command_encoder(stream());
    static constexpr const char* kEntries[3] = {
        "qi21_dit_sdpa_bf16<0>",
        "qi21_dit_sdpa_bf16<1>",
        "qi21_dit_sdpa_bf16<2>",
    };
    auto fn = cu::jit_kernel(
        encoder.device(), qwen_image_dit_sdpa_source(), kEntries[out_mode_]);

    array q = cu::ensure_row_contiguous_aligned<16>(inputs[0], stream(), encoder);
    array cur_k =
        cu::ensure_row_contiguous_aligned<16>(inputs[1], stream(), encoder);
    array cur_v =
        cu::ensure_row_contiguous_aligned<16>(inputs[2], stream(), encoder);
    std::optional<array> pre_k0, pre_v0, pre_k1, pre_v1;
    if (S_pre0 > 0) {
      pre_k0 = cu::ensure_row_contiguous_aligned<16>(
          inputs[pre0_k_idx], stream(), encoder);
      pre_v0 = cu::ensure_row_contiguous_aligned<16>(
          inputs[pre0_v_idx], stream(), encoder);
    }
    if (S_pre1 > 0) {
      pre_k1 = cu::ensure_row_contiguous_aligned<16>(
          inputs[pre1_k_idx], stream(), encoder);
      pre_v1 = cu::ensure_row_contiguous_aligned<16>(
          inputs[pre1_v_idx], stream(), encoder);
    }

    for (auto& o : outputs) {
      o.set_data(cu::malloc_async(o.nbytes(), encoder));
    }
    encoder.set_input_array(q);
    encoder.set_input_array(cur_k);
    encoder.set_input_array(cur_v);
    if (pre_k0) {
      encoder.set_input_array(*pre_k0);
      encoder.set_input_array(*pre_v0);
    }
    if (pre_k1) {
      encoder.set_input_array(*pre_k1);
      encoder.set_input_array(*pre_v1);
    }
    for (auto& o : outputs) {
      encoder.set_output_array(o);
    }

    cu::KernelArgs args;
    args.append(q);
    args.append(cur_k);
    args.append(cur_v);
    if (pre_k0) {
      args.append(*pre_k0);
      args.append(*pre_v0);
    } else {
      args.append<CUdeviceptr>(0);
      args.append<CUdeviceptr>(0);
    }
    if (pre_k1) {
      args.append(*pre_k1);
      args.append(*pre_v1);
    } else {
      args.append<CUdeviceptr>(0);
      args.append<CUdeviceptr>(0);
    }
    if (out_mode_ == 0) {
      args.append(outputs[0]);
      args.append<CUdeviceptr>(0);
      args.append<CUdeviceptr>(0);
    } else {
      args.append<CUdeviceptr>(0);
      args.append(outputs[0]);
      args.append(outputs[1]);
    }
    args.append<int32_t>(static_cast<int32_t>(B64));
    args.append<int32_t>(static_cast<int32_t>(H64));
    args.append<int32_t>(static_cast<int32_t>(S_q64));
    args.append<int32_t>(static_cast<int32_t>(S_pre0));
    args.append<int32_t>(static_cast<int32_t>(S_pre1));
    args.append<float>(scale_);

    const uint32_t gx = static_cast<uint32_t>((S_q64 + 63) / 64);
    encoder.add_kernel_node_raw(
        fn, dim3(gx, static_cast<uint32_t>(H64), static_cast<uint32_t>(B64)),
        dim3(128, 1, 1), {}, 0, args.args());
  }

 private:
  float scale_;
  int32_t out_mode_;
  bool has_pre0_;
  bool has_pre1_;
};

// ============================================================================
// 26. Qi21DitSdpaSageCuda (Split-KV SageAttention1 & SageAttention2)
// ============================================================================

class Qi21DitSdpaSageCuda final : public Primitive {
 public:
  static constexpr uint32_t kHasCurKMean = 1u << 0;
  static constexpr uint32_t kHasPre0 = 1u << 1;
  static constexpr uint32_t kHasPre0Mean = 1u << 2;
  static constexpr uint32_t kHasPre1 = 1u << 3;
  static constexpr uint32_t kHasPre1Mean = 1u << 4;

  Qi21DitSdpaSageCuda(
      Stream stream,
      int32_t sage_mode,
      int32_t out_mode,
      int64_t s_pre0,
      int64_t s_pre1,
      float scale,
      uint32_t opt_flags)
      : Primitive(stream),
        sage_mode_(sage_mode),
        out_mode_(out_mode),
        s_pre0_(s_pre0),
        s_pre1_(s_pre1),
        scale_(scale),
        opt_flags_(opt_flags) {}

  DEFINE_NAME(Qi21DitSdpaSageCuda)

  bool is_equivalent(const Primitive& other) const override {
    const auto* rhs = dynamic_cast<const Qi21DitSdpaSageCuda*>(&other);
    return rhs && rhs->sage_mode_ == sage_mode_ &&
        rhs->out_mode_ == out_mode_ &&
        (sage_mode_ == 1 ||
         (rhs->s_pre0_ == s_pre0_ && rhs->s_pre1_ == s_pre1_)) &&
        rhs->scale_ == scale_ && rhs->opt_flags_ == opt_flags_;
  }

  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    if (inputs.size() < 5u || inputs[0].ndim() != 4) {
      throw std::invalid_argument("Qi21DitSdpaSageCuda: invalid inputs");
    }
    const int64_t B = inputs[0].shape(0);
    const int64_t H = inputs[0].shape(1);
    const int64_t S_q = inputs[0].shape(2);
    if (out_mode_ == 0) {
      return {Shape{static_cast<ShapeElem>(B), static_cast<ShapeElem>(H),
                    static_cast<ShapeElem>(S_q), 128}};
    }
    const int64_t M =
        checked_mul_i64(B, S_q, kMaxTileI32, "Qi21DitSdpaSageCuda");
    if (out_mode_ == 1) {
      const int64_t H128 =
          checked_mul_i64(H, 128, kMaxI32, "Qi21DitSdpaSageCuda");
      const int64_t H2 = checked_mul_i64(H, 2, kMaxI32, "Qi21DitSdpaSageCuda");
      return {
          Shape{static_cast<ShapeElem>(M), static_cast<ShapeElem>(H128)},
          Shape{static_cast<ShapeElem>(M), static_cast<ShapeElem>(H2)},
      };
    }
    const int64_t pad_m =
        checked_pad_up(M, 128, kMaxI32, "Qi21DitSdpaSageCuda");
    const int64_t H32 = checked_mul_i64(H, 32, kMaxI32, "Qi21DitSdpaSageCuda");
    const int64_t H4 = checked_mul_i64(H, 4, kMaxI32, "Qi21DitSdpaSageCuda");
    return {
        Shape{static_cast<ShapeElem>(M), static_cast<ShapeElem>(H32)},
        Shape{static_cast<ShapeElem>(pad_m), static_cast<ShapeElem>(H4)},
    };
  }

  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error("Qi21DitSdpaSageCuda requires CUDA");
  }

  void eval_gpu(
      const std::vector<array>& inputs,
      std::vector<array>& outputs) override {
    const bool is_s2 = (sage_mode_ == 2);
    const bool has_cur_mean = (opt_flags_ & kHasCurKMean) != 0u;
    const bool has_pre0 = (opt_flags_ & kHasPre0) != 0u;
    const bool has_pre0_mean = (opt_flags_ & kHasPre0Mean) != 0u;
    const bool has_pre1 = (opt_flags_ & kHasPre1) != 0u;
    const bool has_pre1_mean = (opt_flags_ & kHasPre1Mean) != 0u;

    size_t expected_in = 5u + (is_s2 ? 1u : 0u) + (has_cur_mean ? 1u : 0u);
    if (has_pre0) {
      expected_in += 3u + (is_s2 ? 1u : 0u) + (has_pre0_mean ? 1u : 0u);
    }
    if (has_pre1) {
      expected_in += 3u + (is_s2 ? 1u : 0u) + (has_pre1_mean ? 1u : 0u);
    }
    const size_t expected_out = (out_mode_ == 0) ? 1u : 2u;
    if ((sage_mode_ != 1 && sage_mode_ != 2) || out_mode_ < 0 ||
        out_mode_ > 2 || inputs.size() != expected_in ||
        outputs.size() != expected_out) {
      throw std::invalid_argument(
          "Qi21DitSdpaSageCuda: invalid inputs/outputs");
    }

    auto& encoder = cu::get_command_encoder(stream());
    if (is_s2 && !is_sm89_or_newer(encoder.device())) {
      throw std::runtime_error(
          "Qi21DitSdpaSageCuda: SageAttention2 requires SM >= 8.9");
    }

    const int64_t pad_align = is_s2 ? 128 : 64;
    if (inputs[0].ndim() != 4 || inputs[0].dtype() != int8 ||
        inputs[0].shape(3) != 128) {
      throw std::invalid_argument("Qi21DitSdpaSageCuda: invalid q_i8");
    }
    const int64_t B64 = inputs[0].shape(0);
    const int64_t H64 = inputs[0].shape(1);
    const int64_t S_q64 = inputs[0].shape(2);
    if (B64 < 1 || B64 > 65535 || H64 < 1 || H64 > 65535 || S_q64 < 1 ||
        S_q64 > kMaxTileI32) {
      throw std::invalid_argument("Qi21DitSdpaSageCuda: invalid B/H/S_q");
    }
    if ((has_pre0 || has_pre1) && B64 > 2) {
      throw std::invalid_argument(
          "Qi21DitSdpaSageCuda: prefix KV requires B <= 2");
    }
    if (has_pre1 && B64 != 2) {
      throw std::invalid_argument(
          "Qi21DitSdpaSageCuda: pre1 KV requires B == 2");
    }

    size_t idx = 0;
    const size_t i_q = idx++;
    const size_t i_q_sc = idx++;
    const size_t i_cur_k = idx++;
    const size_t i_cur_k_sc = idx++;
    const size_t i_cur_v = idx++;
    const size_t i_cur_v_sc = is_s2 ? idx++ : 0u;
    const size_t i_cur_mean = has_cur_mean ? idx++ : 0u;
    const size_t i_p0_k = has_pre0 ? idx++ : 0u;
    const size_t i_p0_k_sc = has_pre0 ? idx++ : 0u;
    const size_t i_p0_v = has_pre0 ? idx++ : 0u;
    const size_t i_p0_v_sc = (has_pre0 && is_s2) ? idx++ : 0u;
    const size_t i_p0_mean = (has_pre0 && has_pre0_mean) ? idx++ : 0u;
    const size_t i_p1_k = has_pre1 ? idx++ : 0u;
    const size_t i_p1_k_sc = has_pre1 ? idx++ : 0u;
    const size_t i_p1_v = has_pre1 ? idx++ : 0u;
    const size_t i_p1_v_sc = (has_pre1 && is_s2) ? idx++ : 0u;
    const size_t i_p1_mean = (has_pre1 && has_pre1_mean) ? idx++ : 0u;

    const auto& q_sc_in = inputs[i_q_sc];
    const auto& cur_k_in = inputs[i_cur_k];
    const auto& cur_k_sc_in = inputs[i_cur_k_sc];
    const auto& cur_v_in = inputs[i_cur_v];
    if (q_sc_in.dtype() != float32 || q_sc_in.ndim() != 3 ||
        q_sc_in.shape(0) != B64 || q_sc_in.shape(1) != H64 ||
        q_sc_in.shape(2) != (S_q64 + 15) / 16 ||
        cur_k_in.dtype() != int8 || cur_k_in.ndim() != 4 ||
        cur_k_in.shape(0) != B64 || cur_k_in.shape(1) != H64 ||
        cur_k_in.shape(3) != 128) {
      throw std::invalid_argument("Qi21DitSdpaSageCuda: invalid q_sc/cur_k");
    }
    const int64_t S_cur_pad64 = cur_k_in.shape(2);
    if (S_cur_pad64 < S_q64 || (S_cur_pad64 % pad_align) != 0 ||
        S_cur_pad64 > kMaxI32 || cur_k_sc_in.dtype() != float32 ||
        cur_k_sc_in.ndim() != 3 || cur_k_sc_in.shape(0) != B64 ||
        cur_k_sc_in.shape(1) != H64 ||
        cur_k_sc_in.shape(2) != S_cur_pad64 / 64) {
      throw std::invalid_argument("Qi21DitSdpaSageCuda: invalid cur_k_sc");
    }
    if (is_s2) {
      const auto& cur_v_sc_in = inputs[i_cur_v_sc];
      if (cur_v_in.dtype() != uint8 || cur_v_in.ndim() != 4 ||
          cur_v_in.shape(0) != B64 || cur_v_in.shape(1) != H64 ||
          cur_v_in.shape(2) != 128 || cur_v_in.shape(3) != S_cur_pad64 ||
          cur_v_sc_in.dtype() != float32 || cur_v_sc_in.ndim() != 3 ||
          cur_v_sc_in.shape(0) != B64 || cur_v_sc_in.shape(1) != H64 ||
          cur_v_sc_in.shape(2) != 128) {
        throw std::invalid_argument(
            "Qi21DitSdpaSageCuda: invalid Sage2 cur_v/cur_v_sc");
      }
    } else if (
        cur_v_in.dtype() != bfloat16 || cur_v_in.ndim() != 4 ||
        cur_v_in.shape(0) != B64 || cur_v_in.shape(1) != H64 ||
        cur_v_in.shape(2) != S_q64 || cur_v_in.shape(3) != 128) {
      throw std::invalid_argument("Qi21DitSdpaSageCuda: invalid Sage1 cur_v");
    }
    if (has_cur_mean) {
      const auto& cm = inputs[i_cur_mean];
      if (cm.dtype() != float32 || cm.ndim() != 3 || cm.shape(0) != B64 ||
          cm.shape(1) != H64 || cm.shape(2) != 128) {
        throw std::invalid_argument("Qi21DitSdpaSageCuda: invalid cur_k_mean");
      }
    }

    auto validate_prefix = [&](bool present,
                               int64_t stored_s_pre,
                               size_t ik,
                               size_t iks,
                               size_t iv,
                               size_t ivs,
                               bool has_m,
                               size_t im,
                               int64_t& out_s_pre,
                               int64_t& out_pad) {
      out_s_pre = 0;
      out_pad = 0;
      if (!present) {
        return;
      }
      const auto& pk = inputs[ik];
      const auto& pks = inputs[iks];
      const auto& pv = inputs[iv];
      if (pk.dtype() != int8 || pk.ndim() != 4 || pk.shape(0) != 1 ||
          pk.shape(1) != H64 || pk.shape(3) != 128) {
        throw std::invalid_argument("Qi21DitSdpaSageCuda: invalid pre_k");
      }
      out_pad = pk.shape(2);
      if (is_s2) {
        if (stored_s_pre <= 0 || stored_s_pre > kMaxTileI32) {
          throw std::invalid_argument("Qi21DitSdpaSageCuda: invalid s_pre");
        }
        out_s_pre = stored_s_pre;
        const int64_t expected_pad = pad_up(out_s_pre, pad_align);
        if (out_pad != expected_pad || out_pad > kMaxI32 ||
            pks.dtype() != float32 || pks.ndim() != 3 || pks.shape(0) != 1 ||
            pks.shape(1) != H64 || pks.shape(2) != out_pad / 64) {
          throw std::invalid_argument(
              "Qi21DitSdpaSageCuda: invalid Sage2 pre_k/pre_k_sc shape");
        }
        const auto& pvs = inputs[ivs];
        if (pv.dtype() != uint8 || pv.ndim() != 4 || pv.shape(0) != 1 ||
            pv.shape(1) != H64 || pv.shape(2) != 128 || pv.shape(3) != out_pad ||
            pvs.dtype() != float32 || pvs.ndim() != 3 || pvs.shape(0) != 1 ||
            pvs.shape(1) != H64 || pvs.shape(2) != 128) {
          throw std::invalid_argument(
              "Qi21DitSdpaSageCuda: invalid Sage2 pre_v/pre_v_sc");
        }
      } else {
        if (pv.dtype() != bfloat16 || pv.ndim() != 4 || pv.shape(0) != 1 ||
            pv.shape(1) != H64 || pv.shape(3) != 128) {
          throw std::invalid_argument("Qi21DitSdpaSageCuda: invalid Sage1 pre_v");
        }
        // Derive prefix length dynamically from the live unpadded BF16 pre_v
        // tensor so shapeless graph replays with changed prefix length work.
        out_s_pre = pv.shape(2);
        if (out_s_pre < 1 || out_s_pre > kMaxTileI32) {
          throw std::invalid_argument(
              "Qi21DitSdpaSageCuda: invalid Sage1 pre_v length");
        }
        if (out_pad < out_s_pre || (out_pad % pad_align) != 0 ||
            out_pad > kMaxI32 || pks.dtype() != float32 || pks.ndim() != 3 ||
            pks.shape(0) != 1 || pks.shape(1) != H64 ||
            pks.shape(2) < (out_s_pre + 63) / 64 ||
            pks.shape(2) != out_pad / 64) {
          throw std::invalid_argument("Qi21DitSdpaSageCuda: invalid pre_k_sc");
        }
      }
      if (has_m) {
        const auto& pm = inputs[im];
        if (pm.dtype() != float32 || pm.ndim() != 3 || pm.shape(0) != 1 ||
            pm.shape(1) != H64 || pm.shape(2) != 128) {
          throw std::invalid_argument("Qi21DitSdpaSageCuda: invalid pre_k_mean");
        }
      }
    };

    int64_t S_pre0_live64 = 0, S_pre1_live64 = 0;
    int64_t S_pre0_pad64 = 0, S_pre1_pad64 = 0;
    validate_prefix(
        has_pre0, s_pre0_, i_p0_k, i_p0_k_sc, i_p0_v, i_p0_v_sc, has_pre0_mean,
        i_p0_mean, S_pre0_live64, S_pre0_pad64);
    validate_prefix(
        has_pre1, s_pre1_, i_p1_k, i_p1_k_sc, i_p1_v, i_p1_v_sc, has_pre1_mean,
        i_p1_mean, S_pre1_live64, S_pre1_pad64);

    const int64_t M64 = B64 * S_q64;
    if (out_mode_ == 0) {
      if (outputs[0].size() !=
          static_cast<size_t>(M64) * static_cast<size_t>(H64) * 128u) {
        throw std::invalid_argument(
            "Qi21DitSdpaSageCuda: mode 0 output size mismatch");
      }
    } else {
      if (M64 > kMaxTileI32 || H64 > kMaxI32 / 128) {
        throw std::invalid_argument(
            "Qi21DitSdpaSageCuda: quantized output dimension overflow");
      }
      if (out_mode_ == 1) {
        if (outputs[0].size() !=
                static_cast<size_t>(M64) * static_cast<size_t>(H64) * 128u ||
            outputs[1].size() !=
                static_cast<size_t>(M64) * static_cast<size_t>(H64) * 2u) {
          throw std::invalid_argument(
              "Qi21DitSdpaSageCuda: mode 1 output size mismatch");
        }
      } else {
        const int64_t pad_m = pad_up(M64, 128);
        if (outputs[0].size() !=
                static_cast<size_t>(M64) * static_cast<size_t>(H64) * 32u ||
            outputs[1].size() !=
                static_cast<size_t>(pad_m) * static_cast<size_t>(H64) * 4u) {
          throw std::invalid_argument(
              "Qi21DitSdpaSageCuda: mode 2 output size mismatch");
        }
      }
    }

    static constexpr const char* kEntriesS1[3] = {
        "qi21_dit_sdpa_sage_i8_bf16<0>",
        "qi21_dit_sdpa_sage_i8_bf16<1>",
        "qi21_dit_sdpa_sage_i8_bf16<2>",
    };
    static constexpr const char* kEntriesS2[3] = {
        "qi21_dit_sdpa_sage2_i8_fp8<0>",
        "qi21_dit_sdpa_sage2_i8_fp8<1>",
        "qi21_dit_sdpa_sage2_i8_fp8<2>",
    };
    auto fn = cu::jit_kernel(
        encoder.device(),
        qwen_image_dit_sdpa_source(),
        is_s2 ? kEntriesS2[out_mode_] : kEntriesS1[out_mode_]);

    array q_i8 =
        cu::ensure_row_contiguous_aligned<16>(inputs[i_q], stream(), encoder);
    array q_sc =
        cu::ensure_row_contiguous_aligned<4>(inputs[i_q_sc], stream(), encoder);
    array cur_k =
        cu::ensure_row_contiguous_aligned<16>(inputs[i_cur_k], stream(), encoder);
    array cur_k_sc = cu::ensure_row_contiguous_aligned<4>(
        inputs[i_cur_k_sc], stream(), encoder);
    array cur_v =
        cu::ensure_row_contiguous_aligned<16>(inputs[i_cur_v], stream(), encoder);
    std::optional<array> cur_v_sc, cur_mean;
    if (is_s2) {
      cur_v_sc = cu::ensure_row_contiguous_aligned<16>(
          inputs[i_cur_v_sc], stream(), encoder);
    }
    if (has_cur_mean) {
      cur_mean = cu::ensure_row_contiguous_aligned<16>(
          inputs[i_cur_mean], stream(), encoder);
    }
    std::optional<array> p0_k, p0_k_sc, p0_v, p0_v_sc, p0_mean;
    if (has_pre0 && S_pre0_live64 > 0) {
      p0_k = cu::ensure_row_contiguous_aligned<16>(
          inputs[i_p0_k], stream(), encoder);
      p0_k_sc = cu::ensure_row_contiguous_aligned<4>(
          inputs[i_p0_k_sc], stream(), encoder);
      p0_v = cu::ensure_row_contiguous_aligned<16>(
          inputs[i_p0_v], stream(), encoder);
      if (is_s2) {
        p0_v_sc = cu::ensure_row_contiguous_aligned<16>(
            inputs[i_p0_v_sc], stream(), encoder);
      }
      if (has_pre0_mean) {
        p0_mean = cu::ensure_row_contiguous_aligned<16>(
            inputs[i_p0_mean], stream(), encoder);
      }
    }
    std::optional<array> p1_k, p1_k_sc, p1_v, p1_v_sc, p1_mean;
    if (has_pre1 && S_pre1_live64 > 0) {
      p1_k = cu::ensure_row_contiguous_aligned<16>(
          inputs[i_p1_k], stream(), encoder);
      p1_k_sc = cu::ensure_row_contiguous_aligned<4>(
          inputs[i_p1_k_sc], stream(), encoder);
      p1_v = cu::ensure_row_contiguous_aligned<16>(
          inputs[i_p1_v], stream(), encoder);
      if (is_s2) {
        p1_v_sc = cu::ensure_row_contiguous_aligned<16>(
            inputs[i_p1_v_sc], stream(), encoder);
      }
      if (has_pre1_mean) {
        p1_mean = cu::ensure_row_contiguous_aligned<16>(
            inputs[i_p1_mean], stream(), encoder);
      }
    }

    for (auto& o : outputs) {
      o.set_data(cu::malloc_async(o.nbytes(), encoder));
    }
    encoder.set_input_array(q_i8);
    encoder.set_input_array(q_sc);
    encoder.set_input_array(cur_k);
    encoder.set_input_array(cur_k_sc);
    encoder.set_input_array(cur_v);
    if (cur_v_sc) encoder.set_input_array(*cur_v_sc);
    if (cur_mean) encoder.set_input_array(*cur_mean);
    if (p0_k) {
      encoder.set_input_array(*p0_k);
      encoder.set_input_array(*p0_k_sc);
      encoder.set_input_array(*p0_v);
      if (p0_v_sc) encoder.set_input_array(*p0_v_sc);
      if (p0_mean) encoder.set_input_array(*p0_mean);
    }
    if (p1_k) {
      encoder.set_input_array(*p1_k);
      encoder.set_input_array(*p1_k_sc);
      encoder.set_input_array(*p1_v);
      if (p1_v_sc) encoder.set_input_array(*p1_v_sc);
      if (p1_mean) encoder.set_input_array(*p1_mean);
    }
    for (auto& o : outputs) {
      encoder.set_output_array(o);
    }

    auto append_opt = [](cu::KernelArgs& a, const std::optional<array>& opt) {
      if (opt) {
        a.append(*opt);
      } else {
        a.append<CUdeviceptr>(0);
      }
    };

    cu::KernelArgs args;
    args.append(q_i8);
    args.append(q_sc);
    args.append(cur_k);
    args.append(cur_k_sc);
    args.append(cur_v);
    if (is_s2) {
      args.append(*cur_v_sc);
    }
    append_opt(args, p0_k);
    append_opt(args, p0_k_sc);
    append_opt(args, p0_v);
    if (is_s2) {
      append_opt(args, p0_v_sc);
    }
    append_opt(args, p1_k);
    append_opt(args, p1_k_sc);
    append_opt(args, p1_v);
    if (is_s2) {
      append_opt(args, p1_v_sc);
    }
    append_opt(args, p0_mean);
    append_opt(args, p1_mean);
    append_opt(args, cur_mean);
    if (out_mode_ == 0) {
      args.append(outputs[0]);
      args.append<CUdeviceptr>(0);
      args.append<CUdeviceptr>(0);
    } else {
      args.append<CUdeviceptr>(0);
      args.append(outputs[0]);
      args.append(outputs[1]);
    }
    args.append<int32_t>(static_cast<int32_t>(B64));
    args.append<int32_t>(static_cast<int32_t>(H64));
    args.append<int32_t>(static_cast<int32_t>(S_q64));
    args.append<int32_t>(static_cast<int32_t>(S_cur_pad64));
    args.append<int32_t>(static_cast<int32_t>(p0_k ? S_pre0_live64 : 0));
    args.append<int32_t>(static_cast<int32_t>(S_pre0_pad64));
    args.append<int32_t>(static_cast<int32_t>(p1_k ? S_pre1_live64 : 0));
    args.append<int32_t>(static_cast<int32_t>(S_pre1_pad64));
    args.append<float>(scale_);

    if (is_s2) {
      const uint32_t gx = static_cast<uint32_t>((S_q64 + 127) / 128);
      encoder.add_kernel_node_raw(
          fn, dim3(gx, static_cast<uint32_t>(H64), static_cast<uint32_t>(B64)),
          dim3(256, 1, 1), {}, 0, args.args());
    } else {
      const uint32_t gx = static_cast<uint32_t>((S_q64 + 63) / 64);
      encoder.add_kernel_node_raw(
          fn, dim3(gx, static_cast<uint32_t>(H64), static_cast<uint32_t>(B64)),
          dim3(128, 1, 1), {}, 0, args.args());
    }
  }

 private:
  int32_t sage_mode_;
  int32_t out_mode_;
  int64_t s_pre0_;
  int64_t s_pre1_;
  float scale_;
  uint32_t opt_flags_;
};

// ============================================================================
// 27. Qi21VaeConv2d3x3Cuda (BF16 NHWC 3x3 Stride-1 Pad-1 TC Conv + Bias/Res)
// ============================================================================

class Qi21VaeConv2d3x3Cuda final : public Primitive {
 public:
  Qi21VaeConv2d3x3Cuda(Stream stream, bool has_bias, bool has_residual)
      : Primitive(stream), has_bias_(has_bias), has_residual_(has_residual) {}

  DEFINE_NAME(Qi21VaeConv2d3x3Cuda)

  bool is_equivalent(const Primitive& other) const override {
    const auto* rhs = dynamic_cast<const Qi21VaeConv2d3x3Cuda*>(&other);
    return rhs && rhs->has_bias_ == has_bias_ &&
        rhs->has_residual_ == has_residual_;
  }

  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    if (inputs.size() < 2u || inputs[0].ndim() != 4 || inputs[1].ndim() != 4) {
      throw std::invalid_argument("Qi21VaeConv2d3x3Cuda: invalid inputs");
    }
    return {Shape{inputs[0].shape(0), inputs[0].shape(1), inputs[0].shape(2),
                  inputs[1].shape(0)}};
  }

  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error("Qi21VaeConv2d3x3Cuda requires CUDA");
  }

  void eval_gpu(
      const std::vector<array>& inputs,
      std::vector<array>& outputs) override {
    const size_t expected_in =
        2u + (has_bias_ ? 1u : 0u) + (has_residual_ ? 1u : 0u);
    if (inputs.size() != expected_in || outputs.size() != 1u ||
        inputs[0].ndim() != 4 || inputs[1].ndim() != 4 ||
        inputs[0].dtype() != bfloat16 || inputs[1].dtype() != bfloat16) {
      throw std::invalid_argument(
          "Qi21VaeConv2d3x3Cuda: invalid inputs/outputs");
    }
    const int64_t B64 = inputs[0].shape(0);
    const int64_t H64 = inputs[0].shape(1);
    const int64_t W64 = inputs[0].shape(2);
    const int64_t Cin64 = inputs[0].shape(3);
    const int64_t Cout64 = inputs[1].shape(0);
    if (B64 < 1 || H64 < 1 || W64 < 1 || H64 > kMaxTileI32 ||
        W64 > kMaxTileI32 || Cin64 < 16 || (Cin64 % 16) != 0 ||
        Cin64 > kMaxTileI32 || Cout64 < 16 || (Cout64 % 16) != 0 ||
        Cout64 > kMaxTileI32 || inputs[1].shape(1) != 3 ||
        inputs[1].shape(2) != 3 || inputs[1].shape(3) != Cin64) {
      throw std::invalid_argument("Qi21VaeConv2d3x3Cuda: invalid shape");
    }
    const int64_t gx = (Cout64 + 143) / 144;
    const int64_t gy = (W64 + 31) / 32;
    const int64_t n_bh = (H64 + 3) / 4;
    if (gy > 65535 || B64 > 65535 || n_bh > 65535 / B64 ||
        outputs[0].size() != static_cast<size_t>(B64) *
                static_cast<size_t>(H64) * static_cast<size_t>(W64) *
                static_cast<size_t>(Cout64)) {
      throw std::invalid_argument(
          "Qi21VaeConv2d3x3Cuda: grid overflow or output size mismatch");
    }
    size_t chk = 2;
    if (has_bias_) {
      const auto& b = inputs[chk++];
      if (b.dtype() != bfloat16 || b.ndim() < 1 || b.shape(-1) != Cout64 ||
          b.size() != static_cast<size_t>(Cout64)) {
        throw std::invalid_argument("Qi21VaeConv2d3x3Cuda: invalid bias");
      }
    }
    if (has_residual_) {
      const auto& r = inputs[chk++];
      if (r.dtype() != bfloat16 || r.ndim() != 4 || r.shape(0) != B64 ||
          r.shape(1) != H64 || r.shape(2) != W64 || r.shape(3) != Cout64) {
        throw std::invalid_argument("Qi21VaeConv2d3x3Cuda: invalid residual");
      }
    }

    auto& encoder = cu::get_command_encoder(stream());
    static constexpr const char* kEntries[2][2] = {
        {"qi21_vae_conv2d_3x3_bf16<false, false>",
         "qi21_vae_conv2d_3x3_bf16<false, true>"},
        {"qi21_vae_conv2d_3x3_bf16<true, false>",
         "qi21_vae_conv2d_3x3_bf16<true, true>"},
    };
    auto fn = cu::jit_kernel(
        encoder.device(), qwen_image_vae_conv_source(),
        kEntries[has_bias_ ? 1 : 0][has_residual_ ? 1 : 0]);

    size_t in_idx = 0;
    array x = cu::ensure_row_contiguous_aligned<16>(
        inputs[in_idx++], stream(), encoder);
    array w = cu::ensure_row_contiguous_aligned<16>(
        inputs[in_idx++], stream(), encoder);
    std::optional<array> bias;
    std::optional<array> residual;
    if (has_bias_) {
      bias = cu::ensure_row_contiguous_aligned<16>(
          inputs[in_idx++], stream(), encoder);
    }
    if (has_residual_) {
      residual = cu::ensure_row_contiguous_aligned<16>(
          inputs[in_idx++], stream(), encoder);
    }

    auto& out = outputs[0];
    out.set_data(cu::malloc_async(out.nbytes(), encoder));
    encoder.set_input_array(x);
    encoder.set_input_array(w);
    if (bias) encoder.set_input_array(*bias);
    if (residual) encoder.set_input_array(*residual);
    encoder.set_output_array(out);

    cu::KernelArgs args;
    args.append(x);
    args.append(w);
    if (bias) {
      args.append(*bias);
    } else {
      args.append<CUdeviceptr>(0);
    }
    if (residual) {
      args.append(*residual);
    } else {
      args.append<CUdeviceptr>(0);
    }
    args.append(out);
    args.append<int32_t>(static_cast<int32_t>(B64));
    args.append<int32_t>(static_cast<int32_t>(H64));
    args.append<int32_t>(static_cast<int32_t>(W64));
    args.append<int32_t>(static_cast<int32_t>(Cin64));
    args.append<int32_t>(static_cast<int32_t>(Cout64));

    encoder.add_kernel_node_raw(
        fn,
        dim3(static_cast<uint32_t>(gx), static_cast<uint32_t>(gy),
             static_cast<uint32_t>(B64 * n_bh)),
        dim3(192, 1, 1), {}, 0, args.args());
  }

 private:
  bool has_bias_;
  bool has_residual_;
};

// ============================================================================
// 28. Qi21VaeUpsample2xConv2d3x3Cuda (Fused 2x NN Upsample + 3x3 BF16 Conv)
// ============================================================================

class Qi21VaeUpsample2xConv2d3x3Cuda final : public Primitive {
 public:
  Qi21VaeUpsample2xConv2d3x3Cuda(Stream stream, bool has_bias)
      : Primitive(stream), has_bias_(has_bias) {}

  DEFINE_NAME(Qi21VaeUpsample2xConv2d3x3Cuda)

  bool is_equivalent(const Primitive& other) const override {
    const auto* rhs =
        dynamic_cast<const Qi21VaeUpsample2xConv2d3x3Cuda*>(&other);
    return rhs && rhs->has_bias_ == has_bias_;
  }

  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    if (inputs.size() < 2u || inputs[0].ndim() != 4 || inputs[1].ndim() != 4) {
      throw std::invalid_argument(
          "Qi21VaeUpsample2xConv2d3x3Cuda: invalid inputs");
    }
    const int64_t H = inputs[0].shape(1);
    const int64_t W = inputs[0].shape(2);
    if (H < 1 || W < 1) {
      throw std::invalid_argument(
          "Qi21VaeUpsample2xConv2d3x3Cuda: invalid H/W");
    }
    const int64_t out_h = checked_mul_i64(
        H, 2, kMaxTileI32, "Qi21VaeUpsample2xConv2d3x3Cuda");
    const int64_t out_w = checked_mul_i64(
        W, 2, kMaxTileI32, "Qi21VaeUpsample2xConv2d3x3Cuda");
    return {Shape{
        inputs[0].shape(0),
        static_cast<ShapeElem>(out_h),
        static_cast<ShapeElem>(out_w),
        inputs[1].shape(0),
    }};
  }

  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error("Qi21VaeUpsample2xConv2d3x3Cuda requires CUDA");
  }

  void eval_gpu(
      const std::vector<array>& inputs,
      std::vector<array>& outputs) override {
    const size_t expected_in = has_bias_ ? 3u : 2u;
    if (inputs.size() != expected_in || outputs.size() != 1u ||
        inputs[0].ndim() != 4 || inputs[1].ndim() != 4 ||
        inputs[0].dtype() != bfloat16 || inputs[1].dtype() != bfloat16) {
      throw std::invalid_argument(
          "Qi21VaeUpsample2xConv2d3x3Cuda: invalid inputs/outputs");
    }
    const int64_t B64 = inputs[0].shape(0);
    const int64_t H64 = inputs[0].shape(1);
    const int64_t W64 = inputs[0].shape(2);
    const int64_t Cin64 = inputs[0].shape(3);
    const int64_t Cout64 = inputs[1].shape(0);
    if (B64 < 1 || H64 < 1 || W64 < 1 || H64 > kMaxTileI32 / 2 ||
        W64 > kMaxTileI32 / 2 || Cin64 < 16 || (Cin64 % 16) != 0 ||
        Cin64 > kMaxTileI32 || Cout64 < 16 || (Cout64 % 16) != 0 ||
        Cout64 > kMaxTileI32 || inputs[1].shape(1) != 3 ||
        inputs[1].shape(2) != 3 || inputs[1].shape(3) != Cin64) {
      throw std::invalid_argument(
          "Qi21VaeUpsample2xConv2d3x3Cuda: invalid shape");
    }
    const int64_t gx = (Cout64 + 63) / 64;
    const int64_t gy = (W64 + 15) / 16;
    const int64_t n_bh = (H64 + 3) / 4;
    if (gy > 65535 || B64 > 65535 || n_bh > 65535 / B64 ||
        outputs[0].size() != static_cast<size_t>(B64) *
                static_cast<size_t>(H64 * 2) * static_cast<size_t>(W64 * 2) *
                static_cast<size_t>(Cout64)) {
      throw std::invalid_argument(
          "Qi21VaeUpsample2xConv2d3x3Cuda: grid overflow or output size mismatch");
    }
    if (has_bias_) {
      const auto& b = inputs[2];
      if (b.dtype() != bfloat16 || b.ndim() < 1 || b.shape(-1) != Cout64 ||
          b.size() != static_cast<size_t>(Cout64)) {
        throw std::invalid_argument(
            "Qi21VaeUpsample2xConv2d3x3Cuda: invalid bias");
      }
    }

    auto& encoder = cu::get_command_encoder(stream());
    auto fn = cu::jit_kernel(
        encoder.device(),
        qwen_image_vae_conv_source(),
        has_bias_ ? "qi21_vae_upsample2x_conv2d_3x3_bf16<true>"
                  : "qi21_vae_upsample2x_conv2d_3x3_bf16<false>");

    array x = cu::ensure_row_contiguous_aligned<16>(inputs[0], stream(), encoder);
    array w = cu::ensure_row_contiguous_aligned<16>(inputs[1], stream(), encoder);
    std::optional<array> bias;
    if (has_bias_) {
      bias = cu::ensure_row_contiguous_aligned<16>(inputs[2], stream(), encoder);
    }

    auto& out = outputs[0];
    out.set_data(cu::malloc_async(out.nbytes(), encoder));
    encoder.set_input_array(x);
    encoder.set_input_array(w);
    if (bias) encoder.set_input_array(*bias);
    encoder.set_output_array(out);

    cu::KernelArgs args;
    args.append(x);
    args.append(w);
    if (bias) {
      args.append(*bias);
    } else {
      args.append<CUdeviceptr>(0);
    }
    args.append(out);
    args.append<int32_t>(static_cast<int32_t>(B64));
    args.append<int32_t>(static_cast<int32_t>(H64));
    args.append<int32_t>(static_cast<int32_t>(W64));
    args.append<int32_t>(static_cast<int32_t>(Cin64));
    args.append<int32_t>(static_cast<int32_t>(Cout64));

    encoder.add_kernel_node_raw(
        fn,
        dim3(static_cast<uint32_t>(gx), static_cast<uint32_t>(gy),
             static_cast<uint32_t>(B64 * n_bh)),
        dim3(256, 1, 1), {}, 0, args.args());
  }

 private:
  bool has_bias_;
};

// ============================================================================
// 29. Qi21VaeConv2d3x3SmallOutCuda (1 <= C_out <= 16, Optional Clamp [-1, 1])
// ============================================================================

class Qi21VaeConv2d3x3SmallOutCuda final : public Primitive {
 public:
  Qi21VaeConv2d3x3SmallOutCuda(Stream stream, bool has_bias, bool clamp_unit)
      : Primitive(stream), has_bias_(has_bias), clamp_unit_(clamp_unit) {}

  DEFINE_NAME(Qi21VaeConv2d3x3SmallOutCuda)

  bool is_equivalent(const Primitive& other) const override {
    const auto* rhs =
        dynamic_cast<const Qi21VaeConv2d3x3SmallOutCuda*>(&other);
    return rhs && rhs->has_bias_ == has_bias_ &&
        rhs->clamp_unit_ == clamp_unit_;
  }

  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    if (inputs.size() < 2u || inputs[0].ndim() != 4 || inputs[1].ndim() != 4) {
      throw std::invalid_argument(
          "Qi21VaeConv2d3x3SmallOutCuda: invalid inputs");
    }
    return {Shape{inputs[0].shape(0), inputs[0].shape(1), inputs[0].shape(2),
                  inputs[1].shape(0)}};
  }

  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error("Qi21VaeConv2d3x3SmallOutCuda requires CUDA");
  }

  void eval_gpu(
      const std::vector<array>& inputs,
      std::vector<array>& outputs) override {
    const size_t expected_in = has_bias_ ? 3u : 2u;
    if (inputs.size() != expected_in || outputs.size() != 1u ||
        inputs[0].ndim() != 4 || inputs[1].ndim() != 4 ||
        inputs[0].dtype() != bfloat16 || inputs[1].dtype() != bfloat16) {
      throw std::invalid_argument(
          "Qi21VaeConv2d3x3SmallOutCuda: invalid inputs/outputs");
    }
    const int64_t B64 = inputs[0].shape(0);
    const int64_t H64 = inputs[0].shape(1);
    const int64_t W64 = inputs[0].shape(2);
    const int64_t Cin64 = inputs[0].shape(3);
    const int64_t Cout64 = inputs[1].shape(0);
    if (B64 < 1 || B64 > 65535 || H64 < 1 || W64 < 1 || H64 > kMaxTileI32 ||
        W64 > kMaxTileI32 || Cin64 < 8 || (Cin64 % 8) != 0 ||
        Cin64 > kMaxTileI32 || Cout64 < 1 || Cout64 > 16 ||
        inputs[1].shape(1) != 3 || inputs[1].shape(2) != 3 ||
        inputs[1].shape(3) != Cin64) {
      throw std::invalid_argument(
          "Qi21VaeConv2d3x3SmallOutCuda: invalid shape");
    }
    const int64_t gx = (W64 + 31) / 32;
    const int64_t gy = (H64 + 7) / 8;
    if (gy > 65535 ||
        outputs[0].size() != static_cast<size_t>(B64) *
                static_cast<size_t>(H64) * static_cast<size_t>(W64) *
                static_cast<size_t>(Cout64)) {
      throw std::invalid_argument(
          "Qi21VaeConv2d3x3SmallOutCuda: grid overflow or output size mismatch");
    }
    if (has_bias_) {
      const auto& b = inputs[2];
      if (b.dtype() != bfloat16 || b.ndim() < 1 || b.shape(-1) != Cout64 ||
          b.size() != static_cast<size_t>(Cout64)) {
        throw std::invalid_argument(
            "Qi21VaeConv2d3x3SmallOutCuda: invalid bias");
      }
    }

    auto& encoder = cu::get_command_encoder(stream());
    auto fn = cu::jit_kernel(
        encoder.device(),
        qwen_image_vae_conv_source(),
        has_bias_ ? "qi21_vae_conv2d_3x3_small_out_bf16<true>"
                  : "qi21_vae_conv2d_3x3_small_out_bf16<false>");

    array x = cu::ensure_row_contiguous_aligned<16>(inputs[0], stream(), encoder);
    array w = cu::ensure_row_contiguous_aligned<16>(inputs[1], stream(), encoder);
    std::optional<array> bias;
    if (has_bias_) {
      bias = cu::ensure_row_contiguous_aligned<16>(inputs[2], stream(), encoder);
    }

    auto& out = outputs[0];
    out.set_data(cu::malloc_async(out.nbytes(), encoder));
    encoder.set_input_array(x);
    encoder.set_input_array(w);
    if (bias) encoder.set_input_array(*bias);
    encoder.set_output_array(out);

    cu::KernelArgs args;
    args.append(x);
    args.append(w);
    if (bias) {
      args.append(*bias);
    } else {
      args.append<CUdeviceptr>(0);
    }
    args.append(out);
    args.append<int32_t>(static_cast<int32_t>(B64));
    args.append<int32_t>(static_cast<int32_t>(H64));
    args.append<int32_t>(static_cast<int32_t>(W64));
    args.append<int32_t>(static_cast<int32_t>(Cin64));
    args.append<int32_t>(static_cast<int32_t>(Cout64));
    args.append<int32_t>(clamp_unit_ ? 1 : 0);

    encoder.add_kernel_node_raw(
        fn,
        dim3(static_cast<uint32_t>(gx), static_cast<uint32_t>(gy),
             static_cast<uint32_t>(B64)),
        dim3(256, 1, 1), {}, 0, args.args());
  }

 private:
  bool has_bias_;
  bool clamp_unit_;
};

// ============================================================================
// Internal Shared Dispatch Helpers
// ============================================================================

std::optional<array> qwen_image_21_ln_mod_cuda(
    const array& x,
    const array& scale_t,
    const array* scale_0_opt,
    int64_t prefix_len,
    float eps,
    bool precomputed) {
  Stream s = default_stream(Device::cpu);
  if (!try_get_cuda_stream(s)) {
    return std::nullopt;
  }
  if (!std::isfinite(eps) || eps < 0.0f) {
    return std::nullopt;
  }
  const Dtype dt = x.dtype();
  if (!is_supported_float_dtype(dt)) {
    return std::nullopt;
  }
  int32_t B = 0, S = 0, C = 0;
  if (!decompose_bsc(x, B, S, C)) {
    return std::nullopt;
  }
  const bool has_prefix = (scale_0_opt != nullptr);
  int64_t stored_prefix = 0;
  if (has_prefix) {
    if (prefix_len < 0) {
      return std::nullopt;
    }
    stored_prefix = prefix_len;
  }

  const Dtype mod_dt = precomputed ? float32 : dt;
  bool st_batched = false, s0_batched = false;
  if (!validate_mod_tensor(scale_t, x, mod_dt, B, C, st_batched)) {
    return std::nullopt;
  }
  if (has_prefix &&
      !validate_mod_tensor(*scale_0_opt, x, mod_dt, B, C, s0_batched)) {
    return std::nullopt;
  }

  std::vector<array> in_arrs;
  in_arrs.reserve(has_prefix ? 3u : 2u);
  in_arrs.push_back(x);
  in_arrs.push_back(scale_t);
  if (has_prefix) {
    in_arrs.push_back(*scale_0_opt);
  }
  return array(
      x.shape(), dt,
      std::make_shared<Qi21LnModCuda>(
          s, stored_prefix, eps, has_prefix, precomputed, st_batched,
          s0_batched),
      std::move(in_arrs));
}

std::optional<std::tuple<std::optional<array>, array, array>>
qwen_image_21_ln_mod_4096_i8_cuda(
    const array& x,
    const array& scale_t,
    const array* scale_0_opt,
    int64_t prefix_len,
    float eps,
    bool emit_m,
    bool precomputed) {
  Stream s = default_stream(Device::cpu);
  if (!try_get_cuda_stream(s)) {
    return std::nullopt;
  }
  if (!std::isfinite(eps) || eps < 0.0f || x.dtype() != bfloat16) {
    return std::nullopt;
  }
  int32_t B = 0, S = 0, C = 0;
  if (!decompose_bsc(x, B, S, C) || C != 4096) {
    return std::nullopt;
  }
  const int64_t M64 = static_cast<int64_t>(B) * static_cast<int64_t>(S);
  if (M64 < 1 || M64 > kMaxTileI32) {
    return std::nullopt;
  }

  const bool has_prefix = (scale_0_opt != nullptr);
  int64_t stored_prefix = 0;
  if (has_prefix) {
    if (prefix_len < 0) {
      return std::nullopt;
    }
    stored_prefix = prefix_len;
  }

  const Dtype mod_dt = precomputed ? float32 : bfloat16;
  bool st_batched = false, s0_batched = false;
  if (!validate_mod_tensor(scale_t, x, mod_dt, B, 4096, st_batched)) {
    return std::nullopt;
  }
  if (has_prefix &&
      !validate_mod_tensor(*scale_0_opt, x, mod_dt, B, 4096, s0_batched)) {
    return std::nullopt;
  }

  std::vector<array> in_arrs;
  in_arrs.reserve(has_prefix ? 3u : 2u);
  in_arrs.push_back(x);
  in_arrs.push_back(scale_t);
  if (has_prefix) {
    in_arrs.push_back(*scale_0_opt);
  }

  Shape xq_shape{static_cast<ShapeElem>(M64), static_cast<ShapeElem>(4096)};
  Shape sc_shape{static_cast<ShapeElem>(M64), static_cast<ShapeElem>(64)};
  auto prim = std::make_shared<Qi21LnMod4096I8Cuda>(
      s, stored_prefix, eps, has_prefix, precomputed, emit_m, st_batched,
      s0_batched);
  if (emit_m) {
    auto outs = array::make_arrays(
        {x.shape(), std::move(xq_shape), std::move(sc_shape)},
        {bfloat16, int8, float32}, std::move(prim), std::move(in_arrs));
    return std::make_tuple(
        std::optional<array>(std::move(outs[0])),
        std::move(outs[1]),
        std::move(outs[2]));
  }
  auto outs = array::make_arrays(
      {std::move(xq_shape), std::move(sc_shape)}, {int8, float32},
      std::move(prim), std::move(in_arrs));
  return std::make_tuple(
      std::optional<array>(std::nullopt),
      std::move(outs[0]),
      std::move(outs[1]));
}

std::optional<std::pair<std::optional<array>, std::optional<array>>>
qwen_image_21_tanh_gated_add_ln_mod_cuda(
    const array& x,
    const array& delta,
    const array& gate_t,
    const array* gate_0_opt,
    const array* scale_t_opt,
    const array* scale_0_opt,
    int64_t prefix_len,
    float eps,
    bool emit_h,
    bool precomputed) {
  Stream s = default_stream(Device::cpu);
  if (!try_get_cuda_stream(s)) {
    return std::nullopt;
  }
  const Dtype dt = x.dtype();
  if (!is_supported_float_dtype(dt) || delta.dtype() != dt ||
      delta.shape() != x.shape()) {
    return std::nullopt;
  }
  int32_t B = 0, S = 0, C = 0;
  if (!decompose_bsc(x, B, S, C)) {
    return std::nullopt;
  }

  const bool emit_norm = (scale_t_opt != nullptr);
  if (!emit_h && !emit_norm) {
    return std::nullopt;
  }
  if (emit_norm && (!std::isfinite(eps) || eps < 0.0f)) {
    return std::nullopt;
  }

  const bool has_gate_0 = (gate_0_opt != nullptr);
  const bool has_scale_0 = (scale_0_opt != nullptr);
  bool has_prefix = false;
  if (emit_norm) {
    if (has_gate_0 != has_scale_0) {
      return std::nullopt;
    }
    has_prefix = has_gate_0;
  } else {
    if (has_scale_0) {
      return std::nullopt;
    }
    has_prefix = has_gate_0;
  }

  int64_t stored_prefix = 0;
  if (has_prefix) {
    if (prefix_len < 0) {
      return std::nullopt;
    }
    stored_prefix = prefix_len;
  }

  const Dtype mod_dt = precomputed ? float32 : dt;
  bool gt_batched = false, g0_batched = false;
  bool st_batched = false, s0_batched = false;
  if (!validate_mod_tensor(gate_t, x, mod_dt, B, C, gt_batched)) {
    return std::nullopt;
  }
  if (has_prefix &&
      !validate_mod_tensor(*gate_0_opt, x, mod_dt, B, C, g0_batched)) {
    return std::nullopt;
  }
  if (emit_norm) {
    if (!validate_mod_tensor(*scale_t_opt, x, mod_dt, B, C, st_batched)) {
      return std::nullopt;
    }
    if (has_prefix &&
        !validate_mod_tensor(*scale_0_opt, x, mod_dt, B, C, s0_batched)) {
      return std::nullopt;
    }
  }

  const uint32_t batch_flags = (gt_batched ? 1u : 0u) |
      (g0_batched ? 2u : 0u) | (st_batched ? 4u : 0u) | (s0_batched ? 8u : 0u);

  std::vector<array> in_arrs;
  in_arrs.reserve(6u);
  in_arrs.push_back(x);
  in_arrs.push_back(delta);
  in_arrs.push_back(gate_t);
  if (has_prefix) {
    in_arrs.push_back(*gate_0_opt);
  }
  if (emit_norm) {
    in_arrs.push_back(*scale_t_opt);
    if (has_prefix) {
      in_arrs.push_back(*scale_0_opt);
    }
  }

  auto prim = std::make_shared<Qi21TanhGatedAddLnModCuda>(
      s, stored_prefix, emit_norm ? eps : 0.0f, has_prefix, precomputed,
      emit_h, emit_norm, batch_flags);
  if (emit_h && emit_norm) {
    auto outs = array::make_arrays(
        {x.shape(), x.shape()}, {dt, dt}, std::move(prim), std::move(in_arrs));
    return std::make_pair(
        std::optional<array>(std::move(outs[0])),
        std::optional<array>(std::move(outs[1])));
  }
  auto outs = array::make_arrays(
      {x.shape()}, {dt}, std::move(prim), std::move(in_arrs));
  if (emit_h) {
    return std::make_pair(
        std::optional<array>(std::move(outs[0])),
        std::optional<array>(std::nullopt));
  }
  return std::make_pair(
      std::optional<array>(std::nullopt),
      std::optional<array>(std::move(outs[0])));
}

std::optional<
    std::tuple<std::optional<array>, std::optional<array>, array, array>>
qwen_image_21_tanh_gated_add_ln_mod_4096_i8_cuda(
    const array& x,
    const array& delta,
    const array& gate_t,
    const array* gate_0_opt,
    const array& scale_t,
    const array* scale_0_opt,
    int64_t prefix_len,
    float eps,
    bool emit_h,
    bool emit_m,
    bool precomputed) {
  Stream s = default_stream(Device::cpu);
  if (!try_get_cuda_stream(s)) {
    return std::nullopt;
  }
  if (!std::isfinite(eps) || eps < 0.0f) {
    return std::nullopt;
  }
  if (x.dtype() != bfloat16 || delta.dtype() != bfloat16 ||
      delta.shape() != x.shape()) {
    return std::nullopt;
  }
  int32_t B = 0, S = 0, C = 0;
  if (!decompose_bsc(x, B, S, C) || C != 4096) {
    return std::nullopt;
  }
  const int64_t M64 = static_cast<int64_t>(B) * static_cast<int64_t>(S);
  if (M64 < 1 || M64 > kMaxTileI32) {
    return std::nullopt;
  }

  const bool has_gate_0 = (gate_0_opt != nullptr);
  const bool has_scale_0 = (scale_0_opt != nullptr);
  if (has_gate_0 != has_scale_0) {
    return std::nullopt;
  }
  const bool has_prefix = has_gate_0;
  int64_t stored_prefix = 0;
  if (has_prefix) {
    if (prefix_len < 0) {
      return std::nullopt;
    }
    stored_prefix = prefix_len;
  }

  const Dtype mod_dt = precomputed ? float32 : bfloat16;
  bool gt_batched = false, g0_batched = false;
  bool st_batched = false, s0_batched = false;
  if (!validate_mod_tensor(gate_t, x, mod_dt, B, 4096, gt_batched) ||
      !validate_mod_tensor(scale_t, x, mod_dt, B, 4096, st_batched)) {
    return std::nullopt;
  }
  if (has_prefix) {
    if (!validate_mod_tensor(*gate_0_opt, x, mod_dt, B, 4096, g0_batched) ||
        !validate_mod_tensor(*scale_0_opt, x, mod_dt, B, 4096, s0_batched)) {
      return std::nullopt;
    }
  }
  const uint32_t batch_flags = (gt_batched ? 1u : 0u) |
      (g0_batched ? 2u : 0u) | (st_batched ? 4u : 0u) | (s0_batched ? 8u : 0u);

  std::vector<array> in_arrs;
  in_arrs.reserve(6u);
  in_arrs.push_back(x);
  in_arrs.push_back(delta);
  in_arrs.push_back(gate_t);
  if (has_prefix) in_arrs.push_back(*gate_0_opt);
  in_arrs.push_back(scale_t);
  if (has_prefix) in_arrs.push_back(*scale_0_opt);

  std::vector<Shape> shapes;
  std::vector<Dtype> dtypes;
  shapes.reserve(4u);
  dtypes.reserve(4u);
  if (emit_h) {
    shapes.push_back(x.shape());
    dtypes.push_back(bfloat16);
  }
  if (emit_m) {
    shapes.push_back(x.shape());
    dtypes.push_back(bfloat16);
  }
  shapes.push_back(
      Shape{static_cast<ShapeElem>(M64), static_cast<ShapeElem>(4096)});
  dtypes.push_back(int8);
  shapes.push_back(
      Shape{static_cast<ShapeElem>(M64), static_cast<ShapeElem>(64)});
  dtypes.push_back(float32);

  auto prim = std::make_shared<Qi21TanhGatedAddLnMod4096I8Cuda>(
      s, stored_prefix, eps, has_prefix, precomputed, emit_h, emit_m,
      batch_flags);
  auto outs = array::make_arrays(
      std::move(shapes), std::move(dtypes), std::move(prim),
      std::move(in_arrs));

  size_t idx = 0;
  std::optional<array> h_res =
      emit_h ? std::optional<array>(std::move(outs[idx++])) : std::nullopt;
  std::optional<array> m_res =
      emit_m ? std::optional<array>(std::move(outs[idx++])) : std::nullopt;
  array xq_res = std::move(outs[idx++]);
  array sc_res = std::move(outs[idx++]);
  return std::make_tuple(
      std::move(h_res), std::move(m_res), std::move(xq_res), std::move(sc_res));
}

void cleanup_out(mlx_array** p) {
  if (p && *p) {
    delete reinterpret_cast<array*>(*p);
    *p = nullptr;
  }
}

bool ptrs_distinct(std::initializer_list<mlx_array**> ptrs) {
  for (auto it = ptrs.begin(); it != ptrs.end(); ++it) {
    if (!*it) continue;
    for (auto jt = it + 1; jt != ptrs.end(); ++jt) {
      if (*jt && *it == *jt) {
        return false;
      }
    }
  }
  return true;
}

std::optional<std::tuple<std::optional<array>, array, array>>
qwen_image_21_ln_mod_4096_mxfp8_cuda(
    const array& x,
    const array& scale_t,
    const array* scale_0_opt,
    int64_t prefix_len,
    float eps,
    bool emit_m,
    bool precomputed) {
  Stream s = default_stream(Device::cpu);
  if (!try_get_cuda_stream(s, /*require_sm80=*/true)) {
    return std::nullopt;
  }
  if (!std::isfinite(eps) || eps < 0.0f || x.dtype() != bfloat16) {
    return std::nullopt;
  }
  int32_t B = 0, S = 0, C = 0;
  if (!decompose_bsc(x, B, S, C) || C != 4096) {
    return std::nullopt;
  }
  const int64_t M64 = static_cast<int64_t>(B) * static_cast<int64_t>(S);
  if (M64 < 1 || M64 > kMaxTileI32) {
    return std::nullopt;
  }

  const bool has_prefix = (scale_0_opt != nullptr);
  int64_t stored_prefix = 0;
  if (has_prefix) {
    if (prefix_len < 0) {
      return std::nullopt;
    }
    stored_prefix = prefix_len;
  }

  const Dtype mod_dt = precomputed ? float32 : bfloat16;
  bool st_batched = false, s0_batched = false;
  if (!validate_mod_tensor(scale_t, x, mod_dt, B, 4096, st_batched)) {
    return std::nullopt;
  }
  if (has_prefix &&
      !validate_mod_tensor(*scale_0_opt, x, mod_dt, B, 4096, s0_batched)) {
    return std::nullopt;
  }

  std::vector<array> in_arrs;
  in_arrs.reserve(has_prefix ? 3u : 2u);
  in_arrs.push_back(x);
  in_arrs.push_back(scale_t);
  if (has_prefix) {
    in_arrs.push_back(*scale_0_opt);
  }

  Shape xq_shape{static_cast<ShapeElem>(M64), static_cast<ShapeElem>(1024)};
  Shape xs_shape{
      static_cast<ShapeElem>(pad_up(M64, 128)), static_cast<ShapeElem>(128)};
  auto prim = std::make_shared<Qi21LnMod4096Mxfp8Cuda>(
      s, stored_prefix, eps, has_prefix, precomputed, emit_m, st_batched,
      s0_batched);
  if (emit_m) {
    auto outs = array::make_arrays(
        {x.shape(), std::move(xq_shape), std::move(xs_shape)},
        {bfloat16, uint32, uint8}, std::move(prim), std::move(in_arrs));
    return std::make_tuple(
        std::optional<array>(std::move(outs[0])),
        std::move(outs[1]),
        std::move(outs[2]));
  }
  auto outs = array::make_arrays(
      {std::move(xq_shape), std::move(xs_shape)}, {uint32, uint8},
      std::move(prim), std::move(in_arrs));
  return std::make_tuple(
      std::optional<array>(std::nullopt),
      std::move(outs[0]),
      std::move(outs[1]));
}

std::optional<
    std::tuple<std::optional<array>, std::optional<array>, array, array>>
qwen_image_21_tanh_gated_add_ln_mod_4096_mxfp8_cuda(
    const array& x,
    const array& delta,
    const array& gate_t,
    const array* gate_0_opt,
    const array& scale_t,
    const array* scale_0_opt,
    int64_t prefix_len,
    float eps,
    bool emit_h,
    bool emit_m,
    bool precomputed) {
  Stream s = default_stream(Device::cpu);
  if (!try_get_cuda_stream(s, /*require_sm80=*/true)) {
    return std::nullopt;
  }
  if (!std::isfinite(eps) || eps < 0.0f) {
    return std::nullopt;
  }
  if (x.dtype() != bfloat16 || delta.dtype() != bfloat16 ||
      delta.shape() != x.shape()) {
    return std::nullopt;
  }
  int32_t B = 0, S = 0, C = 0;
  if (!decompose_bsc(x, B, S, C) || C != 4096) {
    return std::nullopt;
  }
  const int64_t M64 = static_cast<int64_t>(B) * static_cast<int64_t>(S);
  if (M64 < 1 || M64 > kMaxTileI32) {
    return std::nullopt;
  }

  const bool has_gate_0 = (gate_0_opt != nullptr);
  const bool has_scale_0 = (scale_0_opt != nullptr);
  if (has_gate_0 != has_scale_0) {
    return std::nullopt;
  }
  const bool has_prefix = has_gate_0;
  int64_t stored_prefix = 0;
  if (has_prefix) {
    if (prefix_len < 0) {
      return std::nullopt;
    }
    stored_prefix = prefix_len;
  }

  const Dtype mod_dt = precomputed ? float32 : bfloat16;
  bool gt_batched = false, g0_batched = false;
  bool st_batched = false, s0_batched = false;
  if (!validate_mod_tensor(gate_t, x, mod_dt, B, 4096, gt_batched) ||
      !validate_mod_tensor(scale_t, x, mod_dt, B, 4096, st_batched)) {
    return std::nullopt;
  }
  if (has_prefix) {
    if (!validate_mod_tensor(*gate_0_opt, x, mod_dt, B, 4096, g0_batched) ||
        !validate_mod_tensor(*scale_0_opt, x, mod_dt, B, 4096, s0_batched)) {
      return std::nullopt;
    }
  }
  const uint32_t batch_flags = (gt_batched ? 1u : 0u) |
      (g0_batched ? 2u : 0u) | (st_batched ? 4u : 0u) | (s0_batched ? 8u : 0u);

  std::vector<array> in_arrs;
  in_arrs.reserve(6u);
  in_arrs.push_back(x);
  in_arrs.push_back(delta);
  in_arrs.push_back(gate_t);
  if (has_prefix) in_arrs.push_back(*gate_0_opt);
  in_arrs.push_back(scale_t);
  if (has_prefix) in_arrs.push_back(*scale_0_opt);

  std::vector<Shape> shapes;
  std::vector<Dtype> dtypes;
  shapes.reserve(4u);
  dtypes.reserve(4u);
  if (emit_h) {
    shapes.push_back(x.shape());
    dtypes.push_back(bfloat16);
  }
  if (emit_m) {
    shapes.push_back(x.shape());
    dtypes.push_back(bfloat16);
  }
  shapes.push_back(
      Shape{static_cast<ShapeElem>(M64), static_cast<ShapeElem>(1024)});
  dtypes.push_back(uint32);
  shapes.push_back(Shape{
      static_cast<ShapeElem>(pad_up(M64, 128)), static_cast<ShapeElem>(128)});
  dtypes.push_back(uint8);

  auto prim = std::make_shared<Qi21TanhGatedAddLnMod4096Mxfp8Cuda>(
      s, stored_prefix, eps, has_prefix, precomputed, emit_h, emit_m,
      batch_flags);
  auto outs = array::make_arrays(
      std::move(shapes), std::move(dtypes), std::move(prim),
      std::move(in_arrs));

  size_t idx = 0;
  std::optional<array> h_res =
      emit_h ? std::optional<array>(std::move(outs[idx++])) : std::nullopt;
  std::optional<array> m_res =
      emit_m ? std::optional<array>(std::move(outs[idx++])) : std::nullopt;
  array xq_res = std::move(outs[idx++]);
  array xs_res = std::move(outs[idx++]);
  return std::make_tuple(
      std::move(h_res), std::move(m_res), std::move(xq_res), std::move(xs_res));
}

}  // namespace
}  // namespace mlx::core::qwen_image_cuda_ops

// ============================================================================
// Shared C FFI Implementations (15 functions, CUDA build)
// ============================================================================

extern "C" {

mlx_array* mlx_qwen_image_21_ln_mod(
    const mlx_array* x,
    const mlx_array* scale_t,
    const mlx_array* scale_0,
    int64_t prefix_len,
    float eps) {
  try {
    using namespace mlx::core;
    using namespace mlx::core::qwen_image_cuda_ops;
    if (!x || !scale_t) {
      return nullptr;
    }
    auto out = qwen_image_21_ln_mod_cuda(
        *reinterpret_cast<const array*>(x),
        *reinterpret_cast<const array*>(scale_t),
        scale_0 ? reinterpret_cast<const array*>(scale_0) : nullptr,
        prefix_len, eps, /*precomputed=*/false);
    if (!out.has_value()) {
      return nullptr;
    }
    return reinterpret_cast<mlx_array*>(new array(std::move(*out)));
  } catch (const std::exception& e) {
    std::cerr << "[qwen_image_cuda] mlx_qwen_image_21_ln_mod error: "
              << e.what() << std::endl;
    return nullptr;
  } catch (...) {
    std::cerr << "[qwen_image_cuda] mlx_qwen_image_21_ln_mod unknown error"
              << std::endl;
    return nullptr;
  }
}

mlx_array* mlx_qwen_image_21_ln_mod_precomputed(
    const mlx_array* x,
    const mlx_array* scale_t_plus_one,
    const mlx_array* scale_0_plus_one,
    int64_t prefix_len,
    float eps) {
  try {
    using namespace mlx::core;
    using namespace mlx::core::qwen_image_cuda_ops;
    if (!x || !scale_t_plus_one) {
      return nullptr;
    }
    auto out = qwen_image_21_ln_mod_cuda(
        *reinterpret_cast<const array*>(x),
        *reinterpret_cast<const array*>(scale_t_plus_one),
        scale_0_plus_one ? reinterpret_cast<const array*>(scale_0_plus_one)
                         : nullptr,
        prefix_len, eps, /*precomputed=*/true);
    if (!out.has_value()) {
      return nullptr;
    }
    return reinterpret_cast<mlx_array*>(new array(std::move(*out)));
  } catch (const std::exception& e) {
    std::cerr << "[qwen_image_cuda] mlx_qwen_image_21_ln_mod_precomputed error: "
              << e.what() << std::endl;
    return nullptr;
  } catch (...) {
    std::cerr
        << "[qwen_image_cuda] mlx_qwen_image_21_ln_mod_precomputed unknown error"
        << std::endl;
    return nullptr;
  }
}

bool mlx_qwen_image_21_ln_mod_4096_i8(
    const mlx_array* x,
    const mlx_array* scale_t,
    const mlx_array* scale_0,
    int64_t prefix_len,
    float eps,
    mlx_array** out_m,
    mlx_array** out_xq,
    mlx_array** out_x_sa) {
  if (out_m) *out_m = nullptr;
  if (out_xq) *out_xq = nullptr;
  if (out_x_sa) *out_x_sa = nullptr;
  try {
    using namespace mlx::core;
    using namespace mlx::core::qwen_image_cuda_ops;
    if (!x || !scale_t || !out_xq || !out_x_sa) {
      return false;
    }
    if (out_xq == out_x_sa ||
        (out_m && (out_m == out_xq || out_m == out_x_sa))) {
      return false;
    }
    auto outs = qwen_image_21_ln_mod_4096_i8_cuda(
        *reinterpret_cast<const array*>(x),
        *reinterpret_cast<const array*>(scale_t),
        scale_0 ? reinterpret_cast<const array*>(scale_0) : nullptr,
        prefix_len, eps, /*emit_m=*/out_m != nullptr, /*precomputed=*/false);
    if (!outs.has_value()) {
      return false;
    }
    if (std::get<0>(*outs).has_value()) {
      *out_m =
          reinterpret_cast<mlx_array*>(new array(std::move(*std::get<0>(*outs))));
    }
    *out_xq =
        reinterpret_cast<mlx_array*>(new array(std::move(std::get<1>(*outs))));
    *out_x_sa =
        reinterpret_cast<mlx_array*>(new array(std::move(std::get<2>(*outs))));
    return true;
  } catch (const std::exception& e) {
    mlx::core::qwen_image_cuda_ops::cleanup_out(out_m);
    mlx::core::qwen_image_cuda_ops::cleanup_out(out_xq);
    mlx::core::qwen_image_cuda_ops::cleanup_out(out_x_sa);
    std::cerr << "[qwen_image_cuda] mlx_qwen_image_21_ln_mod_4096_i8 error: "
              << e.what() << std::endl;
    return false;
  } catch (...) {
    mlx::core::qwen_image_cuda_ops::cleanup_out(out_m);
    mlx::core::qwen_image_cuda_ops::cleanup_out(out_xq);
    mlx::core::qwen_image_cuda_ops::cleanup_out(out_x_sa);
    std::cerr
        << "[qwen_image_cuda] mlx_qwen_image_21_ln_mod_4096_i8 unknown error"
        << std::endl;
    return false;
  }
}

bool mlx_qwen_image_21_ln_mod_4096_i8_precomputed(
    const mlx_array* x,
    const mlx_array* scale_t_plus_one,
    const mlx_array* scale_0_plus_one,
    int64_t prefix_len,
    float eps,
    mlx_array** out_m,
    mlx_array** out_xq,
    mlx_array** out_x_sa) {
  if (out_m) *out_m = nullptr;
  if (out_xq) *out_xq = nullptr;
  if (out_x_sa) *out_x_sa = nullptr;
  try {
    using namespace mlx::core;
    using namespace mlx::core::qwen_image_cuda_ops;
    if (!x || !scale_t_plus_one || !out_xq || !out_x_sa) {
      return false;
    }
    if (out_xq == out_x_sa ||
        (out_m && (out_m == out_xq || out_m == out_x_sa))) {
      return false;
    }
    auto outs = qwen_image_21_ln_mod_4096_i8_cuda(
        *reinterpret_cast<const array*>(x),
        *reinterpret_cast<const array*>(scale_t_plus_one),
        scale_0_plus_one ? reinterpret_cast<const array*>(scale_0_plus_one)
                         : nullptr,
        prefix_len, eps, /*emit_m=*/out_m != nullptr, /*precomputed=*/true);
    if (!outs.has_value()) {
      return false;
    }
    if (std::get<0>(*outs).has_value()) {
      *out_m =
          reinterpret_cast<mlx_array*>(new array(std::move(*std::get<0>(*outs))));
    }
    *out_xq =
        reinterpret_cast<mlx_array*>(new array(std::move(std::get<1>(*outs))));
    *out_x_sa =
        reinterpret_cast<mlx_array*>(new array(std::move(std::get<2>(*outs))));
    return true;
  } catch (const std::exception& e) {
    mlx::core::qwen_image_cuda_ops::cleanup_out(out_m);
    mlx::core::qwen_image_cuda_ops::cleanup_out(out_xq);
    mlx::core::qwen_image_cuda_ops::cleanup_out(out_x_sa);
    std::cerr
        << "[qwen_image_cuda] mlx_qwen_image_21_ln_mod_4096_i8_precomputed error: "
        << e.what() << std::endl;
    return false;
  } catch (...) {
    mlx::core::qwen_image_cuda_ops::cleanup_out(out_m);
    mlx::core::qwen_image_cuda_ops::cleanup_out(out_xq);
    mlx::core::qwen_image_cuda_ops::cleanup_out(out_x_sa);
    std::cerr
        << "[qwen_image_cuda] mlx_qwen_image_21_ln_mod_4096_i8_precomputed unknown error"
        << std::endl;
    return false;
  }
}

bool mlx_qwen_image_21_tanh_gated_add_ln_mod(
    const mlx_array* x,
    const mlx_array* delta,
    const mlx_array* gate_t,
    const mlx_array* gate_0,
    const mlx_array* scale_t,
    const mlx_array* scale_0,
    int64_t prefix_len,
    float eps,
    mlx_array** out_h,
    mlx_array** out_norm) {
  if (out_h) *out_h = nullptr;
  if (out_norm) *out_norm = nullptr;
  try {
    using namespace mlx::core;
    using namespace mlx::core::qwen_image_cuda_ops;
    if (!x || !delta || !gate_t) {
      return false;
    }
    const bool emit_h = (out_h != nullptr);
    const bool want_norm = (scale_t != nullptr);
    if (want_norm && !out_norm) {
      return false;
    }
    if (!emit_h && !want_norm) {
      return false;
    }
    if (emit_h && want_norm && out_h == out_norm) {
      return false;
    }
    auto outs = qwen_image_21_tanh_gated_add_ln_mod_cuda(
        *reinterpret_cast<const array*>(x),
        *reinterpret_cast<const array*>(delta),
        *reinterpret_cast<const array*>(gate_t),
        gate_0 ? reinterpret_cast<const array*>(gate_0) : nullptr,
        scale_t ? reinterpret_cast<const array*>(scale_t) : nullptr,
        scale_0 ? reinterpret_cast<const array*>(scale_0) : nullptr,
        prefix_len, eps, emit_h, /*precomputed=*/false);
    if (!outs.has_value()) {
      return false;
    }
    if (outs->first.has_value()) {
      *out_h =
          reinterpret_cast<mlx_array*>(new array(std::move(*outs->first)));
    }
    if (outs->second.has_value()) {
      *out_norm =
          reinterpret_cast<mlx_array*>(new array(std::move(*outs->second)));
    }
    return true;
  } catch (const std::exception& e) {
    mlx::core::qwen_image_cuda_ops::cleanup_out(out_h);
    mlx::core::qwen_image_cuda_ops::cleanup_out(out_norm);
    std::cerr
        << "[qwen_image_cuda] mlx_qwen_image_21_tanh_gated_add_ln_mod error: "
        << e.what() << std::endl;
    return false;
  } catch (...) {
    mlx::core::qwen_image_cuda_ops::cleanup_out(out_h);
    mlx::core::qwen_image_cuda_ops::cleanup_out(out_norm);
    std::cerr
        << "[qwen_image_cuda] mlx_qwen_image_21_tanh_gated_add_ln_mod unknown error"
        << std::endl;
    return false;
  }
}

bool mlx_qwen_image_21_tanh_gated_add_ln_mod_precomputed(
    const mlx_array* x,
    const mlx_array* delta,
    const mlx_array* tanh_gate_t,
    const mlx_array* tanh_gate_0,
    const mlx_array* scale_t_plus_one,
    const mlx_array* scale_0_plus_one,
    int64_t prefix_len,
    float eps,
    mlx_array** out_h,
    mlx_array** out_norm) {
  if (out_h) *out_h = nullptr;
  if (out_norm) *out_norm = nullptr;
  try {
    using namespace mlx::core;
    using namespace mlx::core::qwen_image_cuda_ops;
    if (!x || !delta || !tanh_gate_t) {
      return false;
    }
    const bool emit_h = (out_h != nullptr);
    const bool want_norm = (scale_t_plus_one != nullptr);
    if (want_norm && !out_norm) {
      return false;
    }
    if (!emit_h && !want_norm) {
      return false;
    }
    if (emit_h && want_norm && out_h == out_norm) {
      return false;
    }
    auto outs = qwen_image_21_tanh_gated_add_ln_mod_cuda(
        *reinterpret_cast<const array*>(x),
        *reinterpret_cast<const array*>(delta),
        *reinterpret_cast<const array*>(tanh_gate_t),
        tanh_gate_0 ? reinterpret_cast<const array*>(tanh_gate_0) : nullptr,
        scale_t_plus_one ? reinterpret_cast<const array*>(scale_t_plus_one)
                         : nullptr,
        scale_0_plus_one ? reinterpret_cast<const array*>(scale_0_plus_one)
                         : nullptr,
        prefix_len, eps, emit_h, /*precomputed=*/true);
    if (!outs.has_value()) {
      return false;
    }
    if (outs->first.has_value()) {
      *out_h =
          reinterpret_cast<mlx_array*>(new array(std::move(*outs->first)));
    }
    if (outs->second.has_value()) {
      *out_norm =
          reinterpret_cast<mlx_array*>(new array(std::move(*outs->second)));
    }
    return true;
  } catch (const std::exception& e) {
    mlx::core::qwen_image_cuda_ops::cleanup_out(out_h);
    mlx::core::qwen_image_cuda_ops::cleanup_out(out_norm);
    std::cerr
        << "[qwen_image_cuda] mlx_qwen_image_21_tanh_gated_add_ln_mod_precomputed error: "
        << e.what() << std::endl;
    return false;
  } catch (...) {
    mlx::core::qwen_image_cuda_ops::cleanup_out(out_h);
    mlx::core::qwen_image_cuda_ops::cleanup_out(out_norm);
    std::cerr
        << "[qwen_image_cuda] mlx_qwen_image_21_tanh_gated_add_ln_mod_precomputed unknown error"
        << std::endl;
    return false;
  }
}

bool mlx_qwen_image_21_tanh_gated_add_ln_mod_4096_i8(
    const mlx_array* x,
    const mlx_array* delta,
    const mlx_array* gate_t,
    const mlx_array* gate_0,
    const mlx_array* scale_t,
    const mlx_array* scale_0,
    int64_t prefix_len,
    float eps,
    mlx_array** out_h,
    mlx_array** out_m,
    mlx_array** out_xq,
    mlx_array** out_x_sa) {
  if (out_h) *out_h = nullptr;
  if (out_m) *out_m = nullptr;
  if (out_xq) *out_xq = nullptr;
  if (out_x_sa) *out_x_sa = nullptr;
  try {
    using namespace mlx::core;
    using namespace mlx::core::qwen_image_cuda_ops;
    if (!x || !delta || !gate_t || !scale_t || !out_xq || !out_x_sa) {
      return false;
    }
    if (out_xq == out_x_sa ||
        (out_h && (out_h == out_xq || out_h == out_x_sa || out_h == out_m)) ||
        (out_m && (out_m == out_xq || out_m == out_x_sa))) {
      return false;
    }
    auto outs = qwen_image_21_tanh_gated_add_ln_mod_4096_i8_cuda(
        *reinterpret_cast<const array*>(x),
        *reinterpret_cast<const array*>(delta),
        *reinterpret_cast<const array*>(gate_t),
        gate_0 ? reinterpret_cast<const array*>(gate_0) : nullptr,
        *reinterpret_cast<const array*>(scale_t),
        scale_0 ? reinterpret_cast<const array*>(scale_0) : nullptr,
        prefix_len, eps, /*emit_h=*/out_h != nullptr,
        /*emit_m=*/out_m != nullptr, /*precomputed=*/false);
    if (!outs.has_value()) {
      return false;
    }
    if (std::get<0>(*outs).has_value()) {
      *out_h =
          reinterpret_cast<mlx_array*>(new array(std::move(*std::get<0>(*outs))));
    }
    if (std::get<1>(*outs).has_value()) {
      *out_m =
          reinterpret_cast<mlx_array*>(new array(std::move(*std::get<1>(*outs))));
    }
    *out_xq =
        reinterpret_cast<mlx_array*>(new array(std::move(std::get<2>(*outs))));
    *out_x_sa =
        reinterpret_cast<mlx_array*>(new array(std::move(std::get<3>(*outs))));
    return true;
  } catch (const std::exception& e) {
    mlx::core::qwen_image_cuda_ops::cleanup_out(out_h);
    mlx::core::qwen_image_cuda_ops::cleanup_out(out_m);
    mlx::core::qwen_image_cuda_ops::cleanup_out(out_xq);
    mlx::core::qwen_image_cuda_ops::cleanup_out(out_x_sa);
    std::cerr
        << "[qwen_image_cuda] mlx_qwen_image_21_tanh_gated_add_ln_mod_4096_i8 error: "
        << e.what() << std::endl;
    return false;
  } catch (...) {
    mlx::core::qwen_image_cuda_ops::cleanup_out(out_h);
    mlx::core::qwen_image_cuda_ops::cleanup_out(out_m);
    mlx::core::qwen_image_cuda_ops::cleanup_out(out_xq);
    mlx::core::qwen_image_cuda_ops::cleanup_out(out_x_sa);
    std::cerr
        << "[qwen_image_cuda] mlx_qwen_image_21_tanh_gated_add_ln_mod_4096_i8 unknown error"
        << std::endl;
    return false;
  }
}

bool mlx_qwen_image_21_tanh_gated_add_ln_mod_4096_i8_precomputed(
    const mlx_array* x,
    const mlx_array* delta,
    const mlx_array* tanh_gate_t,
    const mlx_array* tanh_gate_0,
    const mlx_array* scale_t_plus_one,
    const mlx_array* scale_0_plus_one,
    int64_t prefix_len,
    float eps,
    mlx_array** out_h,
    mlx_array** out_m,
    mlx_array** out_xq,
    mlx_array** out_x_sa) {
  if (out_h) *out_h = nullptr;
  if (out_m) *out_m = nullptr;
  if (out_xq) *out_xq = nullptr;
  if (out_x_sa) *out_x_sa = nullptr;
  try {
    using namespace mlx::core;
    using namespace mlx::core::qwen_image_cuda_ops;
    if (!x || !delta || !tanh_gate_t || !scale_t_plus_one || !out_xq ||
        !out_x_sa) {
      return false;
    }
    if (out_xq == out_x_sa ||
        (out_h && (out_h == out_xq || out_h == out_x_sa || out_h == out_m)) ||
        (out_m && (out_m == out_xq || out_m == out_x_sa))) {
      return false;
    }
    auto outs = qwen_image_21_tanh_gated_add_ln_mod_4096_i8_cuda(
        *reinterpret_cast<const array*>(x),
        *reinterpret_cast<const array*>(delta),
        *reinterpret_cast<const array*>(tanh_gate_t),
        tanh_gate_0 ? reinterpret_cast<const array*>(tanh_gate_0) : nullptr,
        *reinterpret_cast<const array*>(scale_t_plus_one),
        scale_0_plus_one ? reinterpret_cast<const array*>(scale_0_plus_one)
                         : nullptr,
        prefix_len, eps, /*emit_h=*/out_h != nullptr,
        /*emit_m=*/out_m != nullptr, /*precomputed=*/true);
    if (!outs.has_value()) {
      return false;
    }
    if (std::get<0>(*outs).has_value()) {
      *out_h =
          reinterpret_cast<mlx_array*>(new array(std::move(*std::get<0>(*outs))));
    }
    if (std::get<1>(*outs).has_value()) {
      *out_m =
          reinterpret_cast<mlx_array*>(new array(std::move(*std::get<1>(*outs))));
    }
    *out_xq =
        reinterpret_cast<mlx_array*>(new array(std::move(std::get<2>(*outs))));
    *out_x_sa =
        reinterpret_cast<mlx_array*>(new array(std::move(std::get<3>(*outs))));
    return true;
  } catch (const std::exception& e) {
    mlx::core::qwen_image_cuda_ops::cleanup_out(out_h);
    mlx::core::qwen_image_cuda_ops::cleanup_out(out_m);
    mlx::core::qwen_image_cuda_ops::cleanup_out(out_xq);
    mlx::core::qwen_image_cuda_ops::cleanup_out(out_x_sa);
    std::cerr
        << "[qwen_image_cuda] mlx_qwen_image_21_tanh_gated_add_ln_mod_4096_i8_precomputed error: "
        << e.what() << std::endl;
    return false;
  } catch (...) {
    mlx::core::qwen_image_cuda_ops::cleanup_out(out_h);
    mlx::core::qwen_image_cuda_ops::cleanup_out(out_m);
    mlx::core::qwen_image_cuda_ops::cleanup_out(out_xq);
    mlx::core::qwen_image_cuda_ops::cleanup_out(out_x_sa);
    std::cerr
        << "[qwen_image_cuda] mlx_qwen_image_21_tanh_gated_add_ln_mod_4096_i8_precomputed unknown error"
        << std::endl;
    return false;
  }
}

bool mlx_qwen_image_21_qkv_norm_rope(
    const mlx_array* qkv_h,
    const mlx_array* norm_q_w_h,
    const mlx_array* norm_k_w_h,
    const mlx_array* cos_h,
    const mlx_array* sin_h,
    const mlx_array* prefix_k_h,
    const mlx_array* prefix_v_h,
    int32_t num_heads,
    float eps,
    mlx_array** out_q,
    mlx_array** out_k,
    mlx_array** out_v) {
  if (out_q) *out_q = nullptr;
  if (out_k) *out_k = nullptr;
  if (out_v) *out_v = nullptr;
  try {
    using namespace mlx::core;
    using namespace mlx::core::qwen_image_cuda_ops;
    if (!qkv_h || !norm_q_w_h || !norm_k_w_h || !cos_h || !sin_h || !out_q ||
        !out_k || !out_v) {
      return false;
    }
    if (out_q == out_k || out_q == out_v || out_k == out_v) {
      return false;
    }
    Stream s = default_stream(Device::cpu);
    if (!try_get_cuda_stream(s)) {
      return false;
    }
    if (num_heads < 1 || !std::isfinite(eps) || eps < 0.0f) {
      return false;
    }

    const auto& qkv = *reinterpret_cast<const array*>(qkv_h);
    const auto& norm_q_w = *reinterpret_cast<const array*>(norm_q_w_h);
    const auto& norm_k_w = *reinterpret_cast<const array*>(norm_k_w_h);
    const auto& cos_arr = *reinterpret_cast<const array*>(cos_h);
    const auto& sin_arr = *reinterpret_cast<const array*>(sin_h);

    const Dtype dt = qkv.dtype();
    if (!is_supported_float_dtype(dt) || qkv.ndim() != 3) {
      return false;
    }
    const int64_t B = qkv.shape(0);
    const int64_t S = qkv.shape(1);
    const int64_t H = static_cast<int64_t>(num_heads);
    const int64_t qkv_cols = qkv.shape(2);
    if (B < 1 || B > 65535 || S < 1 || qkv_cols < 6 ||
        (qkv_cols % (3LL * H)) != 0 || H > 65535LL * 4LL) {
      return false;
    }
    const int64_t D = qkv_cols / (3LL * H);
    if (D < 2 || (D & 1) != 0) {
      return false;
    }

    if ((prefix_k_h != nullptr) != (prefix_v_h != nullptr)) {
      return false;
    }
    int64_t S_prefix = 0;
    bool has_prefix_kv = false;
    const array* pk = nullptr;
    const array* pv = nullptr;
    if (prefix_k_h != nullptr) {
      pk = reinterpret_cast<const array*>(prefix_k_h);
      pv = reinterpret_cast<const array*>(prefix_v_h);
      if (pk->dtype() != dt || pv->dtype() != dt || pk->ndim() != 4 ||
          pv->ndim() != 4 || pk->shape() != pv->shape() || pk->shape(0) != B ||
          pk->shape(1) != H || pk->shape(3) != D) {
        return false;
      }
      S_prefix = pk->shape(2);
      if (S_prefix < 0) {
        return false;
      }
      // Keep non-null prefix handles wired into the primitive even when
      // `S_prefix == 0` at trace time so shapeless replay with `S_prefix > 0`
      // sees them dynamically.
      has_prefix_kv = true;
    }

    if (D > kMaxTileI32 || S > kMaxTileI32 || S_prefix > kMaxTileI32 - S) {
      return false;
    }
    if (norm_q_w.dtype() != dt || norm_q_w.ndim() != 1 ||
        norm_q_w.shape(0) != D || norm_k_w.dtype() != dt ||
        norm_k_w.ndim() != 1 || norm_k_w.shape(0) != D) {
      return false;
    }
    const int64_t half_d = D / 2;
    if (!validate_rope_table(cos_arr, S, half_d) ||
        !validate_rope_table(sin_arr, S, half_d)) {
      return false;
    }

    std::vector<array> in_arrs;
    in_arrs.reserve(has_prefix_kv ? 7u : 5u);
    in_arrs.push_back(qkv);
    in_arrs.push_back(norm_q_w);
    in_arrs.push_back(norm_k_w);
    in_arrs.push_back(cos_arr);
    in_arrs.push_back(sin_arr);
    if (has_prefix_kv) {
      in_arrs.push_back(*pk);
      in_arrs.push_back(*pv);
    }

    Shape q_shape{
        static_cast<ShapeElem>(B),
        static_cast<ShapeElem>(H),
        static_cast<ShapeElem>(S),
        static_cast<ShapeElem>(D),
    };
    Shape kv_shape{
        static_cast<ShapeElem>(B),
        static_cast<ShapeElem>(H),
        static_cast<ShapeElem>(S_prefix + S),
        static_cast<ShapeElem>(D),
    };
    auto prim = std::make_shared<Qi21QkvNormRopeCuda>(
        s, static_cast<int32_t>(H), static_cast<int32_t>(D), eps,
        has_prefix_kv);
    auto outs = array::make_arrays(
        {std::move(q_shape), kv_shape, std::move(kv_shape)}, {dt, dt, dt},
        std::move(prim), std::move(in_arrs));

    *out_q = reinterpret_cast<mlx_array*>(new array(std::move(outs[0])));
    *out_k = reinterpret_cast<mlx_array*>(new array(std::move(outs[1])));
    *out_v = reinterpret_cast<mlx_array*>(new array(std::move(outs[2])));
    return true;
  } catch (const std::exception& e) {
    mlx::core::qwen_image_cuda_ops::cleanup_out(out_q);
    mlx::core::qwen_image_cuda_ops::cleanup_out(out_k);
    mlx::core::qwen_image_cuda_ops::cleanup_out(out_v);
    std::cerr << "[qwen_image_cuda] mlx_qwen_image_21_qkv_norm_rope error: "
              << e.what() << std::endl;
    return false;
  } catch (...) {
    mlx::core::qwen_image_cuda_ops::cleanup_out(out_q);
    mlx::core::qwen_image_cuda_ops::cleanup_out(out_k);
    mlx::core::qwen_image_cuda_ops::cleanup_out(out_v);
    std::cerr
        << "[qwen_image_cuda] mlx_qwen_image_21_qkv_norm_rope unknown error"
        << std::endl;
    return false;
  }
}

bool mlx_qwen_image_21_bhsd_to_i8(
    const mlx_array* x_h,
    mlx_array** out_xq,
    mlx_array** out_x_sa) {
  if (out_xq) *out_xq = nullptr;
  if (out_x_sa) *out_x_sa = nullptr;
  try {
    using namespace mlx::core;
    using namespace mlx::core::qwen_image_cuda_ops;
    if (!x_h || !out_xq || !out_x_sa || out_xq == out_x_sa) {
      return false;
    }
    Stream s = default_stream(Device::cpu);
    if (!try_get_cuda_stream(s)) {
      return false;
    }
    const auto& x = *reinterpret_cast<const array*>(x_h);
    if (x.dtype() != bfloat16 || x.ndim() != 4 || x.shape(0) < 1 ||
        x.shape(3) != 128) {
      return false;
    }
    const int64_t B = x.shape(0);
    const int64_t H = x.shape(1);
    const int64_t S = x.shape(2);
    if (H < 1 || S < 1 || B > kMaxGridStrideI32 || S > kMaxGridStrideI32 ||
        H > std::min<int64_t>(kMaxI32 / 128, 65535LL * 4LL) ||
        B > kMaxGridStrideI32 / S) {
      return false;
    }
    const int64_t M = B * S;
    Shape xq_shape{static_cast<ShapeElem>(M), static_cast<ShapeElem>(H * 128)};
    Shape sc_shape{static_cast<ShapeElem>(M), static_cast<ShapeElem>(H * 2)};
    auto outs = array::make_arrays(
        {std::move(xq_shape), std::move(sc_shape)}, {int8, float32},
        std::make_shared<Qi21BhsdToI8Cuda>(s, /*pair_mode=*/false), {x});
    *out_xq = reinterpret_cast<mlx_array*>(new array(std::move(outs[0])));
    *out_x_sa = reinterpret_cast<mlx_array*>(new array(std::move(outs[1])));
    return true;
  } catch (const std::exception& e) {
    mlx::core::qwen_image_cuda_ops::cleanup_out(out_xq);
    mlx::core::qwen_image_cuda_ops::cleanup_out(out_x_sa);
    std::cerr << "[qwen_image_cuda] mlx_qwen_image_21_bhsd_to_i8 error: "
              << e.what() << std::endl;
    return false;
  } catch (...) {
    mlx::core::qwen_image_cuda_ops::cleanup_out(out_xq);
    mlx::core::qwen_image_cuda_ops::cleanup_out(out_x_sa);
    std::cerr << "[qwen_image_cuda] mlx_qwen_image_21_bhsd_to_i8 unknown error"
              << std::endl;
    return false;
  }
}

bool mlx_qwen_image_21_bhsd_pair_to_i8(
    const mlx_array* x0_h,
    const mlx_array* x1_h,
    mlx_array** out_xq,
    mlx_array** out_x_sa) {
  if (out_xq) *out_xq = nullptr;
  if (out_x_sa) *out_x_sa = nullptr;
  try {
    using namespace mlx::core;
    using namespace mlx::core::qwen_image_cuda_ops;
    if (!x0_h || !x1_h || !out_xq || !out_x_sa || out_xq == out_x_sa) {
      return false;
    }
    Stream s = default_stream(Device::cpu);
    if (!try_get_cuda_stream(s)) {
      return false;
    }
    const auto& x0 = *reinterpret_cast<const array*>(x0_h);
    const auto& x1 = *reinterpret_cast<const array*>(x1_h);
    if (x0.dtype() != bfloat16 || x1.dtype() != bfloat16 || x0.ndim() != 4 ||
        x1.ndim() != 4 || x0.shape() != x1.shape() || x0.shape(0) != 1 ||
        x0.shape(3) != 128) {
      return false;
    }
    const int64_t H = x0.shape(1);
    const int64_t S = x0.shape(2);
    if (H < 1 || S < 1 ||
        H > std::min<int64_t>(kMaxI32 / 128, 65535LL * 4LL) ||
        S > kMaxGridStrideI32 / 2) {
      return false;
    }
    const int64_t M = 2 * S;
    Shape xq_shape{static_cast<ShapeElem>(M), static_cast<ShapeElem>(H * 128)};
    Shape sc_shape{static_cast<ShapeElem>(M), static_cast<ShapeElem>(H * 2)};
    auto outs = array::make_arrays(
        {std::move(xq_shape), std::move(sc_shape)}, {int8, float32},
        std::make_shared<Qi21BhsdToI8Cuda>(s, /*pair_mode=*/true), {x0, x1});
    *out_xq = reinterpret_cast<mlx_array*>(new array(std::move(outs[0])));
    *out_x_sa = reinterpret_cast<mlx_array*>(new array(std::move(outs[1])));
    return true;
  } catch (const std::exception& e) {
    mlx::core::qwen_image_cuda_ops::cleanup_out(out_xq);
    mlx::core::qwen_image_cuda_ops::cleanup_out(out_x_sa);
    std::cerr << "[qwen_image_cuda] mlx_qwen_image_21_bhsd_pair_to_i8 error: "
              << e.what() << std::endl;
    return false;
  } catch (...) {
    mlx::core::qwen_image_cuda_ops::cleanup_out(out_xq);
    mlx::core::qwen_image_cuda_ops::cleanup_out(out_x_sa);
    std::cerr
        << "[qwen_image_cuda] mlx_qwen_image_21_bhsd_pair_to_i8 unknown error"
        << std::endl;
    return false;
  }
}

bool mlx_qwen_image_21_lm_qk_norm_mrope(
    const mlx_array* q_h,
    const mlx_array* k_h,
    const mlx_array* v_h,
    const mlx_array* q_norm_w_h,
    const mlx_array* k_norm_w_h,
    const mlx_array* cos_h,
    const mlx_array* sin_h,
    int32_t h_q,
    int32_t h_kv,
    int32_t head_dim,
    float eps,
    mlx_array** out_q,
    mlx_array** out_k,
    mlx_array** out_v) {
  if (out_q) *out_q = nullptr;
  if (out_k) *out_k = nullptr;
  if (out_v) *out_v = nullptr;
  try {
    using namespace mlx::core;
    using namespace mlx::core::qwen_image_cuda_ops;
    if (!q_h || !k_h || !v_h || !q_norm_w_h || !k_norm_w_h || !cos_h ||
        !sin_h || !out_q || !out_k || !out_v) {
      return false;
    }
    if (out_q == out_k || out_q == out_v || out_k == out_v) {
      return false;
    }
    Stream s = default_stream(Device::cpu);
    if (!try_get_cuda_stream(s)) {
      return false;
    }
    if (h_q < 1 || h_kv < 1 || head_dim < 2 || (head_dim & 1) != 0 ||
        !std::isfinite(eps) || eps < 0.0f) {
      return false;
    }

    const auto& q = *reinterpret_cast<const array*>(q_h);
    const auto& k = *reinterpret_cast<const array*>(k_h);
    const auto& v = *reinterpret_cast<const array*>(v_h);
    const auto& q_norm_w = *reinterpret_cast<const array*>(q_norm_w_h);
    const auto& k_norm_w = *reinterpret_cast<const array*>(k_norm_w_h);
    const auto& cos_arr = *reinterpret_cast<const array*>(cos_h);
    const auto& sin_arr = *reinterpret_cast<const array*>(sin_h);

    const Dtype dt = q.dtype();
    if (!is_supported_float_dtype(dt) || (q.ndim() != 3 && q.ndim() != 4) ||
        cos_arr.dtype() != float32 || sin_arr.dtype() != float32 ||
        cos_arr.shape() != sin_arr.shape()) {
      return false;
    }
    const int64_t B = q.shape(0);
    const int64_t L = q.shape(1);
    const int64_t Hq = static_cast<int64_t>(h_q);
    const int64_t Hkv = static_cast<int64_t>(h_kv);
    const int64_t D = static_cast<int64_t>(head_dim);
    if (B < 1 || B > 65535 || L < 1 || L > kMaxTileI32 || D > kMaxTileI32 ||
        Hq + Hkv > std::min<int64_t>(kMaxI32, 65535LL * 4LL)) {
      return false;
    }
    if (!validate_stream_qkv(q, dt, B, L, Hq, D) ||
        !validate_stream_qkv(k, dt, B, L, Hkv, D) ||
        !validate_stream_qkv(v, dt, B, L, Hkv, D)) {
      return false;
    }
    if (q_norm_w.dtype() != dt || q_norm_w.ndim() != 1 ||
        q_norm_w.shape(0) != D || k_norm_w.dtype() != dt ||
        k_norm_w.ndim() != 1 || k_norm_w.shape(0) != D) {
      return false;
    }

    bool cos_batched = false;
    bool full_table = false;
    if (!validate_lm_rope_table(
            cos_arr, B, L, D, cos_batched, full_table)) {
      return false;
    }

    Shape q_shape{
        static_cast<ShapeElem>(B),
        static_cast<ShapeElem>(Hq),
        static_cast<ShapeElem>(L),
        static_cast<ShapeElem>(D),
    };
    Shape kv_shape{
        static_cast<ShapeElem>(B),
        static_cast<ShapeElem>(Hkv),
        static_cast<ShapeElem>(L),
        static_cast<ShapeElem>(D),
    };
    auto outs = array::make_arrays(
        {std::move(q_shape), kv_shape, std::move(kv_shape)}, {dt, dt, dt},
        std::make_shared<Qi21LmQkNormMropeCuda>(
            s, h_q, h_kv, head_dim, eps),
        {q, k, v, q_norm_w, k_norm_w, cos_arr, sin_arr});
    *out_q = reinterpret_cast<mlx_array*>(new array(std::move(outs[0])));
    *out_k = reinterpret_cast<mlx_array*>(new array(std::move(outs[1])));
    *out_v = reinterpret_cast<mlx_array*>(new array(std::move(outs[2])));
    return true;
  } catch (const std::exception& e) {
    mlx::core::qwen_image_cuda_ops::cleanup_out(out_q);
    mlx::core::qwen_image_cuda_ops::cleanup_out(out_k);
    mlx::core::qwen_image_cuda_ops::cleanup_out(out_v);
    std::cerr << "[qwen_image_cuda] mlx_qwen_image_21_lm_qk_norm_mrope error: "
              << e.what() << std::endl;
    return false;
  } catch (...) {
    mlx::core::qwen_image_cuda_ops::cleanup_out(out_q);
    mlx::core::qwen_image_cuda_ops::cleanup_out(out_k);
    mlx::core::qwen_image_cuda_ops::cleanup_out(out_v);
    std::cerr
        << "[qwen_image_cuda] mlx_qwen_image_21_lm_qk_norm_mrope unknown error"
        << std::endl;
    return false;
  }
}

mlx_array* mlx_qwen_image_bias_gelu_approx(
    const mlx_array* x_h,
    const mlx_array* bias_h) {
  try {
    using namespace mlx::core;
    using namespace mlx::core::qwen_image_cuda_ops;
    if (!x_h) {
      return nullptr;
    }
    Stream s = default_stream(Device::cpu);
    if (!try_get_cuda_stream(s)) {
      return nullptr;
    }
    const auto& x = *reinterpret_cast<const array*>(x_h);
    const Dtype dt = x.dtype();
    if (!is_supported_float_dtype(dt) || x.ndim() < 1 || x.size() == 0) {
      return nullptr;
    }
    const int64_t N = x.shape(-1);
    if (N < 1 || N > kMaxTileI32 / 2 ||
        (x.size() % static_cast<size_t>(N)) != 0u) {
      return nullptr;
    }
    const bool has_bias = (bias_h != nullptr);
    std::vector<array> in_arrs;
    in_arrs.reserve(has_bias ? 2u : 1u);
    in_arrs.push_back(x);
    if (has_bias) {
      const auto& bias = *reinterpret_cast<const array*>(bias_h);
      if (bias.dtype() != dt || bias.ndim() != 1 || bias.shape(0) != N) {
        return nullptr;
      }
      in_arrs.push_back(bias);
    }
    auto res = array(
        x.shape(), dt,
        std::make_shared<Qi21BiasGeluApproxCuda>(s, has_bias),
        std::move(in_arrs));
    return reinterpret_cast<mlx_array*>(new array(std::move(res)));
  } catch (const std::exception& e) {
    std::cerr << "[qwen_image_cuda] mlx_qwen_image_bias_gelu_approx error: "
              << e.what() << std::endl;
    return nullptr;
  } catch (...) {
    std::cerr
        << "[qwen_image_cuda] mlx_qwen_image_bias_gelu_approx unknown error"
        << std::endl;
    return nullptr;
  }
}

bool mlx_qwen_image_vae_rmsnorm_silu(
    const mlx_array* x_h,
    const mlx_array* gamma_h,
    const mlx_array* bias_h,
    const mlx_array* residual_h,
    float eps,
    bool apply_silu,
    mlx_array** out_h,
    mlx_array** out_norm) {
  if (out_h) *out_h = nullptr;
  if (out_norm) *out_norm = nullptr;
  try {
    using namespace mlx::core;
    using namespace mlx::core::qwen_image_cuda_ops;
    if (!x_h || !gamma_h || !out_norm) {
      return false;
    }
    const bool emit_h = (out_h != nullptr);
    if (emit_h && out_h == out_norm) {
      return false;
    }
    Stream s = default_stream(Device::cpu);
    if (!try_get_cuda_stream(s)) {
      return false;
    }
    if (!std::isfinite(eps) || eps < 0.0f) {
      return false;
    }
    const auto& x = *reinterpret_cast<const array*>(x_h);
    const auto& gamma = *reinterpret_cast<const array*>(gamma_h);
    const Dtype dt = x.dtype();
    if (!is_supported_float_dtype(dt) || x.ndim() < 1 || x.size() == 0) {
      return false;
    }
    const int64_t C = x.shape(-1);
    if (C < 1 || C > kMaxTileI32 ||
        (x.size() % static_cast<size_t>(C)) != 0u) {
      return false;
    }
    if (gamma.dtype() != dt || gamma.ndim() < 1 || gamma.shape(-1) != C ||
        gamma.size() != static_cast<size_t>(C)) {
      return false;
    }

    const bool has_bias = (bias_h != nullptr);
    const bool has_residual = (residual_h != nullptr);
    std::vector<array> in_arrs;
    in_arrs.reserve(4u);
    in_arrs.push_back(x);
    in_arrs.push_back(gamma);
    if (has_bias) {
      const auto& bias = *reinterpret_cast<const array*>(bias_h);
      if (bias.dtype() != dt || bias.ndim() < 1 || bias.shape(-1) != C ||
          bias.size() != static_cast<size_t>(C)) {
        return false;
      }
      in_arrs.push_back(bias);
    }
    if (has_residual) {
      const auto& res = *reinterpret_cast<const array*>(residual_h);
      if (res.dtype() != dt || res.shape() != x.shape()) {
        return false;
      }
      in_arrs.push_back(res);
    }

    auto prim = std::make_shared<Qi21VaeRmsNormSiluCuda>(
        s, eps, has_bias, has_residual, apply_silu, emit_h);
    if (emit_h) {
      auto outs = array::make_arrays(
          {x.shape(), x.shape()}, {dt, dt}, std::move(prim),
          std::move(in_arrs));
      *out_h = reinterpret_cast<mlx_array*>(new array(std::move(outs[0])));
      *out_norm = reinterpret_cast<mlx_array*>(new array(std::move(outs[1])));
      return true;
    }
    auto outs = array::make_arrays(
        {x.shape()}, {dt}, std::move(prim), std::move(in_arrs));
    *out_norm = reinterpret_cast<mlx_array*>(new array(std::move(outs[0])));
    return true;
  } catch (const std::exception& e) {
    mlx::core::qwen_image_cuda_ops::cleanup_out(out_h);
    mlx::core::qwen_image_cuda_ops::cleanup_out(out_norm);
    std::cerr << "[qwen_image_cuda] mlx_qwen_image_vae_rmsnorm_silu error: "
              << e.what() << std::endl;
    return false;
  } catch (...) {
    mlx::core::qwen_image_cuda_ops::cleanup_out(out_h);
    mlx::core::qwen_image_cuda_ops::cleanup_out(out_norm);
    std::cerr
        << "[qwen_image_cuda] mlx_qwen_image_vae_rmsnorm_silu unknown error"
        << std::endl;
    return false;
  }
}

mlx_array* mlx_qwen_image_to_rgb_u8(const mlx_array* x_h) {
  try {
    using namespace mlx::core;
    using namespace mlx::core::qwen_image_cuda_ops;
    if (!x_h) {
      return nullptr;
    }
    Stream s = default_stream(Device::cpu);
    if (!try_get_cuda_stream(s)) {
      return nullptr;
    }
    const auto& x = *reinterpret_cast<const array*>(x_h);
    if (!is_supported_float_dtype(x.dtype()) || x.size() == 0) {
      return nullptr;
    }
    auto res =
        array(x.shape(), uint8, std::make_shared<Qi21ToRgbU8Cuda>(s), {x});
    return reinterpret_cast<mlx_array*>(new array(std::move(res)));
  } catch (const std::exception& e) {
    std::cerr << "[qwen_image_cuda] mlx_qwen_image_to_rgb_u8 error: "
              << e.what() << std::endl;
    return nullptr;
  } catch (...) {
    std::cerr << "[qwen_image_cuda] mlx_qwen_image_to_rgb_u8 unknown error"
              << std::endl;
    return nullptr;
  }
}

// ============================================================================
// 6 New CUDA-Only C FFI Functions
// ============================================================================

bool mlx_qwen_image_21_cuda_i8_chain_supported() {
  try {
    using namespace mlx::core;
    using namespace mlx::core::qwen_image_cuda_ops;
    Stream s = default_stream(Device::cpu);
    if (!try_get_cuda_stream(s, /*require_sm80=*/true)) {
      return false;
    }
    return device_max_optin_smem(cu::device(s.device)) >= kQ8MinOptinSmem128;
  } catch (...) {
    return false;
  }
}

mlx_array* mlx_qwen_image_21_q8_prefill_cuda(
    const mlx_array* x_h,
    const mlx_array* w_u32_h,
    const mlx_array* scales_f16_h,
    bool use_int8) {
  try {
    using namespace mlx::core;
    using namespace mlx::core::qwen_image_cuda_ops;
    if (!x_h || !w_u32_h || !scales_f16_h) {
      return nullptr;
    }
    Stream s = default_stream(Device::cpu);
    if (!try_get_cuda_stream(s, /*require_sm80=*/true)) {
      return nullptr;
    }
    if (!use_int8) {
      if (s != default_stream(Device::gpu)) {
        return nullptr;
      }
      return mlx_qwen4_q8_prefill_cuda(
          const_cast<mlx_array*>(x_h),
          const_cast<mlx_array*>(w_u32_h),
          const_cast<mlx_array*>(scales_f16_h),
          nullptr,
          -2,
          false);
    }

    const auto& x = *reinterpret_cast<const array*>(x_h);
    const auto& w = *reinterpret_cast<const array*>(w_u32_h);
    const auto& sc = *reinterpret_cast<const array*>(scales_f16_h);
    if (x.dtype() != bfloat16 || x.ndim() < 2 || w.dtype() != uint32 ||
        w.ndim() != 2 || sc.dtype() != float16 || sc.ndim() != 2) {
      return nullptr;
    }
    const int64_t N = w.shape(0);
    const int64_t w_cols = w.shape(1);
    if (w_cols < 16 || w_cols > kMaxTileI32 / 4) {
      return nullptr;
    }
    const int64_t K = w_cols * 4;
    if (N < 2 || (N & 1) != 0 || N > kMaxTileI32 || K < 64 || (K % 64) != 0 ||
        K > kMaxTileI32 || x.shape(-1) != K || sc.shape(0) != N ||
        sc.shape(1) != (K >> 5)) {
      return nullptr;
    }
    const int64_t M = static_cast<int64_t>(x.size()) / K;
    if (M < 1 || M > 65535 ||
        static_cast<uint64_t>(M) * static_cast<uint64_t>(K) >
            static_cast<uint64_t>(kMaxI32) - (16ull << 20)) {
      return nullptr;
    }
    const int64_t m_tiles = (M + 127) / 128;
    const int64_t n_tiles_64 = (N + 63) / 64;
    if (m_tiles > kMaxI32 / n_tiles_64) {
      return nullptr;
    }

    Shape out_shape = x.shape();
    out_shape.back() = static_cast<ShapeElem>(N);
    auto result = array(
        std::move(out_shape), bfloat16,
        std::make_shared<Qi21Q8PrefillFusedQuantCuda>(s), {x, w, sc});
    return reinterpret_cast<mlx_array*>(new array(std::move(result)));
  } catch (const std::exception& e) {
    std::cerr << "[qwen_image_cuda] mlx_qwen_image_21_q8_prefill_cuda error: "
              << e.what() << std::endl;
    return nullptr;
  } catch (...) {
    std::cerr
        << "[qwen_image_cuda] mlx_qwen_image_21_q8_prefill_cuda unknown error"
        << std::endl;
    return nullptr;
  }
}

mlx_array* mlx_qwen_image_21_q8_xor_sign_cuda(const mlx_array* w_u32_h) {
  try {
    using namespace mlx::core;
    using namespace mlx::core::qwen_image_cuda_ops;
    if (!w_u32_h) {
      return nullptr;
    }
    Stream s = default_stream(Device::cpu);
    if (!try_get_cuda_stream(s, /*require_sm80=*/true)) {
      return nullptr;
    }
    const auto& w = *reinterpret_cast<const array*>(w_u32_h);
    if (w.dtype() != uint32) {
      return nullptr;
    }
    auto res =
        array(w.shape(), uint32, std::make_shared<Qi21Q8XorSignCuda>(s), {w});
    return reinterpret_cast<mlx_array*>(new array(std::move(res)));
  } catch (const std::exception& e) {
    std::cerr << "[qwen_image_cuda] mlx_qwen_image_21_q8_xor_sign_cuda error: "
              << e.what() << std::endl;
    return nullptr;
  } catch (...) {
    std::cerr
        << "[qwen_image_cuda] mlx_qwen_image_21_q8_xor_sign_cuda unknown error"
        << std::endl;
    return nullptr;
  }
}

mlx_array* mlx_qwen_image_21_q8_prefill_int8_signed_cuda(
    const mlx_array* xq_h,
    const mlx_array* x_sc_h,
    const mlx_array* w_u32_h,
    const mlx_array* scales_f16_h,
    const int32_t* out_shape_ptr,
    int32_t out_ndim,
    bool w_is_signed) {
  try {
    using namespace mlx::core;
    using namespace mlx::core::qwen_image_cuda_ops;
    if (!xq_h || !x_sc_h || !w_u32_h || !scales_f16_h || !out_shape_ptr) {
      return nullptr;
    }
    Stream s = default_stream(Device::cpu);
    if (!try_get_cuda_stream(s, /*require_sm80=*/true)) {
      return nullptr;
    }
    const auto& xq = *reinterpret_cast<const array*>(xq_h);
    const auto& x_sc = *reinterpret_cast<const array*>(x_sc_h);
    const auto& w = *reinterpret_cast<const array*>(w_u32_h);
    const auto& sc = *reinterpret_cast<const array*>(scales_f16_h);
    if (xq.dtype() != int8 || xq.ndim() != 2 || x_sc.dtype() != float32 ||
        x_sc.ndim() != 2 || w.dtype() != uint32 || w.ndim() != 2 ||
        sc.dtype() != float16 || sc.ndim() != 2) {
      return nullptr;
    }
    const int64_t M = xq.shape(0);
    const int64_t K = xq.shape(1);
    const int64_t N = w.shape(0);
    if (M < 1 || M > kMaxTileI32 || K < 64 || (K % 64) != 0 || K > kMaxTileI32 ||
        N < 2 || (N & 1) != 0 || N > kMaxTileI32 || w.shape(1) != (K >> 2) ||
        sc.shape(0) != N || sc.shape(1) != (K >> 5) || x_sc.shape(0) != M ||
        x_sc.shape(1) != (K >> 6)) {
      return nullptr;
    }
    const int64_t m_tiles = (M + 127) / 128;
    const int64_t n_tiles_64 = (N + 63) / 64;
    if (m_tiles > kMaxI32 / n_tiles_64) {
      return nullptr;
    }

    Shape out_shape;
    if (!parse_and_validate_out_shape(out_ndim, out_shape_ptr, M, N, out_shape)) {
      return nullptr;
    }
    auto result = array(
        out_shape, bfloat16,
        std::make_shared<Qi21Q8PrefillInt8Cuda>(s, out_shape, w_is_signed),
        {xq, x_sc, w, sc});
    return reinterpret_cast<mlx_array*>(new array(std::move(result)));
  } catch (const std::exception& e) {
    std::cerr
        << "[qwen_image_cuda] mlx_qwen_image_21_q8_prefill_int8_signed_cuda error: "
        << e.what() << std::endl;
    return nullptr;
  } catch (...) {
    std::cerr
        << "[qwen_image_cuda] mlx_qwen_image_21_q8_prefill_int8_signed_cuda unknown error"
        << std::endl;
    return nullptr;
  }
}

mlx_array* mlx_qwen_image_21_q8_prefill_int8_cuda(
    const mlx_array* xq_h,
    const mlx_array* x_sc_h,
    const mlx_array* w_u32_h,
    const mlx_array* scales_f16_h,
    int32_t out_ndim,
    const int32_t* out_shape_ptr) {
  return mlx_qwen_image_21_q8_prefill_int8_signed_cuda(
      xq_h, x_sc_h, w_u32_h, scales_f16_h, out_shape_ptr, out_ndim,
      /*w_is_signed=*/false);
}

mlx_array* mlx_qwen_image_21_q8_prefill_int8_gated_add_cuda(
    const mlx_array* xq_h,
    const mlx_array* x_sc_h,
    const mlx_array* w_u32_h,
    const mlx_array* scales_f16_h,
    const mlx_array* residual_h,
    const mlx_array* tanh_gate_t_h,
    const mlx_array* tanh_gate_0_opt,
    int64_t prefix_len,
    int32_t seq_len,
    const int32_t* out_shape_ptr,
    int32_t out_ndim,
    bool w_is_signed) {
  try {
    using namespace mlx::core;
    using namespace mlx::core::qwen_image_cuda_ops;
    if (!xq_h || !x_sc_h || !w_u32_h || !scales_f16_h || !residual_h ||
        !tanh_gate_t_h || !out_shape_ptr || seq_len <= 0) {
      return nullptr;
    }
    Stream s = default_stream(Device::cpu);
    if (!try_get_cuda_stream(s, /*require_sm80=*/true)) {
      return nullptr;
    }
    const auto& xq = *reinterpret_cast<const array*>(xq_h);
    const auto& x_sc = *reinterpret_cast<const array*>(x_sc_h);
    const auto& w = *reinterpret_cast<const array*>(w_u32_h);
    const auto& sc = *reinterpret_cast<const array*>(scales_f16_h);
    const auto& residual = *reinterpret_cast<const array*>(residual_h);
    const auto& gate_t = *reinterpret_cast<const array*>(tanh_gate_t_h);
    if (xq.dtype() != int8 || xq.ndim() != 2 || x_sc.dtype() != float32 ||
        x_sc.ndim() != 2 || w.dtype() != uint32 || w.ndim() != 2 ||
        sc.dtype() != float16 || sc.ndim() != 2 ||
        residual.dtype() != bfloat16 || gate_t.dtype() != float32) {
      return nullptr;
    }
    const int64_t M = xq.shape(0);
    const int64_t K = xq.shape(1);
    const int64_t N = w.shape(0);
    if (M < 1 || M > kMaxTileI32 || (M % static_cast<int64_t>(seq_len)) != 0 ||
        K < 64 || (K % 64) != 0 || K > kMaxTileI32 || N < 2 || (N & 1) != 0 ||
        N > kMaxTileI32 || w.shape(1) != (K >> 2) || sc.shape(0) != N ||
        sc.shape(1) != (K >> 5) || x_sc.shape(0) != M ||
        x_sc.shape(1) != (K >> 6) ||
        residual.size() != static_cast<size_t>(M) * static_cast<size_t>(N) ||
        gate_t.ndim() < 1 || gate_t.shape(-1) != N ||
        gate_t.size() != static_cast<size_t>(N)) {
      return nullptr;
    }
    const bool has_gate_0 = (tanh_gate_0_opt != nullptr);
    std::vector<array> in_arrs;
    in_arrs.reserve(has_gate_0 ? 7u : 6u);
    in_arrs.push_back(xq);
    in_arrs.push_back(x_sc);
    in_arrs.push_back(w);
    in_arrs.push_back(sc);
    in_arrs.push_back(residual);
    in_arrs.push_back(gate_t);
    if (has_gate_0) {
      const auto& gate_0 = *reinterpret_cast<const array*>(tanh_gate_0_opt);
      if (gate_0.dtype() != float32 || gate_0.ndim() < 1 ||
          gate_0.shape(-1) != N || gate_0.size() != static_cast<size_t>(N)) {
        return nullptr;
      }
      in_arrs.push_back(gate_0);
    }
    const int64_t m_tiles = (M + 127) / 128;
    const int64_t n_tiles_64 = (N + 63) / 64;
    if (m_tiles > kMaxI32 / n_tiles_64) {
      return nullptr;
    }

    Shape out_shape;
    if (!parse_and_validate_out_shape(out_ndim, out_shape_ptr, M, N, out_shape)) {
      return nullptr;
    }
    auto result = array(
        out_shape, bfloat16,
        std::make_shared<Qi21Q8PrefillInt8Cuda>(
            s, out_shape, w_is_signed, /*fused_gated_add=*/true, has_gate_0,
            prefix_len, seq_len),
        std::move(in_arrs));
    return reinterpret_cast<mlx_array*>(new array(std::move(result)));
  } catch (const std::exception& e) {
    std::cerr
        << "[qwen_image_cuda] mlx_qwen_image_21_q8_prefill_int8_gated_add_cuda error: "
        << e.what() << std::endl;
    return nullptr;
  } catch (...) {
    std::cerr
        << "[qwen_image_cuda] mlx_qwen_image_21_q8_prefill_int8_gated_add_cuda unknown error"
        << std::endl;
    return nullptr;
  }
}

bool mlx_qwen_image_21_q8_prefill_int8_gate_up_swiglu_signed_cuda(
    const mlx_array* xq_h,
    const mlx_array* x_sc_h,
    const mlx_array* w_gate_h,
    const mlx_array* ws_gate_h,
    const mlx_array* w_up_h,
    const mlx_array* ws_up_h,
    bool emit_i8,
    bool w_is_signed,
    const int32_t* out_shape_ptr,
    int32_t out_ndim,
    mlx_array** out_a,
    mlx_array** out_b) {
  if (out_a) *out_a = nullptr;
  if (out_b) *out_b = nullptr;
  try {
    using namespace mlx::core;
    using namespace mlx::core::qwen_image_cuda_ops;
    if (!xq_h || !x_sc_h || !w_gate_h || !ws_gate_h || !w_up_h || !ws_up_h ||
        !out_a) {
      return false;
    }
    if (emit_i8) {
      if (!out_b || out_a == out_b) {
        return false;
      }
    } else if (!out_shape_ptr) {
      return false;
    }
    Stream s = default_stream(Device::cpu);
    if (!try_get_cuda_stream(s, /*require_sm80=*/true)) {
      return false;
    }
    if (device_max_optin_smem(cu::device(s.device)) < kQ8MinOptinSmem128) {
      return false;
    }

    const auto& xq = *reinterpret_cast<const array*>(xq_h);
    const auto& x_sc = *reinterpret_cast<const array*>(x_sc_h);
    const auto& w_gate = *reinterpret_cast<const array*>(w_gate_h);
    const auto& ws_gate = *reinterpret_cast<const array*>(ws_gate_h);
    const auto& w_up = *reinterpret_cast<const array*>(w_up_h);
    const auto& ws_up = *reinterpret_cast<const array*>(ws_up_h);

    if (xq.dtype() != int8 || xq.ndim() != 2 || x_sc.dtype() != float32 ||
        x_sc.ndim() != 2 || w_gate.dtype() != uint32 || w_gate.ndim() != 2 ||
        ws_gate.dtype() != float16 || ws_gate.ndim() != 2 ||
        w_up.dtype() != uint32 || w_up.ndim() != 2 ||
        ws_up.dtype() != float16 || ws_up.ndim() != 2) {
      return false;
    }
    const int64_t M = xq.shape(0);
    const int64_t K = xq.shape(1);
    const int64_t N = w_gate.shape(0);
    if (M < 1 || M > kMaxTileI32 || K < 128 || (K % 128) != 0 ||
        K > kMaxTileI32 || N < 64 || (N % 64) != 0 || N > kMaxTileI32 ||
        w_gate.shape(1) != (K >> 2) || w_up.shape() != w_gate.shape() ||
        ws_gate.shape(0) != N || ws_gate.shape(1) != (K >> 5) ||
        ws_up.shape() != ws_gate.shape() || x_sc.shape(0) != M ||
        x_sc.shape(1) != (K >> 6)) {
      return false;
    }
    const int64_t m_tiles = (M + 127) / 128;
    const int64_t n_tiles = N / 64;
    if (m_tiles > kMaxI32 / n_tiles) {
      return false;
    }

    Shape bf16_shape;
    if (!emit_i8) {
      if (!parse_and_validate_out_shape(
              out_ndim, out_shape_ptr, M, N, bf16_shape)) {
        return false;
      }
    }

    auto prim = std::make_shared<Qi21Q8PrefillInt8GateUpSwigluCuda>(
        s, emit_i8, bf16_shape, w_is_signed);
    if (emit_i8) {
      Shape oxq_shape{static_cast<ShapeElem>(M), static_cast<ShapeElem>(N)};
      Shape osc_shape{
          static_cast<ShapeElem>(M), static_cast<ShapeElem>(N >> 6)};
      auto outs = array::make_arrays(
          {std::move(oxq_shape), std::move(osc_shape)}, {int8, float32},
          std::move(prim), {xq, x_sc, w_gate, ws_gate, w_up, ws_up});
      *out_a = reinterpret_cast<mlx_array*>(new array(std::move(outs[0])));
      *out_b = reinterpret_cast<mlx_array*>(new array(std::move(outs[1])));
      return true;
    }
    auto outs = array::make_arrays(
        {std::move(bf16_shape)}, {bfloat16}, std::move(prim),
        {xq, x_sc, w_gate, ws_gate, w_up, ws_up});
    *out_a = reinterpret_cast<mlx_array*>(new array(std::move(outs[0])));
    return true;
  } catch (const std::exception& e) {
    mlx::core::qwen_image_cuda_ops::cleanup_out(out_a);
    mlx::core::qwen_image_cuda_ops::cleanup_out(out_b);
    std::cerr
        << "[qwen_image_cuda] mlx_qwen_image_21_q8_prefill_int8_gate_up_swiglu_signed_cuda error: "
        << e.what() << std::endl;
    return false;
  } catch (...) {
    mlx::core::qwen_image_cuda_ops::cleanup_out(out_a);
    mlx::core::qwen_image_cuda_ops::cleanup_out(out_b);
    std::cerr
        << "[qwen_image_cuda] mlx_qwen_image_21_q8_prefill_int8_gate_up_swiglu_signed_cuda unknown error"
        << std::endl;
    return false;
  }
}

bool mlx_qwen_image_21_q8_prefill_int8_gate_up_swiglu_cuda(
    const mlx_array* xq_h,
    const mlx_array* x_sc_h,
    const mlx_array* w_gate_h,
    const mlx_array* ws_gate_h,
    const mlx_array* w_up_h,
    const mlx_array* ws_up_h,
    bool emit_i8,
    int32_t out_ndim,
    const int32_t* out_shape_ptr,
    mlx_array** out_xq,
    mlx_array** out_x_sc,
    mlx_array** out_bf16) {
  if (out_xq) *out_xq = nullptr;
  if (out_x_sc) *out_x_sc = nullptr;
  if (out_bf16) *out_bf16 = nullptr;
  return mlx_qwen_image_21_q8_prefill_int8_gate_up_swiglu_signed_cuda(
      xq_h,
      x_sc_h,
      w_gate_h,
      ws_gate_h,
      w_up_h,
      ws_up_h,
      emit_i8,
      /*w_is_signed=*/false,
      out_shape_ptr,
      out_ndim,
      emit_i8 ? out_xq : out_bf16,
      emit_i8 ? out_x_sc : nullptr);
}

mlx_array* mlx_qwen_image_21_q8_prefill_bf16_gate_up_swiglu_signed_cuda(
    const mlx_array* x_h,
    const mlx_array* w_gate_h,
    const mlx_array* ws_gate_h,
    const mlx_array* w_up_h,
    const mlx_array* ws_up_h,
    bool w_is_signed) {
  try {
    using namespace mlx::core;
    using namespace mlx::core::qwen_image_cuda_ops;
    if (!x_h || !w_gate_h || !ws_gate_h || !w_up_h || !ws_up_h) {
      return nullptr;
    }
    Stream s = default_stream(Device::cpu);
    if (!try_get_cuda_stream(s, /*require_sm80=*/true)) {
      return nullptr;
    }
    const auto& x = *reinterpret_cast<const array*>(x_h);
    const auto& w_gate = *reinterpret_cast<const array*>(w_gate_h);
    const auto& ws_gate = *reinterpret_cast<const array*>(ws_gate_h);
    const auto& w_up = *reinterpret_cast<const array*>(w_up_h);
    const auto& ws_up = *reinterpret_cast<const array*>(ws_up_h);

    if (x.dtype() != bfloat16 || x.ndim() < 2 || w_gate.dtype() != uint32 ||
        w_gate.ndim() != 2 || ws_gate.dtype() != float16 ||
        ws_gate.ndim() != 2 || w_up.dtype() != uint32 || w_up.ndim() != 2 ||
        ws_up.dtype() != float16 || ws_up.ndim() != 2) {
      return nullptr;
    }
    const int64_t K = x.shape(-1);
    const int64_t N = w_gate.shape(0);
    if (K < 32 || (K % 32) != 0 || K > kMaxTileI32 || N < 32 || (N % 32) != 0 ||
        N > kMaxTileI32 || w_gate.shape(1) != (K >> 2) ||
        w_up.shape() != w_gate.shape() || ws_gate.shape(0) != N ||
        ws_gate.shape(1) != (K >> 5) || ws_up.shape() != ws_gate.shape()) {
      return nullptr;
    }
    const int64_t M = static_cast<int64_t>(x.size()) / K;
    if (M < 1 || M > kMaxTileI32) {
      return nullptr;
    }
    const int64_t m_tiles = (M + 127) / 128;
    const int64_t n_tiles = N / 32;
    if (m_tiles > kMaxI32 / n_tiles) {
      return nullptr;
    }

    Shape out_shape = x.shape();
    out_shape.back() = static_cast<ShapeElem>(N);
    auto res = array(
        std::move(out_shape), bfloat16,
        std::make_shared<Qi21Q8PrefillBf16GateUpSwigluCuda>(s, w_is_signed),
        {x, w_gate, ws_gate, w_up, ws_up});
    return reinterpret_cast<mlx_array*>(new array(std::move(res)));
  } catch (const std::exception& e) {
    std::cerr
        << "[qwen_image_cuda] mlx_qwen_image_21_q8_prefill_bf16_gate_up_swiglu_signed_cuda error: "
        << e.what() << std::endl;
    return nullptr;
  } catch (...) {
    std::cerr
        << "[qwen_image_cuda] mlx_qwen_image_21_q8_prefill_bf16_gate_up_swiglu_signed_cuda unknown error"
        << std::endl;
    return nullptr;
  }
}

mlx_array* mlx_qwen_image_21_q8_prefill_bf16_gate_up_swiglu_cuda(
    const mlx_array* x_h,
    const mlx_array* w_gate_h,
    const mlx_array* ws_gate_h,
    const mlx_array* w_up_h,
    const mlx_array* ws_up_h) {
  return mlx_qwen_image_21_q8_prefill_bf16_gate_up_swiglu_signed_cuda(
      x_h, w_gate_h, ws_gate_h, w_up_h, ws_up_h, /*w_is_signed=*/false);
}

mlx_array* mlx_qwen_image_vae_sdpa_cuda(
    const mlx_array* q_h,
    const mlx_array* k_h,
    const mlx_array* v_h,
    float scale,
    bool out_bshd) {
  try {
    using namespace mlx::core;
    using namespace mlx::core::qwen_image_cuda_ops;
    if (!q_h || !k_h || !v_h || !std::isfinite(scale)) {
      return nullptr;
    }
    Stream s = default_stream(Device::cpu);
    if (!try_get_cuda_stream(s, /*require_sm80=*/true)) {
      return nullptr;
    }
    const auto& q = *reinterpret_cast<const array*>(q_h);
    const auto& k = *reinterpret_cast<const array*>(k_h);
    const auto& v = *reinterpret_cast<const array*>(v_h);
    if (q.dtype() != bfloat16 || k.dtype() != bfloat16 ||
        v.dtype() != bfloat16 || q.ndim() != 4 || k.ndim() != 4 ||
        v.ndim() != 4) {
      return nullptr;
    }
    const int64_t B = q.shape(0);
    const int64_t H = q.shape(1);
    const int64_t N_q = q.shape(2);
    const int64_t D = q.shape(3);
    const int64_t H_kv = k.shape(1);
    const int64_t N_kv = k.shape(2);
    if (D != 384 && D != 768 && D != 1152) {
      return nullptr;
    }
    if (B < 1 || B > 65535 || H < 1 || H > 65535 || H_kv < 1 ||
        (H % H_kv) != 0 || N_q < 1 || N_q > kMaxTileI32 || N_kv < 1 ||
        N_kv > kMaxTileI32) {
      return nullptr;
    }
    if (k.shape(0) != B || v.shape(0) != B || v.shape(1) != H_kv ||
        v.shape(2) != N_kv || k.shape(3) != D || v.shape(3) != D) {
      return nullptr;
    }

    Shape out_shape = out_bshd
        ? Shape{static_cast<ShapeElem>(B), static_cast<ShapeElem>(N_q),
                static_cast<ShapeElem>(H * D)}
        : Shape{static_cast<ShapeElem>(B), static_cast<ShapeElem>(H),
                static_cast<ShapeElem>(N_q), static_cast<ShapeElem>(D)};
    auto res = array(
        std::move(out_shape), bfloat16,
        std::make_shared<Qi21VaeSdpaCuda>(s, scale, out_bshd), {q, k, v});
    return reinterpret_cast<mlx_array*>(new array(std::move(res)));
  } catch (const std::exception& e) {
    std::cerr << "[qwen_image_cuda] mlx_qwen_image_vae_sdpa_cuda error: "
              << e.what() << std::endl;
    return nullptr;
  } catch (...) {
    std::cerr << "[qwen_image_cuda] mlx_qwen_image_vae_sdpa_cuda unknown error"
              << std::endl;
    return nullptr;
  }
}

// ============================================================================
// Group 2 — Blackwell MXFP8 (cuBLASLt VEC32_UE8M0) C FFI Functions
// ============================================================================

bool mlx_qwen_image_21_cuda_mxfp8_supported() {
  try {
    using namespace mlx::core;
    using namespace mlx::core::qwen_image_cuda_ops;
    Stream s = default_stream(Device::cpu);
    if (!try_get_cuda_stream(s, /*require_sm80=*/true)) {
      return false;
    }
    return cu::device(s.device).compute_capability_major() >= 10;
  } catch (...) {
    return false;
  }
}

bool mlx_qwen_image_21_q8_to_mxfp8_repack_cuda(
    const mlx_array* w_u32_h,
    const mlx_array* w_sc_f16_h,
    bool w_is_signed,
    mlx_array** out_w_u32,
    mlx_array** out_s_swz_u8) {
  if (out_w_u32) *out_w_u32 = nullptr;
  if (out_s_swz_u8) *out_s_swz_u8 = nullptr;
  try {
    using namespace mlx::core;
    using namespace mlx::core::qwen_image_cuda_ops;
    if (!w_u32_h || !w_sc_f16_h || !out_w_u32 || !out_s_swz_u8 ||
        out_w_u32 == out_s_swz_u8) {
      return false;
    }
    Stream s = default_stream(Device::cpu);
    if (!try_get_cuda_stream(s, /*require_sm80=*/true)) {
      return false;
    }
    const auto& w = *reinterpret_cast<const array*>(w_u32_h);
    const auto& sc = *reinterpret_cast<const array*>(w_sc_f16_h);
    if (w.dtype() != uint32 || w.ndim() != 2 || sc.dtype() != float16 ||
        sc.ndim() != 2) {
      return false;
    }
    const int64_t N = w.shape(0);
    const int64_t w_cols = w.shape(1);
    if (N < 1 || N > kMaxTileI32 || w_cols < 8 || (w_cols % 8) != 0 ||
        w_cols > kMaxTileI32 / 4) {
      return false;
    }
    const int64_t K = w_cols * 4;
    const int64_t kg = K >> 5;
    if (sc.shape(0) != N || sc.shape(1) != kg) {
      return false;
    }
    const int64_t pad_n = pad_up(N, 128);
    const int64_t pad_kg = pad_up(kg, 4);
    if ((pad_n / 128) > 65535 || (pad_kg / 4) > 65535) {
      return false;
    }
    Shape ow_shape{static_cast<ShapeElem>(N), static_cast<ShapeElem>(w_cols)};
    Shape os_shape{
        static_cast<ShapeElem>(pad_n), static_cast<ShapeElem>(pad_kg)};
    auto outs = array::make_arrays(
        {std::move(ow_shape), std::move(os_shape)}, {uint32, uint8},
        std::make_shared<Qi21Q8ToMxfp8RepackCuda>(
            s, w_is_signed, /*pair_mode=*/false),
        {w, sc});
    *out_w_u32 = reinterpret_cast<mlx_array*>(new array(std::move(outs[0])));
    *out_s_swz_u8 = reinterpret_cast<mlx_array*>(new array(std::move(outs[1])));
    return true;
  } catch (const std::exception& e) {
    mlx::core::qwen_image_cuda_ops::cleanup_out(out_w_u32);
    mlx::core::qwen_image_cuda_ops::cleanup_out(out_s_swz_u8);
    std::cerr
        << "[qwen_image_cuda] mlx_qwen_image_21_q8_to_mxfp8_repack_cuda error: "
        << e.what() << std::endl;
    return false;
  } catch (...) {
    mlx::core::qwen_image_cuda_ops::cleanup_out(out_w_u32);
    mlx::core::qwen_image_cuda_ops::cleanup_out(out_s_swz_u8);
    std::cerr
        << "[qwen_image_cuda] mlx_qwen_image_21_q8_to_mxfp8_repack_cuda unknown error"
        << std::endl;
    return false;
  }
}

bool mlx_qwen_image_21_q8_pair_to_mxfp8_repack_cuda(
    const mlx_array* w0_u32_h,
    const mlx_array* w0_sc_f16_h,
    const mlx_array* w1_u32_h,
    const mlx_array* w1_sc_f16_h,
    bool w_is_signed,
    mlx_array** out_w_u32,
    mlx_array** out_s_swz_u8) {
  if (out_w_u32) *out_w_u32 = nullptr;
  if (out_s_swz_u8) *out_s_swz_u8 = nullptr;
  try {
    using namespace mlx::core;
    using namespace mlx::core::qwen_image_cuda_ops;
    if (!w0_u32_h || !w0_sc_f16_h || !w1_u32_h || !w1_sc_f16_h || !out_w_u32 ||
        !out_s_swz_u8 || out_w_u32 == out_s_swz_u8) {
      return false;
    }
    Stream s = default_stream(Device::cpu);
    if (!try_get_cuda_stream(s, /*require_sm80=*/true)) {
      return false;
    }
    const auto& w0 = *reinterpret_cast<const array*>(w0_u32_h);
    const auto& sc0 = *reinterpret_cast<const array*>(w0_sc_f16_h);
    const auto& w1 = *reinterpret_cast<const array*>(w1_u32_h);
    const auto& sc1 = *reinterpret_cast<const array*>(w1_sc_f16_h);
    if (w0.dtype() != uint32 || w0.ndim() != 2 || sc0.dtype() != float16 ||
        sc0.ndim() != 2 || w1.dtype() != uint32 || w1.ndim() != 2 ||
        sc1.dtype() != float16 || sc1.ndim() != 2) {
      return false;
    }
    const int64_t N0 = w0.shape(0);
    const int64_t N1 = w1.shape(0);
    const int64_t w_cols = w0.shape(1);
    if (N0 < 128 || (N0 % 128) != 0 || N1 < 1 || w1.shape(1) != w_cols ||
        w_cols < 8 || (w_cols % 8) != 0 || w_cols > kMaxTileI32 / 4) {
      return false;
    }
    const int64_t N_tot = N0 + N1;
    const int64_t K = w_cols * 4;
    const int64_t kg = K >> 5;
    if (N_tot > kMaxTileI32 || sc0.shape(0) != N0 || sc0.shape(1) != kg ||
        sc1.shape(0) != N1 || sc1.shape(1) != kg) {
      return false;
    }
    const int64_t pad_n = pad_up(N_tot, 128);
    const int64_t pad_kg = pad_up(kg, 4);
    if ((pad_n / 128) > 65535 || (pad_kg / 4) > 65535) {
      return false;
    }
    Shape ow_shape{
        static_cast<ShapeElem>(N_tot), static_cast<ShapeElem>(w_cols)};
    Shape os_shape{
        static_cast<ShapeElem>(pad_n), static_cast<ShapeElem>(pad_kg)};
    auto outs = array::make_arrays(
        {std::move(ow_shape), std::move(os_shape)}, {uint32, uint8},
        std::make_shared<Qi21Q8ToMxfp8RepackCuda>(
            s, w_is_signed, /*pair_mode=*/true),
        {w0, sc0, w1, sc1});
    *out_w_u32 = reinterpret_cast<mlx_array*>(new array(std::move(outs[0])));
    *out_s_swz_u8 = reinterpret_cast<mlx_array*>(new array(std::move(outs[1])));
    return true;
  } catch (const std::exception& e) {
    mlx::core::qwen_image_cuda_ops::cleanup_out(out_w_u32);
    mlx::core::qwen_image_cuda_ops::cleanup_out(out_s_swz_u8);
    std::cerr
        << "[qwen_image_cuda] mlx_qwen_image_21_q8_pair_to_mxfp8_repack_cuda error: "
        << e.what() << std::endl;
    return false;
  } catch (...) {
    mlx::core::qwen_image_cuda_ops::cleanup_out(out_w_u32);
    mlx::core::qwen_image_cuda_ops::cleanup_out(out_s_swz_u8);
    std::cerr
        << "[qwen_image_cuda] mlx_qwen_image_21_q8_pair_to_mxfp8_repack_cuda unknown error"
        << std::endl;
    return false;
  }
}

mlx_array* mlx_qwen_image_21_mxfp8_prefill_cuda(
    const mlx_array* x_q_u32_h,
    const mlx_array* x_s_swz_u8_h,
    const mlx_array* w_u32_h,
    const mlx_array* w_s_swz_u8_h,
    const int32_t* out_shape_ptr,
    int32_t out_ndim) {
  try {
    using namespace mlx::core;
    using namespace mlx::core::qwen_image_cuda_ops;
    if (!x_q_u32_h || !x_s_swz_u8_h || !w_u32_h || !w_s_swz_u8_h ||
        !out_shape_ptr) {
      return nullptr;
    }
    Stream s = default_stream(Device::cpu);
    if (!try_get_cuda_stream(s, /*require_sm80=*/true) ||
        cu::device(s.device).compute_capability_major() < 10) {
      return nullptr;
    }
    const auto& x_q = *reinterpret_cast<const array*>(x_q_u32_h);
    const auto& x_s = *reinterpret_cast<const array*>(x_s_swz_u8_h);
    const auto& w = *reinterpret_cast<const array*>(w_u32_h);
    const auto& w_s = *reinterpret_cast<const array*>(w_s_swz_u8_h);
    if (x_q.dtype() != uint32 || x_q.ndim() != 2 || x_s.dtype() != uint8 ||
        x_s.ndim() != 2 || w.dtype() != uint32 || w.ndim() != 2 ||
        w_s.dtype() != uint8 || w_s.ndim() != 2) {
      return nullptr;
    }
    const int64_t M = x_q.shape(0);
    const int64_t k_u32 = x_q.shape(1);
    const int64_t N = w.shape(0);
    if (M < 1 || M > kMaxTileI32 || k_u32 < 32 || (k_u32 % 32) != 0 ||
        k_u32 > kMaxTileI32 / 4 || N < 16 || (N % 16) != 0 || N > kMaxTileI32 ||
        w.shape(1) != k_u32) {
      return nullptr;
    }
    const int64_t K = k_u32 * 4;
    const int64_t kg = K >> 5;
    if (x_s.shape(0) != pad_up(M, 128) || x_s.shape(1) != kg ||
        w_s.shape(0) != pad_up(N, 128) || w_s.shape(1) != kg) {
      return nullptr;
    }
    Shape out_shape;
    if (!parse_and_validate_out_shape(out_ndim, out_shape_ptr, M, N, out_shape)) {
      return nullptr;
    }
    auto res = array(
        out_shape, bfloat16,
        std::make_shared<Qi21Mxfp8PrefillCuda>(s, out_shape),
        {x_q, x_s, w, w_s});
    return reinterpret_cast<mlx_array*>(new array(std::move(res)));
  } catch (const std::exception& e) {
    std::cerr << "[qwen_image_cuda] mlx_qwen_image_21_mxfp8_prefill_cuda error: "
              << e.what() << std::endl;
    return nullptr;
  } catch (...) {
    std::cerr
        << "[qwen_image_cuda] mlx_qwen_image_21_mxfp8_prefill_cuda unknown error"
        << std::endl;
    return nullptr;
  }
}

bool mlx_qwen_image_21_ln_mod_4096_mxfp8_precomputed_cuda(
    const mlx_array* x,
    const mlx_array* scale_t_plus_one,
    const mlx_array* scale_0_plus_one_opt,
    int64_t prefix_len,
    float eps,
    mlx_array** out_m_opt,
    mlx_array** out_xq_u32,
    mlx_array** out_xs_swz_u8) {
  if (out_m_opt) *out_m_opt = nullptr;
  if (out_xq_u32) *out_xq_u32 = nullptr;
  if (out_xs_swz_u8) *out_xs_swz_u8 = nullptr;
  try {
    using namespace mlx::core;
    using namespace mlx::core::qwen_image_cuda_ops;
    if (!x || !scale_t_plus_one || !out_xq_u32 || !out_xs_swz_u8 ||
        !ptrs_distinct({out_m_opt, out_xq_u32, out_xs_swz_u8})) {
      return false;
    }
    auto outs = qwen_image_21_ln_mod_4096_mxfp8_cuda(
        *reinterpret_cast<const array*>(x),
        *reinterpret_cast<const array*>(scale_t_plus_one),
        scale_0_plus_one_opt
            ? reinterpret_cast<const array*>(scale_0_plus_one_opt)
            : nullptr,
        prefix_len, eps, /*emit_m=*/out_m_opt != nullptr, /*precomputed=*/true);
    if (!outs.has_value()) {
      return false;
    }
    if (std::get<0>(*outs).has_value()) {
      *out_m_opt = reinterpret_cast<mlx_array*>(
          new array(std::move(*std::get<0>(*outs))));
    }
    *out_xq_u32 =
        reinterpret_cast<mlx_array*>(new array(std::move(std::get<1>(*outs))));
    *out_xs_swz_u8 =
        reinterpret_cast<mlx_array*>(new array(std::move(std::get<2>(*outs))));
    return true;
  } catch (const std::exception& e) {
    mlx::core::qwen_image_cuda_ops::cleanup_out(out_m_opt);
    mlx::core::qwen_image_cuda_ops::cleanup_out(out_xq_u32);
    mlx::core::qwen_image_cuda_ops::cleanup_out(out_xs_swz_u8);
    std::cerr
        << "[qwen_image_cuda] mlx_qwen_image_21_ln_mod_4096_mxfp8_precomputed_cuda error: "
        << e.what() << std::endl;
    return false;
  } catch (...) {
    mlx::core::qwen_image_cuda_ops::cleanup_out(out_m_opt);
    mlx::core::qwen_image_cuda_ops::cleanup_out(out_xq_u32);
    mlx::core::qwen_image_cuda_ops::cleanup_out(out_xs_swz_u8);
    std::cerr
        << "[qwen_image_cuda] mlx_qwen_image_21_ln_mod_4096_mxfp8_precomputed_cuda unknown error"
        << std::endl;
    return false;
  }
}

bool mlx_qwen_image_21_tanh_gated_add_ln_mod_4096_mxfp8_precomputed_cuda(
    const mlx_array* x,
    const mlx_array* delta,
    const mlx_array* tanh_gate_t,
    const mlx_array* tanh_gate_0_opt,
    const mlx_array* scale_t_plus_one,
    const mlx_array* scale_0_plus_one_opt,
    int64_t prefix_len,
    float eps,
    mlx_array** out_h_opt,
    mlx_array** out_m_opt,
    mlx_array** out_xq_u32,
    mlx_array** out_xs_swz_u8) {
  if (out_h_opt) *out_h_opt = nullptr;
  if (out_m_opt) *out_m_opt = nullptr;
  if (out_xq_u32) *out_xq_u32 = nullptr;
  if (out_xs_swz_u8) *out_xs_swz_u8 = nullptr;
  try {
    using namespace mlx::core;
    using namespace mlx::core::qwen_image_cuda_ops;
    if (!x || !delta || !tanh_gate_t || !scale_t_plus_one || !out_xq_u32 ||
        !out_xs_swz_u8 ||
        !ptrs_distinct({out_h_opt, out_m_opt, out_xq_u32, out_xs_swz_u8})) {
      return false;
    }
    auto outs = qwen_image_21_tanh_gated_add_ln_mod_4096_mxfp8_cuda(
        *reinterpret_cast<const array*>(x),
        *reinterpret_cast<const array*>(delta),
        *reinterpret_cast<const array*>(tanh_gate_t),
        tanh_gate_0_opt ? reinterpret_cast<const array*>(tanh_gate_0_opt)
                        : nullptr,
        *reinterpret_cast<const array*>(scale_t_plus_one),
        scale_0_plus_one_opt
            ? reinterpret_cast<const array*>(scale_0_plus_one_opt)
            : nullptr,
        prefix_len, eps, /*emit_h=*/out_h_opt != nullptr,
        /*emit_m=*/out_m_opt != nullptr, /*precomputed=*/true);
    if (!outs.has_value()) {
      return false;
    }
    if (std::get<0>(*outs).has_value()) {
      *out_h_opt = reinterpret_cast<mlx_array*>(
          new array(std::move(*std::get<0>(*outs))));
    }
    if (std::get<1>(*outs).has_value()) {
      *out_m_opt = reinterpret_cast<mlx_array*>(
          new array(std::move(*std::get<1>(*outs))));
    }
    *out_xq_u32 =
        reinterpret_cast<mlx_array*>(new array(std::move(std::get<2>(*outs))));
    *out_xs_swz_u8 =
        reinterpret_cast<mlx_array*>(new array(std::move(std::get<3>(*outs))));
    return true;
  } catch (const std::exception& e) {
    mlx::core::qwen_image_cuda_ops::cleanup_out(out_h_opt);
    mlx::core::qwen_image_cuda_ops::cleanup_out(out_m_opt);
    mlx::core::qwen_image_cuda_ops::cleanup_out(out_xq_u32);
    mlx::core::qwen_image_cuda_ops::cleanup_out(out_xs_swz_u8);
    std::cerr
        << "[qwen_image_cuda] mlx_qwen_image_21_tanh_gated_add_ln_mod_4096_mxfp8_precomputed_cuda error: "
        << e.what() << std::endl;
    return false;
  } catch (...) {
    mlx::core::qwen_image_cuda_ops::cleanup_out(out_h_opt);
    mlx::core::qwen_image_cuda_ops::cleanup_out(out_m_opt);
    mlx::core::qwen_image_cuda_ops::cleanup_out(out_xq_u32);
    mlx::core::qwen_image_cuda_ops::cleanup_out(out_xs_swz_u8);
    std::cerr
        << "[qwen_image_cuda] mlx_qwen_image_21_tanh_gated_add_ln_mod_4096_mxfp8_precomputed_cuda unknown error"
        << std::endl;
    return false;
  }
}

bool mlx_qwen_image_21_bhsd_to_mxfp8_cuda(
    const mlx_array* x_h,
    mlx_array** out_xq_u32,
    mlx_array** out_xs_swz_u8) {
  if (out_xq_u32) *out_xq_u32 = nullptr;
  if (out_xs_swz_u8) *out_xs_swz_u8 = nullptr;
  try {
    using namespace mlx::core;
    using namespace mlx::core::qwen_image_cuda_ops;
    if (!x_h || !out_xq_u32 || !out_xs_swz_u8 || out_xq_u32 == out_xs_swz_u8) {
      return false;
    }
    Stream s = default_stream(Device::cpu);
    if (!try_get_cuda_stream(s, /*require_sm80=*/true)) {
      return false;
    }
    const auto& x = *reinterpret_cast<const array*>(x_h);
    if (x.dtype() != bfloat16 || x.ndim() != 4 || x.shape(0) < 1 ||
        x.shape(3) != 128) {
      return false;
    }
    const int64_t B = x.shape(0);
    const int64_t H = x.shape(1);
    const int64_t S = x.shape(2);
    if (H < 1 || S < 1 || B > kMaxGridStrideI32 || S > kMaxGridStrideI32 ||
        H > std::min<int64_t>(kMaxI32 / 128, 65535LL * 4LL) ||
        B > kMaxGridStrideI32 / S) {
      return false;
    }
    const int64_t M = B * S;
    Shape xq_shape{static_cast<ShapeElem>(M), static_cast<ShapeElem>(H * 32)};
    Shape xs_shape{
        static_cast<ShapeElem>(pad_up(M, 128)), static_cast<ShapeElem>(H * 4)};
    auto outs = array::make_arrays(
        {std::move(xq_shape), std::move(xs_shape)}, {uint32, uint8},
        std::make_shared<Qi21BhsdToMxfp8Cuda>(s, /*pair_mode=*/false), {x});
    *out_xq_u32 = reinterpret_cast<mlx_array*>(new array(std::move(outs[0])));
    *out_xs_swz_u8 =
        reinterpret_cast<mlx_array*>(new array(std::move(outs[1])));
    return true;
  } catch (const std::exception& e) {
    mlx::core::qwen_image_cuda_ops::cleanup_out(out_xq_u32);
    mlx::core::qwen_image_cuda_ops::cleanup_out(out_xs_swz_u8);
    std::cerr << "[qwen_image_cuda] mlx_qwen_image_21_bhsd_to_mxfp8_cuda error: "
              << e.what() << std::endl;
    return false;
  } catch (...) {
    mlx::core::qwen_image_cuda_ops::cleanup_out(out_xq_u32);
    mlx::core::qwen_image_cuda_ops::cleanup_out(out_xs_swz_u8);
    std::cerr
        << "[qwen_image_cuda] mlx_qwen_image_21_bhsd_to_mxfp8_cuda unknown error"
        << std::endl;
    return false;
  }
}

bool mlx_qwen_image_21_bhsd_pair_to_mxfp8_cuda(
    const mlx_array* x0_h,
    const mlx_array* x1_h,
    mlx_array** out_xq_u32,
    mlx_array** out_xs_swz_u8) {
  if (out_xq_u32) *out_xq_u32 = nullptr;
  if (out_xs_swz_u8) *out_xs_swz_u8 = nullptr;
  try {
    using namespace mlx::core;
    using namespace mlx::core::qwen_image_cuda_ops;
    if (!x0_h || !x1_h || !out_xq_u32 || !out_xs_swz_u8 ||
        out_xq_u32 == out_xs_swz_u8) {
      return false;
    }
    Stream s = default_stream(Device::cpu);
    if (!try_get_cuda_stream(s, /*require_sm80=*/true)) {
      return false;
    }
    const auto& x0 = *reinterpret_cast<const array*>(x0_h);
    const auto& x1 = *reinterpret_cast<const array*>(x1_h);
    if (x0.dtype() != bfloat16 || x1.dtype() != bfloat16 || x0.ndim() != 4 ||
        x1.ndim() != 4 || x0.shape() != x1.shape() || x0.shape(0) != 1 ||
        x0.shape(3) != 128) {
      return false;
    }
    const int64_t H = x0.shape(1);
    const int64_t S = x0.shape(2);
    if (H < 1 || S < 1 ||
        H > std::min<int64_t>(kMaxI32 / 128, 65535LL * 4LL) ||
        S > kMaxGridStrideI32 / 2) {
      return false;
    }
    const int64_t M = 2 * S;
    Shape xq_shape{static_cast<ShapeElem>(M), static_cast<ShapeElem>(H * 32)};
    Shape xs_shape{
        static_cast<ShapeElem>(pad_up(M, 128)), static_cast<ShapeElem>(H * 4)};
    auto outs = array::make_arrays(
        {std::move(xq_shape), std::move(xs_shape)}, {uint32, uint8},
        std::make_shared<Qi21BhsdToMxfp8Cuda>(s, /*pair_mode=*/true), {x0, x1});
    *out_xq_u32 = reinterpret_cast<mlx_array*>(new array(std::move(outs[0])));
    *out_xs_swz_u8 =
        reinterpret_cast<mlx_array*>(new array(std::move(outs[1])));
    return true;
  } catch (const std::exception& e) {
    mlx::core::qwen_image_cuda_ops::cleanup_out(out_xq_u32);
    mlx::core::qwen_image_cuda_ops::cleanup_out(out_xs_swz_u8);
    std::cerr
        << "[qwen_image_cuda] mlx_qwen_image_21_bhsd_pair_to_mxfp8_cuda error: "
        << e.what() << std::endl;
    return false;
  } catch (...) {
    mlx::core::qwen_image_cuda_ops::cleanup_out(out_xq_u32);
    mlx::core::qwen_image_cuda_ops::cleanup_out(out_xs_swz_u8);
    std::cerr
        << "[qwen_image_cuda] mlx_qwen_image_21_bhsd_pair_to_mxfp8_cuda unknown error"
        << std::endl;
    return false;
  }
}

bool mlx_qwen_image_21_swiglu_to_mxfp8_cuda(
    const mlx_array* gu_bf16_h,
    mlx_array** out_xq_u32,
    mlx_array** out_xs_swz_u8) {
  if (out_xq_u32) *out_xq_u32 = nullptr;
  if (out_xs_swz_u8) *out_xs_swz_u8 = nullptr;
  try {
    using namespace mlx::core;
    using namespace mlx::core::qwen_image_cuda_ops;
    if (!gu_bf16_h || !out_xq_u32 || !out_xs_swz_u8 ||
        out_xq_u32 == out_xs_swz_u8) {
      return false;
    }
    Stream s = default_stream(Device::cpu);
    if (!try_get_cuda_stream(s, /*require_sm80=*/true)) {
      return false;
    }
    const auto& gu = *reinterpret_cast<const array*>(gu_bf16_h);
    if (gu.dtype() != bfloat16 || gu.ndim() < 2) {
      return false;
    }
    const int64_t two_n = gu.shape(-1);
    if (two_n < 256 || (two_n % 256) != 0 || two_n > kMaxTileI32) {
      return false;
    }
    const int64_t N = two_n / 2;
    const int64_t M = static_cast<int64_t>(gu.size()) / two_n;
    const int64_t pad_m = pad_up(M, 128);
    const int64_t pad_ng = pad_up(N >> 5, 4);
    if (M < 1 || M > kMaxTileI32 || (pad_m / 128) > 65535 ||
        (pad_ng / 4) > 65535) {
      return false;
    }
    Shape xq_shape{static_cast<ShapeElem>(M), static_cast<ShapeElem>(N >> 2)};
    Shape xs_shape{
        static_cast<ShapeElem>(pad_m), static_cast<ShapeElem>(pad_ng)};
    auto outs = array::make_arrays(
        {std::move(xq_shape), std::move(xs_shape)}, {uint32, uint8},
        std::make_shared<Qi21SwigluToMxfp8Cuda>(s), {gu});
    *out_xq_u32 = reinterpret_cast<mlx_array*>(new array(std::move(outs[0])));
    *out_xs_swz_u8 =
        reinterpret_cast<mlx_array*>(new array(std::move(outs[1])));
    return true;
  } catch (const std::exception& e) {
    mlx::core::qwen_image_cuda_ops::cleanup_out(out_xq_u32);
    mlx::core::qwen_image_cuda_ops::cleanup_out(out_xs_swz_u8);
    std::cerr << "[qwen_image_cuda] mlx_qwen_image_21_swiglu_to_mxfp8_cuda error: "
              << e.what() << std::endl;
    return false;
  } catch (...) {
    mlx::core::qwen_image_cuda_ops::cleanup_out(out_xq_u32);
    mlx::core::qwen_image_cuda_ops::cleanup_out(out_xs_swz_u8);
    std::cerr
        << "[qwen_image_cuda] mlx_qwen_image_21_swiglu_to_mxfp8_cuda unknown error"
        << std::endl;
    return false;
  }
}

// ============================================================================
// Group 3 — DiT21 Split-KV FlashAttention & SageAttention2 C FFI Functions
// ============================================================================

bool mlx_qwen_image_21_cuda_sage2_supported() {
  try {
    using namespace mlx::core;
    using namespace mlx::core::qwen_image_cuda_ops;
    Stream s = default_stream(Device::cpu);
    if (!try_get_cuda_stream(s, /*require_sm80=*/true)) {
      return false;
    }
    return is_sm89_or_newer(cu::device(s.device));
  } catch (...) {
    return false;
  }
}

bool mlx_qwen_image_21_qkv_norm_rope_split_cuda(
    const mlx_array* qkv_h,
    const mlx_array* norm_q_w_h,
    const mlx_array* norm_k_w_h,
    const mlx_array* cos_h,
    const mlx_array* sin_h,
    int32_t num_heads,
    float eps,
    mlx_array** out_q,
    mlx_array** out_k,
    mlx_array** out_v) {
  if (out_q) *out_q = nullptr;
  if (out_k) *out_k = nullptr;
  if (out_v) *out_v = nullptr;
  try {
    using namespace mlx::core;
    using namespace mlx::core::qwen_image_cuda_ops;
    if (!qkv_h || !norm_q_w_h || !norm_k_w_h || !cos_h || !sin_h || !out_q ||
        !out_k || !out_v || !ptrs_distinct({out_q, out_k, out_v})) {
      return false;
    }
    Stream s = default_stream(Device::cpu);
    if (!try_get_cuda_stream(s)) {
      return false;
    }
    if (num_heads < 1 || !std::isfinite(eps) || eps < 0.0f) {
      return false;
    }
    const auto& qkv = *reinterpret_cast<const array*>(qkv_h);
    const auto& norm_q_w = *reinterpret_cast<const array*>(norm_q_w_h);
    const auto& norm_k_w = *reinterpret_cast<const array*>(norm_k_w_h);
    const auto& cos_arr = *reinterpret_cast<const array*>(cos_h);
    const auto& sin_arr = *reinterpret_cast<const array*>(sin_h);
    const Dtype dt = qkv.dtype();
    if (!is_supported_float_dtype(dt) || qkv.ndim() != 3) {
      return false;
    }
    const int64_t B = qkv.shape(0);
    const int64_t S = qkv.shape(1);
    const int64_t H = static_cast<int64_t>(num_heads);
    const int64_t qkv_cols = qkv.shape(2);
    if (B < 1 || B > 65535 || S < 1 || S > kMaxTileI32 || H > 65535LL * 4LL ||
        qkv_cols < 6 || (qkv_cols % (3LL * H)) != 0) {
      return false;
    }
    const int64_t D = qkv_cols / (3LL * H);
    bool cos_batched = false, sin_batched = false;
    if (D < 2 || (D & 1) != 0 || D > kMaxTileI32 || norm_q_w.dtype() != dt ||
        norm_q_w.ndim() != 1 || norm_q_w.shape(0) != D ||
        norm_k_w.dtype() != dt || norm_k_w.ndim() != 1 ||
        norm_k_w.shape(0) != D ||
        !validate_split_rope_table(cos_arr, B, S, D / 2, cos_batched) ||
        !validate_split_rope_table(sin_arr, B, S, D / 2, sin_batched) ||
        cos_batched != sin_batched) {
      return false;
    }
    Shape out_shape{static_cast<ShapeElem>(B), static_cast<ShapeElem>(H),
                    static_cast<ShapeElem>(S), static_cast<ShapeElem>(D)};
    auto outs = array::make_arrays(
        {out_shape, out_shape, out_shape}, {dt, dt, dt},
        std::make_shared<Qi21QkvNormRopeSplitCuda>(
            s, num_heads, static_cast<int32_t>(D), eps),
        {qkv, norm_q_w, norm_k_w, cos_arr, sin_arr});
    *out_q = reinterpret_cast<mlx_array*>(new array(std::move(outs[0])));
    *out_k = reinterpret_cast<mlx_array*>(new array(std::move(outs[1])));
    *out_v = reinterpret_cast<mlx_array*>(new array(std::move(outs[2])));
    return true;
  } catch (const std::exception& e) {
    mlx::core::qwen_image_cuda_ops::cleanup_out(out_q);
    mlx::core::qwen_image_cuda_ops::cleanup_out(out_k);
    mlx::core::qwen_image_cuda_ops::cleanup_out(out_v);
    std::cerr
        << "[qwen_image_cuda] mlx_qwen_image_21_qkv_norm_rope_split_cuda error: "
        << e.what() << std::endl;
    return false;
  } catch (...) {
    mlx::core::qwen_image_cuda_ops::cleanup_out(out_q);
    mlx::core::qwen_image_cuda_ops::cleanup_out(out_k);
    mlx::core::qwen_image_cuda_ops::cleanup_out(out_v);
    std::cerr
        << "[qwen_image_cuda] mlx_qwen_image_21_qkv_norm_rope_split_cuda unknown error"
        << std::endl;
    return false;
  }
}

bool mlx_qwen_image_21_qkv_norm_rope_sage_cuda(
    const mlx_array* qkv_h,
    const mlx_array* norm_q_w_h,
    const mlx_array* norm_k_w_h,
    const mlx_array* cos_h,
    const mlx_array* sin_h,
    int32_t num_heads,
    float eps,
    int32_t sage_mode,
    mlx_array** out_q_i8,
    mlx_array** out_q_sc,
    mlx_array** out_k_i8,
    mlx_array** out_k_sc,
    mlx_array** out_k_mean,
    mlx_array** out_v,
    mlx_array** out_v_sc_opt) {
  if (out_q_i8) *out_q_i8 = nullptr;
  if (out_q_sc) *out_q_sc = nullptr;
  if (out_k_i8) *out_k_i8 = nullptr;
  if (out_k_sc) *out_k_sc = nullptr;
  if (out_k_mean) *out_k_mean = nullptr;
  if (out_v) *out_v = nullptr;
  if (out_v_sc_opt) *out_v_sc_opt = nullptr;
  try {
    using namespace mlx::core;
    using namespace mlx::core::qwen_image_cuda_ops;
    if (!qkv_h || !norm_q_w_h || !norm_k_w_h || !cos_h || !sin_h ||
        (sage_mode != 1 && sage_mode != 2) || !out_q_i8 || !out_q_sc ||
        !out_k_i8 || !out_k_sc || !out_k_mean || !out_v ||
        (sage_mode == 2 && !out_v_sc_opt) ||
        !ptrs_distinct({out_q_i8, out_q_sc, out_k_i8, out_k_sc, out_k_mean,
                        out_v, out_v_sc_opt})) {
      return false;
    }
    Stream s = default_stream(Device::cpu);
    if (!try_get_cuda_stream(s, /*require_sm80=*/true)) {
      return false;
    }
    if (num_heads < 1 || !std::isfinite(eps) || eps < 0.0f) {
      return false;
    }
    const auto& qkv = *reinterpret_cast<const array*>(qkv_h);
    const auto& norm_q_w = *reinterpret_cast<const array*>(norm_q_w_h);
    const auto& norm_k_w = *reinterpret_cast<const array*>(norm_k_w_h);
    const auto& cos_arr = *reinterpret_cast<const array*>(cos_h);
    const auto& sin_arr = *reinterpret_cast<const array*>(sin_h);
    if (qkv.dtype() != bfloat16 || qkv.ndim() != 3) {
      return false;
    }
    const int64_t B = qkv.shape(0);
    const int64_t S = qkv.shape(1);
    const int64_t H = static_cast<int64_t>(num_heads);
    bool cos_batched = false, sin_batched = false;
    if (B < 1 || B > 65535 || S < 1 || S > kMaxTileI32 || H > 65535 ||
        qkv.shape(2) != 3LL * H * 128LL || norm_q_w.dtype() != bfloat16 ||
        norm_q_w.ndim() != 1 || norm_q_w.shape(0) != 128 ||
        norm_k_w.dtype() != bfloat16 || norm_k_w.ndim() != 1 ||
        norm_k_w.shape(0) != 128 ||
        !validate_split_rope_table(cos_arr, B, S, 64, cos_batched) ||
        !validate_split_rope_table(sin_arr, B, S, 64, sin_batched) ||
        cos_batched != sin_batched) {
      return false;
    }
    const int64_t S_pad = pad_up(S, (sage_mode == 2) ? 128 : 64);
    auto prim =
        std::make_shared<Qi21QkvNormRopeSageCuda>(s, num_heads, eps, sage_mode);
    std::vector<Shape> shapes{
        Shape{static_cast<ShapeElem>(B), static_cast<ShapeElem>(H),
              static_cast<ShapeElem>(S), 128},
        Shape{static_cast<ShapeElem>(B), static_cast<ShapeElem>(H),
              static_cast<ShapeElem>((S + 15) / 16)},
        Shape{static_cast<ShapeElem>(B), static_cast<ShapeElem>(H),
              static_cast<ShapeElem>(S_pad), 128},
        Shape{static_cast<ShapeElem>(B), static_cast<ShapeElem>(H),
              static_cast<ShapeElem>(S_pad / 64)},
        Shape{static_cast<ShapeElem>(B), static_cast<ShapeElem>(H), 128},
    };
    std::vector<Dtype> dtypes{int8, float32, int8, float32, float32};
    if (sage_mode == 2) {
      shapes.push_back(Shape{static_cast<ShapeElem>(B),
                             static_cast<ShapeElem>(H), 128,
                             static_cast<ShapeElem>(S_pad)});
      shapes.push_back(Shape{static_cast<ShapeElem>(B),
                             static_cast<ShapeElem>(H), 128});
      dtypes.push_back(uint8);
      dtypes.push_back(float32);
    } else {
      shapes.push_back(Shape{static_cast<ShapeElem>(B),
                             static_cast<ShapeElem>(H),
                             static_cast<ShapeElem>(S), 128});
      dtypes.push_back(bfloat16);
    }
    auto outs = array::make_arrays(
        std::move(shapes), std::move(dtypes), std::move(prim),
        {qkv, norm_q_w, norm_k_w, cos_arr, sin_arr});
    *out_q_i8 = reinterpret_cast<mlx_array*>(new array(std::move(outs[0])));
    *out_q_sc = reinterpret_cast<mlx_array*>(new array(std::move(outs[1])));
    *out_k_i8 = reinterpret_cast<mlx_array*>(new array(std::move(outs[2])));
    *out_k_sc = reinterpret_cast<mlx_array*>(new array(std::move(outs[3])));
    *out_k_mean = reinterpret_cast<mlx_array*>(new array(std::move(outs[4])));
    *out_v = reinterpret_cast<mlx_array*>(new array(std::move(outs[5])));
    if (sage_mode == 2) {
      *out_v_sc_opt =
          reinterpret_cast<mlx_array*>(new array(std::move(outs[6])));
    }
    return true;
  } catch (const std::exception& e) {
    mlx::core::qwen_image_cuda_ops::cleanup_out(out_q_i8);
    mlx::core::qwen_image_cuda_ops::cleanup_out(out_q_sc);
    mlx::core::qwen_image_cuda_ops::cleanup_out(out_k_i8);
    mlx::core::qwen_image_cuda_ops::cleanup_out(out_k_sc);
    mlx::core::qwen_image_cuda_ops::cleanup_out(out_k_mean);
    mlx::core::qwen_image_cuda_ops::cleanup_out(out_v);
    mlx::core::qwen_image_cuda_ops::cleanup_out(out_v_sc_opt);
    std::cerr
        << "[qwen_image_cuda] mlx_qwen_image_21_qkv_norm_rope_sage_cuda error: "
        << e.what() << std::endl;
    return false;
  } catch (...) {
    mlx::core::qwen_image_cuda_ops::cleanup_out(out_q_i8);
    mlx::core::qwen_image_cuda_ops::cleanup_out(out_q_sc);
    mlx::core::qwen_image_cuda_ops::cleanup_out(out_k_i8);
    mlx::core::qwen_image_cuda_ops::cleanup_out(out_k_sc);
    mlx::core::qwen_image_cuda_ops::cleanup_out(out_k_mean);
    mlx::core::qwen_image_cuda_ops::cleanup_out(out_v);
    mlx::core::qwen_image_cuda_ops::cleanup_out(out_v_sc_opt);
    std::cerr
        << "[qwen_image_cuda] mlx_qwen_image_21_qkv_norm_rope_sage_cuda unknown error"
        << std::endl;
    return false;
  }
}

bool mlx_qwen_image_21_kv_prefix_to_sage_cuda(
    const mlx_array* prefix_k_h,
    const mlx_array* prefix_v_h,
    int32_t sage_mode,
    mlx_array** out_k_i8,
    mlx_array** out_k_sc,
    mlx_array** out_k_mean,
    mlx_array** out_v,
    mlx_array** out_v_sc_opt) {
  if (out_k_i8) *out_k_i8 = nullptr;
  if (out_k_sc) *out_k_sc = nullptr;
  if (out_k_mean) *out_k_mean = nullptr;
  if (out_v) *out_v = nullptr;
  if (out_v_sc_opt) *out_v_sc_opt = nullptr;
  try {
    using namespace mlx::core;
    using namespace mlx::core::qwen_image_cuda_ops;
    if (!prefix_k_h || !prefix_v_h || (sage_mode != 1 && sage_mode != 2) ||
        !out_k_i8 || !out_k_sc || !out_k_mean ||
        (sage_mode == 2 && (!out_v || !out_v_sc_opt)) ||
        !ptrs_distinct({out_k_i8, out_k_sc, out_k_mean, out_v, out_v_sc_opt})) {
      return false;
    }
    Stream s = default_stream(Device::cpu);
    if (!try_get_cuda_stream(s, /*require_sm80=*/true)) {
      return false;
    }
    const auto& pk = *reinterpret_cast<const array*>(prefix_k_h);
    const auto& pv = *reinterpret_cast<const array*>(prefix_v_h);
    if (pk.dtype() != bfloat16 || pv.dtype() != bfloat16 || pk.ndim() != 4 ||
        pv.ndim() != 4 || pk.shape() != pv.shape() || pk.shape(0) != 1 ||
        pk.shape(3) != 128) {
      return false;
    }
    const int64_t H = pk.shape(1);
    const int64_t S_pre = pk.shape(2);
    if (H < 1 || H > kMaxTileI32 || S_pre < 1 || S_pre > kMaxTileI32) {
      return false;
    }
    const int64_t S_pad = pad_up(S_pre, (sage_mode == 2) ? 128 : 64);
    auto prim = std::make_shared<Qi21KvPrefixToSageCuda>(s, sage_mode);
    if (sage_mode == 2) {
      auto outs = array::make_arrays(
          {Shape{1, static_cast<ShapeElem>(H), static_cast<ShapeElem>(S_pad),
                 128},
           Shape{1, static_cast<ShapeElem>(H),
                 static_cast<ShapeElem>(S_pad / 64)},
           Shape{1, static_cast<ShapeElem>(H), 128},
           Shape{1, static_cast<ShapeElem>(H), 128,
                 static_cast<ShapeElem>(S_pad)},
           Shape{1, static_cast<ShapeElem>(H), 128}},
          {int8, float32, float32, uint8, float32}, std::move(prim), {pk, pv});
      *out_k_i8 = reinterpret_cast<mlx_array*>(new array(std::move(outs[0])));
      *out_k_sc = reinterpret_cast<mlx_array*>(new array(std::move(outs[1])));
      *out_k_mean = reinterpret_cast<mlx_array*>(new array(std::move(outs[2])));
      *out_v = reinterpret_cast<mlx_array*>(new array(std::move(outs[3])));
      *out_v_sc_opt =
          reinterpret_cast<mlx_array*>(new array(std::move(outs[4])));
      return true;
    }
    auto outs = array::make_arrays(
        {Shape{1, static_cast<ShapeElem>(H), static_cast<ShapeElem>(S_pad),
               128},
         Shape{1, static_cast<ShapeElem>(H),
               static_cast<ShapeElem>(S_pad / 64)},
         Shape{1, static_cast<ShapeElem>(H), 128}},
        {int8, float32, float32}, std::move(prim), {pk});
    *out_k_i8 = reinterpret_cast<mlx_array*>(new array(std::move(outs[0])));
    *out_k_sc = reinterpret_cast<mlx_array*>(new array(std::move(outs[1])));
    *out_k_mean = reinterpret_cast<mlx_array*>(new array(std::move(outs[2])));
    if (out_v) {
      *out_v = reinterpret_cast<mlx_array*>(new array(pv));
    }
    return true;
  } catch (const std::exception& e) {
    mlx::core::qwen_image_cuda_ops::cleanup_out(out_k_i8);
    mlx::core::qwen_image_cuda_ops::cleanup_out(out_k_sc);
    mlx::core::qwen_image_cuda_ops::cleanup_out(out_k_mean);
    mlx::core::qwen_image_cuda_ops::cleanup_out(out_v);
    mlx::core::qwen_image_cuda_ops::cleanup_out(out_v_sc_opt);
    std::cerr
        << "[qwen_image_cuda] mlx_qwen_image_21_kv_prefix_to_sage_cuda error: "
        << e.what() << std::endl;
    return false;
  } catch (...) {
    mlx::core::qwen_image_cuda_ops::cleanup_out(out_k_i8);
    mlx::core::qwen_image_cuda_ops::cleanup_out(out_k_sc);
    mlx::core::qwen_image_cuda_ops::cleanup_out(out_k_mean);
    mlx::core::qwen_image_cuda_ops::cleanup_out(out_v);
    mlx::core::qwen_image_cuda_ops::cleanup_out(out_v_sc_opt);
    std::cerr
        << "[qwen_image_cuda] mlx_qwen_image_21_kv_prefix_to_sage_cuda unknown error"
        << std::endl;
    return false;
  }
}

bool mlx_qwen_image_21_dit_sdpa_bf16_cuda(
    const mlx_array* q_h,
    const mlx_array* cur_k_h,
    const mlx_array* cur_v_h,
    const mlx_array* pre_k0_opt,
    const mlx_array* pre_v0_opt,
    const mlx_array* pre_k1_opt,
    const mlx_array* pre_v1_opt,
    float scale,
    int32_t out_mode,
    mlx_array** out_a,
    mlx_array** out_b_opt) {
  if (out_a) *out_a = nullptr;
  if (out_b_opt) *out_b_opt = nullptr;
  try {
    using namespace mlx::core;
    using namespace mlx::core::qwen_image_cuda_ops;
    if (!q_h || !cur_k_h || !cur_v_h || !std::isfinite(scale) ||
        out_mode < 0 || out_mode > 2 || !out_a ||
        (out_mode != 0 && (!out_b_opt || out_a == out_b_opt))) {
      return false;
    }
    if ((pre_k0_opt != nullptr) != (pre_v0_opt != nullptr) ||
        (pre_k1_opt != nullptr) != (pre_v1_opt != nullptr)) {
      return false;
    }
    Stream s = default_stream(Device::cpu);
    if (!try_get_cuda_stream(s, /*require_sm80=*/true)) {
      return false;
    }
    const auto& q = *reinterpret_cast<const array*>(q_h);
    const auto& cur_k = *reinterpret_cast<const array*>(cur_k_h);
    const auto& cur_v = *reinterpret_cast<const array*>(cur_v_h);
    if (q.dtype() != bfloat16 || cur_k.dtype() != bfloat16 ||
        cur_v.dtype() != bfloat16 || q.ndim() != 4 ||
        cur_k.shape() != q.shape() || cur_v.shape() != q.shape() ||
        q.shape(3) != 128) {
      return false;
    }
    const int64_t B = q.shape(0);
    const int64_t H = q.shape(1);
    const int64_t S_q = q.shape(2);
    if (B < 1 || B > 65535 || H < 1 || H > 65535 || S_q < 1 ||
        S_q > kMaxTileI32) {
      return false;
    }
    const bool has_pre0 = (pre_k0_opt != nullptr);
    const bool has_pre1 = (pre_k1_opt != nullptr);
    if ((has_pre0 || has_pre1) && B > 2) {
      return false;
    }
    if (has_pre1 && B != 2) {
      return false;
    }

    std::vector<array> in_arrs;
    in_arrs.reserve(7u);
    in_arrs.push_back(q);
    in_arrs.push_back(cur_k);
    in_arrs.push_back(cur_v);
    if (has_pre0) {
      const auto& pk0 = *reinterpret_cast<const array*>(pre_k0_opt);
      const auto& pv0 = *reinterpret_cast<const array*>(pre_v0_opt);
      if (pk0.dtype() != bfloat16 || pv0.dtype() != bfloat16 || pk0.ndim() != 4 ||
          pv0.ndim() != 4 || pk0.shape() != pv0.shape() || pk0.shape(0) != 1 ||
          pk0.shape(1) != H || pk0.shape(3) != 128 || pk0.shape(2) < 0 ||
          pk0.shape(2) > kMaxTileI32) {
        return false;
      }
      in_arrs.push_back(pk0);
      in_arrs.push_back(pv0);
    }
    if (has_pre1) {
      const auto& pk1 = *reinterpret_cast<const array*>(pre_k1_opt);
      const auto& pv1 = *reinterpret_cast<const array*>(pre_v1_opt);
      if (pk1.dtype() != bfloat16 || pv1.dtype() != bfloat16 || pk1.ndim() != 4 ||
          pv1.ndim() != 4 || pk1.shape() != pv1.shape() || pk1.shape(0) != 1 ||
          pk1.shape(1) != H || pk1.shape(3) != 128 || pk1.shape(2) < 0 ||
          pk1.shape(2) > kMaxTileI32) {
        return false;
      }
      in_arrs.push_back(pk1);
      in_arrs.push_back(pv1);
    }

    auto prim = std::make_shared<Qi21DitSdpaBf16Cuda>(
        s, scale, out_mode, has_pre0, has_pre1);
    if (out_mode == 0) {
      auto outs = array::make_arrays(
          {q.shape()}, {bfloat16}, std::move(prim), std::move(in_arrs));
      *out_a = reinterpret_cast<mlx_array*>(new array(std::move(outs[0])));
      return true;
    }
    const int64_t M = B * S_q;
    if (M > kMaxTileI32 || H > kMaxI32 / 128) {
      return false;
    }
    if (out_mode == 1) {
      auto outs = array::make_arrays(
          {Shape{static_cast<ShapeElem>(M), static_cast<ShapeElem>(H * 128)},
           Shape{static_cast<ShapeElem>(M), static_cast<ShapeElem>(H * 2)}},
          {int8, float32}, std::move(prim), std::move(in_arrs));
      *out_a = reinterpret_cast<mlx_array*>(new array(std::move(outs[0])));
      *out_b_opt = reinterpret_cast<mlx_array*>(new array(std::move(outs[1])));
      return true;
    }
    auto outs = array::make_arrays(
        {Shape{static_cast<ShapeElem>(M), static_cast<ShapeElem>(H * 32)},
         Shape{static_cast<ShapeElem>(pad_up(M, 128)),
               static_cast<ShapeElem>(H * 4)}},
        {uint32, uint8}, std::move(prim), std::move(in_arrs));
    *out_a = reinterpret_cast<mlx_array*>(new array(std::move(outs[0])));
    *out_b_opt = reinterpret_cast<mlx_array*>(new array(std::move(outs[1])));
    return true;
  } catch (const std::exception& e) {
    mlx::core::qwen_image_cuda_ops::cleanup_out(out_a);
    mlx::core::qwen_image_cuda_ops::cleanup_out(out_b_opt);
    std::cerr << "[qwen_image_cuda] mlx_qwen_image_21_dit_sdpa_bf16_cuda error: "
              << e.what() << std::endl;
    return false;
  } catch (...) {
    mlx::core::qwen_image_cuda_ops::cleanup_out(out_a);
    mlx::core::qwen_image_cuda_ops::cleanup_out(out_b_opt);
    std::cerr
        << "[qwen_image_cuda] mlx_qwen_image_21_dit_sdpa_bf16_cuda unknown error"
        << std::endl;
    return false;
  }
}

bool mlx_qwen_image_21_dit_sdpa_sage_cuda(
    int32_t sage_mode,
    const mlx_array* q_i8_h,
    const mlx_array* q_sc_h,
    const mlx_array* cur_k_i8_h,
    const mlx_array* cur_k_sc_h,
    const mlx_array* cur_k_mean_opt,
    const mlx_array* cur_v_h,
    const mlx_array* cur_v_sc_opt,
    const mlx_array* pre_k0_i8_opt,
    const mlx_array* pre_k0_sc_opt,
    const mlx_array* pre_k0_mean_opt,
    const mlx_array* pre_v0_opt,
    const mlx_array* pre_v0_sc_opt,
    int64_t s_pre0,
    const mlx_array* pre_k1_i8_opt,
    const mlx_array* pre_k1_sc_opt,
    const mlx_array* pre_k1_mean_opt,
    const mlx_array* pre_v1_opt,
    const mlx_array* pre_v1_sc_opt,
    int64_t s_pre1,
    float scale,
    int32_t out_mode,
    mlx_array** out_a,
    mlx_array** out_b_opt) {
  if (out_a) *out_a = nullptr;
  if (out_b_opt) *out_b_opt = nullptr;
  try {
    using namespace mlx::core;
    using namespace mlx::core::qwen_image_cuda_ops;
    if ((sage_mode != 1 && sage_mode != 2) || !q_i8_h || !q_sc_h ||
        !cur_k_i8_h || !cur_k_sc_h || !cur_v_h ||
        (sage_mode == 2 && !cur_v_sc_opt) || s_pre0 < 0 || s_pre1 < 0 ||
        !std::isfinite(scale) || out_mode < 0 || out_mode > 2 || !out_a ||
        (out_mode != 0 && (!out_b_opt || out_a == out_b_opt))) {
      return false;
    }
    Stream s = default_stream(Device::cpu);
    if (!try_get_cuda_stream(s, /*require_sm80=*/true)) {
      return false;
    }
    const bool is_s2 = (sage_mode == 2);
    if (is_s2 && !is_sm89_or_newer(cu::device(s.device))) {
      return false;
    }
    const int64_t pad_align = is_s2 ? 128 : 64;

    const auto& q_i8 = *reinterpret_cast<const array*>(q_i8_h);
    const auto& q_sc = *reinterpret_cast<const array*>(q_sc_h);
    const auto& cur_k = *reinterpret_cast<const array*>(cur_k_i8_h);
    const auto& cur_k_sc = *reinterpret_cast<const array*>(cur_k_sc_h);
    const auto& cur_v = *reinterpret_cast<const array*>(cur_v_h);
    if (q_i8.dtype() != int8 || q_i8.ndim() != 4 || q_i8.shape(3) != 128) {
      return false;
    }
    const int64_t B = q_i8.shape(0);
    const int64_t H = q_i8.shape(1);
    const int64_t S_q = q_i8.shape(2);
    if (B < 1 || B > 65535 || H < 1 || H > 65535 || S_q < 1 ||
        S_q > kMaxTileI32) {
      return false;
    }
    if (q_sc.dtype() != float32 || q_sc.ndim() != 3 || q_sc.shape(0) != B ||
        q_sc.shape(1) != H || q_sc.shape(2) != (S_q + 15) / 16 ||
        cur_k.dtype() != int8 || cur_k.ndim() != 4 || cur_k.shape(0) != B ||
        cur_k.shape(1) != H || cur_k.shape(3) != 128) {
      return false;
    }
    const int64_t S_cur_pad = cur_k.shape(2);
    if (S_cur_pad < S_q || (S_cur_pad % pad_align) != 0 ||
        S_cur_pad > kMaxI32 || cur_k_sc.dtype() != float32 ||
        cur_k_sc.ndim() != 3 || cur_k_sc.shape(0) != B ||
        cur_k_sc.shape(1) != H || cur_k_sc.shape(2) != S_cur_pad / 64) {
      return false;
    }

    uint32_t opt_flags = 0u;
    std::vector<array> in_arrs;
    in_arrs.reserve(17u);
    in_arrs.push_back(q_i8);
    in_arrs.push_back(q_sc);
    in_arrs.push_back(cur_k);
    in_arrs.push_back(cur_k_sc);
    in_arrs.push_back(cur_v);
    if (is_s2) {
      const auto& cur_v_sc = *reinterpret_cast<const array*>(cur_v_sc_opt);
      if (cur_v.dtype() != uint8 || cur_v.ndim() != 4 || cur_v.shape(0) != B ||
          cur_v.shape(1) != H || cur_v.shape(2) != 128 ||
          cur_v.shape(3) != S_cur_pad || cur_v_sc.dtype() != float32 ||
          cur_v_sc.ndim() != 3 || cur_v_sc.shape(0) != B ||
          cur_v_sc.shape(1) != H || cur_v_sc.shape(2) != 128) {
        return false;
      }
      in_arrs.push_back(cur_v_sc);
    } else if (
        cur_v.dtype() != bfloat16 || cur_v.ndim() != 4 || cur_v.shape(0) != B ||
        cur_v.shape(1) != H || cur_v.shape(2) != S_q || cur_v.shape(3) != 128) {
      return false;
    }
    if (cur_k_mean_opt) {
      const auto& cm = *reinterpret_cast<const array*>(cur_k_mean_opt);
      if (cm.dtype() != float32 || cm.ndim() != 3 || cm.shape(0) != B ||
          cm.shape(1) != H || cm.shape(2) != 128) {
        return false;
      }
      opt_flags |= Qi21DitSdpaSageCuda::kHasCurKMean;
      in_arrs.push_back(cm);
    }

    auto append_prefix = [&](int64_t s_pre,
                             const mlx_array* pk_h,
                             const mlx_array* pks_h,
                             const mlx_array* pm_h,
                             const mlx_array* pv_h,
                             const mlx_array* pvs_h,
                             uint32_t flag_pre,
                             uint32_t flag_mean) -> bool {
      if (s_pre == 0) {
        return true;
      }
      if (s_pre > kMaxTileI32 || !pk_h || !pks_h || !pv_h ||
          (is_s2 && !pvs_h)) {
        return false;
      }
      const auto& pk = *reinterpret_cast<const array*>(pk_h);
      const auto& pks = *reinterpret_cast<const array*>(pks_h);
      const auto& pv = *reinterpret_cast<const array*>(pv_h);
      if (pk.dtype() != int8 || pk.ndim() != 4 || pk.shape(0) != 1 ||
          pk.shape(1) != H || pk.shape(3) != 128) {
        return false;
      }
      const int64_t sp_pad = pk.shape(2);
      const bool pad_bad = is_s2 ? (sp_pad != pad_up(s_pre, pad_align))
                                 : (sp_pad < s_pre || (sp_pad % pad_align) != 0);
      if (pad_bad || sp_pad > kMaxI32 ||
          pks.dtype() != float32 || pks.ndim() != 3 || pks.shape(0) != 1 ||
          pks.shape(1) != H || pks.shape(2) != sp_pad / 64) {
        return false;
      }
      in_arrs.push_back(pk);
      in_arrs.push_back(pks);
      in_arrs.push_back(pv);
      if (is_s2) {
        const auto& pvs = *reinterpret_cast<const array*>(pvs_h);
        if (pv.dtype() != uint8 || pv.ndim() != 4 || pv.shape(0) != 1 ||
            pv.shape(1) != H || pv.shape(2) != 128 || pv.shape(3) != sp_pad ||
            pvs.dtype() != float32 || pvs.ndim() != 3 || pvs.shape(0) != 1 ||
            pvs.shape(1) != H || pvs.shape(2) != 128) {
          return false;
        }
        in_arrs.push_back(pvs);
      } else if (
          pv.dtype() != bfloat16 || pv.ndim() != 4 || pv.shape(0) != 1 ||
          pv.shape(1) != H || pv.shape(2) != s_pre || pv.shape(3) != 128) {
        return false;
      }
      opt_flags |= flag_pre;
      if (pm_h) {
        const auto& pm = *reinterpret_cast<const array*>(pm_h);
        if (pm.dtype() != float32 || pm.ndim() != 3 || pm.shape(0) != 1 ||
            pm.shape(1) != H || pm.shape(2) != 128) {
          return false;
        }
        opt_flags |= flag_mean;
        in_arrs.push_back(pm);
      }
      return true;
    };

    if ((s_pre0 > 0 || s_pre1 > 0) && B > 2) {
      return false;
    }
    if (s_pre1 > 0 && B != 2) {
      return false;
    }
    if (!append_prefix(
            s_pre0, pre_k0_i8_opt, pre_k0_sc_opt, pre_k0_mean_opt, pre_v0_opt,
            pre_v0_sc_opt, Qi21DitSdpaSageCuda::kHasPre0,
            Qi21DitSdpaSageCuda::kHasPre0Mean) ||
        !append_prefix(
            s_pre1, pre_k1_i8_opt, pre_k1_sc_opt, pre_k1_mean_opt, pre_v1_opt,
            pre_v1_sc_opt, Qi21DitSdpaSageCuda::kHasPre1,
            Qi21DitSdpaSageCuda::kHasPre1Mean)) {
      return false;
    }

    auto prim = std::make_shared<Qi21DitSdpaSageCuda>(
        s, sage_mode, out_mode, s_pre0, s_pre1, scale, opt_flags);
    if (out_mode == 0) {
      auto outs = array::make_arrays(
          {Shape{static_cast<ShapeElem>(B), static_cast<ShapeElem>(H),
                 static_cast<ShapeElem>(S_q), 128}},
          {bfloat16}, std::move(prim), std::move(in_arrs));
      *out_a = reinterpret_cast<mlx_array*>(new array(std::move(outs[0])));
      return true;
    }
    const int64_t M = B * S_q;
    if (M > kMaxTileI32 || H > kMaxI32 / 128) {
      return false;
    }
    if (out_mode == 1) {
      auto outs = array::make_arrays(
          {Shape{static_cast<ShapeElem>(M), static_cast<ShapeElem>(H * 128)},
           Shape{static_cast<ShapeElem>(M), static_cast<ShapeElem>(H * 2)}},
          {int8, float32}, std::move(prim), std::move(in_arrs));
      *out_a = reinterpret_cast<mlx_array*>(new array(std::move(outs[0])));
      *out_b_opt = reinterpret_cast<mlx_array*>(new array(std::move(outs[1])));
      return true;
    }
    auto outs = array::make_arrays(
        {Shape{static_cast<ShapeElem>(M), static_cast<ShapeElem>(H * 32)},
         Shape{static_cast<ShapeElem>(pad_up(M, 128)),
               static_cast<ShapeElem>(H * 4)}},
        {uint32, uint8}, std::move(prim), std::move(in_arrs));
    *out_a = reinterpret_cast<mlx_array*>(new array(std::move(outs[0])));
    *out_b_opt = reinterpret_cast<mlx_array*>(new array(std::move(outs[1])));
    return true;
  } catch (const std::exception& e) {
    mlx::core::qwen_image_cuda_ops::cleanup_out(out_a);
    mlx::core::qwen_image_cuda_ops::cleanup_out(out_b_opt);
    std::cerr << "[qwen_image_cuda] mlx_qwen_image_21_dit_sdpa_sage_cuda error: "
              << e.what() << std::endl;
    return false;
  } catch (...) {
    mlx::core::qwen_image_cuda_ops::cleanup_out(out_a);
    mlx::core::qwen_image_cuda_ops::cleanup_out(out_b_opt);
    std::cerr
        << "[qwen_image_cuda] mlx_qwen_image_21_dit_sdpa_sage_cuda unknown error"
        << std::endl;
    return false;
  }
}

// ============================================================================
// Group 4 — Custom CUDA VAE BF16 NHWC Conv2d C FFI Functions
// ============================================================================

mlx_array* mlx_qwen_image_vae_conv2d_3x3_cuda(
    const mlx_array* x_h,
    const mlx_array* w_h,
    const mlx_array* bias_opt,
    const mlx_array* residual_opt) {
  try {
    using namespace mlx::core;
    using namespace mlx::core::qwen_image_cuda_ops;
    if (!x_h || !w_h) {
      return nullptr;
    }
    Stream s = default_stream(Device::cpu);
    if (!try_get_cuda_stream(s, /*require_sm80=*/true)) {
      return nullptr;
    }
    const auto& x = *reinterpret_cast<const array*>(x_h);
    const auto& w = *reinterpret_cast<const array*>(w_h);
    if (x.dtype() != bfloat16 || w.dtype() != bfloat16 || x.ndim() != 4 ||
        w.ndim() != 4) {
      return nullptr;
    }
    const int64_t B = x.shape(0);
    const int64_t H = x.shape(1);
    const int64_t W = x.shape(2);
    const int64_t C_in = x.shape(3);
    const int64_t C_out = w.shape(0);
    if (B < 1 || B > 65535 || H < 1 || W < 1 || H > kMaxTileI32 ||
        W > kMaxTileI32 || C_in < 16 || (C_in % 16) != 0 ||
        C_in > kMaxTileI32 || C_out < 16 || (C_out % 16) != 0 ||
        C_out > kMaxTileI32 || w.shape(1) != 3 || w.shape(2) != 3 ||
        w.shape(3) != C_in) {
      return nullptr;
    }
    const int64_t gy = (W + 31) / 32;
    const int64_t n_bh = (H + 3) / 4;
    if (gy > 65535 || n_bh > 65535 / B) {
      return nullptr;
    }
    const bool has_bias = (bias_opt != nullptr);
    const bool has_res = (residual_opt != nullptr);
    std::vector<array> in_arrs;
    in_arrs.reserve(4u);
    in_arrs.push_back(x);
    in_arrs.push_back(w);
    if (has_bias) {
      const auto& b = *reinterpret_cast<const array*>(bias_opt);
      if (b.dtype() != bfloat16 || b.ndim() < 1 || b.shape(-1) != C_out ||
          b.size() != static_cast<size_t>(C_out)) {
        return nullptr;
      }
      in_arrs.push_back(b);
    }
    if (has_res) {
      const auto& r = *reinterpret_cast<const array*>(residual_opt);
      if (r.dtype() != bfloat16 || r.ndim() != 4 || r.shape(0) != B ||
          r.shape(1) != H || r.shape(2) != W || r.shape(3) != C_out) {
        return nullptr;
      }
      in_arrs.push_back(r);
    }
    Shape out_shape{static_cast<ShapeElem>(B), static_cast<ShapeElem>(H),
                    static_cast<ShapeElem>(W), static_cast<ShapeElem>(C_out)};
    auto res = array(
        std::move(out_shape), bfloat16,
        std::make_shared<Qi21VaeConv2d3x3Cuda>(s, has_bias, has_res),
        std::move(in_arrs));
    return reinterpret_cast<mlx_array*>(new array(std::move(res)));
  } catch (const std::exception& e) {
    std::cerr << "[qwen_image_cuda] mlx_qwen_image_vae_conv2d_3x3_cuda error: "
              << e.what() << std::endl;
    return nullptr;
  } catch (...) {
    std::cerr
        << "[qwen_image_cuda] mlx_qwen_image_vae_conv2d_3x3_cuda unknown error"
        << std::endl;
    return nullptr;
  }
}

mlx_array* mlx_qwen_image_vae_upsample2x_conv2d_3x3_cuda(
    const mlx_array* x_h,
    const mlx_array* w_h,
    const mlx_array* bias_opt) {
  try {
    using namespace mlx::core;
    using namespace mlx::core::qwen_image_cuda_ops;
    if (!x_h || !w_h) {
      return nullptr;
    }
    Stream s = default_stream(Device::cpu);
    if (!try_get_cuda_stream(s, /*require_sm80=*/true)) {
      return nullptr;
    }
    const auto& x = *reinterpret_cast<const array*>(x_h);
    const auto& w = *reinterpret_cast<const array*>(w_h);
    if (x.dtype() != bfloat16 || w.dtype() != bfloat16 || x.ndim() != 4 ||
        w.ndim() != 4) {
      return nullptr;
    }
    const int64_t B = x.shape(0);
    const int64_t H = x.shape(1);
    const int64_t W = x.shape(2);
    const int64_t C_in = x.shape(3);
    const int64_t C_out = w.shape(0);
    if (B < 1 || B > 65535 || H < 1 || W < 1 || H > kMaxTileI32 / 2 ||
        W > kMaxTileI32 / 2 || C_in < 16 || (C_in % 16) != 0 ||
        C_in > kMaxTileI32 || C_out < 16 || (C_out % 16) != 0 ||
        C_out > kMaxTileI32 || w.shape(1) != 3 || w.shape(2) != 3 ||
        w.shape(3) != C_in) {
      return nullptr;
    }
    const int64_t gy = (W + 15) / 16;
    const int64_t n_bh = (H + 3) / 4;
    if (gy > 65535 || n_bh > 65535 / B) {
      return nullptr;
    }
    const bool has_bias = (bias_opt != nullptr);
    std::vector<array> in_arrs;
    in_arrs.reserve(3u);
    in_arrs.push_back(x);
    in_arrs.push_back(w);
    if (has_bias) {
      const auto& b = *reinterpret_cast<const array*>(bias_opt);
      if (b.dtype() != bfloat16 || b.ndim() < 1 || b.shape(-1) != C_out ||
          b.size() != static_cast<size_t>(C_out)) {
        return nullptr;
      }
      in_arrs.push_back(b);
    }
    Shape out_shape{static_cast<ShapeElem>(B), static_cast<ShapeElem>(H * 2),
                    static_cast<ShapeElem>(W * 2),
                    static_cast<ShapeElem>(C_out)};
    auto res = array(
        std::move(out_shape), bfloat16,
        std::make_shared<Qi21VaeUpsample2xConv2d3x3Cuda>(s, has_bias),
        std::move(in_arrs));
    return reinterpret_cast<mlx_array*>(new array(std::move(res)));
  } catch (const std::exception& e) {
    std::cerr
        << "[qwen_image_cuda] mlx_qwen_image_vae_upsample2x_conv2d_3x3_cuda error: "
        << e.what() << std::endl;
    return nullptr;
  } catch (...) {
    std::cerr
        << "[qwen_image_cuda] mlx_qwen_image_vae_upsample2x_conv2d_3x3_cuda unknown error"
        << std::endl;
    return nullptr;
  }
}

mlx_array* mlx_qwen_image_vae_conv2d_3x3_small_out_cuda(
    const mlx_array* x_h,
    const mlx_array* w_h,
    const mlx_array* bias_opt,
    bool clamp_unit) {
  try {
    using namespace mlx::core;
    using namespace mlx::core::qwen_image_cuda_ops;
    if (!x_h || !w_h) {
      return nullptr;
    }
    Stream s = default_stream(Device::cpu);
    if (!try_get_cuda_stream(s, /*require_sm80=*/true)) {
      return nullptr;
    }
    const auto& x = *reinterpret_cast<const array*>(x_h);
    const auto& w = *reinterpret_cast<const array*>(w_h);
    if (x.dtype() != bfloat16 || w.dtype() != bfloat16 || x.ndim() != 4 ||
        w.ndim() != 4) {
      return nullptr;
    }
    const int64_t B = x.shape(0);
    const int64_t H = x.shape(1);
    const int64_t W = x.shape(2);
    const int64_t C_in = x.shape(3);
    const int64_t C_out = w.shape(0);
    if (B < 1 || B > 65535 || H < 1 || W < 1 || H > kMaxTileI32 ||
        W > kMaxTileI32 || C_in < 8 || (C_in % 8) != 0 || C_in > kMaxTileI32 ||
        C_out < 1 || C_out > 16 || w.shape(1) != 3 || w.shape(2) != 3 ||
        w.shape(3) != C_in) {
      return nullptr;
    }
    if ((H + 7) / 8 > 65535) {
      return nullptr;
    }
    const bool has_bias = (bias_opt != nullptr);
    std::vector<array> in_arrs;
    in_arrs.reserve(3u);
    in_arrs.push_back(x);
    in_arrs.push_back(w);
    if (has_bias) {
      const auto& b = *reinterpret_cast<const array*>(bias_opt);
      if (b.dtype() != bfloat16 || b.ndim() < 1 || b.shape(-1) != C_out ||
          b.size() != static_cast<size_t>(C_out)) {
        return nullptr;
      }
      in_arrs.push_back(b);
    }
    Shape out_shape{static_cast<ShapeElem>(B), static_cast<ShapeElem>(H),
                    static_cast<ShapeElem>(W), static_cast<ShapeElem>(C_out)};
    auto res = array(
        std::move(out_shape), bfloat16,
        std::make_shared<Qi21VaeConv2d3x3SmallOutCuda>(s, has_bias, clamp_unit),
        std::move(in_arrs));
    return reinterpret_cast<mlx_array*>(new array(std::move(res)));
  } catch (const std::exception& e) {
    std::cerr
        << "[qwen_image_cuda] mlx_qwen_image_vae_conv2d_3x3_small_out_cuda error: "
        << e.what() << std::endl;
    return nullptr;
  } catch (...) {
    std::cerr
        << "[qwen_image_cuda] mlx_qwen_image_vae_conv2d_3x3_small_out_cuda unknown error"
        << std::endl;
    return nullptr;
  }
}

}  // extern "C"

#else  // !MLX_NODE_CUDA_ENABLED

// Stubs for the 6 CUDA-only FFI entry points on non-CUDA builds.
// All 15 shared `mlx_qwen_image_*` entry points are provided by
// `mlx_qwen_image_metal.cpp` whenever `!defined(MLX_NODE_CUDA_ENABLED)`.
extern "C" {

bool mlx_qwen_image_21_cuda_i8_chain_supported() {
  return false;
}

mlx_array* mlx_qwen_image_21_q8_prefill_cuda(
    const mlx_array* x,
    const mlx_array* w_u32,
    const mlx_array* scales_f16,
    bool use_int8) {
  (void)x;
  (void)w_u32;
  (void)scales_f16;
  (void)use_int8;
  return nullptr;
}

mlx_array* mlx_qwen_image_21_q8_prefill_int8_cuda(
    const mlx_array* xq,
    const mlx_array* x_sc,
    const mlx_array* w_u32,
    const mlx_array* scales_f16,
    int32_t out_ndim,
    const int32_t* out_shape) {
  (void)xq;
  (void)x_sc;
  (void)w_u32;
  (void)scales_f16;
  (void)out_ndim;
  (void)out_shape;
  return nullptr;
}

bool mlx_qwen_image_21_q8_prefill_int8_gate_up_swiglu_cuda(
    const mlx_array* xq,
    const mlx_array* x_sc,
    const mlx_array* w_gate,
    const mlx_array* ws_gate,
    const mlx_array* w_up,
    const mlx_array* ws_up,
    bool emit_i8,
    int32_t out_ndim,
    const int32_t* out_shape,
    mlx_array** out_xq,
    mlx_array** out_x_sc,
    mlx_array** out_bf16) {
  (void)xq;
  (void)x_sc;
  (void)w_gate;
  (void)ws_gate;
  (void)w_up;
  (void)ws_up;
  (void)emit_i8;
  (void)out_ndim;
  (void)out_shape;
  if (out_xq) *out_xq = nullptr;
  if (out_x_sc) *out_x_sc = nullptr;
  if (out_bf16) *out_bf16 = nullptr;
  return false;
}

mlx_array* mlx_qwen_image_21_q8_prefill_bf16_gate_up_swiglu_cuda(
    const mlx_array* x,
    const mlx_array* w_gate,
    const mlx_array* ws_gate,
    const mlx_array* w_up,
    const mlx_array* ws_up) {
  (void)x;
  (void)w_gate;
  (void)ws_gate;
  (void)w_up;
  (void)ws_up;
  return nullptr;
}

mlx_array* mlx_qwen_image_vae_sdpa_cuda(
    const mlx_array* q,
    const mlx_array* k,
    const mlx_array* v,
    float scale,
    bool out_bshd) {
  (void)q;
  (void)k;
  (void)v;
  (void)scale;
  (void)out_bshd;
  return nullptr;
}

mlx_array* mlx_qwen_image_21_q8_xor_sign_cuda(const mlx_array* w_u32) {
  (void)w_u32;
  return nullptr;
}

mlx_array* mlx_qwen_image_21_q8_prefill_int8_signed_cuda(
    const mlx_array* xq,
    const mlx_array* x_sc,
    const mlx_array* w_u32,
    const mlx_array* scales_f16,
    const int32_t* out_shape,
    int32_t out_ndim,
    bool w_is_signed) {
  (void)xq;
  (void)x_sc;
  (void)w_u32;
  (void)scales_f16;
  (void)out_shape;
  (void)out_ndim;
  (void)w_is_signed;
  return nullptr;
}

mlx_array* mlx_qwen_image_21_q8_prefill_int8_gated_add_cuda(
    const mlx_array* xq,
    const mlx_array* x_sc,
    const mlx_array* w_u32,
    const mlx_array* scales_f16,
    const mlx_array* residual,
    const mlx_array* tanh_gate_t,
    const mlx_array* tanh_gate_0_opt,
    int64_t prefix_len,
    int32_t seq_len,
    const int32_t* out_shape,
    int32_t out_ndim,
    bool w_is_signed) {
  (void)xq;
  (void)x_sc;
  (void)w_u32;
  (void)scales_f16;
  (void)residual;
  (void)tanh_gate_t;
  (void)tanh_gate_0_opt;
  (void)prefix_len;
  (void)seq_len;
  (void)out_shape;
  (void)out_ndim;
  (void)w_is_signed;
  return nullptr;
}

bool mlx_qwen_image_21_q8_prefill_int8_gate_up_swiglu_signed_cuda(
    const mlx_array* xq,
    const mlx_array* x_sc,
    const mlx_array* w_gate_u32,
    const mlx_array* scales_gate_f16,
    const mlx_array* w_up_u32,
    const mlx_array* scales_up_f16,
    bool emit_i8,
    bool w_is_signed,
    const int32_t* out_shape,
    int32_t out_ndim,
    mlx_array** out_a,
    mlx_array** out_b) {
  (void)xq;
  (void)x_sc;
  (void)w_gate_u32;
  (void)scales_gate_f16;
  (void)w_up_u32;
  (void)scales_up_f16;
  (void)emit_i8;
  (void)w_is_signed;
  (void)out_shape;
  (void)out_ndim;
  if (out_a) *out_a = nullptr;
  if (out_b) *out_b = nullptr;
  return false;
}

mlx_array* mlx_qwen_image_21_q8_prefill_bf16_gate_up_swiglu_signed_cuda(
    const mlx_array* x,
    const mlx_array* w_gate_u32,
    const mlx_array* scales_gate_f16,
    const mlx_array* w_up_u32,
    const mlx_array* scales_up_f16,
    bool w_is_signed) {
  (void)x;
  (void)w_gate_u32;
  (void)scales_gate_f16;
  (void)w_up_u32;
  (void)scales_up_f16;
  (void)w_is_signed;
  return nullptr;
}

bool mlx_qwen_image_21_cuda_mxfp8_supported() {
  return false;
}

bool mlx_qwen_image_21_q8_to_mxfp8_repack_cuda(
    const mlx_array* w_u32,
    const mlx_array* w_sc_f16,
    bool w_is_signed,
    mlx_array** out_w_u32,
    mlx_array** out_s_swz_u8) {
  (void)w_u32;
  (void)w_sc_f16;
  (void)w_is_signed;
  if (out_w_u32) *out_w_u32 = nullptr;
  if (out_s_swz_u8) *out_s_swz_u8 = nullptr;
  return false;
}

bool mlx_qwen_image_21_q8_pair_to_mxfp8_repack_cuda(
    const mlx_array* w0_u32,
    const mlx_array* w0_sc_f16,
    const mlx_array* w1_u32,
    const mlx_array* w1_sc_f16,
    bool w_is_signed,
    mlx_array** out_w_u32,
    mlx_array** out_s_swz_u8) {
  (void)w0_u32;
  (void)w0_sc_f16;
  (void)w1_u32;
  (void)w1_sc_f16;
  (void)w_is_signed;
  if (out_w_u32) *out_w_u32 = nullptr;
  if (out_s_swz_u8) *out_s_swz_u8 = nullptr;
  return false;
}

mlx_array* mlx_qwen_image_21_mxfp8_prefill_cuda(
    const mlx_array* x_q_u32,
    const mlx_array* x_s_swz_u8,
    const mlx_array* w_u32,
    const mlx_array* w_s_swz_u8,
    const int32_t* out_shape,
    int32_t out_ndim) {
  (void)x_q_u32;
  (void)x_s_swz_u8;
  (void)w_u32;
  (void)w_s_swz_u8;
  (void)out_shape;
  (void)out_ndim;
  return nullptr;
}

bool mlx_qwen_image_21_ln_mod_4096_mxfp8_precomputed_cuda(
    const mlx_array* x,
    const mlx_array* scale_t_plus_one,
    const mlx_array* scale_0_plus_one_opt,
    int64_t prefix_len,
    float eps,
    mlx_array** out_m_opt,
    mlx_array** out_xq_u32,
    mlx_array** out_xs_swz_u8) {
  (void)x;
  (void)scale_t_plus_one;
  (void)scale_0_plus_one_opt;
  (void)prefix_len;
  (void)eps;
  if (out_m_opt) *out_m_opt = nullptr;
  if (out_xq_u32) *out_xq_u32 = nullptr;
  if (out_xs_swz_u8) *out_xs_swz_u8 = nullptr;
  return false;
}

bool mlx_qwen_image_21_tanh_gated_add_ln_mod_4096_mxfp8_precomputed_cuda(
    const mlx_array* x,
    const mlx_array* delta,
    const mlx_array* tanh_gate_t,
    const mlx_array* tanh_gate_0_opt,
    const mlx_array* scale_t_plus_one,
    const mlx_array* scale_0_plus_one_opt,
    int64_t prefix_len,
    float eps,
    mlx_array** out_h_opt,
    mlx_array** out_m_opt,
    mlx_array** out_xq_u32,
    mlx_array** out_xs_swz_u8) {
  (void)x;
  (void)delta;
  (void)tanh_gate_t;
  (void)tanh_gate_0_opt;
  (void)scale_t_plus_one;
  (void)scale_0_plus_one_opt;
  (void)prefix_len;
  (void)eps;
  if (out_h_opt) *out_h_opt = nullptr;
  if (out_m_opt) *out_m_opt = nullptr;
  if (out_xq_u32) *out_xq_u32 = nullptr;
  if (out_xs_swz_u8) *out_xs_swz_u8 = nullptr;
  return false;
}

bool mlx_qwen_image_21_bhsd_to_mxfp8_cuda(
    const mlx_array* x,
    mlx_array** out_xq_u32,
    mlx_array** out_xs_swz_u8) {
  (void)x;
  if (out_xq_u32) *out_xq_u32 = nullptr;
  if (out_xs_swz_u8) *out_xs_swz_u8 = nullptr;
  return false;
}

bool mlx_qwen_image_21_bhsd_pair_to_mxfp8_cuda(
    const mlx_array* x0,
    const mlx_array* x1,
    mlx_array** out_xq_u32,
    mlx_array** out_xs_swz_u8) {
  (void)x0;
  (void)x1;
  if (out_xq_u32) *out_xq_u32 = nullptr;
  if (out_xs_swz_u8) *out_xs_swz_u8 = nullptr;
  return false;
}

bool mlx_qwen_image_21_swiglu_to_mxfp8_cuda(
    const mlx_array* gu_bf16,
    mlx_array** out_xq_u32,
    mlx_array** out_xs_swz_u8) {
  (void)gu_bf16;
  if (out_xq_u32) *out_xq_u32 = nullptr;
  if (out_xs_swz_u8) *out_xs_swz_u8 = nullptr;
  return false;
}

bool mlx_qwen_image_21_cuda_sage2_supported() {
  return false;
}

bool mlx_qwen_image_21_qkv_norm_rope_split_cuda(
    const mlx_array* qkv,
    const mlx_array* norm_q_w,
    const mlx_array* norm_k_w,
    const mlx_array* cos,
    const mlx_array* sin,
    int32_t num_heads,
    float eps,
    mlx_array** out_q,
    mlx_array** out_k,
    mlx_array** out_v) {
  (void)qkv;
  (void)norm_q_w;
  (void)norm_k_w;
  (void)cos;
  (void)sin;
  (void)num_heads;
  (void)eps;
  if (out_q) *out_q = nullptr;
  if (out_k) *out_k = nullptr;
  if (out_v) *out_v = nullptr;
  return false;
}

bool mlx_qwen_image_21_qkv_norm_rope_sage_cuda(
    const mlx_array* qkv,
    const mlx_array* norm_q_w,
    const mlx_array* norm_k_w,
    const mlx_array* cos,
    const mlx_array* sin,
    int32_t num_heads,
    float eps,
    int32_t sage_mode,
    mlx_array** out_q_i8,
    mlx_array** out_q_sc,
    mlx_array** out_k_i8,
    mlx_array** out_k_sc,
    mlx_array** out_k_mean,
    mlx_array** out_v,
    mlx_array** out_v_sc_opt) {
  (void)qkv;
  (void)norm_q_w;
  (void)norm_k_w;
  (void)cos;
  (void)sin;
  (void)num_heads;
  (void)eps;
  (void)sage_mode;
  if (out_q_i8) *out_q_i8 = nullptr;
  if (out_q_sc) *out_q_sc = nullptr;
  if (out_k_i8) *out_k_i8 = nullptr;
  if (out_k_sc) *out_k_sc = nullptr;
  if (out_k_mean) *out_k_mean = nullptr;
  if (out_v) *out_v = nullptr;
  if (out_v_sc_opt) *out_v_sc_opt = nullptr;
  return false;
}

bool mlx_qwen_image_21_kv_prefix_to_sage_cuda(
    const mlx_array* prefix_k,
    const mlx_array* prefix_v,
    int32_t sage_mode,
    mlx_array** out_k_i8,
    mlx_array** out_k_sc,
    mlx_array** out_k_mean,
    mlx_array** out_v,
    mlx_array** out_v_sc_opt) {
  (void)prefix_k;
  (void)prefix_v;
  (void)sage_mode;
  if (out_k_i8) *out_k_i8 = nullptr;
  if (out_k_sc) *out_k_sc = nullptr;
  if (out_k_mean) *out_k_mean = nullptr;
  if (out_v) *out_v = nullptr;
  if (out_v_sc_opt) *out_v_sc_opt = nullptr;
  return false;
}

bool mlx_qwen_image_21_dit_sdpa_bf16_cuda(
    const mlx_array* q,
    const mlx_array* cur_k,
    const mlx_array* cur_v,
    const mlx_array* pre_k0_opt,
    const mlx_array* pre_v0_opt,
    const mlx_array* pre_k1_opt,
    const mlx_array* pre_v1_opt,
    float scale,
    int32_t out_mode,
    mlx_array** out_a,
    mlx_array** out_b_opt) {
  (void)q;
  (void)cur_k;
  (void)cur_v;
  (void)pre_k0_opt;
  (void)pre_v0_opt;
  (void)pre_k1_opt;
  (void)pre_v1_opt;
  (void)scale;
  (void)out_mode;
  if (out_a) *out_a = nullptr;
  if (out_b_opt) *out_b_opt = nullptr;
  return false;
}

bool mlx_qwen_image_21_dit_sdpa_sage_cuda(
    int32_t sage_mode,
    const mlx_array* q_i8,
    const mlx_array* q_sc,
    const mlx_array* cur_k_i8,
    const mlx_array* cur_k_sc,
    const mlx_array* cur_k_mean_opt,
    const mlx_array* cur_v,
    const mlx_array* cur_v_sc_opt,
    const mlx_array* pre_k0_i8_opt,
    const mlx_array* pre_k0_sc_opt,
    const mlx_array* pre_k0_mean_opt,
    const mlx_array* pre_v0_opt,
    const mlx_array* pre_v0_sc_opt,
    int64_t s_pre0,
    const mlx_array* pre_k1_i8_opt,
    const mlx_array* pre_k1_sc_opt,
    const mlx_array* pre_k1_mean_opt,
    const mlx_array* pre_v1_opt,
    const mlx_array* pre_v1_sc_opt,
    int64_t s_pre1,
    float scale,
    int32_t out_mode,
    mlx_array** out_a,
    mlx_array** out_b_opt) {
  (void)sage_mode;
  (void)q_i8;
  (void)q_sc;
  (void)cur_k_i8;
  (void)cur_k_sc;
  (void)cur_k_mean_opt;
  (void)cur_v;
  (void)cur_v_sc_opt;
  (void)pre_k0_i8_opt;
  (void)pre_k0_sc_opt;
  (void)pre_k0_mean_opt;
  (void)pre_v0_opt;
  (void)pre_v0_sc_opt;
  (void)s_pre0;
  (void)pre_k1_i8_opt;
  (void)pre_k1_sc_opt;
  (void)pre_k1_mean_opt;
  (void)pre_v1_opt;
  (void)pre_v1_sc_opt;
  (void)s_pre1;
  (void)scale;
  (void)out_mode;
  if (out_a) *out_a = nullptr;
  if (out_b_opt) *out_b_opt = nullptr;
  return false;
}

mlx_array* mlx_qwen_image_vae_conv2d_3x3_cuda(
    const mlx_array* x,
    const mlx_array* w,
    const mlx_array* bias_opt,
    const mlx_array* residual_opt) {
  (void)x;
  (void)w;
  (void)bias_opt;
  (void)residual_opt;
  return nullptr;
}

mlx_array* mlx_qwen_image_vae_upsample2x_conv2d_3x3_cuda(
    const mlx_array* x,
    const mlx_array* w,
    const mlx_array* bias_opt) {
  (void)x;
  (void)w;
  (void)bias_opt;
  return nullptr;
}

mlx_array* mlx_qwen_image_vae_conv2d_3x3_small_out_cuda(
    const mlx_array* x,
    const mlx_array* w,
    const mlx_array* bias_opt,
    bool clamp_unit) {
  (void)x;
  (void)w;
  (void)bias_opt;
  (void)clamp_unit;
  return nullptr;
}

}  // extern "C"

#endif  // MLX_NODE_CUDA_ENABLED
