#include "mlx_common.h"
#include "mlx/primitives.h"
#include "mlx/backend/cpu/copy.h"
#ifdef MLX_NODE_GPU_ENABLED
#include "mlx/backend/gpu/copy.h"
#endif
#include <limits>
#include <memory>

namespace {
// AsType(copy=true) can donate its last input buffer and preserve the offset
// and oversized allocation of a slice. General copies always allocate tightly
// packed output storage, while retaining normal lazy stream ordering.
class IndependentCopy final : public mlx::core::Copy {
 public:
  explicit IndependentCopy(mlx::core::Stream stream) : Copy(stream) {}
  void eval_cpu(const std::vector<array>& inputs, array& out) override {
    mlx::core::copy_cpu(inputs[0], out, mlx::core::CopyType::General, stream());
  }
  void eval_gpu(const std::vector<array>& inputs, array& out) override {
#ifdef MLX_NODE_GPU_ENABLED
    mlx::core::copy_gpu(inputs[0], out, mlx::core::CopyType::General, stream());
#else
    throw std::runtime_error("IndependentCopy requires a GPU backend on a GPU stream");
#endif
  }
  std::pair<std::vector<array>, std::vector<int>> vmap(
      const std::vector<array>& inputs, const std::vector<int>& axes) override {
    return {{array(inputs[0].shape(), inputs[0].dtype(),
        std::make_shared<IndependentCopy>(stream()), {inputs[0]})}, axes};
  }
  DEFINE_NAME(IndependentCopy)
  DEFINE_INPUT_OUTPUT_SHAPE()
};
}


extern "C" {

void mlx_seed(uint64_t seed) {
  mlx::core::random::seed(seed);
}

mlx_array* mlx_array_from_int32(const int32_t* data,
                                const int64_t* shape,
                                size_t ndim) {
  Shape target_shape = make_shape(shape, ndim);
  auto arr = new mlx::core::array(data, target_shape, mlx::core::int32);
  return reinterpret_cast<mlx_array*>(arr);
}

mlx_array* mlx_array_from_int64(const int64_t* data,
                                const int64_t* shape,
                                size_t ndim) {
  Shape target_shape = make_shape(shape, ndim);
  auto arr = new mlx::core::array(data, target_shape, mlx::core::int64);
  return reinterpret_cast<mlx_array*>(arr);
}

mlx_array* mlx_array_from_uint32(const uint32_t* data,
                                 const int64_t* shape,
                                 size_t ndim) {
  Shape target_shape = make_shape(shape, ndim);
  auto arr = new array(data, target_shape, mlx::core::uint32);
  return reinterpret_cast<mlx_array*>(arr);
}

// Allocate ONE evaluated uint32 backing buffer for `data[0..total_words]` and
// carve `num_views` already-available int32/uint32/float32 sub-views sharing
// that buffer (zero Slice primitives, zero graph nodes). On any validation or
// runtime error, zeroes every entry of `out_views` and returns false.
bool mlx_array_pack_u32_views(const uint32_t* data,
                              size_t total_words,
                              const size_t* word_offsets,
                              const int64_t* shapes_flat,
                              const size_t* ndims,
                              const int32_t* dtypes,
                              size_t num_views,
                              mlx_array** out_views) {
  if (out_views && num_views > 0) {
    std::fill(out_views, out_views + num_views, nullptr);
  }
  if (num_views == 0) {
    return true;
  }
  if (!word_offsets || !ndims || !dtypes || !out_views) {
    return false;
  }
  if (total_words > 0 && !data) {
    return false;
  }
  const size_t max_shape_elem =
      static_cast<size_t>(std::numeric_limits<ShapeElem>::max());
  const size_t max_word_offset =
      static_cast<size_t>(std::numeric_limits<int64_t>::max() / 4);
  if (total_words > max_shape_elem || total_words > max_word_offset) {
    return false;
  }

  try {
    // Pass 1: validate every view spec before allocating anything.
    size_t shape_cursor = 0;
    for (size_t i = 0; i < num_views; ++i) {
      if (dtypes[i] != BridgeDType::INT32 && dtypes[i] != BridgeDType::UINT32 &&
          dtypes[i] != BridgeDType::FLOAT32) {
        return false;
      }
      const size_t nd = ndims[i];
      if (nd > 0 && !shapes_flat) {
        return false;
      }
      size_t elem_count = 1;
      for (size_t d = 0; d < nd; ++d) {
        const int64_t dim = shapes_flat[shape_cursor + d];
        if (dim < 0 || static_cast<size_t>(dim) > max_shape_elem) {
          return false;
        }
        const size_t udim = static_cast<size_t>(dim);
        if (udim == 0) {
          elem_count = 0;
        } else if (elem_count > 0 &&
                   elem_count > std::numeric_limits<size_t>::max() / udim) {
          return false;
        } else {
          elem_count *= udim;
        }
      }
      shape_cursor += nd;
      const size_t off = word_offsets[i];
      if (off > total_words || elem_count > total_words - off) {
        return false;
      }
    }

    // Pass 2: allocate ONE evaluated backing buffer (one copy; < 16 KiB stays
    // in MLX CUDA's pinned host_buffer_cache_ with zero syncs).
    uint32_t empty_sentinel = 0;
    const uint32_t* src = (total_words > 0) ? data : &empty_sentinel;
    array backing(
        src,
        Shape{static_cast<ShapeElem>(total_words)},
        mlx::core::uint32);

    // Pass 3: carve `num_views` already-available sub-views sharing `backing`.
    std::vector<std::unique_ptr<array>> views;
    views.reserve(num_views);
    shape_cursor = 0;
    for (size_t i = 0; i < num_views; ++i) {
      const size_t nd = ndims[i];
      Shape shape = (nd == 0)
                        ? Shape{}
                        : make_shape(shapes_flat + shape_cursor, nd);
      shape_cursor += nd;
      const mlx::core::Dtype dt = to_mlx_dtype(dtypes[i]);
      auto view = std::make_unique<array>(
          std::move(shape), dt, nullptr, std::vector<array>{});
      const size_t elem_count = view->size();
      array::Flags flags;
      flags.contiguous = true;
      flags.row_contiguous = true;
      if (elem_count <= 1 || view->shape().empty()) {
        flags.col_contiguous = true;
      } else {
        auto max_dim =
            *std::max_element(view->shape().begin(), view->shape().end());
        flags.col_contiguous = (elem_count == static_cast<size_t>(max_dim));
      }
      view->copy_shared_buffer(
          backing,
          view->strides(),
          flags,
          elem_count,
          static_cast<int64_t>(word_offsets[i]));
      view->set_status(array::Status::available);
      views.push_back(std::move(view));
    }

    for (size_t i = 0; i < num_views; ++i) {
      out_views[i] = reinterpret_cast<mlx_array*>(views[i].release());
    }
    return true;
  } catch (const std::exception& e) {
    std::cerr << "[MLX] mlx_array_pack_u32_views: " << e.what() << std::endl;
    return false;
  } catch (...) {
    std::cerr << "[MLX] mlx_array_pack_u32_views: unknown exception"
              << std::endl;
    return false;
  }
}

mlx_array* mlx_array_from_float32(const float* data,
                                  const int64_t* shape,
                                  size_t ndim) {
  try {
    Shape target_shape = make_shape(shape, ndim);
    auto arr = new array(data, target_shape, mlx::core::float32);
    return reinterpret_cast<mlx_array*>(arr);
  } catch (const std::exception& e) {
    std::cerr << "[MLX] mlx_array_from_float32: " << e.what() << std::endl;
    return nullptr;
  } catch (...) {
    std::cerr << "[MLX] mlx_array_from_float32: unknown exception" << std::endl;
    return nullptr;
  }
}

// Create array from bfloat16 raw bytes (uint16 representation)
// This enables zero-copy loading of bf16 weights from safetensors
mlx_array* mlx_array_from_bfloat16(const uint16_t* data,
                                   const int64_t* shape,
                                   size_t ndim) {
  try {
    Shape target_shape = make_shape(shape, ndim);
    // bfloat16_t has the same memory layout as uint16_t (just the bits_ field)
    // so we can safely reinterpret_cast
    auto bf16_data = reinterpret_cast<const mlx::core::bfloat16_t*>(data);
    auto arr = new array(bf16_data, target_shape, mlx::core::bfloat16);
    return reinterpret_cast<mlx_array*>(arr);
  } catch (const std::exception& e) {
    std::cerr << "[MLX] mlx_array_from_bfloat16: " << e.what() << std::endl;
    return nullptr;
  } catch (...) {
    std::cerr << "[MLX] mlx_array_from_bfloat16: unknown exception" << std::endl;
    return nullptr;
  }
}

// Create array from float16 raw bytes (uint16 representation)
// This enables zero-copy loading of f16 weights from safetensors
mlx_array* mlx_array_from_float16(const uint16_t* data,
                                  const int64_t* shape,
                                  size_t ndim) {
  try {
    Shape target_shape = make_shape(shape, ndim);
    // float16_t has the same memory layout as uint16_t
    auto f16_data = reinterpret_cast<const mlx::core::float16_t*>(data);
    auto arr = new array(f16_data, target_shape, mlx::core::float16);
    return reinterpret_cast<mlx_array*>(arr);
  } catch (const std::exception& e) {
    std::cerr << "[MLX] mlx_array_from_float16: " << e.what() << std::endl;
    return nullptr;
  } catch (...) {
    std::cerr << "[MLX] mlx_array_from_float16: unknown exception" << std::endl;
    return nullptr;
  }
}

// Create array from uint8 raw bytes
// Used for loading FP8 E4M3 weights (1 byte per element)
mlx_array* mlx_array_from_uint8(const uint8_t* data,
                                const int64_t* shape,
                                size_t ndim) {
  try {
    Shape target_shape = make_shape(shape, ndim);
    auto arr = new array(data, target_shape, mlx::core::uint8);
    return reinterpret_cast<mlx_array*>(arr);
  } catch (const std::exception& e) {
    std::cerr << "[MLX] mlx_array_from_uint8: " << e.what() << std::endl;
    return nullptr;
  }
}

// Create array from bool values (1 byte per element, MLX bool_ dtype)
mlx_array* mlx_array_from_bool(const bool* data,
                               const int64_t* shape,
                               size_t ndim) {
  try {
    Shape target_shape = make_shape(shape, ndim);
    auto arr = new array(data, target_shape, mlx::core::bool_);
    return reinterpret_cast<mlx_array*>(arr);
  } catch (const std::exception& e) {
    std::cerr << "[MLX] mlx_array_from_bool: " << e.what() << std::endl;
    return nullptr;
  }
}

// Create array from int8 raw bytes (bit-reinterpret, no numeric conversion)
// Used for loading sym8 per-channel symmetric int8 weights (1 byte per element)
mlx_array* mlx_array_from_int8(const int8_t* data,
                               const int64_t* shape,
                               size_t ndim) {
  try {
    Shape target_shape = make_shape(shape, ndim);
    auto arr = new array(data, target_shape, mlx::core::int8);
    return reinterpret_cast<mlx_array*>(arr);
  } catch (const std::exception& e) {
    std::cerr << "[MLX] mlx_array_from_int8: " << e.what() << std::endl;
    return nullptr;
  }
}

// Convert FP8 E4M3 array to target dtype using MLX's from_fp8
// Input must be a uint8 array containing FP8 E4M3 encoded values
// target_dtype: 0=float32, 2=float16, 3=bfloat16
mlx_array* mlx_from_fp8(mlx_array* handle, int32_t target_dtype) {
  if (!handle) {
    std::cerr << "[MLX] mlx_from_fp8: null handle" << std::endl;
    return nullptr;
  }
  try {
    auto& arr = *reinterpret_cast<array*>(handle);
    auto dtype = to_mlx_dtype(target_dtype);
    auto result = mlx::core::from_fp8(arr, dtype);
    return reinterpret_cast<mlx_array*>(new array(std::move(result)));
  } catch (const std::exception& e) {
    std::cerr << "[MLX] mlx_from_fp8: " << e.what() << std::endl;
    return nullptr;
  }
}

// Convert a float array to FP8 E4M3 using MLX's to_fp8 (no scale applied).
// Output is a uint8 array containing raw FP8 E4M3 encoded bytes.
mlx_array* mlx_to_fp8(mlx_array* handle) {
  if (!handle) {
    std::cerr << "[MLX] mlx_to_fp8: null handle" << std::endl;
    return nullptr;
  }
  try {
    auto& arr = *reinterpret_cast<array*>(handle);
    auto result = mlx::core::to_fp8(arr);
    return reinterpret_cast<mlx_array*>(new array(std::move(result)));
  } catch (const std::exception& e) {
    std::cerr << "[MLX] mlx_to_fp8: " << e.what() << std::endl;
    return nullptr;
  }
}

mlx_array* mlx_array_scalar_float(double value) {
  auto arr = new array(static_cast<float>(value));
  return reinterpret_cast<mlx_array*>(arr);
}

// Create a scalar with a specific dtype (no AsType node) — matches Python's array(val, dtype)
mlx_array* mlx_array_scalar_float_dtype(double value, int32_t dtype) {
  auto dt = to_mlx_dtype(dtype);
  auto arr = new array(static_cast<float>(value), dt);
  return reinterpret_cast<mlx_array*>(arr);
}

mlx_array* mlx_array_scalar_int(int32_t value) {
  auto arr = new array(value);
  return reinterpret_cast<mlx_array*>(arr);
}

mlx_array* mlx_array_zeros(const int64_t* shape, size_t ndim, int32_t dtype) {
  Shape target_shape = make_shape(shape, ndim);
  auto arr = new array(zeros(target_shape, to_mlx_dtype(dtype)));
  return reinterpret_cast<mlx_array*>(arr);
}

mlx_array* mlx_array_ones(const int64_t* shape, size_t ndim, int32_t dtype) {
  Shape target_shape = make_shape(shape, ndim);
  auto arr = new array(ones(target_shape, to_mlx_dtype(dtype)));
  return reinterpret_cast<mlx_array*>(arr);
}

mlx_array* mlx_array_full(const int64_t* shape,
                          size_t ndim,
                          mlx_array* value_handle,
                          int32_t dtype,
                          bool has_dtype) {
  if (!value_handle || (ndim > 0 && !shape)) {
    return nullptr;
  }
  try {
    auto value = reinterpret_cast<array*>(value_handle);
    Shape target_shape = make_shape(shape, ndim);
    array result =
        has_dtype ? full(std::move(target_shape), *value, to_mlx_dtype(dtype))
                  : full(std::move(target_shape), *value);
    return reinterpret_cast<mlx_array*>(new array(std::move(result)));
  } catch (const std::exception& e) {
    mlx_trace_native_error("mlx_array_full", e.what());
    std::cerr << "[MLX] mlx_array_full: " << e.what() << std::endl;
    return nullptr;
  } catch (...) {
    mlx_trace_native_error("mlx_array_full", "unknown exception");
    std::cerr << "[MLX] mlx_array_full: unknown exception" << std::endl;
    return nullptr;
  }
}

mlx_array* mlx_array_reshape(mlx_array* handle,
                             const int64_t* shape,
                             size_t ndim) {
  if (!handle || (ndim > 0 && !shape)) {
    return nullptr;
  }
  try {
    auto arr = reinterpret_cast<mlx::core::array*>(handle);
    Shape target_shape = make_shape(shape, ndim);
    array result = reshape(*arr, std::move(target_shape));
    return reinterpret_cast<mlx_array*>(new array(std::move(result)));
  } catch (const std::exception& e) {
    mlx_trace_native_error("mlx_array_reshape", e.what());
    std::cerr << "[MLX] mlx_array_reshape: " << e.what() << std::endl;
    return nullptr;
  } catch (...) {
    mlx_trace_native_error("mlx_array_reshape", "unknown exception");
    std::cerr << "[MLX] mlx_array_reshape: unknown exception" << std::endl;
    return nullptr;
  }
}

mlx_array* mlx_array_astype(mlx_array* handle, int32_t dtype) {
  if (!handle) {
    return nullptr;
  }
  try {
    auto arr = reinterpret_cast<array*>(handle);
    array result = astype(*arr, to_mlx_dtype(dtype));
    return reinterpret_cast<mlx_array*>(new array(std::move(result)));
  } catch (const std::exception& e) {
    mlx_trace_native_error("mlx_array_astype", e.what());
    std::cerr << "[MLX] mlx_array_astype: " << e.what() << std::endl;
    return nullptr;
  } catch (...) {
    mlx_trace_native_error("mlx_array_astype", "unknown exception");
    std::cerr << "[MLX] mlx_array_astype: unknown exception" << std::endl;
    return nullptr;
  }
}

mlx_array* mlx_array_view(mlx_array* handle, int32_t dtype) {
  if (!handle) return nullptr;
  try {
    auto arr = reinterpret_cast<array*>(handle);
    array result = mlx::core::view(*arr, to_mlx_dtype(dtype));
    return reinterpret_cast<mlx_array*>(new array(std::move(result)));
  } catch (const std::exception& e) {
    mlx_trace_native_error("mlx_array_view", e.what());
    return nullptr;
  }
}

mlx_array* mlx_array_hadamard_transform(mlx_array* input, float scale) {
  try {
    auto& x = *reinterpret_cast<mlx::core::array*>(input);
    return reinterpret_cast<mlx_array*>(new mlx::core::array(mlx::core::hadamard_transform(x, scale)));
  } catch (const std::exception& e) {
    std::cerr << "[MLX] Hadamard transform failed: " << e.what() << std::endl;
    return nullptr;
  }
}

mlx_array* mlx_array_copy(mlx_array* handle) {
  auto arr = reinterpret_cast<array*>(handle);
  array result = copy(*arr);
  // Keep lazy - let caller decide when to evaluate (matches Python MLX behavior)
  return reinterpret_cast<mlx_array*>(new array(std::move(result)));
}

mlx_array* mlx_array_deep_copy(mlx_array* handle) {
  auto arr = reinterpret_cast<array*>(handle);
  array result(arr->shape(), arr->dtype(),
      std::make_shared<IndependentCopy>(mlx::core::to_stream({})), {*arr});
  return reinterpret_cast<mlx_array*>(new array(std::move(result)));
}

mlx_array* mlx_array_log_softmax(mlx_array* handle, int32_t axis) {
  auto arr = reinterpret_cast<array*>(handle);
  std::vector<int> axes{axis};
  array lse = logsumexp(*arr, axes, true);
  array result = *arr - lse;
  return reinterpret_cast<mlx_array*>(new array(std::move(result)));
}

mlx_array* mlx_array_logsumexp(mlx_array* handle,
                               const int32_t* axes,
                               size_t axes_len,
                               bool keepdims) {
  auto arr = reinterpret_cast<array*>(handle);
  array result = (axes_len == 0)
                     ? logsumexp(*arr, keepdims)
                     : logsumexp(*arr, make_axes(axes, axes_len), keepdims);
  return reinterpret_cast<mlx_array*>(new array(std::move(result)));
}

mlx_array* mlx_array_softmax(mlx_array* handle, int32_t axis) {
  auto arr = reinterpret_cast<array*>(handle);
  array result = softmax(*arr, axis);
  return reinterpret_cast<mlx_array*>(new array(std::move(result)));
}

mlx_array* mlx_array_softmax_precise(mlx_array* handle, int32_t axis) {
  auto arr = reinterpret_cast<array*>(handle);
  array result = softmax(*arr, axis, /*precise=*/true);
  return reinterpret_cast<mlx_array*>(new array(std::move(result)));
}

mlx_array* mlx_array_sigmoid(mlx_array* handle) {
  auto arr = reinterpret_cast<array*>(handle);
  array result = sigmoid(*arr);
  return reinterpret_cast<mlx_array*>(new array(std::move(result)));
}

mlx_array* mlx_array_exp(mlx_array* handle) {
  auto arr = reinterpret_cast<array*>(handle);
  array result = exp(*arr);
  return reinterpret_cast<mlx_array*>(new array(std::move(result)));
}

mlx_array* mlx_array_log(mlx_array* handle) {
  auto arr = reinterpret_cast<array*>(handle);
  array result = log(*arr);
  return reinterpret_cast<mlx_array*>(new array(std::move(result)));
}

mlx_array* mlx_array_sum(mlx_array* handle,
                         const int32_t* axes,
                         size_t axes_len,
                         bool keepdims) {
  auto arr = reinterpret_cast<array*>(handle);
  array result = (axes_len == 0)
                     ? sum(*arr, keepdims)
                     : sum(*arr, make_axes(axes, axes_len), keepdims);
  return reinterpret_cast<mlx_array*>(new array(std::move(result)));
}

mlx_array* mlx_array_mean(mlx_array* handle,
                          const int32_t* axes,
                          size_t axes_len,
                          bool keepdims) {
  auto arr = reinterpret_cast<array*>(handle);
  array result = (axes_len == 0)
                     ? mean(*arr, keepdims)
                     : mean(*arr, make_axes(axes, axes_len), keepdims);
  return reinterpret_cast<mlx_array*>(new array(std::move(result)));
}

mlx_array* mlx_array_stack(mlx_array* const* handles,
                           size_t len,
                           int32_t axis) {
  if (len == 0 || !handles) {
    return nullptr;
  }
  try {
    std::vector<array> inputs;
    inputs.reserve(len);
    for (size_t i = 0; i < len; ++i) {
      if (!handles[i]) {
        return nullptr;
      }
      auto arr = reinterpret_cast<array*>(handles[i]);
      inputs.push_back(*arr);
    }
    array result = stack(inputs, axis);
    return reinterpret_cast<mlx_array*>(new array(std::move(result)));
  } catch (const std::exception& e) {
    mlx_trace_native_error("mlx_array_stack", e.what());
    std::cerr << "[MLX] mlx_array_stack: " << e.what() << std::endl;
    return nullptr;
  } catch (...) {
    mlx_trace_native_error("mlx_array_stack", "unknown exception");
    std::cerr << "[MLX] mlx_array_stack: unknown exception" << std::endl;
    return nullptr;
  }
}

mlx_array* mlx_array_clip(mlx_array* handle, double lo, double hi) {
  auto arr = reinterpret_cast<array*>(handle);
  std::optional<array> lower;
  std::optional<array> upper;
  // Cast bounds to input dtype to avoid f32 promotion with bf16/f16 inputs
  if (std::isfinite(lo)) {
    lower = astype(array(static_cast<float>(lo)), arr->dtype());
  }
  if (std::isfinite(hi)) {
    upper = astype(array(static_cast<float>(hi)), arr->dtype());
  }
  array result = clip(*arr, lower, upper);
  return reinterpret_cast<mlx_array*>(new array(std::move(result)));
}

mlx_array* mlx_array_minimum(mlx_array* lhs, mlx_array* rhs) {
  auto a = reinterpret_cast<array*>(lhs);
  auto b = reinterpret_cast<array*>(rhs);
  array result = minimum(*a, *b);
  return reinterpret_cast<mlx_array*>(new array(std::move(result)));
}

mlx_array* mlx_array_maximum(mlx_array* lhs, mlx_array* rhs) {
  auto a = reinterpret_cast<array*>(lhs);
  auto b = reinterpret_cast<array*>(rhs);
  array result = maximum(*a, *b);
  return reinterpret_cast<mlx_array*>(new array(std::move(result)));
}

mlx_array* mlx_array_add(mlx_array* lhs, mlx_array* rhs) {
  auto a = reinterpret_cast<array*>(lhs);
  auto b = reinterpret_cast<array*>(rhs);
  array result = *a + *b;
  return reinterpret_cast<mlx_array*>(new array(std::move(result)));
}

mlx_array* mlx_array_sub(mlx_array* lhs, mlx_array* rhs) {
  auto a = reinterpret_cast<array*>(lhs);
  auto b = reinterpret_cast<array*>(rhs);
  array result = *a - *b;
  return reinterpret_cast<mlx_array*>(new array(std::move(result)));
}

mlx_array* mlx_array_mul(mlx_array* lhs, mlx_array* rhs) {
  auto a = reinterpret_cast<array*>(lhs);
  auto b = reinterpret_cast<array*>(rhs);
  array result = *a * *b;
  return reinterpret_cast<mlx_array*>(new array(std::move(result)));
}

mlx_array* mlx_array_div(mlx_array* lhs, mlx_array* rhs) {
  auto a = reinterpret_cast<array*>(lhs);
  auto b = reinterpret_cast<array*>(rhs);
  array result = *a / *b;
  return reinterpret_cast<mlx_array*>(new array(std::move(result)));
}

mlx_array* mlx_array_add_scalar(mlx_array* handle, double value) {
  auto arr = reinterpret_cast<array*>(handle);
  // Create scalar directly in target dtype (no AsType node) — matches Python's to_array()
  auto dt = mlx::core::issubdtype(arr->dtype(), mlx::core::floating) ? arr->dtype() : mlx::core::float32;
  array scalar(static_cast<float>(value), dt);
  array result = *arr + scalar;
  return reinterpret_cast<mlx_array*>(new array(std::move(result)));
}

mlx_array* mlx_array_mul_scalar(mlx_array* handle, double value) {
  auto arr = reinterpret_cast<array*>(handle);
  auto dt = mlx::core::issubdtype(arr->dtype(), mlx::core::floating) ? arr->dtype() : mlx::core::float32;
  array scalar(static_cast<float>(value), dt);
  array result = *arr * scalar;
  return reinterpret_cast<mlx_array*>(new array(std::move(result)));
}

mlx_array* mlx_array_sub_scalar(mlx_array* handle, double value) {
  auto arr = reinterpret_cast<array*>(handle);
  auto dt = mlx::core::issubdtype(arr->dtype(), mlx::core::floating) ? arr->dtype() : mlx::core::float32;
  array scalar(static_cast<float>(value), dt);
  array result = *arr - scalar;
  return reinterpret_cast<mlx_array*>(new array(std::move(result)));
}

mlx_array* mlx_array_div_scalar(mlx_array* handle, double value) {
  auto arr = reinterpret_cast<array*>(handle);
  auto dt = mlx::core::issubdtype(arr->dtype(), mlx::core::floating) ? arr->dtype() : mlx::core::float32;
  array scalar(static_cast<float>(value), dt);
  array result = *arr / scalar;
  return reinterpret_cast<mlx_array*>(new array(std::move(result)));
}

mlx_array* mlx_array_take(mlx_array* handle,
                          mlx_array* indices_handle,
                          int32_t axis) {
  auto arr = reinterpret_cast<array*>(handle);
  auto idx = reinterpret_cast<array*>(indices_handle);
  if (!arr || !idx) {
    return nullptr;
  }
  try {
    array result = take(*arr, *idx, axis);
    return reinterpret_cast<mlx_array*>(new array(std::move(result)));
  } catch (const std::exception& e) {
    mlx_trace_native_error("mlx_array_take", e.what());
    std::cerr << "[MLX] mlx_array_take: " << e.what() << std::endl;
    return nullptr;
  } catch (...) {
    mlx_trace_native_error("mlx_array_take", "unknown exception");
    std::cerr << "[MLX] mlx_array_take: unknown exception" << std::endl;
    return nullptr;
  }
}

mlx_array* mlx_array_take_along_axis(mlx_array* handle,
                                     mlx_array* indices_handle,
                                     int32_t axis) {
  auto arr = reinterpret_cast<array*>(handle);
  auto idx = reinterpret_cast<array*>(indices_handle);
  if (!arr || !idx) {
    return nullptr;
  }
  try {
    array result = take_along_axis(*arr, *idx, axis);
    return reinterpret_cast<mlx_array*>(new array(std::move(result)));
  } catch (const std::exception& e) {
    mlx_trace_native_error("mlx_array_take_along_axis", e.what());
    std::cerr << "[MLX] mlx_array_take_along_axis: " << e.what() << std::endl;
    return nullptr;
  } catch (...) {
    mlx_trace_native_error("mlx_array_take_along_axis", "unknown exception");
    std::cerr << "[MLX] mlx_array_take_along_axis: unknown exception" << std::endl;
    return nullptr;
  }
}

// Put values into array at specified indices along an axis
// This is simpler than scatter and matches the Python put_along_axis API
mlx_array* mlx_array_put_along_axis(mlx_array* handle,
                                     mlx_array* indices_handle,
                                     mlx_array* values_handle,
                                     int32_t axis) {
  auto arr = reinterpret_cast<array*>(handle);
  auto indices = reinterpret_cast<array*>(indices_handle);
  auto values = reinterpret_cast<array*>(values_handle);
  if (!arr || !indices || !values) {
    return nullptr;
  }
  try {
    array result = mlx::core::put_along_axis(*arr, *indices, *values, axis);
    return reinterpret_cast<mlx_array*>(new array(std::move(result)));
  } catch (const std::exception& e) {
    mlx_trace_native_error("mlx_array_put_along_axis", e.what());
    std::cerr << "[MLX] mlx_array_put_along_axis: " << e.what() << std::endl;
    return nullptr;
  } catch (...) {
    mlx_trace_native_error("mlx_array_put_along_axis", "unknown exception");
    std::cerr << "[MLX] mlx_array_put_along_axis: unknown exception" << std::endl;
    return nullptr;
  }
}

mlx_array* mlx_array_arange(double start,
                            double stop,
                            double step,
                            int32_t dtype) {
  double actual_step = (std::abs(step) < 1e-12) ? 1.0 : step;
  array result = arange(start, stop, actual_step, to_mlx_dtype(dtype));
  return reinterpret_cast<mlx_array*>(new array(std::move(result)));
}

mlx_array* mlx_array_linspace(double start,
                              double stop,
                              int32_t num,
                              int32_t dtype,
                              bool has_dtype) {
  array result = has_dtype ? linspace(start, stop, num, to_mlx_dtype(dtype))
                           : linspace(start, stop, num);
  return reinterpret_cast<mlx_array*>(new array(std::move(result)));
}

mlx_array* mlx_array_eye(int32_t n,
                         int32_t m,
                         int32_t k,
                         int32_t dtype,
                         bool has_dtype) {
  array result = has_dtype ? eye(n, m, k, to_mlx_dtype(dtype)) : eye(n, m, k);
  return reinterpret_cast<mlx_array*>(new array(std::move(result)));
}

mlx_array* mlx_array_slice(mlx_array* handle,
                           const int64_t* starts,
                           const int64_t* stops,
                           size_t ndim) {
  if (!handle || (ndim > 0 && (!starts || !stops))) {
    return nullptr;
  }
  try {
    auto arr = reinterpret_cast<array*>(handle);
    Shape start_shape = make_shape(starts, ndim);
    Shape stop_shape = make_shape(stops, ndim);
    array result = slice(*arr, std::move(start_shape), std::move(stop_shape));
    return reinterpret_cast<mlx_array*>(new array(std::move(result)));
  } catch (const std::exception& e) {
    mlx_trace_native_error("mlx_array_slice", e.what());
    std::cerr << "[MLX] mlx_array_slice: " << e.what() << std::endl;
    return nullptr;
  } catch (...) {
    mlx_trace_native_error("mlx_array_slice", "unknown exception");
    std::cerr << "[MLX] mlx_array_slice: unknown exception" << std::endl;
    return nullptr;
  }
}

// Optimized in-place slice assignment along a single axis - no allocation
// Modifies src directly. Returns true on success, false on invalid arguments or exception.
bool mlx_array_slice_assign_axis_inplace(mlx_array* src_handle,
                                         mlx_array* update_handle,
                                         size_t axis,
                                         int64_t start,
                                         int64_t end) {
  mlx_native_error_slot().clear();
  if (!src_handle || !update_handle) {
    mlx_native_error_slot() = "null array handle";
    mlx_trace_native_error("mlx_array_slice_assign_axis_inplace", "null array handle");
    return false;
  }
  try {
    auto src = reinterpret_cast<array*>(src_handle);
    auto update = reinterpret_cast<array*>(update_handle);

    // Access shape directly without allocation
    const Shape& shape = src->shape();
    size_t ndim = shape.size();
    if (axis >= ndim) {
      std::string msg = "axis " + std::to_string(axis) + " out of range for ndim " +
                        std::to_string(ndim);
      mlx_native_error_slot() = msg;
      mlx_trace_native_error("mlx_array_slice_assign_axis_inplace", msg.c_str());
      std::cerr << "[MLX] mlx_array_slice_assign_axis_inplace: " << msg << std::endl;
      return false;
    }

    // Build start and stop shapes
    Shape start_shape(ndim, 0);
    Shape stop_shape = shape;

    start_shape[axis] = start;
    stop_shape[axis] = end;

    // Perform slice update and modify src in-place
    array result = slice_update(*src, *update, std::move(start_shape), std::move(stop_shape));
    src->overwrite_descriptor(result);
    return true;
  } catch (const std::exception& e) {
    mlx_native_error_slot() = e.what();
    mlx_trace_native_error("mlx_array_slice_assign_axis_inplace", e.what());
    std::cerr << "[MLX] mlx_array_slice_assign_axis_inplace: " << e.what() << std::endl;
    return false;
  } catch (...) {
    mlx_native_error_slot() = "unknown exception";
    mlx_trace_native_error("mlx_array_slice_assign_axis_inplace", "unknown exception");
    std::cerr << "[MLX] mlx_array_slice_assign_axis_inplace: unknown exception" << std::endl;
    return false;
  }
}

// Optimized slice along a single axis - no allocation for shape access
// Returns sliced array
mlx_array* mlx_array_slice_axis(mlx_array* src_handle,
                                 size_t axis,
                                 int64_t start,
                                 int64_t end) {
  if (!src_handle) {
    return nullptr;
  }
  try {
    auto src = reinterpret_cast<array*>(src_handle);

    // Access shape directly without allocation
    const Shape& shape = src->shape();
    size_t ndim = shape.size();
    if (axis >= ndim) {
      mlx_trace_native_error("mlx_array_slice_axis", "axis out of range");
      std::cerr << "[MLX] mlx_array_slice_axis: axis " << axis
                << " out of range for ndim " << ndim << std::endl;
      return nullptr;
    }

    // Build start and stop shapes
    Shape start_shape(ndim, 0);
    Shape stop_shape = shape;

    start_shape[axis] = start;
    stop_shape[axis] = end;

    // Perform slice and return new array
    array result = slice(*src, std::move(start_shape), std::move(stop_shape));
    return reinterpret_cast<mlx_array*>(new array(std::move(result)));
  } catch (const std::exception& e) {
    mlx_trace_native_error("mlx_array_slice_axis", e.what());
    std::cerr << "[MLX] mlx_array_slice_axis: " << e.what() << std::endl;
    return nullptr;
  } catch (...) {
    mlx_trace_native_error("mlx_array_slice_axis", "unknown exception");
    std::cerr << "[MLX] mlx_array_slice_axis: unknown exception" << std::endl;
    return nullptr;
  }
}

mlx_array* mlx_array_concatenate(mlx_array* const* handles,
                                 size_t len,
                                 int32_t axis) {
  if (len == 0 || !handles) {
    return nullptr;
  }
  try {
    std::vector<array> inputs;
    inputs.reserve(len);
    for (size_t i = 0; i < len; ++i) {
      if (!handles[i]) {
        return nullptr;
      }
      auto arr = reinterpret_cast<array*>(handles[i]);
      inputs.push_back(*arr);
    }
    array result = concatenate(std::move(inputs), axis);
    return reinterpret_cast<mlx_array*>(new array(std::move(result)));
  } catch (const std::exception& e) {
    mlx_trace_native_error("mlx_array_concatenate", e.what());
    std::cerr << "[MLX] mlx_array_concatenate: " << e.what() << std::endl;
    return nullptr;
  } catch (...) {
    mlx_trace_native_error("mlx_array_concatenate", "unknown exception");
    std::cerr << "[MLX] mlx_array_concatenate: unknown exception" << std::endl;
    return nullptr;
  }
}

mlx_array* mlx_array_sort(mlx_array* handle, int32_t axis, bool has_axis) {
  if (!handle) {
    return nullptr;
  }
  try {
    auto arr = reinterpret_cast<array*>(handle);
    array result = has_axis ? sort(*arr, axis) : sort(*arr);
    return reinterpret_cast<mlx_array*>(new array(std::move(result)));
  } catch (const std::exception& e) {
    mlx_trace_native_error("mlx_array_sort", e.what());
    std::cerr << "[MLX] mlx_array_sort: " << e.what() << std::endl;
    return nullptr;
  } catch (...) {
    mlx_trace_native_error("mlx_array_sort", "unknown exception");
    std::cerr << "[MLX] mlx_array_sort: unknown exception" << std::endl;
    return nullptr;
  }
}

mlx_array* mlx_array_argsort(mlx_array* handle, int32_t axis, bool has_axis) {
  if (!handle) {
    return nullptr;
  }
  try {
    auto arr = reinterpret_cast<array*>(handle);
    array result = has_axis ? argsort(*arr, axis) : argsort(*arr);
    return reinterpret_cast<mlx_array*>(new array(std::move(result)));
  } catch (const std::exception& e) {
    mlx_trace_native_error("mlx_array_argsort", e.what());
    std::cerr << "[MLX] mlx_array_argsort: " << e.what() << std::endl;
    return nullptr;
  } catch (...) {
    mlx_trace_native_error("mlx_array_argsort", "unknown exception");
    std::cerr << "[MLX] mlx_array_argsort: unknown exception" << std::endl;
    return nullptr;
  }
}

mlx_array* mlx_array_partition(mlx_array* handle,
                               int32_t kth,
                               int32_t axis,
                               bool has_axis) {
  if (!handle) {
    return nullptr;
  }
  try {
    auto arr = reinterpret_cast<array*>(handle);
    array result = has_axis ? partition(*arr, kth, axis) : partition(*arr, kth);
    return reinterpret_cast<mlx_array*>(new array(std::move(result)));
  } catch (const std::exception& e) {
    mlx_trace_native_error("mlx_array_partition", e.what());
    std::cerr << "[MLX] mlx_array_partition: " << e.what() << std::endl;
    return nullptr;
  } catch (...) {
    mlx_trace_native_error("mlx_array_partition", "unknown exception");
    std::cerr << "[MLX] mlx_array_partition: unknown exception" << std::endl;
    return nullptr;
  }
}

mlx_array* mlx_array_argpartition(mlx_array* handle,
                                  int32_t kth,
                                  int32_t axis,
                                  bool has_axis) {
  if (!handle) {
    return nullptr;
  }
  try {
    auto arr = reinterpret_cast<array*>(handle);
    array result =
        has_axis ? argpartition(*arr, kth, axis) : argpartition(*arr, kth);
    return reinterpret_cast<mlx_array*>(new array(std::move(result)));
  } catch (const std::exception& e) {
    mlx_trace_native_error("mlx_array_argpartition", e.what());
    std::cerr << "[MLX] mlx_array_argpartition: " << e.what() << std::endl;
    return nullptr;
  } catch (...) {
    mlx_trace_native_error("mlx_array_argpartition", "unknown exception");
    std::cerr << "[MLX] mlx_array_argpartition: unknown exception" << std::endl;
    return nullptr;
  }
}

mlx_array* mlx_array_matmul(mlx_array* lhs, mlx_array* rhs) {
  if (!lhs || !rhs) {
    return nullptr;
  }
  try {
    auto a = reinterpret_cast<array*>(lhs);
    auto b = reinterpret_cast<array*>(rhs);
    array result = matmul(*a, *b);
    return reinterpret_cast<mlx_array*>(new array(std::move(result)));
  } catch (const std::exception& e) {
    mlx_trace_native_error("mlx_array_matmul", e.what());
    std::cerr << "[MLX] mlx_array_matmul: " << e.what() << std::endl;
    return nullptr;
  } catch (...) {
    mlx_trace_native_error("mlx_array_matmul", "unknown exception");
    std::cerr << "[MLX] mlx_array_matmul: unknown exception" << std::endl;
    return nullptr;
  }
}

// Fused matrix multiply-add: D = beta * C + alpha * (A @ B).
// Returns nullptr if MLX rejects the shape/dtype combination (e.g. non-floating
// dtype or C expanding A@B) so callers can fall back to explicit matmul + add.
mlx_array* mlx_array_addmm(
    mlx_array* c,
    mlx_array* a,
    mlx_array* b,
    float alpha,
    float beta) {
  if (!c || !a || !b) {
    return nullptr;
  }
  try {
    auto* c_arr = reinterpret_cast<array*>(c);
    auto* a_arr = reinterpret_cast<array*>(a);
    auto* b_arr = reinterpret_cast<array*>(b);
    array result = addmm(*c_arr, *a_arr, *b_arr, alpha, beta);
    return reinterpret_cast<mlx_array*>(new array(std::move(result)));
  } catch (...) {
    return nullptr;
  }
}

// Extract uint8 data from a uint8 array (used for MXFP8 scales in SafeTensors writer and image readback)
bool mlx_array_to_uint8(mlx_array* handle, uint8_t* out, size_t len) {
  if (!out) {
    return false;
  }
  auto arr = reinterpret_cast<array*>(handle);
  if (!arr) {
    return false;
  }
  if (arr->dtype() != mlx::core::uint8 || arr->size() != len) {
    return false;
  }
  if (len == 0) {
    return true;
  }
  try {
    CudaGraphsEvalReadLock graphs_eval_lock;
    array host = *arr;
    if (!host.is_available()) {
      host.eval();
    }
    if (!host.flags().row_contiguous) {
      host = contiguous(host);
      host.eval();
    }
#ifdef MLX_NODE_CUDA_ENABLED
    if (mlx_node::mlx_cuda_copy_device_array_to_host(
            host, out, len * sizeof(uint8_t))) {
      return true;
    }
#endif
    const auto* data = host.data<uint8_t>();
    std::memcpy(out, data, len * sizeof(uint8_t));
    return true;
  } catch (const std::exception& e) {
    std::cerr << "[MLX] mlx_array_to_uint8: " << e.what() << std::endl;
    return false;
  }
}

// Extract int8 data from an int8 array (used for sym8 weights in SafeTensors writer)
bool mlx_array_to_int8(mlx_array* handle, int8_t* out, size_t len) {
  if (!out) {
    return false;
  }
  auto arr = reinterpret_cast<array*>(handle);
  if (!arr) {
    return false;
  }
  if (arr->dtype() != mlx::core::int8 || arr->size() != len) {
    return false;
  }
  if (len == 0) {
    return true;
  }
  try {
    CudaGraphsEvalReadLock graphs_eval_lock;
    array host = *arr;
    if (!host.is_available()) {
      host.eval();
    }
    if (!host.flags().row_contiguous) {
      host = contiguous(host);
      host.eval();
    }
#ifdef MLX_NODE_CUDA_ENABLED
    if (mlx_node::mlx_cuda_copy_device_array_to_host(
            host, out, len * sizeof(int8_t))) {
      return true;
    }
#endif
    const auto* data = host.data<int8_t>();
    std::memcpy(out, data, len * sizeof(int8_t));
    return true;
  } catch (const std::exception& e) {
    std::cerr << "[MLX] mlx_array_to_int8: " << e.what() << std::endl;
    return false;
  }
}

}  // extern "C"
