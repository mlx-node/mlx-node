#pragma once

#ifdef MLX_NODE_METAL_ENABLED
#include "mlx/array.h"
#include "mlx/backend/gpu/copy.h"
#include "mlx/backend/metal/device.h"
#include "mlx/stream.h"

#include <cstdint>
#include <limits>
#include <optional>
#include <vector>

namespace mlx::core::metal_helpers {

// Ensure an array is row-contiguous with a 16-byte-aligned Metal buffer offset
// (required for 128-bit vector loads). Returns `input` unchanged when already
// satisfied; otherwise copies into a fresh contiguous temporary tracked by `enc`.
//
// `copy_gpu` allocates `copy`'s storage once inside `set_copy_output_data`
// (avoiding a redundant pre-allocation that would temporarily double peak RAM).
// Rank-0 scalars use `CopyType::Scalar` because `CopyType::General` has no `g0`
// Metal kernel specialization; `CopyType::Vector` is intentionally avoided
// because it may donate a misaligned input buffer.
inline bool is_aligned_contiguous(const array& input) {
  return input.flags().row_contiguous && (input.offset() % 16 == 0);
}

inline bool all_aligned_contiguous(const std::vector<array>& inputs) {
  for (const auto& input : inputs) {
    if (!is_aligned_contiguous(input)) {
      return false;
    }
  }
  return true;
}

inline array ensure_aligned_contiguous(
    const array& input,
    const Stream& s,
    metal::CommandEncoder& enc) {
  if (is_aligned_contiguous(input)) {
    return input;
  }
  array copy(input.shape(), input.dtype(), nullptr, {});
  copy_gpu(
      input,
      copy,
      input.ndim() == 0 ? CopyType::Scalar : CopyType::General,
      s);
  enc.add_temporary(copy);
  return copy;
}

inline std::vector<array> ensure_aligned_contiguous(
    const std::vector<array>& inputs,
    const Stream& s,
    metal::CommandEncoder& enc) {
  std::vector<array> out;
  out.reserve(inputs.size());
  for (const auto& input : inputs) {
    out.push_back(ensure_aligned_contiguous(input, s, enc));
  }
  return out;
}

// Zero-allocation fast path when all inputs are already row-contiguous and
// 16-byte aligned: returns `inputs` by const-ref without allocating `scratch`
// or copying `array` handles. Only populates `scratch` when at least one input
// needs a contiguous/aligned copy.
inline const std::vector<array>& ensure_aligned_contiguous_ref(
    const std::vector<array>& inputs,
    std::vector<array>& scratch,
    const Stream& s,
    metal::CommandEncoder& enc) {
  if (all_aligned_contiguous(inputs)) {
    return inputs;
  }
  scratch.clear();
  scratch.reserve(inputs.size());
  for (const auto& input : inputs) {
    scratch.push_back(ensure_aligned_contiguous(input, s, enc));
  }
  return scratch;
}

// Cached `supportsFamily(MTL::GPUFamilyApple10)` per `MTL::Device*` (avoids
// per-dispatch Objective-C `objc_msgSend` on the hot decode/verify path).
inline bool supports_apple10_cached(metal::Device& d) {
  MTL::Device* raw = d.mtl_device();
  static thread_local const MTL::Device* cached_dev = nullptr;
  static thread_local bool cached_val = false;
  if (cached_dev != raw) {
    cached_val = raw != nullptr && raw->supportsFamily(MTL::GPUFamilyApple10);
    cached_dev = raw;
  }
  return cached_val;
}

inline bool supports_apple7_cached(metal::Device& d) {
  MTL::Device* raw = d.mtl_device();
  static thread_local const MTL::Device* cached_dev = nullptr;
  static thread_local bool cached_val = false;
  if (cached_dev != raw) {
    cached_val = raw != nullptr && raw->supportsFamily(MTL::GPUFamilyApple7);
    cached_dev = raw;
  }
  return cached_val;
}

// Check whether `input` can be read zero-copy as `rows` contiguous rows of
// `row_elems` elements with inter-row stride `out_row_stride` (in elements),
// satisfying `align_bytes` alignment for both `input.offset()` and
// `out_row_stride * input.itemsize()`. Accepts 2D `[rows, row_elems]`,
// 3D `[1, rows, row_elems]`, or N-D views whose trailing inner dims are
// contiguous and multiply to `row_elems` (e.g. slices from fused projections).
inline bool try_row_strided_view(
    const array& input,
    size_t rows,
    size_t row_elems,
    size_t align_bytes,
    uint32_t& out_row_stride) {
  const size_t align = align_bytes == 0 ? 1 : align_bytes;
  if (row_elems == 0 ||
      row_elems > static_cast<size_t>(std::numeric_limits<uint32_t>::max())) {
    return false;
  }
  if (input.size() != rows * row_elems) {
    return false;
  }
  if (input.offset() % align != 0) {
    return false;
  }
  if (rows == 0) {
    out_row_stride = static_cast<uint32_t>(row_elems);
    return true;
  }
  if (input.flags().row_contiguous) {
    if (rows > 1 && ((row_elems * input.itemsize()) % align != 0)) {
      return false;
    }
    out_row_stride = static_cast<uint32_t>(row_elems);
    return true;
  }
  int d = input.ndim() - 1;
  size_t inner_prod = 1;
  while (d >= 0 && inner_prod < row_elems) {
    const size_t dim = static_cast<size_t>(input.shape(d));
    if (dim > 1) {
      if (input.strides(d) != static_cast<int64_t>(inner_prod)) {
        return false;
      }
      inner_prod *= dim;
    }
    --d;
  }
  if (inner_prod != row_elems) {
    return false;
  }
  if (rows == 1) {
    out_row_stride = static_cast<uint32_t>(row_elems);
    return true;
  }
  while (d >= 0 && input.shape(d) == 1) {
    --d;
  }
  if (d < 0 || static_cast<size_t>(input.shape(d)) != rows) {
    return false;
  }
  const int64_t rs = input.strides(d);
  if (rs < static_cast<int64_t>(row_elems) ||
      rs > static_cast<int64_t>(std::numeric_limits<uint32_t>::max())) {
    return false;
  }
  if ((static_cast<size_t>(rs) * input.itemsize()) % align != 0) {
    return false;
  }
  out_row_stride = static_cast<uint32_t>(rs);
  return true;
}

// Zero-copy row-strided view fast path: returns `input` unchanged with its
// inter-row stride in `out_row_stride` when `try_row_strided_view` succeeds;
// otherwise materializes a 16-byte-aligned contiguous copy into `copy_slot`
// tracked by `enc` and sets `out_row_stride = row_elems`.
inline const array& ensure_row_strided_ref(
    const array& input,
    size_t rows,
    size_t row_elems,
    size_t align_bytes,
    std::optional<array>& copy_slot,
    const Stream& s,
    metal::CommandEncoder& enc,
    uint32_t& out_row_stride) {
  if (try_row_strided_view(input, rows, row_elems, align_bytes, out_row_stride)) {
    return input;
  }
  copy_slot.emplace(ensure_aligned_contiguous(input, s, enc));
  out_row_stride = static_cast<uint32_t>(row_elems);
  return *copy_slot;
}

}  // namespace mlx::core::metal_helpers
#endif
