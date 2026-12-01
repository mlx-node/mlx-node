#pragma once

#ifdef MLX_NODE_METAL_ENABLED
#include "mlx/array.h"
#include "mlx/backend/gpu/copy.h"
#include "mlx/backend/metal/device.h"
#include "mlx/stream.h"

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
inline array ensure_aligned_contiguous(
    const array& input,
    const Stream& s,
    metal::CommandEncoder& enc) {
  if (input.flags().row_contiguous && (input.offset() % 16 == 0)) {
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

}  // namespace mlx::core::metal_helpers
#endif
