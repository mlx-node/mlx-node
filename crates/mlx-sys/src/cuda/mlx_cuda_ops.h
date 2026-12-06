#pragma once

#ifdef MLX_NODE_CUDA_ENABLED
#include <cstdint>
#include <string>
#include <string_view>

#include "mlx/backend/cuda/jit_module.h"
#include "mlx/backend/gpu/copy.h"

namespace mlx::core::cu {

// Deterministic 64-bit FNV-1a hash for stable NVRTC module names across platforms.
inline uint64_t fnv1a_64(std::string_view data) noexcept {
  uint64_t h = 14695981039346656037ULL;
  for (unsigned char c : data) {
    h ^= c;
    h *= 1099511628211ULL;
  }
  return h;
}

// Keep non-contiguous inputs alive through the encoded CUDA operation.
inline std::vector<array> contiguous_inputs(
    const std::vector<array>& inputs, const Stream& stream, CommandEncoder& encoder) {
  std::vector<array> owned;
  owned.reserve(inputs.size());
  for (const auto& input : inputs) {
    if (input.flags().row_contiguous) {
      owned.push_back(input);
    } else {
      auto copy = contiguous_copy_gpu(input, stream);
      encoder.add_temporary(copy);
      owned.push_back(std::move(copy));
    }
  }
  return owned;
}

// Ensure an array is both row-contiguous and base-pointer aligned to Align bytes
// (needed when vectorized uint2/uint4 kernels receive sliced views with non-zero offset).
template <size_t Align>
inline array ensure_row_contiguous_aligned(
    const array& input, const Stream& stream, CommandEncoder& encoder) {
  static_assert(Align > 0 && (Align & (Align - 1)) == 0, "Align must be a power of 2");
  if (input.flags().row_contiguous &&
      (reinterpret_cast<uintptr_t>(gpu_ptr<void>(input)) & (Align - 1)) == 0) {
    return input;
  }
  auto copy = contiguous_copy_gpu(input, stream);
  encoder.add_temporary(copy);
  return copy;
}

// NVRTC modules are keyed by source, entry point, and GPU architecture.
// Cache resolved CUfunction handles by static source pointer + entry string_view
// (backed by thread-local deque storage) so hot-path eval_gpu dispatches perform
// zero heap allocations and never re-hash kilobytes of CUDA source text.
// Defined out-of-line in `mlx_cuda_ops.cpp` so every CUDA bridge TU does not
// instantiate `<deque>` / `<unordered_map>` and `jit_kernel` repeatedly.
CUfunction jit_kernel(
    Device& device, std::string_view source, std::string_view entry);

} // namespace mlx::core::cu
#endif
