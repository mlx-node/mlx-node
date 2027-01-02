// CUDA backend for the DFlash2 draft context window (Splash
// `DraftAttention::addWindowStore` / `addWindowLoad`): a u8 buffer of `slots`
// 4-bit rows of `width` values. The store and copy mutate the window buffer
// in place via `copy_shared_buffer` + `encoder.set_output_array(out[0])` so
// MLX's CUDA Graph dependency tracker orders every store/copy/snapshot/load
// with zero host syncs and zero D2H/H2D round-trips.

#include "mlx_common.h"

#include <cstdint>
#include <cstdio>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string_view>
#include <vector>

#ifdef MLX_NODE_CUDA_ENABLED
#include "mlx/backend/cuda/cuda.h"
#include "mlx/primitives.h"
#include "mlx_cuda_ops.h"

namespace {

using namespace mlx::core;

static const char kDraftContextCudaSource[] =
#include "cuda/draft_context.cu.inc"
    ;

static constexpr const char* kDraftContextEntries[] = {
    "mlx_node_draft_context_store",
    "mlx_node_draft_context_load",
    "mlx_node_draft_context_copy",
};

CUfunction draft_context_kernel(cu::Device& device, std::string_view entry) {
  return cu::jit_bundled_kernel(
      device,
      "mlx_node_draft_context",
      std::string_view(
          kDraftContextCudaSource, sizeof(kDraftContextCudaSource) - 1),
      kDraftContextEntries,
      entry);
}

constexpr uint32_t kGroup = 64;
constexpr uint32_t kWarps = 8;

uint64_t window_bytes(uint32_t width, uint32_t slots) {
  return uint64_t(slots) * (width / 2) + uint64_t(slots) * (width / kGroup) * 4;
}

void expect(bool ok, const char* what) {
  if (!ok) {
    throw std::invalid_argument(what);
  }
}

void expect_window(const array& window, uint32_t width, uint32_t slots) {
  expect(width > 0 && width % kGroup == 0 && slots > 0,
         "a window holds whole 64-value groups in at least one slot");
  expect(window.dtype() == uint8 && window.ndim() == 1 &&
             uint64_t(window.size()) == window_bytes(width, slots),
         "the window is a u8 buffer of its slots");
}

// An in-place write addresses the window's buffer directly and accesses fp16
// `(scale, minimum)` pairs as `__half2` / words as `uint32_t`, so require dense
// 4-byte-aligned backing storage.
void expect_dense_aligned4(const array& window) {
  if (!window.flags().row_contiguous || window.data_size() != window.size()) {
    throw std::invalid_argument("draft context window is not a dense buffer");
  }
  if ((reinterpret_cast<uintptr_t>(gpu_ptr<void>(window)) & 3u) != 0u) {
    throw std::invalid_argument("draft context window buffer is not 4-byte aligned");
  }
}

struct WindowParams {
  uint32_t rows;
  uint32_t start_position;
  uint32_t width;
  uint32_t slots;
};

uint32_t grid_blocks_for(uint32_t rows, uint32_t width) {
  const uint64_t tasks = uint64_t(rows) * (width / kGroup);
  const uint64_t blocks = (tasks + kWarps - 1ull) / kWarps;
  if (blocks == 0 || blocks > std::numeric_limits<uint32_t>::max()) {
    throw std::invalid_argument("draft context grid size overflow");
  }
  return static_cast<uint32_t>(blocks);
}

// Inputs: window, rows `[n, width]` bf16. Output: the window, in place.
class DraftContextStoreCuda final : public Primitive {
 public:
  DraftContextStoreCuda(Stream s, WindowParams params)
      : Primitive(s), params_(params) {}

  DEFINE_NAME(DraftContextStoreCuda)

  bool is_equivalent(const Primitive& other) const override {
    const auto* o = dynamic_cast<const DraftContextStoreCuda*>(&other);
    return o && params_.rows == o->params_.rows &&
        params_.start_position == o->params_.start_position &&
        params_.width == o->params_.width && params_.slots == o->params_.slots;
  }

  std::vector<Shape> output_shapes(const std::vector<array>& in) override {
    return {in[0].shape()};
  }

  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error("DraftContextStoreCuda requires CUDA");
  }

  void eval_gpu(const std::vector<array>& in, std::vector<array>& out) override {
    expect_dense_aligned4(in[0]);
    auto& encoder = cu::get_command_encoder(stream());
    array rows = cu::ensure_row_contiguous_aligned<4>(in[1], stream(), encoder);
    if (rows.buffer().ptr() == in[0].buffer().ptr()) {
      rows = contiguous_copy_gpu(rows, stream());
      encoder.add_temporary(rows);
    }
    out[0].copy_shared_buffer(in[0]);

    // Do NOT call `encoder.set_input_array(in[0])`: `out[0]` aliases `in[0]`
    // via `copy_shared_buffer`, and `set_output_array(out[0])` already records
    // both the input dependency and output production on the buffer pointer
    // without inflating `bytes_in_graph_`.
    encoder.set_input_array(rows);
    encoder.set_output_array(out[0]);

    auto kernel = draft_context_kernel(
        encoder.device(), "mlx_node_draft_context_store");
    cu::KernelArgs args;
    args.append(rows);
    args.append(out[0]);
    args.append<uint32_t>(params_.rows);
    args.append<uint32_t>(params_.start_position);
    args.append<uint32_t>(params_.width);
    args.append<uint32_t>(params_.slots);

    const uint32_t grid_x = grid_blocks_for(params_.rows, params_.width);
    encoder.add_kernel_node_raw(
        kernel, dim3(grid_x, 1, 1), dim3(32 * kWarps, 1, 1), {}, 0, args.args());
  }

 private:
  WindowParams params_;
};

// Input: window. Output: rows `[n, width]` bf16.
class DraftContextLoadCuda final : public Primitive {
 public:
  DraftContextLoadCuda(Stream s, WindowParams params)
      : Primitive(s), params_(params) {}

  DEFINE_NAME(DraftContextLoadCuda)

  bool is_equivalent(const Primitive& other) const override {
    const auto* o = dynamic_cast<const DraftContextLoadCuda*>(&other);
    return o && params_.rows == o->params_.rows &&
        params_.start_position == o->params_.start_position &&
        params_.width == o->params_.width && params_.slots == o->params_.slots;
  }

  std::vector<Shape> output_shapes(const std::vector<array>&) override {
    return {{int(params_.rows), int(params_.width)}};
  }

  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error("DraftContextLoadCuda requires CUDA");
  }

  void eval_gpu(const std::vector<array>& in, std::vector<array>& out) override {
    auto& encoder = cu::get_command_encoder(stream());
    const array window =
        cu::ensure_row_contiguous_aligned<4>(in[0], stream(), encoder);
    out[0].set_data(cu::malloc_async(out[0].nbytes(), encoder));

    encoder.set_input_array(window);
    encoder.set_output_array(out[0]);

    auto kernel = draft_context_kernel(
        encoder.device(), "mlx_node_draft_context_load");
    cu::KernelArgs args;
    args.append(window);
    args.append(out[0]);
    args.append<uint32_t>(params_.rows);
    args.append<uint32_t>(params_.start_position);
    args.append<uint32_t>(params_.width);
    args.append<uint32_t>(params_.slots);

    const uint32_t grid_x = grid_blocks_for(params_.rows, params_.width);
    encoder.add_kernel_node_raw(
        kernel, dim3(grid_x, 1, 1), dim3(32 * kWarps, 1, 1), {}, 0, args.args());
  }

 private:
  WindowParams params_;
};

// Inputs: destination window, source window. Output: the destination, in place.
class DraftContextCopyCuda final : public Primitive {
 public:
  explicit DraftContextCopyCuda(Stream s) : Primitive(s) {}

  DEFINE_NAME(DraftContextCopyCuda)

  bool is_equivalent(const Primitive& other) const override {
    return dynamic_cast<const DraftContextCopyCuda*>(&other) != nullptr;
  }

  std::vector<Shape> output_shapes(const std::vector<array>& in) override {
    return {in[0].shape()};
  }

  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error("DraftContextCopyCuda requires CUDA");
  }

  void eval_gpu(const std::vector<array>& in, std::vector<array>& out) override {
    expect_dense_aligned4(in[0]);
    out[0].copy_shared_buffer(in[0]);
    const uint64_t words64 = in[0].nbytes() / 4;
    if (words64 == 0) {
      return;
    }
    if (words64 > std::numeric_limits<uint32_t>::max()) {
      throw std::invalid_argument("draft context copy exceeds u32 word count");
    }

    auto& encoder = cu::get_command_encoder(stream());
    array source =
        cu::ensure_row_contiguous_aligned<4>(in[1], stream(), encoder);
    if (source.buffer().ptr() == in[0].buffer().ptr()) {
      if (source.offset() == in[0].offset()) {
        return;
      }
      source = contiguous_copy_gpu(source, stream());
      encoder.add_temporary(source);
    }

    encoder.set_input_array(source);
    encoder.set_output_array(out[0]);

    auto kernel = draft_context_kernel(
        encoder.device(), "mlx_node_draft_context_copy");
    const uint32_t words = static_cast<uint32_t>(words64);
    cu::KernelArgs args;
    args.append(source);
    args.append(out[0]);
    args.append<uint32_t>(words);

    const uint32_t grid_x = static_cast<uint32_t>((words64 + 255ull) / 256ull);
    encoder.add_kernel_node_raw(
        kernel, dim3(grid_x, 1, 1), dim3(256, 1, 1), {}, 0, args.args());
  }
};

}  // namespace

namespace mlx_node_internal {

bool draft_context_cuda_ready() noexcept {
  try {
    return cu::is_available() && default_device() == Device::gpu;
  } catch (...) {
    return false;
  }
}

bool draft_context_store_cuda(mlx_array* window, mlx_array* rows,
                              uint32_t first_row, uint32_t width,
                              uint32_t slots, mlx_array** out) {
  if (out) *out = nullptr;
  try {
    expect(window && rows && out, "null argument");
    if (!draft_context_cuda_ready()) return false;
    const auto& w = *reinterpret_cast<array*>(window);
    const auto& r = *reinterpret_cast<array*>(rows);
    expect_window(w, width, slots);
    expect(r.dtype() == bfloat16 && r.ndim() == 2 && r.shape(1) == int(width) &&
               r.shape(0) >= 1 && uint32_t(r.shape(0)) <= slots,
           "rows are bf16 [n, width] with 1 <= n <= slots");
    const WindowParams params{uint32_t(r.shape(0)), first_row, width, slots};
    auto outputs = array::make_arrays(
        {w.shape()}, {uint8},
        std::make_shared<DraftContextStoreCuda>(default_stream(Device::gpu), params),
        {w, r});
    *out = reinterpret_cast<mlx_array*>(new array(std::move(outputs[0])));
    return true;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "mlx_draft_context_store (cuda): %s\n", e.what());
    return false;
  }
}

bool draft_context_load_cuda(mlx_array* window, uint32_t first_row,
                             uint32_t rows, uint32_t width, uint32_t slots,
                             mlx_array** out) {
  if (out) *out = nullptr;
  try {
    expect(window && out, "null argument");
    if (!draft_context_cuda_ready()) return false;
    const auto& w = *reinterpret_cast<array*>(window);
    expect_window(w, width, slots);
    expect(rows >= 1 && rows <= slots, "1 <= rows <= slots");
    const WindowParams params{rows, first_row, width, slots};
    auto outputs = array::make_arrays(
        {{int(rows), int(width)}}, {bfloat16},
        std::make_shared<DraftContextLoadCuda>(default_stream(Device::gpu), params),
        {w});
    *out = reinterpret_cast<mlx_array*>(new array(std::move(outputs[0])));
    return true;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "mlx_draft_context_load (cuda): %s\n", e.what());
    return false;
  }
}

bool draft_context_copy_cuda(mlx_array* dst, mlx_array* src, mlx_array** out) {
  if (out) *out = nullptr;
  try {
    expect(dst && src && out, "null argument");
    if (!draft_context_cuda_ready()) return false;
    const auto& d = *reinterpret_cast<array*>(dst);
    const auto& s = *reinterpret_cast<array*>(src);
    expect(d.dtype() == uint8 && s.dtype() == uint8 && d.ndim() == 1 &&
               d.shape() == s.shape() && d.nbytes() % 4 == 0 &&
               d.id() != s.id(),
           "two distinct u8 windows of one size");
    auto outputs = array::make_arrays(
        {d.shape()}, {uint8},
        std::make_shared<DraftContextCopyCuda>(default_stream(Device::gpu)),
        {d, s});
    *out = reinterpret_cast<mlx_array*>(new array(std::move(outputs[0])));
    return true;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "mlx_draft_context_copy (cuda): %s\n", e.what());
    return false;
  }
}

}  // namespace mlx_node_internal

#endif  // MLX_NODE_CUDA_ENABLED
