// In-place KV row store for the flat Qwen3.5 cache: one Metal dispatch
// writes verify-block K and V rows (plus int8 scales) into the cache buffers
// at their write offsets (Splash `verify_attention_*_store`, Apache-2.0; see
// THIRD_PARTY_NOTICES). The outputs alias the cache inputs' buffers — the
// caller owns those buffers and replaces its handles with the outputs — so
// the slice_update copies become one dispatch. Up to four tensors bind
// directly (one layer); more go through a GPU-address table so every
// full-attention layer of a verify block is stored by ONE dispatch.

#include "mlx_common.h"

#include <cstdio>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef MLX_NODE_METAL_ENABLED
#include "mlx/backend/gpu/copy.h"
#include "mlx/backend/metal/device.h"
#include "mlx/backend/metal/jit/includes.h"
#include "mlx/fast_primitives.h"
#include "mlx_test_counters.h"
#elif defined(MLX_NODE_CUDA_ENABLED)
#include "mlx/backend/cuda/cuda.h"
#endif

namespace {

#ifdef MLX_NODE_METAL_ENABLED
constexpr int kMaxBoundTensors = 4;
constexpr int kMaxTensors = 256;

using namespace mlx::core;

const char* kKvStoreBody =
#include "metal/common/kv_store_rows.metal.inc"
    ;

const char* kQ4KEmbedBody =
#include "metal/common/q4k_embed.metal.inc"
    ;

const char* kQ6KEmbedBody =
#include "metal/common/q6k_embed.metal.inc"
    ;

const char* kIQ4XSEmbedBody =
#include "metal/common/iq4xs_embed.metal.inc"
    ;

// Zero-size shared-buffer alias preserving `arr.offset()` verbatim, Metal
// residency, intra-encoder RAW/WAR/WAW barriers, cross-CB fences, tracing,
// and debug-graph verification while charging 0 to
// `CommandEncoder::buffer_sizes_` and avoiding `restore_input_budget` on
// repeated bindings in the same CB.
inline array zero_budget_alias(const array& arr) {
  array view(Shape{0}, arr.dtype(), nullptr, {});
  view.copy_shared_buffer(arr, Strides{1}, arr.flags(), /*data_size=*/0,
                          /*offset=*/0);
  return view;
}

inline void bind_inplace_output(metal::CommandEncoder& enc, const array& arr,
                                int slot) {
  array view = zero_budget_alias(arr);
  enc.set_output_array(view, slot);
}

inline array ensure_row_contiguous_metal(const array& x, const Stream& s) {
  if (!x.flags().row_contiguous) {
    array x_copy = contiguous_copy_gpu(x, s);
    metal::get_command_encoder(s).add_temporary(x_copy);
    return x_copy;
  }
  return x;
}

// Mirrors `KvStoreParams` in the kernel source.
struct KvStoreParams {
  int tensors;
  int rows;
  int offset;
  int batch;
  int heads;
  int dims[kMaxBoundTensors];
  int itemsize[kMaxBoundTensors];
  uint32_t elems[kMaxBoundTensors];
  int64_t src_strides[kMaxBoundTensors][4];
  int64_t dst_strides[kMaxBoundTensors][4];
};

// Mirrors `KvStoreTensor` in the kernel source.
struct KvStoreTensor {
  uint64_t dst;
  uint64_t src;
  int64_t src_strides[4];
  int64_t dst_strides[4];
  uint32_t elems;
  int32_t itemsize;
  int32_t dims;
  int32_t rows;
  int32_t heads;
  int32_t offset;
};
static_assert(sizeof(KvStoreTensor) == 104, "KvStoreTensor layout");

// Mirrors `KvWindowTailBatchedParams` in the kernel source.
struct KvWindowTailBatchedParams {
  int32_t num_lanes;
  int32_t rows;
  int32_t heads;
  int32_t dims;
  uint32_t elems_per_lane;
  int32_t _pad;
  int32_t offsets[8];
  int64_t src_k_strides[4];
  int64_t src_v_strides[4];
  int64_t dst_k_strides[8][4];
  int64_t dst_v_strides[8][4];
};
static_assert(sizeof(KvWindowTailBatchedParams) == 632 &&
                  alignof(KvWindowTailBatchedParams) == 8,
              "KvWindowTailBatchedParams layout");

MTL::ComputePipelineState* kv_store_pipeline(metal::Device& device,
                                             bool table) {
  auto* library = device.get_library("mlx_node_kv_store_rows", [] {
    return std::string(metal::utils()) + kKvStoreBody;
  });
  return device.get_kernel(
      table ? "mlx_node_kv_store_rows_table" : "mlx_node_kv_store_rows",
      library);
}

MTL::ComputePipelineState* kv_store_window_tail_batched_pipeline(
    metal::Device& device) {
  auto* library = device.get_library("mlx_node_kv_store_rows", [] {
    return std::string(metal::utils()) + kKvStoreBody;
  });
  return device.get_kernel("mlx_node_kv_store_window_tail_batched", library);
}

uint64_t gpu_address(const array& a) {
  return static_cast<const MTL::Buffer*>(a.buffer().ptr())->gpuAddress() +
      a.offset();
}

// Inputs: n cache buffers, then the n row blocks. Outputs: the n caches,
// aliasing the inputs' buffers.
class KvStoreRows final : public fast::Custom {
 public:
  KvStoreRows(Stream stream, std::vector<int> offsets, bool bound)
      : Custom(stream,
               [](std::vector<array>) -> std::vector<array> {
                 throw std::runtime_error("KvStoreRows has no fallback");
               }),
        offsets_(std::move(offsets)), bound_(bound) {}

  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error("KvStoreRows requires Metal");
  }

  void eval_gpu(const std::vector<array>& inputs,
                std::vector<array>& outputs) override {
    bridge_testing::record("kv_store_rows");
    const int tensors = int(offsets_.size());
    std::vector<KvStoreTensor> table(tensors);
    uint32_t max_elems = 0;
    for (int i = 0; i < tensors; ++i) {
      const auto& dst = inputs[i];
      const auto& src = inputs[tensors + i];
      auto& out = outputs[i];
      out.copy_shared_buffer(dst);
      // Scales are [B, H, T]; treat them as D = 1.
      const int nd = src.ndim();
      const int d = nd == 4 ? src.shape(3) : 1;
      if (dst.shape(0) != src.shape(0) || dst.shape(1) != src.shape(1) ||
          dst.ndim() != nd || (nd == 4 && dst.shape(3) != d) ||
          offsets_[i] + src.shape(2) > dst.shape(2) ||
          dst.itemsize() != src.itemsize()) {
        throw std::runtime_error("KvStoreRows: block does not fit the cache");
      }
      auto& t = table[i];
      t.dst = gpu_address(out);
      t.src = gpu_address(src);
      t.elems = uint32_t(src.size());
      t.itemsize = int32_t(src.itemsize());
      t.dims = d;
      t.rows = src.shape(2);
      t.heads = src.shape(1);
      t.offset = offsets_[i];
      for (int a = 0; a < 3; ++a) {
        t.src_strides[a] = src.strides(a);
        t.dst_strides[a] = dst.strides(a);
      }
      t.src_strides[3] = nd == 4 ? src.strides(3) : 0;
      t.dst_strides[3] = nd == 4 ? dst.strides(3) : 0;
      max_elems = std::max(max_elems, t.elems);
    }
    auto& stream = this->stream();
    auto& device = metal::device(stream.device);
    auto& encoder = metal::get_command_encoder(stream);
    if (bound_) {
      KvStoreParams p{};
      p.tensors = tensors;
      p.offset = offsets_[0];
      p.rows = table[0].rows;
      p.batch = inputs[tensors].shape(0);
      p.heads = table[0].heads;
      for (int i = 0; i < tensors; ++i) {
        p.dims[i] = table[i].dims;
        p.itemsize[i] = table[i].itemsize;
        p.elems[i] = table[i].elems;
        for (int a = 0; a < 4; ++a) {
          p.src_strides[i][a] = table[i].src_strides[a];
          p.dst_strides[i][a] = table[i].dst_strides[a];
        }
      }
      encoder.set_compute_pipeline_state(kv_store_pipeline(device, false));
      for (int i = 0; i < kMaxBoundTensors; ++i) {
        const int j = std::min(i, tensors - 1);
        bind_inplace_output(encoder, outputs[j], i);
        encoder.set_input_array(inputs[tensors + j], kMaxBoundTensors + i);
      }
      encoder.set_bytes(p, 2 * kMaxBoundTensors);
    } else {
      // The kernel reads every buffer through the table; bind each array
      // on a slot the kernel ignores so the encoder still tracks residency,
      // barriers and cross-command fences for it.
      constexpr int kTrackSlot = 1;
      array bytes(Shape{int(sizeof(KvStoreTensor)) * tensors}, uint8,
                  nullptr, {});
      bytes.set_data(allocator::malloc(bytes.nbytes()));
      std::memcpy(bytes.data<uint8_t>(), table.data(), bytes.nbytes());
      encoder.add_temporary(bytes);
      encoder.set_compute_pipeline_state(kv_store_pipeline(device, true));
      encoder.set_input_array(bytes, 0);
      for (int i = 0; i < tensors; ++i) {
        bind_inplace_output(encoder, outputs[i], kTrackSlot);
        encoder.set_input_array(inputs[tensors + i], kTrackSlot);
      }
    }
    encoder.dispatch_threads(MTL::Size(max_elems, tensors, 1),
                             MTL::Size(256, 1, 1));
  }

  std::vector<array> vjp(const std::vector<array>&, const std::vector<array>&,
                         const std::vector<int>&,
                         const std::vector<array>&) override {
    throw std::runtime_error("KvStoreRows is inference-only");
  }

  DEFINE_NAME(KvStoreRows)

  bool is_equivalent(const Primitive& other) const override {
    const auto& o = static_cast<const KvStoreRows&>(other);
    return offsets_ == o.offsets_ && bound_ == o.bound_;
  }

 private:
  std::vector<int> offsets_;
  bool bound_;
};

// A draft proposal writes into the reserved tail of each live window. The
// window views are explicit graph inputs, so both their physical offset and
// live length change on a shapeless replay without baking host offsets into
// the tape. Return full buffers as well as views to preserve the dependency
// from the proposal store to the next accepted-context append.
class KvStoreWindowTail final : public fast::Custom {
 public:
  explicit KvStoreWindowTail(Stream stream)
      : Custom(stream, [](std::vector<array>) -> std::vector<array> {
          throw std::runtime_error("KvStoreWindowTail has no fallback");
        }) {}
  DEFINE_NAME(KvStoreWindowTail)
  bool is_equivalent(const Primitive&) const override { return true; }
  std::vector<Shape> output_shapes(const std::vector<array>& in) override {
    return {in[0].shape(), in[1].shape(), in[2].shape(), in[3].shape()};
  }
  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error("KvStoreWindowTail requires Metal");
  }
  void eval_gpu(const std::vector<array>& in, std::vector<array>& out) override {
    // Validate every destination before recording any write. A malformed
    // replay fails closed rather than partially overwriting a prefix.
    for (int i = 0; i < 2; ++i) {
      const auto& full = in[i];
      const auto& view = in[2 + i];
      const auto& block = in[4 + i];
      if (full.ndim() != 4 || view.ndim() != 4 || block.ndim() != 4) {
        throw std::invalid_argument("KvStoreWindowTail: replay rank changed");
      }
      const auto row_bytes = size_t(full.shape(3)) * full.itemsize();
      if (full.dtype() != bfloat16 || view.dtype() != bfloat16 ||
          block.dtype() != bfloat16 || full.shape(0) != 1 ||
          !full.flags().row_contiguous || full.shape(0) != view.shape(0) ||
          full.shape(1) != view.shape(1) || full.shape(3) != view.shape(3) ||
          full.shape(0) != block.shape(0) || full.shape(1) != block.shape(1) ||
          full.shape(3) != block.shape(3) || block.shape(2) < 1 ||
          block.shape(2) > view.shape(2) ||
          full.buffer().ptr() != view.buffer().ptr() ||
          view.strides() != full.strides() || view.offset() < full.offset() ||
          row_bytes == 0 || (view.offset() - full.offset()) % row_bytes != 0 ||
          (view.offset() - full.offset()) / row_bytes + view.shape(2) >
              size_t(full.shape(2)) ||
          full.buffer().ptr() == block.buffer().ptr()) {
        throw std::invalid_argument("KvStoreWindowTail: invalid window alias or block");
      }
    }
    // K and V copies share a dispatch; neither source may alias the other destination.
    if (in[0].buffer().ptr() == in[1].buffer().ptr() ||
        in[0].buffer().ptr() == in[5].buffer().ptr() ||
        in[1].buffer().ptr() == in[4].buffer().ptr() ||
        in[2].shape() != in[3].shape() || in[4].shape() != in[5].shape()) {
      throw std::invalid_argument("KvStoreWindowTail: K/V geometry or ownership differs");
    }
    for (int i = 0; i < 4; ++i) out[i].copy_shared_buffer(in[i]);
    KvStoreParams p{};
    p.tensors = 2;
    p.rows = in[4].shape(2);
    p.offset = in[2].shape(2) - p.rows;
    p.batch = 1;
    p.heads = in[4].shape(1);
    uint32_t max_elems = 0;
    for (int i = 0; i < 2; ++i) {
      p.dims[i] = in[4 + i].shape(3);
      p.itemsize[i] = in[4 + i].itemsize();
      p.elems[i] = in[4 + i].size();
      max_elems = std::max(max_elems, p.elems[i]);
      for (int a = 0; a < 4; ++a) {
        p.src_strides[i][a] = in[4 + i].strides(a);
        p.dst_strides[i][a] = in[2 + i].strides(a);
      }
    }
    auto& encoder = metal::get_command_encoder(stream());
    encoder.set_compute_pipeline_state(kv_store_pipeline(metal::device(stream().device), false));
    for (int i = 0; i < kMaxBoundTensors; ++i) {
      const int j = i % 2;
      bind_inplace_output(encoder, out[2 + j], i);
      encoder.set_input_array(in[4 + j], kMaxBoundTensors + i);
    }
    encoder.set_bytes(p, 2 * kMaxBoundTensors);
    // Full aliases are returned too; make their write dependency visible to
    // command-buffer hazard tracking even though the kernel addresses views.
    bind_inplace_output(encoder, out[0], 9);
    bind_inplace_output(encoder, out[1], 9);
    encoder.dispatch_threads(MTL::Size(max_elems, 2, 1), MTL::Size(256, 1, 1));
  }
  std::vector<array> vjp(const std::vector<array>&, const std::vector<array>&,
                         const std::vector<int>&, const std::vector<array>&) override {
    throw std::runtime_error("KvStoreWindowTail is inference-only");
  }
};

// Batched multi-lane draft proposal tail store: writes all `num_lanes` (1..=8)
// lanes' new K/V rows from `[num_lanes, H, T, D]` blocks directly into each
// lane's `[1, H, view_len_l, D]` ring/window tail in ONE Metal dispatch with
// zero Slice/Copy views and zero CB budget charge on persistent buffers.
class KvStoreWindowTailBatched final : public fast::Custom {
 public:
  KvStoreWindowTailBatched(Stream stream, int num_lanes)
      : Custom(stream,
               [](std::vector<array>) -> std::vector<array> {
                 throw std::runtime_error(
                     "KvStoreWindowTailBatched has no fallback");
               }),
        num_lanes_(num_lanes) {}
  DEFINE_NAME(KvStoreWindowTailBatched)
  bool is_equivalent(const Primitive& other) const override {
    const auto* rhs = dynamic_cast<const KvStoreWindowTailBatched*>(&other);
    return rhs && rhs->num_lanes_ == num_lanes_;
  }
  std::vector<Shape> output_shapes(const std::vector<array>& in) override {
    std::vector<Shape> shapes;
    shapes.reserve(static_cast<size_t>(4 * num_lanes_));
    for (int j = 0; j < 4 * num_lanes_; ++j) {
      shapes.push_back(in[j].shape());
    }
    return shapes;
  }
  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error("KvStoreWindowTailBatched requires Metal");
  }
  void eval_gpu(const std::vector<array>& in,
                std::vector<array>& out) override {
    const int n = num_lanes_;
    if (n < 1 || n > 8 || in.size() != static_cast<size_t>(4 * n + 2) ||
        out.size() != static_cast<size_t>(4 * n)) {
      throw std::invalid_argument(
          "KvStoreWindowTailBatched: arity mismatch");
    }
    const auto& block_k = in[4 * n];
    const auto& block_v = in[4 * n + 1];
    if (block_k.ndim() != 4 || block_v.ndim() != 4 ||
        block_k.dtype() != bfloat16 || block_v.dtype() != bfloat16 ||
        block_k.shape(0) != n || block_k.shape() != block_v.shape() ||
        block_k.shape(1) < 1 || block_k.shape(2) < 1 || block_k.shape(3) < 1 ||
        (block_k.offset() % 2) != 0 || (block_v.offset() % 2) != 0) {
      throw std::invalid_argument(
          "KvStoreWindowTailBatched: invalid block shape or alignment");
    }
    const int heads = block_k.shape(1);
    const int rows = block_k.shape(2);
    const int dims = block_k.shape(3);
    const size_t elems_per_lane_sz =
        size_t(heads) * size_t(rows) * size_t(dims);
    if (elems_per_lane_sz == 0 ||
        elems_per_lane_sz > std::numeric_limits<uint32_t>::max()) {
      throw std::invalid_argument(
          "KvStoreWindowTailBatched: lane element count overflow");
    }
    const void* bk_ptr = block_k.buffer().ptr();
    const void* bv_ptr = block_v.buffer().ptr();
    const void* seen_ptrs[16]{};
    int seen_count = 0;

    // Validate every destination before recording any write.
    for (int l = 0; l < n; ++l) {
      const int base = 4 * l;
      for (int kv = 0; kv < 2; ++kv) {
        const auto& full = in[base + kv];
        const auto& view = in[base + 2 + kv];
        if (full.ndim() != 4 || view.ndim() != 4 ||
            full.dtype() != bfloat16 || view.dtype() != bfloat16 ||
            full.shape(0) != 1 || !full.flags().row_contiguous ||
            view.shape(0) != 1 || full.shape(1) != view.shape(1) ||
            full.shape(3) != view.shape(3) || full.shape(1) != heads ||
            full.shape(3) != dims || rows > view.shape(2) ||
            full.buffer().ptr() != view.buffer().ptr() ||
            view.strides() != full.strides() || view.offset() < full.offset() ||
            (view.offset() % 2) != 0) {
          throw std::invalid_argument(
              "KvStoreWindowTailBatched: invalid window alias or shape");
        }
        const auto row_bytes = size_t(dims) * full.itemsize();
        if (row_bytes == 0 ||
            (view.offset() - full.offset()) % row_bytes != 0 ||
            (view.offset() - full.offset()) / row_bytes +
                    size_t(view.shape(2)) >
                size_t(full.shape(2))) {
          throw std::invalid_argument(
              "KvStoreWindowTailBatched: view out of full buffer bounds");
        }
        const void* fp = full.buffer().ptr();
        if (fp == bk_ptr || fp == bv_ptr) {
          throw std::invalid_argument(
              "KvStoreWindowTailBatched: window aliases source block");
        }
        for (int j = 0; j < seen_count; ++j) {
          if (seen_ptrs[j] == fp) {
            throw std::invalid_argument(
                "KvStoreWindowTailBatched: duplicate window buffer across lanes");
          }
        }
        seen_ptrs[seen_count++] = fp;
      }
      if (in[base + 2].shape() != in[base + 3].shape()) {
        throw std::invalid_argument(
            "KvStoreWindowTailBatched: mismatched K/V view shapes");
      }
    }

    for (int j = 0; j < 4 * n; ++j) {
      out[j].copy_shared_buffer(in[j]);
    }

    KvWindowTailBatchedParams p{};
    p.num_lanes = n;
    p.rows = rows;
    p.heads = heads;
    p.dims = dims;
    p.elems_per_lane = static_cast<uint32_t>(elems_per_lane_sz);
    for (int a = 0; a < 4; ++a) {
      p.src_k_strides[a] = block_k.strides(a);
      p.src_v_strides[a] = block_v.strides(a);
    }
    for (int l = 0; l < n; ++l) {
      const auto& vk = out[4 * l + 2];
      const auto& vv = out[4 * l + 3];
      p.offsets[l] = vk.shape(2) - rows;
      for (int a = 0; a < 4; ++a) {
        p.dst_k_strides[l][a] = vk.strides(a);
        p.dst_v_strides[l][a] = vv.strides(a);
      }
    }

    auto* pipe =
        kv_store_window_tail_batched_pipeline(metal::device(stream().device));
    if (!pipe) {
      throw std::runtime_error(
          "KvStoreWindowTailBatched: Metal pipeline unavailable");
    }
    auto& encoder = metal::get_command_encoder(stream());
    encoder.set_compute_pipeline_state(pipe);
    for (int l = 0; l < 8; ++l) {
      const int j = l < n ? l : 0;
      bind_inplace_output(encoder, out[4 * j + 2], l);
      bind_inplace_output(encoder, out[4 * j + 3], 8 + l);
    }
    encoder.set_input_array(block_k, 16);
    encoder.set_input_array(block_v, 17);
    encoder.set_bytes(p, 18);
    // Register full-buffer aliases for command-buffer hazard tracking and
    // debug verification even though the kernel addresses views.
    for (int l = 0; l < n; ++l) {
      bind_inplace_output(encoder, out[4 * l], 19);
      bind_inplace_output(encoder, out[4 * l + 1], 19);
    }
    encoder.dispatch_threads(
        MTL::Size(elems_per_lane_sz, static_cast<size_t>(2 * n), 1),
        MTL::Size(256, 1, 1));
  }
  std::vector<array> vjp(const std::vector<array>&, const std::vector<array>&,
                         const std::vector<int>&,
                         const std::vector<array>&) override {
    throw std::runtime_error("KvStoreWindowTailBatched is inference-only");
  }

 private:
  int num_lanes_;
};

// The pooled index keys of complete blocks into a page pool's index plane
// (Splash `block_indexer_pool` through `indexer_index_keys`): row r goes to
// plane row `slots[r]` of the `[blocks * index_rows, dim]` plane, in place:
//   - 2-byte plane (bf16 or f16) with matching rows: copies element bits.
//   - 1-byte plane (uint8 FP8 E4M3FN) with bf16 rows: round-to-nearest-even
//     FP8 E4M3FN encode (clamp [-448, 448], NaN -> 0x00, zero -> 0x00).
// Inputs: plane, rows `[n, dim]`, int32 slots `[n]`. The output aliases the
// plane.
class PagedIndexStore final : public fast::Custom {
 public:
  explicit PagedIndexStore(Stream stream, bool is_fp8 = false)
      : Custom(stream, [](std::vector<array>) -> std::vector<array> {
          throw std::runtime_error("PagedIndexStore has no fallback");
        }),
        is_fp8_(is_fp8) {}
  DEFINE_NAME(PagedIndexStore)
  bool is_equivalent(const Primitive& other) const override {
    const auto* rhs = dynamic_cast<const PagedIndexStore*>(&other);
    return rhs && rhs->is_fp8_ == is_fp8_;
  }
  std::vector<Shape> output_shapes(const std::vector<array>& in) override {
    return {in[0].shape()};
  }
  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error("PagedIndexStore requires Metal");
  }
  void eval_gpu(const std::vector<array>& in, std::vector<array>& out) override {
    const auto& plane = in[0];
    const auto& rows = in[1];
    const auto& slots = in[2];
    const bool is_fp8 = (plane.dtype() == uint8);
    if (is_fp8 && rows.dtype() != bfloat16) {
      throw std::invalid_argument(
          "PagedIndexStore: uint8 FP8 plane requires bfloat16 rows");
    }
    const uint32_t dim = static_cast<uint32_t>(rows.shape(1));
    const uint32_t count = static_cast<uint32_t>(rows.shape(0));
    if (count > 0u && dim == 0u) {
      throw std::invalid_argument(
          "PagedIndexStore: non-empty rows with dim == 0");
    }
    if (count > 0u) {
      const int64_t capacity = static_cast<int64_t>(plane.size()) / dim;
      const int32_t* ids = slots.data<int32_t>();
      for (size_t i = 0; i < slots.size(); ++i) {
        if (ids[i] < 0 || ids[i] >= capacity) {
          throw std::invalid_argument(
              "PagedIndexStore: an index slot lies outside the plane");
        }
      }
    }
    out[0].copy_shared_buffer(plane);
    if (count == 0u || dim == 0u) {
      return;
    }
    auto& device = metal::device(stream().device);
    auto* library = device.get_library("mlx_node_paged_index_store", [] {
      return std::string(R"(
#include <metal_stdlib>
using namespace metal;

inline uint8_t qwen4_fp8_e4m3_encode(float v) {
  const uint32_t fp8_max = 543u << 21u;
  const uint32_t denorm_mask = 141u << 23u;
  uint32_t f_bits = as_type<uint32_t>(v);
  const uint32_t sign = f_bits & 0x80000000u;
  f_bits ^= sign;
  if (f_bits > 0x7F800000u) {
    return 0x00u;
  }
  uint8_t bits;
  if (f_bits >= fp8_max) {
    bits = 0x7Eu;
  } else if (f_bits < (121u << 23u)) {
    f_bits = as_type<uint32_t>(
        as_type<float>(f_bits) + as_type<float>(denorm_mask));
    bits = static_cast<uint8_t>(f_bits - denorm_mask);
  } else {
    const uint8_t mant_odd = static_cast<uint8_t>((f_bits >> 20u) & 1u);
    f_bits += (static_cast<uint32_t>(7 - 127) << 23u) + 0x7FFFFu;
    f_bits += mant_odd;
    bits = static_cast<uint8_t>(f_bits >> 20u);
  }
  return (bits == 0u) ? 0x00u : static_cast<uint8_t>(bits | (sign >> 24u));
}

[[kernel]] void mlx_node_paged_index_store(
    device ushort* plane [[buffer(0)]],
    const device ushort* rows [[buffer(1)]],
    const device int* slots [[buffer(2)]],
    constant uint& dim [[buffer(3)]],
    constant uint& count [[buffer(4)]],
    uint i [[thread_position_in_grid]]) {
  if (i >= count * dim) return;
  plane[ulong(slots[i / dim]) * dim + i % dim] = rows[i];
}

[[kernel]] void mlx_node_paged_index_store_fp8(
    device uchar* plane [[buffer(0)]],
    const device bfloat* rows [[buffer(1)]],
    const device int* slots [[buffer(2)]],
    constant uint& dim [[buffer(3)]],
    constant uint& count [[buffer(4)]],
    uint i [[thread_position_in_grid]]) {
  if (ulong(i) >= ulong(count) * ulong(dim)) return;
  const uint r = i / dim;
  const uint d = i % dim;
  plane[ulong(slots[r]) * ulong(dim) + ulong(d)] =
      qwen4_fp8_e4m3_encode(float(rows[i]));
}
)");
    });
    auto& encoder = metal::get_command_encoder(stream());
    const char* kernel_name = is_fp8
        ? "mlx_node_paged_index_store_fp8"
        : "mlx_node_paged_index_store";
    encoder.set_compute_pipeline_state(device.get_kernel(kernel_name, library));
    // Bind persistent index plane in-place without charging full pool size to
    // CommandEncoder::buffer_sizes_, while preserving intra-encoder WAW/WAR/RAW
    // barriers (`prev_outputs_` & `prev_inputs_`), cross-CB fences, and residency.
    bind_inplace_output(encoder, out[0], 0);
    encoder.set_input_array(rows, 1);
    encoder.set_input_array(slots, 2);
    encoder.set_bytes(dim, 3);
    encoder.set_bytes(count, 4);
    encoder.dispatch_threads(MTL::Size(size_t(dim) * count, 1, 1),
                             MTL::Size(256, 1, 1));
  }
  std::vector<array> vjp(const std::vector<array>&, const std::vector<array>&,
                         const std::vector<int>&, const std::vector<array>&) override {
    throw std::runtime_error("PagedIndexStore is inference-only");
  }

 private:
  bool is_fp8_;
};

// Mirrors `Q4KEmbedParams` in `q4k_embed.metal.inc`.
struct Q4KEmbedParams {
  uint32_t num_tokens;
  uint32_t vocab;
  uint32_t k;
  uint32_t flags;
};
static_assert(sizeof(Q4KEmbedParams) == 16, "Q4KEmbedParams layout");

MTL::ComputePipelineState* q4k_embed_pipeline(metal::Device& device,
                                              Dtype out_dtype) {
  auto* library = device.get_library("mlx_node_q4k_embed", [] {
    return std::string(metal::utils()) + kQ4KEmbedBody;
  });
  const char* name = out_dtype == bfloat16 ? "mlx_node_q4k_embed_bf16"
                     : out_dtype == float16 ? "mlx_node_q4k_embed_f16"
                                            : "mlx_node_q4k_embed_f32";
  return device.get_kernel(name, library);
}

// 1-dispatch zero-budget Q4_K embedding lookup (row-major / Tiled64, standard
// Q4_K / uniform Q4_KU). Inputs: (ids, w, scales, biases); Output:
// `[...ids.shape, K]` in `out_dtype`. Binds the large packed table and
// companion tensors through `zero_budget_alias` so repeated lookups in one CB
// (e.g. target verify + draft decode-ahead) never charge `buffer_sizes_` or
// trigger `restore_input_budget` CB splits.
class Q4KEmbeddingLookup final : public fast::Custom {
 public:
  Q4KEmbeddingLookup(Stream stream, bool is_tiled64, bool is_uniform, int k,
                     Dtype out_dtype)
      : Custom(stream,
               [](std::vector<array>) -> std::vector<array> {
                 throw std::runtime_error("Q4KEmbeddingLookup has no fallback");
               }),
        is_tiled64_(is_tiled64),
        is_uniform_(is_uniform),
        k_(k),
        out_dtype_(out_dtype) {}

  DEFINE_NAME(Q4KEmbeddingLookup)

  bool is_equivalent(const Primitive& other) const override {
    const auto& o = static_cast<const Q4KEmbeddingLookup&>(other);
    return is_tiled64_ == o.is_tiled64_ && is_uniform_ == o.is_uniform_ &&
        k_ == o.k_ && out_dtype_ == o.out_dtype_;
  }

  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    auto out_shape = inputs[0].shape();
    out_shape.push_back(k_);
    return {std::move(out_shape)};
  }

  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error("Q4KEmbeddingLookup requires Metal");
  }

  void eval_gpu(const std::vector<array>& inputs,
                std::vector<array>& outputs) override {
    const auto& ids_in = inputs[0];
    const auto& w_in = inputs[1];
    const auto& scales_in = inputs[2];
    const auto& biases_in = inputs[3];
    auto& out = outputs[0];

    if (ids_in.dtype() != int32 && ids_in.dtype() != uint32) {
      throw std::invalid_argument(
          "Q4KEmbeddingLookup: ids must be int32 or uint32");
    }
    if (w_in.ndim() != 2 || w_in.dtype() != uint32 || w_in.shape(0) <= 0 ||
        w_in.shape(1) != k_ / 8) {
      throw std::invalid_argument("Q4KEmbeddingLookup: invalid weight shape/dtype");
    }
    const int vocab = w_in.shape(0);
    if (is_tiled64_ && (vocab % 64 != 0)) {
      throw std::invalid_argument(
          "Q4KEmbeddingLookup: Tiled64 requires vocab % 64 == 0");
    }
    if (is_uniform_) {
      if (biases_in.ndim() != 2 || biases_in.dtype() != float32 ||
          biases_in.shape(0) != vocab || biases_in.shape(1) != k_ / 128) {
        throw std::invalid_argument(
            "Q4KEmbeddingLookup: uniform mode requires float32 [vocab, K/128] biases");
      }
    } else {
      if (scales_in.ndim() != 2 || scales_in.dtype() != uint8 ||
          scales_in.shape(0) != vocab || scales_in.shape(1) != k_ / 16) {
        throw std::invalid_argument(
            "Q4KEmbeddingLookup: standard mode requires uint8 [vocab, K/16] scales");
      }
      if (biases_in.ndim() != 2 || biases_in.dtype() != float16 ||
          biases_in.shape(0) != vocab || biases_in.shape(1) != k_ / 128) {
        throw std::invalid_argument(
            "Q4KEmbeddingLookup: standard mode requires float16 [vocab, K/128] biases");
      }
    }
    if (out.dtype() != bfloat16 && out.dtype() != float16 &&
        out.dtype() != float32) {
      throw std::invalid_argument(
          "Q4KEmbeddingLookup: out_dtype must be bfloat16, float16, or float32");
    }

    out.set_data(allocator::malloc(out.nbytes()));
    const size_t num_tokens = ids_in.size();
    if (num_tokens == 0) {
      return;
    }
    if (num_tokens > static_cast<size_t>(std::numeric_limits<uint32_t>::max())) {
      throw std::invalid_argument("Q4KEmbeddingLookup: too many tokens");
    }

    auto& s = stream();
    // Ensure row-contiguity BEFORE setting pipeline state because
    // `contiguous_copy_gpu` dispatches onto the same CommandEncoder.
    array ids = ensure_row_contiguous_metal(ids_in, s);
    array w = ensure_row_contiguous_metal(w_in, s);
    array biases = ensure_row_contiguous_metal(biases_in, s);
    array scales = is_uniform_
        ? biases
        : ensure_row_contiguous_metal(scales_in, s);

    auto& device = metal::device(s.device);
    auto& encoder = metal::get_command_encoder(s);
    auto* pipeline = q4k_embed_pipeline(device, out.dtype());
    encoder.set_compute_pipeline_state(pipeline);
    encoder.set_input_array(ids, 0);
    encoder.set_input_array(zero_budget_alias(w), 1);
    encoder.set_input_array(zero_budget_alias(scales), 2);
    encoder.set_input_array(zero_budget_alias(biases), 3);
    encoder.set_output_array(out, 4);

    Q4KEmbedParams params{
        static_cast<uint32_t>(num_tokens),
        static_cast<uint32_t>(vocab),
        static_cast<uint32_t>(k_),
        (is_tiled64_ ? 1u : 0u) | (is_uniform_ ? 2u : 0u) |
            (ids.dtype() == int32 ? 4u : 0u)};
    encoder.set_bytes(params, 5);

    const uint32_t half_k = static_cast<uint32_t>(k_ / 2);
    const uint32_t max_tg =
        static_cast<uint32_t>(pipeline->maxTotalThreadsPerThreadgroup());
    const uint32_t tg_x = std::min<uint32_t>(256u, std::min<uint32_t>(half_k, max_tg));
    encoder.dispatch_threads(MTL::Size(half_k, num_tokens, 1),
                             MTL::Size(tg_x, 1, 1));
  }

  std::vector<array> vjp(const std::vector<array>&, const std::vector<array>&,
                         const std::vector<int>&,
                         const std::vector<array>&) override {
    throw std::runtime_error("Q4KEmbeddingLookup is inference-only");
  }

 private:
  bool is_tiled64_;
  bool is_uniform_;
  int k_;
  Dtype out_dtype_;
};

// Mirrors `Q6KEmbedParams` in `q6k_embed.metal.inc`.
struct Q6KEmbedParams {
  uint32_t num_tokens;
  uint32_t vocab;
  uint32_t k;
  uint32_t flags;
};
static_assert(sizeof(Q6KEmbedParams) == 16, "Q6KEmbedParams layout");

MTL::ComputePipelineState* q6k_embed_pipeline(metal::Device& device,
                                              Dtype out_dtype) {
  auto* library = device.get_library("mlx_node_q6k_embed", [] {
    return std::string(metal::utils()) + kQ6KEmbedBody;
  });
  const char* name = out_dtype == bfloat16 ? "mlx_node_q6k_embed_bf16"
                     : out_dtype == float16 ? "mlx_node_q6k_embed_f16"
                                            : "mlx_node_q6k_embed_f32";
  return device.get_kernel(name, library);
}

// 1-dispatch zero-budget Q6_K embedding lookup (row-major / Tiled64).
// Inputs: (ids, w, scales, biases); Output: `[...ids.shape, K]` in `out_dtype`.
// Binds the large packed table and companion tensors through
// `zero_budget_alias` so repeated lookups in one CB (e.g. draft propose +
// target verify, or 8K prefill) never charge `buffer_sizes_` or trigger
// `reason="size"` CB splits.
class Q6KEmbeddingLookup final : public fast::Custom {
 public:
  Q6KEmbeddingLookup(Stream stream, bool is_tiled64, int k, Dtype out_dtype)
      : Custom(stream,
               [](std::vector<array>) -> std::vector<array> {
                 throw std::runtime_error("Q6KEmbeddingLookup has no fallback");
               }),
        is_tiled64_(is_tiled64),
        k_(k),
        out_dtype_(out_dtype) {}

  DEFINE_NAME(Q6KEmbeddingLookup)

  bool is_equivalent(const Primitive& other) const override {
    const auto& o = static_cast<const Q6KEmbeddingLookup&>(other);
    return is_tiled64_ == o.is_tiled64_ && k_ == o.k_ &&
        out_dtype_ == o.out_dtype_;
  }

  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    auto out_shape = inputs[0].shape();
    out_shape.push_back(k_);
    return {std::move(out_shape)};
  }

  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error("Q6KEmbeddingLookup requires Metal");
  }

  void eval_gpu(const std::vector<array>& inputs,
                std::vector<array>& outputs) override {
    const auto& ids_in = inputs[0];
    const auto& w_in = inputs[1];
    const auto& scales_in = inputs[2];
    const auto& biases_in = inputs[3];
    auto& out = outputs[0];

    if (ids_in.dtype() != int32 && ids_in.dtype() != uint32) {
      throw std::invalid_argument(
          "Q6KEmbeddingLookup: ids must be int32 or uint32");
    }
    if (k_ <= 0 || (k_ % 256) != 0) {
      throw std::invalid_argument(
          "Q6KEmbeddingLookup: k must be a positive multiple of 256");
    }
    if (w_in.ndim() != 2 || w_in.dtype() != uint32 || w_in.shape(0) <= 0 ||
        w_in.shape(1) != (k_ / 16) * 3) {
      throw std::invalid_argument(
          "Q6KEmbeddingLookup: invalid weight shape/dtype");
    }
    const int vocab = w_in.shape(0);
    if (is_tiled64_ && (vocab % 64 != 0)) {
      throw std::invalid_argument(
          "Q6KEmbeddingLookup: Tiled64 requires vocab % 64 == 0");
    }
    if (scales_in.ndim() != 2 || scales_in.dtype() != int8 ||
        scales_in.shape(0) != vocab || scales_in.shape(1) != k_ / 16) {
      throw std::invalid_argument(
          "Q6KEmbeddingLookup: requires int8 [vocab, K/16] scales");
    }
    if (biases_in.ndim() != 2 || biases_in.dtype() != float16 ||
        biases_in.shape(0) != vocab || biases_in.shape(1) != k_ / 256) {
      throw std::invalid_argument(
          "Q6KEmbeddingLookup: requires float16 [vocab, K/256] biases");
    }
    if (out.dtype() != bfloat16 && out.dtype() != float16 &&
        out.dtype() != float32) {
      throw std::invalid_argument(
          "Q6KEmbeddingLookup: out_dtype must be bfloat16, float16, or float32");
    }

    out.set_data(allocator::malloc(out.nbytes()));
    const size_t num_tokens = ids_in.size();
    if (num_tokens == 0) {
      return;
    }
    if (num_tokens > static_cast<size_t>(std::numeric_limits<uint32_t>::max())) {
      throw std::invalid_argument("Q6KEmbeddingLookup: too many tokens");
    }

    auto& s = stream();
    // Ensure row-contiguity BEFORE setting pipeline state because
    // `contiguous_copy_gpu` dispatches onto the same CommandEncoder.
    array ids = ensure_row_contiguous_metal(ids_in, s);
    array w = ensure_row_contiguous_metal(w_in, s);
    array scales = ensure_row_contiguous_metal(scales_in, s);
    array biases = ensure_row_contiguous_metal(biases_in, s);

    auto& device = metal::device(s.device);
    auto& encoder = metal::get_command_encoder(s);
    auto* pipeline = q6k_embed_pipeline(device, out.dtype());
    encoder.set_compute_pipeline_state(pipeline);
    encoder.set_input_array(ids, 0);
    encoder.set_input_array(zero_budget_alias(w), 1);
    encoder.set_input_array(zero_budget_alias(scales), 2);
    encoder.set_input_array(zero_budget_alias(biases), 3);
    encoder.set_output_array(out, 4);

    Q6KEmbedParams params{
        static_cast<uint32_t>(num_tokens),
        static_cast<uint32_t>(vocab),
        static_cast<uint32_t>(k_),
        (is_tiled64_ ? 1u : 0u) | (ids.dtype() == int32 ? 2u : 0u)};
    encoder.set_bytes(params, 5);

    const uint32_t quarter_k = static_cast<uint32_t>(k_ / 4);
    const uint32_t max_tg =
        static_cast<uint32_t>(pipeline->maxTotalThreadsPerThreadgroup());
    const uint32_t tg_x =
        std::min<uint32_t>(256u, std::min<uint32_t>(quarter_k, max_tg));
    encoder.dispatch_threads(MTL::Size(quarter_k, num_tokens, 1),
                             MTL::Size(tg_x, 1, 1));
  }

  std::vector<array> vjp(const std::vector<array>&, const std::vector<array>&,
                         const std::vector<int>&,
                         const std::vector<array>&) override {
    throw std::runtime_error("Q6KEmbeddingLookup is inference-only");
  }

 private:
  bool is_tiled64_;
  int k_;
  Dtype out_dtype_;
};

// Mirrors `IQ4XSEmbedParams` in `iq4xs_embed.metal.inc`.
struct IQ4XSEmbedParams {
  uint32_t num_tokens;
  uint32_t vocab;
  uint32_t k;
  uint32_t flags;
};
static_assert(sizeof(IQ4XSEmbedParams) == 16, "IQ4XSEmbedParams layout");

MTL::ComputePipelineState* iq4xs_embed_pipeline(metal::Device& device,
                                                Dtype out_dtype) {
  auto* library = device.get_library("mlx_node_iq4xs_embed", [] {
    return std::string(metal::utils()) + kIQ4XSEmbedBody;
  });
  const char* name = out_dtype == bfloat16 ? "mlx_node_iq4xs_embed_bf16"
                     : out_dtype == float16 ? "mlx_node_iq4xs_embed_f16"
                                            : "mlx_node_iq4xs_embed_f32";
  return device.get_kernel(name, library);
}

// 1-dispatch zero-budget IQ4_XS embedding lookup (row-major / Tiled64).
// Inputs: (ids, w, scales, biases); Output: `[...ids.shape, K]` in `out_dtype`.
// Binds the large packed table and companion tensors through
// `zero_budget_alias` so repeated lookups in one CB never charge
// `buffer_sizes_` or trigger `reason="size"` CB splits.
class IQ4XSEmbeddingLookup final : public fast::Custom {
 public:
  IQ4XSEmbeddingLookup(Stream stream, bool is_tiled64, int k, Dtype out_dtype)
      : Custom(stream,
               [](std::vector<array>) -> std::vector<array> {
                 throw std::runtime_error(
                     "IQ4XSEmbeddingLookup has no fallback");
               }),
        is_tiled64_(is_tiled64),
        k_(k),
        out_dtype_(out_dtype) {}

  DEFINE_NAME(IQ4XSEmbeddingLookup)

  bool is_equivalent(const Primitive& other) const override {
    const auto& o = static_cast<const IQ4XSEmbeddingLookup&>(other);
    return is_tiled64_ == o.is_tiled64_ && k_ == o.k_ &&
        out_dtype_ == o.out_dtype_;
  }

  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    auto out_shape = inputs[0].shape();
    out_shape.push_back(k_);
    return {std::move(out_shape)};
  }

  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error("IQ4XSEmbeddingLookup requires Metal");
  }

  void eval_gpu(const std::vector<array>& inputs,
                std::vector<array>& outputs) override {
    const auto& ids_in = inputs[0];
    const auto& w_in = inputs[1];
    const auto& scales_in = inputs[2];
    const auto& biases_in = inputs[3];
    auto& out = outputs[0];

    if (ids_in.dtype() != int32 && ids_in.dtype() != uint32) {
      throw std::invalid_argument(
          "IQ4XSEmbeddingLookup: ids must be int32 or uint32");
    }
    if (k_ <= 0 || (k_ % 256) != 0) {
      throw std::invalid_argument(
          "IQ4XSEmbeddingLookup: k must be a positive multiple of 256");
    }
    if (w_in.ndim() != 2 || w_in.dtype() != uint32 || w_in.shape(0) <= 0 ||
        w_in.shape(1) != k_ / 8) {
      throw std::invalid_argument(
          "IQ4XSEmbeddingLookup: invalid weight shape/dtype");
    }
    const int vocab = w_in.shape(0);
    if (is_tiled64_ && (vocab % 64 != 0)) {
      throw std::invalid_argument(
          "IQ4XSEmbeddingLookup: Tiled64 requires vocab % 64 == 0");
    }
    if (scales_in.ndim() != 2 || scales_in.dtype() != int8 ||
        scales_in.shape(0) != vocab || scales_in.shape(1) != k_ / 32) {
      throw std::invalid_argument(
          "IQ4XSEmbeddingLookup: requires int8 [vocab, K/32] scales");
    }
    if (biases_in.ndim() != 2 || biases_in.dtype() != float16 ||
        biases_in.shape(0) != vocab || biases_in.shape(1) != k_ / 256) {
      throw std::invalid_argument(
          "IQ4XSEmbeddingLookup: requires float16 [vocab, K/256] biases");
    }
    if (out.dtype() != bfloat16 && out.dtype() != float16 &&
        out.dtype() != float32) {
      throw std::invalid_argument(
          "IQ4XSEmbeddingLookup: out_dtype must be bfloat16, float16, or float32");
    }

    out.set_data(allocator::malloc(out.nbytes()));
    const size_t num_tokens = ids_in.size();
    if (num_tokens == 0) {
      return;
    }
    if (num_tokens > static_cast<size_t>(std::numeric_limits<uint32_t>::max())) {
      throw std::invalid_argument("IQ4XSEmbeddingLookup: too many tokens");
    }

    auto& s = stream();
    // Ensure row-contiguity BEFORE setting pipeline state because
    // `contiguous_copy_gpu` dispatches onto the same CommandEncoder.
    array ids = ensure_row_contiguous_metal(ids_in, s);
    array w = ensure_row_contiguous_metal(w_in, s);
    array scales = ensure_row_contiguous_metal(scales_in, s);
    array biases = ensure_row_contiguous_metal(biases_in, s);

    auto& device = metal::device(s.device);
    auto& encoder = metal::get_command_encoder(s);
    auto* pipeline = iq4xs_embed_pipeline(device, out.dtype());
    encoder.set_compute_pipeline_state(pipeline);
    encoder.set_input_array(ids, 0);
    encoder.set_input_array(zero_budget_alias(w), 1);
    encoder.set_input_array(zero_budget_alias(scales), 2);
    encoder.set_input_array(zero_budget_alias(biases), 3);
    encoder.set_output_array(out, 4);

    IQ4XSEmbedParams params{
        static_cast<uint32_t>(num_tokens),
        static_cast<uint32_t>(vocab),
        static_cast<uint32_t>(k_),
        (is_tiled64_ ? 1u : 0u) | (ids.dtype() == int32 ? 2u : 0u)};
    encoder.set_bytes(params, 5);

    const uint32_t half_k = static_cast<uint32_t>(k_ / 2);
    const uint32_t max_tg =
        static_cast<uint32_t>(pipeline->maxTotalThreadsPerThreadgroup());
    const uint32_t tg_x =
        std::min<uint32_t>(256u, std::min<uint32_t>(half_k, max_tg));
    encoder.dispatch_threads(MTL::Size(half_k, num_tokens, 1),
                             MTL::Size(tg_x, 1, 1));
  }

  std::vector<array> vjp(const std::vector<array>&, const std::vector<array>&,
                         const std::vector<int>&,
                         const std::vector<array>&) override {
    throw std::runtime_error("IQ4XSEmbeddingLookup is inference-only");
  }

 private:
  bool is_tiled64_;
  int k_;
  Dtype out_dtype_;
};

void expect(bool ok, const char* what) {
  if (!ok) {
    throw std::invalid_argument(std::string("mlx_kv_store_rows: ") + what);
  }
}
#endif

}  // namespace

namespace mlx_node_internal {

bool kv_store_rows_metal(int32_t tensors, mlx_array* const* dst,
                         mlx_array* const* src, const int32_t* offsets,
                         mlx_array** out) {
#ifdef MLX_NODE_METAL_ENABLED
  try {
    expect(dst && src && out && offsets && tensors >= 1 &&
               tensors <= kMaxTensors,
           "bad arguments");
    expect(metal::is_available() && default_device() == Device::gpu,
           "requires the Metal device");
    std::vector<array> inputs;
    std::vector<Shape> shapes;
    std::vector<Dtype> dtypes;
    for (int i = 0; i < tensors; ++i) {
      expect(dst[i] && src[i] && offsets[i] >= 0, "null array or offset");
      const auto& d = *reinterpret_cast<array*>(dst[i]);
      const auto& s = *reinterpret_cast<array*>(src[i]);
      expect(d.ndim() == s.ndim() && (d.ndim() == 3 || d.ndim() == 4),
             "cache and block must both be [B, H, N(, D)]");
      expect(d.dtype() == s.dtype(), "cache and block dtypes differ");
      expect(d.shape(0) == s.shape(0) && d.shape(1) == s.shape(1) &&
                 (d.ndim() == 3 || d.shape(3) == s.shape(3)) &&
                 int64_t(offsets[i]) + s.shape(2) <= d.shape(2),
             "block does not fit the cache at offset");
      inputs.push_back(d);
      shapes.push_back(d.shape());
      dtypes.push_back(d.dtype());
    }
    // One layer's tensors share (B, H, T, offset) and bind directly; any
    // other set goes through the address table, which needs residency sets
    // (quiet decline: the caller stores layer by layer instead).
    const auto& first = *reinterpret_cast<array*>(src[0]);
    bool bound = tensors <= kMaxBoundTensors;
    for (int i = 1; bound && i < tensors; ++i) {
      const auto& s = *reinterpret_cast<array*>(src[i]);
      bound = offsets[i] == offsets[0] && s.shape(0) == first.shape(0) &&
          s.shape(1) == first.shape(1) && s.shape(2) == first.shape(2);
    }
    if (!bound && !metal::device(Device::gpu).residency_sets().enabled()) {
      return false;
    }
    for (int i = 0; i < tensors; ++i) {
      inputs.push_back(*reinterpret_cast<array*>(src[i]));
    }
    auto stream = default_stream(Device::gpu);
    auto primitive = std::make_shared<KvStoreRows>(
        stream, std::vector<int>(offsets, offsets + tensors), bound);
    auto outputs = array::make_arrays(std::move(shapes), std::move(dtypes),
                                      primitive, std::move(inputs));
    for (int i = 0; i < tensors; ++i) {
      out[i] = reinterpret_cast<mlx_array*>(new array(std::move(outputs[i])));
    }
    return true;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "mlx_kv_store_rows: %s\n", e.what());
    return false;
  }
#else
  (void)tensors;
  (void)dst;
  (void)src;
  (void)offsets;
  (void)out;
  return false;
#endif
}

#ifdef MLX_NODE_CUDA_ENABLED
bool paged_index_store_cuda(mlx_array* plane, mlx_array* rows,
                            mlx_array* slots, mlx_array** out);
mlx_array* q4k_embedding_lookup_cuda(
    mlx_array* ids_ptr, mlx_array* w_ptr, mlx_array* scales_ptr,
    mlx_array* biases_ptr, bool is_tiled64, bool is_uniform,
    int32_t out_dtype, int32_t k);
#endif

}  // namespace mlx_node_internal

// Whether the table path (more than one layer's tensors in one dispatch) is
// available: the Metal device with residency sets, or CUDA GPU.
extern "C" bool mlx_kv_store_batched_available() {
#ifdef MLX_NODE_METAL_ENABLED
  return metal::is_available() && default_device() == Device::gpu &&
      metal::device(Device::gpu).residency_sets().enabled();
#elif defined(MLX_NODE_CUDA_ENABLED)
  return mlx::core::cu::is_available() &&
      mlx::core::default_device() == mlx::core::Device::gpu;
#else
  return false;
#endif
}

// Inputs: full K/V buffers, live-plus-reserve K/V views, new K/V rows.
// Outputs: full K/V aliases followed by their written attention views.
extern "C" bool mlx_kv_store_window_tail(mlx_array* const* args, mlx_array** out) {
  for (int i = 0; out && i < 4; ++i) out[i] = nullptr;
#ifdef MLX_NODE_METAL_ENABLED
  try {
    expect(args && out && metal::is_available() && default_device() == Device::gpu,
           "window tail requires Metal and non-null arguments");
    std::vector<array> inputs;
    for (int i = 0; i < 6; ++i) {
      expect(args[i], "null window tail input");
      const auto& a = *reinterpret_cast<array*>(args[i]);
      expect(a.ndim() == 4 && a.dtype() == bfloat16 && a.shape(0) == 1,
             "window tail requires BF16 [1,H,T,D]");
      inputs.push_back(a);
    }
    for (int i = 0; i < 2; ++i) {
      expect(inputs[i].shape(1) == inputs[2+i].shape(1) &&
                 inputs[i].shape(3) == inputs[2+i].shape(3) &&
                 inputs[i].shape(1) == inputs[4+i].shape(1) &&
                 inputs[i].shape(3) == inputs[4+i].shape(3) &&
                 inputs[4+i].shape(2) > 0 &&
                 inputs[4+i].shape(2) <= inputs[2+i].shape(2),
             "window tail geometry mismatch");
    }
    std::vector<Shape> shapes;
    for (int i = 0; i < 4; ++i) shapes.push_back(inputs[i].shape());
    auto outputs = array::make_arrays(std::move(shapes),
        std::vector<Dtype>(4, bfloat16),
        std::make_shared<KvStoreWindowTail>(default_stream(Device::gpu)), std::move(inputs));
    for (int i = 0; i < 4; ++i)
      out[i] = reinterpret_cast<mlx_array*>(new array(std::move(outputs[i])));
    return true;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "mlx_kv_store_window_tail: %s\n", e.what());
    return false;
  }
#else
  (void)args;
  return false;
#endif
}

// Batched multi-lane draft proposal tail store on Metal.
// Inputs: `windows` (4 * num_lanes arrays: [full_k_0, full_v_0, view_k_0, view_v_0, ...]),
// `block_keys` / `block_values` (`[num_lanes, H, T, D]` BF16).
// Outputs: `4 * num_lanes` handles aliasing full buffers and written views.
extern "C" bool mlx_kv_store_window_tail_batched(
    mlx_array* const* windows,
    mlx_array* block_keys,
    mlx_array* block_values,
    int32_t num_lanes,
    mlx_array** out) {
  if (out && num_lanes > 0 && num_lanes <= 8) {
    for (int i = 0; i < 4 * num_lanes; ++i) {
      out[i] = nullptr;
    }
  }
#ifdef MLX_NODE_METAL_ENABLED
  try {
    if (!windows || !block_keys || !block_values || !out ||
        num_lanes < 1 || num_lanes > 8 || !metal::is_available() ||
        default_device() != Device::gpu) {
      return false;
    }
    const auto& bk = *reinterpret_cast<array*>(block_keys);
    const auto& bv = *reinterpret_cast<array*>(block_values);
    if (bk.ndim() != 4 || bv.ndim() != 4 || bk.dtype() != bfloat16 ||
        bv.dtype() != bfloat16 || bk.shape(0) != num_lanes ||
        bk.shape() != bv.shape() || bk.shape(1) < 1 || bk.shape(2) < 1 ||
        bk.shape(3) < 1) {
      return false;
    }
    const int n_win = 4 * num_lanes;
    std::vector<array> inputs;
    inputs.reserve(static_cast<size_t>(n_win + 2));
    std::vector<Shape> shapes;
    shapes.reserve(static_cast<size_t>(n_win));
    auto safe_buf_ptr = [](const array& arr) -> const void* {
      return arr.data_shared_ptr() ? arr.buffer().ptr() : nullptr;
    };
    const void* bk_ptr = safe_buf_ptr(bk);
    const void* bv_ptr = safe_buf_ptr(bv);
    const void* seen_ptrs[16]{};
    int seen_count = 0;
    for (int l = 0; l < num_lanes; ++l) {
      for (int j = 0; j < 4; ++j) {
        mlx_array* h = windows[4 * l + j];
        if (!h) {
          return false;
        }
        const auto& a = *reinterpret_cast<array*>(h);
        if (a.ndim() != 4 || a.dtype() != bfloat16 || a.shape(0) != 1 ||
            a.shape(1) != bk.shape(1) || a.shape(3) != bk.shape(3)) {
          return false;
        }
        if (j >= 2 && a.shape(2) < bk.shape(2)) {
          return false;
        }
        if (j < 2) {
          const void* fp = safe_buf_ptr(a);
          if (fp != nullptr) {
            if (fp == bk_ptr || fp == bv_ptr) {
              return false;
            }
            for (int k = 0; k < seen_count; ++k) {
              if (seen_ptrs[k] == fp) {
                return false;
              }
            }
            seen_ptrs[seen_count++] = fp;
          }
        }
        inputs.push_back(a);
        shapes.push_back(a.shape());
      }
      if (inputs[4 * l + 2].shape() != inputs[4 * l + 3].shape()) {
        return false;
      }
    }
    // Resolve the Metal pipeline inside the FFI boundary so environments with
    // `MLX_METAL_RUNTIME_COMPILE=0` decline cleanly to the per-lane fallback.
    if (kv_store_window_tail_batched_pipeline(metal::device(Device::gpu)) ==
        nullptr) {
      return false;
    }
    inputs.push_back(bk);
    inputs.push_back(bv);
    auto outputs = array::make_arrays(
        std::move(shapes),
        std::vector<Dtype>(static_cast<size_t>(n_win), bfloat16),
        std::make_shared<KvStoreWindowTailBatched>(default_stream(Device::gpu),
                                                   num_lanes),
        std::move(inputs));
    for (int i = 0; i < n_win; ++i) {
      out[i] = reinterpret_cast<mlx_array*>(new array(std::move(outputs[i])));
    }
    return true;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "mlx_kv_store_window_tail_batched: %s\n", e.what());
    return false;
  }
#else
  (void)windows;
  (void)block_keys;
  (void)block_values;
  (void)num_lanes;
  (void)out;
  return false;
#endif
}

// Store `rows` (`[n, dim]`) into the index plane `plane` (bf16/f16 with
// matching rows, or uint8 FP8 E4M3FN with bf16 rows; its last axis `dim`) at
// plane rows `slots` (int32 `[n]`), in place. `out` receives the plane handle
// to adopt (same buffer). False (message on stderr) without Metal or on a
// contract violation.
extern "C" bool mlx_paged_index_store(mlx_array* plane, mlx_array* rows,
                                      mlx_array* slots, mlx_array** out) {
  if (out) *out = nullptr;
#ifdef MLX_NODE_METAL_ENABLED
  try {
    if (!plane || !rows || !slots || !out) {
      throw std::invalid_argument("null argument");
    }
    const auto& p = *reinterpret_cast<array*>(plane);
    const auto r = contiguous(*reinterpret_cast<array*>(rows));
    const auto& s = *reinterpret_cast<array*>(slots);
    const bool is_fp8 = (p.dtype() == uint8 && r.dtype() == bfloat16);
    const bool is_16bit =
        ((p.dtype() == bfloat16 || p.dtype() == float16) &&
         r.dtype() == p.dtype());
    if (!metal::is_available() || !(default_device() == Device::gpu) ||
        (!is_fp8 && !is_16bit) || r.ndim() != 2 ||
        p.ndim() < 2 || p.shape(p.ndim() - 1) != r.shape(1) || s.ndim() != 1 ||
        s.dtype() != int32 || s.shape(0) != r.shape(0) ||
        !p.flags().row_contiguous || p.offset() != 0) {
      throw std::invalid_argument(
          "a bf16/f16 plane (matching rows) or uint8 FP8 plane (bf16 rows), "
          "[n, dim] rows, and int32 [n] slots");
    }
    auto outputs = array::make_arrays(
        {p.shape()}, {p.dtype()},
        std::make_shared<PagedIndexStore>(default_stream(Device::gpu), is_fp8),
        {p, r, s});
    *out = reinterpret_cast<mlx_array*>(new array(std::move(outputs[0])));
    return true;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "mlx_paged_index_store: %s\n", e.what());
    return false;
  }
#elif defined(MLX_NODE_CUDA_ENABLED)
  return mlx_node_internal::paged_index_store_cuda(plane, rows, slots, out);
#else
  (void)plane;
  (void)rows;
  (void)slots;
  return false;
#endif
}

// 1-dispatch zero-budget Q4_K embedding lookup on Metal.
// Returns nullptr on non-Metal hosts or unsupported inputs so the caller can
// fall back cleanly to `take` + `kquant_dequantize`.
extern "C" mlx_array* mlx_q4k_embedding_lookup(
    mlx_array* ids_ptr, mlx_array* w_ptr, mlx_array* scales_ptr,
    mlx_array* biases_ptr, bool is_tiled64, bool is_uniform, int32_t out_dtype,
    int32_t k) {
#ifdef MLX_NODE_METAL_ENABLED
  try {
    if (!ids_ptr || !w_ptr || !biases_ptr || (!is_uniform && !scales_ptr)) {
      return nullptr;
    }
    if (!metal::is_available() || !(default_device() == Device::gpu)) {
      return nullptr;
    }
    if (k <= 0 || (k % 256) != 0) {
      return nullptr;
    }
    Dtype dt = bfloat16;
    if (out_dtype == BFLOAT16) {
      dt = bfloat16;
    } else if (out_dtype == FLOAT16) {
      dt = float16;
    } else if (out_dtype == FLOAT32) {
      dt = float32;
    } else {
      return nullptr;
    }

    const auto& ids = *reinterpret_cast<array*>(ids_ptr);
    const auto& w = *reinterpret_cast<array*>(w_ptr);
    const auto& biases = *reinterpret_cast<array*>(biases_ptr);
    const auto& scales =
        scales_ptr ? *reinterpret_cast<array*>(scales_ptr) : biases;

    if (ids.dtype() != int32 && ids.dtype() != uint32) {
      return nullptr;
    }
    if (w.ndim() != 2 || w.dtype() != uint32 || w.shape(0) <= 0 ||
        w.shape(1) != k / 8) {
      return nullptr;
    }
    const int vocab = w.shape(0);
    if (is_tiled64 && (vocab % 64 != 0)) {
      return nullptr;
    }
    if (is_uniform) {
      if (biases.ndim() != 2 || biases.dtype() != float32 ||
          biases.shape(0) != vocab || biases.shape(1) != k / 128) {
        return nullptr;
      }
    } else {
      if (scales.ndim() != 2 || scales.dtype() != uint8 ||
          scales.shape(0) != vocab || scales.shape(1) != k / 16) {
        return nullptr;
      }
      if (biases.ndim() != 2 || biases.dtype() != float16 ||
          biases.shape(0) != vocab || biases.shape(1) != k / 128) {
        return nullptr;
      }
    }

    // Resolve the Metal pipeline inside the FFI exception boundary so
    // environments with `MLX_METAL_RUNTIME_COMPILE=0` decline cleanly
    // (returning nullptr) and let `Embedding::forward` take the prebuilt
    // gather+dequant fallback instead of failing later in `eval_gpu`.
    if (q4k_embed_pipeline(metal::device(Device::gpu), dt) == nullptr) {
      return nullptr;
    }

    Shape out_shape = ids.shape();
    out_shape.push_back(k);
    auto outputs = array::make_arrays(
        {std::move(out_shape)}, {dt},
        std::make_shared<Q4KEmbeddingLookup>(default_stream(Device::gpu),
                                             is_tiled64, is_uniform, k, dt),
        {ids, w, scales, biases});
    return reinterpret_cast<mlx_array*>(new array(std::move(outputs[0])));
  } catch (const std::exception&) {
    return nullptr;
  }
#elif defined(MLX_NODE_CUDA_ENABLED)
  return mlx_node_internal::q4k_embedding_lookup_cuda(
      ids_ptr, w_ptr, scales_ptr, biases_ptr,
      is_tiled64, is_uniform, out_dtype, k);
#else
  (void)ids_ptr;
  (void)w_ptr;
  (void)scales_ptr;
  (void)biases_ptr;
  (void)is_tiled64;
  (void)is_uniform;
  (void)out_dtype;
  (void)k;
  return nullptr;
#endif
}

// 1-dispatch zero-budget Q6_K embedding lookup on Metal.
// Returns nullptr on non-Metal hosts or unsupported inputs so the caller can
// fall back cleanly to `take` + `kquant_dequantize`.
extern "C" mlx_array* mlx_q6k_embedding_lookup(
    mlx_array* ids_ptr, mlx_array* w_ptr, mlx_array* scales_ptr,
    mlx_array* biases_ptr, bool is_tiled64, int32_t out_dtype, int32_t k) {
#ifdef MLX_NODE_METAL_ENABLED
  try {
    if (!ids_ptr || !w_ptr || !scales_ptr || !biases_ptr) {
      return nullptr;
    }
    if (!metal::is_available() || !(default_device() == Device::gpu)) {
      return nullptr;
    }
    if (k <= 0 || (k % 256) != 0) {
      return nullptr;
    }
    Dtype dt = bfloat16;
    if (out_dtype == BFLOAT16) {
      dt = bfloat16;
    } else if (out_dtype == FLOAT16) {
      dt = float16;
    } else if (out_dtype == FLOAT32) {
      dt = float32;
    } else {
      return nullptr;
    }

    const auto& ids = *reinterpret_cast<array*>(ids_ptr);
    const auto& w = *reinterpret_cast<array*>(w_ptr);
    const auto& scales = *reinterpret_cast<array*>(scales_ptr);
    const auto& biases = *reinterpret_cast<array*>(biases_ptr);

    if (ids.dtype() != int32 && ids.dtype() != uint32) {
      return nullptr;
    }
    if (w.ndim() != 2 || w.dtype() != uint32 || w.shape(0) <= 0 ||
        w.shape(1) != (k / 16) * 3) {
      return nullptr;
    }
    const int vocab = w.shape(0);
    if (is_tiled64 && (vocab % 64 != 0)) {
      return nullptr;
    }
    if (scales.ndim() != 2 || scales.dtype() != int8 ||
        scales.shape(0) != vocab || scales.shape(1) != k / 16) {
      return nullptr;
    }
    if (biases.ndim() != 2 || biases.dtype() != float16 ||
        biases.shape(0) != vocab || biases.shape(1) != k / 256) {
      return nullptr;
    }

    // Resolve the Metal pipeline inside the FFI exception boundary so
    // environments with `MLX_METAL_RUNTIME_COMPILE=0` decline cleanly
    // (returning nullptr) and let callers take the prebuilt gather+dequant
    // fallback instead of failing later in `eval_gpu`.
    if (q6k_embed_pipeline(metal::device(Device::gpu), dt) == nullptr) {
      return nullptr;
    }

    Shape out_shape = ids.shape();
    out_shape.push_back(k);
    auto outputs = array::make_arrays(
        {std::move(out_shape)}, {dt},
        std::make_shared<Q6KEmbeddingLookup>(default_stream(Device::gpu),
                                             is_tiled64, k, dt),
        {ids, w, scales, biases});
    return reinterpret_cast<mlx_array*>(new array(std::move(outputs[0])));
  } catch (const std::exception&) {
    return nullptr;
  }
#else
  (void)ids_ptr;
  (void)w_ptr;
  (void)scales_ptr;
  (void)biases_ptr;
  (void)is_tiled64;
  (void)out_dtype;
  (void)k;
  return nullptr;
#endif
}

// 1-dispatch zero-budget IQ4_XS embedding lookup on Metal.
// Returns nullptr on non-Metal hosts or unsupported inputs so the caller can
// fall back cleanly to `take` + `kquant_dequantize`.
extern "C" mlx_array* mlx_iq4xs_embedding_lookup(
    mlx_array* ids_ptr, mlx_array* w_ptr, mlx_array* scales_ptr,
    mlx_array* biases_ptr, bool is_tiled64, int32_t out_dtype, int32_t k) {
#ifdef MLX_NODE_METAL_ENABLED
  try {
    if (!ids_ptr || !w_ptr || !scales_ptr || !biases_ptr) {
      return nullptr;
    }
    if (!metal::is_available() || !(default_device() == Device::gpu)) {
      return nullptr;
    }
    if (k <= 0 || (k % 256) != 0) {
      return nullptr;
    }
    Dtype dt = bfloat16;
    if (out_dtype == BFLOAT16) {
      dt = bfloat16;
    } else if (out_dtype == FLOAT16) {
      dt = float16;
    } else if (out_dtype == FLOAT32) {
      dt = float32;
    } else {
      return nullptr;
    }

    const auto& ids = *reinterpret_cast<array*>(ids_ptr);
    const auto& w = *reinterpret_cast<array*>(w_ptr);
    const auto& scales = *reinterpret_cast<array*>(scales_ptr);
    const auto& biases = *reinterpret_cast<array*>(biases_ptr);

    if (ids.dtype() != int32 && ids.dtype() != uint32) {
      return nullptr;
    }
    if (w.ndim() != 2 || w.dtype() != uint32 || w.shape(0) <= 0 ||
        w.shape(1) != k / 8) {
      return nullptr;
    }
    const int vocab = w.shape(0);
    if (is_tiled64 && (vocab % 64 != 0)) {
      return nullptr;
    }
    if (scales.ndim() != 2 || scales.dtype() != int8 ||
        scales.shape(0) != vocab || scales.shape(1) != k / 32) {
      return nullptr;
    }
    if (biases.ndim() != 2 || biases.dtype() != float16 ||
        biases.shape(0) != vocab || biases.shape(1) != k / 256) {
      return nullptr;
    }

    // Resolve the Metal pipeline inside the FFI exception boundary so
    // environments with `MLX_METAL_RUNTIME_COMPILE=0` decline cleanly
    // (returning nullptr) and let callers take the prebuilt gather+dequant
    // fallback instead of failing later in `eval_gpu`.
    if (iq4xs_embed_pipeline(metal::device(Device::gpu), dt) == nullptr) {
      return nullptr;
    }

    Shape out_shape = ids.shape();
    out_shape.push_back(k);
    auto outputs = array::make_arrays(
        {std::move(out_shape)}, {dt},
        std::make_shared<IQ4XSEmbeddingLookup>(default_stream(Device::gpu),
                                               is_tiled64, k, dt),
        {ids, w, scales, biases});
    return reinterpret_cast<mlx_array*>(new array(std::move(outputs[0])));
  } catch (const std::exception&) {
    return nullptr;
  }
#else
  (void)ids_ptr;
  (void)w_ptr;
  (void)scales_ptr;
  (void)biases_ptr;
  (void)is_tiled64;
  (void)out_dtype;
  (void)k;
  return nullptr;
#endif
}
