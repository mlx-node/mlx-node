#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

#include "cuda/qwen4/common.h"

#ifdef MLX_NODE_CUDA_ENABLED
#include "cuda/cuda_workspace_registry.h"

#include <algorithm>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace mlx::core::qwen4_ops {
namespace {

using namespace mlx_node::qwen4_cuda;

static const char qwen4_mhc_source[] =
#include "cuda/ptx_helpers.cu.inc"
#include "cuda/qwen4_mhc.cu.inc"
    ;

inline void ensure_mhc_smem_carveout(CUfunction fn, int carveout_pct) {
  static std::mutex mu;
  static auto* done = new std::unordered_map<CUfunction, int>();
  std::lock_guard<std::mutex> lk(mu);
  auto it = done->find(fn);
  if (it != done->end() && it->second == carveout_pct) {
    return;
  }
  cuFuncSetAttribute(
      fn, CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT, carveout_pct);
  (*done)[fn] = carveout_pct;
}

// ============================================================================
// 1. mHC Inject + Per-Stream RMSNorm (or Inject-Only)
// ============================================================================
class Qwen4InjectNormCuda final : public Primitive {
 public:
  Qwen4InjectNormCuda(
      Stream stream, int h_dim, bool has_inject, bool has_norm, float eps,
      float weight_offset)
      : Primitive(stream),
        h_dim_(h_dim),
        has_inject_(has_inject),
        has_norm_(has_norm),
        eps_(eps),
        weight_offset_(weight_offset) {}

  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error("Qwen4InjectNormCuda requires CUDA");
  }

  void eval_gpu(
      const std::vector<array>& inputs, std::vector<array>& outputs) override {
    auto& encoder = cu::get_command_encoder(stream());
    array x = cu::ensure_row_contiguous_aligned<16>(inputs[0], stream(), encoder);
    const int W = 4 * h_dim_;
    const int M = static_cast<int>(x.size() / W);
    const int h_idx = (h_dim_ == 2048) ? 0 : 1;
    const uint32_t block_x = static_cast<uint32_t>(h_dim_ / 8);
    if (M < 1 || M > 65535) {
      throw std::invalid_argument("Qwen4InjectNormCuda: unsupported M");
    }

    if (has_inject_ && !has_norm_) {
      array branch =
          cu::ensure_row_contiguous_aligned<16>(inputs[1], stream(), encoder);
      array gate =
          cu::ensure_row_contiguous_aligned<2>(inputs[2], stream(), encoder);
      auto& out_x = outputs[0];
      out_x.set_data(cu::malloc_async(out_x.nbytes(), encoder));
      encoder.set_input_array(x);
      encoder.set_input_array(branch);
      encoder.set_input_array(gate);
      encoder.set_output_array(out_x);
      cu::KernelArgs args;
      args.append(x);
      args.append(branch);
      args.append(gate);
      args.append(out_x);
      args.append<int32_t>(M);
      static constexpr const char* kOnlyEntries[2] = {
          "qwen4_inject_only_cuda<2048>",
          "qwen4_inject_only_cuda<2560>",
      };
      auto fn = cu::jit_kernel(
          encoder.device(), qwen4_mhc_source, kOnlyEntries[h_idx]);
      encoder.add_kernel_node_raw(
          fn, dim3(kHc, M, 1), dim3(block_x, 1, 1), {}, 0, args.args());
      return;
    }

    cu::KernelArgs args;
    encoder.set_input_array(x);
    args.append(x);

    array norm_w = has_inject_
        ? cu::ensure_row_contiguous_aligned<16>(inputs[3], stream(), encoder)
        : cu::ensure_row_contiguous_aligned<16>(inputs[1], stream(), encoder);

    if (has_inject_) {
      array branch =
          cu::ensure_row_contiguous_aligned<16>(inputs[1], stream(), encoder);
      array gate =
          cu::ensure_row_contiguous_aligned<2>(inputs[2], stream(), encoder);
      encoder.set_input_array(branch);
      encoder.set_input_array(gate);
      args.append(branch);
      args.append(gate);
    } else {
      args.append<CUdeviceptr>(0);
      args.append<CUdeviceptr>(0);
    }

    encoder.set_input_array(norm_w);
    args.append(norm_w);

    if (has_inject_) {
      auto& out_x = outputs[0];
      auto& out_normed = outputs[1];
      out_x.set_data(cu::malloc_async(out_x.nbytes(), encoder));
      out_normed.set_data(cu::malloc_async(out_normed.nbytes(), encoder));
      encoder.set_output_array(out_x);
      encoder.set_output_array(out_normed);
      args.append(out_x);
      args.append(out_normed);
    } else {
      auto& out_normed = outputs[0];
      out_normed.set_data(cu::malloc_async(out_normed.nbytes(), encoder));
      encoder.set_output_array(out_normed);
      args.append<CUdeviceptr>(0);
      args.append(out_normed);
    }

    args.append<int32_t>(M);
    args.append<float>(eps_);
    args.append<float>(weight_offset_);

    static constexpr const char* kEntries[2][2][2] = {
        {
            {"qwen4_inject_norm_cuda<2048, false, false>",
             "qwen4_inject_norm_cuda<2048, false, true>"},
            {"qwen4_inject_norm_cuda<2048, true, false>",
             "qwen4_inject_norm_cuda<2048, true, true>"},
        },
        {
            {"qwen4_inject_norm_cuda<2560, false, false>",
             "qwen4_inject_norm_cuda<2560, false, true>"},
            {"qwen4_inject_norm_cuda<2560, true, false>",
             "qwen4_inject_norm_cuda<2560, true, true>"},
        },
    };
    const bool w_fp32 = (norm_w.dtype() == float32);
    auto fn = cu::jit_kernel(
        encoder.device(), qwen4_mhc_source,
        kEntries[h_idx][has_inject_ ? 1 : 0][w_fp32 ? 1 : 0]);
    encoder.add_kernel_node_raw(
        fn, dim3(kHc, M, 1), dim3(block_x, 1, 1), {}, 0, args.args());
  }

  DEFINE_NAME(Qwen4InjectNormCuda)
  bool is_equivalent(const Primitive& other) const override {
    const auto* rhs = dynamic_cast<const Qwen4InjectNormCuda*>(&other);
    return rhs && rhs->h_dim_ == h_dim_ && rhs->has_inject_ == has_inject_ &&
        rhs->has_norm_ == has_norm_ && rhs->eps_ == eps_ &&
        rhs->weight_offset_ == weight_offset_;
  }
  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    if (has_inject_ && has_norm_) {
      return {inputs[0].shape(), inputs[0].shape()};
    }
    return {inputs[0].shape()};
  }

 private:
  int h_dim_;
  bool has_inject_;
  bool has_norm_;
  float eps_;
  float weight_offset_;
};

// ============================================================================
// 2. mHC Down + SiLU (+ Optional Inject Gate) — Q8_0 (0), BF16 (1), MXFP8 (2)
// ============================================================================
class Qwen4HcDownActCuda final : public Primitive {
 public:
  Qwen4HcDownActCuda(
      Stream stream, int w_dim, int rank, int inj_mode, int quant_mode)
      : Primitive(stream),
        w_dim_(w_dim),
        rank_(rank),
        inj_mode_(inj_mode),
        quant_mode_(quant_mode) {}

  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error("Qwen4HcDownActCuda requires CUDA");
  }

  void eval_gpu(
      const std::vector<array>& inputs, std::vector<array>& outputs) override {
    auto& encoder = cu::get_command_encoder(stream());
    array normed =
        cu::ensure_row_contiguous_aligned<16>(inputs[0], stream(), encoder);
    array w_down =
        cu::ensure_row_contiguous_aligned<16>(inputs[1], stream(), encoder);

    const int M = static_cast<int>(normed.size() / w_dim_);
    const int g_idx = (w_dim_ == 8192) ? 0 : 1;
    if (M < 1 || M > 65535 || inj_mode_ < 0 || inj_mode_ > 4 ||
        quant_mode_ < 0 || quant_mode_ > 2) {
      throw std::invalid_argument("Qwen4HcDownActCuda: unsupported replay shape");
    }

    if (quant_mode_ == 1) {
      encoder.set_input_array(normed);
      encoder.set_input_array(w_down);
      cu::KernelArgs args;
      args.append(normed);
      args.append(w_down);
      if (inj_mode_ >= 2) {
        array w_inj =
            cu::ensure_row_contiguous_aligned<16>(inputs[2], stream(), encoder);
        encoder.set_input_array(w_inj);
        args.append(w_inj);
      } else {
        args.append<CUdeviceptr>(0);
      }
      auto& out_down = outputs[0];
      out_down.set_data(cu::malloc_async(out_down.nbytes(), encoder));
      encoder.set_output_array(out_down);
      args.append(out_down);
      if (inj_mode_ != 0) {
        auto& out_inj = outputs[1];
        out_inj.set_data(cu::malloc_async(out_inj.nbytes(), encoder));
        encoder.set_output_array(out_inj);
        args.append(out_inj);
      } else {
        args.append<CUdeviceptr>(0);
      }

      const int mode_slot = (inj_mode_ == 0) ? 0 : (inj_mode_ - 1); // 0->0, 2->1, 3->2, 4->3
      args.append<int32_t>(M);
      if (M <= 8) {
        static constexpr const char* kBf16U4[2][2][4] = {
            {
                {
                    "qwen4_hc_down_act_bf16_u4_cuda<8192, 256, 1, 0>",
                    "qwen4_hc_down_act_bf16_u4_cuda<8192, 256, 1, 2>",
                    "qwen4_hc_down_act_bf16_u4_cuda<8192, 256, 1, 3>",
                    "qwen4_hc_down_act_bf16_u4_cuda<8192, 256, 1, 4>",
                },
                {
                    "qwen4_hc_down_act_bf16_u4_cuda<8192, 256, 8, 0>",
                    "qwen4_hc_down_act_bf16_u4_cuda<8192, 256, 8, 2>",
                    "qwen4_hc_down_act_bf16_u4_cuda<8192, 256, 8, 3>",
                    "qwen4_hc_down_act_bf16_u4_cuda<8192, 256, 8, 4>",
                },
            },
            {
                {
                    "qwen4_hc_down_act_bf16_u4_cuda<10240, 320, 1, 0>",
                    "qwen4_hc_down_act_bf16_u4_cuda<10240, 320, 1, 2>",
                    "qwen4_hc_down_act_bf16_u4_cuda<10240, 320, 1, 3>",
                    "qwen4_hc_down_act_bf16_u4_cuda<10240, 320, 1, 4>",
                },
                {
                    "qwen4_hc_down_act_bf16_u4_cuda<10240, 320, 8, 0>",
                    "qwen4_hc_down_act_bf16_u4_cuda<10240, 320, 8, 2>",
                    "qwen4_hc_down_act_bf16_u4_cuda<10240, 320, 8, 3>",
                    "qwen4_hc_down_act_bf16_u4_cuda<10240, 320, 8, 4>",
                },
            },
        };
        const int m_slot = (M == 1) ? 0 : 1;
        auto fn = cu::jit_kernel(
            encoder.device(), qwen4_mhc_source, kBf16U4[g_idx][m_slot][mode_slot]);
        ensure_mhc_smem_carveout(fn, 0);
        const uint32_t grid_x =
            static_cast<uint32_t>(inj_mode_ != 0 ? (rank_ + 4) : rank_);
        encoder.add_kernel_node_raw(
            fn, dim3(grid_x, 1, 1), dim3(32, 4, 1), {}, 0, args.args());
      } else if (M <= 64) {
        static constexpr const char* kBf16Mma[2][4] = {
            {
                "qwen4_hc_down_act_bf16_mma_cuda<8192, 256, 0>",
                "qwen4_hc_down_act_bf16_mma_cuda<8192, 256, 2>",
                "qwen4_hc_down_act_bf16_mma_cuda<8192, 256, 3>",
                "qwen4_hc_down_act_bf16_mma_cuda<8192, 256, 4>",
            },
            {
                "qwen4_hc_down_act_bf16_mma_cuda<10240, 320, 0>",
                "qwen4_hc_down_act_bf16_mma_cuda<10240, 320, 2>",
                "qwen4_hc_down_act_bf16_mma_cuda<10240, 320, 3>",
                "qwen4_hc_down_act_bf16_mma_cuda<10240, 320, 4>",
            },
        };
        auto fn = cu::jit_kernel(
            encoder.device(), qwen4_mhc_source, kBf16Mma[g_idx][mode_slot]);
        ensure_mhc_smem_carveout(fn, 100);
        const uint32_t grid_x =
            static_cast<uint32_t>(inj_mode_ != 0 ? (rank_ / 8 + 1) : (rank_ / 8));
        const uint32_t grid_y = static_cast<uint32_t>((M + 15) / 16);
        encoder.add_kernel_node_raw(
            fn, dim3(grid_x, grid_y, 1), dim3(32, 8, 1), {}, 0, args.args());
      } else {
        static constexpr const char* kBf16Prefill[2][4] = {
            {
                "qwen4_hc_down_act_bf16_prefill_cuda<8192, 256, 0>",
                "qwen4_hc_down_act_bf16_prefill_cuda<8192, 256, 2>",
                "qwen4_hc_down_act_bf16_prefill_cuda<8192, 256, 3>",
                "qwen4_hc_down_act_bf16_prefill_cuda<8192, 256, 4>",
            },
            {
                "qwen4_hc_down_act_bf16_prefill_cuda<10240, 320, 0>",
                "qwen4_hc_down_act_bf16_prefill_cuda<10240, 320, 2>",
                "qwen4_hc_down_act_bf16_prefill_cuda<10240, 320, 3>",
                "qwen4_hc_down_act_bf16_prefill_cuda<10240, 320, 4>",
            },
        };
        auto fn = cu::jit_kernel(
            encoder.device(), qwen4_mhc_source, kBf16Prefill[g_idx][mode_slot]);
        ensure_mhc_smem_carveout(fn, 100);
        const uint32_t grid_x = static_cast<uint32_t>((M + 63) / 64);
        encoder.add_kernel_node_raw(
            fn, dim3(grid_x, 1, 1), dim3(256, 1, 1), {}, 0, args.args());
      }
      return;
    }

    const bool is_mxfp8 = (quant_mode_ == 2);
    array s_down =
        cu::ensure_row_contiguous_aligned<16>(inputs[2], stream(), encoder);
    std::optional<array> b_down;
    size_t inj_idx = 3;
    if (!is_mxfp8) {
      b_down = cu::ensure_row_contiguous_aligned<16>(inputs[3], stream(), encoder);
      inj_idx = 4;
    }

    const bool use_q8_prefill =
        (!is_mxfp8 && (w_dim_ == 8192 || w_dim_ == 10240) && M > 64);

    encoder.set_input_array(normed);
    encoder.set_input_array(w_down);
    encoder.set_input_array(s_down);
    if (!is_mxfp8 && !use_q8_prefill) {
      encoder.set_input_array(*b_down);
    }

    cu::KernelArgs args;
    args.append(normed);
    args.append(w_down);
    args.append(s_down);
    if (!use_q8_prefill) {
      if (is_mxfp8) {
        args.append<CUdeviceptr>(0);
      } else {
        args.append(*b_down);
      }
    }

    if (inj_mode_ == 1) {
      array w_inj =
          cu::ensure_row_contiguous_aligned<16>(inputs[inj_idx], stream(), encoder);
      array s_inj =
          cu::ensure_row_contiguous_aligned<16>(inputs[inj_idx + 1], stream(), encoder);
      encoder.set_input_array(w_inj);
      encoder.set_input_array(s_inj);
      args.append(w_inj);
      args.append(s_inj);
      if (is_mxfp8) {
        args.append<CUdeviceptr>(0);
      } else {
        array b_inj =
            cu::ensure_row_contiguous_aligned<16>(inputs[inj_idx + 2], stream(), encoder);
        encoder.set_input_array(b_inj);
        args.append(b_inj);
      }
    } else if (inj_mode_ >= 2) {
      array w_inj =
          cu::ensure_row_contiguous_aligned<16>(inputs[inj_idx], stream(), encoder);
      encoder.set_input_array(w_inj);
      args.append(w_inj);
      args.append<CUdeviceptr>(0);
      args.append<CUdeviceptr>(0);
    } else {
      args.append<CUdeviceptr>(0);
      args.append<CUdeviceptr>(0);
      args.append<CUdeviceptr>(0);
    }

    auto& out_down = outputs[0];
    out_down.set_data(cu::malloc_async(out_down.nbytes(), encoder));
    encoder.set_output_array(out_down);
    args.append(out_down);

    if (inj_mode_ != 0) {
      auto& out_inj = outputs[1];
      out_inj.set_data(cu::malloc_async(out_inj.nbytes(), encoder));
      encoder.set_output_array(out_inj);
      args.append(out_inj);
    } else {
      args.append<CUdeviceptr>(0);
    }
    args.append<int32_t>(M);

    const int q_slot = is_mxfp8 ? 1 : 0;
    if (M == 1) {
      static constexpr const char* kU4Entries[2][2][5] = {
          {
              {
                  "qwen4_hc_down_act_u4_cuda<8192, 256, 1, 0, false>",
                  "qwen4_hc_down_act_u4_cuda<8192, 256, 1, 1, false>",
                  "qwen4_hc_down_act_u4_cuda<8192, 256, 1, 2, false>",
                  "qwen4_hc_down_act_u4_cuda<8192, 256, 1, 3, false>",
                  "qwen4_hc_down_act_u4_cuda<8192, 256, 1, 4, false>",
              },
              {
                  "qwen4_hc_down_act_u4_cuda<10240, 320, 1, 0, false>",
                  "qwen4_hc_down_act_u4_cuda<10240, 320, 1, 1, false>",
                  "qwen4_hc_down_act_u4_cuda<10240, 320, 1, 2, false>",
                  "qwen4_hc_down_act_u4_cuda<10240, 320, 1, 3, false>",
                  "qwen4_hc_down_act_u4_cuda<10240, 320, 1, 4, false>",
              },
          },
          {
              {
                  "qwen4_hc_down_act_u4_cuda<8192, 256, 1, 0, true>",
                  "qwen4_hc_down_act_u4_cuda<8192, 256, 1, 1, true>",
                  "qwen4_hc_down_act_u4_cuda<8192, 256, 1, 2, true>",
                  "qwen4_hc_down_act_u4_cuda<8192, 256, 1, 3, true>",
                  "qwen4_hc_down_act_u4_cuda<8192, 256, 1, 4, true>",
              },
              {
                  "qwen4_hc_down_act_u4_cuda<10240, 320, 1, 0, true>",
                  "qwen4_hc_down_act_u4_cuda<10240, 320, 1, 1, true>",
                  "qwen4_hc_down_act_u4_cuda<10240, 320, 1, 2, true>",
                  "qwen4_hc_down_act_u4_cuda<10240, 320, 1, 3, true>",
                  "qwen4_hc_down_act_u4_cuda<10240, 320, 1, 4, true>",
              },
          },
      };
      auto fn = cu::jit_kernel(
          encoder.device(), qwen4_mhc_source, kU4Entries[q_slot][g_idx][inj_mode_]);
      const uint32_t grid_x =
          static_cast<uint32_t>(inj_mode_ != 0 ? (rank_ + 4) : rank_);
      encoder.add_kernel_node_raw(
          fn, dim3(grid_x, 1, 1), dim3(32, 4, 1), {}, 0, args.args());
    } else if (!use_q8_prefill) {
      static constexpr const char* kMmaEntries[2][2][5] = {
          {
              {
                  "qwen4_hc_down_act_mma_n8_cuda<8192, 256, 0, false>",
                  "qwen4_hc_down_act_mma_n8_cuda<8192, 256, 1, false>",
                  "qwen4_hc_down_act_mma_n8_cuda<8192, 256, 2, false>",
                  "qwen4_hc_down_act_mma_n8_cuda<8192, 256, 3, false>",
                  "qwen4_hc_down_act_mma_n8_cuda<8192, 256, 4, false>",
              },
              {
                  "qwen4_hc_down_act_mma_n8_cuda<10240, 320, 0, false>",
                  "qwen4_hc_down_act_mma_n8_cuda<10240, 320, 1, false>",
                  "qwen4_hc_down_act_mma_n8_cuda<10240, 320, 2, false>",
                  "qwen4_hc_down_act_mma_n8_cuda<10240, 320, 3, false>",
                  "qwen4_hc_down_act_mma_n8_cuda<10240, 320, 4, false>",
              },
          },
          {
              {
                  "qwen4_hc_down_act_mma_n8_cuda<8192, 256, 0, true>",
                  "qwen4_hc_down_act_mma_n8_cuda<8192, 256, 1, true>",
                  "qwen4_hc_down_act_mma_n8_cuda<8192, 256, 2, true>",
                  "qwen4_hc_down_act_mma_n8_cuda<8192, 256, 3, true>",
                  "qwen4_hc_down_act_mma_n8_cuda<8192, 256, 4, true>",
              },
              {
                  "qwen4_hc_down_act_mma_n8_cuda<10240, 320, 0, true>",
                  "qwen4_hc_down_act_mma_n8_cuda<10240, 320, 1, true>",
                  "qwen4_hc_down_act_mma_n8_cuda<10240, 320, 2, true>",
                  "qwen4_hc_down_act_mma_n8_cuda<10240, 320, 3, true>",
                  "qwen4_hc_down_act_mma_n8_cuda<10240, 320, 4, true>",
              },
          },
      };
      auto fn = cu::jit_kernel(
          encoder.device(), qwen4_mhc_source, kMmaEntries[q_slot][g_idx][inj_mode_]);
      const uint32_t grid_x =
          static_cast<uint32_t>(inj_mode_ != 0 ? (rank_ / 8 + 1) : (rank_ / 8));
      const uint32_t grid_y = static_cast<uint32_t>((M + 15) / 16);
      encoder.add_kernel_node_raw(
          fn, dim3(grid_x, grid_y, 1), dim3(32, 8, 1), {}, 0, args.args());
    } else {
      static constexpr const char* kPrefillEntries[2][5] = {
          {
              "qwen4_hc_down_act_prefill<8192, 256, 0>",
              "qwen4_hc_down_act_prefill<8192, 256, 1>",
              "qwen4_hc_down_act_prefill<8192, 256, 2>",
              "qwen4_hc_down_act_prefill<8192, 256, 3>",
              "qwen4_hc_down_act_prefill<8192, 256, 4>",
          },
          {
              "qwen4_hc_down_act_prefill<10240, 320, 0>",
              "qwen4_hc_down_act_prefill<10240, 320, 1>",
              "qwen4_hc_down_act_prefill<10240, 320, 2>",
              "qwen4_hc_down_act_prefill<10240, 320, 3>",
              "qwen4_hc_down_act_prefill<10240, 320, 4>",
          },
      };
      auto fn = cu::jit_kernel(
          encoder.device(), qwen4_q8_prefill_source(),
          kPrefillEntries[g_idx][inj_mode_]);
      const uint32_t grid_x = static_cast<uint32_t>((M + 31) / 32);
      encoder.add_kernel_node_raw(
          fn, dim3(grid_x, 1, 1), dim3(256, 1, 1), {}, 0, args.args());
    }
  }

  DEFINE_NAME(Qwen4HcDownActCuda)
  bool is_equivalent(const Primitive& other) const override {
    const auto* rhs = dynamic_cast<const Qwen4HcDownActCuda*>(&other);
    return rhs && rhs->w_dim_ == w_dim_ && rhs->rank_ == rank_ &&
        rhs->inj_mode_ == inj_mode_ && rhs->quant_mode_ == quant_mode_;
  }
  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    Shape down_shape = inputs[0].shape();
    down_shape.back() = rank_;
    if (inj_mode_ != 0) {
      Shape inj_shape = inputs[0].shape();
      inj_shape.back() = kHc;
      return {std::move(down_shape), std::move(inj_shape)};
    }
    return {std::move(down_shape)};
  }

 private:
  int w_dim_;
  int rank_;
  int inj_mode_;
  int quant_mode_;
};

// ============================================================================
// 3. mHC Up-Projection + Sigmoid * Normed + 4-Stream Mean — Q8_0 (0), BF16 (1), MXFP8 (2)
// ============================================================================
class Qwen4HcUpMixCuda final : public UnaryPrimitive {
 public:
  Qwen4HcUpMixCuda(Stream stream, int h_dim, int rank, int quant_mode)
      : UnaryPrimitive(stream),
        h_dim_(h_dim),
        rank_(rank),
        quant_mode_(quant_mode) {}

  void eval_cpu(const std::vector<array>&, array&) override {
    throw std::runtime_error("Qwen4HcUpMixCuda requires CUDA");
  }

  void eval_gpu(const std::vector<array>& inputs, array& out) override {
    auto& encoder = cu::get_command_encoder(stream());
    array down_act =
        cu::ensure_row_contiguous_aligned<16>(inputs[0], stream(), encoder);
    array normed =
        cu::ensure_row_contiguous_aligned<16>(inputs[1], stream(), encoder);
    array w_up =
        cu::ensure_row_contiguous_aligned<16>(inputs[2], stream(), encoder);

    const int M = static_cast<int>(down_act.size() / rank_);
    const int g_idx = (h_dim_ == 2048) ? 0 : 1;
    if (M < 1 || (M + 15) / 16 > 65535 || quant_mode_ < 0 || quant_mode_ > 2) {
      throw std::invalid_argument("Qwen4HcUpMixCuda: unsupported M");
    }

    out.set_data(cu::malloc_async(out.nbytes(), encoder));
    encoder.set_input_array(down_act);
    encoder.set_input_array(normed);
    encoder.set_input_array(w_up);
    encoder.set_output_array(out);

    if (quant_mode_ == 1) {
      cu::KernelArgs args;
      args.append(down_act);
      args.append(w_up);
      args.append(normed);
      args.append(out);
      args.append<int32_t>(M);
      if (M <= 8) {
        static constexpr const char* kBf16U4[2][2] = {
            {
                "qwen4_hc_up_mix_bf16_u4_cuda<2048, 256, 1>",
                "qwen4_hc_up_mix_bf16_u4_cuda<2048, 256, 8>",
            },
            {
                "qwen4_hc_up_mix_bf16_u4_cuda<2560, 320, 1>",
                "qwen4_hc_up_mix_bf16_u4_cuda<2560, 320, 8>",
            },
        };
        const int m_slot = (M == 1) ? 0 : 1;
        auto fn = cu::jit_kernel(
            encoder.device(), qwen4_mhc_source, kBf16U4[g_idx][m_slot]);
        ensure_mhc_smem_carveout(fn, (M == 1) ? 0 : 50);
        encoder.add_kernel_node_raw(
            fn, dim3(static_cast<uint32_t>(h_dim_ / 4), 1, 1),
            dim3(32, 4, 1), {}, 0, args.args());
        return;
      }
      if (M > 16) {
        static constexpr const char* kBf16UpPrefill[2] = {
            "qwen4_hc_up_mix_bf16_prefill_cuda<2048, 256>",
            "qwen4_hc_up_mix_bf16_prefill_cuda<2560, 320>",
        };
        auto fn = cu::jit_kernel(
            encoder.device(), qwen4_mhc_source, kBf16UpPrefill[g_idx]);
        const uint32_t grid_x =
            static_cast<uint32_t>(((M + 63) / 64) * (h_dim_ / 32));
        encoder.add_kernel_node_raw(
            fn, dim3(grid_x, 1, 1), dim3(256, 1, 1), {}, 0, args.args());
        return;
      }
      static constexpr const char* kBf16Mma[2] = {
          "qwen4_hc_up_mix_bf16_mma_cuda<2048, 256, 2>",
          "qwen4_hc_up_mix_bf16_mma_cuda<2560, 320, 2>",
      };
      auto fn = cu::jit_kernel(
          encoder.device(), qwen4_mhc_source, kBf16Mma[g_idx]);
      ensure_mhc_smem_carveout(fn, 100);
      const uint32_t grid_y = static_cast<uint32_t>((M + 15) / 16);
      encoder.add_kernel_node_raw(
          fn, dim3(static_cast<uint32_t>(h_dim_ / 16), grid_y, 1),
          dim3(32, 4, 1), {}, 0, args.args());
      return;
    }

    const bool is_mxfp8 = (quant_mode_ == 2);
    array s_up =
        cu::ensure_row_contiguous_aligned<16>(inputs[3], stream(), encoder);
    encoder.set_input_array(s_up);
    std::optional<array> b_up;
    if (!is_mxfp8) {
      b_up = cu::ensure_row_contiguous_aligned<16>(inputs[4], stream(), encoder);
      encoder.set_input_array(*b_up);
    }

    const int q_slot = is_mxfp8 ? 1 : 0;
    if (M == 1) {
      cu::KernelArgs args;
      args.append(down_act);
      args.append(w_up);
      args.append(s_up);
      if (is_mxfp8) {
        args.append<CUdeviceptr>(0);
      } else {
        args.append(*b_up);
      }
      args.append(normed);
      args.append(out);
      static constexpr const char* kM1Entries[2][2] = {
          {
              "qwen4_hc_up_mix_u4_m1_cuda<2048, 256, false>",
              "qwen4_hc_up_mix_u4_m1_cuda<2560, 320, false>",
          },
          {
              "qwen4_hc_up_mix_u4_m1_cuda<2048, 256, true>",
              "qwen4_hc_up_mix_u4_m1_cuda<2560, 320, true>",
          },
      };
      auto fn = cu::jit_kernel(
          encoder.device(), qwen4_mhc_source, kM1Entries[q_slot][g_idx]);
      encoder.add_kernel_node_raw(
          fn, dim3(static_cast<uint32_t>(h_dim_ / 8), 1, 1),
          dim3(32, 4, 1), {}, 0, args.args());
      return;
    }

    // Note kernel parameter order: (down_act, w_up, sc_up, bi_up, normed, mixed, M)
    cu::KernelArgs args;
    args.append(down_act);
    args.append(w_up);
    args.append(s_up);
    if (is_mxfp8) {
      args.append<CUdeviceptr>(0);
    } else {
      args.append(*b_up);
    }
    args.append(normed);
    args.append(out);
    args.append<int32_t>(M);

    const bool two_tiles = (M > 8);
    static constexpr const char* kMmaEntries[2][2][2] = {
        {
            {
                "qwen4_hc_up_mix_mma_cuda<2048, 256, 1, false>",
                "qwen4_hc_up_mix_mma_cuda<2048, 256, 2, false>",
            },
            {
                "qwen4_hc_up_mix_mma_cuda<2560, 320, 1, false>",
                "qwen4_hc_up_mix_mma_cuda<2560, 320, 2, false>",
            },
        },
        {
            {
                "qwen4_hc_up_mix_mma_cuda<2048, 256, 1, true>",
                "qwen4_hc_up_mix_mma_cuda<2048, 256, 2, true>",
            },
            {
                "qwen4_hc_up_mix_mma_cuda<2560, 320, 1, true>",
                "qwen4_hc_up_mix_mma_cuda<2560, 320, 2, true>",
            },
        },
    };
    auto fn = cu::jit_kernel(
        encoder.device(), qwen4_mhc_source,
        kMmaEntries[q_slot][g_idx][two_tiles ? 1 : 0]);
    const uint32_t grid_y = two_tiles ? static_cast<uint32_t>((M + 15) / 16) : 1u;
    encoder.add_kernel_node_raw(
        fn, dim3(static_cast<uint32_t>(h_dim_ / 16), grid_y, 1),
        dim3(32, 4, 1), {}, 0, args.args());
  }

  DEFINE_NAME(Qwen4HcUpMixCuda)
  bool is_equivalent(const Primitive& other) const override {
    const auto* rhs = dynamic_cast<const Qwen4HcUpMixCuda*>(&other);
    return rhs && rhs->h_dim_ == h_dim_ && rhs->rank_ == rank_ &&
        rhs->quant_mode_ == quant_mode_;
  }
  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    Shape s = inputs[0].shape();
    s.back() = h_dim_;
    return {std::move(s)};
  }

 private:
  int h_dim_;
  int rank_;
  int quant_mode_;
};

// ============================================================================
// 6. Router Softmax + Top-K + Normalize (1-launch, E <= 512, top_k <= 16)
// ============================================================================
class Qwen4RouterTopkCuda final : public Primitive {
 public:
  Qwen4RouterTopkCuda(Stream stream, int num_experts, int top_k)
      : Primitive(stream), num_experts_(num_experts), top_k_(top_k) {}

  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error("Qwen4RouterTopkCuda requires CUDA");
  }

  void eval_gpu(
      const std::vector<array>& inputs, std::vector<array>& outputs) override {
    auto& encoder = cu::get_command_encoder(stream());
    array logits =
        cu::ensure_row_contiguous_aligned<4>(inputs[0], stream(), encoder);
    const int M = static_cast<int>(logits.size() / static_cast<size_t>(num_experts_));
    if (M < 1 || M > 65535 || num_experts_ < 1 || num_experts_ > 512 ||
        top_k_ < 1 || top_k_ > 16 || top_k_ > num_experts_) {
      throw std::invalid_argument("Qwen4RouterTopkCuda: unsupported replay shape");
    }

    auto& out_ids = outputs[0];
    auto& out_scores = outputs[1];
    out_ids.set_data(cu::malloc_async(out_ids.nbytes(), encoder));
    out_scores.set_data(cu::malloc_async(out_scores.nbytes(), encoder));

    encoder.set_input_array(logits);
    encoder.set_output_array(out_ids);
    encoder.set_output_array(out_scores);

    const bool is_fp32 = (logits.dtype() == float32);
    const bool small_e = (num_experts_ <= 256);
    static constexpr const char* kTopkEntries[2][2] = {
        {
            "qwen4_router_topk_cuda<false, false>",
            "qwen4_router_topk_cuda<false, true>",
        },
        {
            "qwen4_router_topk_cuda<true, false>",
            "qwen4_router_topk_cuda<true, true>",
        },
    };
    auto fn = cu::jit_kernel(
        encoder.device(), qwen4_mhc_source,
        kTopkEntries[is_fp32 ? 1 : 0][small_e ? 1 : 0]);
    cu::KernelArgs args;
    args.append(logits);
    args.append(out_ids);
    args.append(out_scores);
    args.append<int32_t>(M);
    args.append<int32_t>(num_experts_);
    args.append<int32_t>(top_k_);
    encoder.add_kernel_node_raw(
        fn, dim3(static_cast<uint32_t>(M), 1, 1), dim3(32, 1, 1), {}, 0,
        args.args());
  }

  DEFINE_NAME(Qwen4RouterTopkCuda)
  bool is_equivalent(const Primitive& other) const override {
    const auto* rhs = dynamic_cast<const Qwen4RouterTopkCuda*>(&other);
    return rhs && rhs->num_experts_ == num_experts_ && rhs->top_k_ == top_k_;
  }
  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    Shape s = inputs[0].shape();
    s.back() = top_k_;
    return {s, s};
  }

 private:
  int num_experts_;
  int top_k_;
};

// ============================================================================
// 7. Prefill mHC Mix (`sigmoid(up) * normed` + 4-stream mean, W=4*H -> H)
// ============================================================================
class Qwen4PrefillHcMixCuda final : public Primitive {
 public:
  Qwen4PrefillHcMixCuda(Stream stream, int h_dim)
      : Primitive(stream), h_dim_(h_dim) {}

  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error("Qwen4PrefillHcMixCuda requires CUDA");
  }

  void eval_gpu(
      const std::vector<array>& inputs, std::vector<array>& outputs) override {
    auto& encoder = cu::get_command_encoder(stream());
    array up = cu::ensure_row_contiguous_aligned<16>(inputs[0], stream(), encoder);
    array normed =
        cu::ensure_row_contiguous_aligned<16>(inputs[1], stream(), encoder);
    const int W = 4 * h_dim_;
    const int M = static_cast<int>(up.size() / W);
    if (M < 1 || M > 65535 || normed.size() != up.size()) {
      throw std::invalid_argument("Qwen4PrefillHcMixCuda: unsupported shape");
    }
    auto& out = outputs[0];
    out.set_data(cu::malloc_async(out.nbytes(), encoder));
    encoder.set_input_array(up);
    encoder.set_input_array(normed);
    encoder.set_output_array(out);
    auto fn = cu::jit_kernel(
        encoder.device(), qwen4_mhc_source,
        (h_dim_ == 2048) ? "qwen4_prefill_hc_mix_cuda<2048>"
                         : "qwen4_prefill_hc_mix_cuda<2560>");
    cu::KernelArgs args;
    args.append(up);
    args.append(normed);
    args.append(out);
    args.append<int32_t>(M);
    encoder.add_kernel_node_raw(
        fn, dim3(1, M, 1), dim3(static_cast<uint32_t>(h_dim_ / 8), 1, 1),
        {}, 0, args.args());
  }

  DEFINE_NAME(Qwen4PrefillHcMixCuda)
  bool is_equivalent(const Primitive& other) const override {
    const auto* rhs = dynamic_cast<const Qwen4PrefillHcMixCuda*>(&other);
    return rhs && rhs->h_dim_ == h_dim_;
  }
  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    Shape s = inputs[0].shape();
    s.back() = h_dim_;
    return {std::move(s)};
  }

 private:
  int h_dim_;
};

class Qwen4StreamMeanCuda final : public Primitive {
 public:
  Qwen4StreamMeanCuda(Stream stream, int h_dim)
      : Primitive(stream), h_dim_(h_dim) {}

  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error("Qwen4StreamMeanCuda requires CUDA");
  }

  void eval_gpu(
      const std::vector<array>& inputs, std::vector<array>& outputs) override {
    auto& encoder = cu::get_command_encoder(stream());
    array x = cu::ensure_row_contiguous_aligned<16>(inputs[0], stream(), encoder);
    const int W = 4 * h_dim_;
    const int M = static_cast<int>(x.size() / W);
    if (M < 1 || M > 65535) {
      throw std::invalid_argument("Qwen4StreamMeanCuda: unsupported shape");
    }
    auto& out = outputs[0];
    out.set_data(cu::malloc_async(out.nbytes(), encoder));
    encoder.set_input_array(x);
    encoder.set_output_array(out);
    auto fn = cu::jit_kernel(
        encoder.device(), qwen4_mhc_source,
        (h_dim_ == 2048) ? "qwen4_stream_mean_cuda<2048>"
                         : "qwen4_stream_mean_cuda<2560>");
    cu::KernelArgs args;
    args.append(x);
    args.append(out);
    args.append<int32_t>(M);
    encoder.add_kernel_node_raw(
        fn, dim3(1, M, 1), dim3(static_cast<uint32_t>(h_dim_ / 8), 1, 1),
        {}, 0, args.args());
  }

  DEFINE_NAME(Qwen4StreamMeanCuda)
  bool is_equivalent(const Primitive& other) const override {
    const auto* rhs = dynamic_cast<const Qwen4StreamMeanCuda*>(&other);
    return rhs && rhs->h_dim_ == h_dim_;
  }
  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    Shape s = inputs[0].shape();
    s.back() = h_dim_;
    return {std::move(s)};
  }

 private:
  int h_dim_;
};

class Qwen4DequantQ8Bf16Cuda final : public Primitive {
 public:
  Qwen4DequantQ8Bf16Cuda(Stream stream, bool symmetric)
      : Primitive(stream), symmetric_(symmetric) {}

  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error("Qwen4DequantQ8Bf16Cuda requires CUDA");
  }

  void eval_gpu(
      const std::vector<array>& inputs, std::vector<array>& outputs) override {
    auto& encoder = cu::get_command_encoder(stream());
    if ((symmetric_ && inputs.size() < 2) || (!symmetric_ && inputs.size() < 3)) {
      throw std::invalid_argument("Qwen4DequantQ8Bf16Cuda: missing inputs");
    }
    const int sb_dtype =
        (inputs[1].dtype() == float16) ? 0
                                       : (inputs[1].dtype() == bfloat16 ? 1 : 2);
    array w = cu::ensure_row_contiguous_aligned<16>(inputs[0], stream(), encoder);
    array sc = (sb_dtype == 2)
        ? cu::ensure_row_contiguous_aligned<4>(inputs[1], stream(), encoder)
        : cu::ensure_row_contiguous_aligned<2>(inputs[1], stream(), encoder);
    std::optional<array> bi;
    if (!symmetric_) {
      bi = (sb_dtype == 2)
          ? cu::ensure_row_contiguous_aligned<4>(inputs[2], stream(), encoder)
          : cu::ensure_row_contiguous_aligned<2>(inputs[2], stream(), encoder);
    }
    const int N = w.shape(0);
    const int K = w.shape(1) * 4;
    const uint32_t grid_k = static_cast<uint32_t>(((K >> 3) + 255) / 256);
    if (N <= 0 || K < 32 || (K & 31) != 0 || grid_k == 0 || grid_k > 65535 ||
        (!symmetric_ && sc.dtype() != bi->dtype())) {
      throw std::invalid_argument("Qwen4DequantQ8Bf16Cuda: unsupported shape");
    }
    static constexpr const char* kEntries[2][3] = {
        {
            "qwen4_dequant_q8_bf16_cuda<0, false>",
            "qwen4_dequant_q8_bf16_cuda<1, false>",
            "qwen4_dequant_q8_bf16_cuda<2, false>",
        },
        {
            "qwen4_dequant_q8_bf16_cuda<0, true>",
            "qwen4_dequant_q8_bf16_cuda<1, true>",
            "qwen4_dequant_q8_bf16_cuda<2, true>",
        },
    };
    auto& out = outputs[0];
    out.set_data(cu::malloc_async(out.nbytes(), encoder));
    encoder.set_input_array(w);
    encoder.set_input_array(sc);
    if (!symmetric_) {
      encoder.set_input_array(*bi);
    }
    encoder.set_output_array(out);
    auto fn = cu::jit_kernel(
        encoder.device(), qwen4_mhc_source,
        kEntries[symmetric_ ? 1 : 0][sb_dtype]);
    cu::KernelArgs args;
    args.append(w);
    args.append(sc);
    if (!symmetric_) {
      args.append(*bi);
    } else {
      args.append<CUdeviceptr>(0);
    }
    args.append(out);
    args.append<int32_t>(N);
    args.append<int32_t>(K);
    encoder.add_kernel_node_raw(
        fn, dim3(static_cast<uint32_t>(N), grid_k, 1), dim3(256, 1, 1), {}, 0,
        args.args());
  }

  DEFINE_NAME(Qwen4DequantQ8Bf16Cuda)
  bool is_equivalent(const Primitive& other) const override {
    const auto* rhs = dynamic_cast<const Qwen4DequantQ8Bf16Cuda*>(&other);
    return rhs && rhs->symmetric_ == symmetric_;
  }
  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    return {Shape{inputs[0].shape(0), inputs[0].shape(1) * 4}};
  }

 private:
  bool symmetric_;
};

// ============================================================================
// 8. Fused L2-Tiled + 2-Stream Ping-Pong BF16 mHC Prefill Primitive
// ============================================================================

bool mhc_cuda_disk_cache_enabled() {
  static const bool enabled = []() {
#if defined(_WIN32)
    wchar_t buf[16] = {};
    DWORD len = GetEnvironmentVariableW(L"MLX_CUDA_DISK_CACHE", buf, 16);
    if (len == 1 && buf[0] == L'0') {
      return false;
    }
    return true;
#else
    const char* v = std::getenv("MLX_CUDA_DISK_CACHE");
    return !(v && v[0] == '0' && v[1] == '\0');
#endif
  }();
  return enabled;
}

// Bundles all 18 fused-HC prefill slice kernels into a single shared JitModule
// per device (process-wide mutex table + thread-local lookup -> zero concurrent
// JitModule::get_kernel race and 1 NVRTC compile per device).
CUfunction qwen4_fused_hc_slice_kernel(cu::Device& device, std::string_view entry) {
  struct DeviceKernelTable {
    std::deque<std::string> entry_storage;
    std::unordered_map<std::string_view, CUfunction> kernels;
  };

  static std::mutex mu;
  static auto* dev_tables =
      new std::unordered_map<int, std::shared_ptr<DeviceKernelTable>>();
  thread_local std::unordered_map<int, std::shared_ptr<DeviceKernelTable>>
      tl_tables;

  const int dev_id = device.cuda_device();
  if (auto tl_it = tl_tables.find(dev_id); tl_it != tl_tables.end()) {
    if (auto kit = tl_it->second->kernels.find(entry);
        kit != tl_it->second->kernels.end()) {
      return kit->second;
    }
  }

  std::shared_ptr<DeviceKernelTable> table;
  {
    std::lock_guard<std::mutex> lk(mu);
    auto it = dev_tables->find(dev_id);
    if (it != dev_tables->end()) {
      table = it->second;
    } else {
      static constexpr const char* kAllEntries[] = {
          "qwen4_inject_norm_4stream_slice_cuda<2048, false, false>",
          "qwen4_inject_norm_4stream_slice_cuda<2048, false, true>",
          "qwen4_inject_norm_4stream_slice_cuda<2048, true, false>",
          "qwen4_inject_norm_4stream_slice_cuda<2048, true, true>",
          "qwen4_inject_norm_4stream_slice_cuda<2560, false, false>",
          "qwen4_inject_norm_4stream_slice_cuda<2560, false, true>",
          "qwen4_inject_norm_4stream_slice_cuda<2560, true, false>",
          "qwen4_inject_norm_4stream_slice_cuda<2560, true, true>",
          "qwen4_hc_down_act_bf16_slice_cuda<8192, 256, 0>",
          "qwen4_hc_down_act_bf16_slice_cuda<8192, 256, 2>",
          "qwen4_hc_down_act_bf16_slice_cuda<8192, 256, 3>",
          "qwen4_hc_down_act_bf16_slice_cuda<8192, 256, 4>",
          "qwen4_hc_down_act_bf16_slice_cuda<10240, 320, 0>",
          "qwen4_hc_down_act_bf16_slice_cuda<10240, 320, 2>",
          "qwen4_hc_down_act_bf16_slice_cuda<10240, 320, 3>",
          "qwen4_hc_down_act_bf16_slice_cuda<10240, 320, 4>",
          "qwen4_hc_up_mix_bf16_slice_cuda<2048, 256>",
          "qwen4_hc_up_mix_bf16_slice_cuda<2560, 320>",
      };
      const std::string_view src(
          qwen4_mhc_source, sizeof(qwen4_mhc_source) - 1);
      static const uint64_t module_hash = [&]() {
        uint64_t h = cu::fnv1a_64(src);
        for (const char* name : kAllEntries) {
          h ^= cu::fnv1a_64(name) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        }
        return h;
      }();
      const bool use_disk_cache = mhc_cuda_disk_cache_enabled();
      const std::string module_name = use_disk_cache
          ? ("mlx_node_qwen4_fused_hc_slice_" + std::to_string(module_hash) +
             "_" + cu::jit_cache_signature(device))
          : ("mlx_node_qwen4_fused_hc_slice_" + std::to_string(module_hash) +
             "_" + std::to_string(device.compute_capability_major()) + "_" +
             std::to_string(device.compute_capability_minor()));

      auto& module = cu::get_jit_module(
          device,
          module_name,
          [&] {
            std::vector<std::string> names;
            names.reserve(std::size(kAllEntries));
            for (const char* name : kAllEntries) {
              names.emplace_back(name);
            }
            return std::make_tuple(false, std::string(src), std::move(names));
          },
          /*use_disk_cache=*/use_disk_cache);

      auto built = std::make_shared<DeviceKernelTable>();
      built->kernels.reserve(std::size(kAllEntries));
      for (const char* name : kAllEntries) {
        CUfunction fn = module.get_kernel(name);
        built->entry_storage.emplace_back(name);
        built->kernels.emplace(
            std::string_view(built->entry_storage.back()), fn);
      }
      table = std::move(built);
      dev_tables->emplace(dev_id, table);
    }
  }

  tl_tables[dev_id] = table;
  if (auto kit = table->kernels.find(entry); kit != table->kernels.end()) {
    return kit->second;
  }
  throw std::runtime_error(
      "qwen4_fused_hc_slice_kernel: unknown kernel entry '" +
      std::string(entry) + "'");
}

struct Qwen4FusedHcWorkspace {
  std::mutex mu;
  uint64_t use_gen = 0;
  size_t cap_normed = 0;  // BF16 elements in L2-tiled normed scratch
  size_t cap_down = 0;    // BF16 elements in L2-tiled down scratch
  std::optional<array> normed;
  std::optional<array> down;

  void reset_locked() {
    normed.reset();
    down.reset();
    cap_normed = 0;
    cap_down = 0;
  }

  void ensure_buffers_locked(
      size_t need_normed, size_t need_down, cu::CommandEncoder& encoder) {
    const bool alloc_normed = (need_normed > cap_normed || !normed);
    const bool alloc_down = (need_down > cap_down || !down);
    if (!alloc_normed && !alloc_down) {
      return;
    }
    // Allocate into locals first so OOM leaves existing workspace intact.
    std::optional<array> new_normed;
    std::optional<array> new_down;
    if (alloc_normed) {
      new_normed.emplace(
          alloc_persistent({static_cast<int>(need_normed)}, bfloat16, encoder));
    }
    if (alloc_down) {
      new_down.emplace(
          alloc_persistent({static_cast<int>(need_down)}, bfloat16, encoder));
    }
    auto retire = [&](std::optional<array>& opt) {
      if (opt) {
        encoder.add_temporary(std::move(*opt));
        opt.reset();
      }
    };
    if (alloc_normed) {
      retire(normed);
      normed = std::move(new_normed);
      cap_normed = need_normed;
    }
    if (alloc_down) {
      retire(down);
      down = std::move(new_down);
      cap_down = need_down;
    }
  }
};

int fused_hc_slice_rows(int h_dim) {
  static const int env_override = []() {
    int val = 0;
#if defined(_WIN32)
    wchar_t buf[32] = {};
    DWORD len = GetEnvironmentVariableW(L"MLX_QWEN4_HC_SLICE", buf, 32);
    if (len > 0 && len < 32) {
      wchar_t* end = nullptr;
      long parsed = std::wcstol(buf, &end, 10);
      if (end != buf && end && *end == L'\0' && parsed >= 64) {
        val = static_cast<int>(std::clamp<long>(parsed, 64, 4096));
      }
    }
#else
    if (const char* v = std::getenv("MLX_QWEN4_HC_SLICE")) {
      char* end = nullptr;
      long parsed = std::strtol(v, &end, 10);
      if (end != v && end && *end == '\0' && parsed >= 64) {
        val = static_cast<int>(std::clamp<long>(parsed, 64, 4096));
      }
    }
#endif
    return val;
  }();
  if (env_override > 0) {
    return env_override;
  }
  // 512 rows for H <= 2048 -> 8 MiB normed + 0.25 MiB down + 8 MiB weights =
  // 16.25 MiB (< 24 MiB GB10 L2) with 4x fewer WDDM launches than 256.
  return (h_dim <= 2048) ? 512 : 384;
}

Qwen4FusedHcWorkspace& get_fused_hc_workspace(int dev, int stream_idx) {
  static std::mutex mu;
  // Intentionally leaked so GPU buffers/streams are not destroyed during teardown.
  static auto* map = new std::unordered_map<uint64_t, Qwen4FusedHcWorkspace>();
  static const bool registered = []() {
    mlx_cuda_register_workspace_cleaner([]() {
      std::vector<Qwen4FusedHcWorkspace*> entries;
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

class Qwen4FusedHcPrefillCuda final : public Primitive {
 public:
  Qwen4FusedHcPrefillCuda(
      Stream stream,
      int h_dim,
      int rank,
      bool has_inject,
      int inj_mode,
      float eps,
      float weight_offset)
      : Primitive(stream),
        h_dim_(h_dim),
        rank_(rank),
        has_inject_(has_inject),
        inj_mode_(inj_mode),
        eps_(eps),
        weight_offset_(weight_offset) {}

  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error("Qwen4FusedHcPrefillCuda requires CUDA");
  }

  void eval_gpu(
      const std::vector<array>& inputs, std::vector<array>& outputs) override {
    auto& encoder = cu::get_command_encoder(stream());
    const int W = 4 * h_dim_;
    const int h_idx = (h_dim_ == 2048) ? 0 : 1;

    size_t in_idx = 0;
    array x = cu::ensure_row_contiguous_aligned<16>(
        inputs[in_idx++], stream(), encoder);
    std::optional<array> branch_opt;
    std::optional<array> prev_gate_opt;
    if (has_inject_) {
      branch_opt = cu::ensure_row_contiguous_aligned<16>(
          inputs[in_idx++], stream(), encoder);
      prev_gate_opt = cu::ensure_row_contiguous_aligned<2>(
          inputs[in_idx++], stream(), encoder);
    }
    array norm_w = cu::ensure_row_contiguous_aligned<16>(
        inputs[in_idx++], stream(), encoder);
    array w_down = cu::ensure_row_contiguous_aligned<16>(
        inputs[in_idx++], stream(), encoder);
    array w_up = cu::ensure_row_contiguous_aligned<16>(
        inputs[in_idx++], stream(), encoder);
    std::optional<array> w_inj_opt;
    if (inj_mode_ != 0) {
      w_inj_opt = cu::ensure_row_contiguous_aligned<16>(
          inputs[in_idx++], stream(), encoder);
    }

    const int M = static_cast<int>(x.size() / static_cast<size_t>(W));
    if (M < 1 || M > 65535) {
      throw std::invalid_argument("Qwen4FusedHcPrefillCuda: unsupported M");
    }

    size_t out_idx = 0;
    array* out_x_ptr = nullptr;
    if (has_inject_) {
      out_x_ptr = &outputs[out_idx++];
      out_x_ptr->set_data(cu::malloc_async(out_x_ptr->nbytes(), encoder));
    }
    array& out_mixed = outputs[out_idx++];
    out_mixed.set_data(cu::malloc_async(out_mixed.nbytes(), encoder));
    array* out_next_gate_ptr = nullptr;
    if (inj_mode_ != 0) {
      out_next_gate_ptr = &outputs[out_idx++];
      out_next_gate_ptr->set_data(
          cu::malloc_async(out_next_gate_ptr->nbytes(), encoder));
    }

    const int m_slice = std::min(M, fused_hc_slice_rows(h_dim_));
    const int num_slices = (M + m_slice - 1) / m_slice;
    const size_t need_normed =
        static_cast<size_t>(m_slice) * static_cast<size_t>(W);
    const size_t need_down =
        static_cast<size_t>(m_slice) * static_cast<size_t>(rank_);

    auto& ws = get_fused_hc_workspace(
        encoder.device().cuda_device(), stream().index);
    uint64_t my_gen = 0;
    std::optional<array> normed_ref;
    std::optional<array> down_ref;
    {
      std::lock_guard<std::mutex> lk(ws.mu);
      ws.ensure_buffers_locked(need_normed, need_down, encoder);
      my_gen = ++ws.use_gen;
      normed_ref = ws.normed;
      down_ref = ws.down;
    }
    encoder.add_temporary(*normed_ref);
    encoder.add_temporary(*down_ref);
    encoder.add_completed_handler([&ws, my_gen]() {
      std::lock_guard<std::mutex> lk(ws.mu);
      if (ws.use_gen == my_gen) {
        ws.reset_locked();
      }
    });

    static constexpr const char* kNormEntries[2][2][2] = {
        {
            {"qwen4_inject_norm_4stream_slice_cuda<2048, false, false>",
             "qwen4_inject_norm_4stream_slice_cuda<2048, false, true>"},
            {"qwen4_inject_norm_4stream_slice_cuda<2048, true, false>",
             "qwen4_inject_norm_4stream_slice_cuda<2048, true, true>"},
        },
        {
            {"qwen4_inject_norm_4stream_slice_cuda<2560, false, false>",
             "qwen4_inject_norm_4stream_slice_cuda<2560, false, true>"},
            {"qwen4_inject_norm_4stream_slice_cuda<2560, true, false>",
             "qwen4_inject_norm_4stream_slice_cuda<2560, true, true>"},
        },
    };
    static constexpr const char* kDownEntries[2][4] = {
        {
            "qwen4_hc_down_act_bf16_slice_cuda<8192, 256, 0>",
            "qwen4_hc_down_act_bf16_slice_cuda<8192, 256, 2>",
            "qwen4_hc_down_act_bf16_slice_cuda<8192, 256, 3>",
            "qwen4_hc_down_act_bf16_slice_cuda<8192, 256, 4>",
        },
        {
            "qwen4_hc_down_act_bf16_slice_cuda<10240, 320, 0>",
            "qwen4_hc_down_act_bf16_slice_cuda<10240, 320, 2>",
            "qwen4_hc_down_act_bf16_slice_cuda<10240, 320, 3>",
            "qwen4_hc_down_act_bf16_slice_cuda<10240, 320, 4>",
        },
    };
    static constexpr const char* kUpEntries[2] = {
        "qwen4_hc_up_mix_bf16_slice_cuda<2048, 256>",
        "qwen4_hc_up_mix_bf16_slice_cuda<2560, 320>",
    };

    const bool w_fp32 = (norm_w.dtype() == float32);
    const int mode_slot = (inj_mode_ == 0) ? 0 : (inj_mode_ - 1);
    CUfunction fn_norm = qwen4_fused_hc_slice_kernel(
        encoder.device(),
        kNormEntries[h_idx][has_inject_ ? 1 : 0][w_fp32 ? 1 : 0]);
    CUfunction fn_down = qwen4_fused_hc_slice_kernel(
        encoder.device(), kDownEntries[h_idx][mode_slot]);
    CUfunction fn_up =
        qwen4_fused_hc_slice_kernel(encoder.device(), kUpEntries[h_idx]);
    ensure_mhc_smem_carveout(fn_norm, 0);
    ensure_mhc_smem_carveout(fn_down, 100);
    ensure_mhc_smem_carveout(fn_up, 100);

    const uint32_t norm_block_x = static_cast<uint32_t>(h_dim_ / 8);
    const int down_n_blocks = (rank_ / 64) + (inj_mode_ != 0 ? 1 : 0);
    const int up_h_tiles = h_dim_ / 32;

    auto make_norm_args = [&](int m0, int cur_m) {
      cu::KernelArgs args;
      args.append(x);
      if (has_inject_) {
        args.append(*branch_opt);
        args.append(*prev_gate_opt);
      } else {
        args.append<CUdeviceptr>(0);
        args.append<CUdeviceptr>(0);
      }
      args.append(norm_w);
      if (has_inject_) {
        args.append(*out_x_ptr);
      } else {
        args.append<CUdeviceptr>(0);
      }
      args.append(*normed_ref);
      args.append<int32_t>(m0);
      args.append<int32_t>(cur_m);
      args.append<float>(eps_);
      args.append<float>(weight_offset_);
      return args;
    };

    auto make_down_args = [&](int m0, int cur_m) {
      cu::KernelArgs args;
      args.append(*normed_ref);
      args.append(w_down);
      if (inj_mode_ != 0) {
        args.append(*w_inj_opt);
      } else {
        args.append<CUdeviceptr>(0);
      }
      args.append(*down_ref);
      if (inj_mode_ != 0) {
        args.append(*out_next_gate_ptr);
      } else {
        args.append<CUdeviceptr>(0);
      }
      args.append<int32_t>(m0);
      args.append<int32_t>(cur_m);
      return args;
    };

    auto make_up_args = [&](int m0, int cur_m) {
      cu::KernelArgs args;
      args.append(*down_ref);
      args.append(w_up);
      args.append(*normed_ref);
      args.append(out_mixed);
      args.append<int32_t>(m0);
      args.append<int32_t>(cur_m);
      return args;
    };

    // Single-stream L2-tiled slice loop directly via CommandEncoder (works
    // identically in eager mode and CUDA Graph mode with full 48-SM occupancy
    // and zero cross-stream WDDM event overhead).
    for (int k = 0; k < num_slices; ++k) {
      const int m0 = k * m_slice;
      const int cur_m = std::min(m_slice, M - m0);
      const uint32_t norm_grid = static_cast<uint32_t>(std::min(cur_m, 96));
      const uint32_t down_grid =
          static_cast<uint32_t>(((cur_m + 31) / 32) * down_n_blocks);
      const uint32_t up_grid =
          static_cast<uint32_t>(((cur_m + 63) / 64) * up_h_tiles);

      // 1. inject + 4-stream norm -> normed_ref (L2-hot)
      {
        encoder.set_input_array(x);
        if (has_inject_) {
          encoder.set_input_array(*branch_opt);
          encoder.set_input_array(*prev_gate_opt);
          encoder.set_output_array(*out_x_ptr);
        }
        encoder.set_input_array(norm_w);
        encoder.set_output_array(*normed_ref);
        auto args = make_norm_args(m0, cur_m);
        encoder.add_kernel_node_raw(
            fn_norm, dim3(norm_grid, 1, 1), dim3(norm_block_x, 1, 1), {}, 0,
            args.args());
      }
      // 2. down_act (+ optional next_gate) -> down_ref (L2-hot)
      {
        encoder.set_input_array(*normed_ref);
        encoder.set_input_array(w_down);
        if (inj_mode_ != 0) {
          encoder.set_input_array(*w_inj_opt);
          encoder.set_output_array(*out_next_gate_ptr);
        }
        encoder.set_output_array(*down_ref);
        auto args = make_down_args(m0, cur_m);
        encoder.add_kernel_node_raw(
            fn_down, dim3(down_grid, 1, 1), dim3(256, 1, 1), {}, 0,
            args.args());
      }
      // 3. up_mix -> out_mixed (mark workspace as outputs to serialize reuse)
      {
        encoder.set_input_array(*down_ref);
        encoder.set_input_array(w_up);
        encoder.set_input_array(*normed_ref);
        encoder.set_output_array(out_mixed);
        encoder.set_output_array(*normed_ref);
        encoder.set_output_array(*down_ref);
        auto args = make_up_args(m0, cur_m);
        encoder.add_kernel_node_raw(
            fn_up, dim3(up_grid, 1, 1), dim3(256, 1, 1), {}, 0, args.args());
      }
    }
  }

  DEFINE_NAME(Qwen4FusedHcPrefillCuda)
  bool is_equivalent(const Primitive& other) const override {
    const auto* rhs = dynamic_cast<const Qwen4FusedHcPrefillCuda*>(&other);
    return rhs && rhs->h_dim_ == h_dim_ && rhs->rank_ == rank_ &&
        rhs->has_inject_ == has_inject_ && rhs->inj_mode_ == inj_mode_ &&
        rhs->eps_ == eps_ && rhs->weight_offset_ == weight_offset_;
  }
  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    std::vector<Shape> out;
    if (has_inject_) {
      out.push_back(inputs[0].shape());
    }
    Shape mixed_shape = inputs[0].shape();
    mixed_shape.back() = h_dim_;
    out.push_back(std::move(mixed_shape));
    if (inj_mode_ != 0) {
      Shape gate_shape = inputs[0].shape();
      gate_shape.back() = kHc;
      out.push_back(std::move(gate_shape));
    }
    return out;
  }

 private:
  int h_dim_;
  int rank_;
  bool has_inject_;
  int inj_mode_;
  float eps_;
  float weight_offset_;
};

}  // namespace
}  // namespace mlx::core::qwen4_ops

extern "C" bool mlx_qwen4_inject_norm_cuda(
    mlx_array* x_h, mlx_array* branch_h, mlx_array* gate_h,
    mlx_array* norm_w_h, float eps, float weight_offset,
    mlx_array** out_x, mlx_array** out_normed) {
  if (out_x) *out_x = nullptr;
  if (out_normed) *out_normed = nullptr;
  try {
    using namespace mlx::core;
    using namespace mlx::core::qwen4_ops;
    using namespace mlx_node::qwen4_cuda;
    if (!x_h || default_device() != Device::gpu) {
      return false;
    }
    const bool has_inject = (branch_h != nullptr) || (gate_h != nullptr);
    const bool has_norm = (norm_w_h != nullptr) || (out_normed != nullptr);
    if (!has_inject && !has_norm) {
      return false;
    }
    if (has_inject && (!branch_h || !gate_h || !out_x)) {
      return false;
    }
    if (has_norm && (!norm_w_h || !out_normed)) {
      return false;
    }
    const auto& x = *reinterpret_cast<array*>(x_h);
    int H = 0, rank = 0;
    if (x.dtype() != bfloat16 || x.ndim() < 2 ||
        !match_mhc_geom_from_w(static_cast<int>(x.shape(-1)), H, rank)) {
      return false;
    }
    const int W = 4 * H;
    const int64_t m64 = static_cast<int64_t>(x.size()) / W;
    if (m64 < 1 || m64 > 65535) {
      return false;
    }
    auto stream = default_stream(Device::gpu);
    if (has_inject && !has_norm) {
      const auto& branch = *reinterpret_cast<array*>(branch_h);
      const auto& gate = *reinterpret_cast<array*>(gate_h);
      if (branch.dtype() != bfloat16 ||
          branch.size() != static_cast<size_t>(m64) * H ||
          gate.dtype() != bfloat16 ||
          gate.size() != static_cast<size_t>(m64) * kHc) {
        return false;
      }
      auto results = array::make_arrays(
          {x.shape()}, {bfloat16},
          std::make_shared<Qwen4InjectNormCuda>(
              stream, H, true, false, 0.0f, 0.0f),
          {x, branch, gate});
      *out_x = reinterpret_cast<mlx_array*>(new array(std::move(results[0])));
      return true;
    }
    const auto& norm_w = *reinterpret_cast<array*>(norm_w_h);
    if ((norm_w.dtype() != float32 && norm_w.dtype() != bfloat16) ||
        norm_w.size() != static_cast<size_t>(W)) {
      return false;
    }
    if (has_inject) {
      const auto& branch = *reinterpret_cast<array*>(branch_h);
      const auto& gate = *reinterpret_cast<array*>(gate_h);
      if (branch.dtype() != bfloat16 ||
          branch.size() != static_cast<size_t>(m64) * H ||
          gate.dtype() != bfloat16 ||
          gate.size() != static_cast<size_t>(m64) * kHc) {
        return false;
      }
      auto results = array::make_arrays(
          {x.shape(), x.shape()}, {bfloat16, bfloat16},
          std::make_shared<Qwen4InjectNormCuda>(
              stream, H, true, true, eps, weight_offset),
          {x, branch, gate, norm_w});
      *out_x = reinterpret_cast<mlx_array*>(new array(std::move(results[0])));
      *out_normed = reinterpret_cast<mlx_array*>(new array(std::move(results[1])));
    } else {
      auto results = array::make_arrays(
          {x.shape()}, {bfloat16},
          std::make_shared<Qwen4InjectNormCuda>(
              stream, H, false, true, eps, weight_offset),
          {x, norm_w});
      if (out_x) {
        *out_x = reinterpret_cast<mlx_array*>(new array(x));
      }
      *out_normed = reinterpret_cast<mlx_array*>(new array(std::move(results[0])));
    }
    return true;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "mlx_qwen4_inject_norm_cuda: %s\n", e.what());
    return false;
  }
}

extern "C" bool mlx_qwen4_hc_down_act_cuda(
    mlx_array* normed_h, mlx_array* w_down_h, mlx_array* s_down_h,
    mlx_array* b_down_h, mlx_array* w_inj_h, mlx_array* s_inj_h,
    mlx_array* b_inj_h, int32_t inj_mode,
    mlx_array** out_down, mlx_array** out_inj) {
  if (out_down) *out_down = nullptr;
  if (out_inj) *out_inj = nullptr;
  try {
    using namespace mlx::core;
    using namespace mlx::core::qwen4_ops;
    using namespace mlx_node::qwen4_cuda;
    if (!normed_h || !w_down_h || !out_down ||
        inj_mode < 0 || inj_mode > 4 || default_device() != Device::gpu ||
        cu::device(Device::gpu).compute_capability_major() < 8) {
      return false;
    }
    if (inj_mode != 0 && !out_inj) {
      return false;
    }
    const auto& normed = *reinterpret_cast<array*>(normed_h);
    const auto& w_down = *reinterpret_cast<array*>(w_down_h);
    int H = 0, rank = 0;
    if (normed.dtype() != bfloat16 || normed.ndim() < 2 ||
        !match_mhc_geom_from_w(static_cast<int>(normed.shape(-1)), H, rank)) {
      return false;
    }
    const int W = 4 * H;
    const int64_t m64 = static_cast<int64_t>(normed.size()) / W;
    if (m64 < 1 || m64 > 65535) {
      return false;
    }

    const bool is_bf16 =
        (s_down_h == nullptr && b_down_h == nullptr && w_down.dtype() == bfloat16);
    const bool is_mxfp8 =
        (s_down_h != nullptr && b_down_h == nullptr && w_down.dtype() == uint32 &&
         reinterpret_cast<array*>(s_down_h)->dtype() == uint8);
    const int quant_mode = is_bf16 ? 1 : (is_mxfp8 ? 2 : 0);
    std::vector<array> inputs;
    if (quant_mode == 1) {
      if (w_down.ndim() != 2 || w_down.shape(0) != rank ||
          w_down.shape(1) != W || inj_mode == 1) {
        return false;
      }
      inputs.push_back(normed);
      inputs.push_back(w_down);
    } else if (quant_mode == 2) {
      const auto& s_down = *reinterpret_cast<array*>(s_down_h);
      if (w_down.ndim() != 2 || w_down.shape(0) != rank ||
          w_down.shape(1) != W / 4 || s_down.ndim() != 2 ||
          s_down.shape(0) != rank || s_down.shape(1) != W / 32) {
        return false;
      }
      inputs.push_back(normed);
      inputs.push_back(w_down);
      inputs.push_back(s_down);
    } else {
      if (!s_down_h || !b_down_h) {
        return false;
      }
      const auto& s_down = *reinterpret_cast<array*>(s_down_h);
      const auto& b_down = *reinterpret_cast<array*>(b_down_h);
      if (w_down.dtype() != uint32 || w_down.ndim() != 2 ||
          w_down.shape(0) != rank || w_down.shape(1) != W / 4 ||
          s_down.dtype() != float16 || s_down.ndim() != 2 ||
          s_down.shape(0) != rank || s_down.shape(1) != W / 32 ||
          b_down.dtype() != float16 || b_down.ndim() != 2 ||
          b_down.shape(0) != rank || b_down.shape(1) != W / 32) {
        return false;
      }
      inputs.push_back(normed);
      inputs.push_back(w_down);
      inputs.push_back(s_down);
      inputs.push_back(b_down);
    }

    if (inj_mode == 0) {
      if (w_inj_h || s_inj_h || b_inj_h) {
        return false;
      }
    } else if (inj_mode == 1) {
      if (quant_mode == 2) {
        if (!w_inj_h || !s_inj_h || b_inj_h) {
          return false;
        }
        const auto& w_inj = *reinterpret_cast<array*>(w_inj_h);
        const auto& s_inj = *reinterpret_cast<array*>(s_inj_h);
        if (w_inj.dtype() != uint32 || w_inj.ndim() != 2 ||
            w_inj.shape(0) != kHc || w_inj.shape(1) != W / 4 ||
            s_inj.dtype() != uint8 || s_inj.ndim() != 2 ||
            s_inj.shape(0) != kHc || s_inj.shape(1) != W / 32) {
          return false;
        }
        inputs.push_back(w_inj);
        inputs.push_back(s_inj);
      } else {
        if (!w_inj_h || !s_inj_h || !b_inj_h) {
          return false;
        }
        const auto& w_inj = *reinterpret_cast<array*>(w_inj_h);
        const auto& s_inj = *reinterpret_cast<array*>(s_inj_h);
        const auto& b_inj = *reinterpret_cast<array*>(b_inj_h);
        if (w_inj.dtype() != uint32 || w_inj.ndim() != 2 ||
            w_inj.shape(0) != kHc || w_inj.shape(1) != W / 4 ||
            s_inj.dtype() != float16 || s_inj.ndim() != 2 ||
            s_inj.shape(0) != kHc || s_inj.shape(1) != W / 32 ||
            b_inj.dtype() != float16 || b_inj.ndim() != 2 ||
            b_inj.shape(0) != kHc || b_inj.shape(1) != W / 32) {
          return false;
        }
        inputs.push_back(w_inj);
        inputs.push_back(s_inj);
        inputs.push_back(b_inj);
      }
    } else {
      if (!w_inj_h || s_inj_h || b_inj_h) {
        return false;
      }
      const auto& w_inj = *reinterpret_cast<array*>(w_inj_h);
      const Dtype want_dt =
          (inj_mode == 2) ? bfloat16 : ((inj_mode == 3) ? float16 : float32);
      if (w_inj.dtype() != want_dt || w_inj.ndim() != 2 ||
          w_inj.shape(0) != kHc || w_inj.shape(1) != W) {
        return false;
      }
      inputs.push_back(w_inj);
    }

    Shape down_shape = normed.shape();
    down_shape.back() = rank;
    auto stream = default_stream(Device::gpu);
    if (inj_mode != 0) {
      Shape inj_shape = normed.shape();
      inj_shape.back() = kHc;
      auto results = array::make_arrays(
          {std::move(down_shape), std::move(inj_shape)}, {bfloat16, bfloat16},
          std::make_shared<Qwen4HcDownActCuda>(
              stream, W, rank, inj_mode, quant_mode),
          std::move(inputs));
      *out_down = reinterpret_cast<mlx_array*>(new array(std::move(results[0])));
      *out_inj = reinterpret_cast<mlx_array*>(new array(std::move(results[1])));
    } else {
      auto results = array::make_arrays(
          {std::move(down_shape)}, {bfloat16},
          std::make_shared<Qwen4HcDownActCuda>(stream, W, rank, 0, quant_mode),
          std::move(inputs));
      *out_down = reinterpret_cast<mlx_array*>(new array(std::move(results[0])));
    }
    return true;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "mlx_qwen4_hc_down_act_cuda: %s\n", e.what());
    return false;
  }
}

extern "C" mlx_array* mlx_qwen4_hc_up_mix_cuda(
    mlx_array* down_act_h, mlx_array* normed_h,
    mlx_array* w_up_h, mlx_array* s_up_h, mlx_array* b_up_h) {
  try {
    using namespace mlx::core;
    using namespace mlx::core::qwen4_ops;
    using namespace mlx_node::qwen4_cuda;
    if (!down_act_h || !normed_h || !w_up_h ||
        default_device() != Device::gpu ||
        cu::device(Device::gpu).compute_capability_major() < 8) {
      return nullptr;
    }
    const auto& down_act = *reinterpret_cast<array*>(down_act_h);
    const auto& normed = *reinterpret_cast<array*>(normed_h);
    const auto& w_up = *reinterpret_cast<array*>(w_up_h);
    int H = 0, rank = 0;
    if (normed.dtype() != bfloat16 || normed.ndim() < 2 ||
        !match_mhc_geom_from_w(static_cast<int>(normed.shape(-1)), H, rank) ||
        down_act.dtype() != bfloat16 || down_act.ndim() < 2 ||
        down_act.shape(-1) != rank) {
      return nullptr;
    }
    const int W = 4 * H;
    const int64_t m64 = static_cast<int64_t>(down_act.size()) / rank;
    if (m64 < 1 || (m64 + 15) / 16 > 65535 ||
        normed.size() != static_cast<size_t>(m64) * W) {
      return nullptr;
    }
    const bool is_bf16 =
        (s_up_h == nullptr && b_up_h == nullptr && w_up.dtype() == bfloat16);
    const bool is_mxfp8 =
        (s_up_h != nullptr && b_up_h == nullptr && w_up.dtype() == uint32 &&
         reinterpret_cast<array*>(s_up_h)->dtype() == uint8);
    const int quant_mode = is_bf16 ? 1 : (is_mxfp8 ? 2 : 0);
    std::vector<array> inputs;
    if (quant_mode == 1) {
      if (w_up.ndim() != 2 || w_up.shape(0) != W || w_up.shape(1) != rank) {
        return nullptr;
      }
      inputs = {down_act, normed, w_up};
    } else if (quant_mode == 2) {
      const auto& s_up = *reinterpret_cast<array*>(s_up_h);
      if (w_up.ndim() != 2 || w_up.shape(0) != W || w_up.shape(1) != rank / 4 ||
          s_up.ndim() != 2 || s_up.shape(0) != W || s_up.shape(1) != rank / 32) {
        return nullptr;
      }
      inputs = {down_act, normed, w_up, s_up};
    } else {
      if (!s_up_h || !b_up_h) {
        return nullptr;
      }
      const auto& s_up = *reinterpret_cast<array*>(s_up_h);
      const auto& b_up = *reinterpret_cast<array*>(b_up_h);
      if (w_up.dtype() != uint32 || w_up.ndim() != 2 ||
          w_up.shape(0) != W || w_up.shape(1) != rank / 4 ||
          s_up.dtype() != float16 || s_up.ndim() != 2 ||
          s_up.shape(0) != W || s_up.shape(1) != rank / 32 ||
          b_up.dtype() != float16 || b_up.ndim() != 2 ||
          b_up.shape(0) != W || b_up.shape(1) != rank / 32) {
        return nullptr;
      }
      inputs = {down_act, normed, w_up, s_up, b_up};
    }
    Shape out_shape = down_act.shape();
    out_shape.back() = H;
    auto result = array(
        std::move(out_shape), bfloat16,
        std::make_shared<Qwen4HcUpMixCuda>(
            default_stream(Device::gpu), H, rank, quant_mode),
        std::move(inputs));
    return reinterpret_cast<mlx_array*>(new array(std::move(result)));
  } catch (const std::exception& e) {
    std::fprintf(stderr, "mlx_qwen4_hc_up_mix_cuda: %s\n", e.what());
    return nullptr;
  }
}

extern "C" bool mlx_qwen4_router_topk_cuda(
    mlx_array* logits_h, int32_t top_k,
    mlx_array** out_ids, mlx_array** out_scores) {
  if (out_ids) *out_ids = nullptr;
  if (out_scores) *out_scores = nullptr;
  try {
    using namespace mlx::core;
    using namespace mlx::core::qwen4_ops;
    if (!logits_h || !out_ids || !out_scores ||
        default_device() != Device::gpu ||
        cu::device(Device::gpu).compute_capability_major() < 8) {
      return false;
    }
    const auto& logits = *reinterpret_cast<array*>(logits_h);
    if ((logits.dtype() != bfloat16 && logits.dtype() != float32) ||
        logits.ndim() < 2) {
      return false;
    }
    const int E = logits.shape(-1);
    if (E < 1 || E > 512 || top_k < 1 || top_k > 16 || top_k > E) {
      return false;
    }
    const int64_t m64 = static_cast<int64_t>(logits.size()) / E;
    if (m64 < 1 || m64 > 65535) {
      return false;
    }
    Shape out_shape = logits.shape();
    out_shape.back() = top_k;
    auto stream = default_stream(Device::gpu);
    auto results = array::make_arrays(
        {out_shape, out_shape}, {uint32, float32},
        std::make_shared<Qwen4RouterTopkCuda>(stream, E, top_k),
        {logits});
    *out_ids = reinterpret_cast<mlx_array*>(new array(std::move(results[0])));
    *out_scores = reinterpret_cast<mlx_array*>(new array(std::move(results[1])));
    return true;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "mlx_qwen4_router_topk_cuda: %s\n", e.what());
    return false;
  }
}

extern "C" mlx_array* mlx_qwen4_prefill_hc_mix_cuda(
    mlx_array* up_h, mlx_array* normed_h) {
  try {
    using namespace mlx::core;
    using namespace mlx::core::qwen4_ops;
    using namespace mlx_node::qwen4_cuda;
    if (!up_h || !normed_h || default_device() != Device::gpu ||
        cu::device(Device::gpu).compute_capability_major() < 8) {
      return nullptr;
    }
    const auto& up = *reinterpret_cast<array*>(up_h);
    const auto& normed = *reinterpret_cast<array*>(normed_h);
    int H = 0, rank = 0;
    if (up.dtype() != bfloat16 || normed.dtype() != bfloat16 ||
        up.ndim() < 2 || up.shape() != normed.shape() ||
        !match_mhc_geom_from_w(static_cast<int>(up.shape(-1)), H, rank)) {
      return nullptr;
    }
    const int W = 4 * H;
    const int64_t m64 = static_cast<int64_t>(up.size()) / W;
    if (m64 < 1 || m64 > 65535) {
      return nullptr;
    }
    Shape out_shape = up.shape();
    out_shape.back() = H;
    auto stream = default_stream(Device::gpu);
    auto result = array(
        std::move(out_shape), bfloat16,
        std::make_shared<Qwen4PrefillHcMixCuda>(stream, H),
        {up, normed});
    return reinterpret_cast<mlx_array*>(new array(std::move(result)));
  } catch (const std::exception& e) {
    std::fprintf(stderr, "mlx_qwen4_prefill_hc_mix_cuda: %s\n", e.what());
    return nullptr;
  }
}

extern "C" mlx_array* mlx_qwen4_stream_mean_cuda(mlx_array* x_h) {
  try {
    using namespace mlx::core;
    using namespace mlx::core::qwen4_ops;
    using namespace mlx_node::qwen4_cuda;
    if (!x_h || default_device() != Device::gpu ||
        cu::device(Device::gpu).compute_capability_major() < 8) {
      return nullptr;
    }
    const auto& x = *reinterpret_cast<array*>(x_h);
    int H = 0, rank = 0;
    if (x.dtype() != bfloat16 || x.ndim() < 2 ||
        !match_mhc_geom_from_w(static_cast<int>(x.shape(-1)), H, rank)) {
      return nullptr;
    }
    const int W = 4 * H;
    const int64_t m64 = static_cast<int64_t>(x.size()) / W;
    if (m64 < 1 || m64 > 65535) {
      return nullptr;
    }
    Shape out_shape = x.shape();
    out_shape.back() = H;
    auto stream = default_stream(Device::gpu);
    auto result = array(
        std::move(out_shape), bfloat16,
        std::make_shared<Qwen4StreamMeanCuda>(stream, H),
        {x});
    return reinterpret_cast<mlx_array*>(new array(std::move(result)));
  } catch (const std::exception& e) {
    std::fprintf(stderr, "mlx_qwen4_stream_mean_cuda: %s\n", e.what());
    return nullptr;
  }
}

extern "C" mlx_array* mlx_qwen4_dequant_q8_bf16_cuda(
    mlx_array* w_h, mlx_array* scales_h, mlx_array* biases_h) {
  try {
    using namespace mlx::core;
    using namespace mlx::core::qwen4_ops;
    if (!w_h || !scales_h || default_device() != Device::gpu ||
        cu::device(Device::gpu).compute_capability_major() < 8) {
      return nullptr;
    }
    const bool symmetric = (biases_h == nullptr);
    const auto& w = *reinterpret_cast<array*>(w_h);
    const auto& sc = *reinterpret_cast<array*>(scales_h);
    if (w.dtype() != uint32 || w.ndim() != 2 || sc.ndim() != 2 ||
        (sc.dtype() != float16 && sc.dtype() != bfloat16 &&
         sc.dtype() != float32)) {
      return nullptr;
    }
    const int N = w.shape(0);
    const int K = w.shape(1) * 4;
    const uint32_t grid_k = static_cast<uint32_t>(((K >> 3) + 255) / 256);
    if (N <= 0 || K < 32 || (K & 31) != 0 || grid_k == 0 || grid_k > 65535 ||
        sc.shape(0) != N || sc.shape(1) != (K >> 5)) {
      return nullptr;
    }
    std::vector<array> inputs;
    inputs.reserve(symmetric ? 2 : 3);
    inputs.push_back(w);
    inputs.push_back(sc);
    if (!symmetric) {
      const auto& bi = *reinterpret_cast<array*>(biases_h);
      if (bi.ndim() != 2 || bi.dtype() != sc.dtype() ||
          bi.shape(0) != N || bi.shape(1) != (K >> 5)) {
        return nullptr;
      }
      inputs.push_back(bi);
    }
    auto stream = default_stream(Device::gpu);
    auto result = array(
        Shape{N, K}, bfloat16,
        std::make_shared<Qwen4DequantQ8Bf16Cuda>(stream, symmetric),
        std::move(inputs));
    return reinterpret_cast<mlx_array*>(new array(std::move(result)));
  } catch (const std::exception& e) {
    std::fprintf(stderr, "mlx_qwen4_dequant_q8_bf16_cuda: %s\n", e.what());
    return nullptr;
  }
}

extern "C" bool mlx_qwen4_fused_hc_prefill_cuda(
    mlx_array* x_h,
    mlx_array* branch_h,
    mlx_array* prev_gate_h,
    mlx_array* norm_w_h,
    mlx_array* w_down_h,
    mlx_array* w_up_h,
    mlx_array* w_inj_h,
    int32_t inj_mode,
    float eps,
    float weight_offset,
    mlx_array** out_x,
    mlx_array** out_mixed,
    mlx_array** out_next_gate) {
  if (out_x) *out_x = nullptr;
  if (out_mixed) *out_mixed = nullptr;
  if (out_next_gate) *out_next_gate = nullptr;
  try {
    using namespace mlx::core;
    using namespace mlx::core::qwen4_ops;
    using namespace mlx_node::qwen4_cuda;
    if (!x_h || !norm_w_h || !w_down_h || !w_up_h || !out_x || !out_mixed ||
        default_device() != Device::gpu ||
        cu::device(Device::gpu).compute_capability_major() < 8) {
      return false;
    }
    const bool has_inject = (branch_h != nullptr) || (prev_gate_h != nullptr);
    if (has_inject && (!branch_h || !prev_gate_h)) {
      return false;
    }
    if (inj_mode != 0 && inj_mode != 2 && inj_mode != 3 && inj_mode != 4) {
      return false;
    }
    if (inj_mode == 0 && w_inj_h != nullptr) {
      return false;
    }
    if (inj_mode != 0 && (!w_inj_h || !out_next_gate)) {
      return false;
    }

    const auto& x = *reinterpret_cast<array*>(x_h);
    const auto& norm_w = *reinterpret_cast<array*>(norm_w_h);
    const auto& w_down = *reinterpret_cast<array*>(w_down_h);
    const auto& w_up = *reinterpret_cast<array*>(w_up_h);

    int H = 0, rank = 0;
    if (x.dtype() != bfloat16 || x.ndim() < 2 ||
        !match_mhc_geom_from_w(static_cast<int>(x.shape(-1)), H, rank)) {
      return false;
    }
    const int W = 4 * H;
    const int64_t m64 = static_cast<int64_t>(x.size()) / W;
    if (m64 < 1 || m64 > 65535) {
      return false;
    }
    if ((norm_w.dtype() != float32 && norm_w.dtype() != bfloat16) ||
        norm_w.size() != static_cast<size_t>(W)) {
      return false;
    }
    if (w_down.dtype() != bfloat16 || w_down.ndim() != 2 ||
        w_down.shape(0) != rank || w_down.shape(1) != W) {
      return false;
    }
    if (w_up.dtype() != bfloat16 || w_up.ndim() != 2 ||
        w_up.shape(0) != W || w_up.shape(1) != rank) {
      return false;
    }

    std::vector<array> inputs;
    inputs.reserve(7);
    inputs.push_back(x);
    if (has_inject) {
      const auto& branch = *reinterpret_cast<array*>(branch_h);
      const auto& prev_gate = *reinterpret_cast<array*>(prev_gate_h);
      if (branch.dtype() != bfloat16 ||
          branch.size() != static_cast<size_t>(m64) * H ||
          prev_gate.dtype() != bfloat16 ||
          prev_gate.size() != static_cast<size_t>(m64) * kHc) {
        return false;
      }
      inputs.push_back(branch);
      inputs.push_back(prev_gate);
    }
    inputs.push_back(norm_w);
    inputs.push_back(w_down);
    inputs.push_back(w_up);

    if (inj_mode != 0) {
      const auto& w_inj = *reinterpret_cast<array*>(w_inj_h);
      const Dtype want_dt =
          (inj_mode == 2) ? bfloat16 : ((inj_mode == 3) ? float16 : float32);
      if (w_inj.dtype() != want_dt || w_inj.ndim() != 2 ||
          w_inj.shape(0) != kHc || w_inj.shape(1) != W) {
        return false;
      }
      inputs.push_back(w_inj);
    }

    std::vector<Shape> shapes;
    std::vector<Dtype> dtypes;
    if (has_inject) {
      shapes.push_back(x.shape());
      dtypes.push_back(bfloat16);
    }
    Shape mixed_shape = x.shape();
    mixed_shape.back() = H;
    shapes.push_back(std::move(mixed_shape));
    dtypes.push_back(bfloat16);
    if (inj_mode != 0) {
      Shape gate_shape = x.shape();
      gate_shape.back() = kHc;
      shapes.push_back(std::move(gate_shape));
      dtypes.push_back(bfloat16);
    }

    auto stream = default_stream(Device::gpu);
    auto results = array::make_arrays(
        std::move(shapes),
        std::move(dtypes),
        std::make_shared<Qwen4FusedHcPrefillCuda>(
            stream, H, rank, has_inject, inj_mode, eps, weight_offset),
        std::move(inputs));

    size_t r_idx = 0;
    if (has_inject) {
      *out_x = reinterpret_cast<mlx_array*>(new array(std::move(results[r_idx++])));
    } else {
      *out_x = reinterpret_cast<mlx_array*>(new array(x));
    }
    *out_mixed =
        reinterpret_cast<mlx_array*>(new array(std::move(results[r_idx++])));
    if (inj_mode != 0) {
      *out_next_gate =
          reinterpret_cast<mlx_array*>(new array(std::move(results[r_idx++])));
    }
    return true;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "mlx_qwen4_fused_hc_prefill_cuda: %s\n", e.what());
    return false;
  }
}

extern "C" mlx_array* mlx_array_from_host_bytes_cuda_pooled(
    const void* data,
    size_t nbytes,
    const int64_t* shape,
    size_t ndim,
    int32_t dtype_code,
    bool sync_after_copy);

extern "C" mlx_array* mlx_array_from_u16_cuda_async(
    const uint16_t* data,
    const int64_t* shape,
    size_t ndim,
    bool is_f16) {
  try {
    using namespace mlx::core;
    if (default_device() != Device::gpu) {
      return nullptr;
    }
    if (ndim > 0 && !shape) {
      return nullptr;
    }
    size_t elems = 1;
    for (size_t i = 0; i < ndim; ++i) {
      if (shape[i] < 0 || shape[i] > INT32_MAX) {
        return nullptr;
      }
      const size_t dim = static_cast<size_t>(shape[i]);
      if (dim != 0 && elems > (SIZE_MAX / sizeof(uint16_t)) / dim) {
        return nullptr;
      }
      elems *= dim;
    }
    const size_t nbytes = elems * sizeof(uint16_t);
    if (nbytes == 0 || !data) {
      return nullptr;
    }
    // Route ALL CUDA u16 uploads (both prefill and decode/tree-verify) through
    // the persistent 4-slot pinned staging ring on `cuda_alloc_stream()` with
    // `sync_after_copy = false` (GPU-stream-ordered via `cudaStreamWaitEvent`):
    // - Eliminates per-chunk 16-64 MiB `allocator::malloc` (`cudaMallocHost`)
    //   buffers that previously polluted `host_buffer_cache_` until hitting
    //   the 4 GiB cache limit and triggering ~670ms WDDM `cudaFreeHost` stalls.
    // - Avoids CPU `cudaEventSynchronize` stalls when `malloc_async` pops a
    //   recycled device buffer with an in-flight compute-stream `alloc_event`.
    // - Returns a pure GPU device-resident leaf array (`device >= 0`) safe for
    //   both CUDA Graph capture (decode) and direct execution (prefill).
    return mlx_array_from_host_bytes_cuda_pooled(
        data,
        nbytes,
        shape,
        ndim,
        is_f16 ? FLOAT16 : BFLOAT16,
        /*sync_after_copy=*/false);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "mlx_array_from_u16_cuda_async: %s\n", e.what());
    return nullptr;
  } catch (...) {
    std::fprintf(stderr, "mlx_array_from_u16_cuda_async: unknown exception\n");
    return nullptr;
  }
}

#else

extern "C" bool mlx_qwen4_inject_norm_cuda(
    mlx_array* x_h, mlx_array* branch_h, mlx_array* gate_h,
    mlx_array* norm_w_h, float eps, float weight_offset,
    mlx_array** out_x, mlx_array** out_normed) {
  (void)x_h; (void)branch_h; (void)gate_h; (void)norm_w_h;
  (void)eps; (void)weight_offset;
  if (out_x) *out_x = nullptr;
  if (out_normed) *out_normed = nullptr;
  return false;
}

extern "C" bool mlx_qwen4_hc_down_act_cuda(
    mlx_array* normed_h, mlx_array* w_down_h, mlx_array* s_down_h,
    mlx_array* b_down_h, mlx_array* w_inj_h, mlx_array* s_inj_h,
    mlx_array* b_inj_h, int32_t inj_mode,
    mlx_array** out_down, mlx_array** out_inj) {
  (void)normed_h; (void)w_down_h; (void)s_down_h; (void)b_down_h;
  (void)w_inj_h; (void)s_inj_h; (void)b_inj_h; (void)inj_mode;
  if (out_down) *out_down = nullptr;
  if (out_inj) *out_inj = nullptr;
  return false;
}

extern "C" mlx_array* mlx_qwen4_hc_up_mix_cuda(
    mlx_array* down_act_h, mlx_array* normed_h,
    mlx_array* w_up_h, mlx_array* s_up_h, mlx_array* b_up_h) {
  (void)down_act_h; (void)normed_h; (void)w_up_h; (void)s_up_h; (void)b_up_h;
  return nullptr;
}

extern "C" bool mlx_qwen4_router_topk_cuda(
    mlx_array* logits_h, int32_t top_k,
    mlx_array** out_ids, mlx_array** out_scores) {
  (void)logits_h; (void)top_k;
  if (out_ids) *out_ids = nullptr;
  if (out_scores) *out_scores = nullptr;
  return false;
}

extern "C" mlx_array* mlx_qwen4_prefill_hc_mix_cuda(
    mlx_array* up_h, mlx_array* normed_h) {
  (void)up_h; (void)normed_h;
  return nullptr;
}

extern "C" mlx_array* mlx_qwen4_stream_mean_cuda(mlx_array* x_h) {
  (void)x_h;
  return nullptr;
}

extern "C" mlx_array* mlx_qwen4_dequant_q8_bf16_cuda(
    mlx_array* w_h, mlx_array* scales_h, mlx_array* biases_h) {
  (void)w_h; (void)scales_h; (void)biases_h;
  return nullptr;
}

extern "C" bool mlx_qwen4_fused_hc_prefill_cuda(
    mlx_array* x_h,
    mlx_array* branch_h,
    mlx_array* prev_gate_h,
    mlx_array* norm_w_h,
    mlx_array* w_down_h,
    mlx_array* w_up_h,
    mlx_array* w_inj_h,
    int32_t inj_mode,
    float eps,
    float weight_offset,
    mlx_array** out_x,
    mlx_array** out_mixed,
    mlx_array** out_next_gate) {
  (void)x_h; (void)branch_h; (void)prev_gate_h; (void)norm_w_h;
  (void)w_down_h; (void)w_up_h; (void)w_inj_h; (void)inj_mode;
  (void)eps; (void)weight_offset;
  if (out_x) *out_x = nullptr;
  if (out_mixed) *out_mixed = nullptr;
  if (out_next_gate) *out_next_gate = nullptr;
  return false;
}

extern "C" mlx_array* mlx_array_from_u16_cuda_async(
    const uint16_t* data,
    const int64_t* shape,
    size_t ndim,
    bool is_f16) {
  (void)data;
  (void)shape;
  (void)ndim;
  (void)is_f16;
  return nullptr;
}

#endif
