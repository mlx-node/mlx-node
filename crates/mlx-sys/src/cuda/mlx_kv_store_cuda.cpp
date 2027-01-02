#include "mlx_common.h"

#include <cmath>
#include <cstdio>
#include <limits>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

#ifdef MLX_NODE_CUDA_ENABLED
#include "mlx_cuda_ops.h"
#include "mlx/primitives.h"
#include "mlx/transforms_impl.h"
#endif

namespace {

#ifdef MLX_NODE_CUDA_ENABLED
constexpr int kMaxTensors = 256;

using namespace mlx::core;

static const char kQkNormRopeKvCudaSrc[] =
#include "cuda/qk_norm_rope_kv.cu.inc"
    ;

static const char kKvStoreRowsCudaSrc[] =
#include "cuda/kv_store_rows.cu.inc"
    ;

static constexpr const char* kQ4KEmbedEntries[] = {
    "mlx_node_q4k_embed_cuda_kernel<nv_bfloat16>",
    "mlx_node_q4k_embed_cuda_kernel<__half>",
    "mlx_node_q4k_embed_cuda_kernel<float>",
};

static constexpr const char* kKvStoreRowsEntries[] = {
    "mlx_node_kv_store_rows_cuda",
    "mlx_node_kv_store_rows_vec16_cuda",
};

static constexpr const char* kHotQkNormRopeKvEntries[] = {
    "mlx_qk_norm_rope_kv_store_ext_cuda_kernel<nv_bfloat16,128,false,false,true>",
    "mlx_qk_norm_rope_kv_store_ext_cuda_kernel<nv_bfloat16,128,false,true,true>",
    "mlx_qk_norm_rope_kv_store_ext_cuda_kernel<nv_bfloat16,128,false,false,false>",
    "mlx_qk_norm_rope_kv_store_ext_cuda_kernel<nv_bfloat16,128,false,true,false>",
    "mlx_qk_norm_rope_kv_store_ext_cuda_kernel<nv_bfloat16,256,false,false,true>",
    "mlx_qk_norm_rope_kv_store_ext_cuda_kernel<nv_bfloat16,256,true,false,true>",
    "mlx_qk_norm_rope_kv_store_tree_cuda_kernel<false>",
    "mlx_qk_norm_rope_kv_store_tree_cuda_kernel<true>",
    "mlx_qk_norm_rope_kv_store_positions_cuda_kernel<false,false>",
    "mlx_qk_norm_rope_kv_store_positions_cuda_kernel<true,false>",
    "mlx_kv_compact_rows_vec16_cuda_kernel",
    "mlx_kv_compact_rows_generic_cuda_kernel",
    "mlx_qk_norm_rope_cuda_kernel<nv_bfloat16,128,false,false,true>",
    "mlx_qk_norm_rope_cuda_kernel<nv_bfloat16,128,false,true,true>",
    "mlx_qk_norm_rope_cuda_kernel<nv_bfloat16,128,false,false,false>",
    "mlx_qk_norm_rope_cuda_kernel<nv_bfloat16,128,false,true,false>",
    "mlx_qk_norm_rope_cuda_kernel<nv_bfloat16,256,false,false,true>",
    "mlx_qk_norm_rope_cuda_kernel<nv_bfloat16,256,true,false,true>",
};

CUfunction qk_norm_rope_kv_kernel(cu::Device& device, std::string_view entry) {
  return cu::jit_bundled_kernel(
      device,
      "mlx_node_qk_norm_rope_kv_hot",
      std::string_view(kQkNormRopeKvCudaSrc, sizeof(kQkNormRopeKvCudaSrc) - 1),
      kHotQkNormRopeKvEntries,
      entry);
}

CUfunction kv_store_rows_kernel(cu::Device& device, std::string_view entry) {
  return cu::jit_bundled_kernel(
      device,
      "mlx_node_kv_store_rows",
      std::string_view(kKvStoreRowsCudaSrc, sizeof(kKvStoreRowsCudaSrc) - 1),
      kKvStoreRowsEntries,
      entry);
}

static const char kQ4KEmbedCudaSrc[] = R"cuda(
#include <cuda_bf16.h>
#include <cuda_fp16.h>

template <typename OutT>
__device__ __forceinline__ OutT q4k_embed_from_f32(float v) {
  if constexpr (sizeof(OutT) == 4) {
    return v;
  } else {
    return static_cast<OutT>(v);
  }
}

template <>
__device__ __forceinline__ nv_bfloat16 q4k_embed_from_f32<nv_bfloat16>(float v) {
  return __float2bfloat16(v);
}

template <>
__device__ __forceinline__ __half q4k_embed_from_f32<__half>(float v) {
  return __float2half(v);
}

// 1-dispatch Q4_K embedding lookup (row-major & Tiled64, standard Q4_K & uniform Q4_KU):
// Each thread decodes one full 32-element sub-block (16 packed bytes = 1 uint4) for one
// token row and writes 32 output elements via coalesced 128-bit vector stores.
// Grid: 1D linear over num_tokens * blocks_per_tok; Block: 128 threads.
// flags bit 0 (1): is_tiled64
// flags bit 1 (2): is_uniform
// flags bit 2 (4): is_signed (int32 ids with negative wrap; else uint32)
template <typename OutT>
__global__ __launch_bounds__(128) void mlx_node_q4k_embed_cuda_kernel(
    const unsigned int* __restrict__ ids,
    const unsigned char* __restrict__ w,
    const unsigned char* __restrict__ scales,
    const unsigned char* __restrict__ biases,
    OutT* __restrict__ out,
    unsigned long long num_tokens,
    unsigned int vocab,
    unsigned int k,
    unsigned int flags,
    unsigned int blocks_per_tok) {
  const unsigned long long bid = static_cast<unsigned long long>(blockIdx.x);
  const unsigned long long tok = bid / static_cast<unsigned long long>(blocks_per_tok);
  const unsigned int blk_in_tok =
      static_cast<unsigned int>(bid - tok * static_cast<unsigned long long>(blocks_per_tok));
  const unsigned int g = blk_in_tok * 128u + threadIdx.x;
  const unsigned int units = k >> 5u;  // K / 32
  if (tok >= num_tokens || g >= units) {
    return;
  }

  const bool is_tiled64 = (flags & 1u) != 0u;
  const bool is_uniform = (flags & 2u) != 0u;
  const bool is_signed = (flags & 4u) != 0u;

  long long row;
  if (is_signed) {
    const int raw = static_cast<int>(ids[tok]);
    row = static_cast<long long>(raw) +
        (raw < 0 ? static_cast<long long>(vocab) : 0ll);
  } else {
    row = static_cast<long long>(ids[tok]);
  }

  const size_t out_base = static_cast<size_t>(tok) * static_cast<size_t>(k) +
      static_cast<size_t>(g) * 32u;

  if (row < 0ll || row >= static_cast<long long>(vocab)) {
    if constexpr (sizeof(OutT) == 2) {
      const uint4 z = make_uint4(0u, 0u, 0u, 0u);
      uint4* dst = reinterpret_cast<uint4*>(out + out_base);
      dst[0] = z;
      dst[1] = z;
      dst[2] = z;
      dst[3] = z;
    } else {
      const float4 z = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      float4* dst = reinterpret_cast<float4*>(out + out_base);
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        dst[i] = z;
      }
    }
    return;
  }

  const size_t urow = static_cast<size_t>(row);
  const unsigned int sb = g >> 3u;       // K / 256 super-block index
  const unsigned int g_in_sb = g & 7u;   // sub-group within super-block
  const size_t nsb = static_cast<size_t>(k >> 8u);
  const size_t units_sz = static_cast<size_t>(units);

  uint4 w_vec;
  float scale;
  float bias;

  if (is_tiled64) {
    const size_t tile = urow >> 6u;
    const size_t r_in_tile = urow & 63u;
    const size_t w_off =
        ((tile * units_sz + static_cast<size_t>(g)) * 64u + r_in_tile) * 16u;
    w_vec = *reinterpret_cast<const uint4*>(w + w_off);

    const size_t sb_slot =
        (tile * nsb + static_cast<size_t>(sb)) * 64u + r_in_tile;
    if (is_uniform) {
      const float2 bf =
          *reinterpret_cast<const float2*>(biases + sb_slot * 8u);
      scale = bf.x;
      bias = bf.y;
    } else {
      const unsigned char* sc =
          scales + sb_slot * 16u + static_cast<size_t>(g_in_sb) * 2u;
      const __half* d =
          reinterpret_cast<const __half*>(biases) + sb_slot * 2u;
      scale = __half2float(d[0]) * static_cast<float>(sc[0]);
      bias = -(__half2float(d[1]) * static_cast<float>(sc[1]));
    }
  } else {
    const size_t half_k = static_cast<size_t>(k >> 1u);
    const size_t w_off = urow * half_k + static_cast<size_t>(g) * 16u;
    w_vec = *reinterpret_cast<const uint4*>(w + w_off);

    if (is_uniform) {
      const size_t sb_slot = urow * nsb + static_cast<size_t>(sb);
      const float2 bf =
          *reinterpret_cast<const float2*>(biases + sb_slot * 8u);
      scale = bf.x;
      bias = bf.y;
    } else {
      const unsigned char* sc =
          scales + (urow * units_sz + static_cast<size_t>(g)) * 2u;
      const __half* d = reinterpret_cast<const __half*>(biases) +
          (urow * nsb + static_cast<size_t>(sb)) * 2u;
      scale = __half2float(d[0]) * static_cast<float>(sc[0]);
      bias = -(__half2float(d[1]) * static_cast<float>(sc[1]));
    }
  }

  const float s0 = scale;
  const float s1 = scale * (1.0f / 16.0f);
  const unsigned int words[4] = {w_vec.x, w_vec.y, w_vec.z, w_vec.w};

  if constexpr (sizeof(OutT) == 2) {
    uint4* dst = reinterpret_cast<uint4*>(out + out_base);
#pragma unroll
    for (int wi = 0; wi < 4; ++wi) {
      const unsigned int wd = words[wi];
      alignas(16) OutT vals[8];
#pragma unroll
      for (int bi = 0; bi < 4; ++bi) {
        const unsigned int b = (wd >> (bi * 8)) & 0xffu;
        vals[bi * 2] = q4k_embed_from_f32<OutT>(
            s0 * static_cast<float>(b & 0x0fu) + bias);
        vals[bi * 2 + 1] = q4k_embed_from_f32<OutT>(
            s1 * static_cast<float>(b & 0xf0u) + bias);
      }
      dst[wi] = *reinterpret_cast<const uint4*>(vals);
    }
  } else {
    float4* dst = reinterpret_cast<float4*>(out + out_base);
#pragma unroll
    for (int wi = 0; wi < 4; ++wi) {
      const unsigned int wd = words[wi];
      float vals[8];
#pragma unroll
      for (int bi = 0; bi < 4; ++bi) {
        const unsigned int b = (wd >> (bi * 8)) & 0xffu;
        vals[bi * 2] = s0 * static_cast<float>(b & 0x0fu) + bias;
        vals[bi * 2 + 1] = s1 * static_cast<float>(b & 0xf0u) + bias;
      }
      dst[wi * 2] = make_float4(vals[0], vals[1], vals[2], vals[3]);
      dst[wi * 2 + 1] = make_float4(vals[4], vals[5], vals[6], vals[7]);
    }
  }
}
)cuda";

class Q4KEmbeddingLookupCuda final : public UnaryPrimitive {
 public:
  Q4KEmbeddingLookupCuda(
      Stream stream,
      bool is_tiled64,
      bool is_uniform,
      int k,
      Dtype out_dtype)
      : UnaryPrimitive(stream),
        is_tiled64_(is_tiled64),
        is_uniform_(is_uniform),
        k_(k),
        out_dtype_(out_dtype) {}

  void eval_cpu(const std::vector<array>&, array&) override {
    throw std::runtime_error("Q4KEmbeddingLookupCuda requires CUDA");
  }

  void eval_gpu(const std::vector<array>& inputs, array& out) override {
    if (inputs.size() != 4) {
      throw std::invalid_argument("Q4KEmbeddingLookupCuda: expected 4 inputs");
    }
    const auto& ids_in = inputs[0];
    const auto& w_in = inputs[1];
    const auto& scales_in = inputs[2];
    const auto& biases_in = inputs[3];

    if (ids_in.dtype() != int32 && ids_in.dtype() != uint32) {
      throw std::invalid_argument(
          "Q4KEmbeddingLookupCuda: ids must be int32 or uint32");
    }
    if (k_ <= 0 || (k_ % 256) != 0) {
      throw std::invalid_argument(
          "Q4KEmbeddingLookupCuda: K must be a positive multiple of 256");
    }
    if (w_in.ndim() != 2 || w_in.dtype() != uint32 || w_in.shape(0) <= 0 ||
        w_in.shape(1) != k_ / 8) {
      throw std::invalid_argument(
          "Q4KEmbeddingLookupCuda: w must be uint32 [vocab, K/8]");
    }
    const int vocab = w_in.shape(0);
    if (is_tiled64_ && (vocab % 64) != 0) {
      throw std::invalid_argument(
          "Q4KEmbeddingLookupCuda: Tiled64 requires vocab % 64 == 0");
    }
    if (is_uniform_) {
      if (biases_in.ndim() != 2 || biases_in.dtype() != float32 ||
          biases_in.shape(0) != vocab || biases_in.shape(1) != k_ / 128) {
        throw std::invalid_argument(
            "Q4KEmbeddingLookupCuda: uniform mode requires float32 [vocab, K/128] biases");
      }
    } else {
      if (scales_in.ndim() != 2 || scales_in.dtype() != uint8 ||
          scales_in.shape(0) != vocab || scales_in.shape(1) != k_ / 16) {
        throw std::invalid_argument(
            "Q4KEmbeddingLookupCuda: standard mode requires uint8 [vocab, K/16] scales");
      }
      if (biases_in.ndim() != 2 || biases_in.dtype() != float16 ||
          biases_in.shape(0) != vocab || biases_in.shape(1) != k_ / 128) {
        throw std::invalid_argument(
            "Q4KEmbeddingLookupCuda: standard mode requires float16 [vocab, K/128] biases");
      }
    }
    if (out.dtype() != bfloat16 && out.dtype() != float16 &&
        out.dtype() != float32) {
      throw std::invalid_argument(
          "Q4KEmbeddingLookupCuda: out_dtype must be bfloat16, float16, or float32");
    }

    auto& encoder = cu::get_command_encoder(stream());
    out.set_data(cu::malloc_async(out.nbytes(), encoder));
    const size_t num_tokens = ids_in.size();
    if (num_tokens == 0) {
      return;
    }

    const array ids =
        cu::ensure_row_contiguous_aligned<4>(ids_in, stream(), encoder);
    const array w =
        cu::ensure_row_contiguous_aligned<16>(w_in, stream(), encoder);
    const array biases =
        cu::ensure_row_contiguous_aligned<8>(biases_in, stream(), encoder);
    const array scales = is_uniform_
        ? biases
        : cu::ensure_row_contiguous_aligned<16>(scales_in, stream(), encoder);

    const uint32_t units = static_cast<uint32_t>(k_ / 32);
    const uint32_t blocks_per_tok = (units + 127u) / 128u;
    const uint64_t total_blocks =
        static_cast<uint64_t>(num_tokens) * static_cast<uint64_t>(blocks_per_tok);
    if (total_blocks > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
      throw std::invalid_argument("Q4KEmbeddingLookupCuda: grid exceeds uint32");
    }

    const char* entry =
        out.dtype() == bfloat16 ? "mlx_node_q4k_embed_cuda_kernel<nv_bfloat16>"
        : out.dtype() == float16 ? "mlx_node_q4k_embed_cuda_kernel<__half>"
                                 : "mlx_node_q4k_embed_cuda_kernel<float>";
    auto kernel = cu::jit_bundled_kernel(
        encoder.device(),
        "mlx_node_q4k_embed",
        std::string_view(kQ4KEmbedCudaSrc, sizeof(kQ4KEmbedCudaSrc) - 1),
        kQ4KEmbedEntries,
        entry);

    encoder.set_input_array(ids);
    encoder.set_input_array(w);
    if (!is_uniform_) {
      encoder.set_input_array(scales);
    }
    encoder.set_input_array(biases);
    encoder.set_output_array(out);

    const uint32_t flags = (is_tiled64_ ? 1u : 0u) |
        (is_uniform_ ? 2u : 0u) | (ids.dtype() == int32 ? 4u : 0u);
    cu::KernelArgs args;
    args.append(ids);
    args.append(w);
    args.append(scales);
    args.append(biases);
    args.append(out);
    args.append<uint64_t>(static_cast<uint64_t>(num_tokens));
    args.append<uint32_t>(static_cast<uint32_t>(vocab));
    args.append<uint32_t>(static_cast<uint32_t>(k_));
    args.append<uint32_t>(flags);
    args.append<uint32_t>(blocks_per_tok);

    encoder.add_kernel_node_raw(
        kernel,
        dim3(static_cast<uint32_t>(total_blocks), 1, 1),
        dim3(128, 1, 1),
        {},
        0,
        args.args());
  }

  DEFINE_NAME(Q4KEmbeddingLookupCuda)
  bool is_equivalent(const Primitive& other) const override {
    const auto* rhs = dynamic_cast<const Q4KEmbeddingLookupCuda*>(&other);
    return rhs && rhs->is_tiled64_ == is_tiled64_ &&
        rhs->is_uniform_ == is_uniform_ && rhs->k_ == k_ &&
        rhs->out_dtype_ == out_dtype_;
  }
  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    Shape out_shape = inputs[0].shape();
    out_shape.push_back(k_);
    return {std::move(out_shape)};
  }

 private:
  bool is_tiled64_;
  bool is_uniform_;
  int k_;
  Dtype out_dtype_;
};

class QkNormRopeKvStoreCuda final : public Primitive {
 public:
  QkNormRopeKvStoreCuda(
      Stream stream,
      float eps,
      int32_t rope_dims,
      float rope_base,
      float rope_scale,
      int32_t offset,
      int32_t rope_offset,
      bool precise_f32 = false,
      bool traditional = false,
      bool apply_norm = true,
      bool q_out_bthd = false)
      : Primitive(stream),
        eps_(eps),
        rope_dims_(rope_dims),
        rope_base_(rope_base),
        rope_scale_(rope_scale),
        offset_(offset),
        rope_offset_(rope_offset),
        precise_f32_(precise_f32 && apply_norm),
        traditional_(traditional),
        apply_norm_(apply_norm),
        q_out_bthd_(q_out_bthd) {}

  QkNormRopeKvStoreCuda(
      Stream stream,
      float eps,
      int32_t rope_dims,
      float rope_base,
      float rope_scale,
      int32_t offset)
      : QkNormRopeKvStoreCuda(
            stream, eps, rope_dims, rope_base, rope_scale, offset, offset,
            /*precise_f32=*/false, /*traditional=*/false, /*apply_norm=*/true,
            /*q_out_bthd=*/false) {}

  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error("QkNormRopeKvStoreCuda requires CUDA");
  }

  void eval_gpu(const std::vector<array>& inputs,
                std::vector<array>& outputs) override {
    const size_t expected_inputs = apply_norm_ ? 7u : 5u;
    if (inputs.size() != expected_inputs) {
      throw std::invalid_argument("QkNormRopeKvStoreCuda: unexpected input count");
    }

    auto& encoder = cu::get_command_encoder(stream());
    auto ensure_last_contiguous = [&](const array& x) {
      if (x.strides(3) == 1) {
        return x;
      }
      auto copy = contiguous_copy_gpu(x, stream());
      encoder.add_temporary(copy);
      return copy;
    };

    const array q_in = ensure_last_contiguous(inputs[0]);
    const array k_in = ensure_last_contiguous(inputs[1]);
    const array v_in = ensure_last_contiguous(inputs[2]);
    std::optional<array> q_w;
    std::optional<array> k_w;
    if (apply_norm_) {
      q_w.emplace(cu::ensure_row_contiguous_aligned<8>(inputs[3], stream(), encoder));
      k_w.emplace(cu::ensure_row_contiguous_aligned<8>(inputs[4], stream(), encoder));
    }
    const array& k_cache = inputs[apply_norm_ ? 5u : 3u];
    const array& v_cache = inputs[apply_norm_ ? 6u : 4u];

    const int B = q_in.shape(0);
    const int T = q_in.shape(1);
    const int Hq = q_in.shape(2);
    const int D = q_in.shape(3);
    const int Hkv = k_in.shape(2);
    const int cap = k_cache.shape(2);
    const auto dt = q_in.dtype();
    const auto expected_w_dt = precise_f32_ ? float32 : dt;
    auto cache_strides_ok = [&](const array& c) {
      return c.strides(3) == 1 &&
          (cap <= 1 || c.strides(2) >= D) &&
          (Hkv <= 1 ||
           (c.strides(1) >= static_cast<int64_t>(cap) * D &&
            (cap <= 1 || c.strides(1) / cap >= c.strides(2)))) &&
          (B <= 1 ||
           (c.strides(0) >= static_cast<int64_t>(Hkv) * cap * D &&
            (Hkv <= 1 || c.strides(0) / Hkv >= c.strides(1)) &&
            (Hkv > 1 || cap <= 1 || c.strides(0) / cap >= c.strides(2))));
    };
    const bool valid_weights = !apply_norm_ ||
        (q_w->ndim() == 1 && q_w->shape(0) == D &&
         k_w->ndim() == 1 && k_w->shape(0) == D &&
         q_w->dtype() == expected_w_dt && k_w->dtype() == expected_w_dt);
    if (B < 1 || B > 65535 || T < 1 || Hq < 1 || Hkv < 1 ||
        static_cast<int64_t>(Hq) + Hkv > 65535 ||
        D < 2 || D > 4096 || (D & 1) != 0 ||
        (dt != bfloat16 && dt != float32) ||
        k_in.dtype() != dt || v_in.dtype() != dt ||
        k_cache.dtype() != dt || v_cache.dtype() != dt ||
        !valid_weights ||
        k_in.shape() != Shape{B, T, Hkv, D} || v_in.shape() != Shape{B, T, Hkv, D} ||
        k_cache.shape() != Shape{B, Hkv, cap, D} ||
        v_cache.shape() != Shape{B, Hkv, cap, D} ||
        !cache_strides_ok(k_cache) || !cache_strides_ok(v_cache) ||
        offset_ < 0 || int64_t(offset_) + T > cap ||
        rope_dims_ < 0 || rope_dims_ > D || (rope_dims_ & 1) != 0 ||
        !(rope_base_ > 0.0f)) {
      throw std::invalid_argument("QkNormRopeKvStoreCuda: invalid shape, dtype, or bounds");
    }
    const void* kc_ptr = k_cache.buffer().ptr();
    const void* vc_ptr = v_cache.buffer().ptr();
    const bool aliases_weights = apply_norm_ &&
        (kc_ptr == q_w->buffer().ptr() || kc_ptr == k_w->buffer().ptr() ||
         vc_ptr == q_w->buffer().ptr() || vc_ptr == k_w->buffer().ptr());
    if (kc_ptr == vc_ptr ||
        kc_ptr == q_in.buffer().ptr() || kc_ptr == k_in.buffer().ptr() ||
        kc_ptr == v_in.buffer().ptr() ||
        vc_ptr == q_in.buffer().ptr() || vc_ptr == k_in.buffer().ptr() ||
        vc_ptr == v_in.buffer().ptr() ||
        aliases_weights) {
      throw std::invalid_argument("QkNormRopeKvStoreCuda: cache buffer aliases input");
    }

    auto& q_out = outputs[0];
    auto& k_cache_out = outputs[1];
    auto& v_cache_out = outputs[2];
    if (q_out_bthd_ && T > 1 && Hq > 1) {
      const int64_t q_out_sh = static_cast<int64_t>(D);
      const int64_t q_out_st = static_cast<int64_t>(Hq) * D;
      const int64_t q_out_sb = static_cast<int64_t>(T) * q_out_st;
      q_out.set_data(
          cu::malloc_async(q_out.nbytes(), encoder),
          q_out.size(),
          Strides{q_out_sb, q_out_sh, q_out_st, 1},
          {/*contiguous=*/true, /*row_contiguous=*/false, /*col_contiguous=*/false});
    } else {
      q_out.set_data(cu::malloc_async(q_out.nbytes(), encoder));
    }
    k_cache_out.copy_shared_buffer(k_cache);
    v_cache_out.copy_shared_buffer(v_cache);

    encoder.set_input_array(q_in);
    encoder.set_input_array(k_in);
    encoder.set_input_array(v_in);
    if (apply_norm_) {
      encoder.set_input_array(*q_w);
      encoder.set_input_array(*k_w);
    }
    // Do NOT call encoder.set_input_array(k_cache/v_cache): k_cache_out and
    // v_cache_out alias them and set_output_array already tracks dependencies
    // without inflating bytes_in_graph_ by the preallocated KV buffers.
    encoder.set_output_array(q_out);
    encoder.set_output_array(k_cache_out);
    encoder.set_output_array(v_cache_out);

    const int dt_idx = (dt == bfloat16) ? 0 : 1;
    const int d_idx = (D == 64) ? 0 : (D == 128 ? 1 : (D == 256 ? 2 : 3));
    const int w_idx = (apply_norm_ && precise_f32_ && dt != float32) ? 1 : 0;
    const int trad_idx = traditional_ ? 1 : 0;
    const int mode_idx = apply_norm_ ? (trad_idx * 2 + w_idx) : (4 + trad_idx);
#define QKNR_KV_ENTRY_MODES(T, D)                                             \
  {                                                                           \
    "mlx_qk_norm_rope_kv_store_ext_cuda_kernel<" T "," D ",false,false,true>", \
    "mlx_qk_norm_rope_kv_store_ext_cuda_kernel<" T "," D ",true,false,true>",  \
    "mlx_qk_norm_rope_kv_store_ext_cuda_kernel<" T "," D ",false,true,true>",  \
    "mlx_qk_norm_rope_kv_store_ext_cuda_kernel<" T "," D ",true,true,true>",   \
    "mlx_qk_norm_rope_kv_store_ext_cuda_kernel<" T "," D ",false,false,false>", \
    "mlx_qk_norm_rope_kv_store_ext_cuda_kernel<" T "," D ",false,true,false>", \
  }
#define QKNR_KV_ENTRY_DT(T)                                                   \
  {                                                                           \
    QKNR_KV_ENTRY_MODES(T, "64"),                                             \
    QKNR_KV_ENTRY_MODES(T, "128"),                                            \
    QKNR_KV_ENTRY_MODES(T, "256"),                                            \
    QKNR_KV_ENTRY_MODES(T, "0"),                                              \
  }
    static constexpr const char* kEntries[2][4][6] = {
        QKNR_KV_ENTRY_DT("nv_bfloat16"),
        QKNR_KV_ENTRY_DT("float"),
    };
#undef QKNR_KV_ENTRY_DT
#undef QKNR_KV_ENTRY_MODES
    auto kernel = qk_norm_rope_kv_kernel(
        encoder.device(), kEntries[dt_idx][d_idx][mode_idx]);

    cu::KernelArgs args;
    args.append(q_in);
    args.append(k_in);
    args.append(v_in);
    if (apply_norm_) {
      args.append(*q_w);
      args.append(*k_w);
    } else {
      args.append<CUdeviceptr>(0);
      args.append<CUdeviceptr>(0);
    }
    args.append(q_out);
    args.append(k_cache_out);
    args.append(v_cache_out);
    args.append<int32_t>(T);
    args.append<int32_t>(Hq);
    args.append<int32_t>(D);
    args.append<int32_t>(rope_dims_);
    args.append<float>(std::log2(rope_base_));
    args.append<float>(rope_scale_);
    args.append<float>(eps_);
    args.append<int32_t>(offset_);
    args.append<int32_t>(rope_offset_);
    args.append<int64_t>(q_in.strides(0));
    args.append<int64_t>(q_in.strides(1));
    args.append<int64_t>(q_in.strides(2));
    args.append<int64_t>(k_in.strides(0));
    args.append<int64_t>(k_in.strides(1));
    args.append<int64_t>(k_in.strides(2));
    args.append<int64_t>(v_in.strides(0));
    args.append<int64_t>(v_in.strides(1));
    args.append<int64_t>(v_in.strides(2));
    args.append<int64_t>(q_out.strides(1));
    args.append<int64_t>(q_out.strides(2));
    args.append<int64_t>(k_cache.strides(0));
    args.append<int64_t>(k_cache.strides(1));
    args.append<int64_t>(k_cache.strides(2));
    args.append<int64_t>(v_cache.strides(0));
    args.append<int64_t>(v_cache.strides(1));
    args.append<int64_t>(v_cache.strides(2));

    const uint32_t block_x = (D == 64) ? 64u : 128u;
    encoder.add_kernel_node_raw(
        kernel, dim3(T, Hq + Hkv, B), dim3(block_x, 1, 1), {}, 0, args.args());
  }

  DEFINE_NAME(QkNormRopeKvStoreCuda)
  bool is_equivalent(const Primitive& other) const override {
    const auto* rhs = dynamic_cast<const QkNormRopeKvStoreCuda*>(&other);
    return rhs && rhs->eps_ == eps_ && rhs->rope_dims_ == rope_dims_ &&
        rhs->rope_base_ == rope_base_ && rhs->rope_scale_ == rope_scale_ &&
        rhs->offset_ == offset_ && rhs->rope_offset_ == rope_offset_ &&
        rhs->precise_f32_ == precise_f32_ &&
        rhs->traditional_ == traditional_ &&
        rhs->apply_norm_ == apply_norm_ &&
        rhs->q_out_bthd_ == q_out_bthd_;
  }
  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    const auto& q = inputs[0];
    const size_t kc_idx = apply_norm_ ? 5u : 3u;
    const size_t vc_idx = apply_norm_ ? 6u : 4u;
    return {
        {q.shape(0), q.shape(2), q.shape(1), q.shape(3)},
        inputs[kc_idx].shape(),
        inputs[vc_idx].shape(),
    };
  }

 private:
  float eps_;
  int32_t rope_dims_;
  float rope_base_;
  float rope_scale_;
  int32_t offset_;
  int32_t rope_offset_;
  bool precise_f32_;
  bool traditional_;
  bool apply_norm_;
  bool q_out_bthd_;
};

class QkNormRopeKvStoreTreeCuda final : public Primitive {
 public:
  QkNormRopeKvStoreTreeCuda(
      Stream stream,
      float eps,
      int32_t rope_dims,
      float rope_base,
      float rope_scale,
      int32_t offset)
      : Primitive(stream),
        eps_(eps),
        rope_dims_(rope_dims),
        rope_base_(rope_base),
        rope_scale_(rope_scale),
        offset_(offset) {}

  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error("QkNormRopeKvStoreTreeCuda requires CUDA");
  }

  void eval_gpu(const std::vector<array>& inputs,
                std::vector<array>& outputs) override {
    auto& encoder = cu::get_command_encoder(stream());
    auto ensure_last_contiguous = [&](const array& x) {
      if (x.strides(3) == 1) {
        return x;
      }
      auto copy = contiguous_copy_gpu(x, stream());
      encoder.add_temporary(copy);
      return copy;
    };

    const array q_in = ensure_last_contiguous(inputs[0]);
    const array k_in = ensure_last_contiguous(inputs[1]);
    const array v_in = ensure_last_contiguous(inputs[2]);
    const array q_w = cu::ensure_row_contiguous_aligned<4>(inputs[3], stream(), encoder);
    const array k_w = cu::ensure_row_contiguous_aligned<4>(inputs[4], stream(), encoder);
    const array& k_cache = inputs[5];
    const array& v_cache = inputs[6];
    const array depths = cu::ensure_row_contiguous_aligned<4>(inputs[7], stream(), encoder);

    const int B = q_in.shape(0);
    const int T = q_in.shape(1);
    const int Hq = q_in.shape(2);
    const int D = q_in.shape(3);
    const int Hkv = k_in.shape(2);
    const int cap = k_cache.shape(2);
    if (B < 1 || T < 1 || Hq < 1 || Hkv < 1 || D < 2 || D > 1024 || (D & 1) != 0 ||
        k_in.shape() != Shape{B, T, Hkv, D} || v_in.shape() != Shape{B, T, Hkv, D} ||
        k_cache.shape() != Shape{B, Hkv, cap, D} ||
        v_cache.shape() != Shape{B, Hkv, cap, D} ||
        k_cache.strides(3) != 1 || v_cache.strides(3) != 1 ||
        depths.ndim() != 1 || depths.shape(0) != T || depths.dtype() != int32 ||
        offset_ < 0 || int64_t(offset_) + T > cap ||
        rope_dims_ < 0 || rope_dims_ > D || (rope_dims_ & 1) != 0) {
      throw std::invalid_argument("QkNormRopeKvStoreTreeCuda: invalid shape or bounds");
    }
    const void* kc_ptr = k_cache.buffer().ptr();
    const void* vc_ptr = v_cache.buffer().ptr();
    if (kc_ptr == vc_ptr ||
        kc_ptr == q_in.buffer().ptr() || kc_ptr == k_in.buffer().ptr() ||
        kc_ptr == v_in.buffer().ptr() || kc_ptr == depths.buffer().ptr() ||
        vc_ptr == q_in.buffer().ptr() || vc_ptr == k_in.buffer().ptr() ||
        vc_ptr == v_in.buffer().ptr() || vc_ptr == depths.buffer().ptr()) {
      throw std::invalid_argument("QkNormRopeKvStoreTreeCuda: cache buffer aliases input");
    }

    auto& q_out = outputs[0];
    auto& k_cache_out = outputs[1];
    auto& v_cache_out = outputs[2];
    q_out.set_data(cu::malloc_async(q_out.nbytes(), encoder));
    k_cache_out.copy_shared_buffer(k_cache);
    v_cache_out.copy_shared_buffer(v_cache);

    encoder.set_input_array(q_in);
    encoder.set_input_array(k_in);
    encoder.set_input_array(v_in);
    encoder.set_input_array(q_w);
    encoder.set_input_array(k_w);
    encoder.set_input_array(depths);
    // Do NOT call encoder.set_input_array(k_cache/v_cache): k_cache_out and
    // v_cache_out alias them and set_output_array already tracks dependencies
    // without inflating bytes_in_graph_ by the preallocated KV buffers.
    encoder.set_output_array(q_out);
    encoder.set_output_array(k_cache_out);
    encoder.set_output_array(v_cache_out);

    const char* entry = D == 256
        ? "mlx_qk_norm_rope_kv_store_tree_cuda_kernel<true>"
        : "mlx_qk_norm_rope_kv_store_tree_cuda_kernel<false>";
    auto kernel = qk_norm_rope_kv_kernel(encoder.device(), entry);

    cu::KernelArgs args;
    args.append(q_in);
    args.append(k_in);
    args.append(v_in);
    args.append(q_w);
    args.append(k_w);
    args.append(depths);
    args.append(q_out);
    args.append(k_cache_out);
    args.append(v_cache_out);
    args.append<int32_t>(T);
    args.append<int32_t>(Hq);
    args.append<int32_t>(D);
    args.append<int32_t>(rope_dims_);
    args.append<float>(std::log2(rope_base_));
    args.append<float>(rope_scale_);
    args.append<float>(eps_);
    args.append<int32_t>(offset_);
    args.append<int64_t>(q_in.strides(0));
    args.append<int64_t>(q_in.strides(1));
    args.append<int64_t>(q_in.strides(2));
    args.append<int64_t>(k_in.strides(0));
    args.append<int64_t>(k_in.strides(1));
    args.append<int64_t>(k_in.strides(2));
    args.append<int64_t>(v_in.strides(0));
    args.append<int64_t>(v_in.strides(1));
    args.append<int64_t>(v_in.strides(2));
    args.append<int64_t>(k_cache.strides(0));
    args.append<int64_t>(k_cache.strides(1));
    args.append<int64_t>(k_cache.strides(2));
    args.append<int64_t>(v_cache.strides(0));
    args.append<int64_t>(v_cache.strides(1));
    args.append<int64_t>(v_cache.strides(2));

    encoder.add_kernel_node_raw(
        kernel, dim3(T, Hq + Hkv, B), dim3(128, 1, 1), {}, 0, args.args());
  }

  DEFINE_NAME(QkNormRopeKvStoreTreeCuda)
  bool is_equivalent(const Primitive& other) const override {
    const auto* rhs = dynamic_cast<const QkNormRopeKvStoreTreeCuda*>(&other);
    return rhs && rhs->eps_ == eps_ && rhs->rope_dims_ == rope_dims_ &&
        rhs->rope_base_ == rope_base_ && rhs->rope_scale_ == rope_scale_ &&
        rhs->offset_ == offset_;
  }
  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    const auto& q = inputs[0];
    return {
        {q.shape(0), q.shape(2), q.shape(1), q.shape(3)},
        inputs[5].shape(),
        inputs[6].shape(),
    };
  }

 private:
  float eps_;
  int32_t rope_dims_;
  float rope_base_;
  float rope_scale_;
  int32_t offset_;
};

class QkNormRopeKvStorePositionsCuda final : public Primitive {
 public:
  QkNormRopeKvStorePositionsCuda(
      Stream stream,
      float eps,
      int32_t rope_dims,
      float rope_base,
      float rope_scale,
      int32_t offset,
      bool precise_f32)
      : Primitive(stream),
        eps_(eps),
        rope_dims_(rope_dims),
        rope_base_(rope_base),
        rope_scale_(rope_scale),
        offset_(offset),
        precise_f32_(precise_f32) {}

  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error("QkNormRopeKvStorePositionsCuda requires CUDA");
  }

  void eval_gpu(const std::vector<array>& inputs,
                std::vector<array>& outputs) override {
    auto& encoder = cu::get_command_encoder(stream());
    auto ensure_last_contiguous = [&](const array& x) {
      if (x.strides(3) == 1) {
        return x;
      }
      auto copy = contiguous_copy_gpu(x, stream());
      encoder.add_temporary(copy);
      return copy;
    };

    const array q_in = ensure_last_contiguous(inputs[0]);
    const array k_in = ensure_last_contiguous(inputs[1]);
    const array v_in = ensure_last_contiguous(inputs[2]);
    const array q_w = cu::ensure_row_contiguous_aligned<8>(inputs[3], stream(), encoder);
    const array k_w = cu::ensure_row_contiguous_aligned<8>(inputs[4], stream(), encoder);
    const array& k_cache = inputs[5];
    const array& v_cache = inputs[6];
    const array& positions = inputs[7];

    const int B = q_in.shape(0);
    const int T = q_in.shape(1);
    const int Hq = q_in.shape(2);
    const int D = q_in.shape(3);
    const int Hkv = k_in.shape(2);
    const int cap = k_cache.shape(2);
    const auto expected_w_dt = precise_f32_ ? float32 : bfloat16;
    const bool is_2d =
        positions.ndim() == 2 && positions.shape(0) == B && positions.shape(1) == T;
    const bool is_1d = positions.ndim() == 1 && positions.shape(0) == B;
    auto cache_strides_ok = [&](const array& c) {
      return c.strides(3) == 1 &&
          (cap <= 1 || c.strides(2) >= D) &&
          (Hkv <= 1 ||
           (c.strides(1) >= static_cast<int64_t>(cap) * D &&
            (cap <= 1 || c.strides(1) / cap >= c.strides(2)))) &&
          (B <= 1 ||
           (c.strides(0) >= static_cast<int64_t>(Hkv) * cap * D &&
            (Hkv <= 1 || c.strides(0) / Hkv >= c.strides(1)) &&
            (Hkv > 1 || cap <= 1 || c.strides(0) / cap >= c.strides(2))));
    };
    if (B < 1 || B > 65535 || T < 1 || Hq < 1 || Hkv < 1 ||
        static_cast<int64_t>(Hq) + Hkv > 65535 ||
        D < 2 || D > 1024 || (D & 1) != 0 ||
        q_in.dtype() != bfloat16 || k_in.dtype() != bfloat16 || v_in.dtype() != bfloat16 ||
        k_cache.dtype() != bfloat16 || v_cache.dtype() != bfloat16 ||
        q_w.ndim() != 1 || q_w.shape(0) != D || q_w.dtype() != expected_w_dt ||
        k_w.ndim() != 1 || k_w.shape(0) != D || k_w.dtype() != expected_w_dt ||
        k_in.shape() != Shape{B, T, Hkv, D} || v_in.shape() != Shape{B, T, Hkv, D} ||
        k_cache.shape() != Shape{B, Hkv, cap, D} ||
        v_cache.shape() != Shape{B, Hkv, cap, D} ||
        positions.dtype() != int32 || (!is_2d && !is_1d) ||
        offset_ < 0 || int64_t(offset_) + T > cap ||
        !cache_strides_ok(k_cache) || !cache_strides_ok(v_cache) ||
        rope_dims_ < 0 || rope_dims_ > D || (rope_dims_ & 1) != 0 ||
        !(rope_base_ > 0.0f)) {
      throw std::invalid_argument(
          "QkNormRopeKvStorePositionsCuda: invalid shape, dtype, or bounds");
    }
    const void* kc_ptr = k_cache.buffer().ptr();
    const void* vc_ptr = v_cache.buffer().ptr();
    if (kc_ptr == vc_ptr ||
        kc_ptr == q_in.buffer().ptr() || kc_ptr == k_in.buffer().ptr() ||
        kc_ptr == v_in.buffer().ptr() || kc_ptr == q_w.buffer().ptr() ||
        kc_ptr == k_w.buffer().ptr() || kc_ptr == positions.buffer().ptr() ||
        vc_ptr == q_in.buffer().ptr() || vc_ptr == k_in.buffer().ptr() ||
        vc_ptr == v_in.buffer().ptr() || vc_ptr == q_w.buffer().ptr() ||
        vc_ptr == k_w.buffer().ptr() || vc_ptr == positions.buffer().ptr()) {
      throw std::invalid_argument(
          "QkNormRopeKvStorePositionsCuda: cache buffer aliases input");
    }

    auto& q_out = outputs[0];
    auto& k_cache_out = outputs[1];
    auto& v_cache_out = outputs[2];
    q_out.set_data(cu::malloc_async(q_out.nbytes(), encoder));
    k_cache_out.copy_shared_buffer(k_cache);
    v_cache_out.copy_shared_buffer(v_cache);

    encoder.set_input_array(q_in);
    encoder.set_input_array(k_in);
    encoder.set_input_array(v_in);
    encoder.set_input_array(q_w);
    encoder.set_input_array(k_w);
    encoder.set_input_array(positions);
    // Do NOT call encoder.set_input_array(k_cache/v_cache): k_cache_out and
    // v_cache_out alias them and set_output_array already tracks dependencies
    // without inflating bytes_in_graph_ by the preallocated KV buffers.
    encoder.set_output_array(q_out);
    encoder.set_output_array(k_cache_out);
    encoder.set_output_array(v_cache_out);

    static constexpr const char* kEntries[2][2] = {
        {"mlx_qk_norm_rope_kv_store_positions_cuda_kernel<false,false>",
         "mlx_qk_norm_rope_kv_store_positions_cuda_kernel<false,true>"},
        {"mlx_qk_norm_rope_kv_store_positions_cuda_kernel<true,false>",
         "mlx_qk_norm_rope_kv_store_positions_cuda_kernel<true,true>"},
    };
    const char* entry = kEntries[D == 256 ? 1 : 0][precise_f32_ ? 1 : 0];
    auto kernel = qk_norm_rope_kv_kernel(encoder.device(), entry);

    const int32_t pos_is_2d = is_2d ? 1 : 0;
    const int64_t pos_sb = positions.strides(0);
    const int64_t pos_st = is_2d ? positions.strides(1) : 0;

    cu::KernelArgs args;
    args.append(q_in);
    args.append(k_in);
    args.append(v_in);
    args.append(q_w);
    args.append(k_w);
    args.append(positions);
    args.append(q_out);
    args.append(k_cache_out);
    args.append(v_cache_out);
    args.append<int32_t>(T);
    args.append<int32_t>(Hq);
    args.append<int32_t>(D);
    args.append<int32_t>(rope_dims_);
    args.append<float>(std::log2(rope_base_));
    args.append<float>(rope_scale_);
    args.append<float>(eps_);
    args.append<int32_t>(offset_);
    args.append<int32_t>(pos_is_2d);
    args.append<int64_t>(pos_sb);
    args.append<int64_t>(pos_st);
    args.append<int64_t>(q_in.strides(0));
    args.append<int64_t>(q_in.strides(1));
    args.append<int64_t>(q_in.strides(2));
    args.append<int64_t>(k_in.strides(0));
    args.append<int64_t>(k_in.strides(1));
    args.append<int64_t>(k_in.strides(2));
    args.append<int64_t>(v_in.strides(0));
    args.append<int64_t>(v_in.strides(1));
    args.append<int64_t>(v_in.strides(2));
    args.append<int64_t>(k_cache.strides(0));
    args.append<int64_t>(k_cache.strides(1));
    args.append<int64_t>(k_cache.strides(2));
    args.append<int64_t>(v_cache.strides(0));
    args.append<int64_t>(v_cache.strides(1));
    args.append<int64_t>(v_cache.strides(2));

    encoder.add_kernel_node_raw(
        kernel, dim3(T, Hq + Hkv, B), dim3(128, 1, 1), {}, 0, args.args());
  }

  DEFINE_NAME(QkNormRopeKvStorePositionsCuda)
  bool is_equivalent(const Primitive& other) const override {
    const auto* rhs = dynamic_cast<const QkNormRopeKvStorePositionsCuda*>(&other);
    return rhs && rhs->eps_ == eps_ && rhs->rope_dims_ == rope_dims_ &&
        rhs->rope_base_ == rope_base_ && rhs->rope_scale_ == rope_scale_ &&
        rhs->offset_ == offset_ && rhs->precise_f32_ == precise_f32_;
  }
  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    const auto& q = inputs[0];
    return {
        {q.shape(0), q.shape(2), q.shape(1), q.shape(3)},
        inputs[5].shape(),
        inputs[6].shape(),
    };
  }

 private:
  float eps_;
  int32_t rope_dims_;
  float rope_base_;
  float rope_scale_;
  int32_t offset_;
  bool precise_f32_;
};

class KvCompactRowsCuda final : public Primitive {
 public:
  KvCompactRowsCuda(Stream stream, int32_t base_offset)
      : Primitive(stream), base_offset_(base_offset) {}

  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error("KvCompactRowsCuda requires CUDA");
  }

  void eval_gpu(const std::vector<array>& inputs,
                std::vector<array>& outputs) override {
    auto& encoder = cu::get_command_encoder(stream());
    const array& k_cache = inputs[0];
    const array& v_cache = inputs[1];
    const array nodes =
        cu::ensure_row_contiguous_aligned<4>(inputs[2], stream(), encoder);

    const int B = k_cache.shape(0);
    const int Hkv = k_cache.shape(1);
    const int cap = k_cache.shape(2);
    const int D = k_cache.shape(3);
    const int keep = nodes.shape(0);
    const int itemsize = static_cast<int>(k_cache.itemsize());
    if (k_cache.ndim() != 4 || v_cache.ndim() != 4 ||
        k_cache.shape() != v_cache.shape() || k_cache.dtype() != v_cache.dtype() ||
        (itemsize != 1 && itemsize != 2 && itemsize != 4) ||
        nodes.ndim() != 1 || nodes.dtype() != int32 ||
        B < 1 || Hkv < 1 || D < 1 || keep < 0 || keep > 16 ||
        base_offset_ < 0 || int64_t(base_offset_) + keep > cap) {
      throw std::invalid_argument("KvCompactRowsCuda: invalid shape or bounds");
    }
    const void* kc_ptr = k_cache.buffer().ptr();
    const void* vc_ptr = v_cache.buffer().ptr();
    if (kc_ptr == vc_ptr ||
        kc_ptr == nodes.buffer().ptr() || vc_ptr == nodes.buffer().ptr()) {
      throw std::invalid_argument("KvCompactRowsCuda: cache buffer aliases input");
    }

    auto& k_out = outputs[0];
    auto& v_out = outputs[1];
    k_out.copy_shared_buffer(k_cache);
    v_out.copy_shared_buffer(v_cache);
    if (keep == 0) {
      return;
    }

    // Do NOT call encoder.set_input_array(k_cache/v_cache): k_out and v_out
    // alias them and set_output_array already tracks dependencies without
    // inflating bytes_in_graph_ by the preallocated KV buffers.
    encoder.set_input_array(nodes);
    encoder.set_output_array(k_out);
    encoder.set_output_array(v_out);

    const int row_bytes = D * itemsize;
    const int64_t kc_sb_b = k_cache.strides(0) * itemsize;
    const int64_t kc_sh_b = k_cache.strides(1) * itemsize;
    const int64_t kc_st_b = k_cache.strides(2) * itemsize;
    const int64_t vc_sb_b = v_cache.strides(0) * itemsize;
    const int64_t vc_sh_b = v_cache.strides(1) * itemsize;
    const int64_t vc_st_b = v_cache.strides(2) * itemsize;
    const int nvec = row_bytes >> 4;
    const bool use_vec16 =
        (row_bytes & 15) == 0 && nvec >= 1 && nvec <= 256 &&
        k_cache.strides(3) == 1 && v_cache.strides(3) == 1 &&
        ((reinterpret_cast<uintptr_t>(gpu_ptr<void>(k_out)) |
          reinterpret_cast<uintptr_t>(gpu_ptr<void>(v_out)) |
          static_cast<uintptr_t>(kc_sb_b) | static_cast<uintptr_t>(kc_sh_b) |
          static_cast<uintptr_t>(kc_st_b) | static_cast<uintptr_t>(vc_sb_b) |
          static_cast<uintptr_t>(vc_sh_b) | static_cast<uintptr_t>(vc_st_b)) & 15u) == 0;

    if (use_vec16) {
      auto kernel = qk_norm_rope_kv_kernel(
          encoder.device(), "mlx_kv_compact_rows_vec16_cuda_kernel");
      cu::KernelArgs args;
      args.append(k_out);
      args.append(v_out);
      args.append(nodes);
      args.append<int32_t>(Hkv);
      args.append<int32_t>(cap);
      args.append<int32_t>(base_offset_);
      args.append<int32_t>(keep);
      args.append<int64_t>(kc_sb_b);
      args.append<int64_t>(kc_sh_b);
      args.append<int64_t>(kc_st_b);
      args.append<int64_t>(vc_sb_b);
      args.append<int64_t>(vc_sh_b);
      args.append<int64_t>(vc_st_b);
      encoder.add_kernel_node_raw(
          kernel, dim3(2 * Hkv, B, 1), dim3(nvec, 1, 1), {}, 0, args.args());
    } else {
      auto kernel = qk_norm_rope_kv_kernel(
          encoder.device(), "mlx_kv_compact_rows_generic_cuda_kernel");
      cu::KernelArgs args;
      args.append(k_out);
      args.append(v_out);
      args.append(nodes);
      args.append<int32_t>(Hkv);
      args.append<int32_t>(cap);
      args.append<int32_t>(D);
      args.append<int32_t>(itemsize);
      args.append<int32_t>(base_offset_);
      args.append<int32_t>(keep);
      args.append<int64_t>(k_cache.strides(0));
      args.append<int64_t>(k_cache.strides(1));
      args.append<int64_t>(k_cache.strides(2));
      args.append<int64_t>(k_cache.strides(3));
      args.append<int64_t>(v_cache.strides(0));
      args.append<int64_t>(v_cache.strides(1));
      args.append<int64_t>(v_cache.strides(2));
      args.append<int64_t>(v_cache.strides(3));
      encoder.add_kernel_node_raw(
          kernel, dim3(2 * Hkv, B, 1), dim3(256, 1, 1), {}, 0, args.args());
    }
  }

  DEFINE_NAME(KvCompactRowsCuda)
  bool is_equivalent(const Primitive& other) const override {
    const auto* rhs = dynamic_cast<const KvCompactRowsCuda*>(&other);
    return rhs && rhs->base_offset_ == base_offset_;
  }
  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    return {inputs[0].shape(), inputs[1].shape()};
  }

 private:
  int32_t base_offset_;
};

class QkNormRopeCuda final : public Primitive {
 public:
  QkNormRopeCuda(
      Stream stream,
      float eps,
      float rope_base,
      float rope_scale,
      int32_t rope_dims,
      bool precise_f32 = false,
      bool traditional = false,
      bool apply_norm = true)
      : Primitive(stream),
        eps_(eps),
        rope_base_(rope_base),
        rope_scale_(rope_scale),
        rope_dims_(rope_dims),
        precise_f32_(precise_f32 && apply_norm),
        traditional_(traditional),
        apply_norm_(apply_norm) {}

  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error("QkNormRopeCuda requires CUDA");
  }

  void eval_gpu(const std::vector<array>& inputs,
                std::vector<array>& outputs) override {
    const size_t expected_inputs = apply_norm_ ? 5u : 3u;
    if (inputs.size() != expected_inputs) {
      throw std::invalid_argument("QkNormRopeCuda: unexpected input count");
    }

    auto& encoder = cu::get_command_encoder(stream());
    auto ensure_last_contiguous = [&](const array& x) {
      if (x.strides(3) == 1) {
        return x;
      }
      auto copy = contiguous_copy_gpu(x, stream());
      encoder.add_temporary(copy);
      return copy;
    };

    const array q_in = ensure_last_contiguous(inputs[0]);
    const array k_in = ensure_last_contiguous(inputs[1]);
    std::optional<array> q_w;
    std::optional<array> k_w;
    if (apply_norm_) {
      q_w.emplace(cu::ensure_row_contiguous_aligned<8>(inputs[2], stream(), encoder));
      k_w.emplace(cu::ensure_row_contiguous_aligned<8>(inputs[3], stream(), encoder));
    }
    const array& positions = apply_norm_ ? inputs[4] : inputs[2];

    const int B = q_in.shape(0);
    const int T = q_in.shape(1);
    const int Hq = q_in.shape(2);
    const int D = q_in.shape(3);
    const int Hk = k_in.shape(2);
    const auto dt = q_in.dtype();
    const auto expected_w_dt = precise_f32_ ? float32 : dt;
    const bool is_2d =
        positions.ndim() == 2 && positions.shape(0) == B && positions.shape(1) == T;
    const bool is_1d = positions.ndim() == 1 && positions.shape(0) == B;
    const bool is_0d = positions.ndim() == 0 && B == 1;
    const bool valid_positions =
        positions.dtype() == int32 && (is_2d || is_1d || is_0d);
    const bool valid_weights = !apply_norm_ ||
        (q_w->ndim() == 1 && q_w->shape(0) == D &&
         k_w->ndim() == 1 && k_w->shape(0) == D &&
         q_w->dtype() == expected_w_dt && k_w->dtype() == expected_w_dt);
    if (B < 1 || B > 65535 || T < 1 || Hq < 1 || Hk < 1 ||
        static_cast<int64_t>(Hq) + Hk > 65535 ||
        D < 2 || D > 4096 || (D & 1) != 0 ||
        k_in.shape() != Shape{B, T, Hk, D} ||
        k_in.dtype() != dt ||
        !valid_weights ||
        (dt != bfloat16 && dt != float16 && dt != float32) ||
        !valid_positions ||
        rope_dims_ < 0 || rope_dims_ > D || (rope_dims_ & 1) != 0 ||
        !(rope_base_ > 0.0f)) {
      throw std::invalid_argument("QkNormRopeCuda: invalid shape or dtype");
    }

    auto& q_out = outputs[0];
    auto& k_out = outputs[1];
    q_out.set_data(cu::malloc_async(q_out.nbytes(), encoder));
    k_out.set_data(cu::malloc_async(k_out.nbytes(), encoder));

    encoder.set_input_array(q_in);
    encoder.set_input_array(k_in);
    if (apply_norm_) {
      encoder.set_input_array(*q_w);
      encoder.set_input_array(*k_w);
    }
    encoder.set_input_array(positions);
    encoder.set_output_array(q_out);
    encoder.set_output_array(k_out);

    const int dt_idx = (dt == bfloat16) ? 0 : (dt == float16 ? 1 : 2);
    const int d_idx = (D == 64) ? 0 : (D == 128 ? 1 : (D == 256 ? 2 : 3));
    const int w_idx = (apply_norm_ && precise_f32_ && dt != float32) ? 1 : 0;
    const int trad_idx = traditional_ ? 1 : 0;
    const int mode_idx = apply_norm_ ? (trad_idx * 2 + w_idx) : (4 + trad_idx);
#define QKNR_ENTRY_MODES(T, D)                                         \
  {                                                                    \
    "mlx_qk_norm_rope_cuda_kernel<" T "," D ",false,false,true>",      \
    "mlx_qk_norm_rope_cuda_kernel<" T "," D ",true,false,true>",       \
    "mlx_qk_norm_rope_cuda_kernel<" T "," D ",false,true,true>",       \
    "mlx_qk_norm_rope_cuda_kernel<" T "," D ",true,true,true>",        \
    "mlx_qk_norm_rope_cuda_kernel<" T "," D ",false,false,false>",     \
    "mlx_qk_norm_rope_cuda_kernel<" T "," D ",false,true,false>",      \
  }
#define QKNR_ENTRY_DT(T)                                               \
  {                                                                    \
    QKNR_ENTRY_MODES(T, "64"),                                         \
    QKNR_ENTRY_MODES(T, "128"),                                        \
    QKNR_ENTRY_MODES(T, "256"),                                        \
    QKNR_ENTRY_MODES(T, "0"),                                          \
  }
    static constexpr const char* kEntries[3][4][6] = {
        QKNR_ENTRY_DT("nv_bfloat16"),
        QKNR_ENTRY_DT("__half"),
        QKNR_ENTRY_DT("float"),
    };
#undef QKNR_ENTRY_DT
#undef QKNR_ENTRY_MODES
    auto kernel = qk_norm_rope_kv_kernel(
        encoder.device(), kEntries[dt_idx][d_idx][mode_idx]);

    const int32_t pos_is_2d = is_2d ? 1 : 0;
    const int64_t pos_sb = is_0d ? 0 : positions.strides(0);
    const int64_t pos_st = is_2d ? positions.strides(1) : 0;

    cu::KernelArgs args;
    args.append(q_in);
    args.append(k_in);
    if (apply_norm_) {
      args.append(*q_w);
      args.append(*k_w);
    } else {
      args.append<CUdeviceptr>(0);
      args.append<CUdeviceptr>(0);
    }
    args.append(positions);
    args.append(q_out);
    args.append(k_out);
    args.append<int32_t>(T);
    args.append<int32_t>(Hq);
    args.append<int32_t>(Hk);
    args.append<int32_t>(D);
    args.append<int32_t>(rope_dims_);
    args.append<float>(std::log2(rope_base_));
    args.append<float>(rope_scale_);
    args.append<float>(eps_);
    args.append<int32_t>(pos_is_2d);
    args.append<int64_t>(pos_sb);
    args.append<int64_t>(pos_st);
    args.append<int64_t>(q_in.strides(0));
    args.append<int64_t>(q_in.strides(1));
    args.append<int64_t>(q_in.strides(2));
    args.append<int64_t>(k_in.strides(0));
    args.append<int64_t>(k_in.strides(1));
    args.append<int64_t>(k_in.strides(2));
    args.append<int64_t>(q_out.strides(1));
    args.append<int64_t>(q_out.strides(2));

    const uint32_t block_x = (D == 64) ? 64u : 128u;
    encoder.add_kernel_node_raw(
        kernel, dim3(T, Hq + Hk, B), dim3(block_x, 1, 1), {}, 0, args.args());
  }

  DEFINE_NAME(QkNormRopeCuda)
  bool is_equivalent(const Primitive& other) const override {
    const auto* rhs = dynamic_cast<const QkNormRopeCuda*>(&other);
    return rhs && rhs->eps_ == eps_ && rhs->rope_base_ == rope_base_ &&
        rhs->rope_scale_ == rope_scale_ && rhs->rope_dims_ == rope_dims_ &&
        rhs->precise_f32_ == precise_f32_ &&
        rhs->traditional_ == traditional_ &&
        rhs->apply_norm_ == apply_norm_;
  }
  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    const auto& q = inputs[0];
    const auto& k = inputs[1];
    return {
        {q.shape(0), q.shape(2), q.shape(1), q.shape(3)},
        {k.shape(0), k.shape(2), k.shape(1), k.shape(3)},
    };
  }

 private:
  float eps_;
  float rope_base_;
  float rope_scale_;
  int32_t rope_dims_;
  bool precise_f32_;
  bool traditional_;
  bool apply_norm_;
};

class KvStoreRowsCuda final : public Primitive {
 public:
  KvStoreRowsCuda(Stream stream, std::vector<int> offsets)
      : Primitive(stream), offsets_(std::move(offsets)) {}

  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error("KvStoreRowsCuda requires CUDA");
  }

  void eval_gpu(const std::vector<array>& inputs,
                std::vector<array>& outputs) override {
    const int n = static_cast<int>(offsets_.size());
    auto& encoder = cu::get_command_encoder(stream());
    auto kernel = kv_store_rows_kernel(
        encoder.device(), "mlx_node_kv_store_rows_cuda");
    auto vec16_kernel = kv_store_rows_kernel(
        encoder.device(), "mlx_node_kv_store_rows_vec16_cuda");
    for (int i = 0; i < n; ++i) {
      const auto& d = inputs[i];
      const auto& s = inputs[n + i];
      auto& o = outputs[i];
      const int nd = s.ndim();
      const int B = s.shape(0);
      const int H = s.shape(1);
      const int rows = s.shape(2);
      const int D = nd == 4 ? s.shape(3) : 1;
      const int itemsize = static_cast<int>(s.itemsize());
      if (d.ndim() != nd || (nd != 3 && nd != 4) || d.dtype() != s.dtype() ||
          (itemsize != 1 && itemsize != 2 && itemsize != 4) ||
          d.shape(0) != B || d.shape(1) != H ||
          (nd == 4 && d.shape(3) != D) ||
          offsets_[i] < 0 || int64_t(offsets_[i]) + rows > d.shape(2)) {
        throw std::invalid_argument("KvStoreRowsCuda: replay shape or bounds mismatch");
      }
      o.copy_shared_buffer(d);
      const int64_t total = static_cast<int64_t>(B) * H * rows * D;
      if (total <= 0) {
        continue;
      }
      // Do NOT call encoder.set_input_array(d): `o` aliases `d` and
      // set_output_array(o) already tracks buffer dependency without
      // inflating bytes_in_graph_ by the entire preallocated KV buffer.
      encoder.set_input_array(s);
      encoder.set_output_array(o);
      const int64_t ds0_b = d.strides(0) * itemsize;
      const int64_t ds1_b = d.strides(1) * itemsize;
      const int64_t ds2_b = d.strides(2) * itemsize;
      const int64_t ss0_b = s.strides(0) * itemsize;
      const int64_t ss1_b = s.strides(1) * itemsize;
      const int64_t ss2_b = s.strides(2) * itemsize;
      const size_t row_bytes = static_cast<size_t>(D) * static_cast<size_t>(itemsize);
      const bool use_vec16 =
          nd == 4 && (row_bytes >= 16u) && ((row_bytes & 15u) == 0u) &&
          (row_bytes >> 4u) <= 1024u &&
          d.strides(3) == 1 && s.strides(3) == 1 &&
          ((reinterpret_cast<uintptr_t>(gpu_ptr<void>(o)) |
            reinterpret_cast<uintptr_t>(gpu_ptr<void>(s)) |
            static_cast<uintptr_t>(ds0_b) | static_cast<uintptr_t>(ds1_b) |
            static_cast<uintptr_t>(ds2_b) | static_cast<uintptr_t>(ss0_b) |
            static_cast<uintptr_t>(ss1_b) | static_cast<uintptr_t>(ss2_b)) & 15u) == 0;
      if (use_vec16) {
        cu::KernelArgs args;
        args.append(o);
        args.append(s);
        args.append<int32_t>(offsets_[i]);
        args.append<int64_t>(ds0_b);
        args.append<int64_t>(ds1_b);
        args.append<int64_t>(ds2_b);
        args.append<int64_t>(ss0_b);
        args.append<int64_t>(ss1_b);
        args.append<int64_t>(ss2_b);
        encoder.add_kernel_node_raw(
            vec16_kernel, dim3(rows, H, B),
            dim3(static_cast<uint32_t>(row_bytes >> 4u), 1, 1), {}, 0,
            args.args());
      } else {
        cu::KernelArgs args;
        args.append(o);
        args.append(s);
        args.append<int32_t>(B);
        args.append<int32_t>(H);
        args.append<int32_t>(rows);
        args.append<int32_t>(D);
        args.append<int32_t>(itemsize);
        args.append<int32_t>(offsets_[i]);
        args.append<int64_t>(d.strides(0));
        args.append<int64_t>(d.strides(1));
        args.append<int64_t>(d.strides(2));
        args.append<int64_t>(nd == 4 ? d.strides(3) : 0);
        args.append<int64_t>(s.strides(0));
        args.append<int64_t>(s.strides(1));
        args.append<int64_t>(s.strides(2));
        args.append<int64_t>(nd == 4 ? s.strides(3) : 0);
        const uint32_t grid = static_cast<uint32_t>((total + 255) / 256);
        encoder.add_kernel_node_raw(
            kernel, dim3(grid), dim3(256), {}, 0, args.args());
      }
    }
  }

  DEFINE_NAME(KvStoreRowsCuda)
  bool is_equivalent(const Primitive& other) const override {
    const auto* rhs = dynamic_cast<const KvStoreRowsCuda*>(&other);
    return rhs && rhs->offsets_ == offsets_;
  }
  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    const int n = static_cast<int>(offsets_.size());
    std::vector<Shape> shapes;
    shapes.reserve(n);
    for (int i = 0; i < n; ++i) {
      shapes.push_back(inputs[i].shape());
    }
    return shapes;
  }

 private:
  std::vector<int> offsets_;
};
#endif

}  // namespace

namespace mlx_node_internal {

bool kv_store_rows_cuda(int32_t tensors, mlx_array* const* dst,
                        mlx_array* const* src, const int32_t* offsets,
                        mlx_array** out) {
#ifdef MLX_NODE_CUDA_ENABLED
  try {
    using namespace mlx::core;
    if (!dst || !src || !out || !offsets || tensors < 1 || tensors > kMaxTensors ||
        default_device() != Device::gpu) {
      return false;
    }
    std::vector<array> inputs;
    std::vector<Shape> shapes;
    std::vector<Dtype> dtypes;
    inputs.reserve(tensors * 2);
    shapes.reserve(tensors);
    dtypes.reserve(tensors);
    for (int i = 0; i < tensors; ++i) {
      if (!dst[i] || !src[i] || offsets[i] < 0) {
        return false;
      }
      const auto& d = *reinterpret_cast<array*>(dst[i]);
      const auto& s = *reinterpret_cast<array*>(src[i]);
      const int itemsize = static_cast<int>(s.itemsize());
      if (d.ndim() != s.ndim() || (d.ndim() != 3 && d.ndim() != 4) ||
          d.dtype() != s.dtype() ||
          (itemsize != 1 && itemsize != 2 && itemsize != 4) ||
          d.shape(0) != s.shape(0) || d.shape(1) != s.shape(1) ||
          (d.ndim() == 4 && d.shape(3) != s.shape(3)) ||
          int64_t(offsets[i]) + s.shape(2) > d.shape(2)) {
        return false;
      }
      inputs.push_back(d);
      shapes.push_back(d.shape());
      dtypes.push_back(d.dtype());
    }
    for (int i = 0; i < tensors; ++i) {
      inputs.push_back(*reinterpret_cast<array*>(src[i]));
    }
    auto stream = default_stream(Device::gpu);
    auto primitive = std::make_shared<KvStoreRowsCuda>(
        stream, std::vector<int>(offsets, offsets + tensors));
    auto outputs = array::make_arrays(std::move(shapes), std::move(dtypes),
                                      primitive, std::move(inputs));
    for (int i = 0; i < tensors; ++i) {
      out[i] = reinterpret_cast<mlx_array*>(new array(std::move(outputs[i])));
    }
    return true;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "mlx_kv_store_rows (cuda): %s\n", e.what());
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

}  // namespace mlx_node_internal

// Fused CUDA QK-Norm + non-traditional partial RoPE + in-place KV cache store.
// Replaces 6 launches (q_norm, k_norm, rope(q), rope(k), kv_store(K), kv_store(V))
// with 1 kernel launch:
//   q_in:     [B, T, Hq, D] bf16 (contiguous or strided, stride(-1) == 1)
//   k_in:     [B, T, Hkv, D] bf16
//   v_in:     [B, T, Hkv, D] bf16
//   q_norm_w: [D] bf16
//   k_norm_w: [D] bf16
//   k_cache:  [B, Hkv, cap, D] bf16 (mutated in-place at offset..offset+T)
//   v_cache:  [B, Hkv, cap, D] bf16 (mutated in-place at offset..offset+T)
// Outputs:
//   out_q:       [B, Hq, T, D] bf16 (transposed for SDPA)
//   out_k_cache: [B, Hkv, cap, D] bf16 (aliases k_cache buffer)
//   out_v_cache: [B, Hkv, cap, D] bf16 (aliases v_cache buffer)
extern "C" bool mlx_qk_norm_rope_kv_store_cuda(
    mlx_array* q_in,
    mlx_array* k_in,
    mlx_array* v_in,
    mlx_array* q_norm_w,
    mlx_array* k_norm_w,
    mlx_array* k_cache,
    mlx_array* v_cache,
    float eps,
    int32_t rope_dims,
    float rope_base,
    float rope_scale,
    int32_t offset,
    mlx_array** out_q,
    mlx_array** out_k_cache,
    mlx_array** out_v_cache) {
  if (out_q) *out_q = nullptr;
  if (out_k_cache) *out_k_cache = nullptr;
  if (out_v_cache) *out_v_cache = nullptr;
#ifdef MLX_NODE_CUDA_ENABLED
  try {
    using namespace mlx::core;
    if (!q_in || !k_in || !v_in || !q_norm_w || !k_norm_w || !k_cache || !v_cache ||
        !out_q || !out_k_cache || !out_v_cache || default_device() != Device::gpu) {
      return false;
    }
    const auto& qa = *reinterpret_cast<array*>(q_in);
    const auto& ka = *reinterpret_cast<array*>(k_in);
    const auto& va = *reinterpret_cast<array*>(v_in);
    const auto& qw = *reinterpret_cast<array*>(q_norm_w);
    const auto& kw = *reinterpret_cast<array*>(k_norm_w);
    const auto& kc = *reinterpret_cast<array*>(k_cache);
    const auto& vc = *reinterpret_cast<array*>(v_cache);
    if (qa.dtype() != bfloat16 || ka.dtype() != bfloat16 || va.dtype() != bfloat16 ||
        qw.dtype() != bfloat16 || kw.dtype() != bfloat16 ||
        kc.dtype() != bfloat16 || vc.dtype() != bfloat16) {
      return false;
    }
    if (qa.ndim() != 4 || ka.ndim() != 4 || va.ndim() != 4 ||
        qw.ndim() != 1 || kw.ndim() != 1 ||
        kc.ndim() != 4 || vc.ndim() != 4) {
      return false;
    }
    const int B = qa.shape(0);
    const int T = qa.shape(1);
    const int Hq = qa.shape(2);
    const int D = qa.shape(3);
    const int Hkv = ka.shape(2);
    const int cap = kc.shape(2);
    if (B < 1 || T < 1 || Hq < 1 || Hkv < 1 || D < 2 || D > 1024 || (D & 1) != 0 ||
        ka.shape() != Shape{B, T, Hkv, D} || va.shape() != Shape{B, T, Hkv, D} ||
        qw.shape() != Shape{D} || kw.shape() != Shape{D} ||
        kc.shape() != Shape{B, Hkv, cap, D} || vc.shape() != Shape{B, Hkv, cap, D} ||
        kc.strides(3) != 1 || vc.strides(3) != 1 ||
        offset < 0 || int64_t(offset) + T > cap ||
        rope_dims < 0 || rope_dims > D || (rope_dims & 1) != 0 ||
        !(rope_base > 0.0f)) {
      return false;
    }
    auto stream = default_stream(Device::gpu);
    auto outputs = array::make_arrays(
        {Shape{B, Hq, T, D}, kc.shape(), vc.shape()},
        {bfloat16, bfloat16, bfloat16},
        std::make_shared<QkNormRopeKvStoreCuda>(
            stream, eps, rope_dims, rope_base, rope_scale, offset),
        {qa, ka, va, qw, kw, kc, vc});
    *out_q = reinterpret_cast<mlx_array*>(new array(std::move(outputs[0])));
    *out_k_cache = reinterpret_cast<mlx_array*>(new array(std::move(outputs[1])));
    *out_v_cache = reinterpret_cast<mlx_array*>(new array(std::move(outputs[2])));
    return true;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "mlx_qk_norm_rope_kv_store_cuda: %s\n", e.what());
    return false;
  }
#else
  (void)q_in; (void)k_in; (void)v_in; (void)q_norm_w; (void)k_norm_w;
  (void)k_cache; (void)v_cache; (void)eps; (void)rope_dims;
  (void)rope_base; (void)rope_scale; (void)offset;
  return false;
#endif
}

// Extended fused CUDA optional QK-Norm + split-half/traditional partial RoPE +
// in-place KV cache store with separate KV write offset and RoPE position offset,
// BF16/F32 support, and optional BTHD memory layout for q_out.
extern "C" bool mlx_qk_norm_rope_kv_store_ext_cuda(
    mlx_array* q_handle,
    mlx_array* k_handle,
    mlx_array* v_handle,
    mlx_array* q_w_handle,
    mlx_array* k_w_handle,
    mlx_array* k_cache_handle,
    mlx_array* v_cache_handle,
    int32_t offset,
    int32_t rope_offset,
    float eps,
    float rope_base,
    float rope_scale,
    int32_t rope_dims,
    bool traditional,
    bool apply_norm,
    bool q_out_bthd,
    mlx_array** out_q,
    mlx_array** out_k_cache,
    mlx_array** out_v_cache) {
  if (out_q) *out_q = nullptr;
  if (out_k_cache) *out_k_cache = nullptr;
  if (out_v_cache) *out_v_cache = nullptr;
#ifdef MLX_NODE_CUDA_ENABLED
  try {
    using namespace mlx::core;
    if (!q_handle || !k_handle || !v_handle ||
        !k_cache_handle || !v_cache_handle ||
        !out_q || !out_k_cache || !out_v_cache ||
        detail::in_grad_tracing() ||
        default_device() != Device::gpu) {
      return false;
    }
    const auto& qa = *reinterpret_cast<array*>(q_handle);
    const auto& ka = *reinterpret_cast<array*>(k_handle);
    const auto& va = *reinterpret_cast<array*>(v_handle);
    const auto& kc = *reinterpret_cast<array*>(k_cache_handle);
    const auto& vc = *reinterpret_cast<array*>(v_cache_handle);
    if (qa.ndim() != 4 || ka.ndim() != 4 || va.ndim() != 4 ||
        kc.ndim() != 4 || vc.ndim() != 4) {
      return false;
    }
    const auto dt = qa.dtype();
    if ((dt != bfloat16 && dt != float32) ||
        ka.dtype() != dt || va.dtype() != dt ||
        kc.dtype() != dt || vc.dtype() != dt) {
      return false;
    }
    const int B = qa.shape(0);
    const int T = qa.shape(1);
    const int Hq = qa.shape(2);
    const int D = qa.shape(3);
    const int Hkv = ka.shape(2);
    const int cap = kc.shape(2);
    auto cache_strides_ok = [&](const array& c) {
      return c.strides(3) == 1 &&
          (cap <= 1 || c.strides(2) >= D) &&
          (Hkv <= 1 ||
           (c.strides(1) >= static_cast<int64_t>(cap) * D &&
            (cap <= 1 || c.strides(1) / cap >= c.strides(2)))) &&
          (B <= 1 ||
           (c.strides(0) >= static_cast<int64_t>(Hkv) * cap * D &&
            (Hkv <= 1 || c.strides(0) / Hkv >= c.strides(1)) &&
            (Hkv > 1 || cap <= 1 || c.strides(0) / cap >= c.strides(2))));
    };
    if (B < 1 || B > 65535 || T < 1 || Hq < 1 || Hkv < 1 ||
        static_cast<int64_t>(Hq) + Hkv > 65535 ||
        D < 2 || D > 4096 || (D & 1) != 0 ||
        ka.shape() != Shape{B, T, Hkv, D} || va.shape() != Shape{B, T, Hkv, D} ||
        kc.shape() != Shape{B, Hkv, cap, D} || vc.shape() != Shape{B, Hkv, cap, D} ||
        !cache_strides_ok(kc) || !cache_strides_ok(vc) ||
        offset < 0 || int64_t(offset) + T > cap ||
        rope_dims < 0 || rope_dims > D || (rope_dims & 1) != 0 ||
        !(rope_base > 0.0f) || !std::isfinite(rope_base) ||
        !std::isfinite(rope_scale) ||
        (apply_norm && (!std::isfinite(eps) || eps < 0.0f))) {
      return false;
    }
    const array* qw_ptr = nullptr;
    const array* kw_ptr = nullptr;
    bool precise_f32 = false;
    if (apply_norm) {
      if (!q_w_handle || !k_w_handle) {
        return false;
      }
      qw_ptr = reinterpret_cast<const array*>(q_w_handle);
      kw_ptr = reinterpret_cast<const array*>(k_w_handle);
      if (qw_ptr->ndim() != 1 || kw_ptr->ndim() != 1 ||
          qw_ptr->shape(0) != D || kw_ptr->shape(0) != D) {
        return false;
      }
      if (dt == bfloat16 &&
          qw_ptr->dtype() == float32 && kw_ptr->dtype() == float32) {
        precise_f32 = true;
      } else if (qw_ptr->dtype() != dt || kw_ptr->dtype() != dt) {
        return false;
      }
    }
    auto safe_buf_ptr = [](const array& a) -> const void* {
      return a.data_shared_ptr() ? a.buffer().ptr() : nullptr;
    };
    const void* kc_ptr = safe_buf_ptr(kc);
    const void* vc_ptr = safe_buf_ptr(vc);
    if (kc.id() == vc.id() ||
        kc.id() == qa.id() || kc.id() == ka.id() || kc.id() == va.id() ||
        vc.id() == qa.id() || vc.id() == ka.id() || vc.id() == va.id() ||
        (apply_norm && (kc.id() == qw_ptr->id() || kc.id() == kw_ptr->id() ||
                        vc.id() == qw_ptr->id() || vc.id() == kw_ptr->id()))) {
      return false;
    }
    if (kc_ptr != nullptr &&
        (kc_ptr == vc_ptr || kc_ptr == safe_buf_ptr(qa) ||
         kc_ptr == safe_buf_ptr(ka) || kc_ptr == safe_buf_ptr(va) ||
         (apply_norm && (kc_ptr == safe_buf_ptr(*qw_ptr) ||
                         kc_ptr == safe_buf_ptr(*kw_ptr))))) {
      return false;
    }
    if (vc_ptr != nullptr &&
        (vc_ptr == safe_buf_ptr(qa) || vc_ptr == safe_buf_ptr(ka) ||
         vc_ptr == safe_buf_ptr(va) ||
         (apply_norm && (vc_ptr == safe_buf_ptr(*qw_ptr) ||
                         vc_ptr == safe_buf_ptr(*kw_ptr))))) {
      return false;
    }

    auto stream = default_stream(Device::gpu);
    std::vector<array> inputs;
    if (apply_norm) {
      inputs = {qa, ka, va, *qw_ptr, *kw_ptr, kc, vc};
    } else {
      inputs = {qa, ka, va, kc, vc};
    }
    auto outputs = array::make_arrays(
        {Shape{B, Hq, T, D}, kc.shape(), vc.shape()},
        {dt, dt, dt},
        std::make_shared<QkNormRopeKvStoreCuda>(
            stream, eps, rope_dims, rope_base, rope_scale, offset, rope_offset,
            precise_f32, traditional, apply_norm, q_out_bthd),
        std::move(inputs));
    *out_q = reinterpret_cast<mlx_array*>(new array(std::move(outputs[0])));
    *out_k_cache = reinterpret_cast<mlx_array*>(new array(std::move(outputs[1])));
    *out_v_cache = reinterpret_cast<mlx_array*>(new array(std::move(outputs[2])));
    return true;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "mlx_qk_norm_rope_kv_store_ext_cuda: %s\n", e.what());
    return false;
  } catch (...) {
    std::fprintf(stderr, "mlx_qk_norm_rope_kv_store_ext_cuda: unknown exception\n");
    return false;
  }
#else
  (void)q_handle; (void)k_handle; (void)v_handle;
  (void)q_w_handle; (void)k_w_handle;
  (void)k_cache_handle; (void)v_cache_handle;
  (void)offset; (void)rope_offset; (void)eps;
  (void)rope_base; (void)rope_scale; (void)rope_dims;
  (void)traditional; (void)apply_norm; (void)q_out_bthd;
  return false;
#endif
}

// Tree-RoPE variant of fused CUDA QK-Norm + non-traditional partial RoPE +
// in-place KV cache store. RoPE position for token t is `offset + depths[t]`,
// while KV store still writes at slot `offset + t`.
extern "C" bool mlx_qk_norm_rope_kv_store_tree_cuda(
    mlx_array* q_in,
    mlx_array* k_in,
    mlx_array* v_in,
    mlx_array* q_norm_w,
    mlx_array* k_norm_w,
    mlx_array* k_cache,
    mlx_array* v_cache,
    mlx_array* depths,
    float eps,
    int32_t rope_dims,
    float rope_base,
    float rope_scale,
    int32_t offset,
    mlx_array** out_q,
    mlx_array** out_k_cache,
    mlx_array** out_v_cache) {
  if (out_q) *out_q = nullptr;
  if (out_k_cache) *out_k_cache = nullptr;
  if (out_v_cache) *out_v_cache = nullptr;
#ifdef MLX_NODE_CUDA_ENABLED
  try {
    using namespace mlx::core;
    if (!q_in || !k_in || !v_in || !q_norm_w || !k_norm_w || !k_cache || !v_cache ||
        !depths || !out_q || !out_k_cache || !out_v_cache ||
        default_device() != Device::gpu) {
      return false;
    }
    const auto& qa = *reinterpret_cast<array*>(q_in);
    const auto& ka = *reinterpret_cast<array*>(k_in);
    const auto& va = *reinterpret_cast<array*>(v_in);
    const auto& qw = *reinterpret_cast<array*>(q_norm_w);
    const auto& kw = *reinterpret_cast<array*>(k_norm_w);
    const auto& kc = *reinterpret_cast<array*>(k_cache);
    const auto& vc = *reinterpret_cast<array*>(v_cache);
    const auto& da = *reinterpret_cast<array*>(depths);
    if (qa.dtype() != bfloat16 || ka.dtype() != bfloat16 || va.dtype() != bfloat16 ||
        qw.dtype() != bfloat16 || kw.dtype() != bfloat16 ||
        kc.dtype() != bfloat16 || vc.dtype() != bfloat16 ||
        da.dtype() != int32) {
      return false;
    }
    if (qa.ndim() != 4 || ka.ndim() != 4 || va.ndim() != 4 ||
        qw.ndim() != 1 || kw.ndim() != 1 ||
        kc.ndim() != 4 || vc.ndim() != 4 || da.ndim() != 1) {
      return false;
    }
    const int B = qa.shape(0);
    const int T = qa.shape(1);
    const int Hq = qa.shape(2);
    const int D = qa.shape(3);
    const int Hkv = ka.shape(2);
    const int cap = kc.shape(2);
    if (B < 1 || T < 1 || Hq < 1 || Hkv < 1 || D < 2 || D > 1024 || (D & 1) != 0 ||
        ka.shape() != Shape{B, T, Hkv, D} || va.shape() != Shape{B, T, Hkv, D} ||
        qw.shape() != Shape{D} || kw.shape() != Shape{D} ||
        kc.shape() != Shape{B, Hkv, cap, D} || vc.shape() != Shape{B, Hkv, cap, D} ||
        kc.strides(3) != 1 || vc.strides(3) != 1 ||
        da.shape(0) != T ||
        offset < 0 || int64_t(offset) + T > cap ||
        rope_dims < 0 || rope_dims > D || (rope_dims & 1) != 0 ||
        !(rope_base > 0.0f)) {
      return false;
    }
    auto stream = default_stream(Device::gpu);
    auto outputs = array::make_arrays(
        {Shape{B, Hq, T, D}, kc.shape(), vc.shape()},
        {bfloat16, bfloat16, bfloat16},
        std::make_shared<QkNormRopeKvStoreTreeCuda>(
            stream, eps, rope_dims, rope_base, rope_scale, offset),
        {qa, ka, va, qw, kw, kc, vc, da});
    *out_q = reinterpret_cast<mlx_array*>(new array(std::move(outputs[0])));
    *out_k_cache = reinterpret_cast<mlx_array*>(new array(std::move(outputs[1])));
    *out_v_cache = reinterpret_cast<mlx_array*>(new array(std::move(outputs[2])));
    return true;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "mlx_qk_norm_rope_kv_store_tree_cuda: %s\n", e.what());
    return false;
  }
#else
  (void)q_in; (void)k_in; (void)v_in; (void)q_norm_w; (void)k_norm_w;
  (void)k_cache; (void)v_cache; (void)depths; (void)eps; (void)rope_dims;
  (void)rope_base; (void)rope_scale; (void)offset;
  return false;
#endif
}

// Race-free in-place KV cache row compaction for tree acceptance (keep <= 16).
// Copies cache[b, h, base_offset + accepted_nodes[r], :] ->
// cache[b, h, base_offset + r, :] for both K and V, returning aliased handles.
extern "C" bool mlx_kv_compact_rows_cuda(
    mlx_array* k_cache,
    mlx_array* v_cache,
    int32_t base_offset,
    mlx_array* accepted_nodes,
    mlx_array** out_k,
    mlx_array** out_v) {
  if (out_k) *out_k = nullptr;
  if (out_v) *out_v = nullptr;
#ifdef MLX_NODE_CUDA_ENABLED
  try {
    using namespace mlx::core;
    if (!k_cache || !v_cache || !accepted_nodes || !out_k || !out_v ||
        default_device() != Device::gpu) {
      return false;
    }
    const auto& kc = *reinterpret_cast<array*>(k_cache);
    const auto& vc = *reinterpret_cast<array*>(v_cache);
    const auto& nodes = *reinterpret_cast<array*>(accepted_nodes);
    const int itemsize = static_cast<int>(kc.itemsize());
    if (kc.ndim() != 4 || vc.ndim() != 4 ||
        kc.shape() != vc.shape() || kc.dtype() != vc.dtype() ||
        (itemsize != 1 && itemsize != 2 && itemsize != 4) ||
        nodes.ndim() != 1 || nodes.dtype() != int32) {
      return false;
    }
    const int B = kc.shape(0);
    const int Hkv = kc.shape(1);
    const int cap = kc.shape(2);
    const int D = kc.shape(3);
    const int keep = nodes.shape(0);
    if (B < 1 || Hkv < 1 || D < 1 || keep < 0 || keep > 16 ||
        base_offset < 0 || int64_t(base_offset) + keep > cap) {
      return false;
    }
    auto stream = default_stream(Device::gpu);
    auto outputs = array::make_arrays(
        {kc.shape(), vc.shape()},
        {kc.dtype(), vc.dtype()},
        std::make_shared<KvCompactRowsCuda>(stream, base_offset),
        {kc, vc, nodes});
    *out_k = reinterpret_cast<mlx_array*>(new array(std::move(outputs[0])));
    *out_v = reinterpret_cast<mlx_array*>(new array(std::move(outputs[1])));
    return true;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "mlx_kv_compact_rows_cuda: %s\n", e.what());
    return false;
  }
#else
  (void)k_cache; (void)v_cache; (void)base_offset; (void)accepted_nodes;
  return false;
#endif
}

// Standalone fused CUDA QK-Norm + Non-Traditional (half-split) RoPE, matching
// Metal's `mlx_qk_norm_rope` semantics:
//   q: [B, T, HQ, D], k: [B, T, HK, D] -> out_q: [B, HQ, T, D], out_k: [B, HK, T, D]
//   q_weight / k_weight: [D] plain RMSNorm weights (not 1 + w)
//   offsets: int32 [B] device array (or scalar for B == 1)
//   Supports bfloat16, float16, float32; fast paths for D = 128 and D = 256.
extern "C" bool mlx_qk_norm_rope_cuda(
    mlx_array* q,
    mlx_array* k,
    mlx_array* q_weight,
    mlx_array* k_weight,
    mlx_array* offsets,
    float eps,
    float rope_base,
    float rope_scale,
    int32_t rope_dims,
    mlx_array** out_q,
    mlx_array** out_k) {
  if (out_q) *out_q = nullptr;
  if (out_k) *out_k = nullptr;
#ifdef MLX_NODE_CUDA_ENABLED
  try {
    using namespace mlx::core;
    if (!q || !k || !q_weight || !k_weight || !offsets || !out_q || !out_k ||
        default_device() != Device::gpu) {
      return false;
    }
    const auto& qa = *reinterpret_cast<array*>(q);
    const auto& ka = *reinterpret_cast<array*>(k);
    const auto& qw = *reinterpret_cast<array*>(q_weight);
    const auto& kw = *reinterpret_cast<array*>(k_weight);
    const auto& oa = *reinterpret_cast<array*>(offsets);
    if (qa.ndim() != 4 || ka.ndim() != 4 || qw.ndim() != 1 || kw.ndim() != 1) {
      return false;
    }
    const int B = qa.shape(0);
    const int T = qa.shape(1);
    const int Hq = qa.shape(2);
    const int D = qa.shape(3);
    const int Hk = ka.shape(2);
    const auto dt = qa.dtype();
    const bool valid_offsets =
        oa.dtype() == int32 &&
        ((oa.ndim() == 1 && oa.shape(0) == B) || (oa.ndim() == 0 && B == 1));
    if (B < 1 || B > 65535 || T < 1 || Hq < 1 || Hk < 1 ||
        static_cast<int64_t>(Hq) + Hk > 65535 ||
        D < 2 || D > 4096 || (D & 1) != 0 ||
        ka.shape() != Shape{B, T, Hk, D} ||
        qw.shape(0) != D || kw.shape(0) != D ||
        (dt != bfloat16 && dt != float16 && dt != float32) ||
        ka.dtype() != dt || qw.dtype() != dt || kw.dtype() != dt ||
        !valid_offsets ||
        rope_dims < 0 || rope_dims > D || (rope_dims & 1) != 0 ||
        !(rope_base > 0.0f)) {
      return false;
    }
    auto stream = default_stream(Device::gpu);
    auto outputs = array::make_arrays(
        {Shape{B, Hq, T, D}, Shape{B, Hk, T, D}},
        {dt, dt},
        std::make_shared<QkNormRopeCuda>(stream, eps, rope_base, rope_scale, rope_dims),
        {qa, ka, qw, kw, oa});
    *out_q = reinterpret_cast<mlx_array*>(new array(std::move(outputs[0])));
    *out_k = reinterpret_cast<mlx_array*>(new array(std::move(outputs[1])));
    return true;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "mlx_qk_norm_rope_cuda: %s\n", e.what());
    return false;
  }
#else
  (void)q; (void)k; (void)q_weight; (void)k_weight; (void)offsets;
  (void)eps; (void)rope_base; (void)rope_scale; (void)rope_dims;
  return false;
#endif
}

// Fused CUDA QK-Norm + non-traditional partial RoPE + in-place KV cache store
// with explicit 2D [B, T] or 1D [B] int32 positions and optional FP32 norm weights.
extern "C" bool mlx_qk_norm_rope_kv_store_positions_cuda(
    mlx_array* q_handle,
    mlx_array* k_handle,
    mlx_array* v_handle,
    mlx_array* q_norm_w_handle,
    mlx_array* k_norm_w_handle,
    mlx_array* k_cache_handle,
    mlx_array* v_cache_handle,
    mlx_array* positions_handle,
    int32_t offset,
    float eps,
    int32_t rope_dims,
    float rope_base,
    float rope_scale,
    bool precise_f32,
    mlx_array** out_q,
    mlx_array** out_k_cache,
    mlx_array** out_v_cache) {
  if (out_q) *out_q = nullptr;
  if (out_k_cache) *out_k_cache = nullptr;
  if (out_v_cache) *out_v_cache = nullptr;
#ifdef MLX_NODE_CUDA_ENABLED
  try {
    using namespace mlx::core;
    if (!q_handle || !k_handle || !v_handle || !q_norm_w_handle ||
        !k_norm_w_handle || !k_cache_handle || !v_cache_handle ||
        !positions_handle || !out_q || !out_k_cache || !out_v_cache ||
        default_device() != Device::gpu) {
      return false;
    }
    const auto& qa = *reinterpret_cast<array*>(q_handle);
    const auto& ka = *reinterpret_cast<array*>(k_handle);
    const auto& va = *reinterpret_cast<array*>(v_handle);
    const auto& qw = *reinterpret_cast<array*>(q_norm_w_handle);
    const auto& kw = *reinterpret_cast<array*>(k_norm_w_handle);
    const auto& kc = *reinterpret_cast<array*>(k_cache_handle);
    const auto& vc = *reinterpret_cast<array*>(v_cache_handle);
    const auto& pa = *reinterpret_cast<array*>(positions_handle);
    const auto expected_w_dt = precise_f32 ? float32 : bfloat16;
    if (qa.dtype() != bfloat16 || ka.dtype() != bfloat16 || va.dtype() != bfloat16 ||
        qw.dtype() != expected_w_dt || kw.dtype() != expected_w_dt ||
        kc.dtype() != bfloat16 || vc.dtype() != bfloat16 ||
        pa.dtype() != int32) {
      return false;
    }
    if (qa.ndim() != 4 || ka.ndim() != 4 || va.ndim() != 4 ||
        qw.ndim() != 1 || kw.ndim() != 1 ||
        kc.ndim() != 4 || vc.ndim() != 4) {
      return false;
    }
    const int B = qa.shape(0);
    const int T = qa.shape(1);
    const int Hq = qa.shape(2);
    const int D = qa.shape(3);
    const int Hkv = ka.shape(2);
    const int cap = kc.shape(2);
    const bool valid_positions =
        (pa.ndim() == 2 && pa.shape(0) == B && pa.shape(1) == T) ||
        (pa.ndim() == 1 && pa.shape(0) == B);
    auto cache_strides_ok = [&](const array& c) {
      return c.strides(3) == 1 &&
          (cap <= 1 || c.strides(2) >= D) &&
          (Hkv <= 1 ||
           (c.strides(1) >= static_cast<int64_t>(cap) * D &&
            (cap <= 1 || c.strides(1) / cap >= c.strides(2)))) &&
          (B <= 1 ||
           (c.strides(0) >= static_cast<int64_t>(Hkv) * cap * D &&
            (Hkv <= 1 || c.strides(0) / Hkv >= c.strides(1)) &&
            (Hkv > 1 || cap <= 1 || c.strides(0) / cap >= c.strides(2))));
    };
    if (B < 1 || B > 65535 || T < 1 || Hq < 1 || Hkv < 1 ||
        static_cast<int64_t>(Hq) + Hkv > 65535 ||
        D < 2 || D > 1024 || (D & 1) != 0 ||
        ka.shape() != Shape{B, T, Hkv, D} || va.shape() != Shape{B, T, Hkv, D} ||
        qw.shape() != Shape{D} || kw.shape() != Shape{D} ||
        kc.shape() != Shape{B, Hkv, cap, D} || vc.shape() != Shape{B, Hkv, cap, D} ||
        !valid_positions ||
        offset < 0 || int64_t(offset) + T > cap ||
        !cache_strides_ok(kc) || !cache_strides_ok(vc) ||
        rope_dims < 0 || rope_dims > D || (rope_dims & 1) != 0 ||
        !(rope_base > 0.0f)) {
      return false;
    }
    auto stream = default_stream(Device::gpu);
    auto outputs = array::make_arrays(
        {Shape{B, Hq, T, D}, kc.shape(), vc.shape()},
        {bfloat16, bfloat16, bfloat16},
        std::make_shared<QkNormRopeKvStorePositionsCuda>(
            stream, eps, rope_dims, rope_base, rope_scale, offset, precise_f32),
        {qa, ka, va, qw, kw, kc, vc, pa});
    *out_q = reinterpret_cast<mlx_array*>(new array(std::move(outputs[0])));
    *out_k_cache = reinterpret_cast<mlx_array*>(new array(std::move(outputs[1])));
    *out_v_cache = reinterpret_cast<mlx_array*>(new array(std::move(outputs[2])));
    return true;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "mlx_qk_norm_rope_kv_store_positions_cuda: %s\n", e.what());
    return false;
  } catch (...) {
    std::fprintf(stderr, "mlx_qk_norm_rope_kv_store_positions_cuda: unknown exception\n");
    return false;
  }
#else
  (void)q_handle; (void)k_handle; (void)v_handle; (void)q_norm_w_handle;
  (void)k_norm_w_handle; (void)k_cache_handle; (void)v_cache_handle;
  (void)positions_handle; (void)offset; (void)eps; (void)rope_dims;
  (void)rope_base; (void)rope_scale; (void)precise_f32;
  return false;
#endif
}

// Standalone fused CUDA QK-Norm + non-traditional partial RoPE with explicit
// 2D [B, T] or 1D [B] int32 positions and optional FP32 norm weights.
extern "C" bool mlx_qk_norm_rope_positions_cuda(
    mlx_array* q_handle,
    mlx_array* k_handle,
    mlx_array* q_norm_w_handle,
    mlx_array* k_norm_w_handle,
    mlx_array* positions_handle,
    float eps,
    int32_t rope_dims,
    float rope_base,
    float rope_scale,
    bool precise_f32,
    mlx_array** out_q,
    mlx_array** out_k) {
  if (out_q) *out_q = nullptr;
  if (out_k) *out_k = nullptr;
#ifdef MLX_NODE_CUDA_ENABLED
  try {
    using namespace mlx::core;
    if (!q_handle || !k_handle || !q_norm_w_handle || !k_norm_w_handle ||
        !positions_handle || !out_q || !out_k ||
        default_device() != Device::gpu) {
      return false;
    }
    const auto& qa = *reinterpret_cast<array*>(q_handle);
    const auto& ka = *reinterpret_cast<array*>(k_handle);
    const auto& qw = *reinterpret_cast<array*>(q_norm_w_handle);
    const auto& kw = *reinterpret_cast<array*>(k_norm_w_handle);
    const auto& pa = *reinterpret_cast<array*>(positions_handle);
    if (qa.ndim() != 4 || ka.ndim() != 4 || qw.ndim() != 1 || kw.ndim() != 1) {
      return false;
    }
    const int B = qa.shape(0);
    const int T = qa.shape(1);
    const int Hq = qa.shape(2);
    const int D = qa.shape(3);
    const int Hk = ka.shape(2);
    const auto dt = qa.dtype();
    const auto expected_w_dt = precise_f32 ? float32 : dt;
    const bool valid_positions =
        pa.dtype() == int32 &&
        ((pa.ndim() == 2 && pa.shape(0) == B && pa.shape(1) == T) ||
         (pa.ndim() == 1 && pa.shape(0) == B));
    if (B < 1 || B > 65535 || T < 1 || Hq < 1 || Hk < 1 ||
        static_cast<int64_t>(Hq) + Hk > 65535 ||
        D < 2 || D > 4096 || (D & 1) != 0 ||
        ka.shape() != Shape{B, T, Hk, D} ||
        qw.shape(0) != D || kw.shape(0) != D ||
        (dt != bfloat16 && dt != float16 && dt != float32) ||
        ka.dtype() != dt || qw.dtype() != expected_w_dt ||
        kw.dtype() != expected_w_dt ||
        !valid_positions ||
        rope_dims < 0 || rope_dims > D || (rope_dims & 1) != 0 ||
        !(rope_base > 0.0f)) {
      return false;
    }
    auto stream = default_stream(Device::gpu);
    auto outputs = array::make_arrays(
        {Shape{B, Hq, T, D}, Shape{B, Hk, T, D}},
        {dt, dt},
        std::make_shared<QkNormRopeCuda>(
            stream, eps, rope_base, rope_scale, rope_dims, precise_f32),
        {qa, ka, qw, kw, pa});
    *out_q = reinterpret_cast<mlx_array*>(new array(std::move(outputs[0])));
    *out_k = reinterpret_cast<mlx_array*>(new array(std::move(outputs[1])));
    return true;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "mlx_qk_norm_rope_positions_cuda: %s\n", e.what());
    return false;
  } catch (...) {
    std::fprintf(stderr, "mlx_qk_norm_rope_positions_cuda: unknown exception\n");
    return false;
  }
#else
  (void)q_handle; (void)k_handle; (void)q_norm_w_handle; (void)k_norm_w_handle;
  (void)positions_handle; (void)eps; (void)rope_dims; (void)rope_base;
  (void)rope_scale; (void)precise_f32;
  return false;
#endif
}

namespace mlx_node_internal {

std::optional<std::pair<mlx::core::array, mlx::core::array>>
qk_norm_rope_ext_cuda(
    const mlx::core::array& q,
    const mlx::core::array& k,
    const mlx::core::array* wq_opt,
    const mlx::core::array* wk_opt,
    const mlx::core::array& offsets,
    float eps,
    float base,
    float scale,
    int32_t rope_dims,
    bool traditional,
    bool apply_norm) {
#ifdef MLX_NODE_CUDA_ENABLED
  using namespace mlx::core;
  if (detail::in_grad_tracing()) {
    return std::nullopt;
  }
  if (default_device() != Device::gpu) {
    return std::nullopt;
  }
  if (q.ndim() != 4 || k.ndim() != 4) {
    return std::nullopt;
  }
  const int B = q.shape(0);
  const int T = q.shape(1);
  const int Hq = q.shape(2);
  const int D = q.shape(3);
  const int Hk = k.shape(2);
  const auto dt = q.dtype();
  const bool valid_offsets =
      offsets.dtype() == int32 &&
      ((offsets.ndim() == 1 && offsets.shape(0) == B) ||
       (offsets.ndim() == 0 && B == 1));
  if (B < 1 || B > 65535 || T < 1 || Hq < 1 || Hk < 1 ||
      static_cast<int64_t>(Hq) + Hk > 65535 ||
      D < 2 || D > 4096 || (D & 1) != 0 ||
      k.shape() != Shape{B, T, Hk, D} ||
      (dt != bfloat16 && dt != float16 && dt != float32) ||
      k.dtype() != dt ||
      !valid_offsets ||
      rope_dims < 0 || rope_dims > D || (rope_dims & 1) != 0 ||
      !(base > 0.0f)) {
    return std::nullopt;
  }
  if (apply_norm) {
    if (!wq_opt || !wk_opt ||
        wq_opt->ndim() != 1 || wk_opt->ndim() != 1 ||
        wq_opt->shape(0) != D || wk_opt->shape(0) != D ||
        wq_opt->dtype() != dt || wk_opt->dtype() != dt) {
      return std::nullopt;
    }
  }
  auto stream = default_stream(Device::gpu);
  std::vector<array> inputs;
  if (apply_norm) {
    inputs = {q, k, *wq_opt, *wk_opt, offsets};
  } else {
    inputs = {q, k, offsets};
  }
  auto outputs = array::make_arrays(
      {Shape{B, Hq, T, D}, Shape{B, Hk, T, D}},
      {dt, dt},
      std::make_shared<QkNormRopeCuda>(
          stream, eps, base, scale, rope_dims,
          /*precise_f32=*/false, traditional, apply_norm),
      std::move(inputs));
  return std::make_pair(std::move(outputs[0]), std::move(outputs[1]));
#else
  (void)q; (void)k; (void)wq_opt; (void)wk_opt; (void)offsets;
  (void)eps; (void)base; (void)scale; (void)rope_dims;
  (void)traditional; (void)apply_norm;
  return std::nullopt;
#endif
}

mlx_array* q4k_embedding_lookup_cuda(
    mlx_array* ids_ptr,
    mlx_array* w_ptr,
    mlx_array* scales_ptr,
    mlx_array* biases_ptr,
    bool is_tiled64,
    bool is_uniform,
    int32_t out_dtype,
    int32_t k) {
#ifdef MLX_NODE_CUDA_ENABLED
  try {
    using namespace mlx::core;
    if (detail::in_grad_tracing() || default_device() != Device::gpu) {
      return nullptr;
    }
    if (!ids_ptr || !w_ptr || !biases_ptr || (!is_uniform && !scales_ptr)) {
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
    if (is_tiled64 && (vocab % 64) != 0) {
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

    Shape out_shape = ids.shape();
    out_shape.push_back(k);
    auto out = array(
        std::move(out_shape),
        dt,
        std::make_shared<Q4KEmbeddingLookupCuda>(
            default_stream(Device::gpu), is_tiled64, is_uniform, k, dt),
        {ids, w, scales, biases});
    return reinterpret_cast<mlx_array*>(new array(std::move(out)));
  } catch (const std::exception& e) {
    std::fprintf(stderr, "q4k_embedding_lookup_cuda: %s\n", e.what());
    return nullptr;
  }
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

}  // namespace mlx_node_internal
