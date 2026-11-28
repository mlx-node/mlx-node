// Generic CUDA NVRTC Paged-KV & Paged-Attention custom primitives and C ABI
// bridge for `crates/mlx-sys`.
//
// Compiles cleanly as an empty translation unit when `MLX_NODE_CUDA_ENABLED` is
// not defined (e.g. macOS Metal and CPU-only builds).

#include "mlx_common.h"

#ifdef MLX_NODE_CUDA_ENABLED

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "mlx/backend/cuda/allocator.h"
#include "mlx/backend/cuda/cuda.h"
#include "mlx/backend/cuda/device.h"
#include "mlx/backend/cuda/utils.h"
#include "mlx/primitives.h"
#include "mlx/transforms_impl.h"
#include "mlx_cuda_ops.h"
#include "mlx_paged_ops.h"

namespace {

using namespace mlx::core;
using mlx::core::fast::KvDtype;
using mlx::core::fast::require_known_kv_dtype;

constexpr char kPagedOpsCudaSrc[] =
#include "cuda/paged_ops.cu.inc"
    ;

constexpr int kPagedPartitionSize = 512;
constexpr int kPagedAttnThreads = 256;
constexpr int64_t kVarlenWorkspaceRows = 2048;
constexpr int kPagedPrefillTileRows = 8;
constexpr int kPagedPrefillMaxRows = 2048;
constexpr int kPagedPrefillMaxSplits = 32;
constexpr int kPagedVerifyMaxSplits = 128;
constexpr int kPagedVerifyRows = 8;

inline CUdeviceptr ptr_with_byte_offset(const array& arr, int64_t byte_offset) {
  return reinterpret_cast<CUdeviceptr>(
      static_cast<char*>(gpu_ptr<void>(arr)) + static_cast<size_t>(byte_offset));
}

constexpr int64_t ceil_div_nonnegative_i32(int32_t value, int32_t divisor) {
  const int64_t wide_value = static_cast<int64_t>(value);
  const int64_t wide_divisor = static_cast<int64_t>(divisor);
  return wide_value / wide_divisor + (wide_value % wide_divisor != 0);
}

int x_pack_for(KvDtype kv_dtype) {
  switch (kv_dtype) {
    case KvDtype::Fp16:
    case KvDtype::Bf16:
      return 8;
    case KvDtype::Int8:
      return 16;
  }
  return 8;
}

Dtype io_dtype_for_kv_dtype(KvDtype kv_dtype) {
  switch (kv_dtype) {
    case KvDtype::Fp16:
      return float16;
    case KvDtype::Bf16:
    case KvDtype::Int8:
      return bfloat16;
  }
  return bfloat16;
}

Dtype cache_dtype_for_kv_dtype(KvDtype kv_dtype) {
  switch (kv_dtype) {
    case KvDtype::Fp16:
      return float16;
    case KvDtype::Bf16:
      return bfloat16;
    case KvDtype::Int8:
      return int8;
  }
  return bfloat16;
}

bool is_supported_head_size(int head_size) {
  switch (head_size) {
    case 32:
    case 64:
    case 80:
    case 96:
    case 112:
    case 120:
    case 128:
    case 192:
    case 256:
    case 512:
      return true;
    default:
      return false;
  }
}

bool is_supported_block_size(int block_size) {
  return block_size == 8 || block_size == 16 || block_size == 32;
}

int64_t paged_prefill_workspace_floats(
    int rows, int splits, int num_q_heads, int head_size) {
  const int64_t tiles =
      (static_cast<int64_t>(rows) + kPagedPrefillTileRows - 1) /
      kPagedPrefillTileRows;
  return tiles * static_cast<int64_t>(splits) *
      static_cast<int64_t>(kPagedPrefillTileRows) *
      static_cast<int64_t>(num_q_heads) *
      (static_cast<int64_t>(head_size) + 2);
}

// Safely read small host/device metadata arrays (`seq_lens`, `block_table`,
// `cu_seqlens_q`, `slot_mapping`, `slots`) WITHOUT calling `arr.data<T>()`,
// which would trigger `move_to_unified_memory` with a null stream and
// permanently migrate GPU buffers or ignore uncommitted CommandEncoder nodes.
//
// Fast path: host-resident (`cbuf->device == -1`) arrays that are already
// `Status::available` (all normal `MxArray::from_int32` / `from_int64` host
// metadata) are copied directly with zero GPU sync, preserving CUDA graphs on
// hot decode steps. Any GPU-resident or uncommitted-stream-written buffer
// commits and synchronizes `encoder.stream()` first.
template <typename T>
void read_metadata_host(
    const array& arr, cu::CommandEncoder& encoder, std::vector<T>& out) {
  const size_t n = arr.size();
  out.resize(n);
  if (n == 0) {
    return;
  }
  const auto* cbuf = static_cast<const cu::CudaBuffer*>(arr.buffer().ptr());
  if (cbuf == nullptr || cbuf->data == nullptr) {
    throw std::runtime_error("read_metadata_host: null backing CudaBuffer");
  }
  const char* src = static_cast<const char*>(cbuf->data) + arr.offset();
  if (arr.status() == array::Status::available && cbuf->device == -1) {
    std::memcpy(out.data(), src, n * sizeof(T));
    return;
  }
  encoder.device().make_current();
  encoder.commit();
  if (cbuf->device >= 0) {
    CHECK_CUDA_ERROR(cudaMemcpyAsync(
        out.data(), src, n * sizeof(T), cudaMemcpyDeviceToHost,
        encoder.stream()));
    CHECK_CUDA_ERROR(cudaStreamSynchronize(encoder.stream()));
  } else {
    CHECK_CUDA_ERROR(cudaStreamSynchronize(encoder.stream()));
    std::memcpy(out.data(), src, n * sizeof(T));
  }
}

void validate_paged_attention_plan(
    uint8_t route_hint, uint32_t grouped_stripes) {
  if (grouped_stripes != 0 &&
      (grouped_stripes < 4 ||
       grouped_stripes > (route_hint == 3 ? 1024u : 256u) ||
       (grouped_stripes & (grouped_stripes - 1)) != 0 ||
       (route_hint != 1 && route_hint != 3))) {
    throw std::invalid_argument(
        "paged attention stripes require grouped route and a supported power of two");
  }
  if (route_hint > 3) {
    throw std::invalid_argument(
        "paged_attention_with_route_hint: route_hint must be 0, 1, 2, or 3");
  }
}

void require_row_contiguous(
    const array& arr, const char* op_name, const char* input_name) {
  if (!arr.flags().row_contiguous) {
    std::ostringstream msg;
    msg << "[validator] [" << op_name << "] " << input_name
        << " must be row-contiguous";
    throw std::invalid_argument(msg.str());
  }
}

void require_row_contiguous_head_offset(
    const array& arr, const char* op_name, const char* input_name) {
  require_row_contiguous(arr, op_name, input_name);
  if (arr.offset() == 0) {
    return;
  }
  const int64_t head_bytes = arr.ndim() == 0
      ? 0
      : static_cast<int64_t>(arr.shape(-1)) *
          static_cast<int64_t>(arr.itemsize());
  if (head_bytes == 0 || arr.offset() % head_bytes != 0) {
    std::ostringstream msg;
    msg << "[validator] [" << op_name << "] " << input_name
        << " offset must be a multiple of one head (" << head_bytes
        << " bytes); got offset " << arr.offset();
    throw std::invalid_argument(msg.str());
  }
}

void require_row_contiguous_zero_offset(
    const array& arr, const char* op_name, const char* input_name) {
  require_row_contiguous(arr, op_name, input_name);
  if (arr.offset() != 0) {
    std::ostringstream msg;
    msg << "[validator] [" << op_name << "] " << input_name
        << " must have offset 0; got offset " << arr.offset();
    throw std::invalid_argument(msg.str());
  }
}

void validate_kv_scales(
    const array& k_pool,
    const array& k_scale,
    const array& v_scale,
    int num_kv_heads,
    int block_size,
    int head_size,
    KvDtype kv_dtype,
    bool read,
    const char* op_name) {
  if (k_scale.dtype() != float32 || v_scale.dtype() != float32) {
    std::ostringstream msg;
    msg << "[validator] [" << op_name << "] k_scale / v_scale must be float32";
    throw std::invalid_argument(msg.str());
  }
  if (kv_dtype != KvDtype::Int8) {
    if (k_scale.size() != 1 || v_scale.size() != 1) {
      std::ostringstream msg;
      msg << "[validator] [" << op_name
          << "] k_scale / v_scale must be 1-element arrays";
      throw std::invalid_argument(msg.str());
    }
    return;
  }
  const Shape expected{
      k_pool.ndim() > 0 ? k_pool.shape(0) : 0, num_kv_heads, block_size};
  if (k_scale.shape() != expected || v_scale.shape() != expected) {
    std::ostringstream msg;
    msg << "[validator] [" << op_name
        << "] int8 k_scale / v_scale must be float32 [num_blocks, "
        << "num_kv_heads, block_size] = [" << expected[0] << ", "
        << expected[1] << ", " << expected[2] << "]";
    throw std::invalid_argument(msg.str());
  }
  if (head_size != 128 && head_size != 256) {
    std::ostringstream msg;
    msg << "[validator] [" << op_name << "] int8 paged pools have head_size "
        << "128 or 256 only; got " << head_size;
    throw std::invalid_argument(msg.str());
  }
  if (read && block_size != 16 && block_size != 32) {
    std::ostringstream msg;
    msg << "[validator] [" << op_name << "] int8 paged reads have block_size "
        << "16 or 32 only; got " << block_size;
    throw std::invalid_argument(msg.str());
  }
}

void validate_score_scales(
    const array& score_scales,
    int rows,
    int num_q_heads,
    KvDtype kv_dtype,
    const char* op_name) {
  require_row_contiguous_zero_offset(score_scales, op_name, "score_scales");
  if (kv_dtype != KvDtype::Int8 || score_scales.dtype() != float32 ||
      score_scales.shape() != Shape{rows, num_q_heads}) {
    std::ostringstream msg;
    msg << "[validator] [" << op_name
        << "] score_scales must be float32 [query rows, query heads] over INT8 pages";
    throw std::invalid_argument(msg.str());
  }
}

void validate_keys_token_major_read_pools(
    const array& q,
    const array& k_pool,
    const array& v_pool,
    int block_size,
    int num_kv_heads,
    int head_size,
    KvDtype kv_dtype,
    const char* op_name) {
  if (kv_dtype != KvDtype::Int8 || block_size != 32 || q.dtype() != bfloat16 ||
      (head_size != 128 && head_size != 256)) {
    std::ostringstream msg;
    msg << "[validator] [" << op_name
        << "] keys-token-major read requires int8, block_size 32, bf16 queries, "
        << "and head_size 128 or 256; got kv_dtype "
        << static_cast<int>(kv_dtype) << ", block_size " << block_size
        << ", head_size " << head_size;
    throw std::invalid_argument(msg.str());
  }
  const Shape keys{k_pool.shape(0), num_kv_heads, block_size, head_size};
  const Shape values{k_pool.shape(0), num_kv_heads, head_size, block_size};
  if (k_pool.shape() != keys || v_pool.shape() != values) {
    std::ostringstream msg;
    msg << "[validator] [" << op_name << "] keys-token-major page needs K "
        << "[num_blocks, " << num_kv_heads << ", " << block_size << ", "
        << head_size << "] and V [num_blocks, " << num_kv_heads << ", "
        << head_size << ", " << block_size << "]";
    throw std::invalid_argument(msg.str());
  }
}

void validate_paged_kv_write_inputs(
    const array& k_pool,
    const array& v_pool,
    const array& new_k,
    const array& new_v,
    const array& slot_mapping,
    const array& k_scale,
    const array& v_scale,
    int block_size,
    int num_kv_heads,
    int head_size,
    int x_pack,
    KvDtype kv_dtype,
    bool values_token_major,
    const char* op_name) {
  require_row_contiguous_zero_offset(k_pool, op_name, "k_pool");
  require_row_contiguous_zero_offset(v_pool, op_name, "v_pool");
  require_row_contiguous(new_k, op_name, "new_k");
  require_row_contiguous(new_v, op_name, "new_v");
  require_row_contiguous_zero_offset(slot_mapping, op_name, "slot_mapping");
  require_row_contiguous_zero_offset(k_scale, op_name, "k_scale");
  require_row_contiguous_zero_offset(v_scale, op_name, "v_scale");

  if (num_kv_heads <= 0 || num_kv_heads > 65535) {
    std::ostringstream msg;
    msg << "[validator] [" << op_name << "] num_kv_heads (" << num_kv_heads
        << ") must be in 1..65535";
    throw std::invalid_argument(msg.str());
  }
  if (head_size <= 0) {
    std::ostringstream msg;
    msg << "[validator] [" << op_name << "] head_size (" << head_size
        << ") must be > 0";
    throw std::invalid_argument(msg.str());
  }
  if (block_size <= 0) {
    std::ostringstream msg;
    msg << "[validator] [" << op_name << "] block_size (" << block_size
        << ") must be > 0";
    throw std::invalid_argument(msg.str());
  }
  if (x_pack <= 0 || head_size % x_pack != 0) {
    std::ostringstream msg;
    msg << "[validator] [" << op_name << "] x_pack (" << x_pack
        << ") must be positive and divide head_size (" << head_size << ")";
    throw std::invalid_argument(msg.str());
  }

  const bool keys_token_major = !values_token_major && k_pool.ndim() == 4;
  const int x_pack_expected = (values_token_major || keys_token_major)
      ? head_size
      : x_pack_for(kv_dtype);
  if (x_pack != x_pack_expected) {
    std::ostringstream msg;
    msg << "[validator] [" << op_name << "] x_pack (" << x_pack
        << ") disagrees with expected x_pack (" << x_pack_expected
        << ") for kv_dtype " << static_cast<int>(kv_dtype);
    throw std::invalid_argument(msg.str());
  }

  const auto expected_cache_dtype = cache_dtype_for_kv_dtype(kv_dtype);
  if (k_pool.dtype() != expected_cache_dtype ||
      v_pool.dtype() != expected_cache_dtype) {
    std::ostringstream msg;
    msg << "[validator] [" << op_name
        << "] k_pool / v_pool dtype disagrees with expected cache dtype "
        << expected_cache_dtype;
    throw std::invalid_argument(msg.str());
  }
  const auto expected_io_dtype = io_dtype_for_kv_dtype(kv_dtype);
  if (new_k.dtype() != expected_io_dtype ||
      new_v.dtype() != expected_io_dtype) {
    std::ostringstream msg;
    msg << "[validator] [" << op_name
        << "] new_k / new_v dtype disagrees with expected io dtype "
        << expected_io_dtype;
    throw std::invalid_argument(msg.str());
  }

  validate_kv_scales(
      k_pool, k_scale, v_scale, num_kv_heads, block_size, head_size, kv_dtype,
      /*read=*/false, op_name);

  if (values_token_major) {
    const Shape page{
        k_pool.ndim() > 0 ? k_pool.shape(0) : 0, num_kv_heads, block_size,
        head_size};
    if (k_pool.shape() != page || v_pool.shape() != page) {
      std::ostringstream msg;
      msg << "[validator] [" << op_name << "] token-major page needs K and V "
          << "[num_blocks, " << num_kv_heads << ", " << block_size << ", "
          << head_size << "]";
      throw std::invalid_argument(msg.str());
    }
  } else if (keys_token_major) {
    if (kv_dtype != KvDtype::Int8 || block_size != 32) {
      std::ostringstream msg;
      msg << "[validator] [" << op_name
          << "] keys-token-major page requires int8 and block_size 32; got "
          << "kv_dtype " << static_cast<int>(kv_dtype) << ", block_size "
          << block_size;
      throw std::invalid_argument(msg.str());
    }
    const Shape keys{k_pool.shape(0), num_kv_heads, block_size, head_size};
    const Shape values{k_pool.shape(0), num_kv_heads, head_size, block_size};
    if (k_pool.shape() != keys || v_pool.shape() != values) {
      std::ostringstream msg;
      msg << "[validator] [" << op_name << "] keys-token-major page needs K "
          << "[num_blocks, " << num_kv_heads << ", " << block_size << ", "
          << head_size << "] and V [num_blocks, " << num_kv_heads << ", "
          << head_size << ", " << block_size << "]";
      throw std::invalid_argument(msg.str());
    }
  } else {
    if (k_pool.ndim() != 5 || v_pool.ndim() != 4) {
      std::ostringstream msg;
      msg << "[validator] [" << op_name
          << "] vLLM pools must have k_pool rank 5 and v_pool rank 4";
      throw std::invalid_argument(msg.str());
    }
    if (k_pool.shape(1) != num_kv_heads ||
        k_pool.shape(2) != head_size / x_pack ||
        k_pool.shape(3) != block_size || k_pool.shape(4) != x_pack ||
        v_pool.shape(1) != num_kv_heads || v_pool.shape(2) != head_size ||
        v_pool.shape(3) != block_size) {
      std::ostringstream msg;
      msg << "[validator] [" << op_name << "] vLLM pool shape mismatch";
      throw std::invalid_argument(msg.str());
    }
  }
  if (k_pool.shape(0) != v_pool.shape(0)) {
    std::ostringstream msg;
    msg << "[validator] [" << op_name << "] k_pool num_blocks ("
        << k_pool.shape(0) << ") disagrees with v_pool num_blocks ("
        << v_pool.shape(0) << ")";
    throw std::invalid_argument(msg.str());
  }

  if (new_k.ndim() != 3 || new_v.ndim() != 3) {
    std::ostringstream msg;
    msg << "[validator] [" << op_name
        << "] new_k and new_v must be rank 3 [num_tokens, num_kv_heads, head_size]";
    throw std::invalid_argument(msg.str());
  }
  if (new_k.shape(1) != num_kv_heads || new_v.shape(1) != num_kv_heads ||
      new_k.shape(2) != head_size || new_v.shape(2) != head_size ||
      new_k.shape(0) != new_v.shape(0)) {
    std::ostringstream msg;
    msg << "[validator] [" << op_name << "] new_k / new_v shape mismatch";
    throw std::invalid_argument(msg.str());
  }

  if (slot_mapping.ndim() != 1 || slot_mapping.dtype() != int64 ||
      slot_mapping.shape(0) != new_k.shape(0)) {
    std::ostringstream msg;
    msg << "[validator] [" << op_name
        << "] slot_mapping must be rank 1 int64 [num_tokens]";
    throw std::invalid_argument(msg.str());
  }
}

void validate_paged_attention_common(
    const array& q,
    const array& k_pool,
    const array& v_pool,
    const array& block_table,
    const array& seq_lens,
    const array& k_scale,
    const array& v_scale,
    int block_size,
    int num_q_heads,
    int num_kv_heads,
    int head_size,
    int sliding_window,
    KvDtype kv_dtype,
    bool is_varlen,
    const char* op_name) {
  require_row_contiguous_head_offset(q, op_name, "q");
  require_row_contiguous_zero_offset(k_pool, op_name, "k_pool");
  require_row_contiguous_zero_offset(v_pool, op_name, "v_pool");
  require_row_contiguous_zero_offset(block_table, op_name, "block_table");
  require_row_contiguous_zero_offset(seq_lens, op_name, "seq_lens");
  require_row_contiguous_zero_offset(k_scale, op_name, "k_scale");
  require_row_contiguous_zero_offset(v_scale, op_name, "v_scale");

  if (sliding_window < 0) {
    std::ostringstream msg;
    msg << "[validator] [" << op_name << "] sliding_window (" << sliding_window
        << ") must be >= 0";
    throw std::invalid_argument(msg.str());
  }
  if (num_kv_heads <= 0 || num_q_heads <= 0 || num_q_heads > 65535 ||
      num_q_heads % num_kv_heads != 0) {
    std::ostringstream msg;
    msg << "[validator] [" << op_name << "] invalid head counts: num_q_heads="
        << num_q_heads << ", num_kv_heads=" << num_kv_heads;
    throw std::invalid_argument(msg.str());
  }
  if (!is_supported_block_size(block_size)) {
    std::ostringstream msg;
    msg << "[validator] [" << op_name << "] block_size (" << block_size
        << ") must be 8, 16, or 32";
    throw std::invalid_argument(msg.str());
  }
  if (!is_supported_head_size(head_size)) {
    std::ostringstream msg;
    msg << "[validator] [" << op_name << "] unsupported head_size ("
        << head_size << ")";
    throw std::invalid_argument(msg.str());
  }

  const int x_pack_expected = x_pack_for(kv_dtype);
  if (head_size % x_pack_expected != 0) {
    std::ostringstream msg;
    msg << "[validator] [" << op_name << "] head_size (" << head_size
        << ") must be divisible by x_pack (" << x_pack_expected << ")";
    throw std::invalid_argument(msg.str());
  }

  validate_kv_scales(
      k_pool, k_scale, v_scale, num_kv_heads, block_size, head_size, kv_dtype,
      /*read=*/true, op_name);

  if (q.ndim() != 3 || q.shape(1) != num_q_heads || q.shape(2) != head_size) {
    std::ostringstream msg;
    msg << "[validator] [" << op_name
        << "] q must be rank 3 [rows, num_q_heads, head_size]";
    throw std::invalid_argument(msg.str());
  }
  const auto expected_io_dtype = io_dtype_for_kv_dtype(kv_dtype);
  const auto expected_cache_dtype = cache_dtype_for_kv_dtype(kv_dtype);
  if (q.dtype() != expected_io_dtype ||
      k_pool.dtype() != expected_cache_dtype ||
      v_pool.dtype() != expected_cache_dtype) {
    std::ostringstream msg;
    msg << "[validator] [" << op_name
        << "] q/k_pool/v_pool dtype mismatch for kv_dtype "
        << static_cast<int>(kv_dtype);
    throw std::invalid_argument(msg.str());
  }

  const bool keys_token_major = k_pool.ndim() == 4;
  if (keys_token_major) {
    validate_keys_token_major_read_pools(
        q, k_pool, v_pool, block_size, num_kv_heads, head_size, kv_dtype,
        op_name);
  } else {
    if (k_pool.ndim() != 5 || v_pool.ndim() != 4) {
      std::ostringstream msg;
      msg << "[validator] [" << op_name
          << "] k_pool must be rank 5 (or rank 4 INT8 KTM) and v_pool rank 4";
      throw std::invalid_argument(msg.str());
    }
    if (k_pool.shape(0) != v_pool.shape(0) ||
        k_pool.shape(1) != num_kv_heads || v_pool.shape(1) != num_kv_heads ||
        k_pool.shape(2) != head_size / x_pack_expected ||
        k_pool.shape(3) != block_size || k_pool.shape(4) != x_pack_expected ||
        v_pool.shape(2) != head_size || v_pool.shape(3) != block_size) {
      std::ostringstream msg;
      msg << "[validator] [" << op_name << "] pool plane shape mismatch";
      throw std::invalid_argument(msg.str());
    }
  }
  if (k_pool.shape(0) != v_pool.shape(0)) {
    std::ostringstream msg;
    msg << "[validator] [" << op_name << "] k_pool/v_pool num_blocks mismatch";
    throw std::invalid_argument(msg.str());
  }

  if (block_table.ndim() != 2 || block_table.dtype() != int32) {
    std::ostringstream msg;
    msg << "[validator] [" << op_name
        << "] block_table must be rank 2 int32 [num_seqs, max_blocks_per_seq]";
    throw std::invalid_argument(msg.str());
  }
  if (seq_lens.ndim() != 1 || seq_lens.dtype() != int32) {
    std::ostringstream msg;
    msg << "[validator] [" << op_name
        << "] seq_lens must be rank 1 int32 [num_seqs]";
    throw std::invalid_argument(msg.str());
  }
  if (is_varlen) {
    if (block_table.shape(0) != seq_lens.shape(0)) {
      std::ostringstream msg;
      msg << "[validator] [" << op_name
          << "] block_table.shape(0) != seq_lens.shape(0)";
      throw std::invalid_argument(msg.str());
    }
  } else {
    if (block_table.shape(0) != q.shape(0) || seq_lens.shape(0) != q.shape(0)) {
      std::ostringstream msg;
      msg << "[validator] [" << op_name
          << "] block_table / seq_lens leading dim disagrees with q.shape(0)";
      throw std::invalid_argument(msg.str());
    }
  }
}

void validate_paged_attention_varlen_inputs(
    const array& q,
    const array& k_pool,
    const array& v_pool,
    const array& block_table,
    const array& seq_lens,
    const array& cu_seqlens_q,
    const array& k_scale,
    const array& v_scale,
    int block_size,
    int num_q_heads,
    int num_kv_heads,
    int head_size,
    int sliding_window,
    KvDtype kv_dtype,
    const char* op_name) {
  require_row_contiguous_zero_offset(cu_seqlens_q, op_name, "cu_seqlens_q");
  validate_paged_attention_common(
      q, k_pool, v_pool, block_table, seq_lens, k_scale, v_scale, block_size,
      num_q_heads, num_kv_heads, head_size, sliding_window, kv_dtype,
      /*is_varlen=*/true, op_name);
  if (cu_seqlens_q.ndim() != 1 || cu_seqlens_q.dtype() != int32 ||
      cu_seqlens_q.shape(0) != seq_lens.shape(0) + 1) {
    std::ostringstream msg;
    msg << "[validator] [" << op_name
        << "] cu_seqlens_q must be rank 1 int32 [num_seqs + 1]";
    throw std::invalid_argument(msg.str());
  }
}

void validate_paged_prefill_inputs(
    const array& q,
    const array& k_pool,
    const array& v_pool,
    const array& k_scale,
    const array& v_scale,
    const array& block_table,
    const array& workspace,
    int committed_tokens,
    int rows,
    int splits,
    int max_splits,
    int block_size,
    int num_q_heads,
    int num_kv_heads,
    int head_size,
    KvDtype kv_dtype,
    bool int8_queries,
    float scale,
    const char* op_name) {
  require_row_contiguous_head_offset(q, op_name, "q");
  require_row_contiguous_zero_offset(k_pool, op_name, "k_pool");
  require_row_contiguous_zero_offset(v_pool, op_name, "v_pool");
  require_row_contiguous_zero_offset(k_scale, op_name, "k_scale");
  require_row_contiguous_zero_offset(v_scale, op_name, "v_scale");
  require_row_contiguous_zero_offset(block_table, op_name, "block_table");
  require_row_contiguous_zero_offset(workspace, op_name, "workspace");

  if (kv_dtype != KvDtype::Bf16 && kv_dtype != KvDtype::Int8) {
    std::ostringstream msg;
    msg << "[validator] [" << op_name << "] kv_dtype must be bf16 or int8";
    throw std::invalid_argument(msg.str());
  }
  if (int8_queries && kv_dtype != KvDtype::Int8) {
    std::ostringstream msg;
    msg << "[validator] [" << op_name << "] int8_queries requires int8 pages";
    throw std::invalid_argument(msg.str());
  }
  if (num_kv_heads <= 0 || num_q_heads <= 0 || num_q_heads > 65535 ||
      num_q_heads % num_kv_heads != 0) {
    std::ostringstream msg;
    msg << "[validator] [" << op_name << "] invalid head counts";
    throw std::invalid_argument(msg.str());
  }
  if (!is_supported_head_size(head_size)) {
    std::ostringstream msg;
    msg << "[validator] [" << op_name << "] unsupported head_size "
        << head_size;
    throw std::invalid_argument(msg.str());
  }
  if (block_size != 16 && block_size != 32) {
    std::ostringstream msg;
    msg << "[validator] [" << op_name << "] block_size must be 16 or 32; got "
        << block_size;
    throw std::invalid_argument(msg.str());
  }
  if (max_splits != kPagedPrefillMaxSplits &&
      max_splits != kPagedVerifyMaxSplits) {
    std::ostringstream msg;
    msg << "[validator] [" << op_name
        << "] max_splits must be 32 (prefill) or 128 (verify)";
    throw std::invalid_argument(msg.str());
  }
  const int max_rows = (max_splits == kPagedVerifyMaxSplits)
      ? kPagedVerifyRows
      : kPagedPrefillMaxRows;
  if (rows <= 0 || rows > max_rows) {
    std::ostringstream msg;
    msg << "[validator] [" << op_name << "] rows (" << rows
        << ") must be in 1.." << max_rows;
    throw std::invalid_argument(msg.str());
  }
  if (splits <= 0 || splits > max_splits) {
    std::ostringstream msg;
    msg << "[validator] [" << op_name << "] splits (" << splits
        << ") must be in 1.." << max_splits;
    throw std::invalid_argument(msg.str());
  }
  if (committed_tokens < 0) {
    std::ostringstream msg;
    msg << "[validator] [" << op_name << "] committed_tokens must be >= 0";
    throw std::invalid_argument(msg.str());
  }
  if (std::abs(scale * std::sqrt(static_cast<float>(head_size)) - 1.0f) >
      1e-6f) {
    std::ostringstream msg;
    msg << "[validator] [" << op_name << "] scale must be 1/sqrt(head_size)";
    throw std::invalid_argument(msg.str());
  }
  if (q.ndim() != 3 || q.dtype() != bfloat16 || q.shape(0) != rows ||
      q.shape(1) != num_q_heads || q.shape(2) != head_size) {
    std::ostringstream msg;
    msg << "[validator] [" << op_name
        << "] q must be bf16 [rows, num_q_heads, head_size]";
    throw std::invalid_argument(msg.str());
  }

  const int x = x_pack_for(kv_dtype);
  const auto cache_dtype = cache_dtype_for_kv_dtype(kv_dtype);
  if (k_pool.dtype() != cache_dtype || v_pool.dtype() != cache_dtype) {
    std::ostringstream msg;
    msg << "[validator] [" << op_name
        << "] k_pool / v_pool dtype must match kv_dtype";
    throw std::invalid_argument(msg.str());
  }
  const bool keys_token_major = k_pool.ndim() == 4;
  if ((!keys_token_major && k_pool.ndim() != 5) || v_pool.ndim() != 4) {
    std::ostringstream msg;
    msg << "[validator] [" << op_name
        << "] k_pool must be rank 5 (or rank 4 KTM) and v_pool rank 4";
    throw std::invalid_argument(msg.str());
  }
  const int num_blocks = k_pool.shape(0);
  if (keys_token_major) {
    validate_keys_token_major_read_pools(
        q, k_pool, v_pool, block_size, num_kv_heads, head_size, kv_dtype,
        op_name);
  } else if (
      k_pool.shape() !=
          Shape{num_blocks, num_kv_heads, head_size / x, block_size, x} ||
      v_pool.shape() !=
          Shape{num_blocks, num_kv_heads, head_size, block_size}) {
    std::ostringstream msg;
    msg << "[validator] [" << op_name << "] vLLM pool plane shape mismatch";
    throw std::invalid_argument(msg.str());
  }

  validate_kv_scales(
      k_pool, k_scale, v_scale, num_kv_heads, block_size, head_size, kv_dtype,
      /*read=*/true, op_name);

  if (block_table.dtype() != int32 ||
      !(block_table.ndim() == 1 ||
        (block_table.ndim() == 2 && block_table.shape(0) == 1))) {
    std::ostringstream msg;
    msg << "[validator] [" << op_name
        << "] block_table must be int32 [table_entries] or [1, table_entries]";
    throw std::invalid_argument(msg.str());
  }
  const int64_t needed =
      (static_cast<int64_t>(committed_tokens) + rows + block_size - 1) /
      block_size;
  if (static_cast<int64_t>(block_table.size()) < needed) {
    std::ostringstream msg;
    msg << "[validator] [" << op_name << "] block_table holds "
        << block_table.size() << " entries; need at least " << needed;
    throw std::invalid_argument(msg.str());
  }
  const int64_t min_ws =
      paged_prefill_workspace_floats(rows, splits, num_q_heads, head_size);
  if (workspace.dtype() != float32 ||
      static_cast<int64_t>(workspace.size()) < min_ws) {
    std::ostringstream msg;
    msg << "[validator] [" << op_name
        << "] workspace must be float32 of at least " << min_ws << " elements";
    throw std::invalid_argument(msg.str());
  }
}

void validate_paged_query_codes_inputs(
    const array& q,
    const array& positions,
    int num_q_heads,
    int head_size,
    const char* op_name) {
  require_row_contiguous_zero_offset(q, op_name, "q");
  require_row_contiguous_zero_offset(positions, op_name, "positions");
  if (q.ndim() != 3 || q.dtype() != bfloat16 || q.shape(0) <= 0 ||
      q.shape(1) != num_q_heads || q.shape(2) != head_size ||
      (head_size != 128 && head_size != 256) || num_q_heads <= 0) {
    std::ostringstream msg;
    msg << "[validator] [" << op_name
        << "] q must be bf16 [rows > 0, num_q_heads, 128 or 256]";
    throw std::invalid_argument(msg.str());
  }
  if (positions.ndim() != 1 || positions.dtype() != int32 ||
      positions.shape(0) != q.shape(0)) {
    std::ostringstream msg;
    msg << "[validator] [" << op_name << "] positions must be int32 [rows]";
    throw std::invalid_argument(msg.str());
  }
}

// Shared dispatcher for `PagedAttentionCuda` and `PagedAttentionVarlenCuda`.
void dispatch_paged_attention_cuda(
    cu::CommandEncoder& encoder,
    array& out,
    const array& q,
    const array& k_pool,
    const array& v_pool,
    const array& block_table,
    const array& seq_lens,
    const array* cu_seqlens_q,
    const array& k_scale,
    const array& v_scale,
    const array* score_scales,
    int num_seqs,
    int num_rows,
    int num_q_heads,
    int num_kv_heads,
    int head_size,
    int block_size,
    int max_context_len,
    int max_blocks_per_seq,
    float scale,
    float softcap,
    int sliding_window,
    KvDtype kv_dtype) {
  const bool is_varlen = (cu_seqlens_q != nullptr);
  const bool keys_token_major = (k_pool.ndim() == 4);
  const int cache_mode = (kv_dtype == KvDtype::Fp16)
      ? 0
      : (kv_dtype == KvDtype::Bf16 ? 1 : (keys_token_major ? 3 : 2));
  const int out_mode =
      (kv_dtype == KvDtype::Fp16) ? 0 : (kv_dtype == KvDtype::Bf16 ? 1 : 2);
  const float softcapping = (softcap == 0.0f) ? 1.0f : softcap;
  const bool use_v2 = max_context_len > kPagedPartitionSize;

  static constexpr const char* kStage1Entries[4][2][2] = {
      {
          {"mlx_paged_attention_cuda<0,false,false>",
           "mlx_paged_attention_cuda<0,false,true>"},
          {"mlx_paged_attention_cuda<0,true,false>",
           "mlx_paged_attention_cuda<0,true,true>"},
      },
      {
          {"mlx_paged_attention_cuda<1,false,false>",
           "mlx_paged_attention_cuda<1,false,true>"},
          {"mlx_paged_attention_cuda<1,true,false>",
           "mlx_paged_attention_cuda<1,true,true>"},
      },
      {
          {"mlx_paged_attention_cuda<2,false,false>",
           "mlx_paged_attention_cuda<2,false,true>"},
          {"mlx_paged_attention_cuda<2,true,false>",
           "mlx_paged_attention_cuda<2,true,true>"},
      },
      {
          {"mlx_paged_attention_cuda<3,false,false>",
           "mlx_paged_attention_cuda<3,false,true>"},
          {"mlx_paged_attention_cuda<3,true,false>",
           "mlx_paged_attention_cuda<3,true,true>"},
      },
  };
  static constexpr const char* kReduceEntries[3][2] = {
      {"mlx_paged_attention_v2_reduce_cuda<0,false>",
       "mlx_paged_attention_v2_reduce_cuda<0,true>"},
      {"mlx_paged_attention_v2_reduce_cuda<1,false>",
       "mlx_paged_attention_v2_reduce_cuda<1,true>"},
      {"mlx_paged_attention_v2_reduce_cuda<2,false>",
       "mlx_paged_attention_v2_reduce_cuda<2,true>"},
  };

  if (!use_v2) {
    encoder.set_input_array(q);
    encoder.set_input_array(k_pool);
    encoder.set_input_array(v_pool);
    encoder.set_input_array(k_scale);
    encoder.set_input_array(v_scale);
    encoder.set_input_array(block_table);
    encoder.set_input_array(seq_lens);
    if (is_varlen) {
      encoder.set_input_array(*cu_seqlens_q);
    }
    if (score_scales != nullptr) {
      encoder.set_input_array(*score_scales);
    }
    encoder.set_output_array(out);

    auto kernel = cu::jit_kernel(
        encoder.device(), kPagedOpsCudaSrc,
        kStage1Entries[cache_mode][is_varlen ? 1 : 0][0]);
    cu::KernelArgs args;
    args.append<CUdeviceptr>(0);
    args.append<CUdeviceptr>(0);
    args.append<CUdeviceptr>(0);
    args.append(out);
    args.append(q);
    args.append(k_pool);
    args.append(v_pool);
    args.append(k_scale);
    args.append(v_scale);
    args.append(block_table);
    args.append(seq_lens);
    if (is_varlen) {
      args.append(*cu_seqlens_q);
    } else {
      args.append<CUdeviceptr>(0);
    }
    if (score_scales != nullptr) {
      args.append(*score_scales);
    } else {
      args.append<CUdeviceptr>(0);
    }
    args.append<int32_t>(num_seqs);
    args.append<int32_t>(num_q_heads);
    args.append<int32_t>(num_kv_heads);
    args.append<int32_t>(head_size);
    args.append<int32_t>(block_size);
    args.append<int32_t>(max_blocks_per_seq);
    args.append<int32_t>(1);
    args.append<int32_t>(sliding_window);
    args.append<float>(scale);
    args.append<float>(softcapping);

    encoder.add_kernel_node_raw(
        kernel, dim3(num_rows, num_q_heads, 1), dim3(kPagedAttnThreads, 1, 1),
        {}, 0, args.args());
    return;
  }

  const int max_num_partitions =
      (max_context_len + kPagedPartitionSize - 1) / kPagedPartitionSize;
  if (max_num_partitions > 65535) {
    throw std::runtime_error(
        "PagedAttentionCuda: max_num_partitions exceeds CUDA grid.z limit (65535)");
  }

  // Tile single-sequence varlen V2 queries so scratch buffers stay bounded at
  // <= kVarlenWorkspaceRows row-partitions even at 1M+ context (mirroring Metal).
  const bool can_tile = is_varlen && (num_seqs == 1);
  const int tile_rows = can_tile
      ? static_cast<int>(std::clamp<int64_t>(
            kVarlenWorkspaceRows / static_cast<int64_t>(max_num_partitions),
            1,
            num_rows))
      : num_rows;
  const int num_tiles = (num_rows + tile_rows - 1) / tile_rows;
  const bool tiled = can_tile && (num_tiles > 1);

  const int64_t exp_sums_elems = static_cast<int64_t>(tile_rows) *
      static_cast<int64_t>(num_q_heads) *
      static_cast<int64_t>(max_num_partitions);
  const int64_t tmp_out_elems =
      exp_sums_elems * static_cast<int64_t>(head_size);
  if (exp_sums_elems > std::numeric_limits<int>::max() ||
      tmp_out_elems > std::numeric_limits<int>::max()) {
    throw std::runtime_error(
        "PagedAttentionCuda: V2 workspace size exceeds INT_MAX");
  }

  array exp_sums(Shape{static_cast<int>(exp_sums_elems)}, float32, nullptr, {});
  exp_sums.set_data(cu::malloc_async(exp_sums.nbytes(), encoder));
  encoder.add_temporary(exp_sums);

  array max_logits(
      Shape{static_cast<int>(exp_sums_elems)}, float32, nullptr, {});
  max_logits.set_data(cu::malloc_async(max_logits.nbytes(), encoder));
  encoder.add_temporary(max_logits);

  array tmp_out(Shape{static_cast<int>(tmp_out_elems)}, float32, nullptr, {});
  tmp_out.set_data(cu::malloc_async(tmp_out.nbytes(), encoder));
  encoder.add_temporary(tmp_out);

  std::optional<array> tile_meta;
  if (tiled) {
    std::vector<int32_t> host_meta(static_cast<size_t>(num_tiles) * 3u);
    for (int t = 0; t < num_tiles; ++t) {
      const int first = t * tile_rows;
      const int end = std::min(num_rows, first + tile_rows);
      host_meta[static_cast<size_t>(t) * 3u + 0u] =
          max_context_len - (num_rows - end);
      host_meta[static_cast<size_t>(t) * 3u + 1u] = 0;
      host_meta[static_cast<size_t>(t) * 3u + 2u] = end - first;
    }
    tile_meta.emplace(host_meta.data(), Shape{3 * num_tiles}, int32);
    encoder.add_temporary(*tile_meta);
  }

  auto stage1_kernel = cu::jit_kernel(
      encoder.device(), kPagedOpsCudaSrc,
      kStage1Entries[cache_mode][is_varlen ? 1 : 0][1]);
  auto stage2_kernel = cu::jit_kernel(
      encoder.device(), kPagedOpsCudaSrc,
      kReduceEntries[out_mode][is_varlen ? 1 : 0]);

  const int64_t q_row_bytes = static_cast<int64_t>(num_q_heads) *
      static_cast<int64_t>(head_size) * static_cast<int64_t>(q.itemsize());
  const int64_t out_row_bytes = static_cast<int64_t>(num_q_heads) *
      static_cast<int64_t>(head_size) * static_cast<int64_t>(out.itemsize());
  const int64_t ss_row_bytes =
      static_cast<int64_t>(num_q_heads) * static_cast<int64_t>(sizeof(float));

  for (int t = 0; t < num_tiles; ++t) {
    const int first = t * tile_rows;
    const int rows = std::min(tile_rows, num_rows - first);
    const int64_t q_off = static_cast<int64_t>(first) * q_row_bytes;
    const int64_t out_off = static_cast<int64_t>(first) * out_row_bytes;
    const int64_t ss_off = static_cast<int64_t>(first) * ss_row_bytes;
    const array& seq_arr = tiled ? *tile_meta : seq_lens;
    const int64_t seq_off = tiled ? static_cast<int64_t>(t) * 12 : int64_t{0};
    const array* cu_arr = tiled ? &(*tile_meta) : cu_seqlens_q;
    const int64_t cu_off = tiled ? static_cast<int64_t>(t) * 12 + 4 : int64_t{0};

    // Stage 1: partitioned attention into FP32 temporaries.
    encoder.set_input_array(q);
    encoder.set_input_array(k_pool);
    encoder.set_input_array(v_pool);
    encoder.set_input_array(k_scale);
    encoder.set_input_array(v_scale);
    encoder.set_input_array(block_table);
    encoder.set_input_array(seq_arr);
    if (is_varlen && !tiled) {
      encoder.set_input_array(*cu_arr);
    }
    if (score_scales != nullptr) {
      encoder.set_input_array(*score_scales);
    }
    encoder.set_output_array(exp_sums);
    encoder.set_output_array(max_logits);
    encoder.set_output_array(tmp_out);

    cu::KernelArgs stage1_args;
    stage1_args.append(exp_sums);
    stage1_args.append(max_logits);
    stage1_args.append(tmp_out);
    stage1_args.append<CUdeviceptr>(0);
    stage1_args.append<CUdeviceptr>(ptr_with_byte_offset(q, q_off));
    stage1_args.append(k_pool);
    stage1_args.append(v_pool);
    stage1_args.append(k_scale);
    stage1_args.append(v_scale);
    stage1_args.append(block_table);
    stage1_args.append<CUdeviceptr>(ptr_with_byte_offset(seq_arr, seq_off));
    if (is_varlen) {
      stage1_args.append<CUdeviceptr>(ptr_with_byte_offset(*cu_arr, cu_off));
    } else {
      stage1_args.append<CUdeviceptr>(0);
    }
    if (score_scales != nullptr) {
      stage1_args.append<CUdeviceptr>(
          ptr_with_byte_offset(*score_scales, ss_off));
    } else {
      stage1_args.append<CUdeviceptr>(0);
    }
    stage1_args.append<int32_t>(num_seqs);
    stage1_args.append<int32_t>(num_q_heads);
    stage1_args.append<int32_t>(num_kv_heads);
    stage1_args.append<int32_t>(head_size);
    stage1_args.append<int32_t>(block_size);
    stage1_args.append<int32_t>(max_blocks_per_seq);
    stage1_args.append<int32_t>(max_num_partitions);
    stage1_args.append<int32_t>(sliding_window);
    stage1_args.append<float>(scale);
    stage1_args.append<float>(softcapping);

    encoder.add_kernel_node_raw(
        stage1_kernel, dim3(rows, num_q_heads, max_num_partitions),
        dim3(kPagedAttnThreads, 1, 1), {}, 0, stage1_args.args());

    // Stage 2: FP32 partition-order reduction into final output.
    // Register scratch buffers with set_output_array (not set_input_array) so
    // CUDA-graph node_map_ advances to Stage 2, enforcing WAR before tile t+1
    // Stage 1 reuses exp_sums / max_logits / tmp_out.
    encoder.set_output_array(exp_sums);
    encoder.set_output_array(max_logits);
    encoder.set_output_array(tmp_out);
    encoder.set_input_array(seq_arr);
    if (is_varlen && !tiled) {
      encoder.set_input_array(*cu_arr);
    }
    encoder.set_output_array(out);

    cu::KernelArgs stage2_args;
    stage2_args.append<CUdeviceptr>(ptr_with_byte_offset(out, out_off));
    stage2_args.append(exp_sums);
    stage2_args.append(max_logits);
    stage2_args.append(tmp_out);
    stage2_args.append<CUdeviceptr>(ptr_with_byte_offset(seq_arr, seq_off));
    if (is_varlen) {
      stage2_args.append<CUdeviceptr>(ptr_with_byte_offset(*cu_arr, cu_off));
    } else {
      stage2_args.append<CUdeviceptr>(0);
    }
    stage2_args.append<int32_t>(num_seqs);
    stage2_args.append<int32_t>(num_q_heads);
    stage2_args.append<int32_t>(head_size);
    stage2_args.append<int32_t>(max_num_partitions);

    encoder.add_kernel_node_raw(
        stage2_kernel, dim3(rows, num_q_heads, 1),
        dim3(kPagedAttnThreads, 1, 1), {}, 0, stage2_args.args());
  }
}

// =============================================================================
// Primitive 1: PagedKVWriteCuda
// =============================================================================
class PagedKVWriteCuda final : public Primitive {
 public:
  PagedKVWriteCuda(
      Stream stream,
      int block_size,
      int num_kv_heads,
      int head_size,
      int x_pack,
      KvDtype kv_dtype,
      bool values_token_major)
      : Primitive(stream),
        block_size_(block_size),
        num_kv_heads_(num_kv_heads),
        head_size_(head_size),
        x_pack_(x_pack),
        kv_dtype_(kv_dtype),
        values_token_major_(values_token_major) {}

  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error("PagedKVWriteCuda requires CUDA");
  }

  void eval_gpu(
      const std::vector<array>& inputs,
      std::vector<array>& outputs) override {
    if (inputs.size() != 7 || outputs.size() != 4) {
      throw std::runtime_error(
          "PagedKVWriteCuda: expected 7 inputs and 4 outputs");
    }
    const array& k_pool = inputs[0];
    const array& v_pool = inputs[1];
    const array& new_k = inputs[2];
    const array& new_v = inputs[3];
    const array& slot_mapping = inputs[4];
    const array& k_scale = inputs[5];
    const array& v_scale = inputs[6];

    validate_paged_kv_write_inputs(
        k_pool, v_pool, new_k, new_v, slot_mapping, k_scale, v_scale,
        block_size_, num_kv_heads_, head_size_, x_pack_, kv_dtype_,
        values_token_major_, "PagedKVWriteCuda::eval_gpu");

    outputs[0].copy_shared_buffer(k_pool);
    outputs[1].copy_shared_buffer(v_pool);
    outputs[2].copy_shared_buffer(k_scale);
    outputs[3].copy_shared_buffer(v_scale);

    const int num_tokens = static_cast<int>(new_k.shape(0));
    if (num_tokens == 0) {
      return;
    }

    auto& encoder = cu::get_command_encoder(stream());

    // Per-runtime slot-id bounds check (including compile-cache replay).
    std::vector<int64_t> host_slots;
    read_metadata_host<int64_t>(slot_mapping, encoder, host_slots);
    const int64_t num_blocks = static_cast<int64_t>(k_pool.shape(0));
    const int64_t pool_capacity = num_blocks * static_cast<int64_t>(block_size_);
    int64_t max_slot = -1;
    for (int64_t slot : host_slots) {
      if (slot >= 0 && slot > max_slot) {
        max_slot = slot;
      }
    }
    if (max_slot >= pool_capacity) {
      std::ostringstream msg;
      msg << "[runtime] PagedKVWriteCuda::eval_gpu: slot_mapping max ("
          << max_slot << ") exceeds pool capacity (" << pool_capacity << ")";
      throw std::invalid_argument(msg.str());
    }

    if (cu::get_use_cuda_graphs()) {
      // Flush any uncommitted reader node in the active CUDA graph onto the
      // stream before encoding an in-place KV pool overwrite (prevents WAR).
      encoder.commit();
    }

    // Register read-only inputs and ONLY the aliased output pools/scales
    // (never set_input_array on mutated pools/scales so CommandEncoder tracks
    // WAW/RAW dependencies without inflating bytes_in_graph_).
    encoder.set_input_array(new_k);
    encoder.set_input_array(new_v);
    encoder.set_input_array(slot_mapping);
    encoder.set_output_array(outputs[0]);
    encoder.set_output_array(outputs[1]);
    encoder.set_output_array(outputs[2]);
    encoder.set_output_array(outputs[3]);

    if (kv_dtype_ == KvDtype::Int8) {
      const bool keys_token_major = !values_token_major_ && k_pool.ndim() == 4;
      const int layout_mode =
          values_token_major_ ? 1 : (keys_token_major ? 2 : 0);
      static constexpr const char* kInt8Entries[3] = {
          "mlx_paged_kv_write_int8<0>",
          "mlx_paged_kv_write_int8<1>",
          "mlx_paged_kv_write_int8<2>",
      };
      auto kernel = cu::jit_kernel(
          encoder.device(), kPagedOpsCudaSrc, kInt8Entries[layout_mode]);
      cu::KernelArgs args;
      args.append(new_k);
      args.append(new_v);
      args.append(outputs[0]);
      args.append(outputs[1]);
      args.append(slot_mapping);
      args.append(outputs[2]);
      args.append(outputs[3]);
      args.append<int32_t>(num_tokens);
      args.append<int32_t>(num_kv_heads_);
      args.append<int32_t>(head_size_);
      args.append<int32_t>(block_size_);
      encoder.add_kernel_node_raw(
          kernel, dim3(num_tokens, num_kv_heads_, 2), dim3(head_size_, 1, 1),
          {}, 0, args.args());
    } else {
      const char* entry = values_token_major_
          ? "mlx_paged_kv_write_f16<true>"
          : "mlx_paged_kv_write_f16<false>";
      auto kernel = cu::jit_kernel(encoder.device(), kPagedOpsCudaSrc, entry);
      cu::KernelArgs args;
      args.append(new_k);
      args.append(new_v);
      args.append(outputs[0]);
      args.append(outputs[1]);
      args.append(slot_mapping);
      args.append<int32_t>(num_tokens);
      args.append<int32_t>(num_kv_heads_);
      args.append<int32_t>(head_size_);
      args.append<int32_t>(block_size_);
      encoder.add_kernel_node_raw(
          kernel, dim3(num_tokens, 1, 1), dim3(kPagedAttnThreads, 1, 1), {}, 0,
          args.args());
    }
  }

  std::vector<array> vjp(
      const std::vector<array>&,
      const std::vector<array>&,
      const std::vector<int>&,
      const std::vector<array>&) override {
    throw std::runtime_error("PagedKVWriteCuda is inference-only");
  }

  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    if (inputs.size() != 7) {
      throw std::runtime_error(
          "PagedKVWriteCuda::output_shapes: expected 7 inputs");
    }
    return {
        inputs[0].shape(), inputs[1].shape(), inputs[5].shape(),
        inputs[6].shape()};
  }

  bool is_equivalent(const Primitive& other) const override {
    const auto* rhs = dynamic_cast<const PagedKVWriteCuda*>(&other);
    return rhs && block_size_ == rhs->block_size_ &&
        num_kv_heads_ == rhs->num_kv_heads_ && head_size_ == rhs->head_size_ &&
        x_pack_ == rhs->x_pack_ && kv_dtype_ == rhs->kv_dtype_ &&
        values_token_major_ == rhs->values_token_major_;
  }

  DEFINE_NAME(PagedKVWriteCuda);

 private:
  int block_size_;
  int num_kv_heads_;
  int head_size_;
  int x_pack_;
  KvDtype kv_dtype_;
  bool values_token_major_;
};

// =============================================================================
// Primitive 2: PagedAttentionCuda
// =============================================================================
class PagedAttentionCuda final : public Primitive {
 public:
  PagedAttentionCuda(
      Stream stream,
      float scale,
      float softcap,
      int block_size,
      int num_q_heads,
      int num_kv_heads,
      int head_size,
      int sliding_window,
      KvDtype kv_dtype,
      uint8_t route_hint,
      uint32_t grouped_stripes)
      : Primitive(stream),
        scale_(scale),
        softcap_(softcap),
        block_size_(block_size),
        num_q_heads_(num_q_heads),
        num_kv_heads_(num_kv_heads),
        head_size_(head_size),
        sliding_window_(sliding_window),
        kv_dtype_(kv_dtype),
        route_hint_(route_hint),
        grouped_stripes_(grouped_stripes) {}

  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error("PagedAttentionCuda requires CUDA");
  }

  void eval_gpu(
      const std::vector<array>& inputs,
      std::vector<array>& outputs) override {
    validate_paged_attention_plan(route_hint_, grouped_stripes_);
    if ((inputs.size() != 7 && inputs.size() != 8) || outputs.size() != 1) {
      throw std::runtime_error(
          "PagedAttentionCuda: expected 7 or 8 inputs and 1 output");
    }
    const array& q = inputs[0];
    const array& k_pool = inputs[1];
    const array& v_pool = inputs[2];
    const array& block_table = inputs[3];
    const array& seq_lens = inputs[4];
    const array& k_scale = inputs[5];
    const array& v_scale = inputs[6];
    const array* score_scales = inputs.size() == 8 ? &inputs[7] : nullptr;

    validate_paged_attention_common(
        q, k_pool, v_pool, block_table, seq_lens, k_scale, v_scale,
        block_size_, num_q_heads_, num_kv_heads_, head_size_, sliding_window_,
        kv_dtype_, /*is_varlen=*/false, "PagedAttentionCuda::eval_gpu");
    if (score_scales != nullptr) {
      validate_score_scales(
          *score_scales, q.shape(0), num_q_heads_, kv_dtype_,
          "PagedAttentionCuda::eval_gpu");
    }

    auto& encoder = cu::get_command_encoder(stream());
    const uint32_t num_seqs = static_cast<uint32_t>(q.shape(0));
    const uint32_t max_blocks_per_seq =
        static_cast<uint32_t>(block_table.shape(1));
    const int32_t num_blocks = static_cast<int32_t>(k_pool.shape(0));

    std::vector<int32_t> host_seq_lens;
    std::vector<int32_t> host_block_table;
    read_metadata_host<int32_t>(seq_lens, encoder, host_seq_lens);
    read_metadata_host<int32_t>(block_table, encoder, host_block_table);

    const int64_t max_seq_len_bound = static_cast<int64_t>(max_blocks_per_seq) *
        static_cast<int64_t>(block_size_);
    int32_t max_context_len = 0;
    for (uint32_t i = 0; i < num_seqs; ++i) {
      const int32_t s = host_seq_lens[i];
      if (s < 0 || static_cast<int64_t>(s) > max_seq_len_bound) {
        std::ostringstream msg;
        msg << "[runtime] PagedAttentionCuda::eval_gpu: seq_lens[" << i << "] ("
            << s << ") out of range [0, " << max_seq_len_bound << "]";
        throw std::invalid_argument(msg.str());
      }
      if (s > max_context_len) {
        max_context_len = s;
      }
      const int64_t num_used_blocks = ceil_div_nonnegative_i32(s, block_size_);
      const size_t row_off =
          static_cast<size_t>(i) * static_cast<size_t>(max_blocks_per_seq);
      for (int64_t j = 0; j < num_used_blocks; ++j) {
        const int32_t blk = host_block_table[row_off + static_cast<size_t>(j)];
        if (blk < 0 || blk >= num_blocks) {
          std::ostringstream msg;
          msg << "[runtime] PagedAttentionCuda::eval_gpu: block_table[" << i
              << ", " << j << "] (" << blk << ") out of range [0, "
              << num_blocks << ")";
          throw std::invalid_argument(msg.str());
        }
      }
    }
    if (max_context_len <= 0) {
      throw std::runtime_error(
          "PagedAttentionCuda: max_context_len from seq_lens must be > 0");
    }

    array& out = outputs[0];
    out.set_data(cu::malloc_async(out.nbytes(), encoder));

    dispatch_paged_attention_cuda(
        encoder, out, q, k_pool, v_pool, block_table, seq_lens,
        /*cu_seqlens_q=*/nullptr, k_scale, v_scale, score_scales,
        static_cast<int>(num_seqs), static_cast<int>(num_seqs), num_q_heads_,
        num_kv_heads_, head_size_, block_size_, max_context_len,
        static_cast<int>(max_blocks_per_seq), scale_, softcap_, sliding_window_,
        kv_dtype_);
  }

  std::vector<array> vjp(
      const std::vector<array>&,
      const std::vector<array>&,
      const std::vector<int>&,
      const std::vector<array>&) override {
    throw std::runtime_error("PagedAttentionCuda is inference-only");
  }

  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    if (inputs.empty() || inputs[0].ndim() != 3) {
      throw std::runtime_error(
          "PagedAttentionCuda::output_shapes: q must be rank 3");
    }
    return {Shape{inputs[0].shape(0), num_q_heads_, head_size_}};
  }

  bool is_equivalent(const Primitive& other) const override {
    const auto* rhs = dynamic_cast<const PagedAttentionCuda*>(&other);
    return rhs && scale_ == rhs->scale_ && softcap_ == rhs->softcap_ &&
        block_size_ == rhs->block_size_ && num_q_heads_ == rhs->num_q_heads_ &&
        num_kv_heads_ == rhs->num_kv_heads_ && head_size_ == rhs->head_size_ &&
        sliding_window_ == rhs->sliding_window_ &&
        kv_dtype_ == rhs->kv_dtype_ && route_hint_ == rhs->route_hint_ &&
        grouped_stripes_ == rhs->grouped_stripes_;
  }

  DEFINE_NAME(PagedAttentionCuda);

 private:
  float scale_;
  float softcap_;
  int block_size_;
  int num_q_heads_;
  int num_kv_heads_;
  int head_size_;
  int sliding_window_;
  KvDtype kv_dtype_;
  uint8_t route_hint_;
  uint32_t grouped_stripes_;
};

// =============================================================================
// Primitive 3: PagedAttentionVarlenCuda
// =============================================================================
class PagedAttentionVarlenCuda final : public Primitive {
 public:
  PagedAttentionVarlenCuda(
      Stream stream,
      float scale,
      float softcap,
      int block_size,
      int num_q_heads,
      int num_kv_heads,
      int head_size,
      int sliding_window,
      KvDtype kv_dtype)
      : Primitive(stream),
        scale_(scale),
        softcap_(softcap),
        block_size_(block_size),
        num_q_heads_(num_q_heads),
        num_kv_heads_(num_kv_heads),
        head_size_(head_size),
        sliding_window_(sliding_window),
        kv_dtype_(kv_dtype) {}

  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error("PagedAttentionVarlenCuda requires CUDA");
  }

  void eval_gpu(
      const std::vector<array>& inputs,
      std::vector<array>& outputs) override {
    if ((inputs.size() != 8 && inputs.size() != 9) || outputs.size() != 1) {
      throw std::runtime_error(
          "PagedAttentionVarlenCuda: expected 8 or 9 inputs and 1 output");
    }
    const array& q = inputs[0];
    const array& k_pool = inputs[1];
    const array& v_pool = inputs[2];
    const array& block_table = inputs[3];
    const array& seq_lens = inputs[4];
    const array& cu_seqlens_q = inputs[5];
    const array& k_scale = inputs[6];
    const array& v_scale = inputs[7];
    const array* score_scales = inputs.size() == 9 ? &inputs[8] : nullptr;

    validate_paged_attention_varlen_inputs(
        q, k_pool, v_pool, block_table, seq_lens, cu_seqlens_q, k_scale,
        v_scale, block_size_, num_q_heads_, num_kv_heads_, head_size_,
        sliding_window_, kv_dtype_, "PagedAttentionVarlenCuda::eval_gpu");
    if (score_scales != nullptr) {
      validate_score_scales(
          *score_scales, q.shape(0), num_q_heads_, kv_dtype_,
          "PagedAttentionVarlenCuda::eval_gpu");
    }

    auto& encoder = cu::get_command_encoder(stream());
    const uint32_t num_seqs = static_cast<uint32_t>(seq_lens.shape(0));
    const uint32_t total_queries = static_cast<uint32_t>(q.shape(0));
    const uint32_t max_blocks_per_seq =
        static_cast<uint32_t>(block_table.shape(1));
    const int32_t num_blocks = static_cast<int32_t>(k_pool.shape(0));

    std::vector<int32_t> host_seq_lens;
    std::vector<int32_t> host_block_table;
    std::vector<int32_t> host_cu_seqlens;
    read_metadata_host<int32_t>(seq_lens, encoder, host_seq_lens);
    read_metadata_host<int32_t>(block_table, encoder, host_block_table);
    read_metadata_host<int32_t>(cu_seqlens_q, encoder, host_cu_seqlens);

    const int64_t max_seq_len_bound = static_cast<int64_t>(max_blocks_per_seq) *
        static_cast<int64_t>(block_size_);
    int32_t max_context_len = 0;
    for (uint32_t i = 0; i < num_seqs; ++i) {
      const int32_t s = host_seq_lens[i];
      if (s < 0 || static_cast<int64_t>(s) > max_seq_len_bound) {
        std::ostringstream msg;
        msg << "[runtime] PagedAttentionVarlenCuda::eval_gpu: seq_lens[" << i
            << "] (" << s << ") out of range [0, " << max_seq_len_bound << "]";
        throw std::invalid_argument(msg.str());
      }
      if (s > max_context_len) {
        max_context_len = s;
      }
      const int64_t num_used_blocks = ceil_div_nonnegative_i32(s, block_size_);
      const size_t row_off =
          static_cast<size_t>(i) * static_cast<size_t>(max_blocks_per_seq);
      for (int64_t j = 0; j < num_used_blocks; ++j) {
        const int32_t blk = host_block_table[row_off + static_cast<size_t>(j)];
        if (blk < 0 || blk >= num_blocks) {
          std::ostringstream msg;
          msg << "[runtime] PagedAttentionVarlenCuda::eval_gpu: block_table["
              << i << ", " << j << "] (" << blk << ") out of range [0, "
              << num_blocks << ")";
          throw std::invalid_argument(msg.str());
        }
      }
    }

    if (host_cu_seqlens[0] != 0) {
      std::ostringstream msg;
      msg << "[runtime] PagedAttentionVarlenCuda::eval_gpu: cu_seqlens_q[0] ("
          << host_cu_seqlens[0] << ") must be 0";
      throw std::invalid_argument(msg.str());
    }
    if (static_cast<uint32_t>(host_cu_seqlens[num_seqs]) != total_queries) {
      std::ostringstream msg;
      msg << "[runtime] PagedAttentionVarlenCuda::eval_gpu: cu_seqlens_q["
          << num_seqs << "] (" << host_cu_seqlens[num_seqs]
          << ") must equal total_queries (" << total_queries << ")";
      throw std::invalid_argument(msg.str());
    }
    for (uint32_t i = 0; i < num_seqs; ++i) {
      if (host_cu_seqlens[i + 1] < host_cu_seqlens[i]) {
        std::ostringstream msg;
        msg << "[runtime] PagedAttentionVarlenCuda::eval_gpu: cu_seqlens_q not "
            << "monotone non-decreasing at index " << i;
        throw std::invalid_argument(msg.str());
      }
      const int32_t query_span = host_cu_seqlens[i + 1] - host_cu_seqlens[i];
      if (query_span > host_seq_lens[i]) {
        std::ostringstream msg;
        msg << "[runtime] PagedAttentionVarlenCuda::eval_gpu: query span ("
            << query_span << ") exceeds seq_lens[" << i << "] ("
            << host_seq_lens[i] << ")";
        throw std::invalid_argument(msg.str());
      }
    }
    if (num_seqs == 0 || total_queries == 0 || max_context_len <= 0) {
      throw std::runtime_error(
          "PagedAttentionVarlenCuda: num_seqs, total_queries, and "
          "max_context_len must be > 0");
    }

    array& out = outputs[0];
    out.set_data(cu::malloc_async(out.nbytes(), encoder));

    dispatch_paged_attention_cuda(
        encoder, out, q, k_pool, v_pool, block_table, seq_lens, &cu_seqlens_q,
        k_scale, v_scale, score_scales, static_cast<int>(num_seqs),
        static_cast<int>(total_queries), num_q_heads_, num_kv_heads_,
        head_size_, block_size_, max_context_len,
        static_cast<int>(max_blocks_per_seq), scale_, softcap_, sliding_window_,
        kv_dtype_);
  }

  std::vector<array> vjp(
      const std::vector<array>&,
      const std::vector<array>&,
      const std::vector<int>&,
      const std::vector<array>&) override {
    throw std::runtime_error("PagedAttentionVarlenCuda is inference-only");
  }

  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    if (inputs.empty() || inputs[0].ndim() != 3) {
      throw std::runtime_error(
          "PagedAttentionVarlenCuda::output_shapes: q must be rank 3");
    }
    return {Shape{inputs[0].shape(0), num_q_heads_, head_size_}};
  }

  bool is_equivalent(const Primitive& other) const override {
    const auto* rhs = dynamic_cast<const PagedAttentionVarlenCuda*>(&other);
    return rhs && scale_ == rhs->scale_ && softcap_ == rhs->softcap_ &&
        block_size_ == rhs->block_size_ && num_q_heads_ == rhs->num_q_heads_ &&
        num_kv_heads_ == rhs->num_kv_heads_ && head_size_ == rhs->head_size_ &&
        sliding_window_ == rhs->sliding_window_ && kv_dtype_ == rhs->kv_dtype_;
  }

  DEFINE_NAME(PagedAttentionVarlenCuda);

 private:
  float scale_;
  float softcap_;
  int block_size_;
  int num_q_heads_;
  int num_kv_heads_;
  int head_size_;
  int sliding_window_;
  KvDtype kv_dtype_;
};

// =============================================================================
// Primitive 4: PagedQueryCodesCuda
// =============================================================================
class PagedQueryCodesCuda final : public Primitive {
 public:
  PagedQueryCodesCuda(
      Stream stream, int num_q_heads, int head_size, uint32_t from, float scale)
      : Primitive(stream),
        num_q_heads_(num_q_heads),
        head_size_(head_size),
        from_(from),
        scale_(scale) {}

  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error("PagedQueryCodesCuda requires CUDA");
  }

  void eval_gpu(
      const std::vector<array>& inputs,
      std::vector<array>& outputs) override {
    if (inputs.size() != 2 || outputs.size() != 2) {
      throw std::runtime_error(
          "PagedQueryCodesCuda: expected 2 inputs and 2 outputs");
    }
    const array& q = inputs[0];
    const array& positions = inputs[1];
    validate_paged_query_codes_inputs(
        q, positions, num_q_heads_, head_size_, "PagedQueryCodesCuda::eval_gpu");

    auto& encoder = cu::get_command_encoder(stream());
    outputs[0].set_data(cu::malloc_async(outputs[0].nbytes(), encoder));
    outputs[1].set_data(cu::malloc_async(outputs[1].nbytes(), encoder));

    encoder.set_input_array(q);
    encoder.set_input_array(positions);
    encoder.set_output_array(outputs[0]);
    encoder.set_output_array(outputs[1]);

    const char* entry = (head_size_ == 256)
        ? "mlx_paged_query_codes_cuda<256>"
        : "mlx_paged_query_codes_cuda<128>";
    auto kernel = cu::jit_kernel(encoder.device(), kPagedOpsCudaSrc, entry);

    const uint32_t rows = static_cast<uint32_t>(q.shape(0));
    const uint64_t total_pairs =
        static_cast<uint64_t>(rows) * static_cast<uint64_t>(num_q_heads_);
    const uint32_t grid_x = static_cast<uint32_t>((total_pairs + 63) / 64);

    cu::KernelArgs args;
    args.append(q);
    args.append(positions);
    args.append(outputs[0]);
    args.append(outputs[1]);
    args.append<uint32_t>(rows);
    args.append<uint32_t>(static_cast<uint32_t>(num_q_heads_));
    args.append<uint32_t>(from_);
    args.append<float>(scale_);

    encoder.add_kernel_node_raw(
        kernel, dim3(grid_x, 1, 1), dim3(kPagedAttnThreads, 1, 1), {}, 0,
        args.args());
  }

  std::vector<array> vjp(
      const std::vector<array>&,
      const std::vector<array>&,
      const std::vector<int>&,
      const std::vector<array>&) override {
    throw std::runtime_error("PagedQueryCodesCuda is inference-only");
  }

  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    if (inputs.size() != 2 || inputs[0].ndim() != 3) {
      throw std::runtime_error(
          "PagedQueryCodesCuda::output_shapes: expected 2 inputs");
    }
    return {inputs[0].shape(), Shape{inputs[0].shape(0), num_q_heads_}};
  }

  bool is_equivalent(const Primitive& other) const override {
    const auto* rhs = dynamic_cast<const PagedQueryCodesCuda*>(&other);
    return rhs && num_q_heads_ == rhs->num_q_heads_ &&
        head_size_ == rhs->head_size_ && from_ == rhs->from_ &&
        scale_ == rhs->scale_;
  }

  DEFINE_NAME(PagedQueryCodesCuda);

 private:
  int num_q_heads_;
  int head_size_;
  uint32_t from_;
  float scale_;
};

// =============================================================================
// Primitive 5: PagedPrefillAttentionCuda
// =============================================================================
class PagedPrefillAttentionCuda final : public Primitive {
 public:
  PagedPrefillAttentionCuda(
      Stream stream,
      int committed_tokens,
      int rows,
      int splits,
      int max_splits,
      int block_size,
      int num_q_heads,
      int num_kv_heads,
      int head_size,
      KvDtype kv_dtype,
      bool int8_queries,
      float scale)
      : Primitive(stream),
        committed_tokens_(committed_tokens),
        rows_(rows),
        splits_(splits),
        max_splits_(max_splits),
        block_size_(block_size),
        num_q_heads_(num_q_heads),
        num_kv_heads_(num_kv_heads),
        head_size_(head_size),
        kv_dtype_(kv_dtype),
        int8_queries_(int8_queries),
        scale_(scale) {}

  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error("PagedPrefillAttentionCuda requires CUDA");
  }

  void eval_gpu(
      const std::vector<array>& inputs,
      std::vector<array>& outputs) override {
    if (inputs.size() != 7 || outputs.size() != 2) {
      throw std::runtime_error(
          "PagedPrefillAttentionCuda: expected 7 inputs and 2 outputs");
    }
    const array& q = inputs[0];
    const array& k_pool = inputs[1];
    const array& v_pool = inputs[2];
    const array& k_scale = inputs[3];
    const array& v_scale = inputs[4];
    const array& block_table = inputs[5];
    const array& workspace = inputs[6];

    validate_paged_prefill_inputs(
        q, k_pool, v_pool, k_scale, v_scale, block_table, workspace,
        committed_tokens_, rows_, splits_, max_splits_, block_size_,
        num_q_heads_, num_kv_heads_, head_size_, kv_dtype_, int8_queries_,
        scale_, "PagedPrefillAttentionCuda::eval_gpu");

    auto& encoder = cu::get_command_encoder(stream());
    std::vector<int32_t> host_table;
    read_metadata_host<int32_t>(block_table, encoder, host_table);

    const int32_t num_blocks = static_cast<int32_t>(k_pool.shape(0));
    const int64_t used =
        (static_cast<int64_t>(committed_tokens_) + rows_ + block_size_ - 1) /
        block_size_;
    for (int64_t j = 0; j < used; ++j) {
      const int32_t blk = host_table[static_cast<size_t>(j)];
      if (blk < 0 || blk >= num_blocks) {
        std::ostringstream msg;
        msg << "[runtime] PagedPrefillAttentionCuda::eval_gpu: block_table["
            << j << "] (" << blk << ") out of range [0, " << num_blocks << ")";
        throw std::invalid_argument(msg.str());
      }
    }

    array& out_attn = outputs[0];
    array& out_ws = outputs[1];
    out_attn.set_data(cu::malloc_async(out_attn.nbytes(), encoder));
    out_ws.copy_shared_buffer(workspace);

    const bool keys_token_major = (k_pool.ndim() == 4);
    const int cache_mode = (kv_dtype_ == KvDtype::Bf16)
        ? 0
        : (keys_token_major ? 2 : 1);
    static constexpr const char* kSplitEntries[3][2] = {
        {"mlx_paged_prefill_split_cuda<0,false>", nullptr},
        {"mlx_paged_prefill_split_cuda<1,false>",
         "mlx_paged_prefill_split_cuda<1,true>"},
        {"mlx_paged_prefill_split_cuda<2,false>",
         "mlx_paged_prefill_split_cuda<2,true>"},
    };
    const char* split_entry = kSplitEntries[cache_mode][int8_queries_ ? 1 : 0];

    const int group = num_q_heads_ / num_kv_heads_;
    const int num_fused = rows_ * group;
    const int num_fused_tiles = (num_fused + 7) / 8;
    const int64_t stats_offset = static_cast<int64_t>(rows_) *
        static_cast<int64_t>(num_q_heads_) * static_cast<int64_t>(splits_) *
        static_cast<int64_t>(head_size_);
    const uint32_t elem_bytes = (cache_mode == 0) ? 2u : 1u;
    const uint32_t smem_bytes = static_cast<uint32_t>(block_size_) *
        static_cast<uint32_t>(head_size_) * elem_bytes;

    // Stage 1: Split kernel (writes directly to out_attn when splits == 1,
    // otherwise writes FP32 partials + stats into out_ws).
    encoder.set_input_array(q);
    encoder.set_input_array(k_pool);
    encoder.set_input_array(v_pool);
    encoder.set_input_array(k_scale);
    encoder.set_input_array(v_scale);
    encoder.set_input_array(block_table);
    // Do NOT call set_input_array(workspace): out_ws aliases workspace.
    encoder.set_output_array(out_ws);
    if (splits_ == 1) {
      encoder.set_output_array(out_attn);
    }

    auto split_kernel =
        cu::jit_kernel(encoder.device(), kPagedOpsCudaSrc, split_entry);
    cu::KernelArgs split_args;
    split_args.append(q);
    split_args.append(k_pool);
    split_args.append(v_pool);
    split_args.append(k_scale);
    split_args.append(v_scale);
    split_args.append(block_table);
    split_args.append(out_ws);
    split_args.append(out_attn);
    split_args.append<int64_t>(stats_offset);
    split_args.append<int32_t>(committed_tokens_);
    split_args.append<int32_t>(rows_);
    split_args.append<int32_t>(splits_);
    split_args.append<int32_t>(block_size_);
    split_args.append<int32_t>(num_q_heads_);
    split_args.append<int32_t>(num_kv_heads_);
    split_args.append<int32_t>(head_size_);
    split_args.append<float>(scale_);

    encoder.add_kernel_node_raw(
        split_kernel, dim3(num_fused_tiles, num_kv_heads_, splits_),
        dim3(kPagedAttnThreads, 1, 1), {}, smem_bytes, split_args.args());

    if (splits_ > 1) {
      // Stage 2: Reduce splits from out_ws into BF16 out_attn.
      // Use set_output_array (not set_input_array) on out_ws so CommandEncoder
      // advances node_map_[ws_buf] to Stage 2, preventing a CUDA-graph WAR race
      // if a subsequent prefill call reuses out_ws in the same graph.
      encoder.set_output_array(out_ws);
      encoder.set_output_array(out_attn);

      auto reduce_kernel = cu::jit_kernel(
          encoder.device(), kPagedOpsCudaSrc, "mlx_paged_prefill_reduce_cuda");
      cu::KernelArgs reduce_args;
      reduce_args.append(out_ws);
      reduce_args.append(out_attn);
      reduce_args.append<int64_t>(stats_offset);
      reduce_args.append<int32_t>(rows_);
      reduce_args.append<int32_t>(splits_);
      reduce_args.append<int32_t>(num_q_heads_);
      reduce_args.append<int32_t>(head_size_);

      encoder.add_kernel_node_raw(
          reduce_kernel, dim3(rows_, num_q_heads_, 1),
          dim3(kPagedAttnThreads, 1, 1), {}, 0, reduce_args.args());
    }
  }

  std::vector<array> vjp(
      const std::vector<array>&,
      const std::vector<array>&,
      const std::vector<int>&,
      const std::vector<array>&) override {
    throw std::runtime_error("PagedPrefillAttentionCuda is inference-only");
  }

  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    if (inputs.size() != 7) {
      throw std::runtime_error(
          "PagedPrefillAttentionCuda::output_shapes: expected 7 inputs");
    }
    return {Shape{rows_, num_q_heads_, head_size_}, inputs[6].shape()};
  }

  bool is_equivalent(const Primitive& other) const override {
    const auto* rhs = dynamic_cast<const PagedPrefillAttentionCuda*>(&other);
    return rhs && committed_tokens_ == rhs->committed_tokens_ &&
        rows_ == rhs->rows_ && splits_ == rhs->splits_ &&
        max_splits_ == rhs->max_splits_ && block_size_ == rhs->block_size_ &&
        num_q_heads_ == rhs->num_q_heads_ &&
        num_kv_heads_ == rhs->num_kv_heads_ && head_size_ == rhs->head_size_ &&
        kv_dtype_ == rhs->kv_dtype_ && int8_queries_ == rhs->int8_queries_ &&
        scale_ == rhs->scale_;
  }

  DEFINE_NAME(PagedPrefillAttentionCuda);

 private:
  int committed_tokens_;
  int rows_;
  int splits_;
  int max_splits_;
  int block_size_;
  int num_q_heads_;
  int num_kv_heads_;
  int head_size_;
  KvDtype kv_dtype_;
  bool int8_queries_;
  float scale_;
};

// =============================================================================
// Primitive 6: PagedIndexStoreCuda
// =============================================================================
class PagedIndexStoreCuda final : public Primitive {
 public:
  explicit PagedIndexStoreCuda(Stream stream) : Primitive(stream) {}

  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
    throw std::runtime_error("PagedIndexStoreCuda requires CUDA");
  }

  void eval_gpu(
      const std::vector<array>& inputs,
      std::vector<array>& outputs) override {
    if (inputs.size() != 3 || outputs.size() != 1) {
      throw std::runtime_error(
          "PagedIndexStoreCuda: expected 3 inputs and 1 output");
    }
    const array& plane = inputs[0];
    const array& rows = inputs[1];
    const array& slots = inputs[2];
    if ((plane.dtype() != bfloat16 && plane.dtype() != float16) ||
        rows.dtype() != plane.dtype() || plane.ndim() < 2 || rows.ndim() != 2 ||
        plane.shape(plane.ndim() - 1) != rows.shape(1) || slots.ndim() != 1 ||
        slots.dtype() != int32 || slots.shape(0) != rows.shape(0) ||
        !plane.flags().row_contiguous || plane.offset() != 0 ||
        !rows.flags().row_contiguous || !slots.flags().row_contiguous ||
        slots.offset() != 0) {
      throw std::invalid_argument(
          "PagedIndexStoreCuda: requires bf16/f16 plane, contiguous [n, dim] "
          "rows of its dtype, and contiguous int32 [n] slots");
    }

    const int64_t count = static_cast<int64_t>(rows.shape(0));
    const int64_t dim = static_cast<int64_t>(rows.shape(1));
    if (count > 0 && dim <= 0) {
      throw std::invalid_argument(
          "PagedIndexStoreCuda: non-empty rows with dim == 0");
    }

    outputs[0].copy_shared_buffer(plane);
    if (count == 0 || dim == 0) {
      return;
    }

    auto& encoder = cu::get_command_encoder(stream());
    std::vector<int32_t> host_slots;
    read_metadata_host<int32_t>(slots, encoder, host_slots);
    const int64_t capacity = static_cast<int64_t>(plane.size()) / dim;
    for (size_t i = 0; i < host_slots.size(); ++i) {
      if (host_slots[i] < 0 || static_cast<int64_t>(host_slots[i]) >= capacity) {
        throw std::invalid_argument(
            "PagedIndexStoreCuda: an index slot lies outside the plane");
      }
    }

    if (cu::get_use_cuda_graphs()) {
      // Flush any uncommitted reader node in the active CUDA graph onto the
      // stream before encoding an in-place index plane overwrite (prevents WAR).
      encoder.commit();
    }

    encoder.set_input_array(rows);
    encoder.set_input_array(slots);
    encoder.set_output_array(outputs[0]);

    auto kernel = cu::jit_kernel(
        encoder.device(), kPagedOpsCudaSrc, "mlx_paged_index_store_cuda");
    const uint64_t total =
        static_cast<uint64_t>(count) * static_cast<uint64_t>(dim);
    const uint64_t grid_x = (total + kPagedAttnThreads - 1) / kPagedAttnThreads;
    if (grid_x > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
      throw std::runtime_error("PagedIndexStoreCuda: grid size overflow");
    }

    cu::KernelArgs args;
    args.append(outputs[0]);
    args.append(rows);
    args.append(slots);
    args.append<uint32_t>(static_cast<uint32_t>(dim));
    args.append<uint32_t>(static_cast<uint32_t>(count));

    encoder.add_kernel_node_raw(
        kernel, dim3(static_cast<uint32_t>(grid_x), 1, 1),
        dim3(kPagedAttnThreads, 1, 1), {}, 0, args.args());
  }

  std::vector<array> vjp(
      const std::vector<array>&,
      const std::vector<array>&,
      const std::vector<int>&,
      const std::vector<array>&) override {
    throw std::runtime_error("PagedIndexStoreCuda is inference-only");
  }

  std::vector<Shape> output_shapes(const std::vector<array>& inputs) override {
    if (inputs.empty()) {
      throw std::runtime_error(
          "PagedIndexStoreCuda::output_shapes: empty inputs");
    }
    return {inputs[0].shape()};
  }

  bool is_equivalent(const Primitive& other) const override {
    return dynamic_cast<const PagedIndexStoreCuda*>(&other) != nullptr;
  }

  DEFINE_NAME(PagedIndexStoreCuda);
};

} // namespace

// =============================================================================
// Internal C++ entry point for `mlx_paged_index_store` (called from
// `mlx_kv_store_metal.cpp`)
// =============================================================================
namespace mlx_node_internal {

bool paged_index_store_cuda(
    mlx_array* plane, mlx_array* rows, mlx_array* slots, mlx_array** out) {
  if (out) {
    *out = nullptr;
  }
  try {
    using namespace mlx::core;
    if (!plane || !rows || !slots || !out) {
      throw std::invalid_argument("null argument");
    }
    const auto& p = *reinterpret_cast<array*>(plane);
    const auto& r_raw = *reinterpret_cast<array*>(rows);
    const auto& s_raw = *reinterpret_cast<array*>(slots);
    if (!cu::is_available() || default_device() != Device::gpu) {
      throw std::invalid_argument("requires CUDA GPU device");
    }
    const auto r = (r_raw.flags().row_contiguous && r_raw.offset() == 0)
        ? r_raw
        : contiguous(r_raw);
    const auto s = (s_raw.flags().row_contiguous && s_raw.offset() == 0)
        ? s_raw
        : contiguous(s_raw);
    if ((p.dtype() != bfloat16 && p.dtype() != float16) ||
        r.dtype() != p.dtype() || r.ndim() != 2 || p.ndim() < 2 ||
        p.shape(p.ndim() - 1) != r.shape(1) || s.ndim() != 1 ||
        s.dtype() != int32 || s.shape(0) != r.shape(0) ||
        !p.flags().row_contiguous || p.offset() != 0) {
      throw std::invalid_argument(
          "a bf16 or f16 plane, [n, dim] rows of its dtype and int32 [n] slots");
    }
    auto outputs = array::make_arrays(
        {p.shape()}, {p.dtype()},
        std::make_shared<PagedIndexStoreCuda>(default_stream(Device::gpu)),
        {p, r, s});
    *out = reinterpret_cast<mlx_array*>(new array(std::move(outputs[0])));
    return true;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "mlx_paged_index_store (cuda): %s\n", e.what());
    return false;
  } catch (...) {
    std::fprintf(stderr, "mlx_paged_index_store (cuda): unknown exception\n");
    return false;
  }
}

} // namespace mlx_node_internal

// =============================================================================
// C ABI exports (7 symbols replacing the non-Metal stubs on CUDA builds)
// =============================================================================
extern "C" {

bool mlx_paged_kv_write_forward(
    mlx_array* k_pool_ptr,
    mlx_array* v_pool_ptr,
    mlx_array* new_k_ptr,
    mlx_array* new_v_ptr,
    mlx_array* slot_mapping_ptr,
    mlx_array* k_scale_ptr,
    mlx_array* v_scale_ptr,
    int block_size,
    int num_kv_heads,
    int head_size,
    uint8_t kv_dtype_raw,
    bool values_token_major,
    mlx_array** out_k_pool_ptr,
    mlx_array** out_v_pool_ptr,
    mlx_array** out_k_scale_ptr,
    mlx_array** out_v_scale_ptr) {
  for (mlx_array** out :
       {out_k_pool_ptr, out_v_pool_ptr, out_k_scale_ptr, out_v_scale_ptr}) {
    if (out) {
      *out = nullptr;
    }
  }
  if (!k_pool_ptr || !v_pool_ptr || !new_k_ptr || !new_v_ptr ||
      !slot_mapping_ptr || !k_scale_ptr || !v_scale_ptr || !out_k_pool_ptr ||
      !out_v_pool_ptr || !out_k_scale_ptr || !out_v_scale_ptr) {
    return false;
  }

  try {
    using namespace mlx::core;
    using namespace mlx::core::fast;
    if (!cu::is_available()) {
      throw std::runtime_error("paged_kv_write_forward requires CUDA");
    }
    require_known_kv_dtype(kv_dtype_raw);
    const auto kv_dtype = static_cast<KvDtype>(kv_dtype_raw);

    const auto& k_pool = *reinterpret_cast<array*>(k_pool_ptr);
    const auto& v_pool = *reinterpret_cast<array*>(v_pool_ptr);
    const auto& new_k_raw = *reinterpret_cast<array*>(new_k_ptr);
    const auto& new_v_raw = *reinterpret_cast<array*>(new_v_ptr);
    const auto& slot_mapping = *reinterpret_cast<array*>(slot_mapping_ptr);
    const auto& k_scale = *reinterpret_cast<array*>(k_scale_ptr);
    const auto& v_scale = *reinterpret_cast<array*>(v_scale_ptr);

    auto s = to_stream(StreamOrDevice{});
    auto new_k =
        new_k_raw.flags().row_contiguous ? new_k_raw : contiguous(new_k_raw, false, s);
    auto new_v =
        new_v_raw.flags().row_contiguous ? new_v_raw : contiguous(new_v_raw, false, s);

    const int x_pack =
        (values_token_major || k_pool.ndim() == 4) ? head_size : x_pack_for(kv_dtype);

    validate_paged_kv_write_inputs(
        k_pool, v_pool, new_k, new_v, slot_mapping, k_scale, v_scale,
        block_size, num_kv_heads, head_size, x_pack, kv_dtype,
        values_token_major, "paged_kv_write");

    // Factory-side slot-id bounds check (mirrors Metal; skipped during trace).
    // Never call `slot_mapping.data<int64_t>()` on CUDA.
    if (!detail::in_tracing() && slot_mapping.shape(0) > 0) {
      int64_t max_slot_v = -1;
      if (slot_mapping.is_available()) {
        const auto* cbuf =
            static_cast<const cu::CudaBuffer*>(slot_mapping.buffer().ptr());
        if (cbuf == nullptr || cbuf->data == nullptr) {
          throw std::runtime_error(
              "paged_kv_write: null slot_mapping CudaBuffer");
        }
        const size_t n = slot_mapping.size();
        if (cbuf->device == -1) {
          const auto* slots = static_cast<const int64_t*>(cbuf->data);
          for (size_t i = 0; i < n; ++i) {
            if (slots[i] >= 0 && slots[i] > max_slot_v) {
              max_slot_v = slots[i];
            }
          }
        } else {
          cu::device(default_stream(Device::gpu).device).make_current();
          std::vector<int64_t> host_slots(n);
          CHECK_CUDA_ERROR(cudaMemcpy(
              host_slots.data(), cbuf->data, n * sizeof(int64_t),
              cudaMemcpyDeviceToHost));
          for (int64_t slot : host_slots) {
            if (slot >= 0 && slot > max_slot_v) {
              max_slot_v = slot;
            }
          }
        }
      } else {
        CudaGraphsEvalReadLock graphs_eval_lock;
        array max_slot = mlx::core::max(slot_mapping);
        mlx::core::eval(max_slot);
        max_slot_v = max_slot.item<int64_t>();
      }
      const int64_t pool_capacity =
          static_cast<int64_t>(k_pool.shape(0)) * static_cast<int64_t>(block_size);
      if (max_slot_v >= pool_capacity) {
        std::ostringstream msg;
        msg << "[runtime] [paged_kv_write] slot_mapping max (" << max_slot_v
            << ") exceeds pool capacity (" << pool_capacity << ")";
        throw std::invalid_argument(msg.str());
      }
    }

    auto primitive = std::make_shared<PagedKVWriteCuda>(
        s, block_size, num_kv_heads, head_size, x_pack, kv_dtype,
        values_token_major);
    auto results = array::make_arrays(
        {k_pool.shape(), v_pool.shape(), k_scale.shape(), v_scale.shape()},
        {k_pool.dtype(), v_pool.dtype(), k_scale.dtype(), v_scale.dtype()},
        std::move(primitive),
        {k_pool, v_pool, new_k, new_v, slot_mapping, k_scale, v_scale});

    *out_k_pool_ptr = reinterpret_cast<mlx_array*>(new array(std::move(results[0])));
    *out_v_pool_ptr = reinterpret_cast<mlx_array*>(new array(std::move(results[1])));
    *out_k_scale_ptr =
        reinterpret_cast<mlx_array*>(new array(std::move(results[2])));
    *out_v_scale_ptr =
        reinterpret_cast<mlx_array*>(new array(std::move(results[3])));
    return true;
  } catch (const std::exception& e) {
    mlx_trace_native_error("paged_kv_write_forward", e.what());
    return false;
  } catch (...) {
    mlx_trace_native_error("paged_kv_write_forward", "unknown exception");
    return false;
  }
}

mlx_array* mlx_paged_attention_forward_with_plan(
    mlx_array* q_ptr,
    mlx_array* k_pool_ptr,
    mlx_array* v_pool_ptr,
    mlx_array* block_table_ptr,
    mlx_array* seq_lens_ptr,
    mlx_array* k_scale_ptr,
    mlx_array* v_scale_ptr,
    float scale,
    float softcap,
    int sliding_window,
    int block_size,
    int num_q_heads,
    int num_kv_heads,
    int head_size,
    uint8_t kv_dtype_raw,
    uint8_t route_hint,
    uint32_t grouped_stripes,
    mlx_array* score_scales_ptr) {
  if (!q_ptr || !k_pool_ptr || !v_pool_ptr || !block_table_ptr ||
      !seq_lens_ptr || !k_scale_ptr || !v_scale_ptr) {
    return nullptr;
  }

  try {
    using namespace mlx::core;
    using namespace mlx::core::fast;
    if (!cu::is_available()) {
      throw std::runtime_error("paged_attention_forward requires CUDA");
    }
    validate_paged_attention_plan(route_hint, grouped_stripes);
    require_known_kv_dtype(kv_dtype_raw);
    const auto kv_dtype = static_cast<KvDtype>(kv_dtype_raw);

    const auto& q_raw = *reinterpret_cast<array*>(q_ptr);
    const auto& k_pool = *reinterpret_cast<array*>(k_pool_ptr);
    const auto& v_pool = *reinterpret_cast<array*>(v_pool_ptr);
    const auto& block_table = *reinterpret_cast<array*>(block_table_ptr);
    const auto& seq_lens = *reinterpret_cast<array*>(seq_lens_ptr);
    const auto& k_scale = *reinterpret_cast<array*>(k_scale_ptr);
    const auto& v_scale = *reinterpret_cast<array*>(v_scale_ptr);

    auto s = to_stream(StreamOrDevice{});
    auto q = (q_raw.flags().row_contiguous && q_raw.offset() == 0)
        ? q_raw
        : contiguous(q_raw, false, s);

    validate_paged_attention_common(
        q, k_pool, v_pool, block_table, seq_lens, k_scale, v_scale, block_size,
        num_q_heads, num_kv_heads, head_size, sliding_window, kv_dtype,
        /*is_varlen=*/false, "paged_attention");

    std::vector<array> inputs = {
        q, k_pool, v_pool, block_table, seq_lens, k_scale, v_scale};
    if (score_scales_ptr != nullptr) {
      const auto& ss = *reinterpret_cast<array*>(score_scales_ptr);
      validate_score_scales(
          ss, q.shape(0), num_q_heads, kv_dtype, "paged_attention");
      inputs.push_back(ss);
    }

    auto primitive = std::make_shared<PagedAttentionCuda>(
        s, scale, softcap, block_size, num_q_heads, num_kv_heads, head_size,
        sliding_window, kv_dtype, route_hint, grouped_stripes);
    Shape out_shape = {q.shape(0), num_q_heads, head_size};
    auto out_dtype = io_dtype_for_kv_dtype(kv_dtype);
    array out(std::move(out_shape), out_dtype, std::move(primitive),
              std::move(inputs));
    return reinterpret_cast<mlx_array*>(new array(std::move(out)));
  } catch (const std::exception& e) {
    mlx_trace_native_error("paged_attention_forward_with_route", e.what());
    return nullptr;
  } catch (...) {
    mlx_trace_native_error(
        "paged_attention_forward_with_route", "unknown exception");
    return nullptr;
  }
}

mlx_array* mlx_paged_attention_forward(
    mlx_array* q_ptr,
    mlx_array* k_pool_ptr,
    mlx_array* v_pool_ptr,
    mlx_array* block_table_ptr,
    mlx_array* seq_lens_ptr,
    mlx_array* k_scale_ptr,
    mlx_array* v_scale_ptr,
    float scale,
    float softcap,
    int sliding_window,
    int block_size,
    int num_q_heads,
    int num_kv_heads,
    int head_size,
    uint8_t kv_dtype_raw) {
  return mlx_paged_attention_forward_with_plan(
      q_ptr, k_pool_ptr, v_pool_ptr, block_table_ptr, seq_lens_ptr, k_scale_ptr,
      v_scale_ptr, scale, softcap, sliding_window, block_size, num_q_heads,
      num_kv_heads, head_size, kv_dtype_raw, /*route_hint=*/0,
      /*grouped_stripes=*/0, /*score_scales_ptr=*/nullptr);
}

mlx_array* mlx_paged_attention_varlen_forward(
    mlx_array* q_ptr,
    mlx_array* k_pool_ptr,
    mlx_array* v_pool_ptr,
    mlx_array* block_table_ptr,
    mlx_array* seq_lens_ptr,
    mlx_array* cu_seqlens_q_ptr,
    mlx_array* k_scale_ptr,
    mlx_array* v_scale_ptr,
    float scale,
    float softcap,
    int sliding_window,
    int block_size,
    int num_q_heads,
    int num_kv_heads,
    int head_size,
    uint8_t kv_dtype_raw,
    mlx_array* score_scales_ptr) {
  if (!q_ptr || !k_pool_ptr || !v_pool_ptr || !block_table_ptr ||
      !seq_lens_ptr || !cu_seqlens_q_ptr || !k_scale_ptr || !v_scale_ptr) {
    return nullptr;
  }

  try {
    using namespace mlx::core;
    using namespace mlx::core::fast;
    if (!cu::is_available()) {
      throw std::runtime_error("paged_attention_varlen_forward requires CUDA");
    }
    require_known_kv_dtype(kv_dtype_raw);
    const auto kv_dtype = static_cast<KvDtype>(kv_dtype_raw);

    const auto& q_raw = *reinterpret_cast<array*>(q_ptr);
    const auto& k_pool = *reinterpret_cast<array*>(k_pool_ptr);
    const auto& v_pool = *reinterpret_cast<array*>(v_pool_ptr);
    const auto& block_table = *reinterpret_cast<array*>(block_table_ptr);
    const auto& seq_lens = *reinterpret_cast<array*>(seq_lens_ptr);
    const auto& cu_seqlens_q = *reinterpret_cast<array*>(cu_seqlens_q_ptr);
    const auto& k_scale = *reinterpret_cast<array*>(k_scale_ptr);
    const auto& v_scale = *reinterpret_cast<array*>(v_scale_ptr);

    auto s = to_stream(StreamOrDevice{});
    auto q = (q_raw.flags().row_contiguous && q_raw.offset() == 0)
        ? q_raw
        : contiguous(q_raw, false, s);

    validate_paged_attention_varlen_inputs(
        q, k_pool, v_pool, block_table, seq_lens, cu_seqlens_q, k_scale,
        v_scale, block_size, num_q_heads, num_kv_heads, head_size,
        sliding_window, kv_dtype, "paged_attention_varlen");

    std::vector<array> inputs = {q,        k_pool,       v_pool,  block_table,
                                 seq_lens, cu_seqlens_q, k_scale, v_scale};
    if (score_scales_ptr != nullptr) {
      const auto& ss = *reinterpret_cast<array*>(score_scales_ptr);
      validate_score_scales(
          ss, q.shape(0), num_q_heads, kv_dtype, "paged_attention_varlen");
      inputs.push_back(ss);
    }

    auto primitive = std::make_shared<PagedAttentionVarlenCuda>(
        s, scale, softcap, block_size, num_q_heads, num_kv_heads, head_size,
        sliding_window, kv_dtype);
    Shape out_shape = {q.shape(0), num_q_heads, head_size};
    auto out_dtype = io_dtype_for_kv_dtype(kv_dtype);
    array out(std::move(out_shape), out_dtype, std::move(primitive),
              std::move(inputs));
    return reinterpret_cast<mlx_array*>(new array(std::move(out)));
  } catch (const std::exception& e) {
    mlx_trace_native_error("paged_attention_varlen_forward", e.what());
    return nullptr;
  } catch (...) {
    mlx_trace_native_error(
        "paged_attention_varlen_forward", "unknown exception");
    return nullptr;
  }
}

bool mlx_paged_query_codes_forward(
    mlx_array* q_ptr,
    mlx_array* positions_ptr,
    uint32_t from,
    float scale,
    mlx_array** out_codes,
    mlx_array** out_score_scales) {
  if (out_codes) {
    *out_codes = nullptr;
  }
  if (out_score_scales) {
    *out_score_scales = nullptr;
  }
  if (!q_ptr || !positions_ptr || !out_codes || !out_score_scales) {
    return false;
  }

  try {
    using namespace mlx::core;
    if (!cu::is_available()) {
      throw std::runtime_error("paged_query_codes_forward requires CUDA");
    }
    const auto& q_raw = *reinterpret_cast<array*>(q_ptr);
    const auto& pos_raw = *reinterpret_cast<array*>(positions_ptr);
    if (q_raw.ndim() != 3 || q_raw.dtype() != bfloat16 ||
        (q_raw.shape(2) != 128 && q_raw.shape(2) != 256) ||
        q_raw.shape(0) <= 0 || q_raw.shape(1) <= 0) {
      throw std::invalid_argument(
          "[validator] [paged_query_codes] q must be bf16 [rows, query heads, 128 or 256]");
    }
    if (pos_raw.ndim() != 1 || pos_raw.dtype() != int32 ||
        pos_raw.shape(0) != q_raw.shape(0)) {
      throw std::invalid_argument(
          "[validator] [paged_query_codes] positions must be int32 [rows]");
    }
    auto s = to_stream(StreamOrDevice{});
    auto q = (q_raw.flags().row_contiguous && q_raw.offset() == 0)
        ? q_raw
        : contiguous(q_raw, false, s);
    auto positions = (pos_raw.flags().row_contiguous && pos_raw.offset() == 0)
        ? pos_raw
        : contiguous(pos_raw, false, s);

    const int num_q_heads = q.shape(1);
    const int head_size = q.shape(2);
    auto primitive = std::make_shared<PagedQueryCodesCuda>(
        s, num_q_heads, head_size, from, scale);
    auto results = array::make_arrays(
        {q.shape(), Shape{q.shape(0), num_q_heads}}, {bfloat16, float32},
        std::move(primitive), {q, positions});
    *out_codes = reinterpret_cast<mlx_array*>(new array(std::move(results[0])));
    *out_score_scales =
        reinterpret_cast<mlx_array*>(new array(std::move(results[1])));
    return true;
  } catch (const std::exception& e) {
    mlx_trace_native_error("paged_query_codes_forward", e.what());
    return false;
  } catch (...) {
    mlx_trace_native_error("paged_query_codes_forward", "unknown exception");
    return false;
  }
}

bool mlx_paged_prefill_attention_forward(
    mlx_array* q_ptr,
    mlx_array* k_pool_ptr,
    mlx_array* v_pool_ptr,
    mlx_array* k_scale_ptr,
    mlx_array* v_scale_ptr,
    mlx_array* block_table_ptr,
    mlx_array* workspace_ptr,
    int committed_tokens,
    int splits,
    int max_splits,
    int block_size,
    int num_q_heads,
    int num_kv_heads,
    int head_size,
    uint8_t kv_dtype_raw,
    bool int8_queries,
    float scale,
    mlx_array** out_attention,
    mlx_array** out_workspace) {
  if (out_attention) {
    *out_attention = nullptr;
  }
  if (out_workspace) {
    *out_workspace = nullptr;
  }
  if (!q_ptr || !k_pool_ptr || !v_pool_ptr || !k_scale_ptr || !v_scale_ptr ||
      !block_table_ptr || !workspace_ptr || !out_attention || !out_workspace) {
    return false;
  }

  try {
    using namespace mlx::core;
    using namespace mlx::core::fast;
    if (!cu::is_available()) {
      throw std::runtime_error("paged_prefill_attention_forward requires CUDA");
    }
    require_known_kv_dtype(kv_dtype_raw);
    const auto kv_dtype = static_cast<KvDtype>(kv_dtype_raw);

    const auto& q_raw = *reinterpret_cast<array*>(q_ptr);
    const auto& k_pool = *reinterpret_cast<array*>(k_pool_ptr);
    const auto& v_pool = *reinterpret_cast<array*>(v_pool_ptr);
    const auto& k_scale = *reinterpret_cast<array*>(k_scale_ptr);
    const auto& v_scale = *reinterpret_cast<array*>(v_scale_ptr);
    const auto& block_table = *reinterpret_cast<array*>(block_table_ptr);
    const auto& workspace = *reinterpret_cast<array*>(workspace_ptr);

    if (q_raw.ndim() != 3 || q_raw.shape(1) != num_q_heads ||
        q_raw.shape(2) != head_size) {
      throw std::invalid_argument(
          "[validator] [paged_prefill_attention] q must be [rows, num_q_heads, head_size]");
    }
    const int rows = q_raw.shape(0);

    auto s = to_stream(StreamOrDevice{});
    array q_bf16 =
        (q_raw.dtype() == bfloat16 && q_raw.flags().row_contiguous &&
         q_raw.offset() == 0)
            ? q_raw
            : contiguous(astype(q_raw, bfloat16, s), false, s);

    validate_paged_prefill_inputs(
        q_bf16, k_pool, v_pool, k_scale, v_scale, block_table, workspace,
        committed_tokens, rows, splits, max_splits, block_size, num_q_heads,
        num_kv_heads, head_size, kv_dtype, int8_queries, scale,
        "paged_prefill_attention");

    auto primitive = std::make_shared<PagedPrefillAttentionCuda>(
        s, committed_tokens, rows, splits, max_splits, block_size, num_q_heads,
        num_kv_heads, head_size, kv_dtype, int8_queries, scale);
    auto results = array::make_arrays(
        {Shape{rows, num_q_heads, head_size}, workspace.shape()},
        {bfloat16, float32}, std::move(primitive),
        {q_bf16, k_pool, v_pool, k_scale, v_scale, block_table, workspace});

    *out_attention =
        reinterpret_cast<mlx_array*>(new array(std::move(results[0])));
    *out_workspace =
        reinterpret_cast<mlx_array*>(new array(std::move(results[1])));
    return true;
  } catch (const std::exception& e) {
    mlx_trace_native_error("paged_prefill_attention_forward", e.what());
    return false;
  } catch (...) {
    mlx_trace_native_error(
        "paged_prefill_attention_forward", "unknown exception");
    return false;
  }
}

bool mlx_paged_prefill_mpp_builds() {
  return mlx::core::cu::is_available();
}

} // extern "C"

#endif // MLX_NODE_CUDA_ENABLED
