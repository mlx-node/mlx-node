R"cuda(
#include <cuda_bf16.h>

struct KvTailCopyParams {
  long long src_strides[4];
  long long dst_strides[4];
  int elems;
};

extern "C" __global__ void mlx_kv_window_tail_cuda_kernel(
    const nv_bfloat16* src_k, const nv_bfloat16* src_v,
    nv_bfloat16* dst_k, nv_bfloat16* dst_v,
    KvTailCopyParams params_k, KvTailCopyParams params_v, int rows, int offset,
    int dims) {
  const int tensor = blockIdx.y;
  const int flat = blockIdx.x * blockDim.x + threadIdx.x;
  const auto& params = tensor == 0 ? params_k : params_v;
  const int elems = params.elems;
  if (flat >= elems) {
    return;
  }
  const int d = flat % dims;
  const int t = (flat / dims) % rows;
  const int h = flat / (dims * rows);
  const long long src_offset = h * params.src_strides[1] +
      t * params.src_strides[2] + d * params.src_strides[3];
  const long long dst_offset = h * params.dst_strides[1] +
      (t + offset) * params.dst_strides[2] + d * params.dst_strides[3];
  if (tensor == 0) {
    dst_k[dst_offset] = src_k[src_offset];
  } else {
    dst_v[dst_offset] = src_v[src_offset];
  }
}

struct KvTailBatchedParams {
  nv_bfloat16* dst_k[8];
  nv_bfloat16* dst_v[8];
  long long dst_k_s1[8];
  long long dst_k_s2[8];
  long long dst_k_s3[8];
  long long dst_v_s1[8];
  long long dst_v_s2[8];
  long long dst_v_s3[8];
  long long src_k_strides[4];
  long long src_v_strides[4];
  int offset[8];
  int elems_per_lane;
  int rows;
  int dims;
  int _pad;
};

extern "C" __global__ void mlx_kv_window_tail_batched_cuda_kernel(
    const nv_bfloat16* src_k,
    const nv_bfloat16* src_v,
    KvTailBatchedParams params) {
  const int lane = blockIdx.z;
  const int tensor = blockIdx.y;
  const int flat = blockIdx.x * blockDim.x + threadIdx.x;
  if (flat >= params.elems_per_lane) {
    return;
  }
  const int dims = params.dims;
  const int rows = params.rows;
  const int d = flat % dims;
  const int t = (flat / dims) % rows;
  const int h = flat / (dims * rows);
  if (tensor == 0) {
    const long long src_off = lane * params.src_k_strides[0] +
        h * params.src_k_strides[1] + t * params.src_k_strides[2] +
        d * params.src_k_strides[3];
    const long long dst_off = h * params.dst_k_s1[lane] +
        (t + params.offset[lane]) * params.dst_k_s2[lane] +
        d * params.dst_k_s3[lane];
    params.dst_k[lane][dst_off] = src_k[src_off];
  } else {
    const long long src_off = lane * params.src_v_strides[0] +
        h * params.src_v_strides[1] + t * params.src_v_strides[2] +
        d * params.src_v_strides[3];
    const long long dst_off = h * params.dst_v_s1[lane] +
        (t + params.offset[lane]) * params.dst_v_s2[lane] +
        d * params.dst_v_s3[lane];
    params.dst_v[lane][dst_off] = src_v[src_off];
  }
}
)cuda"
