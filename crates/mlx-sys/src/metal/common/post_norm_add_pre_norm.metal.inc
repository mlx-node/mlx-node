// Fused sandwich norm boundary (native MLX Custom Metal primitive):
//   h      = T(float(x) + float(w_post * T(float(delta) * rsqrt(mean(delta^2) + eps_post))))
//   normed = w_pre * T(float(h) * rsqrt(mean(h^2) + eps_pre))
//
// Emits BOTH outputs (`h_out`, `normed`) in one threadgroup dispatch with:
//   - 128-bit coalesced `Vec8` (`2 x T4`) loads/stores when `axis % 8 == 0`
//     and `axis <= 8192` (e.g. Muse-Glimmer H=6656, Qwen H=5120/4096/8192),
//     keeping `delta` (pass 1 -> 2) and `h` (pass 2 -> 3) in registers with
//     zero loop overhead and bit-exact 8-element-per-thread grouping.
//   - 64/128-bit coalesced `T4` register-cached (`axis % 4 == 0 && axis <= 8192`)
//     and looped (`axis % 4 == 0 && axis > 8192`) kernels.
//   - Clean scalar fallback for `axis % 4 != 0`.
//   - Single-barrier per-reduction cross-simdgroup sum (2 barriers total vs 6),
//     using disjoint threadgroup reduction buffers for post-norm and pre-norm.
//   - Inline `constant PostNormAddPreNormParams&` via `set_bytes` (zero 4B GPU
//     buffer allocations per dispatch).
//   - Safe under in-place buffer donation (`h_out == x` and/or `normed == delta`).
R"POST_NORM(
#pragma clang fp reassociate(off)

#include <metal_stdlib>
#include <metal_simdgroup>

using namespace metal;

struct PostNormAddPreNormParams {
  uint rows;
  uint axis;
  float eps_post;
  float eps_pre;
};

template <typename T4>
struct alignas(16) PostNormVec8 {
  T4 lo;
  T4 hi;
};

template <typename T, typename T4>
kernel void mlx_node_post_norm_add_pre_norm_vec8_reg_impl(
    const device T* x [[buffer(0)]],
    const device T* delta [[buffer(1)]],
    const device T* w_post [[buffer(2)]],
    const device T* w_pre [[buffer(3)]],
    device T* h_out [[buffer(4)]],
    device T* normed [[buffer(5)]],
    constant PostNormAddPreNormParams& p [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tpg [[threadgroups_per_grid]],
    uint lid [[thread_position_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint num_sgs [[simdgroups_per_threadgroup]]) {
  const uint axis8 = p.axis >> 3u;
  const bool active = lid < axis8;

  const device PostNormVec8<T4>* x8 =
      reinterpret_cast<const device PostNormVec8<T4>*>(x);
  const device PostNormVec8<T4>* delta8 =
      reinterpret_cast<const device PostNormVec8<T4>*>(delta);
  const device PostNormVec8<T4>* w_post8 =
      reinterpret_cast<const device PostNormVec8<T4>*>(w_post);
  const device PostNormVec8<T4>* w_pre8 =
      reinterpret_cast<const device PostNormVec8<T4>*>(w_pre);
  device PostNormVec8<T4>* h8_out =
      reinterpret_cast<device PostNormVec8<T4>*>(h_out);
  device PostNormVec8<T4>* normed8 =
      reinterpret_cast<device PostNormVec8<T4>*>(normed);

  threadgroup float sg_sums_post[32];
  threadgroup float sg_sums_pre[32];

  const ulong total_rows = ulong(p.rows);
  const ulong row_step = ulong(tpg);

  for (ulong row = ulong(tgid); row < total_rows; row += row_step) {
    const ulong idx = row * ulong(axis8) + ulong(lid);

    PostNormVec8<T4> cached = {T4(T(0)), T4(T(0))};
    float acc_delta = 0.0f;
    if (active) {
      cached = delta8[idx];
      const float4 d0 = float4(cached.lo);
      const float4 d1 = float4(cached.hi);
      const float4 sq = d0 * d0 + d1 * d1;
      acc_delta = (sq.x + sq.y) + (sq.z + sq.w);
    }

    acc_delta = simd_sum(acc_delta);
    if (num_sgs > 1u) {
      if (lane == 0u) {
        sg_sums_post[sgid] = acc_delta;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      acc_delta = simd_sum(lane < num_sgs ? sg_sums_post[lane] : 0.0f);
    }
    const float inv_post =
        metal::precise::rsqrt(acc_delta / float(p.axis) + p.eps_post);

    float acc_h = 0.0f;
    if (active) {
      const PostNormVec8<T4> wp = w_post8[lid];
      const PostNormVec8<T4> xv = x8[idx];
      const T4 p0 = wp.lo * T4(float4(cached.lo) * inv_post);
      const T4 p1 = wp.hi * T4(float4(cached.hi) * inv_post);
      PostNormVec8<T4> ht;
      ht.lo = T4(float4(xv.lo) + float4(p0));
      ht.hi = T4(float4(xv.hi) + float4(p1));
      h8_out[idx] = ht;
      cached = ht;
      const float4 h0 = float4(ht.lo);
      const float4 h1 = float4(ht.hi);
      const float4 sq = h0 * h0 + h1 * h1;
      acc_h = (sq.x + sq.y) + (sq.z + sq.w);
    }

    acc_h = simd_sum(acc_h);
    if (num_sgs > 1u) {
      if (lane == 0u) {
        sg_sums_pre[sgid] = acc_h;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      acc_h = simd_sum(lane < num_sgs ? sg_sums_pre[lane] : 0.0f);
    }
    const float inv_pre =
        metal::precise::rsqrt(acc_h / float(p.axis) + p.eps_pre);

    if (active) {
      const PostNormVec8<T4> wr = w_pre8[lid];
      PostNormVec8<T4> outv;
      outv.lo = wr.lo * T4(float4(cached.lo) * inv_pre);
      outv.hi = wr.hi * T4(float4(cached.hi) * inv_pre);
      normed8[idx] = outv;
    }

    if (num_sgs > 1u && row + row_step < total_rows) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
}

template <typename T, typename T4>
kernel void mlx_node_post_norm_add_pre_norm_vec4_reg_impl(
    const device T* x [[buffer(0)]],
    const device T* delta [[buffer(1)]],
    const device T* w_post [[buffer(2)]],
    const device T* w_pre [[buffer(3)]],
    device T* h_out [[buffer(4)]],
    device T* normed [[buffer(5)]],
    constant PostNormAddPreNormParams& p [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tpg [[threadgroups_per_grid]],
    uint lid [[thread_position_in_threadgroup]],
    uint lsize [[threads_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint num_sgs [[simdgroups_per_threadgroup]]) {
  constexpr uint kMaxIters = 2u;
  const uint axis4 = p.axis >> 2u;

  const device T4* x4 = reinterpret_cast<const device T4*>(x);
  const device T4* delta4 = reinterpret_cast<const device T4*>(delta);
  const device T4* w_post4 = reinterpret_cast<const device T4*>(w_post);
  const device T4* w_pre4 = reinterpret_cast<const device T4*>(w_pre);
  device T4* h4_out = reinterpret_cast<device T4*>(h_out);
  device T4* normed4 = reinterpret_cast<device T4*>(normed);

  threadgroup float sg_sums_post[32];
  threadgroup float sg_sums_pre[32];

  const ulong total_rows = ulong(p.rows);
  const ulong row_step = ulong(tpg);

  for (ulong row = ulong(tgid); row < total_rows; row += row_step) {
    const ulong row_base4 = row * ulong(axis4);
    T4 cached[kMaxIters] = {T4(T(0)), T4(T(0))};
    float4 acc_delta4 = float4(0.0f);

#pragma unroll
    for (uint it = 0u; it < kMaxIters; ++it) {
      const uint c4 = lid + it * lsize;
      if (c4 < axis4) {
        const T4 dv = delta4[row_base4 + ulong(c4)];
        cached[it] = dv;
        const float4 df = float4(dv);
        acc_delta4 += df * df;
      }
    }

    float acc_delta =
        (acc_delta4.x + acc_delta4.y) + (acc_delta4.z + acc_delta4.w);
    acc_delta = simd_sum(acc_delta);
    if (num_sgs > 1u) {
      if (lane == 0u) {
        sg_sums_post[sgid] = acc_delta;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      acc_delta = simd_sum(lane < num_sgs ? sg_sums_post[lane] : 0.0f);
    }
    const float inv_post =
        metal::precise::rsqrt(acc_delta / float(p.axis) + p.eps_post);

    float4 acc_h4 = float4(0.0f);
#pragma unroll
    for (uint it = 0u; it < kMaxIters; ++it) {
      const uint c4 = lid + it * lsize;
      if (c4 < axis4) {
        const ulong idx = row_base4 + ulong(c4);
        const T4 post_v = w_post4[c4] * T4(float4(cached[it]) * inv_post);
        const T4 ht = T4(float4(x4[idx]) + float4(post_v));
        h4_out[idx] = ht;
        cached[it] = ht;
        const float4 hf = float4(ht);
        acc_h4 += hf * hf;
      }
    }

    float acc_h = (acc_h4.x + acc_h4.y) + (acc_h4.z + acc_h4.w);
    acc_h = simd_sum(acc_h);
    if (num_sgs > 1u) {
      if (lane == 0u) {
        sg_sums_pre[sgid] = acc_h;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      acc_h = simd_sum(lane < num_sgs ? sg_sums_pre[lane] : 0.0f);
    }
    const float inv_pre =
        metal::precise::rsqrt(acc_h / float(p.axis) + p.eps_pre);

#pragma unroll
    for (uint it = 0u; it < kMaxIters; ++it) {
      const uint c4 = lid + it * lsize;
      if (c4 < axis4) {
        normed4[row_base4 + ulong(c4)] =
            w_pre4[c4] * T4(float4(cached[it]) * inv_pre);
      }
    }

    if (num_sgs > 1u && row + row_step < total_rows) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
}

template <typename T, typename T4>
kernel void mlx_node_post_norm_add_pre_norm_vec4_loop_impl(
    const device T* x [[buffer(0)]],
    const device T* delta [[buffer(1)]],
    const device T* w_post [[buffer(2)]],
    const device T* w_pre [[buffer(3)]],
    device T* h_out [[buffer(4)]],
    device T* normed [[buffer(5)]],
    constant PostNormAddPreNormParams& p [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tpg [[threadgroups_per_grid]],
    uint lid [[thread_position_in_threadgroup]],
    uint lsize [[threads_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint num_sgs [[simdgroups_per_threadgroup]]) {
  const uint axis4 = p.axis >> 2u;

  const device T4* x4 = reinterpret_cast<const device T4*>(x);
  const device T4* delta4 = reinterpret_cast<const device T4*>(delta);
  const device T4* w_post4 = reinterpret_cast<const device T4*>(w_post);
  const device T4* w_pre4 = reinterpret_cast<const device T4*>(w_pre);
  device T4* h4_out = reinterpret_cast<device T4*>(h_out);
  device T4* normed4 = reinterpret_cast<device T4*>(normed);

  threadgroup float sg_sums_post[32];
  threadgroup float sg_sums_pre[32];

  const ulong total_rows = ulong(p.rows);
  const ulong row_step = ulong(tpg);

  for (ulong row = ulong(tgid); row < total_rows; row += row_step) {
    const ulong row_base4 = row * ulong(axis4);
    float4 acc_delta4 = float4(0.0f);
    for (uint c4 = lid; c4 < axis4; c4 += lsize) {
      const float4 df = float4(delta4[row_base4 + ulong(c4)]);
      acc_delta4 += df * df;
    }

    float acc_delta =
        (acc_delta4.x + acc_delta4.y) + (acc_delta4.z + acc_delta4.w);
    acc_delta = simd_sum(acc_delta);
    if (num_sgs > 1u) {
      if (lane == 0u) {
        sg_sums_post[sgid] = acc_delta;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      acc_delta = simd_sum(lane < num_sgs ? sg_sums_post[lane] : 0.0f);
    }
    const float inv_post =
        metal::precise::rsqrt(acc_delta / float(p.axis) + p.eps_post);

    float4 acc_h4 = float4(0.0f);
    for (uint c4 = lid; c4 < axis4; c4 += lsize) {
      const ulong idx = row_base4 + ulong(c4);
      const T4 post_v = w_post4[c4] * T4(float4(delta4[idx]) * inv_post);
      const T4 ht = T4(float4(x4[idx]) + float4(post_v));
      h4_out[idx] = ht;
      const float4 hf = float4(ht);
      acc_h4 += hf * hf;
    }

    float acc_h = (acc_h4.x + acc_h4.y) + (acc_h4.z + acc_h4.w);
    acc_h = simd_sum(acc_h);
    if (num_sgs > 1u) {
      if (lane == 0u) {
        sg_sums_pre[sgid] = acc_h;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      acc_h = simd_sum(lane < num_sgs ? sg_sums_pre[lane] : 0.0f);
    }
    const float inv_pre =
        metal::precise::rsqrt(acc_h / float(p.axis) + p.eps_pre);

    for (uint c4 = lid; c4 < axis4; c4 += lsize) {
      const ulong idx = row_base4 + ulong(c4);
      normed4[idx] = w_pre4[c4] * T4(float4(h4_out[idx]) * inv_pre);
    }

    if (num_sgs > 1u && row + row_step < total_rows) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
}

template <typename T>
kernel void mlx_node_post_norm_add_pre_norm_scalar_impl(
    const device T* x [[buffer(0)]],
    const device T* delta [[buffer(1)]],
    const device T* w_post [[buffer(2)]],
    const device T* w_pre [[buffer(3)]],
    device T* h_out [[buffer(4)]],
    device T* normed [[buffer(5)]],
    constant PostNormAddPreNormParams& p [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tpg [[threadgroups_per_grid]],
    uint lid [[thread_position_in_threadgroup]],
    uint lsize [[threads_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint num_sgs [[simdgroups_per_threadgroup]]) {
  threadgroup float sg_sums_post[32];
  threadgroup float sg_sums_pre[32];

  const ulong total_rows = ulong(p.rows);
  const ulong row_step = ulong(tpg);

  for (ulong row = ulong(tgid); row < total_rows; row += row_step) {
    const ulong row_base = row * ulong(p.axis);
    float acc_delta = 0.0f;
    for (uint c = lid; c < p.axis; c += lsize) {
      const float df = float(delta[row_base + ulong(c)]);
      acc_delta += df * df;
    }

    acc_delta = simd_sum(acc_delta);
    if (num_sgs > 1u) {
      if (lane == 0u) {
        sg_sums_post[sgid] = acc_delta;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      acc_delta = simd_sum(lane < num_sgs ? sg_sums_post[lane] : 0.0f);
    }
    const float inv_post =
        metal::precise::rsqrt(acc_delta / float(p.axis) + p.eps_post);

    float acc_h = 0.0f;
    for (uint c = lid; c < p.axis; c += lsize) {
      const ulong idx = row_base + ulong(c);
      const T post_v = w_post[c] * T(float(delta[idx]) * inv_post);
      const T ht = T(float(x[idx]) + float(post_v));
      h_out[idx] = ht;
      const float hf = float(ht);
      acc_h += hf * hf;
    }

    acc_h = simd_sum(acc_h);
    if (num_sgs > 1u) {
      if (lane == 0u) {
        sg_sums_pre[sgid] = acc_h;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      acc_h = simd_sum(lane < num_sgs ? sg_sums_pre[lane] : 0.0f);
    }
    const float inv_pre =
        metal::precise::rsqrt(acc_h / float(p.axis) + p.eps_pre);

    for (uint c = lid; c < p.axis; c += lsize) {
      const ulong idx = row_base + ulong(c);
      normed[idx] = w_pre[c] * T(float(h_out[idx]) * inv_pre);
    }

    if (num_sgs > 1u && row + row_step < total_rows) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
}

template [[host_name("mlx_node_post_norm_add_pre_norm_vec8_reg_bf16")]]
kernel void mlx_node_post_norm_add_pre_norm_vec8_reg_impl<bfloat, bfloat4>(
    const device bfloat*, const device bfloat*, const device bfloat*,
    const device bfloat*, device bfloat*, device bfloat*,
    constant PostNormAddPreNormParams&, uint, uint, uint, uint, uint, uint);

template [[host_name("mlx_node_post_norm_add_pre_norm_vec8_reg_f16")]]
kernel void mlx_node_post_norm_add_pre_norm_vec8_reg_impl<half, half4>(
    const device half*, const device half*, const device half*,
    const device half*, device half*, device half*,
    constant PostNormAddPreNormParams&, uint, uint, uint, uint, uint, uint);

template [[host_name("mlx_node_post_norm_add_pre_norm_vec8_reg_f32")]]
kernel void mlx_node_post_norm_add_pre_norm_vec8_reg_impl<float, float4>(
    const device float*, const device float*, const device float*,
    const device float*, device float*, device float*,
    constant PostNormAddPreNormParams&, uint, uint, uint, uint, uint, uint);

template [[host_name("mlx_node_post_norm_add_pre_norm_vec4_reg_bf16")]]
kernel void mlx_node_post_norm_add_pre_norm_vec4_reg_impl<bfloat, bfloat4>(
    const device bfloat*, const device bfloat*, const device bfloat*,
    const device bfloat*, device bfloat*, device bfloat*,
    constant PostNormAddPreNormParams&, uint, uint, uint, uint, uint, uint, uint);

template [[host_name("mlx_node_post_norm_add_pre_norm_vec4_reg_f16")]]
kernel void mlx_node_post_norm_add_pre_norm_vec4_reg_impl<half, half4>(
    const device half*, const device half*, const device half*,
    const device half*, device half*, device half*,
    constant PostNormAddPreNormParams&, uint, uint, uint, uint, uint, uint, uint);

template [[host_name("mlx_node_post_norm_add_pre_norm_vec4_reg_f32")]]
kernel void mlx_node_post_norm_add_pre_norm_vec4_reg_impl<float, float4>(
    const device float*, const device float*, const device float*,
    const device float*, device float*, device float*,
    constant PostNormAddPreNormParams&, uint, uint, uint, uint, uint, uint, uint);

template [[host_name("mlx_node_post_norm_add_pre_norm_vec4_loop_bf16")]]
kernel void mlx_node_post_norm_add_pre_norm_vec4_loop_impl<bfloat, bfloat4>(
    const device bfloat*, const device bfloat*, const device bfloat*,
    const device bfloat*, device bfloat*, device bfloat*,
    constant PostNormAddPreNormParams&, uint, uint, uint, uint, uint, uint, uint);

template [[host_name("mlx_node_post_norm_add_pre_norm_vec4_loop_f16")]]
kernel void mlx_node_post_norm_add_pre_norm_vec4_loop_impl<half, half4>(
    const device half*, const device half*, const device half*,
    const device half*, device half*, device half*,
    constant PostNormAddPreNormParams&, uint, uint, uint, uint, uint, uint, uint);

template [[host_name("mlx_node_post_norm_add_pre_norm_vec4_loop_f32")]]
kernel void mlx_node_post_norm_add_pre_norm_vec4_loop_impl<float, float4>(
    const device float*, const device float*, const device float*,
    const device float*, device float*, device float*,
    constant PostNormAddPreNormParams&, uint, uint, uint, uint, uint, uint, uint);

template [[host_name("mlx_node_post_norm_add_pre_norm_scalar_bf16")]]
kernel void mlx_node_post_norm_add_pre_norm_scalar_impl<bfloat>(
    const device bfloat*, const device bfloat*, const device bfloat*,
    const device bfloat*, device bfloat*, device bfloat*,
    constant PostNormAddPreNormParams&, uint, uint, uint, uint, uint, uint, uint);

template [[host_name("mlx_node_post_norm_add_pre_norm_scalar_f16")]]
kernel void mlx_node_post_norm_add_pre_norm_scalar_impl<half>(
    const device half*, const device half*, const device half*,
    const device half*, device half*, device half*,
    constant PostNormAddPreNormParams&, uint, uint, uint, uint, uint, uint, uint);

template [[host_name("mlx_node_post_norm_add_pre_norm_scalar_f32")]]
kernel void mlx_node_post_norm_add_pre_norm_scalar_impl<float>(
    const device float*, const device float*, const device float*,
    const device float*, device float*, device float*,
    constant PostNormAddPreNormParams&, uint, uint, uint, uint, uint, uint, uint);
)POST_NORM"
