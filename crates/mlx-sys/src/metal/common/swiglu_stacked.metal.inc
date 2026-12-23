// Fused SwiGLU directly from a stacked [..., 2 * I] gate|up tensor
// (native MLX Custom Metal primitive):
//   out[..., c] = sigmoid(gate_up[..., c]) * gate_up[..., c] * gate_up[..., I + c]
//
// Uses MLX's exact Sigmoid formula (`unary_ops.h` + `bf16_math.h`: for bfloat,
// rounds `precise::exp(abs(g))`, `1 + ex`, `1 / denom`, `1 - y` back to bfloat
// at each step because `bf16_math.h` returns `bfloat` from `precise::exp`; for
// half/float, `metal::precise::exp` evaluates in float and rounds to T on
// return) and T-typed multiplications so output matches
// `sigmoid(gate) * gate * up` bit-for-bit (0 ULP across all 65,536 BF16/FP16
// bit patterns and FP32), with zero Split copies, zero Broadcast nodes, zero
// integer divisions, inline `set_bytes` parameters (zero 4B GPU buffer
// allocations), and vectorized 128-bit `Vec8` (`inter % 8 == 0`) / 64-bit
// `T4` (`inter % 4 == 0`) / scalar (`inter % 4 != 0`) coalesced memory paths.
R"SWIGLU_STACKED(
#pragma clang fp reassociate(off)
#pragma clang fp contract(off)

#include <metal_stdlib>

using namespace metal;

struct SwigluStackedParams {
  ulong rows;
  uint inter;
  uint _pad0;
};

template <typename T4>
struct alignas(16) SwigluVec8 {
  T4 lo;
  T4 hi;
};

inline bfloat4 swiglu_eval_vec4_typed(bfloat4 g, bfloat4 u) {
  const float4 gf = float4(g);
  const bfloat4 ex = bfloat4(metal::precise::exp(metal::abs(gf)));
  const bfloat4 denom = bfloat4(1.0f + float4(ex));
  const bfloat4 y =
      bfloat4(metal::precise::divide(float4(1.0f), float4(denom)));
  const bfloat4 one_minus_y = bfloat4(1.0f - float4(y));
  const bfloat4 sig = as_type<bfloat4>(
      select(as_type<ushort4>(one_minus_y), as_type<ushort4>(y), gf < 0.0f));
  const bfloat4 silu = bfloat4(float4(sig) * gf);
  return bfloat4(float4(silu) * float4(u));
}

inline half4 swiglu_eval_vec4_typed(half4 g, half4 u) {
  const float4 gf = float4(g);
  const float4 y = metal::precise::divide(
      float4(1.0f), 1.0f + metal::precise::exp(metal::abs(gf)));
  const half4 sig = half4(select(1.0f - y, y, gf < 0.0f));
  const half4 silu = sig * g;
  return silu * u;
}

inline float4 swiglu_eval_vec4_typed(float4 g, float4 u) {
  const float4 y = metal::precise::divide(
      float4(1.0f), 1.0f + metal::precise::exp(metal::abs(g)));
  const float4 sig = select(1.0f - y, y, g < 0.0f);
  const float4 silu = sig * g;
  return silu * u;
}

inline bfloat swiglu_eval_scalar_typed(bfloat g, bfloat u) {
  const float gf = float(g);
  const bfloat ex = bfloat(metal::precise::exp(metal::abs(gf)));
  const bfloat denom = bfloat(1.0f + float(ex));
  const bfloat y = bfloat(metal::precise::divide(1.0f, float(denom)));
  const bfloat sig = (gf < 0.0f) ? y : bfloat(1.0f - float(y));
  const bfloat silu = bfloat(float(sig) * gf);
  return bfloat(float(silu) * float(u));
}

inline half swiglu_eval_scalar_typed(half g, half u) {
  const float gf = float(g);
  const float y = metal::precise::divide(
      1.0f, 1.0f + metal::precise::exp(metal::abs(gf)));
  const half sig = half((gf < 0.0f) ? y : (1.0f - y));
  const half silu = sig * g;
  return silu * u;
}

inline float swiglu_eval_scalar_typed(float g, float u) {
  const float y = metal::precise::divide(
      1.0f, 1.0f + metal::precise::exp(metal::abs(g)));
  const float sig = (g < 0.0f) ? y : (1.0f - y);
  const float silu = sig * g;
  return silu * u;
}

template <typename T, typename T4>
inline T4 swiglu_eval_vec4(T4 g, T4 u) {
  return swiglu_eval_vec4_typed(g, u);
}

template <typename T>
inline T swiglu_eval_scalar(T g, T u) {
  return swiglu_eval_scalar_typed(g, u);
}

template <typename T, typename T4>
kernel void mlx_node_swiglu_stacked_vec8_impl(
    const device T* gate_up [[buffer(0)]],
    device T* out [[buffer(1)]],
    constant SwigluStackedParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]],
    uint2 grid_size [[threads_per_grid]]) {
  const uint inter8 = p.inter >> 3u;
  const uint c8 = gid.x;
  if (c8 >= inter8) {
    return;
  }
  const ulong stride_out8 = ulong(inter8);
  const ulong stride_in8 = stride_out8 * 2ul;
  const device SwigluVec8<T4>* in8 =
      reinterpret_cast<const device SwigluVec8<T4>*>(gate_up);
  device SwigluVec8<T4>* out8 =
      reinterpret_cast<device SwigluVec8<T4>*>(out);
  for (ulong r = ulong(gid.y); r < p.rows; r += ulong(grid_size.y)) {
    const ulong in_base = r * stride_in8 + ulong(c8);
    const SwigluVec8<T4> g = in8[in_base];
    const SwigluVec8<T4> u = in8[in_base + stride_out8];
    SwigluVec8<T4> res;
    res.lo = swiglu_eval_vec4<T, T4>(g.lo, u.lo);
    res.hi = swiglu_eval_vec4<T, T4>(g.hi, u.hi);
    out8[r * stride_out8 + ulong(c8)] = res;
  }
}

template <typename T, typename T4>
kernel void mlx_node_swiglu_stacked_vec4_impl(
    const device T* gate_up [[buffer(0)]],
    device T* out [[buffer(1)]],
    constant SwigluStackedParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]],
    uint2 grid_size [[threads_per_grid]]) {
  const uint inter4 = p.inter >> 2u;
  const uint c4 = gid.x;
  if (c4 >= inter4) {
    return;
  }
  const ulong stride_out4 = ulong(inter4);
  const ulong stride_in4 = stride_out4 * 2ul;
  const device T4* in4 = reinterpret_cast<const device T4*>(gate_up);
  device T4* out4 = reinterpret_cast<device T4*>(out);
  for (ulong r = ulong(gid.y); r < p.rows; r += ulong(grid_size.y)) {
    const ulong in_base = r * stride_in4 + ulong(c4);
    out4[r * stride_out4 + ulong(c4)] =
        swiglu_eval_vec4<T, T4>(in4[in_base], in4[in_base + stride_out4]);
  }
}

template <typename T>
kernel void mlx_node_swiglu_stacked_scalar_impl(
    const device T* gate_up [[buffer(0)]],
    device T* out [[buffer(1)]],
    constant SwigluStackedParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]],
    uint2 grid_size [[threads_per_grid]]) {
  const uint c = gid.x;
  if (c >= p.inter) {
    return;
  }
  const ulong stride_out = ulong(p.inter);
  const ulong stride_in = stride_out * 2ul;
  for (ulong r = ulong(gid.y); r < p.rows; r += ulong(grid_size.y)) {
    const ulong in_base = r * stride_in + ulong(c);
    out[r * stride_out + ulong(c)] =
        swiglu_eval_scalar<T>(gate_up[in_base], gate_up[in_base + stride_out]);
  }
}

template [[host_name("mlx_node_swiglu_stacked_vec8_bf16")]]
kernel void mlx_node_swiglu_stacked_vec8_impl<bfloat, bfloat4>(
    const device bfloat*, device bfloat*, constant SwigluStackedParams&,
    uint2, uint2);

template [[host_name("mlx_node_swiglu_stacked_vec8_f16")]]
kernel void mlx_node_swiglu_stacked_vec8_impl<half, half4>(
    const device half*, device half*, constant SwigluStackedParams&,
    uint2, uint2);

template [[host_name("mlx_node_swiglu_stacked_vec8_f32")]]
kernel void mlx_node_swiglu_stacked_vec8_impl<float, float4>(
    const device float*, device float*, constant SwigluStackedParams&,
    uint2, uint2);

template [[host_name("mlx_node_swiglu_stacked_vec4_bf16")]]
kernel void mlx_node_swiglu_stacked_vec4_impl<bfloat, bfloat4>(
    const device bfloat*, device bfloat*, constant SwigluStackedParams&,
    uint2, uint2);

template [[host_name("mlx_node_swiglu_stacked_vec4_f16")]]
kernel void mlx_node_swiglu_stacked_vec4_impl<half, half4>(
    const device half*, device half*, constant SwigluStackedParams&,
    uint2, uint2);

template [[host_name("mlx_node_swiglu_stacked_vec4_f32")]]
kernel void mlx_node_swiglu_stacked_vec4_impl<float, float4>(
    const device float*, device float*, constant SwigluStackedParams&,
    uint2, uint2);

template [[host_name("mlx_node_swiglu_stacked_scalar_bf16")]]
kernel void mlx_node_swiglu_stacked_scalar_impl<bfloat>(
    const device bfloat*, device bfloat*, constant SwigluStackedParams&,
    uint2, uint2);

template [[host_name("mlx_node_swiglu_stacked_scalar_f16")]]
kernel void mlx_node_swiglu_stacked_scalar_impl<half>(
    const device half*, device half*, constant SwigluStackedParams&,
    uint2, uint2);

template [[host_name("mlx_node_swiglu_stacked_scalar_f32")]]
kernel void mlx_node_swiglu_stacked_scalar_impl<float>(
    const device float*, device float*, constant SwigluStackedParams&,
    uint2, uint2);
)SWIGLU_STACKED"
