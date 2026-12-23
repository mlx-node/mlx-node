// Universal Tiled64 bfloat16 K-quant prefill GEMM on the Metal 4 tensor op
// (NAX): BM = 128, BN = 64, BK = 64, WM = 4, WN = 1, M-major grid,
// double-buffered FP16 B-stage (1 threadgroup barrier per BK = 64 step) with
// register prefetch overlapped with matmul2d, and coalesced TG-staged stores.
//
// Standalone pure-Metal header (zero MLX header dependencies). Included from
// kquant_prefill_nax.metal (compiled with `-std=metal4.0 -O3` for plain stores
// and `-std=metal4.0 -O3 -fno-fast-math -DKQUANT_PREFILL_EPILOGUES=1` for
// residual / SwiGLU epilogues). Serves all 17 Tiled64 formats (15 K-quant / IQ
// + a4g64 + a8g64) and the 7 epilogue modes at M >= 65.
#pragma once
#pragma clang fp reassociate(off)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wshift-count-negative"

#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include <metal_simdgroup>
#include <metal_stdlib>

using namespace metal;

#include "kquant_m8_nax.h"

namespace kq_prefill {

using namespace metal;
using namespace mpp::tensor_ops;
using namespace kq_m8;

constant constexpr int KQ_EP_NONE = 0;
constant constexpr int KQ_EP_RESIDUAL = 1;
constant constexpr int KQ_EP_SWIGLU = 2;
constant constexpr int KQ_EP_BIAS = 3;
constant constexpr int KQ_EP_BIAS_GELU_APPROX = 4;

constant constexpr ushort kPrefillBM = 128;
constant constexpr ushort kPrefillBN = 64;
constant constexpr ushort kPrefillBK = 64;
constant constexpr ushort kPrefillSGRows = 32;
constant constexpr ushort kPrefillThreads = 128;
constant constexpr uint kPrefillStage = kPrefillBN * kPrefillBK; // 4096 halfs
constant constexpr uint kPrefillWalkM = 16u;

constant constexpr uint KQ_LORA_FLAG_HAS_BIAS = 1u;
constant constexpr uint KQ_LORA_FLAG_EMIT_BF16 = 2u;

// Parameter block for fused LoRA Up and/or fused fc1 -> fc2 INT8 emission
// (`[[buffer(11)]]`, 16 bytes; must match `mlx_kquant_metal.cpp`).
struct KQPrefillLoraParams {
  uint R;
  uint h_stride;
  uint M_pad;
  uint flags;
};

// Pure-Metal bfloat16 store epilogue ops matching MLX's Add / Multiply /
// Sigmoid (`unary_ops.h` + `bf16_math.h`) bit-for-bit even under `-O3`
// (without file-wide `-fno-fast-math`).
METAL_FUNC bfloat kq_bf16_sigmoid(bfloat x) {
#pragma clang fp reassociate(off)
#pragma clang fp contract(off)
  const bfloat ex = bfloat(metal::precise::exp(metal::abs(float(x))));
  const bfloat denom = bfloat(1.0f + float(ex));
  const bfloat y = bfloat(metal::precise::divide(1.0f, float(denom)));
  return (float(x) < 0.0f) ? y : bfloat(1.0f - float(y));
}

METAL_FUNC bfloat kq_bf16_residual(bfloat a, bfloat v) {
#pragma clang fp reassociate(off)
#pragma clang fp contract(off)
  return bfloat(float(a) + float(v));
}

METAL_FUNC bfloat kq_bf16_swiglu(bfloat a, bfloat v) {
#pragma clang fp reassociate(off)
#pragma clang fp contract(off)
  const bfloat s = kq_bf16_sigmoid(a);
  return bfloat(float(bfloat(float(s) * float(a))) * float(v));
}

METAL_FUNC float4 kq_gelu_approx4(float4 v) {
#pragma clang fp reassociate(off)
#pragma clang fp contract(off)
  const float4 inner = 0.7978845608028654f * (v + 0.044715f * v * v * v);
  return 0.5f * v * (1.0f + metal::precise::tanh(inner));
}

// Per-64 symmetric INT8 activation quantization across the 8 contiguous lanes
// owning one 64-column row (`lane_c = (simd_lane & 7) * 8`). Matches
// `qwen4_tiled64_int8_quantize` bit-for-bit (0 B TG mem, 0 barriers, 3
// `simd_shuffle_xor` instructions across bits 0..2 of `simd_lane`).
METAL_FUNC void kq_quantize_g64_8(
    bfloat4 b0,
    bfloat4 b1,
    thread uint2& out_q,
    thread uint& out_sa_bits) {
#pragma clang fp reassociate(off)
#pragma clang fp contract(off)
  const ushort4 u0 = as_type<ushort4>(b0);
  const ushort4 u1 = as_type<ushort4>(b1);
  const bool4 nf0 = (u0 & ushort4(0x7f80u)) == ushort4(0x7f80u);
  const bool4 nf1 = (u1 & ushort4(0x7f80u)) == ushort4(0x7f80u);
  const float4 f0 = float4(b0);
  const float4 f1 = float4(b1);
  const float4 a0 = select(fabs(f0), float4(0.0f), nf0);
  const float4 a1 = select(fabs(f1), float4(0.0f), nf1);
  const float4 am = max(a0, a1);
  float ax = max(max(am.x, am.y), max(am.z, am.w));
  uint nf = (any(nf0) || any(nf1)) ? 1u : 0u;

  ax = max(ax, simd_shuffle_xor(ax, ushort(1)));
  nf |= simd_shuffle_xor(nf, ushort(1));
  ax = max(ax, simd_shuffle_xor(ax, ushort(2)));
  nf |= simd_shuffle_xor(nf, ushort(2));
  ax = max(ax, simd_shuffle_xor(ax, ushort(4)));
  nf |= simd_shuffle_xor(nf, ushort(4));

  const bool any_nf = (nf != 0u);
  const bool coded = (!any_nf) && (ax > 0x1p-100f);
  const float scale = coded ? metal::precise::divide(ax, 127.0f) : 0.0f;
  const float inv = coded ? metal::precise::divide(127.0f, ax) : 0.0f;

  const char4 q0 = coded
      ? char4(int4(clamp(rint(f0 * inv), -127.0f, 127.0f)))
      : char4(0);
  const char4 q1 = coded
      ? char4(int4(clamp(rint(f1 * inv), -127.0f, 127.0f)))
      : char4(0);
  out_q = uint2(as_type<uint>(q0), as_type<uint>(q1));
  out_sa_bits = any_nf ? 0x7fc00000u : as_type<uint>(scale);
}

constant constexpr ushort kPrefillLoraHalfRows = 16;

template <typename AccT>
METAL_FUNC void kq_add_lora_half_to_sg_buf(
    thread const AccT& lora_acc,
    threadgroup bfloat* sg_buf,
    uint row_off) {
#pragma unroll
  for (ushort i = 0; i < lora_acc.get_capacity(); ++i) {
    if (!lora_acc.is_valid_element(i)) {
      continue;
    }
    const auto idx = lora_acc.get_multidimensional_index(i);
    const uint off = (row_off + uint(idx[1])) * kPrefillBN + uint(idx[0]);
    sg_buf[off] = bfloat(float(sg_buf[off]) + float(lora_acc[i]));
  }
}

METAL_FUNC void kq_apply_lora_up_sg_buf(
    const device bfloat* lora_h,
    const device bfloat* lora_up,
    threadgroup bfloat* sg_buf,
    uint out_base,
    uint sg_rows,
    bool full_window,
    uint out_origin,
    uint R,
    uint h_ld) {
  device bfloat* h_sg =
      const_cast<device bfloat*>(lora_h) + ulong(out_base) * ulong(h_ld);
  device bfloat* u_sg =
      const_cast<device bfloat*>(lora_up) + ulong(out_origin) * ulong(R);

  if (full_window && R == 64u) {
    constexpr auto desc = matmul2d_descriptor(
        kPrefillLoraHalfRows,
        kPrefillBN,
        64,
        false,
        true,
        false,
        matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<1>> op;
    auto tU =
        tensor(u_sg, extents<int, 64, kPrefillBN>(), array<int, 2>{1, 64});
#pragma clang loop unroll(disable)
    for (uint rh = 0u; rh < 2u; ++rh) {
      const uint row_off = rh * kPrefillLoraHalfRows;
      device bfloat* h_half = h_sg + ulong(row_off) * ulong(h_ld);
      auto tH = tensor(
          h_half,
          extents<int, 64, kPrefillLoraHalfRows>(),
          array<int, 2>{1, int(h_ld)});
      auto lora_acc = op.template get_destination_cooperative_tensor<
          decltype(tH),
          decltype(tU),
          float>();
      op.run(tH, tU, lora_acc);
      kq_add_lora_half_to_sg_buf(lora_acc, sg_buf, row_off);
    }
    return;
  }

  if (full_window && R >= 16u && (R & 15u) == 0u) {
    constexpr auto desc_set = matmul2d_descriptor(
        kPrefillLoraHalfRows,
        kPrefillBN,
        16,
        false,
        true,
        false,
        matmul2d_descriptor::mode::multiply);
    constexpr auto desc_acc = matmul2d_descriptor(
        kPrefillLoraHalfRows,
        kPrefillBN,
        16,
        false,
        true,
        false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_set, execution_simdgroups<1>> op_set;
    matmul2d<desc_acc, execution_simdgroups<1>> op_acc;
    auto u_proto = tensor(
        u_sg, extents<int, 16, kPrefillBN>(), array<int, 2>{1, int(R)});
#pragma clang loop unroll(disable)
    for (uint rh = 0u; rh < 2u; ++rh) {
      const uint row_off = rh * kPrefillLoraHalfRows;
      device bfloat* h_half = h_sg + ulong(row_off) * ulong(h_ld);
      auto a_proto = tensor(
          h_half,
          extents<int, 16, kPrefillLoraHalfRows>(),
          array<int, 2>{1, int(h_ld)});
      auto lora_acc = op_set.template get_destination_cooperative_tensor<
          decltype(a_proto),
          decltype(u_proto),
          float>();
      for (uint k = 0u; k < R; k += 16u) {
        auto tH = tensor(
            h_half + k,
            extents<int, 16, kPrefillLoraHalfRows>(),
            array<int, 2>{1, int(h_ld)});
        auto tU = tensor(
            u_sg + k,
            extents<int, 16, kPrefillBN>(),
            array<int, 2>{1, int(R)});
        if (k == 0u) {
          op_set.run(tH, tU, lora_acc);
        } else {
          op_acc.run(tH, tU, lora_acc);
        }
      }
      kq_add_lora_half_to_sg_buf(lora_acc, sg_buf, row_off);
    }
    return;
  }

  if (R > 0u) {
    constexpr auto desc = matmul2d_descriptor(
        kPrefillLoraHalfRows,
        kPrefillBN,
        static_cast<int>(dynamic_extent),
        false,
        true,
        false,
        matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<1>> op;
    auto tU = tensor<device bfloat, dextents<int, 2>, tensor_inline>(
        u_sg,
        dextents<int, 2>{int(R), int(kPrefillBN)},
        array<int, 2>{1, int(R)});
#pragma clang loop unroll(disable)
    for (uint rh = 0u; rh < 2u; ++rh) {
      const uint row_off = rh * kPrefillLoraHalfRows;
      const uint r_cur = full_window
          ? uint(kPrefillLoraHalfRows)
          : (sg_rows > row_off
                 ? min(uint(kPrefillLoraHalfRows), sg_rows - row_off)
                 : 0u);
      if (r_cur == 0u) {
        break;
      }
      device bfloat* h_half = h_sg + ulong(row_off) * ulong(h_ld);
      auto tH = tensor<device bfloat, dextents<int, 2>, tensor_inline>(
          h_half,
          dextents<int, 2>{int(R), int(r_cur)},
          array<int, 2>{1, int(h_ld)});
      auto lora_acc = op.template get_destination_cooperative_tensor<
          decltype(tH),
          decltype(tU),
          float>();
      op.run(tH, tU, lora_acc);
      kq_add_lora_half_to_sg_buf(lora_acc, sg_buf, row_off);
    }
  }
}

// Decode a packed pair word (code0 at bits 0..15, code1 at bits 16..31) via
// IEEE-754 FP16 mantissa bit-OR: 0x6400 is half(1024.0), whose ULP is 1.0,
// so OR-ing any unsigned code in 0..255 into bits 0..7 yields 1024 + code
// exactly. Subtracting (1024 + Zero) yields (code - Zero) exactly in half.
template <int Zero>
METAL_FUNC half2 staged_linear_pair(uint pair, float s, float m) {
  const float2 code = float2(
      as_type<half2>(pair | 0x64006400u) - half2(half(1024 + Zero)));
  if constexpr (Zero != 0) {
    return half2(code * s);
  } else {
    return half2(fma(code, float2(s), float2(m)));
  }
}

// Per-format minimal-register companion state for Tiled64 prefill.
// Pre-offsets the tile's scale/bias pointers once before the K loop so the
// hot loop carries zero unused fields (no sc2 except Q2K, no live Coef across
// matmul2d, and no per-step tile divisions).
template <Format F, int scale_shift, int group_size>
struct PrefillMetaSelect;

// Q4K / Q5K: 16 scale bytes + half2 (d, dmin) per 256-value super-block.
template <int scale_shift, int group_size>
struct PrefillMetaQ45 {
  const device uint8_t* ts;
  const device half* tb;
  uint4 sc;
  half2 d;

  METAL_FUNC void init(
      const device uint8_t* scales,
      const device half* biases,
      uint tile,
      uint col,
      uint K) {
    const ulong base = ulong(tile) * (K / 256u) * 64u + col;
    ts = scales + base * 16u;
    tb = biases + base * 2u;
    load_sb(0u);
  }
  METAL_FUNC void load_sb(uint sb) {
    sc = *reinterpret_cast<const device uint4*>(ts + ulong(sb) * 64u * 16u);
    d = *reinterpret_cast<const device half2*>(tb + ulong(sb) * 64u * 2u);
  }
  METAL_FUNC Coef coef(uint u) const {
    const uint j = u & 7u;
    const uint sm = (sc[j >> 1] >> (16u * (j & 1u))) & 0xFFFFu;
    Coef c;
    c.s = float2(kq_shift_scale<scale_shift>(float(d.x) * float(sm & 0xFFu)));
    c.m = float2(-(float(d.y) * float(sm >> 8)));
    return c;
  }
};
template <int scale_shift, int group_size>
struct PrefillMetaSelect<Q4K, scale_shift, group_size> {
  typedef PrefillMetaQ45<scale_shift, group_size> type;
};
template <int scale_shift, int group_size>
struct PrefillMetaSelect<Q5K, scale_shift, group_size> {
  typedef PrefillMetaQ45<scale_shift, group_size> type;
};

// Q2K: 32 scale bytes (16 (sc, m) pairs) + half2 (d, dmin) per super-block.
template <int scale_shift, int group_size>
struct PrefillMetaQ2K {
  const device uint8_t* ts;
  const device half* tb;
  uint4 sc0;
  uint4 sc1;
  half2 d;

  METAL_FUNC void init(
      const device uint8_t* scales,
      const device half* biases,
      uint tile,
      uint col,
      uint K) {
    const ulong base = ulong(tile) * (K / 256u) * 64u + col;
    ts = scales + base * 32u;
    tb = biases + base * 2u;
    load_sb(0u);
  }
  METAL_FUNC void load_sb(uint sb) {
    const device uint4* p =
        reinterpret_cast<const device uint4*>(ts + ulong(sb) * 64u * 32u);
    sc0 = p[0];
    sc1 = p[1];
    d = *reinterpret_cast<const device half2*>(tb + ulong(sb) * 64u * 2u);
  }
  METAL_FUNC Coef coef(uint u) const {
    const uint j = u & 7u;
    const uint pairs = j < 4u ? sc0[j] : sc1[j - 4u];
    const float dd = float(d.x);
    const float mm = float(d.y);
    Coef c;
    c.s = float2(
        kq_shift_scale<scale_shift>(dd * float(pairs & 0xFFu)),
        kq_shift_scale<scale_shift>(dd * float((pairs >> 16) & 0xFFu)));
    c.m = float2(
        -(mm * float((pairs >> 8) & 0xFFu)), -(mm * float(pairs >> 24)));
    return c;
  }
};
template <int scale_shift, int group_size>
struct PrefillMetaSelect<Q2K, scale_shift, group_size> {
  typedef PrefillMetaQ2K<scale_shift, group_size> type;
};

// Q6K / Q3K: 16 int8 scales + half d per super-block (Zero folded in stage32).
template <int scale_shift, int group_size>
struct PrefillMetaQ36 {
  const device uint8_t* ts;
  const device half* tb;
  uint4 sc;
  half d;

  METAL_FUNC void init(
      const device uint8_t* scales,
      const device half* biases,
      uint tile,
      uint col,
      uint K) {
    const ulong base = ulong(tile) * (K / 256u) * 64u + col;
    ts = scales + base * 16u;
    tb = biases + base;
    load_sb(0u);
  }
  METAL_FUNC void load_sb(uint sb) {
    sc = *reinterpret_cast<const device uint4*>(ts + ulong(sb) * 64u * 16u);
    d = tb[ulong(sb) * 64u];
  }
  METAL_FUNC Coef coef(uint u) const {
    const uint j = u & 7u;
    const uint pair = (sc[j >> 1] >> (16u * (j & 1u))) & 0xFFFFu;
    const float dd = float(d);
    Coef c;
    c.s = float2(
        kq_shift_scale<scale_shift>(dd * float(as_type<char>(uchar(pair & 0xFFu)))),
        kq_shift_scale<scale_shift>(dd * float(as_type<char>(uchar(pair >> 8)))));
    c.m = float2(0.0f);
    return c;
  }
};
template <int scale_shift, int group_size>
struct PrefillMetaSelect<Q6K, scale_shift, group_size> {
  typedef PrefillMetaQ36<scale_shift, group_size> type;
};
template <int scale_shift, int group_size>
struct PrefillMetaSelect<Q3K, scale_shift, group_size> {
  typedef PrefillMetaQ36<scale_shift, group_size> type;
};

// IQ4XS / IQ3S8: 8 int8 scales + half d per super-block.
template <int scale_shift, int group_size>
struct PrefillMetaInt8Sb {
  const device uint8_t* ts;
  const device half* tb;
  uint2 sc;
  half d;

  METAL_FUNC void init(
      const device uint8_t* scales,
      const device half* biases,
      uint tile,
      uint col,
      uint K) {
    const ulong base = ulong(tile) * (K / 256u) * 64u + col;
    ts = scales + base * 8u;
    tb = biases + base;
    load_sb(0u);
  }
  METAL_FUNC void load_sb(uint sb) {
    sc = *reinterpret_cast<const device uint2*>(ts + ulong(sb) * 64u * 8u);
    d = tb[ulong(sb) * 64u];
  }
  METAL_FUNC Coef coef(uint u) const {
    const uint j = u & 7u;
    const uint byte = (sc[j >> 2] >> (8u * (j & 3u))) & 0xFFu;
    Coef c;
    c.s = float2(kq_shift_scale<scale_shift>(
        float(d) * float(as_type<char>(uchar(byte)))));
    c.m = float2(0.0f);
    return c;
  }
};
template <int scale_shift, int group_size>
struct PrefillMetaSelect<IQ4XS, scale_shift, group_size> {
  typedef PrefillMetaInt8Sb<scale_shift, group_size> type;
};
template <int scale_shift, int group_size>
struct PrefillMetaSelect<IQ3S8, scale_shift, group_size> {
  typedef PrefillMetaInt8Sb<scale_shift, group_size> type;
};

// IQ4NL: 1 int8 scale + 1 half d per 32-value unit (no super-block sharing).
template <int scale_shift, int group_size>
struct PrefillMetaIQ4NL {
  const device uint8_t* ts;
  const device half* tb;
  uint8_t sc_byte;
  half d;

  METAL_FUNC void init(
      const device uint8_t* scales,
      const device half* biases,
      uint tile,
      uint col,
      uint K,
      uint gi) {
    const ulong base = ulong(tile) * (K / 32u) * 64u + col;
    ts = scales + base;
    tb = biases + base;
    load_unit(gi);
  }
  METAL_FUNC void load_unit(uint u) {
    sc_byte = ts[ulong(u) * 64u];
    d = tb[ulong(u) * 64u];
  }
  METAL_FUNC Coef coef(uint) const {
    Coef c;
    c.s = float2(kq_shift_scale<scale_shift>(
        float(d) * float(as_type<char>(sc_byte))));
    c.m = float2(0.0f);
    return c;
  }
};
template <int scale_shift, int group_size>
struct PrefillMetaSelect<IQ4NL, scale_shift, group_size> {
  typedef PrefillMetaIQ4NL<scale_shift, group_size> type;
};

// A4 / A8 (MLX affine, group_size = 64 -> sr = 4 bf16 scales + 4 bf16 biases).
template <int scale_shift, int group_size>
struct PrefillMetaAffine {
  static constexpr constant uint sr = 256u / uint(group_size);
  static_assert(sr == 4u, "Tiled64 affine prefill expects group_size == 64");
  const device uint8_t* ts;
  const device half* tb;
  uint2 sc;
  uint2 bi;

  METAL_FUNC void init(
      const device uint8_t* scales,
      const device half* biases,
      uint tile,
      uint col,
      uint K) {
    const ulong base = ulong(tile) * (K / 256u) * 64u + col;
    ts = scales + base * (2u * sr);
    tb = biases + base * sr;
    load_sb(0u);
  }
  METAL_FUNC void load_sb(uint sb) {
    sc = *reinterpret_cast<const device uint2*>(
        ts + ulong(sb) * 64u * (2u * sr));
    bi = *reinterpret_cast<const device uint2*>(tb + ulong(sb) * 64u * sr);
  }
  METAL_FUNC Coef coef(uint u) const {
    const uint e = ((u * 32u) / uint(group_size)) % sr;
    Coef c;
    c.s = float2(kq_bf16_to_float(
        uint16_t((sc[e >> 1] >> (16u * (e & 1u))) & 0xFFFFu)));
    c.m = float2(kq_bf16_to_float(
        uint16_t((bi[e >> 1] >> (16u * (e & 1u))) & 0xFFFFu)));
    return c;
  }
};
template <int scale_shift, int group_size>
struct PrefillMetaSelect<A4, scale_shift, group_size> {
  typedef PrefillMetaAffine<scale_shift, group_size> type;
};
template <int scale_shift, int group_size>
struct PrefillMetaSelect<A8, scale_shift, group_size> {
  typedef PrefillMetaAffine<scale_shift, group_size> type;
};

// 7 grid formats: half d per super-block + per-unit companion bytes into cur.sc.
template <Format F, int scale_shift, int group_size>
struct PrefillMetaGrid {
  static constexpr constant uint per = sb_scale_bytes<F>();
  static constexpr constant uint per_u = per / 8u;
  const device uint8_t* ts;
  const device half* tb;
  half d;

  METAL_FUNC void init(
      const device uint8_t* scales,
      const device half* biases,
      uint tile,
      uint col,
      uint K) {
    const ulong base = ulong(tile) * (K / 256u) * 64u + col;
    ts = scales + base * per;
    tb = biases + base;
    load_sb(0u);
  }
  METAL_FUNC void load_sb(uint sb) {
    d = tb[ulong(sb) * 64u];
  }
  METAL_FUNC uint companion(uint u) const {
    return kq_grid_companion<grid_kind<F>()>(
        ts + ulong(u >> 3u) * 64u * per + ulong(u & 7u) * per_u);
  }
  METAL_FUNC Coef coef(uint) const {
    Coef c;
    c.s = float2(float(d));
    c.m = float2(0.0f);
    return c;
  }
};

#define KQ_PREFILL_GRID_META(F)                                         \
  template <int scale_shift, int group_size>                            \
  struct PrefillMetaSelect<F, scale_shift, group_size> {                \
    typedef PrefillMetaGrid<F, scale_shift, group_size> type;           \
  };
KQ_PREFILL_GRID_META(IQ2XXS)
KQ_PREFILL_GRID_META(IQ2XS)
KQ_PREFILL_GRID_META(IQ2S)
KQ_PREFILL_GRID_META(IQ3XXS)
KQ_PREFILL_GRID_META(IQ1S)
KQ_PREFILL_GRID_META(IQ1M)
KQ_PREFILL_GRID_META(IQ3S)
#undef KQ_PREFILL_GRID_META

// One thread's 32-value weight unit dequantized into `dst` (32 halfs), each
// value rounded once from fp32.
template <Format F, int scale_shift>
METAL_FUNC void stage32_prefill(
    typename Codes<F>::W w,
    Coef c,
    threadgroup const half2* tl,
    threadgroup half* dst,
    KQGridTgTables grid) {
  if constexpr (is_grid<F>()) {
    float v[32];
    kq_grid_decode32<grid_kind<F>(), scale_shift>(w, c.s.x, v, grid);
#pragma unroll
    for (ushort j = 0; j < 4; ++j) {
      *reinterpret_cast<threadgroup half4*>(dst + 8 * j) =
          half4(v[8 * j], v[8 * j + 1], v[8 * j + 2], v[8 * j + 3]);
      *reinterpret_cast<threadgroup half4*>(dst + 8 * j + 4) =
          half4(v[8 * j + 4], v[8 * j + 5], v[8 * j + 6], v[8 * j + 7]);
    }
  } else if constexpr (F == IQ4XS || F == IQ4NL) {
    const float s = c.s.x;
#pragma unroll
    for (ushort j = 0; j < 4; ++j) {
      const uchar4 b = as_type<uchar4>(w[j]);
      const half2 v0 = half2(float2(tl[b.x]) * s);
      const half2 v1 = half2(float2(tl[b.y]) * s);
      const half2 v2 = half2(float2(tl[b.z]) * s);
      const half2 v3 = half2(float2(tl[b.w]) * s);
      *reinterpret_cast<threadgroup half4*>(dst + 8 * j) = half4(v0, v1);
      *reinterpret_cast<threadgroup half4*>(dst + 8 * j + 4) = half4(v2, v3);
    }
  } else if constexpr (F == Q4K) {
    // Splash 1.9.1 FP16 subnormal nibble dequant: Q4_K's scale is
    // float(half d) * uint6(sc) (< 2^22), so shifting by 2^24 is exact in
    // FP32 and eliminates the 0x6400 OR + half2(1024) subtract per nibble pair.
    const float s = c.s.x * 0x1p24f;
    const float m = c.m.x;
#pragma unroll
    for (ushort j = 0; j < 4; ++j) {
      const uint v = w[j];
      const half2 p04 =
          half2(fma(float2(as_type<half2>(v & 0x000F000Fu)), float2(s), float2(m)));
      const half2 p15 = half2(
          fma(float2(as_type<half2>((v >> 4) & 0x000F000Fu)), float2(s), float2(m)));
      const half2 p26 = half2(
          fma(float2(as_type<half2>((v >> 8) & 0x000F000Fu)), float2(s), float2(m)));
      const half2 p37 = half2(fma(
          float2(as_type<half2>((v >> 12) & 0x000F000Fu)), float2(s), float2(m)));
      *reinterpret_cast<threadgroup half4*>(dst + 8 * j) =
          half4(p04.x, p15.x, p26.x, p37.x);
      *reinterpret_cast<threadgroup half4*>(dst + 8 * j + 4) =
          half4(p04.y, p15.y, p26.y, p37.y);
    }
  } else if constexpr (F == A4) {
    const float s = c.s.x;
    const float m = c.m.x;
#pragma unroll
    for (ushort j = 0; j < 4; ++j) {
      const uint v = w[j];
      const half2 p04 = staged_linear_pair<0>(v & 0x000F000Fu, s, m);
      const half2 p15 = staged_linear_pair<0>((v >> 4) & 0x000F000Fu, s, m);
      const half2 p26 = staged_linear_pair<0>((v >> 8) & 0x000F000Fu, s, m);
      const half2 p37 = staged_linear_pair<0>((v >> 12) & 0x000F000Fu, s, m);
      *reinterpret_cast<threadgroup half4*>(dst + 8 * j) =
          half4(p04.x, p15.x, p26.x, p37.x);
      *reinterpret_cast<threadgroup half4*>(dst + 8 * j + 4) =
          half4(p04.y, p15.y, p26.y, p37.y);
    }
  } else if constexpr (F == A8 || F == IQ3S8) {
    constexpr int kZero = F == IQ3S8 ? 128 : 0;
    const float s = c.s.x;
    const float m = c.m.x;
#pragma unroll
    for (ushort j = 0; j < 4; ++j) {
      const uint4 h = j < 2 ? w.a : w.b;
      const uint w0 = h[2 * (j & 1)];
      const uint w1 = h[2 * (j & 1) + 1];
      const half2 p02 = staged_linear_pair<kZero>(w0 & 0x00FF00FFu, s, m);
      const half2 p13 =
          staged_linear_pair<kZero>((w0 >> 8) & 0x00FF00FFu, s, m);
      const half2 p46 = staged_linear_pair<kZero>(w1 & 0x00FF00FFu, s, m);
      const half2 p57 =
          staged_linear_pair<kZero>((w1 >> 8) & 0x00FF00FFu, s, m);
      *reinterpret_cast<threadgroup half4*>(dst + 8 * j) =
          half4(p02.x, p13.x, p02.y, p13.y);
      *reinterpret_cast<threadgroup half4*>(dst + 8 * j + 4) =
          half4(p46.x, p57.x, p46.y, p57.y);
    }
  } else if constexpr (F == Q2K) {
#pragma unroll
    for (ushort j = 0; j < 4; ++j) {
      const float s = j < 2 ? c.s.x : c.s.y;
      const float m = j < 2 ? c.m.x : c.m.y;
      const uint v = (w[j >> 1] >> (16 * (j & 1))) & 0xFFFFu;
      const half2 p04 =
          staged_linear_pair<0>((v & 3u) | ((v << 8) & 0x00030000u), s, m);
      const half2 p15 = staged_linear_pair<0>(
          ((v >> 2) & 3u) | ((v << 6) & 0x00030000u), s, m);
      const half2 p26 = staged_linear_pair<0>(
          ((v >> 4) & 3u) | ((v << 4) & 0x00030000u), s, m);
      const half2 p37 = staged_linear_pair<0>(
          ((v >> 6) & 3u) | ((v << 2) & 0x00030000u), s, m);
      *reinterpret_cast<threadgroup half4*>(dst + 8 * j) =
          half4(p04.x, p15.x, p26.x, p37.x);
      *reinterpret_cast<threadgroup half4*>(dst + 8 * j + 4) =
          half4(p04.y, p15.y, p26.y, p37.y);
    }
  } else if constexpr (F == Q3K) {
#pragma unroll
    for (ushort j = 0; j < 4; ++j) {
      const float s = j < 2 ? c.s.x : c.s.y;
      uint v;
      if (j == 0) {
        v = w.a.x;
      } else if (j == 1) {
        v = (w.a.x >> 24) | (w.a.y << 8);
      } else if (j == 2) {
        v = (w.a.y >> 16) | (w.b << 16);
      } else {
        v = w.b >> 8;
      }
      const half2 p04 =
          staged_linear_pair<4>((v & 7u) | ((v << 4) & 0x00070000u), s, 0.0f);
      const half2 p15 = staged_linear_pair<4>(
          ((v >> 3) & 7u) | ((v << 1) & 0x00070000u), s, 0.0f);
      const half2 p26 = staged_linear_pair<4>(
          ((v >> 6) & 7u) | ((v >> 2) & 0x00070000u), s, 0.0f);
      const half2 p37 = staged_linear_pair<4>(
          ((v >> 9) & 7u) | ((v >> 5) & 0x00070000u), s, 0.0f);
      *reinterpret_cast<threadgroup half4*>(dst + 8 * j) =
          half4(p04.x, p15.x, p26.x, p37.x);
      *reinterpret_cast<threadgroup half4*>(dst + 8 * j + 4) =
          half4(p04.y, p15.y, p26.y, p37.y);
    }
  } else if constexpr (F == Q6K) {
    // Direct half2-pair extraction from 6-bit LSB-first words (3 uint32 = 16
    // codes per 16-group, Zero = 32), avoiding bytes8<Q6K> byte re-packing.
#pragma unroll
    for (ushort h = 0; h < 2; ++h) {
      const float s = h == 0 ? c.s.x : c.s.y;
      const uint w0 = h == 0 ? w.a.x : w.a.w;
      const uint w1 = h == 0 ? w.a.y : w.b.x;
      const uint w2 = h == 0 ? w.a.z : w.b.y;
      {
        const half2 p04 = staged_linear_pair<32>(
            (w0 & 0x3Fu) | ((w0 >> 8) & 0x003F0000u), s, 0.0f);
        const half2 p15 = staged_linear_pair<32>(
            ((w0 >> 6) & 0x3Fu) | ((w0 >> 14) & 0x00030000u) |
                ((w1 << 18) & 0x003C0000u),
            s,
            0.0f);
        const half2 p26 = staged_linear_pair<32>(
            ((w0 >> 12) & 0x3Fu) | ((w1 << 12) & 0x003F0000u), s, 0.0f);
        const half2 p37 = staged_linear_pair<32>(
            ((w0 >> 18) & 0x3Fu) | ((w1 << 6) & 0x003F0000u), s, 0.0f);
        *reinterpret_cast<threadgroup half4*>(dst + 16 * h) =
            half4(p04.x, p15.x, p26.x, p37.x);
        *reinterpret_cast<threadgroup half4*>(dst + 16 * h + 4) =
            half4(p04.y, p15.y, p26.y, p37.y);
      }
      {
        const half2 p04 = staged_linear_pair<32>(
            ((w1 >> 16) & 0x3Fu) | ((w2 << 8) & 0x003F0000u), s, 0.0f);
        const half2 p15 = staged_linear_pair<32>(
            ((w1 >> 22) & 0x3Fu) | ((w2 << 2) & 0x003F0000u), s, 0.0f);
        const half2 p26 = staged_linear_pair<32>(
            (w1 >> 28) | ((w2 << 4) & 0x30u) | ((w2 >> 4) & 0x003F0000u),
            s,
            0.0f);
        const half2 p37 = staged_linear_pair<32>(
            ((w2 >> 2) & 0x3Fu) | ((w2 >> 10) & 0x003F0000u), s, 0.0f);
        *reinterpret_cast<threadgroup half4*>(dst + 16 * h + 8) =
            half4(p04.x, p15.x, p26.x, p37.x);
        *reinterpret_cast<threadgroup half4*>(dst + 16 * h + 12) =
            half4(p04.y, p15.y, p26.y, p37.y);
      }
    }
  } else {
    // Q5K (Zero = 0, 32-group).
    constexpr int kZero = 0;
#pragma unroll
    for (ushort j = 0; j < 4; ++j) {
      const uint2 q = bytes8<F>(w, j);
      const float s = j < 2 ? c.s.x : c.s.y;
      const float m = j < 2 ? c.m.x : c.m.y;
      const half2 p04 = staged_linear_pair<kZero>(q.x & 0x00FF00FFu, s, m);
      const half2 p15 = staged_linear_pair<kZero>(q.y & 0x00FF00FFu, s, m);
      const half2 p26 =
          staged_linear_pair<kZero>((q.x >> 8) & 0x00FF00FFu, s, m);
      const half2 p37 =
          staged_linear_pair<kZero>((q.y >> 8) & 0x00FF00FFu, s, m);
      *reinterpret_cast<threadgroup half4*>(dst + 8 * j) =
          half4(p04.x, p15.x, p26.x, p37.x);
      *reinterpret_cast<threadgroup half4*>(dst + 8 * j + 4) =
          half4(p04.y, p15.y, p26.y, p37.y);
    }
  }
}

template <
    int group_size,
    int bits,
    int super_ratio,
    bool has_min,
    int kind,
    int scale_shift,
    int epilogue,
    bool has_lora = false,
    bool i8_out = false>
METAL_FUNC void kquant_prefill128_impl(
    const device uint32_t* w,
    const device uint8_t* scales,
    const device half* biases,
    const device bfloat* x,
    device bfloat* y,
    const device bfloat* aux,
    int K,
    int N,
    int M,
    threadgroup half* stage,
    threadgroup half2* tl,
    threadgroup uint64_t* grid64,
    threadgroup uint32_t* grid32,
    uint2 group,
    uint simd_lane,
    uint simd_gid,
    const device bfloat* lora_h = nullptr,
    const device bfloat* lora_up = nullptr,
    KQPrefillLoraParams lp = KQPrefillLoraParams{0u, 0u, 0u, KQ_LORA_FLAG_HAS_BIAS},
    device int8_t* out_xq = nullptr,
    device float* out_x_sa = nullptr) {
  constexpr Format F = format<group_size, bits, super_ratio, has_min, kind>();
  static_assert(F != Unsupported, "unsupported K-quant prefill format");
  constexpr bool codebook = F == IQ4XS || F == IQ4NL;
  typedef typename Codes<F>::W W;

  // 2D L2/SLC tile-band swizzle over grid (walk_m, bands * n_tiles) where
  // walk_m = min(kPrefillWalkM, m_tiles) and bands = ceil(m_tiles / kPrefillWalkM):
  // HW 2D tile blocks always keep group.x in [0..walk_m-1] inside one
  // contiguous M band (up to 2048 rows) while group.y walks all N-tiles of
  // that band, preserving L2/SLC locality for every M (including m_tiles % 16 != 0).
  const uint m_tiles = (uint(M) + kPrefillBM - 1u) / kPrefillBM;
  const uint n_tiles = uint(N) / kPrefillBN;
  const uint band = group.y / n_tiles;
  const uint tile_n = group.y - band * n_tiles;
  const uint tile_m = band * kPrefillWalkM + group.x;
  if (tile_m >= m_tiles) {
    return;
  }

  const uint lid = simd_gid * 32u + simd_lane;
  if constexpr (codebook) {
    for (uint i = lid; i < kTableEntries; i += kPrefillThreads) {
      tl[i] = half2(float(kIQ4[i & 15]), float(kIQ4[i >> 4]));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if constexpr (is_grid<F>()) {
    kq_grid_stage_table<grid_kind<F>()>(grid64, grid32, lid, kPrefillThreads);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  const KQGridTgTables grid{grid64, grid32};

  const bool full_window = uint(M) >= uint(kPrefillSGRows);
  threadgroup bfloat* sg_buf =
      reinterpret_cast<threadgroup bfloat*>(stage) +
      simd_gid * (kPrefillSGRows * kPrefillBN);

  // Scoped K-loop + acc-to-stage dump so `acc` (64 FP32 regs) dies strictly
  // before any fused LoRA `matmul2d` allocates `lora_acc` (0 spills, 0 extra
  // TG memory).
  {
    // When M >= 32, any partial tail simdgroup shifts its 32-row read window
    // back to [M - 32, M) for zero OOB reads past `x`. When M < 32, `tA` uses
    // dynamic row extent `sg_rows` so MPP hardware zero-pads rows >= sg_rows.
    const uint sg_row0 = tile_m * kPrefillBM + simd_gid * kPrefillSGRows;
    const bool owns_rows = sg_row0 < uint(M);
    const uint x_row0 =
        full_window ? min(sg_row0, uint(M) - uint(kPrefillSGRows)) : sg_row0;
    const uint x_rows = full_window
        ? uint(kPrefillSGRows)
        : (owns_rows ? min(uint(kPrefillSGRows), uint(M) - sg_row0) : 0u);
    device bfloat* x_sg = const_cast<device bfloat*>(x) +
        ulong(owns_rows ? x_row0 : 0u) * uint(K);

    constexpr auto desc = matmul2d_descriptor(
        kPrefillSGRows,
        kPrefillBN,
        kPrefillBK,
        false,
        true,
        false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<1>> op;

    auto tA = tensor(
        x_sg, dextents<int, 2>{K, int(kPrefillSGRows)}, array<int, 2>{1, K});
    tensor<threadgroup half, dextents<int, 2>, tensor_inline> bt0(
        stage,
        dextents<int, 2>{int(kPrefillBK), int(kPrefillBN)},
        array<int, 2>{1, int(kPrefillBK)});
    tensor<threadgroup half, dextents<int, 2>, tensor_inline> bt1(
        stage + kPrefillStage,
        dextents<int, 2>{int(kPrefillBK), int(kPrefillBN)},
        array<int, 2>{1, int(kPrefillBK)});
    auto a_dummy = tA.template slice<kPrefillBK, kPrefillSGRows>(0, 0);
    auto b0 = bt0.template slice<kPrefillBK, kPrefillBN>(0, 0);
    auto b1 = bt1.template slice<kPrefillBK, kPrefillBN>(0, 0);

    auto acc = op.template get_destination_cooperative_tensor<
        decltype(a_dummy),
        decltype(b0),
        float>();
#pragma unroll
    for (ushort i = 0; i < acc.get_capacity(); ++i) {
      acc[i] = 0.0f;
    }

    // Cooperative B-stage mapping: 128 threads = 64 cols x 2 units of 32 K.
    const uint col = lid & 63u;
    const uint gi = lid >> 6u;
    const uint num_steps = uint(K) / kPrefillBK;

    const device uint32_t* row =
        w + (ulong(tile_n) * (uint(K) / 32u) * 64u + col) * uint(bits);
    constexpr uint stride = unit_stride<bits, true>();
    typename PrefillMetaSelect<F, scale_shift, group_size>::type meta;

    W cur;
    if (num_steps > 0u) {
      cur = Codes<F>::load(row, gi, stride);
      if constexpr (F == IQ4NL) {
        meta.init(scales, biases, tile_n, col, uint(K), gi);
      } else {
        meta.init(scales, biases, tile_n, col, uint(K));
        if constexpr (is_grid<F>()) {
          cur.sc = meta.companion(gi);
        }
      }
    }

    for (uint step = 0u; step < num_steps; ++step) {
      const uint buf = step & 1u;
      const Coef cc = meta.coef(step * 2u + gi);
      threadgroup half* dst =
          stage + buf * kPrefillStage + col * kPrefillBK + gi * 32u;
      stage32_prefill<F, scale_shift>(cur, cc, tl, dst, grid);
      threadgroup_barrier(mem_flags::mem_threadgroup);

      if (step + 1u < num_steps) {
        const uint u_next = (step + 1u) * 2u + gi;
        cur = Codes<F>::load(row, u_next, stride);
        if constexpr (F == IQ4NL) {
          meta.load_unit(u_next);
        } else {
          if (((step + 1u) & 3u) == 0u) {
            meta.load_sb((step + 1u) >> 2u);
          }
          if constexpr (is_grid<F>()) {
            cur.sc = meta.companion(u_next);
          }
        }
      }

      if (owns_rows) {
        if (full_window) {
          auto a_slice = tA.template slice<kPrefillBK, kPrefillSGRows>(
              step * kPrefillBK, 0);
          if (buf) {
            op.run(a_slice, b1, acc);
          } else {
            op.run(a_slice, b0, acc);
          }
        } else {
          auto a_slice = tensor<device bfloat, dextents<int, 2>, tensor_inline>(
              x_sg + ulong(step) * ulong(kPrefillBK),
              dextents<int, 2>{int(kPrefillBK), int(x_rows)},
              array<int, 2>{1, K});
          if (buf) {
            op.run(a_slice, b1, acc);
          } else {
            op.run(a_slice, b0, acc);
          }
        }
      }
    }

    // Stage rounded bfloat16 outputs through the 16 KiB `stage` buffer (4 SGs x
    // 32 rows x 64 cols x 2 B = 16,384 B) so the `acc` loop stays branchless
    // (no occupancy drop from per-element tail predicates) and device stores are
    // coalesced 16-byte / 8-byte transactions.
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!owns_rows) {
      return;
    }

#pragma unroll
    for (ushort i = 0; i < acc.get_capacity(); ++i) {
      if (!acc.is_valid_element(i)) {
        continue;
      }
      const auto idx = acc.get_multidimensional_index(i);
      sg_buf[uint(idx[1]) * kPrefillBN + uint(idx[0])] = bfloat(float(acc[i]));
    }
  }
  simdgroup_barrier(mem_flags::mem_threadgroup);

  const uint out_sg0 = tile_m * kPrefillBM + simd_gid * kPrefillSGRows;
  const uint out_base =
      full_window ? min(out_sg0, uint(M) - uint(kPrefillSGRows)) : out_sg0;
  const uint out_rstart = out_sg0 - out_base;
  const uint sg_rows = full_window
      ? uint(kPrefillSGRows)
      : min(uint(kPrefillSGRows), uint(M) - out_sg0);
  const uint out_origin = tile_n * kPrefillBN;
  const uint lane_r = simd_lane >> 3u;
  const uint lane_c = (simd_lane & 7u) * 8u;

  if constexpr (has_lora) {
    if (lp.R > 0u) {
      const uint h_ld = (lp.h_stride != 0u) ? lp.h_stride : lp.R;
      kq_apply_lora_up_sg_buf(
          lora_h,
          lora_up,
          sg_buf,
          out_base,
          sg_rows,
          full_window,
          out_origin,
          lp.R,
          h_ld);
      simdgroup_barrier(mem_flags::mem_threadgroup);
    }
  }

  if constexpr (i8_out) {
    const bool has_bias = (lp.flags & KQ_LORA_FLAG_HAS_BIAS) != 0u;
    const bool emit_bf16 = (lp.flags & KQ_LORA_FLAG_EMIT_BF16) != 0u;
    float4 bias0 = float4(0.0f);
    float4 bias1 = float4(0.0f);
    if (has_bias) {
      const uint4 raw_b =
          *reinterpret_cast<const device uint4*>(aux + out_origin + lane_c);
      bias0 = float4(as_type<bfloat4>(raw_b.xy));
      bias1 = float4(as_type<bfloat4>(raw_b.zw));
    }

    device uint* sa_tile =
        reinterpret_cast<device uint*>(out_x_sa) + ulong(tile_n) * ulong(lp.M_pad);

    for (uint r0 = 0u; r0 < kPrefillSGRows; r0 += 4u) {
      const uint r = r0 + lane_r;
      const uint4 raw = *reinterpret_cast<const threadgroup uint4*>(
          sg_buf + r * kPrefillBN + lane_c);
      float4 v0 = float4(as_type<bfloat4>(raw.xy)) + bias0;
      float4 v1 = float4(as_type<bfloat4>(raw.zw)) + bias1;
      if constexpr (epilogue == KQ_EP_BIAS_GELU_APPROX) {
        v0 = kq_gelu_approx4(v0);
        v1 = kq_gelu_approx4(v1);
      }
      const bfloat4 b0 = bfloat4(v0);
      const bfloat4 b1 = bfloat4(v1);

      uint2 q_pair;
      uint sa_bits;
      kq_quantize_g64_8(b0, b1, q_pair, sa_bits);

      const uint global_r = out_base + r;
      if (r >= out_rstart && global_r < uint(M)) {
        const ulong row_off =
            ulong(global_r) * uint(N) + out_origin + lane_c;
        if (emit_bf16) {
          *reinterpret_cast<device uint4*>(y + row_off) =
              uint4(as_type<uint2>(b0), as_type<uint2>(b1));
        }
        *reinterpret_cast<device uint2*>(out_xq + row_off) = q_pair;
        if ((simd_lane & 7u) == 0u) {
          sa_tile[global_r] = sa_bits;
        }
      }
    }

    // Zero-pad [M, M_pad) rows in out_xq and out_x_sa. For every M >= 1 and
    // M_pad = ((M + 31) / 32) * 32, the unique tail SG satisfying
    // out_sg0 < M < out_sg0 + 32 always has out_sg0 + 32 == M_pad.
    if (out_sg0 + uint(kPrefillSGRows) > uint(M)) {
      const uint pad_end = min(out_sg0 + uint(kPrefillSGRows), lp.M_pad);
      for (uint pr0 = uint(M); pr0 < pad_end; pr0 += 4u) {
        const uint pr = pr0 + lane_r;
        if (pr < pad_end) {
          const ulong row_off = ulong(pr) * uint(N) + out_origin + lane_c;
          *reinterpret_cast<device uint2*>(out_xq + row_off) = uint2(0u, 0u);
          if ((simd_lane & 7u) == 0u) {
            sa_tile[pr] = 0u;
          }
        }
      }
    }
    return;
  }

  float4 bias0 = float4(0.0f);
  float4 bias1 = float4(0.0f);
  if constexpr (epilogue == KQ_EP_BIAS || epilogue == KQ_EP_BIAS_GELU_APPROX) {
    const bool has_bias =
        has_lora ? ((lp.flags & KQ_LORA_FLAG_HAS_BIAS) != 0u) : true;
    if (has_bias) {
      const uint4 raw_b =
          *reinterpret_cast<const device uint4*>(aux + out_origin + lane_c);
      bias0 = float4(as_type<bfloat4>(raw_b.xy));
      bias1 = float4(as_type<bfloat4>(raw_b.zw));
    }
  }

  for (uint r0 = 0u; r0 < kPrefillSGRows; r0 += 4u) {
    const uint r = r0 + lane_r;
    if (r < out_rstart || out_base + r >= uint(M)) {
      continue;
    }
    const ulong row_off = ulong(out_base + r) * uint(N) + out_origin + lane_c;
    if constexpr (epilogue == KQ_EP_NONE) {
      *reinterpret_cast<device uint4*>(y + row_off) =
          *reinterpret_cast<const threadgroup uint4*>(
              sg_buf + r * kPrefillBN + lane_c);
    } else if constexpr (
        epilogue == KQ_EP_BIAS || epilogue == KQ_EP_BIAS_GELU_APPROX) {
      const uint4 raw = *reinterpret_cast<const threadgroup uint4*>(
          sg_buf + r * kPrefillBN + lane_c);
      float4 v0 = float4(as_type<bfloat4>(raw.xy)) + bias0;
      float4 v1 = float4(as_type<bfloat4>(raw.zw)) + bias1;
      if constexpr (epilogue == KQ_EP_BIAS_GELU_APPROX) {
        v0 = kq_gelu_approx4(v0);
        v1 = kq_gelu_approx4(v1);
      }
      *reinterpret_cast<device uint4*>(y + row_off) =
          uint4(as_type<uint2>(bfloat4(v0)), as_type<uint2>(bfloat4(v1)));
    } else {
      const threadgroup bfloat* src_row = sg_buf + r * kPrefillBN + lane_c;
      const device bfloat* aux_row = aux + row_off;
      bfloat out_vals[8];
#pragma unroll
      for (ushort e = 0; e < 8; ++e) {
        const bfloat v = src_row[e];
        const bfloat a = aux_row[e];
        if constexpr (epilogue == KQ_EP_RESIDUAL) {
          out_vals[e] = kq_bf16_residual(a, v);
        } else {
          static_assert(epilogue == KQ_EP_SWIGLU, "unknown store epilogue");
          out_vals[e] = kq_bf16_swiglu(a, v);
        }
      }
      *reinterpret_cast<device bfloat4*>(y + row_off) =
          bfloat4(out_vals[0], out_vals[1], out_vals[2], out_vals[3]);
      *reinterpret_cast<device bfloat4*>(y + row_off + 4) =
          bfloat4(out_vals[4], out_vals[5], out_vals[6], out_vals[7]);
    }
  }
}

} // namespace kq_prefill

#pragma clang diagnostic pop
