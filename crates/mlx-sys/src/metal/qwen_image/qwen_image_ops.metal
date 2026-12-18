// AOT Fused Metal Kernels for Qwen-Image DiT, Qwen2.5-VL (ViT + LM), and Qwen-Image VAE
// Compiled into `paged_attn.metallib` with `-x metal -fno-fast-math -mmacosx-version-min=<target>` (0 JIT).
// Standalone pure Metal (zero MLX headers); compatible with all Apple Silicon GPUs (M1-M5).
//
// All entry points are prefixed with `qwen_image_` to stay disjoint from every
// other metallib kernel family.
//
// Kernels:
//   1. `qwen_image_ln_mod_{bf16,f16,f32}`, `qwen_image_ln_mod_3072_bf16`, & `qwen_image_ln_mod_3072_i8_bf16`:
//      Fused affine-free LayerNorm + AdaLN modulation with optional `zero_cond_t` and
//      optional `scale_plus_one` (+1.0f in-kernel). `_3072_i8_bf16` also fuses per-64 symmetric
//      INT8 quantization `(xq [M_pad, 3072], x_sa [48, M_pad])` matching `qwen4_tiled64_int8_quantize`.
//   2. `qwen_image_gated_add_ln_mod_{bf16,f16,f32}`, `qwen_image_gated_add_ln_mod_3072_bf16`,
//      & `qwen_image_gated_add_ln_mod_3072_i8_bf16`:
//      Fused gated residual add (optional bias, `zero_cond_t`, `emit_h_out`) + optional
//      affine-free LayerNorm + AdaLN modulation (`scale_plus_one`). 2D grid (S, B, 1).
//      Dedicated `_3072_bf16` fast path: 192t (6 SGs) x 2 x 16B `uint4` loads/stores;
//      `_3072_i8_bf16` fuses per-64 INT8 `(xq, x_sa)` output in the same register pass.
//   3. `qwen_image_joint_qkv_norm_rope_{bf16,f16,f32}`:
//      0-barrier, 0-TG-mem 4-heads/TG (128t, 4 SGs) fused dual-stream [txt, img] QK RMSNorm +
//      interleaved FP32 3D RoPE + transpose to contiguous `[B, H, S_txt + S_img, D]`.
//   4. `qwen_image_bias_gelu_approx_{bf16,f16,f32}`:
//      Vectorized optional bias + tanh GELU approximation.
//   5. `qwen_image_vision_qkv_rope_split_{bf16,f16,f32}`:
//      Fused Qwen2.5-VL ViT 2D split-half FP32 RoPE + QKV split + layout transpose
//      `[S, 3*H*D] -> 3 x [K, H, L, D]`.
//   6. `qwen_image_lm_qkv_mrope_split_{bf16,f16,f32}`:
//      Fused Qwen2.5-VL 28-layer GQA LM split-half FP32 M-RoPE + QKV split + transpose
//      `[B, L, (Hq + 2*Hkv)*D] -> q [B, Hq, L, D], k [B, Hkv, L, D], v [B, Hkv, L, D]`.
//   7. `qwen_image_vae_rmsnorm_silu_{bf16,f16,f32}`:
//      0-barrier, 0-TG-mem fused optional bias + optional residual add + optional `h_out`
//      emission + `QwenVaeRmsNorm` + optional `SiLU` in one pass (BF16 uses 16B `uint4` loads/stores
//      with 16-lane half-warps / 8 pixels/TG for C <= 128, C % 8 == 0).
//   8. `qwen_image_{bf16,f16,f32}_to_rgb_u8`:
//      Fused non-finite->0 + clamp[-1, 1] + (v + 1) * 127.5 + rint + u8 store for VAE PNG export.
//   9. `qwen_image_21_ln_mod_{bf16,f16,f32}`, `qwen_image_21_ln_mod_4096_bf16`,
//      & `qwen_image_21_ln_mod_4096_i8_bf16`:
//      Qwen-Image-2.1 scale-only AdaLN + LayerNorm (`LayerNorm(x, eps) * (1 + scale)`, NO shift)
//      with optional `prefix_len` (`s < prefix_len` uses `scale_0`). `_4096_i8_bf16` fuses
//      per-64 symmetric INT8 quantization across 4-lane quads (0 extra barriers).
//  10. `qwen_image_21_tanh_gated_add_ln_mod_{bf16,f16,f32}`,
//      `qwen_image_21_tanh_gated_add_ln_mod_4096_bf16`,
//      & `qwen_image_21_tanh_gated_add_ln_mod_4096_i8_bf16`:
//      Qwen-Image-2.1 `h = x + tanh(gate) * delta` + optional scale-only AdaLN + LayerNorm
//      (+ optional per-64 INT8 quantize in `_4096_i8_bf16`) with `prefix_len` semantics.
//  11. `qwen_image_21_qkv_norm_rope_{bf16,f16,f32}`:
//      0-barrier single-stream QKV split + QK RMSNorm + interleaved FP32 3D RoPE + BHSD +
//      optional prefix KV splice `[B, H, S_prefix + S, D]`.
//  12. `qwen_image_21_bhsd_to_i8_bf16`:
//      0-barrier, 0-TG-mem SDPA BHSD `[1, H, S, 128]` -> per-64 INT8 `(xq [M_pad, H*128], x_sa [H*2, M_pad])`.
//  13. `qwen_image_21_lm_qk_norm_mrope_{bf16,f16,f32}`:
//      0-barrier Qwen3-VL LM split Q/K/V + per-head QK-RMSNorm + half-split FP32 M-RoPE -> BHSD.

#pragma clang fp reassociate(off)

#include <metal_simdgroup>
#include <metal_stdlib>

using namespace metal;

// ============================================================================
// Parameter ABIs (must match mlx_qwen_image_metal.cpp static_asserts)
// ============================================================================

// sizeof = 32 bytes
struct QwenImageLnModParams {
  uint  B;              // batch size (>= 1)
  uint  S;              // sequence length per batch item (>= 1)
  uint  target_len;     // zero_cond_t cutoff (tokens s >= target_len use *_0)
  uint  C;              // hidden dim (>= 1; == 3072 for `_3072_bf16`)
  uint  has_zero_cond;  // 0 or 1
  uint  batch_flags;    // bit0: scale_t, bit1: shift_t, bit2: scale_0, bit3: shift_0
  uint  scale_plus_one; // 0 = use scale directly, non-zero = add 1.0f to scale_t / scale_0
  float eps;
};

// sizeof = 32 bytes
struct QwenImageLnModI8Params {
  uint  S;              // actual sequence length (>= 1, B == 1, C == 3072)
  uint  M_pad;          // ((S + 31) / 32) * 32
  uint  target_len;     // zero_cond_t cutoff (tokens s >= target_len use *_0)
  uint  has_zero_cond;  // 0 or 1
  uint  emit_m_out;     // 0 = skip writing BF16 out_m, non-zero = write out_m
  uint  scale_plus_one; // 0 = use scale directly, non-zero = add 1.0f to scale_t / scale_0
  float eps;
  uint  _pad0;          // reserved (0)
};

// sizeof = 32 bytes
struct QwenImageGatedAddLnModI8Params {
  uint  S;              // actual sequence length (>= 1, B == 1, C == 3072, has_bias == 0)
  uint  M_pad;          // ((S + 31) / 32) * 32
  uint  target_len;     // zero_cond_t cutoff
  uint  has_zero_cond;  // 0 or 1
  uint  emit_h_out;     // 0 = skip writing BF16 h_out, non-zero = write h_out
  uint  emit_m_out;     // 0 = skip writing BF16 out_m, non-zero = write out_m
  uint  scale_plus_one; // 0 = use scale directly, non-zero = add 1.0f to scale_t / scale_0
  float eps;
};

// sizeof = 44 bytes
struct QwenImageGatedAddLnModParams {
  uint  B;              // batch size (>= 1)
  uint  S;              // sequence length per batch item (>= 1)
  uint  target_len;     // zero_cond_t cutoff
  uint  C;              // hidden dim (>= 1; == 3072 for `_3072_bf16`)
  uint  has_bias;       // 0 or 1 (must be 0 for `_3072_bf16`)
  uint  has_zero_cond;  // 0 or 1
  uint  emit_h_out;     // 0 = skip writing h_out (e.g. final Block 59), non-zero = write h_out
  uint  emit_norm;      // 0 = skip LN+mod, non-zero = write norm_out
  uint  batch_flags;    // bit0: gate_t, bit1: gate_0, bit2: scale_t, bit3: shift_t, bit4: scale_0, bit5: shift_0
  uint  scale_plus_one; // 0 = use scale directly, non-zero = add 1.0f to scale_t / scale_0
  float eps;
};

// sizeof = 24 bytes
struct QwenImageJointQkvNormRopeParams {
  uint  B;
  uint  H;
  uint  D;
  uint  S_txt;
  uint  S_img;
  float eps;
};

// sizeof = 16 bytes
struct QwenImageBiasGeluApproxParams {
  ulong M;
  uint  N;
  uint  has_bias;
};

// sizeof = 24 bytes
struct QwenImageVisionQkvRopeSplitParams {
  uint seq_len;
  uint num_heads;
  uint head_dim;
  uint batch_segments;
  uint seg_len;
  uint _pad0;
};

// sizeof = 32 bytes
struct QwenImageLmQkvMropeSplitParams {
  uint B;              // batch size (>= 1)
  uint L;              // sequence length (>= 1)
  uint H_q;            // query head count (>= 1)
  uint H_kv;           // KV head count (>= 1)
  uint D;              // head_dim (even, >= 2)
  uint cos_batched;    // 0 = [1, L, cos_row_stride] broadcast over B; non-zero = [B, L, cos_row_stride]
  uint cos_row_stride; // elements per row in cos/sin (D/2 or D; 0 defaults to D/2)
  uint _pad0;          // reserved (0)
};

// sizeof = 32 bytes
struct QwenImageVaeRmsNormSiluParams {
  ulong N_pix;        // total spatial pixels = B * H * W
  uint  C;            // channel count (>= 1)
  uint  has_bias;     // 0 or 1: add bias[c] before RMSNorm
  uint  has_residual; // 0 or 1: add residual[row, c] before RMSNorm
  uint  emit_h_out;   // 0 or 1: write pre-norm h = x (+ bias) (+ residual) to h_out
  uint  apply_silu;   // 0 = RMSNorm only, non-zero = RMSNorm + SiLU
  float eps;          // RMSNorm epsilon = (1e-12)^2 / C = 1e-24 / C
};

// sizeof = 8 bytes
struct QwenImageToRgbU8Params {
  ulong count; // total scalar elements (e.g. H * W * 3)
};

// sizeof = 32 bytes
struct QwenImage21LnModParams {
  uint  B;           // batch size (>= 1)
  uint  S;           // sequence length per batch item (>= 1)
  uint  prefix_len;  // prefix cutoff (tokens s < prefix_len use scale_0)
  uint  C;           // hidden dim (>= 1; == 4096 for `_4096_bf16`)
  uint  has_prefix;  // 0 or 1
  uint  batch_flags; // bit0: scale_t batched, bit1: scale_0 batched
  float eps;
  uint  precomputed; // 0 = raw T scale (+1.0f in kernel), 1 = precomputed f32 (scale + 1.0f)
};

// sizeof = 32 bytes
struct QwenImage21LnMod4096I8Params {
  uint  B;           // batch size (>= 1)
  uint  S;           // sequence length per batch item (>= 1, C == 4096)
  uint  M_pad;       // ((B * S + 31) / 32) * 32
  uint  prefix_len;  // prefix cutoff (tokens s < prefix_len use scale_0)
  uint  flags;       // bit0: has_prefix, bit1: emit_m_out, bit2: precomputed, bit8: scale_t batched, bit9: scale_0 batched
  float eps;
  uint  _pad0;
  uint  _pad1;
};

// sizeof = 48 bytes
struct QwenImage21TanhGatedAddLnModParams {
  uint  B;           // batch size (>= 1)
  uint  S;           // sequence length per batch item (>= 1)
  uint  prefix_len;  // prefix cutoff (tokens s < prefix_len use *_0)
  uint  C;           // hidden dim (>= 1; == 4096 for `_4096_bf16`)
  uint  has_prefix;  // 0 or 1
  uint  emit_h_out;  // 0 or 1
  uint  emit_norm;   // 0 or 1
  uint  batch_flags; // bit0: gate_t, bit1: gate_0, bit2: scale_t, bit3: scale_0
  float eps;
  uint  precomputed; // 0 = raw T gate/scale, 1 = precomputed f32 tanh(gate) & (scale + 1.0f)
  uint  _pad1;
  uint  _pad2;
};

// sizeof = 32 bytes
struct QwenImage21TanhGatedAddLnMod4096I8Params {
  uint  B;           // batch size (>= 1)
  uint  S;           // sequence length per batch item (>= 1, C == 4096)
  uint  M_pad;       // ((B * S + 31) / 32) * 32
  uint  prefix_len;  // prefix cutoff (tokens s < prefix_len use *_0)
  uint  flags;       // bit0: has_prefix, bit1: emit_h_out, bit2: emit_m_out, bit3: precomputed, bit8..11: batch_flags
  float eps;
  uint  _pad0;
  uint  _pad1;
};

// sizeof = 32 bytes
struct QwenImage21QkvNormRopeParams {
  uint  B;
  uint  H;
  uint  D;
  uint  S;
  uint  S_prefix;
  float eps;
  uint  _pad0;
  uint  _pad1;
};

// sizeof = 32 bytes
struct QwenImage21BhsdToI8Params {
  uint B;
  uint H;
  uint S;
  uint M_pad;
  uint flags; // bit0: x0_is_bshd, bit1: has_x1 (pair mode), bit2: x1_is_bshd
  uint _pad0;
  uint _pad1;
  uint _pad2;
};

// sizeof = 48 bytes
struct QwenImage21LmQkNormMropeParams {
  uint  B;
  uint  L;
  uint  H_q;
  uint  H_kv;
  uint  D;
  uint  cos_batched;
  uint  cos_row_stride;
  float eps;
  uint  q_row_stride;
  uint  k_row_stride;
  uint  v_row_stride;
  uint  _pad0;
};

// ============================================================================
// Exact Math Helpers
// ============================================================================

inline float qwen_image_gelu_approx(float v) {
  const float inner = 0.7978845608028654f * (v + 0.044715f * v * v * v);
  return 0.5f * v * (1.0f + metal::precise::tanh(inner));
}

inline float4 qwen_image_gelu_approx4(float4 v) {
  const float4 inner = 0.7978845608028654f * (v + 0.044715f * v * v * v);
  return 0.5f * v * (1.0f + metal::precise::tanh(inner));
}

inline float qwen_image_silu(float y) {
  if (y >= 0.0f) {
    return y / (1.0f + metal::fast::exp2(-y * M_LOG2E_F));
  }
  const float ey = metal::fast::exp2(y * M_LOG2E_F);
  return (y * ey) / (1.0f + ey);
}

inline float4 qwen_image_silu4(float4 y) {
  return float4(
      qwen_image_silu(y.x),
      qwen_image_silu(y.y),
      qwen_image_silu(y.z),
      qwen_image_silu(y.w));
}

// Non-contracted FP32 RoPE pair rotation matching unfused MLX mul/add/sub ops.
#pragma clang fp contract(off)
inline void qwen_image_rope_pair(
    float x0,
    float x1,
    float c,
    float s,
    thread float& y0,
    thread float& y1) {
  y0 = x0 * c - x1 * s;
  y1 = x0 * s + x1 * c;
}

inline void qwen_image_vision_rope_pair(
    float lo,
    float hi,
    float c,
    float s,
    thread float& out_lo,
    thread float& out_hi) {
  out_lo = lo * c + (-hi) * s;
  out_hi = hi * c + lo * s;
}

inline void qwen_image_vision_rope_vec4(
    float4 lo,
    float4 hi,
    float4 c,
    float4 s,
    thread float4& out_lo,
    thread float4& out_hi) {
  out_lo = lo * c + (-hi) * s;
  out_hi = hi * c + lo * s;
}

inline void qwen_image_lm_mrope_pair(
    float lo,
    float hi,
    float c_lo,
    float s_lo,
    float c_hi,
    float s_hi,
    thread float& out_lo,
    thread float& out_hi) {
  out_lo = lo * c_lo + (-hi) * s_lo;
  out_hi = hi * c_hi + lo * s_hi;
}

inline void qwen_image_lm_mrope_vec4(
    float4 lo,
    float4 hi,
    float4 c_lo,
    float4 s_lo,
    float4 c_hi,
    float4 s_hi,
    thread float4& out_lo,
    thread float4& out_hi) {
  out_lo = lo * c_lo + (-hi) * s_lo;
  out_hi = hi * c_hi + lo * s_hi;
}
#pragma clang fp contract(on)

inline uchar qwen_image_float_to_rgb_u8(float v) {
  const float finite_v = isfinite(v) ? v : 0.0f;
  const float clamped = clamp(finite_v, -1.0f, 1.0f);
  const float scaled = (clamped + 1.0f) * 127.5f;
  const float rounded = metal::rint(scaled);
  return uchar(clamp(rounded, 0.0f, 255.0f));
}

// Per-64 symmetric INT8 activation quantizer over 8 contiguous lanes x 8 BF16 elements = 64 elems.
// Matches `qwen4_tiled64_int8_quantize` (Splash `int8_activations.h`) bit-for-bit:
//   - NaN / Inf detection via BF16 exponent mask `0x7f80u` -> xq = 0, x_sa = 0x7fc00000u (qNaN)
//   - Sub-threshold `amax <= 0x1p-100f` -> xq = 0, x_sa = 0.0f
//   - Exact `metal::precise::divide(127.0f, amax)`, `rint`, clamp `[-127, 127]`,
//     and `scale = metal::precise::divide(amax, 127.0f)`.
inline void qwen_image_quantize_8lane_bf8(
    bfloat4 lo,
    bfloat4 hi,
    thread uint2& xq_out,
    thread uint& sa_bits_out) {
  const ushort4 blo = as_type<ushort4>(lo);
  const ushort4 bhi = as_type<ushort4>(hi);
  const bool nf0 = (blo.x & ushort(0x7f80u)) == ushort(0x7f80u);
  const bool nf1 = (blo.y & ushort(0x7f80u)) == ushort(0x7f80u);
  const bool nf2 = (blo.z & ushort(0x7f80u)) == ushort(0x7f80u);
  const bool nf3 = (blo.w & ushort(0x7f80u)) == ushort(0x7f80u);
  const bool nf4 = (bhi.x & ushort(0x7f80u)) == ushort(0x7f80u);
  const bool nf5 = (bhi.y & ushort(0x7f80u)) == ushort(0x7f80u);
  const bool nf6 = (bhi.z & ushort(0x7f80u)) == ushort(0x7f80u);
  const bool nf7 = (bhi.w & ushort(0x7f80u)) == ushort(0x7f80u);

  const float4 flo = float4(lo);
  const float4 fhi = float4(hi);
  float ax = max(
      max(max(nf0 ? 0.0f : fabs(flo.x), nf1 ? 0.0f : fabs(flo.y)),
          max(nf2 ? 0.0f : fabs(flo.z), nf3 ? 0.0f : fabs(flo.w))),
      max(max(nf4 ? 0.0f : fabs(fhi.x), nf5 ? 0.0f : fabs(fhi.y)),
          max(nf6 ? 0.0f : fabs(fhi.z), nf7 ? 0.0f : fabs(fhi.w))));
  ax = max(ax, simd_shuffle_xor(ax, ushort(1)));
  ax = max(ax, simd_shuffle_xor(ax, ushort(2)));
  ax = max(ax, simd_shuffle_xor(ax, ushort(4)));
  const float amax = ax;

  uint nf_any = (nf0 || nf1 || nf2 || nf3 || nf4 || nf5 || nf6 || nf7) ? 1u : 0u;
  nf_any |= simd_shuffle_xor(nf_any, ushort(1));
  nf_any |= simd_shuffle_xor(nf_any, ushort(2));
  nf_any |= simd_shuffle_xor(nf_any, ushort(4));
  const bool any_nf = (nf_any != 0u);

  const bool coded = (!any_nf) && (amax > 0x1p-100f);
  const float inv = coded ? metal::precise::divide(127.0f, amax) : 0.0f;
  const float scale = coded ? metal::precise::divide(amax, 127.0f) : 0.0f;
  const char4 qlo = coded
      ? char4(
            int(clamp(rint(flo.x * inv), -127.0f, 127.0f)),
            int(clamp(rint(flo.y * inv), -127.0f, 127.0f)),
            int(clamp(rint(flo.z * inv), -127.0f, 127.0f)),
            int(clamp(rint(flo.w * inv), -127.0f, 127.0f)))
      : char4(0);
  const char4 qhi = coded
      ? char4(
            int(clamp(rint(fhi.x * inv), -127.0f, 127.0f)),
            int(clamp(rint(fhi.y * inv), -127.0f, 127.0f)),
            int(clamp(rint(fhi.z * inv), -127.0f, 127.0f)),
            int(clamp(rint(fhi.w * inv), -127.0f, 127.0f)))
      : char4(0);
  xq_out = uint2(as_type<uint>(qlo), as_type<uint>(qhi));
  sa_bits_out = any_nf ? 0x7fc00000u : as_type<uint>(scale);
}

// Per-64 symmetric INT8 activation quantizer over 4 contiguous lanes x 16 BF16 elements = 64 elems.
// Matches `qwen4_tiled64_int8_quantize` (Splash `int8_activations.h`) bit-for-bit using only
// 2 `simd_shuffle_xor(1, 2)` hops and 1 single 16-byte `uint4` store per lane.
inline void qwen_image_quantize_4lane_bf16(
    bfloat4 o0,
    bfloat4 o1,
    bfloat4 o2,
    bfloat4 o3,
    bool is_leader,
    thread uint4& xq_out,
    thread uint& sa_bits_out) {
  const ushort4 u0 = as_type<ushort4>(o0);
  const ushort4 u1 = as_type<ushort4>(o1);
  const ushort4 u2 = as_type<ushort4>(o2);
  const ushort4 u3 = as_type<ushort4>(o3);
  const bool4 nf0 = (u0 & ushort4(0x7f80u)) == ushort4(0x7f80u);
  const bool4 nf1 = (u1 & ushort4(0x7f80u)) == ushort4(0x7f80u);
  const bool4 nf2 = (u2 & ushort4(0x7f80u)) == ushort4(0x7f80u);
  const bool4 nf3 = (u3 & ushort4(0x7f80u)) == ushort4(0x7f80u);

  const float4 f0 = float4(o0);
  const float4 f1 = float4(o1);
  const float4 f2 = float4(o2);
  const float4 f3 = float4(o3);
  const float a0 = max(
      max(nf0.x ? 0.0f : fabs(f0.x), nf0.y ? 0.0f : fabs(f0.y)),
      max(nf0.z ? 0.0f : fabs(f0.z), nf0.w ? 0.0f : fabs(f0.w)));
  const float a1 = max(
      max(nf1.x ? 0.0f : fabs(f1.x), nf1.y ? 0.0f : fabs(f1.y)),
      max(nf1.z ? 0.0f : fabs(f1.z), nf1.w ? 0.0f : fabs(f1.w)));
  const float a2 = max(
      max(nf2.x ? 0.0f : fabs(f2.x), nf2.y ? 0.0f : fabs(f2.y)),
      max(nf2.z ? 0.0f : fabs(f2.z), nf2.w ? 0.0f : fabs(f2.w)));
  const float a3 = max(
      max(nf3.x ? 0.0f : fabs(f3.x), nf3.y ? 0.0f : fabs(f3.y)),
      max(nf3.z ? 0.0f : fabs(f3.z), nf3.w ? 0.0f : fabs(f3.w)));

  float ax = max(max(a0, a1), max(a2, a3));
  ax = max(ax, simd_shuffle_xor(ax, ushort(1)));
  ax = max(ax, simd_shuffle_xor(ax, ushort(2)));
  const float amax = ax;

  uint nf_any = (any(nf0) || any(nf1) || any(nf2) || any(nf3)) ? 1u : 0u;
  nf_any |= simd_shuffle_xor(nf_any, ushort(1));
  nf_any |= simd_shuffle_xor(nf_any, ushort(2));
  const bool any_nf = (nf_any != 0u);

  const bool coded = (!any_nf) && (amax > 0x1p-100f);
  const float inv = coded ? metal::precise::divide(127.0f, amax) : 0.0f;
  const char4 q0 = coded
      ? char4(
            int(clamp(rint(f0.x * inv), -127.0f, 127.0f)),
            int(clamp(rint(f0.y * inv), -127.0f, 127.0f)),
            int(clamp(rint(f0.z * inv), -127.0f, 127.0f)),
            int(clamp(rint(f0.w * inv), -127.0f, 127.0f)))
      : char4(0);
  const char4 q1 = coded
      ? char4(
            int(clamp(rint(f1.x * inv), -127.0f, 127.0f)),
            int(clamp(rint(f1.y * inv), -127.0f, 127.0f)),
            int(clamp(rint(f1.z * inv), -127.0f, 127.0f)),
            int(clamp(rint(f1.w * inv), -127.0f, 127.0f)))
      : char4(0);
  const char4 q2 = coded
      ? char4(
            int(clamp(rint(f2.x * inv), -127.0f, 127.0f)),
            int(clamp(rint(f2.y * inv), -127.0f, 127.0f)),
            int(clamp(rint(f2.z * inv), -127.0f, 127.0f)),
            int(clamp(rint(f2.w * inv), -127.0f, 127.0f)))
      : char4(0);
  const char4 q3 = coded
      ? char4(
            int(clamp(rint(f3.x * inv), -127.0f, 127.0f)),
            int(clamp(rint(f3.y * inv), -127.0f, 127.0f)),
            int(clamp(rint(f3.z * inv), -127.0f, 127.0f)),
            int(clamp(rint(f3.w * inv), -127.0f, 127.0f)))
      : char4(0);
  xq_out = uint4(as_type<uint>(q0), as_type<uint>(q1), as_type<uint>(q2), as_type<uint>(q3));
  if (is_leader) {
    const float scale = coded ? metal::precise::divide(amax, 127.0f) : 0.0f;
    sa_bits_out = any_nf ? 0x7fc00000u : as_type<uint>(scale);
  }
}

// ============================================================================
// 1A. Dedicated Fast Path: Affine-Free LayerNorm + AdaLN Mod (C == 3072, BF16)
//     Grid: (S, B, 1), TG: (192, 1, 1) (6 SGs x 2 x 16B uint4 loads/stores).
//     Zero e0..e3 branches, zero 64-bit div/mod, zero dead registers.
// ============================================================================

[[kernel, max_total_threads_per_threadgroup(192)]] void
qwen_image_ln_mod_3072_bf16(
    const device bfloat* x [[buffer(0)]],
    const device bfloat* scale_t [[buffer(1)]],
    const device bfloat* shift_t [[buffer(2)]],
    const device bfloat* scale_0 [[buffer(3)]],
    const device bfloat* shift_0 [[buffer(4)]],
    device bfloat* out [[buffer(5)]],
    constant QwenImageLnModParams& p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tpg [[threadgroups_per_grid]],
    uint lid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]]) {
  constexpr uint kVec8PerRow = 384u; // 3072 / 8
  constexpr float kInvC = 1.0f / 3072.0f;

  const uint b = tgid.y;
  if (b >= p.B || tgid.x >= p.S) {
    return;
  }

  threadgroup float sg_sums[6];
  threadgroup float sg_vars[6];

  const bool has_zero = (p.has_zero_cond != 0u);
  const bool add_one = (p.scale_plus_one != 0u);
  const ulong b_off = ulong(b) * ulong(kVec8PerRow);

  const device uint4* x8 = reinterpret_cast<const device uint4*>(x);
  const device uint4* sc_t8 =
      reinterpret_cast<const device uint4*>(scale_t) + (((p.batch_flags & 1u) != 0u) ? b_off : 0ul);
  const device uint4* sh_t8 =
      reinterpret_cast<const device uint4*>(shift_t) + (((p.batch_flags & 2u) != 0u) ? b_off : 0ul);
  const device uint4* sc_08 =
      reinterpret_cast<const device uint4*>(scale_0) + (((p.batch_flags & 4u) != 0u) ? b_off : 0ul);
  const device uint4* sh_08 =
      reinterpret_cast<const device uint4*>(shift_0) + (((p.batch_flags & 8u) != 0u) ? b_off : 0ul);
  device uint4* out8 = reinterpret_cast<device uint4*>(out);

  const uint i0 = lid;
  const uint i1 = lid + 192u;

  for (uint s = tgid.x; s < p.S; s += tpg.x) {
    const ulong row_base = (ulong(b) * ulong(p.S) + ulong(s)) * ulong(kVec8PerRow);
    const uint4 ux0 = x8[row_base + ulong(i0)];
    const uint4 ux1 = x8[row_base + ulong(i1)];

    float4 v0 = float4(as_type<bfloat4>(ux0.xy));
    float4 v1 = float4(as_type<bfloat4>(ux0.zw));
    float4 v2 = float4(as_type<bfloat4>(ux1.xy));
    float4 v3 = float4(as_type<bfloat4>(ux1.zw));

    float sum = ((v0.x + v0.y) + (v0.z + v0.w)) + ((v1.x + v1.y) + (v1.z + v1.w)) +
        ((v2.x + v2.y) + (v2.z + v2.w)) + ((v3.x + v3.y) + (v3.z + v3.w));
    sum = simd_sum(sum);
    if (lane == 0u) {
      sg_sums[sgid] = sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sum = simd_sum(lane < 6u ? sg_sums[lane] : 0.0f);
    const float mean = sum * kInvC;

    v0 -= mean;
    v1 -= mean;
    v2 -= mean;
    v3 -= mean;
    const float4 s0 = v0 * v0;
    const float4 s1 = v1 * v1;
    const float4 s2 = v2 * v2;
    const float4 s3 = v3 * v3;
    float vsq = ((s0.x + s0.y) + (s0.z + s0.w)) + ((s1.x + s1.y) + (s1.z + s1.w)) +
        ((s2.x + s2.y) + (s2.z + s2.w)) + ((s3.x + s3.y) + (s3.z + s3.w));
    vsq = simd_sum(vsq);
    if (lane == 0u) {
      sg_vars[sgid] = vsq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    vsq = simd_sum(lane < 6u ? sg_vars[lane] : 0.0f);
    const float inv_std = metal::precise::rsqrt(max(vsq * kInvC, 0.0f) + p.eps);

    const bool use_zero = has_zero && (s >= p.target_len);
    const device uint4* sc8 = use_zero ? sc_08 : sc_t8;
    const device uint4* sh8 = use_zero ? sh_08 : sh_t8;

    const uint4 usc0 = sc8[i0];
    const uint4 usc1 = sc8[i1];
    const uint4 ush0 = sh8[i0];
    const uint4 ush1 = sh8[i1];

    float4 sc0 = float4(as_type<bfloat4>(usc0.xy));
    float4 sc1 = float4(as_type<bfloat4>(usc0.zw));
    float4 sc2 = float4(as_type<bfloat4>(usc1.xy));
    float4 sc3 = float4(as_type<bfloat4>(usc1.zw));
    if (add_one) {
      sc0 += 1.0f;
      sc1 += 1.0f;
      sc2 += 1.0f;
      sc3 += 1.0f;
    }

    const bfloat4 o0 = bfloat4((v0 * inv_std) * sc0 + float4(as_type<bfloat4>(ush0.xy)));
    const bfloat4 o1 = bfloat4((v1 * inv_std) * sc1 + float4(as_type<bfloat4>(ush0.zw)));
    const bfloat4 o2 = bfloat4((v2 * inv_std) * sc2 + float4(as_type<bfloat4>(ush1.xy)));
    const bfloat4 o3 = bfloat4((v3 * inv_std) * sc3 + float4(as_type<bfloat4>(ush1.zw)));

    out8[row_base + ulong(i0)] = uint4(as_type<uint2>(o0), as_type<uint2>(o1));
    out8[row_base + ulong(i1)] = uint4(as_type<uint2>(o2), as_type<uint2>(o3));

    if (s + tpg.x < p.S) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
}

// ============================================================================
// 1A-i8. Dedicated Fast Path: LN + AdaLN Mod + Fused Per-64 INT8 Quantize
//        (B == 1, C == 3072, BF16)
//        Grid: (min(M_pad, 1048576), 1, 1), TG: (192, 1, 1) (6 SGs x 2 x 16B uint4).
//        8 contiguous lanes x 8 BF16s = 64 contiguous elements = 1 exact g64 group;
//        3 simd_shuffle_xor(1, 2, 4), 0 extra TG mem, 0 extra barriers.
//        Tail rows s in [S, M_pad) zero-pad xq and x_sa cleanly without touching x or out_m.
// ============================================================================

[[kernel, max_total_threads_per_threadgroup(192)]] void
qwen_image_ln_mod_3072_i8_bf16(
    const device bfloat* x [[buffer(0)]],
    const device bfloat* scale_t [[buffer(1)]],
    const device bfloat* shift_t [[buffer(2)]],
    const device bfloat* scale_0 [[buffer(3)]],
    const device bfloat* shift_0 [[buffer(4)]],
    device bfloat* out_m [[buffer(5)]],
    device int8_t* out_xq [[buffer(6)]],
    device float* out_x_sa [[buffer(7)]],
    constant QwenImageLnModI8Params& p [[buffer(8)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tpg [[threadgroups_per_grid]],
    uint lid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]]) {
  constexpr uint kVec8PerRow = 384u; // 3072 / 8
  constexpr float kInvC = 1.0f / 3072.0f;

  if (tgid >= p.M_pad) {
    return;
  }

  threadgroup float sg_sums[6];
  threadgroup float sg_vars[6];

  const bool has_zero = (p.has_zero_cond != 0u);
  const bool emit_m = (p.emit_m_out != 0u);
  const bool add_one = (p.scale_plus_one != 0u);

  const device uint4* x8 = reinterpret_cast<const device uint4*>(x);
  const device uint4* sc_t8 = reinterpret_cast<const device uint4*>(scale_t);
  const device uint4* sh_t8 = reinterpret_cast<const device uint4*>(shift_t);
  const device uint4* sc_08 = reinterpret_cast<const device uint4*>(scale_0);
  const device uint4* sh_08 = reinterpret_cast<const device uint4*>(shift_0);
  device uint4* out_m8 = reinterpret_cast<device uint4*>(out_m);
  device uint2* xq8 = reinterpret_cast<device uint2*>(out_xq);
  device uint* sa_out = reinterpret_cast<device uint*>(out_x_sa);

  const uint i0 = lid;
  const uint i1 = lid + 192u;
  const uint g64_0 = lid >> 3u;       // 0..23
  const uint g64_1 = g64_0 + 24u;     // 24..47
  const bool is_leader = ((lane & 7u) == 0u);
  const ulong sa_off0 = ulong(g64_0) * ulong(p.M_pad);
  const ulong sa_off1 = ulong(g64_1) * ulong(p.M_pad);

  for (uint s = tgid; s < p.M_pad; s += tpg) {
    const ulong row_base = ulong(s) * ulong(kVec8PerRow);
    if (s >= p.S) {
      xq8[row_base + ulong(i0)] = uint2(0u);
      xq8[row_base + ulong(i1)] = uint2(0u);
      if (is_leader) {
        sa_out[sa_off0 + ulong(s)] = 0u;
        sa_out[sa_off1 + ulong(s)] = 0u;
      }
      continue;
    }

    const uint4 ux0 = x8[row_base + ulong(i0)];
    const uint4 ux1 = x8[row_base + ulong(i1)];

    float4 v0 = float4(as_type<bfloat4>(ux0.xy));
    float4 v1 = float4(as_type<bfloat4>(ux0.zw));
    float4 v2 = float4(as_type<bfloat4>(ux1.xy));
    float4 v3 = float4(as_type<bfloat4>(ux1.zw));

    float sum = ((v0.x + v0.y) + (v0.z + v0.w)) + ((v1.x + v1.y) + (v1.z + v1.w)) +
        ((v2.x + v2.y) + (v2.z + v2.w)) + ((v3.x + v3.y) + (v3.z + v3.w));
    sum = simd_sum(sum);
    if (lane == 0u) {
      sg_sums[sgid] = sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sum = simd_sum(lane < 6u ? sg_sums[lane] : 0.0f);
    const float mean = sum * kInvC;

    v0 -= mean;
    v1 -= mean;
    v2 -= mean;
    v3 -= mean;
    const float4 s0 = v0 * v0;
    const float4 s1 = v1 * v1;
    const float4 s2 = v2 * v2;
    const float4 s3 = v3 * v3;
    float vsq = ((s0.x + s0.y) + (s0.z + s0.w)) + ((s1.x + s1.y) + (s1.z + s1.w)) +
        ((s2.x + s2.y) + (s2.z + s2.w)) + ((s3.x + s3.y) + (s3.z + s3.w));
    vsq = simd_sum(vsq);
    if (lane == 0u) {
      sg_vars[sgid] = vsq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    vsq = simd_sum(lane < 6u ? sg_vars[lane] : 0.0f);
    const float inv_std = metal::precise::rsqrt(max(vsq * kInvC, 0.0f) + p.eps);

    const bool use_zero = has_zero && (s >= p.target_len);
    const device uint4* sc8 = use_zero ? sc_08 : sc_t8;
    const device uint4* sh8 = use_zero ? sh_08 : sh_t8;

    const uint4 usc0 = sc8[i0];
    const uint4 usc1 = sc8[i1];
    const uint4 ush0 = sh8[i0];
    const uint4 ush1 = sh8[i1];

    float4 sc0 = float4(as_type<bfloat4>(usc0.xy));
    float4 sc1 = float4(as_type<bfloat4>(usc0.zw));
    float4 sc2 = float4(as_type<bfloat4>(usc1.xy));
    float4 sc3 = float4(as_type<bfloat4>(usc1.zw));
    if (add_one) {
      sc0 += 1.0f;
      sc1 += 1.0f;
      sc2 += 1.0f;
      sc3 += 1.0f;
    }

    const bfloat4 o0 = bfloat4((v0 * inv_std) * sc0 + float4(as_type<bfloat4>(ush0.xy)));
    const bfloat4 o1 = bfloat4((v1 * inv_std) * sc1 + float4(as_type<bfloat4>(ush0.zw)));
    const bfloat4 o2 = bfloat4((v2 * inv_std) * sc2 + float4(as_type<bfloat4>(ush1.xy)));
    const bfloat4 o3 = bfloat4((v3 * inv_std) * sc3 + float4(as_type<bfloat4>(ush1.zw)));

    if (emit_m) {
      out_m8[row_base + ulong(i0)] = uint4(as_type<uint2>(o0), as_type<uint2>(o1));
      out_m8[row_base + ulong(i1)] = uint4(as_type<uint2>(o2), as_type<uint2>(o3));
    }

    uint2 xq0, xq1;
    uint sa0, sa1;
    qwen_image_quantize_8lane_bf8(o0, o1, xq0, sa0);
    qwen_image_quantize_8lane_bf8(o2, o3, xq1, sa1);
    xq8[row_base + ulong(i0)] = xq0;
    xq8[row_base + ulong(i1)] = xq1;
    if (is_leader) {
      sa_out[sa_off0 + ulong(s)] = sa0;
      sa_out[sa_off1 + ulong(s)] = sa1;
    }

    if (s + tpg < p.S) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
}

// ============================================================================
// 1B. General Affine-Free LayerNorm + AdaLN Modulation (with optional zero_cond_t)
//     Grid: (S, B, 1), TG: (256, 1, 1) (8 simdgroups).
// ============================================================================

template <typename T, typename T4>
kernel void qwen_image_ln_mod_impl(
    const device T* x [[buffer(0)]],
    const device T* scale_t [[buffer(1)]],
    const device T* shift_t [[buffer(2)]],
    const device T* scale_0 [[buffer(3)]],
    const device T* shift_0 [[buffer(4)]],
    device T* out [[buffer(5)]],
    constant QwenImageLnModParams& p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tpg [[threadgroups_per_grid]],
    uint lid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]]) {
  const uint b = tgid.y;
  if (b >= p.B || tgid.x >= p.S) {
    return;
  }

  threadgroup float sg_sums[8];
  threadgroup float sg_vars[8];

  const bool has_zero = (p.has_zero_cond != 0u);
  const bool add_one = (p.scale_plus_one != 0u);
  const float inv_c = 1.0f / float(p.C);

  // Register-cached 1-read vec4 path for C <= 4096 and C % 4 == 0.
  if (p.C <= 4096u && (p.C & 3u) == 0u) {
    const uint C4 = p.C >> 2u;
    const uint i0 = lid;
    const uint i1 = lid + 256u;
    const uint i2 = lid + 512u;
    const uint i3 = lid + 768u;
    const bool e0 = i0 < C4;
    const bool e1 = i1 < C4;
    const bool e2 = i2 < C4;
    const bool e3 = i3 < C4;

    const ulong b_off = ulong(b) * ulong(C4);
    const device T4* x4 = reinterpret_cast<const device T4*>(x);
    const device T4* sc_t4 =
        reinterpret_cast<const device T4*>(scale_t) + (((p.batch_flags & 1u) != 0u) ? b_off : 0ul);
    const device T4* sh_t4 =
        reinterpret_cast<const device T4*>(shift_t) + (((p.batch_flags & 2u) != 0u) ? b_off : 0ul);
    const device T4* sc_04 =
        reinterpret_cast<const device T4*>(scale_0) + (((p.batch_flags & 4u) != 0u) ? b_off : 0ul);
    const device T4* sh_04 =
        reinterpret_cast<const device T4*>(shift_0) + (((p.batch_flags & 8u) != 0u) ? b_off : 0ul);
    device T4* out4 = reinterpret_cast<device T4*>(out);

    for (uint s = tgid.x; s < p.S; s += tpg.x) {
      const ulong row_base = (ulong(b) * ulong(p.S) + ulong(s)) * ulong(C4);
      float4 v0 = float4(0.0f);
      float4 v1 = float4(0.0f);
      float4 v2 = float4(0.0f);
      float4 v3 = float4(0.0f);
      float sum = 0.0f;

      if (e0) {
        v0 = float4(x4[row_base + i0]);
        sum += (v0.x + v0.y) + (v0.z + v0.w);
      }
      if (e1) {
        v1 = float4(x4[row_base + i1]);
        sum += (v1.x + v1.y) + (v1.z + v1.w);
      }
      if (e2) {
        v2 = float4(x4[row_base + i2]);
        sum += (v2.x + v2.y) + (v2.z + v2.w);
      }
      if (e3) {
        v3 = float4(x4[row_base + i3]);
        sum += (v3.x + v3.y) + (v3.z + v3.w);
      }

      sum = simd_sum(sum);
      if (lane == 0u) {
        sg_sums[sgid] = sum;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      sum = simd_sum(lane < 8u ? sg_sums[lane] : 0.0f);
      const float mean = sum * inv_c;

      float vsq = 0.0f;
      if (e0) {
        v0 = v0 - mean;
        const float4 s0 = v0 * v0;
        vsq += (s0.x + s0.y) + (s0.z + s0.w);
      }
      if (e1) {
        v1 = v1 - mean;
        const float4 s1 = v1 * v1;
        vsq += (s1.x + s1.y) + (s1.z + s1.w);
      }
      if (e2) {
        v2 = v2 - mean;
        const float4 s2 = v2 * v2;
        vsq += (s2.x + s2.y) + (s2.z + s2.w);
      }
      if (e3) {
        v3 = v3 - mean;
        const float4 s3 = v3 * v3;
        vsq += (s3.x + s3.y) + (s3.z + s3.w);
      }

      vsq = simd_sum(vsq);
      if (lane == 0u) {
        sg_vars[sgid] = vsq;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      vsq = simd_sum(lane < 8u ? sg_vars[lane] : 0.0f);
      const float inv_std = metal::precise::rsqrt(max(vsq * inv_c, 0.0f) + p.eps);

      const bool use_zero = has_zero && (s >= p.target_len);
      const device T4* sc4 = use_zero ? sc_04 : sc_t4;
      const device T4* sh4 = use_zero ? sh_04 : sh_t4;

      if (e0) {
        const float4 sc = add_one ? (float4(sc4[i0]) + 1.0f) : float4(sc4[i0]);
        out4[row_base + i0] = T4((v0 * inv_std) * sc + float4(sh4[i0]));
      }
      if (e1) {
        const float4 sc = add_one ? (float4(sc4[i1]) + 1.0f) : float4(sc4[i1]);
        out4[row_base + i1] = T4((v1 * inv_std) * sc + float4(sh4[i1]));
      }
      if (e2) {
        const float4 sc = add_one ? (float4(sc4[i2]) + 1.0f) : float4(sc4[i2]);
        out4[row_base + i2] = T4((v2 * inv_std) * sc + float4(sh4[i2]));
      }
      if (e3) {
        const float4 sc = add_one ? (float4(sc4[i3]) + 1.0f) : float4(sc4[i3]);
        out4[row_base + i3] = T4((v3 * inv_std) * sc + float4(sh4[i3]));
      }

      if (s + tpg.x < p.S) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
    }
    return;
  }

  // General 2-pass scalar fallback for C > 4096 or C % 4 != 0.
  const ulong b_off = ulong(b) * ulong(p.C);
  const device T* sc_t = scale_t + (((p.batch_flags & 1u) != 0u) ? b_off : 0ul);
  const device T* sh_t = shift_t + (((p.batch_flags & 2u) != 0u) ? b_off : 0ul);
  const device T* sc_0 = scale_0 + (((p.batch_flags & 4u) != 0u) ? b_off : 0ul);
  const device T* sh_0 = shift_0 + (((p.batch_flags & 8u) != 0u) ? b_off : 0ul);

  for (uint s = tgid.x; s < p.S; s += tpg.x) {
    const ulong row_base = (ulong(b) * ulong(p.S) + ulong(s)) * ulong(p.C);
    float sum = 0.0f;
    for (uint c = lid; c < p.C; c += 256u) {
      sum += float(x[row_base + c]);
    }
    sum = simd_sum(sum);
    if (lane == 0u) {
      sg_sums[sgid] = sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sum = simd_sum(lane < 8u ? sg_sums[lane] : 0.0f);
    const float mean = sum * inv_c;

    float vsq = 0.0f;
    for (uint c = lid; c < p.C; c += 256u) {
      const float d = float(x[row_base + c]) - mean;
      vsq += d * d;
    }
    vsq = simd_sum(vsq);
    if (lane == 0u) {
      sg_vars[sgid] = vsq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    vsq = simd_sum(lane < 8u ? sg_vars[lane] : 0.0f);
    const float inv_std = metal::precise::rsqrt(max(vsq * inv_c, 0.0f) + p.eps);

    const bool use_zero = has_zero && (s >= p.target_len);
    const device T* sc = use_zero ? sc_0 : sc_t;
    const device T* sh = use_zero ? sh_0 : sh_t;

    for (uint c = lid; c < p.C; c += 256u) {
      const float v = float(x[row_base + c]);
      const float scv = add_one ? (float(sc[c]) + 1.0f) : float(sc[c]);
      out[row_base + c] = T(((v - mean) * inv_std) * scv + float(sh[c]));
    }

    if (s + tpg.x < p.S) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
}

template [[host_name("qwen_image_ln_mod_bf16")]]
kernel void qwen_image_ln_mod_impl<bfloat, bfloat4>(
    const device bfloat*, const device bfloat*, const device bfloat*,
    const device bfloat*, const device bfloat*, device bfloat*,
    constant QwenImageLnModParams&, uint2, uint2, uint, uint, uint);

template [[host_name("qwen_image_ln_mod_f16")]]
kernel void qwen_image_ln_mod_impl<half, half4>(
    const device half*, const device half*, const device half*,
    const device half*, const device half*, device half*,
    constant QwenImageLnModParams&, uint2, uint2, uint, uint, uint);

template [[host_name("qwen_image_ln_mod_f32")]]
kernel void qwen_image_ln_mod_impl<float, float4>(
    const device float*, const device float*, const device float*,
    const device float*, const device float*, device float*,
    constant QwenImageLnModParams&, uint2, uint2, uint, uint, uint);

// ============================================================================
// 2A. Dedicated Fast Path: Gated Residual Add + Optional LN + AdaLN Mod (C == 3072, BF16, has_bias == 0)
//     Grid: (S, B, 1), TG: (192, 1, 1) (6 SGs x 2 x 16B uint4 loads/stores).
//     Zero e0..e3 branches, zero bf0..bf3/v3 dead regs, zero +0.0f, zero 64-bit div/mod.
// ============================================================================

[[kernel, max_total_threads_per_threadgroup(192)]] void
qwen_image_gated_add_ln_mod_3072_bf16(
    const device bfloat* x [[buffer(0)]],
    const device bfloat* delta [[buffer(1)]],
    const device bfloat* bias [[buffer(2)]],
    const device bfloat* gate_t [[buffer(3)]],
    const device bfloat* gate_0 [[buffer(4)]],
    const device bfloat* scale_t [[buffer(5)]],
    const device bfloat* shift_t [[buffer(6)]],
    const device bfloat* scale_0 [[buffer(7)]],
    const device bfloat* shift_0 [[buffer(8)]],
    device bfloat* h_out [[buffer(9)]],
    device bfloat* norm_out [[buffer(10)]],
    constant QwenImageGatedAddLnModParams& p [[buffer(11)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tpg [[threadgroups_per_grid]],
    uint lid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]]) {
  (void)bias;
  constexpr uint kVec8PerRow = 384u; // 3072 / 8
  constexpr float kInvC = 1.0f / 3072.0f;

  const uint b = tgid.y;
  if (b >= p.B || tgid.x >= p.S) {
    return;
  }

  threadgroup float sg_sums[6];
  threadgroup float sg_vars[6];

  const bool has_zero = (p.has_zero_cond != 0u);
  const bool emit_h = (p.emit_h_out != 0u);
  const bool emit_norm = (p.emit_norm != 0u);
  const bool add_one = (p.scale_plus_one != 0u);
  const ulong b_off = ulong(b) * ulong(kVec8PerRow);

  const device uint4* x8 = reinterpret_cast<const device uint4*>(x);
  const device uint4* d8 = reinterpret_cast<const device uint4*>(delta);
  const device uint4* gt8 =
      reinterpret_cast<const device uint4*>(gate_t) + (((p.batch_flags & 1u) != 0u) ? b_off : 0ul);
  const device uint4* g08 =
      reinterpret_cast<const device uint4*>(gate_0) + (((p.batch_flags & 2u) != 0u) ? b_off : 0ul);
  const device uint4* sc_t8 =
      reinterpret_cast<const device uint4*>(scale_t) + (((p.batch_flags & 4u) != 0u) ? b_off : 0ul);
  const device uint4* sh_t8 =
      reinterpret_cast<const device uint4*>(shift_t) + (((p.batch_flags & 8u) != 0u) ? b_off : 0ul);
  const device uint4* sc_08 =
      reinterpret_cast<const device uint4*>(scale_0) + (((p.batch_flags & 16u) != 0u) ? b_off : 0ul);
  const device uint4* sh_08 =
      reinterpret_cast<const device uint4*>(shift_0) + (((p.batch_flags & 32u) != 0u) ? b_off : 0ul);
  device uint4* h8_out = reinterpret_cast<device uint4*>(h_out);
  device uint4* n8_out = reinterpret_cast<device uint4*>(norm_out);

  const uint i0 = lid;
  const uint i1 = lid + 192u;

  for (uint s = tgid.x; s < p.S; s += tpg.x) {
    const ulong row_base = (ulong(b) * ulong(p.S) + ulong(s)) * ulong(kVec8PerRow);
    const bool use_zero = has_zero && (s >= p.target_len);
    const device uint4* g8 = use_zero ? g08 : gt8;

    const uint4 ux0 = x8[row_base + ulong(i0)];
    const uint4 ux1 = x8[row_base + ulong(i1)];
    const uint4 ud0 = d8[row_base + ulong(i0)];
    const uint4 ud1 = d8[row_base + ulong(i1)];
    const uint4 ug0 = g8[i0];
    const uint4 ug1 = g8[i1];

    const bfloat4 ht0 = bfloat4(
        float4(as_type<bfloat4>(ux0.xy)) +
        float4(as_type<bfloat4>(ud0.xy)) * float4(as_type<bfloat4>(ug0.xy)));
    const bfloat4 ht1 = bfloat4(
        float4(as_type<bfloat4>(ux0.zw)) +
        float4(as_type<bfloat4>(ud0.zw)) * float4(as_type<bfloat4>(ug0.zw)));
    const bfloat4 ht2 = bfloat4(
        float4(as_type<bfloat4>(ux1.xy)) +
        float4(as_type<bfloat4>(ud1.xy)) * float4(as_type<bfloat4>(ug1.xy)));
    const bfloat4 ht3 = bfloat4(
        float4(as_type<bfloat4>(ux1.zw)) +
        float4(as_type<bfloat4>(ud1.zw)) * float4(as_type<bfloat4>(ug1.zw)));

    if (emit_h) {
      h8_out[row_base + ulong(i0)] = uint4(as_type<uint2>(ht0), as_type<uint2>(ht1));
      h8_out[row_base + ulong(i1)] = uint4(as_type<uint2>(ht2), as_type<uint2>(ht3));
    }

    if (!emit_norm) {
      continue;
    }

    float4 v0 = float4(ht0);
    float4 v1 = float4(ht1);
    float4 v2 = float4(ht2);
    float4 v3 = float4(ht3);

    float sum = ((v0.x + v0.y) + (v0.z + v0.w)) + ((v1.x + v1.y) + (v1.z + v1.w)) +
        ((v2.x + v2.y) + (v2.z + v2.w)) + ((v3.x + v3.y) + (v3.z + v3.w));
    sum = simd_sum(sum);
    if (lane == 0u) {
      sg_sums[sgid] = sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sum = simd_sum(lane < 6u ? sg_sums[lane] : 0.0f);
    const float mean = sum * kInvC;

    v0 -= mean;
    v1 -= mean;
    v2 -= mean;
    v3 -= mean;
    const float4 s0 = v0 * v0;
    const float4 s1 = v1 * v1;
    const float4 s2 = v2 * v2;
    const float4 s3 = v3 * v3;
    float vsq = ((s0.x + s0.y) + (s0.z + s0.w)) + ((s1.x + s1.y) + (s1.z + s1.w)) +
        ((s2.x + s2.y) + (s2.z + s2.w)) + ((s3.x + s3.y) + (s3.z + s3.w));
    vsq = simd_sum(vsq);
    if (lane == 0u) {
      sg_vars[sgid] = vsq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    vsq = simd_sum(lane < 6u ? sg_vars[lane] : 0.0f);
    const float inv_std = metal::precise::rsqrt(max(vsq * kInvC, 0.0f) + p.eps);

    const device uint4* sc8 = use_zero ? sc_08 : sc_t8;
    const device uint4* sh8 = use_zero ? sh_08 : sh_t8;

    const uint4 usc0 = sc8[i0];
    const uint4 usc1 = sc8[i1];
    const uint4 ush0 = sh8[i0];
    const uint4 ush1 = sh8[i1];

    float4 sc0 = float4(as_type<bfloat4>(usc0.xy));
    float4 sc1 = float4(as_type<bfloat4>(usc0.zw));
    float4 sc2 = float4(as_type<bfloat4>(usc1.xy));
    float4 sc3 = float4(as_type<bfloat4>(usc1.zw));
    if (add_one) {
      sc0 += 1.0f;
      sc1 += 1.0f;
      sc2 += 1.0f;
      sc3 += 1.0f;
    }

    const bfloat4 o0 = bfloat4((v0 * inv_std) * sc0 + float4(as_type<bfloat4>(ush0.xy)));
    const bfloat4 o1 = bfloat4((v1 * inv_std) * sc1 + float4(as_type<bfloat4>(ush0.zw)));
    const bfloat4 o2 = bfloat4((v2 * inv_std) * sc2 + float4(as_type<bfloat4>(ush1.xy)));
    const bfloat4 o3 = bfloat4((v3 * inv_std) * sc3 + float4(as_type<bfloat4>(ush1.zw)));

    n8_out[row_base + ulong(i0)] = uint4(as_type<uint2>(o0), as_type<uint2>(o1));
    n8_out[row_base + ulong(i1)] = uint4(as_type<uint2>(o2), as_type<uint2>(o3));

    if (s + tpg.x < p.S) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
}

// ============================================================================
// 2A-i8. Dedicated Fast Path: Gated Residual Add + LN + AdaLN Mod + Fused Per-64 INT8 Quantize
//        (B == 1, C == 3072, BF16, has_bias == 0)
//        Grid: (min(M_pad, 1048576), 1, 1), TG: (192, 1, 1) (6 SGs x 2 x 16B uint4).
// ============================================================================

[[kernel, max_total_threads_per_threadgroup(192)]] void
qwen_image_gated_add_ln_mod_3072_i8_bf16(
    const device bfloat* x [[buffer(0)]],
    const device bfloat* delta [[buffer(1)]],
    const device bfloat* gate_t [[buffer(2)]],
    const device bfloat* gate_0 [[buffer(3)]],
    const device bfloat* scale_t [[buffer(4)]],
    const device bfloat* shift_t [[buffer(5)]],
    const device bfloat* scale_0 [[buffer(6)]],
    const device bfloat* shift_0 [[buffer(7)]],
    device bfloat* h_out [[buffer(8)]],
    device bfloat* out_m [[buffer(9)]],
    device int8_t* out_xq [[buffer(10)]],
    device float* out_x_sa [[buffer(11)]],
    constant QwenImageGatedAddLnModI8Params& p [[buffer(12)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tpg [[threadgroups_per_grid]],
    uint lid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]]) {
  constexpr uint kVec8PerRow = 384u; // 3072 / 8
  constexpr float kInvC = 1.0f / 3072.0f;

  if (tgid >= p.M_pad) {
    return;
  }

  threadgroup float sg_sums[6];
  threadgroup float sg_vars[6];

  const bool has_zero = (p.has_zero_cond != 0u);
  const bool emit_h = (p.emit_h_out != 0u);
  const bool emit_m = (p.emit_m_out != 0u);
  const bool add_one = (p.scale_plus_one != 0u);

  const device uint4* x8 = reinterpret_cast<const device uint4*>(x);
  const device uint4* d8 = reinterpret_cast<const device uint4*>(delta);
  const device uint4* gt8 = reinterpret_cast<const device uint4*>(gate_t);
  const device uint4* g08 = reinterpret_cast<const device uint4*>(gate_0);
  const device uint4* sc_t8 = reinterpret_cast<const device uint4*>(scale_t);
  const device uint4* sh_t8 = reinterpret_cast<const device uint4*>(shift_t);
  const device uint4* sc_08 = reinterpret_cast<const device uint4*>(scale_0);
  const device uint4* sh_08 = reinterpret_cast<const device uint4*>(shift_0);
  device uint4* h8_out = reinterpret_cast<device uint4*>(h_out);
  device uint4* out_m8 = reinterpret_cast<device uint4*>(out_m);
  device uint2* xq8 = reinterpret_cast<device uint2*>(out_xq);
  device uint* sa_out = reinterpret_cast<device uint*>(out_x_sa);

  const uint i0 = lid;
  const uint i1 = lid + 192u;
  const uint g64_0 = lid >> 3u;       // 0..23
  const uint g64_1 = g64_0 + 24u;     // 24..47
  const bool is_leader = ((lane & 7u) == 0u);
  const ulong sa_off0 = ulong(g64_0) * ulong(p.M_pad);
  const ulong sa_off1 = ulong(g64_1) * ulong(p.M_pad);

  for (uint s = tgid; s < p.M_pad; s += tpg) {
    const ulong row_base = ulong(s) * ulong(kVec8PerRow);
    if (s >= p.S) {
      xq8[row_base + ulong(i0)] = uint2(0u);
      xq8[row_base + ulong(i1)] = uint2(0u);
      if (is_leader) {
        sa_out[sa_off0 + ulong(s)] = 0u;
        sa_out[sa_off1 + ulong(s)] = 0u;
      }
      continue;
    }

    const bool use_zero = has_zero && (s >= p.target_len);
    const device uint4* g8 = use_zero ? g08 : gt8;

    const uint4 ux0 = x8[row_base + ulong(i0)];
    const uint4 ux1 = x8[row_base + ulong(i1)];
    const uint4 ud0 = d8[row_base + ulong(i0)];
    const uint4 ud1 = d8[row_base + ulong(i1)];
    const uint4 ug0 = g8[i0];
    const uint4 ug1 = g8[i1];

    const bfloat4 ht0 = bfloat4(
        float4(as_type<bfloat4>(ux0.xy)) +
        float4(as_type<bfloat4>(ud0.xy)) * float4(as_type<bfloat4>(ug0.xy)));
    const bfloat4 ht1 = bfloat4(
        float4(as_type<bfloat4>(ux0.zw)) +
        float4(as_type<bfloat4>(ud0.zw)) * float4(as_type<bfloat4>(ug0.zw)));
    const bfloat4 ht2 = bfloat4(
        float4(as_type<bfloat4>(ux1.xy)) +
        float4(as_type<bfloat4>(ud1.xy)) * float4(as_type<bfloat4>(ug1.xy)));
    const bfloat4 ht3 = bfloat4(
        float4(as_type<bfloat4>(ux1.zw)) +
        float4(as_type<bfloat4>(ud1.zw)) * float4(as_type<bfloat4>(ug1.zw)));

    if (emit_h) {
      h8_out[row_base + ulong(i0)] = uint4(as_type<uint2>(ht0), as_type<uint2>(ht1));
      h8_out[row_base + ulong(i1)] = uint4(as_type<uint2>(ht2), as_type<uint2>(ht3));
    }

    float4 v0 = float4(ht0);
    float4 v1 = float4(ht1);
    float4 v2 = float4(ht2);
    float4 v3 = float4(ht3);

    float sum = ((v0.x + v0.y) + (v0.z + v0.w)) + ((v1.x + v1.y) + (v1.z + v1.w)) +
        ((v2.x + v2.y) + (v2.z + v2.w)) + ((v3.x + v3.y) + (v3.z + v3.w));
    sum = simd_sum(sum);
    if (lane == 0u) {
      sg_sums[sgid] = sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sum = simd_sum(lane < 6u ? sg_sums[lane] : 0.0f);
    const float mean = sum * kInvC;

    v0 -= mean;
    v1 -= mean;
    v2 -= mean;
    v3 -= mean;
    const float4 s0 = v0 * v0;
    const float4 s1 = v1 * v1;
    const float4 s2 = v2 * v2;
    const float4 s3 = v3 * v3;
    float vsq = ((s0.x + s0.y) + (s0.z + s0.w)) + ((s1.x + s1.y) + (s1.z + s1.w)) +
        ((s2.x + s2.y) + (s2.z + s2.w)) + ((s3.x + s3.y) + (s3.z + s3.w));
    vsq = simd_sum(vsq);
    if (lane == 0u) {
      sg_vars[sgid] = vsq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    vsq = simd_sum(lane < 6u ? sg_vars[lane] : 0.0f);
    const float inv_std = metal::precise::rsqrt(max(vsq * kInvC, 0.0f) + p.eps);

    const device uint4* sc8 = use_zero ? sc_08 : sc_t8;
    const device uint4* sh8 = use_zero ? sh_08 : sh_t8;

    const uint4 usc0 = sc8[i0];
    const uint4 usc1 = sc8[i1];
    const uint4 ush0 = sh8[i0];
    const uint4 ush1 = sh8[i1];

    float4 sc0 = float4(as_type<bfloat4>(usc0.xy));
    float4 sc1 = float4(as_type<bfloat4>(usc0.zw));
    float4 sc2 = float4(as_type<bfloat4>(usc1.xy));
    float4 sc3 = float4(as_type<bfloat4>(usc1.zw));
    if (add_one) {
      sc0 += 1.0f;
      sc1 += 1.0f;
      sc2 += 1.0f;
      sc3 += 1.0f;
    }

    const bfloat4 o0 = bfloat4((v0 * inv_std) * sc0 + float4(as_type<bfloat4>(ush0.xy)));
    const bfloat4 o1 = bfloat4((v1 * inv_std) * sc1 + float4(as_type<bfloat4>(ush0.zw)));
    const bfloat4 o2 = bfloat4((v2 * inv_std) * sc2 + float4(as_type<bfloat4>(ush1.xy)));
    const bfloat4 o3 = bfloat4((v3 * inv_std) * sc3 + float4(as_type<bfloat4>(ush1.zw)));

    if (emit_m) {
      out_m8[row_base + ulong(i0)] = uint4(as_type<uint2>(o0), as_type<uint2>(o1));
      out_m8[row_base + ulong(i1)] = uint4(as_type<uint2>(o2), as_type<uint2>(o3));
    }

    uint2 xq0, xq1;
    uint sa0, sa1;
    qwen_image_quantize_8lane_bf8(o0, o1, xq0, sa0);
    qwen_image_quantize_8lane_bf8(o2, o3, xq1, sa1);
    xq8[row_base + ulong(i0)] = xq0;
    xq8[row_base + ulong(i1)] = xq1;
    if (is_leader) {
      sa_out[sa_off0 + ulong(s)] = sa0;
      sa_out[sa_off1 + ulong(s)] = sa1;
    }

    if (s + tpg < p.S) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
}

// ============================================================================
// 2B. General Fused Gated Residual Add (+ Optional Bias) + Optional LN + AdaLN Mod
//     Grid: (S, B, 1), TG: (256, 1, 1) (8 simdgroups).
// ============================================================================

template <typename T, typename T4>
kernel void qwen_image_gated_add_ln_mod_impl(
    const device T* x [[buffer(0)]],
    const device T* delta [[buffer(1)]],
    const device T* bias [[buffer(2)]],
    const device T* gate_t [[buffer(3)]],
    const device T* gate_0 [[buffer(4)]],
    const device T* scale_t [[buffer(5)]],
    const device T* shift_t [[buffer(6)]],
    const device T* scale_0 [[buffer(7)]],
    const device T* shift_0 [[buffer(8)]],
    device T* h_out [[buffer(9)]],
    device T* norm_out [[buffer(10)]],
    constant QwenImageGatedAddLnModParams& p [[buffer(11)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tpg [[threadgroups_per_grid]],
    uint lid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]]) {
  const uint b = tgid.y;
  if (b >= p.B || tgid.x >= p.S) {
    return;
  }

  threadgroup float sg_sums[8];
  threadgroup float sg_vars[8];

  const bool has_bias = (p.has_bias != 0u);
  const bool has_zero = (p.has_zero_cond != 0u);
  const bool emit_h = (p.emit_h_out != 0u);
  const bool emit_norm = (p.emit_norm != 0u);
  const bool add_one = (p.scale_plus_one != 0u);
  const float inv_c = 1.0f / float(p.C);

  // Register-cached 1-pass vec4 path for C <= 4096 and C % 4 == 0.
  if (p.C <= 4096u && (p.C & 3u) == 0u) {
    const uint C4 = p.C >> 2u;
    const uint i0 = lid;
    const uint i1 = lid + 256u;
    const uint i2 = lid + 512u;
    const uint i3 = lid + 768u;
    const bool e0 = i0 < C4;
    const bool e1 = i1 < C4;
    const bool e2 = i2 < C4;
    const bool e3 = i3 < C4;

    const ulong b_off = ulong(b) * ulong(C4);
    const device T4* x4 = reinterpret_cast<const device T4*>(x);
    const device T4* d4 = reinterpret_cast<const device T4*>(delta);
    const device T4* b4 = reinterpret_cast<const device T4*>(bias);
    const device T4* gt4 =
        reinterpret_cast<const device T4*>(gate_t) + (((p.batch_flags & 1u) != 0u) ? b_off : 0ul);
    const device T4* g04 =
        reinterpret_cast<const device T4*>(gate_0) + (((p.batch_flags & 2u) != 0u) ? b_off : 0ul);
    const device T4* sc_t4 =
        reinterpret_cast<const device T4*>(scale_t) + (((p.batch_flags & 4u) != 0u) ? b_off : 0ul);
    const device T4* sh_t4 =
        reinterpret_cast<const device T4*>(shift_t) + (((p.batch_flags & 8u) != 0u) ? b_off : 0ul);
    const device T4* sc_04 =
        reinterpret_cast<const device T4*>(scale_0) + (((p.batch_flags & 16u) != 0u) ? b_off : 0ul);
    const device T4* sh_04 =
        reinterpret_cast<const device T4*>(shift_0) + (((p.batch_flags & 32u) != 0u) ? b_off : 0ul);
    device T4* h4_out = reinterpret_cast<device T4*>(h_out);
    device T4* n4_out = reinterpret_cast<device T4*>(norm_out);

    const float4 bf0 = (has_bias && e0) ? float4(b4[i0]) : float4(0.0f);
    const float4 bf1 = (has_bias && e1) ? float4(b4[i1]) : float4(0.0f);
    const float4 bf2 = (has_bias && e2) ? float4(b4[i2]) : float4(0.0f);
    const float4 bf3 = (has_bias && e3) ? float4(b4[i3]) : float4(0.0f);

    for (uint s = tgid.x; s < p.S; s += tpg.x) {
      const ulong row_base = (ulong(b) * ulong(p.S) + ulong(s)) * ulong(C4);
      const bool use_zero = has_zero && (s >= p.target_len);
      const device T4* g4 = use_zero ? g04 : gt4;

      float4 v0 = float4(0.0f);
      float4 v1 = float4(0.0f);
      float4 v2 = float4(0.0f);
      float4 v3 = float4(0.0f);
      float sum = 0.0f;

      if (e0) {
        const float4 dv = has_bias ? (float4(d4[row_base + i0]) + bf0) : float4(d4[row_base + i0]);
        const T4 ht = T4(float4(x4[row_base + i0]) + dv * float4(g4[i0]));
        if (emit_h) {
          h4_out[row_base + i0] = ht;
        }
        if (emit_norm) {
          v0 = float4(ht);
          sum += (v0.x + v0.y) + (v0.z + v0.w);
        }
      }
      if (e1) {
        const float4 dv = has_bias ? (float4(d4[row_base + i1]) + bf1) : float4(d4[row_base + i1]);
        const T4 ht = T4(float4(x4[row_base + i1]) + dv * float4(g4[i1]));
        if (emit_h) {
          h4_out[row_base + i1] = ht;
        }
        if (emit_norm) {
          v1 = float4(ht);
          sum += (v1.x + v1.y) + (v1.z + v1.w);
        }
      }
      if (e2) {
        const float4 dv = has_bias ? (float4(d4[row_base + i2]) + bf2) : float4(d4[row_base + i2]);
        const T4 ht = T4(float4(x4[row_base + i2]) + dv * float4(g4[i2]));
        if (emit_h) {
          h4_out[row_base + i2] = ht;
        }
        if (emit_norm) {
          v2 = float4(ht);
          sum += (v2.x + v2.y) + (v2.z + v2.w);
        }
      }
      if (e3) {
        const float4 dv = has_bias ? (float4(d4[row_base + i3]) + bf3) : float4(d4[row_base + i3]);
        const T4 ht = T4(float4(x4[row_base + i3]) + dv * float4(g4[i3]));
        if (emit_h) {
          h4_out[row_base + i3] = ht;
        }
        if (emit_norm) {
          v3 = float4(ht);
          sum += (v3.x + v3.y) + (v3.z + v3.w);
        }
      }

      if (!emit_norm) {
        continue;
      }

      sum = simd_sum(sum);
      if (lane == 0u) {
        sg_sums[sgid] = sum;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      sum = simd_sum(lane < 8u ? sg_sums[lane] : 0.0f);
      const float mean = sum * inv_c;

      float vsq = 0.0f;
      if (e0) {
        v0 = v0 - mean;
        const float4 s0 = v0 * v0;
        vsq += (s0.x + s0.y) + (s0.z + s0.w);
      }
      if (e1) {
        v1 = v1 - mean;
        const float4 s1 = v1 * v1;
        vsq += (s1.x + s1.y) + (s1.z + s1.w);
      }
      if (e2) {
        v2 = v2 - mean;
        const float4 s2 = v2 * v2;
        vsq += (s2.x + s2.y) + (s2.z + s2.w);
      }
      if (e3) {
        v3 = v3 - mean;
        const float4 s3 = v3 * v3;
        vsq += (s3.x + s3.y) + (s3.z + s3.w);
      }

      vsq = simd_sum(vsq);
      if (lane == 0u) {
        sg_vars[sgid] = vsq;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      vsq = simd_sum(lane < 8u ? sg_vars[lane] : 0.0f);
      const float inv_std = metal::precise::rsqrt(max(vsq * inv_c, 0.0f) + p.eps);

      const device T4* sc4 = use_zero ? sc_04 : sc_t4;
      const device T4* sh4 = use_zero ? sh_04 : sh_t4;

      if (e0) {
        const float4 sc = add_one ? (float4(sc4[i0]) + 1.0f) : float4(sc4[i0]);
        n4_out[row_base + i0] = T4((v0 * inv_std) * sc + float4(sh4[i0]));
      }
      if (e1) {
        const float4 sc = add_one ? (float4(sc4[i1]) + 1.0f) : float4(sc4[i1]);
        n4_out[row_base + i1] = T4((v1 * inv_std) * sc + float4(sh4[i1]));
      }
      if (e2) {
        const float4 sc = add_one ? (float4(sc4[i2]) + 1.0f) : float4(sc4[i2]);
        n4_out[row_base + i2] = T4((v2 * inv_std) * sc + float4(sh4[i2]));
      }
      if (e3) {
        const float4 sc = add_one ? (float4(sc4[i3]) + 1.0f) : float4(sc4[i3]);
        n4_out[row_base + i3] = T4((v3 * inv_std) * sc + float4(sh4[i3]));
      }

      if (s + tpg.x < p.S) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
    }
    return;
  }

  // General scalar fallback for C > 4096 or C % 4 != 0.
  const ulong b_off = ulong(b) * ulong(p.C);
  const device T* gt = gate_t + (((p.batch_flags & 1u) != 0u) ? b_off : 0ul);
  const device T* g0 = gate_0 + (((p.batch_flags & 2u) != 0u) ? b_off : 0ul);
  const device T* sc_t = scale_t + (((p.batch_flags & 4u) != 0u) ? b_off : 0ul);
  const device T* sh_t = shift_t + (((p.batch_flags & 8u) != 0u) ? b_off : 0ul);
  const device T* sc_0 = scale_0 + (((p.batch_flags & 16u) != 0u) ? b_off : 0ul);
  const device T* sh_0 = shift_0 + (((p.batch_flags & 32u) != 0u) ? b_off : 0ul);

  for (uint s = tgid.x; s < p.S; s += tpg.x) {
    const ulong row_base = (ulong(b) * ulong(p.S) + ulong(s)) * ulong(p.C);
    const bool use_zero = has_zero && (s >= p.target_len);
    const device T* g = use_zero ? g0 : gt;

    float sum = 0.0f;
    for (uint c = lid; c < p.C; c += 256u) {
      const float dv = has_bias ? (float(delta[row_base + c]) + float(bias[c]))
                                : float(delta[row_base + c]);
      const T ht = T(float(x[row_base + c]) + dv * float(g[c]));
      if (emit_h) {
        h_out[row_base + c] = ht;
      }
      if (emit_norm) {
        sum += float(ht);
      }
    }

    if (!emit_norm) {
      continue;
    }

    sum = simd_sum(sum);
    if (lane == 0u) {
      sg_sums[sgid] = sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sum = simd_sum(lane < 8u ? sg_sums[lane] : 0.0f);
    const float mean = sum * inv_c;

    float vsq = 0.0f;
    for (uint c = lid; c < p.C; c += 256u) {
      float hf;
      if (emit_h) {
        hf = float(h_out[row_base + c]);
      } else {
        const float dv = has_bias ? (float(delta[row_base + c]) + float(bias[c]))
                                  : float(delta[row_base + c]);
        hf = float(T(float(x[row_base + c]) + dv * float(g[c])));
      }
      const float d = hf - mean;
      vsq += d * d;
    }
    vsq = simd_sum(vsq);
    if (lane == 0u) {
      sg_vars[sgid] = vsq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    vsq = simd_sum(lane < 8u ? sg_vars[lane] : 0.0f);
    const float inv_std = metal::precise::rsqrt(max(vsq * inv_c, 0.0f) + p.eps);

    const device T* sc = use_zero ? sc_0 : sc_t;
    const device T* sh = use_zero ? sh_0 : sh_t;

    for (uint c = lid; c < p.C; c += 256u) {
      float hf;
      if (emit_h) {
        hf = float(h_out[row_base + c]);
      } else {
        const float dv = has_bias ? (float(delta[row_base + c]) + float(bias[c]))
                                  : float(delta[row_base + c]);
        hf = float(T(float(x[row_base + c]) + dv * float(g[c])));
      }
      const float scv = add_one ? (float(sc[c]) + 1.0f) : float(sc[c]);
      norm_out[row_base + c] = T(((hf - mean) * inv_std) * scv + float(sh[c]));
    }

    if (s + tpg.x < p.S) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
}

template [[host_name("qwen_image_gated_add_ln_mod_bf16")]]
kernel void qwen_image_gated_add_ln_mod_impl<bfloat, bfloat4>(
    const device bfloat*, const device bfloat*, const device bfloat*,
    const device bfloat*, const device bfloat*, const device bfloat*,
    const device bfloat*, const device bfloat*, const device bfloat*,
    device bfloat*, device bfloat*,
    constant QwenImageGatedAddLnModParams&, uint2, uint2, uint, uint, uint);

template [[host_name("qwen_image_gated_add_ln_mod_f16")]]
kernel void qwen_image_gated_add_ln_mod_impl<half, half4>(
    const device half*, const device half*, const device half*,
    const device half*, const device half*, const device half*,
    const device half*, const device half*, const device half*,
    device half*, device half*,
    constant QwenImageGatedAddLnModParams&, uint2, uint2, uint, uint, uint);

template [[host_name("qwen_image_gated_add_ln_mod_f32")]]
kernel void qwen_image_gated_add_ln_mod_impl<float, float4>(
    const device float*, const device float*, const device float*,
    const device float*, const device float*, const device float*,
    const device float*, const device float*, const device float*,
    device float*, device float*,
    constant QwenImageGatedAddLnModParams&, uint2, uint2, uint, uint, uint);

// ============================================================================
// 3. 0-Barrier, 0-TG-Mem Joint [txt, img] QK RMSNorm + Interleaved FP32 3D RoPE
//    Packed 4 heads per TG: Grid (ceil(H / 4), S_txt + S_img, B), TG (128, 1, 1) (4 SGs).
//    Shares cos_row/sin_row & norm weights in L1 across 4 heads and cuts TG count 4x!
// ============================================================================

template <typename T, typename T4>
[[kernel, max_total_threads_per_threadgroup(128)]] void
qwen_image_joint_qkv_norm_rope_impl(
    const device T* img_q [[buffer(0)]],
    const device T* img_k [[buffer(1)]],
    const device T* img_v [[buffer(2)]],
    const device T* txt_q [[buffer(3)]],
    const device T* txt_k [[buffer(4)]],
    const device T* txt_v [[buffer(5)]],
    const device T* norm_q_w [[buffer(6)]],
    const device T* norm_k_w [[buffer(7)]],
    const device T* norm_added_q_w [[buffer(8)]],
    const device T* norm_added_k_w [[buffer(9)]],
    const device float* img_cos [[buffer(10)]],
    const device float* img_sin [[buffer(11)]],
    const device float* txt_cos [[buffer(12)]],
    const device float* txt_sin [[buffer(13)]],
    device T* out_q [[buffer(14)]],
    device T* out_k [[buffer(15)]],
    device T* out_v [[buffer(16)]],
    constant QwenImageJointQkvNormRopeParams& p [[buffer(17)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint h = tgid.x * 4u + sgid;
  const uint s = tgid.y;
  const uint b = tgid.z;
  const uint S_total = p.S_txt + p.S_img;
  if (h >= p.H || s >= S_total || b >= p.B) {
    return;
  }

  const bool is_txt = s < p.S_txt;
  const uint s_local = is_txt ? s : (s - p.S_txt);
  const uint S_stream = is_txt ? p.S_txt : p.S_img;
  const uint D = p.D;

  const ulong in_off =
      ((ulong(b) * ulong(S_stream) + ulong(s_local)) * ulong(p.H) + ulong(h)) * ulong(D);
  const ulong out_off =
      ((ulong(b) * ulong(p.H) + ulong(h)) * ulong(S_total) + ulong(s)) * ulong(D);
  const ulong cs_off = ulong(s_local) * ulong(D >> 1u);

  const device T* q_in = (is_txt ? txt_q : img_q) + in_off;
  const device T* k_in = (is_txt ? txt_k : img_k) + in_off;
  const device T* v_in = (is_txt ? txt_v : img_v) + in_off;
  const device T* qw = is_txt ? norm_added_q_w : norm_q_w;
  const device T* kw = is_txt ? norm_added_k_w : norm_k_w;
  const device float* cos_row = (is_txt ? txt_cos : img_cos) + cs_off;
  const device float* sin_row = (is_txt ? txt_sin : img_sin) + cs_off;

  device T* q_out = out_q + out_off;
  device T* k_out = out_k + out_off;
  device T* v_out = out_v + out_off;

  // Fast coalesced path for D == 128 (4 contiguous elements = 2 interleaved RoPE pairs / lane).
  if (D == 128u) {
    const uint d0 = lane * 4u;
    const device T4* q4_in = reinterpret_cast<const device T4*>(q_in + d0);
    const device T4* k4_in = reinterpret_cast<const device T4*>(k_in + d0);
    const device T4* v4_in = reinterpret_cast<const device T4*>(v_in + d0);
    const T4 qw4 = *reinterpret_cast<const device T4*>(qw + d0);
    const T4 kw4 = *reinterpret_cast<const device T4*>(kw + d0);
    const float2 c2 = reinterpret_cast<const device float2*>(cos_row)[lane];
    const float2 s2 = reinterpret_cast<const device float2*>(sin_row)[lane];

    // Q RMSNorm + interleaved FP32 RoPE
    {
      const float4 qv = float4(*q4_in);
      const float4 qsq = qv * qv;
      const float q_sum = simd_sum((qsq.x + qsq.y) + (qsq.z + qsq.w));
      const float q_inv = metal::precise::rsqrt(q_sum * (1.0f / 128.0f) + p.eps);
      const float4 qn = float4(T4(T4(qv * q_inv) * qw4));
      float y0, y1, y2, y3;
      qwen_image_rope_pair(qn.x, qn.y, c2.x, s2.x, y0, y1);
      qwen_image_rope_pair(qn.z, qn.w, c2.y, s2.y, y2, y3);
      *reinterpret_cast<device T4*>(q_out + d0) = T4(T(y0), T(y1), T(y2), T(y3));
    }

    // K RMSNorm + interleaved FP32 RoPE
    {
      const float4 kv = float4(*k4_in);
      const float4 ksq = kv * kv;
      const float k_sum = simd_sum((ksq.x + ksq.y) + (ksq.z + ksq.w));
      const float k_inv = metal::precise::rsqrt(k_sum * (1.0f / 128.0f) + p.eps);
      const float4 kn = float4(T4(T4(kv * k_inv) * kw4));
      float y0, y1, y2, y3;
      qwen_image_rope_pair(kn.x, kn.y, c2.x, s2.x, y0, y1);
      qwen_image_rope_pair(kn.z, kn.w, c2.y, s2.y, y2, y3);
      *reinterpret_cast<device T4*>(k_out + d0) = T4(T(y0), T(y1), T(y2), T(y3));
    }

    // V direct copy
    *reinterpret_cast<device T4*>(v_out + d0) = *v4_in;
    return;
  }

  // General 0-barrier path for any even D >= 2.
  const uint half_d = D >> 1u;
  const float inv_d = 1.0f / float(D);

  // Q RMSNorm + interleaved FP32 RoPE
  {
    float q_sum = 0.0f;
    for (uint d = lane; d < D; d += 32u) {
      const float v = float(q_in[d]);
      q_sum += v * v;
    }
    q_sum = simd_sum(q_sum);
    const float q_inv = metal::precise::rsqrt(q_sum * inv_d + p.eps);
    for (uint pair = lane; pair < half_d; pair += 32u) {
      const uint d0 = pair * 2u;
      const float x0 = float(T(T(float(q_in[d0]) * q_inv) * qw[d0]));
      const float x1 = float(T(T(float(q_in[d0 + 1u]) * q_inv) * qw[d0 + 1u]));
      float y0, y1;
      qwen_image_rope_pair(x0, x1, cos_row[pair], sin_row[pair], y0, y1);
      q_out[d0] = T(y0);
      q_out[d0 + 1u] = T(y1);
    }
  }

  // K RMSNorm + interleaved FP32 RoPE
  {
    float k_sum = 0.0f;
    for (uint d = lane; d < D; d += 32u) {
      const float v = float(k_in[d]);
      k_sum += v * v;
    }
    k_sum = simd_sum(k_sum);
    const float k_inv = metal::precise::rsqrt(k_sum * inv_d + p.eps);
    for (uint pair = lane; pair < half_d; pair += 32u) {
      const uint d0 = pair * 2u;
      const float x0 = float(T(T(float(k_in[d0]) * k_inv) * kw[d0]));
      const float x1 = float(T(T(float(k_in[d0 + 1u]) * k_inv) * kw[d0 + 1u]));
      float y0, y1;
      qwen_image_rope_pair(x0, x1, cos_row[pair], sin_row[pair], y0, y1);
      k_out[d0] = T(y0);
      k_out[d0 + 1u] = T(y1);
    }
  }

  // V direct copy
  for (uint d = lane; d < D; d += 32u) {
    v_out[d] = v_in[d];
  }
}

template [[host_name("qwen_image_joint_qkv_norm_rope_bf16")]]
kernel void qwen_image_joint_qkv_norm_rope_impl<bfloat, bfloat4>(
    const device bfloat*, const device bfloat*, const device bfloat*,
    const device bfloat*, const device bfloat*, const device bfloat*,
    const device bfloat*, const device bfloat*, const device bfloat*,
    const device bfloat*,
    const device float*, const device float*, const device float*, const device float*,
    device bfloat*, device bfloat*, device bfloat*,
    constant QwenImageJointQkvNormRopeParams&, uint3, uint, uint);

template [[host_name("qwen_image_joint_qkv_norm_rope_f16")]]
kernel void qwen_image_joint_qkv_norm_rope_impl<half, half4>(
    const device half*, const device half*, const device half*,
    const device half*, const device half*, const device half*,
    const device half*, const device half*, const device half*,
    const device half*,
    const device float*, const device float*, const device float*, const device float*,
    device half*, device half*, device half*,
    constant QwenImageJointQkvNormRopeParams&, uint3, uint, uint);

template [[host_name("qwen_image_joint_qkv_norm_rope_f32")]]
kernel void qwen_image_joint_qkv_norm_rope_impl<float, float4>(
    const device float*, const device float*, const device float*,
    const device float*, const device float*, const device float*,
    const device float*, const device float*, const device float*,
    const device float*,
    const device float*, const device float*, const device float*, const device float*,
    device float*, device float*, device float*,
    constant QwenImageJointQkvNormRopeParams&, uint3, uint, uint);

// ============================================================================
// 4. Vectorized Optional Bias + Tanh GELU Approx (`qwen_image_bias_gelu_approx`)
// ============================================================================

template <typename T, typename T4>
kernel void qwen_image_bias_gelu_approx_impl(
    const device T* x [[buffer(0)]],
    const device T* bias [[buffer(1)]],
    device T* out [[buffer(2)]],
    constant QwenImageBiasGeluApproxParams& p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]],
    uint2 grid_size [[threads_per_grid]]) {
  const bool has_bias = (p.has_bias != 0u);

  if ((p.N & 3u) == 0u) {
    const uint N4 = p.N >> 2u;
    const uint c4 = gid.x;
    if (c4 >= N4) {
      return;
    }
    const device T4* in4 = reinterpret_cast<const device T4*>(x);
    const device T4* b4 = reinterpret_cast<const device T4*>(bias);
    device T4* out4 = reinterpret_cast<device T4*>(out);
    const float4 bv = has_bias ? float4(b4[c4]) : float4(0.0f);

    for (ulong r = ulong(gid.y); r < p.M; r += ulong(grid_size.y)) {
      const ulong idx = r * ulong(N4) + ulong(c4);
      const float4 v = has_bias ? (float4(in4[idx]) + bv) : float4(in4[idx]);
      out4[idx] = T4(qwen_image_gelu_approx4(v));
    }
    return;
  }

  const uint c = gid.x;
  if (c >= p.N) {
    return;
  }
  const float bv = has_bias ? float(bias[c]) : 0.0f;
  for (ulong r = ulong(gid.y); r < p.M; r += ulong(grid_size.y)) {
    const ulong idx = r * ulong(p.N) + ulong(c);
    const float v = has_bias ? (float(x[idx]) + bv) : float(x[idx]);
    out[idx] = T(qwen_image_gelu_approx(v));
  }
}

template [[host_name("qwen_image_bias_gelu_approx_bf16")]]
kernel void qwen_image_bias_gelu_approx_impl<bfloat, bfloat4>(
    const device bfloat*, const device bfloat*, device bfloat*,
    constant QwenImageBiasGeluApproxParams&, uint2, uint2);

template [[host_name("qwen_image_bias_gelu_approx_f16")]]
kernel void qwen_image_bias_gelu_approx_impl<half, half4>(
    const device half*, const device half*, device half*,
    constant QwenImageBiasGeluApproxParams&, uint2, uint2);

template [[host_name("qwen_image_bias_gelu_approx_f32")]]
kernel void qwen_image_bias_gelu_approx_impl<float, float4>(
    const device float*, const device float*, device float*,
    constant QwenImageBiasGeluApproxParams&, uint2, uint2);

// ============================================================================
// 5. Fused Qwen2.5-VL ViT 2D Vision RoPE + QKV Split + Transpose
//    Input:  qkv [S, 3*H*D], cos [S, D/2] (f32), sin [S, D/2] (f32)
//    Output: out_q, out_k, out_v: 3 x [K, H, L, D] where L = S / K
// ============================================================================

template <typename T, typename T4>
kernel void qwen_image_vision_qkv_rope_split_impl(
    const device T* qkv [[buffer(0)]],
    const device float* cos_arr [[buffer(1)]],
    const device float* sin_arr [[buffer(2)]],
    device T* out_q [[buffer(3)]],
    device T* out_k [[buffer(4)]],
    device T* out_v [[buffer(5)]],
    constant QwenImageVisionQkvRopeSplitParams& p [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tpg [[threadgroups_per_grid]],
    uint lid [[thread_position_in_threadgroup]],
    uint lsize [[threads_per_threadgroup]]) {
  const uint uH = p.num_heads;
  const uint uD = p.head_dim;
  const uint half_d = uD >> 1u;
  const uint uL = p.seg_len;
  const bool batch1 = (p.batch_segments == 1u);

  if ((half_d & 3u) == 0u) {
    const uint half4 = half_d >> 2u;
    const uint d4_stride = half4 << 1u;
    const uint total_work = uH * half4;
    const ulong hd4 = ulong(uH) * ulong(d4_stride);

    const device T4* qkv4 = reinterpret_cast<const device T4*>(qkv);
    const device float4* cos4 = reinterpret_cast<const device float4*>(cos_arr);
    const device float4* sin4 = reinterpret_cast<const device float4*>(sin_arr);
    device T4* oq4 = reinterpret_cast<device T4*>(out_q);
    device T4* ok4 = reinterpret_cast<device T4*>(out_k);
    device T4* ov4 = reinterpret_cast<device T4*>(out_v);

    for (uint s = tgid; s < p.seq_len; s += tpg) {
      const uint seg = batch1 ? 0u : (s / uL);
      const uint l = batch1 ? s : (s - seg * uL);
      const ulong qkv_s_base = ulong(s) * (3ul * hd4);
      const ulong cos_s_base = ulong(s) * ulong(half4);
      const ulong seg_h_base = batch1 ? 0ul : (ulong(seg) * ulong(uH));

      for (uint w = lid; w < total_work; w += lsize) {
        const uint h = w / half4;
        const uint d4 = w - h * half4;

        const float4 c4 = cos4[cos_s_base + ulong(d4)];
        const float4 s4 = sin4[cos_s_base + ulong(d4)];

        const ulong h_off = ulong(h) * ulong(d4_stride);
        const ulong q_in = qkv_s_base + h_off + ulong(d4);
        const ulong k_in = q_in + hd4;
        const ulong v_in = k_in + hd4;

        const ulong out_base =
            ((seg_h_base + ulong(h)) * ulong(uL) + ulong(l)) * ulong(d4_stride) + ulong(d4);

        // Q + split-half FP32 RoPE
        {
          const float4 lo = float4(qkv4[q_in]);
          const float4 hi = float4(qkv4[q_in + ulong(half4)]);
          float4 o_lo, o_hi;
          qwen_image_vision_rope_vec4(lo, hi, c4, s4, o_lo, o_hi);
          oq4[out_base] = T4(o_lo);
          oq4[out_base + ulong(half4)] = T4(o_hi);
        }

        // K + split-half FP32 RoPE
        {
          const float4 lo = float4(qkv4[k_in]);
          const float4 hi = float4(qkv4[k_in + ulong(half4)]);
          float4 o_lo, o_hi;
          qwen_image_vision_rope_vec4(lo, hi, c4, s4, o_lo, o_hi);
          ok4[out_base] = T4(o_lo);
          ok4[out_base + ulong(half4)] = T4(o_hi);
        }

        // V direct copy
        ov4[out_base] = qkv4[v_in];
        ov4[out_base + ulong(half4)] = qkv4[v_in + ulong(half4)];
      }
    }
    return;
  }

  // Scalar fallback for any even head_dim with (head_dim / 2) % 4 != 0.
  const uint total_work = uH * half_d;
  const ulong hd = ulong(uH) * ulong(uD);

  for (uint s = tgid; s < p.seq_len; s += tpg) {
    const uint seg = batch1 ? 0u : (s / uL);
    const uint l = batch1 ? s : (s - seg * uL);
    const ulong qkv_s_base = ulong(s) * (3ul * hd);
    const ulong cos_s_base = ulong(s) * ulong(half_d);
    const ulong seg_h_base = batch1 ? 0ul : (ulong(seg) * ulong(uH));

    for (uint w = lid; w < total_work; w += lsize) {
      const uint h = w / half_d;
      const uint d = w - h * half_d;

      const float c = cos_arr[cos_s_base + ulong(d)];
      const float sn = sin_arr[cos_s_base + ulong(d)];

      const ulong h_off = ulong(h) * ulong(uD);
      const ulong q_in = qkv_s_base + h_off + ulong(d);
      const ulong k_in = q_in + hd;
      const ulong v_in = k_in + hd;

      const ulong out_base =
          ((seg_h_base + ulong(h)) * ulong(uL) + ulong(l)) * ulong(uD) + ulong(d);

      // Q + split-half FP32 RoPE
      {
        float o_lo, o_hi;
        qwen_image_vision_rope_pair(
            float(qkv[q_in]), float(qkv[q_in + ulong(half_d)]), c, sn, o_lo, o_hi);
        out_q[out_base] = T(o_lo);
        out_q[out_base + ulong(half_d)] = T(o_hi);
      }

      // K + split-half FP32 RoPE
      {
        float o_lo, o_hi;
        qwen_image_vision_rope_pair(
            float(qkv[k_in]), float(qkv[k_in + ulong(half_d)]), c, sn, o_lo, o_hi);
        out_k[out_base] = T(o_lo);
        out_k[out_base + ulong(half_d)] = T(o_hi);
      }

      // V direct copy
      out_v[out_base] = qkv[v_in];
      out_v[out_base + ulong(half_d)] = qkv[v_in + ulong(half_d)];
    }
  }
}

template [[host_name("qwen_image_vision_qkv_rope_split_bf16")]]
kernel void qwen_image_vision_qkv_rope_split_impl<bfloat, bfloat4>(
    const device bfloat*, const device float*, const device float*,
    device bfloat*, device bfloat*, device bfloat*,
    constant QwenImageVisionQkvRopeSplitParams&, uint, uint, uint, uint);

template [[host_name("qwen_image_vision_qkv_rope_split_f16")]]
kernel void qwen_image_vision_qkv_rope_split_impl<half, half4>(
    const device half*, const device float*, const device float*,
    device half*, device half*, device half*,
    constant QwenImageVisionQkvRopeSplitParams&, uint, uint, uint, uint);

template [[host_name("qwen_image_vision_qkv_rope_split_f32")]]
kernel void qwen_image_vision_qkv_rope_split_impl<float, float4>(
    const device float*, const device float*, const device float*,
    device float*, device float*, device float*,
    constant QwenImageVisionQkvRopeSplitParams&, uint, uint, uint, uint);

// ============================================================================
// 6. Fused Qwen2.5-VL 28-Layer GQA LM M-RoPE + QKV Split + Transpose
//    Input:  qkv [B, L, (Hq + 2*Hkv)*D], cos/sin [B or 1, L, cos_row_stride] (f32)
//    Output: out_q [B, Hq, L, D], out_k [B, Hkv, L, D], out_v [B, Hkv, L, D]
//    Grid: (L, B, 1), TG: (256, 1, 1) (flexible lsize, 0 barriers, 0 TG mem).
// ============================================================================

template <typename T, typename T4>
kernel void qwen_image_lm_qkv_mrope_split_impl(
    const device T* qkv [[buffer(0)]],
    const device float* cos_arr [[buffer(1)]],
    const device float* sin_arr [[buffer(2)]],
    device T* out_q [[buffer(3)]],
    device T* out_k [[buffer(4)]],
    device T* out_v [[buffer(5)]],
    constant QwenImageLmQkvMropeSplitParams& p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tpg [[threadgroups_per_grid]],
    uint lid [[thread_index_in_threadgroup]],
    uint2 lsize2 [[threads_per_threadgroup]]) {
  const uint lsize = lsize2.x;
  const uint b = tgid.y;
  if (b >= p.B || tgid.x >= p.L) {
    return;
  }

  const uint uHq = p.H_q;
  const uint uHkv = p.H_kv;
  const uint uD = p.D;
  const uint half_d = uD >> 1u;
  const uint cs_stride = (p.cos_row_stride != 0u) ? p.cos_row_stride : half_d;
  const bool full_table = (cs_stride >= uD);
  const ulong cos_b = (p.cos_batched != 0u) ? ulong(b) : 0ul;

  // Vectorized path when (D / 2) % 4 == 0 and cos_row_stride % 4 == 0 (covers D = 128).
  if ((half_d & 3u) == 0u && (cs_stride & 3u) == 0u) {
    const uint half4 = half_d >> 2u;
    const uint d4_stride = half4 << 1u;
    const uint cs4_stride = cs_stride >> 2u;
    const ulong q_dim4 = ulong(uHq) * ulong(d4_stride);
    const ulong kv_dim4 = ulong(uHkv) * ulong(d4_stride);
    const ulong tot_dim4 = q_dim4 + 2ul * kv_dim4;
    const uint total_work = (uHq + uHkv) * half4;

    const device T4* qkv4 = reinterpret_cast<const device T4*>(qkv);
    const device float4* cos4 = reinterpret_cast<const device float4*>(cos_arr);
    const device float4* sin4 = reinterpret_cast<const device float4*>(sin_arr);
    device T4* oq4 = reinterpret_cast<device T4*>(out_q);
    device T4* ok4 = reinterpret_cast<device T4*>(out_k);
    device T4* ov4 = reinterpret_cast<device T4*>(out_v);

    for (uint l = tgid.x; l < p.L; l += tpg.x) {
      const ulong qkv_row = (ulong(b) * ulong(p.L) + ulong(l)) * tot_dim4;
      const ulong cos_row = (cos_b * ulong(p.L) + ulong(l)) * ulong(cs4_stride);

      for (uint w = lid; w < total_work; w += lsize) {
        const uint h_idx = w / half4;
        const uint d4 = w - h_idx * half4;
        const float4 c_lo = cos4[cos_row + ulong(d4)];
        const float4 s_lo = sin4[cos_row + ulong(d4)];
        const float4 c_hi =
            full_table ? cos4[cos_row + ulong(half4) + ulong(d4)] : c_lo;
        const float4 s_hi =
            full_table ? sin4[cos_row + ulong(half4) + ulong(d4)] : s_lo;

        if (h_idx < uHq) {
          const ulong q_in = qkv_row + ulong(h_idx) * ulong(d4_stride) + ulong(d4);
          const float4 lo = float4(qkv4[q_in]);
          const float4 hi = float4(qkv4[q_in + ulong(half4)]);
          float4 o_lo, o_hi;
          qwen_image_lm_mrope_vec4(lo, hi, c_lo, s_lo, c_hi, s_hi, o_lo, o_hi);
          const ulong q_out =
              ((ulong(b) * ulong(uHq) + ulong(h_idx)) * ulong(p.L) + ulong(l)) * ulong(d4_stride) +
              ulong(d4);
          oq4[q_out] = T4(o_lo);
          oq4[q_out + ulong(half4)] = T4(o_hi);
        } else {
          const uint hkv = h_idx - uHq;
          const ulong k_in = qkv_row + q_dim4 + ulong(hkv) * ulong(d4_stride) + ulong(d4);
          const ulong v_in = k_in + kv_dim4;
          const ulong kv_out =
              ((ulong(b) * ulong(uHkv) + ulong(hkv)) * ulong(p.L) + ulong(l)) * ulong(d4_stride) +
              ulong(d4);
          // K + split-half FP32 M-RoPE
          {
            const float4 lo = float4(qkv4[k_in]);
            const float4 hi = float4(qkv4[k_in + ulong(half4)]);
            float4 o_lo, o_hi;
            qwen_image_lm_mrope_vec4(lo, hi, c_lo, s_lo, c_hi, s_hi, o_lo, o_hi);
            ok4[kv_out] = T4(o_lo);
            ok4[kv_out + ulong(half4)] = T4(o_hi);
          }
          // V direct copy
          ov4[kv_out] = qkv4[v_in];
          ov4[kv_out + ulong(half4)] = qkv4[v_in + ulong(half4)];
        }
      }
    }
    return;
  }

  // Scalar fallback for any even D >= 2.
  const ulong q_dim = ulong(uHq) * ulong(uD);
  const ulong kv_dim = ulong(uHkv) * ulong(uD);
  const ulong tot_dim = q_dim + 2ul * kv_dim;
  const uint total_work = (uHq + uHkv) * half_d;

  for (uint l = tgid.x; l < p.L; l += tpg.x) {
    const ulong qkv_row = (ulong(b) * ulong(p.L) + ulong(l)) * tot_dim;
    const ulong cos_row = (cos_b * ulong(p.L) + ulong(l)) * ulong(cs_stride);

    for (uint w = lid; w < total_work; w += lsize) {
      const uint h_idx = w / half_d;
      const uint d = w - h_idx * half_d;
      const float c_lo = cos_arr[cos_row + ulong(d)];
      const float s_lo = sin_arr[cos_row + ulong(d)];
      const float c_hi =
          full_table ? cos_arr[cos_row + ulong(half_d) + ulong(d)] : c_lo;
      const float s_hi =
          full_table ? sin_arr[cos_row + ulong(half_d) + ulong(d)] : s_lo;

      if (h_idx < uHq) {
        const ulong q_in = qkv_row + ulong(h_idx) * ulong(uD) + ulong(d);
        float o_lo, o_hi;
        qwen_image_lm_mrope_pair(
            float(qkv[q_in]),
            float(qkv[q_in + ulong(half_d)]),
            c_lo,
            s_lo,
            c_hi,
            s_hi,
            o_lo,
            o_hi);
        const ulong q_out =
            ((ulong(b) * ulong(uHq) + ulong(h_idx)) * ulong(p.L) + ulong(l)) * ulong(uD) + ulong(d);
        out_q[q_out] = T(o_lo);
        out_q[q_out + ulong(half_d)] = T(o_hi);
      } else {
        const uint hkv = h_idx - uHq;
        const ulong k_in = qkv_row + q_dim + ulong(hkv) * ulong(uD) + ulong(d);
        const ulong v_in = k_in + kv_dim;
        const ulong kv_out =
            ((ulong(b) * ulong(uHkv) + ulong(hkv)) * ulong(p.L) + ulong(l)) * ulong(uD) + ulong(d);
        {
          float o_lo, o_hi;
          qwen_image_lm_mrope_pair(
              float(qkv[k_in]),
              float(qkv[k_in + ulong(half_d)]),
              c_lo,
              s_lo,
              c_hi,
              s_hi,
              o_lo,
              o_hi);
          out_k[kv_out] = T(o_lo);
          out_k[kv_out + ulong(half_d)] = T(o_hi);
        }
        out_v[kv_out] = qkv[v_in];
        out_v[kv_out + ulong(half_d)] = qkv[v_in + ulong(half_d)];
      }
    }
  }
}

template [[host_name("qwen_image_lm_qkv_mrope_split_bf16")]]
kernel void qwen_image_lm_qkv_mrope_split_impl<bfloat, bfloat4>(
    const device bfloat*, const device float*, const device float*,
    device bfloat*, device bfloat*, device bfloat*,
    constant QwenImageLmQkvMropeSplitParams&, uint2, uint2, uint, uint2);

template [[host_name("qwen_image_lm_qkv_mrope_split_f16")]]
kernel void qwen_image_lm_qkv_mrope_split_impl<half, half4>(
    const device half*, const device float*, const device float*,
    device half*, device half*, device half*,
    constant QwenImageLmQkvMropeSplitParams&, uint2, uint2, uint, uint2);

template [[host_name("qwen_image_lm_qkv_mrope_split_f32")]]
kernel void qwen_image_lm_qkv_mrope_split_impl<float, float4>(
    const device float*, const device float*, const device float*,
    device float*, device float*, device float*,
    constant QwenImageLmQkvMropeSplitParams&, uint2, uint2, uint, uint2);

// ============================================================================
// 7A. Dedicated BF16 Fast Path: VAE Optional Bias + Residual + RMSNorm + Optional SiLU
//     0-barrier, 0-TG-mem, 16-byte `uint4` (8 BF16s) vectorized loads/stores for C % 8 == 0:
//       - C <= 128, C % 8 == 0 (VAE Stage 3 C = 96): 16-lane half-warp, 8 pixels/TG (128t).
//       - 128 < C <= 256, C % 8 == 0 (VAE Stage 2 C = 192): 32-lane SG, 1 uint4/lane, 4 pixels/TG.
//       - 256 < C <= 512, C % 8 == 0 (VAE Stage 1/Mid C = 384): 32-lane SG, <=2 uint4/lane, 4 pixels/TG.
//       - C <= 384, C % 4 == 0 (odd multiples of 4) & general 2-pass fallback: 4 pixels/TG.
//     In-place safe for `out == x` when `emit_h_out == 0` and for `h_out == x` when `emit_h_out != 0`.
// ============================================================================

[[kernel, max_total_threads_per_threadgroup(128)]] void
qwen_image_vae_rmsnorm_silu_bf16(
    const device bfloat* x [[buffer(0)]],
    const device bfloat* gamma [[buffer(1)]],
    const device bfloat* bias [[buffer(2)]],
    const device bfloat* residual [[buffer(3)]],
    device bfloat* h_out [[buffer(4)]],
    device bfloat* out [[buffer(5)]],
    constant QwenImageVaeRmsNormSiluParams& p [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tpg [[threadgroups_per_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const bool has_bias = (p.has_bias != 0u);
  const bool has_res = (p.has_residual != 0u);
  const bool emit_h = (p.emit_h_out != 0u);
  const bool do_silu = (p.apply_silu != 0u);
  const float inv_c = 1.0f / float(p.C);

  // Fast Path 1: C <= 128 && C % 8 == 0 (covers VAE Stage 3 C = 96 -> 12 uint4s/pixel).
  // 16-lane half-warp per pixel -> 8 pixels/TG with 16-byte uint4 loads/stores!
  if (p.C <= 128u && (p.C & 7u) == 0u) {
    const uint C8 = p.C >> 3u; // <= 16
    const uint half_id = lane >> 4u;
    const uint sub_lane = lane & 15u;
    const bool e0 = sub_lane < C8;

    const device uint4* x8 = reinterpret_cast<const device uint4*>(x);
    const device uint4* g8 = reinterpret_cast<const device uint4*>(gamma);
    const device uint4* b8 = reinterpret_cast<const device uint4*>(bias);
    const device uint4* r8 = reinterpret_cast<const device uint4*>(residual);
    device uint4* h8_out = reinterpret_cast<device uint4*>(h_out);
    device uint4* out8 = reinterpret_cast<device uint4*>(out);

    float4 gf0 = float4(0.0f);
    float4 gf1 = float4(0.0f);
    float4 bf0 = float4(0.0f);
    float4 bf1 = float4(0.0f);
    if (e0) {
      const uint4 ug = g8[sub_lane];
      gf0 = float4(as_type<bfloat4>(ug.xy));
      gf1 = float4(as_type<bfloat4>(ug.zw));
      if (has_bias) {
        const uint4 ub = b8[sub_lane];
        bf0 = float4(as_type<bfloat4>(ub.xy));
        bf1 = float4(as_type<bfloat4>(ub.zw));
      }
    }

    const ulong row_start8 = ulong(tgid) * 8ul + ulong(sgid * 2u + half_id);
    const ulong row_step8 = ulong(tpg) * 8ul;

    for (ulong row = row_start8; row < p.N_pix; row += row_step8) {
      const ulong base = row * ulong(C8);
      float4 v0 = float4(0.0f);
      float4 v1 = float4(0.0f);
      float sq = 0.0f;
      if (e0) {
        const uint4 ux = x8[base + ulong(sub_lane)];
        float4 h0 = float4(as_type<bfloat4>(ux.xy));
        float4 h1 = float4(as_type<bfloat4>(ux.zw));
        if (has_bias) {
          h0 += bf0;
          h1 += bf1;
        }
        if (has_res) {
          const uint4 ur = r8[base + ulong(sub_lane)];
          h0 += float4(as_type<bfloat4>(ur.xy));
          h1 += float4(as_type<bfloat4>(ur.zw));
        }
        if (has_bias || has_res) {
          const bfloat4 ht0 = bfloat4(h0);
          const bfloat4 ht1 = bfloat4(h1);
          if (emit_h) {
            h8_out[base + ulong(sub_lane)] = uint4(as_type<uint2>(ht0), as_type<uint2>(ht1));
          }
          h0 = float4(ht0);
          h1 = float4(ht1);
        } else if (emit_h) {
          h8_out[base + ulong(sub_lane)] = ux;
        }
        v0 = h0;
        v1 = h1;
        const float4 s0 = h0 * h0;
        const float4 s1 = h1 * h1;
        sq = ((s0.x + s0.y) + (s0.z + s0.w)) + ((s1.x + s1.y) + (s1.z + s1.w));
      }
      sq += simd_shuffle_xor(sq, ushort(1));
      sq += simd_shuffle_xor(sq, ushort(2));
      sq += simd_shuffle_xor(sq, ushort(4));
      sq += simd_shuffle_xor(sq, ushort(8));
      const float inv_rms = metal::precise::rsqrt(sq * inv_c + p.eps);
      if (e0) {
        float4 y0 = (v0 * inv_rms) * gf0;
        float4 y1 = (v1 * inv_rms) * gf1;
        if (do_silu) {
          y0 = qwen_image_silu4(y0);
          y1 = qwen_image_silu4(y1);
        }
        out8[base + ulong(sub_lane)] =
            uint4(as_type<uint2>(bfloat4(y0)), as_type<uint2>(bfloat4(y1)));
      }
    }
    return;
  }

  const ulong row_start = ulong(tgid) * 4ul + ulong(sgid);
  const ulong row_step = ulong(tpg) * 4ul;

  // Fast Path 2: 128 < C <= 256 && C % 8 == 0 (covers VAE Stage 2 C = 192 -> 24 uint4s/pixel).
  if (p.C <= 256u && (p.C & 7u) == 0u) {
    const uint C8 = p.C >> 3u; // 17..32
    const bool e0 = lane < C8;

    const device uint4* x8 = reinterpret_cast<const device uint4*>(x);
    const device uint4* g8 = reinterpret_cast<const device uint4*>(gamma);
    const device uint4* b8 = reinterpret_cast<const device uint4*>(bias);
    const device uint4* r8 = reinterpret_cast<const device uint4*>(residual);
    device uint4* h8_out = reinterpret_cast<device uint4*>(h_out);
    device uint4* out8 = reinterpret_cast<device uint4*>(out);

    float4 gf0 = float4(0.0f);
    float4 gf1 = float4(0.0f);
    float4 bf0 = float4(0.0f);
    float4 bf1 = float4(0.0f);
    if (e0) {
      const uint4 ug = g8[lane];
      gf0 = float4(as_type<bfloat4>(ug.xy));
      gf1 = float4(as_type<bfloat4>(ug.zw));
      if (has_bias) {
        const uint4 ub = b8[lane];
        bf0 = float4(as_type<bfloat4>(ub.xy));
        bf1 = float4(as_type<bfloat4>(ub.zw));
      }
    }

    for (ulong row = row_start; row < p.N_pix; row += row_step) {
      const ulong base = row * ulong(C8);
      float4 v0 = float4(0.0f);
      float4 v1 = float4(0.0f);
      float sq = 0.0f;
      if (e0) {
        const uint4 ux = x8[base + ulong(lane)];
        float4 h0 = float4(as_type<bfloat4>(ux.xy));
        float4 h1 = float4(as_type<bfloat4>(ux.zw));
        if (has_bias) {
          h0 += bf0;
          h1 += bf1;
        }
        if (has_res) {
          const uint4 ur = r8[base + ulong(lane)];
          h0 += float4(as_type<bfloat4>(ur.xy));
          h1 += float4(as_type<bfloat4>(ur.zw));
        }
        if (has_bias || has_res) {
          const bfloat4 ht0 = bfloat4(h0);
          const bfloat4 ht1 = bfloat4(h1);
          if (emit_h) {
            h8_out[base + ulong(lane)] = uint4(as_type<uint2>(ht0), as_type<uint2>(ht1));
          }
          h0 = float4(ht0);
          h1 = float4(ht1);
        } else if (emit_h) {
          h8_out[base + ulong(lane)] = ux;
        }
        v0 = h0;
        v1 = h1;
        const float4 s0 = h0 * h0;
        const float4 s1 = h1 * h1;
        sq = ((s0.x + s0.y) + (s0.z + s0.w)) + ((s1.x + s1.y) + (s1.z + s1.w));
      }
      sq = simd_sum(sq);
      const float inv_rms = metal::precise::rsqrt(sq * inv_c + p.eps);
      if (e0) {
        float4 y0 = (v0 * inv_rms) * gf0;
        float4 y1 = (v1 * inv_rms) * gf1;
        if (do_silu) {
          y0 = qwen_image_silu4(y0);
          y1 = qwen_image_silu4(y1);
        }
        out8[base + ulong(lane)] =
            uint4(as_type<uint2>(bfloat4(y0)), as_type<uint2>(bfloat4(y1)));
      }
    }
    return;
  }

  // Fast Path 3: 256 < C <= 512 && C % 8 == 0 (covers VAE Stage 1 / MidBlock C = 384 -> 48 uint4s/pixel).
  if (p.C <= 512u && (p.C & 7u) == 0u) {
    const uint C8 = p.C >> 3u; // 33..64
    const uint i0 = lane;
    const uint i1 = lane + 32u;
    const bool e1 = i1 < C8;

    const device uint4* x8 = reinterpret_cast<const device uint4*>(x);
    const device uint4* g8 = reinterpret_cast<const device uint4*>(gamma);
    const device uint4* b8 = reinterpret_cast<const device uint4*>(bias);
    const device uint4* r8 = reinterpret_cast<const device uint4*>(residual);
    device uint4* h8_out = reinterpret_cast<device uint4*>(h_out);
    device uint4* out8 = reinterpret_cast<device uint4*>(out);

    const uint4 ug0 = g8[i0];
    const float4 gf0 = float4(as_type<bfloat4>(ug0.xy));
    const float4 gf1 = float4(as_type<bfloat4>(ug0.zw));
    float4 gf2 = float4(0.0f);
    float4 gf3 = float4(0.0f);
    float4 bf0 = float4(0.0f);
    float4 bf1 = float4(0.0f);
    float4 bf2 = float4(0.0f);
    float4 bf3 = float4(0.0f);
    if (has_bias) {
      const uint4 ub0 = b8[i0];
      bf0 = float4(as_type<bfloat4>(ub0.xy));
      bf1 = float4(as_type<bfloat4>(ub0.zw));
    }
    if (e1) {
      const uint4 ug1 = g8[i1];
      gf2 = float4(as_type<bfloat4>(ug1.xy));
      gf3 = float4(as_type<bfloat4>(ug1.zw));
      if (has_bias) {
        const uint4 ub1 = b8[i1];
        bf2 = float4(as_type<bfloat4>(ub1.xy));
        bf3 = float4(as_type<bfloat4>(ub1.zw));
      }
    }

    for (ulong row = row_start; row < p.N_pix; row += row_step) {
      const ulong base = row * ulong(C8);
      const uint4 ux0 = x8[base + ulong(i0)];
      float4 h0 = float4(as_type<bfloat4>(ux0.xy));
      float4 h1 = float4(as_type<bfloat4>(ux0.zw));
      if (has_bias) {
        h0 += bf0;
        h1 += bf1;
      }
      if (has_res) {
        const uint4 ur0 = r8[base + ulong(i0)];
        h0 += float4(as_type<bfloat4>(ur0.xy));
        h1 += float4(as_type<bfloat4>(ur0.zw));
      }
      if (has_bias || has_res) {
        const bfloat4 ht0 = bfloat4(h0);
        const bfloat4 ht1 = bfloat4(h1);
        if (emit_h) {
          h8_out[base + ulong(i0)] = uint4(as_type<uint2>(ht0), as_type<uint2>(ht1));
        }
        h0 = float4(ht0);
        h1 = float4(ht1);
      } else if (emit_h) {
        h8_out[base + ulong(i0)] = ux0;
      }
      const float4 s0 = h0 * h0;
      const float4 s1 = h1 * h1;
      float sq = ((s0.x + s0.y) + (s0.z + s0.w)) + ((s1.x + s1.y) + (s1.z + s1.w));

      float4 h2 = float4(0.0f);
      float4 h3 = float4(0.0f);
      if (e1) {
        const uint4 ux1 = x8[base + ulong(i1)];
        h2 = float4(as_type<bfloat4>(ux1.xy));
        h3 = float4(as_type<bfloat4>(ux1.zw));
        if (has_bias) {
          h2 += bf2;
          h3 += bf3;
        }
        if (has_res) {
          const uint4 ur1 = r8[base + ulong(i1)];
          h2 += float4(as_type<bfloat4>(ur1.xy));
          h3 += float4(as_type<bfloat4>(ur1.zw));
        }
        if (has_bias || has_res) {
          const bfloat4 ht2 = bfloat4(h2);
          const bfloat4 ht3 = bfloat4(h3);
          if (emit_h) {
            h8_out[base + ulong(i1)] = uint4(as_type<uint2>(ht2), as_type<uint2>(ht3));
          }
          h2 = float4(ht2);
          h3 = float4(ht3);
        } else if (emit_h) {
          h8_out[base + ulong(i1)] = ux1;
        }
        const float4 s2 = h2 * h2;
        const float4 s3 = h3 * h3;
        sq += ((s2.x + s2.y) + (s2.z + s2.w)) + ((s3.x + s3.y) + (s3.z + s3.w));
      }

      sq = simd_sum(sq);
      const float inv_rms = metal::precise::rsqrt(sq * inv_c + p.eps);

      float4 y0 = (h0 * inv_rms) * gf0;
      float4 y1 = (h1 * inv_rms) * gf1;
      if (do_silu) {
        y0 = qwen_image_silu4(y0);
        y1 = qwen_image_silu4(y1);
      }
      out8[base + ulong(i0)] =
          uint4(as_type<uint2>(bfloat4(y0)), as_type<uint2>(bfloat4(y1)));

      if (e1) {
        float4 y2 = (h2 * inv_rms) * gf2;
        float4 y3 = (h3 * inv_rms) * gf3;
        if (do_silu) {
          y2 = qwen_image_silu4(y2);
          y3 = qwen_image_silu4(y3);
        }
        out8[base + ulong(i1)] =
            uint4(as_type<uint2>(bfloat4(y2)), as_type<uint2>(bfloat4(y3)));
      }
    }
    return;
  }

  // Fast Path 3B: 512 < C <= 1152 && C % 8 == 0 (covers Qwen-Image 2.1 VAE C = 576, 768, 1152).
  // 1-pass uint4 register-cached path: packs rounded BF16 h into uint4[5] (20 regs/lane) and
  // streams gamma/bias from L1 cache, eliminating pass-2 DRAM re-reads completely.
  if (p.C <= 1152u && (p.C & 7u) == 0u) {
    const uint C8 = p.C >> 3u; // 65..144 -> at most 5 uint4s/lane across 32 lanes
    const device uint4* x8 = reinterpret_cast<const device uint4*>(x);
    const device uint4* g8 = reinterpret_cast<const device uint4*>(gamma);
    const device uint4* b8 = reinterpret_cast<const device uint4*>(bias);
    const device uint4* r8 = reinterpret_cast<const device uint4*>(residual);
    device uint4* h8_out = reinterpret_cast<device uint4*>(h_out);
    device uint4* out8 = reinterpret_cast<device uint4*>(out);

    for (ulong row = row_start; row < p.N_pix; row += row_step) {
      const ulong base = row * ulong(C8);
      uint4 h_pack[5];
      float sq = 0.0f;
#pragma unroll
      for (uint k = 0u; k < 5u; ++k) {
        const uint idx = lane + k * 32u;
        if (idx < C8) {
          const uint4 ux = x8[base + ulong(idx)];
          uint4 uh = ux;
          float4 h0 = float4(as_type<bfloat4>(ux.xy));
          float4 h1 = float4(as_type<bfloat4>(ux.zw));
          if (has_bias) {
            const uint4 ub = b8[idx];
            h0 += float4(as_type<bfloat4>(ub.xy));
            h1 += float4(as_type<bfloat4>(ub.zw));
          }
          if (has_res) {
            const uint4 ur = r8[base + ulong(idx)];
            h0 += float4(as_type<bfloat4>(ur.xy));
            h1 += float4(as_type<bfloat4>(ur.zw));
          }
          if (has_bias || has_res) {
            const bfloat4 ht0 = bfloat4(h0);
            const bfloat4 ht1 = bfloat4(h1);
            uh = uint4(as_type<uint2>(ht0), as_type<uint2>(ht1));
            h0 = float4(ht0);
            h1 = float4(ht1);
          }
          if (emit_h) {
            h8_out[base + ulong(idx)] = uh;
          }
          h_pack[k] = uh;
          const float4 s0 = h0 * h0;
          const float4 s1 = h1 * h1;
          sq += ((s0.x + s0.y) + (s0.z + s0.w)) + ((s1.x + s1.y) + (s1.z + s1.w));
        }
      }
      sq = simd_sum(sq);
      const float inv_rms = metal::precise::rsqrt(sq * inv_c + p.eps);

#pragma unroll
      for (uint k = 0u; k < 5u; ++k) {
        const uint idx = lane + k * 32u;
        if (idx < C8) {
          const uint4 uh = h_pack[k];
          const uint4 ug = g8[idx];
          float4 y0 = (float4(as_type<bfloat4>(uh.xy)) * inv_rms) * float4(as_type<bfloat4>(ug.xy));
          float4 y1 = (float4(as_type<bfloat4>(uh.zw)) * inv_rms) * float4(as_type<bfloat4>(ug.zw));
          if (do_silu) {
            y0 = qwen_image_silu4(y0);
            y1 = qwen_image_silu4(y1);
          }
          out8[base + ulong(idx)] =
              uint4(as_type<uint2>(bfloat4(y0)), as_type<uint2>(bfloat4(y1)));
        }
      }
    }
    return;
  }

  // Fallback 4: odd multiples of 4 (C <= 384, C % 4 == 0) register-cached vec4 path.
  if (p.C <= 384u && (p.C & 3u) == 0u) {
    const uint C4 = p.C >> 2u;
    const uint i0 = lane;
    const uint i1 = lane + 32u;
    const uint i2 = lane + 64u;
    const bool e0 = i0 < C4;
    const bool e1 = i1 < C4;
    const bool e2 = i2 < C4;

    const device bfloat4* x4 = reinterpret_cast<const device bfloat4*>(x);
    const device bfloat4* g4 = reinterpret_cast<const device bfloat4*>(gamma);
    const device bfloat4* b4 = reinterpret_cast<const device bfloat4*>(bias);
    const device bfloat4* r4 = reinterpret_cast<const device bfloat4*>(residual);
    device bfloat4* h4_out = reinterpret_cast<device bfloat4*>(h_out);
    device bfloat4* out4 = reinterpret_cast<device bfloat4*>(out);

    const float4 gf0 = e0 ? float4(g4[i0]) : float4(0.0f);
    const float4 gf1 = e1 ? float4(g4[i1]) : float4(0.0f);
    const float4 gf2 = e2 ? float4(g4[i2]) : float4(0.0f);
    const float4 bf0 = (has_bias && e0) ? float4(b4[i0]) : float4(0.0f);
    const float4 bf1 = (has_bias && e1) ? float4(b4[i1]) : float4(0.0f);
    const float4 bf2 = (has_bias && e2) ? float4(b4[i2]) : float4(0.0f);

    for (ulong row = row_start; row < p.N_pix; row += row_step) {
      const ulong base = row * ulong(C4);
      float4 v0 = float4(0.0f);
      float4 v1 = float4(0.0f);
      float4 v2 = float4(0.0f);
      float sq = 0.0f;

      if (e0) {
        float4 h = float4(x4[base + i0]);
        if (has_bias) h += bf0;
        if (has_res) h += float4(r4[base + i0]);
        if (has_bias || has_res) {
          const bfloat4 ht = bfloat4(h);
          if (emit_h) h4_out[base + i0] = ht;
          h = float4(ht);
        } else if (emit_h) {
          h4_out[base + i0] = bfloat4(h);
        }
        v0 = h;
        const float4 s0 = h * h;
        sq += (s0.x + s0.y) + (s0.z + s0.w);
      }
      if (e1) {
        float4 h = float4(x4[base + i1]);
        if (has_bias) h += bf1;
        if (has_res) h += float4(r4[base + i1]);
        if (has_bias || has_res) {
          const bfloat4 ht = bfloat4(h);
          if (emit_h) h4_out[base + i1] = ht;
          h = float4(ht);
        } else if (emit_h) {
          h4_out[base + i1] = bfloat4(h);
        }
        v1 = h;
        const float4 s1 = h * h;
        sq += (s1.x + s1.y) + (s1.z + s1.w);
      }
      if (e2) {
        float4 h = float4(x4[base + i2]);
        if (has_bias) h += bf2;
        if (has_res) h += float4(r4[base + i2]);
        if (has_bias || has_res) {
          const bfloat4 ht = bfloat4(h);
          if (emit_h) h4_out[base + i2] = ht;
          h = float4(ht);
        } else if (emit_h) {
          h4_out[base + i2] = bfloat4(h);
        }
        v2 = h;
        const float4 s2 = h * h;
        sq += (s2.x + s2.y) + (s2.z + s2.w);
      }

      sq = simd_sum(sq);
      const float inv_rms = metal::precise::rsqrt(sq * inv_c + p.eps);

      if (e0) {
        float4 y = (v0 * inv_rms) * gf0;
        if (do_silu) y = qwen_image_silu4(y);
        out4[base + i0] = bfloat4(y);
      }
      if (e1) {
        float4 y = (v1 * inv_rms) * gf1;
        if (do_silu) y = qwen_image_silu4(y);
        out4[base + i1] = bfloat4(y);
      }
      if (e2) {
        float4 y = (v2 * inv_rms) * gf2;
        if (do_silu) y = qwen_image_silu4(y);
        out4[base + i2] = bfloat4(y);
      }
    }
    return;
  }

  // Fallback 5: general 2-pass scalar path for arbitrary C > 512 or C % 4 != 0.
  for (ulong row = row_start; row < p.N_pix; row += row_step) {
    const ulong base = row * ulong(p.C);
    float sq = 0.0f;
    for (uint c = lane; c < p.C; c += 32u) {
      float h = float(x[base + c]);
      if (has_bias) h += float(bias[c]);
      if (has_res) h += float(residual[base + c]);
      if (has_bias || has_res) {
        const bfloat ht = bfloat(h);
        if (emit_h) h_out[base + c] = ht;
        h = float(ht);
      } else if (emit_h) {
        h_out[base + c] = bfloat(h);
      }
      sq += h * h;
    }
    sq = simd_sum(sq);
    const float inv_rms = metal::precise::rsqrt(sq * inv_c + p.eps);

    for (uint c = lane; c < p.C; c += 32u) {
      float h;
      if (emit_h) {
        h = float(h_out[base + c]);
      } else {
        h = float(x[base + c]);
        if (has_bias) h += float(bias[c]);
        if (has_res) h += float(residual[base + c]);
        if (has_bias || has_res) h = float(bfloat(h));
      }
      float y = (h * inv_rms) * float(gamma[c]);
      if (do_silu) y = qwen_image_silu(y);
      out[base + c] = bfloat(y);
    }
  }
}

// ============================================================================
// 7B. General F16/F32 VAE Optional Bias + Optional Residual + RMSNorm + Optional SiLU
//     0-barrier, 0-TG-mem: 1 SIMDgroup (32 lanes) per pixel, 4 pixels per TG (128t).
//     Grid: (min(ceil(N_pix / 4), 1048576), 1, 1), TG: (128, 1, 1).
//     Matches `QwenVaeRmsNorm`: y = (h * rsqrt(mean(h^2) + eps)) * gamma; out = silu(y).
// ============================================================================

template <typename T, typename T4>
[[kernel, max_total_threads_per_threadgroup(128)]] void
qwen_image_vae_rmsnorm_silu_impl(
    const device T* x [[buffer(0)]],
    const device T* gamma [[buffer(1)]],
    const device T* bias [[buffer(2)]],
    const device T* residual [[buffer(3)]],
    device T* h_out [[buffer(4)]],
    device T* out [[buffer(5)]],
    constant QwenImageVaeRmsNormSiluParams& p [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tpg [[threadgroups_per_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const bool has_bias = (p.has_bias != 0u);
  const bool has_res = (p.has_residual != 0u);
  const bool emit_h = (p.emit_h_out != 0u);
  const bool do_silu = (p.apply_silu != 0u);
  const float inv_c = 1.0f / float(p.C);
  const ulong row_start = ulong(tgid) * 4ul + ulong(sgid);
  const ulong row_step = ulong(tpg) * 4ul;

  // Fast 1-vec4/lane register-cached path for C <= 128 and C % 4 == 0 (covers VAE Stage 3 C = 96!).
  if (p.C <= 128u && (p.C & 3u) == 0u) {
    const uint C4 = p.C >> 2u; // <= 32
    const bool e0 = lane < C4;
    const device T4* x4 = reinterpret_cast<const device T4*>(x);
    const device T4* g4 = reinterpret_cast<const device T4*>(gamma);
    const device T4* b4 = reinterpret_cast<const device T4*>(bias);
    const device T4* r4 = reinterpret_cast<const device T4*>(residual);
    device T4* h4_out = reinterpret_cast<device T4*>(h_out);
    device T4* out4 = reinterpret_cast<device T4*>(out);

    const float4 gf0 = e0 ? float4(g4[lane]) : float4(0.0f);
    const float4 bf0 = (has_bias && e0) ? float4(b4[lane]) : float4(0.0f);

    for (ulong row = row_start; row < p.N_pix; row += row_step) {
      const ulong base = row * ulong(C4);
      float4 v0 = float4(0.0f);
      float sq = 0.0f;
      if (e0) {
        float4 h = float4(x4[base + lane]);
        if (has_bias) h += bf0;
        if (has_res) h += float4(r4[base + lane]);
        if (has_bias || has_res) {
          const T4 ht = T4(h);
          if (emit_h) h4_out[base + lane] = ht;
          h = float4(ht);
        } else if (emit_h) {
          h4_out[base + lane] = T4(h);
        }
        v0 = h;
        const float4 s0 = h * h;
        sq = (s0.x + s0.y) + (s0.z + s0.w);
      }
      sq = simd_sum(sq);
      const float inv_rms = metal::precise::rsqrt(sq * inv_c + p.eps);
      if (e0) {
        float4 y = (v0 * inv_rms) * gf0;
        if (do_silu) y = qwen_image_silu4(y);
        out4[base + lane] = T4(y);
      }
    }
    return;
  }

  // Register-cached 1-pass vec4 fast path for 128 < C <= 384 and C % 4 == 0 (covers C = 192, 384!).
  if (p.C <= 384u && (p.C & 3u) == 0u) {
    const uint C4 = p.C >> 2u; // <= 96 (at most 3 vec4s per lane across 32 lanes!)
    const uint i0 = lane;
    const uint i1 = lane + 32u;
    const uint i2 = lane + 64u;
    const bool e0 = i0 < C4;
    const bool e1 = i1 < C4;
    const bool e2 = i2 < C4;

    const device T4* x4 = reinterpret_cast<const device T4*>(x);
    const device T4* g4 = reinterpret_cast<const device T4*>(gamma);
    const device T4* b4 = reinterpret_cast<const device T4*>(bias);
    const device T4* r4 = reinterpret_cast<const device T4*>(residual);
    device T4* h4_out = reinterpret_cast<device T4*>(h_out);
    device T4* out4 = reinterpret_cast<device T4*>(out);

    const float4 gf0 = e0 ? float4(g4[i0]) : float4(0.0f);
    const float4 gf1 = e1 ? float4(g4[i1]) : float4(0.0f);
    const float4 gf2 = e2 ? float4(g4[i2]) : float4(0.0f);
    const float4 bf0 = (has_bias && e0) ? float4(b4[i0]) : float4(0.0f);
    const float4 bf1 = (has_bias && e1) ? float4(b4[i1]) : float4(0.0f);
    const float4 bf2 = (has_bias && e2) ? float4(b4[i2]) : float4(0.0f);

    for (ulong row = row_start; row < p.N_pix; row += row_step) {
      const ulong base = row * ulong(C4);
      float4 v0 = float4(0.0f);
      float4 v1 = float4(0.0f);
      float4 v2 = float4(0.0f);
      float sq = 0.0f;

      if (e0) {
        float4 h = float4(x4[base + i0]);
        if (has_bias) h += bf0;
        if (has_res) h += float4(r4[base + i0]);
        if (has_bias || has_res) {
          const T4 ht = T4(h);
          if (emit_h) h4_out[base + i0] = ht;
          h = float4(ht);
        } else if (emit_h) {
          h4_out[base + i0] = T4(h);
        }
        v0 = h;
        const float4 s0 = h * h;
        sq += (s0.x + s0.y) + (s0.z + s0.w);
      }
      if (e1) {
        float4 h = float4(x4[base + i1]);
        if (has_bias) h += bf1;
        if (has_res) h += float4(r4[base + i1]);
        if (has_bias || has_res) {
          const T4 ht = T4(h);
          if (emit_h) h4_out[base + i1] = ht;
          h = float4(ht);
        } else if (emit_h) {
          h4_out[base + i1] = T4(h);
        }
        v1 = h;
        const float4 s1 = h * h;
        sq += (s1.x + s1.y) + (s1.z + s1.w);
      }
      if (e2) {
        float4 h = float4(x4[base + i2]);
        if (has_bias) h += bf2;
        if (has_res) h += float4(r4[base + i2]);
        if (has_bias || has_res) {
          const T4 ht = T4(h);
          if (emit_h) h4_out[base + i2] = ht;
          h = float4(ht);
        } else if (emit_h) {
          h4_out[base + i2] = T4(h);
        }
        v2 = h;
        const float4 s2 = h * h;
        sq += (s2.x + s2.y) + (s2.z + s2.w);
      }

      sq = simd_sum(sq);
      const float inv_rms = metal::precise::rsqrt(sq * inv_c + p.eps);

      if (e0) {
        float4 y = (v0 * inv_rms) * gf0;
        if (do_silu) y = qwen_image_silu4(y);
        out4[base + i0] = T4(y);
      }
      if (e1) {
        float4 y = (v1 * inv_rms) * gf1;
        if (do_silu) y = qwen_image_silu4(y);
        out4[base + i1] = T4(y);
      }
      if (e2) {
        float4 y = (v2 * inv_rms) * gf2;
        if (do_silu) y = qwen_image_silu4(y);
        out4[base + i2] = T4(y);
      }
    }
    return;
  }

  // Register-cached 1-pass vec4 fast path for 384 < C <= 1152 and C % 4 == 0
  // (covers Qwen-Image 2.1 VAE decoder C = 576, 768, 1152 with 1-pass DRAM reads and <= 36 regs).
  if (p.C <= 1152u && (p.C & 3u) == 0u) {
    const uint C4 = p.C >> 2u; // 97..288 -> at most 9 vec4s/lane across 32 lanes
    const device T4* x4 = reinterpret_cast<const device T4*>(x);
    const device T4* g4 = reinterpret_cast<const device T4*>(gamma);
    const device T4* b4 = reinterpret_cast<const device T4*>(bias);
    const device T4* r4 = reinterpret_cast<const device T4*>(residual);
    device T4* h4_out = reinterpret_cast<device T4*>(h_out);
    device T4* out4 = reinterpret_cast<device T4*>(out);

    for (ulong row = row_start; row < p.N_pix; row += row_step) {
      const ulong base = row * ulong(C4);
      T4 v_buf[9];
      float sq = 0.0f;

#pragma unroll
      for (uint k = 0u; k < 9u; ++k) {
        const uint idx = lane + k * 32u;
        if (idx < C4) {
          const T4 ux = x4[base + idx];
          float4 h = float4(ux);
          if (has_bias) h += float4(b4[idx]);
          if (has_res) h += float4(r4[base + idx]);
          T4 ht = ux;
          if (has_bias || has_res) {
            ht = T4(h);
            h = float4(ht);
          }
          if (emit_h) {
            h4_out[base + idx] = ht;
          }
          v_buf[k] = ht;
          const float4 s = h * h;
          sq += (s.x + s.y) + (s.z + s.w);
        }
      }

      sq = simd_sum(sq);
      const float inv_rms = metal::precise::rsqrt(sq * inv_c + p.eps);

#pragma unroll
      for (uint k = 0u; k < 9u; ++k) {
        const uint idx = lane + k * 32u;
        if (idx < C4) {
          float4 y = (float4(v_buf[k]) * inv_rms) * float4(g4[idx]);
          if (do_silu) y = qwen_image_silu4(y);
          out4[base + idx] = T4(y);
        }
      }
    }
    return;
  }

  // General 2-pass scalar fallback for C > 1152 or C % 4 != 0.
  for (ulong row = row_start; row < p.N_pix; row += row_step) {
    const ulong base = row * ulong(p.C);
    float sq = 0.0f;
    for (uint c = lane; c < p.C; c += 32u) {
      float h = float(x[base + c]);
      if (has_bias) h += float(bias[c]);
      if (has_res) h += float(residual[base + c]);
      if (has_bias || has_res) {
        const T ht = T(h);
        if (emit_h) h_out[base + c] = ht;
        h = float(ht);
      } else if (emit_h) {
        h_out[base + c] = T(h);
      }
      sq += h * h;
    }
    sq = simd_sum(sq);
    const float inv_rms = metal::precise::rsqrt(sq * inv_c + p.eps);

    for (uint c = lane; c < p.C; c += 32u) {
      float h;
      if (emit_h) {
        h = float(h_out[base + c]);
      } else {
        h = float(x[base + c]);
        if (has_bias) h += float(bias[c]);
        if (has_res) h += float(residual[base + c]);
        if (has_bias || has_res) h = float(T(h));
      }
      float y = (h * inv_rms) * float(gamma[c]);
      if (do_silu) y = qwen_image_silu(y);
      out[base + c] = T(y);
    }
  }
}

template [[host_name("qwen_image_vae_rmsnorm_silu_f16")]]
kernel void qwen_image_vae_rmsnorm_silu_impl<half, half4>(
    const device half*, const device half*, const device half*,
    const device half*, device half*, device half*,
    constant QwenImageVaeRmsNormSiluParams&, uint, uint, uint, uint);

template [[host_name("qwen_image_vae_rmsnorm_silu_f32")]]
kernel void qwen_image_vae_rmsnorm_silu_impl<float, float4>(
    const device float*, const device float*, const device float*,
    const device float*, device float*, device float*,
    constant QwenImageVaeRmsNormSiluParams&, uint, uint, uint, uint);

// ============================================================================
// 8. Fused VAE [-1, 1] -> [0, 255] uint8 RGB Conversion (`vae_nhwc_to_png`)
//    Replaces 6 GPU dispatches (astype + isfinite + where + clip + add + mul + round + u8).
//    Grid: (min(ceil(ceil(count / 4) / 256), 65536), 1, 1), TG: (256, 1, 1).
// ============================================================================

template <typename T, typename T4>
kernel void qwen_image_to_rgb_u8_impl(
    const device T* x [[buffer(0)]],
    device uchar* out [[buffer(1)]],
    constant QwenImageToRgbU8Params& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]],
    uint grid_size [[threads_per_grid]]) {
  const ulong n4 = p.count >> 2ul;
  const device T4* in4 = reinterpret_cast<const device T4*>(x);
  device uchar4* out4 = reinterpret_cast<device uchar4*>(out);

  for (ulong idx = ulong(gid); idx < n4; idx += ulong(grid_size)) {
    const float4 v = float4(in4[idx]);
    out4[idx] = uchar4(
        qwen_image_float_to_rgb_u8(v.x),
        qwen_image_float_to_rgb_u8(v.y),
        qwen_image_float_to_rgb_u8(v.z),
        qwen_image_float_to_rgb_u8(v.w));
  }

  // Handle up to 3 trailing elements cleanly when count % 4 != 0.
  const ulong tail_base = n4 << 2ul;
  const ulong tail_idx = tail_base + ulong(gid);
  if (tail_idx < p.count) {
    out[tail_idx] = qwen_image_float_to_rgb_u8(float(x[tail_idx]));
  }
}

template [[host_name("qwen_image_bf16_to_rgb_u8")]]
kernel void qwen_image_to_rgb_u8_impl<bfloat, bfloat4>(
    const device bfloat*, device uchar*,
    constant QwenImageToRgbU8Params&, uint, uint);

template [[host_name("qwen_image_f16_to_rgb_u8")]]
kernel void qwen_image_to_rgb_u8_impl<half, half4>(
    const device half*, device uchar*,
    constant QwenImageToRgbU8Params&, uint, uint);

template [[host_name("qwen_image_f32_to_rgb_u8")]]
kernel void qwen_image_to_rgb_u8_impl<float, float4>(
    const device float*, device uchar*,
    constant QwenImageToRgbU8Params&, uint, uint);

// ============================================================================
// 9A. Qwen-Image-2.1 Fast Path: Scale-Only AdaLN + LayerNorm (C == 4096, BF16)
//     Computes `LayerNorm(x, eps) * (1 + scale)` (NO shift).
//     Prefix semantics: when `has_prefix != 0`, tokens `s < prefix_len` use `scale_0`.
//     Grid: (min(S, 1048576), B, 1), TG: (256, 1, 1) (8 SGs x 16 contiguous elems/thread).
// ============================================================================

[[kernel, max_total_threads_per_threadgroup(256)]] void
qwen_image_21_ln_mod_4096_bf16(
    const device bfloat* x [[buffer(0)]],
    const device bfloat* scale_t [[buffer(1)]],
    const device bfloat* scale_0 [[buffer(2)]],
    device bfloat* out [[buffer(3)]],
    constant QwenImage21LnModParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tpg [[threadgroups_per_grid]],
    uint lid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]]) {
  constexpr uint kVec8PerRow = 512u; // 4096 / 8
  constexpr float kInvC = 1.0f / 4096.0f;

  const uint b = tgid.y;
  if (b >= p.B || tgid.x >= p.S) {
    return;
  }

  threadgroup float sg_sums[8];
  threadgroup float sg_vars[8];

  const bool has_prefix = (p.has_prefix != 0u);
  const bool precomputed = (p.precomputed != 0u);
  const ulong b_off = ulong(b) * ulong(kVec8PerRow);
  const ulong fb_off = ulong(b) * 1024ul;

  const device uint4* x8 = reinterpret_cast<const device uint4*>(x);
  const device uint4* sc_t8 =
      reinterpret_cast<const device uint4*>(scale_t) + (((p.batch_flags & 1u) != 0u) ? b_off : 0ul);
  const device uint4* sc_08 =
      reinterpret_cast<const device uint4*>(scale_0) + (((p.batch_flags & 2u) != 0u) ? b_off : 0ul);
  const device float4* sc_tf4 =
      reinterpret_cast<const device float4*>(scale_t) + (((p.batch_flags & 1u) != 0u) ? fb_off : 0ul);
  const device float4* sc_0f4 =
      reinterpret_cast<const device float4*>(scale_0) + (((p.batch_flags & 2u) != 0u) ? fb_off : 0ul);
  device uint4* out8 = reinterpret_cast<device uint4*>(out);

  const uint i0 = lid * 2u;
  const uint i1 = i0 + 1u;
  const uint f0 = lid * 4u;

  for (uint s = tgid.x; s < p.S; s += tpg.x) {
    const ulong row_base = (ulong(b) * ulong(p.S) + ulong(s)) * ulong(kVec8PerRow);
    const uint4 ux0 = x8[row_base + ulong(i0)];
    const uint4 ux1 = x8[row_base + ulong(i1)];

    float4 v0 = float4(as_type<bfloat4>(ux0.xy));
    float4 v1 = float4(as_type<bfloat4>(ux0.zw));
    float4 v2 = float4(as_type<bfloat4>(ux1.xy));
    float4 v3 = float4(as_type<bfloat4>(ux1.zw));

    float sum = ((v0.x + v0.y) + (v0.z + v0.w)) + ((v1.x + v1.y) + (v1.z + v1.w)) +
        ((v2.x + v2.y) + (v2.z + v2.w)) + ((v3.x + v3.y) + (v3.z + v3.w));
    sum = simd_sum(sum);
    if (lane == 0u) {
      sg_sums[sgid] = sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sum = simd_sum(lane < 8u ? sg_sums[lane] : 0.0f);
    const float mean = sum * kInvC;

    v0 -= mean;
    v1 -= mean;
    v2 -= mean;
    v3 -= mean;
    const float4 s0 = v0 * v0;
    const float4 s1 = v1 * v1;
    const float4 s2 = v2 * v2;
    const float4 s3 = v3 * v3;
    float vsq = ((s0.x + s0.y) + (s0.z + s0.w)) + ((s1.x + s1.y) + (s1.z + s1.w)) +
        ((s2.x + s2.y) + (s2.z + s2.w)) + ((s3.x + s3.y) + (s3.z + s3.w));
    vsq = simd_sum(vsq);
    if (lane == 0u) {
      sg_vars[sgid] = vsq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    vsq = simd_sum(lane < 8u ? sg_vars[lane] : 0.0f);
    const float inv_std = metal::precise::rsqrt(max(vsq * kInvC, 0.0f) + p.eps);

    const bool use_prefix = has_prefix && (s < p.prefix_len);
    float4 sc0, sc1, sc2, sc3;
    if (precomputed) {
      const device float4* scf = use_prefix ? sc_0f4 : sc_tf4;
      sc0 = scf[f0 + 0u];
      sc1 = scf[f0 + 1u];
      sc2 = scf[f0 + 2u];
      sc3 = scf[f0 + 3u];
    } else {
      const device uint4* sc8 = use_prefix ? sc_08 : sc_t8;
      const uint4 usc0 = sc8[i0];
      const uint4 usc1 = sc8[i1];
      sc0 = float4(as_type<bfloat4>(usc0.xy)) + 1.0f;
      sc1 = float4(as_type<bfloat4>(usc0.zw)) + 1.0f;
      sc2 = float4(as_type<bfloat4>(usc1.xy)) + 1.0f;
      sc3 = float4(as_type<bfloat4>(usc1.zw)) + 1.0f;
    }

    const bfloat4 o0 = bfloat4((v0 * inv_std) * sc0);
    const bfloat4 o1 = bfloat4((v1 * inv_std) * sc1);
    const bfloat4 o2 = bfloat4((v2 * inv_std) * sc2);
    const bfloat4 o3 = bfloat4((v3 * inv_std) * sc3);

    out8[row_base + ulong(i0)] = uint4(as_type<uint2>(o0), as_type<uint2>(o1));
    out8[row_base + ulong(i1)] = uint4(as_type<uint2>(o2), as_type<uint2>(o3));

    if (s + tpg.x < p.S) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
}

// ============================================================================
// 9A-i8. Qwen-Image-2.1 Fast Path: Scale-Only AdaLN + LN + Per-64 INT8 Quantize
//        (B >= 1, C == 4096, BF16)
//        Grid: (min(M_pad, 1048576), 1, 1), TG: (256, 1, 1) (8 SGs x 16 contiguous elems).
//        4 consecutive lanes = 64 contiguous elems = 1 exact g64 group (64 groups total).
// ============================================================================

[[kernel, max_total_threads_per_threadgroup(256)]] void
qwen_image_21_ln_mod_4096_i8_bf16(
    const device bfloat* x [[buffer(0)]],
    const device bfloat* scale_t [[buffer(1)]],
    const device bfloat* scale_0 [[buffer(2)]],
    device bfloat* out_m [[buffer(3)]],
    device int8_t* out_xq [[buffer(4)]],
    device float* out_x_sa [[buffer(5)]],
    constant QwenImage21LnMod4096I8Params& p [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tpg [[threadgroups_per_grid]],
    uint lid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]]) {
  constexpr uint kVec8PerRow = 512u;  // 4096 / 8
  constexpr uint kVec16PerRow = 256u; // 4096 / 16
  constexpr float kInvC = 1.0f / 4096.0f;

  if (tgid >= p.M_pad) {
    return;
  }

  threadgroup float sg_sums[8];
  threadgroup float sg_vars[8];

  const uint M = p.B * p.S;
  const bool has_prefix = (p.flags & 1u) != 0u;
  const bool emit_m = (p.flags & 2u) != 0u;
  const bool precomputed = (p.flags & 4u) != 0u;
  const uint batch_flags = (p.flags >> 8u);

  const device uint4* x8 = reinterpret_cast<const device uint4*>(x);
  const device uint4* sc_t8_base = reinterpret_cast<const device uint4*>(scale_t);
  const device uint4* sc_08_base = reinterpret_cast<const device uint4*>(scale_0);
  const device float4* sc_tf4_base = reinterpret_cast<const device float4*>(scale_t);
  const device float4* sc_0f4_base = reinterpret_cast<const device float4*>(scale_0);
  device uint4* out_m8 = reinterpret_cast<device uint4*>(out_m);
  device uint4* xq16 = reinterpret_cast<device uint4*>(out_xq);
  device uint* sa_out = reinterpret_cast<device uint*>(out_x_sa);

  const uint i0 = lid * 2u;
  const uint i1 = i0 + 1u;
  const uint f0 = lid * 4u;
  const uint g64 = lid >> 2u; // 0..63
  const bool is_leader = ((lane & 3u) == 0u);
  const ulong sa_off = ulong(g64) * ulong(p.M_pad);

  for (uint m = tgid; m < p.M_pad; m += tpg) {
    if (m >= M) {
      xq16[ulong(m) * ulong(kVec16PerRow) + ulong(lid)] = uint4(0u);
      if (is_leader) {
        sa_out[sa_off + ulong(m)] = 0u;
      }
      continue;
    }

    const uint b = (p.B == 1u) ? 0u : (m / p.S);
    const uint s = (p.B == 1u) ? m : (m - b * p.S);
    const ulong row_base8 = ulong(m) * ulong(kVec8PerRow);
    const uint4 ux0 = x8[row_base8 + ulong(i0)];
    const uint4 ux1 = x8[row_base8 + ulong(i1)];

    float4 v0 = float4(as_type<bfloat4>(ux0.xy));
    float4 v1 = float4(as_type<bfloat4>(ux0.zw));
    float4 v2 = float4(as_type<bfloat4>(ux1.xy));
    float4 v3 = float4(as_type<bfloat4>(ux1.zw));

    float sum = ((v0.x + v0.y) + (v0.z + v0.w)) + ((v1.x + v1.y) + (v1.z + v1.w)) +
        ((v2.x + v2.y) + (v2.z + v2.w)) + ((v3.x + v3.y) + (v3.z + v3.w));
    sum = simd_sum(sum);
    if (lane == 0u) {
      sg_sums[sgid] = sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sum = simd_sum(lane < 8u ? sg_sums[lane] : 0.0f);
    const float mean = sum * kInvC;

    v0 -= mean;
    v1 -= mean;
    v2 -= mean;
    v3 -= mean;
    const float4 s0 = v0 * v0;
    const float4 s1 = v1 * v1;
    const float4 s2 = v2 * v2;
    const float4 s3 = v3 * v3;
    float vsq = ((s0.x + s0.y) + (s0.z + s0.w)) + ((s1.x + s1.y) + (s1.z + s1.w)) +
        ((s2.x + s2.y) + (s2.z + s2.w)) + ((s3.x + s3.y) + (s3.z + s3.w));
    vsq = simd_sum(vsq);
    if (lane == 0u) {
      sg_vars[sgid] = vsq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    vsq = simd_sum(lane < 8u ? sg_vars[lane] : 0.0f);
    const float inv_std = metal::precise::rsqrt(max(vsq * kInvC, 0.0f) + p.eps);

    const bool use_prefix = has_prefix && (s < p.prefix_len);
    float4 sc0, sc1, sc2, sc3;
    if (precomputed) {
      const ulong fb_off = ulong(b) * 1024ul;
      const device float4* scf = use_prefix
          ? (sc_0f4_base + (((batch_flags & 2u) != 0u) ? fb_off : 0ul))
          : (sc_tf4_base + (((batch_flags & 1u) != 0u) ? fb_off : 0ul));
      sc0 = scf[f0 + 0u];
      sc1 = scf[f0 + 1u];
      sc2 = scf[f0 + 2u];
      sc3 = scf[f0 + 3u];
    } else {
      const ulong b_off = ulong(b) * ulong(kVec8PerRow);
      const device uint4* sc8 = use_prefix
          ? (sc_08_base + (((batch_flags & 2u) != 0u) ? b_off : 0ul))
          : (sc_t8_base + (((batch_flags & 1u) != 0u) ? b_off : 0ul));
      const uint4 usc0 = sc8[i0];
      const uint4 usc1 = sc8[i1];
      sc0 = float4(as_type<bfloat4>(usc0.xy)) + 1.0f;
      sc1 = float4(as_type<bfloat4>(usc0.zw)) + 1.0f;
      sc2 = float4(as_type<bfloat4>(usc1.xy)) + 1.0f;
      sc3 = float4(as_type<bfloat4>(usc1.zw)) + 1.0f;
    }

    const bfloat4 o0 = bfloat4((v0 * inv_std) * sc0);
    const bfloat4 o1 = bfloat4((v1 * inv_std) * sc1);
    const bfloat4 o2 = bfloat4((v2 * inv_std) * sc2);
    const bfloat4 o3 = bfloat4((v3 * inv_std) * sc3);

    if (emit_m) {
      out_m8[row_base8 + ulong(i0)] = uint4(as_type<uint2>(o0), as_type<uint2>(o1));
      out_m8[row_base8 + ulong(i1)] = uint4(as_type<uint2>(o2), as_type<uint2>(o3));
    }

    uint4 xq_val;
    uint sa_bits = 0u;
    qwen_image_quantize_4lane_bf16(o0, o1, o2, o3, is_leader, xq_val, sa_bits);
    xq16[ulong(m) * ulong(kVec16PerRow) + ulong(lid)] = xq_val;
    if (is_leader) {
      sa_out[sa_off + ulong(m)] = sa_bits;
    }

    if (m + tpg < M) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
}

// ============================================================================
// 9B. General Qwen-Image-2.1 Scale-Only AdaLN + LayerNorm (`LayerNorm(x, eps) * (1 + scale)`)
//     Grid: (min(S, 1048576), B, 1), TG: (256, 1, 1) (8 simdgroups).
// ============================================================================

template <typename T, typename T4>
[[kernel, max_total_threads_per_threadgroup(256)]] void
qwen_image_21_ln_mod_impl(
    const device T* x [[buffer(0)]],
    const device T* scale_t [[buffer(1)]],
    const device T* scale_0 [[buffer(2)]],
    device T* out [[buffer(3)]],
    constant QwenImage21LnModParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tpg [[threadgroups_per_grid]],
    uint lid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]]) {
  const uint b = tgid.y;
  if (b >= p.B || tgid.x >= p.S) {
    return;
  }

  threadgroup float sg_sums[8];
  threadgroup float sg_vars[8];

  const bool has_prefix = (p.has_prefix != 0u);
  const bool precomputed = (p.precomputed != 0u);
  const float inv_c = 1.0f / float(p.C);

  if (p.C <= 4096u && (p.C & 3u) == 0u) {
    const uint C4 = p.C >> 2u;
    const uint i0 = lid;
    const uint i1 = lid + 256u;
    const uint i2 = lid + 512u;
    const uint i3 = lid + 768u;
    const bool e0 = i0 < C4;
    const bool e1 = i1 < C4;
    const bool e2 = i2 < C4;
    const bool e3 = i3 < C4;

    const ulong b_off = ulong(b) * ulong(C4);
    const device T4* x4 = reinterpret_cast<const device T4*>(x);
    const device T4* sc_t4 =
        reinterpret_cast<const device T4*>(scale_t) + (((p.batch_flags & 1u) != 0u) ? b_off : 0ul);
    const device T4* sc_04 =
        reinterpret_cast<const device T4*>(scale_0) + (((p.batch_flags & 2u) != 0u) ? b_off : 0ul);
    const device float4* sc_tf4 =
        reinterpret_cast<const device float4*>(scale_t) + (((p.batch_flags & 1u) != 0u) ? b_off : 0ul);
    const device float4* sc_0f4 =
        reinterpret_cast<const device float4*>(scale_0) + (((p.batch_flags & 2u) != 0u) ? b_off : 0ul);
    device T4* out4 = reinterpret_cast<device T4*>(out);

    for (uint s = tgid.x; s < p.S; s += tpg.x) {
      const ulong row_base = (ulong(b) * ulong(p.S) + ulong(s)) * ulong(C4);
      float4 v0 = float4(0.0f);
      float4 v1 = float4(0.0f);
      float4 v2 = float4(0.0f);
      float4 v3 = float4(0.0f);
      float sum = 0.0f;

      if (e0) {
        v0 = float4(x4[row_base + i0]);
        sum += (v0.x + v0.y) + (v0.z + v0.w);
      }
      if (e1) {
        v1 = float4(x4[row_base + i1]);
        sum += (v1.x + v1.y) + (v1.z + v1.w);
      }
      if (e2) {
        v2 = float4(x4[row_base + i2]);
        sum += (v2.x + v2.y) + (v2.z + v2.w);
      }
      if (e3) {
        v3 = float4(x4[row_base + i3]);
        sum += (v3.x + v3.y) + (v3.z + v3.w);
      }

      sum = simd_sum(sum);
      if (lane == 0u) {
        sg_sums[sgid] = sum;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      sum = simd_sum(lane < 8u ? sg_sums[lane] : 0.0f);
      const float mean = sum * inv_c;

      float vsq = 0.0f;
      if (e0) {
        v0 = v0 - mean;
        const float4 s0 = v0 * v0;
        vsq += (s0.x + s0.y) + (s0.z + s0.w);
      }
      if (e1) {
        v1 = v1 - mean;
        const float4 s1 = v1 * v1;
        vsq += (s1.x + s1.y) + (s1.z + s1.w);
      }
      if (e2) {
        v2 = v2 - mean;
        const float4 s2 = v2 * v2;
        vsq += (s2.x + s2.y) + (s2.z + s2.w);
      }
      if (e3) {
        v3 = v3 - mean;
        const float4 s3 = v3 * v3;
        vsq += (s3.x + s3.y) + (s3.z + s3.w);
      }

      vsq = simd_sum(vsq);
      if (lane == 0u) {
        sg_vars[sgid] = vsq;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      vsq = simd_sum(lane < 8u ? sg_vars[lane] : 0.0f);
      const float inv_std = metal::precise::rsqrt(max(vsq * inv_c, 0.0f) + p.eps);

      const bool use_prefix = has_prefix && (s < p.prefix_len);
      if (precomputed) {
        const device float4* scf = use_prefix ? sc_0f4 : sc_tf4;
        if (e0) out4[row_base + i0] = T4((v0 * inv_std) * scf[i0]);
        if (e1) out4[row_base + i1] = T4((v1 * inv_std) * scf[i1]);
        if (e2) out4[row_base + i2] = T4((v2 * inv_std) * scf[i2]);
        if (e3) out4[row_base + i3] = T4((v3 * inv_std) * scf[i3]);
      } else {
        const device T4* sc4 = use_prefix ? sc_04 : sc_t4;
        if (e0) out4[row_base + i0] = T4((v0 * inv_std) * (float4(sc4[i0]) + 1.0f));
        if (e1) out4[row_base + i1] = T4((v1 * inv_std) * (float4(sc4[i1]) + 1.0f));
        if (e2) out4[row_base + i2] = T4((v2 * inv_std) * (float4(sc4[i2]) + 1.0f));
        if (e3) out4[row_base + i3] = T4((v3 * inv_std) * (float4(sc4[i3]) + 1.0f));
      }

      if (s + tpg.x < p.S) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
    }
    return;
  }

  // General 2-pass scalar fallback for C > 4096 or C % 4 != 0.
  const ulong b_off = ulong(b) * ulong(p.C);
  const device T* sc_t = scale_t + (((p.batch_flags & 1u) != 0u) ? b_off : 0ul);
  const device T* sc_0 = scale_0 + (((p.batch_flags & 2u) != 0u) ? b_off : 0ul);
  const device float* sc_tf =
      reinterpret_cast<const device float*>(scale_t) + (((p.batch_flags & 1u) != 0u) ? b_off : 0ul);
  const device float* sc_0f =
      reinterpret_cast<const device float*>(scale_0) + (((p.batch_flags & 2u) != 0u) ? b_off : 0ul);

  for (uint s = tgid.x; s < p.S; s += tpg.x) {
    const ulong row_base = (ulong(b) * ulong(p.S) + ulong(s)) * ulong(p.C);
    float sum = 0.0f;
    for (uint c = lid; c < p.C; c += 256u) {
      sum += float(x[row_base + c]);
    }
    sum = simd_sum(sum);
    if (lane == 0u) {
      sg_sums[sgid] = sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sum = simd_sum(lane < 8u ? sg_sums[lane] : 0.0f);
    const float mean = sum * inv_c;

    float vsq = 0.0f;
    for (uint c = lid; c < p.C; c += 256u) {
      const float d = float(x[row_base + c]) - mean;
      vsq += d * d;
    }
    vsq = simd_sum(vsq);
    if (lane == 0u) {
      sg_vars[sgid] = vsq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    vsq = simd_sum(lane < 8u ? sg_vars[lane] : 0.0f);
    const float inv_std = metal::precise::rsqrt(max(vsq * inv_c, 0.0f) + p.eps);

    const bool use_prefix = has_prefix && (s < p.prefix_len);
    if (precomputed) {
      const device float* scf = use_prefix ? sc_0f : sc_tf;
      for (uint c = lid; c < p.C; c += 256u) {
        const float v = float(x[row_base + c]);
        out[row_base + c] = T(((v - mean) * inv_std) * scf[c]);
      }
    } else {
      const device T* sc = use_prefix ? sc_0 : sc_t;
      for (uint c = lid; c < p.C; c += 256u) {
        const float v = float(x[row_base + c]);
        out[row_base + c] = T(((v - mean) * inv_std) * (float(sc[c]) + 1.0f));
      }
    }

    if (s + tpg.x < p.S) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
}

template [[host_name("qwen_image_21_ln_mod_bf16")]]
kernel void qwen_image_21_ln_mod_impl<bfloat, bfloat4>(
    const device bfloat*, const device bfloat*, const device bfloat*,
    device bfloat*, constant QwenImage21LnModParams&, uint2, uint2, uint, uint, uint);

template [[host_name("qwen_image_21_ln_mod_f16")]]
kernel void qwen_image_21_ln_mod_impl<half, half4>(
    const device half*, const device half*, const device half*,
    device half*, constant QwenImage21LnModParams&, uint2, uint2, uint, uint, uint);

template [[host_name("qwen_image_21_ln_mod_f32")]]
kernel void qwen_image_21_ln_mod_impl<float, float4>(
    const device float*, const device float*, const device float*,
    device float*, constant QwenImage21LnModParams&, uint2, uint2, uint, uint, uint);

// ============================================================================
// 10A. Qwen-Image-2.1 Fast Path: Tanh-Gated Residual Add + Optional Scale-Only AdaLN + LN
//      (C == 4096, BF16)
//      Computes `h = x + tanh(gate) * delta` and optionally `LayerNorm(h, eps) * (1 + scale)`.
//      Grid: (min(S, 1048576), B, 1), TG: (256, 1, 1) (8 SGs x 16 contiguous elems).
// ============================================================================

[[kernel, max_total_threads_per_threadgroup(256)]] void
qwen_image_21_tanh_gated_add_ln_mod_4096_bf16(
    const device bfloat* x [[buffer(0)]],
    const device bfloat* delta [[buffer(1)]],
    const device bfloat* gate_t [[buffer(2)]],
    const device bfloat* gate_0 [[buffer(3)]],
    const device bfloat* scale_t [[buffer(4)]],
    const device bfloat* scale_0 [[buffer(5)]],
    device bfloat* h_out [[buffer(6)]],
    device bfloat* norm_out [[buffer(7)]],
    constant QwenImage21TanhGatedAddLnModParams& p [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tpg [[threadgroups_per_grid]],
    uint lid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]]) {
  constexpr uint kVec8PerRow = 512u; // 4096 / 8
  constexpr float kInvC = 1.0f / 4096.0f;

  const uint b = tgid.y;
  if (b >= p.B || tgid.x >= p.S) {
    return;
  }

  threadgroup float sg_sums[8];
  threadgroup float sg_vars[8];

  const bool has_prefix = (p.has_prefix != 0u);
  const bool emit_h = (p.emit_h_out != 0u);
  const bool emit_norm = (p.emit_norm != 0u);
  const bool precomputed = (p.precomputed != 0u);
  const ulong b_off = ulong(b) * ulong(kVec8PerRow);
  const ulong fb_off = ulong(b) * 1024ul;

  const device uint4* x8 = reinterpret_cast<const device uint4*>(x);
  const device uint4* d8 = reinterpret_cast<const device uint4*>(delta);
  const device uint4* gt8 =
      reinterpret_cast<const device uint4*>(gate_t) + (((p.batch_flags & 1u) != 0u) ? b_off : 0ul);
  const device uint4* g08 =
      reinterpret_cast<const device uint4*>(gate_0) + (((p.batch_flags & 2u) != 0u) ? b_off : 0ul);
  const device uint4* sc_t8 =
      reinterpret_cast<const device uint4*>(scale_t) + (((p.batch_flags & 4u) != 0u) ? b_off : 0ul);
  const device uint4* sc_08 =
      reinterpret_cast<const device uint4*>(scale_0) + (((p.batch_flags & 8u) != 0u) ? b_off : 0ul);
  const device float4* gtf4 =
      reinterpret_cast<const device float4*>(gate_t) + (((p.batch_flags & 1u) != 0u) ? fb_off : 0ul);
  const device float4* g0f4 =
      reinterpret_cast<const device float4*>(gate_0) + (((p.batch_flags & 2u) != 0u) ? fb_off : 0ul);
  const device float4* sc_tf4 =
      reinterpret_cast<const device float4*>(scale_t) + (((p.batch_flags & 4u) != 0u) ? fb_off : 0ul);
  const device float4* sc_0f4 =
      reinterpret_cast<const device float4*>(scale_0) + (((p.batch_flags & 8u) != 0u) ? fb_off : 0ul);
  device uint4* h8_out = reinterpret_cast<device uint4*>(h_out);
  device uint4* n8_out = reinterpret_cast<device uint4*>(norm_out);

  const uint i0 = lid * 2u;
  const uint i1 = i0 + 1u;
  const uint f0 = lid * 4u;

  for (uint s = tgid.x; s < p.S; s += tpg.x) {
    const ulong row_base = (ulong(b) * ulong(p.S) + ulong(s)) * ulong(kVec8PerRow);
    const bool use_prefix = has_prefix && (s < p.prefix_len);

    const uint4 ux0 = x8[row_base + ulong(i0)];
    const uint4 ux1 = x8[row_base + ulong(i1)];
    const uint4 ud0 = d8[row_base + ulong(i0)];
    const uint4 ud1 = d8[row_base + ulong(i1)];

    float4 gv0, gv1, gv2, gv3;
    if (precomputed) {
      const device float4* gf = use_prefix ? g0f4 : gtf4;
      gv0 = gf[f0 + 0u];
      gv1 = gf[f0 + 1u];
      gv2 = gf[f0 + 2u];
      gv3 = gf[f0 + 3u];
    } else {
      const device uint4* g8 = use_prefix ? g08 : gt8;
      const uint4 ug0 = g8[i0];
      const uint4 ug1 = g8[i1];
      gv0 = metal::precise::tanh(float4(as_type<bfloat4>(ug0.xy)));
      gv1 = metal::precise::tanh(float4(as_type<bfloat4>(ug0.zw)));
      gv2 = metal::precise::tanh(float4(as_type<bfloat4>(ug1.xy)));
      gv3 = metal::precise::tanh(float4(as_type<bfloat4>(ug1.zw)));
    }

    const bfloat4 ht0 = bfloat4(
        float4(as_type<bfloat4>(ux0.xy)) + gv0 * float4(as_type<bfloat4>(ud0.xy)));
    const bfloat4 ht1 = bfloat4(
        float4(as_type<bfloat4>(ux0.zw)) + gv1 * float4(as_type<bfloat4>(ud0.zw)));
    const bfloat4 ht2 = bfloat4(
        float4(as_type<bfloat4>(ux1.xy)) + gv2 * float4(as_type<bfloat4>(ud1.xy)));
    const bfloat4 ht3 = bfloat4(
        float4(as_type<bfloat4>(ux1.zw)) + gv3 * float4(as_type<bfloat4>(ud1.zw)));

    if (emit_h) {
      h8_out[row_base + ulong(i0)] = uint4(as_type<uint2>(ht0), as_type<uint2>(ht1));
      h8_out[row_base + ulong(i1)] = uint4(as_type<uint2>(ht2), as_type<uint2>(ht3));
    }

    if (!emit_norm) {
      continue;
    }

    float4 v0 = float4(ht0);
    float4 v1 = float4(ht1);
    float4 v2 = float4(ht2);
    float4 v3 = float4(ht3);

    float sum = ((v0.x + v0.y) + (v0.z + v0.w)) + ((v1.x + v1.y) + (v1.z + v1.w)) +
        ((v2.x + v2.y) + (v2.z + v2.w)) + ((v3.x + v3.y) + (v3.z + v3.w));
    sum = simd_sum(sum);
    if (lane == 0u) {
      sg_sums[sgid] = sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sum = simd_sum(lane < 8u ? sg_sums[lane] : 0.0f);
    const float mean = sum * kInvC;

    v0 -= mean;
    v1 -= mean;
    v2 -= mean;
    v3 -= mean;
    const float4 s0 = v0 * v0;
    const float4 s1 = v1 * v1;
    const float4 s2 = v2 * v2;
    const float4 s3 = v3 * v3;
    float vsq = ((s0.x + s0.y) + (s0.z + s0.w)) + ((s1.x + s1.y) + (s1.z + s1.w)) +
        ((s2.x + s2.y) + (s2.z + s2.w)) + ((s3.x + s3.y) + (s3.z + s3.w));
    vsq = simd_sum(vsq);
    if (lane == 0u) {
      sg_vars[sgid] = vsq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    vsq = simd_sum(lane < 8u ? sg_vars[lane] : 0.0f);
    const float inv_std = metal::precise::rsqrt(max(vsq * kInvC, 0.0f) + p.eps);

    float4 sc0, sc1, sc2, sc3;
    if (precomputed) {
      const device float4* scf = use_prefix ? sc_0f4 : sc_tf4;
      sc0 = scf[f0 + 0u];
      sc1 = scf[f0 + 1u];
      sc2 = scf[f0 + 2u];
      sc3 = scf[f0 + 3u];
    } else {
      const device uint4* sc8 = use_prefix ? sc_08 : sc_t8;
      const uint4 usc0 = sc8[i0];
      const uint4 usc1 = sc8[i1];
      sc0 = float4(as_type<bfloat4>(usc0.xy)) + 1.0f;
      sc1 = float4(as_type<bfloat4>(usc0.zw)) + 1.0f;
      sc2 = float4(as_type<bfloat4>(usc1.xy)) + 1.0f;
      sc3 = float4(as_type<bfloat4>(usc1.zw)) + 1.0f;
    }

    const bfloat4 o0 = bfloat4((v0 * inv_std) * sc0);
    const bfloat4 o1 = bfloat4((v1 * inv_std) * sc1);
    const bfloat4 o2 = bfloat4((v2 * inv_std) * sc2);
    const bfloat4 o3 = bfloat4((v3 * inv_std) * sc3);

    n8_out[row_base + ulong(i0)] = uint4(as_type<uint2>(o0), as_type<uint2>(o1));
    n8_out[row_base + ulong(i1)] = uint4(as_type<uint2>(o2), as_type<uint2>(o3));

    if (s + tpg.x < p.S) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
}

// ============================================================================
// 10A-i8. Qwen-Image-2.1 Fast Path: Tanh-Gated Residual Add + Scale-Only AdaLN +
//         LayerNorm + Per-64 INT8 Quantize (B >= 1, C == 4096, BF16)
//         Grid: (min(M_pad, 1048576), 1, 1), TG: (256, 1, 1) (8 SGs x 16 elems).
// ============================================================================

[[kernel, max_total_threads_per_threadgroup(256)]] void
qwen_image_21_tanh_gated_add_ln_mod_4096_i8_bf16(
    const device bfloat* x [[buffer(0)]],
    const device bfloat* delta [[buffer(1)]],
    const device bfloat* gate_t [[buffer(2)]],
    const device bfloat* gate_0 [[buffer(3)]],
    const device bfloat* scale_t [[buffer(4)]],
    const device bfloat* scale_0 [[buffer(5)]],
    device bfloat* h_out [[buffer(6)]],
    device bfloat* out_m [[buffer(7)]],
    device int8_t* out_xq [[buffer(8)]],
    device float* out_x_sa [[buffer(9)]],
    constant QwenImage21TanhGatedAddLnMod4096I8Params& p [[buffer(10)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tpg [[threadgroups_per_grid]],
    uint lid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]]) {
  constexpr uint kVec8PerRow = 512u;  // 4096 / 8
  constexpr uint kVec16PerRow = 256u; // 4096 / 16
  constexpr float kInvC = 1.0f / 4096.0f;

  if (tgid >= p.M_pad) {
    return;
  }

  threadgroup float sg_sums[8];
  threadgroup float sg_vars[8];

  const uint M = p.B * p.S;
  const bool has_prefix = (p.flags & 1u) != 0u;
  const bool emit_h = (p.flags & 2u) != 0u;
  const bool emit_m = (p.flags & 4u) != 0u;
  const bool precomputed = (p.flags & 8u) != 0u;
  const uint batch_flags = (p.flags >> 8u);

  const device uint4* x8 = reinterpret_cast<const device uint4*>(x);
  const device uint4* d8 = reinterpret_cast<const device uint4*>(delta);
  const device uint4* gt8_base = reinterpret_cast<const device uint4*>(gate_t);
  const device uint4* g08_base = reinterpret_cast<const device uint4*>(gate_0);
  const device uint4* sc_t8_base = reinterpret_cast<const device uint4*>(scale_t);
  const device uint4* sc_08_base = reinterpret_cast<const device uint4*>(scale_0);
  const device float4* gtf4_base = reinterpret_cast<const device float4*>(gate_t);
  const device float4* g0f4_base = reinterpret_cast<const device float4*>(gate_0);
  const device float4* sc_tf4_base = reinterpret_cast<const device float4*>(scale_t);
  const device float4* sc_0f4_base = reinterpret_cast<const device float4*>(scale_0);
  device uint4* h8_out = reinterpret_cast<device uint4*>(h_out);
  device uint4* out_m8 = reinterpret_cast<device uint4*>(out_m);
  device uint4* xq16 = reinterpret_cast<device uint4*>(out_xq);
  device uint* sa_out = reinterpret_cast<device uint*>(out_x_sa);

  const uint i0 = lid * 2u;
  const uint i1 = i0 + 1u;
  const uint f0 = lid * 4u;
  const uint g64 = lid >> 2u; // 0..63
  const bool is_leader = ((lane & 3u) == 0u);
  const ulong sa_off = ulong(g64) * ulong(p.M_pad);

  for (uint m = tgid; m < p.M_pad; m += tpg) {
    if (m >= M) {
      xq16[ulong(m) * ulong(kVec16PerRow) + ulong(lid)] = uint4(0u);
      if (is_leader) {
        sa_out[sa_off + ulong(m)] = 0u;
      }
      continue;
    }

    const uint b = (p.B == 1u) ? 0u : (m / p.S);
    const uint s = (p.B == 1u) ? m : (m - b * p.S);
    const ulong row_base8 = ulong(m) * ulong(kVec8PerRow);
    const bool use_prefix = has_prefix && (s < p.prefix_len);

    const uint4 ux0 = x8[row_base8 + ulong(i0)];
    const uint4 ux1 = x8[row_base8 + ulong(i1)];
    const uint4 ud0 = d8[row_base8 + ulong(i0)];
    const uint4 ud1 = d8[row_base8 + ulong(i1)];

    float4 gv0, gv1, gv2, gv3;
    if (precomputed) {
      const ulong fb_off = ulong(b) * 1024ul;
      const device float4* gf = use_prefix
          ? (g0f4_base + (((batch_flags & 2u) != 0u) ? fb_off : 0ul))
          : (gtf4_base + (((batch_flags & 1u) != 0u) ? fb_off : 0ul));
      gv0 = gf[f0 + 0u];
      gv1 = gf[f0 + 1u];
      gv2 = gf[f0 + 2u];
      gv3 = gf[f0 + 3u];
    } else {
      const ulong b_off = ulong(b) * ulong(kVec8PerRow);
      const device uint4* g8 = use_prefix
          ? (g08_base + (((batch_flags & 2u) != 0u) ? b_off : 0ul))
          : (gt8_base + (((batch_flags & 1u) != 0u) ? b_off : 0ul));
      const uint4 ug0 = g8[i0];
      const uint4 ug1 = g8[i1];
      gv0 = metal::precise::tanh(float4(as_type<bfloat4>(ug0.xy)));
      gv1 = metal::precise::tanh(float4(as_type<bfloat4>(ug0.zw)));
      gv2 = metal::precise::tanh(float4(as_type<bfloat4>(ug1.xy)));
      gv3 = metal::precise::tanh(float4(as_type<bfloat4>(ug1.zw)));
    }

    const bfloat4 ht0 = bfloat4(
        float4(as_type<bfloat4>(ux0.xy)) + gv0 * float4(as_type<bfloat4>(ud0.xy)));
    const bfloat4 ht1 = bfloat4(
        float4(as_type<bfloat4>(ux0.zw)) + gv1 * float4(as_type<bfloat4>(ud0.zw)));
    const bfloat4 ht2 = bfloat4(
        float4(as_type<bfloat4>(ux1.xy)) + gv2 * float4(as_type<bfloat4>(ud1.xy)));
    const bfloat4 ht3 = bfloat4(
        float4(as_type<bfloat4>(ux1.zw)) + gv3 * float4(as_type<bfloat4>(ud1.zw)));

    if (emit_h) {
      h8_out[row_base8 + ulong(i0)] = uint4(as_type<uint2>(ht0), as_type<uint2>(ht1));
      h8_out[row_base8 + ulong(i1)] = uint4(as_type<uint2>(ht2), as_type<uint2>(ht3));
    }

    float4 v0 = float4(ht0);
    float4 v1 = float4(ht1);
    float4 v2 = float4(ht2);
    float4 v3 = float4(ht3);

    float sum = ((v0.x + v0.y) + (v0.z + v0.w)) + ((v1.x + v1.y) + (v1.z + v1.w)) +
        ((v2.x + v2.y) + (v2.z + v2.w)) + ((v3.x + v3.y) + (v3.z + v3.w));
    sum = simd_sum(sum);
    if (lane == 0u) {
      sg_sums[sgid] = sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sum = simd_sum(lane < 8u ? sg_sums[lane] : 0.0f);
    const float mean = sum * kInvC;

    v0 -= mean;
    v1 -= mean;
    v2 -= mean;
    v3 -= mean;
    const float4 s0 = v0 * v0;
    const float4 s1 = v1 * v1;
    const float4 s2 = v2 * v2;
    const float4 s3 = v3 * v3;
    float vsq = ((s0.x + s0.y) + (s0.z + s0.w)) + ((s1.x + s1.y) + (s1.z + s1.w)) +
        ((s2.x + s2.y) + (s2.z + s2.w)) + ((s3.x + s3.y) + (s3.z + s3.w));
    vsq = simd_sum(vsq);
    if (lane == 0u) {
      sg_vars[sgid] = vsq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    vsq = simd_sum(lane < 8u ? sg_vars[lane] : 0.0f);
    const float inv_std = metal::precise::rsqrt(max(vsq * kInvC, 0.0f) + p.eps);

    float4 sc0, sc1, sc2, sc3;
    if (precomputed) {
      const ulong fb_off = ulong(b) * 1024ul;
      const device float4* scf = use_prefix
          ? (sc_0f4_base + (((batch_flags & 8u) != 0u) ? fb_off : 0ul))
          : (sc_tf4_base + (((batch_flags & 4u) != 0u) ? fb_off : 0ul));
      sc0 = scf[f0 + 0u];
      sc1 = scf[f0 + 1u];
      sc2 = scf[f0 + 2u];
      sc3 = scf[f0 + 3u];
    } else {
      const ulong b_off = ulong(b) * ulong(kVec8PerRow);
      const device uint4* sc8 = use_prefix
          ? (sc_08_base + (((batch_flags & 8u) != 0u) ? b_off : 0ul))
          : (sc_t8_base + (((batch_flags & 4u) != 0u) ? b_off : 0ul));
      const uint4 usc0 = sc8[i0];
      const uint4 usc1 = sc8[i1];
      sc0 = float4(as_type<bfloat4>(usc0.xy)) + 1.0f;
      sc1 = float4(as_type<bfloat4>(usc0.zw)) + 1.0f;
      sc2 = float4(as_type<bfloat4>(usc1.xy)) + 1.0f;
      sc3 = float4(as_type<bfloat4>(usc1.zw)) + 1.0f;
    }

    const bfloat4 o0 = bfloat4((v0 * inv_std) * sc0);
    const bfloat4 o1 = bfloat4((v1 * inv_std) * sc1);
    const bfloat4 o2 = bfloat4((v2 * inv_std) * sc2);
    const bfloat4 o3 = bfloat4((v3 * inv_std) * sc3);

    if (emit_m) {
      out_m8[row_base8 + ulong(i0)] = uint4(as_type<uint2>(o0), as_type<uint2>(o1));
      out_m8[row_base8 + ulong(i1)] = uint4(as_type<uint2>(o2), as_type<uint2>(o3));
    }

    uint4 xq_val;
    uint sa_bits = 0u;
    qwen_image_quantize_4lane_bf16(o0, o1, o2, o3, is_leader, xq_val, sa_bits);
    xq16[ulong(m) * ulong(kVec16PerRow) + ulong(lid)] = xq_val;
    if (is_leader) {
      sa_out[sa_off + ulong(m)] = sa_bits;
    }

    if (m + tpg < M) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
}

// ============================================================================
// 10B. General Qwen-Image-2.1 Tanh-Gated Residual Add + Optional Scale-Only AdaLN + LN
//      Grid: (min(S, 1048576), B, 1), TG: (256, 1, 1) (8 simdgroups).
// ============================================================================

template <typename T, typename T4>
[[kernel, max_total_threads_per_threadgroup(256)]] void
qwen_image_21_tanh_gated_add_ln_mod_impl(
    const device T* x [[buffer(0)]],
    const device T* delta [[buffer(1)]],
    const device T* gate_t [[buffer(2)]],
    const device T* gate_0 [[buffer(3)]],
    const device T* scale_t [[buffer(4)]],
    const device T* scale_0 [[buffer(5)]],
    device T* h_out [[buffer(6)]],
    device T* norm_out [[buffer(7)]],
    constant QwenImage21TanhGatedAddLnModParams& p [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tpg [[threadgroups_per_grid]],
    uint lid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]]) {
  const uint b = tgid.y;
  if (b >= p.B || tgid.x >= p.S) {
    return;
  }

  threadgroup float sg_sums[8];
  threadgroup float sg_vars[8];

  const bool has_prefix = (p.has_prefix != 0u);
  const bool emit_h = (p.emit_h_out != 0u);
  const bool emit_norm = (p.emit_norm != 0u);
  const bool precomputed = (p.precomputed != 0u);
  const float inv_c = 1.0f / float(p.C);

  if (p.C <= 4096u && (p.C & 3u) == 0u) {
    const uint C4 = p.C >> 2u;
    const uint i0 = lid;
    const uint i1 = lid + 256u;
    const uint i2 = lid + 512u;
    const uint i3 = lid + 768u;
    const bool e0 = i0 < C4;
    const bool e1 = i1 < C4;
    const bool e2 = i2 < C4;
    const bool e3 = i3 < C4;

    const ulong b_off = ulong(b) * ulong(C4);
    const device T4* x4 = reinterpret_cast<const device T4*>(x);
    const device T4* d4 = reinterpret_cast<const device T4*>(delta);
    const device T4* gt4 =
        reinterpret_cast<const device T4*>(gate_t) + (((p.batch_flags & 1u) != 0u) ? b_off : 0ul);
    const device T4* g04 =
        reinterpret_cast<const device T4*>(gate_0) + (((p.batch_flags & 2u) != 0u) ? b_off : 0ul);
    const device T4* sc_t4 =
        reinterpret_cast<const device T4*>(scale_t) + (((p.batch_flags & 4u) != 0u) ? b_off : 0ul);
    const device T4* sc_04 =
        reinterpret_cast<const device T4*>(scale_0) + (((p.batch_flags & 8u) != 0u) ? b_off : 0ul);
    const device float4* gtf4 =
        reinterpret_cast<const device float4*>(gate_t) + (((p.batch_flags & 1u) != 0u) ? b_off : 0ul);
    const device float4* g0f4 =
        reinterpret_cast<const device float4*>(gate_0) + (((p.batch_flags & 2u) != 0u) ? b_off : 0ul);
    const device float4* sc_tf4 =
        reinterpret_cast<const device float4*>(scale_t) + (((p.batch_flags & 4u) != 0u) ? b_off : 0ul);
    const device float4* sc_0f4 =
        reinterpret_cast<const device float4*>(scale_0) + (((p.batch_flags & 8u) != 0u) ? b_off : 0ul);
    device T4* h4_out = reinterpret_cast<device T4*>(h_out);
    device T4* n4_out = reinterpret_cast<device T4*>(norm_out);

    for (uint s = tgid.x; s < p.S; s += tpg.x) {
      const ulong row_base = (ulong(b) * ulong(p.S) + ulong(s)) * ulong(C4);
      const bool use_prefix = has_prefix && (s < p.prefix_len);
      const device T4* g4 = use_prefix ? g04 : gt4;
      const device float4* gf4 = use_prefix ? g0f4 : gtf4;

      float4 v0 = float4(0.0f);
      float4 v1 = float4(0.0f);
      float4 v2 = float4(0.0f);
      float4 v3 = float4(0.0f);
      float sum = 0.0f;

      if (e0) {
        const float4 gv = precomputed ? gf4[i0] : metal::precise::tanh(float4(g4[i0]));
        const T4 ht = T4(float4(x4[row_base + i0]) + gv * float4(d4[row_base + i0]));
        if (emit_h) h4_out[row_base + i0] = ht;
        if (emit_norm) {
          v0 = float4(ht);
          sum += (v0.x + v0.y) + (v0.z + v0.w);
        }
      }
      if (e1) {
        const float4 gv = precomputed ? gf4[i1] : metal::precise::tanh(float4(g4[i1]));
        const T4 ht = T4(float4(x4[row_base + i1]) + gv * float4(d4[row_base + i1]));
        if (emit_h) h4_out[row_base + i1] = ht;
        if (emit_norm) {
          v1 = float4(ht);
          sum += (v1.x + v1.y) + (v1.z + v1.w);
        }
      }
      if (e2) {
        const float4 gv = precomputed ? gf4[i2] : metal::precise::tanh(float4(g4[i2]));
        const T4 ht = T4(float4(x4[row_base + i2]) + gv * float4(d4[row_base + i2]));
        if (emit_h) h4_out[row_base + i2] = ht;
        if (emit_norm) {
          v2 = float4(ht);
          sum += (v2.x + v2.y) + (v2.z + v2.w);
        }
      }
      if (e3) {
        const float4 gv = precomputed ? gf4[i3] : metal::precise::tanh(float4(g4[i3]));
        const T4 ht = T4(float4(x4[row_base + i3]) + gv * float4(d4[row_base + i3]));
        if (emit_h) h4_out[row_base + i3] = ht;
        if (emit_norm) {
          v3 = float4(ht);
          sum += (v3.x + v3.y) + (v3.z + v3.w);
        }
      }

      if (!emit_norm) {
        continue;
      }

      sum = simd_sum(sum);
      if (lane == 0u) {
        sg_sums[sgid] = sum;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      sum = simd_sum(lane < 8u ? sg_sums[lane] : 0.0f);
      const float mean = sum * inv_c;

      float vsq = 0.0f;
      if (e0) {
        v0 = v0 - mean;
        const float4 s0 = v0 * v0;
        vsq += (s0.x + s0.y) + (s0.z + s0.w);
      }
      if (e1) {
        v1 = v1 - mean;
        const float4 s1 = v1 * v1;
        vsq += (s1.x + s1.y) + (s1.z + s1.w);
      }
      if (e2) {
        v2 = v2 - mean;
        const float4 s2 = v2 * v2;
        vsq += (s2.x + s2.y) + (s2.z + s2.w);
      }
      if (e3) {
        v3 = v3 - mean;
        const float4 s3 = v3 * v3;
        vsq += (s3.x + s3.y) + (s3.z + s3.w);
      }

      vsq = simd_sum(vsq);
      if (lane == 0u) {
        sg_vars[sgid] = vsq;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      vsq = simd_sum(lane < 8u ? sg_vars[lane] : 0.0f);
      const float inv_std = metal::precise::rsqrt(max(vsq * inv_c, 0.0f) + p.eps);

      if (precomputed) {
        const device float4* scf = use_prefix ? sc_0f4 : sc_tf4;
        if (e0) n4_out[row_base + i0] = T4((v0 * inv_std) * scf[i0]);
        if (e1) n4_out[row_base + i1] = T4((v1 * inv_std) * scf[i1]);
        if (e2) n4_out[row_base + i2] = T4((v2 * inv_std) * scf[i2]);
        if (e3) n4_out[row_base + i3] = T4((v3 * inv_std) * scf[i3]);
      } else {
        const device T4* sc4 = use_prefix ? sc_04 : sc_t4;
        if (e0) n4_out[row_base + i0] = T4((v0 * inv_std) * (float4(sc4[i0]) + 1.0f));
        if (e1) n4_out[row_base + i1] = T4((v1 * inv_std) * (float4(sc4[i1]) + 1.0f));
        if (e2) n4_out[row_base + i2] = T4((v2 * inv_std) * (float4(sc4[i2]) + 1.0f));
        if (e3) n4_out[row_base + i3] = T4((v3 * inv_std) * (float4(sc4[i3]) + 1.0f));
      }

      if (s + tpg.x < p.S) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
    }
    return;
  }

  // General scalar fallback for C > 4096 or C % 4 != 0.
  const ulong b_off = ulong(b) * ulong(p.C);
  const device T* gt = gate_t + (((p.batch_flags & 1u) != 0u) ? b_off : 0ul);
  const device T* g0 = gate_0 + (((p.batch_flags & 2u) != 0u) ? b_off : 0ul);
  const device T* sc_t = scale_t + (((p.batch_flags & 4u) != 0u) ? b_off : 0ul);
  const device T* sc_0 = scale_0 + (((p.batch_flags & 8u) != 0u) ? b_off : 0ul);
  const device float* gtf =
      reinterpret_cast<const device float*>(gate_t) + (((p.batch_flags & 1u) != 0u) ? b_off : 0ul);
  const device float* g0f =
      reinterpret_cast<const device float*>(gate_0) + (((p.batch_flags & 2u) != 0u) ? b_off : 0ul);
  const device float* sc_tf =
      reinterpret_cast<const device float*>(scale_t) + (((p.batch_flags & 4u) != 0u) ? b_off : 0ul);
  const device float* sc_0f =
      reinterpret_cast<const device float*>(scale_0) + (((p.batch_flags & 8u) != 0u) ? b_off : 0ul);

  for (uint s = tgid.x; s < p.S; s += tpg.x) {
    const ulong row_base = (ulong(b) * ulong(p.S) + ulong(s)) * ulong(p.C);
    const bool use_prefix = has_prefix && (s < p.prefix_len);
    const device T* g = use_prefix ? g0 : gt;
    const device float* gf = use_prefix ? g0f : gtf;

    float sum = 0.0f;
    for (uint c = lid; c < p.C; c += 256u) {
      const float gv = precomputed ? gf[c] : metal::precise::tanh(float(g[c]));
      const T ht = T(float(x[row_base + c]) + gv * float(delta[row_base + c]));
      if (emit_h) {
        h_out[row_base + c] = ht;
      }
      if (emit_norm) {
        sum += float(ht);
      }
    }

    if (!emit_norm) {
      continue;
    }

    sum = simd_sum(sum);
    if (lane == 0u) {
      sg_sums[sgid] = sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sum = simd_sum(lane < 8u ? sg_sums[lane] : 0.0f);
    const float mean = sum * inv_c;

    float vsq = 0.0f;
    for (uint c = lid; c < p.C; c += 256u) {
      float hf;
      if (emit_h) {
        hf = float(h_out[row_base + c]);
      } else {
        const float gv = precomputed ? gf[c] : metal::precise::tanh(float(g[c]));
        hf = float(T(float(x[row_base + c]) + gv * float(delta[row_base + c])));
      }
      const float d = hf - mean;
      vsq += d * d;
    }
    vsq = simd_sum(vsq);
    if (lane == 0u) {
      sg_vars[sgid] = vsq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    vsq = simd_sum(lane < 8u ? sg_vars[lane] : 0.0f);
    const float inv_std = metal::precise::rsqrt(max(vsq * inv_c, 0.0f) + p.eps);

    const device T* sc = use_prefix ? sc_0 : sc_t;
    const device float* scf = use_prefix ? sc_0f : sc_tf;
    for (uint c = lid; c < p.C; c += 256u) {
      float hf;
      if (emit_h) {
        hf = float(h_out[row_base + c]);
      } else {
        const float gv = precomputed ? gf[c] : metal::precise::tanh(float(g[c]));
        hf = float(T(float(x[row_base + c]) + gv * float(delta[row_base + c])));
      }
      const float scv = precomputed ? scf[c] : (float(sc[c]) + 1.0f);
      norm_out[row_base + c] = T(((hf - mean) * inv_std) * scv);
    }

    if (s + tpg.x < p.S) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
}

template [[host_name("qwen_image_21_tanh_gated_add_ln_mod_bf16")]]
kernel void qwen_image_21_tanh_gated_add_ln_mod_impl<bfloat, bfloat4>(
    const device bfloat*, const device bfloat*, const device bfloat*,
    const device bfloat*, const device bfloat*, const device bfloat*,
    device bfloat*, device bfloat*,
    constant QwenImage21TanhGatedAddLnModParams&, uint2, uint2, uint, uint, uint);

template [[host_name("qwen_image_21_tanh_gated_add_ln_mod_f16")]]
kernel void qwen_image_21_tanh_gated_add_ln_mod_impl<half, half4>(
    const device half*, const device half*, const device half*,
    const device half*, const device half*, const device half*,
    device half*, device half*,
    constant QwenImage21TanhGatedAddLnModParams&, uint2, uint2, uint, uint, uint);

template [[host_name("qwen_image_21_tanh_gated_add_ln_mod_f32")]]
kernel void qwen_image_21_tanh_gated_add_ln_mod_impl<float, float4>(
    const device float*, const device float*, const device float*,
    const device float*, const device float*, const device float*,
    device float*, device float*,
    constant QwenImage21TanhGatedAddLnModParams&, uint2, uint2, uint, uint, uint);

// ============================================================================
// 11. Qwen-Image-2.1 Single-Stream QKV Split + QK RMSNorm + Interleaved FP32
//     3D RoPE + BHSD + Optional Prefix KV Splice (0 barriers, 0 TG mem)
//     Grid: (ceil(H / 4), S_prefix + S, B), TG: (128, 1, 1) (4 SGs = 4 heads/TG).
// ============================================================================

template <typename T, typename T4>
[[kernel, max_total_threads_per_threadgroup(128)]] void
qwen_image_21_qkv_norm_rope_impl(
    const device T* qkv [[buffer(0)]],
    const device T* norm_q_w [[buffer(1)]],
    const device T* norm_k_w [[buffer(2)]],
    const device float* cos_arr [[buffer(3)]],
    const device float* sin_arr [[buffer(4)]],
    const device T* prefix_k [[buffer(5)]],
    const device T* prefix_v [[buffer(6)]],
    device T* out_q [[buffer(7)]],
    device T* out_k [[buffer(8)]],
    device T* out_v [[buffer(9)]],
    constant QwenImage21QkvNormRopeParams& p [[buffer(10)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint h = tgid.x * 4u + sgid;
  const uint t = tgid.y;
  const uint b = tgid.z;
  const uint S_kv = p.S_prefix + p.S;
  if (h >= p.H || t >= S_kv || b >= p.B) {
    return;
  }

  const uint D = p.D;
  const ulong kv_out_off =
      ((ulong(b) * ulong(p.H) + ulong(h)) * ulong(S_kv) + ulong(t)) * ulong(D);
  device T* k_out = out_k + kv_out_off;
  device T* v_out = out_v + kv_out_off;

  // Prefix KV splice: copy cached prefix_k/prefix_v into out_k/out_v[0..S_prefix) without touching out_q.
  if (t < p.S_prefix) {
    const ulong pre_off =
        ((ulong(b) * ulong(p.H) + ulong(h)) * ulong(p.S_prefix) + ulong(t)) * ulong(D);
    const device T* pk_in = prefix_k + pre_off;
    const device T* pv_in = prefix_v + pre_off;
    if (D == 128u) {
      if (sizeof(T) == 2u) {
        if (lane < 16u) {
          reinterpret_cast<device uint4*>(k_out)[lane] =
              reinterpret_cast<const device uint4*>(pk_in)[lane];
          reinterpret_cast<device uint4*>(v_out)[lane] =
              reinterpret_cast<const device uint4*>(pv_in)[lane];
        }
      } else {
        const uint d0 = lane * 4u;
        *reinterpret_cast<device T4*>(k_out + d0) = *reinterpret_cast<const device T4*>(pk_in + d0);
        *reinterpret_cast<device T4*>(v_out + d0) = *reinterpret_cast<const device T4*>(pv_in + d0);
      }
    } else {
      for (uint d = lane; d < D; d += 32u) {
        k_out[d] = pk_in[d];
        v_out[d] = pv_in[d];
      }
    }
    return;
  }

  const uint s = t - p.S_prefix;
  const ulong hd = ulong(p.H) * ulong(D);
  const ulong qkv_tok_off = (ulong(b) * ulong(p.S) + ulong(s)) * (3ul * hd);
  const device T* q_in = qkv + qkv_tok_off + ulong(h) * ulong(D);
  const device T* k_in = q_in + hd;
  const device T* v_in = k_in + hd;
  const ulong q_out_off =
      ((ulong(b) * ulong(p.H) + ulong(h)) * ulong(p.S) + ulong(s)) * ulong(D);
  device T* q_out = out_q + q_out_off;

  const ulong cs_off = ulong(s) * ulong(D >> 1u);
  const device float* cos_row = cos_arr + cs_off;
  const device float* sin_row = sin_arr + cs_off;

  // Fast coalesced path for D == 128 (4 contiguous elements = 2 interleaved RoPE pairs / lane).
  if (D == 128u) {
    const uint d0 = lane * 4u;
    const device T4* q4_in = reinterpret_cast<const device T4*>(q_in + d0);
    const device T4* k4_in = reinterpret_cast<const device T4*>(k_in + d0);
    const device T4* v4_in = reinterpret_cast<const device T4*>(v_in + d0);
    const T4 qw4 = *reinterpret_cast<const device T4*>(norm_q_w + d0);
    const T4 kw4 = *reinterpret_cast<const device T4*>(norm_k_w + d0);
    const float2 c2 = reinterpret_cast<const device float2*>(cos_row)[lane];
    const float2 s2 = reinterpret_cast<const device float2*>(sin_row)[lane];

    // Q RMSNorm + interleaved FP32 RoPE
    {
      const float4 qv = float4(*q4_in);
      const float4 qsq = qv * qv;
      const float q_sum = simd_sum((qsq.x + qsq.y) + (qsq.z + qsq.w));
      const float q_inv = metal::precise::rsqrt(q_sum * (1.0f / 128.0f) + p.eps);
      const float4 qn = float4(T4(T4(qv * q_inv) * qw4));
      float y0, y1, y2, y3;
      qwen_image_rope_pair(qn.x, qn.y, c2.x, s2.x, y0, y1);
      qwen_image_rope_pair(qn.z, qn.w, c2.y, s2.y, y2, y3);
      *reinterpret_cast<device T4*>(q_out + d0) = T4(T(y0), T(y1), T(y2), T(y3));
    }

    // K RMSNorm + interleaved FP32 RoPE
    {
      const float4 kv = float4(*k4_in);
      const float4 ksq = kv * kv;
      const float k_sum = simd_sum((ksq.x + ksq.y) + (ksq.z + ksq.w));
      const float k_inv = metal::precise::rsqrt(k_sum * (1.0f / 128.0f) + p.eps);
      const float4 kn = float4(T4(T4(kv * k_inv) * kw4));
      float y0, y1, y2, y3;
      qwen_image_rope_pair(kn.x, kn.y, c2.x, s2.x, y0, y1);
      qwen_image_rope_pair(kn.z, kn.w, c2.y, s2.y, y2, y3);
      *reinterpret_cast<device T4*>(k_out + d0) = T4(T(y0), T(y1), T(y2), T(y3));
    }

    // V direct copy
    *reinterpret_cast<device T4*>(v_out + d0) = *v4_in;
    return;
  }

  // General 0-barrier path for any even D >= 2.
  const uint half_d = D >> 1u;
  const float inv_d = 1.0f / float(D);

  // Q RMSNorm + interleaved FP32 RoPE
  {
    float q_sum = 0.0f;
    for (uint d = lane; d < D; d += 32u) {
      const float v = float(q_in[d]);
      q_sum += v * v;
    }
    q_sum = simd_sum(q_sum);
    const float q_inv = metal::precise::rsqrt(q_sum * inv_d + p.eps);
    for (uint pair = lane; pair < half_d; pair += 32u) {
      const uint d0 = pair * 2u;
      const float x0 = float(T(T(float(q_in[d0]) * q_inv) * norm_q_w[d0]));
      const float x1 = float(T(T(float(q_in[d0 + 1u]) * q_inv) * norm_q_w[d0 + 1u]));
      float y0, y1;
      qwen_image_rope_pair(x0, x1, cos_row[pair], sin_row[pair], y0, y1);
      q_out[d0] = T(y0);
      q_out[d0 + 1u] = T(y1);
    }
  }

  // K RMSNorm + interleaved FP32 RoPE
  {
    float k_sum = 0.0f;
    for (uint d = lane; d < D; d += 32u) {
      const float v = float(k_in[d]);
      k_sum += v * v;
    }
    k_sum = simd_sum(k_sum);
    const float k_inv = metal::precise::rsqrt(k_sum * inv_d + p.eps);
    for (uint pair = lane; pair < half_d; pair += 32u) {
      const uint d0 = pair * 2u;
      const float x0 = float(T(T(float(k_in[d0]) * k_inv) * norm_k_w[d0]));
      const float x1 = float(T(T(float(k_in[d0 + 1u]) * k_inv) * norm_k_w[d0 + 1u]));
      float y0, y1;
      qwen_image_rope_pair(x0, x1, cos_row[pair], sin_row[pair], y0, y1);
      k_out[d0] = T(y0);
      k_out[d0 + 1u] = T(y1);
    }
  }

  // V direct copy
  for (uint d = lane; d < D; d += 32u) {
    v_out[d] = v_in[d];
  }
}

template [[host_name("qwen_image_21_qkv_norm_rope_bf16")]]
kernel void qwen_image_21_qkv_norm_rope_impl<bfloat, bfloat4>(
    const device bfloat*, const device bfloat*, const device bfloat*,
    const device float*, const device float*,
    const device bfloat*, const device bfloat*,
    device bfloat*, device bfloat*, device bfloat*,
    constant QwenImage21QkvNormRopeParams&, uint3, uint, uint);

template [[host_name("qwen_image_21_qkv_norm_rope_f16")]]
kernel void qwen_image_21_qkv_norm_rope_impl<half, half4>(
    const device half*, const device half*, const device half*,
    const device float*, const device float*,
    const device half*, const device half*,
    device half*, device half*, device half*,
    constant QwenImage21QkvNormRopeParams&, uint3, uint, uint);

template [[host_name("qwen_image_21_qkv_norm_rope_f32")]]
kernel void qwen_image_21_qkv_norm_rope_impl<float, float4>(
    const device float*, const device float*, const device float*,
    const device float*, const device float*,
    const device float*, const device float*,
    device float*, device float*, device float*,
    constant QwenImage21QkvNormRopeParams&, uint3, uint, uint);

// ============================================================================
// 12. Qwen-Image-2.1 Fused SDPA BHSD/BSHD [B, H, S, 128] -> Per-64 INT8
//     `(out_xq [M_pad, H * 128] int8, out_x_sa [H * 2, M_pad] f32)`
//     Zero TG mem, zero barriers: 4 lanes per g64 group (64 groups / 256t TG).
//     Supports zero-copy physical BSHD (`flags & 1u`), `B >= 1`, and optional
//     pair mode (`flags & 2u`, reading `x` for `m < S` and `x1` for `m >= S`).
//     Grid: (min(M_pad, 1048576), ceil((H * 2) / 64), 1), TG: (256, 1, 1).
// ============================================================================

[[kernel, max_total_threads_per_threadgroup(256)]] void
qwen_image_21_bhsd_to_i8_bf16(
    const device bfloat* x [[buffer(0)]],
    device int8_t* out_xq [[buffer(1)]],
    device float* out_x_sa [[buffer(2)]],
    constant QwenImage21BhsdToI8Params& p [[buffer(3)]],
    const device bfloat* x1 [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tpg [[threadgroups_per_grid]],
    uint lid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint n_groups = p.H * 2u;
  const uint g_idx = tgid.y * 64u + (lid >> 2u);
  if (g_idx >= n_groups || tgid.x >= p.M_pad) {
    return;
  }

  const uint sub = lane & 3u;
  const bool is_leader = (sub == 0u);
  const uint h = g_idx >> 1u;
  const uint half_idx = g_idx & 1u;

  const bool x0_is_bshd = (p.flags & 1u) != 0u;
  const bool has_x1 = (p.flags & 2u) != 0u;
  const bool x1_is_bshd = (p.flags & 4u) != 0u;
  const uint M = has_x1 ? (p.S * 2u) : (p.B * p.S);

  const device uint4* x8 = reinterpret_cast<const device uint4*>(x);
  const device uint4* x1_8 = reinterpret_cast<const device uint4*>(x1);
  device uint4* xq16 = reinterpret_cast<device uint4*>(out_xq);
  device uint* sa_out = reinterpret_cast<device uint*>(out_x_sa);

  const ulong xq_row_u4 = ulong(p.H) * 8ul; // H * 128 bytes / 16 bytes
  const ulong xq_col_u4 = ulong(g_idx) * 4ul + ulong(sub);
  const ulong h_head_base = ulong(h) * ulong(p.S);
  const ulong d_u4_off = ulong(half_idx * 8u + sub * 2u); // 16 uint4s per (h, s) row
  const ulong sa_base = ulong(g_idx) * ulong(p.M_pad);

  for (uint m = tgid.x; m < p.M_pad; m += tpg.x) {
    const ulong dst_u4 = ulong(m) * xq_row_u4 + xq_col_u4;
    if (m >= M) {
      xq16[dst_u4] = uint4(0u);
      if (is_leader) {
        sa_out[sa_base + ulong(m)] = 0u;
      }
      continue;
    }

    uint4 ux0;
    uint4 ux1;
    if (has_x1) {
      const bool use_x1 = (m >= p.S);
      const uint s = use_x1 ? (m - p.S) : m;
      const device uint4* src = use_x1 ? x1_8 : x8;
      const bool bshd = use_x1 ? x1_is_bshd : x0_is_bshd;
      const ulong src_u4 = bshd
          ? ((ulong(s) * ulong(p.H) + ulong(h)) * 16ul + d_u4_off)
          : ((h_head_base + ulong(s)) * 16ul + d_u4_off);
      ux0 = src[src_u4];
      ux1 = src[src_u4 + 1ul];
    } else {
      ulong src_u4;
      if (x0_is_bshd) {
        src_u4 = (ulong(m) * ulong(p.H) + ulong(h)) * 16ul + d_u4_off;
      } else if (p.B == 1u) {
        src_u4 = (h_head_base + ulong(m)) * 16ul + d_u4_off;
      } else {
        const uint b = m / p.S;
        const uint s = m - b * p.S;
        src_u4 = ((ulong(b) * ulong(p.H) + ulong(h)) * ulong(p.S) + ulong(s)) * 16ul + d_u4_off;
      }
      ux0 = x8[src_u4];
      ux1 = x8[src_u4 + 1ul];
    }

    const bfloat4 o0 = as_type<bfloat4>(ux0.xy);
    const bfloat4 o1 = as_type<bfloat4>(ux0.zw);
    const bfloat4 o2 = as_type<bfloat4>(ux1.xy);
    const bfloat4 o3 = as_type<bfloat4>(ux1.zw);

    uint4 xq_val;
    uint sa_bits = 0u;
    qwen_image_quantize_4lane_bf16(o0, o1, o2, o3, is_leader, xq_val, sa_bits);
    xq16[dst_u4] = xq_val;
    if (is_leader) {
      sa_out[sa_base + ulong(m)] = sa_bits;
    }
  }
}

// ============================================================================
// 13. Qwen-Image-2.1 Fused Qwen3-VL LM Split Q/K/V + Per-Head QK-RMSNorm +
//     Half-Split FP32 M-RoPE -> BHSD (0 barriers, 0 TG mem)
//     Grid: (ceil((H_q + H_kv) / 4), L, B), TG: (128, 1, 1) (4 SGs = 4 heads/TG).
// ============================================================================

template <typename T, typename T2, typename T4>
[[kernel, max_total_threads_per_threadgroup(128)]] void
qwen_image_21_lm_qk_norm_mrope_impl(
    const device T* q [[buffer(0)]],
    const device T* k [[buffer(1)]],
    const device T* v [[buffer(2)]],
    const device T* q_norm_w [[buffer(3)]],
    const device T* k_norm_w [[buffer(4)]],
    const device float* cos_arr [[buffer(5)]],
    const device float* sin_arr [[buffer(6)]],
    device T* out_q [[buffer(7)]],
    device T* out_k [[buffer(8)]],
    device T* out_v [[buffer(9)]],
    constant QwenImage21LmQkNormMropeParams& p [[buffer(10)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint h_idx = tgid.x * 4u + sgid;
  const uint l = tgid.y;
  const uint b = tgid.z;
  const uint total_heads = p.H_q + p.H_kv;
  if (h_idx >= total_heads || l >= p.L || b >= p.B) {
    return;
  }

  const uint D = p.D;
  const uint half_d = D >> 1u;
  const uint cs_stride = (p.cos_row_stride != 0u) ? p.cos_row_stride : half_d;
  const bool full_table = (cs_stride >= D);
  const ulong cos_b = (p.cos_batched != 0u) ? ulong(b) : 0ul;
  const ulong cos_off = (cos_b * ulong(p.L) + ulong(l)) * ulong(cs_stride);
  const device float* cos_row = cos_arr + cos_off;
  const device float* sin_row = sin_arr + cos_off;

  const bool is_q = (h_idx < p.H_q);
  const uint h_local = is_q ? h_idx : (h_idx - p.H_q);
  const uint H_stream = is_q ? p.H_q : p.H_kv;

  const ulong tok_idx = ulong(b) * ulong(p.L) + ulong(l);
  const uint qk_row_stride = is_q
      ? ((p.q_row_stride != 0u) ? p.q_row_stride : (p.H_q * D))
      : ((p.k_row_stride != 0u) ? p.k_row_stride : (p.H_kv * D));
  const ulong in_off = tok_idx * ulong(qk_row_stride) + ulong(h_local) * ulong(D);
  const ulong out_off =
      ((ulong(b) * ulong(H_stream) + ulong(h_local)) * ulong(p.L) + ulong(l)) * ulong(D);

  const device T* x_in = (is_q ? q : k) + in_off;
  const device T* w_in = is_q ? q_norm_w : k_norm_w;
  device T* x_out = (is_q ? out_q : out_k) + out_off;

  // Fast coalesced path for D == 128: each lane holds lo = [2*lane, 2*lane+1] and
  // hi = [64 + 2*lane, 64 + 2*lane + 1], keeping split-half pairs in the same lane.
  if (D == 128u) {
    const uint d_lo = lane * 2u;
    const uint d_hi = 64u + d_lo;
    const float2 lo = float2(*reinterpret_cast<const device T2*>(x_in + d_lo));
    const float2 hi = float2(*reinterpret_cast<const device T2*>(x_in + d_hi));
    const float sq = (lo.x * lo.x + lo.y * lo.y) + (hi.x * hi.x + hi.y * hi.y);
    const float inv_rms = metal::precise::rsqrt(simd_sum(sq) * (1.0f / 128.0f) + p.eps);

    const T2 w_lo = *reinterpret_cast<const device T2*>(w_in + d_lo);
    const T2 w_hi = *reinterpret_cast<const device T2*>(w_in + d_hi);
    const float2 n_lo = float2(T2(T2(lo * inv_rms) * w_lo));
    const float2 n_hi = float2(T2(T2(hi * inv_rms) * w_hi));

    const float2 c_lo = *reinterpret_cast<const device float2*>(cos_row + d_lo);
    const float2 s_lo = *reinterpret_cast<const device float2*>(sin_row + d_lo);
    const float2 c_hi = full_table ? *reinterpret_cast<const device float2*>(cos_row + d_hi) : c_lo;
    const float2 s_hi = full_table ? *reinterpret_cast<const device float2*>(sin_row + d_hi) : s_lo;

    float o_lo0, o_hi0, o_lo1, o_hi1;
    qwen_image_lm_mrope_pair(n_lo.x, n_hi.x, c_lo.x, s_lo.x, c_hi.x, s_hi.x, o_lo0, o_hi0);
    qwen_image_lm_mrope_pair(n_lo.y, n_hi.y, c_lo.y, s_lo.y, c_hi.y, s_hi.y, o_lo1, o_hi1);
    *reinterpret_cast<device T2*>(x_out + d_lo) = T2(T(o_lo0), T(o_lo1));
    *reinterpret_cast<device T2*>(x_out + d_hi) = T2(T(o_hi0), T(o_hi1));

    if (!is_q) {
      const uint v_rs = (p.v_row_stride != 0u) ? p.v_row_stride : (p.H_kv * D);
      const ulong v_in_off = tok_idx * ulong(v_rs) + ulong(h_local) * ulong(D);
      const uint d4 = lane * 4u;
      *reinterpret_cast<device T4*>(out_v + out_off + d4) =
          *reinterpret_cast<const device T4*>(v + v_in_off + d4);
    }
    return;
  }

  // General 0-barrier path for any even D >= 2.
  const float inv_d = 1.0f / float(D);
  float sq = 0.0f;
  for (uint d = lane; d < D; d += 32u) {
    const float xv = float(x_in[d]);
    sq += xv * xv;
  }
  const float inv_rms = metal::precise::rsqrt(simd_sum(sq) * inv_d + p.eps);

  for (uint d = lane; d < half_d; d += 32u) {
    const float n_lo = float(T(T(float(x_in[d]) * inv_rms) * w_in[d]));
    const float n_hi = float(T(T(float(x_in[d + half_d]) * inv_rms) * w_in[d + half_d]));
    const float c_lo = cos_row[d];
    const float s_lo = sin_row[d];
    const float c_hi = full_table ? cos_row[d + half_d] : c_lo;
    const float s_hi = full_table ? sin_row[d + half_d] : s_lo;
    float o_lo, o_hi;
    qwen_image_lm_mrope_pair(n_lo, n_hi, c_lo, s_lo, c_hi, s_hi, o_lo, o_hi);
    x_out[d] = T(o_lo);
    x_out[d + half_d] = T(o_hi);
  }

  if (!is_q) {
    const uint v_rs = (p.v_row_stride != 0u) ? p.v_row_stride : (p.H_kv * D);
    const ulong v_in_off = tok_idx * ulong(v_rs) + ulong(h_local) * ulong(D);
    const device T* v_in = v + v_in_off;
    device T* v_out = out_v + out_off;
    for (uint d = lane; d < D; d += 32u) {
      v_out[d] = v_in[d];
    }
  }
}

template [[host_name("qwen_image_21_lm_qk_norm_mrope_bf16")]]
kernel void qwen_image_21_lm_qk_norm_mrope_impl<bfloat, bfloat2, bfloat4>(
    const device bfloat*, const device bfloat*, const device bfloat*,
    const device bfloat*, const device bfloat*,
    const device float*, const device float*,
    device bfloat*, device bfloat*, device bfloat*,
    constant QwenImage21LmQkNormMropeParams&, uint3, uint, uint);

template [[host_name("qwen_image_21_lm_qk_norm_mrope_f16")]]
kernel void qwen_image_21_lm_qk_norm_mrope_impl<half, half2, half4>(
    const device half*, const device half*, const device half*,
    const device half*, const device half*,
    const device float*, const device float*,
    device half*, device half*, device half*,
    constant QwenImage21LmQkNormMropeParams&, uint3, uint, uint);

template [[host_name("qwen_image_21_lm_qk_norm_mrope_f32")]]
kernel void qwen_image_21_lm_qk_norm_mrope_impl<float, float2, float4>(
    const device float*, const device float*, const device float*,
    const device float*, const device float*,
    const device float*, const device float*,
    device float*, device float*, device float*,
    constant QwenImage21LmQkNormMropeParams&, uint3, uint, uint);
