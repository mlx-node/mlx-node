// 1-dispatch zero-budget IQ4_XS embedding lookup (row-major & Tiled64): gathers
// rows by `ids` (int32 or uint32) and dequantizes directly into bfloat16,
// float16, or float32 with 0-ULP parity against `take` + `kquant_dequantize`.
//
// Grid (threads): (K / 2, M, 1); each thread decodes 1 packed byte = 2 output
// elements. K must be a positive multiple of 256 (half_k = K / 2, units = K/32,
// nsb = K/256).
//
// Flags bitfield:
//   bit 0 (1): is_tiled64  (64-row tiled weight/companion layout, vocab % 64 == 0)
//   bit 1 (2): is_signed   (`ids` holds int32 with negative wrap; otherwise uint32)
R"(
struct IQ4XSEmbedParams {
  uint num_tokens;
  uint vocab;
  uint k;
  uint flags;
};

constant constexpr int8_t kIQ4NLValues[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10,
    1,    13,    25,  38,  53,  69,  89,  113};

template <typename OutT>
METAL_FUNC void iq4xs_embed_impl(
    const device uint* ids,
    const device uchar* w,
    const device int8_t* scales,
    const device float16_t* biases,
    device OutT* out,
    constant IQ4XSEmbedParams& p,
    uint2 gid) {
  const uint half_k = p.k >> 1u;
  const uint byte_col = gid.x;
  const uint tok = gid.y;
  if (byte_col >= half_k || tok >= p.num_tokens) {
    return;
  }

  const bool is_tiled64 = (p.flags & 1u) != 0u;
  const bool is_signed = (p.flags & 2u) != 0u;

  long row;
  if (is_signed) {
    const int raw = as_type<int>(ids[tok]);
    row = long(raw) + (raw < 0 ? long(p.vocab) : 0L);
  } else {
    row = long(ids[tok]);
  }

  const ulong out_idx = ulong(tok) * ulong(p.k) + ulong(byte_col) * 2ul;
  if (row < 0L || row >= long(p.vocab)) {
    out[out_idx] = OutT(0);
    out[out_idx + 1ul] = OutT(0);
    return;
  }

  const ulong urow = ulong(row);
  const uint g = byte_col >> 4u;       // 32-element group index in [0, K/32)
  const uint sb = g >> 3u;             // 256-element super-block index in [0, K/256)
  const uint g_in_sb = g & 7u;         // sub-group within super-block in [0, 8)
  const uint b_in_g = byte_col & 15u;  // byte within 32-element group in [0, 16)
  const ulong units = ulong(p.k >> 5u);
  const ulong nsb = ulong(p.k >> 8u);

  uchar w_byte;
  int8_t sc_val;
  float16_t d_val;

  if (is_tiled64) {
    const ulong tile = urow >> 6u;
    const ulong r_in_tile = urow & 63ul;
    const ulong w_off =
        ((tile * units + ulong(g)) * 64ul + r_in_tile) * 16ul + ulong(b_in_g);
    w_byte = w[w_off];

    const ulong sb_slot = (tile * nsb + ulong(sb)) * 64ul + r_in_tile;
    sc_val = scales[sb_slot * 8ul + ulong(g_in_sb)];
    d_val = biases[sb_slot];
  } else {
    w_byte = w[urow * ulong(half_k) + ulong(byte_col)];
    sc_val = scales[urow * units + ulong(g)];
    d_val = biases[urow * nsb + ulong(sb)];
  }

  // Exact match with `kquant.h:dequantize<float, 2, 4, true>`:
  // decode in fp32 and round once on store.
  const float scale = static_cast<float>(d_val) * static_cast<float>(sc_val);
  const float v0 = scale * static_cast<float>(kIQ4NLValues[w_byte & 0x0fu]);
  const float v1 =
      scale * static_cast<float>(kIQ4NLValues[(w_byte >> 4u) & 0x0fu]);
  out[out_idx] = static_cast<OutT>(v0);
  out[out_idx + 1ul] = static_cast<OutT>(v1);
}

[[kernel]] void mlx_node_iq4xs_embed_bf16(
    const device uint* ids [[buffer(0)]],
    const device uchar* w [[buffer(1)]],
    const device int8_t* scales [[buffer(2)]],
    const device float16_t* biases [[buffer(3)]],
    device bfloat16_t* out [[buffer(4)]],
    constant IQ4XSEmbedParams& p [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]]) {
  iq4xs_embed_impl<bfloat16_t>(ids, w, scales, biases, out, p, gid);
}

[[kernel]] void mlx_node_iq4xs_embed_f16(
    const device uint* ids [[buffer(0)]],
    const device uchar* w [[buffer(1)]],
    const device int8_t* scales [[buffer(2)]],
    const device float16_t* biases [[buffer(3)]],
    device float16_t* out [[buffer(4)]],
    constant IQ4XSEmbedParams& p [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]]) {
  iq4xs_embed_impl<float16_t>(ids, w, scales, biases, out, p, gid);
}

[[kernel]] void mlx_node_iq4xs_embed_f32(
    const device uint* ids [[buffer(0)]],
    const device uchar* w [[buffer(1)]],
    const device int8_t* scales [[buffer(2)]],
    const device float16_t* biases [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant IQ4XSEmbedParams& p [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]]) {
  iq4xs_embed_impl<float>(ids, w, scales, biases, out, p, gid);
}
)"
