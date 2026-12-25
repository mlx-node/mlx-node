// 1-dispatch zero-budget Q6_K embedding lookup (row-major & Tiled64): gathers
// rows by `ids` (int32 or uint32) and dequantizes directly into bfloat16,
// float16, or float32 with 0-ULP parity against `take` + `kquant_dequantize`.
//
// Grid (threads): (K / 4, M, 1); each thread decodes 1 3-byte pack = 4 output
// elements. K must be a positive multiple of 256 (quarter_k = K / 4,
// units = K / 32, groups = K / 16, nsb = K / 256).
//
// Flags bitfield:
//   bit 0 (1): is_tiled64  (64-row tiled weight/companion layout, vocab % 64 == 0)
//   bit 1 (2): is_signed   (`ids` holds int32 with negative wrap; otherwise uint32)
R"(
struct Q6KEmbedParams {
  uint num_tokens;
  uint vocab;
  uint k;
  uint flags;
};

template <typename OutT>
METAL_FUNC void q6k_embed_impl(
    const device uint* ids,
    const device uchar* w,
    const device int8_t* scales,
    const device float16_t* biases,
    device OutT* out,
    constant Q6KEmbedParams& p,
    uint2 gid) {
  const uint quarter_k = p.k >> 2u;
  const uint pack_col = gid.x;
  const uint tok = gid.y;
  if (pack_col >= quarter_k || tok >= p.num_tokens) {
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

  const ulong out_idx = ulong(tok) * ulong(p.k) + ulong(pack_col) * 4ul;
  device vec<OutT, 4>* out4 =
      reinterpret_cast<device vec<OutT, 4>*>(out + out_idx);
  if (row < 0L || row >= long(p.vocab)) {
    *out4 = vec<OutT, 4>(OutT(0));
    return;
  }

  const ulong urow = ulong(row);
  const uint g = pack_col >> 2u;        // 16-element group index in [0, K/16)
  const uint sb = g >> 4u;              // 256-element super-block index in [0, K/256)
  const uint g_in_sb = g & 15u;         // sub-group within super-block in [0, 16)
  const ulong groups = ulong(p.k >> 4u);
  const ulong nsb = ulong(p.k >> 8u);

  ulong w_off;
  int8_t sc_val;
  float16_t d_val;

  if (is_tiled64) {
    const ulong tile = urow >> 6u;
    const ulong r_in_tile = urow & 63ul;
    const uint u = pack_col >> 3u;      // 32-element unit index in [0, K/32)
    const uint p_in_u = pack_col & 7u;  // 3-byte pack within 32-elem unit in [0, 8)
    const ulong units = ulong(p.k >> 5u);
    w_off = ((tile * units + ulong(u)) * 64ul + r_in_tile) * 24ul +
            ulong(p_in_u) * 3ul;

    const ulong sb_slot = (tile * nsb + ulong(sb)) * 64ul + r_in_tile;
    sc_val = scales[sb_slot * 16ul + ulong(g_in_sb)];
    d_val = biases[sb_slot];
  } else {
    w_off = (urow * ulong(quarter_k) + ulong(pack_col)) * 3ul;
    sc_val = scales[urow * groups + ulong(g)];
    d_val = biases[urow * nsb + ulong(sb)];
  }

  const uchar b0 = w[w_off];
  const uchar b1 = w[w_off + 1ul];
  const uchar b2 = w[w_off + 2ul];

  // Exact match with `kquant.h:kq_decode_group` + `dequantize<float, 4, 6, false>`:
  // decode in fp32 and round once on store.
  const float scale = static_cast<float>(d_val) * static_cast<float>(sc_val);
  const float bias = -32.0f * scale;
  const float v0 = float(b0 & 0x3fu) * scale + bias;
  const float v1 =
      float(((b0 >> 6u) & 0x03u) + ((b1 & 0x0fu) << 2u)) * scale + bias;
  const float v2 =
      float(((b1 >> 4u) & 0x0fu) + ((b2 & 0x03u) << 4u)) * scale + bias;
  const float v3 = float((b2 >> 2u) & 0x3fu) * scale + bias;
  *out4 = vec<OutT, 4>(
      static_cast<OutT>(v0),
      static_cast<OutT>(v1),
      static_cast<OutT>(v2),
      static_cast<OutT>(v3));
}

[[kernel]] void mlx_node_q6k_embed_bf16(
    const device uint* ids [[buffer(0)]],
    const device uchar* w [[buffer(1)]],
    const device int8_t* scales [[buffer(2)]],
    const device float16_t* biases [[buffer(3)]],
    device bfloat16_t* out [[buffer(4)]],
    constant Q6KEmbedParams& p [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]]) {
  q6k_embed_impl<bfloat16_t>(ids, w, scales, biases, out, p, gid);
}

[[kernel]] void mlx_node_q6k_embed_f16(
    const device uint* ids [[buffer(0)]],
    const device uchar* w [[buffer(1)]],
    const device int8_t* scales [[buffer(2)]],
    const device float16_t* biases [[buffer(3)]],
    device float16_t* out [[buffer(4)]],
    constant Q6KEmbedParams& p [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]]) {
  q6k_embed_impl<float16_t>(ids, w, scales, biases, out, p, gid);
}

[[kernel]] void mlx_node_q6k_embed_f32(
    const device uint* ids [[buffer(0)]],
    const device uchar* w [[buffer(1)]],
    const device int8_t* scales [[buffer(2)]],
    const device float16_t* biases [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant Q6KEmbedParams& p [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]]) {
  q6k_embed_impl<float>(ids, w, scales, biases, out, p, gid);
}
)"
