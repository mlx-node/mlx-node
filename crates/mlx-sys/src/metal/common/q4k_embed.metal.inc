// 1-dispatch zero-budget Q4_K embedding lookup (row-major & Tiled64, standard
// Q4_K & uniform Q4_KU): gathers rows by `ids` (int32 or uint32) and
// dequantizes directly into bfloat16, float16, or float32 with 0-ULP parity
// against `take` + `kquant_dequantize`.
//
// Grid (threads): (K / 2, M, 1); each thread decodes 1 packed byte = 2 output
// elements. K must be a positive multiple of 256 (half_k = K / 2, units = K/32,
// nsb = K/256).
//
// Flags bitfield:
//   bit 0 (1): is_tiled64  (64-row tiled weight/companion layout, vocab % 64 == 0)
//   bit 1 (2): is_uniform  (pre-baked float32 (scale, bias) per 256-elem super-block;
//                           `scales` buffer is ignored)
//   bit 2 (4): is_signed   (`ids` holds int32 with negative wrap; otherwise uint32)
R"(
struct Q4KEmbedParams {
  uint num_tokens;
  uint vocab;
  uint k;
  uint flags;
};

template <typename OutT>
METAL_FUNC void q4k_embed_impl(
    const device uint* ids,
    const device uchar* w,
    const device uchar* scales,
    const device uchar* biases,
    device OutT* out,
    constant Q4KEmbedParams& p,
    uint2 gid) {
  const uint half_k = p.k >> 1u;
  const uint byte_col = gid.x;
  const uint tok = gid.y;
  if (byte_col >= half_k || tok >= p.num_tokens) {
    return;
  }

  const bool is_tiled64 = (p.flags & 1u) != 0u;
  const bool is_uniform = (p.flags & 2u) != 0u;
  const bool is_signed = (p.flags & 4u) != 0u;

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
  float scale;
  float bias;

  if (is_tiled64) {
    const ulong tile = urow >> 6u;
    const ulong r_in_tile = urow & 63ul;
    const ulong w_off =
        ((tile * units + ulong(g)) * 64ul + r_in_tile) * 16ul + ulong(b_in_g);
    w_byte = w[w_off];

    const ulong sb_slot = (tile * nsb + ulong(sb)) * 64ul + r_in_tile;
    if (is_uniform) {
      const device float* bf = reinterpret_cast<const device float*>(biases);
      scale = bf[sb_slot * 2ul];
      bias = bf[sb_slot * 2ul + 1ul];
    } else {
      const device uchar* sc = scales + sb_slot * 16ul + ulong(g_in_sb) * 2ul;
      const device float16_t* d =
          reinterpret_cast<const device float16_t*>(biases) + sb_slot * 2ul;
      scale = static_cast<float>(d[0]) * static_cast<float>(sc[0]);
      bias = -(static_cast<float>(d[1]) * static_cast<float>(sc[1]));
    }
  } else {
    const ulong w_off = urow * ulong(half_k) + ulong(byte_col);
    w_byte = w[w_off];

    if (is_uniform) {
      const device float* bf = reinterpret_cast<const device float*>(biases);
      const ulong sb_off = (urow * nsb + ulong(sb)) * 2ul;
      scale = bf[sb_off];
      bias = bf[sb_off + 1ul];
    } else {
      const device uchar* sc = scales + (urow * units + ulong(g)) * 2ul;
      const device float16_t* d =
          reinterpret_cast<const device float16_t*>(biases) +
          (urow * nsb + ulong(sb)) * 2ul;
      scale = static_cast<float>(d[0]) * static_cast<float>(sc[0]);
      bias = -(static_cast<float>(d[1]) * static_cast<float>(sc[1]));
    }
  }

  // Exact match with `kquant.h:dequantize<float, 2, 4, false>`:
  // decode in fp32 and round once on store.
  const float s0 = scale;
  const float s1 = scale / 16.0f;
  const float v0 = s0 * float(w_byte & 0x0fu) + bias;
  const float v1 = s1 * float(w_byte & 0xf0u) + bias;
  out[out_idx] = static_cast<OutT>(v0);
  out[out_idx + 1ul] = static_cast<OutT>(v1);
}

[[kernel]] void mlx_node_q4k_embed_bf16(
    const device uint* ids [[buffer(0)]],
    const device uchar* w [[buffer(1)]],
    const device uchar* scales [[buffer(2)]],
    const device uchar* biases [[buffer(3)]],
    device bfloat16_t* out [[buffer(4)]],
    constant Q4KEmbedParams& p [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]]) {
  q4k_embed_impl<bfloat16_t>(ids, w, scales, biases, out, p, gid);
}

[[kernel]] void mlx_node_q4k_embed_f16(
    const device uint* ids [[buffer(0)]],
    const device uchar* w [[buffer(1)]],
    const device uchar* scales [[buffer(2)]],
    const device uchar* biases [[buffer(3)]],
    device float16_t* out [[buffer(4)]],
    constant Q4KEmbedParams& p [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]]) {
  q4k_embed_impl<float16_t>(ids, w, scales, biases, out, p, gid);
}

[[kernel]] void mlx_node_q4k_embed_f32(
    const device uint* ids [[buffer(0)]],
    const device uchar* w [[buffer(1)]],
    const device uchar* scales [[buffer(2)]],
    const device uchar* biases [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant Q4KEmbedParams& p [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]]) {
  q4k_embed_impl<float>(ids, w, scales, biases, out, p, gid);
}
)"
