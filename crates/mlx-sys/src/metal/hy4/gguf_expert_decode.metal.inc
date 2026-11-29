R"METAL(
struct Hy4GgufQ4kRow {
  half2 dm;
  uint16_t sc16[4];
  uint32_t q1;
  uint32_t q2;
};

inline Hy4GgufQ4kRow hy4_gguf_q4k_load(
    const device uint8_t* blk,
    short iq,
    short ir) {
  Hy4GgufQ4kRow w;
  w.dm = *reinterpret_cast<const device half2*>(blk);
  const device uint16_t* sc =
      reinterpret_cast<const device uint16_t*>(blk + 4) + iq;
  const uint16_t s0 = sc[0];
  const uint16_t s2 = sc[2];
  const uint16_t s4 = sc[4];
  w.sc16[0] = s0 & 0x3f3fu;
  w.sc16[1] = s2 & 0x3f3fu;
  w.sc16[2] = (s4 & 0x0f0fu) | ((s0 & 0xc0c0u) >> 2);
  w.sc16[3] = ((s4 >> 4) & 0x0f0fu) | ((s2 & 0xc0c0u) >> 2);
  const device uint32_t* q32 =
      reinterpret_cast<const device uint32_t*>(blk + 16) + 8 * iq + ir;
  w.q1 = q32[0];
  w.q2 = q32[16];
  return w;
}

inline float hy4_gguf_q4k_dot(
    thread const Hy4GgufQ4kRow& w,
    float4 v0,
    float4 v1,
    float4 v2,
    float4 v3,
    float4 sumy) {
  float4 a1 = float4(0.0f);
  float4 a2 = float4(0.0f);
  {
    const uint16_t p1 = uint16_t(w.q1 & 0xFFFFu);
    const uint16_t p2 = uint16_t(w.q2 & 0xFFFFu);
    a1[0] += v0[0] * float(p1 & 0x000Fu);
    a1[1] += v0[1] * float(p1 & 0x0F00u);
    a1[2] += v1[0] * float(p1 & 0x00F0u);
    a1[3] += v1[1] * float(p1 & 0xF000u);
    a2[0] += v2[0] * float(p2 & 0x000Fu);
    a2[1] += v2[1] * float(p2 & 0x0F00u);
    a2[2] += v3[0] * float(p2 & 0x00F0u);
    a2[3] += v3[1] * float(p2 & 0xF000u);
  }
  {
    const uint16_t p1 = uint16_t(w.q1 >> 16);
    const uint16_t p2 = uint16_t(w.q2 >> 16);
    a1[0] += v0[2] * float(p1 & 0x000Fu);
    a1[1] += v0[3] * float(p1 & 0x0F00u);
    a1[2] += v1[2] * float(p1 & 0x00F0u);
    a1[3] += v1[3] * float(p1 & 0xF000u);
    a2[0] += v2[2] * float(p2 & 0x000Fu);
    a2[1] += v2[3] * float(p2 & 0x0F00u);
    a2[2] += v3[2] * float(p2 & 0x00F0u);
    a2[3] += v3[3] * float(p2 & 0xF000u);
  }
  const float s0 = float(w.sc16[0] & 0xFFu);
  const float s1 = float(w.sc16[0] >> 8);
  const float m0 = float(w.sc16[1] & 0xFFu);
  const float m1 = float(w.sc16[1] >> 8);
  const float s4 = float(w.sc16[2] & 0xFFu);
  const float s5 = float(w.sc16[2] >> 8);
  const float m4 = float(w.sc16[3] & 0xFFu);
  const float m5 = float(w.sc16[3] >> 8);
  return float(w.dm.x) * (
      (a1[0] + (1.0f / 256.0f) * a1[1]) * s0 +
      (a1[2] + (1.0f / 256.0f) * a1[3]) * s1 * (1.0f / 16.0f) +
      (a2[0] + (1.0f / 256.0f) * a2[1]) * s4 +
      (a2[2] + (1.0f / 256.0f) * a2[3]) * s5 * (1.0f / 16.0f))
    - float(w.dm.y) * (
      sumy[0] * m0 + sumy[1] * m1 + sumy[2] * m4 + sumy[3] * m5);
}

struct Hy4GgufQ6kRow {
  half d;
  uint16_t q1[2];
  uint16_t q2[2];
  uint16_t qh[2];
  int8_t sc[4];
};

// block_q6_K is 210 bytes (2-byte aligned only); never cast to uint32_t*.
inline Hy4GgufQ6kRow hy4_gguf_q6k_load(
    const device uint8_t* blk,
    short ip,
    short l0,
    short is) {
  Hy4GgufQ6kRow w;
  const device uint16_t* q1_16 =
      reinterpret_cast<const device uint16_t*>(blk + 64 * ip + l0);
  const device uint16_t* q2_16 = q1_16 + 16;
  const device uint16_t* qh_16 =
      reinterpret_cast<const device uint16_t*>(blk + 128 + 32 * ip + l0);
  const device uint16_t* sc16 =
      reinterpret_cast<const device uint16_t*>(blk + 192 + (is & ~1));
  const uint16_t sc_shift = uint16_t((is & 1) * 8);
  w.q1[0] = q1_16[0];
  w.q1[1] = q1_16[1];
  w.q2[0] = q2_16[0];
  w.q2[1] = q2_16[1];
  w.qh[0] = qh_16[0];
  w.qh[1] = qh_16[1];
  w.sc[0] = int8_t((sc16[0] >> sc_shift) & 0xFFu);
  w.sc[1] = int8_t((sc16[1] >> sc_shift) & 0xFFu);
  w.sc[2] = int8_t((sc16[2] >> sc_shift) & 0xFFu);
  w.sc[3] = int8_t((sc16[3] >> sc_shift) & 0xFFu);
  w.d = *reinterpret_cast<const device half*>(blk + 208);
  return w;
}

inline float hy4_gguf_q6k_dot(
    thread const Hy4GgufQ6kRow& w,
    float4 y0,
    float4 y1,
    float4 y2,
    float4 y3,
    float4 sumy) {
  float4 s = float4(0.0f);
#pragma unroll
  for (short p = 0; p < 2; ++p) {
    const uint16_t w1 = w.q1[p];
    const uint16_t w2 = w.q2[p];
    const uint16_t wh = w.qh[p];

    const uint b1_0 = uint(w1 & 0xFFu);
    const uint b2_0 = uint(w2 & 0xFFu);
    const uint bh_0 = uint(wh & 0xFFu);
    s[0] += y0[2 * p + 0] * float((b1_0 & 0x0Fu) | ((bh_0 & 0x03u) << 4));
    s[1] += y1[2 * p + 0] * float((b2_0 & 0x0Fu) | ((bh_0 & 0x0Cu) << 2));
    s[2] += y2[2 * p + 0] * float((b1_0 >> 4) | (bh_0 & 0x30u));
    s[3] += y3[2 * p + 0] * float((b2_0 >> 4) | ((bh_0 & 0xC0u) >> 2));

    const uint b1_1 = uint(w1 >> 8);
    const uint b2_1 = uint(w2 >> 8);
    const uint bh_1 = uint(wh >> 8);
    s[0] += y0[2 * p + 1] * float((b1_1 & 0x0Fu) | ((bh_1 & 0x03u) << 4));
    s[1] += y1[2 * p + 1] * float((b2_1 & 0x0Fu) | ((bh_1 & 0x0Cu) << 2));
    s[2] += y2[2 * p + 1] * float((b1_1 >> 4) | (bh_1 & 0x30u));
    s[3] += y3[2 * p + 1] * float((b2_1 >> 4) | ((bh_1 & 0xC0u) >> 2));
  }
  s = metal::fma(sumy, float4(-32.0f), s);
  return float(w.d) * (
      s[0] * float(w.sc[0]) + s[1] * float(w.sc[1]) +
      s[2] * float(w.sc[2]) + s[3] * float(w.sc[3]));
}

// 6-bit integers [0..63] are exact in FP16; unpacking once per ib outside `for m`
// avoids repeating Q6_K bit reassembly across matched rows while keeping 8 regs/row.
struct Hy4GgufQ6kUnpacked {
  half4 q0;
  half4 q1;
  half4 q2;
  half4 q3;
  half4 sc;
  half d;
};

inline Hy4GgufQ6kUnpacked hy4_gguf_q6k_unpack(thread const Hy4GgufQ6kRow& w) {
  Hy4GgufQ6kUnpacked u;
  u.d = w.d;
  u.sc = half4(half(w.sc[0]), half(w.sc[1]), half(w.sc[2]), half(w.sc[3]));
#pragma unroll
  for (short p = 0; p < 2; ++p) {
    const uint16_t w1 = w.q1[p];
    const uint16_t w2 = w.q2[p];
    const uint16_t wh = w.qh[p];

    const uint b1_0 = uint(w1 & 0xFFu);
    const uint b2_0 = uint(w2 & 0xFFu);
    const uint bh_0 = uint(wh & 0xFFu);
    u.q0[2 * p + 0] = half((b1_0 & 0x0Fu) | ((bh_0 & 0x03u) << 4));
    u.q1[2 * p + 0] = half((b2_0 & 0x0Fu) | ((bh_0 & 0x0Cu) << 2));
    u.q2[2 * p + 0] = half((b1_0 >> 4) | (bh_0 & 0x30u));
    u.q3[2 * p + 0] = half((b2_0 >> 4) | ((bh_0 & 0xC0u) >> 2));

    const uint b1_1 = uint(w1 >> 8);
    const uint b2_1 = uint(w2 >> 8);
    const uint bh_1 = uint(wh >> 8);
    u.q0[2 * p + 1] = half((b1_1 & 0x0Fu) | ((bh_1 & 0x03u) << 4));
    u.q1[2 * p + 1] = half((b2_1 & 0x0Fu) | ((bh_1 & 0x0Cu) << 2));
    u.q2[2 * p + 1] = half((b1_1 >> 4) | (bh_1 & 0x30u));
    u.q3[2 * p + 1] = half((b2_1 >> 4) | ((bh_1 & 0xC0u) >> 2));
  }
  return u;
}

inline float hy4_gguf_q6k_dot_unpacked(
    thread const Hy4GgufQ6kUnpacked& u,
    float4 y0,
    float4 y1,
    float4 y2,
    float4 y3,
    float4 sumy) {
  float4 s = float4(0.0f);
#pragma unroll
  for (short p = 0; p < 2; ++p) {
    s[0] += y0[2 * p + 0] * float(u.q0[2 * p + 0]);
    s[1] += y1[2 * p + 0] * float(u.q1[2 * p + 0]);
    s[2] += y2[2 * p + 0] * float(u.q2[2 * p + 0]);
    s[3] += y3[2 * p + 0] * float(u.q3[2 * p + 0]);
    s[0] += y0[2 * p + 1] * float(u.q0[2 * p + 1]);
    s[1] += y1[2 * p + 1] * float(u.q1[2 * p + 1]);
    s[2] += y2[2 * p + 1] * float(u.q2[2 * p + 1]);
    s[3] += y3[2 * p + 1] * float(u.q3[2 * p + 1]);
  }
  s = metal::fma(sumy, float4(-32.0f), s);
  return float(u.d) * (
      s[0] * float(u.sc[0]) + s[1] * float(u.sc[1]) +
      s[2] * float(u.sc[2]) + s[3] * float(u.sc[3]));
}

template <typename SlotsPtr, typename ParamsPtr>
inline void hy4_gguf_dedup_csr_impl(
    SlotsPtr slots,
    ParamsPtr params,
    device uint* uniq_meta,
    device uint* sorted_assigns,
    threadgroup atomic_uint* tg_counts,
    threadgroup uint* tg_offsets,
    threadgroup uint* sg_c,
    threadgroup uint* sg_u,
    uint tid,
    uint sg,
    uint lane) {
  const uint N = params[0];
  const uint TOP = params[1];
  const uint E = params[2];
  const uint B = E + 1u;

  for (uint b = tid; b < B; b += 256u) {
    atomic_store_explicit(&tg_counts[b], 0u, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint i = tid; i < N; i += 256u) {
    const uint e = slots[i];
    const uint b = (e < E) ? e : E;
    atomic_fetch_add_explicit(&tg_counts[b], 1u, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  device uint4* meta4 = reinterpret_cast<device uint4*>(uniq_meta);
  uint carry_c = 0u;
  uint carry_u = 0u;
  for (uint base = 0u; base < B; base += 256u) {
    const uint b = base + tid;
    const uint c = (b < B)
        ? atomic_load_explicit(&tg_counts[b], memory_order_relaxed)
        : 0u;
    const uint u = (c > 0u) ? 1u : 0u;

    const uint ex_c = simd_prefix_exclusive_sum(c);
    const uint tot_c = simd_sum(c);
    const uint ex_u = simd_prefix_exclusive_sum(u);
    const uint tot_u = simd_sum(u);
    if (lane == 0u) {
      sg_c[sg] = tot_c;
      sg_u[sg] = tot_u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint sg_ex_c = 0u;
    uint sg_ex_u = 0u;
    for (uint s = 0u; s < sg; ++s) {
      sg_ex_c += sg_c[s];
      sg_ex_u += sg_u[s];
    }
    uint chunk_c = sg_ex_c;
    uint chunk_u = sg_ex_u;
    for (uint s = sg; s < 8u; ++s) {
      chunk_c += sg_c[s];
      chunk_u += sg_u[s];
    }

    if (b < B) {
      const uint off = carry_c + sg_ex_c + ex_c;
      tg_offsets[b] = off;
      if (c > 0u) {
        const uint uid = carry_u + sg_ex_u + ex_u;
        meta4[1u + uid] = uint4(b, off, c, 0u);
      }
    }
    carry_c += chunk_c;
    carry_u += chunk_u;
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (tid == 0u) {
    meta4[0] = uint4(carry_u, 0u, 0u, 0u);
  }

  for (uint b = tid; b < B; b += 256u) {
    atomic_store_explicit(&tg_counts[b], tg_offsets[b], memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint i = tid; i < N; i += 256u) {
    const uint e = slots[i];
    const uint b = (e < E) ? e : E;
    const uint pos =
        atomic_fetch_add_explicit(&tg_counts[b], 1u, memory_order_relaxed);
    const uint rid = i / TOP;
    sorted_assigns[pos] = (rid << 16) | (i & 0xFFFFu);
  }
}

template <
    bool FAST,
    bool DEDUP,
    int TILE_M,
    int NSG,
    int RPS,
    typename RowIdsPtr,
    typename SlotsPtr,
    typename SortedAssignsPtr>
inline void hy4_gguf_gate_up_swiglu_impl(
    const device float* x,
    RowIdsPtr row_ids,
    SlotsPtr slots,
    const device uint* uniq_meta,
    SortedAssignsPtr sorted_assigns,
    const device uint8_t* gate_buf,
    uint64_t gate_off,
    const device uint8_t* up_buf,
    uint64_t up_off,
    float lim,
    device float* out,
    int ROWS,
    int N_ASSIGN,
    int K,
    size_t x_row_stride,
    int M,
    int S,
    uint tg_z,
    uint grid_z,
    uint tile,
    uint simd,
    uint lane) {
  const int first = int(tile) * (NSG * RPS) + int(simd) * RPS;
  if (first >= M) return;

  const int nb = K / 256;
  const size_t row_bytes = size_t(nb) * 144u;
  const short ix = short(lane >> 4);
  const short it = short(lane & 15u);
  const short iq = it >> 3;
  const short ir = it & 7;
  const size_t y_lane_off = size_t(64 * iq + 4 * ir);

  if constexpr (DEDUP) {
    const device uint4* meta4 = reinterpret_cast<const device uint4*>(uniq_meta);
    const uint n_uniq = meta4[0].x;
    for (uint u = tg_z; u < n_uniq; u += grid_z) {
      const uint4 ent = meta4[1u + u];
      const uint slot = ent.x;
      const uint begin = ent.y;
      const uint cnt = ent.z;

      if (slot >= uint(S)) {
        if (lane == 0u) {
          for (uint m = 0u; m < cnt; ++m) {
            const uint dst_a = sorted_assigns[begin + m] & 0xFFFFu;
#pragma unroll
            for (int r = 0; r < RPS; ++r) {
              if (FAST || first + r < M) {
                out[size_t(dst_a) * size_t(M) + size_t(first + r)] = 0.0f;
              }
            }
          }
        }
        continue;
      }

      const size_t base_off = (size_t(slot) * size_t(M) + size_t(first)) * row_bytes;
      const device uint8_t* g_base = gate_buf + size_t(gate_off) + base_off;
      const device uint8_t* u_base = up_buf + size_t(up_off) + base_off;

      if (cnt == 1u) {
        const uint packed = sorted_assigns[begin];
        const uint dst_a = packed & 0xFFFFu;
        const uint rid = packed >> 16;
        float g[RPS];
        float u_acc[RPS];
#pragma unroll
        for (int r = 0; r < RPS; ++r) {
          g[r] = 0.0f;
          u_acc[r] = 0.0f;
        }

        if (rid < uint(ROWS)) {
          const device float* x_row = x + size_t(rid) * x_row_stride + y_lane_off;
          for (int ib = int(ix); ib < nb; ib += 2) {
            const device float* y4 = x_row + size_t(ib) * 256u;
            const float4 v0 = *reinterpret_cast<const device float4*>(y4 + 0);
            const float4 v1 = *reinterpret_cast<const device float4*>(y4 + 32);
            const float4 v2 = *reinterpret_cast<const device float4*>(y4 + 128);
            const float4 v3 = *reinterpret_cast<const device float4*>(y4 + 160);
            const float4 sumy = float4(
                v0[0] + v0[1] + v0[2] + v0[3],
                v1[0] + v1[1] + v1[2] + v1[3],
                v2[0] + v2[1] + v2[2] + v2[3],
                v3[0] + v3[1] + v3[2] + v3[3]);
            const size_t blk_off = size_t(ib) * 144u;
#pragma unroll
            for (int r = 0; r < RPS; r += 2) {
              Hy4GgufQ4kRow gw0, uw0, gw1, uw1;
              if (FAST || first + r < M) {
                gw0 = hy4_gguf_q4k_load(g_base + size_t(r) * row_bytes + blk_off, iq, ir);
                uw0 = hy4_gguf_q4k_load(u_base + size_t(r) * row_bytes + blk_off, iq, ir);
              }
              if (FAST || first + r + 1 < M) {
                gw1 = hy4_gguf_q4k_load(g_base + size_t(r + 1) * row_bytes + blk_off, iq, ir);
                uw1 = hy4_gguf_q4k_load(u_base + size_t(r + 1) * row_bytes + blk_off, iq, ir);
              }
              if (FAST || first + r < M) {
                g[r] += hy4_gguf_q4k_dot(gw0, v0, v1, v2, v3, sumy);
                u_acc[r] += hy4_gguf_q4k_dot(uw0, v0, v1, v2, v3, sumy);
              }
              if (FAST || first + r + 1 < M) {
                g[r + 1] += hy4_gguf_q4k_dot(gw1, v0, v1, v2, v3, sumy);
                u_acc[r + 1] += hy4_gguf_q4k_dot(uw1, v0, v1, v2, v3, sumy);
              }
            }
          }
        }

#pragma unroll
        for (int r = 0; r < RPS; ++r) {
          if (FAST || first + r < M) {
            float gv = simd_sum(g[r]);
            float uv = simd_sum(u_acc[r]);
            if (lane == 0u) {
              // Asymmetric clamp: never lower-clamp gate.
              if (lim > 0.0f) {
                gv = metal::min(gv, lim);
                uv = metal::clamp(uv, -lim, lim);
              }
              const float sig = 1.0f / (1.0f + metal::exp(-gv));
              out[size_t(dst_a) * size_t(M) + size_t(first + r)] = (sig * gv) * uv;
            }
          }
        }
        continue;
      }

      // 1-row pass with TILE_M=8 register tile keeps live state <= 56 regs (zero spill);
      // gw and uw load strictly once per ib outside `for m` (or L1-hit for cnt > TILE_M).
      for (int r = 0; r < RPS; ++r) {
        if (!FAST && first + r >= M) break;
        const device uint8_t* gr = g_base + size_t(r) * row_bytes;
        const device uint8_t* ur = u_base + size_t(r) * row_bytes;
        for (uint m0 = 0u; m0 < cnt; m0 += uint(TILE_M)) {
          const uint m_cnt = metal::min(uint(TILE_M), cnt - m0);
          float g[TILE_M];
          float u_acc[TILE_M];
#pragma unroll
          for (int m = 0; m < TILE_M; ++m) {
            g[m] = 0.0f;
            u_acc[m] = 0.0f;
          }
          for (int ib = int(ix); ib < nb; ib += 2) {
            const size_t blk_off = size_t(ib) * 144u;
            const size_t x_ib_off = size_t(ib) * 256u + y_lane_off;
            const Hy4GgufQ4kRow gw = hy4_gguf_q4k_load(gr + blk_off, iq, ir);
            const Hy4GgufQ4kRow uw = hy4_gguf_q4k_load(ur + blk_off, iq, ir);
#pragma unroll
            for (int m = 0; m < TILE_M; ++m) {
              if (uint(m) < m_cnt) {
                const uint rid = sorted_assigns[begin + m0 + uint(m)] >> 16;
                if (rid < uint(ROWS)) {
                  const device float* y4 = x + size_t(rid) * x_row_stride + x_ib_off;
                  const float4 v0 = *reinterpret_cast<const device float4*>(y4 + 0);
                  const float4 v1 = *reinterpret_cast<const device float4*>(y4 + 32);
                  const float4 v2 = *reinterpret_cast<const device float4*>(y4 + 128);
                  const float4 v3 = *reinterpret_cast<const device float4*>(y4 + 160);
                  const float4 sumy = float4(
                      v0[0] + v0[1] + v0[2] + v0[3],
                      v1[0] + v1[1] + v1[2] + v1[3],
                      v2[0] + v2[1] + v2[2] + v2[3],
                      v3[0] + v3[1] + v3[2] + v3[3]);
                  g[m] += hy4_gguf_q4k_dot(gw, v0, v1, v2, v3, sumy);
                  u_acc[m] += hy4_gguf_q4k_dot(uw, v0, v1, v2, v3, sumy);
                }
              }
            }
          }
#pragma unroll
          for (int m = 0; m < TILE_M; ++m) {
            if (uint(m) < m_cnt) {
              const uint dst_a = sorted_assigns[begin + m0 + uint(m)] & 0xFFFFu;
              float gv = simd_sum(g[m]);
              float uv = simd_sum(u_acc[m]);
              if (lane == 0u) {
                // Asymmetric clamp: never lower-clamp gate.
                if (lim > 0.0f) {
                  gv = metal::min(gv, lim);
                  uv = metal::clamp(uv, -lim, lim);
                }
                const float sig = 1.0f / (1.0f + metal::exp(-gv));
                out[size_t(dst_a) * size_t(M) + size_t(first + r)] = (sig * gv) * uv;
              }
            }
          }
        }
      }
    }
    return;
  }

  const uint assign = tg_z;
  if (assign >= uint(N_ASSIGN)) return;
  const uint slot = slots[assign];
  const uint row_id = row_ids[assign];
  float g[RPS];
  float u[RPS];
#pragma unroll
  for (int r = 0; r < RPS; ++r) {
    g[r] = 0.0f;
    u[r] = 0.0f;
  }

  if (slot < uint(S) && row_id < uint(ROWS)) {
    const size_t base_off = (size_t(slot) * size_t(M) + size_t(first)) * row_bytes;
    const device uint8_t* g_base = gate_buf + size_t(gate_off) + base_off;
    const device uint8_t* u_base = up_buf + size_t(up_off) + base_off;
    const device float* x_row = x + size_t(row_id) * x_row_stride + y_lane_off;

    for (int ib = int(ix); ib < nb; ib += 2) {
      const device float* y4 = x_row + size_t(ib) * 256u;
      const float4 v0 = *reinterpret_cast<const device float4*>(y4 + 0);
      const float4 v1 = *reinterpret_cast<const device float4*>(y4 + 32);
      const float4 v2 = *reinterpret_cast<const device float4*>(y4 + 128);
      const float4 v3 = *reinterpret_cast<const device float4*>(y4 + 160);
      const float4 sumy = float4(
          v0[0] + v0[1] + v0[2] + v0[3],
          v1[0] + v1[1] + v1[2] + v1[3],
          v2[0] + v2[1] + v2[2] + v2[3],
          v3[0] + v3[1] + v3[2] + v3[3]);
      const size_t blk_off = size_t(ib) * 144u;
#pragma unroll
      for (int r = 0; r < RPS; r += 2) {
        Hy4GgufQ4kRow gw0, uw0, gw1, uw1;
        if (FAST || first + r < M) {
          gw0 = hy4_gguf_q4k_load(g_base + size_t(r) * row_bytes + blk_off, iq, ir);
          uw0 = hy4_gguf_q4k_load(u_base + size_t(r) * row_bytes + blk_off, iq, ir);
        }
        if (FAST || first + r + 1 < M) {
          gw1 = hy4_gguf_q4k_load(g_base + size_t(r + 1) * row_bytes + blk_off, iq, ir);
          uw1 = hy4_gguf_q4k_load(u_base + size_t(r + 1) * row_bytes + blk_off, iq, ir);
        }
        if (FAST || first + r < M) {
          g[r] += hy4_gguf_q4k_dot(gw0, v0, v1, v2, v3, sumy);
          u[r] += hy4_gguf_q4k_dot(uw0, v0, v1, v2, v3, sumy);
        }
        if (FAST || first + r + 1 < M) {
          g[r + 1] += hy4_gguf_q4k_dot(gw1, v0, v1, v2, v3, sumy);
          u[r + 1] += hy4_gguf_q4k_dot(uw1, v0, v1, v2, v3, sumy);
        }
      }
    }
  }

#pragma unroll
  for (int r = 0; r < RPS; ++r) {
    if (FAST || first + r < M) {
      float gv = simd_sum(g[r]);
      float uv = simd_sum(u[r]);
      if (lane == 0) {
        // Asymmetric clamp: never lower-clamp gate.
        if (lim > 0.0f) {
          gv = metal::min(gv, lim);
          uv = metal::clamp(uv, -lim, lim);
        }
        const float sig = 1.0f / (1.0f + metal::exp(-gv));
        out[size_t(assign) * size_t(M) + size_t(first + r)] = (sig * gv) * uv;
      }
    }
  }
}

template <
    int BITS,
    bool FAST,
    bool DEDUP,
    int TILE_M,
    int NSG,
    int RPS,
    typename SlotsPtr,
    typename WeightsPtr,
    typename SortedAssignsPtr>
inline void hy4_gguf_down_proj_impl(
    const device float* hidden,
    SlotsPtr slots,
    WeightsPtr weights,
    const device uint* uniq_meta,
    SortedAssignsPtr sorted_assigns,
    const device uint8_t* down_buf,
    uint64_t down_off,
    device float* partial,
    int N_ASSIGN,
    int M,
    int H,
    int S,
    uint tg_z,
    uint grid_z,
    uint tile,
    uint simd,
    uint lane) {
  const int first = int(tile) * (NSG * RPS) + int(simd) * RPS;
  if (first >= H) return;

  const int nb = M / 256;
  constexpr size_t BLK_BYTES = (BITS == 6) ? 210u : 144u;
  const size_t row_bytes = size_t(nb) * BLK_BYTES;

  if constexpr (DEDUP) {
    const device uint4* meta4 = reinterpret_cast<const device uint4*>(uniq_meta);
    const uint n_uniq = meta4[0].x;
    for (uint u = tg_z; u < n_uniq; u += grid_z) {
      const uint4 ent = meta4[1u + u];
      const uint slot = ent.x;
      const uint begin = ent.y;
      const uint cnt = ent.z;

      if (slot >= uint(S)) {
        if (lane == 0u) {
          for (uint m = 0u; m < cnt; ++m) {
            const uint dst_a = sorted_assigns[begin + m] & 0xFFFFu;
#pragma unroll
            for (int r = 0; r < RPS; ++r) {
              if (FAST || first + r < H) {
                partial[size_t(dst_a) * size_t(H) + size_t(first + r)] = 0.0f;
              }
            }
          }
        }
        continue;
      }

      const device uint8_t* d_base =
          down_buf + size_t(down_off) +
          (size_t(slot) * size_t(H) + size_t(first)) * row_bytes;

      if (cnt == 1u) {
        const uint a0 = sorted_assigns[begin] & 0xFFFFu;
        const device float* h_row = hidden + size_t(a0) * size_t(M);
        float acc[RPS];
#pragma unroll
        for (int r = 0; r < RPS; ++r) {
          acc[r] = 0.0f;
        }
        if constexpr (BITS == 4) {
          const short ix = short(lane >> 4);
          const short it = short(lane & 15u);
          const short iq = it >> 3;
          const short ir = it & 7;
          const device float* x_lane = h_row + size_t(64 * iq + 4 * ir);
          for (int ib = int(ix); ib < nb; ib += 2) {
            const device float* y4 = x_lane + size_t(ib) * 256u;
            const float4 v0 = *reinterpret_cast<const device float4*>(y4 + 0);
            const float4 v1 = *reinterpret_cast<const device float4*>(y4 + 32);
            const float4 v2 = *reinterpret_cast<const device float4*>(y4 + 128);
            const float4 v3 = *reinterpret_cast<const device float4*>(y4 + 160);
            const float4 sumy = float4(
                v0[0] + v0[1] + v0[2] + v0[3],
                v1[0] + v1[1] + v1[2] + v1[3],
                v2[0] + v2[1] + v2[2] + v2[3],
                v3[0] + v3[1] + v3[2] + v3[3]);
            const size_t blk_off = size_t(ib) * 144u;
#pragma unroll
            for (int r = 0; r < RPS; r += 2) {
              Hy4GgufQ4kRow dw0, dw1;
              if (FAST || first + r < H) {
                dw0 = hy4_gguf_q4k_load(d_base + size_t(r) * row_bytes + blk_off, iq, ir);
              }
              if (FAST || first + r + 1 < H) {
                dw1 = hy4_gguf_q4k_load(d_base + size_t(r + 1) * row_bytes + blk_off, iq, ir);
              }
              if (FAST || first + r < H) {
                acc[r] += hy4_gguf_q4k_dot(dw0, v0, v1, v2, v3, sumy);
              }
              if (FAST || first + r + 1 < H) {
                acc[r + 1] += hy4_gguf_q4k_dot(dw1, v0, v1, v2, v3, sumy);
              }
            }
          }
        } else {
          const short ix = short(lane >> 4);
          const short tid_l = short(lane & 15u);
          const short ip = tid_l >> 3;
          const short il = tid_l & 7;
          const short l0 = 4 * il;
          const short is = 8 * ip + (l0 >> 4);
          const device float* x_lane = h_row + size_t(128 * ip + l0);
          for (int ib = int(ix); ib < nb; ib += 2) {
            const device float* y = x_lane + size_t(ib) * 256u;
            const float4 y0 = *reinterpret_cast<const device float4*>(y + 0);
            const float4 y1 = *reinterpret_cast<const device float4*>(y + 32);
            const float4 y2 = *reinterpret_cast<const device float4*>(y + 64);
            const float4 y3 = *reinterpret_cast<const device float4*>(y + 96);
            const float4 sumy = float4(
                y0[0] + y0[1] + y0[2] + y0[3],
                y1[0] + y1[1] + y1[2] + y1[3],
                y2[0] + y2[1] + y2[2] + y2[3],
                y3[0] + y3[1] + y3[2] + y3[3]);
            const size_t blk_off = size_t(ib) * 210u;
#pragma unroll
            for (int r = 0; r < RPS; r += 2) {
              Hy4GgufQ6kRow dw0, dw1;
              if (FAST || first + r < H) {
                dw0 = hy4_gguf_q6k_load(d_base + size_t(r) * row_bytes + blk_off, ip, l0, is);
              }
              if (FAST || first + r + 1 < H) {
                dw1 = hy4_gguf_q6k_load(d_base + size_t(r + 1) * row_bytes + blk_off, ip, l0, is);
              }
              if (FAST || first + r < H) {
                acc[r] += hy4_gguf_q6k_dot(dw0, y0, y1, y2, y3, sumy);
              }
              if (FAST || first + r + 1 < H) {
                acc[r + 1] += hy4_gguf_q6k_dot(dw1, y0, y1, y2, y3, sumy);
              }
            }
          }
        }
        const float weight = weights[a0];
#pragma unroll
        for (int r = 0; r < RPS; ++r) {
          if (FAST || first + r < H) {
            const float val = simd_sum(acc[r]);
            if (lane == 0u) {
              partial[size_t(a0) * size_t(H) + size_t(first + r)] = val * weight;
            }
          }
        }
        continue;
      }

      // Spill-free 2-row half-pass with TILE_M=8 register tile: loads & unpacks dw0,dw1
      // strictly once per ib outside `for m` and shares hidden[a_m]+sumy across both rows.
      for (int h0 = 0; h0 < RPS; h0 += 2) {
        if (!FAST && first + h0 >= H) break;
        const device uint8_t* dh = d_base + size_t(h0) * row_bytes;
        for (uint m0 = 0u; m0 < cnt; m0 += uint(TILE_M)) {
          const uint m_cnt = metal::min(uint(TILE_M), cnt - m0);
          float acc[TILE_M][2];
#pragma unroll
          for (int m = 0; m < TILE_M; ++m) {
            acc[m][0] = 0.0f;
            acc[m][1] = 0.0f;
          }
          if constexpr (BITS == 4) {
            const short ix = short(lane >> 4);
            const short it = short(lane & 15u);
            const short iq = it >> 3;
            const short ir = it & 7;
            const size_t x_lane_off = size_t(64 * iq + 4 * ir);
            for (int ib = int(ix); ib < nb; ib += 2) {
              const size_t blk_off = size_t(ib) * 144u;
              const size_t y_ib_off = size_t(ib) * 256u + x_lane_off;
              Hy4GgufQ4kRow dw0, dw1;
              if (FAST || first + h0 < H) {
                dw0 = hy4_gguf_q4k_load(dh + blk_off, iq, ir);
              }
              if (FAST || first + h0 + 1 < H) {
                dw1 = hy4_gguf_q4k_load(dh + row_bytes + blk_off, iq, ir);
              }
#pragma unroll
              for (int m = 0; m < TILE_M; ++m) {
                if (uint(m) < m_cnt) {
                  const uint a_m = sorted_assigns[begin + m0 + uint(m)] & 0xFFFFu;
                  const device float* y4 = hidden + size_t(a_m) * size_t(M) + y_ib_off;
                  const float4 v0 = *reinterpret_cast<const device float4*>(y4 + 0);
                  const float4 v1 = *reinterpret_cast<const device float4*>(y4 + 32);
                  const float4 v2 = *reinterpret_cast<const device float4*>(y4 + 128);
                  const float4 v3 = *reinterpret_cast<const device float4*>(y4 + 160);
                  const float4 sumy = float4(
                      v0[0] + v0[1] + v0[2] + v0[3],
                      v1[0] + v1[1] + v1[2] + v1[3],
                      v2[0] + v2[1] + v2[2] + v2[3],
                      v3[0] + v3[1] + v3[2] + v3[3]);
                  if (FAST || first + h0 < H) {
                    acc[m][0] += hy4_gguf_q4k_dot(dw0, v0, v1, v2, v3, sumy);
                  }
                  if (FAST || first + h0 + 1 < H) {
                    acc[m][1] += hy4_gguf_q4k_dot(dw1, v0, v1, v2, v3, sumy);
                  }
                }
              }
            }
          } else {
            const short ix = short(lane >> 4);
            const short tid_l = short(lane & 15u);
            const short ip = tid_l >> 3;
            const short il = tid_l & 7;
            const short l0 = 4 * il;
            const short is = 8 * ip + (l0 >> 4);
            const size_t x_lane_off = size_t(128 * ip + l0);
            for (int ib = int(ix); ib < nb; ib += 2) {
              const size_t blk_off = size_t(ib) * 210u;
              const size_t y_ib_off = size_t(ib) * 256u + x_lane_off;
              Hy4GgufQ6kRow dw0, dw1;
              if (FAST || first + h0 < H) {
                dw0 = hy4_gguf_q6k_load(dh + blk_off, ip, l0, is);
              }
              if (FAST || first + h0 + 1 < H) {
                dw1 = hy4_gguf_q6k_load(dh + row_bytes + blk_off, ip, l0, is);
              }
              Hy4GgufQ6kUnpacked u0, u1;
              if (FAST || first + h0 < H) {
                u0 = hy4_gguf_q6k_unpack(dw0);
              }
              if (FAST || first + h0 + 1 < H) {
                u1 = hy4_gguf_q6k_unpack(dw1);
              }
#pragma unroll
              for (int m = 0; m < TILE_M; ++m) {
                if (uint(m) < m_cnt) {
                  const uint a_m = sorted_assigns[begin + m0 + uint(m)] & 0xFFFFu;
                  const device float* y = hidden + size_t(a_m) * size_t(M) + y_ib_off;
                  const float4 y0 = *reinterpret_cast<const device float4*>(y + 0);
                  const float4 y1 = *reinterpret_cast<const device float4*>(y + 32);
                  const float4 y2 = *reinterpret_cast<const device float4*>(y + 64);
                  const float4 y3 = *reinterpret_cast<const device float4*>(y + 96);
                  const float4 sumy = float4(
                      y0[0] + y0[1] + y0[2] + y0[3],
                      y1[0] + y1[1] + y1[2] + y1[3],
                      y2[0] + y2[1] + y2[2] + y2[3],
                      y3[0] + y3[1] + y3[2] + y3[3]);
                  if (FAST || first + h0 < H) {
                    acc[m][0] += hy4_gguf_q6k_dot_unpacked(u0, y0, y1, y2, y3, sumy);
                  }
                  if (FAST || first + h0 + 1 < H) {
                    acc[m][1] += hy4_gguf_q6k_dot_unpacked(u1, y0, y1, y2, y3, sumy);
                  }
                }
              }
            }
          }
#pragma unroll
          for (int m = 0; m < TILE_M; ++m) {
            if (uint(m) < m_cnt) {
              const uint dst_a = sorted_assigns[begin + m0 + uint(m)] & 0xFFFFu;
              const float weight = weights[dst_a];
#pragma unroll
              for (int r = 0; r < 2; ++r) {
                if (FAST || first + h0 + r < H) {
                  const float val = simd_sum(acc[m][r]);
                  if (lane == 0u) {
                    partial[size_t(dst_a) * size_t(H) + size_t(first + h0 + r)] = val * weight;
                  }
                }
              }
            }
          }
        }
      }
    }
    return;
  }

  const uint assign = tg_z;
  if (assign >= uint(N_ASSIGN)) return;
  const uint slot = slots[assign];
  float acc[RPS];
#pragma unroll
  for (int r = 0; r < RPS; ++r) {
    acc[r] = 0.0f;
  }

  if (slot < uint(S)) {
    const device uint8_t* d_base =
        down_buf + size_t(down_off) +
        (size_t(slot) * size_t(H) + size_t(first)) * row_bytes;
    const device float* h_row = hidden + size_t(assign) * size_t(M);

    if constexpr (BITS == 4) {
      const short ix = short(lane >> 4);
      const short it = short(lane & 15u);
      const short iq = it >> 3;
      const short ir = it & 7;
      const device float* x_lane = h_row + size_t(64 * iq + 4 * ir);
      for (int ib = int(ix); ib < nb; ib += 2) {
        const device float* y4 = x_lane + size_t(ib) * 256u;
        const float4 v0 = *reinterpret_cast<const device float4*>(y4 + 0);
        const float4 v1 = *reinterpret_cast<const device float4*>(y4 + 32);
        const float4 v2 = *reinterpret_cast<const device float4*>(y4 + 128);
        const float4 v3 = *reinterpret_cast<const device float4*>(y4 + 160);
        const float4 sumy = float4(
            v0[0] + v0[1] + v0[2] + v0[3],
            v1[0] + v1[1] + v1[2] + v1[3],
            v2[0] + v2[1] + v2[2] + v2[3],
            v3[0] + v3[1] + v3[2] + v3[3]);
        const size_t blk_off = size_t(ib) * 144u;
#pragma unroll
        for (int r = 0; r < RPS; r += 2) {
          Hy4GgufQ4kRow dw0, dw1;
          if (FAST || first + r < H) {
            dw0 = hy4_gguf_q4k_load(d_base + size_t(r) * row_bytes + blk_off, iq, ir);
          }
          if (FAST || first + r + 1 < H) {
            dw1 = hy4_gguf_q4k_load(d_base + size_t(r + 1) * row_bytes + blk_off, iq, ir);
          }
          if (FAST || first + r < H) {
            acc[r] += hy4_gguf_q4k_dot(dw0, v0, v1, v2, v3, sumy);
          }
          if (FAST || first + r + 1 < H) {
            acc[r + 1] += hy4_gguf_q4k_dot(dw1, v0, v1, v2, v3, sumy);
          }
        }
      }
    } else {
      const short ix = short(lane >> 4);
      const short tid_l = short(lane & 15u);
      const short ip = tid_l >> 3;
      const short il = tid_l & 7;
      const short l0 = 4 * il;
      const short is = 8 * ip + (l0 >> 4);
      const device float* x_lane = h_row + size_t(128 * ip + l0);
      for (int ib = int(ix); ib < nb; ib += 2) {
        const device float* y = x_lane + size_t(ib) * 256u;
        const float4 y0 = *reinterpret_cast<const device float4*>(y + 0);
        const float4 y1 = *reinterpret_cast<const device float4*>(y + 32);
        const float4 y2 = *reinterpret_cast<const device float4*>(y + 64);
        const float4 y3 = *reinterpret_cast<const device float4*>(y + 96);
        const float4 sumy = float4(
            y0[0] + y0[1] + y0[2] + y0[3],
            y1[0] + y1[1] + y1[2] + y1[3],
            y2[0] + y2[1] + y2[2] + y2[3],
            y3[0] + y3[1] + y3[2] + y3[3]);
        const size_t blk_off = size_t(ib) * 210u;
#pragma unroll
        for (int r = 0; r < RPS; r += 2) {
          Hy4GgufQ6kRow dw0, dw1;
          if (FAST || first + r < H) {
            dw0 = hy4_gguf_q6k_load(d_base + size_t(r) * row_bytes + blk_off, ip, l0, is);
          }
          if (FAST || first + r + 1 < H) {
            dw1 = hy4_gguf_q6k_load(d_base + size_t(r + 1) * row_bytes + blk_off, ip, l0, is);
          }
          if (FAST || first + r < H) {
            acc[r] += hy4_gguf_q6k_dot(dw0, y0, y1, y2, y3, sumy);
          }
          if (FAST || first + r + 1 < H) {
            acc[r + 1] += hy4_gguf_q6k_dot(dw1, y0, y1, y2, y3, sumy);
          }
        }
      }
    }
  }

  const float weight = weights[assign];
#pragma unroll
  for (int r = 0; r < RPS; ++r) {
    if (FAST || first + r < H) {
      const float val = simd_sum(acc[r]);
      if (lane == 0u) {
        partial[size_t(assign) * size_t(H) + size_t(first + r)] = val * weight;
      }
    }
  }
}

template <int TOP, bool VEC4>
inline void hy4_gguf_down_reduce_impl(
    const device float* partial,
    device float* out,
    int ROWS,
    int H,
    uint col,
    uint row) {
  constexpr int LANES = (TOP < 8) ? TOP : 8;
  if (row >= uint(ROWS)) return;
  if constexpr (VEC4) {
    const uint h4 = uint(H >> 2);
    if (col >= h4) return;
    const device float4* p4 = reinterpret_cast<const device float4*>(partial);
    device float4* o4 = reinterpret_cast<device float4*>(out);
    const size_t row_base = size_t(row) * size_t(TOP);
    float4 totals[8];
#pragma unroll
    for (int i = 0; i < LANES; ++i) {
      totals[i] = float4(0.0f);
    }
    for (int slot_idx = 0; slot_idx < TOP; ++slot_idx) {
      totals[slot_idx % 8] += p4[(row_base + size_t(slot_idx)) * size_t(h4) + size_t(col)];
    }
    float4 total = totals[0];
#pragma unroll
    for (int i = 1; i < LANES; ++i) {
      total += totals[i];
    }
    o4[size_t(row) * size_t(h4) + size_t(col)] = total;
  } else {
    if (col >= uint(H)) return;
    const size_t row_base = size_t(row) * size_t(TOP);
    float totals[8];
#pragma unroll
    for (int i = 0; i < LANES; ++i) {
      totals[i] = 0.0f;
    }
    for (int slot_idx = 0; slot_idx < TOP; ++slot_idx) {
      totals[slot_idx % 8] += partial[(row_base + size_t(slot_idx)) * size_t(H) + size_t(col)];
    }
    float total = totals[0];
#pragma unroll
    for (int i = 1; i < LANES; ++i) {
      total += totals[i];
    }
    out[size_t(row) * size_t(H) + size_t(col)] = total;
  }
}
)METAL"