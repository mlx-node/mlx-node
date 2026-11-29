R"METAL(
inline void hy4_bf16_unpack_dedup(
    uint4 ent,
    thread uint& exp_id,
    thread uint& cnt,
    thread uint (&a_idx)[4],
    thread uint (&r_idx)[4]) {
  exp_id = ent.x;
  cnt = (ent.y >> 30) + 1u;
  a_idx[0] = ent.y & 0x3FFu;
  a_idx[1] = (ent.y >> 10) & 0x3FFu;
  a_idx[2] = (ent.y >> 20) & 0x3FFu;
  a_idx[3] = ent.z & 0x3FFu;
  r_idx[0] = (ent.z >> 10) & 0x3FFu;
  r_idx[1] = (ent.z >> 20) & 0x3FFu;
  r_idx[2] = ent.w & 0x3FFu;
  r_idx[3] = (ent.w >> 10) & 0x3FFu;
}

template <
    bool FAST_K,
    bool FAST_M,
    bool FUSED_GU,
    bool DEDUP,
    int MAX_MATCH,
    int NSG,
    int RPS,
    typename RowIdsPtr,
    typename SlotsPtr>
inline void hy4_bf16_gate_up_swiglu_impl(
    const device float* x,
    RowIdsPtr row_ids,
    SlotsPtr slots,
    const device uint* dedup,
    const device bfloat* wg,
    const device bfloat* wu,
    float lim,
    device float* out,
    int ROWS,
    int N_ASSIGN,
    int K,
    size_t x_row_stride,
    int M,
    int E,
    uint assign,
    uint tile,
    uint simd,
    uint lane) {
  constexpr int VP = FAST_K ? 8 : 4;
  constexpr int BLOCK = VP * 32;
  const int first = int(tile) * (NSG * RPS) + int(simd) * RPS;
  if (assign >= uint(N_ASSIGN) || first >= M) return;

  const size_t stride_k = size_t(K);
  const size_t exp_rows = FUSED_GU ? size_t(2 * M) : size_t(M);

  if constexpr (DEDUP) {
    const device uint4* dedup4 = reinterpret_cast<const device uint4*>(dedup);
    const uint n_uniq = dedup4[0].x;
    if (assign >= n_uniq) return;

    uint exp_id, cnt;
    uint a_idx[4], r_idx[4];
    hy4_bf16_unpack_dedup(dedup4[1u + assign], exp_id, cnt, a_idx, r_idx);

    if (exp_id >= uint(E)) {
      if (lane == 0u) {
        for (uint m = 0u; m < cnt; ++m) {
          const uint dst_a = a_idx[m];
#pragma unroll
          for (int r = 0; r < RPS; ++r) {
            if (FAST_M || first + r < M) {
              out[size_t(dst_a) * size_t(M) + size_t(first + r)] = 0.0f;
            }
          }
        }
      }
      return;
    }

    const device bfloat* wg_base =
        wg + (size_t(exp_id) * exp_rows + size_t(first)) * stride_k;
    const device bfloat* wu_base = FUSED_GU
        ? (wg + (size_t(exp_id) * exp_rows + size_t(M) + size_t(first)) * stride_k)
        : (wu + (size_t(exp_id) * size_t(M) + size_t(first)) * stride_k);

    if (cnt == 1u) {
      const uint dst_a = a_idx[0];
      const uint rid = r_idx[0];
      float g[RPS];
      float u_acc[RPS];
#pragma unroll
      for (int r = 0; r < RPS; ++r) {
        g[r] = 0.0f;
        u_acc[r] = 0.0f;
      }

      if (rid < uint(ROWS)) {
        const device float* x_row = x + size_t(rid) * x_row_stride;
        if constexpr (FAST_K) {
          for (int k = 0; k < K; k += BLOCK) {
            const int col = k + int(lane) * 8;
            const device float4* xp =
                reinterpret_cast<const device float4*>(x_row + col);
            const float4 x0 = xp[0];
            const float4 x1 = xp[1];
#pragma unroll
            for (int r = 0; r < RPS; ++r) {
              if (FAST_M || first + r < M) {
                const device bfloat4* gwp = reinterpret_cast<const device bfloat4*>(
                    wg_base + size_t(r) * stride_k + size_t(col));
                const float4 gw0 = float4(gwp[0]);
                const float4 gw1 = float4(gwp[1]);
                g[r] += metal::dot(x0, gw0);
                g[r] += metal::dot(x1, gw1);
                const device bfloat4* uwp = reinterpret_cast<const device bfloat4*>(
                    wu_base + size_t(r) * stride_k + size_t(col));
                const float4 uw0 = float4(uwp[0]);
                const float4 uw1 = float4(uwp[1]);
                u_acc[r] += metal::dot(x0, uw0);
                u_acc[r] += metal::dot(x1, uw1);
              }
            }
          }
        } else {
          for (int k = 0; k < K; k += BLOCK) {
            const int col = k + int(lane) * 4;
            if (col < K) {
              const float4 x0 =
                  *reinterpret_cast<const device float4*>(x_row + col);
#pragma unroll
              for (int r = 0; r < RPS; ++r) {
                if (FAST_M || first + r < M) {
                  const float4 gw0 = float4(*reinterpret_cast<const device bfloat4*>(
                      wg_base + size_t(r) * stride_k + size_t(col)));
                  g[r] += metal::dot(x0, gw0);
                  const float4 uw0 = float4(*reinterpret_cast<const device bfloat4*>(
                      wu_base + size_t(r) * stride_k + size_t(col)));
                  u_acc[r] += metal::dot(x0, uw0);
                }
              }
            }
          }
        }
      }

#pragma unroll
      for (int r = 0; r < RPS; ++r) {
        if (FAST_M || first + r < M) {
          float gv = simd_sum(g[r]);
          float uv = simd_sum(u_acc[r]);
          if (lane == 0u) {
            if (lim > 0.0f) {
              gv = metal::min(gv, lim);
              uv = metal::clamp(uv, -lim, lim);
            }
            const float sig = 1.0f / (1.0f + metal::exp(-gv));
            out[size_t(dst_a) * size_t(M) + size_t(first + r)] = (sig * gv) * uv;
          }
        }
      }
      return;
    }

    // Load one weight row at a time so multi-match accumulation stays spill-free.
    float g[MAX_MATCH][RPS];
    float u_acc[MAX_MATCH][RPS];
#pragma unroll
    for (int m = 0; m < MAX_MATCH; ++m) {
#pragma unroll
      for (int r = 0; r < RPS; ++r) {
        g[m][r] = 0.0f;
        u_acc[m][r] = 0.0f;
      }
    }

    if constexpr (FAST_K) {
      for (int k = 0; k < K; k += BLOCK) {
        const int col = k + int(lane) * 8;
#pragma unroll
        for (int r = 0; r < RPS; ++r) {
          if (FAST_M || first + r < M) {
            const device bfloat4* gwp = reinterpret_cast<const device bfloat4*>(
                wg_base + size_t(r) * stride_k + size_t(col));
            const float4 gw0 = float4(gwp[0]);
            const float4 gw1 = float4(gwp[1]);
            const device bfloat4* uwp = reinterpret_cast<const device bfloat4*>(
                wu_base + size_t(r) * stride_k + size_t(col));
            const float4 uw0 = float4(uwp[0]);
            const float4 uw1 = float4(uwp[1]);
#pragma unroll
            for (int m = 0; m < MAX_MATCH; ++m) {
              if (uint(m) < cnt) {
                const uint rid = r_idx[m];
                if (rid < uint(ROWS)) {
                  const device float4* xp = reinterpret_cast<const device float4*>(
                      x + size_t(rid) * x_row_stride + size_t(col));
                  const float4 x0 = xp[0];
                  const float4 x1 = xp[1];
                  g[m][r] += metal::dot(x0, gw0);
                  g[m][r] += metal::dot(x1, gw1);
                  u_acc[m][r] += metal::dot(x0, uw0);
                  u_acc[m][r] += metal::dot(x1, uw1);
                }
              }
            }
          }
        }
      }
    } else {
      for (int k = 0; k < K; k += BLOCK) {
        const int col = k + int(lane) * 4;
        if (col < K) {
#pragma unroll
          for (int r = 0; r < RPS; ++r) {
            if (FAST_M || first + r < M) {
              const float4 gw0 = float4(*reinterpret_cast<const device bfloat4*>(
                  wg_base + size_t(r) * stride_k + size_t(col)));
              const float4 uw0 = float4(*reinterpret_cast<const device bfloat4*>(
                  wu_base + size_t(r) * stride_k + size_t(col)));
#pragma unroll
              for (int m = 0; m < MAX_MATCH; ++m) {
                if (uint(m) < cnt) {
                  const uint rid = r_idx[m];
                  if (rid < uint(ROWS)) {
                    const float4 x0 = *reinterpret_cast<const device float4*>(
                        x + size_t(rid) * x_row_stride + size_t(col));
                    g[m][r] += metal::dot(x0, gw0);
                    u_acc[m][r] += metal::dot(x0, uw0);
                  }
                }
              }
            }
          }
        }
      }
    }

#pragma unroll
    for (int m = 0; m < MAX_MATCH; ++m) {
      if (uint(m) < cnt) {
        const uint dst_a = a_idx[m];
#pragma unroll
        for (int r = 0; r < RPS; ++r) {
          if (FAST_M || first + r < M) {
            float gv = simd_sum(g[m][r]);
            float uv = simd_sum(u_acc[m][r]);
            if (lane == 0u) {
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
    return;
  }

  const uint exp_id = slots[assign];
  const uint row_id = row_ids[assign];
  float g[RPS];
  float u_acc[RPS];
#pragma unroll
  for (int r = 0; r < RPS; ++r) {
    g[r] = 0.0f;
    u_acc[r] = 0.0f;
  }

  if (exp_id < uint(E) && row_id < uint(ROWS)) {
    const device bfloat* wg_base =
        wg + (size_t(exp_id) * exp_rows + size_t(first)) * stride_k;
    const device bfloat* wu_base = FUSED_GU
        ? (wg + (size_t(exp_id) * exp_rows + size_t(M) + size_t(first)) * stride_k)
        : (wu + (size_t(exp_id) * size_t(M) + size_t(first)) * stride_k);
    const device float* x_row = x + size_t(row_id) * x_row_stride;

    if constexpr (FAST_K) {
      for (int k = 0; k < K; k += BLOCK) {
        const int col = k + int(lane) * 8;
        const device float4* xp =
            reinterpret_cast<const device float4*>(x_row + col);
        const float4 x0 = xp[0];
        const float4 x1 = xp[1];
#pragma unroll
        for (int r = 0; r < RPS; ++r) {
          if (FAST_M || first + r < M) {
            const device bfloat4* gwp = reinterpret_cast<const device bfloat4*>(
                wg_base + size_t(r) * stride_k + size_t(col));
            const float4 gw0 = float4(gwp[0]);
            const float4 gw1 = float4(gwp[1]);
            g[r] += metal::dot(x0, gw0);
            g[r] += metal::dot(x1, gw1);
            const device bfloat4* uwp = reinterpret_cast<const device bfloat4*>(
                wu_base + size_t(r) * stride_k + size_t(col));
            const float4 uw0 = float4(uwp[0]);
            const float4 uw1 = float4(uwp[1]);
            u_acc[r] += metal::dot(x0, uw0);
            u_acc[r] += metal::dot(x1, uw1);
          }
        }
      }
    } else {
      for (int k = 0; k < K; k += BLOCK) {
        const int col = k + int(lane) * 4;
        if (col < K) {
          const float4 x0 =
              *reinterpret_cast<const device float4*>(x_row + col);
#pragma unroll
          for (int r = 0; r < RPS; ++r) {
            if (FAST_M || first + r < M) {
              const float4 gw0 = float4(*reinterpret_cast<const device bfloat4*>(
                  wg_base + size_t(r) * stride_k + size_t(col)));
              g[r] += metal::dot(x0, gw0);
              const float4 uw0 = float4(*reinterpret_cast<const device bfloat4*>(
                  wu_base + size_t(r) * stride_k + size_t(col)));
              u_acc[r] += metal::dot(x0, uw0);
            }
          }
        }
      }
    }
  }

#pragma unroll
  for (int r = 0; r < RPS; ++r) {
    if (FAST_M || first + r < M) {
      float gv = simd_sum(g[r]);
      float uv = simd_sum(u_acc[r]);
      if (lane == 0u) {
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
    int TOP,
    bool FAST_M,
    bool FAST_H,
    bool DEDUP_ROWS,
    int MAX_MATCH,
    typename SlotsPtr,
    typename WeightsPtr>
inline void hy4_bf16_down_combine_impl(
    const device float* hidden,
    SlotsPtr slots,
    WeightsPtr weights,
    const device uint* dedup,
    const device bfloat* wd,
    device float* out,
    threadgroup float* products,
    int ROWS,
    int M,
    int H,
    int E,
    uint row,
    uint tile,
    uint simd,
    uint lane) {
  constexpr int RPS = 4;
  constexpr int KSG = 8;
  constexpr int VP = FAST_M ? 8 : 4;
  constexpr int BLOCK = VP * 32;

  const int first = int(tile) * RPS;
  if (first >= H) return;

  const size_t stride_m = size_t(M);

  if constexpr (DEDUP_ROWS) {
    const device uint4* dedup4 = reinterpret_cast<const device uint4*>(dedup);
    const uint n_uniq = dedup4[0].x;
    for (uint u = simd; u < n_uniq; u += uint(KSG)) {
      uint exp_id, cnt;
      uint a_idx[4], r_idx[4];
      hy4_bf16_unpack_dedup(dedup4[1u + u], exp_id, cnt, a_idx, r_idx);

      if (exp_id >= uint(E)) {
        if (lane == 0u) {
          for (uint m = 0u; m < cnt; ++m) {
            const uint dst_a = a_idx[m];
#pragma unroll
            for (int r = 0; r < RPS; ++r) {
              products[dst_a * uint(RPS) + uint(r)] = 0.0f;
            }
          }
        }
        continue;
      }

      const device bfloat* wd_base =
          wd + (size_t(exp_id) * size_t(H) + size_t(first)) * stride_m;

      if (cnt == 1u) {
        const uint a0 = a_idx[0];
        const device float* h_row = hidden + size_t(a0) * stride_m;
        float acc[RPS] = {0.0f, 0.0f, 0.0f, 0.0f};
        if constexpr (FAST_M) {
          for (int k = 0; k < M; k += BLOCK) {
            const int col = k + int(lane) * 8;
            const device float4* hp =
                reinterpret_cast<const device float4*>(h_row + col);
            const float4 x0 = hp[0];
            const float4 x1 = hp[1];
#pragma unroll
            for (int r = 0; r < RPS; ++r) {
              if (FAST_H || first + r < H) {
                const device bfloat4* dwp = reinterpret_cast<const device bfloat4*>(
                    wd_base + size_t(r) * stride_m + size_t(col));
                const float4 dw0 = float4(dwp[0]);
                const float4 dw1 = float4(dwp[1]);
                acc[r] += metal::dot(x0, dw0);
                acc[r] += metal::dot(x1, dw1);
              }
            }
          }
        } else {
          for (int k = 0; k < M; k += BLOCK) {
            const int col = k + int(lane) * 4;
            if (col < M) {
              const float4 x0 =
                  *reinterpret_cast<const device float4*>(h_row + col);
#pragma unroll
              for (int r = 0; r < RPS; ++r) {
                if (FAST_H || first + r < H) {
                  const float4 dw0 = float4(*reinterpret_cast<const device bfloat4*>(
                      wd_base + size_t(r) * stride_m + size_t(col)));
                  acc[r] += metal::dot(x0, dw0);
                }
              }
            }
          }
        }
        const float weight = weights[a0];
#pragma unroll
        for (int r = 0; r < RPS; ++r) {
          if (FAST_H || first + r < H) {
            const float val = simd_sum(acc[r]);
            if (lane == 0u) {
              products[a0 * uint(RPS) + uint(r)] = val * weight;
            }
          }
        }
      } else {
        float acc[MAX_MATCH][RPS];
#pragma unroll
        for (int m = 0; m < MAX_MATCH; ++m) {
#pragma unroll
          for (int r = 0; r < RPS; ++r) {
            acc[m][r] = 0.0f;
          }
        }
        if constexpr (FAST_M) {
          for (int k = 0; k < M; k += BLOCK) {
            const int col = k + int(lane) * 8;
#pragma unroll
            for (int r = 0; r < RPS; ++r) {
              if (FAST_H || first + r < H) {
                const device bfloat4* dwp = reinterpret_cast<const device bfloat4*>(
                    wd_base + size_t(r) * stride_m + size_t(col));
                const float4 dw0 = float4(dwp[0]);
                const float4 dw1 = float4(dwp[1]);
#pragma unroll
                for (int m = 0; m < MAX_MATCH; ++m) {
                  if (uint(m) < cnt) {
                    const uint a_m = a_idx[m];
                    const device float4* hp = reinterpret_cast<const device float4*>(
                        hidden + size_t(a_m) * stride_m + size_t(col));
                    const float4 x0 = hp[0];
                    const float4 x1 = hp[1];
                    acc[m][r] += metal::dot(x0, dw0);
                    acc[m][r] += metal::dot(x1, dw1);
                  }
                }
              }
            }
          }
        } else {
          for (int k = 0; k < M; k += BLOCK) {
            const int col = k + int(lane) * 4;
            if (col < M) {
#pragma unroll
              for (int r = 0; r < RPS; ++r) {
                if (FAST_H || first + r < H) {
                  const float4 dw0 = float4(*reinterpret_cast<const device bfloat4*>(
                      wd_base + size_t(r) * stride_m + size_t(col)));
#pragma unroll
                  for (int m = 0; m < MAX_MATCH; ++m) {
                    if (uint(m) < cnt) {
                      const uint a_m = a_idx[m];
                      const float4 x0 = *reinterpret_cast<const device float4*>(
                          hidden + size_t(a_m) * stride_m + size_t(col));
                      acc[m][r] += metal::dot(x0, dw0);
                    }
                  }
                }
              }
            }
          }
        }
#pragma unroll
        for (int m = 0; m < MAX_MATCH; ++m) {
          if (uint(m) < cnt) {
            const uint dst_a = a_idx[m];
            const float weight = weights[dst_a];
#pragma unroll
            for (int r = 0; r < RPS; ++r) {
              if (FAST_H || first + r < H) {
                const float val = simd_sum(acc[m][r]);
                if (lane == 0u) {
                  products[dst_a * uint(RPS) + uint(r)] = val * weight;
                }
              }
            }
          }
        }
      }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Match MLX col_reduce_small's 8-lane modulo fold for strict row-invariance.
    for (uint r_idx = simd; r_idx < uint(ROWS); r_idx += uint(KSG)) {
      if (lane < uint(RPS)) {
        if (FAST_H || first + int(lane) < H) {
          constexpr int LANES = (TOP < 8) ? TOP : 8;
          const uint row_base = r_idx * uint(TOP);
          float totals[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
          for (int slot_idx = 0; slot_idx < TOP; ++slot_idx) {
            totals[slot_idx % 8] += products[(row_base + uint(slot_idx)) * uint(RPS) + lane];
          }
          float total = totals[0];
          for (int i = 1; i < LANES; ++i) {
            total += totals[i];
          }
          out[size_t(r_idx) * size_t(H) + size_t(first) + size_t(lane)] = total;
        }
      }
    }
    return;
  }

  if (row >= uint(ROWS)) return;

  for (int slot_idx = int(simd); slot_idx < TOP; slot_idx += KSG) {
    const size_t assign = size_t(row) * size_t(TOP) + size_t(slot_idx);
    const uint exp_id = slots[assign];
    float acc[RPS] = {0.0f, 0.0f, 0.0f, 0.0f};

    if (exp_id < uint(E)) {
      const device bfloat* wd_base =
          wd + (size_t(exp_id) * size_t(H) + size_t(first)) * stride_m;
      const device float* h_row = hidden + assign * stride_m;

      if constexpr (FAST_M) {
        for (int k = 0; k < M; k += BLOCK) {
          const int col = k + int(lane) * 8;
          const device float4* hp =
              reinterpret_cast<const device float4*>(h_row + col);
          const float4 x0 = hp[0];
          const float4 x1 = hp[1];
#pragma unroll
          for (int r = 0; r < RPS; ++r) {
            if (FAST_H || first + r < H) {
              const device bfloat4* dwp = reinterpret_cast<const device bfloat4*>(
                  wd_base + size_t(r) * stride_m + size_t(col));
              const float4 dw0 = float4(dwp[0]);
              const float4 dw1 = float4(dwp[1]);
              acc[r] += metal::dot(x0, dw0);
              acc[r] += metal::dot(x1, dw1);
            }
          }
        }
      } else {
        for (int k = 0; k < M; k += BLOCK) {
          const int col = k + int(lane) * 4;
          if (col < M) {
            const float4 x0 =
                *reinterpret_cast<const device float4*>(h_row + col);
#pragma unroll
            for (int r = 0; r < RPS; ++r) {
              if (FAST_H || first + r < H) {
                const float4 dw0 = float4(*reinterpret_cast<const device bfloat4*>(
                    wd_base + size_t(r) * stride_m + size_t(col)));
                acc[r] += metal::dot(x0, dw0);
              }
            }
          }
        }
      }
    }

    const float weight = weights[assign];
#pragma unroll
    for (int r = 0; r < RPS; ++r) {
      if (FAST_H || first + r < H) {
        const float val = simd_sum(acc[r]);
        if (lane == 0u) {
          products[slot_idx * RPS + r] = (exp_id < uint(E)) ? (val * weight) : 0.0f;
        }
      }
    }
  }

  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (simd == 0u && lane < uint(RPS)) {
    if (FAST_H || first + int(lane) < H) {
      constexpr int LANES = (TOP < 8) ? TOP : 8;
      float totals[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
      for (int slot_idx = 0; slot_idx < TOP; ++slot_idx) {
        totals[slot_idx % 8] += products[slot_idx * RPS + int(lane)];
      }
      float total = totals[0];
      for (int i = 1; i < LANES; ++i) {
        total += totals[i];
      }
      out[size_t(row) * size_t(H) + size_t(first) + size_t(lane)] = total;
    }
  }
}
)METAL"
