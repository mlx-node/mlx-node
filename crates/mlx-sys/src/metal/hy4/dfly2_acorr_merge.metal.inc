R"METAL(
template <
    int CTX_MODE,
    bool BLK_F16,
    int S_LEN,
    typename CtxBufPtr,
    typename MaxPartPtr,
    typename SumPartPtr,
    typename CtxSinksPtr,
    typename BlkKvPtr,
    typename GateLinPtr,
    typename RelBiasPtr,
    typename GateBiasPtr,
    typename BlkSinkPtr,
    typename ParamsPtr,
    typename ScalePtr>
inline void hy4_dfly2_acorr_merge_impl(
    CtxBufPtr ctx_buf,
    MaxPartPtr max_part,
    SumPartPtr sum_part,
    CtxSinksPtr ctx_sinks,
    const device float* query,
    BlkKvPtr block_kv,
    GateLinPtr gate_lin,
    RelBiasPtr block_rel_bias,
    GateBiasPtr block_gate_bias,
    BlkSinkPtr block_sink,
    ParamsPtr params,
    ScalePtr scale_ptr,
    device float* out,
    threadgroup float* tg_dots,
    int N,
    int H,
    int n_splits,
    int blk_cap,
    int max_slots,
    uint n_u,
    uint h_u,
    uint tid,
    uint sg,
    uint lane) {
  constexpr int D_V = 512;
  constexpr int D_V4 = D_V / 4;
  constexpr int D_K = 576;
  constexpr float MAX_FLOOR = -1e30f;

  const int n = int(n_u);
  const int h = int(h_u);
  if (n >= N || h >= H || tid >= uint(D_V4)) {
    return;
  }

  const int slot_idx = int(params[0]);
  const float sc = scale_ptr[0];
  const size_t nh = size_t(n) * size_t(H) + size_t(h);

  const device float4* q4 =
      reinterpret_cast<const device float4*>(query + nh * size_t(D_K));
  const float4 q_v = q4[tid];
  const float4 q_r = (tid < 16u) ? q4[size_t(D_V4) + size_t(tid)] : float4(0.0f);

  float4 kv_v[S_LEN];
#pragma unroll
  for (int k = 0; k < S_LEN; ++k) {
    const size_t bk_off = (size_t(n) * size_t(blk_cap) + size_t(k)) * size_t(D_K);
    float4 kv;
    float4 kr = float4(0.0f);
    if constexpr (BLK_F16) {
      const device half4* b4 =
          reinterpret_cast<const device half4*>(block_kv + bk_off);
      kv = float4(b4[tid]);
      if (tid < 16u) {
        kr = float4(b4[size_t(D_V4) + size_t(tid)]);
      }
    } else {
      const device float4* b4 =
          reinterpret_cast<const device float4*>(block_kv + bk_off);
      kv = b4[tid];
      if (tid < 16u) {
        kr = b4[size_t(D_V4) + size_t(tid)];
      }
    }
    kv_v[k] = kv;
    float dp = metal::dot(q_v, kv);
    if (tid < 16u) {
      dp += metal::dot(q_r, kr);
    }
    const float sg_dp = simd_sum(dp);
    if (lane == 0u) {
      tg_dots[k * 4 + int(sg)] = sg_dp;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const float bsink = block_sink[h];
  const size_t bias_row = size_t(h) * size_t(max_slots);
  float logits[S_LEN];
  float m_blk = bsink;
#pragma unroll
  for (int k = 0; k < S_LEN; ++k) {
    const float d01 = tg_dots[k * 4 + 0] + tg_dots[k * 4 + 1];
    const float d23 = tg_dots[k * 4 + 2] + tg_dots[k * 4 + 3];
    const float score =
        (d01 + d23) * sc + block_rel_bias[bias_row + size_t(slot_idx - k)];
    logits[k] = score;
    m_blk = metal::max(m_blk, score);
  }

  float exps[S_LEN];
  float den_blk = metal::exp(bsink - m_blk);
#pragma unroll
  for (int k = 0; k < S_LEN; ++k) {
    const float e = metal::exp(logits[k] - m_blk);
    exps[k] = e;
    den_blk += e;
  }

  float4 raw_blk = float4(0.0f);
#pragma unroll
  for (int k = 0; k < S_LEN; ++k) {
    const float p = exps[k] / den_blk;
    raw_blk = metal::fma(float4(p), kv_v[k], raw_blk);
  }

  const float g_val =
      metal::tanh(gate_lin[nh] + block_gate_bias[bias_row + size_t(slot_idx)]);
  const float4 read_blk = float4(g_val) * raw_blk;

  float4 o_ctx = float4(0.0f);
  if constexpr (CTX_MODE == 1) {
    const device float4* rc4 =
        reinterpret_cast<const device float4*>(ctx_buf + nh * size_t(D_V));
    o_ctx = rc4[tid];
  } else if constexpr (CTX_MODE == 2) {
    const size_t mp_base = nh * size_t(n_splits);
    float global_max = MAX_FLOOR;
    for (int sp = 0; sp < n_splits; ++sp) {
      if (sum_part[mp_base + size_t(sp)] > 0.0f) {
        global_max = metal::max(global_max, max_part[mp_base + size_t(sp)]);
      }
    }
    float total_sum = 0.0f;
    float4 acc = float4(0.0f);
    bool any = false;
    const device float4* op4 = reinterpret_cast<const device float4*>(
        ctx_buf + mp_base * size_t(D_V));
    for (int sp = 0; sp < n_splits; ++sp) {
      const float sp_sum = sum_part[mp_base + size_t(sp)];
      if (sp_sum > 0.0f) {
        const float f = metal::exp(max_part[mp_base + size_t(sp)] - global_max);
        const float4 v = op4[size_t(sp) * size_t(D_V4) + size_t(tid)];
        if (!any) {
          total_sum = sp_sum * f;
          acc = v * float4(f);
          any = true;
        } else {
          total_sum = metal::fma(sp_sum, f, total_sum);
          acc = metal::fma(v, float4(f), acc);
        }
      }
    }
    const float sink_h = ctx_sinks[h];
    const float m_all = metal::max(global_max, sink_h);
    const float k_scale = metal::exp(global_max - m_all);
    const float s_term = metal::exp(sink_h - m_all);
    const float den_ctx = total_sum * k_scale + s_term;
    o_ctx = (total_sum > 0.0f && den_ctx > 0.0f)
        ? ((acc * k_scale) / den_ctx)
        : float4(0.0f);
  }

  device float4* out4 =
      reinterpret_cast<device float4*>(out + nh * size_t(D_V));
  out4[tid] = o_ctx + read_blk;
}
)METAL"