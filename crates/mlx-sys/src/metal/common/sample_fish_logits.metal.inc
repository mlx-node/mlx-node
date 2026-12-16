// Single-dispatch Fish S2-Pro sampler with optional inline RAS (Repetition Aware
// Sampling) for [1, V] logits (1 <= V <= 4100; Slow-AR V = 4097, Fast-AR V = 4096):
//   1. Loads logits into F32 registers (N_READS = 8 so TG <= 544 <= 1024 for V <= 4100),
//      rejects NaN / non-finite max, and finds argmax (lowest index on ties).
//   2. Computes raw temperature = 1.0 softmax probabilities `raw_p` over all V tokens.
//   3. Applies exact Fish top_k selection on raw logits (4-pass 8-bit radix select +
//      deterministic lowest-index tie-breaker so exactly `k` tokens remain).
//   4. Applies Fish top_p nucleus filter on raw temperature = 1.0 probabilities
//      (`rank == 0 || cum_prob[rank] <= top_p`, always keeping rank 0):
//        - For `k <= 256` (including Fish default `top_k = 30`): compacts and
//          bitonic-sorts the `k` candidates ONCE in threadgroup memory, computing
//          exact sequential cumulative probabilities reused by RAS without a second sort.
//        - For `k > 256` (including `top_k = 0`): runs an exact 8-pass 4-bit radix
//          threshold search with deterministic index tie-breaking.
//   5. Divides kept logits by `max(temperature, 1e-5)`, softmaxes, and draws via
//      vocab-index-order inverse CDF with `u_normal` in [0, 1).
//   6. When `USE_RAS` and `tok_normal != eos_index` and `tok_normal` appears in
//      `ras_window[0..ras_len]`, re-filters with `high_top_p` on the already-computed
//      raw probabilities (reusing the sorted top-k buffer when `k <= 256`), divides by
//      `max(high_temp, 1e-5)`, softmaxes, and draws `tok_high` with `u_high` in the
//      SAME single kernel dispatch.
//
// Bound names (fast::metal_kernel):
//   logits      : const device T*          [1, V] row-contiguous
//   ras_window  : const device int32_t*    [ras_len] (read only when USE_RAS)
//   ras_len     : const constant int32_t&  (<= 16)
//   u_normal    : const constant float&    in [0, 1)
//   temperature : const constant float&
//   top_p       : const constant float&
//   top_k       : const constant int32_t&
//   u_high      : const constant float&    in [0, 1)
//   high_temp   : const constant float&
//   high_top_p  : const constant float&
//   eos_index   : const constant int32_t&  (never RAS-resampled)
//   token       : device int32_t*          [1, 1]; -1 without finite positive mass
//
// Template args: T (float / bfloat16_t / half), V (1 <= V <= 4100), USE_RAS (bool).
// Grid: (TG, 1, 1); threadgroup: (TG, 1, 1) where TG = 32 * ceil(V / 256).
R"(
  {
    constexpr int N_READS = 8;
    constexpr int SIMD_SIZE = 32;
    constexpr int TG = SIMD_SIZE * ((V + N_READS * SIMD_SIZE - 1) / (N_READS * SIMD_SIZE));
    constexpr int NUM_SG = TG / SIMD_SIZE;
    const int lid = int(thread_position_in_threadgroup.x);
    const uint lane = thread_index_in_simdgroup;
    const uint sgid = simdgroup_index_in_threadgroup;
    const int first = lid * N_READS;

    threadgroup atomic_uint hist[256];
    threadgroup float sg_mass[32 * 16];
    threadgroup float bucket_totals[16];
    threadgroup uint pick[2];
    threadgroup float pick_above[1];
    threadgroup float local_max[SIMD_SIZE];
    threadgroup float local_sum[SIMD_SIZE];
    threadgroup uint local_u32[SIMD_SIZE];
    threadgroup uint local_u32_b[SIMD_SIZE];
    threadgroup float tg_max[1];
    threadgroup float tg_sum[1];
    threadgroup uint tg_top1[1];
    threadgroup uint tg_nan[1];
    threadgroup float tk_logit[256];
    threadgroup float tk_prob[256];
    threadgroup float tk_cum[256];
    threadgroup uint tk_idx[256];
    threadgroup float cut_logit[1];
    threadgroup uint cut_idx[1];
    threadgroup int out_tok[1];
    threadgroup uint ras_hit[1];

    // 1. Load logits into F32 registers, detect NaN, and find global argmax.
    float raw_ld[N_READS];
    float best = Limits<float>::min;
    uint best_idx = 0xffffffffu;
    uint any_nan = 0u;
    for (int i = 0; i < N_READS; i++) {
      const int j = first + i;
      if (j < V) {
        const float v = static_cast<float>(logits[j]);
        raw_ld[i] = v;
        if (isnan(v)) {
          any_nan = 1u;
        } else if (v > best || (v == best && uint(j) < best_idx)) {
          best = v;
          best_idx = uint(j);
        }
      } else {
        raw_ld[i] = Limits<float>::min;
      }
    }

    const float sg_best = simd_max(best);
    const uint sg_idx = simd_min(best == sg_best ? best_idx : 0xffffffffu);
    const uint sg_nan = simd_max(any_nan);
    if (lane == 0) {
      local_max[sgid] = sg_best;
      local_u32[sgid] = sg_idx;
      local_u32_b[sgid] = sg_nan;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgid == 0) {
      const bool live = lane < uint(NUM_SG);
      const float val = live ? local_max[lane] : Limits<float>::min;
      const uint idx = live ? local_u32[lane] : 0xffffffffu;
      const uint nan_f = live ? local_u32_b[lane] : 0u;
      const float top = simd_max(val);
      const uint winner = simd_min(val == top ? idx : 0xffffffffu);
      const uint tot_nan = simd_max(nan_f);
      if (lane == 0) {
        tg_max[0] = top;
        tg_top1[0] = winner;
        tg_nan[0] = tot_nan;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float max_raw = tg_max[0];
    const uint top1_idx = tg_top1[0];
    if (tg_nan[0] != 0u || !isfinite(max_raw) || top1_idx >= uint(V)) {
      if (lid == 0) {
        token[0] = -1;
      }
      return;
    }

    if (!USE_RAS && temperature <= 1e-6f) {
      if (lid == 0) {
        token[0] = int(top1_idx);
      }
      return;
    }

    // 2. Raw temperature = 1.0 softmax probabilities over all V tokens.
    float raw_p[N_READS];
    float sum_exp_raw = 0.0f;
    for (int i = 0; i < N_READS; i++) {
      if (first + i < V) {
        const float ex = metal::fast::exp(raw_ld[i] - max_raw);
        raw_p[i] = ex;
        sum_exp_raw += ex;
      } else {
        raw_p[i] = 0.0f;
      }
    }
    sum_exp_raw = simd_sum(sum_exp_raw);
    if (lane == 0) {
      local_sum[sgid] = sum_exp_raw;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgid == 0) {
      const float v = (lane < uint(NUM_SG)) ? local_sum[lane] : 0.0f;
      const float tot = simd_sum(v);
      if (lane == 0) {
        tg_sum[0] = tot;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float total_exp_raw = tg_sum[0];
    if (!isfinite(total_exp_raw) || total_exp_raw <= 0.0f) {
      if (lid == 0) {
        token[0] = -1;
      }
      return;
    }
    const float inv_sum_raw = 1.0f / total_exp_raw;
    for (int i = 0; i < N_READS; i++) {
      raw_p[i] = (first + i < V) ? (raw_p[i] * inv_sum_raw) : 0.0f;
    }

    // 3. Exact top_k selection on raw logits (with lowest-index tie-breaker).
    const int k = (top_k > 0 && top_k < V) ? top_k : V;
    bool in_topk[N_READS];
    if (k < V) {
      uint keys[N_READS];
      for (int i = 0; i < N_READS; i++) {
        const float v_norm = (raw_ld[i] == 0.0f) ? 0.0f : raw_ld[i];
        const uint bits = as_type<uint>(v_norm);
        keys[i] = (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
      }
      uint prefix = 0u;
      uint mask = 0u;
      uint remaining = uint(k);
      for (int shift = 24; shift >= 0; shift -= 8) {
        for (int b = lid; b < 256; b += TG) {
          atomic_store_explicit(&hist[b], 0u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int i = 0; i < N_READS; i++) {
          if (first + i < V && (keys[i] & mask) == prefix) {
            atomic_fetch_add_explicit(
                &hist[(keys[i] >> shift) & 0xffu], 1u, memory_order_relaxed);
          }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sgid == 0) {
          uint counts[8];
          uint sum = 0u;
          for (int j = 0; j < 8; j++) {
            counts[j] = atomic_load_explicit(&hist[lane * 8 + j], memory_order_relaxed);
            sum += counts[j];
          }
          const uint above = simd_sum(sum) - simd_prefix_inclusive_sum(sum);
          if (above < remaining && remaining <= above + sum) {
            uint seen_cnt = above;
            for (int j = 7; j >= 0; j--) {
              if (seen_cnt + counts[j] >= remaining) {
                pick[0] = lane * 8 + j;
                pick[1] = remaining - seen_cnt;
                break;
              }
              seen_cnt += counts[j];
            }
          }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        prefix |= pick[0] << shift;
        mask |= 0xffu << shift;
        remaining = pick[1];
      }

      uint eq_cnt = 0u;
      for (int i = 0; i < N_READS; i++) {
        if (first + i < V && keys[i] == prefix) {
          eq_cnt++;
        }
      }
      const uint eq_lane_excl = simd_prefix_exclusive_sum(eq_cnt);
      const uint eq_sg_tot = simd_sum(eq_cnt);
      if (lane == 0) {
        local_u32[sgid] = eq_sg_tot;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (sgid == 0) {
        const uint v = (lane < uint(NUM_SG)) ? local_u32[lane] : 0u;
        local_u32_b[lane] = simd_prefix_exclusive_sum(v);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      uint eq_pos = local_u32_b[sgid] + eq_lane_excl;
      for (int i = 0; i < N_READS; i++) {
        if (first + i < V) {
          if (keys[i] > prefix) {
            in_topk[i] = true;
          } else if (keys[i] == prefix) {
            in_topk[i] = (eq_pos < remaining);
            eq_pos++;
          } else {
            in_topk[i] = false;
          }
        } else {
          in_topk[i] = false;
        }
      }
    } else {
      for (int i = 0; i < N_READS; i++) {
        in_topk[i] = (first + i < V);
      }
    }

    // 4. Shared top-p preparation: sum of raw_p within top_k, and for k <= 256
    //    one-time compact + bitonic sort reused by both normal and RAS passes.
    const bool need_top_p =
        (temperature > 1e-6f && top_p < 1.0f) ||
        (USE_RAS && high_temp > 1e-6f && high_top_p < 1.0f);
    float sum_topk_p = 1.0f;
    if (need_top_p) {
      float local_tk_sum = 0.0f;
      for (int i = 0; i < N_READS; i++) {
        if (in_topk[i]) {
          local_tk_sum += raw_p[i];
        }
      }
      local_tk_sum = simd_sum(local_tk_sum);
      if (lane == 0) {
        local_sum[sgid] = local_tk_sum;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (sgid == 0) {
        const float v = (lane < uint(NUM_SG)) ? local_sum[lane] : 0.0f;
        const float tot = simd_sum(v);
        if (lane == 0) {
          tg_sum[0] = tot;
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      sum_topk_p = tg_sum[0];

      if (k <= 256) {
        uint tk_cnt = 0u;
        for (int i = 0; i < N_READS; i++) {
          if (in_topk[i]) {
            tk_cnt++;
          }
        }
        const uint tk_lane_excl = simd_prefix_exclusive_sum(tk_cnt);
        const uint tk_sg_tot = simd_sum(tk_cnt);
        if (lane == 0) {
          local_u32[sgid] = tk_sg_tot;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sgid == 0) {
          const uint v = (lane < uint(NUM_SG)) ? local_u32[lane] : 0u;
          local_u32_b[lane] = simd_prefix_exclusive_sum(v);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint dst = local_u32_b[sgid] + tk_lane_excl;
        for (int i = 0; i < N_READS; i++) {
          if (in_topk[i]) {
            tk_logit[dst] = raw_ld[i];
            tk_prob[dst] = raw_p[i];
            tk_idx[dst] = uint(first + i);
            dst++;
          }
        }
        uint P = 1u;
        while (P < uint(k)) {
          P <<= 1;
        }
        for (uint r = uint(k) + uint(lid); r < P; r += uint(TG)) {
          tk_logit[r] = Limits<float>::min;
          tk_prob[r] = 0.0f;
          tk_idx[r] = 0xffffffffu;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint size = 2u; size <= P; size <<= 1) {
          for (uint stride = size >> 1; stride > 0u; stride >>= 1) {
            for (uint pair = uint(lid); pair < (P >> 1); pair += uint(TG)) {
              const uint block = pair / stride;
              const uint off = pair % stride;
              const uint a = block * (stride << 1) + off;
              const uint b = a + stride;
              const bool desc = ((a & size) == 0u);
              const float va = tk_logit[a];
              const float vb = tk_logit[b];
              const uint ia = tk_idx[a];
              const uint ib = tk_idx[b];
              const bool a_before_b = (va > vb) || (va == vb && ia < ib);
              if (desc ? !a_before_b : a_before_b) {
                tk_logit[a] = vb;
                tk_logit[b] = va;
                const float pa = tk_prob[a];
                tk_prob[a] = tk_prob[b];
                tk_prob[b] = pa;
                tk_idx[a] = ib;
                tk_idx[b] = ia;
              }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
          }
        }

        if (lid == 0) {
          float acc = 0.0f;
          for (int r = 0; r < k; r++) {
            acc += tk_prob[r];
            tk_cum[r] = acc;
          }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
    }

    // 5 & 6. Draw pass 0 (normal) and optional pass 1 (high-temp RAS fallback).
    for (int pass = 0; pass < 2; pass++) {
      const float cur_temp = (pass == 0) ? temperature : high_temp;
      const float cur_top_p = (pass == 0) ? top_p : high_top_p;
      const float cur_u = (pass == 0) ? u_normal : u_high;

      int drawn_tok = -1;
      if (cur_temp <= 1e-6f) {
        drawn_tok = int(top1_idx);
      } else {
        // 5a. Fish top_p filter (`rank == 0 || cum[rank] <= cur_top_p`).
        bool kept[N_READS];
        if (cur_top_p >= 1.0f || sum_topk_p <= cur_top_p) {
          for (int i = 0; i < N_READS; i++) {
            kept[i] = in_topk[i];
          }
        } else if (cur_top_p <= 0.0f) {
          for (int i = 0; i < N_READS; i++) {
            kept[i] = (uint(first + i) == top1_idx);
          }
        } else if (k <= 256) {
          if (lid == 0) {
            int last_kept = 0;
            for (int r = 1; r < k; r++) {
              if (tk_cum[r] <= cur_top_p) {
                last_kept = r;
              } else {
                break;
              }
            }
            cut_logit[0] = tk_logit[last_kept];
            cut_idx[0] = tk_idx[last_kept];
          }
          threadgroup_barrier(mem_flags::mem_threadgroup);
          const float cl = cut_logit[0];
          const uint ci = cut_idx[0];
          for (int i = 0; i < N_READS; i++) {
            const uint j = uint(first + i);
            kept[i] = in_topk[i] &&
                (raw_ld[i] > cl || (raw_ld[i] == cl && j <= ci));
          }
        } else {
          // k > 256: exact 8-pass 4-bit radix search ordered by raw logit key
          // while accumulating positive raw_p mass within top_k.
          uint lkeys[N_READS];
          for (int i = 0; i < N_READS; i++) {
            if (in_topk[i] && raw_p[i] > 0.0f) {
              const float v_norm = (raw_ld[i] == 0.0f) ? 0.0f : raw_ld[i];
              const uint bits = as_type<uint>(v_norm);
              lkeys[i] = (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
            } else {
              lkeys[i] = 0u;
            }
          }
          uint prefix = 0u;
          uint mask = 0u;
          float total_above = 0.0f;
          for (int shift = 28; shift >= 0; shift -= 4) {
            for (int b = 0; b < 16; b++) {
              float bsum = 0.0f;
              for (int i = 0; i < N_READS; i++) {
                if (in_topk[i] && raw_p[i] > 0.0f && (lkeys[i] & mask) == prefix &&
                    int((lkeys[i] >> shift) & 0xfu) == b) {
                  bsum += raw_p[i];
                }
              }
              bsum = simd_sum(bsum);
              if (lane == 0) {
                sg_mass[sgid * 16 + uint(b)] = bsum;
              }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sgid == 0) {
              if (lane < 16u) {
                float total_b = 0.0f;
                for (int s = 0; s < NUM_SG; s++) {
                  total_b += sg_mass[uint(s) * 16u + lane];
                }
                bucket_totals[lane] = total_b;
              }
              simdgroup_barrier(mem_flags::mem_threadgroup);
              if (lane == 0) {
                float acc = total_above;
                uint chosen = 0u;
                float chosen_above = total_above;
                for (int b = 15; b >= 0; b--) {
                  const float bm = bucket_totals[b];
                  if (bm > 0.0f) {
                    chosen = uint(b);
                    chosen_above = acc;
                    if (acc + bm > cur_top_p) {
                      break;
                    }
                    acc += bm;
                  }
                }
                pick[0] = chosen;
                pick_above[0] = chosen_above;
              }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            prefix |= pick[0] << shift;
            mask |= 0xfu << shift;
            total_above = pick_above[0];
          }

          uint eq_cnt = 0u;
          for (int i = 0; i < N_READS; i++) {
            if (in_topk[i] && raw_p[i] > 0.0f && lkeys[i] == prefix) {
              eq_cnt++;
            }
          }
          const uint eq_lane_excl = simd_prefix_exclusive_sum(eq_cnt);
          const uint eq_sg_tot = simd_sum(eq_cnt);
          if (lane == 0) {
            local_u32[sgid] = eq_sg_tot;
          }
          threadgroup_barrier(mem_flags::mem_threadgroup);
          if (sgid == 0) {
            const uint v = (lane < uint(NUM_SG)) ? local_u32[lane] : 0u;
            local_u32_b[lane] = simd_prefix_exclusive_sum(v);
          }
          threadgroup_barrier(mem_flags::mem_threadgroup);
          uint eq_pos = local_u32_b[sgid] + eq_lane_excl;
          for (int i = 0; i < N_READS; i++) {
            const uint j = uint(first + i);
            if (!in_topk[i]) {
              kept[i] = false;
            } else if (raw_p[i] > 0.0f && lkeys[i] > prefix) {
              kept[i] = true;
            } else if (raw_p[i] > 0.0f && lkeys[i] == prefix) {
              const float c = total_above + float(eq_pos + 1u) * raw_p[i];
              kept[i] = (j == top1_idx) || (c <= cur_top_p);
              eq_pos++;
            } else {
              kept[i] = (j == top1_idx);
            }
          }
        }

        // 5b. Scale kept raw logits by max(cur_temp, 1e-5) and softmax.
        const float eff_temp = (cur_temp > 1e-5f) ? cur_temp : 1e-5f;
        const bool unit_temp = (eff_temp == 1.0f);
        float scaled[N_READS];
        float smax = Limits<float>::min;
        for (int i = 0; i < N_READS; i++) {
          if (kept[i]) {
            const float sv = unit_temp ? raw_ld[i] : (raw_ld[i] / eff_temp);
            scaled[i] = sv;
            smax = (smax < sv) ? sv : smax;
          } else {
            scaled[i] = Limits<float>::min;
          }
        }
        smax = simd_max(smax);
        if (lane == 0) {
          local_max[sgid] = smax;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sgid == 0) {
          const float v = (lane < uint(NUM_SG)) ? local_max[lane] : Limits<float>::min;
          const float top = simd_max(v);
          if (lane == 0) {
            tg_max[0] = top;
          }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float max_s = tg_max[0];

        float probs[N_READS];
        float t_sum = 0.0f;
        for (int i = 0; i < N_READS; i++) {
          if (kept[i]) {
            const float ex = metal::fast::exp(scaled[i] - max_s);
            probs[i] = ex;
            t_sum += ex;
          } else {
            probs[i] = 0.0f;
          }
        }
        const float sg_sum = simd_sum(t_sum);
        if (lane == 0) {
          local_sum[sgid] = sg_sum;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sgid == 0) {
          const float v = (lane < uint(NUM_SG)) ? local_sum[lane] : 0.0f;
          const float tot = simd_sum(v);
          if (lane == 0) {
            tg_sum[0] = tot;
          }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float total_s = tg_sum[0];
        if (!isfinite(total_s) || total_s <= 0.0f) {
          if (lid == 0) {
            token[0] = -1;
          }
          return;
        }
        const float inv_s = 1.0f / total_s;
        float thread_p_sum = 0.0f;
        for (int i = 0; i < N_READS; i++) {
          if (kept[i]) {
            const float pv = probs[i] * inv_s;
            probs[i] = (isfinite(pv) && pv > 0.0f) ? pv : 0.0f;
            thread_p_sum += probs[i];
          } else {
            probs[i] = 0.0f;
          }
        }

        // 5c. Vocab-order inclusive prefix sum + inverse-CDF draw with cur_u.
        const float lane_p_excl = simd_prefix_exclusive_sum(thread_p_sum);
        const float sg_p_tot = simd_sum(thread_p_sum);
        if (lane == 0) {
          local_sum[sgid] = sg_p_tot;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sgid == 0) {
          const float v = (lane < uint(NUM_SG)) ? local_sum[lane] : 0.0f;
          local_max[lane] = simd_prefix_exclusive_sum(v);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float running = local_max[sgid] + lane_p_excl;
        uint first_hit = 0xffffffffu;
        uint last_pos = 0u;
        bool has_pos = false;
        for (int i = 0; i < N_READS; i++) {
          const uint j = uint(first + i);
          const float pv = probs[i];
          if (j < uint(V) && pv > 0.0f) {
            running += pv;
            last_pos = j;
            has_pos = true;
            if (running > cur_u && first_hit == 0xffffffffu) {
              first_hit = j;
            }
          }
        }
        const uint sg_hit = simd_min(first_hit);
        const uint sg_last = simd_max(has_pos ? (last_pos + 1u) : 0u);
        if (lane == 0) {
          local_u32[sgid] = sg_hit;
          local_u32_b[sgid] = sg_last;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sgid == 0) {
          const bool live = lane < uint(NUM_SG);
          const uint h = live ? local_u32[lane] : 0xffffffffu;
          const uint lp = live ? local_u32_b[lane] : 0u;
          const uint best_h = simd_min(h);
          const uint best_lp = simd_max(lp);
          if (lane == 0) {
            if (best_h < uint(V)) {
              out_tok[0] = int(best_h);
            } else if (best_lp > 0u) {
              out_tok[0] = int(best_lp - 1u);
            } else {
              out_tok[0] = -1;
            }
          }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        drawn_tok = out_tok[0];
      }

      if (pass == 0) {
        if (!USE_RAS || drawn_tok < 0 || drawn_tok == eos_index) {
          if (lid == 0) {
            token[0] = drawn_tok;
          }
          return;
        }
        if (lid == 0) {
          uint hit = 0u;
          for (int w = 0; w < ras_len; w++) {
            if (ras_window[w] == drawn_tok) {
              hit = 1u;
              break;
            }
          }
          ras_hit[0] = hit;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (ras_hit[0] == 0u) {
          if (lid == 0) {
            token[0] = drawn_tok;
          }
          return;
        }
      } else {
        if (lid == 0) {
          token[0] = drawn_tok;
        }
        return;
      }
    }
  }
)"
