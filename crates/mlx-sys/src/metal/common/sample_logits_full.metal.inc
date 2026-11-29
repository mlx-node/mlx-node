// Single-dispatch talker / nucleus sampler for [1, V] logits (V <= 4096):
//   1. Reads logits into F32 registers.
//   2. Masks control tokens when valid_vocab > 0 (keeps j < valid_vocab || j == eos_id).
//   3. Applies repetition penalty in registers via a 128-word threadgroup bitset
//      loaded from history (arbitrary length hist_len) when HAS_HISTORY && rep_penalty != 1.
//   4. Greedy argmax fast path when temperature <= 1e-6 (lowest index on ties).
//   5. Temperature scaling, exact 4-pass radix top_k (when 0 < top_k < V),
//      softmax, exact 8-pass 4-bit radix top_p nucleus filter (when 0 < top_p < 1)
//      with renormalization, and Threefry2x32 Gumbel-max draw (matching
//      sample_logits.metal.inc).
//
// Bound names (fast::metal_kernel):
//   logits      : const device T*          [1, V] row-contiguous
//   key         : const device uint32_t*   [2] (high word, low word)
//   history     : const device int32_t*    flat [hist_len] (read only when HAS_HISTORY)
//   hist_len    : const constant int32_t&
//   eos_id      : const constant int32_t&
//   valid_vocab : const constant int32_t&  (> 0 enables control-code masking)
//   temperature : const constant float&
//   top_k       : const constant int32_t&
//   top_p       : const constant float&
//   rep_penalty : const constant float&
//   token       : device int32_t*          [1, 1]; -1 without finite positive mass
//
// Template args: T (float / bfloat16_t / half), V (1 <= V <= 4096), HAS_HISTORY (bool).
// Grid: (TG, 1, 1); threadgroup: (TG, 1, 1) where TG = 32 * ceil(V / 128).
R"(
  {
    constexpr int N_READS = 4;
    constexpr int SIMD_SIZE = 32;
    constexpr int TG = SIMD_SIZE * ((V + N_READS * SIMD_SIZE - 1) / (N_READS * SIMD_SIZE));
    constexpr int NUM_SG = TG / SIMD_SIZE;
    constexpr uint HALF = (V + 1) / 2;
    const int lid = int(thread_position_in_threadgroup.x);
    const uint lane = thread_index_in_simdgroup;
    const uint sgid = simdgroup_index_in_threadgroup;
    const int first = lid * N_READS;

    threadgroup atomic_uint seen[128];
    threadgroup atomic_uint hist[256];
    threadgroup float sg_mass[32 * 16];
    threadgroup float bucket_totals[16];
    threadgroup uint pick[2];
    threadgroup float pick_above[1];
    threadgroup float local_max[SIMD_SIZE];
    threadgroup float local_normalizer[SIMD_SIZE];
    threadgroup float local_best[SIMD_SIZE];
    threadgroup uint local_index[SIMD_SIZE];

    // 1 & 2. Load logits into F32 registers and mask control codes.
    float ld[N_READS];
    for (int i = 0; i < N_READS; i++) {
      const int j = first + i;
      if (j < V) {
        if (valid_vocab > 0 && j >= valid_vocab && j != eos_id) {
          ld[i] = Limits<float>::min;
        } else {
          ld[i] = static_cast<float>(logits[j]);
        }
      } else {
        ld[i] = Limits<float>::min;
      }
    }

    // 3. Repetition penalty via 128-word threadgroup bitset.
    if (HAS_HISTORY && rep_penalty != 1.0f && hist_len > 0) {
      for (int w = lid; w < 128; w += TG) {
        atomic_store_explicit(&seen[w], 0u, memory_order_relaxed);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      for (int idx = lid; idx < hist_len; idx += TG) {
        const int tok = history[idx];
        if (tok >= 0 && tok < V) {
          atomic_fetch_or_explicit(
              &seen[tok >> 5], 1u << (tok & 31), memory_order_relaxed);
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      for (int i = 0; i < N_READS; i++) {
        const int j = first + i;
        if (j < V) {
          const uint word = atomic_load_explicit(&seen[j >> 5], memory_order_relaxed);
          if ((word & (1u << (j & 31))) != 0u) {
            const float v = ld[i];
            ld[i] = (v < 0.0f) ? (v * rep_penalty) : (v / rep_penalty);
          }
        }
      }
    }

    // 4. Greedy argmax fast path (lowest index on ties).
    if (temperature <= 1e-6f) {
      float best = Limits<float>::min;
      uint best_index = 0xffffffffu;
      for (int i = 0; i < N_READS; i++) {
        const uint j = uint(first + i);
        if (j < uint(V)) {
          const float v = ld[i];
          if (v > best || (v == best && j < best_index)) {
            best = v;
            best_index = j;
          }
        }
      }
      const float simd_best = simd_max(best);
      const uint simd_index = simd_min(best == simd_best ? best_index : 0xffffffffu);
      if (lane == 0) {
        local_best[sgid] = simd_best;
        local_index[sgid] = simd_index;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (sgid == 0) {
        const bool live = lane < uint(NUM_SG);
        const float value = live ? local_best[lane] : Limits<float>::min;
        const uint index = live ? local_index[lane] : 0xffffffffu;
        const float top = simd_max(value);
        const uint winner = simd_min(value == top ? index : 0xffffffffu);
        if (lane == 0) {
          token[0] = (winner == 0xffffffffu) ? 0 : int(winner);
        }
      }
      return;
    }

    // 5a. Divide by temperature.
    for (int i = 0; i < N_READS; i++) {
      if (first + i < V) {
        ld[i] = ld[i] / temperature;
      }
    }

    // 5b. Exact 4-pass radix top-k select.
    if (top_k > 0 && top_k < V) {
      uint keys[N_READS];
      for (int i = 0; i < N_READS; i++) {
        const uint bits = as_type<uint>(ld[i]);
        keys[i] = isnan(ld[i]) ? 0xffffffffu
            : (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
      }
      uint prefix = 0;
      uint mask = 0;
      uint remaining = uint(top_k);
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
          uint sum = 0;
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
      const float kth =
          as_type<float>((prefix & 0x80000000u) ? (prefix & 0x7fffffffu) : ~prefix);
      for (int i = 0; i < N_READS; i++) {
        ld[i] = ld[i] >= kth ? ld[i] : Limits<float>::min;
      }
    }

    // 5c. Softmax.
    if (sgid == 0) {
      local_max[lane] = Limits<float>::min;
      local_normalizer[lane] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float maxval = Limits<float>::finite_min;
    for (int i = 0; i < N_READS; i++) {
      maxval = (maxval < ld[i]) ? ld[i] : maxval;
    }
    maxval = simd_max(maxval);
    if (lane == 0) {
      local_max[sgid] = maxval;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgid == 0) {
      maxval = simd_max(local_max[lane]);
      if (lane == 0) {
        local_max[0] = maxval;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    maxval = local_max[0];
    float normalizer = 0.0f;
    for (int i = 0; i < N_READS; i++) {
      const float exp_x = metal::fast::exp(ld[i] - maxval);
      ld[i] = exp_x;
      normalizer += exp_x;
    }
    normalizer = simd_sum(normalizer);
    if (lane == 0) {
      local_normalizer[sgid] = normalizer;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgid == 0) {
      normalizer = simd_sum(local_normalizer[lane]);
      if (lane == 0) {
        local_normalizer[0] = normalizer;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float sum_exp = local_normalizer[0];
    if (!isfinite(sum_exp) || sum_exp <= 0.0f) {
      if (lid == 0) {
        token[0] = -1;
      }
      return;
    }
    normalizer = 1.0f / sum_exp;

    float probs[N_READS];
    for (int i = 0; i < N_READS; i++) {
      const float pv = (first + i < V) ? (ld[i] * normalizer) : 0.0f;
      probs[i] = (isfinite(pv) && pv > 0.0f) ? pv : 0.0f;
    }

    // 5d. Exact in-threadgroup 8-pass 4-bit radix top-p nucleus filter.
    // Finds the exact IEEE-754 threshold tau such that:
    //   sum_{p > tau} p < top_p  AND  sum_{p >= tau} p >= top_p
    // (always keeping the max-probability token), then renormalizes kept probs.
    if (top_p > 0.0f && top_p < 1.0f) {
      uint pkeys[N_READS];
      for (int i = 0; i < N_READS; i++) {
        pkeys[i] = probs[i] > 0.0f ? as_type<uint>(probs[i]) : 0u;
      }
      uint prefix = 0u;
      uint mask = 0u;
      float total_above = 0.0f;
      for (int shift = 28; shift >= 0; shift -= 4) {
        for (int b = 0; b < 16; b++) {
          float bsum = 0.0f;
          for (int i = 0; i < N_READS; i++) {
            if (probs[i] > 0.0f && (pkeys[i] & mask) == prefix &&
                int((pkeys[i] >> shift) & 0xfu) == b) {
              bsum += probs[i];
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
                if (acc + bm >= top_p) {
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

      const float tau = as_type<float>(prefix);
      float kept_sum = 0.0f;
      for (int i = 0; i < N_READS; i++) {
        if (probs[i] >= tau && probs[i] > 0.0f) {
          kept_sum += probs[i];
        } else {
          probs[i] = 0.0f;
        }
      }
      kept_sum = simd_sum(kept_sum);
      if (sgid == 0) {
        local_normalizer[lane] = 0.0f;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (lane == 0) {
        local_normalizer[sgid] = kept_sum;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (sgid == 0) {
        kept_sum = simd_sum(local_normalizer[lane]);
        if (lane == 0) {
          local_normalizer[0] = kept_sum;
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      const float total_kept = local_normalizer[0];
      if (!isfinite(total_kept) || total_kept <= 0.0f) {
        if (lid == 0) {
          token[0] = -1;
        }
        return;
      }
      const float inv_kept = 1.0f / total_kept;
      for (int i = 0; i < N_READS; i++) {
        probs[i] *= inv_kept;
      }
    }

    // 5e. Threefry2x32 Gumbel-max categorical draw (exact match with sample_logits.metal.inc).
    const uint k0 = key[0];
    const uint k1 = key[1];
    const uint ks[3] = {k0, k1, k0 ^ k1 ^ 0x1BD11BDAu};
    const uint rotations[2][4] = {{13, 15, 26, 6}, {17, 29, 16, 24}};
    const float below_one = as_type<float>(0x3f7fffffu);
    const float smallest = as_type<float>(0x00800000u);
    float best = Limits<float>::min;
    uint best_index = 0;
    for (int i = 0; i < N_READS; i++) {
      const uint j = uint(first + i);
      if (j < uint(V)) {
        const float p = probs[i];
        const float logit = (isfinite(p) && p > 0.0f)
            ? metal::precise::log(p)
            : Limits<float>::min;
        const bool low = j < HALF;
        uint2 v = low ? uint2(j, (V % 2 == 1 && j == HALF - 1) ? 0u : j + HALF)
                      : uint2(j - HALF, j);
        v.x += ks[0];
        v.y += ks[1];
        for (int r = 0; r < 5; r++) {
          for (int s = 0; s < 4; s++) {
            const uint rot = rotations[r % 2][s];
            v.x += v.y;
            v.y = (v.y << rot) | (v.y >> (32 - rot));
            v.y ^= v.x;
          }
          v.x += ks[(r + 1) % 3];
          v.y += ks[(r + 2) % 3] + uint(r) + 1;
        }
        float u = static_cast<float>(low ? v.x : v.y) / 4294967296.0f;
        u = u < below_one ? u : below_one;
        u = u > smallest ? u : smallest;
        const float score = -metal::precise::log(-metal::precise::log(u)) + logit;
        if (score > best) {
          best = score;
          best_index = j;
        }
      }
    }
    const float simd_best = simd_max(best);
    const uint simd_index = simd_min(best == simd_best ? best_index : 0xffffffffu);
    if (lane == 0) {
      local_best[sgid] = simd_best;
      local_index[sgid] = simd_index;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgid == 0) {
      const bool live = lane < uint(NUM_SG);
      const float value = live ? local_best[lane] : Limits<float>::min;
      const uint index = live ? local_index[lane] : 0xffffffffu;
      const float top = simd_max(value);
      const uint winner = simd_min(value == top ? index : 0xffffffffu);
      if (lane == 0) {
        token[0] = top > Limits<float>::min ? int(winner) : -1;
      }
    }
  }
)"
