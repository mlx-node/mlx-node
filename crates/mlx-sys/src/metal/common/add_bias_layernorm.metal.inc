// Fused residual-add (+ optional bias) + LayerNorm:
//   with_bias = HAS_BIAS ? T(float(x) + float(bias[c])) : x
//   h = T(float(with_bias) + float(res))
//   normed = HAS_LN_BIAS
//       ? (w[c] * T((float(h) - mean) * rsqrt(var + eps)) + ln_bias[c])
//       : (w[c] * T((float(h) - mean) * rsqrt(var + eps)))
// Emits both h_out and normed in one Metal dispatch without re-reading h_out
// from memory (all N_READS=4 elements per thread remain in F32 registers for
// exact two-pass mean and variance reductions).
//
// Contract: AXIS <= 4096, rows <= 65535, T in {float, bfloat16_t, half}.
// Grid: (lsize, rows, 1), threadgroup: (lsize, 1, 1), where
//   lsize = ceil(ceil(AXIS / 4) / 32) * 32 <= 1024.
R"(
  {
    constexpr int N_READS = 4;
    constexpr int SIMD_SIZE = 32;
    const uint gid = thread_position_in_grid.y;
    const uint lid = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sgid = simdgroup_index_in_threadgroup;

    threadgroup float local_scalar[1];
    threadgroup float sums[SIMD_SIZE];

    const ulong base = ulong(gid) * ulong(AXIS);
    const uint first = lid * N_READS;
    float ld[N_READS];
    float sum_acc = 0.0f;
    for (int i = 0; i < N_READS; ++i) {
      const uint c = first + i;
      if (c < uint(AXIS)) {
        float hf = float(x[base + c]);
        if (HAS_BIAS) {
          hf = float(T(hf + float(bias[c])));
        }
        const T ht = T(hf + float(res[base + c]));
        h_out[base + c] = ht;
        const float hv = float(ht);
        ld[i] = hv;
        sum_acc += hv;
      } else {
        ld[i] = 0.0f;
      }
    }

    sum_acc = simd_sum(sum_acc);
    if (sgid == 0) {
      sums[lane] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0) {
      sums[sgid] = sum_acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgid == 0) {
      const float total = simd_sum(sums[lane]);
      sums[lane] = 0.0f;
      if (lane == 0) {
        local_scalar[0] = total / float(AXIS);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float mean = local_scalar[0];

    float var_acc = 0.0f;
    for (int i = 0; i < N_READS; ++i) {
      const uint c = first + i;
      if (c < uint(AXIS)) {
        const float d = ld[i] - mean;
        ld[i] = d;
        var_acc += d * d;
      }
    }
    var_acc = simd_sum(var_acc);
    if (lane == 0) {
      sums[sgid] = var_acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgid == 0) {
      const float total_var = simd_sum(sums[lane]);
      if (lane == 0) {
        local_scalar[0] = metal::precise::rsqrt(total_var / float(AXIS) + eps);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = local_scalar[0];

    for (int i = 0; i < N_READS; ++i) {
      const uint c = first + i;
      if (c < uint(AXIS)) {
        const T norm_t = static_cast<T>(ld[i] * inv);
        normed[base + c] = HAS_LN_BIAS
            ? (w[c] * norm_t + ln_bias[c])
            : (w[c] * norm_t);
      }
    }
  }
)"
