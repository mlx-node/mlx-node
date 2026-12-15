// Fused [optional bias] + scaled delta + residual add + RMSNorm:
//   d = HAS_BIAS ? T(float(delta) + float(bias[c])) : delta
//   s = HAS_SCALE ? T(float(d) * res_scale) : d
//   h = T(float(x) + float(s))
//   normed = w[c] * T(float(h) * rsqrt(mean(h^2) + eps))
//
// Emits BOTH `h_out` and `normed` so the Conformer residual stream stays exact.
// Template args: T (bfloat16_t / half / float), AXIS (int), HAS_BIAS (bool), HAS_SCALE (bool).
R"(
  {
    constexpr int N_READS = 4;
    constexpr int SIMD_SIZE = 32;
    const uint gid = thread_position_in_grid.y;
    const uint lid = thread_position_in_threadgroup.x;
    const uint lsize = threads_per_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sgid = simdgroup_index_in_threadgroup;

    threadgroup float local_inv[1];
    threadgroup float sums[SIMD_SIZE];

    const uint base = gid * AXIS;
    float acc = 0.0f;
    for (uint r = lid * N_READS; r < AXIS; r += lsize * N_READS) {
      for (int i = 0; i < N_READS; ++i) {
        uint c = r + i;
        if (c < AXIS) {
          T dv = delta[base + c];
          if (HAS_BIAS) {
            dv = T(float(dv) + float(bias[c]));
          }
          if (HAS_SCALE) {
            dv = T(float(dv) * res_scale);
          }
          T ht = T(float(x[base + c]) + float(dv));
          h_out[base + c] = ht;
          acc += float(ht) * float(ht);
        }
      }
    }
    acc = simd_sum(acc);
    if (sgid == 0) {
      sums[lane] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0) {
      sums[sgid] = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgid == 0) {
      acc = simd_sum(sums[lane]);
      if (lane == 0) {
        local_inv[0] = metal::precise::rsqrt(acc / float(AXIS) + eps);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = local_inv[0];
    for (uint r = lid * N_READS; r < AXIS; r += lsize * N_READS) {
      for (int i = 0; i < N_READS; ++i) {
        uint c = r + i;
        if (c < AXIS) {
          normed[base + c] = w[c] * T(float(h_out[base + c]) * inv);
        }
      }
    }
  }
)"
