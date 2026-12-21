// Fused sandwich norm boundary:
//   h      = T(float(x) + float(w_post * T(float(delta) * rsqrt(mean(delta^2) + eps_post))))
//   normed = w_pre * T(float(h) * rsqrt(mean(h^2) + eps_pre))
//
// Emits BOTH outputs (`h_out`, `normed`) in one threadgroup dispatch so the
// residual stream stays bit-accurate to separate RMSNorm -> Add -> RMSNorm.
// When `AXIS <= 8192` (covering Muse-Glimmer `H = 6656`), `lsize <= 1024` with
// `N_READS = 8` keeps `delta` (pass 1 -> 2) and `h` (pass 2 -> 3) in a single
// register array so neither `delta` nor `h_out` is ever re-read from DRAM.
// Template args: T (bfloat16_t / half / float), AXIS (int).
R"(
  {
    constexpr int N_READS = 8;
    constexpr int SIMD_SIZE = 32;
    const uint gid = thread_position_in_grid.y;
    const uint lid = thread_position_in_threadgroup.x;
    const uint lsize = threads_per_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sgid = simdgroup_index_in_threadgroup;

    threadgroup float local_inv_post[1];
    threadgroup float local_inv_pre[1];
    threadgroup float sums[SIMD_SIZE];

    const ulong base = ulong(gid) * ulong(AXIS);
    float acc_delta = 0.0f;
    T cached[N_READS];

    if (AXIS <= 8192) {
      const uint r = lid * N_READS;
      if (r + N_READS <= uint(AXIS)) {
        for (int i = 0; i < N_READS; ++i) {
          uint c = r + i;
          T dv = delta[base + ulong(c)];
          cached[i] = dv;
          float df = float(dv);
          acc_delta += df * df;
        }
      } else {
        for (int i = 0; i < N_READS; ++i) {
          uint c = r + i;
          if (c < uint(AXIS)) {
            T dv = delta[base + ulong(c)];
            cached[i] = dv;
            float df = float(dv);
            acc_delta += df * df;
          }
        }
      }
    } else {
      for (uint r = lid * N_READS; r < uint(AXIS); r += lsize * N_READS) {
        for (int i = 0; i < N_READS; ++i) {
          uint c = r + i;
          if (c < uint(AXIS)) {
            float df = float(delta[base + ulong(c)]);
            acc_delta += df * df;
          }
        }
      }
    }

    acc_delta = simd_sum(acc_delta);
    if (sgid == 0) {
      sums[lane] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0) {
      sums[sgid] = acc_delta;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgid == 0) {
      acc_delta = simd_sum(sums[lane]);
      if (lane == 0) {
        local_inv_post[0] =
            metal::precise::rsqrt(acc_delta / float(AXIS) + eps_post);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_post = local_inv_post[0];

    float acc_h = 0.0f;
    if (AXIS <= 8192) {
      const uint r = lid * N_READS;
      if (r + N_READS <= uint(AXIS)) {
        for (int i = 0; i < N_READS; ++i) {
          uint c = r + i;
          T post_v = w_post[c] * T(float(cached[i]) * inv_post);
          T ht = T(float(x[base + ulong(c)]) + float(post_v));
          h_out[base + ulong(c)] = ht;
          cached[i] = ht;
          float hf = float(ht);
          acc_h += hf * hf;
        }
      } else {
        for (int i = 0; i < N_READS; ++i) {
          uint c = r + i;
          if (c < uint(AXIS)) {
            T post_v = w_post[c] * T(float(cached[i]) * inv_post);
            T ht = T(float(x[base + ulong(c)]) + float(post_v));
            h_out[base + ulong(c)] = ht;
            cached[i] = ht;
            float hf = float(ht);
            acc_h += hf * hf;
          }
        }
      }
    } else {
      for (uint r = lid * N_READS; r < uint(AXIS); r += lsize * N_READS) {
        for (int i = 0; i < N_READS; ++i) {
          uint c = r + i;
          if (c < uint(AXIS)) {
            T post_v =
                w_post[c] * T(float(delta[base + ulong(c)]) * inv_post);
            T ht = T(float(x[base + ulong(c)]) + float(post_v));
            h_out[base + ulong(c)] = ht;
            float hf = float(ht);
            acc_h += hf * hf;
          }
        }
      }
    }

    acc_h = simd_sum(acc_h);
    if (sgid == 0) {
      sums[lane] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0) {
      sums[sgid] = acc_h;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgid == 0) {
      acc_h = simd_sum(sums[lane]);
      if (lane == 0) {
        local_inv_pre[0] =
            metal::precise::rsqrt(acc_h / float(AXIS) + eps_pre);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_pre = local_inv_pre[0];

    if (AXIS <= 8192) {
      const uint r = lid * N_READS;
      if (r + N_READS <= uint(AXIS)) {
        for (int i = 0; i < N_READS; ++i) {
          uint c = r + i;
          normed[base + ulong(c)] = w_pre[c] * T(float(cached[i]) * inv_pre);
        }
      } else {
        for (int i = 0; i < N_READS; ++i) {
          uint c = r + i;
          if (c < uint(AXIS)) {
            normed[base + ulong(c)] = w_pre[c] * T(float(cached[i]) * inv_pre);
          }
        }
      }
    } else {
      for (uint r = lid * N_READS; r < uint(AXIS); r += lsize * N_READS) {
        for (int i = 0; i < N_READS; ++i) {
          uint c = r + i;
          if (c < uint(AXIS)) {
            normed[base + ulong(c)] =
                w_pre[c] * T(float(h_out[base + ulong(c)]) * inv_pre);
          }
        }
      }
    }
  }
)"
