// Fused overlap-add + streaming tail carry + bias for CausalTransposeConv1d
// with kernel == 2 * stride.
//
// Dispatch: 3D grid (O, S, F_grid) where F_grid = min(F, 65535).
// Zero integer division or modulo; bias hoisted once per thread; 100%
// output-channel-coalesced SIMD reads/writes across all B >= 1.
//
// Inputs:
//   y    : [B, F, 2, S, O] row-contiguous
//   tail : [B, S, O] row-contiguous (only read when HAS_TAIL is true)
//   bias : [O] row-contiguous (only read when HAS_BIAS is true)
//   B, F, S, O : int32 scalar dimensions
// Outputs:
//   out_emit : [B, F * S, O]
//   out_tail : [B, S, O]
//
// Template args:
//   T        : float / bfloat16_t / half
//   HAS_TAIL : bool
//   HAS_BIAS : bool
//   BATCH1   : bool (B == 1 fast specialization)
R"(
  {
    const uint o = thread_position_in_grid.x;
    const uint j = thread_position_in_grid.y;
    const uint uO = uint(O);
    const uint uS = uint(S);
    if (o >= uO || j >= uS) return;

    const uint b_end = BATCH1 ? 1u : uint(B);
    const uint uF = uint(F);
    const uint f_stride = threads_per_grid.z;
    const ulong SO = ulong(uS) * ulong(uO);
    const ulong jo = ulong(j) * ulong(uO) + ulong(o);
    const float b_val = HAS_BIAS ? float(bias[o]) : 0.0f;

    for (uint b = 0u; b < b_end; ++b) {
      const ulong b_f = BATCH1 ? 0ul : ulong(b) * ulong(uF);
      const ulong b_so = BATCH1 ? jo : ulong(b) * SO + jo;
      for (uint t = thread_position_in_grid.z; t < uF; t += f_stride) {
        const ulong bf = b_f + ulong(t);
        const ulong y0_idx = (bf * 2ul) * SO + jo;
        float val = float(y[y0_idx]);
        if (t == 0u) {
          if (HAS_TAIL) {
            val += float(tail[b_so]);
          }
        } else {
          const ulong y1_prev_idx = ((bf - 1ul) * 2ul + 1ul) * SO + jo;
          val += float(y[y1_prev_idx]);
        }
        if (HAS_BIAS) {
          val = float(T(val)) + b_val;
        }
        out_emit[bf * SO + jo] = T(val);
        if (t + 1u == uF) {
          const ulong y1_last_idx = (bf * 2ul + 1ul) * SO + jo;
          out_tail[b_so] = y[y1_last_idx];
        }
      }
    }
  }
)"
