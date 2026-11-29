// Fused causal im2col + streaming history update for dense CausalConv1d.
//
// Dispatch: 3D grid (C, rows_grid, B) where rows_grid = min(max(N, H), 65535).
// Zero integer division or modulo; 100% channel-coalesced SIMD reads/writes.
// Handles N < H, N == H, and N > H in a single kernel launch.
//
// Inputs:
//   input   : [B, N, C] row-contiguous
//   history : [B, H, C] row-contiguous (only read when HAS_HISTORY is true),
//             where H = (K - 1) * DIL
//   B, N, C, K, DIL, H : int32 scalar dimensions
// Outputs:
//   out_columns      : [B * N, K * C] row-contiguous
//   out_next_history : [B, H, C] row-contiguous (last H rows of [history_or_0, input])
//
// Template args: T (float / bfloat16_t / half), HAS_HISTORY (bool).
R"(
  {
    const uint c = thread_position_in_grid.x;
    const uint uC = uint(C);
    const uint b = thread_position_in_grid.z;
    const uint uB = uint(B);
    if (c >= uC || b >= uB) return;

    const uint uN = uint(N);
    const uint uK = uint(K);
    const uint uD = uint(DIL);
    const uint uH = uint(H);
    const uint row_stride = threads_per_grid.y;
    const ulong uC_ul = ulong(uC);
    const ulong uKC_ul = ulong(uK) * uC_ul;

    const ulong b_in_base = ulong(b) * ulong(uN) * uC_ul + ulong(c);
    const ulong b_hist_base = ulong(b) * ulong(uH) * uC_ul + ulong(c);
    const ulong b_col_base = ulong(b) * ulong(uN) * uKC_ul + ulong(c);

    for (uint t = thread_position_in_grid.y; t < uN; t += row_stride) {
      const ulong col_row = b_col_base + ulong(t) * uKC_ul;
      for (uint tap = 0u; tap < uK; ++tap) {
        const uint row = t + tap * uD;
        T val;
        if (row < uH) {
          val = HAS_HISTORY ? history[b_hist_base + ulong(row) * uC_ul] : T(0);
        } else {
          val = input[b_in_base + ulong(row - uH) * uC_ul];
        }
        out_columns[col_row + ulong(tap) * uC_ul] = val;
      }
    }

    for (uint h = thread_position_in_grid.y; h < uH; h += row_stride) {
      const uint src_row = uN + h;
      T val;
      if (src_row < uH) {
        val = HAS_HISTORY ? history[b_hist_base + ulong(src_row) * uC_ul] : T(0);
      } else {
        val = input[b_in_base + ulong(src_row - uH) * uC_ul];
      }
      out_next_history[b_hist_base + ulong(h) * uC_ul] = val;
    }
  }
)"
