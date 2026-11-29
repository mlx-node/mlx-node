// Fused SwiGLU directly from a stacked [..., 2 * I] gate|up tensor:
//   out[..., c] = sigmoid(gate_up[..., c]) * gate_up[..., c] * gate_up[..., I + c]
//
// Uses MLX's exact Sigmoid formula (`y = 1 / (1 + precise::exp(abs(g)));
// sig = g < 0 ? y : 1 - y`) and T-typed multiplications so output matches
// `sigmoid(gate) * gate * up` bit-for-bit across float32, float16, and bfloat16,
// with zero Split copies, zero Broadcast nodes, zero integer divisions, and
// 100% coalesced channel reads/writes.
//
// Dispatch: 2D grid (I, rows_grid, 1) where rows_grid = min(rows, 65535).
//
// Inputs:
//   gate_up : [..., 2 * I] row-contiguous
//   inter   : int32 scalar I
//   rows    : uint32 scalar number of rows
// Output:
//   out     : [..., I] row-contiguous
//
// Template args:
//   T : float / bfloat16_t / half
R"(
  {
    const uint c = thread_position_in_grid.x;
    const uint uI = uint(inter);
    if (c >= uI) return;
    const uint u_rows = rows;
    const uint row_stride = threads_per_grid.y;
    const ulong stride_out = ulong(uI);
    const ulong stride_in = stride_out * 2ul;
    for (uint r = thread_position_in_grid.y; r < u_rows; r += row_stride) {
      const ulong in_base = ulong(r) * stride_in + ulong(c);
      const T g = gate_up[in_base];
      const T u = gate_up[in_base + stride_out];
      const auto y = 1 / (1 + metal::precise::exp(metal::abs(g)));
      const T sig = T((g < T(0)) ? y : 1 - y);
      const T silu = T(sig * g);
      out[ulong(r) * stride_out + ulong(c)] = T(silu * u);
    }
  }
)"
