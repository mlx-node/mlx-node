// Fused [optional bias] + stacked SwiGLU or PyTorch-order GLU from [..., 2 * I]:
//   a = HAS_BIAS ? T(float(stacked[..., c]) + float(bias[c])) : stacked[..., c]
//   b = HAS_BIAS ? T(float(stacked[..., I + c]) + float(bias[I + c])) : stacked[..., I + c]
//   IS_SWIGLU == true:  out = T(T(sigmoid(a) * a) * b)   // silu(gate) * up
//   IS_SWIGLU == false: out = T(a * sigmoid(b))          // first_half * sigmoid(second_half)
//
// Template args: T (float / bfloat16_t / half), IS_SWIGLU (bool), HAS_BIAS (bool).
R"(
  {
    const uint c = thread_position_in_grid.x;
    const uint uI = uint(inter);
    if (c >= uI) return;
    const uint u_rows = rows;
    const uint row_stride = threads_per_grid.y;
    const ulong stride_out = ulong(uI);
    const ulong stride_in = stride_out * 2ul;
    const T ba = HAS_BIAS ? bias[c] : T(0);
    const T bb = HAS_BIAS ? bias[c + uI] : T(0);
    for (uint r = thread_position_in_grid.y; r < u_rows; r += row_stride) {
      const ulong in_base = ulong(r) * stride_in + ulong(c);
      T a = stacked[in_base];
      T b = stacked[in_base + stride_out];
      if (HAS_BIAS) {
        a = T(float(a) + float(ba));
        b = T(float(b) + float(bb));
      }
      if (IS_SWIGLU) {
        const auto y = 1 / (1 + metal::precise::exp(metal::abs(a)));
        const T sig = T((a < T(0)) ? y : 1 - y);
        const T silu = T(sig * a);
        out[ulong(r) * stride_out + ulong(c)] = T(silu * b);
      } else {
        const auto y = 1 / (1 + metal::precise::exp(metal::abs(b)));
        const T sig = T((b < T(0)) ? y : 1 - y);
        out[ulong(r) * stride_out + ulong(c)] = T(a * sig);
      }
    }
  }
)"
