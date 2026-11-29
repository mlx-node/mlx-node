// Fused SnakeBeta activation family (float32, bfloat16, float16).
// All trig and accumulation run in F32 registers using metal::precise::sin,
// then cast back to T (x.dtype()).
//
// Formula: y = x + (sin(x * alpha)^2) * inv_beta
//
// Dispatch: 2D grid (channels, rows_grid, 1) with threadgroup (tg_x, tg_y, 1).
// Zero integer division or modulo on the hot path; channel parameters
// (alpha, inv_beta, optional bias) are hoisted into registers outside the
// row loop, and adjacent SIMD lanes access contiguous channels.
//
// Template args:
//   T        : float / bfloat16_t / half (x, bias, residual, outputs)
//   P        : float / bfloat16_t / half (alpha, inv_beta)
//   HAS_BIAS : bool (for kAddBiasResidualSnakeBetaBody)

constexpr const char* kSnakeBetaBody = R"(
  {
    const uint c = thread_position_in_grid.x;
    const uint ch = uint(channels);
    if (c >= ch) return;
    const uint u_rows = rows;
    const uint row_stride = threads_per_grid.y;
    const float af = float(alpha[c]);
    const float ibf = float(inv_beta[c]);
    const ulong ch_ul = ulong(ch);
    for (uint r = thread_position_in_grid.y; r < u_rows; r += row_stride) {
      const ulong idx = ulong(r) * ch_ul + ulong(c);
      const float xf = float(x[idx]);
      const float s = metal::precise::sin(xf * af);
      y[idx] = T(xf + (s * s) * ibf);
    }
  }
)";

constexpr const char* kBiasSnakeBetaBody = R"(
  {
    const uint c = thread_position_in_grid.x;
    const uint ch = uint(channels);
    if (c >= ch) return;
    const uint u_rows = rows;
    const uint row_stride = threads_per_grid.y;
    const float bf = float(bias[c]);
    const float af = float(alpha[c]);
    const float ibf = float(inv_beta[c]);
    const ulong ch_ul = ulong(ch);
    for (uint r = thread_position_in_grid.y; r < u_rows; r += row_stride) {
      const ulong idx = ulong(r) * ch_ul + ulong(c);
      const float z = float(T(float(x[idx]) + bf));
      const float s = metal::precise::sin(z * af);
      y[idx] = T(z + (s * s) * ibf);
    }
  }
)";

constexpr const char* kAddBiasResidualSnakeBetaBody = R"(
  {
    const uint c = thread_position_in_grid.x;
    const uint ch = uint(channels);
    if (c >= ch) return;
    const uint u_rows = rows;
    const uint row_stride = threads_per_grid.y;
    const float bf = HAS_BIAS ? float(bias[c]) : 0.0f;
    const float af = float(alpha[c]);
    const float ibf = float(inv_beta[c]);
    const ulong ch_ul = ulong(ch);
    for (uint r = thread_position_in_grid.y; r < u_rows; r += row_stride) {
      const ulong idx = ulong(r) * ch_ul + ulong(c);
      float hf = float(x[idx]);
      if (HAS_BIAS) {
        hf = float(T(hf + bf));
      }
      const T ht = T(hf + float(residual[idx]));
      h_out[idx] = ht;
      const float z = float(ht);
      const float s = metal::precise::sin(z * af);
      y_out[idx] = T(z + (s * s) * ibf);
    }
  }
)";
