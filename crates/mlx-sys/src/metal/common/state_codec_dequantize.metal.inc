// Per-32 symmetric int8 GDN recurrent state dequantization (Splash StateCodec
// 1.7.0+ parity), for fast::metal_kernel JIT. Inverse of
// `state_codec_quantize.metal.inc`: one simdgroup (32 lanes) per 32-element
// block, restoring `float(codes[idx]) * float(scales[block])` into float32.
// Non-finite BF16 scales (including quiet NaN 0x7fc0 produced for NaN/Inf
// blocks) explicitly emit quiet NaN (0x7fc00000u) via integer bit test so
// fast-math can never fold `0.0f * NaN` to a finite zero.
//
// Bound names (inputs are guaranteed row-contiguous by
// ensure_row_contiguous = true):
//   codes      : const device int8_t*       [..., D] (D > 0, D % 32 == 0)
//   scales     : const device bfloat16_t*   [..., D / 32]
//   num_blocks : const constant int32_t&    codes.size() / 32
//   out        : device float*              [..., D] row-major
//
// Grid: 256 threads per threadgroup (8 simdgroups = 8 blocks),
// ceil(num_blocks / 8) threadgroups along y.
R"(
  const int block = int(threadgroup_position_in_grid.y) * 8 +
      int(simdgroup_index_in_threadgroup);
  if (block >= num_blocks) {
    return;
  }
  const int lane = int(thread_index_in_simdgroup);
  const size_t idx = size_t(block) * 32 + size_t(lane);
  const bfloat16_t raw_scale = scales[block];
  const ushort sbits = as_type<ushort>(raw_scale);
  const bool non_finite = (sbits & 0x7fffu) >= 0x7f80u;
  out[idx] = non_finite
      ? as_type<float>(0x7fc00000u)
      : (float(codes[idx]) * float(raw_scale));
)"
