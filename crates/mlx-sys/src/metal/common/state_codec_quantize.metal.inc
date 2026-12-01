// Per-32 symmetric int8 GDN recurrent state quantization (Splash StateCodec
// 1.7.0+ parity), for fast::metal_kernel JIT. One simdgroup (32 lanes) per
// 32-element block along the last dimension: each lane owns 1 float32 element,
// computes unsigned bit-magnitude `as_type<uint>(val) & 0x7fffffffu` so +/-Inf
// (0x7f800000) and NaN (> 0x7f800000) strictly dominate every finite magnitude
// even under -ffast-math, reduces with `simd_max`, and emits a BF16 scale:
//   finite:     scale = bfloat16_t(as_type<float>(amax) * (1.0f / 127.0f))
//   non-finite: scale = as_type<bfloat16_t>(ushort(0x7fc0u)) (quiet NaN)
// Codes use exact IEEE division + round-to-nearest-even when finite and
// `float(scale) > 0.0f`, else 0 (matching Splash `common/state_codec.h`).
//
// Bound names (fast::metal_kernel generates the signature; inputs are
// guaranteed row-contiguous by ensure_row_contiguous = true):
//   x          : const device float*        [..., D] (D > 0, D % 32 == 0)
//   num_blocks : const constant int32_t&    x.size() / 32
//   codes      : device int8_t*             [..., D] row-major
//   scales     : device bfloat16_t*         [..., D / 32] row-major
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
  const float val = x[idx];
  const uint mag = as_type<uint>(val) & 0x7fffffffu;
  const uint amax = simd_max(mag);
  const bool is_finite = amax < 0x7f800000u;
  const bfloat16_t scale = is_finite
      ? bfloat16_t(as_type<float>(amax) * (1.0f / 127.0f))
      : as_type<bfloat16_t>(ushort(0x7fc0u));
  const float wide = float(scale);
  const bool pos_scale = is_finite && (wide > 0.0f);
  const int8_t code = pos_scale
      ? int8_t(clamp(metal::precise::rint(metal::precise::divide(val, wide)),
                     -127.0f, 127.0f))
      : int8_t(0);
  codes[idx] = code;
  if (lane == 0) {
    scales[block] = scale;
  }
)"
