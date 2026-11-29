R"METAL(
constexpr int BM = 32;
constexpr int BN = 64;
constexpr int BK = 32;
constexpr int SG_M = 2;
constexpr int SG_N = 2;
constexpr int NUM_SG = SG_M * SG_N;
constexpr int TM = BM / SG_M;
constexpr int TM_F = TM / 16;
constexpr int TN = BN / SG_N;
constexpr int TN_F = TN / 16;
constexpr int PAD = 40;

const int M = x_shape[0];
const int K = x_shape[1];
const int V = int(w_meta[1]);
const device bfloat* wb = reinterpret_cast<const device bfloat*>(
    reinterpret_cast<const device uint8_t*>(w) +
    (MMAP_U8 ? size_t(w_meta[0]) : 0ul));

const uint tile = threadgroup_position_in_grid.y;
const uint begin = tile * uint(BM);
const uint end = min(begin + uint(BM), uint(M));
if (begin >= end) return;
const uint col = threadgroup_position_in_grid.x * uint(BN);

const uint sg = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint tid = sg * 32u + lane;
const short tm = short((sg / uint(SG_N)) * uint(TM));
const short tn = short((sg % uint(SG_N)) * uint(TN));
const short valid_m = short(max(0, min(TM, int(end - begin) - int(tm))));
const short valid_n = ALIGNED_N
    ? short(TN)
    : short(max(0, min(TN, V - int(col) - int(tn))));
const bool active = (valid_m > 0 && valid_n > 0);

// 2-MMA bfloat hi+lo: As_hi (2.5 KiB) + As_lo (2.5 KiB) + Ws (5.0 KiB) = 10 KiB.
// Preserves full FP32 exponent range and ~16-bit mantissa (~1e-5 accuracy).
alignas(16) threadgroup bfloat As_hi[BM * PAD];
alignas(16) threadgroup bfloat As_lo[BM * PAD];
alignas(16) threadgroup bfloat Ws[BN * PAD];

NAXTile<float, TM_F, TN_F> D;
D.clear();

const uint ar0 = tid >> 3;
const uint ac4 = tid & 7u;
const device float4* x_src0 = reinterpret_cast<const device float4*>(
    x + size_t(min(begin + ar0, uint(M - 1))) * size_t(K) + size_t(ac4 * 4u));
const device float4* x_src1 = reinterpret_cast<const device float4*>(
    x + size_t(min(begin + ar0 + 16u, uint(M - 1))) * size_t(K) + size_t(ac4 * 4u));
float4 xv0 = x_src0[0];
float4 xv1 = x_src1[0];

const uint wr = tid >> 1;
const uint whalf = tid & 1u;
const bool row_ok = ALIGNED_N || (int(col + wr) < V);
const device bfloat4* w_ptr = reinterpret_cast<const device bfloat4*>(
    wb + size_t(col + wr) * size_t(K) + size_t(whalf * 16u));

bfloat4 wv0 = bfloat4(0);
bfloat4 wv1 = bfloat4(0);
bfloat4 wv2 = bfloat4(0);
bfloat4 wv3 = bfloat4(0);
if (row_ok) {
  wv0 = w_ptr[0];
  wv1 = w_ptr[1];
  wv2 = w_ptr[2];
  wv3 = w_ptr[3];
}

for (int base = 0; base < K; base += BK) {
  if (base > 0) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  const bfloat4 hi0 = bfloat4(xv0);
  const bfloat4 lo0 = bfloat4(xv0 - float4(hi0));
  *reinterpret_cast<threadgroup bfloat4*>(As_hi + ar0 * PAD + ac4 * 4u) = hi0;
  *reinterpret_cast<threadgroup bfloat4*>(As_lo + ar0 * PAD + ac4 * 4u) = lo0;

  const bfloat4 hi1 = bfloat4(xv1);
  const bfloat4 lo1 = bfloat4(xv1 - float4(hi1));
  *reinterpret_cast<threadgroup bfloat4*>(As_hi + (ar0 + 16u) * PAD + ac4 * 4u) = hi1;
  *reinterpret_cast<threadgroup bfloat4*>(As_lo + (ar0 + 16u) * PAD + ac4 * 4u) = lo1;

  threadgroup bfloat4* w_dst =
      reinterpret_cast<threadgroup bfloat4*>(Ws + wr * PAD + whalf * 16u);
  w_dst[0] = wv0;
  w_dst[1] = wv1;
  w_dst[2] = wv2;
  w_dst[3] = wv3;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  w_ptr += 8;
  if (base + BK < K) {
    x_src0 += 8;
    x_src1 += 8;
    xv0 = x_src0[0];
    xv1 = x_src1[0];
    if (row_ok) {
      wv0 = w_ptr[0];
      wv1 = w_ptr[1];
      wv2 = w_ptr[2];
      wv3 = w_ptr[3];
    }
  }

  if (active) {
    NAXTile<bfloat, TM_F, 2> A_hi;
    NAXTile<bfloat, TM_F, 2> A_lo;
    NAXTile<bfloat, TN_F, 2> B_t;
    A_hi.template load<bfloat, PAD, 1>(As_hi + size_t(tm) * size_t(PAD));
    A_lo.template load<bfloat, PAD, 1>(As_lo + size_t(tm) * size_t(PAD));
    B_t.template load<bfloat, PAD, 1>(Ws + size_t(tn) * size_t(PAD));
    tile_matmad_nax(
        D,
        A_hi,
        metal::bool_constant<false>{},
        B_t,
        metal::bool_constant<true>{});
    tile_matmad_nax(
        D,
        A_lo,
        metal::bool_constant<false>{},
        B_t,
        metal::bool_constant<true>{});
  }
}

if (active) {
  device float* out_base =
      out + size_t(begin + uint(tm)) * size_t(V) + size_t(col + uint(tn));
  if (valid_m == TM && valid_n == TN) {
    D.store(out_base, V);
  } else {
    D.store_slice(out_base, V, short2(0, 0), short2(valid_n, valid_m));
  }
}
)METAL"