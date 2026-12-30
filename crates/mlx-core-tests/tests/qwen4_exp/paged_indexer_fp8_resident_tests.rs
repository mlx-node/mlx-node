//! Standalone Metal GPU parity tests for the Unified Metal Indexer Kernel Bundle:
//!   - Feature A: 128 B FP8 E4M3FN index key scoring (`*_fp8` NAX + SIMD kernels,
//!     branchless zero-LUT 5-ALU decode + `scale * 256.0f` absorption, end-to-end
//!     with `qwen4_block_indexer_k_pool_store` and `mlx_paged_index_store`).
//!   - Feature B: 2D `[num_lanes, lane_res_words]` `resident_bits` for multi-lane
//!     shared-LRU `SsdKvPool` (`select_dual` + `select_dual_with_bonus` +
//!     `select_resident_only`).
//!   - Feature C: `score_resident` early-skip kernels (`score_{simd,nax}_resident[_fp8]`)
//!     + `paged_indexer_select_resident_only` 100% bit-exact parity with `select_dual.0`.
//!
//! Run with:
//!   cargo test -p mlx-core-tests --release --test qwen4_exp -- paged_indexer_fp8_resident_tests

use half::{bf16, f16};
use mlx_core::array::{DType, MxArray};
use mlx_core::kernels::qwen4::metal as km;

const HEADS: usize = 4;
const DIM: usize = 128;

/// Deterministic splitmix64 PRNG -> dyadic values for reproducible, low-cancellation test data.
fn det_dyadic_f32(len: usize, seed: u64) -> Vec<f32> {
    let mut s = seed;
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = s;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        // Signed dyadic in [-2.0, 2.0) in 1/16 steps so BF16/FP8 values stay cleanly in range.
        let q = ((z & 63) as i32) - 32;
        out.push((q as f32) * 0.0625);
    }
    out
}

/// Exact OCP FP8 E4M3FN reference value for any byte `b` (`0x7F`/`0xFF` -> NaN).
fn ref_fp8_e4m3fn_f32(b: u8) -> f32 {
    let sign = if (b & 0x80) != 0 { -1.0f32 } else { 1.0f32 };
    let v = b & 0x7F;
    if v == 0x7F {
        return f32::NAN;
    }
    let exp = (v >> 3) as i32;
    let mant = (v & 0x07) as f32;
    if exp == 0 {
        sign * (mant / 8.0f32) * 2.0f32.powi(-6) // m * 2^-9; +-0.0 when m == 0
    } else {
        sign * (1.0f32 + mant / 8.0f32) * 2.0f32.powi(exp - 7)
    }
}

/// Exact bit-level CPU mirror of `qwen4_fp8_e4m3_decode4_unscaled_h4` in `paged_indexer.metal`.
fn metal_fp8_e4m3_decode_unscaled_u16(b: u8) -> u16 {
    let bw = u16::from(b);
    let v = bw & 127u16;
    let sign_bit = (bw & 128u16) << 8;
    (v << 7) | (((v + 1u16) >> 7) << 14) | sign_bit
}

/// Deterministic valid FP8 byte codes covering normals, subnormals, negatives, and zeros
/// (never emitting 0x7F or 0xFF NaN codes).
fn det_fp8_bytes(len: usize, seed: u64) -> Vec<u8> {
    let mut s = seed;
    let mut out = Vec::with_capacity(len);
    for i in 0..len {
        s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = s;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        // Mix subnormals (0x01..0x07), moderate normals (0x18..0x48), and occasional large values.
        let mag = if i % 17 == 0 {
            (z % 8) as u8 // 0x00..0x07 (zeros + subnormals)
        } else {
            (0x18 + (z % 0x38) as u8).min(0x7E)
        };
        let sign = if ((z >> 8) & 1) != 0 && mag != 0 {
            0x80u8
        } else {
            0u8
        };
        out.push(sign | mag);
    }
    out
}

/// Convert raw FP8 byte plane into exact BF16 `MxArray` (every finite E4M3FN code is exact in BF16).
fn fp8_plane_to_bf16_and_f32(bytes: &[u8], shape: &[i64]) -> (MxArray, MxArray, Vec<f32>) {
    let f32_vals: Vec<f32> = bytes.iter().map(|&b| ref_fp8_e4m3fn_f32(b)).collect();
    let plane_fp8 = MxArray::from_uint8(bytes, shape).unwrap();
    let plane_bf16 = MxArray::from_float32(&f32_vals, shape)
        .unwrap()
        .astype(DType::BFloat16)
        .unwrap();
    // Sanity: BF16 round-trip of every finite FP8 value must be 0-ULP bit-exact.
    let rt = plane_bf16.to_float32().unwrap().to_vec();
    for (i, (&a, &b)) in f32_vals.iter().zip(rt.iter()).enumerate() {
        assert_eq!(a.to_bits(), b.to_bits(), "BF16 roundtrip mismatch at {i}");
    }
    (plane_fp8, plane_bf16, f32_vals)
}

fn build_resident_bitmap(nb: usize, mut pred: impl FnMut(usize) -> bool) -> Vec<u32> {
    let n_words = nb.div_ceil(32);
    let mut words = vec![0u32; n_words];
    for b in 0..nb {
        if pred(b) {
            words[b >> 5] |= 1u32 << (b & 31);
        }
    }
    words
}

fn cpu_is_resident(b: usize, words: &[u32]) -> bool {
    let w = b >> 5;
    w < words.len() && ((words[w] >> (b & 31)) & 1) != 0
}

#[allow(clippy::too_many_arguments)]
fn cpu_paged_indexer_block_score(
    q_row: &[f32],
    plane_f32: &[f32],
    bt_vals: &[i32],
    max_pages_per_lane: usize,
    lane_id: i32,
    rpp: usize,
    scale: f32,
    blk: usize,
) -> f32 {
    if lane_id < 0 {
        return 0.0;
    }
    let page_idx = blk / rpp;
    if page_idx >= max_pages_per_lane {
        return 0.0;
    }
    let phys_page = bt_vals[(lane_id as usize) * max_pages_per_lane + page_idx];
    if phys_page < 0 {
        return 0.0;
    }
    let slot = blk % rpp;
    let k_off = ((phys_page as usize) * rpp + slot) * DIM;
    if k_off + DIM > plane_f32.len() {
        return 0.0;
    }
    let k = &plane_f32[k_off..k_off + DIM];
    let mut sum = 0.0f32;
    for h in 0..HEADS {
        let q = &q_row[h * DIM..(h + 1) * DIM];
        let mut d = 0.0f32;
        for i in 0..DIM {
            d += q[i] * k[i];
        }
        if d > 0.0 {
            sum += d;
        }
    }
    sum * scale
}

fn cpu_score_key(v: f32) -> u32 {
    if v > 0.0 { v.to_bits() } else { 0u32 }
}

/// CPU top-k selector matching radix11 ascending output with earliest-ID tie-breaking.
fn cpu_select_topk(scores: &[f32], active: &[bool], topk: usize) -> Vec<i32> {
    let mut items: Vec<(u32, usize)> = scores
        .iter()
        .enumerate()
        .filter(|&(b, _)| active[b])
        .map(|(b, &sc)| (cpu_score_key(sc), b))
        .collect();
    if items.len() <= topk {
        let mut out: Vec<i32> = items.into_iter().map(|(_, b)| b as i32).collect();
        out.sort_unstable();
        out.resize(topk, -1);
        return out;
    }
    // Descending score key, ascending block ID tie-break.
    items.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    let mut chosen: Vec<i32> = items[..topk].iter().map(|&(_, b)| b as i32).collect();
    chosen.sort_unstable();
    chosen
}

// ============================================================================
// Test 1: Exhaustive 256-code FP8 E4M3FN decode mathematical + GPU exactness
// ============================================================================
#[test]
fn fp8_e4m3fn_256_code_decode_exact_math_and_gpu_parity() {
    // Part 1a: Exhaustive mathematical check across all 256 byte values (0x00..=0xFF).
    for byte in 0u8..=255u8 {
        let u = metal_fp8_e4m3_decode_unscaled_u16(byte);
        let h = f16::from_bits(u);
        let ref_v = ref_fp8_e4m3fn_f32(byte);
        if byte == 0x7F || byte == 0xFF {
            assert!(h.is_nan(), "byte 0x{byte:02x} must decode to half NaN");
            continue;
        }
        assert!(
            h.is_finite(),
            "byte 0x{byte:02x} decoded to non-finite half (u=0x{u:04x})"
        );
        // Check SIMD path: float(half(u)) * 256.0f == ref_v (0-ULP bit-exact, incl. -0.0).
        let simd_val = h.to_f32() * 256.0f32;
        assert_eq!(
            simd_val.to_bits(),
            ref_v.to_bits(),
            "SIMD FP8 decode mismatch at byte 0x{byte:02x}: got {simd_val} vs ref {ref_v}"
        );
        // Check NAX path: float(bfloat(half(u))) * 256.0f == ref_v (0-ULP bit-exact,
        // proving zero rounding loss and full subnormal preservation on 0x01..0x07 & 0x81..0x87!).
        let nax_bf16 = bf16::from_f32(h.to_f32());
        let nax_val = nax_bf16.to_f32() * 256.0f32;
        assert_eq!(
            nax_val.to_bits(),
            ref_v.to_bits(),
            "NAX bfloat(half(u)) FP8 decode mismatch at byte 0x{byte:02x}: got {nax_val} vs ref {ref_v}"
        );
    }

    // Spot checks for key E4M3FN landmarks.
    assert_eq!(
        f16::from_bits(metal_fp8_e4m3_decode_unscaled_u16(0x01)).to_f32() * 256.0,
        1.0 / 512.0
    );
    assert_eq!(
        f16::from_bits(metal_fp8_e4m3_decode_unscaled_u16(0x07)).to_f32() * 256.0,
        7.0 / 512.0
    );
    assert_eq!(
        f16::from_bits(metal_fp8_e4m3_decode_unscaled_u16(0x08)).to_f32() * 256.0,
        1.0 / 64.0
    );
    assert_eq!(
        f16::from_bits(metal_fp8_e4m3_decode_unscaled_u16(0x38)).to_f32() * 256.0,
        1.0
    );
    assert_eq!(
        f16::from_bits(metal_fp8_e4m3_decode_unscaled_u16(0x7E)).to_f32() * 256.0,
        448.0
    );
    assert_eq!(
        f16::from_bits(metal_fp8_e4m3_decode_unscaled_u16(0xFE)).to_f32() * 256.0,
        -448.0
    );

    // Part 1b: Exhaustive ON-GPU verification of all 254 finite FP8 codes (including all
    // 14 subnormals 0x01..0x07 and 0x81..0x87!) on BOTH SIMD (T=1) and NAX (T=4) kernels.
    // Put each byte code `b` in block `b`'s lane-0 element (rest 0x00), with q = [1, 0, ..., 0]
    // for heads 0..3 (positive codes) and q = [-1, 0, ..., 0] (negative codes) so ReLU passes
    // every single finite code without clipping!
    let rpp = 8usize;
    let num_blocks = 256usize;
    let num_pages = num_blocks / rpp;
    let mut plane_bytes = vec![0u8; num_pages * rpp * DIM];
    for code in 0u8..=255u8 {
        let valid_code = if code == 0x7F || code == 0xFF {
            0x00u8
        } else {
            code
        };
        // Put the test code in element 0 (head dot product = q[0] * val).
        plane_bytes[(code as usize) * DIM] = valid_code;
    }
    let (plane_fp8, plane_bf16, _plane_f32) =
        fp8_plane_to_bf16_and_f32(&plane_bytes, &[num_pages as i64, rpp as i64, DIM as i64]);
    let bt_vals: Vec<i32> = (0..num_pages as i32).collect();
    let bt = MxArray::from_int32(&bt_vals, &[1, num_pages as i64]).unwrap();
    let topk = 256usize;

    for &(t, sign) in &[(1usize, 1.0f32), (1, -1.0), (4, 1.0), (4, -1.0), (16, 1.0)] {
        let mut q_vals = vec![0.0f32; t * HEADS * DIM];
        for r in 0..t {
            for h in 0..HEADS {
                q_vals[(r * HEADS + h) * DIM] = sign;
            }
        }
        let iq = MxArray::from_float32(&q_vals, &[t as i64, HEADS as i64, DIM as i64])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
        let r2l = MxArray::zeros(&[t as i64], Some(DType::Int32)).unwrap();
        let nb_arr = MxArray::from_int32(&vec![num_blocks as i32; t], &[t as i64]).unwrap();

        let (ids_bf16, sc_bf16) = km::paged_indexer_select_with_scores(
            &iq,
            &plane_bf16,
            &bt,
            &r2l,
            &nb_arr,
            topk,
            num_blocks,
        )
        .unwrap()
        .expect("BF16 select_with_scores must succeed on Metal");
        let (ids_fp8, sc_fp8) = km::paged_indexer_select_with_scores(
            &iq, &plane_fp8, &bt, &r2l, &nb_arr, topk, num_blocks,
        )
        .unwrap()
        .expect("FP8 select_with_scores must succeed on Metal");

        let got_ids_bf16 = ids_bf16.to_int32().unwrap().to_vec();
        let got_ids_fp8 = ids_fp8.to_int32().unwrap().to_vec();
        let got_sc_bf16 = sc_bf16.to_float32().unwrap().to_vec();
        let got_sc_fp8 = sc_fp8.to_float32().unwrap().to_vec();

        assert_eq!(
            got_ids_fp8, got_ids_bf16,
            "T={t} sign={sign}: FP8 IDs must match BF16 bit-for-bit across all 256 codes"
        );
        for (i, (&a, &b)) in got_sc_fp8.iter().zip(got_sc_bf16.iter()).enumerate() {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "T={t} sign={sign} idx={i}: GPU FP8 score {a} (0x{:08x}) != BF16 score {b} (0x{:08x}) \
                 (checks half subnormals 0x01..0x07 & normals 0x08..0x7E are NOT flushed to zero!)",
                a.to_bits(),
                b.to_bits()
            );
        }
        // Explicitly assert subnormal 0x01 (2^-9) produced non-zero score on GPU!
        let check_code = if sign > 0.0 { 0x01usize } else { 0x81usize };
        let expected_subnorm = 4.0f32 * (1.0f32 / 512.0f32) / (DIM as f32).sqrt();
        assert!(
            (got_sc_fp8[check_code] - expected_subnorm).abs() < 1e-7,
            "T={t} sign={sign}: FP8 subnormal 0x{check_code:02x} was flushed or mis-decoded on GPU: got {} expected {expected_subnorm}",
            got_sc_fp8[check_code]
        );
    }
}

// ============================================================================
// Test 2: FP8 Index Key Scoring Parity vs BF16 (SIMD + NAX + 1-stage + 2-stage
//         + select / select_with_scores / select_dual / select_dual_with_bonus)
// ============================================================================
#[test]
fn fp8_paged_indexer_select_and_dual_parity_vs_bf16() {
    let rpp = 8usize;
    let max_nb = 4096usize;
    let num_pages = max_nb / rpp;
    let topk = 512usize;

    let plane_bytes = det_fp8_bytes(num_pages * rpp * DIM, 1009);
    let (plane_fp8, plane_bf16, _plane_f32) =
        fp8_plane_to_bf16_and_f32(&plane_bytes, &[num_pages as i64, rpp as i64, DIM as i64]);
    // Scrambled physical page table to verify paged addressing on FP8 plane.
    let bt_vals: Vec<i32> = (0..num_pages)
        .map(|i| ((i * 137 + 19) % num_pages) as i32)
        .collect();
    let bt = MxArray::from_int32(&bt_vals, &[1, num_pages as i64]).unwrap();

    // Cover SIMD (T=1, 2), NAX qres (T=4, 8), NAX m16 (T=16), multi-TG NAX (T=32),
    // dense (nb=200), 1-stage (nb=1013), and 2-stage (nb=4096).
    let cases: &[(usize, usize)] = &[
        (1, 200),
        (2, 200),
        (4, 200),
        (1, 1013),
        (2, 1013),
        (4, 1013),
        (8, 1013),
        (16, 1013),
        (1, 4096),
        (2, 4096),
        (4, 4096),
        (8, 4096),
        (16, 4096),
        (32, 4096),
    ];

    for &(t, nb) in cases {
        let iq = MxArray::from_float32(
            &det_dyadic_f32(t * HEADS * DIM, 2027 + (t * 97 + nb) as u64),
            &[t as i64, HEADS as i64, DIM as i64],
        )
        .unwrap()
        .astype(DType::BFloat16)
        .unwrap();
        let r2l = MxArray::zeros(&[t as i64], Some(DType::Int32)).unwrap();
        let nb_arr = MxArray::from_int32(&vec![nb as i32; t], &[t as i64]).unwrap();

        // 1. paged_indexer_select
        let bf16_ids = km::paged_indexer_select(&iq, &plane_bf16, &bt, &r2l, &nb_arr, topk, nb)
            .unwrap()
            .expect("BF16 select must succeed")
            .to_int32()
            .unwrap()
            .to_vec();
        let fp8_ids = km::paged_indexer_select(&iq, &plane_fp8, &bt, &r2l, &nb_arr, topk, nb)
            .unwrap()
            .expect("FP8 select must succeed")
            .to_int32()
            .unwrap()
            .to_vec();
        assert_eq!(
            fp8_ids, bf16_ids,
            "T={t} nb={nb}: FP8 paged_indexer_select must match BF16 bit-for-bit"
        );

        // 2. paged_indexer_select_with_scores (exact IDs and 0-ULP F32 scores)
        let (bf16_sids, bf16_sc) =
            km::paged_indexer_select_with_scores(&iq, &plane_bf16, &bt, &r2l, &nb_arr, topk, nb)
                .unwrap()
                .expect("BF16 select_with_scores must succeed");
        let (fp8_sids, fp8_sc) =
            km::paged_indexer_select_with_scores(&iq, &plane_fp8, &bt, &r2l, &nb_arr, topk, nb)
                .unwrap()
                .expect("FP8 select_with_scores must succeed");
        assert_eq!(
            fp8_sids.to_int32().unwrap().to_vec(),
            bf16_sids.to_int32().unwrap().to_vec(),
            "T={t} nb={nb}: FP8 select_with_scores IDs must match BF16 bit-for-bit"
        );
        let a_sc = fp8_sc.to_float32().unwrap().to_vec();
        let b_sc = bf16_sc.to_float32().unwrap().to_vec();
        for (i, (&a, &b)) in a_sc.iter().zip(b_sc.iter()).enumerate() {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "T={t} nb={nb} idx={i}: FP8 score {a} != BF16 score {b}"
            );
        }

        // 3. paged_indexer_select_dual + paged_indexer_select_dual_with_bonus
        let res_words = build_resident_bitmap(nb, |b| b >= 23 && ((b * 11 + 3) % 17) < 6);
        let res_arr = MxArray::from_uint32(&res_words, &[res_words.len() as i64]).unwrap();
        let (bf16_res, bf16_all) =
            km::paged_indexer_select_dual(&iq, &plane_bf16, &bt, &r2l, &nb_arr, &res_arr, topk, nb)
                .unwrap()
                .expect("BF16 select_dual must succeed");
        let (fp8_res, fp8_all) =
            km::paged_indexer_select_dual(&iq, &plane_fp8, &bt, &r2l, &nb_arr, &res_arr, topk, nb)
                .unwrap()
                .expect("FP8 select_dual must succeed");
        assert_eq!(
            fp8_res.to_int32().unwrap().to_vec(),
            bf16_res.to_int32().unwrap().to_vec(),
            "T={t} nb={nb}: FP8 dual.0 must match BF16 bit-for-bit"
        );
        assert_eq!(
            fp8_all.to_int32().unwrap().to_vec(),
            bf16_all.to_int32().unwrap().to_vec(),
            "T={t} nb={nb}: FP8 dual.1 must match BF16 bit-for-bit"
        );

        let (bf16_bres, bf16_ball) = km::paged_indexer_select_dual_with_bonus(
            &iq,
            &plane_bf16,
            &bt,
            &r2l,
            &nb_arr,
            &res_arr,
            topk,
            nb,
            1.25,
        )
        .unwrap()
        .expect("BF16 select_dual_with_bonus must succeed");
        let (fp8_bres, fp8_ball) = km::paged_indexer_select_dual_with_bonus(
            &iq, &plane_fp8, &bt, &r2l, &nb_arr, &res_arr, topk, nb, 1.25,
        )
        .unwrap()
        .expect("FP8 select_dual_with_bonus must succeed");
        assert_eq!(
            fp8_bres.to_int32().unwrap().to_vec(),
            bf16_bres.to_int32().unwrap().to_vec(),
            "T={t} nb={nb}: FP8 biased dual.0 must match BF16 bit-for-bit"
        );
        assert_eq!(
            fp8_ball.to_int32().unwrap().to_vec(),
            bf16_ball.to_int32().unwrap().to_vec(),
            "T={t} nb={nb}: FP8 biased dual.1 must match BF16 bit-for-bit"
        );
    }
}

// ============================================================================
// Test 3: End-to-end FP8 store (`qwen4_block_indexer_k_pool_store` AND
//         `mlx_paged_index_store`) -> FP8 `paged_indexer_select*` parity
// ============================================================================
#[test]
fn fp8_end_to_end_k_pool_store_and_paged_index_store_to_indexer_select() {
    let rpp = 8usize;
    let ratio = 4usize;
    let num_blocks = 768usize; // > topk=512 so radix11 scoring runs
    let num_pages = num_blocks / rpp;
    let topk = 512usize;

    // Step 1: Write first 512 blocks via `mlx_qwen4_block_indexer_k_pool_store` directly into
    // a uint8 FP8 plane, and remaining 256 blocks via `mlx_paged_index_store`!
    let k_pool_blocks = 512usize;
    let k_rows = MxArray::from_float32(
        &det_dyadic_f32(k_pool_blocks * ratio * DIM, 3101),
        &[(k_pool_blocks * ratio) as i64, DIM as i64],
    )
    .unwrap()
    .astype(DType::BFloat16)
    .unwrap();
    let k_norm_w = MxArray::from_float32(
        &det_dyadic_f32(DIM, 3102)
            .into_iter()
            .map(|x| 1.0 + x * 0.2)
            .collect::<Vec<_>>(),
        &[DIM as i64],
    )
    .unwrap();
    let slots_a_vals: Vec<i32> = (0..k_pool_blocks as i32).collect();
    let slots_a = MxArray::from_int32(&slots_a_vals, &[k_pool_blocks as i64]).unwrap();

    let plane_fp8_init = MxArray::zeros(
        &[num_pages as i64, rpp as i64, DIM as i64],
        Some(DType::Uint8),
    )
    .unwrap();
    let mut out_keys_raw = std::ptr::null_mut();
    let mut out_plane_raw = std::ptr::null_mut();
    let ok_kpool = unsafe {
        mlx_sys::mlx_qwen4_block_indexer_k_pool_store(
            k_rows.as_raw_ptr(),
            std::ptr::null_mut(),
            k_norm_w.as_raw_ptr(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            slots_a.as_raw_ptr(),
            plane_fp8_init.as_raw_ptr(),
            k_pool_blocks as i32,
            ratio as i32,
            0,
            64,
            10_000.0,
            1e-6,
            0.0,
            &mut out_keys_raw,
            &mut out_plane_raw,
        )
    };
    assert!(
        ok_kpool && !out_keys_raw.is_null() && !out_plane_raw.is_null(),
        "mlx_qwen4_block_indexer_k_pool_store on uint8 FP8 plane must succeed"
    );
    let _out_keys = MxArray::from_handle(out_keys_raw, "k_pool_store out_keys").unwrap();
    let plane_fp8_mid = MxArray::from_handle(out_plane_raw, "k_pool_store out_plane").unwrap();
    plane_fp8_mid.eval();

    // Step 2: Write remaining 256 blocks via `mlx_paged_index_store` into slots 512..768.
    let store_blocks = num_blocks - k_pool_blocks;
    let rows_b = MxArray::from_float32(
        &det_dyadic_f32(store_blocks * DIM, 3103),
        &[store_blocks as i64, DIM as i64],
    )
    .unwrap()
    .astype(DType::BFloat16)
    .unwrap();
    let slots_b_vals: Vec<i32> = (k_pool_blocks as i32..num_blocks as i32).collect();
    let slots_b = MxArray::from_int32(&slots_b_vals, &[store_blocks as i64]).unwrap();

    let mut out_plane2_raw = std::ptr::null_mut();
    let ok_idx_store = unsafe {
        mlx_sys::mlx_paged_index_store(
            plane_fp8_mid.as_raw_ptr(),
            rows_b.as_raw_ptr(),
            slots_b.as_raw_ptr(),
            &mut out_plane2_raw,
        )
    };
    assert!(
        ok_idx_store && !out_plane2_raw.is_null(),
        "mlx_paged_index_store on uint8 FP8 plane must succeed"
    );
    let plane_fp8 = MxArray::from_handle(out_plane2_raw, "paged_index_store out_plane").unwrap();
    plane_fp8.eval();

    // Read back raw FP8 bytes stored by the GPU kernels and verify NO NaN codes (0x7F/0xFF)
    // and build the exact BF16 dequantized reference plane.
    let raw_bytes = plane_fp8.to_uint8().unwrap().to_vec();
    assert!(
        raw_bytes.iter().all(|&b| b != 0x7F && b != 0xFF),
        "FP8 store kernels must never emit NaN codes 0x7F/0xFF"
    );
    assert!(
        raw_bytes.iter().any(|&b| b != 0),
        "FP8 plane must contain non-zero written keys"
    );
    let (_p8_copy, plane_bf16_ref, _pf32) =
        fp8_plane_to_bf16_and_f32(&raw_bytes, &[num_pages as i64, rpp as i64, DIM as i64]);

    let bt_vals: Vec<i32> = (0..num_pages as i32).collect();
    let bt = MxArray::from_int32(&bt_vals, &[1, num_pages as i64]).unwrap();
    let res_words = build_resident_bitmap(num_blocks, |b| b % 3 == 1);
    let res_arr = MxArray::from_uint32(&res_words, &[res_words.len() as i64]).unwrap();

    for &t in &[1usize, 4, 8, 16] {
        let iq = MxArray::from_float32(
            &det_dyadic_f32(t * HEADS * DIM, 3200 + t as u64),
            &[t as i64, HEADS as i64, DIM as i64],
        )
        .unwrap()
        .astype(DType::BFloat16)
        .unwrap();
        let r2l = MxArray::zeros(&[t as i64], Some(DType::Int32)).unwrap();
        let nb_arr = MxArray::from_int32(&vec![num_blocks as i32; t], &[t as i64]).unwrap();

        let (ids_ref, sc_ref) = km::paged_indexer_select_with_scores(
            &iq,
            &plane_bf16_ref,
            &bt,
            &r2l,
            &nb_arr,
            topk,
            num_blocks,
        )
        .unwrap()
        .unwrap();
        let (ids_got, sc_got) = km::paged_indexer_select_with_scores(
            &iq, &plane_fp8, &bt, &r2l, &nb_arr, topk, num_blocks,
        )
        .unwrap()
        .unwrap();
        assert_eq!(
            ids_got.to_int32().unwrap().to_vec(),
            ids_ref.to_int32().unwrap().to_vec(),
            "e2e FP8 T={t}: IDs diverged from BF16 dequantized reference"
        );
        assert_eq!(
            sc_got
                .to_float32()
                .unwrap()
                .iter()
                .map(|x| x.to_bits())
                .collect::<Vec<_>>(),
            sc_ref
                .to_float32()
                .unwrap()
                .iter()
                .map(|x| x.to_bits())
                .collect::<Vec<_>>(),
            "e2e FP8 T={t}: scores diverged from BF16 dequantized reference"
        );

        let (dual_res, _dual_all) = km::paged_indexer_select_dual(
            &iq, &plane_fp8, &bt, &r2l, &nb_arr, &res_arr, topk, num_blocks,
        )
        .unwrap()
        .unwrap();
        let res_only = km::paged_indexer_select_resident_only(
            &iq, &plane_fp8, &bt, &r2l, &nb_arr, &res_arr, topk, num_blocks,
        )
        .unwrap()
        .unwrap();
        assert_eq!(
            res_only.to_int32().unwrap().to_vec(),
            dual_res.to_int32().unwrap().to_vec(),
            "e2e FP8 T={t}: resident_only must match dual.0 bit-for-bit"
        );
    }
}

// ============================================================================
// Test 4: 2D `[num_lanes, lane_res_words]` `resident_bits` for Multi-Lane
//         Shared-LRU (`select_dual`, `select_dual_with_bonus`, CPU parity)
// ============================================================================
#[test]
fn resident_bits_2d_multi_lane_dual_and_biased_parity() {
    let rpp = 8usize;
    let topk = 512usize;
    let scale = 1.0f32 / (DIM as f32).sqrt();

    for &num_lanes in &[4usize, 8usize] {
        // Allocate distinct physical pages per lane; max_nb_all up to 4111 (triggers 2-stage!).
        let max_nb_all = 4111usize;
        let pages_per_lane = max_nb_all.div_ceil(rpp);
        // Share a pool of 2048 physical pages with distinct per-lane permutations so every
        // lane sees different keys without huge memory footprint.
        let num_phys_pages = 2048usize;
        let plane_bytes = det_fp8_bytes(num_phys_pages * rpp * DIM, 4100 + num_lanes as u64);
        let (plane_fp8, plane_bf16, plane_f32) = fp8_plane_to_bf16_and_f32(
            &plane_bytes,
            &[num_phys_pages as i64, rpp as i64, DIM as i64],
        );

        let mut bt_vals = vec![0i32; num_lanes * pages_per_lane];
        for l in 0..num_lanes {
            for p in 0..pages_per_lane {
                bt_vals[l * pages_per_lane + p] =
                    ((p * (31 + 2 * l) + l * 197 + 7) % num_phys_pages) as i32;
            }
        }
        let bt = MxArray::from_int32(&bt_vals, &[num_lanes as i64, pages_per_lane as i64]).unwrap();

        // Build distinct per-lane bitmaps covering:
        //   lane 0: 0 resident blocks (completely cold)
        //   lane 1: sparse < topk (~150 blocks, cold prefix 0..40)
        //   lane 2: dense > topk (~40% resident, trailing 1-bits past nb)
        //   lane 3: hot (~85% resident)
        //   lane 4..7 (when num_lanes == 8): varied distinct mod patterns
        let lane_res_words = max_nb_all.div_ceil(32);
        let mut res_2d_flat = vec![0u32; num_lanes * lane_res_words];
        let mut lane_nb = vec![0usize; num_lanes];
        for l in 0..num_lanes {
            let nb = match l % 4 {
                0 => 200,  // dense nb <= topk
                1 => 1013, // 1-stage non-mult32
                2 => 4111, // 2-stage non-mult32
                _ => 2600, // 2-stage
            };
            lane_nb[l] = nb;
            let row_slice = &mut res_2d_flat[l * lane_res_words..(l + 1) * lane_res_words];
            let bm = match l {
                0 => vec![0u32; lane_res_words],
                1 => build_resident_bitmap(nb, |b| b >= 40 && (b - 40) % 7 == 0),
                2 => {
                    let mut w = build_resident_bitmap(nb, |b| b >= 29 && ((b * 7 + 3) % 11) < 5);
                    let rem = nb & 31;
                    if rem != 0
                        && let Some(last) = w.last_mut()
                    {
                        *last |= !((1u32 << rem) - 1u32);
                    }
                    w
                }
                3 => build_resident_bitmap(nb, |b| b % 6 != 0),
                _ => build_resident_bitmap(nb, |b| ((b * (l + 3) + 5) % 13) < (l % 7 + 2)),
            };
            row_slice[..bm.len()].copy_from_slice(&bm);
        }
        let res_2d =
            MxArray::from_uint32(&res_2d_flat, &[num_lanes as i64, lane_res_words as i64]).unwrap();

        // Multi-row batch spanning all lanes (both contiguous lane runs for NAX and mixed rows).
        // Each lane gets 3 rows when num_lanes==8 (T=24) or 4 rows when num_lanes==4 (T=16),
        // plus one interleaved batch (T=num_lanes).
        let row_layouts: Vec<Vec<i32>> = vec![
            (0..num_lanes as i32).collect(),
            (0..num_lanes as i32)
                .flat_map(|l| std::iter::repeat_n(l, if num_lanes == 4 { 4 } else { 3 }))
                .collect(),
        ];

        for r2l_vals in row_layouts {
            let t = r2l_vals.len();
            let nb_vals: Vec<i32> = r2l_vals
                .iter()
                .map(|&l| lane_nb[l as usize] as i32)
                .collect();
            let batch_max_nb = nb_vals.iter().copied().max().unwrap() as usize;
            let iq = MxArray::from_float32(
                &det_dyadic_f32(t * HEADS * DIM, 4500 + (num_lanes * 31 + t) as u64),
                &[t as i64, HEADS as i64, DIM as i64],
            )
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
            let iq_f32 = iq.to_float32().unwrap().to_vec();
            let r2l = MxArray::from_int32(&r2l_vals, &[t as i64]).unwrap();
            let nb_arr = MxArray::from_int32(&nb_vals, &[t as i64]).unwrap();

            for &(use_fp8, bonus) in &[
                (false, 0.0f32),
                (false, 1.5f32),
                (true, 0.0f32),
                (true, 2.0f32),
            ] {
                let plane = if use_fp8 { &plane_fp8 } else { &plane_bf16 };
                let (got_res_arr, got_all_arr) = km::paged_indexer_select_dual_with_bonus(
                    &iq,
                    plane,
                    &bt,
                    &r2l,
                    &nb_arr,
                    &res_2d,
                    topk,
                    batch_max_nb,
                    bonus,
                )
                .unwrap()
                .expect("2D resident_bits select_dual_with_bonus must succeed");

                let got_res = got_res_arr.to_int32().unwrap().to_vec();
                let got_all = got_all_arr.to_int32().unwrap().to_vec();

                // Verify EVERY row against independent CPU reference using that row's lane bitmap!
                for r in 0..t {
                    let lane = r2l_vals[r] as usize;
                    let nb = nb_vals[r] as usize;
                    let lane_bm = &res_2d_flat[lane * lane_res_words..(lane + 1) * lane_res_words];
                    let q_row = &iq_f32[r * HEADS * DIM..(r + 1) * HEADS * DIM];

                    let raw_scores: Vec<f32> = (0..nb)
                        .map(|b| {
                            cpu_paged_indexer_block_score(
                                q_row,
                                &plane_f32,
                                &bt_vals,
                                pages_per_lane,
                                lane as i32,
                                rpp,
                                scale,
                                b,
                            )
                        })
                        .collect();
                    let active_res: Vec<bool> =
                        (0..nb).map(|b| cpu_is_resident(b, lane_bm)).collect();
                    let want_res = cpu_select_topk(&raw_scores, &active_res, topk);

                    let want_all = if nb <= topk {
                        let mut v: Vec<i32> = (0..nb).map(|b| b as i32).collect();
                        v.resize(topk, -1);
                        v
                    } else if bonus > 0.0 {
                        let sum_valid: f64 = raw_scores
                            .iter()
                            .filter(|s| s.is_finite())
                            .map(|&s| f64::from(s.max(0.0)))
                            .sum();
                        let mean_valid = (sum_valid / (nb as f64)) as f32;
                        let delta = bonus * mean_valid.max(0.1f32);
                        let biased: Vec<f32> = raw_scores
                            .iter()
                            .enumerate()
                            .map(|(b, &sc)| if active_res[b] { sc + delta } else { sc })
                            .collect();
                        let all_active = vec![true; nb];
                        cpu_select_topk(&biased, &all_active, topk)
                    } else {
                        let all_active = vec![true; nb];
                        cpu_select_topk(&raw_scores, &all_active, topk)
                    };

                    assert_eq!(
                        &got_res[r * topk..(r + 1) * topk],
                        want_res.as_slice(),
                        "lanes={num_lanes} T={t} r={r} lane={lane} nb={nb} fp8={use_fp8} bonus={bonus}: \
                         2D sel_res diverged from CPU reference"
                    );
                    assert_eq!(
                        &got_all[r * topk..(r + 1) * topk],
                        want_all.as_slice(),
                        "lanes={num_lanes} T={t} r={r} lane={lane} nb={nb} fp8={use_fp8} bonus={bonus}: \
                         2D sel_all diverged from CPU reference"
                    );
                }
            }
        }

        // Edge cases for 2D resident_bits:
        let iq1 = MxArray::from_float32(
            &det_dyadic_f32(2 * HEADS * DIM, 4901),
            &[2, HEADS as i64, DIM as i64],
        )
        .unwrap()
        .astype(DType::BFloat16)
        .unwrap();
        let nb2 = MxArray::from_int32(&[1024, 1024], &[2]).unwrap();

        // (a) Out-of-range lane IDs (-1 and >= num_lanes) across SIMD (T=2),
        //     same-lane NAX (T=4), and mixed-lane NAX (T=4), on BOTH BF16 and FP8
        //     planes, for `select_dual`, `select_dual_with_bonus`, `select_resident_only`
        //     (2D and 1D resident_bits), and `select_with_scores`:
        //     - NEVER read past `block_tables` (verified under `MTL_SHADER_VALIDATION=1`)
        //     - `sel_res` & 2D `select_resident_only` emit all `-1`
        //     - `sel_all` & `select_with_scores` emit deterministic `[0..topk)` with
        //       exact `0.0f` scores (earliest-ID tie-break).
        let bad_r2l = MxArray::from_int32(&[-1, num_lanes as i32], &[2]).unwrap();
        let expected_zero_tie: Vec<i32> = (0..topk as i32).collect();
        let res_1d_oob = MxArray::from_uint32(
            &build_resident_bitmap(1024, |b| b % 2 == 0),
            &[1024usize.div_ceil(32) as i64],
        )
        .unwrap();
        let expected_1d_oob_res: Vec<i32> = (0..topk as i32).map(|i| i * 2).collect();

        for (label, plane) in [("bf16", &plane_bf16), ("fp8", &plane_fp8)] {
            let (oob_res, oob_all) = km::paged_indexer_select_dual(
                &iq1, plane, &bt, &bad_r2l, &nb2, &res_2d, topk, 1024,
            )
            .unwrap()
            .expect("out-of-range lane_id must execute safely");
            assert!(
                oob_res.to_int32().unwrap().iter().all(|&id| id == -1),
                "{label}: out-of-range lane IDs must yield all -1 in sel_res"
            );
            let oob_all_vec = oob_all.to_int32().unwrap().to_vec();
            for r in 0..2 {
                assert_eq!(
                    &oob_all_vec[r * topk..(r + 1) * topk],
                    expected_zero_tie.as_slice(),
                    "{label}: SIMD T=2 OOB row {r} sel_all must be zero-score earliest-ID [0..topk)"
                );
            }

            let (oob_bres, oob_ball) = km::paged_indexer_select_dual_with_bonus(
                &iq1, plane, &bt, &bad_r2l, &nb2, &res_2d, topk, 1024, 1.5,
            )
            .unwrap()
            .expect("biased dual out-of-range lane_id must execute safely");
            assert!(
                oob_bres.to_int32().unwrap().iter().all(|&id| id == -1),
                "{label}: biased OOB sel_res must be all -1"
            );
            let oob_ball_vec = oob_ball.to_int32().unwrap().to_vec();
            for r in 0..2 {
                assert_eq!(
                    &oob_ball_vec[r * topk..(r + 1) * topk],
                    expected_zero_tie.as_slice(),
                    "{label}: biased OOB row {r} sel_all must be [0..topk)"
                );
            }

            let oob_res_only = km::paged_indexer_select_resident_only(
                &iq1, plane, &bt, &bad_r2l, &nb2, &res_2d, topk, 1024,
            )
            .unwrap()
            .expect("resident_only out-of-range lane_id must execute safely");
            assert!(
                oob_res_only.to_int32().unwrap().iter().all(|&id| id == -1),
                "{label}: out-of-range lane IDs must yield all -1 in 2D resident_only"
            );

            // 1D resident_bits forces `score_simd_resident[_fp8]` to enter `index_block_row_off`
            // on OOB lanes instead of short-circuiting on `row_words == 0`.
            let oob_res_only_1d = km::paged_indexer_select_resident_only(
                &iq1,
                plane,
                &bt,
                &bad_r2l,
                &nb2,
                &res_1d_oob,
                topk,
                1024,
            )
            .unwrap()
            .expect("1D resident_only out-of-range lane_id must execute safely");
            let oob_1d_vec = oob_res_only_1d.to_int32().unwrap().to_vec();
            for r in 0..2 {
                assert_eq!(
                    &oob_1d_vec[r * topk..(r + 1) * topk],
                    expected_1d_oob_res.as_slice(),
                    "{label}: SIMD T=2 1D resident_only OOB row {r} must yield zero-score resident IDs"
                );
            }

            // Same-lane NAX (T=4 all lane_id == num_lanes) + mixed-lane NAX (T=4).
            let iq4 = MxArray::from_float32(
                &det_dyadic_f32(4 * HEADS * DIM, 4909),
                &[4, HEADS as i64, DIM as i64],
            )
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
            let nb4 = MxArray::from_int32(&[1024; 4], &[4]).unwrap();
            let same_oob_r2l = MxArray::from_int32(&[num_lanes as i32; 4], &[4]).unwrap();
            let (nax_res, nax_all) = km::paged_indexer_select_dual(
                &iq4,
                plane,
                &bt,
                &same_oob_r2l,
                &nb4,
                &res_2d,
                topk,
                1024,
            )
            .unwrap()
            .expect("NAX same-lane OOB dual must execute safely");
            assert!(nax_res.to_int32().unwrap().iter().all(|&id| id == -1));
            let nax_all_vec = nax_all.to_int32().unwrap().to_vec();
            for r in 0..4 {
                assert_eq!(
                    &nax_all_vec[r * topk..(r + 1) * topk],
                    expected_zero_tie.as_slice(),
                    "{label}: NAX T=4 same-lane OOB row {r} sel_all must be [0..topk)"
                );
            }
            let nax_res_only_1d = km::paged_indexer_select_resident_only(
                &iq4,
                plane,
                &bt,
                &same_oob_r2l,
                &nb4,
                &res_1d_oob,
                topk,
                1024,
            )
            .unwrap()
            .expect("NAX T=4 1D resident_only same-lane OOB must execute safely");
            let nax_1d_vec = nax_res_only_1d.to_int32().unwrap().to_vec();
            for r in 0..4 {
                assert_eq!(
                    &nax_1d_vec[r * topk..(r + 1) * topk],
                    expected_1d_oob_res.as_slice(),
                    "{label}: NAX T=4 1D resident_only OOB row {r} mismatch"
                );
            }
            let (nax_sids, nax_sc) = km::paged_indexer_select_with_scores(
                &iq4,
                plane,
                &bt,
                &same_oob_r2l,
                &nb4,
                topk,
                1024,
            )
            .unwrap()
            .expect("NAX T=4 select_with_scores same-lane OOB must execute safely");
            assert!(
                nax_sc.to_float32().unwrap().iter().all(|&v| v == 0.0f32),
                "{label}: OOB lane scores must all be exact 0.0f"
            );
            let nax_sids_vec = nax_sids.to_int32().unwrap().to_vec();
            for r in 0..4 {
                assert_eq!(
                    &nax_sids_vec[r * topk..(r + 1) * topk],
                    expected_zero_tie.as_slice(),
                );
            }

            let mixed_oob_r2l =
                MxArray::from_int32(&[-1, num_lanes as i32, 0, (num_lanes + 3) as i32], &[4])
                    .unwrap();
            let (mix_res, mix_all) = km::paged_indexer_select_dual(
                &iq4,
                plane,
                &bt,
                &mixed_oob_r2l,
                &nb4,
                &res_2d,
                topk,
                1024,
            )
            .unwrap()
            .expect("NAX mixed-lane OOB dual must execute safely");
            let mix_res_vec = mix_res.to_int32().unwrap().to_vec();
            let mix_all_vec = mix_all.to_int32().unwrap().to_vec();
            for &oob_r in &[0usize, 1, 3] {
                assert!(
                    mix_res_vec[oob_r * topk..(oob_r + 1) * topk]
                        .iter()
                        .all(|&id| id == -1),
                    "{label}: mixed OOB row {oob_r} sel_res must be all -1"
                );
                assert_eq!(
                    &mix_all_vec[oob_r * topk..(oob_r + 1) * topk],
                    expected_zero_tie.as_slice(),
                    "{label}: mixed OOB row {oob_r} sel_all must be [0..topk)"
                );
            }
        }

        // (b) Empty 2D bitmap [num_lanes, 0] -> all -1 for sel_res.
        let empty_2d = MxArray::from_uint32(&[], &[num_lanes as i64, 0]).unwrap();
        let ok_r2l = MxArray::from_int32(&[0, 1], &[2]).unwrap();
        let (e_res, _) = km::paged_indexer_select_dual(
            &iq1,
            &plane_bf16,
            &bt,
            &ok_r2l,
            &nb2,
            &empty_2d,
            topk,
            1024,
        )
        .unwrap()
        .expect("empty 2D resident_bits must succeed");
        assert!(e_res.to_int32().unwrap().iter().all(|&id| id == -1));

        // (c) Shape mismatch (num_lanes + 1 != bt.shape(0)) and 3D resident_bits must be rejected cleanly.
        let wrong_lanes =
            MxArray::zeros(&[(num_lanes + 1) as i64, 4], Some(DType::Uint32)).unwrap();
        assert!(
            km::paged_indexer_select_dual(
                &iq1,
                &plane_bf16,
                &bt,
                &ok_r2l,
                &nb2,
                &wrong_lanes,
                topk,
                1024,
            )
            .unwrap()
            .is_none(),
            "2D resident_bits with mismatched shape(0) must return Ok(None)"
        );
        assert!(
            km::paged_indexer_select_resident_only(
                &iq1,
                &plane_bf16,
                &bt,
                &ok_r2l,
                &nb2,
                &wrong_lanes,
                topk,
                1024,
            )
            .unwrap()
            .is_none(),
            "resident_only with mismatched 2D shape(0) must return Ok(None)"
        );
        let bad_3d = MxArray::zeros(&[num_lanes as i64, 2, 2], Some(DType::Uint32)).unwrap();
        assert!(
            km::paged_indexer_select_resident_only(
                &iq1,
                &plane_bf16,
                &bt,
                &ok_r2l,
                &nb2,
                &bad_3d,
                topk,
                1024,
            )
            .unwrap()
            .is_none(),
            "3D resident_bits must return Ok(None)"
        );
    }
}

// ============================================================================
// Test 5: `paged_indexer_select_resident_only` 100% BIT-EXACT parity with
//         `paged_indexer_select_dual(...).0` across BF16 & FP8, 1D & 2D,
//         SIMD & NAX (T=1, 2, 4, 8, 12, 16), nb <= topk & nb = 4096,
//         sparse cold/warm/hot bitmaps, non-pow2 rpp, zero-tie, and CSE
// ============================================================================
#[test]
fn resident_only_bit_exact_parity_with_select_dual_across_all_modes() {
    let topk = 512usize;
    let max_nb = 4096usize;

    // Test both pow2 (rpp = 8) and non-pow2 (rpp = 6) page layouts.
    for &rpp in &[8usize, 6usize] {
        let pages_per_lane = max_nb.div_ceil(rpp);
        let num_lanes = 4usize;
        let num_phys_pages = pages_per_lane + 64;
        let plane_bytes = det_fp8_bytes(num_phys_pages * rpp * DIM, 5100 + rpp as u64);
        let (plane_fp8, plane_bf16, _plane_f32) = fp8_plane_to_bf16_and_f32(
            &plane_bytes,
            &[num_phys_pages as i64, rpp as i64, DIM as i64],
        );

        let mut bt_vals = vec![0i32; num_lanes * pages_per_lane];
        for l in 0..num_lanes {
            for p in 0..pages_per_lane {
                bt_vals[l * pages_per_lane + p] = ((p + l * 17) % num_phys_pages) as i32;
            }
        }
        let bt = MxArray::from_int32(&bt_vals, &[num_lanes as i64, pages_per_lane as i64]).unwrap();

        let scenarios: &[(usize, usize, &str, bool)] = &[
            // (T, nb, bitmap_kind, is_2d)
            (1, 200, "sparse_lt_topk", false),
            (4, 200, "sparse_lt_topk", false),
            (8, 200, "warm_mixed", true),
            (1, 1013, "all_cold", false),
            (1, 1013, "empty", false),
            (2, 1013, "single_res", false),
            (4, 1013, "sparse_lt_topk", false),
            (8, 1013, "warm_mixed", false),
            (12, 1013, "warm_mixed", false),
            (16, 1013, "hot_all", false),
            (1, 4096, "cold_tiles_warm_islands", false),
            (2, 4096, "warm_mixed", false),
            (4, 4096, "cold_tiles_warm_islands", false),
            (8, 4096, "warm_mixed", false),
            (16, 4096, "cold_tiles_warm_islands", false),
            (4, 4096, "warm_mixed", true),
            (8, 4096, "cold_tiles_warm_islands", true),
            (16, 4096, "warm_mixed", true),
            (8, 4096, "zero_tie_cold_prefix", false),
            (1, 4096, "zero_tie_cold_prefix", true),
        ];

        for &(t, nb, kind, is_2d) in scenarios {
            // Skip rpp=6 redundant large combos except a broad representative slice.
            if rpp == 6 && !matches!((t, nb, kind), (1, 1013, _) | (8, 4096, _) | (16, 4096, _)) {
                continue;
            }

            let iq = if kind == "zero_tie_cold_prefix" {
                MxArray::zeros(&[t as i64, HEADS as i64, DIM as i64], Some(DType::BFloat16))
                    .unwrap()
            } else {
                MxArray::from_float32(
                    &det_dyadic_f32(t * HEADS * DIM, 6000 + (rpp * 503 + t * 73 + nb) as u64),
                    &[t as i64, HEADS as i64, DIM as i64],
                )
                .unwrap()
                .astype(DType::BFloat16)
                .unwrap()
            };

            let r2l_vals: Vec<i32> = if is_2d {
                // Mix contiguous lane blocks (triggers NAX same_lane) and multi-lane rows.
                (0..t).map(|r| ((r / 2) % num_lanes) as i32).collect()
            } else {
                vec![0i32; t]
            };
            let r2l = MxArray::from_int32(&r2l_vals, &[t as i64]).unwrap();
            let nb_vals: Vec<i32> = if is_2d && nb == 4096 {
                // Ragged nb across rows (including one dense row <= topk!).
                (0..t)
                    .map(|r| match r % 4 {
                        0 => 250,
                        1 => 1013,
                        2 => 2048,
                        _ => nb as i32,
                    })
                    .collect()
            } else {
                vec![nb as i32; t]
            };
            let nb_arr = MxArray::from_int32(&nb_vals, &[t as i64]).unwrap();

            let make_bm = |lane: usize| -> Vec<u32> {
                match kind {
                    "empty" => Vec::new(),
                    "all_cold" => vec![0u32; nb.div_ceil(32)],
                    "single_res" => build_resident_bitmap(nb, |b| b == 777),
                    "sparse_lt_topk" => {
                        build_resident_bitmap(nb, |b| b >= 33 && (b + lane * 5).is_multiple_of(11))
                    }
                    "cold_tiles_warm_islands" => {
                        // Most 32-block tiles are 100% cold (`rmask == 0`); sparse warm islands
                        // with both full 4-block nibbles (`0xF`) and partial nibbles (`1..3` bits).
                        build_resident_bitmap(nb, |b| {
                            let tile = b >> 5;
                            let in_tile = b & 31;
                            if (tile + lane).is_multiple_of(5) {
                                // Full 4-block nibbles on SG 0 and 3, partial on SG 5
                                in_tile < 4
                                    || (12..16).contains(&in_tile)
                                    || in_tile == 21
                                    || in_tile == 23
                            } else if (tile + lane) % 7 == 1 {
                                in_tile.is_multiple_of(2)
                            } else {
                                false
                            }
                        })
                    }
                    "warm_mixed" => build_resident_bitmap(nb, |b| {
                        // Mix of all-cold words, partial nibbles, and full 4-block nibbles.
                        let tile = b >> 5;
                        if (tile + lane).is_multiple_of(3) {
                            false
                        } else if (tile + lane) % 3 == 1 {
                            (b & 3) != 2
                        } else {
                            true
                        }
                    }),
                    "hot_all" => build_resident_bitmap(nb, |_| true),
                    "zero_tie_cold_prefix" => {
                        build_resident_bitmap(nb, |b| b >= 64 + lane * 16 && (b % 3 == 1))
                    }
                    _ => unreachable!(),
                }
            };

            let res_arr = if is_2d {
                let words = nb.div_ceil(32);
                let mut flat = vec![0u32; num_lanes * words];
                for l in 0..num_lanes {
                    let bm = make_bm(l);
                    flat[l * words..l * words + bm.len()].copy_from_slice(&bm);
                }
                MxArray::from_uint32(&flat, &[num_lanes as i64, words as i64]).unwrap()
            } else {
                let bm = make_bm(0);
                MxArray::from_uint32(&bm, &[bm.len() as i64]).unwrap()
            };

            for &use_fp8 in &[false, true] {
                let plane = if use_fp8 { &plane_fp8 } else { &plane_bf16 };

                // Evaluate BOTH lazily in ONE `eval_arrays` batch to ALSO verify MLX CSE
                // (`is_equivalent`) never merges `select_dual` and `select_resident_only`!
                let (dual_res, dual_all) = km::paged_indexer_select_dual(
                    &iq, plane, &bt, &r2l, &nb_arr, &res_arr, topk, nb,
                )
                .unwrap()
                .expect("select_dual must succeed");
                let res_only = km::paged_indexer_select_resident_only(
                    &iq, plane, &bt, &r2l, &nb_arr, &res_arr, topk, nb,
                )
                .unwrap()
                .expect("select_resident_only must succeed");
                MxArray::eval_arrays(&[&dual_res, &dual_all, &res_only]).unwrap();

                let got_res_only = res_only.to_int32().unwrap().to_vec();
                let want_dual_res = dual_res.to_int32().unwrap().to_vec();

                assert_eq!(
                    got_res_only, want_dual_res,
                    "rpp={rpp} T={t} nb={nb} kind={kind} 2d={is_2d} fp8={use_fp8}: \
                     paged_indexer_select_resident_only MUST match paged_indexer_select_dual.0 100% bit-exact"
                );
            }
        }
    }
}
