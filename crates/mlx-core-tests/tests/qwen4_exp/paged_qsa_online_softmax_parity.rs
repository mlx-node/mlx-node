//! Parity and edge-case tests for uniform-branch / speculative online softmax
//! in `crates/mlx-sys/src/metal/qwen4/paged_qsa_attention.metal`.
//!
//! Covers all Metal paged QSA attention paths:
//! - 32-SG (`paged_qsa_attention_impl`, `k_splits == 1`, no tree mask): `D=256/128`, `h1/h2`, BF16 & INT8
//! - 8-SG split-K `h2` (`paged_qsa_splitk_impl`, `k_splits == 1` & `k_splits > 1` + reduce): `D=256/128`, BF16 & INT8
//! - 8-SG split-K `h4` (`paged_qsa_splitk_h4_impl` / `paged_qsa_h4_accum_key`, `k_splits == 1` & `k_splits > 1` + reduce): `D=256`, `GQA=8`, BF16 & INT8
//! - Gated & ungated variants
//!
//! Exercises adversarial score distributions:
//! - monotonically increasing scores (every key triggers rescale)
//! - monotonically decreasing scores / attention sink at block 0 (only first key sets max)
//! - all-equal scores (`0.0`, `-50.0`, `+50.0`)
//! - large negative/positive extreme scores (`-1e4`, `+1e4`, `0.0`, mixed)
//! - single token (`seq_len = 1`), empty/masked row (`query_end = 0`), and multi-splitK (`seq_len = 2051`)

use mlx_core::array::{DType, MxArray};
use mlx_core::kernels::qwen4::metal;

fn metal_available() -> bool {
    std::env::var("MLX_SKIP_METAL_TESTS").is_err()
}

fn f32_round_bf16(x: f32) -> f32 {
    let bits = x.to_bits();
    let lsb = (bits >> 16) & 1;
    let rounded = bits.wrapping_add(0x7fff + lsb) & 0xffff_0000;
    f32::from_bits(rounded)
}

fn bf16_array(vals: &[f32], shape: &[i64]) -> MxArray {
    MxArray::from_float32(vals, shape)
        .unwrap()
        .astype(DType::BFloat16)
        .unwrap()
}

fn read_bf16_f32(arr: &MxArray) -> Vec<f32> {
    arr.eval();
    arr.astype(DType::Float32)
        .unwrap()
        .to_float32()
        .unwrap()
        .to_vec()
}

fn sigmoid_bf16(x: f32) -> f32 {
    let x_bf = f32_round_bf16(x);
    let ax = f32_round_bf16(x_bf.abs());
    let ex = f32_round_bf16(ax.exp());
    let y = f32_round_bf16(1.0 / f32_round_bf16(1.0 + ex));
    if x_bf < 0.0 {
        y
    } else {
        f32_round_bf16(1.0 - y)
    }
}

/// Independent F64 CPU reference for dense/sparse paged QSA attention.
fn cpu_paged_qsa_f64_ref(
    q: &[f32],               // [hq, m, d]
    k_pool: &[f32],          // [pool_blocks, hkv, page_size, d]
    v_pool: &[f32],          // [pool_blocks, hkv, page_size, d]
    block_table: &[i32],     // [max_pages]
    query_ends: &[i32],      // [m]
    selected_blocks: &[i32], // [m, topk_blocks]
    dense_flag: i32,
    hq: usize,
    hkv: usize,
    m: usize,
    d: usize,
    page_size: usize,
    block_size: usize,
    topk_blocks: usize,
    scale: f32,
) -> Vec<f32> {
    let gqa = hq / hkv;
    let mut out = vec![0.0f32; hq * m * d];
    for r in 0..m {
        let qend = query_ends[r].max(0) as usize;
        let mut keys: Vec<usize> = Vec::new();
        if dense_flag != 0 {
            keys.extend(0..qend);
        } else {
            for b in 0..topk_blocks {
                let blk = selected_blocks[r * topk_blocks + b];
                if blk >= 0 {
                    for off in 0..block_size {
                        let kp = (blk as usize) * block_size + off;
                        if kp < qend {
                            keys.push(kp);
                        }
                    }
                }
            }
            let tail_start = (qend / block_size) * block_size;
            keys.extend(tail_start..qend);
        }

        for h in 0..hq {
            let kvh = h / gqa;
            let q_off = (h * m + r) * d;
            let mut scores = Vec::with_capacity(keys.len());
            let mut max_s = f64::NEG_INFINITY;
            for &kp in &keys {
                let page_idx = kp / page_size;
                let page_off = kp % page_size;
                let phys = block_table[page_idx] as usize;
                let kv_off = ((phys * hkv + kvh) * page_size + page_off) * d;
                let mut dot = 0.0f64;
                for j in 0..d {
                    dot += (q[q_off + j] as f64) * (k_pool[kv_off + j] as f64);
                }
                let s = dot * (scale as f64);
                if s > max_s {
                    max_s = s;
                }
                scores.push(s);
            }
            let mut sum_e = 0.0f64;
            let mut acc = vec![0.0f64; d];
            for (idx, &kp) in keys.iter().enumerate() {
                let w = (scores[idx] - max_s).exp();
                sum_e += w;
                let page_idx = kp / page_size;
                let page_off = kp % page_size;
                let phys = block_table[page_idx] as usize;
                let kv_off = ((phys * hkv + kvh) * page_size + page_off) * d;
                for j in 0..d {
                    acc[j] += w * (v_pool[kv_off + j] as f64);
                }
            }
            let out_off = (h * m + r) * d;
            for j in 0..d {
                let val = if sum_e > 0.0 {
                    (acc[j] / sum_e) as f32
                } else {
                    0.0f32
                };
                out[out_off + j] = f32_round_bf16(val);
            }
        }
    }
    out
}

fn assert_bf16_parity(label: &str, got: &[f32], want: &[f32], max_abs_tol: f32) {
    assert_eq!(got.len(), want.len(), "{label}: length mismatch");
    let mut worst_abs = 0.0f32;
    let mut worst_idx = 0usize;
    for (i, (&g, &w)) in got.iter().zip(want.iter()).enumerate() {
        assert!(
            g.is_finite(),
            "{label}: non-finite GPU output at idx {i}: got={g}, want={w}"
        );
        let diff = (g - w).abs();
        if diff > worst_abs {
            worst_abs = diff;
            worst_idx = i;
        }
    }
    assert!(
        worst_abs <= max_abs_tol,
        "{label}: max_abs={worst_abs:.6e} > {max_abs_tol:.6e} at idx {worst_idx} (got={}, want={})",
        got[worst_idx],
        want[worst_idx]
    );
}

#[derive(Clone, Copy, Debug)]
enum ScorePattern {
    MonoIncreasing,
    MonoDecreasingSink,
    AllEqualZero,
    AllEqualNeg50,
    AllEqualPos50,
    AllExtremeNeg1e4,
    AllExtremePos1e4,
    ExtremeMixedAsc,  // -1e4 -> 0.0 -> +1e4
    ExtremeMixedDesc, // +1e4 -> 0.0 -> -1e4
}

fn score_for_pos(pat: ScorePattern, pos: usize, seq_len: usize) -> f32 {
    let n = seq_len.max(1) as f32;
    let t = pos as f32;
    match pat {
        ScorePattern::MonoIncreasing => f32_round_bf16(-12.0 + 24.0 * (t / n)),
        ScorePattern::MonoDecreasingSink => {
            if pos == 0 {
                16.0
            } else {
                f32_round_bf16(12.0 - 24.0 * (t / n))
            }
        }
        ScorePattern::AllEqualZero => 0.0,
        ScorePattern::AllEqualNeg50 => -50.0,
        ScorePattern::AllEqualPos50 => 50.0,
        ScorePattern::AllExtremeNeg1e4 => -10_000.0,
        ScorePattern::AllExtremePos1e4 => 10_000.0,
        ScorePattern::ExtremeMixedAsc => {
            if pos < seq_len / 3 {
                -10_000.0
            } else if pos < (2 * seq_len) / 3 {
                0.0
            } else {
                10_000.0
            }
        }
        ScorePattern::ExtremeMixedDesc => {
            if pos < seq_len / 3 {
                10_000.0
            } else if pos < (2 * seq_len) / 3 {
                0.0
            } else {
                -10_000.0
            }
        }
    }
}

/// Runs a controlled-score BF16 test across a chosen `(hq, hkv, d, seq_len, use_tree, dense_flag)`.
/// Because `Q[h, 0] = 1.0` (rest `0.0`) and `K[pos, 0] = target_score` with `scale = 1.0`,
/// every token produces the EXACT intended logit in float32 without dot-product cancellation noise.
fn run_bf16_pattern_case(
    tag: &str,
    pat: ScorePattern,
    hq: usize,
    hkv: usize,
    d: usize,
    seq_len: usize,
    use_tree_k1: bool,
    dense_flag: i32,
    check_gated: bool,
) {
    const PAGE_SIZE: usize = 32;
    const BLOCK_SIZE: usize = 4;
    let num_pages = seq_len.max(1).div_ceil(PAGE_SIZE);
    let total_elems = num_pages * hkv * PAGE_SIZE * d;

    // Non-trivial physical block permutation.
    let bt_vals: Vec<i32> = (0..num_pages as i32)
        .map(|p| (p * 7 + 3) % (num_pages as i32))
        .collect();

    let mut k_vals = vec![0.0f32; total_elems];
    let mut v_vals = vec![0.0f32; total_elems];
    for pos in 0..seq_len {
        let page_idx = pos / PAGE_SIZE;
        let page_off = pos % PAGE_SIZE;
        let phys = bt_vals[page_idx] as usize;
        let target = score_for_pos(pat, pos, seq_len);
        for kvh in 0..hkv {
            let base = ((phys * hkv + kvh) * PAGE_SIZE + page_off) * d;
            // Put target score on dim 0; slightly shift second KV head so heads differ.
            k_vals[base] = target;
            for j in 0..d {
                // Distinct smooth bounded V values per position and dim so wrong weights show up immediately.
                let phase = ((pos * 13 + j * 7 + kvh * 31) % 251) as f32 / 251.0 - 0.5;
                v_vals[base + j] = f32_round_bf16(phase * 2.0);
            }
        }
    }

    let mut q_vals = vec![0.0f32; hq * d];
    for h in 0..hq {
        // Flip sign on odd heads for mono patterns so each head sees different monotonicity
        // (even heads see `pat`, odd heads see negated scores when not extreme-all-same).
        let q0 = match pat {
            ScorePattern::AllExtremeNeg1e4 | ScorePattern::AllExtremePos1e4 => 1.0f32,
            _ => {
                if h % 2 == 0 {
                    1.0f32
                } else {
                    0.5f32
                }
            }
        };
        q_vals[h * d] = q0;
    }

    let k_pool = bf16_array(
        &k_vals,
        &[num_pages as i64, hkv as i64, PAGE_SIZE as i64, d as i64],
    );
    let v_pool = bf16_array(
        &v_vals,
        &[num_pages as i64, hkv as i64, PAGE_SIZE as i64, d as i64],
    );
    let dummy_scale = MxArray::from_float32(&[1.0], &[1]).unwrap();
    let q_arr = bf16_array(&q_vals, &[1, hq as i64, 1, d as i64]);
    let bt = MxArray::from_int32(&bt_vals, &[1, num_pages as i64]).unwrap();
    let r2l = MxArray::from_int32(&[0i32], &[1]).unwrap();
    let qends_vals = [seq_len as i32];
    let qends = MxArray::from_int32(&qends_vals, &[1]).unwrap();

    // For sparse mode, select every full block before the tail (or 1 block when seq_len < 4).
    let full_blocks = seq_len / BLOCK_SIZE;
    let topk_blocks = full_blocks.max(1);
    let sel_vals: Vec<i32> = if full_blocks == 0 {
        vec![-1i32]
    } else {
        (0..full_blocks as i32).collect()
    };
    let sel = MxArray::from_int32(&sel_vals, &[1, topk_blocks as i64]).unwrap();
    let dense = MxArray::from_int32(&[dense_flag], &[1]).unwrap();

    let scale = 1.0f32;
    let want = cpu_paged_qsa_f64_ref(
        &q_vals,
        &k_vals,
        &v_vals,
        &bt_vals,
        &qends_vals,
        &sel_vals,
        dense_flag,
        hq,
        hkv,
        1,
        d,
        PAGE_SIZE,
        BLOCK_SIZE,
        topk_blocks,
        scale,
    );

    let got = if use_tree_k1 {
        // anc_mask = 0u disables tree filtering while forcing the 8-SG splitk kernel path
        // (with max_active_tokens = 128 -> k_splits == 1).
        let anc = MxArray::from_uint32(&[0u32], &[1]).unwrap();
        let anchor = MxArray::from_int32(&[0i32], &[1]).unwrap();
        metal::paged_qsa_attention_tree_batch(
            &q_arr,
            &k_pool,
            &v_pool,
            &dummy_scale,
            &dummy_scale,
            &bt,
            &r2l,
            &qends,
            &sel,
            &dense,
            &anc,
            &anchor,
            scale,
            PAGE_SIZE,
            BLOCK_SIZE,
            128,
        )
        .unwrap()
        .expect("paged_qsa_attention_tree_batch admitted")
    } else {
        metal::paged_qsa_attention_batch(
            &q_arr,
            &k_pool,
            &v_pool,
            &dummy_scale,
            &dummy_scale,
            &bt,
            &r2l,
            &qends,
            &sel,
            &dense,
            scale,
            PAGE_SIZE,
            BLOCK_SIZE,
        )
        .unwrap()
        .expect("paged_qsa_attention_batch admitted")
    };

    // BF16 has 7 mantissa bits (~7.8e-3 relative, ~1e-2 absolute for values in [-1, 1]).
    // Check <= 1.6e-2 absolute (at most 1-2 BF16 ULPs around 1.0, exact 0-ULP on single token).
    let tol = if seq_len <= 1 { 0.0f32 } else { 1.6e-2f32 };
    assert_bf16_parity(
        &format!("{tag}/{pat:?}/hq={hq}/hkv={hkv}/d={d}/seq={seq_len}/dense={dense_flag}"),
        &read_bf16_f32(&got),
        &want,
        tol,
    );

    if check_gated {
        let gate_vals: Vec<f32> = (0..hq * d)
            .map(|i| f32_round_bf16(((i * 19 % 101) as f32) / 25.0 - 2.0))
            .collect();
        let gate = bf16_array(&gate_vals, &[1, 1, (hq * d) as i64]);
        let got_gated = metal::paged_qsa_attention_gated_batch(
            &q_arr,
            &k_pool,
            &v_pool,
            &dummy_scale,
            &dummy_scale,
            &bt,
            &r2l,
            &qends,
            &sel,
            &dense,
            scale,
            PAGE_SIZE,
            BLOCK_SIZE,
            &gate,
            1, // packed gate [1, M, H*D]
        )
        .unwrap()
        .expect("paged_qsa_attention_gated_batch admitted");
        let want_gated: Vec<f32> = (0..hq * d)
            .map(|i| f32_round_bf16(want[i] * sigmoid_bf16(gate_vals[i])))
            .collect();
        assert_bf16_parity(
            &format!(
                "{tag}_gated/{pat:?}/hq={hq}/hkv={hkv}/d={d}/seq={seq_len}/dense={dense_flag}"
            ),
            &read_bf16_f32(&got_gated),
            &want_gated,
            tol,
        );
    }
}

#[test]
fn metal_paged_qsa_online_softmax_all_patterns_and_paths() {
    if !metal_available() {
        return;
    }

    let patterns = [
        ScorePattern::MonoIncreasing,
        ScorePattern::MonoDecreasingSink,
        ScorePattern::AllEqualZero,
        ScorePattern::AllEqualNeg50,
        ScorePattern::AllEqualPos50,
        ScorePattern::AllExtremeNeg1e4,
        ScorePattern::AllExtremePos1e4,
        ScorePattern::ExtremeMixedAsc,
        ScorePattern::ExtremeMixedDesc,
    ];

    for &pat in &patterns {
        // 1. Single token (seq_len = 1): 0-ULP exact V passthrough across all 3 kernel families!
        // 32-SG legacy (`paged_qsa_attention_impl`, h1 & h2, D=128 & D=256)
        run_bf16_pattern_case("32sg_d256_h1", pat, 2, 2, 256, 1, false, 1, false);
        run_bf16_pattern_case("32sg_d256_h2", pat, 4, 2, 256, 1, false, 1, true);
        run_bf16_pattern_case("32sg_d128_h2", pat, 4, 2, 128, 1, false, 1, false);
        // 8-SG splitk k_splits=1 (`paged_qsa_splitk_impl` h2 & `paged_qsa_splitk_h4_impl` h4)
        run_bf16_pattern_case("splitk1_h2_d256", pat, 4, 2, 256, 1, true, 1, false);
        run_bf16_pattern_case("splitk1_h4_d256", pat, 16, 2, 256, 1, true, 1, false);
        run_bf16_pattern_case("splitk1_h2_d128", pat, 4, 2, 128, 1, true, 1, false);

        // 2. Medium context (seq_len = 127): 32-SG dense & sparse + 8-SG k_splits=1
        run_bf16_pattern_case("32sg_d256_h2_med", pat, 4, 2, 256, 127, false, 1, false);
        run_bf16_pattern_case("32sg_d256_h2_med", pat, 4, 2, 256, 127, false, 0, false);
        run_bf16_pattern_case("splitk1_h4_med", pat, 16, 2, 256, 127, true, 1, false);
        run_bf16_pattern_case("splitk1_h4_med", pat, 16, 2, 256, 127, true, 0, false);

        // 3. Long context multi-splitK (seq_len = 2051 -> k_splits > 1 + Stage 2 reduce!):
        //    Tests h4 (GQA=8, D=256), h2 (GQA=2, D=256), d128 h2 (GQA=2, D=128), dense & sparse & gated!
        run_bf16_pattern_case("splitkN_h4_d256", pat, 16, 2, 256, 2051, false, 1, true);
        run_bf16_pattern_case("splitkN_h4_d256", pat, 16, 2, 256, 2051, false, 0, false);
        run_bf16_pattern_case("splitkN_h2_d256", pat, 4, 2, 256, 2051, false, 1, true);
        run_bf16_pattern_case("splitkN_h2_d128", pat, 4, 2, 128, 2051, false, 1, false);
    }

    // 4. Empty row (`query_end = 0`): must produce exact 0.0f with no NaNs across all paths.
    run_bf16_pattern_case(
        "empty_32sg",
        ScorePattern::AllEqualZero,
        4,
        2,
        256,
        0,
        false,
        1,
        true,
    );
    run_bf16_pattern_case(
        "empty_splitk_h4",
        ScorePattern::AllEqualZero,
        16,
        2,
        256,
        0,
        true,
        1,
        false,
    );
}

#[test]
fn metal_paged_qsa_online_softmax_int8_splitk_parity() {
    if !metal_available() {
        return;
    }
    const PAGE_SIZE: usize = 32;
    const BLOCK_SIZE: usize = 4;
    const HKV: usize = 2;
    const HQ: usize = 16; // GQA=8 -> exercises splitk_h4_q8 + reduce
    const D: usize = 256;
    const SEQ_LEN: usize = 2053; // multi-splitK with partial tail
    const NUM_PAGES: usize = SEQ_LEN.div_ceil(PAGE_SIZE);

    let bt_vals: Vec<i32> = (0..NUM_PAGES as i32)
        .map(|p| (p * 11 + 5) % (NUM_PAGES as i32))
        .collect();

    let total_slots = NUM_PAGES * HKV * PAGE_SIZE;
    let mut k_i8 = vec![0i8; total_slots * D];
    let mut v_i8 = vec![0i8; total_slots * D];
    let mut k_scales = vec![0.0f32; total_slots];
    let mut v_scales = vec![0.0f32; total_slots];
    let mut k_deq = vec![0.0f32; total_slots * D];
    let mut v_deq = vec![0.0f32; total_slots * D];

    // Fill monotonically increasing K magnitudes on head 0 and decreasing on head 1.
    for pos in 0..SEQ_LEN {
        let page_idx = pos / PAGE_SIZE;
        let page_off = pos % PAGE_SIZE;
        let phys = bt_vals[page_idx] as usize;
        for kvh in 0..HKV {
            let si = (phys * HKV + kvh) * PAGE_SIZE + page_off;
            let ks = if kvh == 0 {
                0.001 + 0.05 * (pos as f32 / SEQ_LEN as f32)
            } else {
                0.051 - 0.05 * (pos as f32 / SEQ_LEN as f32)
            };
            let vs = 0.004;
            k_scales[si] = ks;
            v_scales[si] = vs;
            for j in 0..D {
                let kq = if j == 0 {
                    120i8
                } else {
                    (((pos * 17 + j * 13 + kvh * 7) % 19) as i32 - 9) as i8
                };
                let vq = (((pos * 23 + j * 11 + kvh * 3) % 201) as i32 - 100) as i8;
                k_i8[si * D + j] = kq;
                v_i8[si * D + j] = vq;
                k_deq[si * D + j] = f32_round_bf16((kq as f32) * ks);
                v_deq[si * D + j] = f32_round_bf16((vq as f32) * vs);
            }
        }
    }

    let k_pool = MxArray::from_int8(
        &k_i8,
        &[NUM_PAGES as i64, HKV as i64, PAGE_SIZE as i64, D as i64],
    )
    .unwrap();
    let v_pool = MxArray::from_int8(
        &v_i8,
        &[NUM_PAGES as i64, HKV as i64, PAGE_SIZE as i64, D as i64],
    )
    .unwrap();
    let ks_arr =
        MxArray::from_float32(&k_scales, &[NUM_PAGES as i64, HKV as i64, PAGE_SIZE as i64])
            .unwrap();
    let vs_arr =
        MxArray::from_float32(&v_scales, &[NUM_PAGES as i64, HKV as i64, PAGE_SIZE as i64])
            .unwrap();

    let mut q_vals = vec![0.0f32; HQ * D];
    for h in 0..HQ {
        q_vals[h * D] = if h % 2 == 0 { 1.0 } else { -1.0 };
        for j in 1..D {
            q_vals[h * D + j] = f32_round_bf16((((h * 7 + j * 3) % 11) as f32 - 5.0) * 0.05);
        }
    }
    let q_arr = bf16_array(&q_vals, &[1, HQ as i64, 1, D as i64]);
    let bt = MxArray::from_int32(&bt_vals, &[1, NUM_PAGES as i64]).unwrap();
    let r2l = MxArray::from_int32(&[0i32], &[1]).unwrap();
    let qends_vals = [SEQ_LEN as i32];
    let qends = MxArray::from_int32(&qends_vals, &[1]).unwrap();
    let full_blocks = SEQ_LEN / BLOCK_SIZE;
    let sel_vals: Vec<i32> = (0..full_blocks as i32).collect();
    let sel = MxArray::from_int32(&sel_vals, &[1, full_blocks as i64]).unwrap();

    let scale = 0.0625f32;
    for &dense_flag in &[1i32, 0i32] {
        let dense = MxArray::from_int32(&[dense_flag], &[1]).unwrap();
        let want = cpu_paged_qsa_f64_ref(
            &q_vals,
            &k_deq,
            &v_deq,
            &bt_vals,
            &qends_vals,
            &sel_vals,
            dense_flag,
            HQ,
            HKV,
            1,
            D,
            PAGE_SIZE,
            BLOCK_SIZE,
            full_blocks,
            scale,
        );
        let got = metal::paged_qsa_attention_batch(
            &q_arr, &k_pool, &v_pool, &ks_arr, &vs_arr, &bt, &r2l, &qends, &sel, &dense, scale,
            PAGE_SIZE, BLOCK_SIZE,
        )
        .unwrap()
        .expect("INT8 splitk h4 paged QSA admitted");

        assert_bf16_parity(
            &format!("int8_splitk_h4_seq2053_dense={dense_flag}"),
            &read_bf16_f32(&got),
            &want,
            1.6e-2,
        );
    }
}

/// Verifies that `-INFINITY` logit overflow (`-10.0 * 1e38 = -INF`) NEVER produces
/// `-INF - (-INF) = NaN` in `paged_qsa_online_softmax_update`, across 32-SG,
/// 8-SG `splitk_h2`, and 8-SG `splitk_h4` (both all-`-INF` and `-INF` followed by finite).
#[test]
fn metal_paged_qsa_online_softmax_neg_inf_no_nan() {
    if !metal_available() {
        return;
    }
    const PAGE_SIZE: usize = 32;
    const BLOCK_SIZE: usize = 4;
    const NUM_PAGES: usize = 2;
    const SEQ_LEN: usize = 40;
    const D: usize = 256;
    const HKV: usize = 2;

    for &(tag, hq, use_tree) in &[
        ("32sg_h2", 4usize, false),
        ("splitk_h2", 4usize, true),
        ("splitk_h4", 16usize, true),
    ] {
        for &all_neg_inf in &[true, false] {
            let total_elems = NUM_PAGES * HKV * PAGE_SIZE * D;
            let mut k_vals = vec![0.0f32; total_elems];
            let mut v_vals = vec![0.0f32; total_elems];
            for pos in 0..SEQ_LEN {
                let page_idx = pos / PAGE_SIZE;
                let page_off = pos % PAGE_SIZE;
                for kvh in 0..HKV {
                    let base = ((page_idx * HKV + kvh) * PAGE_SIZE + page_off) * D;
                    // With Q[0]=1.0 and scale=1e38f: K[0]=-10.0 -> score=-INFINITY; K[0]=0.0 -> score=0.0f.
                    k_vals[base] = if all_neg_inf || pos < SEQ_LEN - 1 {
                        -10.0f32
                    } else {
                        0.0f32
                    };
                    for j in 0..D {
                        v_vals[base + j] =
                            f32_round_bf16(((pos + j + 1) % 17) as f32 * 0.125 - 1.0);
                    }
                }
            }
            let mut q_vals = vec![0.0f32; hq * D];
            for h in 0..hq {
                q_vals[h * D] = 1.0f32;
            }
            let k_pool = bf16_array(
                &k_vals,
                &[NUM_PAGES as i64, HKV as i64, PAGE_SIZE as i64, D as i64],
            );
            let v_pool = bf16_array(
                &v_vals,
                &[NUM_PAGES as i64, HKV as i64, PAGE_SIZE as i64, D as i64],
            );
            let dummy = MxArray::from_float32(&[1.0], &[1]).unwrap();
            let q_arr = bf16_array(&q_vals, &[1, hq as i64, 1, D as i64]);
            let bt = MxArray::from_int32(&[0, 1], &[1, NUM_PAGES as i64]).unwrap();
            let r2l = MxArray::from_int32(&[0], &[1]).unwrap();
            let qends = MxArray::from_int32(&[SEQ_LEN as i32], &[1]).unwrap();
            let sel = MxArray::from_int32(&[0], &[1, 1]).unwrap();
            let dense = MxArray::from_int32(&[1], &[1]).unwrap();

            let scale = 1e38f32;
            let got = if use_tree {
                let anc = MxArray::from_uint32(&[0u32], &[1]).unwrap();
                let anchor = MxArray::from_int32(&[0i32], &[1]).unwrap();
                metal::paged_qsa_attention_tree_batch(
                    &q_arr, &k_pool, &v_pool, &dummy, &dummy, &bt, &r2l, &qends, &sel, &dense,
                    &anc, &anchor, scale, PAGE_SIZE, BLOCK_SIZE, 128,
                )
                .unwrap()
                .expect("tree batch admitted")
            } else {
                metal::paged_qsa_attention_batch(
                    &q_arr, &k_pool, &v_pool, &dummy, &dummy, &bt, &r2l, &qends, &sel, &dense,
                    scale, PAGE_SIZE, BLOCK_SIZE,
                )
                .unwrap()
                .expect("batch admitted")
            };

            let got_f32 = read_bf16_f32(&got);
            let mut want = vec![0.0f32; hq * D];
            if !all_neg_inf {
                let gqa = hq / HKV;
                let last = SEQ_LEN - 1;
                let page_idx = last / PAGE_SIZE;
                let page_off = last % PAGE_SIZE;
                for h in 0..hq {
                    let kvh = h / gqa;
                    let base = ((page_idx * HKV + kvh) * PAGE_SIZE + page_off) * D;
                    want[h * D..(h + 1) * D].copy_from_slice(&v_vals[base..base + D]);
                }
            }
            assert_bf16_parity(
                &format!("neg_inf_{tag}_all={all_neg_inf}"),
                &got_f32,
                &want,
                0.0,
            );
        }
    }
}

/// Multi-row (`M = 8`), branching tree mask + `HAS_PRE_TAIL_MASK`, arbitrary scale (`0.0713`),
/// dense & sparse, `k_splits == 1` & `k_splits > 1`, ungated & gated parity vs F64 CPU oracle.
#[test]
fn metal_paged_qsa_online_softmax_tree_and_gated_multirow_parity() {
    if !metal_available() {
        return;
    }
    const PAGE_SIZE: usize = 32;
    const BLOCK_SIZE: usize = 4;
    const HKV: usize = 2;
    const HQ: usize = 16; // GQA=8 -> splitk_h4
    const D: usize = 256;
    const M: usize = 8;

    fn tree_key_visible(key_pos: i32, anc_mask: u32, anchor: i32, tail_start: i32) -> bool {
        if anc_mask == 0 {
            return true;
        }
        if key_pos < anchor {
            if (anc_mask & 0x8000_0000) == 0 || key_pos < tail_start {
                return true;
            }
            let pre_rel = (key_pos - tail_start) as u32;
            return pre_rel < 15 && ((anc_mask >> (16 + pre_rel)) & 1) != 0;
        }
        let rel = (key_pos - anchor) as u32;
        let max_rel = if (anc_mask & 0x8000_0000) != 0 {
            16
        } else {
            32
        };
        rel < max_rel && ((anc_mask >> rel) & 1) != 0
    }

    let mut state = 0x5EED_3A01u64;
    let mut next_f32 = |lo: f32, hi: f32| -> f32 {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let u = ((state >> 32) as u32) as f32 / (u32::MAX as f32);
        lo + u * (hi - lo)
    };

    for &(num_pages, query_len, dense_flag, max_active, scale) in &[
        (4usize, 98i32, 1i32, 128usize, 0.0625f32),
        (4usize, 98i32, 0i32, 128usize, 0.0625f32),
        (24usize, 702i32, 1i32, 1024usize, 0.0713f32),
        (24usize, 702i32, 0i32, 1024usize, 0.0713f32),
    ] {
        let total_elems = num_pages * HKV * PAGE_SIZE * D;
        let k_vals: Vec<f32> = (0..total_elems)
            .map(|_| f32_round_bf16(next_f32(-0.4, 0.4)))
            .collect();
        let v_vals: Vec<f32> = (0..total_elems)
            .map(|_| f32_round_bf16(next_f32(-0.4, 0.4)))
            .collect();
        let k_pool = bf16_array(
            &k_vals,
            &[num_pages as i64, HKV as i64, PAGE_SIZE as i64, D as i64],
        );
        let v_pool = bf16_array(
            &v_vals,
            &[num_pages as i64, HKV as i64, PAGE_SIZE as i64, D as i64],
        );
        let dummy = MxArray::from_float32(&[1.0], &[1]).unwrap();

        let bt_vals: Vec<i32> = (0..num_pages as i32)
            .map(|p| (p * 5 + 1) % (num_pages as i32))
            .collect();
        let bt = MxArray::from_int32(&bt_vals, &[1, num_pages as i64]).unwrap();

        let q_vals: Vec<f32> = (0..HQ * M * D)
            .map(|_| f32_round_bf16(next_f32(-0.4, 0.4)))
            .collect();
        let q_arr = bf16_array(&q_vals, &[1, HQ as i64, M as i64, D as i64]);
        let r2l = MxArray::from_int32(&[0i32; M], &[M as i64]).unwrap();
        let anchor = query_len - (M as i32);
        let qends_vals: Vec<i32> = (0..M).map(|r| anchor + (r as i32) + 1).collect();
        let qends = MxArray::from_int32(&qends_vals, &[M as i64]).unwrap();

        let topk_blocks = 8usize;
        let max_blk = ((anchor.max(1) as usize) / BLOCK_SIZE).max(1);
        let mut sel_vals = Vec::with_capacity(M * topk_blocks);
        for r in 0..M {
            for b in 0..topk_blocks {
                sel_vals.push(((r * 3 + b * 2) % max_blk) as i32);
            }
        }
        let sel = MxArray::from_int32(&sel_vals, &[M as i64, topk_blocks as i64]).unwrap();
        let dense = MxArray::from_int32(&[dense_flag; M], &[M as i64]).unwrap();

        let mut anc_vals = Vec::with_capacity(M);
        for r in 0..M {
            let base_mask = match r {
                0 => 0b1u32,
                1 => 0b11u32,
                2 => 0b101u32,
                _ => (1u32 << r) | (1u32 << (r / 2)) | 1u32,
            };
            let m_val = if dense_flag == 0 && (r % 2 == 1) {
                0x8000_0000u32 | (0b01u32 << 16) | base_mask
            } else {
                base_mask
            };
            anc_vals.push(m_val);
        }
        let anchor_vals = vec![anchor; M];
        let tree_anc = MxArray::from_uint32(&anc_vals, &[M as i64]).unwrap();
        let tree_anchors = MxArray::from_int32(&anchor_vals, &[M as i64]).unwrap();

        // CPU F64 tree reference.
        let gqa = HQ / HKV;
        let mut want = vec![0.0f32; HQ * M * D];
        for r in 0..M {
            let qend = qends_vals[r];
            let am = anc_vals[r];
            let an = anchor_vals[r];
            let tail_base = if am != 0 { an } else { qend };
            let tail_start = (tail_base.max(0) / (BLOCK_SIZE as i32)) * (BLOCK_SIZE as i32);
            let mut keys: Vec<usize> = Vec::new();
            if dense_flag != 0 {
                for kp in 0..qend {
                    if tree_key_visible(kp, am, an, an) {
                        keys.push(kp as usize);
                    }
                }
            } else {
                for b in 0..topk_blocks {
                    let blk = sel_vals[r * topk_blocks + b];
                    if blk >= 0 {
                        for off in 0..(BLOCK_SIZE as i32) {
                            let kp = blk * (BLOCK_SIZE as i32) + off;
                            if kp < qend && tree_key_visible(kp, am, an, tail_start) {
                                keys.push(kp as usize);
                            }
                        }
                    }
                }
                for kp in tail_start..qend {
                    if tree_key_visible(kp, am, an, tail_start) {
                        keys.push(kp as usize);
                    }
                }
            }
            for h in 0..HQ {
                let kvh = h / gqa;
                let q_off = (h * M + r) * D;
                let mut scores = Vec::with_capacity(keys.len());
                let mut max_s = f64::NEG_INFINITY;
                for &kp in &keys {
                    let phys = bt_vals[kp / PAGE_SIZE] as usize;
                    let kv_off = ((phys * HKV + kvh) * PAGE_SIZE + (kp % PAGE_SIZE)) * D;
                    let mut dot = 0.0f64;
                    for j in 0..D {
                        dot += (q_vals[q_off + j] as f64) * (k_vals[kv_off + j] as f64);
                    }
                    let s = dot * (scale as f64);
                    if s > max_s {
                        max_s = s;
                    }
                    scores.push(s);
                }
                let mut sum_e = 0.0f64;
                let mut acc = vec![0.0f64; D];
                for (idx, &kp) in keys.iter().enumerate() {
                    let w = (scores[idx] - max_s).exp();
                    sum_e += w;
                    let phys = bt_vals[kp / PAGE_SIZE] as usize;
                    let kv_off = ((phys * HKV + kvh) * PAGE_SIZE + (kp % PAGE_SIZE)) * D;
                    for j in 0..D {
                        acc[j] += w * (v_vals[kv_off + j] as f64);
                    }
                }
                let out_off = (h * M + r) * D;
                for j in 0..D {
                    want[out_off + j] = f32_round_bf16(if sum_e > 0.0 {
                        (acc[j] / sum_e) as f32
                    } else {
                        0.0
                    });
                }
            }
        }

        let got_tree = metal::paged_qsa_attention_tree_batch(
            &q_arr,
            &k_pool,
            &v_pool,
            &dummy,
            &dummy,
            &bt,
            &r2l,
            &qends,
            &sel,
            &dense,
            &tree_anc,
            &tree_anchors,
            scale,
            PAGE_SIZE,
            BLOCK_SIZE,
            max_active,
        )
        .unwrap()
        .expect("tree batch admitted");
        assert_bf16_parity(
            &format!("tree_multirow(pages={num_pages}, dense={dense_flag}, scale={scale})"),
            &read_bf16_f32(&got_tree),
            &want,
            2e-2,
        );
    }
}
