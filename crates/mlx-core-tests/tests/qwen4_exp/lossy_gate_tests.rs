//! Offline `lossy_gate` quality & state-drift verification suite for `qwen4_exp`.
//!
//! Clean-room evaluation harness implementing four quantitative acceptance gates:
//!   1. Full-vocabulary KL divergence `D_KL(P_ref || P_cand)` in FP64.
//!   2. High-margin argmax flip rate (`margin >= threshold` steps where top-1 changes).
//!   3. Width invariance (`W1 == W2`): two sequential `step()` calls vs a single
//!      2-token `verify_chunk()` call from the same state snapshot.
//!   4. FR-256 GDN recurrent-state Frobenius error slope: 256-step rollout comparing
//!      candidate vs `Plan::EXACT` recurrent state at checkpoints `t ∈ {16, 32, 64, 128, 256}`
//!      and fitting the OLS drift slope `cov(t, e) / var(t)`.

use std::path::Path;

use mlx_core::array::{DType, MxArray};
use mlx_core::models::qwen4_exp::config::Config;
use mlx_core::models::qwen4_exp::decoder::{Decoder, prefix_state_fp32_enabled};
use mlx_core::models::qwen4_exp::precision::{
    Plan, cpp_int8_prefill_disabled, cpp_moe_bm64_policy, cpp_nax_disabled, with_plan,
};
use mlx_core::models::qwen4_exp::tf32_enabled;
use mlx_core::models::qwen4_exp::weights::Store;

/// Checkpoints for the FR-256 recurrent-state drift regression.
const FR256_CHECKPOINTS: [usize; 5] = [16, 32, 64, 128, 256];

/// Acceptance thresholds for evaluating a candidate `Plan` against `Plan::EXACT`.
#[derive(Clone, Copy, Debug)]
struct GateThresholds {
    max_mean_kl: f64,
    max_step_kl: f64,
    margin_threshold: f64,
    max_high_margin_flip_rate: f64,
    max_width_invariance_kl: f64,
    max_width_invariance_abs: f64,
    max_state_frobenius_error: f64,
    max_state_drift_slope: f64,
}

impl GateThresholds {
    /// Strict thresholds for lossless fast paths (e.g. fused decode HC, tiled64).
    const LOSSLESS: Self = Self {
        max_mean_kl: 1e-6,
        max_step_kl: 1e-5,
        margin_threshold: 0.5,
        max_high_margin_flip_rate: 0.0,
        max_width_invariance_kl: 1e-5,
        max_width_invariance_abs: 2e-2,
        max_state_frobenius_error: 1e-4,
        max_state_drift_slope: 1e-6,
    };

    /// Standard offline acceptance gate for opt-in lossy fast paths on real checkpoints.
    const LOSSY: Self = Self {
        max_mean_kl: 1e-3,
        max_step_kl: 1e-2,
        margin_threshold: 0.5,
        max_high_margin_flip_rate: 0.005,
        max_width_invariance_kl: 1e-3,
        max_width_invariance_abs: 5e-2,
        max_state_frobenius_error: 5e-2,
        max_state_drift_slope: 1e-4,
    };
}

#[derive(Clone, Debug)]
struct GateMetrics {
    mean_kl: f64,
    max_kl: f64,
    high_margin_steps: usize,
    high_margin_flips: usize,
    high_margin_flip_rate: f64,
    width_invariance_kl: f64,
    width_invariance_max_abs: f64,
    state_checkpoints: Vec<(usize, f64)>,
    max_state_error: f64,
    state_drift_slope: f64,
}

#[derive(Clone, Debug)]
struct GateVerdict {
    passed: bool,
    failures: Vec<String>,
}

/// Numerically stable full-vocabulary `log_softmax` in FP64.
fn log_softmax_f64(logits: &[f32]) -> Vec<f64> {
    assert!(!logits.is_empty(), "logits must be non-empty");
    let max_val = logits
        .iter()
        .map(|&v| f64::from(v))
        .fold(f64::NEG_INFINITY, f64::max);
    let sum_exp: f64 = logits.iter().map(|&v| (f64::from(v) - max_val).exp()).sum();
    let log_z = max_val + sum_exp.ln();
    logits.iter().map(|&v| f64::from(v) - log_z).collect()
}

/// Full-vocabulary KL divergence `D_KL(P_ref || P_cand)` in FP64.
fn full_vocab_kl_divergence(ref_logits: &[f32], cand_logits: &[f32]) -> f64 {
    assert_eq!(
        ref_logits.len(),
        cand_logits.len(),
        "vocab length mismatch between reference and candidate logits"
    );
    let log_p = log_softmax_f64(ref_logits);
    let log_q = log_softmax_f64(cand_logits);
    let kl: f64 = log_p
        .iter()
        .zip(log_q.iter())
        .map(|(&lp, &lq)| lp.exp() * (lp - lq))
        .sum();
    if kl < 0.0 && kl > -1e-12 { 0.0 } else { kl }
}

/// Return `(argmax_idx, top1 - top2)` in FP64.
fn top1_and_margin(logits: &[f32]) -> (usize, f64) {
    let mut best_idx = 0usize;
    let mut best_val = f64::NEG_INFINITY;
    let mut second_val = f64::NEG_INFINITY;
    for (idx, &raw) in logits.iter().enumerate() {
        let v = f64::from(raw);
        if v > best_val {
            second_val = best_val;
            best_val = v;
            best_idx = idx;
        } else if v > second_val {
            second_val = v;
        }
    }
    let margin = if second_val.is_finite() {
        best_val - second_val
    } else {
        f64::INFINITY
    };
    (best_idx, margin)
}

/// Compute `(eligible_steps, flips, flip_rate)` over steps whose reference top1-top2
/// margin is at least `margin_threshold`.
fn high_margin_argmax_flip_rate(
    steps: &[(&[f32], &[f32])],
    margin_threshold: f64,
) -> (usize, usize, f64) {
    let mut eligible = 0usize;
    let mut flips = 0usize;
    for &(ref_l, cand_l) in steps {
        let (ref_top, margin) = top1_and_margin(ref_l);
        if margin >= margin_threshold {
            eligible += 1;
            let (cand_top, _) = top1_and_margin(cand_l);
            if cand_top != ref_top {
                flips += 1;
            }
        }
    }
    let rate = if eligible == 0 {
        0.0
    } else {
        flips as f64 / eligible as f64
    };
    (eligible, flips, rate)
}

/// Relative Frobenius norm error `||cand - reference||_F / max(||reference||_F, 1e-12)`.
fn frobenius_relative_error(cand: &[f32], reference: &[f32]) -> f64 {
    assert_eq!(cand.len(), reference.len(), "state length mismatch");
    let mut diff_sq = 0.0f64;
    let mut ref_sq = 0.0f64;
    for (&c, &r) in cand.iter().zip(reference.iter()) {
        let dc = f64::from(c) - f64::from(r);
        diff_sq += dc * dc;
        ref_sq += f64::from(r) * f64::from(r);
    }
    diff_sq.sqrt() / ref_sq.sqrt().max(1e-12)
}

/// Ordinary least-squares slope `cov(x, y) / var(x)` across `(x, y)` points.
fn ols_slope(points: &[(f64, f64)]) -> f64 {
    if points.len() < 2 {
        return 0.0;
    }
    let n = points.len() as f64;
    let mean_x = points.iter().map(|&(x, _)| x).sum::<f64>() / n;
    let mean_y = points.iter().map(|&(_, y)| y).sum::<f64>() / n;
    let mut cov = 0.0f64;
    let mut var = 0.0f64;
    for &(x, y) in points {
        let dx = x - mean_x;
        cov += dx * (y - mean_y);
        var += dx * dx;
    }
    if var <= 0.0 { 0.0 } else { cov / var }
}

fn evaluate_gate(metrics: &GateMetrics, t: &GateThresholds) -> GateVerdict {
    let mut failures = Vec::new();
    if !metrics.mean_kl.is_finite() || metrics.mean_kl > t.max_mean_kl {
        failures.push(format!(
            "mean_kl {:.6e} > {:.6e}",
            metrics.mean_kl, t.max_mean_kl
        ));
    }
    if !metrics.max_kl.is_finite() || metrics.max_kl > t.max_step_kl {
        failures.push(format!(
            "max_kl {:.6e} > {:.6e}",
            metrics.max_kl, t.max_step_kl
        ));
    }
    if metrics.high_margin_flip_rate > t.max_high_margin_flip_rate {
        failures.push(format!(
            "high_margin_flip_rate {:.4} ({}/{}) > {:.4}",
            metrics.high_margin_flip_rate,
            metrics.high_margin_flips,
            metrics.high_margin_steps,
            t.max_high_margin_flip_rate
        ));
    }
    if !metrics.width_invariance_kl.is_finite()
        || metrics.width_invariance_kl > t.max_width_invariance_kl
    {
        failures.push(format!(
            "width_invariance_kl {:.6e} > {:.6e}",
            metrics.width_invariance_kl, t.max_width_invariance_kl
        ));
    }
    if !metrics.width_invariance_max_abs.is_finite()
        || metrics.width_invariance_max_abs > t.max_width_invariance_abs
    {
        failures.push(format!(
            "width_invariance_max_abs {:.6e} > {:.6e}",
            metrics.width_invariance_max_abs, t.max_width_invariance_abs
        ));
    }
    if !metrics.max_state_error.is_finite() || metrics.max_state_error > t.max_state_frobenius_error
    {
        failures.push(format!(
            "max_state_error {:.6e} > {:.6e}",
            metrics.max_state_error, t.max_state_frobenius_error
        ));
    }
    if !metrics.state_drift_slope.is_finite() || metrics.state_drift_slope > t.max_state_drift_slope
    {
        failures.push(format!(
            "state_drift_slope {:.6e} > {:.6e}",
            metrics.state_drift_slope, t.max_state_drift_slope
        ));
    }
    GateVerdict {
        passed: failures.is_empty(),
        failures,
    }
}

fn mx_to_f32_vec(arr: &MxArray) -> Vec<f32> {
    let f = arr.astype(DType::Float32).expect("cast to f32");
    f.eval();
    f.to_float32().expect("extract f32").to_vec()
}

/// Extract the last row `[vocab]` from logits of shape `[1, rows, vocab]` or `[rows, vocab]`.
fn last_row_logits(arr: &MxArray) -> Vec<f32> {
    let shape = arr.shape().expect("shape");
    let vocab = *shape.last().expect("non-empty shape") as usize;
    let flat = mx_to_f32_vec(arr);
    assert!(flat.len() >= vocab && flat.len().is_multiple_of(vocab));
    flat[flat.len() - vocab..].to_vec()
}

/// Snapshot all GDN linear-attention recurrent states currently present on `dec`.
fn capture_gdn_recurrent_states(dec: &Decoder) -> Vec<(usize, Vec<f32>)> {
    dec.caches
        .iter()
        .enumerate()
        .filter_map(|(layer, cache)| cache.recurrent().map(|s| (layer, mx_to_f32_vec(s))))
        .collect()
}

fn max_gdn_state_error(cand: &[(usize, Vec<f32>)], reference: &[(usize, Vec<f32>)]) -> f64 {
    assert_eq!(cand.len(), reference.len(), "GDN layer count mismatch");
    cand.iter()
        .zip(reference.iter())
        .map(|((l_c, s_c), (l_r, s_r))| {
            assert_eq!(l_c, l_r, "GDN layer index mismatch");
            frobenius_relative_error(s_c, s_r)
        })
        .fold(0.0f64, f64::max)
}

/// Measure width invariance (`W1 == W2`) on `dec`: compare two sequential `step()`
/// calls against one 2-token `verify_chunk()` call starting from the exact same
/// post-prefix state.
fn measure_width_invariance(dec: &mut Decoder, prefix: &[u32], pair: [u32; 2]) -> (f64, f64) {
    dec.reset();
    for &tok in prefix {
        let _ = dec.step(tok).expect("prefix step");
    }
    let snap = dec.snapshot();

    // W1 path: step(pair[0]) then step(pair[1]).
    let l1_0 = last_row_logits(&dec.step(pair[0]).expect("w1 step 0"));
    let l1_1 = last_row_logits(&dec.step(pair[1]).expect("w1 step 1"));
    let s1 = capture_gdn_recurrent_states(dec);

    // W2 path: restore snapshot and verify_chunk(&pair).
    dec.restore_state(snap);
    let (w2_logits, w2_states) = dec.verify_chunk(&pair).expect("w2 verify_chunk");
    assert_eq!(w2_states.len(), 2);
    let vocab = l1_0.len();
    let flat = mx_to_f32_vec(&w2_logits);
    assert_eq!(flat.len(), 2 * vocab);
    let l2_0 = &flat[..vocab];
    let l2_1 = &flat[vocab..2 * vocab];

    let kl = full_vocab_kl_divergence(&l1_0, l2_0).max(full_vocab_kl_divergence(&l1_1, l2_1));
    let max_abs_logits = l1_0
        .iter()
        .zip(l2_0.iter())
        .chain(l1_1.iter().zip(l2_1.iter()))
        .map(|(&a, &b)| f64::from((a - b).abs()))
        .fold(0.0f64, f64::max);

    // Verify post-step recurrent state invariance as well.
    let s2: Vec<(usize, Vec<f32>)> = w2_states[1]
        .caches()
        .iter()
        .enumerate()
        .filter_map(|(layer, cache)| cache.recurrent().map(|s| (layer, mx_to_f32_vec(s))))
        .collect();
    let state_err = max_gdn_state_error(&s2, &s1);
    assert!(
        state_err <= 1e-3,
        "W1 vs W2 GDN recurrent state diverged: rel_frob={state_err:.6e}"
    );

    (kl, max_abs_logits)
}

fn load_fixture_decoder_with_ctx(dir: &Path, ctx: usize) -> Decoder {
    let raw = serde_json::from_slice(&std::fs::read(dir.join("config.json")).expect("read config"))
        .expect("parse json");
    let mut cfg = Config::parse(&raw).expect("parse qwen4 config");
    cfg.max_position_embeddings = ctx;
    let store = Store::open_fixture(dir, None).expect("open fixture weights");
    Decoder::new(cfg, store).expect("build decoder")
}

/// Deterministic block-32 symmetric INT8 quantize/dequantize used as a synthetic
/// lossy probe to prove the gate catches lossy recurrent-state drift.
fn quantize_dequantize_block32_int8(values: &[f32]) -> Vec<f32> {
    let mut out = Vec::with_capacity(values.len());
    for chunk in values.chunks(32) {
        let max_abs = chunk.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
        let scale = if max_abs == 0.0 { 0.0 } else { max_abs / 127.0 };
        let inv = if scale == 0.0 { 0.0 } else { 1.0 / scale };
        for &v in chunk {
            let q = (v * inv).round().clamp(-127.0, 127.0);
            out.push(q * scale);
        }
    }
    out
}

#[test]
fn lossy_gate_math_and_negative_controls() {
    // 1. Identical distributions yield 0 KL and 0 flips.
    let base = vec![2.5f32, 0.4, -1.2, 0.1, -0.8, 1.1];
    assert_eq!(full_vocab_kl_divergence(&base, &base), 0.0);
    let (elig, flips, rate) = high_margin_argmax_flip_rate(&[(&base, &base)], 0.5);
    assert_eq!((elig, flips, rate), (1, 0, 0.0));

    // 2. High-margin argmax flip + elevated KL must fail the gate.
    let corrupted = vec![0.4f32, 2.5, -1.2, 0.1, -0.8, 1.1];
    let kl = full_vocab_kl_divergence(&base, &corrupted);
    assert!(kl > 1.0, "expected large KL on swapped top-2, got {kl}");
    let (elig2, flips2, rate2) = high_margin_argmax_flip_rate(&[(&base, &corrupted)], 0.5);
    assert_eq!((elig2, flips2), (1, 1));
    assert!((rate2 - 1.0).abs() < 1e-12);

    // 3. Exact linear Frobenius drift slope `e(t) = 5e-4 * t` must match OLS slope and fail.
    let pts: Vec<(f64, f64)> = FR256_CHECKPOINTS
        .iter()
        .map(|&t| (t as f64, 5e-4 * t as f64))
        .collect();
    let slope = ols_slope(&pts);
    assert!((slope - 5e-4).abs() < 1e-12, "unexpected OLS slope {slope}");

    let bad_metrics = GateMetrics {
        mean_kl: kl,
        max_kl: kl,
        high_margin_steps: elig2,
        high_margin_flips: flips2,
        high_margin_flip_rate: rate2,
        width_invariance_kl: 0.0,
        width_invariance_max_abs: 0.0,
        state_checkpoints: FR256_CHECKPOINTS
            .iter()
            .map(|&t| (t, 5e-4 * t as f64))
            .collect(),
        max_state_error: 5e-4 * 256.0,
        state_drift_slope: slope,
    };
    let verdict = evaluate_gate(&bad_metrics, &GateThresholds::LOSSY);
    assert!(!verdict.passed, "corrupted candidate must fail lossy_gate");
    assert!(
        verdict.failures.iter().any(|f| f.starts_with("mean_kl"))
            && verdict
                .failures
                .iter()
                .any(|f| f.starts_with("high_margin_flip_rate"))
            && verdict
                .failures
                .iter()
                .any(|f| f.starts_with("state_drift_slope")),
        "expected KL, flip-rate, and drift-slope failures, got {:?}",
        verdict.failures
    );

    // 4. Verify `with_plan(Plan::EXACT, ...)` genuinely flips the governed NAX,
    //    BM64, INT8-prefill, TF32, and prefix-state route predicates (pure CPU).
    with_plan(Plan::EXACT, || {
        assert!(!tf32_enabled());
        assert!(!mlx_core::array::enable_tf32());
        assert!(prefix_state_fp32_enabled());
        assert!(cpp_nax_disabled());
        assert_eq!(cpp_moe_bm64_policy(), 0);
        assert!(cpp_int8_prefill_disabled());
    });
    with_plan(Plan::DEFAULT_FAST, || {
        assert!(tf32_enabled());
        assert!(mlx_core::array::enable_tf32());
        assert!(!prefix_state_fp32_enabled());
        assert!(!cpp_nax_disabled());
        assert_eq!(cpp_moe_bm64_policy(), -1);
        assert!(!cpp_int8_prefill_disabled());
    });
}

#[test]
fn lossy_gate_plan_exact_vs_default_fast_fr256_and_width_invariance() {
    let dir = mlx_core_tests::fixture("qwen4-exp");
    let mut ref_dec = load_fixture_decoder_with_ctx(&dir, 512);
    let mut cand_dec = load_fixture_decoder_with_ctx(&dir, 512);

    let vocab = ref_dec.config.vocab_size;
    let prompt_tokens: Vec<u32> = (0..FR256_CHECKPOINTS[FR256_CHECKPOINTS.len() - 1])
        .map(|step| ((step * 17 + 5) % vocab) as u32)
        .collect();

    // Width invariance (`W1 == W2`) under both `Plan::EXACT` and `Plan::DEFAULT_FAST`.
    let (w_kl_exact, w_abs_exact) = with_plan(Plan::EXACT, || {
        ref_dec.set_precision_plan(Plan::EXACT);
        measure_width_invariance(&mut ref_dec, &[3, 7, 11, 15], [19, 23])
    });
    let (w_kl_fast, w_abs_fast) = with_plan(Plan::DEFAULT_FAST, || {
        cand_dec.set_precision_plan(Plan::DEFAULT_FAST);
        measure_width_invariance(&mut cand_dec, &[3, 7, 11, 15], [19, 23])
    });

    // FR-256 rollout: run `Plan::EXACT` vs `Plan::DEFAULT_FAST` across 256 steps.
    ref_dec.reset();
    cand_dec.reset();
    ref_dec.set_precision_plan(Plan::EXACT);
    cand_dec.set_precision_plan(Plan::DEFAULT_FAST);

    let mut ref_step_logits: Vec<Vec<f32>> = Vec::with_capacity(prompt_tokens.len());
    let mut cand_step_logits: Vec<Vec<f32>> = Vec::with_capacity(prompt_tokens.len());
    let mut ref_ckpts: Vec<(usize, Vec<(usize, Vec<f32>)>)> = Vec::new();
    let mut cand_ckpts: Vec<(usize, Vec<(usize, Vec<f32>)>)> = Vec::new();

    with_plan(Plan::EXACT, || {
        for (idx, &tok) in prompt_tokens.iter().enumerate() {
            let logits = ref_dec.step(tok).expect("exact step");
            ref_step_logits.push(last_row_logits(&logits));
            let step_num = idx + 1;
            if FR256_CHECKPOINTS.contains(&step_num) {
                ref_ckpts.push((step_num, capture_gdn_recurrent_states(&ref_dec)));
            }
        }
    });

    with_plan(Plan::DEFAULT_FAST, || {
        for (idx, &tok) in prompt_tokens.iter().enumerate() {
            let logits = cand_dec.step(tok).expect("default_fast step");
            cand_step_logits.push(last_row_logits(&logits));
            let step_num = idx + 1;
            if FR256_CHECKPOINTS.contains(&step_num) {
                cand_ckpts.push((step_num, capture_gdn_recurrent_states(&cand_dec)));
            }
        }
    });

    assert_eq!(ref_ckpts.len(), FR256_CHECKPOINTS.len());
    assert!(
        !ref_ckpts[0].1.is_empty(),
        "fixture must expose GDN linear-attention recurrent states"
    );

    let mut kl_sum = 0.0f64;
    let mut max_kl = 0.0f64;
    let mut pairs: Vec<(&[f32], &[f32])> = Vec::with_capacity(ref_step_logits.len());
    for (r, c) in ref_step_logits.iter().zip(cand_step_logits.iter()) {
        let kl = full_vocab_kl_divergence(r, c);
        kl_sum += kl;
        max_kl = max_kl.max(kl);
        pairs.push((r.as_slice(), c.as_slice()));
    }
    let mean_kl = kl_sum / ref_step_logits.len() as f64;
    let (high_margin_steps, high_margin_flips, high_margin_flip_rate) =
        high_margin_argmax_flip_rate(&pairs, GateThresholds::LOSSLESS.margin_threshold);

    let state_checkpoints: Vec<(usize, f64)> = ref_ckpts
        .iter()
        .zip(cand_ckpts.iter())
        .map(|((t_r, s_r), (t_c, s_c))| {
            assert_eq!(t_r, t_c);
            (*t_r, max_gdn_state_error(s_c, s_r))
        })
        .collect();
    let max_state_error = state_checkpoints
        .iter()
        .map(|&(_, e)| e)
        .fold(0.0f64, f64::max);
    let slope_pts: Vec<(f64, f64)> = state_checkpoints
        .iter()
        .map(|&(t, e)| (t as f64, e))
        .collect();
    let state_drift_slope = ols_slope(&slope_pts);

    let metrics = GateMetrics {
        mean_kl,
        max_kl,
        high_margin_steps,
        high_margin_flips,
        high_margin_flip_rate,
        width_invariance_kl: w_kl_exact.max(w_kl_fast),
        width_invariance_max_abs: w_abs_exact.max(w_abs_fast),
        state_checkpoints,
        max_state_error,
        state_drift_slope,
    };

    assert_eq!(
        metrics.state_checkpoints.len(),
        FR256_CHECKPOINTS.len(),
        "expected every FR-256 checkpoint to be sampled"
    );
    let verdict = evaluate_gate(&metrics, &GateThresholds::LOSSLESS);
    assert!(
        verdict.passed,
        "Plan::DEFAULT_FAST failed lossless gate against Plan::EXACT: {:?}\nmetrics={metrics:?}",
        verdict.failures
    );

    // Negative control on real fixture recurrent states: symmetric block-32 INT8
    // quantization error is strictly > 0 and fails the strict LOSSLESS threshold.
    let q_ckpts: Vec<(usize, f64)> = ref_ckpts
        .iter()
        .map(|(t, layers)| {
            let err = layers
                .iter()
                .map(|(_, s)| {
                    let q = quantize_dequantize_block32_int8(s);
                    frobenius_relative_error(&q, s)
                })
                .fold(0.0f64, f64::max);
            (*t, err)
        })
        .collect();
    let max_q_err = q_ckpts.iter().map(|&(_, e)| e).fold(0.0f64, f64::max);
    assert!(
        max_q_err > GateThresholds::LOSSLESS.max_state_frobenius_error,
        "expected INT8 block-32 recurrent round-trip error ({max_q_err:.6e}) to exceed LOSSLESS state bound"
    );
}

#[test]
#[ignore = "needs QWEN4_EXP_MODEL_DIR"]
fn lossy_gate_real_checkpoint_fr256() {
    let model_dir = std::env::var("QWEN4_EXP_MODEL_DIR")
        .expect("set QWEN4_EXP_MODEL_DIR to run the real-checkpoint lossy_gate probe");
    let path = Path::new(&model_dir);
    let cand_plan = Plan::from_env();
    eprintln!(
        "lossy_gate real checkpoint: dir={} candidate_plan={}",
        path.display(),
        cand_plan.summary()
    );

    let raw = serde_json::from_slice(&std::fs::read(path.join("config.json")).expect("config"))
        .expect("parse config.json");
    let cfg = Config::parse(&raw).expect("parse Config");

    let mut ref_dec = with_plan(Plan::EXACT, || {
        let store = Store::open(path).expect("open ref store");
        let mut d = Decoder::new(cfg.clone(), store).expect("ref decoder");
        d.set_precision_plan(Plan::EXACT);
        d
    });
    let mut cand_dec = with_plan(cand_plan, || {
        let store = Store::open(path).expect("open cand store");
        let mut d = Decoder::new(cfg.clone(), store).expect("cand decoder");
        d.set_precision_plan(cand_plan);
        d
    });

    let seed_tokens: Vec<u32> = vec![1, 42, 100, 200, 300, 400, 500, 600];
    let (w_kl, w_abs) = with_plan(cand_plan, || {
        measure_width_invariance(&mut cand_dec, &seed_tokens, [700, 800])
    });

    ref_dec.reset();
    cand_dec.reset();
    let mut ref_logits_all = Vec::with_capacity(256);
    let mut cand_logits_all = Vec::with_capacity(256);
    let mut ref_ckpts = Vec::new();
    let mut cand_ckpts = Vec::new();

    // Greedy rollout driven by reference `Plan::EXACT` tokens so both trajectories
    // see identical token histories across all 256 steps.
    let mut tok = seed_tokens[0];
    for step in 1..=256usize {
        let r = with_plan(Plan::EXACT, || {
            last_row_logits(&ref_dec.step(tok).expect("exact step"))
        });
        let c = with_plan(cand_plan, || {
            last_row_logits(&cand_dec.step(tok).expect("cand step"))
        });
        let (next_tok, _) = top1_and_margin(&r);
        ref_logits_all.push(r);
        cand_logits_all.push(c);
        if FR256_CHECKPOINTS.contains(&step) {
            ref_ckpts.push((step, capture_gdn_recurrent_states(&ref_dec)));
            cand_ckpts.push((step, capture_gdn_recurrent_states(&cand_dec)));
        }
        tok = next_tok as u32;
    }

    let mut kl_sum = 0.0f64;
    let mut max_kl = 0.0f64;
    let pairs: Vec<(&[f32], &[f32])> = ref_logits_all
        .iter()
        .zip(cand_logits_all.iter())
        .map(|(r, c)| {
            let kl = full_vocab_kl_divergence(r, c);
            kl_sum += kl;
            max_kl = max_kl.max(kl);
            (r.as_slice(), c.as_slice())
        })
        .collect();
    let thresholds = if !cand_plan.is_exact() {
        GateThresholds::LOSSY
    } else {
        GateThresholds::LOSSLESS
    };
    let (high_margin_steps, high_margin_flips, high_margin_flip_rate) =
        high_margin_argmax_flip_rate(&pairs, thresholds.margin_threshold);
    let state_checkpoints: Vec<(usize, f64)> = ref_ckpts
        .iter()
        .zip(cand_ckpts.iter())
        .map(|((t, s_r), (_, s_c))| (*t, max_gdn_state_error(s_c, s_r)))
        .collect();
    let max_state_error = state_checkpoints
        .iter()
        .map(|&(_, e)| e)
        .fold(0.0f64, f64::max);
    let slope_pts: Vec<(f64, f64)> = state_checkpoints
        .iter()
        .map(|&(t, e)| (t as f64, e))
        .collect();
    let metrics = GateMetrics {
        mean_kl: kl_sum / pairs.len() as f64,
        max_kl,
        high_margin_steps,
        high_margin_flips,
        high_margin_flip_rate,
        width_invariance_kl: w_kl,
        width_invariance_max_abs: w_abs,
        state_checkpoints,
        max_state_error,
        state_drift_slope: ols_slope(&slope_pts),
    };
    let verdict = evaluate_gate(&metrics, &thresholds);
    eprintln!("lossy_gate metrics: {metrics:#?}");
    assert!(verdict.passed, "lossy_gate failed: {:?}", verdict.failures);
}
