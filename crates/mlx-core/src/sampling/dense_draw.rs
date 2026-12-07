//! Device categorical sampling with explicit per-draw keys. Probability rows
//! stay in the graph and can feed speculative acceptance without host scans.

use crate::array::MxArray;
use napi::bindgen_prelude::*;
use rand::{Rng, RngExt};

pub(crate) fn sample_dense_distribution<R: Rng + ?Sized>(
    distribution: &MxArray,
    rng: &mut R,
) -> Result<i32> {
    let token = sample_dense_distribution_array(distribution, rng)?;
    Ok(materialize_draft_tokens(&[token])?[0])
}

/// Consume one Rust RNG word as an explicit MLX key. This intentionally changes
/// the old inverse-CDF seed-to-token mapping, while preserving the categorical
/// distribution and keeping MLX's global random stream untouched. Invalid
/// probability mass is reported on materialization; it also consumes one key.
pub(crate) fn sample_dense_distribution_array<R: Rng + ?Sized>(
    distribution: &MxArray,
    rng: &mut R,
) -> Result<MxArray> {
    if distribution.ndim()? != 1
        || distribution.dtype()? != crate::array::DType::Float32
        || distribution.shape_at(0)? == 0
        || distribution.shape_at(0)? > i64::from(i32::MAX)
    {
        return Err(Error::from_reason(
            "Draft distribution must be a nonempty float32 row",
        ));
    }
    let raw = unsafe {
        mlx_sys::mlx_array_sample_probabilities(distribution.handle.0, rng.random::<u64>())
    };
    MxArray::from_handle(raw, "sample_probabilities")
}

/// [`sample_dense_distribution_array`] applied to `softmax` of a `[1, V]`
/// logits row divided by `temperature` (> 0), keeping only the values >= the
/// `top_k`-th largest when `0 < top_k < V`. Consumes one RNG word per call,
/// as that function does, and draws the same token for the same word. Metal
/// runs it as one kernel. Returns an int32 `[1, 1]` token.
#[cfg(test)]
pub(crate) fn sample_logits_array<R: Rng + ?Sized>(
    logits: &MxArray,
    temperature: f64,
    top_k: i32,
    rng: &mut R,
) -> Result<MxArray> {
    let raw = unsafe {
        mlx_sys::mlx_array_sample_logits(
            logits.handle.0,
            temperature as f32,
            top_k,
            rng.random::<u64>(),
        )
    };
    MxArray::from_handle(raw, "sample_logits")
}

/// Construct a `[2]` uint32 MLX key tensor from a 64-bit seed (`[high, low]`),
/// matching `mlx_array_sample_logits` so compiled graphs can accept per-step
/// keys as tensor inputs without freezing RNG state into the tape.
#[allow(dead_code)]
pub(crate) fn explicit_key_array(seed: u64) -> Result<MxArray> {
    let words = [(seed >> 32) as u32, seed as u32];
    MxArray::from_uint32(&words, &[2])
}

/// Construct an `[N, 2]` uint32 MLX key batch tensor from `N` 64-bit seeds.
#[allow(dead_code)]
pub(crate) fn explicit_keys_batch(seeds: &[u64]) -> Result<MxArray> {
    let mut words = Vec::with_capacity(seeds.len() * 2);
    for &seed in seeds {
        words.push((seed >> 32) as u32);
        words.push(seed as u32);
    }
    MxArray::from_uint32(&words, &[seeds.len() as i64, 2])
}

/// Compile-safe keyed draw from a `[1, V]` logits row taking an explicit `[2]`
/// uint32 key array. Supports greedy (`temperature <= 1e-6`, no F32 upcast),
/// `top_k`, and in-threadgroup `top_p` nucleus filtering on Metal.
#[allow(dead_code)]
pub(crate) fn sample_logits_with_key(
    logits: &MxArray,
    key: &MxArray,
    temperature: f64,
    top_k: i32,
    top_p: f64,
) -> Result<MxArray> {
    let raw = unsafe {
        mlx_sys::mlx_array_sample_logits_with_key(
            logits.handle.0,
            key.handle.0,
            temperature as f32,
            top_k,
            top_p as f32,
        )
    };
    MxArray::from_handle(raw, "sample_logits_with_key")
}

/// Single-dispatch talker sampler: masks control tokens (`j >= valid_vocab &&
/// j != eos_id`), applies repetition penalty from `history` in registers, then
/// performs greedy argmax or temperature + `top_k` + `top_p` + Threefry2x32
/// Gumbel-max categorical draw.
#[allow(dead_code, clippy::too_many_arguments)]
pub(crate) fn sample_talker_logits(
    logits: &MxArray,
    key: &MxArray,
    history: Option<&MxArray>,
    eos_id: i32,
    valid_vocab: i32,
    temperature: f64,
    top_k: i32,
    top_p: f64,
    rep_penalty: f64,
) -> Result<MxArray> {
    let raw = unsafe {
        mlx_sys::mlx_array_sample_talker_logits(
            logits.handle.0,
            key.handle.0,
            history.map_or(std::ptr::null_mut(), |h| h.handle.0),
            eos_id,
            valid_vocab,
            temperature as f32,
            top_k,
            top_p as f32,
            rep_penalty as f32,
        )
    };
    MxArray::from_handle(raw, "sample_talker_logits")
}

/// One completion boundary for a parallel or chained proposal. Keeping every
/// output alive also lets callers reject invalid intermediate rows before any
/// proposal is admitted to target verification.
pub(crate) fn materialize_draft_tokens(tokens: &[MxArray]) -> Result<Vec<i32>> {
    MxArray::eval_arrays_with_context(&tokens.iter().collect::<Vec<_>>(), "draft_tokens")?;
    tokens
        .iter()
        .map(|token| {
            let value = token.item_at_int32(0)?;
            if value < 0 {
                Err(Error::from_reason(
                    "Draft distribution has no positive probability mass",
                ))
            } else {
                Ok(value)
            }
        })
        .collect()
}

// Former host algorithm retained only as a microbenchmark baseline.
#[cfg(test)]
fn sample_host_probs<R: Rng + ?Sized>(probs: &[f32], rng: &mut R) -> Result<i32> {
    let total: f64 = probs
        .iter()
        .filter(|p| p.is_finite() && **p > 0.0)
        .map(|&p| f64::from(p))
        .sum();
    if !total.is_finite() || total <= 0.0 {
        return Err(Error::from_reason(
            "Draft distribution has no positive probability mass",
        ));
    }
    let threshold = rng.random::<f64>() * total;
    let mut cumulative = 0.0;
    let mut last = None;
    for (index, &prob) in probs.iter().enumerate() {
        if !prob.is_finite() || prob <= 0.0 {
            continue;
        }
        cumulative += f64::from(prob);
        last = Some(index);
        if threshold < cumulative {
            return Ok(index as i32);
        }
    }
    last.map(|i| i as i32)
        .ok_or_else(|| Error::from_reason("Draft distribution has no sampleable token"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::{SeedableRng, rngs::StdRng};

    #[test]
    fn zero_uniform_endpoint_cannot_select_a_zero_probability_token() {
        let probabilities = MxArray::from_float32(&[0.0, 1.0, 0.0], &[3]).unwrap();
        let uniforms = MxArray::from_float32(&[0.5, 0.0, 0.9], &[3]).unwrap();
        let handle = unsafe {
            mlx_sys::mlx_array_sample_probabilities_uniforms_for_test(
                probabilities.handle.0,
                uniforms.handle.0,
            )
        };
        let token = MxArray::from_handle(handle, "zero-uniform draft sample").unwrap();
        assert_eq!(materialize_draft_tokens(&[token]).unwrap(), vec![1]);
    }

    #[test]
    fn categorical_zero_uniform_preserves_masked_support_on_each_axis() {
        // Both public categorical and compiled temperature sampling use this
        // shared kernel. Force the endpoint at each row's only valid token.
        let logits = MxArray::from_float32(
            &[
                f32::NEG_INFINITY,
                0.0,
                f32::NEG_INFINITY,
                f32::NEG_INFINITY,
                f32::NEG_INFINITY,
                0.0,
            ],
            &[2, 3],
        )
        .unwrap();
        let uniforms = MxArray::from_float32(&[0.5, 0.0, 0.9, 0.2, 0.8, 0.0], &[2, 3]).unwrap();
        for (logits, uniforms, axis) in [
            (logits.clone(), uniforms.clone(), -1),
            (
                logits.transpose(None).unwrap(),
                uniforms.transpose(None).unwrap(),
                0,
            ),
        ] {
            let handle = unsafe {
                mlx_sys::mlx_array_categorical_uniforms_for_test(
                    logits.handle.0,
                    uniforms.handle.0,
                    axis,
                )
            };
            let tokens = MxArray::from_handle(handle, "zero-uniform categorical").unwrap();
            tokens.eval();
            assert_eq!(tokens.to_int32().unwrap().as_ref(), &[1, 2]);
        }
    }

    #[test]
    fn device_dense_draw_is_repeatable_and_preserves_support_and_key_count() {
        let rows = [
            vec![0.0, 0.1, 0.2, 0.7],
            vec![f32::NAN, -1.0, f32::INFINITY, 0.25, 0.75],
            (0..32768)
                .map(|i| {
                    if i % 7 == 0 {
                        0.0
                    } else {
                        (i + 1) as f32 / 32768.0
                    }
                })
                .collect(),
        ];
        for probs in rows {
            // A column view has a non-unit stride and a nonzero buffer offset.
            // Async scheduling exercises the mandatory completion wait too.
            let interleaved: Vec<_> = probs.iter().flat_map(|&p| [99.0, p]).collect();
            let matrix = MxArray::from_float32(&interleaved, &[probs.len() as i64, 2]).unwrap();
            let column = matrix
                .slice(&[0, 1], &[probs.len() as i64, 2])
                .unwrap()
                .squeeze(Some(&[1]))
                .unwrap();
            let lazy = MxArray::from_float32(&probs, &[probs.len() as i64])
                .unwrap()
                .mul_scalar(1.0)
                .unwrap();
            MxArray::async_eval_arrays(&[&lazy]);
            for array in [&column, &lazy] {
                for seed in 0..4 {
                    let mut first = StdRng::seed_from_u64(seed);
                    let mut second = StdRng::seed_from_u64(seed);
                    let mut keys = StdRng::seed_from_u64(seed);
                    for _ in 0..8 {
                        let token = sample_dense_distribution(array, &mut first).unwrap();
                        assert_eq!(
                            token,
                            sample_dense_distribution(array, &mut second).unwrap()
                        );
                        assert!(probs[token as usize].is_finite() && probs[token as usize] > 0.0);
                        let _ = keys.random::<u64>();
                    }
                    assert_eq!(first.random::<u64>(), keys.random::<u64>());
                }
            }
        }
    }

    /// The ops `sample_logits_array` replaces in the TTS frame loop.
    fn composed_logits_draw(
        logits: &MxArray,
        temperature: f64,
        top_k: i32,
        rng: &mut StdRng,
    ) -> MxArray {
        let mut x = logits
            .astype(crate::array::DType::Float32)
            .unwrap()
            .div_scalar(temperature)
            .unwrap();
        if top_k > 0 && i64::from(top_k) < x.shape_at(1).unwrap() {
            x = crate::sampling::apply_top_k(&x, top_k).unwrap();
        }
        let probabilities = crate::nn::Activations::softmax(&x, Some(-1))
            .unwrap()
            .reshape(&[-1])
            .unwrap();
        sample_dense_distribution_array(&probabilities, rng).unwrap()
    }

    #[test]
    fn logits_draw_matches_the_composed_sampler() {
        let mut values = StdRng::seed_from_u64(7);
        // Odd rows, both TTS heads, the fused width limit, and one row past it.
        for width in [1usize, 5, 7, 130, 2048, 3072, 4096, 4099] {
            let mut normal = || (0..4).map(|_| values.random::<f32>()).sum::<f32>() * 3.0 - 6.0;
            let peaked: Vec<f32> = (0..width)
                .map(|i| if i % 97 == 3 { 18.0 } else { normal() })
                .collect();
            let masked: Vec<f32> = (0..width)
                .map(|i| {
                    if i % 4 == 1 {
                        f32::NEG_INFINITY
                    } else {
                        normal()
                    }
                })
                .collect();
            // NaN of either sign ranks above every number in MLX's sort.
            let nan: Vec<f32> = (0..width)
                .map(|i| match i % 9 {
                    2 => f32::NAN,
                    5 => -f32::NAN,
                    _ => normal(),
                })
                .collect();
            // Some(no mass) where the row decides it; NaN poisons softmax unless top-k drops it.
            let rows = [
                (peaked, Some(false)),
                (masked, Some(false)),
                (vec![0.5; width], Some(false)),
                (
                    (0..width).map(|i| (i % 3) as f32 - 1.0).collect(),
                    Some(false),
                ),
                (
                    (0..width)
                        .map(|i| [0.0, -0.0, 0.25][i % 3])
                        .collect::<Vec<f32>>(),
                    Some(false),
                ),
                (nan, None),
                (vec![f32::NEG_INFINITY; width], Some(true)),
            ];
            let width_i32 = width as i32;
            let mut top_ks = vec![0, 1, 2, 50, width_i32 - 1, width_i32, width_i32 + 1];
            top_ks.retain(|&k| k >= 0 && k <= width_i32 + 1);
            top_ks.sort_unstable();
            top_ks.dedup();
            // Full 4 temps x 8 seeds on two representative widths (multi-warp small
            // and the fused kernel limit); 2 temps x 2 seeds on the remaining widths.
            let (temps, seeds): (&[f64], std::ops::Range<u64>) = match width {
                130 | 4096 => (&[0.5, 0.9, 1.0, 1.7], 0..8),
                _ => (&[0.5, 1.7], 0..2),
            };
            for (row_index, (row, no_mass)) in rows.iter().enumerate() {
                for dtype in [crate::array::DType::Float32, crate::array::DType::BFloat16] {
                    let logits = MxArray::from_float32(row, &[1, width as i64])
                        .unwrap()
                        .astype(dtype)
                        .unwrap();
                    let mut pairs = Vec::new();
                    for &temperature in temps {
                        for &top_k in &top_ks {
                            for seed in seeds.clone() {
                                let mut fused_rng = StdRng::seed_from_u64(seed);
                                let mut composed_rng = StdRng::seed_from_u64(seed);
                                let fused = sample_logits_array(
                                    &logits,
                                    temperature,
                                    top_k,
                                    &mut fused_rng,
                                )
                                .unwrap();
                                let composed = composed_logits_draw(
                                    &logits,
                                    temperature,
                                    top_k,
                                    &mut composed_rng,
                                );
                                assert_eq!(
                                    (
                                        fused.ndim().unwrap(),
                                        fused.shape_at(0).unwrap(),
                                        fused.shape_at(1).unwrap()
                                    ),
                                    (2, 1, 1)
                                );
                                assert_eq!(fused_rng.random::<u64>(), composed_rng.random::<u64>());
                                pairs.push((fused, composed, temperature, top_k, seed));
                            }
                        }
                    }
                    let arrays: Vec<_> = pairs.iter().flat_map(|(f, c, ..)| [f, c]).collect();
                    MxArray::eval_arrays_with_context(&arrays, "logits draw parity").unwrap();
                    for (fused, composed, temperature, top_k, seed) in &pairs {
                        let fused = fused.item_at_int32(0).unwrap();
                        assert_eq!(
                            fused,
                            composed.item_at_int32(0).unwrap(),
                            "width {width} row {row_index} {dtype:?} T {temperature} top_k {top_k} seed {seed}"
                        );
                        if let Some(no_mass) = no_mass {
                            assert_eq!(fused < 0, *no_mass);
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn logits_draw_rejects_invalid_rows_and_temperatures() {
        let row = MxArray::from_float32(&[0.0, 1.0, 2.0], &[1, 3]).unwrap();
        let flat = MxArray::from_float32(&[0.0, 1.0, 2.0], &[3]).unwrap();
        let mut rng = StdRng::seed_from_u64(42);
        assert!(sample_logits_array(&flat, 1.0, 0, &mut rng).is_err());
        for temperature in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            assert!(sample_logits_array(&row, temperature, 0, &mut rng).is_err());
        }
    }

    #[test]
    fn invalid_dense_mass_is_rejected() {
        for probs in [vec![], vec![0.0, -1.0, f32::NAN, f32::INFINITY]] {
            let array = MxArray::from_float32(&probs, &[probs.len() as i64]).unwrap();
            let mut rng = StdRng::seed_from_u64(42);
            assert!(sample_dense_distribution(&array, &mut rng).is_err());
        }
    }

    #[test]
    fn device_draw_and_rejection_recover_the_target_distribution() {
        const DRAWS: usize = 4_096;
        const BATCH: usize = 128;
        let target = MxArray::from_float32(&[0.1, 0.3, 0.6, 0.0], &[4]).unwrap();
        let draft = MxArray::from_float32(&[0.6, 0.3, 0.1, 0.0], &[4]).unwrap();
        target.eval();
        draft.eval();
        let mut rng = StdRng::seed_from_u64(92731);
        let mut proposed = [0usize; 4];
        let mut accepted = [0usize; 4];
        let config = crate::sampling::SamplingConfig::default();
        for _ in 0..(DRAWS / BATCH) {
            let draft_arrays: Vec<MxArray> = (0..BATCH)
                .map(|_| sample_dense_distribution_array(&draft, &mut rng).unwrap())
                .collect();
            for token in materialize_draft_tokens(&draft_arrays).unwrap() {
                proposed[token as usize] += 1;
                let (_, result) = crate::sampling::accept_with_residual(
                    &target, &draft, token, &config, &mut rng,
                )
                .unwrap();
                accepted[result as usize] += 1;
            }
        }
        for (name, counts, expected) in [
            ("proposed", proposed, [0.6, 0.3, 0.1, 0.0]),
            ("accepted", accepted, [0.1, 0.3, 0.6, 0.0]),
        ] {
            assert_eq!(
                counts[3], 0,
                "{name}: zero-mass tokens must never be sampled"
            );
            for i in 0..3 {
                let observed = counts[i] as f64 / DRAWS as f64;
                assert!(
                    (observed - expected[i]).abs() < 0.04,
                    "{name}: token {i}: observed {observed}, expected {}",
                    expected[i]
                );
            }
            // Exact chi-square with dof = 2 (3 positive-mass bins): P(X >= chi2) = exp(-chi2 / 2).
            let chi2: f64 = (0..3)
                .map(|i| {
                    let e = expected[i] * DRAWS as f64;
                    (counts[i] as f64 - e).powi(2) / e
                })
                .sum();
            let p_val = (-chi2 / 2.0).exp();
            assert!(
                p_val >= 1e-6,
                "{name}: counts {counts:?}, expected {expected:?}, chi2 {chi2:.2}, p {p_val:.3e}"
            );
        }
    }

    #[test]
    #[ignore = "release microbenchmark; run alone on the GPU"]
    fn benchmark_dense_draw_copy_cost() {
        use std::{hint::black_box, time::Instant};
        for vocab in [32768, 262144] {
            let probs = vec![1.0 / vocab as f32; vocab];
            let array = MxArray::from_float32(&probs, &[vocab as i64]).unwrap();
            array.eval();
            let mut timings = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
            for round in 0..8 {
                let modes = if round % 2 == 0 {
                    [0, 1, 2, 3]
                } else {
                    [3, 2, 1, 0]
                };
                for mode in modes {
                    let mut rng = StdRng::seed_from_u64(42);
                    let started = Instant::now();
                    for _ in 0..200 {
                        let token = match mode {
                            0 => sample_host_probs(&array.to_float32().unwrap(), &mut rng).unwrap(),
                            1 => {
                                // Exact pre-change implementation: two native
                                // scans of the completed shared allocation.
                                let mut mass = 0.0;
                                let mut token = -1;
                                assert!(unsafe {
                                    mlx_sys::mlx_array_positive_probability_mass(
                                        array.handle.0,
                                        &mut mass,
                                    )
                                });
                                let threshold = rng.random::<f64>() * mass;
                                assert!(unsafe {
                                    mlx_sys::mlx_array_probability_index(
                                        array.handle.0,
                                        threshold,
                                        &mut token,
                                    )
                                });
                                token
                            }
                            2 => sample_dense_distribution(&array, &mut rng).unwrap(),
                            _ => {
                                let tokens = (0..7)
                                    .map(|_| {
                                        sample_dense_distribution_array(&array, &mut rng).unwrap()
                                    })
                                    .collect::<Vec<_>>();
                                materialize_draft_tokens(&tokens).unwrap()[0]
                            }
                        };
                        black_box(token);
                    }
                    if round > 0 {
                        let draws = if mode == 3 { 1400.0 } else { 200.0 };
                        timings[mode].push(started.elapsed().as_secs_f64() * 1e6 / draws);
                    }
                }
            }
            for times in &mut timings {
                times.sort_by(f64::total_cmp);
            }
            eprintln!(
                "dense_draw vocab={vocab} copied_us={:.3} shared_cpu_us={:.3} device_us={:.3} device_group7_us_per_draw={:.3}",
                timings[0][3], timings[1][3], timings[2][3], timings[3][3],
            );
        }
    }

    #[test]
    fn sample_logits_with_key_greedy_topk_topp_and_compiled_graph_rng() {
        use crate::array::DType;
        use crate::compiled_graph::{erase_compiled_graphs_matching, invoke_compiled_graph};

        // 1. Greedy without F32 upcast on BF16 and F32 (lowest index on ties).
        for dtype in [DType::BFloat16, DType::Float32] {
            let logits = MxArray::from_float32(&[-1.0, 3.5, 3.5, 2.0, -5.0], &[1, 5])
                .unwrap()
                .astype(dtype)
                .unwrap();
            let key = explicit_key_array(123).unwrap();
            let tok = sample_logits_with_key(&logits, &key, 0.0, 0, 1.0).unwrap();
            assert_eq!(tok.shape().unwrap().as_ref(), &[1, 1]);
            assert_eq!(tok.item_at_int32(0).unwrap(), 1);
        }

        // 2. Top-k + Top-p=0.9 parity vs composed apply_top_k + apply_top_p + sample_logits_array.
        let mut rng_vals = StdRng::seed_from_u64(19);
        for width in [7usize, 64, 2048, 4096, 4101] {
            let row: Vec<f32> = (0..width)
                .map(|i| {
                    if i % 31 == 5 {
                        5.5
                    } else {
                        (rng_vals.random::<f32>() - 0.5) * 4.0
                    }
                })
                .collect();
            for dtype in [DType::Float32, DType::BFloat16] {
                let logits = MxArray::from_float32(&row, &[1, width as i64])
                    .unwrap()
                    .astype(dtype)
                    .unwrap();
                for (temp, top_k, top_p) in [(0.8, 0, 0.9), (0.9, 50, 0.9), (1.0, 10, 1.0)] {
                    for seed in [11u64, 99, 1337] {
                        let key = explicit_key_array(seed).unwrap();
                        let got = sample_logits_with_key(&logits, &key, temp, top_k, top_p)
                            .unwrap()
                            .item_at_int32(0)
                            .unwrap();

                        let mut x = logits
                            .astype(DType::Float32)
                            .unwrap()
                            .div_scalar(temp)
                            .unwrap();
                        if top_k > 0 && i64::from(top_k) < width as i64 {
                            x = crate::sampling::apply_top_k(&x, top_k).unwrap();
                        }
                        if top_p > 0.0 && top_p < 1.0 {
                            x = crate::sampling::apply_top_p(&x, top_p).unwrap();
                        }
                        let probs = crate::nn::Activations::softmax(&x, Some(-1))
                            .unwrap()
                            .reshape(&[-1])
                            .unwrap();
                        let mut ref_rng = StdRng::seed_from_u64(0);
                        // Drive exact same seed via sample_logits_array on filtered logits
                        let _ = &mut ref_rng;
                        let ref_handle = unsafe {
                            mlx_sys::mlx_array_sample_probabilities(probs.handle.0, seed)
                        };
                        let want = MxArray::from_handle(ref_handle, "ref_top_p")
                            .unwrap()
                            .item_at_int32(0)
                            .unwrap();
                        assert_eq!(
                            got, want,
                            "sample_logits_with_key mismatch width={width} {dtype:?} T={temp} k={top_k} p={top_p} seed={seed}"
                        );
                    }
                }
            }
        }

        // 3. Compile-safety: changing explicit `[2]` uint32 keys inside a compiled
        // graph must produce diverse draws (proving RNG is NOT frozen into the tape!).
        let fn_id = 0xDFC1_0000_0000_0042u64;
        let flat_logits = MxArray::from_float32(&vec![0.0f32; 256], &[1, 256]).unwrap();
        let keys_batch = explicit_keys_batch(&(100u64..124u64).collect::<Vec<_>>()).unwrap();
        assert_eq!(keys_batch.shape().unwrap().as_ref(), &[24, 2]);
        let calls = std::cell::Cell::new(0usize);
        let mut builder = |inputs: &[MxArray]| -> Result<Vec<MxArray>> {
            calls.set(calls.get() + 1);
            let tok = sample_logits_with_key(&inputs[0], &inputs[1], 1.0, 50, 0.9)?;
            Ok(vec![tok])
        };
        let mut draws = Vec::new();
        for i in 0..24i64 {
            let key_i = keys_batch
                .slice_axis(0, i, i + 1)
                .unwrap()
                .reshape(&[2])
                .unwrap();
            let out = invoke_compiled_graph(fn_id, &[&flat_logits, &key_i], 1, false, &mut builder)
                .unwrap()
                .expect("compiled graph invoke");
            draws.push(out[0].item_at_int32(0).unwrap());
        }
        erase_compiled_graphs_matching(u64::MAX, fn_id);
        assert_eq!(calls.get(), 1, "compiled graph must trace once and replay");
        let unique: std::collections::HashSet<i32> = draws.iter().copied().collect();
        assert!(
            unique.len() >= 10,
            "compiled sample_logits_with_key must not freeze RNG (got {draws:?})"
        );
    }

    #[test]
    fn sample_talker_logits_matches_unfused_mask_rep_penalty_and_nucleus() {
        use crate::array::DType;

        let vocab = 3072usize;
        let valid_vocab = 2048i32;
        let eos_id = 2150i32;
        let mut rng_vals = StdRng::seed_from_u64(314);
        let raw_logits: Vec<f32> = (0..vocab)
            .map(|i| {
                // Make control tokens artificially high to prove masking suppresses them,
                // while keeping eos_id competitive.
                if i >= valid_vocab as usize && i != eos_id as usize {
                    25.0
                } else if i == eos_id as usize {
                    3.2
                } else {
                    (rng_vals.random::<f32>() - 0.5) * 6.0
                }
            })
            .collect();

        // 64-token history with duplicates, valid tokens, eos, and padding slots (== vocab / -1).
        let mut hist_vals = vec![vocab as i32; 64];
        for (slot, tok) in [3, 17, 17, 42, 512, 1024, eos_id, -1, 999, 3, 2047]
            .into_iter()
            .enumerate()
        {
            hist_vals[slot] = tok;
        }
        let history = MxArray::from_int32(&hist_vals, &[1, 64]).unwrap();

        // Build unfused reference control mask matching qwen3_tts/model.rs
        let mask_vals: Vec<f32> = (0..vocab)
            .map(|i| {
                if (i as i32) < valid_vocab || (i as i32) == eos_id {
                    0.0
                } else {
                    f32::NEG_INFINITY
                }
            })
            .collect();
        let mask = MxArray::from_float32(&mask_vals, &[1, vocab as i64]).unwrap();
        let zero = MxArray::scalar_float(0.0).unwrap();

        for dtype in [DType::Float32, DType::BFloat16] {
            let logits = MxArray::from_float32(&raw_logits, &[1, vocab as i64])
                .unwrap()
                .astype(dtype)
                .unwrap();

            for (temp, top_k, top_p, rep_penalty) in [
                (0.0, 0, 1.0, 1.05),
                (0.9, 50, 1.0, 1.05),
                (0.9, 50, 0.9, 1.25),
                (0.7, 0, 0.85, 1.0),
            ] {
                // Unfused reference matching qwen3_tts/model.rs lines 771-785
                let mut ref_x = logits.astype(DType::Float32).unwrap().add(&mask).unwrap();
                if rep_penalty != 1.0 {
                    let clamped_hist: Vec<i32> = hist_vals
                        .iter()
                        .map(|&t| {
                            if t >= 0 && (t as usize) < vocab {
                                t
                            } else {
                                vocab as i32
                            }
                        })
                        .collect();
                    let h_arr = MxArray::from_int32(&clamped_hist, &[1, 64]).unwrap();
                    let p_vals =
                        MxArray::from_float32(&vec![rep_penalty as f32; 64], &[1, 64]).unwrap();
                    let p_ones =
                        MxArray::ones(&[1, (vocab + 1) as i64], Some(DType::Float32)).unwrap();
                    let mult = p_ones
                        .put_along_axis(&h_arr, &p_vals, 1)
                        .unwrap()
                        .slice_axis(1, 0, vocab as i64)
                        .unwrap();
                    ref_x = ref_x
                        .less(&zero)
                        .unwrap()
                        .where_(&ref_x.mul(&mult).unwrap(), &ref_x.div(&mult).unwrap())
                        .unwrap();
                }

                for seed in [7u64, 42, 2026] {
                    let key = explicit_key_array(seed).unwrap();
                    let got = sample_talker_logits(
                        &logits,
                        &key,
                        Some(&history),
                        eos_id,
                        valid_vocab,
                        temp,
                        top_k,
                        top_p,
                        rep_penalty,
                    )
                    .unwrap()
                    .item_at_int32(0)
                    .unwrap();

                    assert!(
                        got < valid_vocab || got == eos_id,
                        "control token {got} leaked past valid_vocab={valid_vocab}, eos={eos_id}"
                    );

                    let want = if temp <= 1e-6 {
                        ref_x
                            .argmax(-1, Some(true))
                            .unwrap()
                            .astype(DType::Int32)
                            .unwrap()
                            .item_at_int32(0)
                            .unwrap()
                    } else {
                        let mut x = ref_x.div_scalar(temp).unwrap();
                        if top_k > 0 && i64::from(top_k) < vocab as i64 {
                            x = crate::sampling::apply_top_k(&x, top_k).unwrap();
                        }
                        if top_p > 0.0 && top_p < 1.0 {
                            x = crate::sampling::apply_top_p(&x, top_p).unwrap();
                        }
                        let probs = crate::nn::Activations::softmax(&x, Some(-1))
                            .unwrap()
                            .reshape(&[-1])
                            .unwrap();
                        let h = unsafe {
                            mlx_sys::mlx_array_sample_probabilities(probs.handle.0, seed)
                        };
                        MxArray::from_handle(h, "ref_talker")
                            .unwrap()
                            .item_at_int32(0)
                            .unwrap()
                    };

                    assert_eq!(
                        got, want,
                        "sample_talker_logits mismatch {dtype:?} T={temp} k={top_k} p={top_p} rep={rep_penalty} seed={seed}"
                    );
                }
            }
        }

        // All-masked (-inf) non-greedy returns -1.
        let neg_inf = MxArray::from_float32(&vec![f32::NEG_INFINITY; 64], &[1, 64]).unwrap();
        let key = explicit_key_array(1).unwrap();
        let tok = sample_talker_logits(&neg_inf, &key, None, 60, 32, 1.0, 0, 0.9, 1.0)
            .unwrap()
            .item_at_int32(0)
            .unwrap();
        assert_eq!(tok, -1);
    }

    #[test]
    fn sample_talker_logits_near_tie_top_p_matches_unfused_on_cuda() {
        if !crate::accelerator::cuda_ops_available() {
            return;
        }
        // 3,700 logits at 0.0 and 396 logits at -2^-22 (~5.82e-11 prob gap < 1e-10
        // cutoff tolerance in sample_talker_logits_unfused): at top_p = 0.9 all
        // 4,096 candidates stay eligible and must match the unfused draw across seeds.
        let mut vals = vec![0.0f32; 4096];
        for v in &mut vals[3700..] {
            *v = -(2.0f32.powi(-22));
        }
        let logits = MxArray::from_float32(&vals, &[1, 4096]).unwrap();
        let filtered = crate::sampling::apply_top_p(&logits, 0.9).unwrap();
        let probs = crate::nn::Activations::softmax(&filtered, Some(-1))
            .unwrap()
            .reshape(&[-1])
            .unwrap();
        for seed in 0u64..16 {
            let key = explicit_key_array(seed).unwrap();
            let got = sample_talker_logits(&logits, &key, None, -1, 0, 1.0, 0, 0.9, 1.0)
                .unwrap()
                .item_at_int32(0)
                .unwrap();
            let h = unsafe { mlx_sys::mlx_array_sample_probabilities(probs.handle.0, seed) };
            let want = MxArray::from_handle(h, "ref_near_tie")
                .unwrap()
                .item_at_int32(0)
                .unwrap();
            assert_eq!(
                got, want,
                "near-tie top_p=0.9 draw diverged on seed={seed}: got={got} want={want}"
            );
        }
    }
}
