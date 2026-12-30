use mlx_core::accelerator::cuda_ops_available;
use mlx_core::array::{DType, MxArray};
use mlx_core::compiled_graph::{erase_compiled_graphs_matching, invoke_compiled_graph};
use mlx_core::nn::Activations;
use mlx_core::sampling::dense_draw::{
    explicit_key_array, explicit_keys_batch, materialize_draft_tokens, sample_dense_distribution,
    sample_dense_distribution_array, sample_dense_distribution_batch_array, sample_host_probs,
    sample_logits_array, sample_logits_with_key, sample_talker_logits,
};
use mlx_core::sampling::{SamplingConfig, accept_with_residual, apply_top_k, apply_top_p};
use napi::bindgen_prelude::Result;
use rand::{RngExt, SeedableRng, rngs::StdRng};

#[test]
fn zero_uniform_endpoint_cannot_select_a_zero_probability_token() {
    let probabilities = MxArray::from_float32(&[0.0, 1.0, 0.0], &[3]).unwrap();
    let uniforms = MxArray::from_float32(&[0.5, 0.0, 0.9], &[3]).unwrap();
    let handle = unsafe {
        mlx_sys::mlx_array_sample_probabilities_uniforms_for_test(
            probabilities.as_raw_ptr(),
            uniforms.as_raw_ptr(),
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
                logits.as_raw_ptr(),
                uniforms.as_raw_ptr(),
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
        .astype(DType::Float32)
        .unwrap()
        .div_scalar(temperature)
        .unwrap();
    if top_k > 0 && i64::from(top_k) < x.shape_at(1).unwrap() {
        x = apply_top_k(&x, top_k).unwrap();
    }
    let probabilities = Activations::softmax(&x, Some(-1))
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
            for dtype in [DType::Float32, DType::BFloat16] {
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
                            let fused =
                                sample_logits_array(&logits, temperature, top_k, &mut fused_rng)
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
    let config = SamplingConfig::default();
    for _ in 0..(DRAWS / BATCH) {
        let draft_arrays: Vec<MxArray> = (0..BATCH)
            .map(|_| sample_dense_distribution_array(&draft, &mut rng).unwrap())
            .collect();
        for token in materialize_draft_tokens(&draft_arrays).unwrap() {
            proposed[token as usize] += 1;
            let (_, result) =
                accept_with_residual(&target, &draft, token, &config, &mut rng).unwrap();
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
                                    array.as_raw_ptr(),
                                    &mut mass,
                                )
                            });
                            let threshold = rng.random::<f64>() * mass;
                            assert!(unsafe {
                                mlx_sys::mlx_array_probability_index(
                                    array.as_raw_ptr(),
                                    threshold,
                                    &mut token,
                                )
                            });
                            token
                        }
                        2 => sample_dense_distribution(&array, &mut rng).unwrap(),
                        _ => {
                            let tokens = (0..7)
                                .map(|_| sample_dense_distribution_array(&array, &mut rng).unwrap())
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
                        x = apply_top_k(&x, top_k).unwrap();
                    }
                    if top_p > 0.0 && top_p < 1.0 {
                        x = apply_top_p(&x, top_p).unwrap();
                    }
                    let probs = Activations::softmax(&x, Some(-1))
                        .unwrap()
                        .reshape(&[-1])
                        .unwrap();
                    let mut ref_rng = StdRng::seed_from_u64(0);
                    // Drive exact same seed via sample_logits_array on filtered logits
                    let _ = &mut ref_rng;
                    let ref_handle = unsafe {
                        mlx_sys::mlx_array_sample_probabilities(probs.as_raw_ptr(), seed)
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
                let p_ones = MxArray::ones(&[1, (vocab + 1) as i64], Some(DType::Float32)).unwrap();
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
                        x = apply_top_k(&x, top_k).unwrap();
                    }
                    if top_p > 0.0 && top_p < 1.0 {
                        x = apply_top_p(&x, top_p).unwrap();
                    }
                    let probs = Activations::softmax(&x, Some(-1))
                        .unwrap()
                        .reshape(&[-1])
                        .unwrap();
                    let h = unsafe {
                        mlx_sys::mlx_array_sample_probabilities(probs.as_raw_ptr(), seed)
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
    if !cuda_ops_available() {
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
    let filtered = apply_top_p(&logits, 0.9).unwrap();
    let probs = Activations::softmax(&filtered, Some(-1))
        .unwrap()
        .reshape(&[-1])
        .unwrap();
    for seed in 0u64..16 {
        let key = explicit_key_array(seed).unwrap();
        let got = sample_talker_logits(&logits, &key, None, -1, 0, 1.0, 0, 0.9, 1.0)
            .unwrap()
            .item_at_int32(0)
            .unwrap();
        let h = unsafe { mlx_sys::mlx_array_sample_probabilities(probs.as_raw_ptr(), seed) };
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

#[test]
fn sample_dense_distribution_batch_matches_single_row_bit_for_bit() {
    // 1. Mixed normal, peaked, sparse, uniform-tie, and degenerate (zero/neg/NaN/Inf) rows.
    let vocab = 64usize;
    let mut rows_data: Vec<Vec<f32>> = Vec::new();
    // Row 0: normal smooth distribution with zeros
    rows_data.push(
        (0..vocab)
            .map(|i| if i % 5 == 0 { 0.0 } else { (i + 1) as f32 })
            .collect(),
    );
    // Row 1: sharp peak + finite noise + negative/NaN/Inf entries
    rows_data.push(
        (0..vocab)
            .map(|i| match i {
                0 => f32::NAN,
                1 => -0.5,
                2 => f32::INFINITY,
                17 => 50.0,
                _ => 0.25,
            })
            .collect(),
    );
    // Row 2: exact uniform ties across all tokens
    rows_data.push(vec![1.0 / vocab as f32; vocab]);
    // Row 3: degenerate all-zero row -> must return -1
    rows_data.push(vec![0.0; vocab]);
    // Row 4: degenerate mixed NaN / -1 / +Inf / -0.0 -> must return -1
    rows_data.push(
        (0..vocab)
            .map(|i| match i % 4 {
                0 => 0.0,
                1 => -1.0,
                2 => f32::NAN,
                _ => f32::INFINITY,
            })
            .collect(),
    );
    // Row 5: single valid mass at last index
    let mut last_only = vec![0.0f32; vocab];
    last_only[vocab - 1] = 1.0;
    rows_data.push(last_only);

    let m = rows_data.len();
    let flat: Vec<f32> = rows_data.iter().flatten().copied().collect();
    let probs = MxArray::from_float32(&flat, &[m as i64, vocab as i64]).unwrap();

    // Also build a non-contiguous [M, V] view via transpose + slice from a wider buffer,
    // and a non-contiguous [M, 2] keys slice to verify stride handling.
    let padded_vocab = vocab * 2 + 3;
    let mut padded = vec![99.0f32; m * padded_vocab];
    for r in 0..m {
        for c in 0..vocab {
            padded[r * padded_vocab + (c * 2 + 1)] = rows_data[r][c];
        }
    }
    let padded_mat = MxArray::from_float32(&padded, &[m as i64, padded_vocab as i64]).unwrap();
    let non_contig_probs = padded_mat
        .slice(&[0, 1], &[m as i64, (vocab * 2 + 1) as i64])
        .unwrap()
        .reshape(&[m as i64, vocab as i64, 2])
        .unwrap()
        .slice(&[0, 0, 0], &[m as i64, vocab as i64, 1])
        .unwrap()
        .squeeze(Some(&[2]))
        .unwrap();

    // Reference helper: invoke single-row `mlx_array_sample_probabilities` with an exact seed.
    let single_row_ref = |row_vals: &[f32], seed: u64| -> i32 {
        let row_arr = MxArray::from_float32(row_vals, &[row_vals.len() as i64]).unwrap();
        let h = unsafe { mlx_sys::mlx_array_sample_probabilities(row_arr.as_raw_ptr(), seed) };
        MxArray::from_handle(h, "ref_single_row")
            .unwrap()
            .item_at_int32(0)
            .unwrap()
    };

    // 2. Compile-replay with fresh keys across multiple rounds: must match single-row
    // bit-for-bit on EVERY round AND produce diverse draws on the uniform row.
    let mut uniform_draws = std::collections::HashSet::new();
    for round in 0u64..16 {
        let seeds: Vec<u64> = (0..m)
            .map(|i| 0xA5A5_0000_0000_0001u64.wrapping_add(round * 1009 + i as u64 * 17))
            .collect();
        let keys = explicit_keys_batch(&seeds).unwrap();

        // Build a non-contiguous keys view by slicing from a 2x-padded `[M, 4]` buffer.
        let mut padded_key_words = Vec::with_capacity(m * 4);
        for &seed in &seeds {
            padded_key_words.push(0xDEAD_BEEFu32);
            padded_key_words.push((seed >> 32) as u32);
            padded_key_words.push(seed as u32);
            padded_key_words.push(0xCAFE_BABEu32);
        }
        let non_contig_keys = MxArray::from_uint32(&padded_key_words, &[m as i64, 4])
            .unwrap()
            .slice(&[0, 1], &[m as i64, 3])
            .unwrap();

        for (label, p_arr, k_arr) in [
            ("contiguous", &probs, &keys),
            ("non_contiguous", &non_contig_probs, &non_contig_keys),
        ] {
            let out = sample_dense_distribution_batch_array(p_arr, k_arr).unwrap();
            assert_eq!(out.shape().unwrap().as_ref(), &[m as i64]);
            assert_eq!(out.dtype().unwrap(), DType::Int32);
            out.eval();
            let got = out.to_int32().unwrap();
            for (i, &seed) in seeds.iter().enumerate() {
                let want = single_row_ref(&rows_data[i], seed);
                assert_eq!(
                    got[i], want,
                    "batch vs single-row mismatch ({label}) round={round} row={i} seed={seed}"
                );
            }
            assert_eq!(got[3], -1, "all-zero row must return -1");
            assert_eq!(got[4], -1, "NaN/neg/Inf row must return -1");
            assert_eq!(
                got[5],
                (vocab - 1) as i32,
                "single-mass row must return V-1"
            );
            if label == "contiguous" {
                uniform_draws.insert(got[2]);
            }
        }
    }
    assert!(
        uniform_draws.len() >= 6,
        "compiled batch draw must not freeze keys across replays (got {uniform_draws:?})"
    );

    // 3. Larger vocab + M=1 edge case parity.
    let wide_v = 4096usize;
    let wide_row: Vec<f32> = (0..wide_v)
        .map(|i| {
            if i % 13 == 0 {
                0.0
            } else {
                ((i * 37) % 101 + 1) as f32
            }
        })
        .collect();
    let wide_p = MxArray::from_float32(&wide_row, &[1, wide_v as i64]).unwrap();
    let wide_seed = 0x1234_5678_9ABC_DEF0u64;
    let wide_k = explicit_keys_batch(&[wide_seed]).unwrap();
    let wide_got = sample_dense_distribution_batch_array(&wide_p, &wide_k)
        .unwrap()
        .item_at_int32(0)
        .unwrap();
    assert_eq!(wide_got, single_row_ref(&wide_row, wide_seed));

    // 4. Input validation errors.
    let flat_1d = MxArray::from_float32(&[0.5, 0.5], &[2]).unwrap();
    let good_2d = MxArray::from_float32(&[0.5, 0.5, 0.25, 0.75], &[2, 2]).unwrap();
    let keys_2 = explicit_keys_batch(&[1, 2]).unwrap();
    let keys_1 = explicit_keys_batch(&[1]).unwrap();
    let keys_i32 = MxArray::from_int32(&[1, 2, 3, 4], &[2, 2]).unwrap();
    let probs_bf16 = good_2d.astype(DType::BFloat16).unwrap();
    assert!(sample_dense_distribution_batch_array(&flat_1d, &keys_2).is_err());
    assert!(sample_dense_distribution_batch_array(&good_2d, &keys_1).is_err());
    assert!(sample_dense_distribution_batch_array(&good_2d, &keys_i32).is_err());
    assert!(sample_dense_distribution_batch_array(&probs_bf16, &keys_2).is_err());
}
