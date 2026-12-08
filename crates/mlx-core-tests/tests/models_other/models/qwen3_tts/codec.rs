use mlx_core::{
    array::{DType, MxArray},
    models::qwen3_tts::{codec::*, transformer::Decoder, weights::Weights},
    nn::{
        Activations, Conv1d, Linear,
        causal_conv::{CausalConv1d, CausalTransposeConv1d, ConvState},
    },
};
use napi::Result;
use std::{collections::HashMap, sync::atomic::AtomicBool};

mod tests {
    use super::*;
    use mlx_core::models::qwen3_tts::weights::eval_chunks;

    #[test]
    fn decoder_dtype_guard_rejects_half_weights() {
        let tensors = |decoder_dtype: DType| {
            HashMap::from([
                (
                    "decoder.pre_transformer.input_proj.weight".to_string(),
                    MxArray::from_float32(&[0.; 4], &[2, 2])
                        .unwrap()
                        .astype(decoder_dtype)
                        .unwrap(),
                ),
                (
                    "decoder.decoder.0.conv.weight".to_string(),
                    MxArray::from_float32(&[0.; 8], &[2, 2, 2])
                        .unwrap()
                        .astype(decoder_dtype)
                        .unwrap(),
                ),
                // The encoder is a separate family with its own checks.
                (
                    "encoder.encoder.0.conv.weight".to_string(),
                    MxArray::from_float32(&[0.; 4], &[2, 2]).unwrap(),
                ),
            ])
        };
        check_decoder_dtype(&tensors(DType::Float32)).unwrap();
        let err = check_decoder_dtype(&tensors(DType::BFloat16)).unwrap_err();
        assert!(err.reason.contains("must be float32"), "{err:?}");
    }

    /// `prepare_prefix` must retain bit-identical state: async-evaluating the
    /// histories between frames and skipping the conv stack before its tail
    /// cannot change the continuation's PCM bits.
    #[test]
    #[ignore = "Requires a Qwen3-TTS checkpoint in TTS_TEST_MODEL"]
    fn prepare_prefix_matches_per_frame() {
        use mlx_core::models::qwen3_tts::config::{CodecConfig, read_json};
        use mlx_core::models::qwen3_tts::weights::Weights;
        use std::path::Path;

        let root = Path::new(&std::env::var("TTS_TEST_MODEL").unwrap()).join("speech_tokenizer");
        let weights = Weights::load(&root).unwrap();
        let config: CodecConfig = read_json(&root.join("config.json")).unwrap();
        let codec = CodecDecoder::load(&weights, config).unwrap();
        let groups = codec.config.decoder_config.num_quantizers as i64;
        // 19 prefix frames fill the state; 4 continuation frames decode
        // through it so history differences surface in the PCM bits.
        let values: Vec<i32> = (0..23 * groups)
            .map(|i| ((i * 37 + 11) % 1024) as i32)
            .collect();
        let codes = MxArray::from_int32(&values, &[1, 23, groups]).unwrap();
        let prefix = codes.slice_axis(1, 0, 19).unwrap();
        let continuation = codes.slice_axis(1, 19, 23).unwrap();
        assert!(codec.conv_stack_frames() < 19);
        let prepared = codec
            .prepare_prefix(&prefix, &AtomicBool::new(false))
            .unwrap();
        let mut legacy = codec.state();
        for frame in 0..19i64 {
            let _ = codec
                .step(
                    &prefix.slice_axis(1, frame, frame + 1).unwrap(),
                    &mut legacy,
                )
                .unwrap();
            legacy.eval().unwrap();
        }
        let decode = |mut state: CodecState| {
            codec
                .step(&continuation, &mut state)
                .unwrap()
                .to_float32()
                .unwrap()
        };
        let a = decode(prepared.fork().unwrap());
        let b = decode(legacy);
        assert_eq!(a.len(), b.len());
        for (i, (x, y)) in a.iter().zip(b.iter()).enumerate() {
            assert_eq!(
                x.to_bits(),
                y.to_bits(),
                "sample {i}: prepared prefix changed PCM bits"
            );
        }
    }

    #[test]
    fn stacked_rvq_decode_matches_per_book_loop() -> Result<()> {
        let make = |shape: &[i64], seed: f32| -> MxArray {
            let n: i64 = shape.iter().product();
            let data: Vec<f32> = (0..n)
                .map(|i| ((i as f32 + seed) * 0.173).sin() * 0.5)
                .collect();
            MxArray::from_float32(&data, shape).unwrap()
        };
        let count = 15usize;
        let vocab = 64i64;
        let dim = 32i64;
        let out_dim = 48i64;
        let books: Vec<MxArray> = (0..count)
            .map(|i| make(&[vocab, dim], (i as f32 + 1.0) * 3.1))
            .collect();
        let proj_w = make(&[out_dim, 1, dim], 7.0);
        let proj_b = make(&[out_dim], 1.5);
        let out_conv =
            Conv1d::from_weights(&proj_w, Some(&proj_b), Some(1), Some(0), Some(1), Some(1))?;

        let stacked = Rvq::from_books(books.clone(), out_conv)?;
        let mut derived = Vec::new();
        stacked.collect_derived(&mut derived);
        eval_chunks(&derived)?;
        assert!(matches!(stacked.books, Codebooks::Stacked { .. }));

        let separate = Rvq {
            books: Codebooks::Separate(books),
            output: Conv1d::from_weights(
                &proj_w,
                Some(&proj_b),
                Some(1),
                Some(0),
                Some(1),
                Some(1),
            )?,
        };

        for (b, t) in [(1i64, 1i64), (1, 8), (2, 5)] {
            let total_groups = (count + 1) as i64;
            let vals: Vec<i32> = (0..b * t * total_groups)
                .map(|i| ((i * 29 + 7) % vocab) as i32)
                .collect();
            let codes = MxArray::from_int32(&vals, &[b, t, total_groups])?;
            let got = stacked.decode(&codes, 1)?.to_float32_vec()?;
            let want = separate.decode(&codes, 1)?.to_float32_vec()?;
            assert_eq!(got.len(), want.len());
            let max_diff = got
                .iter()
                .zip(&want)
                .map(|(x, y)| (x - y).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_diff < 1e-5,
                "stacked RVQ mismatch b={b} t={t}: max_diff={max_diff}"
            );
        }
        Ok(())
    }

    #[test]
    fn fused_snake_residual_conv_stack_matches_unfused_reference() -> Result<()> {
        let make = |shape: &[i64], seed: f32| -> MxArray {
            let n: i64 = shape.iter().product();
            let data: Vec<f32> = (0..n)
                .map(|i| ((i as f32 + seed) * 0.23).sin() * 0.35)
                .collect();
            MxArray::from_float32(&data, shape).unwrap()
        };
        let make_snake = |ch: i64, seed: f32| -> Result<(Snake, MxArray, MxArray)> {
            let raw_a = make(&[ch], seed);
            let raw_b = make(&[ch], seed + 1.7);
            let snake = Snake::from_raw(&raw_a, &raw_b)?;
            let alpha = raw_a.reshape(&[-1])?.exp()?;
            let beta = raw_b.reshape(&[-1])?.exp()?.add_scalar(1e-9)?;
            Ok((snake, alpha, beta))
        };
        let unfused_snake = |x: &MxArray, alpha: &MxArray, beta: &MxArray| -> Result<MxArray> {
            x.add(&x.mul(alpha)?.sin()?.square()?.div(beta)?)
        };

        // 2 blocks: ch 16 -> up(stride=2) -> ch 8 (3 dilations 1,3,9) -> up(stride=2) -> ch 4 (3 dilations 1,3,9) -> final_conv -> 1
        let initial =
            CausalConv1d::new_deferred(&make(&[16, 3, 12], 0.5), Some(&make(&[16], 0.9)), 1, 1)?;
        let (b0_act, b0_a, b0_b) = make_snake(16, 1.0)?;
        let b0_up =
            CausalTransposeConv1d::new_deferred(make(&[8, 4, 16], 2.0), Some(make(&[8], 2.5)), 2)?;
        let mut b0_res = Vec::new();
        let mut b0_res_ref = Vec::new();
        for (j, &dil) in [1u32, 3, 9].iter().enumerate() {
            let s = 3.0 + j as f32 * 2.0;
            let (f, fa, fb) = make_snake(8, s)?;
            let c1 = CausalConv1d::new_deferred(
                &make(&[8, 3, 8], s + 0.3),
                Some(&make(&[8], s + 0.5)),
                dil,
                1,
            )?;
            let (sec, sa, sb) = make_snake(8, s + 0.8)?;
            let c2 = CausalConv1d::new_deferred(
                &make(&[8, 1, 8], s + 1.1),
                Some(&make(&[8], s + 1.3)),
                1,
                1,
            )?;
            b0_res.push(Residual {
                first: f,
                conv1: c1,
                second: sec,
                conv2: c2,
            });
            b0_res_ref.push((fa, fb, sa, sb));
        }

        let (b1_act, b1_a, b1_b) = make_snake(8, 10.0)?;
        let b1_up =
            CausalTransposeConv1d::new_deferred(make(&[4, 4, 8], 11.0), Some(make(&[4], 11.5)), 2)?;
        let mut b1_res = Vec::new();
        let mut b1_res_ref = Vec::new();
        for (j, &dil) in [1u32, 3, 9].iter().enumerate() {
            let s = 12.0 + j as f32 * 2.0;
            let (f, fa, fb) = make_snake(4, s)?;
            let c1 = CausalConv1d::new_deferred(
                &make(&[4, 3, 4], s + 0.3),
                Some(&make(&[4], s + 0.5)),
                dil,
                1,
            )?;
            let (sec, sa, sb) = make_snake(4, s + 0.8)?;
            let c2 = CausalConv1d::new_deferred(
                &make(&[4, 1, 4], s + 1.1),
                Some(&make(&[4], s + 1.3)),
                1,
                1,
            )?;
            b1_res.push(Residual {
                first: f,
                conv1: c1,
                second: sec,
                conv2: c2,
            });
            b1_res_ref.push((fa, fb, sa, sb));
        }

        let (final_act, fin_a, fin_b) = make_snake(4, 20.0)?;
        let final_conv =
            CausalConv1d::new_deferred(&make(&[1, 3, 4], 21.0), Some(&make(&[1], 21.5)), 1, 1)?;

        let blocks = vec![
            DecoderBlock {
                act: b0_act,
                up: b0_up,
                residuals: b0_res,
            },
            DecoderBlock {
                act: b1_act,
                up: b1_up,
                residuals: b1_res,
            },
        ];
        let block_refs = [(b0_a, b0_b, b0_res_ref), (b1_a, b1_b, b1_res_ref)];

        // Materialize all deferred weights in one batch.
        let mut derived = Vec::new();
        if let Some(w) = initial.gemm_weight_ref() {
            derived.push(w);
        }
        for blk in &blocks {
            blk.collect_derived(&mut derived);
        }
        final_act.collect_derived(&mut derived);
        if let Some(w) = final_conv.gemm_weight_ref() {
            derived.push(w);
        }
        eval_chunks(&derived)?;

        let input = make(&[1, 8, 12], 30.0);
        let new_states = || {
            (
                ConvState::default(),
                blocks
                    .iter()
                    .map(|b| BlockState {
                        up: ConvState::default(),
                        residuals: b
                            .residuals
                            .iter()
                            .map(|_| ResidualState::default())
                            .collect(),
                    })
                    .collect::<Vec<_>>(),
                ConvState::default(),
            )
        };
        let (mut f_init, mut f_blocks, mut f_fin) = new_states();
        let (mut r_init, mut r_blocks, mut r_fin) = new_states();

        let mut at = 0i64;
        for chunk in [1i64, 1, 2, 4] {
            let x_chunk = input.slice_axis(1, at, at + chunk)?;
            at += chunk;

            // Fused path
            let init_nb = initial.step_without_bias(&x_chunk, &mut f_init)?;
            let mut next_act = blocks[0].act.forward_with_bias(&init_nb, initial.bias())?;
            for (idx, (blk, st)) in blocks.iter().zip(&mut f_blocks).enumerate() {
                let after = blocks.get(idx + 1).map_or(&final_act, |nb| &nb.act);
                next_act = blk.step_fused(&next_act, st, after)?;
            }
            let fused_out = final_conv
                .step(&next_act, &mut f_fin)?
                .clip(Some(-1.), Some(1.))?
                .to_float32_vec()?;

            // Unfused reference path
            let mut rx = initial.step(&x_chunk, &mut r_init)?;
            for ((blk, st), (ba, bb, res_refs)) in blocks.iter().zip(&mut r_blocks).zip(&block_refs)
            {
                rx = blk.up.step(&unfused_snake(&rx, ba, bb)?, &mut st.up)?;
                for ((res, rst), (fa, fb, sa, sb)) in
                    blk.residuals.iter().zip(&mut st.residuals).zip(res_refs)
                {
                    let h = res
                        .conv1
                        .step(&unfused_snake(&rx, fa, fb)?, &mut rst.first)?;
                    rx = rx.add(
                        &res.conv2
                            .step(&unfused_snake(&h, sa, sb)?, &mut rst.second)?,
                    )?;
                }
            }
            let ref_out = final_conv
                .step(&unfused_snake(&rx, &fin_a, &fin_b)?, &mut r_fin)?
                .clip(Some(-1.), Some(1.))?
                .to_float32_vec()?;

            assert_eq!(fused_out.len(), ref_out.len());
            let max_diff = fused_out
                .iter()
                .zip(&ref_out)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_diff < 1e-4,
                "chunk={chunk}: fused conv_stack diverged from unfused by {max_diff}"
            );
        }
        Ok(())
    }

    #[test]
    fn fp16_snake_beta_negative_beta_avoids_reciprocal_overflow_and_nan() -> Result<()> {
        // For FP16 `raw_beta = -12.0`, `exp(-12) ≈ 6.144e-6`, whose FP16
        // reciprocal overflows 65504 to `+inf`, turning `0 * inf` into `NaN`
        // at `x = 0`. `Snake::from_raw` must compute `alpha` and `inv_beta` in
        // Float32 so all three Snake paths stay finite and exact at zero.
        let ch = 4usize;
        let raw_alpha_f16 = MxArray::from_float32(&[-0.5, 0.0, -1.0, -0.25], &[ch as i64])?
            .astype(DType::Float16)?;
        let raw_beta_f16 =
            MxArray::from_float32(&[-12.0; 4], &[ch as i64])?.astype(DType::Float16)?;
        let snake = Snake::from_raw(&raw_alpha_f16, &raw_beta_f16)?;
        assert_eq!(snake.alpha.dtype()?, DType::Float32);
        assert_eq!(snake.inv_beta.dtype()?, DType::Float32);
        let inv_beta_vals = snake.inv_beta.to_float32_vec()?;
        assert!(
            inv_beta_vals.iter().all(|v| v.is_finite() && *v > 65504.0),
            "Float32 inv_beta should preserve >FP16-max finite value (~1.63e5), got {inv_beta_vals:?}"
        );

        let a_ref = raw_alpha_f16.to_float32_vec()?;
        let b_ref = raw_beta_f16.to_float32_vec()?;
        let ref_snake_f16 = |z_vals: &[f32], shape: &[i64]| -> Result<Vec<f32>> {
            let out_f32: Vec<f32> = z_vals
                .iter()
                .enumerate()
                .map(|(idx, &z)| {
                    let c = idx % ch;
                    let a = f64::from(a_ref[c]).exp();
                    let b = f64::from(b_ref[c]).exp() + 1e-9;
                    let s = (f64::from(z) * a).sin();
                    (f64::from(z) + (s * s) / b) as f32
                })
                .collect();
            MxArray::from_float32(&out_f32, shape)?
                .astype(DType::Float16)?
                .to_float32_vec()
        };

        let row_vals = [0.0f32, 1e-4, -1e-4, 1e-3, 0.5];
        let shape = [1i64, row_vals.len() as i64, ch as i64];
        let x_data: Vec<f32> = row_vals
            .iter()
            .flat_map(|&v| std::iter::repeat_n(v, ch))
            .collect();
        let x_f16 = MxArray::from_float32(&x_data, &shape)?.astype(DType::Float16)?;
        let x_q = x_f16.to_float32_vec()?;

        let assert_fp16_close = |label: &str, got: &[f32], want: &[f32], z_in: &[f32]| {
            assert_eq!(got.len(), want.len(), "{label}: length mismatch");
            for i in 0..got.len() {
                assert!(
                    got[i].is_finite(),
                    "{label}[{i}]: non-finite output {} (z={})",
                    got[i],
                    z_in[i]
                );
                if z_in[i] == 0.0 {
                    assert_eq!(got[i], 0.0, "{label}[{i}]: expected exact 0.0 at z=0");
                }
                let tol = 1e-4f32.max(want[i].abs() * 2e-3);
                assert!(
                    (got[i] - want[i]).abs() <= tol,
                    "{label}[{i}] (z={}): got {} want {} (tol={tol})",
                    z_in[i],
                    got[i],
                    want[i]
                );
            }
        };

        // 1. forward
        let y = snake.forward(&x_f16)?;
        assert_eq!(y.dtype()?, DType::Float16);
        let y_vals = y.to_float32_vec()?;
        let y_ref = ref_snake_f16(&x_q, &shape)?;
        assert_fp16_close("forward", &y_vals, &y_ref, &x_q);

        // 2. forward_with_bias (exercises z = 0 both at x = 0 and cancellation x = -bias)
        let bias_f16 = MxArray::from_float32(&[0.0, 1e-4, -1e-4, 0.0], &[ch as i64])?
            .astype(DType::Float16)?;
        let yb = snake.forward_with_bias(&x_f16, Some(&bias_f16))?;
        assert_eq!(yb.dtype()?, DType::Float16);
        let z_bias = x_f16.add(&bias_f16)?.to_float32_vec()?;
        let yb_ref = ref_snake_f16(&z_bias, &shape)?;
        assert_fp16_close("forward_with_bias", &yb.to_float32_vec()?, &yb_ref, &z_bias);

        // 3. forward_with_bias_residual (both with and without bias)
        let res_data: Vec<f32> = [0.0f32, -1e-4, 1e-4, -1e-3, 0.0]
            .iter()
            .flat_map(|&v| std::iter::repeat_n(v, ch))
            .collect();
        let res_f16 = MxArray::from_float32(&res_data, &shape)?.astype(DType::Float16)?;
        for (label, opt_bias) in [
            ("forward_with_bias_residual(some)", Some(&bias_f16)),
            ("forward_with_bias_residual(none)", None),
        ] {
            let (h, yr) = snake.forward_with_bias_residual(&x_f16, opt_bias, &res_f16)?;
            assert_eq!(h.dtype()?, DType::Float16);
            assert_eq!(yr.dtype()?, DType::Float16);
            let h_q = h.to_float32_vec()?;
            let x_plus_b = match opt_bias {
                Some(b) => x_f16.add(b)?,
                None => x_f16.clone(),
            };
            let expected_h = x_plus_b.add(&res_f16)?.to_float32_vec()?;
            assert_eq!(h_q, expected_h, "{label}: residual sum mismatch");
            let yr_ref = ref_snake_f16(&h_q, &shape)?;
            assert_fp16_close(label, &yr.to_float32_vec()?, &yr_ref, &h_q);
        }
        Ok(())
    }

    #[test]
    fn fp16_snake_beta_preserves_per_op_bias_and_residual_rounding() -> Result<()> {
        // In FP16, 1.0 has 1 ULP = 2^-10 and an even LSB, so `f16(1.0 + 2^-11) == 1.0`.
        // Adding `residual = -1.0` after rounding `x + bias` to FP16 cancels to exact 0.0;
        // keeping `x + bias` unrounded in F32 leaves `2^-11`, which `raw_beta = -12.0`
        // (`inv_beta ≈ 1.63e5`) amplifies into a non-zero activation (~0.039).
        let half_ulp = 1.0_f32 / 2048.0; // 2^-11 (exact in FP16)
        let one_ulp = 1.0_f32 / 1024.0; // 2^-10 (exact in FP16)
        let two_ulp = 1.0_f32 / 512.0; // 2^-9  (exact in FP16)

        let raw_alpha =
            MxArray::from_float32(&[0.0, 0.0, -3.0, -4.0], &[4])?.astype(DType::Float16)?;
        let raw_beta =
            MxArray::from_float32(&[-12.0, -12.0, -3.0, -4.0], &[4])?.astype(DType::Float16)?;
        let snake = Snake::from_raw(&raw_alpha, &raw_beta)?;

        let x = MxArray::from_float32(&[1.0, 1.0 + one_ulp, 0.5, -1.0], &[1, 1, 4])?
            .astype(DType::Float16)?;
        let bias = MxArray::from_float32(&[half_ulp, half_ulp, half_ulp, -half_ulp], &[4])?
            .astype(DType::Float16)?;
        let residual = MxArray::from_float32(&[-1.0, -(1.0 + two_ulp), -0.25, 0.75], &[1, 1, 4])?
            .astype(DType::Float16)?;

        let (h, y) = snake.forward_with_bias_residual(&x, Some(&bias), &residual)?;
        let ref_h = x.add(&bias)?.add(&residual)?;
        let ref_y = snake.forward(&ref_h)?;

        let h_vals = h.to_float32_vec()?;
        let y_vals = y.to_float32_vec()?;
        let ref_h_vals = ref_h.to_float32_vec()?;
        let ref_y_vals = ref_y.to_float32_vec()?;

        // Lane 0 (round-to-even down) and lane 1 (round-to-even up) both cancel to exact 0.0.
        assert_eq!(
            h_vals[0], 0.0,
            "lane 0 h must cancel to 0.0 after FP16 bias rounding"
        );
        assert_eq!(y_vals[0], 0.0, "lane 0 y must be 0.0 at cancellation lane");
        assert_eq!(
            h_vals[1], 0.0,
            "lane 1 h must cancel to 0.0 after FP16 bias rounding"
        );
        assert_eq!(y_vals[1], 0.0, "lane 1 y must be 0.0 at cancellation lane");
        assert_eq!(
            h_vals.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            ref_h_vals.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "fused h must match unfused (x + bias) + residual bit-for-bit"
        );
        assert_eq!(
            y_vals.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            ref_y_vals.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "fused y must match unfused SnakeBeta((x + bias) + residual) bit-for-bit"
        );

        // `forward_with_bias` (and the fused Metal `bias_snake_beta` kernel)
        // must round `x + bias` to FP16 before SnakeBeta: with `alpha = pi`
        // (`sin(pi * 1.0)^2 == 0`), an unrounded `1.0 + 2^-11` produces
        // `y ≈ 1.383` instead of `1.0`.
        let pi_ln = std::f32::consts::PI.ln();
        let bias_snake = Snake::from_raw(
            &MxArray::from_float32(&[pi_ln, pi_ln, -2.0, -3.0], &[4])?,
            &MxArray::from_float32(&[-12.0, -12.0, -2.0, -3.0], &[4])?,
        )?;
        let yb_fused =
            Activations::bias_snake_beta(&x, &bias, &bias_snake.alpha, &bias_snake.inv_beta)?;
        assert_eq!(yb_fused.dtype()?, DType::Float16);
        assert_eq!(
            yb_fused.to_float32_vec()?[0],
            1.0,
            "lane 0 Metal bias_snake_beta must round 1.0 + 2^-11 to 1.0 before sin(pi * z)"
        );
        let yb = bias_snake.forward_with_bias(&x, Some(&bias))?;
        let ref_yb = bias_snake.forward(&x.add(&bias)?)?;
        assert_eq!(yb.dtype()?, DType::Float32);
        assert_eq!(ref_yb.dtype()?, DType::Float32);
        let yb_vals = yb.to_float32_vec()?;
        let ref_yb_vals = ref_yb.to_float32_vec()?;
        assert_eq!(
            yb_vals[0], 1.0,
            "lane 0 bias_snake_beta must round 1.0 + 2^-11 to 1.0 before sin(pi * z)"
        );
        assert_eq!(
            yb_vals.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            ref_yb_vals.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "mixed-dtype forward_with_bias must match unfused SnakeBeta(x + bias) bit-for-bit"
        );
        Ok(())
    }

    #[test]
    fn mixed_precision_snake_beta_preserves_param_dtype_promotion() -> Result<()> {
        // FP16 `x = [1.5, 0.0]` with FP32 `raw_alpha = [0.0]`, `raw_beta = [-12.0]`:
        // `1.5 + sin(1.5)^2 / (exp(-12) + 1e-9) ≈ 161,916 > 65504` (FP16 max).
        // Unfused MLX promotes the output with the FP32 parameters to finite FP32
        // (~161,916) instead of narrowing back to FP16 `+inf`, while keeping
        // residual stream `h` in FP16 when `x`, `bias`, and `residual` are FP16.
        let raw_alpha = MxArray::from_float32(&[0.0], &[1])?;
        let raw_beta = MxArray::from_float32(&[-12.0], &[1])?;
        let snake = Snake::from_raw(&raw_alpha, &raw_beta)?;
        assert_eq!(snake.param_dtype, DType::Float32);

        let ref_alpha = raw_alpha.reshape(&[-1])?.exp()?;
        let ref_beta = raw_beta.reshape(&[-1])?.exp()?.add_scalar(1e-9)?;
        let unfused_snake = |z: &MxArray| -> Result<MxArray> {
            z.add(&z.mul(&ref_alpha)?.sin()?.square()?.div(&ref_beta)?)
        };

        let assert_matches_ref = |label: &str, got: &MxArray, want: &MxArray| -> Result<()> {
            assert_eq!(got.dtype()?, DType::Float32, "{label}: output dtype");
            assert_eq!(want.dtype()?, DType::Float32, "{label}: ref dtype");
            let gv = got.to_float32_vec()?;
            let wv = want.to_float32_vec()?;
            assert_eq!(gv.len(), wv.len(), "{label}: len");
            assert!(
                gv[0].is_finite() && (gv[0] - 161_915.6).abs() < 50.0,
                "{label}: expected finite ~161916 at x=1.5 (not FP16 +inf), got {}",
                gv[0]
            );
            assert_eq!(gv[1], 0.0, "{label}: expected exact 0.0 at x=0.0");
            for (i, (g, w)) in gv.iter().zip(&wv).enumerate() {
                let tol = 1e-4f32.max(w.abs() * 1e-5);
                assert!(
                    (g - w).abs() <= tol,
                    "{label}[{i}]: got {g} want {w} (tol={tol})"
                );
            }
            Ok(())
        };

        // 1. forward
        let x_f16 = MxArray::from_float32(&[1.5, 0.0], &[1, 2, 1])?.astype(DType::Float16)?;
        let y_fwd = snake.forward(&x_f16)?;
        assert_matches_ref("forward", &y_fwd, &unfused_snake(&x_f16)?)?;

        // 2. forward_with_bias (Some and None)
        let x_pre_bias =
            MxArray::from_float32(&[1.25, -0.25], &[1, 2, 1])?.astype(DType::Float16)?;
        let bias_f16 = MxArray::from_float32(&[0.25], &[1])?.astype(DType::Float16)?;
        let y_bias = snake.forward_with_bias(&x_pre_bias, Some(&bias_f16))?;
        assert_matches_ref(
            "forward_with_bias(some)",
            &y_bias,
            &unfused_snake(&x_pre_bias.add(&bias_f16)?)?,
        )?;
        let y_nobias = snake.forward_with_bias(&x_f16, None)?;
        assert_matches_ref(
            "forward_with_bias(none)",
            &y_nobias,
            &unfused_snake(&x_f16)?,
        )?;

        // 3. forward_with_bias_residual (Some and None): `h` must stay FP16, `y` must promote to FP32.
        let x_res_in = MxArray::from_float32(&[0.75, -0.5], &[1, 2, 1])?.astype(DType::Float16)?;
        let res_f16 = MxArray::from_float32(&[0.5, 0.25], &[1, 2, 1])?.astype(DType::Float16)?;
        let (h_some, y_some) =
            snake.forward_with_bias_residual(&x_res_in, Some(&bias_f16), &res_f16)?;
        let ref_h_some = x_res_in.add(&bias_f16)?.add(&res_f16)?;
        assert_eq!(h_some.dtype()?, DType::Float16, "h must stay FP16");
        assert_eq!(ref_h_some.dtype()?, DType::Float16);
        assert_eq!(
            h_some.to_float32_vec()?,
            ref_h_some.to_float32_vec()?,
            "forward_with_bias_residual(some): h mismatch"
        );
        assert_matches_ref(
            "forward_with_bias_residual(some)",
            &y_some,
            &unfused_snake(&ref_h_some)?,
        )?;

        let x_res_nobias =
            MxArray::from_float32(&[1.0, -0.25], &[1, 2, 1])?.astype(DType::Float16)?;
        let (h_none, y_none) = snake.forward_with_bias_residual(&x_res_nobias, None, &res_f16)?;
        let ref_h_none = x_res_nobias.add(&res_f16)?;
        assert_eq!(h_none.dtype()?, DType::Float16, "h(none) must stay FP16");
        assert_eq!(
            h_none.to_float32_vec()?,
            ref_h_none.to_float32_vec()?,
            "forward_with_bias_residual(none): h mismatch"
        );
        assert_matches_ref(
            "forward_with_bias_residual(none)",
            &y_none,
            &unfused_snake(&ref_h_none)?,
        )?;

        // 4. Cross-half promotion: FP16 `x` + BF16 params -> Float32 output, matching MLX.
        let bf16_alpha = MxArray::from_float32(&[0.0], &[1])?.astype(DType::BFloat16)?;
        let bf16_beta = MxArray::from_float32(&[-12.0], &[1])?.astype(DType::BFloat16)?;
        let bf16_snake = Snake::from_raw(&bf16_alpha, &bf16_beta)?;
        assert_eq!(bf16_snake.param_dtype, DType::BFloat16);
        let y_cross = bf16_snake.forward(&x_f16)?;
        let ref_cross_a = bf16_alpha.reshape(&[-1])?.exp()?;
        let ref_cross_b = bf16_beta.reshape(&[-1])?.exp()?.add_scalar(1e-9)?;
        let ref_cross = x_f16.add(
            &x_f16
                .mul(&ref_cross_a)?
                .sin()?
                .square()?
                .div(&ref_cross_b)?,
        )?;
        assert_eq!(y_cross.dtype()?, DType::Float32);
        assert_eq!(ref_cross.dtype()?, DType::Float32);
        let y_cross_vals = y_cross.to_float32_vec()?;
        let ref_cross_vals = ref_cross.to_float32_vec()?;
        assert!(y_cross_vals[0].is_finite() && y_cross_vals[0] > 150_000.0);
        assert_eq!(y_cross_vals[1], 0.0);
        assert!(
            (y_cross_vals[0] - ref_cross_vals[0]).abs() <= ref_cross_vals[0].abs() * 1e-2,
            "FP16 x + BF16 params mismatch: got {} want {}",
            y_cross_vals[0],
            ref_cross_vals[0]
        );
        Ok(())
    }

    #[test]
    fn mixed_dtype_snake_beta_preserves_mlx_promotion_for_bias_and_residual() -> Result<()> {
        // In BF16, 1.0 has 1 ULP = 2^-7, so `-1.0 + 2^-10` rounds to `-1.0` if
        // narrowed to BF16 before adding to `x = 1.0`. Normal MLX promotion for
        // BF16 `x` + FP32 `bias` promotes to Float32, keeping `2^-10` intact.
        let delta = 1.0_f32 / 1024.0; // 2^-10
        let raw_alpha = MxArray::from_float32(&[0.0, 0.0, -1.5, -2.0], &[4])?;
        let raw_beta = MxArray::from_float32(&[-10.0, -10.0, -2.0, -3.0], &[4])?;
        let snake = Snake::from_raw(&raw_alpha, &raw_beta)?;

        let x_bf16 =
            MxArray::from_float32(&[1.0, 1.0, 0.5, -0.25], &[1, 1, 4])?.astype(DType::BFloat16)?;
        let bias_f32 = MxArray::from_float32(&[-1.0 + delta, -1.0, 0.25, 0.125], &[4])?;

        // Mixed-dtype fused fallbacks use MLX's compiled `sin` (`metal::sin`)
        // whereas `snake.forward` uses the custom Metal kernel's
        // `metal::precise::sin`, which can differ by up to 2 F32 ULPs on M1/M2.
        let assert_f32_ulps = |got: &[f32], want: &[f32], label: &str| {
            assert_eq!(got.len(), want.len(), "{label}: len");
            for (idx, (&a, &b)) in got.iter().zip(want).enumerate() {
                assert!(a.is_finite() && b.is_finite(), "{label}[{idx}]: finite");
                let ulps = if a == 0.0 && b == 0.0 {
                    0
                } else {
                    assert_eq!(
                        a.is_sign_negative(),
                        b.is_sign_negative(),
                        "{label}[{idx}]: sign mismatch ({a} vs {b})"
                    );
                    (i64::from(a.to_bits()) - i64::from(b.to_bits())).abs()
                };
                assert!(
                    ulps <= 2,
                    "{label}[{idx}]: {a} ({:#010x}) vs {b} ({:#010x}) differs by {ulps} ULPs",
                    a.to_bits(),
                    b.to_bits()
                );
            }
        };

        // 1. forward_with_bias: BF16 x + FP32 bias -> Float32 output with nonzero cancellation lane.
        let yb = snake.forward_with_bias(&x_bf16, Some(&bias_f32))?;
        let ref_yb = snake.forward(&x_bf16.add(&bias_f32)?)?;
        assert_eq!(yb.dtype()?, DType::Float32);
        assert_eq!(ref_yb.dtype()?, DType::Float32);
        let yb_vals = yb.to_float32_vec()?;
        let ref_yb_vals = ref_yb.to_float32_vec()?;
        assert!(
            yb_vals[0] > delta,
            "lane 0 must preserve FP32 2^-10 residual into SnakeBeta instead of cancelling to 0, got {}",
            yb_vals[0]
        );
        assert_eq!(yb_vals[1], 0.0, "lane 1 exact cancellation must stay 0.0");
        assert_f32_ulps(&yb_vals, &ref_yb_vals, "mixed-dtype forward_with_bias");

        // 2. forward_with_bias_residual with BF16 x + FP32 bias + BF16 residual (and FP32 residual).
        let res_bf16 =
            MxArray::from_float32(&[0.0, 0.0, -0.125, 0.5], &[1, 1, 4])?.astype(DType::BFloat16)?;
        let res_f32 = MxArray::from_float32(&[0.0, 0.0, -0.125 + delta, 0.5], &[1, 1, 4])?;
        for (label, opt_bias, res) in [
            ("bf16_x + f32_bias + bf16_res", Some(&bias_f32), &res_bf16),
            ("bf16_x + f32_bias + f32_res", Some(&bias_f32), &res_f32),
            (
                "bf16_x + no_bias + f32_res",
                None,
                &MxArray::from_float32(&[-1.0 + delta, -1.0, 0.25, 0.125], &[1, 1, 4])?,
            ),
        ] {
            let (h, y) = snake.forward_with_bias_residual(&x_bf16, opt_bias, res)?;
            let ref_h = match opt_bias {
                Some(b) => x_bf16.add(b)?.add(res)?,
                None => x_bf16.add(res)?,
            };
            let ref_y = snake.forward(&ref_h)?;
            assert_eq!(h.dtype()?, DType::Float32, "{label}: h dtype");
            assert_eq!(y.dtype()?, DType::Float32, "{label}: y dtype");
            let h_vals = h.to_float32_vec()?;
            let y_vals = y.to_float32_vec()?;
            let ref_h_vals = ref_h.to_float32_vec()?;
            let ref_y_vals = ref_y.to_float32_vec()?;
            assert_eq!(
                h_vals[0], delta,
                "{label}: lane 0 h must preserve exact FP32 2^-10"
            );
            assert!(
                y_vals[0] > delta,
                "{label}: lane 0 y must reflect nonzero 2^-10 fed into SnakeBeta, got {}",
                y_vals[0]
            );
            assert_eq!(
                h_vals.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                ref_h_vals.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "{label}: fused h must match unfused graph bit-for-bit"
            );
            assert_f32_ulps(&y_vals, &ref_y_vals, label);
        }

        // 3. BF16 x + BF16 bias + FP32 residual: `x + bias` still rounds in BF16
        //    before promoting to FP32 for `+ residual`.
        let half_ulp_bf16 = 1.0_f32 / 256.0; // 2^-8
        let bias_bf16 = MxArray::from_float32(&[half_ulp_bf16, 0.0, 0.25, -0.25], &[4])?
            .astype(DType::BFloat16)?;
        let cancel_res_f32 = MxArray::from_float32(&[-1.0, -1.0 + delta, 0.125, 0.5], &[1, 1, 4])?;
        let (h_mix, y_mix) =
            snake.forward_with_bias_residual(&x_bf16, Some(&bias_bf16), &cancel_res_f32)?;
        let ref_h_mix = x_bf16.add(&bias_bf16)?.add(&cancel_res_f32)?;
        let ref_y_mix = snake.forward(&ref_h_mix)?;
        assert_eq!(h_mix.dtype()?, DType::Float32);
        assert_eq!(y_mix.dtype()?, DType::Float32);
        let h_mix_vals = h_mix.to_float32_vec()?;
        let y_mix_vals = y_mix.to_float32_vec()?;
        assert_eq!(
            h_mix_vals[0], 0.0,
            "lane 0 BF16 (1.0 + 2^-8) rounds to 1.0 before FP32 -1.0 -> exact 0.0"
        );
        assert_eq!(
            h_mix_vals[1], delta,
            "lane 1 BF16 1.0 + FP32 (-1.0 + 2^-10) promotes to FP32 2^-10"
        );
        assert_eq!(
            h_mix_vals.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            ref_h_mix
                .to_float32_vec()?
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>()
        );
        assert_f32_ulps(
            &y_mix_vals,
            &ref_y_mix.to_float32_vec()?,
            "bf16_x + bf16_bias + f32_res",
        );
        Ok(())
    }

    #[test]
    fn prepare_prefix_compacts_codec_kv_buffers_and_preserves_continuation_bits() -> Result<()> {
        use mlx_core::models::qwen3_tts::config::{CodecConfig, DecoderConfig, TransformerConfig};

        let make = |shape: &[i64], seed: f32| -> MxArray {
            let n: i64 = shape.iter().product();
            let data: Vec<f32> = (0..n)
                .map(|i| ((i as f32 + seed) * 0.19).sin() * 0.25)
                .collect();
            MxArray::from_float32(&data, shape).unwrap()
        };
        let make_norm = |dim: i64, seed: f32| -> MxArray {
            let data: Vec<f32> = (0..dim)
                .map(|i| 0.9 + ((i as f32 + seed) * 0.11).cos() * 0.1)
                .collect();
            MxArray::from_float32(&data, &[dim]).unwrap()
        };

        let window = 4usize;
        let t_cfg = TransformerConfig {
            hidden_size: 8,
            intermediate_size: 8,
            num_hidden_layers: 2,
            num_attention_heads: 2,
            num_key_value_heads: 2,
            head_dim: 4,
            hidden_act: "silu".to_string(),
            rms_norm_eps: 1e-6,
            rope_theta: 1e4,
            max_position_embeddings: 64,
            attention_bias: false,
            sliding_window: Some(window),
        };
        let mut t_weights = HashMap::new();
        for l in 0..t_cfg.num_hidden_layers {
            let p = format!("pre.layers.{l}");
            let s = (l as f32 + 1.0) * 10.0;
            t_weights.insert(format!("{p}.input_layernorm.weight"), make_norm(8, s));
            t_weights.insert(
                format!("{p}.post_attention_layernorm.weight"),
                make_norm(8, s + 1.0),
            );
            for (proj, idx) in [
                ("self_attn.q_proj", 2.0),
                ("self_attn.k_proj", 3.0),
                ("self_attn.v_proj", 4.0),
                ("self_attn.o_proj", 5.0),
                ("mlp.gate_proj", 6.0),
                ("mlp.up_proj", 7.0),
                ("mlp.down_proj", 8.0),
            ] {
                t_weights.insert(format!("{p}.{proj}.weight"), make(&[8, 8], s + idx));
            }
            t_weights.insert(
                format!("{p}.self_attn_layer_scale.scale"),
                make_norm(8, s + 9.0),
            );
            t_weights.insert(format!("{p}.mlp_layer_scale.scale"), make_norm(8, s + 10.0));
        }
        t_weights.insert("pre.norm.weight".into(), make_norm(8, 30.0));
        let tw = Weights::from_tensors_for_test(t_weights);
        let transformer = Decoder::load(&tw, "pre", &t_cfg, false, true)?;

        let make_rvq = |seed: f32| -> Result<Rvq> {
            let book = make(&[16, 4], seed);
            let proj = Conv1d::from_weights(
                &make(&[8, 1, 4], seed + 1.0),
                Some(&make(&[8], seed + 2.0)),
                Some(1),
                Some(0),
                Some(1),
                Some(1),
            )?;
            Rvq::from_books(vec![book], proj)
        };
        let block = DecoderBlock {
            act: Snake::from_raw(&make(&[4], 40.0), &make(&[4], 41.0))?,
            up: CausalTransposeConv1d::new_deferred(
                make(&[4, 4, 4], 42.0),
                Some(make(&[4], 43.0)),
                2,
            )?,
            residuals: vec![Residual {
                first: Snake::from_raw(&make(&[4], 44.0), &make(&[4], 45.0))?,
                conv1: CausalConv1d::new_deferred(
                    &make(&[4, 3, 4], 46.0),
                    Some(&make(&[4], 47.0)),
                    1,
                    1,
                )?,
                second: Snake::from_raw(&make(&[4], 48.0), &make(&[4], 49.0))?,
                conv2: CausalConv1d::new_deferred(
                    &make(&[4, 1, 4], 50.0),
                    Some(&make(&[4], 51.0)),
                    1,
                    1,
                )?,
            }],
        };
        let codec = CodecDecoder {
            config: CodecConfig {
                model_type: "qwen3_tts_tokenizer_12hz".to_string(),
                input_sample_rate: 24000,
                output_sample_rate: 24000,
                decode_upsample_rate: 2,
                encode_downsample_rate: 2,
                encoder_valid_num_quantizers: 2,
                decoder_config: DecoderConfig {
                    transformer: t_cfg.clone(),
                    latent_dim: 8,
                    codebook_dim: 8,
                    decoder_dim: 4,
                    num_quantizers: 2,
                    num_semantic_quantizers: 1,
                    upsample_rates: vec![2],
                    upsampling_ratios: vec![],
                    residual_dilations: vec![1],
                    convnext_norm_eps: 1e-6,
                },
                encoder_config: None,
            },
            semantic: make_rvq(1.0)?,
            acoustic: make_rvq(5.0)?,
            pre: CausalConv1d::new_deferred(
                &make(&[8, 3, 8], 10.0),
                Some(&make(&[8], 11.0)),
                1,
                1,
            )?,
            transformer,
            input: Linear::from_weights(&make(&[8, 8], 12.0), None)?,
            output: Linear::from_weights(&make(&[8, 8], 13.0), None)?,
            upsample: vec![],
            initial: CausalConv1d::new_deferred(
                &make(&[4, 3, 8], 14.0),
                Some(&make(&[4], 15.0)),
                1,
                1,
            )?,
            blocks: vec![block],
            final_act: Snake::from_raw(&make(&[4], 52.0), &make(&[4], 53.0))?,
            final_conv: CausalConv1d::new_deferred(
                &make(&[1, 3, 4], 54.0),
                Some(&make(&[1], 55.0)),
                1,
                1,
            )?,
        };
        let mut derived = Vec::new();
        codec.collect_derived(&mut derived);
        eval_chunks(&derived)?;

        // 7 prefix frames > window (4), followed by 3 continuation frames.
        let vals: Vec<i32> = (0..10 * 2).map(|i| (i * 7 + 3) % 16).collect();
        let codes = MxArray::from_int32(&vals, &[1, 10, 2])?;
        let prefix = codes.slice_axis(1, 0, 7)?;
        let continuation = codes.slice_axis(1, 7, 10)?;

        let prepared = codec.prepare_prefix(&prefix, &AtomicBool::new(false))?;
        let expected_rows = (window - 1) as i64;
        let expected_kv_bytes = (t_cfg.num_key_value_heads * expected_rows * t_cfg.head_dim)
            as usize
            * DType::Float32.byte_size();
        for (i, layer_state) in prepared.transformer.iter().enumerate() {
            assert_eq!(
                layer_state.kv.get_offset(),
                expected_rows as i32,
                "layer {i}: offset must be window - 1"
            );
            assert_eq!(
                layer_state.kv.capacity()?,
                expected_rows,
                "layer {i}: prepared prefix KV must be compacted to offset rows"
            );
            assert_eq!(
                layer_state.kv.keys_ref().unwrap().nbytes(),
                expected_kv_bytes,
                "layer {i}: compacted keys nbytes mismatch"
            );
            assert_eq!(
                layer_state.kv.values_ref().unwrap().nbytes(),
                expected_kv_bytes,
                "layer {i}: compacted values nbytes mismatch"
            );
        }

        // Uncompacted per-frame reference retains step (256) zero rows per layer.
        let mut legacy = codec.state();
        for frame in 0..7i64 {
            let _ = codec.step(&prefix.slice_axis(1, frame, frame + 1)?, &mut legacy)?;
            legacy.eval()?;
        }
        assert!(
            prepared.nbytes() < legacy.nbytes(),
            "compacted prepared prefix ({}) must use fewer bytes than uncompacted ({})",
            prepared.nbytes(),
            legacy.nbytes()
        );

        let ref_pcm = codec.step(&continuation, &mut legacy)?.to_float32_vec()?;

        // Fork twice: first fork mutates/evicts state; second fork must still match bit-for-bit.
        for run in 0..2 {
            let mut forked = prepared.fork()?;
            for layer_state in &forked.transformer {
                assert_eq!(
                    layer_state.kv.capacity()?,
                    expected_rows + layer_state.kv.growth_step() as i64,
                    "run {run}: forked KV should pre-allocate growth_step rows in one op"
                );
            }
            let got_pcm = codec.step(&continuation, &mut forked)?.to_float32_vec()?;
            assert_eq!(
                got_pcm.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                ref_pcm.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "run {run}: compacted+forked continuation must match legacy bit-for-bit"
            );
            // Mutate the fork heavily before checking the second fork.
            let _ = codec.step(&prefix, &mut forked)?;
            forked.eval()?;
        }
        Ok(())
    }
}
