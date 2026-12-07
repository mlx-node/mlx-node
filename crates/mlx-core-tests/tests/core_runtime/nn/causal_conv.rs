use mlx_core::array::{DType, MxArray};
use mlx_core::nn::Conv1d;
use mlx_core::nn::causal_conv::{CausalConv1d, CausalTransposeConv1d, ConvState};
use mlx_core::nn::conv_transpose1d::ConvTranspose1d;
use napi::Result;

type Step<'a> = &'a dyn Fn(&MxArray, &mut ConvState) -> Result<MxArray>;

/// Output and state bits of one-input steps over `input[from..]`, from an empty state.
fn run_from(step: Step, input: &MxArray, from: i64) -> (Vec<u32>, Option<Vec<u32>>) {
    let bits = |x: &MxArray| {
        x.to_float32()
            .unwrap()
            .iter()
            .map(|v| v.to_bits())
            .collect()
    };
    let mut state = ConvState::default();
    let mut out: Vec<u32> = vec![];
    for t in from..input.shape_at(1).unwrap() {
        out.extend(bits(
            &step(&input.slice_axis(1, t, t + 1).unwrap(), &mut state).unwrap(),
        ));
    }
    (out, state.history.as_ref().map(bits))
}

#[test]
fn inputs_for_is_the_exact_trailing_context() {
    let values = |count: i64, seed: f32| -> Vec<f32> {
        (0..count)
            .map(|i| ((i as f32 + seed) * 0.37).sin() + 1.5)
            .collect()
    };
    let weight = |shape: &[i64], seed: f32| {
        MxArray::from_float32(&values(shape.iter().product(), seed), shape).unwrap()
    };
    let (channels, frames) = (3, 24);
    let input = weight(&[1, frames, channels], 0.5);
    let causal = CausalConv1d::new(&weight(&[2, 5, channels], 1.), None, 3, 1).unwrap();
    let depthwise =
        CausalConv1d::new(&weight(&[channels, 7, 1], 2.), None, 1, channels as u32).unwrap();
    // kernel == 2 * stride takes the GEMM path; kernel == stride the conv kernel.
    let overlapped = CausalTransposeConv1d::new(weight(&[2, 6, channels], 3.), None, 3).unwrap();
    let plain = CausalTransposeConv1d::new(weight(&[2, 2, channels], 4.), None, 2).unwrap();
    let layers: [(Step, &dyn Fn(i64) -> i64, i64, i64); 4] = [
        (&|x, s| causal.step(x, s), &|n| causal.inputs_for(n), 1, 2),
        (
            &|x, s| depthwise.step(x, s),
            &|n| depthwise.inputs_for(n),
            1,
            channels,
        ),
        (
            &|x, s| overlapped.step(x, s),
            &|n| overlapped.inputs_for(n),
            3,
            2,
        ),
        (&|x, s| plain.step(x, s), &|n| plain.inputs_for(n), 2, 2),
    ];
    for (layer, (step, inputs_for, per_input, width)) in layers.iter().enumerate() {
        let (full, full_state) = run_from(*step, &input, 0);
        for samples in [0, 1, 4, 7] {
            let needed = inputs_for(samples);
            let tail = |start: i64| {
                let (out, state) = run_from(*step, &input, start);
                let keep = (samples * width) as usize;
                (out[out.len().saturating_sub(keep)..].to_vec(), state)
            };
            let expected = (
                full[full.len() - (samples * width) as usize..].to_vec(),
                full_state.clone(),
            );
            assert!(needed * per_input >= samples);
            assert_eq!(
                tail(frames - needed),
                expected,
                "layer {layer}, {samples} samples"
            );
            if needed > 0 {
                assert_ne!(
                    tail(frames - needed + 1),
                    expected,
                    "layer {layer}, {samples} samples: one input fewer must change bits"
                );
            }
        }
    }
}

#[test]
fn chunking_preserves_dilation_overlap_and_bias() {
    let input = MxArray::from_float32(&[1., -2., 3., 4., -5., 6., 7.], &[1, 7, 1]).unwrap();
    let weight = MxArray::from_float32(&[0.1, 0.2, 0.3, 0.4, 0.5], &[1, 5, 1]).unwrap();
    let bias = MxArray::from_float32(&[1.25], &[1]).unwrap();
    let causal = CausalConv1d::new(&weight, Some(&bias), 3, 1).unwrap();
    // Kernel larger than twice the stride exercises a tail that spans
    // several short input chunks, with a nonzero bias added exactly once.
    let transpose = CausalTransposeConv1d::new(weight, Some(bias), 2).unwrap();
    for transposed in [false, true] {
        let apply = |x: &MxArray, state: &mut ConvState| {
            if transposed {
                transpose.step(x, state)
            } else {
                causal.step(x, state)
            }
            .unwrap()
        };
        let expected = apply(&input, &mut ConvState::default())
            .to_float32()
            .unwrap();
        for chunks in [vec![1; 7], vec![2, 1, 4], vec![7]] {
            let mut state = ConvState::default();
            let mut at = 0;
            let mut actual = vec![];
            for n in chunks {
                let out = apply(&input.slice_axis(1, at, at + n).unwrap(), &mut state);
                actual.extend_from_slice(&out.to_float32().unwrap());
                at += n;
            }
            assert_eq!(actual.len(), expected.len());
            for (a, b) in actual.iter().zip(expected.iter()) {
                assert!((a - b).abs() < 1e-5);
            }
        }
    }
}

#[test]
fn causal_conv_k1_and_dilated_im2col_streaming_parity() {
    let make = |shape: &[i64], seed: f32| {
        let count: i64 = shape.iter().product();
        let vals: Vec<f32> = (0..count)
            .map(|i| ((i as f32 + seed) * 0.29).sin() * 0.7)
            .collect();
        MxArray::from_float32(&vals, shape).unwrap()
    };

    // 1. K=1 (history_len == 0 zero-pad bug fix) + step_without_bias + bias()
    {
        let w = make(&[5, 1, 4], 1.0);
        let b = make(&[5], 2.0);
        let conv = CausalConv1d::new_deferred(&w, Some(&b), 1, 1).unwrap();
        assert!(conv.gemm_weight_ref().is_some());
        assert!(conv.bias().is_some());
        MxArray::eval_arrays(&[conv.gemm_weight_ref().unwrap()]).unwrap();

        let x = make(&[2, 9, 4], 3.0);
        let mut st1 = ConvState::default();
        let out_full = conv.step(&x, &mut st1).unwrap();
        assert!(st1.history.is_none(), "K=1 must not populate history");

        let mut st2 = ConvState::default();
        let out_nobias = conv.step_without_bias(&x, &mut st2).unwrap();
        let out_rebuilt = out_nobias.add(conv.bias().unwrap()).unwrap();
        for (a, b) in out_full
            .to_float32_vec()
            .unwrap()
            .iter()
            .zip(out_rebuilt.to_float32_vec().unwrap().iter())
        {
            assert!((a - b).abs() < 1e-5, "K=1 mismatch: {a} vs {b}");
        }
    }

    // 2. K=7 with dilations d=1,3,9 exercising n < H, n == H, n > H and multi-step chunks.
    for dilation in [1u32, 3, 9] {
        let h = 6 * i64::from(dilation);
        let total_t = 3 * h + 5;
        let w = make(&[4, 7, 3], 0.5 + dilation as f32);
        let b = make(&[4], 1.1);
        let conv = CausalConv1d::new(&w, Some(&b), dilation, 1).unwrap();
        let x = make(&[2, total_t, 3], 2.3);

        // Reference 1: direct Conv1d with causal left pad (scalar F32 vs GEMM/TF32 on M5).
        let ref_conv =
            Conv1d::from_weights(&w, Some(&b), Some(1), Some(0), Some(dilation), Some(1)).unwrap();
        let x_padded = x.pad(&[0, 0, h as i32, 0, 0, 0], 0.0).unwrap();
        let expected_conv = ref_conv
            .forward(&x_padded)
            .unwrap()
            .to_float32_vec()
            .unwrap();

        // Reference 2: bit-exact check of mlx_causal_im2col vs eager tap slicing.
        if unsafe { mlx_sys::mlx_metal_is_available() } {
            let mut c_ptr = std::ptr::null_mut();
            let mut h_ptr = std::ptr::null_mut();
            let ok = unsafe {
                mlx_sys::mlx_causal_im2col(
                    x.as_raw_ptr(),
                    std::ptr::null_mut(),
                    7,
                    dilation as i32,
                    &mut c_ptr,
                    &mut h_ptr,
                )
            };
            assert!(ok, "mlx_causal_im2col must succeed on Metal");
            let cols_fused = MxArray::from_handle(c_ptr, "im2col:cols").unwrap();
            let hist_fused = MxArray::from_handle(h_ptr, "im2col:hist").unwrap();
            let taps = (0..7i64)
                .map(|tap| {
                    x_padded
                        .slice_axis(
                            1,
                            tap * i64::from(dilation),
                            tap * i64::from(dilation) + total_t,
                        )
                        .unwrap()
                })
                .collect::<Vec<_>>();
            let cols_eager = MxArray::concatenate_many(taps.iter().collect(), Some(2))
                .unwrap()
                .reshape(&[2 * total_t, 7 * 3])
                .unwrap();
            let hist_eager = x_padded.slice_axis(1, total_t, total_t + h).unwrap();
            assert_eq!(
                cols_fused.to_float32_vec().unwrap(),
                cols_eager.to_float32_vec().unwrap(),
                "mlx_causal_im2col columns must be bit-identical to eager im2col (d={dilation})"
            );
            assert_eq!(
                hist_fused.to_float32_vec().unwrap(),
                hist_eager.to_float32_vec().unwrap(),
                "mlx_causal_im2col next_history must be bit-identical to eager (d={dilation})"
            );
        }

        // Reference 3: single full-sequence CausalConv1d call (same GEMM path).
        let expected_full = conv
            .step(&x, &mut ConvState::default())
            .unwrap()
            .to_float32_vec()
            .unwrap();
        for (i, (a, b)) in expected_full.iter().zip(&expected_conv).enumerate() {
            let tol = 2e-3 * (1.0 + b.abs());
            assert!(
                (a - b).abs() < tol,
                "CausalConv1d GEMM vs Conv1d K=7 d={dilation} idx={i}: got {a} want {b}"
            );
        }

        // Test chunk schedules covering n < H, n == H, and n > H.
        let schedules: Vec<Vec<i64>> = vec![
            vec![total_t],
            vec![1, 2, h - 2, h, h + 4],
            vec![3, h, 2 * h + 2],
        ];
        for (sched_i, chunks) in schedules.into_iter().enumerate() {
            let mut state = ConvState::default();
            let mut at = 0i64;
            let mut parts = Vec::new();
            for n in chunks {
                if n <= 0 {
                    continue;
                }
                let chunk = x.slice_axis(1, at, at + n).unwrap();
                let y = conv.step(&chunk, &mut state).unwrap();
                parts.push(y);
                at += n;
            }
            assert_eq!(at, total_t);
            let stitched = MxArray::concatenate_many(parts.iter().collect(), Some(1))
                .unwrap()
                .to_float32_vec()
                .unwrap();
            assert_eq!(stitched.len(), expected_full.len());
            for (i, (a, b)) in stitched.iter().zip(&expected_full).enumerate() {
                assert!(
                    (a - b).abs() < 1e-4,
                    "CausalConv1d streaming K=7 d={dilation} sched={sched_i} idx={i}: got {a} want {b}"
                );
            }
        }
    }
}

#[test]
fn causal_transpose_conv_k_eq_stride_and_2x_stride_streaming_parity() {
    let make = |shape: &[i64], seed: f32| {
        let count: i64 = shape.iter().product();
        let vals: Vec<f32> = (0..count)
            .map(|i| ((i as f32 + seed) * 0.31).sin() * 0.6)
            .collect();
        MxArray::from_float32(&vals, shape).unwrap()
    };

    for (stride, kernel_mult) in [(2i32, 1i64), (4, 1), (2, 2), (5, 2), (8, 2)] {
        let kernel = i64::from(stride) * kernel_mult;
        let w = make(&[4, kernel, 3], 1.5 + stride as f32);
        let b = make(&[4], 0.7);
        for with_bias in [false, true] {
            let b_opt = with_bias.then(|| b.clone());
            let layer =
                CausalTransposeConv1d::new_deferred(w.clone(), b_opt.clone(), stride).unwrap();
            assert!(
                layer.gemm_weight_ref().is_some(),
                "K={kernel}, S={stride} must use GEMM path"
            );
            MxArray::eval_arrays(&[layer.gemm_weight_ref().unwrap()]).unwrap();

            let ref_conv = ConvTranspose1d::from_weights(w.clone(), b_opt, stride).unwrap();
            let total_f = 11i64;
            for batch in [1i64, 2] {
                let x = make(&[batch, total_f, 3], 2.1 + batch as f32);
                let ref_full = ref_conv
                    .add_bias(ref_conv.forward_without_bias(&x).unwrap())
                    .unwrap();
                let expected = ref_full
                    .slice_axis(1, 0, total_f * i64::from(stride))
                    .unwrap()
                    .to_float32_vec()
                    .unwrap();

                // Direct bit-exact check of mlx_causal_transpose_overlap_add
                // for both B=1 (BATCH1=true) and B=2 (BATCH1=false), with and
                // without tail carry and bias.
                if kernel_mult == 2 && unsafe { mlx_sys::mlx_metal_is_available() } {
                    let y_test = make(&[batch, total_f, 2, i64::from(stride), 4], 4.2);
                    let tail_test = make(&[batch, i64::from(stride), 4], 5.3);
                    for has_tail in [false, true] {
                        let mut out_e = std::ptr::null_mut();
                        let mut out_t = std::ptr::null_mut();
                        let ok = unsafe {
                            mlx_sys::mlx_causal_transpose_overlap_add(
                                y_test.as_raw_ptr(),
                                if has_tail {
                                    tail_test.as_raw_ptr()
                                } else {
                                    std::ptr::null_mut()
                                },
                                layer
                                    .bias()
                                    .map_or(std::ptr::null_mut(), |b| b.as_raw_ptr()),
                                &mut out_e,
                                &mut out_t,
                            )
                        };
                        assert!(ok, "mlx_causal_transpose_overlap_add must succeed on Metal");
                        let fused_e = MxArray::from_handle(out_e, "oa:e").unwrap();
                        let fused_t = MxArray::from_handle(out_t, "oa:t").unwrap();
                        let s_i64 = i64::from(stride);
                        let y0 = y_test
                            .slice_axis(2, 0, 1)
                            .unwrap()
                            .reshape(&[batch, total_f * s_i64, 4])
                            .unwrap();
                        let prev_tail = if has_tail {
                            tail_test.clone()
                        } else {
                            MxArray::zeros(&[batch, s_i64, 4], Some(DType::Float32)).unwrap()
                        };
                        let y1_prev = y_test
                            .slice_axis(2, 1, 2)
                            .unwrap()
                            .slice_axis(1, 0, total_f - 1)
                            .unwrap()
                            .reshape(&[batch, (total_f - 1) * s_i64, 4])
                            .unwrap();
                        let overlap =
                            MxArray::concatenate_many(vec![&prev_tail, &y1_prev], Some(1)).unwrap();
                        let mut eager_e = y0.add(&overlap).unwrap();
                        if let Some(bias) = layer.bias() {
                            eager_e = eager_e.add(bias).unwrap();
                        }
                        let eager_t = y_test
                            .slice_axis(2, 1, 2)
                            .unwrap()
                            .slice_axis(1, total_f - 1, total_f)
                            .unwrap()
                            .reshape(&[batch, s_i64, 4])
                            .unwrap();
                        assert_eq!(
                            fused_e.to_float32_vec().unwrap(),
                            eager_e.to_float32_vec().unwrap(),
                            "mlx_causal_transpose_overlap_add emit mismatch B={batch} S={stride} tail={has_tail} bias={with_bias}"
                        );
                        assert_eq!(
                            fused_t.to_float32_vec().unwrap(),
                            eager_t.to_float32_vec().unwrap(),
                            "mlx_causal_transpose_overlap_add tail mismatch B={batch} S={stride} tail={has_tail} bias={with_bias}"
                        );
                    }
                }

                let full_gemm = layer
                    .step(&x, &mut ConvState::default())
                    .unwrap()
                    .to_float32_vec()
                    .unwrap();
                for (i, (a, b)) in full_gemm.iter().zip(&expected).enumerate() {
                    // GEMM/TF32 on Apple M5 vs ConvTranspose1d scalar/implicit GEMM.
                    let tol = 2e-3 * (1.0 + b.abs());
                    assert!(
                        (a - b).abs() < tol,
                        "CausalTransposeConv1d full vs ref B={batch} K={kernel} S={stride} bias={with_bias} idx={i}: got {a} want {b}"
                    );
                }

                for chunks in [vec![total_f], vec![1; total_f as usize], vec![1, 3, 2, 5]] {
                    let mut state = ConvState::default();
                    let mut at = 0i64;
                    let mut parts = Vec::new();
                    for f in chunks {
                        let chunk = x.slice_axis(1, at, at + f).unwrap();
                        let y = layer.step(&chunk, &mut state).unwrap();
                        parts.push(y);
                        at += f;
                    }
                    if kernel_mult == 1 {
                        assert!(state.history.is_none(), "K==S has zero overlap");
                    } else {
                        assert!(state.history.is_some());
                    }
                    let stitched = MxArray::concatenate_many(parts.iter().collect(), Some(1))
                        .unwrap()
                        .to_float32_vec()
                        .unwrap();
                    assert_eq!(stitched.len(), full_gemm.len());
                    for (i, (a, b)) in stitched.iter().zip(&full_gemm).enumerate() {
                        assert!(
                            (a - b).abs() < 2e-3 * (1.0 + b.abs()),
                            "CausalTransposeConv1d streaming B={batch} K={kernel} S={stride} bias={with_bias} idx={i}: got {a} want {b}"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn causal_transpose_overlap_add_rounds_overlap_before_bias_in_bf16_and_fp16() {
    // BF16: 1.0 has 1 ULP = 2^-7, half ULP = 2^-8.
    // FP16: 1.0 has 1 ULP = 2^-10, half ULP = 2^-11.
    // Rounding `1.0 + half_ulp` to T (round-to-nearest-even) produces `1.0`,
    // so adding `bias = -1.0` produces exact `0.0`. Without rounding through
    // `T` before adding bias, `float(1.0) + float(half_ulp) + float(-1.0)`
    // leaves `half_ulp != 0.0`.
    for (dtype, label, half_ulp, one_ulp, two_ulp) in [
        (
            DType::BFloat16,
            "bf16",
            1.0_f32 / 256.0,
            1.0_f32 / 128.0,
            1.0_f32 / 64.0,
        ),
        (
            DType::Float16,
            "fp16",
            1.0_f32 / 2048.0,
            1.0_f32 / 1024.0,
            1.0_f32 / 512.0,
        ),
    ] {
        let stride = 2i32;
        let s = i64::from(stride);
        let frames = 3i64;
        let out_ch = 2i64;

        // 1. Direct kernel check (Metal) for B=1 and B=2 across both t == 0
        //    (carried tail) and t > 0 (within-chunk overlap).
        if unsafe { mlx_sys::mlx_metal_is_available() } {
            let bias = MxArray::from_float32(&[-1.0, -(1.0 + two_ulp)], &[out_ch])
                .unwrap()
                .astype(dtype)
                .unwrap();
            for batch in [1i64, 2] {
                // Build y[b, t, h, j, o]:
                //   h == 0: lane 0 = 1.0, lane 1 = 1.0 + one_ulp
                //   h == 1: lane 0 = half_ulp, lane 1 = half_ulp
                let mut y_vals = Vec::with_capacity((batch * frames * 2 * s * out_ch) as usize);
                for _b in 0..batch {
                    for _t in 0..frames {
                        for _j in 0..s {
                            y_vals.push(1.0);
                            y_vals.push(1.0 + one_ulp);
                        }
                        for _j in 0..s {
                            y_vals.push(half_ulp);
                            y_vals.push(half_ulp);
                        }
                    }
                }
                let y = MxArray::from_float32(&y_vals, &[batch, frames, 2, s, out_ch])
                    .unwrap()
                    .astype(dtype)
                    .unwrap();
                let tail_vals = vec![half_ulp; (batch * s * out_ch) as usize];
                let tail = MxArray::from_float32(&tail_vals, &[batch, s, out_ch])
                    .unwrap()
                    .astype(dtype)
                    .unwrap();

                let mut out_e = std::ptr::null_mut();
                let mut out_t = std::ptr::null_mut();
                let ok = unsafe {
                    mlx_sys::mlx_causal_transpose_overlap_add(
                        y.as_raw_ptr(),
                        tail.as_raw_ptr(),
                        bias.as_raw_ptr(),
                        &mut out_e,
                        &mut out_t,
                    )
                };
                assert!(
                    ok,
                    "{label} B={batch}: mlx_causal_transpose_overlap_add must run on Metal"
                );
                let fused_e = MxArray::from_handle(out_e, "oa_round:e").unwrap();
                let fused_t = MxArray::from_handle(out_t, "oa_round:t").unwrap();
                assert_eq!(fused_e.dtype().unwrap(), dtype);
                assert_eq!(fused_t.dtype().unwrap(), dtype);

                // Portable unfused reference: `(y0 + overlap) + bias`.
                let y0 = y
                    .slice_axis(2, 0, 1)
                    .unwrap()
                    .reshape(&[batch, frames * s, out_ch])
                    .unwrap();
                let y1_prev = y
                    .slice_axis(2, 1, 2)
                    .unwrap()
                    .slice_axis(1, 0, frames - 1)
                    .unwrap()
                    .reshape(&[batch, (frames - 1) * s, out_ch])
                    .unwrap();
                let overlap = MxArray::concatenate(&tail, &y1_prev, 1).unwrap();
                let ref_e = y0.add(&overlap).unwrap().add(&bias).unwrap();
                let ref_t = y
                    .slice_axis(2, 1, 2)
                    .unwrap()
                    .slice_axis(1, frames - 1, frames)
                    .unwrap()
                    .reshape(&[batch, s, out_ch])
                    .unwrap();

                let got_vals = fused_e
                    .astype(DType::Float32)
                    .unwrap()
                    .to_float32_vec()
                    .unwrap();
                let want_vals = ref_e
                    .astype(DType::Float32)
                    .unwrap()
                    .to_float32_vec()
                    .unwrap();
                assert_eq!(
                    got_vals.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    want_vals.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    "{label} B={batch}: fused emit must match unfused portable reference bit-for-bit"
                );
                assert!(
                    got_vals.iter().all(|&v| v == 0.0),
                    "{label} B={batch}: every carried-tail (t=0) and within-chunk (t>0) sample must cancel to exact 0.0, got {got_vals:?}"
                );
                assert_eq!(
                    fused_t
                        .astype(DType::Float32)
                        .unwrap()
                        .to_float32_vec()
                        .unwrap(),
                    ref_t
                        .astype(DType::Float32)
                        .unwrap()
                        .to_float32_vec()
                        .unwrap(),
                    "{label} B={batch}: tail mismatch"
                );

                // Mixed-dtype guard: FP32 bias must decline Metal fast path so
                // callers fall back to MLX's promoted adds.
                let bias_f32 = MxArray::from_float32(&[-1.0, -(1.0 + two_ulp)], &[out_ch]).unwrap();
                let mut out_e2 = std::ptr::null_mut();
                let mut out_t2 = std::ptr::null_mut();
                let ok_mixed = unsafe {
                    mlx_sys::mlx_causal_transpose_overlap_add(
                        y.as_raw_ptr(),
                        tail.as_raw_ptr(),
                        bias_f32.as_raw_ptr(),
                        &mut out_e2,
                        &mut out_t2,
                    )
                };
                assert!(
                    !ok_mixed && out_e2.is_null() && out_t2.is_null(),
                    "{label}: mixed-dtype bias must decline fast overlap-add kernel"
                );

                // Non-1D broadcastable bias guard: a `[2, 1]` bias has `size() == out_ch`
                // (2) when `out_ch == 2` and `F*S == 2`, so it broadcasts across the time
                // axis instead of channels and must decline the 1D-bias fast kernel.
                let bias_2d = MxArray::from_float32(&[1.0, 3.0], &[out_ch, 1])
                    .unwrap()
                    .astype(dtype)
                    .unwrap();
                let mut out_e3 = std::ptr::null_mut();
                let mut out_t3 = std::ptr::null_mut();
                let ok_2d = unsafe {
                    mlx_sys::mlx_causal_transpose_overlap_add(
                        y.as_raw_ptr(),
                        tail.as_raw_ptr(),
                        bias_2d.as_raw_ptr(),
                        &mut out_e3,
                        &mut out_t3,
                    )
                };
                assert!(
                    !ok_2d && out_e3.is_null() && out_t3.is_null(),
                    "{label}: non-1D broadcast bias [2, 1] must decline fast overlap-add kernel"
                );
            }
        }

        // 1b. End-to-end CausalTransposeConv1d::step check with non-1D broadcast bias [2, 1]
        //     on [1, 2, 2] output: must fall back to portable broadcast (row 0 -> +1, row 1 -> +3).
        let zero_w = MxArray::zeros(&[2, 4, 1], Some(dtype)).unwrap();
        let broadcast_bias = MxArray::from_float32(&[1.0, 3.0], &[2, 1])
            .unwrap()
            .astype(dtype)
            .unwrap();
        let broadcast_layer =
            CausalTransposeConv1d::new(zero_w, Some(broadcast_bias), stride).unwrap();
        let mut broadcast_state = ConvState::default();
        let zero_x = MxArray::zeros(&[1, 1, 1], Some(dtype)).unwrap();
        let broadcast_out = broadcast_layer.step(&zero_x, &mut broadcast_state).unwrap();
        assert_eq!(
            broadcast_out
                .astype(DType::Float32)
                .unwrap()
                .to_float32_vec()
                .unwrap(),
            vec![1.0, 1.0, 3.0, 3.0],
            "{label}: [2, 1] broadcast bias must apply along time axis, not channels"
        );

        // 2. End-to-end CausalTransposeConv1d::step check (K = 2 * S = 4, I = 1, O = 1)
        //    with taps [1.0, 1.0, half_ulp, half_ulp] and bias [-1.0].
        let weight = MxArray::from_float32(&[1.0, 1.0, half_ulp, half_ulp], &[1, 4, 1])
            .unwrap()
            .astype(dtype)
            .unwrap();
        let bias = MxArray::from_float32(&[-1.0], &[1])
            .unwrap()
            .astype(dtype)
            .unwrap();
        let layer = CausalTransposeConv1d::new(weight, Some(bias), stride).unwrap();

        // Seed carried tail [half_ulp, half_ulp] from frame 0.
        let one_frame = MxArray::from_float32(&[1.0], &[1, 1, 1])
            .unwrap()
            .astype(dtype)
            .unwrap();
        let mut state_single = ConvState::default();
        let first = layer.step(&one_frame, &mut state_single).unwrap();
        assert_eq!(first.dtype().unwrap(), dtype);
        assert!(
            first
                .astype(DType::Float32)
                .unwrap()
                .to_float32_vec()
                .unwrap()
                .iter()
                .all(|&v| v == 0.0),
            "{label}: frame 0 (no tail) must emit exact 0.0"
        );

        // Step 2a: single-frame step with carried tail (t == 0 && HAS_TAIL).
        let mut state_multi = state_single.clone();
        let carried = layer.step(&one_frame, &mut state_single).unwrap();
        assert_eq!(carried.dtype().unwrap(), dtype);
        let carried_vals = carried
            .astype(DType::Float32)
            .unwrap()
            .to_float32_vec()
            .unwrap();
        assert_eq!(
            carried_vals,
            vec![0.0, 0.0],
            "{label}: carried-tail t==0 step must round 1.0 + half_ulp to 1.0 before bias -1.0"
        );

        // Step 2b: multi-frame step (F = 3) with carried tail exercising both
        //          t == 0 (carried tail) and t == 1, 2 (within-chunk overlap).
        let three_frames = MxArray::from_float32(&[1.0, 1.0, 1.0], &[1, 3, 1])
            .unwrap()
            .astype(dtype)
            .unwrap();
        let multi = layer.step(&three_frames, &mut state_multi).unwrap();
        assert_eq!(multi.dtype().unwrap(), dtype);
        let multi_vals = multi
            .astype(DType::Float32)
            .unwrap()
            .to_float32_vec()
            .unwrap();
        assert_eq!(
            multi_vals,
            vec![0.0; 6],
            "{label}: multi-frame step must cancel to exact 0.0 for both t==0 and t>0"
        );
    }
}
