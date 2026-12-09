mod input_validation_tests {
    use mlx_core::array::MxArray;
    use mlx_core::models::qwen4_exp::math::*;

    #[test]
    fn scalar_inputs_return_shape_errors_without_changing_convolution_history() {
        let scalar = MxArray::from_float32(&[1.], &[]).unwrap();
        let rotary_error = mrope(&scalar, [0; 3], 2, 10_000., [0; 3], true, None)
            .err()
            .expect("scalar rotary input must be rejected");
        assert_eq!(
            rotary_error.reason,
            "Qwen4 rotary input must have a feature dimension"
        );
        let recurrent_error = recurrent_step(&scalar, &scalar, &scalar, &scalar, &scalar, &scalar)
            .err()
            .expect("scalar recurrent input must be rejected");
        assert_eq!(
            recurrent_error.reason,
            "Qwen4 recurrent query must have shape [1, heads, 1, key_dim]"
        );

        let mut history = Some(MxArray::from_float32(&[2., 3.], &[2, 1]).unwrap());
        let convolution_error = conv_with_completion(&scalar, &scalar, &mut history, 3, 1, false)
            .err()
            .expect("scalar convolution input must be rejected");
        assert_eq!(
            convolution_error.reason,
            "Qwen4 convolution input must have a feature dimension"
        );
        assert_eq!(&*history.as_ref().unwrap().to_float32().unwrap(), &[2., 3.]);
    }
}

mod compact_recurrence_tests {
    use mlx_core::array::DType;
    use mlx_core::array::MxArray;
    use mlx_core::models::qwen4_exp::math::*;

    fn input(shape: &[i64], phase: f32) -> MxArray {
        let n: i64 = shape.iter().product();
        let values: Vec<_> = (0..n)
            .map(|i| (i as f32 * 0.017 + phase).sin() * 0.03)
            .collect();
        MxArray::from_float32(&values, shape)
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap()
    }

    #[test]
    fn prepared_gdn_matches_separate_ops_across_short_and_wide_history() {
        if !mlx_core::engine::persistence::compiled_forward_backend_available() {
            return;
        }
        let conv = input(&[10240, 4], 0.2).astype(DType::Float32).unwrap();
        let scale = input(&[48], 0.8)
            .astype(DType::Float32)
            .unwrap()
            .sub_scalar(0.5)
            .unwrap();
        let dt = input(&[48], 1.3).astype(DType::Float32).unwrap();
        let mut expected_state = Some(input(&[3, 10240], 2.4));
        let mut actual_state = expected_state.clone();
        let mut compact_state = expected_state.clone();
        for tokens in [1, 2, 7, 256, 3] {
            let x = input(&[1, tokens, 10240], 0.1);
            let a = input(&[1, tokens, 48], 0.7).astype(DType::Float32).unwrap();
            let b = input(&[1, tokens, 48], 1.1).astype(DType::Float32).unwrap();
            let y = conv_sequence(&x, &conv, &mut expected_state, 4).unwrap();
            let q = l2(&y
                .slice_axis(2, 0, 2048)
                .unwrap()
                .reshape(&[1, tokens, 16, 128])
                .unwrap())
            .unwrap()
            .mul_scalar(128f64.powf(-0.5))
            .unwrap();
            let k = l2(&y
                .slice_axis(2, 2048, 4096)
                .unwrap()
                .reshape(&[1, tokens, 16, 128])
                .unwrap())
            .unwrap();
            let v = y
                .slice_axis(2, 4096, 10240)
                .unwrap()
                .reshape(&[1, tokens, 48, 128])
                .unwrap();
            let (decay, beta) = gdn_gates(&a, &b, &scale, &dt).unwrap();
            let actual = gdn_prepare(&x, &a, &b, &conv, &mut actual_state, &scale, &dt)
                .unwrap()
                .unwrap();
            let compact = gdn_prepare(
                &x,
                &a.astype(DType::BFloat16).unwrap(),
                &b.astype(DType::BFloat16).unwrap(),
                &conv,
                &mut compact_state,
                &scale,
                &dt,
            )
            .unwrap()
            .unwrap();
            for (field, (want, got)) in actual.iter().zip(&compact).enumerate() {
                assert_eq!(want.dtype().unwrap(), got.dtype().unwrap());
                assert_eq!(
                    want.to_float32().unwrap().to_vec(),
                    got.to_float32().unwrap().to_vec(),
                    "compact gate preparation field={field}, tokens={tokens}"
                );
            }
            assert_eq!(
                actual_state
                    .as_ref()
                    .unwrap()
                    .to_float32()
                    .unwrap()
                    .to_vec(),
                compact_state
                    .as_ref()
                    .unwrap()
                    .to_float32()
                    .unwrap()
                    .to_vec()
            );
            for (field, (want, got)) in [q, k, v, decay, beta].iter().zip(&actual).enumerate() {
                assert_eq!(want.dtype().unwrap(), got.dtype().unwrap());
                assert_eq!(
                    &*want.astype(DType::Float32).unwrap().to_float32().unwrap(),
                    &*got.astype(DType::Float32).unwrap().to_float32().unwrap(),
                    "GDN preparation field={field}, tokens={tokens}"
                );
            }
            assert_eq!(
                &*expected_state
                    .as_ref()
                    .unwrap()
                    .astype(DType::Float32)
                    .unwrap()
                    .to_float32()
                    .unwrap(),
                &*actual_state
                    .as_ref()
                    .unwrap()
                    .astype(DType::Float32)
                    .unwrap()
                    .to_float32()
                    .unwrap()
            );
        }
    }

    #[test]
    fn bf16_inputs_preserve_fp32_recurrence_and_continuation() {
        if !mlx_core::engine::persistence::compiled_forward_backend_available() {
            return;
        }
        // Compact GGUF head modulo, expanded heads, and the smaller 2-row
        // dispatch all retain the same arithmetic and FP32 output/state.
        for (kh, nh, d) in [(16, 48, 128), (48, 48, 128), (2, 4, 32)] {
            let mut expected = input(&[1, nh, d, d], 0.3).astype(DType::Float32).unwrap();
            let mut actual = expected.clone();
            for tokens in [7, 256, 1] {
                let q = input(&[1, tokens, kh, d], 0.1);
                let k = input(&[1, tokens, kh, d], 0.7);
                let v = input(&[1, tokens, nh, d], 1.3);
                let decay = input(&[1, tokens, nh], 2.1)
                    .astype(DType::Float32)
                    .unwrap()
                    .add_scalar(0.95)
                    .unwrap();
                let beta = input(&[1, tokens, nh], 3.4)
                    .astype(DType::Float32)
                    .unwrap()
                    .add_scalar(0.5)
                    .unwrap();
                let (want, next) = recurrent_sequence(
                    &q.astype(DType::Float32).unwrap(),
                    &k.astype(DType::Float32).unwrap(),
                    &v.astype(DType::Float32).unwrap(),
                    &decay,
                    &beta,
                    &expected,
                )
                .unwrap();
                let (got, state) = recurrent_sequence(&q, &k, &v, &decay, &beta, &actual).unwrap();
                assert_eq!(got.dtype().unwrap(), DType::Float32);
                assert_eq!(state.dtype().unwrap(), DType::Float32);
                assert_eq!(
                    &*got.to_float32().unwrap(),
                    &*want.to_float32().unwrap(),
                    "output kh={kh}, nh={nh}, d={d}, tokens={tokens}"
                );
                assert_eq!(
                    &*state.to_float32().unwrap(),
                    &*next.to_float32().unwrap(),
                    "state kh={kh}, nh={nh}, d={d}, tokens={tokens}"
                );
                expected = next;
                actual = state;
            }
        }
    }
}

mod rotary_window_tests {
    use mlx_core::array::DType;
    use mlx_core::array::MxArray;
    use mlx_core::models::qwen4_exp::math::*;

    /// The Flash Next tables take Splash's YaRN inverse frequencies and its
    /// attention factor on cos and sin; without YaRN they are today's
    /// angles bit for bit. Mutation: the attention factor left out of
    /// `cos_sin` → red (4.5% off).
    #[test]
    fn flash_next_rotary_takes_the_yarn_table() {
        let mut config = mlx_core::models::qwen4_exp::memory::flash_next_config();
        let (dims, theta) = (config.rope_dims(), config.rope_theta());
        let positions = vec![[0i64; 3], [3; 3], [409_000; 3]];
        let (plain_cos, plain_sin) =
            rotary_tables(&positions, dims, theta, [0; 3], true, DType::Float32, None).unwrap();
        let old: Vec<f32> = positions
            .iter()
            .flat_map(|p| {
                (0..dims / 2)
                    .map(|i| (p[0] as f64 / theta.powf((2 * i) as f64 / dims as f64)) as f32)
            })
            .collect();
        let old = MxArray::from_float32(&old, &[1, 1, 3, dims as i64 / 2]).unwrap();
        let bits = |a: &MxArray| {
            a.to_float32()
                .unwrap()
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>()
        };
        assert_eq!(bits(&plain_cos), bits(&old.cos().unwrap()));
        assert_eq!(bits(&plain_sin), bits(&old.sin().unwrap()));

        mlx_core::models::qwen4_exp::load_plan::serve_context(
            "Qwen4Exp",
            &mut config,
            Some(409_600),
        )
        .unwrap();
        let yarn = Yarn::of(&config)
            .unwrap()
            .expect("YaRN past the native window");
        let inverse = mlx_core::nn::rope_scaling::rotary_inverse_frequencies(
            theta as f32,
            (dims / 2) as u32,
            &config.rope_scaling,
        )
        .unwrap();
        let factor = f64::from(config.rope_scaling.attention_factor());
        assert_eq!(factor as f32, f32::from_bits(0x3f85b665));
        let (cos, sin) = rotary_tables(
            &positions,
            dims,
            theta,
            [0; 3],
            true,
            DType::Float32,
            Some(&yarn),
        )
        .unwrap();
        let (cos, sin) = (cos.to_float32().unwrap(), sin.to_float32().unwrap());
        for (row, position) in positions.iter().enumerate() {
            for (pair, &inverse) in inverse.iter().enumerate() {
                let angle = f64::from((position[0] as f64 * f64::from(inverse)) as f32);
                let index = row * dims / 2 + pair;
                let tolerance = if position[0] > 1000 { 2e-3 } else { 1e-5 };
                assert!((f64::from(cos[index]) - angle.cos() * factor).abs() <= tolerance);
                assert!((f64::from(sin[index]) - angle.sin() * factor).abs() <= tolerance);
            }
        }
    }

    #[test]
    fn shared_tables_preserve_scalar_rounding_and_media_axes() {
        let mut cache = RotaryWindowCache::default();
        for dtype in [DType::BFloat16, DType::Float32] {
            for interleaved in [true, false] {
                for (count, stride, base) in [(1, 1, 1023), (7, 4, 1), (32, 4, 2045), (64, 1, 0)] {
                    let positions: Vec<_> = (0..count)
                        .map(|i| {
                            let p = base + i * stride;
                            [p, p / 7 + 11, p / 3 - 5]
                        })
                        .collect();
                    for width in [128, 256] {
                        let data: Vec<_> = (0..count * width)
                            .map(|i| (i as f32 * 0.17).sin() * 7.1)
                            .collect();
                        let x = MxArray::from_float32(&data, &[1, 1, count, width])
                            .unwrap()
                            .astype(dtype)
                            .unwrap();
                        let got = cache
                            .apply(
                                &x,
                                positions.clone(),
                                64,
                                10_000_000.,
                                [16, 8, 8],
                                interleaved,
                                None,
                            )
                            .unwrap();
                        let rows: Vec<_> = positions
                            .iter()
                            .enumerate()
                            .map(|(i, &p)| {
                                mrope(
                                    &x.slice_axis(2, i as i64, i as i64 + 1).unwrap(),
                                    p,
                                    64,
                                    10_000_000.,
                                    [16, 8, 8],
                                    interleaved,
                                    None,
                                )
                                .unwrap()
                            })
                            .collect();
                        let expected =
                            MxArray::concatenate_many(rows.iter().collect(), Some(2)).unwrap();
                        assert_eq!(
                            &*got.astype(DType::Float32).unwrap().to_float32().unwrap(),
                            &*expected
                                .astype(DType::Float32)
                                .unwrap()
                                .to_float32()
                                .unwrap(),
                            "{dtype:?}, {interleaved}, {count}, {width}"
                        );
                        assert!(cache.tables.len() <= 2);
                    }
                }
            }
        }
        cache.clear();
        assert!(cache.tables.is_empty());
    }

    #[test]
    fn gpu_1d_progression_and_cos_sin_tables_match_cpu_reference() {
        let dims = 64usize;
        let half = dims / 2;
        let theta = 10_000_000.0f64;

        let mut config = mlx_core::models::qwen4_exp::memory::flash_next_config();
        mlx_core::models::qwen4_exp::load_plan::serve_context(
            "Qwen4Exp",
            &mut config,
            Some(409_600),
        )
        .unwrap();
        let yarn = Yarn::of(&config).unwrap().expect("YaRN enabled");
        let yarn_inverse = mlx_core::nn::rope_scaling::rotary_inverse_frequencies(
            theta as f32,
            half as u32,
            &config.rope_scaling,
        )
        .unwrap();
        let yarn_factor = f64::from(config.rope_scaling.attention_factor());

        // Exercise both contiguous prefill (`count = 4096`, `stride = 1`) and
        // stride-4 inline MTP blocks (`count = 256`, `stride = 4`), spanning > 2
        // chunks so the GPU `arange * inv_freq` progression fast path runs.
        for (base, count, stride) in [(0i64, 4096usize, 1i64), (1024, 256, 4), (65_536, 520, 1)] {
            let positions: Vec<[i64; 3]> =
                (0..count).map(|k| [base + k as i64 * stride; 3]).collect();
            for use_yarn in [false, true] {
                let yarn_ref = use_yarn.then_some(&yarn);
                let ref_angles: Vec<f32> = positions
                    .iter()
                    .flat_map(|p| {
                        (0..half).map(|j| {
                            if use_yarn {
                                (p[0] as f64 * f64::from(yarn_inverse[j])) as f32
                            } else {
                                (p[0] as f64 / theta.powf((2 * j) as f64 / dims as f64)) as f32
                            }
                        })
                    })
                    .collect();
                let ref_angles =
                    MxArray::from_float32(&ref_angles, &[count as i64, half as i64]).unwrap();
                let mut ref_cos = ref_angles.cos().unwrap();
                let mut ref_sin = ref_angles.sin().unwrap();
                if use_yarn {
                    ref_cos = ref_cos.mul_scalar(yarn_factor).unwrap();
                    ref_sin = ref_sin.mul_scalar(yarn_factor).unwrap();
                }

                for dtype in [DType::BFloat16, DType::Float32] {
                    let want_cos = ref_cos.astype(dtype).unwrap();
                    let want_sin = ref_sin.astype(dtype).unwrap();

                    let (got_cos, got_sin) =
                        rotary_tables(&positions, dims, theta, [0; 3], true, dtype, yarn_ref)
                            .unwrap();
                    let got_cos = got_cos.reshape(&[count as i64, half as i64]).unwrap();
                    let got_sin = got_sin.reshape(&[count as i64, half as i64]).unwrap();

                    let max_cos = got_cos
                        .astype(DType::Float32)
                        .unwrap()
                        .sub(&want_cos.astype(DType::Float32).unwrap())
                        .unwrap()
                        .abs()
                        .unwrap()
                        .max(None, Some(false))
                        .unwrap()
                        .to_float32()
                        .unwrap()[0];
                    let max_sin = got_sin
                        .astype(DType::Float32)
                        .unwrap()
                        .sub(&want_sin.astype(DType::Float32).unwrap())
                        .unwrap()
                        .abs()
                        .unwrap()
                        .max(None, Some(false))
                        .unwrap()
                        .to_float32()
                        .unwrap()[0];
                    let tol = if dtype == DType::BFloat16 { 1e-2 } else { 1e-4 };
                    assert!(
                        max_cos <= tol && max_sin <= tol,
                        "base={base} count={count} stride={stride} yarn={use_yarn} dtype={dtype:?}: max_cos={max_cos} max_sin={max_sin}"
                    );

                    // Also verify `RotaryWindowCache::cos_sin_tables` matches bit-for-bit.
                    let mut cache = RotaryWindowCache::default();
                    let (tbl_cos, tbl_sin) = cache
                        .cos_sin_tables(
                            positions.clone(),
                            dims,
                            theta,
                            [0; 3],
                            true,
                            yarn_ref,
                            dtype,
                        )
                        .unwrap();
                    assert_eq!(
                        tbl_cos.shape().unwrap().as_ref(),
                        &[count as i64, half as i64]
                    );
                    assert_eq!(
                        tbl_sin.shape().unwrap().as_ref(),
                        &[count as i64, half as i64]
                    );
                    assert_eq!(
                        &*tbl_cos
                            .astype(DType::Float32)
                            .unwrap()
                            .to_float32()
                            .unwrap(),
                        &*got_cos
                            .astype(DType::Float32)
                            .unwrap()
                            .to_float32()
                            .unwrap(),
                    );
                    assert_eq!(
                        &*tbl_sin
                            .astype(DType::Float32)
                            .unwrap()
                            .to_float32()
                            .unwrap(),
                        &*got_sin
                            .astype(DType::Float32)
                            .unwrap()
                            .to_float32()
                            .unwrap(),
                    );
                }
            }
        }
    }
}

mod attention_gate_tests {
    use mlx_core::array::DType;
    use mlx_core::array::MxArray;
    use mlx_core::models::qwen4_exp::math::*;

    fn values(n: i64, shape: &[i64], phase: f32) -> MxArray {
        MxArray::from_float32(
            &(0..n)
                .map(|i| (i as f32 * 0.137 + phase).sin() * 3.1)
                .collect::<Vec<_>>(),
            shape,
        )
        .unwrap()
    }

    fn equal(a: &MxArray, b: &MxArray) {
        assert_eq!(a.dtype().unwrap(), b.dtype().unwrap());
        assert_eq!(a.shape().unwrap().to_vec(), b.shape().unwrap().to_vec());
        assert_eq!(
            a.astype(DType::Float32)
                .unwrap()
                .to_float32()
                .unwrap()
                .to_vec(),
            b.astype(DType::Float32)
                .unwrap()
                .to_float32()
                .unwrap()
                .to_vec()
        );
    }

    #[test]
    fn window_convolution_preserves_rounding_and_chunk_history() {
        if !mlx_core::engine::persistence::compiled_forward_backend_available() {
            return;
        }
        for width in [17, 256, 10240] {
            // Transposed weights and offset activation views also exercise
            // the custom primitive's contiguous-input preparation.
            let w = values(4 * width, &[4, width], 0.7).transpose(None).unwrap();
            let x = values(73 * width, &[1, 73, width], 1.3)
                .astype(DType::BFloat16)
                .unwrap();
            let old = values(6 * width, &[6, width], 2.1)
                .astype(DType::BFloat16)
                .unwrap()
                .slice_axis(0, 3, 6)
                .unwrap();
            let mut expected = Some(old.clone());
            let mut actual = Some(old);
            let mut offset = 0;
            for count in [1, 2, 3, 7, 60] {
                let input = x.slice_axis(1, offset, offset + count).unwrap();
                let want = conv_sequence_reference(&input, &w, &mut expected, 4).unwrap();
                // Call the primitive directly so an unsupported/fallback
                // dispatch cannot make a kernel regression pass silently.
                let (got, next) = mlx_core::kernels::qwen4::metal::window_conv(
                    &input,
                    actual.as_ref().unwrap(),
                    &w,
                )
                .unwrap()
                .expect("test window conv");
                equal(&got, &want);
                equal(&next, expected.as_ref().unwrap());
                actual = Some(next);
                offset += count;
            }
            let mut whole_state = Some(
                values(6 * width, &[6, width], 2.1)
                    .astype(DType::BFloat16)
                    .unwrap()
                    .slice_axis(0, 3, 6)
                    .unwrap(),
            );
            conv_sequence(&x, &w, &mut whole_state, 4).unwrap();
            equal(whole_state.as_ref().unwrap(), actual.as_ref().unwrap());
        }
    }
}

mod prefill_epilogue_tests {
    use mlx_core::array::DType;
    use mlx_core::array::MxArray;
    use mlx_core::models::qwen4_exp::math::*;

    #[test]
    fn replay_keeps_bf16_norm_and_output_gate_boundaries() {
        if !mlx_core::engine::persistence::compiled_forward_backend_available() {
            return;
        }
        for tokens in [1i64, 7, 128, 256] {
            let shape = [1, tokens, 2, 128];
            let n = (tokens * 2 * 128) as usize;
            let values: Vec<_> = (0..n).map(|i| (i as f32 * 0.013).sin() * 5.3).collect();
            let gates: Vec<_> = (0..n).map(|i| (i as f32 * 0.177).cos() * 9.1).collect();
            let scales: Vec<_> = (0..128).map(|i| (i as f32 * 0.103).cos() * 1.3).collect();
            let out = MxArray::from_float32(&values, &shape).unwrap();
            let z = MxArray::from_float32(&gates, &shape)
                .unwrap()
                .astype(DType::BFloat16)
                .unwrap();
            let w = MxArray::from_float32(&scales, &[128]).unwrap();
            let normalized =
                norm(&out.astype(DType::BFloat16).unwrap(), &w, 128, 1e-6, false).unwrap();
            let expected = sigmoid_mul(
                &z.astype(DType::Float32).unwrap(),
                &normalized.astype(DType::Float32).unwrap(),
            )
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
            let actual = gdn_epilogue(&out, &z, &w, 1e-6).unwrap().unwrap();
            assert_eq!(
                &*actual.to_float32().unwrap(),
                &*expected.to_float32().unwrap(),
                "tokens={tokens}"
            );
        }
    }
}

mod pass_length_tests {
    use mlx_core::array::{DType, MxArray};

    const LENGTHS: [i64; 4] = [7, 30, 448, 1024];

    /// FNV-1a over every output's bits, captured from the kernels that took
    /// the row count as a template constant, on an M5 (GPU generation 17).
    const GOLDEN: &[(&str, i64, u64)] = &[
        ("gdn-qwen4", 7, 0xfe150edfdd978794),
        ("gdn-qwen35", 7, 0x27fa31557b3a9daf),
        ("conv-10240", 7, 0x672337c677cd603c),
        ("conv-17", 7, 0x8e499dea1a9a2bc7),
        ("gdn-qwen4", 30, 0xe7d6215836e8c100),
        ("gdn-qwen35", 30, 0x744f531c5db4bc1f),
        ("conv-10240", 30, 0xb720278ad82a338b),
        ("conv-17", 30, 0xf9a8246846de77da),
        ("gdn-qwen4", 448, 0xf614225f1219ca08),
        ("gdn-qwen35", 448, 0x28916257a045dd60),
        ("conv-10240", 448, 0x5275a4b967d5997f),
        ("conv-17", 448, 0xc09682b1cc1ba3bf),
        ("gdn-qwen4", 1024, 0x4cd731152850a4a3),
        ("gdn-qwen35", 1024, 0xbdae17d0365efd9d),
        ("conv-10240", 1024, 0x899094d57fc6f0c3),
        ("conv-17", 1024, 0x4abc164be203232d),
    ];
    const GOLDEN_GPU_GEN: i32 = 17;

    fn input(shape: &[i64], phase: f32, dtype: DType) -> MxArray {
        let n: i64 = shape.iter().product();
        let values: Vec<_> = (0..n)
            .map(|i| (i as f32 * 0.0173 + phase).sin() * 0.9 + (i as f32 * 0.31).cos() * 0.05)
            .collect();
        MxArray::from_float32(&values, shape)
            .unwrap()
            .astype(dtype)
            .unwrap()
    }

    /// A strided view of `width` columns out of a wider last axis.
    fn view(shape: &[i64], width: i64, phase: f32, dtype: DType) -> MxArray {
        let mut wide = shape.to_vec();
        let last = wide.len() - 1;
        wide[last] = width + 64;
        input(&wide, phase, dtype)
            .slice_axis(last, 32, 32 + width)
            .unwrap()
    }

    fn fnv(hash: &mut u64, bytes: impl IntoIterator<Item = u8>) {
        for byte in bytes {
            *hash ^= u64::from(byte);
            *hash = hash.wrapping_mul(0x100_0000_01b3);
        }
    }

    fn digest(outputs: &[MxArray]) -> u64 {
        let refs: Vec<&MxArray> = outputs.iter().collect();
        MxArray::eval_arrays(&refs).unwrap();
        let mut hash = 0xcbf2_9ce4_8422_2325;
        for out in outputs {
            fnv(
                &mut hash,
                out.shape().unwrap().iter().flat_map(|d| d.to_le_bytes()),
            );
            match out.dtype().unwrap() {
                DType::BFloat16 => fnv(
                    &mut hash,
                    out.to_uint16_native()
                        .unwrap()
                        .into_iter()
                        .flat_map(u16::to_le_bytes),
                ),
                DType::Float32 => fnv(
                    &mut hash,
                    out.to_float32()
                        .unwrap()
                        .iter()
                        .flat_map(|v| v.to_bits().to_le_bytes()),
                ),
                other => panic!("unexpected output dtype {other:?}"),
            }
        }
        hash
    }

    fn bits(x: &MxArray) -> Vec<u32> {
        let f = x.astype(DType::Float32).unwrap();
        f.to_float32()
            .unwrap()
            .iter()
            .map(|v| v.to_bits())
            .collect()
    }

    struct Gdn {
        conv: MxArray,
        scale: MxArray,
        dt: MxArray,
        mean_eps: bool,
        beta_input_dtype: bool,
        gate_dtype: DType,
    }

    impl Gdn {
        fn new(mean_eps: bool, beta_input_dtype: bool, gate_dtype: DType) -> Self {
            Self {
                conv: input(&[10240, 4], 0.2, DType::Float32),
                scale: input(&[48], 0.8, DType::Float32).sub_scalar(0.5).unwrap(),
                dt: input(&[48], 1.3, DType::Float32),
                mean_eps,
                beta_input_dtype,
                gate_dtype,
            }
        }

        fn inputs(&self, t: i64, phase: f32) -> [MxArray; 3] {
            [
                view(&[1, t, 10240], 10240, phase, DType::BFloat16),
                view(&[1, t, 48], 48, phase + 0.6, self.gate_dtype),
                view(&[1, t, 48], 48, phase + 1.0, self.gate_dtype),
            ]
        }

        /// q, k, v, decay, beta, next history.
        fn run(&self, [qkv, a, b]: &[MxArray; 3], history: &MxArray) -> Vec<MxArray> {
            mlx_core::kernels::gdn::prepare(
                qkv,
                a,
                b,
                &self.conv,
                history,
                &self.scale,
                &self.dt,
                self.mean_eps,
                self.beta_input_dtype,
            )
            .unwrap()
            .expect("test GDN preparation")
            .into_iter()
            .collect()
        }
    }

    fn conv_run(x: &MxArray, history: &MxArray, weight: &MxArray) -> Vec<MxArray> {
        let (out, next) = mlx_core::kernels::qwen4::metal::window_conv(x, history, weight)
            .unwrap()
            .expect("test window conv");
        vec![out, next]
    }

    /// Splitting a pass in two, the second piece starting from the first
    /// piece's history, gives the whole pass's rows and history.
    fn assert_split_equals_whole(
        what: &str,
        x: &[MxArray],
        cut: i64,
        history: &MxArray,
        run: &dyn Fn(&[MxArray], &MxArray) -> Vec<MxArray>,
    ) {
        let t = x[0].shape_at(1).unwrap();
        let piece = |from: i64, to: i64| -> Vec<MxArray> {
            x.iter()
                .map(|v| v.slice_axis(1, from, to).unwrap())
                .collect()
        };
        let whole = run(x, history);
        let first = run(&piece(0, cut), history);
        let second = run(&piece(cut, t), first.last().unwrap());
        let rows = whole.len() - 1;
        for i in 0..rows {
            let joined = MxArray::concatenate_many(vec![&first[i], &second[i]], Some(1)).unwrap();
            assert_eq!(
                bits(&whole[i]),
                bits(&joined),
                "{what}: output {i}, t={t}, cut={cut}"
            );
        }
        assert_eq!(
            bits(&whole[rows]),
            bits(&second[rows]),
            "{what}: next history, t={t}, cut={cut}"
        );
    }

    /// Both pass-length kernels keep the bits they had when the row count was
    /// a template constant, at every pass length.
    #[test]
    fn gdn_kernels_keep_their_bits_at_any_length() {
        if !mlx_core::engine::persistence::compiled_forward_backend_available() {
            return;
        }
        let gdns = [
            ("gdn-qwen4", Gdn::new(false, false, DType::Float32)),
            ("gdn-qwen35", Gdn::new(true, true, DType::BFloat16)),
        ];
        // Transposed weights and offset views also exercise the primitive's
        // contiguous-input preparation.
        let weights = [
            (
                "conv-10240",
                10240i64,
                input(&[4, 10240], 0.7, DType::Float32),
            ),
            ("conv-17", 17, input(&[4, 17], 0.9, DType::Float32)),
        ]
        .map(|(name, width, w)| (name, width, w.transpose(None).unwrap()));
        // Bits are pinned on the generation they were captured on; the split
        // check below holds on every GPU.
        if unsafe { mlx_sys::mlx_gpu_architecture_gen() } == GOLDEN_GPU_GEN {
            let mut seen = Vec::new();
            for t in LENGTHS {
                for (name, gdn) in &gdns {
                    let history = view(&[3, 10240], 10240, 2.4, DType::BFloat16);
                    seen.push((*name, t, digest(&gdn.run(&gdn.inputs(t, 0.1), &history))));
                }
                for (name, width, weight) in &weights {
                    let x = view(&[1, t, *width], *width, 0.4, DType::BFloat16);
                    let history = view(&[3, *width], *width, 2.1, DType::BFloat16);
                    seen.push((*name, t, digest(&conv_run(&x, &history, weight))));
                }
            }
            assert_eq!(seen, GOLDEN, "kernel bits changed");
        }
        for t in LENGTHS {
            for (name, gdn) in &gdns {
                let history = view(&[3, 10240], 10240, 2.4, DType::BFloat16);
                let run = |x: &[MxArray], h: &MxArray| {
                    gdn.run(&[x[0].clone(), x[1].clone(), x[2].clone()], h)
                };
                assert_split_equals_whole(name, &gdn.inputs(t, 0.1), t / 3, &history, &run);
            }
            for (name, width, weight) in &weights {
                let x = view(&[1, t, *width], *width, 0.4, DType::BFloat16);
                let history = view(&[3, *width], *width, 2.1, DType::BFloat16);
                let run = |x: &[MxArray], h: &MxArray| conv_run(&x[0], h, weight);
                assert_split_equals_whole(name, &[x], t / 3, &history, &run);
            }
        }
    }

    /// One pipeline serves every pass length: a new length builds no kernel.
    #[cfg(target_os = "macos")]
    #[test]
    fn a_new_pass_length_builds_no_pipeline() {
        const NAME: &str = "math::tests::pass_length_tests::a_new_pass_length_builds_no_pipeline";
        if !mlx_core::engine::persistence::compiled_forward_backend_available()
            || !mlx_core::test_support::in_own_process(NAME)
        {
            return;
        }
        assert!(
            mlx_core::engine::pipeline_counter::install(),
            "the counter installs in tests"
        );
        let gdn = Gdn::new(false, false, DType::Float32);
        let weight = input(&[10240, 4], 0.7, DType::Float32);
        let history = input(&[3, 10240], 2.4, DType::BFloat16);
        let passes: Vec<_> = [7i64, 30, 448]
            .iter()
            .map(|&t| gdn.inputs(t, 0.1))
            .collect();
        for pass in &passes {
            MxArray::eval_arrays(&pass.iter().collect::<Vec<_>>()).unwrap();
        }
        MxArray::eval_arrays(&[&gdn.conv, &gdn.scale, &gdn.dt, &weight, &history]).unwrap();
        let run = |pass: &[MxArray; 3]| {
            let mut outputs = gdn.run(pass, &history);
            outputs.extend(conv_run(&pass[0], &history, &weight));
            MxArray::eval_arrays(&outputs.iter().collect::<Vec<_>>()).unwrap();
        };
        run(&passes[0]);
        let first = mlx_core::engine::pipeline_counter::read().expect("installed");
        let _ = ::metal::pipeline_counter::drain_serving();
        let mut created = Vec::new();
        for pass in &passes[1..] {
            run(pass);
            created.extend(
                ::metal::pipeline_counter::drain_serving()
                    .into_iter()
                    .map(|c| c.name),
            );
        }
        let after = mlx_core::engine::pipeline_counter::read().expect("installed");
        let per_kernel = |kernel: &str| created.iter().filter(|n| n.contains(kernel)).count();
        assert_eq!(
            (
                per_kernel("qwen4_gdn_prepare"),
                per_kernel("qwen4_window_conv"),
                after.created_serving - first.created_serving,
            ),
            (0, 0, 0),
            "pipelines built for new pass lengths: {created:?}"
        );
    }
}

mod splash_kernel_upgrade_tests {
    use crate::tests::bf16_rows;
    use crate::tests::gate_row;
    use crate::tests::q8_bank;
    use crate::tests::row;
    use crate::tests::stack_rows;
    use mlx_core::array::DType;
    use mlx_core::array::MxArray;
    use mlx_core::models::qwen4_exp::math::metal::routed_shared_experts;
    use mlx_core::models::qwen4_exp::math::metal::rows;
    use mlx_core::models::qwen4_exp::weights::Weight;
    use std::sync::Arc;

    fn xorshift(mut seed: u32) -> impl FnMut() -> u32 {
        move || {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            seed
        }
    }

    fn q8_bank_scaled(
        n: usize,
        k: usize,
        inv_scale: f32,
        next: &mut impl FnMut() -> u32,
    ) -> Weight {
        let codes: Vec<u32> = (0..n * k / 4).map(|_| next()).collect();
        let scales: Vec<f32> = (0..n * k / 32)
            .map(|_| (next() % 97 + 1) as f32 / inv_scale)
            .collect();
        let biases: Vec<f32> = scales
            .iter()
            .map(|s| -s * (64 + next() % 129) as f32)
            .collect();
        Weight {
            values: MxArray::from_uint32(&codes, &[n as i64, (k / 4) as i64]).unwrap(),
            dense_bf16: None,
            scales: Some(
                MxArray::from_float32(&scales, &[n as i64, (k / 32) as i64])
                    .unwrap()
                    .astype(DType::Float16)
                    .unwrap(),
            ),
            biases: Some(
                MxArray::from_float32(&biases, &[n as i64, (k / 32) as i64])
                    .unwrap()
                    .astype(DType::Float16)
                    .unwrap(),
            ),
            group: 32,
            bits: 8,
            mode: "affine".into(),
            q8_symmetric_128: false,
            qlinear: None,
        }
    }

    fn expert_banks_dims(
        experts: usize,
        h: usize,
        m: usize,
        gate_bits: usize,
        down_bits: usize,
        next: &mut impl FnMut() -> u32,
    ) -> ([Arc<Weight>; 3], [Arc<Weight>; 3]) {
        // Realistic zero-centered Qwen3.8-Flash-Next weight distributions (~1/sqrt(K))
        // so gate/up/SwiGLU/down activations have real transformer O(1..3) magnitudes.
        let mut bank = |e: usize, n: usize, k: usize, bits: usize, affine: bool| {
            let values: Vec<u32> = (0..e * n * k * bits / 32).map(|_| next()).collect();
            let q_mid = ((1u32 << bits) as f32 - 1.0) * 0.5;
            let (scales, biases) = if affine {
                let target_std = 1.0 / (k as f32).sqrt();
                let q_std = ((1u32 << bits) as f32) / 3.464;
                let base_s = target_std / q_std;
                let count = e * n * k / 32;
                let mut s_vals = Vec::with_capacity(count);
                let mut b_vals = Vec::with_capacity(count);
                for _ in 0..count {
                    let s = base_s * (0.5 + (next() % 100) as f32 / 100.0);
                    let sf = half::f16::from_f32(s);
                    let bf = half::f16::from_f32(-sf.to_f32() * q_mid);
                    s_vals.push(sf.to_bits());
                    b_vals.push(bf.to_bits());
                }
                (
                    MxArray::from_float16(&s_vals, &[(e * n) as i64, (k / 32) as i64]).unwrap(),
                    MxArray::from_float16(&b_vals, &[(e * n) as i64, (k / 32) as i64]).unwrap(),
                )
            } else {
                // K-quant (`q4k`/`q5k`): `w = (d * sc) * q - (dmin * m)`.
                // Set `m == sc` and `dmin ~= d * q_mid` so each group is zero-centered.
                let target_std = 1.0 / (k as f32).sqrt();
                let q_std = ((1u32 << bits) as f32) / 3.464;
                let base_d = target_std / (q_std * 8.0);
                let n_groups = e * n * (k / 32);
                let mut sm_vals = Vec::with_capacity(n_groups * 2);
                for _ in 0..n_groups {
                    let sc = (next() % 15 + 1) as u8;
                    let m_code = sc;
                    sm_vals.push(sc);
                    sm_vals.push(m_code);
                }
                let n_super = e * n * (k / 256);
                let mut dm_vals = Vec::with_capacity(n_super * 2);
                for _ in 0..n_super {
                    let d = base_d * (0.5 + (next() % 100) as f32 / 100.0);
                    let df = half::f16::from_f32(d);
                    let dmin = half::f16::from_f32(df.to_f32() * q_mid);
                    dm_vals.push(df.to_bits());
                    dm_vals.push(dmin.to_bits());
                }
                (
                    MxArray::from_uint8(&sm_vals, &[(e * n) as i64, (k / 16) as i64]).unwrap(),
                    MxArray::from_float16(&dm_vals, &[(e * n) as i64, (k / 128) as i64]).unwrap(),
                )
            };
            Arc::new(Weight {
                dense_bf16: None,
                values: MxArray::from_uint32(&values, &[(e * n) as i64, (k * bits / 32) as i64])
                    .unwrap(),
                scales: Some(scales),
                biases: Some(biases),
                group: 32,
                bits: bits as i32,
                mode: if affine {
                    "affine"
                } else if bits == 4 {
                    "q4k"
                } else {
                    "q5k"
                }
                .into(),
                q8_symmetric_128: false,
                qlinear: None,
            })
        };
        (
            [
                bank(experts, m, h, gate_bits, false),
                bank(experts, m, h, gate_bits, false),
                bank(experts, h, m, down_bits, true),
            ],
            [
                bank(1, m, h, 8, true),
                bank(1, m, h, 8, true),
                bank(1, h, m, 8, true),
            ],
        )
    }

    fn f32_bits(a: &MxArray) -> Vec<u32> {
        a.astype(DType::Float32)
            .unwrap()
            .to_float32()
            .unwrap()
            .iter()
            .map(|v| v.to_bits())
            .collect()
    }

    fn bf16_ulp_dist(a: f32, b: f32) -> u32 {
        let to_ord = |v: f32| -> u16 {
            let bits = ((v.to_bits() + 0x7fff + ((v.to_bits() >> 16) & 1)) >> 16) as u16;
            if (bits & 0x8000) != 0 {
                !bits
            } else {
                bits | 0x8000
            }
        };
        to_ord(a).abs_diff(to_ord(b)) as u32
    }

    fn assert_close_bf16(
        got: &MxArray,
        want: &MxArray,
        max_tol: f32,
        max_rel_tol: Option<f32>,
        what: &str,
    ) {
        let g = got.astype(DType::Float32).unwrap().to_float32().unwrap();
        let w = want.astype(DType::Float32).unwrap().to_float32().unwrap();
        assert_eq!(g.len(), w.len(), "{what}: length mismatch");
        let mut max_diff = 0.0f32;
        let mut max_rel = 0.0f32;
        let mut max_ulp = 0u32;
        let mut worst_idx = 0usize;
        for (i, (&gv, &wv)) in g.iter().zip(w.iter()).enumerate() {
            assert!(
                gv.is_finite() && wv.is_finite(),
                "{what}: non-finite at {i}: got={gv} want={wv}"
            );
            let d = (gv - wv).abs();
            let rel = d / wv.abs().max(1.0);
            let ulp = bf16_ulp_dist(gv, wv);
            if d > max_diff {
                max_diff = d;
                worst_idx = i;
            }
            if rel > max_rel {
                max_rel = rel;
            }
            if ulp > max_ulp {
                max_ulp = ulp;
            }
        }
        assert!(
            max_diff <= max_tol && max_rel_tol.is_none_or(|tol| max_rel <= tol),
            "{what}: max_abs_diff={max_diff} (tol {max_tol}) at {worst_idx} (got={} want={}, max_rel={max_rel:.5} (tol {max_rel_tol:?}), max_ulp={max_ulp})",
            g[worst_idx],
            w[worst_idx]
        );
    }

    /// Upgrade 1: Deleting the scalar `ROWS > 4` fallback and tiling `TILE ∈ {1, 4}`
    /// preserves 0-ULP bit-exact parity across ALL `R = 1..=16` for `dense_decode_rows`,
    /// `mixer_act_rows`, and `hyper_up_rows`.
    #[test]
    fn tiled_decode_rows_preserve_m1_bits_up_to_16() {
        if !mlx_core::engine::persistence::compiled_forward_backend_available() {
            return;
        }
        let mut next = xorshift(0x51a7_beef);
        let dense_w = q8_bank(320, 2560, &mut next);
        let tail_w = q8_bank(20, 288, &mut next);
        let down = q8_bank(320, 10240, &mut next);
        let up = q8_bank(10240, 320, &mut next);

        for r in [1i64, 2, 3, 4, 5, 7, 8, 9, 11, 16] {
            for (tag, w, k) in [("fast", &dense_w, 2560i64), ("tail", &tail_w, 288i64)] {
                let x = bf16_rows(r, k, 1. / 256., 2., &mut next);
                let (s, b) = (w.scales.as_ref().unwrap(), w.biases.as_ref().unwrap());
                let singles: Vec<MxArray> = (0..r)
                    .map(|j| {
                        mlx_core::kernels::qwen4::metal::dense_decode(&row(&x, j), &w.values, s, b)
                            .unwrap()
                            .unwrap()
                    })
                    .collect();
                let got = rows::dense_decode(w, &x).unwrap().unwrap();
                assert_eq!(
                    f32_bits(&got),
                    f32_bits(&stack_rows(&singles)),
                    "dense_decode_rows {tag} R={r} must be 0-ULP bit-exact to M=1"
                );
            }

            let mix_x = bf16_rows(r, 10240, 1. / 256., 2., &mut next);
            let (ds, db) = (down.scales.as_ref().unwrap(), down.biases.as_ref().unwrap());
            let mix_singles: Vec<MxArray> = (0..r)
                .map(|j| {
                    mlx_core::kernels::qwen4::metal::decode_mixer_act(
                        &row(&mix_x, j),
                        &down.values,
                        ds,
                        db,
                    )
                    .unwrap()
                    .unwrap()
                })
                .collect();
            let mix_got = rows::mixer_act(&down, &mix_x).unwrap().unwrap();
            assert_eq!(
                f32_bits(&mix_got),
                f32_bits(&stack_rows(&mix_singles)),
                "mixer_act_rows R={r} must be 0-ULP bit-exact to M=1"
            );

            let hu_x = bf16_rows(r, 320, 1. / 64., 8., &mut next);
            let normed = bf16_rows(r, 10240, 1. / 128., 4., &mut next);
            let (us, ub) = (up.scales.as_ref().unwrap(), up.biases.as_ref().unwrap());
            let hu_singles: Vec<MxArray> = (0..r)
                .map(|j| {
                    mlx_core::kernels::qwen4::metal::hyper_up(
                        &row(&hu_x, j),
                        &up.values,
                        us,
                        ub,
                        &row(&normed, j),
                    )
                    .unwrap()
                    .unwrap()
                })
                .collect();
            let hu_got = rows::hyper_up(&up, &hu_x, &normed).unwrap().unwrap();
            assert_eq!(
                f32_bits(&hu_got),
                f32_bits(&stack_rows(&hu_singles)),
                "hyper_up_rows R={r} must be 0-ULP bit-exact to M=1"
            );
        }
    }

    /// Upgrade 1+3 Zero-JIT `pipeline_counter` test: warm `R=1` & `R=2`, then step
    /// `R ∈ {3, 4, 5, 7, 8, 9, 11, 16}` across `dense_decode_rows`, `mixer_act_rows`,
    /// `hyper_up_rows`, `routed_shared_experts_rows` -> assert 0 new JIT pipelines
    /// built for `R = 3..16`!
    #[cfg(target_os = "macos")]
    #[test]
    fn row_batched_kernels_build_zero_new_jit_pipelines_for_r_3_to_16() {
        const NAME: &str = "math::tests::splash_kernel_upgrade_tests::row_batched_kernels_build_zero_new_jit_pipelines_for_r_3_to_16";
        if !mlx_core::engine::persistence::compiled_forward_backend_available()
            || !mlx_core::test_support::in_own_process(NAME)
        {
            return;
        }
        assert!(
            mlx_core::engine::pipeline_counter::install(),
            "pipeline counter must install in isolated test process"
        );
        let mut next = xorshift(0x1234_5678);
        let dense_w = q8_bank(640, 2560, &mut next);
        let down = q8_bank(320, 10240, &mut next);
        let up = q8_bank(10240, 320, &mut next);
        let experts = 12usize;
        let (banks, shared) = expert_banks_dims(experts, 2560, 640, 4, 5, &mut next);

        let all_rs = [1i64, 2, 3, 4, 5, 7, 8, 9, 11, 16];
        struct PassInputs {
            r: i64,
            x_2560: MxArray,
            x_10240: MxArray,
            x_320: MxArray,
            normed: MxArray,
            ids: MxArray,
            scores: MxArray,
            shared_gate: MxArray,
        }
        let passes: Vec<PassInputs> = all_rs
            .iter()
            .map(|&r| {
                let x_2560 = bf16_rows(r, 2560, 1. / 256., 2., &mut next);
                let x_10240 = bf16_rows(r, 10240, 1. / 256., 2., &mut next);
                let x_320 = bf16_rows(r, 320, 1. / 64., 8., &mut next);
                let normed = bf16_rows(r, 10240, 1. / 128., 4., &mut next);
                let raw_ids: Vec<u32> = (0..r * 10).map(|i| (i as u32) % experts as u32).collect();
                let ids = MxArray::from_uint32(&raw_ids, &[r * 10]).unwrap();
                let raw_scores: Vec<f32> = (0..r * 10)
                    .map(|_| (next() % 19 + 1) as f32 / 100.)
                    .collect();
                let scores = MxArray::from_float32(&raw_scores, &[1, r, 10])
                    .unwrap()
                    .astype(DType::BFloat16)
                    .unwrap();
                let shared_gate = bf16_rows(r, 1, 1. / 64., 8., &mut next);
                MxArray::eval_arrays(&[
                    &x_2560,
                    &x_10240,
                    &x_320,
                    &normed,
                    &ids,
                    &scores,
                    &shared_gate,
                ])
                .unwrap();
                PassInputs {
                    r,
                    x_2560,
                    x_10240,
                    x_320,
                    normed,
                    ids,
                    scores,
                    shared_gate,
                }
            })
            .collect();

        // Eval weights up front so only dispatch pipelines are counted.
        MxArray::eval_arrays(&[
            &dense_w.values,
            dense_w.scales.as_ref().unwrap(),
            dense_w.biases.as_ref().unwrap(),
            &down.values,
            down.scales.as_ref().unwrap(),
            down.biases.as_ref().unwrap(),
            &up.values,
            up.scales.as_ref().unwrap(),
            up.biases.as_ref().unwrap(),
        ])
        .unwrap();

        let run_dense_mix_hu = |p: &PassInputs| {
            let a = rows::dense_decode(&dense_w, &p.x_2560).unwrap().unwrap();
            let b = rows::mixer_act(&down, &p.x_10240).unwrap().unwrap();
            let c = rows::hyper_up(&up, &p.x_320, &p.normed).unwrap().unwrap();
            MxArray::eval_arrays(&[&a, &b, &c]).unwrap();
        };
        let run_moe = |p: &PassInputs| {
            let o = rows::routed_shared_experts(
                &p.x_2560,
                &p.ids,
                &p.scores,
                &banks,
                &shared,
                &p.shared_gate,
            )
            .unwrap()
            .unwrap();
            MxArray::eval_arrays(&[&o]).unwrap();
        };

        // Warm R=1 & R=2 for dense_decode/mixer_act/hyper_up (TILE in {1, 4}),
        // and R=1..=4 for routed_shared_experts (SG_ROWS = min(R, 4)).
        for p in &passes[..2] {
            run_dense_mix_hu(p);
        }
        for p in &passes[..4] {
            run_moe(p);
        }

        // Part 1: dense_decode_rows, mixer_act_rows, hyper_up_rows build ZERO pipelines for R=3..16.
        let before_dmh = mlx_core::engine::pipeline_counter::read().expect("installed");
        let _ = ::metal::pipeline_counter::drain_serving();
        let mut created_dmh = Vec::new();
        for p in &passes[2..] {
            run_dense_mix_hu(p);
            created_dmh.extend(
                ::metal::pipeline_counter::drain_serving()
                    .into_iter()
                    .map(|c| format!("R={}:{}", p.r, c.name)),
            );
        }
        let after_dmh = mlx_core::engine::pipeline_counter::read().expect("installed");
        assert_eq!(
            after_dmh.created_serving - before_dmh.created_serving,
            0,
            "dense_decode/mixer_act/hyper_up built pipelines for R=3..16: {created_dmh:?}"
        );

        // Part 2: routed_shared_experts_rows warms once at R=5 (AOT Qwen4GroupedMoe
        // on NAX, or the device-space gate down variant on non-NAX), then builds
        // ZERO new pipelines (JIT or AOT) across R={7,8,9,11,16}.
        let _ = ::metal::pipeline_counter::drain_serving();
        let mut created_after_r5 = Vec::new();
        let mut after_r5_count = 0u32;
        for p in &passes[4..] {
            let before_step = mlx_core::engine::pipeline_counter::read().expect("installed");
            run_moe(p);
            let after_step = mlx_core::engine::pipeline_counter::read().expect("installed");
            let step_names: Vec<String> = ::metal::pipeline_counter::drain_serving()
                .into_iter()
                .map(|c| c.name)
                .collect();
            if p.r >= 7 {
                after_r5_count += after_step.created_serving - before_step.created_serving;
                created_after_r5.extend(step_names);
            }
        }
        assert_eq!(
            after_r5_count, 0,
            "routed_shared_experts_rows built extra pipelines after R=5 (R=7..16): {created_after_r5:?}"
        );
    }

    /// Regression for odd-offset BF16 `shared_gate` slices (`offset() % 4 == 2`)
    /// bound in Metal `constant` address space for `R = 1..=4`: both lazy and
    /// already-evaluated `slice_axis(1, 1, 1 + r)` views must match a 0-offset
    /// contiguous `shared_gate` bit-for-bit across `routed_shared_experts` and
    /// `routed_shared_experts_rows`.
    #[test]
    fn routed_shared_experts_handles_odd_offset_bf16_shared_gate_slices() {
        if !mlx_core::engine::persistence::compiled_forward_backend_available() {
            return;
        }
        let mut next = xorshift(0x0dd0_f5e7);
        let experts = 12usize;
        let (banks, shared) = expert_banks_dims(experts, 2560, 640, 4, 8, &mut next);

        let wide_vals = [0.25f32, -6.84375, 1.75, -2.5, 3.125, -0.5, 0.875];
        let wide_gate = MxArray::from_float32(&wide_vals, &[1, wide_vals.len() as i64, 1])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
        MxArray::eval_arrays(&[&wide_gate]).unwrap();

        for r in 1i64..=4 {
            let x = bf16_rows(r, 2560, 1. / 256., 2., &mut next);
            let raw_ids: Vec<u32> = (0..r * 10).map(|i| (i as u32) % experts as u32).collect();
            let ids = MxArray::from_uint32(&raw_ids, &[r * 10]).unwrap();
            let raw_scores: Vec<f32> = (0..r * 10)
                .map(|_| (next() % 19 + 1) as f32 / 100.)
                .collect();
            let scores = MxArray::from_float32(&raw_scores, &[1, r, 10])
                .unwrap()
                .astype(DType::BFloat16)
                .unwrap();

            // Reference: 0-offset contiguous gate holding `wide_vals[1..1+r]`.
            let aligned_gate = MxArray::from_float32(&wide_vals[1..(1 + r as usize)], &[1, r, 1])
                .unwrap()
                .astype(DType::BFloat16)
                .unwrap();
            let want =
                rows::routed_shared_experts(&x, &ids, &scores, &banks, &shared, &aligned_gate)
                    .unwrap()
                    .expect("aligned reference routed_shared_experts_rows");

            // 1. Lazy odd-offset slice (offset is 0 before Slice::eval_gpu, 2 bytes after).
            let lazy_odd_gate = wide_gate.slice_axis(1, 1, 1 + r).unwrap();
            let got_lazy =
                rows::routed_shared_experts(&x, &ids, &scores, &banks, &shared, &lazy_odd_gate)
                    .unwrap()
                    .expect("lazy odd-offset routed_shared_experts_rows");
            assert_eq!(
                f32_bits(&got_lazy),
                f32_bits(&want),
                "lazy odd-offset BF16 shared_gate slice R={r} must match aligned reference bit-for-bit"
            );

            // 2. Already-evaluated odd-offset slice (`offset() == 2`).
            let eval_odd_gate = wide_gate.slice_axis(1, 1, 1 + r).unwrap();
            MxArray::eval_arrays(&[&eval_odd_gate]).unwrap();
            let got_eval =
                rows::routed_shared_experts(&x, &ids, &scores, &banks, &shared, &eval_odd_gate)
                    .unwrap()
                    .expect("evaluated odd-offset routed_shared_experts_rows");
            assert_eq!(
                f32_bits(&got_eval),
                f32_bits(&want),
                "evaluated odd-offset BF16 shared_gate slice R={r} must match aligned reference bit-for-bit"
            );

            // Also verify the R=1 single-row entrypoint directly.
            if r == 1 {
                let got_single =
                    routed_shared_experts(&x, &ids, &scores, &banks, &shared, &eval_odd_gate)
                        .unwrap()
                        .expect("evaluated odd-offset single-row routed_shared_experts");
                assert_eq!(
                    f32_bits(&got_single),
                    f32_bits(&want),
                    "single-row odd-offset BF16 shared_gate slice must match aligned reference bit-for-bit"
                );
            }
        }
    }

    /// Upgrade 2: AOT `qwen4_q8_nax_m8` / `qwen4_q8_nax_m16` parity across
    /// `R ∈ {3, 5, 7, 8, 9, 12, 16}` and all key Flash-Next shapes (including split-K
    /// small-N shapes `320, 640` and non-split-K shapes `2560, 10240`).
    #[test]
    fn aot_dense_nax_m8_m16_matches_dense_decode() {
        if !mlx_core::engine::persistence::compiled_forward_backend_available()
            || !unsafe { mlx_sys::mlx_metal_is_nax_available() }
        {
            return;
        }
        let mut next = xorshift(0xa07d_e5e5);
        for (n, k) in [
            (320usize, 10240usize),
            (640, 2560),
            (2560, 640),
            (2560, 2560),
            (10240, 320),
        ] {
            // Scale weights by ~1/sqrt(K) so outputs are realistic O(1..5) magnitudes.
            let inv_scale = 16384. * ((k as f32) / 2560.).sqrt().max(1.);
            let w = q8_bank_scaled(n, k, inv_scale, &mut next);
            let (s, b) = (w.scales.as_ref().unwrap(), w.biases.as_ref().unwrap());
            for r in [3i64, 5, 7, 8, 9, 12, 16] {
                let x = bf16_rows(r, k as i64, 1. / 256., 2., &mut next);
                let got = mlx_core::kernels::qwen4::metal::dense_nax(&x, &w.values, s, b)
                    .unwrap()
                    .expect("AOT dense_nax must admit 64-aligned Q8_0 on NAX hardware");
                let got_repeat = mlx_core::kernels::qwen4::metal::dense_nax(&x, &w.values, s, b)
                    .unwrap()
                    .unwrap();
                assert_eq!(
                    f32_bits(&got),
                    f32_bits(&got_repeat),
                    "qwen4_dense_nax must be bit-deterministic for N={n} K={k} R={r}"
                );
                let want = mlx_core::kernels::qwen4::metal::dense_decode_rows(&x, &w.values, s, b)
                    .unwrap()
                    .unwrap();
                assert_eq!(*got.shape().unwrap(), [1, r, n as i64]);
                assert_eq!(got.dtype().unwrap(), DType::BFloat16);
                assert_close_bf16(
                    &got,
                    &want,
                    0.125,
                    None,
                    &format!("qwen4_dense_nax N={n} K={k} R={r}"),
                );
                // Also exercise non-zero-offset sliced input (`offset % 16 != 0` possible).
                if r == 7 && n == 640 {
                    let wider = bf16_rows(r + 2, k as i64, 1. / 256., 2., &mut next);
                    let sliced = wider.slice_axis(1, 1, 1 + r).unwrap();
                    let got_s =
                        mlx_core::kernels::qwen4::metal::dense_nax(&sliced, &w.values, s, b)
                            .unwrap()
                            .unwrap();
                    let want_s = mlx_core::kernels::qwen4::metal::dense_decode_rows(
                        &sliced, &w.values, s, b,
                    )
                    .unwrap()
                    .unwrap();
                    assert_close_bf16(&got_s, &want_s, 0.125, None, "qwen4_dense_nax sliced R=7");
                }
            }
        }
    }

    /// Symmetric Q8_0 NAX matmul (`qwen4_q8_sym_nax_m16`) parity against
    /// `mlx_quantized_matmul` across `M ∈ {3, 4, 5, 8, 12, 16}`,
    /// `K ∈ {2048, 2560}`, `N ∈ {2048, 8192}`, tail `N` not divisible by 128
    /// (`2112`, `2000`), and extreme/tiny FP16 scales (subnormal `0x0001`,
    /// `1e-4`, `0.0`, and large scales `1024.0`/`4096.0` that would overflow
    /// `half` weight staging).
    #[test]
    fn aot_dense_sym_nax_m16_matches_quantized_matmul() {
        if !mlx_core::engine::persistence::compiled_forward_backend_available()
            || !unsafe { mlx_sys::mlx_metal_is_nax_available() }
        {
            return;
        }
        let qmm_ref = |x: &MxArray, w: &MxArray, s: &MxArray, b: &MxArray| -> MxArray {
            let handle = unsafe {
                mlx_sys::mlx_quantized_matmul(
                    x.as_raw_ptr(),
                    w.as_raw_ptr(),
                    s.as_raw_ptr(),
                    b.as_raw_ptr(),
                    true,
                    32,
                    8,
                    c"affine".as_ptr(),
                )
            };
            MxArray::from_handle(handle, "qmm_ref")
                .unwrap()
                .astype(DType::BFloat16)
                .unwrap()
        };
        let mut next = xorshift(0x5a1e_9816);
        let make_sym_q8 = |n: usize, k: usize, inv_scale: f32, next: &mut dyn FnMut() -> u32| {
            let codes: Vec<u32> = (0..n * k / 4).map(|_| next()).collect();
            let s_f16: Vec<u16> = (0..n * k / 32)
                .map(|_| half::f16::from_f32((next() % 97 + 1) as f32 / inv_scale).to_bits())
                .collect();
            let b_f16: Vec<u16> = s_f16
                .iter()
                .map(|&bits| {
                    let sf = half::f16::from_bits(bits).to_f32();
                    half::f16::from_f32(-128.0 * sf).to_bits()
                })
                .collect();
            let w = MxArray::from_uint32(&codes, &[n as i64, (k / 4) as i64]).unwrap();
            let s = MxArray::from_float16(&s_f16, &[n as i64, (k / 32) as i64]).unwrap();
            let b = MxArray::from_float16(&b_f16, &[n as i64, (k / 32) as i64]).unwrap();
            (w, s, b)
        };

        for (n, k) in [
            (2048usize, 2048usize),
            (8192, 2048),
            (2048, 2560),
            (8192, 2560),
            (2112, 2048), // 64-aligned tail not divisible by 128
            (2000, 2048), // unaligned tail not divisible by 64 or 128
        ] {
            let inv_scale = 16384. * ((k as f32) / 2048.).sqrt().max(1.);
            let (w, s, b) = make_sym_q8(n, k, inv_scale, &mut next);
            for r in [3i64, 4, 5, 8, 12, 16] {
                let x = bf16_rows(r, k as i64, 1. / 256., 2., &mut next);
                let got = mlx_core::kernels::qwen4::metal::dense_sym_nax(&x, &w, &s)
                    .unwrap()
                    .expect("AOT dense_sym_nax must admit symmetric Q8_0 on NAX hardware");
                let got_repeat = mlx_core::kernels::qwen4::metal::dense_sym_nax(&x, &w, &s)
                    .unwrap()
                    .unwrap();
                assert_eq!(
                    f32_bits(&got),
                    f32_bits(&got_repeat),
                    "qwen4_q8_sym_nax_m16 must be bit-deterministic for N={n} K={k} R={r}"
                );
                let want = qmm_ref(&x, &w, &s, &b);
                assert_eq!(*got.shape().unwrap(), [1, r, n as i64]);
                assert_eq!(got.dtype().unwrap(), DType::BFloat16);
                // Outputs reach |y| ~ 70 (1 BF16 ULP = 0.5): <= 1 ULP abs and <= 2% rel.
                assert_close_bf16(
                    &got,
                    &want,
                    0.5,
                    Some(0.02),
                    &format!("qwen4_q8_sym_nax_m16 N={n} K={k} R={r}"),
                );
                // Exercise Weight::linear routing for symmetric Q8_0 at M=4 (B=1 verify).
                if r == 4 && n == 2048 && k == 2048 {
                    let weight = Weight {
                        values: w.clone(),
                        dense_bf16: None,
                        scales: Some(s.clone()),
                        biases: Some(b.clone()),
                        group: 32,
                        bits: 8,
                        mode: "affine".into(),
                        q8_symmetric_128: true,
                        qlinear: None,
                    };
                    let via_linear = weight.linear(&x).unwrap();
                    assert_eq!(
                        f32_bits(&via_linear),
                        f32_bits(&got),
                        "Weight::linear must dispatch symmetric Q8_0 N=2048 M=4 to dense_sym_nax"
                    );
                }
                // Non-zero-offset sliced input.
                if r == 5 && n == 2112 {
                    let wider = bf16_rows(r + 2, k as i64, 1. / 256., 2., &mut next);
                    let sliced = wider.slice_axis(1, 1, 1 + r).unwrap();
                    let got_s = mlx_core::kernels::qwen4::metal::dense_sym_nax(&sliced, &w, &s)
                        .unwrap()
                        .unwrap();
                    let want_s = qmm_ref(&sliced, &w, &s, &b);
                    assert_close_bf16(
                        &got_s,
                        &want_s,
                        0.5,
                        Some(0.02),
                        "qwen4_q8_sym_nax_m16 sliced R=5 tail N=2112",
                    );
                }
            }
        }

        // Extreme and tiny FP16 scales:
        // - `0x0001` (min positive FP16 subnormal ~5.96e-8)
        // - `0.0` (zero scale)
        // - `1e-4` (small normal)
        // - `1024.0` and `4096.0` (where `-128 * scale` exceeds FP16 max 65504,
        //   proving bfloat Ws staging avoids FP16 overflow completely).
        let (n, k, r) = (256usize, 256usize, 4i64);
        let codes: Vec<u32> = (0..n * k / 4).map(|_| next()).collect();
        let scale_palette: [u16; 5] = [
            0x0001, // FP16 min subnormal ~5.9604645e-8
            0x0000, // 0.0
            half::f16::from_f32(1e-4).to_bits(),
            half::f16::from_f32(1024.0).to_bits(),
            half::f16::from_f32(4096.0).to_bits(),
        ];
        // Assign one scale magnitude per output row so large scales don't swamp tiny rows.
        let mut s_f16 = Vec::with_capacity(n * (k / 32));
        for row in 0..n {
            let bits = scale_palette[row % scale_palette.len()];
            for _ in 0..(k / 32) {
                s_f16.push(bits);
            }
        }
        let w = MxArray::from_uint32(&codes, &[n as i64, (k / 4) as i64]).unwrap();
        let s = MxArray::from_float16(&s_f16, &[n as i64, (k / 32) as i64]).unwrap();
        let x = bf16_rows(r, k as i64, 1. / 64., 1., &mut next);
        let got = mlx_core::kernels::qwen4::metal::dense_sym_nax(&x, &w, &s)
            .unwrap()
            .expect("dense_sym_nax must support extreme FP16 scales");
        let got_f32 = got.astype(DType::Float32).unwrap().to_float32().unwrap();
        let x_f32 = x.astype(DType::Float32).unwrap().to_float32().unwrap();

        // Exact FP32 reference: w_deq[row, col] = (int8(q - 128)) * f16(s[row, col/32]).
        for rr in 0..r as usize {
            for row in 0..n {
                let sf = half::f16::from_bits(scale_palette[row % scale_palette.len()]).to_f32();
                let mut ref_sum = 0.0f32;
                for word_idx in 0..(k / 4) {
                    let word = codes[row * (k / 4) + word_idx];
                    for b_i in 0..4 {
                        let q = ((word >> (b_i * 8)) & 0xFF) as i32 - 128;
                        let col = word_idx * 4 + b_i;
                        ref_sum += (q as f32 * sf) * x_f32[rr * k + col];
                    }
                }
                let got_val = got_f32[rr * n + row];
                assert!(
                    got_val.is_finite(),
                    "extreme scale output must stay finite at r={rr} row={row} scale={sf}: got={got_val}"
                );
                if sf == 0.0 {
                    assert_eq!(got_val, 0.0, "zero scale must produce exact 0.0");
                } else {
                    let ref_abs = ref_sum.abs().max(sf * 16.0);
                    let rel = (got_val - ref_sum).abs() / ref_abs;
                    assert!(
                        rel <= 0.05,
                        "extreme scale mismatch at r={rr} row={row} scale={sf}: got={got_val} ref={ref_sum} rel={rel}"
                    );
                }
            }
        }
    }

    /// Upgrade 3: AOT `Qwen4GroupedMoe` parity across `R ∈ {5, 8, 9, 12, 16}`,
    /// all 4 `(gate_bits, down_bits)` formats, both `BF16` and `F32` scores,
    /// missing-slot sentinel `id == E`, halfway sigmoid `-6.84375`, and routing
    /// patterns hitting `0, 1, 2, 3, 8, 9, 16` hits/expert.
    #[test]
    fn aot_grouped_moe_matches_single_row_reference() {
        if !mlx_core::engine::persistence::compiled_forward_backend_available()
            || !unsafe { mlx_sys::mlx_metal_is_nax_available() }
        {
            return;
        }
        let mut next = xorshift(0x90e4_a077);
        let experts = 24usize;

        // 1. All 4 (gate_bits, down_bits) formats + BF16/F32 scores + missing sentinel + halfway sigmoid
        //    across R ∈ {5, 8, 9, 12, 16} with explicit hit counts covering 0, 1, 2, 3, 8, 9, 16!
        for (gate_bits, down_bits) in [(4usize, 5usize), (4, 8), (5, 5), (5, 8)] {
            let (banks, shared) =
                expert_banks_dims(experts, 2560, 640, gate_bits, down_bits, &mut next);
            for r in [5i64, 8, 9, 12, 16] {
                let x = bf16_rows(r, 2560, 1. / 256., 2., &mut next);
                // Construct routing table exercising 0, 1, 2, 3, 8, 9, 16 hits/expert + sentinel E:
                // - expert 0: hit on every row (R hits -> 5, 8, 9, 12, 16!)
                // - expert 1: hit on min(R, 9) rows (hits 5, 8, 9)
                // - expert 2: hit on min(R, 8) rows (hits 5, 8)
                // - expert 3: hit on 3 rows (NAX threshold = 3)
                // - expert 4: hit on 2 rows (COL threshold = 2)
                // - expert 5: hit on 1 row  (COL threshold = 1)
                // - expert 6: 0 hits (never assigned)
                // - remaining slots: pseudo-random in 7..experts, plus sentinel E at row 1 slot 9!
                let mut selected = vec![0u32; (r * 10) as usize];
                for row in 0..r as usize {
                    selected[row * 10] = 0;
                    selected[row * 10 + 1] = if row < 9 {
                        1
                    } else {
                        7 + (next() % (experts as u32 - 7))
                    };
                    selected[row * 10 + 2] = if row < 8 {
                        2
                    } else {
                        7 + (next() % (experts as u32 - 7))
                    };
                    selected[row * 10 + 3] = if row < 3 {
                        3
                    } else {
                        7 + (next() % (experts as u32 - 7))
                    };
                    selected[row * 10 + 4] = if row < 2 {
                        4
                    } else {
                        7 + (next() % (experts as u32 - 7))
                    };
                    selected[row * 10 + 5] = if row < 1 {
                        5
                    } else {
                        7 + (next() % (experts as u32 - 7))
                    };
                    for slot in 6..10 {
                        selected[row * 10 + slot] = 7 + (next() % (experts as u32 - 7));
                    }
                }
                // Missing-slot sentinels (`id == E`) on multiple rows
                selected[10 + 9] = experts as u32;
                selected[(r as usize - 1) * 10 + 7] = experts as u32;

                let ids = MxArray::from_uint32(&selected, &[r * 10]).unwrap();
                let gates: Vec<f32> = (0..r)
                    .map(|j| {
                        if j == 0 || j == r - 1 {
                            -6.84375
                        } else {
                            (next() % 256) as f32 / 16. - 8.
                        }
                    })
                    .collect();
                let shared_gate = MxArray::from_float32(&gates, &[1, r, 1])
                    .unwrap()
                    .astype(DType::BFloat16)
                    .unwrap();

                for score_type in [DType::BFloat16, DType::Float32] {
                    let raw_scores: Vec<f32> = (0..r * 10)
                        .map(|_| (next() % 19 + 1) as f32 / 100.)
                        .collect();
                    let scores = MxArray::from_float32(&raw_scores, &[1, r, 10])
                        .unwrap()
                        .astype(score_type)
                        .unwrap();

                    let singles: Vec<MxArray> = (0..r)
                        .map(|j| {
                            routed_shared_experts(
                                &row(&x, j),
                                &ids.slice_axis(0, j * 10, j * 10 + 10).unwrap(),
                                &row(&scores, j),
                                &banks,
                                &shared,
                                &gate_row(&shared_gate, j),
                            )
                            .unwrap()
                            .expect("single-row routed/shared reference")
                        })
                        .collect();
                    let want = stack_rows(&singles);
                    let got = rows::routed_shared_experts(
                        &x,
                        &ids,
                        &scores,
                        &banks,
                        &shared,
                        &shared_gate,
                    )
                    .unwrap()
                    .expect("row-batched grouped MoE must admit R>=5");
                    assert_eq!(got.dtype().unwrap(), DType::BFloat16);
                    assert_eq!(*got.shape().unwrap(), [1, r, 2560]);
                    assert_close_bf16(
                        &got,
                        &want,
                        0.125,
                        None,
                        &format!(
                            "Qwen4GroupedMoe gate={gate_bits} down={down_bits} scores={score_type:?} R={r}"
                        ),
                    );
                }
            }
        }

        // 2. Synthetic dims with full E = 512 (exercises all 16 SGs of `qwen4_moe_group` +
        //    runtime H=256, I=64 parameterization) verified against per-row R=1 calls!
        let (banks_512, shared_512) = expert_banks_dims(512, 256, 64, 4, 8, &mut next);
        let r = 11i64;
        let x = bf16_rows(r, 256, 1. / 256., 2., &mut next);
        let boundary_experts = [0u32, 1, 31, 32, 127, 255, 256, 480, 510, 511];
        let mut selected = vec![0u32; (r * 10) as usize];
        for row in 0..r as usize {
            for slot in 0..10 {
                selected[row * 10 + slot] = if slot < 3 {
                    boundary_experts[slot]
                } else {
                    boundary_experts[(row + slot) % boundary_experts.len()]
                };
            }
        }
        selected[3 * 10 + 9] = 512; // missing sentinel at E=512
        let ids = MxArray::from_uint32(&selected, &[r * 10]).unwrap();
        let raw_scores: Vec<f32> = (0..r * 10)
            .map(|_| (next() % 19 + 1) as f32 / 100.)
            .collect();
        let scores = MxArray::from_float32(&raw_scores, &[1, r, 10])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
        let gates: Vec<f32> = (0..r)
            .map(|j| if j == 0 { -6.84375 } else { 0.5 })
            .collect();
        let shared_gate = MxArray::from_float32(&gates, &[1, r, 1])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();

        let pack22 = |x_in: &MxArray, ids_in: &MxArray, sc_in: &MxArray, sg_in: &MxArray| {
            let [rg, ru, rd] = &banks_512;
            let [sg, su, sd] = &shared_512;
            let arrs: [&MxArray; 22] = [
                x_in,
                ids_in,
                sc_in,
                &rg.values,
                rg.scales.as_ref().unwrap(),
                rg.biases.as_ref().unwrap(),
                &ru.values,
                ru.scales.as_ref().unwrap(),
                ru.biases.as_ref().unwrap(),
                &rd.values,
                rd.scales.as_ref().unwrap(),
                rd.biases.as_ref().unwrap(),
                &sg.values,
                sg.scales.as_ref().unwrap(),
                sg.biases.as_ref().unwrap(),
                &su.values,
                su.scales.as_ref().unwrap(),
                su.biases.as_ref().unwrap(),
                &sd.values,
                sd.scales.as_ref().unwrap(),
                sd.biases.as_ref().unwrap(),
                sg_in,
            ];
            mlx_core::kernels::qwen4::metal::grouped_moe(&arrs)
                .unwrap()
                .expect("mlx_qwen4_grouped_moe must admit E=512, H=256, I=64")
        };

        let got_512 = pack22(&x, &ids, &scores, &shared_gate);
        let singles_512: Vec<MxArray> = (0..r)
            .map(|j| {
                pack22(
                    &row(&x, j),
                    &ids.slice_axis(0, j * 10, j * 10 + 10).unwrap(),
                    &row(&scores, j),
                    &gate_row(&shared_gate, j),
                )
            })
            .collect();
        assert_close_bf16(
            &got_512,
            &stack_rows(&singles_512),
            0.125,
            None,
            "Qwen4GroupedMoe E=512 H=256 I=64 R=11 vs R=1",
        );

        // 3. Extreme indirect dispatch paths:
        //    (a) col_tiles == 0 (all active experts hit >= 3 times -> col_gu/col_dn indirect grid 0)
        //    (b) nax_routed == 0 (every active expert hit <= 2 times -> only shared in nax_tiles)
        for (tag, pattern) in [
            (
                "all-nax (col_tiles=0)",
                (0..(r * 10) as usize)
                    .map(|i| (i % 10) as u32)
                    .collect::<Vec<u32>>(),
            ),
            (
                "all-col (nax_routed=0)",
                (0..(r * 10) as usize)
                    .map(|i| (i as u32) % 512)
                    .collect::<Vec<u32>>(),
            ),
        ] {
            let pids = MxArray::from_uint32(&pattern, &[r * 10]).unwrap();
            let got_p = pack22(&x, &pids, &scores, &shared_gate);
            let singles_p: Vec<MxArray> = (0..r)
                .map(|j| {
                    pack22(
                        &row(&x, j),
                        &pids.slice_axis(0, j * 10, j * 10 + 10).unwrap(),
                        &row(&scores, j),
                        &gate_row(&shared_gate, j),
                    )
                })
                .collect();
            assert_close_bf16(
                &got_p,
                &stack_rows(&singles_p),
                0.125,
                None,
                &format!("Qwen4GroupedMoe E=512 {tag}"),
            );
        }
    }

    /// Regression for affine group-32 FP32 cancellation: a small running sum
    /// (`0.25`) followed by a zero-contribution high-magnitude affine group
    /// (`32` activations of `16`, alternating codes `1` and `255`, `scale = 256`,
    /// `bias = -32768`, where `xsum * bias = -16777216` would wipe out `0.25`
    /// if added to `acc` before cancelling `dot * scale`) must preserve `0.25`
    /// bit-for-bit across unsplit dense NAX, split-K dense NAX, and grouped MoE NAX.
    #[test]
    fn affine_q8_cancellation_preserves_small_running_sum_in_dense_and_moe_nax() {
        if !mlx_core::engine::persistence::compiled_forward_backend_available()
            || !unsafe { mlx_sys::mlx_metal_is_nax_available() }
        {
            return;
        }
        let h16 = |v: f32| half::f16::from_f32(v).to_bits();

        // 1. Dense NAX: unsplit (`N=2048, K=64` -> splits=1) and split-K (`N=320, K=1024` -> splits=2),
        //    exercising both `qwen4_q8_nax_m8` (`R=5`) and `qwen4_q8_nax_m16` (`R=9`).
        for (tag, n, k) in [("unsplit", 2048usize, 64usize), ("split-k", 320, 1024)] {
            let n_groups = k / 32;
            let words_per_row = k / 4;
            let mut w_words = vec![0u32; n * words_per_row];
            let mut s_bits = vec![h16(0.0); n * n_groups];
            let mut b_bits = vec![h16(0.0); n * n_groups];
            for row in 0..n {
                // Group 0: code[0] = 1, rest 0, scale = 1, bias = 0 -> contributes +0.25.
                w_words[row * words_per_row] = 1u32;
                s_bits[row * n_groups] = h16(1.0);
                // Group 1: alternating codes 1 and 255, scale = 256, bias = -32768 -> net 0.0.
                for j in 0..8 {
                    w_words[row * words_per_row + 8 + j] = 0xff01_ff01u32;
                }
                s_bits[row * n_groups + 1] = h16(256.0);
                b_bits[row * n_groups + 1] = h16(-32768.0);
            }
            let w = MxArray::from_uint32(&w_words, &[n as i64, words_per_row as i64]).unwrap();
            let s = MxArray::from_float16(&s_bits, &[n as i64, n_groups as i64]).unwrap();
            let b = MxArray::from_float16(&b_bits, &[n as i64, n_groups as i64]).unwrap();

            for r in [5i64, 9] {
                let mut x_vals = vec![0.0f32; (r as usize) * k];
                for row in 0..r as usize {
                    for col in 0..32 {
                        x_vals[row * k + col] = 0.25;
                    }
                    for col in 32..64 {
                        x_vals[row * k + col] = 16.0;
                    }
                }
                let x = MxArray::from_float32(&x_vals, &[1, r, k as i64])
                    .unwrap()
                    .astype(DType::BFloat16)
                    .unwrap();
                let got = mlx_core::kernels::qwen4::metal::dense_nax(&x, &w, &s, &b)
                    .unwrap()
                    .expect("dense_nax must admit cancellation fixture");
                let out = got.astype(DType::Float32).unwrap().to_float32().unwrap();
                assert_eq!(out.len(), (r as usize) * n);
                for (i, &v) in out.iter().enumerate() {
                    assert_eq!(
                        v, 0.25,
                        "dense_nax {tag} R={r} lost running sum 0.25 at idx {i}: got={v}"
                    );
                }
            }
        }

        // 2. Grouped MoE NAX (`E=4, H=256, I=64, R=5, top_k=1`):
        //    Exercises cancellation in BOTH `qwen4_moe_nax_gu` (shared Q8_0 + routed Q4_K)
        //    and `qwen4_moe_nax_dn` (shared Q8_0 + routed Q8_0).
        let (experts, h, m, r) = (4usize, 256usize, 64usize, 5i64);
        let mut x_vals = vec![0.0f32; (r as usize) * h];
        for row in 0..r as usize {
            x_vals[row * h] = 1.0 / 256.0;
            for col in 32..64 {
                x_vals[row * h + col] = 16.0;
            }
        }
        let x = MxArray::from_float32(&x_vals, &[1, r, h as i64])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
        let ids = MxArray::from_uint32(&vec![0u32; r as usize], &[r]).unwrap();

        // Routed Q4_K gate (`rg`) & up (`ru`): expert 0 has 5 hits -> NAX path.
        let mut rg_w = vec![0u32; experts * m * (h * 4 / 32)];
        let mut rg_s = vec![0u8; experts * m * (h / 16)];
        let mut rg_b = vec![h16(0.0); experts * m * (h / 128)];
        let mut ru_w = vec![0u32; experts * m * (h * 4 / 32)];
        let mut ru_s = vec![0u8; experts * m * (h / 16)];
        let mut ru_b = vec![h16(0.0); experts * m * (h / 128)];
        for c in 0..m {
            // Super-block 0 shared (d = 64, dmin = 448):
            //   group 0: sc = 8 (gate) / 1 (up), m = 0 -> gate = 16.0, up = 0.25 (c<32) / 1.0 (c>=32)
            //   group 1: sc = 63, m = 63, q4 = 0,14 alternating -> dot*sc = 14450688, xsum*bi = -14450688
            rg_b[c * 2] = h16(64.0);
            rg_b[c * 2 + 1] = h16(448.0);
            rg_s[c * 16] = 8;
            rg_s[c * 16 + 2] = 63;
            rg_s[c * 16 + 3] = 63;
            rg_w[c * 32] = 8u32;
            for j in 0..4 {
                rg_w[c * 32 + 4 + j] = 0xe0e0_e0e0u32;
            }

            ru_b[c * 2] = h16(64.0);
            ru_b[c * 2 + 1] = h16(448.0);
            ru_s[c * 16] = 1;
            ru_s[c * 16 + 2] = 63;
            ru_s[c * 16 + 3] = 63;
            ru_w[c * 32] = if c < 32 { 1u32 } else { 4u32 };
            for j in 0..4 {
                ru_w[c * 32 + 4 + j] = 0xe0e0_e0e0u32;
            }
        }
        // Routed Q8_0 down (`rd`): group 0 dot = 4.0 * 0.0625 = 0.25, group 1 = net 0.0 cancellation.
        let mut rd_w = vec![0u32; experts * h * (m / 4)];
        let mut rd_s = vec![h16(0.0); experts * h * (m / 32)];
        let mut rd_b = vec![h16(0.0); experts * h * (m / 32)];
        for c in 0..h {
            rd_w[c * 16] = 1u32;
            rd_s[c * 2] = h16(0.0625);
            for j in 0..8 {
                rd_w[c * 16 + 8 + j] = 0xff01_ff01u32;
            }
            rd_s[c * 2 + 1] = h16(256.0);
            rd_b[c * 2 + 1] = h16(-32768.0);
        }

        // Shared Q8_0 gate (`sg`), up (`su`), down (`sd`): exact same cancellation geometry.
        let mut sg_w = vec![0u32; m * (h / 4)];
        let mut sg_s = vec![h16(0.0); m * (h / 32)];
        let mut sg_b = vec![h16(0.0); m * (h / 32)];
        let mut su_w = vec![0u32; m * (h / 4)];
        let mut su_s = vec![h16(0.0); m * (h / 32)];
        let mut su_b = vec![h16(0.0); m * (h / 32)];
        for c in 0..m {
            sg_w[c * 64] = 64u32;
            sg_s[c * 8] = h16(64.0);
            for j in 0..8 {
                sg_w[c * 64 + 8 + j] = 0xff01_ff01u32;
            }
            sg_s[c * 8 + 1] = h16(256.0);
            sg_b[c * 8 + 1] = h16(-32768.0);

            su_w[c * 64] = if c < 32 { 1u32 } else { 4u32 };
            su_s[c * 8] = h16(64.0);
            for j in 0..8 {
                su_w[c * 64 + 8 + j] = 0xff01_ff01u32;
            }
            su_s[c * 8 + 1] = h16(256.0);
            su_b[c * 8 + 1] = h16(-32768.0);
        }
        let mut sd_w = vec![0u32; h * (m / 4)];
        let mut sd_s = vec![h16(0.0); h * (m / 32)];
        let mut sd_b = vec![h16(0.0); h * (m / 32)];
        for c in 0..h {
            sd_w[c * 16] = 1u32;
            sd_s[c * 2] = h16(0.0625);
            for j in 0..8 {
                sd_w[c * 16 + 8 + j] = 0xff01_ff01u32;
            }
            sd_s[c * 2 + 1] = h16(256.0);
            sd_b[c * 2 + 1] = h16(-32768.0);
        }

        let rg_w_a = MxArray::from_uint32(&rg_w, &[(experts * m) as i64, 32]).unwrap();
        let rg_s_a = MxArray::from_uint8(&rg_s, &[(experts * m) as i64, 16]).unwrap();
        let rg_b_a = MxArray::from_float16(&rg_b, &[(experts * m) as i64, 2]).unwrap();
        let ru_w_a = MxArray::from_uint32(&ru_w, &[(experts * m) as i64, 32]).unwrap();
        let ru_s_a = MxArray::from_uint8(&ru_s, &[(experts * m) as i64, 16]).unwrap();
        let ru_b_a = MxArray::from_float16(&ru_b, &[(experts * m) as i64, 2]).unwrap();
        let rd_w_a = MxArray::from_uint32(&rd_w, &[(experts * h) as i64, 16]).unwrap();
        let rd_s_a = MxArray::from_float16(&rd_s, &[(experts * h) as i64, 2]).unwrap();
        let rd_b_a = MxArray::from_float16(&rd_b, &[(experts * h) as i64, 2]).unwrap();
        let sg_w_a = MxArray::from_uint32(&sg_w, &[m as i64, 64]).unwrap();
        let sg_s_a = MxArray::from_float16(&sg_s, &[m as i64, 8]).unwrap();
        let sg_b_a = MxArray::from_float16(&sg_b, &[m as i64, 8]).unwrap();
        let su_w_a = MxArray::from_uint32(&su_w, &[m as i64, 64]).unwrap();
        let su_s_a = MxArray::from_float16(&su_s, &[m as i64, 8]).unwrap();
        let su_b_a = MxArray::from_float16(&su_b, &[m as i64, 8]).unwrap();
        let sd_w_a = MxArray::from_uint32(&sd_w, &[h as i64, 16]).unwrap();
        let sd_s_a = MxArray::from_float16(&sd_s, &[h as i64, 2]).unwrap();
        let sd_b_a = MxArray::from_float16(&sd_b, &[h as i64, 2]).unwrap();

        let scores_zero = MxArray::zeros(&[1, r, 1], Some(DType::BFloat16)).unwrap();
        let scores_one = MxArray::ones(&[1, r, 1], Some(DType::BFloat16)).unwrap();
        let gate_on = MxArray::from_float32(&vec![100.0f32; r as usize], &[1, r, 1])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
        let gate_off = MxArray::from_float32(&vec![-100.0f32; r as usize], &[1, r, 1])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();

        for (tag, sc, sg_in) in [
            ("shared-nax", &scores_zero, &gate_on),
            ("routed-nax", &scores_one, &gate_off),
        ] {
            let arrs: [&MxArray; 22] = [
                &x, &ids, sc, &rg_w_a, &rg_s_a, &rg_b_a, &ru_w_a, &ru_s_a, &ru_b_a, &rd_w_a,
                &rd_s_a, &rd_b_a, &sg_w_a, &sg_s_a, &sg_b_a, &su_w_a, &su_s_a, &su_b_a, &sd_w_a,
                &sd_s_a, &sd_b_a, sg_in,
            ];
            let got = mlx_core::kernels::qwen4::metal::grouped_moe(&arrs)
                .unwrap()
                .expect("grouped_moe must admit cancellation fixture");
            let out = got.astype(DType::Float32).unwrap().to_float32().unwrap();
            assert_eq!(out.len(), (r as usize) * h);
            for (i, &v) in out.iter().enumerate() {
                assert_eq!(
                    v, 0.25,
                    "Qwen4GroupedMoe {tag} lost running sum 0.25 at idx {i}: got={v}"
                );
            }
        }
    }
}
