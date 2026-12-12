pub(crate) use mlx_core::models::qwen3_5::gated_delta::*;
#[allow(unused_imports)]
pub(crate) use napi::bindgen_prelude::{Either, Error, Result};

#[allow(unused_imports)]
pub(crate) use mlx_core::array::{DType, MxArray};
#[allow(unused_imports)]
pub(crate) use mlx_core::nn::Activations;
#[allow(unused_imports)]
pub(crate) use mlx_sys as sys;

#[path = "gdn_deferred_tests.rs"]
mod deferred_tests;
#[cfg(target_os = "macos")]
#[path = "gdn_bf16_gates_tests.rs"]
mod gdn_bf16_gates_tests;

pub(crate) mod tests {
    use super::*;

    /// The env-override parser maps strings → [`GdnKernel`] (tested env-free, race-free).
    #[test]
    fn parse_gdn_kernel_override_semantics() {
        // Default: nothing set.
        assert_eq!(parse_gdn_kernel(None), GdnKernel::Auto);
        // Removed Metal chunked values are unrecognized and use the backend default.
        assert_eq!(parse_gdn_kernel(Some("chunked")), GdnKernel::Auto);
        assert_eq!(parse_gdn_kernel(Some("  CHUNK ")), GdnKernel::Auto);
        // MLX_GDN_KERNEL=chunked_ops selects the device-agnostic ops path (CUDA default).
        assert_eq!(
            parse_gdn_kernel(Some("chunked_ops")),
            GdnKernel::ForceChunkedOps
        );
        assert_eq!(
            parse_gdn_kernel(Some("CHUNKED-OPS")),
            GdnKernel::ForceChunkedOps
        );
        assert_eq!(parse_gdn_kernel(Some("perstep")), GdnKernel::ForcePerStep);
        assert_eq!(parse_gdn_kernel(Some("per-step")), GdnKernel::ForcePerStep);
        assert_eq!(parse_gdn_kernel(Some("Step")), GdnKernel::ForcePerStep);
        // An unrecognized value is Auto, never a silent mode switch.
        assert_eq!(parse_gdn_kernel(Some("garbage")), GdnKernel::Auto);
        assert_eq!(parse_gdn_kernel(Some("")), GdnKernel::Auto);
    }

    fn rand_bf16(shape: &[i64]) -> MxArray {
        rand_f32(shape).astype(DType::BFloat16).unwrap()
    }

    fn rand_f32(shape: &[i64]) -> MxArray {
        MxArray::random_normal(shape, 0.0, 0.3, Some(DType::Float32)).unwrap()
    }

    fn max_abs_diff(a: &MxArray, b: &MxArray) -> f32 {
        let af = a.astype(DType::Float32).unwrap().to_float32().unwrap();
        let bf = b.astype(DType::Float32).unwrap().to_float32().unwrap();
        let av = af.as_ref();
        let bv = bf.as_ref();
        av.iter()
            .zip(bv.iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max)
    }

    /// Largest elementwise distance in f32 ULPs (0 = bit-identical).
    fn max_ulps(a: &MxArray, b: &MxArray) -> u32 {
        let af = a.astype(DType::Float32).unwrap().to_float32().unwrap();
        let bf = b.astype(DType::Float32).unwrap().to_float32().unwrap();
        assert_eq!(af.len(), bf.len());
        // Monotonic integer image of the f32 ordering (negative floats are
        // mirrored), so a bit-pattern difference is a ULP count.
        let ordered = |x: f32| {
            let b = x.to_bits() as i32;
            i64::from(if b < 0 { i32::MIN - b } else { b })
        };
        af.iter()
            .zip(bf.iter())
            .map(|(x, y)| (ordered(*x) - ordered(*y)).unsigned_abs() as u32)
            .max()
            .unwrap_or(0)
    }

    /// Production-shaped random tape: bf16 q/k/v/beta, f32 g, f32 state0.
    fn tape_and_state(
        b: i64,
        hk: i64,
        hv: i64,
        dk: i64,
        dv: i64,
        t: i64,
    ) -> (GdnKernelTape, MxArray) {
        let gate = |dtype: DType| {
            Activations::sigmoid(
                &MxArray::random_normal(&[b, t, hv], 0.0, 1.0, Some(DType::Float32)).unwrap(),
            )
            .unwrap()
            .astype(dtype)
            .unwrap()
        };
        let tape = GdnKernelTape {
            q: rand_bf16(&[b, t, hk, dk]),
            k: rand_bf16(&[b, t, hk, dk]),
            v: rand_bf16(&[b, t, hv, dv]),
            g: gate(DType::Float32),
            // Production beta is model dtype (bf16) while g stays f32.
            beta: gate(DType::BFloat16),
            tiled_heads: hk != hv,
        };
        (tape, rand_f32(&[b, hv, dv, dk]))
    }

    /// Sequential T=1 kernel chain — AR decode, and the replay oracle the
    /// fused dispatch must reproduce bit-for-bit at every accepted prefix.
    /// Returns every per-token `y` plus the final state.
    fn sequential_chain(
        tape: &GdnKernelTape,
        start_state: &MxArray,
        accepted_steps: usize,
    ) -> (Vec<MxArray>, MxArray) {
        let mut state = start_state.clone();
        let mut ys = Vec::with_capacity(accepted_steps);
        for t in 0..accepted_steps as i64 {
            let q_t = tape.q.slice_axis(1, t, t + 1).unwrap();
            let k_t = tape.k.slice_axis(1, t, t + 1).unwrap();
            let v_t = tape.v.slice_axis(1, t, t + 1).unwrap();
            let g_t = tape.g.slice_axis(1, t, t + 1).unwrap();
            let beta_t = tape.beta.slice_axis(1, t, t + 1).unwrap();
            let (y, ns) =
                gated_delta_kernel(&q_t, &k_t, &v_t, &g_t, &beta_t, &state, None).unwrap();
            ys.push(y);
            state = ns;
        }
        state.eval();
        (ys, state)
    }

    fn sequential_replay(
        tape: &GdnKernelTape,
        start_state: &MxArray,
        accepted_steps: usize,
    ) -> MxArray {
        sequential_chain(tape, start_state, accepted_steps).1
    }

    /// The kernel carries the state in the dtype it was handed (`StT`) and
    /// `y` in the activation dtype: an f32 state must come back f32 while
    /// bf16 activations keep `y` bf16, for T=1 and a window alike.
    #[test]
    fn kernel_keeps_state_dtype_and_activation_dtype_apart() {
        let (tape, state0) = tape_and_state(1, 2, 4, 64, 64, 3);
        for t in [1i64, 3] {
            let (y, s) = gated_delta_kernel(
                &tape.q.slice_axis(1, 0, t).unwrap(),
                &tape.k.slice_axis(1, 0, t).unwrap(),
                &tape.v.slice_axis(1, 0, t).unwrap(),
                &tape.g.slice_axis(1, 0, t).unwrap(),
                &tape.beta.slice_axis(1, 0, t).unwrap(),
                &state0,
                None,
            )
            .unwrap();
            assert_eq!(y.dtype().unwrap(), DType::BFloat16, "T={t}");
            assert_eq!(s.dtype().unwrap(), DType::Float32, "T={t}");
        }
        // `None` state zero-inits f32 on the kernel path and the ops path.
        for use_kernel in [true, false] {
            let a = rand_bf16(&[1, 3, 4]);
            let b = rand_bf16(&[1, 3, 4]);
            let a_log = rand_f32(&[4]);
            let dt_bias = rand_f32(&[4]);
            let (y, s) = gated_delta_update(
                &tape.q, &tape.k, &tape.v, &a, &b, &a_log, &dt_bias, None, None, use_kernel, None,
            )
            .unwrap();
            assert_eq!(y.dtype().unwrap(), DType::BFloat16, "kernel={use_kernel}");
            assert_eq!(s.dtype().unwrap(), DType::Float32, "kernel={use_kernel}");
        }
    }

    /// With an f32 carried state the sequential T=1 AR chain over
    /// 8 tokens equals the windowed T=8 verify kernel's final state — and
    /// every `y` row — bit for bit. Production geometry (Hk 16, Hv 48,
    /// Dk = Dv = 128), so the 2-vcol per-step variant is the one exercised.
    #[test]
    fn ar_chain_matches_windowed_kernel_f32() {
        let (b, hk, hv, dk, dv, t) = (1i64, 16i64, 48i64, 128i64, 128i64, 8i64);
        let (tape, state0) = tape_and_state(b, hk, hv, dk, dv, t);
        let (ar_ys, ar_final) = sequential_chain(&tape, &state0, t as usize);
        let (win_y, win_final) = gated_delta_kernel(
            &tape.q, &tape.k, &tape.v, &tape.g, &tape.beta, &state0, None,
        )
        .unwrap();
        win_final.eval();
        let state_ulps = max_ulps(&ar_final, &win_final);
        let ar_y = MxArray::concatenate_many(ar_ys.iter().collect(), Some(1)).unwrap();
        let y_ulps = max_ulps(&ar_y, &win_y);
        eprintln!("AR_VS_WINDOW state_ulps={state_ulps} y_ulps={y_ulps}");
        assert_eq!(
            state_ulps,
            0,
            "f32-carried AR chain must equal the windowed kernel's final state bit-for-bit \
             (max {state_ulps} ulps, max_abs_diff={:.6e})",
            max_abs_diff(&ar_final, &win_final)
        );
        assert_eq!(
            y_ulps, 0,
            "windowed y rows must equal the AR chain's (max {y_ulps} ulps)"
        );
    }

    /// The unfused tail exactly as `GatedDeltaNet::forward` runs it:
    /// `fast::rms_norm(y) * w` per head, then the compiled
    /// `sigmoid(z) * z * normed`.
    fn unfused_tail(y: &MxArray, z: &MxArray, w: &MxArray, eps: f32) -> MxArray {
        let (b, t, hv, dv) = (
            y.shape_at(0).unwrap(),
            y.shape_at(1).unwrap(),
            y.shape_at(2).unwrap(),
            y.shape_at(3).unwrap(),
        );
        let mut norm = mlx_core::nn::RMSNormGated::new(dv as u32, Some(eps as f64)).unwrap();
        norm.set_weight(w).unwrap();
        norm.forward(y, Some(&z.reshape(&[b, t, hv, dv]).unwrap()))
            .unwrap()
            .reshape(&[b, t, hv * dv])
            .unwrap()
    }

    /// Production-like gate: in_proj magnitudes, both sigmoid branches.
    fn rand_gate(shape: &[i64]) -> MxArray {
        MxArray::random_normal(shape, 0.0, 2.0, Some(DType::Float32))
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap()
    }

    /// Whether this device launches the fused-step pipeline at the contract
    /// head widths (Dv = 128, Dk = 128): the FFI checks
    /// `maxTotalThreadsPerThreadgroup >= 8 * dv` when the pipeline is built,
    /// so the entry itself reports decline — a device limit, not test input.
    pub(crate) fn fused_step_launches() -> bool {
        if !unsafe { sys::mlx_metal_is_available() } && !mlx_core::accelerator::cuda_ops_available()
        {
            return false;
        }
        let z = MxArray::zeros(&[1, 1, 128], Some(DType::BFloat16)).unwrap();
        let w = MxArray::zeros(&[128], Some(DType::BFloat16)).unwrap();
        let tail = GdnTail {
            z: &z,
            norm_weight: &w,
            eps: 1e-6,
            state_dst: None,
        };
        gated_delta_fused_step(
            &MxArray::zeros(&[1, 1, 1, 128], Some(DType::BFloat16)).unwrap(),
            &MxArray::zeros(&[1, 1, 1, 128], Some(DType::BFloat16)).unwrap(),
            &MxArray::zeros(&[1, 1, 1, 128], Some(DType::BFloat16)).unwrap(),
            &MxArray::zeros(&[1, 1, 1], Some(DType::Float32)).unwrap(),
            &MxArray::zeros(&[1, 1, 1], Some(DType::BFloat16)).unwrap(),
            &MxArray::zeros(&[1, 1, 128, 128], Some(DType::Float32)).unwrap(),
            &tail,
            true,
        )
        .is_ok()
    }

    /// The same launch check for the complete pipeline (prep folded in):
    /// `gdn_fused_pipeline(..., complete = true)` applies the identical
    /// threadgroup test, so a device that declines one declines both.
    pub(crate) fn fused_complete_launches() -> bool {
        if !unsafe { sys::mlx_metal_is_available() } {
            return false;
        }
        // W = 2 Hk Dk + Hv Dv at Hk = Hv = 1, Dk = Dv = 128.
        let qkv = MxArray::zeros(&[1, 1, 384], Some(DType::BFloat16)).unwrap();
        let a = MxArray::zeros(&[1, 1, 1], Some(DType::BFloat16)).unwrap();
        let conv = MxArray::zeros(&[384, 4], Some(DType::Float32)).unwrap();
        let history = MxArray::zeros(&[3, 384], Some(DType::BFloat16)).unwrap();
        let scale = MxArray::zeros(&[1], Some(DType::Float32)).unwrap();
        let dt = MxArray::zeros(&[1], Some(DType::Float32)).unwrap();
        let state = MxArray::zeros(&[1, 1, 128, 128], Some(DType::Float32)).unwrap();
        let z = MxArray::zeros(&[1, 1, 128], Some(DType::BFloat16)).unwrap();
        let w = MxArray::zeros(&[128], Some(DType::BFloat16)).unwrap();
        gated_delta_fused_complete(
            &GdnPrologue {
                qkv: &qkv,
                a: &a,
                b: &a,
                conv: &conv,
                history: &history,
                scale: &scale,
                dt_bias: &dt,
                history_dst: None,
            },
            &state,
            &GdnTail {
                z: &z,
                norm_weight: &w,
                eps: 1e-6,
                state_dst: None,
            },
        )
        .is_some()
    }

    /// The fused step must equal the unfused chain — per-step kernel, then
    /// `fast::rms_norm`, then the compiled z gate — bit for bit on the
    /// production geometry: f32 state, bf16 gated output, T = 1 (AR) and the
    /// verify window, `z` as the strided split view the projection yields,
    /// and GQA heads (compact tiled and expanded).
    #[test]
    fn fused_tail_matches_unfused_chain_bit_for_bit() {
        if !fused_step_launches() {
            eprintln!("SKIP fused tail parity: this device cannot launch the fused step kernel");
            return;
        }
        let (hv, dk, dv) = (48i64, 128i64, 128i64);
        for (b, hk, t, strided) in [
            (1i64, 16i64, 1i64, true),
            (1, 16, 8, true),
            (1, 16, 8, false),
            (1, 48, 5, true),
            (2, 16, 3, true),
            (1, 16, 32, false),
        ] {
            let (mut tape, state0) = tape_and_state(b, hk, hv, dk, dv, t);
            if strided {
                // The conv-prep path hands `v` over as a strided view of the
                // conv output (a reshape of its value-channel slice); the
                // kernel copies it contiguous before binding.
                tape.v = rand_bf16(&[b, t, 2 * hk * dk + hv * dv])
                    .slice_axis(2, 2 * hk * dk, 2 * hk * dk + hv * dv)
                    .unwrap()
                    .reshape(&[b, t, hv, dv])
                    .unwrap();
            }
            let w = rand_bf16(&[dv]).add_scalar(1.0).unwrap();
            let z = if strided {
                rand_gate(&[b, t, 2 * hk * dk + 2 * hv * dv + 96])
                    .slice_axis(2, 2 * hk * dk + hv * dv, 2 * hk * dk + 2 * hv * dv)
                    .unwrap()
            } else {
                rand_gate(&[b, t, hv * dv])
            };
            let (y, state_ref) = gated_delta_kernel(
                &tape.q, &tape.k, &tape.v, &tape.g, &tape.beta, &state0, None,
            )
            .unwrap();
            let out_ref = unfused_tail(&y, &z, &w, 1e-6);
            let tail = GdnTail {
                z: &z,
                norm_weight: &w,
                eps: 1e-6,
                state_dst: None,
            };
            let (out, state) = gated_delta_fused_step(
                &tape.q, &tape.k, &tape.v, &tape.g, &tape.beta, &state0, &tail, true,
            )
            .unwrap();
            MxArray::eval_arrays(&[&out, &state, &out_ref, &state_ref]).unwrap();
            assert_eq!(out.dtype().unwrap(), DType::BFloat16);
            assert_eq!(out.shape().unwrap().as_ref(), [b, t, hv * dv]);
            let state_ulps = max_ulps(&state_ref, &state);
            let out_ulps = max_ulps(&out_ref, &out);
            eprintln!(
                "FUSED_TAIL b={b} hk={hk} t={t} strided={strided} state_ulps={state_ulps} out_ulps={out_ulps}"
            );
            assert_eq!(state_ulps, 0, "state b={b} hk={hk} t={t}");
            assert_eq!(
                out_ulps, 0,
                "gated output b={b} hk={hk} t={t} strided={strided}"
            );
        }
    }

    /// With a `state_dst`, the new state lands in that buffer (the DFlash2
    /// lane's other cell row) and the returned state is that same memory.
    #[test]
    fn fused_tail_writes_state_into_destination() {
        if !fused_step_launches() {
            eprintln!("SKIP fused tail state_dst: this device cannot launch the fused step kernel");
            return;
        }
        let (b, hk, hv, dk, dv, t) = (1i64, 16i64, 48i64, 128i64, 128i64, 8i64);
        let (tape, state0) = tape_and_state(b, hk, hv, dk, dv, t);
        let w = rand_bf16(&[dv]).add_scalar(1.0).unwrap();
        let z = rand_gate(&[b, t, hv * dv]);
        // A row of a larger blob, as the stepper hands it over.
        let blob = MxArray::zeros(&[3, hv, dv, dk], Some(DType::Float32)).unwrap();
        blob.eval();
        let dst = blob.slice_axis(0, 1, 2).unwrap();
        dst.eval();
        let (_, state_ref) = gated_delta_kernel(
            &tape.q, &tape.k, &tape.v, &tape.g, &tape.beta, &state0, None,
        )
        .unwrap();
        let tail = GdnTail {
            z: &z,
            norm_weight: &w,
            eps: 1e-6,
            state_dst: Some(&dst),
        };
        let (out, state) = gated_delta_fused_step(
            &tape.q, &tape.k, &tape.v, &tape.g, &tape.beta, &state0, &tail, true,
        )
        .unwrap();
        MxArray::eval_arrays(&[&out, &state, &state_ref]).unwrap();
        assert_eq!(max_ulps(&state_ref, &state), 0);
        assert_eq!(
            max_ulps(&state_ref, &dst),
            0,
            "destination row holds the state"
        );
        assert_eq!(max_ulps(&state_ref, &blob.slice_axis(0, 1, 2).unwrap()), 0);
        let untouched = blob
            .slice_axis(0, 0, 1)
            .unwrap()
            .abs()
            .unwrap()
            .sum(None, Some(false))
            .unwrap();
        untouched.eval();
        assert_eq!(
            untouched.item_at_float32(0).unwrap(),
            0.0,
            "other rows untouched"
        );
    }

    /// `gated_delta_update_fused` (the layer entry point, gates computed by
    /// the fused gating kernel) equals `gated_delta_update` + the unfused
    /// tail, records the same tape, and declines off-contract shapes.
    #[test]
    fn fused_update_matches_unfused_update_and_tape() {
        if !unsafe { sys::mlx_metal_is_available() } {
            return;
        }
        // Off-contract: Dv != 128 declines (caller runs the unfused chain) —
        // a geometry refusal that holds on any device, checked first so a
        // device-level skip below cannot starve it.
        let (small, s_small) = tape_and_state(1, 4, 4, 64, 64, 2);
        let declined = gated_delta_update_fused(
            &small.q,
            &small.k,
            &small.v,
            &rand_bf16(&[1, 2, 4]),
            &rand_bf16(&[1, 2, 4]),
            &rand_f32(&[4]),
            &rand_f32(&[4]),
            Some(&s_small),
            None,
            true,
            false,
            None,
            GdnTail {
                z: &rand_gate(&[1, 2, 256]),
                norm_weight: &rand_bf16(&[64]),
                eps: 1e-6,
                state_dst: None,
            },
            None,
        )
        .unwrap();
        assert!(declined.is_none());

        let (b, hk, hv, dk, dv, t) = (1i64, 16i64, 48i64, 128i64, 128i64, 8i64);
        let (tape, state0) = tape_and_state(b, hk, hv, dk, dv, t);
        let a = rand_bf16(&[b, t, hv]);
        let bb = rand_bf16(&[b, t, hv]);
        let a_log = rand_f32(&[hv]);
        let dt_bias = rand_f32(&[hv]);
        let w = rand_bf16(&[dv]).add_scalar(1.0).unwrap();
        let z = rand_gate(&[b, t, hv * dv]);
        let mut ref_sink = None;
        let (y, state_ref) = gated_delta_update_with_tape(
            &tape.q,
            &tape.k,
            &tape.v,
            &a,
            &bb,
            &a_log,
            &dt_bias,
            Some(&state0),
            None,
            true,
            true,
            None,
            Some(&mut ref_sink),
        )
        .unwrap();
        let out_ref = unfused_tail(&y, &z, &w, 1e-6);
        let mut sink = None;
        let Some((out, state)) = gated_delta_update_fused(
            &tape.q,
            &tape.k,
            &tape.v,
            &a,
            &bb,
            &a_log,
            &dt_bias,
            Some(&state0),
            None,
            true,
            true,
            None,
            GdnTail {
                z: &z,
                norm_weight: &w,
                eps: 1e-6,
                state_dst: None,
            },
            Some(&mut sink),
        )
        .unwrap() else {
            // `update_fused` maps a fused-step decline to None; on a device
            // whose threadgroup budget cannot hold one value head per
            // threadgroup that is the device's answer, not a regression.
            assert!(
                !fused_step_launches(),
                "production geometry takes the fused step"
            );
            eprintln!("SKIP fused update parity: this device cannot launch the fused step kernel");
            return;
        };
        MxArray::eval_arrays(&[&out, &state, &out_ref, &state_ref]).unwrap();
        assert_eq!(max_ulps(&state_ref, &state), 0);
        assert_eq!(max_ulps(&out_ref, &out), 0);
        let (r, f) = (ref_sink.unwrap(), sink.unwrap());
        for (x, y) in [
            (&r.q, &f.q),
            (&r.k, &f.k),
            (&r.v, &f.v),
            (&r.g, &f.g),
            (&r.beta, &f.beta),
        ] {
            assert_eq!(max_ulps(x, y), 0, "tape differs");
        }
    }

    /// The complete kernel (prep folded in) must equal `gdn_prepare` followed
    /// by the fused step on every output — gated out, state, the whole tape
    /// and the conv history — bit for bit, with the split-view strides the
    /// projection yields and a history that is a view of a packed blob row.
    #[test]
    fn fused_complete_matches_prepare_then_step_bit_for_bit() {
        if !unsafe { sys::mlx_metal_is_available() } {
            return;
        }
        let (hk, hv, dk, dv) = (16i64, 48i64, 128i64, 128i64);
        let w_dim = 2 * hk * dk + hv * dv;
        let conv = MxArray::random_normal(&[w_dim, 4], 0.0, 0.2, Some(DType::Float32)).unwrap();
        let scale = MxArray::random_normal(&[hv], -0.5, 0.2, Some(DType::Float32)).unwrap();
        let dt = rand_f32(&[hv]);
        let w = rand_bf16(&[dv]).add_scalar(1.0).unwrap();
        // T = 17 is past the prepared-row budget: declines — a geometry
        // refusal checked before the device-capability gate below so a skip
        // cannot starve it.
        {
            let t = 17i64;
            let qkv = rand_bf16(&[1, t, w_dim]);
            let a = rand_bf16(&[1, t, hv]);
            assert!(
                gated_delta_fused_complete(
                    &GdnPrologue {
                        qkv: &qkv,
                        a: &a,
                        b: &a,
                        conv: &conv,
                        history: &rand_bf16(&[3, w_dim]),
                        scale: &scale,
                        dt_bias: &dt,
                        history_dst: None,
                    },
                    &rand_f32(&[1, hv, dv, dk]),
                    &GdnTail {
                        z: &rand_bf16(&[1, t, hv * dv]),
                        norm_weight: &w,
                        eps: 1e-6,
                        state_dst: None,
                    },
                )
                .is_none()
            );
        }
        if !(fused_step_launches() && fused_complete_launches()) {
            eprintln!(
                "SKIP fused complete parity: this device cannot launch the fused GDN kernels"
            );
            return;
        }
        for t in [1i64, 3, 8, 16] {
            // qkvz | ba as the merged projection emits them, then split.
            let qkvz = rand_gate(&[1, t, w_dim + hv * dv]);
            let qkv = qkvz.slice_axis(2, 0, w_dim).unwrap();
            let z = qkvz.slice_axis(2, w_dim, w_dim + hv * dv).unwrap();
            let ba = rand_bf16(&[1, t, 2 * hv + 32]);
            let b = ba.slice_axis(2, 0, hv).unwrap();
            let a = ba.slice_axis(2, hv, 2 * hv).unwrap();
            let blob = rand_bf16(&[5, 3, w_dim]);
            let history = blob
                .slice_axis(0, 2, 3)
                .unwrap()
                .squeeze(Some(&[0]))
                .unwrap();
            let state0 = rand_f32(&[1, hv, dv, dk]);

            let mut prepared = [std::ptr::null_mut(); 6];
            assert!(unsafe {
                sys::mlx_qwen4_gdn_prepare(
                    qkv.as_raw_ptr(),
                    a.as_raw_ptr(),
                    b.as_raw_ptr(),
                    conv.as_raw_ptr(),
                    history.as_raw_ptr(),
                    scale.as_raw_ptr(),
                    dt.as_raw_ptr(),
                    true,
                    true,
                    prepared.as_mut_ptr(),
                )
            });
            let p: Vec<MxArray> = prepared
                .iter()
                .map(|&h| MxArray::from_handle(h, "prepare").unwrap())
                .collect();
            let tail = GdnTail {
                z: &z,
                norm_weight: &w,
                eps: 1e-6,
                state_dst: None,
            };
            let (out_ref, state_ref) =
                gated_delta_fused_step(&p[0], &p[1], &p[2], &p[3], &p[4], &state0, &tail, true)
                    .unwrap();
            let complete = gated_delta_fused_complete(
                &GdnPrologue {
                    qkv: &qkv,
                    a: &a,
                    b: &b,
                    conv: &conv,
                    history: &history,
                    scale: &scale,
                    dt_bias: &dt,
                    history_dst: None,
                },
                &state0,
                &tail,
            )
            .expect("production geometry takes the complete kernel");
            let pairs = [
                ("out", &out_ref, &complete.out),
                ("state", &state_ref, &complete.state),
                ("q", &p[0], &complete.tape.q),
                ("k", &p[1], &complete.tape.k),
                ("v", &p[2], &complete.tape.v),
                ("decay", &p[3], &complete.tape.g),
                ("beta", &p[4], &complete.tape.beta),
                ("history", &p[5], &complete.history),
            ];
            let mut all: Vec<&MxArray> = Vec::new();
            for (_, a, b) in &pairs {
                all.push(a);
                all.push(b);
            }
            MxArray::eval_arrays(&all).unwrap();
            for (name, a, b) in &pairs {
                assert_eq!(
                    a.shape().unwrap().as_ref(),
                    b.shape().unwrap().as_ref(),
                    "{name} T={t}"
                );
                assert_eq!(a.dtype().unwrap(), b.dtype().unwrap(), "{name} T={t}");
                let ulps = max_ulps(a, b);
                eprintln!("FUSED_COMPLETE T={t} {name}: {ulps} ulps");
                assert_eq!(ulps, 0, "{name} differs at T={t}");
            }
        }
    }

    /// Manual kernel microbench: the fused step against the unfused chain
    /// at the Qwen3.8 geometry, one layer per sample (median of 48 layers'
    /// worth of dispatches). `MLX_GDN_FUSED_BENCH=1 cargo test -p mlx-core
    /// --release --lib gated_delta::tests::fused_tail_bench -- --ignored
    /// --nocapture`.
    #[test]
    #[ignore]
    fn fused_tail_bench() {
        if (!unsafe { sys::mlx_metal_is_available() }
            && !mlx_core::accelerator::cuda_ops_available())
            || std::env::var_os("MLX_GDN_FUSED_BENCH").is_none()
        {
            return;
        }
        let (b, hk, hv, dk, dv) = (1i64, 16i64, 48i64, 128i64, 128i64);
        let layers = 48usize;
        for t in [1i64, 8] {
            let inputs: Vec<_> = (0..layers)
                .map(|_| {
                    let (tape, state0) = tape_and_state(b, hk, hv, dk, dv, t);
                    let w = rand_bf16(&[dv]).add_scalar(1.0).unwrap();
                    let z = rand_gate(&[b, t, 2 * hk * dk + 2 * hv * dv + 96])
                        .slice_axis(2, 2 * hk * dk + hv * dv, 2 * hk * dk + 2 * hv * dv)
                        .unwrap();
                    (tape, state0, w, z)
                })
                .collect();
            let mut roots = Vec::new();
            for (tape, state0, w, z) in &inputs {
                roots.extend([tape.q.clone(), tape.k.clone(), tape.v.clone()]);
                roots.extend([tape.g.clone(), tape.beta.clone(), state0.clone()]);
                roots.extend([w.clone(), z.clone()]);
            }
            MxArray::eval_arrays(&roots.iter().collect::<Vec<_>>()).unwrap();
            let run = |fused: bool| -> f64 {
                let mut samples = Vec::new();
                for rep in 0..13 {
                    let start = std::time::Instant::now();
                    let mut outs = Vec::new();
                    for (tape, state0, w, z) in &inputs {
                        let (o, s) = if fused {
                            gated_delta_fused_step(
                                &tape.q,
                                &tape.k,
                                &tape.v,
                                &tape.g,
                                &tape.beta,
                                state0,
                                &GdnTail {
                                    z,
                                    norm_weight: w,
                                    eps: 1e-6,
                                    state_dst: None,
                                },
                                true,
                            )
                            .unwrap()
                        } else {
                            let (y, s) = gated_delta_kernel(
                                &tape.q, &tape.k, &tape.v, &tape.g, &tape.beta, state0, None,
                            )
                            .unwrap();
                            (unfused_tail(&y, z, w, 1e-6), s)
                        };
                        outs.push(o);
                        outs.push(s);
                    }
                    MxArray::eval_arrays(&outs.iter().collect::<Vec<_>>()).unwrap();
                    if rep >= 3 {
                        samples.push(start.elapsed().as_secs_f64() * 1e3);
                    }
                }
                samples.sort_by(|x, y| x.partial_cmp(y).unwrap());
                samples[samples.len() / 2]
            };
            for _ in 0..2 {
                let unfused = run(false);
                let fused = run(true);
                eprintln!(
                    "GDN_FUSED_BENCH T={t} {layers} layers: unfused {unfused:.3} ms, fused {fused:.3} ms, ratio {:.3}",
                    fused / unfused
                );
            }
        }
    }

    /// Manual kernel microbench: the complete kernel against `gdn_prepare`
    /// plus the fused step, 48 layers per sample (same switch and
    /// invocation as [`fused_tail_bench`]).
    #[test]
    #[ignore]
    fn fused_complete_bench() {
        if !unsafe { sys::mlx_metal_is_available() }
            || std::env::var_os("MLX_GDN_FUSED_BENCH").is_none()
        {
            return;
        }
        let (hk, hv, dk, dv) = (16i64, 48i64, 128i64, 128i64);
        let w_dim = 2 * hk * dk + hv * dv;
        let layers = 48usize;
        for t in [1i64, 8] {
            let inputs: Vec<_> = (0..layers)
                .map(|_| {
                    let qkvz = rand_gate(&[1, t, w_dim + hv * dv]);
                    let ba = rand_bf16(&[1, t, 2 * hv + 32]);
                    (
                        qkvz.slice_axis(2, 0, w_dim).unwrap(),
                        qkvz.slice_axis(2, w_dim, w_dim + hv * dv).unwrap(),
                        ba.slice_axis(2, hv, 2 * hv).unwrap(),
                        ba.slice_axis(2, 0, hv).unwrap(),
                        MxArray::random_normal(&[w_dim, 4], 0.0, 0.2, Some(DType::Float32))
                            .unwrap(),
                        rand_bf16(&[3, w_dim]),
                        MxArray::random_normal(&[hv], -0.5, 0.2, Some(DType::Float32)).unwrap(),
                        rand_f32(&[hv]),
                        rand_f32(&[1, hv, dv, dk]),
                        rand_bf16(&[dv]).add_scalar(1.0).unwrap(),
                    )
                })
                .collect();
            let mut roots: Vec<&MxArray> = Vec::new();
            for i in &inputs {
                roots.extend([&i.0, &i.1, &i.2, &i.3, &i.4, &i.5, &i.6, &i.7, &i.8, &i.9]);
            }
            MxArray::eval_arrays(&roots).unwrap();
            let run = |complete: bool| -> f64 {
                let mut samples = Vec::new();
                for rep in 0..13 {
                    let start = std::time::Instant::now();
                    let mut outs = Vec::new();
                    for (qkv, z, a, b, conv, history, scale, dt, state0, w) in &inputs {
                        let tail = GdnTail {
                            z,
                            norm_weight: w,
                            eps: 1e-6,
                            state_dst: None,
                        };
                        let prologue = GdnPrologue {
                            qkv,
                            a,
                            b,
                            conv,
                            history,
                            scale,
                            dt_bias: dt,
                            history_dst: None,
                        };
                        if complete {
                            let c = gated_delta_fused_complete(&prologue, state0, &tail).unwrap();
                            outs.extend([c.out, c.state, c.history]);
                        } else {
                            let mut prepared = [std::ptr::null_mut(); 6];
                            assert!(unsafe {
                                sys::mlx_qwen4_gdn_prepare(
                                    qkv.as_raw_ptr(),
                                    a.as_raw_ptr(),
                                    b.as_raw_ptr(),
                                    conv.as_raw_ptr(),
                                    history.as_raw_ptr(),
                                    scale.as_raw_ptr(),
                                    dt.as_raw_ptr(),
                                    true,
                                    true,
                                    prepared.as_mut_ptr(),
                                )
                            });
                            let p: Vec<MxArray> = prepared
                                .iter()
                                .map(|&h| MxArray::from_handle(h, "prepare").unwrap())
                                .collect();
                            let (o, s) = gated_delta_fused_step(
                                &p[0], &p[1], &p[2], &p[3], &p[4], state0, &tail, true,
                            )
                            .unwrap();
                            outs.extend([o, s, p[5].clone()]);
                        }
                    }
                    MxArray::eval_arrays(&outs.iter().collect::<Vec<_>>()).unwrap();
                    if rep >= 3 {
                        samples.push(start.elapsed().as_secs_f64() * 1e3);
                    }
                }
                samples.sort_by(|x, y| x.partial_cmp(y).unwrap());
                samples[samples.len() / 2]
            };
            for _ in 0..2 {
                let chain = run(false);
                let complete = run(true);
                eprintln!(
                    "GDN_COMPLETE_BENCH T={t} {layers} layers: prepare+step {chain:.3} ms, complete {complete:.3} ms, ratio {:.3}",
                    complete / chain
                );
            }
        }
    }

    /// Diagnostic: does a per-step T=1 kernel loop (= AR decode) match
    /// recording during a windowed kernel then replaying per-step?
    #[test]
    fn tape_replay_matches_per_step_ar_loop() {
        let (tape, state0) = tape_and_state(1, 4, 4, 32, 32, 4);
        let t = 4usize;

        // (A) Reference AR loop: per-step T=1 kernel from state0, threading f32.
        let ar_final = sequential_replay(&tape, &state0, t);

        // (B) Windowed single call (the verify-style fp32-carry path).
        let win_final = {
            let (_y, ns) = gated_delta_kernel(
                &tape.q, &tape.k, &tape.v, &tape.g, &tape.beta, &state0, None,
            )
            .unwrap();
            ns.eval();
            ns
        };

        // (C) Replay via GdnKernelTape (records the same q,k,v,g,beta, replays
        //     per-step T=1). This is exactly what the rollback does.
        let replay_final = tape.replay_recurrent_state(&state0, t).unwrap();
        replay_final.eval();

        let ar_vs_replay = max_abs_diff(&ar_final, &replay_final);
        let ar_vs_win = max_abs_diff(&ar_final, &win_final);
        eprintln!("TAPE_DIAG ar_vs_replay={ar_vs_replay:.6e} ar_vs_win={ar_vs_win:.6e}");

        // The replay MUST be bit-exact to the AR per-step loop.
        assert_eq!(
            ar_vs_replay, 0.0,
            "per-step tape replay must equal the AR per-step loop bit-for-bit \
             (got max_abs_diff={ar_vs_replay:.6e})"
        );
    }

    #[test]
    fn ops_forward_records_a_replayable_gqa_tape() {
        if mlx_core::engine::persistence::compiled_forward_backend_available() {
            return;
        }
        let (tape, state) = tape_and_state(1, 2, 4, 128, 128, 8);
        let a = rand_bf16(&[1, 8, 4]);
        let b = rand_bf16(&[1, 8, 4]);
        let a_log = rand_f32(&[4]);
        let dt_bias = rand_f32(&[4]);
        let mut recorded = None;
        let (_y, direct) = gated_delta_update_with_tape(
            &tape.q,
            &tape.k,
            &tape.v,
            &a,
            &b,
            &a_log,
            &dt_bias,
            Some(&state),
            None,
            true,
            false,
            None,
            Some(&mut recorded),
        )
        .unwrap();
        let recorded = recorded.expect("the CUDA ops forward records its recurrence inputs");
        assert_eq!(recorded.q.shape_at(2).unwrap(), 4, "q/k are GQA-expanded");
        let replayed = recorded.replay_recurrent_state(&state, 8).unwrap();
        assert_eq!(max_abs_diff(&direct, &replayed), 0.0);
    }

    #[test]
    fn ops_replay_matches_the_ops_chain_at_every_prefix() {
        if mlx_core::engine::persistence::compiled_forward_backend_available() {
            return;
        }
        let (tape, state) = tape_and_state(1, 4, 4, 32, 32, 8);
        for steps in 0..=8usize {
            let mut expected = state.clone();
            for t in 0..steps as i64 {
                let (_y, next) = gated_delta_step(
                    &tape.q.slice_axis(1, t, t + 1).unwrap(),
                    &tape.k.slice_axis(1, t, t + 1).unwrap(),
                    &tape.v.slice_axis(1, t, t + 1).unwrap(),
                    &tape.g.slice_axis(1, t, t + 1).unwrap(),
                    &tape.beta.slice_axis(1, t, t + 1).unwrap(),
                    &expected,
                    None,
                    1,
                    4,
                    32,
                    32,
                )
                .unwrap();
                expected = next;
            }
            let replayed = tape.replay_recurrent_state(&state, steps).unwrap();
            assert_eq!(
                max_abs_diff(&expected, &replayed),
                0.0,
                "CUDA replay diverged at accepted_steps={steps}"
            );
        }
    }

    /// The fused [`gated_delta_replay`] kernel must equal the sequential T=1
    /// kernel chain bit-for-bit for EVERY accepted prefix length (rejection
    /// at any position), over a window larger than the replay count (the
    /// stride case: S > T) and at production dims Dk=Dv=128 — for the f32
    /// production state and for a bf16 one (the per-token `StT` round).
    #[test]
    fn fused_replay_matches_t1_chain_every_prefix() {
        let (b, hv, dk, dv, t) = (1i64, 4i64, 128i64, 128i64, 8i64);
        let (tape, state_f32) = tape_and_state(b, hv, hv, dk, dv, t);
        for state0 in [
            state_f32.clone(),
            state_f32.astype(DType::BFloat16).unwrap(),
        ] {
            let dtype = state0.dtype().unwrap();
            for steps in 0..=t as usize {
                let oracle = sequential_replay(&tape, &state0, steps);
                let fused = tape.replay_recurrent_state(&state0, steps).unwrap();
                fused.eval();
                assert_eq!(fused.dtype().unwrap(), dtype);
                let diff = max_abs_diff(&oracle, &fused);
                assert_eq!(
                    diff, 0.0,
                    "fused replay diverged from the T=1 chain at accepted_steps={steps} \
                     state={dtype:?} (max_abs_diff={diff:.6e})"
                );
            }
        }
    }

    /// Stacked owner tapes replay through the same fused kernel with B>1 —
    /// each batch lane must stay independent (the S stride only matters once
    /// B>1 shares a dispatch).
    #[test]
    fn fused_replay_batch_lanes_independent() {
        let (tape, state0) = tape_and_state(2, 4, 4, 64, 64, 5);
        for steps in 1..=5usize {
            let oracle = sequential_replay(&tape, &state0, steps);
            let fused = tape.replay_recurrent_state(&state0, steps).unwrap();
            fused.eval();
            let diff = max_abs_diff(&oracle, &fused);
            assert_eq!(
                diff, 0.0,
                "batched fused replay diverged at accepted_steps={steps} \
                 (max_abs_diff={diff:.6e})"
            );
        }
    }

    /// Production GDN runs GQA (`Hk < Hv`): the kernel maps each value head to
    /// key head `hv % Hk`. The fused replay must stay bit-identical there too.
    #[test]
    fn fused_replay_gqa_heads() {
        let (tape, state0) = tape_and_state(1, 2, 4, 64, 64, 4);
        for steps in 1..=4usize {
            let oracle = sequential_replay(&tape, &state0, steps);
            let fused = tape.replay_recurrent_state(&state0, steps).unwrap();
            fused.eval();
            let diff = max_abs_diff(&oracle, &fused);
            assert_eq!(
                diff, 0.0,
                "GQA fused replay diverged at accepted_steps={steps} \
                 (max_abs_diff={diff:.6e})"
            );
        }
    }

    /// Parity: the chunk-parallel ops path must match the per-step recurrence (the oracle)
    /// in f32 across chunk boundaries (T = 64, 65, 127, 128, 256). A mask off-by-one,
    /// padding leak, or state-orientation bug shows up as an O(1) diff; a correct port
    /// differs only by f32 reduction order (~1e-4). Device-agnostic, so this validates the
    /// algorithm on Mac/Metal before any DGX time.
    #[test]
    fn chunked_ops_matches_per_step_ops_f32() -> Result<()> {
        // Production dims (Dk=Dv=128 != BT=64 so a BT/Dk axis-swap can't hide).
        let (b, hv, dk, dv) = (1i64, 4i64, 128i64, 128i64);
        let f32 = DType::Float32;
        // q,k carry the upstream RMS-norm + Dk^-0.5 scaling, so k.k ~ O(0.1) and the
        // WY system (I+A) is well-conditioned (the per-step path is unconditionally
        // stable; the chunked Neumann inverse needs ||A|| small, as in production).
        let qk_std = 1.0 / (dk as f64).sqrt();
        let randn = |shape: &[i64], std: f64| MxArray::random_normal(shape, 0.0, std, Some(f32));
        let max_abs_diff = |a: &MxArray, x: &MxArray| -> Result<f32> {
            let d = a
                .sub(x)?
                .abs()?
                .reshape(&[-1])?
                .max(Some(&[0]), Some(false))?;
            d.eval();
            d.item_at_float32(0)
        };
        for &t in &[64i64, 65, 127, 128, 256] {
            let q = randn(&[b, t, hv, dk], qk_std)?;
            let k = randn(&[b, t, hv, dk], qk_std)?;
            let v = randn(&[b, t, hv, dv], 1.0)?;
            // Decay gate g in (0,1) via sigmoid; chunked consumes g_log = log(g).
            let g = Activations::sigmoid(&randn(&[b, t, hv], 1.0)?)?;
            let g_log = g.log()?;
            let beta = Activations::sigmoid(&randn(&[b, t, hv], 1.0)?)?;
            let state = MxArray::zeros(&[b, hv, dv, dk], Some(f32))?;

            let (o_ref, s_ref) = gated_delta_ops(&q, &k, &v, &g, &beta, &state, None)?;
            let (o_chk, s_chk) = gated_delta_chunked_ops(&q, &k, &v, &g_log, &beta, &state)?;

            let od = max_abs_diff(&o_ref, &o_chk)?;
            let sd = max_abs_diff(&s_ref, &s_chk)?;
            assert!(od < 1e-2, "T={t}: output max-abs-diff {od} exceeds tol");
            assert!(sd < 1e-2, "T={t}: state max-abs-diff {sd} exceeds tol");
        }
        Ok(())
    }

    #[test]
    fn cuda_recurrent_matches_serial_ops_f32() -> Result<()> {
        if mlx_core::engine::persistence::compiled_forward_backend_available()
            || unsafe { sys::mlx_default_device() } != 1
        {
            return Ok(());
        }
        let f32 = DType::Float32;
        for t in [1i64, 8, 17, 64, 65, 2048] {
            let q = MxArray::random_normal(&[1, t, 4, 128], 0.0, 0.1, Some(f32))?;
            let k = MxArray::random_normal(&[1, t, 4, 128], 0.0, 0.1, Some(f32))?;
            let v = MxArray::random_normal(&[1, t, 4, 128], 0.0, 1.0, Some(f32))?;
            let g =
                Activations::sigmoid(&MxArray::random_normal(&[1, t, 4], 0.0, 1.0, Some(f32))?)?;
            let beta =
                Activations::sigmoid(&MxArray::random_normal(&[1, t, 4], 0.0, 1.0, Some(f32))?)?;
            let state = MxArray::random_normal(&[1, 4, 128, 128], 0.0, 0.01, Some(f32))?;
            let (expected_y, expected_state) =
                gated_delta_ops_serial(&q, &k, &v, &g, &beta, &state, None)?;
            let (actual_y, actual_state) = gated_delta_cuda(&q, &k, &v, &g, &beta, &state)?;
            for (label, actual, expected) in [
                ("output", actual_y, expected_y),
                ("state", actual_state, expected_state),
            ] {
                actual.eval();
                expected.eval();
                let actual = actual.to_float32()?;
                let expected = expected.to_float32()?;
                let mut error = 0.0f64;
                let mut reference = 0.0f64;
                let mut max = 0.0f32;
                for (&a, &e) in actual.iter().zip(expected.iter()) {
                    error += f64::from(a - e).powi(2);
                    reference += f64::from(e).powi(2);
                    max = max.max((a - e).abs());
                }
                let nmse = error / reference.max(f64::MIN_POSITIVE);
                assert!(
                    nmse < 2e-7 && max < 5e-2,
                    "T={t} {label}: NMSE {nmse}, max-abs-diff {max}"
                );
            }
        }
        Ok(())
    }

    #[test]
    #[ignore]
    fn cuda_recurrent_profile() -> Result<()> {
        if mlx_core::engine::persistence::compiled_forward_backend_available()
            || unsafe { sys::mlx_default_device() } != 1
        {
            return Ok(());
        }
        let f32 = DType::Float32;
        for t in [8i64, 1162, 2048] {
            let q = MxArray::random_normal(&[1, t, 32, 128], 0.0, 0.1, Some(f32))?;
            let k = MxArray::random_normal(&[1, t, 32, 128], 0.0, 0.1, Some(f32))?;
            let v = MxArray::random_normal(&[1, t, 32, 128], 0.0, 1.0, Some(f32))?;
            let g =
                Activations::sigmoid(&MxArray::random_normal(&[1, t, 32], 0.0, 1.0, Some(f32))?)?;
            let beta =
                Activations::sigmoid(&MxArray::random_normal(&[1, t, 32], 0.0, 1.0, Some(f32))?)?;
            let state = MxArray::zeros(&[1, 32, 128, 128], Some(f32))?;
            let started = std::time::Instant::now();
            let (output, state) = gated_delta_cuda(&q, &k, &v, &g, &beta, &state)?;
            MxArray::eval_arrays_with_context(&[&output, &state], "gdn_recurrent_profile")?;
            eprintln!("fused GDN T={t}: {:?}", started.elapsed());
        }
        Ok(())
    }

    #[test]
    fn cuda_inverse64_matches_row_substitution() -> Result<()> {
        if mlx_core::engine::persistence::compiled_forward_backend_available()
            || unsafe { sys::mlx_default_device() } != 1
        {
            return Ok(());
        }
        let f32 = DType::Float32;
        let a = MxArray::random_normal(&[2, 3, 64, 64], 0.0, 0.05, Some(f32))?;
        let idx = MxArray::arange(0.0, 64.0, None, Some(f32))?;
        let lower = idx.reshape(&[1, 64])?.less(&idx.reshape(&[64, 1])?)?;
        let a = lower.where_(&a, &MxArray::zeros(&[64, 64], Some(f32))?)?;
        let actual = invert_i_plus_strict_lower(&a, 64, true)?;
        let expected = invert_i_plus_strict_lower_ops(&a, 64)?;
        let diff = actual
            .sub(&expected)?
            .abs()?
            .reshape(&[-1])?
            .max(Some(&[0]), Some(false))?;
        diff.eval();
        let max = diff.item_at_float32(0)?;
        assert!(max < 1e-4, "CUDA inverse max-abs-diff {max}");
        Ok(())
    }

    /// Reproduces the real-model condition that overflows a naive (I+A)^-1 by repeated
    /// squaring: unit-norm but HIGHLY CORRELATED keys (k.k ~ 1, as conv1d produces) plus
    /// near-1 decay (so decay_mat does not damp A). Then ||A||_inf ~ BT, and N^32 ~ 63^32
    /// ~ 4e57 overflows f32 — the blocked inverse must stay finite and match per-step.
    /// (The random-key test above keeps k.k ~ 0.1, which never triggers this.)
    #[test]
    fn chunked_ops_stable_with_correlated_unit_norm_keys() -> Result<()> {
        let (b, hv, dk, dv) = (1i64, 4i64, 128i64, 128i64);
        let f32 = DType::Float32;
        let randn = |shape: &[i64], std: f64| MxArray::random_normal(shape, 0.0, std, Some(f32));
        let max_abs_diff = |a: &MxArray, x: &MxArray| -> Result<f32> {
            let d = a
                .sub(x)?
                .abs()?
                .reshape(&[-1])?
                .max(Some(&[0]), Some(false))?;
            d.eval();
            d.item_at_float32(0)
        };
        // L2-normalize over the last axis -> unit-norm keys, matching the upstream
        // `k = Dk^-0.5 * rms_norm(k)` scaling (||k|| = 1, so |k_i . k_j| <= 1).
        let l2norm = |x: &MxArray| -> Result<MxArray> {
            let n = x.square()?.sum(Some(&[3]), Some(true))?.sqrt()?;
            x.div(&n)
        };
        for &t in &[128i64, 256] {
            // Shared base direction + small per-token noise -> rows are highly correlated,
            // so k_i . k_j ~ 1 after normalization (the regime conv1d puts the model in).
            let base = randn(&[b, 1, hv, dk], 1.0)?;
            let k = l2norm(&base.add(&randn(&[b, t, hv, dk], 0.3)?)?)?;
            let q = l2norm(&base.add(&randn(&[b, t, hv, dk], 0.3)?)?)?;
            let v = randn(&[b, t, hv, dv], 1.0)?;
            // Near-1 decay: g = sigmoid(+large) ~ 1, so g_log ~ 0 and A is undamped.
            let g = Activations::sigmoid(&randn(&[b, t, hv], 0.1)?.add_scalar(6.0)?)?;
            let g_log = g.log()?;
            let beta = Activations::sigmoid(&randn(&[b, t, hv], 1.0)?)?;
            let state = MxArray::zeros(&[b, hv, dv, dk], Some(f32))?;

            let (o_ref, s_ref) = gated_delta_ops(&q, &k, &v, &g, &beta, &state, None)?;
            let (o_chk, s_chk) = gated_delta_chunked_ops(&q, &k, &v, &g_log, &beta, &state)?;

            // Looser tol than the realistic-scale test: this is a deliberately ill-conditioned
            // stress case (the residual is f32 precision, ~0.02). The point is that the inverse
            // stays FINITE and far from garbage — repeated squaring gives ~3e5 or Inf here.
            let od = max_abs_diff(&o_ref, &o_chk)?;
            let sd = max_abs_diff(&s_ref, &s_chk)?;
            assert!(
                od.is_finite() && od < 5e-2,
                "T={t}: output max-abs-diff {od} (non-finite/large => inverse unstable)"
            );
            assert!(
                sd.is_finite() && sd < 5e-2,
                "T={t}: state max-abs-diff {sd} (non-finite/large => inverse unstable)"
            );
        }
        Ok(())
    }

    /// `compute_g_log` must equal `log(compute_g)` on normal inputs AND stay finite under
    /// strong decay, where the exp-space `compute_g` underflows to 0 and `log(0) = -inf`
    /// (the MoE GDN garbage root cause). The chunked CUDA path uses this in place of `g.log()`.
    #[test]
    fn compute_g_log_finite_under_strong_decay() -> Result<()> {
        let f32 = DType::Float32;
        let (b, t, hv) = (1i64, 8i64, 4i64);
        let max_abs = |x: &MxArray| -> Result<f32> {
            let d = x.abs()?.reshape(&[-1])?.max(Some(&[0]), Some(false))?;
            d.eval();
            d.item_at_float32(0)
        };
        // Normal magnitude: no underflow, so compute_g_log ~ log(compute_g).
        let a_log = MxArray::random_normal(&[hv], 0.0, 1.0, Some(f32))?;
        let a = MxArray::random_normal(&[b, t, hv], 0.0, 1.0, Some(f32))?;
        let dt_bias = MxArray::random_normal(&[hv], 0.0, 1.0, Some(f32))?;
        let gl = compute_g_log(&a_log, &a, &dt_bias)?;
        let gl_ref = compute_g(&a_log, &a, &dt_bias)?.log()?;
        assert!(
            max_abs(&gl.sub(&gl_ref)?)? < 1e-3,
            "compute_g_log != log(compute_g) on normal inputs"
        );

        // Strong decay: exp(a_log)*softplus(a+dt_bias) ~ 20*53 ~ 1060 >> 88, so compute_g
        // underflows to 0 -> log(0) = -inf. compute_g_log stays finite (~ -1060).
        let a_big = MxArray::zeros(&[b, t, hv], Some(f32))?.add_scalar(50.0)?;
        let alog_big = MxArray::zeros(&[hv], Some(f32))?.add_scalar(3.0)?;
        let gl_strong = max_abs(&compute_g_log(&alog_big, &a_big, &dt_bias)?)?;
        assert!(
            gl_strong.is_finite(),
            "compute_g_log went non-finite under strong decay: {gl_strong}"
        );
        // Confirm the naive `g.log()` path really does blow up here, which is
        // why `compute_g_log` computes the log directly.
        let old = max_abs(&compute_g(&alog_big, &a_big, &dt_bias)?.log()?)?;
        assert!(
            !old.is_finite(),
            "expected log(compute_g) = -inf under strong decay, got {old}"
        );
        Ok(())
    }

    /// The env parser maps switch strings → the fused-prefill gate
    /// (tested env-free, race-free).
    #[test]
    fn parse_prefill_fused_switch_semantics() {
        assert!(parse_prefill_fused(None));
        assert!(parse_prefill_fused(Some("")));
        assert!(parse_prefill_fused(Some("1")));
        assert!(parse_prefill_fused(Some("garbage")));
        assert!(!parse_prefill_fused(Some("0")));
        assert!(!parse_prefill_fused(Some("off")));
        assert!(!parse_prefill_fused(Some(" FALSE ")));
        assert!(!parse_prefill_fused(Some("no")));
    }

    pub(crate) use mlx_core::models::qwen3_5::gated_delta::tests::fused_prefill_launches;

    /// The fused prefill must equal the production unfused chain —
    /// `rms_norm_scaled` q/k prep -> `kernel_inputs` (fused gating + q/k
    /// repeat/tile + zero state) -> per-step kernel -> the unfused tail —
    /// bit for bit, over windows spanning several 32-row chunks, with the
    /// production split-view strides, a carried f32 state, in-kernel zero
    /// init, and both head maps (tiled `hv % Hk` and the non-tiled
    /// `hv / (Hv / Hk)` repeat map on the unexpanded q/k).
    #[test]
    fn fused_prefill_matches_unfused_chain_bit_for_bit() {
        // A geometry refusal that holds on every device, checked first so a
        // device-level skip cannot starve it: Dv != 128 declines.
        {
            let w = MxArray::zeros(&[64], Some(DType::BFloat16)).unwrap();
            let small = tape_and_state(1, 2, 4, 64, 64, 40).0;
            let a = rand_bf16(&[1, 40, 4]);
            let sc = rand_f32(&[4]);
            let declined = gated_delta_fused_prefill(
                &small.q,
                &small.k,
                &small.v,
                None,
                &GdnPrefill {
                    a: &a,
                    b: &a,
                    a_log: &sc,
                    dt_bias: &sc,
                    wq: &w,
                    wk: &w,
                    qk_eps: 1e-6,
                    tiled: false,
                    tail: GdnTail {
                        z: &rand_gate(&[1, 40, 256]),
                        norm_weight: &w,
                        eps: 1e-6,
                        state_dst: None,
                    },
                },
            )
            .unwrap();
            assert!(declined.is_none());
        }
        if !fused_prefill_launches() {
            eprintln!(
                "SKIP fused prefill parity: this device cannot launch the fused prefill kernel"
            );
            return;
        }
        let (hk, hv, dk, dv) = (16i64, 48i64, 128i64, 128i64);
        let w = rand_bf16(&[dv]).add_scalar(1.0).unwrap();
        let a_log = rand_f32(&[hv]);
        let dt_bias = rand_f32(&[hv]);
        // Folded q/k norm weights as production stores them (constants
        // suffice for parity; the kernel applies them like fast::rms_norm).
        let inv_scale = (dk as f64).powf(-0.5);
        let wq = MxArray::full(
            &[dk],
            Either::A(inv_scale * inv_scale),
            Some(DType::BFloat16),
        )
        .unwrap();
        let wk = MxArray::full(&[dk], Either::A(inv_scale), Some(DType::BFloat16)).unwrap();
        // (T, tiled head map, carried state): chunk boundary, whole chunks,
        // a remainder chunk, and the non-tiled repeat map on unexpanded
        // q/k. `carried = false` exercises in-kernel zero init.
        for (t, tiled, carried) in [
            (33i64, true, true),
            (64, true, false),
            (97, false, true),
            (130, false, true),
        ] {
            // Production layout: conv output [1, T, 2 Hk Dk + Hv Dv] split
            // into pre-norm q/k/v views (strided), ba [1, T, 2 Hv + pad].
            let conv = rand_gate(&[1, t, 2 * hk * dk + hv * dv]);
            let q_raw = conv
                .slice_axis(2, 0, hk * dk)
                .unwrap()
                .reshape(&[1, t, hk, dk])
                .unwrap();
            let k_raw = conv
                .slice_axis(2, hk * dk, 2 * hk * dk)
                .unwrap()
                .reshape(&[1, t, hk, dk])
                .unwrap();
            let v = conv
                .slice_axis(2, 2 * hk * dk, 2 * hk * dk + hv * dv)
                .unwrap()
                .reshape(&[1, t, hv, dv])
                .unwrap();
            let ba = rand_bf16(&[1, t, 2 * hv + 32]);
            let b = ba.slice_axis(2, 0, hv).unwrap();
            let a = ba.slice_axis(2, hv, 2 * hv).unwrap();
            let z = rand_gate(&[1, t, 2 * hk * dk + 2 * hv * dv + 96])
                .slice_axis(2, 2 * hk * dk + hv * dv, 2 * hk * dk + 2 * hv * dv)
                .unwrap();
            // Reference chain: rms_norm_scaled prep, then the same
            // kernel_inputs the production fused entry consumes.
            let q_n = mlx_core::nn::rms_norm_scaled(&q_raw, &wq, 1e-6).unwrap();
            let k_n = mlx_core::nn::rms_norm_scaled(&k_raw, &wk, 1e-6).unwrap();
            let state0 = rand_f32(&[1, hv, dv, dk]);
            let (qk, kk, g, beta, initial) = kernel_inputs(
                &q_n,
                &k_n,
                &v,
                &a,
                &b,
                &a_log,
                &dt_bias,
                carried.then_some(&state0),
                tiled,
                false,
                None,
            )
            .unwrap();
            let (y, state_ref) =
                gated_delta_kernel(&qk, &kk, &v, &g, &beta, &initial, None).unwrap();
            let out_ref = unfused_tail(&y, &z, &w, 1e-6);
            let tail = GdnTail {
                z: &z,
                norm_weight: &w,
                eps: 1e-6,
                state_dst: None,
            };
            let pf = GdnPrefill {
                a: &a,
                b: &b,
                a_log: &a_log,
                dt_bias: &dt_bias,
                wq: &wq,
                wk: &wk,
                qk_eps: 1e-6,
                tiled,
                tail,
            };
            let (out, state) =
                gated_delta_fused_prefill(&q_raw, &k_raw, &v, carried.then_some(&state0), &pf)
                    .unwrap()
                    .expect("production geometry takes the fused prefill");
            MxArray::eval_arrays(&[&out, &state, &out_ref, &state_ref]).unwrap();
            assert_eq!(out.dtype().unwrap(), DType::BFloat16);
            assert_eq!(out.shape().unwrap().as_ref(), [1, t, hv * dv]);
            let state_ulps = max_ulps(&state_ref, &state);
            let out_ulps = max_ulps(&out_ref, &out);
            eprintln!(
                "FUSED_PREFILL t={t} tiled={tiled} carried={carried} state_ulps={state_ulps} out_ulps={out_ulps}"
            );
            assert_eq!(state_ulps, 0, "state t={t} tiled={tiled}");
            assert_eq!(
                out_ulps, 0,
                "gated out t={t} tiled={tiled} carried={carried}"
            );
        }
    }

    /// Manual microbench: the fused prefill vs the unfused chain at the
    /// clef geometry (T = 420, production head layout), 24 layers per
    /// sample. `MLX_GDN_PREFILL_BENCH=1 cargo test -p mlx-core --release
    /// --lib gated_delta::tests::fused_prefill_bench -- --ignored
    /// --nocapture`.
    #[test]
    #[ignore]
    fn fused_prefill_bench() {
        if !unsafe { sys::mlx_metal_is_available() }
            || std::env::var_os("MLX_GDN_PREFILL_BENCH").is_none()
        {
            return;
        }
        let (hk, hv, dk, dv, t, layers) = (16i64, 48i64, 128i64, 128i64, 420i64, 24usize);
        let w = rand_bf16(&[dv]).add_scalar(1.0).unwrap();
        let a_log = rand_f32(&[hv]);
        let dt_bias = rand_f32(&[hv]);
        let inv_scale = (dk as f64).powf(-0.5);
        let wq = MxArray::full(
            &[dk],
            Either::A(inv_scale * inv_scale),
            Some(DType::BFloat16),
        )
        .unwrap();
        let wk = MxArray::full(&[dk], Either::A(inv_scale), Some(DType::BFloat16)).unwrap();
        let inputs: Vec<_> = (0..layers)
            .map(|_| {
                let conv = rand_gate(&[1, t, 2 * hk * dk + hv * dv]);
                let q_raw = conv
                    .slice_axis(2, 0, hk * dk)
                    .unwrap()
                    .reshape(&[1, t, hk, dk])
                    .unwrap();
                let k_raw = conv
                    .slice_axis(2, hk * dk, 2 * hk * dk)
                    .unwrap()
                    .reshape(&[1, t, hk, dk])
                    .unwrap();
                let v = conv
                    .slice_axis(2, 2 * hk * dk, 2 * hk * dk + hv * dv)
                    .unwrap()
                    .reshape(&[1, t, hv, dv])
                    .unwrap();
                let ba = rand_bf16(&[1, t, 2 * hv + 32]);
                let b = ba.slice_axis(2, 0, hv).unwrap();
                let a = ba.slice_axis(2, hv, 2 * hv).unwrap();
                let z = rand_gate(&[1, t, hv * dv]);
                (q_raw, k_raw, v, a, b, z)
            })
            .collect();
        let run = |fused: bool| -> f64 {
            let mut samples = Vec::new();
            for rep in 0..7 {
                let start = std::time::Instant::now();
                let mut outs = Vec::new();
                for (q_raw, k_raw, v, a, b, z) in &inputs {
                    let (o, s) = if fused {
                        gated_delta_fused_prefill(
                            q_raw,
                            k_raw,
                            v,
                            None,
                            &GdnPrefill {
                                a,
                                b,
                                a_log: &a_log,
                                dt_bias: &dt_bias,
                                wq: &wq,
                                wk: &wk,
                                qk_eps: 1e-6,
                                tiled: true,
                                tail: GdnTail {
                                    z,
                                    norm_weight: &w,
                                    eps: 1e-6,
                                    state_dst: None,
                                },
                            },
                        )
                        .unwrap()
                        .expect("production geometry takes the fused prefill")
                    } else {
                        let q_n = mlx_core::nn::rms_norm_scaled(q_raw, &wq, 1e-6).unwrap();
                        let k_n = mlx_core::nn::rms_norm_scaled(k_raw, &wk, 1e-6).unwrap();
                        let (qk, kk, g, beta, st) = kernel_inputs(
                            &q_n, &k_n, v, a, b, &a_log, &dt_bias, None, true, false, None,
                        )
                        .unwrap();
                        let (y, s) = gated_delta_kernel(&qk, &kk, v, &g, &beta, &st, None).unwrap();
                        (unfused_tail(&y, z, &w, 1e-6), s)
                    };
                    outs.push(o);
                    outs.push(s);
                }
                MxArray::eval_arrays(&outs.iter().collect::<Vec<_>>()).unwrap();
                if rep >= 2 {
                    samples.push(start.elapsed().as_secs_f64() * 1e3);
                }
            }
            samples.sort_by(|x, y| x.partial_cmp(y).unwrap());
            samples[samples.len() / 2]
        };
        for _ in 0..2 {
            let unfused = run(false);
            let fused = run(true);
            eprintln!(
                "GDN_PREFILL_BENCH T={t} {layers} layers: unfused {unfused:.3} ms, fused {fused:.3} ms, ratio {:.3}",
                fused / unfused
            );
        }
    }

    /// Production prefill geometry (Hk = 16, Hv = 48, Dk = Dv = 128): the
    /// pre-norm conv-output views and gate/z views the layer hands the
    /// recurrence, plus the q/k the unfused chain normalizes once per chunk.
    struct SplitWindow {
        q_raw: MxArray,
        k_raw: MxArray,
        v: MxArray,
        a: MxArray,
        b: MxArray,
        z: MxArray,
        q_n: MxArray,
        k_n: MxArray,
    }

    struct SplitWeights {
        w: MxArray,
        a_log: MxArray,
        dt_bias: MxArray,
        wq: MxArray,
        wk: MxArray,
    }

    const SPLIT_HK: i64 = 16;
    const SPLIT_HV: i64 = 48;
    const SPLIT_D: i64 = 128;

    fn split_weights() -> SplitWeights {
        let inv_scale = (SPLIT_D as f64).powf(-0.5);
        SplitWeights {
            w: rand_bf16(&[SPLIT_D]).add_scalar(1.0).unwrap(),
            a_log: rand_f32(&[SPLIT_HV]),
            dt_bias: rand_f32(&[SPLIT_HV]),
            wq: MxArray::full(
                &[SPLIT_D],
                Either::A(inv_scale * inv_scale),
                Some(DType::BFloat16),
            )
            .unwrap(),
            wk: MxArray::full(&[SPLIT_D], Either::A(inv_scale), Some(DType::BFloat16)).unwrap(),
        }
    }

    fn split_window(t: usize, wt: &SplitWeights) -> SplitWindow {
        let (hk, hv, d, ti) = (SPLIT_HK, SPLIT_HV, SPLIT_D, t as i64);
        let conv = rand_gate(&[1, ti, 2 * hk * d + hv * d]);
        let q_raw = conv
            .slice_axis(2, 0, hk * d)
            .unwrap()
            .reshape(&[1, ti, hk, d])
            .unwrap();
        let k_raw = conv
            .slice_axis(2, hk * d, 2 * hk * d)
            .unwrap()
            .reshape(&[1, ti, hk, d])
            .unwrap();
        let v = conv
            .slice_axis(2, 2 * hk * d, 2 * hk * d + hv * d)
            .unwrap()
            .reshape(&[1, ti, hv, d])
            .unwrap();
        let ba = rand_bf16(&[1, ti, 2 * hv + 32]);
        let z = rand_gate(&[1, ti, 2 * hk * d + 2 * hv * d + 96])
            .slice_axis(2, 2 * hk * d + hv * d, 2 * hk * d + 2 * hv * d)
            .unwrap();
        let q_n = mlx_core::nn::rms_norm_scaled(&q_raw, &wt.wq, 1e-6).unwrap();
        let k_n = mlx_core::nn::rms_norm_scaled(&k_raw, &wt.wk, 1e-6).unwrap();
        SplitWindow {
            q_raw,
            k_raw,
            v,
            a: ba.slice_axis(2, hv, 2 * hv).unwrap(),
            b: ba.slice_axis(2, 0, hv).unwrap(),
            z,
            q_n,
            k_n,
        }
    }

    fn seg(x: &MxArray, s: usize, e: usize) -> MxArray {
        x.slice_axis(1, s as i64, e as i64).unwrap()
    }

    fn state_carry(state: MxArray) -> GdnCarry {
        GdnCarry {
            state: Some(state),
            history: None,
        }
    }

    /// `gated_delta_fused_prefill` on rows `[s, e)` (any T >= 1).
    fn fused_prefill_segment(
        win: &SplitWindow,
        wt: &SplitWeights,
        tiled: bool,
        s: usize,
        e: usize,
        carry: &GdnCarry,
    ) -> Result<(MxArray, GdnCarry)> {
        let (a, b, z) = (seg(&win.a, s, e), seg(&win.b, s, e), seg(&win.z, s, e));
        let (out, state) = gated_delta_fused_prefill(
            &seg(&win.q_raw, s, e),
            &seg(&win.k_raw, s, e),
            &seg(&win.v, s, e),
            carry.state.as_ref(),
            &GdnPrefill {
                a: &a,
                b: &b,
                a_log: &wt.a_log,
                dt_bias: &wt.dt_bias,
                wq: &wt.wq,
                wk: &wt.wk,
                qk_eps: 1e-6,
                tiled,
                tail: GdnTail {
                    z: &z,
                    norm_weight: &wt.w,
                    eps: 1e-6,
                    state_dst: None,
                },
            },
        )?
        .ok_or_else(|| Error::from_reason("fused prefill declined"))?;
        Ok((out, state_carry(state)))
    }

    /// The unfused `gated_delta_update` chain on rows `[s, e)`: the per-step
    /// kernel on q/k normalized once over the whole window. Output rows are
    /// the pre-tail `y` `[1, T, Hv, Dv]`.
    fn chain_segment(
        win: &SplitWindow,
        wt: &SplitWeights,
        tiled: bool,
        s: usize,
        e: usize,
        carry: &GdnCarry,
    ) -> Result<(MxArray, GdnCarry)> {
        let (y, state) = gated_delta_update_with_tape(
            &seg(&win.q_n, s, e),
            &seg(&win.k_n, s, e),
            &seg(&win.v, s, e),
            &seg(&win.a, s, e),
            &seg(&win.b, s, e),
            &wt.a_log,
            &wt.dt_bias,
            carry.state.as_ref(),
            None,
            true,
            tiled,
            None,
            None,
        )?;
        Ok((y, state_carry(state)))
    }

    /// A mix of entries chosen per segment length: the fused prefill for a
    /// segment of at least 64 rows, the unfused chain plus the unfused tail
    /// below. Not the layer's routing, which picks one entry for the whole
    /// window: the fused prefill from 64 rows, the fused tail
    /// (`gated_delta_update_fused`) for windows of at most 32 rows, and the
    /// chain for 33..=63 rows. Splitting across entries is bitwise only
    /// because they agree on any segment.
    fn routed_segment(
        win: &SplitWindow,
        wt: &SplitWeights,
        tiled: bool,
        s: usize,
        e: usize,
        carry: &GdnCarry,
    ) -> Result<(MxArray, GdnCarry)> {
        if e - s >= 64 {
            return fused_prefill_segment(win, wt, tiled, s, e, carry);
        }
        let (y, next) = chain_segment(win, wt, tiled, s, e, carry)?;
        Ok((unfused_tail(&y, &seg(&win.z, s, e), &wt.w, 1e-6), next))
    }

    fn assert_carry_bits(label: &str, want: &GdnCarry, got: &GdnCarry) {
        for (part, w, g) in [
            ("state", &want.state, &got.state),
            ("history", &want.history, &got.history),
        ] {
            match (w, g) {
                (Some(w), Some(g)) => {
                    assert_eq!(w.dtype().unwrap(), g.dtype().unwrap(), "{label} {part}");
                    assert_eq!(
                        w.shape().unwrap().as_ref(),
                        g.shape().unwrap().as_ref(),
                        "{label} {part}"
                    );
                    assert_eq!(max_ulps(w, g), 0, "{label} {part} differs");
                }
                (None, None) => {}
                _ => panic!("{label} {part}: carry presence differs"),
            }
        }
    }

    /// Checks one entry against its own unsplit dispatch: splitting at each
    /// row alone and at every row at once gives the same output rows and
    /// final carry bit for bit, and the carry captured at `c` equals the
    /// final carry of the entry run on rows `[0, c)` only.
    fn assert_split_identity(
        label: &str,
        t: usize,
        cuts: &[usize],
        init: &GdnCarry,
        segment: &mut dyn FnMut(usize, usize, &GdnCarry) -> Result<(MxArray, GdnCarry)>,
    ) {
        let whole = gated_delta_split_at(t, &[], init.clone(), &mut *segment).unwrap();
        assert!(whole.captured.is_empty());
        let prefix: Vec<GdnCarry> = cuts
            .iter()
            .map(|&c| segment(0, c, init).unwrap().1)
            .collect();
        let mut plans: Vec<Vec<usize>> = cuts.iter().map(|&c| vec![c]).collect();
        plans.push(cuts.to_vec());
        for plan in plans {
            let split = gated_delta_split_at(t, &plan, init.clone(), &mut *segment).unwrap();
            let tag = format!("{label} T={t} rows={plan:?}");
            assert_eq!(
                whole.y.shape().unwrap().as_ref(),
                split.y.shape().unwrap().as_ref(),
                "{tag} y shape"
            );
            assert_eq!(whole.y.dtype().unwrap(), split.y.dtype().unwrap(), "{tag}");
            let y_ulps = max_ulps(&whole.y, &split.y);
            eprintln!("GDN_SPLIT {tag}: y_ulps={y_ulps}");
            assert_eq!(y_ulps, 0, "{tag} y rows differ");
            assert_carry_bits(&format!("{tag} final"), &whole.carry, &split.carry);
            assert_eq!(split.captured.len(), plan.len(), "{tag}");
            for (c, got) in plan.iter().zip(&split.captured) {
                let i = cuts.iter().position(|x| x == c).unwrap();
                assert_carry_bits(&format!("{tag} captured@{c}"), &prefix[i], got);
            }
        }
    }

    fn split_cuts(t: usize) -> Vec<usize> {
        let mut cuts: Vec<usize> = [1, 16, 31, 32, 33, 63, 64, t - 1]
            .into_iter()
            .filter(|&c| c < t)
            .collect();
        cuts.dedup();
        cuts
    }

    /// Splitting the recurrence dispatch at capture rows is bitwise free on
    /// every prompt entry: the fused prefill, the unfused chain, and the
    /// layer's routing (fused for >= 64-row segments, chain + tail below),
    /// for zero (`None`) and random carried f32 states.
    #[test]
    fn split_recurrence_matches_unsplit_bit_for_bit() {
        if !unsafe { sys::mlx_metal_is_available() } {
            return;
        }
        let fused = fused_prefill_launches();
        if !fused {
            eprintln!("SKIP fused prefill split: this device cannot launch the fused prefill");
        }
        let wt = split_weights();
        for (t, tiled) in [(65usize, true), (65, false), (2048, true)] {
            let win = split_window(t, &wt);
            let cuts = if t == 2048 {
                vec![1, 64, 2047]
            } else {
                split_cuts(t)
            };
            let random = state_carry(rand_f32(&[1, SPLIT_HV, SPLIT_D, SPLIT_D]));
            let zero = GdnCarry {
                state: None,
                history: None,
            };
            let inits: &[(&str, &GdnCarry)] = if t == 2048 {
                &[("random", &random)]
            } else {
                &[("zero", &zero), ("random", &random)]
            };
            for &(init_name, init) in inits {
                let tag = |path: &str| format!("{path} tiled={tiled} init={init_name}");
                assert_split_identity(&tag("chain"), t, &cuts, init, &mut |s, e, c| {
                    chain_segment(&win, &wt, tiled, s, e, c)
                });
                if fused {
                    assert_split_identity(&tag("fused_prefill"), t, &cuts, init, &mut |s, e, c| {
                        fused_prefill_segment(&win, &wt, tiled, s, e, c)
                    });
                    // The routed split against the unsplit fused prefill:
                    // only bitwise because the fused prefill equals the
                    // chain + tail on any segment it is handed.
                    let whole = gated_delta_split_at(t, &[], init.clone(), |s, e, c| {
                        fused_prefill_segment(&win, &wt, tiled, s, e, c)
                    })
                    .unwrap();
                    let routed = gated_delta_split_at(t, &cuts, init.clone(), |s, e, c| {
                        routed_segment(&win, &wt, tiled, s, e, c)
                    })
                    .unwrap();
                    let y_ulps = max_ulps(&whole.y, &routed.y);
                    eprintln!("GDN_SPLIT {} T={t}: y_ulps={y_ulps}", tag("routed"));
                    assert_eq!(y_ulps, 0, "{} T={t} gated rows differ", tag("routed"));
                    assert_carry_bits(&tag("routed final"), &whole.carry, &routed.carry);
                }
            }
        }
    }

    /// `gated_delta_update_fused` on rows `[s, e)`: the fused tail the layer
    /// runs a capture window of at most 32 rows through, segment by segment.
    fn fused_tail_segment(
        win: &SplitWindow,
        wt: &SplitWeights,
        tiled: bool,
        s: usize,
        e: usize,
        carry: &GdnCarry,
    ) -> Result<(MxArray, GdnCarry)> {
        let z = seg(&win.z, s, e);
        let (out, state) = gated_delta_update_fused(
            &seg(&win.q_n, s, e),
            &seg(&win.k_n, s, e),
            &seg(&win.v, s, e),
            &seg(&win.a, s, e),
            &seg(&win.b, s, e),
            &wt.a_log,
            &wt.dt_bias,
            carry.state.as_ref(),
            None,
            true,
            tiled,
            None,
            GdnTail {
                z: &z,
                norm_weight: &wt.w,
                eps: 1e-6,
                state_dst: None,
            },
            None,
        )?
        .ok_or_else(|| Error::from_reason("fused tail declined"))?;
        Ok((out, state_carry(state)))
    }

    /// The fused tail split at every row of a 17..=32-row window (the
    /// short prefill tails and the prepared-gate windows a capture can land
    /// in) gives the unsplit dispatch's gated rows and final state bit for
    /// bit, and each captured state equals the window truncated there.
    #[test]
    fn split_fused_tail_matches_unsplit_bit_for_bit() {
        if !fused_step_launches() {
            eprintln!("SKIP fused tail split: this device cannot launch the fused GDN step");
            return;
        }
        let wt = split_weights();
        for (t, tiled) in [(17usize, true), (24, false), (32, true), (32, false)] {
            let win = split_window(t, &wt);
            let cuts: Vec<usize> = (1..t).collect();
            let random = state_carry(rand_f32(&[1, SPLIT_HV, SPLIT_D, SPLIT_D]));
            let zero = GdnCarry {
                state: None,
                history: None,
            };
            for (init_name, init) in [("zero", &zero), ("random", &random)] {
                assert_split_identity(
                    &format!("fused_tail tiled={tiled} init={init_name}"),
                    t,
                    &cuts,
                    init,
                    &mut |s, e, c| fused_tail_segment(&win, &wt, tiled, s, e, c),
                );
            }
        }
    }

    /// The fused-complete entry (prep + recurrence + tail, the decode/verify
    /// geometry, T <= 16) split at every row: the conv history is carried
    /// with the f32 state, and both match the unsplit dispatch bit for bit.
    #[test]
    fn split_complete_matches_unsplit_bit_for_bit() {
        if !(fused_step_launches() && fused_complete_launches()) {
            eprintln!("SKIP fused complete split: this device cannot launch the fused GDN kernels");
            return;
        }
        let (hk, hv, d, t) = (SPLIT_HK, SPLIT_HV, SPLIT_D, 16usize);
        let w_dim = 2 * hk * d + hv * d;
        let conv = MxArray::random_normal(&[w_dim, 4], 0.0, 0.2, Some(DType::Float32)).unwrap();
        let scale = MxArray::random_normal(&[hv], -0.5, 0.2, Some(DType::Float32)).unwrap();
        let dt = rand_f32(&[hv]);
        let w = rand_bf16(&[d]).add_scalar(1.0).unwrap();
        let qkvz = rand_gate(&[1, t as i64, w_dim + hv * d]);
        let qkv = qkvz.slice_axis(2, 0, w_dim).unwrap();
        let z = qkvz.slice_axis(2, w_dim, w_dim + hv * d).unwrap();
        let ba = rand_bf16(&[1, t as i64, 2 * hv + 32]);
        let b = ba.slice_axis(2, 0, hv).unwrap();
        let a = ba.slice_axis(2, hv, 2 * hv).unwrap();
        let mut segment = |s: usize, e: usize, carry: &GdnCarry| -> Result<(MxArray, GdnCarry)> {
            let (qkv, a, b, z) = (seg(&qkv, s, e), seg(&a, s, e), seg(&b, s, e), seg(&z, s, e));
            let out = gated_delta_fused_complete(
                &GdnPrologue {
                    qkv: &qkv,
                    a: &a,
                    b: &b,
                    conv: &conv,
                    history: carry.history.as_ref().unwrap(),
                    scale: &scale,
                    dt_bias: &dt,
                    history_dst: None,
                },
                carry.state.as_ref().unwrap(),
                &GdnTail {
                    z: &z,
                    norm_weight: &w,
                    eps: 1e-6,
                    state_dst: None,
                },
            )
            .ok_or_else(|| Error::from_reason("fused complete declined"))?;
            Ok((
                out.out,
                GdnCarry {
                    state: Some(out.state),
                    history: Some(out.history),
                },
            ))
        };
        let cuts: Vec<usize> = (1..t).collect();
        for (init_name, init) in [
            (
                "zero",
                GdnCarry {
                    state: Some(MxArray::zeros(&[1, hv, d, d], Some(DType::Float32)).unwrap()),
                    history: Some(MxArray::zeros(&[3, w_dim], Some(DType::BFloat16)).unwrap()),
                },
            ),
            (
                "random",
                GdnCarry {
                    state: Some(rand_f32(&[1, hv, d, d])),
                    history: Some(rand_bf16(&[3, w_dim])),
                },
            ),
        ] {
            assert_split_identity(
                &format!("fused_complete init={init_name}"),
                t,
                &cuts,
                &init,
                &mut segment,
            );
        }
    }

    /// A split row at the window end adds no segment and captures the final
    /// carry; out-of-range or unordered rows are refused before any segment
    /// runs.
    #[test]
    fn split_rows_contract() {
        let mut calls = Vec::new();
        let unit = |s: usize, e: usize| {
            MxArray::full(
                &[1, (e - s) as i64],
                Either::A(s as f64),
                Some(DType::Float32),
            )
            .unwrap()
        };
        let mut segment = |s: usize, e: usize, _: &GdnCarry| -> Result<(MxArray, GdnCarry)> {
            calls.push((s, e));
            Ok((unit(s, e), state_carry(unit(0, e))))
        };
        let none = || GdnCarry {
            state: None,
            history: None,
        };
        let split = gated_delta_split_at(5, &[2, 5], none(), &mut segment).unwrap();
        assert_eq!(split.y.shape().unwrap().as_ref(), [1, 5]);
        assert_eq!(split.captured.len(), 2);
        assert_eq!(
            split.captured[1]
                .state
                .as_ref()
                .unwrap()
                .shape()
                .unwrap()
                .as_ref(),
            [1, 5]
        );
        assert_carry_bits("end row", &split.captured[1], &split.carry);
        for bad in [&[0usize][..], &[6], &[3, 3], &[4, 2]] {
            assert!(gated_delta_split_at(5, bad, none(), &mut segment).is_err());
        }
        assert!(gated_delta_split_at(0, &[], none(), &mut segment).is_err());
        drop(segment);
        assert_eq!(calls, [(0, 2), (2, 5)]);
    }

    /// Masked Metal `gated_delta_kernel` (`HAS_MASK=1`) must zero masked `y`
    /// timesteps rather than leaving recycled Metal pool memory (e.g. NaN)
    /// untouched, match unmasked per-row runs on all valid timesteps and final
    /// states, and reject mismatched mask shapes or dtypes.
    #[test]
    fn metal_masked_gated_delta_zeroes_masked_y_and_validates_mask() {
        if !unsafe { sys::mlx_metal_is_available() } {
            return;
        }
        let (b, hk, hv, dk, dv, t) = (3i64, 2i64, 4i64, 32i64, 32i64, 8i64);
        let (tape, state0) = tape_and_state(b, hk, hv, dk, dv, t);
        MxArray::eval_arrays(&[&tape.q, &tape.k, &tape.v, &tape.g, &tape.beta, &state0]).unwrap();

        // Row 0: full-length (8 valid); Row 1: partially masked (3 valid);
        // Row 2: all-masked (0 valid).
        let valid_lens = [8usize, 3, 0];
        let mut mask_vals = vec![0i32; (b * t) as usize];
        for (row, &len) in valid_lens.iter().enumerate() {
            for step in 0..len {
                mask_vals[row * t as usize + step] = 1;
            }
        }
        let mask = MxArray::from_int32(&mask_vals, &[b, t])
            .unwrap()
            .greater(&MxArray::scalar_int(0).unwrap())
            .unwrap();
        mask.eval();

        // Poison the Metal allocator pool with evaluated NaN-filled BF16
        // arrays matching `y`'s exact `[B, T, Hv, Dv]` shape before launching
        // the masked kernel.
        {
            let nan_poison: Vec<MxArray> = (0..8)
                .map(|_| {
                    MxArray::full(&[b, t, hv, dv], Either::A(f64::NAN), Some(DType::BFloat16))
                        .unwrap()
                })
                .collect();
            let refs: Vec<&MxArray> = nan_poison.iter().collect();
            MxArray::eval_arrays(&refs).unwrap();
            let sample = nan_poison[0]
                .astype(DType::Float32)
                .unwrap()
                .to_float32()
                .unwrap();
            assert!(sample[0].is_nan(), "NaN poison buffer must hold NaN");
        }

        let (y, final_state) = gated_delta_kernel(
            &tape.q,
            &tape.k,
            &tape.v,
            &tape.g,
            &tape.beta,
            &state0,
            Some(&mask),
        )
        .unwrap();
        MxArray::eval_arrays(&[&y, &final_state]).unwrap();
        assert_eq!(y.dtype().unwrap(), DType::BFloat16);
        assert_eq!(final_state.dtype().unwrap(), DType::Float32);

        let y_f32 = y.astype(DType::Float32).unwrap().to_float32().unwrap();
        let stride_t = (hv * dv) as usize;
        let stride_b = (t as usize) * stride_t;
        for (row, &len) in valid_lens.iter().enumerate() {
            for step in 0..(t as usize) {
                let base = row * stride_b + step * stride_t;
                for off in 0..stride_t {
                    let val = y_f32[base + off];
                    assert!(
                        val.is_finite(),
                        "non-finite y at row={row} t={step} off={off}: {val}"
                    );
                    if step >= len {
                        assert_eq!(
                            val, 0.0,
                            "masked y at row={row} t={step} off={off} must be 0.0, got {val}"
                        );
                    }
                }
            }
        }

        for (row, &len) in valid_lens.iter().enumerate() {
            let r = row as i64;
            let s0_row = state0.slice_axis(0, r, r + 1).unwrap();
            let s_got = final_state.slice_axis(0, r, r + 1).unwrap();
            if len == 0 {
                assert_eq!(
                    max_ulps(&s0_row, &s_got),
                    0,
                    "all-masked row {row} state must remain identical to state0"
                );
                continue;
            }
            let len_i64 = len as i64;
            let q_row = tape
                .q
                .slice_axis(0, r, r + 1)
                .unwrap()
                .slice_axis(1, 0, len_i64)
                .unwrap();
            let k_row = tape
                .k
                .slice_axis(0, r, r + 1)
                .unwrap()
                .slice_axis(1, 0, len_i64)
                .unwrap();
            let v_row = tape
                .v
                .slice_axis(0, r, r + 1)
                .unwrap()
                .slice_axis(1, 0, len_i64)
                .unwrap();
            let g_row = tape
                .g
                .slice_axis(0, r, r + 1)
                .unwrap()
                .slice_axis(1, 0, len_i64)
                .unwrap();
            let beta_row = tape
                .beta
                .slice_axis(0, r, r + 1)
                .unwrap()
                .slice_axis(1, 0, len_i64)
                .unwrap();
            let (y_ref, s_ref) =
                gated_delta_kernel(&q_row, &k_row, &v_row, &g_row, &beta_row, &s0_row, None)
                    .unwrap();
            let y_got = y
                .slice_axis(0, r, r + 1)
                .unwrap()
                .slice_axis(1, 0, len_i64)
                .unwrap();
            MxArray::eval_arrays(&[&y_ref, &s_ref, &y_got]).unwrap();
            assert_eq!(
                max_ulps(&y_ref, &y_got),
                0,
                "row {row} valid y timesteps diverged from unmasked reference"
            );
            assert_eq!(
                max_ulps(&s_ref, &s_got),
                0,
                "row {row} final state diverged from unmasked reference"
            );
        }

        let bad_batch_mask = MxArray::ones(&[1, t], Some(DType::Int32))
            .unwrap()
            .greater(&MxArray::scalar_int(0).unwrap())
            .unwrap();
        assert!(
            gated_delta_kernel(
                &tape.q,
                &tape.k,
                &tape.v,
                &tape.g,
                &tape.beta,
                &state0,
                Some(&bad_batch_mask),
            )
            .is_err(),
            "mask with batch dim 1 != B must be rejected"
        );
        let bad_time_mask = MxArray::ones(&[b, t - 1], Some(DType::Int32))
            .unwrap()
            .greater(&MxArray::scalar_int(0).unwrap())
            .unwrap();
        assert!(
            gated_delta_kernel(
                &tape.q,
                &tape.k,
                &tape.v,
                &tape.g,
                &tape.beta,
                &state0,
                Some(&bad_time_mask),
            )
            .is_err(),
            "mask with time dim T-1 != T must be rejected"
        );
        let bad_rank_mask = MxArray::ones(&[b * t], Some(DType::Int32))
            .unwrap()
            .greater(&MxArray::scalar_int(0).unwrap())
            .unwrap();
        assert!(
            gated_delta_kernel(
                &tape.q,
                &tape.k,
                &tape.v,
                &tape.g,
                &tape.beta,
                &state0,
                Some(&bad_rank_mask),
            )
            .is_err(),
            "1D mask must be rejected"
        );
        let bad_dtype_mask = MxArray::ones(&[b, t], Some(DType::Int32)).unwrap();
        assert!(
            gated_delta_kernel(
                &tape.q,
                &tape.k,
                &tape.v,
                &tape.g,
                &tape.beta,
                &state0,
                Some(&bad_dtype_mask),
            )
            .is_err(),
            "non-bool mask must be rejected"
        );
    }
}
