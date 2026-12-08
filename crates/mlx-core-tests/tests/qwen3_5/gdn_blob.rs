pub(crate) use mlx_core::models::qwen3_5::gdn_blob::*;
#[allow(unused_imports)]
pub(crate) use napi::bindgen_prelude::{Error, Result};

#[allow(unused_imports)]
pub(crate) use mlx_core::array::{DType, MxArray};
#[allow(unused_imports)]
pub(crate) use mlx_core::models::qwen3_5::arrays_cache::ArraysCache;
#[allow(unused_imports)]
pub(crate) use mlx_core::models::qwen3_5::dflash2::DFLASH2_VERIFY_ROWS;
#[allow(unused_imports)]
pub(crate) use mlx_core::models::qwen3_5::gated_delta::GdnKernelTape;
#[allow(unused_imports)]
pub(crate) use mlx_core::models::qwen3_5::gated_delta_net::{
    GatedDeltaNet, GdnLayerTape, GdnWaveLane,
};
#[allow(unused_imports)]
pub(crate) use mlx_core::models::qwen3_5::layer_cache::Qwen3_5LayerCache;

mod tests {
    use super::*;
    use mlx_core::models::qwen3_5::arrays_cache::ArraysCache;
    use mlx_core::nn::Activations;
    use mlx_sys as sys;

    fn metal() -> bool {
        unsafe { sys::mlx_metal_is_available() }
    }

    fn rand_bf16(shape: &[i64]) -> MxArray {
        MxArray::random_normal(shape, 0.0, 0.3, Some(DType::Float32))
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap()
    }

    fn bytes_equal(a: &MxArray, b: &MxArray) -> bool {
        let af = a.astype(DType::Float32).unwrap().to_float32().unwrap();
        let bf = b.astype(DType::Float32).unwrap().to_float32().unwrap();
        a.shape().unwrap().as_ref() == b.shape().unwrap().as_ref()
            && af
                .as_ref()
                .iter()
                .zip(bf.as_ref().iter())
                .all(|(x, y)| x.to_bits() == y.to_bits())
    }

    fn aliases(a: &MxArray, b: &MxArray) -> bool {
        MxArray::eval_arrays(&[a, b]).unwrap();
        unsafe { sys::mlx_array_aliases(a.as_raw_ptr(), b.as_raw_ptr()) }
    }

    /// Production-shaped (Hk 16, Hv 48, Dk = Dv 128, conv 4 x 10240) model
    /// with `n_linear` GDN layers interleaved with one full-attention slot,
    /// and a verify tape of `window` rows per layer.
    struct Fixture {
        caches: Vec<Qwen3_5LayerCache>,
        tape: Vec<Option<GdnLayerTape>>,
    }

    fn fixture(n_linear: usize, window: i64) -> Fixture {
        let (hk, hv, dk, dv, width) = (16i64, 48i64, 128i64, 128i64, 10240i64);
        let mut caches = Vec::new();
        let mut tape = Vec::new();
        for layer in 0..n_linear + 1 {
            if layer == n_linear / 2 {
                // A full-attention slot in the middle: not packed.
                caches.push(Qwen3_5LayerCache::new_full_attention());
                tape.push(None);
            }
            let mut arrays = ArraysCache::new(2);
            arrays.set(0, rand_bf16(&[1, 3, width])).unwrap();
            arrays
                .set(
                    1,
                    MxArray::random_normal(&[1, hv, dv, dk], 0.0, 0.3, Some(DType::Float32))
                        .unwrap(),
                )
                .unwrap();
            caches.push(Qwen3_5LayerCache::Linear(arrays));
            let gate = |dtype: DType| {
                Activations::sigmoid(
                    &MxArray::random_normal(&[1, window, hv], 0.0, 1.0, Some(DType::Float32))
                        .unwrap(),
                )
                .unwrap()
                .astype(dtype)
                .unwrap()
            };
            tape.push(Some(GdnLayerTape {
                kernel: GdnKernelTape {
                    q: rand_bf16(&[1, window, hk, dk]),
                    k: rand_bf16(&[1, window, hk, dk]),
                    v: rand_bf16(&[1, window, hv, dv]),
                    g: gate(DType::Float32),
                    beta: gate(DType::BFloat16),
                    tiled_heads: hk != hv,
                },
                qkv: rand_bf16(&[1, window, width]),
                conv_kernel_dim: 4,
            }));
        }
        // Drop the trailing extra linear layer so the count is exact.
        caches.pop();
        tape.pop();
        Fixture { caches, tape }
    }

    fn linear_states(caches: &[Qwen3_5LayerCache]) -> Vec<(MxArray, MxArray)> {
        caches
            .iter()
            .filter_map(|cache| match cache {
                Qwen3_5LayerCache::Linear(arrays) => Some((
                    arrays.get(0).unwrap().clone(),
                    arrays.get(1).unwrap().clone(),
                )),
                _ => None,
            })
            .collect()
    }

    #[test]
    fn pack_and_views_keep_every_layer_byte_identical() {
        if !metal() {
            return;
        }
        let mut fx = fixture(5, 8);
        let before = linear_states(&fx.caches);
        let blobs = GdnStateBlobs::pack(&fx.caches, true)
            .unwrap()
            .expect("packable");
        assert_eq!(blobs.layers, vec![0, 1, 3, 4, 5]);
        assert_eq!(blobs.conv.shape().unwrap().as_ref(), [5, 3, 10240]);
        assert_eq!(blobs.recurrent.shape().unwrap().as_ref(), [5, 48, 128, 128]);
        blobs.apply_views(&mut fx.caches).unwrap();
        let after = linear_states(&fx.caches);
        for ((c0, r0), (c1, r1)) in before.iter().zip(after.iter()) {
            assert!(bytes_equal(c0, c1), "conv view differs");
            assert!(bytes_equal(r0, r1), "recurrent view differs");
        }
        // Nothing pending after a pack: the zero one-row tape and keep 0.
        let fold = blobs.pending(0).unwrap();
        assert_eq!(fold[0].shape().unwrap().as_ref(), [1, 1, 16, 128]);
        assert_eq!(fold[4].shape().unwrap().as_ref(), [1, 1, 10240]);
        assert_eq!(fold[5].to_int32().unwrap().as_ref(), [0]);
        // An empty slot is not packable.
        fx.caches[0].reset();
        assert!(GdnStateBlobs::pack(&fx.caches, true).unwrap().is_none());
    }

    /// Splash `swapDecodeParity` + the finish settle: `retain` takes keep
    /// 1..=8 within the tape, swaps the two cells (the new current is the
    /// old spare buffer and the next destinations are the old current
    /// rows) and holds the verify tape and keep as the pending fold inputs;
    /// `settle` leaves every layer at `replay_into` of the pending rows from
    /// the cells the slots hold, grouped heads through the expanded keys.
    /// Mutations: R1 (keep 0 accepted) and E1 (no grouped expansion) red.
    #[test]
    fn retain_swaps_parity_and_settle_matches_replay() {
        if !metal() {
            return;
        }
        for tiled in [true, false] {
            for keep in 1..=DFLASH2_VERIFY_ROWS {
                let tag = format!("tiled={tiled} keep={keep}");
                let mut fx = fixture(7, 8);
                let mut blobs = GdnStateBlobs::pack(&fx.caches, tiled)
                    .unwrap()
                    .expect("packable");
                blobs.apply_views(&mut fx.caches).unwrap();
                let (current, spare) = (blobs.recurrent.clone(), blobs.spare.1.clone());
                let (current_conv, spare_conv) = (blobs.conv.clone(), blobs.spare.0.clone());
                for bad in [0, DFLASH2_VERIFY_ROWS + 1] {
                    assert!(blobs.retain(&fx.tape, bad).is_err(), "{tag}: keep {bad}");
                }
                let short = fx
                    .tape
                    .iter()
                    .map(|t| {
                        t.as_ref().map(|t| GdnLayerTape {
                            kernel: GdnKernelTape {
                                q: t.kernel.q.slice_axis(1, 0, 4).unwrap(),
                                k: t.kernel.k.slice_axis(1, 0, 4).unwrap(),
                                v: t.kernel.v.slice_axis(1, 0, 4).unwrap(),
                                g: t.kernel.g.slice_axis(1, 0, 4).unwrap(),
                                beta: t.kernel.beta.slice_axis(1, 0, 4).unwrap(),
                                tiled_heads: t.kernel.tiled_heads,
                            },
                            qkv: t.qkv.slice_axis(1, 0, 4).unwrap(),
                            conv_kernel_dim: 4,
                        })
                    })
                    .collect::<Vec<_>>();
                assert!(
                    blobs.retain(&short, 5).is_err(),
                    "{tag}: keep past the tape"
                );
                assert!(
                    blobs.pending.is_none(),
                    "{tag}: a refused keep retains nothing"
                );
                blobs.retain(&fx.tape, keep).unwrap();
                assert!(aliases(&blobs.recurrent, &spare), "{tag}: current state");
                assert!(aliases(&blobs.conv, &spare_conv), "{tag}: current conv");
                assert!(aliases(&blobs.spare.1, &current), "{tag}: spare state");
                assert!(aliases(&blobs.spare.0, &current_conv), "{tag}: spare conv");
                assert!(aliases(
                    &blobs.destinations().state[2],
                    &current.slice_axis(0, 2, 3).unwrap()
                ));
                for (row, &layer) in blobs.layers.iter().enumerate() {
                    let t = fx.tape[layer].as_ref().unwrap();
                    let fold = blobs.pending(row).unwrap();
                    for (got, want) in fold.iter().zip([
                        &t.kernel.k,
                        &t.kernel.v,
                        &t.kernel.g,
                        &t.kernel.beta,
                        &t.qkv,
                    ]) {
                        assert!(aliases(got, want), "{tag}: pending row {row}");
                    }
                    assert_eq!(fold[5].to_int32().unwrap().as_ref(), [keep as i32]);
                }
                let before = linear_states(&fx.caches);
                let mut reference = Vec::new();
                for (row, &layer) in blobs.layers.iter().enumerate() {
                    let t = fx.tape[layer].as_ref().unwrap();
                    let k = if tiled {
                        t.kernel.k.clone()
                    } else {
                        t.kernel.k.repeat(3, 2).unwrap()
                    };
                    let expanded = GdnLayerTape {
                        kernel: GdnKernelTape {
                            q: k.clone(),
                            k,
                            v: t.kernel.v.clone(),
                            g: t.kernel.g.clone(),
                            beta: t.kernel.beta.clone(),
                            tiled_heads: tiled,
                        },
                        qkv: t.qkv.clone(),
                        conv_kernel_dim: 4,
                    };
                    let mut arrays = ArraysCache::new(2);
                    expanded
                        .replay_into(
                            &mut arrays,
                            Some(&before[row].0),
                            Some(&before[row].1),
                            keep,
                        )
                        .unwrap();
                    reference.push((
                        arrays.get(0).unwrap().clone(),
                        arrays.get(1).unwrap().clone(),
                    ));
                }
                blobs.settle(&mut fx.caches).unwrap();
                assert!(
                    blobs.pending.is_none(),
                    "{tag}: settle clears the pending rows"
                );
                for (row, ((rc, rr), (sc, sr))) in reference
                    .iter()
                    .zip(linear_states(&fx.caches).iter())
                    .enumerate()
                {
                    assert!(bytes_equal(rc, sc), "{tag}: conv row {row}");
                    assert!(bytes_equal(rr, sr), "{tag}: state row {row}");
                }
            }
        }
    }

    #[test]
    fn cuda_pack_verify_retract_retain_and_settle_match_replay() {
        if !mlx_core::accelerator::cuda_ops_available()
            || mlx_core::engine::persistence::compiled_forward_backend_available()
        {
            return;
        }
        for tiled in [true, false] {
            for keep in [1, 5, DFLASH2_VERIFY_ROWS] {
                let tag = format!("cuda tiled={tiled} keep={keep}");
                let mut fx = fixture(5, 8);
                let initial = linear_states(&fx.caches);
                let mut blobs = GdnStateBlobs::pack(&fx.caches, tiled)
                    .unwrap()
                    .expect("packable");
                assert!(blobs.cuda_cells.is_some(), "{tag}: uses cuda_cells");
                assert!(blobs.uses_cuda_cells(), "{tag}: uses_cuda_cells()");
                assert_eq!(blobs.verify_cell_count(), 5, "{tag}: verify_cell_count");
                assert!(blobs.has_verify_cells(5), "{tag}: has_verify_cells(5)");
                assert!(!blobs.has_verify_cells(4), "{tag}: rejects wrong n_linear");
                assert_eq!(blobs.spare_bytes(), 0, "{tag}: zero Metal spare allocation");
                assert_eq!(blobs.layers, vec![0, 1, 3, 4, 5]);
                assert!(
                    blobs.retain(&fx.tape, keep).is_err(),
                    "{tag}: retain without caches must fail on CUDA"
                );
                blobs.apply_views(&mut fx.caches).unwrap();
                for ((c0, r0), (c1, r1)) in initial.iter().zip(linear_states(&fx.caches).iter()) {
                    assert!(bytes_equal(c0, c1), "{tag}: initial conv view");
                    assert!(bytes_equal(r0, r1), "{tag}: initial recurrent view");
                }
                // verify_cell populates 0/1 and 4..10 without Metal destination slots 2/3.
                let first_linear = fx.caches[0].as_arrays_cache_mut().unwrap();
                let cell = blobs.verify_cell(first_linear, 0).unwrap();
                assert!(cell.get(0).is_some() && cell.get(1).is_some());
                assert!(cell.get(2).is_none() && cell.get(3).is_none());
                assert_eq!(cell.get(9).unwrap().to_int32().unwrap().as_ref(), [0]);
                // Simulated verify writes folded states into caches; a retract restores initial cells.
                let mut folded_states = Vec::new();
                for &layer in &blobs.layers {
                    let arrays = fx.caches[layer].as_arrays_cache_mut().unwrap();
                    let next_conv = rand_bf16(&[1, 3, 10240]);
                    let next_rec =
                        MxArray::random_normal(&[1, 48, 128, 128], 0.0, 0.3, Some(DType::Float32))
                            .unwrap();
                    arrays.set(0, next_conv.clone()).unwrap();
                    arrays.set(1, next_rec.clone()).unwrap();
                    folded_states.push((next_conv, next_rec));
                }
                blobs.apply_views(&mut fx.caches).unwrap();
                for ((c0, r0), (c1, r1)) in initial.iter().zip(linear_states(&fx.caches).iter()) {
                    assert!(bytes_equal(c0, c1), "{tag}: retract restored conv");
                    assert!(bytes_equal(r0, r1), "{tag}: retract restored recurrent");
                }
                // Bad retain_from_caches leaves state untouched.
                for bad in [0, DFLASH2_VERIFY_ROWS + 1] {
                    assert!(
                        blobs.retain_from_caches(&fx.tape, bad, &fx.caches).is_err(),
                        "{tag}: bad keep {bad}"
                    );
                }
                assert!(blobs.pending.is_none());
                // Now commit folded_states + tape via retain_from_caches.
                for (row, &layer) in blobs.layers.iter().enumerate() {
                    let arrays = fx.caches[layer].as_arrays_cache_mut().unwrap();
                    arrays.set(0, folded_states[row].0.clone()).unwrap();
                    arrays.set(1, folded_states[row].1.clone()).unwrap();
                }
                blobs
                    .retain_from_caches(&fx.tape, keep, &fx.caches)
                    .unwrap();
                // Subsequent retract restores the committed folded_states, not initial.
                for &layer in &blobs.layers {
                    let arrays = fx.caches[layer].as_arrays_cache_mut().unwrap();
                    arrays.set(0, rand_bf16(&[1, 3, 10240])).unwrap();
                }
                blobs.apply_views(&mut fx.caches).unwrap();
                for ((fc, fr), (cc, cr)) in
                    folded_states.iter().zip(linear_states(&fx.caches).iter())
                {
                    assert!(bytes_equal(fc, cc), "{tag}: post-commit conv view");
                    assert!(bytes_equal(fr, cr), "{tag}: post-commit recurrent view");
                }
                for row in 0..blobs.layers.len() {
                    assert_eq!(
                        blobs.pending(row).unwrap()[5].to_int32().unwrap().as_ref(),
                        [keep as i32]
                    );
                }
                // settle matches exact replay_into from folded_states.
                let mut reference = Vec::new();
                for (row, &layer) in blobs.layers.iter().enumerate() {
                    let t = fx.tape[layer].as_ref().unwrap();
                    let k = if tiled {
                        t.kernel.k.clone()
                    } else {
                        t.kernel.k.repeat(3, 2).unwrap()
                    };
                    let expanded = GdnLayerTape {
                        kernel: GdnKernelTape {
                            q: k.clone(),
                            k,
                            v: t.kernel.v.clone(),
                            g: t.kernel.g.clone(),
                            beta: t.kernel.beta.clone(),
                            tiled_heads: tiled,
                        },
                        qkv: t.qkv.clone(),
                        conv_kernel_dim: 4,
                    };
                    let mut arrays = ArraysCache::new(2);
                    expanded
                        .replay_into(
                            &mut arrays,
                            Some(&folded_states[row].0),
                            Some(&folded_states[row].1),
                            keep,
                        )
                        .unwrap();
                    reference.push((
                        arrays.get(0).unwrap().clone(),
                        arrays.get(1).unwrap().clone(),
                    ));
                }
                blobs.settle(&mut fx.caches).unwrap();
                assert!(blobs.pending.is_none());
                for (row, ((rc, rr), (sc, sr))) in reference
                    .iter()
                    .zip(linear_states(&fx.caches).iter())
                    .enumerate()
                {
                    assert!(bytes_equal(rc, sc), "{tag}: settled conv row {row}");
                    assert!(bytes_equal(rr, sr), "{tag}: settled state row {row}");
                }
                // Even apply_views after settle keeps the settled frontier.
                blobs.apply_views(&mut fx.caches).unwrap();
                for (row, ((rc, rr), (sc, sr))) in reference
                    .iter()
                    .zip(linear_states(&fx.caches).iter())
                    .enumerate()
                {
                    assert!(
                        bytes_equal(rc, sc),
                        "{tag}: post-settle apply_views conv row {row}"
                    );
                    assert!(
                        bytes_equal(rr, sr),
                        "{tag}: post-settle apply_views state row {row}"
                    );
                }
            }
        }
    }
}
