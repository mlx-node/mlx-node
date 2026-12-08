pub(crate) use mlx_core::models::qwen3_5::layer_cache::*;
#[allow(unused_imports)]
pub(crate) use napi::bindgen_prelude::{Error, Result};

#[allow(unused_imports)]
pub(crate) use mlx_core::array::{DType, MxArray};
#[allow(unused_imports)]
pub(crate) use mlx_core::models::qwen3_5::arrays_cache::ArraysCache;
#[allow(unused_imports)]
pub(crate) use mlx_core::models::qwen3_5::config::Qwen3_5Config;
#[allow(unused_imports)]
pub(crate) use mlx_core::transformer::KVCache;

mod tests {
    use super::*;

    /// Best-effort eval that swallows Metal-unavailable failures so the test
    /// suite still runs on hosts without a GPU.
    fn try_eval_or_skip(arr: &MxArray, label: &str) -> bool {
        // `MxArray::eval` is infallible at the FFI level, but the subsequent
        // data-copy (`to_float32`) is the path that surfaces Metal init
        // failures. We try it once and signal the caller to skip on error.
        arr.eval();
        if let Err(e) = arr.to_float32() {
            let msg = e.reason.to_string();
            if msg.contains("Metal") || msg.contains("device") || msg.contains("metal") {
                eprintln!("skipping {label}: Metal unavailable ({msg})");
                return false;
            }
            // Surface unexpected errors loudly.
            panic!("unexpected eval failure in {label}: {msg}");
        }
        true
    }

    fn vec_of(arr: &MxArray) -> Vec<f32> {
        arr.eval();
        arr.to_float32().expect("to_float32").to_vec()
    }

    #[test]
    fn snapshot_linear_byte_equality() {
        let mut cache = Qwen3_5LayerCache::new_linear();
        let arrays = cache.as_arrays_cache_mut().expect("Linear cache");

        let conv0 = MxArray::from_float32(&[1.0, 2.0, 3.0, 4.0], &[1, 4]).unwrap();
        let rec0 = MxArray::from_float32(&[5.0, 6.0, 7.0, 8.0, 9.0], &[1, 5]).unwrap();
        if !try_eval_or_skip(&conv0, "snapshot_linear_byte_equality::seed") {
            return;
        }
        arrays.set(0, conv0).unwrap();
        arrays.set(1, rec0).unwrap();

        let snap = cache.snapshot().expect("snapshot");
        match &snap {
            Qwen3_5LayerSnapshot::Linear {
                conv_state,
                recurrent_state,
            } => {
                assert!(conv_state.is_some());
                assert!(recurrent_state.is_some());
                // Do not evaluate the snapshot before replacing the live
                // slots: its immutable aliases must preserve the old values
                // independently of when the lazy graph is evaluated.
            }
            _ => panic!("expected Linear snapshot"),
        }

        // Mutate both arrays by replacing the cache slots with junk.
        let arrays = cache.as_arrays_cache_mut().unwrap();
        arrays
            .set(
                0,
                MxArray::from_float32(&[-1.0, -2.0, -3.0, -4.0], &[1, 4]).unwrap(),
            )
            .unwrap();
        arrays
            .set(
                1,
                MxArray::from_float32(&[-5.0, -6.0, -7.0, -8.0, -9.0], &[1, 5]).unwrap(),
            )
            .unwrap();

        // Restore and confirm byte-for-byte equality with the original seeds.
        cache.restore(&snap).expect("restore");
        let arrays = cache.as_arrays_cache_mut().unwrap();
        assert_eq!(
            vec_of(arrays.get(0).expect("conv_state restored")),
            vec![1.0, 2.0, 3.0, 4.0]
        );
        assert_eq!(
            vec_of(arrays.get(1).expect("recurrent_state restored")),
            vec![5.0, 6.0, 7.0, 8.0, 9.0]
        );
    }

    #[test]
    fn snapshot_linear_empty_slots_round_trip() {
        // Snapshotting an empty Linear cache must yield None/None and restore
        // must reset the cache (no panics, no dangling state).
        let mut cache = Qwen3_5LayerCache::new_linear();
        let snap = cache.snapshot().expect("snapshot empty");
        match &snap {
            Qwen3_5LayerSnapshot::Linear {
                conv_state,
                recurrent_state,
            } => {
                assert!(conv_state.is_none());
                assert!(recurrent_state.is_none());
            }
            _ => panic!("expected Linear snapshot"),
        }

        // Fill the cache, then restore from the empty snapshot — both slots
        // should clear.
        let arrays = cache.as_arrays_cache_mut().unwrap();
        let filler = MxArray::from_float32(&[1.0], &[1, 1]).unwrap();
        arrays.set(0, filler.clone()).unwrap();
        arrays.set(1, filler).unwrap();

        cache.restore(&snap).expect("restore");
        let arrays = cache.as_arrays_cache_mut().unwrap();
        assert!(arrays.get(0).is_none());
        assert!(arrays.get(1).is_none());
    }

    #[test]
    fn restore_variant_mismatch_errors() {
        let full_snap = Qwen3_5LayerSnapshot::FullAttention;
        let mut linear = Qwen3_5LayerCache::new_linear();
        let err = linear
            .restore(&full_snap)
            .expect_err("Linear cache must reject FullAttention snapshot");
        assert!(
            err.reason.to_string().contains("FullAttention"),
            "error message should name the offending variant: {err}",
        );

        // And the reverse direction.
        let linear_snap = Qwen3_5LayerSnapshot::Linear {
            conv_state: None,
            recurrent_state: None,
        };
        let mut full = Qwen3_5LayerCache::new_full_attention();
        let err = full
            .restore(&linear_snap)
            .expect_err("FullAttention cache must reject Linear snapshot");
        assert!(
            err.reason.to_string().contains("Linear"),
            "error message should name the offending variant: {err}",
        );
    }

    #[test]
    fn snapshot_all_restore_all_round_trip() {
        let mut caches = vec![
            Qwen3_5LayerCache::new_full_attention(),
            Qwen3_5LayerCache::new_linear(),
        ];

        // Prime the linear cache.
        if let Some(arrays) = caches[1].as_arrays_cache_mut() {
            let c0 = MxArray::from_float32(&[7.0, 8.0], &[1, 2]).unwrap();
            arrays.set(0, c0).unwrap();
        }

        let snaps = snapshot_all_mtp(&caches).expect("snapshot_all_mtp");
        assert_eq!(snaps.len(), 2);

        // Advance the linear cache past the snapshot.
        if let Some(arrays) = caches[1].as_arrays_cache_mut() {
            arrays
                .set(0, MxArray::from_float32(&[-1.0, -2.0], &[1, 2]).unwrap())
                .unwrap();
        }

        restore_all(&mut caches, &snaps).expect("restore_all");

        if let Some(arrays) = caches[1].as_arrays_cache_mut() {
            assert_eq!(
                vec_of(arrays.get(0).expect("conv_state restored")),
                vec![7.0, 8.0]
            );
        }
    }

    #[test]
    fn snapshot_all_mtp_keeps_a_fullattention_placeholder() {
        // Mirror the paged-MTP layout: a FullAttention slot is a vestigial
        // shell (empty K/V, offset 0) because its real K/V lives in the paged
        // adapter pool, alongside a Linear (GDN) slot whose recurrent state
        // DOES live in `caches` on both backends.
        let mut caches = vec![
            Qwen3_5LayerCache::new_full_attention(), // empty shell, offset 0
            Qwen3_5LayerCache::new_linear(),
        ];
        if let Some(arrays) = caches[1].as_arrays_cache_mut() {
            arrays
                .set(0, MxArray::from_float32(&[7.0, 8.0], &[1, 2]).unwrap())
                .unwrap();
        }

        let snaps = snapshot_all_mtp(&caches).expect("snapshot");
        assert_eq!(snaps.len(), 2);
        assert!(
            matches!(snaps[0], Qwen3_5LayerSnapshot::FullAttention),
            "the FullAttention shell snapshots as a placeholder",
        );
        assert!(
            matches!(snaps[1], Qwen3_5LayerSnapshot::Linear { .. }),
            "Linear (GDN) slot must be snapshotted normally even on the paged path",
        );
    }

    #[test]
    fn restore_all_length_mismatch_errors() {
        let mut caches = vec![Qwen3_5LayerCache::new_full_attention()];
        let snaps: Vec<Qwen3_5LayerSnapshot> = vec![];
        let err = restore_all(&mut caches, &snaps).expect_err("length mismatch");
        assert!(err.reason.to_string().contains("length"));
    }

    #[test]
    fn restore_all_atomic_on_variant_mismatch_no_mutation() {
        // Build [FullAttention, Linear] caches. Prime FullAttention to a
        // non-zero offset and Linear with a recognizable conv_state so we
        // can assert nothing was touched after the failed restore_all.
        let mut caches = vec![
            Qwen3_5LayerCache::new_full_attention(),
            Qwen3_5LayerCache::new_linear(),
        ];

        let mut primed_full_offset = 0;
        if let Qwen3_5LayerCache::FullAttention(kv) = &mut caches[0] {
            let k = MxArray::from_float32(&[1.0, 2.0], &[1, 1, 2, 1]).unwrap();
            let v = MxArray::from_float32(&[10.0, 20.0], &[1, 1, 2, 1]).unwrap();
            let (rk, _) = kv.update_and_fetch(&k, &v).unwrap();
            if !try_eval_or_skip(&rk, "restore_all_atomic::prime_full") {
                return;
            }
            primed_full_offset = kv.get_offset();
            assert_eq!(primed_full_offset, 2);
        }
        if let Some(arrays) = caches[1].as_arrays_cache_mut() {
            let c0 = MxArray::from_float32(&[42.0, 43.0], &[1, 2]).unwrap();
            arrays.set(0, c0).unwrap();
        }

        // Build a snaps vec whose index 0 is deliberately Linear (mismatches
        // the FullAttention cache at index 0). Index 1 stays valid so we
        // verify that the FIRST mismatch detected aborts before the second
        // (otherwise-valid) restore runs.
        let valid_full_snap = caches[0].snapshot().expect("snapshot full");
        let valid_linear_snap = caches[1].snapshot().expect("snapshot linear");
        let snaps = vec![valid_linear_snap, valid_full_snap];

        let err = restore_all(&mut caches, &snaps)
            .expect_err("mismatched variant pair must error before any mutation");
        let msg = err.reason.to_string();
        assert!(
            msg.contains("variant mismatch") && msg.contains("no caches mutated"),
            "error must call out atomicity guarantee: {msg}",
        );

        // Verify both caches are unchanged.
        if let Qwen3_5LayerCache::FullAttention(kv) = &caches[0] {
            assert_eq!(
                kv.get_offset(),
                primed_full_offset,
                "FullAttention offset must not have moved",
            );
        } else {
            panic!("layer 0 must still be FullAttention");
        }
        if let Some(arrays) = caches[1].as_arrays_cache_mut() {
            assert_eq!(
                vec_of(arrays.get(0).expect("conv_state must still be present")),
                vec![42.0, 43.0],
                "Linear conv_state must not have been touched",
            );
        } else {
            panic!("layer 1 must still be Linear");
        }
    }

    #[test]
    fn flat_dflash2_replay_trims_kv_to_every_accepted_frontier() {
        for keep in 0..=4usize {
            let mut caches = vec![Qwen3_5LayerCache::new_full_attention()];
            let keys = MxArray::from_float32(&[1.0, 2.0, 3.0, 4.0], &[1, 1, 4, 1]).unwrap();
            let values = MxArray::from_float32(&[10.0, 20.0, 30.0, 40.0], &[1, 1, 4, 1]).unwrap();
            if !try_eval_or_skip(&keys, "flat_dflash2_replay::prime") {
                return;
            }
            caches[0]
                .as_kv_cache_mut()
                .unwrap()
                .update_and_fetch(&keys, &values)
                .unwrap();
            let snapshot = snapshot_flat_dflash2(&caches).unwrap();
            let drafted = MxArray::from_float32(&[5.0, 6.0, 7.0, 8.0], &[1, 1, 4, 1]).unwrap();
            caches[0]
                .as_kv_cache_mut()
                .unwrap()
                .update_and_fetch(&drafted, &drafted)
                .unwrap();
            assert_eq!(caches[0].offset(), 8);
            replay_flat_dflash2_snapshot_to(&mut caches, &snapshot, &[None], keep, "test").unwrap();
            assert_eq!(caches[0].offset(), 4 + keep as i32);

            let boundary = MxArray::from_float32(&[99.0], &[1, 1, 1, 1]).unwrap();
            let (keys, _) = caches[0]
                .as_kv_cache_mut()
                .unwrap()
                .update_and_fetch(&boundary, &boundary)
                .unwrap();
            let mut expected = vec![1.0, 2.0, 3.0, 4.0];
            expected.extend((0..keep).map(|row| 5.0 + row as f32));
            expected.push(99.0);
            assert_eq!(vec_of(&keys), expected, "accepted rows={keep}");
        }
    }

    /// A tape-less (full-attention) layer keeps its K/V in the adapter pool,
    /// so the replay leaves the vestigial shell alone.
    #[test]
    fn replay_skips_the_full_attention_shell() {
        let mut caches = vec![Qwen3_5LayerCache::new_full_attention()];
        let k = MxArray::from_float32(&[1.0, 2.0, 3.0, 4.0], &[1, 1, 4, 1]).unwrap();
        let v = MxArray::from_float32(&[5.0, 6.0, 7.0, 8.0], &[1, 1, 4, 1]).unwrap();
        if !try_eval_or_skip(&k, "replay_skips_the_full_attention_shell::prime") {
            return;
        }
        {
            let kv = caches[0].as_kv_cache_mut().unwrap();
            kv.update_and_fetch(&k, &v).unwrap();
            assert_eq!(kv.get_offset(), 4);
        }
        let snap = vec![Qwen3_5LayerSnapshot::FullAttention];
        let tape: Vec<Option<mlx_core::models::qwen3_5::gated_delta_net::GdnLayerTape>> =
            vec![None];
        replay_mtp_snapshot_to(&mut caches, &snap, &tape, 1, "replay")
            .expect("the replay must skip the shell, not fail on it");
        assert_eq!(
            caches[0].offset(),
            4,
            "a replay must not move the vestigial full-attention shell"
        );
    }

    /// Length disagreement between the three parallel slices is reported with
    /// all three counts rather than panicking on an index — the shape a
    /// mismatched layer_kinds/tape wiring takes.
    #[test]
    fn replay_reports_a_length_mismatch_instead_of_indexing_past_the_tape() {
        let mut caches = vec![Qwen3_5LayerCache::new_linear()];
        let snap = vec![Qwen3_5LayerSnapshot::Linear {
            conv_state: None,
            recurrent_state: None,
        }];
        let tape: Vec<Option<mlx_core::models::qwen3_5::gated_delta_net::GdnLayerTape>> =
            Vec::new();
        let err = replay_mtp_snapshot_to(&mut caches, &snap, &tape, 0, "ctx")
            .expect_err("a short tape must be refused");
        assert!(err.reason.contains("length mismatch"), "{}", err.reason);
        assert!(err.reason.contains("ctx"), "{}", err.reason);
    }

    #[test]
    fn replay_rejects_a_missing_linear_tape() {
        let mut caches = vec![Qwen3_5LayerCache::new_linear()];
        let snap = vec![Qwen3_5LayerSnapshot::Linear {
            conv_state: None,
            recurrent_state: None,
        }];
        for steps in [0, 1] {
            let err = replay_mtp_snapshot_to(&mut caches, &snap, &[None], steps, "missing tape")
                .expect_err("paged K/V ownership does not excuse a missing recurrent tape");
            assert!(err.reason.contains("no GDN tape"), "{}", err.reason);
        }
    }
}
