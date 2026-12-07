use crate::tests as q4_tests;
use mlx_core::array::DType;
use mlx_core::array::MxArray;
use mlx_core::models::qwen3_5::verify_tree::VerifyTree;
use mlx_core::models::qwen4_exp::decoder::hidden_taps::TappedRows;
use mlx_core::models::qwen4_exp::decoder::hidden_taps::draft_reads_next_mix;
use mlx_core::models::qwen4_exp::decoder::hidden_taps::stream_means;
use mlx_core::models::qwen4_exp::decoder::hidden_taps::*;
use mlx_core::models::qwen4_exp::decoder::lanes::Lane;
use mlx_core::models::qwen4_exp::decoder::lanes::VerifyLane;
use mlx_core::models::qwen4_exp::decoder::prefill::ResumablePrefillOutcome;
use mlx_core::models::qwen4_exp::decoder::*;
use mlx_core::models::qwen4_exp::{memory, paged};
use std::sync::Arc;

fn assert_taps_exact(actual: &[MxArray], expected: &[MxArray], ctx: &str) {
    assert_eq!(actual.len(), expected.len(), "{ctx}: tap count mismatch");
    for (slot, (a, e)) in actual.iter().zip(expected.iter()).enumerate() {
        assert_eq!(
            a.dtype().unwrap(),
            DType::BFloat16,
            "{ctx} slot {slot} dtype"
        );
        assert_eq!(
            a.shape().unwrap().as_ref(),
            e.shape().unwrap().as_ref(),
            "{ctx} slot {slot} shape"
        );
        let af = a.astype(DType::Float32).unwrap().to_float32().unwrap();
        let ef = e.astype(DType::Float32).unwrap().to_float32().unwrap();
        let mut max_diff = 0.0_f32;
        for (&x, &y) in af.iter().zip(ef.iter()) {
            max_diff = max_diff.max((x - y).abs());
        }
        assert!(
            max_diff <= 1e-2,
            "{ctx} slot {slot}: max_diff={max_diff} exceeds BF16 tolerance"
        );
    }
}

#[test]
fn tap_mode_selection_validation_and_noop_guards() {
    let mut c35b = memory::flash_next_config();
    assert!(!draft_reads_next_mix(&c35b));
    assert_eq!(TapMode::for_config(&c35b), TapMode::StreamMean);

    c35b.num_hidden_layers = 40;
    c35b.hidden_size = 2048;
    assert!(draft_reads_next_mix(&c35b));
    assert_eq!(TapMode::for_config(&c35b), TapMode::NextAttnMix);

    // NextAttnMix rejects `layer + 1 >= num_layers` while StreamMean allows `num_layers - 1`.
    assert!(HiddenTaps::new_with_mode(&[1, 39], 40, TapMode::StreamMean).is_ok());
    assert!(HiddenTaps::new_with_mode(&[1, 39], 40, TapMode::NextAttnMix).is_err());
    let mut taps = HiddenTaps::new_with_mode(&[0, 2], 4, TapMode::NextAttnMix).unwrap();
    assert!(!taps.needs_next_mix_tap(0));
    assert!(taps.needs_next_mix_tap(1));
    assert!(!taps.needs_next_mix_tap(2));
    assert!(taps.needs_next_mix_tap(3));

    // `tap()` is a no-op in `NextAttnMix` (0 stream_mean calls), and `tap_mix()` at layer 0 is a no-op.
    let before = stream_means();
    taps.begin();
    let dummy_stream = MxArray::ones(&[1, 2, 16], Some(DType::BFloat16)).unwrap();
    taps.tap(0, std::slice::from_ref(&dummy_stream), 4, 4)
        .unwrap();
    taps.tap(2, std::slice::from_ref(&dummy_stream), 4, 4)
        .unwrap();
    assert_eq!(
        stream_means(),
        before,
        "NextAttnMix must never call stream_mean"
    );
    let mix_a = MxArray::from_float32(&[1.0, 2.0, 3.0, 4.0], &[1, 1, 4]).unwrap();
    let mix_b = MxArray::from_float32(&[5.0, 6.0, 7.0, 8.0], &[1, 1, 4]).unwrap();
    taps.tap_mix(0, &mix_a).unwrap(); // no-op
    taps.tap_mix(1, &mix_a).unwrap(); // slot 0 (layer 0 -> layer 1 mix)
    taps.tap_mix(3, &mix_b).unwrap(); // slot 1 (layer 2 -> layer 3 mix)
    taps.finish(0).unwrap();
    let taken = taps.take();
    assert_eq!(taken.len(), 1);
    assert_eq!(taken[0].hidden[0].dtype().unwrap(), DType::BFloat16);
    assert_eq!(
        taken[0].hidden[0]
            .astype(DType::Float32)
            .unwrap()
            .to_float32()
            .unwrap()
            .as_ref(),
        &[1.0, 2.0, 3.0, 4.0]
    );
    assert_eq!(
        taken[0].hidden[1]
            .astype(DType::Float32)
            .unwrap()
            .to_float32()
            .unwrap()
            .as_ref(),
        &[5.0, 6.0, 7.0, 8.0]
    );
}

#[test]
fn next_attn_mix_parity_across_prefill_ar_verify_lanes_and_tree() {
    let tap_layers = &[0usize, 2usize];
    let prompt: Vec<u32> = vec![1, 2, 3, 4, 5, 6];
    let step_tokens: Vec<u32> = vec![7, 8, 9, 10];
    let all_tokens: Vec<u32> = prompt.iter().chain(&step_tokens).copied().collect();

    let flat_tiny = || -> Decoder {
        let (mut d, _) = q4_tests::tiny_decoder();
        d.paged = None;
        d
    };

    // Reference: AR single-token stepping with `TapMode::NextAttnMix` on every token
    // produces exact `[1, T, H]` taps for slots 0 (layer 1 mix) and 1 (layer 3 mix)
    // with ZERO `stream_mean` invocations.
    let mut ar_ref = flat_tiny();
    ar_ref
        .set_hidden_taps_with_mode(Some(tap_layers), TapMode::NextAttnMix)
        .unwrap();
    let before_sm = stream_means();
    for &tok in &all_tokens {
        let _ = ar_ref.step(tok).unwrap();
    }
    assert_eq!(
        stream_means(),
        before_sm,
        "NextAttnMix AR decode must never invoke stream_mean"
    );
    let ar_passes = ar_ref.take_hidden_taps();
    assert_eq!(ar_passes.len(), all_tokens.len());
    let concat_taps = |passes: &[TappedRows]| -> Vec<MxArray> {
        (0..tap_layers.len())
            .map(|slot| {
                let parts: Vec<&MxArray> = passes.iter().map(|p| &p.hidden[slot]).collect();
                MxArray::concatenate_many(parts, Some(1)).unwrap()
            })
            .collect()
    };
    let full_ref = concat_taps(&ar_passes);
    let slice_ref = |lo: i64, hi: i64| -> Vec<MxArray> {
        full_ref
            .iter()
            .map(|a| a.slice_axis(1, lo, hi).unwrap())
            .collect()
    };

    // Sanity: `NextAttnMix` captures a DIFFERENT activation from `StreamMean`
    // (layer `l + 1`'s `attn_hyper_connection` mix output, not layer `l`'s stream mean).
    let mut sm_dec = flat_tiny();
    sm_dec
        .set_hidden_taps_with_mode(Some(tap_layers), TapMode::StreamMean)
        .unwrap();
    let _ = sm_dec.prefill_chunk(&all_tokens, None, false).unwrap();
    let sm_taps = sm_dec.take_hidden_taps();
    let sm_f32 = sm_taps[0].hidden[0]
        .astype(DType::Float32)
        .unwrap()
        .to_float32()
        .unwrap();
    let mix_f32 = full_ref[0]
        .astype(DType::Float32)
        .unwrap()
        .to_float32()
        .unwrap();
    let max_mode_diff = sm_f32
        .iter()
        .zip(mix_f32.iter())
        .fold(0.0_f32, |m, (&a, &b)| m.max((a - b).abs()));
    assert!(
        max_mode_diff > 1e-3,
        "NextAttnMix must differ from StreamMean (max_mode_diff={max_mode_diff})"
    );

    // 1. Single-window prefill (`prefill_chunk`) matches AR reference.
    let mut prefill_single = flat_tiny();
    prefill_single
        .set_hidden_taps_with_mode(Some(tap_layers), TapMode::NextAttnMix)
        .unwrap();
    let _ = prefill_single
        .prefill_chunk(&all_tokens, None, false)
        .unwrap();
    let single_taps = prefill_single.take_hidden_taps();
    assert_eq!(single_taps.len(), 1);
    assert_taps_exact(&single_taps[0].hidden, &full_ref, "single-window prefill");

    // 2. Multi-window prefill group (`prefill_group` over two windows) matches AR reference.
    let mut prefill_grp = flat_tiny();
    prefill_grp
        .set_hidden_taps_with_mode(Some(tap_layers), TapMode::NextAttnMix)
        .unwrap();
    let _ = prefill_grp
        .prefill_group(&[&all_tokens[..5], &all_tokens[5..]], &[], false, false)
        .unwrap();
    let grp_taps = prefill_grp.take_hidden_taps();
    assert_eq!(grp_taps.len(), 1);
    assert_taps_exact(&grp_taps[0].hidden, &full_ref, "multi-window prefill group");

    // 3. Resumable prefill pass matches AR reference.
    let mut resumable = flat_tiny();
    resumable
        .set_hidden_taps_with_mode(Some(tap_layers), TapMode::NextAttnMix)
        .unwrap();
    let mut outcome = resumable
        .begin_resumable_prefill_pass(&all_tokens, &[], false, 0.0001)
        .unwrap();
    while let ResumablePrefillOutcome::Paused(run) = outcome {
        outcome = resumable.step_resumable_prefill_pass(*run, 0.0001).unwrap();
    }
    let res_taps = resumable.take_hidden_taps();
    assert_eq!(res_taps.len(), 1);
    assert_taps_exact(&res_taps[0].hidden, &full_ref, "resumable prefill");

    // 4. Single-lane `verify_chunk` matches AR reference on `step_tokens`.
    let mut verify_dec = flat_tiny();
    verify_dec
        .set_hidden_taps_with_mode(Some(tap_layers), TapMode::NextAttnMix)
        .unwrap();
    let _ = verify_dec.prefill_chunk(&prompt, None, false).unwrap();
    let _ = verify_dec.take_hidden_taps();
    let _ = verify_dec.verify_chunk(&step_tokens).unwrap();
    let v_taps = verify_dec.take_hidden_taps();
    assert_eq!(v_taps.len(), 1);
    assert_eq!(v_taps[0].first, prompt.len());
    assert_taps_exact(
        &v_taps[0].hidden,
        &slice_ref(prompt.len() as i64, all_tokens.len() as i64),
        "single-lane verify_chunk",
    );

    // Paths 5, 6, 7 (paged): multi-lane AR `lanes_step_with_taps`,
    // multi-lane & solo `verify_lanes`, and Metal solo `verify_tree_metal`.
    let (mut paged_dec, _) = q4_tests::tiny_decoder();
    let c = Arc::clone(&paged_dec.config);
    let pool = paged::create_with_blocks(&c, 8, 32).unwrap();
    paged_dec.paged = Some(pool);
    paged_dec
        .set_hidden_taps_with_mode(Some(tap_layers), TapMode::NextAttnMix)
        .unwrap();

    // Seed two sequences (seq 1 and seq 2) with `prompt`.
    let seed_seq = |dec: &mut Decoder, seq: u32| -> DecoderState {
        dec.reset();
        dec.paged.as_mut().unwrap().begin_request(seq).unwrap();
        let _ = dec.prefill_chunk(&prompt, None, false).unwrap();
        let _ = dec.take_hidden_taps();
        dec.snapshot()
    };
    let state1 = seed_seq(&mut paged_dec, 1);
    let state2 = seed_seq(&mut paged_dec, 2);

    // 5. Multi-lane AR (`lanes_step_with_taps`) with 2 lanes.
    let mut ar_lanes = vec![
        Lane {
            seq: 1,
            token: step_tokens[0],
            state: state1.clone(),
        },
        Lane {
            seq: 2,
            token: step_tokens[0],
            state: state2.clone(),
        },
    ];
    let (_, lane_taps) = paged_dec.lanes_step_with_taps(&mut ar_lanes, true).unwrap();
    assert_eq!(lane_taps.len(), 2);
    let expected_row0 = slice_ref(prompt.len() as i64, prompt.len() as i64 + 1);
    for (idx, maybe_taps) in lane_taps.iter().enumerate() {
        let taps = maybe_taps
            .as_ref()
            .expect("lanes_step_with_taps must capture NextAttnMix taps");
        assert_eq!(taps.first, prompt.len());
        assert_taps_exact(
            &taps.hidden,
            &expected_row0,
            &format!("multi-lane AR lane {idx}"),
        );
    }

    // Roll back the 1 AR step recorded on seq 1 & seq 2 so we can test verify_lanes
    // and verify_tree_metal from the exact `prompt` frontier.
    for seq in [1u32, 2u32] {
        let adapter = paged_dec.paged.as_mut().unwrap();
        adapter.activate_request(seq).unwrap();
        adapter.rollback_last_tokens(1).unwrap();
    }

    // 6. Multi-lane `verify_lanes` (2 lanes x 4 tokens).
    let mut vlanes = vec![
        VerifyLane {
            seq: 1,
            tokens: step_tokens.clone(),
            state: state1.clone(),
            ticket: None,
        },
        VerifyLane {
            seq: 2,
            tokens: step_tokens.clone(),
            state: state2.clone(),
            ticket: None,
        },
    ];
    let _ = paged_dec.verify_lanes(&mut vlanes, true).unwrap();
    let expected_step = slice_ref(prompt.len() as i64, all_tokens.len() as i64);
    for (idx, lane) in vlanes.iter().enumerate() {
        let taps = lane
            .ticket
            .as_ref()
            .and_then(|t| t.taps.as_ref())
            .expect("verify_lanes must capture NextAttnMix taps");
        assert_eq!(taps.first, prompt.len());
        assert_taps_exact(
            &taps.hidden,
            &expected_step,
            &format!("multi-lane verify_lanes lane {idx}"),
        );
    }

    // Roll back seq 1 for Metal tree verify test.
    {
        let adapter = paged_dec.paged.as_mut().unwrap();
        adapter.activate_request(1).unwrap();
        adapter
            .rollback_last_tokens(step_tokens.len() as u32)
            .unwrap();
    }
    paged_dec.restore_state(state1);

    // 7. Metal solo tree verify (`verify_tree_metal`) when Metal tree path is available.
    if paged_dec.metal_tree_capable() {
        let tree = VerifyTree::from_chain(&step_tokens).unwrap();
        let views = tree.to_device_views().unwrap();
        let (_, ticket) = paged_dec
            .verify_tree_metal(1, &tree, &views, false, true)
            .unwrap();
        let tree_taps = ticket
            .taps
            .as_ref()
            .expect("verify_tree_metal must capture NextAttnMix taps");
        assert_eq!(tree_taps.first, prompt.len());
        assert_taps_exact(
            &tree_taps.hidden,
            &expected_step,
            "Metal solo verify_tree_metal",
        );
    }
}
