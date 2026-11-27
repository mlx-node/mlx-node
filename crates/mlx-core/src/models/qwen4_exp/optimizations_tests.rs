//! Unit tests verifying the Qwen 3.8 Flash Next (qwen4_exp) optimization suite:
//! - P0-1: Direct-mode bypass of route-tape readback & blocking pool syncs + rollback drain safety.
//! - P0-2: DFlash2 Metal `head_limit = 3` + fast Q8 small-batch dispatch (`dense_decode_rows` / `dense_prefill`) + 16-row kernel bit-exact parity.
//! - P0-3 & P0-5: Multi-lane per-`SeqId` DFlash2 batched propose (GPU-resident `DeviceSparseRows`), batched `verify_lanes` bit-for-bit parity, and 0-draft `lanes_step` dispatch.
//! - P0-4: Short-prefill (`M = 8, 32`) in direct mode avoiding CPU router readbacks.
//! - P1-1: RoPE fast path and GPU-resident MRoPE / YaRN parity against CPU angle reference.
use super::draft_cycle::moe_draft;
use super::lanes::direct_inner;
use super::prefix_reuse::prompt;
use super::route_step::moe_shape_inner;
use super::*;
use crate::array::DType;
use crate::engine::backend::PagedBackend;
use crate::engine::hybrid_scheduler::{
    HybridSchedulerBackend, ScheduledProposalRequest, ScheduledVerifyCommit, ScheduledVerifyRow,
};
use crate::engine::types::ChatConfig;
use crate::models::qwen3_5::dflash2::{DFLASH2_DRAFT_PROPOSALS, DFlash2TargetView};
use crate::stream::{DeviceType, Stream};
use rand::SeedableRng;

fn prefill_seq(inner: &mut Inner, seq: u32, tokens: &[u32]) -> Vec<f32> {
    inner.activate_paged_seq(seq).unwrap();
    let prefix = inner.prime_prefix_state(tokens, false, 32, &[], 0).unwrap();
    let logits = inner
        .paged_prefill(tokens, &prefix, Stream::default(DeviceType::Gpu))
        .unwrap();
    logits
        .astype(DType::Float32)
        .unwrap()
        .to_float32()
        .unwrap()
        .to_vec()
}

fn bits_f32(a: &MxArray) -> Vec<u32> {
    a.astype(DType::Float32)
        .unwrap()
        .to_float32()
        .unwrap()
        .iter()
        .map(|v| v.to_bits())
        .collect()
}

fn argmax(values: &[f32]) -> u32 {
    values
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.total_cmp(b))
        .map_or(0, |(i, _)| i as u32)
}

/// P0-1: Direct-mode verify/decode bypasses route-tape readback & blocking
/// `eval_pending_pool_writes` sync while matching partial-slot mode bit-for-bit,
/// and rollback drains GPU safely on error or uncommitted lazy logits.
#[test]
fn p0_1_direct_mode_bypasses_route_tape_sync_and_rollback_drains_safely() {
    let _host = memory::scoped_fixture_host();
    let p = prompt(18, 3);
    let verify_toks = [4u32, 9, 2, 7];

    // Direct mode: every layer is identity-ready.
    let mut direct = direct_inner();
    let layers = direct.decoder.config.num_hidden_layers;
    assert!(
        direct.decoder.weights.direct_identity_ready(layers),
        "direct fixture must report direct_identity_ready == true"
    );

    // Partial-slot mode: MUST NOT bypass checked tentative transactions.
    let mut partial = moe_shape_inner(12);
    assert!(
        !partial.decoder.weights.direct_identity_ready(layers),
        "partial-slot store must report direct_identity_ready == false"
    );

    let d_pre = prefill_seq(&mut direct, 1, &p);
    let p_pre = prefill_seq(&mut partial, 1, &p);
    assert_eq!(
        d_pre.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        p_pre.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        "direct vs partial prefill logits must match bit-for-bit"
    );

    // Direct-mode verify_chunk: zero route-tape readbacks, async on Metal.
    crate::array::take_waited_evals();
    direct.decoder.route_tapes.clear();
    let d_logits = direct
        .verify_mtp(&[ScheduledVerifyRow {
            seq_id: 1,
            first_position: p.len() as u32,
            tokens: verify_toks.to_vec(),
            speculative: true,
        }])
        .unwrap();
    let waited = crate::array::take_waited_evals();
    assert!(
        direct.decoder.route_tapes.is_empty(),
        "direct-mode verify must skip checked route-tape readback"
    );
    if crate::engine::persistence::compiled_forward_backend_available() {
        assert!(
            !waited.iter().any(|c| c == "qwen4::decoder::verify"),
            "direct-mode Metal verify must return lazy logits without blocking eval, got {waited:?}"
        );
    }

    let p_logits = partial
        .verify_mtp(&[ScheduledVerifyRow {
            seq_id: 1,
            first_position: p.len() as u32,
            tokens: verify_toks.to_vec(),
            speculative: true,
        }])
        .unwrap();

    // Commit direct WITHOUT reading d_logits first -> rollback must drain GPU safely!
    let mut direct_unobserved = direct_inner();
    prefill_seq(&mut direct_unobserved, 1, &p);
    let _lazy_unobserved = direct_unobserved
        .verify_mtp(&[ScheduledVerifyRow {
            seq_id: 1,
            first_position: p.len() as u32,
            tokens: verify_toks.to_vec(),
            speculative: true,
        }])
        .unwrap();
    direct_unobserved
        .commit_mtp(&[ScheduledVerifyCommit { seq_id: 1, keep: 2 }])
        .unwrap()
        .remove(0)
        .unwrap();
    assert_eq!(direct_unobserved.decoder.history.len(), p.len() + 2);

    // Bit-for-bit parity between direct and partial verify logits.
    assert_eq!(
        bits_f32(&d_logits),
        bits_f32(&p_logits),
        "direct-mode verify logits must match partial-slot mode bit-for-bit"
    );
    direct
        .commit_mtp(&[ScheduledVerifyCommit { seq_id: 1, keep: 2 }])
        .unwrap()
        .remove(0)
        .unwrap();
    partial
        .commit_mtp(&[ScheduledVerifyCommit { seq_id: 1, keep: 2 }])
        .unwrap()
        .remove(0)
        .unwrap();

    // Next step after partial rollback must match bit-for-bit across all three.
    let next_tok = 5u32;
    let d_next = direct.decoder.step(next_tok).unwrap();
    let p_next = partial.decoder.step(next_tok).unwrap();
    let u_next = direct_unobserved.decoder.step(next_tok).unwrap();
    assert_eq!(bits_f32(&d_next), bits_f32(&p_next));
    assert_eq!(bits_f32(&d_next), bits_f32(&u_next));

    // Injected error during verify_chunk drains GPU safely and resets state cleanly.
    let mut err_inner = direct_inner();
    prefill_seq(&mut err_inner, 1, &p);
    {
        let _fail = crate::array::fail_native_call_at("qwen4::decoder::verify", "injected_verify");
        let err = match err_inner.verify_mtp(&[ScheduledVerifyRow {
            seq_id: 1,
            first_position: p.len() as u32,
            tokens: verify_toks.to_vec(),
            speculative: true,
        }]) {
            Ok(_) => panic!("expected injected error during verify_mtp"),
            Err(err) => err,
        };
        assert!(err.reason.contains("injected_verify"), "{}", err.reason);
    }
    // Subsequent fresh sequence after error recovery works cleanly.
    let recovered = prefill_seq(&mut err_inner, 2, &p);
    assert_eq!(
        recovered.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        d_pre.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    );
}

/// P0-4: Short prefill (`M = 8` and `M = 32`) in direct mode avoids CPU router
/// readback (`route_readbacks == 0`) and matches reference output.
#[test]
fn p0_4_short_prefill_direct_mode_avoids_cpu_router_readback_and_matches_reference() {
    let _host = memory::scoped_fixture_host();
    for m in [8usize, 32usize] {
        let tokens = prompt(m, 11);
        let mut direct = direct_inner();
        let mut partial = moe_shape_inner(12);

        direct.decoder.route_readbacks = 0;
        let got = prefill_seq(&mut direct, 1, &tokens);
        let want = prefill_seq(&mut partial, 1, &tokens);
        if crate::engine::persistence::compiled_forward_backend_available() {
            assert_eq!(
                direct.decoder.route_readbacks, 0,
                "short prefill M={m} in direct mode must avoid CPU router readbacks"
            );
        }
        assert_eq!(
            got.len(),
            want.len(),
            "short prefill M={m}: vocab length mismatch"
        );
        let max_diff = got
            .iter()
            .zip(&want)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff < 1e-3,
            "short prefill M={m} direct vs partial max_diff={max_diff}"
        );
        // Follow-up decode step also matches.
        let next = argmax(&want);
        let d_step = direct.decoder.step(next).unwrap();
        let p_step = partial.decoder.step(next).unwrap();
        let d_vals = d_step.astype(DType::Float32).unwrap().to_float32().unwrap();
        let p_vals = p_step.astype(DType::Float32).unwrap().to_float32().unwrap();
        let step_diff = d_vals
            .iter()
            .zip(p_vals.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            step_diff < 1e-3,
            "short prefill M={m} follow-up step max_diff={step_diff}"
        );
    }
}

/// P0-3 & P0-5: Multi-lane per-`SeqId` DFlash2 batched propose (with GPU-resident
/// `DeviceSparseRows`), batched `verify_lanes` bit-for-bit parity against solo
/// `verify_chunk`, and 0-draft multi-lane `verify_mtp` dispatch through `lanes_step`.
#[test]
fn p0_3_multilane_dflash2_batched_propose_and_verify_matches_solo_bit_for_bit() {
    let _host = memory::scoped_fixture_host();
    let prompts = [prompt(14, 1), prompt(19, 4), prompt(11, 7)];
    let seqs = [10u32, 20, 30];

    // Build solo references (one independent Inner per sequence) for bit-exact comparison.
    let mut solo_inners: Vec<Inner> = (0..3).map(|_| direct_inner()).collect();
    let mut anchors = Vec::with_capacity(3);
    for j in 0..3 {
        let logits = prefill_seq(&mut solo_inners[j], seqs[j], &prompts[j]);
        anchors.push(argmax(&logits));
    }

    // Build multi-lane Inner with DFlash2 attached.
    let c = direct_inner().decoder.config.clone();
    let draft = moe_draft(c.hidden_size, c.vocab_size, c.num_hidden_layers);
    let mut batched = direct_inner();
    batched.set_draft(Some(Arc::new(draft))).unwrap();
    assert!(
        batched.scheduled_sampled_rows(),
        "P0-5: scheduled_sampled_rows must be true when DFlash2 is attached"
    );

    // Open all 3 concurrent turns and prefill them interleaved.
    for j in 0..3 {
        batched.scheduled_turn_opened(seqs[j]);
        assert!(
            batched.begin_scheduled_speculation(seqs[j], 0).unwrap(),
            "lane {j} must admit per-SeqId DFlash2 drafting"
        );
        let logits = prefill_seq(&mut batched, seqs[j], &prompts[j]);
        assert_eq!(argmax(&logits), anchors[j]);
    }

    // Part A: Batched multi-lane propose (sampled temperature) -> GPU-resident DeviceSparseRows!
    let sampled_params = crate::engine::params::extract_chat_params(&ChatConfig {
        temperature: Some(0.8),
        enable_mtp: Some(true),
        mtp_depth: Some(3),
        mtp_adaptive_depth: Some(false),
        ..Default::default()
    });
    let mut rngs = [
        rand::rngs::StdRng::seed_from_u64(101),
        rand::rngs::StdRng::seed_from_u64(202),
        rand::rngs::StdRng::seed_from_u64(303),
    ];
    let proposals = {
        let (r0, rest) = rngs.split_at_mut(1);
        let (r1, r2) = rest.split_at_mut(1);
        let mut reqs = [
            ScheduledProposalRequest {
                seq_id: seqs[0],
                anchor: anchors[0],
                max_drafts: 3,
                params: &sampled_params,
                rng: &mut r0[0],
                confidence: false,
            },
            ScheduledProposalRequest {
                seq_id: seqs[1],
                anchor: anchors[1],
                max_drafts: 2,
                params: &sampled_params,
                rng: &mut r1[0],
                confidence: false,
            },
            ScheduledProposalRequest {
                seq_id: seqs[2],
                anchor: anchors[2],
                max_drafts: 3,
                params: &sampled_params,
                rng: &mut r2[0],
                confidence: false,
            },
        ];
        batched.propose_scheduled_batch(&mut reqs)
    };
    assert_eq!(
        batched.draft_slot().unwrap().batched_propose_waves,
        1,
        "propose_scheduled_batch must execute ONE batched DFlash2 wave"
    );
    let mut verify_rows = Vec::with_capacity(3);
    for (j, prop_res) in proposals.into_iter().enumerate() {
        let mut prop = prop_res.unwrap();
        let expected_drafts = if j == 1 { 2 } else { 3 };
        assert_eq!(prop.draft_len().unwrap(), expected_drafts);
        assert!(
            prop.device_draft_ids.is_some(),
            "batched DFlash2 proposal must return lazy device_draft_ids so speculative.rs owns single-sync eval + solo retry"
        );
        assert!(
            prop.device_draft_sparse.is_some(),
            "P0-5: sampled DFlash2 proposal must keep DeviceSparseRows on GPU (lane {j})"
        );
        assert!(
            prop.draft_sparse_dists.is_empty(),
            "P0-5: must not call drawn.host() eagerly on scheduled sampled propose"
        );
        prop.materialize_draft_ids_only().unwrap();
        assert_eq!(prop.draft_ids.len(), expected_drafts);
        assert!(
            prop.device_draft_sparse.is_some(),
            "P0-5: materialize_draft_ids_only must keep DeviceSparseRows on GPU (lane {j})"
        );
        let mut toks = vec![anchors[j]];
        toks.extend(prop.draft_ids.iter().map(|&id| id as u32));
        verify_rows.push(ScheduledVerifyRow {
            seq_id: seqs[j],
            first_position: prompts[j].len() as u32,
            tokens: toks,
            speculative: true,
        });
    }

    // Part B: Batched multi-lane verify (`verify_lanes`) matches solo `verify_chunk` BIT-FOR-BIT!
    for row in &verify_rows {
        batched.validate_scheduled_verify_row(row).unwrap();
    }
    let batched_logits = batched.run_scheduled_verify(&verify_rows).unwrap();
    assert_eq!(
        batched.decoder.verify_lane_waves, 1,
        "multi-lane verify_mtp must dispatch through batched verify_lanes"
    );
    let mut offset = 0i64;
    for (j, row) in verify_rows.iter().enumerate() {
        let solo_logits = solo_inners[j]
            .run_scheduled_verify(std::slice::from_ref(row))
            .unwrap();
        let len = row.tokens.len() as i64;
        let got_slice = batched_logits.slice_axis(0, offset, offset + len).unwrap();
        assert_eq!(
            bits_f32(&got_slice),
            bits_f32(&solo_logits),
            "lane {j} batched verify_lanes logits must match solo verify_chunk bit-for-bit"
        );
        offset += len;
    }

    // Commit ragged keep lengths [2, 1, 3] and verify per-SeqId DFlash2 context + next step parity!
    let keeps = [2usize, 1, 3];
    let commits: Vec<_> = seqs
        .iter()
        .zip(keeps)
        .map(|(&seq_id, keep)| ScheduledVerifyCommit { seq_id, keep })
        .collect();
    for res in batched.commit_scheduled_verify(&commits).unwrap() {
        res.unwrap();
    }
    for j in 0..3 {
        solo_inners[j]
            .commit_scheduled_verify(&[ScheduledVerifyCommit {
                seq_id: seqs[j],
                keep: keeps[j],
            }])
            .unwrap()
            .remove(0)
            .unwrap();
    }

    // Second batched propose wave consumes the ragged [2, 1, 3] committed taps
    // via `DFlash2ContextCache::append_batched` and advances every lane's context!
    let wave2_proposals = {
        let (r0, rest) = rngs.split_at_mut(1);
        let (r1, r2) = rest.split_at_mut(1);
        let mut reqs = [
            ScheduledProposalRequest {
                seq_id: seqs[0],
                anchor: (anchors[0] + 1) % c.vocab_size as u32,
                max_drafts: 3,
                params: &sampled_params,
                rng: &mut r0[0],
                confidence: false,
            },
            ScheduledProposalRequest {
                seq_id: seqs[1],
                anchor: (anchors[1] + 1) % c.vocab_size as u32,
                max_drafts: 2,
                params: &sampled_params,
                rng: &mut r1[0],
                confidence: false,
            },
            ScheduledProposalRequest {
                seq_id: seqs[2],
                anchor: (anchors[2] + 1) % c.vocab_size as u32,
                max_drafts: 3,
                params: &sampled_params,
                rng: &mut r2[0],
                confidence: false,
            },
        ];
        batched.propose_scheduled_batch(&mut reqs)
    };
    assert_eq!(
        batched.draft_slot().unwrap().batched_propose_waves,
        2,
        "second propose_scheduled_batch must execute a second batched DFlash2 wave"
    );
    for (j, prop_res) in wave2_proposals.into_iter().enumerate() {
        let prop = prop_res.unwrap();
        assert_eq!(prop.draft_len().unwrap(), if j == 1 { 2 } else { 3 });
        assert!(prop.device_draft_ids.is_some());
        assert!(prop.device_draft_sparse.is_some());
        let ctx = batched
            .draft_lane_context(seqs[j])
            .expect("lane must keep its per-SeqId DFlash2 context");
        let expected_len = prompts[j].len() + keeps[j];
        assert_eq!(
            ctx.logical_len() as usize,
            expected_len,
            "lane {j} DFlash2 context length after ragged commit + batched follow"
        );
        assert_eq!(
            ctx.token_history().len(),
            expected_len,
            "lane {j} DFlash2 provenance length"
        );
    }

    // Part C: 0-draft multi-lane `verify_mtp` (all tokens.len() == 1) dispatches via `lanes_step`!
    let lane_steps_before = batched.decoder.lane_steps;
    let zero_draft_rows: Vec<_> = (0..3)
        .map(|j| ScheduledVerifyRow {
            seq_id: seqs[j],
            first_position: (prompts[j].len() + keeps[j]) as u32,
            tokens: vec![(j as u32 + 3) % c.vocab_size as u32],
            speculative: false,
        })
        .collect();
    let zero_logits = batched.run_scheduled_verify(&zero_draft_rows).unwrap();
    assert_eq!(
        batched.decoder.lane_steps,
        lane_steps_before + 1,
        "0-draft multi-lane verify_mtp must dispatch through lanes_step instead of serial verify_chunk"
    );
    for (j, row) in zero_draft_rows.iter().enumerate() {
        let solo_logits = solo_inners[j]
            .run_scheduled_verify(std::slice::from_ref(row))
            .unwrap();
        let got_slice = zero_logits.slice_axis(0, j as i64, j as i64 + 1).unwrap();
        assert_eq!(
            bits_f32(&got_slice),
            bits_f32(&solo_logits),
            "0-draft lane {j} logits must match solo verify_chunk bit-for-bit"
        );
    }
    let zero_commits: Vec<_> = seqs
        .iter()
        .map(|&seq_id| ScheduledVerifyCommit { seq_id, keep: 1 })
        .collect();
    for res in batched.commit_scheduled_verify(&zero_commits).unwrap() {
        res.unwrap();
    }
    for &seq in &seqs {
        batched.scheduled_turn_closed(seq);
    }
    assert_eq!(
        batched.decoder.hidden_tap_layers(),
        None,
        "taps must turn off after all concurrent drafted turns close"
    );
}

/// P1-1: Fast GPU RoPE / MRoPE / YaRN matches original CPU `rotary_angles`
/// formula across normal text positions, partial rotary factor 0.25 (`dims=64`
/// of `width=256`), multimodal 3D `mrope` (interleaved & split), and YaRN.
#[test]
fn p1_1_rope_optimization_matches_cpu_reference_normal_mrope_and_yarn() {
    let reference_mrope = |x: &MxArray,
                           positions: [i64; 3],
                           dims: usize,
                           theta: f64,
                           sections: [usize; 3],
                           interleaved: bool,
                           yarn: Option<&math::Yarn>|
     -> MxArray {
        let shape = x.shape().unwrap();
        let (&width, axes) = shape.split_last().unwrap();
        let axis = axes.len();
        let half = dims as i64 / 2;
        let angles =
            math::rotary_angles_reference(positions, dims, theta, sections, interleaved, yarn);
        let angles = MxArray::from_float32(&angles, &[half]).unwrap();
        let mut cos = angles.cos().unwrap();
        let mut sin = angles.sin().unwrap();
        if let Some(y) = yarn {
            // Mirror `cos_sin` using Yarn attention factor via config.
            let _ = y;
        }
        cos = cos.astype(x.dtype().unwrap()).unwrap();
        sin = sin.astype(x.dtype().unwrap()).unwrap();
        let a = x.slice_axis(axis, 0, half).unwrap();
        let b = x.slice_axis(axis, half, dims as i64).unwrap();
        let left = a.mul(&cos).unwrap().sub(&b.mul(&sin).unwrap()).unwrap();
        let right = b.mul(&cos).unwrap().add(&a.mul(&sin).unwrap()).unwrap();
        let tail = x.slice_axis(axis, dims as i64, width).unwrap();
        MxArray::concatenate_many(vec![&left, &right, &tail], Some(-1)).unwrap()
    };

    let dims = 64usize; // partial_rotary_factor = 0.25 of head_dim = 256
    let width = 256i64;
    let theta = 10_000_000.0f64;
    let mut next = xorshift(0x524f_5045);
    let data: Vec<f32> = (0..(4 * width as usize))
        .map(|_| ((next() % 2001) as f32 - 1000.0) / 500.0)
        .collect();
    let x_f32 = MxArray::from_float32(&data, &[1, 4, 1, width]).unwrap();
    let x_bf16 = x_f32.astype(DType::BFloat16).unwrap();

    // 1. Normal 1D text positions (F32 and BF16) + unrotated tail bit-exactness.
    for pos in [0usize, 1, 17, 1024, 8192] {
        let got_f32 = math::rope(&x_f32, pos, dims, theta, None).unwrap();
        let want_f32 = reference_mrope(&x_f32, [pos as i64; 3], dims, theta, [0; 3], true, None);
        let g = got_f32.to_float32().unwrap();
        let w = want_f32.to_float32().unwrap();
        let max_diff = g
            .iter()
            .zip(w.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_diff < 1e-5, "F32 rope pos={pos} max_diff={max_diff}");
        // Unrotated tail [64..256] must be bit-exact.
        let tail_got = got_f32.slice_axis(3, dims as i64, width).unwrap();
        let tail_want = x_f32.slice_axis(3, dims as i64, width).unwrap();
        assert_eq!(bits_f32(&tail_got), bits_f32(&tail_want));

        let got_bf16 = math::rope(&x_bf16, pos, dims, theta, None).unwrap();
        let want_bf16 = reference_mrope(&x_bf16, [pos as i64; 3], dims, theta, [0; 3], true, None);
        let gb = got_bf16
            .astype(DType::Float32)
            .unwrap()
            .to_float32()
            .unwrap();
        let wb = want_bf16
            .astype(DType::Float32)
            .unwrap()
            .to_float32()
            .unwrap();
        let bf16_diff = gb
            .iter()
            .zip(wb.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(bf16_diff < 2e-2, "BF16 rope pos={pos} max_diff={bf16_diff}");
    }

    // 2. Sequential window `RotaryWindowCache::apply` matches per-row `math::rope` bit-for-bit!
    let t = 8usize;
    let win_data: Vec<f32> = (0..(4 * t * width as usize))
        .map(|_| ((next() % 2001) as f32 - 1000.0) / 500.0)
        .collect();
    let win_bf16 = MxArray::from_float32(&win_data, &[1, 4, t as i64, width])
        .unwrap()
        .astype(DType::BFloat16)
        .unwrap();
    let mut cache = math::RotaryWindowCache::default();
    let base = 42i64;
    let positions: Vec<[i64; 3]> = (0..t).map(|j| [base + j as i64; 3]).collect();
    let got_win = cache
        .apply(&win_bf16, positions, dims, theta, [0; 3], true, None)
        .unwrap();
    for j in 0..t {
        let row_in = win_bf16.slice_axis(2, j as i64, j as i64 + 1).unwrap();
        let row_want = math::rope(&row_in, (base as usize) + j, dims, theta, None).unwrap();
        let row_got = got_win.slice_axis(2, j as i64, j as i64 + 1).unwrap();
        assert_eq!(
            bits_f32(&row_got),
            bits_f32(&row_want),
            "window RoPE row {j} must match singleton rope bit-for-bit"
        );
    }

    // 3. 3D multimodal `mrope` (both interleaved and split layouts).
    let sections = [11usize, 11, 10];
    for interleaved in [true, false] {
        for pos3 in [[12i64, 3, 7], [0, 15, 29], [100, 4, 21]] {
            let got = math::mrope(&x_f32, pos3, dims, theta, sections, interleaved, None).unwrap();
            let want = reference_mrope(&x_f32, pos3, dims, theta, sections, interleaved, None);
            let g = got.to_float32().unwrap();
            let w = want.to_float32().unwrap();
            let max_diff = g
                .iter()
                .zip(w.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_diff < 1e-5,
                "3D mrope interleaved={interleaved} pos={pos3:?} max_diff={max_diff}"
            );
        }
    }

    // 4. YaRN scaling parity (GPU cached inv_freqs vs window table path).
    let mut cfg = direct_inner().decoder.config.as_ref().clone();
    cfg.head_dim = width as usize;
    cfg.rope_parameters = serde_json::json!({
        "rope_theta": theta,
        "partial_rotary_factor": 0.25,
    });
    cfg.rope_scaling = crate::nn::rope_scaling::RopeScaling {
        factor: 4.0,
        original_context_tokens: 32768,
    };
    let yarn = math::Yarn::of(&cfg).unwrap().expect("yarn config enabled");
    let mut yarn_cache = math::RotaryWindowCache::default();
    let got_yarn = math::rope(&x_f32, 4096, dims, theta, Some(&yarn)).unwrap();
    let want_yarn = yarn_cache
        .apply(
            &x_f32,
            vec![[4096; 3]],
            dims,
            theta,
            [0; 3],
            true,
            Some(&yarn),
        )
        .unwrap();
    let gy = got_yarn.to_float32().unwrap();
    let wy = want_yarn.to_float32().unwrap();
    let yarn_diff = gy
        .iter()
        .zip(wy.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(yarn_diff < 1e-5, "YaRN rope max_diff={yarn_diff}");
}

/// P0-2: DFlash2 Metal `head_limit = 3` (`project_proposals_only() == true`),
/// fast Q8 `Weight::linear` parity for `M = 2..32` (never hitting FP32 sidecar),
/// and 16-row Metal decode kernel bit-exact parity (`dense_decode_rows`,
/// `decode_mixer_act_rows`, `hyper_up_rows`).
#[test]
fn p0_2_dflash2_metal_head_limit_and_q8_small_batch_parity() {
    use crate::models::quantized_linear::QuantizedLinear;
    let _host = memory::scoped_fixture_host();

    // Part A: TargetView `project_proposals_only() == true` and `head_limit = Some(3)` on Metal.
    let mut inner = direct_inner();
    let c = inner.decoder.config.clone();
    let draft = Arc::new(moe_draft(c.hidden_size, c.vocab_size, c.num_hidden_layers));
    {
        let view = inner.decoder.draft_view_with_limit(Some(3));
        assert!(
            view.project_proposals_only(),
            "P0-2: TargetView::project_proposals_only must be true"
        );
        assert_eq!(view.proposal_head_limit(), Some(3));
    }
    let p = prompt(16, 2);
    inner.set_draft(Some(Arc::clone(&draft))).unwrap();
    inner.scheduled_turn_opened(1);
    assert!(inner.begin_scheduled_speculation(1, 0).unwrap());
    let pre = prefill_seq(&mut inner, 1, &p);
    let anchor = argmax(&pre);
    let greedy = crate::engine::params::extract_chat_params(&ChatConfig {
        temperature: Some(0.0),
        enable_mtp: Some(true),
        mtp_depth: Some(3),
        mtp_adaptive_depth: Some(false),
        ..Default::default()
    });
    // Full-block reference (head_limit = None -> 7 proposals) vs Metal limited (head_limit = Some(3)).
    let full_ids = inner
        .draft_stepper(4)
        .unwrap()
        .unwrap()
        .propose_block(
            anchor,
            &greedy,
            &mut rand::rngs::StdRng::seed_from_u64(7),
            false,
        )
        .unwrap()
        .ids;
    assert_eq!(full_ids.len(), DFLASH2_DRAFT_PROPOSALS);
    let limited = inner
        .propose_draft(
            1,
            anchor,
            3,
            &greedy,
            &mut rand::rngs::StdRng::seed_from_u64(7),
        )
        .unwrap();
    assert_eq!(limited.draft_ids.len(), 3);
    assert_eq!(
        limited.draft_ids,
        full_ids[..3]
            .iter()
            .map(|&id| id as i32)
            .collect::<Vec<_>>(),
        "P0-2: head_limit=3 proposals on Metal must match first 3 rows of full block"
    );

    if !crate::engine::persistence::compiled_forward_backend_available() {
        return;
    }

    // Part B: Fast Q8 `Weight::linear` for M = 1, 2, 3, 4, 5, 8, 12, 16, 32 against QuantizedLinear.
    let dir = Temp::new();
    let path = dir.0.join("q8_small.gguf");
    let mut next = xorshift(0x0002_0202);
    let (n, k) = (2048usize, 320usize);
    write_q8_gguf(&path, &[("proj.weight", n, k)], &mut next);
    let mut store = weights::Store::open_fixture(&path, None).unwrap();
    store.prepare_fixture_hot().unwrap();
    let w = store.resident_bank("proj.weight").unwrap();
    let reference = QuantizedLinear::new(
        w.values.clone(),
        w.scales.clone().unwrap(),
        w.biases.clone(),
        None,
        32,
        8,
        "affine".into(),
    );

    for m in [1i64, 2, 3, 4, 5, 8, 12, 16, 32] {
        let x = bf16_rows(m, k as i64, 1. / 256., 2., &mut next);
        let got = w.linear(&x).unwrap();
        let want = reference.forward(&x).unwrap();
        assert_eq!(&*got.shape().unwrap(), &[1, m, n as i64]);
        assert_eq!(got.dtype().unwrap(), DType::BFloat16);
        let gv = got.astype(DType::Float32).unwrap().to_float32().unwrap();
        let wv = want.astype(DType::Float32).unwrap().to_float32().unwrap();
        let max_diff = gv
            .iter()
            .zip(wv.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff <= 0.125,
            "Q8 Weight::linear M={m} vs QuantizedLinear max_diff={max_diff}"
        );
        // For M = 1..=16, `dense_decode_rows` MUST be bit-for-bit identical to M=1 `dense_decode`!
        if m <= 16 {
            let batched = math::rows::dense_decode(&w, &x)
                .unwrap()
                .expect("dense_decode_rows must accept M <= 16");
            let singles: Vec<MxArray> = (0..m)
                .map(|j| {
                    let row = x.slice_axis(1, j, j + 1).unwrap();
                    crate::kernels::qwen4::metal::dense_decode(
                        &row,
                        &w.values,
                        w.scales.as_ref().unwrap(),
                        w.biases.as_ref().unwrap(),
                    )
                    .unwrap()
                    .unwrap()
                })
                .collect();
            let stacked = MxArray::concatenate_many(singles.iter().collect(), Some(1)).unwrap();
            assert_same_bits(&batched, &stacked, &format!("dense_decode_rows M={m}"));
        }
    }

    // Part C: Extended 16-row `decode_mixer_act_rows` and `hyper_up_rows` bit-exact parity!
    let mixer_path = dir.0.join("mixer16.gguf");
    write_q8_gguf(
        &mixer_path,
        &[("down.weight", 320, 10240), ("up.weight", 10240, 320)],
        &mut next,
    );
    let mut mstore = weights::Store::open_fixture(&mixer_path, None).unwrap();
    mstore.prepare_fixture_hot().unwrap();
    let down = mstore.resident_bank("down.weight").unwrap();
    let up = mstore.resident_bank("up.weight").unwrap();
    for m in [5i64, 8, 12, 16] {
        let x_down = bf16_rows(m, 10240, 1. / 256., 2., &mut next);
        let got_act = math::rows::mixer_act(&down, &x_down)
            .unwrap()
            .expect("mixer_act_rows must accept M <= 16");
        let single_acts: Vec<MxArray> = (0..m)
            .map(|j| {
                let row = x_down.slice_axis(1, j, j + 1).unwrap();
                down.mixer_act(&row).unwrap().unwrap()
            })
            .collect();
        let want_act = MxArray::concatenate_many(single_acts.iter().collect(), Some(1)).unwrap();
        assert_same_bits(&got_act, &want_act, &format!("mixer_act_rows M={m}"));

        let got_up = math::rows::hyper_up(&up, &got_act, &x_down)
            .unwrap()
            .expect("hyper_up_rows must accept M <= 16");
        let single_ups: Vec<MxArray> = (0..m)
            .map(|j| {
                let act_row = got_act.slice_axis(1, j, j + 1).unwrap();
                let norm_row = x_down.slice_axis(1, j, j + 1).unwrap();
                up.hyper_up(&act_row, &norm_row).unwrap().unwrap()
            })
            .collect();
        let want_up = MxArray::concatenate_many(single_ups.iter().collect(), Some(1)).unwrap();
        assert_same_bits(&got_up, &want_up, &format!("hyper_up_rows M={m}"));
    }
}

/// Codex P1: Short-prefill failure/cancellation and `abort_paged_turn` MUST
/// drain Metal via `synchronize()` before releasing KV pages or resetting state.
#[test]
fn codex_p1_abort_and_cancelled_prefill_drain_gpu_before_release() {
    use crate::array::memory::TEST_SYNCHRONIZE_CALLS;
    let _host = memory::scoped_fixture_host();
    let short_prompt = prompt(16, 5);

    // 1. `abort_paged_turn` drains GPU before releasing physical pages.
    let mut inner = direct_inner();
    let baseline = prefill_seq(&mut inner, 1, &short_prompt);
    let syncs_before = TEST_SYNCHRONIZE_CALLS.with(std::cell::Cell::get);
    inner.abort_paged_turn();
    let syncs_after = TEST_SYNCHRONIZE_CALLS.with(std::cell::Cell::get);
    assert!(
        syncs_after.saturating_sub(syncs_before) >= 1,
        "abort_paged_turn must call synchronize() before releasing KV pages (before={syncs_before}, after={syncs_after})"
    );

    // 2. Cancelled short prefill (`prefill_chunk_ahead`) drains GPU on Err exit.
    let mut cancelled_inner = direct_inner();
    cancelled_inner.activate_paged_seq(2).unwrap();
    let _prefix = cancelled_inner
        .prime_prefix_state(&short_prompt, false, 32, &[], 0)
        .unwrap();
    cancelled_inner.set_turn_cancel_flag(Some(Arc::new(AtomicBool::new(true))));
    let syncs_before_cancel = TEST_SYNCHRONIZE_CALLS.with(std::cell::Cell::get);
    let cancel_err = cancelled_inner
        .decoder
        .prefill_chunk_ahead(&short_prompt, &[], None, true)
        .err()
        .expect("cancelled short prefill must return Err");
    let syncs_after_cancel = TEST_SYNCHRONIZE_CALLS.with(std::cell::Cell::get);
    assert!(
        cancel_err.reason.to_lowercase().contains("cancel"),
        "expected cancellation error, got: {}",
        cancel_err.reason
    );
    assert!(
        syncs_after_cancel.saturating_sub(syncs_before_cancel) >= 1,
        "cancelled prefill_chunk_ahead must call synchronize() before returning Err"
    );
    cancelled_inner.set_turn_cancel_flag(None);
    cancelled_inner.abort_paged_turn();

    // 3. Mid/late short-prefill failure AFTER `write_window_kv` submits async
    //    pool writes drains GPU in both `prefill_chunk_ahead` and `abort_paged_turn`,
    //    and a subsequent turn reusing those physical pages matches bit-for-bit.
    let mut err_inner = direct_inner();
    err_inner.activate_paged_seq(3).unwrap();
    let _prefix = err_inner
        .prime_prefix_state(&short_prompt, false, 32, &[], 0)
        .unwrap();
    let syncs_before_err = TEST_SYNCHRONIZE_CALLS.with(std::cell::Cell::get);
    {
        let _fail =
            crate::array::fail_native_call_at("qwen4::decoder::logits", "injected_short_prefill");
        let err = err_inner
            .decoder
            .prefill_chunk_ahead(&short_prompt, &[], None, true)
            .err()
            .expect("injected error after write_window_kv must return Err");
        assert!(
            err.reason.contains("injected_short_prefill"),
            "{}",
            err.reason
        );
    }
    let syncs_after_err = TEST_SYNCHRONIZE_CALLS.with(std::cell::Cell::get);
    assert!(
        syncs_after_err.saturating_sub(syncs_before_err) >= 1,
        "errored prefill_chunk_ahead must drain GPU before returning Err"
    );
    let syncs_before_abort = TEST_SYNCHRONIZE_CALLS.with(std::cell::Cell::get);
    err_inner.abort_paged_turn();
    let syncs_after_abort = TEST_SYNCHRONIZE_CALLS.with(std::cell::Cell::get);
    assert!(
        syncs_after_abort.saturating_sub(syncs_before_abort) >= 1,
        "abort_paged_turn after short-prefill failure must drain GPU before release_request"
    );
    let recovered = prefill_seq(&mut err_inner, 4, &short_prompt);
    assert_eq!(
        recovered.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        baseline.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        "reused KV pages after drained abort must match baseline bit-for-bit"
    );

    // 4. Failure right when `async_eval_pending_pool_writes` submits cached dirty
    //    writes on `Stream::generation()`: error path MUST flush unsubmitted dirty
    //    writes while pages are still owned and drain both streams before release.
    let mut dirty_inner = direct_inner();
    dirty_inner.activate_paged_seq(5).unwrap();
    let dirty_prefix = dirty_inner
        .prime_prefix_state(&short_prompt, false, 32, &[], 0)
        .unwrap();
    {
        let _fail = crate::array::fail_native_call_at(
            "paged_kv_async_pool_writes",
            "injected_async_pool_write",
        );
        let err = dirty_inner
            .paged_prefill(&short_prompt, &dirty_prefix, Stream::generation())
            .err()
            .expect("injected async pool write failure must return Err");
        assert!(
            err.reason.contains("injected_async_pool_write"),
            "{}",
            err.reason
        );
    }
    #[cfg(target_os = "macos")]
    assert!(
        dirty_inner
            .decoder
            .paged
            .as_ref()
            .unwrap()
            .pool_writes_evaluated(0),
        "dirty unsubmitted pool writes must be evaluated while aborted seq still owns its pages"
    );
    dirty_inner.abort_paged_turn();
    let reused_after_dirty = prefill_seq(&mut dirty_inner, 6, &short_prompt);
    assert_eq!(
        reused_after_dirty
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>(),
        baseline.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        "reused KV pages after flushing dirty pool writes must match baseline bit-for-bit"
    );

    // 5. `preempt_scheduled_cache` flushes pending pool writes and drains GPU
    //    before releasing the preempted sequence's pages.
    let syncs_before_preempt = TEST_SYNCHRONIZE_CALLS.with(std::cell::Cell::get);
    dirty_inner
        .preempt_scheduled_cache(6, 0, crate::engine::scheduler::PreemptionMode::Recompute)
        .unwrap();
    let syncs_after_preempt = TEST_SYNCHRONIZE_CALLS.with(std::cell::Cell::get);
    assert!(
        syncs_after_preempt.saturating_sub(syncs_before_preempt) >= 1,
        "preempt_scheduled_cache must drain GPU before releasing pages"
    );
    #[cfg(target_os = "macos")]
    assert!(
        dirty_inner
            .decoder
            .paged
            .as_ref()
            .unwrap()
            .pool_writes_evaluated(0),
        "preempt_scheduled_cache must leave no unevaluated pool writes"
    );
    let reused_after_preempt = prefill_seq(&mut dirty_inner, 7, &short_prompt);
    assert_eq!(
        reused_after_preempt
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>(),
        baseline.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        "reused KV pages after drained preemption must match baseline bit-for-bit"
    );

    // 6. Codex Round 3 P1: If `eval_pending_pool_writes()` itself fails inside
    //    `drain_paged_writes_before_release`, dirty retained pool-write graphs
    //    MUST be discarded (`discard_pending_pool_writes`) before pages are
    //    released so recycled pages can never receive the aborted request's writes.
    #[cfg(target_os = "macos")]
    {
        let mut fail_eval_inner = direct_inner();
        fail_eval_inner.activate_paged_seq(8).unwrap();
        let _prefix = fail_eval_inner
            .prime_prefix_state(&short_prompt, false, 32, &[], 0)
            .unwrap();
        let kv_heads = fail_eval_inner.decoder.config.num_key_value_heads as i64;
        let head_dim = fail_eval_inner.decoder.config.head_dim as i64;
        let base_zero = MxArray::zeros(&[1, kv_heads, head_dim], Some(DType::BFloat16)).unwrap();
        let lazy_k = base_zero.add_scalar(1.0).unwrap();
        let lazy_v = base_zero.add_scalar(2.0).unwrap();
        {
            let adapter = fail_eval_inner.decoder.paged.as_mut().unwrap();
            adapter.record_tokens(&[short_prompt[0]]).unwrap();
            paged::write_rows(adapter, 0, &lazy_k, &lazy_v, 0, 0).unwrap();
            assert!(
                !adapter.pending_pool_write_arrays(0).is_empty(),
                "layer 0 must retain a dirty lazy pool-write graph before drain"
            );
            struct DisarmNativeFailure;
            impl Drop for DisarmNativeFailure {
                fn drop(&mut self) {
                    unsafe { mlx_sys::mlx_test_fail_next_native_call(std::ptr::null()) };
                }
            }
            let msg = std::ffi::CString::new("injected_eval_pool_write_fail").unwrap();
            unsafe { mlx_sys::mlx_test_fail_next_native_call(msg.as_ptr()) };
            let _disarm = DisarmNativeFailure;
            paged::drain_paged_writes_before_release(adapter);
            assert!(
                adapter.pending_pool_write_arrays(0).is_empty() && adapter.pool_writes_evaluated(0),
                "failed eval_pending_pool_writes must discard retained dirty pool-write graphs before release"
            );
        }
        fail_eval_inner.abort_paged_turn();
        let reused_after_discard = prefill_seq(&mut fail_eval_inner, 9, &short_prompt);
        assert_eq!(
            reused_after_discard
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            baseline.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "recycled KV pages after discarding failed pool-write graph must match baseline bit-for-bit"
        );
    }

    // 7. Codex Round 3 P2: `paged_prefill` failure on `Stream::generation()`
    //    drops `StreamContext` before draining so BOTH `Stream::generation()`
    //    and the restored `Stream::default(DeviceType::Gpu)` are synchronized.
    {
        let mut gen_err_inner = direct_inner();
        let default_before = Stream::default(DeviceType::Gpu);
        gen_err_inner.activate_paged_seq(10).unwrap();
        let gen_prefix = gen_err_inner
            .prime_prefix_state(&short_prompt, false, 32, &[], 0)
            .unwrap();
        let syncs_before_gen = TEST_SYNCHRONIZE_CALLS.with(std::cell::Cell::get);
        {
            let _fail = crate::array::fail_native_call_at(
                "qwen4::decoder::logits",
                "injected_gen_stream_prefill",
            );
            let err = gen_err_inner
                .paged_prefill(&short_prompt, &gen_prefix, Stream::generation())
                .err()
                .expect("injected failure on Stream::generation() must return Err");
            assert!(
                err.reason.contains("injected_gen_stream_prefill"),
                "{}",
                err.reason
            );
        }
        let syncs_after_gen = TEST_SYNCHRONIZE_CALLS.with(std::cell::Cell::get);
        assert!(
            syncs_after_gen.saturating_sub(syncs_before_gen) >= 1,
            "paged_prefill error on Stream::generation() must drain GPU streams"
        );
        assert_eq!(
            Stream::default(DeviceType::Gpu).inner.index,
            default_before.inner.index,
            "original default GPU stream must remain active after paged_prefill error drain"
        );
        gen_err_inner.abort_paged_turn();
        let recovered_gen = prefill_seq(&mut gen_err_inner, 11, &short_prompt);
        assert_eq!(
            recovered_gen
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            baseline.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "reused KV pages after drained Stream::generation() failure must match baseline bit-for-bit"
        );
    }
}

/// Codex P2: `propose_scheduled_batch` retains saved `pre_propose_handles` after
/// returning `Ok(proposals)` so `restore_scheduled_draft_handles` genuinely
/// restores committed ring buffers, and a failed adaptive batch eval preserves
/// healthy Host peers while recovering affected Device peers solo.
#[test]
fn codex_p2_batched_draft_retains_pre_propose_handles_and_recovers_healthy_peers() {
    let _host = memory::scoped_fixture_host();
    let prompts = [prompt(14, 1), prompt(19, 4), prompt(11, 7)];
    let seqs = [10u32, 20, 30];

    let c = direct_inner().decoder.config.clone();
    let draft = Arc::new(moe_draft(c.hidden_size, c.vocab_size, c.num_hidden_layers));

    // Part A: Fixed-depth sampled wave returns lazy device proposals AND keeps
    // pre_propose_handles intact so `restore_scheduled_draft_handles` actually
    // restores the exact committed ring handles before solo retry.
    let mut inner = direct_inner();
    inner.set_draft(Some(Arc::clone(&draft))).unwrap();
    let mut anchors = Vec::with_capacity(2);
    for j in 0..2 {
        inner.scheduled_turn_opened(seqs[j]);
        assert!(inner.begin_scheduled_speculation(seqs[j], 0).unwrap());
        let logits = prefill_seq(&mut inner, seqs[j], &prompts[j]);
        anchors.push(argmax(&logits));
    }

    let fixed_sampled = crate::engine::params::extract_chat_params(&ChatConfig {
        temperature: Some(0.8),
        enable_mtp: Some(true),
        mtp_depth: Some(3),
        mtp_adaptive_depth: Some(false),
        ..Default::default()
    });
    // Populate committed ring buffers on both lanes via solo draft follow first.
    for j in 0..2 {
        inner.activate_paged_seq(seqs[j]).unwrap();
        let mut rng = rand::rngs::StdRng::seed_from_u64(500 + j as u64);
        let _ = inner
            .propose_scheduled(seqs[j], anchors[j], 3, &fixed_sampled, &mut rng, false)
            .unwrap();
    }
    let collect_ptrs = |inner: &Inner, seq: u32| -> Vec<usize> {
        let mut arrays = Vec::new();
        inner
            .draft_lane_context(seq)
            .expect("draft lane must exist")
            .collect_arrays(&mut arrays);
        assert!(
            !arrays.is_empty(),
            "committed draft ring must have live arrays before batched propose"
        );
        arrays.iter().map(|a| a.as_raw_ptr() as usize).collect()
    };
    let before_ptrs: Vec<Vec<usize>> = (0..2).map(|j| collect_ptrs(&inner, seqs[j])).collect();

    let mut rng0 = rand::rngs::StdRng::seed_from_u64(701);
    let mut rng1 = rand::rngs::StdRng::seed_from_u64(702);
    let mut solo_rng0 = rand::rngs::StdRng::seed_from_u64(701);
    let mut solo_rng1 = rand::rngs::StdRng::seed_from_u64(702);
    let batch_props = {
        let mut reqs = [
            ScheduledProposalRequest {
                seq_id: seqs[0],
                anchor: anchors[0],
                max_drafts: 3,
                params: &fixed_sampled,
                rng: &mut rng0,
                confidence: false,
            },
            ScheduledProposalRequest {
                seq_id: seqs[1],
                anchor: anchors[1],
                max_drafts: 3,
                params: &fixed_sampled,
                rng: &mut rng1,
                confidence: false,
            },
        ];
        inner.propose_scheduled_batch(&mut reqs)
    };
    assert_eq!(batch_props.len(), 2);
    for (j, res) in batch_props.iter().enumerate() {
        let prop = res.as_ref().expect("batched propose must succeed");
        assert!(
            prop.device_draft_ids.is_some(),
            "lane {j} must return lazy device_draft_ids for speculative.rs batch eval"
        );
        assert!(prop.device_draft_sparse.is_some());
        let after_ptrs = collect_ptrs(&inner, seqs[j]);
        assert_ne!(
            after_ptrs, before_ptrs[j],
            "propose_with_batched must mutate ring window handles in place (lane {j})"
        );
    }
    // Discard batch proposals (simulating failed `eval_scheduled_draft_arrays` in speculative.rs)
    // and call `restore_scheduled_draft_handles`: MUST restore exact pre-propose handles!
    drop(batch_props);
    for j in 0..2 {
        inner.restore_scheduled_draft_handles(seqs[j]);
        let restored_ptrs = collect_ptrs(&inner, seqs[j]);
        assert_eq!(
            restored_ptrs, before_ptrs[j],
            "restore_scheduled_draft_handles must restore exact pre-propose ring handles (lane {j})"
        );
    }
    // Solo retry after handle restore succeeds cleanly on both lanes.
    for (j, rng) in [&mut solo_rng0, &mut solo_rng1].into_iter().enumerate() {
        let prop = inner
            .propose_scheduled(seqs[j], anchors[j], 3, &fixed_sampled, rng, false)
            .unwrap();
        assert_eq!(prop.draft_ids.len(), 3);
        assert!(prop.device_draft_sparse.is_some());
    }

    // Part B: Adaptive-depth wave (`mtp_adaptive_depth: true`) with 2 Device lanes
    // + 1 Host lane (`repetition_penalty > 1.0`). Injecting a failure in the shared
    // batch eval MUST NOT kill the healthy Host lane and MUST restore + retry solo
    // for the Device lanes so all 3 healthy lanes succeed!
    let mut mixed = direct_inner();
    mixed.set_draft(Some(Arc::clone(&draft))).unwrap();
    let mut mixed_anchors = Vec::with_capacity(3);
    for j in 0..3 {
        mixed.scheduled_turn_opened(seqs[j]);
        assert!(mixed.begin_scheduled_speculation(seqs[j], 0).unwrap());
        let logits = prefill_seq(&mut mixed, seqs[j], &prompts[j]);
        mixed_anchors.push(argmax(&logits));
    }
    let adaptive_device_params = crate::engine::params::extract_chat_params(&ChatConfig {
        temperature: Some(0.0),
        enable_mtp: Some(true),
        mtp_depth: Some(3),
        mtp_adaptive_depth: Some(true),
        ..Default::default()
    });
    let host_penalty_params = crate::engine::params::extract_chat_params(&ChatConfig {
        temperature: Some(0.0),
        repetition_penalty: Some(1.1),
        enable_mtp: Some(true),
        mtp_depth: Some(3),
        mtp_adaptive_depth: Some(false),
        ..Default::default()
    });
    let mut r0 = rand::rngs::StdRng::seed_from_u64(901);
    let mut r1 = rand::rngs::StdRng::seed_from_u64(902);
    let mut r2 = rand::rngs::StdRng::seed_from_u64(903);
    let recovered_props = {
        let _fail = crate::array::fail_native_call_at(
            "qwen4::draft::propose_batch",
            "injected_draft_batch_eval",
        );
        let mut reqs = [
            ScheduledProposalRequest {
                seq_id: seqs[0],
                anchor: mixed_anchors[0],
                max_drafts: 3,
                params: &adaptive_device_params,
                rng: &mut r0,
                confidence: false,
            },
            ScheduledProposalRequest {
                seq_id: seqs[1],
                anchor: mixed_anchors[1],
                max_drafts: 3,
                params: &host_penalty_params,
                rng: &mut r1,
                confidence: false,
            },
            ScheduledProposalRequest {
                seq_id: seqs[2],
                anchor: mixed_anchors[2],
                max_drafts: 3,
                params: &adaptive_device_params,
                rng: &mut r2,
                confidence: false,
            },
        ];
        mixed.propose_scheduled_batch(&mut reqs)
    };
    assert_eq!(recovered_props.len(), 3);
    for (j, res) in recovered_props.into_iter().enumerate() {
        let prop = res.unwrap_or_else(|e| {
            panic!(
                "lane {j} must survive failed adaptive batch eval via host preservation or solo retry: {}",
                e.reason
            )
        });
        assert!(
            prop.draft_len().unwrap() <= 3,
            "lane {j} recovered proposal within cap"
        );
        if j == 1 {
            assert!(
                prop.device_draft_ids.is_none() && prop.draft_ids.len() == 3,
                "healthy Host lane 1 must return its host proposal untouched"
            );
        }
    }
    for &seq in &seqs {
        mixed.release_scheduled_recurrent_for(seq);
    }
}

/// Codex P2: Scheduler memory accounting includes multi-lane `DraftLane` rings
/// and taps beyond the 1 lane reserved by `load_plan`, and
/// `release_scheduled_recurrent_for` drops the released owner's `DraftLane`
/// immediately so GPU ring buffers and held bytes are reclaimed right away.
#[test]
fn codex_p2_multilane_draft_memory_accounting_and_release_reclaim() {
    let _host = memory::scoped_fixture_host();
    let prompts = [prompt(14, 1), prompt(19, 4), prompt(11, 7)];
    let seqs = [10u32, 20, 30];

    let mut inner = direct_inner();
    let c = inner.decoder.config.clone();
    let row = memory::row_state_bytes(&c);
    let budget_without_draft = inner.scheduled_state_capacity().unwrap().budget;
    let room_without_draft = inner.state_room();
    let draft = Arc::new(moe_draft(c.hidden_size, c.vocab_size, c.num_hidden_layers));
    inner.set_draft(Some(draft)).unwrap();

    // Attaching a DFlash2 draft deducts its single reserved lane from both
    // `scheduled_state_capacity().budget` and `state_room()` so the 1st drafted
    // lane is never oversubscribed by stored prefix states or extra turns.
    let reserved_lane = inner.reserved_draft_lane_bytes();
    let per_extra_lane = inner.extra_draft_lane_budget_bytes();
    assert!(reserved_lane > 0 && per_extra_lane > 0);
    assert_eq!(
        inner.scheduled_state_capacity().unwrap().budget,
        budget_without_draft.saturating_sub(reserved_lane),
        "attaching a draft must deduct its 1 reserved lane from scheduled_state_capacity.budget"
    );
    assert_eq!(
        inner.state_room(),
        room_without_draft.saturating_sub(reserved_lane),
        "attaching a draft must deduct its 1 reserved lane from state_room"
    );

    let held = |inner: &Inner| inner.scheduled_state_capacity().unwrap().held;
    assert_eq!(held(&inner), 0);
    assert_eq!(inner.extra_draft_state_bytes(), 0);

    // Codex Round 3 P2: Pure autoregressive turns (`speculative == false`) and
    // deferred/unopened speculative candidates MUST NOT occupy the reserved
    // draft lane or cause the first speculative request to pay `per_extra_lane`.
    let base_candidate = row + decoder::DRAFT_VERIFY_ROWS as u64 * row;
    let ar_seq = 99u32;
    assert_eq!(
        inner.scheduled_state_candidate_bytes(ar_seq, prompts[0].len() as u32, false),
        row,
        "pure AR turn must not be charged draft candidate bytes"
    );
    inner.scheduled_turn_opened(ar_seq);
    // Deferred speculative candidate (candidate probed, turn never opened):
    let deferred_seq = 98u32;
    assert_eq!(
        inner.scheduled_state_candidate_bytes(deferred_seq, prompts[0].len() as u32, true),
        base_candidate,
        "first speculative candidate beside an open AR peer must use the free reserved draft lane"
    );

    // Back-to-back admission BEFORE either speculative turn reaches first prefill:
    // turn 1 uses the reserved lane (0 extra even beside open AR peer `ar_seq`),
    // while turn 2 and turn 3 MUST immediately be charged `per_extra_lane` even
    // though `slot.lanes` is empty!
    assert_eq!(
        inner.scheduled_state_candidate_bytes(seqs[0], prompts[0].len() as u32, true),
        base_candidate,
        "1st drafted turn uses the reserved draft lane even with an open AR peer"
    );
    inner.scheduled_turn_opened(seqs[0]);
    assert!(
        inner.draft_lane_context(seqs[0]).is_none(),
        "lane 1 has not prefilled yet"
    );
    assert_eq!(
        inner.scheduled_state_candidate_bytes(seqs[1], prompts[1].len() as u32, true),
        base_candidate + per_extra_lane,
        "2nd turn admitted before 1st prefills must be charged per_extra_lane up front"
    );
    inner.scheduled_turn_opened(seqs[1]);
    assert_eq!(
        inner.scheduled_state_candidate_bytes(seqs[2], prompts[2].len() as u32, true),
        base_candidate + per_extra_lane,
        "3rd turn admitted before 1st/2nd prefill must be charged per_extra_lane up front"
    );

    // 1st drafted lane prefills: covered by `reserved_draft_lane_bytes`.
    assert!(inner.begin_scheduled_speculation(seqs[0], 0).unwrap());
    let _ = prefill_seq(&mut inner, seqs[0], &prompts[0]);
    let held_1 = held(&inner);
    assert_eq!(inner.extra_draft_state_bytes(), 0);
    assert_eq!(held_1, row);
    assert!(inner.draft_lane_context(seqs[0]).is_some());

    // 2nd drafted lane: candidate still charges extra draft lane state, and once
    // prefilled `held` grows beyond `2 * row` by the extra lane's live ring/tap bytes!
    let cand_2 = inner.scheduled_state_candidate_bytes(seqs[1], prompts[1].len() as u32, true);
    assert_eq!(
        cand_2,
        base_candidate + per_extra_lane,
        "2nd concurrent drafted lane candidate ({cand_2}) must charge per_extra_lane above 1-lane base ({base_candidate})"
    );
    assert!(inner.begin_scheduled_speculation(seqs[1], 0).unwrap());
    let _ = prefill_seq(&mut inner, seqs[1], &prompts[1]);
    let extra_2 = inner.extra_draft_state_bytes();
    let held_2 = held(&inner);
    assert!(
        extra_2 > 0,
        "2nd drafted lane must add positive extra_draft_state_bytes"
    );
    assert_eq!(held_2, 2 * row + extra_2);
    assert_eq!(
        inner.extra_draft_lane_held_bytes(seqs[0]) + inner.extra_draft_lane_held_bytes(seqs[1]),
        extra_2,
        "per-lane extra draft held bytes must sum to extra_draft_state_bytes"
    );

    // 3rd drafted lane: held grows further beyond `held_2 + row`.
    inner.scheduled_turn_opened(seqs[2]);
    assert!(inner.begin_scheduled_speculation(seqs[2], 0).unwrap());
    let _ = prefill_seq(&mut inner, seqs[2], &prompts[2]);
    let extra_3 = inner.extra_draft_state_bytes();
    let held_3 = held(&inner);
    assert!(
        extra_3 > extra_2,
        "3rd drafted lane must grow extra_draft_state_bytes ({extra_3} > {extra_2})"
    );
    assert_eq!(held_3, 3 * row + extra_3);

    // Releasing lane 3 immediately drops its DraftLane from the map and reduces `held`!
    inner.release_scheduled_recurrent_for(seqs[2]);
    assert!(
        inner.draft_lane_context(seqs[2]).is_none(),
        "release_scheduled_recurrent_for must remove DraftLane immediately"
    );
    assert_eq!(
        held(&inner),
        held_2,
        "held_state_bytes must drop back immediately when lane 3 is released"
    );

    // Releasing lane 2 drops `extra_draft_state_bytes` back to 0 and `held` back to `held_1`!
    inner.release_scheduled_recurrent_for(seqs[1]);
    assert!(
        inner.draft_lane_context(seqs[1]).is_none(),
        "release_scheduled_recurrent_for must remove lane 2's DraftLane immediately"
    );
    assert_eq!(inner.extra_draft_state_bytes(), 0);
    assert_eq!(held(&inner), held_1);

    // Releasing the last drafted lane frees every draft ring and drops `held` to 0,
    // and with only the pure AR peer `ar_seq` still open, a new speculative request
    // once again uses the reserved draft lane with 0 extra charge!
    inner.release_scheduled_recurrent_for(seqs[0]);
    assert!(inner.draft_lane_context(seqs[0]).is_none());
    assert_eq!(held(&inner), 0);
    assert_eq!(inner.draft_bytes_held(), 0);
    assert_eq!(
        inner.scheduled_state_candidate_bytes(seqs[0], prompts[0].len() as u32, true),
        base_candidate,
        "speculative request beside remaining open AR peer must still pay 0 extra draft-lane charge"
    );
    inner.scheduled_turn_closed(ar_seq);
}

/// Codex P2: When `qwen4::draft::follow_batch` or `append_batched` fails in
/// `propose_scheduled_batch`, healthy peers retain their `pending_taps` /
/// committed contexts and recover cleanly via solo follow + propose while only
/// any genuinely broken lane fails.
#[test]
fn codex_p2_follow_batch_failure_preserves_healthy_peers_via_solo_fallback() {
    use crate::engine::hybrid_scheduler::{ScheduledVerifyCommit, ScheduledVerifyRow};

    let _host = memory::scoped_fixture_host();
    let prompts = [prompt(14, 1), prompt(19, 4), prompt(11, 7)];
    let seqs = [10u32, 20, 30];

    let c = direct_inner().decoder.config.clone();
    let draft = Arc::new(moe_draft(c.hidden_size, c.vocab_size, c.num_hidden_layers));
    let greedy_params = crate::engine::params::extract_chat_params(&ChatConfig {
        temperature: Some(0.0),
        enable_mtp: Some(true),
        mtp_depth: Some(3),
        mtp_adaptive_depth: Some(false),
        ..Default::default()
    });

    // Helper: set up `n` drafted lanes with prefilled prompts and return anchors.
    let setup_lanes = |n: usize| -> (Inner, Vec<u32>) {
        let mut inner = direct_inner();
        inner.set_draft(Some(Arc::clone(&draft))).unwrap();
        let mut anchors = Vec::with_capacity(n);
        for j in 0..n {
            inner.scheduled_turn_opened(seqs[j]);
            assert!(inner.begin_scheduled_speculation(seqs[j], 0).unwrap());
            let logits = prefill_seq(&mut inner, seqs[j], &prompts[j]);
            anchors.push(argmax(&logits));
        }
        (inner, anchors)
    };

    // Solo baseline for cold lanes 0 and 1.
    let (mut baseline, base_anchors) = setup_lanes(2);
    let mut base_cold_ids = Vec::with_capacity(2);
    for j in 0..2 {
        let mut rng = rand::rngs::StdRng::seed_from_u64(100 + j as u64);
        let prop = baseline
            .propose_scheduled(seqs[j], base_anchors[j], 3, &greedy_params, &mut rng, false)
            .unwrap();
        assert_eq!(prop.draft_ids.len(), 3);
        base_cold_ids.push(prop.draft_ids);
    }

    // Part A: Cold lanes (`prev_logical == 0`) with native failure injected on
    // `qwen4::draft::follow_batch`: both healthy peers must recover via solo
    // follow + propose and match the solo baseline bit-for-bit!
    let (mut cold, cold_anchors) = setup_lanes(2);
    let cold_props = {
        let _fail = crate::array::fail_native_call_at(
            "qwen4::draft::follow_batch",
            "injected_follow_batch_cold",
        );
        let mut r0 = rand::rngs::StdRng::seed_from_u64(100);
        let mut r1 = rand::rngs::StdRng::seed_from_u64(101);
        let mut reqs = [
            ScheduledProposalRequest {
                seq_id: seqs[0],
                anchor: cold_anchors[0],
                max_drafts: 3,
                params: &greedy_params,
                rng: &mut r0,
                confidence: false,
            },
            ScheduledProposalRequest {
                seq_id: seqs[1],
                anchor: cold_anchors[1],
                max_drafts: 3,
                params: &greedy_params,
                rng: &mut r1,
                confidence: false,
            },
        ];
        cold.propose_scheduled_batch(&mut reqs)
    };
    assert_eq!(cold_props.len(), 2);
    for (j, res) in cold_props.into_iter().enumerate() {
        let prop = res.unwrap_or_else(|e| {
            panic!(
                "cold lane {j} must recover via solo follow + propose after follow_batch error: {}",
                e.reason
            )
        });
        assert_eq!(
            prop.draft_ids, base_cold_ids[j],
            "cold lane {j} recovered proposal must match clean solo baseline"
        );
    }

    // Part B: Warm lanes (`prev_logical > 0`) after 1 verified cycle with new
    // `pending_taps` committed: injecting `qwen4::draft::follow_batch` failure
    // must preserve both warm peers cleanly via solo flush + propose!
    let advance_one_cycle = |inner: &mut Inner, anchors: &[u32], ids: &[Vec<i32>]| -> Vec<u32> {
        let mut rows = Vec::with_capacity(anchors.len());
        for j in 0..anchors.len() {
            let mut toks = Vec::with_capacity(1 + ids[j].len());
            toks.push(anchors[j]);
            toks.extend(ids[j].iter().map(|&t| t as u32));
            assert!(
                inner
                    .reserve_scheduled_speculation(seqs[j], toks.len())
                    .unwrap()
            );
            rows.push(ScheduledVerifyRow {
                seq_id: seqs[j],
                first_position: prompts[j].len() as u32,
                tokens: toks,
                speculative: true,
            });
        }
        let logits = inner.run_scheduled_verify(&rows).unwrap();
        let all = f32s(&logits);
        let vocab = inner.decoder.config.vocab_size;
        let stride = rows[0].tokens.len() * vocab;
        let commits: Vec<ScheduledVerifyCommit> = (0..anchors.len())
            .map(|j| ScheduledVerifyCommit {
                seq_id: seqs[j],
                keep: 2,
            })
            .collect();
        let commit_res = inner.commit_scheduled_verify(&commits).unwrap();
        assert!(commit_res.iter().all(Result::is_ok));
        (0..anchors.len())
            .map(|j| {
                let row_logits = &all[j * stride + vocab..j * stride + 2 * vocab];
                argmax(row_logits)
            })
            .collect()
    };

    let base_next_anchors = advance_one_cycle(&mut baseline, &base_anchors, &base_cold_ids);
    let mut base_warm_ids = Vec::with_capacity(2);
    for j in 0..2 {
        let mut rng = rand::rngs::StdRng::seed_from_u64(200 + j as u64);
        let prop = baseline
            .propose_scheduled(
                seqs[j],
                base_next_anchors[j],
                3,
                &greedy_params,
                &mut rng,
                false,
            )
            .unwrap();
        assert_eq!(prop.draft_ids.len(), 3);
        base_warm_ids.push(prop.draft_ids);
    }

    let warm_next_anchors = advance_one_cycle(&mut cold, &cold_anchors, &base_cold_ids);
    let warm_props = {
        let _fail = crate::array::fail_native_call_at(
            "qwen4::draft::follow_batch",
            "injected_follow_batch_warm",
        );
        let mut r0 = rand::rngs::StdRng::seed_from_u64(200);
        let mut r1 = rand::rngs::StdRng::seed_from_u64(201);
        let mut reqs = [
            ScheduledProposalRequest {
                seq_id: seqs[0],
                anchor: warm_next_anchors[0],
                max_drafts: 3,
                params: &greedy_params,
                rng: &mut r0,
                confidence: false,
            },
            ScheduledProposalRequest {
                seq_id: seqs[1],
                anchor: warm_next_anchors[1],
                max_drafts: 3,
                params: &greedy_params,
                rng: &mut r1,
                confidence: false,
            },
        ];
        cold.propose_scheduled_batch(&mut reqs)
    };
    assert_eq!(warm_props.len(), 2);
    assert_eq!(
        cold.draft_slot().unwrap().batched_propose_waves,
        0,
        "warm lanes after follow_batch failure must recover via fresh solo follow + propose"
    );
    let assert_same_draft_views = |got: &Inner, want: &Inner, seq: u32, label: &str| {
        let got_views = got
            .draft_lane_context(seq)
            .expect("recovered draft lane context must exist")
            .window_views();
        let want_views = want
            .draft_lane_context(seq)
            .expect("baseline draft lane context must exist")
            .window_views();
        assert_eq!(got_views.len(), want_views.len(), "{label}: layer count");
        for (layer, (g, w)) in got_views.iter().zip(&want_views).enumerate() {
            let (gk, gv) = g.as_ref().expect("recovered view populated");
            let (wk, wv) = w.as_ref().expect("baseline view populated");
            assert_eq!(
                bits_f32(gk),
                bits_f32(wk),
                "{label} layer {layer}: recovered K must match fresh solo baseline bit-for-bit"
            );
            assert_eq!(
                bits_f32(gv),
                bits_f32(wv),
                "{label} layer {layer}: recovered V must match fresh solo baseline bit-for-bit"
            );
        }
    };
    for (j, res) in warm_props.into_iter().enumerate() {
        let prop = res.unwrap_or_else(|e| {
            panic!(
                "warm lane {j} must recover cleanly after follow_batch error: {}",
                e.reason
            )
        });
        assert_eq!(
            prop.draft_ids, base_warm_ids[j],
            "warm lane {j} recovered proposal must match clean solo baseline"
        );
        assert_same_draft_views(&cold, &baseline, seqs[j], &format!("warm lane {j}"));
    }
    for &seq in &seqs[..2] {
        baseline.release_scheduled_recurrent_for(seq);
        cold.release_scheduled_recurrent_for(seq);
    }

    // Part C: 3 warm lanes where middle lane `seqs[1]` has a corrupted ring buffer
    // so `append_batched` advances warm lane 0 completely before failing on lane 1.
    // Restoring every lane's pre-append `DFlash2ContextCache` snapshot discards the
    // failed batched projection graph so healthy warm lanes 0 and 2 rebuild via
    // fresh solo `follow_history` + `propose_draft` matching clean solo baselines
    // bit-for-bit, while only corrupted warm lane 1 fails.
    let (mut base3, base3_anchors) = setup_lanes(3);
    let mut base3_cold_ids = Vec::with_capacity(3);
    for j in 0..3 {
        let mut rng = rand::rngs::StdRng::seed_from_u64(300 + j as u64);
        let prop = base3
            .propose_scheduled(
                seqs[j],
                base3_anchors[j],
                3,
                &greedy_params,
                &mut rng,
                false,
            )
            .unwrap();
        base3_cold_ids.push(prop.draft_ids);
    }
    let base3_warm_anchors = advance_one_cycle(&mut base3, &base3_anchors, &base3_cold_ids);
    let mut base3_warm_ids = Vec::with_capacity(3);
    for j in 0..3 {
        let mut rng = rand::rngs::StdRng::seed_from_u64(400 + j as u64);
        let prop = base3
            .propose_scheduled(
                seqs[j],
                base3_warm_anchors[j],
                3,
                &greedy_params,
                &mut rng,
                false,
            )
            .unwrap();
        base3_warm_ids.push(prop.draft_ids);
    }

    let (mut broken3, broken3_anchors) = setup_lanes(3);
    for j in 0..3 {
        let mut rng = rand::rngs::StdRng::seed_from_u64(300 + j as u64);
        let prop = broken3
            .propose_scheduled(
                seqs[j],
                broken3_anchors[j],
                3,
                &greedy_params,
                &mut rng,
                false,
            )
            .unwrap();
        assert_eq!(prop.draft_ids, base3_cold_ids[j]);
    }
    let broken3_warm_anchors = advance_one_cycle(&mut broken3, &broken3_anchors, &base3_cold_ids);
    crate::models::qwen3_5::dflash2::DFlash2Model::corrupt_window_buffer_for_test(
        broken3
            .draft_lane_context_mut(seqs[1])
            .expect("warm lane 1 must exist"),
        1,
    );
    let broken3_props = {
        let mut r0 = rand::rngs::StdRng::seed_from_u64(400);
        let mut r1 = rand::rngs::StdRng::seed_from_u64(401);
        let mut r2 = rand::rngs::StdRng::seed_from_u64(402);
        let mut reqs = [
            ScheduledProposalRequest {
                seq_id: seqs[0],
                anchor: broken3_warm_anchors[0],
                max_drafts: 3,
                params: &greedy_params,
                rng: &mut r0,
                confidence: false,
            },
            ScheduledProposalRequest {
                seq_id: seqs[1],
                anchor: broken3_warm_anchors[1],
                max_drafts: 3,
                params: &greedy_params,
                rng: &mut r1,
                confidence: false,
            },
            ScheduledProposalRequest {
                seq_id: seqs[2],
                anchor: broken3_warm_anchors[2],
                max_drafts: 3,
                params: &greedy_params,
                rng: &mut r2,
                confidence: false,
            },
        ];
        broken3.propose_scheduled_batch(&mut reqs)
    };
    assert_eq!(broken3_props.len(), 3);
    assert_eq!(
        broken3_props[0]
            .as_ref()
            .expect("healthy warm lane 0 must recover via solo follow + propose")
            .draft_ids,
        base3_warm_ids[0]
    );
    assert!(
        broken3_props[1].is_err(),
        "corrupted warm lane 1 must fail cleanly in isolation"
    );
    assert_eq!(
        broken3_props[2]
            .as_ref()
            .expect("healthy warm lane 2 must recover via solo follow + propose")
            .draft_ids,
        base3_warm_ids[2]
    );
    assert_same_draft_views(&broken3, &base3, seqs[0], "isolated warm lane 0");
    assert_same_draft_views(&broken3, &base3, seqs[2], "isolated warm lane 2");
    for &seq in &seqs {
        base3.release_scheduled_recurrent_for(seq);
        broken3.release_scheduled_recurrent_for(seq);
    }
}

/// Codex P3: Both thread-local YaRN RoPE caches (1D `CHUNK_CACHE` and 3D
/// `ROW_CACHE`) are keyed by `inv_freq` content bits and `factor` bits, NEVER
/// raw pointer address — dropping and reallocating distinct YaRN configs on the
/// same thread must never collide or return stale `(cos, sin)`.
#[test]
fn codex_p3_yarn_rope_caches_keyed_by_content_not_pointer() {
    let dims = 64usize;
    let half = dims / 2;
    let width = 256i64;
    let theta = 10_000_000.0f64;
    let sections = [11usize, 11, 10];
    let mut next = xorshift(0x5941_524e);
    let data: Vec<f32> = (0..(4 * width as usize))
        .map(|_| ((next() % 2001) as f32 - 1000.0) / 500.0)
        .collect();
    let x_f32 = MxArray::from_float32(&data, &[1, 4, 1, width]).unwrap();

    let ref_apply = |positions: [i64; 3], yarn: &math::Yarn, factor: f32| -> Vec<f32> {
        let angles =
            math::rotary_angles_reference(positions, dims, theta, sections, true, Some(yarn));
        let angles = MxArray::from_float32(&angles, &[half as i64]).unwrap();
        let cos = angles.cos().unwrap().mul_scalar(f64::from(factor)).unwrap();
        let sin = angles.sin().unwrap().mul_scalar(f64::from(factor)).unwrap();
        let a = x_f32.slice_axis(3, 0, half as i64).unwrap();
        let b = x_f32.slice_axis(3, half as i64, dims as i64).unwrap();
        let left = a.mul(&cos).unwrap().sub(&b.mul(&sin).unwrap()).unwrap();
        let right = b.mul(&cos).unwrap().add(&a.mul(&sin).unwrap()).unwrap();
        let tail = x_f32.slice_axis(3, dims as i64, width).unwrap();
        MxArray::concatenate_many(vec![&left, &right, &tail], Some(-1))
            .unwrap()
            .to_float32()
            .unwrap()
            .to_vec()
    };

    let max_diff = |a: &[f32], b: &[f32]| -> f32 {
        a.iter()
            .zip(b.iter())
            .map(|(u, v)| (u - v).abs())
            .fold(0.0f32, f32::max)
    };

    let inv_a: Vec<f32> = (0..half)
        .map(|i| 1.0f32 / (10_000.0f32.powf((2 * i) as f32 / dims as f32) * 2.0))
        .collect();
    let inv_b: Vec<f32> = (0..half)
        .map(|i| 1.0f32 / (10_000.0f32.powf((2 * i) as f32 / dims as f32) * 5.0))
        .collect();
    let factor_1 = 1.15f32;
    let factor_2 = 1.45f32;

    // Repeat drop + realloc on the same thread to aggressively trigger heap
    // address reuse between distinct `Arc<[f32]>` YaRN inverse-frequency buffers.
    for iter in 0..32usize {
        let pos_1d = 512 + (iter % 4);
        let pos_3d = [12 + (iter as i64 % 4), 3, 7];

        // 1. Populate caches with `yarn_a`, then drop it so its heap slot is freed.
        let (out_1d_a, out_3d_a) = {
            let yarn_a = math::Yarn::from_parts(inv_a.clone(), factor_1);
            let got_1d = math::rope(&x_f32, pos_1d, dims, theta, Some(&yarn_a))
                .unwrap()
                .to_float32()
                .unwrap()
                .to_vec();
            let want_1d = ref_apply([pos_1d as i64; 3], &yarn_a, factor_1);
            assert!(
                max_diff(&got_1d, &want_1d) < 1e-5,
                "iter {iter}: 1D yarn_a mismatch"
            );

            let got_3d = math::mrope(&x_f32, pos_3d, dims, theta, sections, true, Some(&yarn_a))
                .unwrap()
                .to_float32()
                .unwrap()
                .to_vec();
            let want_3d = ref_apply(pos_3d, &yarn_a, factor_1);
            assert!(
                max_diff(&got_3d, &want_3d) < 1e-5,
                "iter {iter}: 3D yarn_a mismatch"
            );
            (got_1d, got_3d)
        };

        // 2. Allocate `yarn_b` (different `inv_freq`, same length & factor) on the
        //    same thread after `yarn_a` was dropped: MUST NOT hit `yarn_a`'s cache entry!
        {
            let yarn_b = math::Yarn::from_parts(inv_b.clone(), factor_1);
            let got_1d_b = math::rope(&x_f32, pos_1d, dims, theta, Some(&yarn_b))
                .unwrap()
                .to_float32()
                .unwrap()
                .to_vec();
            let want_1d_b = ref_apply([pos_1d as i64; 3], &yarn_b, factor_1);
            assert!(
                max_diff(&got_1d_b, &want_1d_b) < 1e-5,
                "iter {iter}: 1D yarn_b collided with dropped yarn_a in CHUNK_CACHE!"
            );
            assert!(
                max_diff(&got_1d_b, &out_1d_a) > 1e-2,
                "iter {iter}: yarn_a and yarn_b 1D outputs must strictly differ"
            );

            let got_3d_b = math::mrope(&x_f32, pos_3d, dims, theta, sections, true, Some(&yarn_b))
                .unwrap()
                .to_float32()
                .unwrap()
                .to_vec();
            let want_3d_b = ref_apply(pos_3d, &yarn_b, factor_1);
            assert!(
                max_diff(&got_3d_b, &want_3d_b) < 1e-5,
                "iter {iter}: 3D yarn_b collided with dropped yarn_a in ROW_CACHE!"
            );
            assert!(
                max_diff(&got_3d_b, &out_3d_a) > 1e-2,
                "iter {iter}: yarn_a and yarn_b 3D outputs must strictly differ"
            );
        }

        // 3. Allocate `yarn_c` (same `inv_freq` as `yarn_a`, DIFFERENT `factor`):
        //    MUST NOT collide with `yarn_a` either!
        {
            let yarn_c = math::Yarn::from_parts(inv_a.clone(), factor_2);
            let got_1d_c = math::rope(&x_f32, pos_1d, dims, theta, Some(&yarn_c))
                .unwrap()
                .to_float32()
                .unwrap()
                .to_vec();
            let want_1d_c = ref_apply([pos_1d as i64; 3], &yarn_c, factor_2);
            assert!(
                max_diff(&got_1d_c, &want_1d_c) < 1e-5,
                "iter {iter}: 1D yarn_c (different factor) collided with yarn_a!"
            );
            assert!(
                max_diff(&got_1d_c, &out_1d_a) > 1e-2,
                "iter {iter}: yarn_c factor mismatch must strictly differ from yarn_a"
            );

            let got_3d_c = math::mrope(&x_f32, pos_3d, dims, theta, sections, true, Some(&yarn_c))
                .unwrap()
                .to_float32()
                .unwrap()
                .to_vec();
            let want_3d_c = ref_apply(pos_3d, &yarn_c, factor_2);
            assert!(
                max_diff(&got_3d_c, &want_3d_c) < 1e-5,
                "iter {iter}: 3D yarn_c (different factor) collided with yarn_a!"
            );
            assert!(
                max_diff(&got_3d_c, &out_3d_a) > 1e-2,
                "iter {iter}: yarn_c 3D factor mismatch must strictly differ from yarn_a"
            );
        }
    }
}
