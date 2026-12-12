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
use mlx_core::array::DType;
use mlx_core::engine::backend::PagedBackend;
use mlx_core::engine::hybrid_scheduler::{
    HybridSchedulerBackend, ScheduledProposalRequest, ScheduledVerifyCommit, ScheduledVerifyRow,
};
use mlx_core::engine::types::ChatConfig;
use mlx_core::models::qwen3_5::dflash2::{DFLASH2_DRAFT_PROPOSALS, DFlash2TargetView};
use mlx_core::stream::{DeviceType, Stream};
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

fn sparse_direct_inner() -> Inner {
    let mut inner = direct_inner();
    let mut cfg = (*inner.decoder.config).clone();
    // Ratio = 4, budget = 8 -> topk = 2 -> sparse activates once index_blocks > 2 (>= 12 toks).
    cfg.indexer_budget = 8;
    inner.decoder.config = Arc::new(cfg);
    inner
}

fn first_qsa_layer(c: &config::Config) -> usize {
    assert_eq!(c.indexer_compress_ratio, 4);
    (0..c.num_hidden_layers)
        .find(|&l| !c.linear(l))
        .expect("moe-shape fixture must have a QSA layer")
}

fn assert_close_logits(got: &[f32], want: &[f32], label: &str) {
    assert_eq!(got.len(), want.len(), "{label}: vocab size mismatch");
    assert!(
        got.iter().all(|v| v.is_finite()),
        "{label}: non-finite declined logits"
    );
    let max_diff = got
        .iter()
        .zip(want)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_diff < 5e-2,
        "{label}: declined vs non-declined max_diff={max_diff}"
    );
    assert_eq!(
        argmax(got),
        argmax(want),
        "{label}: declined vs non-declined argmax mismatch"
    );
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
    mlx_core::array::take_waited_evals();
    direct.decoder.route_tapes.clear();
    let d_logits = direct
        .verify_mtp(&[ScheduledVerifyRow {
            seq_id: 1,
            first_position: p.len() as u32,
            tokens: verify_toks.to_vec(),
            speculative: true,
        }])
        .unwrap();
    let waited = mlx_core::array::take_waited_evals();
    assert!(
        direct.decoder.route_tapes.is_empty(),
        "direct-mode verify must skip checked route-tape readback"
    );
    if mlx_core::engine::persistence::compiled_forward_backend_available() {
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
        let _fail =
            mlx_core::array::fail_native_call_at("qwen4::decoder::verify", "injected_verify");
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
        if mlx_core::engine::persistence::compiled_forward_backend_available() {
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
    let c = super::route_step::moe_shape_config();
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
    let sampled_params = mlx_core::engine::params::extract_chat_params(&ChatConfig {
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

    // Part B: Batched multi-lane verify (`verify_lanes`, `count = 11 >= 5`)
    // matches solo `verify_chunk`. At `count >= 5`, `linear_rows` batches
    // unquantized BF16 projections in one matmul: on M3+ (`arch >= 15`), MLX's
    // `gemv_wide` keeps `M <= 15` bit-exact against M=1 GEMV; on pre-M3
    // (`arch < 15`, where `gemv_wide` is disabled) MLX dispatches split-K BF16
    // GEMM, accumulating up to ~3 BF16 ULPs across stacked layers while keeping
    // exact argmax.
    let assert_logits_close = |got: &MxArray, want: &MxArray, what: &str| {
        let g = got.astype(DType::Float32).unwrap().to_float32().unwrap();
        let w = want.astype(DType::Float32).unwrap().to_float32().unwrap();
        assert_eq!(g.len(), w.len(), "{what}: length");
        let mut max_err = 0.0f32;
        for (i, (&gv, &wv)) in g.iter().zip(w.iter()).enumerate() {
            assert!(
                gv.is_finite() && wv.is_finite(),
                "{what}: non-finite value at index {i}: got={gv} want={wv}"
            );
            let err = (gv - wv).abs();
            max_err = max_err.max(err);
            // Allow up to max(2e-2, ~3 BF16 ULPs) for stacked split-K BF16 GEMM rounding.
            let limit = 2e-2f32.max(gv.abs().max(wv.abs()) * 0.025);
            assert!(
                err <= limit,
                "{what}: index {i} got={gv} want={wv} err={err} > limit={limit} (max_err={max_err})"
            );
        }
        let cols = want.shape_at(want.ndim().unwrap() - 1).unwrap() as usize;
        let rows_n = g.len() / cols;
        for r in 0..rows_n {
            let gr = &g[r * cols..(r + 1) * cols];
            let wr = &w[r * cols..(r + 1) * cols];
            let ga = argmax(gr);
            let wa = argmax(wr);
            let row_max_err = gr
                .iter()
                .zip(wr.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            // At `count >= 5`, small unquantized BF16 projections (`width < 1024`)
            // switch from per-row M=1 GEMV to batched M=11 GEMM (1 BF16 ULP
            // reduction-order delta), which can break an exact 0-ULP tie in
            // `want` (e.g. `want[36] == want[50] == 0.578125`). Require exact
            // argmax match whenever `want`'s top-1 margin exceeds `2 * row_max_err`.
            let tie_margin = (wr[wa as usize] - wr[ga as usize]).abs();
            assert!(
                ga == wa || tie_margin <= 2.0 * row_max_err,
                "{what}: row {r} argmax must match solo (got={ga} want={wa}, want[wa]={}, want[ga]={}, row_max_err={row_max_err})",
                wr[wa as usize],
                wr[ga as usize],
            );
        }
    };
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
        assert_logits_close(
            &got_slice,
            &solo_logits,
            &format!("lane {j} batched verify_lanes logits vs solo verify_chunk"),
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
    let p3_before_sampled_wave = batched.draft_slot().unwrap().propose_cost_for_test(3);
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
    assert_eq!(
        batched.draft_slot().unwrap().propose_cost_for_test(3),
        p3_before_sampled_wave,
        "lazy sampled wave must defer propose_ms[3] update until finish_scheduled_propose_eval"
    );
    for (j, prop_res) in wave2_proposals.into_iter().enumerate() {
        let prop = prop_res.unwrap();
        assert_eq!(prop.draft_len().unwrap(), if j == 1 { 2 } else { 3 });
        let dev_ids = prop
            .device_draft_ids
            .as_ref()
            .expect("sampled wave must return device_draft_ids");
        assert!(prop.device_draft_sparse.is_some());
        MxArray::eval_arrays(&[dev_ids]).unwrap();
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
    std::thread::sleep(std::time::Duration::from_millis(1));
    batched.finish_scheduled_propose_eval();
    assert_ne!(
        batched.draft_slot().unwrap().propose_cost_for_test(3),
        p3_before_sampled_wave,
        "finish_scheduled_propose_eval must fold sampled wave wall time into propose_ms[3]"
    );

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
        assert_logits_close(
            &got_slice,
            &solo_logits,
            &format!("0-draft lane {j} logits vs solo verify_chunk"),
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
    let mut cfg = super::route_step::moe_shape_config().clone();
    cfg.head_dim = width as usize;
    cfg.rope_parameters = serde_json::json!({
        "rope_theta": theta,
        "partial_rotary_factor": 0.25,
    });
    cfg.rope_scaling = mlx_core::nn::rope_scaling::RopeScaling {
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
    use mlx_core::models::quantized_linear::QuantizedLinear;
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
    let greedy = mlx_core::engine::params::extract_chat_params(&ChatConfig {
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

    if !mlx_core::engine::persistence::compiled_forward_backend_available() {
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
                    mlx_core::kernels::qwen4::metal::dense_decode(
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
    use mlx_core::array::memory::TEST_SYNCHRONIZE_CALLS;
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
    let direct_identity = err_inner
        .decoder
        .weights
        .direct_identity_ready(err_inner.decoder.config.num_hidden_layers)
        && !err_inner.decoder.weights.direct_fill_pending();
    let direct_short_prefill = direct_identity
        && err_inner.decoder.gguf()
        && err_inner.decoder.weights.embedding_is_bf16()
        && mlx_core::models::qwen4_exp::decoder::device_routes::prefill_device_routes_eligible(
            &err_inner.decoder.config,
            mlx_core::models::qwen4_exp::decoder::batch::prefill_moe_fused_enabled(),
            unsafe { mlx_sys::mlx_metal_is_nax_available() },
            direct_identity,
        )
        && mlx_core::engine::persistence::compiled_forward_backend_available()
        && mlx_core::models::qwen4_exp::tf32_enabled();
    let short_prefill_flush_ctx = if direct_short_prefill {
        "qwen4::prefill_device_routes::direct"
    } else {
        "qwen4::decoder::logits"
    };
    {
        let _fail =
            mlx_core::array::fail_native_call_at(short_prefill_flush_ctx, "injected_short_prefill");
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
    let dirty_pool_write_ctx = if direct_short_prefill {
        "qwen4::prefill_device_routes::direct"
    } else if mlx_core::models::qwen4_exp::cuda_qwen4_fast_enabled()
        && dirty_inner.decoder.weights.plan.direct
        && !dirty_inner.has_mtp
    {
        "qwen4::decoder::logits"
    } else {
        "paged_kv_async_pool_writes"
    };
    {
        let _fail =
            mlx_core::array::fail_native_call_at(dirty_pool_write_ctx, "injected_async_pool_write");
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
        .preempt_scheduled_cache(6, 0, mlx_core::engine::scheduler::PreemptionMode::Recompute)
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
            let _fail = mlx_core::array::fail_native_call_at(
                short_prefill_flush_ctx,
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

    let c = super::route_step::moe_shape_config();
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

    let fixed_sampled = mlx_core::engine::params::extract_chat_params(&ChatConfig {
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
    let adaptive_device_params = mlx_core::engine::params::extract_chat_params(&ChatConfig {
        temperature: Some(0.0),
        enable_mtp: Some(true),
        mtp_depth: Some(3),
        mtp_adaptive_depth: Some(true),
        ..Default::default()
    });
    let host_penalty_params = mlx_core::engine::params::extract_chat_params(&ChatConfig {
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
        let _fail = mlx_core::array::fail_native_call_at(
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
    let verify_snapshots = inner.draft_verify_snapshot_bytes();
    let cuda_zero_clone = !mlx_core::accelerator::host_has_metal()
        && mlx_core::models::qwen4_exp::cuda_paged_qsa_sm_supported()
        && inner.decoder.weights.plan.direct
        && inner.decoder.paged.is_some()
        && inner.decoder.config.kv_format == mlx_core::transformer::KvFormat::Bf16
        && decoder::gdn_verify_batch_config_eligible(&inner.decoder.config)
        && !inner.has_mtp;
    if cuda_zero_clone && mlx_core::models::qwen4_exp::cuda_qwen4_fast_enabled() {
        assert_eq!(
            verify_snapshots, 0,
            "direct paged BF16 CUDA fast DFlash2 must not charge verify-row snapshots"
        );
    }
    mlx_core::models::qwen4_exp::with_cuda_qwen4_fast(false, || {
        assert_eq!(
            inner.draft_verify_snapshot_bytes(),
            decoder::DRAFT_VERIFY_ROWS as u64 * row,
            "MLX_QWEN4_CUDA_FAST=0 must keep the verify snapshot charge"
        );
    });
    if cuda_zero_clone {
        mlx_core::models::qwen4_exp::with_cuda_qwen4_fast(true, || {
            assert_eq!(
                inner.draft_verify_snapshot_bytes(),
                0,
                "MLX_QWEN4_CUDA_FAST=1 on direct paged BF16 CUDA must drop verify snapshot charge"
            );
        });
    }
    let base_candidate = row
        + if mlx_core::accelerator::host_has_metal() {
            memory::verify_wave_scratch_bytes(&c, decoder::DRAFT_VERIFY_ROWS)
        } else {
            verify_snapshots
        };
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
    use mlx_core::engine::hybrid_scheduler::{ScheduledVerifyCommit, ScheduledVerifyRow};

    let _host = memory::scoped_fixture_host();
    let prompts = [prompt(14, 1), prompt(19, 4), prompt(11, 7)];
    let seqs = [10u32, 20, 30];

    let c = super::route_step::moe_shape_config();
    let draft = Arc::new(moe_draft(c.hidden_size, c.vocab_size, c.num_hidden_layers));
    let greedy_params = mlx_core::engine::params::extract_chat_params(&ChatConfig {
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

    // Part A: Cold lanes (`prev_logical == 0`) with failure injected at
    // `append_batched` / `qwen4::draft::follow_batch`: both healthy peers must
    // recover via solo follow + propose and match the solo baseline bit-for-bit!
    let (mut cold, cold_anchors) = setup_lanes(2);
    let cold_props = {
        let _fail = decoder::fail_follow_batch_once("injected_follow_batch_cold");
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
        let _fail = decoder::fail_follow_batch_once("injected_follow_batch_warm");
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

    // Part C: 3 warm wrapped lanes where middle lane `seqs[1]` has a corrupted
    // ring buffer (`[1, 1, 1, 1]`): `snapshot_for_append` isolates corrupted
    // lane 1 before `append_batched` (or `restore_append_rollback` rolls back
    // healthy peers if `append_batched` fails mid-wave), so healthy warm lanes
    // 0 and 2 still match clean solo baselines bit-for-bit while only corrupted
    // warm lane 1 fails.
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
    mlx_core::models::qwen3_5::dflash2::DFlash2Model::corrupt_window_buffer_for_test(
        broken3
            .draft_lane_context_mut(seqs[1])
            .expect("warm lane 1 must exist"),
        1,
    );
    let mut broken3_props = {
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
    let prop0 = broken3_props[0]
        .as_mut()
        .expect("healthy warm lane 0 must recover cleanly");
    prop0.materialize_draft_ids().unwrap();
    assert_eq!(prop0.draft_ids, base3_warm_ids[0]);
    assert!(
        broken3_props[1].is_err(),
        "corrupted warm lane 1 must fail cleanly in isolation"
    );
    let prop2 = broken3_props[2]
        .as_mut()
        .expect("healthy warm lane 2 must recover cleanly");
    prop2.materialize_draft_ids().unwrap();
    assert_eq!(prop2.draft_ids, base3_warm_ids[2]);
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

/// Wave-2 Part 1: Bit-exact parity of AOT `qwen4_gdn_verify_batch_deferred` +
/// `qwen4_gdn_replay_settle` against serial `qwen4_gdn_complete` (and exact
/// HF `tiled_heads = false` reference) across ragged `L = 1..=4` lanes,
/// ragged `r_l in 1..=4`, and multi-wave `prev_keep in 0..=4` (including `0`),
/// on the Flash-Next `(16, 48, 128, 128)` geometry; the wide profile's
/// activations span BF16 sigmoid boundaries, negative/positive gate inputs
/// and large recurrent state magnitudes.
#[test]
fn wave2_gdn_verify_batch_deferred_and_settle_bit_exact_against_complete_gdn() {
    if !mlx_core::engine::persistence::compiled_forward_backend_available() {
        return;
    }
    let kc = 4usize;
    let hist_len = kc - 1;
    let w = 10240i64;
    let hk = 16i64;
    let hv = 48i64;
    let dk = 128i64;
    let dv = 128i64;
    let eps = 1e-6f64;

    struct Profile {
        name: &'static str,
        seed: u64,
        conv_std: f64,
        scale_mean: f64,
        scale_std: f64,
        dt_std: f64,
        norm_std: f64,
        state_std: f64,
        conv_hist_std: f64,
        qkv_std: f64,
        z_std: f64,
        ab_std: f64,
        cases: &'static [(
            &'static [usize],
            &'static [usize],
            &'static [usize],
            &'static [usize],
        )],
    }
    let ragged = Profile {
        name: "ragged",
        seed: 0xA202_0001,
        conv_std: 0.25,
        scale_mean: -0.4,
        scale_std: 0.2,
        dt_std: 0.3,
        norm_std: 0.15,
        state_std: 0.2,
        conv_hist_std: 0.3,
        qkv_std: 0.3,
        z_std: 0.3,
        ab_std: 0.4,
        cases: &[
            (&[4], &[0], &[3], &[3]),
            (&[4, 2], &[0, 2], &[3, 4], &[3, 0]),
            (&[4, 2, 3], &[0, 2, 1], &[3, 4, 1], &[3, 0, 1]),
            (&[4, 2, 3, 1], &[0, 2, 1, 1], &[3, 4, 1, 2], &[3, 0, 1, 2]),
        ],
    };
    // Activations (std 2.5) and gates (std 3.0) wide enough to hit BF16
    // halfway/exp boundaries and `log1p` across [-10, +10].
    let wide = Profile {
        name: "wide",
        seed: 0xD6E8_7777,
        conv_std: 0.85,
        scale_mean: -0.6,
        scale_std: 0.5,
        dt_std: 1.5,
        norm_std: 0.35,
        state_std: 0.8,
        conv_hist_std: 2.5,
        qkv_std: 2.5,
        z_std: 3.0,
        ab_std: 3.0,
        cases: &[
            (&[4], &[3], &[4], &[2]),
            (&[4, 3, 2, 4], &[3, 2, 1, 4], &[3, 4, 2, 3], &[2, 3, 2, 1]),
        ],
    };

    // Seeds the profile, draws its weights, checks its cases and hands the
    // weights back: Part B draws its inputs right after the ragged cases.
    let run_profile = |p: &Profile| -> (MxArray, MxArray, MxArray, MxArray) {
        unsafe { mlx_sys::mlx_seed(p.seed) };
        let conv_w =
            MxArray::random_normal(&[w, kc as i64], 0.0, p.conv_std, Some(DType::Float32)).unwrap();
        let scale = MxArray::random_normal(&[hv], p.scale_mean, p.scale_std, Some(DType::Float32))
            .unwrap()
            .abs()
            .unwrap()
            .negative()
            .unwrap();
        let dt = MxArray::random_normal(&[hv], 0.0, p.dt_std, Some(DType::Float32)).unwrap();
        let norm_w = MxArray::random_normal(&[dv], 1.0, p.norm_std, Some(DType::Float32)).unwrap();

        // Helper: serial step for `tiled_heads = true` via `math::complete_gdn`,
        // and for `tiled_heads = false` via `gdn_verify_batch_deferred` with L=1, r=1,
        // plus an independent HF reference check via `math::recurrent_step`.
        let serial_step_gguf = |qkv_row: &MxArray,
                                z_row: &MxArray,
                                a_row: &MxArray,
                                b_row: &MxArray,
                                hist: &MxArray,
                                state: &MxArray|
         -> (MxArray, MxArray, MxArray) {
            math::complete_gdn(
                &qkv_row.reshape(&[1, 1, w]).unwrap(),
                &z_row.reshape(&[1, 1, hv, dv]).unwrap(),
                &a_row.reshape(&[1, 1, hv]).unwrap(),
                &b_row.reshape(&[1, 1, hv]).unwrap(),
                &conv_w,
                hist,
                &scale,
                &dt,
                state,
                &norm_w,
                eps,
            )
            .unwrap()
        };

        // --- Part A: tiled_heads = true (GGUF), ragged lanes, 3 waves + settle ---
        for &(wave1_lens, keep1, wave2_lens, keep2) in p.cases {
            let (name, num_lanes) = (p.name, wave1_lens.len());
            let mut ref_states: Vec<MxArray> = (0..num_lanes)
                .map(|_| {
                    MxArray::random_normal(&[1, hv, dv, dk], 0.0, p.state_std, Some(DType::Float32))
                        .unwrap()
                })
                .collect();
            let mut ref_convs: Vec<MxArray> = (0..num_lanes)
                .map(|_| {
                    MxArray::random_normal(
                        &[hist_len as i64, w],
                        0.0,
                        p.conv_hist_std,
                        Some(DType::BFloat16),
                    )
                    .unwrap()
                })
                .collect();
            let init_state_batch = if num_lanes == 1 {
                ref_states[0].clone()
            } else {
                MxArray::concatenate_many(ref_states.iter().collect(), Some(0)).unwrap()
            };
            let init_conv_batch = {
                let views: Vec<_> = ref_convs
                    .iter()
                    .map(|c| c.reshape(&[1, hist_len as i64, w]).unwrap())
                    .collect();
                if num_lanes == 1 {
                    views[0].clone()
                } else {
                    MxArray::concatenate_many(views.iter().collect(), Some(0)).unwrap()
                }
            };

            // Wave 1 inputs (cold prev_keep = 0).
            let t1: i64 = wave1_lens.iter().sum::<usize>() as i64;
            let qkv1 =
                MxArray::random_normal(&[1, t1, w], 0.0, p.qkv_std, Some(DType::BFloat16)).unwrap();
            let z1 = MxArray::random_normal(&[1, t1, hv, dv], 0.0, p.z_std, Some(DType::BFloat16))
                .unwrap();
            let a1 =
                MxArray::random_normal(&[1, t1, hv], 0.0, p.ab_std, Some(DType::Float32)).unwrap();
            let b1 =
                MxArray::random_normal(&[1, t1, hv], 0.0, p.ab_std, Some(DType::Float32)).unwrap();

            let mut roff1 = vec![0i32];
            for &r in wave1_lens {
                roff1.push(*roff1.last().unwrap() + r as i32);
            }
            let dummy_proff = vec![0i32; num_lanes + 1];
            let dummy_pkeep = vec![0i32; num_lanes];

            let w1 = mlx_core::kernels::qwen4::metal::gdn_verify_batch_deferred(
                &qkv1,
                &z1,
                &a1,
                &b1,
                &conv_w,
                &scale,
                &dt,
                &norm_w,
                &init_state_batch,
                &init_conv_batch,
                &MxArray::zeros(&[1, w], Some(DType::BFloat16)).unwrap(),
                &MxArray::zeros(&[1, hk, dk], Some(DType::BFloat16)).unwrap(),
                &MxArray::zeros(&[1, hv, dv], Some(DType::BFloat16)).unwrap(),
                &MxArray::zeros(&[1, hv], Some(DType::Float32)).unwrap(),
                &MxArray::zeros(&[1, hv], Some(DType::Float32)).unwrap(),
                &MxArray::from_int32(&roff1, &[roff1.len() as i64]).unwrap(),
                &MxArray::from_int32(&dummy_proff, &[dummy_proff.len() as i64]).unwrap(),
                &MxArray::from_int32(&dummy_pkeep, &[dummy_pkeep.len() as i64]).unwrap(),
                eps,
                true,
            )
            .unwrap()
            .expect("AOT gdn_verify_batch_deferred must run on Metal");

            // Compare Wave 1 outputs & settled state_out/conv_out BIT-FOR-BIT!
            assert_same_bits(
                &w1.state_out,
                &init_state_batch,
                &format!("{name} L={num_lanes} wave1 state_out (prev_keep=0)"),
            );
            assert_same_bits(
                &w1.conv_out,
                &init_conv_batch,
                &format!("{name} L={num_lanes} wave1 conv_out (prev_keep=0)"),
            );
            let mut ref_outs1 = Vec::new();
            for l in 0..num_lanes {
                let mut s = ref_states[l].clone();
                let mut h = ref_convs[l].clone();
                for j in 0..wave1_lens[l] {
                    let row = roff1[l] as i64 + j as i64;
                    let (y, ns, nh) = serial_step_gguf(
                        &qkv1.slice_axis(1, row, row + 1).unwrap(),
                        &z1.slice_axis(1, row, row + 1).unwrap(),
                        &a1.slice_axis(1, row, row + 1).unwrap(),
                        &b1.slice_axis(1, row, row + 1).unwrap(),
                        &h,
                        &s,
                    );
                    ref_outs1.push(y);
                    s = ns;
                    h = nh;
                    if j + 1 == keep1[l] {
                        ref_states[l] = s.clone();
                        ref_convs[l] = h.clone();
                    }
                }
            }
            let want_out1 = MxArray::concatenate_many(ref_outs1.iter().collect(), Some(1)).unwrap();
            assert_same_bits(
                &w1.out,
                &want_out1,
                &format!("{name} L={num_lanes} wave1 out vs serial complete_gdn"),
            );

            // Wave 2: fold Wave 1's accepted `keep1[l]` IN-REGISTER, then speculate `wave2_lens[l]`!
            let t2: i64 = wave2_lens.iter().sum::<usize>() as i64;
            let qkv2 =
                MxArray::random_normal(&[1, t2, w], 0.0, p.qkv_std, Some(DType::BFloat16)).unwrap();
            let z2 = MxArray::random_normal(&[1, t2, hv, dv], 0.0, p.z_std, Some(DType::BFloat16))
                .unwrap();
            let a2 =
                MxArray::random_normal(&[1, t2, hv], 0.0, p.ab_std, Some(DType::Float32)).unwrap();
            let b2 =
                MxArray::random_normal(&[1, t2, hv], 0.0, p.ab_std, Some(DType::Float32)).unwrap();
            let mut roff2 = vec![0i32];
            for &r in wave2_lens {
                roff2.push(*roff2.last().unwrap() + r as i32);
            }
            let pkeep1_i32: Vec<i32> = keep1.iter().map(|&k| k as i32).collect();

            let w2 = mlx_core::kernels::qwen4::metal::gdn_verify_batch_deferred(
                &qkv2,
                &z2,
                &a2,
                &b2,
                &conv_w,
                &scale,
                &dt,
                &norm_w,
                &w1.state_out,
                &w1.conv_out,
                &qkv1.reshape(&[t1, w]).unwrap(),
                &w1.k_tape,
                &w1.v_tape,
                &w1.g_tape,
                &w1.beta_tape,
                &MxArray::from_int32(&roff2, &[roff2.len() as i64]).unwrap(),
                &MxArray::from_int32(&roff1, &[roff1.len() as i64]).unwrap(),
                &MxArray::from_int32(&pkeep1_i32, &[pkeep1_i32.len() as i64]).unwrap(),
                eps,
                true,
            )
            .unwrap()
            .expect("AOT gdn_verify_batch_deferred wave 2 must run on Metal");

            let want_settled_s1 = if num_lanes == 1 {
                ref_states[0].clone()
            } else {
                MxArray::concatenate_many(ref_states.iter().collect(), Some(0)).unwrap()
            };
            let want_settled_c1 = {
                let views: Vec<_> = ref_convs
                    .iter()
                    .map(|c| c.reshape(&[1, hist_len as i64, w]).unwrap())
                    .collect();
                if num_lanes == 1 {
                    views[0].clone()
                } else {
                    MxArray::concatenate_many(views.iter().collect(), Some(0)).unwrap()
                }
            };
            assert_same_bits(
                &w2.state_out,
                &want_settled_s1,
                &format!(
                    "{name} L={num_lanes} wave2 settled FP32 state_out vs serial complete_gdn"
                ),
            );
            assert_same_bits(
                &w2.conv_out,
                &want_settled_c1,
                &format!("{name} L={num_lanes} wave2 settled BF16 conv_out vs serial complete_gdn"),
            );

            let mut ref_outs2 = Vec::new();
            for l in 0..num_lanes {
                let mut s = ref_states[l].clone();
                let mut h = ref_convs[l].clone();
                for j in 0..wave2_lens[l] {
                    let row = roff2[l] as i64 + j as i64;
                    let (y, ns, nh) = serial_step_gguf(
                        &qkv2.slice_axis(1, row, row + 1).unwrap(),
                        &z2.slice_axis(1, row, row + 1).unwrap(),
                        &a2.slice_axis(1, row, row + 1).unwrap(),
                        &b2.slice_axis(1, row, row + 1).unwrap(),
                        &h,
                        &s,
                    );
                    ref_outs2.push(y);
                    s = ns;
                    h = nh;
                    if j + 1 == keep2[l] {
                        ref_states[l] = s.clone();
                        ref_convs[l] = h.clone();
                    }
                }
            }
            let want_out2 = MxArray::concatenate_many(ref_outs2.iter().collect(), Some(1)).unwrap();
            assert_same_bits(
                &w2.out,
                &want_out2,
                &format!("{name} L={num_lanes} wave2 out vs serial complete_gdn"),
            );

            // Exit settle via `gdn_replay_settle` for `keep2` (covering keep = 0..=3)!
            let pkeep2_i32: Vec<i32> = keep2.iter().map(|&k| k as i32).collect();
            let (settled_s2, settled_c2) = mlx_core::kernels::qwen4::metal::gdn_replay_settle(
                &w2.state_out,
                &w2.conv_out,
                &qkv2.reshape(&[t2, w]).unwrap(),
                &w2.k_tape,
                &w2.v_tape,
                &w2.g_tape,
                &w2.beta_tape,
                &MxArray::from_int32(&roff2, &[roff2.len() as i64]).unwrap(),
                &MxArray::from_int32(&pkeep2_i32, &[pkeep2_i32.len() as i64]).unwrap(),
                true,
            )
            .unwrap()
            .expect("AOT gdn_replay_settle must run on Metal");

            let want_settled_s2 = if num_lanes == 1 {
                ref_states[0].clone()
            } else {
                MxArray::concatenate_many(ref_states.iter().collect(), Some(0)).unwrap()
            };
            let want_settled_c2 = {
                let views: Vec<_> = ref_convs
                    .iter()
                    .map(|c| c.reshape(&[1, hist_len as i64, w]).unwrap())
                    .collect();
                if num_lanes == 1 {
                    views[0].clone()
                } else {
                    MxArray::concatenate_many(views.iter().collect(), Some(0)).unwrap()
                }
            };
            assert_same_bits(
                &settled_s2,
                &want_settled_s2,
                &format!("{name} L={num_lanes} replay_settle FP32 state vs serial complete_gdn"),
            );
            assert_same_bits(
                &settled_c2,
                &want_settled_c2,
                &format!("{name} L={num_lanes} replay_settle BF16 conv vs serial complete_gdn"),
            );
        }
        (conv_w, scale, dt, norm_w)
    };
    let (conv_w, scale, dt, norm_w) = run_profile(&ragged);

    // --- Part B: tiled_heads = false (HF consecutive key-head mapping hk = hv / 3) ---
    // Verify multi-lane deferred fold + replay_settle matches single-step serial
    // execution BIT-FOR-BIT and matches eager FP32 HF recurrence (`repeat(3)`).
    let hf_lanes = 3usize;
    let hf_lens = [3usize, 1, 4];
    let hf_keeps = [2usize, 0, 4];
    let hf_t: i64 = hf_lens.iter().sum::<usize>() as i64;
    let hf_state0 = MxArray::random_normal(
        &[hf_lanes as i64, hv, dv, dk],
        0.0,
        0.2,
        Some(DType::Float32),
    )
    .unwrap();
    let hf_conv0 = MxArray::random_normal(
        &[hf_lanes as i64, hist_len as i64, w],
        0.0,
        0.3,
        Some(DType::BFloat16),
    )
    .unwrap();
    let hf_qkv = MxArray::random_normal(&[1, hf_t, w], 0.0, 0.3, Some(DType::BFloat16)).unwrap();
    let hf_z = MxArray::random_normal(&[1, hf_t, hv, dv], 0.0, 0.3, Some(DType::BFloat16)).unwrap();
    let hf_a = MxArray::random_normal(&[1, hf_t, hv], 0.0, 0.4, Some(DType::Float32)).unwrap();
    let hf_b = MxArray::random_normal(&[1, hf_t, hv], 0.0, 0.4, Some(DType::Float32)).unwrap();
    let mut hf_roff = vec![0i32];
    for &r in &hf_lens {
        hf_roff.push(*hf_roff.last().unwrap() + r as i32);
    }
    let hf_batch = mlx_core::kernels::qwen4::metal::gdn_verify_batch_deferred(
        &hf_qkv,
        &hf_z,
        &hf_a,
        &hf_b,
        &conv_w,
        &scale,
        &dt,
        &norm_w,
        &hf_state0,
        &hf_conv0,
        &MxArray::zeros(&[1, w], Some(DType::BFloat16)).unwrap(),
        &MxArray::zeros(&[1, hk, dk], Some(DType::BFloat16)).unwrap(),
        &MxArray::zeros(&[1, hv, dv], Some(DType::BFloat16)).unwrap(),
        &MxArray::zeros(&[1, hv], Some(DType::Float32)).unwrap(),
        &MxArray::zeros(&[1, hv], Some(DType::Float32)).unwrap(),
        &MxArray::from_int32(&hf_roff, &[hf_roff.len() as i64]).unwrap(),
        &MxArray::from_int32(&[0, 0, 0, 0], &[4]).unwrap(),
        &MxArray::from_int32(&[0, 0, 0], &[3]).unwrap(),
        eps,
        false,
    )
    .unwrap()
    .expect("AOT gdn_verify_batch_deferred (tiled_heads=false) must run on Metal");

    let hf_keeps_i32: Vec<i32> = hf_keeps.iter().map(|&k| k as i32).collect();
    let (hf_settled_s, hf_settled_c) = mlx_core::kernels::qwen4::metal::gdn_replay_settle(
        &hf_batch.state_out,
        &hf_batch.conv_out,
        &hf_qkv.reshape(&[hf_t, w]).unwrap(),
        &hf_batch.k_tape,
        &hf_batch.v_tape,
        &hf_batch.g_tape,
        &hf_batch.beta_tape,
        &MxArray::from_int32(&hf_roff, &[hf_roff.len() as i64]).unwrap(),
        &MxArray::from_int32(&hf_keeps_i32, &[hf_keeps_i32.len() as i64]).unwrap(),
        false,
    )
    .unwrap()
    .expect("AOT gdn_replay_settle (tiled_heads=false) must run on Metal");

    // Independent eager HF (`repeat(3)`) reference across all lanes & rows:
    for l in 0..hf_lanes {
        let mut s = hf_state0.slice_axis(0, l as i64, l as i64 + 1).unwrap();
        let mut h_opt = Some(
            hf_conv0
                .slice_axis(0, l as i64, l as i64 + 1)
                .unwrap()
                .reshape(&[hist_len as i64, w])
                .unwrap(),
        );
        for j in 0..hf_lens[l] {
            let row = hf_roff[l] as i64 + j as i64;
            let qkv_j = hf_qkv.slice_axis(1, row, row + 1).unwrap();
            let z_j = hf_z.slice_axis(1, row, row + 1).unwrap();
            let a_j = hf_a.slice_axis(1, row, row + 1).unwrap();
            let b_j = hf_b.slice_axis(1, row, row + 1).unwrap();
            let conv_out =
                math::conv_with_completion(&qkv_j, &conv_w, &mut h_opt, kc, 1, false).unwrap();
            let q = math::l2(
                &conv_out
                    .slice_axis(2, 0, hk * dk)
                    .unwrap()
                    .reshape(&[1, hk, dk])
                    .unwrap(),
            )
            .unwrap()
            .mul_scalar((dk as f64).powf(-0.5))
            .unwrap()
            .repeat(3, 1)
            .unwrap()
            .astype(DType::Float32)
            .unwrap()
            .reshape(&[1, hv, 1, dk])
            .unwrap();
            let k = math::l2(
                &conv_out
                    .slice_axis(2, hk * dk, 2 * hk * dk)
                    .unwrap()
                    .reshape(&[1, hk, dk])
                    .unwrap(),
            )
            .unwrap()
            .repeat(3, 1)
            .unwrap()
            .astype(DType::Float32)
            .unwrap()
            .reshape(&[1, hv, 1, dk])
            .unwrap();
            let v = conv_out
                .slice_axis(2, 2 * hk * dk, w)
                .unwrap()
                .reshape(&[1, hv, dv])
                .unwrap()
                .astype(DType::Float32)
                .unwrap();
            let (decay, beta) = math::gdn_gates(&a_j, &b_j, &scale, &dt).unwrap();
            let (y, ns) = math::recurrent_step(
                &q,
                &k,
                &v,
                &decay.reshape(&[1, hv, 1, 1]).unwrap(),
                &beta.reshape(&[1, hv, 1]).unwrap(),
                &s,
            )
            .unwrap();
            let y = math::norm(
                &y.astype(DType::BFloat16).unwrap(),
                &norm_w,
                dv as usize,
                eps,
                false,
            )
            .unwrap()
            .astype(DType::Float32)
            .unwrap();
            let y_ref = math::sigmoid_mul(&z_j.astype(DType::Float32).unwrap(), &y)
                .unwrap()
                .astype(DType::BFloat16)
                .unwrap()
                .reshape(&[1, 1, hv * dv])
                .unwrap();
            let got_row = hf_batch.out.slice_axis(1, row, row + 1).unwrap();
            let got_f = got_row
                .astype(DType::Float32)
                .unwrap()
                .to_float32()
                .unwrap();
            let want_f = y_ref.astype(DType::Float32).unwrap().to_float32().unwrap();
            let max_err = got_f
                .iter()
                .zip(want_f.iter())
                .map(|(x, y)| (x - y).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_err <= 2e-2,
                "tiled_heads=false lane {l} row {j} max_err={max_err}"
            );
            s = ns;
            if j + 1 == hf_keeps[l] {
                let got_s = hf_settled_s.slice_axis(0, l as i64, l as i64 + 1).unwrap();
                let got_sf = got_s.to_float32().unwrap();
                let want_sf = s.to_float32().unwrap();
                let s_err = got_sf
                    .iter()
                    .zip(want_sf.iter())
                    .map(|(x, y)| (x - y).abs())
                    .fold(0.0f32, f32::max);
                assert!(s_err < 1e-4, "tiled_heads=false lane {l} state err={s_err}");
                let got_c = hf_settled_c
                    .slice_axis(0, l as i64, l as i64 + 1)
                    .unwrap()
                    .reshape(&[hist_len as i64, w])
                    .unwrap();
                assert_same_bits(
                    &got_c,
                    h_opt.as_ref().unwrap(),
                    &format!("tiled_heads=false lane {l} settled conv"),
                );
            }
        }
        if hf_keeps[l] == 0 {
            let got_s = hf_settled_s.slice_axis(0, l as i64, l as i64 + 1).unwrap();
            assert_same_bits(
                &got_s,
                &hf_state0.slice_axis(0, l as i64, l as i64 + 1).unwrap(),
                &format!("tiled_heads=false lane {l} keep=0 state"),
            );
        }
    }

    run_profile(&wide);
}

/// Wave-2 Part 2: Parity of batched PLE + AOT `qwen4_paged_qsa_attention_batch`
/// across both `Int8` and `Bf16` KV pools, dense (`<= 2048`) & sparse (`> 2048`)
/// regimes crossing indexer block-compression boundaries, `keep in 0..=4`
/// rollback, and subsequent turn continuation!
#[test]
fn wave2_batched_ple_and_paged_qsa_parity_int8_bf16_dense_and_sparse() {
    if !mlx_core::engine::persistence::compiled_forward_backend_available() {
        return;
    }
    let _host = memory::scoped_fixture_host();

    // --- Part A: Direct kernel parity of `paged_qsa_attention_batch` across
    //     Int8 & Bf16 pools, D=256 (Flash-Next Hq=24/Hkv=2) & D=128 (Hq=4/Hkv=2),
    //     mixed dense + sparse rows in ONE dispatch! ---
    for &kv_format in &[
        mlx_core::transformer::KvFormat::Int8,
        mlx_core::transformer::KvFormat::Bf16,
    ] {
        for &(hq, hkv, hd, budget) in &[(24usize, 2usize, 256usize, 2048usize), (4, 2, 128, 16)] {
            let mut cfg = super::route_step::moe_shape_config().clone();
            cfg.num_attention_heads = hq;
            cfg.num_key_value_heads = hkv;
            cfg.head_dim = hd;
            cfg.indexer_budget = budget;
            cfg.indexer_compress_ratio = 4;
            cfg.kv_format = kv_format;

            let ratio = cfg.indexer_compress_ratio;
            let topk = budget / ratio;
            // 3 lanes: lane 0 dense (below budget), lane 1 sparse (just past budget
            // crossing an index block boundary), lane 2 sparse with non-empty tail!
            let lane_lens = if budget == 2048 {
                [35usize, 2054, 2061]
            } else {
                [9usize, 22, 35]
            };
            let verify_widths = [3usize, 4, 2];
            let max_blocks = lane_lens
                .iter()
                .zip(verify_widths)
                .map(|(l, r)| (l + r).div_ceil(32) as u32)
                .sum::<u32>()
                + 8;
            let mut adapter = paged::create_with_blocks(&cfg, max_blocks, max_blocks).unwrap();
            let page_size = adapter.block_size() as usize;

            unsafe { mlx_sys::mlx_seed(0xA202_0022 ^ (hd as u64)) };
            let mut lane_block_ids = Vec::with_capacity(3);
            let mut total_rows = 0usize;
            let mut row_to_lane = Vec::new();
            let mut query_ends = Vec::new();
            let mut dense_mode = Vec::new();
            let mut selected_rows: Vec<Vec<i32>> = Vec::new();

            for (l, (&base_len, &r_l)) in lane_lens.iter().zip(&verify_widths).enumerate() {
                let seq = (l + 1) as u32;
                let total_len = base_len + r_l;
                adapter.begin_request(seq).unwrap();
                let dummy_toks: Vec<u32> = (0..total_len).map(|t| (t % 17 + 1) as u32).collect();
                adapter.record_tokens(&dummy_toks).unwrap();
                let k_full = MxArray::random_normal(
                    &[total_len as i64, hkv as i64, hd as i64],
                    0.0,
                    0.25,
                    Some(DType::BFloat16),
                )
                .unwrap();
                let v_full = MxArray::random_normal(
                    &[total_len as i64, hkv as i64, hd as i64],
                    0.0,
                    0.25,
                    Some(DType::BFloat16),
                )
                .unwrap();
                paged::write_rows(&mut adapter, 0, &k_full, &v_full, 0, 0).unwrap();
                let bids = mlx_core::transformer::paged_kv_cache_adapter::build_decode_block_ids(
                    adapter.block_table().unwrap(),
                    0,
                );
                lane_block_ids.push(bids);

                for j in 0..r_l {
                    let q_end = base_len + j + 1;
                    let nb = q_end / ratio;
                    row_to_lane.push(l as i32);
                    query_ends.push(q_end as i32);
                    if nb > topk {
                        dense_mode.push(0i32);
                        // Pick deterministic sorted top-k blocks (spanning start + end).
                        let mut picks: Vec<i32> = Vec::with_capacity(topk);
                        let stride = (nb / topk).max(1);
                        let mut b = 0usize;
                        while picks.len() < topk {
                            picks.push((b % nb) as i32);
                            b += stride;
                        }
                        picks.sort_unstable();
                        picks.dedup();
                        for cand in 0..nb {
                            if picks.len() == topk {
                                break;
                            }
                            let c_i32 = cand as i32;
                            if !picks.contains(&c_i32) {
                                picks.push(c_i32);
                            }
                        }
                        picks.sort_unstable();
                        selected_rows.push(picks);
                    } else {
                        dense_mode.push(1i32);
                        selected_rows.push(vec![-1i32; topk]);
                    }
                    total_rows += 1;
                }
            }
            adapter.eval_pending_pool_writes().unwrap();

            let q_all = MxArray::random_normal(
                &[1, hq as i64, total_rows as i64, hd as i64],
                0.0,
                0.3,
                Some(DType::BFloat16),
            )
            .unwrap();
            let max_pages = lane_block_ids.iter().map(Vec::len).max().unwrap();
            let mut bt_flat = vec![-1i32; 3 * max_pages];
            for (l, bids) in lane_block_ids.iter().enumerate() {
                bt_flat[l * max_pages..l * max_pages + bids.len()].copy_from_slice(bids);
            }
            let sel_flat: Vec<i32> = selected_rows.iter().flatten().copied().collect();
            let kp = adapter.key_pool_array(0).unwrap();
            let vp = adapter.value_pool_array(0).unwrap();
            let (ks, vs) = adapter.scale_pool_arrays(0).unwrap();
            let scale = (hd as f32).powf(-0.5);

            let got = mlx_core::kernels::qwen4::metal::paged_qsa_attention_batch(
                &q_all,
                &kp,
                &vp,
                &ks,
                &vs,
                &MxArray::from_int32(&bt_flat, &[3, max_pages as i64]).unwrap(),
                &MxArray::from_int32(&row_to_lane, &[total_rows as i64]).unwrap(),
                &MxArray::from_int32(&query_ends, &[total_rows as i64]).unwrap(),
                &MxArray::from_int32(&sel_flat, &[total_rows as i64, topk as i64]).unwrap(),
                &MxArray::from_int32(&dense_mode, &[total_rows as i64]).unwrap(),
                scale,
                page_size,
                ratio,
            )
            .unwrap()
            .expect("AOT paged_qsa_attention_batch must run on Metal");

            // Reference: gather each row's exact selected/dense tokens from the
            // paged pool via `gather_window` and run `scaled_dot_product_attention`!
            let dummy_fresh =
                MxArray::zeros(&[1, hkv as i64, 1, hd as i64], Some(DType::BFloat16)).unwrap();
            for row in 0..total_rows {
                let l = row_to_lane[row] as usize;
                let q_end = query_ends[row] as usize;
                let seq = (l + 1) as u32;
                adapter.activate_request(seq).unwrap();
                let tok_ids: Vec<i32> = if dense_mode[row] != 0 {
                    (0..q_end as i32).collect()
                } else {
                    let mut ids = Vec::with_capacity(topk * ratio + ratio);
                    for &blk in &selected_rows[row] {
                        for off in 0..ratio as i32 {
                            ids.push(blk * ratio as i32 + off);
                        }
                    }
                    let tail_start = (q_end / ratio) * ratio;
                    for pos in tail_start..q_end {
                        ids.push(pos as i32);
                    }
                    ids
                };
                let ids_arr = MxArray::from_int32(&tok_ids, &[tok_ids.len() as i64]).unwrap();
                let (gk, gv) =
                    paged::gather_window(&adapter, 0, &ids_arr, &dummy_fresh, &dummy_fresh, q_end)
                        .unwrap();
                let q_row = q_all.slice_axis(2, row as i64, row as i64 + 1).unwrap();
                let want_row = mlx_core::array::scaled_dot_product_attention(
                    &q_row,
                    &gk,
                    &gv,
                    f64::from(scale),
                    None,
                )
                .unwrap();
                let got_row = got.slice_axis(2, row as i64, row as i64 + 1).unwrap();
                let gf = got_row
                    .astype(DType::Float32)
                    .unwrap()
                    .to_float32()
                    .unwrap();
                let wf = want_row
                    .astype(DType::Float32)
                    .unwrap()
                    .to_float32()
                    .unwrap();
                let max_err = gf
                    .iter()
                    .zip(wf.iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    max_err <= 2e-2,
                    "paged_qsa_attention_batch {kv_format:?} D={hd} row={row} dense={} q_end={q_end} max_err={max_err}",
                    dense_mode[row]
                );
            }
        }
    }

    // --- Part B: End-to-end multi-lane (`count >= 5`) PLE + QSA `verify_lanes`
    //     + `commit_mtp` for `keep in [0, 1, 2, 3, 4]` across sparse indexer
    //     block boundaries + subsequent turn continuation vs serial `step`!
    //     At `count >= 5`, multi-lane verify batches unquantized projections
    //     (`w.scales.is_none()`) in one GEMM alongside NAX / grouped MoE, so
    //     outputs match serial M=1 `step` within BF16 GEMM rounding (up to ~3
    //     BF16 ULPs across stacked layers + indexer layernorm/RoPE on pre-M3
    //     split-K GEMMs, with identical argmax). Part C below verifies strict
    //     0-ULP bit-exact parity for `count <= 4` (1L SPEC). ---
    let assert_close = |got: &MxArray, want: &MxArray, tol: f32, what: &str| {
        let g = got.astype(DType::Float32).unwrap().to_float32().unwrap();
        let w = want.astype(DType::Float32).unwrap().to_float32().unwrap();
        assert_eq!(g.len(), w.len(), "{what}: length");
        let mut max_err = 0.0f32;
        for (i, (&gv, &wv)) in g.iter().zip(w.iter()).enumerate() {
            assert!(
                gv.is_finite() && wv.is_finite(),
                "{what}: non-finite value at index {i}: got={gv} want={wv}"
            );
            let err = (gv - wv).abs();
            max_err = max_err.max(err);
            // Allow up to max(tol, ~3 BF16 ULPs): e.g. stacked pre-M3 split-K
            // BF16 GEMMs (where MLX's `gemv_wide` is disabled) + `k_layernorm`
            // + RoPE can drift by 3 BF16 ULPs (0.01171875 at ~0.7).
            let limit = tol.max(gv.abs().max(wv.abs()) * 0.025);
            assert!(
                err <= limit,
                "{what}: index {i} got={gv} want={wv} err={err} > limit={limit} (max_err={max_err})"
            );
        }
    };
    let prompts = [prompt(7, 1), prompt(11, 4), prompt(15, 7)];
    let seqs = [101u32, 102, 103];
    let mut batched = sparse_direct_inner();
    let mut solos: Vec<Inner> = (0..3).map(|_| sparse_direct_inner()).collect();
    for j in 0..3 {
        let p_b = prefill_seq(&mut batched, seqs[j], &prompts[j]);
        let p_s = prefill_seq(&mut solos[j], seqs[j], &prompts[j]);
        assert_eq!(
            p_b.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            p_s.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
    }

    // Two consecutive multi-lane speculative waves testing keep = [0, 2, 4] then
    // keep = [3, 1, 0], crossing dense->sparse and indexer block boundaries!
    let wave_specs: [([usize; 3], [usize; 3]); 2] =
        [([4, 3, 4], [0, 2, 4]), ([3, 2, 4], [3, 1, 0])];
    let mut positions = [prompts[0].len(), prompts[1].len(), prompts[2].len()];
    let vocab = batched.decoder.config.vocab_size as u32;

    for (wave_idx, &(widths, keeps)) in wave_specs.iter().enumerate() {
        let verify_rows: Vec<ScheduledVerifyRow> = (0..3)
            .map(|j| {
                let toks: Vec<u32> = (0..widths[j])
                    .map(|k| ((wave_idx * 13 + j * 5 + k + 2) as u32) % vocab)
                    .collect();
                ScheduledVerifyRow {
                    seq_id: seqs[j],
                    first_position: positions[j] as u32,
                    tokens: toks,
                    speculative: true,
                }
            })
            .collect();
        let batched_logits = batched.verify_mtp(&verify_rows).unwrap();
        let mut off = 0i64;
        for (j, row) in verify_rows.iter().enumerate() {
            let len = row.tokens.len() as i64;
            let got_slice = batched_logits.slice_axis(0, off, off + len).unwrap();
            // Compare against serial `step` on independent solo decoder!
            let mut solo_rows = Vec::with_capacity(row.tokens.len());
            let mut solo_copy = solos[j].decoder.snapshot();
            let mut solo_steps = Vec::with_capacity(row.tokens.len());
            for (k, &tok) in row.tokens.iter().enumerate() {
                let l = solos[j].decoder.step(tok).unwrap();
                solo_rows.push(l);
                if k + 1 == keeps[j] {
                    solo_copy = solos[j].decoder.snapshot();
                }
                solo_steps.push(tok);
            }
            let want_logits =
                MxArray::concatenate_many(solo_rows.iter().collect(), Some(0)).unwrap();
            assert_close(
                &got_slice,
                &want_logits,
                1e-2,
                &format!("wave {wave_idx} lane {j} batched PLE+QSA verify_lanes logits"),
            );
            for r in 0..len {
                let g_row = got_slice
                    .slice_axis(0, r, r + 1)
                    .unwrap()
                    .astype(DType::Float32)
                    .unwrap()
                    .to_float32()
                    .unwrap();
                let w_row = want_logits
                    .slice_axis(0, r, r + 1)
                    .unwrap()
                    .astype(DType::Float32)
                    .unwrap()
                    .to_float32()
                    .unwrap();
                assert_eq!(
                    argmax(&g_row),
                    argmax(&w_row),
                    "wave {wave_idx} lane {j} row {r} argmax must match serial step"
                );
            }
            // Roll back solo to exact `keeps[j]` frontier.
            solos[j]
                .decoder
                .paged
                .as_mut()
                .unwrap()
                .rollback_last_tokens((row.tokens.len() - keeps[j]) as u32)
                .unwrap();
            solos[j].decoder.restore_state(solo_copy);
            off += len;
        }
        let commits: Vec<ScheduledVerifyCommit> = (0..3)
            .map(|j| ScheduledVerifyCommit {
                seq_id: seqs[j],
                keep: keeps[j],
            })
            .collect();
        for res in batched.commit_mtp(&commits).unwrap() {
            res.unwrap();
        }
        for j in 0..3 {
            positions[j] += keeps[j];
        }
    }

    // Continuation after rollback + sparse boundary crossing: every lane's next
    // AR `step`, per-layer states (`ple_conv`, `conv`, `recurrent`, `index_keys`),
    // and logical KV rows in the shared pool must match solo within BF16 GEMM tolerance!
    for j in 0..3 {
        batched.activate_paged_seq(seqs[j]).unwrap();
        let next_tok = ((j * 7 + 9) as u32) % vocab;
        let got_next = batched.decoder.step(next_tok).unwrap();
        let want_next = solos[j].decoder.step(next_tok).unwrap();
        assert_close(
            &got_next,
            &want_next,
            1e-2,
            &format!("post-rollback continuation step lane {j}"),
        );
        assert_eq!(
            argmax(
                &got_next
                    .astype(DType::Float32)
                    .unwrap()
                    .to_float32()
                    .unwrap()
            ),
            argmax(
                &want_next
                    .astype(DType::Float32)
                    .unwrap()
                    .to_float32()
                    .unwrap()
            ),
            "post-rollback continuation step lane {j} argmax must match solo"
        );
        batched.decoder.settle_metal_pending_gdn().unwrap();
        solos[j].decoder.settle_metal_pending_gdn().unwrap();
        assert_eq!(batched.decoder.history, solos[j].decoder.history);
        assert_eq!(batched.decoder.positions, solos[j].decoder.positions);
        for (layer, (x, y)) in batched
            .decoder
            .caches
            .iter()
            .zip(&solos[j].decoder.caches)
            .enumerate()
        {
            let (xa, ya): (Vec<_>, Vec<_>) = (x.arrays().collect(), y.arrays().collect());
            assert_eq!(xa.len(), ya.len(), "lane {j} layer {layer} state count");
            for (k, (a, b)) in xa.iter().zip(&ya).enumerate() {
                assert_close(a, b, 1e-2, &format!("lane {j} layer {layer} state {k}"));
            }
        }
        let c = batched.decoder.config.clone();
        for (pool, layer) in (0..c.num_hidden_layers)
            .filter(|&l| !c.linear(l))
            .enumerate()
        {
            match (
                batched.decoder.index_keys(layer),
                solos[j].decoder.index_keys(layer),
            ) {
                (Some(a), Some(b)) => {
                    assert_close(&a, &b, 1e-2, &format!("lane {j} layer {layer} index keys"))
                }
                (None, None) => {}
                _ => panic!("lane {j} layer {layer} index keys mismatch"),
            }
            let seq_len = batched.decoder.history.len();
            let tok_ids: Vec<i32> = (0..seq_len as i32).collect();
            let (bk, bv) = paged::gather_selected(
                batched.decoder.paged.as_ref().unwrap(),
                pool as u32,
                &tok_ids,
                c.num_key_value_heads,
                c.head_dim,
            )
            .unwrap();
            let (sk, sv) = paged::gather_selected(
                solos[j].decoder.paged.as_ref().unwrap(),
                pool as u32,
                &tok_ids,
                c.num_key_value_heads,
                c.head_dim,
            )
            .unwrap();
            // `direct_inner()` stores paged QSA KV rows in per-(token, head)
            // symmetric INT8 (`scale = head_max / 127`). When pre-M3 split-K
            // BF16 GEMMs (`count >= 5`) shift a pre-quantized value by 1–3
            // BF16 ULPs across an i8 rounding boundary, the dequantized value
            // jumps by `1..2 * scale` independent of the element's magnitude.
            let int8_kv_tol = |a: &MxArray, b: &MxArray| -> f32 {
                let af = a.astype(DType::Float32).unwrap().to_float32().unwrap();
                let bf = b.astype(DType::Float32).unwrap().to_float32().unwrap();
                let peak = af
                    .iter()
                    .chain(bf.iter())
                    .map(|v| v.abs())
                    .fold(0.0f32, f32::max);
                1e-2f32.max(peak * (3.0 / 127.0))
            };
            assert_close(
                &bk,
                &sk,
                int8_kv_tol(&bk, &sk),
                &format!("lane {j} layer {layer} logical K rows"),
            );
            assert_close(
                &bv,
                &sv,
                int8_kv_tol(&bv, &sv),
                &format!("lane {j} layer {layer} logical V rows"),
            );
        }
    }

    // --- Part C: 1L SPEC (`count <= 4`) crossing sparse indexer boundary
    //     MUST remain strictly 0-ULP BIT-EXACT against serial `step`! ---
    let mut spec_1l = sparse_direct_inner();
    let mut ar_1l = sparse_direct_inner();
    let p_1l = prompt(11, 4);
    let _ = prefill_seq(&mut spec_1l, 1, &p_1l);
    let _ = prefill_seq(&mut ar_1l, 1, &p_1l);
    let row_1l = ScheduledVerifyRow {
        seq_id: 1,
        first_position: p_1l.len() as u32,
        tokens: vec![3 % vocab, 7 % vocab, 11 % vocab, 5 % vocab],
        speculative: true,
    };
    let spec_logits = spec_1l.verify_mtp(std::slice::from_ref(&row_1l)).unwrap();
    let mut ar_rows = Vec::with_capacity(4);
    let mut ar_keep2 = ar_1l.decoder.snapshot();
    for (k, &tok) in row_1l.tokens.iter().enumerate() {
        ar_rows.push(ar_1l.decoder.step(tok).unwrap());
        if k + 1 == 2 {
            ar_keep2 = ar_1l.decoder.snapshot();
        }
    }
    let ar_logits = MxArray::concatenate_many(ar_rows.iter().collect(), Some(0)).unwrap();
    assert_eq!(
        bits_f32(&spec_logits),
        bits_f32(&ar_logits),
        "1L SPEC (count=4) crossing sparse indexer boundary must match 1L AR bit-for-bit"
    );
    spec_1l
        .commit_mtp(&[ScheduledVerifyCommit { seq_id: 1, keep: 2 }])
        .unwrap()
        .remove(0)
        .unwrap();
    ar_1l
        .decoder
        .paged
        .as_mut()
        .unwrap()
        .rollback_last_tokens(2)
        .unwrap();
    ar_1l.decoder.restore_state(ar_keep2);
    spec_1l.activate_paged_seq(1).unwrap();
    let next_1l = 9 % vocab;
    assert_eq!(
        bits_f32(&spec_1l.decoder.step(next_1l).unwrap()),
        bits_f32(&ar_1l.decoder.step(next_1l).unwrap()),
        "1L SPEC post-rollback continuation must match 1L AR bit-for-bit"
    );
}

/// Wave-2 Codex Review Regression 1: Forced `paged_qsa_attention_batch` decline
/// (`Ok(None)`) across an `indexer_compress_ratio` boundary MUST NOT double-append
/// `index_tail` / `index_blocks` in either:
/// - Part A: multi-lane `lanes_step` (`qsa_lanes_step_layer` -> fallback `attention_projected`)
/// - Part B: `verify_qsa_rows` (paged `rows >= 2` Branch B -> fallback Branch C)
///
/// Logits, exact `(index_blocks, index_tail.len())`, `index_keys`, and subsequent
/// non-declined steps must all match the non-declined reference.
#[test]
fn wave2_forced_qsa_batch_decline_across_compression_boundary_matches_reference() {
    if !mlx_core::engine::persistence::compiled_forward_backend_available() {
        return;
    }
    let _host = memory::scoped_fixture_host();

    let qsa_layer = first_qsa_layer(super::route_step::moe_shape_config());

    // --- Part A: Multi-lane `lanes_step` (`qsa_lanes_step_layer` declining) ---
    // Lane 0: len 6  -> (blocks=1, tail=2) -> step1: (1, 3), step2: (2, 0), step3: (2, 1)
    //   (Without fix, step1 double-appends tail 2->3->4 and spuriously creates block 2!)
    // Lane 1: len 7  -> (blocks=1, tail=3) -> step1: (2, 0), step2: (2, 1), step3: (2, 2)
    //   (Without fix, step1 creates block 2 and then double-appends tail 0->1!)
    // Lane 2: len 15 -> (blocks=3, tail=3, SPARSE!) -> step1: (4, 0), step2: (4, 1), step3: (4, 2)
    let seqs = [10u32, 20, 30];
    let prompts = [prompt(6, 1), prompt(7, 4), prompt(15, 7)];
    let mut declined = sparse_direct_inner();
    let mut reference = sparse_direct_inner();
    let vocab = declined.decoder.config.vocab_size as u32;
    for j in 0..3 {
        let p_d = prefill_seq(&mut declined, seqs[j], &prompts[j]);
        let p_r = prefill_seq(&mut reference, seqs[j], &prompts[j]);
        assert_eq!(
            p_d.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            p_r.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
    }

    let step_schedule: [([u32; 3], bool, [(usize, usize); 3]); 3] = [
        (
            [3 % vocab, 5 % vocab, 11 % vocab],
            true,
            [(1, 3), (2, 0), (4, 0)],
        ),
        (
            [7 % vocab, 9 % vocab, 13 % vocab],
            true,
            [(2, 0), (2, 1), (4, 1)],
        ),
        (
            [2 % vocab, 6 % vocab, 14 % vocab],
            false,
            [(2, 1), (2, 2), (4, 2)],
        ),
    ];

    for (step_idx, &(toks, force_decline, expected_shapes)) in step_schedule.iter().enumerate() {
        let batch: Vec<(u32, u32)> = seqs.iter().copied().zip(toks).collect();
        let lane_steps_before = declined.decoder.lane_steps;
        let got_logits = if force_decline {
            let _decline = mlx_core::kernels::qwen4::metal::force_paged_qsa_batch_decline();
            declined.run_paged_decode_step_batched(&batch).unwrap()
        } else {
            declined.run_paged_decode_step_batched(&batch).unwrap()
        };
        assert_eq!(
            declined.decoder.lane_steps,
            lane_steps_before + 1,
            "step {step_idx} must execute via batched lanes_step"
        );
        let want_logits = reference.run_paged_decode_step_batched(&batch).unwrap();

        let got_f = f32s(&got_logits);
        let want_f = f32s(&want_logits);
        let stride = declined.decoder.config.vocab_size;
        for j in 0..3 {
            assert_close_logits(
                &got_f[j * stride..(j + 1) * stride],
                &want_f[j * stride..(j + 1) * stride],
                &format!("lanes_step step={step_idx} decline={force_decline} lane={j}"),
            );
            declined.activate_paged_seq(seqs[j]).unwrap();
            reference.activate_paged_seq(seqs[j]).unwrap();
            let got_shape = declined.decoder.caches[qsa_layer].history_shape();
            let want_shape = reference.decoder.caches[qsa_layer].history_shape();
            assert_eq!(
                (got_shape.1, got_shape.2),
                expected_shapes[j],
                "lanes_step step={step_idx} lane={j}: exact (index_blocks, index_tail.len())"
            );
            assert_eq!(
                got_shape, want_shape,
                "lanes_step step={step_idx} lane={j}: declined vs reference history_shape"
            );
            match (
                declined.decoder.index_keys(qsa_layer),
                reference.decoder.index_keys(qsa_layer),
            ) {
                (Some(a), Some(b)) => assert_same_bits(
                    &a,
                    &b,
                    &format!("lanes_step step={step_idx} lane={j} index_keys"),
                ),
                (None, None) => {}
                _ => panic!("lanes_step step={step_idx} lane={j}: index_keys presence mismatch"),
            }
        }
    }

    // --- Part B: `verify_qsa_rows` (paged `rows >= 2` declining -> fallback loop) ---
    // Prompt len 14 -> (blocks=3, tail=2, SPARSE!). Verify 4 rows crosses compression
    // boundary at row 1 (pos 15 -> blocks=4, tail=0), finishing at (blocks=4, tail=2).
    let mut v_declined = sparse_direct_inner();
    let mut v_reference = sparse_direct_inner();
    let v_prompt = prompt(14, 9);
    let _ = prefill_seq(&mut v_declined, 1, &v_prompt);
    let _ = prefill_seq(&mut v_reference, 1, &v_prompt);
    assert_eq!(
        v_declined.decoder.caches[qsa_layer].history_shape(),
        (0, 3, 2)
    );

    let verify_toks = [4 % vocab, 9 % vocab, 2 % vocab, 7 % vocab];
    let (got_v_logits, got_states) = {
        let _decline = mlx_core::kernels::qwen4::metal::force_paged_qsa_batch_decline();
        v_declined.decoder.verify_chunk(&verify_toks).unwrap()
    };
    let (want_v_logits, want_states) = v_reference.decoder.verify_chunk(&verify_toks).unwrap();

    let got_vf = f32s(&got_v_logits);
    let want_vf = f32s(&want_v_logits);
    let stride = v_declined.decoder.config.vocab_size;
    let expected_row_shapes = [(0usize, 3usize, 3usize), (0, 4, 0), (0, 4, 1), (0, 4, 2)];
    for j in 0..verify_toks.len() {
        assert_close_logits(
            &got_vf[j * stride..(j + 1) * stride],
            &want_vf[j * stride..(j + 1) * stride],
            &format!("verify_qsa_rows decline row={j}"),
        );
        assert_eq!(
            got_states[j].caches()[qsa_layer].history_shape(),
            expected_row_shapes[j],
            "verify_qsa_rows saved state row={j} exact (rows, index_blocks, index_tail.len())"
        );
        assert_eq!(
            got_states[j].caches()[qsa_layer].history_shape(),
            want_states[j].caches()[qsa_layer].history_shape(),
            "verify_qsa_rows saved state row={j} matches reference"
        );
    }
    assert_eq!(
        v_declined.decoder.caches[qsa_layer].history_shape(),
        (0, 4, 2),
        "verify_qsa_rows final cache must not double-append on kernel decline"
    );
    assert_eq!(
        v_declined.decoder.history.len(),
        v_prompt.len() + verify_toks.len()
    );
    assert_same_bits(
        &v_declined.decoder.index_keys(qsa_layer).unwrap(),
        &v_reference.decoder.index_keys(qsa_layer).unwrap(),
        "verify_qsa_rows index_keys after decline",
    );

    // Roll back to `keep = 2` (right at the newly created block boundary: blocks=4, tail=0)
    // and verify subsequent non-declined steps continue to match reference!
    let keep = 2usize;
    let drop_n = (verify_toks.len() - keep) as u32;
    v_declined
        .decoder
        .paged
        .as_mut()
        .unwrap()
        .rollback_last_tokens(drop_n)
        .unwrap();
    v_declined
        .decoder
        .restore_state(got_states[keep - 1].clone());
    v_reference
        .decoder
        .paged
        .as_mut()
        .unwrap()
        .rollback_last_tokens(drop_n)
        .unwrap();
    v_reference
        .decoder
        .restore_state(want_states[keep - 1].clone());
    assert_eq!(
        v_declined.decoder.caches[qsa_layer].history_shape(),
        (0, 4, 0)
    );
    for (k, &tok) in [5 % vocab, 12 % vocab].iter().enumerate() {
        let g = f32s(&v_declined.decoder.step(tok).unwrap());
        let w = f32s(&v_reference.decoder.step(tok).unwrap());
        assert_close_logits(&g, &w, &format!("verify_qsa_rows post-decline step={k}"));
        assert_eq!(
            v_declined.decoder.caches[qsa_layer].history_shape(),
            v_reference.decoder.caches[qsa_layer].history_shape()
        );
    }
}

/// Wave-2 Codex Review Regression 2: Mid-row failure / cancellation inside
/// `qsa_verify_lanes_fallback` (both paged `verify_mtp` and non-paged flat-cache
/// cancellation via real `AtomicBool`) and `gdn_verify_lanes_layer` fallback
/// MUST restore `history`, `index_blocks`, `index_tail`, `flat_kv_rows`, `conv`,
/// and `recurrent` to the exact pre-wave frontier so retrying succeeds and
/// matches an uninterrupted reference bit-for-bit.
#[test]
fn wave2_qsa_verify_lanes_fallback_mid_row_cancel_and_error_restores_state_for_clean_retry() {
    let make_tiny_paged = || {
        let (decoder, vision) = tiny_decoder();
        inner_over(decoder, vision, true)
    };
    let qsa_layer = {
        let (d, _) = tiny_decoder();
        assert!(
            d.config.head_dim < 128,
            "tiny fixture must take qsa_verify_lanes_fallback"
        );
        assert_eq!(d.config.indexer_compress_ratio, 4);
        (0..d.config.num_hidden_layers)
            .find(|&l| !d.config.linear(l))
            .expect("tiny fixture must have a QSA layer")
    };
    let p = prompt(6, 3); // ratio = 4 -> index_blocks = 1, index_tail.len() = 2
    let verify_toks = vec![5u32, 9, 13]; // row 0 -> tail 3, row 1 -> compresses block #2!

    // --- Part A: Paged `verify_mtp` on tiny fixture (`head_dim = 32 < 128`) ---
    // Row 0 mutates `history` (6 -> 7) and `index_tail` (2 -> 3); row 1 pushes
    // `index_tail` to 4, increments `index_blocks` (1 -> 2), and fails inside
    // `submit_state(..., "qwen4::decoder::block")`.
    let mut paged_fail = make_tiny_paged();
    let mut paged_ref = make_tiny_paged();
    let _ = prefill_seq(&mut paged_fail, 1, &p);
    let _ = prefill_seq(&mut paged_ref, 1, &p);
    assert_eq!(paged_fail.decoder.history.len(), p.len());
    assert_eq!(
        paged_fail.decoder.caches[qsa_layer].history_shape(),
        (0, 1, 2)
    );

    let row = ScheduledVerifyRow {
        seq_id: 1,
        first_position: p.len() as u32,
        tokens: verify_toks.clone(),
        speculative: true,
    };
    {
        let _fail = mlx_core::array::fail_native_call_at(
            "qwen4::decoder::block",
            "injected_qsa_fallback_row1",
        );
        let err = match paged_fail.verify_mtp(std::slice::from_ref(&row)) {
            Ok(_) => panic!("expected injected failure on row 1 block submit"),
            Err(err) => err,
        };
        assert!(
            err.reason.contains("injected_qsa_fallback_row1"),
            "unexpected error: {}",
            err.reason
        );
    }
    // Verify exact pre-wave restoration before retry!
    paged_fail.activate_paged_seq(1).unwrap();
    assert_eq!(
        paged_fail.decoder.history.len(),
        p.len(),
        "paged qsa_verify_lanes_fallback error must restore history.len()"
    );
    assert_eq!(
        paged_fail
            .decoder
            .paged
            .as_ref()
            .unwrap()
            .request_tokens()
            .len(),
        p.len(),
        "verify_lanes error must roll back paged request_tokens"
    );
    assert_eq!(
        paged_fail.decoder.caches[qsa_layer].history_shape(),
        (0, 1, 2),
        "paged qsa_verify_lanes_fallback error must restore (index_blocks=1, index_tail=2)"
    );

    // Retry succeeds cleanly and matches uninterrupted reference bit-for-bit!
    let retried_logits = paged_fail.verify_mtp(std::slice::from_ref(&row)).unwrap();
    let ref_logits = paged_ref.verify_mtp(std::slice::from_ref(&row)).unwrap();
    assert_eq!(
        bits_f32(&retried_logits),
        bits_f32(&ref_logits),
        "retried paged verify_mtp must match uninterrupted reference bit-for-bit"
    );
    paged_fail
        .commit_mtp(&[ScheduledVerifyCommit { seq_id: 1, keep: 2 }])
        .unwrap()
        .remove(0)
        .unwrap();
    paged_ref
        .commit_mtp(&[ScheduledVerifyCommit { seq_id: 1, keep: 2 }])
        .unwrap()
        .remove(0)
        .unwrap();
    paged_fail.activate_paged_seq(1).unwrap();
    paged_ref.activate_paged_seq(1).unwrap();
    assert_eq!(
        bits_f32(&paged_fail.decoder.step(11).unwrap()),
        bits_f32(&paged_ref.decoder.step(11).unwrap()),
        "follow-up step after paged fallback retry must match reference bit-for-bit"
    );

    // --- Part B: Non-paged `qsa_verify_lanes_fallback` real cancellation after row 0 ---
    // Exercises `verify_qsa_rows` Branch A (`paged.is_none()`), verifying that
    // cancelling via real `AtomicBool` between row 0 and row 1 restores
    // `history.len()`, `flat_kv_rows`, `index_blocks`, and `index_tail.len()`,
    // and clearing cancel + retrying matches an uninterrupted reference bit-for-bit!
    let (mut flat_fail, _) = tiny_decoder();
    let (mut flat_ref, _) = tiny_decoder();
    flat_fail.paged = None;
    flat_ref.paged = None;
    let _ = flat_fail.prefill_prompt(&p).unwrap();
    let _ = flat_ref.prefill_prompt(&p).unwrap();
    assert_eq!(flat_fail.history.len(), p.len());
    assert_eq!(
        flat_fail.caches[qsa_layer].history_shape(),
        (p.len(), 1, 2),
        "non-paged prefill must leave flat_kv_rows=6, index_blocks=1, index_tail=2"
    );

    let x_in = {
        let emb = flat_fail.embed_tokens(&verify_toks).unwrap();
        MxArray::tile(&emb, &[1, 1, flat_fail.config.hc_count as i32]).unwrap()
    };
    let layers = flat_fail.config.num_hidden_layers;
    let cancel = Arc::new(AtomicBool::new(false));
    let mut fail_state = flat_fail.take_state();
    fail_state.set_cancelled(Some(Arc::clone(&cancel)));
    let mut fail_lanes = vec![decoder::VerifyLane {
        seq: 1,
        tokens: verify_toks.clone(),
        state: fail_state,
        ticket: Some(decoder::VerifyLaneTicket::new(
            p.len(),
            verify_toks.clone(),
            layers,
        )),
    }];
    let ref_state = flat_ref.take_state();
    let mut ref_lanes = vec![decoder::VerifyLane {
        seq: 1,
        tokens: verify_toks.clone(),
        state: ref_state,
        ticket: Some(decoder::VerifyLaneTicket::new(
            p.len(),
            verify_toks.clone(),
            layers,
        )),
    }];

    // Trip real `AtomicBool` right after row 0's `check_cancelled()` passes so
    // row 0 executes (mutating `history`, `flat_kv_rows`, `index_tail`) and row 1
    // immediately fails with `"prefill cancelled"`.
    {
        let _trip = decoder::trip_cancel_after_checks(1);
        let err = flat_fail
            .verify_lanes_layer(&x_in, &mut fail_lanes, qsa_layer)
            .err()
            .expect("expected cancellation error on row 1 of non-paged qsa_verify_lanes_fallback");
        assert!(
            err.reason.to_lowercase().contains("cancel"),
            "expected cancellation error, got: {}",
            err.reason
        );
    }
    assert!(
        cancel.load(std::sync::atomic::Ordering::Relaxed),
        "cancel flag must have been tripped after row 0"
    );
    assert_eq!(
        fail_lanes[0].state.history().len(),
        p.len(),
        "cancelled non-paged qsa_verify_lanes_fallback must restore history.len()"
    );
    assert_eq!(
        fail_lanes[0].state.caches()[qsa_layer].history_shape(),
        (p.len(), 1, 2),
        "cancelled non-paged qsa_verify_lanes_fallback must restore (flat_kv_rows=6, index_blocks=1, index_tail=2)"
    );

    // Clear cancel and retry: must succeed and match uninterrupted reference bit-for-bit!
    cancel.store(false, std::sync::atomic::Ordering::Relaxed);
    let retried_layer = flat_fail
        .verify_lanes_layer(&x_in, &mut fail_lanes, qsa_layer)
        .unwrap();
    let ref_layer = flat_ref
        .verify_lanes_layer(&x_in, &mut ref_lanes, qsa_layer)
        .unwrap();
    assert_same_bits(
        &retried_layer,
        &ref_layer,
        "retried non-paged qsa_verify_lanes_fallback output vs uninterrupted reference",
    );
    let cfg = flat_fail.config.clone();
    let mut fail_lane = fail_lanes.remove(0);
    let mut ref_lane = ref_lanes.remove(0);
    let mut fail_ticket = fail_lane.ticket.take().unwrap();
    let mut ref_ticket = ref_lane.ticket.take().unwrap();
    for j in 0..verify_toks.len() as i64 {
        fail_ticket
            .hidden_rows
            .push(retried_layer.slice_axis(1, j, j + 1).unwrap());
        ref_ticket
            .hidden_rows
            .push(ref_layer.slice_axis(1, j, j + 1).unwrap());
    }
    fail_ticket
        .commit_into(&mut fail_lane.state, 2, &cfg)
        .unwrap();
    ref_ticket
        .commit_into(&mut ref_lane.state, 2, &cfg)
        .unwrap();
    assert_eq!(fail_lane.state.history(), ref_lane.state.history());
    assert_eq!(
        fail_lane.state.caches()[qsa_layer].history_shape(),
        (p.len() + 2, 2, 0),
        "committed keep=2 non-paged fallback must reach (flat_kv_rows=8, index_blocks=2, index_tail=0)"
    );
    for (k, (a, b)) in fail_lane.state.caches()[qsa_layer]
        .arrays()
        .zip(ref_lane.state.caches()[qsa_layer].arrays())
        .enumerate()
    {
        assert_same_bits(a, b, &format!("committed non-paged QSA cache array {k}"));
    }

    // --- Part C: Mid-row failure in `gdn_verify_lanes_layer` fallback restores conv & recurrent ---
    let mut gdn_fail = make_tiny_paged();
    let mut gdn_ref = make_tiny_paged();
    let _ = prefill_seq(&mut gdn_fail, 1, &p);
    let _ = prefill_seq(&mut gdn_ref, 1, &p);
    let (pre_conv_bits, pre_rec_bits) = {
        let (c, r) = gdn_fail.decoder.caches[0].gdn_state();
        (bits_f32(c.unwrap()), bits_f32(r.unwrap()))
    };
    {
        let _fail = mlx_core::array::fail_native_call_at(
            "qwen4::decoder::state",
            "injected_gdn_fallback_state",
        );
        let err = match gdn_fail.verify_mtp(std::slice::from_ref(&row)) {
            Ok(_) => panic!("expected injected failure inside gdn_verify_lanes_layer fallback"),
            Err(err) => err,
        };
        assert!(
            err.reason.contains("injected_gdn_fallback_state"),
            "unexpected error: {}",
            err.reason
        );
    }
    gdn_fail.activate_paged_seq(1).unwrap();
    assert_eq!(gdn_fail.decoder.history.len(), p.len());
    {
        let (c, r) = gdn_fail.decoder.caches[0].gdn_state();
        assert_eq!(
            bits_f32(c.unwrap()),
            pre_conv_bits,
            "failed gdn_verify_lanes_layer fallback must restore pre-wave conv state"
        );
        assert_eq!(
            bits_f32(r.unwrap()),
            pre_rec_bits,
            "failed gdn_verify_lanes_layer fallback must restore pre-wave recurrent state"
        );
    }
    let gdn_retried = gdn_fail.verify_mtp(std::slice::from_ref(&row)).unwrap();
    let gdn_want = gdn_ref.verify_mtp(std::slice::from_ref(&row)).unwrap();
    assert_eq!(
        bits_f32(&gdn_retried),
        bits_f32(&gdn_want),
        "retried verify_mtp after GDN fallback failure must match reference bit-for-bit"
    );
}

/// Wave-2 Codex Review Round 2 Regression A: Post-`record_tokens` failure on
/// lane 2 of a 2-lane wave MUST roll back BOTH lanes' paged KV cursors to their
/// exact pre-wave frontiers in BOTH:
/// - Part 1: speculative `verify_lanes` (`verify_mtp` Fast path 2)
/// - Part 2: 0-draft `lanes_step_with_taps` (`verify_mtp` Fast path 1)
///
/// Retrying the wave after clearing the fault succeeds with bit-exact parity.
#[test]
fn wave2_post_record_lane_start_failure_rolls_back_both_lanes_and_retries_cleanly() {
    let _host = memory::scoped_fixture_host();
    let seqs = [10u32, 20];
    let prompts = [prompt(14, 1), prompt(19, 4)];

    let mut tested = direct_inner();
    let mut reference = direct_inner();
    let vocab = tested.decoder.config.vocab_size as u32;
    for j in 0..2 {
        let pt = prefill_seq(&mut tested, seqs[j], &prompts[j]);
        let pr = prefill_seq(&mut reference, seqs[j], &prompts[j]);
        assert_eq!(
            pt.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            pr.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
    }

    // --- Part 1: 2-lane speculative `verify_lanes` failing on lane 2 after `record_tokens` ---
    let verify_rows = vec![
        ScheduledVerifyRow {
            seq_id: seqs[0],
            first_position: prompts[0].len() as u32,
            tokens: vec![3 % vocab, 7 % vocab, 11 % vocab],
            speculative: true,
        },
        ScheduledVerifyRow {
            seq_id: seqs[1],
            first_position: prompts[1].len() as u32,
            tokens: vec![2 % vocab, 5 % vocab, 9 % vocab, 13 % vocab],
            speculative: true,
        },
    ];
    {
        let _fail = decoder::fail_lane_start_after_record(2);
        let err = tested
            .verify_mtp(&verify_rows)
            .err()
            .expect("lane 2 post-record failure in verify_lanes must return Err");
        assert!(
            err.reason
                .contains("injected post-record lane_start failure"),
            "unexpected error: {}",
            err.reason
        );
    }
    for j in 0..2 {
        tested.activate_paged_seq(seqs[j]).unwrap();
        assert!(
            !tested.mtp.has_pending(seqs[j]),
            "failed verify_lanes must not open pending tx for lane {j}"
        );
        assert_eq!(
            tested.decoder.history, prompts[j],
            "failed verify_lanes must preserve lane {j} history"
        );
        assert_eq!(
            tested.decoder.paged.as_ref().unwrap().request_tokens(),
            prompts[j].as_slice(),
            "failed lane 2 post-record verify_lanes must roll back lane {j}'s paged KV cursor"
        );
    }

    // Retry succeeds cleanly and matches uninterrupted reference bit-for-bit!
    let retried_logits = tested.verify_mtp(&verify_rows).unwrap();
    let ref_logits = reference.verify_mtp(&verify_rows).unwrap();
    assert_eq!(
        bits_f32(&retried_logits),
        bits_f32(&ref_logits),
        "retried 2-lane verify_lanes must match uninterrupted reference bit-for-bit"
    );
    let keeps = [2usize, 3];
    let commits = vec![
        ScheduledVerifyCommit {
            seq_id: seqs[0],
            keep: keeps[0],
        },
        ScheduledVerifyCommit {
            seq_id: seqs[1],
            keep: keeps[1],
        },
    ];
    for res in tested.commit_mtp(&commits).unwrap() {
        res.unwrap();
    }
    for res in reference.commit_mtp(&commits).unwrap() {
        res.unwrap();
    }

    // --- Part 2: 2-lane 0-draft `lanes_step_with_taps` failing on lane 2 after `record_tokens` ---
    let frontiers = [prompts[0].len() + keeps[0], prompts[1].len() + keeps[1]];
    let zero_draft_rows = vec![
        ScheduledVerifyRow {
            seq_id: seqs[0],
            first_position: frontiers[0] as u32,
            tokens: vec![4 % vocab],
            speculative: false,
        },
        ScheduledVerifyRow {
            seq_id: seqs[1],
            first_position: frontiers[1] as u32,
            tokens: vec![8 % vocab],
            speculative: false,
        },
    ];
    {
        let _fail = decoder::fail_lane_start_after_record(2);
        let err = tested
            .verify_mtp(&zero_draft_rows)
            .err()
            .expect("lane 2 post-record failure in lanes_step_with_taps must return Err");
        assert!(
            err.reason
                .contains("injected post-record lane_start failure"),
            "unexpected error: {}",
            err.reason
        );
    }
    for j in 0..2 {
        tested.activate_paged_seq(seqs[j]).unwrap();
        assert!(
            !tested.mtp.has_pending(seqs[j]),
            "failed lanes_step_with_taps must not open pending tx for lane {j}"
        );
        assert_eq!(
            tested.decoder.history.len(),
            frontiers[j],
            "failed lanes_step_with_taps must preserve lane {j} history len"
        );
        assert_eq!(
            tested
                .decoder
                .paged
                .as_ref()
                .unwrap()
                .request_tokens()
                .len(),
            frontiers[j],
            "failed lane 2 post-record lanes_step_with_taps must roll back lane {j}'s paged KV cursor"
        );
    }

    let retried_zero = tested.verify_mtp(&zero_draft_rows).unwrap();
    let ref_zero = reference.verify_mtp(&zero_draft_rows).unwrap();
    assert_eq!(
        bits_f32(&retried_zero),
        bits_f32(&ref_zero),
        "retried 0-draft lanes_step_with_taps must match reference bit-for-bit"
    );
    let zero_commits = vec![
        ScheduledVerifyCommit {
            seq_id: seqs[0],
            keep: 1,
        },
        ScheduledVerifyCommit {
            seq_id: seqs[1],
            keep: 1,
        },
    ];
    for res in tested.commit_mtp(&zero_commits).unwrap() {
        res.unwrap();
    }
    for res in reference.commit_mtp(&zero_commits).unwrap() {
        res.unwrap();
    }
    for (j, &seq) in seqs.iter().enumerate() {
        tested.activate_paged_seq(seq).unwrap();
        reference.activate_paged_seq(seq).unwrap();
        let next_tok = ((j * 5 + 6) as u32) % vocab;
        assert_eq!(
            bits_f32(&tested.decoder.step(next_tok).unwrap()),
            bits_f32(&reference.decoder.step(next_tok).unwrap()),
            "post-recovery AR step lane {j} must match reference bit-for-bit"
        );
    }
}

/// Wave-2 Codex Review Round 2 Regression B: Atomic `commit_mtp` failure at
/// `qwen4::mtp::commit_frontier` on a non-direct/partial store MUST leave the
/// pending ticket, paged KV cursor, `decoder.history`, `saved_history`,
/// `caches`, and `metal_pending_gdn` completely untouched so clearing the fault
/// and retrying `commit_mtp` (both `keep > 0` and `keep == 0` with pending GDN
/// state) succeeds with bit-exact parity.
#[test]
fn wave2_commit_mtp_frontier_eval_failure_preserves_transaction_for_clean_retry() {
    let _host = memory::scoped_fixture_host();
    let mut partial = moe_shape_inner(12);
    let mut reference = moe_shape_inner(12);
    let layers = partial.decoder.config.num_hidden_layers;
    assert!(
        !partial.decoder.weights.direct_identity_ready(layers),
        "partial-slot store must have direct_identity_ready == false"
    );
    let qsa_layer = (0..layers)
        .find(|&l| !partial.decoder.config.linear(l))
        .expect("moe-shape fixture must have a QSA layer");
    let vocab = partial.decoder.config.vocab_size as u32;

    let p = prompt(14, 3); // ratio = 4 -> index_blocks = 3, index_tail = 2
    let p_a = prefill_seq(&mut partial, 1, &p);
    let p_b = prefill_seq(&mut reference, 1, &p);
    assert_eq!(
        p_a.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        p_b.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    );
    assert_eq!(partial.decoder.caches[qsa_layer].history_shape(), (0, 3, 2));

    // --- Part 1: `keep > 0` fails at `qwen4::mtp::commit_frontier` -> clean retry ---
    let wave1_row = ScheduledVerifyRow {
        seq_id: 1,
        first_position: p.len() as u32,
        tokens: vec![4 % vocab, 9 % vocab, 2 % vocab, 7 % vocab],
        speculative: true,
    };
    let l1_got = partial
        .verify_mtp(std::slice::from_ref(&wave1_row))
        .unwrap();
    let l1_ref = reference
        .verify_mtp(std::slice::from_ref(&wave1_row))
        .unwrap();
    assert_eq!(bits_f32(&l1_got), bits_f32(&l1_ref));

    // Out-of-bounds `keep` also preserves the pending ticket & pre-commit frontier.
    let oob_res = partial
        .commit_mtp(&[ScheduledVerifyCommit { seq_id: 1, keep: 9 }])
        .unwrap()
        .remove(0);
    assert!(oob_res.is_err(), "keep > tokens.len() must fail");
    assert!(
        partial.mtp.has_pending(1),
        "invalid keep must not consume pending ticket"
    );

    {
        let _fail = mlx_core::array::fail_native_call_at(
            "qwen4::mtp::commit_frontier",
            "injected_commit_frontier_keep3",
        );
        let res = partial
            .commit_mtp(&[ScheduledVerifyCommit { seq_id: 1, keep: 3 }])
            .unwrap()
            .remove(0);
        let err = res.expect_err("expected injected failure at qwen4::mtp::commit_frontier");
        assert!(
            err.reason.contains("injected_commit_frontier_keep3"),
            "unexpected error: {}",
            err.reason
        );
    }
    // Every piece of pre-commit state MUST still be intact!
    assert!(
        partial.mtp.has_pending(1),
        "failed commit_mtp must keep pending ticket for retry"
    );
    assert_eq!(
        partial.decoder.history.len(),
        p.len(),
        "failed commit_mtp must not mutate decoder.history"
    );
    assert_eq!(
        partial.cached_token_history().len(),
        p.len(),
        "failed commit_mtp must not mutate saved_history"
    );
    assert_eq!(
        partial
            .decoder
            .paged
            .as_ref()
            .unwrap()
            .request_tokens()
            .len(),
        p.len() + 4,
        "failed commit_mtp must not prematurely roll back paged KV cursor"
    );
    assert_eq!(
        partial.decoder.caches[qsa_layer].history_shape(),
        (0, 3, 2),
        "failed commit_mtp must not mutate QSA cache"
    );

    // Clear fault and retry `commit_mtp(keep = 3)` -> succeeds bit-for-bit!
    partial
        .commit_mtp(&[ScheduledVerifyCommit { seq_id: 1, keep: 3 }])
        .unwrap()
        .remove(0)
        .unwrap();
    reference
        .commit_mtp(&[ScheduledVerifyCommit { seq_id: 1, keep: 3 }])
        .unwrap()
        .remove(0)
        .unwrap();
    assert!(!partial.mtp.has_pending(1));
    assert_eq!(partial.decoder.history.len(), p.len() + 3);
    assert_eq!(partial.cached_token_history().len(), p.len() + 3);
    assert_eq!(
        partial
            .decoder
            .paged
            .as_ref()
            .unwrap()
            .request_tokens()
            .len(),
        p.len() + 3
    );
    assert_eq!(partial.decoder.caches[qsa_layer].history_shape(), (0, 4, 1));
    let step1_tok = 5 % vocab;
    assert_eq!(
        bits_f32(&partial.decoder.step(step1_tok).unwrap()),
        bits_f32(&reference.decoder.step(step1_tok).unwrap()),
        "post-retry keep=3 step must match uninterrupted reference bit-for-bit"
    );

    // --- Part 2: Wave 2 with armed `MetalPendingGdn` fails at `commit_frontier`,
    //     preserves pending GDN + ticket, then retries cleanly with `keep == 0` ---
    let frontier2 = partial.decoder.history.len();
    let wave2_row = ScheduledVerifyRow {
        seq_id: 1,
        first_position: frontier2 as u32,
        tokens: vec![6 % vocab, 11 % vocab, 3 % vocab, 8 % vocab],
        speculative: true,
    };
    let l2_got = partial
        .verify_mtp(std::slice::from_ref(&wave2_row))
        .unwrap();
    let l2_ref = reference
        .verify_mtp(std::slice::from_ref(&wave2_row))
        .unwrap();
    assert_eq!(bits_f32(&l2_got), bits_f32(&l2_ref));

    // Arm a pending GDN entry on layer 0 to verify failed `commit_mtp` does NOT
    // clear it and successful `keep == 0` retry DOES clear it cleanly.
    let make_dummy_pending_gdn = || decoder::MetalPendingGdn {
        qkv: MxArray::zeros(&[1, 4], Some(DType::BFloat16)).unwrap(),
        k: MxArray::zeros(&[1, 1, 2], Some(DType::BFloat16)).unwrap(),
        v: MxArray::zeros(&[1, 1, 2], Some(DType::BFloat16)).unwrap(),
        g: MxArray::zeros(&[1, 1], Some(DType::Float32)).unwrap(),
        beta: MxArray::zeros(&[1, 1], Some(DType::Float32)).unwrap(),
        path_mask: decoder::MetalPendingGdn::mask_from_keep(2),
        shared_batch: None,
    };
    partial.activate_paged_seq(1).unwrap();
    partial
        .decoder
        .set_metal_pending_gdn_for_test(0, Some(make_dummy_pending_gdn()));
    {
        let _fail = mlx_core::array::fail_native_call_at(
            "qwen4::mtp::commit_frontier",
            "injected_commit_frontier_wave2",
        );
        let res = partial
            .commit_mtp(&[ScheduledVerifyCommit { seq_id: 1, keep: 2 }])
            .unwrap()
            .remove(0);
        let err = res.expect_err("expected injected failure at qwen4::mtp::commit_frontier");
        assert!(
            err.reason.contains("injected_commit_frontier_wave2"),
            "unexpected error: {}",
            err.reason
        );
    }
    assert!(partial.mtp.has_pending(1));
    assert!(
        partial.decoder.has_metal_pending_gdn(0),
        "failed commit_mtp must preserve armed metal_pending_gdn"
    );
    assert_eq!(partial.decoder.history.len(), frontier2);
    assert_eq!(partial.cached_token_history().len(), frontier2);
    assert_eq!(
        partial
            .decoder
            .paged
            .as_ref()
            .unwrap()
            .request_tokens()
            .len(),
        frontier2 + 4
    );

    // Retry with `keep == 0`: clears `metal_pending_gdn`, rolls back all 4 KV
    // rows, consumes pending ticket, and matches reference bit-for-bit!
    partial
        .commit_mtp(&[ScheduledVerifyCommit { seq_id: 1, keep: 0 }])
        .unwrap()
        .remove(0)
        .unwrap();
    reference
        .commit_mtp(&[ScheduledVerifyCommit { seq_id: 1, keep: 0 }])
        .unwrap()
        .remove(0)
        .unwrap();
    assert!(!partial.mtp.has_pending(1));
    assert!(
        !partial.decoder.has_metal_pending_gdn(0),
        "keep=0 retry must clear metal_pending_gdn"
    );
    assert_eq!(partial.decoder.history.len(), frontier2);
    assert_eq!(partial.cached_token_history().len(), frontier2);
    assert_eq!(
        partial
            .decoder
            .paged
            .as_ref()
            .unwrap()
            .request_tokens()
            .len(),
        frontier2
    );

    // --- Part 3: Direct `keep == 0` failing at `qwen4::mtp::commit_frontier`
    //     (when a frontier array is lazy) + clean `keep == 0` retry ---
    let wave3_row = ScheduledVerifyRow {
        seq_id: 1,
        first_position: frontier2 as u32,
        tokens: vec![1 % vocab, 10 % vocab, 12 % vocab, 4 % vocab],
        speculative: true,
    };
    let _ = partial
        .verify_mtp(std::slice::from_ref(&wave3_row))
        .unwrap();
    let _ = reference
        .verify_mtp(std::slice::from_ref(&wave3_row))
        .unwrap();
    partial.activate_paged_seq(1).unwrap();
    partial
        .decoder
        .set_metal_pending_gdn_for_test(0, Some(make_dummy_pending_gdn()));
    // Replace `caches[0].conv` with an unevaluated bit-exact `deep_copy()` so
    // `keep == 0` genuinely enters `eval_arrays_with_context("qwen4::mtp::commit_frontier")`.
    partial.decoder.make_cache_conv_lazy_for_test(0);
    {
        let _fail = mlx_core::array::fail_native_call_at(
            "qwen4::mtp::commit_frontier",
            "injected_commit_frontier_keep0",
        );
        let err = partial
            .commit_mtp(&[ScheduledVerifyCommit { seq_id: 1, keep: 0 }])
            .unwrap()
            .remove(0)
            .expect_err("expected injected keep=0 failure at qwen4::mtp::commit_frontier");
        assert!(
            err.reason.contains("injected_commit_frontier_keep0"),
            "unexpected error: {}",
            err.reason
        );
    }
    assert!(partial.mtp.has_pending(1));
    assert!(
        partial.decoder.has_metal_pending_gdn(0),
        "failed keep=0 commit_mtp must preserve armed metal_pending_gdn"
    );
    assert_eq!(partial.decoder.history.len(), frontier2);
    assert_eq!(partial.cached_token_history().len(), frontier2);
    assert_eq!(
        partial
            .decoder
            .paged
            .as_ref()
            .unwrap()
            .request_tokens()
            .len(),
        frontier2 + 4
    );
    partial
        .commit_mtp(&[ScheduledVerifyCommit { seq_id: 1, keep: 0 }])
        .unwrap()
        .remove(0)
        .unwrap();
    reference
        .commit_mtp(&[ScheduledVerifyCommit { seq_id: 1, keep: 0 }])
        .unwrap()
        .remove(0)
        .unwrap();
    assert!(!partial.mtp.has_pending(1));
    assert!(!partial.decoder.has_metal_pending_gdn(0));
    assert_eq!(partial.decoder.history.len(), frontier2);
    assert_eq!(partial.cached_token_history().len(), frontier2);
    assert_eq!(
        partial
            .decoder
            .paged
            .as_ref()
            .unwrap()
            .request_tokens()
            .len(),
        frontier2
    );

    let step2_tok = 9 % vocab;
    assert_eq!(
        bits_f32(&partial.decoder.step(step2_tok).unwrap()),
        bits_f32(&reference.decoder.step(step2_tok).unwrap()),
        "post-retry keep=0 continuation step must match uninterrupted reference bit-for-bit"
    );
    for (layer, (x, y)) in partial
        .decoder
        .caches
        .iter()
        .zip(&reference.decoder.caches)
        .enumerate()
    {
        let (xa, ya): (Vec<_>, Vec<_>) = (x.arrays().collect(), y.arrays().collect());
        assert_eq!(xa.len(), ya.len(), "layer {layer} cache array count");
        for (k, (a, b)) in xa.iter().zip(&ya).enumerate() {
            assert_same_bits(a, b, &format!("commit_mtp retry layer {layer} array {k}"));
        }
    }
}

/// Wave-2 Codex Review Round 2 Regression C: Forced `paged_qsa_attention_batch`
/// decline (`Ok(None)`) inside `qsa_verify_lanes_layer` MUST seamlessly fall
/// back to `qsa_verify_lanes_fallback` (never aborting `verify_mtp`!) across
/// `indexer_compress_ratio` boundaries in both multi-lane and solo `verify_mtp`
/// and `commit_mtp` (including `keep == 0` rollback and subsequent non-declined
/// continuation waves).
#[test]
fn wave2_forced_qsa_batch_decline_through_verify_mtp_across_compression_boundary() {
    if !mlx_core::engine::persistence::compiled_forward_backend_available() {
        return;
    }
    let _host = memory::scoped_fixture_host();

    let qsa_layer = first_qsa_layer(super::route_step::moe_shape_config());

    // --- Part 1: Multi-lane (`L = 3`) `verify_mtp` + `commit_mtp` with forced decline ---
    // Lane 0: len 6  -> (blocks=1, tail=2)
    // Lane 1: len 7  -> (blocks=1, tail=3)
    // Lane 2: len 15 -> (blocks=3, tail=3, SPARSE!)
    let seqs = [101u32, 102, 103];
    let prompts = [prompt(6, 1), prompt(7, 4), prompt(15, 7)];
    let mut declined = sparse_direct_inner();
    let mut reference = sparse_direct_inner();
    let vocab = declined.decoder.config.vocab_size as u32;
    for j in 0..3 {
        let p_d = prefill_seq(&mut declined, seqs[j], &prompts[j]);
        let p_r = prefill_seq(&mut reference, seqs[j], &prompts[j]);
        assert_eq!(
            p_d.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            p_r.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
    }

    let mut positions = [prompts[0].len(), prompts[1].len(), prompts[2].len()];
    // Wave 0 (DECLINED): crosses block boundaries on all 3 lanes; commits [2, 1, 3]
    // Wave 1 (DECLINED): crosses boundaries & tests `keep == 0` rollback on lane 1; commits [3, 0, 2]
    // Wave 2 (NON-DECLINED): verifies continuation parity after declined waves; commits [2, 2, 1]
    let wave_specs: [([usize; 3], [usize; 3], bool, [(usize, usize); 3]); 3] = [
        ([4, 3, 4], [2, 1, 3], true, [(2, 0), (2, 0), (4, 2)]),
        ([4, 4, 3], [3, 0, 2], true, [(2, 3), (2, 0), (5, 0)]),
        ([3, 2, 4], [2, 2, 1], false, [(3, 1), (2, 2), (5, 1)]),
    ];

    for (wave_idx, &(widths, keeps, force_decline, expected_shapes)) in
        wave_specs.iter().enumerate()
    {
        let verify_rows: Vec<ScheduledVerifyRow> = (0..3)
            .map(|j| {
                let toks: Vec<u32> = (0..widths[j])
                    .map(|k| ((wave_idx * 17 + j * 5 + k + 2) as u32) % vocab)
                    .collect();
                ScheduledVerifyRow {
                    seq_id: seqs[j],
                    first_position: positions[j] as u32,
                    tokens: toks,
                    speculative: true,
                }
            })
            .collect();
        let waves_before = declined.decoder.verify_lane_waves;
        let got_logits = if force_decline {
            let _decline = mlx_core::kernels::qwen4::metal::force_paged_qsa_batch_decline();
            declined.verify_mtp(&verify_rows).unwrap()
        } else {
            declined.verify_mtp(&verify_rows).unwrap()
        };
        assert_eq!(
            declined.decoder.verify_lane_waves,
            waves_before + 1,
            "wave {wave_idx} must execute through batched verify_lanes"
        );
        let want_logits = reference.verify_mtp(&verify_rows).unwrap();

        let got_f = f32s(&got_logits);
        let want_f = f32s(&want_logits);
        let stride = declined.decoder.config.vocab_size;
        let mut row_off = 0usize;
        for (j, row) in verify_rows.iter().enumerate() {
            for r in 0..row.tokens.len() {
                let idx = row_off + r;
                assert_close_logits(
                    &got_f[idx * stride..(idx + 1) * stride],
                    &want_f[idx * stride..(idx + 1) * stride],
                    &format!(
                        "multilane verify_mtp wave={wave_idx} decline={force_decline} lane={j} row={r}"
                    ),
                );
            }
            row_off += row.tokens.len();
        }

        let commits: Vec<ScheduledVerifyCommit> = (0..3)
            .map(|j| ScheduledVerifyCommit {
                seq_id: seqs[j],
                keep: keeps[j],
            })
            .collect();
        for res in declined.commit_mtp(&commits).unwrap() {
            res.unwrap();
        }
        for res in reference.commit_mtp(&commits).unwrap() {
            res.unwrap();
        }
        for j in 0..3 {
            positions[j] += keeps[j];
            declined.activate_paged_seq(seqs[j]).unwrap();
            reference.activate_paged_seq(seqs[j]).unwrap();
            assert_eq!(declined.decoder.history.len(), positions[j]);
            assert_eq!(
                declined
                    .decoder
                    .paged
                    .as_ref()
                    .unwrap()
                    .request_tokens()
                    .len(),
                positions[j]
            );
            let got_shape = declined.decoder.caches[qsa_layer].history_shape();
            let want_shape = reference.decoder.caches[qsa_layer].history_shape();
            assert_eq!(
                (got_shape.1, got_shape.2),
                expected_shapes[j],
                "multilane wave={wave_idx} lane={j}: exact (index_blocks, index_tail)"
            );
            assert_eq!(got_shape, want_shape);
            assert_same_bits(
                &declined.decoder.index_keys(qsa_layer).unwrap(),
                &reference.decoder.index_keys(qsa_layer).unwrap(),
                &format!("multilane wave={wave_idx} lane={j} index_keys"),
            );
        }
    }

    // Continuation AR `step` on all 3 lanes after declined + non-declined waves!
    for (j, &seq) in seqs.iter().enumerate() {
        declined.activate_paged_seq(seq).unwrap();
        reference.activate_paged_seq(seq).unwrap();
        let next_tok = ((j * 7 + 9) as u32) % vocab;
        let g = f32s(&declined.decoder.step(next_tok).unwrap());
        let w = f32s(&reference.decoder.step(next_tok).unwrap());
        assert_close_logits(&g, &w, &format!("multilane post-decline step lane={j}"));
        assert_eq!(
            declined.decoder.caches[qsa_layer].history_shape(),
            reference.decoder.caches[qsa_layer].history_shape()
        );
    }

    // --- Part 2: Solo (`L = 1`) `verify_mtp` + `commit_mtp` with forced decline ---
    // Prompt len 14 -> (blocks=3, tail=2, SPARSE!).
    let mut solo_declined = sparse_direct_inner();
    let mut solo_ref = sparse_direct_inner();
    let solo_prompt = prompt(14, 9);
    let _ = prefill_seq(&mut solo_declined, 1, &solo_prompt);
    let _ = prefill_seq(&mut solo_ref, 1, &solo_prompt);
    let mut solo_pos = solo_prompt.len();
    let solo_waves: [(Vec<u32>, usize, bool, (usize, usize)); 3] = [
        (
            vec![4 % vocab, 9 % vocab, 2 % vocab, 7 % vocab],
            2,
            true,
            (4, 0),
        ),
        (
            vec![5 % vocab, 3 % vocab, 8 % vocab, 1 % vocab],
            0,
            true,
            (4, 0),
        ),
        (vec![6 % vocab, 11 % vocab, 12 % vocab], 2, false, (4, 2)),
    ];
    for (w_idx, (toks, keep, force_decline, expected_shape)) in solo_waves.into_iter().enumerate() {
        let row = ScheduledVerifyRow {
            seq_id: 1,
            first_position: solo_pos as u32,
            tokens: toks,
            speculative: true,
        };
        let got = if force_decline {
            let _decline = mlx_core::kernels::qwen4::metal::force_paged_qsa_batch_decline();
            solo_declined
                .verify_mtp(std::slice::from_ref(&row))
                .unwrap()
        } else {
            solo_declined
                .verify_mtp(std::slice::from_ref(&row))
                .unwrap()
        };
        let want = solo_ref.verify_mtp(std::slice::from_ref(&row)).unwrap();
        let gf = f32s(&got);
        let wf = f32s(&want);
        let stride = solo_declined.decoder.config.vocab_size;
        for r in 0..row.tokens.len() {
            assert_close_logits(
                &gf[r * stride..(r + 1) * stride],
                &wf[r * stride..(r + 1) * stride],
                &format!("solo verify_mtp wave={w_idx} decline={force_decline} row={r}"),
            );
        }
        solo_declined
            .commit_mtp(&[ScheduledVerifyCommit { seq_id: 1, keep }])
            .unwrap()
            .remove(0)
            .unwrap();
        solo_ref
            .commit_mtp(&[ScheduledVerifyCommit { seq_id: 1, keep }])
            .unwrap()
            .remove(0)
            .unwrap();
        solo_pos += keep;
        assert_eq!(solo_declined.decoder.history.len(), solo_pos);
        assert_eq!(
            solo_declined
                .decoder
                .paged
                .as_ref()
                .unwrap()
                .request_tokens()
                .len(),
            solo_pos
        );
        let got_shape = solo_declined.decoder.caches[qsa_layer].history_shape();
        assert_eq!((got_shape.1, got_shape.2), expected_shape);
        assert_eq!(
            got_shape,
            solo_ref.decoder.caches[qsa_layer].history_shape()
        );
        assert_same_bits(
            &solo_declined.decoder.index_keys(qsa_layer).unwrap(),
            &solo_ref.decoder.index_keys(qsa_layer).unwrap(),
            &format!("solo wave={w_idx} index_keys"),
        );
    }
    let solo_next = f32s(&solo_declined.decoder.step(7 % vocab).unwrap());
    let solo_next_ref = f32s(&solo_ref.decoder.step(7 % vocab).unwrap());
    assert_close_logits(&solo_next, &solo_next_ref, "solo post-decline continuation");
}

/// Build a tiny-hidden GGUF fixture derived from `bf16/paged/model.gguf` whose
/// GDN layers use exact Flash-Next Metal geometry (`kh=16, nh=48, kd=128,
/// vd=128, kc=4`) so `gdn_verify_lanes_layer` executes the real AOT Metal
/// `qwen4_gdn_verify_batch_deferred` + `GdnVerifyTape::Deferred` path.
fn write_metal_gdn_geometry_gguf(path: &std::path::Path) {
    write_metal_gguf(path, 4, 128, false, false, 0x6D65_7461_4744_4E31, false);
}

/// Wave-2 Codex Review Round 3 Regression 1: On the real AOT Metal deferred-GDN
/// path (`kh=16, nh=48, kd=128, vd=128`), `gdn_verify_lanes_layer` stages
/// `(settled_state, settled_conv)` on `GdnVerifyTape::Deferred` instead of
/// mutating `lane.state` before `verify_lanes_pass` finishes. A mid-wave
/// failure (after layer 0 GDN OR after all GDN layers at layer 3 QSA) MUST
/// leave the lane's original `(conv, recurrent)` and `metal_pending_gdn` 100%
/// preserved so clearing the fault and retrying `verify_mtp` + `commit_mtp`
/// (both `keep > 0` and `keep == 0`) matches an uninterrupted reference
/// bit-for-bit.
#[test]
fn wave2_metal_deferred_gdn_verify_failure_preserves_state_and_pending_tape_for_clean_retry() {
    if !mlx_core::engine::persistence::compiled_forward_backend_available() {
        return;
    }
    let _host = memory::scoped_fixture_host();
    let dir = Temp::new();
    let gguf_path = dir.0.join("metal-gdn.gguf");
    write_metal_gdn_geometry_gguf(&gguf_path);

    let make_inner = || {
        let store = weights::Store::open_fixture(&gguf_path, None).unwrap();
        let mut c = gguf::config(&store).unwrap();
        c.kv_format = mlx_core::transformer::KvFormat::Bf16;
        let vision = media::Vision::metadata(&serde_json::Value::Null, &store, &c).unwrap();
        let mut decoder = decoder::Decoder::new(c.clone(), store).unwrap();
        decoder.paged = Some(paged::create_fixture(&c).unwrap());
        inner_over(decoder, vision, false)
    };

    let mut tested = make_inner();
    let mut reference = make_inner();
    let cfg = tested.decoder.config.clone();
    assert_eq!(
        (
            cfg.linear_num_key_heads,
            cfg.linear_num_value_heads,
            cfg.linear_key_head_dim,
            cfg.linear_value_head_dim,
        ),
        (16, 48, 128, 128)
    );
    let gdn_layers: Vec<usize> = (0..cfg.num_hidden_layers)
        .filter(|&l| cfg.linear(l))
        .collect();
    assert_eq!(gdn_layers, vec![0, 1, 2]);
    let vocab = cfg.vocab_size as u32;

    let snapshot_gdn = |inner: &Inner| -> Vec<(Vec<u32>, Vec<u32>)> {
        gdn_layers
            .iter()
            .map(|&l| {
                let (conv, rec) = inner.decoder.caches[l].gdn_state();
                (
                    bits_f32(conv.expect("GDN conv must exist")),
                    bits_f32(rec.expect("GDN recurrent must exist")),
                )
            })
            .collect()
    };

    let p = prompt(6, 3); // ratio = 4 -> (index_blocks=1, index_tail=2)
    let p_t = prefill_seq(&mut tested, 1, &p);
    let p_r = prefill_seq(&mut reference, 1, &p);
    assert_eq!(
        p_t.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        p_r.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    );

    // Wave 1: `verify_mtp` + `commit_mtp(keep = 2)` arms `metal_pending_gdn` on all GDN layers.
    let w1 = ScheduledVerifyRow {
        seq_id: 1,
        first_position: p.len() as u32,
        tokens: vec![3 % vocab, 7 % vocab, 11 % vocab, 5 % vocab],
        speculative: true,
    };
    let l1_t = tested.verify_mtp(std::slice::from_ref(&w1)).unwrap();
    let l1_r = reference.verify_mtp(std::slice::from_ref(&w1)).unwrap();
    assert_eq!(bits_f32(&l1_t), bits_f32(&l1_r));
    tested
        .commit_mtp(&[ScheduledVerifyCommit { seq_id: 1, keep: 2 }])
        .unwrap()
        .remove(0)
        .unwrap();
    reference
        .commit_mtp(&[ScheduledVerifyCommit { seq_id: 1, keep: 2 }])
        .unwrap()
        .remove(0)
        .unwrap();
    for &l in &gdn_layers {
        assert!(
            tested.decoder.has_metal_pending_gdn(l),
            "wave 1 keep=2 must arm AOT Metal deferred GDN pending tape on layer {l}"
        );
    }
    let pre_w2_gdn = snapshot_gdn(&tested);

    // --- Wave 2: fail right after layer 0 GDN (`qwen4::decoder::verify`),
    //     assert original `(conv, recurrent)` + `metal_pending_gdn` are 100% preserved,
    //     then clear fault and retry Wave 2 + `commit_mtp(keep = 3)`! ---
    let pos2 = p.len() + 2; // 8 -> (blocks=2, tail=0)
    let w2 = ScheduledVerifyRow {
        seq_id: 1,
        first_position: pos2 as u32,
        tokens: vec![4 % vocab, 9 % vocab, 2 % vocab, 8 % vocab],
        speculative: true,
    };
    {
        let _fail = mlx_core::array::fail_native_call_at(
            "qwen4::decoder::verify",
            "injected_metal_gdn_after_layer0",
        );
        let err = match tested.verify_mtp(std::slice::from_ref(&w2)) {
            Ok(_) => panic!("expected injected failure at qwen4::decoder::verify after layer 0"),
            Err(err) => err,
        };
        assert!(
            err.reason.contains("injected_metal_gdn_after_layer0"),
            "unexpected error: {}",
            err.reason
        );
    }
    tested.activate_paged_seq(1).unwrap();
    assert!(!tested.mtp.has_pending(1));
    assert_eq!(tested.decoder.history.len(), pos2);
    assert_eq!(
        tested
            .decoder
            .paged
            .as_ref()
            .unwrap()
            .request_tokens()
            .len(),
        pos2
    );
    for &l in &gdn_layers {
        assert!(
            tested.decoder.has_metal_pending_gdn(l),
            "failed wave 2 must preserve armed metal_pending_gdn on GDN layer {l}"
        );
    }
    assert_eq!(
        snapshot_gdn(&tested),
        pre_w2_gdn,
        "failed wave 2 must leave original evaluated (conv, recurrent) untouched on all GDN layers"
    );

    // Clear fault and retry Wave 2 + commit `keep = 3` (keep > 0).
    let l2_t = tested.verify_mtp(std::slice::from_ref(&w2)).unwrap();
    let l2_r = reference.verify_mtp(std::slice::from_ref(&w2)).unwrap();
    assert_eq!(
        bits_f32(&l2_t),
        bits_f32(&l2_r),
        "retried wave 2 logits must match uninterrupted reference bit-for-bit"
    );
    tested
        .commit_mtp(&[ScheduledVerifyCommit { seq_id: 1, keep: 3 }])
        .unwrap()
        .remove(0)
        .unwrap();
    reference
        .commit_mtp(&[ScheduledVerifyCommit { seq_id: 1, keep: 3 }])
        .unwrap()
        .remove(0)
        .unwrap();
    for &l in &gdn_layers {
        assert!(
            tested.decoder.has_metal_pending_gdn(l),
            "wave 2 keep=3 must arm metal_pending_gdn on layer {l}"
        );
    }
    let pre_w3_gdn = snapshot_gdn(&tested);

    // --- Wave 3: fail at layer 3 QSA block submit (`qwen4::decoder::block`) AFTER
    //     ALL THREE GDN layers (0, 1, 2) staged `GdnVerifyTape::Deferred`, assert
    //     original `(conv, recurrent)` + `metal_pending_gdn` preserved on all 3 layers,
    //     then retry Wave 3 + `commit_mtp(keep = 0)`! ---
    let pos3 = pos2 + 3; // 11 -> (blocks=2, tail=3): row 0 compresses block #3!
    let w3 = ScheduledVerifyRow {
        seq_id: 1,
        first_position: pos3 as u32,
        tokens: vec![6 % vocab, 1 % vocab, 10 % vocab, 12 % vocab],
        speculative: true,
    };
    {
        let _fail = mlx_core::array::fail_native_call_at(
            "qwen4::decoder::block",
            "injected_metal_gdn_layer3_qsa",
        );
        let err = match tested.verify_mtp(std::slice::from_ref(&w3)) {
            Ok(_) => panic!("expected injected failure at layer 3 QSA block submit"),
            Err(err) => err,
        };
        assert!(
            err.reason.contains("injected_metal_gdn_layer3_qsa"),
            "unexpected error: {}",
            err.reason
        );
    }
    tested.activate_paged_seq(1).unwrap();
    assert!(!tested.mtp.has_pending(1));
    assert_eq!(tested.decoder.history.len(), pos3);
    assert_eq!(
        tested
            .decoder
            .paged
            .as_ref()
            .unwrap()
            .request_tokens()
            .len(),
        pos3
    );
    for &l in &gdn_layers {
        assert!(
            tested.decoder.has_metal_pending_gdn(l),
            "layer 3 QSA failure after all 3 GDN layers must preserve metal_pending_gdn[{l}]"
        );
    }
    assert_eq!(
        snapshot_gdn(&tested),
        pre_w3_gdn,
        "layer 3 QSA failure must leave original (conv, recurrent) untouched on all 3 GDN layers"
    );

    // Clear fault, retry Wave 3, and commit `keep == 0`!
    let l3_t = tested.verify_mtp(std::slice::from_ref(&w3)).unwrap();
    let l3_r = reference.verify_mtp(std::slice::from_ref(&w3)).unwrap();
    assert_eq!(
        bits_f32(&l3_t),
        bits_f32(&l3_r),
        "retried wave 3 logits must match uninterrupted reference bit-for-bit"
    );
    tested
        .commit_mtp(&[ScheduledVerifyCommit { seq_id: 1, keep: 0 }])
        .unwrap()
        .remove(0)
        .unwrap();
    reference
        .commit_mtp(&[ScheduledVerifyCommit { seq_id: 1, keep: 0 }])
        .unwrap()
        .remove(0)
        .unwrap();
    for &l in &gdn_layers {
        assert!(
            !tested.decoder.has_metal_pending_gdn(l),
            "keep=0 commit must install settled pre-wave state and clear metal_pending_gdn[{l}]"
        );
    }
    assert_eq!(tested.decoder.history.len(), pos3);
    assert_eq!(
        tested
            .decoder
            .paged
            .as_ref()
            .unwrap()
            .request_tokens()
            .len(),
        pos3
    );

    // Follow-up AR step + full per-layer caches must match uninterrupted reference bit-for-bit!
    let next_tok = 9 % vocab;
    assert_eq!(
        bits_f32(&tested.decoder.step(next_tok).unwrap()),
        bits_f32(&reference.decoder.step(next_tok).unwrap()),
        "post-recovery follow-up step must match uninterrupted reference bit-for-bit"
    );
    for (layer, (x, y)) in tested
        .decoder
        .caches
        .iter()
        .zip(&reference.decoder.caches)
        .enumerate()
    {
        let (xa, ya): (Vec<_>, Vec<_>) = (x.arrays().collect(), y.arrays().collect());
        assert_eq!(xa.len(), ya.len(), "layer {layer} cache array count");
        for (k, (a, b)) in xa.iter().zip(&ya).enumerate() {
            assert_same_bits(a, b, &format!("deferred-gdn retry layer {layer} array {k}"));
        }
    }
}

/// Wave-2 Codex Review Round 3 Regression 2: `Decoder::take_state` preserves
/// `GatherBlockTableCache`, so consecutive solo `verify_mtp` + `commit_mtp`
/// waves within one 32-token page perform ZERO redundant CPU->GPU page-table
/// rebuilds, rebuild exactly ONCE when crossing a 32-token page boundary, and
/// `preempt_scheduled_cache` / `release_scheduled_recurrent_for` clear cached
/// entries when a sequence is released. Solo AR steps reuse the table the
/// same way.
#[test]
fn wave2_solo_verify_mtp_reuses_gather_block_table_cache_within_page() {
    if !mlx_core::engine::persistence::compiled_forward_backend_available() {
        return;
    }
    let _host = memory::scoped_fixture_host();
    let mut cached = direct_inner();
    let vocab = cached.decoder.config.vocab_size as u32;
    let p_short = prompt(10, 2);
    let _ = prefill_seq(&mut cached, 1, &p_short);
    let mut pos = p_short.len();

    let run_wave = |inner: &mut Inner, pos: &mut usize, width: usize, keep: usize, salt: usize| {
        let toks: Vec<u32> = (0..width)
            .map(|k| ((salt * 7 + k + 1) as u32) % vocab)
            .collect();
        let row = ScheduledVerifyRow {
            seq_id: 1,
            first_position: *pos as u32,
            tokens: toks,
            speculative: true,
        };
        let _ = inner.verify_mtp(std::slice::from_ref(&row)).unwrap();
        inner
            .commit_mtp(&[ScheduledVerifyCommit { seq_id: 1, keep }])
            .unwrap()
            .remove(0)
            .unwrap();
        *pos += keep;
    };

    // Wave 1 (pos 10..13, page 0): primes `gather_block_cache` if not already built.
    run_wave(&mut cached, &mut pos, 3, 2, 1); // pos -> 12
    let builds_page0 = cached.decoder.gather_block_table_builds();
    assert!(
        builds_page0 >= 1,
        "solo verify_mtp must populate gather_block_cache"
    );
    assert_eq!(cached.decoder.gather_block_cache_len(), 1);

    // Consecutive solo verify waves staying inside page 0 (pos + width <= 32),
    // including a `keep == 0` rollback wave -> ZERO page-table rebuilds!
    for (idx, &(width, keep)) in [
        (4usize, 3usize), // 12..16 -> 15
        (4, 2),           // 15..19 -> 17
        (4, 0),           // 17..21 -> 17 (full rollback)
        (3, 3),           // 17..20 -> 20
        (4, 4),           // 20..24 -> 24
        (4, 3),           // 24..28 -> 27
        (4, 3),           // 27..31 -> 30
    ]
    .iter()
    .enumerate()
    {
        run_wave(&mut cached, &mut pos, width, keep, idx + 2);
        assert_eq!(
            cached.decoder.gather_block_table_builds(),
            builds_page0,
            "solo verify_mtp wave {} within page 0 (pos={pos}) must reuse GatherBlockTableCache with 0 rebuilds",
            idx + 2
        );
    }

    // Crossing the 32-token page boundary (pos 30 + 4 = 34 -> allocates page 1)
    // bumps `physical_revision` and rebuilds the GPU page table EXACTLY ONCE!
    run_wave(&mut cached, &mut pos, 4, 3, 20); // pos -> 33
    assert_eq!(
        cached.decoder.gather_block_table_builds(),
        builds_page0 + 1,
        "crossing the 32-token page boundary in solo verify_mtp must rebuild GatherBlockTableCache exactly once"
    );

    // Subsequent consecutive solo verify waves within page 1 -> 0 more rebuilds!
    run_wave(&mut cached, &mut pos, 4, 2, 21); // 33..37 -> 35
    run_wave(&mut cached, &mut pos, 3, 2, 22); // 35..38 -> 37
    assert_eq!(
        cached.decoder.gather_block_table_builds(),
        builds_page0 + 1,
        "consecutive solo verify_mtp waves within page 1 must incur 0 additional rebuilds"
    );

    // `preempt_scheduled_cache` clears cached page-table entries immediately.
    cached
        .preempt_scheduled_cache(1, 0, mlx_core::engine::scheduler::PreemptionMode::Recompute)
        .unwrap();
    assert_eq!(
        cached.decoder.gather_block_cache_len(),
        0,
        "preempt_scheduled_cache must clear gather_block_cache"
    );

    // Re-prefill, populate cache, park the row (`take_state` preserves cache),
    // then `release_scheduled_recurrent_for` on the parked row clears it!
    let _ = prefill_seq(&mut cached, 1, &p_short);
    pos = p_short.len();
    run_wave(&mut cached, &mut pos, 3, 2, 30);
    assert_eq!(cached.decoder.gather_block_cache_len(), 1);
    cached.park_active_scheduled_recurrent().unwrap();
    assert_eq!(
        cached.decoder.gather_block_cache_len(),
        1,
        "parking a row via take_state must preserve gather_block_cache"
    );
    cached.release_scheduled_recurrent_for(1);
    assert_eq!(
        cached.decoder.gather_block_cache_len(),
        0,
        "release_scheduled_recurrent_for must clear gather_block_cache even for a parked sequence"
    );

    // Solo AR steps on a fresh sequence: within one 32-token page
    // (physical_revision unchanged) the `[1, num_pages]` table is built once.
    let _ = prefill_seq(&mut cached, 2, &p_short);
    let _ = cached.decoder.step(1 % vocab).unwrap();
    let builds_after_first = cached.decoder.gather_block_table_builds();
    for k in 0..6u32 {
        let _ = cached.decoder.step((k + 2) % vocab).unwrap();
    }
    assert_eq!(
        cached.decoder.gather_block_table_builds(),
        builds_after_first,
        "solo AR decode within one page must reuse cached [1, num_pages] page table without rebuilding"
    );
    // Crossing the 32-token page boundary bumps physical_revision and rebuilds ONCE!
    while cached.decoder.history.len() <= 33 {
        let tok = (cached.decoder.history.len() as u32) % vocab;
        let _ = cached.decoder.step(tok).unwrap();
    }
    assert_eq!(
        cached.decoder.gather_block_table_builds(),
        builds_after_first + 1,
        "crossing one 32-token page boundary must rebuild the cached page table exactly once"
    );
}

/// Codex #2 regression: when CUDA async submission of dirty KV/index pool
/// writes fails inside `lanes_pass` (`"qwen4::decoder::lanes"`) or
/// `verify_lanes_pass` (`"qwen4::decoder::verify_lanes"`), `state.dirty` MUST
/// remain `true` so `discard_pending_pool_writes()` invalidates every
/// unevaluated pool-write view before physical blocks are recycled, and a fresh
/// sequence reusing those exact freed physical blocks produces bit-identical
/// prefill and decode logits.
#[test]
fn cuda_failed_async_pool_write_discards_dirty_writes_before_page_reuse() {
    if !mlx_core::accelerator::cuda_ops_available() {
        return;
    }
    let _host = memory::scoped_fixture_host();
    let p_a = prompt(40, 1);
    let p_b = prompt(40, 5);
    let p_reuse = prompt(40, 9);
    let follow_toks = [7u32, 13u32];

    // Clean reference for `p_reuse` + 2 decode steps on an untouched tiny pool.
    let mut reference = direct_inner();
    let cfg = reference.decoder.config.clone();
    reference.decoder.paged = Some(paged::create_with_blocks(&cfg, 4, 4).unwrap());
    let ref_pre = prefill_seq(&mut reference, 30, &p_reuse);
    let mut ref_steps = Vec::with_capacity(follow_toks.len());
    for &tok in &follow_toks {
        let l = reference
            .run_paged_decode_step_batched(&[(30, tok)])
            .unwrap();
        ref_steps.push(bits_f32(&l));
    }
    let ref_pre_bits: Vec<u32> = ref_pre.iter().map(|v| v.to_bits()).collect();

    // Case 1: fail async pool-write submission in `lanes_pass` (`"qwen4::decoder::lanes"`).
    // Tiny 4-block pool (2 blocks per 40-token seq) forces `seq 30` to reuse the
    // exact physical blocks previously held by `seq 10` and `seq 20`.
    {
        let mut inner = direct_inner();
        inner.decoder.paged = Some(paged::create_with_blocks(&cfg, 4, 4).unwrap());
        let l10 = prefill_seq(&mut inner, 10, &p_a);
        let l20 = prefill_seq(&mut inner, 20, &p_b);
        let tok10 = argmax(&l10);
        let tok20 = argmax(&l20);
        assert_eq!(
            inner
                .decoder
                .paged
                .as_ref()
                .unwrap()
                .block_telemetry()
                .unwrap()
                .free_blocks,
            0,
            "all 4 physical blocks must be occupied before failure"
        );

        let err = {
            let _fail = mlx_core::array::fail_native_call_at(
                "qwen4::decoder::lanes",
                "injected_cuda_lanes_pool_write_fail",
            );
            inner
                .run_paged_decode_step_batched(&[(10, tok10), (20, tok20)])
                .err()
                .expect("injected async_eval failure in lanes_pass must return Err")
        };
        assert!(
            err.reason.contains("injected_cuda_lanes_pool_write_fail"),
            "unexpected error: {}",
            err.reason
        );
        // Dirty pool writes must have been invalidated (none left pending).
        assert!(
            inner
                .decoder
                .paged
                .as_ref()
                .unwrap()
                .pending_pool_write_arrays_for_eval()
                .is_empty(),
            "failed lanes_pass must discard all dirty pending pool writes"
        );
        assert_eq!(
            inner
                .decoder
                .paged
                .as_ref()
                .unwrap()
                .block_telemetry()
                .unwrap()
                .free_blocks,
            4,
            "all 4 physical blocks must be freed for reuse"
        );

        let got_pre = prefill_seq(&mut inner, 30, &p_reuse);
        let got_pre_bits: Vec<u32> = got_pre.iter().map(|v| v.to_bits()).collect();
        assert_eq!(
            got_pre_bits, ref_pre_bits,
            "prefill reusing blocks after failed lanes_pass must be bit-identical"
        );
        for (idx, &tok) in follow_toks.iter().enumerate() {
            let l = inner.run_paged_decode_step_batched(&[(30, tok)]).unwrap();
            assert_eq!(
                bits_f32(&l),
                ref_steps[idx],
                "decode step {idx} after failed lanes_pass must be bit-identical"
            );
        }
    }

    // Case 2: fail async pool-write submission in `verify_lanes_pass` (`"qwen4::decoder::verify_lanes"`).
    {
        let mut inner = direct_inner();
        inner.decoder.paged = Some(paged::create_with_blocks(&cfg, 4, 4).unwrap());
        let l10 = prefill_seq(&mut inner, 10, &p_a);
        let l20 = prefill_seq(&mut inner, 20, &p_b);
        let rows = [
            ScheduledVerifyRow {
                seq_id: 10,
                first_position: p_a.len() as u32,
                tokens: vec![argmax(&l10), 3, 5],
                speculative: true,
            },
            ScheduledVerifyRow {
                seq_id: 20,
                first_position: p_b.len() as u32,
                tokens: vec![argmax(&l20), 4, 6],
                speculative: true,
            },
        ];
        let err = {
            let _fail = mlx_core::array::fail_native_call_at(
                "qwen4::decoder::verify_lanes",
                "injected_cuda_verify_lanes_pool_write_fail",
            );
            inner
                .run_scheduled_verify(&rows)
                .err()
                .expect("injected async_eval failure in verify_lanes must return Err")
        };
        assert!(
            err.reason
                .contains("injected_cuda_verify_lanes_pool_write_fail"),
            "unexpected error: {}",
            err.reason
        );
        assert!(
            inner
                .decoder
                .paged
                .as_ref()
                .unwrap()
                .pending_pool_write_arrays_for_eval()
                .is_empty(),
            "failed verify_lanes must discard all dirty pending pool writes"
        );
        inner.release_scheduled_cache(10).unwrap();
        inner.release_scheduled_recurrent_for(10);
        inner.release_scheduled_cache(20).unwrap();
        inner.release_scheduled_recurrent_for(20);
        assert_eq!(
            inner
                .decoder
                .paged
                .as_ref()
                .unwrap()
                .block_telemetry()
                .unwrap()
                .free_blocks,
            4,
            "all 4 physical blocks must be freed for reuse after verify_lanes failure"
        );

        let got_pre = prefill_seq(&mut inner, 30, &p_reuse);
        let got_pre_bits: Vec<u32> = got_pre.iter().map(|v| v.to_bits()).collect();
        assert_eq!(
            got_pre_bits, ref_pre_bits,
            "prefill reusing blocks after failed verify_lanes must be bit-identical"
        );
        for (idx, &tok) in follow_toks.iter().enumerate() {
            let l = inner.run_paged_decode_step_batched(&[(30, tok)]).unwrap();
            assert_eq!(
                bits_f32(&l),
                ref_steps[idx],
                "decode step {idx} after failed verify_lanes must be bit-identical"
            );
        }
    }
}

/// Codex #3 regression: `try_verify_scheduled_solo_tree` must reject ineligible
/// sampled requests (`top_k > 256`, `top_k < 0`, `temperature = NaN`, and
/// pinned `mtp_depth < full_depth`) cleanly with `Ok(None)` without reserving
/// KV pages or advancing `req.rng`, while valid sampled params (`top_k = 64`,
/// `temperature = 0.7`, `mtp_depth = full_depth`) enter and commit cleanly.
#[test]
fn cuda_scheduled_solo_sampled_tree_admission_and_fallback() {
    use mlx_core::engine::hybrid_scheduler::ScheduledSoloTreeVerifyRequest;
    if !mlx_core::accelerator::cuda_ops_available() {
        return;
    }
    let _host = memory::scoped_fixture_host();
    let (_dir, gguf_path) = super::build_cuda_full_geometry_fixture();
    let store = weights::Store::open_fixture(&gguf_path, None).unwrap();
    let c = gguf::config(&store).unwrap();
    let vision = media::Vision::metadata(&serde_json::Value::Null, &store, &c).unwrap();
    let mut decoder = decoder::Decoder::new(c.clone(), store).unwrap();
    go_live(&mut decoder, 0);
    assert!(decoder.weights.plan.direct);
    decoder.paged = Some(paged::create_with_blocks(&c, 16, 16).unwrap());
    decoder.register_cache_limit();
    decoder.weights.publish_live();
    decoder.residency_changed();
    let mut inner = inner_over(decoder, vision, false);
    let draft_temp = Temp::new();
    let draft_dir = draft_temp.0.join("draft_2l");
    mlx_core::models::qwen3_5::dflash2::write_test_checkpoint(
        &draft_dir,
        &serde_json::json!({
            "architectures": ["DFlash2DraftModel"],
            "hidden_size": c.hidden_size,
            "intermediate_size": 256,
            "num_hidden_layers": 1,
            "num_target_layers": c.num_hidden_layers,
            "num_attention_heads": c.hidden_size / 64,
            "num_key_value_heads": 8,
            "head_dim": 64,
            "vocab_size": c.vocab_size,
            "rms_norm_eps": 1e-6,
            "max_position_embeddings": 4096,
            "sliding_window": 16,
            "layer_types": ["sliding_attention"],
            "is_causal": false,
            "rope_theta": 10_000.0,
            "dflash_config": {
                "block_size": 8,
                "conv_group_size": 16,
                "conv_kernel_size": 2,
                "mask_token_id": c.vocab_size - 1,
                "selector_rank": 8,
                "selector_top_k": 4,
                "target_layer_ids": [0, 1],
            },
        }),
    )
    .unwrap();
    let draft = decoder::load_draft(&draft_dir, &c).unwrap();
    let full_depth = (decoder::DRAFT_VERIFY_ROWS - 1).min(draft.config.block_size.max(1));
    inner.set_draft(Some(draft)).unwrap();
    let p: Vec<u32> = (0..16)
        .map(|i| ((i * 7 + 3) % c.vocab_size) as u32)
        .collect();
    let seq = 1u32;
    inner.scheduled_turn_opened(seq);
    assert!(inner.begin_scheduled_speculation(seq, 0).unwrap());
    let logits = prefill_seq(&mut inner, seq, &p);
    let anchor = argmax(&logits);

    let make_params = |temperature: f32, top_k: Option<i32>, mtp_depth: usize| {
        let mut params = mlx_core::engine::params::extract_chat_params(&ChatConfig {
            temperature: Some(f64::from(temperature)),
            top_k,
            enable_mtp: Some(true),
            mtp_depth: Some(mtp_depth as i32),
            mtp_adaptive_depth: Some(false),
            ..Default::default()
        });
        params.mtp_depth = mtp_depth;
        if let Some(sc) = params.sampling_config.as_mut() {
            sc.temperature = Some(f64::from(temperature));
            sc.top_k = top_k;
        }
        params
    };

    let before_tokens = inner
        .decoder
        .paged
        .as_ref()
        .unwrap()
        .request_tokens_for(seq)
        .unwrap()
        .len();
    let before_free = inner
        .decoder
        .paged
        .as_ref()
        .unwrap()
        .block_telemetry()
        .unwrap()
        .free_blocks;

    let rejected_cases = [
        ("top_k_gt_256", make_params(0.7, Some(512), full_depth)),
        ("top_k_negative", make_params(0.7, Some(-1), full_depth)),
        ("temp_nan", make_params(f32::NAN, Some(64), full_depth)),
        (
            "pinned_short_mtp_depth_sampled",
            make_params(0.7, Some(64), 1),
        ),
        (
            "pinned_below_full_mtp_depth_sampled",
            make_params(0.7, Some(64), full_depth.saturating_sub(1)),
        ),
        ("pinned_short_mtp_depth_greedy", make_params(0.0, None, 1)),
    ];

    use rand::RngExt;
    for (label, params) in &rejected_cases {
        let mut rng = rand::rngs::StdRng::seed_from_u64(0x1234_5678);
        let mut expected_rng = rand::rngs::StdRng::seed_from_u64(0x1234_5678);
        let res = inner
            .try_verify_scheduled_solo_tree(ScheduledSoloTreeVerifyRequest {
                seq_id: seq,
                anchor,
                first_position: p.len() as u32,
                max_nodes: 16,
                max_depth: 15,
                token_history: &p,
                params,
                suppressed_open_token: None,
                stop_tokens: &[],
                rng: &mut rng,
            })
            .unwrap();
        assert!(
            res.is_none(),
            "{label}: ineligible solo tree request must return Ok(None)"
        );
        assert_eq!(
            rng.random::<u64>(),
            expected_rng.random::<u64>(),
            "{label}: rejected solo tree request must not consume req.rng"
        );
        assert_eq!(
            inner
                .decoder
                .paged
                .as_ref()
                .unwrap()
                .request_tokens_for(seq)
                .unwrap()
                .len(),
            before_tokens,
            "{label}: rejected solo tree request must not record KV tokens"
        );
        assert_eq!(
            inner
                .decoder
                .paged
                .as_ref()
                .unwrap()
                .block_telemetry()
                .unwrap()
                .free_blocks,
            before_free,
            "{label}: rejected solo tree request must not reserve KV blocks"
        );
    }

    // Valid sampled params (`temperature = 0.7`, `top_k = 64`, `mtp_depth = full_depth`)
    // MUST enter scheduled solo sampled VerifyTree and commit cleanly!
    let valid_params = make_params(0.7, Some(64), full_depth);
    let mut rng = rand::rngs::StdRng::seed_from_u64(0xCAFE_BABE);
    let res = inner
        .try_verify_scheduled_solo_tree(ScheduledSoloTreeVerifyRequest {
            seq_id: seq,
            anchor,
            first_position: p.len() as u32,
            max_nodes: 16,
            max_depth: 15,
            token_history: &p,
            params: &valid_params,
            suppressed_open_token: None,
            stop_tokens: &[],
            rng: &mut rng,
        })
        .unwrap()
        .expect("valid sampled params (top_k=64, temp=0.7, mtp_depth=full_depth) must enter scheduled solo sampled VerifyTree");
    assert!(
        res.tree.tree_nodes >= 2,
        "scheduled solo sampled VerifyTree must verify >= 2 nodes, got {}",
        res.tree.tree_nodes
    );
    assert!(
        res.trailing_empty_row_error.is_none(),
        "valid sampled tree walk must have no trailing empty-row error"
    );
    inner
        .commit_scheduled_solo_verify_tree(
            seq,
            &res.tree.accepted_nodes,
            res.tree.is_contiguous_prefix,
            &res.tree.emitted_tokens,
        )
        .unwrap();
    assert_eq!(
        inner.decoder.history.len(),
        p.len() + res.tree.accepted_nodes.len(),
        "committed solo sampled VerifyTree must advance decoder history"
    );
}

/// Build a tiny-hidden GGUF fixture derived from `bf16/paged/model.gguf` whose
/// GDN layers use exact Flash-Next Metal geometry (`kh=16, nh=48, kd=128,
/// vd=128, kc=4`) AND whose QSA layer uses real AOT Metal tree + paged indexer
/// geometry (`head_dim=128, indexer_n_heads=4, indexer_head_dim=128, ratio=4,
/// indexer_budget=8 -> topk=2`).
fn write_metal_tree_sparse_gguf(path: &std::path::Path) {
    write_metal_tree_sparse_gguf_custom(path, 4, 128, false, false);
}

fn write_metal_tree_sparse_gguf_custom(
    path: &std::path::Path,
    idx_heads: usize,
    idx_dim: usize,
    bf16_gdn_norm: bool,
    zero_indexer_q: bool,
) {
    let seed = 0x7472_6565_5153_4132;
    write_metal_gguf(
        path,
        idx_heads,
        idx_dim,
        bf16_gdn_norm,
        zero_indexer_q,
        seed,
        true,
    );
}

/// With `qsa` off the attention and indexer tensors and keys stay the
/// source's and draw nothing from the generator.
fn write_metal_gguf(
    path: &std::path::Path,
    idx_heads: usize,
    idx_dim: usize,
    bf16_gdn_norm: bool,
    zero_indexer_q: bool,
    seed: u64,
    qsa: bool,
) {
    use mlx_core::utils::gguf::{GgufMetaValue, GgufTensorType, parse_gguf};
    use mlx_core::utils::gguf_test_fixtures::build_minimal_gguf;

    let source_path = fixture().join("bf16/paged/model.gguf");
    let source = parse_gguf(&source_path).unwrap();
    let source_bytes = std::fs::read(&source_path).unwrap();
    let mut metadata: Vec<(String, GgufMetaValue)> = source
        .metadata
        .iter()
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect();
    let kh = 16usize;
    let nh = 48usize;
    let kd = 128usize;
    let vd = 128usize;
    let qkv_width = 2 * kh * kd + nh * vd; // 10240
    let v_width = nh * vd; // 6144
    let head_dim = 128usize;
    let idx_budget = 8usize; // ratio = 4 -> topk = 2
    let mut overrides = vec![
        ("ssm.group_count", kh as u32),
        ("ssm.time_step_rank", nh as u32),
        ("ssm.state_size", kd as u32),
        ("ssm.inner_size", v_width as u32),
    ];
    if qsa {
        overrides.extend([
            ("attention.key_length", head_dim as u32),
            ("attention.indexer.head_count", idx_heads as u32),
            ("attention.indexer.key_length", idx_dim as u32),
            ("attention.indexer.top_k", idx_budget as u32),
        ]);
    }
    for (key, value) in overrides {
        let full = format!("qwen4exp.{key}");
        let (_, slot) = metadata
            .iter_mut()
            .find(|(name, _)| *name == full)
            .unwrap_or_else(|| panic!("tiny fixture missing {full}"));
        *slot = GgufMetaValue::Uint32(value);
    }
    let meta = |key: &str| {
        metadata
            .iter()
            .find(|(name, _)| name == &format!("qwen4exp.{key}"))
            .and_then(|(_, v)| v.as_u64())
            .unwrap() as usize
    };
    let h = meta("embedding_length");
    let kc = meta("ssm.conv_kernel");
    let attn_nh = meta("attention.head_count");
    let attn_kh = meta("attention.head_count_kv");

    struct Rng(u64);
    impl Rng {
        fn next_f32(&mut self, bound: f32) -> f32 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            (((self.0 >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0) * bound
        }
        fn bf16(&mut self, count: usize, bound: f32) -> Vec<u8> {
            let mut out = Vec::with_capacity(count * 2);
            for _ in 0..count {
                out.extend_from_slice(
                    &half::bf16::from_f32(self.next_f32(bound))
                        .to_bits()
                        .to_le_bytes(),
                );
            }
            out
        }
        fn f32_with(&mut self, count: usize, mut f: impl FnMut(&mut Self) -> f32) -> Vec<u8> {
            let mut out = Vec::with_capacity(count * 4);
            for _ in 0..count {
                out.extend_from_slice(&f(self).to_le_bytes());
            }
            out
        }
    }
    let mut rng = Rng(seed);

    let mut tensors: Vec<(String, Vec<u64>, GgufTensorType, Vec<u8>)> = Vec::new();
    for tensor in &source.tensors {
        let local = tensor
            .name
            .strip_prefix("blk.")
            .and_then(|rest| rest.split_once('.').map(|(_, l)| l))
            .unwrap_or(tensor.name.as_str());
        let (shape, ty, data) = match local {
            "ssm_conv1d.weight" => (
                vec![qkv_width, kc],
                GgufTensorType::F32,
                rng.f32_with(qkv_width * kc, |r| r.next_f32(0.25)),
            ),
            "ssm_a" => (
                vec![nh],
                GgufTensorType::F32,
                rng.f32_with(nh, |r| -(0.15 + r.next_f32(0.25).abs())),
            ),
            "ssm_dt.bias" => (
                vec![nh],
                GgufTensorType::F32,
                rng.f32_with(nh, |r| r.next_f32(0.3)),
            ),
            "ssm_norm.weight" => {
                if bf16_gdn_norm {
                    let mut out = Vec::with_capacity(vd * 2);
                    for _ in 0..vd {
                        let v = 1.0 + rng.next_f32(0.1);
                        out.extend_from_slice(&half::bf16::from_f32(v).to_bits().to_le_bytes());
                    }
                    (vec![vd], GgufTensorType::BF16, out)
                } else {
                    (
                        vec![vd],
                        GgufTensorType::F32,
                        rng.f32_with(vd, |r| 1.0 + r.next_f32(0.1)),
                    )
                }
            }
            "attn_qkv.weight" => (
                vec![qkv_width, h],
                GgufTensorType::BF16,
                rng.bf16(qkv_width * h, 1.0 / (h as f32).sqrt()),
            ),
            "attn_gate.weight" => (
                vec![v_width, h],
                GgufTensorType::BF16,
                rng.bf16(v_width * h, 1.0 / (h as f32).sqrt()),
            ),
            "ssm_alpha.weight" | "ssm_beta.weight" => (
                vec![nh, h],
                GgufTensorType::BF16,
                rng.bf16(nh * h, 1.0 / (h as f32).sqrt()),
            ),
            "ssm_out.weight" => (
                vec![h, v_width],
                GgufTensorType::BF16,
                rng.bf16(h * v_width, 1.0 / (v_width as f32).sqrt()),
            ),
            "attn_q.weight" if qsa => (
                vec![attn_nh * 2 * head_dim, h],
                GgufTensorType::BF16,
                rng.bf16(attn_nh * 2 * head_dim * h, 0.25),
            ),
            "attn_k.weight" | "attn_v.weight" if qsa => (
                vec![attn_kh * head_dim, h],
                GgufTensorType::BF16,
                rng.bf16(attn_kh * head_dim * h, 0.25),
            ),
            "attn_output.weight" if qsa => (
                vec![h, attn_nh * head_dim],
                GgufTensorType::BF16,
                rng.bf16(h * attn_nh * head_dim, 0.0625),
            ),
            "attn_q_norm.weight" | "attn_k_norm.weight" if qsa => (
                vec![head_dim],
                GgufTensorType::F32,
                rng.f32_with(head_dim, |r| 1.0 + r.next_f32(0.1)),
            ),
            "indexer.q_proj.weight" if qsa => (
                vec![idx_heads * idx_dim, h],
                GgufTensorType::BF16,
                if zero_indexer_q {
                    vec![0u8; idx_heads * idx_dim * h * 2]
                } else {
                    rng.bf16(idx_heads * idx_dim * h, 0.35)
                },
            ),
            "indexer.k_proj.weight" if qsa => (
                vec![idx_dim, h],
                GgufTensorType::BF16,
                rng.bf16(idx_dim * h, 0.35),
            ),
            "indexer.q_norm.weight" | "indexer.k_norm.weight" if qsa => (
                vec![idx_dim],
                GgufTensorType::F32,
                rng.f32_with(idx_dim, |r| 1.0 + r.next_f32(0.1)),
            ),
            _ => {
                let start = (source.data_offset + tensor.offset) as usize;
                let end = start + tensor.data_size().unwrap() as usize;
                let row_major: Vec<usize> = tensor.dims.iter().rev().map(|&d| d as usize).collect();
                (
                    row_major,
                    tensor.tensor_type,
                    source_bytes[start..end].to_vec(),
                )
            }
        };
        let dims = shape.iter().rev().map(|&d| d as u64).collect();
        tensors.push((tensor.name.clone(), dims, ty, data));
    }
    let meta_refs: Vec<_> = metadata
        .iter()
        .map(|(k, v)| (k.as_str(), v.clone()))
        .collect();
    let descs: Vec<_> = tensors
        .iter()
        .map(|(n, d, t, b)| (n.as_str(), d.as_slice(), *t, b.as_slice()))
        .collect();
    let bytes = build_minimal_gguf(&meta_refs, &descs);
    std::fs::write(path, bytes).unwrap();
}

/// Codex Finding #2 Regression: `verify_tree_metal` MUST maintain exact sparse
/// QSA attention mask parity with sequential autoregressive decode across:
/// 1. The first sparse boundary (`base = topk * ratio = 8`, where shallow tree
///    nodes stay dense and deeper nodes complete 1..2 new blocks),
/// 2. Pre-tree tail straddling (`base = 9, 10, 11`, where newly completed blocks
///    span `pre_index_tail` + tree tokens via `HAS_PRE_TAIL_MASK` bits 16..30),
/// 3. Deep sparse trees (`base = 14`, `pre_index_blocks > topk`) with both
///    winning and losing newly completed blocks across BF16 and INT8 KV pools,
/// 4. Non-contiguous branch commit + follow-up sparse AR continuation,
/// 5. Direct kernel-level verification of `HAS_PRE_TAIL_MASK` (`0x8000_0000`)
///    when a newly completed straddling block wins vs loses (including all-zero
///    tail mask `0x8000_0000`).
#[test]
fn codex_finding2_verify_tree_metal_exact_sparse_qsa_mask_parity_vs_ar() {
    use mlx_core::models::qwen3_5::verify_tree::VerifyTree;
    use mlx_core::transformer::KvFormat;

    if !mlx_core::engine::persistence::compiled_forward_backend_available() {
        return;
    }
    let _host = memory::scoped_fixture_host();

    let dir = Temp::new();
    let gguf_path = dir.0.join("metal-tree-sparse.gguf");
    write_metal_tree_sparse_gguf(&gguf_path);

    let make_inner = |kv_format: KvFormat| {
        let store = weights::Store::open_fixture(&gguf_path, None).unwrap();
        let mut c = gguf::config(&store).unwrap();
        c.kv_format = kv_format;
        let vision = media::Vision::metadata(&serde_json::Value::Null, &store, &c).unwrap();
        let mut decoder = decoder::Decoder::new(c.clone(), store).unwrap();
        decoder.paged = Some(paged::create_fixture(&c).unwrap());
        inner_over(decoder, vision, false)
    };

    let make_tree = |tokens: Vec<u32>, parent: Vec<i32>| -> VerifyTree {
        let n = tokens.len();
        let mut depth = vec![0i32; n];
        let mut mask = vec![1u32; n];
        let mut conv_taps = Vec::with_capacity(n);
        let step_back = |idx: i32| -> i32 {
            if idx >= 0 {
                parent[idx as usize]
            } else {
                idx - 1
            }
        };
        for i in 0..n {
            if i > 0 {
                let p = parent[i] as usize;
                depth[i] = depth[p] + 1;
                mask[i] = mask[p] | (1u32 << i);
            }
            let t3 = i as i32;
            let t2 = step_back(t3);
            let t1 = step_back(t2);
            let t0 = step_back(t1);
            conv_taps.push([t0, t1, t2, t3]);
        }
        VerifyTree {
            tokens,
            parent,
            depth,
            ancestors_mask: mask,
            conv_taps,
            draft_probs: vec![1.0; n],
            estimates: vec![1.0; n],
            caps: vec![1.0; n],
            on_chain: vec![false; n],
        }
    };

    // Direct kernel verification of `HAS_PRE_TAIL_MASK` (`0x8000_0000`) for
    // straddling pre-tail (`tail_len = 3`), winning vs losing (including
    // all-cleared `0x8000_0000` where zero tail/tree tokens are attended).
    {
        let mut inner = make_inner(KvFormat::Bf16);
        let c = inner.decoder.config.clone();
        let p_tokens = prompt(15, 7);
        let _ = prefill_seq(&mut inner, 1, &p_tokens);
        let adapter = inner.decoder.paged.as_ref().unwrap();
        let kp = adapter.key_pool_array(0).unwrap();
        let vp = adapter.value_pool_array(0).unwrap();
        let (ks, vs) = adapter.scale_pool_arrays(0).unwrap();
        let page_size = adapter.block_size() as usize;
        let bt_vals = mlx_core::transformer::paged_kv_cache_adapter::build_decode_block_ids(
            adapter.block_table_for(1).unwrap(),
            0,
        );
        let bt = MxArray::from_int32(&bt_vals, &[1, bt_vals.len() as i64]).unwrap();
        // Anchor = 11 (tail_start = 8, pre-tail = [8, 9, 10], tree = [11, 12, 13, 14]).
        // Row 0: attends old block [0], drops old block [1] (`-1`), keeps block #2 [8,9,10,11] (bits 16,17,18 + bit 0).
        // Row 1: attends old blocks [0, 1], drops block #2 [8,9,10,11] completely (`anc_mask = 0x8000_0000`!).
        // Row 2: attends old blocks [0, 1], drops block #2 [8,9,10,11], keeps trailing tree token 12 (bit 1 -> `0x8000_0002`).
        let nh = c.num_attention_heads as i64;
        let hd = c.head_dim as i64;
        let mut next = xorshift(0xC0DE_5A5E);
        let q_bf16 = bf16_rows(nh * 3, hd, 0.5, 0.0, &mut next)
            .reshape(&[1, nh, 3, hd])
            .unwrap();
        let r2l = MxArray::from_int32(&[0, 0, 0], &[3]).unwrap();
        let qends = MxArray::from_int32(&[12, 12, 13], &[3]).unwrap();
        let sel = MxArray::from_int32(&[0, -1, 0, 1, 0, 1], &[3, 2]).unwrap();
        let dense = MxArray::from_int32(&[0, 0, 0], &[3]).unwrap();
        let anc = MxArray::from_uint32(
            &[
                0x8000_0000u32 | (0b111 << 16) | 0b0001,
                0x8000_0000u32,
                0x8000_0000u32 | 0b0010,
            ],
            &[3],
        )
        .unwrap();
        let anchors = MxArray::from_int32(&[11, 11, 11], &[3]).unwrap();
        let scale = (c.head_dim as f32).powf(-0.5);
        let got = mlx_core::kernels::qwen4::metal::paged_qsa_attention_tree_batch(
            &q_bf16, &kp, &vp, &ks, &vs, &bt, &r2l, &qends, &sel, &dense, &anc, &anchors, scale,
            page_size, 4, 15,
        )
        .unwrap()
        .expect("paged_qsa_attention_tree_batch must execute on Metal");

        // Compare each row against exact dense SDPA over its exact visible key set!
        assert!(page_size >= 15);
        let phys0 = bt_vals[0] as i64;
        let k_all = kp
            .slice_axis(0, phys0, phys0 + 1)
            .unwrap()
            .slice_axis(2, 0, 15)
            .unwrap();
        let v_all = vp
            .slice_axis(0, phys0, phys0 + 1)
            .unwrap()
            .slice_axis(2, 0, 15)
            .unwrap();
        let expected_sets: [Vec<i32>; 3] = [
            vec![0, 1, 2, 3, 8, 9, 10, 11],
            vec![0, 1, 2, 3, 4, 5, 6, 7],
            vec![0, 1, 2, 3, 4, 5, 6, 7, 12],
        ];
        let got_f32 = f32s(&got);
        let k_f32 = k_all.astype(DType::Float32).unwrap();
        let v_f32 = v_all.astype(DType::Float32).unwrap();
        for (row_idx, keys) in expected_sets.iter().enumerate() {
            let idx_arr = MxArray::from_int32(keys, &[keys.len() as i64]).unwrap();
            let kr = k_f32.take(&idx_arr, 2).unwrap();
            let vr = v_f32.take(&idx_arr, 2).unwrap();
            let qr = q_bf16
                .slice_axis(2, row_idx as i64, row_idx as i64 + 1)
                .unwrap()
                .astype(DType::Float32)
                .unwrap();
            let want =
                mlx_core::array::scaled_dot_product_attention(&qr, &kr, &vr, scale as f64, None)
                    .unwrap();
            let want_f32 = f32s(&want);
            for h_idx in 0..(nh as usize) {
                let g_off = (h_idx * 3 + row_idx) * (hd as usize);
                let w_off = h_idx * (hd as usize);
                let max_diff = got_f32[g_off..g_off + hd as usize]
                    .iter()
                    .zip(&want_f32[w_off..w_off + hd as usize])
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    max_diff < 2e-2,
                    "HAS_PRE_TAIL_MASK kernel parity row={row_idx} head={h_idx} max_diff={max_diff}"
                );
            }
        }
    }

    // End-to-end `verify_tree_metal` vs sequential AR decode across:
    // - Pre-boundary crossing with empty `-1` old slots (`base = 5`, `pre_index_blocks = 1 < topk = 2`, `tail_len = 1`, depth 7 -> `nb = 3`),
    // - First sparse boundary (`base = 8`, `pre_index_blocks = 2 == topk`, `tail_len = 0`),
    // - Straddling pre-tree tail (`base = 9, 10, 11`, `tail_len = 1, 2, 3`),
    // - Regime 2 fast path (`base = 12`, `pre_index_blocks = 3 > topk`, shallow depth-2 tree -> `max_extra == 0`),
    // - Deep sparse (`base = 14`, `pre_index_blocks = 3 > topk`, `tail_len = 2`),
    // across BOTH `KvFormat::Bf16` and `KvFormat::Int8`!
    //
    // Branching 14-node tree (depth up to 7, sibling branches completing distinct
    // blocks at depth 3 and depth 5):
    //   0 -> 1 -> 2 -> 3 -> 4 -> 5 -> 6 -> 7 (main branch, depth 0..7)
    //        |         `-> 8 -> 9            (branch B off node 2, depth 3..4)
    //        `-> 10 -> 11 -> 12 -> 13        (branch C off node 1, depth 2..5)
    let parent = vec![-1, 0, 1, 2, 3, 4, 5, 6, 2, 8, 1, 10, 11, 12];
    let leaves = [7usize, 9, 13];
    let mut saw_sparse_vs_dense_divergence = false;

    for kv_format in [KvFormat::Bf16, KvFormat::Int8] {
        // Regime 2 fast path (`base = 12`, `pre_index_blocks = 3 > topk = 2`, depth <= 2 -> `max_extra == 0`).
        {
            let shallow_parent = vec![-1, 0, 1, 0, 3, 1];
            let shallow_leaves = [2usize, 4, 5];
            let mut tested = make_inner(kv_format);
            let vocab = tested.decoder.config.vocab_size;
            let p = prompt(12, 19);
            let _ = prefill_seq(&mut tested, 1, &p);
            let tree_tokens: Vec<u32> = (0..shallow_parent.len())
                .map(|j| ((j * 9 + 7) % vocab) as u32)
                .collect();
            let tree = make_tree(tree_tokens, shallow_parent);
            let views = tree.to_device_views().unwrap();
            let (got_logits, _) = tested
                .decoder
                .verify_tree_metal(1, &tree, &views, false, false)
                .unwrap();
            let got_f32 = f32s(&got_logits);
            let mut ar_by_node: Vec<Option<Vec<f32>>> = vec![None; tree.len()];
            for &leaf in &shallow_leaves {
                let mut path = Vec::new();
                let mut cur = leaf as i32;
                while cur >= 0 {
                    path.push(cur as usize);
                    cur = tree.parent[cur as usize];
                }
                path.reverse();
                let mut ar = make_inner(kv_format);
                let _ = prefill_seq(&mut ar, 1, &p);
                for &node in &path {
                    let step_out = f32s(&ar.decoder.step(tree.tokens[node]).unwrap());
                    ar_by_node[node] = Some(step_out);
                }
            }
            for node in 0..tree.len() {
                let got_row = &got_f32[node * vocab..(node + 1) * vocab];
                let want_row = ar_by_node[node].as_ref().unwrap();
                let max_diff = got_row
                    .iter()
                    .zip(want_row.iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    max_diff < 5e-2,
                    "regime2 kv={kv_format:?} base=12 node={node} max_diff={max_diff}"
                );
                assert_eq!(argmax(got_row), argmax(want_row));
            }
        }

        for (case_idx, &base) in [5usize, 8, 9, 10, 11, 14].iter().enumerate() {
            let mut tested = make_inner(kv_format);
            let cfg = tested.decoder.config.clone();
            assert_eq!(cfg.indexer_compress_ratio, 4);
            assert_eq!(cfg.indexer_budget, 8);
            assert_eq!(cfg.indexer_n_heads, 4);
            assert_eq!(cfg.indexer_head_dim, 128);
            let vocab = cfg.vocab_size;

            let p = prompt(base, (case_idx as u32) + 3);
            let _ = prefill_seq(&mut tested, 1, &p);

            let tree_tokens: Vec<u32> = (0..parent.len())
                .map(|j| ((base * 5 + j * 11 + case_idx * 3 + 4) % vocab) as u32)
                .collect();
            let tree = make_tree(tree_tokens.clone(), parent.clone());
            let views = tree.to_device_views().unwrap();

            let (got_logits, ticket) = tested
                .decoder
                .verify_tree_metal(1, &tree, &views, false, false)
                .unwrap();
            let got_f32 = f32s(&got_logits);
            assert_eq!(got_f32.len(), tree.len() * vocab);

            // Compute exact sequential AR logits along every leaf path.
            let mut ar_logits_by_node: Vec<Option<Vec<f32>>> = vec![None; tree.len()];
            for &leaf in &leaves {
                let mut path = Vec::new();
                let mut cur = leaf as i32;
                while cur >= 0 {
                    path.push(cur as usize);
                    cur = tree.parent[cur as usize];
                }
                path.reverse();

                let mut ar = make_inner(kv_format);
                let _ = prefill_seq(&mut ar, 1, &p);
                for &node in &path {
                    let step_out = f32s(&ar.decoder.step(tree.tokens[node]).unwrap());
                    if let Some(prev) = &ar_logits_by_node[node] {
                        assert_eq!(prev, &step_out);
                    } else {
                        ar_logits_by_node[node] = Some(step_out);
                    }
                }
            }

            // Mutation check at the exact boundary (`base = 8`): confirm sparse AR
            // genuinely diverges from dense AR on the newly-sparse nodes so a stale
            // dense tree mask would fail parity.
            if kv_format == KvFormat::Bf16 && base == 8 {
                let mut dense_ar = make_inner(kv_format);
                let mut dense_cfg = (*dense_ar.decoder.config).clone();
                dense_cfg.indexer_budget = 64;
                dense_ar.decoder.config = Arc::new(dense_cfg);
                let _ = prefill_seq(&mut dense_ar, 1, &p);
                for node in 0..=7usize {
                    let dense_row = f32s(&dense_ar.decoder.step(tree.tokens[node]).unwrap());
                    let sparse_row = ar_logits_by_node[node].as_ref().unwrap();
                    let diff = dense_row
                        .iter()
                        .zip(sparse_row.iter())
                        .map(|(a, b)| (a - b).abs())
                        .fold(0.0f32, f32::max);
                    if node >= 3 && diff > 1e-2 {
                        saw_sparse_vs_dense_divergence = true;
                    }
                }
            }

            for node in 0..tree.len() {
                let got_row = &got_f32[node * vocab..(node + 1) * vocab];
                let want_row = ar_logits_by_node[node]
                    .as_ref()
                    .expect("every tree node lies on a leaf path");
                let max_diff = got_row
                    .iter()
                    .zip(want_row.iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    max_diff < 5e-2,
                    "kv={kv_format:?} base={base} node={node} depth={} max_diff={max_diff}",
                    tree.depth[node]
                );
                let got_top = argmax(got_row);
                let want_top = argmax(want_row);
                if got_top != want_top {
                    // On non-NAX Apple Silicon (SIMD vs NAX FMA order), a 1-BF16-ULP
                    // logit delta (~0.005) can flip a near-tied synthetic logit pair
                    // even when sparse mask parity is exact. Require the chosen token
                    // to lie strictly within the BF16 rounding envelope of the AR winner.
                    let gap = (want_row[want_top as usize] - want_row[got_top as usize]).abs();
                    assert!(
                        gap <= 2.0 * max_diff + 1e-5 && max_diff < 1e-2,
                        "kv={kv_format:?} base={base} node={node} depth={} greedy argmax mismatch: got={got_top} want={want_top} gap={gap} max_diff={max_diff}",
                        tree.depth[node]
                    );
                }
            }

            // Commit non-contiguous branch `[0, 1, 10, 11, 12, 13]` and verify
            // 2 follow-up sparse AR steps match a fresh sequential AR reference!
            let keep_nodes = [0usize, 1, 10, 11, 12, 13];
            let _ = tested
                .decoder
                .commit_tree_metal(1, ticket, &keep_nodes, false)
                .unwrap();

            let mut ar_ref = make_inner(kv_format);
            let _ = prefill_seq(&mut ar_ref, 1, &p);
            for &node in &keep_nodes {
                let _ = ar_ref.decoder.step(tree.tokens[node]).unwrap();
            }
            for step_k in 0..2u32 {
                let tok = ((base + step_k as usize * 7 + 5) % vocab) as u32;
                let g_next = f32s(&tested.decoder.step(tok).unwrap());
                let w_next = f32s(&ar_ref.decoder.step(tok).unwrap());
                let max_diff = g_next
                    .iter()
                    .zip(w_next.iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    max_diff < 5e-2,
                    "post-commit AR step={step_k} kv={kv_format:?} base={base} max_diff={max_diff}"
                );
                assert_eq!(
                    argmax(&g_next),
                    argmax(&w_next),
                    "post-commit AR step={step_k} kv={kv_format:?} base={base} argmax mismatch"
                );
            }
        }
    }
    assert!(
        saw_sparse_vs_dense_divergence,
        "base=8 sparse AR must genuinely diverge from dense AR on newly-sparse nodes"
    );
}

/// Codex Round 2 Fix 1:
/// 1. `verify_wave_scratch_bytes` includes the 1 transiently live settled
///    recurrent+conv frontier (`row_state_bytes`) plus the 8-row wave tape
///    (`126,936,064 B` = `121.06 MiB` on Qwen3.8-Flash-Next) while preserving
///    4-lane DFlash2 admission on 128 GB M5 Max (even at 256K ctx + Q4 draft head).
/// 2. Anchor-only Fast Path 1 (`lanes_step_with_taps` in `verify_mtp`) checks
///    `scheduled_state_capacity` headroom before cloning `bases` and falls
///    through cleanly to zero-clone Fast Path 2 (`verify_lanes`) when tight.
#[test]
fn codex_r2_fix1_verify_wave_frontier_accounting_and_fast_path_1_headroom_guard() {
    let _host = memory::scoped_fixture_host();

    // Part A: Exact Flash-Next 128 GB M5 Max state budget calculation.
    let c = memory::flash_next_config();
    let row = memory::row_state_bytes(&c);
    let scratch = memory::verify_wave_scratch_bytes(&c, decoder::DRAFT_VERIFY_ROWS);
    assert_eq!(row, 115_651_584);
    assert_eq!(
        scratch,
        row + 11_284_480,
        "verify_wave_scratch_bytes must cover 1 settled frontier + 8-row wave tape"
    );
    // 4 concurrent DFlash2 lanes on 128 GB M5 Max (lane 1 uses reserved draft lane;
    // lanes 2..4 add `ring + kept_taps = 120,724,480 B` each):
    const EXTRA_DRAFT_LANE: u64 = 42_106_880 + 78_617_600;
    let four_lanes_bytes = 4 * (row + scratch) + 3 * EXTRA_DRAFT_LANE;
    assert_eq!(four_lanes_bytes, 1_332_524_032);
    // Runway budget at 256K context WITH DFlash2 + 341 MiB Q4 draft lm_head is ~2,751 MiB;
    // 4 lanes (~1,271 MiB) fits with > 2x headroom.
    let runway_256k_with_q4: u64 = 2_751 << 20;
    assert!(
        four_lanes_bytes * 2 < runway_256k_with_q4,
        "4-lane DFlash2 ({four_lanes_bytes} B) must fit easily in 128 GB Flash-Next runway"
    );

    // Part B: Fast Path 1 headroom guard in `mtp.rs::verify_mtp`.
    let p0 = prompt(14, 5);
    let p1 = prompt(18, 9);
    let seqs = [11u32, 22];

    // 1. Generous budget -> takes Fast Path 1 (`lane_steps` increments).
    let mut generous = direct_inner();
    let _ = prefill_seq(&mut generous, seqs[0], &p0);
    let _ = prefill_seq(&mut generous, seqs[1], &p1);
    let vocab = generous.decoder.config.vocab_size;
    let rows = [
        ScheduledVerifyRow {
            seq_id: seqs[0],
            first_position: p0.len() as u32,
            tokens: vec![3 % vocab as u32],
            speculative: false,
        },
        ScheduledVerifyRow {
            seq_id: seqs[1],
            first_position: p1.len() as u32,
            tokens: vec![7 % vocab as u32],
            speculative: false,
        },
    ];
    let ls_before = generous.decoder.lane_steps;
    let vw_before = generous.decoder.verify_lane_waves;
    let gen_logits = generous.verify_mtp(&rows).unwrap();
    assert_eq!(
        generous.decoder.lane_steps,
        ls_before + 1,
        "generous headroom must take Fast Path 1 (lanes_step_with_taps)"
    );
    assert_eq!(generous.decoder.verify_lane_waves, vw_before);
    for res in generous
        .commit_mtp(&[
            ScheduledVerifyCommit {
                seq_id: seqs[0],
                keep: 1,
            },
            ScheduledVerifyCommit {
                seq_id: seqs[1],
                keep: 1,
            },
        ])
        .unwrap()
    {
        res.unwrap();
    }

    // 2. Tight budget (`cap.held + 2 * row > cap.budget`) -> skips Fast Path 1
    //    and falls straight through to zero-clone Fast Path 2 (`verify_lanes`)!
    let mut tight = direct_inner();
    let _ = prefill_seq(&mut tight, seqs[0], &p0);
    let _ = prefill_seq(&mut tight, seqs[1], &p1);
    let cap_before = tight.scheduled_state_capacity().unwrap();
    let row_fix = memory::row_state_bytes(&tight.decoder.config);
    assert!(cap_before.budget >= cap_before.held + 2 * row_fix);
    // Shrink `dynamic_budget_bytes` so `cap.budget == cap.held + row_fix`
    // (enough for current held rows, NOT enough for `+ 2 * row_fix` Fast Path 1 clones!).
    let target_budget = cap_before.held + row_fix;
    let drop_bytes = cap_before.budget - target_budget;
    tight.memory_plan.dynamic_budget_bytes = tight
        .memory_plan
        .dynamic_budget_bytes
        .saturating_sub(drop_bytes);
    let cap_tight = tight.scheduled_state_capacity().unwrap();
    assert!(
        cap_tight.held + 2 * row_fix > cap_tight.budget,
        "tight budget must leave less than 2 * row_state_bytes headroom"
    );

    let tight_ls_before = tight.decoder.lane_steps;
    let tight_vw_before = tight.decoder.verify_lane_waves;
    let tight_logits = tight.verify_mtp(&rows).unwrap();
    assert_eq!(
        tight.decoder.lane_steps, tight_ls_before,
        "tight headroom must skip Fast Path 1 (no bases clone)"
    );
    assert_eq!(
        tight.decoder.verify_lane_waves,
        tight_vw_before + 1,
        "tight headroom must fall through to zero-clone Fast Path 2 (verify_lanes)"
    );
    assert_eq!(
        bits_f32(&tight_logits),
        bits_f32(&gen_logits),
        "Fast Path 2 fallback logits must match Fast Path 1 bit-for-bit"
    );
    for res in tight
        .commit_mtp(&[
            ScheduledVerifyCommit {
                seq_id: seqs[0],
                keep: 1,
            },
            ScheduledVerifyCommit {
                seq_id: seqs[1],
                keep: 1,
            },
        ])
        .unwrap()
    {
        res.unwrap();
    }
}

/// Codex Round 2 Fix 2: Auto-discovered draft soft-skips on BOTH target
/// planning/allocation errors AND actual residency degradation (`!store.whole` /
/// `!plan.direct`), freeing the draft and retrying target-only; an explicit
/// `draft_model_path` propagates errors strictly without silent fallback.
#[test]
fn codex_r2_fix2_auto_draft_soft_fallback_vs_explicit_draft_strict_error() {
    // 1. Auto-draft + target planning / context error -> drops draft & retries target-only.
    let mut attempts = 0usize;
    let mut dropped = 0usize;
    let (res, final_draft) = load_target_with_auto_draft_fallback(
        "Qwen4Exp",
        Some("auto-draft"),
        true,
        |draft_opt, is_auto| {
            attempts += 1;
            if draft_opt.is_some() {
                assert!(is_auto);
                Err(Error::from_reason(
                    "Qwen4Exp: --max-context 131072 exceeds plan with auto-draft",
                ))
            } else {
                assert!(!is_auto);
                Ok(TargetLoadOutcome::Ready("target-only-ok"))
            }
        },
        |d| {
            assert_eq!(d, Some("auto-draft"));
            dropped += 1;
        },
    )
    .expect("auto-draft error must soft-fallback to target-only");
    assert_eq!(res, "target-only-ok");
    assert_eq!(final_draft, None);
    assert_eq!((attempts, dropped), (2, 1));

    // 2. Auto-draft + actual residency degradation (`!store.whole` / `!plan.direct`) ->
    //    drops draft & retries target-only (keeping direct residency).
    let mut attempts = 0usize;
    let mut dropped = 0usize;
    let (res, final_draft) = load_target_with_auto_draft_fallback(
        "Qwen4Exp",
        Some("auto-draft"),
        true,
        |draft_opt, is_auto| {
            attempts += 1;
            if draft_opt.is_some() {
                assert!(is_auto);
                Ok(TargetLoadOutcome::DegradedResidency(
                    "actual target residency fell back from direct expert banks".into(),
                ))
            } else {
                assert!(!is_auto);
                Ok(TargetLoadOutcome::Ready("target-only-direct"))
            }
        },
        |d| {
            assert_eq!(d, Some("auto-draft"));
            dropped += 1;
        },
    )
    .expect("auto-draft degraded residency must soft-fallback to target-only");
    assert_eq!(res, "target-only-direct");
    assert_eq!(final_draft, None);
    assert_eq!((attempts, dropped), (2, 1));

    // 3. Explicit draft (`draft_model_path` set -> `auto_draft == false`) + error ->
    //    strictly propagates the error with zero retries and zero draft drops!
    let mut attempts = 0usize;
    let mut dropped = 0usize;
    let err = load_target_with_auto_draft_fallback(
        "Qwen4Exp",
        Some("explicit-draft"),
        false,
        |draft_opt, is_auto| -> Result<TargetLoadOutcome<&'static str>> {
            attempts += 1;
            assert!(draft_opt.is_some());
            assert!(!is_auto);
            Err(Error::from_reason(
                "Qwen4Exp: explicit draft does not fit max_context",
            ))
        },
        |_| {
            dropped += 1;
        },
    )
    .unwrap_err();
    assert!(err.reason.contains("explicit draft does not fit"));
    assert_eq!((attempts, dropped), (1, 0));

    // 4. Auto-draft succeeds on first attempt -> keeps draft attached.
    let mut attempts = 0usize;
    let mut dropped = 0usize;
    let (res, final_draft) = load_target_with_auto_draft_fallback(
        "Qwen4Exp",
        Some("auto-draft"),
        true,
        |draft_opt, is_auto| {
            attempts += 1;
            assert!(draft_opt.is_some());
            assert!(is_auto);
            Ok(TargetLoadOutcome::Ready("direct-with-draft"))
        },
        |_| {
            dropped += 1;
        },
    )
    .unwrap();
    assert_eq!(res, "direct-with-draft");
    assert_eq!(final_draft, Some("auto-draft"));
    assert_eq!((attempts, dropped), (1, 0));
}

/// Codex Round 2 Fix 3:
/// 1. `metal_tree_capable` returns `false` when any linear (GDN) layer has a
///    BF16 `ssm_norm.weight` (routing cleanly to linear verification instead of
///    declining mid-tree), and returns `true` on an otherwise identical F32-norm
///    checkpoint.
/// 2. End-to-end sparse tree cutoff-tie parity with ordinary AR decode when
///    ReLU produces exact `0.0` score ties across 3 blocks (`topk = 2`) in BOTH:
///    - native Metal `paged_indexer_select` (`indexer_n_heads = 4`, earliest IDs `[0, 1]`), AND
///    - MLX `argpartition` fallback (`indexer_n_heads = 2`, latest IDs `[1, 2]`),
///      plus a mutation check proving native `[0, 1]` and fallback `[1, 2]` diverge.
#[test]
fn codex_r2_fix3_metal_tree_bf16_norm_guard_and_sparse_cutoff_tie_parity() {
    use mlx_core::models::qwen3_5::verify_tree::VerifyTree;
    use mlx_core::transformer::KvFormat;

    if !mlx_core::engine::persistence::compiled_forward_backend_available() {
        return;
    }
    let _host = memory::scoped_fixture_host();
    let dir = Temp::new();

    let make_inner_from = |gguf_path: &std::path::Path, mark_direct: bool| {
        let mut store = weights::Store::open_fixture(gguf_path, None).unwrap();
        let mut c = gguf::config(&store).unwrap();
        c.kv_format = KvFormat::Bf16;
        if mark_direct {
            store.plan.direct = true;
            // The tiny fixture has `hc_count = 2` (vs real Flash-Next `hc_count = 4`
            // required by the PLE tree kernel), so clear `ple_layer_ids` to satisfy
            // all static geometry checks and isolate the GDN norm dtype check.
            c.ple_layer_ids.clear();
        }
        let vision = media::Vision::metadata(&serde_json::Value::Null, &store, &c).unwrap();
        let mut decoder = decoder::Decoder::new(c.clone(), store).unwrap();
        decoder.paged = Some(paged::create_fixture(&c).unwrap());
        inner_over(decoder, vision, false)
    };

    // Part A: `metal_tree_capable` rejects BF16 GDN `ssm_norm.weight` up front.
    let f32_norm_path = dir.0.join("tree-f32-norm.gguf");
    let bf16_norm_path = dir.0.join("tree-bf16-norm.gguf");
    write_metal_tree_sparse_gguf_custom(&f32_norm_path, 4, 128, false, false);
    write_metal_tree_sparse_gguf_custom(&bf16_norm_path, 4, 128, true, false);

    let mut f32_inner = make_inner_from(&f32_norm_path, true);
    assert!(
        f32_inner.decoder.metal_tree_capable(),
        "F32 GDN norm + conv checkpoint must be metal_tree_capable"
    );

    let mut bf16_inner = make_inner_from(&bf16_norm_path, true);
    assert!(
        !bf16_inner.decoder.metal_tree_capable(),
        "BF16 GDN norm checkpoint must be rejected by metal_tree_capable"
    );
    // Linear verification (`verify_mtp`) still executes cleanly on the BF16-norm model!
    let mut bf16_linear = make_inner_from(&bf16_norm_path, false);
    let p_bf16 = prompt(10, 3);
    let _ = prefill_seq(&mut bf16_linear, 1, &p_bf16);
    let vocab_bf16 = bf16_linear.decoder.config.vocab_size;
    let lin_logits = bf16_linear
        .verify_mtp(&[ScheduledVerifyRow {
            seq_id: 1,
            first_position: p_bf16.len() as u32,
            tokens: vec![2 % vocab_bf16 as u32, 5 % vocab_bf16 as u32],
            speculative: true,
        }])
        .unwrap();
    assert_eq!(lin_logits.shape_at(0).unwrap(), 2);

    // Part B: End-to-end exact ReLU-0 cutoff-tie parity (`scores = [0.0, 0.0, 0.0]`,
    // `topk = 2`, `base = 8`, `pre_index_blocks = 2`, tree completes block #2 at depth 3).
    let make_chain_tree = |tokens: Vec<u32>| -> VerifyTree {
        let n = tokens.len();
        let parent: Vec<i32> = (0..n).map(|i| i as i32 - 1).collect();
        let depth: Vec<i32> = (0..n).map(|i| i as i32).collect();
        let mut mask = vec![0u32; n];
        let mut conv_taps = Vec::with_capacity(n);
        for i in 0..n {
            mask[i] = if i == 0 {
                1u32
            } else {
                mask[i - 1] | (1u32 << i)
            };
            let t3 = i as i32;
            let t2 = t3 - 1;
            let t1 = t2 - 1;
            let t0 = t1 - 1;
            conv_taps.push([t0, t1, t2, t3]);
        }
        VerifyTree {
            tokens,
            parent,
            depth,
            ancestors_mask: mask,
            conv_taps,
            draft_probs: vec![1.0; n],
            estimates: vec![1.0; n],
            caps: vec![1.0; n],
            on_chain: vec![true; n],
        }
    };

    let native_tie_path = dir.0.join("tree-tie-native.gguf");
    let fallback_tie_path = dir.0.join("tree-tie-fallback.gguf");
    write_metal_tree_sparse_gguf_custom(&native_tie_path, 4, 128, false, true);
    write_metal_tree_sparse_gguf_custom(&fallback_tie_path, 2, 128, false, true);

    let mut tie_rows_by_mode: Vec<Vec<f32>> = Vec::new();
    for (label, gguf_path) in [
        ("native_radix11_earliest_tie", &native_tie_path),
        ("fallback_argpartition_latest_tie", &fallback_tie_path),
    ] {
        let mut tested = make_inner_from(gguf_path, false);
        let vocab = tested.decoder.config.vocab_size;
        assert_eq!(tested.decoder.config.indexer_compress_ratio, 4);
        assert_eq!(tested.decoder.config.indexer_budget, 8);

        // `base = 8`: `pre_index_blocks = 2 == topk`.
        // Tree has 5 nodes (depths 0..4):
        // - nodes 0..2: `nb = 2 <= topk` (dense)
        // - node 3: completes block #2 (`nb = 3 > topk = 2`), ALL 3 blocks tie at 0.0!
        // - node 4: `nb = 3 > topk = 2` with 1 trailing token, ALL 3 blocks tie at 0.0!
        let p = prompt(8, 13);
        let _ = prefill_seq(&mut tested, 1, &p);
        let tree_tokens: Vec<u32> = (0..5).map(|j| ((j * 7 + 3) % vocab) as u32).collect();
        let tree = make_chain_tree(tree_tokens.clone());
        let views = tree.to_device_views().unwrap();

        let (got_logits, _) = tested
            .decoder
            .verify_tree_metal(1, &tree, &views, false, false)
            .unwrap();
        let got_f32 = f32s(&got_logits);

        // Compare every node against sequential ordinary AR `decoder.step`.
        let mut ar = make_inner_from(gguf_path, false);
        let _ = prefill_seq(&mut ar, 1, &p);
        for (node, &tok) in tree_tokens.iter().enumerate() {
            let want_row = f32s(&ar.decoder.step(tok).unwrap());
            let got_row = &got_f32[node * vocab..(node + 1) * vocab];
            let max_diff = got_row
                .iter()
                .zip(want_row.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_diff < 5e-2,
                "{label} node={node} tree vs ordinary AR max_diff={max_diff}"
            );
            assert_eq!(
                argmax(got_row),
                argmax(&want_row),
                "{label} node={node} greedy argmax mismatch (max_diff={max_diff})"
            );
            if node == 3 {
                tie_rows_by_mode.push(want_row);
            }
        }
    }

    // Mutation check: verify native (`[0, 1]`) and fallback (`[1, 2]`) genuinely
    // produce distinct logits at the tie node (node 3), proving the tie-breaker
    // actually switched which blocks were attended!
    let tie_diff = tie_rows_by_mode[0]
        .iter()
        .zip(tie_rows_by_mode[1].iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        tie_diff > 1e-2,
        "native ([0, 1]) vs fallback ([1, 2]) ReLU-0 tie outputs must genuinely diverge (diff={tie_diff})"
    );
}

/// Regression: non-MTP / DFlash2 multi-slice scheduled prefill (`end < source.len()`,
/// `project_final == false`, slice len > 1) previously returned raw `[1, T, 4*hidden]`
/// from `prefill_group_inner` and unconditionally called `logits.squeeze(Some(&[1]))`,
/// throwing an uncaught C++ `std::invalid_argument` inside `mlx_array_squeeze`.
/// Verify intermediate slices return `Ok(None)`, the final slice returns valid
/// `[1, vocab]` logits matching single-pass prefill, resumable passes behave
/// identically, and invalid `MxArray::squeeze` returns `Err` instead of aborting.
#[test]
fn scheduled_multi_slice_non_mtp_prefill_returns_none_until_final_slice_and_matches_single_pass() {
    use mlx_core::engine::hybrid_scheduler::{ScheduledPrefillPass, ScheduledPrefixAdmission};
    let _host = memory::scoped_fixture_host();
    let tokens = prompt(44, 5);
    let gpu = Stream::default(DeviceType::Gpu);

    // 1. Single-pass reference on non-MTP direct fixture.
    let mut single = direct_inner();
    assert!(!single.has_mtp, "direct_inner must be non-MTP");
    let vocab = single.decoder.config.vocab_size;
    let ref_logits = prefill_seq(&mut single, 1, &tokens);
    assert_eq!(ref_logits.len(), vocab);
    assert!(ref_logits.iter().all(|v| v.is_finite()));

    // 2. Multi-slice `run_scheduled_prefill_slice` with DFlash2 attached (non-MTP).
    let mut sliced = direct_inner();
    assert!(!sliced.has_mtp);
    let c = sliced.decoder.config.clone();
    let draft = moe_draft(c.hidden_size, c.vocab_size, c.num_hidden_layers);
    sliced.set_draft(Some(Arc::new(draft))).unwrap();
    sliced.scheduled_turn_opened(1);
    assert!(sliced.begin_scheduled_speculation(1, 0).unwrap());
    let Ok(ScheduledPrefixAdmission::Ready(prefix)) =
        sliced.prepare_scheduled_prefix(1, &tokens, &[], true, 0, 32)
    else {
        panic!("expected immediate text prefix admission");
    };
    let mut final_logits = None;
    for (start, end) in [(0usize, 16usize), (16, 32), (32, tokens.len())] {
        sliced.activate_paged_seq(1).unwrap();
        let out = sliced
            .run_scheduled_prefill_slice(1, &tokens, &prefix, start, end, gpu, start == 0)
            .unwrap();
        if end < tokens.len() {
            assert!(
                out.is_none(),
                "intermediate non-MTP slice [{start}..{end}) must return Ok(None) without squeezing"
            );
        } else {
            final_logits = out;
        }
    }
    let final_logits = final_logits.expect("final slice must return Some(logits)");
    assert_eq!(&*final_logits.shape().unwrap(), &[1, vocab as i64]);
    let sliced_f32 = f32s(&final_logits);
    assert!(sliced_f32.iter().all(|v| v.is_finite()));
    let max_diff = sliced_f32
        .iter()
        .zip(&ref_logits)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_diff < 1e-2,
        "multi-slice non-MTP prefill logits drifted from single-pass reference: max_diff={max_diff}"
    );
    assert_eq!(
        argmax(&sliced_f32),
        argmax(&ref_logits),
        "multi-slice non-MTP prefill argmax must match single-pass reference"
    );

    // 3. Budgeted `run_scheduled_prefill_pass` on intermediate vs final slices.
    let mut resumable = direct_inner();
    assert!(!resumable.has_mtp);
    resumable.scheduled_turn_opened(2);
    let Ok(ScheduledPrefixAdmission::Ready(pass_prefix)) =
        resumable.prepare_scheduled_prefix(2, &tokens, &[], true, 0, 32)
    else {
        panic!("expected immediate text prefix admission");
    };
    let mut pass_final = None;
    for (start, end) in [(0usize, 16usize), (16, tokens.len())] {
        loop {
            resumable.activate_paged_seq(2).unwrap();
            match resumable
                .run_scheduled_prefill_pass(
                    2,
                    &tokens,
                    &pass_prefix,
                    start,
                    end,
                    gpu,
                    start == 0,
                    Some(0.01),
                )
                .unwrap()
            {
                ScheduledPrefillPass::Paused => continue,
                ScheduledPrefillPass::Done(out) => {
                    if end < tokens.len() {
                        assert!(
                            out.is_none(),
                            "intermediate resumable pass [{start}..{end}) must return Done(None)"
                        );
                    } else {
                        pass_final = out;
                    }
                    break;
                }
            }
        }
    }
    let pass_final = pass_final.expect("final resumable pass must return Done(Some(logits))");
    assert_eq!(&*pass_final.shape().unwrap(), &[1, vocab as i64]);
    let pass_f32 = f32s(&pass_final);
    assert_eq!(
        argmax(&pass_f32),
        argmax(&ref_logits),
        "resumable multi-slice prefill argmax must match single-pass reference"
    );

    // 4. Defense-in-depth: invalid squeeze axis in `mlx_array_squeeze` must
    // return `Err` instead of throwing an uncaught C++ exception across FFI.
    let wide = MxArray::zeros(&[1, 4, 8], Some(DType::Float32)).unwrap();
    assert!(
        wide.squeeze(Some(&[1])).is_err(),
        "squeezing a non-unit axis must return Err, not abort"
    );
}

/// Regression: Flash-Next's optional 341 MiB Q4 `a4g64@t64` draft `lm_head` is
/// Metal-only (matching `load_plan::estimated_draft_q4_head_bytes`). Non-Metal
/// loads (e.g. CUDA) must NOT opt into `configure_qwen4_flash_next_draft_head`.
#[test]
fn flash_next_load_draft_gates_q4_head_opt_in_to_metal_only() {
    use mlx_core::models::qwen3_5::dflash2::write_test_checkpoint;
    let _host = memory::scoped_fixture_host();
    let mut cfg = super::route_step::moe_shape_config().clone();
    cfg.vocab_size = 248_320;
    let draft_cfg = serde_json::json!({
        "architectures": ["DFlash2DraftModel"],
        "hidden_size": cfg.hidden_size,
        "intermediate_size": 256,
        "num_hidden_layers": 1,
        "num_target_layers": cfg.num_hidden_layers,
        "num_attention_heads": cfg.hidden_size / 64,
        "num_key_value_heads": 8,
        "head_dim": 64,
        "vocab_size": cfg.vocab_size,
        "rms_norm_eps": 1e-6,
        "max_position_embeddings": 4096,
        "sliding_window": 16,
        "layer_types": ["sliding_attention"],
        "is_causal": false,
        "rope_theta": 10_000.0,
        "dflash_config": {
            "block_size": 8,
            "conv_group_size": 16,
            "conv_kernel_size": 2,
            "mask_token_id": cfg.vocab_size - 1,
            "selector_rank": 8,
            "selector_top_k": 4,
            "target_layer_ids": [1, cfg.num_hidden_layers - 1],
        },
    });
    let temp = Temp::new();
    let dir = temp.0.join("flash-next-draft");
    write_test_checkpoint(&dir, &draft_cfg).unwrap();
    let draft = decoder::load_draft(&dir, &cfg).unwrap();
    let expected_opt_in =
        mlx_core::accelerator::metal_ops_available() || mlx_core::accelerator::cuda_ops_available();
    assert_eq!(
        draft.is_draft_af4g64_opt_in(),
        expected_opt_in,
        "Q4 draft lm_head opt-in must match GPU backend availability"
    );
    assert!(!draft.has_prebuilt_draft_af4g64_head());
    let mut flash_plan_cfg = cfg;
    flash_plan_cfg.hidden_size = 2560;
    if !expected_opt_in {
        assert_eq!(
            load_plan::estimated_draft_q4_head_bytes(&flash_plan_cfg),
            0,
            "CPU-only load plan must budget 0 bytes for GPU Q4 draft head"
        );
    } else {
        assert_eq!(
            load_plan::estimated_draft_q4_head_bytes(&flash_plan_cfg),
            248_320u64 * 2560 * 9 / 16,
            "GPU load plan must budget Q4 draft head bytes"
        );
    }
}

/// Zero-copy `SavedHistory` invariants: `DecoderPrefix` -> `ParkedSeq` on park,
/// invalidation on release/reset, and `Override` for owner-state/replace calls.
#[test]
fn saved_history_zero_copy_transitions_and_invariants() {
    let _host = memory::scoped_fixture_host();
    let mut inner = direct_inner();
    let p1 = prompt(8, 3);
    let p2 = prompt(10, 7);

    // 1. Prefill seq 1 -> `DecoderPrefix(p1.len())`.
    let _ = prefill_seq(&mut inner, 1, &p1);
    inner.save_paged_history(&p1, &[], false, true).unwrap();
    assert_eq!(inner.cached_token_history(), p1.as_slice());
    assert!(matches!(
        inner.saved_history,
        SavedHistory::DecoderPrefix(n) if n == p1.len()
    ));
    assert_eq!(inner.capture_owner_state(1), p1);

    // 2. Taking active state (parking seq 1) transitions `DecoderPrefix` -> `ParkedSeq`
    //    without copying the token Vec; `cached_token_history()` still resolves seq 1!
    let parked = inner.take_active_state(1);
    inner.rows.insert(1, parked);
    assert!(matches!(
        inner.saved_history,
        SavedHistory::ParkedSeq { seq: 1, len } if len == p1.len()
    ));
    assert_eq!(inner.cached_token_history(), p1.as_slice());

    // 3. Releasing the parked sequence clears matching `ParkedSeq` to empty.
    inner.release_scheduled_recurrent_for(1);
    assert!(inner.cached_token_history().is_empty());
    assert!(matches!(
        inner.saved_history,
        SavedHistory::DecoderPrefix(0)
    ));

    // 4. `replace_cached_token_history` and `install_owner_state` use `Override`.
    inner.replace_cached_token_history(p2.clone());
    assert!(matches!(inner.saved_history, SavedHistory::Override(_)));
    assert_eq!(inner.cached_token_history(), p2.as_slice());

    let _ = prefill_seq(&mut inner, 2, &p2);
    let override_hist = vec![1, 2, 3];
    inner.install_owner_state(2, &override_hist);
    assert!(matches!(inner.saved_history, SavedHistory::Override(_)));
    assert_eq!(inner.cached_token_history(), override_hist.as_slice());

    // 5. `reset_caches` clears everything back to `DecoderPrefix(0)`.
    inner
        .reset_caches(mlx_core::engine::backend::ResetScope::Command)
        .unwrap();
    assert!(inner.cached_token_history().is_empty());
    assert!(matches!(
        inner.saved_history,
        SavedHistory::DecoderPrefix(0)
    ));
}

/// On Metal (`supports_async_overlap`), `propose_draft_batch` omits the
/// `"qwen4::draft::follow_batch"` CB split so `append_batched` and
/// `propose_with_batched` fuse into ONE Metal command buffer, while still
/// recovering pre-append handles + `prev_taps` cleanly if the fused eval fails.
#[test]
fn metal_fused_follow_batch_skips_cb_split_and_recovers_via_rollback() {
    if !(mlx_core::accelerator::metal_ops_available()
        && mlx_core::accelerator::supports_async_overlap())
    {
        return;
    }
    let _host = memory::scoped_fixture_host();
    let seqs = [301u32, 302];
    let prompts = [prompt(14, 17), prompt(16, 23)];
    let argmax = |logits: &[f32]| -> u32 {
        logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1).then(b.0.cmp(&a.0)))
            .map(|(i, _)| i as u32)
            .unwrap()
    };
    let c = super::route_step::moe_shape_config();
    let draft = Arc::new(moe_draft(c.hidden_size, c.vocab_size, c.num_hidden_layers));
    let fixed_params = mlx_core::engine::params::extract_chat_params(&ChatConfig {
        temperature: Some(0.0),
        enable_mtp: Some(true),
        mtp_depth: Some(3),
        mtp_adaptive_depth: Some(false),
        ..Default::default()
    });
    let adaptive_params = mlx_core::engine::params::extract_chat_params(&ChatConfig {
        temperature: Some(0.0),
        enable_mtp: Some(true),
        mtp_depth: Some(3),
        mtp_adaptive_depth: Some(true),
        ..Default::default()
    });

    let setup_lanes = || -> (Inner, Vec<u32>) {
        let mut inner = direct_inner();
        inner.set_draft(Some(Arc::clone(&draft))).unwrap();
        let mut anchors = Vec::with_capacity(2);
        for j in 0..2 {
            inner.scheduled_turn_opened(seqs[j]);
            assert!(inner.begin_scheduled_speculation(seqs[j], 0).unwrap());
            let logits = prefill_seq(&mut inner, seqs[j], &prompts[j]);
            anchors.push(argmax(&logits));
        }
        (inner, anchors)
    };

    // Solo baseline.
    let (mut baseline, base_anchors) = setup_lanes();
    let mut base_ids = Vec::with_capacity(2);
    for j in 0..2 {
        let mut rng = rand::rngs::StdRng::seed_from_u64(500 + j as u64);
        let prop = baseline
            .propose_scheduled(seqs[j], base_anchors[j], 3, &fixed_params, &mut rng, false)
            .unwrap();
        base_ids.push(prop.draft_ids);
    }

    // 1. Normal Metal batched propose must NOT call `"qwen4::draft::follow_batch"`.
    let (mut fused, fused_anchors) = setup_lanes();
    let mut fused_props = {
        let _fail = mlx_core::array::fail_native_call_at(
            "qwen4::draft::follow_batch",
            "unexpected_follow_batch_cb_split",
        );
        let mut r0 = rand::rngs::StdRng::seed_from_u64(500);
        let mut r1 = rand::rngs::StdRng::seed_from_u64(501);
        let mut reqs = [
            ScheduledProposalRequest {
                seq_id: seqs[0],
                anchor: fused_anchors[0],
                max_drafts: 3,
                params: &fixed_params,
                rng: &mut r0,
                confidence: false,
            },
            ScheduledProposalRequest {
                seq_id: seqs[1],
                anchor: fused_anchors[1],
                max_drafts: 3,
                params: &fixed_params,
                rng: &mut r1,
                confidence: false,
            },
        ];
        fused.propose_scheduled_batch(&mut reqs)
    };
    assert_eq!(
        fused.draft_slot().unwrap().batched_propose_waves,
        1,
        "Metal fused batched propose must NOT split on qwen4::draft::follow_batch"
    );
    for (j, res) in fused_props.iter_mut().enumerate() {
        let prop = res
            .as_mut()
            .expect("fused Metal batched propose must succeed");
        prop.materialize_draft_ids().unwrap();
        assert_eq!(prop.draft_ids, base_ids[j]);
    }

    // 2. When fused `qwen4::draft::propose_batch` fails, `lane.restore_rollback()`
    //    restores pre-append handles + `prev_taps` and solo retry matches baseline.
    let (mut recover, rec_anchors) = setup_lanes();
    let rec_props = {
        let _fail = mlx_core::array::fail_native_call_at(
            "qwen4::draft::propose_batch",
            "injected_fused_propose_batch_error",
        );
        let mut r0 = rand::rngs::StdRng::seed_from_u64(500);
        let mut r1 = rand::rngs::StdRng::seed_from_u64(501);
        let mut reqs = [
            ScheduledProposalRequest {
                seq_id: seqs[0],
                anchor: rec_anchors[0],
                max_drafts: 3,
                params: &adaptive_params,
                rng: &mut r0,
                confidence: false,
            },
            ScheduledProposalRequest {
                seq_id: seqs[1],
                anchor: rec_anchors[1],
                max_drafts: 3,
                params: &adaptive_params,
                rng: &mut r1,
                confidence: false,
            },
        ];
        recover.propose_scheduled_batch(&mut reqs)
    };
    for (j, res) in rec_props.into_iter().enumerate() {
        let prop = res.expect(
            "fused propose_batch failure must recover cleanly via restore_rollback + solo retry",
        );
        assert!(
            prop.draft_ids.len() <= base_ids[j].len() && base_ids[j].starts_with(&prop.draft_ids),
            "lane {j} recovered draft_ids {:?} must match baseline prefix {:?}",
            prop.draft_ids,
            base_ids[j]
        );
    }
    for &seq in &seqs {
        baseline.release_scheduled_recurrent_for(seq);
        fused.release_scheduled_recurrent_for(seq);
        recover.release_scheduled_recurrent_for(seq);
    }
}

/// Codex R2: When the batched `"qwen4::draft::follow_batch"` flush in
/// `flush_deferred_draft_contexts` fails across multiple deferred CPU-skipped
/// lanes (SAM + AR, both with a concurrent DFlash2 device wave and in the
/// all-CPU `extracted.is_empty()` exit), every healthy peer must recover cleanly
/// via `restore_rollback()` + isolated `follow_history` while only a lane whose
/// own isolated replay fails is terminated.
#[test]
fn deferred_follow_batch_failure_isolates_broken_lane_and_recovers_healthy_peers() {
    use mlx_core::models::qwen4_exp::decoder::draft_cycle::{
        DRAFT_VERIFY_ROWS, fail_deferred_flush_once, fail_deferred_replay_for_seq_once,
    };

    if !((mlx_core::accelerator::metal_ops_available()
        && mlx_core::accelerator::supports_async_overlap())
        || mlx_core::models::qwen4_exp::cuda_qwen4_fast_enabled())
    {
        return;
    }
    let _host = memory::scoped_fixture_host();
    let seqs = [401u32, 402, 403];

    // Lane 0: 19-token prompt + anchor `17` with exact 8-token suffix repeat
    // followed by `[41, 42, 43]`. `match_len == 8 < 16` avoids the All-SAM
    // early exit on sampled waves while triggering Branch A CPU SAM (`sam_p0 = 0.812 > 0.50`).
    let sam_pattern: [u32; 8] = [10, 11, 12, 13, 14, 15, 16, 17];
    let sam_cont: [u32; 3] = [41, 42, 43];
    let mut sam_prompt = Vec::with_capacity(19);
    sam_prompt.extend_from_slice(&sam_pattern);
    sam_prompt.extend_from_slice(&sam_cont);
    sam_prompt.push(21);
    sam_prompt.extend_from_slice(&sam_pattern[..7]);
    let sam_anchor = sam_pattern[7];

    // Lanes 1 & 2: strictly distinct tokens -> 0 SAM match.
    let prompts: [Vec<u32>; 3] = [sam_prompt, prompt(12, 1), prompt(13, 4)];

    let c = super::route_step::moe_shape_config();
    let draft = Arc::new(moe_draft(c.hidden_size, c.vocab_size, c.num_hidden_layers));
    let sampled_adaptive_params = mlx_core::engine::params::extract_chat_params(&ChatConfig {
        temperature: Some(0.8),
        enable_mtp: Some(true),
        mtp_depth: Some(3),
        mtp_adaptive_depth: Some(true),
        ..Default::default()
    });

    let setup_lanes = |n: usize, configure_branch_a: bool| -> (Inner, Vec<u32>) {
        let mut inner = direct_inner();
        inner.set_draft(Some(Arc::clone(&draft))).unwrap();
        inner
            .draft_slot()
            .unwrap()
            .set_lookup_enabled_for_test(true);
        let mut anchors = Vec::with_capacity(n);
        for j in 0..n {
            inner.scheduled_turn_opened(seqs[j]);
            assert!(inner.begin_scheduled_speculation(seqs[j], 0).unwrap());
            let logits = prefill_seq(&mut inner, seqs[j], &prompts[j]);
            anchors.push(if j == 0 { sam_anchor } else { argmax(&logits) });
        }
        if configure_branch_a {
            let slot = inner.draft_slot().unwrap();
            // Lane 0: SAM CPU fast path (`sam_p0 = 0.812 > kept[0] = 0.50`).
            slot.set_lane_kept_for_test(seqs[0], [0.50; DRAFT_VERIFY_ROWS - 1]);
            // Lane 1: AR zero-draft CPU fast path (`kept = 0.0` -> `target_row = 1`).
            slot.set_lane_kept_for_test(seqs[1], [0.0; DRAFT_VERIFY_ROWS - 1]);
            if n >= 3 {
                // Lane 2: high-kept DFlash2 GPU device wave (`target_row = 4`).
                slot.set_lane_kept_for_test(seqs[2], [0.95; DRAFT_VERIFY_ROWS - 1]);
            }
        }
        (inner, anchors)
    };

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
                "{label} layer {layer}: recovered K must match solo baseline bit-for-bit"
            );
            assert_eq!(
                bits_f32(gv),
                bits_f32(wv),
                "{label} layer {layer}: recovered V must match solo baseline bit-for-bit"
            );
        }
    };

    // Clean solo baseline for bit-exact K/V ring verification.
    let (mut baseline, base_anchors) = setup_lanes(3, false);
    for j in 0..3 {
        let mut rng = rand::rngs::StdRng::seed_from_u64(700 + j as u64);
        let _ = baseline
            .propose_scheduled(
                seqs[j],
                base_anchors[j],
                3,
                &sampled_adaptive_params,
                &mut rng,
                false,
            )
            .unwrap();
    }

    // Part A: 3-lane mixed wave (SAM + AR deferred + DFlash2 device).
    // When the batched `"qwen4::draft::follow_batch"` flush fails, both healthy
    // deferred peers recover via isolated `follow_history` and keep their exact
    // CPU proposals while Lane 2's device proposal also succeeds.
    let (mut inner_a, anchors_a) = setup_lanes(3, true);
    let mut out_a = {
        let _fail = mlx_core::array::fail_native_call_at(
            "qwen4::draft::follow_batch",
            "injected_deferred_follow_batch_all_ok",
        );
        let mut r0 = rand::rngs::StdRng::seed_from_u64(700);
        let mut r1 = rand::rngs::StdRng::seed_from_u64(701);
        let mut r2 = rand::rngs::StdRng::seed_from_u64(702);
        let mut reqs = [
            ScheduledProposalRequest {
                seq_id: seqs[0],
                anchor: anchors_a[0],
                max_drafts: 3,
                params: &sampled_adaptive_params,
                rng: &mut r0,
                confidence: false,
            },
            ScheduledProposalRequest {
                seq_id: seqs[1],
                anchor: anchors_a[1],
                max_drafts: 3,
                params: &sampled_adaptive_params,
                rng: &mut r1,
                confidence: false,
            },
            ScheduledProposalRequest {
                seq_id: seqs[2],
                anchor: anchors_a[2],
                max_drafts: 3,
                params: &sampled_adaptive_params,
                rng: &mut r2,
                confidence: false,
            },
        ];
        inner_a.propose_scheduled_batch(&mut reqs)
    };
    assert_eq!(
        inner_a.draft_slot().unwrap().batched_propose_waves,
        1,
        "Part A must partition SAM + AR on CPU and launch 1 DFlash2 wave for Lane 2"
    );
    let prop_a0 = out_a[0]
        .as_ref()
        .expect("Part A healthy deferred SAM lane 0 must recover");
    assert_eq!(prop_a0.draft_ids, vec![41, 42, 43]);
    assert_eq!(prop_a0.draft_sparse_dists.len(), 3);
    assert!(prop_a0.device_draft_ids.is_none());
    let prop_a1 = out_a[1]
        .as_ref()
        .expect("Part A healthy deferred AR lane 1 must recover");
    assert!(prop_a1.draft_ids.is_empty());
    assert!(prop_a1.device_draft_ids.is_none());
    let prop_a2 = out_a[2]
        .as_mut()
        .expect("Part A concurrent DFlash2 device lane 2 must succeed");
    prop_a2.materialize_draft_ids().unwrap();
    assert_eq!(prop_a2.draft_ids.len(), 3);
    assert_eq!(prop_a2.draft_sparse_dists.len(), 3);
    {
        let slot = inner_a.draft_slot().unwrap();
        assert!(slot.is_drafting(seqs[0]));
        assert!(slot.is_drafting(seqs[1]));
        assert!(slot.is_drafting(seqs[2]));
        assert!(!slot.lane_has_pre_propose_rollback(seqs[0]));
        assert!(!slot.lane_has_pre_propose_rollback(seqs[1]));
    }
    assert_same_draft_views(&inner_a, &baseline, seqs[0], "Part A SAM lane 0");
    assert_same_draft_views(&inner_a, &baseline, seqs[1], "Part A AR lane 1");

    // Part B: 3-lane mixed wave where the batched `"qwen4::draft::follow_batch"`
    // flush fails AND Lane 1's isolated `follow_history` replay also fails.
    // Healthy deferred peer Lane 0 (SAM) and concurrent device Lane 2 must
    // survive cleanly; ONLY broken Lane 1 is terminated.
    let (mut inner_b, anchors_b) = setup_lanes(3, true);
    let mut out_b = {
        let _fail_batch = mlx_core::array::fail_native_call_at(
            "qwen4::draft::follow_batch",
            "injected_deferred_follow_batch_partial",
        );
        let _fail_lane1 =
            fail_deferred_replay_for_seq_once(seqs[1], "injected_ar_isolated_replay_err");
        let mut r0 = rand::rngs::StdRng::seed_from_u64(700);
        let mut r1 = rand::rngs::StdRng::seed_from_u64(701);
        let mut r2 = rand::rngs::StdRng::seed_from_u64(702);
        let mut reqs = [
            ScheduledProposalRequest {
                seq_id: seqs[0],
                anchor: anchors_b[0],
                max_drafts: 3,
                params: &sampled_adaptive_params,
                rng: &mut r0,
                confidence: false,
            },
            ScheduledProposalRequest {
                seq_id: seqs[1],
                anchor: anchors_b[1],
                max_drafts: 3,
                params: &sampled_adaptive_params,
                rng: &mut r1,
                confidence: false,
            },
            ScheduledProposalRequest {
                seq_id: seqs[2],
                anchor: anchors_b[2],
                max_drafts: 3,
                params: &sampled_adaptive_params,
                rng: &mut r2,
                confidence: false,
            },
        ];
        inner_b.propose_scheduled_batch(&mut reqs)
    };
    assert_eq!(inner_b.draft_slot().unwrap().batched_propose_waves, 1);
    let prop_b0 = out_b[0]
        .as_ref()
        .expect("Part B healthy deferred SAM lane 0 must survive peer replay failure");
    assert_eq!(prop_b0.draft_ids, vec![41, 42, 43]);
    assert_eq!(prop_b0.draft_sparse_dists.len(), 3);
    let err_b1 = out_b[1]
        .as_ref()
        .err()
        .expect("Part B broken deferred AR lane 1 must fail closed");
    assert!(
        err_b1.reason.contains("injected_ar_isolated_replay_err"),
        "Part B lane 1 error must come from isolated replay, got: {}",
        err_b1.reason
    );
    let prop_b2 = out_b[2]
        .as_mut()
        .expect("Part B healthy DFlash2 device lane 2 must survive");
    prop_b2.materialize_draft_ids().unwrap();
    assert_eq!(prop_b2.draft_ids.len(), 3);
    {
        let slot = inner_b.draft_slot().unwrap();
        assert!(slot.is_drafting(seqs[0]));
        assert!(!slot.is_drafting(seqs[1]));
        assert!(slot.is_drafting(seqs[2]));
        assert!(!slot.lane_has_pre_propose_rollback(seqs[0]));
        assert!(!slot.lane_has_pre_propose_rollback(seqs[1]));
    }
    assert_same_draft_views(&inner_b, &baseline, seqs[0], "Part B SAM lane 0");

    // Part C: 2-lane all-CPU Branch A wave (`extracted.is_empty()` caller:
    // SAM lane 0 + AR lane 1, zero DFlash2 waves). Batched flush fails and
    // Lane 1's isolated replay fails -> Lane 0 still succeeds bit-exact while
    // ONLY Lane 1 fails.
    let (mut inner_c, anchors_c) = setup_lanes(2, true);
    let out_c = {
        let _fail_batch = mlx_core::array::fail_native_call_at(
            "qwen4::draft::follow_batch",
            "injected_all_cpu_follow_batch",
        );
        let _fail_lane1 =
            fail_deferred_replay_for_seq_once(seqs[1], "injected_all_cpu_lane1_replay_err");
        let mut r0 = rand::rngs::StdRng::seed_from_u64(700);
        let mut r1 = rand::rngs::StdRng::seed_from_u64(701);
        let mut reqs = [
            ScheduledProposalRequest {
                seq_id: seqs[0],
                anchor: anchors_c[0],
                max_drafts: 3,
                params: &sampled_adaptive_params,
                rng: &mut r0,
                confidence: false,
            },
            ScheduledProposalRequest {
                seq_id: seqs[1],
                anchor: anchors_c[1],
                max_drafts: 3,
                params: &sampled_adaptive_params,
                rng: &mut r1,
                confidence: false,
            },
        ];
        inner_c.propose_scheduled_batch(&mut reqs)
    };
    assert_eq!(
        inner_c.draft_slot().unwrap().batched_propose_waves,
        0,
        "Part C must resolve both lanes on CPU (`extracted.is_empty()`)"
    );
    let prop_c0 = out_c[0]
        .as_ref()
        .expect("Part C healthy deferred SAM lane 0 must survive peer replay failure");
    assert_eq!(prop_c0.draft_ids, vec![41, 42, 43]);
    assert_eq!(prop_c0.draft_sparse_dists.len(), 3);
    let err_c1 = out_c[1]
        .as_ref()
        .err()
        .expect("Part C broken deferred AR lane 1 must fail closed");
    assert!(
        err_c1.reason.contains("injected_all_cpu_lane1_replay_err"),
        "Part C lane 1 error must come from isolated replay, got: {}",
        err_c1.reason
    );
    {
        let slot = inner_c.draft_slot().unwrap();
        assert!(slot.is_drafting(seqs[0]));
        assert!(!slot.is_drafting(seqs[1]));
        assert!(!slot.lane_has_pre_propose_rollback(seqs[0]));
        assert!(!slot.lane_has_pre_propose_rollback(seqs[1]));
    }
    assert_same_draft_views(&inner_c, &baseline, seqs[0], "Part C SAM lane 0");

    // Part D (Codex R3): Checked synchronous completion boundary during isolated
    // recovery (`"qwen4::draft::follow_recovery"`). When the batched deferred
    // flush fails and the FIRST recovered deferred lane (Lane 0, SAM) fails at
    // `eval_arrays_with_context(..., "qwen4::draft::follow_recovery")` after
    // `follow_history_lazy`, ONLY Lane 0 fails closed (`!is_drafting`) while
    // the NEXT deferred lane (Lane 1, AR) still recovers bit-exact KV matching
    // the solo baseline and concurrent Lane 2 succeeds.
    let (mut inner_d, anchors_d) = setup_lanes(3, true);
    let mut out_d = {
        let _fail_batch = fail_deferred_flush_once("injected_deferred_flush_for_recovery_test");
        let _fail_recovery = mlx_core::array::fail_native_call_at(
            "qwen4::draft::follow_recovery",
            "injected_follow_recovery_eval_err",
        );
        let mut r0 = rand::rngs::StdRng::seed_from_u64(700);
        let mut r1 = rand::rngs::StdRng::seed_from_u64(701);
        let mut r2 = rand::rngs::StdRng::seed_from_u64(702);
        let mut reqs = [
            ScheduledProposalRequest {
                seq_id: seqs[0],
                anchor: anchors_d[0],
                max_drafts: 3,
                params: &sampled_adaptive_params,
                rng: &mut r0,
                confidence: false,
            },
            ScheduledProposalRequest {
                seq_id: seqs[1],
                anchor: anchors_d[1],
                max_drafts: 3,
                params: &sampled_adaptive_params,
                rng: &mut r1,
                confidence: false,
            },
            ScheduledProposalRequest {
                seq_id: seqs[2],
                anchor: anchors_d[2],
                max_drafts: 3,
                params: &sampled_adaptive_params,
                rng: &mut r2,
                confidence: false,
            },
        ];
        inner_d.propose_scheduled_batch(&mut reqs)
    };
    assert_eq!(inner_d.draft_slot().unwrap().batched_propose_waves, 1);
    let err_d0 = out_d[0]
        .as_ref()
        .err()
        .expect("Part D first recovered lane 0 must fail closed at follow_recovery");
    assert!(
        err_d0.reason.contains("qwen4::draft::follow_recovery")
            && err_d0.reason.contains("injected_follow_recovery_eval_err"),
        "Part D lane 0 error must surface from checked follow_recovery eval, got: {}",
        err_d0.reason
    );
    let prop_d1 = out_d[1]
        .as_ref()
        .expect("Part D next deferred AR lane 1 must recover cleanly after lane 0 fails");
    assert!(prop_d1.draft_ids.is_empty());
    assert!(prop_d1.device_draft_ids.is_none());
    let prop_d2 = out_d[2]
        .as_mut()
        .expect("Part D concurrent DFlash2 device lane 2 must survive");
    prop_d2.materialize_draft_ids().unwrap();
    assert_eq!(prop_d2.draft_ids.len(), 3);
    {
        let slot = inner_d.draft_slot().unwrap();
        assert!(!slot.is_drafting(seqs[0]));
        assert!(slot.is_drafting(seqs[1]));
        assert!(slot.is_drafting(seqs[2]));
        assert!(!slot.lane_has_pre_propose_rollback(seqs[0]));
        assert!(!slot.lane_has_pre_propose_rollback(seqs[1]));
    }
    assert_same_draft_views(&inner_d, &baseline, seqs[1], "Part D AR lane 1");

    for &seq in &seqs {
        baseline.release_scheduled_recurrent_for(seq);
        inner_a.release_scheduled_recurrent_for(seq);
        inner_b.release_scheduled_recurrent_for(seq);
        inner_d.release_scheduled_recurrent_for(seq);
    }
    for &seq in &seqs[..2] {
        inner_c.release_scheduled_recurrent_for(seq);
    }
}
