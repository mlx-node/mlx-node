use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use mlx_core::array::MxArray;
use mlx_core::engine::backend::{
    ChatBackend, ChunkSink, PagedBackend, ThinkingSetup, TurnOutput, WholeTurnArgs,
};
use mlx_core::engine::hybrid_scheduler::{
    HybridSchedulerBackend, ScheduledPrefixAdmission, scheduler_max_num_seqs_for,
};
use mlx_core::engine::persistence::paged_kv_backend_available;
use mlx_core::engine::plan::{
    DecoderPlan, MediaInputs, SpeculativeKind, TurnPath, TurnPlan, TurnRequest,
};
use mlx_core::engine::types::{ChatConfig, ChatStreamChunk};
use mlx_core::models::nemotron_h::config::NemotronHConfig;
use mlx_core::models::nemotron_h::mamba2::Mamba2State;
use mlx_core::models::nemotron_h::model::{
    NemotronHInner, PREFILL_CANCELLED, chunk_aligned_prefill_slices, configured_paged_pool_plan,
    mamba_state_reusable, mtp_history_drop_last, reserve_configured_paged_pool,
};
use mlx_core::stream::{DeviceType, Stream};
use mlx_core::tokenizer::Qwen3Tokenizer;
use mlx_core::transformer::paged_kv_cache_adapter::{PagedKVCacheAdapter, SeqId};
use napi::bindgen_prelude::{Error, Result};

mod scheduler_tests {
    use super::*;

    /// Tiny hybrid config: mamba(0) + moe(1) + attention(2), dense bf16
    /// weights (random init), paged adapter ON.
    fn tiny_paged_config() -> NemotronHConfig {
        NemotronHConfig {
            vocab_size: 32,
            hidden_size: 256,
            num_hidden_layers: 3,
            num_attention_heads: 2,
            num_key_value_heads: 1,
            // Real checkpoint head_dim 128 (the generic batched paged route);
            // the mamba head_dim is a separate config field and stays tiny.
            head_dim: 128,
            max_position_embeddings: 512,
            layer_norm_epsilon: 1e-5,
            layers_block_type: vec![
                "linear_attention".into(),
                "moe".into(),
                "full_attention".into(),
            ],
            mamba_num_heads: 2,
            mamba_head_dim: 2,
            ssm_state_size: 2,
            n_groups: 1,
            conv_kernel: 4,
            chunk_size: 4,
            time_step_min: 0.001,
            time_step_limit: None,
            n_routed_experts: 4,
            num_experts_per_tok: 1,
            routed_scaling_factor: 1.0,
            norm_topk_prob: true,
            intermediate_size: 6,
            moe_shared_expert_intermediate_size: 8,
            eos_token_ids: vec![2],
            mtp_layers_block_type: Vec::new(),
            n_mtp_layers: 0,
            paged_cache_memory_mb: Some(256),
            paged_block_size: Some(16),
            use_block_paged_cache: Some(true),
        }
    }

    /// Greedy pick with PRODUCTION tie-break semantics: the FIRST maximal index.
    /// NOT `Iterator::max_by`, which returns the LAST — every lane this is an oracle
    /// for (`mx::argmax`, the compiled greedy sampler, the MTP accept gate) keeps the
    /// smaller index, and real ties made `max_by` report a phantom divergence.
    fn argmax(vec: &[f32]) -> usize {
        let mut best = 0usize;
        for (i, v) in vec.iter().enumerate() {
            if *v > vec[best] {
                best = i;
            }
        }
        best
    }

    /// The tiny fixture's MoE layer is built with quantized (uint8) expert backends;
    /// install deterministic dense bf16 stacks so the gather kernels run.
    fn install_dense_moe(inner: &mut NemotronHInner) -> Result<()> {
        let h = inner.config.hidden_size as i64;
        let e = inner.config.n_routed_experts as i64;
        let inter = inner.config.intermediate_size as i64;
        let up: Vec<f32> = (0..e * inter * h)
            .map(|i| ((i as f32) * 0.017) % 1.0 - 0.5)
            .collect();
        let down: Vec<f32> = (0..e * h * inter)
            .map(|i| ((i as f32) * 0.031) % 1.0 - 0.5)
            .collect();
        let up_w =
            MxArray::from_float32(&up, &[e, inter, h])?.astype(mlx_core::array::DType::BFloat16)?;
        let down_w = MxArray::from_float32(&down, &[e, h, inter])?
            .astype(mlx_core::array::DType::BFloat16)?;
        let moe = inner.layers[1]
            .moe_mut()
            .ok_or_else(|| Error::from_reason("fixture layer 1 must be MoE"))?;
        moe.experts.set_dense(&up_w, &down_w)
    }

    #[test]
    fn tiny_paged_pool_reports_nonzero_allocated_bytes() {
        let inner = NemotronHInner::new(tiny_paged_config()).expect("inner builds");
        let Some(adapter) = inner.paged_adapter.as_ref() else {
            eprintln!("skipping (no Metal backend)");
            return;
        };
        let pool_bytes = adapter
            .pool_allocated_bytes()
            .expect("paged pool byte accounting");
        assert!(
            pool_bytes > 0,
            "paged pool must report its private Metal bytes so load_with_thread can register_pool"
        );
    }

    #[test]
    fn uncapped_config_does_not_reserve_a_configured_pool() {
        let mut config = tiny_paged_config();
        config.paged_cache_memory_mb = None;
        let before = mlx_core::cache_limit::coordinator().registered_pool_bytes();
        let guard = reserve_configured_paged_pool(&config).expect("uncapped plan");
        assert!(
            guard.is_none(),
            "uncapped loads must leave reservation to the adaptive CAS path"
        );
        assert_eq!(
            mlx_core::cache_limit::coordinator().registered_pool_bytes(),
            before
        );
    }

    #[test]
    fn configured_pool_is_reserved_before_metal_alloc() {
        let config = tiny_paged_config();
        let Some(plan) = configured_paged_pool_plan(&config).expect("plan") else {
            eprintln!("skipping (no Metal backend or paged gated off)");
            return;
        };
        let before = mlx_core::cache_limit::coordinator().registered_pool_bytes();
        let guard = reserve_configured_paged_pool(&config)
            .expect("reserve")
            .expect("configured pool must register");
        assert_eq!(
            mlx_core::cache_limit::coordinator()
                .registered_pool_bytes()
                .saturating_sub(before),
            plan.pool_bytes + mlx_paged_attn::RESTORE_STAGING_BYTES,
            "configured KV and restore-staging reservations must be visible before Inner::new allocates"
        );
        let inner = NemotronHInner::new(config).expect("inner builds");
        let adapter = inner
            .paged_adapter
            .as_ref()
            .expect("configured plan existed so the adapter must build");
        assert_eq!(
            adapter
                .pool_allocated_bytes()
                .expect("paged pool byte accounting"),
            plan.pool_bytes
        );
        drop(guard);
    }

    /// Pure-function gate on the prefill break-set: no internal boundary inside a
    /// Mamba-2 chunk, and every slice at most `slice_tokens` long.
    #[test]
    fn chunk_aligned_prefill_slices_never_split_a_chunk() {
        let cases: &[(u32, u32, u32, u32)] = &[
            // Cold start: the 2048 grid from 0 lands on chunk multiples.
            (0, 3000, 2048, 128),
            // Warm partial-prefix hit at a non-chunk-multiple boundary.
            (112, 2160, 2048, 128),
            (112, 4096, 2048, 128),
            // Sub-chunk ranges.
            (0, 64, 2048, 128),
            (112, 140, 2048, 128),
            // Exact multiples.
            (128, 1280, 2048, 128),
            // A valid checkpoint may declare a different chunk_size.
            (0, 3000, 2048, 256),
            (112, 2160, 2048, 256),
            (256, 1280, 2048, 256),
            // chunk_size that does NOT divide the slice grid.
            (0, 3000, 2048, 192),
            (192, 2240, 2048, 192),
        ];
        for &(start, end, slice_tokens, chunk_size) in cases {
            let slices = chunk_aligned_prefill_slices(start, end, slice_tokens, chunk_size);
            assert!(!slices.is_empty(), "{start}..{end} must produce slices");
            assert_eq!(
                slices[0].0, start,
                "first slice starts at the effective prefix"
            );
            assert_eq!(slices.last().unwrap().1, end, "last slice reaches the end");
            for (i, &(s, e)) in slices.iter().enumerate() {
                assert!(s < e, "slice {i} of {start}..{end} is degenerate: {s}..{e}");
                assert!(
                    e - s <= slice_tokens,
                    "slice {i} of {start}..{end} exceeds the token budget: {} > {slice_tokens}",
                    e - s
                );
                // Every boundary except the very first start (which the family
                // cannot move) must be a chunk multiple.
                if i > 0 || s % chunk_size == 0 {
                    assert!(
                        s % chunk_size == 0,
                        "slice {i} of {start}..{end} starts inside a chunk: {s} % {chunk_size} != 0"
                    );
                }
            }
        }
    }

    /// The mamba-state-reuse predicate only fires for a strict extension of
    /// the exact saved history at the cached-prefix boundary.
    #[test]
    fn mamba_state_reusable_requires_exact_extension() {
        let history = [1u32, 2, 3];
        // Exact-owner continuation, prefix hit at the full history length.
        assert!(mamba_state_reusable(&[1, 2, 3, 4], &history, 3));
        // Cold start: never reusable.
        assert!(!mamba_state_reusable(&[1, 2, 3, 4], &history, 0));
        // Partial/foreign hit below the history length.
        assert!(!mamba_state_reusable(&[1, 2, 3, 4], &history, 2));
        // Divergent prompt.
        assert!(!mamba_state_reusable(&[1, 2, 9], &history, 3));
        // Empty history.
        assert!(!mamba_state_reusable(&[1], &[], 0));
    }
    /// Stacking and row-slicing a Mamba2State is an identity round trip.
    #[test]
    fn mamba_state_stack_rows_and_row_round_trip() {
        if !paged_kv_backend_available() {
            eprintln!("skipping (no Metal backend)");
            return;
        }
        let s1 = Mamba2State {
            conv: MxArray::from_float32(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[1, 3, 2]).unwrap(),
            ssm: MxArray::from_float32(&[0.1, 0.2, 0.3, 0.4], &[1, 2, 1, 2]).unwrap(),
        };
        let s2 = Mamba2State {
            conv: MxArray::from_float32(&[7.0, 8.0, 9.0, 10.0, 11.0, 12.0], &[1, 3, 2]).unwrap(),
            ssm: MxArray::from_float32(&[0.5, 0.6, 0.7, 0.8], &[1, 2, 1, 2]).unwrap(),
        };
        let stacked = Mamba2State::stack_rows(&[&s1, &s2]).expect("stack");
        assert_eq!(stacked.conv.shape().unwrap().to_vec(), vec![2, 3, 2]);
        assert_eq!(stacked.ssm.shape().unwrap().to_vec(), vec![2, 2, 1, 2]);
        let r1 = stacked.row(0).expect("row 0");
        let r2 = stacked.row(1).expect("row 1");
        assert_eq!(
            r1.conv.to_float32().unwrap().to_vec(),
            s1.conv.to_float32().unwrap().to_vec()
        );
        assert_eq!(
            r1.ssm.to_float32().unwrap().to_vec(),
            s1.ssm.to_float32().unwrap().to_vec()
        );
        assert_eq!(
            r2.conv.to_float32().unwrap().to_vec(),
            s2.conv.to_float32().unwrap().to_vec()
        );
        assert_eq!(
            r2.ssm.to_float32().unwrap().to_vec(),
            s2.ssm.to_float32().unwrap().to_vec()
        );
    }
    /// Batched N=2 decode is T=0-identical to two serial decodes. The batched==serial
    /// equivalence gate for the mamba stack/scatter, the batched paged attention
    /// kernels, and the MoE routing over [N,1,H].
    #[test]
    fn batched_decode_equals_serial_t0() {
        if !paged_kv_backend_available() {
            eprintln!("skipping (no Metal backend)");
            return;
        }
        // Weight initialization must not inherit another test's random
        // stream: a different tiny model can put two logits across a
        // batched/serial reduction near-tie. Keep this parity fixture fixed.
        unsafe { mlx_sys::mlx_seed(0) };
        let cfg = tiny_paged_config();
        let mut inner = NemotronHInner::new(cfg).expect("inner builds");
        assert!(
            inner.paged_adapter.is_some(),
            "gate requires the paged adapter"
        );
        install_dense_moe(&mut inner).expect("install dense experts");

        let prompt_a: Vec<u32> = vec![1, 5, 9, 3];
        let prompt_b: Vec<u32> = vec![2, 7, 11, 4];
        let stream = Stream::default(DeviceType::Gpu);

        // ---- serial oracle: prefill + one decode per request ----
        let prefix_a = inner
            .prime_prefix_state_for(1, &prompt_a, &[], 101, false)
            .expect("prime a");
        let prefix_b = inner
            .prime_prefix_state_for(2, &prompt_b, &[], 102, false)
            .expect("prime b");
        inner.activate_paged_seq(1).expect("activate a");
        let _ = inner
            .paged_prefill(&prompt_a, &prefix_a, stream)
            .expect("prefill a");
        inner.activate_paged_seq(2).expect("activate b");
        let _ = inner
            .paged_prefill(&prompt_b, &prefix_b, stream)
            .expect("prefill b");

        inner.activate_paged_seq(1).expect("activate a2");
        let ser_a = inner
            .run_paged_decode_step(12)
            .expect("serial decode a")
            .to_float32()
            .unwrap()
            .to_vec();
        inner.activate_paged_seq(2).expect("activate b2");
        let ser_b = inner
            .run_paged_decode_step(13)
            .expect("serial decode b")
            .to_float32()
            .unwrap()
            .to_vec();
        let tok_a = argmax(&ser_a);
        let tok_b = argmax(&ser_b);

        // ---- batched: reset both requests and replay the SAME decode ----
        // Cold restart with fresh salts so the second prefill cannot hit the
        // allocator's prefix cache and take a different arithmetic path.
        inner.park_active_scheduled_caches().unwrap();
        inner.reset_scheduled_caches_for(1).unwrap();
        inner.reset_scheduled_caches_for(2).unwrap();
        {
            let adapter = inner.paged_adapter.as_mut().expect("adapter");
            let _ = adapter.release_request_for(1);
            let _ = adapter.release_request_for(2);
        }
        let prefix_a = inner
            .prime_prefix_state_for(1, &prompt_a, &[], 201, false)
            .expect("re-prime a");
        let prefix_b = inner
            .prime_prefix_state_for(2, &prompt_b, &[], 202, false)
            .expect("re-prime b");
        inner.activate_paged_seq(1).expect("activate a3");
        let _ = inner
            .paged_prefill(&prompt_a, &prefix_a, stream)
            .expect("prefill a2");
        inner.activate_paged_seq(2).expect("activate b3");
        let _ = inner
            .paged_prefill(&prompt_b, &prefix_b, stream)
            .expect("prefill b2");

        let batched = inner
            .run_paged_decode_step_batched(&[(1, 12), (2, 13)])
            .expect("batched decode")
            .to_float32()
            .unwrap()
            .to_vec();
        let row_len = ser_a.len();
        assert_eq!(batched.len(), 2 * row_len, "batched logits shape");
        // Numeric probe: how close is the batched row to the serial row?
        let mut max_diff_a = 0.0f32;
        let mut max_diff_b = 0.0f32;
        for i in 0..row_len {
            max_diff_a = max_diff_a.max((batched[i] - ser_a[i]).abs());
            max_diff_b = max_diff_b.max((batched[row_len + i] - ser_b[i]).abs());
        }
        eprintln!("DEBUG batched-vs-serial max|diff| rowA={max_diff_a} rowB={max_diff_b}");
        let got_a = argmax(&batched[..row_len]);
        let got_b = argmax(&batched[row_len..]);
        assert_eq!(
            got_a, tok_a,
            "batched row 0 T=0 token differs from serial decode a"
        );
        assert_eq!(
            got_b, tok_b,
            "batched row 1 T=0 token differs from serial decode b"
        );
    }

    /// The singleton wave delegates to the scalar path and stays identical.
    #[test]
    fn singleton_batched_decode_delegates_to_scalar() {
        if !paged_kv_backend_available() {
            eprintln!("skipping (no Metal backend)");
            return;
        }
        let cfg = tiny_paged_config();
        let mut inner = NemotronHInner::new(cfg).expect("inner builds");
        install_dense_moe(&mut inner).expect("install dense experts");
        let prompt: Vec<u32> = vec![1, 5, 9, 3];
        let stream = Stream::default(DeviceType::Gpu);
        let prefix = inner
            .prime_prefix_state_for(1, &prompt, &[], 1, false)
            .expect("prime");
        inner.activate_paged_seq(1).expect("activate");
        let _ = inner
            .paged_prefill(&prompt, &prefix, stream)
            .expect("prefill");
        let scalar = inner
            .run_paged_decode_step(12)
            .expect("scalar")
            .to_float32()
            .unwrap()
            .to_vec();
        inner.park_active_scheduled_caches().unwrap();
        inner.reset_scheduled_caches_for(1).unwrap();
        let _ = inner.paged_adapter.as_mut().unwrap().release_request_for(1);
        let prefix2 = inner
            .prime_prefix_state_for(1, &prompt, &[], 2, false)
            .expect("re-prime");
        inner.activate_paged_seq(1).expect("activate 2");
        let _ = inner
            .paged_prefill(&prompt, &prefix2, stream)
            .expect("prefill 2");
        let via_batched = inner
            .run_paged_decode_step_batched(&[(1, 12)])
            .expect("singleton batched")
            .to_float32()
            .unwrap()
            .to_vec();
        assert_eq!(
            argmax(&via_batched),
            argmax(&scalar),
            "singleton batched T=0 token differs from scalar decode"
        );
    }

    /// The row-exact batched branch (quantized checkpoints) must also be
    /// T=0-identical to serial.
    #[test]
    fn row_exact_batched_decode_equals_serial_t0() {
        if !paged_kv_backend_available() {
            eprintln!("skipping (no Metal backend)");
            return;
        }
        let cfg = tiny_paged_config();
        let mut inner = NemotronHInner::new(cfg).expect("inner builds");
        assert!(
            inner.paged_adapter.is_some(),
            "gate requires the paged adapter"
        );
        install_dense_moe(&mut inner).expect("install dense experts");
        inner.row_exact_decode_projections = true;

        let prompt_a: Vec<u32> = vec![1, 5, 9, 3];
        let prompt_b: Vec<u32> = vec![2, 7, 11, 4];
        let stream = Stream::default(DeviceType::Gpu);
        let prefix_a = inner
            .prime_prefix_state_for(1, &prompt_a, &[], 101, false)
            .expect("prime a");
        let prefix_b = inner
            .prime_prefix_state_for(2, &prompt_b, &[], 102, false)
            .expect("prime b");
        inner.activate_paged_seq(1).expect("act a");
        let _ = inner
            .paged_prefill(&prompt_a, &prefix_a, stream)
            .expect("pf a");
        inner.activate_paged_seq(2).expect("act b");
        let _ = inner
            .paged_prefill(&prompt_b, &prefix_b, stream)
            .expect("pf b");
        inner.activate_paged_seq(1).expect("act a2");
        let ser_a = inner
            .run_paged_decode_step(12)
            .expect("ser a")
            .to_float32()
            .unwrap()
            .to_vec();
        inner.activate_paged_seq(2).expect("act b2");
        let ser_b = inner
            .run_paged_decode_step(13)
            .expect("ser b")
            .to_float32()
            .unwrap()
            .to_vec();
        inner.park_active_scheduled_caches().unwrap();
        inner.reset_scheduled_caches_for(1).unwrap();
        inner.reset_scheduled_caches_for(2).unwrap();
        {
            let adapter = inner.paged_adapter.as_mut().unwrap();
            let _ = adapter.release_request_for(1);
            let _ = adapter.release_request_for(2);
        }
        let prefix_a = inner
            .prime_prefix_state_for(1, &prompt_a, &[], 201, false)
            .expect("reprime a");
        let prefix_b = inner
            .prime_prefix_state_for(2, &prompt_b, &[], 202, false)
            .expect("reprime b");
        inner.activate_paged_seq(1).expect("act a3");
        let _ = inner
            .paged_prefill(&prompt_a, &prefix_a, stream)
            .expect("pf a2");
        inner.activate_paged_seq(2).expect("act b3");
        let _ = inner
            .paged_prefill(&prompt_b, &prefix_b, stream)
            .expect("pf b2");
        let batched = inner
            .run_paged_decode_step_batched(&[(1, 12), (2, 13)])
            .expect("row-exact batched")
            .to_float32()
            .unwrap()
            .to_vec();
        let row_len = ser_a.len();
        assert_eq!(batched.len(), 2 * row_len, "row-exact batched logits shape");
        assert_eq!(
            argmax(&batched[..row_len]),
            argmax(&ser_a),
            "row-exact batched row 0 T=0 token differs from serial decode a"
        );
        assert_eq!(
            argmax(&batched[row_len..]),
            argmax(&ser_b),
            "row-exact batched row 1 T=0 token differs from serial decode b"
        );
    }

    /// `finish_reason == "length"` is NOT a drop signal by itself: the engine leaves
    /// `last_in_cache` at `true` on every length exit, so `rollback_unemitted` tells
    /// the two apart — 0 is the never-forwarded token (drop), nonzero is the mid-cycle
    /// exit where verify already wrote it (keep).
    #[test]
    fn mtp_history_drop_last_separates_the_two_length_exits() {
        // Ordinary length exits still drop the never-forwarded final token.
        assert!(
            mtp_history_drop_last(true, "length", 0),
            "Step-A / clean-boundary length exit must drop the unforwarded token"
        );
        assert!(mtp_history_drop_last(false, "length", 0));
        // Mid-cycle length exit: verify already forwarded the last emitted
        // token, so dropping it would leave history behind the caches.
        assert!(
            !mtp_history_drop_last(true, "length", 1),
            "mid-cycle length exit must keep the verified token"
        );
        assert!(!mtp_history_drop_last(true, "length", 4));
        // An honest `last_in_cache == false` always wins, mid-cycle or not.
        assert!(mtp_history_drop_last(false, "length", 2));
        assert!(mtp_history_drop_last(false, "stop", 2));
        // Every non-length reason rides purely on `last_in_cache`.
        assert!(!mtp_history_drop_last(true, "stop", 0));
        assert!(!mtp_history_drop_last(true, "cancelled", 0));
    }

    /// After a mid-cycle length stop the saved history must be exactly as long as the
    /// token stream the caches forwarded, while the ordinary length stop still ends
    /// one token short.
    #[test]
    fn mid_cycle_length_stop_saves_a_history_matching_the_caches() {
        if !paged_kv_backend_available() {
            eprintln!("skipping (no Metal backend)");
            return;
        }
        let mut inner = NemotronHInner::new(tiny_paged_config()).expect("inner builds");
        let prompt = [1u32, 5, 9, 3];
        let generated = [11u32, 12, 13];

        // Mid-cycle length stop: all 3 emitted tokens were forwarded by verify.
        inner.save_cache_state_internal(
            true,
            &prompt,
            &generated,
            mtp_history_drop_last(true, "length", 2),
        );
        assert_eq!(
            inner.cached_token_history.len(),
            prompt.len() + generated.len(),
            "mid-cycle length stop must save every forwarded token"
        );
        assert_eq!(inner.cached_token_history.last(), generated.last());

        // Ordinary length stop: the final token was never forwarded.
        inner.save_cache_state_internal(
            true,
            &prompt,
            &generated,
            mtp_history_drop_last(true, "length", 0),
        );
        assert_eq!(
            inner.cached_token_history.len(),
            prompt.len() + generated.len() - 1,
            "ordinary length stop must still drop the unforwarded token"
        );
    }

    /// The scheduler activates a sequence and then activates it AGAIN one call later
    /// inside `prepare_scheduled_prefix`. The second activation takes the already-live
    /// early return, which must leave the survival fact untouched.
    ///
    /// MUTATION: re-adding `active_seq_recurrent_survived = true` to that return.
    #[test]
    fn recurrent_survival_survives_a_second_activation() {
        if !paged_kv_backend_available() {
            eprintln!("skipping (no Metal backend)");
            return;
        }
        let mut inner = NemotronHInner::new(tiny_paged_config()).expect("inner builds");
        assert!(inner.paged_adapter.is_some(), "gate requires the adapter");

        // Fresh sequence (the shape a preemption-released one also takes).
        inner.activate_paged_seq(4).expect("activate fresh");
        assert!(
            !inner.active_seq_recurrent_survived,
            "fresh zero-state caches must not count as survived"
        );
        inner.activate_paged_seq(4).expect("re-activate live");
        assert!(
            !inner.active_seq_recurrent_survived,
            "re-activating the SAME live sequence must not manufacture survival"
        );

        // A genuinely restored state stays survived across re-activation.
        inner.park_active_scheduled_caches().unwrap();
        inner.activate_paged_seq(4).expect("activate parked");
        assert!(inner.active_seq_recurrent_survived, "parked state survives");
        inner.activate_paged_seq(4).expect("re-activate live");
        assert!(
            inner.active_seq_recurrent_survived,
            "re-activation must not erase a real survival either"
        );
    }

    /// Adapter over a deliberately tiny block pool so the allocator can be
    /// drained in a handful of calls.
    fn tiny_pool_adapter(config: &NemotronHConfig, num_blocks: u32) -> PagedKVCacheAdapter {
        let block_size = config.paged_block_size.unwrap_or(16);
        let pa_config = mlx_paged_attn::PagedAttentionConfig {
            block_size,
            // The pool validates this floor even though `num_blocks` below
            // is what actually sizes the allocation.
            gpu_memory_mb: 256,
            head_size: config.head_dim as u32,
            num_kv_heads: config.num_key_value_heads as u32,
            num_layers: config.attention_layer_idxs().len() as u32,
            max_seq_len: Some(config.max_position_embeddings as u32),
            max_batch_size: Some(32),
        };
        let allocator = Arc::new(std::sync::Mutex::new(mlx_paged_attn::BlockAllocator::new(
            num_blocks, num_blocks, block_size,
        )));
        let pool = mlx_paged_attn::LayerKVPool::new(
            pa_config,
            num_blocks,
            num_blocks,
            mlx_paged_attn::metal::MetalDtype::BFloat16,
        )
        .expect("tiny LayerKVPool");
        PagedKVCacheAdapter::new(allocator, Arc::new(pool), block_size).expect("tiny adapter")
    }

    /// Flatten one sequence's mamba conv + SSM state into comparable f32s. Parks
    /// first so the state is reachable whether or not the sequence is the live one.
    fn mamba_fingerprint(inner: &mut NemotronHInner, seq_id: SeqId) -> Vec<f32> {
        inner.park_active_scheduled_caches().unwrap();
        let caches = inner
            .scheduled_caches
            .get(&seq_id)
            .expect("sequence has parked caches");
        let mut out = Vec::new();
        for cache in caches {
            if let Some(state) = cache.as_mamba_state() {
                out.extend(state.conv.to_float32().expect("conv f32").to_vec());
                out.extend(state.ssm.to_float32().expect("ssm f32").to_vec());
            }
        }
        assert!(!out.is_empty(), "fixture must have a mamba layer");
        out
    }

    /// A mid-batch allocator squeeze must leave EVERY surviving row exactly where it
    /// was — cursor and mamba state both. The scheduler treats the error as "blocked"
    /// for the whole wave and re-feeds the same token, so a row that already committed
    /// would fold it into its non-invertible mamba state twice. MUTATION: restoring
    /// the per-row activate + `run_paged_decode_step` loop.
    #[test]
    fn row_exact_batched_decode_unwinds_a_mid_batch_allocator_squeeze() {
        if !paged_kv_backend_available() {
            eprintln!("skipping (no Metal backend)");
            return;
        }
        let cfg = tiny_paged_config();
        let mut inner = NemotronHInner::new(cfg).expect("inner builds");
        install_dense_moe(&mut inner).expect("install dense experts");
        inner.row_exact_decode_projections = true;
        let block_size = inner.config.paged_block_size.unwrap_or(16) as usize;
        inner.paged_adapter = Some(tiny_pool_adapter(&inner.config, 8));

        let stream = Stream::default(DeviceType::Gpu);
        // Row A sits mid-block: one more token needs NO new block.
        let prompt_a: Vec<u32> = vec![1, 5, 9, 3];
        // Row B sits exactly on a block boundary: one more token needs a new
        // block, which is the allocation that will fail.
        let prompt_b: Vec<u32> = (0..block_size as u32).map(|i| (i % 30) + 1).collect();

        let prefix_a = inner
            .prime_prefix_state_for(1, &prompt_a, &[], 11, false)
            .expect("prime a");
        inner.activate_paged_seq(1).expect("act a");
        let _ = inner
            .paged_prefill(&prompt_a, &prefix_a, stream)
            .expect("prefill a");
        let prefix_b = inner
            .prime_prefix_state_for(2, &prompt_b, &[], 12, false)
            .expect("prime b");
        inner.activate_paged_seq(2).expect("act b");
        let _ = inner
            .paged_prefill(&prompt_b, &prefix_b, stream)
            .expect("prefill b");

        // Drain every remaining free block through a filler sequence so the
        // wave below hits a REAL allocator exhaustion, not a capacity guard.
        let filler: Vec<u32> = vec![1];
        let _ = inner
            .prime_prefix_state_for(3, &filler, &[], 13, false)
            .expect("prime filler");
        let mut drained = 0usize;
        loop {
            let adapter = inner.paged_adapter.as_mut().expect("adapter");
            if adapter.record_token_for(3, 1).is_err() {
                break;
            }
            drained += 1;
            assert!(drained < 4096, "filler never exhausted the pool");
        }
        assert_eq!(
            inner
                .paged_adapter
                .as_ref()
                .expect("adapter")
                .block_telemetry()
                .expect("telemetry")
                .free_blocks,
            0,
            "the pool must be empty before the wave"
        );

        let cursor_a_before = inner
            .paged_adapter
            .as_ref()
            .expect("adapter")
            .current_token_count_for(1)
            .expect("row a cursor");
        let cursor_b_before = inner
            .paged_adapter
            .as_ref()
            .expect("adapter")
            .current_token_count_for(2)
            .expect("row b cursor");
        let mamba_a_before = mamba_fingerprint(&mut inner, 1);

        let error = match inner.run_paged_decode_step_batched(&[(1, 12), (2, 13)]) {
            Ok(_) => panic!("row 1 must fail on the exhausted pool"),
            Err(error) => error,
        };
        assert!(
            mlx_core::engine::scheduler::is_paged_allocation_blocked(&error.reason),
            "the squeeze must stay recognizable as an allocation block, got: {}",
            error.reason
        );

        let adapter = inner.paged_adapter.as_ref().expect("adapter");
        assert_eq!(
            adapter.current_token_count_for(1),
            Some(cursor_a_before),
            "the surviving row's adapter cursor must be unwound"
        );
        assert_eq!(
            adapter.current_token_count_for(2),
            Some(cursor_b_before),
            "the failing row's cursor is untouched by construction"
        );
        let mamba_a_after = mamba_fingerprint(&mut inner, 1);
        assert_eq!(
            mamba_a_after, mamba_a_before,
            "the surviving row's mamba state must NOT have advanced"
        );
    }

    /// Two rows of one wave naming the same sequence would record two tokens against
    /// one cursor; the row-exact branch rejects it before mutating anything.
    #[test]
    fn row_exact_batched_decode_rejects_a_duplicate_sequence() {
        if !paged_kv_backend_available() {
            eprintln!("skipping (no Metal backend)");
            return;
        }
        let mut inner = NemotronHInner::new(tiny_paged_config()).expect("inner builds");
        install_dense_moe(&mut inner).expect("install dense experts");
        inner.row_exact_decode_projections = true;
        let prompt: Vec<u32> = vec![1, 5, 9, 3];
        let stream = Stream::default(DeviceType::Gpu);
        let prefix = inner
            .prime_prefix_state_for(1, &prompt, &[], 21, false)
            .expect("prime");
        inner.activate_paged_seq(1).expect("act");
        let _ = inner.paged_prefill(&prompt, &prefix, stream).expect("pf");
        let before = inner
            .paged_adapter
            .as_ref()
            .expect("adapter")
            .current_token_count_for(1)
            .expect("cursor");

        let error = match inner.run_paged_decode_step_batched(&[(1, 12), (1, 13)]) {
            Ok(_) => panic!("duplicate rows must be rejected"),
            Err(error) => error,
        };
        assert!(
            error.reason.contains("duplicate sequence"),
            "unexpected error: {}",
            error.reason
        );
        assert_eq!(
            inner
                .paged_adapter
                .as_ref()
                .expect("adapter")
                .current_token_count_for(1),
            Some(before),
            "a rejected wave must not have advanced the cursor"
        );
    }

    #[derive(Default)]
    struct CollectSink {
        chunks: Mutex<Vec<ChatStreamChunk>>,
        errors: Mutex<Vec<String>>,
    }

    impl ChunkSink for CollectSink {
        fn send(&self, chunk: Result<ChatStreamChunk>) {
            match chunk {
                Ok(chunk) => self.chunks.lock().expect("chunks").push(chunk),
                Err(error) => self
                    .errors
                    .lock()
                    .expect("errors")
                    .push(error.reason.clone()),
            }
        }
    }

    /// Adapter-less fixture WITH an MTP head: the shape that routes an `enable_mtp`
    /// turn to `run_speculative_turn`.
    fn tiny_flat_mtp_config() -> NemotronHConfig {
        NemotronHConfig {
            mtp_layers_block_type: vec!["full_attention".into(), "moe".into()],
            n_mtp_layers: 1,
            use_block_paged_cache: Some(false),
            // No stop ids: random fixture weights hit a real EOS often enough to
            // make a budget assertion flaky. `extra_eos_ids()` unions this list,
            // so emptying it leaves the unreachable `u32::MAX` session EOS as the
            // only stop and the turn always walks the full budget.
            eos_token_ids: Vec::new(),
            ..tiny_paged_config()
        }
    }

    /// A minimal real tokenizer so `decode_stream` / `think_end_id` work
    /// without a checkpoint (mirrors `engine::paged_turn`'s fixture).
    fn tiny_tokenizer() -> Arc<Qwen3Tokenizer> {
        static SEQ: AtomicUsize = AtomicUsize::new(0);
        let json = r#"{
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": [],
            "normalizer": null,
            "pre_tokenizer": null,
            "post_processor": null,
            "decoder": null,
            "model": {
                "type": "WordLevel",
                "vocab": { "a": 0, "b": 1, "c": 2, "<unk>": 3 },
                "unk_token": "<unk>"
            }
        }"#;
        let dir = std::env::temp_dir().join(format!(
            "mlx-node-nemotron-flat-ar-tok-{}-{}",
            std::process::id(),
            SEQ.fetch_add(1, Ordering::Relaxed),
        ));
        std::fs::create_dir_all(&dir).unwrap_or_else(|e| panic!("fixture dir: {e}"));
        let path = dir.join("tokenizer.json");
        std::fs::write(&path, json).unwrap_or_else(|e| panic!("fixture write: {e}"));
        let tok =
            Qwen3Tokenizer::from_file(&path).unwrap_or_else(|e| panic!("fixture tokenizer: {e}"));
        let _ = std::fs::remove_dir_all(&dir);
        Arc::new(tok)
    }

    /// The turn the engine planner resolves for a text-only request against
    /// this inner's live execution plan. The family no longer holds a second
    /// opinion, so every routing assertion below reads this one.
    fn planned_turn(
        inner: &NemotronHInner,
        speculative_requested: bool,
        streaming: bool,
    ) -> TurnPlan {
        TurnPlan::resolve(
            ChatBackend::execution_plan(inner),
            TurnRequest {
                is_delta: false,
                input_media: mlx_core::engine::plan::MediaCapabilities::NONE,
                context_media: mlx_core::engine::plan::MediaCapabilities::NONE,
                speculative_requested,
                streaming,
            },
        )
    }

    /// A STREAMING MTP request must be refused by the PLANNER, not by the family
    /// mid-turn: the flat MTP core has no streaming arm, so the plan names the
    /// target's own autoregressive lane and that lane really streams the budget.
    ///
    /// MUTATION: flip `supports_streaming` to `true` in `execution_plan` — the
    /// plan resolves `Speculative`/`TurnPath::Speculative` and the two planner
    /// assertions fail.
    #[test]
    fn a_streaming_mtp_request_plans_autoregressive_and_still_streams() {
        if !paged_kv_backend_available() {
            eprintln!("skipping (no Metal backend)");
            return;
        }
        let mut inner = NemotronHInner::new(tiny_flat_mtp_config()).expect("inner builds");
        install_dense_moe(&mut inner).expect("install dense experts");
        inner.mtp_weights_loaded = true;
        assert!(inner.has_mtp_weights(), "fixture must carry an MTP head");
        assert!(
            inner.paged_adapter.is_none(),
            "fixture must have NO paged adapter"
        );

        let tokenizer = tiny_tokenizer();
        let config = ChatConfig {
            temperature: Some(0.0),
            max_new_tokens: Some(4),
            max_consecutive_tokens: Some(0),
            max_ngram_repeats: Some(0),
            enable_mtp: Some(true),
            ..Default::default()
        };
        let mut params = mlx_core::engine::params::extract_chat_params(&config);
        params.enable_mtp = true;
        let plan = planned_turn(
            &inner, /* speculative_requested */ true, /* streaming */ true,
        );
        assert_eq!(
            plan.decoder,
            DecoderPlan::Autoregressive,
            "the flat MTP core must be declined on a sink-bearing turn"
        );
        assert_eq!(
            plan.path(),
            TurnPath::Generic,
            "an adapter-less target serves the refused turn on its own AR lane"
        );
        // The same request without a sink still plans MTP.
        assert_eq!(
            planned_turn(&inner, true, false).decoder,
            DecoderPlan::Speculative(SpeculativeKind::NativeMtp),
        );

        let sink = CollectSink::default();
        let cancelled = AtomicBool::new(false);
        let tokens = vec![1u32, 5, 9, 3];
        let mut args = WholeTurnArgs {
            tokens: &tokens,
            tokenizer: &tokenizer,
            // u32::MAX is not a reachable id, so the turn walks to the budget.
            eos_id: u32::MAX,
            config: &config,
            params: &params,
            thinking: ThinkingSetup {
                enabled: false,
                budget: None,
                cycle_guard: false,
            },
            plan,
            sink: Some(&sink),
            cancelled: Some(&cancelled),
            media: MediaInputs {
                images: &[],
                audio: &[],
            },
        };

        let out = inner
            .run_flat_ar_turn(&mut args)
            .unwrap_or_else(|e| panic!("streaming AR turn errored: {}", e.reason));
        assert!(
            matches!(out, TurnOutput::Streamed),
            "a sink-bearing turn must report Streamed"
        );
        let errors = sink.errors.lock().expect("errors");
        assert!(errors.is_empty(), "stream carried errors: {errors:?}");
        let chunks = sink.chunks.lock().expect("chunks");
        assert!(!chunks.is_empty(), "the sink received no chunks");
        let terminal = chunks.last().expect("terminal chunk");
        assert!(terminal.done, "the stream must end with a done chunk");
        assert_eq!(
            terminal.num_tokens,
            Some(4),
            "the AR fallback must generate the full budget"
        );
    }

    /// FAIL-CLOSED for the TURN, not for the model: a drafter seed that cannot be
    /// built drops the seed and finishes THIS turn autoregressively, leaving the head
    /// armed so the next turn retries it. The forced failure is real — the config
    /// declares one MTP block while the built module has two — and the mutation
    /// stands, so the SECOND turn proves the retry by reaching the drafter and failing
    /// the same way.
    ///
    /// MUTATION A: re-add `self.mtp_weights_loaded = false` to
    /// `mtp_seed_failed_fallback` — turn 1's still-armed assertions fail.
    /// MUTATION B: drop the `mtp_seed_failures` increment — the count assertions fail.
    /// MUTATION C: propagate the error instead of falling back — the unwrap panics.
    #[test]
    fn a_failed_seed_degrades_only_its_own_turn_and_leaves_the_head_armed() {
        if !paged_kv_backend_available() {
            eprintln!("skipping (no Metal backend)");
            return;
        }
        let mut inner = NemotronHInner::new(tiny_flat_mtp_config()).expect("inner builds");
        install_dense_moe(&mut inner).expect("install dense experts");
        inner.mtp_weights_loaded = true;
        assert!(inner.has_mtp_weights());
        assert!(
            inner.execution_plan().speculative.is_some(),
            "the head starts armed"
        );

        // Force the seed to fail: `fresh_caches` follows the config, the
        // module's layers do not.
        inner.config.mtp_layers_block_type = vec!["full_attention".into()];

        let tokenizer = tiny_tokenizer();
        let config = ChatConfig {
            temperature: Some(0.0),
            max_new_tokens: Some(4),
            max_consecutive_tokens: Some(0),
            max_ngram_repeats: Some(0),
            enable_mtp: Some(true),
            ..Default::default()
        };
        let mut params = mlx_core::engine::params::extract_chat_params(&config);
        params.enable_mtp = true;
        assert_eq!(
            planned_turn(&inner, true, false).decoder,
            DecoderPlan::Speculative(SpeculativeKind::NativeMtp),
            "a sync MTP turn must still plan the flat MTP core"
        );

        let tokens = vec![1u32, 5, 9, 3];
        let plan = TurnPlan {
            is_delta: false,
            input_media: mlx_core::engine::plan::MediaCapabilities::NONE,
            context_media: mlx_core::engine::plan::MediaCapabilities::NONE,
            use_paged_attention: false,
            decoder: DecoderPlan::Speculative(SpeculativeKind::NativeMtp),
        };

        for turn in 1..=2u32 {
            let mut args = WholeTurnArgs {
                tokens: &tokens,
                tokenizer: &tokenizer,
                eos_id: u32::MAX,
                config: &config,
                params: &params,
                thinking: ThinkingSetup {
                    enabled: false,
                    budget: None,
                    cycle_guard: false,
                },
                plan,
                sink: None,
                cancelled: None,
                media: MediaInputs {
                    images: &[],
                    audio: &[],
                },
            };

            let out =
                ChatBackend::run_speculative_turn(&mut inner, &mut args).unwrap_or_else(|e| {
                    panic!(
                        "turn {turn}: the seed failure must NOT propagate: {}",
                        e.reason
                    )
                });
            match out {
                TurnOutput::Complete(result) => assert_eq!(
                    result.num_tokens, 4,
                    "turn {turn}: the AR fallback must generate the full budget"
                ),
                _ => panic!("turn {turn}: expected a completed sync turn"),
            }
            assert_eq!(
                inner.mtp_seed_failures, turn,
                "turn {turn}: the fallback arm must count every failed seed"
            );
            assert!(
                inner.mtp_weights_loaded && inner.has_mtp_weights(),
                "turn {turn}: a failed seed must NOT disarm the head"
            );
            assert!(
                inner.pending_mtp_draft_seed.is_none(),
                "turn {turn}: no half-built seed may survive"
            );
            assert!(
                inner.execution_plan().speculative.is_some(),
                "turn {turn}: the speculative plan must stay on offer"
            );
            assert_eq!(
                planned_turn(&inner, true, false).decoder,
                DecoderPlan::Speculative(SpeculativeKind::NativeMtp),
                "turn {turn}: the next MTP request must plan back into the drafter"
            );
        }
    }

    /// A turn CANCELLED mid-prefill is NOT a seeding failure: the distinguished
    /// `PREFILL_CANCELLED` error must propagate instead of being masked as a completed
    /// AR turn. Both arms of `mtp_seed_aborted` leave the head armed and the caches
    /// clean, so `mtp_seed_failures` is the only thing that tells them apart.
    ///
    /// MUTATION: routing the cancellation into `mtp_seed_failed_fallback` — the AR
    /// fallback re-polls the same flag in its own prefill and still rejects, so ONLY
    /// the `mtp_seed_failures` assertion fails.
    #[test]
    fn cancelled_prefill_seed_propagates_without_disarming_the_mtp_head() {
        if !paged_kv_backend_available() {
            eprintln!("skipping (no Metal backend)");
            return;
        }
        let mut inner = NemotronHInner::new(tiny_flat_mtp_config()).expect("inner builds");
        install_dense_moe(&mut inner).expect("install dense experts");
        inner.mtp_weights_loaded = true;
        assert!(
            inner.execution_plan().speculative.is_some(),
            "the head starts armed"
        );

        // What `session_start` does before handing the turn to the executor: install the
        // turn's cancel flag, pre-flipped so the first chunk-boundary poll aborts the seed.
        let cancelled = Arc::new(AtomicBool::new(true));
        ChatBackend::set_turn_cancel_flag(&mut inner, Some(Arc::clone(&cancelled)));

        let tokenizer = tiny_tokenizer();
        let config = ChatConfig {
            temperature: Some(0.0),
            max_new_tokens: Some(4),
            max_consecutive_tokens: Some(0),
            max_ngram_repeats: Some(0),
            enable_mtp: Some(true),
            ..Default::default()
        };
        let mut params = mlx_core::engine::params::extract_chat_params(&config);
        params.enable_mtp = true;
        assert_eq!(
            planned_turn(&inner, true, false).decoder,
            DecoderPlan::Speculative(SpeculativeKind::NativeMtp),
            "a sync MTP turn must plan the flat MTP core"
        );

        let tokens = vec![1u32, 5, 9, 3];
        let plan = TurnPlan {
            is_delta: false,
            input_media: mlx_core::engine::plan::MediaCapabilities::NONE,
            context_media: mlx_core::engine::plan::MediaCapabilities::NONE,
            use_paged_attention: false,
            decoder: DecoderPlan::Speculative(SpeculativeKind::NativeMtp),
        };
        let mut args = WholeTurnArgs {
            tokens: &tokens,
            tokenizer: &tokenizer,
            eos_id: u32::MAX,
            config: &config,
            params: &params,
            thinking: ThinkingSetup {
                enabled: false,
                budget: None,
                cycle_guard: false,
            },
            plan,
            sink: None,
            cancelled: Some(cancelled.as_ref()),
            media: MediaInputs {
                images: &[],
                audio: &[],
            },
        };

        let err = ChatBackend::run_speculative_turn(&mut inner, &mut args)
            .err()
            .expect("a cancelled turn must not produce a result");
        assert_eq!(
            err.reason, PREFILL_CANCELLED,
            "the cancellation must reach the session layer unmasked"
        );

        assert_eq!(
            inner.mtp_seed_failures, 0,
            "a cancellation must never be counted as a seeding failure"
        );

        ChatBackend::set_turn_cancel_flag(&mut inner, None);
        assert!(
            inner.mtp_weights_loaded,
            "a cancelled turn must leave the head armed"
        );
        assert!(inner.has_mtp_weights());
        assert!(
            inner.execution_plan().speculative.is_some(),
            "later turns on this model must still see the speculative plan"
        );
        assert_eq!(
            planned_turn(&inner, true, false).decoder,
            DecoderPlan::Speculative(SpeculativeKind::NativeMtp),
            "later MTP requests must still plan the MTP core"
        );
        assert!(
            inner.pending_mtp_draft_seed.is_none(),
            "no half-built seed may survive the cancellation"
        );
        assert!(
            inner.cached_token_history.is_empty(),
            "the aborted prefill must leave no committed history behind"
        );
    }

    /// A 40-token prompt: 2 registerable 16-token blocks plus a partial tail.
    fn c1_prompt() -> Vec<u32> {
        (0..40u32).map(|i| (i % 30) + 1).collect()
    }

    /// Cold-prefill `tokens` on `seq_id` with the hash lookup forced OFF. Computed on
    /// the SAME inner — the fixture's weights are random per construction, so a
    /// second inner is not comparable.
    fn cold_prefill_fingerprint(
        inner: &mut NemotronHInner,
        seq_id: SeqId,
        tokens: &[u32],
        cache_salt: u64,
    ) -> Vec<f32> {
        let stream = Stream::default(DeviceType::Gpu);
        let prefix = inner
            .prime_prefix_state_for(seq_id, tokens, &[], cache_salt, /* skip_lookup */ true)
            .expect("cold prime");
        assert_eq!(
            prefix.effective_cached_prefix_len, 0,
            "skip_lookup must force a 0-token prefix"
        );
        inner.activate_paged_seq(seq_id).expect("activate");
        let _ = inner
            .paged_prefill(tokens, &prefix, stream)
            .expect("cold prefill");
        mamba_fingerprint(inner, seq_id)
    }

    /// THE C1 gate. A preempted sequence keeps its owner history AND its registered
    /// K/V blocks, but `handle_preempted` releases its recurrent row, so the resume
    /// must drop the prefix and cold-prefill onto a recurrent state BIT-IDENTICAL to a
    /// never-preempted cold prefill — a reconstruction is not, and that residual flips
    /// greedy argmaxes on the real checkpoint.
    #[test]
    fn preempted_resume_prefills_cold_and_matches_a_fresh_cold_prefill() {
        if !paged_kv_backend_available() {
            eprintln!("skipping (no Metal backend)");
            return;
        }
        let mut inner = NemotronHInner::new(tiny_paged_config()).expect("inner builds");
        install_dense_moe(&mut inner).expect("install dense experts");
        let stream = Stream::default(DeviceType::Gpu);
        let salt = 77u64;
        let prompt = c1_prompt();
        let replay: Vec<u32> = prompt.iter().copied().chain([7u32, 9u32]).collect();

        // Reference: the same token stream, cold, on an unrelated sequence.
        let cold_reference = cold_prefill_fingerprint(&mut inner, 2, &replay, 5001);

        // Turn 1 on seq 1.
        let prefix = inner
            .prime_prefix_state_for(1, &prompt, &[], salt, false)
            .expect("prime turn 1");
        assert_eq!(prefix.effective_cached_prefix_len, 0, "turn 1 is cold");
        inner.activate_paged_seq(1).expect("activate turn 1");
        let _ = inner
            .paged_prefill(&prompt, &prefix, stream)
            .expect("prefill turn 1");

        // Preempt EXACTLY as `handle_preempted` does: publish the full blocks
        // for reuse, release the adapter request, then drop the recurrent row.
        {
            let adapter = inner.paged_adapter.as_mut().expect("adapter");
            adapter
                .register_full_blocks_for_reuse_for(1, &[], salt, false)
                .expect("register blocks for reuse");
            adapter.release_request_for(1).expect("release request");
        }
        inner.release_scheduled_caches_for(1).unwrap();

        // Resume, in the scheduler's order: activate the recurrent row FIRST,
        // then prepare the prefix.
        inner.activate_paged_seq(1).expect("activate on resume");
        assert!(
            !inner.active_seq_recurrent_survived,
            "a preempted row must re-activate as NOT survived"
        );
        let admission = HybridSchedulerBackend::prepare_scheduled_prefix(
            &mut inner, 1, &replay, &prompt, true, salt, 16,
        )
        .expect("prepare on resume");
        // `NoRestoreTicket` makes `Waiting` uninhabited, so this is
        // irrefutable: nemotron_h always admits Ready.
        let ScheduledPrefixAdmission::Ready(resumed) = admission;
        assert_eq!(
            resumed.effective_cached_prefix_len, 0,
            "a resume without a live mamba state must drop the K/V prefix"
        );
        assert!(
            !resumed.mamba_state_reusable,
            "the cold path must not claim a reusable mamba state"
        );
        assert_eq!(resumed.suffix_len, replay.len(), "the whole stream re-runs");

        inner.activate_paged_seq(1).expect("activate for prefill");
        let _ = inner
            .paged_prefill(&replay, &resumed, stream)
            .expect("resume prefill");
        assert_eq!(
            mamba_fingerprint(&mut inner, 1),
            cold_reference,
            "the resumed recurrent state must be bit-identical to a cold prefill"
        );
    }

    /// The non-regression gate the C1 fix must NOT break: a warm continuation whose
    /// recurrent state really did survive still keeps its whole K/V prefix.
    ///
    /// NOT caught here: forcing `scheduled_recurrent_state_live` to always-false — the
    /// adapter's `ContinuedLivePrefix` route ignores `skip_lookup` entirely.
    #[test]
    fn warm_continuation_keeps_its_kv_prefix_when_the_mamba_state_survived() {
        if !paged_kv_backend_available() {
            eprintln!("skipping (no Metal backend)");
            return;
        }
        let mut inner = NemotronHInner::new(tiny_paged_config()).expect("inner builds");
        install_dense_moe(&mut inner).expect("install dense experts");
        let stream = Stream::default(DeviceType::Gpu);
        let salt = 88u64;
        let prompt = c1_prompt();
        let suffix: Vec<u32> = vec![7, 9, 11];
        let tokens: Vec<u32> = prompt
            .iter()
            .copied()
            .chain(suffix.iter().copied())
            .collect();

        let prefix = inner
            .prime_prefix_state_for(1, &prompt, &[], salt, false)
            .expect("prime turn 1");
        inner.activate_paged_seq(1).expect("activate turn 1");
        let _ = inner
            .paged_prefill(&prompt, &prefix, stream)
            .expect("prefill turn 1");
        // The scheduler's success path: keep the request live, park the row.
        inner
            .paged_adapter
            .as_mut()
            .expect("adapter")
            .finalize_turn_keep_live(&[], salt)
            .expect("finalize keep-live");
        inner.park_active_scheduled_caches().unwrap();

        inner.activate_paged_seq(1).expect("activate turn 2");
        assert!(
            inner.active_seq_recurrent_survived,
            "a parked row must re-activate as survived"
        );
        let admission = HybridSchedulerBackend::prepare_scheduled_prefix(
            &mut inner, 1, &tokens, &prompt, true, salt, 16,
        )
        .expect("prepare turn 2");
        // `NoRestoreTicket` makes `Waiting` uninhabited, so this is
        // irrefutable: nemotron_h always admits Ready.
        let ScheduledPrefixAdmission::Ready(warm) = admission;
        assert_eq!(
            warm.effective_cached_prefix_len,
            prompt.len(),
            "a live-state continuation must keep its whole K/V prefix"
        );
        assert!(
            warm.mamba_state_reusable,
            "the surviving mamba state sits exactly on the prefix boundary"
        );
        assert_eq!(warm.suffix_len, suffix.len(), "only the suffix re-runs");
        assert!(
            inner.last_paged_prefill_reused_mamba_state,
            "the perf accounting must report a suffix-only prefill"
        );
    }

    /// The BACKSTOP gate. `ensure_recurrent_slot` evicts an idle recurrent row WITHOUT
    /// releasing that row's adapter request, so the next turn arrives with state=gone
    /// but request=live+already_registered. The adapter's `can_continue` never consults
    /// `skip_lookup`, so the predicate edits alone cannot stop it.
    #[test]
    fn evicted_recurrent_row_with_a_live_adapter_request_reprepares_cold() {
        if !paged_kv_backend_available() {
            eprintln!("skipping (no Metal backend)");
            return;
        }
        let mut inner = NemotronHInner::new(tiny_paged_config()).expect("inner builds");
        install_dense_moe(&mut inner).expect("install dense experts");
        let stream = Stream::default(DeviceType::Gpu);
        let salt = 99u64;
        let prompt = c1_prompt();
        let tokens: Vec<u32> = prompt.iter().copied().chain([7u32, 9, 11]).collect();

        let prefix = inner
            .prime_prefix_state_for(1, &prompt, &[], salt, false)
            .expect("prime turn 1");
        inner.activate_paged_seq(1).expect("activate turn 1");
        let _ = inner
            .paged_prefill(&prompt, &prefix, stream)
            .expect("prefill turn 1");
        inner
            .paged_adapter
            .as_mut()
            .expect("adapter")
            .finalize_turn_keep_live(&[], salt)
            .expect("finalize keep-live");
        assert!(
            inner
                .paged_adapter
                .as_ref()
                .expect("adapter")
                .is_live_for_continue(),
            "the fixture needs a LIVE, already-registered request"
        );
        inner.park_active_scheduled_caches().unwrap();

        // EXACTLY what `ensure_recurrent_slot` does to an idle victim: drop
        // the recurrent row and nothing else.
        inner.release_scheduled_caches_for(1).unwrap();

        inner.activate_paged_seq(1).expect("activate turn 2");
        let admission = HybridSchedulerBackend::prepare_scheduled_prefix(
            &mut inner, 1, &tokens, &prompt, true, salt, 16,
        )
        .expect("prepare turn 2");
        // `NoRestoreTicket` makes `Waiting` uninhabited, so this is
        // irrefutable: nemotron_h always admits Ready.
        let ScheduledPrefixAdmission::Ready(after_eviction) = admission;
        assert_eq!(
            after_eviction.effective_cached_prefix_len, 0,
            "an evicted recurrent row must re-prepare cold even on a LIVE request"
        );
        assert!(!after_eviction.mamba_state_reusable);
        assert_eq!(after_eviction.suffix_len, tokens.len());
    }

    /// The invariant is fail-closed at the point of use, not merely upstream: a
    /// nonzero cached prefix with no live mamba state is a hard error, never a silent
    /// full-prefix reconstruction.
    #[test]
    fn paged_prefill_refuses_a_prefix_without_a_live_mamba_state() {
        if !paged_kv_backend_available() {
            eprintln!("skipping (no Metal backend)");
            return;
        }
        let mut inner = NemotronHInner::new(tiny_paged_config()).expect("inner builds");
        let full = c1_prompt();
        let err = inner
            .run_paged_prefill_chunk(&full, &full[8..], 8, /* skip_reconstruction */ false)
            .err()
            .expect("a prefix without live state must be refused");
        assert!(
            err.reason.contains("without a live mamba state"),
            "unexpected error: {}",
            err.reason
        );
    }

    /// `can_activate_scheduled_recurrent` must actually refuse past the cap — that
    /// refusal is the ONLY thing that makes `ensure_recurrent_slot`'s idle-victim body
    /// run. The expectation is DERIVED from `scheduler_max_num_seqs_for(32)`, never
    /// hard-coded: it reads a process-wide `OnceLock` an earlier test may have forced.
    #[test]
    fn recurrent_slot_cap_refuses_a_new_row_at_capacity() {
        if !paged_kv_backend_available() {
            eprintln!("skipping (no Metal backend)");
            return;
        }
        let mut inner = NemotronHInner::new(tiny_paged_config()).expect("inner builds");
        let cap = scheduler_max_num_seqs_for(32);
        assert!(cap >= 2, "the cap must leave room for real batching");

        for seq_id in 0..cap as SeqId {
            assert!(
                HybridSchedulerBackend::can_activate_scheduled_recurrent(&inner, seq_id),
                "seq {seq_id} is below the cap and must be admissible"
            );
            inner.activate_paged_seq(seq_id).expect("activate");
        }
        inner.park_active_scheduled_caches().unwrap();
        assert_eq!(
            inner.scheduled_recurrent_units(),
            cap,
            "every admitted row must be resident"
        );

        let newcomer = cap as SeqId;
        assert!(
            !HybridSchedulerBackend::can_activate_scheduled_recurrent(&inner, newcomer),
            "a new sequence past the cap must be refused so the scheduler evicts"
        );
        // An ALREADY-resident sequence is always admissible, cap or not —
        // otherwise a running turn could not be re-activated.
        assert!(
            HybridSchedulerBackend::can_activate_scheduled_recurrent(&inner, 0),
            "a resident row must stay admissible at the cap"
        );

        // Evicting one idle row (what `ensure_recurrent_slot` does) reopens a slot.
        inner.release_scheduled_caches_for(0).unwrap();
        assert_eq!(inner.scheduled_recurrent_units(), cap - 1);
        assert!(
            HybridSchedulerBackend::can_activate_scheduled_recurrent(&inner, newcomer),
            "evicting one idle row must admit the newcomer"
        );
    }

    /// `scheduled_recurrent_units` must count the ACTIVE row exactly once.
    /// Double-counting it would silently shrink the effective cap by one.
    #[test]
    fn scheduled_recurrent_units_counts_the_active_row_once() {
        if !paged_kv_backend_available() {
            eprintln!("skipping (no Metal backend)");
            return;
        }
        let mut inner = NemotronHInner::new(tiny_paged_config()).expect("inner builds");
        assert_eq!(inner.scheduled_recurrent_units(), 0, "fresh model has none");
        inner.activate_paged_seq(1).expect("activate 1");
        assert_eq!(inner.scheduled_recurrent_units(), 1);
        inner.park_active_scheduled_caches().unwrap();
        assert_eq!(inner.scheduled_recurrent_units(), 1, "parked still counts");
        inner.activate_paged_seq(2).expect("activate 2");
        assert_eq!(inner.scheduled_recurrent_units(), 2);
        // Re-activating an already-parked row must MOVE it, not duplicate it.
        inner.activate_paged_seq(1).expect("re-activate 1");
        assert_eq!(inner.scheduled_recurrent_units(), 2);
        inner.activate_paged_seq(1).expect("re-activate live 1");
        assert_eq!(inner.scheduled_recurrent_units(), 2, "no-op re-activation");
    }

    /// `scheduled_recurrent_state_live` must answer for the sequence being asked
    /// about, BEFORE its activation — the only point at which
    /// `active_seq_recurrent_survived` still describes the PREVIOUS sequence.
    #[test]
    fn scheduled_recurrent_state_live_reads_the_pre_activation_truth() {
        if !paged_kv_backend_available() {
            eprintln!("skipping (no Metal backend)");
            return;
        }
        let mut inner = NemotronHInner::new(tiny_paged_config()).expect("inner builds");
        assert!(
            !inner.scheduled_recurrent_state_live(1),
            "an unknown sequence has no live state"
        );
        inner.activate_paged_seq(1).expect("activate 1");
        assert!(
            !inner.scheduled_recurrent_state_live(1),
            "a FRESH activation is zero-state, not survived"
        );
        inner.park_active_scheduled_caches().unwrap();
        assert!(
            inner.scheduled_recurrent_state_live(1),
            "a parked row IS live for its owner"
        );
        inner.activate_paged_seq(1).expect("re-activate 1");
        assert!(
            inner.scheduled_recurrent_state_live(1),
            "the live sequence keeps the survival its activation decided"
        );
        // A different sequence's liveness must not read the active flag.
        assert!(
            !inner.scheduled_recurrent_state_live(2),
            "an unrelated sequence must not inherit the active row's survival"
        );
        inner.release_scheduled_caches_for(1).unwrap();
        assert!(
            !inner.scheduled_recurrent_state_live(1),
            "a released row is not live"
        );
    }
}
