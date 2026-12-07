pub(crate) use mlx_core::models::qwen3_5::dflash2_turn::*;
#[allow(unused_imports)]
pub(crate) use napi::bindgen_prelude::{Error, Result};

#[allow(unused_imports)]
pub(crate) use mlx_core::array::{DType, MxArray};
#[allow(unused_imports)]
pub(crate) use mlx_core::engine::backend::ChatBackend;
#[allow(unused_imports)]
pub(crate) use mlx_core::engine::governor::allocate::{
    Admission, Denial, KvAdmission, Refusal, StateAdmission, UnitSources, Verdict, allocate,
    capacity_exhausted, judge, page_shortfall,
};
#[allow(unused_imports)]
pub(crate) use mlx_core::engine::governor::governor as governor_fn;
#[allow(unused_imports)]
pub(crate) use mlx_core::engine::governor::governor::Reservation;
#[allow(unused_imports)]
pub(crate) use mlx_core::engine::governor::governor::cancelled;
#[allow(unused_imports)]
pub(crate) use mlx_core::engine::governor::governor::{
    ClaimRef, Governor, ModelGuard, whole_turn_spec,
};
#[allow(unused_imports)]
pub(crate) use mlx_core::engine::governor::is_gpu_out_of_memory;
#[allow(unused_imports)]
pub(crate) use mlx_core::engine::governor::ledger::{
    CertainReuse, ClaimClass, ClaimSpec, FreeOutcome, NeedTiming, ReachClass, Reserves, Stage,
    Taken as LedgerTaken, UnitKey, UnitRuns, Victim, VictimQuery, VictimSource, WantedChains,
};
#[allow(unused_imports)]
pub(crate) use mlx_core::engine::governor::wait::{
    RESOURCE_WAIT_SECONDS, ResourceWait, WaitReason, Waiter, defer_resource_retry,
    resource_deadline, resource_timeout, sync_claims,
};
#[allow(unused_imports)]
pub(crate) use mlx_core::models::qwen3_5::dflash2::{DFlash2ContextCache, DFlash2Model};
#[allow(unused_imports)]
pub(crate) use mlx_core::models::qwen3_5::dflash2_state::disk;
#[allow(unused_imports)]
pub(crate) use mlx_core::models::qwen3_5::dflash2_state::paged::{
    DFlash2States, PagedAnchor, PrefillYield, TurnStates, anchor_bytes,
};
#[allow(unused_imports)]
pub(crate) use mlx_core::models::qwen3_5::dflash2_state::plan::{
    CaptureSpan, PlanInputs, StatePlan, checkpoint_interval, command_breaks,
    configure_draft_state_plan_with_heads, head_boundary_for, plan_draft_context,
    replay_state_boundary,
};
#[allow(unused_imports)]
pub(crate) use mlx_core::models::qwen3_5::dflash2_state::store::{
    EntryId, Inserted, Lineage, StateClass, lineage_bytes,
};
#[allow(unused_imports)]
pub(crate) use mlx_core::models::qwen3_5::draft_context::DraftContextWindow;
#[allow(unused_imports)]
pub(crate) use mlx_core::models::qwen3_5::paged_forward::{CaptureGrant, Reached};
#[allow(unused_imports)]
pub(crate) use mlx_core::transformer::paged_kv_cache_adapter::PagedKVCacheAdapter;
#[allow(unused_imports)]
pub(crate) use std::sync::Arc;

mod tests {
    use std::sync::Arc;

    use super::*;

    /// A claim's retry sleeps only what the state tier's wait left of its
    /// interval, on the governor's clock: a wait that spent 80 ms of 100
    /// sleeps 20, one that spent it all sleeps none.
    /// Mutation RS2 (the whole interval is slept again) → red.
    #[test]
    fn a_retry_sleeps_what_the_tier_wait_left() {
        assert!((retry_left(0.1, 5.0, 5.08) - 0.02).abs() < 1e-9);
        assert_eq!(retry_left(0.1, 5.0, 5.2), 0.0);
        assert_eq!(retry_left(0.1, 5.0, 5.0), 0.1);
    }

    /// A kept prompt protects only the points its lookup can restore, its
    /// last token left out: a point at its own end is not kept, keyed or
    /// not; a shorter one is.
    /// Mutation: pass the whole prompt to the token test in `Keep::points`
    /// → red.
    #[test]
    fn kept_points_leave_the_prompts_last_token() {
        let tokens: Vec<u32> = (1..=32).collect();
        let keyless = Keep {
            tokens: &tokens,
            keys: None,
        }
        .points(Some(16));
        assert!(!keyless.keeps(&tokens, None), "its own end");
        assert!(keyless.keeps(&tokens[..16], None));
        let keys = vec![Vec::new(); 2];
        let keyed = Keep {
            tokens: &tokens,
            keys: Some((&keys, 0)),
        };
        let chain = keyed.hit_chain(16).expect("keys");
        assert_eq!(chain.len(), 1);
        let keyed = keyed.points(Some(16));
        assert!(!keyed.keeps(&tokens, None), "a history entry at its end");
        assert!(keyed.keeps(&tokens[..16], None));
        assert!(keyed.keeps(&tokens[..16], Some(&chain)));
    }

    /// Real adapter over a `initial`-block pool growing to `max` blocks of
    /// `block_size` tokens; `None` without Metal.
    fn growable_adapter(
        initial: u32,
        max: u32,
        block_size: u32,
    ) -> Option<mlx_core::transformer::paged_kv_cache_adapter::PagedKVCacheAdapter> {
        let config = mlx_paged_attn::PagedAttentionConfig {
            block_size,
            gpu_memory_mb: 256,
            head_size: 64,
            num_kv_heads: 1,
            num_layers: 2,
            max_seq_len: Some(max * block_size),
            max_batch_size: Some(1),
        };
        let pool = match mlx_paged_attn::LayerKVPool::new(
            config,
            initial,
            max,
            mlx_paged_attn::metal::MetalDtype::BFloat16,
        ) {
            Ok(pool) => Arc::new(pool),
            Err(err) if mlx_core::test_support::metal_device_absent(&err) => return None,
            Err(err) => panic!("unexpected LayerKVPool::new failure: {err}"),
        };
        let allocator = Arc::new(std::sync::Mutex::new(mlx_paged_attn::BlockAllocator::new(
            initial, max, block_size,
        )));
        let mut adapter = mlx_core::transformer::paged_kv_cache_adapter::PagedKVCacheAdapter::new(
            allocator, pool, block_size,
        )
        .expect("growable adapter");
        adapter.set_grow_headroom_probe_override(Some(Arc::new(Ok)));
        Some(adapter)
    }

    /// A governor of its own on fake counters, with 32 GiB of host memory
    /// free.
    fn test_governor() -> &'static mlx_core::engine::governor::governor::Governor {
        use mlx_core::engine::governor::governor::harness::{FakeIo, G, host, stats};
        let io = FakeIo::new(
            stats(0),
            host(32 * G, mlx_core::engine::governor::host::Pressure::Normal),
        );
        Box::leak(Box::new(
            mlx_core::engine::governor::governor::Governor::new(io),
        ))
    }

    /// A serial turn's prompt restores its whole cold chain from a runway
    /// pool: under the governor the lookup grows the pool for the blocks it
    /// may restore, an allocation of the turn's claim, since a restore
    /// allocates from the pool and cannot grow it.
    /// Mutation R3: skip the grow before the restore walk → red (16 ≠ 64
    /// restored tokens).
    #[test]
    fn cold_restore_grows_pool_before_prepare() {
        const BLOCK: u32 = 8;
        let tokens: Vec<u32> = (0..64u32).map(|i| 700 + i * 3).collect();
        let fingerprint = mlx_paged_attn::ColdCacheFingerprint::from_components([
            b"qwen3-5-runway-restore".as_slice(),
        ]);
        let root = std::env::temp_dir().join(format!(
            "mlx-runway-cold-restore-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        let open = || {
            Arc::new(
                mlx_paged_attn::ColdCacheManager::open_at(root.clone(), 16 * 1024 * 1024, 0, 8)
                    .expect("temp-dir cold cache"),
            )
        };
        let tier = |manager: &Arc<mlx_paged_attn::ColdCacheManager>| {
            mlx_core::transformer::paged_kv_cache_adapter::ColdTierContext {
                manager: Arc::clone(manager),
                fingerprint,
                backing: mlx_core::transformer::paged_kv_cache_adapter::ColdContextBacking::KvOnly,
            }
        };
        let Some(mut source) = growable_adapter(8, 8, BLOCK) else {
            return;
        };
        let manager = open();
        source.set_cold_tier(tier(&manager));
        source.reset_for_new_request(0).expect("reset");
        source.allocate_suffix_blocks(64).expect("allocate");
        source.record_tokens(&tokens).expect("record");
        assert_eq!(
            source
                .register_full_blocks_for_reuse(&[], 0)
                .expect("register"),
            8
        );
        assert!(manager.drain(std::time::Duration::from_secs(10)));
        drop(source);
        drop(manager);

        let mut prompt = tokens.clone();
        prompt.extend(1..=8);
        let mut restore = growable_adapter(2, 16, BLOCK).expect("Metal");
        let manager = open();
        restore.set_cold_tier(tier(&manager));
        let governor = test_governor();
        let _model = governor
            .register_model(mlx_core::engine::governor::governor::harness::model(
                1 << 40,
                0,
            ))
            .expect("register");
        restore.set_admission(Arc::new(governor));
        let claim = governor.open(whole_turn_spec(1), 7);
        let _scope = mlx_core::engine::governor::governor::Scope::enter(claim.claim());
        let plan = restore
            .prepare_turn_per_block_with_max_cache_hit_tokens(
                0,
                &prompt,
                prompt.len() as u32,
                true,
                &vec![Vec::new(); prompt.len() / BLOCK as usize],
                0,
                false,
                prompt.len() as u32 - 1,
            )
            .expect("prepare");
        assert_eq!(plan.cached_prefix_len, 64);
        drop(restore);
        drop(manager);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn finish_publication_at_head_boundary_keeps_checkpoint_and_marks_write_behind_head() {
        use crate::dflash2_state::disk::tests::{fixture_on, park_blocks, persistent_test_tier};
        use mlx_core::models::qwen3_5::dflash2_state::plan::StatePlan;
        use mlx_core::models::qwen3_5::dflash2_state::write_behind::DELAY_SECONDS;

        let Some((mut inner, _tier)) = fixture_on(
            0x16A0_0001,
            32,
            32,
            persistent_test_tier("qwen35-head-keeps-cp", 1 << 30),
        ) else {
            return;
        };

        // 1. Park a rolling Checkpoint at 2 blocks (32 tokens) and a head Ordinary at 3 blocks
        //    (48 tokens), plus a deeper Ordinary at 4 blocks (64 tokens) superseding the head.
        let cp_id = park_blocks(&mut inner, 41, 2, StateClass::Checkpoint);
        let head_id = park_blocks(&mut inner, 41, 3, StateClass::Ordinary);
        let tip_id = park_blocks(&mut inner, 41, 4, StateClass::Ordinary);
        let cp_state = inner.dflash2_states.store.checkpoint_state(cp_id);
        assert!(cp_state.is_some());

        let mut turn = TurnStates {
            plan: StatePlan::default(),
            cursor: 0,
            passed: Vec::new(),
            anchor_bytes: 0,
            latest_checkpoint: cp_state,
            cache_salt: 0,
            extra_keys: Vec::new(),
            junction: 0,
            prompt_tokens: 64,
            reuse: true,
        };

        // Publishing at `head_boundary` (`keeps = true, is_head = true`) must NOT retire `cp_id`
        // AND must enqueue `head_id` into write_behind with `head = true` so it survives being
        // superseded by `tip_id`!
        let head_depth = inner
            .dflash2_states
            .store
            .get(head_id)
            .expect("head")
            .depth() as u32;
        finish_publication(
            &mut inner, &mut turn, head_id, false, true, true, head_depth,
        );
        assert!(
            inner
                .dflash2_states
                .store
                .get(cp_id)
                .is_some_and(|e| e.checkpoint()),
            "finish_publication at head_boundary must NOT retire the prior rolling checkpoint"
        );
        assert!(turn.latest_checkpoint.is_none());
        assert!(
            inner.dflash2_states.store.superseded(head_id),
            "head_id is superseded by tip_id"
        );

        // Running write_behind past the delay must still persist `head_id` (not drop as Unneeded!).
        let run_now = mlx_core::engine::governor::governor().now() + DELAY_SECONDS + 10.0;
        let _ = mlx_core::models::qwen3_5::dflash2_state::write_behind::run(
            &mut inner, run_now, 0, false,
        );
        let head_entry = inner.dflash2_states.store.get(head_id).expect("head entry");
        assert!(
            head_entry.disk().is_some(),
            "persistent head must be persisted by write_behind even after being superseded"
        );
        let _ = tip_id;
    }

    /// Finding 3 regression: ordinary turn planning (`open_lane_turn` and
    /// `turn_plan` -> `open_turn` -> `state_plan`) must compute and retain the
    /// live prompt-head boundary without manual `set_turn_head_boundary` calls
    /// so `publish_reached_state` marks `is_head = true` for:
    /// 1. Short live prompt heads below `MINIMUM_TOKENS` on a persistent tier;
    /// 2. Turn-1 prompt heads later superseded by Turn 2 and Turn 3 (while
    ///    superseded intermediate Turn 2 is NOT marked head and settles as `Unneeded`).
    #[test]
    fn live_turn_planning_persists_short_and_superseded_prompt_heads() {
        use crate::dflash2_state::disk::tests::{
            drained, fixture_on, persistent_test_tier, window, writable_anchor,
        };
        use mlx_core::models::qwen3_5::dflash2_state::disk::poll_offload;
        use mlx_core::models::qwen3_5::dflash2_state::write_behind::{
            DELAY_SECONDS, MINIMUM_TOKENS,
        };

        // Part 1: short live prompt head (< MINIMUM_TOKENS) planned via `open_lane_turn`.
        let Some((mut short_inner, short_tier)) = fixture_on(
            0x16A0_0002,
            32,
            32,
            persistent_test_tier("qwen35-live-short-head", 1 << 30),
        ) else {
            return;
        };
        let bs = short_inner
            .paged_adapter
            .as_ref()
            .expect("pool")
            .block_size();
        assert!(
            bs < MINIMUM_TOKENS,
            "test relies on 1-block prompt head ({bs}) < MINIMUM_TOKENS ({MINIMUM_TOKENS})"
        );
        let short_prompt: Vec<u32> = (100..100 + bs + 4).collect();
        {
            let adapter = short_inner.paged_adapter.as_mut().expect("pool");
            adapter.reset_for_new_request(0).expect("reset");
            adapter
                .allocate_suffix_blocks(short_prompt.len() as u32)
                .expect("alloc");
            adapter.record_tokens(&short_prompt).expect("record");
            assert_eq!(
                adapter.register_full_blocks_for_reuse(&[], 0).expect("reg"),
                1
            );
        }
        open_lane_turn(&mut short_inner, &short_prompt, &[], 0, 0, true, None)
            .expect("open_lane_turn");
        assert_eq!(
            turn_head_boundary(&short_inner, 0),
            bs,
            "open_lane_turn must plan and retain the aligned live prompt head boundary"
        );
        let anchor = writable_anchor(&short_inner.config, window(&short_inner));
        publish_reached_state(&mut short_inner, bs, Reached::Captured(anchor, None, false))
            .expect("publish short prompt head");
        end_turn_states(&mut short_inner);
        assert_eq!(
            turn_head_boundary(&short_inner, 0),
            0,
            "end_turn_states must clear the turn head boundary"
        );
        assert_eq!(
            short_inner
                .dflash2_states
                .disk
                .as_ref()
                .expect("disk")
                .write_behind
                .snapshot()
                .waiting,
            1,
            "short live prompt head (< MINIMUM_TOKENS) must be queued in write_behind"
        );
        let run_now = mlx_core::engine::governor::governor().now() + DELAY_SECONDS + 10.0;
        let _ = mlx_core::models::qwen3_5::dflash2_state::write_behind::run(
            &mut short_inner,
            run_now,
            0,
            false,
        );
        drained(&short_tier);
        let _ = poll_offload(&mut short_inner);
        let _ = mlx_core::models::qwen3_5::dflash2_state::write_behind::run(
            &mut short_inner,
            run_now,
            0,
            false,
        );
        let (_, short_id) = short_inner
            .dflash2_states
            .store
            .locate(Lineage::text(&short_prompt[..bs as usize], 0));
        let short_id = short_id.expect("short head stored");
        assert!(
            short_inner
                .dflash2_states
                .store
                .get(short_id)
                .expect("entry")
                .disk()
                .is_some_and(|c| c.landed && !c.chain_owed),
            "short live prompt head must become durable on SSD through ordinary turn planning"
        );
        drop(short_inner);
        drop(short_tier);

        // Part 2: multi-turn conversation planned via `turn_plan` (Turn 1 head at 3 blocks,
        // Turn 2 continuation at 6 blocks, Turn 3 newest at 9 blocks). Turn 1 must persist
        // despite superseding Turn 2 & Turn 3; Turn 2 must settle as Unneeded; Turn 3 persists.
        let Some((mut inner, tier)) = fixture_on(
            0x16A0_0003,
            32,
            32,
            persistent_test_tier("qwen35-live-superseded-head", 1 << 30),
        ) else {
            return;
        };
        let bs = inner.paged_adapter.as_ref().expect("pool").block_size();
        let conv: Vec<u32> = (500..500 + bs * 10).collect();

        let mut publish_turn = |prompt_blocks: u32, cached_blocks: u32| -> EntryId {
            let prompt_len = (prompt_blocks * bs + 4) as usize;
            let row = prompt_blocks * bs;
            let prompt = &conv[..prompt_len];
            {
                let adapter = inner.paged_adapter.as_mut().expect("pool");
                adapter.reset_for_new_request(0).expect("reset");
                adapter
                    .allocate_suffix_blocks(prompt.len() as u32)
                    .expect("alloc");
                adapter.record_tokens(prompt).expect("record");
                adapter.register_full_blocks_for_reuse(&[], 0).expect("reg");
            }
            turn_plan(&mut inner, prompt, (cached_blocks * bs) as usize, 0, 256)
                .expect("turn_plan");
            let expected_head = if cached_blocks == 0 { row } else { 0 };
            assert_eq!(
                turn_head_boundary(&inner, 0),
                expected_head,
                "only the initial live turn (cached_blocks={cached_blocks}) establishes a prompt head"
            );
            let anchor = writable_anchor(&inner.config, window(&inner));
            publish_reached_state(&mut inner, row, Reached::Captured(anchor, None, false))
                .expect("publish turn boundary");
            end_turn_states(&mut inner);
            inner
                .dflash2_states
                .store
                .locate(Lineage::text(&conv[..row as usize], 0))
                .1
                .expect("published entry")
        };

        let head_id = publish_turn(3, 0);
        let mid_id = publish_turn(6, 3);
        let tip_id = publish_turn(9, 6);
        assert!(inner.dflash2_states.store.superseded(head_id));
        assert!(inner.dflash2_states.store.superseded(mid_id));
        assert!(!inner.dflash2_states.store.superseded(tip_id));

        let run_now = mlx_core::engine::governor::governor().now() + DELAY_SECONDS + 10.0;
        for _ in 0..16 {
            let _ = mlx_core::models::qwen3_5::dflash2_state::write_behind::run(
                &mut inner, run_now, 0, false,
            );
            drained(&tier);
            let _ = poll_offload(&mut inner);
            if inner
                .dflash2_states
                .disk
                .as_ref()
                .expect("disk")
                .write_behind
                .snapshot()
                .waiting
                == 0
            {
                break;
            }
        }
        let snap = inner
            .dflash2_states
            .disk
            .as_ref()
            .expect("disk")
            .write_behind
            .snapshot();
        assert_eq!(snap.waiting, 0, "all write-behind entries must settle");
        assert_eq!(
            snap.durable, 2,
            "Turn 1 head and newest Turn 3 must persist"
        );
        assert_eq!(
            snap.unneeded, 1,
            "superseded continuation Turn 2 must settle as Unneeded"
        );
        assert!(
            inner
                .dflash2_states
                .store
                .get(head_id)
                .expect("head")
                .disk()
                .is_some_and(|c| c.landed && !c.chain_owed),
            "Turn 1 live prompt head must persist to SSD despite being superseded"
        );
        assert!(
            inner
                .dflash2_states
                .store
                .get(mid_id)
                .expect("mid")
                .disk()
                .is_none(),
            "superseded Turn 2 continuation must NOT persist to SSD"
        );
        assert!(
            inner
                .dflash2_states
                .store
                .get(tip_id)
                .expect("tip")
                .disk()
                .is_some_and(|c| c.landed && !c.chain_owed),
            "newest Turn 3 must persist to SSD"
        );
    }

    /// Codex Round 2 regression: a preemption-promoted `StateClass::Ordinary` reply checkpoint
    /// (created without write-behind in `preempt_scheduled_cache_with_prompt` after a short,
    /// unaligned Turn 1 prompt) MUST NOT suppress `is_head` on Turn 2. Turn 2 must still be
    /// marked as the lineage's first durable prompt head and survive Turn 3 & Turn 4 superseding
    /// it before write-behind runs (while Turn 3 settles as `Unneeded` and Turn 4 persists).
    #[test]
    fn preempt_promoted_reply_checkpoint_does_not_suppress_first_durable_prompt_head() {
        use mlx_core::engine::hybrid_scheduler::HybridSchedulerBackend;
        use mlx_core::engine::scheduler::PreemptionMode;

        use crate::dflash2_state::disk::tests::{
            drained, fixture_on, persistent_test_tier, window, writable_anchor,
        };
        use mlx_core::models::qwen3_5::dflash2_state::disk::poll_offload;
        use mlx_core::models::qwen3_5::dflash2_state::write_behind::DELAY_SECONDS;

        let Some((mut inner, tier)) = fixture_on(
            0x16A0_0004,
            512,
            512,
            persistent_test_tier("qwen35-preempt-promoted-head", 1 << 30),
        ) else {
            return;
        };
        let bs = inner.paged_adapter.as_ref().expect("pool").block_size();
        let cp_blocks = 2048u32.div_ceil(bs);
        let cp_depth = cp_blocks * bs;
        let conv: Vec<u32> = (1000..1000 + (cp_blocks + 8) * bs).collect();

        // 1. Turn 1: short, unaligned prompt (< 1 block, so `prompt_replay == 0` -> no head).
        let prompt1_len = (bs.saturating_sub(4)).max(1) as usize;
        assert!(prompt1_len < bs as usize);
        open_lane_turn(&mut inner, &conv[..prompt1_len], &[], 0, 0, true, None)
            .expect("open Turn 1");
        assert_eq!(
            turn_head_boundary(&inner, 0),
            0,
            "unaligned Turn 1 prompt has no prompt head boundary"
        );

        // Turn 1 decodes a long reply (>= 2048 tokens), parks a rolling `Checkpoint` at
        // `cp_depth`, and gets preempted via `preempt_scheduled_cache_with_prompt`, promoting
        // `cp_id` to `StateClass::Ordinary` WITHOUT queueing it for write-behind.
        {
            let adapter = inner.paged_adapter.as_mut().expect("pool");
            adapter.reset_for_new_request(0).expect("reset");
            adapter.allocate_suffix_blocks(cp_depth).expect("alloc");
            adapter
                .record_tokens(&conv[..cp_depth as usize])
                .expect("record");
            adapter.register_full_blocks_for_reuse(&[], 0).expect("reg");
        }
        let cp_anchor = writable_anchor(&inner.config, window(&inner));
        let cp_id = inner
            .dflash2_states
            .store
            .insert(
                Lineage::text(&conv[..cp_depth as usize], 0),
                cp_anchor,
                StateClass::Checkpoint,
            )
            .expect("insert rolling reply checkpoint")
            .id;
        inner.sync_gdn_state_marks();
        let cp_state = inner.dflash2_states.store.checkpoint_state(cp_id);
        inner
            .dflash2_states
            .turns
            .get_mut(&0)
            .expect("Turn 1 state")
            .latest_checkpoint = cp_state;
        inner
            .preempt_scheduled_cache_with_prompt(
                0,
                prompt1_len as u32,
                0,
                PreemptionMode::Recompute,
            )
            .expect("preempt Turn 1");
        end_turn_states(&mut inner);

        assert!(
            inner
                .dflash2_states
                .store
                .get(cp_id)
                .is_some_and(|e| !e.checkpoint()),
            "preemption must promote long reply checkpoint to Ordinary"
        );
        assert!(
            !inner.dflash2_states.is_prompt_head(cp_id),
            "preemption-promoted reply checkpoint must NOT be marked as a prompt head"
        );
        assert_eq!(
            inner
                .dflash2_states
                .disk
                .as_ref()
                .expect("disk")
                .write_behind
                .snapshot()
                .waiting,
            0,
            "preemption promotion must not eagerly queue write-behind"
        );

        let publish_turn = |inner: &mut mlx_core::models::qwen3_5::model::Qwen35Inner,
                            prompt_blocks: u32,
                            cached_blocks: u32,
                            expected_head: u32|
         -> EntryId {
            let prompt_len = (prompt_blocks * bs + 4) as usize;
            let row = prompt_blocks * bs;
            let prompt = &conv[..prompt_len];
            {
                let adapter = inner.paged_adapter.as_mut().expect("pool");
                adapter.reset_for_new_request(0).expect("reset");
                adapter
                    .allocate_suffix_blocks(prompt.len() as u32)
                    .expect("alloc");
                adapter.record_tokens(prompt).expect("record");
                adapter.register_full_blocks_for_reuse(&[], 0).expect("reg");
            }
            turn_plan(inner, prompt, (cached_blocks * bs) as usize, 0, 256).expect("turn_plan");
            assert_eq!(
                turn_head_boundary(inner, 0),
                expected_head,
                "unexpected turn_head_boundary at prompt_blocks={prompt_blocks}"
            );
            let anchor = writable_anchor(&inner.config, window(inner));
            publish_reached_state(inner, row, Reached::Captured(anchor, None, false))
                .expect("publish turn boundary");
            end_turn_states(inner);
            inner
                .dflash2_states
                .store
                .locate(Lineage::text(&conv[..row as usize], 0))
                .1
                .expect("published entry")
        };

        // 2. Turn 2 extends past the promoted reply checkpoint: must STILL establish the
        //    lineage's first durable prompt head!
        let turn2_blocks = cp_blocks + 2;
        let turn2_id = publish_turn(&mut inner, turn2_blocks, cp_blocks, turn2_blocks * bs);
        assert!(
            inner.dflash2_states.is_prompt_head(turn2_id),
            "Turn 2 must be recorded as the lineage's prompt head"
        );

        // 3. Turn 3 & Turn 4 supersede Turn 2 before write-behind runs: once Turn 2 established
        //    the prompt head, Turn 3 & Turn 4 must NOT claim head status.
        let turn3_blocks = cp_blocks + 4;
        let turn3_id = publish_turn(&mut inner, turn3_blocks, turn2_blocks, 0);
        assert!(!inner.dflash2_states.is_prompt_head(turn3_id));

        let turn4_blocks = cp_blocks + 6;
        let turn4_id = publish_turn(&mut inner, turn4_blocks, turn3_blocks, 0);
        assert!(!inner.dflash2_states.is_prompt_head(turn4_id));

        assert!(inner.dflash2_states.store.superseded(turn2_id));
        assert!(inner.dflash2_states.store.superseded(turn3_id));
        assert!(!inner.dflash2_states.store.superseded(turn4_id));

        // 4. Drain write-behind past DELAY_SECONDS: Turn 2 (head) + Turn 4 (newest tip) must
        //    persist to SSD, Turn 3 (superseded non-head) settles as Unneeded, and `cp_id` stays
        //    RAM-only.
        let run_now = mlx_core::engine::governor::governor().now() + DELAY_SECONDS + 10.0;
        for _ in 0..256 {
            let _ = mlx_core::models::qwen3_5::dflash2_state::write_behind::run(
                &mut inner, run_now, 0, false,
            );
            drained(&tier);
            let _ = poll_offload(&mut inner);
            if inner
                .dflash2_states
                .disk
                .as_ref()
                .expect("disk")
                .write_behind
                .snapshot()
                .waiting
                == 0
            {
                break;
            }
        }
        let snap = inner
            .dflash2_states
            .disk
            .as_ref()
            .expect("disk")
            .write_behind
            .snapshot();
        assert_eq!(snap.waiting, 0, "all write-behind entries must settle");
        assert_eq!(
            snap.durable, 2,
            "Turn 2 durable prompt head and newest Turn 4 must persist"
        );
        assert_eq!(
            snap.unneeded, 1,
            "superseded continuation Turn 3 must settle as Unneeded"
        );
        assert!(
            inner
                .dflash2_states
                .store
                .get(cp_id)
                .expect("promoted cp")
                .disk()
                .is_none(),
            "preemption-promoted reply checkpoint was not queued for write-behind"
        );
        assert!(
            inner
                .dflash2_states
                .store
                .get(turn2_id)
                .expect("turn2")
                .disk()
                .is_some_and(|c| c.landed && !c.chain_owed),
            "Turn 2 prompt head must persist to SSD despite Turn 3 & Turn 4 superseding it"
        );
        assert!(
            inner
                .dflash2_states
                .store
                .get(turn3_id)
                .expect("turn3")
                .disk()
                .is_none(),
            "superseded Turn 3 continuation must NOT persist to SSD"
        );
        assert!(
            inner
                .dflash2_states
                .store
                .get(turn4_id)
                .expect("turn4")
                .disk()
                .is_some_and(|c| c.landed && !c.chain_owed),
            "newest Turn 4 must persist to SSD"
        );
    }
}
