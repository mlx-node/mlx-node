use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use mlx_core::engine::cmd::ChatCmd;
use mlx_core::engine::hybrid_scheduler::{HybridSchedulerBackend, SchedulerOwnerContext};
use mlx_core::engine::types::ChatConfig;
use mlx_core::models::gemma4::config::Gemma4Config;
use mlx_core::models::gemma4::model::scheduler::release_cache_owner_now_for_test;
use mlx_core::models::gemma4::model::{
    Gemma4Cmd, Gemma4Inner, Gemma4OwnerMetadata, Gemma4SchedulerOwnerState, Gemma4SchedulerState,
};

fn tiny_paged_inner() -> Gemma4Inner {
    let config = Gemma4Config {
        vocab_size: 32,
        hidden_size: 64,
        num_hidden_layers: 2,
        num_attention_heads: 2,
        num_key_value_heads: 1,
        head_dim: 32,
        intermediate_size: 128,
        rms_norm_eps: 1e-6,
        tie_word_embeddings: true,
        max_position_embeddings: 64,
        sliding_window: 16,
        layer_types: vec![
            "sliding_attention".to_string(),
            "full_attention".to_string(),
        ],
        rope_theta: 1_000_000.0,
        rope_local_base_freq: 10_000.0,
        partial_rotary_factor: 0.5,
        paged_cache_memory_mb: Some(16),
        paged_block_size: Some(8),
        use_block_paged_cache: Some(true),
        ..Gemma4Config::default()
    };
    Gemma4Inner::new(config).expect("tiny Gemma4 scheduler fixture")
}

#[test]
fn live_owner_cannot_continue_across_paged_and_flat_cache_layouts() {
    if !mlx_core::engine::persistence::compiled_forward_backend_available() {
        return;
    }
    let mut inner = tiny_paged_inner();
    // The flat lane is the ASSISTANT drafter's; without one loaded an
    // `enable_mtp` command has no flat layout to switch INTO.
    inner.draft = mlx_core::models::gemma4::dspark_decode::tests::tiny_inner_with_assistant_draft()
        .draft
        .take();
    assert!(
        mlx_core::engine::hybrid_scheduler::scheduler_max_num_seqs_for(
            inner
                .kv_cache_coordinator
                .as_ref()
                .map_or(1, |coordinator| coordinator.max_concurrent_sequences()
                    as usize),
        ) > 1,
        "shared full-attention blocks must not statically partition one max context per slot"
    );
    let inner = inner;
    let mut state = Gemma4SchedulerState::new(inner).expect("construct generic Gemma4 scheduler");
    state.owner_sequences.insert("session-a".to_string(), 7);
    state.owner_states.insert(
        "session-a".to_string(),
        Gemma4SchedulerOwnerState::default(),
    );
    let config = ChatConfig {
        cache_owner_id: Some("session-a".to_string()),
        enable_mtp: Some(true),
        ..ChatConfig::default()
    };
    let (reply, result) = tokio::sync::oneshot::channel();
    <Gemma4Inner as HybridSchedulerBackend>::execute_barrier(
        &mut state.inner,
        Gemma4Cmd::Chat(Box::new(ChatCmd::SessionContinue {
            messages: Vec::new(),
            config,
            reply,
            cancelled: Arc::new(AtomicBool::new(false)),
        })),
        SchedulerOwnerContext {
            owner_sequences: &mut state.owner_sequences,
            owner_states: &mut state.owner_states,
            next_seq_id: &mut 8,
        },
    );
    let error = result
        .blocking_recv()
        .expect("mode-switch reply")
        .expect_err("live paged-to-draft continuation must fail closed");
    assert!(error.reason.contains("cannot switch a live cache owner"));
    assert_eq!(state.owner_sequences.get("session-a"), Some(&7));
    assert!(
        state
            .owner_states
            .get("session-a")
            .is_some_and(|owner| owner.flat_caches.is_none())
    );
}

/// A DSpark command keeps the PAGED lane. `enable_mtp` alone must not
/// claim the flat cache layout any more — DSpark verifies against the
/// paged pools, and installing flat caches for its command would hide
/// those pools from the planner and silently downgrade the turn to AR.
///
/// Mutation this catches: restoring the old
/// `config.enable_mtp == Some(true)` predicate, which sends a live paged
/// owner into the flat-layout conflict below.
#[test]
fn a_dspark_command_stays_on_the_live_paged_owner() {
    if !mlx_core::engine::persistence::compiled_forward_backend_available() {
        return;
    }
    let mut inner = tiny_paged_inner();
    inner.draft = mlx_core::models::gemma4::dspark_decode::tests::tiny_inner_with_draft()
        .draft
        .take();
    let mut state = Gemma4SchedulerState::new(inner).expect("construct generic Gemma4 scheduler");
    state.owner_sequences.insert("session-a".to_string(), 7);
    state.owner_states.insert(
        "session-a".to_string(),
        Gemma4SchedulerOwnerState::default(),
    );
    let config = ChatConfig {
        cache_owner_id: Some("session-a".to_string()),
        enable_mtp: Some(true),
        ..ChatConfig::default()
    };
    let (reply, result) = tokio::sync::oneshot::channel();
    <Gemma4Inner as HybridSchedulerBackend>::execute_barrier(
        &mut state.inner,
        Gemma4Cmd::Chat(Box::new(ChatCmd::SessionContinue {
            messages: Vec::new(),
            config,
            reply,
            cancelled: Arc::new(AtomicBool::new(false)),
        })),
        SchedulerOwnerContext {
            owner_sequences: &mut state.owner_sequences,
            owner_states: &mut state.owner_states,
            next_seq_id: &mut 8,
        },
    );
    // The empty-message continuation still fails downstream; what matters
    // is that it was ADMITTED to the paged lane instead of refused as a
    // cache-layout switch.
    if let Err(error) = result.blocking_recv().expect("lane reply") {
        assert!(
            !error.reason.contains("cannot switch a live cache owner"),
            "a DSpark command must not be treated as a flat-layout owner: {}",
            error.reason
        );
    }
    assert!(
        state
            .owner_states
            .get("session-a")
            .is_none_or(|owner| owner.flat_caches.is_none()),
        "no flat cache layout may be installed for a DSpark command"
    );
}

#[test]
fn releasing_an_owner_drops_every_generic_owner_registry() {
    if !mlx_core::engine::persistence::compiled_forward_backend_available() {
        return;
    }
    let mut state =
        Gemma4SchedulerState::new(tiny_paged_inner()).expect("construct generic Gemma4 scheduler");
    state.owner_sequences.insert("session-a".to_string(), 7);
    state.inner.init_caches_sync().expect("flat caches");
    state.owner_states.insert(
        "session-a".to_string(),
        Gemma4SchedulerOwnerState {
            metadata: Gemma4OwnerMetadata {
                cached_token_history: vec![1, 2, 3],
                ..Gemma4OwnerMetadata::default()
            },
            flat_caches: state.inner.take_flat_owner_caches(),
        },
    );

    release_cache_owner_now_for_test(&mut state, "session-a").expect("release owner");
    assert!(!state.owner_sequences.contains_key("session-a"));
    assert!(!state.owner_states.contains_key("session-a"));
}
