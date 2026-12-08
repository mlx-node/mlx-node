use std::collections::HashMap;
use std::convert::Infallible;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::time::Duration;

use mlx_core::array::MxArray;
use mlx_core::engine::backend::{
    ChatBackend, ChunkSink, DecodeStep, PagedBackend, PagedPrefix, ResetScope, SaveStateArgs,
    TurnOutput, TurnSetup, WholeTurnArgs,
};
use mlx_core::engine::cmd::ChatCmd;
use mlx_core::engine::hybrid_scheduler::*;
use mlx_core::engine::napi_glue::chat_stream_plumbing;
use mlx_core::engine::paged_epilogue::FinalTokenPolicy;
use mlx_core::engine::plan::{ExecutionPlan, PagedAttentionPlan};
use mlx_core::engine::progress::TurnProgress;
use mlx_core::engine::scheduler::BlockTelemetry;
use mlx_core::engine::types::{ChatConfig, ChatResult, ChatStreamChunk};
use mlx_core::models::gemma4::dspark_decode::tests::tiny_qwen_tokenizer;
use mlx_core::stream::Stream;
use mlx_core::tokenizer::{ChatMessage, Qwen3Tokenizer};
use mlx_core::transformer::paged_kv_cache_adapter::{PagedKVCacheAdapter, SeqId};
use napi::bindgen_prelude::{Error, Result};

const MOCK_EOS_ID: u32 = 15;

struct DummyDecode;
impl DecodeStep for DummyDecode {
    fn forward(&mut self, _input_ids: &MxArray) -> Result<(MxArray, bool)> {
        unreachable!("greedy EOS stops on first sampled token")
    }
}

#[derive(Clone, Debug, Default)]
struct MockPagedPrefix {
    cached: usize,
    suffix: usize,
}

impl PagedPrefix for MockPagedPrefix {
    fn effective_cached_prefix_len(&self) -> usize {
        self.cached
    }
    fn suffix_len(&self) -> usize {
        self.suffix
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct DualLaneMockOwnerState {
    history: Vec<u32>,
    flat_tag: Option<u64>,
}

struct DualLaneMockBackend {
    tokenizer: Arc<Qwen3Tokenizer>,
    in_flat_lane: bool,
    active_flat_tag: Option<u64>,
    active_paged_seq: Option<SeqId>,
    active_paged_live: bool,
    cached_history: Vec<u32>,
    next_flat_tag: u64,
    released_owners: Vec<(Option<SeqId>, Option<DualLaneMockOwnerState>)>,
    installed_flat_states: Vec<DualLaneMockOwnerState>,
    installed_paged_states: Vec<(SeqId, DualLaneMockOwnerState)>,
    prefilled_chunks: Vec<Vec<u32>>,
    reset_calls: usize,
    ssd_kv_threshold: Option<i32>,
    ssd_kv_explicit_max_new_seen: std::cell::RefCell<Vec<Option<i32>>>,
    mock_paged_cache: bool,
}

impl DualLaneMockBackend {
    fn new() -> Self {
        Self {
            tokenizer: tiny_qwen_tokenizer(),
            in_flat_lane: true,
            active_flat_tag: None,
            active_paged_seq: None,
            active_paged_live: false,
            cached_history: Vec::new(),
            next_flat_tag: 1,
            released_owners: Vec::new(),
            installed_flat_states: Vec::new(),
            installed_paged_states: Vec::new(),
            prefilled_chunks: Vec::new(),
            reset_calls: 0,
            ssd_kv_threshold: None,
            ssd_kv_explicit_max_new_seen: std::cell::RefCell::new(Vec::new()),
            mock_paged_cache: false,
        }
    }
}

impl ChatBackend for DualLaneMockBackend {
    type Decode<'a> = DummyDecode;

    fn tokenizer(&self) -> Result<Arc<Qwen3Tokenizer>> {
        Ok(Arc::clone(&self.tokenizer))
    }
    fn family_name(&self) -> &'static str {
        "dual_lane_mock"
    }
    fn has_live_session(&self) -> bool {
        if self.in_flat_lane {
            self.active_flat_tag.is_some()
        } else {
            self.active_paged_live
        }
    }
    fn session_eos_id(&self, _tok: &Qwen3Tokenizer) -> Result<u32> {
        Ok(MOCK_EOS_ID)
    }
    fn render_prompt(
        &self,
        _tok: &Qwen3Tokenizer,
        messages: &[ChatMessage],
        _config: &ChatConfig,
        _preserve_thinking: bool,
    ) -> Result<Vec<u32>> {
        let text = messages.first().map_or("", |m| m.content.as_str());
        let tokens: Vec<u32> = text
            .split(',')
            .filter(|s| !s.is_empty())
            .map(|s| s.trim().parse::<u32>().expect("numeric mock prompt token"))
            .collect();
        Ok(tokens)
    }
    fn cached_token_history(&self) -> &[u32] {
        &self.cached_history
    }
    fn reset_caches(&mut self, _scope: ResetScope) -> Result<()> {
        self.reset_calls += 1;
        self.active_flat_tag = None;
        self.active_paged_live = false;
        self.cached_history.clear();
        Ok(())
    }
    fn verify_cache_prefix(&self, tokens: &[u32], reuse_cache: bool) -> usize {
        if !reuse_cache || self.active_flat_tag.is_none() {
            return 0;
        }
        let cached = &self.cached_history;
        if !cached.is_empty() && tokens.len() > cached.len() && tokens[..cached.len()] == cached[..]
        {
            cached.len()
        } else {
            0
        }
    }
    fn save_cache_state(&mut self, args: SaveStateArgs<'_>) {
        save_flat_token_history_for_test(
            args.save_tokens,
            args.generated_tokens,
            args.finish_reason == "length",
            args.reuse_cache,
            FinalTokenPolicy::KeepAllOnLength,
            &mut self.cached_history,
        );
    }
    fn eval_caches(&self) -> Result<()> {
        Ok(())
    }
    fn prefill(&mut self, prompt_tokens: &[u32], _stream: Stream) -> Result<MxArray> {
        self.prefilled_chunks.push(prompt_tokens.to_vec());
        if self.active_flat_tag.is_none() {
            let tag = self.next_flat_tag;
            self.next_flat_tag += 1;
            self.active_flat_tag = Some(tag);
        }
        let mut logits = vec![0.0f32; 16];
        logits[MOCK_EOS_ID as usize] = 10.0;
        MxArray::from_float32(&logits, &[1, 16])
    }
    fn begin_decode(&mut self, _turn: &TurnSetup<'_>) -> Result<Self::Decode<'_>> {
        Ok(DummyDecode)
    }
    fn execution_plan(&self) -> ExecutionPlan {
        ExecutionPlan {
            paged_attention: (!self.in_flat_lane).then_some(PagedAttentionPlan {
                supports_delta: false,
            }),
            ..ExecutionPlan::TEXT_ONLY
        }
    }
    fn run_paged_turn(&mut self, args: &mut WholeTurnArgs<'_>) -> Result<TurnOutput> {
        self.active_paged_live = true;
        self.cached_history = args.tokens.to_vec();
        Ok(TurnOutput::Complete(Box::new(ChatResult {
            text: String::new(),
            tool_calls: Vec::new(),
            thinking: None,
            thinking_enabled: false,
            num_tokens: 0,
            prompt_tokens: args.tokens.len() as u32,
            reasoning_tokens: 0,
            reasoning_close: None,
            reasoning_cut_at: None,
            reasoning_cycle_period: None,
            reasoning_stray_closes: None,
            finish_reason: "stop".to_string(),
            raw_text: String::new(),
            public_raw_text: None,
            cached_tokens: 0,
            performance: None,
            prompt_parts: None,
        })))
    }
}

impl PagedBackend for DualLaneMockBackend {
    type PagedDecode<'a> = DummyDecode;
    type PrefixState = MockPagedPrefix;

    fn prime_prefix_state(
        &mut self,
        plan: &[u32],
        _reuse_cache: bool,
        _block_size: usize,
        _extra_keys: &[u64],
        _cache_salt: u64,
    ) -> Result<Self::PrefixState> {
        Ok(MockPagedPrefix {
            cached: 0,
            suffix: plan.len(),
        })
    }
    fn paged_prefill(
        &mut self,
        _suffix_tokens: &[u32],
        _prefix: &Self::PrefixState,
        _stream: Stream,
    ) -> Result<MxArray> {
        unreachable!("paged_prefill unused in dual-lane mock")
    }
    fn begin_paged_decode(&mut self) -> Result<Self::PagedDecode<'_>> {
        Ok(DummyDecode)
    }
    fn finalize_paged_turn(&mut self, _reuse_cache: bool, _cache_salt: u64) {}
    fn abort_paged_turn(&mut self) {}
    fn save_paged_history(
        &mut self,
        _save_tokens: &[u32],
        _generated: &[u32],
        _keep_all: bool,
        _reuse_cache: bool,
    ) -> Result<()> {
        Ok(())
    }
}

impl HybridSchedulerBackend for DualLaneMockBackend {
    type FamilyCommand = Infallible;
    type RestoreTicket = NoRestoreTicket;
    type OwnerState = DualLaneMockOwnerState;
    type StepExecutor<'a> = HybridStepExecutor<'a, Self>;

    const SCHEDULER_NAME: &'static str = "DualLaneMock";

    fn paged_adapter(&self) -> Option<&PagedKVCacheAdapter> {
        None
    }
    fn paged_adapter_mut(&mut self) -> Option<&mut PagedKVCacheAdapter> {
        None
    }
    fn scheduler_cache_available(&self) -> bool {
        self.mock_paged_cache
    }
    fn scheduler_block_size(&self) -> Result<u32> {
        if self.mock_paged_cache {
            Ok(16)
        } else {
            Err(Error::from_reason(
                "DualLaneMock cache manager is unavailable",
            ))
        }
    }
    fn scheduler_cache_snapshot(&self) -> Result<Option<SchedulerCacheSnapshot>> {
        if self.mock_paged_cache {
            Ok(Some(SchedulerCacheSnapshot {
                blocks: BlockTelemetry {
                    total_blocks: 64,
                    free_blocks: 64,
                    reclaimable_blocks: 0,
                    allocated_blocks: 0,
                },
                max_total_blocks: 64,
                bytes_per_block: 1024,
            }))
        } else {
            Ok(None)
        }
    }
    fn max_position_embeddings(&self) -> i32 {
        1024
    }
    fn activate_paged_seq(&mut self, seq_id: SeqId) -> Result<()> {
        self.active_paged_seq = Some(seq_id);
        Ok(())
    }
    fn run_paged_decode_step_batched(&mut self, _rows: &[(SeqId, u32)]) -> Result<MxArray> {
        unreachable!("batched decode unused in dual-lane mock")
    }
    fn replace_cached_token_history(&mut self, history: Vec<u32>) {
        self.cached_history = history;
    }
    fn owner_tokens(state: &Self::OwnerState) -> &[u32] {
        &state.history
    }
    fn capture_owner_state(&mut self, _seq_id: SeqId) -> Self::OwnerState {
        DualLaneMockOwnerState {
            history: self.cached_history.clone(),
            flat_tag: None,
        }
    }
    fn release_owner_resources(
        &mut self,
        seq_id: Option<SeqId>,
        state: Option<&Self::OwnerState>,
    ) -> Result<()> {
        self.released_owners.push((seq_id, state.cloned()));
        Ok(())
    }
    fn build_scheduled_prefix(
        &self,
        _base: &Self::PrefixState,
        effective_cached_prefix_len: usize,
        suffix_len: usize,
        _full_tokens: Vec<u32>,
        _first_chunk: bool,
    ) -> Self::PrefixState {
        MockPagedPrefix {
            cached: effective_cached_prefix_len,
            suffix: suffix_len,
        }
    }
    fn step_executor(&mut self) -> Self::StepExecutor<'_> {
        HybridStepExecutor::new(self)
    }
    fn supports_exclusive_ssd_kv(&self) -> bool {
        self.ssd_kv_threshold.is_some()
    }
    fn turn_requires_exclusive_ssd_kv(
        &self,
        _seq: SeqId,
        _prompt_tokens: u32,
        explicit_max_new: Option<i32>,
    ) -> bool {
        self.ssd_kv_explicit_max_new_seen
            .borrow_mut()
            .push(explicit_max_new);
        self.ssd_kv_threshold
            .is_some_and(|threshold| explicit_max_new.is_some_and(|m| m >= threshold))
    }
}

impl DualLaneChatBarrier for DualLaneMockBackend {
    fn prepare_reset_barrier(&mut self) {}
    fn command_uses_flat_lane(&self, command: &ChatCmd) -> bool {
        chat_cmd_config(command).is_some_and(|cfg| cfg.enable_mtp == Some(true))
    }
    fn prepare_ownerless_barrier(&mut self, flat_lane: bool) {
        self.in_flat_lane = flat_lane;
    }
    fn owner_has_flat_state(state: &Self::OwnerState) -> bool {
        state.flat_tag.is_some()
    }
    fn install_flat_owner_state(&mut self, state: Self::OwnerState) {
        self.installed_flat_states.push(state.clone());
        self.in_flat_lane = true;
        self.active_flat_tag = state.flat_tag;
        self.active_paged_seq = None;
        self.active_paged_live = false;
        self.cached_history = state.history;
    }
    fn capture_flat_owner_state(&mut self) -> Self::OwnerState {
        DualLaneMockOwnerState {
            history: std::mem::take(&mut self.cached_history),
            flat_tag: self.active_flat_tag.take(),
        }
    }
    fn install_paged_owner_state(&mut self, seq_id: SeqId, state: Self::OwnerState) {
        self.installed_paged_states.push((seq_id, state.clone()));
        self.in_flat_lane = false;
        self.active_flat_tag = None;
        self.active_paged_seq = Some(seq_id);
        self.active_paged_live = false;
        self.cached_history = state.history;
    }
    fn capture_paged_owner_state(&mut self) -> Self::OwnerState {
        DualLaneMockOwnerState {
            history: self.cached_history.clone(),
            flat_tag: None,
        }
    }
}

fn mock_msg(tokens_csv: &str) -> Vec<ChatMessage> {
    vec![ChatMessage {
        role: "user".to_string(),
        content: tokens_csv.to_string(),
        tool_calls: None,
        tool_call_id: None,
        is_error: None,
        reasoning_content: None,
        thinking_enabled: None,
        images: None,
        audio: None,
    }]
}

fn mock_config(owner_id: &str, flat_lane: bool) -> ChatConfig {
    ChatConfig {
        cache_owner_id: Some(owner_id.to_string()),
        enable_mtp: Some(flat_lane),
        temperature: Some(0.0),
        max_new_tokens: Some(4),
        reuse_cache: Some(true),
        ..ChatConfig::default()
    }
}

fn run_sync_start(
    backend: &mut DualLaneMockBackend,
    owner_sequences: &mut HashMap<String, SeqId>,
    owner_states: &mut HashMap<String, DualLaneMockOwnerState>,
    next_seq_id: &mut SeqId,
    owner_id: &str,
    flat_lane: bool,
    tokens_csv: &str,
) -> ChatResult {
    let (reply, rx) = tokio::sync::oneshot::channel();
    execute_dual_lane_chat_barrier(
        backend,
        ChatCmd::SessionStart {
            messages: mock_msg(tokens_csv),
            config: mock_config(owner_id, flat_lane),
            reply,
            cancelled: Arc::new(AtomicBool::new(false)),
        },
        SchedulerOwnerContext {
            owner_sequences,
            owner_states,
            next_seq_id,
        },
    );
    rx.blocking_recv()
        .expect("SessionStart reply")
        .expect("SessionStart ok")
}

#[test]
fn flat_to_flat_session_start_preserves_owner_state_for_prefix_reuse_and_misses_cleanly() {
    let mut backend = DualLaneMockBackend::new();
    let mut owner_sequences = HashMap::new();
    let mut owner_states = HashMap::new();
    let mut next_seq_id = 1u32;

    // Turn 1 (cold flat SessionStart): populates owner-a's flat cache (tag 1) + history [1,2,3].
    let r1 = run_sync_start(
        &mut backend,
        &mut owner_sequences,
        &mut owner_states,
        &mut next_seq_id,
        "owner-a",
        true,
        "1,2,3",
    );
    assert_eq!(r1.cached_tokens, 0);
    assert_eq!(backend.released_owners.len(), 1);
    assert_eq!(backend.prefilled_chunks, vec![vec![1, 2, 3]]);
    assert!(!owner_sequences.contains_key("owner-a"));
    assert_eq!(
        owner_states.get("owner-a"),
        Some(&DualLaneMockOwnerState {
            history: vec![1, 2, 3],
            flat_tag: Some(1),
        })
    );

    // Turn 2 (flat->flat SessionStart with extending prefix): preserves flat OwnerState without
    // calling `release_owner_resources`, allowing `verify_cache_prefix` to hit and prefill only [4,5].
    backend.released_owners.clear();
    backend.installed_flat_states.clear();
    backend.prefilled_chunks.clear();
    let r2 = run_sync_start(
        &mut backend,
        &mut owner_sequences,
        &mut owner_states,
        &mut next_seq_id,
        "owner-a",
        true,
        "1,2,3,4,5",
    );
    assert!(
        backend.released_owners.is_empty(),
        "flat->flat SessionStart must preserve owner state without releasing it"
    );
    assert_eq!(
        backend.installed_flat_states,
        vec![DualLaneMockOwnerState {
            history: vec![1, 2, 3],
            flat_tag: Some(1),
        }]
    );
    assert_eq!(r2.cached_tokens, 3);
    assert_eq!(backend.prefilled_chunks, vec![vec![4, 5]]);
    assert_eq!(
        owner_states.get("owner-a"),
        Some(&DualLaneMockOwnerState {
            history: vec![1, 2, 3, 4, 5],
            flat_tag: Some(1),
        })
    );

    // Turn 3 (flat->flat StreamSessionStart): also preserves flat OwnerState and reuses prefix.
    backend.released_owners.clear();
    backend.installed_flat_states.clear();
    backend.prefilled_chunks.clear();
    let (plumbing, mut stream_rx) = chat_stream_plumbing();
    execute_dual_lane_chat_barrier(
        &mut backend,
        ChatCmd::StreamSessionStart {
            messages: mock_msg("1,2,3,4,5,6"),
            config: mock_config("owner-a", true),
            stream_tx: plumbing.stream_tx,
            cancelled: plumbing.cancelled,
        },
        SchedulerOwnerContext {
            owner_sequences: &mut owner_sequences,
            owner_states: &mut owner_states,
            next_seq_id: &mut next_seq_id,
        },
    );
    let mut done_cached = None;
    while let Ok(chunk) = stream_rx.try_recv() {
        let chunk = chunk.expect("stream chunk ok");
        if chunk.done {
            done_cached = chunk.cached_tokens;
        }
    }
    assert!(backend.released_owners.is_empty());
    assert_eq!(done_cached, Some(5));
    assert_eq!(backend.prefilled_chunks, vec![vec![6]]);

    // Turn 4 (flat->flat SessionStart with divergent prefix): state is still installed so the
    // backend's `verify_cache_prefix` misses and resets cleanly to cold prefill.
    backend.released_owners.clear();
    backend.installed_flat_states.clear();
    backend.prefilled_chunks.clear();
    let resets_before = backend.reset_calls;
    let r4 = run_sync_start(
        &mut backend,
        &mut owner_sequences,
        &mut owner_states,
        &mut next_seq_id,
        "owner-a",
        true,
        "9,8",
    );
    assert!(backend.released_owners.is_empty());
    assert_eq!(
        backend.installed_flat_states,
        vec![DualLaneMockOwnerState {
            history: vec![1, 2, 3, 4, 5, 6],
            flat_tag: Some(1),
        }]
    );
    assert_eq!(backend.reset_calls, resets_before + 1);
    assert_eq!(r4.cached_tokens, 0);
    assert_eq!(backend.prefilled_chunks, vec![vec![9, 8]]);
    assert_eq!(
        owner_states.get("owner-a"),
        Some(&DualLaneMockOwnerState {
            history: vec![9, 8],
            flat_tag: Some(2),
        })
    );
}

#[test]
fn paged_to_flat_and_flat_to_paged_session_start_release_and_reset() {
    let mut backend = DualLaneMockBackend::new();
    let mut owner_sequences = HashMap::new();
    let mut owner_states = HashMap::new();
    let mut next_seq_id = 20u32;

    // (1) Paged -> Flat: `owner_sequences` holds seq 7 -> MUST release and reset.
    owner_sequences.insert("owner-pf".to_string(), 7);
    owner_states.insert(
        "owner-pf".to_string(),
        DualLaneMockOwnerState {
            history: vec![1, 2, 3],
            flat_tag: None,
        },
    );
    let r_pf = run_sync_start(
        &mut backend,
        &mut owner_sequences,
        &mut owner_states,
        &mut next_seq_id,
        "owner-pf",
        true,
        "1,2,3,4",
    );
    assert_eq!(
        backend.released_owners,
        vec![(
            Some(7),
            Some(DualLaneMockOwnerState {
                history: vec![1, 2, 3],
                flat_tag: None,
            })
        )]
    );
    assert_eq!(
        backend.installed_flat_states,
        vec![DualLaneMockOwnerState::default()]
    );
    assert!(!owner_sequences.contains_key("owner-pf"));
    assert_eq!(r_pf.cached_tokens, 0);

    // (1b) Defensive: if `owner_sequences` still contains the owner alongside a flat state,
    // `!owners.owner_sequences.contains_key(&owner_id)` is false -> MUST release and reset.
    backend.released_owners.clear();
    backend.installed_flat_states.clear();
    owner_sequences.insert("owner-both".to_string(), 9);
    owner_states.insert(
        "owner-both".to_string(),
        DualLaneMockOwnerState {
            history: vec![1, 2, 3],
            flat_tag: Some(99),
        },
    );
    let r_both = run_sync_start(
        &mut backend,
        &mut owner_sequences,
        &mut owner_states,
        &mut next_seq_id,
        "owner-both",
        true,
        "1,2,3,4",
    );
    assert_eq!(backend.released_owners.len(), 1);
    assert_eq!(backend.released_owners[0].0, Some(9));
    assert_eq!(
        backend.installed_flat_states,
        vec![DualLaneMockOwnerState::default()]
    );
    assert!(!owner_sequences.contains_key("owner-both"));
    assert_eq!(r_both.cached_tokens, 0);

    // (2) Flat -> Paged: `flat_lane == false` -> MUST release old flat state and allocate seq.
    backend.released_owners.clear();
    backend.installed_paged_states.clear();
    owner_states.insert(
        "owner-fp".to_string(),
        DualLaneMockOwnerState {
            history: vec![1, 2, 3],
            flat_tag: Some(55),
        },
    );
    let _r_fp = run_sync_start(
        &mut backend,
        &mut owner_sequences,
        &mut owner_states,
        &mut next_seq_id,
        "owner-fp",
        false,
        "1,2,3,4",
    );
    assert_eq!(
        backend.released_owners,
        vec![(
            None,
            Some(DualLaneMockOwnerState {
                history: vec![1, 2, 3],
                flat_tag: Some(55),
            })
        )]
    );
    assert_eq!(owner_sequences.get("owner-fp"), Some(&20));
    assert_eq!(
        backend.installed_paged_states,
        vec![(20, DualLaneMockOwnerState::default())]
    );
    assert_eq!(
        owner_states.get("owner-fp"),
        Some(&DualLaneMockOwnerState {
            history: vec![1, 2, 3, 4],
            flat_tag: None,
        })
    );
}

#[test]
fn paged_to_paged_session_start_releases_and_resets() {
    let mut backend = DualLaneMockBackend::new();
    let mut owner_sequences = HashMap::new();
    let mut owner_states = HashMap::new();
    let mut next_seq_id = 30u32;

    owner_sequences.insert("owner-pp".to_string(), 11);
    owner_states.insert(
        "owner-pp".to_string(),
        DualLaneMockOwnerState {
            history: vec![1, 2, 3],
            flat_tag: None,
        },
    );

    let _r_pp = run_sync_start(
        &mut backend,
        &mut owner_sequences,
        &mut owner_states,
        &mut next_seq_id,
        "owner-pp",
        false,
        "1,2,3,4",
    );

    assert_eq!(
        backend.released_owners,
        vec![(
            Some(11),
            Some(DualLaneMockOwnerState {
                history: vec![1, 2, 3],
                flat_tag: None,
            })
        )]
    );
    assert_eq!(owner_sequences.get("owner-pp"), Some(&30));
    assert_eq!(
        backend.installed_paged_states,
        vec![(30, DualLaneMockOwnerState::default())]
    );
    assert_eq!(
        owner_states.get("owner-pp"),
        Some(&DualLaneMockOwnerState {
            history: vec![1, 2, 3, 4],
            flat_tag: None,
        })
    );
}

#[test]
fn prepare_chat_forwards_explicit_max_new_tokens_to_ssd_kv_route() {
    let mut backend = DualLaneMockBackend::new();
    backend.in_flat_lane = false;
    backend.ssd_kv_threshold = Some(100_000);
    let mut state = HybridSchedulerState::new(backend).expect("construct mock scheduler");
    let arrival = state.arrival_now();

    // 1. Default-synthesized rest-of-window budget: native must see `None`
    //    so SSD KV routing does not treat it as an explicit over-RAM request.
    let (reply1, _rx1) = tokio::sync::oneshot::channel();
    let outcome1 = state.prepare_chat(
        ChatCmd::SessionStart {
            messages: mock_msg("1,2,3"),
            config: ChatConfig {
                cache_owner_id: Some("owner-default".to_string()),
                max_new_tokens: Some(262_000),
                max_new_tokens_is_default: Some(true),
                reuse_cache: Some(true),
                ..ChatConfig::default()
            },
            reply: reply1,
            cancelled: Arc::new(AtomicBool::new(false)),
        },
        arrival,
        false,
    );
    assert!(
        !matches!(outcome1, PrepareOutcome::FallbackExclusive(_)),
        "synthesized default max_new_tokens must not trigger exclusive SSD KV fallback"
    );

    // 2. Caller-explicit large budget (`max_new_tokens_is_default: None`):
    //    native must see `Some(120_000)` and fall back to exclusive SSD KV.
    let (reply2, _rx2) = tokio::sync::oneshot::channel();
    let outcome2 = state.prepare_chat(
        ChatCmd::SessionStart {
            messages: mock_msg("1,2,3"),
            config: ChatConfig {
                cache_owner_id: Some("owner-explicit".to_string()),
                max_new_tokens: Some(120_000),
                max_new_tokens_is_default: None,
                reuse_cache: Some(true),
                ..ChatConfig::default()
            },
            reply: reply2,
            cancelled: Arc::new(AtomicBool::new(false)),
        },
        arrival,
        false,
    );
    assert!(
        matches!(outcome2, PrepareOutcome::FallbackExclusive(_)),
        "explicit max_new_tokens above threshold must fall back to exclusive SSD KV"
    );

    // 3. Caller-explicit large budget (`max_new_tokens_is_default: Some(false)`):
    //    also treated as explicit.
    let (reply3, _rx3) = tokio::sync::oneshot::channel();
    let outcome3 = state.prepare_chat(
        ChatCmd::SessionStart {
            messages: mock_msg("1,2,3"),
            config: ChatConfig {
                cache_owner_id: Some("owner-explicit-false".to_string()),
                max_new_tokens: Some(120_000),
                max_new_tokens_is_default: Some(false),
                reuse_cache: Some(true),
                ..ChatConfig::default()
            },
            reply: reply3,
            cancelled: Arc::new(AtomicBool::new(false)),
        },
        arrival,
        false,
    );
    assert!(
        matches!(outcome3, PrepareOutcome::FallbackExclusive(_)),
        "explicit max_new_tokens with max_new_tokens_is_default=false must fall back to exclusive SSD KV"
    );

    assert_eq!(
        *state.inner.ssd_kv_explicit_max_new_seen.borrow(),
        vec![None, Some(120_000), Some(120_000)]
    );
}

#[test]
fn sync_stream_backpressure_pauses_and_times_out_only_stalled_lane() {
    let mut backend = DualLaneMockBackend::new();
    backend.in_flat_lane = false;
    backend.mock_paged_cache = true;
    let mut state = HybridSchedulerState::new(backend).expect("construct mock scheduler");

    // Build two streaming lanes: lane A (tiny soft_capacity=2) and lane B (healthy).
    let (tx_a, mut rx_a) = stream_channel_with_limits_for_test(
        2,
        1,
        usize::MAX,
        usize::MAX,
        Arc::new(TurnProgress::new()),
    );
    let (tx_b, _rx_b) = stream_channel_with_limits_for_test(
        64,
        32,
        usize::MAX,
        usize::MAX,
        Arc::new(TurnProgress::new()),
    );
    let arrival = state.arrival_now();
    let prep_a = state.prepare_chat(
        ChatCmd::StreamSessionStart {
            messages: mock_msg("1,2,3"),
            config: ChatConfig {
                cache_owner_id: Some("owner-a".to_string()),
                reuse_cache: Some(true),
                max_new_tokens: Some(8),
                ..ChatConfig::default()
            },
            stream_tx: tx_a.clone(),
            cancelled: Arc::new(AtomicBool::new(false)),
        },
        arrival,
        false,
    );
    let prep_b = state.prepare_chat(
        ChatCmd::StreamSessionStart {
            messages: mock_msg("4,5,6"),
            config: ChatConfig {
                cache_owner_id: Some("owner-b".to_string()),
                reuse_cache: Some(true),
                max_new_tokens: Some(8),
                ..ChatConfig::default()
            },
            stream_tx: tx_b,
            cancelled: Arc::new(AtomicBool::new(false)),
        },
        arrival,
        false,
    );
    let PrepareOutcome::Prepared(prep_a) = prep_a else {
        panic!("expected lane A prepared");
    };
    let PrepareOutcome::Prepared(prep_b) = prep_b else {
        panic!("expected lane B prepared");
    };
    let seq_a = prep_a.seq_id;
    let seq_b = prep_b.seq_id;
    assert!(state.start_prepared_started_for_test(prep_a));
    assert!(state.start_prepared_started_for_test(prep_b));

    let delta = || ChatStreamChunk {
        text: "tok".to_string(),
        done: false,
        finish_reason: None,
        tool_calls: None,
        thinking: None,
        thinking_enabled: None,
        num_tokens: None,
        prompt_tokens: None,
        reasoning_tokens: None,
        reasoning_close: None,
        reasoning_cut_at: None,
        reasoning_cycle_period: None,
        reasoning_stray_closes: None,
        raw_text: None,
        public_raw_text: None,
        text_authoritative: None,
        cached_tokens: None,
        performance: None,
        is_reasoning: None,
        prompt_parts: None,
    };

    // 1. Fill lane A's mailbox past soft_capacity=2 -> pauses ONLY lane A.
    ChunkSink::send(&tx_a, Ok(delta()));
    ChunkSink::send(&tx_a, Ok(delta()));
    assert!(stream_tx_is_backpressured_for_test(&tx_a));

    TEST_STREAM_STALL_TIMEOUT.with(|c| c.set(Some(Duration::from_secs(60))));
    state.sync_stream_backpressure();
    let a_paused = state
        .scheduler
        .turns()
        .find(|t| t.seq_id == seq_a)
        .expect("lane A present")
        .stream_paused;
    let b_paused = state
        .scheduler
        .turns()
        .find(|t| t.seq_id == seq_b)
        .expect("lane B present")
        .stream_paused;
    assert!(a_paused, "backpressured lane A must pause");
    assert!(!b_paused, "sibling lane B must stay runnable");

    // 2. Drain lane A down to low_water -> lane A resumes cleanly.
    let _ = rx_a.try_recv().expect("delta 1");
    assert!(!stream_tx_is_backpressured_for_test(&tx_a));
    state.sync_stream_backpressure();
    assert!(
        !state
            .scheduler
            .turns()
            .find(|t| t.seq_id == seq_a)
            .unwrap()
            .stream_paused,
        "lane A must resume once mailbox drains below low-water"
    );

    // 3. Re-fill lane A and expire stall timeout -> cancels ONLY lane A; lane B survives.
    ChunkSink::send(&tx_a, Ok(delta()));
    assert!(stream_tx_is_backpressured_for_test(&tx_a));
    TEST_STREAM_STALL_TIMEOUT.with(|c| c.set(Some(Duration::from_millis(15))));
    state.sync_stream_backpressure();
    std::thread::sleep(Duration::from_millis(25));
    state.sync_stream_backpressure();
    TEST_STREAM_STALL_TIMEOUT.with(|c| c.set(None));

    assert!(
        state.scheduler.turns().all(|t| t.seq_id != seq_a),
        "stalled lane A must be removed after backpressure timeout"
    );
    assert!(
        state.scheduler.turns().any(|t| t.seq_id == seq_b),
        "sibling lane B must remain alive untouched"
    );
    assert!(stream_rx_is_stalled_aborted_for_test(&rx_a));
    let mut saw_timeout_err = false;
    while let Ok(item) = rx_a.try_recv() {
        if let Err(err) = item {
            assert!(err.reason.contains("stream_backpressure_timeout"));
            saw_timeout_err = true;
        }
    }
    assert!(
        saw_timeout_err,
        "lane A must receive stream_backpressure_timeout error"
    );
}
