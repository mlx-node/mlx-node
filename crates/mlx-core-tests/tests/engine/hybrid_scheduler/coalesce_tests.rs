use std::collections::{BTreeSet, HashMap, HashSet};
use std::convert::Infallible;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use mlx_core::array::MxArray;
use mlx_core::engine;
use mlx_core::engine::backend::{
    ChatBackend, DecodeStep, PagedBackend, PagedPrefix, ResetScope, SaveStateArgs, TurnSetup,
};
use mlx_core::engine::cmd::ChatCmd;
use mlx_core::engine::governor::governor::Governor;
use mlx_core::engine::governor::governor::harness::{FakeIo, G, host, model, stats};
use mlx_core::engine::hybrid_scheduler::*;
use mlx_core::engine::model_command::ModelCommand;
use mlx_core::engine::plan::ExecutionPlan;
use mlx_core::engine::scheduler::{
    MeasuredConfig, PreemptedTurn, PreemptionMode, RowStepResult, StepExecutor, StepKind, StepPlan,
    StepResult, TurnState,
};
use mlx_core::engine::types::{ChatConfig, ChatResult};
use mlx_core::model_thread::LoopControl;
use mlx_core::models::gemma4::dspark_decode::tests::{tiny_qwen_tokenizer, tiny_turn_config};
use mlx_core::stream::Stream;
use mlx_core::tokenizer::{ChatMessage, Qwen3Tokenizer};
use mlx_core::transformer::paged_kv_cache_adapter::{PagedKVCacheAdapter, SeqId};
use napi::bindgen_prelude::{Error, Result};

struct DummyDecode;
impl DecodeStep for DummyDecode {
    fn forward(&mut self, _input_ids: &MxArray) -> Result<(MxArray, bool)> {
        unreachable!("DummyDecode is unused in coalesce unit tests")
    }
}

#[derive(Clone, Debug)]
struct MockPrefix {
    cached: usize,
    suffix: usize,
}

impl PagedPrefix for MockPrefix {
    fn effective_cached_prefix_len(&self) -> usize {
        self.cached
    }
    fn suffix_len(&self) -> usize {
        self.suffix
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PublishedKind {
    OrdinaryHead,
    Checkpoint,
}

#[derive(Clone, Debug)]
struct PublishedAnchor {
    tokens: Vec<u32>,
    cache_salt: u64,
    kind: PublishedKind,
}

#[derive(Clone, Debug, Default)]
struct MockInFlightRun {
    in_flight_end: u32,
    unpublished_sub_ends: Vec<u32>,
}

struct CoalesceMockBackend {
    tokenizer: Arc<Qwen3Tokenizer>,
    max_num_seqs: usize,
    block_size: u32,
    prefill_slice: u32,
    explicit_prefill_ends: Option<Vec<u32>>,
    measured: bool,
    coalesce_min_tokens: Option<u32>,
    governor: &'static Governor,
    model_guard: Option<mlx_core::engine::governor::governor::ModelGuard<'static>>,
    probe_generation: u64,
    /// Published anchors in the simulated state store.
    published: Vec<PublishedAnchor>,
    /// Rolling checkpoint spacing (0 disables rolling checkpoints).
    rolling_interval: u32,
    /// Per-seq installed static structural capture boundaries (cleared on preempt/close).
    seq_structural_breaks: HashMap<SeqId, BTreeSet<u32>>,
    /// Per-seq dynamically registered coalescing capture boundaries (cleared on preempt/close).
    seq_shared_breaks: HashMap<SeqId, BTreeSet<u32>>,
    /// Optional cap on distinct extra capture boundaries per sequence (`structural ∪ shared`).
    max_extra_breaks: Option<usize>,
    /// Per-seq committed token count.
    seq_committed: HashMap<SeqId, u32>,
    /// Per-seq simulated in-flight run (for testing unpublished sub-slices).
    seq_in_flight: HashMap<SeqId, MockInFlightRun>,
    /// Per-seq simulated `prefill_rows_done`.
    seq_rows_done: HashMap<SeqId, u32>,
    /// Per-seq opt-out / image-lineage disqualifier for `can_lead_prefix_coalesce`.
    disqualified_leaders: HashSet<SeqId>,
    /// When `true`, `register_shared_prefill_break` always returns `false`
    /// (simulates un-promotable disposable checkpoints).
    reject_all_registrations: bool,
    /// When `true`, step execution advances `num_computed_tokens` WITHOUT
    /// publishing anchors (simulates Governor capture refusal).
    refuse_publish: bool,
    /// If set, each prefill slice advances by at most this many tokens
    /// without publishing until `publish_at_or_above` or slice end.
    pause_prefill: bool,
    /// Recorded `(seq_id, start, end)` prefill slices executed.
    executed_prefills: Vec<(SeqId, u32, u32)>,
    /// Recorded `(seq_id, cached_prefix)` prepared at admission.
    prepared_cached: HashMap<SeqId, u32>,
    /// Recorded `(seq_id, target, breakpoints)` calls to `set_seq_prefix_breakpoints`.
    recorded_set_breakpoints: Vec<(SeqId, u32, Vec<u32>)>,
    /// Recorded `(leader_seq, boundary)` accepted calls to `register_shared_prefill_break`.
    recorded_register_shared_breaks: Vec<(SeqId, u32)>,
    /// Recorded `(leader_seq, boundary)` calls to `unregister_shared_prefill_break`.
    recorded_unregister_shared_breaks: Vec<(SeqId, u32)>,
    cached_history: Vec<u32>,
}

impl CoalesceMockBackend {
    fn new(
        max_num_seqs: usize,
        measured: bool,
        coalesce_min_tokens: Option<u32>,
    ) -> (Self, Arc<FakeIo>) {
        let io = FakeIo::new(
            stats(0),
            host(32 * G, mlx_core::engine::governor::host::Pressure::Normal),
        );
        let governor: &'static Governor = Box::leak(Box::new(Governor::new(io.clone())));
        let guard = governor
            .register_model(model(16 * G, 0))
            .expect("register mock model");
        let backend = Self {
            tokenizer: tiny_qwen_tokenizer(),
            max_num_seqs,
            block_size: 32,
            prefill_slice: 4096,
            explicit_prefill_ends: None,
            measured,
            coalesce_min_tokens,
            governor,
            model_guard: Some(guard),
            probe_generation: 1,
            published: Vec::new(),
            rolling_interval: 4096,
            seq_structural_breaks: HashMap::new(),
            seq_shared_breaks: HashMap::new(),
            max_extra_breaks: None,
            seq_committed: HashMap::new(),
            seq_in_flight: HashMap::new(),
            seq_rows_done: HashMap::new(),
            disqualified_leaders: HashSet::new(),
            reject_all_registrations: false,
            refuse_publish: false,
            pause_prefill: false,
            executed_prefills: Vec::new(),
            prepared_cached: HashMap::new(),
            recorded_set_breakpoints: Vec::new(),
            recorded_register_shared_breaks: Vec::new(),
            recorded_unregister_shared_breaks: Vec::new(),
            cached_history: Vec::new(),
        };
        (backend, io)
    }

    fn seq_all_extra_breaks(&self, seq_id: SeqId) -> BTreeSet<u32> {
        let mut out = self
            .seq_structural_breaks
            .get(&seq_id)
            .cloned()
            .unwrap_or_default();
        if let Some(shared) = self.seq_shared_breaks.get(&seq_id) {
            out.extend(shared.iter().copied());
        }
        out
    }

    fn publish_anchor(&mut self, prefix: Vec<u32>, cache_salt: u64, kind: PublishedKind) {
        self.published.push(PublishedAnchor {
            tokens: prefix,
            cache_salt,
            kind,
        });
        self.probe_generation = self.probe_generation.saturating_add(1);
    }

    fn deepest_cached(&self, tokens: &[u32], cache_salt: u64) -> u32 {
        let max_strict = tokens.len().saturating_sub(1);
        self.published
            .iter()
            .filter(|anchor| {
                anchor.cache_salt == cache_salt
                    && anchor.tokens.len() <= max_strict
                    && tokens[..anchor.tokens.len()] == anchor.tokens[..]
            })
            .map(|anchor| anchor.tokens.len() as u32)
            .max()
            .unwrap_or(0)
    }
}

struct CoalesceMockExecutor<'a> {
    inner: &'a mut CoalesceMockBackend,
}

impl StepExecutor<ScheduledTurn<MockPrefix>> for CoalesceMockExecutor<'_> {
    type Error = Error;

    fn execute(
        &mut self,
        plan: &StepPlan,
        running: &mut [TurnState<ScheduledTurn<MockPrefix>>],
    ) -> Result<StepResult> {
        let mut rows = Vec::with_capacity(plan.rows.len());
        for row in &plan.rows {
            let Some(turn) = running.iter_mut().find(|t| t.seq_id == row.seq_id) else {
                continue;
            };
            if row.cancel_snapshot {
                turn.payload.failure =
                    Some(Error::from_reason(engine::session::CHAT_SESSION_CANCELLED));
                rows.push(RowStepResult {
                    seq_id: row.seq_id,
                    num_computed_tokens: row.num_tokens,
                    generated_token: None,
                    speculative: None,
                    finished: true,
                    allocation_blocked: false,
                    prefill_micros: 10,
                    prefill_in_flight: false,
                });
                continue;
            }
            match row.kind {
                StepKind::Prefill => {
                    if self.inner.pause_prefill {
                        rows.push(RowStepResult {
                            seq_id: row.seq_id,
                            num_computed_tokens: 0,
                            generated_token: None,
                            speculative: None,
                            finished: false,
                            allocation_blocked: false,
                            prefill_micros: 10,
                            prefill_in_flight: true,
                        });
                        continue;
                    }
                    let start = row.token_start;
                    let end = start.saturating_add(row.num_tokens);
                    let source = turn
                        .payload
                        .preemption_replay
                        .as_ref()
                        .map_or(turn.payload.prompt_tokens.as_slice(), |r| {
                            r.tokens.as_slice()
                        });
                    self.inner.executed_prefills.push((row.seq_id, start, end));
                    self.inner.seq_committed.insert(row.seq_id, end);
                    self.inner.seq_in_flight.remove(&row.seq_id);
                    self.inner.seq_rows_done.remove(&row.seq_id);

                    if turn.payload.reuse_cache && !self.inner.refuse_publish {
                        let extra_set = self.inner.seq_all_extra_breaks(row.seq_id);
                        for &b in &extra_set {
                            if b > start && b <= end && (b as usize) < source.len() {
                                self.inner.publish_anchor(
                                    source[..b as usize].to_vec(),
                                    turn.payload.params.cache_salt,
                                    PublishedKind::OrdinaryHead,
                                );
                            }
                        }
                        if self.inner.rolling_interval > 0 {
                            let step = self
                                .inner
                                .rolling_interval
                                .div_ceil(self.inner.block_size.max(1))
                                * self.inner.block_size.max(1);
                            let mut cp = step;
                            while (cp as usize) < source.len() && cp <= end {
                                if cp > start && !extra_set.contains(&cp) {
                                    self.inner.publish_anchor(
                                        source[..cp as usize].to_vec(),
                                        turn.payload.params.cache_salt,
                                        PublishedKind::Checkpoint,
                                    );
                                }
                                cp = cp.saturating_add(step);
                            }
                        }
                    }

                    if end as usize >= source.len() {
                        turn.payload.preemption_replay = None;
                        // Emit EOS immediately so the turn completes after prefill.
                        let eos = turn.payload.eos_id;
                        turn.payload.generated_tokens.push(eos);
                        turn.payload.finish_reason = "stop".to_string();
                        rows.push(RowStepResult {
                            seq_id: row.seq_id,
                            num_computed_tokens: row.num_tokens,
                            generated_token: Some(eos),
                            speculative: None,
                            finished: true,
                            allocation_blocked: false,
                            prefill_micros: 10,
                            prefill_in_flight: false,
                        });
                    } else {
                        rows.push(RowStepResult {
                            seq_id: row.seq_id,
                            num_computed_tokens: row.num_tokens,
                            generated_token: None,
                            speculative: None,
                            finished: false,
                            allocation_blocked: false,
                            prefill_micros: 10,
                            prefill_in_flight: false,
                        });
                    }
                }
                StepKind::Decode => {
                    let eos = turn.payload.eos_id;
                    turn.payload.generated_tokens.push(eos);
                    turn.payload.finish_reason = "stop".to_string();
                    rows.push(RowStepResult {
                        seq_id: row.seq_id,
                        num_computed_tokens: 1,
                        generated_token: Some(eos),
                        speculative: None,
                        finished: true,
                        allocation_blocked: false,
                        prefill_micros: 0,
                        prefill_in_flight: false,
                    });
                }
            }
        }
        Ok(StepResult {
            rows,
            executed_decode_batch: 0,
            executed_greedy_epilogue_batch: 0,
            rows_alloc_evicted: 0,
            prefill_wall_micros: 10,
            decode_wall_micros: 0,
        })
    }
}

impl ChatBackend for CoalesceMockBackend {
    type Decode<'a> = DummyDecode;

    fn tokenizer(&self) -> Result<Arc<Qwen3Tokenizer>> {
        Ok(Arc::clone(&self.tokenizer))
    }
    fn family_name(&self) -> &'static str {
        "coalesce_mock"
    }
    fn session_eos_id(&self, _tok: &Qwen3Tokenizer) -> Result<u32> {
        Ok(999)
    }
    fn render_prompt(
        &self,
        _tok: &Qwen3Tokenizer,
        messages: &[ChatMessage],
        _config: &ChatConfig,
        _preserve_thinking: bool,
    ) -> Result<Vec<u32>> {
        let seed = messages
            .iter()
            .flat_map(|m| m.content.as_bytes())
            .fold(1u32, |acc, &b| {
                acc.wrapping_mul(31).wrapping_add(u32::from(b))
            });
        Ok((0u32..64u32)
            .map(|i| 50_000 + ((seed.wrapping_add(i)) % 10_000))
            .collect())
    }
    fn cached_token_history(&self) -> &[u32] {
        &self.cached_history
    }
    fn reset_caches(&mut self, _scope: ResetScope) -> Result<()> {
        self.cached_history.clear();
        Ok(())
    }
    fn verify_cache_prefix(&self, _tokens: &[u32], _reuse_cache: bool) -> usize {
        0
    }
    fn save_cache_state(&mut self, _args: SaveStateArgs<'_>) {}
    fn eval_caches(&self) -> Result<()> {
        Ok(())
    }
    fn prefill(&mut self, _prompt_tokens: &[u32], _stream: Stream) -> Result<MxArray> {
        unreachable!("sync prefill unused in coalesce tests")
    }
    fn begin_decode(&mut self, _turn: &TurnSetup<'_>) -> Result<Self::Decode<'_>> {
        Ok(DummyDecode)
    }
    fn execution_plan(&self) -> ExecutionPlan {
        ExecutionPlan {
            paged_attention: Some(mlx_core::engine::plan::PagedAttentionPlan {
                supports_delta: false,
            }),
            ..ExecutionPlan::TEXT_ONLY
        }
    }
}

impl PagedBackend for CoalesceMockBackend {
    type PagedDecode<'a> = DummyDecode;
    type PrefixState = MockPrefix;

    fn prime_prefix_state(
        &mut self,
        plan: &[u32],
        reuse_cache: bool,
        _block_size: usize,
        _extra_keys: &[u64],
        cache_salt: u64,
    ) -> Result<Self::PrefixState> {
        let cached = if reuse_cache {
            self.deepest_cached(plan, cache_salt) as usize
        } else {
            0
        };
        Ok(MockPrefix {
            cached,
            suffix: plan.len().saturating_sub(cached),
        })
    }
    fn paged_prefill(
        &mut self,
        _suffix_tokens: &[u32],
        _prefix: &Self::PrefixState,
        _stream: Stream,
    ) -> Result<MxArray> {
        unreachable!("whole-turn paged_prefill unused in coalesce tests")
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

impl HybridSchedulerBackend for CoalesceMockBackend {
    type FamilyCommand = Infallible;
    type RestoreTicket = ();
    type OwnerState = Vec<u32>;
    type StepExecutor<'a> = CoalesceMockExecutor<'a>;

    const SCHEDULER_NAME: &'static str = "CoalesceMock";

    fn run_paged_decode_step_batched(&mut self, _rows: &[(SeqId, u32)]) -> Result<MxArray> {
        unreachable!("batched decode unused in coalesce tests")
    }

    fn paged_adapter(&self) -> Option<&PagedKVCacheAdapter> {
        None
    }
    fn paged_adapter_mut(&mut self) -> Option<&mut PagedKVCacheAdapter> {
        None
    }
    fn scheduler_cache_available(&self) -> bool {
        true
    }
    fn scheduler_capacity(&self) -> usize {
        self.max_num_seqs
    }
    fn scheduler_block_size(&self) -> Result<u32> {
        Ok(self.block_size)
    }
    fn scheduler_prefill_slice_tokens(&self) -> u32 {
        self.prefill_slice
    }
    fn scheduler_prefill_ends(
        &self,
        _seq_id: SeqId,
        _prompt_tokens: u32,
        _cached_prefix: u32,
    ) -> Option<Vec<u32>> {
        self.explicit_prefill_ends.clone()
    }
    fn measured_prefill_cut(&self) -> Option<MeasuredConfig> {
        self.measured.then_some(MeasuredConfig {
            native_window: 32_768,
            decode_share: 0.2,
        })
    }
    fn memory_governor(&self) -> Option<&'static Governor> {
        Some(self.governor)
    }
    fn memory_model(&self) -> u64 {
        self.model_guard.as_ref().map_or(
            0,
            mlx_core::engine::governor::governor::ModelGuard::model_id,
        )
    }
    fn max_position_embeddings(&self) -> i32 {
        65_536
    }
    fn activate_paged_seq(&mut self, _seq_id: SeqId) -> Result<()> {
        Ok(())
    }
    fn scheduled_turn_closed(&mut self, seq_id: SeqId) {
        self.seq_structural_breaks.remove(&seq_id);
        self.seq_shared_breaks.remove(&seq_id);
        self.seq_in_flight.remove(&seq_id);
        self.seq_rows_done.remove(&seq_id);
    }
    fn release_scheduled_cache(&mut self, seq_id: SeqId) -> Result<()> {
        self.seq_structural_breaks.remove(&seq_id);
        self.seq_shared_breaks.remove(&seq_id);
        self.seq_committed.remove(&seq_id);
        self.seq_in_flight.remove(&seq_id);
        self.seq_rows_done.remove(&seq_id);
        Ok(())
    }
    fn preempt_scheduled_cache_with_prompt(
        &mut self,
        seq_id: SeqId,
        _prompt_tokens: u32,
        _cache_salt: u64,
        _mode: PreemptionMode,
    ) -> Result<()> {
        // Mirrors Inkling2 `rt.release_sequence`: clears live KV & extra capture boundaries.
        self.seq_structural_breaks.remove(&seq_id);
        self.seq_shared_breaks.remove(&seq_id);
        self.seq_committed.remove(&seq_id);
        self.seq_in_flight.remove(&seq_id);
        self.seq_rows_done.remove(&seq_id);
        Ok(())
    }
    fn release_owner_resources(
        &mut self,
        seq_id: Option<SeqId>,
        _state: Option<&Self::OwnerState>,
    ) -> Result<()> {
        if let Some(seq_id) = seq_id {
            self.release_scheduled_cache(seq_id)?;
        }
        Ok(())
    }
    fn prefill_rows_done(&self, seq_id: SeqId) -> Option<u32> {
        self.seq_rows_done.get(&seq_id).copied()
    }
    fn prepare_scheduled_prefix(
        &mut self,
        seq_id: SeqId,
        tokens: &[u32],
        _owner_history: &[u32],
        reuse_cache: bool,
        cache_salt: u64,
        _block_size: u32,
    ) -> Result<ScheduledPrefixAdmission<Self::PrefixState, Self::RestoreTicket>> {
        let cached = if reuse_cache {
            self.deepest_cached(tokens, cache_salt)
        } else {
            0
        };
        self.seq_committed.insert(seq_id, cached);
        self.prepared_cached.insert(seq_id, cached);
        Ok(ScheduledPrefixAdmission::Ready(MockPrefix {
            cached: cached as usize,
            suffix: tokens.len().saturating_sub(cached as usize),
        }))
    }
    fn scheduled_prefix_probe(&self, tokens: &[u32], cache_salt: u64) -> u32 {
        self.deepest_cached(tokens, cache_salt)
    }
    fn scheduled_prefix_probe_generation(&self) -> u64 {
        self.probe_generation
    }
    fn set_seq_prefix_breakpoints(
        &mut self,
        seq_id: SeqId,
        prompt_tokens: u32,
        breakpoints: &[u32],
    ) {
        self.recorded_set_breakpoints
            .push((seq_id, prompt_tokens, breakpoints.to_vec()));
        let bs = self.block_size.max(1);
        let junction = (prompt_tokens.saturating_sub(1) / bs) * bs;
        let mut normalized = BTreeSet::new();
        for &raw in breakpoints {
            let aligned = (raw / bs) * bs;
            if aligned > 0 && aligned <= junction {
                normalized.insert(aligned);
            }
        }
        self.seq_shared_breaks.remove(&seq_id);
        if normalized.is_empty() {
            self.seq_structural_breaks.remove(&seq_id);
        } else {
            self.seq_structural_breaks.insert(seq_id, normalized);
        }
    }
    fn extra_prefill_breaks_for(
        &self,
        seq_id: SeqId,
        prompt_tokens: u32,
        cached_prefix: u32,
    ) -> Vec<u32> {
        let bs = self.block_size.max(1);
        let mut out = Vec::new();
        if self.rolling_interval > 0 {
            let step = self.rolling_interval.div_ceil(bs) * bs;
            let mut cp = step;
            while cp < prompt_tokens {
                if cp > cached_prefix {
                    out.push(cp);
                }
                cp = cp.saturating_add(step);
            }
        }
        for b in self.seq_all_extra_breaks(seq_id) {
            if b > cached_prefix && b < prompt_tokens {
                out.push(b);
            }
        }
        out.sort_unstable();
        out.dedup();
        out
    }
    fn prefix_coalesce_min_tokens(&self) -> Option<u32> {
        self.coalesce_min_tokens
    }
    fn can_lead_prefix_coalesce(&self, seq_id: SeqId) -> bool {
        !self.disqualified_leaders.contains(&seq_id)
    }
    fn register_shared_prefill_break(&mut self, leader_seq: SeqId, boundary: u32) -> bool {
        if self.reject_all_registrations || !self.can_lead_prefix_coalesce(leader_seq) {
            return false;
        }
        let bs = self.block_size.max(1);
        if boundary == 0 || !boundary.is_multiple_of(bs) {
            return false;
        }
        let committed = self.seq_committed.get(&leader_seq).copied().unwrap_or(0);
        let (in_flight_end, matches_unpublished_sub) = match self.seq_in_flight.get(&leader_seq) {
            Some(run) => (
                run.in_flight_end,
                run.unpublished_sub_ends.contains(&boundary),
            ),
            None => (0, false),
        };
        let is_future = boundary > committed.max(in_flight_end);
        if !is_future && !matches_unpublished_sub {
            return false;
        }
        let current = self.seq_all_extra_breaks(leader_seq);
        if current.contains(&boundary) {
            self.recorded_register_shared_breaks
                .push((leader_seq, boundary));
            return true;
        }
        if let Some(cap) = self.max_extra_breaks
            && current.len() >= cap
        {
            return false;
        }
        self.seq_shared_breaks
            .entry(leader_seq)
            .or_default()
            .insert(boundary);
        self.recorded_register_shared_breaks
            .push((leader_seq, boundary));
        true
    }
    fn unregister_shared_prefill_break(&mut self, leader_seq: SeqId, boundary: u32) {
        self.recorded_unregister_shared_breaks
            .push((leader_seq, boundary));
        let remove_empty = if let Some(shared) = self.seq_shared_breaks.get_mut(&leader_seq) {
            shared.remove(&boundary);
            shared.is_empty()
        } else {
            false
        };
        if remove_empty {
            self.seq_shared_breaks.remove(&leader_seq);
        }
    }
    fn build_scheduled_prefix(
        &self,
        _base: &Self::PrefixState,
        effective_cached_prefix_len: usize,
        suffix_len: usize,
        _full_tokens: Vec<u32>,
        _first_chunk: bool,
    ) -> Self::PrefixState {
        MockPrefix {
            cached: effective_cached_prefix_len,
            suffix: suffix_len,
        }
    }
    fn replace_cached_token_history(&mut self, history: Vec<u32>) {
        self.cached_history = history;
    }
    fn owner_tokens(state: &Self::OwnerState) -> &[u32] {
        state
    }
    fn install_owner_state(&mut self, _seq_id: SeqId, state: &Self::OwnerState) {
        self.cached_history = state.clone();
    }
    fn capture_owner_state(&mut self, _seq_id: SeqId) -> Self::OwnerState {
        self.cached_history.clone()
    }
    fn step_executor(&mut self) -> Self::StepExecutor<'_> {
        CoalesceMockExecutor { inner: self }
    }
}

/// Wrapper inheriting the default opt-out `HybridSchedulerBackend` coalescing methods.
struct DefaultOptOutBackend(CoalesceMockBackend);

impl ChatBackend for DefaultOptOutBackend {
    type Decode<'a> = DummyDecode;

    fn tokenizer(&self) -> Result<Arc<Qwen3Tokenizer>> {
        self.0.tokenizer()
    }
    fn family_name(&self) -> &'static str {
        "default_opt_out"
    }
    fn session_eos_id(&self, tok: &Qwen3Tokenizer) -> Result<u32> {
        self.0.session_eos_id(tok)
    }
    fn cached_token_history(&self) -> &[u32] {
        self.0.cached_token_history()
    }
    fn reset_caches(&mut self, scope: ResetScope) -> Result<()> {
        self.0.reset_caches(scope)
    }
    fn verify_cache_prefix(&self, tokens: &[u32], reuse_cache: bool) -> usize {
        self.0.verify_cache_prefix(tokens, reuse_cache)
    }
    fn save_cache_state(&mut self, args: SaveStateArgs<'_>) {
        self.0.save_cache_state(args)
    }
    fn eval_caches(&self) -> Result<()> {
        self.0.eval_caches()
    }
    fn prefill(&mut self, prompt_tokens: &[u32], stream: Stream) -> Result<MxArray> {
        self.0.prefill(prompt_tokens, stream)
    }
    fn begin_decode(&mut self, turn: &TurnSetup<'_>) -> Result<Self::Decode<'_>> {
        self.0.begin_decode(turn)
    }
    fn execution_plan(&self) -> ExecutionPlan {
        self.0.execution_plan()
    }
}

impl PagedBackend for DefaultOptOutBackend {
    type PagedDecode<'a> = DummyDecode;
    type PrefixState = MockPrefix;

    fn prime_prefix_state(
        &mut self,
        plan: &[u32],
        reuse_cache: bool,
        block_size: usize,
        extra_keys: &[u64],
        cache_salt: u64,
    ) -> Result<Self::PrefixState> {
        self.0
            .prime_prefix_state(plan, reuse_cache, block_size, extra_keys, cache_salt)
    }
    fn paged_prefill(
        &mut self,
        suffix_tokens: &[u32],
        prefix: &Self::PrefixState,
        stream: Stream,
    ) -> Result<MxArray> {
        self.0.paged_prefill(suffix_tokens, prefix, stream)
    }
    fn begin_paged_decode(&mut self) -> Result<Self::PagedDecode<'_>> {
        self.0.begin_paged_decode()
    }
    fn finalize_paged_turn(&mut self, reuse_cache: bool, cache_salt: u64) {
        self.0.finalize_paged_turn(reuse_cache, cache_salt)
    }
    fn abort_paged_turn(&mut self) {
        self.0.abort_paged_turn()
    }
    fn save_paged_history(
        &mut self,
        save_tokens: &[u32],
        generated: &[u32],
        keep_all: bool,
        reuse_cache: bool,
    ) -> Result<()> {
        self.0
            .save_paged_history(save_tokens, generated, keep_all, reuse_cache)
    }
}

impl HybridSchedulerBackend for DefaultOptOutBackend {
    type FamilyCommand = Infallible;
    type RestoreTicket = ();
    type OwnerState = Vec<u32>;
    type StepExecutor<'a> = CoalesceMockExecutor<'a>;

    const SCHEDULER_NAME: &'static str = "DefaultOptOut";

    fn run_paged_decode_step_batched(&mut self, rows: &[(SeqId, u32)]) -> Result<MxArray> {
        self.0.run_paged_decode_step_batched(rows)
    }

    fn paged_adapter(&self) -> Option<&PagedKVCacheAdapter> {
        None
    }
    fn paged_adapter_mut(&mut self) -> Option<&mut PagedKVCacheAdapter> {
        None
    }
    fn scheduler_cache_available(&self) -> bool {
        true
    }
    fn scheduler_capacity(&self) -> usize {
        self.0.max_num_seqs
    }
    fn scheduler_block_size(&self) -> Result<u32> {
        Ok(self.0.block_size)
    }
    fn scheduler_prefill_slice_tokens(&self) -> u32 {
        self.0.prefill_slice
    }
    fn measured_prefill_cut(&self) -> Option<MeasuredConfig> {
        self.0.measured_prefill_cut()
    }
    fn memory_governor(&self) -> Option<&'static Governor> {
        self.0.memory_governor()
    }
    fn memory_model(&self) -> u64 {
        self.0.memory_model()
    }
    fn max_position_embeddings(&self) -> i32 {
        self.0.max_position_embeddings()
    }
    fn activate_paged_seq(&mut self, seq_id: SeqId) -> Result<()> {
        self.0.activate_paged_seq(seq_id)
    }
    fn release_scheduled_cache(&mut self, seq_id: SeqId) -> Result<()> {
        self.0.release_scheduled_cache(seq_id)
    }
    fn release_owner_resources(
        &mut self,
        seq_id: Option<SeqId>,
        state: Option<&Self::OwnerState>,
    ) -> Result<()> {
        self.0.release_owner_resources(seq_id, state)
    }
    fn prepare_scheduled_prefix(
        &mut self,
        seq_id: SeqId,
        tokens: &[u32],
        owner_history: &[u32],
        reuse_cache: bool,
        cache_salt: u64,
        block_size: u32,
    ) -> Result<ScheduledPrefixAdmission<Self::PrefixState, Self::RestoreTicket>> {
        self.0.prepare_scheduled_prefix(
            seq_id,
            tokens,
            owner_history,
            reuse_cache,
            cache_salt,
            block_size,
        )
    }
    fn scheduled_prefix_probe(&self, tokens: &[u32], cache_salt: u64) -> u32 {
        self.0.scheduled_prefix_probe(tokens, cache_salt)
    }
    fn scheduled_prefix_probe_generation(&self) -> u64 {
        self.0.scheduled_prefix_probe_generation()
    }
    fn build_scheduled_prefix(
        &self,
        base: &Self::PrefixState,
        effective_cached_prefix_len: usize,
        suffix_len: usize,
        full_tokens: Vec<u32>,
        first_chunk: bool,
    ) -> Self::PrefixState {
        self.0.build_scheduled_prefix(
            base,
            effective_cached_prefix_len,
            suffix_len,
            full_tokens,
            first_chunk,
        )
    }
    fn replace_cached_token_history(&mut self, history: Vec<u32>) {
        self.0.replace_cached_token_history(history)
    }
    fn owner_tokens(state: &Self::OwnerState) -> &[u32] {
        state
    }
    fn install_owner_state(&mut self, seq_id: SeqId, state: &Self::OwnerState) {
        self.0.install_owner_state(seq_id, state)
    }
    fn capture_owner_state(&mut self, seq_id: SeqId) -> Self::OwnerState {
        self.0.capture_owner_state(seq_id)
    }
    fn step_executor(&mut self) -> Self::StepExecutor<'_> {
        self.0.step_executor()
    }
}

fn shared_prompt(shared_len: usize, total_len: usize, suffix_tag: u32) -> Vec<u32> {
    let mut tokens: Vec<u32> = (0..shared_len).map(|i| 10 + (i as u32 % 4000)).collect();
    for i in shared_len..total_len {
        tokens.push(5000 + suffix_tag * 1000 + (i - shared_len) as u32);
    }
    tokens
}

fn make_prepared<B: HybridSchedulerBackend>(
    state: &mut HybridSchedulerState<B>,
    owner_id: &str,
    prompt: Vec<u32>,
) -> (
    Box<PreparedTurn>,
    Arc<AtomicBool>,
    tokio::sync::oneshot::Receiver<Result<ChatResult>>,
) {
    make_prepared_with_breakpoints(state, owner_id, prompt, Vec::new())
}

fn make_prepared_with_breakpoints<B: HybridSchedulerBackend>(
    state: &mut HybridSchedulerState<B>,
    owner_id: &str,
    prompt: Vec<u32>,
    prefix_breakpoints: Vec<u32>,
) -> (
    Box<PreparedTurn>,
    Arc<AtomicBool>,
    tokio::sync::oneshot::Receiver<Result<ChatResult>>,
) {
    let seq_id = state.next_seq_id;
    state.next_seq_id = state.next_seq_id.saturating_add(1);
    state.owner_sequences.insert(owner_id.to_string(), seq_id);
    let config = ChatConfig {
        cache_owner_id: Some(owner_id.to_string()),
        reuse_cache: Some(true),
        max_new_tokens: Some(4),
        ..tiny_turn_config(None, 4)
    };
    let params = state.inner.resolve_params(&config);
    let thinking = state.inner.thinking_setup(&config);
    let admitted = engine::session::AdmittedPagedTurn {
        tokenizer: tiny_qwen_tokenizer(),
        eos_id: 999,
        close: engine::backend::ThinkEndResolution {
            think_end_id: None,
            think_end_str: None,
            thinking_end: Arc::from(Vec::new()),
            think_end_extra_ids: Vec::new(),
            think_open_id: None,
        },
        config,
        params,
        thinking,
        template_thinking_enabled: false,
        tokens: prompt,
        prefix_breakpoints,
        images: Vec::new(),
        audio: Vec::new(),
        plan: engine::plan::TurnPlan {
            is_delta: false,
            input_media: engine::plan::MediaCapabilities::NONE,
            context_media: engine::plan::MediaCapabilities::NONE,
            use_paged_attention: true,
            decoder: engine::plan::DecoderPlan::Autoregressive,
        },
        prompt_parts: None,
        turn_history_pin: None,
    };
    let (reply, rx) = tokio::sync::oneshot::channel();
    let cancel = Arc::new(AtomicBool::new(false));
    let prepared = state
        .prepare_admitted(
            admitted,
            TurnRoute {
                response: ScheduledReply::Sync(reply),
                cancelled: Arc::clone(&cancel),
                owner_id: owner_id.to_string(),
                seq_id,
                newly_assigned: true,
                arrival: state.arrival_now(),
                extra_breaks: Vec::new(),
                allow_concurrent_speculative: false,
            },
        )
        .expect("prepare_admitted");
    (prepared, cancel, rx)
}

#[test]
fn cold_prefix_coalescing_deduplicates_four_parallel_sjf_subagents() {
    let (backend, _io) = CoalesceMockBackend::new(4, true, Some(2048));
    let mut state = HybridSchedulerState::new(backend).expect("scheduler");
    let (_tx, mut rx) = tokio::sync::mpsc::unbounded_channel();

    // 4 parallel cold turns arriving in descending length order (SJF worst case),
    // all sharing 13,656 tokens (block_size=32 -> aligned shared_break = 13,632).
    let lengths = [14_500usize, 14_400, 14_300, 14_200];
    let mut replies = Vec::new();
    let mut seq_ids = Vec::new();
    for (idx, &len) in lengths.iter().enumerate() {
        let (prepared, _cancel, reply) = make_prepared(
            &mut state,
            &format!("subagent-{idx}"),
            shared_prompt(13_656, len, idx as u32 + 1),
        );
        seq_ids.push(prepared.seq_id);
        let deferred = state.start_prepared(prepared);
        assert!(!deferred, "coalescing hold must never set deferred=true");
        replies.push(reply);
    }

    // Only subagent-0 admitted as leader; subagents 1, 2, 3 are held in `self.held`.
    assert_eq!(
        state.scheduler.waiting_len() + state.scheduler.running_len(),
        1
    );
    assert_eq!(state.held.len(), 3);
    let leader_seq = seq_ids[0];
    for held in &state.held {
        let c = held.coalesce.expect("follower must be coalescing");
        assert_eq!(c.leader_seq, leader_seq);
        assert_eq!(c.target_break, 13_632);
        assert_eq!(held.overtaken, 0);
    }
    {
        let leader = state
            .scheduler
            .turns()
            .find(|t| t.seq_id == leader_seq)
            .expect("leader waiting");
        assert!(
            !leader.payload.prefix_breakpoints.contains(&13_632),
            "dynamic shared_break 13632 must stay separate from static leader.payload.prefix_breakpoints"
        );
        assert_eq!(
            state
                .shared_coalesce_breaks
                .get(&leader_seq)
                .and_then(|m| m.get(&13_632)),
            Some(&3),
            "shared_break 13632 must track exact refcount=3 in state.shared_coalesce_breaks"
        );
    }

    // Drive until all 4 subagents finish.
    for _ in 0..32 {
        if !state.has_turns() {
            break;
        }
        assert!(matches!(state.drive(&mut rx), LoopControl::Continue));
        for held in &state.held {
            if held.coalesce.is_some() {
                assert_eq!(
                    held.overtaken, 0,
                    "count_held_overtakes must skip coalescing followers"
                );
            }
        }
    }
    assert!(!state.has_turns(), "all 4 turns must finish cleanly");

    // Leader prefills from 0; all 3 followers wake with cached == 13,632!
    assert_eq!(state.inner.prepared_cached.get(&seq_ids[0]), Some(&0));
    for &follower_seq in &seq_ids[1..] {
        assert_eq!(
            state.inner.prepared_cached.get(&follower_seq),
            Some(&13_632),
            "follower seq {follower_seq} must restore cached == 13632"
        );
    }
    // Zero duplicate cold prefill slices starting at offset 0 for followers!
    let cold_starts: Vec<SeqId> = state
        .inner
        .executed_prefills
        .iter()
        .filter(|&&(_, start, _)| start == 0)
        .map(|&(seq, _, _)| seq)
        .collect();
    assert_eq!(cold_starts, vec![leader_seq]);

    for mut r in replies {
        let res = r.try_recv().expect("reply delivered").expect("turn ok");
        assert_eq!(res.finish_reason, "stop");
    }
}

#[test]
fn cold_prefix_coalescing_has_zero_hol_blocking_for_unrelated_owner() {
    let (mut backend, _io) = CoalesceMockBackend::new(4, true, Some(2048));
    backend.pause_prefill = false;
    let mut state = HybridSchedulerState::new(backend).expect("scheduler");
    let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();

    // Admit Leader #1 and coalesce Followers #2 & #3 in `self.held`.
    let (p1, _c1, mut r1) = make_prepared(&mut state, "agent-1", shared_prompt(13_656, 14_500, 1));
    let (p2, _c2, mut r2) = make_prepared(&mut state, "agent-2", shared_prompt(13_656, 14_400, 2));
    let (p3, _c3, mut r3) = make_prepared(&mut state, "agent-3", shared_prompt(13_656, 14_300, 3));
    assert!(!state.start_prepared(p1));
    assert!(!state.start_prepared(p2));
    assert!(!state.start_prepared(p3));
    assert_eq!(state.held.len(), 2);
    assert_eq!(
        state.scheduler.waiting_len() + state.scheduler.running_len(),
        1
    );

    // Unrelated explicit owner arrives while Followers #2 & #3 are held.
    let (unrelated_reply, mut unrelated_rx) = tokio::sync::oneshot::channel();
    let unrelated_cmd = ModelCommand::from_chat(ChatCmd::SessionStart {
        messages: vec![ChatMessage {
            role: "user".to_string(),
            content: "unrelated short".to_string(),
            tool_calls: None,
            tool_call_id: None,
            is_error: None,
            reasoning_content: None,
            thinking_enabled: None,
            images: None,
            audio: None,
        }],
        config: ChatConfig {
            cache_owner_id: Some("unrelated-owner".to_string()),
            reuse_cache: Some(true),
            max_new_tokens: Some(4),
            ..tiny_turn_config(None, 4)
        },
        reply: unrelated_reply,
        cancelled: Arc::new(AtomicBool::new(false)),
    });
    assert!(
        !state.waits_behind_held(&Queued::from(unrelated_cmd)),
        "unrelated owner must NOT wait behind coalesced followers in self.held"
    );

    // Admit unrelated short turn (`len = 128`, disjoint tokens) directly while Leader #1
    // has not yet reached 13,632 (takes 4 chunks of 4096).
    let (p_unrel, _cu, mut r_unrel) =
        make_prepared(&mut state, "unrelated-owner", vec![90_000; 128]);
    assert!(!state.start_prepared(p_unrel));

    // Drive ONE pass: unrelated turn (128 tok, SJF shortest) finishes immediately while
    // Followers #2 & #3 remain coalesced in `self.held`!
    assert!(matches!(state.drive(&mut rx), LoopControl::Continue));
    let unrel_res = r_unrel
        .try_recv()
        .expect("unrelated owner must finish immediately without HoL blocking")
        .expect("unrelated ok");
    assert_eq!(unrel_res.finish_reason, "stop");
    assert_eq!(
        state.held.len(),
        2,
        "coalesced followers must still be waiting while leader is < 13632"
    );
    let _ = (&tx, &mut unrelated_rx, &mut r1, &mut r2, &mut r3);
}

#[test]
fn cold_prefix_coalescing_relinks_on_leader_cancel_and_resets_stall_progress() {
    let (backend, io) = CoalesceMockBackend::new(4, true, Some(2048));
    io.with(|fake| fake.now = 10.0);
    let mut state = HybridSchedulerState::new(backend).expect("scheduler");

    // Leader #1 admits (24,000 tok so even after 8,192 computed, its remaining 15,808 >
    // Follower #1's 14,400, allowing Follower #1 to admit immediately even while cancelled
    // Leader #1 is still present in `scheduler.turns()` to exercise `is_cancelled` directly).
    let (p1, c1, _r1) = make_prepared(&mut state, "leader-1", shared_prompt(13_656, 24_000, 1));
    let leader1_seq = p1.seq_id;
    assert!(!state.start_prepared(p1));
    {
        let t1 = state
            .scheduler
            .turns_mut()
            .find(|t| t.seq_id == leader1_seq)
            .unwrap();
        t1.num_computed_tokens = 8192;
    }
    state.inner.seq_committed.insert(leader1_seq, 8192);

    // Followers #1 and #2 pin to Leader #1 at t=10.0 (`last_leader_progress == (8192, 0)`).
    let (p2, _c2, _r2) = make_prepared(&mut state, "follower-1", shared_prompt(13_656, 14_400, 2));
    let follower1_seq = p2.seq_id;
    let (p3, _c3, _r3) = make_prepared(&mut state, "follower-2", shared_prompt(13_656, 14_300, 3));
    let follower2_seq = p3.seq_id;
    assert!(!state.start_prepared(p2));
    assert!(!state.start_prepared(p3));
    assert_eq!(state.held.len(), 2);
    assert_eq!(
        state.held[1].coalesce.unwrap().last_leader_progress,
        (8192, 0)
    );

    // Advance clock to t=15.0 (+5s) and cancel Leader #1.
    io.with(|fake| fake.now = 15.0);
    c1.store(true, Ordering::Relaxed);

    // Retry held: Follower #1 promotes to new leader at (0, 0), Follower #2 relinks to it!
    assert!(!state.retry_held(None));
    assert!(
        state
            .scheduler
            .turns()
            .any(|t| t.seq_id == follower1_seq && t.num_computed_tokens == 0),
        "Follower #1 must promote to new leader at (0, 0)"
    );
    assert_eq!(state.held.len(), 1);
    assert_eq!(state.held[0].seq_id, follower2_seq);
    let relinked = state.held[0].coalesce.expect("Follower #2 must relink");
    assert_eq!(relinked.leader_seq, follower1_seq);
    assert_eq!(relinked.relinks, 1);
    assert_eq!(
        relinked.started_at, 10.0,
        "relink must preserve original started_at"
    );
    assert_eq!(
        relinked.last_progress_at, 15.0,
        "relink must reset last_progress_at to now"
    );
    assert_eq!(
        relinked.last_leader_progress,
        (0, 0),
        "relink must reset last_leader_progress to new leader's (0, 0)"
    );

    // Advance clock +7s to t=22.0 and advance new leader to (4096, 0) (< old leader's 8192!).
    // Because `last_leader_progress` was reset to (0, 0), this MUST register as progress
    // and NOT trip stall!
    io.with(|fake| fake.now = 22.0);
    state
        .scheduler
        .turns_mut()
        .find(|t| t.seq_id == follower1_seq)
        .unwrap()
        .num_computed_tokens = 4096;
    assert!(!state.retry_held(None));
    assert_eq!(state.held.len(), 1);
    let after_prog = state.held[0].coalesce.expect("still pinned after progress");
    assert_eq!(after_prog.last_leader_progress, (4096, 0));
    assert_eq!(after_prog.last_progress_at, 22.0);

    // Keep advancing `prefill_rows_done` every 5s (preventing 10s stall) up to t=69.0 (< 60s
    // from original started_at=10.0), then hit t=70.0 (== 60s from original started_at=10.0,
    // even though only 55s passed since relink at t=15.0).
    let mut rows = 100u32;
    for t in [27.0, 32.0, 37.0, 42.0, 47.0, 52.0, 57.0, 62.0, 67.0] {
        io.with(|fake| fake.now = t);
        rows += 100;
        state.inner.seq_rows_done.insert(follower1_seq, rows);
        assert!(!state.retry_held(None));
        assert_eq!(state.held.len(), 1, "still pinned at t={t}");
    }
    io.with(|fake| fake.now = 70.0);
    rows += 100;
    state.inner.seq_rows_done.insert(follower1_seq, rows);
    let mut follower2 = state.held.pop_front().unwrap();
    follower2.stored_prefix.set(Some(ProbedPrefix {
        generation: state.inner.probe_generation,
        tokens: 0,
    }));
    assert!(
        !state.coalesce_waits(&mut follower2),
        "60s hard cap from original started_at must release Follower #2 at t=70.0"
    );
    assert!(follower2.coalesce.is_none());
    assert!(follower2.coalesce_exhausted);
    assert!(
        follower2.stored_prefix.get().is_none(),
        "release must invalidate stored_prefix"
    );
}

#[test]
fn cold_prefix_coalescing_survives_leader_preemption_via_prefix_breakpoints() {
    let (backend, _io) = CoalesceMockBackend::new(4, true, Some(2048));
    let mut state = HybridSchedulerState::new(backend).expect("scheduler");
    let (_tx, mut rx) = tokio::sync::mpsc::unbounded_channel();

    // Admit Leader #1 and coalesce Follower #2 at target_break = 13,632.
    let (p1, _c1, mut r1) = make_prepared(&mut state, "leader", shared_prompt(13_656, 14_500, 1));
    let leader_seq = p1.seq_id;
    let (p2, _c2, mut r2) = make_prepared(&mut state, "follower", shared_prompt(13_656, 14_400, 2));
    let follower_seq = p2.seq_id;
    assert!(!state.start_prepared(p1));
    assert!(!state.start_prepared(p2));
    assert_eq!(state.held.len(), 1);
    assert_eq!(state.held[0].coalesce.unwrap().target_break, 13_632);

    // Drive 1 step: Leader #1 prefills one Measured unit (PREFILL_CHUNK_ROWS = 2048 < 13,632).
    assert!(matches!(state.drive(&mut rx), LoopControl::Continue));
    assert_eq!(state.held.len(), 1);
    let computed_before_preempt = state
        .scheduler
        .turns()
        .find(|t| t.seq_id == leader_seq)
        .unwrap()
        .num_computed_tokens;
    assert!(
        computed_before_preempt > 0 && computed_before_preempt < 13_632,
        "leader must make partial prefill progress below 13632 before preemption, got {computed_before_preempt}"
    );

    // Preempt Leader #1 before `target_break`: clears `seq_extra_breaks[leader_seq]`.
    let preempted = state
        .scheduler
        .preempt_running(leader_seq)
        .expect("preempt running leader");
    state.handle_preempted(PreemptedTurn {
        turn: preempted,
        blocked: true,
    });
    assert!(state.scheduler.has_preempted());
    assert!(
        state.inner.seq_all_extra_breaks(leader_seq).is_empty(),
        "preemption must have cleared live extra capture boundaries"
    );

    // Resume Leader #1 via `try_resume_preempted`: restores static breakpoints with
    // `target == replay_tokens.len()` AND re-registers active dynamic `shared_coalesce_breaks`.
    state.inner.recorded_set_breakpoints.clear();
    state.inner.recorded_register_shared_breaks.clear();
    state.try_resume_preempted();
    assert!(!state.scheduler.has_preempted());
    assert!(
        state
            .inner
            .recorded_set_breakpoints
            .iter()
            .any(|(seq, target, bps)| {
                *seq == leader_seq && *target == 14_500 && bps.is_empty()
            }),
        "try_resume_preempted must restore static prefix_breakpoints using target == replay_tokens.len()"
    );
    assert!(
        state
            .inner
            .recorded_register_shared_breaks
            .contains(&(leader_seq, 13_632)),
        "try_resume_preempted must re-register active shared_coalesce_breaks via register_shared_prefill_break"
    );
    assert!(
        state
            .inner
            .seq_shared_breaks
            .get(&leader_seq)
            .is_some_and(|s| s.contains(&13_632)),
        "13632 must be restored into leader's seq_shared_breaks"
    );

    // Drive to completion: Follower #2 MUST stay coalesced through Leader #1's resumed
    // prefill replay, then wake and hit cached == 13,632!
    for _ in 0..32 {
        if !state.has_turns() {
            break;
        }
        assert!(matches!(state.drive(&mut rx), LoopControl::Continue));
    }
    assert!(!state.has_turns());
    assert_eq!(
        state.inner.prepared_cached.get(&follower_seq),
        Some(&13_632),
        "held follower must wake and hit 13632 published after leader preemption recovery"
    );
    assert!(r1.try_recv().unwrap().is_ok());
    assert!(r2.try_recv().unwrap().is_ok());
}

#[test]
fn cold_prefix_coalescing_promotes_unpublished_in_flight_subslice_and_never_pins_disposable_checkpoint()
 {
    // Part A: un-promotable disposable rolling checkpoints -> fallback rejects them and
    // follower admits immediately rather than pinning a disposable Checkpoint!
    {
        let (mut backend, _io) = CoalesceMockBackend::new(4, true, Some(2048));
        backend.reject_all_registrations = true;
        let mut state = HybridSchedulerState::new(backend).expect("scheduler");

        let (p1, _c1, _r1) = make_prepared(&mut state, "leader", shared_prompt(13_656, 14_500, 1));
        assert!(!state.start_prepared(p1));

        let (mut p2, _c2, _r2) =
            make_prepared(&mut state, "follower", shared_prompt(13_656, 14_400, 2));
        assert!(
            !state.coalesce_waits(&mut p2),
            "un-promotable rolling checkpoints must never be pinned"
        );
        assert!(p2.coalesce.is_none());
    }

    // Part B: active in-flight run with unpublished sub-slice ends `[4096, 8192]`.
    // - Follower A shares `6016` (mid-sub-slice `4096 < 6016 < 8192`): direct registration
    //   fails, fallback promotes exact unpublished `pending_subs` end `4096` to durable
    //   `OrdinaryHead` and pins Follower A to `4096`.
    // - Follower B shares `8192` (exact `run.end`): direct registration succeeds and
    //   promotes `8192` to durable `OrdinaryHead`!
    {
        let (backend, _io) = CoalesceMockBackend::new(4, true, Some(2048));
        let mut state = HybridSchedulerState::new(backend).expect("scheduler");
        let (_tx, mut rx) = tokio::sync::mpsc::unbounded_channel();

        let (p1, _c1, _r1) = make_prepared(&mut state, "leader", shared_prompt(13_656, 14_500, 1));
        let leader_seq = p1.seq_id;
        assert!(!state.start_prepared(p1));
        state.inner.seq_committed.insert(leader_seq, 8192);
        state.inner.seq_in_flight.insert(
            leader_seq,
            MockInFlightRun {
                in_flight_end: 8192,
                unpublished_sub_ends: vec![4096, 8192],
            },
        );

        // Follower A shares 6016 tokens -> falls back to unpublished pending_sub `4096`.
        let (p_a, _ca, _ra) =
            make_prepared(&mut state, "follower-a", shared_prompt(6_016, 10_000, 2));
        let seq_a = p_a.seq_id;
        assert!(!state.start_prepared(p_a));
        assert_eq!(state.held.len(), 1);
        assert_eq!(
            state.held[0].coalesce.unwrap().target_break,
            4096,
            "fallback must promote exact unpublished pending_subs end 4096"
        );

        // Follower B shares 8192 + 10 tokens (`shared_break == 8192 == run.end`).
        let (p_b, _cb, _rb) =
            make_prepared(&mut state, "follower-b", shared_prompt(8_202, 10_000, 3));
        let seq_b = p_b.seq_id;
        assert!(!state.start_prepared(p_b));
        assert_eq!(state.held.len(), 2);
        assert_eq!(
            state.held[1].coalesce.unwrap().target_break,
            8192,
            "exact unpublished run.end 8192 must promote directly"
        );
        assert!(
            state
                .inner
                .seq_shared_breaks
                .get(&leader_seq)
                .is_some_and(|s| s.contains(&4096) && s.contains(&8192)),
            "both 4096 and 8192 must be promoted in leader's extra capture boundaries"
        );

        // Drive leader to completion and verify both anchors published as OrdinaryHead
        // and both followers hit 4096 / 8192!
        for _ in 0..32 {
            if !state.has_turns() {
                break;
            }
            assert!(matches!(state.drive(&mut rx), LoopControl::Continue));
        }
        assert!(
            state
                .inner
                .published
                .iter()
                .any(|a| { a.tokens.len() == 4096 && a.kind == PublishedKind::OrdinaryHead })
        );
        assert!(
            state
                .inner
                .published
                .iter()
                .any(|a| { a.tokens.len() == 8192 && a.kind == PublishedKind::OrdinaryHead })
        );
        assert_eq!(state.inner.prepared_cached.get(&seq_a), Some(&4096));
        assert_eq!(state.inner.prepared_cached.get(&seq_b), Some(&8192));
    }
}

#[test]
fn cold_prefix_coalescing_releases_on_governor_refusal_stall_hard_cap_and_ignores_non_opted_in_family()
 {
    // (a) `admit_prepared` called directly outside `drive_pass` reads `memory_governor().now()`
    //     directly (even when `state.pass_start == 0.0`).
    // (b) Non-Measured (Fixed) scheduler ALSO pins `target_break` into `leader.pinned_prefill_breaks`.
    {
        let (backend, io) = CoalesceMockBackend::new(4, false, Some(2048));
        io.with(|fake| fake.now = 100.0);
        let mut state = HybridSchedulerState::new(backend).expect("scheduler");
        assert_eq!(state.pass_start, 0.0, "outside drive_pass, pass_start is 0");

        let (p1, _c1, _r1) = make_prepared(&mut state, "leader", shared_prompt(13_656, 14_500, 1));
        let leader_seq = p1.seq_id;
        let t1 = state
            .admit_prepared(p1)
            .ok()
            .flatten()
            .expect("leader admitted");
        state.enqueue_turn_or_reject(t1);

        let (p2, _c2, _r2) =
            make_prepared(&mut state, "follower", shared_prompt(13_656, 14_400, 2));
        let p2 = match state.admit_prepared(p2) {
            Err(held) => held,
            Ok(_) => panic!("follower held by coalescing outside drive_pass"),
        };
        let c = p2.coalesce.expect("pinned");
        assert_eq!(c.started_at, 100.0, "must read governor.now() directly");
        assert_eq!(c.last_progress_at, 100.0);
        let leader = state
            .scheduler
            .turns()
            .find(|t| t.seq_id == leader_seq)
            .unwrap();
        assert!(
            leader.pinned_prefill_breaks.contains(&13_632),
            "non-Measured scheduler must pin target_break into leader.pinned_prefill_breaks"
        );

        // (b) Governor refusal guard: leader passes `target_break` without publishing.
        state
            .scheduler
            .turns_mut()
            .find(|t| t.seq_id == leader_seq)
            .unwrap()
            .num_computed_tokens = 13_632;
        let mut p2 = p2;
        p2.stored_prefix.set(Some(ProbedPrefix {
            generation: state.inner.probe_generation,
            tokens: 0,
        }));
        assert!(
            !state.coalesce_waits(&mut p2),
            "leader passing target_break without publishing must release follower"
        );
        assert!(p2.coalesce.is_none());
        assert!(p2.coalesce_exhausted);
        assert!(p2.stored_prefix.get().is_none());
        assert!(
            !state.coalesce_waits(&mut p2),
            "coalesce_exhausted must prevent re-pinning"
        );
    }

    // (c) 10s stall guard (including non-monotonic `prefill_rows_done` rollback oscillation).
    {
        let (backend, io) = CoalesceMockBackend::new(4, true, Some(2048));
        io.with(|fake| fake.now = 50.0);
        let mut state = HybridSchedulerState::new(backend).expect("scheduler");
        let (p1, _c1, _r1) = make_prepared(&mut state, "leader", shared_prompt(13_656, 14_500, 1));
        let leader_seq = p1.seq_id;
        assert!(!state.start_prepared(p1));
        let (mut p2, _c2, _r2) =
            make_prepared(&mut state, "follower", shared_prompt(13_656, 14_400, 2));
        assert!(state.coalesce_waits(&mut p2));

        // Advance rows_done to 500 at t=52.0 -> updates last_progress_at = 52.0.
        io.with(|fake| fake.now = 52.0);
        state.inner.seq_rows_done.insert(leader_seq, 500);
        assert!(state.coalesce_waits(&mut p2));
        assert_eq!(p2.coalesce.unwrap().last_progress_at, 52.0);

        // Rollback oscillation `(0, 500) -> (0, 0) -> (0, 500)` MUST NOT reset stall timer!
        io.with(|fake| fake.now = 58.0);
        state.inner.seq_rows_done.insert(leader_seq, 0);
        assert!(state.coalesce_waits(&mut p2));
        io.with(|fake| fake.now = 61.9);
        state.inner.seq_rows_done.insert(leader_seq, 500);
        assert!(state.coalesce_waits(&mut p2), "9.9s still within 10s stall");

        io.with(|fake| fake.now = 62.0);
        p2.stored_prefix.set(Some(ProbedPrefix {
            generation: state.inner.probe_generation,
            tokens: 0,
        }));
        assert!(!state.coalesce_waits(&mut p2), "10.0s stall must release");
        assert!(p2.coalesce.is_none());
        assert!(p2.coalesce_exhausted);
        assert!(p2.stored_prefix.get().is_none());
    }

    // (d) 60s hard wait cap despite steady leader progress.
    {
        let (backend, io) = CoalesceMockBackend::new(4, true, Some(2048));
        io.with(|fake| fake.now = 200.0);
        let mut state = HybridSchedulerState::new(backend).expect("scheduler");
        let (p1, _c1, _r1) = make_prepared(&mut state, "leader", shared_prompt(13_656, 14_500, 1));
        let leader_seq = p1.seq_id;
        assert!(!state.start_prepared(p1));
        let (mut p2, _c2, _r2) =
            make_prepared(&mut state, "follower", shared_prompt(13_656, 14_400, 2));
        assert!(state.coalesce_waits(&mut p2));

        let mut rows = 0u32;
        for step in 1..=11 {
            io.with(|fake| fake.now = 200.0 + step as f64 * 5.0);
            rows += 100;
            state.inner.seq_rows_done.insert(leader_seq, rows);
            assert!(state.coalesce_waits(&mut p2));
        }
        io.with(|fake| fake.now = 259.9);
        rows += 100;
        state.inner.seq_rows_done.insert(leader_seq, rows);
        assert!(state.coalesce_waits(&mut p2), "59.9s still within 60s cap");

        io.with(|fake| fake.now = 260.0);
        rows += 100;
        state.inner.seq_rows_done.insert(leader_seq, rows);
        assert!(
            !state.coalesce_waits(&mut p2),
            "60.0s hard cap must release"
        );
        assert!(p2.coalesce.is_none());
        assert!(p2.coalesce_exhausted);
        assert!(p2.stored_prefix.get().is_none());
    }

    // (e) `preemption_replay.is_some()` and `TurnStatus::WaitingForSsd` leader exclusion.
    {
        let (backend, _io) = CoalesceMockBackend::new(4, true, Some(2048));
        let mut state = HybridSchedulerState::new(backend).expect("scheduler");

        let (p1, _c1, _r1) = make_prepared(
            &mut state,
            "replay-leader",
            shared_prompt(13_656, 14_500, 1),
        );
        let replay_seq = p1.seq_id;
        assert!(!state.start_prepared(p1));
        {
            let t = state
                .scheduler
                .turns_mut()
                .find(|t| t.seq_id == replay_seq)
                .unwrap();
            t.payload.preemption_replay = Some(mlx_core::engine::scheduler::PreemptionReplay {
                tokens: t.payload.prompt_tokens.clone(),
                cached_prefix: 0,
                suppress_sample: false,
            });
        }
        let (mut pf1, _cf1, _rf1) = make_prepared(
            &mut state,
            "follower-replay",
            shared_prompt(13_656, 14_400, 2),
        );
        assert!(
            !state.coalesce_waits(&mut pf1),
            "unpinned follower must exclude preemption_replay leader"
        );

        // Replace with a WaitingForSsd turn and verify exclusion too.
        let _ = state.scheduler.take_waiting(replay_seq);
        let (p_ssd, _cs, _rs) =
            make_prepared(&mut state, "ssd-leader", shared_prompt(13_656, 14_500, 3));
        let ssd_seq = p_ssd.seq_id;
        assert!(!state.start_prepared(p_ssd));
        state
            .scheduler
            .park_waiting_for_ssd(ssd_seq)
            .expect("park WaitingForSsd");
        let (mut pf2, _cf2, _rf2) =
            make_prepared(&mut state, "follower-ssd", shared_prompt(13_656, 14_400, 4));
        assert!(
            !state.coalesce_waits(&mut pf2),
            "unpinned follower must exclude WaitingForSsd leader"
        );
    }

    // (f) Default-trait opt-out family keeps bit-identical admission (no coalescing).
    {
        let (inner, _io) = CoalesceMockBackend::new(4, false, Some(2048));
        let backend = DefaultOptOutBackend(inner);
        assert_eq!(backend.prefix_coalesce_min_tokens(), None);
        assert!(!backend.can_lead_prefix_coalesce(1));
        let mut state = HybridSchedulerState::new(backend).expect("scheduler");

        let (p1, _c1, _r1) =
            make_prepared(&mut state, "optout-1", shared_prompt(13_656, 14_500, 1));
        let (p2, _c2, _r2) =
            make_prepared(&mut state, "optout-2", shared_prompt(13_656, 14_400, 2));
        assert!(!state.start_prepared(p1));
        assert!(!state.start_prepared(p2));
        assert!(
            state.held.is_empty(),
            "non-opted-in family must never hold followers for coalescing"
        );
        assert_eq!(
            state.scheduler.waiting_len() + state.scheduler.running_len(),
            2
        );
    }
}

#[test]
fn blocked_release_cache_owner_does_not_hol_block_unrelated_owner_and_preserves_order() {
    let (backend, _io) = CoalesceMockBackend::new(4, true, Some(2048));
    let mut state = HybridSchedulerState::new(backend).expect("scheduler");
    let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();

    // Admit Leader #1 and hold coalescing follower for owner "A" in `self.held`.
    let (p_leader, _c_leader, mut r_leader) =
        make_prepared(&mut state, "leader", shared_prompt(13_656, 14_500, 1));
    let (p_a, _c_a, mut r_a) =
        make_prepared(&mut state, "owner-a", shared_prompt(13_656, 14_400, 2));
    assert!(!state.start_prepared(p_leader));
    assert!(!state.start_prepared(p_a));
    assert_eq!(state.held.len(), 1);
    assert!(state.cache_owner_release_blocked("owner-a"));

    // Seed an idle owner whose release behind blocked ReleaseCacheOwner("owner-a") can run immediately.
    state.owner_sequences.insert("owner-idle".to_string(), 900);
    state
        .owner_states
        .insert("owner-idle".to_string(), vec![1, 2, 3]);

    let make_short_chat = |owner: &str, text: &str| {
        let (reply, done) = tokio::sync::oneshot::channel();
        let cmd = ModelCommand::from_chat(ChatCmd::SessionStart {
            messages: vec![ChatMessage {
                role: "user".to_string(),
                content: text.to_string(),
                tool_calls: None,
                tool_call_id: None,
                is_error: None,
                reasoning_content: None,
                thinking_enabled: None,
                images: None,
                audio: None,
            }],
            config: ChatConfig {
                cache_owner_id: Some(owner.to_string()),
                reuse_cache: Some(true),
                max_new_tokens: Some(4),
                ..tiny_turn_config(None, 4)
            },
            reply,
            cancelled: Arc::new(AtomicBool::new(false)),
        });
        (cmd, done)
    };

    // Queue in `pending`:
    // 0: ReleaseCacheOwner("owner-a")   [blocked by held follower "owner-a"]
    // 1: Chat("owner-a") #2             [same owner -> MUST NOT overtake ReleaseCacheOwner("owner-a")]
    // 2: Chat("owner-b")                [unrelated -> MUST admit and finish immediately!]
    // 3: ReleaseCacheOwner("owner-idle")[unrelated -> MUST execute immediately!]
    // 4: ResetCaches                    [global barrier -> MUST NOT overtake blocked ReleaseCacheOwner("owner-a")]
    // 5: Chat("owner-c")                [after barrier -> MUST NOT overtake ResetCaches!]
    let (rel_a_tx, mut rel_a_rx) = tokio::sync::oneshot::channel();
    tx.send(ModelCommand::from_chat(ChatCmd::ReleaseCacheOwner {
        owner_id: "owner-a".to_string(),
        reply: rel_a_tx,
    }))
    .unwrap();
    let (cmd_a2, mut rx_a2) = make_short_chat("owner-a", "second turn for owner A");
    tx.send(cmd_a2).unwrap();
    let (cmd_b, mut rx_b) = make_short_chat("owner-b", "unrelated short B");
    tx.send(cmd_b).unwrap();
    let (rel_idle_tx, mut rel_idle_rx) = tokio::sync::oneshot::channel();
    tx.send(ModelCommand::from_chat(ChatCmd::ReleaseCacheOwner {
        owner_id: "owner-idle".to_string(),
        reply: rel_idle_tx,
    }))
    .unwrap();
    let (reset_tx, mut reset_rx) = tokio::sync::oneshot::channel();
    tx.send(ModelCommand::from_chat(ChatCmd::ResetCaches {
        reply: reset_tx,
    }))
    .unwrap();
    let (cmd_c, mut rx_c) = make_short_chat("owner-c", "after reset barrier C");
    tx.send(cmd_c).unwrap();

    // Pass 1: owner-b admits and finishes immediately (SJF shortest), owner-idle releases
    // immediately, while ReleaseCacheOwner("owner-a"), Chat("owner-a")#2, ResetCaches, and
    // Chat("owner-c") stay safely ordered in `pending`!
    assert!(matches!(state.drive(&mut rx), LoopControl::Continue));
    assert!(
        matches!(rx_b.try_recv(), Ok(Ok(_))),
        "unrelated owner-b must admit and finish immediately without HoL blocking behind ReleaseCacheOwner(owner-a)"
    );
    assert!(
        matches!(rel_idle_rx.try_recv(), Ok(Ok(()))),
        "unrelated idle ReleaseCacheOwner must run without HoL blocking"
    );
    assert!(
        rel_a_rx.try_recv().is_err(),
        "blocked ReleaseCacheOwner(owner-a) must still wait for held owner-a"
    );
    assert!(
        rx_a2.try_recv().is_err(),
        "second Chat(owner-a) must NOT overtake ReleaseCacheOwner(owner-a)"
    );
    assert!(
        reset_rx.try_recv().is_err(),
        "ResetCaches global barrier must NOT overtake blocked ReleaseCacheOwner(owner-a)"
    );
    assert!(
        rx_c.try_recv().is_err(),
        "Chat(owner-c) behind ResetCaches must NOT overtake ResetCaches"
    );
    assert_eq!(state.held.len(), 1, "owner-a follower still coalescing");

    // Drive until ReleaseCacheOwner("owner-a") runs, and verify owner-a's second turn
    // NEVER completes before ReleaseCacheOwner("owner-a") resolves!
    let mut rel_a_done = false;
    let mut a2_done = false;
    let mut reset_done = false;
    let mut c_done = false;
    for _ in 0..64 {
        if !state.has_turns() {
            break;
        }
        assert!(matches!(state.drive(&mut rx), LoopControl::Continue));
        if !rel_a_done && matches!(rel_a_rx.try_recv(), Ok(Ok(()))) {
            rel_a_done = true;
        }
        if !a2_done && matches!(rx_a2.try_recv(), Ok(Ok(_))) {
            assert!(
                rel_a_done,
                "Chat(owner-a)#2 completed before ReleaseCacheOwner(owner-a)!"
            );
            a2_done = true;
        }
        if !reset_done && matches!(reset_rx.try_recv(), Ok(Ok(()))) {
            assert!(a2_done, "ResetCaches ran before earlier Chat(owner-a)#2!");
            reset_done = true;
        }
        if !c_done && matches!(rx_c.try_recv(), Ok(Ok(_))) {
            assert!(reset_done, "Chat(owner-c) ran before ResetCaches barrier!");
            c_done = true;
        }
    }
    assert!(!state.has_turns());
    assert!(matches!(r_leader.try_recv(), Ok(Ok(_))));
    assert!(matches!(r_a.try_recv(), Ok(Ok(_))));
    assert!(rel_a_done && a2_done && reset_done && c_done);
}

#[test]
fn coalesce_follower_detach_unregisters_dynamic_breaks_and_preserves_refcounts_and_static_breaks() {
    // (a) Sole follower cancel frees 8-cap slot, drops non-Measured pinned break, and prevents
    //     leader from capturing an orphaned OrdinaryHead anchor.
    {
        let (mut backend, _io) = CoalesceMockBackend::new(4, false, Some(2048));
        backend.max_extra_breaks = Some(8);
        let mut state = HybridSchedulerState::new(backend).expect("scheduler");
        let (_tx, mut rx) = tokio::sync::mpsc::unbounded_channel();

        let (p_leader, _cl, mut r_leader) =
            make_prepared(&mut state, "leader", shared_prompt(14_000, 14_500, 1));
        let leader_seq = p_leader.seq_id;
        assert!(!state.start_prepared(p_leader));

        // Fill 7 distinct dynamic boundaries on leader (`2048 + 32*k` for k=0..7).
        let mut other_cancels = Vec::new();
        for k in 0u32..7 {
            let shared = 2_048 + 32 * k;
            let (pf, cf, _rf) = make_prepared(
                &mut state,
                &format!("other-{k}"),
                shared_prompt(shared as usize + 5, 14_400, 10 + k),
            );
            assert!(!state.start_prepared(pf));
            other_cancels.push(cf);
        }
        // 8th distinct boundary: `13_632`.
        let (p_cancel, c_cancel, mut r_cancel) =
            make_prepared(&mut state, "cancel-me", shared_prompt(13_656, 14_400, 2));
        assert!(!state.start_prepared(p_cancel));
        assert_eq!(state.inner.seq_all_extra_breaks(leader_seq).len(), 8);
        assert!(
            state
                .scheduler
                .turns()
                .find(|t| t.seq_id == leader_seq)
                .unwrap()
                .pinned_prefill_breaks
                .contains(&13_632)
        );

        // At cap 8, a 9th distinct boundary (`13_664`) cannot register directly and falls back
        // to `13_632` (or if we try directly on backend it returns false).
        assert!(
            !state
                .inner
                .register_shared_prefill_break(leader_seq, 13_664),
            "9th distinct boundary must be rejected while cap 8 is full"
        );

        // Cancel the sole follower holding `13_632` and reap cancelled waiters.
        c_cancel.store(true, Ordering::Relaxed);
        state.reap_cancelled_waiters();
        assert!(matches!(r_cancel.try_recv(), Ok(Err(_))));
        assert!(
            state
                .inner
                .recorded_unregister_shared_breaks
                .contains(&(leader_seq, 13_632)),
            "cancelling sole follower must unregister 13632 from leader"
        );
        assert!(
            !state
                .inner
                .seq_all_extra_breaks(leader_seq)
                .contains(&13_632),
            "orphaned 13632 must be removed from backend shared breaks"
        );
        {
            let leader = state
                .scheduler
                .turns()
                .find(|t| t.seq_id == leader_seq)
                .unwrap();
            assert!(
                !state
                    .shared_coalesce_breaks
                    .get(&leader_seq)
                    .is_some_and(|m| m.contains_key(&13_632))
            );
            assert!(
                !leader.pinned_prefill_breaks.contains(&13_632),
                "non-Measured leader must drop orphaned 13632 from pinned_prefill_breaks"
            );
        }

        // The freed cap slot now accepts a new live follower at `13_664`!
        let (p_live, _c_live, mut r_live) = make_prepared(
            &mut state,
            "live-follower",
            shared_prompt(13_680, 14_400, 3),
        );
        let live_seq = p_live.seq_id;
        assert!(!state.start_prepared(p_live));
        assert_eq!(
            state.held.back().unwrap().coalesce.unwrap().target_break,
            13_664,
            "freed cap slot must allow new live follower to pin 13664"
        );

        // Cancel the 7 filler followers so only `live-follower` (13_664) remains.
        for cf in other_cancels {
            cf.store(true, Ordering::Relaxed);
        }
        state.reap_cancelled_waiters();

        for _ in 0..32 {
            if !state.has_turns() {
                break;
            }
            assert!(matches!(state.drive(&mut rx), LoopControl::Continue));
        }
        assert!(matches!(r_leader.try_recv(), Ok(Ok(_))));
        assert!(matches!(r_live.try_recv(), Ok(Ok(_))));
        assert_eq!(state.inner.prepared_cached.get(&live_seq), Some(&13_664));
        assert!(
            !state
                .inner
                .published
                .iter()
                .any(|a| a.tokens.len() == 13_632 && a.kind == PublishedKind::OrdinaryHead),
            "leader must NOT publish an OrdinaryHead anchor at orphaned 13632"
        );
        assert!(
            state
                .inner
                .published
                .iter()
                .any(|a| a.tokens.len() == 13_664 && a.kind == PublishedKind::OrdinaryHead),
            "leader must publish OrdinaryHead at live follower's 13664"
        );
    }

    // (b) Stall timeout, 60s hard-cap timeout, and relink all unregister from the old leader.
    {
        let (backend, io) = CoalesceMockBackend::new(4, true, Some(2048));
        io.with(|fake| fake.now = 10.0);
        let mut state = HybridSchedulerState::new(backend).expect("scheduler");
        let (p1, _c1, _r1) =
            make_prepared(&mut state, "leader-1", shared_prompt(13_656, 14_500, 1));
        let leader1_seq = p1.seq_id;
        assert!(!state.start_prepared(p1));

        // Stall timeout unregisters 13_632.
        let (mut p_stall, _cs, _rs) =
            make_prepared(&mut state, "stall-f", shared_prompt(13_656, 14_400, 2));
        assert!(state.coalesce_waits(&mut p_stall));
        assert!(
            state
                .inner
                .seq_all_extra_breaks(leader1_seq)
                .contains(&13_632)
        );
        io.with(|fake| fake.now = 20.0);
        assert!(!state.coalesce_waits(&mut p_stall));
        assert!(
            !state
                .inner
                .seq_all_extra_breaks(leader1_seq)
                .contains(&13_632),
            "stall timeout must unregister 13632 from leader"
        );

        // Hard-cap timeout unregisters 13_600.
        let (mut p_cap, _cc, _rc) =
            make_prepared(&mut state, "cap-f", shared_prompt(13_620, 14_400, 3));
        assert!(state.coalesce_waits(&mut p_cap));
        assert!(
            state
                .inner
                .seq_all_extra_breaks(leader1_seq)
                .contains(&13_600)
        );
        io.with(|fake| fake.now = 80.0);
        assert!(!state.coalesce_waits(&mut p_cap));
        assert!(
            !state
                .inner
                .seq_all_extra_breaks(leader1_seq)
                .contains(&13_600),
            "60s hard cap must unregister 13600 from leader"
        );

        // Relink unregisters from old disqualified leader1 and registers on leader2.
        let (mut p_rel, _cr, _rr) =
            make_prepared(&mut state, "relink-f", shared_prompt(13_656, 14_400, 4));
        assert!(state.coalesce_waits(&mut p_rel));
        assert!(
            state
                .inner
                .seq_all_extra_breaks(leader1_seq)
                .contains(&13_632)
        );
        // Admit a second eligible leader (bypassing coalescing via exhausted flag).
        let (mut p2, _c2, _r2) =
            make_prepared(&mut state, "leader-2", shared_prompt(13_656, 14_450, 5));
        let leader2_seq = p2.seq_id;
        p2.coalesce_exhausted = true;
        assert!(!state.start_prepared(p2));
        state.inner.disqualified_leaders.insert(leader1_seq);
        assert!(state.coalesce_waits(&mut p_rel));
        assert_eq!(p_rel.coalesce.unwrap().leader_seq, leader2_seq);
        assert!(
            !state
                .inner
                .seq_all_extra_breaks(leader1_seq)
                .contains(&13_632),
            "relink must unregister 13632 from old leader1"
        );
        assert!(
            state
                .inner
                .seq_all_extra_breaks(leader2_seq)
                .contains(&13_632),
            "relink must register 13632 on new leader2"
        );
    }

    // (c) Two followers share the same dynamic boundary: cancelling one keeps it pinned until
    //     the second detaches.
    {
        let (backend, _io) = CoalesceMockBackend::new(4, false, Some(2048));
        let mut state = HybridSchedulerState::new(backend).expect("scheduler");
        let (p_leader, _cl, _rl) =
            make_prepared(&mut state, "leader", shared_prompt(13_656, 14_500, 1));
        let leader_seq = p_leader.seq_id;
        assert!(!state.start_prepared(p_leader));

        let (pf1, cf1, _rf1) = make_prepared(&mut state, "f1", shared_prompt(13_656, 14_400, 2));
        let (pf2, cf2, _rf2) = make_prepared(&mut state, "f2", shared_prompt(13_656, 14_300, 3));
        assert!(!state.start_prepared(pf1));
        assert!(!state.start_prepared(pf2));
        assert_eq!(
            state
                .shared_coalesce_breaks
                .get(&leader_seq)
                .and_then(|m| m.get(&13_632)),
            Some(&2)
        );

        // Cancel f1 -> refcount 2 -> 1, boundary STAYS pinned!
        cf1.store(true, Ordering::Relaxed);
        state.reap_cancelled_waiters();
        assert!(
            state
                .inner
                .seq_all_extra_breaks(leader_seq)
                .contains(&13_632),
            "boundary must stay pinned while second follower still waits"
        );
        {
            let leader = state
                .scheduler
                .turns()
                .find(|t| t.seq_id == leader_seq)
                .unwrap();
            assert_eq!(
                state
                    .shared_coalesce_breaks
                    .get(&leader_seq)
                    .and_then(|m| m.get(&13_632)),
                Some(&1)
            );
            assert!(leader.pinned_prefill_breaks.contains(&13_632));
        }

        // Cancel f2 -> refcount 1 -> 0, boundary IS unregistered!
        cf2.store(true, Ordering::Relaxed);
        state.reap_cancelled_waiters();
        assert!(
            !state
                .inner
                .seq_all_extra_breaks(leader_seq)
                .contains(&13_632),
            "boundary must be unregistered once last follower detaches"
        );
        {
            let leader = state
                .scheduler
                .turns()
                .find(|t| t.seq_id == leader_seq)
                .unwrap();
            assert!(
                !state
                    .shared_coalesce_breaks
                    .get(&leader_seq)
                    .is_some_and(|m| m.contains_key(&13_632))
            );
            assert!(!leader.pinned_prefill_breaks.contains(&13_632));
        }
    }

    // (d) Follower pins onto a boundary that is ALSO a leader static structural breakpoint
    //     (stored raw unaligned `13_640` flooring to `13_632`) and cancels -> static structural
    //     breakpoint is preserved and still publishes!
    {
        let (backend, _io) = CoalesceMockBackend::new(4, false, Some(2048));
        let mut state = HybridSchedulerState::new(backend).expect("scheduler");
        let (_tx, mut rx) = tokio::sync::mpsc::unbounded_channel();

        let (p_leader, _cl, mut r_leader) = make_prepared_with_breakpoints(
            &mut state,
            "static-leader",
            shared_prompt(13_656, 14_500, 1),
            vec![13_640], // floors to 13_632 with block_size = 32
        );
        let leader_seq = p_leader.seq_id;
        assert!(!state.start_prepared(p_leader));
        assert!(
            state
                .inner
                .seq_structural_breaks
                .get(&leader_seq)
                .is_some_and(|s| s.contains(&13_632))
        );

        let (pf, cf, _rf) = make_prepared(
            &mut state,
            "static-follower",
            shared_prompt(13_656, 14_400, 2),
        );
        assert!(!state.start_prepared(pf));
        cf.store(true, Ordering::Relaxed);
        state.reap_cancelled_waiters();

        assert!(
            state
                .inner
                .seq_structural_breaks
                .get(&leader_seq)
                .is_some_and(|s| s.contains(&13_632)),
            "cancelling follower must preserve leader's static structural breakpoint 13632"
        );
        assert!(
            state
                .scheduler
                .turns()
                .find(|t| t.seq_id == leader_seq)
                .unwrap()
                .pinned_prefill_breaks
                .contains(&13_632),
            "non-Measured leader must preserve static structural breakpoint in pinned_prefill_breaks"
        );

        for _ in 0..32 {
            if !state.has_turns() {
                break;
            }
            assert!(matches!(state.drive(&mut rx), LoopControl::Continue));
        }
        assert!(matches!(r_leader.try_recv(), Ok(Ok(_))));
        assert!(
            state
                .inner
                .published
                .iter()
                .any(|a| a.tokens.len() == 13_632 && a.kind == PublishedKind::OrdinaryHead),
            "leader must still publish static structural OrdinaryHead at 13632"
        );
    }
}

#[test]
fn plan_prefill_breaks_marks_exact_only_for_scheduler_prefill_ends() {
    let (mut backend, _io) = CoalesceMockBackend::new(4, false, None);
    backend.prefill_slice = 1024;
    backend.rolling_interval = 0;

    // Default fixed chunking (`scheduler_prefill_ends` -> `None`) must NOT
    // mark `exact`, keeping `.min(budget)` slicing for non-pinned families.
    let default_plan = plan_prefill_breaks(&backend, 1, 0, 2500, Vec::new());
    assert_eq!(default_plan.breaks, vec![1024, 2048, 2500]);
    assert!(!default_plan.whole);
    assert!(!default_plan.exact);

    // Explicit `scheduler_prefill_ends` -> `Some(ends)` marks `exact = true`
    // both in `plan_prefill_breaks` and on admitted `TurnState`.
    backend.explicit_prefill_ends = Some(vec![736, 1760, 2500]);
    let exact_plan = plan_prefill_breaks(&backend, 1, 0, 2500, Vec::new());
    assert_eq!(exact_plan.breaks, vec![736, 1760, 2500]);
    assert!(!exact_plan.whole);
    assert!(exact_plan.exact);

    let mut state = HybridSchedulerState::new(backend).expect("scheduler");
    let (prepared, _cancel, _reply) =
        make_prepared(&mut state, "exact-owner", shared_prompt(1000, 2500, 1));
    let seq_id = prepared.seq_id;
    assert!(!state.start_prepared(prepared));
    let turn = state
        .scheduler
        .turns()
        .find(|t| t.seq_id == seq_id)
        .expect("admitted turn");
    assert!(turn.exact_prefill_breaks);
    assert_eq!(turn.pinned_prefill_breaks, vec![736, 1760, 2500]);
}

#[test]
fn release_cache_owner_drains_idle_owners_while_exclusive_barrier_is_pending() {
    let make_msg = |text: &str, with_image: bool| ChatMessage {
        role: "user".to_string(),
        content: text.to_string(),
        tool_calls: None,
        tool_call_id: None,
        is_error: None,
        reasoning_content: None,
        thinking_enabled: None,
        images: with_image.then(|| vec![napi::bindgen_prelude::Uint8Array::new(vec![1, 2, 3])]),
        audio: None,
    };
    let make_owner_cfg = |owner: &str| ChatConfig {
        cache_owner_id: Some(owner.to_string()),
        reuse_cache: Some(true),
        max_new_tokens: Some(4),
        ..tiny_turn_config(None, 4)
    };

    // Part A: An active scheduled lane is running when an image barrier enters
    // `exclusive_lane` (`has_pending_control() == true`). Idle owners must be
    // released immediately — both on the pass that enqueues the barrier and on
    // subsequent passes while waiting for the active lane to drain — while:
    //   - the still-running owner,
    //   - the pending barrier command's own owner,
    //   - an owner queued behind an earlier pending turn for that same owner,
    //   - an owner queued behind an earlier pending `ResetCaches`
    // all remain safely blocked.
    {
        let (backend, _io) = CoalesceMockBackend::new(4, false, None);
        let mut state = HybridSchedulerState::new(backend).expect("scheduler");
        let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();

        let (p_active, _c_active, _r_active) =
            make_prepared(&mut state, "owner-active", shared_prompt(13_656, 14_500, 1));
        assert!(!state.start_prepared(p_active));

        for (owner, seq_id) in [
            ("owner-idle-same-pass", 900u32),
            ("owner-idle-later", 901u32),
            ("owner-barrier", 902u32),
            ("owner-queued-turn", 903u32),
            ("owner-behind-reset", 904u32),
        ] {
            state.owner_sequences.insert(owner.to_string(), seq_id);
            state.owner_states.insert(owner.to_string(), vec![1, 2, 3]);
            state.inner.seq_committed.insert(seq_id, 128);
        }

        // Pass 1: Image barrier for "owner-barrier" followed immediately by
        // ReleaseCacheOwner("owner-idle-same-pass") in the same batch.
        let (img_reply, _img_rx) = tokio::sync::oneshot::channel();
        tx.send(ModelCommand::from_chat(ChatCmd::SessionStart {
            messages: vec![make_msg("describe image", true)],
            config: make_owner_cfg("owner-barrier"),
            reply: img_reply,
            cancelled: Arc::new(AtomicBool::new(false)),
        }))
        .unwrap();
        let (rel_same_tx, mut rel_same_rx) = tokio::sync::oneshot::channel();
        tx.send(ModelCommand::from_chat(ChatCmd::ReleaseCacheOwner {
            owner_id: "owner-idle-same-pass".to_string(),
            reply: rel_same_tx,
        }))
        .unwrap();

        assert!(matches!(state.drive(&mut rx), LoopControl::Continue));
        assert!(
            state.scheduler.has_pending_control(),
            "image barrier must be waiting in exclusive_lane behind active lane"
        );
        assert!(
            matches!(rel_same_rx.try_recv(), Ok(Ok(()))),
            "idle owner queued behind a newly-enqueued exclusive barrier must release on the same pass"
        );
        assert!(!state.owner_sequences.contains_key("owner-idle-same-pass"));
        assert!(!state.owner_states.contains_key("owner-idle-same-pass"));
        assert!(!state.inner.seq_committed.contains_key(&900));
        assert!(
            state.cache_owner_release_blocked("owner-barrier"),
            "pending exclusive barrier's own owner must be marked release-blocked"
        );
        assert!(
            state.cache_owner_release_blocked("owner-active"),
            "still-running lane owner must be marked release-blocked"
        );

        // Pass 2: While `has_pending_control()` is ALREADY true and `owner-active`
        // is still running, queue releases for all blocked/unblocked cases.
        let (rel_active_tx, mut rel_active_rx) = tokio::sync::oneshot::channel();
        tx.send(ModelCommand::from_chat(ChatCmd::ReleaseCacheOwner {
            owner_id: "owner-active".to_string(),
            reply: rel_active_tx,
        }))
        .unwrap();
        let (rel_barrier_tx, mut rel_barrier_rx) = tokio::sync::oneshot::channel();
        tx.send(ModelCommand::from_chat(ChatCmd::ReleaseCacheOwner {
            owner_id: "owner-barrier".to_string(),
            reply: rel_barrier_tx,
        }))
        .unwrap();
        let (cont_tx, _cont_rx) = tokio::sync::oneshot::channel();
        tx.send(ModelCommand::from_chat(ChatCmd::SessionContinue {
            messages: vec![make_msg("continue before release", false)],
            config: make_owner_cfg("owner-queued-turn"),
            reply: cont_tx,
            cancelled: Arc::new(AtomicBool::new(false)),
        }))
        .unwrap();
        let (rel_queued_tx, mut rel_queued_rx) = tokio::sync::oneshot::channel();
        tx.send(ModelCommand::from_chat(ChatCmd::ReleaseCacheOwner {
            owner_id: "owner-queued-turn".to_string(),
            reply: rel_queued_tx,
        }))
        .unwrap();
        let (rel_idle_later_tx, mut rel_idle_later_rx) = tokio::sync::oneshot::channel();
        tx.send(ModelCommand::from_chat(ChatCmd::ReleaseCacheOwner {
            owner_id: "owner-idle-later".to_string(),
            reply: rel_idle_later_tx,
        }))
        .unwrap();
        let (reset_tx, _reset_rx) = tokio::sync::oneshot::channel();
        tx.send(ModelCommand::from_chat(ChatCmd::ResetCaches {
            reply: reset_tx,
        }))
        .unwrap();
        let (rel_behind_reset_tx, mut rel_behind_reset_rx) = tokio::sync::oneshot::channel();
        tx.send(ModelCommand::from_chat(ChatCmd::ReleaseCacheOwner {
            owner_id: "owner-behind-reset".to_string(),
            reply: rel_behind_reset_tx,
        }))
        .unwrap();

        assert!(matches!(state.drive(&mut rx), LoopControl::Continue));
        assert!(
            state.scheduler.has_pending_control(),
            "image barrier must still be waiting while active lane continues prefilling"
        );
        assert!(
            matches!(rel_idle_later_rx.try_recv(), Ok(Ok(()))),
            "idle owner must release immediately while exclusive barrier is pending"
        );
        assert!(!state.owner_sequences.contains_key("owner-idle-later"));
        assert!(!state.owner_states.contains_key("owner-idle-later"));
        assert!(!state.inner.seq_committed.contains_key(&901));

        assert!(
            rel_active_rx.try_recv().is_err(),
            "still-running owner's release must stay blocked"
        );
        assert!(state.owner_sequences.contains_key("owner-active"));

        assert!(
            rel_barrier_rx.try_recv().is_err(),
            "pending barrier's own owner release must stay blocked"
        );
        assert_eq!(state.owner_sequences.get("owner-barrier"), Some(&902));
        assert!(state.owner_states.contains_key("owner-barrier"));
        assert!(state.inner.seq_committed.contains_key(&902));

        assert!(
            rel_queued_rx.try_recv().is_err(),
            "release behind an earlier queued turn for the same owner must stay blocked"
        );
        assert_eq!(state.owner_sequences.get("owner-queued-turn"), Some(&903));
        assert!(state.owner_states.contains_key("owner-queued-turn"));
        assert!(state.inner.seq_committed.contains_key(&903));

        assert!(
            rel_behind_reset_rx.try_recv().is_err(),
            "release queued behind ResetCaches must not cross the reset barrier"
        );
        assert_eq!(state.owner_sequences.get("owner-behind-reset"), Some(&904));
        assert!(state.owner_states.contains_key("owner-behind-reset"));
        assert!(state.inner.seq_committed.contains_key(&904));
    }

    // Part B: A brand-new barrier owner (not yet present in `owner_sequences`)
    // must ALSO block a later `ReleaseCacheOwner` so the release cannot resolve
    // prematurely as a no-op before the barrier turn runs and populates the cache.
    {
        let (backend, _io) = CoalesceMockBackend::new(4, false, None);
        let mut state = HybridSchedulerState::new(backend).expect("scheduler");
        let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();

        let (p_active, _c_active, _r_active) =
            make_prepared(&mut state, "owner-active", shared_prompt(13_656, 14_500, 1));
        assert!(!state.start_prepared(p_active));

        let (img_reply, _img_rx) = tokio::sync::oneshot::channel();
        tx.send(ModelCommand::from_chat(ChatCmd::SessionStart {
            messages: vec![make_msg("brand new barrier owner", true)],
            config: make_owner_cfg("owner-brand-new"),
            reply: img_reply,
            cancelled: Arc::new(AtomicBool::new(false)),
        }))
        .unwrap();
        let (rel_new_tx, mut rel_new_rx) = tokio::sync::oneshot::channel();
        tx.send(ModelCommand::from_chat(ChatCmd::ReleaseCacheOwner {
            owner_id: "owner-brand-new".to_string(),
            reply: rel_new_tx,
        }))
        .unwrap();

        assert!(matches!(state.drive(&mut rx), LoopControl::Continue));
        assert!(state.scheduler.has_pending_control());
        assert!(!state.owner_sequences.contains_key("owner-brand-new"));
        assert!(
            state.cache_owner_release_blocked("owner-brand-new"),
            "brand-new owner pending in exclusive_lane must still block ReleaseCacheOwner"
        );
        assert!(
            rel_new_rx.try_recv().is_err(),
            "ReleaseCacheOwner for a brand-new barrier owner must wait until after the barrier runs"
        );
    }

    // Part C1: Once `ResetCaches` has already been promoted into `exclusive_lane`,
    // a later `ReleaseCacheOwner` for even an idle owner MUST stay fenced behind it
    // rather than overtaking the global reset.
    {
        let (backend, _io) = CoalesceMockBackend::new(4, false, None);
        let mut state = HybridSchedulerState::new(backend).expect("scheduler");
        let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();

        let (p_active, _c_active, mut r_active) =
            make_prepared(&mut state, "owner-active", shared_prompt(1000, 3000, 1));
        assert!(!state.start_prepared(p_active));

        state
            .owner_sequences
            .insert("owner-idle-after-promoted-reset".to_string(), 910);
        state
            .owner_states
            .insert("owner-idle-after-promoted-reset".to_string(), vec![4, 5, 6]);
        state.inner.seq_committed.insert(910, 64);

        let (reset_tx, mut reset_rx) = tokio::sync::oneshot::channel();
        state.scheduler.enqueue_exclusive(Queued::new(
            ModelCommand::from_chat(ChatCmd::ResetCaches { reply: reset_tx }),
            state.arrival_now(),
            false,
        ));
        let (rel_tx, mut rel_rx) = tokio::sync::oneshot::channel();
        tx.send(ModelCommand::from_chat(ChatCmd::ReleaseCacheOwner {
            owner_id: "owner-idle-after-promoted-reset".to_string(),
            reply: rel_tx,
        }))
        .unwrap();

        // Pass 1: active lane prefills 0..2048; promoted ResetCaches fences ReleaseCacheOwner.
        assert!(matches!(state.drive(&mut rx), LoopControl::Continue));
        assert!(state.has_global_control_fence());
        assert!(reset_rx.try_recv().is_err());
        assert!(
            rel_rx.try_recv().is_err(),
            "ReleaseCacheOwner must not overtake a promoted ResetCaches in exclusive_lane"
        );
        assert_eq!(
            state.owner_sequences.get("owner-idle-after-promoted-reset"),
            Some(&910)
        );
        assert!(
            state
                .owner_states
                .contains_key("owner-idle-after-promoted-reset")
        );
        assert!(state.inner.seq_committed.contains_key(&910));

        let mut reset_done = false;
        let mut rel_done = false;
        for _ in 0..8 {
            if !state.has_turns() {
                break;
            }
            assert!(matches!(state.drive(&mut rx), LoopControl::Continue));
            if !reset_done && matches!(reset_rx.try_recv(), Ok(Ok(()))) {
                reset_done = true;
            }
            if !rel_done && matches!(rel_rx.try_recv(), Ok(Ok(()))) {
                assert!(
                    reset_done,
                    "ReleaseCacheOwner resolved before promoted ResetCaches!"
                );
                rel_done = true;
            }
        }
        assert!(!state.has_turns());
        assert!(matches!(r_active.try_recv(), Ok(Ok(_))));
        assert!(reset_done && rel_done);
    }

    // Part C2: A non-chat barrier (e.g. `ModelCommand::SchedulerStats`) promoted
    // into `scheduler.barriers` via `admit_pending` also fences later idle
    // `ReleaseCacheOwner` commands until the barrier executes.
    {
        let (backend, _io) = CoalesceMockBackend::new(4, false, None);
        let mut state = HybridSchedulerState::new(backend).expect("scheduler");
        let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();

        let (p_active, _c_active, mut r_active) =
            make_prepared(&mut state, "owner-active", shared_prompt(1000, 3000, 1));
        assert!(!state.start_prepared(p_active));

        state
            .owner_sequences
            .insert("owner-idle-after-barrier".to_string(), 911);
        state
            .owner_states
            .insert("owner-idle-after-barrier".to_string(), vec![7, 8, 9]);
        state.inner.seq_committed.insert(911, 64);

        let (stats_tx, mut stats_rx) = tokio::sync::oneshot::channel();
        tx.send(ModelCommand::scheduler_stats(stats_tx)).unwrap();
        let (rel_tx, mut rel_rx) = tokio::sync::oneshot::channel();
        tx.send(ModelCommand::from_chat(ChatCmd::ReleaseCacheOwner {
            owner_id: "owner-idle-after-barrier".to_string(),
            reply: rel_tx,
        }))
        .unwrap();

        // Pass 1: SchedulerStats promotes to `scheduler.barriers` while active lane
        // prefills 0..2048; idle ReleaseCacheOwner behind it stays fenced.
        assert!(matches!(state.drive(&mut rx), LoopControl::Continue));
        assert!(state.has_global_control_fence());
        assert!(stats_rx.try_recv().is_err());
        assert!(
            rel_rx.try_recv().is_err(),
            "ReleaseCacheOwner must not overtake a promoted non-chat barrier"
        );
        assert_eq!(
            state.owner_sequences.get("owner-idle-after-barrier"),
            Some(&911)
        );
        assert!(state.owner_states.contains_key("owner-idle-after-barrier"));
        assert!(state.inner.seq_committed.contains_key(&911));

        let mut stats_done = false;
        let mut rel_done = false;
        for _ in 0..8 {
            if !state.has_turns() {
                break;
            }
            assert!(matches!(state.drive(&mut rx), LoopControl::Continue));
            if !stats_done && matches!(stats_rx.try_recv(), Ok(Ok(_))) {
                stats_done = true;
            }
            if !rel_done && matches!(rel_rx.try_recv(), Ok(Ok(()))) {
                assert!(
                    stats_done,
                    "ReleaseCacheOwner resolved before promoted non-chat barrier!"
                );
                rel_done = true;
            }
        }
        assert!(!state.has_turns());
        assert!(matches!(r_active.try_recv(), Ok(Ok(_))));
        assert!(stats_done && rel_done);
        assert!(
            !state
                .owner_sequences
                .contains_key("owner-idle-after-barrier")
        );
        assert!(!state.owner_states.contains_key("owner-idle-after-barrier"));
        assert!(!state.inner.seq_committed.contains_key(&911));
    }
}
