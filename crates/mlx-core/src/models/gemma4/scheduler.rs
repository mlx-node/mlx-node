use napi::bindgen_prelude::{Error, Result};

use super::*;
use crate::array::MxArray;
use crate::engine::cmd::ChatCmd;
use crate::engine::hybrid_scheduler::{
    DualLaneChatBarrier, HybridSchedulerBackend, HybridSchedulerState, HybridStepExecutor,
    NoRestoreTicket, ScheduledPrefixAdmission, SchedulerOwnerContext, chat_cmd_config,
    execute_dual_lane_chat_barrier,
};
use crate::engine::scheduler::PreemptionMode;
use crate::stream::Stream;
use crate::transformer::paged_kv_cache_adapter::{PagedKVCacheAdapter, SeqId};

fn scheduler_prefill_slice_tokens() -> u32 {
    super::gemma4_paged_prefill_group_max_chunk().max(1)
}

/// Commands owned by the Gemma 4 scheduler thread. Optional draft and media
/// capabilities remain ordinary chat commands; request classification decides
/// whether they enter the scheduled or exclusive lane.
pub type Gemma4Cmd = crate::engine::model_command::ModelCommand;

pub type Gemma4SchedulerState = HybridSchedulerState<Gemma4Inner>;

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn release_cache_owner_now_for_test(
    state: &mut Gemma4SchedulerState,
    owner_id: &str,
) -> Result<()> {
    state.release_cache_owner_now(owner_id)
}

impl DualLaneChatBarrier for Gemma4Inner {
    const LAYOUT_CONFLICT_ERROR: Option<&'static str> = Some(
        "Gemma4 cannot switch a live cache owner between autoregressive/media and assistant-draft cache layouts; start a new session",
    );

    fn prepare_reset_barrier(&mut self) {
        self.scheduled_dspark_states.clear();
        self.set_active_paged_owner(0);
    }

    fn command_uses_flat_lane(&self, command: &ChatCmd) -> bool {
        // Only the ASSISTANT drafter needs the flat target-cache lane (its
        // Q-only attention reads `Gemma4LayerCache` K/V arrays directly).
        // DSpark verifies against the paged pools, so a DSpark command stays
        // on the paged lane — installing flat caches there would hide the
        // pools from the planner and silently downgrade the turn to AR.
        chat_cmd_config(command).is_some_and(|config| {
            (config.enable_mtp == Some(true) && self.assistant_draft().is_some())
                || self.kv_cache_coordinator.is_none()
        })
    }

    fn prepare_ownerless_barrier(&mut self, flat_lane: bool) {
        self.select_ownerless_lane(flat_lane);
    }

    fn owner_has_flat_state(state: &Self::OwnerState) -> bool {
        state.flat_caches.is_some()
    }

    fn install_flat_owner_state(&mut self, state: Self::OwnerState) {
        self.install_flat_owner_caches(state.flat_caches);
        self.install_owner_metadata(state.metadata);
    }

    fn capture_flat_owner_state(&mut self) -> Self::OwnerState {
        Gemma4SchedulerOwnerState {
            metadata: self.owner_metadata(),
            flat_caches: self.take_flat_owner_caches(),
        }
    }

    fn install_paged_owner_state(&mut self, seq_id: SeqId, state: Self::OwnerState) {
        self.set_active_paged_owner(seq_id);
        self.install_owner_metadata(state.metadata);
    }

    fn capture_paged_owner_state(&mut self) -> Self::OwnerState {
        Gemma4SchedulerOwnerState {
            metadata: self.owner_metadata(),
            flat_caches: None,
        }
    }
}

impl HybridSchedulerBackend for Gemma4Inner {
    type FamilyCommand = std::convert::Infallible;
    type RestoreTicket = NoRestoreTicket;
    type OwnerState = Gemma4SchedulerOwnerState;
    type StepExecutor<'a> = HybridStepExecutor<'a, Self>;

    const SCHEDULER_NAME: &'static str = "Gemma4";
    const CANCEL_PRECEDES_EOS: bool = true;
    const STREAM_EOS_TOKEN: bool = true;

    fn paged_adapter(&self) -> Option<&PagedKVCacheAdapter> {
        self.kv_cache_coordinator
            .as_ref()
            .map(Gemma4KVCacheCoordinator::full_adapter)
    }

    fn paged_adapter_mut(&mut self) -> Option<&mut PagedKVCacheAdapter> {
        self.kv_cache_coordinator
            .as_mut()
            .map(Gemma4KVCacheCoordinator::full_adapter_mut)
    }

    fn scheduler_capacity(&self) -> usize {
        self.kv_cache_coordinator.as_ref().map_or(1, |coordinator| {
            coordinator.max_concurrent_sequences() as usize
        })
    }

    fn scheduler_prefill_slice_tokens(&self) -> u32 {
        scheduler_prefill_slice_tokens()
    }

    fn scheduler_has_cold_tier(&self) -> bool {
        // Gemma4's full/sliding sidecar is a joint commit record. Ordinary
        // prefix admission may restore it, but scheduler preemption must drop
        // every group and recompute rather than offloading only the full group.
        false
    }

    fn reset_owner_on_session_start(&self) -> bool {
        true
    }

    fn release_scheduled_cache(&mut self, seq_id: SeqId) -> Result<()> {
        self.release_scheduled_speculation(seq_id);
        if let Some(coordinator) = self.kv_cache_coordinator.as_mut() {
            coordinator
                .release_request_all(seq_id)
                .map(|_| ())
                .map_err(Error::from_reason)?;
        }
        Ok(())
    }

    fn preempt_scheduled_cache(
        &mut self,
        seq_id: SeqId,
        _cache_salt: u64,
        _mode: PreemptionMode,
    ) -> Result<()> {
        self.release_scheduled_cache(seq_id)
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

    fn max_position_embeddings(&self) -> i32 {
        self.config.max_position_embeddings
    }

    fn activate_paged_seq(&mut self, seq_id: SeqId) -> Result<()> {
        self.set_active_paged_owner(seq_id);
        self.kv_cache_coordinator
            .as_mut()
            .ok_or_else(|| Error::from_reason("Gemma4 KV coordinator is unavailable"))?
            .activate_request_all(seq_id)
            .map_err(Error::from_reason)
    }

    fn supports_scheduled_speculation(&self) -> bool {
        self.dspark_draft().is_some()
    }

    fn supports_adaptive_scheduled_speculation(&self) -> bool {
        self.dspark_draft().is_some()
            && crate::models::gemma4::dspark_decode::dspark_confidence_threshold_from_env() <= 0.0
    }

    fn scheduled_verification_budget(
        &mut self,
    ) -> Option<&mut crate::engine::verification_budget::ScheduledVerificationBudget> {
        Some(&mut self.scheduled_verification_budget)
    }

    fn complete_scheduled_draft_state(&self, seq_ids: &[SeqId]) -> Result<()> {
        let mut arrays = Vec::new();
        for seq in seq_ids {
            if let Some(state) = self.scheduled_dspark_states.get(seq) {
                state.ctx.collect_arrays(&mut arrays);
            }
        }
        if !arrays.is_empty() {
            MxArray::eval_arrays(&arrays)?;
        }
        Ok(())
    }

    fn scheduled_draft_state_bytes(&self, total_tokens: u32) -> u64 {
        let Some(draft) = self.dspark_draft() else {
            return 0;
        };
        // K and V for every draft layer. Charge f32 plus one cache-growth
        // quantum even when loaded weights produce smaller bf16 arrays.
        (draft.config.num_hidden_layers as u64)
            .saturating_mul(draft.config.num_global_key_value_heads.max(0) as u64)
            .saturating_mul(draft.config.global_head_dim.max(0) as u64)
            .saturating_mul(8)
            .saturating_mul(u64::from(total_tokens).saturating_add(256))
    }

    fn begin_scheduled_speculation(&mut self, seq_id: SeqId, position: u32) -> Result<bool> {
        self.begin_scheduled_dspark(seq_id, position)
    }

    fn reserve_scheduled_speculation(&mut self, seq_id: SeqId, queries: usize) -> Result<bool> {
        use crate::engine::spec_paged::SpecPagedCache;
        Gemma4SpecPagedCache::new(self)
            .reserve_lookahead(seq_id, queries)
            .map_err(Error::from_reason)
    }

    fn propose_scheduled(
        &mut self,
        seq_id: SeqId,
        anchor: u32,
        max_drafts: usize,
        params: &crate::engine::params::ChatParams,
        rng: &mut dyn rand::Rng,
        confidence: bool,
    ) -> Result<crate::engine::backend::DsparkProposal> {
        self.propose_scheduled_dspark(seq_id, anchor, max_drafts, params, rng, confidence)
    }

    fn run_scheduled_verify(
        &mut self,
        rows: &[crate::engine::hybrid_scheduler::ScheduledVerifyRow],
    ) -> Result<MxArray> {
        self.verify_scheduled_dspark(rows)
    }

    fn commit_scheduled_verify(
        &mut self,
        rows: &[crate::engine::hybrid_scheduler::ScheduledVerifyCommit],
    ) -> Result<Vec<Result<()>>> {
        self.commit_scheduled_dspark(rows)
    }

    fn release_scheduled_speculation(&mut self, seq_id: SeqId) {
        self.scheduled_verification_budget.clear();
        self.scheduled_dspark_states.remove(&seq_id);
    }

    fn run_paged_decode_step_batched(&mut self, rows: &[(SeqId, u32)]) -> Result<MxArray> {
        self.run_paged_decode_step_batched(rows)
    }

    fn replace_cached_token_history(&mut self, history: Vec<u32>) {
        self.cached_token_history = history;
    }

    fn owner_tokens(state: &Self::OwnerState) -> &[u32] {
        &state.metadata.cached_token_history
    }

    fn install_owner_state(&mut self, seq_id: SeqId, state: &Self::OwnerState) {
        self.set_active_paged_owner(seq_id);
        self.install_owner_metadata(state.metadata.clone());
    }

    fn capture_owner_state(&mut self, _seq_id: SeqId) -> Self::OwnerState {
        Gemma4SchedulerOwnerState {
            metadata: self.owner_metadata(),
            flat_caches: None,
        }
    }

    fn build_scheduled_prefix(
        &self,
        base: &Self::PrefixState,
        effective_cached_prefix_len: usize,
        suffix_len: usize,
        full_tokens: Vec<u32>,
        _first_chunk: bool,
    ) -> Self::PrefixState {
        Gemma4PrefixState {
            effective_cached_prefix_len,
            suffix_len,
            sliding_primed_prefix_len: base.sliding_primed_prefix_len,
            cache_salt: base.cache_salt,
            full_tokens,
        }
    }

    fn run_scheduled_prefill_slice(
        &mut self,
        seq_id: SeqId,
        source: &[u32],
        _base: &Self::PrefixState,
        start: usize,
        end: usize,
        _generation_stream: Stream,
        _first_chunk: bool,
    ) -> Result<Option<MxArray>> {
        self.set_active_paged_owner(seq_id);
        self.run_scheduled_paged_prefill_slice(
            seq_id,
            &source[start..end],
            start as u32,
            end == source.len(),
        )
    }

    fn finish_scheduled_decode_batch(&mut self, rows: &[(SeqId, u32)]) -> Result<()> {
        self.kv_cache_coordinator
            .as_mut()
            .ok_or_else(|| Error::from_reason("Gemma4 batched decode lost its KV coordinator"))?
            .eval_pending_pool_writes_all()
            .map_err(Error::from_reason)?;
        for &(seq_id, _) in rows {
            self.remember_grouped_sliding_cold_checkpoint(seq_id)?;
        }
        let coordinator = self
            .kv_cache_coordinator
            .as_mut()
            .ok_or_else(|| Error::from_reason("Gemma4 batched decode lost its KV coordinator"))?;
        for &(seq_id, _) in rows {
            coordinator
                .prune_sliding_all(seq_id)
                .map_err(Error::from_reason)?;
        }
        Ok(())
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
        self.set_active_paged_owner(seq_id);
        let mut cached =
            self.prepare_scheduled_text_request(seq_id, tokens, cache_salt, reuse_cache)?;
        if cached >= tokens.len() as u32 {
            self.kv_cache_coordinator
                .as_mut()
                .ok_or_else(|| Error::from_reason("Gemma4 KV coordinator is unavailable"))?
                .reset_scheduled_request(seq_id)
                .map_err(Error::from_reason)?;
            cached = 0;
        }
        Ok(ScheduledPrefixAdmission::Ready(Gemma4PrefixState {
            effective_cached_prefix_len: cached as usize,
            suffix_len: tokens.len().saturating_sub(cached as usize),
            sliding_primed_prefix_len: cached,
            cache_salt,
            full_tokens: tokens.to_vec(),
        }))
    }

    fn extra_prefill_breaks(&self, _prompt_tokens: u32, _cached_prefix: u32) -> Vec<u32> {
        self.scheduled_cold_anchor_rungs()
    }

    fn step_executor(&mut self) -> Self::StepExecutor<'_> {
        HybridStepExecutor::new(self)
    }

    fn execute_chat_barrier(
        &mut self,
        command: ChatCmd,
        owners: SchedulerOwnerContext<'_, Self::OwnerState>,
    ) {
        execute_dual_lane_chat_barrier(self, command, owners);
    }
}
