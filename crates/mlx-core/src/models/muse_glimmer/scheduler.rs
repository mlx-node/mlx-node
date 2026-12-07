use napi::bindgen_prelude::{Error, Result};

use super::{MuseGlimmerInner, MusePrefixState};
use crate::array::MxArray;
use crate::engine::cmd::ChatCmd;
use crate::engine::hybrid_scheduler::{
    DualLaneChatBarrier, HybridSchedulerBackend, HybridSchedulerState, HybridStepExecutor,
    NoRestoreTicket, ScheduledPrefixAdmission, SchedulerOwnerContext, chat_cmd_config,
    execute_dual_lane_chat_barrier,
};
use crate::engine::scheduler::PreemptionMode;
use crate::models::muse_glimmer::dflash::DFlashContextCache;
use crate::stream::Stream;
use crate::transformer::paged_kv_cache_adapter::{PagedKVCacheAdapter, SeqId};
use crate::transformer::{HybridLayerCache, PagedWindowSlot};

mod owner_state_vis {
    use super::*;

    #[derive(Default)]
    pub struct MuseOwnerState {
        pub(super) history: Vec<u32>,
        pub(super) flat_caches: Option<Vec<HybridLayerCache>>,
        pub(super) dflash_context: Option<DFlashContextCache>,
    }
}
#[cfg(not(feature = "test-hooks"))]
pub(crate) use owner_state_vis::MuseOwnerState;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub use owner_state_vis::MuseOwnerState;

pub(crate) type MuseSchedulerState = HybridSchedulerState<MuseGlimmerInner>;

impl MuseGlimmerInner {
    /// Which physical cache layout a command needs before the model-neutral
    /// planner runs. Only a loaded DFlash drafter needs the flat target
    /// caches; without one the request resolves to plain paged AR, and
    /// installing flat caches for it would hide the pools from the planner
    /// and strand the owner on a layout the next turn cannot continue.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn requires_flat_lane(&self, command: &ChatCmd) -> bool {
        self.requires_flat_lane_inner(command)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn requires_flat_lane(&self, command: &ChatCmd) -> bool {
        self.requires_flat_lane_inner(command)
    }

    fn requires_flat_lane_inner(&self, command: &ChatCmd) -> bool {
        self.paged.is_none()
            || (self.dflash.is_some()
                && chat_cmd_config(command).is_some_and(|config| config.enable_mtp == Some(true)))
    }
}

impl DualLaneChatBarrier for MuseGlimmerInner {
    const LAYOUT_CONFLICT_ERROR: Option<&'static str> = Some(
        "Muse-Glimmer cannot switch a live cache owner between paged AR and flat DFlash layouts; start a new session",
    );

    fn prepare_reset_barrier(&mut self) {
        self.select_ownerless_lane(self.paged.is_none());
    }

    fn command_uses_flat_lane(&self, command: &ChatCmd) -> bool {
        self.requires_flat_lane(command)
    }

    fn prepare_ownerless_barrier(&mut self, flat_lane: bool) {
        self.select_ownerless_lane(flat_lane);
    }

    fn owner_has_flat_state(state: &Self::OwnerState) -> bool {
        state.flat_caches.is_some()
    }

    fn install_flat_owner_state(&mut self, state: Self::OwnerState) {
        self.install_flat_owner_caches(state.flat_caches);
        self.dflash_context = state.dflash_context;
        self.cached_token_history = state.history;
    }

    fn capture_flat_owner_state(&mut self) -> Self::OwnerState {
        MuseOwnerState {
            history: self.cached_token_history.clone(),
            flat_caches: Some(self.take_flat_owner_caches()),
            dflash_context: self.dflash_context.take(),
        }
    }

    fn install_paged_owner_state(&mut self, seq_id: SeqId, state: Self::OwnerState) {
        self.set_active_paged_owner(seq_id);
        self.cached_token_history = state.history;
    }

    fn capture_paged_owner_state(&mut self) -> Self::OwnerState {
        MuseOwnerState {
            history: self.cached_token_history.clone(),
            flat_caches: None,
            dflash_context: None,
        }
    }
}

impl HybridSchedulerBackend for MuseGlimmerInner {
    type FamilyCommand = std::convert::Infallible;
    type RestoreTicket = NoRestoreTicket;
    type OwnerState = MuseOwnerState;
    type StepExecutor<'a> = HybridStepExecutor<'a, Self>;

    const SCHEDULER_NAME: &'static str = "Muse-Glimmer";

    fn paged_adapter(&self) -> Option<&PagedKVCacheAdapter> {
        self.paged.as_ref().map(|paged| {
            let _admitted_decode_windows: &[PagedWindowSlot] = &paged.decode_windows;
            paged.coordinator.full_adapter()
        })
    }

    fn paged_adapter_mut(&mut self) -> Option<&mut PagedKVCacheAdapter> {
        self.paged
            .as_mut()
            .map(|paged| paged.coordinator.full_adapter_mut())
    }

    fn scheduler_capacity(&self) -> usize {
        self.paged.as_ref().map_or(1, |paged| {
            paged.coordinator.max_concurrent_sequences() as usize
        })
    }

    fn scheduler_prefill_slice_tokens(&self) -> u32 {
        super::PREFILL_STEP_SIZE as u32
    }

    fn scheduler_has_cold_tier(&self) -> bool {
        // Like Gemma4, ordinary prefix admission may restore the atomic
        // full/sliding record. In-flight SSD preemption remains disabled: a
        // partial turn has not published a matching sliding sidecar yet.
        false
    }

    fn reset_owner_on_session_start(&self) -> bool {
        true
    }

    fn release_scheduled_cache(&mut self, seq_id: SeqId) -> Result<()> {
        self.release_paged_request(seq_id)
            .map(|_| ())
            .map_err(Error::from_reason)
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
        i32::try_from(self.config.text_config.max_position_embeddings).unwrap_or(i32::MAX)
    }

    fn activate_paged_seq(&mut self, seq_id: SeqId) -> Result<()> {
        self.set_active_paged_owner(seq_id);
        self.paged
            .as_mut()
            .ok_or_else(|| Error::from_reason("Muse-Glimmer paged runtime is unavailable"))?
            .coordinator
            .activate_request_all(seq_id)
            .map_err(Error::from_reason)
    }

    fn run_paged_decode_step_batched(&mut self, rows: &[(SeqId, u32)]) -> Result<MxArray> {
        MuseGlimmerInner::run_paged_decode_step_batched(self, rows)
    }

    fn supports_scheduled_speculation(&self) -> bool {
        // Packed verification is correct but has not yet shown a consistent
        // end-to-end win for K-quant Muse checkpoints. Keep the measured flat
        // route as the default while allowing isolated concurrency experiments.
        self.paged.is_some()
            && self.dflash.is_some()
            && std::env::var("MLX_SCHEDULED_DFLASH").is_ok_and(|value| value.trim() == "1")
    }

    fn scheduled_draft_state_bytes(&self, total_tokens: u32) -> u64 {
        let Some(draft) = self.dflash.as_ref() else {
            return 0;
        };
        let config = &draft.config;
        // Account for old and appended sliding context while MLX retains
        // both graphs, plus a prefill chunk. K and V may materialize as f32.
        (config.num_hidden_layers as u64)
            .saturating_mul(config.num_key_value_heads as u64)
            .saturating_mul(config.head_dim as u64)
            .saturating_mul(8)
            .saturating_mul(
                u64::from(total_tokens)
                    .min(config.sliding_window as u64)
                    .saturating_mul(2)
                    .saturating_add(512),
            )
    }

    fn begin_scheduled_speculation(&mut self, seq: SeqId, position: u32) -> Result<bool> {
        self.begin_scheduled_dflash(seq, position)
    }

    fn reserve_scheduled_speculation(&mut self, seq: SeqId, queries: usize) -> Result<bool> {
        use crate::engine::spec_paged::SpecPagedCache;
        super::scheduled_dflash::MuseSpecPagedCache::new(self)
            .reserve_lookahead(seq, queries)
            .map_err(Error::from_reason)
    }

    fn propose_scheduled(
        &mut self,
        seq: SeqId,
        anchor: u32,
        max_drafts: usize,
        params: &crate::engine::params::ChatParams,
        rng: &mut dyn rand::Rng,
        _confidence: bool,
    ) -> Result<crate::engine::backend::DsparkProposal> {
        self.propose_scheduled_dflash(seq, anchor, max_drafts, params, rng)
    }

    fn run_scheduled_verify(
        &mut self,
        rows: &[crate::engine::hybrid_scheduler::ScheduledVerifyRow],
    ) -> Result<MxArray> {
        self.verify_scheduled_dflash(rows)
    }

    fn commit_scheduled_verify(
        &mut self,
        rows: &[crate::engine::hybrid_scheduler::ScheduledVerifyCommit],
    ) -> Result<Vec<Result<()>>> {
        self.commit_scheduled_dflash(rows)
    }

    fn release_scheduled_speculation(&mut self, seq: SeqId) {
        self.scheduled_dflash_states.remove(&seq);
    }

    fn replace_cached_token_history(&mut self, history: Vec<u32>) {
        self.cached_token_history = history;
    }

    fn owner_tokens(state: &Self::OwnerState) -> &[u32] {
        &state.history
    }

    fn install_owner_state(&mut self, seq_id: SeqId, state: &Self::OwnerState) {
        self.set_active_paged_owner(seq_id);
        self.cached_token_history = state.history.clone();
    }

    fn capture_owner_state(&mut self, _seq_id: SeqId) -> Self::OwnerState {
        MuseOwnerState {
            history: self.cached_token_history.clone(),
            flat_caches: None,
            dflash_context: None,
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
        MusePrefixState {
            effective_cached_prefix_len,
            suffix_len,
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
        if self.scheduled_dflash_states.contains_key(&seq_id) {
            return self
                .prefill_scheduled_dflash(seq_id, &source[start..end], start as u32)
                .map(Some);
        }
        self.run_paged_prefill_slice(&source[start..end], start as u32)
            .map(Some)
    }

    fn observe_scheduled_decode_batch(&mut self, completed: bool) {
        if let Some(started) = self.decode_timing.take()
            && completed
        {
            self.decode_tuning.observe(started.elapsed().as_secs_f64());
        }
    }

    fn finish_scheduled_decode_batch(&mut self, rows: &[(SeqId, u32)]) -> Result<()> {
        let paged = self
            .paged
            .as_mut()
            .ok_or_else(|| Error::from_reason("Muse-Glimmer paged runtime is unavailable"))?;
        paged
            .coordinator
            .eval_pending_pool_writes_all()
            .map_err(Error::from_reason)?;
        for &(seq_id, _) in rows {
            self.remember_sliding_cold_checkpoints(seq_id)?;
        }
        let paged = self
            .paged
            .as_mut()
            .ok_or_else(|| Error::from_reason("Muse-Glimmer paged runtime is unavailable"))?;
        for &(seq_id, _) in rows {
            paged
                .coordinator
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
        let mut cached =
            self.prepare_paged_text_request(seq_id, tokens, cache_salt, reuse_cache)?;
        if cached >= tokens.len() as u32 {
            self.paged
                .as_mut()
                .ok_or_else(|| Error::from_reason("Muse-Glimmer paged runtime is unavailable"))?
                .coordinator
                .reset_scheduled_request(seq_id)
                .map_err(Error::from_reason)?;
            cached = 0;
        }
        Ok(ScheduledPrefixAdmission::Ready(MusePrefixState {
            effective_cached_prefix_len: cached as usize,
            suffix_len: tokens.len().saturating_sub(cached as usize),
        }))
    }

    fn extra_prefill_breaks(&self, _prompt_tokens: u32, _cached_prefix: u32) -> Vec<u32> {
        self.cold_anchor_rungs()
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
