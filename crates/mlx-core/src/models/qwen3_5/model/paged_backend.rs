//! `PagedBackend` for `Qwen35Inner` plus the paged decode/prefix adapters.

use super::*;
use crate::engine::paged_epilogue::FinalTokenPolicy;
use crate::engine::paged_stepper::{EvalPolicy, PagedStepModel, PagedStepper};
use crate::models::qwen3_5::paged_forward::PrefillTapSink;

/// Adapter giving the engine's [`ChunkSink`] the `.call()` shape the
/// `decode_loop!` macro and the engine's `run_mtp_turn` loop (and the
/// streaming cores behind the whole-turn probes) expect from a
/// `ThreadsafeFunction`-like callback.
///
/// The engine owns the channel and hands the probes a `&dyn ChunkSink`,
/// so the wrapper forwards `.call()` to [`ChunkSink::send`]; the call
/// mode is meaningless on the mpsc path and is dropped.
pub struct StreamSender<'a>(pub &'a dyn ChunkSink);

impl StreamSender<'_> {
    pub fn call(&self, result: napi::Result<ChatStreamChunk>, _mode: ThreadsafeFunctionCallMode) {
        self.0.send(result);
    }

    /// Count one kept token on the request's progress.
    pub fn count_token(&self) {
        if let Some(progress) = self.0.progress() {
            progress.add_generated(1);
        }
    }
}

/// Paged decode state for qwen3_5 dense (the paged analog of the FLAT
/// [`Qwen35Decode`]); wrapped by [`PagedStepper`] for the `DecodeStep`
/// impl. Drives [`crate::engine::decode::run_decode_loop`] through the
/// generic [`crate::engine::paged_turn::run_paged_turn`]: each
/// `paged_step` runs the pure-Rust eager paged step against the live
/// post-prefill adapter pools + GDN caches. Created by
/// `<Qwen35Inner as PagedBackend>::begin_paged_decode`, consumed across
/// the whole decode loop.
pub struct Qwen35PagedDecode<'a> {
    inner: &'a mut Qwen35Inner,
    /// `sync_gdn_state_marks()` only needs to run once at the start of a
    /// decode turn (or on retry/control-pass mutations), not on every token.
    marks_synced: bool,
    /// Saved pre-step GDN `ArraysCache` handles (`(layer_idx, conv_state,
    /// recurrent_state)`) captured right before `run_paged_decode_step_lazy`
    /// (pure `Arc` clones, ~1 µs, zero GPU copies). Retained across
    /// `commit_placeholder` so a terminal step's `commit_lazy_token` ->
    /// `rollback_lazy_step` sequence restores the exact pre-speculative GDN
    /// state; replaced on the next `paged_step_lazy` or cleared on
    /// `paged_step` / `rollback_placeholder` / `Drop`.
    prev_gdn_handles: Option<crate::models::qwen3_5::paged_forward::SavedGdnHandles>,
}

impl Drop for Qwen35PagedDecode<'_> {
    fn drop(&mut self) {
        self.prev_gdn_handles = None;
        self.inner.serial_decode = None;
    }
}

impl PagedStepModel for Qwen35PagedDecode<'_> {
    /// `AsyncTokenAndForcedLogits`: submit step `t+1` asynchronously so host
    /// post-step work (reasoning tracker, streaming detokenization, stop
    /// checks) overlaps with GPU execution while `PendingDecodeEvaluation`
    /// still drains on exit, error, or forced tokens.
    const EVAL: EvalPolicy = EvalPolicy::AsyncTokenAndForcedLogits;
    /// 1-token-ahead async pipelining enabled on Metal (`!cuda_ops_available()`),
    /// with shallow-handle GDN rollback on terminal/fallback steps.
    const PIPELINED: bool = true;
    /// `AlwaysDrop` — CRITICAL: dense paged drops the last token
    /// UNCONDITIONALLY (see `save_paged_history`). The adapter only
    /// advanced for the tokens the loop actually forwarded; re-running a
    /// decode step for the final length-exit token would record a token
    /// the GDN/adapter state never advanced → recurrent-state desync vs
    /// the saved drop-last history.
    const FINAL_TOKEN_POLICY: FinalTokenPolicy = FinalTokenPolicy::AlwaysDrop;

    fn supports_token_pipeline(&self) -> bool {
        crate::accelerator::metal_ops_available() && !crate::accelerator::cuda_ops_available()
    }

    fn supports_stochastic_token_pipeline(&self) -> bool {
        crate::accelerator::metal_ops_available()
            && !crate::accelerator::cuda_ops_available()
            && self.inner.logits_supported_by_metal_ar_sampler()
    }

    fn paged_step(&mut self, token_id: u32) -> Result<MxArray> {
        #[cfg(any(test, feature = "test-hooks"))]
        PAGED_STEPS.with(|steps| steps.set(steps.get() + 1));
        self.prev_gdn_handles = None;
        // Pure-Rust eager paged decode step.
        //
        // PERF: `token_id` is HANDED by the engine (already read once at
        // the loop top via `y.item_at_int32`), so we do NOT
        // re-`item_at_int32` the fresh `input_ids` reshape — that
        // redundant second per-step eval/sync measurably regressed decode.
        let _hadamard_scope = crate::quant::prism_hadamard::HadamardDecodeScope::enter(
            self.inner.prism_hadamard.is_some(),
        );
        let embed = self.inner.embedding.clone();
        let sync_marks = !self.marks_synced;
        let result = crate::models::qwen3_5::dflash2_turn::paged_step_claimed_with_sync(
            &mut *self.inner,
            sync_marks,
            |inner| {
                let caches_ref = inner.caches.as_mut().ok_or_else(|| {
                    Error::from_reason("Qwen35PagedDecode::paged_step: caches dropped mid-decode")
                })?;
                let adapter = inner.paged_adapter.as_mut().ok_or_else(|| {
                    Error::from_reason(
                        "Qwen35PagedDecode::paged_step: paged_adapter dropped mid-decode",
                    )
                })?;
                crate::models::qwen3_5::paged_forward::run_paged_decode_step(
                    token_id,
                    &embed,
                    &mut inner.layers,
                    caches_ref,
                    &inner.final_norm,
                    &inner.lm_head,
                    &inner.layer_kinds,
                    adapter,
                    inner.cached_rope_deltas.unwrap_or(0),
                )
            },
        );
        if result.is_ok() {
            self.marks_synced = true;
        }
        result
    }

    fn paged_step_lazy(&mut self, input_ids: &MxArray) -> Result<MxArray> {
        #[cfg(any(test, feature = "test-hooks"))]
        PAGED_STEPS.with(|steps| steps.set(steps.get() + 1));
        self.prev_gdn_handles = None;
        let _hadamard_scope = crate::quant::prism_hadamard::HadamardDecodeScope::enter(
            self.inner.prism_hadamard.is_some(),
        );
        let embed = self.inner.embedding.clone();
        let sync_marks = !self.marks_synced;
        let result = crate::models::qwen3_5::dflash2_turn::paged_step_claimed_with_sync(
            &mut *self.inner,
            sync_marks,
            |inner| {
                let caches_ref = inner.caches.as_mut().ok_or_else(|| {
                    Error::from_reason(
                        "Qwen35PagedDecode::paged_step_lazy: caches dropped mid-decode",
                    )
                })?;
                let adapter = inner.paged_adapter.as_mut().ok_or_else(|| {
                    Error::from_reason(
                        "Qwen35PagedDecode::paged_step_lazy: paged_adapter dropped mid-decode",
                    )
                })?;
                crate::models::qwen3_5::paged_forward::run_paged_decode_step_lazy(
                    input_ids,
                    &embed,
                    &mut inner.layers,
                    caches_ref,
                    &inner.final_norm,
                    &inner.lm_head,
                    &inner.layer_kinds,
                    adapter,
                    inner.cached_rope_deltas.unwrap_or(0),
                )
            },
        );
        match result {
            Ok((logits, saved_gdn)) => {
                self.marks_synced = true;
                self.prev_gdn_handles = Some(saved_gdn);
                Ok(logits)
            }
            Err(err) => Err(err),
        }
    }

    fn try_paged_step_lazy(&mut self, input_ids: &MxArray) -> Result<Option<MxArray>> {
        self.prev_gdn_handles = None;
        let _hadamard_scope = crate::quant::prism_hadamard::HadamardDecodeScope::enter(
            self.inner.prism_hadamard.is_some(),
        );
        let embed = self.inner.embedding.clone();
        let sync_marks = !self.marks_synced;
        let result = crate::models::qwen3_5::dflash2_turn::try_paged_step_claimed_with_sync(
            &mut *self.inner,
            sync_marks,
            |inner| {
                let caches_ref = inner.caches.as_mut().ok_or_else(|| {
                    Error::from_reason(
                        "Qwen35PagedDecode::try_paged_step_lazy: caches dropped mid-decode",
                    )
                })?;
                let adapter = inner.paged_adapter.as_mut().ok_or_else(|| {
                    Error::from_reason(
                        "Qwen35PagedDecode::try_paged_step_lazy: paged_adapter dropped mid-decode",
                    )
                })?;
                crate::models::qwen3_5::paged_forward::try_run_paged_decode_step_lazy(
                    input_ids,
                    &embed,
                    &mut inner.layers,
                    caches_ref,
                    &inner.final_norm,
                    &inner.lm_head,
                    &inner.layer_kinds,
                    adapter,
                    inner.cached_rope_deltas.unwrap_or(0),
                )
            },
        );
        match result {
            Ok(Some((logits, saved_gdn))) => {
                #[cfg(any(test, feature = "test-hooks"))]
                PAGED_STEPS.with(|steps| steps.set(steps.get() + 1));
                self.marks_synced = true;
                self.prev_gdn_handles = Some(saved_gdn);
                Ok(Some(logits))
            }
            Ok(None) => Ok(None),
            Err(err) => Err(err),
        }
    }

    fn commit_placeholder(&mut self, token_id: u32) -> Result<()> {
        // Keep `prev_gdn_handles` intact across `commit_placeholder`:
        // `run_decode_loop` patches the placeholder BEFORE checking terminal
        // stop conditions and then invokes `rollback_lazy_step` on terminal
        // tokens (`commit + rollback` net zero). The next `paged_step_lazy`,
        // `paged_step`, `rollback_placeholder`, or `Drop` releases the saved
        // handles.
        self.inner
            .paged_adapter
            .as_mut()
            .ok_or_else(|| Error::from_reason("commit_placeholder: paged_adapter is None"))?
            .patch_last_recorded_token(token_id)
            .map_err(Error::from_reason)
    }

    fn rollback_placeholder(&mut self) -> Result<()> {
        let saved_gdn = self.prev_gdn_handles.take().ok_or_else(|| {
            Error::from_reason("rollback_placeholder: no pending GDN snapshot to restore")
        })?;
        let caches_ref =
            self.inner.caches.as_mut().ok_or_else(|| {
                Error::from_reason("rollback_placeholder: caches dropped mid-decode")
            })?;
        crate::models::qwen3_5::paged_forward::restore_gdn_handles(caches_ref, saved_gdn)?;
        self.inner
            .paged_adapter
            .as_mut()
            .ok_or_else(|| Error::from_reason("rollback_placeholder: paged_adapter is None"))?
            .rollback_last_tokens(1)
            .map_err(Error::from_reason)
    }
}

/// qwen3_5 dense paged prefix state — the effective prefix/suffix split from
/// `prepare_turn_with_max_cache_hit_tokens`, PLUS the full prompt tokens and
/// the GDN-prime flag.
///
/// `full_tokens` is needed because the engine hands `paged_prefill` ONLY the
/// suffix (`tokens[effective_cached_prefix_len..]`), but
/// `run_paged_prefill_chunk` needs the FULL prompt for the GDN pre-pass over
/// the cached prefix. `gdn_prefix_already_primed` is the dense-specific bit the
/// prime resolves (the GDN recurrent state was already populated live / from a
/// checkpoint / via replay) and `paged_prefill` threads into
/// `run_paged_prefill_chunk` so the prefill skips re-priming the GDN prefix.
pub struct Qwen35PrefixState {
    pub effective_cached_prefix_len: usize,
    pub suffix_len: usize,
    pub full_tokens: Vec<u32>,
    pub cache_salt: u64,
    pub gdn_prefix_already_primed: bool,
}

#[cfg(any(test, feature = "test-hooks"))]
thread_local! {
    /// Eager paged decode steps run on this thread.
    pub static PAGED_STEPS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

impl Qwen35PrefixState {
    /// The turn's whole prompt.
    pub fn tokens(&self) -> &[u32] {
        &self.full_tokens
    }
}

impl PagedPrefix for Qwen35PrefixState {
    fn effective_cached_prefix_len(&self) -> usize {
        self.effective_cached_prefix_len
    }
    fn suffix_len(&self) -> usize {
        self.suffix_len
    }
}

impl Qwen35Inner {
    /// Whether this model's decode logits match the fused Metal AR sampler's
    /// dtype (`Float32` or `BFloat16`) and vocabulary (`1..=2^24`) contract.
    ///
    /// Gates stochastic submit-ahead before step 0 so FP16 or oversized-vocab
    /// models stay on the serial decode path instead of running a wasted
    /// speculative forward and hitting `SamplerDeclined`.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn logits_supported_by_metal_ar_sampler(&self) -> bool {
        self.logits_supported_by_metal_ar_sampler_impl()
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn logits_supported_by_metal_ar_sampler(&self) -> bool {
        self.logits_supported_by_metal_ar_sampler_impl()
    }

    fn logits_supported_by_metal_ar_sampler_impl(&self) -> bool {
        if self.config.vocab_size <= 0 || (self.config.vocab_size as u64) > (1u64 << 24) {
            return false;
        }
        let Some(embed_dt) = self.embedding.expected_output_dtype() else {
            return false;
        };
        let Some(norm_dt) = self.final_norm.expected_output_dtype(embed_dt) else {
            return false;
        };
        let logits_dt = match self.lm_head.as_ref() {
            Some(head) => head.expected_output_dtype(norm_dt),
            None => self.embedding.expected_linear_output_dtype(norm_dt),
        };
        matches!(
            logits_dt,
            Some(crate::array::DType::Float32 | crate::array::DType::BFloat16)
        )
    }

    /// Normalize and install per-sequence explicit structural prefix
    /// breakpoints for `seq_id`, flooring raw offsets to `block_size` and
    /// retaining strictly positive offsets up to `((prompt_tokens - 1) / bs) * bs`.
    pub fn set_seq_prefix_breakpoints_inner(
        &mut self,
        seq_id: SeqId,
        prompt_tokens: u32,
        breakpoints: &[u32],
    ) {
        let Some(block_size) = self
            .paged_adapter
            .as_ref()
            .map(PagedKVCacheAdapter::block_size)
        else {
            self.dflash2_states.clear_seq_prefix_breakpoints(seq_id);
            return;
        };
        self.dflash2_states.set_seq_prefix_breakpoints(
            seq_id,
            prompt_tokens,
            block_size,
            breakpoints,
        );
    }

    /// Return normalized per-sequence structural prefix breakpoints strictly
    /// inside `(cached_prefix, prompt_tokens)` in ascending order.
    pub fn extra_prefill_breaks_for_seq(
        &self,
        seq_id: SeqId,
        prompt_tokens: u32,
        cached_prefix: u32,
    ) -> Vec<u32> {
        self.dflash2_states
            .seq_prefix_breakpoints(seq_id)
            .iter()
            .copied()
            .filter(|&b| b > cached_prefix && b < prompt_tokens)
            .collect()
    }

    /// The `prepare_turn_…` + `prepare_dense_gdn_prefix_state` block that
    /// opens a dense paged turn. `dflash2_hit` is a DFlash2 turn's reusable
    /// prefix: the prepare then books nothing past it.
    pub fn prime_dense_prefix(
        &mut self,
        plan: &[u32],
        cache_salt: u64,
        dflash2_hit: Option<crate::models::qwen3_5::dflash2_turn::DFlash2Hit>,
    ) -> Result<Qwen35PrefixState> {
        self.paged_finalize_failed = false;
        let trace_enabled = inference_trace_enabled();
        let total_budget = plan.len() as u32;
        // vLLM exact-prefix cap: leave at least one prompt token to prefill so
        // the decoder always has something to consume.
        let max_cache_hit_tokens = total_budget.saturating_sub(1);
        // Whole-turn callers retain sequence 0. The continuous scheduler
        // activates a request-local recurrent row before entering this same
        // prime core, so K/V and GDN state share one sequence identity.
        let seq_id = self.active_scheduled_seq.unwrap_or(0);
        let block_size = {
            let adapter = self.paged_adapter.as_ref().ok_or_else(|| {
                Error::from_reason(
                    "prime_prefix_state: paged_adapter is None — this load has \
                     no block-paged pool",
                )
            })?;
            adapter.block_size()
        };
        // Image lineage and `cached_rope_deltas` belong to barrier seq 0 only;
        // scheduled text sequences (`seq_id != 0`) are always plain text turns.
        let carries_image_lineage = seq_id == 0
            && self.cached_image_key.is_some()
            && !self.cached_paged_image_token_positions.is_empty()
            && !self.cached_token_history.is_empty()
            && plan.starts_with(&self.cached_token_history);
        let image_positions = if carries_image_lineage {
            self.cached_paged_image_token_positions.as_slice()
        } else {
            &[]
        };
        let lookup_extra_keys =
            self.build_image_paged_extra_keys(plan.len(), block_size, image_positions);

        // Adapter-owned warm/cold lifecycle. The [MLX_TRACE] line below
        // reads the PRE-turn live state, so probe the adapter immutably FIRST
        // (prepare_turn mutates request_tokens via continue_turn/reset). The
        // adapter re-reads the same state internally, so live_* is identical to
        // what prepare_turn decides on. reuse_cache=true literal: continuation
        // eligibility carries no reuse term (the engine's reuse_cache drives
        // finalize/save instead). Suffix blocks are allocated inside
        // prepare_turn.
        let live_ready;
        let live_prefix_match;
        let live_tokens_len;
        let mut live_mismatch = TokenPrefixMismatchTrace::default();
        {
            let adapter = self
                .paged_adapter
                .as_ref()
                .ok_or_else(|| Error::from_reason("prime_prefix_state: paged_adapter is None"))?;
            live_ready = adapter.is_live_for_continue();
            let live_tokens = adapter.request_tokens();
            live_tokens_len = live_tokens.len();
            live_prefix_match = plan.starts_with(live_tokens);
            if trace_enabled && live_ready && !live_prefix_match {
                live_mismatch = token_prefix_mismatch_trace(plan, live_tokens);
            }
        }
        let keep = crate::models::qwen3_5::dflash2_turn::Keep {
            tokens: plan,
            keys: Some((&lookup_extra_keys, cache_salt)),
        };
        // A disk state's chain comes back with the KV lookup.
        let disk_state = dflash2_hit
            .is_none()
            .then(|| {
                crate::models::qwen3_5::dflash2_turn::disk_state_depth(
                    self,
                    plan,
                    &lookup_extra_keys,
                    cache_salt,
                    max_cache_hit_tokens,
                )
            })
            .flatten();
        let turn_plan = crate::models::qwen3_5::dflash2_turn::claimed(self, keep, |inner| {
            let adapter = inner
                .paged_adapter
                .as_mut()
                .ok_or_else(|| Error::from_reason("prime_prefix_state: paged_adapter is None"))?;
            let Some(hit) = dflash2_hit else {
                if let Some(depth) = disk_state {
                    adapter.arm_state_restore(depth);
                }
                // A scheduled lane books nothing past its hit: each prefill
                // slice's step claim books the slice (Splash
                // `Engine::workEndOf`).
                let prepared = if seq_id == 0 {
                    adapter.prepare_turn_per_block_with_max_cache_hit_tokens(
                        seq_id,
                        plan,
                        total_budget,
                        true,
                        &lookup_extra_keys,
                        cache_salt,
                        false,
                        max_cache_hit_tokens,
                    )
                } else {
                    adapter.prepare_turn_per_block_booking_hit_only(
                        seq_id,
                        plan,
                        total_budget,
                        &lookup_extra_keys,
                        cache_salt,
                        false,
                        max_cache_hit_tokens,
                    )
                };
                return prepared.map_err(Error::from_reason);
            };
            crate::models::qwen3_5::dflash2_turn::prepare_dflash2_turn(
                adapter,
                seq_id,
                plan,
                &lookup_extra_keys,
                cache_salt,
                hit,
            )
        })
        .inspect_err(|_| self.dflash2_states.state_read = None)?;
        let cached_prefix_len = turn_plan.cached_prefix_len;
        let continued_live_prefix = turn_plan.continued_live_prefix;
        if trace_enabled {
            write_inference_trace(format_args!(
                "[MLX_TRACE] qwen3.5-dense paged_prefix_lookup prompt_tokens={} \
                 cached_prefix_tokens={} continued_live_prefix={} live_ready={} \
                 live_match={} live_tokens={} live_mismatch_at={} prompt_token={} live_token={}",
                plan.len(),
                cached_prefix_len,
                continued_live_prefix,
                live_ready,
                live_prefix_match,
                live_tokens_len,
                live_mismatch.index,
                live_mismatch.prompt_token,
                live_mismatch.cached_token
            ));
        }

        self.finish_dense_prime(
            plan,
            cache_salt,
            block_size,
            &lookup_extra_keys,
            carries_image_lineage,
            &turn_plan,
        )
    }

    /// Splash `replayTokens` for a suspended serial lane: the GDN prime
    /// over `plan`'s restored prefix, then the prefill of the rest of
    /// `tokens`, as at a turn start; a DFlash2 lane's prefill is tapped and
    /// leaves its draft window in the turn state. Returns the last row's
    /// logits, evaluated.
    pub fn replay_dense_serial_lane(
        &mut self,
        tokens: &[u32],
        cache_salt: u64,
        plan: &crate::transformer::paged_kv_cache_adapter::PagedTurnPlan,
        decode: crate::models::qwen3_5::dflash2_turn::SerialDecode,
        stored: Option<crate::models::qwen3_5::dflash2_state::store::EntryId>,
    ) -> Result<MxArray> {
        let block_size = self
            .paged_adapter
            .as_ref()
            .map(PagedKVCacheAdapter::block_size)
            .ok_or_else(|| Error::from_reason("a suspended lane lost its paged adapter"))?;
        let keys = engine::build_paged_extra_keys(tokens.len(), block_size, &[]);
        let prefix = self.finish_dense_prime(tokens, cache_salt, block_size, &keys, false, plan)?;
        let cached = prefix.effective_cached_prefix_len;
        let suffix = tokens
            .get(cached..)
            .ok_or_else(|| Error::from_reason("a replay's prefix passed its tokens"))?;
        let logits = match decode {
            crate::models::qwen3_5::dflash2_turn::SerialDecode::Autoregressive
                if self.dflash2.is_none() =>
            {
                self.open_dense_lane_turn(tokens, cached, cache_salt, true)?;
                self.dense_paged_prefill(suffix, &prefix, None)?.0
            }
            _ => {
                if cached == 0 {
                    self.dflash2_context = None;
                }
                crate::models::qwen3_5::dflash2_turn::admit_resumed(self, tokens, stored, cached)?;
                self.tapped_dflash2_prefill(suffix, &prefix)?
            }
        };
        logits.eval();
        crate::array::synchronize();
        crate::array::soft_trim_cache(crate::array::SoftTrimPhase::Prefill);
        Ok(logits)
    }

    /// Splash `Runtime::suspend` for the serial lane, before its sequence
    /// is released: the live GDN cell goes, the draft ring and context
    /// window go back to the idle lane, the GDN state use ends. Nothing is
    /// published.
    pub fn vacate_dense_lane(&mut self) {
        self.end_gdn_use(0);
        self.caches = None;
        self.idle_dflash2_lane();
    }

    /// The prime after the adapter's prepare: the GDN state over
    /// `turn_plan`'s cached prefix, the turn's session state, and the
    /// prefix the prefill continues from.
    pub fn finish_dense_prime(
        &mut self,
        plan: &[u32],
        cache_salt: u64,
        block_size: u32,
        lookup_extra_keys: &[Vec<u64>],
        carries_image_lineage: bool,
        turn_plan: &crate::transformer::paged_kv_cache_adapter::PagedTurnPlan,
    ) -> Result<Qwen35PrefixState> {
        let total_budget = plan.len() as u32;
        // GDN recurrent-state prime (live / checkpoint / replay). No qwen3/lfm2
        // analog — dense carries GDN recurrent state across turns.
        crate::engine::progress::with_turn_progress(|p| p.restoring(turn_plan.cached_prefix_len));
        let gdn_prefix_preparation = self.prepare_dense_gdn_prefix_state(
            plan,
            turn_plan.cached_prefix_len,
            block_size,
            lookup_extra_keys,
            cache_salt,
            turn_plan.continued_live_prefix,
        )?;
        let cached_prefix_len = gdn_prefix_preparation.cached_prefix_len;
        let reconciled_prefix = crate::engine::recurrent_state::reconcile_hybrid_prefix(&[
            cached_prefix_len,
            gdn_prefix_preparation
                .restored_prefix_tokens
                .saturating_add(gdn_prefix_preparation.replayed_prefix_tokens),
        ]);
        debug_assert_eq!(
            reconciled_prefix, cached_prefix_len,
            "paged K/V and GDN must agree on one hybrid prefix boundary"
        );
        let gdn_prefix_already_primed = gdn_prefix_preparation.already_primed;
        // GDN recurrent state now covers exactly the cached prefix (installed
        // live, restored from a cold sidecar, or replayed just above). Discharge
        // the adapter's auxiliary-state obligation — set when the cold tier
        // carries a `ColdSidecarPolicy` and a HOT K/V hit handed back a prefix
        // no sidecar was gated against — before the turn's first `record_tokens`.
        // A no-op for a live continuation or a sidecar-backed restore.
        if let Some(adapter) = self.paged_adapter.as_mut() {
            adapter
                .confirm_aux_prefix_primed(cached_prefix_len)
                .map_err(Error::from_reason)?;
        }
        let last_image_end = if carries_image_lineage {
            self.cached_paged_image_token_positions
                .iter()
                .map(|&(pos, _)| pos as usize + 1)
                .max()
                .unwrap_or(0)
        } else {
            0
        };
        if carries_image_lineage && (cached_prefix_len as usize) < last_image_end {
            if let Some(adapter) = self.paged_adapter.as_mut() {
                let _ = adapter.release_request_for(self.active_scheduled_seq.unwrap_or(0));
            }
            return Err(Error::from_reason(
                "image-conditioned prefix could not be restored through all image tokens; refusing to replay image placeholders as plain text",
            ));
        }
        let preserves_image_lineage = carries_image_lineage
            && cached_prefix_len > 0
            && (cached_prefix_len as usize) >= last_image_end;
        // Barrier seq 0 session metadata (`cached_token_history`,
        // `cached_image_key`, `cached_paged_image_token_positions`,
        // `cached_rope_deltas`) belongs exclusively to barrier turns. Scheduled
        // text sequences (`active_scheduled_seq.is_some()`) must not overwrite
        // or wipe barrier seq 0's image lineage when priming.
        if self.active_scheduled_seq.is_none() {
            self.cached_token_history.clear();
            if !preserves_image_lineage {
                self.cached_image_key = None;
                self.cached_paged_image_token_positions.clear();
            }
            self.cached_rope_deltas =
                crate::models::qwen3_5::paged_forward::rope_delta_for_paged_turn(
                    self.cached_rope_deltas,
                    preserves_image_lineage,
                );
        }

        let suffix_len = total_budget.checked_sub(cached_prefix_len).ok_or_else(|| {
            Error::from_reason("prime_prefix_state: cached_prefix_len > total_prompt_tokens")
        })? as usize;

        Ok(Qwen35PrefixState {
            effective_cached_prefix_len: cached_prefix_len as usize,
            suffix_len,
            full_tokens: plan.to_vec(),
            cache_salt,
            gdn_prefix_already_primed,
        })
    }
}

impl Qwen35Inner {
    /// An autoregressive whole turn on a draft load primes and prefills as a
    /// DFlash2 turn (Splash `configureDraftStatePlan` for every request): its
    /// states carry the draft window, and its lane is released at its end.
    /// Live image-derived AR continuations bypass this so they keep seq 0 live
    /// instead of releasing it to restore a parked state.
    pub fn draft_lane_turn(&self) -> bool {
        self.dflash2.is_some() && self.active_scheduled_seq.is_none() && !self.live_image_ar_turn
    }

    /// Opens the lane's state points once the prime put it at `cached`, on
    /// its image lineage, on a load without a draft (a draft load's turns
    /// open their own).
    pub fn open_dense_lane_turn(
        &mut self,
        tokens: &[u32],
        cached: usize,
        cache_salt: u64,
        reuse: bool,
    ) -> Result<()> {
        if self.dflash2.is_some() || self.paged_adapter.is_none() {
            return Ok(());
        }
        let seq = crate::models::qwen3_5::dflash2_turn::DFlash2Target::lane_seq(self);
        let restored = match self.gdn_in_use.get(&seq) {
            Some(crate::engine::governor::ledger::UnitKey::Store(id)) => Some(*id),
            _ => None,
        };
        let extra_keys =
            crate::models::qwen3_5::dflash2_turn::lane_image_keys(&*self, tokens.len());
        crate::models::qwen3_5::dflash2_turn::open_lane_turn(
            self,
            tokens,
            &extra_keys,
            cached,
            cache_salt,
            reuse,
            restored,
        )
    }

    /// Whether `seq`'s scheduled text prefill takes the draft-lane path of
    /// [`Self::dense_paged_prefill`], the one that can stop between layers.
    pub fn prefill_takes_passes(&self, seq: u32) -> bool {
        !self.is_moe()
            && self.dflash2.is_some()
            && !self.scheduled_mtp.owners.contains_key(&seq)
            && self.dflash2_states.turns.contains_key(&seq)
    }

    /// The draft-lane prefill unit `[start, end)` of the active sequence's
    /// `prefix`: one pass within `budget_ms`, or to its end without one. A
    /// unit with no run and no budget is the one call of
    /// [`Self::dense_paged_prefill_unit`]. A unit short of the prompt's end
    /// gives no logits.
    pub fn dense_paged_prefill_pass(
        &mut self,
        prefix: &Qwen35PrefixState,
        start: usize,
        end: usize,
        budget_ms: Option<f64>,
    ) -> Result<crate::engine::hybrid_scheduler::ScheduledPrefillPass> {
        use crate::engine::hybrid_scheduler::ScheduledPrefillPass;
        let seq = self
            .active_scheduled_seq
            .ok_or_else(|| Error::from_reason("a prefill pass without a scheduled sequence"))?;
        if self
            .prefill_runs
            .get(&seq)
            .is_some_and(|run| (run.start, run.end) != (start, end))
        {
            self.end_prefill_run(seq)?;
        }
        let mut run = match self.prefill_runs.remove(&seq) {
            Some(run) => run,
            None if budget_ms.is_none() => {
                let end_output = crate::models::qwen3_5::paged_forward::unit_end_output(
                    end,
                    prefix.full_tokens.len(),
                );
                return self
                    .dense_paged_prefill_unit(
                        &prefix.full_tokens[start..end],
                        prefix,
                        None,
                        end_output,
                    )
                    .map(|(logits, _)| ScheduledPrefillPass::Done(logits));
            }
            None => {
                let chunk_size = crate::models::qwen3_5::paged_forward::prefill_chunk_rows(
                    self.cold_gdn_prefill_chunk_size(),
                );
                // Scheduled prefill passes are always text-only (`rope_deltas = 0`),
                // independent of barrier seq 0's `cached_rope_deltas`.
                let rope_deltas = 0;
                let rates = self.prefill_pass_rates;
                crate::models::qwen3_5::dflash2_turn::begin_scheduled_draft_run(
                    self,
                    &prefix.full_tokens,
                    start,
                    end,
                    chunk_size,
                    prefix.gdn_prefix_already_primed,
                    rope_deltas,
                    rates,
                    |inner| inner.dflash2.take(),
                    |inner, model| inner.dflash2 = Some(model),
                )?
            }
        };
        let layer_kinds = crate::models::qwen3_5::decoder_layer::compute_layer_kinds(
            self.config.num_layers as usize,
            |i| self.config.is_linear_layer(i),
        );
        let embed = self.embedding.clone();
        let turn_cancel = self.turn_cancel.clone();
        let progress = crate::models::qwen3_5::dflash2_turn::run_scheduled_draft_pass(
            self,
            &mut run,
            &embed,
            &layer_kinds,
            turn_cancel.as_deref(),
            budget_ms,
            |inner| inner.dflash2.take(),
            |inner, model| inner.dflash2 = Some(model),
        );
        if budget_ms.is_some() {
            self.prefill_pass_rates = run.driver.rates();
        }
        match progress {
            Ok(crate::models::qwen3_5::paged_forward::PrefillProgress::Paused) => {
                self.prefill_runs.insert(seq, run);
                Ok(ScheduledPrefillPass::Paused)
            }
            Ok(crate::models::qwen3_5::paged_forward::PrefillProgress::Done(
                logits,
                checkpoints,
            )) => {
                crate::models::qwen3_5::dflash2_turn::end_scheduled_draft_run(self, run, true)?;
                if let Err(err) =
                    crate::models::qwen3_5::dflash2_turn::maybe_publish_exact_block_prompt_checkpoint(
                        self,
                        seq,
                        end,
                        prefix.full_tokens.len(),
                    )
                {
                    tracing::warn!(
                        target: "mlx_core::inference",
                        "scheduled DFlash2 seq {seq} exact-block prompt checkpoint at {end} failed: {err}"
                    );
                }
                self.publish_dense_gdn_materialized_prefix_checkpoint(
                    &prefix.full_tokens,
                    prefix.cache_salt,
                    checkpoints,
                );
                Ok(ScheduledPrefillPass::Done(logits))
            }
            Err(error) => {
                let _ =
                    crate::models::qwen3_5::dflash2_turn::end_scheduled_draft_run(self, run, true);
                Err(error)
            }
        }
    }

    /// [`Self::end_prefill_run`] on a path that cannot fail.
    pub fn drop_prefill_run(&mut self, seq: u32) {
        if let Err(error) = self.end_prefill_run(seq) {
            tracing::warn!("Qwen3.5 sequence {seq}: held prefill unit not rolled back: {error}");
            self.paged_gdn_state_dirty = true;
        }
    }

    /// Drops `seq`'s held prefill unit: a launch in flight goes back to its
    /// start, the lane window and ring back to the sequence. Nothing of the
    /// launch is registered or published.
    pub fn end_prefill_run(&mut self, seq: u32) -> Result<()> {
        let Some(run) = self.prefill_runs.remove(&seq) else {
            return Ok(());
        };
        let active = self.active_scheduled_seq;
        let live = self.activate_paged_seq(seq).is_ok();
        let ended = crate::models::qwen3_5::dflash2_turn::end_scheduled_draft_run(self, run, live);
        if let Some(active) = active.filter(|&active| active != seq) {
            self.activate_paged_seq(active)?;
        }
        ended
    }

    /// The paged prefill; with `draft`, the draft context advanced over the
    /// prompt from the same forward's taps. Without one, on a load without
    /// a draft, the turn's state points publish as the chunks reach them.
    pub fn dense_paged_prefill(
        &mut self,
        suffix_tokens: &[u32],
        prefix: &Qwen35PrefixState,
        draft: Option<crate::models::qwen3_5::dflash2::DFlash2ContextCache>,
    ) -> Result<(
        MxArray,
        Option<crate::models::qwen3_5::dflash2::DFlash2ContextCache>,
    )> {
        let (logits, draft) = self.dense_paged_prefill_unit(
            suffix_tokens,
            prefix,
            draft,
            crate::models::qwen3_5::paged_forward::ChunkOutput::Read,
        )?;
        let logits =
            logits.ok_or_else(|| Error::from_reason("a read paged prefill gave no logits"))?;
        Ok((logits, draft))
    }

    /// [`Self::dense_paged_prefill`] whose draft lane unit gives no logits
    /// when `end_output` is unread and it stops short of the prompt's end.
    pub fn dense_paged_prefill_unit(
        &mut self,
        suffix_tokens: &[u32],
        prefix: &Qwen35PrefixState,
        draft: Option<crate::models::qwen3_5::dflash2::DFlash2ContextCache>,
        end_output: crate::models::qwen3_5::paged_forward::ChunkOutput,
    ) -> Result<(
        Option<MxArray>,
        Option<crate::models::qwen3_5::dflash2::DFlash2ContextCache>,
    )> {
        let (logits, draft, _prompt_hidden) =
            self.dense_paged_prefill_unit_inner(suffix_tokens, prefix, draft, end_output, false)?;
        Ok((logits, draft))
    }

    fn dense_paged_prefill_unit_inner(
        &mut self,
        suffix_tokens: &[u32],
        prefix: &Qwen35PrefixState,
        draft: Option<crate::models::qwen3_5::dflash2::DFlash2ContextCache>,
        end_output: crate::models::qwen3_5::paged_forward::ChunkOutput,
        capture_prompt_hidden: bool,
    ) -> Result<(
        Option<MxArray>,
        Option<crate::models::qwen3_5::dflash2::DFlash2ContextCache>,
        Option<MxArray>,
    )> {
        // Scheduled MTP also retains the final normalized prompt row as the
        // request-owned draft seed. Cold serial paged MTP retains the
        // post-`final_norm` hidden for every prompt token to seed committed
        // drafter history before cycle 1. The ordinary path only produces logits.
        let layer_kinds = crate::models::qwen3_5::decoder_layer::compute_layer_kinds(
            self.config.num_layers as usize,
            |i| self.config.is_linear_layer(i),
        );
        let embed = self.embedding.clone();
        // Cross-turn M-RoPE delta (0 for scheduled text sequences and plain text
        // turns; non-zero only when barrier seq 0 warm-continues an image prefill).
        let rope_deltas = if self.active_scheduled_seq.is_some() {
            0
        } else {
            self.cached_rope_deltas.unwrap_or(0)
        };
        let chunk_size = crate::models::qwen3_5::paged_forward::prefill_chunk_rows(
            self.cold_gdn_prefill_chunk_size(),
        );
        // Cloned up front (cheap Option<Arc>) so the chunk-loop call below
        // can borrow `self.layers`/`self.caches` mutably at the same time.
        let turn_cancel = self.turn_cancel.clone();
        let mtp_seq = self
            .active_scheduled_seq
            .filter(|seq| self.scheduled_mtp.owners.contains_key(seq));
        if draft.is_some() && mtp_seq.is_some() {
            return Err(Error::from_reason(
                "a DFlash2 prefill never runs on a scheduled MTP sequence",
            ));
        }
        let mut mtp_hidden = None;
        if let Some(context) = draft {
            let (plan, captures) = crate::models::qwen3_5::dflash2_turn::turn_plan(
                self,
                &prefix.full_tokens,
                prefix.effective_cached_prefix_len,
                prefix.cache_salt,
                chunk_size,
            )?;
            // The draft leaves the model for the prefill so each chunk can book
            // through the take order on the whole model.
            let model = self
                .dflash2
                .take()
                .ok_or_else(|| Error::from_reason("Qwen3.8 has no loaded DFlash2 companion"))?;
            let lane = match self.dflash2_states.lane_window.take() {
                Some(lane) => lane,
                None => match self.dflash2_states.idle_lane.take_window(&model.config) {
                    Ok(lane) => lane,
                    Err(error) => {
                        self.dflash2 = Some(model);
                        return Err(error);
                    }
                },
            };
            let sink = crate::models::qwen3_5::dflash2_turn::DraftTapSink::new(
                &model,
                context,
                lane,
                &prefix.full_tokens,
                prefix.effective_cached_prefix_len,
                &plan,
                &captures,
            );
            let mut sink = match sink {
                Ok(sink) => sink,
                Err(error) => {
                    self.dflash2 = Some(model);
                    return Err(error);
                }
            };
            let prefilled =
                crate::models::qwen3_5::paged_forward::run_paged_prefill_chunk_with_size(
                    &prefix.full_tokens,
                    suffix_tokens,
                    prefix.effective_cached_prefix_len as u32,
                    prefix.gdn_prefix_already_primed,
                    &embed,
                    self,
                    &layer_kinds,
                    chunk_size,
                    rope_deltas,
                    turn_cancel.as_deref(),
                    Some(&mut sink as &mut dyn PrefillTapSink),
                );
            let (context, lane) = sink.into_parts();
            self.dflash2_states.idle_lane.give_window(lane);
            self.dflash2 = Some(model);
            let (logits, checkpoint) = match prefilled {
                Ok(prefilled) => prefilled,
                Err(error) => {
                    self.dflash2_states.idle_lane.give_ring(Some(context));
                    return Err(error);
                }
            };
            self.publish_dense_gdn_materialized_prefix_checkpoint(
                &prefix.full_tokens,
                prefix.cache_salt,
                checkpoint,
            );
            return Ok((Some(logits), Some(context), None));
        }
        let draft_lane = self.dflash2.is_some()
            && mtp_seq.is_none()
            && self
                .active_scheduled_seq
                .is_some_and(|seq| self.dflash2_states.turns.contains_key(&seq));
        if draft_lane {
            let cached = prefix.effective_cached_prefix_len;
            let (logits, checkpoint) =
                crate::models::qwen3_5::dflash2_turn::scheduled_draft_prefill(
                    self,
                    &prefix.full_tokens,
                    cached,
                    cached + suffix_tokens.len(),
                    chunk_size,
                    |inner| inner.dflash2.take(),
                    |inner, model| inner.dflash2 = Some(model),
                    |target, sink| {
                        crate::models::qwen3_5::paged_forward::run_paged_prefill_unit(
                            &prefix.full_tokens,
                            suffix_tokens,
                            cached as u32,
                            prefix.gdn_prefix_already_primed,
                            &embed,
                            target,
                            &layer_kinds,
                            chunk_size,
                            rope_deltas,
                            turn_cancel.as_deref(),
                            Some(sink),
                            end_output,
                        )
                    },
                )?;
            self.publish_dense_gdn_materialized_prefix_checkpoint(
                &prefix.full_tokens,
                prefix.cache_salt,
                checkpoint,
            );
            return Ok((logits, None, None));
        }
        // Splash `publishReachedStateBoundaries` runs for every request: an
        // MTP sequence's prefill reaches its points as a plain one does.
        let lane_states = self.dflash2.is_none()
            && self
                .dflash2_states
                .turns
                .contains_key(&self.active_scheduled_seq.unwrap_or(0));
        let cached = prefix.effective_cached_prefix_len;
        let captures = if lane_states {
            crate::models::qwen3_5::dflash2_turn::lane_command_breaks(
                self,
                cached,
                cached + suffix_tokens.len(),
                chunk_size,
            )
        } else {
            Vec::new()
        };
        let mut sink = crate::models::qwen3_5::dflash2_turn::LaneStateSink::new(&captures);
        let taps = lane_states.then_some(&mut sink as &mut dyn PrefillTapSink);
        let mut lane_target;
        let mut plain_target;
        let target: &mut dyn crate::models::qwen3_5::paged_forward::PrefillTarget<DecoderLayer> =
            if lane_states {
                lane_target = crate::models::qwen3_5::dflash2_turn::LanePrefill(&mut *self);
                &mut lane_target
            } else {
                plain_target = crate::models::qwen3_5::paged_forward::PrefillParts {
                    layers: &mut self.layers,
                    caches: self.caches.as_mut().ok_or_else(|| {
                        Error::from_reason("paged_prefill: caches not initialized")
                    })?,
                    final_norm: &self.final_norm,
                    lm_head: &self.lm_head,
                    adapter: self.paged_adapter.as_mut().ok_or_else(|| {
                        Error::from_reason("paged_prefill: paged_adapter dropped")
                    })?,
                };
                &mut plain_target
            };
        let keep_hidden_tokens = if mtp_seq.is_some() {
            Some(suffix_tokens.len())
        } else if capture_prompt_hidden {
            Some(prefix.full_tokens.len())
        } else {
            None
        };
        let mut prompt_hidden = None;
        let (logits, checkpoint) = if let Some(keep_tokens) = keep_hidden_tokens {
            let (logits, hidden, checkpoint) =
                crate::models::qwen3_5::paged_forward::run_paged_prefill_chunk_with_hidden_with_size(
                    &prefix.full_tokens,
                    suffix_tokens,
                    cached as u32,
                    prefix.gdn_prefix_already_primed,
                    &embed,
                    target,
                    &layer_kinds,
                    chunk_size,
                    Some(keep_tokens),
                    rope_deltas,
                    turn_cancel.as_deref(),
                    taps,
                )?;
            if mtp_seq.is_some() {
                mtp_hidden = Some(hidden);
            } else {
                prompt_hidden = Some(hidden);
            }
            (logits, checkpoint)
        } else {
            crate::models::qwen3_5::paged_forward::run_paged_prefill_chunk_with_size(
                &prefix.full_tokens,
                suffix_tokens,
                cached as u32,
                prefix.gdn_prefix_already_primed,
                &embed,
                target,
                &layer_kinds,
                chunk_size,
                rope_deltas,
                turn_cancel.as_deref(),
                taps,
            )?
        };
        if let Some(seq) = mtp_seq {
            crate::models::qwen3_5::scheduled_mtp::ScheduledMtpTarget::prefill_scheduled_mtp(
                self,
                seq,
                (prefix.effective_cached_prefix_len + suffix_tokens.len()) as u32,
                mtp_hidden.ok_or_else(|| Error::from_reason("MTP prefill omitted its seed"))?,
                suffix_tokens,
            )?;
        }
        self.publish_dense_gdn_materialized_prefix_checkpoint(
            &prefix.full_tokens,
            prefix.cache_salt,
            checkpoint,
        );
        Ok((Some(logits), None, prompt_hidden))
    }
}

impl crate::models::qwen3_5::paged_forward::PrefillTarget<DecoderLayer> for Qwen35Inner {
    fn parts(
        &mut self,
    ) -> Result<crate::models::qwen3_5::paged_forward::PrefillParts<'_, DecoderLayer>> {
        Ok(crate::models::qwen3_5::paged_forward::PrefillParts {
            layers: &mut self.layers,
            caches: self
                .caches
                .as_mut()
                .ok_or_else(|| Error::from_reason("paged_prefill: caches not initialized"))?,
            final_norm: &self.final_norm,
            lm_head: &self.lm_head,
            adapter: self
                .paged_adapter
                .as_mut()
                .ok_or_else(|| Error::from_reason("paged_prefill: paged_adapter dropped"))?,
        })
    }

    fn record(&mut self, chunk: &[u32]) -> Result<()> {
        crate::models::qwen3_5::dflash2_turn::record_chunk_claimed(self, chunk)
    }

    fn prepare_capture(
        &mut self,
        row: u32,
    ) -> Result<crate::models::qwen3_5::paged_forward::CaptureGrant> {
        crate::models::qwen3_5::dflash2_turn::reserve_capture(self, row)
    }

    fn reached(
        &mut self,
        row: u32,
        outcome: crate::models::qwen3_5::paged_forward::Reached,
    ) -> Result<()> {
        crate::models::qwen3_5::dflash2_turn::reached(self, row, outcome)
    }

    fn use_store_epilogue(&self) -> bool {
        !self.is_moe() && !crate::accelerator::cuda_ops_available()
    }
}

impl Qwen35Inner {
    /// Validate and promote a rolling decode `StateClass::Checkpoint` handed
    /// off by `scheduled_turn_closed` into a durable `StateClass::Ordinary`
    /// turn-end state once `finalize_turn_keep_live_per_block` has registered
    /// the turn's full blocks.
    ///
    /// Returns `true` if the entry was valid and promoted (or was already
    /// `Ordinary`), `false` if it was stale/invalid (for example after a
    /// `reconcile_paged_request_tokens` rollback below its depth) so the caller
    /// can retire it.
    fn promote_pending_turn_end_checkpoint(
        &mut self,
        cp_id: crate::models::qwen3_5::dflash2_state::store::EntryId,
        cp_pub: u64,
        cache_salt: u64,
    ) -> bool {
        if self.paged_gdn_state_dirty {
            return false;
        }
        let Some((depth, was_checkpoint)) = (|| {
            let adapter = self.paged_adapter.as_ref()?;
            let block_size = adapter.block_size().max(1) as usize;
            let req_tokens = adapter.request_tokens();
            let last_full_block = (req_tokens.len() / block_size) * block_size;
            let entry = self.dflash2_states.store.get(cp_id)?;
            if entry.publication() != cp_pub || entry.salt() != cache_salt {
                return None;
            }
            let depth = entry.depth();
            if depth == 0
                || depth > last_full_block
                || !adapter.prefix_cached(entry.mark())
                || entry.tokens() != &req_tokens[..depth]
            {
                return None;
            }
            Some((depth, entry.checkpoint()))
        })() else {
            return false;
        };
        let depth_u32 = u32::try_from(depth).unwrap_or(u32::MAX);
        let now = crate::models::qwen3_5::dflash2_state::disk::clock(&*self);
        let states = &mut self.dflash2_states;
        states.store.reuse(cp_id, false);
        if was_checkpoint {
            if let Some(disk) = states.disk.as_mut() {
                disk.engine.promote_disk_checkpoint(&states.store, cp_id);
            }
            states.counters.replay_state_publications += 1;
        }
        // Enqueue write-behind idempotently for any valid turn-end handoff that
        // does not yet have a disk copy (for example when a preempted peer
        // already promoted the shared RAM checkpoint to Ordinary without
        // scheduling write-behind).
        if states
            .store
            .get(cp_id)
            .is_some_and(|entry| entry.disk().is_none())
        {
            crate::models::qwen3_5::dflash2_state::write_behind::published_with_head(
                states, cp_id, depth_u32, now, false,
            );
        }
        self.sync_gdn_state_marks();
        true
    }
}

impl PagedBackend for Qwen35Inner {
    type PagedDecode<'a>
        = PagedStepper<Qwen35PagedDecode<'a>>
    where
        Self: 'a;
    type PrefixState = Qwen35PrefixState;

    fn set_generation_suffix(&mut self, suffix: Option<std::sync::Arc<[u32]>>) {
        self.dflash2_states.generation_suffix = suffix;
    }

    fn prime_prefix_state(
        &mut self,
        plan: &[u32],
        reuse_cache: bool,
        _block_size: usize,
        _extra_keys: &[u64],
        cache_salt: u64,
    ) -> Result<Self::PrefixState> {
        if self.draft_lane_turn() {
            return crate::engine::dspark_turn::PagedDsparkBackend::prime_dspark_prefix_state(
                self,
                plan,
                reuse_cache,
                cache_salt,
            );
        }
        if self.dflash2.is_some() && !self.live_image_ar_turn {
            return crate::models::qwen3_5::dflash2_turn::prime_scheduled_draft_lane(
                self,
                plan,
                reuse_cache,
                cache_salt,
                |inner, hit| inner.prime_dense_prefix(plan, cache_salt, Some(hit)),
            );
        }
        let prefix = self.prime_dense_prefix(plan, cache_salt, None)?;
        self.open_dense_lane_turn(
            plan,
            prefix.effective_cached_prefix_len,
            cache_salt,
            reuse_cache,
        )?;
        Ok(prefix)
    }

    fn paged_prefill(
        &mut self,
        suffix_tokens: &[u32],
        prefix: &Self::PrefixState,
        stream: Stream,
    ) -> Result<MxArray> {
        let want_prompt_hidden = std::mem::take(&mut self.want_paged_mtp_prompt_hidden);
        self.pending_prompt_hidden = None;
        if self.draft_lane_turn() {
            return crate::engine::dspark_turn::PagedDsparkBackend::paged_prefill_with_draft_state(
                self,
                suffix_tokens,
                prefix,
                stream,
            );
        }
        let capture_prompt_hidden = want_prompt_hidden && prefix.effective_cached_prefix_len() == 0;
        let (logits, _, prompt_hidden) = self.dense_paged_prefill_unit_inner(
            suffix_tokens,
            prefix,
            None,
            crate::models::qwen3_5::paged_forward::ChunkOutput::Read,
            capture_prompt_hidden,
        )?;
        let logits =
            logits.ok_or_else(|| Error::from_reason("a read paged prefill gave no logits"))?;
        self.pending_prompt_hidden = prompt_hidden.map(|h| (h, prefix.full_tokens.clone()));
        Ok(logits)
    }

    fn begin_paged_decode(&mut self) -> Result<Self::PagedDecode<'_>> {
        // Pure-Rust eager paged decode: the stepper drives
        // `run_paged_decode_step` against the live post-prefill adapter pools +
        // GDN caches. No compiled-graph seeding / lifecycle locks needed.
        if self.active_scheduled_seq.is_none() {
            self.serial_decode =
                Some(crate::models::qwen3_5::dflash2_turn::SerialDecode::Autoregressive);
        }
        Ok(PagedStepper(Qwen35PagedDecode {
            inner: self,
            marks_synced: false,
            prev_gdn_handles: None,
        }))
    }

    fn admit_paged_speculative_decode(&mut self, p: &engine::ChatParams) -> Result<bool> {
        // MTP acceptance gate: a previous turn whose draft head accepted below
        // break-even decodes THIS turn plain AR.
        if !p.mtp_adaptive_depth && !self.mtp_gate_allows(p.mtp_depth.max(1) as u32) {
            self.pending_prompt_hidden = None;
            return Ok(false);
        }
        let Some(plan) = self.execution_plan().speculative else {
            self.pending_prompt_hidden = None;
            return Ok(false);
        };
        // Pre-cycle lookahead reservation (I1) while AR fallback is still an
        // option — allocator exhaustion inside the verify loop would instead
        // surface as a turn error and invalidate the paged session.
        let rows = u32::try_from(crate::engine::mtp_turn::turn_lookahead_rows(plan, p))
            .unwrap_or(u32::MAX);
        let reserved = crate::models::qwen3_5::dflash2_turn::lookahead_claimed(self, |inner| {
            inner
                .paged_adapter
                .as_mut()
                .ok_or_else(|| {
                    Error::from_reason("Qwen3.5 paged speculative admission: paged_adapter is None")
                })?
                .reserve_rows(rows)
                .map(drop)
                .map_err(Error::from_reason)
        })
        .map_err(|e| {
            self.pending_prompt_hidden = None;
            Error::from_reason(format!(
                "Qwen3.5 paged speculative lookahead reservation: {}",
                e.reason
            ))
        })?;
        if !reserved {
            self.pending_prompt_hidden = None;
            tracing::warn!(
                target: "mlx_core::qwen3_5::paged",
                lookahead_rows = rows,
                "Qwen3.5 paged speculative lookahead reservation refused; falling back to \
                 autoregressive decode"
            );
        }
        Ok(reserved)
    }

    fn run_paged_speculative_decode(
        &mut self,
        args: crate::engine::backend::PagedSpeculativeArgs<'_, '_, '_>,
    ) -> Result<()> {
        // Pure-Rust eager paged dense MTP. The main Step-A / verify forwards
        // route through the paged adapter (`run_paged_step_with_hidden` /
        // `run_paged_verify_step`); the GDN recurrent state stays FLAT in
        // `self.caches` Linear slots, so the tape replay (the rollback
        // keystone) is IDENTICAL to the flat eager arm. Full-attention K/V
        // lives in the paged pool, so the rollback rewinds it through the
        // facade cycle, NOT a `self.caches` KV trim.
        let crate::engine::backend::PagedSpeculativeArgs {
            y,
            prompt_len,
            params,
            reasoning_tracker,
            profiler,
            max_new_tokens,
            eos_id,
            generated_tokens,
            token_history,
            finish_reason,
            first_token_instant,
            report_perf,
            generation_stream,
            cancel_flag,
            streaming,
        } = args;
        let (prompt_hidden, prompt_hidden_ids) = match self.pending_prompt_hidden.take() {
            Some((hidden, ids)) => (Some(hidden), Some(ids)),
            None => (None, None),
        };
        let mut owned_params = None;
        let effective_params =
            if params.extra_eos_ids.is_empty() && !self.gen_defaults.eos_token_ids.is_empty() {
                let mut cloned = params.clone();
                cloned.extra_eos_ids = self.gen_defaults.eos_token_ids.clone();
                owned_params.insert(cloned)
            } else {
                params
            };
        if !self.is_moe() {
            profiler.set_label("chat_paged_mtp_eager");
        }
        MxArray::async_eval_arrays(&[&y]);
        let mut rng = rand::rng();
        let outcome = crate::engine::mtp_turn::run_mtp_turn(
            self,
            &mut rng,
            crate::engine::mtp_turn::MtpTurnArgs {
                y,
                depth: effective_params.mtp_depth,
                params: effective_params,
                reasoning_tracker,
                profiler,
                max_new_tokens,
                eos_id,
                // Reborrowed so the frontier check below can still read the
                // emitted count once the loop returns.
                generated_tokens: &mut *generated_tokens,
                token_history,
                finish_reason,
                first_token_instant,
                report_perf,
                generation_stream,
                prompt_hidden,
                prompt_hidden_ids,
                cancel_flag,
            },
            streaming,
        )?;
        self.paged_mtp_last_rollback_unemitted = outcome.rollback_unemitted;
        debug_assert!(
            !outcome.desynced,
            "the paged dense MTP stepper must rewind both state kinds itself and never \
             arm the flat desync latch"
        );
        // At the epilogue boundary: the adapter and the drop-last history the
        // epilogue is about to persist must sit at ONE frontier before any GDN
        // state is keyed on that history. Runs BEFORE `finish_paged_turn`
        // reconciles, because reconcile would roll the adapter back to the
        // history length without moving the recurrent state with it and hide
        // exactly the skew this catches.
        let expected_history_len = prompt_len + generated_tokens.len().saturating_sub(1);
        self.check_dense_paged_frontier(expected_history_len, "paged MTP epilogue");
        Ok(())
    }

    fn finalize_paged_turn(&mut self, reuse_cache: bool, cache_salt: u64) {
        self.want_paged_mtp_prompt_hidden = false;
        self.pending_prompt_hidden = None;
        // Terminal lifecycle block of a paged turn. Success: keep the request
        // live across turns when reuse is on, using PER-BLOCK extra keys (NOT
        // qwen3's empty `&[]`), so the next turn's continue builds on the
        // partial trailing block's live K/V; otherwise register full blocks
        // for reuse + release. The trait hook remains infallible, but an adapter
        // error must downgrade the session before the engine's unconditional
        // `save_paged_history` call can publish image-placeholder history.
        self.paged_finalize_failed = false;
        self.paged_turn_seq = self
            .paged_adapter
            .as_ref()
            .and_then(PagedKVCacheAdapter::active_seq_id);
        let seq_id = self.active_scheduled_seq.unwrap_or(0);
        let pending_cp = self
            .dflash2_states
            .pending_turn_end_checkpoints
            .remove(&seq_id);
        // A DFlash2 turn's lane is released at its end (Splash
        // `Engine::release`): its states are the published ones.
        let dflash2 = self.dflash2.is_some() && self.dflash2_states.turns.contains_key(&seq_id);
        let image_kv_semantics = self.image_kv_semantics();
        let mut release_pending = false;
        let mut finalize_error = match self.paged_adapter.as_mut() {
            Some(adapter) if reuse_cache && !dflash2 => {
                let total_for_finalize = adapter.request_tokens().len();
                let block_size = adapter.block_size();
                let finalize_extra_keys = engine::build_paged_extra_keys_with_semantics(
                    total_for_finalize,
                    block_size,
                    &self.cached_paged_image_token_positions,
                    image_kv_semantics,
                );
                adapter
                    .finalize_turn_keep_live_per_block(&finalize_extra_keys, cache_salt)
                    .err()
            }
            Some(adapter) => {
                let total_for_finalize = adapter.request_tokens().len();
                let block_size = adapter.block_size();
                let finalize_extra_keys = engine::build_paged_extra_keys_with_semantics(
                    total_for_finalize,
                    block_size,
                    &self.cached_paged_image_token_positions,
                    image_kv_semantics,
                );
                // The release is attempted below, even when registration fails.
                release_pending = true;
                crate::models::qwen3_5::dflash2_turn::log_turn_end("register");
                adapter
                    .register_full_blocks_for_reuse_per_block(&finalize_extra_keys, cache_salt)
                    .err()
            }
            None => Some("paged_adapter is None during dense finalization".to_owned()),
        };
        // Always attempt the release for the non-reuse path, even when
        // registration failed.
        if release_pending && let Some(adapter) = self.paged_adapter.as_mut() {
            crate::models::qwen3_5::dflash2_turn::log_turn_end("release");
            finalize_error = finalize_error.or(adapter.release_request().err());
        }
        if let Some((cp_id, cp_pub)) = pending_cp {
            let promoted = if reuse_cache && !dflash2 && finalize_error.is_none() {
                self.promote_pending_turn_end_checkpoint(cp_id, cp_pub, cache_salt)
            } else {
                false
            };
            if !promoted
                && crate::models::qwen3_5::dflash2_turn::retire_disposable_checkpoint(
                    &mut self.dflash2_states,
                    (cp_id, cp_pub),
                )
            {
                self.sync_gdn_state_marks();
            }
        }
        crate::models::qwen3_5::dflash2_turn::end_turn_states(self);
        if dflash2 {
            let fresh = self.fresh_dflash2_layer_caches();
            let lane = self.caches.replace(fresh);
            crate::models::qwen3_5::dflash2_turn::note_released_lane(lane);
            self.idle_dflash2_lane();
            self.dflash2_states.released = true;
            self.paged_gdn_state_dirty = false;
        }
        if let Some(error) = finalize_error {
            self.downgrade_failed_paged_finalize(&error);
        }
    }

    fn abort_paged_turn(&mut self) {
        self.want_paged_mtp_prompt_hidden = false;
        self.pending_prompt_hidden = None;
        let seq_id = self.active_scheduled_seq.unwrap_or(0);
        if let Some(cp) = self
            .dflash2_states
            .pending_turn_end_checkpoints
            .remove(&seq_id)
            && crate::models::qwen3_5::dflash2_turn::retire_disposable_checkpoint(
                &mut self.dflash2_states,
                cp,
            )
        {
            self.sync_gdn_state_marks();
        }
        // Hybrid error-path teardown: K/V and GDN may have advanced by
        // different amounts, so a bare adapter release would leave a false-live
        // recurrent session behind. Never register / keep live; invalidate all
        // model-local continuation state without masking the original error.
        self.invalidate_dense_paged_session("generic paged turn abort");
    }

    fn paged_decode_stream(&self, _generation_stream: Stream) -> Stream {
        // Run the paged DECODE on the canonical DEFAULT stream, NOT the
        // `generation_stream`. dense's paged forward + every
        // `y.eval()` run on the MLX DEFAULT stream; running the forward on a
        // queue separate from the shared loop's top-of-iteration `y.eval()`
        // (always on the default stream) would force a cross-queue
        // completion-wait every token.
        // `paged_prefill` still runs on `generation_stream`. See the
        // `PagedBackend::paged_decode_stream` doc for the full mechanism.
        Stream::default(crate::stream::DeviceType::Gpu)
    }

    fn save_paged_history(
        &mut self,
        save_tokens: &[u32],
        generated: &[u32],
        _keep_all: bool,
        reuse_cache: bool,
    ) -> Result<()> {
        let turn_seq = self.paged_turn_seq.take();
        let released = std::mem::take(&mut self.dflash2_states.released);
        // `finalize_paged_turn` is an infallible trait hook. When its adapter
        // operation failed it already invalidated the native caches and left
        // this one-turn latch so the engine's unconditional save cannot revive
        // the session from expanded image-placeholder ids.
        if std::mem::take(&mut self.paged_finalize_failed) {
            if turn_seq.is_none_or(|seq| seq == 0) {
                self.cached_token_history.clear();
                self.cached_image_key = None;
                self.cached_paged_image_token_positions.clear();
                self.cached_rope_deltas = None;
                self.gdn_last_history_checkpoint = None;
                self.caches = None;
            }
            return Ok(());
        }
        // dense paged ALWAYS drops the last token, regardless of the engine's
        // `keep_all` (length-exit) signal — the paged decode loop NEVER forwards
        // the LAST sampled token (the engine's forward gate skips it AND
        // `materialize_final` is a no-op for dense), so the last `generated`
        // entry is NOT in the adapter / GDN caches and must be dropped to keep
        // the saved history aligned with the live cache state. Ordering:
        // finalize → set history (drop-last, last_token_in_cache=false) → GDN
        // checkpoint → clear image key. PRESERVE THIS EXACT ORDER — it is the
        // most delicate part for T=0 byte-equality.
        if !reuse_cache {
            if turn_seq.is_none_or(|seq| seq == 0) {
                self.cached_token_history.clear();
                self.cached_image_key = None;
                self.cached_paged_image_token_positions.clear();
                self.cached_rope_deltas = None;
            }
            if let Some(seq_id) = turn_seq {
                self.end_gdn_use(seq_id);
            }
            return Ok(());
        }
        let mut full_history = save_tokens.to_vec();
        if !generated.is_empty() {
            // last_token_in_cache == false → drop-last UNCONDITIONAL.
            let upto = generated.len().saturating_sub(1);
            full_history.extend_from_slice(&generated[..upto]);
        }
        self.cached_token_history = full_history;
        // A released DFlash2 lane holds no live state to check or keep:
        // Splash forms no state at a turn's end.
        if released {
            if let Some(seq_id) = turn_seq {
                self.end_gdn_use(seq_id);
            }
            return Ok(());
        }
        // Frontier agreement before any GDN state is keyed on the history
        // just published. A disagreement arms the refuse-to-persist latch the
        // checkpoint store below consumes.
        let history_len = self.cached_token_history.len();
        self.check_dense_paged_frontier(history_len, "paged history save");
        // GDN history checkpoint — must run AFTER the history is set (it
        // snapshots the live recurrent caches keyed on `cached_token_history`),
        // BEFORE clearing the image key. A checkpoint/eval failure here
        // PROPAGATES (`?`) to abort the turn: a half-snapshotted or
        // failed-eval GDN state must NOT be published as a reusable
        // warm-continue checkpoint, or the next turn reads corrupt
        // recurrent state.
        let store = self.remember_dense_gdn_history_checkpoint()?;
        if let Some(seq_id) = turn_seq {
            self.end_gdn_use(seq_id);
        }
        if inference_trace_enabled() {
            write_inference_trace(format_args!(
                "[MLX_TRACE] qwen3.5-dense gdn_history_checkpoint stored={} tokens={} \
                 eval_ms={:.1} clone_ms={:.1} token_clone_ms={:.1} update_ms={:.1} \
                 total_ms={:.1}",
                store.stored,
                self.cached_token_history.len(),
                store.eval_ms,
                store.clone_ms,
                store.token_clone_ms,
                store.update_ms,
                store.total_ms
            ));
        }
        Ok(())
    }

    fn reconcile_paged_request_tokens(
        &mut self,
        prompt_len: usize,
        generated: &[u32],
        _keep_all: bool,
    ) -> bool {
        // dense ALWAYS drops the last token (see `save_paged_history`), so the
        // to-be-saved history length is `prompt_len + (generated.len() - 1)` (or
        // `prompt_len` when nothing was generated). Roll the adapter back to that
        // length so the next turn's warm-continue gate
        // (`prompt.starts_with(request_tokens())`) is not defeated by a trailing
        // token the pipelined loop recorded at the loop top before the
        // stop-check. `_keep_all` is intentionally ignored (qwen3 signal).
        //
        // Token accounting: on BOTH length and early-stop exits the to-be-saved
        // history equals the adapter cursor (the final/terminal forward was
        // skipped), so `surplus` is 0 and this is a true no-op for dense — but
        // the rollback is kept as the defensive contract the trait mandates.
        let seq_id = self.active_scheduled_seq.unwrap_or(0);
        let Some(adapter) = self.paged_adapter.as_mut() else {
            return true;
        };
        let mut rolled_back = false;
        if let Err((surplus, e)) = crate::engine::paged_epilogue::reconcile_paged_surplus(
            adapter.request_tokens().len(),
            prompt_len,
            generated.len(),
            _keep_all,
            crate::engine::paged_epilogue::FinalTokenPolicy::AlwaysDrop,
            |n| {
                if n > 0 {
                    rolled_back = true;
                }
                adapter.rollback_last_tokens(n)
            },
        ) {
            tracing::warn!(
                target: "mlx_core::qwen3_5::paged",
                "reconcile_paged_request_tokens: rollback_last_tokens({surplus}) failed \
                 (finalize releases the request; next turn cold-prefills): {e}",
            );
            self.dflash2_states.seq_committed_chains.remove(&seq_id);
            return false;
        }
        if rolled_back {
            self.dflash2_states.seq_committed_chains.remove(&seq_id);
        }
        true
    }
}

impl Qwen35Inner {
    /// The tokenizer, params and perf flag an image turn decodes with: the
    /// request config under the checkpoint's generation defaults, with the
    /// planned decoder projected in.
    pub fn vision_turn_params(
        &self,
        args: &WholeTurnArgs<'_>,
    ) -> Result<(Arc<Qwen3Tokenizer>, engine::ChatParams, bool)> {
        let mut config = args.config.clone();
        crate::engine::apply_generation_defaults(&mut config, &self.gen_defaults);
        apply_qwen35_dense_planned_decoder(&mut config, args.plan.decoder);
        let mut p = engine::extract_chat_params(&config);
        p.extra_eos_ids = self.gen_defaults.eos_token_ids.clone();
        let tokenizer = self
            .tokenizer
            .clone()
            .ok_or_else(|| Error::from_reason("Tokenizer not loaded"))?;
        let report_perf = p.report_performance;
        Ok((tokenizer, p, report_perf))
    }

    /// A DFlash2 turn on the pool: the pool window clamps a copy of the
    /// params, then the paged DSpark driver runs it.
    pub fn paged_dflash2_turn(&mut self, args: &mut WholeTurnArgs<'_>) -> Result<TurnOutput> {
        // When continuing a live image session with a text-only turn, DFlash2
        // releases seq 0 and resumes from an image-keyed parked state. Pre-verify,
        // claim memory for, and stage a covering image-keyed parked state (KV +
        // GDN + draft window when required) BEFORE releasing live seq 0 so a
        // window-less AR anchor or a claim refusal never tears down the live
        // image session or cold-replays `<|image_pad|>` placeholders as text.
        if self.cached_image_key.is_some()
            && !self.cached_paged_image_token_positions.is_empty()
            && args.tokens.starts_with(&self.cached_token_history)
        {
            let last_image_end = self
                .cached_paged_image_token_positions
                .iter()
                .map(|&(pos, _)| pos as usize + 1)
                .max()
                .unwrap_or(0);
            let block_size = self
                .paged_adapter
                .as_ref()
                .map_or(1, PagedKVCacheAdapter::block_size);
            let extra_keys = self.build_image_paged_extra_keys(
                args.tokens.len(),
                block_size,
                &self.cached_paged_image_token_positions,
            );
            let reuse_cache = if args.plan.is_delta {
                true
            } else {
                args.params.reuse_cache
            };
            self.dflash2_states.generation_suffix =
                args.tokenizer.generation_suffix(args.config).ok().flatten();
            let staged =
                crate::models::qwen3_5::dflash2_turn::stage_covering_image_dflash2_restore(
                    self,
                    args.tokens,
                    &extra_keys,
                    reuse_cache,
                    args.params.cache_salt,
                    last_image_end,
                )?;
            if let Some(staged) = staged {
                if let Some(old) = self.pending_image_dflash2_restore.replace(staged) {
                    crate::models::qwen3_5::dflash2_turn::return_staged_parked_restore(self, old);
                }
            } else {
                let live_seq0_available = self.caches.is_some()
                    && self
                        .paged_adapter
                        .as_ref()
                        .is_some_and(|adapter| adapter.is_live_for_continue_for(0));
                if !live_seq0_available {
                    return Err(Error::from_reason(
                        "image-conditioned DFlash2 prefix could not be restored through all image tokens and live session is unavailable; refusing to replay image placeholders as plain text",
                    ));
                }
                let mut fallback_args = WholeTurnArgs {
                    tokens: args.tokens,
                    tokenizer: args.tokenizer,
                    eos_id: args.eos_id,
                    config: args.config,
                    params: args.params,
                    thinking: args.thinking,
                    plan: crate::engine::plan::TurnPlan {
                        decoder: DecoderPlan::Autoregressive,
                        ..args.plan
                    },
                    sink: args.sink,
                    cancelled: args.cancelled,
                    media: args.media,
                };
                return self.paged_whole_turn(&mut fallback_args);
            }
        }
        let mut constrained_params = args.params.clone();
        if let Err(error) = self.preflight_paged_context(args.tokens.len(), &mut constrained_params)
        {
            if let Some(staged) = self.pending_image_dflash2_restore.take() {
                crate::models::qwen3_5::dflash2_turn::return_staged_parked_restore(self, staged);
            }
            return Err(error);
        }
        let mut constrained_args = WholeTurnArgs {
            tokens: args.tokens,
            tokenizer: args.tokenizer,
            eos_id: args.eos_id,
            config: args.config,
            params: &constrained_params,
            thinking: args.thinking,
            plan: args.plan,
            sink: args.sink,
            cancelled: args.cancelled,
            media: args.media,
        };
        let result = crate::engine::dspark_turn::run_paged_dspark_turn(self, &mut constrained_args);
        if let Some(staged) = self.pending_image_dflash2_restore.take() {
            crate::models::qwen3_5::dflash2_turn::return_staged_parked_restore(self, staged);
        }
        result
    }

    /// Whole-turn block-paged dispatch behind [`ChatBackend::run_paged_turn`].
    ///
    /// Both autoregressive and native-MTP turns (sync or stream, including text
    /// deltas over an image-derived live session) share the generic paged
    /// driver (`engine::paged_turn::run_paged_turn`). Planned native MTP arms
    /// `want_paged_mtp_prompt_hidden` so a cold prefill captures the prompt
    /// hidden states for `begin_mtp_decode`'s committed-history seed; turns
    /// blocked by the MTP acceptance gate leave the speculative lane before
    /// prefill so no prompt hidden buffer is retained.
    pub fn paged_whole_turn(&mut self, args: &mut WholeTurnArgs<'_>) -> Result<TurnOutput> {
        let mut constrained_params = args.params.clone();
        constrained_params.extra_eos_ids = self.gen_defaults.eos_token_ids.clone();
        // MTP acceptance gate: check before prefill so a gated turn neither
        // retains full-prompt hidden states nor invokes
        // `admit_paged_speculative_decode` a second time.
        if matches!(
            args.plan.decoder,
            DecoderPlan::Speculative(SpeculativeKind::NativeMtp)
        ) && !constrained_params.mtp_adaptive_depth
            && !self.mtp_gate_allows(constrained_params.mtp_depth.max(1) as u32)
        {
            args.plan.decoder = DecoderPlan::Autoregressive;
        }
        debug_assert!(
            !matches!(
                args.plan.decoder,
                DecoderPlan::Speculative(SpeculativeKind::NativeMtp)
            ) || self.has_mtp_weights()
        );
        self.preflight_paged_context(args.tokens.len(), &mut constrained_params)?;
        // When an AR continuation of a live image session runs on a DFlash2-loaded
        // model (either via fallback from `paged_dflash2_turn` or an explicit AR
        // request), keep seq 0 on the live AR path instead of letting
        // `draft_lane_turn()` release seq 0 and re-enter DFlash2 restore.
        let use_live_image_ar = self.dflash2.is_some()
            && self.active_scheduled_seq.is_none()
            && self.cached_image_key.is_some()
            && !self.cached_paged_image_token_positions.is_empty()
            && args.tokens.starts_with(&self.cached_token_history);
        let prev_live_image_ar = self.live_image_ar_turn;
        if use_live_image_ar {
            self.live_image_ar_turn = true;
        }
        if !self.draft_lane_turn() {
            self.dflash2_context = None;
            self.dflash2_turn_state = None;
            self.dflash2_prefix
                .note_drop("paged_whole_turn", DropKind::Dirtied);
        }
        self.want_paged_mtp_prompt_hidden = !self.is_moe()
            && matches!(
                args.plan.decoder,
                DecoderPlan::Speculative(SpeculativeKind::NativeMtp)
            )
            && self.has_mtp_weights();
        self.pending_prompt_hidden = None;
        let mut constrained_args = WholeTurnArgs {
            tokens: args.tokens,
            tokenizer: args.tokenizer,
            eos_id: args.eos_id,
            config: args.config,
            params: &constrained_params,
            thinking: args.thinking,
            plan: args.plan,
            sink: args.sink,
            cancelled: args.cancelled,
            media: args.media,
        };
        let result = crate::engine::paged_turn::run_paged_turn(self, &mut constrained_args);
        self.live_image_ar_turn = prev_live_image_ar;
        result
    }
}
