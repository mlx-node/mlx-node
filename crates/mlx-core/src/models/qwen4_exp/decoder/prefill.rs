use super::cuda_deferred::CudaGraphsGuard;
use super::*;

/// What every layer of one carried-window pass shares: the prompt length
/// before its first window, and when its page writes and layers submit.
#[derive(Clone, Copy)]
pub(in super::super) struct GroupPass {
    pub(in super::super) base: usize,
    pub(in super::super) async_window: bool,
    pub(in super::super) submit_span: usize,
    pub(in super::super) defer_final: bool,
    pub(in super::super) metal_paced: bool,
}

/// Paused mid-layer state for a budgeted prefill pass so decoding lanes can
/// interleave every `budget_ms` without fragmenting canonical KV/prefix cuts.
pub struct ResumablePrefill {
    /// Start row of the scheduler-planned slice `[slice_start, slice_end)` that
    /// this paused run belongs to (may span multiple sub-chunks when
    /// `slice_end - slice_start > max_resumable`).
    pub(in super::super) slice_start: usize,
    /// End row of the scheduler-planned slice `[slice_start, slice_end)`.
    pub(in super::super) slice_end: usize,
    /// Start row of the active sub-chunk (or the next sub-chunk when
    /// [`Self::is_between_chunks`] is true).
    pub(in super::super) start: usize,
    /// End row of the active sub-chunk (equal to `start` when
    /// [`Self::is_between_chunks`] is true).
    pub(in super::super) end: usize,
    pub(in super::super) next_layer: usize,
    pub(in super::super) total_layers: usize,
    pub(in super::super) tokens: Vec<u32>,
    next_tokens: Vec<u32>,
    pub(in super::super) streams: Vec<MxArray>,
    pub(in super::super) prefill_normed: Option<hyper::CarriedHc>,
    pub(in super::super) project_logits: bool,
    pub(in super::super) pass_cfg: GroupPass,
    pub(in super::super) started: std::time::Instant,
    running_taps: Option<(Vec<Option<MxArray>>, bool)>,
    pub(in super::super) prefill_ckpt: Option<(usize, Vec<LayerCache>)>,
    /// Wall duration (ms) of the most recently completed GPU pacing window in
    /// this pass, persisted across pause/resume slices so subsequent slices
    /// predict budget overshoot before building an extra overlapping window.
    pub(in super::super) last_window_ms: Option<f64>,
}

impl ResumablePrefill {
    /// Create a lightweight inter-subchunk checkpoint holding zero GPU tensors
    /// after completing all rows in `[slice_start, next_start)` of a multi-chunk
    /// scheduled slice `[slice_start, slice_end)`.
    pub(in super::super) fn between_chunks(
        slice_start: usize,
        slice_end: usize,
        next_start: usize,
        total_layers: usize,
    ) -> Self {
        Self {
            slice_start,
            slice_end,
            start: next_start,
            end: next_start,
            next_layer: 0,
            total_layers,
            tokens: Vec::new(),
            next_tokens: Vec::new(),
            streams: Vec::new(),
            prefill_normed: None,
            project_logits: false,
            pass_cfg: GroupPass {
                base: next_start,
                async_window: false,
                submit_span: 0,
                defer_final: false,
                metal_paced: false,
            },
            started: std::time::Instant::now(),
            running_taps: None,
            prefill_ckpt: None,
            last_window_ms: None,
        }
    }

    /// True when this paused run yielded cleanly between sub-chunks of a
    /// multi-chunk scheduled slice (holding zero GPU tensors).
    pub fn is_between_chunks(&self) -> bool {
        self.start == self.end && self.tokens.is_empty() && self.streams.is_empty()
    }

    /// Scheduler-planned slice bounds `[slice_start, slice_end)` owning this run.
    pub fn slice_range(&self) -> (usize, usize) {
        (self.slice_start, self.slice_end)
    }

    /// Active sub-chunk bounds `[start, end)` (`start == end` between chunks).
    pub fn chunk_range(&self) -> (usize, usize) {
        (self.start, self.end)
    }

    /// Approximate rows completed so far across completed sub-chunks plus the
    /// active sub-chunk (`(start - slice_start) + (end - start) * next_layer / total_layers`),
    /// feeding scheduler progress reporting and liveness checks.
    pub(in super::super) fn progress_rows(&self) -> u32 {
        let completed_subchunks = self.start.saturating_sub(self.slice_start);
        let in_chunk =
            (self.end.saturating_sub(self.start)) * self.next_layer / self.total_layers.max(1);
        (completed_subchunks + in_chunk) as u32
    }

    /// Next layer index to execute when this paused pass resumes.
    pub fn next_layer(&self) -> usize {
        self.next_layer
    }

    /// Wall duration (ms) of the most recently completed GPU pacing window in this pass.
    pub fn last_window_ms(&self) -> Option<f64> {
        self.last_window_ms
    }

    #[cfg(any(test, feature = "test-hooks"))]
    pub fn set_last_window_ms_for_test(&mut self, ms: Option<f64>) {
        self.last_window_ms = ms;
    }

    /// Whether this paused pass carries an armed in-kernel single-pass checkpoint frontier.
    pub fn has_prefill_ckpt(&self) -> bool {
        self.prefill_ckpt.is_some()
    }
}

/// Outcome of one budgeted layer-sliced prefill pass step.
pub enum ResumablePrefillOutcome {
    /// Budget expired cleanly at a layer boundary; resume after interleaved decode.
    Paused(Box<ResumablePrefill>),
    /// All layers completed; returns the final logits (or mixed hidden when `!project_logits`).
    Done(MxArray),
}

/// The most windows a layer-major group holds on a store whose slots can
/// miss.
pub(in super::super) const PARTIAL_GROUP_WINDOWS: usize = 4;

/// How the layer-major groups of a prompt are bounded.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GroupLimit {
    /// One group per run of whole windows, cut only at the deepest
    /// checkpoint and the replay point inside it (a direct fill).
    Whole,
    /// At most this many windows per group, cut at every state point (a
    /// store whose slots can miss).
    Windows(usize),
}

impl GroupLimit {
    /// The most windows one group holds.
    pub(in super::super) fn per_group(self) -> usize {
        match self {
            Self::Whole => usize::MAX,
            Self::Windows(windows) => windows,
        }
    }
}

impl Decoder {
    #[cfg(any(test, feature = "test-hooks"))]
    pub fn seed_running_tap_and_rotary_for_test(&mut self) -> Result<()> {
        let tap_layer = self.config.num_hidden_layers.saturating_sub(1);
        self.set_hidden_taps_with_mode(Some(&[tap_layer]), hidden_taps::TapMode::StreamMean)?;
        self.begin_taps();
        let w = (self.config.hc_count * self.config.hidden_size) as i64;
        let fake_stream = MxArray::zeros(&[1, 1, w], Some(crate::array::DType::Float32))?;
        self.tap_layer(tap_layer, &[fake_stream])?;
        let _ = self.rotary_tables.borrow_mut().cos_sin_tables(
            vec![[0, 0, 0]],
            8,
            10_000.0,
            [0, 0, 0],
            false,
            None,
            crate::array::DType::Float32,
        )?;
        Ok(())
    }

    #[cfg(any(test, feature = "test-hooks"))]
    pub fn running_taps_and_rotary_live_for_test(&self) -> (bool, usize) {
        let running = self.hidden_tap_bytes() > 0;
        let rotary = self.rotary_tables.borrow().tables.len();
        (running, rotary)
    }

    /// The rows of the next prefill pass after `history`: the admitted
    /// window, halved where it would outgrow a refused gate's reservation.
    pub fn prefill_pass_window(&self) -> usize {
        self.prefill_rows_at(self.history.len())
    }

    /// Whether Metal native tiled QSA prefill can serve media/M-RoPE turns on
    /// this decoder (Metal explicit rotary tables support M-RoPE).
    ///
    /// Config geometry and `activation_bf16` are enforced inside
    /// `memory::prefill_scratch_with_tiled`.
    pub fn metal_media_tiled_qsa_eligible(&self) -> bool {
        !super::super::cuda_qwen4_fast_enabled()
            && crate::engine::persistence::compiled_forward_backend_available()
            && (self.paged.as_ref().is_some_and(|a| a.block_size() == 32) || self.ssd_kv.is_some())
            && super::super::memory::metal_tiled_qsa_native_supported(&self.config)
    }

    /// Whether CUDA paged BF16/NVFP4 QSA prefill can serve media/M-RoPE turns on
    /// this decoder via explicit `(cos_tbl, sin_tbl)` rotary tables.
    pub fn cuda_media_tiled_qsa_eligible(&self) -> bool {
        super::super::cuda_qwen4_fast_enabled()
            && (self.can_use_cuda_paged_qsa(DType::BFloat16)
                || self.can_use_cuda_ssd_kv_qsa(DType::BFloat16))
    }

    /// The rows of a prefill pass that starts after `history_len` tokens.
    ///
    /// Starts from the unified `prefill_slice_size()` (`prefill_chunk_size`),
    /// respects non-empty draft scopes, and strictly caps execution against
    /// `host_prefill_scratch` / `planned_scratch` so runtime prefill never
    /// exceeds the reserved scratch budget (including when
    /// `MLX_QWEN4_CUDA_FAST=0` falls back to flat graph QSA scratch).
    pub fn prefill_rows_at(&self, history_len: usize) -> usize {
        self.prefill_rows_at_mode(
            history_len,
            !self.has_media_rope()
                || self.metal_media_tiled_qsa_eligible()
                || self.cuda_media_tiled_qsa_eligible(),
        )
    }

    pub(in super::super) fn prefill_rows_at_mode(
        &self,
        history_len: usize,
        allow_tiled: bool,
    ) -> usize {
        let mut window = self.prefill_slice_size().max(1);
        if self.in_mtp() {
            window = window.min(super::super::MAX_PREFILL_CHUNK);
        }
        let budget = match (self.host_prefill_scratch, self.planned_scratch) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (Some(a), None) | (None, Some(a)) => Some(a),
            (None, None) => None,
        };
        if let Some(budget) = budget {
            window = window.min(super::super::memory::prefill_window_within_mode(
                &self.config,
                window,
                budget,
                history_len.saturating_add(window),
                allow_tiled,
            ));
        }
        if let Some(ssd_kv) = &self.ssd_kv {
            let page = super::super::ssd_kv::SSD_KV_PAGE_TOKENS;
            let max_rows = (ssd_kv.hot_slots() as usize)
                .saturating_mul(page)
                .saturating_sub(history_len % page)
                .max(1);
            window = window.min(max_rows);
        }
        window
    }

    pub fn prefill_slice_size(&self) -> usize {
        self.prefill_chunk_size
    }

    /// Chunk window for [`Decoder::prefill_decision`] (Clef-2 single-pass hidden
    /// state prefill without a paged pool).
    ///
    /// Preserves [`Decoder::prefill_rows_at`] for chat/paged paths while
    /// avoiding the legacy FP32 non-tiled scratch collapse on multimodal prompts:
    /// - When `total_tokens <= indexer_budget`, sparse QSA never runs (only
    ///   causal FlashAttention SDPA + BF16 MLP/GDN/PLE), matching tiled scratch.
    /// - On CUDA without a paged pool, `cuda_flat_sdpa` runs tiled BF16 QSA
    ///   (`qsa_sparse_sdpa_cuda`) even when sparse.
    /// - On Metal sparse multimodal without a paged pool, prices BF16 tiled
    ///   base scratch plus flat `qsa_select` block scores and flat BF16 KV.
    pub(in super::super) fn prefill_decision_window(
        &self,
        history_len: usize,
        total_tokens: usize,
    ) -> usize {
        let cuda_flat_tiled = super::super::cuda_qwen4_fast_enabled()
            && !self.has_kv_pool()
            && self.config.activation_bf16
            && self.config.head_dim == 256;
        let allow_tiled = !self.has_media_rope()
            || total_tokens <= self.config.indexer_budget
            || cuda_flat_tiled
            || self.metal_media_tiled_qsa_eligible()
            || self.cuda_media_tiled_qsa_eligible();
        if allow_tiled {
            return self.prefill_rows_at_mode(history_len, true);
        }
        if !super::super::cuda_qwen4_fast_enabled()
            && crate::engine::persistence::compiled_forward_backend_available()
            && self.config.activation_bf16
        {
            let remaining = total_tokens.saturating_sub(history_len).max(1);
            let mut window = self.prefill_slice_size().max(1).min(remaining);
            let budget = match (self.host_prefill_scratch, self.planned_scratch) {
                (Some(a), Some(b)) => Some(a.min(b)),
                (Some(a), None) | (None, Some(a)) => Some(a),
                (None, None) => None,
            };
            if let Some(budget) = budget {
                let c = &self.config;
                let ratio = c.indexer_compress_ratio.max(1) as u64;
                let scratch_for = |w: usize| -> u64 {
                    let end_ctx = history_len.saturating_add(w).min(total_tokens);
                    let base =
                        super::super::memory::prefill_scratch_with_tiled(c, w, end_ctx, true);
                    let blocks = end_ctx as u64 / ratio;
                    let flat_qsa = (w as u64)
                        .saturating_mul(c.indexer_n_heads as u64 * 8 + 24)
                        .saturating_mul(blocks)
                        .saturating_add(
                            2u64.saturating_mul(c.num_key_value_heads as u64)
                                .saturating_mul(end_ctx as u64)
                                .saturating_mul(c.head_dim as u64)
                                .saturating_mul(2),
                        );
                    base.saturating_add(flat_qsa)
                };
                while window > super::super::MAX_PREFILL_CHUNK && scratch_for(window) > budget {
                    window = window
                        .saturating_sub(super::super::prefix_state::BLOCK_ROWS)
                        .max(super::super::MAX_PREFILL_CHUNK);
                }
                while window > 1 && scratch_for(window) > budget {
                    window /= 2;
                }
            }
            return window;
        }
        self.prefill_rows_at_mode(history_len, false)
    }

    #[cfg(any(test, feature = "test-hooks"))]
    pub fn prefill_decision_window_for_test(
        &self,
        history_len: usize,
        total_tokens: usize,
    ) -> usize {
        self.prefill_decision_window(history_len, total_tokens)
    }

    /// Traverse a bounded prompt chunk layer by layer, sharing weight reads
    /// and projections across its tokens. Verification retains singleton
    /// arithmetic and captures state at every accepted frontier.
    #[cfg(any(test, feature = "test-hooks"))]
    pub fn prefill_chunk(
        &mut self,
        tokens: &[u32],
        embeddings: Option<&MxArray>,
        project_logits: bool,
    ) -> Result<MxArray> {
        self.prefill_chunk_ahead(tokens, &[], embeddings, project_logits)
    }

    /// `prefill_chunk` whose caller knows the window after this one:
    /// `next`'s rows are requested while this window runs.
    pub fn prefill_chunk_ahead(
        &mut self,
        tokens: &[u32],
        next: &[u32],
        embeddings: Option<&MxArray>,
        project_logits: bool,
    ) -> Result<MxArray> {
        self.prefill_chunk_ahead_with_views(tokens, next, embeddings, project_logits, true)
    }

    fn drain_ssd_kv_on_prefill_error(&mut self, error: &Error, context: &str) {
        let Some(ssd_kv) = &mut self.ssd_kv else {
            super::super::paged::synchronize_gpu_streams();
            return;
        };
        if let Err(sync_err) =
            crate::transformer::paged_kv_cache_adapter::synchronize_gpu_streams_checked(context)
        {
            ssd_kv.latch_gpu_fault(&sync_err);
        }
        let is_capacity_or_cancel =
            crate::engine::scheduler::is_paged_allocation_blocked(&error.reason)
                || super::super::ssd_kv::SsdKvPool::is_slab_exhausted_error(error)
                || error.reason == "prefill cancelled"
                || error.reason.contains("prefill cancelled");
        let is_gpu_eval_or_sync_err = error.reason.starts_with("MLX eval failed")
            || error.reason.starts_with("MLX async_eval failed")
            || error.reason.starts_with("MLX synchronize failed")
            || error.reason.starts_with("Failed to copy array to ")
            || error.reason.contains("MTLCommandBuffer");
        if !is_capacity_or_cancel && is_gpu_eval_or_sync_err {
            ssd_kv.latch_gpu_fault(error);
        }
        ssd_kv.discard_pending_gpu_writes();
    }

    fn prefill_chunk_ahead_with_views(
        &mut self,
        tokens: &[u32],
        next: &[u32],
        embeddings: Option<&MxArray>,
        project_logits: bool,
        keep_hidden_views: bool,
    ) -> Result<MxArray> {
        if cfg!(target_os = "macos") {
            self.weights.check_forward_headroom()?;
        }
        self.rotary_tables.get_mut().clear();
        *self.rotary_cos_sin_cache.borrow_mut() = None;
        *self.sparse_qsa_meta_cache.borrow_mut() = None;
        let started = std::time::Instant::now();
        let result = self.count_prefill(|decoder| {
            decoder.prefill_group_with_device_routes(
                &[tokens],
                next,
                embeddings,
                project_logits,
                keep_hidden_views,
            )
        });
        self.rotary_tables.get_mut().clear();
        *self.rotary_cos_sin_cache.borrow_mut() = None;
        *self.sparse_qsa_meta_cache.borrow_mut() = None;
        if let Err(ref error) = result {
            self.clear_prefill_ckpt();
            self.next_chunk_ple = None;
            if !crate::engine::scheduler::is_paged_allocation_blocked(&error.reason) {
                if let Some(adapter) = &mut self.paged {
                    super::super::paged::drain_paged_writes_before_release(adapter);
                } else {
                    self.drain_ssd_kv_on_prefill_error(
                        error,
                        "qwen4::decoder::prefill::error_drain",
                    );
                }
                self.reset();
            }
        } else {
            self.observe_pass(tokens.len(), started.elapsed());
        }
        result
    }

    pub(super) fn prefill_chunk_inner(
        &mut self,
        tokens: &[u32],
        next: &[u32],
        embeddings: Option<&MxArray>,
        project_logits: bool,
    ) -> Result<MxArray> {
        self.prefill_group_inner(&[tokens], next, embeddings, project_logits, true)
    }

    /// The windows of `tokens` a group runs and the tail that runs after it:
    /// slices of the admitted window, except a final one shorter than both
    /// the slice and 256 rows, which fails the tentative gate and would drain
    /// the GPU inside every sweep.
    pub fn group_windows<'t>(&self, tokens: &'t [u32]) -> (Vec<&'t [u32]>, &'t [u32]) {
        let slice = self.prefill_slice_size().max(1);
        let mut windows: Vec<&[u32]> = tokens.chunks(slice).collect();
        let tail = match windows.last() {
            Some(last) if last.len() < slice && last.len() < 256 => {
                let tail = *last;
                windows.pop();
                tail
            }
            _ => &tokens[tokens.len()..],
        };
        (windows, tail)
    }

    /// How the layer-major groups of a prompt of `suffix` new tokens after
    /// `start` rows are bounded; `None` runs it one window at a time.
    /// During a direct fill every window is a tentative-eligible slice and
    /// the residual streams fit beside the direct turn floor (live host):
    /// one group. On a store whose slots can miss, the most windows (up to
    /// [`PARTIAL_GROUP_WINDOWS`]) whose group scratch fits beside one pass's
    /// scratch at the prompt's last row inside the transient the memory plan
    /// priced; no live host read.
    pub fn group_limit(&self, start: usize, suffix: usize) -> Option<GroupLimit> {
        let slice = self.prefill_slice_size().max(1);
        let windows = suffix / slice + usize::from(suffix % slice >= 256);
        if windows < 2 || self.verification.is_some() || self.ssd_kv.is_some() {
            return None;
        }
        #[cfg(any(test, feature = "test-hooks"))]
        if let Some(pin) = self.group_pin {
            return pin.then_some(GroupLimit::Whole);
        }
        if self.weights.direct_fill_pass() {
            if slice < 256 {
                return None;
            }
            let host = super::super::memory::host_memory().ok()?;
            let need = 22_400 * suffix as u64
                + super::super::memory::prefill_scratch(
                    &self.config,
                    slice.max(super::super::MAX_PREFILL_CHUNK),
                    self.context_window,
                )
                + super::super::memory::DIRECT_TURN_FLOOR;
            let headroom = if super::super::memory::ignores_other_apps_host_memory() {
                host.physical
                    .saturating_sub(super::super::memory::DIRECT_MARGIN)
                    .saturating_sub(super::super::memory::self_active_and_pool_bytes())
            } else {
                host.available()
            };
            return (need <= headroom).then_some(GroupLimit::Whole);
        }
        if !self.weights.slot_store() {
            return None;
        }
        let planned = self.planned_scratch?;
        let pass = super::super::memory::prefill_scratch(&self.config, slice, start + suffix);
        (2..=windows.min(PARTIAL_GROUP_WINDOWS))
            .rev()
            .find(|&k| {
                pass.saturating_add(super::super::memory::group_scratch(&self.config, k, slice))
                    <= planned
            })
            .map(GroupLimit::Windows)
    }

    /// Pre-reserve flat BF16 KV and QSA indexer key buffers ONCE per prompt
    /// across all full-attention layers so multi-chunk prefills never trigger
    /// repeated KV reallocation + `concatenate` copies mid-prompt.
    fn pre_reserve_flat_kv_for_prefill(&mut self, prompt_len: usize) -> Result<()> {
        self.pre_reserve_flat_kv_for_prefill_with_extra(prompt_len, 128, true)
    }

    fn pre_reserve_flat_kv_for_prefill_with_extra(
        &mut self,
        prompt_len: usize,
        extra: usize,
        reserve_index: bool,
    ) -> Result<()> {
        if !super::super::cuda_qwen4_fast_enabled()
            || self.has_kv_pool()
            || !self.weights.embedding_is_bf16()
            || prompt_len < 64
        {
            return Ok(());
        }
        let kv_heads = self.config.num_key_value_heads as i64;
        let head_dim = self.config.head_dim as i64;
        let idx_dim = self.config.indexer_head_dim as i64;
        let ratio = self.config.indexer_compress_ratio.max(1);
        let add_tokens = prompt_len.saturating_add(extra);
        let mut grown: Vec<MxArray> = Vec::new();
        for (layer, cache) in self.caches.iter_mut().enumerate() {
            if self.config.linear(layer) {
                continue;
            }
            let old_kv_cap = match &cache.keys {
                Some(k) => k.shape_at(2)? as usize,
                None => 0,
            };
            let (_, k_buf, v_buf) =
                cache.ensure_flat_kv_capacity(kv_heads, head_dim, add_tokens, DType::BFloat16)?;
            if k_buf.shape_at(2)? as usize > old_kv_cap {
                grown.push(k_buf);
                grown.push(v_buf);
            }
            if reserve_index {
                let add_blocks = (cache.index_tail.len() + add_tokens) / ratio + 1;
                if let Some(idx_buf) =
                    cache.ensure_flat_index_capacity(idx_dim, add_blocks, DType::BFloat16)?
                {
                    grown.push(idx_buf);
                }
            }
        }
        if !grown.is_empty() {
            let refs: Vec<&MxArray> = grown.iter().collect();
            self.submit_state(&refs, "qwen4::prefill::reserve_flat_kv")?;
        }
        Ok(())
    }

    /// Choose the next prefill chunk length, balancing the final two chunks on
    /// flat CUDA direct prefill so a prompt never streams 48L of routed experts
    /// for a tiny tail chunk (e.g. `remaining < cap + cap/3` splits evenly).
    fn next_prefill_chunk_len(remaining: usize, window: usize, balance_tail: bool) -> usize {
        if balance_tail && window >= 512 && remaining > window && remaining < window + window / 3 {
            remaining.div_ceil(2)
        } else {
            remaining.min(window)
        }
    }

    /// RAII guard that disables MLX CUDA Graph capture during multi-token
    /// prefill passes (`M > 1`) so prefill avoids graph-capture/update stalls
    /// while preserving CUDA Graph capture for decode (`M == 1`) and
    /// verification passes.
    fn cuda_prefill_graphs_guard(active: bool) -> CudaGraphsGuard {
        CudaGraphsGuard::disable_if(active && super::super::cuda_qwen4_fast_enabled())
    }

    fn hidden_taps_keep(&self) -> Option<usize> {
        self.hidden_taps
            .as_ref()
            .and_then(hidden_taps::HiddenTaps::keep)
    }

    fn hidden_taps_skip_before_row(&self) -> Option<usize> {
        self.hidden_taps
            .as_ref()
            .and_then(hidden_taps::HiddenTaps::skip_before_row)
    }

    /// Poll background `DirectFill` completion and, once all direct identity
    /// slots and prefill device slots are ready across `0..layers`, drain any
    /// retained slot readers so layer-grouped SSD KV prefill can engage
    /// `DeviceRouteMode::DirectIdentity`.
    fn try_enable_layer_prefill_direct_identity(&mut self, layers: usize) -> Result<bool> {
        if !self.weights.refresh_direct_fill_ready() {
            return Ok(false);
        }
        if !(self.weights.direct_identity_ready(layers)
            && self.weights.prefill_device_slots_ready(layers))
        {
            return Ok(false);
        }
        self.weights.complete_device_readers()?;
        Ok(true)
    }

    /// A whole prompt: layer-major groups (the last with the tail) when
    /// [`Decoder::group_limit`] allows them, else one window at a time with
    /// the next window's rows requested while this one runs. The admitted
    /// window is read before every pass.
    pub fn prefill_prompt(&mut self, tokens: &[u32]) -> Result<MxArray> {
        let _cuda_graphs_guard = Self::cuda_prefill_graphs_guard(tokens.len() > 1);
        self.pre_reserve_flat_kv_for_prefill(tokens.len())?;
        let prev_capture = self.set_capture_chunk_hidden(ChunkHiddenCapture::Off);
        let prev_skip = self.hidden_taps_skip_before_row();
        let applied_auto_skip = if prev_skip.is_none()
            && let Some(keep) = self.hidden_taps_keep()
        {
            let cutoff = self
                .history
                .len()
                .saturating_add(tokens.len())
                .saturating_sub(keep);
            self.set_hidden_taps_skip_before_row(Some(cutoff));
            true
        } else {
            false
        };
        let result = (|| -> Result<MxArray> {
            if let Some(logits) = self.try_prefill_ssd_kv_layer_grouped(tokens, true)? {
                return Ok(logits);
            }
            if let Some(limit) = self.group_limit(self.history.len(), tokens.len()) {
                let (windows, tail) = self.group_windows(tokens);
                let groups: Vec<_> = windows.chunks(limit.per_group()).collect();
                let mut logits = None;
                for (k, group) in groups.iter().enumerate() {
                    let last = k + 1 == groups.len();
                    let tail = if last { tail } else { &[] };
                    logits = Some(self.prefill_group(group, tail, last, false)?.0);
                }
                return logits.ok_or_else(|| Error::from_reason("Empty qwen4_exp prefill"));
            }
            let balance_tail = crate::accelerator::cuda_ops_available()
                && self.weights.plan.direct
                && !self.in_mtp()
                && super::super::cuda_qwen4_fast_enabled();
            let mut logits = None;
            let mut start = 0;
            while start < tokens.len() {
                let window = self.prefill_pass_window();
                let take = Self::next_prefill_chunk_len(tokens.len() - start, window, balance_tail);
                let end = start + take;
                let next_take =
                    Self::next_prefill_chunk_len(tokens.len() - end, window, balance_tail);
                let next_end = end + next_take;
                let is_last = end == tokens.len();
                logits = Some(self.prefill_chunk_ahead_with_views(
                    &tokens[start..end],
                    &tokens[end..next_end],
                    None,
                    is_last,
                    is_last,
                )?);
                start = end;
            }
            logits.ok_or_else(|| Error::from_reason("Empty qwen4_exp prefill"))
        })();
        if applied_auto_skip {
            self.set_hidden_taps_skip_before_row(prev_skip);
        }
        self.set_capture_chunk_hidden(prev_capture);
        result
    }

    /// One layer-major group over `windows`, then `tail` as its own pass on
    /// the group's final state. Returns the logits of the last row and, when
    /// `views` is set, one hidden view per token of every window (what the
    /// MTP observer takes per window); `last_chunk_hidden` holds the last
    /// pass's views as after any pass. An error resets the decoder.
    pub fn prefill_group(
        &mut self,
        windows: &[&[u32]],
        tail: &[u32],
        project_logits: bool,
        views: bool,
    ) -> Result<(MxArray, Vec<Vec<MxArray>>)> {
        if windows.is_empty() {
            return Err(Error::from_reason("Qwen4 prefill group has no windows"));
        }
        if cfg!(target_os = "macos") {
            self.weights.check_forward_headroom()?;
        }
        let rows: Vec<usize> = windows.iter().map(|w| w.len()).collect();
        let total: usize = rows.iter().sum();
        self.rotary_tables.get_mut().clear();
        *self.rotary_cos_sin_cache.borrow_mut() = None;
        *self.sparse_qsa_meta_cache.borrow_mut() = None;
        self.rotary_tables.get_mut().reserve(windows.len());
        if windows.len() > 1 {
            // Writes a failed turn left lazy would otherwise ride on this
            // group's first gather of the same layer.
            if let Some(adapter) = &mut self.paged {
                adapter
                    .eval_pending_pool_writes()
                    .map_err(Error::from_reason)?;
            }
            if let Some(ssd_kv) = &mut self.ssd_kv {
                ssd_kv.eval_pending_gpu_writes()?;
            }
        }
        let started = std::time::Instant::now();
        let group_project = project_logits && tail.is_empty();
        let result = self.count_prefill(|decoder| {
            decoder.prefill_group_with_device_routes(
                windows,
                tail,
                None,
                group_project,
                views || group_project,
            )
        });
        self.rotary_tables.get_mut().clear();
        *self.rotary_cos_sin_cache.borrow_mut() = None;
        *self.sparse_qsa_meta_cache.borrow_mut() = None;
        let logits = match result {
            Ok(logits) => logits,
            Err(error) => {
                self.clear_prefill_ckpt();
                self.next_chunk_ple = None;
                self.group_streams.clear();
                if !crate::engine::scheduler::is_paged_allocation_blocked(&error.reason) {
                    if let Some(adapter) = &mut self.paged {
                        super::super::paged::drain_paged_writes_before_release(adapter);
                    } else {
                        self.drain_ssd_kv_on_prefill_error(
                            &error,
                            "qwen4::decoder::prefill_group::error_drain",
                        );
                    }
                    self.reset();
                }
                return Err(error);
            }
        };
        self.note("qwen4::group::end");
        if windows.len() > 1 {
            let live = &self.weights.live;
            live.group_passes.fetch_add(1, Ordering::Relaxed);
            live.group_windows
                .fetch_add(windows.len() as u64, Ordering::Relaxed);
        }
        let streams = std::mem::take(&mut self.group_streams);
        let views = if views && windows.len() > 1 {
            streams
                .iter()
                .zip(&rows)
                .map(|(stream, &n)| {
                    (0..n)
                        .map(|j| stream.slice_axis(1, j as i64, j as i64 + 1))
                        .collect::<Result<Vec<_>>>()
                })
                .collect::<Result<Vec<_>>>()?
        } else if views {
            vec![self.last_chunk_hidden.clone()]
        } else {
            Vec::new()
        };
        let elapsed = started.elapsed();
        if windows.len() > 1 {
            for &n in &rows {
                self.observe_pass(n, elapsed.mul_f64(n as f64 / total as f64));
            }
        } else {
            self.observe_pass(total, elapsed);
        }
        if tail.is_empty() {
            return Ok((logits, views));
        }
        self.note("qwen4::tail::start");
        let logits = self.prefill_chunk_ahead(tail, &[], None, project_logits)?;
        Ok((logits, views))
    }

    /// Slot misses, fill read bytes and fill microseconds since load, for a
    /// pass's debug line.
    fn fill_records(&self) -> [u64; 3] {
        let live = &self.weights.live;
        [
            live.slot_misses.load(Ordering::Relaxed),
            live.fill_read_bytes.load(Ordering::Relaxed),
            live.fill_micros.load(Ordering::Relaxed),
        ]
    }

    /// Runs one prefill pass and adds what it moved of the fill, miss, read
    /// and replay counters to their prefill shares. Also marks a prefill active
    /// on [`Store`] so the background safetensors PLE pre-warmer yields and
    /// avoids cold-start I/O contention.
    fn count_prefill<T>(&mut self, pass: impl FnOnce(&mut Self) -> T) -> T {
        let _ple_warm_pause = self.weights.enter_active_prefill();
        let read = |live: &super::super::live::Live| {
            live.prefill_shares()
                .map(|(total, _)| total.load(Ordering::Relaxed))
        };
        let before = read(&self.weights.live);
        let out = pass(self);
        let live = &self.weights.live;
        for ((_, share), (after, before)) in live
            .prefill_shares()
            .into_iter()
            .zip(read(live).into_iter().zip(before))
        {
            share.fetch_add(after.saturating_sub(before), Ordering::Relaxed);
        }
        out
    }

    /// Window `w` of a group starts a layer: `history` is the prompt before
    /// it and the page cursor its base, as at the start of its own pass.
    fn set_cursor(&mut self, base: usize, windows: &[&[u32]], w: usize) {
        self.history.truncate(base);
        for window in &windows[..w] {
            self.history.extend_from_slice(window);
        }
        self.paged_chunk_start = self.history.len();
    }

    /// A group starts: every window's embedding rows, then every window's
    /// PLE rows, then the tail's, three requests in that order so sweep 0
    /// never queues behind sweep 1's rows and the tail's behind neither.
    fn prefetch_group_rows(&mut self, windows: &[&[u32]], tail: &[u32]) -> Result<()> {
        let embedding = self.embed_key();
        let embed_rows: Vec<usize> = windows
            .iter()
            .flat_map(|w| w.iter().map(|&t| t as usize))
            .collect();
        self.weights.prefetch_table_rows(&embedding, &embed_rows)?;
        let need = self.config.ngram_size.saturating_sub(1);
        let mut history = ple::HistoryTail::from_slice(&self.history, need);
        if self.gguf() {
            if self.weights.can_direct_inline(ple::GGUF_PLE_KEY) {
                if !tail.is_empty() {
                    let tail_embed: Vec<usize> = tail.iter().map(|&t| t as usize).collect();
                    self.weights.prefetch_table_rows(&embedding, &tail_embed)?;
                }
                return self.prefetch_ple_rows_grouped(windows, tail);
            }
            for window in windows {
                self.prefetch_ple_rows_after_tail(history.as_slice(), window)?;
                history = ple::HistoryTail::from_concat(history.as_slice(), window, need);
            }
            if tail.is_empty() {
                return Ok(());
            }
            let tail_embed: Vec<usize> = tail.iter().map(|&t| t as usize).collect();
            self.weights.prefetch_table_rows(&embedding, &tail_embed)?;
            return self.prefetch_ple_rows_after_tail(history.as_slice(), tail);
        }
        let mut keys = Vec::new();
        for window in windows {
            keys.extend(self.ple_row_keys_after(history.as_slice(), window)?);
            history = ple::HistoryTail::from_concat(history.as_slice(), window, need);
        }
        self.weights.prefetch_rows(&keys)?;
        if tail.is_empty() {
            return Ok(());
        }
        let mut keys: Vec<_> = tail
            .iter()
            .map(|&t| (embedding.as_ref().to_owned(), t as usize))
            .collect();
        keys.extend(self.ple_row_keys_after(history.as_slice(), tail)?);
        self.weights.prefetch_rows(&keys)
    }

    /// Layer `i` of a window of `rows` tokens at `first` is done: a full
    /// attention layer's keys and values go to the pool, lazily, and are
    /// evaluated where a plain pass evaluates them.
    fn write_window_kv(
        &mut self,
        i: usize,
        cache: &mut LayerCache,
        rows: usize,
        first: usize,
        pass: GroupPass,
    ) -> Result<()> {
        let GroupPass {
            base: floor,
            async_window,
            submit_span,
            defer_final,
            metal_paced: _,
        } = pass;
        if self.config.linear(i) {
            return Ok(());
        }
        if let Some(ssd_kv) = &mut self.ssd_kv {
            if !std::mem::take(&mut cache.paged_kv_prewritten) {
                return Err(Error::from_reason(
                    "Qwen4 SSD KV prefill missed fused write-before-attention",
                ));
            }
            let layers = self.config.num_hidden_layers;
            if self.verification.is_none()
                && ((rows > 1 && !async_window)
                    || (i + 1).is_multiple_of(submit_span)
                    || i + 1 == layers)
                && !(defer_final && i + 1 == layers)
            {
                if crate::engine::persistence::compiled_forward_backend_available() {
                    let pending = ssd_kv.pending_gpu_write_arrays();
                    if !pending.is_empty() {
                        let refs: Vec<&MxArray> = pending.iter().collect();
                        if let Err(err) = MxArray::flush_graph_barrier_with_context(
                            &refs,
                            "ssd_kv_async_pool_writes",
                        ) {
                            ssd_kv.latch_gpu_fault(&err);
                            return Err(err);
                        }
                    }
                    ssd_kv.mark_pending_gpu_writes_submitted();
                } else if super::super::cuda_qwen4_fast_enabled() {
                    let pending = ssd_kv.pending_gpu_write_arrays();
                    if !pending.is_empty() {
                        let refs: Vec<&MxArray> = pending.iter().collect();
                        MxArray::async_eval_arrays_with_context(&refs, "ssd_kv_async_pool_writes")?;
                    }
                    ssd_kv.mark_pending_gpu_writes_submitted();
                } else {
                    ssd_kv.eval_pending_gpu_writes()?;
                }
            }
            return Ok(());
        }
        let cuda_deferred = self.cuda_deferred_state();
        let Some(adapter) = &mut self.paged else {
            return Ok(());
        };
        let layer = (0..i).filter(|&l| !self.config.linear(l)).count() as u32;
        let already_written_cuda = cache.keys.is_none()
            && cache.values.is_none()
            && super::super::cuda_qwen4_fast_enabled()
            && matches!(
                self.config.kv_format,
                crate::transformer::KvFormat::Bf16 | crate::transformer::KvFormat::Nvfp4
            );
        if !std::mem::take(&mut cache.paged_kv_prewritten) && !already_written_cuda {
            let shape = [
                rows as i64,
                self.config.num_key_value_heads as i64,
                self.config.head_dim as i64,
            ];
            let k = cache
                .keys
                .take()
                .ok_or_else(|| Error::from_reason("Qwen4 prefill produced no attention keys"))?
                .transpose(Some(&[0, 2, 1, 3]))?
                .reshape(&shape)?;
            let v = cache
                .values
                .take()
                .ok_or_else(|| Error::from_reason("Qwen4 prefill produced no attention values"))?
                .transpose(Some(&[0, 2, 1, 3]))?
                .reshape(&shape)?;
            super::super::paged::write_rows(adapter, layer, &k, &v, first as u32, floor as u32)?;
        }
        let layers = self.config.num_hidden_layers;
        if self.verification.is_none()
            && !cuda_deferred
            && ((rows > 1 && !async_window)
                || (i + 1).is_multiple_of(submit_span)
                || i + 1 == layers)
            && !(defer_final && i + 1 == layers)
        {
            if crate::engine::persistence::compiled_forward_backend_available() {
                adapter
                    .async_eval_pending_pool_writes()
                    .map_err(Error::from_reason)?;
            } else if super::super::cuda_qwen4_fast_enabled() {
                let pending = adapter.pending_pool_write_arrays_for_eval();
                if !pending.is_empty() {
                    let refs: Vec<&MxArray> = pending.iter().collect();
                    MxArray::async_eval_arrays_with_context(&refs, "paged_kv_async_pool_writes")?;
                }
                adapter.mark_pending_pool_writes_submitted();
            } else {
                adapter
                    .eval_pending_pool_writes()
                    .map_err(Error::from_reason)?;
            }
        }
        Ok(())
    }

    /// Layer `i` of a carried-window pass over `windows`, each window of a
    /// group at its own cursor; `streams` holds each window's residual
    /// stream (window 0's from the start, the others' from layer 0 on).
    /// Under a union lease every window's attention, K/V write, hyper mix
    /// and routes run first, then the routed experts of all windows over one
    /// lease plan, then each window's shared expert and injection.
    #[allow(clippy::too_many_arguments)]
    fn group_layer(
        &mut self,
        i: usize,
        cache: &mut LayerCache,
        windows: &[&[u32]],
        streams: &mut Vec<MxArray>,
        prefill_normed: &mut Option<hyper::CarriedHc>,
        pass: GroupPass,
        mut pending_ple: Option<&mut ple::PendingPleBatch>,
    ) -> Result<()> {
        let group = windows.len() > 1;
        let union = self.union_lease(windows, i)?;
        let carry_next_norm = !group
            && !union
            && (super::super::cuda_qwen4_fast_enabled()
                || (self.gguf()
                    && crate::engine::persistence::compiled_forward_backend_available()));
        let mut routed = Vec::new();
        let mut inputs = Vec::new();
        let mut mix_taps = if self.needs_next_mix_tap(i) {
            Vec::with_capacity(windows.len())
        } else {
            Vec::new()
        };
        for (w, tokens_w) in windows.iter().enumerate() {
            if group {
                if w > 0 {
                    self.check_cancelled()?;
                }
                self.set_cursor(pass.base, windows, w);
            }
            let input = if i == 0 && w > 0 {
                let embedding_key = self.embed_key();
                let rows: Vec<usize> = tokens_w.iter().map(|&t| t as usize).collect();
                let e = self.weights.lookup_rows(&embedding_key, &rows)?.reshape(&[
                    1,
                    tokens_w.len() as i64,
                    self.config.hidden_size as i64,
                ])?;
                let stream = MxArray::tile(&e, &[1, 1, self.config.hc_count as i32])?;
                streams.push(stream.clone());
                stream
            } else {
                streams[w].clone()
            };
            let carried_in = if carry_next_norm {
                prefill_normed.take()
            } else {
                None
            };
            let (stream, carried_mlp, mixed_tap) = self.attention_matrix_for_mlp_with_norm(
                &input,
                tokens_w,
                i,
                cache,
                true,
                carried_in,
                if w == 0 {
                    pending_ple.as_deref_mut()
                } else {
                    None
                },
            )?;
            if let Some(mixed) = mixed_tap {
                mix_taps.push(mixed);
            }
            if !union {
                let ple_ready = match pending_ple.as_deref() {
                    Some(batch) if batch.has_layer(i + 1) => !batch.has_unfinished_for_layer(i + 1),
                    _ => self.weights.pinned_ple_bytes() > 0,
                };
                let (next_stream, next_norm) = self.mlp_matrix_for_attention_next(
                    &stream,
                    i,
                    carried_mlp,
                    carry_next_norm,
                    pass.metal_paced,
                    ple_ready,
                )?;
                streams[w] = next_stream;
                if carry_next_norm {
                    *prefill_normed = next_norm;
                }
            } else {
                let first = self.paged_chunk_start;
                self.write_window_kv(i, cache, tokens_w.len(), first, pass)?;
                let (mixed, gate) = self.mlp_mix(&stream, i, carried_mlp)?;
                let (selected, scores) = self.route_window(&mixed, i)?;
                let ids = selected.to_uint32()?.to_vec();
                routed.push((stream, gate, selected));
                inputs.push((mixed, ids, scores));
                continue;
            }
            let first = self.paged_chunk_start;
            self.write_window_kv(i, cache, tokens_w.len(), first, pass)?;
        }
        if !mix_taps.is_empty() {
            let concat_mix = if mix_taps.len() == 1 {
                mix_taps.remove(0)
            } else {
                MxArray::concatenate_many(mix_taps.iter().collect(), Some(1))?
            };
            self.tap_layer_mix(i, &concat_mix)?;
        }
        if !union {
            return Ok(());
        }
        *prefill_normed = None;
        let sums = match self.union_expert_rows(&inputs, i)? {
            Some(sums) => sums,
            None => {
                let mut sums = Vec::with_capacity(inputs.len());
                for ((mixed, _, scores), (_, _, selected)) in inputs.iter().zip(&routed) {
                    sums.push(self.expert_rows_for(mixed, selected, scores, i)?);
                }
                sums
            }
        };
        #[cfg(any(test, feature = "test-hooks"))]
        if let Some(held) = self.group_held.last_mut() {
            let arrays = streams
                .iter()
                .chain(
                    routed
                        .iter()
                        .flat_map(|(stream, gate, selected)| {
                            [Some(stream), gate.as_ref(), Some(selected)]
                        })
                        .flatten(),
                )
                .chain(inputs.iter().flat_map(|(mixed, _, scores)| [mixed, scores]))
                .chain(&sums);
            *held += arrays.map(|a| a.nbytes() as u64).sum::<u64>()
                + inputs
                    .iter()
                    .map(|(_, ids, _)| 4 * ids.len() as u64)
                    .sum::<u64>();
        }
        for (w, (((stream, gate, _), (mixed, _, _)), sum)) in
            routed.into_iter().zip(&inputs).zip(sums).enumerate()
        {
            let branch = self.with_shared_expert(mixed, &sum, i)?;
            let ple_ready = match pending_ple.as_deref() {
                Some(batch) if batch.has_layer(i + 1) => !batch.has_unfinished_for_layer(i + 1),
                _ => self.weights.pinned_ple_bytes() > 0,
            };
            streams[w] = self.mlp_inject(&stream, &branch, gate, i, ple_ready)?;
        }
        Ok(())
    }

    /// One pass over `windows`, `for layer { for window }`. A group of one
    /// window is the window-major pass; a group of more runs every window of
    /// a layer before the next layer, each window at its own cursor, so the
    /// GDN, PLE, indexer and page state flows from (layer, w) to
    /// (layer, w + 1) as a window-major run carries it between passes.
    pub(super) fn prefill_group_inner(
        &mut self,
        windows: &[&[u32]],
        next: &[u32],
        embeddings: Option<&MxArray>,
        project_logits: bool,
        keep_hidden_views: bool,
    ) -> Result<MxArray> {
        if self.verification.is_none() {
            if self
                .ssd_kv
                .as_ref()
                .is_some_and(|pool| pool.active_seq_count() > 1)
            {
                self.abort_ssd_kv_prefetch();
                self.clear_ssd_kv_prefetch_for_seq(self.active_ssd_seq_id());
            } else {
                self.clear_ssd_kv_prefetch_history();
            }
        }
        if let [[token]] = windows
            && self.verification.is_none()
        {
            return self.decode_token(*token, next, embeddings, true, project_logits);
        }
        if self.verification.is_none() {
            self.settle_cuda_pending_gdn()?;
            self.settle_metal_pending_gdn()?;
        }
        let base = self.history.len();
        let started = std::time::Instant::now();
        let total: usize = windows.iter().map(|w| w.len()).sum();
        let _cuda_graphs_guard =
            Self::cuda_prefill_graphs_guard(self.verification.is_none() && total > 1);
        let rows = (self.weights.lookup.prefetched(), self.weights.lookup.late());
        let fills = self.fill_records();
        let group = windows.len() > 1;
        let tokens = *windows
            .first()
            .ok_or_else(|| Error::from_reason("Qwen4 prefill group has no windows"))?;
        let layers = self.config.num_hidden_layers;
        let submit_span = self.decode_submit_span();
        let async_window = (self.device_routes.is_direct_identity()
            || windows.iter().all(|w| w.len() > 8))
            && self.async_device_prefill();
        let defer_final = self.deferred_forward_completion();
        let max_chunk = self
            .prefill_slice_size()
            .max(super::super::memory::planned_prefill_chunk(&self.config))
            .max(super::super::MAX_PREFILL_CHUNK);
        if windows.iter().any(|w| w.is_empty() || w.len() > max_chunk)
            || base + total > self.context_window
            || windows
                .iter()
                .flat_map(|w| w.iter())
                .any(|&t| t as usize >= self.config.vocab_size)
        {
            return Err(Error::from_reason(
                "Qwen4 prefill chunk exceeds token/context budget",
            ));
        }
        if let Some(e) = embeddings {
            if group {
                return Err(Error::from_reason(
                    "Qwen4 prefill group takes no media embeddings",
                ));
            }
            if *e.shape()? != [1, tokens.len() as i64, self.config.hidden_size as i64] {
                return Err(Error::from_reason("Qwen4 media embedding shape mismatch"));
            }
        }
        self.paged_chunk_start = base;
        if let Some(adapter) = &mut self.paged {
            if adapter.request_tokens() != self.history {
                return Err(Error::from_reason(
                    "Qwen4 paged/recurrent frontier mismatch",
                ));
            }
            if group {
                adapter
                    .record_tokens(&windows.concat())
                    .map_err(Error::from_reason)?;
            } else {
                adapter.record_tokens(tokens).map_err(Error::from_reason)?;
            }
        } else if self.ssd_kv.is_some() {
            let seq_id = self.active_ssd_seq_id();
            let ssd_kv = self
                .ssd_kv
                .as_mut()
                .ok_or_else(|| Error::from_reason("Qwen4 SSD KV pool missing"))?;
            if seq_id == super::super::ssd_kv::PRIMARY_SEQ_ID && !ssd_kv.has_seq(seq_id) {
                if !self.history.is_empty() {
                    return Err(Error::from_reason(
                        "Qwen4 SSD KV/recurrent frontier mismatch",
                    ));
                }
                if group {
                    ssd_kv.record_tokens(&windows.concat())?;
                } else {
                    ssd_kv.record_tokens(tokens)?;
                }
            } else {
                if ssd_kv.seq_tokens(seq_id) != Some(self.history.as_slice()) {
                    return Err(Error::from_reason(
                        "Qwen4 SSD KV/recurrent frontier mismatch",
                    ));
                }
                if group {
                    ssd_kv.record_seq_tokens(seq_id, &windows.concat())?;
                } else {
                    ssd_kv.record_seq_tokens(seq_id, tokens)?;
                }
            }
        }
        let carry = tokens.len() > 1 && self.verification.is_none();
        if group && !carry {
            return Err(Error::from_reason(
                "Qwen4 prefill group needs the carried window path",
            ));
        }
        let can_async_ple = !group
            && carry
            && !self.in_mtp()
            && ((self.gguf() && self.weights.can_direct_inline(ple::GGUF_PLE_KEY))
                || (!self.gguf() && self.can_async_safe_ple()));
        let embedding_key = self.embed_key();
        let token_rows: Vec<usize> = if embeddings.is_none() && (tokens.len() > 1 || can_async_ple)
        {
            tokens.iter().map(|&t| t as usize).collect()
        } else {
            Vec::new()
        };
        if group {
            self.prefetch_group_rows(windows, next)?;
        } else if !can_async_ple {
            // Prefetch ONLY the current chunk before Layer 0 so GPU starts
            // Layer 0 immediately; `next` is dispatched right after the last
            // PLE layer consumes this chunk's PLE rows so its hashing/dedup
            // and SSD `pread` run in parallel with GPU layers 2..47.
            self.prefetch_current_window_rows(tokens, embeddings.is_none())?;
        } else if embeddings.is_none() {
            // Keep token-embedding prefetch active for split-shard nonresident
            // `token_embd` (no-op when GPU-resident) while skipping ONLY the
            // duplicate current-window PLE PrefetchJob (urgent `begin_async_ple_prefill`
            // arms Layer 1's PLE decode directly right after `lookup_rows`).
            self.weights
                .prefetch_table_rows(&embedding_key, &token_rows)?;
        }
        let mut hidden = Vec::with_capacity(if carry { 0 } else { tokens.len() });
        let hc = self.config.hc_count as i32;
        let window_embedding = if embeddings.is_none() && tokens.len() > 1 {
            Some(
                self.weights
                    .lookup_rows(&embedding_key, &token_rows)?
                    .reshape(&[1, tokens.len() as i64, self.config.hidden_size as i64])?,
            )
        } else {
            None
        };
        // One residual stream per window; the other windows' streams start
        // at their layer-0 step, from the rows the fetcher holds by then.
        let mut streams: Vec<MxArray> = Vec::with_capacity(windows.len());
        let mut window: Option<MxArray> = None;
        if carry {
            let embeddings = embeddings.or(window_embedding.as_ref()).ok_or_else(|| {
                Error::from_reason("Qwen4 prefill window is missing its token embeddings")
            })?;
            streams.push(MxArray::tile(embeddings, &[1, 1, hc])?);
        } else if self.verification.is_some()
            && let Some(e) = embeddings.or(window_embedding.as_ref())
        {
            window = Some(MxArray::tile(e, &[1, 1, hc])?);
        } else {
            for (j, &token) in tokens.iter().enumerate() {
                self.check_cancelled()?;
                let row = match embeddings.or(window_embedding.as_ref()) {
                    Some(e) => e.slice_axis(1, j as i64, j as i64 + 1)?,
                    None => self.embed_token(token)?,
                };
                hidden.push(MxArray::tile(&row, &[1, 1, hc])?);
            }
            if self.verification.is_some() {
                window = if hidden.len() == 1 {
                    hidden.pop()
                } else {
                    Some(MxArray::concatenate_many(hidden.iter().collect(), Some(1))?)
                };
                hidden.clear();
            }
        }
        let deferred_verify = self.cuda_verify_gdn_tape.is_some();
        if self.verification.is_some() && !deferred_verify {
            self.verification = Some(
                (0..tokens.len())
                    .map(|j| DecoderState {
                        caches: (0..self.config.num_hidden_layers)
                            .map(|_| LayerCache::default())
                            .collect(),
                        history: self
                            .history
                            .iter()
                            .chain(tokens[..=j].iter())
                            .copied()
                            .collect(),
                        positions: self.positions.clone(),
                        rope_delta: self.rope_delta,
                        media_digests: self.media_digests.clone(),
                        media_prompt_len: self.media_prompt_len,
                        last_chunk_hidden: Vec::new(),
                        cancelled: self.cancelled.clone(),
                        route_guard: self.route_guard.clone(),
                        metal_pending_gdn: vec![None; self.config.num_hidden_layers],
                        cuda_pending_gdn: vec![None; self.config.num_hidden_layers],
                    })
                    .collect(),
            );
        }
        if self.verification.is_some() {
            self.begin_taps();
        } else {
            self.begin_taps_for_range(base, base + total);
        }
        let mut prefill_normed: Option<hyper::CarriedHc> = None;
        let mut verify_normed: Option<MxArray> = None;
        let prefetch_next_after = self
            .config
            .ple_layer_ids
            .iter()
            .filter_map(|&l| l.checked_sub(1))
            .max()
            .unwrap_or(0)
            .min(layers.saturating_sub(1));
        let mut pending_ple: Option<ple::PendingPleBatch> = None;
        if self.verification.is_some() {
            self.begin_ssd_kv_prefetch_pass(base, tokens.len())?;
        }
        let layer_loop_res: Result<()> = (|| {
            for i in 0..layers {
                self.check_cancelled()?;
                if can_async_ple
                    && self.ple_meta_for(i + 1).is_some()
                    && let Some(batch) = self.take_or_begin_async_ple_prefill(&[i + 1], tokens)?
                {
                    match pending_ple.as_mut() {
                        Some(existing) => existing.extend(batch),
                        None => pending_ple = Some(batch),
                    }
                }
                let mut cache = std::mem::take(&mut self.caches[i]);
                if carry {
                    let pass = GroupPass {
                        base,
                        async_window,
                        submit_span,
                        defer_final,
                        metal_paced: false,
                    };
                    self.group_layer(
                        i,
                        &mut cache,
                        windows,
                        &mut streams,
                        &mut prefill_normed,
                        pass,
                        pending_ple.as_mut(),
                    )?;
                    if pending_ple
                        .as_ref()
                        .is_some_and(ple::PendingPleBatch::is_empty)
                    {
                        pending_ple = None;
                    }
                    #[cfg(any(test, feature = "test-hooks"))]
                    if let Some(passes) = &mut self.pass_outputs {
                        passes.push((i, streams.clone()));
                    }
                    self.tap_layer(i, &streams)?;
                } else {
                    self.finish_ssd_kv_prefetch_for_layer(i)?;
                    let input = window
                        .take()
                        .ok_or_else(|| Error::from_reason("Qwen4 verification lost its window"))?;
                    let (stream, next_normed, saved) =
                        self.verify_layer(&input, tokens, i, &mut cache, verify_normed.as_ref())?;
                    self.clear_ssd_kv_layer_ready();
                    let lookahead_kick_due = self.ssd_kv_lookahead_kick_due(i);
                    let should_submit =
                        if self.ssd_kv_prefetch_pre_wait_submit_due(i) || lookahead_kick_due {
                            true
                        } else if deferred_verify {
                            // Submit Layer 0 right away so GPU overlaps with Layer 1 PLE
                            // reads, Layer 3 to keep GPU saturated while Layers 4..11
                            // build, then every 12 layers (5 async batches vs 48).
                            i == 0 || i == 3 || ((i + 1).is_multiple_of(12) && i + 1 < layers)
                        } else if self.weights.direct_identity_ready(layers)
                            && crate::engine::persistence::compiled_forward_backend_available()
                        {
                            // On Metal direct verify: submit right after Layer 0 so GPU
                            // overlaps with Layer 1 PLE + L1..L3, then after Layer 3 so
                            // L1..L3 hide L4..L23 build, then once at the midpoint
                            // (Layer 23) before the end-of-step merged barrier.
                            matches!(i, 0 | 3 | 23)
                        } else {
                            true
                        };
                    if should_submit {
                        if let Some(ref normed) = next_normed {
                            self.submit(&[&stream, normed], "qwen4::decoder::verify")?;
                        } else {
                            self.submit(&[&stream], "qwen4::decoder::verify")?;
                        }
                    }
                    if lookahead_kick_due {
                        self.kick_pending_ssd_kv_lookahead()?;
                    }
                    #[cfg(any(test, feature = "test-hooks"))]
                    if let Some(passes) = &mut self.pass_outputs {
                        passes.push((i, vec![stream.clone()]));
                    }
                    self.tap_layer(i, std::slice::from_ref(&stream))?;
                    window = Some(stream);
                    verify_normed = next_normed;
                    if let Some(row_caches) = &mut self.cuda_verify_row_caches {
                        for (caches_j, saved_j) in row_caches.iter_mut().zip(saved) {
                            caches_j[i] = saved_j;
                        }
                    } else if let Some(states) = &mut self.verification {
                        for (state, saved_j) in states.iter_mut().zip(saved) {
                            state.caches[i] = saved_j;
                        }
                    }
                }
                self.history.truncate(base);
                if group {
                    self.paged_chunk_start = base;
                }
                self.caches[i] = cache;
                if !group && !next.is_empty() && i == prefetch_next_after {
                    let mut ple_armed = false;
                    if can_async_ple {
                        match self.arm_next_chunk_ple(tokens, next) {
                            Ok(armed) => ple_armed = armed,
                            Err(err) => {
                                tracing::warn!(
                                    "Qwen4 speculative next-chunk PLE prefetch failed ({err}); continuing without prefetch"
                                );
                            }
                        }
                    }
                    if ple_armed {
                        if embeddings.is_none() {
                            self.prefetch_token_embd_rows(next)?;
                        }
                    } else {
                        self.prefetch_next_window_rows(tokens, next, embeddings.is_none())?;
                    }
                }
                if group {
                    #[cfg(any(test, feature = "test-hooks"))]
                    if let Some(mut hook) = self.after_sweep.take() {
                        hook(self, i);
                        self.after_sweep = Some(hook);
                    }
                }
            }
            Ok(())
        })();
        if let Err(err) = layer_loop_res {
            self.abort_ssd_kv_prefetch();
            return Err(err);
        }
        if self.verification.is_some() {
            self.finish_ssd_kv_prefetch_pass(false)?;
        }
        self.finish_taps(base)?;
        let last_tokens = windows[windows.len() - 1];
        let final_window = if carry {
            streams.last().cloned()
        } else {
            window
        };
        if self.verification.is_some() {
            self.cuda_verify_final_window = final_window.clone();
            self.cuda_verify_final_normed = verify_normed;
            if deferred_verify {
                let out = final_window
                    .ok_or_else(|| Error::from_reason("Qwen4 deferred verify lost its window"))?;
                self.history.extend_from_slice(tokens);
                return Ok(out);
            }
        }
        let capture_mode = if keep_hidden_views {
            self.capture_chunk_hidden
        } else {
            ChunkHiddenCapture::Off
        };
        let capture_views = capture_mode != ChunkHiddenCapture::Off;
        let logits = if !project_logits
            && self.verification.is_none()
            && (!capture_views || capture_mode == ChunkHiddenCapture::ContiguousWindow)
        {
            // Intermediate prefill chunk without per-row views or logits: skip
            // slicing thousands of token views and skip `output_hc`. When
            // `ContiguousWindow` is active (paged MTP tracking), keep the single
            // contiguous `[1, T, 4H]` window directly for `observe_mtp_window`.
            if let Some(window) = final_window {
                if capture_mode == ChunkHiddenCapture::ContiguousWindow {
                    self.last_chunk_hidden = vec![window.clone()];
                } else {
                    self.last_chunk_hidden.clear();
                }
                window
            } else {
                self.last_chunk_hidden.clear();
                hidden
                    .pop()
                    .ok_or_else(|| Error::from_reason("Qwen4 prefill produced no hidden rows"))?
            }
        } else {
            let last_hidden = if let Some(window) = final_window {
                if self.verification.is_some() || capture_mode == ChunkHiddenCapture::PerRow {
                    // Only public/verification frontier capture needs per-row views.
                    hidden = (0..last_tokens.len())
                        .map(|j| window.slice_axis(1, j as i64, j as i64 + 1))
                        .collect::<Result<Vec<_>>>()?;
                    if let Some(states) = &mut self.verification {
                        for (state, h) in states.iter_mut().zip(&hidden) {
                            state.last_chunk_hidden = vec![h.clone()];
                        }
                    }
                    let last = hidden
                        .last()
                        .ok_or_else(|| Error::from_reason("Qwen4 prefill produced no hidden rows"))?
                        .clone();
                    self.last_chunk_hidden = hidden;
                    last
                } else {
                    let n = last_tokens.len() as i64;
                    if n <= 0 {
                        return Err(Error::from_reason("Qwen4 prefill produced no hidden rows"));
                    }
                    if capture_mode == ChunkHiddenCapture::ContiguousWindow {
                        self.last_chunk_hidden = vec![window.clone()];
                    } else {
                        self.last_chunk_hidden.clear();
                    }
                    window.slice_axis(1, n - 1, n)?
                }
            } else {
                if let Some(states) = &mut self.verification {
                    for (state, h) in states.iter_mut().zip(&hidden) {
                        state.last_chunk_hidden = vec![h.clone()];
                    }
                }
                let last = hidden
                    .last()
                    .ok_or_else(|| Error::from_reason("Qwen4 prefill produced no hidden rows"))?
                    .clone();
                self.last_chunk_hidden = hidden;
                last
            };
            if self.verification.is_some() {
                self.history.extend_from_slice(tokens);
                return Ok(last_hidden);
            }
            let (mixed, _) =
                self.hyper(&last_hidden, "hyper_connection_mixer", "output_hc", false)?;
            if project_logits {
                self.linear(&mixed, "lm_head.weight", "output.weight")?
            } else {
                mixed
            }
        };
        if !defer_final {
            let pool_writes = if super::super::cuda_qwen4_fast_enabled() {
                self.paged
                    .as_ref()
                    .map(crate::transformer::paged_kv_cache_adapter::PagedKVCacheAdapter::pending_pool_write_arrays_for_eval)
                    .unwrap_or_default()
            } else {
                Vec::new()
            };
            let ssd_writes = self
                .ssd_kv
                .as_ref()
                .map(super::super::ssd_kv::SsdKvPool::pending_gpu_write_arrays)
                .unwrap_or_default();
            let mut completed = vec![&logits];
            if capture_mode == ChunkHiddenCapture::ContiguousWindow && project_logits {
                completed.extend(self.last_chunk_hidden.iter());
            }
            if super::super::cuda_qwen4_fast_enabled() {
                if !self.stateless_decision {
                    completed.extend(self.pending_state_arrays());
                }
                completed.extend(pool_writes.iter());
            }
            completed.extend(self.pending_ckpt_arrays());
            completed.extend(ssd_writes.iter());
            if let Some(taps) = &self.hidden_taps {
                completed.extend(taps.last_pass_arrays().iter());
            }
            if let Err(err) =
                MxArray::eval_arrays_with_context(&completed, "qwen4::decoder::logits")
            {
                if let Some(ssd_kv) = self.ssd_kv.as_mut() {
                    ssd_kv.latch_gpu_fault(&err);
                }
                return Err(err);
            }
            if super::super::cuda_qwen4_fast_enabled()
                && let Some(adapter) = self.paged.as_mut()
            {
                adapter.mark_pending_pool_writes_submitted();
            }
            if let Some(ssd_kv) = self.ssd_kv.as_mut() {
                ssd_kv.mark_pending_gpu_writes_submitted();
            }
        }
        let filled = self.fill_records();
        tracing::debug!(
            "qwen4 prefill {}: {total} tokens at {base} in {:.1?}, rows prefetched +{} late +{}, slot misses +{} fill bytes +{} fill time +{:.1} ms",
            if group {
                format!("group of {} windows", windows.len())
            } else {
                "window".to_owned()
            },
            started.elapsed(),
            self.weights.lookup.prefetched() - rows.0,
            self.weights.lookup.late() - rows.1,
            filled[0].saturating_sub(fills[0]),
            filled[1].saturating_sub(fills[1]),
            filled[2].saturating_sub(fills[2]) as f64 / 1000.0
        );

        for window in windows {
            self.history.extend_from_slice(window);
        }
        self.group_streams = if group { streams } else { Vec::new() };
        Ok(logits)
    }

    /// Begin a budgeted layer-sliced prefill pass over `tokens`, pausing cleanly
    /// at full-attention layer boundaries once `budget_ms` has elapsed so other
    /// lanes can interleave decode steps without fragmenting canonical KV/prefix
    /// chunk boundaries.
    pub fn begin_resumable_prefill_pass(
        &mut self,
        tokens: &[u32],
        next: &[u32],
        project_logits: bool,
        budget_ms: f64,
    ) -> Result<ResumablePrefillOutcome> {
        let base = self.history.len();
        self.begin_resumable_prefill_pass_for_slice(
            tokens,
            next,
            project_logits,
            budget_ms,
            base,
            base + tokens.len(),
        )
    }

    /// Like [`Self::begin_resumable_prefill_pass`], recording the outer
    /// scheduler-planned slice `[slice_start, slice_end)` so multi-chunk slices
    /// (`slice_end - slice_start > max_resumable`) track slice identity and
    /// monotonic progress across sub-chunks.
    pub fn begin_resumable_prefill_pass_for_slice(
        &mut self,
        tokens: &[u32],
        next: &[u32],
        project_logits: bool,
        budget_ms: f64,
        slice_start: usize,
        slice_end: usize,
    ) -> Result<ResumablePrefillOutcome> {
        self.last_resumable_prefill_synced_active_stream = false;
        self.last_prefill_ple_wait_ns = 0;
        if self.verification.is_some() {
            self.clear_prefill_ckpt();
            self.next_chunk_ple = None;
            return Err(Error::from_reason(
                "Qwen4 resumable prefill pass cannot run during verification",
            ));
        }
        if self
            .ssd_kv
            .as_ref()
            .is_some_and(|pool| pool.active_seq_count() > 1)
        {
            self.abort_ssd_kv_prefetch();
            self.clear_ssd_kv_prefetch_for_seq(self.active_ssd_seq_id());
        } else {
            self.clear_ssd_kv_prefetch_history();
        }
        let prefill_ckpt = self.prefill_ckpt.take();
        if tokens.len() <= 1 {
            return self
                .prefill_chunk_ahead(tokens, next, None, project_logits)
                .map(ResumablePrefillOutcome::Done);
        }
        if cfg!(target_os = "macos") {
            self.weights.check_forward_headroom()?;
        }
        self.settle_cuda_pending_gdn()?;
        self.settle_metal_pending_gdn()?;
        let base = self.history.len();
        let total = tokens.len();
        let layers = self.config.num_hidden_layers;
        let max_chunk = self
            .prefill_slice_size()
            .max(super::super::memory::planned_prefill_chunk(&self.config))
            .max(super::super::MAX_PREFILL_CHUNK);
        if total > max_chunk
            || base + total > self.context_window
            || tokens.iter().any(|&t| t as usize >= self.config.vocab_size)
        {
            return Err(Error::from_reason(
                "Qwen4 resumable prefill chunk exceeds token/context budget",
            ));
        }
        self.paged_chunk_start = base;
        if let Some(adapter) = &mut self.paged {
            if adapter.request_tokens() != self.history {
                return Err(Error::from_reason(
                    "Qwen4 paged/recurrent frontier mismatch",
                ));
            }
            adapter.record_tokens(tokens).map_err(Error::from_reason)?;
        } else if self.ssd_kv.is_some() {
            let seq_id = self.active_ssd_seq_id();
            let ssd_kv = self
                .ssd_kv
                .as_mut()
                .ok_or_else(|| Error::from_reason("Qwen4 SSD KV pool missing"))?;
            if seq_id == super::super::ssd_kv::PRIMARY_SEQ_ID && !ssd_kv.has_seq(seq_id) {
                if !self.history.is_empty() {
                    return Err(Error::from_reason(
                        "Qwen4 SSD KV/recurrent frontier mismatch",
                    ));
                }
                ssd_kv.record_tokens(tokens)?;
            } else {
                if ssd_kv.seq_tokens(seq_id) != Some(self.history.as_slice()) {
                    return Err(Error::from_reason(
                        "Qwen4 SSD KV/recurrent frontier mismatch",
                    ));
                }
                ssd_kv.record_seq_tokens(seq_id, tokens)?;
            }
        }
        let embedding_key = self.embed_key();
        let token_rows: Vec<usize> = tokens.iter().map(|&t| t as usize).collect();
        let can_async_ple = !self.in_mtp()
            && ((self.gguf() && self.weights.can_direct_inline(ple::GGUF_PLE_KEY))
                || (!self.gguf() && self.can_async_safe_ple()));
        if !can_async_ple {
            // Prefetch ONLY the current chunk here; `next` is dispatched in
            // `step_resumable_prefill_pass` after the last PLE layer finishes
            // so `next` never cancels this chunk's `PlePool` prefetch.
            self.prefetch_current_window_rows(tokens, true)?;
        } else {
            // Keep token-embedding prefetch active for split-shard nonresident
            // `token_embd` while skipping ONLY the duplicate PLE PrefetchJob.
            self.weights
                .prefetch_table_rows(&embedding_key, &token_rows)?;
        }
        let hc = self.config.hc_count as i32;
        let emb = self
            .weights
            .lookup_rows(&embedding_key, &token_rows)?
            .reshape(&[1, total as i64, self.config.hidden_size as i64])?;
        let stream = MxArray::tile(&emb, &[1, 1, hc])?;
        self.begin_taps_for_range(base, base + total);
        let running_taps = self.pause_taps();
        let pass_cfg = GroupPass {
            base,
            async_window: total > 8 && self.async_device_prefill(),
            submit_span: self.decode_submit_span(),
            defer_final: false,
            metal_paced: false,
        };
        let budgeted = budget_ms > 0.0 && budget_ms.is_finite();
        let metal_paced = crate::accelerator::supports_async_overlap()
            && !super::super::cuda_qwen4_fast_enabled()
            && crate::engine::persistence::compiled_forward_backend_available()
            && budgeted;
        let seed_window_layers = Self::resumable_prefill_window_layers(
            metal_paced,
            budget_ms,
            layers,
            total,
            base + total,
        );
        let seeded_last_window_ms = if budgeted {
            self.estimate_prefill_window_ms(total, seed_window_layers)
        } else {
            None
        };
        let run = ResumablePrefill {
            slice_start,
            slice_end,
            start: base,
            end: base + total,
            next_layer: 0,
            total_layers: layers,
            tokens: tokens.to_vec(),
            next_tokens: next.to_vec(),
            streams: vec![stream],
            prefill_normed: None,
            project_logits,
            pass_cfg,
            started: std::time::Instant::now(),
            running_taps,
            prefill_ckpt,
            last_window_ms: seeded_last_window_ms,
        };
        self.step_resumable_prefill_pass(run, budget_ms)
    }

    /// Whether a `gpu_paced` yield boundary in [`Self::step_resumable_prefill_pass`]
    /// should pause and drain the current window instead of deferring it behind
    /// another overlapping window.
    ///
    /// - When `has_in_flight_window` is `true` (Window >= 1, a previous window
    ///   has already completed and `curr` is already in flight): pauses when
    ///   `elapsed_ms + w >= budget_ms * 0.75` or `elapsed_ms + 2 * w >= budget_ms`.
    /// - When `has_in_flight_window` is `false` (Window 0, `prev_barrier.is_none()`):
    ///   allows overlapping Window 0 with Window 1 up to `budget_ms * 1.35`
    ///   (and `DECODE_GAP_MS * 0.80` when `budget_ms <= DECODE_GAP_MS`) so
    ///   borderline windows do not permanently lock out double-buffering while
    ///   still guarding against heavy single-window (`elapsed + w >= 0.75 * budget`)
    ///   or decode-gap overshoots.
    #[inline]
    pub fn gpu_window_should_pause(
        elapsed_ms: f64,
        last_window_ms: Option<f64>,
        budget_ms: f64,
        threshold_ms: f64,
        has_in_flight_window: bool,
    ) -> bool {
        if !(budget_ms > 0.0 && budget_ms.is_finite()) {
            return false;
        }
        if elapsed_ms >= threshold_ms {
            return true;
        }
        let Some(last_w) = last_window_ms.filter(|w| w.is_finite() && *w > 0.0) else {
            return false;
        };
        if has_in_flight_window {
            elapsed_ms + last_w >= budget_ms * 0.75 || elapsed_ms + 2.0 * last_w >= budget_ms
        } else {
            let decode_gap_cap = crate::engine::scheduler::DECODE_GAP_MS * 0.80;
            elapsed_ms + last_w >= budget_ms * 0.75
                || elapsed_ms + 2.0 * last_w >= budget_ms * 1.35
                || (budget_ms <= crate::engine::scheduler::DECODE_GAP_MS
                    && elapsed_ms + 2.0 * last_w >= decode_gap_cap)
        }
    }

    /// Pacing window size (in layers) for [`Self::step_resumable_prefill_pass`].
    ///
    /// On Metal contended prefill with a generous time budget (`>= 80 ms`) and
    /// `<= 48` layers, doubles the pacing window from 4 to 8 layers (still
    /// aligned to full-attention QSA boundaries) to halve mid-pass GPU window
    /// flushes and waits; keeps 4 layers on CUDA, tight `< 80 ms` budgets,
    /// unbudgeted / >48-layer passes, and deep-context large chunks
    /// (`chunk_len > 2048 && end_pos >= deep_pos_cutoff`, where
    /// `deep_pos_cutoff = 131_072` for `budget_ms >= 150.0` and `32_768`
    /// otherwise) where an 8-layer window can overshoot decode pacing budgets.
    #[inline]
    pub fn resumable_prefill_window_layers(
        metal_paced: bool,
        budget_ms: f64,
        layers: usize,
        chunk_len: usize,
        end_pos: usize,
    ) -> usize {
        let deep_pos_cutoff = if budget_ms >= 150.0 { 131_072 } else { 32_768 };
        if metal_paced
            && budget_ms >= 80.0
            && layers <= 48
            && !(chunk_len > 2048 && end_pos >= deep_pos_cutoff)
        {
            8
        } else {
            4
        }
    }

    /// Continue a paused [`ResumablePrefill`] for up to `budget_ms`, yielding at
    /// a full-attention boundary `(i + 1) % window_layers == 0` (4 or 8 layers)
    /// when the budget expires before the last layer.
    pub fn step_resumable_prefill_pass(
        &mut self,
        mut run: ResumablePrefill,
        budget_ms: f64,
    ) -> Result<ResumablePrefillOutcome> {
        self.last_resumable_prefill_synced_active_stream = false;
        self.last_prefill_ple_wait_ns = 0;
        if self.verification.is_some() {
            return Err(Error::from_reason(
                "Qwen4 resumable prefill pass cannot run during verification",
            ));
        }
        if self.history.len() != run.start {
            return Err(Error::from_reason(format!(
                "Qwen4 resumable prefill history mismatch: expected {}, got {}",
                run.start,
                self.history.len()
            )));
        }
        if let Some(adapter) = &self.paged
            && adapter.request_tokens().len() != run.end
        {
            return Err(Error::from_reason(format!(
                "Qwen4 resumable prefill recorded-token mismatch: expected {}, got {}",
                run.end,
                adapter.request_tokens().len()
            )));
        }
        if let Some(ssd_kv) = &self.ssd_kv {
            let seq_id = self.active_ssd_seq_id();
            let recorded = ssd_kv.seq_len(seq_id);
            if recorded != Some(run.end) {
                return Err(Error::from_reason(format!(
                    "Qwen4 resumable prefill SSD KV recorded-token mismatch: expected {}, got {recorded:?}",
                    run.end
                )));
            }
        }
        let pass_started = std::time::Instant::now();
        let _cuda_graphs_guard = Self::cuda_prefill_graphs_guard(run.tokens.len() > 1);
        if run.next_layer == 0 {
            self.rotary_tables.get_mut().clear();
            *self.rotary_cos_sin_cache.borrow_mut() = None;
            *self.sparse_qsa_meta_cache.borrow_mut() = None;
        }
        self.paged_chunk_start = run.start;
        self.resume_taps(run.running_taps.take());
        self.prefill_ckpt = run.prefill_ckpt.take();

        let direct_identity = !super::super::cuda_qwen4_fast_enabled()
            && self.weights.direct_identity_ready(run.total_layers)
            && !self.weights.direct_fill_pending()
            && (2..=4096).contains(&run.tokens.len())
            && self.gguf()
            && self.weights.embedding_is_bf16()
            && self.verification.is_none()
            && self.device_routes.is_off()
            && super::device_routes::prefill_device_routes_eligible(
                &self.config,
                super::batch::prefill_moe_fused_enabled(),
                super::super::weights::residency::metal_nax_active(),
                true,
            )
            && crate::engine::persistence::compiled_forward_backend_available()
            && super::super::tf32_enabled()
            && self.weights.prefill_device_slots_ready(run.total_layers);

        let result = self.count_prefill(|decoder| -> Result<ResumablePrefillOutcome> {
            if direct_identity {
                decoder.weights.complete_device_readers()?;
                decoder.device_routes = DeviceRouteMode::DirectIdentity;
            }
            let layers = run.total_layers;
            // Contended CUDA and Metal passes (`budget_ms` positive and finite)
            // use double-buffered 1-window overlap across 4/8-layer boundaries so
            // `pass_started.elapsed()` reflects real GPU wall time without
            // introducing mid-pass bubbles. Once at least one window has
            // completed, pause at `elapsed >= budget_ms * 0.75` before launching
            // another window so the already-in-flight window drains cleanly
            // without double-window budget overshoot. Solo/unbudgeted passes
            // (`budget_ms <= 0` or infinite) keep zero mid-pass barriers for peak
            // throughput.
            let budgeted = budget_ms > 0.0 && budget_ms.is_finite();
            let metal_paced = crate::accelerator::supports_async_overlap()
                && !super::super::cuda_qwen4_fast_enabled()
                && crate::engine::persistence::compiled_forward_backend_available()
                && budgeted;
            let gpu_paced = (super::super::cuda_qwen4_fast_enabled() || metal_paced) && budgeted;
            let window_layers = Self::resumable_prefill_window_layers(
                metal_paced,
                budget_ms,
                layers,
                run.tokens.len(),
                run.end,
            );
            let pass_cfg = GroupPass {
                base: run.start,
                async_window: (direct_identity || run.tokens.len() > 8)
                    && decoder.async_device_prefill(),
                submit_span: decoder.decode_submit_span(),
                defer_final: direct_identity || super::super::cuda_qwen4_fast_enabled(),
                metal_paced,
            };
            run.pass_cfg = pass_cfg;
            let tokens_slice: Vec<u32> = run.tokens.clone();
            let windows: [&[u32]; 1] = [&tokens_slice];
            let can_async_ple = !decoder.in_mtp()
                && ((decoder.gguf() && decoder.weights.can_direct_inline(ple::GGUF_PLE_KEY))
                    || (!decoder.gguf() && decoder.can_async_safe_ple()));
            let prefetch_next_after = decoder
                .config
                .ple_layer_ids
                .iter()
                .filter_map(|&l| l.checked_sub(1))
                .max()
                .unwrap_or(0)
                .min(layers.saturating_sub(1));
            // Local to this execution slice (never stored on `ResumablePrefill`
            // across pause yields; drops cleanly with `aborted = true` if paused
            // or errored).
            enum PauseTiming {
                SingleWindow {
                    started: std::time::Instant,
                    ple_start_ns: u64,
                },
                AfterPrev {
                    started: std::time::Instant,
                    prev_ms: f64,
                },
                CombinedTwoWindows {
                    started: std::time::Instant,
                    ple_start_ns: u64,
                },
            }
            // Exclude host PLE join/decode/upload wait from GPU elapsed pacing
            // up to the `DECODE_GAP_MS` hard wall cap while keeping tiny
            // synthetic test budgets (`< 10 ms`) 100% deterministic.
            let max_ple_grace_ms = if budget_ms >= 10.0 {
                (crate::engine::scheduler::DECODE_GAP_MS - budget_ms).max(0.0)
            } else {
                0.0
            };
            let gpu_elapsed_ms = |now: std::time::Instant, ple_wait_ns: u64| -> f64 {
                let raw_ms = now.duration_since(pass_started).as_secs_f64() * 1000.0;
                let ple_ms = ple_wait_ns as f64 / 1_000_000.0;
                (raw_ms - ple_ms.min(max_ple_grace_ms)).max(0.0)
            };
            let mut pending_ple: Option<ple::PendingPleBatch> = None;
            let mut prev_barrier: Option<Vec<MxArray>> = None;
            let mut prev_window_started: Option<std::time::Instant> = None;
            let mut prev_window_ple_start_ns: Option<u64> = None;
            let mut prev_window_layers: Option<usize> = None;
            let mut window_build_started = pass_started;
            let mut window_ple_start_ns = decoder.last_prefill_ple_wait_ns;
            let mut completed_windows: usize = 0;
            let mut measured_window_this_pass: Option<(f64, usize)> = None;
            let pass_start_layer = run.next_layer;
            for i in run.next_layer..layers {
                decoder.check_cancelled()?;
                let at_yield_boundary = (i + 1).is_multiple_of(window_layers) && i + 1 < layers;
                let pause_threshold = if gpu_paced && completed_windows >= 1 {
                    budget_ms * 0.75
                } else {
                    budget_ms
                };
                let pre_layer_elapsed_ms =
                    gpu_elapsed_ms(std::time::Instant::now(), decoder.last_prefill_ple_wait_ns);
                let will_yield_immediately = at_yield_boundary
                    && budget_ms > 0.0
                    && if gpu_paced && prev_barrier.is_none() {
                        Self::gpu_window_should_pause(
                            pre_layer_elapsed_ms,
                            run.last_window_ms,
                            budget_ms,
                            pause_threshold,
                            false,
                        )
                    } else {
                        pre_layer_elapsed_ms >= pause_threshold
                    };
                if can_async_ple
                    && !will_yield_immediately
                    && decoder.ple_meta_for(i + 1).is_some()
                    && let Some(batch) =
                        decoder.take_or_begin_async_ple_prefill(&[i + 1], &tokens_slice)?
                {
                    match pending_ple.as_mut() {
                        Some(existing) => existing.extend(batch),
                        None => pending_ple = Some(batch),
                    }
                }
                let mut cache = std::mem::take(&mut decoder.caches[i]);
                decoder.group_layer(
                    i,
                    &mut cache,
                    &windows,
                    &mut run.streams,
                    &mut run.prefill_normed,
                    pass_cfg,
                    pending_ple.as_mut(),
                )?;
                if pending_ple
                    .as_ref()
                    .is_some_and(ple::PendingPleBatch::is_empty)
                {
                    pending_ple = None;
                }
                decoder.tap_layer(i, &run.streams)?;
                decoder.history.truncate(run.start);
                decoder.caches[i] = cache;
                if !run.next_tokens.is_empty() && i == prefetch_next_after {
                    let mut ple_armed = false;
                    if can_async_ple
                        && (!budgeted
                            || decoder.gguf()
                            || super::super::cuda_qwen4_fast_enabled())
                    {
                        match decoder.arm_next_chunk_ple(&run.tokens, &run.next_tokens) {
                            Ok(armed) => ple_armed = armed,
                            Err(err) => {
                                tracing::warn!(
                                    "Qwen4 speculative next-chunk PLE prefetch failed ({err}); continuing without prefetch"
                                );
                            }
                        }
                    }
                    if ple_armed {
                        decoder.prefetch_token_embd_rows(&run.next_tokens)?;
                    } else {
                        decoder.prefetch_next_window_rows(&run.tokens, &run.next_tokens, true)?;
                    }
                    run.next_tokens.clear();
                }

                if at_yield_boundary && budget_ms > 0.0 {
                    let window_start = i.saturating_sub(window_layers - 1).max(pass_start_layer);
                    let curr_window_layers = (i + 1).saturating_sub(window_start).max(1);
                    let mut extra_pause_arrays: Vec<MxArray> = Vec::new();
                    let mut pause_timing: Option<PauseTiming> = None;
                    let mut pause_timing_layers: usize = curr_window_layers;
                    let should_pause = if gpu_paced {
                        let elapsed_before = gpu_elapsed_ms(
                            std::time::Instant::now(),
                            decoder.last_prefill_ple_wait_ns,
                        );
                        let pre_threshold = if completed_windows >= 1 {
                            budget_ms * 0.75
                        } else {
                            budget_ms
                        };
                        if prev_barrier.is_none()
                            && Self::gpu_window_should_pause(
                                elapsed_before,
                                run.last_window_ms,
                                budget_ms,
                                pre_threshold,
                                false,
                            )
                        {
                            // Predictive single-window pause: evaluate `curr` once
                            // in the pause flush without building Window K+1.
                            pause_timing = Some(PauseTiming::SingleWindow {
                                started: window_build_started,
                                ple_start_ns: window_ple_start_ns,
                            });
                            pause_timing_layers = curr_window_layers;
                            true
                        } else if prev_barrier.is_some() && elapsed_before >= pre_threshold {
                            // Budget already expired before launching `curr`; drain
                            // `prev` and `curr` together in one blocking pause eval.
                            if let Some(prev) = prev_barrier.take() {
                                extra_pause_arrays = prev;
                            }
                            let prev_layers = prev_window_layers.take().unwrap_or(window_layers);
                            pause_timing_layers = prev_layers + curr_window_layers;
                            pause_timing = prev_window_started.take().map(|started| {
                                let ple_start_ns = prev_window_ple_start_ns
                                    .take()
                                    .unwrap_or(window_ple_start_ns);
                                PauseTiming::CombinedTwoWindows {
                                    started,
                                    ple_start_ns,
                                }
                            });
                            true
                        } else {
                            let mut curr: Vec<MxArray> = Vec::new();
                            curr.extend(run.streams.iter().cloned());
                            if let Some(ref carried) = run.prefill_normed {
                                carried.push_owned_eval_arrays(&mut curr);
                            }
                            for c in &decoder.caches[window_start..=i] {
                                curr.extend(c.arrays().cloned());
                            }
                            if let Some((_, ref ckpt)) = decoder.prefill_ckpt {
                                for c in &ckpt[window_start..=i] {
                                    curr.extend(c.arrays().cloned());
                                }
                            }
                            let pool_writes = decoder
                                .paged
                                .as_ref()
                                .map(crate::transformer::paged_kv_cache_adapter::PagedKVCacheAdapter::pending_pool_write_arrays_for_eval)
                                .unwrap_or_default();
                            let had_pool_writes = !pool_writes.is_empty();
                            curr.extend(pool_writes);
                            let ssd_writes = decoder
                                .ssd_kv
                                .as_ref()
                                .map(super::super::ssd_kv::SsdKvPool::pending_gpu_write_arrays)
                                .unwrap_or_default();
                            let had_ssd_writes = !ssd_writes.is_empty();
                            curr.extend(ssd_writes);
                            if !curr.is_empty() {
                                let curr_refs: Vec<&MxArray> = curr.iter().collect();
                                if let Err(err) = MxArray::async_eval_arrays_with_context(
                                    &curr_refs,
                                    "qwen4::prefill::gpu_window",
                                ) {
                                    if let Some(ssd_kv) = decoder.ssd_kv.as_mut() {
                                        ssd_kv.latch_gpu_fault(&err);
                                    }
                                    return Err(err);
                                }
                            }
                            let submitted_at = std::time::Instant::now();
                            if had_pool_writes
                                && let Some(adapter) = decoder.paged.as_mut()
                            {
                                adapter.mark_pending_pool_writes_submitted();
                            }
                            if had_ssd_writes
                                && let Some(ssd_kv) = decoder.ssd_kv.as_mut()
                            {
                                ssd_kv.mark_pending_gpu_writes_submitted();
                            }
                            if let Some(prev) = prev_barrier.take() {
                                if !prev.is_empty() {
                                    let prev_refs: Vec<&MxArray> = prev.iter().collect();
                                    if let Err(err) = MxArray::eval_arrays_with_context(
                                        &prev_refs,
                                        "qwen4::prefill::gpu_window_wait",
                                    ) {
                                        if let Some(ssd_kv) = decoder.ssd_kv.as_mut() {
                                            ssd_kv.latch_gpu_fault(&err);
                                        }
                                        return Err(err);
                                    }
                                }
                                let after_prev = std::time::Instant::now();
                                let prev_ple_start_ns = prev_window_ple_start_ns
                                    .take()
                                    .unwrap_or(window_ple_start_ns);
                                let prev_ple_ms = decoder
                                    .last_prefill_ple_wait_ns
                                    .saturating_sub(prev_ple_start_ns)
                                    as f64
                                    / 1_000_000.0;
                                let raw_prev_ms = prev_window_started.take().map_or_else(
                                    || {
                                        after_prev
                                            .duration_since(window_build_started)
                                            .as_secs_f64()
                                            * 1000.0
                                    },
                                    |t0| after_prev.duration_since(t0).as_secs_f64() * 1000.0,
                                );
                                let prev_ms = (raw_prev_ms - prev_ple_ms).max(0.0);
                                let prev_layers =
                                    prev_window_layers.take().unwrap_or(window_layers);
                                run.last_window_ms = Some(prev_ms);
                                // Defer publishing to `decoder.last_prefill_window`
                                // until the checked pause or completion sync succeeds
                                // so a failed GPU window can never pollute the estimate.
                                measured_window_this_pass = Some((prev_ms, prev_layers));
                                completed_windows += 1;
                                // Apply the 0.75 early-pause threshold and predictive
                                // overshoot check so pausing here drains the already
                                // in-flight `curr` window without launching another
                                // overshooting window.
                                let elapsed_after =
                                    gpu_elapsed_ms(after_prev, decoder.last_prefill_ple_wait_ns);
                                if Self::gpu_window_should_pause(
                                    elapsed_after,
                                    run.last_window_ms,
                                    budget_ms,
                                    budget_ms * 0.75,
                                    true,
                                ) {
                                    extra_pause_arrays = curr;
                                    pause_timing = Some(PauseTiming::AfterPrev {
                                        started: after_prev,
                                        prev_ms,
                                    });
                                    pause_timing_layers = prev_layers;
                                    true
                                } else {
                                    prev_barrier = Some(curr);
                                    prev_window_started = Some(after_prev);
                                    prev_window_ple_start_ns =
                                        Some(decoder.last_prefill_ple_wait_ns);
                                    prev_window_layers = Some(curr_window_layers);
                                    window_build_started = after_prev;
                                    window_ple_start_ns = decoder.last_prefill_ple_wait_ns;
                                    false
                                }
                            } else {
                                // First window submitted asynchronously to overlap
                                // behind Window 1 graph build.
                                prev_barrier = Some(curr);
                                prev_window_started = Some(submitted_at);
                                prev_window_ple_start_ns = Some(decoder.last_prefill_ple_wait_ns);
                                prev_window_layers = Some(curr_window_layers);
                                window_build_started = submitted_at;
                                window_ple_start_ns = decoder.last_prefill_ple_wait_ns;
                                false
                            }
                        }
                    } else {
                        let pause = gpu_elapsed_ms(
                            std::time::Instant::now(),
                            decoder.last_prefill_ple_wait_ns,
                        ) >= budget_ms;
                        if !pause {
                            window_build_started = std::time::Instant::now();
                            window_ple_start_ns = decoder.last_prefill_ple_wait_ns;
                        }
                        pause
                    };
                    if should_pause {
                        let pool_writes = decoder
                            .paged
                            .as_ref()
                            .map(crate::transformer::paged_kv_cache_adapter::PagedKVCacheAdapter::pending_pool_write_arrays_for_eval)
                            .unwrap_or_default();
                        let ssd_writes = decoder
                            .ssd_kv
                            .as_ref()
                            .map(super::super::ssd_kv::SsdKvPool::pending_gpu_write_arrays)
                            .unwrap_or_default();
                        let carried_hc = run
                            .prefill_normed
                            .as_ref()
                            .map(hyper::CarriedHc::extra_eval_arrays)
                            .unwrap_or_default();
                        let paused_taps = decoder.pause_taps();
                        let paused_ckpt = decoder.prefill_ckpt.take();
                        let mut flush: Vec<&MxArray> = Vec::new();
                        flush.extend(extra_pause_arrays.iter());
                        flush.extend(pool_writes.iter());
                        flush.extend(ssd_writes.iter());
                        for s in &run.streams {
                            flush.push(s);
                        }
                        if let Some(ref carried) = run.prefill_normed {
                            carried.push_eval_roots(&mut flush);
                        }
                        flush.extend(carried_hc.iter());
                        for c in &decoder.caches[..=i] {
                            flush.extend(c.arrays());
                        }
                        if let Some((_, ref ckpt)) = paused_ckpt {
                            for c in &ckpt[..=i] {
                                flush.extend(c.arrays());
                            }
                        }
                        if let Some((ref taps, _)) = paused_taps {
                            for t in taps.iter().flatten() {
                                flush.push(t);
                            }
                        }
                        if !flush.is_empty()
                            && let Err(err) =
                                MxArray::eval_arrays_with_context(&flush, "qwen4::prefill::pause")
                        {
                            if let Some(ssd_kv) = decoder.ssd_kv.as_mut() {
                                ssd_kv.latch_gpu_fault(&err);
                            }
                            return Err(err);
                        }
                        if (metal_paced || direct_identity)
                            && let Err(err) =
                                crate::transformer::paged_kv_cache_adapter::synchronize_active_gpu_stream_checked(
                                    "qwen4::prefill::pause::sync",
                                )
                        {
                            if let Some(ssd_kv) = decoder.ssd_kv.as_mut() {
                                ssd_kv.latch_gpu_fault(&err);
                            }
                            return Err(err);
                        }
                        match pause_timing {
                            Some(PauseTiming::SingleWindow {
                                started,
                                ple_start_ns,
                            }) => {
                                let raw_ms = started.elapsed().as_secs_f64() * 1000.0;
                                let window_ple_wait_ms = decoder
                                    .last_prefill_ple_wait_ns
                                    .saturating_sub(ple_start_ns)
                                    as f64
                                    / 1_000_000.0;
                                let ms = (raw_ms - window_ple_wait_ms).max(0.0);
                                run.last_window_ms = Some(ms);
                                if metal_paced || direct_identity {
                                    decoder.record_prefill_window_ms(
                                        ms,
                                        run.tokens.len(),
                                        pause_timing_layers,
                                    );
                                }
                            }
                            Some(PauseTiming::AfterPrev { started, prev_ms }) => {
                                let drain_ms = started.elapsed().as_secs_f64() * 1000.0;
                                let ms = prev_ms.max(drain_ms);
                                run.last_window_ms = Some(ms);
                                if metal_paced || direct_identity {
                                    let recorded_layers = if prev_ms >= drain_ms {
                                        pause_timing_layers
                                    } else {
                                        curr_window_layers
                                    };
                                    decoder.record_prefill_window_ms(
                                        ms,
                                        run.tokens.len(),
                                        recorded_layers,
                                    );
                                }
                            }
                            Some(PauseTiming::CombinedTwoWindows {
                                started,
                                ple_start_ns,
                            }) => {
                                let raw_ms = started.elapsed().as_secs_f64() * 1000.0;
                                let window_ple_wait_ms = decoder
                                    .last_prefill_ple_wait_ns
                                    .saturating_sub(ple_start_ns)
                                    as f64
                                    / 1_000_000.0;
                                let total_ms = (raw_ms - window_ple_wait_ms).max(0.0);
                                run.last_window_ms = Some(total_ms * 0.5);
                                if metal_paced || direct_identity {
                                    decoder.record_prefill_window_ms(
                                        total_ms,
                                        run.tokens.len(),
                                        pause_timing_layers,
                                    );
                                }
                            }
                            None => {}
                        }
                        if let Some(adapter) = decoder.paged.as_mut() {
                            adapter.mark_pending_pool_writes_submitted();
                        }
                        if let Some(ssd_kv) = decoder.ssd_kv.as_mut() {
                            ssd_kv.mark_pending_gpu_writes_submitted();
                            if metal_paced || direct_identity {
                                ssd_kv.note_active_gpu_stream_synced_checked();
                            }
                        }
                        run.running_taps = paused_taps;
                        run.prefill_ckpt = paused_ckpt;
                        run.next_layer = i + 1;
                        return Ok(ResumablePrefillOutcome::Paused(Box::new(run)));
                    }
                }
            }
            decoder.finish_taps(run.start)?;
            let final_window = run.streams.last().cloned().ok_or_else(|| {
                Error::from_reason("Qwen4 resumable prefill lost its final residual stream")
            })?;
            let logits = if !run.project_logits
                && decoder.capture_chunk_hidden != ChunkHiddenCapture::PerRow
            {
                if decoder.capture_chunk_hidden == ChunkHiddenCapture::ContiguousWindow {
                    decoder.last_chunk_hidden = vec![final_window.clone()];
                } else {
                    decoder.last_chunk_hidden.clear();
                }
                final_window
            } else {
                let last_hidden = match decoder.capture_chunk_hidden {
                    ChunkHiddenCapture::PerRow => {
                        let hidden = (0..run.tokens.len())
                            .map(|j| final_window.slice_axis(1, j as i64, j as i64 + 1))
                            .collect::<Result<Vec<_>>>()?;
                        let last = hidden
                            .last()
                            .ok_or_else(|| {
                                Error::from_reason("Qwen4 prefill produced no hidden rows")
                            })?
                            .clone();
                        decoder.last_chunk_hidden = hidden;
                        last
                    }
                    ChunkHiddenCapture::ContiguousWindow | ChunkHiddenCapture::Off => {
                        let n = run.tokens.len() as i64;
                        if n <= 0 {
                            return Err(Error::from_reason(
                                "Qwen4 prefill produced no hidden rows",
                            ));
                        }
                        if decoder.capture_chunk_hidden == ChunkHiddenCapture::ContiguousWindow {
                            decoder.last_chunk_hidden = vec![final_window.clone()];
                        } else {
                            decoder.last_chunk_hidden.clear();
                        }
                        final_window.slice_axis(1, n - 1, n)?
                    }
                };
                let (mixed, _) =
                    decoder.hyper(&last_hidden, "hyper_connection_mixer", "output_hc", false)?;
                if run.project_logits {
                    decoder.linear(&mixed, "lm_head.weight", "output.weight")?
                } else {
                    mixed
                }
            };
            let bundle_deferred =
                super::super::cuda_qwen4_fast_enabled() || direct_identity || metal_paced;
            let pool_writes = if bundle_deferred {
                decoder
                    .paged
                    .as_ref()
                    .map(crate::transformer::paged_kv_cache_adapter::PagedKVCacheAdapter::pending_pool_write_arrays_for_eval)
                    .unwrap_or_default()
            } else {
                Vec::new()
            };
            let ssd_writes = decoder
                .ssd_kv
                .as_ref()
                .map(super::super::ssd_kv::SsdKvPool::pending_gpu_write_arrays)
                .unwrap_or_default();
            let mut completed = vec![&logits];
            if decoder.capture_chunk_hidden == ChunkHiddenCapture::ContiguousWindow
                && run.project_logits
            {
                completed.extend(decoder.last_chunk_hidden.iter());
            }
            if bundle_deferred {
                completed.extend(decoder.pending_state_arrays());
                completed.extend(pool_writes.iter());
                if let Some(ref prev) = prev_barrier {
                    completed.extend(prev.iter());
                }
            }
            completed.extend(decoder.pending_ckpt_arrays());
            completed.extend(ssd_writes.iter());
            if let Some(taps) = &decoder.hidden_taps {
                completed.extend(taps.last_pass_arrays().iter());
            }
            if let Err(err) = MxArray::eval_arrays_with_context(&completed, "qwen4::decoder::logits")
            {
                if let Some(ssd_kv) = decoder.ssd_kv.as_mut() {
                    ssd_kv.latch_gpu_fault(&err);
                }
                return Err(err);
            }
            if metal_paced || direct_identity {
                // `step_resumable_prefill_pass` executes entirely on the active
                // GPU stream (`StreamContext::new(stream)` for scheduled passes,
                // or default GPU stream for direct calls); prior peer tree
                // commits on `default(Gpu)` were already drained at entry. Sync
                // only the active GPU stream instead of also emitting an empty
                // CB on the idle secondary stream.
                if let Err(err) =
                    crate::transformer::paged_kv_cache_adapter::synchronize_active_gpu_stream_checked(
                        "qwen4::decoder::logits::sync",
                    )
                {
                    if let Some(ssd_kv) = decoder.ssd_kv.as_mut() {
                        ssd_kv.latch_gpu_fault(&err);
                    }
                    return Err(err);
                }
                decoder.last_resumable_prefill_synced_active_stream = true;
            }
            if bundle_deferred
                && let Some(adapter) = decoder.paged.as_mut()
            {
                adapter.mark_pending_pool_writes_submitted();
            }
            if let Some(ssd_kv) = decoder.ssd_kv.as_mut() {
                ssd_kv.mark_pending_gpu_writes_submitted();
                if metal_paced || direct_identity {
                    ssd_kv.note_active_gpu_stream_synced_checked();
                }
            }
            if gpu_paced && (metal_paced || direct_identity) {
                if let Some((ms, measured_layers)) = measured_window_this_pass {
                    decoder.record_prefill_window_ms(ms, run.tokens.len(), measured_layers);
                } else if !run.project_logits {
                    let raw_ms = pass_started.elapsed().as_secs_f64() * 1000.0;
                    let ple_ms = decoder.last_prefill_ple_wait_ns as f64 / 1_000_000.0;
                    let layers_run = layers.saturating_sub(pass_start_layer).max(1);
                    decoder.record_prefill_window_ms(
                        (raw_ms - ple_ms).max(0.0),
                        run.tokens.len(),
                        layers_run,
                    );
                }
            }
            decoder.history.extend_from_slice(&run.tokens);
            decoder.observe_pass(run.tokens.len(), run.started.elapsed());
            Ok(ResumablePrefillOutcome::Done(logits))
        });

        if direct_identity {
            self.device_routes = DeviceRouteMode::Off;
        }
        if !matches!(result, Ok(ResumablePrefillOutcome::Paused(_))) {
            self.rotary_tables.get_mut().clear();
            *self.rotary_cos_sin_cache.borrow_mut() = None;
            *self.sparse_qsa_meta_cache.borrow_mut() = None;
        }
        if let Err(ref error) = result {
            self.clear_prefill_ckpt();
            self.next_chunk_ple = None;
            if let Some(adapter) = &mut self.paged {
                super::super::paged::drain_paged_writes_before_release(adapter);
            } else {
                self.drain_ssd_kv_on_prefill_error(error, "qwen4::decoder::prefill::error_drain");
            }
            self.reset();
        }
        result
    }
}

impl Decoder {
    /// Retain one [1,T,H] output per chunk, with no per-token views, logits,
    /// generation scheduler, prefix publication or speculative execution.
    pub(in super::super) fn prefill_decision(
        &mut self,
        tokens: &[u32],
        media: Option<&super::super::media::Prepared>,
    ) -> Result<MxArray> {
        let _guard = Self::cuda_prefill_graphs_guard(tokens.len() > 16);
        let first_window = self.prefill_decision_window(self.history.len(), tokens.len());
        let single_chunk = !tokens.is_empty() && tokens.len() <= first_window;
        if !self.has_kv_pool() {
            let single_stateless = single_chunk && tokens.len() > 1;
            if !single_stateless {
                self.pre_reserve_flat_kv_for_prefill_with_extra(tokens.len(), 0, true)?;
            }
        }
        let prev_stateless = self.stateless_decision;
        let result = (|| -> Result<MxArray> {
            let mut outputs = Vec::new();
            let mut start = 0;
            while start < tokens.len() {
                self.check_cancelled()?;
                let window = self.prefill_decision_window(self.history.len(), tokens.len());
                let end = start + Self::next_prefill_chunk_len(tokens.len() - start, window, true);
                let next_window =
                    self.prefill_decision_window(self.history.len() + (end - start), tokens.len());
                let next =
                    end + Self::next_prefill_chunk_len(tokens.len() - end, next_window, true);
                let is_final_chunk = end == tokens.len();
                self.stateless_decision = is_final_chunk && (end - start) > 1;
                let embeddings = if let Some(media) = media {
                    let (_, features) = media
                        .encoded_features
                        .as_ref()
                        .ok_or_else(|| Error::from_reason("Clef-2 missing vision features"))?;
                    super::super::media::splice_media_slice_embeddings(
                        self,
                        &tokens[start..end],
                        &media.image_runs,
                        features,
                        start,
                    )?
                } else {
                    None
                };
                let stream = self.prefill_chunk_ahead_with_views(
                    &tokens[start..end],
                    &tokens[end..next],
                    embeddings.as_ref(),
                    false,
                    false,
                )?;
                // The singleton decode shortcut already applies the output mixer.
                let mixed = if end - start == 1 {
                    stream
                } else {
                    self.hyper(&stream, "hyper_connection_mixer", "output_hc", false)?
                        .0
                };
                if end < tokens.len() {
                    // Release the four-stream residual before the next window.
                    MxArray::async_eval_arrays_with_context(&[&mixed], "clef2::mix_chunk")?;
                }
                outputs.push(mixed);
                start = end;
            }
            if outputs.len() == 1 {
                return Ok(outputs.remove(0));
            }
            MxArray::concatenate_many(outputs.iter().collect(), Some(1))
        })();
        self.stateless_decision = prev_stateless;
        result
    }

    #[cfg(any(test, feature = "test-hooks"))]
    pub fn prefill_decision_for_test(&mut self, tokens: &[u32]) -> Result<MxArray> {
        self.prefill_decision(tokens, None)
    }

    /// Shared env, backend, decoder-mode, pool-health, and geometry checks
    /// for zero-extra-RAM layer-grouped SSD KV prefill (used by both
    /// [`Self::can_use_ssd_kv_layer_prefill`] at execution time and
    /// `Inner::eligible_scheduled_ssd_kv_layer_prefill` at scheduling time so
    /// the two predicates never drift).
    pub(in super::super) fn ssd_kv_layer_prefill_eligible_for(
        &self,
        seq_id: u32,
        prompt_tokens: usize,
    ) -> bool {
        if std::env::var("MLX_QWEN4_SSD_KV_LAYER_PREFILL")
            .ok()
            .as_deref()
            .map(str::trim)
            == Some("0")
        {
            return false;
        }
        let Some(ssd_kv) = &self.ssd_kv else {
            return false;
        };
        if !ssd_kv.has_normal_kv_planes()
            || ssd_kv.is_gpu_faulted()
            || ssd_kv.check_writer_health().is_err()
        {
            return false;
        }
        if ssd_kv.seq_tokens(seq_id).is_some_and(|t| !t.is_empty())
            || ssd_kv.seq_materialized_blocks(seq_id) != 0
        {
            return false;
        }
        let metal_ok = !super::super::cuda_qwen4_fast_enabled()
            && crate::engine::persistence::compiled_forward_backend_available()
            && ssd_kv.format() == super::super::ssd_kv::SsdKvFormat::Int8;
        let cuda_ok = super::super::cuda_qwen4_fast_enabled()
            && ssd_kv.format() != super::super::ssd_kv::SsdKvFormat::Int8
            && self.can_use_cuda_ssd_kv_qsa(DType::BFloat16);
        if self.has_media_rope()
            || !self.media_digests.is_empty()
            || self.verification.is_some()
            || self.in_mtp()
            || self.prefill_ckpt.is_some()
            || !self.config.activation_bf16
            || !self.weights.embedding_is_bf16()
            || !(metal_ok || cuda_ok)
        {
            return false;
        }
        let page = super::super::ssd_kv::SSD_KV_PAGE_TOKENS;
        let hot_tokens = (ssd_kv.hot_slots() as usize).saturating_mul(page);
        if prompt_tokens == 0
            || prompt_tokens <= hot_tokens
            || prompt_tokens > self.context_window
            || prompt_tokens > ssd_kv.max_tokens() as usize
        {
            return false;
        }
        let num_qsa = ssd_kv.num_layers();
        if num_qsa == 0
            || (0..self.config.num_hidden_layers)
                .filter(|&i| !self.config.linear(i))
                .count()
                != num_qsa
        {
            return false;
        }
        let prompt_blocks = prompt_tokens.div_ceil(page);
        let total_slots = (num_qsa as u64).saturating_mul(u64::from(ssd_kv.hot_slots()));
        prompt_blocks > 0
            && (prompt_blocks as u64) <= total_slots
            && prompt_blocks.div_ceil(super::super::ssd_kv::SSD_KV_SLAB_BLOCKS)
                <= ssd_kv.total_slab_count()
    }

    /// Whether zero-extra-RAM layer-grouped SSD KV prefill is enabled and
    /// applicable for `tokens` on this decoder.
    pub(in super::super) fn can_use_ssd_kv_layer_prefill(&self, tokens: &[u32]) -> bool {
        if !self.history.is_empty() || self.capture_chunk_hidden != ChunkHiddenCapture::Off {
            return false;
        }
        let seq_id = self.active_ssd_seq_id();
        if !self.ssd_kv_layer_prefill_eligible_for(seq_id, tokens.len()) {
            return false;
        }
        let Some(ssd_kv) = &self.ssd_kv else {
            return false;
        };
        ssd_kv.slabs_needed_for_len(seq_id, tokens.len())
            <= ssd_kv.free_and_reclaimable_slab_count()
    }

    /// Zero-extra-RAM layer-grouped SSD KV prefill (MFlashKV §5 adapted for
    /// Apple Silicon unified memory).
    ///
    /// Returns `Ok(None)` without mutating decoder or `SsdKvPool` state when
    /// preconditions are not met or the swap volume lacks space for the
    /// temporary boundary file, allowing callers to fall back to standard
    /// chunk-first prefill.
    pub(in super::super) fn try_prefill_ssd_kv_layer_grouped(
        &mut self,
        tokens: &[u32],
        project_final: bool,
    ) -> Result<Option<MxArray>> {
        self.try_prefill_ssd_kv_layer_grouped_with_captures(tokens, project_final, &[])
    }

    /// Like [`Self::try_prefill_ssd_kv_layer_grouped`], also splitting chunks
    /// cleanly at each valid 1,024-token slab boundary in `capture_rows` and
    /// capturing complete per-layer recurrent [`super::super::prefix_state::Cell`]s
    /// into `self.last_layer_prefill_ssd_cells` for multi-seq prefix caching.
    pub(in super::super) fn try_prefill_ssd_kv_layer_grouped_with_captures(
        &mut self,
        tokens: &[u32],
        project_final: bool,
        capture_rows: &[usize],
    ) -> Result<Option<MxArray>> {
        if let Some(ssd_kv) = self.ssd_kv.as_mut()
            && !ssd_kv.is_gpu_faulted()
            && ssd_kv.check_writer_health().is_ok()
            && ssd_kv.is_layer_prefill_warm_incomplete()
        {
            let _ = ssd_kv.abort_layer_prefill();
        }
        if !self.can_use_ssd_kv_layer_prefill(tokens) {
            return Ok(None);
        }
        let prev_skip = self.hidden_taps_skip_before_row();
        let applied_auto_skip = if prev_skip.is_none()
            && let Some(keep) = self.hidden_taps_keep()
        {
            let cutoff = self
                .history
                .len()
                .saturating_add(tokens.len())
                .saturating_sub(keep);
            self.set_hidden_taps_skip_before_row(Some(cutoff));
            true
        } else {
            false
        };
        let result =
            self.try_prefill_ssd_kv_layer_grouped_inner(tokens, project_final, capture_rows);
        if applied_auto_skip {
            self.set_hidden_taps_skip_before_row(prev_skip);
        }
        result
    }

    fn try_prefill_ssd_kv_layer_grouped_inner(
        &mut self,
        tokens: &[u32],
        project_final: bool,
        capture_rows: &[usize],
    ) -> Result<Option<MxArray>> {
        let _cuda_graphs_guard = Self::cuda_prefill_graphs_guard(tokens.len() > 1);
        self.last_layer_prefill_ssd_cells.clear();
        let seq_id = self.active_ssd_seq_id();
        if self
            .ssd_kv
            .as_ref()
            .is_some_and(|pool| pool.active_seq_count() > 1)
        {
            self.abort_ssd_kv_prefetch();
            self.clear_ssd_kv_prefetch_for_seq(seq_id);
        } else {
            self.clear_ssd_kv_prefetch_history();
        }
        if tokens.iter().any(|&t| t as usize >= self.config.vocab_size) {
            return Err(Error::from_reason(
                "Qwen4 SSD KV layer prefill token id exceeds vocab_size",
            ));
        }
        if cfg!(target_os = "macos") {
            self.weights.check_forward_headroom()?;
        }
        self.check_cancelled()?;
        self.settle_cuda_pending_gdn()?;
        self.settle_metal_pending_gdn()?;

        let layers = self.config.num_hidden_layers;
        let page = super::super::ssd_kv::SSD_KV_PAGE_TOKENS;
        let prompt_blocks = tokens.len().div_ceil(page);
        let qsa_transformer_layers: Vec<usize> =
            (0..layers).filter(|&i| !self.config.linear(i)).collect();
        let num_qsa = qsa_transformer_layers.len();
        let (hot_slots, total_slots) = {
            let ssd_kv = self
                .ssd_kv
                .as_ref()
                .ok_or_else(|| Error::from_reason("Qwen4 SSD KV pool missing"))?;
            let hs = ssd_kv.hot_slots();
            (hs, (num_qsa as u64).saturating_mul(u64::from(hs)))
        };
        let planned_width = (total_slots / (prompt_blocks as u64)).min(num_qsa as u64) as usize;
        if planned_width == 0 {
            return Ok(None);
        }

        // Partition transformer layers into QSA-aligned groups of at most `planned_width` QSA layers.
        let mut groups: Vec<(usize, usize, usize, usize)> = Vec::new();
        let mut layer_start = 0usize;
        let mut qsa_start = 0usize;
        while qsa_start < num_qsa {
            let qsa_end = (qsa_start + planned_width).min(num_qsa);
            let layer_end = if qsa_end == num_qsa {
                layers
            } else {
                qsa_transformer_layers[qsa_end - 1] + 1
            };
            groups.push((layer_start, layer_end, qsa_start, qsa_end));
            layer_start = layer_end;
            qsa_start = qsa_end;
        }
        let num_groups = groups.len();

        // Compute fixed chunk boundaries shared across every group.
        // Unlike chunk-first SSD KV prefill, `prefill_window` holds all
        // `prompt_blocks`, so `chunk_size` does not need to clamp to `hot_slots * 4`.
        let mut chunk_size = self.prefill_slice_size().clamp(1, 4096);
        let budget = match (self.host_prefill_scratch, self.planned_scratch) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (Some(a), None) | (None, Some(a)) => Some(a),
            (None, None) => None,
        };
        if let Some(budget) = budget {
            chunk_size = chunk_size.min(super::super::memory::prefill_window_within_mode(
                &self.config,
                chunk_size,
                budget,
                tokens.len(),
                true,
            ));
        }
        if chunk_size >= page {
            chunk_size &= !(page - 1);
        }
        let mut chunks: Vec<(usize, usize)> = Vec::with_capacity(tokens.len().div_ceil(chunk_size));
        let mut pos = 0usize;
        while pos < tokens.len() {
            let end = (pos + chunk_size).min(tokens.len());
            chunks.push((pos, end));
            pos = end;
        }
        // Avoid a trailing 1-token chunk (which disables DirectIdentity) while
        // keeping every non-final boundary 4-token aligned.
        if chunks.len() >= 2 {
            let last_idx = chunks.len() - 1;
            let last_len = chunks[last_idx].1 - chunks[last_idx].0;
            let prev_len = chunks[last_idx - 1].1 - chunks[last_idx - 1].0;
            if last_len == 1 && prev_len >= 2 * page {
                chunks[last_idx - 1].1 -= page;
                chunks[last_idx].0 -= page;
            }
        }
        // Normalize requested 1,024-token slab prefix capture boundaries and
        // split any straddling chunk cleanly at each boundary (multiples of
        // 1,024 are automatically 4-token aligned).
        let slab_tokens = super::super::ssd_kv::SSD_KV_SLAB_TOKENS;
        let mut effective_captures: Vec<usize> = capture_rows
            .iter()
            .copied()
            .filter(|&row| {
                row >= slab_tokens && row < tokens.len() && row.is_multiple_of(slab_tokens)
            })
            .collect();
        effective_captures.sort_unstable();
        effective_captures.dedup();
        for &cap_row in &effective_captures {
            if let Some(pos_idx) = chunks.iter().position(|&(s, e)| s < cap_row && cap_row < e) {
                let (s, e) = chunks[pos_idx];
                chunks[pos_idx] = (s, cap_row);
                chunks.insert(pos_idx + 1, (cap_row, e));
            }
        }

        // Open the unlinked `F_NOCACHE` boundary file BEFORE mutating `SsdKvPool`
        // so low disk space falls back cleanly without disturbing Metal planes.
        let cols = self.config.hc_count * self.config.hidden_size;
        let extra_required_bytes = self
            .ssd_kv
            .as_ref()
            .ok_or_else(|| Error::from_reason("Qwen4 SSD KV pool missing"))?
            .required_swap_bytes();
        let mut boundary = if num_groups > 1 {
            let chunk_lens: Vec<usize> = chunks.iter().map(|&(s, e)| e - s).collect();
            match layer_boundary::LayerBoundaryFile::create(
                &chunk_lens,
                cols,
                extra_required_bytes,
            )? {
                Some(file) => Some(file),
                None => {
                    tracing::warn!(
                        "Qwen4Exp ssd_kv_layer_prefill: insufficient disk space for boundary hidden states + SSD KV swap; falling back to chunked prefill"
                    );
                    return Ok(None);
                }
            }
        } else {
            None
        };

        let entered_width = self
            .ssd_kv
            .as_mut()
            .ok_or_else(|| Error::from_reason("Qwen4 SSD KV pool missing"))?
            .enter_layer_prefill_for_seq(seq_id, tokens.len())?;
        let Some(width) = entered_width else {
            return Ok(None);
        };
        if width != planned_width {
            if let Some(ssd_kv) = &mut self.ssd_kv
                && let Err(abort_err) = ssd_kv.abort_layer_prefill_for_seq(seq_id)
            {
                tracing::warn!(
                    "Qwen4Exp ssd_kv_layer_prefill: abort_layer_prefill_for_seq failed on width mismatch: {abort_err}"
                );
            }
            return Err(Error::from_reason(format!(
                "Qwen4Exp ssd_kv_layer_prefill: entered width {width} != planned width {planned_width}"
            )));
        }

        if let Err(err) = self
            .ssd_kv
            .as_mut()
            .ok_or_else(|| Error::from_reason("Qwen4 SSD KV pool missing"))?
            .record_seq_tokens(seq_id, tokens)
        {
            if let Some(ssd_kv) = &mut self.ssd_kv
                && let Err(abort_err) = ssd_kv.abort_layer_prefill_for_seq(seq_id)
            {
                tracing::warn!(
                    "Qwen4Exp ssd_kv_layer_prefill: abort_layer_prefill_for_seq failed after record_seq_tokens error: {abort_err}"
                );
            }
            return Err(err);
        }

        let direct_identity_static_ok = !super::super::cuda_qwen4_fast_enabled()
            && self.weights.plan.direct
            && self.gguf()
            && self.weights.embedding_is_bf16()
            && self.verification.is_none()
            && self.device_routes.is_off()
            && super::device_routes::prefill_device_routes_eligible(
                &self.config,
                super::batch::prefill_moe_fused_enabled(),
                super::super::weights::residency::metal_nax_active(),
                true,
            )
            && crate::engine::persistence::compiled_forward_backend_available()
            && super::super::tf32_enabled();
        let mut direct_identity = if direct_identity_static_ok {
            match self.try_enable_layer_prefill_direct_identity(layers) {
                Ok(ready) => ready,
                Err(err) => {
                    if let Some(ssd_kv) = &mut self.ssd_kv
                        && let Err(abort_err) = ssd_kv.abort_layer_prefill_for_seq(seq_id)
                    {
                        tracing::warn!(
                            "Qwen4Exp ssd_kv_layer_prefill: abort_layer_prefill_for_seq failed after complete_device_readers error: {abort_err}"
                        );
                    }
                    self.reset();
                    return Err(err);
                }
            }
        } else {
            false
        };

        tracing::info!(
            "Qwen4Exp ssd_kv_layer_prefill: seq_id={} tokens={} blocks={} hot_slots={} groups={} width={} chunk_size={} chunks={} direct_identity={}",
            seq_id,
            tokens.len(),
            prompt_blocks,
            hot_slots,
            num_groups,
            width,
            chunk_size,
            chunks.len(),
            direct_identity,
        );

        let started = std::time::Instant::now();
        let hc = self.config.hc_count as i32;
        let hidden_size = self.config.hidden_size as i64;
        let submit_span = self.decode_submit_span();
        const LARGE_RAM_BYTES: u64 = 64u64 << 30;
        let tight_memory =
            self.weights.plan.budget > 0 && self.weights.plan.budget < LARGE_RAM_BYTES;
        let can_async_ple = !self.in_mtp()
            && ((self.gguf() && self.weights.can_direct_inline(ple::GGUF_PLE_KEY))
                || (!self.gguf() && self.can_async_safe_ple()));
        let carry_next_norm = super::super::cuda_qwen4_fast_enabled()
            || (self.gguf() && crate::engine::persistence::compiled_forward_backend_available());
        let embedding_key = self.embed_key();

        // Preserve per-chunk `HiddenTaps` state across layer groups so DFlash2
        // captures exact taps for the draft sliding-window tail chunks.
        let mut chunk_taps: Vec<Option<(Vec<Option<MxArray>>, bool)>> =
            if self.hidden_taps.is_some() {
                let mut v = Vec::with_capacity(chunks.len());
                for &(c_start, c_end) in &chunks {
                    self.begin_taps_for_range(c_start, c_end);
                    v.push(self.pause_taps());
                }
                v
            } else {
                vec![None; chunks.len()]
            };

        let fp32_opt_out = super::prefix_state_fp32_enabled();
        let mut captured_layers: Vec<(usize, Vec<Option<super::super::prefix_state::LayerCell>>)> =
            effective_captures
                .iter()
                .map(|&row| (row, (0..layers).map(|_| None).collect()))
                .collect();
        let grid_for_cells = self.prefill_slice_size();

        let result = self.count_prefill(|decoder| -> Result<MxArray> {
            let cancel_flag = decoder.cancelled.clone();
            let mut final_logits: Option<MxArray> = None;

            for (g_idx, &(layer_start, layer_end, qsa_start, qsa_end)) in groups.iter().enumerate()
            {
                let is_first_group = g_idx == 0;
                let is_last_group = g_idx + 1 == num_groups;
                let group_has_ple = (layer_start..layer_end)
                    .any(|i| decoder.config.ple_layer_ids.contains(&(i + 1)));
                let group_last_ple_prev = decoder
                    .config
                    .ple_layer_ids
                    .iter()
                    .filter_map(|&l| l.checked_sub(1))
                    .filter(|&i| i >= layer_start && i < layer_end)
                    .max();

                decoder.history.clear();
                decoder.next_chunk_ple = None;
                let mut prev_final_eval: Option<Vec<MxArray>> = None;

                let overlap_next_read =
                    cfg!(not(target_os = "macos")) && !is_first_group && !is_last_group;
                let mut preloaded_stream: Option<MxArray> =
                    if overlap_next_read && !chunks.is_empty() {
                        let next_c = (1 < chunks.len()).then_some(1);
                        Some(
                            boundary
                                .as_mut()
                                .ok_or_else(|| {
                                    Error::from_reason(
                                        "Qwen4 SSD KV layer prefill missing boundary file",
                                    )
                                })?
                                .read_chunk_and_prefetch(0, next_c)?,
                        )
                    } else {
                        if !is_first_group
                            && !chunks.is_empty()
                            && let Some(bf) = boundary.as_mut()
                        {
                            bf.prefetch_chunk(0)?;
                        }
                        None
                    };

                for (c_idx, &(c_start, c_end)) in chunks.iter().enumerate() {
                    decoder.check_cancelled()?;
                    if !direct_identity
                        && direct_identity_static_ok
                        && decoder.try_enable_layer_prefill_direct_identity(layers)?
                    {
                        direct_identity = true;
                        tracing::info!(
                            "Qwen4Exp ssd_kv_layer_prefill: DirectFill completed mid-prefill (group={}/{}, chunk={}/{}); switching to direct_identity=true",
                            g_idx + 1,
                            num_groups,
                            c_idx + 1,
                            chunks.len(),
                        );
                    }
                    let chunk_tokens = &tokens[c_start..c_end];
                    let next_chunk_tokens = chunks
                        .get(c_idx + 1)
                        .map_or(&[][..], |&(ns, ne)| &tokens[ns..ne]);
                    let chunk_len = chunk_tokens.len();

                    decoder.paged_chunk_start = c_start;
                    decoder.rotary_tables.get_mut().clear();
                    *decoder.rotary_cos_sin_cache.borrow_mut() = None;
                    *decoder.sparse_qsa_meta_cache.borrow_mut() = None;

                    let mut stream = if is_first_group {
                        let token_rows: Vec<usize> =
                            chunk_tokens.iter().map(|&t| t as usize).collect();
                        if !can_async_ple {
                            decoder.prefetch_current_window_rows(chunk_tokens, true)?;
                        } else {
                            decoder
                                .weights
                                .prefetch_table_rows(&embedding_key, &token_rows)?;
                        }
                        let emb = if chunk_len > 1 {
                            decoder
                                .weights
                                .lookup_rows(&embedding_key, &token_rows)?
                                .reshape(&[1, chunk_len as i64, hidden_size])?
                        } else {
                            decoder.embed_token(chunk_tokens[0])?
                        };
                        MxArray::tile(&emb, &[1, 1, hc])?
                    } else {
                        if group_has_ple && !can_async_ple {
                            decoder.prefetch_current_window_rows(chunk_tokens, false)?;
                        }
                        if let Some(pre) = preloaded_stream.take() {
                            pre
                        } else {
                            let next_c = (c_idx + 1 < chunks.len()).then_some(c_idx + 1);
                            boundary
                                .as_mut()
                                .ok_or_else(|| {
                                    Error::from_reason(
                                        "Qwen4 SSD KV layer prefill missing boundary file",
                                    )
                                })?
                                .read_chunk_and_prefetch(c_idx, next_c)?
                        }
                    };

                    decoder.resume_taps(chunk_taps[c_idx].take());

                    let use_direct = direct_identity && chunk_len >= 2;
                    if use_direct {
                        decoder.device_routes = DeviceRouteMode::DirectIdentity;
                    }
                    let pass = GroupPass {
                        base: c_start,
                        async_window: (use_direct || chunk_len > 8)
                            && decoder.async_device_prefill(),
                        submit_span,
                        defer_final: true,
                        metal_paced: false,
                    };

                    let mut carried_norm: Option<hyper::CarriedHc> = None;
                    let mut pending_ple: Option<ple::PendingPleBatch> = None;
                    let layer_loop_res = (|| -> Result<()> {
                        for i in layer_start..layer_end {
                            decoder.check_cancelled()?;
                            if can_async_ple
                                && decoder.ple_meta_for(i + 1).is_some()
                                && let Some(batch) = decoder
                                    .take_or_begin_async_ple_prefill(&[i + 1], chunk_tokens)?
                            {
                                match pending_ple.as_mut() {
                                    Some(existing) => existing.extend(batch),
                                    None => pending_ple = Some(batch),
                                }
                            }
                            let mut cache = std::mem::take(&mut decoder.caches[i]);
                            let carried_in = if carry_next_norm {
                                carried_norm.take()
                            } else {
                                None
                            };
                            let (after_attn, carried_mlp, mixed_tap) = decoder
                                .attention_matrix_for_mlp_with_norm(
                                    &stream,
                                    chunk_tokens,
                                    i,
                                    &mut cache,
                                    true,
                                    carried_in,
                                    pending_ple.as_mut(),
                                )?;
                            if let Some(mixed) = mixed_tap {
                                decoder.tap_layer_mix(i, &mixed)?;
                            }
                            let ple_ready = match pending_ple.as_ref() {
                                Some(batch) if batch.has_layer(i + 1) => {
                                    !batch.has_unfinished_for_layer(i + 1)
                                }
                                _ => decoder.weights.pinned_ple_bytes() > 0,
                            };
                            let mid_eval_boundary = tight_memory
                                && use_direct
                                && (i - layer_start + 1).is_multiple_of(4)
                                && i + 1 < layer_end;
                            let fuse_next =
                                carry_next_norm && (i + 1 < layer_end) && !mid_eval_boundary;
                            let (next_stream, next_norm) = decoder.mlp_matrix_for_attention_next(
                                &after_attn,
                                i,
                                carried_mlp,
                                fuse_next,
                                false,
                                ple_ready,
                            )?;
                            stream = next_stream;
                            if fuse_next {
                                carried_norm = next_norm;
                            }
                            decoder.write_window_kv(i, &mut cache, chunk_len, c_start, pass)?;
                            if pending_ple
                                .as_ref()
                                .is_some_and(ple::PendingPleBatch::is_empty)
                            {
                                pending_ple = None;
                            }
                            decoder.tap_layer(i, std::slice::from_ref(&stream))?;
                            decoder.caches[i] = cache;
                            if mid_eval_boundary {
                                let mid_ssd_writes = decoder
                                    .ssd_kv
                                    .as_ref()
                                    .map(super::super::ssd_kv::SsdKvPool::pending_gpu_write_arrays)
                                    .unwrap_or_default();
                                let mut mid_refs: Vec<&MxArray> = Vec::new();
                                mid_refs.push(&stream);
                                for c in &decoder.caches[layer_start..=i] {
                                    for arr in c.arrays() {
                                        if !arr.is_available() {
                                            mid_refs.push(arr);
                                        }
                                    }
                                }
                                mid_refs.extend(mid_ssd_writes.iter());
                                if let Err(err) = MxArray::eval_arrays_with_context(
                                    &mid_refs,
                                    "qwen4::ssd_kv::layer_prefill_mid",
                                ) {
                                    if let Some(ssd_kv) = decoder.ssd_kv.as_mut() {
                                        ssd_kv.latch_gpu_fault(&err);
                                    }
                                    return Err(err);
                                }
                                if let Some(ssd_kv) = decoder.ssd_kv.as_mut() {
                                    ssd_kv.mark_pending_gpu_writes_submitted();
                                }
                                if crate::array::memory::cache_memory_bytes() > (256u64 << 20) {
                                    crate::array::memory::clear_cache();
                                }
                            }

                            if group_last_ple_prev == Some(i) && !next_chunk_tokens.is_empty() {
                                let mut ple_armed = false;
                                if can_async_ple {
                                    match decoder.arm_next_chunk_ple(chunk_tokens, next_chunk_tokens)
                                    {
                                        Ok(armed) => ple_armed = armed,
                                        Err(err) => {
                                            tracing::warn!(
                                                "Qwen4 layer prefill next-chunk PLE prefetch failed ({err}); continuing"
                                            );
                                        }
                                    }
                                }
                                if ple_armed {
                                    if is_first_group {
                                        decoder.prefetch_token_embd_rows(next_chunk_tokens)?;
                                    }
                                } else {
                                    decoder.prefetch_next_window_rows(
                                        chunk_tokens,
                                        next_chunk_tokens,
                                        is_first_group,
                                    )?;
                                }
                            }
                        }
                        Ok(())
                    })();
                    decoder.device_routes = DeviceRouteMode::Off;
                    layer_loop_res?;

                    let ssd_writes = decoder
                        .ssd_kv
                        .as_ref()
                        .map(super::super::ssd_kv::SsdKvPool::pending_gpu_write_arrays)
                        .unwrap_or_default();

                    if !is_last_group {
                        let paused_taps = decoder.pause_taps();
                        let mut eval_refs: Vec<&MxArray> = Vec::new();
                        eval_refs.push(&stream);
                        for c in &decoder.caches[layer_start..layer_end] {
                            eval_refs.extend(c.arrays());
                        }
                        eval_refs.extend(ssd_writes.iter());
                        if let Some((ref running, skipped)) = paused_taps
                            && !skipped
                        {
                            for arr in running.iter().flatten() {
                                if !arr.is_available() {
                                    eval_refs.push(arr);
                                }
                            }
                        }
                        if overlap_next_read && c_idx + 1 < chunks.len() {
                            // Launch chunk `c_idx` on GPU asynchronously so the dedicated
                            // reader worker + pooled CUDA H2D upload of chunk `c_idx + 1`
                            // overlap 100% with GPU compute of chunk `c_idx`.
                            if let Err(err) = MxArray::async_eval_arrays_with_context(
                                &eval_refs,
                                "qwen4::ssd_kv::layer_prefill_chunk",
                            ) {
                                if let Some(ssd_kv) = decoder.ssd_kv.as_mut() {
                                    ssd_kv.latch_gpu_fault(&err);
                                }
                                return Err(err);
                            }
                            if let Some(ssd_kv) = decoder.ssd_kv.as_mut() {
                                ssd_kv.mark_pending_gpu_writes_submitted();
                            }
                            decoder.check_cancelled()?;
                            let next_next_c = (c_idx + 2 < chunks.len()).then_some(c_idx + 2);
                            preloaded_stream = Some(
                                boundary
                                    .as_mut()
                                    .ok_or_else(|| {
                                        Error::from_reason(
                                            "Qwen4 SSD KV layer prefill missing boundary file",
                                        )
                                    })?
                                    .read_chunk_and_prefetch(c_idx + 1, next_next_c)?,
                            );
                            if let Err(err) = MxArray::eval_arrays_with_context(
                                &eval_refs,
                                "qwen4::ssd_kv::layer_prefill_chunk_wait",
                            ) {
                                if let Some(ssd_kv) = decoder.ssd_kv.as_mut() {
                                    ssd_kv.latch_gpu_fault(&err);
                                }
                                return Err(err);
                            }
                        } else {
                            if let Err(err) = MxArray::eval_arrays_with_context(
                                &eval_refs,
                                "qwen4::ssd_kv::layer_prefill_chunk",
                            ) {
                                if let Some(ssd_kv) = decoder.ssd_kv.as_mut() {
                                    ssd_kv.latch_gpu_fault(&err);
                                }
                                return Err(err);
                            }
                            if let Some(ssd_kv) = decoder.ssd_kv.as_mut() {
                                ssd_kv.mark_pending_gpu_writes_submitted();
                            }
                        }
                        boundary
                            .as_mut()
                            .ok_or_else(|| {
                                Error::from_reason(
                                    "Qwen4 SSD KV layer prefill missing boundary file",
                                )
                            })?
                            .write_chunk(c_idx, &stream)?;
                        drop(stream);
                        chunk_taps[c_idx] = paused_taps;
                    } else {
                        decoder.finish_taps(c_start)?;
                        let is_final_chunk = c_idx + 1 == chunks.len();
                        if !is_final_chunk {
                            let mut curr_eval: Vec<MxArray> = Vec::new();
                            for c in &decoder.caches[layer_start..layer_end] {
                                curr_eval.extend(c.arrays().cloned());
                            }
                            curr_eval.extend(ssd_writes);
                            if let Some(taps) = &decoder.hidden_taps {
                                for arr in taps.last_pass_arrays() {
                                    if !arr.is_available() {
                                        curr_eval.push(arr.clone());
                                    }
                                }
                            }
                            if tight_memory {
                                if !curr_eval.is_empty() || decoder.ssd_kv.is_some() {
                                    if let Some(ssd_kv) = decoder.ssd_kv.as_ref() {
                                        curr_eval.extend(ssd_kv.pending_gpu_reader_arrays());
                                    }
                                    if !curr_eval.is_empty() {
                                        let refs: Vec<&MxArray> = curr_eval.iter().collect();
                                        if let Err(err) = MxArray::eval_arrays_with_context(
                                            &refs,
                                            "qwen4::ssd_kv::layer_prefill_final_chunk",
                                        ) {
                                            if let Some(ssd_kv) = decoder.ssd_kv.as_mut() {
                                                ssd_kv.latch_gpu_fault(&err);
                                            }
                                            return Err(err);
                                        }
                                    }
                                }
                                if let Some(ssd_kv) = decoder.ssd_kv.as_mut() {
                                    ssd_kv.mark_pending_gpu_writes_submitted();
                                }
                                if crate::array::memory::cache_memory_bytes() > (256u64 << 20) {
                                    crate::array::memory::clear_cache();
                                }
                            } else {
                                if !curr_eval.is_empty() {
                                    let refs: Vec<&MxArray> = curr_eval.iter().collect();
                                    if let Err(err) = MxArray::async_eval_arrays_with_context(
                                        &refs,
                                        "qwen4::ssd_kv::layer_prefill_final_chunk",
                                    ) {
                                        if let Some(ssd_kv) = decoder.ssd_kv.as_mut() {
                                            ssd_kv.latch_gpu_fault(&err);
                                        }
                                        return Err(err);
                                    }
                                }
                                if let Some(ssd_kv) = decoder.ssd_kv.as_mut() {
                                    ssd_kv.mark_pending_gpu_writes_submitted();
                                }
                                if let Some(prev) = prev_final_eval.replace(curr_eval)
                                    && !prev.is_empty()
                                {
                                    let prev_refs: Vec<&MxArray> = prev.iter().collect();
                                    if let Err(err) = MxArray::eval_arrays_with_context(
                                        &prev_refs,
                                        "qwen4::ssd_kv::layer_prefill_prev_chunk",
                                    ) {
                                        if let Some(ssd_kv) = decoder.ssd_kv.as_mut() {
                                            ssd_kv.latch_gpu_fault(&err);
                                        }
                                        return Err(err);
                                    }
                                }
                            }
                        } else {
                            let n = chunk_len as i64;
                            let last_hidden = stream.slice_axis(1, n - 1, n)?;
                            let (mixed, _) = decoder.hyper_rows_output(&last_hidden, None)?;
                            let out = if project_final {
                                decoder.lm_head_linear(&mixed)?
                            } else {
                                mixed
                            };
                            let mut completed: Vec<&MxArray> = vec![&out];
                            if let Some(ref prev) = prev_final_eval {
                                completed.extend(prev.iter());
                            }
                            for c in &decoder.caches[layer_start..layer_end] {
                                completed.extend(c.arrays());
                            }
                            completed.extend(ssd_writes.iter());
                            if let Some(taps) = &decoder.hidden_taps {
                                completed.extend(taps.last_pass_arrays().iter());
                            }
                            if let Err(err) = MxArray::eval_arrays_with_context(
                                &completed,
                                "qwen4::ssd_kv::layer_prefill_logits",
                            ) {
                                if let Some(ssd_kv) = decoder.ssd_kv.as_mut() {
                                    ssd_kv.latch_gpu_fault(&err);
                                }
                                return Err(err);
                            }
                            if let Some(ssd_kv) = decoder.ssd_kv.as_mut() {
                                ssd_kv.mark_pending_gpu_writes_submitted();
                            }
                            final_logits = Some(out);
                        }
                    }

                    if let Some(cap_idx) = effective_captures.iter().position(|&r| r == c_end) {
                        // Snapshot this group's layers (`layer_start..layer_end`)
                        // at exact boundary `c_end` BEFORE the next chunk mutates
                        // `decoder.caches[layer_start..layer_end]`. Because every
                        // group partitions `0..layers` disjointly, by the end of
                        // `is_last_group` every slot `0..layers` holds the exact
                        // recurrent/conv/PLE/index_blocks state at `c_end`.
                        let mut group_cells: Vec<(usize, super::super::prefix_state::LayerCell)> =
                            Vec::with_capacity(layer_end - layer_start);
                        let mut all_ok = true;
                        for (offset, cache) in
                            decoder.caches[layer_start..layer_end].iter().enumerate()
                        {
                            let i = layer_start + offset;
                            match Self::layer_cell_from_cache(cache, fp32_opt_out)? {
                                Some(lc) => group_cells.push((i, lc)),
                                None => {
                                    all_ok = false;
                                    break;
                                }
                            }
                        }
                        if all_ok {
                            let eval_cell_refs: Vec<&MxArray> = group_cells
                                .iter()
                                .flat_map(|(_, lc)| lc.arrays())
                                .collect();
                            if !eval_cell_refs.is_empty()
                                && let Err(err) = MxArray::eval_arrays_with_context(
                                    &eval_cell_refs,
                                    "qwen4::ssd_kv::layer_prefill_cell",
                                )
                            {
                                if let Some(ssd_kv) = decoder.ssd_kv.as_mut() {
                                    ssd_kv.latch_gpu_fault(&err);
                                }
                                return Err(err);
                            }
                            for (i, lc) in group_cells {
                                captured_layers[cap_idx].1[i] = Some(lc);
                            }
                        }
                    }

                    decoder.history.extend_from_slice(chunk_tokens);
                }

                decoder.next_chunk_ple = None;
                decoder.check_cancelled()?;
                decoder
                    .ssd_kv
                    .as_mut()
                    .ok_or_else(|| Error::from_reason("Qwen4 SSD KV pool missing"))?
                    .flush_layer_prefill_group(
                        qsa_start,
                        qsa_end,
                        prompt_blocks,
                        cancel_flag.as_deref(),
                    )?;
                if tight_memory {
                    crate::array::memory::clear_cache();
                }

                if is_last_group {
                    decoder.check_cancelled()?;
                    // Release boundary disk space before warming normal hot slots.
                    boundary = None;
                    decoder
                        .ssd_kv
                        .as_mut()
                        .ok_or_else(|| Error::from_reason("Qwen4 SSD KV pool missing"))?
                        .exit_layer_prefill_and_warm(prompt_blocks, cancel_flag.as_deref())?;
                } else if let Some(bf) = boundary.as_mut() {
                    bf.finish_group()?;
                }
            }

            decoder.check_cancelled()?;
            final_logits.ok_or_else(|| {
                Error::from_reason("Qwen4 SSD KV layer prefill produced no final logits")
            })
        });

        self.device_routes = DeviceRouteMode::Off;
        self.rotary_tables.get_mut().clear();
        *self.rotary_cos_sin_cache.borrow_mut() = None;
        *self.sparse_qsa_meta_cache.borrow_mut() = None;
        self.next_chunk_ple = None;
        drop(boundary);

        match result {
            Ok(logits) => {
                for (row, layer_opts) in captured_layers {
                    if let Some(complete_layers) =
                        layer_opts.into_iter().collect::<Option<Vec<_>>>()
                        && complete_layers.len() == layers
                    {
                        self.last_layer_prefill_ssd_cells.push((
                            row,
                            super::super::prefix_state::Cell {
                                grid: grid_for_cells,
                                layers: complete_layers,
                                draft: None,
                                is_media: false,
                                rope_delta: 0,
                                media_digests: Vec::new(),
                                media_prompt_len: 0,
                                media_splits_image: false,
                            },
                        ));
                    }
                }
                self.observe_pass(tokens.len(), started.elapsed());
                tracing::info!(
                    "Qwen4Exp ssd_kv_layer_prefill: finished {} tokens in {:.2}s",
                    tokens.len(),
                    started.elapsed().as_secs_f64(),
                );
                Ok(Some(logits))
            }
            Err(err) => {
                self.last_layer_prefill_ssd_cells.clear();
                self.clear_prefill_ckpt();
                if let Some(ssd_kv) = &mut self.ssd_kv {
                    if let Err(abort_err) = ssd_kv.abort_layer_prefill_for_seq(seq_id) {
                        tracing::warn!(
                            "Qwen4Exp ssd_kv_layer_prefill: abort_layer_prefill_for_seq failed during cleanup: {abort_err}"
                        );
                    }
                } else {
                    super::super::paged::synchronize_gpu_streams();
                }
                self.reset();
                Err(err)
            }
        }
    }

    /// Run zero-extra-RAM layer-grouped SSD KV prefill directly (returning an
    /// error if the decoder is not eligible).
    pub fn prefill_ssd_kv_layer_grouped(
        &mut self,
        tokens: &[u32],
        project_final: bool,
    ) -> Result<MxArray> {
        let prev_capture = self.set_capture_chunk_hidden(ChunkHiddenCapture::Off);
        let result = self.try_prefill_ssd_kv_layer_grouped(tokens, project_final);
        self.set_capture_chunk_hidden(prev_capture);
        result?.ok_or_else(|| {
            Error::from_reason(
                "Qwen4 SSD KV layer-grouped prefill is not eligible for this decoder/prompt",
            )
        })
    }
}

mod layer_boundary {
    use std::fs::File;
    #[cfg(not(target_os = "windows"))]
    use std::fs::OpenOptions;
    use std::io;
    #[cfg(not(unix))]
    use std::path::PathBuf;
    #[cfg(not(target_os = "macos"))]
    use std::sync::mpsc;
    #[cfg(not(target_os = "macos"))]
    use std::thread::{self, JoinHandle};

    use napi::{Error, Result};
    use uuid::Uuid;

    use crate::array::{DType, MxArray};

    /// 16 KiB direct I/O alignment for `F_NOCACHE` on Apple Silicon and
    /// page-aligned chunk offsets on all platforms.
    const IO_ALIGN: usize = 16 * 1024;
    /// Maximum host bounce buffer (`16 MiB`) on Apple Silicon unified memory,
    /// guaranteeing O(1) RAM overhead on macOS.
    #[cfg(target_os = "macos")]
    const MAX_BOUNCE_BYTES: usize = 16 * 1024 * 1024;

    #[cfg(target_os = "macos")]
    const fn gcd_usize(mut a: usize, mut b: usize) -> usize {
        while b != 0 {
            let t = a % b;
            a = b;
            b = t;
        }
        a
    }

    #[cfg(target_os = "macos")]
    struct AlignedBounceBuf {
        ptr: std::ptr::NonNull<u8>,
        layout: std::alloc::Layout,
    }

    #[cfg(target_os = "macos")]
    impl AlignedBounceBuf {
        fn new(bytes: usize) -> Result<Self> {
            let aligned = bytes.max(IO_ALIGN).next_multiple_of(IO_ALIGN);
            let layout = std::alloc::Layout::from_size_align(aligned, IO_ALIGN)
                .map_err(|e| Error::from_reason(format!("AlignedBounceBuf layout: {e}")))?;
            // SAFETY: `aligned >= IO_ALIGN > 0` and `IO_ALIGN` is a power of two.
            let raw = unsafe { std::alloc::alloc_zeroed(layout) };
            let ptr = std::ptr::NonNull::new(raw).ok_or_else(|| {
                Error::from_reason(format!(
                    "AlignedBounceBuf allocation failed ({aligned} bytes)"
                ))
            })?;
            Ok(Self { ptr, layout })
        }

        fn len(&self) -> usize {
            self.layout.size()
        }

        fn as_mut_slice(&mut self) -> &mut [u8] {
            // SAFETY: `self.ptr` is uniquely owned and valid for `self.layout.size()` bytes.
            unsafe { std::slice::from_raw_parts_mut(self.ptr.as_ptr(), self.layout.size()) }
        }
    }

    #[cfg(target_os = "macos")]
    impl Drop for AlignedBounceBuf {
        fn drop(&mut self) {
            // SAFETY: `self.ptr` was allocated with `self.layout` in `AlignedBounceBuf::new`.
            unsafe {
                std::alloc::dealloc(self.ptr.as_ptr(), self.layout);
            }
        }
    }

    fn pwrite_all(file: &mut File, offset: u64, src: &[u8]) -> io::Result<()> {
        #[cfg(unix)]
        {
            use std::os::unix::fs::FileExt;
            let mut written = 0usize;
            while written < src.len() {
                match file.write_at(&src[written..], offset + written as u64) {
                    Ok(0) => {
                        return Err(io::Error::new(
                            io::ErrorKind::WriteZero,
                            "LayerBoundaryFile pwrite returned 0 bytes",
                        ));
                    }
                    Ok(n) => written += n,
                    Err(ref e) if e.kind() == io::ErrorKind::Interrupted => continue,
                    Err(e) => return Err(e),
                }
            }
            Ok(())
        }
        #[cfg(not(unix))]
        {
            use std::io::{Seek, SeekFrom, Write};
            file.seek(SeekFrom::Start(offset))?;
            file.write_all(src)
        }
    }

    fn pread_exact(file: &mut File, offset: u64, dst: &mut [u8]) -> io::Result<()> {
        #[cfg(unix)]
        {
            use std::os::unix::fs::FileExt;
            let mut read = 0usize;
            while read < dst.len() {
                match file.read_at(&mut dst[read..], offset + read as u64) {
                    Ok(0) => {
                        return Err(io::Error::new(
                            io::ErrorKind::UnexpectedEof,
                            format!(
                                "LayerBoundaryFile short pread at offset {offset}: got {read} < {}",
                                dst.len()
                            ),
                        ));
                    }
                    Ok(n) => read += n,
                    Err(ref e) if e.kind() == io::ErrorKind::Interrupted => continue,
                    Err(e) => return Err(e),
                }
            }
            Ok(())
        }
        #[cfg(not(unix))]
        {
            use std::io::{Read, Seek, SeekFrom};
            file.seek(SeekFrom::Start(offset))?;
            file.read_exact(dst)
        }
    }

    #[cfg(not(target_os = "macos"))]
    enum WriteCmd {
        Write {
            chunk_idx: usize,
            offset: u64,
            byte_len: usize,
            buf: Vec<u16>,
        },
        Flush,
        Shutdown,
    }

    #[cfg(not(target_os = "macos"))]
    enum ReadCmd {
        Prefetch {
            chunk_idx: usize,
            offset: u64,
            byte_len: usize,
            buf: Vec<u16>,
        },
        Shutdown,
    }

    #[cfg(not(target_os = "macos"))]
    fn run_write_worker(
        mut file: File,
        cmd_rx: mpsc::Receiver<WriteCmd>,
        write_done_tx: mpsc::Sender<std::result::Result<Vec<u16>, String>>,
        flush_done_tx: mpsc::Sender<()>,
    ) {
        while let Ok(cmd) = cmd_rx.recv() {
            match cmd {
                WriteCmd::Write {
                    chunk_idx,
                    offset,
                    byte_len,
                    buf,
                } => {
                    let res = write_u16_chunk(&mut file, offset, byte_len, &buf).map_err(|e| {
                        format!(
                            "LayerBoundaryFile::write_chunk: pwrite failed (chunk={chunk_idx}, offset={offset}): {e}"
                        )
                    });
                    let msg = res.map(|()| buf);
                    if write_done_tx.send(msg).is_err() {
                        break;
                    }
                }
                WriteCmd::Flush => {
                    if flush_done_tx.send(()).is_err() {
                        break;
                    }
                }
                WriteCmd::Shutdown => break,
            }
        }
        // Explicitly drop `file` before worker exit so Windows
        // `FILE_FLAG_DELETE_ON_CLOSE` releases this handle before `join()` returns.
        drop(file);
    }

    #[cfg(not(target_os = "macos"))]
    fn run_read_worker(
        mut file: File,
        cmd_rx: mpsc::Receiver<ReadCmd>,
        read_done_tx: mpsc::Sender<(usize, std::result::Result<Vec<u16>, String>)>,
    ) {
        while let Ok(cmd) = cmd_rx.recv() {
            match cmd {
                ReadCmd::Prefetch {
                    chunk_idx,
                    offset,
                    byte_len,
                    mut buf,
                } => {
                    let res = read_u16_chunk(&mut file, offset, byte_len, &mut buf).map_err(|e| {
                        format!(
                            "LayerBoundaryFile::read_chunk: pread failed (chunk={chunk_idx}, offset={offset}): {e}"
                        )
                    });
                    let msg = res.map(|()| buf);
                    if read_done_tx.send((chunk_idx, msg)).is_err() {
                        break;
                    }
                }
                ReadCmd::Shutdown => break,
            }
        }
        // Explicitly drop `file` before worker exit so Windows
        // `FILE_FLAG_DELETE_ON_CLOSE` releases this handle before `join()` returns.
        drop(file);
    }

    #[cfg(all(not(target_os = "macos"), windows))]
    fn open_independent_read_handle(primary: &File) -> io::Result<File> {
        use std::os::windows::io::{AsRawHandle, FromRawHandle};
        use windows_sys::Win32::Foundation::INVALID_HANDLE_VALUE;
        use windows_sys::Win32::Storage::FileSystem::{
            FILE_GENERIC_READ, FILE_SHARE_DELETE, FILE_SHARE_READ, FILE_SHARE_WRITE, ReOpenFile,
        };
        // Re-open an independent read-only handle bound directly to the live
        // kernel file object (immune to path re-resolution/TOCTOU). Include
        // `FILE_SHARE_WRITE` because `primary` holds `GENERIC_WRITE`.
        // SAFETY: `primary.as_raw_handle()` is a live Win32 file handle for the
        // duration of this call.
        let raw = unsafe {
            ReOpenFile(
                primary.as_raw_handle() as _,
                FILE_GENERIC_READ,
                FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                0,
            )
        };
        if raw.is_null() || raw == INVALID_HANDLE_VALUE {
            return Err(io::Error::last_os_error());
        }
        // SAFETY: `raw` is a fresh owned Win32 file handle returned by `ReOpenFile`.
        Ok(unsafe { File::from_raw_handle(raw as _) })
    }

    #[cfg(all(not(target_os = "macos"), unix))]
    fn open_independent_read_handle(primary: &File) -> io::Result<File> {
        primary.try_clone()
    }

    #[cfg(all(not(target_os = "macos"), not(unix), not(windows)))]
    fn open_independent_read_handle(path: &std::path::Path) -> io::Result<File> {
        OpenOptions::new().read(true).open(path)
    }

    #[cfg(not(target_os = "macos"))]
    fn write_u16_chunk(
        file: &mut File,
        offset: u64,
        byte_len: usize,
        buf: &[u16],
    ) -> io::Result<()> {
        debug_assert!(std::mem::size_of_val(buf) >= byte_len);
        #[cfg(target_endian = "little")]
        {
            // SAFETY: `buf` is a live slice of `u16` with `buf.len() * 2 >= byte_len`,
            // and little-endian native `u16` layout matches little-endian BF16 bytes.
            let bytes = unsafe { std::slice::from_raw_parts(buf.as_ptr().cast::<u8>(), byte_len) };
            pwrite_all(file, offset, bytes)
        }
        #[cfg(not(target_endian = "little"))]
        {
            let mut tmp = Vec::with_capacity(byte_len);
            for &w in &buf[..byte_len / 2] {
                tmp.extend_from_slice(&w.to_le_bytes());
            }
            pwrite_all(file, offset, &tmp)
        }
    }

    #[cfg(not(target_os = "macos"))]
    fn read_u16_chunk(
        file: &mut File,
        offset: u64,
        byte_len: usize,
        buf: &mut [u16],
    ) -> io::Result<()> {
        debug_assert!(std::mem::size_of_val(buf) >= byte_len);
        #[cfg(target_endian = "little")]
        {
            // SAFETY: `buf` is uniquely owned with `buf.len() * 2 >= byte_len`, and
            // every arbitrary byte pattern is a valid `u16` value.
            let bytes =
                unsafe { std::slice::from_raw_parts_mut(buf.as_mut_ptr().cast::<u8>(), byte_len) };
            pread_exact(file, offset, bytes)
        }
        #[cfg(not(target_endian = "little"))]
        {
            let mut tmp = vec![0u8; byte_len];
            pread_exact(file, offset, &mut tmp)?;
            for (dst, chunk) in buf[..byte_len / 2].iter_mut().zip(tmp.chunks_exact(2)) {
                *dst = u16::from_le_bytes([chunk[0], chunk[1]]);
            }
            Ok(())
        }
    }

    #[cfg(not(target_os = "macos"))]
    fn upload_bf16_host_slice(words: &[u16], shape: &[i64]) -> Result<MxArray> {
        let byte_len = std::mem::size_of_val(words);
        #[cfg(target_endian = "little")]
        if crate::accelerator::active_backend() == crate::accelerator::ActiveBackend::CudaGpu
            && byte_len > 8
        {
            // SAFETY: `words` is a live little-endian slice of `words.len()` BF16
            // elements (`byte_len == words.len() * 2`), `shape` has `shape.len()`
            // dimensions whose product equals `words.len()`, and `sync_after_copy = true`
            // waits only on the isolated `cuda_alloc_stream()` copy event (never MLX's
            // compute stream), so `words` can be recycled immediately upon return.
            let handle = unsafe {
                mlx_sys::mlx_array_from_host_bytes_cuda_pooled(
                    words.as_ptr().cast::<std::ffi::c_void>(),
                    byte_len,
                    shape.as_ptr(),
                    shape.len(),
                    DType::BFloat16 as i32,
                    true,
                )
            };
            if !handle.is_null() {
                return MxArray::from_handle(handle, "layer_boundary_cuda_upload");
            }
        }
        MxArray::from_bfloat16(words, shape)
    }

    /// Unlinked `0o600` (or Windows private `FILE_FLAG_DELETE_ON_CLOSE`)
    /// boundary hidden-state file.
    ///
    /// - On macOS unified memory: `F_NOCACHE=1` direct I/O backed by a single
    ///   reusable `<= 16 MiB` 16 KiB-aligned bounce buffer (O(1) unified RAM).
    /// - On CUDA / non-macOS: full-chunk zero-copy I/O overlapped across two
    ///   dedicated background workers (`qwen4-boundary-wr` + `qwen4-boundary-rd`
    ///   with independent file handles, bounded to 1 recycled write buffer + 1
    ///   recycled prefetch read buffer in host RAM, zero extra VRAM) with pinned
    ///   CUDA D2H (`mlx_cuda_kv_copy_d2h_batch`) and pooled pinned CUDA H2D
    ///   (`mlx_array_from_host_bytes_cuda_pooled`).
    pub(super) struct LayerBoundaryFile {
        #[cfg(target_os = "macos")]
        file: Option<File>,
        #[cfg(target_os = "macos")]
        bounce: AlignedBounceBuf,
        #[cfg(target_os = "macos")]
        slice_rows: usize,
        #[cfg(not(target_os = "macos"))]
        write_tx: Option<mpsc::Sender<WriteCmd>>,
        #[cfg(not(target_os = "macos"))]
        write_done_rx: mpsc::Receiver<std::result::Result<Vec<u16>, String>>,
        #[cfg(not(target_os = "macos"))]
        flush_done_rx: mpsc::Receiver<()>,
        #[cfg(not(target_os = "macos"))]
        write_worker: Option<JoinHandle<()>>,
        #[cfg(not(target_os = "macos"))]
        read_tx: Option<mpsc::Sender<ReadCmd>>,
        #[cfg(not(target_os = "macos"))]
        read_done_rx: mpsc::Receiver<(usize, std::result::Result<Vec<u16>, String>)>,
        #[cfg(not(target_os = "macos"))]
        read_worker: Option<JoinHandle<()>>,
        #[cfg(not(target_os = "macos"))]
        write_buf: Option<Vec<u16>>,
        #[cfg(not(target_os = "macos"))]
        write_in_flight: bool,
        #[cfg(not(target_os = "macos"))]
        read_buf: Option<Vec<u16>>,
        #[cfg(not(target_os = "macos"))]
        read_in_flight: Option<usize>,
        #[cfg(not(target_os = "macos"))]
        sticky_err: Option<String>,
        #[cfg(not(unix))]
        #[cfg_attr(all(windows, not(any(test, feature = "test-hooks"))), allow(dead_code))]
        path: PathBuf,
        cols: usize,
        #[cfg(target_os = "macos")]
        row_bytes: usize,
        chunk_rows: Vec<usize>,
        chunk_offsets: Vec<u64>,
    }

    impl LayerBoundaryFile {
        #[cfg(all(not(unix), any(test, feature = "test-hooks")))]
        pub(super) fn path(&self) -> &std::path::Path {
            &self.path
        }

        /// Create an unlinked boundary file sized for `chunk_rows` chunks of
        /// `[1, rows, cols]` BF16 tensors. Returns `Ok(None)` if the swap
        /// volume has less available space than `required_bytes + extra_required_bytes`
        /// (accounting for both the boundary file and the companion `SwapFile`).
        pub(super) fn create(
            chunk_rows: &[usize],
            cols: usize,
            extra_required_bytes: u64,
        ) -> Result<Option<Self>> {
            let row_bytes = cols
                .checked_mul(2)
                .filter(|&b| b > 0)
                .ok_or_else(|| Error::from_reason("LayerBoundaryFile: invalid row_bytes"))?;

            #[cfg(target_os = "macos")]
            let (bounce_cap, slice_rows, chunk_offsets, required_bytes) = {
                let max_rows = chunk_rows.iter().copied().max().unwrap_or(1).max(1);
                let max_chunk_bytes = max_rows
                    .checked_mul(row_bytes)
                    .ok_or_else(|| Error::from_reason("LayerBoundaryFile: chunk byte overflow"))?;

                let rows_per_align = IO_ALIGN / gcd_usize(row_bytes, IO_ALIGN);
                let desired_bounce = max_chunk_bytes
                    .next_multiple_of(IO_ALIGN)
                    .min(MAX_BOUNCE_BYTES)
                    .max(row_bytes.next_multiple_of(IO_ALIGN));
                let bounce_cap = desired_bounce.next_multiple_of(IO_ALIGN);
                let max_slice_rows = (bounce_cap / row_bytes).max(1);
                let slice_rows = if max_slice_rows >= rows_per_align {
                    (max_slice_rows / rows_per_align) * rows_per_align
                } else {
                    max_slice_rows
                };

                let mut chunk_offsets = Vec::with_capacity(chunk_rows.len());
                let mut cursor = 0u64;
                for &rows in chunk_rows {
                    chunk_offsets.push(cursor);
                    let mut r0 = 0usize;
                    while r0 < rows {
                        let cur = (rows - r0).min(slice_rows);
                        let aligned_len = (cur * row_bytes).next_multiple_of(IO_ALIGN) as u64;
                        cursor = cursor.checked_add(aligned_len).ok_or_else(|| {
                            Error::from_reason("LayerBoundaryFile: total byte size overflow")
                        })?;
                        r0 += cur;
                    }
                }
                (bounce_cap, slice_rows, chunk_offsets, cursor)
            };

            #[cfg(not(target_os = "macos"))]
            let (chunk_offsets, required_bytes) = {
                let mut chunk_offsets = Vec::with_capacity(chunk_rows.len());
                let mut cursor = 0u64;
                for &rows in chunk_rows {
                    chunk_offsets.push(cursor);
                    let chunk_bytes = rows.checked_mul(row_bytes).ok_or_else(|| {
                        Error::from_reason("LayerBoundaryFile: chunk byte overflow")
                    })?;
                    let aligned_len = (chunk_bytes as u64)
                        .checked_next_multiple_of(IO_ALIGN as u64)
                        .ok_or_else(|| {
                            Error::from_reason("LayerBoundaryFile: total byte size overflow")
                        })?;
                    cursor = cursor.checked_add(aligned_len).ok_or_else(|| {
                        Error::from_reason("LayerBoundaryFile: total byte size overflow")
                    })?;
                }
                (chunk_offsets, cursor)
            };

            let combined_required = required_bytes
                .checked_add(extra_required_bytes)
                .ok_or_else(|| {
                    Error::from_reason("LayerBoundaryFile: combined disk requirement overflows u64")
                })?;

            let dir = super::super::super::ssd_kv::swap_temp_dir();
            std::fs::create_dir_all(&dir).map_err(|e| {
                Error::from_reason(format!(
                    "LayerBoundaryFile::create: failed to ensure directory {}: {e}",
                    dir.display()
                ))
            })?;
            let path = dir.join(format!(
                "mlx-qwen4-ssd-kv-boundary-{}-{}.bin",
                std::process::id(),
                Uuid::new_v4()
            ));
            #[cfg(target_os = "windows")]
            let file = mlx_paged_attn::win_security::create_private_delete_on_close_file(
                &path, true, false,
            )
            .map_err(|e| {
                Error::from_reason(format!(
                    "LayerBoundaryFile::create: failed to create private boundary file {}: {e}",
                    path.display()
                ))
            })?;
            #[cfg(not(target_os = "windows"))]
            let file = {
                let mut open_opts = OpenOptions::new();
                open_opts.read(true).write(true).create_new(true);
                #[cfg(unix)]
                {
                    use std::os::unix::fs::OpenOptionsExt;
                    open_opts.mode(0o600);
                }
                open_opts.open(&path).map_err(|e| {
                    Error::from_reason(format!(
                        "LayerBoundaryFile::create: failed to create {}: {e}",
                        path.display()
                    ))
                })?
            };
            #[cfg(unix)]
            {
                std::fs::remove_file(&path).map_err(|e| {
                    Error::from_reason(format!(
                        "LayerBoundaryFile::create: failed to unlink {}: {e}",
                        path.display()
                    ))
                })?;
            }

            if let Some(avail) = super::super::super::ssd_kv::query_swap_available_bytes(&file)
                && avail < combined_required
            {
                drop(file);
                #[cfg(not(unix))]
                let _ = std::fs::remove_file(&path);
                return Ok(None);
            }

            #[cfg(target_os = "macos")]
            {
                use std::os::unix::io::AsRawFd;
                unsafe {
                    let fd = file.as_raw_fd();
                    let _ = libc::fcntl(fd, libc::F_NOCACHE, 1);
                    let _ = libc::fcntl(fd, libc::F_RDAHEAD, 0);
                }
                let bounce = AlignedBounceBuf::new(bounce_cap)?;
                Ok(Some(Self {
                    file: Some(file),
                    bounce,
                    cols,
                    row_bytes,
                    slice_rows,
                    chunk_rows: chunk_rows.to_vec(),
                    chunk_offsets,
                }))
            }

            #[cfg(not(target_os = "macos"))]
            {
                #[cfg(any(unix, windows))]
                let read_file = open_independent_read_handle(&file).map_err(|e| {
                    Error::from_reason(format!(
                        "LayerBoundaryFile::create: failed to open independent read handle: {e}"
                    ))
                })?;
                #[cfg(all(not(unix), not(windows)))]
                let read_file = open_independent_read_handle(&path).map_err(|e| {
                    Error::from_reason(format!(
                        "LayerBoundaryFile::create: failed to open independent read handle: {e}"
                    ))
                })?;

                let (write_tx, write_rx) = mpsc::channel();
                let (write_done_tx, write_done_rx) = mpsc::channel();
                let (flush_done_tx, flush_done_rx) = mpsc::channel();
                let write_worker = thread::Builder::new()
                    .name("qwen4-boundary-wr".to_string())
                    .spawn(move || {
                        run_write_worker(file, write_rx, write_done_tx, flush_done_tx);
                    })
                    .map_err(|e| {
                        Error::from_reason(format!(
                            "LayerBoundaryFile::create: failed to spawn writer worker: {e}"
                        ))
                    })?;

                let (read_tx, read_rx) = mpsc::channel();
                let (read_done_tx, read_done_rx) = mpsc::channel();
                let read_worker = match thread::Builder::new()
                    .name("qwen4-boundary-rd".to_string())
                    .spawn(move || {
                        run_read_worker(read_file, read_rx, read_done_tx);
                    }) {
                    Ok(handle) => handle,
                    Err(e) => {
                        let _ = write_tx.send(WriteCmd::Shutdown);
                        drop(write_tx);
                        let _ = write_worker.join();
                        return Err(Error::from_reason(format!(
                            "LayerBoundaryFile::create: failed to spawn reader worker: {e}"
                        )));
                    }
                };

                Ok(Some(Self {
                    write_tx: Some(write_tx),
                    write_done_rx,
                    flush_done_rx,
                    write_worker: Some(write_worker),
                    read_tx: Some(read_tx),
                    read_done_rx,
                    read_worker: Some(read_worker),
                    write_buf: Some(Vec::new()),
                    write_in_flight: false,
                    read_buf: Some(Vec::new()),
                    read_in_flight: None,
                    sticky_err: None,
                    #[cfg(not(unix))]
                    path,
                    cols,
                    chunk_rows: chunk_rows.to_vec(),
                    chunk_offsets,
                }))
            }
        }

        #[cfg(not(target_os = "macos"))]
        fn wait_write_in_flight(&mut self) -> Result<()> {
            if !self.write_in_flight {
                return Ok(());
            }
            self.write_in_flight = false;
            match self.write_done_rx.recv() {
                Ok(Ok(buf)) => {
                    self.write_buf = Some(buf);
                    Ok(())
                }
                Ok(Err(msg)) => {
                    self.sticky_err = Some(msg.clone());
                    Err(Error::from_reason(msg))
                }
                Err(_) => {
                    let msg = "LayerBoundaryFile: I/O worker exited unexpectedly during write"
                        .to_string();
                    self.sticky_err = Some(msg.clone());
                    Err(Error::from_reason(msg))
                }
            }
        }

        #[cfg(not(target_os = "macos"))]
        fn wait_read_in_flight(&mut self) -> Result<Option<(usize, Vec<u16>)>> {
            let Some(expected_idx) = self.read_in_flight.take() else {
                return Ok(None);
            };
            match self.read_done_rx.recv() {
                Ok((got_idx, Ok(buf))) => {
                    debug_assert_eq!(got_idx, expected_idx);
                    Ok(Some((got_idx, buf)))
                }
                Ok((_, Err(msg))) => {
                    self.sticky_err = Some(msg.clone());
                    Err(Error::from_reason(msg))
                }
                Err(_) => {
                    let msg =
                        "LayerBoundaryFile: I/O worker exited unexpectedly during read".to_string();
                    self.sticky_err = Some(msg.clone());
                    Err(Error::from_reason(msg))
                }
            }
        }

        /// Kick off an overlapped background read of `chunk_idx` on non-macOS.
        /// No-op on macOS (unified-memory O(1) bounce path).
        pub(super) fn prefetch_chunk(&mut self, chunk_idx: usize) -> Result<()> {
            #[cfg(target_os = "macos")]
            {
                let _ = chunk_idx;
                Ok(())
            }
            #[cfg(not(target_os = "macos"))]
            {
                if self.read_in_flight.is_some() || chunk_idx >= self.chunk_rows.len() {
                    return Ok(());
                }
                if let Some(err) = self.sticky_err.as_ref() {
                    return Err(Error::from_reason(err.clone()));
                }
                let rows = self.chunk_rows[chunk_idx];
                let n_elems = rows * self.cols;
                let byte_len = n_elems * std::mem::size_of::<u16>();
                let offset = self.chunk_offsets[chunk_idx];
                let mut buf = self.read_buf.take().unwrap_or_default();
                buf.resize(n_elems, 0);
                let tx = self.read_tx.as_ref().ok_or_else(|| {
                    Error::from_reason("LayerBoundaryFile::prefetch_chunk: reader worker closed")
                })?;
                tx.send(ReadCmd::Prefetch {
                    chunk_idx,
                    offset,
                    byte_len,
                    buf,
                })
                .map_err(|_| {
                    Error::from_reason(
                        "LayerBoundaryFile::prefetch_chunk: reader worker disconnected",
                    )
                })?;
                self.read_in_flight = Some(chunk_idx);
                Ok(())
            }
        }

        /// Wait for any in-flight background writes (and reads) from the
        /// finished layer group before the next group begins reading.
        pub(super) fn finish_group(&mut self) -> Result<()> {
            #[cfg(target_os = "macos")]
            {
                Ok(())
            }
            #[cfg(not(target_os = "macos"))]
            {
                self.wait_write_in_flight()?;
                if let Some((_, buf)) = self.wait_read_in_flight()? {
                    self.read_buf = Some(buf);
                }
                if let Some(err) = self.sticky_err.as_ref() {
                    return Err(Error::from_reason(err.clone()));
                }
                let tx = self.write_tx.as_ref().ok_or_else(|| {
                    Error::from_reason("LayerBoundaryFile::finish_group: writer worker closed")
                })?;
                tx.send(WriteCmd::Flush).map_err(|_| {
                    Error::from_reason(
                        "LayerBoundaryFile::finish_group: writer worker disconnected",
                    )
                })?;
                self.flush_done_rx.recv().map_err(|_| {
                    Error::from_reason(
                        "LayerBoundaryFile::finish_group: writer worker exited during flush",
                    )
                })?;
                if let Some(err) = self.sticky_err.as_ref() {
                    return Err(Error::from_reason(err.clone()));
                }
                Ok(())
            }
        }

        pub(super) fn write_chunk(&mut self, chunk_idx: usize, arr: &MxArray) -> Result<()> {
            let rows = *self.chunk_rows.get(chunk_idx).ok_or_else(|| {
                Error::from_reason(format!(
                    "LayerBoundaryFile::write_chunk: chunk {chunk_idx} out of range"
                ))
            })?;
            let bf16 = if arr.dtype()? == DType::BFloat16 {
                arr.clone()
            } else {
                arr.astype(DType::BFloat16)?
            };
            if bf16.ndim()? != 3
                || bf16.shape_at(0)? != 1
                || bf16.shape_at(1)? as usize != rows
                || bf16.shape_at(2)? as usize != self.cols
            {
                return Err(Error::from_reason(format!(
                    "LayerBoundaryFile::write_chunk: unexpected shape {:?} (expected [1, {rows}, {}])",
                    bf16.shape()?.as_ref(),
                    self.cols
                )));
            }

            #[cfg(target_os = "macos")]
            {
                let mut file_off = self.chunk_offsets[chunk_idx];
                let mut r0 = 0usize;
                while r0 < rows {
                    let cur = (rows - r0).min(self.slice_rows);
                    let byte_len = cur * self.row_bytes;
                    let aligned_len = byte_len.next_multiple_of(IO_ALIGN);
                    if aligned_len > self.bounce.len() {
                        return Err(Error::from_reason(format!(
                            "LayerBoundaryFile::write_chunk: aligned_len {aligned_len} exceeds bounce cap {}",
                            self.bounce.len()
                        )));
                    }
                    let part = if r0 == 0 && cur == rows {
                        bf16.clone()
                    } else {
                        bf16.slice_axis(1, r0 as i64, (r0 + cur) as i64)?
                    };
                    let n_elems = cur * self.cols;
                    let bounce_slice = self.bounce.as_mut_slice();
                    // SAFETY: `bounce_slice` is 16 KiB-aligned (`IO_ALIGN`), so
                    // pointer alignment >= align_of::<u16>(), and `byte_len == n_elems * 2`.
                    let ok = unsafe {
                        mlx_sys::mlx_array_to_uint16(
                            part.as_raw_ptr(),
                            bounce_slice.as_mut_ptr().cast::<u16>(),
                            n_elems,
                        )
                    };
                    if !ok {
                        return Err(Error::from_reason(
                            "LayerBoundaryFile::write_chunk: mlx_array_to_uint16 failed",
                        ));
                    }
                    if aligned_len > byte_len {
                        bounce_slice[byte_len..aligned_len].fill(0);
                    }
                    let file = self.file.as_mut().ok_or_else(|| {
                        Error::from_reason("LayerBoundaryFile::write_chunk: file already closed")
                    })?;
                    pwrite_all(file, file_off, &bounce_slice[..aligned_len]).map_err(|e| {
                        Error::from_reason(format!(
                            "LayerBoundaryFile::write_chunk: pwrite failed (chunk={chunk_idx}, offset={file_off}): {e}"
                        ))
                    })?;
                    file_off += aligned_len as u64;
                    r0 += cur;
                }
                Ok(())
            }

            #[cfg(not(target_os = "macos"))]
            {
                self.wait_write_in_flight()?;
                if let Some(err) = self.sticky_err.as_ref() {
                    return Err(Error::from_reason(err.clone()));
                }
                let n_elems = rows * self.cols;
                let byte_len = n_elems * std::mem::size_of::<u16>();
                let mut buf = self.write_buf.take().unwrap_or_default();
                buf.resize(n_elems, 0);
                let mut ok = false;
                #[cfg(target_endian = "little")]
                if crate::accelerator::active_backend()
                    == crate::accelerator::ActiveBackend::CudaGpu
                {
                    if !bf16.is_available() {
                        bf16.eval();
                    }
                    let src_ptr = bf16.as_raw_ptr() as *const mlx_sys::mlx_array;
                    let src_off = 0usize;
                    let dst_ptr = buf.as_mut_ptr().cast::<std::ffi::c_void>();
                    // SAFETY: `bf16` is an evaluated BF16 `MxArray` of `byte_len` bytes,
                    // `buf` is a live mutable `Vec<u16>` of `n_elems` elements
                    // (`byte_len == n_elems * 2`), and `mlx_cuda_kv_copy_d2h_batch`
                    // synchronizes MLX's default GPU compute stream before pinned D2H
                    // and returns `false` if `bf16` is non-contiguous (falling back to
                    // `mlx_array_to_uint16`).
                    ok = unsafe {
                        mlx_sys::mlx_cuda_kv_copy_d2h_batch(
                            &src_ptr, &src_off, &dst_ptr, &byte_len, 1,
                        )
                    };
                }
                if !ok {
                    // SAFETY: `bf16` is a live BF16 `MxArray` with `n_elems` elements and
                    // `buf` is a live mutable slice of `n_elems` `u16`s.
                    ok = unsafe {
                        mlx_sys::mlx_array_to_uint16(bf16.as_raw_ptr(), buf.as_mut_ptr(), n_elems)
                    };
                }
                if !ok {
                    self.write_buf = Some(buf);
                    return Err(Error::from_reason(
                        "LayerBoundaryFile::write_chunk: D2H copy failed",
                    ));
                }
                let offset = self.chunk_offsets[chunk_idx];
                let tx = self.write_tx.as_ref().ok_or_else(|| {
                    Error::from_reason("LayerBoundaryFile::write_chunk: writer worker closed")
                })?;
                if tx
                    .send(WriteCmd::Write {
                        chunk_idx,
                        offset,
                        byte_len,
                        buf,
                    })
                    .is_err()
                {
                    return Err(Error::from_reason(
                        "LayerBoundaryFile::write_chunk: writer worker disconnected",
                    ));
                }
                self.write_in_flight = true;
                Ok(())
            }
        }

        /// Read `chunk_idx` into a device BF16 tensor and (on non-macOS)
        /// immediately overlap-prefetch `next_chunk_idx` on the background I/O
        /// worker while the GPU computes `chunk_idx`.
        pub(super) fn read_chunk_and_prefetch(
            &mut self,
            chunk_idx: usize,
            next_chunk_idx: Option<usize>,
        ) -> Result<MxArray> {
            let rows = *self.chunk_rows.get(chunk_idx).ok_or_else(|| {
                Error::from_reason(format!(
                    "LayerBoundaryFile::read_chunk: chunk {chunk_idx} out of range"
                ))
            })?;

            #[cfg(target_os = "macos")]
            {
                let _ = next_chunk_idx;
                let mut file_off = self.chunk_offsets[chunk_idx];
                let mut parts: Vec<MxArray> = Vec::new();
                let mut r0 = 0usize;
                while r0 < rows {
                    let cur = (rows - r0).min(self.slice_rows);
                    let byte_len = cur * self.row_bytes;
                    let aligned_len = byte_len.next_multiple_of(IO_ALIGN);
                    if aligned_len > self.bounce.len() {
                        return Err(Error::from_reason(format!(
                            "LayerBoundaryFile::read_chunk: aligned_len {aligned_len} exceeds bounce cap {}",
                            self.bounce.len()
                        )));
                    }
                    let bounce_slice = self.bounce.as_mut_slice();
                    let file = self.file.as_mut().ok_or_else(|| {
                        Error::from_reason("LayerBoundaryFile::read_chunk: file already closed")
                    })?;
                    pread_exact(file, file_off, &mut bounce_slice[..aligned_len]).map_err(|e| {
                        Error::from_reason(format!(
                            "LayerBoundaryFile::read_chunk: pread failed (chunk={chunk_idx}, offset={file_off}): {e}"
                        ))
                    })?;
                    let n_elems = cur * self.cols;
                    let shape = [1i64, cur as i64, self.cols as i64];
                    // SAFETY: `bounce_slice` is 16 KiB-aligned (`IO_ALIGN`), so
                    // pointer alignment >= align_of::<u16>(), and `byte_len == n_elems * 2`.
                    let u16_slice = unsafe {
                        std::slice::from_raw_parts(bounce_slice.as_ptr().cast::<u16>(), n_elems)
                    };
                    let part = MxArray::from_bfloat16(u16_slice, &shape)?;
                    parts.push(part);
                    file_off += aligned_len as u64;
                    r0 += cur;
                }
                if parts.len() == 1 {
                    Ok(parts.remove(0))
                } else {
                    MxArray::concatenate_many(parts.iter().collect(), Some(1))
                }
            }

            #[cfg(not(target_os = "macos"))]
            {
                if let Some(err) = self.sticky_err.as_ref() {
                    return Err(Error::from_reason(err.clone()));
                }
                let filled_buf = if self.read_in_flight == Some(chunk_idx) {
                    self.wait_read_in_flight()?
                        .ok_or_else(|| {
                            Error::from_reason(
                                "LayerBoundaryFile::read_chunk: missing in-flight prefetch",
                            )
                        })?
                        .1
                } else {
                    if let Some((_, stale_buf)) = self.wait_read_in_flight()? {
                        self.read_buf = Some(stale_buf);
                    }
                    self.prefetch_chunk(chunk_idx)?;
                    self.wait_read_in_flight()?
                        .ok_or_else(|| {
                            Error::from_reason(
                                "LayerBoundaryFile::read_chunk: missing synchronous read result",
                            )
                        })?
                        .1
                };
                let n_elems = rows * self.cols;
                let shape = [1i64, rows as i64, self.cols as i64];
                let upload_res = upload_bf16_host_slice(&filled_buf[..n_elems], &shape);
                self.read_buf = Some(filled_buf);
                let arr = upload_res?;
                if let Some(next_idx) = next_chunk_idx {
                    self.prefetch_chunk(next_idx)?;
                }
                Ok(arr)
            }
        }
    }

    #[cfg(not(target_os = "macos"))]
    impl Drop for LayerBoundaryFile {
        fn drop(&mut self) {
            if let Some(tx) = self.write_tx.take() {
                let _ = tx.send(WriteCmd::Shutdown);
            }
            if let Some(tx) = self.read_tx.take() {
                let _ = tx.send(ReadCmd::Shutdown);
            }
            if let Some(handle) = self.write_worker.take() {
                let _ = handle.join();
            }
            if let Some(handle) = self.read_worker.take() {
                let _ = handle.join();
            }
            // On Windows, `FILE_FLAG_DELETE_ON_CLOSE` already deleted the kernel
            // file object once both workers dropped their handles before `join()` returned.
            #[cfg(all(not(unix), not(windows)))]
            {
                let _ = std::fs::remove_file(&self.path);
            }
        }
    }
}

#[cfg(all(windows, any(test, feature = "test-hooks")))]
pub(in super::super) fn test_create_and_write_layer_boundary_file() -> Result<Box<dyn std::any::Any>>
{
    let mut boundary = layer_boundary::LayerBoundaryFile::create(&[4], 64, 0)?
        .ok_or_else(|| Error::from_reason("LayerBoundaryFile::create returned None"))?;
    let data = vec![1.0f32; 4 * 64];
    let arr = MxArray::from_float32(&data, &[1, 4, 64])?.astype(DType::BFloat16)?;
    boundary.write_chunk(0, &arr)?;
    boundary.finish_group()?;
    Ok(Box::new(boundary))
}

#[cfg(all(windows, any(test, feature = "test-hooks")))]
pub(in super::super) fn test_create_and_write_layer_boundary_file_with_path()
-> Result<(Box<dyn std::any::Any>, std::path::PathBuf)> {
    let mut boundary = layer_boundary::LayerBoundaryFile::create(&[4], 64, 0)?
        .ok_or_else(|| Error::from_reason("LayerBoundaryFile::create returned None"))?;
    let data = vec![1.0f32; 4 * 64];
    let arr = MxArray::from_float32(&data, &[1, 4, 64])?.astype(DType::BFloat16)?;
    boundary.write_chunk(0, &arr)?;
    boundary.finish_group()?;
    let path = boundary.path().to_path_buf();
    Ok((Box::new(boundary), path))
}
