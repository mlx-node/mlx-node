//! Chat parameter resolution and `ChatBackend` for `Qwen35Inner`.

use super::*;

#[cfg(feature = "test-hooks")]
pub fn resolve_qwen35_chat_params(
    config: &ChatConfig,
    defaults: &crate::engine::ModelGenerationDefaults,
    dflash_block_size: Option<usize>,
) -> crate::engine::params::ChatParams {
    resolve_qwen35_chat_params_for_family(config, defaults, dflash_block_size, false)
}

pub fn resolve_qwen35_chat_params_for_family(
    config: &ChatConfig,
    defaults: &crate::engine::ModelGenerationDefaults,
    dflash_block_size: Option<usize>,
    is_moe: bool,
) -> crate::engine::params::ChatParams {
    // Mirror ChatBackend's default resolution before applying the
    // algorithm-specific DFlash knobs. Overriding `resolve_params` must not
    // discard generation_config.json defaults for ordinary Qwen turns.
    let mut merged = config.clone();
    crate::engine::apply_generation_defaults(&mut merged, defaults);
    let mut params = crate::engine::extract_chat_params(&merged);
    if let Some(block_size) = dflash_block_size {
        // DFlash uses the companion's trained proposal width. The shared
        // mtpDepth option belongs to native MTP, not this block draft.
        params.mtp_depth = block_size;
        if !is_moe {
            // Dense companion uses fixed-width speculation; MoE preserves
            // `mtp_adaptive_depth` to drive GPU `VerifyBudget`.
            params.mtp_adaptive_depth = false;
        }
    }
    params
}

impl ChatBackend for Qwen35Inner {
    fn tokenizer(&self) -> Result<Arc<Qwen3Tokenizer>> {
        self.tokenizer
            .clone()
            .ok_or_else(|| Error::from_reason("Tokenizer not loaded"))
    }

    fn family_name(&self) -> &'static str {
        Qwen35Inner::family_name(self)
    }

    fn render_prompt_counted(
        &self,
        tok: &Qwen3Tokenizer,
        messages: &[crate::tokenizer::ChatMessage],
        config: &crate::engine::types::ChatConfig,
        preserve_thinking: bool,
    ) -> Result<(
        Vec<u32>,
        Vec<u32>,
        Option<crate::engine::prompt_parts::PendingPromptParts>,
    )> {
        tok.apply_chat_template_with_breakpoints_counted(messages, config, preserve_thinking)
    }

    fn prompt_prerenderer(&self) -> Option<crate::engine::prerender::PromptPrerenderer> {
        let tok = self.tokenizer().ok()?;
        Some(crate::engine::prerender::PromptPrerenderer::new(
            tok,
            crate::engine::prerender::PromptDialect::JinjaBreakpointsCounted,
            self.uses_jinja_continuation(),
            Self::REASONING_CLOSE_TAG,
        ))
    }

    fn set_turn_cancel_flag(&mut self, flag: Option<Arc<AtomicBool>>) {
        self.turn_cancel = flag;
    }

    fn set_cache_owner_id(&mut self, owner_id: &str, root_owner_id: Option<&str>) {
        self.active_cache_owner_id.clear();
        self.active_cache_owner_id.push_str(owner_id);
        if let Some(root_owner_id) = root_owner_id {
            self.gdn_root_cache_owner_id = Some(root_owner_id.to_owned());
            self.gdn_root_cache_owner_is_explicit = true;
        } else {
            self.gdn_root_cache_owner_id = Some(owner_id.to_owned());
            self.gdn_root_cache_owner_is_explicit = false;
        }
    }

    fn session_eos_id(&self, tok: &Qwen3Tokenizer) -> Result<u32> {
        tok.im_end_id()
            .ok_or_else(|| Error::from_reason("Tokenizer missing <|im_end|> special token"))
    }

    fn generation_defaults(&self) -> Option<&crate::engine::ModelGenerationDefaults> {
        Some(&self.gen_defaults)
    }

    fn resolve_params(&self, config: &ChatConfig) -> crate::engine::params::ChatParams {
        resolve_qwen35_chat_params_for_family(
            config,
            &self.gen_defaults,
            self.dflash2.as_ref().map(|draft| draft.config.block_size),
            self.is_moe(),
        )
    }

    fn extra_eos_ids(&self) -> Vec<u32> {
        self.gen_defaults.eos_token_ids.clone()
    }

    /// The flat lane of a load off Metal has no executor that bounds it;
    /// the paged lane keeps `preflight_paged_context`, DFlash2 included.
    fn context_window(&self) -> Option<u32> {
        self.paged_adapter
            .is_none()
            .then(|| self.pool_context_limit())
    }

    // thinking: engine default `policy()` == `ThinkingPolicy::TemplateHonoring`
    // → `thinking_setup` resolves to
    // `{enabled: resolve_enable_thinking(config).unwrap_or(true),
    //   budget: config.thinking_token_budget}`.

    fn render_prompt_with_breakpoints(
        &self,
        tok: &Qwen3Tokenizer,
        messages: &[ChatMessage],
        config: &ChatConfig,
        preserve_thinking: bool,
    ) -> Result<(Vec<u32>, Vec<u32>)> {
        tok.apply_chat_template_with_breakpoints(messages, true, config, preserve_thinking)
    }

    fn set_pending_prefix_breakpoints(&mut self, prompt_tokens: u32, breakpoints: &[u32]) {
        let seq_id = self.active_scheduled_seq.unwrap_or(0);
        self.set_seq_prefix_breakpoints_inner(seq_id, prompt_tokens, breakpoints);
    }

    fn cached_token_history(&self) -> &[u32] {
        &self.cached_token_history
    }

    fn reset_caches(&mut self, scope: ResetScope) -> Result<()> {
        self.want_paged_mtp_prompt_hidden = false;
        self.pending_prompt_hidden = None;
        self.dflash2_context = None;
        self.dflash2_turn_state = None;
        self.dflash2_prefix
            .note_drop(reset_drop_site(scope), DropKind::Invalidated);
        match scope {
            // Prefix-miss reset: reset each live layer cache, then install a
            // fresh hybrid cache vec. PRESERVES `cached_token_history` /
            // `cached_image_key` / `cached_rope_deltas` (the end-of-turn
            // save overwrites them) and the GDN checkpoints (paged-path
            // state the flat reset never touches).
            ResetScope::PrefixMiss => {
                if let Some(ref mut caches) = self.caches {
                    for cache in caches.iter_mut() {
                        cache.reset();
                    }
                }
                self.caches = Some(fresh_dense_layer_caches(&self.config));
                Ok(())
            }
            // Full clear including history, image key, rope deltas, GDN
            // checkpoints, via `reset_caches_sync`.
            ResetScope::Command => {
                self.reset_caches_sync()?;
                // The EXPLICIT command reset must restore a fully cold
                // state. `reset_caches_sync` clears the flat caches +
                // reuse/GDN state but leaves the paged request's FULL
                // blocks content-addressed in the per-instance
                // BlockAllocator's prefix cache, so a reset-then-rerun of
                // the same prompt would take the prefix-hit suffix-prefill
                // path (`verify_cache_prefix_direct` > 0) — a different
                // bf16 reduction order than the cold full prefill, enough
                // to flip a greedy near-tie.
                // Releasing the live request AND purging the prefix cache
                // makes the next turn replay the cold prefill byte-for-byte.
                if let Some(adapter) = self.paged_adapter.as_mut() {
                    adapter
                        .release_request_and_purge_prefix_cache()
                        .map_err(|e| {
                            Error::from_reason(format!(
                                "qwen3_5 reset_caches: paged prefix-cache purge failed: {e}"
                            ))
                        })?;
                }
                Ok(())
            }
        }
    }

    /// All-or-nothing prefix match (NO exact-match rewind — the GDN
    /// recurrent state cannot rewind one slot; the engine's
    /// exact-match-as-miss handling performs a full reset + re-prefill on a
    /// zero-delta hit). Text-only by construction: the
    /// generic flow never carries images (the vision probe owns those
    /// turns), so the expanded-token / image-key inputs collapse to the
    /// plain prompt.
    fn verify_cache_prefix(&self, tokens: &[u32], reuse_cache: bool) -> usize {
        verify_cache_prefix_direct(
            reuse_cache,
            false,
            tokens,
            tokens,
            0,
            &self.cached_token_history,
            &self.cached_image_key,
            self.caches.is_some(),
        )
    }

    fn save_cache_state(&mut self, args: SaveStateArgs<'_>) {
        // Delta continuations preserve `cached_image_key` — the KV cache
        // still holds the prior prefill's image attention state even
        // though this turn was text-only. Fresh turns (re)set the key
        // from the turn's (always-false here) `has_images`.
        //
        // `drop_last_always = true`: this is the generic `run_decode_loop`
        // flow (flat, non-MTP, non-image dense turns), which never forwards
        // the final committed token into the physical cache on ANY exit
        // kind. The GDN recurrent state is non-invertible, so we drop that
        // token (rather than materialize it) to keep
        // `cached_token_history.len() == physical_cache_len`.
        if args.is_delta {
            engine::save_cache_state_after_delta(
                args.reuse_cache,
                args.generated_tokens,
                args.finish_reason,
                /* drop_last_always */ true,
                args.save_tokens,
                &mut self.cached_token_history,
                &mut self.cached_image_key,
                &mut self.cached_rope_deltas,
                &mut self.caches,
            );
        } else {
            save_cache_state_direct(
                args.reuse_cache,
                args.has_images,
                args.generated_tokens,
                args.finish_reason,
                /* drop_last_always */ true,
                args.save_tokens,
                args.save_expanded_tokens,
                args.image_cache_key,
                &mut self.cached_token_history,
                &mut self.cached_image_key,
                &mut self.cached_rope_deltas,
                &mut self.caches,
            );
        }
        self.cached_paged_image_token_positions.clear();
    }

    fn eval_caches(&self) -> Result<()> {
        // No post-prefill cache sync on qwen3.5's reference paths:
        // `chunked_prefill` evals internally per chunk and the decode
        // loop schedules async evals. A blocking sync here would
        // introduce an unnecessary stall.
        Ok(())
    }

    fn prefill(&mut self, prompt_tokens: &[u32], stream: Stream) -> Result<MxArray> {
        crate::models::qwen3_5::load_plan::qwen35_flat_lane_check(self.log_label())?;
        if self.is_moe() {
            self.dflash2_context = None;
            self.dflash2_turn_state = None;
            self.dflash2_prefix
                .note_drop("chat_backend_prefill", DropKind::Dirtied);
        }
        // Text-only prefill block (the engine's reset-or-delta split already
        // ran; `self.caches` holds either fresh caches or the live session
        // state).
        let prompt = MxArray::from_uint32(prompt_tokens, &[1, prompt_tokens.len() as i64])?;
        chunked_prefill(
            &prompt,
            &self.embedding,
            &mut self.layers,
            &mut self.caches,
            &self.final_norm,
            &self.lm_head,
            stream,
            self.turn_cancel.as_deref(),
        )
    }

    type Decode<'a>
        = Qwen35Decode<'a>
    where
        Self: 'a;

    fn begin_decode(&mut self, turn: &TurnSetup<'_>) -> Result<Self::Decode<'_>> {
        crate::models::qwen3_5::load_plan::qwen35_flat_lane_check(self.log_label())?;
        let is_moe = self.is_moe();
        if is_moe {
            self.dflash2_context = None;
            self.dflash2_turn_state = None;
            self.dflash2_prefix
                .note_drop("chat_backend_begin_decode", DropKind::Dirtied);
        }
        let p = turn.params;

        let is_streaming = self.turn_is_streaming.get();

        // Decode-entry trace (sync paths only).
        if !is_streaming {
            let prefill_len = turn.total_seq_len as i32;
            let max_kv_len_estimate =
                engine::kv_capacity_round_up_saturating(prefill_len, p.max_new_tokens);
            info!(
                "{} chat_decode entry: prompt_len={} max_new_tokens={} \
                 prefill_seq_len={} max_kv_len={} is_delta={} branch=\"AR\"",
                self.log_label(),
                turn.total_seq_len,
                p.max_new_tokens,
                prefill_len,
                max_kv_len_estimate,
                turn.is_delta,
            );
        }

        let embedding = self.embedding.clone();

        let relabel = match (is_moe, is_streaming, turn.is_delta) {
            (true, false, _) => "moe_chat_rust",
            (true, true, false) => "moe_chat_stream_rust",
            (true, true, true) => "moe_chat_stream_delta_rust",
            (false, false, _) => "chat_rust",
            (false, true, false) => "chat_stream_rust",
            (false, true, true) => "chat_stream_delta_rust",
        };

        Ok(Qwen35Decode {
            inner: self,
            embedding,
            relabel,
        })
    }

    fn execution_plan(&self) -> ExecutionPlan {
        let speculative = if self.is_moe() {
            if self.paged_adapter.is_none() {
                None
            } else if self.dflash2.is_some() {
                Some(SpeculativePlan {
                    kind: SpeculativeKind::DraftModel,
                    supported_input_media: MediaCapabilities::NONE,
                    supported_context_media: MediaCapabilities::NONE,
                    supports_paged_attention: true,
                    supports_streaming: true,
                })
            } else {
                self.has_mtp_weights().then_some(SpeculativePlan {
                    kind: SpeculativeKind::NativeMtp,
                    supported_input_media: MediaCapabilities::NONE,
                    supported_context_media: MediaCapabilities::NONE,
                    supports_paged_attention: true,
                    supports_streaming: true,
                })
            }
        } else if self.dflash2.is_some() {
            let paged_media = if self.paged_adapter.is_some() {
                MediaCapabilities::IMAGES
            } else {
                MediaCapabilities::NONE
            };
            Some(SpeculativePlan {
                kind: SpeculativeKind::DraftModel,
                supported_input_media: paged_media,
                supported_context_media: paged_media,
                // Metal verifies on the paged pool (scheduled lanes + image turns).
                // Off Metal the cold-start eager flat lane verifies with ordinary
                // MLX ops and cache rollback.
                supports_paged_attention: self.paged_adapter.is_some(),
                supports_streaming: true,
            })
        } else if self.paged_adapter.is_none() {
            None
        } else {
            self.has_mtp_weights().then_some(SpeculativePlan {
                kind: SpeculativeKind::NativeMtp,
                supported_input_media: MediaCapabilities::NONE,
                supported_context_media: MediaCapabilities::IMAGES,
                supports_paged_attention: true,
                supports_streaming: true,
            })
        };
        ExecutionPlan {
            media: qwen35_dense_media_plan(
                self.vision_encoder.is_some(),
                self.image_processor.is_some(),
                self.paged_adapter.is_some(),
            ),
            paged_attention: self.paged_adapter.as_ref().map(|_| PagedAttentionPlan {
                supports_delta: true,
            }),
            speculative,
        }
    }

    /// The model's `WiredResidency` holds the lease for its life.
    fn wired_limit_bytes(&self) -> Option<usize> {
        None
    }

    fn profiler_label(&self, is_delta: bool, is_streaming: bool) -> &'static str {
        // Record the turn's streaming-ness for `begin_decode`'s relabel
        // (`TurnSetup` does not carry it). The session core calls this
        // hook exactly once per generic-flow turn, before
        // `begin_decode`; specialized whole-turn paths return from their
        // planned executor earlier and never consult either hook. The labels
        // are the engine defaults.
        self.turn_is_streaming.set(is_streaming);
        match (self.is_moe(), is_streaming, is_delta) {
            (true, false, false) => "moe_chat",
            (true, false, true) => "moe_chat_delta",
            (true, true, false) => "moe_chat_stream",
            (true, true, true) => "moe_chat_stream_delta",
            (false, false, false) => "chat",
            (false, false, true) => "chat_delta",
            (false, true, false) => "chat_stream",
            (false, true, true) => "chat_stream_delta",
        }
    }

    fn has_live_session(&self) -> bool {
        // Delta guard: `self.caches.is_none()` means there is no
        // initialized session to continue.
        self.caches.is_some()
    }

    fn session_media(&self) -> MediaCapabilities {
        qwen35_dense_session_media(
            self.cached_image_key.is_some(),
            self.cached_rope_deltas.is_some(),
        )
    }

    fn session_media_matches_payloads(&self, images: &[Vec<u8>], audio: &[Vec<u8>]) -> bool {
        qwen35_dense_session_media_matches_payloads(self.cached_image_key, images, audio)
    }

    fn template_history_comparison_tokens<'a>(
        &self,
        tokens: &'a [u32],
    ) -> std::borrow::Cow<'a, [u32]> {
        engine::collapse_cached_media_placeholder_runs(
            tokens,
            IMAGE_TOKEN_ID as u32,
            &self.cached_paged_image_token_positions,
        )
    }

    fn run_paged_turn(&mut self, args: &mut WholeTurnArgs<'_>) -> Result<TurnOutput> {
        if self.active_scheduled_seq.is_none() {
            self.restore_barrier_session_if_parked();
        }
        let seq_id = self.active_scheduled_seq.unwrap_or(0);
        let result = self
            .paged_turn_entry(args)
            .map_err(|error| crate::models::qwen3_5::dflash2_turn::whole_turn_oom(self, error));
        self.dflash2_states.clear_seq_prefix_breakpoints(seq_id);
        result
    }

    fn run_speculative_turn(&mut self, args: &mut WholeTurnArgs<'_>) -> Result<TurnOutput> {
        if self.active_scheduled_seq.is_none() {
            self.restore_barrier_session_if_parked();
        }
        let seq_id = self.active_scheduled_seq.unwrap_or(0);
        self.dflash2_states.clear_seq_prefix_breakpoints(seq_id);
        if self.is_moe() {
            return Err(Error::from_reason(
                "Qwen3.5 MoE has no flat speculative turn",
            ));
        }
        debug_assert!(self.paged_adapter.is_none());
        debug_assert!(args.media.is_empty());
        if matches!(
            args.plan.decoder,
            DecoderPlan::Speculative(SpeculativeKind::DraftModel)
        ) {
            self.flat_dflash2_turn(args)
        } else {
            Err(Error::from_reason(
                "Qwen3.5 flat speculative turn requires the external DFlash2 companion",
            ))
        }
    }

    fn run_multimodal_turn(&mut self, args: &mut WholeTurnArgs<'_>) -> Result<TurnOutput> {
        if self.active_scheduled_seq.is_none() {
            self.restore_barrier_session_if_parked();
        }
        let seq_id = self.active_scheduled_seq.unwrap_or(0);
        let result = self
            .multimodal_turn_entry(args)
            .map_err(|error| crate::models::qwen3_5::dflash2_turn::whole_turn_oom(self, error));
        self.dflash2_states.clear_seq_prefix_breakpoints(seq_id);
        result
    }
}

impl Qwen35Inner {
    fn paged_turn_entry(&mut self, args: &mut WholeTurnArgs<'_>) -> Result<TurnOutput> {
        // Both SYNC and STREAMING turns take the generic paged engine
        // (`engine::paged_turn::run_paged_turn`), with external DFlash2 routing
        // through `run_paged_dspark_turn`.
        debug_assert!(args.plan.use_paged_attention);
        debug_assert!(self.paged_adapter.is_some());
        if matches!(
            args.plan.decoder,
            DecoderPlan::Speculative(SpeculativeKind::DraftModel)
        ) {
            return self.paged_dflash2_turn(args);
        }
        self.paged_whole_turn(args)
    }

    /// An image turn prefills its merged vision embeddings on the pool and
    /// decodes autoregressively (Splash serves images from the same pages).
    /// The media plan admits images only on a pool load with an encoder and
    /// a processor.
    fn multimodal_turn_entry(&mut self, args: &mut WholeTurnArgs<'_>) -> Result<TurnOutput> {
        let (tokenizer, p, report_perf) = self.vision_turn_params(args)?;
        // The image prompt's replay point sits before the generation prompt
        // (Splash `promptReplayBoundary`).
        self.dflash2_states.generation_suffix =
            args.tokenizer.generation_suffix(args.config).ok().flatten();
        let tokens = args.tokens.to_vec();
        match (args.sink, args.cancelled) {
            (Some(sink), Some(cancelled)) => {
                let cb = StreamSender(sink);
                self.vision_paged_turn_core(
                    tokens,
                    args.media.images,
                    tokenizer,
                    args.eos_id,
                    p,
                    report_perf,
                    Some((&cb, cancelled)),
                    args.thinking,
                    args.config,
                    args.plan.decoder,
                )
            }
            _ => self.vision_paged_turn_core(
                tokens,
                args.media.images,
                tokenizer,
                args.eos_id,
                p,
                report_perf,
                None,
                args.thinking,
                args.config,
                args.plan.decoder,
            ),
        }
    }
}
