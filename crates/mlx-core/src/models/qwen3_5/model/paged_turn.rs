//! Unified image-bearing block-paged whole-turn core (sync + stream) for Qwen3.5.

use super::*;

impl Qwen35Inner {
    /// Single-turn image-bearing block-paged dispatch (sync or streaming).
    ///
    /// Probes image dimensions from headers alone, expands placeholders,
    /// computes deterministic M-RoPE offsets and per-image block keys, and
    /// looks up the paged prefix cache BEFORE decoding pixels, running ViT, or
    /// embedding the prompt. When all images fall inside the cached prefix,
    /// image decode, ViT, and full-prompt embedding/merge are skipped entirely
    /// and only the uncached text suffix is embedded with scalar M-RoPE offset
    /// `pos + rope_deltas`.
    ///
    /// When `decoder` selects dense `DraftModel` (`DFlash2`), prefill taps
    /// hidden states into the draft ring, decode runs speculative propose +
    /// verify with `rope_position_offset = pos + rope_deltas`, and turn-end
    /// `Ordinary` image-keyed states (GDN + `DraftContextWindow`) are
    /// published covering all full blocks of `prompt + reply`.
    #[allow(clippy::too_many_arguments)]
    pub fn vision_paged_turn_core(
        &mut self,
        tokens: Vec<u32>,
        images: &[Vec<u8>],
        tokenizer: Arc<Qwen3Tokenizer>,
        eos_token_id: u32,
        mut p: engine::ChatParams,
        report_perf: bool,
        stream: Option<(&StreamSender<'_>, &AtomicBool)>,
        thinking: ThinkingSetup,
        config: &crate::engine::types::ChatConfig,
        decoder: crate::engine::plan::DecoderPlan,
    ) -> Result<TurnOutput> {
        let is_streaming = stream.is_some();
        let core_name = if is_streaming {
            "vision_paged_turn_stream_core"
        } else {
            "vision_paged_turn_sync_core"
        };
        let mode_label = if is_streaming { "stream" } else { "sync" };

        if tokens.is_empty() {
            return Err(Error::from_reason("Empty prompt"));
        }
        self.preflight_paged_context(tokens.len(), &mut p)?;

        let (vision_encoder, base_img_proc) =
            match (self.vision_encoder.clone(), self.image_processor.clone()) {
                (Some(enc), Some(proc)) => (enc, proc),
                _ => {
                    return Err(Error::from_reason(
                        "VLM prefill requested but vision encoder/processor not loaded",
                    ));
                }
            };
        let img_proc = match config.image_max_pixels {
            Some(cap) if cap > 0 => Arc::new(base_img_proc.with_max_pixels(Some(cap))),
            _ => base_img_proc,
        };

        let use_dflash2 = !self.is_moe()
            && self.dflash2.is_some()
            && matches!(
                decoder,
                crate::engine::plan::DecoderPlan::Speculative(
                    crate::engine::plan::SpeculativeKind::DraftModel
                )
            );
        if let Some(draft) = self.dflash2.as_ref().filter(|_| use_dflash2) {
            p.enable_mtp = true;
            p.mtp_depth = draft.config.block_size;
        }
        self.dflash2_turn_state = None;
        self.dflash2_turn_end_snapshot = None;
        if let Some(tracker) = self.dflash2_decode_boundary_tracker.take() {
            self.dflash2_states
                .idle_lane
                .give_window(Some(tracker.lane_window));
        }
        if !use_dflash2 {
            let ring = self.dflash2_context.take();
            self.dflash2_states.idle_lane.give_ring(ring);
            self.dflash2_prefix.note_drop(core_name, DropKind::Dirtied);
        }

        let include_reasoning = p.include_reasoning;
        let think_end_id = tokenizer.think_end_id();
        let think_end_str = tokenizer.think_end_str().map(|s| s.to_string());
        let thinking_enabled = thinking.enabled;
        let close_tokens = tokenizer.think_end(config);
        let mut reasoning_tracker = engine::ReasoningTracker::from_setup(&thinking, &close_tokens);

        let report_perf = report_perf || p.perf_metrics;
        let generation_start = if report_perf {
            Some(std::time::Instant::now())
        } else {
            None
        };
        let mut first_token_instant: Option<std::time::Instant> = None;
        let sampling_config = p.sampling_config;

        // One streaming bundle — detokenizer + cursors + emitter (qwen3_5
        // does not override `stream_emitter`, so it is the default ChatML
        // emitter). Built only when streaming so the sync path never touches it.
        let mut turn_streaming = stream.map(|_| {
            crate::engine::decode::TurnStreaming::new(
                self,
                tokenizer.inner(),
                thinking_enabled,
                true,
            )
        });

        // Header-only image dimension probe: zero pixel decode, zero ViT, zero
        // MLX allocations before prefix cache lookup.
        let sms = self.spatial_merge_size.unwrap_or(2);
        let image_refs: Vec<&[u8]> = images.iter().map(|v| v.as_slice()).collect();
        let (image_grids, per_image_token_counts) =
            img_proc.plan_grids_and_token_counts(&image_refs, sms)?;
        let expanded_tokens = inject_image_placeholders(&tokens, &per_image_token_counts)?;
        self.preflight_paged_context(expanded_tokens.len(), &mut p)?;
        let (image_cache_key, per_image_hashes) = engine::compute_image_cache_keys(images);
        let image_token_positions = engine::map_expanded_image_token_positions(
            &expanded_tokens,
            IMAGE_TOKEN_ID as u32,
            &per_image_token_counts,
            &per_image_hashes,
        )
        .map_err(Error::from_reason)?;
        let rope_plan = crate::vision::qwen::prompt::plan_rope_index_from_grids(
            &expanded_tokens,
            &image_grids,
            sms,
            IMAGE_TOKEN_ID,
        )?;
        let prompt_token_count = expanded_tokens.len() as u32;

        let total_budget = expanded_tokens.len() as u32;
        let block_size = self
            .paged_adapter
            .as_ref()
            .ok_or_else(|| Error::from_reason(format!("{core_name}: paged_adapter is None")))?
            .block_size();
        let lookup_extra_keys = self.build_image_paged_extra_keys(
            expanded_tokens.len(),
            block_size,
            &image_token_positions,
        );
        let same_live_image = self.cached_image_key == Some(image_cache_key);
        let prefix_resolution = self.prepare_dense_vlm_paged_prefix(
            &expanded_tokens,
            total_budget,
            block_size,
            &lookup_extra_keys,
            p.reuse_cache,
            p.reuse_cache && same_live_image,
            image_cache_key,
            p.cache_salt,
        )?;
        let plan = prefix_resolution.effective_plan;
        let cached_prefix_len = plan.cached_prefix_len;
        let cached_prefix_len_us = cached_prefix_len as usize;
        let suffix_has_image = rope_plan.suffix_has_image(cached_prefix_len_us);
        tracing::info!(
            target: "mlx_core::inference",
            event = "vlm_prefix_plan",
            model = if self.is_moe() { "qwen3_5_moe" } else { "qwen3_5_dense" },
            prompt_tokens = expanded_tokens.len(),
            image_count = images.len(),
            image_tokens = image_token_positions.len(),
            candidate_cached_prefix_tokens = prefix_resolution.candidate_cached_prefix_len,
            effective_cached_prefix_tokens = cached_prefix_len,
            cached_prefix_tokens = cached_prefix_len,
            suffix_tokens = expanded_tokens.len() - cached_prefix_len_us,
            suffix_has_image,
            use_dflash2,
            continued_live_prefix = plan.continued_live_prefix,
            same_live_image,
            gdn_prefix_already_primed = prefix_resolution.gdn_prefix_already_primed,
            downgraded_to_cold = prefix_resolution.downgraded_to_cold,
            "image-aware paged prefix planned"
        );

        let embed = self.embedding.clone();
        // Keep vision preparation, paged prefill, sampling, and decode on the
        // single canonical default stream (mirroring `paged_decode_stream` in
        // `paged_backend.rs`). Running prefill/decode on a secondary Metal
        // `Stream::generation()` while `sample()`/`y.eval()` execute on the
        // default stream forces two cross-queue `MTLSharedEvent` fences on
        // every decode token. On CUDA and CPU `Stream::generation()` already
        // resolves to `Stream::default(default_stream_device())`.
        let generation_stream = Stream::default(crate::accelerator::default_stream_device());

        // Only decode, resize, ViT-encode, and merge images whose tokens sit at
        // or after `cached_prefix_len`. When all images lie inside the cached
        // prefix, skip image decode, ViT, and full-prompt embedding completely.
        let (merge, held_images) = if suffix_has_image {
            match crate::vision::qwen::cache::vlm_prepare_suffix_vision_features(
                &expanded_tokens[cached_prefix_len_us..],
                cached_prefix_len_us,
                &image_refs,
                &per_image_hashes,
                &rope_plan,
                &img_proc,
                &vision_encoder,
                sms,
                &embed,
                generation_stream,
                &self.vision_cache,
            ) {
                Ok((merge, held)) => {
                    crate::array::soft_trim_cache(crate::array::SoftTrimPhase::Prefill);
                    (Some(merge), held)
                }
                Err(error) => {
                    self.invalidate_dense_paged_session(&format!(
                        "VLM {mode_label} suffix vision preparation failure"
                    ));
                    return Err(error);
                }
            }
        } else {
            (None, Vec::new())
        };

        let gdn_prefix_already_primed = prefix_resolution.gdn_prefix_already_primed;
        let rope_deltas_i32 = merge
            .as_ref()
            .map_or(rope_plan.rope_deltas, |m| m.rope_deltas) as i32;
        let seq = crate::models::qwen3_5::dflash2_turn::DFlash2Target::lane_seq(self);
        let restored_from_cache = matches!(
            self.gdn_in_use.get(&seq),
            Some(
                crate::engine::governor::ledger::UnitKey::Store(_)
                    | crate::engine::governor::ledger::UnitKey::Ladder { .. }
                    | crate::engine::governor::ledger::UnitKey::History
            )
        );
        let live_image_continuation = same_live_image
            && cached_prefix_len_us > 0
            && !restored_from_cache
            && (plan.continued_live_prefix
                || (self.cached_token_history.len() == cached_prefix_len_us
                    && expanded_tokens.starts_with(&self.cached_token_history)));
        let uses_mrope = self.layers.iter().any(DecoderLayer::has_mrope);
        let suffix_position_ids = if merge.is_none() && uses_mrope {
            Some(rope_plan.build_suffix_position_ids(cached_prefix_len_us)?)
        } else {
            None
        };
        self.cached_token_history.clear();
        self.cached_image_key = None;
        // Keep image positions populated during the turn so `serial_text_lane()`
        // stays false (host refusal never attempts text-only replay on an image
        // turn) and `paged_block_keys` reflects this turn's image lineage.
        self.cached_paged_image_token_positions = image_token_positions.clone();
        // Store the image prefill's compressed-position delta so suffix prefill,
        // decode, and a later text warm-continuation rotate queries at the same
        // compressed M-RoPE positions the image keys were written with.
        self.cached_rope_deltas = Some(rope_deltas_i32);

        let layer_kinds = crate::models::qwen3_5::decoder_layer::compute_layer_kinds(
            self.config.num_layers as usize,
            |i| self.config.is_linear_layer(i),
        );

        let mut profiler = crate::decode_profiler::DecodeProfiler::new_for_turn(
            if is_streaming {
                "vlm_paged_stream"
            } else {
                "vlm_paged"
            },
            self.family_name(),
            p.perf_metrics,
            report_perf,
        );
        profiler.set_prompt_tokens((expanded_tokens.len() - cached_prefix_len_us) as u32);
        profiler.snapshot_memory_before();

        let turn_cancel = self.turn_cancel.clone();
        let cancel_flag = stream.map(|(_, flag)| flag).or(turn_cancel.as_deref());
        let block_size_us = block_size.max(1) as usize;
        let mut latest_ar_boundary: Option<(usize, Vec<Qwen3_5LayerCache>)> = None;
        let mut prefill_gdn_fallback: Option<(usize, Vec<Qwen3_5LayerCache>)> = None;

        let forward_result = (|| -> Result<(Vec<u32>, String, bool)> {
            profiler.begin_prefill();
            let last_logits = {
                let _stream_ctx = StreamContext::new(generation_stream);
                self.vlm_lane_prefill_inner(
                    &expanded_tokens,
                    &lookup_extra_keys,
                    merge.as_ref(),
                    suffix_position_ids.as_ref(),
                    rope_deltas_i32,
                    cached_prefix_len,
                    gdn_prefix_already_primed,
                    p.cache_salt,
                    p.reuse_cache,
                    &layer_kinds,
                    use_dflash2,
                    use_dflash2 && p.reuse_cache,
                    live_image_continuation,
                )?
            };
            profiler.end_prefill();
            let (last_logits, gdn_checkpoint) = last_logits;
            let prefill_logits_supported = matches!(
                last_logits.dtype().ok(),
                Some(crate::array::DType::Float32 | crate::array::DType::BFloat16)
            ) && self.config.vocab_size > 0
                && (self.config.vocab_size as u64) <= (1u64 << 24);
            if p.reuse_cache
                && let Some(cp) = gdn_checkpoint.last()
                && cp.prefix_len > 0
                && let Some(cloned) = clone_dense_linear_layer_caches(&self.config, &cp.caches)
            {
                prefill_gdn_fallback = Some((cp.prefix_len as usize, cloned));
            }
            self.publish_dense_gdn_materialized_prefix_checkpoint_with_keys(
                &expanded_tokens,
                &lookup_extra_keys,
                p.cache_salt,
                gdn_checkpoint,
            );

            let mut token_history: Vec<u32> = expanded_tokens.clone();
            let last_logits = apply_all_penalties_with_prompt_len(
                last_logits,
                &token_history,
                expanded_tokens.len(),
                &p,
            )?;
            let mut y = sample(&last_logits, sampling_config)?;
            y.eval();
            drop(held_images);

            crate::array::soft_trim_cache(crate::array::SoftTrimPhase::Prefill);
            if report_perf {
                first_token_instant = Some(std::time::Instant::now());
            }

            let max_new_tokens = p.max_new_tokens;
            let mut generated_tokens: Vec<u32> =
                Vec::with_capacity(engine::generated_capacity_hint(max_new_tokens));

            if use_dflash2 {
                if max_new_tokens <= 0 {
                    if let Some(window) = self.dflash2_states.lane_window.take() {
                        self.dflash2_states.idle_lane.give_window(Some(window));
                    }
                    self.dflash2_turn_state = None;
                    return Ok((generated_tokens, String::from("length"), false));
                }
                let draft_block_size = self
                    .dflash2
                    .as_ref()
                    .ok_or_else(|| Error::from_reason("Qwen3.8 DFlash2 companion disappeared"))?
                    .config
                    .block_size;
                if p.reuse_cache
                    && let Some(lane_window) = self.dflash2_states.lane_window.take()
                {
                    if lane_window.end() as usize == expanded_tokens.len() {
                        let initial_snapshot = if expanded_tokens.len() % block_size_us == 0
                            && expanded_tokens.len() > cached_prefix_len_us
                        {
                            let linear =
                                crate::models::qwen3_5::paged_forward::snapshot_live_linear(
                                    self.caches.as_deref(),
                                )?;
                            let window_snap = lane_window.snapshot()?;
                            Some(
                                crate::models::qwen3_5::dflash2_decode::TurnEndBoundarySnapshot {
                                    depth: expanded_tokens.len(),
                                    linear,
                                    window: Some(window_snap),
                                },
                            )
                        } else {
                            None
                        };
                        self.dflash2_decode_boundary_tracker = Some(
                            crate::models::qwen3_5::dflash2_decode::DecodeBoundaryTracker {
                                block_size: block_size_us,
                                committed_len: expanded_tokens.len(),
                                lane_window,
                                latest: initial_snapshot,
                            },
                        );
                    } else {
                        self.dflash2_states.idle_lane.give_window(Some(lane_window));
                    }
                }
                let mut finish_reason = String::from("length");
                let mut rng = rand::rng();
                let streaming_ctx = match (stream, turn_streaming.as_mut()) {
                    (Some((cb, cancelled)), Some(ts)) => ts.ctx(Some(cb.0), Some(cancelled)),
                    _ => None,
                };
                let outcome = crate::engine::dspark_turn::run_dspark_turn(
                    self,
                    &mut rng,
                    crate::engine::dspark_turn::DsparkTurnArgs {
                        y,
                        block_size: draft_block_size,
                        params: &p,
                        reasoning_tracker: &mut reasoning_tracker,
                        thinking: Some((thinking, &close_tokens)),
                        profiler: &mut profiler,
                        max_new_tokens,
                        eos_id: eos_token_id,
                        generated_tokens: &mut generated_tokens,
                        token_history: &mut token_history,
                        finish_reason: &mut finish_reason,
                        first_token_instant: &mut first_token_instant,
                        report_perf,
                        generation_stream,
                        cancel_flag,
                        turn_token_observer: None,
                    },
                    streaming_ctx,
                )?;
                return Ok((generated_tokens, finish_reason, outcome.last_in_cache));
            }

            // Autoregressive decode: scalar-offset RoPE, not M-RoPE.
            let mut finish_reason = String::from("length");
            let sampling_cfg = sampling_config.unwrap_or_default();
            let temperature = sampling_cfg.temperature.unwrap_or(1.0);
            let is_greedy = crate::sampling::is_greedy_temperature(temperature);
            let top_k = sampling_cfg.top_k.unwrap_or(0);
            let min_p = sampling_cfg.min_p.unwrap_or(0.0);
            let presence_is_noop =
                p.presence_penalty.is_finite() && p.presence_penalty.abs() < 1e-10;
            let metal_pipeline_supported = crate::accelerator::metal_ops_available()
                && !crate::accelerator::cuda_ops_available();
            let mut stochastic_pipeline_ok = prefill_logits_supported
                && !is_greedy
                && temperature.is_finite()
                && (1.0f32 / (temperature as f32)).is_finite()
                && !(min_p > 0.0 && !min_p.is_finite())
                && (0..=256).contains(&top_k)
                && !crate::engine::decode::mtp_trace_logits()
                && crate::sampling::default_filter_order()
                && crate::sampling::metal_sample_ar_supported();
            let mut presence_bitmap_active = prefill_logits_supported
                && p.presence_penalty.is_finite()
                && p.presence_penalty.abs() >= 1e-10
                && p.presence_context_size > 0
                && p.repetition_penalty == 1.0
                && p.frequency_penalty == 0.0
                && !crate::engine::decode::mtp_trace_logits()
                && crate::sampling::default_filter_order()
                && !is_greedy
                && crate::sampling::metal_sample_ar_supported();
            let mut presence_bitmap: Option<crate::engine::penalties::PresenceBitmap> = None;
            let mut marks_synced = false;

            #[derive(Default)]
            struct PendingVisionEval {
                current: Option<MxArray>,
                speculative: Option<MxArray>,
            }
            impl Drop for PendingVisionEval {
                fn drop(&mut self) {
                    if let Some(arr) = self.current.take() {
                        arr.eval();
                    }
                    if let Some(arr) = self.speculative.take() {
                        arr.eval();
                    }
                }
            }
            let mut pending_eval = PendingVisionEval::default();

            for step in 0..max_new_tokens {
                reasoning_tracker.enforce_next_token(&mut y)?;

                let can_pipeline_base = metal_pipeline_supported
                    && step + 1 < max_new_tokens
                    && p.repetition_penalty == 1.0
                    && p.frequency_penalty == 0.0
                    && reasoning_tracker.peek_forced_token().is_none()
                    && reasoning_tracker
                        .unforced_token_budget()
                        .is_none_or(|rem| rem > 1)
                    && !reasoning_tracker.ending();
                let pipelined_greedy = can_pipeline_base
                    && is_greedy
                    && presence_is_noop
                    && reasoning_tracker.suppressed_open_token().is_none();
                let pipelined_stochastic = can_pipeline_base
                    && stochastic_pipeline_ok
                    && (presence_is_noop
                        || (presence_bitmap_active
                            && generated_tokens.len() < p.presence_context_size as usize));

                let mut speculative: Option<(
                    MxArray,
                    crate::models::qwen3_5::paged_forward::SavedGdnHandles,
                    Option<crate::sampling::RngRollbackGuard>,
                )> = None;
                let mut spec_err: Option<Error> = None;
                let mut late_sampler_decline_gdn: Option<
                    crate::models::qwen3_5::paged_forward::SavedGdnHandles,
                > = None;

                if pipelined_greedy || pipelined_stochastic {
                    enum VisionSpecBuild {
                        Ready(MxArray),
                        ForwardDeclined,
                        SamplerDeclined,
                    }
                    let _stream_ctx = StreamContext::new(generation_stream);
                    let rng_guard = if pipelined_stochastic {
                        Some(crate::sampling::RngRollbackGuard::save()?)
                    } else {
                        None
                    };
                    let mut saved_gdn_opt: Option<
                        crate::models::qwen3_5::paged_forward::SavedGdnHandles,
                    > = None;

                    let built = (|| -> Result<VisionSpecBuild> {
                        let next_ids = y.reshape(&[1, 1])?;
                        let sync_marks = !marks_synced;
                        let Some((raw_logits, saved_gdn)) =
                            crate::models::qwen3_5::dflash2_turn::try_paged_step_claimed_with_sync(
                                self,
                                sync_marks,
                                |inner| {
                                    let caches_ref = inner.caches.as_mut().ok_or_else(|| {
                                        Error::from_reason(format!(
                                            "{core_name}: caches dropped mid-decode"
                                        ))
                                    })?;
                                    let adapter =
                                        inner.paged_adapter.as_mut().ok_or_else(|| {
                                            Error::from_reason(format!(
                                                "{core_name}: paged_adapter dropped mid-decode"
                                            ))
                                        })?;
                                    crate::models::qwen3_5::paged_forward::try_run_paged_decode_step_lazy(
                                        &next_ids,
                                        &embed,
                                        &mut inner.layers,
                                        caches_ref,
                                        &inner.final_norm,
                                        &inner.lm_head,
                                        &layer_kinds,
                                        adapter,
                                        inner.cached_rope_deltas.unwrap_or(0),
                                    )
                                },
                            )?
                        else {
                            return Ok(VisionSpecBuild::ForwardDeclined);
                        };
                        marks_synced = true;
                        saved_gdn_opt = Some(saved_gdn);
                        let next_logits = raw_logits.squeeze(Some(&[1]))?;

                        if pipelined_greedy {
                            return Ok(VisionSpecBuild::Ready(sample(
                                &next_logits,
                                sampling_config,
                            )?));
                        }
                        let sampled = if presence_bitmap_active {
                            if presence_bitmap.is_none() {
                                let ndim = next_logits.ndim()? as usize;
                                if ndim >= 1 {
                                    let vocab = next_logits.shape_at((ndim - 1) as u32)? as usize;
                                    if vocab > 0 && vocab <= (1 << 24) {
                                        presence_bitmap = Some(
                                            crate::engine::penalties::PresenceBitmap::from_tokens(
                                                vocab,
                                                &generated_tokens,
                                            )?,
                                        );
                                    } else {
                                        presence_bitmap_active = false;
                                    }
                                } else {
                                    presence_bitmap_active = false;
                                }
                            }
                            if let Some(bm) = presence_bitmap.as_ref() {
                                crate::engine::penalties::try_sample_with_presence_bitmap(
                                    &next_logits,
                                    bm,
                                    Some(&y),
                                    p.presence_penalty,
                                    reasoning_tracker.suppressed_open_token(),
                                    sampling_config,
                                )?
                            } else {
                                None
                            }
                        } else {
                            crate::sampling::try_metal_sample_with_presence(
                                &next_logits,
                                None,
                                None,
                                0.0,
                                reasoning_tracker.suppressed_open_token(),
                                sampling_config,
                            )?
                        };
                        Ok(match sampled {
                            Some(tok) => VisionSpecBuild::Ready(tok),
                            None => VisionSpecBuild::SamplerDeclined,
                        })
                    })();

                    match built {
                        Ok(VisionSpecBuild::Ready(next_token)) => {
                            let saved_gdn = saved_gdn_opt.ok_or_else(|| {
                                Error::from_reason(format!(
                                    "{core_name}: missing GDN handles after lazy step"
                                ))
                            })?;
                            MxArray::async_eval_arrays(&[&next_token]);
                            pending_eval.speculative = Some(next_token.clone());
                            speculative = Some((next_token, saved_gdn, rng_guard));
                        }
                        Ok(VisionSpecBuild::ForwardDeclined) => {
                            // Non-blocking submit-ahead declined (e.g., KV block
                            // refusal under pressure) without mutating adapter
                            // or caches: restore RNG via drop(rng_guard), leave
                            // `speculative = None` and `spec_err = None`, drain
                            // `y`, exit immediately on EOS/stop, or fall into
                            // the blocking serial path if generation continues.
                            drop(rng_guard);
                        }
                        Ok(VisionSpecBuild::SamplerDeclined) => {
                            // `next_logits` was never passed to `async_eval_arrays`.
                            // Restore RNG via `drop(rng_guard)`, disable stochastic
                            // pipelining / presence bitmap for this turn, and defer
                            // `synchronize()` + GDN/adapter rollback until after `y`
                            // is drained and classified for EOS / stop.
                            drop(rng_guard);
                            late_sampler_decline_gdn = saved_gdn_opt;
                            stochastic_pipeline_ok = false;
                            if presence_bitmap_active {
                                presence_bitmap_active = false;
                                presence_bitmap = None;
                            }
                        }
                        Err(err) => {
                            drop(rng_guard);
                            if let Some(saved_gdn) = saved_gdn_opt {
                                crate::array::synchronize();
                                if let Some(caches_ref) = self.caches.as_mut() {
                                    let _ =
                                        crate::models::qwen3_5::paged_forward::restore_gdn_handles(
                                            caches_ref, saved_gdn,
                                        );
                                }
                                if let Some(adapter) = self.paged_adapter.as_mut() {
                                    let _ = adapter.rollback_last_tokens(1);
                                }
                            }
                            spec_err = Some(err);
                        }
                    }
                }

                y.eval();
                pending_eval.current = None;
                let token_id = match y.item_at_int32(0) {
                    Ok(id) => id as u32,
                    Err(err) => {
                        if let Some(saved_gdn) = late_sampler_decline_gdn.take() {
                            crate::array::synchronize();
                            if let Some(caches_ref) = self.caches.as_mut() {
                                let _ = crate::models::qwen3_5::paged_forward::restore_gdn_handles(
                                    caches_ref, saved_gdn,
                                );
                            }
                            if let Some(adapter) = self.paged_adapter.as_mut() {
                                let _ = adapter.rollback_last_tokens(1);
                            }
                        }
                        return Err(err);
                    }
                };
                if speculative.is_some() {
                    self.paged_adapter
                        .as_mut()
                        .ok_or_else(|| {
                            Error::from_reason(format!(
                                "{core_name}: paged_adapter dropped mid-decode"
                            ))
                        })?
                        .patch_last_recorded_token(token_id)
                        .map_err(Error::from_reason)?;
                }
                generated_tokens.push(token_id);
                token_history.push(token_id);
                let is_reasoning = reasoning_tracker.observe_token(token_id);
                if let Some(ts) = turn_streaming.as_mut() {
                    ts.last_is_reasoning = is_reasoning;
                }

                let stops_at_eos = token_id == eos_token_id || p.extra_eos_ids.contains(&token_id);
                let cancelled = cancel_flag.is_some_and(|flag| flag.load(Ordering::Relaxed));
                let repetition = if stops_at_eos || cancelled {
                    None
                } else {
                    crate::sampling::check_repetition_cutoff(
                        &generated_tokens,
                        p.max_consecutive_tokens,
                        p.max_ngram_repeats,
                        p.ngram_size,
                    )
                };
                let is_terminal = stops_at_eos || cancelled || repetition.is_some();

                if let Some(saved_gdn) = late_sampler_decline_gdn.take() {
                    crate::array::synchronize();
                    if let Some(caches_ref) = self.caches.as_mut() {
                        crate::models::qwen3_5::paged_forward::restore_gdn_handles(
                            caches_ref, saved_gdn,
                        )?;
                    }
                    if let Some(adapter) = self.paged_adapter.as_mut() {
                        adapter
                            .rollback_last_tokens(1)
                            .map_err(Error::from_reason)?;
                    }
                }

                let speculative_next = if let Some((next_token, saved_gdn, rng_guard)) = speculative
                {
                    pending_eval.current = pending_eval
                        .speculative
                        .take()
                        .or_else(|| Some(next_token.clone()));
                    if is_terminal {
                        drop(rng_guard);
                        if let Some(caches_ref) = self.caches.as_mut() {
                            crate::models::qwen3_5::paged_forward::restore_gdn_handles(
                                caches_ref, saved_gdn,
                            )?;
                        }
                        if let Some(adapter) = self.paged_adapter.as_mut() {
                            adapter
                                .rollback_last_tokens(1)
                                .map_err(Error::from_reason)?;
                        }
                        None
                    } else {
                        if let Some(guard) = rng_guard {
                            guard.commit();
                        }
                        // `self.caches` now holds the exact GDN state after
                        // `[prompt.., t_0..t_step]`, matching `cur = P + step + 1`.
                        if p.reuse_cache
                            && let Some(cur) = self
                                .paged_adapter
                                .as_ref()
                                .map(|adapter| adapter.current_token_count() as usize)
                            && cur > 0
                            && cur % block_size_us == 0
                            && let Some(linear) = self.caches.as_deref().and_then(
                                crate::models::qwen3_5::paged_forward::snapshot_materialized_linear_layer_caches,
                            )
                        {
                            latest_ar_boundary = Some((cur, linear));
                        }
                        if presence_bitmap_active {
                            if generated_tokens.len() >= p.presence_context_size as usize {
                                presence_bitmap_active = false;
                                presence_bitmap = None;
                            } else if let Some(bm) = presence_bitmap.as_mut() {
                                let _stream_ctx = StreamContext::new(generation_stream);
                                bm.mark_token(token_id)?;
                            }
                        }
                        Some(next_token)
                    }
                } else if let Some(err) = spec_err {
                    if !is_terminal {
                        return Err(err);
                    }
                    None
                } else {
                    None
                };

                if stops_at_eos {
                    finish_reason = String::from("stop");
                    break;
                }
                if cancelled {
                    finish_reason = String::from("cancelled");
                    break;
                }

                if let (Some((cb, _)), Some(ts)) = (stream, turn_streaming.as_mut()) {
                    let token_text = Qwen3Tokenizer::step_decode_stream(
                        &mut ts.decode_stream,
                        ts.tokenizer,
                        token_id,
                        &generated_tokens,
                        ts.streamed_text_len,
                    );
                    ts.streamed_text_len += token_text.len();
                    cb.count_token();
                    if include_reasoning || !is_reasoning {
                        cb.call(
                            Ok(ChatStreamChunk {
                                text: token_text,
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
                                is_reasoning: Some(is_reasoning),
                                prompt_parts: None,
                            }),
                            ThreadsafeFunctionCallMode::NonBlocking,
                        );
                    }
                }

                if let Some(reason) = repetition {
                    finish_reason = reason.to_string();
                    break;
                }
                if let Some(next_token) = speculative_next {
                    y = next_token;
                    crate::array::maybe_clear_cache_for_paged_step(step);
                    continue;
                }
                if step + 1 >= max_new_tokens {
                    break;
                }

                let next_logits = {
                    let _stream_ctx = StreamContext::new(generation_stream);
                    let sync_marks = !marks_synced;
                    let logits =
                        crate::models::qwen3_5::dflash2_turn::paged_step_claimed_with_sync(
                            self,
                            sync_marks,
                            |inner| {
                                let caches_ref = inner.caches.as_mut().ok_or_else(|| {
                                    Error::from_reason(format!(
                                        "{core_name}: caches dropped mid-decode"
                                    ))
                                })?;
                                let adapter = inner.paged_adapter.as_mut().ok_or_else(|| {
                                    Error::from_reason(format!(
                                        "{core_name}: paged_adapter dropped mid-decode"
                                    ))
                                })?;
                                crate::models::qwen3_5::paged_forward::run_paged_decode_step(
                                    token_id,
                                    &embed,
                                    &mut inner.layers,
                                    caches_ref,
                                    &inner.final_norm,
                                    &inner.lm_head,
                                    &layer_kinds,
                                    adapter,
                                    inner.cached_rope_deltas.unwrap_or(0),
                                )
                            },
                        )?;
                    marks_synced = true;
                    logits.squeeze(Some(&[1]))?
                };

                // Record the block-boundary GDN handles lazily (zero GPU syncs):
                // non-DFlash2 GDN never mutates state in-place, and the `y.eval()`
                // / `next_logits.eval()` below evaluates the step's GDN outputs in
                // the same single GPU pass. Any remaining lazy view is materialized
                // once at turn-end before `publish_turn_end_state`.
                if p.reuse_cache
                    && let Some(cur) = self
                        .paged_adapter
                        .as_ref()
                        .map(|adapter| adapter.current_token_count() as usize)
                    && cur > 0
                    && cur % block_size_us == 0
                    && let Some(linear) = self.caches.as_deref().and_then(
                        crate::models::qwen3_5::paged_forward::snapshot_materialized_linear_layer_caches,
                    )
                {
                    latest_ar_boundary = Some((cur, linear));
                }

                // Keep the GPU presence bitmap synchronized across serial and
                // budget-forced steps (retiring it once the sliding window fills).
                if presence_bitmap_active {
                    if generated_tokens.len() > p.presence_context_size as usize {
                        presence_bitmap_active = false;
                        presence_bitmap = None;
                    } else if let Some(bm) = presence_bitmap.as_mut() {
                        let _stream_ctx = StreamContext::new(generation_stream);
                        bm.mark_token(token_id)?;
                    }
                }

                if let Some(forced_id) = reasoning_tracker.take_forced_token() {
                    // Evaluate the decode step before discarding `next_logits` so
                    // its lazy paged KV writes and GDN state updates commit
                    // (matching `PendingDecodeEvaluation` in `engine/decode.rs`).
                    next_logits.eval();
                    let forced_id = forced_id as i32;
                    y = MxArray::from_int32(&[forced_id], &[1])?;
                    y.eval();
                    crate::array::maybe_clear_cache_for_paged_step(step);
                    continue;
                }

                let sampled_fused = if presence_bitmap_active {
                    let _stream_ctx = StreamContext::new(generation_stream);
                    if presence_bitmap.is_none() {
                        let ndim = next_logits.ndim()? as usize;
                        if ndim >= 1 {
                            let vocab = next_logits.shape_at((ndim - 1) as u32)? as usize;
                            if vocab > 0 && vocab <= (1 << 24) {
                                presence_bitmap =
                                    Some(crate::engine::penalties::PresenceBitmap::from_tokens(
                                        vocab,
                                        &generated_tokens,
                                    )?);
                            } else {
                                presence_bitmap_active = false;
                            }
                        } else {
                            presence_bitmap_active = false;
                        }
                    }
                    if let Some(bm) = presence_bitmap.as_ref() {
                        let res = crate::engine::penalties::try_sample_with_presence_bitmap(
                            &next_logits,
                            bm,
                            None,
                            p.presence_penalty,
                            reasoning_tracker.suppressed_open_token(),
                            sampling_config,
                        )?;
                        if res.is_none() {
                            presence_bitmap_active = false;
                            presence_bitmap = None;
                        }
                        res
                    } else {
                        None
                    }
                } else {
                    None
                };

                y = if let Some(t) = sampled_fused {
                    t
                } else {
                    let _stream_ctx = StreamContext::new(generation_stream);
                    let next_logits = apply_all_penalties_with_prompt_len(
                        next_logits,
                        &token_history,
                        expanded_tokens.len(),
                        &p,
                    )?;
                    let next_logits = crate::engine::penalties::apply_suppressed_open_token(
                        next_logits,
                        &reasoning_tracker,
                    )?;
                    sample(&next_logits, sampling_config)?
                };
                if metal_pipeline_supported {
                    MxArray::async_eval_arrays(&[&y]);
                    pending_eval.current = Some(y.clone());
                } else {
                    y.eval();
                }

                crate::array::maybe_clear_cache_for_paged_step(step);
            }

            Ok((generated_tokens, finish_reason, false))
        })();

        // Terminal lifecycle, mirroring `finalize_paged_turn`. The error path
        // always releases the request and returns. The success path is
        // resolved below so the session ends in exactly one of two states,
        // never a partial one: FULLY continuable (keep-live registered AND GDN
        // checkpoint stored AND history + image key published) or
        // NON-continuable (request released AND history cleared AND image key
        // None) so a follow-up text continue is safely rejected instead of
        // cold-prefilling image-placeholder ids as ordinary tokens.
        let (generated_tokens, finish_reason, last_in_cache) = match forward_result {
            Ok(t) => t,
            Err(e) => {
                self.dflash2_states.end_turn(0);
                if let Some(window) = self.dflash2_states.lane_window.take() {
                    self.dflash2_states.idle_lane.give_window(Some(window));
                }
                self.invalidate_dense_paged_session(&format!(
                    "VLM {mode_label} prefill/decode failure"
                ));
                return Err(e);
            }
        };

        // Build the saved history: the EXPANDED (image-placeholder) prompt plus
        // all generated tokens that were actually written into the target KV +
        // GDN caches (`last_in_cache` is true only when DFlash2 stopped on an
        // accepted draft token whose K/V + GDN row was already committed).
        let mut full_history = expanded_tokens.clone();
        if !generated_tokens.is_empty() {
            let kept = if last_in_cache {
                generated_tokens.len()
            } else {
                generated_tokens.len() - 1
            };
            full_history.extend_from_slice(&generated_tokens[..kept]);
        }

        // Keep-live registration must run before the GDN checkpoint, which
        // snapshots the live recurrent state; short-circuit `&&` preserves that
        // order. `remember_dense_gdn_history_checkpoint` snapshots from
        // `cached_token_history`, so publish the history first, then checkpoint.
        // Any failure downgrades to NON-continuable rather than discarding the
        // already-successful generation output.
        let keep_live_ok = p.reuse_cache
            && self
                .finalize_dense_manual_paged_turn(
                    &image_token_positions,
                    p.cache_salt,
                    full_history.len(),
                )
                .is_ok();
        let turn_end_snapshot = self.dflash2_turn_end_snapshot.take();
        let continuable = if keep_live_ok {
            // Publish a turn-end `Ordinary` image-keyed state covering all full
            // blocks of `prompt + reply` (GDN + `DraftContextWindow` when
            // DFlash2 ran) so a follow-up turn with a fresh `cacheOwnerId` or
            // after interleaved subagents matches the full `prompt + reply`.
            let last_full_block = (full_history.len() / block_size_us) * block_size_us;
            let turn_end_anchor = turn_end_snapshot
                .filter(|snap| snap.depth > 0 && snap.depth <= last_full_block)
                .or_else(|| {
                    latest_ar_boundary
                        .filter(|(depth, _)| *depth > 0 && *depth <= last_full_block)
                        .and_then(|(depth, linear)| {
                            crate::models::qwen3_5::paged_forward::materialize_linear_layer_caches(
                                &linear,
                            )
                            .ok()?;
                            Some(
                                crate::models::qwen3_5::dflash2_decode::TurnEndBoundarySnapshot {
                                    depth,
                                    linear,
                                    window: None,
                                },
                            )
                        })
                })
                .or_else(|| {
                    prefill_gdn_fallback
                        .filter(|(depth, _)| *depth > 0 && *depth <= last_full_block)
                        .map(|(depth, linear)| {
                            crate::models::qwen3_5::dflash2_decode::TurnEndBoundarySnapshot {
                                depth,
                                linear,
                                window: None,
                            }
                        })
                });
            if let Some(snap) = turn_end_anchor {
                let finalize_extra_keys = self.build_image_paged_extra_keys(
                    full_history.len(),
                    block_size,
                    &image_token_positions,
                );
                let _ = crate::models::qwen3_5::dflash2_turn::publish_turn_end_state(
                    self,
                    &full_history[..snap.depth],
                    &finalize_extra_keys,
                    p.cache_salt,
                    crate::models::qwen3_5::dflash2_state::paged::PagedAnchor {
                        linear: snap.linear,
                        window: snap.window,
                    },
                );
            }
            self.dflash2_states.end_turn(0);
            self.cached_token_history = full_history;
            self.cached_image_key = Some(image_cache_key);
            self.cached_paged_image_token_positions = image_token_positions.clone();
            match self.remember_dense_gdn_history_checkpoint() {
                Ok(_) => true,
                Err(error) => {
                    tracing::warn!(
                        target: "mlx_core::qwen3_5::paged",
                        "dense {mode_label} VLM GDN history checkpoint failed: {error}",
                    );
                    self.invalidate_dense_paged_session(&format!(
                        "VLM {mode_label} GDN history checkpoint failure"
                    ));
                    false
                }
            }
        } else {
            self.dflash2_states.end_turn(0);
            false
        };

        if continuable {
            // FULLY continuable: live KV + GDN recurrent state encode the image
            // context; `cached_image_key` records it (flat vision save contract).
        } else if self.caches.is_some() {
            // No-reuse, keep-live failure, or checkpoint failure: release the
            // request and reset to a pristine non-live state. `reset_caches_sync`
            // nulls `self.caches` (so `has_live_session()` reports false) and
            // clears token history, image key, rope deltas, and GDN checkpoints,
            // so a follow-up continue is rejected ("requires an initialized
            // session") instead of cold-prefilling image-placeholder ids.
            if p.reuse_cache {
                self.invalidate_dense_paged_session(&format!(
                    "non-continuable VLM {mode_label} completion"
                ));
            } else {
                self.discard_dense_paged_session();
            }
        }

        if let (Some((cb, _)), Some(mut ts)) = (stream, turn_streaming) {
            // Flush residual buffered bytes (mirrors flat / text paged
            // streaming) through the bundle's emitter — the default ChatML
            // `on_residual` suppresses reasoning text when include_reasoning
            // == false and emits the same chunk shape the inline flush built.
            let full_text = tokenizer
                .decode_sync(&generated_tokens, true)
                .unwrap_or_else(|e| {
                    tracing::warn!("Failed to decode generated tokens: {}", e);
                    String::new()
                });
            ts.flush_residual(&full_text, include_reasoning, cb.0);
        }

        let performance = if report_perf {
            let mut metrics = compute_performance_metrics(
                generation_start,
                first_token_instant,
                expanded_tokens.len() - cached_prefix_len_us,
                generated_tokens.len(),
            );
            if let Some(m) = metrics.as_mut() {
                profiler.fill_mtp_acceptance(m);
                profiler.fill_request_perf_metrics(m);
                m.prefix_match_source = Some(plan.prefix_match_source().to_string());
            }
            metrics
        } else {
            None
        };

        let pre_finalize_finish_reason = finish_reason.clone();
        let mut result = finalize_chat_result(
            &tokenizer,
            &generated_tokens,
            finish_reason,
            think_end_id,
            think_end_str.as_deref(),
            performance,
            include_reasoning,
            thinking_enabled,
            prompt_token_count,
            reasoning_tracker.outcome(),
        )?;
        if p.reuse_cache {
            let extra_eos_ids = self.extra_eos_ids();
            tokenizer.record_turn_token_history(
                p.cache_salt,
                &tokens,
                &generated_tokens,
                &pre_finalize_finish_reason,
                eos_token_id,
                &extra_eos_ids,
                false,
            );
        }
        result.cached_tokens = cached_prefix_len;

        if let Some((cb, _)) = stream {
            cb.call(
                Ok(ChatStreamChunk {
                    text: result.text.clone(),
                    done: true,
                    finish_reason: Some(result.finish_reason.clone()),
                    tool_calls: Some(result.tool_calls.clone()),
                    thinking: result.thinking.clone(),
                    thinking_enabled: Some(result.thinking_enabled),
                    num_tokens: Some(result.num_tokens),
                    prompt_tokens: Some(result.prompt_tokens),
                    reasoning_tokens: Some(result.reasoning_tokens),
                    reasoning_close: result.reasoning_close.clone(),
                    reasoning_cut_at: result.reasoning_cut_at,
                    reasoning_cycle_period: result.reasoning_cycle_period,
                    reasoning_stray_closes: result.reasoning_stray_closes,
                    raw_text: Some(result.raw_text.clone()),
                    public_raw_text: result.public_raw_text.clone(),
                    text_authoritative: Some(true),
                    cached_tokens: Some(cached_prefix_len),
                    performance: result.performance.clone(),
                    is_reasoning: None,
                    prompt_parts: None,
                }),
                ThreadsafeFunctionCallMode::NonBlocking,
            );
            return Ok(TurnOutput::Streamed);
        }

        Ok(TurnOutput::Complete(Box::new(result)))
    }

    /// The image prefill of `expanded_tokens` from `cached`, whose blocks
    /// carry `extra_keys`: its chunks reach the turn's state points
    /// ([`crate::models::qwen3_5::dflash2_turn::image_lane_prefill_with_options`]).
    #[cfg(any(test, feature = "test-hooks"))]
    #[allow(clippy::too_many_arguments)]
    pub fn vlm_lane_prefill(
        &mut self,
        expanded_tokens: &[u32],
        extra_keys: &[Vec<u64>],
        merge: &crate::engine::vision::VisionMerge,
        cached: u32,
        gdn_prefix_already_primed: bool,
        cache_salt: u64,
        reuse: bool,
        layer_kinds: &[crate::models::qwen3_5::decoder_layer::Qwen3_5LayerKind],
    ) -> Result<(
        MxArray,
        Vec<crate::models::qwen3_5::paged_forward::MaterializedGdnPrefixCheckpoint>,
    )> {
        self.vlm_lane_prefill_inner(
            expanded_tokens,
            extra_keys,
            Some(merge),
            None,
            merge.rope_deltas as i32,
            cached,
            gdn_prefix_already_primed,
            cache_salt,
            reuse,
            layer_kinds,
            false,
            false,
            false,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn vlm_lane_prefill_inner(
        &mut self,
        expanded_tokens: &[u32],
        extra_keys: &[Vec<u64>],
        merge: Option<&crate::engine::vision::VisionMerge>,
        suffix_position_ids: Option<&MxArray>,
        rope_deltas: i32,
        cached: u32,
        gdn_prefix_already_primed: bool,
        cache_salt: u64,
        reuse: bool,
        layer_kinds: &[crate::models::qwen3_5::decoder_layer::Qwen3_5LayerKind],
        retain_dflash2_for_decode: bool,
        capture_to_end: bool,
        live_continuation: bool,
    ) -> Result<(
        MxArray,
        Vec<crate::models::qwen3_5::paged_forward::MaterializedGdnPrefixCheckpoint>,
    )> {
        let embed = self.embedding.clone();
        let turn_cancel = self.turn_cancel.clone();
        let seq = crate::models::qwen3_5::dflash2_turn::DFlash2Target::lane_seq(self);
        let restored = match self.gdn_in_use.get(&seq) {
            Some(crate::engine::governor::ledger::UnitKey::Store(id)) => Some(*id),
            _ => None,
        };
        let chunk_rows = crate::models::qwen3_5::paged_forward::prefill_chunk_rows(
            self.cold_gdn_prefill_chunk_size(),
        );
        crate::models::qwen3_5::dflash2_turn::image_lane_prefill_with_options(
            self,
            expanded_tokens,
            extra_keys,
            cached,
            cache_salt,
            reuse,
            restored,
            chunk_rows,
            retain_dflash2_for_decode,
            capture_to_end,
            live_continuation,
            |inner| inner.dflash2.take(),
            |inner, draft| inner.dflash2 = Some(draft),
            |target, sink| {
                crate::models::qwen3_5::paged_forward::run_paged_vlm_prefill_suffix(
                    expanded_tokens,
                    merge,
                    suffix_position_ids,
                    rope_deltas,
                    cached,
                    gdn_prefix_already_primed,
                    &embed,
                    target,
                    layer_kinds,
                    turn_cancel.as_deref(),
                    Some(sink),
                )
            },
        )
    }
}
