//! GDN checkpoint store and prefix-state resolution.

use super::*;
use crate::engine::governor::ledger::UnitKey;
use crate::models::qwen3_5::dflash2_turn::{Keep, KeptPoints};

impl Qwen35Inner {
    fn find_dense_gdn_history_checkpoint(
        &mut self,
        tokens: &[u32],
        prefix_len: u32,
        expected_image_key: Option<u64>,
    ) -> Option<Vec<Qwen3_5LayerCache>> {
        let prefix_tokens = tokens.get(..prefix_len as usize)?;
        let checkpoint = self.gdn_last_history_checkpoint.as_ref()?;
        if checkpoint.owner_id != self.active_cache_owner_id
            || checkpoint.image_key != expected_image_key
            || checkpoint.tokens.as_slice() != prefix_tokens
        {
            return None;
        }
        let caches = clone_dense_linear_layer_caches(&self.config, &checkpoint.caches)?;
        self.gdn_restored_from = Some(UnitKey::History);
        Some(caches)
    }

    /// Writes the turn's history checkpoint, then ends the active
    /// sequence's replay-point use, so the point is stamped after the KV
    /// tail and the history (Splash `Engine::release`).
    pub fn remember_dense_gdn_history_checkpoint(
        &mut self,
    ) -> Result<DenseGdnCheckpointStoreTrace> {
        let result = self.store_dense_gdn_history_checkpoint();
        if let Some(seq_id) = self
            .paged_adapter
            .as_ref()
            .and_then(PagedKVCacheAdapter::active_seq_id)
        {
            self.end_gdn_use(seq_id);
        }
        result
    }

    fn store_dense_gdn_history_checkpoint(&mut self) -> Result<DenseGdnCheckpointStoreTrace> {
        let trace_enabled = inference_trace_enabled();
        let total_start = trace_enabled.then(std::time::Instant::now);
        let mut trace = DenseGdnCheckpointStoreTrace::default();
        if self.cached_token_history.is_empty() {
            self.gdn_last_history_checkpoint = None;
            return Ok(trace.finish(total_start));
        }
        if self.paged_gdn_state_dirty {
            // Refuse-to-persist: this turn's epilogue found the adapter and
            // the saved history disagreeing on the frontier, so the live GDN
            // state cannot be keyed on `cached_token_history`. Drop the stale
            // checkpoint too so no later lookup resurrects state that does not
            // match its token key. GDN-only — the adapter K/V stays.
            self.gdn_last_history_checkpoint = None;
            return Ok(trace.finish(total_start));
        }
        // The state cloned below is keyed on
        // `cached_token_history`, and a paged session's GDN state sits at the
        // adapter's recorded frontier (the paged forwards and rollbacks move
        // both together). A caller that publishes without first running
        // `check_dense_paged_frontier` (which arms the latch consumed above)
        // trips this in debug builds instead of storing state ≠ its key.
        #[cfg(debug_assertions)]
        if let Some(adapter) = self.paged_adapter.as_ref() {
            let gdn_frontier = adapter.request_tokens().len();
            debug_assert_eq!(
                gdn_frontier,
                self.cached_token_history.len(),
                "GDN history checkpoint key disagrees with the paged frontier",
            );
        }

        let eval_start = trace_enabled.then(std::time::Instant::now);
        eval_layer_caches(&self.caches)?;
        trace.eval_ms = eval_start.map(elapsed_ms).unwrap_or(0.0);
        let bytes = self
            .caches
            .as_deref()
            .map_or(0, Qwen3_5LayerCache::linear_state_bytes);
        let clone_start = trace_enabled.then(std::time::Instant::now);
        let Some(cloned) = crate::models::qwen3_5::dflash2_turn::publish_claimed(
            self,
            bytes,
            Keep::default(),
            |inner| {
                inner
                    .caches
                    .as_ref()
                    .and_then(|caches| clone_dense_linear_layer_caches(&inner.config, caches))
            },
        ) else {
            trace.clone_ms = clone_start.map(elapsed_ms).unwrap_or(0.0);
            return Ok(trace.finish(total_start));
        };
        let Some(caches) = cloned else {
            self.gdn_last_history_checkpoint = None;
            trace.clone_ms = clone_start.map(elapsed_ms).unwrap_or(0.0);
            return Ok(trace.finish(total_start));
        };
        trace.clone_ms = clone_start.map(elapsed_ms).unwrap_or(0.0);
        let token_clone_start = trace_enabled.then(std::time::Instant::now);
        let tokens = self.cached_token_history.clone();
        trace.token_clone_ms = token_clone_start.map(elapsed_ms).unwrap_or(0.0);

        let update_start = trace_enabled.then(std::time::Instant::now);
        self.gdn_last_history_checkpoint = Some(DenseGdnHistoryCheckpoint {
            owner_id: self.active_cache_owner_id.clone(),
            image_key: self.cached_image_key,
            tokens,
            caches,
            last_used: self.cache_recency.next(),
        });
        trace.update_ms = update_start.map(elapsed_ms).unwrap_or(0.0);
        trace.stored = true;
        Ok(trace.finish(total_start))
    }

    /// Test-only state oracle behind
    /// [`Qwen35FamilyCommand::GdnHistoryCheckpointOracleForTest`]: recompute GDN over
    /// the persisted history checkpoint's OWN token key from fresh caches and
    /// bit-compare every linear layer's conv/recurrent arrays against the
    /// checkpoint. `Ok(true)` iff the persisted state equals what its key
    /// claims. Catches any persistence surface holding state ahead of (or
    /// behind) its token count — including future ones.
    pub fn gdn_history_checkpoint_recompute_matches_for_test(&mut self) -> Result<bool> {
        let Some(checkpoint) = self.gdn_last_history_checkpoint.as_ref() else {
            return Err(Error::from_reason(
                "GDN state oracle: no history checkpoint is stored",
            ));
        };
        let tokens = checkpoint.tokens.clone();
        let reference = clone_dense_linear_layer_caches(&self.config, &checkpoint.caches)
            .ok_or_else(|| {
                Error::from_reason("GDN state oracle: checkpoint caches are not ready")
            })?;
        let mut recomputed = fresh_dense_layer_caches(&self.config);
        let embed = self.embedding.clone();
        crate::models::qwen3_5::paged_forward::run_gdn_only_prefill_materialized(
            &tokens,
            &embed,
            &mut self.layers,
            &mut recomputed,
            None,
        )?;
        for layer_idx in 0..self.config.num_layers as usize {
            if !self.config.is_linear_layer(layer_idx) {
                continue;
            }
            let (
                Qwen3_5LayerCache::Linear(checkpoint_arrays),
                Qwen3_5LayerCache::Linear(recomputed_arrays),
            ) = (&reference[layer_idx], &recomputed[layer_idx])
            else {
                return Err(Error::from_reason(format!(
                    "GDN state oracle: layer {layer_idx} is not Linear on both sides",
                )));
            };
            for slot in 0..2 {
                match (checkpoint_arrays.get(slot), recomputed_arrays.get(slot)) {
                    (None, None) => {}
                    (Some(a), Some(b)) => {
                        if !arrays_bits_equal_for_test(a, b)? {
                            return Ok(false);
                        }
                    }
                    _ => return Ok(false),
                }
            }
        }
        Ok(true)
    }

    pub fn find_dense_gdn_prefix_checkpoint(
        &mut self,
        tokens: &[u32],
        requested_prefix_len: u32,
        block_size: u32,
        extra_keys_per_block: &[Vec<u64>],
        cache_salt: u64,
    ) -> Option<(u32, Vec<Qwen3_5LayerCache>)> {
        let rung = find_longest_valid_gdn_checkpoint_index(
            &self.gdn_prefix_checkpoints,
            &self.active_cache_owner_id,
            tokens,
            requested_prefix_len,
            block_size,
            extra_keys_per_block,
            cache_salt,
            |checkpoint| dense_paged_linear_caches_ready(&self.config, Some(&checkpoint.caches)),
        );
        let rung_len = rung.map_or(0, |index| self.gdn_prefix_checkpoints[index].prefix_len);
        if let Some((id, depth, caches)) = crate::models::qwen3_5::dflash2_turn::stored_gdn_prefix(
            self,
            tokens,
            extra_keys_per_block,
            cache_salt,
            requested_prefix_len,
            rung_len,
        ) {
            self.gdn_restored_from = Some(UnitKey::Store(id));
            return Some((depth, caches));
        }
        let checkpoint_idx = rung?;
        let checkpoint = &self.gdn_prefix_checkpoints[checkpoint_idx];
        let prefix_len = checkpoint.prefix_len;
        let caches = clone_dense_linear_layer_caches(&self.config, &checkpoint.caches)?;
        // Successful lookup is an LRU touch. The model thread serializes all
        // turns, so moving the owner entry cannot race another request.
        let mut checkpoint = self.gdn_prefix_checkpoints.remove(checkpoint_idx)?;
        checkpoint.last_used = self.cache_recency.next();
        self.gdn_restored_from = Some(UnitKey::Ladder {
            owner_id: checkpoint.owner_id.clone(),
            prefix_len: checkpoint.prefix_len,
            final_block_hash: checkpoint.final_block_hash,
        });
        self.gdn_prefix_checkpoints.push_back(checkpoint);
        Some((prefix_len, caches))
    }

    fn remember_dense_gdn_materialized_prefix_checkpoint(
        &mut self,
        tokens: &[u32],
        block_size: u32,
        extra_keys_per_block: &[Vec<u64>],
        cache_salt: u64,
        checkpoint: crate::models::qwen3_5::paged_forward::MaterializedGdnPrefixCheckpoint,
    ) -> bool {
        let prefix_len = checkpoint.prefix_len;
        if !dense_paged_linear_caches_ready(&self.config, Some(&checkpoint.caches)) {
            return false;
        }
        let Some(block_hashes) = compute_paged_prefix_block_hashes(
            tokens,
            prefix_len,
            block_size,
            extra_keys_per_block,
            cache_salt,
        ) else {
            return false;
        };
        let Some(final_block_hash) = block_hashes.last().copied() else {
            return false;
        };
        let Some(prefix_tokens) = tokens.get(..prefix_len as usize) else {
            return false;
        };
        let bytes = Qwen3_5LayerCache::linear_state_bytes(&checkpoint.caches);
        if crate::models::qwen3_5::dflash2_turn::publish_claimed(
            self,
            bytes,
            Keep::default(),
            |_| (),
        )
        .is_none()
        {
            return false;
        }

        self.gdn_prefix_checkpoints.retain(|existing| {
            !(existing.owner_id == self.active_cache_owner_id
                && existing.prefix_len == prefix_len
                && existing.block_size == block_size
                && existing.final_block_hash == final_block_hash
                && existing.tokens.as_slice() == prefix_tokens)
        });
        self.gdn_prefix_checkpoints
            .push_back(DenseGdnPrefixCheckpoint {
                owner_id: self.active_cache_owner_id.clone(),
                prefix_len,
                block_size,
                final_block_hash,
                block_hashes,
                tokens: prefix_tokens.to_vec(),
                caches: checkpoint.caches,
                last_used: self.cache_recency.next(),
            });
        self.prune_dense_gdn_prefix_checkpoints();
        true
    }

    pub fn prune_dense_gdn_prefix_checkpoints(&mut self) {
        let caps = gdn_retention_caps(self.gdn_root_cache_owner_is_explicit);
        let active_owner_id = self.active_cache_owner_id.clone();
        let root_owner_id = self
            .gdn_root_cache_owner_id
            .get_or_insert_with(|| active_owner_id.clone())
            .clone();
        prune_gdn_checkpoints(&mut self.gdn_prefix_checkpoints, caps, &root_owner_id);
        self.sync_gdn_state_marks();
    }

    pub fn publish_dense_gdn_materialized_prefix_checkpoint(
        &mut self,
        tokens: &[u32],
        cache_salt: u64,
        checkpoints: Vec<crate::models::qwen3_5::paged_forward::MaterializedGdnPrefixCheckpoint>,
    ) {
        let Some(block_size) = self
            .paged_adapter
            .as_ref()
            .map(|adapter| adapter.block_size())
        else {
            return;
        };
        let extra_keys = self.build_image_paged_extra_keys(
            tokens.len(),
            block_size,
            &self.cached_paged_image_token_positions,
        );
        self.publish_dense_gdn_materialized_prefix_checkpoint_with_keys(
            tokens,
            &extra_keys,
            cache_salt,
            checkpoints,
        );
    }

    pub fn publish_dense_gdn_materialized_prefix_checkpoint_with_keys(
        &mut self,
        tokens: &[u32],
        extra_keys_per_block: &[Vec<u64>],
        cache_salt: u64,
        checkpoints: Vec<crate::models::qwen3_5::paged_forward::MaterializedGdnPrefixCheckpoint>,
    ) {
        if checkpoints.is_empty() {
            return;
        }
        let Some(block_size) = self
            .paged_adapter
            .as_ref()
            .map(|adapter| adapter.block_size())
        else {
            return;
        };
        // Ascending, so the deepest boundary is remembered last and is the
        // most recent entry the lookup prefers on a tie.
        for checkpoint in checkpoints {
            let prefix_len = checkpoint.prefix_len;
            let stored = self.remember_dense_gdn_materialized_prefix_checkpoint(
                tokens,
                block_size,
                extra_keys_per_block,
                cache_salt,
                checkpoint,
            );
            if tracing::enabled!(target: "mlx_core::inference", tracing::Level::INFO) {
                tracing::info!(
                    target: "mlx_core::inference",
                    event = "gdn_prefix_checkpoint_store",
                    prefix_tokens = prefix_len,
                    block_size,
                    cache_owner_id = %self.active_cache_owner_id,
                    cache_root_owner_id = %self.gdn_root_cache_owner_id.as_deref().unwrap_or(""),
                    stored,
                    retained_checkpoints = self.gdn_prefix_checkpoints.len(),
                    "dense GDN prefix checkpoint stored"
                );
            }
        }
    }

    /// Paged-prefill chunk size for EVERY paged prefill this model runs — the
    /// engine's `paged_prefill` and the hand-written sync/stream cores alike.
    ///
    /// Always positive: `paged_prefill_ranges` adds the GDN checkpoint
    /// boundary on top of the chunk cuts. The chunk length is the GEMM's M, so a different chunk size can change
    /// the sampled tokens of an otherwise identical request.
    ///
    /// A caller must read this BEFORE it takes the `&mut self` borrows the
    /// prefill needs (`&mut self.layers` + `&mut self.paged_adapter`); an inline
    /// call in the argument list does not borrow-check.
    pub fn cold_gdn_prefill_chunk_size(&self) -> i32 {
        crate::models::forward::paged_prefill_chunk_rows() as i32
    }

    pub fn prepare_dense_gdn_prefix_state(
        &mut self,
        tokens: &[u32],
        cached_prefix_len: u32,
        block_size: u32,
        extra_keys_per_block: &[Vec<u64>],
        cache_salt: u64,
        continued_live_prefix: bool,
    ) -> Result<DenseGdnPrefixPreparation> {
        let dirty = self.paged_gdn_state_dirty;
        let seq_id = self.begin_gdn_use();
        let mut result = self.prepare_dense_gdn_prefix_state_inner(
            tokens,
            cached_prefix_len,
            block_size,
            extra_keys_per_block,
            cache_salt,
            continued_live_prefix,
        );
        if matches!(result, Ok(None)) {
            self.gdn_restored_from = None;
            result = crate::models::qwen3_5::dflash2_turn::restart_turn_cold(
                self,
                tokens,
                extra_keys_per_block,
                cache_salt,
            )
            .and_then(|()| {
                self.prepare_dense_gdn_prefix_state_inner(
                    tokens,
                    0,
                    block_size,
                    extra_keys_per_block,
                    cache_salt,
                    false,
                )
            });
        }
        self.dflash2_states.state_read = None;
        let result = result.and_then(|preparation| {
            preparation.ok_or_else(|| {
                Error::from_reason("a cold restart left a disk state's KV without its GDN state")
            })
        });
        self.record_gdn_use(seq_id, result.is_ok());
        if let Ok(preparation) = &result {
            self.last_gdn_prefix_prepare_state = preparation.state;
            if dirty {
                // The armed latch skipped every live/history reuse arm inside,
                // so this preparation came from a recompute source
                // (checkpoint-ladder replay, cold sidecar, or full GDN
                // re-prefill over the prompt tokens) — the skew is healed.
                self.paged_gdn_state_dirty = false;
            }
        }
        result
    }

    fn prepare_dense_gdn_prefix_state_inner(
        &mut self,
        tokens: &[u32],
        cached_prefix_len: u32,
        block_size: u32,
        extra_keys_per_block: &[Vec<u64>],
        cache_salt: u64,
        continued_live_prefix: bool,
    ) -> Result<Option<DenseGdnPrefixPreparation>> {
        let image_aware_prefix = extra_keys_per_block.iter().any(|keys| !keys.is_empty());
        let trace_enabled = inference_trace_enabled();
        let inference_info_enabled =
            tracing::enabled!(target: "mlx_core::inference", tracing::Level::INFO);
        let prepare_start = (trace_enabled || inference_info_enabled).then(std::time::Instant::now);
        let cache_owner_id = self.active_cache_owner_id.clone();
        let cache_root_owner_id = self.gdn_root_cache_owner_id.clone().unwrap_or_default();
        let finish = |state: &'static str,
                      restored_prefix_tokens: u32,
                      replayed_prefix_tokens: u32|
         -> DenseGdnPrefixPreparation {
            if inference_info_enabled {
                tracing::info!(
                    target: "mlx_core::inference",
                    event = "gdn_prefix_prepare",
                    cache_owner_id = %cache_owner_id,
                    cache_root_owner_id = %cache_root_owner_id,
                    state,
                    cached_prefix_tokens = cached_prefix_len,
                    restored_prefix_tokens,
                    replayed_prefix_tokens,
                    elapsed_ms = prepare_start.map(elapsed_ms).unwrap_or(0.0),
                    "dense GDN prefix state prepared"
                );
            }
            let preparation = DenseGdnPrefixPreparation {
                state,
                cached_prefix_len,
                already_primed: cached_prefix_len > 0,
                restored_prefix_tokens,
                replayed_prefix_tokens,
            };
            debug_assert_eq!(
                preparation.already_primed,
                preparation.restored_prefix_tokens > 0 || preparation.replayed_prefix_tokens > 0,
                "dense GDN prefix preparation must account for every primed prefix"
            );
            preparation
        };
        // While the refuse-to-persist latch is armed, every arm that would
        // hand back live or history-keyed GDN state is skipped: that state's
        // frontier disagreed with its token key at the last epilogue. Control
        // falls to the recompute arms below, which derive state purely from
        // the prompt tokens (the wrapper clears the latch after one of them
        // runs).
        let gdn_state_dirty = self.paged_gdn_state_dirty;
        let gdn_caches_ready =
            dense_paged_linear_caches_ready(&self.config, self.caches.as_deref());
        if !gdn_state_dirty && gdn_caches_ready && continued_live_prefix {
            return Ok(Some(finish("live", cached_prefix_len, 0)));
        }

        let gdn_prefix_from_history = cached_prefix_len > 0
            && self.cached_token_history.len() == cached_prefix_len as usize
            && tokens.starts_with(&self.cached_token_history);
        if !gdn_state_dirty && gdn_caches_ready && gdn_prefix_from_history {
            return Ok(Some(finish("last_history", cached_prefix_len, 0)));
        }

        if !gdn_state_dirty && cached_prefix_len > 0 {
            let history_lookup_start = trace_enabled.then(std::time::Instant::now);
            let history_checkpoint =
                self.find_dense_gdn_history_checkpoint(tokens, cached_prefix_len, None);
            let history_lookup_ms = history_lookup_start.map(elapsed_ms);
            if let Some(checkpoint) = history_checkpoint {
                self.caches = Some(checkpoint);
                return Ok(Some(finish(
                    "last_history_checkpoint",
                    cached_prefix_len,
                    0,
                )));
            } else if trace_enabled {
                let history_checkpoint_len = self
                    .gdn_last_history_checkpoint
                    .as_ref()
                    .map_or(0, |checkpoint| checkpoint.tokens.len());
                let history_mismatch =
                    token_prefix_mismatch_trace(tokens, &self.cached_token_history);
                write_inference_trace(format_args!(
                    "[MLX_TRACE] qwen3.5-dense gdn_history_checkpoint_miss \
                     cached_prefix_tokens={} history_len={} checkpoint_len={} \
                     history_match={} history_mismatch_at={} prompt_token={} \
                     history_token={} history_lookup_ms={:.1}",
                    cached_prefix_len,
                    self.cached_token_history.len(),
                    history_checkpoint_len,
                    gdn_prefix_from_history,
                    history_mismatch.index,
                    history_mismatch.prompt_token,
                    history_mismatch.cached_token,
                    history_lookup_ms.unwrap_or(0.0)
                ));
            }
        }

        let prefix_checkpoint = self.find_dense_gdn_prefix_checkpoint(
            tokens,
            cached_prefix_len,
            block_size,
            extra_keys_per_block,
            cache_salt,
        );
        if let Some((restored_prefix_len, checkpoint)) = prefix_checkpoint {
            let replayed_prefix_len = cached_prefix_len
                .checked_sub(restored_prefix_len)
                .ok_or_else(|| {
                    Error::from_reason(
                        "dense GDN checkpoint is longer than the cached paged prefix",
                    )
                })?;
            if replayed_prefix_len == 0 {
                self.caches = Some(checkpoint);
                return Ok(Some(finish("checkpoint", restored_prefix_len, 0)));
            }
            if image_aware_prefix {
                if let Some(adapter) = self.paged_adapter.as_mut() {
                    let _ = adapter.release_request();
                }
                self.caches = Some(fresh_dense_layer_caches(&self.config));
                return Err(Error::from_reason(
                    "image-conditioned GDN prefix requires an exact checkpoint or the original image embeddings",
                ));
            }
            if self.state_restored_prefix() {
                return Ok(None);
            }

            let replay_suffix = tokens
                .get(restored_prefix_len as usize..cached_prefix_len as usize)
                .ok_or_else(|| {
                    Error::from_reason(
                        "dense paged GDN checkpoint replay range exceeds prompt length",
                    )
                })?;
            let embed = self.embedding.clone();
            let turn_cancel = self.turn_cancel.clone();
            let layers = &mut self.layers;
            replay_gdn_cache_and_commit(&mut self.caches, checkpoint, |staged| {
                crate::models::qwen3_5::paged_forward::run_gdn_only_prefill_materialized(
                    replay_suffix,
                    &embed,
                    layers,
                    staged,
                    turn_cancel.as_deref(),
                )
            })?;
            return Ok(Some(finish(
                "checkpoint_replay_materialized",
                restored_prefix_len,
                replayed_prefix_len,
            )));
        }

        let fresh_caches = fresh_dense_layer_caches(&self.config);
        if cached_prefix_len == 0 {
            self.caches = Some(fresh_caches);
            return Ok(Some(finish("cold", 0, 0)));
        }
        if image_aware_prefix {
            if let Some(adapter) = self.paged_adapter.as_mut() {
                let _ = adapter.release_request();
            }
            self.caches = Some(fresh_caches);
            return Err(Error::from_reason(
                "image-conditioned GDN prefix cannot be reconstructed from placeholder token ids",
            ));
        }
        if self.state_restored_prefix() {
            return Ok(None);
        }

        let prefix = tokens.get(..cached_prefix_len as usize).ok_or_else(|| {
            Error::from_reason("dense paged GDN prefix replay length exceeds prompt length")
        })?;
        let embed = self.embedding.clone();
        let turn_cancel = self.turn_cancel.clone();
        let layers = &mut self.layers;
        replay_gdn_cache_and_commit(&mut self.caches, fresh_caches, |staged| {
            crate::models::qwen3_5::paged_forward::run_gdn_only_prefill_materialized(
                prefix,
                &embed,
                layers,
                staged,
                turn_cancel.as_deref(),
            )
        })?;
        Ok(Some(finish("replay_materialized", 0, cached_prefix_len)))
    }

    /// The prepare's KV prefix came back with a disk state's chain, so only
    /// an exact GDN state at its end backs it: a replay would decode on a
    /// state the KV never had.
    fn state_restored_prefix(&self) -> bool {
        self.paged_adapter
            .as_ref()
            .is_some_and(PagedKVCacheAdapter::state_restored)
    }

    /// Restore only an identity-matched GDN sidecar for an image-bearing
    /// paged prefix. If no exact sidecar exists, install fresh recurrent caches;
    /// the caller must discard the K/V candidate and rerun the full image merge
    /// from position zero.
    pub fn prepare_dense_gdn_vlm_prefix_state(
        &mut self,
        tokens: &[u32],
        cached_prefix_len: u32,
        block_size: u32,
        extra_keys_per_block: &[Vec<u64>],
        cache_salt: u64,
        continued_live_prefix: bool,
        image_key: u64,
    ) -> Result<bool> {
        let dirty = self.paged_gdn_state_dirty;
        let seq_id = self.begin_gdn_use();
        let result = self.prepare_dense_gdn_vlm_prefix_state_inner(
            tokens,
            cached_prefix_len,
            block_size,
            extra_keys_per_block,
            cache_salt,
            continued_live_prefix,
            image_key,
        );
        self.dflash2_states.state_read = None;
        self.record_gdn_use(seq_id, result.is_ok());
        if result.is_ok() && dirty {
            // The armed latch skipped every live/history reuse arm inside, so
            // this preparation came from a recompute source (a prefill-time
            // prefix checkpoint, or fresh caches followed by the caller's
            // full image merge from position zero) — the skew is healed.
            // Mirrors the text twin's wrapper.
            self.paged_gdn_state_dirty = false;
        }
        result
    }

    fn prepare_dense_gdn_vlm_prefix_state_inner(
        &mut self,
        tokens: &[u32],
        cached_prefix_len: u32,
        block_size: u32,
        extra_keys_per_block: &[Vec<u64>],
        cache_salt: u64,
        continued_live_prefix: bool,
        image_key: u64,
    ) -> Result<bool> {
        if cached_prefix_len == 0 {
            self.caches = Some(fresh_dense_layer_caches(&self.config));
            return Ok(false);
        }

        // While the refuse-to-persist latch is armed, the live /
        // active-history / history-checkpoint arms are skipped exactly like
        // the text twin's: that state's frontier disagreed with its token key
        // at the last epilogue. The prefix-checkpoint arm below stays
        // available — it is prefill-time state keyed on grid positions, not
        // on the skewed end-of-turn history (the wrapper clears the latch
        // once a recompute arm has run).
        let gdn_state_dirty = self.paged_gdn_state_dirty;
        let caches_ready = dense_paged_linear_caches_ready(&self.config, self.caches.as_deref());
        if !gdn_state_dirty
            && caches_ready
            && continued_live_prefix
            && self.cached_image_key == Some(image_key)
        {
            return Ok(true);
        }
        let active_history_matches = caches_ready
            && self.cached_image_key == Some(image_key)
            && self.cached_token_history.len() == cached_prefix_len as usize
            && tokens.starts_with(&self.cached_token_history);
        if !gdn_state_dirty && active_history_matches {
            return Ok(true);
        }
        if !gdn_state_dirty
            && let Some(checkpoint) =
                self.find_dense_gdn_history_checkpoint(tokens, cached_prefix_len, Some(image_key))
        {
            self.caches = Some(checkpoint);
            return Ok(true);
        }
        // `find_dense_gdn_prefix_checkpoint` eagerly restores (installs / reads
        // from disk) the deepest state `<= cached_prefix_len`. Because a VLM
        // prefix only accepts an exact match (`restored_prefix_len ==
        // cached_prefix_len`), verify an exact-depth entry exists first so a
        // shallower state (when KV matched deeper than the deepest stored GDN
        // checkpoint) is never installed, discarded, and then installed a
        // second time during the shallow retry loop.
        let has_exact_store_depth = self
            .dflash2_states
            .store
            .lookup_within(
                super::super::dflash2_state::store::Lineage {
                    tokens,
                    extra_keys: extra_keys_per_block,
                    salt: cache_salt,
                },
                cached_prefix_len as usize,
            )
            .is_some_and(|hit| hit.depth == cached_prefix_len as usize);
        let has_exact_ladder_depth = !has_exact_store_depth
            && find_longest_valid_gdn_checkpoint_index(
                &self.gdn_prefix_checkpoints,
                &self.active_cache_owner_id,
                tokens,
                cached_prefix_len,
                block_size,
                extra_keys_per_block,
                cache_salt,
                |checkpoint| {
                    dense_paged_linear_caches_ready(&self.config, Some(&checkpoint.caches))
                },
            )
            .is_some_and(|idx| self.gdn_prefix_checkpoints[idx].prefix_len == cached_prefix_len);
        if (has_exact_store_depth || has_exact_ladder_depth)
            && let Some((restored_prefix_len, checkpoint)) = self.find_dense_gdn_prefix_checkpoint(
                tokens,
                cached_prefix_len,
                block_size,
                extra_keys_per_block,
                cache_salt,
            )
            && restored_prefix_len == cached_prefix_len
        {
            self.caches = Some(checkpoint);
            return Ok(true);
        }

        self.gdn_restored_from = None;
        self.caches = Some(fresh_dense_layer_caches(&self.config));
        Ok(false)
    }

    /// Deepest restorable VLM GDN state strictly within `1..=max_depth` on the
    /// exact image-keyed lineage (`dflash2_states.store` RAM/disk or ready
    /// `gdn_prefix_checkpoints`). Unready test ladder stubs (`caches` empty)
    /// are ignored so cold-restart tests keep their exact semantics.
    fn deepest_restorable_vlm_gdn_depth(
        &self,
        tokens: &[u32],
        max_depth: usize,
        block_size: u32,
        extra_keys_per_block: &[Vec<u64>],
        cache_salt: u64,
    ) -> Option<u32> {
        if max_depth == 0 || tokens.is_empty() {
            return None;
        }
        let store_depth = {
            let lineage = super::super::dflash2_state::store::Lineage {
                tokens,
                extra_keys: extra_keys_per_block,
                salt: cache_salt,
            };
            self.dflash2_states
                .store
                .deepest_accepted_within(lineage, max_depth, |id| {
                    super::super::dflash2_state::disk::restorable(self, id)
                })
                .map(|hit| hit.depth)
                .unwrap_or(0)
        };
        let max_depth_u32 = u32::try_from(max_depth).unwrap_or(u32::MAX);
        let ladder_depth = find_longest_valid_gdn_checkpoint_index(
            &self.gdn_prefix_checkpoints,
            &self.active_cache_owner_id,
            tokens,
            max_depth_u32,
            block_size,
            extra_keys_per_block,
            cache_salt,
            |checkpoint| dense_paged_linear_caches_ready(&self.config, Some(&checkpoint.caches)),
        )
        .map(|idx| self.gdn_prefix_checkpoints[idx].prefix_len as usize)
        .unwrap_or(0);
        let best = store_depth.max(ladder_depth);
        (best > 0).then(|| u32::try_from(best).unwrap_or(u32::MAX))
    }

    #[allow(clippy::too_many_arguments)]
    #[cfg_attr(feature = "test-hooks", allow(private_interfaces))]
    pub fn prepare_dense_vlm_paged_prefix(
        &mut self,
        tokens: &[u32],
        total_budget: u32,
        block_size: u32,
        extra_keys_per_block: &[Vec<u64>],
        reuse_cache: bool,
        allow_live_continue: bool,
        image_key: u64,
        cache_salt: u64,
    ) -> Result<engine::VlmPagedPrefixResolution> {
        let keep = if reuse_cache {
            crate::models::qwen3_5::dflash2_turn::Keep {
                tokens,
                keys: Some((extra_keys_per_block, cache_salt)),
            }
        } else {
            crate::models::qwen3_5::dflash2_turn::Keep::default()
        };
        let max_cache_hit_tokens = total_budget.saturating_sub(1);
        // A state on disk alone brings its image chain back with the KV
        // lookup, as a text prime's does (Splash `Cache::lookup` serves
        // every request alike).
        let disk_state = if reuse_cache {
            crate::models::qwen3_5::dflash2_turn::disk_state_depth(
                self,
                tokens,
                extra_keys_per_block,
                cache_salt,
                max_cache_hit_tokens,
            )
        } else {
            None
        };
        let candidate_plan_result =
            crate::models::qwen3_5::dflash2_turn::claimed(self, keep, |inner| {
                let adapter = inner.paged_adapter.as_mut().ok_or_else(|| {
                    Error::from_reason("prepare_dense_vlm_paged_prefix: paged_adapter is None")
                })?;
                if let Some(depth) = disk_state {
                    adapter.arm_state_restore(depth);
                }
                adapter
                    .prepare_turn_per_block_with_max_cache_hit_tokens(
                        0,
                        tokens,
                        total_budget,
                        allow_live_continue,
                        extra_keys_per_block,
                        cache_salt,
                        !reuse_cache,
                        max_cache_hit_tokens,
                    )
                    .map_err(Error::from_reason)
            });
        let candidate_plan = match candidate_plan_result {
            Ok(plan) => plan,
            Err(error) => {
                self.dflash2_states.state_read = None;
                self.invalidate_dense_paged_session("VLM paged-prefix preparation failure");
                return Err(error);
            }
        };

        let gdn_prefix_already_primed = match self.prepare_dense_gdn_vlm_prefix_state(
            tokens,
            candidate_plan.cached_prefix_len,
            block_size,
            extra_keys_per_block,
            cache_salt,
            candidate_plan.continued_live_prefix,
            image_key,
        ) {
            Ok(primed) => primed,
            Err(error) => {
                self.invalidate_dense_paged_session("VLM GDN-prefix preparation failure");
                return Err(error);
            }
        };

        // When KV matched deeper than any matching GDN state (e.g. Turn 1
        // registered extra reply blocks in KV beyond `prompt_replay`, or a
        // fresh `/v1/messages` `cacheOwnerId` / interleaved subagent cannot
        // continue seq 0 live), cap KV lookup to the deepest restorable
        // image-keyed GDN state instead of throwing away the entire prefix.
        if reuse_cache && candidate_plan.cached_prefix_len > 0 && !gdn_prefix_already_primed {
            let max_attempts = self
                .dflash2_states
                .store
                .bytes()
                .entries
                .saturating_add(self.gdn_prefix_checkpoints.len())
                .saturating_add(1);
            let mut cap = (candidate_plan.cached_prefix_len as usize).saturating_sub(1);
            for _ in 0..max_attempts {
                let Some(fallback_depth) = self.deepest_restorable_vlm_gdn_depth(
                    tokens,
                    cap,
                    block_size,
                    extra_keys_per_block,
                    cache_salt,
                ) else {
                    break;
                };
                let retry_disk_state = crate::models::qwen3_5::dflash2_turn::disk_state_depth(
                    self,
                    tokens,
                    extra_keys_per_block,
                    cache_salt,
                    fallback_depth,
                );
                let retry_plan = match crate::models::qwen3_5::dflash2_turn::claimed(
                    self,
                    keep,
                    |inner| {
                        let adapter = inner.paged_adapter.as_mut().ok_or_else(|| {
                            Error::from_reason(
                                "prepare_dense_vlm_paged_prefix: paged_adapter dropped before shallow retry",
                            )
                        })?;
                        if let Some(depth) = retry_disk_state {
                            adapter.arm_state_restore(depth);
                        }
                        adapter
                            .prepare_turn_per_block_with_max_cache_hit_tokens(
                                0,
                                tokens,
                                total_budget,
                                false,
                                extra_keys_per_block,
                                cache_salt,
                                false,
                                fallback_depth,
                            )
                            .map_err(Error::from_reason)
                    },
                ) {
                    Ok(plan) => plan,
                    Err(error) => {
                        self.dflash2_states.state_read = None;
                        self.invalidate_dense_paged_session(
                            "VLM shallow paged-prefix retry failure",
                        );
                        return Err(error);
                    }
                };
                if retry_plan.cached_prefix_len > 0 {
                    match self.prepare_dense_gdn_vlm_prefix_state(
                        tokens,
                        retry_plan.cached_prefix_len,
                        block_size,
                        extra_keys_per_block,
                        cache_salt,
                        retry_plan.continued_live_prefix,
                        image_key,
                    ) {
                        Ok(true) => {
                            return Ok(engine::VlmPagedPrefixResolution {
                                candidate_cached_prefix_len: candidate_plan.cached_prefix_len,
                                effective_plan: retry_plan,
                                gdn_prefix_already_primed: true,
                                downgraded_to_cold: false,
                            });
                        }
                        Ok(false) => {}
                        Err(error) => {
                            self.invalidate_dense_paged_session(
                                "VLM shallow GDN-prefix retry failure",
                            );
                            return Err(error);
                        }
                    }
                }
                cap = (fallback_depth as usize).saturating_sub(1);
                if cap == 0 {
                    break;
                }
            }
        }

        let resolution = engine::resolve_vlm_paged_prefix(
            candidate_plan,
            gdn_prefix_already_primed,
            || {
                // A cold restart restores no replay point, so it keeps none
                // (Splash retries a failed admission with skipCache).
                let keep = crate::models::qwen3_5::dflash2_turn::Keep::default();
                crate::models::qwen3_5::dflash2_turn::claimed(self, keep, |inner| {
                    inner
                        .paged_adapter
                        .as_mut()
                        .ok_or_else(|| Error::from_reason("prepare_dense_vlm_paged_prefix: paged_adapter dropped before cold restart"))?
                        .restart_prepared_turn_cold_per_block(
                        0,
                        tokens,
                        total_budget,
                        extra_keys_per_block,
                        cache_salt,
                        )
                        .map_err(Error::from_reason)
                })
                .map_err(|error| error.reason)
            },
        );
        match resolution {
            Ok(resolution) => Ok(resolution),
            Err(error) => {
                self.invalidate_dense_paged_session("VLM cold-restart failure");
                Err(Error::from_reason(error))
            }
        }
    }
}

impl Qwen35Inner {
    /// Ends `seq_id`'s earlier use and clears the lookup's hit record; the
    /// prepare that follows sets it again. `None` without an active request.
    fn begin_gdn_use(&mut self) -> Option<SeqId> {
        self.gdn_restored_from = None;
        let seq_id = self
            .paged_adapter
            .as_ref()
            .and_then(PagedKVCacheAdapter::active_seq_id)?;
        self.end_gdn_use(seq_id);
        Some(seq_id)
    }

    /// The replay point a prepare restored from goes InUse for the turn
    /// (Splash `StateCache::useState`).
    fn record_gdn_use(&mut self, seq_id: Option<SeqId>, ok: bool) {
        let restored = self.gdn_restored_from.take();
        if ok && let (Some(seq_id), Some(key)) = (seq_id, restored) {
            if let UnitKey::Store(id) = key {
                self.dflash2_states.use_restored(seq_id, id);
            }
            self.gdn_in_use.insert(seq_id, key);
        }
    }

    /// Ends `seq_id`'s use: the point, if still held, becomes the newest of
    /// its class (Splash `StateCache::unuse`).
    pub fn end_gdn_use(&mut self, seq_id: SeqId) {
        let Some(key) = self.gdn_in_use.remove(&seq_id) else {
            return;
        };
        let stamp = self.cache_recency.next();
        match key {
            UnitKey::Ladder {
                owner_id,
                prefix_len,
                final_block_hash,
            } => {
                for entry in self.gdn_prefix_checkpoints.iter_mut().filter(|entry| {
                    entry.owner_id == owner_id
                        && entry.prefix_len == prefix_len
                        && entry.final_block_hash == final_block_hash
                }) {
                    entry.last_used = stamp;
                }
            }
            UnitKey::History => {
                if let Some(entry) = self.gdn_last_history_checkpoint.as_mut() {
                    entry.last_used = stamp;
                }
            }
            UnitKey::Store(_) => self.dflash2_states.end_restored(seq_id),
            UnitKey::Owner(_)
            | UnitKey::Extent
            | UnitKey::DeadLeaves
            | UnitKey::Vision(_)
            | UnitKey::StoreChain(_)
            | UnitKey::DraftContext(_) => {}
        }
    }

    #[cfg(any(test, feature = "test-hooks"))]
    pub fn gdn_in_use_for_test(&self, seq_id: SeqId) -> Option<&UnitKey> {
        self.gdn_in_use.get(&seq_id)
    }

    fn kept_points<'a>(&self, keep: Keep<'a>) -> KeptPoints<'a> {
        keep.points(
            self.paged_adapter
                .as_ref()
                .map(PagedKVCacheAdapter::block_size),
        )
    }

    fn ladder_key(entry: &DenseGdnPrefixCheckpoint) -> UnitKey {
        UnitKey::Ladder {
            owner_id: entry.owner_id.clone(),
            prefix_len: entry.prefix_len,
            final_block_hash: entry.final_block_hash,
        }
    }

    /// The ladder and history entries, each with its stamp, GDN bytes and
    /// chain, whether a turn uses it, and whether `keep` or a waiting
    /// prompt restores through it.
    pub fn gdn_state_units(
        &self,
        keep: Keep<'_>,
        wanted: &crate::engine::governor::ledger::WantedChains,
    ) -> Vec<crate::models::qwen3_5::dflash2_turn::GdnStateUnit> {
        use crate::models::qwen3_5::dflash2_turn::GdnStateUnit;
        let kept = self.kept_points(keep);
        let in_use = |key: &UnitKey| self.gdn_in_use.values().any(|used| used == key);
        let ladder = self.gdn_prefix_checkpoints.iter().map(|entry| {
            let key = Self::ladder_key(entry);
            GdnStateUnit {
                in_use: in_use(&key),
                key,
                stamp: entry.last_used,
                bytes: Qwen3_5LayerCache::linear_state_bytes(&entry.caches),
                mark: Some(entry.final_block_hash),
                kept: kept.keeps(&entry.tokens, Some(&entry.block_hashes)),
                wanted: wanted.keeps(&entry.tokens),
            }
        });
        let history = self
            .gdn_last_history_checkpoint
            .as_ref()
            .map(|entry| GdnStateUnit {
                key: UnitKey::History,
                stamp: entry.last_used,
                bytes: Qwen3_5LayerCache::linear_state_bytes(&entry.caches),
                mark: None,
                in_use: in_use(&UnitKey::History),
                kept: kept.keeps(&entry.tokens, None),
                wanted: wanted.keeps(&entry.tokens),
            });
        ladder.chain(history).collect()
    }

    pub fn drop_gdn_state(&mut self, key: &UnitKey) -> bool {
        let dropped = match key {
            UnitKey::Ladder {
                owner_id,
                prefix_len,
                final_block_hash,
            } => {
                let before = self.gdn_prefix_checkpoints.len();
                self.gdn_prefix_checkpoints.retain(|entry| {
                    !(entry.owner_id == *owner_id
                        && entry.prefix_len == *prefix_len
                        && entry.final_block_hash == *final_block_hash)
                });
                self.gdn_prefix_checkpoints.len() < before
            }
            UnitKey::History => self.gdn_last_history_checkpoint.take().is_some(),
            UnitKey::Store(_)
            | UnitKey::Owner(_)
            | UnitKey::Extent
            | UnitKey::DeadLeaves
            | UnitKey::Vision(_)
            | UnitKey::StoreChain(_)
            | UnitKey::DraftContext(_) => false,
        };
        if dropped {
            self.sync_gdn_state_marks();
        }
        dropped
    }

    /// Each ladder entry and parked DFlash2 state marks the block it sits
    /// on, so `allocate` never takes the chain a state restores through
    /// (Splash `StateMarks`).
    pub fn sync_gdn_state_marks(&self) {
        if let Some(adapter) = self.paged_adapter.as_ref() {
            let rungs = self
                .gdn_prefix_checkpoints
                .iter()
                .map(|entry| entry.final_block_hash);
            adapter.set_state_marks(rungs.chain(self.dflash2_states.store.marks()));
        }
    }

    /// Drops every ladder rung and the history entry, then re-syncs marks.
    #[cfg(any(test, feature = "test-hooks"))]
    pub fn drop_gdn_states_for_test(&mut self) {
        self.gdn_prefix_checkpoints.clear();
        self.gdn_last_history_checkpoint = None;
        self.sync_gdn_state_marks();
    }

    /// `(prefix_len, final_block_hash, last_used)` of every ladder entry.
    #[cfg(any(test, feature = "test-hooks"))]
    pub fn ladder_entries_for_test(&self) -> Vec<(u32, u64, u64)> {
        self.gdn_prefix_checkpoints
            .iter()
            .map(|entry| (entry.prefix_len, entry.final_block_hash, entry.last_used))
            .collect()
    }

    /// The dirty latch and the invalidations it counted.
    #[cfg(any(test, feature = "test-hooks"))]
    pub fn gdn_dirty_for_test(&self) -> (bool, u64) {
        (self.paged_gdn_state_dirty, self.paged_mtp_gdn_invalidations)
    }

    /// The history checkpoint's tokens and cells.
    #[cfg(any(test, feature = "test-hooks"))]
    pub fn history_checkpoint_for_test(&self) -> Option<(&[u32], &[Qwen3_5LayerCache])> {
        self.gdn_last_history_checkpoint
            .as_ref()
            .map(|entry| (entry.tokens.as_slice(), entry.caches.as_slice()))
    }

    #[cfg(any(test, feature = "test-hooks"))]
    pub fn history_stamp_for_test(&self) -> Option<u64> {
        self.gdn_last_history_checkpoint
            .as_ref()
            .map(|entry| entry.last_used)
    }

    /// `seq_id` uses the ladder entry on `final_block_hash`, as a prepare
    /// that restored from it records.
    #[cfg(any(test, feature = "test-hooks"))]
    #[allow(clippy::expect_used)]
    pub fn use_ladder_entry_for_test(&mut self, seq_id: SeqId, final_block_hash: u64) {
        let key = self
            .gdn_prefix_checkpoints
            .iter()
            .find(|entry| entry.final_block_hash == final_block_hash)
            .map(Self::ladder_key)
            .expect("a ladder entry on the hash");
        self.gdn_in_use.insert(seq_id, key);
    }

    #[cfg(any(test, feature = "test-hooks"))]
    pub fn push_ladder_entry_for_test(
        &mut self,
        prefix_len: u32,
        block_hashes: Vec<u64>,
        tokens: Vec<u32>,
        caches: Vec<Qwen3_5LayerCache>,
        last_used: u64,
    ) {
        let block_size = self
            .paged_adapter
            .as_ref()
            .map_or(16, PagedKVCacheAdapter::block_size);
        self.gdn_prefix_checkpoints
            .push_back(DenseGdnPrefixCheckpoint {
                owner_id: self.active_cache_owner_id.clone(),
                prefix_len,
                block_size,
                final_block_hash: block_hashes.last().copied().unwrap_or_default(),
                block_hashes,
                tokens,
                caches,
                last_used,
            });
        self.sync_gdn_state_marks();
    }
}
