use super::*;

impl Decoder {
    /// Flat CUDA deferred-GDN verification pass: folds any pending previous
    /// cycle's accepted GDN rows in-register via `fused_step_deferred_with_gate`,
    /// avoids building `R` full `DecoderState`s, submits asynchronously, and
    /// returns lazy `[R, vocab]` logits + a lightweight [`DeferredVerifyTicket`]
    /// so `accept` evaluates logits + argmax in a single GPU sync.
    pub fn verify_chunk_deferred(
        &mut self,
        tokens: &[u32],
    ) -> Result<(MxArray, DeferredVerifyTicket)> {
        if tokens.is_empty() || tokens.len() > 4 {
            return Err(Error::from_reason("Qwen4 verification width must be 1-4"));
        }
        if self.paged.is_some() {
            return Err(Error::from_reason(
                "Qwen4 deferred CUDA verification requires flat KV",
            ));
        }
        self.rotary_tables.get_mut().clear();
        self.cuda_verify_final_window = None;
        self.cuda_verify_final_normed = None;
        let base_history_len = self.history.len();
        let layers = self.config.num_hidden_layers;
        let started = std::time::Instant::now();
        self.verification = Some(Vec::new());
        self.cuda_verify_gdn_tape = Some(vec![None; layers]);
        self.cuda_verify_row_caches = Some(vec![vec![LayerCache::default(); layers]; tokens.len()]);
        let pass = std::mem::replace(&mut self.decode_pass, true);
        let result = (|| {
            self.prefill_chunk_inner(tokens, &[], None, false)?;
            let window = self.cuda_verify_final_window.take().ok_or_else(|| {
                Error::from_reason("Qwen4 deferred verification lost its final window")
            })?;
            let normed = self.cuda_verify_final_normed.take();
            let (mixed, _) = self.hyper_rows(
                &window,
                "hyper_connection_mixer",
                "output_hc",
                false,
                normed.as_ref(),
            )?;
            let logits = self
                .linear_rows(&mixed, "lm_head.weight", "output.weight")?
                .reshape(&[tokens.len() as i64, -1])?;
            self.verification = None;
            let gdn_tapes = self.cuda_verify_gdn_tape.take().ok_or_else(|| {
                Error::from_reason("Qwen4 deferred verification lost its GDN tapes")
            })?;
            let row_caches = self.cuda_verify_row_caches.take().ok_or_else(|| {
                Error::from_reason("Qwen4 deferred verification lost its row caches")
            })?;
            // Submit all caches, GDN tapes, hidden taps, and logits in one
            // non-blocking CUDA async batch (logits LAST so `accept`'s argmax
            // eval drains the entire verify wave in a single GPU sync).
            let mut completed: Vec<&MxArray> = Vec::new();
            completed.extend(self.caches.iter().flat_map(LayerCache::arrays));
            for tape in gdn_tapes.iter().flatten() {
                completed.push(&tape.qkv);
                completed.push(&tape.k);
                completed.push(&tape.v);
                completed.push(&tape.g);
                completed.push(&tape.beta);
            }
            if let Some(taps) = &self.hidden_taps {
                completed.extend(taps.last_pass_arrays().iter());
            }
            completed.push(&logits);
            Self::cuda_async_eval(&completed);
            Ok((
                logits,
                DeferredVerifyTicket {
                    base_history_len,
                    rows: tokens.len(),
                    gdn_tapes,
                    row_caches,
                },
            ))
        })();
        self.decode_pass = pass;
        self.rotary_tables.get_mut().clear();
        match result {
            Ok(verified) => {
                self.observe_pass(tokens.len(), started.elapsed());
                Ok(verified)
            }
            Err(error) => {
                self.reset();
                Err(error)
            }
        }
    }

    /// Commit `keep` of `total_written` rows from a [`DeferredVerifyTicket`]:
    /// rolls back `history`, non-GDN caches, and 2D `[3, 10240]` GDN conv
    /// state (when `keep < total_written`), and arms `cuda_pending_gdn[i]` so
    /// the next cycle folds the `keep` accepted GDN rows in-register.
    pub fn commit_deferred_verify(
        &mut self,
        mut ticket: DeferredVerifyTicket,
        keep: usize,
        total_written: usize,
    ) -> Result<()> {
        if keep == 0 || keep > total_written || total_written != ticket.rows {
            return Err(Error::from_reason(format!(
                "Qwen4 deferred verify commit keeps {keep} of {total_written} rows (ticket has {})",
                ticket.rows
            )));
        }
        self.history.truncate(ticket.base_history_len + keep);
        let kept_caches = ticket
            .row_caches
            .get(keep - 1)
            .ok_or_else(|| Error::from_reason("Qwen4 deferred verify ticket missing kept row"))?;
        self.ensure_cuda_pending_gdn_len();
        let layers = self.config.num_hidden_layers;
        let conv_hist = (self.config.linear_conv_kernel_dim.saturating_sub(1)) as i64;
        for i in 0..layers {
            let saved = &kept_caches[i];
            let cache = &mut self.caches[i];
            if self.config.ple_layer_ids.contains(&(i + 1)) {
                cache.ple_conv = saved.ple_conv.clone();
            }
            if self.config.linear(i) {
                if let Some(tape) = ticket.gdn_tapes[i].take() {
                    if keep < total_written {
                        let qkv_2d = tape.lane_qkv_2d()?;
                        let keep_i64 = keep as i64;
                        let new_conv = if keep_i64 >= conv_hist {
                            qkv_2d.slice_axis(0, keep_i64 - conv_hist, keep_i64)?
                        } else {
                            let old_conv = match tape.pre_conv {
                                Some(prev) => prev,
                                None => MxArray::zeros(
                                    &[conv_hist, qkv_2d.shape_at(1)?],
                                    Some(qkv_2d.dtype()?),
                                )?,
                            };
                            let kept_old = old_conv.slice_axis(0, keep_i64, conv_hist)?;
                            let kept_new = qkv_2d.slice_axis(0, 0, keep_i64)?;
                            MxArray::concatenate(&kept_old, &kept_new, 0)?
                        };
                        cache.conv = Some(new_conv);
                    }
                    self.cuda_pending_gdn[i] = Some(CudaPendingGdn {
                        k: tape.k,
                        v: tape.v,
                        g: tape.g,
                        beta: tape.beta,
                        keep,
                        prev_indices: None,
                        accepted_nodes: (0..keep as i32).collect(),
                        row_offset: tape.row_offset,
                        row_len: tape.row_len,
                    });
                } else {
                    cache.conv = saved.conv.clone();
                    cache.recurrent = saved.recurrent.clone();
                    self.cuda_pending_gdn[i] = None;
                }
            } else {
                cache.keys = saved.keys.clone();
                cache.values = saved.values.clone();
                cache.flat_kv_rows = saved.flat_kv_rows;
                cache.index_tail = saved.index_tail.clone();
                cache.index_keys = saved.index_keys.clone();
                cache.flat_index_blocks = saved.flat_index_blocks;
                cache.index_blocks = saved.index_blocks;
            }
        }
        Ok(())
    }

    /// Flat CUDA deferred-GDN tree verification pass (`T in 1..=16`):
    /// - Layer-1 PLE uses tree-aware n-gram hashing + dilated conv (`conv_taps`)
    /// - 36L GDN uses `gdn::prepare_tree` + `gdn::tree_step_deferred_with_gate`
    /// - 12L QSA FullAttn uses `qk_norm_rope_kv_store_tree` + `sdpa_tree_few` /
    ///   `qsa_sparse_sdpa_cuda(mask_mode = 1)`
    /// - 48L MoE + 97× mHC run natively for `M in 1..=16`
    ///
    /// Returns lazy `[T, vocab]` logits + [`TreeVerifyTicket`] submitted
    /// asynchronously in one CUDA wave so `argmax` drains in a single GPU sync.
    pub fn verify_tree_deferred(
        &mut self,
        tree: &crate::models::qwen3_5::verify_tree::VerifyTree,
        views: &crate::models::qwen3_5::verify_tree::TreeDeviceViews,
    ) -> Result<(MxArray, TreeVerifyTicket)> {
        self.verify_tree_deferred_head(tree, views, false)
    }

    /// Flat or paged BF16 CUDA deferred-GDN tree verification pass (`T in 1..=16`).
    /// When `greedy_argmax` is true and [`Self::supports_lm_head_greedy`] holds,
    /// returns `[T]` `Int32` argmax token IDs directly without materializing
    /// `[T, vocab]` logits.
    pub(in super::super) fn verify_tree_deferred_head(
        &mut self,
        tree: &crate::models::qwen3_5::verify_tree::VerifyTree,
        views: &crate::models::qwen3_5::verify_tree::TreeDeviceViews,
        greedy_argmax: bool,
    ) -> Result<(MxArray, TreeVerifyTicket)> {
        let t = tree.len();
        if !(1..=crate::models::qwen3_5::verify_tree::MAX_TREE_NODES).contains(&t) {
            return Err(Error::from_reason(format!(
                "Qwen4 tree verification width {t} outside 1..={}",
                crate::models::qwen3_5::verify_tree::MAX_TREE_NODES
            )));
        }
        if views.tree_len != t {
            return Err(Error::from_reason(format!(
                "Qwen4 tree views len {} != tree len {t}",
                views.tree_len
            )));
        }
        if !super::super::cuda_qwen4_fast_enabled()
            || (self.paged.is_some()
                && !matches!(
                    self.config.kv_format,
                    crate::transformer::KvFormat::Bf16 | crate::transformer::KvFormat::Nvfp4
                ))
        {
            return Err(Error::from_reason(
                "Qwen4 deferred CUDA tree verification requires BF16/NVFP4 CUDA fast mode",
            ));
        }
        self.settle_metal_pending_gdn()?;
        self.rotary_tables.get_mut().clear();
        let base_history_len = self.history.len();
        let layers = self.config.num_hidden_layers;
        let started = std::time::Instant::now();
        let mut recorded_paged = false;
        if let Some(adapter) = self.paged.as_mut() {
            if adapter.request_tokens() != self.history.as_slice() {
                return Err(Error::from_reason(format!(
                    "Qwen4 paged tree verify token cursor ({}) != history ({})",
                    adapter.request_tokens().len(),
                    self.history.len()
                )));
            }
            adapter
                .record_tokens(&tree.tokens)
                .map_err(Error::from_reason)?;
            recorded_paged = true;
        }
        self.verification = Some(Vec::new());
        let pass = std::mem::replace(&mut self.decode_pass, true);
        let result = (|| {
            // Launch async parallel PLE gather/decode (or fall back to row
            // prefetch) and prefetch token embeddings BEFORE Layer 0 runs so
            // SSD/mmap I/O + LUT decode overlaps with Layer 0 GPU compute.
            let mut pending_ple = self.begin_async_ple_tree(&tree.tokens, &tree.parent)?;
            let emb_key = self.key("embed_tokens.weight", "token_embd.weight");
            let emb_prefetch: Vec<(String, usize)> = tree
                .tokens
                .iter()
                .map(|&tok| (emb_key.clone(), tok as usize))
                .collect();
            self.weights.prefetch_rows(&emb_prefetch)?;
            if pending_ple.is_none() {
                self.prefetch_tree_ple_rows(&tree.tokens, &tree.parent)?;
            }
            let ple_taps_i32 = if self.config.ple_layer_ids.is_empty() {
                None
            } else {
                Some(tree.ple_conv_taps_i32()?)
            };

            // Layer-0 token embeddings -> 4 hyper-connection streams [1, T, 4H] BF16.
            let row_ids: Vec<usize> = tree.tokens.iter().map(|&tok| tok as usize).collect();
            let emb = self.weights.lookup_rows(&emb_key, &row_ids)?.reshape(&[
                1,
                t as i64,
                self.config.hidden_size as i64,
            ])?;
            let emb = if emb.dtype()? == DType::BFloat16 {
                emb
            } else {
                emb.astype(DType::BFloat16)?
            };
            let mut x = MxArray::tile(&emb, &[1, 1, self.config.hc_count as i32])?;
            let dtype = x.dtype()?;

            let mut gdn_tapes: Vec<Option<VerifyGdnLayerTape>> = vec![None; layers];
            let mut ple_tapes: Vec<Option<VerifyPleLayerTape>> = vec![None; layers];
            let mut attn_tapes: Vec<Option<VerifyAttnLayerTape>> = vec![None; layers];
            let mut qsa_block_selection: Option<(
                crate::kernels::qwen4::PagedQsaBlockSelection,
                usize,
            )> = None;
            let last_qsa_layer = (0..layers).rev().find(|&l| !self.config.linear(l));
            let export_blocks_enabled = self.hidden_taps.is_some();
            let mut attn_normed: Option<MxArray> = None;
            let paged_tree_plan = if self.paged.is_some() {
                Some(self.build_paged_tree_qsa_plan(tree)?)
            } else {
                None
            };

            self.begin_taps();
            for i in 0..layers {
                self.check_cancelled()?;
                let has_ple = self.config.ple_layer_ids.contains(&(i + 1));
                if has_ple {
                    let ple_started = std::time::Instant::now();
                    let ple_emb = match self.finish_async_ple(&mut pending_ple, i, dtype)? {
                        Some(emb) => emb,
                        None => self.ple_embeddings_tree(&tree.tokens, &tree.parent, i, dtype)?,
                    };
                    self.weights.live.record_tree_ple(ple_started.elapsed());
                    let (pk, pv) = self.ple_projections(&ple_emb, i)?;
                    let pre_ple_conv = self.caches[i].ple_conv.clone();
                    let taps = ple_taps_i32.as_ref().ok_or_else(|| {
                        Error::from_reason("Qwen4 tree PLE missing ple_conv_taps_i32")
                    })?;
                    let (out_x, conv_in) =
                        self.ple_mix_tree_cuda(&x, &pk, &pv, i, pre_ple_conv.as_ref(), taps)?;
                    ple_tapes[i] = Some(VerifyPleLayerTape {
                        pre_conv: pre_ple_conv,
                        conv_in,
                    });
                    x = out_x;
                    attn_normed = None;
                }

                let (mixed, gate) = self.hyper_rows(
                    &x,
                    &format!("layers.{i}.attn_hyper_connection"),
                    &format!("blk.{i}.hc_attn"),
                    true,
                    attn_normed.as_ref(),
                )?;
                self.tap_layer_mix(i, &mixed)?;
                let mut cache = std::mem::take(&mut self.caches[i]);
                let branch = if self.config.linear(i) {
                    let p = format!("layers.{i}.linear_attn");
                    let g = format!("blk.{i}");
                    let projections = self.gdn_projections(&mixed, &p, &g)?;
                    let (out, tape) =
                        self.cuda_verify_gdn_tree(&projections, i, &mut cache, views)?;
                    gdn_tapes[i] = Some(tape);
                    self.caches[i] = cache;
                    self.linear_rows(
                        &out,
                        &format!("{p}.out_proj.weight"),
                        &format!("{g}.ssm_out.weight"),
                    )?
                } else {
                    let projections = self.attention_projections(&mixed, i)?;
                    let export_blocks = export_blocks_enabled && Some(i) == last_qsa_layer;
                    let (out, tape, block_sel) = self.cuda_verify_attention_tree(
                        &mixed,
                        i,
                        &mut cache,
                        &projections,
                        tree,
                        views,
                        paged_tree_plan.as_ref(),
                        export_blocks,
                    )?;
                    attn_tapes[i] = Some(tape);
                    if let Some(sel) = block_sel {
                        qsa_block_selection = Some((sel, 0));
                    }
                    self.caches[i] = cache;
                    self.linear_rows(
                        &out,
                        &format!("layers.{i}.self_attn.o_proj.weight"),
                        &format!("blk.{i}.attn_output.weight"),
                    )?
                };
                let gate = gate.ok_or_else(|| {
                    Error::from_reason("Qwen4 tree attention is missing its injection gate")
                })?;
                let (x_mid, mlp_normed) = self.inject_for_mlp(&x, &branch, &gate, i, true)?;
                let (mixed, gate) = self.hyper_rows(
                    &x_mid,
                    &format!("layers.{i}.mlp_hyper_connection"),
                    &format!("blk.{i}.hc_ffn"),
                    true,
                    mlp_normed.as_ref(),
                )?;
                let branch = self.moe_rows(&mixed, i)?;
                let gate = gate.ok_or_else(|| {
                    Error::from_reason("Qwen4 tree MLP is missing its injection gate")
                })?;
                let next_layer = i + 1;
                let (next_x, next_normed) = if next_layer < layers {
                    if !self.config.ple_layer_ids.contains(&(next_layer + 1)) {
                        self.inject_for_hyper(
                            &x_mid,
                            &branch,
                            &gate,
                            &format!("layers.{next_layer}.attn_hyper_connection.hc_norm.weight"),
                            &format!("blk.{next_layer}.hc_attn_norm.weight"),
                            true,
                        )?
                    } else {
                        (Self::inject(&x_mid, &branch, &gate)?, None)
                    }
                } else if !self.in_mtp() {
                    self.inject_for_hyper(
                        &x_mid,
                        &branch,
                        &gate,
                        "hyper_connection_mixer.hc_norm.weight",
                        "output_hc_norm.weight",
                        true,
                    )?
                } else {
                    (Self::inject(&x_mid, &branch, &gate)?, None)
                };
                // Match Solo AR (`device_routes.rs`): submit Layer 0 immediately so
                // GPU overlaps with Layer-1 PLE reads, then halfway through the trunk
                // (2 mid-pass waves + final logits wave = 3 commits total, avoiding
                // unnecessary CUDA graph splits).
                let mid_layer = (layers / 2).saturating_sub(1);
                if i == 0 || (i == mid_layer && i > 0 && i + 1 < layers) {
                    if let Some(ref normed) = next_normed {
                        self.submit(&[&next_x, normed], "qwen4::decoder::verify")?;
                    } else {
                        self.submit(&[&next_x], "qwen4::decoder::verify")?;
                    }
                }
                self.tap_layer(i, std::slice::from_ref(&next_x))?;
                x = next_x;
                attn_normed = next_normed;
            }
            self.finish_taps(base_history_len)?;

            let (mixed, _) = self.hyper_rows(
                &x,
                "hyper_connection_mixer",
                "output_hc",
                false,
                attn_normed.as_ref(),
            )?;
            let logits = if greedy_argmax {
                if let Some(ids) = self.lm_head_greedy(&mixed)? {
                    ids
                } else {
                    self.linear_rows(&mixed, "lm_head.weight", "output.weight")?
                        .reshape(&[t as i64, -1])?
                        .argmax(-1, Some(false))?
                }
            } else {
                self.linear_rows(&mixed, "lm_head.weight", "output.weight")?
                    .reshape(&[t as i64, -1])?
            };
            self.verification = None;

            // Submit all caches, pool writes, GDN/PLE/QSA tapes, hidden taps,
            // and logits in one non-blocking CUDA async batch (logits LAST so
            // `argmax`/sampler drains the entire tree verify wave in 1 GPU sync).
            let pool_writes = self
                .paged
                .as_ref()
                .map(crate::transformer::paged_kv_cache_adapter::PagedKVCacheAdapter::pending_pool_write_arrays_for_eval)
                .unwrap_or_default();
            let mut completed: Vec<&MxArray> = Vec::new();
            completed.extend(self.caches.iter().flat_map(LayerCache::arrays));
            completed.extend(pool_writes.iter());
            for tape in gdn_tapes.iter().flatten() {
                completed.push(&tape.qkv);
                completed.push(&tape.k);
                completed.push(&tape.v);
                completed.push(&tape.g);
                completed.push(&tape.beta);
            }
            for tape in ple_tapes.iter().flatten() {
                completed.push(&tape.conv_in);
            }
            for tape in attn_tapes.iter().flatten() {
                completed.push(&tape.ik_rows);
            }
            if let Some((ref sel, _)) = qsa_block_selection {
                completed.push(&sel.block_ids);
                completed.push(&sel.num_selected);
                completed.push(&sel.row_is_dense);
            }
            if let Some(taps) = &self.hidden_taps {
                completed.extend(taps.last_pass_arrays().iter());
            }
            completed.push(&logits);
            MxArray::async_eval_arrays_with_context(&completed, "qwen4::decoder::verify_tree")?;
            if let Some(adapter) = self.paged.as_mut() {
                adapter.mark_pending_pool_writes_submitted();
            }

            Ok((
                logits,
                TreeVerifyTicket {
                    base_history_len,
                    tree_tokens: tree.tokens.clone(),
                    gdn_tapes,
                    ple_tapes,
                    attn_tapes,
                    qsa_block_selection,
                },
            ))
        })();
        self.verification = None;
        self.decode_pass = pass;
        self.rotary_tables.get_mut().clear();
        match result {
            Ok(verified) => {
                self.observe_pass(t, started.elapsed());
                Ok(verified)
            }
            Err(error) => {
                crate::array::synchronize();
                if let Some(adapter) = self.paged.as_mut() {
                    adapter.discard_pending_pool_writes();
                    if recorded_paged {
                        let _ = adapter.rollback_last_tokens(t as u32);
                    }
                }
                self.reset();
                Err(error)
            }
        }
    }

    /// Commit `accepted_nodes` (always starting with root `0`) from a
    /// [`TreeVerifyTicket`]:
    /// - Appends accepted tokens to `self.history`
    /// - Rebuilds Layer-1 PLE `[9, 10240]` `ple_conv` from `pre_conv` + accepted `conv_in`
    /// - Rebuilds 36L GDN `[3, 10240]` `conv` from `pre_conv` + accepted `qkv` and arms
    ///   `cuda_pending_gdn[i]` with shared `prev_indices` (`None` when contiguous!)
    /// - Trims (zero-copy) or compacts (`kv_compact_rows`) 12L QSA flat KV and updates
    ///   `index_keys` & `index_tail` along the accepted branch.
    pub fn commit_tree_deferred(
        &mut self,
        ticket: TreeVerifyTicket,
        accepted_nodes: &[usize],
        is_contiguous_prefix: bool,
        is_chain: bool,
    ) -> Result<()> {
        self.commit_tree_deferred_inner(
            ticket,
            accepted_nodes,
            is_contiguous_prefix,
            is_chain,
            false,
        )
        .map(|_| ())
    }

    /// Internal [`Self::commit_tree_deferred`] supporting deferred WAR pool
    /// sync for multi-lane commits: when `defer_war_eval` is `true`, returns
    /// `Ok(true)` if a non-contiguous rollback crossed a KV block boundary so
    /// the caller can perform ONE batched `eval` after all lanes commit instead
    /// of blocking per lane (while shared/cached COW rewinds still drain
    /// synchronously inside `rollback_last_tokens`).
    pub(in super::super) fn commit_tree_deferred_inner(
        &mut self,
        mut ticket: TreeVerifyTicket,
        accepted_nodes: &[usize],
        is_contiguous_prefix: bool,
        is_chain: bool,
        defer_war_eval: bool,
    ) -> Result<bool> {
        let keep = accepted_nodes.len();
        let total = ticket.tree_tokens.len();
        if keep == 0
            || keep > total
            || accepted_nodes[0] != 0
            || accepted_nodes.iter().any(|&node| node >= total)
        {
            self.abort_tree_deferred(ticket);
            return Err(Error::from_reason(format!(
                "Qwen4 tree commit invalid accepted_nodes {accepted_nodes:?} for T={total}"
            )));
        }
        if self.history.len() != ticket.base_history_len {
            let actual = self.history.len();
            let base = ticket.base_history_len;
            self.abort_tree_deferred(ticket);
            return Err(Error::from_reason(format!(
                "Qwen4 tree commit history len {actual} != base {base}"
            )));
        }
        let pre_len = self.history.len();
        let saved_caches = self.caches.clone();
        let saved_pending_gdn = self.cuda_pending_gdn.clone();
        let pre_gdn_convs: Vec<Option<Option<MxArray>>> = ticket
            .gdn_tapes
            .iter()
            .map(|t| t.as_ref().map(|tape| tape.pre_conv.clone()))
            .collect();
        let pre_attn_lens: Vec<Option<usize>> = ticket
            .attn_tapes
            .iter()
            .map(|t| {
                t.as_ref()
                    .filter(|tape| tape.tree_slots.is_empty())
                    .map(|tape| tape.pre_kv_len)
            })
            .collect();

        let commit_res: Result<bool> = (|| {
            for &node in accepted_nodes {
                self.history.push(ticket.tree_tokens[node]);
            }

            let accepted_nodes_i32: Vec<i32> = accepted_nodes.iter().map(|&n| n as i32).collect();
            let layers = self.config.num_hidden_layers;
            let conv_hist = self.config.linear_conv_kernel_dim.saturating_sub(1);
            let conv_hist_i64 = conv_hist as i64;
            let ple_keep =
                self.config.ple_conv_kernel_size.saturating_sub(1) * self.config.ngram_size;
            let ple_keep_i64 = ple_keep as i64;
            // Detect wave-shared `row_offset` once across the ticket so all 36
            // GDN layers and 12 QSA layers share hoisted shifted index tensors
            // with zero intermediate `slice_axis` ops.
            let lane_wave_row_offset = ticket
                .gdn_tapes
                .iter()
                .flatten()
                .next()
                .map(|t| t.row_offset)
                .or_else(|| {
                    ticket
                        .attn_tapes
                        .iter()
                        .flatten()
                        .next()
                        .map(|t| t.ik_row_offset)
                })
                .unwrap_or(0);

            // Pack all non-contiguous commit index tensors (`accepted_i32`,
            // `shifted_accepted_i32`, `gdn_tail_i32`, `ple_tail_i32`,
            // `src_arr`, `dst_arr`) into ONE buffer upload per lane.
            let mut commit_pack = crate::array::PackedU32Builder::with_capacity(96, 6);
            let accepted_slot = if is_contiguous_prefix {
                None
            } else {
                Some(commit_pack.push_i32(&accepted_nodes_i32, &[keep as i64])?)
            };
            let shifted_slot = if !is_contiguous_prefix && lane_wave_row_offset > 0 {
                let shifted: Vec<i32> = accepted_nodes_i32
                    .iter()
                    .map(|&n| lane_wave_row_offset as i32 + n)
                    .collect();
                Some(commit_pack.push_i32(&shifted, &[keep as i64])?)
            } else {
                None
            };
            // Pre-build the shared tail index array for non-contiguous GDN conv rebuild
            // when `keep >= conv_hist` so all 36 GDN layers share one 12-byte tensor.
            let gdn_tail_slot = if !is_contiguous_prefix && keep >= conv_hist && conv_hist > 0 {
                let tail_idx: Vec<i32> = accepted_nodes_i32[keep - conv_hist..keep]
                    .iter()
                    .map(|&n| lane_wave_row_offset as i32 + n)
                    .collect();
                Some(commit_pack.push_i32(&tail_idx, &[conv_hist_i64])?)
            } else {
                None
            };
            let ple_tail_slot = if !is_contiguous_prefix
                && keep >= ple_keep
                && ticket.ple_tapes.iter().any(Option::is_some)
            {
                let tail_idx: Vec<i32> = accepted_nodes_i32[keep - ple_keep..keep].to_vec();
                Some(commit_pack.push_i32(&tail_idx, &[ple_keep_i64])?)
            } else {
                None
            };
            // Hoist `(src_arr, dst_arr)` ONCE per non-contiguous lane instead of
            // calling `MxArray::from_int32` 24x across the 12 QSA layers.
            let compact_slots_pending = if !is_contiguous_prefix
                && let Some(first_slots) = ticket
                    .attn_tapes
                    .iter()
                    .flatten()
                    .find(|t| !t.tree_slots.is_empty())
                    .map(|t| t.tree_slots.clone())
            {
                let src: Vec<i32> = accepted_nodes.iter().map(|&n| first_slots[n]).collect();
                let dst: Vec<i32> = first_slots[..keep].to_vec();
                let src_slot = commit_pack.push_i32(&src, &[keep as i64])?;
                let dst_slot = commit_pack.push_i32(&dst, &[keep as i64])?;
                Some((first_slots, src_slot, dst_slot))
            } else {
                None
            };
            let packed_commit = commit_pack.finish()?;
            let accepted_i32 = accepted_slot.map(|s| packed_commit[s.index()].clone());
            let shifted_accepted_i32 = shifted_slot
                .map(|s| packed_commit[s.index()].clone())
                .or_else(|| accepted_i32.clone());
            let gdn_tail_i32 = gdn_tail_slot.map(|s| packed_commit[s.index()].clone());
            let ple_tail_i32 = ple_tail_slot.map(|s| packed_commit[s.index()].clone());
            let hoisted_compact_slots = compact_slots_pending.map(|(slots, s, d)| {
                (
                    slots,
                    packed_commit[s.index()].clone(),
                    packed_commit[d.index()].clone(),
                )
            });

            for i in 0..layers {
                if let Some(ple_tape) = ticket.ple_tapes[i].take() {
                    let keep_i64 = keep as i64;
                    let new_ple_conv = if keep >= ple_keep {
                        if is_contiguous_prefix {
                            ple_tape
                                .conv_in
                                .slice_axis(0, keep_i64 - ple_keep_i64, keep_i64)?
                        } else {
                            ple_tape.conv_in.take(
                                ple_tail_i32.as_ref().ok_or_else(|| {
                                    Error::from_reason("Qwen4 PLE tree commit missing ple_tail_i32")
                                })?,
                                0,
                            )?
                        }
                    } else {
                        let old_conv = match ple_tape.pre_conv {
                            Some(prev) => prev,
                            None => MxArray::zeros(
                                &[ple_keep_i64, ple_tape.conv_in.shape_at(1)?],
                                Some(ple_tape.conv_in.dtype()?),
                            )?,
                        };
                        let kept_old = old_conv.slice_axis(0, keep_i64, ple_keep_i64)?;
                        let kept_new = if is_contiguous_prefix {
                            ple_tape.conv_in.slice_axis(0, 0, keep_i64)?
                        } else {
                            ple_tape.conv_in.take(
                                accepted_i32.as_ref().ok_or_else(|| {
                                    Error::from_reason("Qwen4 PLE tree commit missing accepted_i32")
                                })?,
                                0,
                            )?
                        };
                        MxArray::concatenate(&kept_old, &kept_new, 0)?
                    };
                    self.caches[i].ple_conv = Some(new_ple_conv);
                }

                if self.config.linear(i) {
                    let tape = ticket.gdn_tapes[i].take().ok_or_else(|| {
                        Error::from_reason(format!(
                            "Qwen4 tree commit missing GDN tape at layer {i}"
                        ))
                    })?;
                    // `gdn::prepare_tree` / `gdn_tree_batch_lanes_cuda` already produced
                    // the exact `conv` state iff the entire linear chain was accepted
                    // contiguously; otherwise rebuild from `tape.pre_conv` + accepted rows
                    // of `tape.qkv` (shifted by `tape.row_offset` for wave-shared tapes).
                    if !(is_chain && is_contiguous_prefix && keep == total) {
                        let qkv_2d = if tape.qkv.ndim()? == 3 {
                            tape.qkv.squeeze(Some(&[0]))?
                        } else {
                            tape.qkv.clone()
                        };
                        let off_i64 = tape.row_offset as i64;
                        let keep_i64 = keep as i64;
                        let new_conv = if keep >= conv_hist {
                            if is_contiguous_prefix {
                                qkv_2d.slice_axis(
                                    0,
                                    off_i64 + keep_i64 - conv_hist_i64,
                                    off_i64 + keep_i64,
                                )?
                            } else if tape.row_offset == lane_wave_row_offset {
                                qkv_2d.take(
                                    gdn_tail_i32.as_ref().ok_or_else(|| {
                                        Error::from_reason("Qwen4 GDN tree commit missing tail_i32")
                                    })?,
                                    0,
                                )?
                            } else {
                                let tail_idx: Vec<i32> = accepted_nodes_i32[keep - conv_hist..keep]
                                    .iter()
                                    .map(|&n| tape.row_offset as i32 + n)
                                    .collect();
                                let idx_arr = MxArray::from_int32(&tail_idx, &[conv_hist_i64])?;
                                qkv_2d.take(&idx_arr, 0)?
                            }
                        } else {
                            let old_conv = match tape.pre_conv {
                                Some(prev) => prev,
                                None => MxArray::zeros(
                                    &[conv_hist_i64, qkv_2d.shape_at(1)?],
                                    Some(qkv_2d.dtype()?),
                                )?,
                            };
                            let kept_old = old_conv.slice_axis(0, keep_i64, conv_hist_i64)?;
                            let kept_new = if is_contiguous_prefix {
                                qkv_2d.slice_axis(0, off_i64, off_i64 + keep_i64)?
                            } else if tape.row_offset == lane_wave_row_offset {
                                qkv_2d.take(
                                    shifted_accepted_i32.as_ref().ok_or_else(|| {
                                        Error::from_reason(
                                            "Qwen4 GDN tree commit missing shifted_accepted_i32",
                                        )
                                    })?,
                                    0,
                                )?
                            } else {
                                let lane_qkv =
                                    qkv_2d.slice_axis(0, off_i64, off_i64 + tape.row_len as i64)?;
                                lane_qkv.take(
                                    accepted_i32.as_ref().ok_or_else(|| {
                                        Error::from_reason(
                                            "Qwen4 GDN tree commit missing accepted_i32",
                                        )
                                    })?,
                                    0,
                                )?
                            };
                            MxArray::concatenate(&kept_old, &kept_new, 0)?
                        };
                        self.caches[i].conv = Some(new_conv);
                    }
                    self.ensure_cuda_pending_gdn_len();
                    self.cuda_pending_gdn[i] = Some(CudaPendingGdn {
                        k: tape.k,
                        v: tape.v,
                        g: tape.g,
                        beta: tape.beta,
                        keep,
                        prev_indices: accepted_i32.clone(),
                        accepted_nodes: accepted_nodes_i32.clone(),
                        row_offset: tape.row_offset,
                        row_len: tape.row_len,
                    });
                } else {
                    let tape = ticket.attn_tapes[i].take().ok_or_else(|| {
                        Error::from_reason(format!(
                            "Qwen4 tree commit missing attn tape at layer {i}"
                        ))
                    })?;
                    let compact_pair = hoisted_compact_slots
                        .as_ref()
                        .filter(|(slots, _, _)| *slots == tape.tree_slots)
                        .map(|(_, s, d)| (s, d));
                    let shifted_ik_idx = if tape.ik_row_offset == lane_wave_row_offset {
                        shifted_accepted_i32.as_ref()
                    } else {
                        None
                    };
                    let mut cache = std::mem::take(&mut self.caches[i]);
                    let res = self.commit_attn_tree_layer(
                        i,
                        &mut cache,
                        tape,
                        accepted_nodes,
                        keep,
                        is_contiguous_prefix,
                        accepted_i32.as_ref(),
                        shifted_ik_idx,
                        compact_pair,
                    );
                    self.caches[i] = cache;
                    res?;
                }
            }
            let mut needs_war_eval = false;
            if let Some(adapter) = self.paged.as_mut() {
                let drop_tokens = total - keep;
                if !is_contiguous_prefix {
                    let active_seq = adapter.active_seq_id().ok_or_else(|| {
                        Error::from_reason("Qwen4 paged tree commit missing active seq_id")
                    })?;
                    adapter
                        .compact_recorded_tree_tokens_for(active_seq, total, accepted_nodes)
                        .map_err(Error::from_reason)?;
                    if drop_tokens > 0 {
                        let block_size = adapter.block_size() as usize;
                        let cur_len = adapter.request_tokens().len();
                        let frees_block = block_size == 0
                            || cur_len.saturating_sub(drop_tokens).div_ceil(block_size)
                                < cur_len.div_ceil(block_size);
                        if frees_block {
                            if defer_war_eval {
                                needs_war_eval = true;
                            } else if super::super::cuda_qwen4_fast_enabled() {
                                // CUDA FIFO default stream + cross-stream `default_stream`
                                // sync inside block-pool ops guarantee compaction reads
                                // complete before any recycled block is touched, without
                                // blocking the host thread.
                                let writes = adapter.pending_pool_write_arrays_for_eval();
                                if !writes.is_empty() {
                                    let refs: Vec<&MxArray> = writes.iter().collect();
                                    MxArray::async_eval_arrays_with_context(
                                        &refs,
                                        "qwen4::decoder::commit_tree_war_async",
                                    )?;
                                }
                                adapter.mark_pending_pool_writes_submitted();
                            } else {
                                // WAR safety: finish in-place pool compaction reads from trailing
                                // slots BEFORE rollback_last_tokens can recycle their blocks.
                                adapter
                                    .eval_pending_pool_writes()
                                    .map_err(Error::from_reason)?;
                            }
                        }
                    }
                }
                if drop_tokens > 0 {
                    adapter
                        .rollback_last_tokens(drop_tokens as u32)
                        .map_err(Error::from_reason)?;
                }
            }
            Ok(needs_war_eval)
        })();

        match commit_res {
            Ok(needs_war_eval) => Ok(needs_war_eval),
            Err(err) => {
                crate::array::synchronize();
                self.history.truncate(pre_len);
                self.caches = saved_caches;
                for (i, pre_conv) in pre_gdn_convs.into_iter().enumerate() {
                    if let Some(conv) = pre_conv
                        && i < self.caches.len()
                    {
                        self.caches[i].conv = conv;
                    }
                }
                for (i, pre_kv_len) in pre_attn_lens.into_iter().enumerate() {
                    if let Some(kv_len) = pre_kv_len
                        && i < self.caches.len()
                    {
                        self.caches[i].flat_kv_rows = Some(kv_len);
                    }
                }
                self.cuda_pending_gdn = saved_pending_gdn;
                if let Some(adapter) = self.paged.as_mut() {
                    adapter.discard_pending_pool_writes();
                    let excess = adapter.request_tokens().len().saturating_sub(pre_len);
                    if excess > 0 {
                        let _ = adapter.rollback_last_tokens(excess as u32);
                    }
                }
                Err(err)
            }
        }
    }

    /// Capture a standalone `prefix_state::Cell` at a 32-token block boundary
    /// strictly inside an accepted speculative tree branch (`accepted_prefix`
    /// with `1 <= keep_b < keep` and `(base + keep_b) % 32 == 0`) WITHOUT
    /// mutating `self.caches`. Must be called BEFORE `commit_tree_deferred`
    /// consumes `ticket` (while `self.caches[i].recurrent` holds the settled
    /// pre-tree state).
    pub fn cell_from_tree_prefix(
        &self,
        ticket: &TreeVerifyTicket,
        accepted_prefix: &[usize],
        is_contiguous_prefix: bool,
        grid: usize,
    ) -> Result<Option<super::super::prefix_state::Cell>> {
        use super::super::prefix_state::{BLOCK_ROWS, Cell, LayerCell};
        let keep = accepted_prefix.len();
        let boundary = ticket.base_history_len + keep;
        if keep == 0
            || keep > ticket.tree_tokens.len()
            || !boundary.is_multiple_of(BLOCK_ROWS)
            || accepted_prefix[0] != 0
        {
            return Ok(None);
        }
        let layers = self.config.num_hidden_layers;
        let nh = self.config.linear_num_value_heads as i64;
        let kd = self.config.linear_key_head_dim as i64;
        let vd = self.config.linear_value_head_dim as i64;
        let tiled = self.gguf();
        let conv_hist = self.config.linear_conv_kernel_dim.saturating_sub(1);
        let conv_hist_i64 = conv_hist as i64;
        let ple_keep = self.config.ple_conv_kernel_size.saturating_sub(1) * self.config.ngram_size;
        let ple_keep_i64 = ple_keep as i64;
        let ratio = self.config.indexer_compress_ratio.max(1);

        let accepted_i32 = if is_contiguous_prefix {
            None
        } else {
            let idx: Vec<i32> = accepted_prefix.iter().map(|&n| n as i32).collect();
            Some(MxArray::from_int32(&idx, &[keep as i64])?)
        };
        let gdn_tail_i32 = if !is_contiguous_prefix && keep >= conv_hist && conv_hist > 0 {
            let tail_idx: Vec<i32> = accepted_prefix[keep - conv_hist..keep]
                .iter()
                .map(|&n| n as i32)
                .collect();
            Some(MxArray::from_int32(&tail_idx, &[conv_hist_i64])?)
        } else {
            None
        };

        let mut cells = Vec::with_capacity(layers);
        for i in 0..layers {
            let ple_conv = if let Some(ple_tape) = ticket.ple_tapes.get(i).and_then(Option::as_ref)
            {
                let keep_i64 = keep as i64;
                let rebuilt = if keep >= ple_keep {
                    if is_contiguous_prefix {
                        ple_tape
                            .conv_in
                            .slice_axis(0, keep_i64 - ple_keep_i64, keep_i64)?
                    } else {
                        let tail_idx: Vec<i32> = accepted_prefix[keep - ple_keep..keep]
                            .iter()
                            .map(|&n| n as i32)
                            .collect();
                        let idx_arr = MxArray::from_int32(&tail_idx, &[ple_keep_i64])?;
                        ple_tape.conv_in.take(&idx_arr, 0)?
                    }
                } else {
                    let old_conv = match &ple_tape.pre_conv {
                        Some(prev) => prev.clone(),
                        None => MxArray::zeros(
                            &[ple_keep_i64, ple_tape.conv_in.shape_at(1)?],
                            Some(ple_tape.conv_in.dtype()?),
                        )?,
                    };
                    let kept_old = old_conv.slice_axis(0, keep_i64, ple_keep_i64)?;
                    let kept_new = if is_contiguous_prefix {
                        ple_tape.conv_in.slice_axis(0, 0, keep_i64)?
                    } else {
                        let idx = accepted_i32.as_ref().ok_or_else(|| {
                            Error::from_reason("Qwen4 tree checkpoint missing accepted_i32")
                        })?;
                        ple_tape.conv_in.take(idx, 0)?
                    };
                    MxArray::concatenate(&kept_old, &kept_new, 0)?
                };
                Some(rebuilt.deep_copy()?)
            } else {
                match &self.caches[i].ple_conv {
                    Some(a) => Some(a.deep_copy()?),
                    None => None,
                }
            };

            if self.config.linear(i) {
                let Some(tape) = ticket.gdn_tapes.get(i).and_then(Option::as_ref) else {
                    return Ok(None);
                };
                let qkv_2d = tape.lane_qkv_2d()?;
                let keep_i64 = keep as i64;
                let rebuilt_conv = if keep >= conv_hist {
                    if is_contiguous_prefix {
                        qkv_2d.slice_axis(0, keep_i64 - conv_hist_i64, keep_i64)?
                    } else {
                        let idx = gdn_tail_i32.as_ref().ok_or_else(|| {
                            Error::from_reason("Qwen4 tree checkpoint missing gdn_tail_i32")
                        })?;
                        qkv_2d.take(idx, 0)?
                    }
                } else {
                    let old_conv = match &tape.pre_conv {
                        Some(prev) => prev.clone(),
                        None => MxArray::zeros(
                            &[conv_hist_i64, qkv_2d.shape_at(1)?],
                            Some(qkv_2d.dtype()?),
                        )?,
                    };
                    let kept_old = old_conv.slice_axis(0, keep_i64, conv_hist_i64)?;
                    let kept_new = if is_contiguous_prefix {
                        qkv_2d.slice_axis(0, 0, keep_i64)?
                    } else {
                        let idx = accepted_i32.as_ref().ok_or_else(|| {
                            Error::from_reason("Qwen4 tree checkpoint missing accepted_i32")
                        })?;
                        qkv_2d.take(idx, 0)?
                    };
                    MxArray::concatenate(&kept_old, &kept_new, 0)?
                };
                let start_state = match &self.caches[i].recurrent {
                    Some(s) => s.clone(),
                    None => MxArray::zeros(&[1, nh, vd, kd], Some(DType::Float32))?,
                };
                let (tk, tv, tg, tbeta) = tape.lane_kvgb_4d()?;
                let (k, v, g, beta) = if let Some(ref idx) = accepted_i32 {
                    (
                        tk.take(idx, 1)?,
                        tv.take(idx, 1)?,
                        tg.take(idx, 1)?,
                        tbeta.take(idx, 1)?,
                    )
                } else {
                    (tk, tv, tg, tbeta)
                };
                let Some(replayed) = crate::kernels::gdn::replay(
                    &k,
                    &v,
                    &g,
                    &beta,
                    &start_state,
                    keep as i32,
                    tiled,
                )?
                else {
                    return Ok(None);
                };
                let ndim = replayed.ndim()?;
                let last = if ndim > 0 {
                    replayed.shape_at(ndim - 1)? as usize
                } else {
                    0
                };
                let recurrent = if !super::prefix_state_fp32_enabled()
                    && replayed.dtype()? == DType::Float32
                    && last > 0
                    && last.is_multiple_of(crate::array::state_codec::STATE_CODEC_BLOCK)
                {
                    let (codes, scales) =
                        crate::array::state_codec::quantize_f32_block32(&replayed)?;
                    Some(super::super::prefix_state::RecurrentCell::Int8 { codes, scales })
                } else {
                    Some(super::super::prefix_state::RecurrentCell::F32(
                        replayed.deep_copy()?,
                    ))
                };
                cells.push(LayerCell {
                    conv: Some(rebuilt_conv.deep_copy()?),
                    recurrent,
                    ple_conv,
                    index_blocks: 0,
                });
            } else {
                cells.push(LayerCell {
                    conv: None,
                    recurrent: None,
                    ple_conv,
                    index_blocks: boundary / ratio,
                });
            }
        }
        let cell = Cell {
            grid,
            layers: cells,
            draft: None,
            is_media: false,
            rope_delta: 0,
            media_digests: Vec::new(),
            media_prompt_len: 0,
            media_splits_image: false,
        };
        let refs: Vec<&MxArray> = cell.arrays().collect();
        if !refs.is_empty() {
            if super::super::cuda_qwen4_fast_enabled() {
                MxArray::async_eval_arrays_with_context(&refs, "qwen4::prefix::tree_checkpoint")?;
            } else {
                MxArray::eval_arrays_with_context(&refs, "qwen4::prefix::tree_checkpoint")?;
            }
        }
        Ok(Some(cell))
    }

    /// Abort an uncommitted [`TreeVerifyTicket`] without destroying settled
    /// pre-tree recurrent state: restores `cache.conv` (and `flat_kv_rows` on
    /// flat KV) and rolls back speculative tokens from the paged adapter.
    pub fn abort_tree_deferred(&mut self, mut ticket: TreeVerifyTicket) {
        crate::array::synchronize();
        let _ = self.take_hidden_taps();
        for i in 0..self.caches.len() {
            if let Some(tape) = ticket.gdn_tapes.get_mut(i).and_then(Option::take) {
                self.caches[i].conv = tape.pre_conv;
            }
            if self.paged.is_none()
                && let Some(tape) = ticket.attn_tapes.get(i).and_then(Option::as_ref)
            {
                self.caches[i].flat_kv_rows = Some(tape.pre_kv_len);
            }
        }
        if let Some(adapter) = self.paged.as_mut() {
            adapter.discard_pending_pool_writes();
            let _ = adapter.rollback_last_tokens(ticket.tree_tokens.len() as u32);
        }
    }
}
