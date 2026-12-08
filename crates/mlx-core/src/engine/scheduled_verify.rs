//! Shared transaction driver for paged draft-model verification.
//! Model backends provide target math and draft context; record/rollback,
//! rejection frontiers, and completion-gated settlement live here once.
use crate::array::MxArray;
use crate::engine::hybrid_scheduler::{ScheduledVerifyCommit, ScheduledVerifyRow};
use crate::engine::spec_paged::{SpecPagedCache, VerifyTicket};
use crate::transformer::paged_kv_cache_adapter::PagedRaggedRow;
use napi::bindgen_prelude::{Error, Result};
use std::collections::HashSet;

/// Partition indices of eligible `rows` into verify-wave groups of `2..=max_wave_lanes`.
///
/// Groups with fewer than 2 rows (including a lone trailing row, or any call with
/// `max_wave_lanes < 2`) are dropped so callers only pay wave-packing overhead when
/// at least two lanes can stack together.
pub fn partition_verify_wave_groups<T>(
    rows: &[T],
    max_wave_lanes: usize,
    mut eligible: impl FnMut(&T) -> bool,
) -> Vec<Vec<usize>> {
    if max_wave_lanes < 2 {
        return Vec::new();
    }
    let indices: Vec<usize> = rows
        .iter()
        .enumerate()
        .filter_map(|(idx, row)| eligible(row).then_some(idx))
        .collect();
    indices
        .chunks(max_wave_lanes)
        .filter(|group| group.len() >= 2)
        .map(<[usize]>::to_vec)
        .collect()
}

pub struct ScheduledVerifyBatch {
    entries: Vec<VerifyEntry>,
}

struct VerifyEntry {
    seq_id: u32,
    ticket: VerifyTicket,
    tapped: Option<Vec<MxArray>>,
    needs_patch: bool,
}

pub trait ScheduledDraftVerify: Sized {
    type Cache<'a>: SpecPagedCache
    where
        Self: 'a;
    fn verify_cache(&mut self) -> Self::Cache<'_>;
    fn take_verify_batch(&mut self) -> Option<ScheduledVerifyBatch>;
    fn store_verify_batch(&mut self, batch: ScheduledVerifyBatch);
    fn validate_draft_owner(&self, row: &ScheduledVerifyRow) -> Result<()>;
    fn run_packed_target(
        &mut self,
        rows: &[(PagedRaggedRow, Vec<u32>)],
    ) -> Result<(MxArray, Vec<MxArray>)>;
    /// Device-ID and optional greedy-argmax variant of [`Self::run_packed_target`].
    ///
    /// `device_draft_ids` is parallel to `rows`: `Some(&[L_i] Int32)` carries
    /// device-resident draft token IDs for `rows[i]` (whose `tokens[0]` is the
    /// host anchor and `tokens.len() == 1 + L_i`); `None` uses `rows[i].tokens`.
    /// When `greedy_argmax` is `true`, backends opting into greedy scheduled
    /// verification return `[total_rows]` Int32 argmax IDs as the first element
    /// instead of `[total_rows, vocab]` logits.
    fn run_packed_target_device(
        &mut self,
        rows: &[(PagedRaggedRow, Vec<u32>)],
        _device_draft_ids: &[Option<&MxArray>],
        _greedy_argmax: bool,
    ) -> Result<(MxArray, Vec<MxArray>)> {
        self.run_packed_target(rows)
    }
    /// Optional hook invoked by [`Self::patch_scheduled_verify_tokens`] after the
    /// paged cache's placeholder records are overwritten with real host tokens.
    #[allow(dead_code)]
    fn on_patch_verify_tokens(&mut self, _seq_id: u32, _tokens: &[u32]) -> Result<()> {
        Ok(())
    }
    fn append_committed_taps(&mut self, seq_id: u32, taps: &[MxArray], keep: usize) -> Result<()>;
    /// Optional batched tap-append hook so multi-lane drafters (e.g. Inkling2 DSpark) can run
    /// one stacked Q8_0 `kv_ctx` projection across all lanes in a verify wave.
    fn supports_batched_append_taps(&self) -> bool {
        false
    }
    fn append_committed_taps_batch(
        &mut self,
        items: &[(u32, &[MxArray], usize)],
    ) -> Vec<Result<()>> {
        items
            .iter()
            .map(|&(seq_id, taps, keep)| self.append_committed_taps(seq_id, taps, keep))
            .collect()
    }
    fn discard_draft_owner(&mut self, seq_id: u32);
    /// Recurrent targets verify into scratch state. Install only this owner's
    /// accepted prefix after every attention ticket in the wave has closed.
    /// Ordinary AR peers and zero-keep rollbacks use the same hook.
    fn commit_target_state(&mut self, _seq_id: u32, _keep: usize) -> Result<()> {
        Ok(())
    }
    fn abort_target_state(&mut self, _seq_id: u32) {}
    fn complete_target_states(&mut self, _seq_ids: &[u32]) -> Result<()> {
        Ok(())
    }

    fn retract_verify_batch(&mut self, batch: ScheduledVerifyBatch) -> Result<()> {
        let mut failure = None;
        for entry in batch.entries.into_iter().rev() {
            if let Err(error) = self
                .verify_cache()
                .commit_cycle(entry.seq_id, entry.ticket, 0)
            {
                failure.get_or_insert_with(|| Error::from_reason(error));
            }
            self.abort_target_state(entry.seq_id);
        }
        failure.map_or(Ok(()), Err)
    }

    fn validate_scheduled_verify_row(&mut self, row: &ScheduledVerifyRow) -> Result<()> {
        if row.tokens.is_empty() {
            return Err(Error::from_reason("empty scheduled verifier row"));
        }
        let frontier = self
            .verify_cache()
            .frontier(row.seq_id)
            .ok_or_else(|| Error::from_reason("scheduled verifier has no target frontier"))?;
        if frontier.attn_tokens != u64::from(row.first_position) {
            return Err(Error::from_reason(
                "scheduled verifier target frontier mismatch",
            ));
        }
        self.validate_draft_owner(row)?;
        let _ = u32::try_from(row.tokens.len())
            .map_err(|_| Error::from_reason("verifier width overflow"))?;
        Ok(())
    }

    fn verify_scheduled_rows(&mut self, rows: &[ScheduledVerifyRow]) -> Result<MxArray> {
        let all_none = vec![None; rows.len()];
        self.verify_scheduled_rows_device(rows, &all_none, false)
    }

    fn verify_scheduled_rows_device(
        &mut self,
        rows: &[ScheduledVerifyRow],
        device_draft_ids: &[Option<&MxArray>],
        greedy_argmax: bool,
    ) -> Result<MxArray> {
        if let Some(abandoned) = self.take_verify_batch() {
            self.retract_verify_batch(abandoned)?;
            return Err(Error::from_reason(
                "previous scheduled verifier batch was not committed",
            ));
        }
        if rows.is_empty() {
            return Err(Error::from_reason("empty scheduled verifier batch"));
        }
        if device_draft_ids.len() != rows.len() {
            return Err(Error::from_reason(format!(
                "scheduled verifier device_draft_ids width {} != rows width {}",
                device_draft_ids.len(),
                rows.len()
            )));
        }
        let mut seen = HashSet::with_capacity(rows.len());
        let mut packed = Vec::with_capacity(rows.len());
        for (row, dev_ids) in rows.iter().zip(device_draft_ids) {
            if !seen.insert(row.seq_id) || row.tokens.is_empty() {
                return Err(Error::from_reason(
                    "duplicate or empty scheduled verifier row",
                ));
            }
            if let Some(dev_ids) = dev_ids
                && (dev_ids.ndim()? != 1 || dev_ids.shape_at(0)? + 1 != row.tokens.len() as i64)
            {
                return Err(Error::from_reason(
                    "scheduled verifier device_draft_ids shape does not match row width",
                ));
            }
            self.validate_scheduled_verify_row(row)?;
            packed.push((
                PagedRaggedRow {
                    seq_id: row.seq_id,
                    first_logical_position: row.first_position,
                    query_len: u32::try_from(row.tokens.len())
                        .map_err(|_| Error::from_reason("verifier width overflow"))?,
                },
                row.tokens.clone(),
            ));
        }
        let mut batch = ScheduledVerifyBatch {
            entries: Vec::with_capacity(rows.len()),
        };
        for (row, dev_ids) in rows.iter().zip(device_draft_ids) {
            let needs_patch = dev_ids.is_some();
            let placeholders;
            let record_slice: &[u32] = if needs_patch {
                placeholders = vec![u32::MAX; row.tokens.len()];
                &placeholders
            } else {
                &row.tokens
            };
            let recorded = self.verify_cache().record_verify(row.seq_id, record_slice);
            match recorded {
                Ok(ticket) => batch.entries.push(VerifyEntry {
                    seq_id: row.seq_id,
                    ticket,
                    tapped: None,
                    needs_patch,
                }),
                Err(error) => {
                    self.retract_verify_batch(batch)?;
                    return Err(Error::from_reason(error));
                }
            }
        }
        let use_device_hook = greedy_argmax || device_draft_ids.iter().any(Option::is_some);
        let forward = if use_device_hook {
            self.run_packed_target_device(&packed, device_draft_ids, greedy_argmax)
        } else {
            self.run_packed_target(&packed)
        }
        .and_then(|(logits, tapped)| {
            let mut start = 0i64;
            for (entry, row) in batch.entries.iter_mut().zip(rows) {
                let end = start + row.tokens.len() as i64;
                if row.speculative {
                    entry.tapped = Some(
                        tapped
                            .iter()
                            .map(|h| {
                                h.slice_axis(0, start, end)
                                    .and_then(|h| h.transpose(Some(&[1, 0, 2])))
                            })
                            .collect::<Result<Vec<_>>>()?,
                    );
                }
                start = end;
            }
            Ok(logits)
        });
        match forward {
            Ok(logits) => {
                self.store_verify_batch(batch);
                Ok(logits)
            }
            Err(error) => {
                // Drain any mid-forward submitted GPU work (e.g., chunked flushes)
                // before returning rolled-back physical KV slots to the allocator.
                crate::array::synchronize();
                self.retract_verify_batch(batch)?;
                Err(error)
            }
        }
    }

    #[allow(dead_code)]
    fn patch_scheduled_verify_tokens(&mut self, seq_id: u32, tokens: &[u32]) -> Result<()> {
        let mut batch = self.take_verify_batch().ok_or_else(|| {
            Error::from_reason("patch_scheduled_verify_tokens: no open scheduled verifier batch")
        })?;
        let res = (|| {
            let entry = batch
                .entries
                .iter_mut()
                .find(|entry| entry.seq_id == seq_id)
                .ok_or_else(|| {
                    Error::from_reason(format!(
                        "patch_scheduled_verify_tokens: sequence {seq_id} not in open batch"
                    ))
                })?;
            if !entry.needs_patch {
                return Ok(());
            }
            self.verify_cache()
                .patch_verify_tokens(seq_id, &entry.ticket, tokens)
                .map_err(Error::from_reason)?;
            self.on_patch_verify_tokens(seq_id, tokens)?;
            entry.needs_patch = false;
            Ok(())
        })();
        self.store_verify_batch(batch);
        res
    }

    fn commit_scheduled_rows(&mut self, rows: &[ScheduledVerifyCommit]) -> Result<Vec<Result<()>>> {
        let batch = self
            .take_verify_batch()
            .ok_or_else(|| Error::from_reason("no scheduled verifier batch to commit"))?;
        if batch.entries.len() != rows.len()
            || batch
                .entries
                .iter()
                .zip(rows)
                .any(|(entry, row)| entry.seq_id != row.seq_id || row.keep > entry.ticket.rows())
        {
            self.retract_verify_batch(batch)?;
            return Err(Error::from_reason(
                "scheduled verifier commit does not match its tickets",
            ));
        }
        let mut results = Vec::with_capacity(rows.len());
        let mut contexts = Vec::with_capacity(rows.len());
        // All target frontiers settle before any durable checkpoint can see
        // this batch. Failed owners keep zero rows; valid peers keep their own prefix.
        for (entry, row) in batch.entries.into_iter().zip(rows) {
            let result = if row.keep > 0 && entry.needs_patch {
                let _ = self
                    .verify_cache()
                    .commit_cycle(row.seq_id, entry.ticket, 0);
                Err(Error::from_reason(format!(
                    "scheduled verifier row for sequence {} was not patched before commit",
                    row.seq_id
                )))
            } else {
                self.verify_cache()
                    .commit_cycle(row.seq_id, entry.ticket, row.keep)
                    .map_err(Error::from_reason)
            };
            contexts.push(entry.tapped);
            results.push(result);
        }
        for (row, result) in rows.iter().zip(&mut results) {
            if result.is_err() {
                self.abort_target_state(row.seq_id);
                self.discard_draft_owner(row.seq_id);
                continue;
            }
            *result = self.commit_target_state(row.seq_id, row.keep);
            if result.is_err() {
                self.abort_target_state(row.seq_id);
                self.discard_draft_owner(row.seq_id);
            }
        }
        let ready = rows
            .iter()
            .zip(&results)
            .filter_map(|(row, result)| result.is_ok().then_some(row.seq_id))
            .collect::<Vec<_>>();
        if let Err(error) = self.complete_target_states(&ready) {
            for result in &mut results {
                if result.is_ok() {
                    *result = Err(Error::from_reason(error.reason.clone()));
                }
            }
        }
        if self.supports_batched_append_taps() {
            let mut batch_indices = Vec::new();
            let mut batch_items: Vec<(u32, &[MxArray], usize)> = Vec::new();
            for (idx, ((row, tapped), result)) in
                rows.iter().zip(&contexts).zip(&results).enumerate()
            {
                if result.is_err() || row.keep == 0 {
                    continue;
                }
                if let Some(tapped) = tapped.as_deref() {
                    batch_indices.push(idx);
                    batch_items.push((row.seq_id, tapped, row.keep));
                }
            }
            if !batch_items.is_empty() {
                let append_results = self.append_committed_taps_batch(&batch_items);
                for (idx, res) in batch_indices.into_iter().zip(append_results) {
                    results[idx] = res;
                }
            }
            for (row, result) in rows.iter().zip(&mut results) {
                if result.is_err() {
                    continue;
                }
                if row.keep == 0 {
                    self.discard_draft_owner(row.seq_id);
                    continue;
                }
                let mut cache = self.verify_cache();
                *result = cache
                    .frontier(row.seq_id)
                    .ok_or_else(|| Error::from_reason("scheduled commit lost target frontier"))
                    .and_then(|frontier| {
                        cache
                            .settle_committed(row.seq_id, frontier.attn_tokens)
                            .map_err(Error::from_reason)
                    });
            }
        } else {
            for ((row, tapped), result) in rows.iter().zip(contexts).zip(&mut results) {
                if result.is_err() {
                    continue;
                }
                if row.keep == 0 {
                    self.discard_draft_owner(row.seq_id);
                    continue;
                }
                if let Some(tapped) = tapped {
                    *result = self.append_committed_taps(row.seq_id, &tapped, row.keep);
                }
                if result.is_ok() {
                    let mut cache = self.verify_cache();
                    *result = cache
                        .frontier(row.seq_id)
                        .ok_or_else(|| Error::from_reason("scheduled commit lost target frontier"))
                        .and_then(|frontier| {
                            cache
                                .settle_committed(row.seq_id, frontier.attn_tokens)
                                .map_err(Error::from_reason)
                        });
                }
            }
        }
        for (row, result) in rows.iter().zip(&results) {
            if result.is_err() {
                self.discard_draft_owner(row.seq_id);
            }
        }
        Ok(results)
    }
}
