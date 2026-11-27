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
pub(crate) fn partition_verify_wave_groups<T>(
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

pub(crate) struct ScheduledVerifyBatch {
    entries: Vec<VerifyEntry>,
}

struct VerifyEntry {
    seq_id: u32,
    ticket: VerifyTicket,
    tapped: Option<Vec<MxArray>>,
    needs_patch: bool,
}

pub(crate) trait ScheduledDraftVerify: Sized {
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::backend::SpecFrontier;
    use std::collections::HashMap;

    #[derive(Default)]
    struct FaultModel {
        cursors: HashMap<u32, u64>,
        recorded_tokens: HashMap<u32, Vec<u32>>,
        batch: Option<ScheduledVerifyBatch>,
        events: Vec<String>,
        fault: &'static str,
        forward_sync_count: Option<u32>,
        rollback_sync_counts: Vec<u32>,
    }

    struct Cache<'a>(&'a mut FaultModel);

    impl SpecPagedCache for Cache<'_> {
        fn reserve_lookahead(&mut self, _: u32, _: usize) -> std::result::Result<bool, String> {
            Ok(true)
        }
        fn record_rows(&mut self, seq: u32, tokens: &[u32]) -> std::result::Result<(), String> {
            if seq == 2 && self.0.fault == "record" {
                return Err("injected record failure".into());
            }
            *self.0.cursors.get_mut(&seq).unwrap() += tokens.len() as u64;
            self.0
                .recorded_tokens
                .entry(seq)
                .or_default()
                .extend_from_slice(tokens);
            self.0.events.push(format!("record:{seq}"));
            Ok(())
        }
        fn patch_recorded_tokens(
            &mut self,
            seq: u32,
            tokens: &[u32],
        ) -> std::result::Result<(), String> {
            let entry = self
                .0
                .recorded_tokens
                .get_mut(&seq)
                .ok_or_else(|| format!("missing recorded tokens for {seq}"))?;
            let len = entry.len();
            if tokens.len() > len {
                return Err("patch exceeds recorded tokens".into());
            }
            let tail = &mut entry[len - tokens.len()..];
            if tail.iter().any(|&t| t != u32::MAX) {
                return Err("tail is not placeholder".into());
            }
            tail.copy_from_slice(tokens);
            self.0.events.push(format!("patch:{seq}"));
            Ok(())
        }
        fn rollback_rows(&mut self, seq: u32, rows: usize) -> std::result::Result<(), String> {
            self.0
                .rollback_sync_counts
                .push(crate::array::memory::TEST_SYNCHRONIZE_CALLS.with(|c| c.get()));
            self.0.events.push(format!("rollback:{seq}"));
            if seq == 1 && self.0.fault == "rollback" {
                return Err("injected rollback failure".into());
            }
            *self.0.cursors.get_mut(&seq).unwrap() -= rows as u64;
            if let Some(toks) = self.0.recorded_tokens.get_mut(&seq) {
                let keep = toks.len().saturating_sub(rows);
                toks.truncate(keep);
            }
            Ok(())
        }
        fn settle_committed(&mut self, seq: u32, tokens: u64) -> std::result::Result<(), String> {
            assert_eq!(self.0.cursors[&seq], tokens);
            self.0.events.push(format!("settle:{seq}"));
            if seq == 1 && self.0.fault == "settle" {
                return Err("injected settlement failure".into());
            }
            Ok(())
        }
        fn settle_captures_durable_state(&self) -> bool {
            true
        }
        fn frontier(&self, seq: u32) -> Option<SpecFrontier> {
            self.0.cursors.get(&seq).map(|&attn_tokens| SpecFrontier {
                attn_tokens,
                recurrent_tokens: None,
            })
        }
    }

    impl ScheduledDraftVerify for FaultModel {
        type Cache<'a> = Cache<'a>;
        fn verify_cache(&mut self) -> Self::Cache<'_> {
            Cache(self)
        }
        fn take_verify_batch(&mut self) -> Option<ScheduledVerifyBatch> {
            self.batch.take()
        }
        fn store_verify_batch(&mut self, batch: ScheduledVerifyBatch) {
            self.batch = Some(batch);
        }
        fn validate_draft_owner(&self, _: &ScheduledVerifyRow) -> Result<()> {
            Ok(())
        }
        fn run_packed_target(
            &mut self,
            rows: &[(PagedRaggedRow, Vec<u32>)],
        ) -> Result<(MxArray, Vec<MxArray>)> {
            self.forward_sync_count =
                Some(crate::array::memory::TEST_SYNCHRONIZE_CALLS.with(|c| c.get()));
            self.events.push("forward".into());
            if self.fault == "forward" {
                return Err(Error::from_reason("injected forward failure"));
            }
            let values = rows
                .iter()
                .flat_map(|(_, tokens)| tokens.iter().map(|&v| v as f32))
                .collect::<Vec<_>>();
            let array = MxArray::from_float32(&values, &[values.len() as i64, 1, 1])?;
            Ok((array.clone(), vec![array]))
        }
        fn run_packed_target_device(
            &mut self,
            rows: &[(PagedRaggedRow, Vec<u32>)],
            device_draft_ids: &[Option<&MxArray>],
            greedy_argmax: bool,
        ) -> Result<(MxArray, Vec<MxArray>)> {
            self.forward_sync_count =
                Some(crate::array::memory::TEST_SYNCHRONIZE_CALLS.with(|c| c.get()));
            self.events
                .push(format!("forward_device:greedy={greedy_argmax}"));
            if self.fault == "forward" {
                return Err(Error::from_reason("injected forward failure"));
            }
            let mut taps_vals = Vec::new();
            let mut argmax_vals = Vec::new();
            for ((_, tokens), dev_ids) in rows.iter().zip(device_draft_ids) {
                taps_vals.push(tokens[0] as f32);
                argmax_vals.push(tokens[0] as i32);
                if let Some(dev_ids) = dev_ids {
                    let host = dev_ids.to_int32()?;
                    for &id in host.as_ref() {
                        taps_vals.push(id as f32);
                        argmax_vals.push(id);
                    }
                } else {
                    for &id in &tokens[1..] {
                        taps_vals.push(id as f32);
                        argmax_vals.push(id as i32);
                    }
                }
            }
            let tapped = MxArray::from_float32(&taps_vals, &[taps_vals.len() as i64, 1, 1])?;
            let out = if greedy_argmax {
                MxArray::from_int32(&argmax_vals, &[argmax_vals.len() as i64])?
            } else {
                tapped.clone()
            };
            Ok((out, vec![tapped]))
        }
        fn on_patch_verify_tokens(&mut self, seq_id: u32, _tokens: &[u32]) -> Result<()> {
            self.events.push(format!("on_patch:{seq_id}"));
            Ok(())
        }
        fn append_committed_taps(&mut self, seq: u32, taps: &[MxArray], keep: usize) -> Result<()> {
            self.events.push(format!("append:{seq}"));
            if seq == 1 && self.fault == "append" {
                return Err(Error::from_reason("injected append failure"));
            }
            // The transaction slices the packed target by owner before the
            // family applies its kept prefix. Peers must never share taps.
            let kept = taps[0].slice_axis(1, 0, keep as i64)?.to_float32()?;
            assert_eq!(
                kept.as_ref(),
                if seq == 1 {
                    &[10.0, 11.0][..keep]
                } else {
                    &[20.0][..keep]
                }
            );
            Ok(())
        }
        fn commit_target_state(&mut self, seq: u32, keep: usize) -> Result<()> {
            self.events.push(format!("target:{seq}:{keep}"));
            if seq == 1 && self.fault == "target" {
                return Err(Error::from_reason("injected target commit failure"));
            }
            Ok(())
        }
        fn abort_target_state(&mut self, seq: u32) {
            self.events.push(format!("abort:{seq}"));
        }
        fn complete_target_states(&mut self, seq_ids: &[u32]) -> Result<()> {
            self.events.push(format!("complete:{seq_ids:?}"));
            if self.fault == "complete" {
                return Err(Error::from_reason("injected target completion failure"));
            }
            Ok(())
        }
        fn discard_draft_owner(&mut self, seq: u32) {
            self.events.push(format!("discard:{seq}"));
        }
    }

    fn fixture(fault: &'static str) -> (FaultModel, Vec<ScheduledVerifyRow>) {
        let model = FaultModel {
            cursors: HashMap::from([(1, 7), (2, 9)]),
            fault,
            ..Default::default()
        };
        let rows = vec![
            ScheduledVerifyRow {
                seq_id: 1,
                first_position: 7,
                tokens: vec![10, 11, 12],
                speculative: true,
            },
            ScheduledVerifyRow {
                seq_id: 2,
                first_position: 9,
                tokens: vec![20, 21],
                speculative: true,
            },
        ];
        (model, rows)
    }

    #[test]
    fn failed_record_or_forward_retracts_every_open_ticket_without_publication() {
        for fault in ["record", "forward"] {
            let (mut model, rows) = fixture(fault);
            assert!(model.verify_scheduled_rows(&rows).is_err());
            assert_eq!(model.cursors, HashMap::from([(1, 7), (2, 9)]));
            assert!(model.batch.is_none());
            assert!(!model.events.iter().any(|event| event.starts_with("settle")));
        }
    }

    #[test]
    fn unequal_prefixes_commit_before_context_or_durable_publication() {
        let (mut model, rows) = fixture("");
        model.verify_scheduled_rows(&rows).unwrap().eval();
        let results = model
            .commit_scheduled_rows(&[
                ScheduledVerifyCommit { seq_id: 1, keep: 2 },
                ScheduledVerifyCommit { seq_id: 2, keep: 1 },
            ])
            .unwrap();
        assert!(results.iter().all(Result::is_ok));
        assert_eq!(model.cursors, HashMap::from([(1, 9), (2, 10)]));
        assert_eq!(
            &model.events[3..],
            [
                "rollback:1",
                "rollback:2",
                "target:1:2",
                "target:2:1",
                "complete:[1, 2]",
                "append:1",
                "settle:1",
                "append:2",
                "settle:2"
            ]
        );
    }

    #[test]
    fn rejected_commit_order_retracts_the_entire_batch() {
        let (mut model, rows) = fixture("");
        model.verify_scheduled_rows(&rows).unwrap().eval();
        assert!(
            model
                .commit_scheduled_rows(&[
                    ScheduledVerifyCommit { seq_id: 2, keep: 1 },
                    ScheduledVerifyCommit { seq_id: 1, keep: 2 },
                ])
                .is_err()
        );
        assert_eq!(model.cursors, HashMap::from([(1, 7), (2, 9)]));
        assert!(model.batch.is_none());
    }

    #[test]
    fn failed_owner_does_not_block_healthy_peer_commit_or_settlement() {
        for fault in ["rollback", "target", "append", "settle"] {
            let (mut model, rows) = fixture(fault);
            model.verify_scheduled_rows(&rows).unwrap().eval();
            let results = model
                .commit_scheduled_rows(&[
                    ScheduledVerifyCommit { seq_id: 1, keep: 2 },
                    ScheduledVerifyCommit { seq_id: 2, keep: 1 },
                ])
                .unwrap();
            assert!(results[0].is_err(), "{fault}");
            assert!(results[1].is_ok(), "{fault}");
            assert_eq!(model.cursors[&2], 10);
            assert!(model.events.contains(&"discard:1".into()));
            assert!(model.events.contains(&"settle:2".into()));
            if fault != "settle" {
                assert!(!model.events.contains(&"settle:1".into()));
            }
        }
    }

    #[test]
    fn cancelled_owner_keeps_zero_and_never_publishes() {
        let (mut model, rows) = fixture("");
        model.verify_scheduled_rows(&rows).unwrap().eval();
        let results = model
            .commit_scheduled_rows(&[
                ScheduledVerifyCommit { seq_id: 1, keep: 0 },
                ScheduledVerifyCommit { seq_id: 2, keep: 1 },
            ])
            .unwrap();
        assert!(results.iter().all(Result::is_ok));
        assert_eq!(model.cursors, HashMap::from([(1, 7), (2, 10)]));
        assert!(model.events.contains(&"discard:1".into()));
        assert!(!model.events.contains(&"append:1".into()));
        assert!(!model.events.contains(&"settle:1".into()));
    }
    #[test]
    fn failed_target_completion_prevents_all_publication() {
        let (mut model, rows) = fixture("complete");
        model.verify_scheduled_rows(&rows).unwrap().eval();
        let results = model
            .commit_scheduled_rows(&[
                ScheduledVerifyCommit { seq_id: 1, keep: 2 },
                ScheduledVerifyCommit { seq_id: 2, keep: 1 },
            ])
            .unwrap();
        assert!(results.iter().all(Result::is_err));
        assert!(
            !model
                .events
                .iter()
                .any(|event| event.starts_with("settle:") || event.starts_with("append:"))
        );
        assert!(model.events.contains(&"discard:1".into()));
        assert!(model.events.contains(&"discard:2".into()));
    }

    #[test]
    fn partition_verify_wave_groups_drops_lone_trailing_row_and_small_caps() {
        let rows = [10u32, 20, 30, 40, 50];
        assert!(partition_verify_wave_groups(&rows, 0, |_| true).is_empty());
        assert!(partition_verify_wave_groups(&rows, 1, |_| true).is_empty());
        assert!(partition_verify_wave_groups(&rows[..1], 4, |_| true).is_empty());
        assert_eq!(
            partition_verify_wave_groups(&rows, 4, |_| true),
            vec![vec![0, 1, 2, 3]]
        );
    }

    #[test]
    fn partition_verify_wave_groups_chunks_eligible_rows_preserving_indices() {
        let rows = [true, false, true, true, false, true, true, true];
        assert_eq!(
            partition_verify_wave_groups(&rows, 4, |&ok| ok),
            vec![vec![0, 2, 3, 5], vec![6, 7]]
        );
        assert_eq!(
            partition_verify_wave_groups(&rows, 3, |&ok| ok),
            vec![vec![0, 2, 3], vec![5, 6, 7]]
        );
        assert_eq!(
            partition_verify_wave_groups(&rows, 2, |&ok| ok),
            vec![vec![0, 2], vec![3, 5], vec![6, 7]]
        );
    }

    #[test]
    fn validate_scheduled_verify_row_isolates_mismatched_lane_while_healthy_peer_commits() {
        let (mut model, mut rows) = fixture("");
        // Desync lane 1's target frontier (`first_position` 7 vs actual cursor 5).
        model.cursors.insert(1, 5);

        let err = model
            .validate_scheduled_verify_row(&rows[0])
            .expect_err("mismatched frontier must fail pre-validation");
        assert!(
            err.reason
                .contains("scheduled verifier target frontier mismatch"),
            "{}",
            err.reason
        );
        assert!(
            model.validate_scheduled_verify_row(&rows[1]).is_ok(),
            "healthy peer row must pass pre-validation"
        );

        // Also check empty tokens and missing frontier.
        let mut empty_row = ScheduledVerifyRow {
            seq_id: 2,
            first_position: 9,
            tokens: Vec::new(),
            speculative: true,
        };
        assert!(model.validate_scheduled_verify_row(&empty_row).is_err());
        empty_row.seq_id = 999;
        empty_row.tokens = vec![1];
        assert!(model.validate_scheduled_verify_row(&empty_row).is_err());

        // Filter out the bad lane and verify + commit only the healthy peer.
        rows.retain(|row| model.validate_scheduled_verify_row(row).is_ok());
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].seq_id, 2);

        model.verify_scheduled_rows(&rows).unwrap().eval();
        let results = model
            .commit_scheduled_rows(&[ScheduledVerifyCommit { seq_id: 2, keep: 1 }])
            .unwrap();
        assert_eq!(results.len(), 1);
        assert!(results[0].is_ok());
        assert_eq!(model.cursors[&2], 10);
        assert_eq!(model.cursors[&1], 5, "bad lane was never touched");
        assert!(model.events.contains(&"settle:2".into()));
        assert!(!model.events.contains(&"record:1".into()));
    }

    #[test]
    fn device_verify_records_placeholders_patches_and_commits_cleanly() {
        let (mut model, mut rows) = fixture("");
        // Lane 1 uses device draft IDs [11, 12] with placeholder zeros in `rows[0].tokens[1..]`.
        rows[0].tokens = vec![10, 0, 0];
        let dev1 = MxArray::from_int32(&[11, 12], &[2]).unwrap();
        let argmax = model
            .verify_scheduled_rows_device(&rows, &[Some(&dev1), None], true)
            .unwrap();
        assert_eq!(argmax.to_int32().unwrap().as_ref(), &[10, 11, 12, 20, 21]);
        // Lane 1 must have recorded u32::MAX placeholders; lane 2 recorded real host tokens.
        assert_eq!(
            model.recorded_tokens[&1],
            vec![u32::MAX, u32::MAX, u32::MAX]
        );
        assert_eq!(model.recorded_tokens[&2], vec![20, 21]);
        // Patch lane 1 with real verified tokens before commit.
        model
            .patch_scheduled_verify_tokens(1, &[10, 11, 12])
            .unwrap();
        assert_eq!(model.recorded_tokens[&1], vec![10, 11, 12]);
        let results = model
            .commit_scheduled_rows(&[
                ScheduledVerifyCommit { seq_id: 1, keep: 2 },
                ScheduledVerifyCommit { seq_id: 2, keep: 1 },
            ])
            .unwrap();
        assert!(results.iter().all(Result::is_ok));
        assert_eq!(model.recorded_tokens[&1], vec![10, 11]);
        assert_eq!(model.recorded_tokens[&2], vec![20]);
        assert!(model.events.contains(&"forward_device:greedy=true".into()));
        assert!(model.events.contains(&"patch:1".into()));
        assert!(model.events.contains(&"on_patch:1".into()));
    }

    #[test]
    fn device_verify_unpatched_keep_positive_fails_while_keep_zero_rolls_back() {
        let (mut model, mut rows) = fixture("");
        rows[0].tokens = vec![10, 0, 0];
        rows[1].tokens = vec![20, 0];
        let dev1 = MxArray::from_int32(&[11, 12], &[2]).unwrap();
        let dev2 = MxArray::from_int32(&[21], &[1]).unwrap();
        model
            .verify_scheduled_rows_device(&rows, &[Some(&dev1), Some(&dev2)], false)
            .unwrap()
            .eval();
        // Leave lane 1 unpatched with keep=2 (must refuse and rollback to 0!),
        // and leave lane 2 unpatched with keep=0 (must rollback cleanly and return Ok!).
        let results = model
            .commit_scheduled_rows(&[
                ScheduledVerifyCommit { seq_id: 1, keep: 2 },
                ScheduledVerifyCommit { seq_id: 2, keep: 0 },
            ])
            .unwrap();
        assert!(
            results[0].is_err(),
            "unpatched device row with keep > 0 must be refused"
        );
        assert!(
            results[1].is_ok(),
            "unpatched device row with keep = 0 must rollback cleanly"
        );
        assert_eq!(model.cursors, HashMap::from([(1, 7), (2, 9)]));
        assert!(model.recorded_tokens[&1].is_empty());
        assert!(model.recorded_tokens[&2].is_empty());
    }

    #[test]
    fn failed_forward_synchronizes_gpu_before_retracting_kv_tickets() {
        // Host path (`verify_scheduled_rows` delegates to `verify_scheduled_rows_device`).
        {
            crate::array::memory::TEST_SYNCHRONIZE_CALLS.with(|c| c.set(0));
            let (mut model, rows) = fixture("forward");
            assert!(model.verify_scheduled_rows(&rows).is_err());
            assert_eq!(model.forward_sync_count, Some(0));
            assert_eq!(
                crate::array::memory::TEST_SYNCHRONIZE_CALLS.with(|c| c.get()),
                1,
                "verify_scheduled_rows forward error must call synchronize() once"
            );
            assert_eq!(model.rollback_sync_counts.len(), 2);
            assert!(
                model.rollback_sync_counts.iter().all(|&count| count >= 1),
                "synchronize() must run BEFORE retract_verify_batch rolls back any KV ticket: {:?}",
                model.rollback_sync_counts
            );
            assert_eq!(model.cursors, HashMap::from([(1, 7), (2, 9)]));
            assert!(model.batch.is_none());
        }

        // Device-ID / greedy-argmax path (`verify_scheduled_rows_device`).
        {
            crate::array::memory::TEST_SYNCHRONIZE_CALLS.with(|c| c.set(0));
            let (mut model, mut rows) = fixture("forward");
            rows[0].tokens = vec![10, 0, 0];
            let dev1 = MxArray::from_int32(&[11, 12], &[2]).unwrap();
            assert!(
                model
                    .verify_scheduled_rows_device(&rows, &[Some(&dev1), None], true)
                    .is_err()
            );
            assert_eq!(model.forward_sync_count, Some(0));
            assert_eq!(
                crate::array::memory::TEST_SYNCHRONIZE_CALLS.with(|c| c.get()),
                1,
                "verify_scheduled_rows_device forward error must call synchronize() once"
            );
            assert_eq!(model.rollback_sync_counts.len(), 2);
            assert!(
                model.rollback_sync_counts.iter().all(|&count| count >= 1),
                "synchronize() must run BEFORE retract_verify_batch rolls back any KV ticket: {:?}",
                model.rollback_sync_counts
            );
            assert_eq!(model.cursors, HashMap::from([(1, 7), (2, 9)]));
            assert!(model.batch.is_none());
        }
    }
}
