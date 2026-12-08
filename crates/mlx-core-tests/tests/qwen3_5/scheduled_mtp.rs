pub(crate) use mlx_core::models::qwen3_5::scheduled_mtp::*;
#[allow(unused_imports)]
pub(crate) use napi::bindgen_prelude::{Error, Result};

#[allow(unused_imports)]
pub(crate) use mlx_core::array::{DType, MxArray};
#[allow(unused_imports)]
pub(crate) use mlx_core::engine::backend::{DsparkProposal, SpecFrontier};
#[allow(unused_imports)]
pub(crate) use mlx_core::engine::hybrid_scheduler::{ScheduledVerifyCommit, ScheduledVerifyRow};
#[allow(unused_imports)]
pub(crate) use mlx_core::engine::params::ChatParams;
#[allow(unused_imports)]
pub(crate) use mlx_core::engine::spec_paged::SpecPagedCache;
#[allow(unused_imports)]
pub(crate) use mlx_core::models::qwen3_5::arrays_cache::ArraysCache;
#[allow(unused_imports)]
pub(crate) use mlx_core::models::qwen3_5::gated_delta_net::GdnLayerTape;
#[allow(unused_imports)]
pub(crate) use mlx_core::models::qwen3_5::layer_cache::{
    Qwen3_5LayerCache, Qwen3_5LayerSnapshot, replay_mtp_snapshot_to,
};
#[allow(unused_imports)]
pub(crate) use mlx_core::sampling::{is_greedy_temperature, sampling_distribution};
#[allow(unused_imports)]
pub(crate) use mlx_core::transformer::paged_kv_cache_adapter::{
    PagedKVCacheAdapter, PagedRaggedRow,
};
#[allow(unused_imports)]
pub(crate) use rand::Rng;
#[allow(unused_imports)]
pub(crate) use std::collections::{BTreeMap, HashMap};

pub(crate) mod tests {
    use super::*;

    fn copy_caches(snapshot: &[Qwen3_5LayerSnapshot]) -> Vec<Qwen3_5LayerCache> {
        snapshot
            .iter()
            .map(|state| match state {
                Qwen3_5LayerSnapshot::FullAttention => Qwen3_5LayerCache::new_full_attention(),
                Qwen3_5LayerSnapshot::Linear {
                    conv_state,
                    recurrent_state,
                } => {
                    let mut cache = ArraysCache::new(2);
                    if let Some(array) = conv_state {
                        cache.set(0, array.clone()).unwrap();
                    }
                    if let Some(array) = recurrent_state {
                        cache.set(1, array.clone()).unwrap();
                    }
                    Qwen3_5LayerCache::Linear(cache)
                }
            })
            .collect()
    }
    fn values(caches: &[Qwen3_5LayerCache]) -> Vec<Vec<f32>> {
        let mut arrays = Vec::new();
        for cache in caches {
            cache.collect_arrays(&mut arrays);
        }
        arrays
            .iter()
            .map(|array| {
                array
                    .astype(DType::Float32)
                    .unwrap()
                    .to_float32()
                    .unwrap()
                    .to_vec()
            })
            .collect()
    }
    fn close(actual: &[f32], expected: &[f32], label: &str) {
        assert_eq!(actual.len(), expected.len(), "{label}");
        let max = actual
            .iter()
            .zip(expected)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        let scale = expected.iter().map(|v| v.abs()).fold(1.0_f32, f32::max);
        assert!(
            actual.iter().chain(expected).all(|v| v.is_finite()) && max <= scale * 0.025,
            "{label}: max error {max} scale {scale}"
        );
    }

    /// Compare owner-packed verification and accepted-prefix state with
    /// independent singleton target calls from the same materialized inputs.
    /// Includes equal/unequal widths, partial/full/zero commits and an AR peer.
    pub(crate) fn owner_replay_matches_independent<T: ScheduledMtpTarget>(target: &mut T) {
        target.park_mtp_target().unwrap();
        let seqs = [101, 202];
        let positions = seqs.map(|seq| target.mtp_state().owners[&seq].frontier);
        let snapshots = seqs
            .iter()
            .map(|&seq| {
                super::super::layer_cache::snapshot_all_mtp(target.mtp_target_caches(seq).unwrap())
                    .unwrap()
            })
            .collect::<Vec<_>>();
        let initial = snapshots
            .iter()
            .map(|snapshot| values(&copy_caches(snapshot)))
            .collect::<Vec<_>>();
        let seeds = seqs
            .iter()
            .map(|seq| {
                target.mtp_state().owners[seq]
                    .hidden
                    .as_ref()
                    .unwrap()
                    .clone()
            })
            .collect::<Vec<_>>();
        for (widths, keeps, mixed) in [
            ([4, 4], [1, 3], false),
            ([4, 4], [4, 0], false),
            ([4, 1], [2, 1], true),
        ] {
            for (index, &seq) in seqs.iter().enumerate() {
                let adapter = target.mtp_adapter_mut().unwrap();
                let count = adapter.current_token_count_for(seq).unwrap();
                adapter
                    .rollback_last_tokens_for(seq, count - positions[index])
                    .unwrap();
                target
                    .replace_mtp_target_caches(seq, copy_caches(&snapshots[index]))
                    .unwrap();
                target.mtp_state_mut().release(seq);
                if !(mixed && index == 1) {
                    // This target-only oracle injects a seed without testing
                    // draft history. Production warm starts decline MTP.
                    assert!(target.begin_scheduled_mtp(seq, 0).unwrap());
                    target
                        .seed_scheduled_mtp(seq, positions[index], seeds[index].clone())
                        .unwrap();
                }
            }
            let rows = seqs
                .iter()
                .enumerate()
                .map(|(index, &seq_id)| ScheduledVerifyRow {
                    seq_id,
                    first_position: positions[index],
                    tokens: (0..widths[index])
                        .map(|offset| 19 + index as u32 * 8 + offset as u32)
                        .collect(),
                    speculative: !(mixed && index == 1),
                })
                .collect::<Vec<_>>();
            let batched = target
                .verify_scheduled_mtp(&rows)
                .unwrap()
                .astype(DType::Float32)
                .unwrap()
                .to_float32()
                .unwrap()
                .to_vec();
            for (index, &seq) in seqs.iter().enumerate() {
                assert_eq!(
                    values(target.mtp_target_caches(seq).unwrap()),
                    initial[index],
                    "verification mutated a live GDN input"
                );
            }
            let commits = seqs
                .iter()
                .enumerate()
                .map(|(index, &seq_id)| ScheduledVerifyCommit {
                    seq_id,
                    keep: keeps[index],
                })
                .collect::<Vec<_>>();
            assert!(
                target
                    .commit_scheduled_mtp(&commits)
                    .unwrap()
                    .iter()
                    .all(Result::is_ok)
            );
            let committed = seqs
                .iter()
                .map(|&seq| values(target.mtp_target_caches(seq).unwrap()))
                .collect::<Vec<_>>();
            let vocab = batched.len() / widths.iter().sum::<usize>();
            let mut offset = 0;
            for (index, row) in rows.iter().enumerate() {
                assert_eq!(
                    target
                        .mtp_adapter()
                        .unwrap()
                        .current_token_count_for(row.seq_id),
                    Some(positions[index] + keeps[index] as u32)
                );
                let mut scratch = copy_caches(&snapshots[index]);
                let mut tape = (0..scratch.len()).map(|_| None).collect::<Vec<_>>();
                // Keep the original allocation but restore metadata for the
                // independent full-width forward before inspecting its state.
                let adapter = target.mtp_adapter_mut().unwrap();
                adapter
                    .rollback_last_tokens_for(row.seq_id, keeps[index] as u32)
                    .unwrap();
                let logits = target
                    .run_reference_mtp_target(row.seq_id, &row.tokens, &mut scratch, &mut tape)
                    .unwrap();
                let logits = logits
                    .astype(DType::Float32)
                    .unwrap()
                    .to_float32()
                    .unwrap()
                    .to_vec();
                close(
                    &batched[offset..offset + logits.len()],
                    &logits,
                    "batched target logits",
                );
                offset += logits.len();
                if keeps[index] > 0 {
                    replay_mtp_snapshot_to(
                        &mut scratch,
                        &snapshots[index],
                        &tape,
                        keeps[index],
                        "independent MTP test",
                    )
                    .unwrap();
                } else {
                    scratch = copy_caches(&snapshots[index]);
                }
                for (actual, expected) in committed[index].iter().zip(values(&scratch)) {
                    close(actual, &expected, "owner recurrent prefix");
                }
                assert_eq!(logits.len(), widths[index] * vocab);
            }
        }
    }
}
