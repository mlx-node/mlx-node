//! Comprehensive CUDA & cross-platform tests for NemoChonk CUDA memory
//! optimizations and active-turn SSD-KV offload:
//!
//! 1. `nemochonk_dsa_dual_topk_linear_cuda_matches_cpu_ref_1stage_2stage_and_sparse_res`
//!    - Exact CPU reference verification for `dsa_indexer_dual_topk_linear_cuda`
//!      (FP8 E4M3 + UE8M0 linear `index_cache` + `index_scales`) across 1-stage
//!      (`max_keys = 4096, topk = 256`) and 2-stage (`max_keys = 20000, topk = 2048`),
//!      `residency_bonus` sweep `[0.0, 0.25, 0.5, 1.5]` with CUDA Graphs ON,
//!      sparse resident counts (`res_count = 64 < topk`, `res_count = 0`),
//!      and a 4-layer single-CUDA-Graph lazy WAR-safety stress test.
//! 2. `nemochonk_dsa_decoupled_store_and_linear_topk_parity_all_formats`
//!    - Bit-exact parity of `dsa_kv_index_store_decoupled_cuda` (`Fp8`, `Int8`, `Bf16`,
//!      plus KV-only `k_idx = None` for `Shared` layers) + `dsa_indexer_topk_linear_cuda`
//!      against standard paged `dsa_kv_index_store` + `dsa_indexer_topk`.
//! 3. `nemochonk_ssd_kv_end_to_end_full_and_shared_parity_subtile_and_readwave`
//!    - End-to-end synthetic NemoChonk parity for both `Full`-only and `Full + Shared`
//!      DSA topologies comparing:
//!      (a) reference in-VRAM `LayerKVPool` (`block_size = 32`),
//!      (b) all-hot `NemoChonkSsdKvPool`,
//!      (c) spilled `NemoChonkSsdKvPool` (`prefetch = false` exact mode forcing evictions,
//!      cold reads, and prefill sub-tiling -> close logits + exact argmax),
//!      (d) spilled `NemoChonkSsdKvPool` (`prefetch = true` ReadWave + adaptive residency
//!      bonus -> finite, close logits and `read_waves > 0`).
//! 4. `nemochonk_ssd_kv_scheduler_migration_mtp_downgrade_and_restore_lifecycle`
//!    - Full `HybridSchedulerState<NemoChonkInner>` lifecycle with `NemoChonkSsdKvPlan` +
//!      MTP enabled: short turn on scheduled lane with active MTP cycles (`LayerKVPool`),
//!      long turn routed via exclusive barrier with live migration + MTP downgrade to
//!      `NemoChonkSsdKvPool` AR (`mtp_cycles == None`, `ssd_kv.is_some()`,
//!      `paged_adapter.is_none()`), follow-up short turns deactivating `SsdKvPool`,
//!      restoring `LayerKVPool`, and resuming scheduled MTP, plus `reset_caches(Command)`
//!      reclaiming VMM tail extents cleanly.

#![allow(clippy::too_many_arguments)]

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use half::bf16;
use mlx_core::accelerator::cuda_graphs_disable_depth_for_test;
use mlx_core::array::{DType, MxArray};
use mlx_core::engine::backend::{ChatBackend, WholeTurnArgs};
use mlx_core::engine::cmd::ChatCmd;
use mlx_core::engine::hybrid_scheduler::HybridSchedulerState;
use mlx_core::engine::model_command::ModelCommand;
use mlx_core::engine::params::extract_chat_params;
use mlx_core::engine::plan::{DecoderPlan, MediaCapabilities, MediaInputs, TurnPlan};
use mlx_core::engine::types::{ChatConfig, ChatResult};
use mlx_core::kernels::nemochonk::{
    cuda_kernels_available, dsa_indexer_dual_topk_linear_cuda, dsa_indexer_topk,
    dsa_indexer_topk_linear_cuda, dsa_kv_index_store, dsa_kv_index_store_decoupled_cuda,
    dsa_paged_mqa, dsa_paged_mqa_prefill_sparse_lse_cuda,
};
use mlx_core::model_thread::LoopControl;
use mlx_core::models::nemochonk::cache::{NemoChonkRecurrentState, create_nemochonk_paged_adapter};
use mlx_core::models::nemochonk::config::{
    DsaConfig, FfnKind, GdpConfig, GdpDecayConfig, MixerKind, MoeConfig, MtpConfig,
    NEMOCHONK_PAGE_TOKENS, NemoChonkConfig, NemoChonkLoadOptions, ResidualConfig,
    WideResidualConfig, WideResidualRetentionConfig,
};
use mlx_core::models::nemochonk::forward::{forward_decode_paged_batched, forward_prefill_paged};
use mlx_core::models::nemochonk::weights::{
    NemoChonkBlockFfn, NemoChonkBlockMixer, NemoChonkBlockWeights, NemoChonkDenseFfnWeights,
    NemoChonkDsaIndexerWeights, NemoChonkDsaWeights, NemoChonkGdpWeights, NemoChonkLinear,
    NemoChonkMoeWeights, NemoChonkMtpFfn, NemoChonkMtpLayerWeights, NemoChonkMtpWeights,
    NemoChonkWeights, NemoChonkWideConnWeights,
};
use mlx_core::models::nemochonk::{
    NEMOCHONK_SSD_KV_PAGE_TOKENS, NemoChonkInner, NemoChonkSsdIndexFormat, NemoChonkSsdKvFormat,
    NemoChonkSsdKvPlan, NemoChonkSsdKvPool, NemoChonkSsdKvPreflight, NemoChonkSwapDirOverrideGuard,
    forward_ssd_kv_decode_step_for_test, forward_ssd_kv_prefill_chunk_for_test,
};
use mlx_core::tokenizer::ChatMessage;
use mlx_core::transformer::KvFormat;
use mlx_core::utils::safetensors::save_safetensors;
use mlx_paged_attn::nemochonk_ssd_kv::NemoChonkSsdKvPlanes;

// ============================================================================
// Deterministic RNG, FP8 E4M3/UE8M0 Reference Math & Helpers
// ============================================================================

struct Lcg(u64);

impl Lcg {
    fn new(seed: u64) -> Self {
        Self(seed.wrapping_mul(6364136223846793005).wrapping_add(1))
    }

    fn next_u32(&mut self) -> u32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 32) as u32
    }

    fn next_f32(&mut self, lo: f32, hi: f32) -> f32 {
        let u = (self.next_u32() as f64) / (u32::MAX as f64);
        (lo as f64 + u * ((hi - lo) as f64)) as f32
    }

    fn vec_f32(&mut self, len: usize, lo: f32, hi: f32) -> Vec<f32> {
        (0..len).map(|_| self.next_f32(lo, hi)).collect()
    }

    fn bf16(&mut self, shape: &[i64], scale: f32) -> MxArray {
        let n: usize = shape.iter().map(|&d| d as usize).product();
        let vals = self.vec_f32(n, -scale, scale);
        MxArray::from_float32(&vals, shape)
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap()
    }

    fn f32(&mut self, shape: &[i64], lo: f32, hi: f32) -> MxArray {
        let n: usize = shape.iter().map(|&d| d as usize).product();
        let vals = self.vec_f32(n, lo, hi);
        MxArray::from_float32(&vals, shape).unwrap()
    }

    fn mxfp4_pair(&mut self, e: usize, out: usize, in_dim: usize) -> (MxArray, MxArray) {
        let q_words = e * out * (in_dim / 8);
        let s_bytes = e * out * (in_dim / 32);
        let q: Vec<u32> = (0..q_words).map(|_| self.next_u32()).collect();
        let s: Vec<u8> = (0..s_bytes)
            .map(|_| 120u8 + (self.next_u32() % 3) as u8)
            .collect();
        (
            MxArray::from_uint32(&q, &[e as i64, out as i64, (in_dim / 8) as i64]).unwrap(),
            MxArray::from_uint8(&s, &[e as i64, out as i64, (in_dim / 32) as i64]).unwrap(),
        )
    }
}

#[inline]
fn round_bf16(x: f32) -> f32 {
    bf16::from_f32(x).to_f32()
}

fn bf16_array(vals: &[f32], shape: &[i64]) -> (MxArray, Vec<f32>) {
    let rounded: Vec<f32> = vals.iter().map(|&v| round_bf16(v)).collect();
    let arr = MxArray::from_float32(&rounded, shape)
        .unwrap()
        .astype(DType::BFloat16)
        .unwrap();
    (arr, rounded)
}

fn eval_f32(arr: &MxArray) -> Vec<f32> {
    arr.astype(DType::Float32)
        .unwrap()
        .to_float32_vec()
        .unwrap()
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| {
            assert!(x.is_finite() && y.is_finite(), "non-finite: {x} vs {y}");
            (x - y).abs()
        })
        .fold(0.0f32, f32::max)
}

fn cosine_sim(a: &[f32], b: &[f32]) -> f64 {
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        assert!(x.is_finite() && y.is_finite(), "non-finite: {x} vs {y}");
        dot += f64::from(x) * f64::from(y);
        na += f64::from(x) * f64::from(x);
        nb += f64::from(y) * f64::from(y);
    }
    dot / (na.sqrt() * nb.sqrt()).max(1e-12)
}

fn argmax_idx(vals: &[f32]) -> usize {
    vals.iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map(|(i, _)| i)
        .unwrap()
}

#[inline]
fn e4m3_encode_ref(f: f32) -> u8 {
    let fp8_max: u32 = 543 << 21;
    let denorm_mask: u32 = 141 << 23;
    let mut f_bits = f.to_bits();
    let sign = f_bits & 0x8000_0000;
    f_bits ^= sign;
    let mag: u8 = if f_bits >= fp8_max {
        if f_bits > 0x7F80_0000 { 0x7F } else { 0x7E }
    } else if f_bits < (121 << 23) {
        let shifted = (f32::from_bits(f_bits) + f32::from_bits(denorm_mask)).to_bits();
        shifted.wrapping_sub(denorm_mask) as u8
    } else {
        let mant_odd = (f_bits >> 20) & 1;
        let rebias = ((7i32 - 127) as u32) << 23;
        f_bits = f_bits
            .wrapping_add(rebias)
            .wrapping_add(0x7_FFFF)
            .wrapping_add(mant_odd);
        (f_bits >> 20) as u8
    };
    mag | ((sign >> 24) as u8)
}

#[inline]
fn e4m3_decode_ref(bits: u8) -> f32 {
    let sign = if (bits & 0x80) != 0 { -1.0f32 } else { 1.0f32 };
    let exp = ((bits >> 3) & 0x0F) as i32;
    let mant = (bits & 0x07) as f32;
    let mag = if exp == 0 {
        mant * 2.0f32.powi(-9)
    } else {
        (1.0 + mant / 8.0) * 2.0f32.powi(exp - 7)
    };
    sign * mag
}

#[inline]
fn e8m0_decode_ref(exp_byte: u8) -> f32 {
    if exp_byte == 0 {
        return 0.0;
    }
    f32::from_bits((exp_byte as u32) << 23)
}

#[inline]
fn ue8m0_ceil_ref(r: f32) -> f32 {
    if r <= 0.0 || r.is_nan() {
        return 0.0;
    }
    let min_scale = f32::from_bits(0x0040_0000);
    let min_norm = f32::from_bits(0x0080_0000);
    let max_scale = f32::from_bits(0x7F00_0000);
    if r <= min_scale {
        return min_scale;
    }
    if r <= min_norm {
        return min_norm;
    }
    if r >= max_scale {
        return max_scale;
    }
    let bits = r.to_bits();
    let exp_bits = if (bits & 0x007F_FFFF) != 0 {
        (bits & 0x7F80_0000) + 0x0080_0000
    } else {
        bits & 0x7F80_0000
    };
    f32::from_bits(exp_bits)
}

fn fp8_roundtrip_128_ref(row: &[f32]) -> Vec<f32> {
    let amax = row.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
    if amax <= 0.0 || amax.is_nan() {
        return vec![0.0; row.len()];
    }
    let scale = ue8m0_ceil_ref(amax / 448.0);
    let inv_s = 1.0 / scale;
    row.iter()
        .map(|&v| e4m3_decode_ref(e4m3_encode_ref((v * inv_s).clamp(-448.0, 448.0))) * scale)
        .collect()
}

/// Generate a synthetic FP8 E4M3 + UE8M0 linear index plane `[num_keys, 128]`
/// + scales `[num_keys]`, returning `(index_cache_u8_arr, index_scales_u8_arr, dequant_f32)`.
fn make_fp8_linear_index_plane(rng: &mut Lcg, num_keys: usize) -> (MxArray, MxArray, Vec<f32>) {
    let mut k_u8 = vec![0u8; num_keys * 128];
    let mut s_u8 = vec![0u8; num_keys];
    let mut dequant = vec![0.0f32; num_keys * 128];
    for (s, s_slot) in s_u8.iter_mut().enumerate().take(num_keys) {
        // Choose valid non-zero UE8M0 exponents around 2^-5 .. 2^-1 (122..126).
        let exp_b = 122u8 + (rng.next_u32() % 5) as u8;
        *s_slot = exp_b;
        let sc = e8m0_decode_ref(exp_b);
        let base = s * 128;
        for d in 0..128 {
            // Avoid NaN (0x7F / 0xFF) by keeping magnitude in 0..=0x7E.
            let raw = (rng.next_u32() & 0xFF) as u8;
            let clean = if (raw & 0x7F) == 0x7F {
                raw & 0xFE
            } else {
                raw
            };
            k_u8[base + d] = clean;
            dequant[base + d] = e4m3_decode_ref(clean) * sc;
        }
    }
    let ic = MxArray::from_uint8(&k_u8, &[num_keys as i64, 128]).unwrap();
    let is = MxArray::from_uint8(&s_u8, &[num_keys as i64]).unwrap();
    (ic, is, dequant)
}

/// Compute exact FP32 Lightning Indexer scores for `Q = 1` over `num_keys` linear FP8 keys.
fn compute_linear_indexer_scores_ref(
    q_bf16_vals: &[f32],
    w_vals: &[f32],
    k_dequant: &[f32],
    h_idx: usize,
    num_keys: usize,
    scale: f32,
    fp8_round_q: bool,
) -> Vec<f32> {
    let mut q_eff = vec![0.0f32; h_idx * 128];
    for h in 0..h_idx {
        let sl = &q_bf16_vals[h * 128..(h + 1) * 128];
        if fp8_round_q {
            q_eff[h * 128..(h + 1) * 128].copy_from_slice(&fp8_roundtrip_128_ref(sl));
        } else {
            q_eff[h * 128..(h + 1) * 128].copy_from_slice(sl);
        }
    }
    let mut scores = Vec::with_capacity(num_keys);
    for s in 0..num_keys {
        let k_row = &k_dequant[s * 128..(s + 1) * 128];
        let mut total = 0.0f32;
        for h in 0..h_idx {
            let q_row = &q_eff[h * 128..(h + 1) * 128];
            let mut dot = 0.0f32;
            for d in 0..128 {
                dot += q_row[d] * k_row[d];
            }
            if dot > 0.0 {
                total += (w_vals[h] * scale) * dot;
            }
        }
        scores.push(total);
    }
    scores
}

/// Verify a top-K output row (`[topk]`) against exact scores over the allowed
/// subset of indices (`allowed_mask`), accounting for floating-point tie tolerance
/// on boundary scores while strictly forbidding unsorted IDs, out-of-range IDs,
/// uninitialized garbage in `-1` padding slots, or non-allowed indices.
fn assert_topk_row_matches_ref(
    got_row: &[i32],
    eff_scores: &[f32],
    allowed: &[bool],
    topk: usize,
    tol: f32,
    label: &str,
) {
    assert_eq!(got_row.len(), topk, "{label}: row length mismatch");
    let allowed_indices: Vec<usize> = allowed
        .iter()
        .enumerate()
        .filter_map(|(i, &ok)| ok.then_some(i))
        .collect();
    let expected_valid = allowed_indices.len().min(topk);

    // If allowed_count <= topk, EVERY allowed index must appear in exact ascending order,
    // followed by exact `-1` padding in `expected_valid..topk` (zero uninitialized garbage!).
    if allowed_indices.len() <= topk {
        for (i, &id) in got_row.iter().enumerate() {
            let want = if i < expected_valid {
                allowed_indices[i] as i32
            } else {
                -1
            };
            assert_eq!(
                id,
                want,
                "{label}: sparse/exact mismatch at pos {i} (allowed_count={}, topk={topk}): got={id} want={want}",
                allowed_indices.len()
            );
        }
        return;
    }

    // Standard top-K case (`allowed_count > topk`):
    let mut order = allowed_indices.clone();
    order.sort_by(|&a, &b| {
        eff_scores[b]
            .total_cmp(&eff_scores[a])
            .then_with(|| a.cmp(&b))
    });
    let kth_score = eff_scores[order[topk - 1]];

    let mut prev = -1i32;
    let mut got_set = HashSet::with_capacity(topk);
    for (i, &id) in got_row.iter().enumerate() {
        assert!(
            id > prev && (id as usize) < eff_scores.len(),
            "{label}: invalid/unsorted id={id} prev={prev} at slot {i}"
        );
        assert!(
            allowed[id as usize],
            "{label}: selected disallowed token id={id} at slot {i}"
        );
        assert!(
            eff_scores[id as usize] >= kth_score - tol,
            "{label}: selected id={id} score={} < kth_score={kth_score} - {tol}",
            eff_scores[id as usize]
        );
        prev = id;
        assert!(got_set.insert(id), "{label}: duplicate id={id}");
    }

    // Every strictly-above-kth allowed token MUST be present.
    for &idx in &allowed_indices {
        if eff_scores[idx] > kth_score + tol {
            assert!(
                got_set.contains(&(idx as i32)),
                "{label}: missed strictly-top token idx={idx} score={} > kth_score={kth_score} + {tol}",
                eff_scores[idx]
            );
        }
    }
}

fn build_res_bits(
    num_keys: usize,
    block_size: usize,
    res_blocks: &[usize],
) -> (MxArray, Vec<bool>) {
    let num_blocks = num_keys.div_ceil(block_size);
    let res_words = num_blocks.div_ceil(32).max(1);
    let mut words = vec![0u32; res_words];
    let mut tok_res = vec![false; num_keys];
    for &b in res_blocks {
        if b < num_blocks {
            words[b >> 5] |= 1u32 << (b & 31);
            let start = b * block_size;
            let end = (start + block_size).min(num_keys);
            for slot in &mut tok_res[start..end] {
                *slot = true;
            }
        }
    }
    let arr = MxArray::from_uint32(&words, &[res_words as i64]).unwrap();
    (arr, tok_res)
}

// ============================================================================
// Test 1: Dual Top-K Linear CUDA (1-Stage, 2-Stage, Bonus Sweep, Sparse/Zero
//         Residency, CUDA Graphs ON, Multi-Layer Single-Graph WAR Safety)
// ============================================================================

#[test]
fn nemochonk_dsa_dual_topk_linear_cuda_matches_cpu_ref_1stage_2stage_and_sparse_res() {
    if !cuda_kernels_available() {
        eprintln!(
            "skipping nemochonk_dsa_dual_topk_linear_cuda_matches_cpu_ref_1stage_2stage_and_sparse_res: CUDA kernels unavailable"
        );
        return;
    }

    let mut rng = Lcg::new(11_001);
    let h_idx = 4usize;
    let block_size = 8usize;
    let scale = 1.0f32 / ((128 * h_idx) as f32).sqrt();
    let bonus_sweep = [0.0f32, 0.25, 0.5, 1.5];

    // Verify CUDA Graphs are ON (no leaked CudaGraphsGuard).
    assert_eq!(
        cuda_graphs_disable_depth_for_test(),
        0,
        "CUDA Graphs must be ON during dual top-K tests"
    );

    // ------------------------------------------------------------------------
    // Part A: 1-stage (nb=4096, topk=256) AND 2-stage (nb=20000, topk=2048)
    //         sweeping residency_bonus across [0.0, 0.25, 0.5, 1.5]
    // ------------------------------------------------------------------------
    for &(num_keys, topk, stage_label) in
        &[(4096usize, 256usize, "1stage"), (20_000, 2048, "2stage")]
    {
        let (ic_arr, is_arr, k_dequant) = make_fp8_linear_index_plane(&mut rng, num_keys);
        let (q_arr, q_vals) = bf16_array(
            &rng.vec_f32(h_idx * 128, -1.0, 1.0),
            &[1, h_idx as i64, 128],
        );
        // Include both positive and negative weights to stress signed-float radix.
        let w_vals = rng.vec_f32(h_idx, -1.2, 1.6);
        let w_arr = MxArray::from_float32(&w_vals, &[1, h_idx as i64]).unwrap();
        let pos_arr = MxArray::from_int32(&[(num_keys - 1) as i32], &[1]).unwrap();

        // Mark ~45% of 8-token blocks resident (enough to exceed `topk` cleanly).
        let num_blocks = num_keys.div_ceil(block_size);
        let res_blocks: Vec<usize> = (0..num_blocks).filter(|&b| (b * 17 + 5) % 11 < 5).collect();
        let (rb_arr, tok_res) = build_res_bits(num_keys, block_size, &res_blocks);
        let all_allowed = vec![true; num_keys];

        // Evaluate inputs once before timed/CUDA-Graph dispatches.
        MxArray::eval_arrays(&[&ic_arr, &is_arr, &q_arr, &w_arr, &pos_arr, &rb_arr]).unwrap();

        let raw_scores = compute_linear_indexer_scores_ref(
            &q_vals, &w_vals, &k_dequant, h_idx, num_keys, scale, true,
        );
        let mean_score =
            (raw_scores.iter().map(|&v| f64::from(v)).sum::<f64>() / (num_keys as f64)) as f32;

        let mut prev_res_count_in_next = 0usize;
        for &bonus in &bonus_sweep {
            // Execute twice with identical shapes so CUDA Graph capture AND replay both run.
            let mut last_res = Vec::new();
            let mut last_next = Vec::new();
            for rep in 0..2 {
                let dual = dsa_indexer_dual_topk_linear_cuda(
                    &q_arr,
                    &w_arr,
                    &ic_arr,
                    Some(&is_arr),
                    &pos_arr,
                    &rb_arr,
                    block_size as u32,
                    num_keys as u32,
                    topk as u32,
                    scale,
                    true,
                    bonus,
                )
                .unwrap();
                MxArray::eval_arrays(&[&dual.sel_res, &dual.sel_next]).unwrap();
                let got_res = dual.sel_res.to_int32().unwrap().to_vec();
                let got_next = dual.sel_next.to_int32().unwrap().to_vec();
                if rep == 1 {
                    assert_eq!(
                        got_res, last_res,
                        "{stage_label} bonus={bonus}: CUDA Graph replay sel_res drifted"
                    );
                    assert_eq!(
                        got_next, last_next,
                        "{stage_label} bonus={bonus}: CUDA Graph replay sel_next drifted"
                    );
                }
                last_res = got_res;
                last_next = got_next;
            }

            // Pass A (`sel_res`): unbiased resident-only top-K (independent of bonus).
            assert_topk_row_matches_ref(
                &last_res,
                &raw_scores,
                &tok_res,
                topk,
                5e-3,
                &format!("{stage_label} bonus={bonus} sel_res"),
            );

            // Pass B (`sel_next`): all-tokens top-K with MFlashKV residency bonus.
            let delta = if bonus > 0.0 {
                bonus * mean_score.max(0.1)
            } else {
                0.0
            };
            let next_scores: Vec<f32> = raw_scores
                .iter()
                .enumerate()
                .map(|(s, &v)| {
                    if delta > 0.0 && tok_res[s] {
                        v + delta
                    } else {
                        v
                    }
                })
                .collect();
            assert_topk_row_matches_ref(
                &last_next,
                &next_scores,
                &all_allowed,
                topk,
                5e-3,
                &format!("{stage_label} bonus={bonus} sel_next"),
            );

            let res_in_next = last_next
                .iter()
                .filter(|&&id| id >= 0 && tok_res[id as usize])
                .count();
            assert!(
                res_in_next >= prev_res_count_in_next,
                "{stage_label}: higher residency_bonus={bonus} should not reduce resident picks ({res_in_next} < {prev_res_count_in_next})"
            );
            prev_res_count_in_next = res_in_next;
        }
    }

    // ------------------------------------------------------------------------
    // Part B: Sparse residency (`res_count = 64 < topk = 256`) AND zero
    //         residency (`res_count = 0`) on BOTH 1-stage (4096) & 2-stage (20000)
    // ------------------------------------------------------------------------
    for &(num_keys, topk, stage_label) in
        &[(4096usize, 256usize, "1stage"), (20_000, 256, "2stage")]
    {
        let (ic_arr, is_arr, k_dequant) = make_fp8_linear_index_plane(&mut rng, num_keys);
        let (q_arr, q_vals) = bf16_array(
            &rng.vec_f32(h_idx * 128, -1.0, 1.0),
            &[1, h_idx as i64, 128],
        );
        let w_vals = rng.vec_f32(h_idx, 0.2, 1.4);
        let w_arr = MxArray::from_float32(&w_vals, &[1, h_idx as i64]).unwrap();
        let pos_arr = MxArray::from_int32(&[(num_keys - 1) as i32], &[1]).unwrap();
        let all_allowed = vec![true; num_keys];
        let raw_scores = compute_linear_indexer_scores_ref(
            &q_vals, &w_vals, &k_dequant, h_idx, num_keys, scale, true,
        );
        let mean_score =
            (raw_scores.iter().map(|&v| f64::from(v)).sum::<f64>() / (num_keys as f64)) as f32;

        // Case B1: exactly 8 resident blocks = 64 resident tokens (< topk = 256).
        let sparse_blocks = [3usize, 19, 77, 128, 255, 311, 400, 509];
        let (rb_sparse, tok_res_sparse) = build_res_bits(num_keys, block_size, &sparse_blocks);
        assert_eq!(tok_res_sparse.iter().filter(|&&b| b).count(), 64);

        let dual_sparse = dsa_indexer_dual_topk_linear_cuda(
            &q_arr,
            &w_arr,
            &ic_arr,
            Some(&is_arr),
            &pos_arr,
            &rb_sparse,
            block_size as u32,
            num_keys as u32,
            topk as u32,
            scale,
            true,
            0.5,
        )
        .unwrap();
        MxArray::eval_arrays(&[&dual_sparse.sel_res, &dual_sparse.sel_next]).unwrap();
        let got_res_sparse = dual_sparse.sel_res.to_int32().unwrap().to_vec();
        let got_next_sparse = dual_sparse.sel_next.to_int32().unwrap().to_vec();

        // Exact 64 sorted resident IDs followed by exact `-1` padding (no uninitialized garbage!).
        assert_topk_row_matches_ref(
            &got_res_sparse,
            &raw_scores,
            &tok_res_sparse,
            topk,
            5e-3,
            &format!("{stage_label} sparse_res_64 sel_res"),
        );
        assert!(
            got_res_sparse[64..].iter().all(|&v| v == -1),
            "{stage_label} sparse_res_64: tail [64..{topk}] must be all -1"
        );
        let delta_sparse = 0.5 * mean_score.max(0.1);
        let next_scores_sparse: Vec<f32> = raw_scores
            .iter()
            .enumerate()
            .map(|(s, &v)| {
                if tok_res_sparse[s] {
                    v + delta_sparse
                } else {
                    v
                }
            })
            .collect();
        assert_topk_row_matches_ref(
            &got_next_sparse,
            &next_scores_sparse,
            &all_allowed,
            topk,
            5e-3,
            &format!("{stage_label} sparse_res_64 sel_next"),
        );

        // Case B2: res_count == 0 -> sel_res is ALL `-1`, sel_next is valid unbiased top-K!
        let (rb_zero, tok_res_zero) = build_res_bits(num_keys, block_size, &[]);
        let dual_zero = dsa_indexer_dual_topk_linear_cuda(
            &q_arr,
            &w_arr,
            &ic_arr,
            Some(&is_arr),
            &pos_arr,
            &rb_zero,
            block_size as u32,
            num_keys as u32,
            topk as u32,
            scale,
            true,
            1.5,
        )
        .unwrap();
        MxArray::eval_arrays(&[&dual_zero.sel_res, &dual_zero.sel_next]).unwrap();
        let got_res_zero = dual_zero.sel_res.to_int32().unwrap().to_vec();
        let got_next_zero = dual_zero.sel_next.to_int32().unwrap().to_vec();

        assert!(
            got_res_zero.iter().all(|&v| v == -1),
            "{stage_label} res_count==0: sel_res must be all -1, got {:?}",
            &got_res_zero[..8]
        );
        assert_topk_row_matches_ref(
            &got_res_zero,
            &raw_scores,
            &tok_res_zero,
            topk,
            5e-3,
            &format!("{stage_label} res_count==0 sel_res"),
        );
        assert_topk_row_matches_ref(
            &got_next_zero,
            &raw_scores,
            &all_allowed,
            topk,
            5e-3,
            &format!("{stage_label} res_count==0 sel_next"),
        );
    }

    // ------------------------------------------------------------------------
    // Part C: Multi-layer single-CUDA-Graph stress test (4 back-to-back lazy
    //         calls sharing static workspace before a single `eval_arrays`)
    // ------------------------------------------------------------------------
    let stress_keys = 4096usize;
    let stress_topk = 256usize;
    let stress_bonuses = [0.0f32, 0.25, 0.5, 1.5];
    let num_blocks = stress_keys.div_ceil(block_size);

    struct LayerSpec {
        ic: MxArray,
        is: MxArray,
        q: MxArray,
        w: MxArray,
        pos: MxArray,
        rb: MxArray,
        tok_res: Vec<bool>,
        raw_scores: Vec<f32>,
        bonus: f32,
    }

    let mut specs = Vec::with_capacity(4);
    for (layer, &bonus) in stress_bonuses.iter().enumerate() {
        let (ic, is, k_dequant) = make_fp8_linear_index_plane(&mut rng, stress_keys);
        let (q, q_vals) = bf16_array(
            &rng.vec_f32(h_idx * 128, -1.0, 1.0),
            &[1, h_idx as i64, 128],
        );
        let w_vals = rng.vec_f32(h_idx, -0.8, 1.4);
        let w = MxArray::from_float32(&w_vals, &[1, h_idx as i64]).unwrap();
        let pos = MxArray::from_int32(&[(stress_keys - 1) as i32], &[1]).unwrap();
        // Layer 2 intentionally uses sparse residency (64 resident tokens < 256)
        // interleaved between dense-residency layers to catch any workspace bleed!
        let res_blocks: Vec<usize> = if layer == 2 {
            vec![1, 17, 45, 99, 140, 212, 333, 490]
        } else {
            (0..num_blocks)
                .filter(|&b| (b * (13 + layer * 2) + layer) % 7 < 3)
                .collect()
        };
        let (rb, tok_res) = build_res_bits(stress_keys, block_size, &res_blocks);
        let raw_scores = compute_linear_indexer_scores_ref(
            &q_vals,
            &w_vals,
            &k_dequant,
            h_idx,
            stress_keys,
            scale,
            true,
        );
        MxArray::eval_arrays(&[&ic, &is, &q, &w, &pos, &rb]).unwrap();
        specs.push(LayerSpec {
            ic,
            is,
            q,
            w,
            pos,
            rb,
            tok_res,
            raw_scores,
            bonus,
        });
    }

    // Build all 4 lazy ops back-to-back BEFORE a single `eval_arrays` call (2 rounds
    // to exercise both CUDA Graph capture and replay on the combined 4-layer graph).
    let all_allowed = vec![true; stress_keys];
    for round in 0..2 {
        let mut outs = Vec::with_capacity(4);
        for sp in &specs {
            let dual = dsa_indexer_dual_topk_linear_cuda(
                &sp.q,
                &sp.w,
                &sp.ic,
                Some(&sp.is),
                &sp.pos,
                &sp.rb,
                block_size as u32,
                stress_keys as u32,
                stress_topk as u32,
                scale,
                true,
                sp.bonus,
            )
            .unwrap();
            outs.push(dual);
        }
        let mut eval_refs: Vec<&MxArray> = Vec::with_capacity(8);
        for o in &outs {
            eval_refs.push(&o.sel_res);
            eval_refs.push(&o.sel_next);
        }
        MxArray::eval_arrays(&eval_refs).unwrap();

        for (layer, (sp, o)) in specs.iter().zip(outs.iter()).enumerate() {
            let got_res = o.sel_res.to_int32().unwrap().to_vec();
            let got_next = o.sel_next.to_int32().unwrap().to_vec();
            assert_topk_row_matches_ref(
                &got_res,
                &sp.raw_scores,
                &sp.tok_res,
                stress_topk,
                5e-3,
                &format!("multi_layer_war round={round} layer={layer} sel_res"),
            );
            let mean = (sp.raw_scores.iter().map(|&v| f64::from(v)).sum::<f64>()
                / (stress_keys as f64)) as f32;
            let delta = if sp.bonus > 0.0 {
                sp.bonus * mean.max(0.1)
            } else {
                0.0
            };
            let next_scores: Vec<f32> = sp
                .raw_scores
                .iter()
                .enumerate()
                .map(|(s, &v)| {
                    if delta > 0.0 && sp.tok_res[s] {
                        v + delta
                    } else {
                        v
                    }
                })
                .collect();
            assert_topk_row_matches_ref(
                &got_next,
                &next_scores,
                &all_allowed,
                stress_topk,
                5e-3,
                &format!("multi_layer_war round={round} layer={layer} sel_next"),
            );
        }
    }
}

// ============================================================================
// Test 2: Decoupled Store (FP8/INT8/BF16 + KV-only Shared) & Linear Top-K
//         Bit-Exact Parity vs Standard Paged Store & Paged Top-K
// ============================================================================

#[test]
fn nemochonk_dsa_decoupled_store_and_linear_topk_parity_all_formats() {
    if !cuda_kernels_available() {
        eprintln!(
            "skipping nemochonk_dsa_decoupled_store_and_linear_topk_parity_all_formats: CUDA kernels unavailable"
        );
        return;
    }

    let mut rng = Lcg::new(22_002);
    let seq_len = 200usize;
    let paged_bs = 32usize;
    let ssd_bs = NEMOCHONK_SSD_KV_PAGE_TOKENS; // 8
    let paged_nb = seq_len.div_ceil(paged_bs) + 2; // 9 pages
    let ssd_nb = seq_len.div_ceil(ssd_bs) + 4; // 29 hot slots
    let h_idx = 4usize;
    let topk = 64usize;
    let scale = 1.0f32 / ((128 * h_idx) as f32).sqrt();

    // Random shuffled physical block tables for BOTH paged (bs=32) and decoupled (bs=8).
    let shuffle = |rng: &mut Lcg, n: usize| -> Vec<i32> {
        let mut p: Vec<i32> = (0..n as i32).collect();
        for i in (1..n).rev() {
            let j = (rng.next_u32() as usize) % (i + 1);
            p.swap(i, j);
        }
        p
    };
    let paged_bt: Vec<i32> = shuffle(&mut rng, paged_nb)[..seq_len.div_ceil(paged_bs)].to_vec();
    let ssd_bt: Vec<i32> = shuffle(&mut rng, ssd_nb)[..seq_len.div_ceil(ssd_bs)].to_vec();

    // Include 2 skipped (-1) entries interleaved in the store inputs to verify skip parity.
    let mut k_rows = Vec::with_capacity((seq_len + 2) * 256);
    let mut v_rows = Vec::with_capacity((seq_len + 2) * 256);
    let mut ki_rows = Vec::with_capacity((seq_len + 2) * 128);
    let mut paged_slots = Vec::with_capacity(seq_len + 2);
    let mut ssd_kv_slots = Vec::with_capacity(seq_len + 2);
    let mut linear_idx_slots = Vec::with_capacity(seq_len + 2);

    for pos in 0..seq_len {
        if pos == 37 || pos == 141 {
            k_rows.extend(rng.vec_f32(256, -2.0, 2.0));
            v_rows.extend(rng.vec_f32(256, -2.0, 2.0));
            ki_rows.extend(rng.vec_f32(128, -2.0, 2.0));
            paged_slots.push(-1);
            ssd_kv_slots.push(-1);
            linear_idx_slots.push(-1);
        }
        k_rows.extend(rng.vec_f32(256, -2.0, 2.0));
        v_rows.extend(rng.vec_f32(256, -2.0, 2.0));
        ki_rows.extend(rng.vec_f32(128, -2.5, 2.5));
        paged_slots.push(paged_bt[pos / paged_bs] * (paged_bs as i32) + (pos % paged_bs) as i32);
        ssd_kv_slots.push(ssd_bt[pos / ssd_bs] * (ssd_bs as i32) + (pos % ssd_bs) as i32);
        linear_idx_slots.push(pos as i32);
    }

    let n_in = paged_slots.len() as i64;
    let (k_arr, _) = bf16_array(&k_rows, &[n_in, 256]);
    let (v_arr, _) = bf16_array(&v_rows, &[n_in, 256]);
    let (ki_arr, _) = bf16_array(&ki_rows, &[n_in, 128]);
    let paged_slots_arr = MxArray::from_int32(&paged_slots, &[n_in]).unwrap();
    let ssd_kv_slots_arr = MxArray::from_int32(&ssd_kv_slots, &[n_in]).unwrap();
    let linear_idx_slots_arr = MxArray::from_int32(&linear_idx_slots, &[n_in]).unwrap();

    // Queries spanning both dense (pos < topk) and sparse (pos >= topk).
    let q_count = 3usize;
    let (q_idx_arr, _) = bf16_array(
        &rng.vec_f32(q_count * h_idx * 128, -1.0, 1.0),
        &[q_count as i64, h_idx as i64, 128],
    );
    let w_arr = MxArray::from_float32(
        &rng.vec_f32(q_count * h_idx, -1.0, 1.5),
        &[q_count as i64, h_idx as i64],
    )
    .unwrap();
    let q_positions = [31i32, 120, (seq_len - 1) as i32];
    let q_pos_arr = MxArray::from_int32(&q_positions, &[q_count as i64]).unwrap();
    let q_seq_ids_arr = MxArray::zeros(&[q_count as i64], Some(DType::Int32)).unwrap();
    let paged_bt_arr = MxArray::from_int32(&paged_bt, &[1, paged_bt.len() as i64]).unwrap();
    let ssd_bt_arr = MxArray::from_int32(&ssd_bt, &[1, ssd_bt.len() as i64]).unwrap();

    // MQA queries to cross-check stored KV values end-to-end as well.
    let (q_mqa_arr, _) = bf16_array(
        &rng.vec_f32(q_count * 4 * 256, -0.8, 0.8),
        &[q_count as i64, 4, 256],
    );

    #[derive(Clone, Copy, Debug)]
    enum KvFmtCase {
        Fp8,
        Int8,
        Bf16,
    }

    for (kv_case, idx_is_fp8, fp8_round_idx) in [
        (KvFmtCase::Fp8, true, true),
        (KvFmtCase::Int8, true, true),
        (KvFmtCase::Bf16, false, false),
        (KvFmtCase::Bf16, false, true),
    ] {
        let kv_dtype = match kv_case {
            KvFmtCase::Fp8 => DType::Uint8,
            KvFmtCase::Int8 => DType::Int8,
            KvFmtCase::Bf16 => DType::BFloat16,
        };
        let make_kv_pools = |nb: usize, bs: usize| {
            let kc = MxArray::zeros(&[nb as i64, 1, bs as i64, 256], Some(kv_dtype)).unwrap();
            let vc = MxArray::zeros(&[nb as i64, 1, bs as i64, 256], Some(kv_dtype)).unwrap();
            let (ks, vs) = match kv_case {
                KvFmtCase::Fp8 => (
                    Some(
                        MxArray::zeros(&[nb as i64, 1, bs as i64, 2], Some(DType::Uint8)).unwrap(),
                    ),
                    Some(
                        MxArray::zeros(&[nb as i64, 1, bs as i64, 2], Some(DType::Uint8)).unwrap(),
                    ),
                ),
                KvFmtCase::Int8 => (
                    Some(MxArray::zeros(&[nb as i64, 1, bs as i64], Some(DType::Float32)).unwrap()),
                    Some(MxArray::zeros(&[nb as i64, 1, bs as i64], Some(DType::Float32)).unwrap()),
                ),
                KvFmtCase::Bf16 => (None, None),
            };
            (kc, vc, ks, vs)
        };

        // 1. Standard paged store (`bs = 32`).
        let (p_kc, p_vc, p_ks, p_vs) = make_kv_pools(paged_nb, paged_bs);
        let p_ic = MxArray::zeros(
            &[paged_nb as i64, paged_bs as i64, 128],
            Some(if idx_is_fp8 {
                DType::Uint8
            } else {
                DType::BFloat16
            }),
        )
        .unwrap();
        let p_is = idx_is_fp8.then(|| {
            MxArray::zeros(&[paged_nb as i64, paged_bs as i64], Some(DType::Uint8)).unwrap()
        });

        let ref_store = dsa_kv_index_store(
            &k_arr,
            &v_arr,
            &ki_arr,
            &paged_slots_arr,
            &p_kc,
            &p_vc,
            p_ks.as_ref(),
            p_vs.as_ref(),
            &p_ic,
            p_is.as_ref(),
            fp8_round_idx,
        )
        .unwrap();

        // 2. Decoupled store — Full layer (`k_idx = Some(&ki_arr)`).
        let (d_kc, d_vc, d_ks, d_vs) = make_kv_pools(ssd_nb, ssd_bs);
        let d_ic = MxArray::zeros(
            &[seq_len as i64, 128],
            Some(if idx_is_fp8 {
                DType::Uint8
            } else {
                DType::BFloat16
            }),
        )
        .unwrap();
        let d_is =
            idx_is_fp8.then(|| MxArray::zeros(&[seq_len as i64], Some(DType::Uint8)).unwrap());

        let dec_full = dsa_kv_index_store_decoupled_cuda(
            &k_arr,
            &v_arr,
            Some(&ki_arr),
            &ssd_kv_slots_arr,
            Some(&linear_idx_slots_arr),
            &d_kc,
            &d_vc,
            d_ks.as_ref(),
            d_vs.as_ref(),
            Some(&d_ic),
            d_is.as_ref(),
            fp8_round_idx,
        )
        .unwrap();

        // 3. Decoupled store — Shared layer KV-only (`k_idx = None`).
        let (s_kc, s_vc, s_ks, s_vs) = make_kv_pools(ssd_nb, ssd_bs);
        let dec_shared = dsa_kv_index_store_decoupled_cuda(
            &k_arr,
            &v_arr,
            None,
            &ssd_kv_slots_arr,
            None,
            &s_kc,
            &s_vc,
            s_ks.as_ref(),
            s_vs.as_ref(),
            None,
            None,
            fp8_round_idx,
        )
        .unwrap();
        assert!(dec_shared.index_cache.is_none());
        assert!(dec_shared.index_scales.is_none());

        // Compare KV + scales bit-exact for BOTH Full and Shared decoupled stores vs paged store.
        match kv_case {
            KvFmtCase::Fp8 => {
                let ref_k = ref_store.key_cache.to_uint8().unwrap();
                let ref_v = ref_store.value_cache.to_uint8().unwrap();
                let ref_ks = ref_store.k_scales.as_ref().unwrap().to_uint8().unwrap();
                let ref_vs = ref_store.v_scales.as_ref().unwrap().to_uint8().unwrap();
                for (tag, dec) in [("full", &dec_full), ("shared", &dec_shared)] {
                    let got_k = dec.key_cache.to_uint8().unwrap();
                    let got_v = dec.value_cache.to_uint8().unwrap();
                    let got_ks = dec.k_scales.as_ref().unwrap().to_uint8().unwrap();
                    let got_vs = dec.v_scales.as_ref().unwrap().to_uint8().unwrap();
                    for pos in 0..seq_len {
                        let ps = (paged_bt[pos / paged_bs] as usize) * paged_bs + (pos % paged_bs);
                        let ds = (ssd_bt[pos / ssd_bs] as usize) * ssd_bs + (pos % ssd_bs);
                        assert_eq!(
                            &got_k[ds * 256..(ds + 1) * 256],
                            &ref_k[ps * 256..(ps + 1) * 256],
                            "FP8 K mismatch ({tag}, pos={pos})"
                        );
                        assert_eq!(
                            &got_v[ds * 256..(ds + 1) * 256],
                            &ref_v[ps * 256..(ps + 1) * 256],
                            "FP8 V mismatch ({tag}, pos={pos})"
                        );
                        assert_eq!(
                            &got_ks[ds * 2..(ds + 1) * 2],
                            &ref_ks[ps * 2..(ps + 1) * 2],
                            "FP8 K scale mismatch ({tag}, pos={pos})"
                        );
                        assert_eq!(
                            &got_vs[ds * 2..(ds + 1) * 2],
                            &ref_vs[ps * 2..(ps + 1) * 2],
                            "FP8 V scale mismatch ({tag}, pos={pos})"
                        );
                    }
                }
            }
            KvFmtCase::Int8 => {
                let ref_k = ref_store.key_cache.to_int8().unwrap();
                let ref_v = ref_store.value_cache.to_int8().unwrap();
                let ref_ks = ref_store
                    .k_scales
                    .as_ref()
                    .unwrap()
                    .to_float32_vec()
                    .unwrap();
                let ref_vs = ref_store
                    .v_scales
                    .as_ref()
                    .unwrap()
                    .to_float32_vec()
                    .unwrap();
                for (tag, dec) in [("full", &dec_full), ("shared", &dec_shared)] {
                    let got_k = dec.key_cache.to_int8().unwrap();
                    let got_v = dec.value_cache.to_int8().unwrap();
                    let got_ks = dec.k_scales.as_ref().unwrap().to_float32_vec().unwrap();
                    let got_vs = dec.v_scales.as_ref().unwrap().to_float32_vec().unwrap();
                    for pos in 0..seq_len {
                        let ps = (paged_bt[pos / paged_bs] as usize) * paged_bs + (pos % paged_bs);
                        let ds = (ssd_bt[pos / ssd_bs] as usize) * ssd_bs + (pos % ssd_bs);
                        assert_eq!(
                            &got_k[ds * 256..(ds + 1) * 256],
                            &ref_k[ps * 256..(ps + 1) * 256],
                            "INT8 K mismatch ({tag}, pos={pos})"
                        );
                        assert_eq!(
                            &got_v[ds * 256..(ds + 1) * 256],
                            &ref_v[ps * 256..(ps + 1) * 256],
                            "INT8 V mismatch ({tag}, pos={pos})"
                        );
                        assert_eq!(
                            got_ks[ds].to_bits(),
                            ref_ks[ps].to_bits(),
                            "INT8 K scale bit mismatch ({tag}, pos={pos})"
                        );
                        assert_eq!(
                            got_vs[ds].to_bits(),
                            ref_vs[ps].to_bits(),
                            "INT8 V scale bit mismatch ({tag}, pos={pos})"
                        );
                    }
                }
            }
            KvFmtCase::Bf16 => {
                let ref_k = eval_f32(&ref_store.key_cache);
                let ref_v = eval_f32(&ref_store.value_cache);
                for (tag, dec) in [("full", &dec_full), ("shared", &dec_shared)] {
                    let got_k = eval_f32(&dec.key_cache);
                    let got_v = eval_f32(&dec.value_cache);
                    for pos in 0..seq_len {
                        let ps = (paged_bt[pos / paged_bs] as usize) * paged_bs + (pos % paged_bs);
                        let ds = (ssd_bt[pos / ssd_bs] as usize) * ssd_bs + (pos % ssd_bs);
                        assert_eq!(
                            &got_k[ds * 256..(ds + 1) * 256],
                            &ref_k[ps * 256..(ps + 1) * 256],
                            "BF16 K mismatch ({tag}, pos={pos})"
                        );
                        assert_eq!(
                            &got_v[ds * 256..(ds + 1) * 256],
                            &ref_v[ps * 256..(ps + 1) * 256],
                            "BF16 V mismatch ({tag}, pos={pos})"
                        );
                    }
                }
            }
        }

        // Compare linear index_cache (+ index_scales for FP8) bit-exact vs paged index_cache.
        let dec_ic = dec_full.index_cache.as_ref().unwrap();
        if idx_is_fp8 {
            let ref_ic = ref_store.index_cache.to_uint8().unwrap();
            let got_ic = dec_ic.to_uint8().unwrap();
            let ref_is = ref_store.index_scales.as_ref().unwrap().to_uint8().unwrap();
            let got_is = dec_full.index_scales.as_ref().unwrap().to_uint8().unwrap();
            for pos in 0..seq_len {
                let ps = (paged_bt[pos / paged_bs] as usize) * paged_bs + (pos % paged_bs);
                assert_eq!(
                    &got_ic[pos * 128..(pos + 1) * 128],
                    &ref_ic[ps * 128..(ps + 1) * 128],
                    "FP8 index_cache mismatch at pos={pos}"
                );
                assert_eq!(
                    got_is[pos], ref_is[ps],
                    "FP8 index_scales mismatch at pos={pos}"
                );
            }
        } else {
            let ref_ic = eval_f32(&ref_store.index_cache);
            let got_ic = eval_f32(dec_ic);
            for pos in 0..seq_len {
                let ps = (paged_bt[pos / paged_bs] as usize) * paged_bs + (pos % paged_bs);
                assert_eq!(
                    &got_ic[pos * 128..(pos + 1) * 128],
                    &ref_ic[ps * 128..(ps + 1) * 128],
                    "BF16 index_cache mismatch at pos={pos}"
                );
            }
        }

        // 4. Bit-exact top-K parity: `dsa_indexer_topk_linear_cuda` vs `dsa_indexer_topk`.
        let paged_topk = dsa_indexer_topk(
            &q_idx_arr,
            &w_arr,
            &ref_store.index_cache,
            ref_store.index_scales.as_ref(),
            &paged_bt_arr,
            &q_seq_ids_arr,
            &q_pos_arr,
            topk as u32,
            scale,
            idx_is_fp8,
            Some(seq_len as u32),
        )
        .unwrap();
        let linear_topk = dsa_indexer_topk_linear_cuda(
            &q_idx_arr,
            &w_arr,
            dec_ic,
            dec_full.index_scales.as_ref(),
            &q_pos_arr,
            topk as u32,
            scale,
            idx_is_fp8,
            Some(seq_len as u32),
        )
        .unwrap();
        let paged_ids = paged_topk.to_int32().unwrap().to_vec();
        let linear_ids = linear_topk.to_int32().unwrap().to_vec();
        assert_eq!(
            linear_ids, paged_ids,
            "dsa_indexer_topk_linear_cuda != paged dsa_indexer_topk (kv={kv_case:?}, fp8_idx={idx_is_fp8})"
        );

        // 5. Cross-check sparse MQA output using `bs=8` decoupled KV vs `bs=32` paged KV.
        let sm_scale = (256.0f32).sqrt().recip();
        let mqa_paged = dsa_paged_mqa(
            &q_mqa_arr,
            &ref_store.key_cache,
            &ref_store.value_cache,
            ref_store.k_scales.as_ref(),
            ref_store.v_scales.as_ref(),
            &paged_bt_arr,
            &q_seq_ids_arr,
            &q_pos_arr,
            Some(&paged_topk),
            sm_scale,
            Some(seq_len as u32),
        )
        .unwrap();
        let mqa_dec = dsa_paged_mqa(
            &q_mqa_arr,
            &dec_full.key_cache,
            &dec_full.value_cache,
            dec_full.k_scales.as_ref(),
            dec_full.v_scales.as_ref(),
            &ssd_bt_arr,
            &q_seq_ids_arr,
            &q_pos_arr,
            Some(&linear_topk),
            sm_scale,
            Some(seq_len as u32),
        )
        .unwrap();
        let err = max_abs_diff(&eval_f32(&mqa_paged), &eval_f32(&mqa_dec));
        assert!(
            err <= 1e-2,
            "sparse MQA decoupled(bs=8) vs paged(bs=32) mismatch (kv={kv_case:?}): max_err={err}"
        );

        // 6. Verify KV-Partitioned Online-Softmax LSE kernel (`dsa_paged_mqa_prefill_sparse_lse_cuda`)
        //    on Tensor Core path (`H_q = 16` and non-multiple-of-16 `H_q = 20`) across all KV formats:
        //    split `ssd_bt` into 3 disjoint partitions (including partitions where `q_pos = 31` has
        //    0 valid tokens -> `out_l == 0.0`, `out_m == -inf`, `out == 0.0`) and verify exact merge
        //    parity against single-pass `dsa_paged_mqa`.
        let n_ssd_blocks = ssd_bt.len();
        let part_ranges = [
            (0usize, n_ssd_blocks / 3),
            (n_ssd_blocks / 3, (2 * n_ssd_blocks) / 3),
            ((2 * n_ssd_blocks) / 3, n_ssd_blocks),
        ];
        for h_tc in [16usize, 20usize] {
            let (q_tc_arr, _) = bf16_array(
                &rng.vec_f32(q_count * h_tc * 256, -0.8, 0.8),
                &[q_count as i64, h_tc as i64, 256],
            );
            let mqa_tc_ref = dsa_paged_mqa(
                &q_tc_arr,
                &dec_full.key_cache,
                &dec_full.value_cache,
                dec_full.k_scales.as_ref(),
                dec_full.v_scales.as_ref(),
                &ssd_bt_arr,
                &q_seq_ids_arr,
                &q_pos_arr,
                Some(&linear_topk),
                sm_scale,
                Some(seq_len as u32),
            )
            .unwrap();
            let ref_tc_vals = eval_f32(&mqa_tc_ref);

            let mut merged_o = vec![0.0f32; q_count * h_tc * 256];
            let mut merged_m = vec![f32::NEG_INFINITY; q_count * h_tc];
            let mut merged_l = vec![0.0f32; q_count * h_tc];
            let mut saw_zero_l_row = false;

            for (p_s, p_e) in part_ranges {
                let mut part_bt = vec![-1i32; n_ssd_blocks];
                part_bt[p_s..p_e].copy_from_slice(&ssd_bt[p_s..p_e]);
                let part_bt_arr = MxArray::from_int32(&part_bt, &[1, n_ssd_blocks as i64]).unwrap();
                let (o_p, m_p, l_p) = dsa_paged_mqa_prefill_sparse_lse_cuda(
                    &q_tc_arr,
                    &dec_full.key_cache,
                    &dec_full.value_cache,
                    dec_full.k_scales.as_ref(),
                    dec_full.v_scales.as_ref(),
                    &part_bt_arr,
                    &q_seq_ids_arr,
                    &q_pos_arr,
                    &linear_topk,
                    sm_scale,
                    Some(seq_len as u32),
                )
                .unwrap();
                let o_vals = eval_f32(&o_p);
                let m_vals = eval_f32(&m_p);
                let l_vals = eval_f32(&l_p);
                assert_eq!(o_vals.len(), q_count * h_tc * 256);
                assert_eq!(m_vals.len(), q_count * h_tc);
                assert_eq!(l_vals.len(), q_count * h_tc);

                for row in 0..(q_count * h_tc) {
                    let lp = l_vals[row];
                    let mp = m_vals[row];
                    if lp == 0.0 {
                        saw_zero_l_row = true;
                        assert!(
                            mp == f32::NEG_INFINITY,
                            "empty partition row must emit m=-inf (kv={kv_case:?}, h={h_tc}, got {mp})"
                        );
                        continue;
                    }
                    assert!(lp > 0.0 && lp.is_finite() && mp.is_finite());
                    let la = merged_l[row];
                    let ma = merged_m[row];
                    let m_new = ma.max(mp);
                    let wa = if la > 0.0 {
                        la * (ma - m_new).exp()
                    } else {
                        0.0
                    };
                    let wp = lp * (mp - m_new).exp();
                    let l_new = wa + wp;
                    let inv_l = 1.0 / l_new;
                    let base = row * 256;
                    for d in 0..256 {
                        merged_o[base + d] =
                            (merged_o[base + d] * wa + o_vals[base + d] * wp) * inv_l;
                    }
                    merged_m[row] = m_new;
                    merged_l[row] = l_new;
                }
            }
            assert!(
                saw_zero_l_row,
                "expected at least one all-masked partition row for q_pos=31"
            );
            let tc_err = max_abs_diff(&ref_tc_vals, &merged_o);
            assert!(
                tc_err <= 1e-2,
                "TC LSE 3-partition online-softmax mismatch (kv={kv_case:?}, H_q={h_tc}): max_err={tc_err}"
            );
        }
    }

    if cuda_kernels_available() {
        assert_eq!(cuda_graphs_disable_depth_for_test(), 0);
    }
}

// ============================================================================
// Synthetic NemoChonk Builders for Tests 3 & 4
// ============================================================================

fn make_ssd_test_config(pattern: &str, sharing: &str, topk: usize) -> NemoChonkConfig {
    let mut cfg = NemoChonkConfig {
        dim: 64,
        n_layers: pattern.len(),
        head_dim: 256,
        hidden_dim: 128,
        n_heads: 4,
        n_kv_heads: 1,
        rope_theta: 10_000.0,
        norm_eps: 1e-5,
        vocab_size: 128,
        tied_embeddings: false,
        max_position_embeddings: 4096,
        nope: Some("nope".to_string()),
        hybrid_layer_pattern: pattern.to_string(),
        layer_naming_convention: "megatron".to_string(),
        ffn_type: "squared_relu".to_string(),
        squared_relu_tanh_clamp_scale: 16.0,
        unemb_logits_in_fp32: true,
        residual_in_fp32: false,
        dsa: Some(DsaConfig {
            topk,
            n_heads: 4,
            head_dim: 128,
            rope_head_dim: 0,
            match_nope: true,
            ssmax_scaling: false,
            norm_eps: 1e-6,
            sharing: Some(sharing.to_string()),
            fp8_indexer: true,
            fp8_kv_cache: true,
        }),
        moe: Some(MoeConfig {
            num_experts: 16,
            num_experts_per_tok: 4,
            num_expert_groups: 1,
            num_expert_groups_per_tok: 1,
            routed_scale: 2.0,
            expert_hidden_dim: 64,
            num_shared_experts: 1,
            expert_latent_dim: 64,
            expert_latent_rms_norm: true,
            shortcut_moe_pos1: true,
            experts_fake_quant: Some("mxfp4".to_string()),
            renorm_strategy: "NORMALIZED_SIGMOID".to_string(),
            use_load_balancing_bias: true,
            router_bias_space: "score".to_string(),
        }),
        gdp: GdpConfig {
            n_qk_heads: 2,
            n_v_heads: 2,
            qk_head_dim: 128,
            v_head_dim: 64,
            conv_kernel_size: 4,
            output_gate: "mamba2".to_string(),
            decay: GdpDecayConfig {
                activation: "softplus".to_string(),
                lower_bound: None,
            },
            num_householder: 3,
        },
        residual: ResidualConfig {
            residual_discount: None,
            wide_residual: WideResidualConfig {
                num_residuals: 3,
                wide_embedding: false,
                write_init_scale: 0.01,
                retention: WideResidualRetentionConfig {
                    init: 0.999,
                    max_forget: 0.1,
                },
            },
        },
        vision_encoder: None,
        mtp: Some(MtpConfig {
            n_layers: 1,
            depth: 3,
            target_activation_layers: Some("-1".to_string()),
            norm_strategy: "megatron".to_string(),
            is_moe: true,
            nope: Some("nope".to_string()),
            shortcut_moe: true,
            dsa: Some(DsaConfig {
                topk,
                n_heads: 4,
                head_dim: 128,
                rope_head_dim: 0,
                match_nope: true,
                ssmax_scaling: false,
                norm_eps: 1e-6,
                sharing: None,
                fp8_indexer: true,
                fp8_kv_cache: true,
            }),
        }),
        quantization: None,
        converted: None,
        blocks: Vec::new(),
    };
    cfg.finalize_and_validate().unwrap();
    cfg
}

fn make_ssd_test_weights(cfg: &NemoChonkConfig, seed: u64) -> NemoChonkWeights {
    let mut rng = Lcg::new(seed);
    let d = cfg.dim as i64;
    let v = cfg.vocab_size as i64;
    let s = cfg.num_residual_streams() as i64;
    let hd = cfg.head_dim as i64;
    let n_heads = cfg.n_heads as i64;
    let moe_cfg = cfg.moe.as_ref().unwrap();
    let dsa_cfg = cfg.dsa.as_ref().unwrap();

    let make_conn = |rng: &mut Lcg| NemoChonkWideConnWeights {
        read_logit: rng.f32(&[s], -0.5, 0.5),
        write_logit: rng.f32(&[s], -1.0, 0.0),
        retention_logit: rng.f32(&[s], 1.0, 4.0),
    };

    let make_dsa = |rng: &mut Lcg, has_indexer: bool| {
        let qkv_out = (n_heads + 2) * hd;
        let wqkv = NemoChonkLinear::Bf16(rng.bf16(&[qkv_out, d], 0.08));
        let wo = NemoChonkLinear::Bf16(rng.bf16(&[d, n_heads * hd], 0.04));
        let indexer = if has_indexer {
            let idx_d = dsa_cfg.head_dim as i64;
            let idx_h = dsa_cfg.n_heads as i64;
            Some(NemoChonkDsaIndexerWeights {
                q_input_norm_w: rng
                    .bf16(&[d], 0.2)
                    .add_scalar(1.0)
                    .unwrap()
                    .astype(DType::BFloat16)
                    .unwrap(),
                q_input_norm_b: rng.bf16(&[d], 0.05),
                wq_b: NemoChonkLinear::Bf16(rng.bf16(&[idx_h * idx_d, d], 0.08)),
                wk_wproj: rng.bf16(&[idx_d + idx_h, d], 0.08),
                k_norm_w: rng
                    .bf16(&[idx_d], 0.2)
                    .add_scalar(1.0)
                    .unwrap()
                    .astype(DType::BFloat16)
                    .unwrap(),
                k_norm_b: rng.bf16(&[idx_d], 0.05),
            })
        } else {
            None
        };
        NemoChonkDsaWeights { wqkv, wo, indexer }
    };

    let make_moe = |rng: &mut Lcg, wide: bool| {
        let (w1_q, w1_s) = rng.mxfp4_pair(
            moe_cfg.num_experts,
            moe_cfg.expert_hidden_dim,
            moe_cfg.expert_latent_dim,
        );
        let (w2_q, w2_s) = rng.mxfp4_pair(
            moe_cfg.num_experts,
            moe_cfg.expert_latent_dim,
            moe_cfg.expert_hidden_dim,
        );
        let d_lat = moe_cfg.expert_latent_dim as i64;
        let i_sh = (moe_cfg.expert_hidden_dim * moe_cfg.num_shared_experts) as i64;
        NemoChonkMoeWeights {
            ffn_conn: if wide { Some(make_conn(rng)) } else { None },
            ffn_norm_w: rng
                .bf16(&[d], 0.1)
                .add_scalar(1.0)
                .unwrap()
                .astype(DType::BFloat16)
                .unwrap(),
            shortcut_read_logit: if wide {
                Some(rng.f32(&[s], -0.5, 0.5))
            } else {
                None
            },
            shortcut_pre_norm_w: Some(
                rng.bf16(&[d], 0.1)
                    .add_scalar(1.0)
                    .unwrap()
                    .astype(DType::BFloat16)
                    .unwrap(),
            ),
            gate_w: rng.bf16(&[moe_cfg.num_experts as i64, d], 0.15),
            router_biases: Some(rng.f32(&[moe_cfg.num_experts as i64], -0.1, 0.1)),
            down_proj_w: rng.bf16(&[d_lat, d], 0.08),
            latent_norm_w: rng
                .bf16(&[d_lat], 0.1)
                .add_scalar(1.0)
                .unwrap()
                .astype(DType::BFloat16)
                .unwrap(),
            up_proj_w: rng.bf16(&[d, d_lat], 0.08),
            w1_q,
            w1_s,
            w2_q,
            w2_s,
            shared_w1: NemoChonkLinear::Bf16(rng.bf16(&[i_sh, d], 0.08)),
            shared_w2: NemoChonkLinear::Bf16(rng.bf16(&[d, i_sh], 0.08)),
        }
    };

    let tok_embeddings = rng.bf16(&[v, d], 0.25);
    let mut blocks = Vec::with_capacity(cfg.blocks.len());
    for &spec in &cfg.blocks {
        let attn_conn = make_conn(&mut rng);
        let attention_norm_w = rng
            .bf16(&[d], 0.1)
            .add_scalar(1.0)
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
        let mixer = match spec.mixer {
            MixerKind::Gdp => {
                let c_all = cfg.gdp.qkv_gate_dim() as i64;
                let c_conv = cfg.gdp.conv_channels() as i64;
                let c_db = cfg.gdp.decay_beta_dim() as i64;
                let h = cfg.gdp.n_qk_heads as i64;
                let h_dv = (cfg.gdp.n_v_heads * cfg.gdp.v_head_dim) as i64;
                NemoChonkBlockMixer::Gdp(
                    NemoChonkGdpWeights::from_parts(
                        rng.bf16(&[c_all, d], 0.06),
                        rng.bf16(&[c_db, d], 0.08),
                        rng.bf16(&[c_conv, 4], 0.15),
                        rng.f32(&[h], -1.0, 0.5),
                        rng.f32(&[h], -0.5, 0.5),
                        rng.bf16(&[h_dv], 0.1)
                            .add_scalar(1.0)
                            .unwrap()
                            .astype(DType::BFloat16)
                            .unwrap(),
                        rng.bf16(&[d, h_dv], 0.06),
                    )
                    .unwrap(),
                )
            }
            MixerKind::Dsa => NemoChonkBlockMixer::Dsa(make_dsa(&mut rng, spec.has_indexer())),
        };
        let ffn = match spec.ffn {
            FfnKind::None => NemoChonkBlockFfn::None,
            FfnKind::Dense => NemoChonkBlockFfn::Dense(NemoChonkDenseFfnWeights {
                ffn_conn: make_conn(&mut rng),
                ffn_norm_w: rng
                    .bf16(&[d], 0.1)
                    .add_scalar(1.0)
                    .unwrap()
                    .astype(DType::BFloat16)
                    .unwrap(),
                w1: NemoChonkLinear::Bf16(rng.bf16(&[cfg.hidden_dim as i64, d], 0.08)),
                w2: NemoChonkLinear::Bf16(rng.bf16(&[d, cfg.hidden_dim as i64], 0.08)),
            }),
            FfnKind::Moe => NemoChonkBlockFfn::Moe(make_moe(&mut rng, true)),
        };
        blocks.push(NemoChonkBlockWeights {
            spec,
            attn_conn,
            attention_norm_w,
            mixer,
            ffn,
        });
    }

    let mtp = Some(NemoChonkMtpWeights {
        norm_e_w: Some(
            rng.bf16(&[d], 0.1)
                .add_scalar(1.0)
                .unwrap()
                .astype(DType::BFloat16)
                .unwrap(),
        ),
        norm_h_w: Some(
            rng.bf16(&[d], 0.1)
                .add_scalar(1.0)
                .unwrap()
                .astype(DType::BFloat16)
                .unwrap(),
        ),
        mtp_linear: NemoChonkLinear::Bf16(rng.bf16(&[d, 2 * d], 0.06)),
        norm_w: rng
            .bf16(&[d], 0.1)
            .add_scalar(1.0)
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap(),
        layers: vec![
            NemoChonkMtpLayerWeights::new(
                rng.bf16(&[d], 0.1)
                    .add_scalar(1.0)
                    .unwrap()
                    .astype(DType::BFloat16)
                    .unwrap(),
                make_dsa(&mut rng, true),
                NemoChonkMtpFfn::Moe(make_moe(&mut rng, false)),
                cfg,
            )
            .unwrap(),
        ],
    });

    let wide_readout_logit = rng.f32(&[s], -0.2, 0.4);
    let norm_w = rng
        .bf16(&[d], 0.1)
        .add_scalar(1.0)
        .unwrap()
        .astype(DType::BFloat16)
        .unwrap();
    let lm_head_w = rng.bf16(&[v, d], 0.15);

    NemoChonkWeights {
        config: cfg.clone(),
        tok_embeddings,
        blocks,
        wide_readout_logit,
        norm_w,
        lm_head_w,
        draft_lm_head_mxfp4: None,
        mtp,
        vision: None,
        resident_bytes: 0,
        checkpoint_fingerprint: [0u8; 32],
        trunk_mxfp8: false,
    }
}

fn build_ssd_plan_for_config(
    cfg: &NemoChonkConfig,
    kv_format: NemoChonkSsdKvFormat,
    index_format: NemoChonkSsdIndexFormat,
    hot_slots_per_layer: u32,
    physical_window_tokens: u32,
    virtual_window_tokens: u32,
) -> NemoChonkSsdKvPlan {
    let num_dsa_layers = cfg.num_dsa_layers();
    let mut has_indexer = vec![false; num_dsa_layers];
    let mut anchor_of_layer = vec![0usize; num_dsa_layers];
    let mut consumers_of_anchor = vec![Vec::new(); num_dsa_layers];
    for block in &cfg.blocks {
        if block.mixer != MixerKind::Dsa {
            continue;
        }
        let l = block.dsa_layer_idx.unwrap();
        match block.dsa_mode {
            mlx_core::models::nemochonk::config::DsaMode::Full => {
                has_indexer[l] = true;
                anchor_of_layer[l] = l;
                consumers_of_anchor[l].push(l);
            }
            mlx_core::models::nemochonk::config::DsaMode::Shared { anchor_dsa_idx } => {
                has_indexer[l] = false;
                anchor_of_layer[l] = anchor_dsa_idx;
                consumers_of_anchor[anchor_dsa_idx].push(l);
            }
            mlx_core::models::nemochonk::config::DsaMode::Off => {}
        }
    }
    let num_full = has_indexer.iter().filter(|&&f| f).count() as u64;
    let index_bytes =
        num_full * u64::from(virtual_window_tokens) * (index_format.bytes_per_token() as u64);
    NemoChonkSsdKvPlan {
        kv_format,
        index_format,
        virtual_window_tokens,
        physical_window_tokens,
        num_dsa_layers,
        has_indexer,
        anchor_of_layer,
        consumers_of_anchor,
        hot_slots_per_layer,
        index_bytes,
        budget_bytes: 0,
    }
}

/// Run chunked prefill + greedy autoregressive decode on `NemoChonkSsdKvPool` and
/// return `(prefill_last_logits, decode_logits_per_step, final_stats, max_observed_bonus)`.
fn run_ssd_kv_decode(
    weights: &NemoChonkWeights,
    plan: NemoChonkSsdKvPlan,
    prompt: &[u32],
    decode_tokens: &[u32],
    chunk_tokens: usize,
    prefetch: bool,
) -> (
    Vec<f32>,
    Vec<Vec<f32>>,
    mlx_core::models::nemochonk::NemoChonkSsdKvStats,
    f32,
) {
    let mut pool = NemoChonkSsdKvPool::new(plan).expect("create NemoChonkSsdKvPool");
    pool.set_prefetch_enabled(prefetch);
    let mut gdp = NemoChonkRecurrentState::zeros(&weights.config).expect("init GDP state");

    let mut prefill_logits = None;
    let mut cursor = 0usize;
    while cursor < prompt.len() {
        let end = (cursor + chunk_tokens).min(prompt.len());
        let is_last = end == prompt.len();
        let out = forward_ssd_kv_prefill_chunk_for_test(
            weights,
            &mut pool,
            &mut gdp,
            &prompt[cursor..end],
            cursor,
            is_last,
        )
        .expect("ssd_kv prefill chunk");
        if is_last {
            let logits = out.last_logits_f32.expect("last chunk logits");
            let mut refs: Vec<&MxArray> = vec![&logits];
            gdp.collect_arrays_for_eval(&mut refs);
            MxArray::eval_arrays(&refs).unwrap();
            prefill_logits = Some(eval_f32(&logits));
        } else {
            let mut refs: Vec<&MxArray> = vec![&out.hidden_h_final];
            gdp.collect_arrays_for_eval(&mut refs);
            MxArray::eval_arrays(&refs).unwrap();
        }
        cursor = end;
    }

    let mut decode_logits = Vec::with_capacity(decode_tokens.len());
    let mut max_bonus = 0.0f32;
    for (step, &tok) in decode_tokens.iter().enumerate() {
        let pos = prompt.len() + step;
        let out = forward_ssd_kv_decode_step_for_test(
            weights,
            &mut pool,
            &mut gdp,
            tok,
            pos,
            step as u64,
        )
        .expect("ssd_kv decode step");

        let mut refs: Vec<&MxArray> = vec![&out.logits_f32];
        gdp.collect_arrays_for_eval(&mut refs);
        for (_, sel_next) in &out.wave_sel_next {
            refs.push(sel_next);
        }
        MxArray::eval_arrays(&refs).unwrap();
        decode_logits.push(eval_f32(&out.logits_f32));

        if !out.wave_sel_next.is_empty() {
            let sel_refs: Vec<(usize, &MxArray)> =
                out.wave_sel_next.iter().map(|(l, arr)| (*l, arr)).collect();
            let pinned_block = (pos / NEMOCHONK_SSD_KV_PAGE_TOKENS) as u32;
            pool.submit_read_wave_from_sel_next(&sel_refs, &[pinned_block])
                .expect("submit_read_wave_from_sel_next");
            for &(l, _) in &sel_refs {
                let b = pool.effective_residency_bonus(l);
                assert!(b.is_finite() && b >= 0.0);
                assert_eq!(
                    (b * 4.0).round() * 0.25,
                    b,
                    "residency bonus must stay 0.25-quantized"
                );
                max_bonus = max_bonus.max(b);
            }
        }
    }
    pool.complete_pending_wave_and_patch(false)
        .expect("quiesce trailing wave");
    let stats = pool.stats().clone();
    (
        prefill_logits.expect("prefill logits"),
        decode_logits,
        stats,
        max_bonus,
    )
}

// ============================================================================
// Test 3: End-to-End Synthetic NemoChonk Parity (`Full`-only & `Full + Shared`)
//         LayerKVPool vs All-Hot vs Spilled Exact (Sub-Tiled) vs ReadWave
// ============================================================================

#[test]
fn nemochonk_ssd_kv_end_to_end_full_and_shared_parity_subtile_and_readwave() {
    if !NemoChonkSsdKvPlanes::is_supported() {
        eprintln!(
            "skipping nemochonk_ssd_kv_end_to_end_full_and_shared_parity_subtile_and_readwave: CUDA unavailable"
        );
        return;
    }

    // Exercise BOTH:
    // 1. Full-only DSA topology (2 Full DSA layers, 0 Shared layers)
    // 2. Full + Shared DSA topology (1 Full anchor + 1 Shared consumer)
    let topologies = [
        (
            "full_only",
            "M-M*EM*E",
            "off,off,off,full,off,off,full,off",
            33_001u64,
        ),
        (
            "full_and_shared",
            "M-M*EME*E",
            "off,off,off,full,off,off,off,shared,off",
            33_002u64,
        ),
    ];

    let topk = 16usize;
    let prompt_len = 320usize; // 40 x 8-token SSD blocks
    let chunk_tokens = 64usize; // 8 blocks/chunk -> triggers evictions + multi-subtile prefill!
    let decode_steps = 12usize;

    for (topo_name, pattern, sharing, seed) in topologies {
        let cfg = make_ssd_test_config(pattern, sharing, topk);
        let weights = make_ssd_test_weights(&cfg, seed);

        let mut tok_rng = Lcg::new(seed ^ 0xA5A5);
        let prompt: Vec<u32> = (0..prompt_len)
            .map(|_| tok_rng.next_u32() % (cfg.vocab_size as u32))
            .collect();
        let decode_tokens: Vec<u32> = (0..decode_steps)
            .map(|_| tok_rng.next_u32() % (cfg.vocab_size as u32))
            .collect();

        // 1. Reference in-VRAM `LayerKVPool` decoder (`block_size = 32`, FP8 KV + FP8 Index).
        let total_tokens = prompt_len + decode_steps;
        let ref_blocks = (total_tokens as u32).div_ceil(NEMOCHONK_PAGE_TOKENS) + 4;
        let mut ref_adapter = create_nemochonk_paged_adapter(
            &cfg,
            ref_blocks,
            ref_blocks,
            NEMOCHONK_PAGE_TOKENS,
            KvFormat::Fp8,
        )
        .expect("create reference LayerKVPool adapter");
        ref_adapter.begin_request(1).unwrap();
        ref_adapter
            .allocate_suffix_blocks_for(1, total_tokens as u32)
            .unwrap();
        let mut ref_gdp = NemoChonkRecurrentState::zeros(&cfg).unwrap();

        let mut ref_prefill_logits = None;
        let mut cursor = 0usize;
        while cursor < prompt.len() {
            let end = (cursor + chunk_tokens).min(prompt.len());
            ref_adapter
                .record_tokens_for(1, &prompt[cursor..end])
                .unwrap();
            let out = forward_prefill_paged(
                &weights,
                &prompt[cursor..end],
                None,
                1,
                cursor,
                &mut ref_adapter,
                &mut ref_gdp,
            )
            .unwrap();
            if end == prompt.len() {
                ref_prefill_logits = Some(eval_f32(&out.last_logits_f32));
            } else {
                let mut refs: Vec<&MxArray> = vec![&out.hidden_h_final];
                ref_gdp.collect_arrays_for_eval(&mut refs);
                MxArray::eval_arrays(&refs).unwrap();
            }
            cursor = end;
        }
        let ref_prefill_logits = ref_prefill_logits.unwrap();

        let mut ref_decode_logits = Vec::with_capacity(decode_steps);
        for (step, &tok) in decode_tokens.iter().enumerate() {
            let pos = prompt_len + step;
            ref_adapter.record_tokens_for(1, &[tok]).unwrap();
            let out = forward_decode_paged_batched(
                &weights,
                &[&[tok]],
                &[1],
                &[pos],
                &mut ref_adapter,
                &mut [&mut ref_gdp],
                false,
            )
            .unwrap();
            ref_decode_logits.push(eval_f32(&out.logits_f32));
        }

        // 2. All-hot `NemoChonkSsdKvPool` (64 hot slots/layer = 512 tokens > total_tokens).
        let hot_plan = build_ssd_plan_for_config(
            &cfg,
            NemoChonkSsdKvFormat::Fp8,
            NemoChonkSsdIndexFormat::Fp8,
            64,
            512,
            512,
        );
        let (hot_pre, hot_dec, hot_stats, _) = run_ssd_kv_decode(
            &weights,
            hot_plan,
            &prompt,
            &decode_tokens,
            chunk_tokens,
            false,
        );
        assert_eq!(
            hot_stats.evictions, 0,
            "{topo_name}: all-hot pool must have 0 evictions"
        );
        assert_eq!(
            hot_stats.ssd_reads, 0,
            "{topo_name}: all-hot pool must have 0 SSD reads"
        );
        let hot_pre_diff = max_abs_diff(&ref_prefill_logits, &hot_pre);
        assert!(
            hot_pre_diff < 5e-2,
            "{topo_name}: all-hot prefill diff too large: {hot_pre_diff}"
        );
        assert_eq!(
            argmax_idx(&ref_prefill_logits),
            argmax_idx(&hot_pre),
            "{topo_name}: all-hot prefill argmax mismatch"
        );
        for (s, (r, h)) in ref_decode_logits.iter().zip(hot_dec.iter()).enumerate() {
            let d = max_abs_diff(r, h);
            let cos = cosine_sim(r, h);
            assert!(
                d < 5e-2 && cos > 0.999,
                "{topo_name}: all-hot decode step {s} mismatch: diff={d} cos={cos}"
            );
            assert_eq!(
                argmax_idx(r),
                argmax_idx(h),
                "{topo_name}: all-hot decode step {s} argmax mismatch"
            );
        }

        // 3. Spilled `NemoChonkSsdKvPool` (`PREFETCH=0` exact mode, `hot_slots = 24` ->
        //    max_subtile_blocks = 8, forcing evictions, cold reads, and prefill sub-tiling!).
        let spilled_plan = build_ssd_plan_for_config(
            &cfg,
            NemoChonkSsdKvFormat::Fp8,
            NemoChonkSsdIndexFormat::Fp8,
            24,
            192,
            512,
        );
        let (exact_pre, exact_dec, exact_stats, _) = run_ssd_kv_decode(
            &weights,
            spilled_plan.clone(),
            &prompt,
            &decode_tokens,
            chunk_tokens,
            false,
        );
        assert!(
            exact_stats.evictions > 0,
            "{topo_name}: spilled exact mode must evict blocks (got 0)"
        );
        assert!(
            exact_stats.ssd_writes > 0,
            "{topo_name}: spilled exact mode must write to SSD (got 0)"
        );
        assert!(
            exact_stats.ssd_reads > 0,
            "{topo_name}: spilled exact mode must fault cold blocks from SSD (got 0)"
        );
        assert!(
            exact_stats.prefill_sub_tiles > 0,
            "{topo_name}: spilled exact mode must trigger prefill sub-tiling (got 0)"
        );
        assert_eq!(
            exact_stats.read_waves, 0,
            "{topo_name}: PREFETCH=0 must not issue ReadWaves"
        );

        let exact_pre_diff = max_abs_diff(&ref_prefill_logits, &exact_pre);
        let exact_pre_vs_hot = max_abs_diff(&hot_pre, &exact_pre);
        assert!(
            exact_pre_diff < 5e-2 && exact_pre_vs_hot < 2e-2,
            "{topo_name}: spilled exact prefill mismatch: vs_ref={exact_pre_diff} vs_hot={exact_pre_vs_hot}"
        );
        assert_eq!(
            argmax_idx(&ref_prefill_logits),
            argmax_idx(&exact_pre),
            "{topo_name}: spilled exact prefill argmax mismatch"
        );
        for (s, (r, e)) in ref_decode_logits.iter().zip(exact_dec.iter()).enumerate() {
            let d = max_abs_diff(r, e);
            let cos = cosine_sim(r, e);
            assert!(
                d < 5e-2 && cos > 0.999,
                "{topo_name}: spilled exact decode step {s} mismatch: diff={d} cos={cos}"
            );
            assert_eq!(
                argmax_idx(r),
                argmax_idx(e),
                "{topo_name}: spilled exact decode step {s} argmax mismatch"
            );
        }

        // 4. Spilled `NemoChonkSsdKvPool` (`PREFETCH=1` ReadWave + adaptive residency bonus).
        let (wave_pre, wave_dec, wave_stats, _max_bonus) = run_ssd_kv_decode(
            &weights,
            spilled_plan,
            &prompt,
            &decode_tokens,
            chunk_tokens,
            true,
        );
        assert!(
            wave_stats.evictions > 0,
            "{topo_name}: ReadWave mode must evict blocks"
        );
        assert!(
            wave_stats.read_waves > 0,
            "{topo_name}: ReadWave mode must dispatch background ReadWaves (got 0)"
        );
        assert_eq!(
            argmax_idx(&ref_prefill_logits),
            argmax_idx(&wave_pre),
            "{topo_name}: ReadWave prefill argmax mismatch"
        );
        let mut cos_sum = 0.0f64;
        for (s, (r, w)) in ref_decode_logits.iter().zip(wave_dec.iter()).enumerate() {
            assert!(
                w.iter().all(|v| v.is_finite()),
                "{topo_name}: ReadWave decode step {s} produced non-finite logits"
            );
            let cos = cosine_sim(r, w);
            cos_sum += cos;
            if s == 0 {
                // Step 0 runs exact mode before 1-step-ahead ReadWave kicks in on step >= 1.
                assert!(
                    cos > 0.999,
                    "{topo_name}: ReadWave step 0 (exact) mismatch: cos={cos}"
                );
                assert_eq!(
                    argmax_idx(r),
                    argmax_idx(w),
                    "{topo_name}: ReadWave step 0 argmax mismatch"
                );
            } else {
                // Steps >= 1 attend to resident-only `sel_res` while prefetching `sel_next`
                // for step t+1 (which also compounds into downstream GDP recurrent state
                // on uncorrelated random tokens); verify strong positive correlation vs ref.
                assert!(
                    cos > 0.50,
                    "{topo_name}: ReadWave decode step {s} diverged too far from ref: cos={cos}"
                );
            }
        }
        let mean_cos = cos_sum / (decode_steps as f64);
        assert!(
            mean_cos > 0.80,
            "{topo_name}: ReadWave mean decode cosine too low: {mean_cos}"
        );
    }
}

// ============================================================================
// Synthetic Checkpoint Helpers for Test 4 (Scheduler Lifecycle + MTP)
// ============================================================================

static SSD_TEST_DIR_COUNTER: AtomicU64 = AtomicU64::new(1);

struct TempDirGuard(PathBuf);

impl TempDirGuard {
    fn new(label: &str) -> Self {
        let seq = SSD_TEST_DIR_COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "nemochonk_ssd_kv_{label}_{}_{seq}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create temp dir");
        Self(dir)
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

const SYNTHETIC_VOCAB_SIZE: usize = 366;

fn build_synthetic_tekken_json() -> Vec<u8> {
    let mut vocab = Vec::new();
    for b in 0u8..=255u8 {
        let token_bytes = base64_simd::STANDARD.encode_to_string([b]);
        let token_str = if b < 0x80 {
            serde_json::Value::String((b as char).to_string())
        } else {
            serde_json::Value::Null
        };
        vocab.push(serde_json::json!({
            "rank": b as usize,
            "token_bytes": token_bytes,
            "token_str": token_str,
        }));
    }
    let extras: &[&[u8]] = &[
        b"he", b"ll", b"lo", b"hello", b"ab", b"cd", b"abcd", b"aa", b"aaaa", b"world",
    ];
    for (offset, bytes) in extras.iter().enumerate() {
        vocab.push(serde_json::json!({
            "rank": 256 + offset,
            "token_bytes": base64_simd::STANDARD.encode_to_string(*bytes),
            "token_str": std::str::from_utf8(bytes).ok(),
        }));
    }
    let special_tokens = serde_json::json!([
        {"rank": 0, "token_str": "<unk>", "is_control": true},
        {"rank": 1, "token_str": "<s>", "is_control": true},
        {"rank": 2, "token_str": "</s>", "is_control": true},
        {"rank": 3, "token_str": "[INST]", "is_control": true},
        {"rank": 4, "token_str": "[/INST]", "is_control": true},
        {"rank": 5, "token_str": "[AVAILABLE_TOOLS]", "is_control": true},
        {"rank": 6, "token_str": "[/AVAILABLE_TOOLS]", "is_control": true},
        {"rank": 7, "token_str": "[TOOL_RESULTS]", "is_control": true},
        {"rank": 8, "token_str": "[/TOOL_RESULTS]", "is_control": true},
        {"rank": 9, "token_str": "[TOOL_CALLS]", "is_control": true},
        {"rank": 10, "token_str": "[IMG]", "is_control": true},
        {"rank": 11, "token_str": "<pad>", "is_control": true},
        {"rank": 12, "token_str": "[IMG_BREAK]", "is_control": true},
        {"rank": 13, "token_str": "[IMG_END]", "is_control": true},
        {"rank": 17, "token_str": "[SYSTEM_PROMPT]", "is_control": true},
        {"rank": 18, "token_str": "[/SYSTEM_PROMPT]", "is_control": true},
        {"rank": 32, "token_str": "[ARGS]", "is_control": true},
        {"rank": 33, "token_str": "[CALL_ID]", "is_control": true},
        {"rank": 34, "token_str": "[THINK]", "is_control": false},
        {"rank": 35, "token_str": "[/THINK]", "is_control": false},
        {"rank": 36, "token_str": "[MODEL_SETTINGS]", "is_control": true},
        {"rank": 37, "token_str": "[/MODEL_SETTINGS]", "is_control": true},
    ]);
    let doc = serde_json::json!({
        "config": {
            "pattern": r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+",
            "num_vocab_tokens": SYNTHETIC_VOCAB_SIZE,
            "default_vocab_size": SYNTHETIC_VOCAB_SIZE,
            "default_num_special_tokens": 100,
            "version": "v15",
        },
        "vocab": vocab,
        "special_tokens": special_tokens,
    });
    serde_json::to_vec(&doc).expect("serialize tekken.json")
}

fn write_mtp_aligned_checkpoint(dir: &Path, seed: u64, topk: usize) {
    let mut cfg =
        make_ssd_test_config("M-M*EME*E", "off,off,off,full,off,off,off,shared,off", topk);
    cfg.vocab_size = SYNTHETIC_VOCAB_SIZE;
    cfg.finalize_and_validate().unwrap();

    let mut rng = Lcg::new(seed);
    let d = cfg.dim as i64;
    let v = cfg.vocab_size as i64;
    let s = cfg.num_residual_streams() as i64;
    let hd = cfg.head_dim as i64;
    let n_heads = cfg.n_heads as i64;
    let moe_cfg = cfg.moe.as_ref().unwrap();
    let dsa_cfg = cfg.dsa.as_ref().unwrap();
    let trunk_scale = 0.08f32;

    let mut tensors: HashMap<String, MxArray> = HashMap::new();

    // Cyclic 4-token subspace ('p'->'q'->'r'->'s'->'p') so MTP depth-3 accepts drafts
    // naturally while full GDP + Full/Shared DSA + MXFP4 MoE stay active on dims 8..64.
    let mut emb_vals = rng.vec_f32(cfg.vocab_size * cfg.dim, -0.25, 0.25);
    let mut lm_vals = rng.vec_f32(cfg.vocab_size * cfg.dim, -0.15, 0.15);
    let cycle_toks = [
        100 + b'p' as usize,
        100 + b'q' as usize,
        100 + b'r' as usize,
        100 + b's' as usize,
    ];
    for (k, &tok) in cycle_toks.iter().enumerate() {
        let next_tok = cycle_toks[(k + 1) % cycle_toks.len()];
        emb_vals[tok * cfg.dim + k] = 1.6;
        lm_vals[next_tok * cfg.dim + k] = 4.5;
    }
    // Also steer `[/INST]` (token 4) directly into `'p'` so Turn 1 never emits a
    // stripped control token before the cyclic ASCII stream (preserving exact token
    // prefix alignment for `SessionContinue` live warm migration!).
    emb_vals[4 * cfg.dim + 4] = 1.6;
    lm_vals[cycle_toks[0] * cfg.dim + 4] = 4.5;
    tensors.insert(
        "tok_embeddings.weight".into(),
        MxArray::from_float32(&emb_vals, &[v, d])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap(),
    );
    tensors.insert(
        "output.weight".into(),
        MxArray::from_float32(&lm_vals, &[v, d])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap(),
    );
    tensors.insert(
        "wide_residual_readout.read_logit".into(),
        MxArray::from_float32(&[4.0f32, -1.0, -1.0], &[s])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap(),
    );
    tensors.insert(
        "norm.weight".into(),
        MxArray::ones(&[d], Some(DType::BFloat16)).unwrap(),
    );

    let add_moe = |tensors: &mut HashMap<String, MxArray>,
                   rng: &mut Lcg,
                   prefix: &str,
                   wide: bool,
                   scale: f32| {
        let d_lat = moe_cfg.expert_latent_dim as i64;
        let i_exp = moe_cfg.expert_hidden_dim as i64;
        if wide {
            tensors.insert(
                format!("{prefix}.ffn_connection.reader.read_logit"),
                rng.bf16(&[s], 0.2),
            );
            tensors.insert(
                format!("{prefix}.ffn_connection.writer.write_logit"),
                rng.bf16(&[s], 0.2),
            );
            tensors.insert(
                format!("{prefix}.ffn_connection.writer.discount.retention_logit"),
                rng.bf16(&[s], 1.5),
            );
            tensors.insert(
                format!("{prefix}.shortcut_moe_reader.read_logit"),
                rng.bf16(&[s], 0.2),
            );
        }
        tensors.insert(
            format!("{prefix}.ffn_norm.weight"),
            MxArray::ones(&[d], Some(DType::BFloat16)).unwrap(),
        );
        tensors.insert(
            format!("{prefix}.shortcut_moe_pre_norm.weight"),
            MxArray::ones(&[d], Some(DType::BFloat16)).unwrap(),
        );
        tensors.insert(
            format!("{prefix}.gate.weight"),
            rng.bf16(&[moe_cfg.num_experts as i64, d], 0.1),
        );
        tensors.insert(
            format!("{prefix}.router_biases"),
            rng.f32(&[moe_cfg.num_experts as i64], -0.1, 0.1),
        );
        tensors.insert(
            format!("{prefix}.routed_expert_down_proj.weight"),
            rng.bf16(&[d_lat, d], 0.06),
        );
        tensors.insert(
            format!("{prefix}.routed_expert_norm.weight"),
            MxArray::ones(&[d_lat], Some(DType::BFloat16)).unwrap(),
        );
        tensors.insert(
            format!("{prefix}.routed_expert_up_proj.weight"),
            rng.bf16(&[d, d_lat], 0.06 * scale),
        );
        for e in 0..moe_cfg.num_experts {
            let w1_b: Vec<u8> = (0..(i_exp * (d_lat / 2)) as usize)
                .map(|_| (rng.next_u32() & 0xFF) as u8)
                .collect();
            let w1_s = vec![121u8; (i_exp * (d_lat / 32)) as usize];
            let w2_b: Vec<u8> = (0..(d_lat * (i_exp / 2)) as usize)
                .map(|_| (rng.next_u32() & 0xFF) as u8)
                .collect();
            let w2_s = vec![121u8; (d_lat * (i_exp / 32)) as usize];
            tensors.insert(
                format!("{prefix}.experts.{e}.w1.weight"),
                MxArray::from_uint8(&w1_b, &[i_exp, d_lat / 2]).unwrap(),
            );
            tensors.insert(
                format!("{prefix}.experts.{e}.w1.weight_scale"),
                MxArray::from_uint8(&w1_s, &[i_exp, d_lat / 32]).unwrap(),
            );
            tensors.insert(
                format!("{prefix}.experts.{e}.w2.weight"),
                MxArray::from_uint8(&w2_b, &[d_lat, i_exp / 2]).unwrap(),
            );
            tensors.insert(
                format!("{prefix}.experts.{e}.w2.weight_scale"),
                MxArray::from_uint8(&w2_s, &[d_lat, i_exp / 32]).unwrap(),
            );
        }
        tensors.insert(
            format!("{prefix}.shared_experts.w1.weight"),
            rng.bf16(&[i_exp, d], 0.08),
        );
        tensors.insert(
            format!("{prefix}.shared_experts.w2.weight"),
            rng.bf16(&[d, i_exp], 0.08 * scale),
        );
    };

    let add_dsa = |tensors: &mut HashMap<String, MxArray>,
                   rng: &mut Lcg,
                   prefix: &str,
                   has_indexer: bool,
                   scale: f32| {
        tensors.insert(
            format!("{prefix}.attention.wq.weight"),
            rng.bf16(&[n_heads * hd, d], 0.08),
        );
        tensors.insert(
            format!("{prefix}.attention.wk.weight"),
            rng.bf16(&[hd, d], 0.08),
        );
        tensors.insert(
            format!("{prefix}.attention.wv.weight"),
            rng.bf16(&[hd, d], 0.08),
        );
        tensors.insert(
            format!("{prefix}.attention.wo.weight"),
            rng.bf16(&[d, n_heads * hd], 0.04 * scale),
        );
        if has_indexer {
            let id = dsa_cfg.head_dim as i64;
            let ih = dsa_cfg.n_heads as i64;
            tensors.insert(
                format!("{prefix}.attention.indexer.q_input_norm.weight"),
                MxArray::ones(&[d], Some(DType::BFloat16)).unwrap(),
            );
            tensors.insert(
                format!("{prefix}.attention.indexer.q_input_norm.bias"),
                MxArray::zeros(&[d], Some(DType::BFloat16)).unwrap(),
            );
            tensors.insert(
                format!("{prefix}.attention.indexer.wq_b.weight"),
                rng.bf16(&[ih * id, d], 0.08),
            );
            tensors.insert(
                format!("{prefix}.attention.indexer.wk.weight"),
                rng.bf16(&[id, d], 0.05),
            );
            tensors.insert(
                format!("{prefix}.attention.indexer.weights_proj.weight"),
                rng.bf16(&[ih, d], 0.05),
            );
            tensors.insert(
                format!("{prefix}.attention.indexer.k_norm.weight"),
                MxArray::ones(&[id], Some(DType::BFloat16)).unwrap(),
            );
            tensors.insert(
                format!("{prefix}.attention.indexer.k_norm.bias"),
                MxArray::zeros(&[id], Some(DType::BFloat16)).unwrap(),
            );
        }
    };

    for &spec in &cfg.blocks {
        let mp = format!("layers.{}", spec.mixer_sublayer);
        tensors.insert(
            format!("{mp}.attention_connection.reader.read_logit"),
            rng.bf16(&[s], 0.2),
        );
        tensors.insert(
            format!("{mp}.attention_connection.writer.write_logit"),
            rng.bf16(&[s], 0.2),
        );
        tensors.insert(
            format!("{mp}.attention_connection.writer.discount.retention_logit"),
            rng.bf16(&[s], 1.5),
        );
        tensors.insert(
            format!("{mp}.attention_norm.weight"),
            MxArray::ones(&[d], Some(DType::BFloat16)).unwrap(),
        );
        match spec.mixer {
            MixerKind::Gdp => {
                let h = cfg.gdp.n_qk_heads as i64;
                let n_h = cfg.gdp.num_householder as i64;
                let dk = cfg.gdp.qk_head_dim as i64;
                let dv = cfg.gdp.v_head_dim as i64;
                tensors.insert(
                    format!("{mp}.attention.wq.weight"),
                    rng.bf16(&[h * dk, d], 0.05),
                );
                tensors.insert(
                    format!("{mp}.attention.wk.weight"),
                    rng.bf16(&[h * n_h * dk, d], 0.05),
                );
                tensors.insert(
                    format!("{mp}.attention.wv.weight"),
                    rng.bf16(&[h * n_h * dv, d], 0.05),
                );
                tensors.insert(
                    format!("{mp}.attention.wo_gate.weight"),
                    rng.bf16(&[h * dv, d], 0.05),
                );
                tensors.insert(
                    format!("{mp}.attention.w_decay.weight"),
                    rng.bf16(&[h, d], 0.05),
                );
                tensors.insert(
                    format!("{mp}.attention.w_beta.weight"),
                    rng.bf16(&[h * n_h, d], 0.05),
                );
                tensors.insert(
                    format!("{mp}.attention.q_conv1d.weight"),
                    rng.bf16(&[h * dk, 4], 0.1),
                );
                tensors.insert(
                    format!("{mp}.attention.k_conv1d.weight"),
                    rng.bf16(&[h * n_h * dk, 4], 0.1),
                );
                tensors.insert(
                    format!("{mp}.attention.v_conv1d.weight"),
                    rng.bf16(&[h * n_h * dv, 4], 0.1),
                );
                tensors.insert(format!("{mp}.attention.decay.A_log"), rng.bf16(&[h], 0.5));
                tensors.insert(format!("{mp}.attention.decay.dt_bias"), rng.bf16(&[h], 0.3));
                tensors.insert(
                    format!("{mp}.attention.o_norm.weight"),
                    MxArray::ones(&[h * dv], Some(DType::BFloat16)).unwrap(),
                );
                tensors.insert(
                    format!("{mp}.attention.wo.weight"),
                    rng.bf16(&[d, h * dv], 0.05 * trunk_scale),
                );
            }
            MixerKind::Dsa => {
                add_dsa(&mut tensors, &mut rng, &mp, spec.has_indexer(), trunk_scale);
            }
        }
        match spec.ffn {
            FfnKind::None => {}
            FfnKind::Dense => {
                let fp = format!("layers.{}", spec.ffn_sublayer.unwrap());
                tensors.insert(
                    format!("{fp}.ffn_connection.reader.read_logit"),
                    rng.bf16(&[s], 0.2),
                );
                tensors.insert(
                    format!("{fp}.ffn_connection.writer.write_logit"),
                    rng.bf16(&[s], 0.2),
                );
                tensors.insert(
                    format!("{fp}.ffn_connection.writer.discount.retention_logit"),
                    rng.bf16(&[s], 1.5),
                );
                tensors.insert(
                    format!("{fp}.ffn_norm.weight"),
                    MxArray::ones(&[d], Some(DType::BFloat16)).unwrap(),
                );
                tensors.insert(
                    format!("{fp}.ffn.ffn.w1.weight"),
                    rng.bf16(&[cfg.hidden_dim as i64, d], 0.08),
                );
                tensors.insert(
                    format!("{fp}.ffn.ffn.w2.weight"),
                    rng.bf16(&[d, cfg.hidden_dim as i64], 0.08 * trunk_scale),
                );
            }
            FfnKind::Moe => add_moe(&mut tensors, &mut rng, &mp, true, trunk_scale),
        }
    }

    // MTP drafter aligned to the cyclic token subspace so drafts are accepted.
    tensors.insert(
        "mtp_norm_e.weight".into(),
        MxArray::ones(&[d], Some(DType::BFloat16)).unwrap(),
    );
    tensors.insert(
        "mtp_norm_h.weight".into(),
        MxArray::ones(&[d], Some(DType::BFloat16)).unwrap(),
    );
    let mut lin = vec![0.0f32; cfg.dim * 2 * cfg.dim];
    for i in 0..cfg.dim {
        lin[i * (2 * cfg.dim) + i] = 1.0;
        lin[i * (2 * cfg.dim) + cfg.dim + i] = 0.05;
    }
    tensors.insert(
        "mtp_linear.weight".into(),
        MxArray::from_float32(&lin, &[d, 2 * d])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap(),
    );
    tensors.insert(
        "mtp_norm.weight".into(),
        MxArray::ones(&[d], Some(DType::BFloat16)).unwrap(),
    );
    tensors.insert(
        "mtp_layers.0.attention_norm.weight".into(),
        MxArray::ones(&[d], Some(DType::BFloat16)).unwrap(),
    );
    add_dsa(&mut tensors, &mut rng, "mtp_layers.0", true, 0.02);
    add_moe(&mut tensors, &mut rng, "mtp_layers.0", false, 0.02);

    std::fs::write(
        dir.join("params.json"),
        serde_json::to_vec_pretty(&cfg).unwrap(),
    )
    .expect("write params.json");
    std::fs::write(dir.join("tekken.json"), build_synthetic_tekken_json())
        .expect("write tekken.json");
    save_safetensors(dir.join("model.safetensors"), &mut tensors, None)
        .expect("write model.safetensors");
}

fn msg(role: &str, content: &str) -> ChatMessage {
    ChatMessage {
        role: role.to_string(),
        content: content.to_string(),
        tool_calls: None,
        tool_call_id: None,
        is_error: None,
        reasoning_content: None,
        thinking_enabled: None,
        images: None,
        audio: None,
    }
}

fn drive_chat_cmd_result(
    state: &mut HybridSchedulerState<NemoChonkInner>,
    tx: &tokio::sync::mpsc::UnboundedSender<ModelCommand>,
    rx: &mut tokio::sync::mpsc::UnboundedReceiver<ModelCommand>,
    cmd: ChatCmd,
    mut reply_rx: tokio::sync::oneshot::Receiver<napi::Result<ChatResult>>,
) -> napi::Result<ChatResult> {
    tx.send(ModelCommand::from_chat(cmd)).unwrap();
    loop {
        assert!(
            matches!(state.drive(rx), LoopControl::Continue),
            "scheduler exited unexpectedly while driving turn"
        );
        if let Ok(res) = reply_rx.try_recv() {
            return res;
        }
    }
}

fn drive_chat_cmd(
    state: &mut HybridSchedulerState<NemoChonkInner>,
    tx: &tokio::sync::mpsc::UnboundedSender<ModelCommand>,
    rx: &mut tokio::sync::mpsc::UnboundedReceiver<ModelCommand>,
    cmd: ChatCmd,
    reply_rx: tokio::sync::oneshot::Receiver<napi::Result<ChatResult>>,
) -> ChatResult {
    drive_chat_cmd_result(state, tx, rx, cmd, reply_rx).expect("chat turn succeeded")
}

fn drive_reset_cmd(
    state: &mut HybridSchedulerState<NemoChonkInner>,
    tx: &tokio::sync::mpsc::UnboundedSender<ModelCommand>,
    rx: &mut tokio::sync::mpsc::UnboundedReceiver<ModelCommand>,
) {
    let (reply_tx, mut reply_rx) = tokio::sync::oneshot::channel::<napi::Result<()>>();
    tx.send(ModelCommand::from_chat(ChatCmd::ResetCaches {
        reply: reply_tx,
    }))
    .unwrap();
    loop {
        assert!(
            matches!(state.drive(rx), LoopControl::Continue),
            "scheduler exited unexpectedly during reset_caches"
        );
        if let Ok(res) = reply_rx.try_recv() {
            res.expect("reset_caches succeeded");
            return;
        }
    }
}

// ============================================================================
// Test 4: HybridSchedulerState Migration, MTP Downgrade, Restore & VMM Reclaim
// ============================================================================

#[test]
fn nemochonk_ssd_kv_scheduler_migration_mtp_downgrade_and_restore_lifecycle() {
    if !NemoChonkSsdKvPlanes::is_supported() {
        eprintln!(
            "skipping nemochonk_ssd_kv_scheduler_migration_mtp_downgrade_and_restore_lifecycle: CUDA unavailable"
        );
        return;
    }

    let ckpt = TempDirGuard::new("sched_lifecycle");
    write_mtp_aligned_checkpoint(&ckpt.0, 44_004, 16);

    let opts = NemoChonkLoadOptions {
        cache_disk: Some("0".to_string()),
        persist_paged_cache: Some(false),
        ..Default::default()
    };
    let mut inner =
        NemoChonkInner::load_from_dir(&ckpt.0, Some(&opts)).expect("load NemoChonkInner");
    assert!(
        inner.has_paged_adapter_for_test(),
        "initial load must have in-VRAM LayerKVPool"
    );
    assert!(
        !inner.has_ssd_kv_for_test(),
        "initial load must not allocate SsdKvPool eagerly"
    );

    // Install a tight SSD-KV plan (`physical_window = 128`, `virtual_window = 640`,
    // `hot_slots_per_layer = 24` -> 192 hot tokens) so short turns stay on the
    // scheduled MTP lane while long turns trigger live migration + SSD spill!
    let ssd_kv_fmt = match inner.kv_format_for_test() {
        KvFormat::Fp8 => NemoChonkSsdKvFormat::Fp8,
        KvFormat::Int8 => NemoChonkSsdKvFormat::Int8,
        _ => NemoChonkSsdKvFormat::Bf16,
    };
    let ssd_idx_fmt = if inner
        .config_for_test()
        .dsa
        .as_ref()
        .is_some_and(|d| d.fp8_indexer)
    {
        NemoChonkSsdIndexFormat::Fp8
    } else {
        NemoChonkSsdIndexFormat::Bf16
    };
    let plan = build_ssd_plan_for_config(
        inner.config_for_test(),
        ssd_kv_fmt,
        ssd_idx_fmt,
        24,
        128,
        640,
    );
    inner.install_ssd_kv_plan_for_test(plan, 128, 640);

    let mut state = HybridSchedulerState::new(inner).expect("build HybridSchedulerState");
    let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel::<ModelCommand>();

    let mk_cfg = |max_new: i32, owner: &str| ChatConfig {
        temperature: Some(0.0),
        max_new_tokens: Some(max_new),
        enable_mtp: Some(true),
        mtp_depth: Some(3),
        reuse_cache: Some(true),
        cache_owner_id: Some(owner.to_string()),
        report_performance: Some(true),
        include_reasoning: Some(true),
        ..Default::default()
    };

    // ------------------------------------------------------------------------
    // Step 1: Short turn (<= physical_window_tokens = 128) runs on scheduled
    //         lane with active MTP cycles and in-VRAM LayerKVPool.
    // ------------------------------------------------------------------------
    let (r1_tx, r1_rx) = tokio::sync::oneshot::channel::<napi::Result<ChatResult>>();
    let res1 = drive_chat_cmd(
        &mut state,
        &tx,
        &mut rx,
        ChatCmd::SessionStart {
            messages: vec![msg("user", "hello p q r s test")],
            config: mk_cfg(24, "sess_a"),
            reply: r1_tx,
            cancelled: Arc::new(AtomicBool::new(false)),
        },
        r1_rx,
    );
    assert!(
        res1.prompt_tokens + res1.num_tokens <= 128,
        "Turn 1 must stay within physical_window_tokens=128"
    );
    let perf1 = res1.performance.as_ref().expect("Turn 1 perf metrics");
    assert!(
        perf1.mtp_cycles.unwrap_or(0) > 0,
        "Turn 1 (short) must run scheduled MTP (mtp_cycles={:?})",
        perf1.mtp_cycles
    );
    assert!(
        perf1.mtp_mean_accepted_tokens.unwrap_or(0.0) > 0.0,
        "Turn 1 (short) must accept MTP drafts (mean={:?})",
        perf1.mtp_mean_accepted_tokens
    );
    assert!(
        state.inner.has_paged_adapter_for_test(),
        "Turn 1 must keep LayerKVPool active"
    );
    assert!(
        !state.inner.has_ssd_kv_for_test(),
        "Turn 1 must not activate SsdKvPool"
    );

    // ------------------------------------------------------------------------
    // Step 2: Long continuation (> physical_window_tokens = 128) on the SAME
    //         owner routes via exclusive barrier, live-migrates Turn 1's warm
    //         prefix into NemoChonkSsdKvPool, downgrades MTP cleanly to AR
    //         (`mtp_cycles == None`), and spills to SSD.
    // ------------------------------------------------------------------------
    let mut long_msgs = vec![msg("user", "hello p q r s test")];
    long_msgs.push(msg("assistant", &res1.text));
    // Build a ~220-token follow-up (> physical_window=128 AND > 192 hot tokens).
    let long_filler = "p q r s ".repeat(60);
    long_msgs.push(msg("user", &long_filler));

    let (r2_tx, r2_rx) = tokio::sync::oneshot::channel::<napi::Result<ChatResult>>();
    let res2 = drive_chat_cmd(
        &mut state,
        &tx,
        &mut rx,
        ChatCmd::SessionContinue {
            messages: long_msgs,
            config: mk_cfg(16, "sess_a"),
            reply: r2_tx,
            cancelled: Arc::new(AtomicBool::new(false)),
        },
        r2_rx,
    );
    assert!(
        res2.prompt_tokens > 128,
        "Turn 2 prompt must exceed physical_window_tokens=128 (got {})",
        res2.prompt_tokens
    );
    assert!(
        res2.num_tokens > 0,
        "Turn 2 must generate tokens on SSD-KV AR path"
    );
    assert!(
        res2.cached_tokens > 0,
        "Turn 2 continuing sess_a should live-migrate warm prefix from LayerKVPool (cached_tokens={})",
        res2.cached_tokens
    );
    let perf2 = res2.performance.as_ref().expect("Turn 2 perf metrics");
    assert!(
        perf2.mtp_cycles.is_none(),
        "Turn 2 on SsdKvPool must downgrade MTP cleanly (expected None, got {:?})",
        perf2.mtp_cycles
    );
    assert!(
        state.inner.has_ssd_kv_for_test(),
        "Turn 2 must leave SsdKvPool active"
    );
    assert!(
        !state.inner.has_paged_adapter_for_test(),
        "Turn 2 must release LayerKVPool to avoid double-VRAM peak"
    );
    let ssd_stats2 = state
        .inner
        .ssd_kv_stats_for_test()
        .expect("Turn 2 SSD-KV stats");
    assert!(
        ssd_stats2.evictions > 0,
        "Turn 2 (> 192 hot tokens) must trigger SSD evictions"
    );

    // ------------------------------------------------------------------------
    // Step 3: Follow-up short turn deactivates SsdKvPool, restores LayerKVPool,
    //         and resumes MTP; subsequent short turn runs on the scheduled lane
    //         with active scheduled MTP!
    // ------------------------------------------------------------------------
    let (r3_tx, r3_rx) = tokio::sync::oneshot::channel::<napi::Result<ChatResult>>();
    let res3 = drive_chat_cmd(
        &mut state,
        &tx,
        &mut rx,
        ChatCmd::SessionStart {
            messages: vec![msg("user", "hello p q r s again")],
            config: mk_cfg(24, "sess_b"),
            reply: r3_tx,
            cancelled: Arc::new(AtomicBool::new(false)),
        },
        r3_rx,
    );
    assert!(
        !state.inner.has_ssd_kv_for_test(),
        "Follow-up short turn must deactivate SsdKvPool"
    );
    assert!(
        state.inner.has_paged_adapter_for_test(),
        "Follow-up short turn must restore LayerKVPool"
    );
    let perf3 = res3.performance.as_ref().expect("Turn 3 perf metrics");
    assert!(
        perf3.mtp_cycles.unwrap_or(0) > 0,
        "Turn 3 after LayerKVPool restore must resume MTP (got {:?})",
        perf3.mtp_cycles
    );

    // Turn 4 runs back on the normal scheduled lane (`has_active_ssd_kv() == false`)!
    let (r4_tx, r4_rx) = tokio::sync::oneshot::channel::<napi::Result<ChatResult>>();
    let res4 = drive_chat_cmd(
        &mut state,
        &tx,
        &mut rx,
        ChatCmd::SessionStart {
            messages: vec![msg("user", "hello p q r s scheduled")],
            config: mk_cfg(24, "sess_c"),
            reply: r4_tx,
            cancelled: Arc::new(AtomicBool::new(false)),
        },
        r4_rx,
    );
    let perf4 = res4.performance.as_ref().expect("Turn 4 perf metrics");
    assert!(
        perf4.mtp_cycles.unwrap_or(0) > 0,
        "Turn 4 must run scheduled MTP after restore (got {:?})",
        perf4.mtp_cycles
    );
    assert!(
        !state.inner.has_ssd_kv_for_test() && state.inner.has_paged_adapter_for_test(),
        "Turn 4 must stay on LayerKVPool"
    );

    // ------------------------------------------------------------------------
    // Step 4: `reset_caches(Command)` reclaims VMM tail extents + resets cleanly.
    // ------------------------------------------------------------------------
    let is_vmm = state.inner.paged_pool_is_zero_copy_vmm_for_test();
    let grew = if is_vmm {
        state.inner.force_grow_pool_for_test(64)
    } else {
        false
    };
    let bytes_before_reset = state.inner.paged_pool_allocated_bytes_for_test();
    let blocks_before_reset = state.inner.paged_pool_num_blocks_for_test();

    drive_reset_cmd(&mut state, &tx, &mut rx);

    assert!(
        !state.inner.has_ssd_kv_for_test(),
        "reset_caches must leave SsdKvPool inactive"
    );
    assert!(
        state.inner.has_paged_adapter_for_test(),
        "reset_caches must keep restored LayerKVPool healthy"
    );
    if is_vmm && grew {
        let bytes_after = state
            .inner
            .paged_pool_allocated_bytes_for_test()
            .expect("allocated bytes after reset");
        let blocks_after = state
            .inner
            .paged_pool_num_blocks_for_test()
            .expect("num_blocks after reset");
        assert!(
            bytes_after < bytes_before_reset.unwrap(),
            "reset_caches(Command) must reclaim VMM tail extents: after={bytes_after} >= before={:?}",
            bytes_before_reset
        );
        assert!(
            blocks_after < blocks_before_reset.unwrap(),
            "reset_caches(Command) must shrink VMM block count: after={blocks_after} >= before={:?}",
            blocks_before_reset
        );
    }

    // Confirm a post-reset turn still succeeds cleanly on scheduled MTP.
    let (r5_tx, r5_rx) = tokio::sync::oneshot::channel::<napi::Result<ChatResult>>();
    let res5 = drive_chat_cmd(
        &mut state,
        &tx,
        &mut rx,
        ChatCmd::SessionStart {
            messages: vec![msg("user", "hello p q r s post reset")],
            config: mk_cfg(16, "sess_d"),
            reply: r5_tx,
            cancelled: Arc::new(AtomicBool::new(false)),
        },
        r5_rx,
    );
    assert_eq!(res5.cached_tokens, 0, "post-reset turn must start cold");
    assert!(
        res5.performance
            .as_ref()
            .and_then(|p| p.mtp_cycles)
            .unwrap_or(0)
            > 0,
        "post-reset turn must still run scheduled MTP"
    );
}

// ============================================================================
// Test 5: Cache-Salt Isolation on RAM->SSD Migration, Reset Without Adapter,
//         and Multimodal Physical-Window Admission Budget
// ============================================================================

#[test]
fn nemochonk_ssd_kv_salt_isolation_reset_without_adapter_and_multimodal_budget() {
    if !NemoChonkSsdKvPlanes::is_supported() {
        eprintln!(
            "skipping nemochonk_ssd_kv_salt_isolation_reset_without_adapter_and_multimodal_budget: CUDA unavailable"
        );
        return;
    }

    let ckpt = TempDirGuard::new("ssd_kv_regressions");
    write_mtp_aligned_checkpoint(&ckpt.0, 55_005, 16);

    let opts = NemoChonkLoadOptions {
        cache_disk: Some("0".to_string()),
        persist_paged_cache: Some(false),
        ..Default::default()
    };
    let mut inner =
        NemoChonkInner::load_from_dir(&ckpt.0, Some(&opts)).expect("load NemoChonkInner");

    let ssd_kv_fmt = match inner.kv_format_for_test() {
        KvFormat::Fp8 => NemoChonkSsdKvFormat::Fp8,
        KvFormat::Int8 => NemoChonkSsdKvFormat::Int8,
        _ => NemoChonkSsdKvFormat::Bf16,
    };
    let ssd_idx_fmt = if inner
        .config_for_test()
        .dsa
        .as_ref()
        .is_some_and(|d| d.fp8_indexer)
    {
        NemoChonkSsdIndexFormat::Fp8
    } else {
        NemoChonkSsdIndexFormat::Bf16
    };
    let plan = build_ssd_plan_for_config(
        inner.config_for_test(),
        ssd_kv_fmt,
        ssd_idx_fmt,
        24,
        128,
        640,
    );
    inner.install_ssd_kv_plan_for_test(plan, 128, 640);

    let mut state = HybridSchedulerState::new(inner).expect("build HybridSchedulerState");
    let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel::<ModelCommand>();

    let mk_cfg = |max_new: i32, owner: &str, salt: &str| ChatConfig {
        temperature: Some(0.0),
        max_new_tokens: Some(max_new),
        enable_mtp: Some(true),
        mtp_depth: Some(3),
        reuse_cache: Some(true),
        cache_owner_id: Some(owner.to_string()),
        cache_salt: Some(salt.to_string()),
        report_performance: Some(true),
        include_reasoning: Some(true),
        ..Default::default()
    };

    // ------------------------------------------------------------------------
    // 1. Cache-salt change during RAM-to-SSD migration MUST force cold prefill
    //    (`cached_tokens == 0`) instead of reusing the prior salt's live KV!
    // ------------------------------------------------------------------------
    let (r1_tx, r1_rx) = tokio::sync::oneshot::channel::<napi::Result<ChatResult>>();
    let res1 = drive_chat_cmd(
        &mut state,
        &tx,
        &mut rx,
        ChatCmd::SessionStart {
            messages: vec![msg("user", "hello p q r s test")],
            config: mk_cfg(16, "sess_salt", "domain-alpha"),
            reply: r1_tx,
            cancelled: Arc::new(AtomicBool::new(false)),
        },
        r1_rx,
    );
    assert!(
        state.inner.has_paged_adapter_for_test() && !state.inner.has_ssd_kv_for_test(),
        "Turn 1 must stay on LayerKVPool"
    );

    let mut long_msgs = vec![msg("user", "hello p q r s test")];
    long_msgs.push(msg("assistant", &res1.text));
    long_msgs.push(msg("user", &"p q r s ".repeat(60)));

    let (r2_tx, r2_rx) = tokio::sync::oneshot::channel::<napi::Result<ChatResult>>();
    let res2 = drive_chat_cmd(
        &mut state,
        &tx,
        &mut rx,
        ChatCmd::SessionContinue {
            messages: long_msgs,
            config: mk_cfg(12, "sess_salt", "domain-beta"),
            reply: r2_tx,
            cancelled: Arc::new(AtomicBool::new(false)),
        },
        r2_rx,
    );
    assert!(
        res2.prompt_tokens > 128,
        "Turn 2 prompt must exceed physical_window_tokens=128 (got {})",
        res2.prompt_tokens
    );
    assert_eq!(
        res2.cached_tokens, 0,
        "cache_salt change during RAM-to-SSD migration must force cold prefill (got cached_tokens={})",
        res2.cached_tokens
    );
    assert!(
        state.inner.has_ssd_kv_for_test() && !state.inner.has_paged_adapter_for_test(),
        "Turn 2 must activate SsdKvPool and release LayerKVPool"
    );

    // ------------------------------------------------------------------------
    // 2. `reset_caches(ResetScope::Command)` works cleanly while
    //    `paged_adapter.is_none()` (active `SsdKvPool`) and restores paged pool.
    // ------------------------------------------------------------------------
    assert!(
        !state.inner.has_paged_adapter_for_test(),
        "precondition: paged_adapter must be None before reset_caches"
    );
    drive_reset_cmd(&mut state, &tx, &mut rx);
    assert!(
        !state.inner.has_ssd_kv_for_test() && state.inner.has_paged_adapter_for_test(),
        "reset_caches(Command) with paged_adapter=None must deactivate SsdKvPool and restore LayerKVPool"
    );

    // ------------------------------------------------------------------------
    // 3. Multimodal admission check uses `physical_window_tokens` (128), NOT
    //    `effective_window_tokens` (640), when `ssd_kv_plan` extends effective window.
    // ------------------------------------------------------------------------
    let tok = ChatBackend::tokenizer(&state.inner).expect("tokenizer");
    let mm_cfg = mk_cfg(8, "sess_mm", "domain-mm");
    let mm_params = extract_chat_params(&mm_cfg);
    let thinking = state.inner.thinking_setup(&mm_cfg);
    let over_physical_tokens = vec![100u32; 160]; // 128 < 160 < 640
    let wt_args = WholeTurnArgs {
        tokens: &over_physical_tokens,
        tokenizer: &tok,
        eos_id: state.inner.eos_id(),
        config: &mm_cfg,
        params: &mm_params,
        thinking,
        plan: TurnPlan {
            is_delta: false,
            input_media: MediaCapabilities::IMAGES,
            context_media: MediaCapabilities::IMAGES,
            use_paged_attention: false,
            decoder: DecoderPlan::Autoregressive,
        },
        sink: None,
        cancelled: None,
        media: MediaInputs {
            images: &[],
            audio: &[],
        },
    };
    let err = ChatBackend::run_multimodal_turn_owned(&mut state.inner, wt_args, Vec::new())
        .err()
        .expect("multimodal prompt > physical_window_tokens must be rejected");
    assert!(
        err.reason.starts_with("context_length_exceeded:") && err.reason.contains("128"),
        "expected context_length_exceeded against physical_window_tokens=128, got: {}",
        err.reason
    );
}

// ============================================================================
// Test 6: Swap-Backing Preflight Failure Preserves Paged Pool & Parked Peers
// ============================================================================

#[test]
fn nemochonk_ssd_kv_preflight_failure_preserves_paged_pool_and_parked_peers() {
    if !NemoChonkSsdKvPlanes::is_supported() {
        eprintln!(
            "skipping nemochonk_ssd_kv_preflight_failure_preserves_paged_pool_and_parked_peers: CUDA unavailable"
        );
        return;
    }

    let ckpt = TempDirGuard::new("ssd_kv_preflight_fail");
    write_mtp_aligned_checkpoint(&ckpt.0, 66_006, 16);

    let opts = NemoChonkLoadOptions {
        cache_disk: Some("0".to_string()),
        persist_paged_cache: Some(false),
        ..Default::default()
    };
    let mut inner =
        NemoChonkInner::load_from_dir(&ckpt.0, Some(&opts)).expect("load NemoChonkInner");

    let ssd_kv_fmt = match inner.kv_format_for_test() {
        KvFormat::Fp8 => NemoChonkSsdKvFormat::Fp8,
        KvFormat::Int8 => NemoChonkSsdKvFormat::Int8,
        _ => NemoChonkSsdKvFormat::Bf16,
    };
    let ssd_idx_fmt = if inner
        .config_for_test()
        .dsa
        .as_ref()
        .is_some_and(|d| d.fp8_indexer)
    {
        NemoChonkSsdIndexFormat::Fp8
    } else {
        NemoChonkSsdIndexFormat::Bf16
    };
    let plan = build_ssd_plan_for_config(
        inner.config_for_test(),
        ssd_kv_fmt,
        ssd_idx_fmt,
        24,
        128,
        640,
    );
    inner.install_ssd_kv_plan_for_test(plan.clone(), 128, 640);

    let mut state = HybridSchedulerState::new(inner).expect("build HybridSchedulerState");
    let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel::<ModelCommand>();

    let mk_cfg = |max_new: i32, owner: &str| ChatConfig {
        temperature: Some(0.0),
        max_new_tokens: Some(max_new),
        enable_mtp: Some(true),
        mtp_depth: Some(3),
        reuse_cache: Some(true),
        cache_owner_id: Some(owner.to_string()),
        report_performance: Some(true),
        include_reasoning: Some(true),
        ..Default::default()
    };

    // 1. Warm up Peer A on the scheduled paged `LayerKVPool` lane.
    let (r1_tx, r1_rx) = tokio::sync::oneshot::channel::<napi::Result<ChatResult>>();
    let res_a1 = drive_chat_cmd(
        &mut state,
        &tx,
        &mut rx,
        ChatCmd::SessionStart {
            messages: vec![msg("user", "hello p q r s parked peer alpha")],
            config: mk_cfg(16, "peer_a"),
            reply: r1_tx,
            cancelled: Arc::new(AtomicBool::new(false)),
        },
        r1_rx,
    );
    assert!(
        state.inner.has_paged_adapter_for_test() && !state.inner.has_ssd_kv_for_test(),
        "Peer A must stay on LayerKVPool"
    );

    // 2. Point the swap directory to an existing regular file so
    //    `NemoChonkSsdKvPreflight::prepare` fails before any pool teardown.
    let bad_dir_blocker = ckpt.0.join("not_a_swap_dir.file");
    std::fs::write(&bad_dir_blocker, b"unwritable_dir_blocker").unwrap();
    {
        let _swap_dir_guard = NemoChonkSwapDirOverrideGuard::new(bad_dir_blocker.clone());

        assert!(
            NemoChonkSsdKvPreflight::prepare(plan).is_err(),
            "NemoChonkSsdKvPreflight::prepare must reject a file path as swap directory"
        );

        // Peer B tries a long turn (> physical_window=128) -> routes to SSD-KV
        // barrier -> preflight fails -> `paged_adapter` and Peer A MUST survive intact!
        let (r2_tx, r2_rx) = tokio::sync::oneshot::channel::<napi::Result<ChatResult>>();
        let long_err = drive_chat_cmd_result(
            &mut state,
            &tx,
            &mut rx,
            ChatCmd::SessionStart {
                messages: vec![msg("user", &"p q r s ".repeat(60))],
                config: mk_cfg(16, "peer_b"),
                reply: r2_tx,
                cancelled: Arc::new(AtomicBool::new(false)),
            },
            r2_rx,
        )
        .expect_err("long SSD-KV turn must fail when swap directory is unwritable");
        assert!(
            long_err.reason.contains("SwapFile::create"),
            "expected SwapFile::create preflight error, got: {}",
            long_err.reason
        );
    }

    assert!(
        state.inner.has_paged_adapter_for_test(),
        "failed SSD-KV preflight must leave paged_adapter 100% intact"
    );
    assert!(
        !state.inner.has_ssd_kv_for_test(),
        "failed SSD-KV preflight must not install SsdKvPool"
    );

    // 3. Peer A continues warmly on the intact `LayerKVPool` with cached prefix & MTP!
    let mut peer_a_cont = vec![msg("user", "hello p q r s parked peer alpha")];
    peer_a_cont.push(msg("assistant", &res_a1.text));
    peer_a_cont.push(msg("user", "p q r s follow up"));

    let (r3_tx, r3_rx) = tokio::sync::oneshot::channel::<napi::Result<ChatResult>>();
    let res_a2 = drive_chat_cmd(
        &mut state,
        &tx,
        &mut rx,
        ChatCmd::SessionContinue {
            messages: peer_a_cont,
            config: mk_cfg(16, "peer_a"),
            reply: r3_tx,
            cancelled: Arc::new(AtomicBool::new(false)),
        },
        r3_rx,
    );
    assert!(
        res_a2.cached_tokens > 0,
        "Peer A's parked prefix must remain warm after Peer B's preflight failure (got cached_tokens={})",
        res_a2.cached_tokens
    );
    assert!(
        res_a2
            .performance
            .as_ref()
            .and_then(|p| p.mtp_cycles)
            .unwrap_or(0)
            > 0,
        "Peer A must continue running scheduled MTP on intact LayerKVPool"
    );

    // 4. Same-owner (`peer_a`) warm continuation crossing `physical_window=128`
    //    fails SSD preflight under the unwritable swap dir, MUST preserve Peer A's
    //    warm paged session intact (not abort/destroy its history), and a retry
    //    once the swap dir is valid must warmly migrate Peer A (`cached_tokens > 0`)!
    let make_peer_a_long_cont = || {
        vec![
            msg("user", "hello p q r s parked peer alpha"),
            msg("assistant", &res_a1.text),
            msg("user", "p q r s follow up"),
            msg("assistant", &res_a2.text),
            msg("user", &"p q r s ".repeat(60)),
        ]
    };
    {
        let _swap_dir_guard = NemoChonkSwapDirOverrideGuard::new(bad_dir_blocker.clone());
        let (r4_tx, r4_rx) = tokio::sync::oneshot::channel::<napi::Result<ChatResult>>();
        let same_owner_err = drive_chat_cmd_result(
            &mut state,
            &tx,
            &mut rx,
            ChatCmd::SessionContinue {
                messages: make_peer_a_long_cont(),
                config: mk_cfg(16, "peer_a"),
                reply: r4_tx,
                cancelled: Arc::new(AtomicBool::new(false)),
            },
            r4_rx,
        )
        .expect_err(
            "same-owner continuation crossing SSD threshold must fail under unwritable swap dir",
        );
        assert!(
            same_owner_err.reason.contains("SwapFile::create"),
            "expected SwapFile::create preflight error, got: {}",
            same_owner_err.reason
        );
    }
    assert!(
        state.inner.has_paged_adapter_for_test() && !state.inner.has_ssd_kv_for_test(),
        "same-owner preflight failure must leave LayerKVPool intact"
    );
    let (r5_tx, r5_rx) = tokio::sync::oneshot::channel::<napi::Result<ChatResult>>();
    let res_a3 = drive_chat_cmd(
        &mut state,
        &tx,
        &mut rx,
        ChatCmd::SessionContinue {
            messages: make_peer_a_long_cont(),
            config: mk_cfg(16, "peer_a"),
            reply: r5_tx,
            cancelled: Arc::new(AtomicBool::new(false)),
        },
        r5_rx,
    );
    assert!(
        res_a3.cached_tokens > 0,
        "retrying Peer A after preflight failure must warmly migrate its preserved session (got cached_tokens={})",
        res_a3.cached_tokens
    );
    assert!(
        state.inner.has_ssd_kv_for_test() && !state.inner.has_paged_adapter_for_test(),
        "retried long continuation must now activate SsdKvPool"
    );
}

// ============================================================================
// Test 7: Omitted `max_new_tokens` Stays on Paged LayerKVPool + MTP Across
//         Scheduled AND Whole-Turn (`session.rs` -> `run_paged_turn`) Routes
// ============================================================================

#[test]
fn nemochonk_ssd_kv_omitted_max_new_tokens_stays_on_paged_lane() {
    if !NemoChonkSsdKvPlanes::is_supported() {
        eprintln!(
            "skipping nemochonk_ssd_kv_omitted_max_new_tokens_stays_on_paged_lane: CUDA unavailable"
        );
        return;
    }

    let ckpt = TempDirGuard::new("ssd_kv_omitted_budget");
    write_mtp_aligned_checkpoint(&ckpt.0, 77_007, 16);

    let opts = NemoChonkLoadOptions {
        cache_disk: Some("0".to_string()),
        persist_paged_cache: Some(false),
        ..Default::default()
    };
    let mut inner =
        NemoChonkInner::load_from_dir(&ckpt.0, Some(&opts)).expect("load NemoChonkInner");

    let ssd_kv_fmt = match inner.kv_format_for_test() {
        KvFormat::Fp8 => NemoChonkSsdKvFormat::Fp8,
        KvFormat::Int8 => NemoChonkSsdKvFormat::Int8,
        _ => NemoChonkSsdKvFormat::Bf16,
    };
    let ssd_idx_fmt = if inner
        .config_for_test()
        .dsa
        .as_ref()
        .is_some_and(|d| d.fp8_indexer)
    {
        NemoChonkSsdIndexFormat::Fp8
    } else {
        NemoChonkSsdIndexFormat::Bf16
    };
    let plan = build_ssd_plan_for_config(
        inner.config_for_test(),
        ssd_kv_fmt,
        ssd_idx_fmt,
        24,
        128,
        640,
    );
    inner.install_ssd_kv_plan_for_test(plan, 128, 640);

    let mut state = HybridSchedulerState::new(inner).expect("build HybridSchedulerState");
    let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel::<ModelCommand>();

    // Prompt of ~91 tokens: close to `physical_window_tokens = 128` so
    // `prompt_tokens + 1 <= 128` while `prompt_tokens + default_cap (512) > 128`.
    let near_window_prompt = "p q r s ".repeat(11);

    // 1. Scheduled route with omitted `max_new_tokens: None`.
    let omitted_sched_cfg = ChatConfig {
        temperature: Some(0.0),
        max_new_tokens: None,
        max_new_tokens_is_default: None,
        enable_mtp: Some(true),
        mtp_depth: Some(3),
        reuse_cache: Some(true),
        cache_owner_id: Some("sess_omitted_sched".to_string()),
        report_performance: Some(true),
        include_reasoning: Some(true),
        ..Default::default()
    };
    let (r1_tx, r1_rx) = tokio::sync::oneshot::channel::<napi::Result<ChatResult>>();
    let res_sched = drive_chat_cmd(
        &mut state,
        &tx,
        &mut rx,
        ChatCmd::SessionStart {
            messages: vec![msg("user", &near_window_prompt)],
            config: omitted_sched_cfg,
            reply: r1_tx,
            cancelled: Arc::new(AtomicBool::new(false)),
        },
        r1_rx,
    );
    assert!(
        res_sched.prompt_tokens > 64 && res_sched.prompt_tokens < 128,
        "test prompt should sit near physical_window_tokens=128 (got {})",
        res_sched.prompt_tokens
    );
    assert!(
        !state.inner.has_ssd_kv_for_test() && state.inner.has_paged_adapter_for_test(),
        "omitted max_new_tokens on scheduled lane must NOT switch to SsdKvPool"
    );
    assert!(
        res_sched
            .performance
            .as_ref()
            .and_then(|p| p.mtp_cycles)
            .unwrap_or(0)
            > 0,
        "omitted max_new_tokens on scheduled lane must preserve MTP"
    );

    // 2. Whole-turn route (`session.rs::run_admitted_turn` -> `ChatBackend::run_paged_turn`)
    //    via ownerless barrier command with omitted `max_new_tokens: None`:
    //    `session.rs` populates `config.max_new_tokens = Some(resolved_cap)` and MUST
    //    mark `max_new_tokens_is_default = Some(true)` so `run_paged_turn` does NOT
    //    mistake the rest-of-window cap for an explicit caller output budget!
    let omitted_whole_cfg = ChatConfig {
        temperature: Some(0.0),
        max_new_tokens: None,
        max_new_tokens_is_default: None,
        enable_mtp: Some(true),
        mtp_depth: Some(3),
        reuse_cache: Some(true),
        cache_owner_id: None,
        report_performance: Some(true),
        include_reasoning: Some(true),
        ..Default::default()
    };
    let (r2_tx, r2_rx) = tokio::sync::oneshot::channel::<napi::Result<ChatResult>>();
    let res_whole = drive_chat_cmd(
        &mut state,
        &tx,
        &mut rx,
        ChatCmd::SessionStart {
            messages: vec![msg("user", &near_window_prompt)],
            config: omitted_whole_cfg,
            reply: r2_tx,
            cancelled: Arc::new(AtomicBool::new(false)),
        },
        r2_rx,
    );
    assert!(
        res_whole.prompt_tokens > 64 && res_whole.prompt_tokens < 128,
        "whole-turn prompt should sit near physical_window_tokens=128 (got {})",
        res_whole.prompt_tokens
    );
    assert!(
        !state.inner.has_ssd_kv_for_test() && state.inner.has_paged_adapter_for_test(),
        "omitted max_new_tokens on whole-turn run_paged_turn must NOT spuriously switch to SsdKvPool"
    );
    assert!(
        res_whole
            .performance
            .as_ref()
            .and_then(|p| p.mtp_cycles)
            .unwrap_or(0)
            > 0,
        "omitted max_new_tokens on whole-turn run_paged_turn must NOT disable MTP (got {:?})",
        res_whole.performance.as_ref().and_then(|p| p.mtp_cycles)
    );

    // 3. Positive control: the SAME prompt with an EXPLICIT `max_new_tokens`
    //    crossing `physical_window_tokens = 128` DOES activate SSD-KV!
    let explicit_over_cfg = ChatConfig {
        temperature: Some(0.0),
        max_new_tokens: Some(48),
        max_new_tokens_is_default: None,
        enable_mtp: Some(true),
        mtp_depth: Some(3),
        reuse_cache: Some(true),
        cache_owner_id: Some("sess_explicit_over".to_string()),
        report_performance: Some(true),
        include_reasoning: Some(true),
        ..Default::default()
    };
    let (r3_tx, r3_rx) = tokio::sync::oneshot::channel::<napi::Result<ChatResult>>();
    let res_explicit = drive_chat_cmd(
        &mut state,
        &tx,
        &mut rx,
        ChatCmd::SessionStart {
            messages: vec![msg("user", &near_window_prompt)],
            config: explicit_over_cfg,
            reply: r3_tx,
            cancelled: Arc::new(AtomicBool::new(false)),
        },
        r3_rx,
    );
    assert!(
        res_explicit.prompt_tokens + 48 > 128,
        "explicit budget must cross physical_window_tokens=128"
    );
    assert!(
        state.inner.has_ssd_kv_for_test() && !state.inner.has_paged_adapter_for_test(),
        "explicit max_new_tokens crossing physical_window_tokens must activate SsdKvPool"
    );

    // 4. Follow-up near-window prompt with omitted `max_new_tokens: None` while
    //    `SsdKvPool` is active (routed through `execute_chat_barrier` ->
    //    `session.rs::run_admitted_turn` -> `ChatBackend::run_paged_turn`):
    //    MUST deactivate `SsdKvPool`, restore `LayerKVPool`, and resume MTP!
    let omitted_restore_cfg = ChatConfig {
        temperature: Some(0.0),
        max_new_tokens: None,
        max_new_tokens_is_default: None,
        enable_mtp: Some(true),
        mtp_depth: Some(3),
        reuse_cache: Some(true),
        cache_owner_id: Some("sess_omitted_restore".to_string()),
        report_performance: Some(true),
        include_reasoning: Some(true),
        ..Default::default()
    };
    let (r4_tx, r4_rx) = tokio::sync::oneshot::channel::<napi::Result<ChatResult>>();
    let res_restore = drive_chat_cmd(
        &mut state,
        &tx,
        &mut rx,
        ChatCmd::SessionStart {
            messages: vec![msg("user", &near_window_prompt)],
            config: omitted_restore_cfg,
            reply: r4_tx,
            cancelled: Arc::new(AtomicBool::new(false)),
        },
        r4_rx,
    );
    assert!(
        !state.inner.has_ssd_kv_for_test() && state.inner.has_paged_adapter_for_test(),
        "follow-up near-window prompt with omitted max_new_tokens must deactivate SsdKvPool and restore LayerKVPool"
    );
    assert!(
        res_restore
            .performance
            .as_ref()
            .and_then(|p| p.mtp_cycles)
            .unwrap_or(0)
            > 0,
        "restored LayerKVPool turn with omitted max_new_tokens must resume MTP (got {:?})",
        res_restore.performance.as_ref().and_then(|p| p.mtp_cycles)
    );
}

// ============================================================================
// Test 8: ReadWave Protects Predicted Resident + Cold Blocks From Eviction
//         During Both Wave Patch AND Subsequent `prepare_write_tokens`
// ============================================================================

#[test]
fn nemochonk_ssd_kv_readwave_protects_predicted_hot_and_cold_blocks_across_write() {
    if !NemoChonkSsdKvPlanes::is_supported() {
        eprintln!(
            "skipping nemochonk_ssd_kv_readwave_protects_predicted_hot_and_cold_blocks_across_write: CUDA unavailable"
        );
        return;
    }

    // 2 DSA layers: L0 = Full anchor, L1 = Shared consumer -> L0.
    // `hot_slots_per_layer = 6` blocks (48 tokens), `virtual_window_tokens = 128` (16 blocks).
    let plan = NemoChonkSsdKvPlan {
        kv_format: NemoChonkSsdKvFormat::Fp8,
        index_format: NemoChonkSsdIndexFormat::Fp8,
        virtual_window_tokens: 128,
        physical_window_tokens: 48,
        num_dsa_layers: 2,
        has_indexer: vec![true, false],
        anchor_of_layer: vec![0, 0],
        consumers_of_anchor: vec![vec![0, 1], vec![]],
        hot_slots_per_layer: 6,
        index_bytes: 128 * 129,
        budget_bytes: 64 * 1024 * 1024,
    };
    let mut pool = NemoChonkSsdKvPool::new(plan).expect("create NemoChonkSsdKvPool");

    // Populate logical blocks 0..10 one block (8 tokens) at a time so LRU
    // timestamps strictly increase: blocks 0..4 spill cold to SSD, while
    // blocks 4, 5, 6, 7, 8, 9 fill all 6 hot slots with 4 & 5 as the OLDEST.
    for block in 0..10usize {
        let start_pos = block * NEMOCHONK_SSD_KV_PAGE_TOKENS;
        pool.prepare_write_tokens(start_pos, NEMOCHONK_SSD_KV_PAGE_TOKENS, None)
            .expect("prepare_write_tokens");
    }

    for layer in 0..2 {
        assert!(!pool.is_block_resident_for_test(layer, 0));
        assert!(!pool.is_block_resident_for_test(layer, 1));
        for hot_b in 4..10u32 {
            assert!(
                pool.is_block_resident_for_test(layer, hot_b),
                "precondition: layer {layer} block {hot_b} must be hot"
            );
        }
    }

    // Submit a ReadWave whose `sel_next` predicts a MIX of:
    //   - cold blocks {0, 1} (require SSD fetch & 2 evictions)
    //   - the OLDEST resident blocks {4, 5} (would be evicted first without protection!)
    // alongside pinned tail block {9}. Total = 5 blocks <= hot_slots (6).
    let sel_next_tokens = vec![
        0,
        NEMOCHONK_SSD_KV_PAGE_TOKENS as i32,
        (4 * NEMOCHONK_SSD_KV_PAGE_TOKENS) as i32,
        (5 * NEMOCHONK_SSD_KV_PAGE_TOKENS) as i32,
    ];
    let sel_next_arr = MxArray::from_int32(&sel_next_tokens, &[sel_next_tokens.len() as i64])
        .expect("build sel_next");
    pool.submit_read_wave_from_sel_next(&[(0, &sel_next_arr)], &[9])
        .expect("submit_read_wave_from_sel_next");
    pool.complete_pending_wave_and_patch(false)
        .expect("complete_pending_wave_and_patch");

    // Verify ALL predicted blocks (both cold {0, 1} AND oldest hot {4, 5}) plus
    // tail {9} are simultaneously resident on BOTH Full L0 and Shared L1!
    for layer in 0..2 {
        for &b in &[0u32, 1, 4, 5, 9] {
            assert!(
                pool.is_block_resident_for_test(layer, b),
                "after complete_pending_wave_and_patch: layer {layer} predicted/tail block {b} must be resident"
            );
        }
    }

    // Now write a new token at pos = 80 (opening logical block 10 -> triggers 1
    // eviction from the full 6-slot cache). Because `complete_pending_wave_and_patch`
    // bumped `slot_last_use` for ALL predicted blocks {0, 1, 4, 5}, NONE of them
    // may be evicted by the immediately following `prepare_write_tokens`!
    pool.prepare_write_tokens(10 * NEMOCHONK_SSD_KV_PAGE_TOKENS, 1, None)
        .expect("prepare_write_tokens for new block 10");

    for layer in 0..2 {
        for &b in &[0u32, 1, 4, 5, 10] {
            assert!(
                pool.is_block_resident_for_test(layer, b),
                "after prepare_write_tokens(block 10): layer {layer} block {b} must remain resident"
            );
        }
    }
}

// ============================================================================
// Test 9: `discard_pending_wave` + `end_ssd_kv_decode` Preserves Completed
//         Response With Zero Unused Terminal Upload & Poisoned-Pool Teardown
// ============================================================================

#[test]
fn nemochonk_ssd_kv_discard_pending_wave_and_end_decode_preserves_completed_response() {
    if !NemoChonkSsdKvPlanes::is_supported() {
        eprintln!(
            "skipping nemochonk_ssd_kv_discard_pending_wave_and_end_decode_preserves_completed_response: CUDA unavailable"
        );
        return;
    }

    // Part A: `discard_pending_wave()` joins/aborts the unused terminal ReadWave
    // with ZERO H2D upload and ZERO mutation of `bt_host` / `res_bits_host`.
    let plan = NemoChonkSsdKvPlan {
        kv_format: NemoChonkSsdKvFormat::Fp8,
        index_format: NemoChonkSsdIndexFormat::Fp8,
        virtual_window_tokens: 128,
        physical_window_tokens: 32,
        num_dsa_layers: 2,
        has_indexer: vec![true, false],
        anchor_of_layer: vec![0, 0],
        consumers_of_anchor: vec![vec![0, 1], vec![]],
        hot_slots_per_layer: 4,
        index_bytes: 128 * 129,
        budget_bytes: 64 * 1024 * 1024,
    };
    let mut pool = NemoChonkSsdKvPool::new(plan).expect("create NemoChonkSsdKvPool");

    // Populate blocks 0..8 -> blocks 0..4 spill cold to SSD, blocks 4..8 are hot.
    for block in 0..8usize {
        pool.prepare_write_tokens(
            block * NEMOCHONK_SSD_KV_PAGE_TOKENS,
            NEMOCHONK_SSD_KV_PAGE_TOKENS,
            None,
        )
        .expect("prepare_write_tokens");
    }
    let sel_next = MxArray::from_int32(&[0, NEMOCHONK_SSD_KV_PAGE_TOKENS as i32], &[2])
        .expect("build sel_next");
    pool.submit_read_wave_from_sel_next(&[(0, &sel_next)], &[7])
        .expect("submit_read_wave_from_sel_next");
    assert!(
        pool.has_pending_wave_for_test(),
        "precondition: ReadWave must be pending before discard"
    );

    let syncs_before = pool.stats().gpu_syncs;
    pool.discard_pending_wave();
    assert!(
        !pool.has_pending_wave_for_test(),
        "discard_pending_wave must clear pending_wave"
    );
    assert_eq!(
        pool.stats().gpu_syncs,
        syncs_before,
        "discard_pending_wave must NOT perform any unnecessary H2D upload / GPU sync"
    );
    for layer in 0..2 {
        assert!(!pool.is_block_resident_for_test(layer, 0));
        assert!(!pool.is_block_resident_for_test(layer, 1));
        for hot_b in 4..8u32 {
            assert!(
                pool.is_block_resident_for_test(layer, hot_b),
                "discard_pending_wave must leave existing hot block {hot_b} untouched on layer {layer}"
            );
        }
    }
    pool.check_health()
        .expect("pool must stay healthy after discard_pending_wave");
    pool.complete_pending_wave_and_patch(false)
        .expect("subsequent complete_pending_wave_and_patch must be a clean no-op");

    // Part B: `end_ssd_kv_decode()` on a poisoned `SsdKvPool` tears down the
    // poisoned pool and restores `LayerKVPool` while STILL returning `Ok(())`
    // so an already-completed response is preserved intact.
    let ckpt = TempDirGuard::new("ssd_kv_end_decode_poisoned");
    write_mtp_aligned_checkpoint(&ckpt.0, 99_009, 16);

    let opts = NemoChonkLoadOptions {
        cache_disk: Some("0".to_string()),
        persist_paged_cache: Some(false),
        ..Default::default()
    };
    let mut inner =
        NemoChonkInner::load_from_dir(&ckpt.0, Some(&opts)).expect("load NemoChonkInner");
    let ssd_kv_fmt = match inner.kv_format_for_test() {
        KvFormat::Fp8 => NemoChonkSsdKvFormat::Fp8,
        KvFormat::Int8 => NemoChonkSsdKvFormat::Int8,
        _ => NemoChonkSsdKvFormat::Bf16,
    };
    let ssd_idx_fmt = if inner
        .config_for_test()
        .dsa
        .as_ref()
        .is_some_and(|d| d.fp8_indexer)
    {
        NemoChonkSsdIndexFormat::Fp8
    } else {
        NemoChonkSsdIndexFormat::Bf16
    };
    let model_plan = build_ssd_plan_for_config(
        inner.config_for_test(),
        ssd_kv_fmt,
        ssd_idx_fmt,
        24,
        128,
        640,
    );
    inner.install_ssd_kv_plan_for_test(model_plan, 128, 640);

    let mut state = HybridSchedulerState::new(inner).expect("build HybridSchedulerState");
    let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel::<ModelCommand>();

    let mk_cfg = |max_new: i32, owner: &str| ChatConfig {
        temperature: Some(0.0),
        max_new_tokens: Some(max_new),
        enable_mtp: Some(true),
        mtp_depth: Some(3),
        reuse_cache: Some(true),
        cache_owner_id: Some(owner.to_string()),
        report_performance: Some(true),
        include_reasoning: Some(true),
        ..Default::default()
    };

    // Activate SSD-KV with a long turn (> physical_window=128).
    let (r1_tx, r1_rx) = tokio::sync::oneshot::channel::<napi::Result<ChatResult>>();
    let _res_long = drive_chat_cmd(
        &mut state,
        &tx,
        &mut rx,
        ChatCmd::SessionStart {
            messages: vec![msg("user", &"p q r s ".repeat(60))],
            config: mk_cfg(12, "sess_poison"),
            reply: r1_tx,
            cancelled: Arc::new(AtomicBool::new(false)),
        },
        r1_rx,
    );
    assert!(
        state.inner.has_ssd_kv_for_test() && !state.inner.has_paged_adapter_for_test(),
        "precondition: long turn must leave SsdKvPool active"
    );

    // Poison the active SsdKvPool and invoke `end_ssd_kv_decode`: MUST return
    // `Ok(())` while tearing down the poisoned pool and restoring `LayerKVPool`.
    state.inner.poison_ssd_kv_for_test();
    state
        .inner
        .end_ssd_kv_decode_for_test()
        .expect("end_ssd_kv_decode must preserve completed response even when pool is poisoned");
    assert!(
        !state.inner.has_ssd_kv_for_test() && state.inner.has_paged_adapter_for_test(),
        "end_ssd_kv_decode must tear down poisoned SsdKvPool and restore LayerKVPool"
    );
    assert!(
        !state.inner.has_pending_ssd_wave_for_test(),
        "end_ssd_kv_decode must clear all pending SSD wave state"
    );

    // Follow-up short turn succeeds cleanly on the restored LayerKVPool.
    let (r2_tx, r2_rx) = tokio::sync::oneshot::channel::<napi::Result<ChatResult>>();
    let res_short = drive_chat_cmd(
        &mut state,
        &tx,
        &mut rx,
        ChatCmd::SessionStart {
            messages: vec![msg("user", "hello p q r s after poisoned teardown")],
            config: mk_cfg(12, "sess_fresh"),
            reply: r2_tx,
            cancelled: Arc::new(AtomicBool::new(false)),
        },
        r2_rx,
    );
    assert!(
        !res_short.text.is_empty(),
        "follow-up short turn on restored LayerKVPool must succeed"
    );
}

// ============================================================================
// Test 10: `migrate_from_paged_pool` Honours Mid-Migration Cancellation
// ============================================================================

#[test]
fn nemochonk_ssd_kv_migrate_from_paged_pool_honours_mid_migration_cancel() {
    if !NemoChonkSsdKvPlanes::is_supported() {
        eprintln!(
            "skipping nemochonk_ssd_kv_migrate_from_paged_pool_honours_mid_migration_cancel: CUDA unavailable"
        );
        return;
    }

    let cfg = make_ssd_test_config("M-M*EM*E", "off,off,off,full,off,off,shared,off", 16);
    let seq_len = (NEMOCHONK_PAGE_TOKENS as usize) * 4; // 128 tokens = 4 source pages
    let mut adapter =
        create_nemochonk_paged_adapter(&cfg, 8, 8, NEMOCHONK_PAGE_TOKENS, KvFormat::Fp8)
            .expect("create source LayerKVPool adapter");
    adapter.begin_request(1).unwrap();
    adapter
        .allocate_suffix_blocks_for(1, seq_len as u32)
        .unwrap();
    let page_ids = adapter.block_table_for(1).unwrap().block_ids();
    assert_eq!(page_ids.len(), 4, "precondition: 4 source pages allocated");

    let plan = NemoChonkSsdKvPlan {
        kv_format: NemoChonkSsdKvFormat::Fp8,
        index_format: NemoChonkSsdIndexFormat::Fp8,
        virtual_window_tokens: 256,
        physical_window_tokens: 64,
        num_dsa_layers: 2,
        has_indexer: vec![true, false],
        anchor_of_layer: vec![0, 0],
        consumers_of_anchor: vec![vec![0, 1], vec![]],
        hot_slots_per_layer: 8,
        index_bytes: 256 * 129,
        budget_bytes: 64 * 1024 * 1024,
    };
    let mut pool = NemoChonkSsdKvPool::new(plan).expect("create NemoChonkSsdKvPool");

    // Allow initial check (1), reset_cancellable entry & post-drain (2, 3), and
    // page 0 (4), then cancel right at the start of page 1 (5) so pages 1..4
    // are NEVER copied.
    let mut polls = 0usize;
    let cancel_err = pool
        .migrate_from_paged_pool(adapter.layer_kv_pool(), &page_ids, seq_len, || {
            polls += 1;
            if polls >= 5 {
                return Err(napi::Error::from_reason("prefill cancelled"));
            }
            Ok(())
        })
        .expect_err("mid-migration cancellation must return Err immediately");
    assert_eq!(
        cancel_err.reason, "prefill cancelled",
        "must propagate exact cancellation error"
    );
    assert_eq!(
        polls, 5,
        "migration must stop immediately on page 1 cancellation without scanning pages 2..4"
    );
    assert!(
        pool.check_health().is_err(),
        "mid-migration cancel after partial page 0 copy must poison pool fail-closed"
    );
}

// ============================================================================
// Test 11: Full + Shared Anchor Device `res_bits` Intersects All Consumers
// ============================================================================

#[test]
fn nemochonk_ssd_kv_anchor_device_res_bits_intersects_shared_consumers() {
    if !NemoChonkSsdKvPlanes::is_supported() || !cuda_kernels_available() {
        eprintln!(
            "skipping nemochonk_ssd_kv_anchor_device_res_bits_intersects_shared_consumers: CUDA unavailable"
        );
        return;
    }

    // 2 DSA layers: L0 = Full anchor, L1 = Shared consumer -> L0.
    // `hot_slots_per_layer = 4` (32 tokens), `virtual_window_tokens = 128` (16 blocks).
    let plan = NemoChonkSsdKvPlan {
        kv_format: NemoChonkSsdKvFormat::Fp8,
        index_format: NemoChonkSsdIndexFormat::Fp8,
        virtual_window_tokens: 128,
        physical_window_tokens: 32,
        num_dsa_layers: 2,
        has_indexer: vec![true, false],
        anchor_of_layer: vec![0, 0],
        consumers_of_anchor: vec![vec![0, 1], vec![]],
        hot_slots_per_layer: 4,
        index_bytes: 128 * 129,
        budget_bytes: 64 * 1024 * 1024,
    };
    let mut pool = NemoChonkSsdKvPool::new(plan).expect("create NemoChonkSsdKvPool");

    let host_mask = |pool: &NemoChonkSsdKvPool, layer: usize| -> u32 {
        let mut mask = 0u32;
        for b in 0..16u32 {
            if pool.is_block_resident_for_test(layer, b) {
                mask |= 1u32 << b;
            }
        }
        mask
    };
    let read_dev_word0 = |pool: &NemoChonkSsdKvPool, layer: usize| -> u32 {
        let arr = pool
            .device_res_bits_array_for_test(layer)
            .expect("device_res_bits_array_for_test");
        arr.to_uint32().expect("to_uint32")[0]
    };

    // Populate blocks 0..8 across BOTH layers -> blocks 0..4 cold on SSD,
    // blocks 4..8 hot on both L0 and L1 (`0xF0`).
    for block in 0..8usize {
        pool.prepare_write_tokens(
            block * NEMOCHONK_SSD_KV_PAGE_TOKENS,
            NEMOCHONK_SSD_KV_PAGE_TOKENS,
            None,
        )
        .expect("prepare_write_tokens");
    }
    assert_eq!(host_mask(&pool, 0), 0x00F0);
    assert_eq!(host_mask(&pool, 1), 0x00F0);
    assert_eq!(read_dev_word0(&pool, 0), 0x00F0);
    assert_eq!(read_dev_word0(&pool, 1), 0x00F0);

    // Build a synthetic FP8 linear index plane (64 tokens = blocks 0..8) to run
    // `dsa_indexer_dual_topk_linear_cuda` against anchor L0's REAL GPU `res_bits`.
    let mut rng = Lcg::new(55_011);
    let num_keys = 64usize;
    let h_idx = 4usize;
    let scale = 1.0f32 / ((128 * h_idx) as f32).sqrt();
    let (ic_arr, is_arr, _) = make_fp8_linear_index_plane(&mut rng, num_keys);
    let (q_arr, _) = bf16_array(
        &rng.vec_f32(h_idx * 128, -1.0, 1.0),
        &[1, h_idx as i64, 128],
    );
    let w_arr = MxArray::from_float32(&rng.vec_f32(h_idx, 0.2, 1.2), &[1, h_idx as i64]).unwrap();
    let pos_arr = MxArray::from_int32(&[(num_keys - 1) as i32], &[1]).unwrap();
    MxArray::eval_arrays(&[&ic_arr, &is_arr, &q_arr, &w_arr, &pos_arr]).unwrap();

    // 1. Diverge L1 completely from L0 via `load_contiguous_partition_for_layer`:
    //    L0 has {4, 5, 6, 7}, L1 loads {0, 1, 2, 3} -> intersection is EMPTY (0).
    pool.load_contiguous_partition_for_layer(1, 0, 4)
        .expect("load partition [0..4) on Shared L1");
    assert_eq!(host_mask(&pool, 0), 0x00F0);
    assert_eq!(host_mask(&pool, 1), 0x000F);
    assert_eq!(
        read_dev_word0(&pool, 0),
        host_mask(&pool, 0) & host_mask(&pool, 1),
        "anchor device res_bits must clear all bits missing on Shared L1"
    );
    assert_eq!(read_dev_word0(&pool, 0), 0);

    let rb_empty = pool.device_res_bits_array_for_test(0).unwrap();
    let dual_empty = dsa_indexer_dual_topk_linear_cuda(
        &q_arr,
        &w_arr,
        &ic_arr,
        Some(&is_arr),
        &pos_arr,
        &rb_empty,
        NEMOCHONK_SSD_KV_PAGE_TOKENS as u32,
        num_keys as u32,
        16,
        scale,
        true,
        0.5,
    )
    .unwrap();
    MxArray::eval_arrays(&[&dual_empty.sel_res]).unwrap();
    let sel_empty = dual_empty.sel_res.to_int32().unwrap().to_vec();
    assert!(
        sel_empty.iter().all(|&t| t == -1),
        "sel_res must be all -1 when anchor & Shared consumer share 0 hot blocks, got {sel_empty:?}"
    );

    // 2. Partial overlap via `load_contiguous_partition_for_layer(1, 2, 6)`:
    //    L0 has {4, 5, 6, 7}, L1 has {2, 3, 4, 5} -> intersection is {4, 5} (`0x0030`).
    pool.load_contiguous_partition_for_layer(1, 2, 6)
        .expect("load partition [2..6) on Shared L1");
    assert_eq!(host_mask(&pool, 0), 0x00F0);
    assert_eq!(host_mask(&pool, 1), 0x003C);
    assert_eq!(
        read_dev_word0(&pool, 0),
        0x0030,
        "anchor device res_bits must equal bitwise intersection (L0 & L1 = {{4, 5}})"
    );
    assert_eq!(read_dev_word0(&pool, 1), 0x003C);

    let rb_partial = pool.device_res_bits_array_for_test(0).unwrap();
    let dual_partial = dsa_indexer_dual_topk_linear_cuda(
        &q_arr,
        &w_arr,
        &ic_arr,
        Some(&is_arr),
        &pos_arr,
        &rb_partial,
        NEMOCHONK_SSD_KV_PAGE_TOKENS as u32,
        num_keys as u32,
        16,
        scale,
        true,
        0.5,
    )
    .unwrap();
    MxArray::eval_arrays(&[&dual_partial.sel_res]).unwrap();
    let sel_partial = dual_partial.sel_res.to_int32().unwrap().to_vec();
    let expected_tokens: Vec<i32> = (32..48).collect();
    assert_eq!(
        sel_partial, expected_tokens,
        "sel_res must contain ONLY tokens in common blocks {{4, 5}} (32..48), never L0-only {{6, 7}}"
    );

    // 3. Evict block 4 on Shared L1 via `prepare_write_layer_tokens` (delta-patch path):
    //    Write blocks 8, 9, 10 to L1 -> evicts L1's oldest blocks (2, 3, 4), leaving
    //    only block 5 in common with L0 (`0x0020`).
    for b in [8usize, 9, 10] {
        pool.prepare_write_layer_tokens(
            1,
            b * NEMOCHONK_SSD_KV_PAGE_TOKENS,
            NEMOCHONK_SSD_KV_PAGE_TOKENS,
        )
        .expect("prepare_write_layer_tokens on Shared L1");
        assert_eq!(
            read_dev_word0(&pool, 0),
            host_mask(&pool, 0) & host_mask(&pool, 1),
            "anchor device res_bits must track L0 & L1 after Shared L1 delta patch (block {b})"
        );
    }
    assert!(
        pool.is_block_resident_for_test(0, 4) && !pool.is_block_resident_for_test(1, 4),
        "precondition: block 4 hot on L0, evicted on L1"
    );
    assert_eq!(
        read_dev_word0(&pool, 0) & (1u32 << 4),
        0,
        "block 4 evicted on Shared L1 must be cleared from anchor L0 device res_bits"
    );
}
