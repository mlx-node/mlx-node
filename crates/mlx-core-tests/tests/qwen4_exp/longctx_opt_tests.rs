//! Adversarial parity & regression tests for the Qwen4 long-context & Metal
//! speculative optimization wave:
//!
//! 1. `paged_indexer` 2-stage parallel Top-K (`select_radix11_{part,merge}`) +
//!    `score_nax_m16` + 393K TG SRAM dead-union scatter alias parity (`nb = 20K`,
//!    `50K`, ragged dense/medium/long rows, ReLU-zero ties + NaNs, both
//!    `emit_scores = false` and `true`).
//! 2. `qwen4_moe_router_proj_f32_m16` parity across `M = 1, 7, 8, 9, 12, 16, 17`
//!    crossing both `8 -> 9` and `16 -> 17` boundaries (vs `M = 1` bit-exact and
//!    CPU FP32 matmul reference).
//! 3. `qwen4_moe_plan_m16_split` (`MLX_QWEN4_MOE_SPLIT=1` vs `0`) parity across
//!    `M = 4, 6, 8, 12, 16, 17, 19`, covering `n_light == 0`, `routed_heavy == 0`,
//!    mixed hot+cold tiles, `M = 17..19` 2nd shared tile (`live = 1, 3`),
//!    sentinel `E`, and both `RowMajor` and `Tiled64` K-quant banks.
//! 4. `block_indexer_k_pool_store_tail` 0-ULP bit-exact parity across
//!    `tail_len = 0, 1, 2, 3` with both `row_indices = Some(...)` (branched tree
//!    verify/commit) and `row_indices = None` (contiguous commit), plus
//!    `tail_len = 4` rejection.
//! 5. Post-image single-pass `allow_tiled` (`4096` vs `128` at `row = 180_000`),
//!    single-cut 3-image plan + warm-vs-cold parity, `DirectIdentity` BF16
//!    embeddings (admits BF16 single-window, declines F32), and `paged::create`
//!    geometric KV pool growth + tight-probe step-down.
//! 6. `DraftStepper` Metal Solo Verify Tree on fresh-image turns
//!    (`rope_delta != 0`, `positions.is_empty()` for both greedy and sampled),
//!    `<4`-token post-image transition with lazy SAM `lookup_index` sync, and
//!    clean rollback when dropping an uncommitted `Verified::TreeMetal`.

use super::single_pass_ckpt_tests::{
    OPEN, argmax, build_metal_single_pass_fixture, build_metal_single_pass_fixture_layers,
    build_metal_single_pass_mm_fixture, encode_solid_png, f32s, finish_turn, greedy_steps,
    open_direct_metal_inner, open_direct_metal_mm_inner, prompt_tokens, rel_l2, run_media_prefill,
};
use super::support::{TempDir, compact_35b_config};
use mlx_core::array::{DType, MxArray};
use mlx_core::engine::backend::{
    ChatBackend, DsparkStepper, PagedBackend, TurnOutput, WholeTurnArgs,
};
use mlx_core::engine::dspark_turn::accept_dspark_proposal;
use mlx_core::engine::hybrid_scheduler::{HybridSchedulerBackend, ScheduledPrefillPass};
use mlx_core::engine::memory_plan::{ContextBounds, LanePlan, MemoryPlan, PoolPlan};
use mlx_core::engine::params::extract_chat_params;
use mlx_core::engine::plan::{
    DecoderPlan, MediaCapabilities, MediaInputs, SpeculativeKind, TurnPlan,
};
use mlx_core::engine::session::session_start;
use mlx_core::engine::types::ChatConfig;
use mlx_core::kernels::qwen4::metal as km;
use mlx_core::models::qwen3_5::config::Qwen3_5Config;
use mlx_core::models::qwen3_5::dflash2::{
    DFLASH2_DRAFT_PROPOSALS, DFlash2Model, tiny_dflash2_model_with_block,
};
use mlx_core::models::qwen3_5::dflash2_decode::runway_pool_extent_blocks;
use mlx_core::models::qwen4_exp::config::Config;
use mlx_core::models::qwen4_exp::decoder::batch::prefill_moe_fused_enabled;
use mlx_core::models::qwen4_exp::load_plan::{SsdKvPlan, attach_auxiliary, full_attention_layers};
use mlx_core::models::qwen4_exp::ssd_kv::{
    SSD_KV_INDEX_PAGE_BYTES, SSD_KV_INDEX_ROWS_PER_PAGE, SSD_KV_PAGE_TOKENS, SSD_KV_RECORD_BYTES,
};
use mlx_core::models::qwen4_exp::weights::{Store, Weight};
use mlx_core::models::qwen4_exp::{
    Inner, decoder, gguf, memory, paged, prefix_disk, prefix_state, tf32_enabled,
};
use mlx_core::tokenizer::{ChatMessage, Qwen3Tokenizer};
use mlx_core::transformer::KvFormat;
use mlx_core::utils::gguf::{GgufMetaValue, GgufTensorType};
use mlx_core::utils::gguf_test_fixtures::build_minimal_gguf;
use mlx_core::vision::qwen::prompt::IMAGE_TOKEN_ID;
use std::path::Path;
use std::process::Command;
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, Mutex};

fn metal_ready() -> bool {
    mlx_core::accelerator::host_has_metal()
        && mlx_core::engine::persistence::compiled_forward_backend_available()
}

/// Paravirtualized macOS CI GPUs lack `Apple7` family support required by
/// `dflash2_rows_tree_select`, so `supports_sampled_tree_verify()` mirrors
/// `mlx_dflash2_sampled_tree_supported()` rather than always returning `true`.
fn sampled_tree_hw_supported() -> bool {
    unsafe { mlx_sys::mlx_dflash2_sampled_tree_supported() }
}

struct SplitMix(u64);

impl SplitMix {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn next_u32(&mut self) -> u32 {
        (self.next_u64() >> 32) as u32
    }

    fn f32(&mut self, scale: f32) -> f32 {
        let u = ((self.next_u64() >> 40) as f32) * (1.0 / ((1u32 << 24) as f32));
        (u * 2.0 - 1.0) * scale
    }
}

fn assert_bits_eq(label: &str, got: &[f32], want: &[f32]) {
    assert_eq!(got.len(), want.len(), "{label}: length mismatch");
    for (idx, (&g, &w)) in got.iter().zip(want.iter()).enumerate() {
        assert_eq!(
            g.to_bits(),
            w.to_bits(),
            "{label}: bit mismatch at {idx}: got={g} (0x{:08x}) want={w} (0x{:08x})",
            g.to_bits(),
            w.to_bits()
        );
    }
}

// ============================================================================
// Area 1: `paged_indexer` 2-stage parallel Top-K (`select_radix11_{part,merge}`),
// `score_nax_m16`, and 393K TG SRAM dead-union scatter alias parity
// ============================================================================

#[inline]
fn indexer_score_key(v: f32) -> u32 {
    if v > 0.0 { v.to_bits() } else { 0 }
}

fn cpu_indexer_row_ref(
    q_row: &[f32],
    plane_f32: &[f32],
    bt_vals: &[i32],
    rows_per_page: usize,
    heads: usize,
    dim: usize,
    scale: f32,
    nb: usize,
    topk: usize,
) -> (Vec<i32>, Vec<f32>, Vec<bool>) {
    let mut scores = Vec::with_capacity(nb);
    let mut is_nan = Vec::with_capacity(nb);
    for blk in 0..nb {
        let phys = bt_vals[blk / rows_per_page] as usize;
        let slot = blk % rows_per_page;
        let k_off = (phys * rows_per_page + slot) * dim;
        let k = &plane_f32[k_off..k_off + dim];
        let mut s = 0.0f32;
        let mut saw_nan = false;
        for h in 0..heads {
            let q = &q_row[h * dim..(h + 1) * dim];
            let mut dot = 0.0f32;
            for (&qv, &kv) in q.iter().zip(k) {
                dot += qv * kv;
            }
            if dot.is_nan() {
                saw_nan = true;
            } else if dot > 0.0 {
                s += dot;
            }
        }
        scores.push(if saw_nan { f32::NAN } else { s * scale });
        is_nan.push(saw_nan);
    }

    if nb <= topk {
        let mut ids = Vec::with_capacity(topk);
        let mut out_sc = Vec::with_capacity(topk);
        let mut out_nan = Vec::with_capacity(topk);
        for b in 0..topk {
            if b < nb {
                ids.push(b as i32);
                out_sc.push(scores[b]);
                out_nan.push(is_nan[b]);
            } else {
                ids.push(-1);
                out_sc.push(-1.0f32);
                out_nan.push(false);
            }
        }
        return (ids, out_sc, out_nan);
    }

    let mut order: Vec<usize> = (0..nb).collect();
    order.sort_unstable_by(|&a, &b| {
        indexer_score_key(scores[b])
            .cmp(&indexer_score_key(scores[a]))
            .then_with(|| a.cmp(&b))
    });
    order.truncate(topk);
    order.sort_unstable();
    let ids: Vec<i32> = order.iter().map(|&b| b as i32).collect();
    let out_sc: Vec<f32> = order.iter().map(|&b| scores[b]).collect();
    let out_nan: Vec<bool> = order.iter().map(|&b| is_nan[b]).collect();
    (ids, out_sc, out_nan)
}

#[test]
fn paged_indexer_two_stage_nax_m16_and_393k_scatter_alias_bit_exact() {
    if !metal_ready() {
        return;
    }

    let heads = 4usize;
    let dim = 128usize;
    let topk = 512usize;
    let rows_per_page = 8usize;
    let scale = 1.0f32 / (dim as f32).sqrt();

    // 6,250 pages * 8 blocks/page = 50,000 blocks (200K tokens).
    // Small integer entries keep 128-dim dot products exact in FP32 across NAX,
    // SIMD, and CPU (`<= 1152 << 2^24`), enabling 100% bit-exact score parity.
    let num_pages = 6_250usize;
    let total_blocks = num_pages * rows_per_page;
    let mut rng = SplitMix(0xA110_5000_2026_0001);
    let mut plane_vals = vec![0.0f32; total_blocks * dim];
    for b in 0..total_blocks {
        let base = b * dim;
        if b.is_multiple_of(3) {
            // Deliberate negative block so all-positive Q hits ReLU-zero ties.
            plane_vals[base..base + dim].fill(-1.0f32);
        } else if b % 97 == 5 {
            // Sparse high-score tier with exact ties across the full 50K span.
            plane_vals[base..base + dim].fill(3.0f32);
        } else {
            for slot in &mut plane_vals[base..base + dim] {
                *slot = ((rng.next_u32() % 5) as i32 - 2) as f32;
            }
        }
    }

    // Coprime page permutation: gcd(173, 6250) == 1 (6250 = 2 * 5^5, 173 prime).
    let bt_vals: Vec<i32> = (0..num_pages)
        .map(|p| ((p * 173 + 29) % num_pages) as i32)
        .collect();
    let bt = MxArray::from_int32(&bt_vals, &[1, num_pages as i64]).unwrap();

    // Inject NaN into specific logical blocks (3, 777, 15_000, 49_999) via
    // their mapped physical slots so NaN handling is tested in dense, medium,
    // 20K, and 50K regimes without tainting finite blocks.
    let nan_logical_blocks = [3usize, 777, 15_000, 49_999];
    let mut plane_with_nan_vals = plane_vals.clone();
    for &blk in &nan_logical_blocks {
        let phys = bt_vals[blk / rows_per_page] as usize;
        let slot = blk % rows_per_page;
        let off = (phys * rows_per_page + slot) * dim;
        plane_with_nan_vals[off] = f32::NAN;
    }

    let plane_clean = MxArray::from_float32(
        &plane_vals,
        &[num_pages as i64, rows_per_page as i64, dim as i64],
    )
    .unwrap()
    .astype(DType::BFloat16)
    .unwrap();
    let plane_clean_f32 = plane_clean.to_float32().unwrap().to_vec();

    let plane_nan = MxArray::from_float32(
        &plane_with_nan_vals,
        &[num_pages as i64, rows_per_page as i64, dim as i64],
    )
    .unwrap()
    .astype(DType::BFloat16)
    .unwrap();
    let plane_nan_f32 = plane_nan.to_float32().unwrap().to_vec();

    // Helper to build a patterned integer Q matrix for `rows` queries:
    // - row 0: all +1 (many exact 3.0 high ties + ReLU-zero ties)
    // - row 1: all 0 (100% all-zero tie row — proves Stage 2 `-1` padding never
    //   beats valid `0.0f` blocks and earliest IDs `0..512` win!)
    // - row 2: all -1 (flips the -1 blocks into positive ties, +3 into ReLU-zero)
    // - remaining rows: random small integers in {-2..=2}
    let build_q = |rows: usize, seed: u64| -> (MxArray, Vec<f32>) {
        let mut qr = SplitMix(seed);
        let mut q_vals = vec![0.0f32; rows * heads * dim];
        for r in 0..rows {
            let slice = &mut q_vals[r * heads * dim..(r + 1) * heads * dim];
            match r % 4 {
                0 => slice.fill(1.0f32),
                1 => slice.fill(0.0f32),
                2 => slice.fill(-1.0f32),
                _ => {
                    for v in slice.iter_mut() {
                        *v = ((qr.next_u32() % 5) as i32 - 2) as f32;
                    }
                }
            }
        }
        let arr = MxArray::from_float32(&q_vals, &[rows as i64, heads as i64, dim as i64])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
        let host = arr.to_float32().unwrap().to_vec();
        (arr, host)
    };

    let check_case = |label: &str,
                      plane: &MxArray,
                      plane_f32: &[f32],
                      nb_per_row: &[i32],
                      max_blocks: usize,
                      seed: u64| {
        let rows = nb_per_row.len();
        let (iq, iq_f32) = build_q(rows, seed);
        let r2l = MxArray::zeros(&[rows as i64], Some(DType::Int32)).unwrap();
        let nb_arr = MxArray::from_int32(nb_per_row, &[rows as i64]).unwrap();

        let sel_plain = km::paged_indexer_select(&iq, plane, &bt, &r2l, &nb_arr, topk, max_blocks)
            .unwrap()
            .unwrap_or_else(|| panic!("{label}: paged_indexer_select returned None"));
        let (sel_ws, scores_ws) =
            km::paged_indexer_select_with_scores(&iq, plane, &bt, &r2l, &nb_arr, topk, max_blocks)
                .unwrap()
                .unwrap_or_else(|| {
                    panic!("{label}: paged_indexer_select_with_scores returned None")
                });

        let plain_ids = sel_plain.to_int32().unwrap().to_vec();
        let ws_ids = sel_ws.to_int32().unwrap().to_vec();
        let ws_scores = scores_ws.to_float32().unwrap().to_vec();

        // `emit_scores = false` and `emit_scores = true` must select identical IDs.
        assert_eq!(
            plain_ids, ws_ids,
            "{label}: emit_scores=false vs true ID mismatch"
        );

        for (r, &nb_i32) in nb_per_row.iter().enumerate() {
            let nb = nb_i32 as usize;
            let q_row = &iq_f32[r * heads * dim..(r + 1) * heads * dim];
            let (ref_ids, ref_scores, ref_nan) = cpu_indexer_row_ref(
                q_row,
                plane_f32,
                &bt_vals,
                rows_per_page,
                heads,
                dim,
                scale,
                nb,
                topk,
            );
            let got_ids = &ws_ids[r * topk..(r + 1) * topk];
            let got_scores = &ws_scores[r * topk..(r + 1) * topk];
            assert_eq!(
                got_ids,
                ref_ids.as_slice(),
                "{label}: row {r} (nb={nb}) selected IDs mismatch vs CPU reference"
            );
            for k in 0..topk {
                if ref_nan[k] {
                    assert_eq!(
                        indexer_score_key(got_scores[k]),
                        0,
                        "{label}: row {r} k={k} NaN block score must map to key 0 (got {})",
                        got_scores[k]
                    );
                } else {
                    assert_eq!(
                        got_scores[k].to_bits(),
                        ref_scores[k].to_bits(),
                        "{label}: row {r} (nb={nb}) k={k} blk={} score mismatch: got={} (0x{:08x}) want={} (0x{:08x})",
                        got_ids[k],
                        got_scores[k],
                        got_scores[k].to_bits(),
                        ref_scores[k],
                        ref_scores[k].to_bits()
                    );
                }
            }
        }
    };

    // Case A: V = 12 (`> 8` -> `score_nax_m16`), max_blocks = 20_000 (80K ctx ->
    // 2-stage parallel Top-K `num_parts = 4`), ragged dense + medium (`nb = 1500`
    // has `chunk = 375 < 512`, padding every partition with `(-1, -1.0f)`!) + long
    // ReLU-zero tie rows, both clean and with NaN blocks.
    let ragged_20k = [
        0, 128, 512, 1_500, 2_048, 8_192, 20_000, 20_000, 20_000, 20_000, 1_500, 20_000,
    ];
    check_case(
        "v12_20k_ragged_clean",
        &plane_clean,
        &plane_clean_f32,
        &ragged_20k,
        20_000,
        0x101,
    );
    check_case(
        "v12_20k_ragged_nan",
        &plane_nan,
        &plane_nan_f32,
        &ragged_20k,
        20_000,
        0x102,
    );

    // Case B: V = 12, max_blocks = 50_000 (200K ctx -> `score_nax_m16` + 2-stage
    // `num_parts = 7`), ragged dense + medium (`nb = 2048` -> `chunk = 293 < 512`!)
    // + 20K + 50K rows with ReLU-zero ties and NaNs.
    let ragged_50k = [
        128, 2_048, 20_000, 50_000, 50_000, 50_000, 50_000, 512, 2_048, 50_000, 0, 50_000,
    ];
    check_case(
        "v12_50k_ragged_clean",
        &plane_clean,
        &plane_clean_f32,
        &ragged_50k,
        50_000,
        0x201,
    );
    check_case(
        "v12_50k_ragged_nan",
        &plane_nan,
        &plane_nan_f32,
        &ragged_50k,
        50_000,
        0x202,
    );

    // Case C: V = 4, max_blocks = 50_000 -> hits max `num_parts = 16` (`8192`
    // candidates merged in Stage 2).
    check_case(
        "v4_50k_num_parts_16",
        &plane_clean,
        &plane_clean_f32,
        &[50_000, 50_000, 2_048, 50_000],
        50_000,
        0x301,
    );

    // Case D: V = 33 (`> 32` bypasses 2-stage and hits 1-stage `select_radix11`
    // with 393K TG SRAM dead-union scatter alias `cache_pass1 = false,
    // cache_scatter = true` AND multi-chunk `score_nax_m16` `16 + 16 + 1`!).
    let mut ragged_33 = [20_000i32; 33];
    ragged_33[0] = 128;
    ragged_33[1] = 20_000; // all-zero ReLU-tie row at 20K through 1-stage scatter alias
    ragged_33[2] = 2_048;
    ragged_33[16] = 20_000; // chunk-1 boundary row
    ragged_33[32] = 20_000; // tail chunk row (`rows_left = 1`)
    check_case(
        "v33_20k_393k_scatter_alias",
        &plane_clean,
        &plane_clean_f32,
        &ragged_33,
        20_000,
        0x401,
    );
}

#[test]
fn paged_indexer_two_stage_resident_topk_bit_exact() {
    if !metal_ready() {
        return;
    }

    let heads = 4usize;
    let dim = 128usize;
    let topk = 512usize;
    let rows_per_page = 8usize;
    let scale = 1.0f32 / (dim as f32).sqrt();

    // Build a 3,840-page plane (= 30,720 blocks >= 30,600) with small integer
    // entries so 128-dim dot products are 0-ULP exact across NAX, SIMD, and CPU.
    // Includes negative blocks (ReLU-zero ties), high equal-score tie tiers,
    // and varied integer blocks across the full 30,600-block span.
    let num_pages = 3_840usize;
    let total_blocks = num_pages * rows_per_page;
    let mut rng = SplitMix(0xA110_3060_2026_0077);
    let mut plane_vals = vec![0.0f32; total_blocks * dim];
    for b in 0..total_blocks {
        let base = b * dim;
        if b.is_multiple_of(5) {
            // ReLU-zero under all-positive Q; high positive tie under all-negative Q.
            plane_vals[base..base + dim].fill(-1.0f32);
        } else if b % 37 == 3 {
            // Equal-score high tie tier across all partitions -> exercises exact
            // earliest-block-ID ascending tie-breaking across partition boundaries.
            plane_vals[base..base + dim].fill(3.0f32);
        } else if b % 29 == 7 {
            // Second equal-score tie tier right around the cutoff.
            plane_vals[base..base + dim].fill(2.0f32);
        } else {
            for slot in &mut plane_vals[base..base + dim] {
                *slot = ((rng.next_u32() % 5) as i32 - 2) as f32;
            }
        }
    }

    let plane = MxArray::from_float32(
        &plane_vals,
        &[num_pages as i64, rows_per_page as i64, dim as i64],
    )
    .unwrap()
    .astype(DType::BFloat16)
    .unwrap();
    let plane_f32 = plane.to_float32().unwrap().to_vec();

    // 4 lanes with distinct coprime page permutations (gcd(173, 3840) == 1,
    // gcd(197, 3840) == 1, gcd(211, 3840) == 1, gcd(227, 3840) == 1).
    let num_lanes = 4usize;
    let lane_strides = [173usize, 197, 211, 227];
    let mut bt_vals = vec![0i32; num_lanes * num_pages];
    for l in 0..num_lanes {
        let stride = lane_strides[l];
        let offset = l * 53 + 17;
        for p in 0..num_pages {
            bt_vals[l * num_pages + p] = ((p * stride + offset) % num_pages) as i32;
        }
    }
    let bt_1lane = MxArray::from_int32(&bt_vals[..num_pages], &[1, num_pages as i64]).unwrap();
    let bt_4lanes = MxArray::from_int32(&bt_vals, &[num_lanes as i64, num_pages as i64]).unwrap();

    let cpu_row_scores = |q_row: &[f32], lane: i32, nb: usize| -> Vec<f32> {
        let mut scores = vec![0.0f32; nb];
        if lane < 0 || (lane as usize) >= num_lanes {
            return scores;
        }
        let bt_lane = &bt_vals[(lane as usize) * num_pages..(lane as usize + 1) * num_pages];
        for (blk, slot_out) in scores.iter_mut().enumerate() {
            let phys = bt_lane[blk / rows_per_page] as usize;
            let slot = blk % rows_per_page;
            let k_off = (phys * rows_per_page + slot) * dim;
            let k = &plane_f32[k_off..k_off + dim];
            let mut s = 0.0f32;
            for h in 0..heads {
                let q = &q_row[h * dim..(h + 1) * dim];
                let mut dot = 0.0f32;
                for (&qv, &kv) in q.iter().zip(k) {
                    dot += qv * kv;
                }
                if dot > 0.0 {
                    s += dot;
                }
            }
            *slot_out = s * scale;
        }
        scores
    };

    let cpu_topk_masked = |scores: &[f32], active: &[bool], k_limit: usize| -> Vec<i32> {
        let mut items: Vec<(u32, usize)> = scores
            .iter()
            .enumerate()
            .filter(|&(b, _)| active[b])
            .map(|(b, &sc)| (indexer_score_key(sc), b))
            .collect();
        if items.len() <= k_limit {
            let mut out: Vec<i32> = items.into_iter().map(|(_, b)| b as i32).collect();
            out.sort_unstable();
            out.resize(k_limit, -1);
            return out;
        }
        items.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        let mut chosen: Vec<i32> = items[..k_limit].iter().map(|&(_, b)| b as i32).collect();
        chosen.sort_unstable();
        chosen
    };

    let make_bitmap_from_indices = |nb: usize, indices: &[usize], poison_tail: bool| -> Vec<u32> {
        let words = nb.div_ceil(32);
        let mut bm = vec![0u32; words];
        for &b in indices {
            if b < nb {
                bm[b >> 5] |= 1u32 << (b & 31);
            }
        }
        // Set all bits past `nb` in the final word to prove masking works in 2-stage `_part`.
        if poison_tail {
            let rem = nb & 31;
            if rem != 0
                && let Some(last) = bm.last_mut()
            {
                *last |= !((1u32 << rem) - 1u32);
            }
        }
        bm
    };

    let spread_indices = |nb: usize, count: usize, start_offset: usize| -> Vec<usize> {
        if count == 0 {
            return Vec::new();
        }
        let usable = nb.saturating_sub(start_offset);
        assert!(count <= usable);
        if count == usable {
            return (start_offset..nb).collect();
        }
        let mut out = Vec::with_capacity(count);
        for i in 0..count {
            let b = start_offset + (i * usable) / count;
            out.push(b);
        }
        out.sort_unstable();
        out.dedup();
        assert_eq!(out.len(), count);
        out
    };

    let build_q = |rows: usize, seed: u64, force_pattern: Option<usize>| -> (MxArray, Vec<f32>) {
        let mut qr = SplitMix(seed);
        let mut q_vals = vec![0.0f32; rows * heads * dim];
        for r in 0..rows {
            let slice = &mut q_vals[r * heads * dim..(r + 1) * heads * dim];
            let pat = force_pattern.unwrap_or(r % 4);
            match pat {
                0 => slice.fill(1.0f32),  // high equal-score ties + ReLU-zero ties
                1 => slice.fill(0.0f32),  // 100% all-zero tie row (earliest resident IDs MUST win)
                2 => slice.fill(-1.0f32), // flips -1 blocks to positive ties
                _ => {
                    for v in slice.iter_mut() {
                        *v = ((qr.next_u32() % 5) as i32 - 2) as f32;
                    }
                }
            }
        }
        let arr = MxArray::from_float32(&q_vals, &[rows as i64, heads as i64, dim as i64])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
        let host = arr.to_float32().unwrap().to_vec();
        (arr, host)
    };

    let verify_batch = |label: &str,
                        iq: &MxArray,
                        iq_f32: &[f32],
                        bt: &MxArray,
                        r2l_vals: &[i32],
                        nb_vals: &[i32],
                        res_arr: &MxArray,
                        res_flat: &[u32],
                        lane_res_words: usize, // 0 => 1D shared
                        max_blocks: usize,
                        bonus: f32| {
        let rows = nb_vals.len();
        let r2l = MxArray::from_int32(r2l_vals, &[rows as i64]).unwrap();
        let nb_arr = MxArray::from_int32(nb_vals, &[rows as i64]).unwrap();

        let (dual_res, dual_all) = km::paged_indexer_select_dual_with_bonus(
            iq, &plane, bt, &r2l, &nb_arr, res_arr, topk, max_blocks, bonus,
        )
        .unwrap()
        .unwrap_or_else(|| panic!("{label}: paged_indexer_select_dual_with_bonus returned None"));

        let res_only = km::paged_indexer_select_resident_only(
            iq, &plane, bt, &r2l, &nb_arr, res_arr, topk, max_blocks,
        )
        .unwrap()
        .unwrap_or_else(|| panic!("{label}: paged_indexer_select_resident_only returned None"));

        MxArray::eval_arrays(&[&dual_res, &dual_all, &res_only]).unwrap();
        let got_res = dual_res.to_int32().unwrap().to_vec();
        let got_all = dual_all.to_int32().unwrap().to_vec();
        let got_only = res_only.to_int32().unwrap().to_vec();

        // `select_resident_only` MUST match `select_dual_with_bonus(...).0` 100% bit-exact
        // (and `sel_res` MUST remain 100% unbiased even when `bonus > 0`).
        assert_eq!(
            got_only, got_res,
            "{label}: resident_only diverged from dual.0 (bonus={bonus})"
        );

        for r in 0..rows {
            let lane = r2l_vals[r];
            let nb = (nb_vals[r].max(0) as usize).min(max_blocks);
            let q_row = &iq_f32[r * heads * dim..(r + 1) * heads * dim];
            let raw_scores = cpu_row_scores(q_row, lane, nb);

            let lane_bm: &[u32] = if lane_res_words == 0 {
                res_flat
            } else if lane >= 0 && (lane as usize) < num_lanes {
                let l = lane as usize;
                &res_flat[l * lane_res_words..(l + 1) * lane_res_words]
            } else {
                &[]
            };
            let active_res: Vec<bool> = (0..nb)
                .map(|b| {
                    let w = b >> 5;
                    w < lane_bm.len() && ((lane_bm[w] >> (b & 31)) & 1) != 0
                })
                .collect();

            let want_res = cpu_topk_masked(&raw_scores, &active_res, topk);
            assert_eq!(
                &got_res[r * topk..(r + 1) * topk],
                want_res.as_slice(),
                "{label}: row {r} (lane={lane}, nb={nb}, bonus={bonus}) sel_res diverged from CPU ref"
            );

            let want_all = if nb <= topk {
                let mut v: Vec<i32> = (0..nb).map(|b| b as i32).collect();
                v.resize(topk, -1);
                v
            } else if bonus > 0.0 && !lane_bm.is_empty() {
                let sum_valid: f64 = raw_scores
                    .iter()
                    .filter(|s| s.is_finite())
                    .map(|&s| f64::from(s.max(0.0)))
                    .sum();
                let mean_valid = (sum_valid / (nb as f64)) as f32;
                let delta = bonus * mean_valid.max(0.1f32);
                let biased: Vec<f32> = raw_scores
                    .iter()
                    .enumerate()
                    .map(|(b, &sc)| if active_res[b] { sc + delta } else { sc })
                    .collect();
                let all_active = vec![true; nb];
                cpu_topk_masked(&biased, &all_active, topk)
            } else {
                let all_active = vec![true; nb];
                cpu_topk_masked(&raw_scores, &all_active, topk)
            };
            assert_eq!(
                &got_all[r * topk..(r + 1) * topk],
                want_all.as_slice(),
                "{label}: row {r} (lane={lane}, nb={nb}, bonus={bonus}) sel_all diverged from CPU ref"
            );
        }
    };

    // ------------------------------------------------------------------------
    // Part 1: 1D `resident_bits` across `nb = 4096` and `nb = 30600` (solo T=1
    //         AND multi-row T=4 with tie rows), covering:
    //           total_res = 0, 17, topk - 1, topk, topk + 1, ~10_000 (or ~2500 at 4096),
    //           plus single-active-partition concentration (`chunk_res = 600 > topk`
    //           in part 0 while all other partitions are empty!),
    //           and both `bonus = 0.0` and `bonus = 0.5`.
    // ------------------------------------------------------------------------
    for &nb in &[4_096usize, 30_600usize] {
        let large_res = if nb == 30_600 {
            10_000usize
        } else {
            2_500usize
        };
        let res_counts: &[(&str, Vec<usize>)] = &[
            ("res_0", Vec::new()),
            ("res_17", spread_indices(nb, 17, 37)),
            ("res_topk_m1", spread_indices(nb, topk - 1, 19)),
            ("res_topk", spread_indices(nb, topk, 13)),
            ("res_topk_p1", spread_indices(nb, topk + 1, 11)),
            ("res_large", spread_indices(nb, large_res, 5)),
            // 100% resident: forces every partition in Stage 1 into `chunk_res > topk`
            // (all 32 partitions at T=1, nb=30600) and feeds Stage 2 with the exact
            // `total_valid = num_parts * topk = 16,384` (`per == kPass1CacheElems`) boundary.
            ("res_all", (0..nb).collect()),
            // Concentrated strictly in the first 700 blocks (all inside partition 0
            // when `nb = 30_600`, or first two partitions at `nb = 4_096`):
            // exercises `chunk_res > topk` inside Stage 1 AND `total_valid == topk`
            // fast path inside Stage 2!
            ("res_part0_concentrated", (0..600).collect()),
        ];

        for (tag, indices) in res_counts {
            let bm = make_bitmap_from_indices(nb, indices, /*poison_tail=*/ true);
            let res_arr = MxArray::from_uint32(&bm, &[bm.len() as i64]).unwrap();

            for &bonus in &[0.0f32, 0.5f32] {
                // Solo decode (T = 1, SIMD score + 2-stage resident top-k with max num_parts)
                // on BOTH equal-score high ties (pat 0) and all-zero tie (pat 1).
                for &(pat_name, pat) in &[("ties", 0usize), ("allzero", 1usize)] {
                    let (iq1, iq1_f32) = build_q(1, 0x7100 + nb as u64, Some(pat));
                    verify_batch(
                        &format!("1d_t1_nb{nb}_{tag}_{pat_name}_b{bonus}"),
                        &iq1,
                        &iq1_f32,
                        &bt_1lane,
                        &[0],
                        &[nb as i32],
                        &res_arr,
                        &bm,
                        0,
                        nb,
                        bonus,
                    );
                }

                // Multi-row T = 4 (NAX score + 2-stage resident top-k, mixed tie patterns).
                let (iq4, iq4_f32) = build_q(4, 0x7200 + nb as u64, None);
                verify_batch(
                    &format!("1d_t4_nb{nb}_{tag}_b{bonus}"),
                    &iq4,
                    &iq4_f32,
                    &bt_1lane,
                    &[0, 0, 0, 0],
                    &[nb as i32; 4],
                    &res_arr,
                    &bm,
                    0,
                    nb,
                    bonus,
                );
            }
        }
    }

    // ------------------------------------------------------------------------
    // Part 2: 2D `[num_lanes, lane_res_words]` `resident_bits` at BOTH `nb = 4096`
    //         and `nb = 30600` with ragged rows (dense `nb = 0`, `250`, `512` mixed
    //         with long rows in the SAME 2-stage tile!), OOB lane IDs (`-1`, `4`),
    //         and both `bonus = 0.0` and `bonus = 0.5`.
    // ------------------------------------------------------------------------
    for &max_nb in &[4_096usize, 30_600usize] {
        let lane_res_words = max_nb.div_ceil(32);
        let lane_counts = [
            0usize,
            topk - 1,
            topk + 1,
            if max_nb == 30_600 { 10_000 } else { 2_500 },
        ];
        let mut res_2d_flat = vec![0u32; num_lanes * lane_res_words];
        for (l, &cnt) in lane_counts.iter().enumerate() {
            let bm = make_bitmap_from_indices(
                max_nb,
                &spread_indices(max_nb, cnt, 7 + l * 13),
                /*poison_tail=*/ true,
            );
            res_2d_flat[l * lane_res_words..l * lane_res_words + bm.len()].copy_from_slice(&bm);
        }
        let res_2d =
            MxArray::from_uint32(&res_2d_flat, &[num_lanes as i64, lane_res_words as i64]).unwrap();

        // Batch A: T = 8 covering all 4 lanes with ragged `nb` (dense 0, 250, 512 + full max_nb).
        let r2l_ragged = [0i32, 0, 1, 1, 2, 2, 3, 3];
        let nb_ragged = [
            max_nb as i32,
            250,
            max_nb as i32,
            512,
            max_nb as i32,
            0,
            max_nb as i32,
            max_nb as i32,
        ];
        let (iq8, iq8_f32) = build_q(8, 0x8100 + max_nb as u64, None);
        for &bonus in &[0.0f32, 0.5f32] {
            verify_batch(
                &format!("2d_t8_ragged_nb{max_nb}_b{bonus}"),
                &iq8,
                &iq8_f32,
                &bt_4lanes,
                &r2l_ragged,
                &nb_ragged,
                &res_2d,
                &res_2d_flat,
                lane_res_words,
                max_nb,
                bonus,
            );
        }

        // Batch B: T = 4 with OOB lane IDs (`-1`, `num_lanes`) alongside valid lanes
        // through the 2-stage resident kernel (verified under `MTL_SHADER_VALIDATION=1`).
        let r2l_oob = [-1i32, 2, num_lanes as i32, 3];
        let nb_oob = [max_nb as i32; 4];
        let (iq4, iq4_f32) = build_q(4, 0x8200 + max_nb as u64, None);
        for &bonus in &[0.0f32, 0.5f32] {
            verify_batch(
                &format!("2d_t4_oob_nb{max_nb}_b{bonus}"),
                &iq4,
                &iq4_f32,
                &bt_4lanes,
                &r2l_oob,
                &nb_oob,
                &res_2d,
                &res_2d_flat,
                lane_res_words,
                max_nb,
                bonus,
            );
        }
    }

    // ------------------------------------------------------------------------
    // Part 3: Short 1D `resident_bits` (`row_words < ceil(nb / 32)`) at nb = 30600
    //         to verify `eff_words = min(nb_words, row_words)` never reads past
    //         `resident_bits` under `MTL_SHADER_VALIDATION=1`.
    // ------------------------------------------------------------------------
    {
        let nb = 30_600usize;
        let short_blocks = 1_200usize; // 38 words << 957 words
        let bm_short = make_bitmap_from_indices(short_blocks, &(0..700).collect::<Vec<_>>(), false);
        let res_short = MxArray::from_uint32(&bm_short, &[bm_short.len() as i64]).unwrap();
        let (iq1, iq1_f32) = build_q(1, 0x8300, Some(0));
        verify_batch(
            "1d_short_bitmap_nb30600",
            &iq1,
            &iq1_f32,
            &bt_1lane,
            &[0],
            &[nb as i32],
            &res_short,
            &bm_short,
            0,
            nb,
            0.5,
        );
    }

    // ------------------------------------------------------------------------
    // Part 4: Prefill-sized tile (`T = 40 > 32`, `nb = 30_600 > 8_192`) to
    //         exercise the non-decode (`is_decode_tile == false`) 2-stage
    //         resident top-k path alongside NAX m16 scoring.
    // ------------------------------------------------------------------------
    {
        let nb = 30_600usize;
        let t = 40usize;
        let bm = make_bitmap_from_indices(nb, &spread_indices(nb, 10_000, 3), true);
        let res_arr = MxArray::from_uint32(&bm, &[bm.len() as i64]).unwrap();
        let (iq40, iq40_f32) = build_q(t, 0x8400, None);
        let r2l_40 = vec![0i32; t];
        let mut nb_40 = vec![nb as i32; t];
        nb_40[0] = 250; // ragged dense row inside prefill 2-stage tile
        nb_40[17] = 512;
        verify_batch(
            "1d_t40_prefill_nb30600_b0",
            &iq40,
            &iq40_f32,
            &bt_1lane,
            &r2l_40,
            &nb_40,
            &res_arr,
            &bm,
            0,
            nb,
            0.0,
        );
        verify_batch(
            "1d_t40_prefill_nb30600_b0.5",
            &iq40,
            &iq40_f32,
            &bt_1lane,
            &r2l_40,
            &nb_40,
            &res_arr,
            &bm,
            0,
            nb,
            0.5,
        );
    }
}

// ============================================================================
// Area 2: `qwen4_moe_router_proj_f32_m16` parity across `M = 1..=17`
// ============================================================================

/// Exact CPU reference matching `qwen4_moe_router_proj_f32[_m16]` +
/// `qwen4_moe_route_select_impl`: FP32 matmul -> BF16 logit cast -> FP32
/// softmax -> BF16 prob rounding -> `(bf16_prob desc, e desc)` top-k placed in
/// ascending order (`slot = top_k - 1 - i`) -> sequential BF16 normalization.
fn cpu_router_ref(
    x_f32: &[f32],
    gate_w_f32: &[f32],
    shared_w_f32: &[f32],
    m: usize,
    e: usize,
    k: usize,
    top_k: usize,
) -> (Vec<u32>, Vec<f32>, Vec<f32>) {
    let mut out_ids = Vec::with_capacity(m * top_k);
    let mut out_scores = Vec::with_capacity(m * top_k);
    let mut out_shared = Vec::with_capacity(m);

    for r in 0..m {
        let xr = &x_f32[r * k..(r + 1) * k];
        let mut shared_acc = 0.0f32;
        for (&xv, &sv) in xr.iter().zip(shared_w_f32) {
            shared_acc += xv * sv;
        }
        out_shared.push(shared_acc);

        let mut logits = Vec::with_capacity(e);
        let mut max_v = f32::NEG_INFINITY;
        for exp in 0..e {
            let wr = &gate_w_f32[exp * k..(exp + 1) * k];
            let mut acc = 0.0f32;
            for (&xv, &wv) in xr.iter().zip(wr) {
                acc += xv * wv;
            }
            let v = half::bf16::from_f32(acc).to_f32();
            max_v = max_v.max(v);
            logits.push(v);
        }

        let mut exps = Vec::with_capacity(e);
        let mut denom = 0.0f32;
        for &v in &logits {
            let ev = (v - max_v).exp();
            denom += ev;
            exps.push(ev);
        }
        let inv = 1.0f32 / denom;
        let mut keys: Vec<(u16, usize)> = exps
            .iter()
            .enumerate()
            .map(|(exp, &ev)| (half::bf16::from_f32(ev * inv).to_bits() & 0x7FFF, exp))
            .collect();
        keys.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| b.1.cmp(&a.1)));
        let top = &keys[..top_k];

        // Ascending slot order: `slot = top_k - 1 - i`.
        let mut ids_row = vec![0u32; top_k];
        let mut sel_bf16 = vec![half::bf16::from_f32(0.0); top_k];
        for (i, &(bits, exp)) in top.iter().enumerate() {
            let slot = top_k - 1 - i;
            ids_row[slot] = exp as u32;
            sel_bf16[slot] = half::bf16::from_bits(bits);
        }
        let mut norm = half::bf16::from_f32(0.0);
        for &p in &sel_bf16 {
            norm = half::bf16::from_f32(p.to_f32() + norm.to_f32());
        }
        out_ids.extend_from_slice(&ids_row);
        for &p in &sel_bf16 {
            let sc = half::bf16::from_f32(p.to_f32() / norm.to_f32()).to_f32();
            out_scores.push(sc);
        }
    }
    (out_ids, out_scores, out_shared)
}

#[test]
fn moe_router_proj_f32_m16_parity_across_m_boundaries() {
    if !metal_ready() {
        return;
    }

    let check_config = |label: &str,
                        e: usize,
                        h: usize,
                        top_k: usize,
                        ms: &[usize],
                        exact_int: bool| {
        let max_m = *ms.iter().max().unwrap();
        let mut rng = SplitMix(0xB200_0000 ^ (e as u64) ^ ((h as u64) << 16) ^ (exact_int as u64));

        // Build BF16 `x [1, max_m, h]`, `gate_w [e, h]`, `shared_w [1, h]`.
        let mut x_vals = Vec::with_capacity(max_m * h);
        for _ in 0..max_m {
            for c in 0..h {
                if exact_int {
                    if c == 0 {
                        x_vals.push(1.0);
                    } else {
                        x_vals.push(((rng.next_u32() % 3) as i32 - 1) as f32 * 0.25);
                    }
                } else {
                    x_vals.push(rng.f32(0.35));
                }
            }
        }
        let mut gw_vals = Vec::with_capacity(e * h);
        for exp in 0..e {
            for c in 0..h {
                let v = if exact_int {
                    if c == 0 {
                        if exp < top_k {
                            2.0 + 0.5 * (exp as f32)
                        } else {
                            -2.0
                        }
                    } else if c < 16 {
                        ((rng.next_u32() % 3) as i32 - 1) as f32 * 0.25
                    } else {
                        0.0
                    }
                } else {
                    rng.f32(0.15)
                };
                gw_vals.push(v);
            }
        }
        let sw_vals: Vec<f32> = (0..h)
            .map(|c| {
                if exact_int {
                    if c < 16 { 0.5 } else { 0.0 }
                } else {
                    rng.f32(0.2)
                }
            })
            .collect();

        let x_all = MxArray::from_float32(&x_vals, &[1, max_m as i64, h as i64])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
        let gw = MxArray::from_float32(&gw_vals, &[e as i64, h as i64])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
        let sw = MxArray::from_float32(&sw_vals, &[1, h as i64])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();

        let x_all_f32 = x_all.to_float32().unwrap().to_vec();
        let gw_f32 = gw.to_float32().unwrap().to_vec();
        let sw_f32 = sw.to_float32().unwrap().to_vec();

        // 1. Per-row M = 1 baseline (`qwen4_moe_router_proj_f32`): m16 MUST be
        //    0-ULP bit-exact with M = 1 across every single row.
        let mut m1_ids = Vec::with_capacity(max_m * top_k);
        let mut m1_scores = Vec::with_capacity(max_m * top_k);
        let mut m1_shared = Vec::with_capacity(max_m);
        for r in 0..max_m {
            let xr = x_all.slice_axis(1, r as i64, (r + 1) as i64).unwrap();
            let (ids, sc, sg) = km::fused_router(&xr, &gw, &sw, top_k)
                .unwrap()
                .unwrap_or_else(|| panic!("{label}: fused_router M=1 declined"));
            m1_ids.extend_from_slice(&ids.to_uint32().unwrap());
            m1_scores.extend_from_slice(&sc.to_float32().unwrap());
            m1_shared.extend_from_slice(&sg.to_float32().unwrap());
        }

        // 2. CPU FP32 matmul reference for all `max_m` rows.
        let (ref_ids, ref_scores, ref_shared_f32) =
            cpu_router_ref(&x_all_f32, &gw_f32, &sw_f32, max_m, e, h, top_k);

        for &m in ms {
            let xm = x_all.slice_axis(1, 0, m as i64).unwrap();
            let (ids, sc, sg) = km::fused_router(&xm, &gw, &sw, top_k)
                .unwrap()
                .unwrap_or_else(|| panic!("{label}: fused_router M={m} declined"));
            assert_eq!(*ids.shape().unwrap(), [1, m as i64, top_k as i64]);
            assert_eq!(*sc.shape().unwrap(), [1, m as i64, top_k as i64]);
            assert_eq!(*sg.shape().unwrap(), [1, m as i64, 1]);

            let got_ids = ids.to_uint32().unwrap().to_vec();
            let got_scores = sc.to_float32().unwrap().to_vec();
            let got_shared = sg.to_float32().unwrap().to_vec();

            // 0-ULP bit-exact vs M = 1 across M = 1, 7, 8, 9, 12, 16, 17!
            assert_eq!(
                got_ids,
                m1_ids[..m * top_k],
                "{label} M={m}: ids diverged from M=1 baseline"
            );
            assert_bits_eq(
                &format!("{label} M={m}: scores vs M=1"),
                &got_scores,
                &m1_scores[..m * top_k],
            );
            assert_bits_eq(
                &format!("{label} M={m}: shared_gate vs M=1"),
                &got_shared,
                &m1_shared[..m],
            );

            // Parity against CPU FP32 matmul reference.
            for r in 0..m {
                let got_sg = got_shared[r];
                let ref_sg = ref_shared_f32[r];
                if exact_int {
                    assert!(
                        (got_sg - ref_sg).abs() <= 1e-5,
                        "{label} M={m} row={r}: exact shared_gate got={got_sg} want={ref_sg}"
                    );
                } else {
                    let ref_bf16 = half::bf16::from_f32(ref_sg).to_f32();
                    let ulp_tol = (ref_bf16.abs() * (1.0 / 64.0)).max(1e-5);
                    assert!(
                        (got_sg - ref_bf16).abs() <= ulp_tol,
                        "{label} M={m} row={r}: shared_gate got={got_sg} ref_bf16={ref_bf16} ref_f32={ref_sg}"
                    );
                }
            }
            if exact_int {
                assert_eq!(
                    got_ids,
                    ref_ids[..m * top_k],
                    "{label} M={m}: exact-int ids diverged from CPU FP32 ref"
                );
                for (i, (&g, &w)) in got_scores.iter().zip(&ref_scores[..m * top_k]).enumerate() {
                    let tol = (w.abs() * (1.0 / 64.0)).max(1e-5);
                    assert!(
                        (g - w).abs() <= tol,
                        "{label} M={m} score[{i}]: got={g} want={w}"
                    );
                }
            } else {
                // Verify scores are valid probability distributions and every
                // selected expert's CPU FP32 logit matches the CPU top-k cutoff
                // (avoids flaky 1-ULP `metal::fast::exp` vs `f32::exp` tie flips
                // on dense random logits while `exact_int` enforces strict IDs).
                for r in 0..m {
                    let got_sum: f32 = got_scores[r * top_k..(r + 1) * top_k].iter().sum();
                    assert!(
                        (got_sum - 1.0).abs() < 0.05,
                        "{label} M={m} row={r}: normalized top-k scores sum={got_sum}"
                    );
                    let xr = &x_all_f32[r * h..(r + 1) * h];
                    let cpu_logit = |exp: usize| -> f32 {
                        let wr = &gw_f32[exp * h..(exp + 1) * h];
                        let mut acc = 0.0f32;
                        for (&xv, &wv) in xr.iter().zip(wr) {
                            acc += xv * wv;
                        }
                        acc
                    };
                    let ref_row_ids = &ref_ids[r * top_k..(r + 1) * top_k];
                    let got_row_ids = &got_ids[r * top_k..(r + 1) * top_k];
                    let cutoff = cpu_logit(ref_row_ids[0] as usize);
                    for &exp in got_row_ids {
                        let lv = cpu_logit(exp as usize);
                        assert!(
                            lv + 2e-2 >= cutoff,
                            "{label} M={m} row={r}: selected expert {exp} logit {lv} fell below CPU top-k cutoff {cutoff}"
                        );
                    }
                }
            }
        }
    };

    // Main 35B-A3B geometry (`E = 256, H = 2048, top_k = 8`) across M = 1..=17,
    // crossing both `8 -> 9` (proj_f32 -> proj_f32_m16) and `16 -> 17` (2nd tile).
    let ms_full = [1usize, 7, 8, 9, 12, 16, 17];
    check_config("e256_h2048_exact", 256, 2048, 8, &ms_full, true);
    check_config("e256_h2048_rand", 256, 2048, 8, &ms_full, false);
    // Secondary E = 512 geometry (`H = 256, top_k = 10`) across boundary M values.
    check_config("e512_h256_rand", 512, 256, 10, &[8, 9, 16, 17], false);
}

// ============================================================================
// Area 3: `qwen4_moe_plan_m16_split` (`MLX_QWEN4_MOE_SPLIT=1` vs `0`) parity
// ============================================================================

const MOE_SPLIT_CHILD_OUT_ENV: &str = "MLX_LONGCTX_MOE_SPLIT_CHILD_OUT";

fn make_kquant_or_affine_bank(
    experts: usize,
    n: usize,
    k: usize,
    mode: &str,
    rng: &mut SplitMix,
) -> Arc<Weight> {
    let total_rows = experts * n;
    let (bits, group) = match mode {
        "q4k" => (4usize, 32i32),
        "q6k" => (6usize, 16i32),
        "affine" => (8usize, 32i32),
        other => panic!("unsupported test bank mode {other}"),
    };
    let w_cols = k * bits / 32;
    let words: Vec<u32> = (0..total_rows * w_cols).map(|_| rng.next_u32()).collect();
    let target_std = 1.0 / (k as f32).sqrt();
    let q_std = ((1u32 << bits) as f32) / 3.464;
    let q_mid = ((1u32 << bits) - 1) as f32 * 0.5;

    let (scales, biases) = match mode {
        "affine" => {
            let base_s = target_std / q_std;
            let mut s_vals = Vec::with_capacity(total_rows * (k / 32));
            let mut b_vals = Vec::with_capacity(total_rows * (k / 32));
            for _ in 0..total_rows * (k / 32) {
                let s = base_s * (0.5 + (rng.next_u32() % 100) as f32 / 100.0);
                let sf = half::f16::from_f32(s);
                let bf = half::f16::from_f32(-sf.to_f32() * q_mid);
                s_vals.push(sf.to_bits());
                b_vals.push(bf.to_bits());
            }
            (
                MxArray::from_float16(&s_vals, &[total_rows as i64, (k / 32) as i64]).unwrap(),
                MxArray::from_float16(&b_vals, &[total_rows as i64, (k / 32) as i64]).unwrap(),
            )
        }
        "q4k" => {
            let base_d = target_std / (q_std * 8.0);
            let mut sm_vals = Vec::with_capacity(total_rows * (k / 16));
            for _ in 0..total_rows * (k / 32) {
                let sc = (rng.next_u32() % 15 + 1) as u8;
                sm_vals.push(sc);
                sm_vals.push(sc);
            }
            let mut dm_vals = Vec::with_capacity(total_rows * (k / 128));
            for _ in 0..total_rows * (k / 256) {
                let d = base_d * (0.5 + (rng.next_u32() % 100) as f32 / 100.0);
                let df = half::f16::from_f32(d);
                let dmin = half::f16::from_f32(df.to_f32() * q_mid);
                dm_vals.push(df.to_bits());
                dm_vals.push(dmin.to_bits());
            }
            (
                MxArray::from_uint8(&sm_vals, &[total_rows as i64, (k / 16) as i64]).unwrap(),
                MxArray::from_float16(&dm_vals, &[total_rows as i64, (k / 128) as i64]).unwrap(),
            )
        }
        "q6k" => {
            let base_d = target_std / (q_std * 8.0);
            let sc_vals: Vec<i8> = (0..total_rows * (k / 16))
                .map(|_| {
                    let raw = (rng.next_u32() % 31) as i8 - 15;
                    if raw == 0 { 1 } else { raw }
                })
                .collect();
            let d_vals: Vec<u16> = (0..total_rows * (k / 256))
                .map(|_| {
                    let d = base_d * (0.5 + (rng.next_u32() % 100) as f32 / 100.0);
                    half::f16::from_f32(d).to_bits()
                })
                .collect();
            (
                MxArray::from_int8(&sc_vals, &[total_rows as i64, (k / 16) as i64]).unwrap(),
                MxArray::from_float16(&d_vals, &[total_rows as i64, (k / 256) as i64]).unwrap(),
            )
        }
        _ => unreachable!(),
    };

    Arc::new(Weight {
        values: MxArray::from_uint32(&words, &[total_rows as i64, w_cols as i64]).unwrap(),
        dense_bf16: None,
        scales: Some(scales),
        biases: Some(biases),
        group,
        bits: bits as i32,
        mode: mode.into(),
        q8_symmetric_128: false,
        qlinear: None,
    })
}

fn tile_kquant_bank_3d(bank: &Weight, experts: usize, n: usize, k: usize) -> Arc<Weight> {
    let tiles = (experts * n / 64) as i64;
    let bits = bank.bits as i64;
    let b_per_sb = if bank.mode == "q6k" { 1i64 } else { 2i64 };
    let values = mlx_core::models::quant_dispatch::kquant_tile_rows(&bank.values, bits)
        .unwrap()
        .reshape(&[tiles, (k / 32) as i64, 64 * bits])
        .unwrap();
    let scales =
        mlx_core::models::quant_dispatch::kquant_tile_rows(bank.scales.as_ref().unwrap(), 16)
            .unwrap()
            .reshape(&[tiles, (k / 256) as i64, 64 * 16])
            .unwrap();
    let biases =
        mlx_core::models::quant_dispatch::kquant_tile_rows(bank.biases.as_ref().unwrap(), b_per_sb)
            .unwrap()
            .reshape(&[tiles, (k / 256) as i64, 64 * b_per_sb])
            .unwrap();
    Arc::new(Weight {
        values,
        dense_bf16: None,
        scales: Some(scales),
        biases: Some(biases),
        group: bank.group,
        bits: bank.bits,
        mode: bank.mode.clone(),
        q8_symmetric_128: false,
        qlinear: None,
    })
}

fn run_grouped_moe_22(
    x: &MxArray,
    ids: &MxArray,
    scores: &MxArray,
    routed: &[Arc<Weight>; 3],
    shared: &[Arc<Weight>; 3],
    shared_gate: &MxArray,
) -> MxArray {
    let [rg, ru, rd] = routed;
    let [sg, su, sd] = shared;
    let inputs: [&MxArray; 22] = [
        x,
        ids,
        scores,
        &rg.values,
        rg.scales.as_ref().unwrap(),
        rg.biases.as_ref().unwrap(),
        &ru.values,
        ru.scales.as_ref().unwrap(),
        ru.biases.as_ref().unwrap(),
        &rd.values,
        rd.scales.as_ref().unwrap(),
        rd.biases.as_ref().unwrap(),
        &sg.values,
        sg.scales.as_ref().unwrap(),
        sg.biases.as_ref().unwrap(),
        &su.values,
        su.scales.as_ref().unwrap(),
        su.biases.as_ref().unwrap(),
        &sd.values,
        sd.scales.as_ref().unwrap(),
        sd.biases.as_ref().unwrap(),
        shared_gate,
    ];
    km::grouped_moe(&inputs)
        .unwrap()
        .expect("grouped_moe must admit K-quant Q4K/Q6K MoE at M=1..=19")
}

#[derive(Clone, Copy)]
enum SplitPattern {
    /// All active routed experts hit `M >= 4` times (`n_light == 0`, M <= 16).
    AllHeavy,
    /// Every routed expert hit `<= 3` times (`routed_heavy == 0`; at M=17,19
    /// the 2nd shared tile also has `live = 1, 3 <= 3`).
    RoutedAllLight,
    /// Mix of hot (all M rows — splits 16+1..3 at M=17,19), exact boundary 4
    /// (heavy), exact boundary 3 (light), 2 (light), 1 (light), + sentinel `E`.
    MixedWithSentinel,
}

fn build_moe_split_cases() -> Vec<(String, bool, usize, SplitPattern, bool)> {
    // (label, tiled64, m, pattern, expect_zero_ulp_split_vs_nonsplit)
    let mut cases = Vec::new();
    for tiled64 in [false, true] {
        let tag = if tiled64 { "t64" } else { "rm" };
        for m in [4usize, 6, 8, 12, 16] {
            cases.push((
                format!("{tag}_all_heavy_m{m}"),
                tiled64,
                m,
                SplitPattern::AllHeavy,
                true,
            ));
        }
        for m in [4usize, 6, 8, 12, 16, 17, 19] {
            cases.push((
                format!("{tag}_routed_light_m{m}"),
                tiled64,
                m,
                SplitPattern::RoutedAllLight,
                false,
            ));
            cases.push((
                format!("{tag}_mixed_m{m}"),
                tiled64,
                m,
                SplitPattern::MixedWithSentinel,
                false,
            ));
        }
    }
    cases
}

fn run_moe_split_matrix() -> Vec<Vec<f32>> {
    // K-quant down (`q6k`) guarantees `nax_min_rows = 4` so M = 4..=19 ALL
    // dispatch `use_m16_nax` and `qwen4_moe_plan_m16_split` (when SPLIT=1).
    const H: usize = 256;
    const I: usize = 256;
    const E: usize = 64;
    const TOP_K: usize = 8;

    let mut rng = SplitMix(0x5A17_0016_2026_0003);
    let rm_routed = [
        make_kquant_or_affine_bank(E, I, H, "q4k", &mut rng),
        make_kquant_or_affine_bank(E, I, H, "q4k", &mut rng),
        make_kquant_or_affine_bank(E, H, I, "q6k", &mut rng),
    ];
    let t64_routed = [
        tile_kquant_bank_3d(&rm_routed[0], E, I, H),
        tile_kquant_bank_3d(&rm_routed[1], E, I, H),
        tile_kquant_bank_3d(&rm_routed[2], E, H, I),
    ];
    let shared = [
        make_kquant_or_affine_bank(1, I, H, "affine", &mut rng),
        make_kquant_or_affine_bank(1, I, H, "affine", &mut rng),
        make_kquant_or_affine_bank(1, H, I, "affine", &mut rng),
    ];

    let cases = build_moe_split_cases();
    let mut outputs = Vec::with_capacity(cases.len());

    for (label, tiled64, m, pattern, _) in &cases {
        let banks = if *tiled64 { &t64_routed } else { &rm_routed };
        let x_vals: Vec<f32> = (0..m * H).map(|_| rng.f32(0.8)).collect();
        let x = MxArray::from_float32(&x_vals, &[1, *m as i64, H as i64])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
        let score_vals: Vec<f32> = (0..m * TOP_K)
            .map(|_| (rng.next_u32() % 19 + 1) as f32 * 0.01)
            .collect();
        let scores = MxArray::from_float32(&score_vals, &[1, *m as i64, TOP_K as i64]).unwrap();
        let gate_vals: Vec<f32> = (0..*m).map(|_| rng.f32(2.0)).collect();
        let shared_gate = MxArray::from_float32(&gate_vals, &[1, *m as i64, 1])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();

        let mut selected = vec![0u32; m * TOP_K];
        match pattern {
            SplitPattern::AllHeavy => {
                for row_slots in selected.chunks_mut(TOP_K) {
                    for (slot, dst) in row_slots.iter_mut().enumerate() {
                        *dst = slot as u32;
                    }
                }
            }
            SplitPattern::RoutedAllLight => {
                // 19 * 8 = 152 <= 64 * 3 = 192 -> every routed expert hit <= 3 times.
                for (idx, dst) in selected.iter_mut().enumerate() {
                    *dst = (idx % E) as u32;
                }
            }
            SplitPattern::MixedWithSentinel => {
                for (row, s) in selected.chunks_mut(TOP_K).enumerate() {
                    s[0] = 0; // M hits (splits 16 heavy + 1..3 light at M=17,19)
                    s[1] = if row < 4 { 1 } else { (5 + row) as u32 }; // exact 4 hits (heavy)
                    s[2] = if row < 3 { 2 } else { (24 + row) as u32 }; // exact 3 hits (light)
                    s[3] = if row < 2 { 3 } else { (43 + row) as u32 }; // 2 hits (light)
                    s[4] = if row == 0 {
                        4 // 1 hit (light)
                    } else {
                        let mut cand = (5 + (row * 7) % 59) as u32;
                        while s[..4].contains(&cand) {
                            cand = 5 + ((cand - 5 + 1) % 59);
                        }
                        cand
                    };
                    for slot in 5..TOP_K {
                        let mut cand = (5 + (row * 7 + slot * 11) % 59) as u32;
                        while s[..slot].contains(&cand) {
                            cand = 5 + ((cand - 5 + 1) % 59);
                        }
                        s[slot] = cand;
                    }
                }
                // Row 1 last slot carries missing-slot sentinel `E`.
                selected[TOP_K + TOP_K - 1] = E as u32;
            }
        }
        let ids = MxArray::from_uint32(&selected, &[(m * TOP_K) as i64]).unwrap();

        let out = run_grouped_moe_22(&x, &ids, &scores, banks, &shared, &shared_gate);
        assert_eq!(*out.shape().unwrap(), [1, *m as i64, H as i64]);
        assert_eq!(out.dtype().unwrap(), DType::BFloat16);
        let got = f32s(&out);

        // Validate against per-row M = 1 reference in this same process.
        let mut ref_m1 = Vec::with_capacity(m * H);
        for row in 0..*m {
            let xr = x.slice_axis(1, row as i64, (row + 1) as i64).unwrap();
            let idr =
                MxArray::from_uint32(&selected[row * TOP_K..(row + 1) * TOP_K], &[TOP_K as i64])
                    .unwrap();
            let scr = scores.slice_axis(1, row as i64, (row + 1) as i64).unwrap();
            let sgr = shared_gate
                .slice_axis(1, row as i64, (row + 1) as i64)
                .unwrap();
            let y1 = run_grouped_moe_22(&xr, &idr, &scr, banks, &shared, &sgr);
            ref_m1.extend_from_slice(&f32s(&y1));
        }
        let (rel, max_abs) = rel_l2(&got, &ref_m1);
        let max_mag = ref_m1.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
        let tol = (max_mag * 0.025).max(0.0625);
        assert!(
            max_abs <= tol && rel < 0.02,
            "{label}: grouped_moe diverged from M=1 ref: rel_l2={rel:.5} max_abs={max_abs:.5} tol={tol:.5}"
        );
        outputs.push(got);
    }
    outputs
}

fn write_f32_matrix(path: &Path, rows: &[Vec<f32>]) {
    let mut bytes = Vec::new();
    for row in rows {
        bytes.extend_from_slice(&(row.len() as u64).to_le_bytes());
        for &v in row {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
    }
    std::fs::write(path, bytes).unwrap();
}

fn read_f32_matrix(path: &Path) -> Vec<Vec<f32>> {
    let data = std::fs::read(path).unwrap();
    let mut off = 0usize;
    let mut rows = Vec::new();
    while off < data.len() {
        let len = u64::from_le_bytes(data[off..off + 8].try_into().unwrap()) as usize;
        off += 8;
        let mut row = Vec::with_capacity(len);
        for _ in 0..len {
            row.push(f32::from_le_bytes(data[off..off + 4].try_into().unwrap()));
            off += 4;
        }
        rows.push(row);
    }
    rows
}

#[test]
fn moe_plan_m16_split_matches_nonsplit_and_reference() {
    if !metal_ready() {
        return;
    }

    // `MLX_QWEN4_MOE_SPLIT` is cached once in a C++ `static const bool`, so
    // the parent spawns two child processes with `=1` and `=0` respectively.
    if let Some(out_path) = std::env::var_os(MOE_SPLIT_CHILD_OUT_ENV) {
        let outputs = run_moe_split_matrix();
        write_f32_matrix(Path::new(&out_path), &outputs);
        return;
    }

    let tmp = TempDir::new("qwen4-moe-split-parity");
    let exe = std::env::current_exe().unwrap();
    let split_path = tmp.path().join("split1.bin");
    let nonsplit_path = tmp.path().join("split0.bin");

    for (val, path) in [("1", &split_path), ("0", &nonsplit_path)] {
        let output = Command::new(&exe)
            .args([
                "--exact",
                "longctx_opt_tests::moe_plan_m16_split_matches_nonsplit_and_reference",
                "--nocapture",
            ])
            .env("MLX_QWEN4_MOE_SPLIT", val)
            .env(MOE_SPLIT_CHILD_OUT_ENV, path)
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "child MLX_QWEN4_MOE_SPLIT={val} failed:\nstdout:\n{}\nstderr:\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
    }

    let split_out = read_f32_matrix(&split_path);
    let nonsplit_out = read_f32_matrix(&nonsplit_path);
    let cases = build_moe_split_cases();
    assert_eq!(split_out.len(), cases.len());
    assert_eq!(nonsplit_out.len(), cases.len());

    for (idx, (label, _, _, _, expect_zero_ulp)) in cases.iter().enumerate() {
        let a = &split_out[idx];
        let b = &nonsplit_out[idx];
        if *expect_zero_ulp {
            assert_bits_eq(&format!("{label}: SPLIT=1 vs SPLIT=0 (n_light==0)"), a, b);
        } else {
            let (rel, max_abs) = rel_l2(a, b);
            let max_mag = b.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
            let tol = (max_mag * 0.025).max(0.0625);
            assert!(
                max_abs <= tol && rel < 0.02,
                "{label}: SPLIT=1 vs SPLIT=0 diverged: rel_l2={rel:.5} max_abs={max_abs:.5} tol={tol:.5}"
            );
        }
    }
}

// ============================================================================
// Area 4: `block_indexer_k_pool_store_tail` 0-ULP bit-exact parity
// ============================================================================

fn ffi_block_indexer_k_pool_store(
    k_rows: &MxArray,
    row_indices: Option<&MxArray>,
    k_norm_w: &MxArray,
    block_start_pos: Option<&MxArray>,
    cos_tbl: Option<&MxArray>,
    sin_tbl: Option<&MxArray>,
    block_slots: Option<&MxArray>,
    index_plane: Option<&MxArray>,
    num_blocks: usize,
    ratio: usize,
    base_pos: i32,
    rope_dims: usize,
    rope_theta: f32,
    eps: f32,
    weight_offset: f32,
    emit_keys: bool,
) -> Option<(Option<MxArray>, Option<MxArray>)> {
    let mut out_keys_raw = std::ptr::null_mut();
    let mut out_plane_raw = std::ptr::null_mut();
    let ok = unsafe {
        mlx_sys::mlx_qwen4_block_indexer_k_pool_store(
            k_rows.as_raw_ptr(),
            row_indices.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr),
            k_norm_w.as_raw_ptr(),
            block_start_pos.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr),
            cos_tbl.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr),
            sin_tbl.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr),
            block_slots.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr),
            index_plane.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr),
            num_blocks as i32,
            ratio as i32,
            base_pos,
            rope_dims as i32,
            rope_theta,
            eps,
            weight_offset,
            if emit_keys {
                &mut out_keys_raw
            } else {
                std::ptr::null_mut()
            },
            if index_plane.is_some() {
                &mut out_plane_raw
            } else {
                std::ptr::null_mut()
            },
        )
    };
    if !ok {
        return None;
    }
    let keys = emit_keys
        .then(|| MxArray::from_handle(out_keys_raw, "block_indexer_k_pool_store keys").unwrap());
    let plane = index_plane
        .is_some()
        .then(|| MxArray::from_handle(out_plane_raw, "block_indexer_k_pool_store plane").unwrap());
    Some((keys, plane))
}

fn ffi_block_indexer_k_pool_store_tail(
    k_rows: &MxArray,
    tail: &[&MxArray],
    tail_len_override: Option<i32>,
    row_indices: Option<&MxArray>,
    k_norm_w: &MxArray,
    block_start_pos: Option<&MxArray>,
    cos_tbl: Option<&MxArray>,
    sin_tbl: Option<&MxArray>,
    block_slots: Option<&MxArray>,
    index_plane: Option<&MxArray>,
    num_blocks: usize,
    ratio: usize,
    base_pos: i32,
    rope_dims: usize,
    rope_theta: f32,
    eps: f32,
    weight_offset: f32,
    emit_keys: bool,
) -> Option<(Option<MxArray>, Option<MxArray>)> {
    let mut out_keys_raw = std::ptr::null_mut();
    let mut out_plane_raw = std::ptr::null_mut();
    let tail_len = tail_len_override.unwrap_or(tail.len() as i32);
    let ptr = |i: usize| tail.get(i).map_or(std::ptr::null_mut(), |a| a.as_raw_ptr());
    let ok = unsafe {
        mlx_sys::mlx_qwen4_block_indexer_k_pool_store_tail(
            k_rows.as_raw_ptr(),
            ptr(0),
            ptr(1),
            ptr(2),
            tail_len,
            row_indices.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr),
            k_norm_w.as_raw_ptr(),
            block_start_pos.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr),
            cos_tbl.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr),
            sin_tbl.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr),
            block_slots.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr),
            index_plane.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr),
            num_blocks as i32,
            ratio as i32,
            base_pos,
            rope_dims as i32,
            rope_theta,
            eps,
            weight_offset,
            if emit_keys {
                &mut out_keys_raw
            } else {
                std::ptr::null_mut()
            },
            if index_plane.is_some() {
                &mut out_plane_raw
            } else {
                std::ptr::null_mut()
            },
        )
    };
    if !ok {
        return None;
    }
    let keys = emit_keys.then(|| {
        MxArray::from_handle(out_keys_raw, "block_indexer_k_pool_store_tail keys").unwrap()
    });
    let plane = index_plane.is_some().then(|| {
        MxArray::from_handle(out_plane_raw, "block_indexer_k_pool_store_tail plane").unwrap()
    });
    Some((keys, plane))
}

#[test]
fn block_indexer_k_pool_store_tail_zero_ulp_parity() {
    if !metal_ready() {
        return;
    }

    let head_dim = 128usize;
    let ratio = 4usize;
    let rope_dims = 64usize;
    let rope_theta = 1_000_000.0f32;
    let eps = 1e-6f32;
    let weight_offset = 0.0f32;
    let num_pages = 8usize;
    let rows_per_page = 8usize;

    let mut rng = SplitMix(0x7A11_5704_2026_0004);
    let k_norm_vals: Vec<f32> = (0..head_dim).map(|_| 1.0 + rng.f32(0.15)).collect();
    let k_norm_w = MxArray::from_float32(&k_norm_vals, &[head_dim as i64]).unwrap();

    // Non-zero sentinel plane values so untouched slots must stay bit-exact.
    let plane_init_vals: Vec<f32> = (0..num_pages * rows_per_page * head_dim)
        .map(|i| 0.25 + ((i % 13) as f32) * 0.03125)
        .collect();
    let fresh_plane = || {
        let p = MxArray::from_float32(
            &plane_init_vals,
            &[num_pages as i64, rows_per_page as i64, head_dim as i64],
        )
        .unwrap()
        .astype(DType::BFloat16)
        .unwrap();
        p.eval();
        p
    };

    for tail_len in 0usize..=3 {
        let k_rows_count = 16usize;
        let k_vals: Vec<f32> = (0..k_rows_count * head_dim).map(|_| rng.f32(0.6)).collect();
        let k_rows = MxArray::from_float32(&k_vals, &[k_rows_count as i64, head_dim as i64])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
        let tail_owned: Vec<MxArray> = (0..tail_len)
            .map(|_| {
                let v: Vec<f32> = (0..head_dim).map(|_| rng.f32(0.6)).collect();
                MxArray::from_float32(&v, &[1, head_dim as i64])
                    .unwrap()
                    .astype(DType::BFloat16)
                    .unwrap()
            })
            .collect();
        let tail_refs: Vec<&MxArray> = tail_owned.iter().collect();

        // Build reference concatenated input: `[tail0, ..., k_rows]`.
        let combined_ref = if tail_len == 0 {
            k_rows.clone()
        } else {
            let mut parts: Vec<&MxArray> = tail_refs.clone();
            parts.push(&k_rows);
            MxArray::concatenate_many(parts, Some(0)).unwrap()
        };

        // 1. Contiguous commit (`row_indices = None`), both `i32` and `i64`
        //    slots, base_pos shift, and `emit_keys = true/false`.
        let num_blocks_contig = (tail_len + k_rows_count) / ratio;
        let slot_vals_i32: Vec<i32> = (0..num_blocks_contig)
            .map(|b| ((b * 7 + 5) % (num_pages * rows_per_page)) as i32)
            .collect();
        let slots_i32 = MxArray::from_int32(&slot_vals_i32, &[num_blocks_contig as i64]).unwrap();
        let slot_vals_i64: Vec<i64> = slot_vals_i32.iter().map(|&s| i64::from(s)).collect();
        let slots_i64 = MxArray::from_int64(&slot_vals_i64, &[num_blocks_contig as i64]).unwrap();

        for (slot_tag, slots) in [("i32", &slots_i32), ("i64", &slots_i64)] {
            for emit_keys in [true, false] {
                let plane_got = fresh_plane();
                let plane_ref = fresh_plane();
                let (keys_got, out_plane_got) = ffi_block_indexer_k_pool_store_tail(
                    &k_rows,
                    &tail_refs,
                    None,
                    None,
                    &k_norm_w,
                    None,
                    None,
                    None,
                    Some(slots),
                    Some(&plane_got),
                    num_blocks_contig,
                    ratio,
                    37,
                    rope_dims,
                    rope_theta,
                    eps,
                    weight_offset,
                    emit_keys,
                )
                .unwrap_or_else(|| {
                    panic!("tail_len={tail_len} contig {slot_tag} emit={emit_keys} returned None")
                });
                let (keys_ref, out_plane_ref) = ffi_block_indexer_k_pool_store(
                    &combined_ref,
                    None,
                    &k_norm_w,
                    None,
                    None,
                    None,
                    Some(slots),
                    Some(&plane_ref),
                    num_blocks_contig,
                    ratio,
                    37,
                    rope_dims,
                    rope_theta,
                    eps,
                    weight_offset,
                    emit_keys,
                )
                .expect("reference block_indexer_k_pool_store must succeed");

                if emit_keys {
                    assert_bits_eq(
                        &format!("tail={tail_len} contig {slot_tag}: out_keys"),
                        &f32s(keys_got.as_ref().unwrap()),
                        &f32s(keys_ref.as_ref().unwrap()),
                    );
                }
                assert_bits_eq(
                    &format!("tail={tail_len} contig {slot_tag} emit={emit_keys}: index_plane"),
                    &f32s(out_plane_got.as_ref().unwrap()),
                    &f32s(out_plane_ref.as_ref().unwrap()),
                );
            }
        }

        // 2. Branched tree verify/commit (`row_indices = Some(...)`) mixing
        //    tail rows (`0..tail_len`), non-contiguous `k_rows` (`tail_len + idx`),
        //    and `-1` invalid-row sentinels, tested with BOTH explicit
        //    `block_start_pos` AND explicit BF16 `cos_tbl`/`sin_tbl`!
        let num_blocks_branch = 4usize;
        let total_rows = (tail_len + k_rows_count) as i32;
        let mut ridx_vals = Vec::with_capacity(num_blocks_branch * ratio);
        for b in 0..num_blocks_branch {
            for s in 0..ratio {
                let v = if b == 0 && s < tail_len {
                    s as i32
                } else if b == 2 && s == 3 {
                    // Sentinel -1 must zero-contribute identically in tail & ref.
                    -1i32
                } else {
                    let k_pick = (b * 5 + s * 3) % k_rows_count;
                    let idx = (tail_len + k_pick) as i32;
                    assert!(idx < total_rows);
                    idx
                };
                ridx_vals.push(v);
            }
        }
        let ridx =
            MxArray::from_int32(&ridx_vals, &[num_blocks_branch as i64, ratio as i64]).unwrap();
        let b_slots = MxArray::from_int32(&[2, 19, 41, 63], &[num_blocks_branch as i64]).unwrap();
        let b_pos =
            MxArray::from_int32(&[100, 104, 148, 220], &[num_blocks_branch as i64]).unwrap();

        // Explicit `block_start_pos` path:
        {
            let plane_got = fresh_plane();
            let plane_ref = fresh_plane();
            let (keys_got, out_plane_got) = ffi_block_indexer_k_pool_store_tail(
                &k_rows,
                &tail_refs,
                None,
                Some(&ridx),
                &k_norm_w,
                Some(&b_pos),
                None,
                None,
                Some(&b_slots),
                Some(&plane_got),
                num_blocks_branch,
                ratio,
                0,
                rope_dims,
                rope_theta,
                eps,
                weight_offset,
                true,
            )
            .expect("branched block_start_pos tail kernel must succeed");
            let (keys_ref, out_plane_ref) = ffi_block_indexer_k_pool_store(
                &combined_ref,
                Some(&ridx),
                &k_norm_w,
                Some(&b_pos),
                None,
                None,
                Some(&b_slots),
                Some(&plane_ref),
                num_blocks_branch,
                ratio,
                0,
                rope_dims,
                rope_theta,
                eps,
                weight_offset,
                true,
            )
            .expect("branched block_start_pos ref kernel must succeed");
            assert_bits_eq(
                &format!("tail={tail_len} branch pos: out_keys"),
                &f32s(keys_got.as_ref().unwrap()),
                &f32s(keys_ref.as_ref().unwrap()),
            );
            assert_bits_eq(
                &format!("tail={tail_len} branch pos: index_plane"),
                &f32s(out_plane_got.as_ref().unwrap()),
                &f32s(out_plane_ref.as_ref().unwrap()),
            );
        }

        // Explicit BF16 `cos_tbl`/`sin_tbl` path (M-RoPE style):
        {
            let half_rope = rope_dims / 2;
            let mut cos_vals = Vec::with_capacity(num_blocks_branch * half_rope);
            let mut sin_vals = Vec::with_capacity(num_blocks_branch * half_rope);
            for b in 0..num_blocks_branch {
                for d in 0..half_rope {
                    let ang = (b as f32 * 0.7 + d as f32 * 0.13) * 0.5;
                    cos_vals.push(ang.cos());
                    sin_vals.push(ang.sin());
                }
            }
            let cos_tbl =
                MxArray::from_float32(&cos_vals, &[num_blocks_branch as i64, half_rope as i64])
                    .unwrap()
                    .astype(DType::BFloat16)
                    .unwrap();
            let sin_tbl =
                MxArray::from_float32(&sin_vals, &[num_blocks_branch as i64, half_rope as i64])
                    .unwrap()
                    .astype(DType::BFloat16)
                    .unwrap();

            let plane_got = fresh_plane();
            let plane_ref = fresh_plane();
            let (keys_got, out_plane_got) = ffi_block_indexer_k_pool_store_tail(
                &k_rows,
                &tail_refs,
                None,
                Some(&ridx),
                &k_norm_w,
                None,
                Some(&cos_tbl),
                Some(&sin_tbl),
                Some(&b_slots),
                Some(&plane_got),
                num_blocks_branch,
                ratio,
                0,
                rope_dims,
                rope_theta,
                eps,
                weight_offset,
                true,
            )
            .expect("branched cos/sin tail kernel must succeed");
            let (keys_ref, out_plane_ref) = ffi_block_indexer_k_pool_store(
                &combined_ref,
                Some(&ridx),
                &k_norm_w,
                None,
                Some(&cos_tbl),
                Some(&sin_tbl),
                Some(&b_slots),
                Some(&plane_ref),
                num_blocks_branch,
                ratio,
                0,
                rope_dims,
                rope_theta,
                eps,
                weight_offset,
                true,
            )
            .expect("branched cos/sin ref kernel must succeed");
            assert_bits_eq(
                &format!("tail={tail_len} branch cos/sin: out_keys"),
                &f32s(keys_got.as_ref().unwrap()),
                &f32s(keys_ref.as_ref().unwrap()),
            );
            assert_bits_eq(
                &format!("tail={tail_len} branch cos/sin: index_plane"),
                &f32s(out_plane_got.as_ref().unwrap()),
                &f32s(out_plane_ref.as_ref().unwrap()),
            );
        }
    }

    // `tail_len = 4` (out of range `0..=3`) must gracefully return `None`.
    let k_dummy = MxArray::zeros(&[4, head_dim as i64], Some(DType::BFloat16)).unwrap();
    let t_dummy = MxArray::zeros(&[1, head_dim as i64], Some(DType::BFloat16)).unwrap();
    let rejected = ffi_block_indexer_k_pool_store_tail(
        &k_dummy,
        &[&t_dummy, &t_dummy, &t_dummy],
        Some(4),
        None,
        &k_norm_w,
        None,
        None,
        None,
        None,
        None,
        1,
        ratio,
        0,
        rope_dims,
        rope_theta,
        eps,
        weight_offset,
        true,
    );
    assert!(
        rejected.is_none(),
        "tail_len = 4 must be rejected cleanly by mlx_qwen4_block_indexer_k_pool_store_tail"
    );
}

// ============================================================================
// Area 5: Post-image `allow_tiled`, single-cut multi-image plan,
// `DirectIdentity` BF16 embeddings, and `paged::create` geometric growth
// ============================================================================

#[test]
fn post_image_single_pass_allow_tiled_keeps_4096_at_180k() {
    if !metal_ready() {
        return;
    }

    memory::with_tiled_metal_prefill_scratch(true, || {
        // 1. Direct memory-model verification on 35B-A3B geometry at row = 180_000:
        //    budget planned with `allow_tiled = true` fits window 4096 at 184_096
        //    tokens under `allow_tiled = true`, whereas `allow_tiled = false`
        //    (the PR #511 regression bug) collapses all the way down to 128!
        let mut c = compact_35b_config();
        c.kv_format = KvFormat::Int8;
        c.activation_bf16 = true;
        c.ple_layer_ids = vec![1];
        let row = 180_000usize;
        let window = 4096usize;
        let context = row + window;
        let planned_budget = memory::prefill_scratch_with_tiled(&c, window, context, true);
        let win_tiled =
            memory::prefill_window_within_mode(&c, window, planned_budget, context, true);
        let win_flat =
            memory::prefill_window_within_mode(&c, window, planned_budget, context, false);
        assert_eq!(
            win_tiled, 4096,
            "allow_tiled = true must keep full 4096 prefill window at row = 180_000"
        );
        assert_eq!(
            win_flat, 128,
            "allow_tiled = false must collapse to 128 under the tiled scratch budget (regression repro)"
        );

        // 2. End-to-end Decoder verification with post-image M-RoPE (`rope_delta != 0`):
        //    `metal_media_tiled_qsa_eligible()` is true when `paged` (block_size == 32)
        //    is attached, keeping `prefill_rows_at(180_000) == 4096`; detaching `paged`
        //    flips eligibility to false and collapses `prefill_rows_at(180_000)` to 128!
        let _host = memory::scoped_fixture_host();
        let (_dir, gguf_path) = build_metal_single_pass_fixture();
        let mut inner = open_direct_metal_inner(&gguf_path, window);
        {
            let cfg = Arc::make_mut(&mut inner.decoder.config);
            cfg.hidden_size = c.hidden_size;
            cfg.num_hidden_layers = c.num_hidden_layers;
            cfg.num_attention_heads = c.num_attention_heads;
            cfg.num_key_value_heads = c.num_key_value_heads;
            cfg.head_dim = c.head_dim;
            cfg.num_experts = c.num_experts;
            cfg.num_experts_per_tok = c.num_experts_per_tok;
            cfg.moe_intermediate_size = c.moe_intermediate_size;
            cfg.shared_expert_intermediate_size = c.shared_expert_intermediate_size;
            cfg.linear_num_value_heads = c.linear_num_value_heads;
            cfg.ple_embed_dim = c.ple_embed_dim;
            cfg.kv_format = KvFormat::Int8;
            cfg.activation_bf16 = true;
            cfg.ple_layer_ids = vec![1];
            cfg.max_position_embeddings = 262_144;
        }
        let expected_chunk = mlx_core::models::qwen4_exp::prefill_chunk_for(&c);
        assert!(
            expected_chunk >= 1024,
            "tiled chunk on compact 35B must stay >= 1024 (got {expected_chunk})"
        );
        inner.decoder.prefill_window_pin = None;
        inner.decoder.adopt_plan(expected_chunk, context as u32);
        inner.decoder.rope_delta = -64; // post-image M-RoPE turn (`has_media_rope() == true`)
        assert!(
            inner.decoder.metal_media_tiled_qsa_eligible(),
            "Metal paged decoder with 32-token blocks must be tiled-QSA eligible on media turns"
        );
        assert_eq!(
            inner.decoder.prefill_rows_at(row),
            expected_chunk,
            "post-image Metal decoder must keep full tiled chunk at row = 180_000"
        );

        // Dropping `paged` removes Metal tiled-QSA eligibility -> collapses far below `expected_chunk`.
        inner.decoder.paged = None;
        assert!(!inner.decoder.metal_media_tiled_qsa_eligible());
        let degraded = inner.decoder.prefill_rows_at(row);
        assert!(
            degraded <= 128,
            "non-tiled fallback on media turn must collapse to <= 128 at row = 180_000 (got {degraded})"
        );
    });
}

#[test]
fn multi_image_single_cut_plan_warm_cold_parity_and_direct_identity_bf16_embeddings() {
    if !metal_ready() {
        return;
    }
    let _host = memory::scoped_fixture_host();

    // Part 1: 3-image single-cut plan + warm-vs-cold parity.
    {
        let (_dir, gguf_path) = build_metal_single_pass_mm_fixture();
        let images = [
            encode_solid_png(32, 32, [210, 40, 40]),
            encode_solid_png(32, 32, [40, 200, 60]),
            encode_solid_png(32, 32, [50, 70, 220]),
        ];

        // 10 text + img0 (10..74, aligned 96) + 30 text + img1 (104..168, aligned 192)
        // + 30 text + img2 (198..262, last_image_end = 262, aligned = 288)
        // + 30 text + OPEN (292..294 -> replay 288) + 8 text -> expanded len = 302.
        let mut t1_raw = prompt_tokens(10, 1);
        t1_raw.push(IMAGE_TOKEN_ID as u32);
        t1_raw.extend(prompt_tokens(30, 2));
        t1_raw.push(IMAGE_TOKEN_ID as u32);
        t1_raw.extend(prompt_tokens(30, 3));
        t1_raw.push(IMAGE_TOKEN_ID as u32);
        t1_raw.extend(prompt_tokens(30, 4));
        t1_raw.extend_from_slice(&OPEN);
        t1_raw.extend(prompt_tokens(8, 5));

        // Turn 2 extends Turn 1 past 288 with pure text + new OPEN at 354 -> expanded len = 364.
        let mut t2_raw = t1_raw[..t1_raw.len() - 10].to_vec(); // up to expanded 292
        t2_raw.extend(prompt_tokens(62, 9)); // expanded 354
        t2_raw.extend_from_slice(&OPEN); // 354..356 -> replay 352
        t2_raw.extend(prompt_tokens(8, 11)); // expanded 364

        // Cold Turn 2 reference on a fresh multimodal Inner.
        let (cold_logits, cold_tokens) = {
            let mut cold = open_direct_metal_mm_inner(&gguf_path, 512);
            let (cached, expanded, logits) =
                run_media_prefill(&mut cold, 1, &t2_raw, &images, false);
            assert_eq!(cached, 0);
            assert_eq!(expanded.len(), 364);
            let toks = greedy_steps(&mut cold, &logits, 4);
            (logits, toks)
        };

        // Warm 2-turn run: Turn 1 must emit ONLY 1 cut at 288 (`[288, 14]`),
        // NOT 3 per-image cuts at 96, 192, 288 (`[96, 96, 96, 14]`)!
        let mut inner = open_direct_metal_mm_inner(&gguf_path, 512);
        inner.decoder.pass_samples.clear();
        inner.decoder.tentative_commits.clear();
        let (cached1, exp1, _) = run_media_prefill(&mut inner, 1, &t1_raw, &images, true);
        assert_eq!(cached1, 0);
        assert_eq!(exp1.len(), 302);
        let pass_lens_t1: Vec<usize> = inner.decoder.pass_samples.iter().map(|(n, _)| *n).collect();
        assert_eq!(
            pass_lens_t1,
            [288, 14],
            "3-image pass_invariant plan must emit only 1 cut at last_image_end.next_multiple_of(32)=288 (not per-image cuts at 96, 192)"
        );
        assert_eq!(inner.vision.encoder_forward_calls(), 3);
        finish_turn(&mut inner);

        // Turn 2 resumes warmly at 288 in 1 single pass `[76]` with 0 new ViT calls.
        inner.decoder.pass_samples.clear();
        let (cached2, exp2, warm_logits) = run_media_prefill(&mut inner, 2, &t2_raw, &images, true);
        assert_eq!(
            cached2, 288,
            "Turn 2 must resume at the single 3-image checkpoint row 288"
        );
        assert_eq!(exp2.len(), 364);
        assert_eq!(
            inner.vision.encoder_forward_calls(),
            3,
            "warm Turn 2 must perform zero additional vision encoder forwards"
        );
        let pass_lens_t2: Vec<usize> = inner.decoder.pass_samples.iter().map(|(n, _)| *n).collect();
        assert_eq!(
            pass_lens_t2,
            [76],
            "post-image Turn 2 single-pass must execute [288..364) in 1 pass"
        );
        let (rel, max_abs) = rel_l2(&warm_logits, &cold_logits);
        let warm_tokens = greedy_steps(&mut inner, &warm_logits, 4);
        assert!(
            rel < 1e-2,
            "3-image warm-vs-cold logits diverged: rel_l2={rel:.5e} max_abs={max_abs:.5e}"
        );
        assert_eq!(argmax(&warm_logits), argmax(&cold_logits));
        assert_eq!(warm_tokens, cold_tokens);
    }

    // Part 2: `DirectIdentity` admits single-window BF16 embeddings (0-ULP
    // bit-exact vs ordinary `DeviceRouteMode::Off`) and declines F32 embeddings.
    // Re-quantize `ffn_{gate,up}_exps.weight` (`H = 256`) to `Q4_K` so
    // `fused_bank_modes` and `prefill_device_slots_ready` are genuinely true!
    {
        let (_base_dir, base_gguf) = build_metal_single_pass_fixture();
        let parsed = mlx_core::utils::gguf::parse_gguf(&base_gguf).unwrap();
        let raw_file = std::fs::read(&base_gguf).unwrap();
        let mut q4k_rng = SplitMix(0x4B00_D1CE_2026_0007);
        let q4_k_bytes = |rng: &mut SplitMix, rows: usize, cols: usize| -> Vec<u8> {
            assert!(cols.is_multiple_of(256));
            let blocks = rows * (cols / 256);
            let mut out = Vec::with_capacity(blocks * 144);
            for _ in 0..blocks {
                let d = half::f16::from_f32(0.004 + rng.f32(0.002).abs());
                let dmin = half::f16::from_f32(0.001 + rng.f32(0.001).abs());
                out.extend_from_slice(&d.to_bits().to_le_bytes());
                out.extend_from_slice(&dmin.to_bits().to_le_bytes());
                for _ in 0..12 {
                    out.push(((rng.next_u64() % 15) as u8) + 1);
                }
                for _ in 0..128 {
                    out.push((rng.next_u64() & 0xFF) as u8);
                }
            }
            out
        };
        let mut owned_tensors: Vec<(String, Vec<u64>, GgufTensorType, Vec<u8>)> = Vec::new();
        for t in &parsed.tensors {
            let start = (parsed.data_offset + t.offset) as usize;
            let len = t.data_size().unwrap() as usize;
            if t.name.ends_with(".ffn_gate_exps.weight") || t.name.ends_with(".ffn_up_exps.weight")
            {
                let cols = t.dims[0] as usize;
                let rows = t.dims[1..].iter().map(|&d| d as usize).product::<usize>();
                owned_tensors.push((
                    t.name.clone(),
                    t.dims.clone(),
                    GgufTensorType::Q4K,
                    q4_k_bytes(&mut q4k_rng, rows, cols),
                ));
            } else {
                owned_tensors.push((
                    t.name.clone(),
                    t.dims.clone(),
                    t.tensor_type,
                    raw_file[start..start + len].to_vec(),
                ));
            }
        }
        let meta_refs: Vec<(&str, GgufMetaValue)> = parsed
            .metadata
            .iter()
            .map(|(k, v)| (k.as_str(), v.clone()))
            .collect();
        let tensor_refs: Vec<(&str, &[u64], GgufTensorType, &[u8])> = owned_tensors
            .iter()
            .map(|(n, d, ty, b)| (n.as_str(), d.as_slice(), *ty, b.as_slice()))
            .collect();
        let kq_dir = TempDir::new("qwen4-longctx-direct-id-kquant");
        let gguf_path = kq_dir.path().join("model.gguf");
        std::fs::write(&gguf_path, build_minimal_gguf(&meta_refs, &tensor_refs)).unwrap();

        let tokens = prompt_tokens(36, 17);
        let mut rng = SplitMix(0xBF16_E3B0_2026_0005);
        let h = 256usize;
        let emb_vals: Vec<f32> = (0..tokens.len() * h).map(|_| rng.f32(0.18)).collect();
        let f32_emb =
            MxArray::from_float32(&emb_vals, &[1, tokens.len() as i64, h as i64]).unwrap();
        let bf16_emb = f32_emb.astype(DType::BFloat16).unwrap();

        let mut direct = open_direct_metal_inner(&gguf_path, 256);
        assert!(
            direct
                .decoder
                .weights
                .prefill_device_slots_ready(direct.decoder.config.num_hidden_layers),
            "Q4_K/Q8_0 direct Metal fixture must have prefill_device_slots_ready == true"
        );
        direct.activate_paged_seq(1).unwrap();
        direct.decoder.tentative_commits.clear();
        let direct_logits = f32s(
            &direct
                .decoder
                .prefill_chunk(&tokens, Some(&bf16_emb), true)
                .unwrap(),
        );
        if prefill_moe_fused_enabled() && tf32_enabled() {
            assert_eq!(
                direct.decoder.tentative_commits,
                [1],
                "DirectIdentity must admit single-window BF16 embeddings"
            );
        }

        // Ordinary baseline (`plan.direct = false` raises `min_window` to 256 > 36
        // -> forces `DeviceRouteMode::Off`).
        let mut ordinary = open_direct_metal_inner(&gguf_path, 256);
        ordinary.activate_paged_seq(1).unwrap();
        ordinary.decoder.weights.plan.direct = false;
        ordinary.decoder.tentative_commits.clear();
        let ordinary_logits = f32s(
            &ordinary
                .decoder
                .prefill_chunk(&tokens, Some(&bf16_emb), true)
                .unwrap(),
        );
        assert!(
            ordinary.decoder.tentative_commits.is_empty(),
            "ordinary baseline must bypass DirectIdentity"
        );
        assert_bits_eq(
            "DirectIdentity BF16 embeddings vs DeviceRouteMode::Off",
            &direct_logits,
            &ordinary_logits,
        );

        // F32 embeddings must be declined by `DirectIdentity` (`device_routes.rs:291`)
        // on the Q4K direct fixture, and succeed cleanly on the Q8_0 fixture.
        let mut f32_case = open_direct_metal_inner(&gguf_path, 256);
        f32_case.activate_paged_seq(1).unwrap();
        f32_case.decoder.tentative_commits.clear();
        let _ = f32_case
            .decoder
            .prefill_chunk(&tokens, Some(&f32_emb), true);
        assert!(
            f32_case.decoder.tentative_commits.is_empty(),
            "DirectIdentity must decline non-BF16 (F32) embeddings"
        );
        let mut f32_base = open_direct_metal_inner(&base_gguf, 256);
        f32_base.activate_paged_seq(1).unwrap();
        f32_base.decoder.tentative_commits.clear();
        let f32_logits = f32s(
            &f32_base
                .decoder
                .prefill_chunk(&tokens, Some(&f32_emb), true)
                .unwrap(),
        );
        assert!(f32_base.decoder.tentative_commits.is_empty());
        assert!(f32_logits.iter().all(|v| v.is_finite()));
    }
}

#[test]
fn paged_create_enables_geometric_growth_and_steps_down_under_tight_probe() {
    if !metal_ready() {
        return;
    }

    let mut c = compact_35b_config();
    c.kv_format = KvFormat::Int8;
    let probe_pool = paged::create_with_blocks(&c, 1, 1).unwrap();
    let bpb = probe_pool.bytes_per_block().unwrap();
    drop(probe_pool);

    let extent = runway_pool_extent_blocks(bpb);
    assert!(extent > 0);
    let runway_blocks = extent * 2;
    let max_blocks = extent * 4;
    let plan = PoolPlan {
        max_blocks,
        runway_blocks,
        initial_blocks: runway_blocks,
        bytes_per_block: bpb,
        lane: LanePlan {
            window: ContextBounds {
                window: max_blocks * 32,
                resident: max_blocks * 32,
            },
            lane_bytes: 0,
            extent_pages: u64::from(extent),
            capacity_pages: u64::from(max_blocks),
            kv_bytes: u64::from(max_blocks) * bpb,
            transient_bytes: 0,
            minimum_bytes: u64::from(runway_blocks) * bpb,
        },
        lanes: 1,
    };

    // 1. Unconstrained probe: geometric growth doubles `2 * extent -> 4 * extent`
    //    in one step (instead of linear `3 * extent`).
    {
        let mut adapter = paged::create(&c, &plan, u64::MAX).unwrap();
        assert_eq!(adapter.block_capacity(), runway_blocks);
        let recorded = Arc::new(Mutex::new(Vec::<u32>::new()));
        let rec_clone = Arc::clone(&recorded);
        adapter.set_grow_headroom_probe_override(Some(Arc::new(move |target| {
            rec_clone.lock().unwrap().push(target);
            Ok(target)
        })));
        assert!(
            adapter.try_grow_pool(1),
            "unconstrained geometric growth must succeed"
        );
        assert_eq!(
            adapter.block_capacity(),
            max_blocks,
            "paged::create must enable geometric doubling (2e -> 4e)"
        );
        assert_eq!(*recorded.lock().unwrap(), [max_blocks]);
    }

    // 2. Tight probe capping headroom at `3 * extent`: first probes geometric
    //    `4 * extent`, then steps down safely to linear `3 * extent` and grows.
    {
        let mut adapter = paged::create(&c, &plan, u64::MAX).unwrap();
        let cap_3e = extent * 3;
        let recorded = Arc::new(Mutex::new(Vec::<u32>::new()));
        let rec_clone = Arc::clone(&recorded);
        adapter.set_grow_headroom_probe_override(Some(Arc::new(move |target| {
            rec_clone.lock().unwrap().push(target);
            Ok(target.min(cap_3e))
        })));
        assert!(
            adapter.try_grow_pool(1),
            "tight headroom probe at 3e must step down from 4e and still grow"
        );
        assert_eq!(adapter.block_capacity(), cap_3e);
        assert_eq!(*recorded.lock().unwrap(), [max_blocks, cap_3e]);
    }

    // 3. Zero-headroom probe capping at `2 * extent`: probes `4e -> 3e`,
    //    refuses cleanly without mutating pool capacity.
    {
        let mut adapter = paged::create(&c, &plan, u64::MAX).unwrap();
        let recorded = Arc::new(Mutex::new(Vec::<u32>::new()));
        let rec_clone = Arc::clone(&recorded);
        adapter.set_grow_headroom_probe_override(Some(Arc::new(move |target| {
            rec_clone.lock().unwrap().push(target);
            Ok(target.min(runway_blocks))
        })));
        assert!(
            !adapter.try_grow_pool(1),
            "zero-headroom probe must decline growth cleanly"
        );
        assert_eq!(adapter.block_capacity(), runway_blocks);
        assert_eq!(*recorded.lock().unwrap(), [max_blocks, extent * 3]);
    }
}

#[test]
fn paged_create_scales_geometric_growth_step_cap_for_high_ram_pools() {
    if !metal_ready() {
        return;
    }

    const GIB: u64 = 1u64 << 30;
    let mut c = compact_35b_config();
    c.kv_format = KvFormat::Int8;
    let probe_pool = paged::create_with_blocks(&c, 1, 1).unwrap();
    let bpb = probe_pool.bytes_per_block().unwrap();
    drop(probe_pool);

    let extent = runway_pool_extent_blocks(bpb);
    assert!(extent > 0);
    // Keep physical initial allocation tiny (4 blocks) while testing large
    // planned `max_blocks` budgets across `< 16 GiB`, `>= 16 GiB`, and `>= 32 GiB`.
    let runway_blocks = 4u32;
    let make_plan = |max_blocks: u32| PoolPlan {
        max_blocks,
        runway_blocks,
        initial_blocks: runway_blocks,
        bytes_per_block: bpb,
        lane: LanePlan {
            window: ContextBounds {
                window: max_blocks.saturating_mul(32),
                resident: max_blocks.saturating_mul(32),
            },
            lane_bytes: 0,
            extent_pages: u64::from(extent),
            capacity_pages: u64::from(max_blocks),
            kv_bytes: u64::from(max_blocks).saturating_mul(bpb),
            transient_bytes: 0,
            minimum_bytes: u64::from(runway_blocks).saturating_mul(bpb),
        },
        lanes: 1,
    };

    let under_16g = u32::try_from((16 * GIB - 1) / bpb).unwrap();
    let at_16g = u32::try_from((16 * GIB).div_ceil(bpb)).unwrap();
    let under_32g = u32::try_from((32 * GIB - 1) / bpb).unwrap();
    let at_32g = u32::try_from((32 * GIB).div_ceil(bpb)).unwrap();
    assert!(under_16g > runway_blocks);
    assert!(u64::from(under_16g) * bpb < 16 * GIB);
    assert!(u64::from(at_16g) * bpb >= 16 * GIB && u64::from(at_16g) * bpb < 32 * GIB);
    assert!(u64::from(under_32g) * bpb >= 16 * GIB && u64::from(under_32g) * bpb < 32 * GIB);
    assert!(u64::from(at_32g) * bpb >= 32 * GIB);

    for (label, max_blocks, expected_mult) in [
        ("<16 GiB boundary", under_16g, 8u32),
        (">=16 GiB boundary", at_16g, 16u32),
        ("<32 GiB boundary", under_32g, 16u32),
        (">=32 GiB boundary", at_32g, 32u32),
    ] {
        let plan = make_plan(max_blocks);
        let adapter = paged::create(&c, &plan, u64::MAX).unwrap();
        assert_eq!(adapter.block_capacity(), runway_blocks, "{label}");
        assert_eq!(adapter.extent_growth_blocks(), Some(extent), "{label}");
        assert_eq!(
            adapter.pre_evict_growth_limit_blocks(),
            Some(extent.saturating_mul(expected_mult)),
            "{label}: expected {expected_mult} * extent geometric step cap"
        );
    }

    let fixed_plan = make_plan(runway_blocks);
    let fixed_adapter = paged::create(&c, &fixed_plan, u64::MAX).unwrap();
    assert_eq!(fixed_adapter.pre_evict_growth_limit_blocks(), None);
}

#[test]
fn paged_create_uses_initial_blocks_and_preserves_runway_shrink_floor() {
    if !metal_ready() {
        return;
    }

    let mut c = compact_35b_config();
    c.kv_format = KvFormat::Int8;
    let probe_pool = paged::create_with_blocks(&c, 1, 1).unwrap();
    let bpb = probe_pool.bytes_per_block().unwrap();
    drop(probe_pool);

    let runway_blocks = 4u32;
    let initial_blocks = 12u32;
    let max_blocks = 32u32;
    let plan = PoolPlan {
        max_blocks,
        runway_blocks,
        initial_blocks,
        bytes_per_block: bpb,
        lane: LanePlan {
            window: ContextBounds {
                window: max_blocks.saturating_mul(32),
                resident: max_blocks.saturating_mul(32),
            },
            lane_bytes: 0,
            extent_pages: 4,
            capacity_pages: u64::from(max_blocks),
            kv_bytes: u64::from(max_blocks).saturating_mul(bpb),
            transient_bytes: 0,
            minimum_bytes: u64::from(runway_blocks).saturating_mul(bpb),
        },
        lanes: 1,
    };

    let mut adapter = paged::create(&c, &plan, u64::MAX).unwrap();
    assert_eq!(
        adapter.block_capacity(),
        initial_blocks,
        "paged::create must allocate PoolPlan::initial_blocks upfront"
    );
    assert_eq!(
        adapter.block_telemetry().unwrap().max_total_blocks,
        max_blocks
    );

    // Memory pressure must still be able to shrink free extents down to the
    // minimum `runway_blocks` floor (not get stuck at `initial_blocks`).
    let want = u64::from(initial_blocks - runway_blocks).saturating_mul(bpb);
    let released = adapter.try_release_pool_extents(want, true);
    assert!(
        released >= want,
        "expected release >= {want} bytes down to runway_blocks={runway_blocks}, got {released}"
    );
    assert_eq!(
        adapter.block_capacity(),
        runway_blocks,
        "extent shrink must reach plan.runway_blocks after set_extent_runway_blocks"
    );
}

#[test]
fn prefill_slice_already_synchronized_latch_is_truthful_on_metal() {
    if !metal_ready() {
        return;
    }

    let _host = memory::scoped_fixture_host();
    let (_dir, gguf_path) = build_metal_single_pass_fixture();
    let mut inner = open_direct_metal_inner(&gguf_path, 256);
    let stream = mlx_core::stream::Stream::default(mlx_core::stream::DeviceType::Gpu);

    // Fresh `Inner` starts unsynchronized.
    assert!(!inner.prefill_slice_already_synchronized());

    // 1. Unbudgeted `run_scheduled_prefill_pass` dispatches through
    //    `run_scheduled_prefill_slice` -> Metal `DirectIdentity` (`async_eval`),
    //    which must NOT set the synchronized latch.
    let tokens_a = prompt_tokens(64, 21);
    inner.scheduled_turn_opened(1);
    inner.activate_paged_seq(1).unwrap();
    let prefix_a = inner
        .prime_prefix_state(&tokens_a, false, 32, &[], 0)
        .unwrap();
    let direct_out = inner
        .run_scheduled_prefill_pass(
            1,
            &tokens_a,
            &prefix_a,
            0,
            tokens_a.len(),
            stream,
            true,
            None,
        )
        .unwrap();
    assert!(matches!(direct_out, ScheduledPrefillPass::Done(Some(_))));
    assert!(
        !inner.prefill_slice_already_synchronized(),
        "Metal DirectIdentity slice uses async_eval and must not claim already synchronized"
    );
    inner.scheduled_turn_closed(1);
    inner.release_scheduled_cache(1).unwrap();
    inner.release_scheduled_recurrent_for(1);

    // 2. Budgeted `run_scheduled_prefill_pass` runs `ResumablePrefill`:
    //    `Paused` keeps the latch false; a non-prefix-publishing `Done` slice
    //    (below `BLOCK_ROWS = 32` so `cell_from_caches` does not queue post-eval
    //    async Metal work) sets it true; `scheduled_turn_closed` clears it.
    let tokens_b = prompt_tokens(24, 42);
    inner.scheduled_turn_opened(2);
    inner.activate_paged_seq(2).unwrap();
    let prefix_b = inner
        .prime_prefix_state(&tokens_b, false, 32, &[], 0)
        .unwrap();
    let first_pass = inner
        .run_scheduled_prefill_pass(
            2,
            &tokens_b,
            &prefix_b,
            0,
            tokens_b.len(),
            stream,
            true,
            Some(0.0001),
        )
        .unwrap();
    assert!(
        matches!(first_pass, ScheduledPrefillPass::Paused),
        "tiny budget must pause on a full-attention boundary"
    );
    assert!(
        !inner.prefill_slice_already_synchronized(),
        "Paused ResumablePrefill pass must not claim synchronized"
    );
    loop {
        inner.activate_paged_seq(2).unwrap();
        match inner
            .run_scheduled_prefill_pass(
                2,
                &tokens_b,
                &prefix_b,
                0,
                tokens_b.len(),
                stream,
                false,
                Some(0.0001),
            )
            .unwrap()
        {
            ScheduledPrefillPass::Paused => {
                assert!(
                    !inner.prefill_slice_already_synchronized(),
                    "subsequent Paused pass must keep synchronized latch false"
                );
            }
            ScheduledPrefillPass::Done(Some(_)) => break,
            ScheduledPrefillPass::Done(None) => panic!("final resumable pass must yield logits"),
        }
    }
    assert!(
        inner.prefill_slice_already_synchronized(),
        "completed Metal ResumablePrefill without post-eval async work must claim synchronized"
    );
    inner.scheduled_turn_closed(2);
    assert!(
        !inner.prefill_slice_already_synchronized(),
        "scheduled_turn_closed must reset synchronized latch to false"
    );
    inner.release_scheduled_cache(2).unwrap();
    inner.release_scheduled_recurrent_for(2);

    // 3 & 4. A Metal `ResumablePrefill` slice that publishes a prefix point
    //    queues `cell_from_caches` async Metal work AFTER `eval_arrays_with_context`,
    //    so it must NOT claim `prefill_slice_already_synchronized()` — both on
    //    first publication (turn 3) and on duplicate-lineage re-publication
    //    (turn 4, primed concurrently at cached = 0 before turn 3 published,
    //    where `store.insert` reuses the existing RAM entry without adding a
    //    new store entry).
    let mut tokens_c = prompt_tokens(76, 77);
    let open = inner.prefix_states.open.clone();
    tokens_c[64..64 + open.len()].copy_from_slice(&open);
    inner.scheduled_turn_opened(3);
    inner.activate_paged_seq(3).unwrap();
    let prefix_c = inner
        .prime_prefix_state(&tokens_c, true, 32, &[], 0)
        .unwrap();
    inner.scheduled_turn_opened(4);
    inner.activate_paged_seq(4).unwrap();
    let prefix_d = inner
        .prime_prefix_state(&tokens_c, true, 32, &[], 0)
        .unwrap();
    let before_entries = inner.prefix_states.store.entries().count();
    loop {
        inner.activate_paged_seq(3).unwrap();
        match inner
            .run_scheduled_prefill_pass(
                3,
                &tokens_c,
                &prefix_c,
                0,
                tokens_c.len(),
                stream,
                true,
                Some(0.0001),
            )
            .unwrap()
        {
            ScheduledPrefillPass::Paused => {}
            ScheduledPrefillPass::Done(Some(_)) => break,
            ScheduledPrefillPass::Done(None) => panic!("final resumable pass must yield logits"),
        }
    }
    let after_turn3_entries = inner.prefix_states.store.entries().count();
    assert!(
        after_turn3_entries > before_entries,
        "turn 3 must publish a new prefix point"
    );
    assert!(
        !inner.prefill_slice_already_synchronized(),
        "Metal ResumablePrefill that publishes a prefix point after eval must not claim synchronized"
    );
    inner.scheduled_turn_closed(3);
    inner.release_scheduled_cache(3).unwrap();
    inner.release_scheduled_recurrent_for(3);

    loop {
        inner.activate_paged_seq(4).unwrap();
        match inner
            .run_scheduled_prefill_pass(
                4,
                &tokens_c,
                &prefix_d,
                0,
                tokens_c.len(),
                stream,
                true,
                Some(0.0001),
            )
            .unwrap()
        {
            ScheduledPrefillPass::Paused => {}
            ScheduledPrefillPass::Done(Some(_)) => break,
            ScheduledPrefillPass::Done(None) => panic!("final resumable pass must yield logits"),
        }
    }
    assert_eq!(
        inner.prefix_states.store.entries().count(),
        after_turn3_entries,
        "turn 4 must hit the duplicate-lineage reuse path in store.insert"
    );
    assert!(
        !inner.prefill_slice_already_synchronized(),
        "duplicate-lineage Metal ResumablePrefill republishing cell_from_caches must not claim synchronized"
    );
    inner.scheduled_turn_closed(4);
    inner.release_scheduled_cache(4).unwrap();
    inner.release_scheduled_recurrent_for(4);

    // 5. Non-`DirectIdentity` Metal `ResumablePrefill` paused on a tiny budget
    //    and resumed unbudgeted (`budget_ms = None`, so `prefill.rs` skips
    //    `synchronize_gpu_streams_checked`) on the secondary `Stream::generation()`
    //    GPU stream still runs a checked synchronize on `prefill_stream` and
    //    cleanly sets the synchronized latch.
    let mut non_direct = open_direct_metal_inner(&gguf_path, 256);
    non_direct
        .decoder
        .weights
        .set_direct_error_for_test(Some("force non-DirectIdentity path".into()));
    assert!(non_direct.decoder.weights.direct_fill_pending());
    let dedicated_stream = mlx_core::stream::Stream::generation();
    let tokens_e = prompt_tokens(20, 99);
    non_direct.scheduled_turn_opened(5);
    non_direct.activate_paged_seq(5).unwrap();
    let prefix_e = non_direct
        .prime_prefix_state(&tokens_e, false, 32, &[], 0)
        .unwrap();
    let paused_e = non_direct
        .run_scheduled_prefill_pass(
            5,
            &tokens_e,
            &prefix_e,
            0,
            tokens_e.len(),
            dedicated_stream,
            true,
            Some(0.0001),
        )
        .unwrap();
    assert!(
        matches!(paused_e, ScheduledPrefillPass::Paused),
        "non-DirectIdentity Metal slice must pause on tiny budget"
    );
    assert!(!non_direct.prefill_slice_already_synchronized());
    non_direct.activate_paged_seq(5).unwrap();
    let resumed_e = non_direct
        .run_scheduled_prefill_pass(
            5,
            &tokens_e,
            &prefix_e,
            0,
            tokens_e.len(),
            dedicated_stream,
            false,
            None,
        )
        .unwrap();
    assert!(matches!(resumed_e, ScheduledPrefillPass::Done(Some(_))));
    assert!(
        non_direct.prefill_slice_already_synchronized(),
        "unbudgeted non-DirectIdentity resume must checked-sync prefill_stream and set latch"
    );
    non_direct.scheduled_turn_closed(5);
    non_direct.release_scheduled_cache(5).unwrap();
    non_direct.release_scheduled_recurrent_for(5);
}

// ============================================================================
// Area 6: `DraftStepper` Metal Solo Verify Tree on fresh-image turns,
// `<4`-token post-image transitions, and uncommitted `Verified::TreeMetal` Drop
// ============================================================================

fn build_matching_draft(cfg: &Config) -> Arc<DFlash2Model> {
    let target = Qwen3_5Config {
        rope_scaling: None,
        qwen35_gguf_gdn_layout: None,
        kv_format: None,
        vocab_size: cfg.vocab_size as i32,
        hidden_size: cfg.hidden_size as i32,
        num_layers: cfg.num_hidden_layers as i32,
        num_heads: cfg.num_attention_heads as i32,
        num_kv_heads: cfg.num_key_value_heads as i32,
        intermediate_size: 64,
        rms_norm_eps: cfg.rms_norm_eps,
        head_dim: 8,
        tie_word_embeddings: false,
        attention_bias: false,
        max_position_embeddings: cfg.max_position_embeddings as i32,
        pad_token_id: 0,
        eos_token_id: 2,
        bos_token_id: 1,
        linear_num_value_heads: 2,
        linear_num_key_heads: 2,
        linear_key_head_dim: 8,
        linear_value_head_dim: 8,
        linear_conv_kernel_dim: 4,
        full_attention_interval: cfg.full_attention_interval as i32,
        partial_rotary_factor: 0.25,
        rope_theta: cfg.rope_theta(),
        paged_cache_memory_mb: None,
        paged_block_size: None,
        n_mtp_layers: 0,
    };
    unsafe { mlx_sys::mlx_seed(0xD2B0_6001) };
    Arc::new(tiny_dflash2_model_with_block(&target, DFLASH2_DRAFT_PROPOSALS).unwrap())
}

fn mm_session_tokenizer(dir: &Path) -> Arc<Qwen3Tokenizer> {
    let mut vocab = serde_json::Map::new();
    for i in 0..64u32 {
        let tok = match i {
            0 => "<|im_start|>".to_string(),
            3 => "user".to_string(),
            4 => "assistant".to_string(),
            5 => "describe".to_string(),
            7 => "<unk>".to_string(),
            _ => format!("t{i}"),
        };
        vocab.insert(tok, serde_json::json!(i));
    }
    // Keep stop tokens out of the active `0..64` logit rows so synthetic turns
    // always run the full `max_new_tokens` budget without premature EOS.
    vocab.insert("<|im_end|>".to_string(), serde_json::json!(60_000u32));
    vocab.insert("<eos>".to_string(), serde_json::json!(60_001u32));
    vocab.insert("<|image_pad|>".to_string(), serde_json::json!(248_056u32));
    let added = serde_json::json!([
        {"id": 0, "content": "<|im_start|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
        {"id": 60_000, "content": "<|im_end|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
        {"id": 60_001, "content": "<eos>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
        {"id": 248_056, "content": "<|image_pad|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}
    ]);
    let tokenizer_json = serde_json::json!({
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": added,
        "normalizer": null,
        "pre_tokenizer": {"type": "WhitespaceSplit"},
        "post_processor": null,
        "decoder": {"type": "WordPiece", "prefix": "##", "cleanup": false},
        "model": {
            "type": "WordLevel",
            "vocab": vocab,
            "unk_token": "<unk>"
        }
    });
    let template = "{% for message in messages %}<|im_start|> {{ message.role }} {% if message.content is string %}{{ message.content }}{% else %}{% for item in message.content %}{% if item.type == 'image' %}<|image_pad|> {% else %}{{ item.text }} {% endif %}{% endfor %}{% endif %} <|im_end|> {% endfor %}{% if add_generation_prompt %}<|im_start|> assistant {% endif %}";
    std::fs::write(
        dir.join("tokenizer_config.json"),
        serde_json::to_vec(&serde_json::json!({
            "chat_template": template,
            "eos_token": "<|im_end|>"
        }))
        .unwrap(),
    )
    .unwrap();
    let tok_path = dir.join("tokenizer.json");
    std::fs::write(&tok_path, serde_json::to_vec(&tokenizer_json).unwrap()).unwrap();
    Arc::new(Qwen3Tokenizer::load_from_file_sync(tok_path.to_str().unwrap()).unwrap())
}

fn image_user_msg(png: &[u8], text: &str) -> ChatMessage {
    ChatMessage {
        role: "user".into(),
        content: text.into(),
        tool_calls: None,
        tool_call_id: None,
        is_error: None,
        reasoning_content: None,
        thinking_enabled: None,
        images: Some(vec![png.to_vec().into()]),
        audio: None,
    }
}

#[test]
fn draft_stepper_metal_tree_fresh_image_greedy_and_sampled_parity() {
    if !metal_ready() {
        return;
    }
    let _host = memory::scoped_fixture_host();

    // Part 1: Direct `DraftStepper` with `rope_delta != 0 && positions.is_empty()`
    // crossing `indexer_budget = 64` (prompt len = 70 -> sparse Regime 2/3).
    {
        let (_dir, gguf_path) = build_metal_single_pass_fixture();
        let prompt = prompt_tokens(70, 5);

        let mut tree_inner = open_direct_metal_inner(&gguf_path, 256);
        let draft = build_matching_draft(&tree_inner.decoder.config);
        tree_inner.set_draft(Some(Arc::clone(&draft))).unwrap();
        tree_inner.activate_paged_seq(1).unwrap();
        tree_inner.decoder.draft_taps_on(&draft).unwrap();
        let prefill_logits = f32s(
            &tree_inner
                .decoder
                .prefill_chunk(&prompt, None, true)
                .unwrap(),
        );
        tree_inner.decoder.positions.clear();
        tree_inner.decoder.rope_delta = -48;

        let mut ar_inner = open_direct_metal_inner(&gguf_path, 256);
        ar_inner.activate_paged_seq(1).unwrap();
        let ar_prefill = f32s(&ar_inner.decoder.prefill_chunk(&prompt, None, true).unwrap());
        ar_inner.decoder.positions.clear();
        ar_inner.decoder.rope_delta = -48;

        let first_tok = argmax(&prefill_logits);
        assert_eq!(first_tok, argmax(&ar_prefill));

        let mut tree_emitted = vec![first_tok];
        {
            let mut stepper = tree_inner
                .draft_stepper(decoder::DRAFT_VERIFY_ROWS)
                .unwrap()
                .expect("draft attached");
            assert!(
                stepper.supports_tree_verify(),
                "fresh-image post-prefill stepper (rope_delta=-48, positions empty) must activate Metal Solo Verify Tree"
            );
            assert_eq!(
                stepper.supports_sampled_tree_verify(),
                sampled_tree_hw_supported(),
                "fresh-image post-prefill stepper sampled tree support must match GPU kernel capability"
            );
            stepper.observe_emitted_tokens(&prompt);
            stepper.observe_emitted_tokens(&[first_tok]);

            for _ in 0..3 {
                let anchor = *tree_emitted.last().unwrap();
                let res = stepper.verify_tree_greedy(anchor, 8, 7).unwrap();
                assert!(!res.emitted_tokens.is_empty());
                assert_eq!(res.accepted_nodes[0], 0);
                stepper
                    .commit_tree(&res.accepted_nodes, res.is_contiguous_prefix)
                    .unwrap();
                stepper.observe_emitted_tokens(&res.emitted_tokens);
                tree_emitted.extend_from_slice(&res.emitted_tokens);
            }
            stepper.finish().unwrap();
        }
        assert!(
            !tree_inner.decoder.has_pending_tree_commit(),
            "finish() must drain deferred tree commits cleanly"
        );

        // Run sequential AR for the exact same number of generated tokens + 1
        // extra post-finish step to verify KV/GDN/indexer state parity.
        let mut ar_emitted = vec![first_tok];
        while ar_emitted.len() < tree_emitted.len() {
            let logits = f32s(&ar_inner.decoder.step(*ar_emitted.last().unwrap()).unwrap());
            ar_emitted.push(argmax(&logits));
        }
        assert_eq!(
            tree_emitted, ar_emitted,
            "greedy Metal Solo Verify Tree with rope_delta=-48 must match sequential AR token-for-token"
        );
        let last_tok = *tree_emitted.last().unwrap();
        let tree_next = f32s(&tree_inner.decoder.step(last_tok).unwrap());
        let ar_next = f32s(&ar_inner.decoder.step(last_tok).unwrap());
        let (rel, max_abs) = rel_l2(&tree_next, &ar_next);
        assert!(
            rel < 5e-2,
            "post-finish AR step diverged after Metal Solo Verify Tree: rel_l2={rel} max_abs={max_abs}"
        );
        assert_eq!(argmax(&tree_next), argmax(&ar_next));
    }

    // Part 2: End-to-end fresh-image `session_start` on multimodal Metal Inner
    // covering BOTH greedy AND sampled (`temperature = 0.8, top_k = 4`) Metal
    // Solo Verify Tree.
    {
        let (_dir, gguf_path) = build_metal_single_pass_mm_fixture();
        let tok_dir = TempDir::new("qwen4-longctx-mm-tok");
        let tok = mm_session_tokenizer(tok_dir.path());
        let img = encode_solid_png(32, 32, [180, 90, 40]);
        // 8 text tokens after 64 visual tokens -> `last_image_end = 66`,
        // `prompt_len = 77 >= 68 = 66.next_multiple_of(4)`, so post-prefill
        // `positions.is_empty() && rope_delta != 0` and sparse Regime 2/3 active!
        let user_msg = image_user_msg(&img, "describe t10 t11 t12 t13 t14 t15 t16");
        let cancelled = Arc::new(AtomicBool::new(false));

        let open_mm = |with_draft: bool| {
            let mut inner = open_direct_metal_mm_inner(&gguf_path, 512);
            Arc::make_mut(&mut inner.decoder.config).eos_token_id = 60_001;
            inner.tokenizer = Arc::clone(&tok);
            if with_draft {
                let draft = build_matching_draft(&inner.decoder.config);
                inner.set_draft(Some(draft)).unwrap();
            }
            inner
        };

        // 2a. Fresh-image greedy Metal Solo Verify Tree vs plain AR `session_start`.
        let mut greedy_tree = open_mm(true);
        let init_propose_cost_g = greedy_tree.draft.as_ref().unwrap().propose_cost_for_test(1);
        let greedy_res = session_start(
            &mut greedy_tree,
            vec![image_user_msg(&img, "describe t10 t11 t12 t13 t14 t15 t16")],
            ChatConfig {
                max_new_tokens: Some(8),
                temperature: Some(0.0),
                repetition_penalty: Some(1.0),
                presence_penalty: Some(0.0),
                frequency_penalty: Some(0.0),
                enable_mtp: Some(true),
                mtp_depth: Some(7),
                mtp_adaptive_depth: Some(false),
                reuse_cache: Some(true),
                report_performance: Some(true),
                ..Default::default()
            },
            &cancelled,
        )
        .unwrap();

        let mut greedy_ar = open_mm(false);
        let ar_res = session_start(
            &mut greedy_ar,
            vec![user_msg],
            ChatConfig {
                max_new_tokens: Some(8),
                temperature: Some(0.0),
                repetition_penalty: Some(1.0),
                presence_penalty: Some(0.0),
                frequency_penalty: Some(0.0),
                enable_mtp: Some(false),
                reuse_cache: Some(true),
                ..Default::default()
            },
            &cancelled,
        )
        .unwrap();

        assert_eq!(greedy_res.num_tokens, 8);
        assert_eq!(ar_res.num_tokens, 8);
        assert!(greedy_tree.decoder.rope_delta != 0);
        assert!(greedy_tree.decoder.positions.is_empty());
        assert!(!greedy_tree.decoder.has_pending_tree_commit());
        assert!(
            greedy_tree
                .draft
                .as_ref()
                .unwrap()
                .propose_cost_for_test(1)
                .to_bits()
                != init_propose_cost_g.to_bits(),
            "fresh-image greedy session_start must run Metal Solo Verify Tree (updating propose_cost)"
        );
        assert_eq!(
            greedy_tree.decoder.history, greedy_ar.decoder.history,
            "fresh-image greedy Metal Solo Verify Tree history must match AR exactly"
        );
        assert_eq!(greedy_res.raw_text, ar_res.raw_text);
        drop(greedy_tree);
        drop(greedy_ar);

        // 2b. Fresh-image SAMPLED (`temperature = 0.8, top_k = 4`) Metal Solo Verify Tree.
        let mut sampled_tree = open_mm(true);
        let init_propose_cost_s = sampled_tree
            .draft
            .as_ref()
            .unwrap()
            .propose_cost_for_test(1);
        let sampled_res = session_start(
            &mut sampled_tree,
            vec![image_user_msg(&img, "describe t10 t11 t12 t13 t14 t15 t16")],
            ChatConfig {
                max_new_tokens: Some(8),
                temperature: Some(0.8),
                top_k: Some(4),
                top_p: Some(1.0),
                min_p: Some(0.0),
                repetition_penalty: Some(1.0),
                presence_penalty: Some(0.0),
                frequency_penalty: Some(0.0),
                enable_mtp: Some(true),
                mtp_depth: Some(7),
                mtp_adaptive_depth: Some(false),
                reuse_cache: Some(true),
                report_performance: Some(true),
                ..Default::default()
            },
            &cancelled,
        )
        .unwrap();
        assert_eq!(sampled_res.num_tokens, 8);
        assert!(sampled_tree.decoder.rope_delta != 0);
        assert!(sampled_tree.decoder.positions.is_empty());
        assert!(!sampled_tree.decoder.has_pending_tree_commit());
        assert!(
            sampled_res
                .performance
                .as_ref()
                .and_then(|p| p.mtp_cycles)
                .unwrap_or(0)
                > 0,
            "sampled fresh-image turn must run speculative cycles"
        );
        if sampled_tree_hw_supported() {
            assert!(
                sampled_tree
                    .draft
                    .as_ref()
                    .unwrap()
                    .propose_cost_for_test(1)
                    .to_bits()
                    != init_propose_cost_s.to_bits(),
                "fresh-image sampled session_start must execute Metal Solo Verify Tree (updating propose_cost)"
            );
        }

        // Verify post-sampled-tree KV/GDN state matches cold AR replaying the
        // exact same generated tokens on a fresh multimodal Inner!
        let prompt_len = sampled_res.prompt_tokens as usize;
        let gen_tokens = sampled_tree.decoder.history[prompt_len..].to_vec();
        assert!(
            gen_tokens.len() == 7 || gen_tokens.len() == 8,
            "expected 7 or 8 forwarded tokens in decoder.history, got {}",
            gen_tokens.len()
        );
        let next_tok = gen_tokens[0];
        let mut replay_ar = open_mm(false);
        let _ = session_start(
            &mut replay_ar,
            vec![image_user_msg(&img, "describe t10 t11 t12 t13 t14 t15 t16")],
            ChatConfig {
                max_new_tokens: Some(1),
                temperature: Some(0.0),
                enable_mtp: Some(false),
                reuse_cache: Some(true),
                ..Default::default()
            },
            &cancelled,
        )
        .unwrap();
        assert_eq!(replay_ar.decoder.history.len(), prompt_len);
        for &t in &gen_tokens {
            let _ = replay_ar.decoder.step(t).unwrap();
        }
        let sampled_next = f32s(&sampled_tree.decoder.step(next_tok).unwrap());
        let replay_next = f32s(&replay_ar.decoder.step(next_tok).unwrap());
        let (rel, max_abs) = rel_l2(&sampled_next, &replay_next);
        assert!(
            rel < 5e-2,
            "post-sampled-tree KV/GDN state diverged from cold AR replay: rel_l2={rel} max_abs={max_abs}"
        );
        assert_eq!(argmax(&sampled_next), argmax(&replay_next));
    }
}

#[test]
fn draft_stepper_post_image_sub4_transition_activates_metal_tree_with_sam_sync() {
    if !metal_ready() {
        return;
    }
    let _host = memory::scoped_fixture_host();
    let (_dir, gguf_path) = build_metal_single_pass_fixture();

    // Prompt len = 70 with a repeating 8-token suffix pattern (for SAM lookup),
    // and `media_prompt_len = 70` -> `aligned = 70.next_multiple_of(4) = 72 > 70`,
    // so `positions` stays non-empty at turn start (`<4`-token post-image window).
    let mut prompt = prompt_tokens(54, 11);
    let pattern = [12u32, 19, 27, 35, 41, 48, 53, 59];
    prompt.extend_from_slice(&pattern);
    prompt.extend_from_slice(&pattern);
    assert_eq!(prompt.len(), 70);

    let mut inner = open_direct_metal_inner(&gguf_path, 256);
    let draft = build_matching_draft(&inner.decoder.config);
    inner.set_draft(Some(Arc::clone(&draft))).unwrap();
    inner.activate_paged_seq(1).unwrap();
    inner.decoder.draft_taps_on(&draft).unwrap();
    let prefill_logits = f32s(&inner.decoder.prefill_chunk(&prompt, None, true).unwrap());
    inner.decoder.media_prompt_len = prompt.len(); // aligned = 72 > 70
    inner.decoder.positions = (0..prompt.len()).map(|i| [i as i64; 3]).collect();
    inner.decoder.rope_delta = -48;

    // Matching AR reference with identical initial media_prompt_len / positions / rope_delta.
    let mut ar = open_direct_metal_inner(&gguf_path, 256);
    ar.activate_paged_seq(1).unwrap();
    let ar_prefill = f32s(&ar.decoder.prefill_chunk(&prompt, None, true).unwrap());
    ar.decoder.media_prompt_len = prompt.len();
    ar.decoder.positions = (0..prompt.len()).map(|i| [i as i64; 3]).collect();
    ar.decoder.rope_delta = -48;

    let first_tok = argmax(&prefill_logits);
    assert_eq!(first_tok, argmax(&ar_prefill));
    let greedy_params = extract_chat_params(&ChatConfig {
        temperature: Some(0.0),
        ..Default::default()
    });

    let mut emitted = vec![first_tok];
    {
        let mut stepper = inner
            .draft_stepper(decoder::DRAFT_VERIFY_ROWS)
            .unwrap()
            .expect("draft attached");
        assert!(
            !stepper.decoder().positions.is_empty(),
            "positions must stay populated while history.len() (70) < aligned (72)"
        );
        assert!(
            !stepper.supports_tree_verify(),
            "cycle 0 with !positions.is_empty() must run linear fallback"
        );
        assert!(!stepper.supports_sampled_tree_verify());

        // Drive linear fallback cycles WITHOUT calling `observe_emitted_tokens`
        // (matching the engine loop when `supports_tree_verify()` is false)
        // until `history.len() >= 72` clears `positions` and activates tree mode!
        let mut linear_cycles = 0usize;
        while !stepper.supports_tree_verify() {
            let anchor = *emitted.last().unwrap();
            let mut proposal = stepper
                .propose(anchor, 3, &greedy_params, &mut rand::rng())
                .unwrap();
            let mut verify_ids = vec![anchor];
            verify_ids.extend(proposal.draft_ids.iter().map(|&d| d as u32));
            let logits = stepper.verify(&verify_ids).unwrap().logits;
            let (k, boundary) = accept_dspark_proposal(
                &logits,
                &mut proposal,
                &emitted,
                &greedy_params,
                &mut rand::rng(),
                None,
            )
            .unwrap();
            stepper.commit(1 + k, verify_ids.len()).unwrap();
            emitted.extend_from_slice(&verify_ids[1..1 + k]);
            emitted.push(boundary);
            linear_cycles += 1;
            assert!(
                linear_cycles <= 3,
                "post-image sub-4 transition must clear positions within <= 2 linear cycles"
            );
        }
        assert!(linear_cycles >= 1);
        assert!(
            stepper.decoder().positions.is_empty(),
            "crossing aligned=72 must clear decoder.positions"
        );
        assert!(stepper.decoder().history.len() >= 72);
        assert!(stepper.supports_tree_verify());
        assert_eq!(
            stepper.supports_sampled_tree_verify(),
            sampled_tree_hw_supported()
        );

        // Now run 2 Metal Solo Verify Tree cycles: `verify_tree_metal_impl`
        // lazily syncs SAM `lookup_index` from `decoder.history + anchor`!
        for _ in 0..2 {
            let anchor = *emitted.last().unwrap();
            let res = stepper.verify_tree_greedy(anchor, 8, 7).unwrap();
            assert!(!res.emitted_tokens.is_empty());
            stepper
                .commit_tree(&res.accepted_nodes, res.is_contiguous_prefix)
                .unwrap();
            stepper.observe_emitted_tokens(&res.emitted_tokens);
            emitted.extend_from_slice(&res.emitted_tokens);
        }
        stepper.finish().unwrap();
    }
    assert!(!inner.decoder.has_pending_tree_commit());
    assert!(inner.decoder.positions.is_empty());

    // Sequential AR reference must reproduce every emitted token + 2 post-finish steps.
    let mut ar_emitted = vec![first_tok];
    while ar_emitted.len() < emitted.len() {
        let l = f32s(&ar.decoder.step(*ar_emitted.last().unwrap()).unwrap());
        ar_emitted.push(argmax(&l));
    }
    assert_eq!(
        emitted, ar_emitted,
        "linear -> Metal Solo Verify Tree post-image transition must match AR exactly"
    );
    let mut tok = *emitted.last().unwrap();
    for step_idx in 0..2 {
        let l_got = f32s(&inner.decoder.step(tok).unwrap());
        let l_ar = f32s(&ar.decoder.step(tok).unwrap());
        let (rel, max_abs) = rel_l2(&l_got, &l_ar);
        assert!(
            rel < 5e-2,
            "post-transition AR step {step_idx} diverged: rel_l2={rel} max_abs={max_abs}"
        );
        assert_eq!(argmax(&l_got), argmax(&l_ar));
        tok = argmax(&l_ar);
    }
}

#[test]
fn draft_stepper_drop_uncommitted_tree_metal_rolls_back_cleanly() {
    if !metal_ready() {
        return;
    }
    let _host = memory::scoped_fixture_host();
    let (_dir, gguf_path) = build_metal_single_pass_fixture();
    let prompt = prompt_tokens(70, 23);

    let mut inner = open_direct_metal_inner(&gguf_path, 256);
    let draft = build_matching_draft(&inner.decoder.config);
    inner.set_draft(Some(Arc::clone(&draft))).unwrap();
    inner.activate_paged_seq(1).unwrap();
    inner.decoder.draft_taps_on(&draft).unwrap();
    let prefill_logits = f32s(&inner.decoder.prefill_chunk(&prompt, None, true).unwrap());
    inner.decoder.positions.clear();
    inner.decoder.rope_delta = -48;

    // Untouched AR twin for parity after uncommitted-tree rollback.
    let mut ar = open_direct_metal_inner(&gguf_path, 256);
    ar.activate_paged_seq(1).unwrap();
    let _ = f32s(&ar.decoder.prefill_chunk(&prompt, None, true).unwrap());
    ar.decoder.positions.clear();
    ar.decoder.rope_delta = -48;

    let anchor = argmax(&prefill_logits);
    let history_before = inner.decoder.history.clone();
    let kv_before = inner
        .decoder
        .paged
        .as_ref()
        .unwrap()
        .request_tokens()
        .to_vec();

    // 1. Call `verify_tree_greedy` (writes `tree_nodes` KV tokens into the
    //    paged pool), then drop `DraftStepper` WITHOUT calling `commit_tree`
    //    or `finish()`. `Drop` must roll back KV tokens and clear pending state.
    {
        let mut stepper = inner
            .draft_stepper(decoder::DRAFT_VERIFY_ROWS)
            .unwrap()
            .expect("draft attached");
        assert!(stepper.supports_tree_verify());
        let res = stepper.verify_tree_greedy(anchor, 8, 7).unwrap();
        assert!(res.tree_nodes >= 2);
        let kv_during = stepper
            .decoder()
            .paged
            .as_ref()
            .unwrap()
            .request_tokens()
            .len();
        assert_eq!(
            kv_during,
            kv_before.len() + res.tree_nodes,
            "uncommitted verify_tree_greedy must hold tentative KV tokens until commit or drop"
        );
    }

    assert_eq!(
        inner.decoder.history, history_before,
        "dropping uncommitted Verified::TreeMetal must preserve decoder.history"
    );
    assert_eq!(
        inner.decoder.paged.as_ref().unwrap().request_tokens(),
        kv_before.as_slice(),
        "dropping uncommitted Verified::TreeMetal must roll back KV request_tokens"
    );
    assert!(
        !inner.decoder.has_pending_tree_commit(),
        "drop must not leave a pending deferred tree commit"
    );
    assert!(
        inner
            .decoder
            .paged
            .as_ref()
            .unwrap()
            .pending_pool_write_arrays_for_eval()
            .is_empty(),
        "drop must not leave dangling pending pool writes"
    );

    // 2. Verify decoder is completely unpoisoned: 2 AR steps match untouched AR.
    let mut tok = anchor;
    for step_idx in 0..2 {
        let got_l = f32s(&inner.decoder.step(tok).unwrap());
        let ref_l = f32s(&ar.decoder.step(tok).unwrap());
        let (rel, max_abs) = rel_l2(&got_l, &ref_l);
        assert!(
            rel < 5e-2,
            "AR step {step_idx} after uncommitted tree drop diverged: rel_l2={rel} max_abs={max_abs}"
        );
        assert_eq!(argmax(&got_l), argmax(&ref_l));
        tok = argmax(&ref_l);
    }

    // 3. Also verify dropping AFTER `commit_tree` without `finish()` flushes
    //    deferred taps and pending commits cleanly without poisoning the lane.
    {
        let mut stepper = inner
            .draft_stepper(decoder::DRAFT_VERIFY_ROWS)
            .unwrap()
            .expect("draft attached");
        assert!(stepper.supports_tree_verify());
        let res = stepper.verify_tree_greedy(tok, 8, 7).unwrap();
        stepper
            .commit_tree(&res.accepted_nodes, res.is_contiguous_prefix)
            .unwrap();
        // Drop without calling `finish()`.
    }
    assert!(
        !inner.decoder.has_pending_tree_commit(),
        "dropping committed DraftStepper without finish() must drain pending tree commits"
    );
    let lane_ctx = inner
        .draft_lane_context(1)
        .expect("seq 1 draft lane must exist");
    assert_eq!(
        lane_ctx.token_history(),
        inner.decoder.history.as_slice(),
        "dropping committed DraftStepper without finish() must flush deferred taps into draft context"
    );
}

// ============================================================================
// Area 7: Codex Round 1 adversarial review regressions:
// 1. Non-destructive optional Metal tree KV reservation + 1-row SSD fallback
// 2. Checked post-eval GPU stream sync in `propose_solo_tree_metal_fused`
// 3. Metal BF16 vision identity invalidates prior `qwen4-vision-v1` caches
// ============================================================================

fn make_longctx_ssd_plan(
    c: &Config,
    virtual_window_tokens: u32,
    physical_window_tokens: u32,
    hot_slots_per_layer: u32,
) -> SsdKvPlan {
    let num_layers = full_attention_layers(c);
    let slab_tokens = mlx_core::models::qwen4_exp::ssd_kv::SSD_KV_SLAB_BLOCKS * SSD_KV_PAGE_TOKENS;
    let aggregate_window_tokens = (virtual_window_tokens as usize)
        .div_ceil(slab_tokens)
        .max(1)
        .saturating_mul(slab_tokens);
    let max_logical_blocks = aggregate_window_tokens / SSD_KV_PAGE_TOKENS;
    let num_idx_pages = max_logical_blocks.div_ceil(SSD_KV_INDEX_ROWS_PER_PAGE);
    let index_bytes =
        (num_layers as u64) * (num_idx_pages as u64) * (SSD_KV_INDEX_PAGE_BYTES as u64);
    let scale_sidecar_bytes = (num_layers as u64)
        * (max_logical_blocks as u64)
        * (mlx_core::models::qwen4_exp::ssd_kv::SSD_KV_SCALE_BYTES_PER_BLOCK as u64);
    let hot_bytes =
        (num_layers as u64) * u64::from(hot_slots_per_layer) * (SSD_KV_RECORD_BYTES as u64);
    let topk = c.indexer_budget / c.indexer_compress_ratio.max(1);
    let max_concurrent_lanes = ((hot_slots_per_layer as usize) / (topk + 4).max(1))
        .clamp(1, mlx_core::models::qwen4_exp::MAX_LANES);
    SsdKvPlan {
        format: mlx_core::models::qwen4_exp::ssd_kv::SsdKvFormat::Int8,
        virtual_window_tokens,
        physical_window_tokens,
        aggregate_window_tokens,
        max_concurrent_lanes,
        num_layers,
        hot_slots_per_layer,
        index_bytes,
        scale_sidecar_bytes,
        budget_bytes: index_bytes + scale_sidecar_bytes + hot_bytes + (16 << 20),
    }
}

fn open_direct_metal_int8_inner(
    gguf_path: &Path,
    initial_blocks: u32,
    max_blocks: u32,
    physical_window: u32,
    ssd_kv_plan: Option<SsdKvPlan>,
    context_window: usize,
) -> Inner {
    let mut inner = open_direct_metal_inner(gguf_path, context_window);
    Arc::make_mut(&mut inner.decoder.config).kv_format = KvFormat::Int8;
    let c = inner.decoder.config.as_ref().clone();
    let adapter = paged::create_with_blocks(&c, initial_blocks, max_blocks).unwrap();
    let bytes_per_block = adapter.bytes_per_block().unwrap();
    inner.decoder.paged = Some(adapter);
    inner.decoder.context_window = context_window;

    let mut memory_plan = MemoryPlan::with_dynamic(memory::WORKING_BYTES);
    memory_plan.pool = Some(PoolPlan {
        max_blocks,
        runway_blocks: initial_blocks,
        initial_blocks,
        bytes_per_block,
        lane: LanePlan {
            window: ContextBounds {
                window: c.served_context_tokens().max(physical_window),
                resident: physical_window,
            },
            lane_bytes: memory::row_state_bytes(&c),
            extent_pages: 0,
            capacity_pages: u64::from(max_blocks),
            kv_bytes: u64::from(max_blocks) * bytes_per_block,
            transient_bytes: 0,
            minimum_bytes: 0,
        },
        lanes: 1,
    });
    inner.memory_plan = memory_plan;
    inner.ssd_kv_plan = ssd_kv_plan;
    inner.in_chat_barrier = true;
    inner
}

#[test]
fn draft_stepper_metal_tree_shrinks_without_evicting_or_migrating_and_falls_back_to_ssd() {
    if !metal_ready() || mlx_core::accelerator::cuda_ops_available() {
        return;
    }
    let _host = memory::scoped_fixture_host();
    let (_dir, gguf_path) = build_metal_single_pass_fixture();
    let probe_inner = open_direct_metal_inner(&gguf_path, 256);
    let mut int8_cfg = probe_inner.decoder.config.as_ref().clone();
    int8_cfg.kv_format = KvFormat::Int8;
    let draft = build_matching_draft(&int8_cfg);
    drop(probe_inner);

    let virtual_window = 512u32;
    let physical_window = 320u32;
    let ssd_plan = make_longctx_ssd_plan(&int8_cfg, virtual_window, physical_window, 36);

    // ------------------------------------------------------------------
    // Part A: Pool fits 4 rows but NOT 12 rows (idle Peer B holds blocks 4..5
    // in a 6-block pool, Owner A is at position 124 with 4 free slots left in
    // block 3, and `ssd_kv_plan` is armed). Optional tree reservation MUST
    // shrink cleanly to `<= 4` rows WITHOUT evicting Peer B and WITHOUT
    // migrating to `SsdKvPool`.
    // ------------------------------------------------------------------
    {
        let mut cand = open_direct_metal_int8_inner(
            &gguf_path,
            6,
            6,
            physical_window,
            Some(ssd_plan),
            virtual_window as usize,
        );
        cand.set_draft(Some(Arc::clone(&draft))).unwrap();

        let mut ar = open_direct_metal_int8_inner(
            &gguf_path,
            16,
            16,
            virtual_window,
            None,
            virtual_window as usize,
        );

        // Park idle Peer B (seq 2, 2 blocks = 64 tokens) in `cand.rows`.
        let peer_prompt = prompt_tokens(64, 7);
        cand.activate_paged_seq(2).unwrap();
        let _ = cand
            .decoder
            .prefill_chunk(&peer_prompt, None, true)
            .unwrap();
        assert_eq!(
            cand.decoder
                .paged
                .as_ref()
                .unwrap()
                .block_table_for(2)
                .unwrap()
                .num_blocks(),
            2
        );

        // Activate Owner A (seq 1) with 124 tokens -> 4 blocks (128 slots, 4 free).
        // Total pool usage = 2 + 4 = 6/6 blocks!
        let owner_prompt = prompt_tokens(124, 19);
        cand.activate_paged_seq(1).unwrap();
        cand.decoder.draft_taps_on(&draft).unwrap();
        assert!(cand.rows.contains_key(&2), "Peer B must be parked in rows");
        let p_cand = f32s(
            &cand
                .decoder
                .prefill_chunk(&owner_prompt, None, true)
                .unwrap(),
        );

        ar.activate_paged_seq(1).unwrap();
        let p_ar = f32s(&ar.decoder.prefill_chunk(&owner_prompt, None, true).unwrap());
        let first_tok = argmax(&p_cand);
        assert_eq!(first_tok, argmax(&p_ar));

        let mut emitted = vec![first_tok];
        {
            let mut stepper = cand
                .draft_stepper(decoder::DRAFT_VERIFY_ROWS)
                .unwrap()
                .expect("draft attached");
            assert!(stepper.supports_tree_verify());
            stepper.observe_emitted_tokens(&owner_prompt);
            stepper.observe_emitted_tokens(&[first_tok]);

            let res = stepper.verify_tree_greedy(first_tok, 12, 11).unwrap();
            assert!(
                res.tree_nodes <= 4,
                "optional 12-node tree must shrink to <= 4 rows fitting current block, got {}",
                res.tree_nodes
            );
            assert!(
                stepper.decoder().paged.is_some() && stepper.decoder().ssd_kv.is_none(),
                "shrinking optional wider tree must NOT trigger SSD KV migration"
            );
            stepper
                .commit_tree(&res.accepted_nodes, res.is_contiguous_prefix)
                .unwrap();
            emitted.extend_from_slice(&res.emitted_tokens);
            stepper.finish().unwrap();
        }
        assert!(
            cand.evicted_barrier_seqs.is_empty(),
            "shrinking optional wider tree must NOT evict idle Peer B, evicted={:?}",
            cand.evicted_barrier_seqs
        );
        assert!(
            cand.rows.contains_key(&2)
                && cand
                    .decoder
                    .paged
                    .as_ref()
                    .unwrap()
                    .block_table_for(2)
                    .is_some(),
            "idle Peer B must remain resident in rows and LayerKVPool"
        );
        let mut ar_emitted = vec![first_tok];
        while ar_emitted.len() < emitted.len() {
            let l = f32s(&ar.decoder.step(*ar_emitted.last().unwrap()).unwrap());
            ar_emitted.push(argmax(&l));
        }
        assert_eq!(
            emitted, ar_emitted,
            "shrunk Metal verify tree must match AR token-for-token"
        );

        // Part A2: Advance Owner A to exact block boundary (128 tokens, 0 free
        // slots while Peer B still holds blocks 4..5). Now even 1 row cannot fit,
        // so `ensure_kv_headroom(..., 129)` evicts Peer B and runs a 1-node
        // root-only Metal verify tree without migrating to SSD!
        let mut tok = *emitted.last().unwrap();
        while cand.decoder.history.len() < 128 {
            let l_c = f32s(&cand.decoder.step(tok).unwrap());
            let l_a = f32s(&ar.decoder.step(tok).unwrap());
            tok = argmax(&l_a);
            assert_eq!(argmax(&l_c), tok);
        }
        assert_eq!(cand.decoder.history.len(), 128);
        assert!(cand.rows.contains_key(&2));
        {
            let mut stepper = cand
                .draft_stepper(decoder::DRAFT_VERIFY_ROWS)
                .unwrap()
                .expect("draft attached");
            assert!(stepper.supports_tree_verify());
            let res = stepper.verify_tree_greedy(tok, 12, 11).unwrap();
            assert_eq!(
                res.tree_nodes, 1,
                "1-row barrier reclaim must fall back to 1-node root-only Metal tree"
            );
            assert_eq!(res.accepted_nodes, vec![0]);
            assert_eq!(res.emitted_tokens.len(), 1);
            assert!(
                stepper.decoder().paged.is_some() && stepper.decoder().ssd_kv.is_none(),
                "evicting idle Peer B should satisfy 1 row in RAM without migrating to SSD"
            );
            stepper
                .commit_tree(&res.accepted_nodes, res.is_contiguous_prefix)
                .unwrap();
            let l_a = f32s(&ar.decoder.step(tok).unwrap());
            assert_eq!(res.emitted_tokens[0], argmax(&l_a));
            stepper.finish().unwrap();
        }
        assert!(
            cand.evicted_barrier_seqs.contains(&2),
            "genuine 1-row shortage must reclaim idle Peer B"
        );
    }

    // ------------------------------------------------------------------
    // Part B: Headroom-capped dynamic pool (`initial = 6, max = 10`, probe
    // capped at `6` blocks = 192 tokens) with `ssd_kv_plan` active at
    // `position = 192` (0 free slots, `192 + 16 = 208 <= physical_window = 320`
    // so `supports_tree_verify()` is `true`). Even 1 row cannot fit -> final
    // 1-row `ensure_kv_headroom` migrates to `SsdKvPool` -> `verify_tree_greedy`
    // + `commit_tree` succeeds via the 1-row SSD anchor fallback (instead of
    // aborting!), `supports_tree_verify()` flips to `false`, and subsequent
    // linear SSD cycles match AR token-for-token!
    // ------------------------------------------------------------------
    {
        let mut cand = open_direct_metal_int8_inner(
            &gguf_path,
            6,
            10,
            physical_window,
            Some(ssd_plan),
            virtual_window as usize,
        );
        {
            let adapter = cand.decoder.paged.as_mut().unwrap();
            adapter.set_extent_growth(1);
            adapter.set_grow_headroom_probe_override(Some(Arc::new(|req| Ok(req.min(6)))));
        }
        cand.set_draft(Some(Arc::clone(&draft))).unwrap();

        let mut ar = open_direct_metal_int8_inner(
            &gguf_path,
            16,
            16,
            virtual_window,
            None,
            virtual_window as usize,
        );

        let prompt_192 = prompt_tokens(192, 41);
        cand.activate_paged_seq(1).unwrap();
        cand.decoder.draft_taps_on(&draft).unwrap();
        let p_cand = f32s(&cand.decoder.prefill_chunk(&prompt_192, None, true).unwrap());

        ar.activate_paged_seq(1).unwrap();
        let p_ar = f32s(&ar.decoder.prefill_chunk(&prompt_192, None, true).unwrap());
        let first_tok = argmax(&p_cand);
        assert_eq!(first_tok, argmax(&p_ar));
        assert!(cand.decoder.paged.is_some() && cand.decoder.ssd_kv.is_none());

        let greedy_params = extract_chat_params(&ChatConfig {
            temperature: Some(0.0),
            ..Default::default()
        });
        let mut emitted = vec![first_tok];
        {
            let mut stepper = cand
                .draft_stepper(decoder::DRAFT_VERIFY_ROWS)
                .unwrap()
                .expect("draft attached");
            assert!(
                stepper.supports_tree_verify(),
                "192 + 16 <= 320 starts with Metal tree verify active"
            );
            stepper.observe_emitted_tokens(&prompt_192);
            stepper.observe_emitted_tokens(&[first_tok]);

            let res = stepper
                .verify_tree_greedy(first_tok, 12, 11)
                .expect("1-row SSD migration fallback must succeed instead of aborting the turn");
            assert_eq!(res.tree_nodes, 1);
            assert_eq!(res.accepted_nodes, vec![0]);
            assert_eq!(res.emitted_tokens.len(), 1);
            assert_eq!(res.draft_count, 0);
            assert_eq!(res.accepted_draft_count, 0);
            assert!(res.is_contiguous_prefix);
            assert!(
                stepper.decoder().paged.is_none() && stepper.decoder().ssd_kv.is_some(),
                "final 1-row ensure_kv_headroom must have migrated lane to SsdKvPool"
            );

            // Commit 1-row SSD fallback cleanly via `commit_tree`.
            stepper
                .commit_tree(&res.accepted_nodes, res.is_contiguous_prefix)
                .unwrap();
            emitted.extend_from_slice(&res.emitted_tokens);
            assert_eq!(stepper.decoder().history.len(), 193);
            assert_eq!(
                stepper
                    .decoder()
                    .ssd_kv
                    .as_ref()
                    .unwrap()
                    .request_tokens()
                    .len(),
                193
            );
            assert!(
                !stepper.supports_tree_verify(),
                "supports_tree_verify must flip to false once migrated to SsdKvPool"
            );
            assert!(
                !stepper.supports_sampled_tree_verify(),
                "supports_sampled_tree_verify must flip to false once migrated to SsdKvPool"
            );

            // Continue seamlessly on SSD-backed linear speculation for 2 cycles.
            for _ in 0..2 {
                let anchor = *emitted.last().unwrap();
                let mut proposal = stepper
                    .propose(anchor, 3, &greedy_params, &mut rand::rng())
                    .unwrap();
                let mut verify_ids = vec![anchor];
                verify_ids.extend(proposal.draft_ids.iter().map(|&d| d as u32));
                let logits = stepper.verify(&verify_ids).unwrap().logits;
                let (k, boundary) = accept_dspark_proposal(
                    &logits,
                    &mut proposal,
                    &emitted,
                    &greedy_params,
                    &mut rand::rng(),
                    None,
                )
                .unwrap();
                stepper.commit(1 + k, verify_ids.len()).unwrap();
                emitted.extend_from_slice(&verify_ids[1..1 + k]);
                emitted.push(boundary);
            }
            stepper.finish().unwrap();
        }
        assert!(cand.decoder.paged.is_none() && cand.decoder.ssd_kv.is_some());

        let mut ar_emitted = vec![first_tok];
        while ar_emitted.len() < emitted.len() {
            let l = f32s(&ar.decoder.step(*ar_emitted.last().unwrap()).unwrap());
            ar_emitted.push(argmax(&l));
        }
        assert_eq!(
            emitted, ar_emitted,
            "1-row SSD fallback + subsequent SSD linear speculative cycles must match AR exactly"
        );
    }

    // ------------------------------------------------------------------
    // Part B2: Aborting an uncommitted 1-row SSD fallback via
    // `commit_tree(&[], false)` must cleanly roll back `decoder.history`
    // and `ssd_kv` to `position = 192` so subsequent linear steps match AR!
    // ------------------------------------------------------------------
    {
        let mut cand = open_direct_metal_int8_inner(
            &gguf_path,
            6,
            10,
            physical_window,
            Some(ssd_plan),
            virtual_window as usize,
        );
        {
            let adapter = cand.decoder.paged.as_mut().unwrap();
            adapter.set_extent_growth(1);
            adapter.set_grow_headroom_probe_override(Some(Arc::new(|req| Ok(req.min(6)))));
        }
        cand.set_draft(Some(Arc::clone(&draft))).unwrap();
        let prompt_192 = prompt_tokens(192, 41);
        cand.activate_paged_seq(1).unwrap();
        cand.decoder.draft_taps_on(&draft).unwrap();
        let p_cand = f32s(&cand.decoder.prefill_chunk(&prompt_192, None, true).unwrap());
        let first_tok = argmax(&p_cand);

        {
            let mut stepper = cand
                .draft_stepper(decoder::DRAFT_VERIFY_ROWS)
                .unwrap()
                .expect("draft attached");
            let res = stepper.verify_tree_greedy(first_tok, 12, 11).unwrap();
            assert_eq!(res.tree_nodes, 1);
            assert!(stepper.decoder().ssd_kv.is_some());
            // Abort the uncommitted 1-row SSD fallback via `commit_tree(&[], false)`.
            stepper.commit_tree(&[], false).unwrap();
            assert_eq!(
                stepper.decoder().history.len(),
                192,
                "aborting 1-row SSD fallback must restore decoder.history to 192"
            );
            assert_eq!(
                stepper
                    .decoder()
                    .ssd_kv
                    .as_ref()
                    .unwrap()
                    .request_tokens()
                    .len(),
                192,
                "aborting 1-row SSD fallback must roll back SsdKvPool to 192"
            );
            // Re-verifying `first_tok` linearly on SSD must reproduce the exact same token!
            let logits = stepper.verify(&[first_tok]).unwrap().logits;
            let row0 = f32s(&logits.slice_axis(1, 0, 1).unwrap());
            assert_eq!(argmax(&row0), res.emitted_tokens[0]);
            stepper.commit(1, 1).unwrap();
            stepper.finish().unwrap();
        }
        assert_eq!(cand.decoder.history.len(), 193);
    }

    // ------------------------------------------------------------------
    // Part C: Same headroom-capped SSD migration boundary driven end-to-end
    // through `ChatBackend::run_paged_turn` in SAMPLED mode (`temperature = 0.8,
    // top_k = 4`): starts at 184 tokens (`184 + 8 = 192` fits `admit_paged_speculative_decode`
    // in RAM!), runs sampled Metal Solo Verify Tree cycles shrinking into the
    // remaining slots up to 192, then crosses 192 inside `verify_tree_metal_impl`
    // -> `verify_anchor_linear_ssd_sampled` + `commit_tree(&[0], true)` and
    // finishes the remaining tokens on `SsdKvPool`!
    // ------------------------------------------------------------------
    {
        let mut cand = open_direct_metal_int8_inner(
            &gguf_path,
            6,
            10,
            physical_window,
            Some(ssd_plan),
            virtual_window as usize,
        );
        {
            let adapter = cand.decoder.paged.as_mut().unwrap();
            adapter.set_extent_growth(1);
            adapter.set_grow_headroom_probe_override(Some(Arc::new(|req| Ok(req.min(6)))));
        }
        cand.set_draft(Some(Arc::clone(&draft))).unwrap();
        let init_propose_cost = cand.draft.as_ref().unwrap().propose_cost_for_test(1);
        cand.activate_paged_seq(1).unwrap();

        let tok_dir = TempDir::new("qwen4-longctx-ssd-sampled-tok");
        let tok = mm_session_tokenizer(tok_dir.path());
        cand.tokenizer = Arc::clone(&tok);
        Arc::make_mut(&mut cand.decoder.config).eos_token_id = 60_001;

        let prompt_184 = prompt_tokens(184, 53);
        let chat_cfg = ChatConfig {
            cache_owner_id: Some("ssd-sampled-owner".to_string()),
            max_new_tokens: Some(16),
            max_new_tokens_is_default: Some(true),
            temperature: Some(0.8),
            top_k: Some(4),
            top_p: Some(1.0),
            min_p: Some(0.0),
            repetition_penalty: Some(1.0),
            presence_penalty: Some(0.0),
            frequency_penalty: Some(0.0),
            enable_mtp: Some(true),
            mtp_depth: Some(7),
            mtp_adaptive_depth: Some(false),
            reuse_cache: Some(true),
            ..Default::default()
        };
        let mut params = cand.resolve_params(&chat_cfg);
        params.cache_salt = 1777;
        params.reuse_cache = true;
        params.max_new_tokens = 16;
        let thinking = cand.thinking_setup(&chat_cfg);
        let plan = TurnPlan {
            is_delta: false,
            input_media: MediaCapabilities::NONE,
            context_media: MediaCapabilities::NONE,
            use_paged_attention: true,
            decoder: DecoderPlan::Speculative(SpeculativeKind::DraftModel),
        };
        let mut whole_args = WholeTurnArgs {
            tokens: &prompt_184,
            tokenizer: &tok,
            eos_id: 60_001,
            config: &chat_cfg,
            params: &params,
            thinking,
            plan,
            sink: None,
            cancelled: None,
            media: MediaInputs {
                images: &[],
                audio: &[],
            },
        };
        let out = ChatBackend::run_paged_turn(&mut cand, &mut whole_args)
            .expect("sampled Metal tree hitting 1-row SSD migration must succeed");
        let TurnOutput::Complete(res) = out else {
            panic!("expected TurnOutput::Complete");
        };
        assert_eq!(res.num_tokens, 16);
        if sampled_tree_hw_supported() {
            assert_ne!(
                cand.draft
                    .as_ref()
                    .unwrap()
                    .propose_cost_for_test(1)
                    .to_bits(),
                init_propose_cost.to_bits(),
                "sampled turn must actually execute Metal Solo Verify Tree before crossing 192 into SSD fallback"
            );
        }
        assert!(
            cand.decoder.paged.is_none() && cand.decoder.ssd_kv.is_some(),
            "sampled turn crossing capped pool must finish migrated on SsdKvPool"
        );
        assert!(cand.decoder.history.len() >= 199);
    }
}

#[test]
fn solo_tree_propose_fused_checks_post_eval_stream_sync_and_quarantines_owner() {
    if !metal_ready() || mlx_core::accelerator::cuda_ops_available() {
        return;
    }
    let _host = memory::scoped_fixture_host();
    let (_dir, gguf_path) = build_metal_single_pass_fixture();
    let prompt = prompt_tokens(70, 29);

    // Part A: `eval_arrays_with_context("qwen4::solo_tree_propose_fused")`
    // succeeds, then `synchronize_gpu_streams_checked("qwen4::solo_tree_propose_fused::sync")`
    // returns an error (simulating a failed deferred KV write command buffer
    // whose event was already signaled before `array::wait()`). Must fail
    // closed, discard pending commit + pool writes, quarantine `seq = 1`, and
    // cause `finalize_paged_turn(true, 0)` to invalidate warm cache!
    {
        let mut inner = open_direct_metal_inner(&gguf_path, 256);
        let draft = build_matching_draft(&inner.decoder.config);
        inner.set_draft(Some(Arc::clone(&draft))).unwrap();
        inner.activate_paged_seq(1).unwrap();
        inner.decoder.draft_taps_on(&draft).unwrap();
        let prefill_logits = f32s(&inner.decoder.prefill_chunk(&prompt, None, true).unwrap());
        let first_tok = argmax(&prefill_logits);

        {
            let mut stepper = inner
                .draft_stepper(decoder::DRAFT_VERIFY_ROWS)
                .unwrap()
                .expect("draft attached");
            assert!(stepper.supports_tree_verify());
            stepper.observe_emitted_tokens(&prompt);
            stepper.observe_emitted_tokens(&[first_tok]);

            // Cycle 1: real Metal solo verify tree + deferred commit arms
            // `has_pending_tree_commit()` for seq 1.
            let res1 = stepper.verify_tree_greedy(first_tok, 8, 7).unwrap();
            stepper
                .commit_tree(&res1.accepted_nodes, res1.is_contiguous_prefix)
                .unwrap();
            assert!(
                stepper.decoder().has_pending_tree_commit(),
                "cycle 1 deferred Metal tree commit must leave pending commit armed for cycle 2 fusion"
            );
            assert_eq!(stepper.decoder().pending_tree_commit_owner(), Some(1));

            // Cycle 2: inject a post-eval GPU stream sync failure AFTER
            // `eval_arrays_with_context("qwen4::solo_tree_propose_fused")` returns Ok.
            let next_anchor = *res1.emitted_tokens.last().unwrap();
            let err = {
                let _fail_sync = mlx_core::array::fail_native_call_at(
                    "qwen4::solo_tree_propose_fused::sync",
                    "injected_post_eval_metal_stream_fault",
                );
                stepper.verify_tree_greedy(next_anchor, 8, 7).err().expect(
                    "post-eval GPU stream fault in propose_solo_tree_metal_fused must fail closed",
                )
            };
            assert!(
                err.reason.contains("injected_post_eval_metal_stream_fault"),
                "unexpected error reason: {}",
                err.reason
            );
            assert!(
                !stepper.decoder().has_pending_tree_commit(),
                "failed post-eval sync must discard pending tree commit"
            );
            assert!(
                stepper
                    .decoder()
                    .paged
                    .as_ref()
                    .unwrap()
                    .pending_pool_write_arrays_for_eval()
                    .is_empty(),
                "failed post-eval sync must discard dirty paged pool writes"
            );
            let q_err = stepper
                .decoder()
                .check_tree_commit_failed(1)
                .expect_err("seq 1 must be quarantined via mark_tree_commit_failed");
            assert!(
                q_err
                    .reason
                    .contains("injected_post_eval_metal_stream_fault")
            );

            // Even with the one-shot fault guard dropped, seq 1 must fail closed!
            let retry_err = stepper
                .verify_tree_greedy(next_anchor, 8, 7)
                .err()
                .expect("quarantined seq 1 must fail closed on subsequent verify_tree_greedy");
            assert!(
                retry_err
                    .reason
                    .contains("injected_post_eval_metal_stream_fault")
            );
        }

        // Turn close must observe the quarantine and invalidate warm reuse!
        inner.finalize_paged_turn(true, 0);
        assert!(
            inner.decoder.history.is_empty(),
            "quarantined seq 1 must invalidate warm decoder history in finalize_paged_turn"
        );
        assert!(
            inner
                .decoder
                .paged
                .as_ref()
                .unwrap()
                .block_table_for(1)
                .is_none(),
            "quarantined seq 1 must release its paged block table in finalize_paged_turn"
        );
    }

    // Part B: If `eval_arrays_with_context("qwen4::solo_tree_propose_fused")`
    // fails AND the rollback `eval_pending_tree_commit` ALSO fails (because
    // the paged KV adapter hit a GPU sync fault), seq 1 must be quarantined
    // via `mark_tree_commit_failed` rather than silently discarded.
    {
        let mut inner = open_direct_metal_inner(&gguf_path, 256);
        let draft = build_matching_draft(&inner.decoder.config);
        inner.set_draft(Some(Arc::clone(&draft))).unwrap();
        inner.activate_paged_seq(1).unwrap();
        inner.decoder.draft_taps_on(&draft).unwrap();
        let prefill_logits = f32s(&inner.decoder.prefill_chunk(&prompt, None, true).unwrap());
        let first_tok = argmax(&prefill_logits);

        // Arm a pending deferred tree commit with dirty pool writes AND latch
        // `gpu_sync_faulted` on the adapter so `eval_pending_tree_commit`
        // inside `eval_res`'s error branch fails closed!
        let lazy = MxArray::ones(&[2, 8], Some(DType::BFloat16))
            .unwrap()
            .add(&MxArray::ones(&[2, 8], Some(DType::BFloat16)).unwrap())
            .unwrap();
        inner.decoder.pending_tree_commit_flush.push(lazy);
        inner.decoder.has_deferred_tree_commit_pool_writes = true;
        inner.decoder.pending_tree_commit_seqs = vec![1];
        inner
            .decoder
            .paged
            .as_mut()
            .unwrap()
            .mark_gpu_sync_faulted();

        {
            let mut stepper = inner
                .draft_stepper(decoder::DRAFT_VERIFY_ROWS)
                .unwrap()
                .expect("draft attached");
            let err = {
                let _fail_eval = mlx_core::array::fail_native_call_at(
                    "qwen4::solo_tree_propose_fused",
                    "injected_fused_eval_fail",
                );
                stepper
                    .verify_tree_greedy(first_tok, 8, 7)
                    .err()
                    .expect("fused eval failure must propagate")
            };
            assert!(err.reason.contains("injected_fused_eval_fail"));
            assert!(
                !stepper.decoder().has_pending_tree_commit(),
                "failed rollback eval_pending_tree_commit must discard pending commit"
            );
            let q_err = stepper
                .decoder()
                .check_tree_commit_failed(1)
                .expect_err("failed rollback eval_pending_tree_commit must quarantine seq 1");
            assert!(
                q_err.reason.contains("tree_commit_rollback"),
                "unexpected quarantine error: {}",
                q_err.reason
            );
        }
    }
}

#[test]
fn metal_vision_bf16_identity_invalidates_prior_v1_persisted_prefixes_preserving_text() {
    if !metal_ready() {
        return;
    }
    let _host = memory::scoped_fixture_host();
    let (_mm_dir, mm_gguf) = build_metal_single_pass_mm_fixture();
    let (_txt_dir, txt_gguf) = build_metal_single_pass_fixture();

    // Open multimodal store to compare prior `qwen4-vision-v1` (metal_bf16 = false)
    // against upgraded Metal BF16 `qwen4-vision-metal-bf16-v2` (metal_bf16 = true).
    let mut store = Store::open_fixture(&mm_gguf, None).unwrap();
    let mut cfg = gguf::config(&store).unwrap();
    let raw = attach_auxiliary(&mut store, &mut cfg, &mm_gguf, None).unwrap();
    let (v1_id, v1_fp) = store
        .vision_identity_parts_for_execution_mode(&raw["vision_config"], false)
        .expect("multimodal store must compute v1 vision identity");
    let (v2_id, v2_fp) = store
        .vision_identity_parts_for_execution_mode(&raw["vision_config"], true)
        .expect("multimodal store must compute Metal BF16 v2 vision identity");
    assert_ne!(
        v1_id, v2_id,
        "Metal BF16 vision execution tag must change Vision::identity()"
    );
    assert_ne!(
        v1_fp, v2_fp,
        "Metal BF16 vision execution tag must change Vision::fingerprint()"
    );

    // Live `Vision` metadata on this host must select the exact active backend tag.
    let mm_inner = open_direct_metal_mm_inner(&mm_gguf, 256);
    let expect_metal_bf16 = mlx_core::accelerator::metal_ops_available()
        && !mlx_core::accelerator::cuda_ops_available();
    if expect_metal_bf16 {
        assert_eq!(mm_inner.vision.identity(), Some(v2_id.as_str()));
        assert_eq!(mm_inner.vision.fingerprint(), v2_fp);
        assert_ne!(mm_inner.vision.identity(), Some(v1_id.as_str()));
        assert_ne!(mm_inner.vision.fingerprint(), v1_fp);
    } else {
        assert_eq!(mm_inner.vision.identity(), Some(v1_id.as_str()));
        assert_eq!(mm_inner.vision.fingerprint(), v1_fp);
    }

    // 1. Persisted disk namespace (`prefix_disk::fingerprint`) must reject
    //    prior-build `qwen4-vision-v1` media prefixes on Metal BF16 builds.
    let pool = mm_inner.decoder.paged.as_ref().unwrap().layer_kv_pool();
    let disk_fp_v1 = prefix_disk::fingerprint(
        "ckpt-mm-test",
        None,
        Some(&v1_id),
        &mm_inner.decoder.config,
        pool,
        32,
        &[],
        None,
        false,
    )
    .unwrap();
    let disk_fp_v2 = prefix_disk::fingerprint(
        "ckpt-mm-test",
        None,
        Some(&v2_id),
        &mm_inner.decoder.config,
        pool,
        32,
        &[],
        None,
        false,
    )
    .unwrap();
    assert_ne!(
        disk_fp_v1, disk_fp_v2,
        "prior-build qwen4-vision-v1 disk prefix namespace must NOT match upgraded Metal BF16 namespace"
    );

    // 2. RAM/block-key media cache (`pass_invariant_media_keys`) must also
    //    reject prior-build `v1_fp` lookups on upgraded Metal BF16 builds.
    let mut tokens = prompt_tokens(128, 3);
    for t in &mut tokens[32..96] {
        *t = IMAGE_TOKEN_ID as u32;
    }
    let image_spans = [(32usize, 96usize)];
    let image_positions: Vec<(u32, u64)> = (32u32..96)
        .map(|pos| (pos, 0xDEAD_BEEF_1234_5678u64))
        .collect();
    let keys_v1 =
        prefix_state::pass_invariant_media_keys(&tokens, v1_fp, &image_spans, &image_positions);
    let keys_v2 =
        prefix_state::pass_invariant_media_keys(&tokens, v2_fp, &image_spans, &image_positions);
    assert_eq!(keys_v1.len(), 4);
    assert_eq!(keys_v2.len(), 4);
    // Pre-image pure-text block (block 0: tokens 0..32) stays shared, while
    // the first image-bearing block (block 1) binds `vision_fingerprint` so
    // the entire post-image prefix-state chain diverges across v1 vs Metal BF16 v2!
    assert_eq!(
        keys_v1[0], keys_v2[0],
        "pure-text block before the first image remains vision-independent"
    );
    assert_ne!(
        keys_v1[1], keys_v2[1],
        "first image-bearing block key must diverge between v1 and Metal BF16 v2"
    );
    assert_ne!(
        keys_v1, keys_v2,
        "overall pass_invariant_media_keys must diverge between v1 and Metal BF16 v2"
    );

    // 3. Pure-text models (`vision_identity == None`) remain 100% untouched on
    //    `qwen4-prefix-v5`.
    let txt_inner = open_direct_metal_inner(&txt_gguf, 256);
    assert_eq!(txt_inner.vision.identity(), None);
    assert_eq!(txt_inner.vision.fingerprint(), 0);
    let txt_pool = txt_inner.decoder.paged.as_ref().unwrap().layer_kv_pool();
    let txt_fp_a = prefix_disk::fingerprint(
        "ckpt-text-only",
        None,
        txt_inner.vision.identity(),
        &txt_inner.decoder.config,
        txt_pool,
        32,
        &[],
        None,
        false,
    )
    .unwrap();
    let txt_fp_b = prefix_disk::fingerprint(
        "ckpt-text-only",
        None,
        None,
        &txt_inner.decoder.config,
        txt_pool,
        32,
        &[],
        None,
        false,
    )
    .unwrap();
    assert_eq!(
        txt_fp_a, txt_fp_b,
        "pure-text prefix_disk::fingerprint must remain unchanged when no vision projector is attached"
    );
}

#[test]
fn draft_stepper_linear_fallback_checks_and_quarantines_failed_metal_tree_commit() {
    if !metal_ready() || mlx_core::accelerator::cuda_ops_available() {
        return;
    }
    let _host = memory::scoped_fixture_host();
    let (_dir, gguf_path) = build_metal_single_pass_fixture();
    let prompt = prompt_tokens(70, 31);
    let params = extract_chat_params(&ChatConfig {
        temperature: Some(0.0),
        ..Default::default()
    });

    // Part A: Mid-turn linear `verify_greedy` fallback (e.g. final 1-token AR step)
    // must run checked GPU stream sync on any pending deferred Metal tree commit,
    // return an error, discard pending commit + pool writes, quarantine `seq = 1`,
    // and prevent `finalize_paged_turn` from retaining warm cache.
    {
        let mut inner = open_direct_metal_inner(&gguf_path, 256);
        let draft = build_matching_draft(&inner.decoder.config);
        inner.set_draft(Some(Arc::clone(&draft))).unwrap();
        inner.activate_paged_seq(1).unwrap();
        inner.decoder.draft_taps_on(&draft).unwrap();
        let prefill_logits = f32s(&inner.decoder.prefill_chunk(&prompt, None, true).unwrap());
        let first_tok = argmax(&prefill_logits);

        {
            let mut stepper = inner
                .draft_stepper(decoder::DRAFT_VERIFY_ROWS)
                .unwrap()
                .expect("draft attached");
            assert!(stepper.supports_tree_verify());
            stepper.observe_emitted_tokens(&prompt);
            stepper.observe_emitted_tokens(&[first_tok]);

            let res1 = stepper.verify_tree_greedy(first_tok, 8, 7).unwrap();
            stepper
                .commit_tree(&res1.accepted_nodes, res1.is_contiguous_prefix)
                .unwrap();
            assert!(
                stepper.decoder().has_pending_tree_commit(),
                "cycle 1 deferred Metal tree commit must leave pending commit armed"
            );
            assert_eq!(stepper.decoder().pending_tree_commit_owner(), Some(1));

            let next_anchor = *res1.emitted_tokens.last().unwrap();
            let err = {
                let _fail_sync = mlx_core::array::fail_native_call_at(
                    "qwen4::draft::linear_fallback::sync",
                    "injected_linear_fallback_metal_stream_fault",
                );
                stepper.verify_greedy(&[next_anchor]).err().expect(
                    "linear verify_greedy fallback must fail closed on deferred Metal tree commit sync error",
                )
            };
            assert!(
                err.reason
                    .contains("injected_linear_fallback_metal_stream_fault"),
                "unexpected error reason: {}",
                err.reason
            );
            assert!(
                !stepper.decoder().has_pending_tree_commit(),
                "failed linear fallback drain must discard pending tree commit"
            );
            assert!(
                stepper
                    .decoder()
                    .paged
                    .as_ref()
                    .unwrap()
                    .pending_pool_write_arrays_for_eval()
                    .is_empty(),
                "failed linear fallback drain must discard dirty paged pool writes"
            );
            let q_err = stepper
                .decoder()
                .check_tree_commit_failed(1)
                .expect_err("failed linear fallback drain must quarantine seq 1");
            assert!(
                q_err
                    .reason
                    .contains("injected_linear_fallback_metal_stream_fault")
            );

            // Even after the one-shot fault guard drops, seq 1 remains quarantined.
            let retry_err = stepper
                .verify_greedy(&[next_anchor])
                .err()
                .expect("quarantined seq 1 must fail closed on subsequent linear verify");
            assert!(
                retry_err
                    .reason
                    .contains("injected_linear_fallback_metal_stream_fault")
            );
        }

        inner.finalize_paged_turn(true, 0);
        assert!(
            inner.decoder.history.is_empty(),
            "quarantined seq 1 must invalidate warm decoder history in finalize_paged_turn"
        );
        assert!(
            inner
                .decoder
                .paged
                .as_ref()
                .unwrap()
                .block_table_for(1)
                .is_none(),
            "quarantined seq 1 must release its paged block table in finalize_paged_turn"
        );
    }

    // Part B: Mid-turn linear `propose` fallback (`max_len = 1`) must likewise
    // run checked sync + owner quarantine BEFORE touching draft context.
    {
        let mut inner = open_direct_metal_inner(&gguf_path, 256);
        let draft = build_matching_draft(&inner.decoder.config);
        inner.set_draft(Some(Arc::clone(&draft))).unwrap();
        inner.activate_paged_seq(1).unwrap();
        inner.decoder.draft_taps_on(&draft).unwrap();
        let prefill_logits = f32s(&inner.decoder.prefill_chunk(&prompt, None, true).unwrap());
        let first_tok = argmax(&prefill_logits);

        {
            let mut stepper = inner
                .draft_stepper(decoder::DRAFT_VERIFY_ROWS)
                .unwrap()
                .expect("draft attached");
            assert!(stepper.supports_tree_verify());
            stepper.observe_emitted_tokens(&prompt);
            stepper.observe_emitted_tokens(&[first_tok]);

            let res1 = stepper.verify_tree_greedy(first_tok, 8, 7).unwrap();
            stepper
                .commit_tree(&res1.accepted_nodes, res1.is_contiguous_prefix)
                .unwrap();
            assert!(stepper.decoder().has_pending_tree_commit());
            assert_eq!(stepper.decoder().pending_tree_commit_owner(), Some(1));

            let next_anchor = *res1.emitted_tokens.last().unwrap();
            let mut rng = rand::rng();
            let err = {
                let _fail_sync = mlx_core::array::fail_native_call_at(
                    "qwen4::draft::linear_fallback::sync",
                    "injected_propose_fallback_metal_stream_fault",
                );
                stepper
                    .propose(next_anchor, 1, &params, &mut rng)
                    .err()
                    .expect("linear propose fallback must fail closed on deferred Metal tree commit sync error")
            };
            assert!(
                err.reason
                    .contains("injected_propose_fallback_metal_stream_fault"),
                "unexpected error reason: {}",
                err.reason
            );
            assert!(!stepper.decoder().has_pending_tree_commit());
            assert!(
                stepper
                    .decoder()
                    .paged
                    .as_ref()
                    .unwrap()
                    .pending_pool_write_arrays_for_eval()
                    .is_empty()
            );
            let q_err = stepper
                .decoder()
                .check_tree_commit_failed(1)
                .expect_err("failed linear propose fallback must quarantine seq 1");
            assert!(
                q_err
                    .reason
                    .contains("injected_propose_fallback_metal_stream_fault")
            );
        }

        inner.finalize_paged_turn(true, 0);
        assert!(inner.decoder.history.is_empty());
        assert!(
            inner
                .decoder
                .paged
                .as_ref()
                .unwrap()
                .block_table_for(1)
                .is_none()
        );
    }
}

#[test]
fn draft_stepper_drop_checks_and_quarantines_failed_metal_tree_commit() {
    if !metal_ready() || mlx_core::accelerator::cuda_ops_available() {
        return;
    }
    let _host = memory::scoped_fixture_host();
    let (_dir, gguf_path) = build_metal_single_pass_fixture();
    let prompt = prompt_tokens(70, 37);

    let mut inner = open_direct_metal_inner(&gguf_path, 256);
    let draft = build_matching_draft(&inner.decoder.config);
    inner.set_draft(Some(Arc::clone(&draft))).unwrap();
    inner.activate_paged_seq(1).unwrap();
    inner.decoder.draft_taps_on(&draft).unwrap();
    let prefill_logits = f32s(&inner.decoder.prefill_chunk(&prompt, None, true).unwrap());
    let first_tok = argmax(&prefill_logits);

    {
        let mut stepper = inner
            .draft_stepper(decoder::DRAFT_VERIFY_ROWS)
            .unwrap()
            .expect("draft attached");
        assert!(stepper.supports_tree_verify());
        stepper.observe_emitted_tokens(&prompt);
        stepper.observe_emitted_tokens(&[first_tok]);

        let res1 = stepper.verify_tree_greedy(first_tok, 8, 7).unwrap();
        stepper
            .commit_tree(&res1.accepted_nodes, res1.is_contiguous_prefix)
            .unwrap();
        assert!(
            stepper.decoder().has_pending_tree_commit(),
            "cycle 1 deferred Metal tree commit must leave pending commit armed"
        );
        assert_eq!(stepper.decoder().pending_tree_commit_owner(), Some(1));

        // Inject a Metal completion failure and drop `stepper` without calling `finish()`.
        let _fail_sync = mlx_core::array::fail_native_call_at(
            "qwen4::draft::drop::sync",
            "injected_drop_metal_stream_fault",
        );
        drop(stepper);
    }

    assert!(
        !inner.decoder.has_pending_tree_commit(),
        "failed DraftStepper::drop drain must discard pending tree commit"
    );
    assert!(
        inner
            .decoder
            .paged
            .as_ref()
            .unwrap()
            .pending_pool_write_arrays_for_eval()
            .is_empty(),
        "failed DraftStepper::drop drain must discard dirty paged pool writes"
    );
    let q_err = inner
        .decoder
        .check_tree_commit_failed(1)
        .expect_err("failed DraftStepper::drop drain must quarantine seq 1");
    assert!(
        q_err.reason.contains("injected_drop_metal_stream_fault"),
        "unexpected quarantine reason: {}",
        q_err.reason
    );

    // Turn close must observe the quarantine and invalidate warm reuse!
    inner.finalize_paged_turn(true, 0);
    assert!(
        inner.decoder.history.is_empty(),
        "quarantined seq 1 must invalidate warm decoder history in finalize_paged_turn"
    );
    assert!(
        inner
            .decoder
            .paged
            .as_ref()
            .unwrap()
            .block_table_for(1)
            .is_none(),
        "quarantined seq 1 must release its paged block table in finalize_paged_turn"
    );
}

#[test]
fn f32_embedding_checkpoint_stays_on_linear_verify_not_metal_tree() {
    if !metal_ready() || mlx_core::accelerator::cuda_ops_available() {
        return;
    }
    let _host = memory::scoped_fixture_host();
    let (_base_dir, base_gguf) = build_metal_single_pass_fixture();

    // Part 1: On a direct-resident BF16 checkpoint, verify `metal_tree_capable()`
    // starts `true` (caching `metal_gdn_weights_f32 = Some(true)`), and still
    // rejects `activation_bf16 = false`, non-BF16 cached `conv`, and non-F32
    // cached `recurrent` live on subsequent calls.
    {
        let mut inner = open_direct_metal_inner(&base_gguf, 256);
        assert!(inner.decoder.weights.plan.direct);
        assert!(inner.decoder.weights.embedding_is_bf16());
        assert!(inner.decoder.config.activation_bf16);
        assert!(
            inner.decoder.metal_tree_capable(),
            "clean BF16 direct Metal fixture must be metal_tree_capable"
        );
        assert_eq!(inner.decoder.metal_gdn_weights_f32, Some(true));

        // 1a. `activation_bf16 = false` must immediately disable Metal tree.
        Arc::make_mut(&mut inner.decoder.config).activation_bf16 = false;
        assert!(
            !inner.decoder.metal_tree_capable(),
            "activation_bf16 = false must make metal_tree_capable() false"
        );
        Arc::make_mut(&mut inner.decoder.config).activation_bf16 = true;
        assert!(inner.decoder.metal_tree_capable());

        // Pick a non-zero linear layer so we also verify all linear layers are scanned.
        let lin_layer = (1..inner.decoder.config.num_hidden_layers)
            .find(|&l| inner.decoder.config.linear(l))
            .expect("fixture has multiple linear layers");
        let hist_len = (inner.decoder.config.linear_conv_kernel_dim - 1) as i64;
        let width = 2
            * inner.decoder.config.linear_num_key_heads as i64
            * inner.decoder.config.linear_key_head_dim as i64
            + inner.decoder.config.linear_num_value_heads as i64
                * inner.decoder.config.linear_value_head_dim as i64;
        let nh = inner.decoder.config.linear_num_value_heads as i64;
        let vd = inner.decoder.config.linear_value_head_dim as i64;
        let kd = inner.decoder.config.linear_key_head_dim as i64;

        let conv_f32 = MxArray::zeros(&[hist_len, width], Some(DType::Float32)).unwrap();
        let conv_bf16 = MxArray::zeros(&[hist_len, width], Some(DType::BFloat16)).unwrap();
        let rec_f32 = MxArray::zeros(&[1, nh, vd, kd], Some(DType::Float32)).unwrap();
        let rec_bf16 = MxArray::zeros(&[1, nh, vd, kd], Some(DType::BFloat16)).unwrap();

        // 1b. Non-BF16 cached `conv` (with cached `metal_gdn_weights_f32 == Some(true)`).
        inner.decoder.caches[lin_layer]
            .set_gdn_state_for_test(Some(conv_f32), Some(rec_f32.clone()));
        assert!(
            !inner.decoder.metal_tree_capable(),
            "F32 cached GDN conv must make metal_tree_capable() false even after weight dtype is cached"
        );

        // 1c. Non-F32 cached `recurrent` (with cached `metal_gdn_weights_f32 == Some(true)`).
        inner.decoder.caches[lin_layer]
            .set_gdn_state_for_test(Some(conv_bf16.clone()), Some(rec_bf16));
        assert!(
            !inner.decoder.metal_tree_capable(),
            "BF16 cached GDN recurrent must make metal_tree_capable() false even after weight dtype is cached"
        );

        // 1d. Compatible BF16 `conv` + F32 `recurrent` restores eligibility.
        inner.decoder.caches[lin_layer].set_gdn_state_for_test(Some(conv_bf16), Some(rec_f32));
        assert!(
            inner.decoder.metal_tree_capable(),
            "BF16 conv + F32 recurrent must restore metal_tree_capable() == true"
        );
    }

    // Part 2: Direct-resident Metal GGUF checkpoint whose `token_embd.weight` is
    // `GgufTensorType::F32` (while GDN `ssm_norm.weight` and `ssm_conv1d.weight`
    // remain F32 and `plan.direct == true`). Must stay off Metal verify tree and
    // run speculative `DraftStepper` linear verification cleanly with exact AR parity.
    let parsed = mlx_core::utils::gguf::parse_gguf(&base_gguf).unwrap();
    let raw_file = std::fs::read(&base_gguf).unwrap();
    let mut owned_tensors: Vec<(String, Vec<u64>, GgufTensorType, Vec<u8>)> = Vec::new();
    for t in &parsed.tensors {
        let start = (parsed.data_offset + t.offset) as usize;
        let len = t.data_size().unwrap() as usize;
        let bytes = &raw_file[start..start + len];
        if t.name == "token_embd.weight" {
            assert_eq!(t.tensor_type, GgufTensorType::BF16);
            let mut f32_data = Vec::with_capacity(bytes.len() * 2);
            let (chunks, rem) = bytes.as_chunks::<2>();
            assert!(rem.is_empty());
            for chunk in chunks {
                let bits = u16::from_le_bytes(*chunk);
                let val = half::bf16::from_bits(bits).to_f32();
                f32_data.extend_from_slice(&val.to_le_bytes());
            }
            owned_tensors.push((
                t.name.clone(),
                t.dims.clone(),
                GgufTensorType::F32,
                f32_data,
            ));
        } else {
            owned_tensors.push((
                t.name.clone(),
                t.dims.clone(),
                t.tensor_type,
                bytes.to_vec(),
            ));
        }
    }
    let meta_refs: Vec<(&str, GgufMetaValue)> = parsed
        .metadata
        .iter()
        .map(|(k, v)| (k.as_str(), v.clone()))
        .collect();
    let tensor_refs: Vec<(&str, &[u64], GgufTensorType, &[u8])> = owned_tensors
        .iter()
        .map(|(n, d, ty, b)| (n.as_str(), d.as_slice(), *ty, b.as_slice()))
        .collect();
    let f32_dir = TempDir::new("qwen4-longctx-f32-embd-linear-verify");
    let f32_gguf = f32_dir.path().join("model.gguf");
    std::fs::write(&f32_gguf, build_minimal_gguf(&meta_refs, &tensor_refs)).unwrap();

    let prompt = prompt_tokens(70, 41);
    let greedy_params = extract_chat_params(&ChatConfig {
        temperature: Some(0.0),
        ..Default::default()
    });

    let mut inner = open_direct_metal_inner(&f32_gguf, 256);
    assert!(inner.decoder.weights.plan.direct);
    assert!(
        !inner.decoder.weights.embedding_is_bf16(),
        "F32 token_embd.weight must report embedding_is_bf16() == false"
    );
    // Verify GDN norm & conv1d weights are still F32 (so rejection is solely from
    // activation/embedding dtype, not GDN weight dtype).
    for l in 0..inner.decoder.config.num_hidden_layers {
        if !inner.decoder.config.linear(l) {
            continue;
        }
        assert_eq!(
            inner
                .decoder
                .weights
                .dense(&format!("blk.{l}.ssm_norm.weight"))
                .unwrap()
                .dtype()
                .unwrap(),
            DType::Float32
        );
        assert_eq!(
            inner
                .decoder
                .weights
                .dense(&format!("blk.{l}.ssm_conv1d.weight"))
                .unwrap()
                .dtype()
                .unwrap(),
            DType::Float32
        );
    }
    // Even before matching production `checkpoint_config` (`activation_bf16 = false`),
    // `embedding_is_bf16() == false` must reject Metal tree up front.
    assert!(
        !inner.decoder.metal_tree_capable(),
        "F32 token_embd.weight must make metal_tree_capable() false even if activation_bf16 is still true"
    );
    Arc::make_mut(&mut inner.decoder.config).activation_bf16 = false;
    assert!(!inner.decoder.metal_tree_capable());

    let draft = build_matching_draft(&inner.decoder.config);
    inner.set_draft(Some(Arc::clone(&draft))).unwrap();
    inner.activate_paged_seq(1).unwrap();
    inner.decoder.draft_taps_on(&draft).unwrap();
    let prefill_logits = f32s(&inner.decoder.prefill_chunk(&prompt, None, true).unwrap());
    let first_tok = argmax(&prefill_logits);

    // Confirm F32 prefill actually populated non-BF16 (F32) GDN conv state.
    let (conv0, rec0) = inner.decoder.caches[0].gdn_state();
    assert_eq!(
        conv0
            .expect("linear layer 0 conv populated")
            .dtype()
            .unwrap(),
        DType::Float32
    );
    assert_eq!(
        rec0.expect("linear layer 0 recurrent populated")
            .dtype()
            .unwrap(),
        DType::Float32
    );

    let mut ar = open_direct_metal_inner(&f32_gguf, 256);
    Arc::make_mut(&mut ar.decoder.config).activation_bf16 = false;
    ar.activate_paged_seq(1).unwrap();
    let ar_prefill = f32s(&ar.decoder.prefill_chunk(&prompt, None, true).unwrap());
    assert_eq!(first_tok, argmax(&ar_prefill));

    let mut emitted = vec![first_tok];
    {
        let mut stepper = inner
            .draft_stepper(decoder::DRAFT_VERIFY_ROWS)
            .unwrap()
            .expect("draft attached");
        assert!(
            !stepper.supports_tree_verify(),
            "F32-embedding checkpoint must stay on linear verification, not Metal verify tree"
        );
        assert!(!stepper.supports_sampled_tree_verify());

        for _ in 0..3 {
            let anchor = *emitted.last().unwrap();
            let mut proposal = stepper
                .propose(anchor, 3, &greedy_params, &mut rand::rng())
                .unwrap();
            let mut verify_ids = vec![anchor];
            verify_ids.extend(proposal.draft_ids.iter().map(|&d| d as u32));
            let logits = stepper.verify(&verify_ids).unwrap().logits;
            let (k, boundary) = accept_dspark_proposal(
                &logits,
                &mut proposal,
                &emitted,
                &greedy_params,
                &mut rand::rng(),
                None,
            )
            .unwrap();
            stepper.commit(1 + k, verify_ids.len()).unwrap();
            emitted.extend_from_slice(&verify_ids[1..1 + k]);
            emitted.push(boundary);
        }
        stepper.finish().unwrap();
    }
    assert!(!inner.decoder.has_pending_tree_commit());
    assert!(emitted.len() >= 4);

    let mut ar_emitted = vec![first_tok];
    while ar_emitted.len() < emitted.len() {
        let l = f32s(&ar.decoder.step(*ar_emitted.last().unwrap()).unwrap());
        ar_emitted.push(argmax(&l));
    }
    assert_eq!(
        emitted, ar_emitted,
        "F32-embedding linear DraftStepper speculative decode must match sequential AR token-for-token"
    );
}

#[test]
fn vision_microbatch_budget_caps_patches_and_enables_layer_barrier_under_tight_headroom() {
    use mlx_core::models::qwen4_exp::media::{
        VISION_ENCODE_MICROBATCH_MAX_PATCHES, vision_live_headroom_bytes, vision_microbatch_budget,
    };
    use mlx_core::vision::qwen::encoder::QwenVisionConfig;

    let cfg = QwenVisionConfig::default(); // H=1152, I=4304, patch=16
    let expected_bf16_peak = (1152 * 14 + 4304 * 3) * 2 + 3 * 16 * 16 * 4;
    let expected_f32_peak = (1152 * 14 + 4304 * 3) * 4 + 3 * 16 * 16 * 4;
    let gib = 1024u64 * 1024 * 1024;
    let mib = 1024u64 * 1024;

    // 1. Ample headroom (64 GiB): keeps the full 8,192-patch microbatch cap and
    //    does not force per-layer barriers on a full 8-image (8,192-patch) batch.
    let (max_patches_ample, peak_bf16) = vision_microbatch_budget(64 * gib, &cfg, true);
    assert_eq!(peak_bf16, expected_bf16_peak);
    assert_eq!(max_patches_ample, VISION_ENCODE_MICROBATCH_MAX_PATCHES);
    let force_ample = (VISION_ENCODE_MICROBATCH_MAX_PATCHES.saturating_mul(peak_bf16))
        > usize::try_from((64 * gib) / 4).unwrap_or(usize::MAX);
    assert!(
        !force_ample,
        "64 GiB headroom must not force per-layer barriers on an 8,192-patch batch"
    );

    let (max_patches_ample_f32, peak_f32) = vision_microbatch_budget(64 * gib, &cfg, false);
    assert_eq!(peak_f32, expected_f32_peak);
    assert_eq!(max_patches_ample_f32, VISION_ENCODE_MICROBATCH_MAX_PATCHES);

    // 2. Tight headroom (64 MiB and 128 MiB): drops `max_patches` below a
    //    single full-resolution image (1,024 patches) / multi-image batch,
    //    forcing 1-image microbatches and `force_per_layer_barrier == true`.
    for tight_headroom in [64 * mib, 128 * mib] {
        let (max_patches_tight, peak) = vision_microbatch_budget(tight_headroom, &cfg, true);
        assert_eq!(peak, expected_bf16_peak);
        assert!(
            max_patches_tight < 1_024,
            "tight headroom ({} MiB) must drop max_patches ({max_patches_tight}) below a 1,024-patch image",
            tight_headroom / mib
        );
        let force_tight = 1_024usize.saturating_mul(peak)
            > usize::try_from(tight_headroom / 4).unwrap_or(usize::MAX);
        assert!(
            force_tight,
            "tight headroom ({} MiB) must enable force_per_layer_barrier for a 1,024-patch image",
            tight_headroom / mib
        );
    }

    // 3. Zero headroom saturates cleanly to 0 patches and forces per-layer barriers.
    let (max_patches_zero, peak_zero) = vision_microbatch_budget(0, &cfg, true);
    assert_eq!(max_patches_zero, 0);
    assert!(1usize.saturating_mul(peak_zero) > 0);

    // 4. `vision_live_headroom_bytes` selects the stricter positive ceiling,
    //    accounts for external KV pools against `plan_ceiling` without double
    //    subtracting against `mlx_limit`, and falls back to `u64::MAX` only when
    //    neither ceiling is positive.
    assert_eq!(
        vision_live_headroom_bytes(20 * gib, 96 * gib, 12 * gib, 6 * gib),
        2 * gib
    );
    assert_eq!(
        vision_live_headroom_bytes(64 * gib, 16 * gib, 14 * gib, 0),
        2 * gib
    );
    assert_eq!(
        vision_live_headroom_bytes(0, 16 * gib, 12 * gib, 4 * gib),
        4 * gib
    );
    assert_eq!(
        vision_live_headroom_bytes(16 * gib, 0, 12 * gib, 2 * gib),
        2 * gib
    );
    assert_eq!(
        vision_live_headroom_bytes(10 * gib, 96 * gib, 12 * gib, 0),
        0
    );
    assert_eq!(
        vision_live_headroom_bytes(0, 0, 12 * gib, 4 * gib),
        u64::MAX
    );
}

#[test]
fn metal_tight_memory_plan_splits_multi_image_vision_microbatches_with_feature_parity() {
    if !metal_ready() || mlx_core::accelerator::cuda_ops_available() {
        return;
    }
    let _host = memory::scoped_fixture_host();
    let (_dir, gguf_path) = build_metal_single_pass_mm_fixture();

    let images = [
        encode_solid_png(32, 32, [220, 45, 45]),
        encode_solid_png(32, 32, [45, 210, 65]),
        encode_solid_png(32, 32, [55, 80, 225]),
    ];
    let processor = mlx_core::models::qwen4_exp::media::image_processor();
    let image_refs: Vec<&[u8]> = images.iter().map(Vec::as_slice).collect();
    let (grids_thw, _counts) = processor
        .plan_grids_and_token_counts(&image_refs, 2)
        .unwrap();
    let digests = mlx_core::engine::cache::compute_image_cache_keys(&images).1;

    let mut prompt = prompt_tokens(10, 51);
    prompt.push(IMAGE_TOKEN_ID as u32);
    prompt.extend(prompt_tokens(12, 52));
    prompt.push(IMAGE_TOKEN_ID as u32);
    prompt.extend(prompt_tokens(12, 53));
    prompt.push(IMAGE_TOKEN_ID as u32);
    prompt.extend(prompt_tokens(16, 54));

    // 1. Ample headroom baseline: all 3 images (3 * 256 = 768 patches) encode
    //    together in 1 batched microbatch with `force_per_layer_barrier = false`.
    let (ample_features, ample_logits) = {
        let mut ample = open_direct_metal_mm_inner(&gguf_path, 512);
        let (cached, _, logits) = run_media_prefill(&mut ample, 1, &prompt, &images, false);
        assert_eq!(cached, 0);
        assert_eq!(ample.vision.encoder_forward_calls(), images.len());
        assert_eq!(
            ample.vision.encoder_microbatch_calls(),
            1,
            "ample headroom must batch all 3 images (768 patches) into 1 microbatch"
        );
        assert_eq!(
            ample.vision.encoder_forced_barrier_calls(),
            0,
            "ample headroom must not force per-layer barriers"
        );
        let feats: Vec<(Vec<i64>, DType, Vec<f32>)> = (0..images.len())
            .map(|i| {
                let feat = ample
                    .vision
                    .peek_cached(&(0, digests[i], grids_thw[i]))
                    .expect("ample run must cache each image feature");
                (
                    feat.shape().unwrap().as_ref().to_vec(),
                    feat.dtype().unwrap(),
                    f32s(feat),
                )
            })
            .collect();
        (feats, logits)
    };

    // 2. Tight `memory_plan` ceiling (`active + 1 MiB`): 1 MiB / 4 = 256 KiB
    //    transient budget drops `batch_patch_cap` below 1 image (256 patches *
    //    3,712 B/patch = ~928 KiB), forcing 3 separate 1-image microbatches AND
    //    `force_per_layer_barrier = true` on every call, while producing
    //    identical cached features and prefill logits.
    let (tight_features, tight_logits) = {
        let mut tight = open_direct_metal_mm_inner(&gguf_path, 512);
        let active = mlx_core::array::memory::get_active_memory().max(0.0) as u64;
        let reserves = (256u64 + 512u64) << 20;
        let target_ceiling = active.saturating_add(1 << 20);
        tight.memory_plan.hard_budget_bytes = target_ceiling.saturating_add(reserves);
        assert_eq!(tight.memory_plan.ceiling_bytes(), target_ceiling);

        let clears_before =
            mlx_core::array::memory::TEST_CLEAR_CACHE_CALLS.with(std::cell::Cell::get);
        let (cached, _, logits) = run_media_prefill(&mut tight, 1, &prompt, &images, false);
        let clears_delta = mlx_core::array::memory::TEST_CLEAR_CACHE_CALLS
            .with(std::cell::Cell::get)
            .saturating_sub(clears_before);
        let num_layers = tight
            .vision
            .encoder()
            .expect("vision encoder loaded")
            .config()
            .num_layers as u32;

        assert_eq!(cached, 0);
        assert_eq!(tight.vision.encoder_forward_calls(), images.len());
        assert_eq!(
            tight.vision.encoder_microbatch_calls(),
            images.len(),
            "tight memory_plan ceiling must split 3 images into 3 separate 1-image microbatches"
        );
        assert_eq!(
            tight.vision.encoder_forced_barrier_calls(),
            images.len(),
            "tight memory_plan ceiling must force per-layer barriers on every 1-image microbatch"
        );
        assert!(
            clears_delta >= (images.len() as u32) * (num_layers + 1),
            "tight memory_plan ceiling must trigger per-layer + post-microbatch clear_cache (got {clears_delta}, expected >= {})",
            (images.len() as u32) * (num_layers + 1)
        );

        let feats: Vec<(Vec<i64>, DType, Vec<f32>)> = (0..images.len())
            .map(|i| {
                let feat = tight
                    .vision
                    .peek_cached(&(0, digests[i], grids_thw[i]))
                    .expect("tight run must cache each image feature");
                (
                    feat.shape().unwrap().as_ref().to_vec(),
                    feat.dtype().unwrap(),
                    f32s(feat),
                )
            })
            .collect();
        (feats, logits)
    };

    for i in 0..images.len() {
        assert_eq!(
            tight_features[i].0, ample_features[i].0,
            "image {i} feature shape mismatch"
        );
        assert_eq!(
            tight_features[i].1, ample_features[i].1,
            "image {i} feature dtype mismatch"
        );
        let max_abs_diff = tight_features[i]
            .2
            .iter()
            .zip(&ample_features[i].2)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_abs_diff <= 1e-4,
            "image {i} tight 1-image microbatch features diverged from ample batched encoding: max_abs_diff={max_abs_diff}"
        );
    }

    let (rel, max_abs) = rel_l2(&tight_logits, &ample_logits);
    assert!(
        rel < 1e-4,
        "tight vs ample multi-image prefill logits diverged: rel_l2={rel:.5e} max_abs={max_abs:.5e}"
    );
    assert_eq!(argmax(&tight_logits), argmax(&ample_logits));
}

#[test]
fn resumable_prefill_predictive_pause_avoids_double_window_stall() {
    // 1. Pure decision matrix for `Decoder::gpu_window_should_pause`:
    //    - Unmeasured first window (`None`): pauses iff `elapsed >= threshold`.
    assert!(!decoder::Decoder::gpu_window_should_pause(
        5.0, None, 100.0, 100.0, false
    ));
    assert!(decoder::Decoder::gpu_window_should_pause(
        100.0, None, 100.0, 100.0, false
    ));
    //    - Heavy 200K window (`80 ms` vs `100 ms` budget): `5 + 80 >= 75` pauses
    //      immediately at Window 0 instead of deferring and building Window 1.
    assert!(decoder::Decoder::gpu_window_should_pause(
        5.0,
        Some(80.0),
        100.0,
        100.0,
        false
    ));
    assert!(decoder::Decoder::gpu_window_should_pause(
        5.0,
        Some(80.0),
        100.0,
        100.0,
        true
    ));
    //    - Borderline `60 ms` window vs `100 ms` budget:
    //      * With a window already in flight (`has_in_flight_window = true`):
    //        `5 + 2*60 = 125 >= 100` pauses before launching a third window.
    //      * On Window 0 (`has_in_flight_window = false`): `5 + 60 = 65 < 75`
    //        and `5 + 2*60 = 125 < 135` (and `< 400 ms` decode-gap cap), so
    //        Window 0 still overlaps behind Window 1 instead of locking out
    //        double-buffering.
    assert!(decoder::Decoder::gpu_window_should_pause(
        5.0,
        Some(60.0),
        100.0,
        100.0,
        true
    ));
    assert!(!decoder::Decoder::gpu_window_should_pause(
        5.0,
        Some(60.0),
        100.0,
        100.0,
        false
    ));
    //    - Metal `180 ms` budget with `100 ms` window:
    //      * Window 0 (`false`): `5 + 100 = 105 < 135`, `5 + 200 = 205 < 243`,
    //        `< 400` -> overlaps W0+W1 without locking out double-buffering.
    //      * Window >= 1 (`true`): `5 + 200 = 205 >= 180` -> pauses cleanly.
    assert!(!decoder::Decoder::gpu_window_should_pause(
        5.0,
        Some(100.0),
        180.0,
        180.0,
        false
    ));
    assert!(decoder::Decoder::gpu_window_should_pause(
        5.0,
        Some(100.0),
        180.0,
        180.0,
        true
    ));
    //    - Hard `DECODE_GAP_MS * 0.80 = 400 ms` cap on Window 0 when
    //      `budget_ms <= DECODE_GAP_MS`: `5 + 2*210 = 425 >= 400` pauses even
    //      though `5 + 210 < 262.5` and `5 + 420 < 472.5`.
    assert!(decoder::Decoder::gpu_window_should_pause(
        5.0,
        Some(210.0),
        350.0,
        350.0,
        false
    ));
    //    - Fast `30 ms` window: `5 + 30 < 75` and `5 + 60 < 100` overlaps W0+W1,
    //      then at `35 ms` overlaps W2 (`35 + 30 < 75` and `35 + 60 < 100`),
    //      then at `65 ms` pauses before W3 (`65 + 30 >= 75`).
    assert!(!decoder::Decoder::gpu_window_should_pause(
        5.0,
        Some(30.0),
        100.0,
        100.0,
        false
    ));
    assert!(!decoder::Decoder::gpu_window_should_pause(
        35.0,
        Some(30.0),
        100.0,
        75.0,
        true
    ));
    assert!(decoder::Decoder::gpu_window_should_pause(
        65.0,
        Some(30.0),
        100.0,
        75.0,
        true
    ));
    //    - Unbudgeted / non-finite budgets never trigger predictive pause.
    assert!(!decoder::Decoder::gpu_window_should_pause(
        5.0,
        Some(80.0),
        0.0,
        0.0,
        false
    ));
    assert!(!decoder::Decoder::gpu_window_should_pause(
        5.0,
        Some(80.0),
        f64::INFINITY,
        f64::INFINITY,
        true
    ));

    if !metal_ready() {
        return;
    }

    // 2. End-to-end 12-layer Metal `ResumablePrefill`:
    //    With `budget_ms = 50.0`, `window_layers = 4` (yield boundaries after
    //    layers 3 and 7). After pausing at layer 4, injecting `last_window_ms = 45.0`
    //    forces a single-window predictive pause at layer 8 (`elapsed + 45 >= 37.5`)
    //    even though actual wall time is far below 50 ms — avoiding building
    //    Window 2 (layers 8..12) and avoiding any `gpu_window_wait` double-blocking!
    let _host = memory::scoped_fixture_host();
    let (_dir, gguf_path) = build_metal_single_pass_fixture_layers(12);
    let tokens = prompt_tokens(24, 31);
    let stream = mlx_core::stream::Stream::default(mlx_core::stream::DeviceType::Gpu);

    // Cold unbudgeted reference on the same 12-layer fixture.
    let ref_logits = {
        let mut ref_inner = open_direct_metal_inner(&gguf_path, 256);
        ref_inner.scheduled_turn_opened(1);
        ref_inner.activate_paged_seq(1).unwrap();
        let prefix = ref_inner
            .prime_prefix_state(&tokens, false, 32, &[], 0)
            .unwrap();
        match ref_inner
            .run_scheduled_prefill_pass(1, &tokens, &prefix, 0, tokens.len(), stream, true, None)
            .unwrap()
        {
            ScheduledPrefillPass::Done(Some(logits)) => f32s(&logits),
            _ => panic!("expected Done(Some(logits)) on unbudgeted ref"),
        }
    };

    let mut inner = open_direct_metal_inner(&gguf_path, 256);
    inner.scheduled_turn_opened(1);
    inner.activate_paged_seq(1).unwrap();
    let prefix = inner
        .prime_prefix_state(&tokens, false, 32, &[], 0)
        .unwrap();

    // Slice 1: tiny budget pauses at layer 4 and records a measured `last_window_ms`.
    let slice1 = inner
        .run_scheduled_prefill_pass(
            1,
            &tokens,
            &prefix,
            0,
            tokens.len(),
            stream,
            true,
            Some(0.0001),
        )
        .unwrap();
    assert!(matches!(slice1, ScheduledPrefillPass::Paused));
    {
        let paused = inner
            .prefill_runs
            .get_mut(&1)
            .expect("paused run must be stored after slice 1");
        assert_eq!(paused.next_layer(), 4);
        assert!(
            paused
                .last_window_ms()
                .is_some_and(|w| w >= 0.0 && w.is_finite()),
            "single-window pause must measure and record last_window_ms"
        );
        // Inject a heavy prior window duration (`45 ms` against `50 ms` budget)
        // to force a predictive single-window pause on Slice 2.
        paused.set_last_window_ms_for_test(Some(45.0));
    }

    // Slice 2: generous `50.0 ms` budget (much larger than actual ~1-5 ms wall time),
    // yet `last_window_ms = 45.0` predicts overshoot (`elapsed + 45 >= 37.5`), so it
    // MUST pause immediately at layer 8 with ONE `qwen4::prefill::pause` wait and
    // ZERO `qwen4::prefill::gpu_window_wait` waits (no double-blocking!).
    let _ = mlx_core::array::take_waited_evals();
    inner.activate_paged_seq(1).unwrap();
    let slice2 = inner
        .run_scheduled_prefill_pass(
            1,
            &tokens,
            &prefix,
            0,
            tokens.len(),
            stream,
            false,
            Some(50.0),
        )
        .unwrap();
    let waited = mlx_core::array::take_waited_evals();
    assert!(
        matches!(slice2, ScheduledPrefillPass::Paused),
        "predictive pause must yield at layer 8 instead of building Window 2"
    );
    assert!(
        !waited
            .iter()
            .any(|ctx| ctx == "qwen4::prefill::gpu_window_wait"),
        "predictive single-window pause must not double-block with gpu_window_wait: {waited:?}"
    );
    assert_eq!(
        waited
            .iter()
            .filter(|ctx| ctx.as_str() == "qwen4::prefill::pause")
            .count(),
        1,
        "predictive single-window pause must perform exactly one pause flush wait: {waited:?}"
    );
    {
        let paused = inner
            .prefill_runs
            .get(&1)
            .expect("paused run must be stored after slice 2");
        assert_eq!(
            paused.next_layer(),
            8,
            "predictive pause must stop after Window 1 (layer 8) without building layers 8..12"
        );
        let measured = paused
            .last_window_ms()
            .expect("slice 2 must refresh last_window_ms with measured wall time");
        assert!(
            measured.is_finite() && (0.0..45.0).contains(&measured),
            "last_window_ms must adapt downward from injected 45.0 ms to actual wall time (got {measured:.2} ms)"
        );
    }

    // Slice 3: finish remaining layers 8..12 and verify numerical parity + sync latch.
    inner.activate_paged_seq(1).unwrap();
    let slice3 = inner
        .run_scheduled_prefill_pass(
            1,
            &tokens,
            &prefix,
            0,
            tokens.len(),
            stream,
            false,
            Some(50.0),
        )
        .unwrap();
    let logits = match slice3 {
        ScheduledPrefillPass::Done(Some(logits)) => f32s(&logits),
        _ => panic!("expected Done(Some(logits)) on slice 3"),
    };
    assert!(
        inner.prefill_slice_already_synchronized(),
        "completed ResumablePrefill slice without post-eval async work must set synchronized latch"
    );
    let (rel, max_abs) = rel_l2(&logits, &ref_logits);
    assert!(
        rel < 1e-3,
        "predictive-pause resumable prefill logits diverged from cold reference: rel={rel:.5e} max_abs={max_abs:.5e}"
    );
    assert_eq!(argmax(&logits), argmax(&ref_logits));

    inner.scheduled_turn_closed(1);
    inner.release_scheduled_cache(1).unwrap();
    inner.release_scheduled_recurrent_for(1);
}

#[test]
fn resumable_prefill_multi_chunk_slice_above_max_resumable_yields_and_matches_reference() {
    if !metal_ready() {
        return;
    }
    let _host = memory::scoped_fixture_host();
    let (_dir, gguf_path) = build_metal_single_pass_fixture();
    let stream = mlx_core::stream::Stream::default(mlx_core::stream::DeviceType::Gpu);

    let open_2k = |path: &Path| {
        let mut inner = open_direct_metal_inner(path, 512);
        let mut upgraded = (*inner.decoder.config).clone();
        upgraded.max_position_embeddings = 2048;
        inner.decoder.config = Arc::new(upgraded);
        inner.decoder.context_window = 2048;
        inner.decoder.paged =
            Some(paged::create_with_blocks(&inner.decoder.config, 96, 96).unwrap());
        inner
    };

    // `slice_len = 1152 > MAX_PREFILL_CHUNK = 1024`: previously bypassed
    // `ResumablePrefill` completely and blocked decoding peers for the entire
    // prompt. Now it iterates sub-chunks while staying resumable.
    let tokens = prompt_tokens(1152, 53);

    // Cold unbudgeted reference (`budget_ms = None`).
    let ref_logits = {
        let mut ref_inner = open_2k(&gguf_path);
        ref_inner.scheduled_turn_opened(1);
        ref_inner.activate_paged_seq(1).unwrap();
        let prefix = ref_inner
            .prime_prefix_state(&tokens, false, 32, &[], 0)
            .unwrap();
        match ref_inner
            .run_scheduled_prefill_pass(1, &tokens, &prefix, 0, tokens.len(), stream, true, None)
            .unwrap()
        {
            ScheduledPrefillPass::Done(Some(logits)) => f32s(&logits),
            _ => panic!("expected Done(Some(logits)) on unbudgeted reference"),
        }
    };

    let mut inner = open_2k(&gguf_path);
    inner.scheduled_turn_opened(1);
    inner.activate_paged_seq(1).unwrap();
    let prefix = inner
        .prime_prefix_state(&tokens, false, 32, &[], 0)
        .unwrap();

    let mut pauses = 0usize;
    let mut saw_between_chunks = false;
    let mut prev_rows_done = 0u32;
    let mut total_ple_io_us = 0u64;
    let logits = loop {
        inner.activate_paged_seq(1).unwrap();
        let outcome = inner
            .run_scheduled_prefill_pass(
                1,
                &tokens,
                &prefix,
                0,
                tokens.len(),
                stream,
                pauses == 0,
                Some(0.0001),
            )
            .unwrap();
        let io_us = inner.take_last_prefill_host_io_wait_micros();
        assert_eq!(
            inner.take_last_prefill_host_io_wait_micros(),
            0,
            "take_last_prefill_host_io_wait_micros must drain to 0"
        );
        total_ple_io_us = total_ple_io_us.saturating_add(io_us);
        match outcome {
            ScheduledPrefillPass::Paused => {
                pauses += 1;
                let paused = inner
                    .prefill_runs
                    .get(&1)
                    .expect("paused run must be stored on Paused");
                assert_eq!(
                    paused.slice_range(),
                    (0, tokens.len()),
                    "multi-chunk paused run must track outer slice bounds"
                );
                let rows_done = inner
                    .prefill_rows_done(1)
                    .expect("paused run must report progress rows");
                assert!(
                    rows_done >= prev_rows_done,
                    "prefill_rows_done regressed: {rows_done} < {prev_rows_done}"
                );
                prev_rows_done = rows_done;
                if paused.is_between_chunks() {
                    saw_between_chunks = true;
                    let (sub_s, sub_e) = paused.chunk_range();
                    assert_eq!(sub_s, sub_e);
                    assert!(
                        sub_s > 0 && sub_s < tokens.len(),
                        "between_chunks cursor {sub_s} must sit strictly inside (0, {})",
                        tokens.len()
                    );
                    assert_eq!(
                        rows_done as usize, sub_s,
                        "between_chunks progress_rows must equal completed sub-chunk rows"
                    );
                }
            }
            ScheduledPrefillPass::Done(Some(logits)) => break f32s(&logits),
            ScheduledPrefillPass::Done(None) => {
                panic!("final multi-chunk resumable pass must yield logits")
            }
        }
    };

    assert!(
        pauses >= 2,
        "multi-chunk budgeted slice must pause across sub-chunks rather than bypassing ResumablePrefill (got {pauses} pauses)"
    );
    assert!(
        saw_between_chunks,
        "tiny-budget multi-chunk slice must yield cleanly via between_chunks between sub-chunks"
    );
    assert!(
        prev_rows_done >= 512,
        "progress_rows must advance across sub-chunks (max observed {prev_rows_done})"
    );
    let _ = total_ple_io_us;
    assert!(
        !inner.prefill_runs.contains_key(&1),
        "completed multi-chunk slice must remove paused run entry"
    );

    let (rel, max_abs) = rel_l2(&logits, &ref_logits);
    assert!(
        rel < 1e-3,
        "multi-chunk resumable prefill logits diverged from unbudgeted reference: rel={rel:.5e} max_abs={max_abs:.5e}"
    );
    assert_eq!(argmax(&logits), argmax(&ref_logits));

    inner.scheduled_turn_closed(1);
    inner.release_scheduled_cache(1).unwrap();
    inner.release_scheduled_recurrent_for(1);
}

#[test]
fn resumable_prefill_ple_wait_accounting_drains_cleanly_across_pauses() {
    if !metal_ready() {
        return;
    }
    let _host = memory::scoped_fixture_host();
    let (_dir, gguf_path) = build_metal_single_pass_fixture();
    let stream = mlx_core::stream::Stream::default(mlx_core::stream::DeviceType::Gpu);
    let tokens = prompt_tokens(24, 67);

    let mut inner = open_direct_metal_inner(&gguf_path, 256);
    inner.scheduled_turn_opened(1);
    inner.activate_paged_seq(1).unwrap();
    let prefix = inner
        .prime_prefix_state(&tokens, false, 32, &[], 0)
        .unwrap();

    // Slice 1 runs layers 0..4 (including PLE layer 1) and pauses at layer 4.
    let s1 = inner
        .run_scheduled_prefill_pass(
            1,
            &tokens,
            &prefix,
            0,
            tokens.len(),
            stream,
            true,
            Some(0.0001),
        )
        .unwrap();
    assert!(matches!(s1, ScheduledPrefillPass::Paused));
    let _io_s1 = inner.take_last_prefill_host_io_wait_micros();
    assert_eq!(
        inner.take_last_prefill_host_io_wait_micros(),
        0,
        "second drain before next pass must be 0"
    );

    // Slice 2 runs layers 4..8 (including PLE layer 5) and completes.
    inner.activate_paged_seq(1).unwrap();
    let s2 = inner
        .run_scheduled_prefill_pass(
            1,
            &tokens,
            &prefix,
            0,
            tokens.len(),
            stream,
            false,
            Some(50.0),
        )
        .unwrap();
    assert!(matches!(s2, ScheduledPrefillPass::Done(Some(_))));
    let _io_s2 = inner.take_last_prefill_host_io_wait_micros();
    assert_eq!(inner.take_last_prefill_host_io_wait_micros(), 0);

    inner.scheduled_turn_closed(1);
    inner.release_scheduled_cache(1).unwrap();
    inner.release_scheduled_recurrent_for(1);
}

// ============================================================================
// Area 8: Codex Round 1 — Group C multi-seq SSD KV scheduler regressions:
// 1. Failed post-drop SSD promotion recovers `LayerKVPool` & rewinds live peers
// 2. Non-OOM `gpu_fault` detaches poisoned `SsdKvPool` & restores `LayerKVPool`
// 3. Exhausting SSD virtual slabs reclaims idle owners instead of aborting
// 4. Parked idle completed image session is evicted before long-text promotion
// ============================================================================

fn build_scheduled_multi_ssd_inner(
    gguf_path: &Path,
    tok: &Arc<Qwen3Tokenizer>,
    initial_blocks: u32,
    max_blocks: u32,
    physical_window: u32,
    virtual_window: u32,
    aggregate_window_tokens: usize,
    hot_slots_per_layer: u32,
    multimodal: bool,
) -> Inner {
    let mut inner = if multimodal {
        open_direct_metal_mm_inner(gguf_path, virtual_window as usize)
    } else {
        open_direct_metal_inner(gguf_path, virtual_window as usize)
    };
    {
        let cfg = Arc::make_mut(&mut inner.decoder.config);
        cfg.kv_format = KvFormat::Int8;
        cfg.eos_token_id = 60_001;
        cfg.max_position_embeddings = cfg.max_position_embeddings.max(virtual_window as usize);
    }
    let c = inner.decoder.config.as_ref().clone();
    let adapter = paged::create_with_blocks(&c, initial_blocks, max_blocks).unwrap();
    let bytes_per_block = adapter.bytes_per_block().unwrap();
    inner.decoder.paged = Some(adapter);
    inner.decoder.context_window = virtual_window as usize;
    inner.tokenizer = Arc::clone(tok);

    let mut memory_plan = MemoryPlan::with_dynamic(memory::WORKING_BYTES);
    memory_plan.pool = Some(PoolPlan {
        max_blocks,
        runway_blocks: initial_blocks,
        initial_blocks,
        bytes_per_block,
        lane: LanePlan {
            window: ContextBounds {
                window: c.served_context_tokens().max(physical_window),
                resident: physical_window,
            },
            lane_bytes: memory::row_state_bytes(&c),
            extent_pages: 0,
            capacity_pages: u64::from(max_blocks),
            kv_bytes: u64::from(max_blocks) * bytes_per_block,
            transient_bytes: 0,
            minimum_bytes: 0,
        },
        lanes: 1,
    });
    inner.memory_plan = memory_plan;
    let mut plan = make_longctx_ssd_plan(&c, virtual_window, physical_window, hot_slots_per_layer);
    plan.aggregate_window_tokens = aggregate_window_tokens;
    inner.ssd_kv_plan = Some(plan);
    inner.in_chat_barrier = false;
    inner
}

fn text_words(count: usize, seed: usize) -> String {
    (0..count)
        .map(|i| format!("t{}", 10 + ((i + seed * 7) % 50)))
        .collect::<Vec<_>>()
        .join(" ")
}

fn small_vocab_session_tokenizer(dir: &Path) -> Arc<Qwen3Tokenizer> {
    let mut vocab = serde_json::Map::new();
    for i in 0..64u32 {
        let tok = match i {
            0 => "<|im_start|>".to_string(),
            3 => "user".to_string(),
            4 => "assistant".to_string(),
            5 => "describe".to_string(),
            7 => "<unk>".to_string(),
            _ => format!("t{i}"),
        };
        vocab.insert(tok, serde_json::json!(i));
    }
    // Keep both `<|im_end|>` (used as `Qwen4Exp`'s stop token via `im_end_id()`)
    // and `<eos>` outside the 64-entry fixture vocab so synthetic turns always
    // run their full `max_new_tokens` budget without premature EOS, while the
    // chat template emits only in-vocab tokens (`0..64`).
    vocab.insert("<|im_end|>".to_string(), serde_json::json!(60_000u32));
    vocab.insert("<eos>".to_string(), serde_json::json!(60_001u32));
    let added = serde_json::json!([
        {"id": 0, "content": "<|im_start|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
        {"id": 60_000, "content": "<|im_end|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
        {"id": 60_001, "content": "<eos>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}
    ]);
    let tokenizer_json = serde_json::json!({
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": added,
        "normalizer": null,
        "pre_tokenizer": {"type": "WhitespaceSplit"},
        "post_processor": null,
        "decoder": {"type": "WordPiece", "prefix": "##", "cleanup": false},
        "model": {
            "type": "WordLevel",
            "vocab": vocab,
            "unk_token": "<unk>"
        }
    });
    let template = "{% for message in messages %}<|im_start|> {{ message.role }} {{ message.content }} t2 {% endfor %}{% if add_generation_prompt %}<|im_start|> assistant {% endif %}";
    std::fs::write(
        dir.join("tokenizer_config.json"),
        serde_json::to_vec(&serde_json::json!({
            "chat_template": template,
            "eos_token": "<|im_end|>"
        }))
        .unwrap(),
    )
    .unwrap();
    let tok_path = dir.join("tokenizer.json");
    std::fs::write(&tok_path, serde_json::to_vec(&tokenizer_json).unwrap()).unwrap();
    Arc::new(Qwen3Tokenizer::load_from_file_sync(tok_path.to_str().unwrap()).unwrap())
}

fn drive_nonblocking_step(
    state: &mut mlx_core::engine::hybrid_scheduler::HybridSchedulerState<Inner>,
    rx: &mut tokio::sync::mpsc::UnboundedReceiver<
        mlx_core::engine::model_command::ModelCommand<
            <Inner as mlx_core::engine::hybrid_scheduler::HybridSchedulerBackend>::FamilyCommand,
        >,
    >,
) -> bool {
    if !state.has_turns() && rx.is_empty() {
        return false;
    }
    assert!(matches!(
        state.drive(rx),
        mlx_core::model_thread::LoopControl::Continue
    ));
    true
}

fn make_scheduled_text_start_cmd(
    owner: &str,
    text: String,
    max_new_tokens: i32,
) -> (
    mlx_core::engine::cmd::ChatCmd,
    tokio::sync::oneshot::Receiver<napi::Result<mlx_core::engine::types::ChatResult>>,
) {
    let msg: ChatMessage =
        serde_json::from_value(serde_json::json!({"role": "user", "content": text})).unwrap();
    let (reply, rx) = tokio::sync::oneshot::channel();
    let cmd = mlx_core::engine::cmd::ChatCmd::SessionStart {
        messages: vec![msg],
        config: ChatConfig {
            cache_owner_id: Some(owner.to_string()),
            max_new_tokens: Some(max_new_tokens),
            temperature: Some(0.0),
            enable_mtp: Some(false),
            max_consecutive_tokens: Some(0),
            max_ngram_repeats: Some(0),
            reuse_cache: Some(true),
            ..Default::default()
        },
        reply,
        cancelled: Arc::new(AtomicBool::new(false)),
    };
    (cmd, rx)
}

fn make_scheduled_text_continue_cmd(
    owner: &str,
    text: String,
    max_new_tokens: i32,
) -> (
    mlx_core::engine::cmd::ChatCmd,
    tokio::sync::oneshot::Receiver<napi::Result<mlx_core::engine::types::ChatResult>>,
) {
    let msg: ChatMessage =
        serde_json::from_value(serde_json::json!({"role": "user", "content": text})).unwrap();
    let (reply, rx) = tokio::sync::oneshot::channel();
    let cmd = mlx_core::engine::cmd::ChatCmd::SessionContinue {
        messages: vec![msg],
        config: ChatConfig {
            cache_owner_id: Some(owner.to_string()),
            max_new_tokens: Some(max_new_tokens),
            temperature: Some(0.0),
            enable_mtp: Some(false),
            max_consecutive_tokens: Some(0),
            max_ngram_repeats: Some(0),
            reuse_cache: Some(true),
            ..Default::default()
        },
        reply,
        cancelled: Arc::new(AtomicBool::new(false)),
    };
    (cmd, rx)
}

#[test]
fn multi_seq_ssd_promotion_failure_recovers_layer_kv_and_rewinds_live_peers() {
    use mlx_core::engine::hybrid_scheduler::HybridSchedulerState;
    use mlx_core::engine::model_command::ModelCommand;

    if !metal_ready() || mlx_core::accelerator::cuda_ops_available() {
        return;
    }
    let _host = memory::scoped_fixture_host();
    let _multi_on = paged::scoped_ssd_kv_multi_seq_override(Some(true));
    let (_dir, gguf_path) = build_metal_single_pass_fixture();
    let tok_dir = TempDir::new("qwen4-longctx-promo-fail-tok");
    let tok = small_vocab_session_tokenizer(tok_dir.path());

    // Reference output for the live sibling peer (`owner-live`, 40 words, 8 tokens).
    let live_text = text_words(40, 3);
    let ref_live_text = {
        let ref_inner =
            build_scheduled_multi_ssd_inner(&gguf_path, &tok, 8, 8, 256, 1024, 2048, 48, false);
        let mut ref_state = HybridSchedulerState::new(ref_inner).unwrap();
        let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
        let (cmd, mut out_rx) = make_scheduled_text_start_cmd("owner-live", live_text.clone(), 8);
        tx.send(ModelCommand::from_chat(cmd)).unwrap();
        let mut got = None;
        for _ in 0..64 {
            if !drive_nonblocking_step(&mut ref_state, &mut rx) {
                break;
            }
            if let Ok(r) = out_rx.try_recv() {
                got = Some(r.unwrap());
                break;
            }
        }
        let got = got.expect("reference live peer must complete");
        assert_eq!(got.num_tokens, 8, "reference live peer token count");
        got.text
    };

    for (label, stage) in [
        (
            "post_drop_alloc",
            paged::MultiSeqSsdPromoteFaultStage::PostDropAlloc,
        ),
        (
            "post_drop_hydrate",
            paged::MultiSeqSsdPromoteFaultStage::PostDropHydrate,
        ),
    ] {
        // Physical ceiling = 6 blocks = 192 tokens (`physical_window = 185`).
        let inner =
            build_scheduled_multi_ssd_inner(&gguf_path, &tok, 6, 6, 185, 1024, 2048, 48, false);
        let mut state = HybridSchedulerState::new(inner).unwrap();
        let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();

        // 1. Complete and park an idle owner (`owner-parked`) on `LayerKVPool`.
        let (parked_cmd, mut parked_rx) =
            make_scheduled_text_start_cmd("owner-parked", text_words(24, 1), 2);
        tx.send(ModelCommand::from_chat(parked_cmd)).unwrap();
        let mut parked_done = false;
        for _ in 0..64 {
            if !drive_nonblocking_step(&mut state, &mut rx) {
                break;
            }
            if let Ok(res) = parked_rx.try_recv() {
                res.expect("parked idle owner turn 1 must succeed");
                parked_done = true;
                break;
            }
        }
        assert!(parked_done, "{label}: parked owner must finish turn 1");
        let seq_parked = *state
            .owner_sequences
            .get("owner-parked")
            .expect("parked owner must be registered");
        assert!(
            state.owner_last_used.contains_key(&seq_parked),
            "{label}: parked owner should have live timestamp before failed promotion"
        );

        // 2. Start a live sibling peer (`owner-live`, 8 decode tokens) and drive
        //    it partway into decode so its `rows[seq]` & `LayerKVPool` advance.
        let (live_cmd, mut live_rx) =
            make_scheduled_text_start_cmd("owner-live", live_text.clone(), 8);
        tx.send(ModelCommand::from_chat(live_cmd)).unwrap();
        let mut live_advanced = false;
        for _ in 0..8 {
            if !drive_nonblocking_step(&mut state, &mut rx) {
                break;
            }
            let live_seq = state.owner_sequences.get("owner-live").copied();
            if state.running_len_for_test() == 1
                && live_seq
                    .and_then(|seq| state.turn_mut(seq))
                    .is_some_and(|t| t.num_computed_tokens >= 40)
            {
                live_advanced = true;
                break;
            }
        }
        assert!(
            live_advanced,
            "{label}: live sibling peer must be mid-decode before promotion triggers"
        );
        assert!(
            live_rx.try_recv().is_err(),
            "{label}: live sibling peer must still be running when promotion triggers"
        );

        // 3. Inject a post-drop promotion failure and admit a long text turn
        //    (> 192 physical tokens) that drops `LayerKVPool` and fails!
        let (long_cmd, mut long_rx) =
            make_scheduled_text_start_cmd("owner-long", text_words(210, 9), 4);
        let mut long_res = None;
        let mut live_res = None;
        {
            let _fault = paged::scoped_fail_multi_seq_ssd_promote_for_test(
                stage,
                "injected_post_drop_ssd_promote_fault",
            );
            tx.send(ModelCommand::from_chat(long_cmd)).unwrap();
            for _tick in 0..128 {
                if !drive_nonblocking_step(&mut state, &mut rx) {
                    break;
                }
                if long_res.is_none()
                    && let Ok(r) = long_rx.try_recv()
                {
                    long_res = Some(r);
                }
                if live_res.is_none()
                    && let Ok(r) = live_rx.try_recv()
                {
                    live_res = Some(r);
                }
                if long_res.is_some() && live_res.is_some() {
                    break;
                }
            }
        }

        let long_err = long_res
            .unwrap_or_else(|| panic!("{label}: triggering long turn must report result"))
            .expect_err("triggering turn must fail with injected promotion error");
        assert!(
            long_err
                .reason
                .contains("injected_post_drop_ssd_promote_fault"),
            "{label}: unexpected long turn error: {}",
            long_err.reason
        );
        assert!(
            state.inner.decoder.paged.is_some()
                && state.inner.decoder.ssd_kv.is_none()
                && !state.inner.paged_restore_pending,
            "{label}: LayerKVPool must be cleanly recovered after failed post-drop promotion"
        );
        assert!(
            state.scheduler_stats().preemptions >= 1,
            "{label}: live sibling peer must rewind via preemption replay after LayerKVPool recovery"
        );
        let live_out = live_res
            .unwrap_or_else(|| panic!("{label}: live sibling peer must complete after rewind"))
            .unwrap_or_else(|e| {
                panic!("{label}: live sibling peer must NOT fail with frontier mismatch: {e}")
            });
        assert_eq!(live_out.num_tokens, 8, "{label}: live peer token count");
        assert_eq!(
            live_out.text, ref_live_text,
            "{label}: rewound live peer output must match untouched reference"
        );

        // 4. Parked idle owner must have downgraded cleanly to history-only and
        //    succeed on a follow-up `SessionContinue` on the recovered `LayerKVPool`.
        assert!(
            !state.owner_last_used.contains_key(&seq_parked),
            "{label}: parked idle owner live-table timestamp must be cleared on pool loss"
        );
        assert!(
            state.owner_sequences.contains_key("owner-parked")
                && state.owner_states.contains_key("owner-parked"),
            "{label}: parked idle owner must retain history-only owner entries"
        );
        let (cont_cmd, mut cont_rx) =
            make_scheduled_text_continue_cmd("owner-parked", text_words(12, 13), 3);
        tx.send(ModelCommand::from_chat(cont_cmd)).unwrap();
        let mut cont_res = None;
        for _ in 0..64 {
            if !drive_nonblocking_step(&mut state, &mut rx) {
                break;
            }
            if let Ok(r) = cont_rx.try_recv() {
                cont_res = Some(r);
                break;
            }
        }
        let cont_out = cont_res
            .unwrap_or_else(|| panic!("{label}: parked owner continuation must finish"))
            .unwrap_or_else(|e| {
                panic!(
                    "{label}: parked owner continuation must succeed on recovered LayerKVPool: {e}"
                )
            });
        assert_eq!(cont_out.num_tokens, 3);
    }
}

#[test]
fn multi_seq_ssd_non_oom_gpu_fault_detaches_poisoned_pool_and_recovers() {
    use mlx_core::engine::hybrid_scheduler::{HybridSchedulerBackend, HybridSchedulerState};
    use mlx_core::engine::model_command::ModelCommand;

    if !metal_ready() || mlx_core::accelerator::cuda_ops_available() {
        return;
    }
    let _host = memory::scoped_fixture_host();
    let _multi_on = paged::scoped_ssd_kv_multi_seq_override(Some(true));
    let (_dir, gguf_path) = build_metal_single_pass_fixture();
    let tok_dir = TempDir::new("qwen4-longctx-gpu-fault-tok");
    let tok = small_vocab_session_tokenizer(tok_dir.path());

    // Physical ceiling = 6 blocks = 192 tokens (`physical_window = 185`).
    // `hot_slots = 48` allows 2 concurrent lanes (`topk=16, per_lane=20 => 48/20 = 2`).
    let inner = build_scheduled_multi_ssd_inner(&gguf_path, &tok, 6, 6, 185, 1024, 4096, 48, false);
    let mut state = HybridSchedulerState::new(inner).unwrap();
    let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();

    // 1. Admit a long text turn (`owner-long`, ~210 tokens -> promotes to multi-seq
    //    `SsdKvPool`) and a short sibling peer (`owner-short`, ~36 tokens).
    let (long_cmd, mut long_rx) =
        make_scheduled_text_start_cmd("owner-long", text_words(210, 2), 6);
    let (short_cmd, mut short_rx) =
        make_scheduled_text_start_cmd("owner-short", text_words(36, 5), 6);
    tx.send(ModelCommand::from_chat(long_cmd)).unwrap();
    tx.send(ModelCommand::from_chat(short_cmd)).unwrap();

    // Drive until `SsdKvPool` is active and BOTH lanes are actively running.
    let mut both_running_on_ssd = false;
    for _ in 0..32 {
        if !drive_nonblocking_step(&mut state, &mut rx) {
            break;
        }
        if state.inner.decoder.ssd_kv.is_some()
            && state.inner.ssd_kv_owner.is_none()
            && state.running_len_for_test() == 2
        {
            assert_eq!(
                HybridSchedulerBackend::ssd_kv_max_active_lanes(&state.inner),
                Some(2)
            );
            both_running_on_ssd = true;
            break;
        }
    }
    assert!(
        both_running_on_ssd,
        "both lanes must be concurrently running on multi-seq SsdKvPool before latching gpu_fault (long_rx={:?}, short_rx={:?}, running={})",
        long_rx.try_recv(),
        short_rx.try_recv(),
        state.running_len_for_test(),
    );

    // 2. Latch a non-OOM `gpu_fault` directly on the active shared `SsdKvPool`
    //    (simulating an SSD KV layer sync failure). Previously `release_seq`
    //    rejected cleanup, the abort path discarded the error, and the poisoned
    //    `SsdKvPool` remained stranded forever rejecting all future requests.
    {
        let ssd_kv = state.inner.decoder.ssd_kv.as_mut().unwrap();
        ssd_kv.inject_next_commit_sync_error_for_test("injected_non_oom_ssd_kv_gpu_sync_fault");
        let sync_err = ssd_kv
            .sync_all_layers_for_commit("test_non_oom_gpu_fault")
            .expect_err("injected non-OOM sync fault must fail and latch gpu_fault");
        assert!(
            sync_err
                .reason
                .contains("injected_non_oom_ssd_kv_gpu_sync_fault")
        );
        assert!(
            ssd_kv.is_gpu_faulted(),
            "SsdKvPool must have gpu_fault latched before scheduler recovery"
        );
    }

    // 3. Drive the scheduler: the faulted step / abort path must detach and
    //    drop the poisoned `SsdKvPool` and restore a fresh `LayerKVPool`.
    let mut long_res = None;
    let mut short_res = None;
    for _tick in 0..128 {
        if !drive_nonblocking_step(&mut state, &mut rx) {
            break;
        }
        if long_res.is_none()
            && let Ok(r) = long_rx.try_recv()
        {
            long_res = Some(r);
        }
        if short_res.is_none()
            && let Ok(r) = short_rx.try_recv()
        {
            short_res = Some(r);
        }
        if long_res.is_some() && short_res.is_some() {
            break;
        }
    }
    assert!(
        long_res.is_some() && short_res.is_some(),
        "both in-flight turns must terminate cleanly after poisoned SsdKvPool teardown (long={:?}, short={:?})",
        long_res,
        short_res
    );
    assert!(
        state.inner.decoder.ssd_kv.is_none(),
        "poisoned SsdKvPool must be detached and dropped (never stranded)"
    );
    assert!(
        state.inner.decoder.paged.is_some() && !state.inner.paged_restore_pending,
        "fresh LayerKVPool must be restored after poisoned SsdKvPool teardown"
    );

    // 4. Subsequent scheduled request MUST succeed cleanly on the recovered
    //    scheduler (proving the poisoned `SsdKvPool` did not strand the engine).
    let (next_cmd, mut next_rx) =
        make_scheduled_text_start_cmd("owner-post-fault", text_words(32, 11), 4);
    tx.send(ModelCommand::from_chat(next_cmd)).unwrap();
    let mut next_res = None;
    for _ in 0..64 {
        if !drive_nonblocking_step(&mut state, &mut rx) {
            break;
        }
        if let Ok(r) = next_rx.try_recv() {
            next_res = Some(r);
            break;
        }
    }
    let next_out = next_res
        .expect("post-fault scheduled request must complete")
        .expect("post-fault scheduled request must succeed on recovered LayerKVPool");
    assert_eq!(next_out.num_tokens, 4);

    // 5. Direct `release_scheduled_cache` path: promote to multi-seq `SsdKvPool`
    //    with 1 sequence, latch non-OOM `gpu_fault`, and call
    //    `release_scheduled_cache(seq)` — must detach poisoned pool & restore
    //    `LayerKVPool` instead of failing `release_seq` and stranding the pool.
    let (long2_cmd, mut long2_rx) =
        make_scheduled_text_start_cmd("owner-long-2", text_words(210, 17), 2);
    tx.send(ModelCommand::from_chat(long2_cmd)).unwrap();
    let mut long2_done = false;
    for _ in 0..64 {
        if !drive_nonblocking_step(&mut state, &mut rx) {
            break;
        }
        if let Ok(r) = long2_rx.try_recv() {
            r.expect("re-promoted healthy SsdKvPool turn must succeed");
            long2_done = true;
            break;
        }
    }
    assert!(long2_done && state.inner.decoder.ssd_kv.is_some());
    let seq_long2 = *state.owner_sequences.get("owner-long-2").unwrap();
    {
        let ssd_kv = state.inner.decoder.ssd_kv.as_mut().unwrap();
        ssd_kv.inject_next_commit_sync_error_for_test("injected_release_path_gpu_fault");
        let _ = ssd_kv.sync_all_layers_for_commit("test_release_fault");
        assert!(ssd_kv.is_gpu_faulted());
    }
    state
        .inner
        .release_scheduled_cache(seq_long2)
        .expect("release_scheduled_cache must recover poisoned SsdKvPool cleanly");
    assert!(
        state.inner.decoder.ssd_kv.is_none()
            && state.inner.decoder.paged.is_some()
            && !state.inner.paged_restore_pending,
        "release_scheduled_cache on poisoned SsdKvPool must drop it and restore LayerKVPool"
    );
}

#[test]
fn multi_seq_ssd_slab_exhaustion_reclaims_idle_owner_instead_of_aborting() {
    use mlx_core::engine::hybrid_scheduler::HybridSchedulerState;
    use mlx_core::engine::model_command::ModelCommand;

    if !metal_ready() || mlx_core::accelerator::cuda_ops_available() {
        return;
    }
    let _host = memory::scoped_fixture_host();
    let _multi_on = paged::scoped_ssd_kv_multi_seq_override(Some(true));
    let (_dir, gguf_path) = build_metal_single_pass_fixture();
    let tok_dir = TempDir::new("qwen4-longctx-slab-reclaim-tok");
    let tok = small_vocab_session_tokenizer(tok_dir.path());

    // Configure a 2-slab multi-seq `SsdKvPool` (`aggregate_window_tokens = 2048`
    // = 2 slabs of 1,024 tokens = 64 scheduler blocks of 32 tokens).
    // `physical_window = 185` (6 blocks = 192 tokens) so a ~210-token prompt
    // promotes to `SsdKvPool`.
    let inner = build_scheduled_multi_ssd_inner(&gguf_path, &tok, 6, 6, 185, 2048, 2048, 48, false);
    let mut state = HybridSchedulerState::new(inner).unwrap();
    let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();

    // 1. Run idle completed Owner A (~210 tokens, 2 decode tokens) so it promotes
    //    into the 2-slab `SsdKvPool` and parks idle holding slab 0 (32 sched blocks).
    let (idle_cmd, mut idle_rx) =
        make_scheduled_text_start_cmd("owner-idle-slab", text_words(210, 4), 2);
    tx.send(ModelCommand::from_chat(idle_cmd)).unwrap();
    let mut idle_done = false;
    for _ in 0..64 {
        if !drive_nonblocking_step(&mut state, &mut rx) {
            break;
        }
        if let Ok(r) = idle_rx.try_recv() {
            r.expect("idle slab holder turn must succeed");
            idle_done = true;
            break;
        }
    }
    assert!(idle_done);
    let seq_idle = *state.owner_sequences.get("owner-idle-slab").unwrap();
    {
        let ssd_kv = state
            .inner
            .decoder
            .ssd_kv
            .as_ref()
            .expect("multi-seq SsdKvPool must be active");
        assert_eq!(ssd_kv.total_slab_count(), 2);
        assert_eq!(ssd_kv.free_slab_count(), 1);
        assert_eq!(ssd_kv.seq_slab_count(seq_idle), 1);
        assert_eq!(
            state.inner.scheduler_materialized_blocks(seq_idle),
            32,
            "scheduler_materialized_blocks must report slab-rounded 32 sched blocks/slab"
        );
        let snap = state.inner.scheduler_cache_snapshot().unwrap().unwrap();
        assert_eq!(snap.blocks.total_blocks, 64);
        assert_eq!(snap.blocks.allocated_blocks, 32);
        assert_eq!(snap.blocks.free_blocks, 32);
    }

    // 2. Admit active Owner B inside the single remaining free slab so BOTH
    //    slabs are occupied (`free_slab_count == 0`, idle Owner A STILL parked
    //    holding slab 0), then grow Owner B across the 1,024-token slab boundary!
    //    Pick a prompt length that fits inside the 32 free scheduler blocks
    //    alongside watermark + recurrent state so admission keeps Owner A alive.
    let snap = state.inner.scheduler_cache_snapshot().unwrap().unwrap();
    let rec_blocks = state
        .inner
        .recurrent_state_bytes()
        .div_ceil(snap.bytes_per_block.max(1)) as usize;
    // Leave comfortable headroom for 5% watermark (4 blocks) + recurrent state + 1 booking block.
    let max_admit_blocks = 32usize.saturating_sub(rec_blocks + 6).clamp(4, 24);
    let prompt_words = max_admit_blocks * 32 - 8;
    // Generate enough tokens to cross 1,024 tokens (into slab 2!).
    let tokens_to_cross = 1024usize.saturating_sub(prompt_words) + 12;

    let (grow_cmd, mut grow_rx) = make_scheduled_text_start_cmd(
        "owner-grow-slab",
        text_words(prompt_words, 19),
        tokens_to_cross as i32,
    );
    tx.send(ModelCommand::from_chat(grow_cmd)).unwrap();

    let mut saw_zero_free_with_idle_alive = false;
    let mut saw_idle_reclaimed = false;
    let mut grow_res = None;
    for _tick in 0..2048 {
        if !drive_nonblocking_step(&mut state, &mut rx) {
            break;
        }
        if let Some(ssd_kv) = state.inner.decoder.ssd_kv.as_ref() {
            if ssd_kv.free_slab_count() == 0 && ssd_kv.has_seq(seq_idle) {
                saw_zero_free_with_idle_alive = true;
            }
            if saw_zero_free_with_idle_alive && !ssd_kv.has_seq(seq_idle) {
                saw_idle_reclaimed = true;
            }
        }
        if let Ok(r) = grow_rx.try_recv() {
            grow_res = Some(r);
            break;
        }
    }

    assert!(
        saw_zero_free_with_idle_alive,
        "active Owner B must run alongside parked idle Owner A with 0 free slabs before crossing 1,024 tokens"
    );
    assert!(
        saw_idle_reclaimed,
        "HybridScheduler must reclaim idle Owner A's slab when Owner B crosses the 1,024-token boundary"
    );
    let grow_out = grow_res
        .expect("growing turn must finish")
        .expect("growing turn must succeed instead of aborting with 'virtual slab pool exhausted'");
    assert_eq!(grow_out.num_tokens as usize, tokens_to_cross);
    let seq_grow = *state.owner_sequences.get("owner-grow-slab").unwrap();
    let ssd_kv = state.inner.decoder.ssd_kv.as_ref().unwrap();
    assert_eq!(
        ssd_kv.seq_slab_count(seq_grow),
        2,
        "completed turn past 1,024 tokens must now own both slabs"
    );
    assert_eq!(state.inner.scheduler_materialized_blocks(seq_grow), 64);

    // 3. Verify reactive typed capacity refusal classification matches
    //    `SsdKvPool::is_slab_exhausted_error`.
    let synthetic_err = napi::Error::from_reason(format!(
        "test: {}",
        mlx_core::models::qwen4_exp::ssd_kv::SSD_KV_SLAB_EXHAUSTED_MSG
    ));
    assert!(
        state.inner.is_kv_capacity_error(&synthetic_err),
        "is_kv_capacity_error must classify SSD virtual slab exhaustion as recoverable capacity error"
    );
}

#[test]
fn long_text_admission_evicts_parked_idle_image_owner_and_promotes_immediately() {
    use mlx_core::engine::hybrid_scheduler::{HybridSchedulerState, ScheduledSsdKvPromotion};
    use mlx_core::engine::model_command::ModelCommand;

    if !metal_ready() || mlx_core::accelerator::cuda_ops_available() {
        return;
    }
    let _host = memory::scoped_fixture_host();
    let _multi_on = paged::scoped_ssd_kv_multi_seq_override(Some(true));
    let (_dir, gguf_path) = build_metal_single_pass_mm_fixture();
    let tok_dir = TempDir::new("qwen4-longctx-idle-media-evict-tok");
    let tok = mm_session_tokenizer(tok_dir.path());

    // Physical ceiling = 6 blocks = 192 tokens (`physical_window = 185`).
    let inner = build_scheduled_multi_ssd_inner(&gguf_path, &tok, 6, 6, 185, 1024, 2048, 32, true);
    let mut state = HybridSchedulerState::new(inner).unwrap();
    let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();

    // 1. Run a real image turn (`owner-img`) to completion on `LayerKVPool`
    //    so its completed media row (`media_digests` populated, turn closed)
    //    stays parked idle in `Inner`.
    let png = encode_solid_png(32, 32, [210, 40, 40]);
    let (img_reply, mut img_rx) = tokio::sync::oneshot::channel();
    let img_cmd = mlx_core::engine::cmd::ChatCmd::SessionStart {
        messages: vec![image_user_msg(&png, "describe t10 t11 t12 t13")],
        config: ChatConfig {
            cache_owner_id: Some("owner-img".to_string()),
            max_new_tokens: Some(2),
            temperature: Some(0.0),
            enable_mtp: Some(false),
            max_consecutive_tokens: Some(0),
            max_ngram_repeats: Some(0),
            reuse_cache: Some(true),
            ..Default::default()
        },
        reply: img_reply,
        cancelled: Arc::new(AtomicBool::new(false)),
    };
    tx.send(ModelCommand::from_chat(img_cmd)).unwrap();
    let mut img_done = false;
    for _ in 0..64 {
        if !drive_nonblocking_step(&mut state, &mut rx) {
            break;
        }
        if let Ok(r) = img_rx.try_recv() {
            let out = r.expect("image turn must succeed on LayerKVPool");
            assert_eq!(out.num_tokens, 2);
            img_done = true;
            break;
        }
    }
    assert!(
        img_done,
        "image turn must complete before long text arrives"
    );
    let seq_img = *state
        .owner_sequences
        .get("owner-img")
        .expect("image owner must be recorded");
    assert!(
        state.inner.seq_has_media(seq_img),
        "completed image owner must leave parked media state in Inner"
    );
    assert!(
        !state.inner.open_turns.contains(&seq_img),
        "completed image owner turn must be closed"
    );
    assert!(
        state.inner.decoder.paged.is_some() && state.inner.decoder.ssd_kv.is_none(),
        "image turn must finish on LayerKVPool"
    );

    // 2. Verify safety invariant while media turn is *active*: if `seq_img` is
    //    marked open (`open_turns`), promotion MUST legitimately `Defer`, AND
    //    if `seq_img` itself is the triggering turn, `prepare_scheduled_ssd_kv_for_turn`
    //    must return `NotNeeded` (never loop in `Defer`).
    assert_eq!(
        state
            .inner
            .prepare_scheduled_ssd_kv_for_turn(seq_img, 250, None, true)
            .unwrap(),
        ScheduledSsdKvPromotion::NotNeeded,
        "media-bearing triggering turn itself must stay on LayerKVPool (NotNeeded, not Defer)"
    );
    state.inner.open_turns.insert(seq_img);
    assert_eq!(
        state.inner.promote_paged_to_multi_seq_ssd_kv().unwrap(),
        ScheduledSsdKvPromotion::Defer,
        "actively open media turn must still Defer promotion until it completes"
    );
    state.inner.open_turns.remove(&seq_img);

    // 3. Now admit a long plain-text turn (`owner-long-text`, ~215 words > 192
    //    physical ceiling) while `owner-img` is parked IDLE. Promotion MUST
    //    evict the idle image row immediately and complete without stalling!
    let (text_cmd, mut text_rx) =
        make_scheduled_text_start_cmd("owner-long-text", text_words(215, 7), 4);
    tx.send(ModelCommand::from_chat(text_cmd)).unwrap();
    let mut text_res = None;
    for _tick in 0..64 {
        if !drive_nonblocking_step(&mut state, &mut rx) {
            break;
        }
        if let Ok(r) = text_rx.try_recv() {
            text_res = Some(r);
            break;
        }
    }
    let text_out = text_res
        .expect("long text turn must NOT stall behind parked idle image session")
        .expect("long text turn must promote and succeed cleanly");
    assert_eq!(text_out.num_tokens, 4);
    assert!(
        state.inner.decoder.ssd_kv.is_some() && state.inner.ssd_kv_owner.is_none(),
        "long text turn must have promoted cleanly to multi-seq SsdKvPool"
    );
    assert!(
        !state.inner.seq_has_media(seq_img),
        "parked idle image row must have been evicted before promotion"
    );
    assert!(
        !state.owner_last_used.contains_key(&seq_img),
        "evicted idle image owner must have its live-table timestamp cleared"
    );
    assert!(
        state.owner_sequences.contains_key("owner-img")
            && state.owner_states.contains_key("owner-img"),
        "evicted idle image owner must remain cleanly recorded as history-only"
    );
}

#[test]
fn multi_seq_ssd_poisoned_pool_during_idle_slab_reclaim_aborts_stale_plan_and_replays_cleanly() {
    use mlx_core::engine::hybrid_scheduler::HybridSchedulerState;
    use mlx_core::engine::model_command::ModelCommand;

    if !metal_ready() || mlx_core::accelerator::cuda_ops_available() {
        return;
    }
    let _host = memory::scoped_fixture_host();
    let _multi_on = paged::scoped_ssd_kv_multi_seq_override(Some(true));
    let (_dir, gguf_path) = build_metal_single_pass_fixture();
    let tok_dir = TempDir::new("qwen4-longctx-poison-reclaim-tok");
    let tok = small_vocab_session_tokenizer(tok_dir.path());

    // Measure a prompt length that admits into 1 slab alongside an idle owner
    // holding slab 0 on a 2-slab `SsdKvPool` (`aggregate_window_tokens = 2048`),
    // then crosses the 1,024-token slab boundary by 12 tokens.
    let (prompt_words, tokens_to_cross) = {
        let probe =
            build_scheduled_multi_ssd_inner(&gguf_path, &tok, 6, 6, 185, 2048, 2048, 48, false);
        let snap = probe.scheduler_cache_snapshot().unwrap().unwrap();
        let rec_blocks = probe
            .recurrent_state_bytes()
            .div_ceil(snap.bytes_per_block.max(1)) as usize;
        let max_admit_blocks = 32usize.saturating_sub(rec_blocks + 6).clamp(4, 24);
        let pw = max_admit_blocks * 32 - 8;
        (pw, 1024usize.saturating_sub(pw) + 12)
    };
    let grow_prompt = text_words(prompt_words, 23);

    // 1. Fault-free reference token stream for `owner-grow`.
    let ref_out = {
        let ref_inner =
            build_scheduled_multi_ssd_inner(&gguf_path, &tok, 6, 6, 185, 2048, 2048, 48, false);
        let mut ref_state = HybridSchedulerState::new(ref_inner).unwrap();
        let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
        let (cmd, mut out_rx) = make_scheduled_text_start_cmd(
            "owner-grow",
            grow_prompt.clone(),
            tokens_to_cross as i32,
        );
        tx.send(ModelCommand::from_chat(cmd)).unwrap();
        let mut got = None;
        for _ in 0..2048 {
            if !drive_nonblocking_step(&mut ref_state, &mut rx) {
                break;
            }
            if let Ok(r) = out_rx.try_recv() {
                got = Some(r.expect("reference run must succeed"));
                break;
            }
        }
        got.expect("reference run must finish")
    };
    assert_eq!(ref_out.num_tokens as usize, tokens_to_cross);

    // 2. Run on a 2-slab `SsdKvPool` with idle Owner A holding slab 0 and
    //    active Owner B occupying slab 1 (`free_slab_count == 0`).
    let inner = build_scheduled_multi_ssd_inner(&gguf_path, &tok, 6, 6, 185, 2048, 2048, 48, false);
    let mut state = HybridSchedulerState::new(inner).unwrap();
    let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();

    let (idle_cmd, mut idle_rx) =
        make_scheduled_text_start_cmd("owner-idle", text_words(210, 4), 2);
    tx.send(ModelCommand::from_chat(idle_cmd)).unwrap();
    let mut idle_done = false;
    for _ in 0..64 {
        if !drive_nonblocking_step(&mut state, &mut rx) {
            break;
        }
        if let Ok(r) = idle_rx.try_recv() {
            r.expect("idle slab holder turn must succeed");
            idle_done = true;
            break;
        }
    }
    assert!(idle_done);
    let seq_idle = *state.owner_sequences.get("owner-idle").unwrap();

    let (grow_cmd, mut grow_rx) =
        make_scheduled_text_start_cmd("owner-grow", grow_prompt, tokens_to_cross as i32);
    tx.send(ModelCommand::from_chat(grow_cmd)).unwrap();

    // Drive until Owner B sits at the exact 1,024-token slab boundary while
    // `free_slab_count == 0` and idle Owner A still occupies slab 0.
    let mut at_slab_boundary = false;
    for _ in 0..2048 {
        if !drive_nonblocking_step(&mut state, &mut rx) {
            break;
        }
        let seq_grow = state.owner_sequences.get("owner-grow").copied();
        if let (Some(seq_grow), Some(ssd_kv)) = (seq_grow, state.inner.decoder.ssd_kv.as_ref())
            && ssd_kv.free_slab_count() == 0
            && ssd_kv.has_seq(seq_idle)
            && state
                .turn_mut(seq_grow)
                .is_some_and(|t| t.num_computed_tokens == 1024)
        {
            at_slab_boundary = true;
            break;
        }
    }
    assert!(
        at_slab_boundary,
        "active turn must reach exact 1,024-token slab boundary while idle owner holds slab 0"
    );
    let seq_grow = *state.owner_sequences.get("owner-grow").unwrap();
    let gen_len_before_fault = state
        .turn_mut(seq_grow)
        .expect("active turn must still be live")
        .payload
        .generated_tokens
        .len();

    // 3. Latch a non-OOM `gpu_fault` right before the slab-crossing step.
    //    `step()` will plan `owner-grow` (1024 -> 1025), enter the idle-slab
    //    reclaim loop, release `owner-idle`, detect the poisoned `SsdKvPool`,
    //    and tear it down to an empty `LayerKVPool`. `step()` MUST abort the
    //    stale claimed plan WITHOUT running any decode against the empty pool!
    {
        let ssd_kv = state.inner.decoder.ssd_kv.as_mut().unwrap();
        ssd_kv.inject_next_commit_sync_error_for_test("injected_reclaim_boundary_gpu_fault");
        let _ = ssd_kv.sync_all_layers_for_commit("test_reclaim_boundary_fault");
        assert!(ssd_kv.is_gpu_faulted());
    }

    assert!(
        drive_nonblocking_step(&mut state, &mut rx),
        "scheduler must stay alive on the fault-triggered slab reclaim tick"
    );
    assert!(
        grow_rx.try_recv().is_err(),
        "surviving turn must rewind for replay instead of failing on the reclaim tick"
    );
    assert!(
        state.scheduler_stats().preemptions >= 1,
        "poisoned pool teardown during idle-slab reclaim must rewind active peer into preemption replay"
    );
    assert_eq!(
        state
            .turn_mut(seq_grow)
            .expect("rewound turn must remain in scheduler")
            .payload
            .generated_tokens
            .len(),
        gen_len_before_fault,
        "stale claimed plan must NEVER sample a garbage token against the empty replacement LayerKVPool"
    );
    assert!(
        state
            .inner
            .decoder
            .ssd_kv
            .as_ref()
            .is_none_or(|pool| !pool.is_gpu_faulted()),
        "poisoned SsdKvPool must be detached immediately on the reclaim tick"
    );

    // 4. Drive to completion: surviving turn replays its full prompt+prefix
    //    context on a fresh healthy `SsdKvPool` and produces the exact same
    //    token stream as the fault-free reference!
    let mut grow_res = None;
    for _ in 0..2048 {
        if !drive_nonblocking_step(&mut state, &mut rx) {
            break;
        }
        if let Ok(r) = grow_rx.try_recv() {
            grow_res = Some(r);
            break;
        }
    }
    let grow_out = grow_res
        .expect("replayed turn must finish")
        .expect("replayed turn must succeed cleanly");
    assert_eq!(grow_out.num_tokens, ref_out.num_tokens);
    assert_eq!(
        grow_out.text, ref_out.text,
        "replayed turn after poisoned idle-slab reclaim must match fault-free reference token stream exactly"
    );
}

#[test]
fn multi_seq_ssd_repetition_cutoff_at_slab_boundary_finishes_without_evicting_or_preempting() {
    use mlx_core::engine::hybrid_scheduler::HybridSchedulerState;
    use mlx_core::engine::model_command::ModelCommand;

    if !metal_ready() || mlx_core::accelerator::cuda_ops_available() {
        return;
    }
    let _host = memory::scoped_fixture_host();
    let _multi_on = paged::scoped_ssd_kv_multi_seq_override(Some(true));
    let (_dir, gguf_path) = build_metal_single_pass_fixture();
    let tok_dir = TempDir::new("qwen4-longctx-rep-boundary-tok");
    let tok = small_vocab_session_tokenizer(tok_dir.path());

    // Helper: arm repetition cutoff on `seq_id`'s un-emitted decode anchor so
    // the next step terminates BEFORE forwarding (allocating zero KV).
    let arm_anchor_repetition_cutoff = |state: &mut HybridSchedulerState<Inner>, seq_id: u32| {
        let turn = state
            .turn_mut(seq_id)
            .expect("target turn must be active when arming repetition cutoff");
        assert!(
            !turn.payload.pending_token_emitted,
            "decode anchor must be un-emitted at boundary"
        );
        let anchor = *turn
            .token_history
            .last()
            .expect("decode turn must have pending anchor");
        turn.payload.params.max_consecutive_tokens = 2;
        let last_emitted = turn
            .payload
            .generated_tokens
            .last_mut()
            .expect("decode turn at 1,024 tokens must already have emitted tokens");
        *last_emitted = anchor;
    };

    // Part A: Solo terminal turn at exact 1,024-token slab boundary with a
    // parked idle owner holding the only other slab (`free_slab_count == 0`).
    // The terminal turn MUST finish immediately without evicting the idle owner
    // or triggering preemption!
    {
        let inner =
            build_scheduled_multi_ssd_inner(&gguf_path, &tok, 6, 6, 185, 2048, 2048, 48, false);
        let mut state = HybridSchedulerState::new(inner).unwrap();
        let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();

        let (idle_cmd, mut idle_rx) =
            make_scheduled_text_start_cmd("owner-idle-rep", text_words(210, 4), 2);
        tx.send(ModelCommand::from_chat(idle_cmd)).unwrap();
        let mut idle_done = false;
        for _ in 0..64 {
            if !drive_nonblocking_step(&mut state, &mut rx) {
                break;
            }
            if let Ok(r) = idle_rx.try_recv() {
                r.expect("idle owner turn must succeed");
                idle_done = true;
                break;
            }
        }
        assert!(idle_done);
        let seq_idle = *state.owner_sequences.get("owner-idle-rep").unwrap();

        let snap = state.inner.scheduler_cache_snapshot().unwrap().unwrap();
        let rec_blocks = state
            .inner
            .recurrent_state_bytes()
            .div_ceil(snap.bytes_per_block.max(1)) as usize;
        let max_admit_blocks = 32usize.saturating_sub(rec_blocks + 6).clamp(4, 24);
        let prompt_words = max_admit_blocks * 32 - 8;
        let max_new = 1024usize.saturating_sub(prompt_words) + 20;

        let (rep_cmd, mut rep_rx) = make_scheduled_text_start_cmd(
            "owner-rep-solo",
            text_words(prompt_words, 11),
            max_new as i32,
        );
        tx.send(ModelCommand::from_chat(rep_cmd)).unwrap();

        let mut reached_boundary = false;
        for _ in 0..2048 {
            if !drive_nonblocking_step(&mut state, &mut rx) {
                break;
            }
            let seq_rep = state.owner_sequences.get("owner-rep-solo").copied();
            if let (Some(seq_rep), Some(ssd_kv)) = (seq_rep, state.inner.decoder.ssd_kv.as_ref())
                && ssd_kv.free_slab_count() == 0
                && ssd_kv.has_seq(seq_idle)
                && state
                    .turn_mut(seq_rep)
                    .is_some_and(|t| t.num_computed_tokens == 1024)
            {
                reached_boundary = true;
                break;
            }
        }
        assert!(
            reached_boundary,
            "Part A: solo turn must reach 1,024-token boundary with 0 free slabs and idle owner alive"
        );
        let seq_rep = *state.owner_sequences.get("owner-rep-solo").unwrap();
        arm_anchor_repetition_cutoff(&mut state, seq_rep);

        assert!(drive_nonblocking_step(&mut state, &mut rx));
        let rep_out = rep_rx
            .try_recv()
            .expect("Part A: repetition-cutoff turn must finish immediately on the boundary tick")
            .expect("Part A: repetition-cutoff turn must succeed cleanly");
        assert_eq!(rep_out.finish_reason, "repetition");
        let ssd_kv = state.inner.decoder.ssd_kv.as_ref().unwrap();
        assert!(
            ssd_kv.has_seq(seq_idle),
            "Part A: terminal repetition-cutoff turn must NOT evict parked idle owner"
        );
        assert_eq!(
            ssd_kv.seq_slab_count(seq_rep),
            1,
            "Part A: terminal repetition-cutoff turn must NOT allocate a second slab"
        );
        assert_eq!(
            state.scheduler_stats().preemptions,
            0,
            "Part A: zero preemptions expected"
        );
    }

    // Part B: Two live concurrent turns on a full 2-slab `SsdKvPool` (0 free
    // slabs, 0 idle owners). Both hit the 1,024-token boundary together:
    // - `owner-peer` (older) needs slab 2,
    // - `owner-rep-peer` (newer) triggers repetition cutoff (needs 0 KV).
    // `owner-rep-peer` MUST settle immediately without being preempted, freeing
    // its slab so `owner-peer` continues with ZERO preemptions!
    {
        let inner =
            build_scheduled_multi_ssd_inner(&gguf_path, &tok, 6, 6, 185, 2048, 2048, 48, false);
        let mut state = HybridSchedulerState::new(inner).unwrap();
        let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();

        let prompt_words = 215usize;
        let max_new = (1024usize - prompt_words + 16) as i32;
        let (peer_cmd, mut peer_rx) =
            make_scheduled_text_start_cmd("owner-peer-grow", text_words(prompt_words, 5), max_new);
        let (rep_cmd, mut rep_rx) =
            make_scheduled_text_start_cmd("owner-rep-peer", text_words(prompt_words, 17), max_new);
        tx.send(ModelCommand::from_chat(peer_cmd)).unwrap();
        tx.send(ModelCommand::from_chat(rep_cmd)).unwrap();

        let mut both_at_boundary = false;
        for _ in 0..2048 {
            if !drive_nonblocking_step(&mut state, &mut rx) {
                break;
            }
            let seq_peer = state.owner_sequences.get("owner-peer-grow").copied();
            let seq_rep = state.owner_sequences.get("owner-rep-peer").copied();
            if let (Some(seq_peer), Some(seq_rep), Some(ssd_kv)) =
                (seq_peer, seq_rep, state.inner.decoder.ssd_kv.as_ref())
                && ssd_kv.free_slab_count() == 0
                && state.running_len_for_test() == 2
                && state
                    .turn_mut(seq_peer)
                    .is_some_and(|t| t.num_computed_tokens == 1024)
                && state
                    .turn_mut(seq_rep)
                    .is_some_and(|t| t.num_computed_tokens == 1024)
            {
                both_at_boundary = true;
                break;
            }
        }
        assert!(
            both_at_boundary,
            "Part B: both live turns must concurrently reach 1,024-token boundary with 0 free slabs"
        );
        let seq_peer = *state.owner_sequences.get("owner-peer-grow").unwrap();
        let seq_rep = *state.owner_sequences.get("owner-rep-peer").unwrap();
        arm_anchor_repetition_cutoff(&mut state, seq_rep);

        // On the exact boundary step, `owner-rep-peer` must settle immediately
        // via repetition cutoff while `owner-peer-grow` is reinstated into the
        // freed slab with ZERO preemptions!
        assert!(drive_nonblocking_step(&mut state, &mut rx));
        let rep_out = rep_rx
            .try_recv()
            .expect("Part B: repetition-cutoff peer must finish immediately on the boundary tick")
            .expect("Part B: repetition-cutoff peer must succeed cleanly");
        assert_eq!(rep_out.finish_reason, "repetition");
        assert_eq!(
            state.scheduler_stats().preemptions,
            0,
            "Part B: neither terminal peer nor growing sibling may be preempted"
        );

        // Drive `owner-peer-grow` to completion past 1,024 tokens into slab 2.
        let mut peer_res = None;
        for _ in 0..256 {
            if !drive_nonblocking_step(&mut state, &mut rx) {
                break;
            }
            if let Ok(r) = peer_rx.try_recv() {
                peer_res = Some(r);
                break;
            }
        }
        let peer_out = peer_res
            .expect("Part B: growing peer must complete")
            .expect("Part B: growing peer must succeed after terminal peer freed its slab");
        assert_eq!(peer_out.num_tokens, max_new as u32);
        assert_eq!(
            state.scheduler_stats().preemptions,
            0,
            "Part B: growing peer must complete with ZERO preemptions"
        );
        assert_eq!(
            state
                .inner
                .decoder
                .ssd_kv
                .as_ref()
                .unwrap()
                .seq_slab_count(seq_peer),
            2
        );
    }
}

#[test]
fn multi_seq_ssd_completion_poison_teardown_rewinds_detached_sibling_instead_of_reinstating() {
    use mlx_core::engine::hybrid_scheduler::HybridSchedulerState;
    use mlx_core::engine::model_command::ModelCommand;

    if !metal_ready() || mlx_core::accelerator::cuda_ops_available() {
        return;
    }
    let _host = memory::scoped_fixture_host();
    let _multi_on = paged::scoped_ssd_kv_multi_seq_override(Some(true));
    let (_dir, gguf_path) = build_metal_single_pass_fixture();
    let tok_dir = TempDir::new("qwen4-longctx-complete-poison-tok");
    let tok = small_vocab_session_tokenizer(tok_dir.path());

    let prompt_words = 215usize;
    let max_new = (1024usize - prompt_words + 16) as i32;
    let peer_prompt = text_words(prompt_words, 5);
    let rep_prompt = text_words(prompt_words, 17);

    // 1. Fault-free reference token stream for Lane B (`owner-peer-grow`).
    let ref_peer_out = {
        let ref_inner =
            build_scheduled_multi_ssd_inner(&gguf_path, &tok, 6, 6, 185, 2048, 2048, 48, false);
        let mut ref_state = HybridSchedulerState::new(ref_inner).unwrap();
        let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
        let (cmd, mut out_rx) =
            make_scheduled_text_start_cmd("owner-peer-grow", peer_prompt.clone(), max_new);
        tx.send(ModelCommand::from_chat(cmd)).unwrap();
        let mut got = None;
        for _ in 0..2048 {
            if !drive_nonblocking_step(&mut ref_state, &mut rx) {
                break;
            }
            if let Ok(r) = out_rx.try_recv() {
                got = Some(r.expect("reference run must succeed"));
                break;
            }
        }
        got.expect("reference run must finish")
    };
    assert_eq!(ref_peer_out.num_tokens, max_new as u32);

    // 2. Run two concurrent live lanes on a full 2-slab `SsdKvPool` (0 free
    //    slabs, 0 idle owners) until both sit at the 1,024-token slab boundary:
    //    - Lane B (`owner-peer-grow`, older) needs slab 2 (will be denied by
    //      slab gate and detached into `outcome.preempted`),
    //    - Lane A (`owner-rep-peer`, newer) hits repetition cutoff (0 growth,
    //      completes in `finish_step` and enters `finish_completed`).
    let inner = build_scheduled_multi_ssd_inner(&gguf_path, &tok, 6, 6, 185, 2048, 2048, 48, false);
    let mut state = HybridSchedulerState::new(inner).unwrap();
    let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();

    let (peer_cmd, mut peer_rx) =
        make_scheduled_text_start_cmd("owner-peer-grow", peer_prompt, max_new);
    let (rep_cmd, mut rep_rx) =
        make_scheduled_text_start_cmd("owner-rep-peer", rep_prompt, max_new);
    tx.send(ModelCommand::from_chat(peer_cmd)).unwrap();
    tx.send(ModelCommand::from_chat(rep_cmd)).unwrap();

    let mut both_at_boundary = false;
    for _ in 0..2048 {
        if !drive_nonblocking_step(&mut state, &mut rx) {
            break;
        }
        let seq_peer = state.owner_sequences.get("owner-peer-grow").copied();
        let seq_rep = state.owner_sequences.get("owner-rep-peer").copied();
        if let (Some(seq_peer), Some(seq_rep), Some(ssd_kv)) =
            (seq_peer, seq_rep, state.inner.decoder.ssd_kv.as_ref())
            && ssd_kv.free_slab_count() == 0
            && state.running_len_for_test() == 2
            && state
                .turn_mut(seq_peer)
                .is_some_and(|t| t.num_computed_tokens == 1024)
            && state
                .turn_mut(seq_rep)
                .is_some_and(|t| t.num_computed_tokens == 1024)
        {
            both_at_boundary = true;
            break;
        }
    }
    assert!(
        both_at_boundary,
        "both lanes must reach 1,024-token boundary concurrently with 0 free slabs"
    );
    let seq_peer = *state.owner_sequences.get("owner-peer-grow").unwrap();
    let seq_rep = *state.owner_sequences.get("owner-rep-peer").unwrap();

    // Arm Lane A's repetition cutoff right on its un-emitted boundary anchor.
    {
        let turn_rep = state.turn_mut(seq_rep).unwrap();
        assert!(!turn_rep.payload.pending_token_emitted);
        let anchor = *turn_rep.token_history.last().unwrap();
        turn_rep.payload.params.max_consecutive_tokens = 2;
        *turn_rep.payload.generated_tokens.last_mut().unwrap() = anchor;
    }
    let peer_gen_before = state
        .turn_mut(seq_peer)
        .unwrap()
        .payload
        .generated_tokens
        .len();

    // 3. Latch non-OOM `gpu_fault` right before the boundary step:
    //    - 0 idle owners exist, so `step()`'s slab reclaim loop exits without
    //      touching the poisoned pool.
    //    - Slab gate grants Lane A (0 growth) and denies Lane B (detached into
    //      `outcome.preempted`).
    //    - `finish_completed(Lane A)` calls `finalize_paged_turn`, detects the
    //      poisoned `SsdKvPool`, tears it down to an empty `LayerKVPool`, and
    //      wipes Lane B's KV & recurrent state.
    //    - `settle_step_impl` MUST rewind Lane B via preemption replay instead
    //      of reinstating Lane B in place at token 1,024 against empty KV!
    {
        let ssd_kv = state.inner.decoder.ssd_kv.as_mut().unwrap();
        ssd_kv.inject_next_commit_sync_error_for_test("injected_completion_finalize_gpu_fault");
        let _ = ssd_kv.sync_all_layers_for_commit("test_completion_finalize_fault");
        assert!(ssd_kv.is_gpu_faulted());
    }

    assert!(
        drive_nonblocking_step(&mut state, &mut rx),
        "scheduler must stay alive across poisoned completion teardown"
    );
    let rep_out = rep_rx
        .try_recv()
        .expect("Lane A must complete immediately on the boundary step")
        .expect("Lane A must terminate cleanly via repetition cutoff");
    assert_eq!(rep_out.finish_reason, "repetition");
    assert!(
        peer_rx.try_recv().is_err(),
        "Lane B must rewind for replay instead of failing on poisoned completion"
    );
    assert_eq!(
        state.running_len_for_test(),
        0,
        "detached Lane B must NOT be reinstated into running after poisoned pool teardown"
    );
    assert!(
        state.scheduler_stats().preemptions >= 1,
        "Lane B must be rewound through preemption replay after its KV was destroyed"
    );
    let peer_turn = state
        .turn_mut(seq_peer)
        .expect("rewound Lane B must remain in scheduler preempted queue");
    assert_eq!(
        peer_turn.num_computed_tokens, 0,
        "rewound Lane B must reset computed frontier to 0 for full prompt+prefix replay"
    );
    assert_eq!(
        peer_turn.payload.generated_tokens.len(),
        peer_gen_before,
        "Lane B must NOT sample any token against an empty replacement KV table"
    );
    assert!(
        state.inner.decoder.ssd_kv.is_none()
            && state.inner.decoder.paged.is_some()
            && !state.inner.paged_restore_pending,
        "poisoned SsdKvPool must be torn down to a fresh LayerKVPool before Lane B resumes"
    );

    // 4. Drive Lane B to completion: it must re-promote a fresh healthy
    //    `SsdKvPool`, replay its full context, and produce the EXACT same token
    //    stream as the fault-free reference run!
    let mut peer_res = None;
    for _ in 0..2048 {
        if !drive_nonblocking_step(&mut state, &mut rx) {
            break;
        }
        if let Ok(r) = peer_rx.try_recv() {
            peer_res = Some(r);
            break;
        }
    }
    let peer_out = peer_res
        .expect("rewound Lane B must finish")
        .expect("rewound Lane B must succeed cleanly");
    assert_eq!(peer_out.num_tokens, ref_peer_out.num_tokens);
    assert_eq!(
        peer_out.text, ref_peer_out.text,
        "Lane B replayed after completion-triggered poison teardown must match fault-free reference exactly"
    );
}

#[test]
fn multi_lane_ssd_kv_decode_lanes_preserves_step_ahead_and_uses_async_read_wave() {
    use mlx_core::models::qwen4_exp::ssd_kv::SsdKvPool;
    use mlx_paged_attn::metal::MetalDtype;

    if !metal_ready() || mlx_core::accelerator::cuda_ops_available() {
        return;
    }
    let _host = memory::scoped_fixture_host();

    // 20-layer direct-Metal fixture: 5 QSA layers (`FULL_ATTN_INTERVAL = 4`),
    // native `indexer_n_heads = 4`, `indexer_head_dim = 128`, `ratio = 4`,
    // `indexer_budget = 64` (`topk = 16` 4-token blocks per lane).
    let (_dir, gguf_path) = build_metal_single_pass_fixture_layers(20);
    let mut cand = open_direct_metal_inner(&gguf_path, 1024);
    {
        let cfg = Arc::make_mut(&mut cand.decoder.config);
        cfg.kv_format = KvFormat::Int8;
        cfg.max_position_embeddings = cfg.max_position_embeddings.max(1024);
    }
    let c = cand.decoder.config.as_ref().clone();
    let num_qsa_layers = full_attention_layers(&c);
    assert_eq!(num_qsa_layers, 5);

    // 3 asymmetric prompts crossing `indexer_budget = 64` (`nb = 24, 27, 30`,
    // total 81 4-token blocks) sharing ONE tight `hot_slots = 60` pool:
    // - 81 > 60 forces cold blocks on SSD across all 5 QSA layers,
    // - 3 * (topk 16 + 1 write block) = 51 <= 60 fits inside one multi-lane
    //   `ReadWave` per layer!
    let seq_ids = [101u32, 202u32, 303u32];
    let prompts: Vec<Vec<u32>> = [
        (96usize, 0x1111_2222_3333_4444u64),
        (108usize, 0x5555_6666_7777_8888u64),
        (120usize, 0x9999_AAAA_BBBB_CCCCu64),
    ]
    .into_iter()
    .map(|(len, seed)| {
        let mut rng = SplitMix(seed);
        (0..len)
            .map(|_| 8 + (rng.next_u32() % ((c.vocab_size as u32).saturating_sub(8))))
            .collect()
    })
    .collect();

    // Independent solo in-RAM `LayerKVPool` references (same Int8 KV geometry).
    let mut refs: Vec<Inner> = (0..3)
        .map(|idx| {
            let mut r = open_direct_metal_inner(&gguf_path, 1024);
            {
                let cfg = Arc::make_mut(&mut r.decoder.config);
                cfg.kv_format = KvFormat::Int8;
                cfg.max_position_embeddings = cfg.max_position_embeddings.max(1024);
            }
            let rc = r.decoder.config.as_ref().clone();
            r.decoder.paged = Some(paged::create_with_blocks(&rc, 16, 16).unwrap());
            r.decoder.context_window = 1024;
            r.activate_paged_seq(seq_ids[idx]).unwrap();
            let _ = r.decoder.prefill_chunk(&prompts[idx], None, true).unwrap();
            r
        })
        .collect();

    cand.decoder.paged = None;
    cand.decoder.ssd_kv = Some(
        SsdKvPool::new_multi(num_qsa_layers, 60, 4096, MetalDtype::BFloat16)
            .expect("SsdKvPool::new_multi must succeed"),
    );
    cand.decoder.context_window = 1024;
    cand.decoder.set_ssd_kv_prefetch_for_test(Some(true));

    // Prefill all 3 sequences into the shared `SsdKvPool` and capture initial
    // greedy tokens via the exact `activate_paged_seq` + `park_row` lifecycle.
    let mut next_tokens = Vec::with_capacity(3);
    for (idx, &seq) in seq_ids.iter().enumerate() {
        cand.activate_paged_seq(seq).unwrap();
        let mut prefill_logits = None;
        for chunk in prompts[idx].chunks(32) {
            prefill_logits = Some(cand.decoder.prefill_chunk(chunk, None, true).unwrap());
        }
        next_tokens.push(argmax(&f32s(prefill_logits.as_ref().unwrap())));
    }

    {
        let ssd_kv = cand.decoder.ssd_kv.as_ref().unwrap();
        assert!(
            ssd_kv.stats().evictions > 0,
            "tight hot_slots=60 across 81 blocks must evict cold blocks to SSD"
        );
        for q in 0..num_qsa_layers {
            assert!(
                seq_ids.iter().any(|&s| ssd_kv.seq_has_cold_blocks(s, q)),
                "QSA layer {q} must have cold blocks on SSD before multi-lane decode"
            );
        }
    }

    // Run 5 consecutive multi-lane `decode_lanes` steps via
    // `Inner::run_paged_decode_step_batched` (which calls `activate_paged_seq`
    // -> `park_row` -> `take_active_state` -> `Decoder::take_state` for every
    // lane on every step!).
    //
    // - Step 0 (cold): warms `step_ahead_by_seq` via on-demand faulting
    //   (`num_qsa_layers = 5` layer syncs).
    // - Steps 1..4 (warm): `take_state()` MUST preserve `step_ahead_by_seq`, so
    //   each step launches ONE async `ReadWave` (`layer_ready == true`), enters
    //   the zero-mid-sync dual-select fast path, and incurs at most 1 `gpu_sync`
    //   per step (NOT 5 `gpu_syncs/step`!).
    let mut step0_syncs = 0u64;
    let mut warm_syncs = Vec::new();
    let mut warm_ssd_reads = 0u64;
    for step in 0..5 {
        let batch: Vec<(u32, u32)> = seq_ids
            .iter()
            .copied()
            .zip(next_tokens.iter().copied())
            .collect();
        let before = cand.decoder.ssd_kv.as_ref().unwrap().stats().clone();
        let batch_logits = cand
            .run_paged_decode_step_batched(&batch)
            .unwrap_or_else(|e| panic!("multi-lane decode_lanes step {step} failed: {e}"));
        let batch_f32 = f32s(&batch_logits);
        let after = cand.decoder.ssd_kv.as_ref().unwrap().stats();
        let delta_syncs = after.gpu_syncs.saturating_sub(before.gpu_syncs);
        let delta_reads = after.ssd_reads.saturating_sub(before.ssd_reads);

        // Every lane MUST retain all `num_qsa_layers` step-ahead predictions
        // even after `decode_lanes` ran `activate_paged_seq` / `park_row`!
        for &seq in &seq_ids {
            assert_eq!(
                cand.decoder.ssd_kv_step_ahead_len_for_test(seq),
                num_qsa_layers,
                "step {step}: seq {seq} lost step_ahead_by_seq after decode_lanes / take_state"
            );
        }

        if step == 0 {
            step0_syncs = delta_syncs;
        } else {
            warm_syncs.push(delta_syncs);
            warm_ssd_reads = warm_ssd_reads.saturating_add(delta_reads);
            assert!(
                delta_syncs <= 1,
                "step {step}: warm multi-lane decode_lanes must use async ReadWave with <= 1 gpu_sync/step, got {delta_syncs} (num_qsa_layers={num_qsa_layers})"
            );
        }

        // Verify coherent finite logits matching solo in-RAM references.
        let vocab = c.vocab_size;
        assert_eq!(batch_f32.len(), 3 * vocab);
        for idx in 0..3 {
            let ref_logits = refs[idx].decoder.step(next_tokens[idx]).unwrap();
            let ref_f32 = f32s(&ref_logits);
            let lane_f32 = &batch_f32[idx * vocab..(idx + 1) * vocab];
            let max_diff = lane_f32
                .iter()
                .zip(ref_f32.iter())
                .map(|(&a, &b)| {
                    assert!(a.is_finite(), "step {step} lane {idx}: non-finite logit");
                    (a - b).abs()
                })
                .fold(0.0f32, f32::max);
            assert!(
                max_diff < 1.0,
                "step {step} lane {idx}: max logit diff {max_diff} vs reference too large"
            );
            next_tokens[idx] = argmax(&ref_f32);
        }
    }

    assert!(
        step0_syncs >= num_qsa_layers as u64,
        "step 0 cold bootstrap should fault all {num_qsa_layers} QSA layers on-demand (got {step0_syncs})"
    );
    assert!(
        warm_syncs.iter().all(|&s| s <= 1),
        "steps 1..4 must stay at <= 1 gpu_sync/step, got {warm_syncs:?}"
    );
    assert!(
        warm_ssd_reads > 0,
        "steps 1..4 must actually execute async ReadWave SSD reads on cold blocks (got 0)"
    );

    // Also verify `decode_lanes_greedy` preserves `step_ahead_by_seq` and stays
    // at <= 1 gpu_sync/step across a follow-up greedy multi-lane step!
    let greedy_batch: Vec<(u32, u32)> = seq_ids
        .iter()
        .copied()
        .zip(next_tokens.iter().copied())
        .collect();
    let before_greedy = cand.decoder.ssd_kv.as_ref().unwrap().stats().clone();
    let greedy_ids =
        HybridSchedulerBackend::run_scheduled_decode_greedy(&mut cand, &greedy_batch).unwrap();
    let _ = greedy_ids.to_int32().unwrap();
    let after_greedy = cand.decoder.ssd_kv.as_ref().unwrap().stats();
    let greedy_syncs = after_greedy
        .gpu_syncs
        .saturating_sub(before_greedy.gpu_syncs);
    assert!(
        greedy_syncs <= 1,
        "warm multi-lane decode_lanes_greedy must incur <= 1 gpu_sync, got {greedy_syncs}"
    );
    for &seq in &seq_ids {
        assert_eq!(
            cand.decoder.ssd_kv_step_ahead_len_for_test(seq),
            num_qsa_layers,
            "seq {seq} must retain step_ahead_by_seq after decode_lanes_greedy"
        );
    }

    // Direct contract check: `take_state()` preserves `step_ahead_by_seq`, while
    // true `reset()` still clears the active sequence's prefetch history!
    cand.activate_paged_seq(seq_ids[0]).unwrap();
    let parked = cand.decoder.take_state();
    assert_eq!(
        cand.decoder.ssd_kv_step_ahead_len_for_test(seq_ids[0]),
        num_qsa_layers,
        "Decoder::take_state() must preserve step_ahead_by_seq for the parked sequence"
    );
    cand.decoder.restore_state(parked);
    cand.decoder.reset();
    assert_eq!(
        cand.decoder.ssd_kv_step_ahead_len_for_test(seq_ids[0]),
        0,
        "Decoder::reset() must still clear step_ahead_by_seq for the active sequence"
    );
    assert_eq!(
        cand.decoder.ssd_kv_step_ahead_len_for_test(seq_ids[1]),
        num_qsa_layers,
        "Decoder::reset() on active seq 0 must still preserve sibling sequences' step_ahead_by_seq"
    );
}
