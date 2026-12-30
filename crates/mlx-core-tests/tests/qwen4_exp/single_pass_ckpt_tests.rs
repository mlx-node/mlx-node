//! Round 2A: Single-Pass Metal Prefill Checkpointing (`qwen4_exp`) tests.
//!
//! Covers:
//! 1. Pure planning tests (`pass_ends_from`, `Turn::interior_point`, `Turn::runs`).
//! 2. Metal kernel bit-exact parity for `gdn_prefill_fused_ckpt` (sequential scan
//!    and WY-NAX paths) and `ple_gate_conv_metal_ckpt` against 2-pass splits.
//! 3. End-to-end Metal direct `Inner` test with `open = [62, 63]`: single-pass
//!    `[0..146)` publication of `replay = 128`, in-RAM follow-up resume at `128`,
//!    SSD (`PrefixDisk`) restart resume at `128`, and legacy `direct_inner()`
//!    staying gated off.
//! 4. `ResumablePrefill` budgeted-yield parity with interleaved peer work across
//!    layer-boundary pause/resume carrying `prefill_ckpt`.

use super::support::TempDir;
use mlx_core::array::{DType, MxArray};
use mlx_core::disk_tier::DiskTierOptions;
use mlx_core::engine::backend::{PagedBackend, PagedPrefix};
use mlx_core::engine::hybrid_scheduler::{HybridSchedulerBackend, ScheduledPrefillPass};
use mlx_core::engine::memory_plan::MemoryPlan;
use mlx_core::kernels::qwen4::metal::{
    gdn_prefill_fused, gdn_prefill_fused_ckpt, gdn_prefill_fused_ckpt_force_non_nax,
    gdn_prefill_fused_force_non_nax, ple_gate_conv_metal, ple_gate_conv_metal_ckpt,
};
use mlx_core::models::qwen4_exp::{
    Inner, LANES, SavedHistory, decoder, gguf, media, memory, paged, prefix_disk, prefix_state,
    weights,
};
use mlx_core::stream::{DeviceType, Stream};
use mlx_core::tokenizer::Qwen3Tokenizer;
use mlx_core::utils::gguf::{GgufMetaValue, GgufTensorType};
use mlx_core::utils::gguf_test_fixtures::build_minimal_gguf;
use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

pub(crate) const OPEN: [u32; 2] = [62, 63];

struct XorRng(u64);

impl XorRng {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    fn f32(&mut self, scale: f32) -> f32 {
        let u = ((self.next_u64() >> 40) as f32) / ((1u32 << 24) as f32);
        (u * 2.0 - 1.0) * scale
    }

    fn vec_f32(&mut self, len: usize, scale: f32, bias: f32) -> Vec<f32> {
        (0..len).map(|_| bias + self.f32(scale)).collect()
    }
}

fn gpu() -> Stream {
    Stream::default(DeviceType::Gpu)
}

pub(crate) fn f32s(a: &MxArray) -> Vec<f32> {
    a.eval();
    a.to_float32().unwrap().to_vec()
}

fn bf16_array(rng: &mut XorRng, shape: &[i64], scale: f32, bias: f32) -> MxArray {
    let n = shape.iter().product::<i64>() as usize;
    let vals = rng.vec_f32(n, scale, bias);
    let arr = MxArray::from_float32(&vals, shape)
        .unwrap()
        .astype(DType::BFloat16)
        .unwrap();
    arr.eval();
    arr
}

fn f32_array(rng: &mut XorRng, shape: &[i64], scale: f32, bias: f32) -> MxArray {
    let n = shape.iter().product::<i64>() as usize;
    let vals = rng.vec_f32(n, scale, bias);
    let arr = MxArray::from_float32(&vals, shape).unwrap();
    arr.eval();
    arr
}

fn assert_bit_exact(label: &str, got: &MxArray, want: &MxArray) {
    let g = f32s(got);
    let w = f32s(want);
    assert_eq!(g.len(), w.len(), "{label}: len mismatch");
    for (idx, (&gv, &wv)) in g.iter().zip(w.iter()).enumerate() {
        assert_eq!(
            gv.to_bits(),
            wv.to_bits(),
            "{label}: bit mismatch at index {idx}: got={gv} (0x{:08x}) want={wv} (0x{:08x})",
            gv.to_bits(),
            wv.to_bits()
        );
    }
}

pub(crate) fn rel_l2(got: &[f32], want: &[f32]) -> (f32, f32) {
    assert_eq!(got.len(), want.len());
    let mut num = 0.0f64;
    let mut den = 0.0f64;
    let mut max_abs = 0.0f32;
    for (&g, &w) in got.iter().zip(want.iter()) {
        assert!(g.is_finite() && w.is_finite(), "non-finite value");
        let d = (g - w).abs();
        max_abs = max_abs.max(d);
        num += (d as f64) * (d as f64);
        den += (w as f64) * (w as f64);
    }
    let rel = if den > 0.0 {
        (num / den).sqrt() as f32
    } else {
        max_abs
    };
    (rel, max_abs)
}

pub(crate) fn argmax(logits: &[f32]) -> u32 {
    logits
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1).then(b.0.cmp(&a.0)))
        .map(|(i, _)| i as u32)
        .unwrap()
}

pub(crate) fn prompt_tokens(len: usize, seed: u32) -> Vec<u32> {
    (0..len as u32)
        .map(|i| 3 + (i * 7 + seed * 13) % 59)
        .collect()
}

fn prompt_with_open(len: usize, open_at: usize, seed: u32) -> Vec<u32> {
    let mut tokens = prompt_tokens(len, seed);
    tokens[open_at] = OPEN[0];
    tokens[open_at + 1] = OPEN[1];
    tokens
}

// ============================================================================
// 1. Pure Planning Tests (`pass_ends_from`, `interior_point`, `Turn::runs`)
// ============================================================================

#[test]
fn pass_ends_from_walks_from_cached_and_respects_anchors() {
    // Incremental resume [16032..16500) with window 1024 must NOT split at 16384.
    assert_eq!(
        prefix_state::pass_ends_from(16032, 16500, &[], |_| 1024),
        vec![16500]
    );
    // Anchors <= start are ignored; anchors in (start, len) stay pass ends.
    assert_eq!(
        prefix_state::pass_ends_from(16032, 17500, &[4096, 16032, 16384, 17408], |_| 1024),
        vec![16384, 17408, 17500]
    );
    // start == 0 matches pass_ends verbatim.
    let anchors = [256, 1536];
    assert_eq!(
        prefix_state::pass_ends_from(0, 2000, &anchors, |_| 1024),
        prefix_state::pass_ends(2000, &anchors, |_| 1024)
    );
    assert_eq!(
        prefix_state::pass_ends_from(512, 512, &[], |_| 1024),
        Vec::<usize>::new()
    );
}

#[test]
fn turn_interior_point_and_runs_singleton_guard() {
    use mlx_core::models::qwen4_exp::decoder::GroupLimit;
    use prefix_state::{Point, Turn};

    let make_turn = |single_pass_ckpt: bool, ends: Vec<usize>, points: Vec<Point>| Turn {
        salt: 0,
        prompt_len: *ends.last().unwrap_or(&0),
        publish: true,
        is_media: false,
        resume: 0,
        last_end: 0,
        ends,
        lineage: Vec::new(),
        chain: Vec::new(),
        keys: Vec::new(),
        points,
        dynamic_points: HashSet::new(),
        cursor: 0,
        reached_replay: false,
        canonical: true,
        uses: Vec::new(),
        checkpoint: None,
        replay: None,
        single_pass_ckpt,
    };

    let replay_128 = Point {
        row: 128,
        checkpoint: false,
        head: false,
    };

    // Disabled when single_pass_ckpt is false.
    let off = make_turn(false, vec![146], vec![replay_128]);
    assert_eq!(off.interior_point(0, 146), None);
    assert!(!off.has_pending_interior_point());

    // Boundary match (point == pass end) has no pending interior point.
    let boundary_only = make_turn(true, vec![128, 146], vec![replay_128]);
    assert!(!boundary_only.has_pending_interior_point());

    // Empty points list has no pending interior point.
    let empty_pts = make_turn(true, vec![146], Vec::new());
    assert!(!empty_pts.has_pending_interior_point());

    // Active when strictly inside (start, end) and aligned.
    let mut on = make_turn(true, vec![146], vec![replay_128]);
    assert_eq!(on.interior_point(0, 146), Some(replay_128));
    assert!(on.has_pending_interior_point());
    // Boundary match (end == 128) is not interior.
    assert_eq!(on.interior_point(0, 128), None);
    // Unaligned local offset (start = 1, local_ckpt = 127) is rejected.
    assert_eq!(on.interior_point(1, 146), None);
    // Advancing cursor past 128 clears interior_point and pending reservation.
    assert_eq!(on.reach(128, true), Some(replay_128));
    assert_eq!(on.interior_point(0, 146), None);
    assert!(!on.has_pending_interior_point());

    // Turn::runs never groups a pass containing an interior point with neighbors.
    let replay_1280 = Point {
        row: 1280,
        checkpoint: false,
        head: false,
    };
    let mut multi = make_turn(true, vec![512, 1024, 1536, 2048], vec![replay_1280]);
    assert!(multi.has_pending_interior_point());
    let runs = multi.runs(0, 2048, 512, GroupLimit::Whole);
    assert_eq!(
        runs,
        vec![
            vec![(0, 512), (512, 1024)],
            vec![(1024, 1536)],
            vec![(1536, 2048)],
        ]
    );
    assert_eq!(multi.reach(512, true), None);
    assert!(multi.has_pending_interior_point());
    assert_eq!(multi.reach(1024, true), None);
    assert!(multi.has_pending_interior_point());
    assert_eq!(multi.reach(1280, true), Some(replay_1280));
    assert!(!multi.has_pending_interior_point());
}

// ============================================================================
// 2. Metal Kernel Bit-Exact Checkpoint Parity (`GDN` & `PLE`)
// ============================================================================

#[test]
fn gdn_prefill_fused_ckpt_matches_two_pass_split() {
    if !mlx_core::accelerator::host_has_metal()
        || !mlx_core::engine::persistence::compiled_forward_backend_available()
    {
        return;
    }
    let hk = 2i64;
    let hv = 4i64;
    let qkv_w = 2 * hk * 128 + hv * 128;
    let z_w = hv * 128;
    let eps = 1e-6f32;

    // (label, total_t, ckpt_row, force_non_nax, with_initial_state, expect_state_bit_exact)
    let cases = [
        ("scan_t48_ckpt32_cold", 48i64, 32usize, false, false, true),
        ("scan_t48_ckpt32_warm", 48i64, 32usize, false, true, true),
        (
            "non_nax_t146_ckpt128_warm",
            146i64,
            128usize,
            true,
            true,
            true,
        ),
        ("wy_t146_ckpt128_cold", 146i64, 128usize, false, false, true),
        ("wy_t192_ckpt128_warm", 192i64, 128usize, false, true, true),
        ("wy_t146_ckpt32_warm", 146i64, 32usize, false, true, false),
    ];

    for (label, total_t, ckpt_row, force_non_nax, with_initial, state_exact) in cases {
        let mut rng = XorRng(0x6D17_C4E7_0000_0001 ^ (total_t as u64) ^ ((ckpt_row as u64) << 16));
        let qkv = bf16_array(&mut rng, &[1, total_t, qkv_w], 0.25, 0.0);
        let z = bf16_array(&mut rng, &[1, total_t, z_w], 0.25, 0.0);
        let a = bf16_array(&mut rng, &[1, total_t, hv], 0.15, -0.1);
        let b = bf16_array(&mut rng, &[1, total_t, hv], 0.15, 0.05);
        let conv_w = f32_array(&mut rng, &[qkv_w, 4], 0.2, 0.0);
        let scale = f32_array(&mut rng, &[hv], 0.2, -0.5);
        let dt = f32_array(&mut rng, &[hv], 0.2, -0.2);
        let norm_w = f32_array(&mut rng, &[128], 0.1, 1.0);
        let state_in = with_initial.then(|| f32_array(&mut rng, &[1, hv, 128, 128], 0.15, 0.0));
        let hist_in = with_initial.then(|| bf16_array(&mut rng, &[3, qkv_w], 0.2, 0.0));

        let (y_full, st_full, hi_full, st_ckpt, hi_ckpt) = if force_non_nax {
            gdn_prefill_fused_ckpt_force_non_nax(
                &qkv,
                &z,
                &a,
                &b,
                &conv_w,
                &scale,
                &dt,
                &norm_w,
                state_in.as_ref(),
                hist_in.as_ref(),
                eps,
                true,
                true,
                ckpt_row,
            )
            .unwrap()
            .expect("gdn_prefill_fused_ckpt_force_non_nax must succeed on Metal")
        } else {
            gdn_prefill_fused_ckpt(
                &qkv,
                &z,
                &a,
                &b,
                &conv_w,
                &scale,
                &dt,
                &norm_w,
                state_in.as_ref(),
                hist_in.as_ref(),
                eps,
                true,
                true,
                ckpt_row,
            )
            .unwrap()
            .expect("gdn_prefill_fused_ckpt must succeed on Metal")
        };

        // Single-pass non-ckpt baseline must match (y, state_out, history_out) bit-for-bit.
        let (y_plain, st_plain, hi_plain) = if force_non_nax {
            gdn_prefill_fused_force_non_nax(
                &qkv,
                &z,
                &a,
                &b,
                &conv_w,
                &scale,
                &dt,
                &norm_w,
                state_in.as_ref(),
                hist_in.as_ref(),
                eps,
                true,
                true,
            )
            .unwrap()
            .unwrap()
        } else {
            gdn_prefill_fused(
                &qkv,
                &z,
                &a,
                &b,
                &conv_w,
                &scale,
                &dt,
                &norm_w,
                state_in.as_ref(),
                hist_in.as_ref(),
                eps,
                true,
                true,
            )
            .unwrap()
            .unwrap()
        };
        assert_bit_exact(&format!("{label}: y vs non-ckpt"), &y_full, &y_plain);
        assert_bit_exact(
            &format!("{label}: state_out vs non-ckpt"),
            &st_full,
            &st_plain,
        );
        assert_bit_exact(
            &format!("{label}: history_out vs non-ckpt"),
            &hi_full,
            &hi_plain,
        );

        // Two-pass split: Pass 1 = [0..ckpt_row), Pass 2 = [ckpt_row..total_t).
        let ck = ckpt_row as i64;
        let qkv1 = qkv.slice_axis(1, 0, ck).unwrap();
        let z1 = z.slice_axis(1, 0, ck).unwrap();
        let a1 = a.slice_axis(1, 0, ck).unwrap();
        let b1 = b.slice_axis(1, 0, ck).unwrap();
        let (y1, st1, hi1) = if force_non_nax {
            gdn_prefill_fused_force_non_nax(
                &qkv1,
                &z1,
                &a1,
                &b1,
                &conv_w,
                &scale,
                &dt,
                &norm_w,
                state_in.as_ref(),
                hist_in.as_ref(),
                eps,
                true,
                true,
            )
            .unwrap()
            .unwrap()
        } else {
            gdn_prefill_fused(
                &qkv1,
                &z1,
                &a1,
                &b1,
                &conv_w,
                &scale,
                &dt,
                &norm_w,
                state_in.as_ref(),
                hist_in.as_ref(),
                eps,
                true,
                true,
            )
            .unwrap()
            .unwrap()
        };

        // Conv history checkpoint is always bit-exact regardless of scan vs WY-NAX.
        assert_bit_exact(&format!("{label}: history_ckpt vs pass1"), &hi_ckpt, &hi1);
        if state_exact {
            assert_bit_exact(&format!("{label}: state_ckpt vs pass1"), &st_ckpt, &st1);
        } else {
            let (rel, max_abs) = rel_l2(&f32s(&st_ckpt), &f32s(&st1));
            assert!(
                rel < 2e-3,
                "{label}: state_ckpt vs pass1 scan diverged: rel_l2={rel} max_abs={max_abs}"
            );
        }

        // Resuming Pass 2 from (st_ckpt, hi_ckpt) reproduces [ckpt_row..total_t).
        let qkv2 = qkv.slice_axis(1, ck, total_t).unwrap();
        let z2 = z.slice_axis(1, ck, total_t).unwrap();
        let a2 = a.slice_axis(1, ck, total_t).unwrap();
        let b2 = b.slice_axis(1, ck, total_t).unwrap();
        let (y2, st2, hi2) = if force_non_nax {
            gdn_prefill_fused_force_non_nax(
                &qkv2,
                &z2,
                &a2,
                &b2,
                &conv_w,
                &scale,
                &dt,
                &norm_w,
                Some(&st_ckpt),
                Some(&hi_ckpt),
                eps,
                true,
                true,
            )
            .unwrap()
            .unwrap()
        } else {
            gdn_prefill_fused(
                &qkv2,
                &z2,
                &a2,
                &b2,
                &conv_w,
                &scale,
                &dt,
                &norm_w,
                Some(&st_ckpt),
                Some(&hi_ckpt),
                eps,
                true,
                true,
            )
            .unwrap()
            .unwrap()
        };
        assert_bit_exact(&format!("{label}: pass2 history_out"), &hi2, &hi_full);
        let y1_full = y_full.slice_axis(1, 0, ck).unwrap();
        let y2_full = y_full.slice_axis(1, ck, total_t).unwrap();
        if state_exact {
            assert_bit_exact(&format!("{label}: pass1 y"), &y1, &y1_full);
        } else {
            let (rel_y1, _) = rel_l2(&f32s(&y1), &f32s(&y1_full));
            assert!(rel_y1 < 5e-3, "{label}: pass1 y rel_l2={rel_y1}");
        }
        if force_non_nax || (total_t < 64) || (total_t - ck >= 64) {
            assert_bit_exact(&format!("{label}: pass2 y"), &y2, &y2_full);
            assert_bit_exact(&format!("{label}: 2-pass state_out"), &st2, &st_full);
        } else {
            // Pass 2 tail < 64 runs sequential scan while full pass ran WY-NAX.
            let (rel_st, _) = rel_l2(&f32s(&st2), &f32s(&st_full));
            let (rel_y2, _) = rel_l2(&f32s(&y2), &f32s(&y2_full));
            assert!(rel_st < 2e-3, "{label}: pass2 state rel_l2={rel_st}");
            assert!(rel_y2 < 5e-3, "{label}: pass2 y rel_l2={rel_y2}");
        }
    }
}

#[test]
fn ple_gate_conv_metal_ckpt_matches_two_pass_split() {
    if !mlx_core::accelerator::host_has_metal()
        || !mlx_core::engine::persistence::compiled_forward_backend_available()
    {
        return;
    }
    let h = 256i64;
    let hc = 4i64;
    let w = h * hc;
    let eps = 1e-6f32;

    for (total_t, ckpt_row, with_hist, fuse_res) in [
        (48i64, 32usize, false, true),
        (48i64, 32usize, true, false),
        (146i64, 128usize, false, true),
        (146i64, 128usize, true, true),
        // ckpt_row < keep (9) exercises reading history_in for src < keep.
        (20i64, 4usize, true, true),
        (20i64, 4usize, false, true),
    ] {
        let label = format!("ple_t{total_t}_ckpt{ckpt_row}_hist{with_hist}_res{fuse_res}");
        let mut rng = XorRng(0x91E0_C4E7_1234_5678 ^ (total_t as u64) ^ ((ckpt_row as u64) << 8));
        let x = bf16_array(&mut rng, &[1, total_t, w], 0.25, 0.0);
        let key = bf16_array(&mut rng, &[1, total_t, w], 0.25, 0.0);
        let value = bf16_array(&mut rng, &[1, total_t, h], 0.25, 0.0);
        let norm_key_w = f32_array(&mut rng, &[w], 0.05, 1.0);
        let norm_query_w = f32_array(&mut rng, &[w], 0.05, 1.0);
        let norm_conv_w = f32_array(&mut rng, &[w], 0.05, 1.0);
        let conv_w = f32_array(&mut rng, &[w, 4], 0.15, 0.0);
        let hist_in = with_hist.then(|| bf16_array(&mut rng, &[9, w], 0.2, 0.0));

        let (out_full, hist_full, hist_ckpt) = ple_gate_conv_metal_ckpt(
            &x,
            &key,
            &value,
            &norm_key_w,
            &norm_query_w,
            &norm_conv_w,
            &conv_w,
            hist_in.as_ref(),
            eps,
            0.0,
            fuse_res,
            ckpt_row,
        )
        .unwrap()
        .expect("ple_gate_conv_metal_ckpt must succeed on Metal");

        let (out_plain, hist_plain) = ple_gate_conv_metal(
            &x,
            &key,
            &value,
            &norm_key_w,
            &norm_query_w,
            &norm_conv_w,
            &conv_w,
            hist_in.as_ref(),
            eps,
            0.0,
            fuse_res,
        )
        .unwrap()
        .unwrap();
        assert_bit_exact(&format!("{label}: out vs non-ckpt"), &out_full, &out_plain);
        assert_bit_exact(
            &format!("{label}: hist vs non-ckpt"),
            &hist_full,
            &hist_plain,
        );

        let ck = ckpt_row as i64;
        let (out1, hist1) = ple_gate_conv_metal(
            &x.slice_axis(1, 0, ck).unwrap(),
            &key.slice_axis(1, 0, ck).unwrap(),
            &value.slice_axis(1, 0, ck).unwrap(),
            &norm_key_w,
            &norm_query_w,
            &norm_conv_w,
            &conv_w,
            hist_in.as_ref(),
            eps,
            0.0,
            fuse_res,
        )
        .unwrap()
        .unwrap();
        assert_bit_exact(
            &format!("{label}: history_ckpt vs pass1"),
            &hist_ckpt,
            &hist1,
        );

        let (out2, hist2) = ple_gate_conv_metal(
            &x.slice_axis(1, ck, total_t).unwrap(),
            &key.slice_axis(1, ck, total_t).unwrap(),
            &value.slice_axis(1, ck, total_t).unwrap(),
            &norm_key_w,
            &norm_query_w,
            &norm_conv_w,
            &conv_w,
            Some(&hist_ckpt),
            eps,
            0.0,
            fuse_res,
        )
        .unwrap()
        .unwrap();
        let out_split = MxArray::concatenate(&out1, &out2, 1).unwrap();
        assert_bit_exact(&format!("{label}: 2-pass out"), &out_split, &out_full);
        assert_bit_exact(&format!("{label}: 2-pass hist_out"), &hist2, &hist_full);
    }
}

// ============================================================================
// 3 & 4. Compact 8-Layer Full-Geometry Metal Direct Fixture Helpers
// ============================================================================

pub(crate) fn build_metal_single_pass_fixture() -> (TempDir, PathBuf) {
    build_metal_single_pass_fixture_layers(8)
}

pub(crate) fn build_metal_single_pass_fixture_layers(num_layers: usize) -> (TempDir, PathBuf) {
    let mut rng = XorRng(0x2026_2A00_CAFE_F00Du64);

    let f32_bytes = |rng: &mut XorRng, n: usize, scale: f32, bias: f32| -> Vec<u8> {
        let mut out = Vec::with_capacity(n * 4);
        for _ in 0..n {
            out.extend_from_slice(&(bias + rng.f32(scale)).to_le_bytes());
        }
        out
    };
    let bf16_bytes = |rng: &mut XorRng, n: usize, scale: f32| -> Vec<u8> {
        let mut out = Vec::with_capacity(n * 2);
        for _ in 0..n {
            out.extend_from_slice(&half::bf16::from_f32(rng.f32(scale)).to_bits().to_le_bytes());
        }
        out
    };
    let q8_0_bytes = |rng: &mut XorRng, rows: usize, cols: usize, scale: f32| -> Vec<u8> {
        let blocks = rows * (cols / 32);
        let mut out = Vec::with_capacity(blocks * 34);
        for _ in 0..blocks {
            let d = half::f16::from_f32((rng.f32(0.5).abs() + 0.1) * scale);
            out.extend_from_slice(&d.to_bits().to_le_bytes());
            for _ in 0..32 {
                let q = ((rng.next_u64() % 21) as i8) - 10;
                out.push(q as u8);
            }
        }
        out
    };

    const H: usize = 256;
    const HC: usize = 4;
    const W: usize = H * HC; // 1024
    const RANK: usize = 32;
    const D_FF: usize = 64;
    const EXPERTS: usize = 8;
    const TOP_K: usize = 2;
    const VOCAB: usize = 64;
    const FULL_ATTN_INTERVAL: usize = 4; // QSA at layers 3, 7, 11, ...; GDN elsewhere
    const HK: usize = 2;
    const HV: usize = 4;
    const KD: usize = 128;
    const VD: usize = 128;
    const QKV_DIM: usize = 2 * HK * KD + HV * VD; // 1024
    const Z_DIM: usize = HV * VD; // 512
    const Q_HEADS: usize = 16;
    const KV_HEADS: usize = 2;
    const HEAD_DIM: usize = 256;
    const INDEXER_HEADS: usize = 4;
    const INDEXER_DIM: usize = 128;
    const RATIO: usize = 4;
    const PLE_HEAD_DIM: usize = 32;
    const PLE_DIM: usize = PLE_HEAD_DIM * 2; // ngram=3, heads_per_ngram=1 -> 2 heads

    let mut tensors: Vec<(String, Vec<u64>, GgufTensorType, Vec<u8>)> = Vec::new();

    // Token embeddings (BF16) + output head + final HC mixer
    let mut tok_embd = Vec::with_capacity(VOCAB * H * 2);
    for v_idx in 0..VOCAB {
        for col in 0..H {
            let mut val = rng.f32(0.15);
            if col < 16 {
                val += 0.12 + 0.015 * ((v_idx % 8) as f32);
            }
            tok_embd.extend_from_slice(&half::bf16::from_f32(val).to_bits().to_le_bytes());
        }
    }
    tensors.push((
        "token_embd.weight".into(),
        vec![H as u64, VOCAB as u64],
        GgufTensorType::BF16,
        tok_embd,
    ));
    let mut out_head = Vec::with_capacity(VOCAB * H * 2);
    for v_idx in 0..VOCAB {
        for col in 0..H {
            let mut val = rng.f32(0.08);
            if col == (v_idx % H) {
                val += 0.4;
            }
            out_head.extend_from_slice(&half::bf16::from_f32(val).to_bits().to_le_bytes());
        }
    }
    tensors.push((
        "output.weight".into(),
        vec![H as u64, VOCAB as u64],
        GgufTensorType::BF16,
        out_head,
    ));
    tensors.push((
        "per_layer_token_embd.weight".into(),
        vec![PLE_HEAD_DIM as u64, 32],
        GgufTensorType::BF16,
        bf16_bytes(&mut rng, 32 * PLE_HEAD_DIM, 0.2),
    ));
    tensors.push((
        "output_hc_norm.weight".into(),
        vec![W as u64],
        GgufTensorType::F32,
        f32_bytes(&mut rng, W, 0.05, 1.0),
    ));
    tensors.push((
        "output_hc_down.weight".into(),
        vec![W as u64, RANK as u64],
        GgufTensorType::Q8_0,
        q8_0_bytes(&mut rng, RANK, W, 0.002),
    ));
    tensors.push((
        "output_hc_up.weight".into(),
        vec![RANK as u64, W as u64],
        GgufTensorType::Q8_0,
        q8_0_bytes(&mut rng, W, RANK, 0.002),
    ));

    for layer in 0..num_layers {
        // PLE on layers 1 and 5 (one before the ResumablePrefill layer-3 yield, one after).
        if layer == 1 || layer == 5 {
            tensors.push((
                format!("blk.{layer}.ple_key.weight"),
                vec![PLE_DIM as u64, W as u64],
                GgufTensorType::BF16,
                bf16_bytes(&mut rng, W * PLE_DIM, 0.05),
            ));
            tensors.push((
                format!("blk.{layer}.ple_value.weight"),
                vec![PLE_DIM as u64, H as u64],
                GgufTensorType::BF16,
                bf16_bytes(&mut rng, H * PLE_DIM, 0.05),
            ));
            for name in ["ple_norm_key", "ple_norm_query", "ple_norm_conv"] {
                tensors.push((
                    format!("blk.{layer}.{name}.weight"),
                    vec![W as u64],
                    GgufTensorType::F32,
                    f32_bytes(&mut rng, W, 0.05, 1.0),
                ));
            }
            tensors.push((
                format!("blk.{layer}.ple_conv1d.weight"),
                vec![4, W as u64],
                GgufTensorType::F32,
                f32_bytes(&mut rng, W * 4, 0.05, 0.0),
            ));
        }

        for kind in ["hc_attn", "hc_ffn"] {
            tensors.push((
                format!("blk.{layer}.{kind}_norm.weight"),
                vec![W as u64],
                GgufTensorType::F32,
                f32_bytes(&mut rng, W, 0.05, 1.0),
            ));
            tensors.push((
                format!("blk.{layer}.{kind}_down.weight"),
                vec![W as u64, RANK as u64],
                GgufTensorType::Q8_0,
                q8_0_bytes(&mut rng, RANK, W, 0.002),
            ));
            tensors.push((
                format!("blk.{layer}.{kind}_up.weight"),
                vec![RANK as u64, W as u64],
                GgufTensorType::Q8_0,
                q8_0_bytes(&mut rng, W, RANK, 0.002),
            ));
            tensors.push((
                format!("blk.{layer}.{kind}_inject.weight"),
                vec![W as u64, HC as u64],
                GgufTensorType::F32,
                f32_bytes(&mut rng, HC * W, 0.01, 0.0),
            ));
        }

        let is_full_attn = (layer + 1).is_multiple_of(FULL_ATTN_INTERVAL);
        if !is_full_attn {
            tensors.push((
                format!("blk.{layer}.attn_qkv.weight"),
                vec![H as u64, QKV_DIM as u64],
                GgufTensorType::Q8_0,
                q8_0_bytes(&mut rng, QKV_DIM, H, 0.002),
            ));
            tensors.push((
                format!("blk.{layer}.attn_gate.weight"),
                vec![H as u64, Z_DIM as u64],
                GgufTensorType::Q8_0,
                q8_0_bytes(&mut rng, Z_DIM, H, 0.002),
            ));
            tensors.push((
                format!("blk.{layer}.ssm_alpha.weight"),
                vec![H as u64, HV as u64],
                GgufTensorType::BF16,
                bf16_bytes(&mut rng, HV * H, 0.02),
            ));
            tensors.push((
                format!("blk.{layer}.ssm_beta.weight"),
                vec![H as u64, HV as u64],
                GgufTensorType::BF16,
                bf16_bytes(&mut rng, HV * H, 0.02),
            ));
            tensors.push((
                format!("blk.{layer}.ssm_out.weight"),
                vec![Z_DIM as u64, H as u64],
                GgufTensorType::Q8_0,
                q8_0_bytes(&mut rng, H, Z_DIM, 0.002),
            ));
            tensors.push((
                format!("blk.{layer}.ssm_conv1d.weight"),
                vec![4, QKV_DIM as u64],
                GgufTensorType::F32,
                f32_bytes(&mut rng, QKV_DIM * 4, 0.05, 0.0),
            ));
            tensors.push((
                format!("blk.{layer}.ssm_a"),
                vec![HV as u64],
                GgufTensorType::F32,
                f32_bytes(&mut rng, HV, 0.2, -0.5),
            ));
            tensors.push((
                format!("blk.{layer}.ssm_dt.bias"),
                vec![HV as u64],
                GgufTensorType::F32,
                f32_bytes(&mut rng, HV, 0.2, -0.2),
            ));
            tensors.push((
                format!("blk.{layer}.ssm_norm.weight"),
                vec![VD as u64],
                GgufTensorType::F32,
                f32_bytes(&mut rng, VD, 0.05, 1.0),
            ));
        } else {
            tensors.push((
                format!("blk.{layer}.attn_q.weight"),
                vec![H as u64, (2 * Q_HEADS * HEAD_DIM) as u64],
                GgufTensorType::Q8_0,
                q8_0_bytes(&mut rng, 2 * Q_HEADS * HEAD_DIM, H, 0.002),
            ));
            tensors.push((
                format!("blk.{layer}.attn_k.weight"),
                vec![H as u64, (KV_HEADS * HEAD_DIM) as u64],
                GgufTensorType::Q8_0,
                q8_0_bytes(&mut rng, KV_HEADS * HEAD_DIM, H, 0.002),
            ));
            tensors.push((
                format!("blk.{layer}.attn_v.weight"),
                vec![H as u64, (KV_HEADS * HEAD_DIM) as u64],
                GgufTensorType::Q8_0,
                q8_0_bytes(&mut rng, KV_HEADS * HEAD_DIM, H, 0.002),
            ));
            tensors.push((
                format!("blk.{layer}.attn_output.weight"),
                vec![(Q_HEADS * HEAD_DIM) as u64, H as u64],
                GgufTensorType::Q8_0,
                q8_0_bytes(&mut rng, H, Q_HEADS * HEAD_DIM, 0.001),
            ));
            tensors.push((
                format!("blk.{layer}.attn_q_norm.weight"),
                vec![HEAD_DIM as u64],
                GgufTensorType::F32,
                f32_bytes(&mut rng, HEAD_DIM, 0.05, 1.0),
            ));
            tensors.push((
                format!("blk.{layer}.attn_k_norm.weight"),
                vec![HEAD_DIM as u64],
                GgufTensorType::F32,
                f32_bytes(&mut rng, HEAD_DIM, 0.05, 1.0),
            ));
            tensors.push((
                format!("blk.{layer}.indexer.q_proj.weight"),
                vec![H as u64, (INDEXER_HEADS * INDEXER_DIM) as u64],
                GgufTensorType::BF16,
                bf16_bytes(&mut rng, INDEXER_HEADS * INDEXER_DIM * H, 0.02),
            ));
            tensors.push((
                format!("blk.{layer}.indexer.k_proj.weight"),
                vec![H as u64, INDEXER_DIM as u64],
                GgufTensorType::BF16,
                bf16_bytes(&mut rng, INDEXER_DIM * H, 0.02),
            ));
            tensors.push((
                format!("blk.{layer}.indexer.q_norm.weight"),
                vec![INDEXER_DIM as u64],
                GgufTensorType::F32,
                f32_bytes(&mut rng, INDEXER_DIM, 0.05, 1.0),
            ));
            tensors.push((
                format!("blk.{layer}.indexer.k_norm.weight"),
                vec![INDEXER_DIM as u64],
                GgufTensorType::F32,
                f32_bytes(&mut rng, INDEXER_DIM, 0.05, 1.0),
            ));
        }

        // Router with well-separated top-k logits so small BF16/INT8 differences don't tie-flip.
        let mut router = Vec::with_capacity(EXPERTS * H * 2);
        for e in 0..EXPERTS {
            for col in 0..H {
                let mut v = rng.f32(0.015);
                if col < 16 {
                    v += if (e + layer) % EXPERTS < TOP_K {
                        0.12
                    } else {
                        -0.12
                    };
                }
                router.extend_from_slice(&half::bf16::from_f32(v).to_bits().to_le_bytes());
            }
        }
        tensors.push((
            format!("blk.{layer}.ffn_gate_inp.weight"),
            vec![H as u64, EXPERTS as u64],
            GgufTensorType::BF16,
            router,
        ));
        tensors.push((
            format!("blk.{layer}.ffn_gate_exps.weight"),
            vec![H as u64, D_FF as u64, EXPERTS as u64],
            GgufTensorType::Q8_0,
            q8_0_bytes(&mut rng, EXPERTS * D_FF, H, 0.002),
        ));
        tensors.push((
            format!("blk.{layer}.ffn_up_exps.weight"),
            vec![H as u64, D_FF as u64, EXPERTS as u64],
            GgufTensorType::Q8_0,
            q8_0_bytes(&mut rng, EXPERTS * D_FF, H, 0.002),
        ));
        tensors.push((
            format!("blk.{layer}.ffn_down_exps.weight"),
            vec![D_FF as u64, H as u64, EXPERTS as u64],
            GgufTensorType::Q8_0,
            q8_0_bytes(&mut rng, EXPERTS * H, D_FF, 0.002),
        ));
        tensors.push((
            format!("blk.{layer}.ffn_gate_shexp.weight"),
            vec![H as u64, D_FF as u64],
            GgufTensorType::Q8_0,
            q8_0_bytes(&mut rng, D_FF, H, 0.002),
        ));
        tensors.push((
            format!("blk.{layer}.ffn_up_shexp.weight"),
            vec![H as u64, D_FF as u64],
            GgufTensorType::Q8_0,
            q8_0_bytes(&mut rng, D_FF, H, 0.002),
        ));
        tensors.push((
            format!("blk.{layer}.ffn_down_shexp.weight"),
            vec![D_FF as u64, H as u64],
            GgufTensorType::Q8_0,
            q8_0_bytes(&mut rng, H, D_FF, 0.002),
        ));
        tensors.push((
            format!("blk.{layer}.ffn_gate_inp_shexp.weight"),
            vec![H as u64],
            GgufTensorType::BF16,
            bf16_bytes(&mut rng, H, 0.02),
        ));
    }

    let metadata: Vec<(String, GgufMetaValue)> = vec![
        (
            "general.architecture".into(),
            GgufMetaValue::String("qwen4exp".into()),
        ),
        (
            "qwen4exp.embedding_length".into(),
            GgufMetaValue::Uint32(H as u32),
        ),
        (
            "qwen4exp.block_count".into(),
            GgufMetaValue::Uint32(num_layers as u32),
        ),
        (
            "qwen4exp.attention.head_count".into(),
            GgufMetaValue::Uint32(Q_HEADS as u32),
        ),
        (
            "qwen4exp.attention.head_count_kv".into(),
            GgufMetaValue::Uint32(KV_HEADS as u32),
        ),
        (
            "qwen4exp.attention.key_length".into(),
            GgufMetaValue::Uint32(HEAD_DIM as u32),
        ),
        (
            "qwen4exp.expert_count".into(),
            GgufMetaValue::Uint32(EXPERTS as u32),
        ),
        (
            "qwen4exp.expert_used_count".into(),
            GgufMetaValue::Uint32(TOP_K as u32),
        ),
        (
            "qwen4exp.expert_feed_forward_length".into(),
            GgufMetaValue::Uint32(D_FF as u32),
        ),
        (
            "qwen4exp.expert_shared_feed_forward_length".into(),
            GgufMetaValue::Uint32(D_FF as u32),
        ),
        (
            "qwen4exp.ssm.group_count".into(),
            GgufMetaValue::Uint32(HK as u32),
        ),
        (
            "qwen4exp.ssm.time_step_rank".into(),
            GgufMetaValue::Uint32(HV as u32),
        ),
        (
            "qwen4exp.ssm.state_size".into(),
            GgufMetaValue::Uint32(KD as u32),
        ),
        (
            "qwen4exp.ssm.inner_size".into(),
            GgufMetaValue::Uint32((HV * VD) as u32),
        ),
        ("qwen4exp.ssm.conv_kernel".into(), GgufMetaValue::Uint32(4)),
        (
            "qwen4exp.hyper_connection.count".into(),
            GgufMetaValue::Uint32(HC as u32),
        ),
        (
            "qwen4exp.hyper_connection.low_rank".into(),
            GgufMetaValue::Uint32(RANK as u32),
        ),
        ("qwen4exp.context_length".into(), GgufMetaValue::Uint32(512)),
        (
            "qwen4exp.full_attention_interval".into(),
            GgufMetaValue::Uint32(FULL_ATTN_INTERVAL as u32),
        ),
        (
            "qwen4exp.attention.indexer.head_count".into(),
            GgufMetaValue::Uint32(INDEXER_HEADS as u32),
        ),
        (
            "qwen4exp.attention.indexer.key_length".into(),
            GgufMetaValue::Uint32(INDEXER_DIM as u32),
        ),
        (
            "qwen4exp.attention.indexer.top_k".into(),
            GgufMetaValue::Uint32(64),
        ),
        (
            "qwen4exp.attention.compress_ratios".into(),
            GgufMetaValue::ArrayU32(
                (0..num_layers)
                    .map(|l| {
                        if (l + 1) % FULL_ATTN_INTERVAL == 0 {
                            RATIO as u32
                        } else {
                            0
                        }
                    })
                    .collect(),
            ),
        ),
        (
            "qwen4exp.attention.layer_norm_rms_epsilon".into(),
            GgufMetaValue::Float32(1e-6),
        ),
        (
            "qwen4exp.rope.dimension_count".into(),
            GgufMetaValue::Uint32(64),
        ),
        (
            "qwen4exp.rope.freq_base".into(),
            GgufMetaValue::Float32(1_000_000.0),
        ),
        ("qwen4exp.ple.conv_kernel".into(), GgufMetaValue::Uint32(4)),
        ("qwen4exp.ple.ngram_size".into(), GgufMetaValue::Uint32(3)),
        (
            "qwen4exp.ple.heads_per_ngram".into(),
            GgufMetaValue::Uint32(1),
        ),
        ("qwen4exp.ple.eos_token_id".into(), GgufMetaValue::Uint32(1)),
        (
            "qwen4exp.ple.layers".into(),
            GgufMetaValue::ArrayU32(vec![1, 5]),
        ),
        (
            "qwen4exp.ple.layer_multipliers".into(),
            GgufMetaValue::ArrayU64(vec![1, 7, 13]),
        ),
        (
            "qwen4exp.ple.head_vocab_sizes".into(),
            GgufMetaValue::ArrayU64(vec![16, 16]),
        ),
        (
            "qwen4exp.ple.head_offsets".into(),
            GgufMetaValue::ArrayU64(vec![0, 16]),
        ),
    ];

    let dir = TempDir::new("qwen4-single-pass-ckpt");
    let gguf_path = dir.path().join("single_pass_metal.gguf");
    let tensor_refs: Vec<(&str, &[u64], GgufTensorType, &[u8])> = tensors
        .iter()
        .map(|(n, d, t, b)| (n.as_str(), d.as_slice(), *t, b.as_slice()))
        .collect();
    let meta_refs: Vec<(&str, GgufMetaValue)> = metadata
        .iter()
        .map(|(k, v)| (k.as_str(), v.clone()))
        .collect();
    std::fs::write(&gguf_path, build_minimal_gguf(&meta_refs, &tensor_refs)).unwrap();
    (dir, gguf_path)
}

fn minimal_tokenizer() -> Arc<Qwen3Tokenizer> {
    static TOK: std::sync::OnceLock<Arc<Qwen3Tokenizer>> = std::sync::OnceLock::new();
    Arc::clone(TOK.get_or_init(|| {
        let dir = TempDir::new("qwen4-single-pass-tok");
        let tok_path = dir.path().join("tokenizer.json");
        std::fs::write(
            dir.path().join("tokenizer_config.json"),
            r#"{"chat_template":"a"}"#,
        )
        .unwrap();
        std::fs::write(
            &tok_path,
            r#"{"version":"1.0","truncation":null,"padding":null,"added_tokens":[],"normalizer":null,"pre_tokenizer":null,"post_processor":null,"decoder":null,"model":{"type":"WordLevel","vocab":{"a":0,"b":1,"<unk>":2},"unk_token":"<unk>"}}"#,
        )
        .unwrap();
        Arc::new(Qwen3Tokenizer::load_from_file_sync(tok_path.to_str().unwrap()).unwrap())
    }))
}

pub(crate) fn open_direct_metal_inner(gguf_path: &Path, window: usize) -> Inner {
    open_direct_metal_inner_with_kv(gguf_path, window, mlx_core::transformer::KvFormat::Bf16)
}

fn open_direct_metal_inner_with_kv(
    gguf_path: &Path,
    window: usize,
    kv_format: mlx_core::transformer::KvFormat,
) -> Inner {
    let store = weights::Store::open_fixture(gguf_path, None).unwrap();
    let mut config = gguf::config(&store).unwrap();
    config.kv_format = kv_format;
    let vision = media::Vision::metadata(&serde_json::Value::Null, &store, &config).unwrap();
    let mut decoder = decoder::Decoder::new(config.clone(), store).unwrap();
    decoder.weights.plan_fixture_store().unwrap();
    decoder.register_cache_limit();
    decoder.weights.select_residency(0).unwrap();
    decoder.weights.prepare_hot().unwrap();
    decoder.weights.start_direct_fill().unwrap();
    assert!(
        decoder.weights.plan.direct,
        "compact Metal fixture must activate direct GGUF residency"
    );
    let probe = MxArray::from_uint32(&[0], &[1]).unwrap();
    for layer in 0..decoder.config.num_hidden_layers {
        decoder
            .weights
            .device_expert_slots(layer, &probe)
            .unwrap()
            .expect("direct layer slots must be filled");
    }
    decoder.weights.start_direct_fill().unwrap();
    decoder.weights.publish_live();
    assert!(
        decoder
            .weights
            .direct_identity_ready(decoder.config.num_hidden_layers)
            && !decoder.weights.direct_fill_pending(),
        "compact Metal fixture must reach direct identity-ready state"
    );
    decoder.paged = Some(paged::create_fixture(&config).unwrap());
    decoder.prefill_window_pin = Some(window);
    decoder.residency_changed();

    Inner {
        decoder,
        tokenizer: minimal_tokenizer(),
        defaults: Default::default(),
        saved_history: SavedHistory::default(),
        rows: Default::default(),
        row_access_seq: 0,
        row_last_used: Default::default(),
        evicted_barrier_seqs: Vec::new(),
        in_chat_barrier: false,
        pending_turn_salt: std::cell::Cell::new(None),
        active_seq: None,
        mtp: Default::default(),
        has_mtp: false,
        vision,
        media_prefill: None,
        media_specs: std::collections::HashMap::new(),
        exclusive_draft_armed: false,
        _pool_guard: None,
        memory_plan: MemoryPlan::with_dynamic(memory::WORKING_BYTES),
        max_context: None,
        open_turns: Default::default(),
        active_scheduled_seqs: Default::default(),
        exclusive_turn: false,
        wired: None,
        prefix_states: prefix_state::States::new(OPEN.to_vec()),
        ssd_prefix_cells: Default::default(),
        ssd_kv_no_publish_seqs: Default::default(),
        prefill_runs: Default::default(),
        disk: None,
        telemetry: Arc::new(prefix_disk::Telemetry::default()),
        draft: None,
        ssd_kv_plan: None,
        ssd_kv_owner: None,
        paged_restore_pending: false,
        preserve_warm_paged_on_abort: false,
        preserve_warm_ssd_on_abort: None,
        turn_explicit_max_new_tokens: None,
        max_lanes: LANES,
    }
}

fn open_persistent_disk(inner: &mut Inner, cache_dir: &Path, tmp_dir: &Path, identity: &str) {
    let options = DiskTierOptions {
        temp_root: Some(tmp_dir.to_path_buf()),
        ..DiskTierOptions::from_load(
            Some(&(1u64 << 30).to_string()),
            true,
            Some(cache_dir.to_string_lossy().into_owned()),
        )
        .unwrap()
    };
    let deadline = Instant::now() + Duration::from_secs(10);
    loop {
        mlx_core::disk_tier::TEST_WRITER.with(|w| w.set(Some((8, 0))));
        inner.open_prefix_disk(&options, Some(identity), None);
        mlx_core::disk_tier::TEST_WRITER.with(|w| w.set(None));
        if inner.disk.as_ref().is_some_and(|d| d.tier().persistent) {
            if let Some(d) = inner.disk.as_mut() {
                d.minimum = 32;
            }
            return;
        }
        inner.disk = None;
        assert!(Instant::now() < deadline, "disk namespace lock stayed held");
        std::thread::sleep(Duration::from_millis(10));
    }
}

fn settle_disk(inner: &mut Inner) {
    inner.flush_disk(Instant::now() + Duration::from_secs(20));
    let mgr = Arc::clone(&inner.disk.as_ref().unwrap().tier().manager);
    assert!(mgr.drain(Duration::from_secs(20)));
}

fn run_turn(inner: &mut Inner, seq: u32, tokens: &[u32], reuse: bool) -> (usize, Vec<f32>) {
    inner.activate_paged_seq(seq).unwrap();
    let prefix = inner.prime_prefix_state(tokens, reuse, 32, &[], 0).unwrap();
    let cached = prefix.effective_cached_prefix_len();
    let logits = inner
        .paged_prefill(&tokens[cached..], &prefix, gpu())
        .unwrap();
    (cached, f32s(&logits))
}

pub(crate) fn finish_turn(inner: &mut Inner) {
    inner.finalize_paged_turn(true, 0);
    inner.save_paged_history(&[], &[], false, true).unwrap();
}

pub(crate) fn greedy_steps(inner: &mut Inner, first_logits: &[f32], steps: usize) -> Vec<u32> {
    let mut tokens = Vec::with_capacity(steps);
    let mut tok = argmax(first_logits);
    for _ in 0..steps {
        tokens.push(tok);
        let logits = f32s(&inner.decoder.step(tok).unwrap());
        tok = argmax(&logits);
    }
    tokens
}

#[test]
fn end_to_end_metal_single_pass_ckpt_ram_and_ssd_restart() {
    if !mlx_core::accelerator::host_has_metal()
        || !mlx_core::engine::persistence::compiled_forward_backend_available()
    {
        return;
    }
    let _host = memory::scoped_fixture_host();

    // Verify legacy small-head fixture (`bf16/paged`, hc=2, kd=8) stays gated OFF.
    {
        let legacy_dir = mlx_core_tests::fixture("qwen4-exp").join("bf16/paged");
        let raw: serde_json::Value =
            serde_json::from_slice(&std::fs::read(legacy_dir.join("config.json")).unwrap())
                .unwrap();
        let legacy_cfg = mlx_core::models::qwen4_exp::config::Config::parse(&raw).unwrap();
        let legacy_store = weights::Store::open_fixture(&legacy_dir, None).unwrap();
        let legacy_vision =
            media::Vision::metadata(&serde_json::Value::Null, &legacy_store, &legacy_cfg).unwrap();
        let mut legacy_dec = decoder::Decoder::new(legacy_cfg.clone(), legacy_store).unwrap();
        legacy_dec.paged = Some(paged::create_fixture(&legacy_cfg).unwrap());
        let legacy_inner = Inner {
            decoder: legacy_dec,
            tokenizer: minimal_tokenizer(),
            defaults: Default::default(),
            saved_history: SavedHistory::default(),
            rows: Default::default(),
            row_access_seq: 0,
            row_last_used: Default::default(),
            evicted_barrier_seqs: Vec::new(),
            in_chat_barrier: false,
            pending_turn_salt: std::cell::Cell::new(None),
            active_seq: None,
            mtp: Default::default(),
            has_mtp: false,
            vision: legacy_vision,
            media_prefill: None,
            media_specs: std::collections::HashMap::new(),
            exclusive_draft_armed: false,
            _pool_guard: None,
            memory_plan: MemoryPlan::with_dynamic(memory::WORKING_BYTES),
            max_context: None,
            open_turns: Default::default(),
            active_scheduled_seqs: Default::default(),
            exclusive_turn: false,
            wired: None,
            prefix_states: prefix_state::States::new(OPEN.to_vec()),
            ssd_prefix_cells: Default::default(),
            ssd_kv_no_publish_seqs: Default::default(),
            prefill_runs: Default::default(),
            disk: None,
            telemetry: Arc::new(prefix_disk::Telemetry::default()),
            draft: None,
            ssd_kv_plan: None,
            ssd_kv_owner: None,
            paged_restore_pending: false,
            preserve_warm_paged_on_abort: false,
            preserve_warm_ssd_on_abort: None,
            turn_explicit_max_new_tokens: None,
            max_lanes: LANES,
        };
        assert!(
            !legacy_inner.metal_single_pass_prefix_enabled(),
            "legacy small-head fixture must keep single-pass Metal ckpt disabled"
        );
    }

    let (_fixture_dir, gguf_path) = build_metal_single_pass_fixture();
    // Use FP32 recurrent prefix state to verify exact numeric parity of the checkpoint
    // kernels + restore path, and also verify default INT8 StateCodec below.
    let a = prompt_with_open(146, 140, 1); // replay = 140 - 140%32 = 128
    let mut b = a[..134].to_vec();
    b.extend(prompt_tokens(170 - 134, 9));
    b[164] = OPEN[0];
    b[165] = OPEN[1]; // replay = 160

    // Cold reference for Turn 1 (a) and Turn 2 (b) with reuse disabled.
    let (cold_a_logits, cold_b_logits, cold_b_tokens) = {
        let mut cold_a = open_direct_metal_inner(&gguf_path, 256);
        let (cached_a, logits_a) = run_turn(&mut cold_a, 1, &a, false);
        assert_eq!(cached_a, 0);

        let mut cold_b = open_direct_metal_inner(&gguf_path, 256);
        let (cached_b, logits_b) = run_turn(&mut cold_b, 1, &b, false);
        assert_eq!(cached_b, 0);
        let toks_b = greedy_steps(&mut cold_b, &logits_b, 4);
        (logits_a, logits_b, toks_b)
    };

    // 1. In-RAM single-pass Turn 1 + follow-up Turn 2 (with default INT8 StateCodec).
    let (ram_b_logits, ram_b_tokens) = {
        let mut inner = open_direct_metal_inner(&gguf_path, 256);
        assert!(
            inner.metal_single_pass_prefix_enabled(),
            "compact full-geometry Metal direct Inner must enable single-pass ckpt"
        );
        inner.decoder.pass_samples.clear();
        let (cached1, logits1) = run_turn(&mut inner, 1, &a, true);
        assert_eq!(cached1, 0);
        assert_eq!(
            inner.decoder.pass_samples.len(),
            1,
            "Turn 1 [0..146) must run in a single prefill pass"
        );
        assert_eq!(inner.decoder.pass_samples[0].0, 146);
        assert_eq!(inner.prefix_states.counters.published, 1);
        let depths: Vec<(usize, bool)> = inner
            .prefix_states
            .store
            .entries()
            .map(|e| (e.depth(), e.checkpoint()))
            .collect();
        assert_eq!(depths, vec![(128, false)]);
        let (rel1, max1) = rel_l2(&logits1, &cold_a_logits);
        assert!(rel1 < 1e-4, "Turn 1 logits diverged: rel={rel1} max={max1}");
        assert_eq!(argmax(&logits1), argmax(&cold_a_logits));
        finish_turn(&mut inner);

        // Turn 2: resumes at cached=128 in 1 pass [128..170) and publishes replay=160.
        inner.decoder.pass_samples.clear();
        let (cached2, logits2) = run_turn(&mut inner, 1, &b, true);
        assert_eq!(cached2, 128, "follow-up turn must resume at replay=128");
        assert_eq!(inner.prefix_states.counters.restored, 1);
        assert_eq!(
            inner.decoder.pass_samples.len(),
            1,
            "follow-up suffix [128..170) must run in a single pass"
        );
        assert_eq!(inner.decoder.pass_samples[0].0, 170 - 128);
        assert_eq!(inner.prefix_states.counters.published, 2);
        let toks2 = greedy_steps(&mut inner, &logits2, 4);
        assert_eq!(
            toks2, cold_b_tokens,
            "in-RAM resumed greedy tokens must match cold"
        );
        let (rel2, max2) = rel_l2(&logits2, &cold_b_logits);
        assert!(
            rel2 < 5e-2,
            "in-RAM resumed logits diverged from cold: rel={rel2} max={max2}"
        );
        (logits2, toks2)
    };

    // 2. FP32 recurrent prefix-state parity check (tighter tolerance without INT8 state quant).
    {
        let _fp32 = decoder::scoped_prefix_state_fp32(true);
        let mut inner = open_direct_metal_inner(&gguf_path, 256);
        assert_eq!(run_turn(&mut inner, 1, &a, true).0, 0);
        finish_turn(&mut inner);
        let (cached2, logits2) = run_turn(&mut inner, 1, &b, true);
        assert_eq!(cached2, 128);
        let (rel2, max2) = rel_l2(&logits2, &cold_b_logits);
        assert!(
            rel2 < 1e-2,
            "FP32 single-pass ckpt resume diverged from cold: rel={rel2} max={max2}"
        );
        assert_eq!(greedy_steps(&mut inner, &logits2, 4), cold_b_tokens);
    }

    // 3. SSD (`PrefixDisk`) persistence + full restart onto a fresh Inner.
    let cache_dir = TempDir::new("qwen4-single-pass-ssd-cache");
    let tmp_dir = TempDir::new("qwen4-single-pass-ssd-tmp");
    {
        let mut inner1 = open_direct_metal_inner(&gguf_path, 256);
        open_persistent_disk(&mut inner1, cache_dir.path(), tmp_dir.path(), "single-pass");
        inner1.decoder.pass_samples.clear();
        let (cached1, _) = run_turn(&mut inner1, 1, &a, true);
        assert_eq!(cached1, 0);
        assert_eq!(inner1.decoder.pass_samples.len(), 1);
        assert_eq!(inner1.prefix_states.counters.published, 1);
        finish_turn(&mut inner1);
        settle_disk(&mut inner1);
    }
    // Cold RAM, warm SSD on a fresh Inner.
    {
        let mut inner2 = open_direct_metal_inner(&gguf_path, 256);
        open_persistent_disk(&mut inner2, cache_dir.path(), tmp_dir.path(), "single-pass");
        inner2.decoder.pass_samples.clear();
        let (cached2, logits2) = run_turn(&mut inner2, 1, &b, true);
        assert_eq!(
            cached2, 128,
            "SSD-restarted Inner must resume at replay=128"
        );
        assert_eq!(inner2.prefix_states.counters.restored, 1);
        assert_eq!(inner2.decoder.pass_samples.len(), 1);
        assert_eq!(inner2.decoder.pass_samples[0].0, 170 - 128);
        let toks2 = greedy_steps(&mut inner2, &logits2, 4);
        assert_eq!(
            toks2, ram_b_tokens,
            "SSD resume greedy tokens must match RAM"
        );
        let (rel_ssd, max_ssd) = rel_l2(&logits2, &ram_b_logits);
        assert!(
            rel_ssd < 5e-3,
            "SSD resume logits diverged from RAM resume: rel={rel_ssd} max={max_ssd}"
        );
    }
}

/// Metal INT8 decode-prefix capture on the full-geometry fixture, which keeps
/// its PLE layer (hc_count=4). This exercises the Qwen4 PLE tape rebuild that
/// the real DFlash2 trace depends on, plus tree boundary capture and restore.
#[test]
fn metal_int8_decode_prefix_ple_tree_captures_and_restores() {
    use mlx_core::engine::hybrid_scheduler::ScheduledSoloTreeVerifyRequest;
    use mlx_core::engine::params::extract_chat_params;
    use mlx_core::engine::types::ChatConfig;
    use mlx_core::models::qwen3_5::config::Qwen3_5Config;
    use mlx_core::models::qwen3_5::dflash2::{
        DFLASH2_DRAFT_PROPOSALS, tiny_dflash2_model_with_block,
    };
    use mlx_core::models::qwen4_exp::decoder::DRAFT_VERIFY_ROWS;
    use rand::SeedableRng;

    if !mlx_core::accelerator::host_has_metal()
        || !mlx_core::engine::persistence::compiled_forward_backend_available()
    {
        return;
    }
    let _host = memory::scoped_fixture_host();
    let (_fixture_dir, gguf_path) = build_metal_single_pass_fixture();

    let mut inner =
        open_direct_metal_inner_with_kv(&gguf_path, 256, mlx_core::transformer::KvFormat::Int8);
    assert!(
        inner.decoder.metal_tree_capable(),
        "full-geometry PLE fixture must be Metal tree capable"
    );
    let cfg = inner.decoder.config.clone();
    let draft_target = Qwen3_5Config {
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
    let draft = tiny_dflash2_model_with_block(&draft_target, DFLASH2_DRAFT_PROPOSALS).unwrap();
    let full_depth = (DRAFT_VERIFY_ROWS - 1).min(draft.config.block_size.max(1));
    inner.set_draft(Some(Arc::new(draft))).unwrap();

    inner.scheduled_turn_opened(1);
    assert!(inner.begin_scheduled_speculation(1, 0).unwrap());
    let vocab = inner.decoder.config.vocab_size;
    let prompt: Vec<u32> = (0..31).map(|i| ((i * 7 + 2) % vocab) as u32).collect();
    let (_, logits) = run_turn(&mut inner, 1, &prompt, true);
    let anchor = argmax(&logits);
    let mut history = prompt.clone();
    history.push(anchor);
    let mut params = extract_chat_params(&ChatConfig {
        temperature: Some(0.0),
        enable_mtp: Some(true),
        mtp_depth: Some(full_depth as i32),
        mtp_adaptive_depth: Some(false),
        ..Default::default()
    });
    params.mtp_depth = full_depth;
    let mut rng = rand::rngs::StdRng::seed_from_u64(0x91E1_A11D);
    let _ = inner
        .try_verify_scheduled_solo_tree(ScheduledSoloTreeVerifyRequest {
            seq_id: 1,
            anchor,
            first_position: prompt.len() as u32,
            max_nodes: 8,
            max_depth: full_depth,
            token_history: &history,
            params: &params,
            suppressed_open_token: None,
            stop_tokens: &[],
            rng: &mut rng,
        })
        .unwrap()
        .expect("PLE Metal tree must admit");
    let tree_tokens = inner
        .open_solo_tree_tokens_for_test(1)
        .expect("PLE Metal solo tree is open");
    assert!(tree_tokens.len() >= 2);
    assert_eq!(tree_tokens[0], anchor);
    let keep_nodes = [0usize, 1usize];
    let emitted = [tree_tokens[0], tree_tokens[1]];
    inner
        .commit_scheduled_solo_verify_tree(1, &keep_nodes, true, &emitted)
        .unwrap();
    assert_eq!(inner.decoder.history.len(), 33);
    let cp = inner
        .prefix_states
        .store
        .entries()
        .find(|e| e.depth() == 32 && e.checkpoint());
    assert!(
        cp.is_some(),
        "PLE tree wave crossing depth 32 must publish a rolling checkpoint"
    );

    let probe = (anchor + 4) % vocab as u32;
    let _ = inner.decoder.step(probe).unwrap();
    inner.scheduled_turn_closed(1);
    inner.finalize_paged_turn(true, 0);

    let mut next_prompt = prompt.clone();
    next_prompt.extend_from_slice(&tree_tokens[..2]);
    next_prompt.push(probe);
    next_prompt.push((anchor + 9) % vocab as u32);
    inner.scheduled_turn_opened(2);
    inner.activate_paged_seq(2).unwrap();
    let next_prefix = inner
        .prime_prefix_state(&next_prompt, true, 32, &[], 0)
        .unwrap();
    assert_eq!(
        next_prefix.effective_cached_prefix_len(),
        32,
        "next turn must restore the tree-generated prefix"
    );
    let restored = f32s(
        &inner
            .paged_prefill(
                &next_prompt[32..],
                &next_prefix,
                Stream::default(DeviceType::Gpu),
            )
            .unwrap(),
    );

    let mut cold =
        open_direct_metal_inner_with_kv(&gguf_path, 256, mlx_core::transformer::KvFormat::Int8);
    let (cold_cached, cold_logits) = run_turn(&mut cold, 2, &next_prompt, true);
    assert_eq!(cold_cached, 0);
    assert_eq!(
        argmax(&restored),
        argmax(&cold_logits),
        "PLE tree decode-prefix argmax must match cold prefill"
    );
    let max_diff = restored
        .iter()
        .zip(cold_logits.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_diff < 5e-2,
        "PLE tree decode-prefix logits vs cold max_diff={max_diff}"
    );
}

#[test]
fn resumable_prefill_budgeted_yield_single_pass_ckpt_parity() {
    if !mlx_core::accelerator::host_has_metal()
        || !mlx_core::engine::persistence::compiled_forward_backend_available()
    {
        return;
    }
    let _host = memory::scoped_fixture_host();
    let (_fixture_dir, gguf_path) = build_metal_single_pass_fixture();

    let a = prompt_with_open(146, 140, 3); // replay = 128
    let mut b = a[..134].to_vec();
    b.extend(prompt_tokens(170 - 134, 11));
    b[164] = OPEN[0];
    b[165] = OPEN[1]; // replay = 160

    // Unbudgeted reference (Turn 1 -> finish -> Turn 2 + greedy steps).
    let (unbudgeted_a, unbudgeted_b, unbudgeted_b_toks) = {
        let mut ref_inner = open_direct_metal_inner(&gguf_path, 256);
        let (c1, l1) = run_turn(&mut ref_inner, 1, &a, true);
        assert_eq!(c1, 0);
        finish_turn(&mut ref_inner);
        let (c2, l2) = run_turn(&mut ref_inner, 1, &b, true);
        assert_eq!(c2, 128);
        let t2 = greedy_steps(&mut ref_inner, &l2, 4);
        (l1, l2, t2)
    };

    // Budgeted `ResumablePrefill` with tiny budget forcing a pause at layer 3 of 8,
    // plus an interleaved peer sequence (`seq = 2`) running prefill + decode while
    // `seq = 1` is paused with its partial `prefill_ckpt`.
    let mut inner = open_direct_metal_inner(&gguf_path, 256);
    assert!(inner.metal_single_pass_prefix_enabled());
    inner.scheduled_turn_opened(1);
    inner.activate_paged_seq(1).unwrap();
    let prefix1 = inner.prime_prefix_state(&a, true, 32, &[], 0).unwrap();
    assert_eq!(prefix1.effective_cached_prefix_len(), 0);

    let mut pauses = 0usize;
    let mut ran_peer = false;
    let logits1 = loop {
        inner.activate_paged_seq(1).unwrap();
        match inner
            .run_scheduled_prefill_pass(
                1,
                &a,
                &prefix1,
                0,
                a.len(),
                gpu(),
                pauses == 0,
                Some(0.0001),
            )
            .unwrap()
        {
            ScheduledPrefillPass::Paused => {
                pauses += 1;
                assert!(inner.prefill_runs.contains_key(&1));
                if !ran_peer {
                    ran_peer = true;
                    let peer_prompt = prompt_tokens(24, 19);
                    let (peer_cached, peer_logits) = run_turn(&mut inner, 2, &peer_prompt, false);
                    assert_eq!(peer_cached, 0);
                    let peer_tok = argmax(&peer_logits);
                    let _ = inner.decoder.step(peer_tok).unwrap();
                    finish_turn(&mut inner);
                }
            }
            ScheduledPrefillPass::Done(Some(logits)) => break f32s(&logits),
            ScheduledPrefillPass::Done(None) => panic!("final resumable pass must return logits"),
        }
    };
    assert!(
        pauses >= 1,
        "tiny budget must force at least one layer-boundary pause on 8-layer fixture"
    );
    assert!(
        ran_peer,
        "peer sequence must interleave while seq 1 is paused"
    );
    assert_eq!(inner.prefix_states.counters.published, 1);
    let depths: Vec<(usize, bool)> = inner
        .prefix_states
        .store
        .entries()
        .map(|e| (e.depth(), e.checkpoint()))
        .collect();
    assert_eq!(depths, vec![(128, false)]);

    let (rel1, max1) = rel_l2(&logits1, &unbudgeted_a);
    assert!(
        rel1 < 1e-3,
        "budgeted Turn 1 logits diverged from unbudgeted: rel={rel1} max={max1}"
    );
    assert_eq!(argmax(&logits1), argmax(&unbudgeted_a));
    inner.scheduled_turn_closed(1);
    finish_turn(&mut inner);

    // Follow-up Turn 2 resumes cleanly from the replay=128 state published by the paused pass.
    let (cached2, logits2) = run_turn(&mut inner, 1, &b, true);
    assert_eq!(
        cached2, 128,
        "follow-up after budgeted resumable pass must resume at replay=128"
    );
    let toks2 = greedy_steps(&mut inner, &logits2, 4);
    assert_eq!(toks2, unbudgeted_b_toks);
    let (rel2, max2) = rel_l2(&logits2, &unbudgeted_b);
    assert!(
        rel2 < 1e-3,
        "follow-up after budgeted resumable pass diverged: rel={rel2} max={max2}"
    );
}

// ============================================================================
// 5. Multimodal Pass-Invariant Media Prefix Keys + Single-Pass Media Ckpt
// ============================================================================

fn build_mmproj_gguf_for_dim(projection_dim: u32) -> Vec<u8> {
    let h = 16usize;
    let inter = 32usize;
    let out_dim = projection_dim as usize;
    let merge_in = h * 4;

    let meta: Vec<(&str, GgufMetaValue)> = vec![
        ("general.architecture", GgufMetaValue::String("clip".into())),
        ("clip.has_vision_encoder", GgufMetaValue::Bool(true)),
        (
            "clip.projector_type",
            GgufMetaValue::String("qwen3vl_merger".into()),
        ),
        (
            "clip.vision.embedding_length",
            GgufMetaValue::Uint32(h as u32),
        ),
        (
            "clip.vision.feed_forward_length",
            GgufMetaValue::Uint32(inter as u32),
        ),
        ("clip.vision.attention.head_count", GgufMetaValue::Uint32(2)),
        ("clip.vision.block_count", GgufMetaValue::Uint32(1)),
        ("clip.vision.patch_size", GgufMetaValue::Uint32(16)),
        ("clip.vision.spatial_merge_size", GgufMetaValue::Uint32(2)),
        ("clip.vision.image_size", GgufMetaValue::Uint32(64)),
        (
            "clip.vision.projection_dim",
            GgufMetaValue::Uint32(projection_dim),
        ),
        (
            "clip.vision.is_deepstack_layers",
            GgufMetaValue::ArrayBool(vec![false]),
        ),
    ];
    let f32_fill = |len: usize, val: f32| -> Vec<u8> {
        (0..len)
            .flat_map(|i| (val + (i % 7) as f32 * 0.001).to_le_bytes())
            .collect()
    };
    let bf16_fill = |len: usize, val: f32| -> Vec<u8> {
        (0..len)
            .flat_map(|i| {
                half::bf16::from_f32(val + (i % 5) as f32 * 0.001)
                    .to_bits()
                    .to_le_bytes()
            })
            .collect()
    };
    let ones_f32 =
        |len: usize| -> Vec<u8> { (0..len).flat_map(|_| 1.0f32.to_le_bytes()).collect() };

    let owned: Vec<(String, Vec<u64>, GgufTensorType, Vec<u8>)> = vec![
        (
            "v.patch_embd.weight".into(),
            vec![16, 16, 3, h as u64],
            GgufTensorType::F32,
            f32_fill(h * 3 * 16 * 16, 0.01),
        ),
        (
            "v.patch_embd.weight.1".into(),
            vec![16, 16, 3, h as u64],
            GgufTensorType::F32,
            f32_fill(h * 3 * 16 * 16, 0.02),
        ),
        (
            "v.patch_embd.bias".into(),
            vec![h as u64],
            GgufTensorType::F32,
            f32_fill(h, 0.0),
        ),
        (
            "v.position_embd.weight".into(),
            vec![h as u64, 16],
            GgufTensorType::F32,
            f32_fill(16 * h, 0.005),
        ),
        (
            "v.blk.0.ln1.weight".into(),
            vec![h as u64],
            GgufTensorType::F32,
            ones_f32(h),
        ),
        (
            "v.blk.0.ln1.bias".into(),
            vec![h as u64],
            GgufTensorType::F32,
            f32_fill(h, 0.0),
        ),
        (
            "v.blk.0.ln2.weight".into(),
            vec![h as u64],
            GgufTensorType::F32,
            ones_f32(h),
        ),
        (
            "v.blk.0.ln2.bias".into(),
            vec![h as u64],
            GgufTensorType::F32,
            f32_fill(h, 0.0),
        ),
        (
            "v.blk.0.attn_qkv.weight".into(),
            vec![h as u64, (3 * h) as u64],
            GgufTensorType::BF16,
            bf16_fill(3 * h * h, 0.02),
        ),
        (
            "v.blk.0.attn_qkv.bias".into(),
            vec![(3 * h) as u64],
            GgufTensorType::F32,
            f32_fill(3 * h, 0.0),
        ),
        (
            "v.blk.0.attn_out.weight".into(),
            vec![h as u64, h as u64],
            GgufTensorType::BF16,
            bf16_fill(h * h, 0.02),
        ),
        (
            "v.blk.0.attn_out.bias".into(),
            vec![h as u64],
            GgufTensorType::F32,
            f32_fill(h, 0.0),
        ),
        (
            "v.blk.0.ffn_up.weight".into(),
            vec![h as u64, inter as u64],
            GgufTensorType::BF16,
            bf16_fill(inter * h, 0.02),
        ),
        (
            "v.blk.0.ffn_up.bias".into(),
            vec![inter as u64],
            GgufTensorType::F32,
            f32_fill(inter, 0.0),
        ),
        (
            "v.blk.0.ffn_down.weight".into(),
            vec![inter as u64, h as u64],
            GgufTensorType::BF16,
            bf16_fill(h * inter, 0.02),
        ),
        (
            "v.blk.0.ffn_down.bias".into(),
            vec![h as u64],
            GgufTensorType::F32,
            f32_fill(h, 0.0),
        ),
        (
            "v.post_ln.weight".into(),
            vec![h as u64],
            GgufTensorType::F32,
            ones_f32(h),
        ),
        (
            "v.post_ln.bias".into(),
            vec![h as u64],
            GgufTensorType::F32,
            f32_fill(h, 0.0),
        ),
        (
            "mm.0.weight".into(),
            vec![merge_in as u64, merge_in as u64],
            GgufTensorType::BF16,
            bf16_fill(merge_in * merge_in, 0.01),
        ),
        (
            "mm.0.bias".into(),
            vec![merge_in as u64],
            GgufTensorType::F32,
            f32_fill(merge_in, 0.0),
        ),
        (
            "mm.2.weight".into(),
            vec![merge_in as u64, out_dim as u64],
            GgufTensorType::BF16,
            bf16_fill(out_dim * merge_in, 0.01),
        ),
        (
            "mm.2.bias".into(),
            vec![out_dim as u64],
            GgufTensorType::F32,
            f32_fill(out_dim, 0.0),
        ),
    ];
    let descriptors: Vec<(&str, &[u64], GgufTensorType, &[u8])> = owned
        .iter()
        .map(|(n, d, ty, data)| (n.as_str(), d.as_slice(), *ty, data.as_slice()))
        .collect();
    build_minimal_gguf(&meta, &descriptors)
}

pub(crate) fn encode_solid_png(width: u32, height: u32, rgb: [u8; 3]) -> Vec<u8> {
    let img = image::RgbImage::from_pixel(width, height, image::Rgb(rgb));
    let mut out = Vec::new();
    img.write_to(&mut std::io::Cursor::new(&mut out), image::ImageFormat::Png)
        .unwrap();
    out
}

/// Compact 8-layer full-geometry Metal direct multimodal GGUF + sibling
/// `mmproj-BF16.gguf` (`H = 256`, `vocab = 248_064`, `context_length = 1024`,
/// M-RoPE `dimension_sections = [11, 11, 10, 0]`).
pub(crate) fn build_metal_single_pass_mm_fixture() -> (TempDir, PathBuf) {
    let (_base_dir, base_gguf) = build_metal_single_pass_fixture();
    let parsed = mlx_core::utils::gguf::parse_gguf(&base_gguf).unwrap();
    let raw_file = std::fs::read(&base_gguf).unwrap();
    let target_vocab = 248_064usize;

    let mut metadata: Vec<(String, GgufMetaValue)> = parsed
        .metadata
        .iter()
        .map(|(k, v)| {
            if k == "qwen4exp.context_length" {
                (k.clone(), GgufMetaValue::Uint32(1024))
            } else if k == "qwen4exp.ple.layer_multipliers" {
                (
                    k.clone(),
                    GgufMetaValue::ArrayU64(vec![
                        23_703_573_157_769,
                        20_109_073_645_365,
                        8_052_911_324_071,
                    ]),
                )
            } else {
                (k.clone(), v.clone())
            }
        })
        .collect();
    metadata.push((
        "qwen4exp.rope.dimension_sections".into(),
        GgufMetaValue::ArrayI32(vec![11, 11, 10, 0]),
    ));

    let mut owned_tensors: Vec<(String, Vec<u64>, GgufTensorType, Vec<u8>)> = Vec::new();
    for t in &parsed.tensors {
        let start = (parsed.data_offset + t.offset) as usize;
        let len = t.data_size().unwrap() as usize;
        let slice = &raw_file[start..start + len];
        if t.name == "token_embd.weight" || t.name == "output.weight" {
            let width = t.dims[0] as usize;
            let row_bytes = width * t.tensor_type.type_size();
            let mut expanded = vec![0u8; target_vocab * row_bytes];
            expanded[..slice.len()].copy_from_slice(slice);
            owned_tensors.push((
                t.name.clone(),
                vec![t.dims[0], target_vocab as u64],
                t.tensor_type,
                expanded,
            ));
        } else {
            owned_tensors.push((
                t.name.clone(),
                t.dims.clone(),
                t.tensor_type,
                slice.to_vec(),
            ));
        }
    }
    let meta_refs: Vec<(&str, GgufMetaValue)> = metadata
        .iter()
        .map(|(k, v)| (k.as_str(), v.clone()))
        .collect();
    let tensor_refs: Vec<(&str, &[u64], GgufTensorType, &[u8])> = owned_tensors
        .iter()
        .map(|(n, d, ty, data)| (n.as_str(), d.as_slice(), *ty, data.as_slice()))
        .collect();

    let dir = TempDir::new("qwen4-single-pass-mm");
    let gguf_path = dir.path().join("single_pass_metal_mm.gguf");
    std::fs::write(&gguf_path, build_minimal_gguf(&meta_refs, &tensor_refs)).unwrap();
    let mmproj_path = dir.path().join("mmproj-BF16.gguf");
    std::fs::write(&mmproj_path, build_mmproj_gguf_for_dim(256)).unwrap();
    (dir, gguf_path)
}

pub(crate) fn open_direct_metal_mm_inner(gguf_path: &Path, window: usize) -> Inner {
    let mut store = weights::Store::open_fixture(gguf_path, None).unwrap();
    let mut config = gguf::config(&store).unwrap();
    let raw = mlx_core::models::qwen4_exp::load_plan::attach_auxiliary(
        &mut store,
        &mut config,
        gguf_path,
        None,
    )
    .unwrap();
    let vision = media::Vision::metadata(&raw, &store, &config).unwrap();
    assert!(vision.available(), "multimodal fixture must attach mmproj");

    let mut decoder = decoder::Decoder::new(config.clone(), store).unwrap();
    decoder.weights.plan_fixture_store().unwrap();
    decoder.register_cache_limit();
    decoder.weights.select_residency(0).unwrap();
    decoder.weights.prepare_hot().unwrap();
    decoder.weights.start_direct_fill().unwrap();
    assert!(decoder.weights.plan.direct);
    let probe = MxArray::from_uint32(&[0], &[1]).unwrap();
    for layer in 0..decoder.config.num_hidden_layers {
        decoder
            .weights
            .device_expert_slots(layer, &probe)
            .unwrap()
            .expect("direct layer slots must be filled");
    }
    decoder.weights.start_direct_fill().unwrap();
    decoder.weights.publish_live();
    assert!(
        decoder
            .weights
            .direct_identity_ready(decoder.config.num_hidden_layers)
            && !decoder.weights.direct_fill_pending()
    );
    decoder.paged = Some(paged::create_fixture(&config).unwrap());
    decoder.prefill_window_pin = Some(window);
    decoder.residency_changed();

    let inner = Inner {
        decoder,
        tokenizer: minimal_tokenizer(),
        defaults: Default::default(),
        saved_history: SavedHistory::default(),
        rows: Default::default(),
        row_access_seq: 0,
        row_last_used: Default::default(),
        evicted_barrier_seqs: Vec::new(),
        in_chat_barrier: false,
        pending_turn_salt: std::cell::Cell::new(None),
        active_seq: None,
        mtp: Default::default(),
        has_mtp: false,
        vision,
        media_prefill: None,
        media_specs: std::collections::HashMap::new(),
        exclusive_draft_armed: false,
        _pool_guard: None,
        memory_plan: MemoryPlan::with_dynamic(memory::WORKING_BYTES),
        max_context: None,
        open_turns: Default::default(),
        active_scheduled_seqs: Default::default(),
        exclusive_turn: false,
        wired: None,
        prefix_states: prefix_state::States::new(OPEN.to_vec()),
        ssd_prefix_cells: Default::default(),
        ssd_kv_no_publish_seqs: Default::default(),
        prefill_runs: Default::default(),
        disk: None,
        telemetry: Arc::new(prefix_disk::Telemetry::default()),
        draft: None,
        ssd_kv_plan: None,
        ssd_kv_owner: None,
        paged_restore_pending: false,
        preserve_warm_paged_on_abort: false,
        preserve_warm_ssd_on_abort: None,
        turn_explicit_max_new_tokens: None,
        max_lanes: LANES,
    };
    assert!(
        inner.metal_single_pass_prefix_enabled(),
        "multimodal full-geometry Metal direct Inner must enable single-pass prefix checkpointing"
    );
    inner
}

/// Prepare and execute an exclusive media prefill (`media_prefill = Some(...)`),
/// mirroring `Inner::run_media_owned`'s exact prefill sequence and returning
/// `(cached_tokens, expanded_tokens, prefill_logits)`.
pub(crate) fn run_media_prefill(
    inner: &mut Inner,
    seq: u32,
    unexpanded_tokens: &[u32],
    images: &[Vec<u8>],
    reuse: bool,
) -> (usize, Vec<u32>, Vec<f32>) {
    use mlx_core::vision::qwen::prompt::{
        IMAGE_TOKEN_ID, get_rope_index, inject_image_placeholders,
    };

    inner.activate_paged_seq(seq).unwrap();
    let processor = media::image_processor();
    let refs: Vec<&[u8]> = images.iter().map(Vec::as_slice).collect();
    let (grids_thw, counts) = processor.plan_grids_and_token_counts(&refs, 2).unwrap();
    let tokens = inject_image_placeholders(unexpanded_tokens, &counts).unwrap();
    let digests = mlx_core::engine::cache::compute_image_cache_keys(images).1;
    let mut image_runs = Vec::new();
    let mut pos = 0usize;
    for &count in &counts {
        while tokens[pos] != IMAGE_TOKEN_ID as u32 {
            pos += 1;
        }
        image_runs.push((pos, pos + count));
        pos += count;
    }
    let last_image_end = image_runs.last().map_or(0, |&(_, end)| end);
    let image_token_positions = mlx_core::engine::cache::map_expanded_image_token_positions(
        &tokens,
        IMAGE_TOKEN_ID as u32,
        &counts,
        &digests,
    )
    .unwrap();
    let grid_flat: Vec<i32> = grids_thw.iter().flat_map(|g| g.iter().copied()).collect();
    let grid_arr = MxArray::from_int32(&grid_flat, &[grids_thw.len() as i64, 3]).unwrap();
    let ids = MxArray::from_uint32(&tokens, &[1, tokens.len() as i64]).unwrap();
    let (positions_arr, delta) = get_rope_index(&ids, Some(&grid_arr), 2, IMAGE_TOKEN_ID).unwrap();
    let positions_flat = positions_arr.to_int32().unwrap();
    let positions: Vec<[i64; 3]> = (0..tokens.len())
        .map(|i| {
            [
                positions_flat[i] as i64,
                positions_flat[tokens.len() + i] as i64,
                positions_flat[2 * tokens.len() + i] as i64,
            ]
        })
        .collect();
    inner.media_prefill = Some(media::Prepared {
        raw_images: images.to_vec(),
        decoded_images: Vec::new(),
        grids_thw,
        counts,
        encoded_features: None,
        positions,
        delta,
        digests,
        image_runs,
        image_token_positions,
        last_image_end,
        cache_salt: 0,
    });
    let prefix = inner
        .prime_prefix_state(&tokens, reuse, 32, &[], 0)
        .unwrap();
    let cached = prefix.effective_cached_prefix_len();
    let logits = inner
        .paged_prefill(&tokens[cached..], &prefix, gpu())
        .unwrap();
    inner.media_prefill = None;
    (cached, tokens, f32s(&logits))
}

/// Drive the scheduled cached-media path (`plan_cached_media_prefix` ->
/// `prepare_cached_media_prefix` -> `scheduler_prefill_ends` ->
/// `run_scheduled_prefill_pass`), returning `(cached, slice_ends, pauses, expanded_tokens, logits)`.
fn run_scheduled_cached_media_prefill(
    inner: &mut Inner,
    seq: u32,
    unexpanded_tokens: &[u32],
    images: &[Vec<u8>],
    budget_ms: Option<f64>,
) -> (usize, Vec<u32>, usize, Vec<u32>, Vec<f32>) {
    use mlx_core::engine::hybrid_scheduler::{CachedMediaPrefixOutcome, ScheduledPrefixAdmission};

    let (expanded_tokens, spec) =
        media::plan_cached_media_prefix(unexpanded_tokens, images).unwrap();
    inner.media_specs.insert(seq, spec);
    inner.scheduled_turn_opened(seq);
    let prefix = match inner
        .prepare_cached_media_prefix(seq, &expanded_tokens, &[], true, 0, 32, false)
        .unwrap()
    {
        CachedMediaPrefixOutcome::Admission(ScheduledPrefixAdmission::Ready(p)) => p,
        _ => panic!("scheduled cached-media turn must admit cleanly from RAM"),
    };
    let cached = prefix.effective_cached_prefix_len();
    let ends = inner
        .scheduler_prefill_ends(seq, expanded_tokens.len() as u32, cached as u32)
        .expect("scheduled cached-media turn must expose prefill ends");
    let mut start = cached;
    let mut pauses = 0usize;
    let mut final_logits = None;
    for (idx, &end_u32) in ends.iter().enumerate() {
        let end = end_u32 as usize;
        let mut first = idx == 0;
        loop {
            inner.activate_paged_seq(seq).unwrap();
            match inner
                .run_scheduled_prefill_pass(
                    seq,
                    &expanded_tokens,
                    &prefix,
                    start,
                    end,
                    gpu(),
                    first,
                    budget_ms,
                )
                .unwrap()
            {
                ScheduledPrefillPass::Paused => {
                    pauses += 1;
                    first = false;
                }
                ScheduledPrefillPass::Done(logits) => {
                    if let Some(l) = logits {
                        final_logits = Some(f32s(&l));
                    }
                    break;
                }
            }
        }
        start = end;
    }
    inner.scheduled_turn_closed(seq);
    (
        cached,
        ends,
        pauses,
        expanded_tokens,
        final_logits.expect("final scheduled slice must return logits"),
    )
}

#[test]
fn first_image_turn_shares_pure_text_prefix_ram_and_ssd() {
    use mlx_core::vision::qwen::prompt::IMAGE_TOKEN_ID;

    if !mlx_core::accelerator::host_has_metal()
        || !mlx_core::engine::persistence::compiled_forward_backend_available()
    {
        return;
    }
    let _host = memory::scoped_fixture_host();
    let (_fixture_dir, gguf_path) = build_metal_single_pass_mm_fixture();
    let img = encode_solid_png(32, 32, [40, 120, 210]);

    // Turn 1: pure text [0..146) with OPEN at 140 -> replay = 128.
    let t1 = prompt_with_open(146, 140, 1);

    // Turn 2: first image turn sharing t1[..134], then image placeholder at 140
    // (expands to 64 visual tokens: 140..204), then text + OPEN at 230 -> replay = 224.
    let mut t2_raw = t1[..134].to_vec();
    t2_raw.extend(prompt_tokens(6, 5)); // len 140
    t2_raw.push(IMAGE_TOKEN_ID as u32); // expands to 64 tokens -> 140..204
    t2_raw.extend(prompt_tokens(26, 7)); // expanded len 230
    t2_raw.extend_from_slice(&OPEN); // expanded 230..232 -> replay = 224
    t2_raw.extend(prompt_tokens(4, 11)); // expanded len 236

    // Cold media reference (reuse = false).
    let (expanded_t2, cold_t2_logits, cold_t2_tokens) = {
        let mut cold = open_direct_metal_mm_inner(&gguf_path, 256);
        let (cached, expanded, logits) =
            run_media_prefill(&mut cold, 1, &t2_raw, std::slice::from_ref(&img), false);
        assert_eq!(cached, 0);
        let toks = greedy_steps(&mut cold, &logits, 4);
        (expanded, logits, toks)
    };
    assert_eq!(expanded_t2.len(), 236);

    // 1. In-RAM: Turn 1 (pure text) -> Turn 2 (first image turn) reuses cached=128
    //    with zero re-prefill of [0..128) and zero prefixDroppedKv.
    {
        let _fp32 = decoder::scoped_prefix_state_fp32(true);
        let mut inner = open_direct_metal_mm_inner(&gguf_path, 256);
        let (cached1, _) = run_turn(&mut inner, 1, &t1, true);
        assert_eq!(cached1, 0);
        assert_eq!(inner.prefix_states.counters.published, 1);
        finish_turn(&mut inner);

        inner.decoder.pass_samples.clear();
        let (cached2, _, logits2) =
            run_media_prefill(&mut inner, 1, &t2_raw, std::slice::from_ref(&img), true);
        assert_eq!(
            cached2, 128,
            "first image turn must reuse Turn 1's pure-text prefix at replay=128"
        );
        assert_eq!(
            inner.prefix_states.counters.dropped_kv, 0,
            "first image turn must incur zero prefixDroppedKv"
        );
        assert_eq!(inner.prefix_states.counters.restored, 1);
        let prefilled_rows: usize = inner.decoder.pass_samples.iter().map(|&(n, _)| n).sum();
        assert_eq!(
            prefilled_rows,
            expanded_t2.len() - 128,
            "pre-image text [0..128) must not be re-prefilled"
        );
        let (rel, max_abs) = rel_l2(&logits2, &cold_t2_logits);
        assert!(
            rel < 1e-2,
            "first image turn reusing pure-text prefix diverged from cold: rel={rel} max={max_abs}"
        );
        assert_eq!(argmax(&logits2), argmax(&cold_t2_logits));
        assert_eq!(
            greedy_steps(&mut inner, &logits2, 4),
            cold_t2_tokens,
            "greedy decode after pure-text prefix share must match cold media"
        );
    }

    // 2. SSD restart: Turn 1 (pure text) persisted to PrefixDisk -> fresh Inner
    //    resumes Turn 2 (first image turn) from the pure-text SSD cell at depth=128.
    let cache_dir = TempDir::new("qwen4-mm-preimage-ssd-cache");
    let tmp_dir = TempDir::new("qwen4-mm-preimage-ssd-tmp");
    {
        let mut inner1 = open_direct_metal_mm_inner(&gguf_path, 256);
        open_persistent_disk(&mut inner1, cache_dir.path(), tmp_dir.path(), "mm-preimage");
        let (cached1, _) = run_turn(&mut inner1, 1, &t1, true);
        assert_eq!(cached1, 0);
        finish_turn(&mut inner1);
        settle_disk(&mut inner1);
    }
    {
        let mut inner2 = open_direct_metal_mm_inner(&gguf_path, 256);
        open_persistent_disk(&mut inner2, cache_dir.path(), tmp_dir.path(), "mm-preimage");
        inner2.decoder.pass_samples.clear();
        let (cached2, _, logits2) = run_media_prefill(&mut inner2, 1, &t2_raw, &[img], true);
        assert_eq!(
            cached2, 128,
            "first image turn must resume pure-text prefix from SSD at depth=128"
        );
        assert_eq!(inner2.prefix_states.counters.dropped_kv, 0);
        assert!(
            inner2
                .telemetry
                .disk_restored
                .load(std::sync::atomic::Ordering::Relaxed)
                >= 1
        );
        let prefilled_rows: usize = inner2.decoder.pass_samples.iter().map(|&(n, _)| n).sum();
        assert_eq!(prefilled_rows, expanded_t2.len() - 128);
        let (rel, max_abs) = rel_l2(&logits2, &cold_t2_logits);
        assert!(
            rel < 5e-2,
            "SSD pure-text resume on first image turn diverged: rel={rel} max={max_abs}"
        );
        assert_eq!(argmax(&logits2), argmax(&cold_t2_logits));
        assert_eq!(greedy_steps(&mut inner2, &logits2, 4), cold_t2_tokens);
    }
}

#[test]
fn cached_media_followup_single_pass_ckpt_and_restore() {
    use mlx_core::vision::qwen::prompt::IMAGE_TOKEN_ID;

    if !mlx_core::accelerator::host_has_metal()
        || !mlx_core::engine::persistence::compiled_forward_backend_available()
    {
        return;
    }
    let _host = memory::scoped_fixture_host();
    let (_fixture_dir, gguf_path) = build_metal_single_pass_mm_fixture();
    let img = encode_solid_png(32, 32, [190, 60, 90]);

    // Turn 1: image at 40..104 (64 visual tokens), OPEN at 134 -> replay = 128, expanded len = 140.
    let mut t1_raw = prompt_tokens(40, 2);
    t1_raw.push(IMAGE_TOKEN_ID as u32); // expands to 64 -> 40..104
    t1_raw.extend(prompt_tokens(30, 3)); // expanded len 134
    t1_raw.extend_from_slice(&OPEN); // expanded 134..136 -> replay = 128
    t1_raw.extend(prompt_tokens(4, 4)); // expanded len 140

    // Turn 2: extends Turn 1 past 128 with pure text -> OPEN at 196 (replay = 192), expanded len = 204.
    let mut t2_raw = t1_raw[..t1_raw.len() - 6].to_vec(); // up to expanded 134
    t2_raw.extend(prompt_tokens(62, 7)); // expanded len 196
    t2_raw.extend_from_slice(&OPEN); // expanded 196..198 -> replay = 192
    t2_raw.extend(prompt_tokens(6, 8)); // expanded len 204

    // Turn 3: extends Turn 2 past 192 with pure text -> OPEN at 228 (replay = 224), expanded len = 236.
    let mut t3_raw = t2_raw[..t2_raw.len() - 8].to_vec(); // up to expanded 196
    t3_raw.extend(prompt_tokens(32, 13)); // expanded len 228
    t3_raw.extend_from_slice(&OPEN); // expanded 228..230 -> replay = 224
    t3_raw.extend(prompt_tokens(6, 14)); // expanded len 236

    // Cold references for Turn 2 and Turn 3.
    let (expanded_t2, cold_t2_logits, expanded_t3, cold_t3_logits, cold_t3_tokens) = {
        let mut cold2 = open_direct_metal_mm_inner(&gguf_path, 256);
        let (_, exp2, logits2) =
            run_media_prefill(&mut cold2, 1, &t2_raw, std::slice::from_ref(&img), false);
        let mut cold3 = open_direct_metal_mm_inner(&gguf_path, 256);
        let (_, exp3, logits3) =
            run_media_prefill(&mut cold3, 1, &t3_raw, std::slice::from_ref(&img), false);
        let toks3 = greedy_steps(&mut cold3, &logits3, 4);
        (exp2, logits2, exp3, logits3, toks3)
    };
    assert_eq!(expanded_t2.len(), 204);
    assert_eq!(expanded_t3.len(), 236);

    // 1. Exclusive cached-media Turn 2 (1 single pass) -> Turn 3 restores single-pass ckpt at 192.
    {
        let _fp32 = decoder::scoped_prefix_state_fp32(true);
        let mut inner = open_direct_metal_mm_inner(&gguf_path, 256);
        let (cached1, _, _) =
            run_media_prefill(&mut inner, 1, &t1_raw, std::slice::from_ref(&img), true);
        assert_eq!(cached1, 0);
        assert_eq!(inner.vision.encoder_forward_calls(), 1);
        let want_delta = inner.decoder.rope_delta;
        let want_digests = inner.decoder.media_digests.clone();
        let want_media_len = inner.decoder.media_prompt_len;
        assert_eq!(want_media_len, 104);
        finish_turn(&mut inner);

        // Turn 2: cached=128 >= last_image_end=104 -> MUST run in 1 single pass [128..204)
        // and publish interior media checkpoint at replay=192 with 0 new ViT calls.
        inner.decoder.pass_samples.clear();
        let (cached2, _, logits2) =
            run_media_prefill(&mut inner, 1, &t2_raw, std::slice::from_ref(&img), true);
        assert_eq!(cached2, 128);
        assert_eq!(inner.vision.encoder_forward_calls(), 1);
        assert_eq!(
            inner.decoder.pass_samples.len(),
            1,
            "cached-media Turn 2 must execute in 1 single prefill pass"
        );
        assert_eq!(inner.decoder.pass_samples[0].0, expanded_t2.len() - 128);
        let entry_192 = inner
            .prefix_states
            .store
            .entries()
            .find(|e| e.depth() == 192)
            .expect("single-pass cached-media Turn 2 must publish media replay cell at 192");
        let cell_192 = entry_192.ram().expect("RAM cell at 192");
        assert!(cell_192.is_media());
        assert_eq!(cell_192.rope_delta, want_delta);
        assert_eq!(cell_192.media_digests, want_digests);
        assert_eq!(cell_192.media_prompt_len, want_media_len);
        assert!(!cell_192.media_splits_image);
        assert!(prefix_state::is_media_extra_keys(entry_192.extra_keys()));
        let (rel2, max2) = rel_l2(&logits2, &cold_t2_logits);
        assert!(
            rel2 < 1e-2,
            "single-pass media Turn 2 diverged: rel={rel2} max={max2}"
        );
        assert_eq!(argmax(&logits2), argmax(&cold_t2_logits));
        finish_turn(&mut inner);

        // Turn 3: restores Turn 2's single-pass media checkpoint at 192 in 1 single pass.
        inner.decoder.pass_samples.clear();
        let (cached3, _, logits3) =
            run_media_prefill(&mut inner, 1, &t3_raw, std::slice::from_ref(&img), true);
        assert_eq!(
            cached3, 192,
            "Turn 3 must restore Turn 2's single-pass media checkpoint at 192"
        );
        assert_eq!(inner.vision.encoder_forward_calls(), 1);
        assert_eq!(inner.decoder.pass_samples.len(), 1);
        assert_eq!(inner.decoder.pass_samples[0].0, expanded_t3.len() - 192);
        let (rel3, max3) = rel_l2(&logits3, &cold_t3_logits);
        assert!(
            rel3 < 1e-2,
            "Turn 3 restored from single-pass media ckpt diverged: rel={rel3} max={max3}"
        );
        assert_eq!(argmax(&logits3), argmax(&cold_t3_logits));
        assert_eq!(greedy_steps(&mut inner, &logits3, 4), cold_t3_tokens);
    }

    // 2. Scheduled cached-media path (both unbudgeted and budgeted resumable yield)
    //    verifying `scheduler_prefill_ends` returns 1 single slice and publishes replay=192.
    for budget_ms in [None, Some(0.0001)] {
        let mut inner = open_direct_metal_mm_inner(&gguf_path, 256);
        let (cached1, _, _) =
            run_media_prefill(&mut inner, 1, &t1_raw, std::slice::from_ref(&img), true);
        assert_eq!(cached1, 0);
        finish_turn(&mut inner);

        inner.decoder.pass_samples.clear();
        let (cached2, ends2, pauses2, _, logits2) = run_scheduled_cached_media_prefill(
            &mut inner,
            2,
            &t2_raw,
            std::slice::from_ref(&img),
            budget_ms,
        );
        assert_eq!(cached2, 128);
        assert_eq!(
            ends2,
            vec![expanded_t2.len() as u32],
            "scheduled cached-media Turn 2 must plan 1 single prefill slice (budget={budget_ms:?})"
        );
        if budget_ms.is_some() {
            assert!(
                pauses2 >= 1,
                "tiny budget must exercise resumable layer-yield with single-pass media ckpt"
            );
        }
        assert_eq!(inner.decoder.pass_samples.len(), 1);
        assert_eq!(inner.decoder.pass_samples[0].0, expanded_t2.len() - 128);
        assert!(
            inner
                .prefix_states
                .store
                .entries()
                .any(|e| e.depth() == 192 && e.ram().is_some_and(prefix_state::Cell::is_media)),
            "scheduled cached-media Turn 2 must publish media replay at 192"
        );
        let (rel2, max2) = rel_l2(&logits2, &cold_t2_logits);
        assert!(
            rel2 < 5e-2,
            "scheduled Turn 2 diverged: rel={rel2} max={max2}"
        );
        assert_eq!(argmax(&logits2), argmax(&cold_t2_logits));
        finish_turn(&mut inner);

        inner.decoder.pass_samples.clear();
        let (cached3, ends3, _, _, logits3) = run_scheduled_cached_media_prefill(
            &mut inner,
            3,
            &t3_raw,
            std::slice::from_ref(&img),
            None,
        );
        assert_eq!(cached3, 192);
        assert_eq!(ends3, vec![expanded_t3.len() as u32]);
        assert_eq!(inner.decoder.pass_samples.len(), 1);
        let (rel3, max3) = rel_l2(&logits3, &cold_t3_logits);
        assert!(
            rel3 < 5e-2,
            "scheduled Turn 3 diverged: rel={rel3} max={max3}"
        );
        assert_eq!(argmax(&logits3), argmax(&cold_t3_logits));
        assert_eq!(greedy_steps(&mut inner, &logits3, 4), cold_t3_tokens);
    }

    // 3. SSD persistence + restart of Turn 2's single-pass media checkpoint at 192.
    let cache_dir = TempDir::new("qwen4-mm-single-pass-ssd-cache");
    let tmp_dir = TempDir::new("qwen4-mm-single-pass-ssd-tmp");
    {
        let mut inner1 = open_direct_metal_mm_inner(&gguf_path, 256);
        open_persistent_disk(&mut inner1, cache_dir.path(), tmp_dir.path(), "mm-sp-ssd");
        assert_eq!(
            run_media_prefill(&mut inner1, 1, &t1_raw, std::slice::from_ref(&img), true).0,
            0
        );
        finish_turn(&mut inner1);
        assert_eq!(
            run_media_prefill(&mut inner1, 1, &t2_raw, std::slice::from_ref(&img), true).0,
            128
        );
        finish_turn(&mut inner1);
        settle_disk(&mut inner1);
    }
    {
        let mut inner2 = open_direct_metal_mm_inner(&gguf_path, 256);
        open_persistent_disk(&mut inner2, cache_dir.path(), tmp_dir.path(), "mm-sp-ssd");
        inner2.decoder.pass_samples.clear();
        let (cached3, _, logits3) = run_media_prefill(&mut inner2, 1, &t3_raw, &[img], true);
        assert_eq!(
            cached3, 192,
            "SSD-restarted Inner must restore single-pass media checkpoint at 192"
        );
        assert_eq!(inner2.vision.encoder_forward_calls(), 0);
        assert_eq!(inner2.decoder.pass_samples.len(), 1);
        assert_eq!(inner2.decoder.pass_samples[0].0, expanded_t3.len() - 192);
        let (rel3, max3) = rel_l2(&logits3, &cold_t3_logits);
        assert!(rel3 < 5e-2, "SSD Turn 3 diverged: rel={rel3} max={max3}");
        assert_eq!(argmax(&logits3), argmax(&cold_t3_logits));
        assert_eq!(greedy_steps(&mut inner2, &logits3, 4), cold_t3_tokens);
    }
}

#[test]
fn cold_media_turn_publishes_pre_image_checkpoint_as_pure_text() {
    use mlx_core::vision::qwen::prompt::IMAGE_TOKEN_ID;

    if !mlx_core::accelerator::host_has_metal()
        || !mlx_core::engine::persistence::compiled_forward_backend_available()
    {
        return;
    }
    let _host = memory::scoped_fixture_host();
    let (_fixture_dir, gguf_path) = build_metal_single_pass_mm_fixture();
    let img = encode_solid_png(32, 32, [30, 180, 90]);

    // Prompt has 100 pure-text tokens before the image (`first_image_start = 100`),
    // image at 100..164 (64 visual tokens), then text + OPEN at 196 (replay = 192),
    // expanded len = 204. With window = 96 and interval = 96, pass 1 ends at row 96
    // (strictly <= first_image_start = 100) and publishes the sole rolling checkpoint
    // there (since 96 + 96 == 192 <= replay), followed by replay at 192!
    let mut t_media_raw = prompt_tokens(100, 17);
    t_media_raw.push(IMAGE_TOKEN_ID as u32); // expands to 100..164
    t_media_raw.extend(prompt_tokens(32, 19)); // expanded len 196
    t_media_raw.extend_from_slice(&OPEN); // expanded 196..198 -> replay = 192
    t_media_raw.extend(prompt_tokens(6, 23)); // expanded len 204

    // Pure-text follow-up sharing the pre-image prefix [0..96).
    let mut t_text = t_media_raw[..96].to_vec();
    t_text.extend(prompt_tokens(32, 31)); // len 128
    t_text.extend_from_slice(&OPEN); // 128..130 -> replay = 128
    t_text.extend(prompt_tokens(6, 37)); // len 136

    let (cold_text_logits, cold_text_tokens) = {
        let mut cold = open_direct_metal_mm_inner(&gguf_path, 96);
        let (c, l) = run_turn(&mut cold, 1, &t_text, false);
        assert_eq!(c, 0);
        let toks = greedy_steps(&mut cold, &l, 4);
        (l, toks)
    };

    let _fp32 = decoder::scoped_prefix_state_fp32(true);
    let mut inner = open_direct_metal_mm_inner(&gguf_path, 96);
    inner.prefix_states.interval = 96;
    let (cached, expanded, _) = run_media_prefill(&mut inner, 1, &t_media_raw, &[img], true);
    assert_eq!(cached, 0);
    assert_eq!(expanded.len(), 204);
    assert_eq!(inner.prefix_states.counters.published, 2);
    assert_eq!(inner.prefix_states.counters.refused_register, 0);
    finish_turn(&mut inner);

    // Both the pre-image checkpoint (depth 96) and post-image replay (depth 192)
    // must exist and obey `cell.is_media() == is_media_extra_keys(entry.extra_keys())`.
    let mut saw_pre_image_96 = false;
    let mut saw_post_image_192 = false;
    for entry in inner.prefix_states.store.entries() {
        let cell = entry.ram().expect("RAM entry");
        let keys_media = prefix_state::is_media_extra_keys(entry.extra_keys());
        assert_eq!(
            cell.is_media(),
            keys_media,
            "depth {}: cell.is_media() ({}) must match is_media_extra_keys ({})",
            entry.depth(),
            cell.is_media(),
            keys_media
        );
        if entry.depth() == 96 {
            saw_pre_image_96 = true;
            assert!(entry.checkpoint());
            assert!(
                !cell.is_media(),
                "pre-image row 96 must be published as pure text"
            );
            assert_eq!(cell.rope_delta, 0);
            assert!(cell.media_digests.is_empty());
            assert_eq!(cell.media_prompt_len, 0);
            assert!(!cell.media_splits_image);
            assert!(entry.extra_keys().is_empty());
        } else if entry.depth() == 192 {
            saw_post_image_192 = true;
            assert!(!entry.checkpoint());
            assert!(
                cell.is_media(),
                "post-image row 192 must be published as media"
            );
            assert!(!cell.media_digests.is_empty());
            assert_eq!(cell.media_prompt_len, 164);
            assert!(!cell.media_splits_image);
            assert!(keys_media);
        }
    }
    assert!(
        saw_pre_image_96,
        "cold media turn must publish pre-image checkpoint at row 96"
    );
    assert!(
        saw_post_image_192,
        "cold media turn must publish post-image replay at row 192"
    );

    // A subsequent pure-text turn sharing [0..96) must hit the pre-image checkpoint
    // published by the cold media turn and match cold pure-text logits!
    inner.decoder.pass_samples.clear();
    let (text_cached, text_logits) = run_turn(&mut inner, 2, &t_text, true);
    assert_eq!(
        text_cached, 96,
        "pure-text turn must resume from pre-image pure-text checkpoint published by cold media turn"
    );
    let (rel, max_abs) = rel_l2(&text_logits, &cold_text_logits);
    assert!(
        rel < 1e-2,
        "pure-text resume from cold media pre-image checkpoint diverged: rel={rel} max={max_abs}"
    );
    assert_eq!(argmax(&text_logits), argmax(&cold_text_logits));
    assert_eq!(greedy_steps(&mut inner, &text_logits, 4), cold_text_tokens);
}

// ============================================================================
// 6. Codex Finding 3: Paused `prefill_ckpt` State Budget Accounting & Fallback
// ============================================================================

#[test]
fn prefill_ckpt_state_budget_accounting_and_tight_fit_fallback() {
    if !mlx_core::accelerator::host_has_metal()
        || !mlx_core::engine::persistence::compiled_forward_backend_available()
    {
        return;
    }
    let _host = memory::scoped_fixture_host();
    let (_fixture_dir, gguf_path) = build_metal_single_pass_fixture();
    let a = prompt_with_open(146, 140, 21); // replay = 128

    // 1. Planning a single-pass checkpoint turn immediately reserves `row_state_bytes`
    //    in `scheduled_state_capacity().held` (and deducts `row_state_bytes` from
    //    `state_room()`), pausing on a layer boundary does NOT double-count it, and
    //    completing the pass releases that reservation cleanly before publishing.
    {
        let mut inner = open_direct_metal_inner(&gguf_path, 256);
        assert!(inner.metal_single_pass_prefix_enabled());
        let row_bytes = memory::row_state_bytes(&inner.decoder.config);
        assert!(row_bytes > 0);

        inner.scheduled_turn_opened(1);
        inner.activate_paged_seq(1).unwrap();
        let cap_before = inner.scheduled_state_capacity().unwrap();
        assert_eq!(inner.prefill_ckpt_held_bytes(), 0);

        let prefix1 = inner.prime_prefix_state(&a, true, 32, &[], 0).unwrap();
        assert_eq!(prefix1.effective_cached_prefix_len(), 0);
        let turn1 = inner.prefix_states.turns.get(&1).unwrap();
        assert!(
            turn1.single_pass_ckpt,
            "abundant budget must admit single_pass_ckpt"
        );
        assert!(
            turn1.has_pending_interior_point(),
            "planned single-pass turn with interior replay point must reserve checkpoint budget"
        );
        assert_eq!(
            inner.prefill_ckpt_held_bytes(),
            row_bytes,
            "plan-time reservation must immediately account for row_state_bytes"
        );

        let cap_planned = inner.scheduled_state_capacity().unwrap();
        let room_planned = inner.state_room();
        assert_eq!(
            cap_planned.held,
            cap_before.held + row_bytes,
            "planned single-pass turn must charge +row_state_bytes to scheduled_state_capacity.held"
        );

        let first_pass = inner
            .run_scheduled_prefill_pass(1, &a, &prefix1, 0, a.len(), gpu(), true, Some(0.0001))
            .unwrap();
        assert!(
            matches!(first_pass, ScheduledPrefillPass::Paused),
            "tiny budget must pause on layer boundary"
        );
        let cap_paused = inner.scheduled_state_capacity().unwrap();
        let room_paused = inner.state_room();
        assert_eq!(
            inner.prefill_ckpt_held_bytes(),
            row_bytes,
            "pausing a planned single-pass turn must NOT double-count row_state_bytes"
        );
        assert_eq!(
            cap_paused.held,
            cap_before.held + row_bytes,
            "paused checkpoint-armed prefill must hold exactly +row_state_bytes"
        );
        assert_eq!(
            room_paused, room_planned,
            "pausing must not double-deduct row_state_bytes from state_room()"
        );

        loop {
            inner.activate_paged_seq(1).unwrap();
            match inner
                .run_scheduled_prefill_pass(1, &a, &prefix1, 0, a.len(), gpu(), false, Some(0.0001))
                .unwrap()
            {
                ScheduledPrefillPass::Paused => {
                    assert_eq!(inner.prefill_ckpt_held_bytes(), row_bytes);
                }
                ScheduledPrefillPass::Done(Some(_)) => break,
                ScheduledPrefillPass::Done(None) => panic!("final pass must yield logits"),
            }
        }
        let cap_done = inner.scheduled_state_capacity().unwrap();
        let room_done = inner.state_room();
        assert_eq!(inner.prefill_ckpt_held_bytes(), 0);
        assert!(!inner.prefill_runs.contains_key(&1));
        assert!(
            !inner
                .prefix_states
                .turns
                .get(&1)
                .unwrap()
                .has_pending_interior_point()
        );
        assert_eq!(
            cap_done.held,
            cap_before.held + inner.prefix_states.bytes(),
            "completing paused pass must drop prefill_ckpt reservation back to baseline (+ published cell)"
        );
        assert_eq!(
            room_done,
            room_planned + row_bytes,
            "completing paused pass must restore row_state_bytes back to state_room()"
        );
        inner.scheduled_turn_closed(1);
        finish_turn(&mut inner);
    }

    // 2. Aborting (`abort_paged_turn`) OR closing (`scheduled_turn_closed`) a planned
    //    or paused checkpoint-armed resumable prefill drops `held` back to baseline.
    for (pause_first, abort_mode) in [(false, true), (false, false), (true, true), (true, false)] {
        let mut inner = open_direct_metal_inner(&gguf_path, 256);
        let row_bytes = memory::row_state_bytes(&inner.decoder.config);
        inner.scheduled_turn_opened(1);
        inner.activate_paged_seq(1).unwrap();
        let cap_before = inner.scheduled_state_capacity().unwrap();
        assert_eq!(inner.prefill_ckpt_held_bytes(), 0);

        let prefix1 = inner.prime_prefix_state(&a, true, 32, &[], 0).unwrap();
        assert_eq!(inner.prefill_ckpt_held_bytes(), row_bytes);
        assert_eq!(
            inner.scheduled_state_capacity().unwrap().held,
            cap_before.held + row_bytes
        );

        if pause_first {
            let pass = inner
                .run_scheduled_prefill_pass(1, &a, &prefix1, 0, a.len(), gpu(), true, Some(0.0001))
                .unwrap();
            assert!(matches!(pass, ScheduledPrefillPass::Paused));
            assert_eq!(inner.prefill_ckpt_held_bytes(), row_bytes);
            assert_eq!(
                inner.scheduled_state_capacity().unwrap().held,
                cap_before.held + row_bytes
            );
        }

        if abort_mode {
            inner.abort_paged_turn();
        } else {
            inner.scheduled_turn_closed(1);
        }
        assert_eq!(
            inner.prefill_ckpt_held_bytes(),
            0,
            "abort/close must clear prefill_ckpt_held_bytes (pause_first={pause_first}, abort_mode={abort_mode})"
        );
        assert!(!inner.prefill_runs.contains_key(&1));
        assert_eq!(
            inner.scheduled_state_capacity().unwrap().held,
            cap_before.held,
            "abort/close must restore scheduled_state_capacity.held to baseline (pause_first={pause_first}, abort_mode={abort_mode})"
        );
    }

    // 3. Tight state budget (`held + row_state_bytes > budget`): `prime_prefix_state_inner`
    //    falls back to split-pass (`!turn.single_pass_ckpt`) and still publishes its
    //    prefix checkpoint cleanly without exceeding the budget.
    {
        let mut inner = open_direct_metal_inner(&gguf_path, 256);
        let row_bytes = memory::row_state_bytes(&inner.decoder.config);
        inner.activate_paged_seq(1).unwrap();
        let cap_initial = inner.scheduled_state_capacity().unwrap();
        // Leave `row_bytes - 1` bytes of spare headroom above `cap_initial.held`:
        // strictly insufficient for an extra FP32 `prefill_ckpt` frontier (`row_bytes`),
        // yet comfortably enough for the published INT8 prefix state cell (~27% of `row_bytes`).
        let target_budget = cap_initial.held + row_bytes - 1;
        let trim = cap_initial
            .budget
            .checked_sub(target_budget)
            .expect("fixture dynamic budget must exceed target_budget");
        inner.memory_plan.dynamic_budget_bytes -= trim;
        let cap_tight = inner.scheduled_state_capacity().unwrap();
        assert_eq!(cap_tight.budget, target_budget);
        assert!(cap_tight.held + row_bytes > cap_tight.budget);

        inner.decoder.pass_samples.clear();
        let prefix = inner.prime_prefix_state(&a, true, 32, &[], 0).unwrap();
        assert_eq!(prefix.effective_cached_prefix_len(), 0);
        let turn = inner.prefix_states.turns.get(&1).unwrap();
        assert!(
            !turn.single_pass_ckpt,
            "tight state budget must fall back to split-pass (!single_pass_ckpt)"
        );
        assert_eq!(
            turn.ends,
            vec![128, 146],
            "split-pass fallback must cut at replay=128 before prompt end 146"
        );
        assert_eq!(
            inner.prefill_ckpt_held_bytes(),
            0,
            "split-pass fallback must not reserve single-pass checkpoint bytes"
        );

        let _logits = inner.paged_prefill(&a, &prefix, gpu()).unwrap();
        assert_eq!(inner.prefill_ckpt_held_bytes(), 0);
        assert_eq!(
            inner.decoder.pass_samples.len(),
            2,
            "tight-fit fallback must execute split passes [0..128) and [128..146)"
        );
        assert_eq!(inner.decoder.pass_samples[0].0, 128);
        assert_eq!(inner.decoder.pass_samples[1].0, 18);
        assert_eq!(
            inner.prefix_states.counters.published, 1,
            "split-pass fallback must still publish its prefix checkpoint at 128"
        );
        let cap_after = inner.scheduled_state_capacity().unwrap();
        assert!(
            cap_after.held <= cap_after.budget,
            "tight-fit split-pass must stay within state budget: held={} budget={}",
            cap_after.held,
            cap_after.budget
        );
    }

    // 4. Concurrent-turn plan-time reservation:
    //    under a budget fitting 2 rows + only ONE extra `prefill_ckpt` frontier (+ cell room,
    //    strictly `< 2 * row_bytes` spare), Turn 1 admits `single_pass_ckpt = true` and
    //    immediately reserves `row_bytes`, so Turn 2 cleanly falls back to split-pass
    //    (`!turn2.single_pass_ckpt`, split at 128). Both Turn 1 (paused then resumed) and
    //    Turn 2 finish completely without ever exceeding `budget`, BOTH publish their replay
    //    checkpoints at 128, and `prefill_ckpt_held_bytes()` returns to 0.
    {
        use mlx_core::disk_tier::store::lineage_bytes;

        let b = prompt_with_open(146, 140, 29); // distinct lineage, replay = 128
        let mut inner = open_direct_metal_inner(&gguf_path, 256);
        let row_bytes = memory::row_state_bytes(&inner.decoder.config);
        let cell_need = memory::state_bytes(&inner.decoder.config, 128, 256, inner.has_mtp)
            + lineage_bytes(128, 4);
        assert!(
            cell_need < row_bytes,
            "INT8 prefix cell ({cell_need} B) must be smaller than FP32 checkpoint frontier ({row_bytes} B)"
        );

        inner.scheduled_turn_opened(1);
        inner.activate_paged_seq(1).unwrap();
        inner.scheduled_turn_opened(2);
        inner.activate_paged_seq(2).unwrap();
        let cap_two_rows = inner.scheduled_state_capacity().unwrap();
        assert_eq!(inner.prefill_ckpt_held_bytes(), 0);

        // Spare headroom = `row_bytes + cell_need`: fits 1 single-pass frontier + Turn 2's
        // published replay cell while Turn 1 is paused, but strictly `< 2 * row_bytes` so
        // Turn 2 CANNOT also reserve a single-pass checkpoint frontier.
        let target_budget = cap_two_rows.held + row_bytes + cell_need;
        assert!(target_budget < cap_two_rows.held + 2 * row_bytes);
        let trim = cap_two_rows
            .budget
            .checked_sub(target_budget)
            .expect("fixture dynamic budget must exceed target_budget");
        inner.memory_plan.dynamic_budget_bytes -= trim;

        // Prime Turn 1: admits single-pass and reserves `row_bytes` at plan time.
        inner.activate_paged_seq(1).unwrap();
        let prefix1 = inner.prime_prefix_state(&a, true, 32, &[], 0).unwrap();
        assert_eq!(prefix1.effective_cached_prefix_len(), 0);
        {
            let turn1 = inner.prefix_states.turns.get(&1).unwrap();
            assert!(turn1.single_pass_ckpt);
            assert_eq!(turn1.ends, vec![146]);
            assert!(turn1.has_pending_interior_point());
        }
        assert_eq!(inner.prefill_ckpt_held_bytes(), row_bytes);
        let cap_after_plan_1 = inner.scheduled_state_capacity().unwrap();
        assert!(
            cap_after_plan_1.held <= cap_after_plan_1.budget,
            "after planning Turn 1: held={} budget={}",
            cap_after_plan_1.held,
            cap_after_plan_1.budget
        );

        // Prime Turn 2 while Turn 1 holds its plan-time reservation: Turn 2 MUST fall back
        // to split-pass (`!single_pass_ckpt`, split at 128) instead of skipping its replay
        // checkpoint later.
        inner.activate_paged_seq(2).unwrap();
        let prefix2 = inner.prime_prefix_state(&b, true, 32, &[], 0).unwrap();
        assert_eq!(prefix2.effective_cached_prefix_len(), 0);
        {
            let turn2 = inner.prefix_states.turns.get(&2).unwrap();
            assert!(
                !turn2.single_pass_ckpt,
                "Turn 2 must fall back to split-pass when Turn 1 already reserved the last checkpoint frontier"
            );
            assert_eq!(
                turn2.ends,
                vec![128, 146],
                "Turn 2 split-pass fallback must preserve the replay split at 128"
            );
            assert!(!turn2.has_pending_interior_point());
        }
        assert_eq!(inner.prefill_ckpt_held_bytes(), row_bytes);
        let cap_after_plan_2 = inner.scheduled_state_capacity().unwrap();
        assert!(
            cap_after_plan_2.held <= cap_after_plan_2.budget,
            "after planning Turn 2: held={} budget={}",
            cap_after_plan_2.held,
            cap_after_plan_2.budget
        );

        // Start Turn 1's single-pass prefill and pause mid-pass: Turn 1 must NOT be
        // double-charged for its own reservation and must arm + retain its checkpoint.
        inner.activate_paged_seq(1).unwrap();
        let pass1 = inner
            .run_scheduled_prefill_pass(1, &a, &prefix1, 0, a.len(), gpu(), true, Some(0.0001))
            .unwrap();
        assert!(matches!(pass1, ScheduledPrefillPass::Paused));
        assert!(
            inner
                .prefill_runs
                .get(&1)
                .is_some_and(|run| run.has_prefill_ckpt()),
            "Turn 1 must arm and carry prefill_ckpt across pause without self-blocking on its own reservation"
        );
        assert_eq!(inner.prefill_ckpt_held_bytes(), row_bytes);
        let cap_after_pause_1 = inner.scheduled_state_capacity().unwrap();
        assert!(
            cap_after_pause_1.held <= cap_after_pause_1.budget,
            "after pausing Turn 1: held={} budget={}",
            cap_after_pause_1.held,
            cap_after_pause_1.budget
        );

        // Run Turn 2's split passes [0..128) and [128..146) to completion while Turn 1 is paused.
        let ends2 = inner
            .scheduler_prefill_ends(2, b.len() as u32, 0)
            .expect("Turn 2 must expose split pass ends");
        assert_eq!(ends2, vec![128, 146]);
        let mut start2 = 0usize;
        let mut turn2_logits = None;
        for (idx, end2_u32) in ends2.into_iter().enumerate() {
            let end2 = end2_u32 as usize;
            let mut first = idx == 0;
            loop {
                inner.activate_paged_seq(2).unwrap();
                match inner
                    .run_scheduled_prefill_pass(
                        2,
                        &b,
                        &prefix2,
                        start2,
                        end2,
                        gpu(),
                        first,
                        Some(0.0001),
                    )
                    .unwrap()
                {
                    ScheduledPrefillPass::Paused => {
                        first = false;
                        assert_eq!(inner.prefill_ckpt_held_bytes(), row_bytes);
                        let cap = inner.scheduled_state_capacity().unwrap();
                        assert!(
                            cap.held <= cap.budget,
                            "Turn 2 paused step exceeded budget: held={} budget={}",
                            cap.held,
                            cap.budget
                        );
                    }
                    ScheduledPrefillPass::Done(logits) => {
                        let cap = inner.scheduled_state_capacity().unwrap();
                        assert!(
                            cap.held <= cap.budget,
                            "Turn 2 pass [{}..{}) exceeded budget: held={} budget={}",
                            start2,
                            end2,
                            cap.held,
                            cap.budget
                        );
                        assert_eq!(inner.prefill_ckpt_held_bytes(), row_bytes);
                        turn2_logits = logits;
                        break;
                    }
                }
            }
            start2 = end2;
        }
        assert!(
            turn2_logits.is_some(),
            "Turn 2 final split pass must produce logits"
        );
        assert_eq!(
            inner.prefix_states.counters.published, 1,
            "Turn 2 split-pass must publish its replay checkpoint at 128"
        );
        let (replay2_id, replay2_row) = inner
            .prefix_states
            .turns
            .get(&2)
            .and_then(|turn| turn.replay)
            .expect("Turn 2 must record published replay checkpoint");
        assert_eq!(replay2_row, 128);

        // Resume Turn 1's paused single pass until completion.
        loop {
            inner.activate_paged_seq(1).unwrap();
            match inner
                .run_scheduled_prefill_pass(1, &a, &prefix1, 0, a.len(), gpu(), false, Some(0.0001))
                .unwrap()
            {
                ScheduledPrefillPass::Paused => {
                    assert_eq!(inner.prefill_ckpt_held_bytes(), row_bytes);
                    let cap = inner.scheduled_state_capacity().unwrap();
                    assert!(
                        cap.held <= cap.budget,
                        "Turn 1 resumed pause exceeded budget: held={} budget={}",
                        cap.held,
                        cap.budget
                    );
                }
                ScheduledPrefillPass::Done(Some(_)) => break,
                ScheduledPrefillPass::Done(None) => panic!("Turn 1 final pass must yield logits"),
            }
        }
        assert_eq!(
            inner.prefill_ckpt_held_bytes(),
            0,
            "completing both turns must drop prefill_ckpt_held_bytes to 0"
        );
        let cap_final = inner.scheduled_state_capacity().unwrap();
        assert!(
            cap_final.held <= cap_final.budget,
            "final state after both turns must stay within budget: held={} budget={}",
            cap_final.held,
            cap_final.budget
        );
        assert_eq!(
            inner.prefix_states.counters.published, 2,
            "both Turn 1 and Turn 2 must publish their replay checkpoints"
        );
        assert_eq!(
            inner.prefix_states.counters.refused_room, 0,
            "neither turn should be refused for room once Turn 1 releases its frontier"
        );
        let (replay1_id, replay1_row) = inner
            .prefix_states
            .turns
            .get(&1)
            .and_then(|turn| turn.replay)
            .expect("Turn 1 must record published replay checkpoint");
        assert_eq!(replay1_row, 128);
        assert_ne!(replay1_id, replay2_id);
        assert!(
            inner
                .prefix_states
                .store
                .get(replay1_id)
                .is_some_and(|e| e.depth() == 128 && e.ram().is_some()),
            "Turn 1 replay checkpoint must be live in RAM at depth 128"
        );
        assert!(
            inner
                .prefix_states
                .store
                .get(replay2_id)
                .is_some_and(|e| e.depth() == 128 && e.ram().is_some()),
            "Turn 2 replay checkpoint must be live in RAM at depth 128"
        );

        inner.scheduled_turn_closed(2);
        inner.scheduled_turn_closed(1);
        assert_eq!(inner.prefill_ckpt_held_bytes(), 0);
    }
}

// ============================================================================
// 7. Codex Finding 1: Cross-Width Metal `KvFormat::Int8` Shared Block 0 Parity
// ============================================================================

#[test]
fn metal_int8_cross_width_shared_leading_block_restore_parity() {
    use mlx_core::transformer::KvFormat;

    if !mlx_core::accelerator::host_has_metal()
        || !mlx_core::engine::persistence::compiled_forward_backend_available()
    {
        return;
    }
    let _host = memory::scoped_fixture_host();
    let (_fixture_dir, gguf_path) = build_metal_single_pass_fixture();

    // Shared Block 0 (`tokens[0..32]`): strictly in 3..62 (no OPEN marker).
    let shared_32 = prompt_tokens(32, 1);

    // Prompt A (len = 72 >= 68): crosses the 64-row GDN WY/NAX + HC quantize
    // threshold, with assistant open marker at 64 (NO checkpoint at 32!).
    let mut prompt_a = shared_32.clone();
    prompt_a.extend(prompt_tokens(32, 7)); // 32..64
    prompt_a.extend_from_slice(&OPEN); // 64..66 -> cut at 64
    prompt_a.extend(prompt_tokens(6, 13)); // 66..72
    assert_eq!(prompt_a.len(), 72);

    // Prompt B (len = 48 < 64): runs GDN sequential `scan` + non-quantized HC,
    // with assistant open marker at 32.
    let mut prompt_b = shared_32.clone();
    prompt_b.extend_from_slice(&OPEN); // 32..34 -> cut at 32
    prompt_b.extend(prompt_tokens(14, 19)); // 34..48
    assert_eq!(prompt_b.len(), 48);

    // Turn C (len = 56): extends Prompt B past row 32 and restores Prompt B's
    // checkpoint at 32 (pairing Prompt A's physical Block 0 INT8 KV page `P0`
    // from the >= 64 pass with Prompt B's `scan` GDN/PLE state at 32).
    let mut turn_c = prompt_b.clone();
    turn_c.extend(prompt_tokens(8, 29)); // 48..56
    assert_eq!(turn_c.len(), 56);

    // Cold reference for Turn C on a fresh `KvFormat::Int8` Inner.
    let (cold_c_logits, cold_c_tokens) = {
        let mut cold = open_direct_metal_inner_with_kv(&gguf_path, 256, KvFormat::Int8);
        assert_eq!(cold.decoder.config.kv_format, KvFormat::Int8);
        assert!(cold.metal_single_pass_prefix_enabled());
        let (cached, logits) = run_turn(&mut cold, 1, &turn_c, false);
        assert_eq!(cached, 0);
        let toks = greedy_steps(&mut cold, &logits, 4);
        (logits, toks)
    };

    for (mode, fp32_state) in [("default_int8_state", false), ("fp32_state", true)] {
        let _fp32 = decoder::scoped_prefix_state_fp32(fp32_state);
        let mut inner = open_direct_metal_inner_with_kv(&gguf_path, 256, KvFormat::Int8);
        assert_eq!(inner.decoder.config.kv_format, KvFormat::Int8);
        assert!(
            inner.metal_single_pass_prefix_enabled(),
            "direct Metal KvFormat::Int8 Inner must enable single-pass prefix checkpointing"
        );

        // Step 1: Prompt A cold (72 >= 64) -> publishes ONLY at 64, registering
        // physical Block 0 INT8 KV page `p0_a`.
        inner.decoder.pass_samples.clear();
        let (cached_a, _) = run_turn(&mut inner, 1, &prompt_a, true);
        assert_eq!(cached_a, 0);
        assert_eq!(inner.decoder.pass_samples.len(), 1);
        assert_eq!(inner.decoder.pass_samples[0].0, 72);
        let p0_a = inner
            .decoder
            .paged
            .as_ref()
            .unwrap()
            .block_table_for(1)
            .unwrap()
            .block_ids()[0];
        let depths_after_a: Vec<usize> = inner
            .prefix_states
            .store
            .entries()
            .map(|e| e.depth())
            .collect();
        assert_eq!(
            depths_after_a,
            vec![64],
            "{mode}: Prompt A must publish only at 64 (no checkpoint at 32)"
        );
        finish_turn(&mut inner);

        // Step 2: Prompt B cold (48 < 64) -> misses Prompt A's checkpoint at 64
        // (`cached == 0`), recomputes [0..48) on GDN scan + non-quantized HC, and
        // publishes checkpoint at 32 (deduplicating Block 0 onto Prompt A's `p0_a`).
        inner.decoder.pass_samples.clear();
        let (cached_b, _) = run_turn(&mut inner, 2, &prompt_b, true);
        assert_eq!(
            cached_b, 0,
            "{mode}: Prompt B must miss Prompt A's checkpoint at 64"
        );
        assert_eq!(inner.decoder.pass_samples.len(), 1);
        assert_eq!(inner.decoder.pass_samples[0].0, 48);
        let p0_b = inner
            .decoder
            .paged
            .as_ref()
            .unwrap()
            .block_table_for(2)
            .unwrap()
            .block_ids()[0];
        assert_ne!(
            p0_b, p0_a,
            "{mode}: Prompt B cold prefill must write into a distinct physical Block 0 page while Prompt A holds p0_a={p0_a}"
        );
        assert!(
            inner.prefix_states.store.entries().any(|e| e.depth() == 32),
            "{mode}: Prompt B must publish checkpoint at 32"
        );
        finish_turn(&mut inner);

        // Step 3: Turn C restores Prompt B's checkpoint at 32 and must bind
        // Prompt A's physical Block 0 INT8 KV page `p0_a` (not `p0_b`).
        inner.decoder.pass_samples.clear();
        let (cached_c, logits_c) = run_turn(&mut inner, 3, &turn_c, true);
        assert_eq!(
            cached_c, 32,
            "{mode}: Turn C must restore Prompt B's checkpoint at 32"
        );
        let p0_c = inner
            .decoder
            .paged
            .as_ref()
            .unwrap()
            .block_table_for(3)
            .unwrap()
            .block_ids()[0];
        assert_eq!(
            p0_c, p0_a,
            "{mode}: Turn C must reuse Prompt A's physical Block 0 INT8 KV page (p0_a={p0_a}, p0_b={p0_b}, p0_c={p0_c})"
        );

        let (rel, max_abs) = rel_l2(&logits_c, &cold_c_logits);
        let toks_c = greedy_steps(&mut inner, &logits_c, 4);
        eprintln!(
            "[metal_int8_cross_width:{mode}] p0_a={p0_a} p0_b={p0_b} p0_c={p0_c} rel_l2={rel:.6e} max_abs={max_abs:.6e} argmax=({}, {}) greedy=({:?}, {:?})",
            argmax(&logits_c),
            argmax(&cold_c_logits),
            toks_c,
            cold_c_tokens
        );
        assert!(
            rel < 1e-2,
            "{mode}: cross-width Metal INT8 Block 0 restore diverged from cold: rel_l2={rel} max_abs={max_abs}"
        );
        assert_eq!(
            argmax(&logits_c),
            argmax(&cold_c_logits),
            "{mode}: argmax mismatch"
        );
        assert_eq!(
            toks_c, cold_c_tokens,
            "{mode}: 4-token greedy continuation mismatch"
        );
    }
}
