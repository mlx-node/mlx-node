//! `forward_lanes` on the 16/32-row tier: every lane's 8 rows carry the bits
//! of the lane's own 8-row call, the tier is opt-in, and a projection off the
//! tier runs once per lane. Random GGUF blocks repacked as the loader does,
//! at the Qwen3.8-27B projection shapes.
use std::collections::HashMap;
use std::ffi::CString;

use mlx_core::array::MxArray;
use mlx_core::models::quantized_linear::*;
use napi::bindgen_prelude::*;
use std::collections::{BTreeMap, BTreeSet};

use mlx_core::array::DType;
use mlx_core::models::quant_dispatch::{KQuantLayout, parse_mode_str};
use mlx_core::utils::gguf::GgufTensorType;
use mlx_core::utils::gguf_kquant::{KQuantScales, repack_kquant};
use mlx_core::utils::gguf_test_fixtures::{fixture_bytes, fixture_payload};

const HIDDEN: i64 = 5120;

pub(super) fn bf16_input(shape: &[i64], seed: u64) -> Result<MxArray> {
    // SAFETY: a plain global setter in the MLX FFI.
    unsafe { mlx_sys::mlx_seed(seed) };
    let x =
        MxArray::random_normal(shape, 0.0, 1.0, Some(DType::Float32))?.astype(DType::BFloat16)?;
    x.eval();
    Ok(x)
}

/// The loader's projection for a random `[n, k]` GGUF tensor of `ty`:
/// K-quants tiled to Tiled64; Q8_0 on MLX's affine route with its sidecars
/// promoted to f32 (`expand_symmetric_affine_biases`).
pub(super) fn projection(ty: GgufTensorType, n: i64, k: i64, seed: u64) -> Result<QuantizedLinear> {
    let (weight, scales, biases) = if ty == GgufTensorType::Q8_0 {
        let blocks = (n * k / 32) as usize;
        let words = fixture_bytes(seed, blocks * 32);
        let weight: Vec<u32> = words
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| u32::from_le_bytes(*b))
            .collect();
        let payload = fixture_payload(GgufTensorType::Q8_0, blocks * 32, seed);
        let scales: Vec<u16> = payload
            .as_chunks::<34>()
            .0
            .iter()
            .map(|b| u16::from_le_bytes([b[0], b[1]]))
            .collect();
        let scales = MxArray::from_float16(&scales, &[n, k / 32])?;
        let biases = scales.mul_scalar(-128.0)?;
        (MxArray::from_uint32(&weight, &[n, k / 4])?, scales, biases)
    } else {
        let format = ty
            .k_quant_format()
            .ok_or_else(|| Error::from_reason("not a K-quant"))?;
        let payload = fixture_payload(ty, (n * k) as usize, seed);
        let arrays = repack_kquant(format, &payload, n as usize, k as usize)?;
        let ku = k as usize;
        let weight = MxArray::from_uint32(&arrays.weight, &[n, format.weight_cols(ku) as i64])?;
        let shape = [n, format.scales_cols(ku) as i64];
        let scales = match &arrays.scales {
            KQuantScales::Signed(v) => MxArray::from_int8(v, &shape)?,
            KQuantScales::Unsigned(v) => MxArray::from_uint8(v, &shape)?,
        };
        let biases = MxArray::from_float16(&arrays.biases, &[n, format.biases_cols(ku) as i64])?;
        (weight, scales, biases)
    };
    let params = HashMap::from([
        ("p.weight".to_string(), weight),
        ("p.scales".to_string(), scales),
        ("p.biases".to_string(), biases),
    ]);
    let mut tiled = Vec::new();
    let built = if ty == GgufTensorType::Q8_0 {
        try_build_affine_quantized_linear_tiled(&params, "p", 32, 8, &mut tiled)?
            .map(|mut ql| {
                ql.promote_affine_sidecars_to_f32(DType::BFloat16)
                    .map(|_| ql)
            })
            .transpose()?
    } else {
        let mode = parse_mode_str(ty.k_quant_format().map(|f| f.mlx_mode()))
            .ok_or_else(|| Error::from_reason("no per-layer mode"))?;
        try_build_kquant_quantized_linear_tiled(
            &params,
            "p",
            mode,
            KQuantLayout::RowMajor,
            "qwen3_5",
            &mut tiled,
        )?
    };
    let ql = built.ok_or_else(|| Error::from_reason("built nothing"))?;
    ql.eval_packed_arrays("lane tier test")?;
    Ok(ql)
}

/// Kernel-family counts of the dispatches `f`'s evals encode.
pub(super) fn routes<T>(f: impl FnOnce() -> Result<T>) -> Result<(T, impl Fn(&str) -> u64)> {
    // SAFETY: test-only thread-local counter hooks.
    unsafe { mlx_sys::mlx_test_kquant_counting(true) };
    let out = f();
    let mut counts = HashMap::new();
    for family in [
        "qmm_m8_nax_t64",
        "qmm_m16_nax_t64",
        "qmm_m32_nax_t64",
        "qmm_matrix_nax_t64",
        "qmm_matrix_nax_t64_u",
        "qmm_matrix_nax_t64_argmax_p1",
        "qmm_matrix_nax_t64_col_argmax_p1",
        "qmm_matrix_nax_t64_u_argmax_p1",
        "qmm_matrix_nax_t64_u_col_argmax_p1",
        "qmm_matrix_nax_t64_u_argmax_p2",
        "qmm_matrix_nax_t64_topk64_p1",
        "qmm_matrix_nax_t64_col_topk64_p1",
        "qmm_matrix_nax_t64_u_topk64_p1",
        "qmm_matrix_nax_t64_u_col_topk64_p1",
        "qmm_matrix_nax_t64_topk64_p2",
        "qmm_matrix_nax_t64_swiglu",
        "qmm_matrix_nax_t64_col_swiglu",
        "qmm_matrix_nax_t64_swiglu_mat",
        "iq3s_matrix_nax_t64_swiglu",
        "iq3s_matrix_nax_t64_col_swiglu",
        "iq3s_matrix_nax_t64_swiglu_mat",
        "qmm_matrix_nax_t64_swiglu_stacked",
        "qmm_matrix_nax_t64_col_swiglu_stacked",
        "qmm_matrix_nax_t64_swiglu_stacked_mat",
        "qmm_matrix_nax_t64_u_swiglu_stacked",
        "qmm_matrix_nax_t64_u_col_swiglu_stacked",
        "qmm_matrix_nax_t64_u_swiglu_stacked_mat",
        "iq3s_matrix_nax_t64_swiglu_stacked",
        "iq3s_matrix_nax_t64_col_swiglu_stacked",
        "iq3s_matrix_nax_t64_swiglu_stacked_mat",
        "a4g64_matrix_nax_t64",
        "a4g64_matrix_nax_t64_col",
        "a4g64_matrix_nax_t64_swiglu_stacked",
        "a4g64_matrix_nax_t64_col_swiglu_stacked",
        "a4g64_matrix_nax_t64_swiglu_stacked_mat",
        "qmm_t_nax_t64",
        "qmm_t_splitk_t64",
        "qmv_wide_t64",
        "qmm_m8_nax_splits1",
        "qmm_m8_nax_splits2",
        "qmm_m8_nax_splits4",
        "qmm_m8_nax_splits8",
    ] {
        let name = CString::new(family).map_err(|e| Error::from_reason(e.to_string()))?;
        // SAFETY: `name` is NUL-terminated.
        let n = unsafe { mlx_sys::mlx_test_kquant_family_count(name.as_ptr()) };
        counts.insert(family.to_string(), n);
    }
    // SAFETY: as above.
    unsafe { mlx_sys::mlx_test_kquant_counting(false) };
    let out = out?;
    Ok((out, move |family: &str| {
        counts.get(family).copied().unwrap_or(0)
    }))
}

pub(super) fn bits(x: &MxArray) -> Result<Vec<u16>> {
    x.eval();
    x.to_uint16_native()
}

fn lane_routes() -> (u64, u64) {
    LANE_ROUTES.with(|c| c.get())
}

pub(super) fn splits_of(count: &impl Fn(&str) -> u64) -> Option<u32> {
    [1u32, 2, 4, 8]
        .into_iter()
        .find(|s| count(&format!("qmm_m8_nax_splits{s}")) > 0)
}

/// bf16 as an integer that orders like the value, for ULP distances.
pub(super) fn ordered(b: u16) -> i32 {
    if b & 0x8000 != 0 {
        0x8000 - i32::from(b & 0x7fff)
    } else {
        0x8000 + i32::from(b)
    }
}

fn to_f32(b: u16) -> f32 {
    f32::from_bits(u32::from(b) << 16)
}

const FORMATS: [GgufTensorType; 7] = [
    GgufTensorType::Q4K,
    GgufTensorType::Q5K,
    GgufTensorType::Q6K,
    GgufTensorType::IQ4XS,
    GgufTensorType::IQ4NL,
    GgufTensorType::Q3K,
    GgufTensorType::IQ3S,
];

/// `(N, K)` of the 27B projections; on an M5 Max (40 cores) they split
/// 1 (17408 x 5120 MLP gate / up), 2 (12288 x 5120 attn q|gate), 4
/// (5120 x 6144 GDN / attn out, 5120 x 17408 MLP down) and 8 (1024 x 5120
/// attn k / v).
const SHAPES: [(i64, i64); 5] = [
    (17408, HIDDEN),
    (12288, HIDDEN),
    (HIDDEN, 6144),
    (1024, HIDDEN),
    (HIDDEN, 17408),
];

/// Each lane of a 2-, 3- and 4-lane tier call (16, 24 and 32 rows: the m16,
/// m32, m32 kernels) equals that lane's own 8-row tier call bit for bit, at
/// the 8-row call's split count, 3 repeats; the outputs are non-zero, differ
/// between lanes and sit within bf16 tolerance of the GEMM the same 16-32
/// rows take without the flag, which keeps its route.
/// Red: KT1 (flag dropped: the GEMM is counted), KT3 (lane order swapped).
#[test]
fn lane_tier_rows_equal_the_eight_row_tier_bitwise() -> Result<()> {
    let probe = CString::new("q4k@t64").map_err(|e| Error::from_reason(e.to_string()))?;
    // SAFETY: plain query.
    if !unsafe { mlx_sys::mlx_kquant_lane_tier_available(probe.as_ptr(), 4, 17408, 5120) } {
        eprintln!("skipping: no 8-row tensor-op tier on this device");
        return Ok(());
    }
    let mut cases: Vec<(GgufTensorType, i64, i64)> = FORMATS
        .iter()
        .flat_map(|&ty| SHAPES.iter().map(move |&(n, k)| (ty, n, k)))
        .collect();
    cases.push((GgufTensorType::Q5K, 34816, HIDDEN));
    cases.push((GgufTensorType::Q6K, 248_320, HIDDEN));
    let mut seen_splits = BTreeSet::new();
    let mut ulp_histogram: BTreeMap<i32, u64> = BTreeMap::new();
    let mut mismatched = Vec::new();
    let mut compared = 0u64;
    for (ci, &(ty, n, k)) in cases.iter().enumerate() {
        let ql = projection(ty, n, k, 0x51a0 + ci as u64)?;
        let what = format!("{ty:?} N={n} K={k}");
        let x = bf16_input(&[4, 8, k], 0x61b0 + ci as u64)?;
        let mut alone = Vec::new();
        let mut splits = None;
        for i in 0..4 {
            let (out, count) = routes(|| bits(&ql.forward(&x.slice_axis(0, i, i + 1)?)?))?;
            assert_eq!(
                count("qmm_m8_nax_t64"),
                1,
                "{what}: the 8-row call is the 8-row tier"
            );
            splits = splits_of(&count);
            alone.push(out);
        }
        let splits = splits.ok_or_else(|| Error::from_reason("no split count recorded"))?;
        seen_splits.insert(splits);
        for i in 0..4 {
            assert!(
                alone[i].iter().filter(|&&b| b & 0x7fff != 0).count() * 10 > alone[i].len() * 9,
                "{what}: lane {i} alone is mostly zeros"
            );
            for j in 0..i {
                assert_ne!(
                    alone[i], alone[j],
                    "{what}: lanes {i} and {j} gave one output"
                );
            }
        }
        for lanes in 2..=4i64 {
            let xs = x.slice_axis(0, 0, lanes)?;
            let tier = if lanes == 2 {
                "qmm_m16_nax_t64"
            } else {
                "qmm_m32_nax_t64"
            };
            let (plain, count) = routes(|| bits(&ql.forward(&xs.reshape(&[lanes * 8, k])?)?))?;
            if (ty == GgufTensorType::Q6K && n >= 65536)
                || (matches!(
                    ty,
                    GgufTensorType::Q4K
                        | GgufTensorType::Q5K
                        | GgufTensorType::Q6K
                        | GgufTensorType::IQ3S
                ) && count("qmm_matrix_nax_t64") == 1)
            {
                assert_eq!(
                    count(tier),
                    1,
                    "{what}: {lanes} lanes without the flag must take {tier}"
                );
            } else {
                assert_eq!(
                    count("qmm_m16_nax_t64") + count("qmm_m32_nax_t64"),
                    0,
                    "{what}: {lanes} lanes without the flag took a row tier"
                );
                assert!(
                    count("qmm_t_nax_t64") + count("qmm_t_splitk_t64") + count("qmv_wide_t64") >= 1,
                    "{what}: {lanes} lanes without the flag left the shipped route"
                );
            }
            let mut first: Option<Vec<u16>> = None;
            for repeat in 0..3 {
                let before = lane_routes();
                let (got, count) = routes(|| bits(&ql.forward_lanes(&xs)?))?;
                assert_eq!(
                    lane_routes().0,
                    before.0 + 1,
                    "{what}: {lanes} lanes took no tier"
                );
                assert_eq!(count(tier), 1, "{what}: {lanes} lanes must take {tier}");
                assert_eq!(
                    count("qmm_t_nax_t64") + count("qmm_t_splitk_t64") + count("qmm_m8_nax_t64"),
                    0,
                    "{what}: {lanes} lanes reached another route"
                );
                assert_eq!(
                    splits_of(&count),
                    Some(splits),
                    "{what}: {lanes} lanes split unlike the 8-row call"
                );
                match &first {
                    Some(f) => assert_eq!(f, &got, "{what}: repeat {repeat} moved"),
                    None => first = Some(got.clone()),
                }
            }
            let got = first.ok_or_else(|| Error::from_reason("no tier output"))?;
            let row = (8 * n) as usize;
            let (mut worst, mut peak) = (0f32, 0f32);
            for (a, b) in got.iter().zip(&plain) {
                worst = worst.max((to_f32(*a) - to_f32(*b)).abs());
                peak = peak.max(to_f32(*b).abs());
            }
            assert!(
                worst <= 2e-2 * peak,
                "{what}: {lanes} lanes off the GEMM by {worst} of {peak}"
            );
            for i in 0..lanes as usize {
                let lane = &got[i * row..(i + 1) * row];
                compared += 1;
                if lane != alone[i].as_slice() {
                    let mut differ = 0u64;
                    for (a, b) in lane.iter().zip(&alone[i]) {
                        let d = (ordered(*a) - ordered(*b)).abs();
                        if d != 0 {
                            differ += 1;
                        }
                        *ulp_histogram.entry(d.min(16)).or_default() += 1;
                    }
                    mismatched.push(format!(
                        "{what} splits={splits} lanes={lanes} lane={i}: {differ} of {row} differ"
                    ));
                }
            }
        }
        println!("  {what} splits={splits} 2/3/4 lanes compared");
    }
    println!("split counts seen: {seen_splits:?}; lane blocks compared: {compared}");
    if !mismatched.is_empty() {
        println!("ULP histogram over mismatched lanes (16 = 16 or more): {ulp_histogram:?}");
        for m in &mismatched {
            println!("  MISMATCH {m}");
        }
    }
    assert!(
        mismatched.is_empty(),
        "{} lane blocks differ from the 8-row tier",
        mismatched.len()
    );
    Ok(())
}

/// The flag is the only way onto the 16/32-row tier for K-quants not routed to
/// Apple10+ `matrix_nax`: the same 16 rows take the shipped GEMM through
/// `forward` and the m16 tier through `forward_lanes` (`Q4K`/`Q5K`/`Q6K`/`IQ3S`
/// on Apple10+ take 8-SG `matrix_nax` for `M = 1..=32` unconditionally). Red: KT1.
#[test]
fn lane_tier_is_opt_in() -> Result<()> {
    let ql = projection(GgufTensorType::IQ4XS, 17408, HIDDEN, 0x7111)?;
    let x = bf16_input(&[2, 8, HIDDEN], 0x7112)?;
    if !ql.wave_exact(2, 8, &x)? {
        eprintln!("skipping: no 8-row tensor-op tier on this device");
        return Ok(());
    }
    let (_, plain) = routes(|| bits(&ql.forward(&x.reshape(&[16, HIDDEN])?)?))?;
    assert_eq!(plain("qmm_m16_nax_t64"), 0);
    assert_eq!(plain("qmm_t_nax_t64") + plain("qmm_t_splitk_t64"), 1);
    let (_, lanes) = routes(|| bits(&ql.forward_lanes(&x)?))?;
    assert_eq!(lanes("qmm_m16_nax_t64"), 1);
    assert_eq!(lanes("qmm_t_nax_t64") + lanes("qmm_t_splitk_t64"), 0);
    Ok(())
}

/// Q8_0 (MLX affine, 8 rows on `mlx_quantized_matmul_affine_bf16`), a
/// K-quant at 4 rows a lane and five lanes all run once per lane: each lane
/// equals its own `forward`, no tier call. Red: KT2 (stacked through one
/// `forward`).
#[test]
fn a_non_tier_projection_runs_per_lane() -> Result<()> {
    let cases = [
        (
            projection(GgufTensorType::Q8_0, 96, HIDDEN, 0x7201)?,
            [2i64, 8],
        ),
        (
            projection(GgufTensorType::Q8_0, 1024, HIDDEN, 0x7202)?,
            [3, 8],
        ),
        (
            projection(GgufTensorType::Q4K, 17408, HIDDEN, 0x7203)?,
            [2, 4],
        ),
        (
            projection(GgufTensorType::Q4K, 17408, HIDDEN, 0x7204)?,
            [5, 8],
        ),
    ];
    for (ci, (ql, [lanes, rows])) in cases.iter().enumerate() {
        let x = bf16_input(&[*lanes, *rows, HIDDEN], 0x7300 + ci as u64)?;
        let before = lane_routes();
        let got = bits(&ql.forward_lanes(&x)?)?;
        let after = lane_routes();
        assert_eq!(after.0, before.0, "case {ci}: took the tier");
        assert_eq!(after.1, before.1 + 1, "case {ci}: did not run per lane");
        let mut want = Vec::new();
        for i in 0..*lanes {
            want.extend(bits(&ql.forward(&x.slice_axis(0, i, i + 1)?)?)?);
        }
        assert_eq!(got, want, "case {ci}: a lane differs from its own forward");
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// The 27B projection shapes the cases above leave out, hostile lane inputs, and a peer of non-finite rows.

/// `(format, N)` at K = 5120 of the 27B GGUF's projection sites that
/// `SHAPES` does not hold: GDN `qkvz` merged (16384), `qkv` (10240), gate
/// `z` (6144), attention `k|v` merged (2048) and MLP `gate|up` merged (34816).
const VFY_GROUPS: [(GgufTensorType, i64); 15] = [
    (GgufTensorType::Q5K, 16384),
    (GgufTensorType::Q4K, 16384),
    (GgufTensorType::Q4K, 10240),
    (GgufTensorType::Q5K, 10240),
    (GgufTensorType::Q6K, 10240),
    (GgufTensorType::IQ4NL, 10240),
    (GgufTensorType::IQ4XS, 10240),
    (GgufTensorType::Q5K, 6144),
    (GgufTensorType::Q4K, 6144),
    (GgufTensorType::IQ4XS, 6144),
    (GgufTensorType::Q6K, 6144),
    (GgufTensorType::Q6K, 2048),
    (GgufTensorType::IQ4XS, 34816),
    (GgufTensorType::Q4K, 34816),
    (GgufTensorType::Q6K, 34816),
];

fn stack_lanes(parts: &[MxArray]) -> Result<MxArray> {
    let x = MxArray::concatenate_many(parts.iter().collect(), Some(0))?;
    x.eval();
    Ok(x)
}

/// Each lane of `x` `[lanes, 8, K]` through `forward_lanes` (2, 3 and 4
/// lanes) against its own 8-row `forward`; returns the lane blocks compared.
fn compare_lanes(ql: &QuantizedLinear, x: &MxArray, what: &str, finite: bool) -> Result<u64> {
    let total = x.shape_at(0)?;
    let n = ql.get_weight().shape_at(0)?;
    let mut alone = Vec::new();
    for i in 0..total {
        alone.push(bits(&ql.forward(&x.slice_axis(0, i, i + 1)?)?)?);
    }
    let row = (8 * n) as usize;
    let mut compared = 0;
    for lanes in 2..=total.min(4) {
        let before = lane_routes();
        let got = bits(&ql.forward_lanes(&x.slice_axis(0, 0, lanes)?)?)?;
        assert_eq!(
            lane_routes().0,
            before.0 + 1,
            "{what}: {lanes} lanes took no tier"
        );
        for i in 0..lanes as usize {
            let lane = &got[i * row..(i + 1) * row];
            if finite {
                assert!(
                    lane.iter().all(|&b| b & 0x7f80 != 0x7f80),
                    "{what}: {lanes} lanes, lane {i} holds a non-finite value"
                );
            }
            assert!(
                lane == alone[i].as_slice(),
                "{what}: {lanes} lanes, lane {i} differs from its 8-row call"
            );
            compared += 1;
        }
    }
    Ok(compared)
}

/// The 27B shapes the first test leaves out, each with four hostile lane
/// sets: every lane the same rows; lanes scaled 1000 / 0 / 0.001 / 1; lanes
/// of one repeated row; and a lane of 3e38 (non-finite outputs) beside
/// ordinary lanes. Every lane equals its own 8-row call bit for bit.
#[test]
fn lane_tier_real_groups_and_hostile_lanes() -> Result<()> {
    let probe = CString::new("q4k@t64").map_err(|e| Error::from_reason(e.to_string()))?;
    // SAFETY: plain query.
    if !unsafe { mlx_sys::mlx_kquant_lane_tier_available(probe.as_ptr(), 4, 17408, 5120) } {
        eprintln!("skipping: no 8-row tensor-op tier on this device");
        return Ok(());
    }
    let mut compared = 0u64;
    for (ci, &(ty, n)) in VFY_GROUPS.iter().enumerate() {
        let ql = projection(ty, n, HIDDEN, 0x9100 + ci as u64)?;
        let what = format!("{ty:?} N={n}");
        let base = bf16_input(&[4, 8, HIDDEN], 0x9200 + ci as u64)?;
        let lane = |i: i64| base.slice_axis(0, i, i + 1);

        // Every lane the same rows.
        let same = stack_lanes(&[lane(0)?, lane(0)?, lane(0)?, lane(0)?])?;
        compared += compare_lanes(&ql, &same, &format!("{what} equal lanes"), true)?;
        let got = bits(&ql.forward_lanes(&same)?)?;
        let row = (8 * n) as usize;
        for i in 1..4 {
            assert!(
                got[..row] == got[i * row..(i + 1) * row],
                "{what}: equal lanes gave unlike rows (lane {i})"
            );
        }

        // Unlike magnitudes, one lane of zeros.
        let scaled = stack_lanes(&[
            lane(0)?.mul_scalar(1000.0)?.astype(DType::BFloat16)?,
            lane(1)?.mul_scalar(0.0)?.astype(DType::BFloat16)?,
            lane(2)?.mul_scalar(0.001)?.astype(DType::BFloat16)?,
            lane(3)?,
        ])?;
        compared += compare_lanes(&ql, &scaled, &format!("{what} scaled lanes"), true)?;

        // One row repeated 8 times in a lane, another lane's rows reversed.
        let one = base.slice(&[0, 0, 0], &[1, 1, HIDDEN])?;
        let repeated = MxArray::concatenate_many((0..8).map(|_| &one).collect(), Some(1))?;
        let reversed: Vec<MxArray> = (0..8)
            .rev()
            .map(|r| base.slice(&[1, r, 0], &[2, r + 1, HIDDEN]))
            .collect::<Result<_>>()?;
        let reversed = MxArray::concatenate_many(reversed.iter().collect(), Some(1))?;
        let rows = stack_lanes(&[repeated, reversed, lane(2)?])?;
        compared += compare_lanes(&ql, &rows, &format!("{what} repeated rows"), true)?;

        // A lane of 3e38 (its outputs overflow) must not move its peers.
        let huge = MxArray::full(
            &[1, 8, HIDDEN],
            napi::Either::A(3.0e38),
            Some(DType::BFloat16),
        )?;
        for order in [[0usize, 1, 2], [1, 0, 2], [1, 2, 0]] {
            let parts = [huge.clone(), lane(1)?, lane(2)?];
            let x = stack_lanes(&[
                parts[order[0]].clone(),
                parts[order[1]].clone(),
                parts[order[2]].clone(),
            ])?;
            let n_lanes = 3i64;
            let got = bits(&ql.forward_lanes(&x)?)?;
            for (slot, &part) in order.iter().enumerate() {
                if part == 0 {
                    continue;
                }
                let want = bits(&ql.forward(&x.slice_axis(0, slot as i64, slot as i64 + 1)?)?)?;
                assert!(
                    got[slot * row..(slot + 1) * row] == want[..],
                    "{what}: a peer of a non-finite lane moved (order {order:?}, slot {slot}, {n_lanes} lanes)"
                );
                assert!(
                    want.iter().all(|&b| b & 0x7f80 != 0x7f80),
                    "{what}: the ordinary lane's own call is non-finite"
                );
                compared += 1;
            }
        }
        println!("  {what}: hostile lanes bit-equal");
    }
    println!("verifier lane blocks compared: {compared}");
    Ok(())
}

/// `forward_lanes` on 2, 3 and 4 lanes of rows that start 2 bytes into a
/// buffer (an offset the tensor-op tiers do not take): each lane carries the
/// bits of its own 8-row `forward` on those same rows (qmv_wide, no tier
/// dispatch), which differ from the tier's bits on the rows freshly copied.
/// Red: KT4 (the stack is copied and takes the tier).
#[test]
fn lane_tier_rows_at_an_odd_offset_run_each_lanes_own_call() -> Result<()> {
    let ql = projection(GgufTensorType::Q5K, 6144, HIDDEN, 0x9301)?;
    let probe = bf16_input(&[2, 8, HIDDEN], 0x9302)?;
    if !ql.wave_exact(2, 8, &probe)? {
        eprintln!("skipping: no 8-row tensor-op tier on this device");
        return Ok(());
    }
    let flat = bf16_input(&[4 * 8 * HIDDEN + 1], 0x9303)?;
    let x = flat
        .slice(&[1], &[4 * 8 * HIDDEN + 1])?
        .reshape(&[4, 8, HIDDEN])?;
    let (own, own_count) = routes(|| {
        (0..4)
            .map(|i| bits(&ql.forward(&x.slice_axis(0, i, i + 1)?)?))
            .collect::<Result<Vec<_>>>()
    })?;
    assert_eq!(
        own_count("qmm_m8_nax_t64"),
        0,
        "an offset lane took the tier alone"
    );
    assert_eq!(
        own_count("qmv_wide_t64"),
        4,
        "an offset lane's own route moved"
    );
    let row = (8 * 6144) as usize;
    for lanes in 2..=4i64 {
        let (got, count) = routes(|| bits(&ql.forward_lanes(&x.slice_axis(0, 0, lanes)?)?))?;
        for i in 0..lanes as usize {
            assert!(
                got[i * row..(i + 1) * row] == own[i][..],
                "{lanes} offset lanes: lane {i} differs from its own 8-row call"
            );
        }
        let tier = count("qmm_m16_nax_t64") + count("qmm_m32_nax_t64") + count("qmm_m8_nax_t64");
        assert_eq!(tier, 0, "{lanes} offset lanes took a tensor-op tier");
        assert_eq!(
            count("qmv_wide_t64"),
            lanes as u64,
            "{lanes} offset lanes: one call per lane"
        );
    }
    let fresh = x.add(&MxArray::zeros(&[1], Some(DType::BFloat16))?)?;
    fresh.eval();
    let (tiered, count) = routes(|| bits(&ql.forward_lanes(&fresh.slice_axis(0, 0, 2)?)?))?;
    assert_eq!(count("qmm_m16_nax_t64"), 1, "the fresh rows left the tier");
    let differ = tiered
        .iter()
        .zip(own[0].iter().chain(own[1].iter()))
        .filter(|(a, b)| a != b)
        .count();
    assert!(
        differ > 0,
        "the tier gave the offset rows' own bits: the test sees no route"
    );
    println!(
        "offset lanes bit-equal to their own calls; the tier on fresh rows differs in {differ} of {} values",
        tiered.len()
    );
    Ok(())
}

/// `q6k@t64` takes `qmm_m8_nax_t64` (`M = 4..=8`), `qmm_m16_nax_t64`
/// (`M = 9..=16`), and `qmm_m32_nax_t64` (`M = 17..=32`) for wide and split-K
/// shapes (including 10+ consecutive split-K dispatches exercising all 8 slots
/// of the `m8_nax_counters` ring) and matches the FP32 dequantized reference.
#[test]
fn q6k_t64_nax_row_tiers_m4_to_m32_match_cpu_reference() -> Result<()> {
    let probe = CString::new("q6k@t64").map_err(|e| Error::from_reason(e.to_string()))?;
    // SAFETY: plain query.
    if !unsafe { mlx_sys::mlx_kquant_lane_tier_available(probe.as_ptr(), 6, 20480, 2048) } {
        eprintln!("skipping: no Q6K NAX tier on this device");
        return Ok(());
    }
    let vocab_ms = [4i64, 5, 7, 8, 9, 14, 16, 21, 28, 32];
    let sub_limit_ms = [4i64, 5, 7, 8, 9];
    for (si, &(n, k, ms)) in [
        (65536i64, 2048i64, &vocab_ms[..]),
        (12288i64, HIDDEN, &sub_limit_ms[..]),
    ]
    .iter()
    .enumerate()
    {
        let ql = projection(GgufTensorType::Q6K, n, k, 0x8a10 + si as u64)?;
        let w_f32 = ql.dequantized_weight()?.astype(DType::Float32)?;
        let w_t = w_f32.transpose(None)?;
        w_t.eval();
        // Keep first 32 output rows on CPU for an explicit scalar CPU FP32 dot check.
        let spot_cols = 32usize;
        let w_spot = w_f32.slice_axis(0, 0, spot_cols as i64)?.to_float32()?;

        let x_all = bf16_input(&[32, k], 0x8b20 + si as u64)?;
        let x_all_f32 = x_all.astype(DType::Float32)?;
        let ref_all_f32 = x_all_f32.matmul(&w_t)?;
        let ref_all = ref_all_f32.to_float32()?;
        let x_all_cpu = x_all_f32.to_float32()?;

        for &m in ms {
            let x_m = x_all.slice_axis(0, 0, m)?;
            x_m.eval();
            if n >= 65536 {
                assert!(
                    !ql.store_epilogue_route(m, k)?,
                    "Q6K large-vocab N={n} K={k} M={m} must decline GEMM store epilogue when routing to NAX row tier"
                );
            }
            let expected_tier = if m <= 8 {
                "qmm_m8_nax_t64"
            } else if m <= 16 {
                "qmm_m16_nax_t64"
            } else {
                "qmm_m32_nax_t64"
            };
            let (got_bits, count) = routes(|| bits(&ql.forward(&x_m)?))?;
            assert_eq!(
                count(expected_tier),
                1,
                "Q6K N={n} K={k} M={m}: expected {expected_tier}"
            );
            assert_eq!(
                count("qmm_t_nax_t64") + count("qmm_t_splitk_t64") + count("qmv_wide_t64"),
                0,
                "Q6K N={n} K={k} M={m}: unexpectedly fell back off NAX row tier"
            );
            let total = (m * n) as usize;
            assert_eq!(got_bits.len(), total);
            let mut worst = 0.0f32;
            let mut peak = 0.0f32;
            for (idx, &b) in got_bits.iter().enumerate() {
                assert_ne!(
                    b & 0x7f80,
                    0x7f80,
                    "Q6K N={n} K={k} M={m}: non-finite output at {idx}"
                );
                let g = to_f32(b);
                let r = ref_all[idx];
                worst = worst.max((g - r).abs());
                peak = peak.max(r.abs());
            }
            assert!(
                peak > 0.0,
                "Q6K N={n} K={k} M={m}: reference output unexpectedly zero"
            );
            assert!(
                worst <= 2.5e-2 * peak,
                "Q6K N={n} K={k} M={m}: max_abs_err={worst} exceeds 2.5% of peak={peak}"
            );

            // Explicit scalar CPU FP32 reference check on the first 32 columns of every row.
            let ku = k as usize;
            let nu = n as usize;
            for row in 0..m as usize {
                let x_row = &x_all_cpu[row * ku..(row + 1) * ku];
                for col in 0..spot_cols {
                    let w_row = &w_spot[col * ku..(col + 1) * ku];
                    let mut acc = 0.0f32;
                    for kk in 0..ku {
                        acc += x_row[kk] * w_row[kk];
                    }
                    let got_val = to_f32(got_bits[row * nu + col]);
                    let diff = (got_val - acc).abs();
                    assert!(
                        diff <= 2.5e-2 * peak,
                        "Q6K N={n} K={k} M={m} row={row} col={col}: got={got_val} cpu_ref={acc} diff={diff} peak={peak}"
                    );
                }
            }
        }
    }
    Ok(())
}

/// Large-vocab `q4k@t64` (`N >= 65536`) routes `M = 4..=32` onto the
/// `m8/m16/m32` NAX row tiers ahead of `qmm_splitk` (matching `q6k@t64`),
/// ragged `M = 12..=32` `q4k@t64` (`N >= 2048`) stays on Metal 4 NAX
/// `qmm_t_nax_t64` rather than dropping onto non-NAX `qmm_t_splitk_t64`, and
/// `QuantizedLinear::lane_tier_holds` caches across repeated calls and
/// invalidates cleanly on mutation (`set_bias`).
#[test]
fn q4k_t64_large_vocab_row_tiers_ragged_nax_and_lane_tier_cache() -> Result<()> {
    let probe = CString::new("q4k@t64").map_err(|e| Error::from_reason(e.to_string()))?;
    // SAFETY: plain query.
    if !unsafe { mlx_sys::mlx_kquant_lane_tier_available(probe.as_ptr(), 4, 65536, 2048) } {
        eprintln!("skipping: no Q4K NAX tier on this device");
        return Ok(());
    }

    // 1. Large-vocab Q4_K (`N = 65536, K = 2048`): M = 4..=32 hits m8/m16/m32 NAX.
    {
        let (n, k) = (65536i64, 2048i64);
        let ql = projection(GgufTensorType::Q4K, n, k, 0xA410)?;
        let w_t = ql
            .dequantized_weight()?
            .astype(DType::Float32)?
            .transpose(None)?;
        w_t.eval();

        let x_all = bf16_input(&[32, k], 0xA411)?;
        let ref_all = x_all.astype(DType::Float32)?.matmul(&w_t)?.to_float32()?;

        for m in [4i64, 7, 8, 9, 16, 24, 32] {
            let x_m = x_all.slice_axis(0, 0, m)?;
            x_m.eval();
            assert!(
                !ql.store_epilogue_route(m, k)?,
                "Q4K large-vocab N={n} K={k} M={m} must decline GEMM store epilogue when taking NAX row tier"
            );
            let expected_tier = if m <= 8 {
                "qmm_m8_nax_t64"
            } else if m <= 16 {
                "qmm_m16_nax_t64"
            } else {
                "qmm_m32_nax_t64"
            };
            let (got_bits, count) = routes(|| bits(&ql.forward(&x_m)?))?;
            assert_eq!(
                count(expected_tier),
                1,
                "Q4K N={n} K={k} M={m}: expected {expected_tier}"
            );
            assert_eq!(
                count("qmm_t_nax_t64") + count("qmm_t_splitk_t64") + count("qmv_wide_t64"),
                0,
                "Q4K N={n} K={k} M={m}: fell off NAX row tier"
            );
            assert_eq!(splits_of(&count), Some(1));
            let (mut worst, mut peak) = (0.0f32, 0.0f32);
            for (idx, &b) in got_bits.iter().enumerate() {
                assert_ne!(b & 0x7f80, 0x7f80, "Q4K N={n} M={m}: non-finite at {idx}");
                let g = to_f32(b);
                let r = ref_all[idx];
                worst = worst.max((g - r).abs());
                peak = peak.max(r.abs());
            }
            assert!(peak > 0.0);
            assert!(
                worst <= 2.5e-2 * peak,
                "Q4K N={n} K={k} M={m}: worst={worst} > 2.5% of peak={peak}"
            );
        }
    }

    // 2. Ragged Q4_K (`N = 6656, K = 4096`, Muse-Glimmer o_proj): M = 13, 17, 25 stay on NAX.
    {
        let (n, k) = (6656i64, 4096i64);
        let mut ql = projection(GgufTensorType::Q4K, n, k, 0xA420)?;
        let w_t = ql
            .dequantized_weight()?
            .astype(DType::Float32)?
            .transpose(None)?;
        w_t.eval();

        let x_all = bf16_input(&[25, k], 0xA421)?;
        let ref_all = x_all.astype(DType::Float32)?.matmul(&w_t)?.to_float32()?;

        for m in [13i64, 17, 25] {
            let x_m = x_all.slice_axis(0, 0, m)?;
            x_m.eval();
            let (got_bits, count) = routes(|| bits(&ql.forward(&x_m)?))?;
            if unsafe { mlx_sys::mlx_kquant_q4k_matrix_nax_supported() } {
                let expected_tier = if m <= 16 {
                    "qmm_m16_nax_t64"
                } else {
                    "qmm_m32_nax_t64"
                };
                assert_eq!(
                    count("qmm_matrix_nax_t64"),
                    1,
                    "Q4K ragged N={n} K={k} M={m} must take Apple10+ MatmulLaneQuads qmm_matrix_nax_t64"
                );
                assert_eq!(
                    count(expected_tier),
                    1,
                    "Q4K ragged N={n} K={k} M={m} must take {expected_tier}"
                );
            } else {
                assert_eq!(
                    count("qmm_t_nax_t64"),
                    1,
                    "Q4K ragged N={n} K={k} M={m} must take Metal 4 NAX qmm_t_nax_t64"
                );
            }
            assert_eq!(
                count("qmm_t_splitk_t64"),
                0,
                "Q4K ragged N={n} K={k} M={m} must not drop off NAX onto qmm_t_splitk_t64"
            );
            let (mut worst, mut peak) = (0.0f32, 0.0f32);
            for (idx, &b) in got_bits.iter().enumerate() {
                assert_ne!(b & 0x7f80, 0x7f80, "Q4K ragged M={m}: non-finite at {idx}");
                let g = to_f32(b);
                let r = ref_all[idx];
                worst = worst.max((g - r).abs());
                peak = peak.max(r.abs());
            }
            assert!(peak > 0.0);
            assert!(
                worst <= 3e-2 * peak,
                "Q4K ragged N={n} K={k} M={m}: worst={worst} > 3% of peak={peak}"
            );
        }

        // 3. `lane_tier_holds` cache hit + invalidation on mutation.
        assert!(ql.lane_tier_holds(k)?);
        assert!(ql.lane_tier_holds(k)?);
        ql.set_bias(Some(MxArray::zeros(&[n], Some(DType::BFloat16))?));
        assert!(!ql.lane_tier_holds(k)?);
        ql.set_bias(None);
        assert!(ql.lane_tier_holds(k)?);
    }

    Ok(())
}

/// Apple10+ MatmulLaneQuads `q4k@t64` (`M = 3..=32`) and uniform-subblock
/// compacted `q4ku` (`M = 1..=32`) verify BF16 + direct FP32 (`try_q4k_head_f32`)
/// accuracy and exact lane-count bitwise invariance across 1..=4 lanes.
#[test]
fn q4k_matrix_nax_m3_to_m32_and_f32_head_match_reference() -> Result<()> {
    if !unsafe { mlx_sys::mlx_kquant_q4k_matrix_nax_supported() } {
        eprintln!("skipping: Apple10+ Q4K MatmulLaneQuads kernels unavailable on this device");
        return Ok(());
    }
    let (n, k) = (4096i64, 2048i64);
    let ql = projection(GgufTensorType::Q4K, n, k, 0xB410)?;
    assert!(!ql.is_q4k_uniform(), "random Q4K fixture must not compact");
    let w_t = ql
        .dequantized_weight()?
        .astype(DType::Float32)?
        .transpose(None)?;
    w_t.eval();

    let x_all = bf16_input(&[32, k], 0xB411)?;
    let ref_all = x_all.astype(DType::Float32)?.matmul(&w_t)?.to_float32()?;

    for m in [3i64, 7, 9, 16, 17, 24, 32] {
        let x_m = x_all.slice_axis(0, 0, m)?;
        x_m.eval();
        assert!(
            !ql.store_epilogue_route(m, k)?,
            "Q4K Apple10+ M={m} must decline BF16 GEMM store epilogue"
        );
        let expected_tier = if m <= 8 {
            "qmm_m8_nax_t64"
        } else if m <= 16 {
            "qmm_m16_nax_t64"
        } else {
            "qmm_m32_nax_t64"
        };
        let (got_bits, count) = routes(|| bits(&ql.forward(&x_m)?))?;
        assert_eq!(count("qmm_matrix_nax_t64"), 1, "Q4K M={m}");
        assert_eq!(
            count(expected_tier),
            1,
            "Q4K M={m}: expected {expected_tier}"
        );
        assert_eq!(
            splits_of(&count),
            Some(1),
            "Q4K N=4096 M={m} must run splits=1"
        );

        let f32_out = ql
            .try_q4k_head_f32(&x_m)?
            .expect("Q4K try_q4k_head_f32 must succeed for M=3..=32");
        assert_eq!(f32_out.dtype()?, DType::Float32);
        let got_f32 = f32_out.to_float32()?;

        let (mut worst_bf16, mut worst_f32, mut peak) = (0.0f32, 0.0f32, 0.0f32);
        for (idx, (&b, &f)) in got_bits.iter().zip(got_f32.iter()).enumerate() {
            assert_ne!(b & 0x7f80, 0x7f80, "Q4K M={m}: non-finite bf16 at {idx}");
            assert!(f.is_finite(), "Q4K M={m}: non-finite f32 at {idx}");
            let r = ref_all[idx];
            worst_bf16 = worst_bf16.max((to_f32(b) - r).abs());
            worst_f32 = worst_f32.max((f - r).abs());
            peak = peak.max(r.abs());
        }
        assert!(peak > 0.0);
        assert!(
            worst_bf16 <= 2.5e-2 * peak,
            "Q4K bf16 M={m}: worst={worst_bf16} peak={peak}"
        );
        assert!(
            worst_f32 <= 2e-2 * peak,
            "Q4K f32 M={m}: worst={worst_f32} peak={peak}"
        );
    }

    Ok(())
}

/// Non-uniform `q4k@t64` and `iq3s@t64` fused `UpWithGate SwiGLU` 8-SG
/// `matrix_nax` decode kernels (`M = 1..=32`, BF16) match
/// `Activations::swiglu_compiled(&gate, &up_proj.forward(&x))` 0-ULP across
/// Muse-Glimmer (`N = 19968, K = 6656`), `N = 4096, K = 6656`, and split-K
/// (`N = 1024, K = 6656`) shapes, handle hostile BF16 gate patterns, decline
/// the `Q4_K` `M = 8, N = 2048, K = 4096` register-output exception and odd
/// offsets, and fuse inside unmerged `MLPVariant::{forward,
/// forward_store_residual, forward_lanes}` with 0-ULP lane invariance.
#[test]
fn q4k_and_iq3s_matrix_nax_up_with_gate_swiglu_zero_ulp() -> Result<()> {
    use mlx_core::nn::Activations;

    // SAFETY: static NUL-terminated mode strings, read-only capability queries.
    let q4k_ready = unsafe { mlx_sys::mlx_kquant_matrix_swiglu_supported(c"q4k@t64".as_ptr()) };
    let iq3s_ready = unsafe { mlx_sys::mlx_kquant_matrix_swiglu_supported(c"iq3s@t64".as_ptr()) };
    if !q4k_ready || !iq3s_ready {
        eprintln!(
            "skipping: Apple10+ non-uniform Q4K/IQ3S matrix_nax SwiGLU unavailable \
             (q4k={q4k_ready}, iq3s={iq3s_ready})"
        );
        return Ok(());
    }

    let assert_bf16_exact = |got: &[u16], want: &[u16], label: &str| {
        assert_eq!(got.len(), want.len(), "{label}: len mismatch");
        let is_nan = |b: u16| (b & 0x7f80) == 0x7f80 && (b & 0x007f) != 0;
        let mut mismatches = 0usize;
        let mut first = None;
        for (idx, (&g, &w)) in got.iter().zip(want.iter()).enumerate() {
            if g != w && !(is_nan(g) && is_nan(w)) {
                mismatches += 1;
                if first.is_none() {
                    first = Some((idx, g, w));
                }
            }
        }
        assert_eq!(
            mismatches,
            0,
            "{label}: {mismatches}/{} elements differ (first={first:?})",
            got.len()
        );
    };

    // 1. Direct `try_store_epilogue(Swiglu)` parity + dispatch counters across
    //    `M = 1, 2, 4, 8, 16, 32` for both non-uniform Q4_K and IQ3_S across
    //    Muse-Glimmer (`N = 19968, K = 6656`), `N = 4096, K = 6656`, and
    //    split-K (`N = 1024, K = 6656`).
    let shapes = [(19968i64, 6656i64), (4096, 6656), (1024, 6656)];
    let formats = [
        (
            GgufTensorType::Q4K,
            "q4k",
            "qmm_matrix_nax_t64_swiglu",
            "qmm_matrix_nax_t64_col_swiglu",
            "qmm_matrix_nax_t64_swiglu_mat",
        ),
        (
            GgufTensorType::IQ3S,
            "iq3s",
            "iq3s_matrix_nax_t64_swiglu",
            "iq3s_matrix_nax_t64_col_swiglu",
            "iq3s_matrix_nax_t64_swiglu_mat",
        ),
    ];

    for (fi, &(ty, tag, fam_any, fam_col, fam_mat)) in formats.iter().enumerate() {
        for (si, &(n, k)) in shapes.iter().enumerate() {
            let seed_base = 0xD100 + (fi as u64) * 0x100 + (si as u64) * 0x20;
            let up = projection(ty, n, k, seed_base)?;
            assert!(
                !up.is_q4k_uniform(),
                "{tag} N={n} K={k}: fixture must be non-uniform"
            );
            let x_all = bf16_input(&[1, 32, k], seed_base + 1)?;
            let gate_all = bf16_input(&[1, 32, n], seed_base + 2)?;

            for m in [1i64, 2, 4, 8, 16, 32] {
                let xm = x_all.slice_axis(1, 0, m)?;
                let gm = gate_all.slice_axis(1, 0, m)?;
                xm.eval();
                gm.eval();

                assert!(
                    !up.store_epilogue_route(m, k)?,
                    "{tag} N={n} K={k} M={m}: GEMM store_epilogue_route must stay false"
                );
                assert!(
                    up.swiglu_store_epilogue_route(m, k)?,
                    "{tag} N={n} K={k} M={m}: swiglu_store_epilogue_route must be true"
                );

                let up_plain = up.forward(&xm)?;
                let want = Activations::swiglu_compiled(&gm, &up_plain)?;
                let want_bits = bits(&want)?;

                let (got_bits, count) = routes(|| {
                    let out = up
                        .try_store_epilogue(&xm, &gm, StoreEpilogue::Swiglu)?
                        .ok_or_else(|| {
                            Error::from_reason(format!(
                                "{tag} N={n} K={k} M={m}: UpWithGate SwiGLU declined"
                            ))
                        })?;
                    bits(&out)
                })?;

                assert_eq!(count(fam_any), 1, "{tag} N={n} K={k} M={m}: {fam_any}");
                let expected_sub = if m <= 2 { fam_col } else { fam_mat };
                assert_eq!(
                    count(expected_sub),
                    1,
                    "{tag} N={n} K={k} M={m}: expected {expected_sub}"
                );
                if n == 1024 && unsafe { mlx_sys::mlx_gpu_core_count() } >= 16 {
                    let sp = splits_of(&count).unwrap_or(0);
                    assert!(
                        sp > 1,
                        "{tag} N={n} K={k} M={m}: expected split-K > 1, got {sp}"
                    );
                }
                assert_bf16_exact(&got_bits, &want_bits, &format!("{tag} N={n} K={k} M={m}"));
            }
        }
    }

    // 2. Hostile BF16 gate patterns (all 65,536 BF16 bit patterns tiled across
    //    `[1, 32, 2048]`, covering +/-0, subnormals, +/-inf, NaN) at M = 1, 2, 16, 32.
    {
        let (n, k) = (2048i64, 512i64);
        let all_u16: Vec<u16> = (0u32..65536).map(|v| v as u16).collect();
        let hostile_gate = MxArray::from_bfloat16(&all_u16, &[1, 32, n])?;
        hostile_gate.eval();
        let x_all = bf16_input(&[1, 32, k], 0xD500)?;
        for (ty, tag) in [(GgufTensorType::Q4K, "q4k"), (GgufTensorType::IQ3S, "iq3s")] {
            let up = projection(ty, n, k, 0xD510 + (ty as u64))?;
            for m in [1i64, 2, 16, 32] {
                let xm = x_all.slice_axis(1, 0, m)?;
                let gm = hostile_gate.slice_axis(1, 0, m)?;
                xm.eval();
                gm.eval();
                let want = Activations::swiglu_compiled(&gm, &up.forward(&xm)?)?;
                let got = up
                    .try_store_epilogue(&xm, &gm, StoreEpilogue::Swiglu)?
                    .expect("hostile gate UpWithGate SwiGLU must succeed");
                assert_bf16_exact(&bits(&got)?, &bits(&want)?, &format!("hostile {tag} M={m}"));
            }
        }
    }

    // 3. Guard checks: Q4_K `M = 8, N = 2048, K = 4096` register-output exception
    //    and non-8B-aligned row-contiguous `x` decline cleanly.
    {
        let q4k_exc = projection(GgufTensorType::Q4K, 2048, 4096, 0xD600)?;
        let x8 = bf16_input(&[1, 8, 4096], 0xD601)?;
        let g8 = bf16_input(&[1, 8, 2048], 0xD602)?;
        assert!(
            !q4k_exc.swiglu_store_epilogue_route(8, 4096)?,
            "Q4_K M=8 N=2048 K=4096 must decline swiglu_store_epilogue_route"
        );
        assert!(
            q4k_exc
                .try_store_epilogue(&x8, &g8, StoreEpilogue::Swiglu)?
                .is_none(),
            "Q4_K M=8 N=2048 K=4096 must decline try_store_epilogue"
        );

        let flat = bf16_input(&[8 * 512 + 1], 0xD603)?;
        let x_odd = flat.slice(&[1], &[8 * 512 + 1])?.reshape(&[1, 8, 512])?;
        x_odd.eval();
        let g_odd = bf16_input(&[1, 8, 512], 0xD604)?;
        for (ty, tag) in [(GgufTensorType::Q4K, "q4k"), (GgufTensorType::IQ3S, "iq3s")] {
            let up = projection(ty, 512, 512, 0xD610 + (ty as u64))?;
            assert!(
                up.try_store_epilogue(&x_odd, &g_odd, StoreEpilogue::Swiglu)?
                    .is_none(),
                "{tag}: odd-offset x must decline matrix_nax UpWithGate SwiGLU"
            );
        }
    }

    // 4. Unmerged mixed-quant `MLPVariant::Quantized` (`gate_up = None`) fuses
    //    `up_proj(x) * silu(gate)` in `forward`, `forward_store_residual`, and
    //    `forward_lanes` (`lanes = 2..=4`) with 0-ULP match and lane invariance.
    for &(gate_ty, up_ty, down_ty, fam_any, tag, seed) in &[
        (
            GgufTensorType::Q5K,
            GgufTensorType::Q4K,
            GgufTensorType::Q4K,
            "qmm_matrix_nax_t64_swiglu",
            "q5k_q4k",
            0xD700u64,
        ),
        (
            GgufTensorType::Q4K,
            GgufTensorType::IQ3S,
            GgufTensorType::Q4K,
            "iq3s_matrix_nax_t64_swiglu",
            "q4k_iq3s",
            0xD800u64,
        ),
    ] {
        let (h, inter) = (512i64, 1024i64);
        let gate_ref = projection(gate_ty, inter, h, seed)?;
        let up_ref = projection(up_ty, inter, h, seed + 1)?;
        let down_ref = projection(down_ty, h, inter, seed + 2)?;
        let mut mlp = MLPVariant::Quantized {
            gate_proj: projection(gate_ty, inter, h, seed)?,
            up_proj: projection(up_ty, inter, h, seed + 1)?,
            down_proj: projection(down_ty, h, inter, seed + 2)?,
            gate_up: None,
        };
        mlp.finalize_gate_up()?;
        assert!(
            matches!(mlp, MLPVariant::Quantized { gate_up: None, .. }),
            "{tag}: mixed-quant gate/up must stay unmerged"
        );

        let x_all = bf16_input(&[1, 32, h], seed + 3)?;
        let res_all = bf16_input(&[1, 32, h], seed + 4)?;
        for m in [1i64, 2, 4, 8, 16, 32] {
            let xm = x_all.slice_axis(1, 0, m)?;
            let rm = res_all.slice_axis(1, 0, m)?;
            xm.eval();
            rm.eval();

            let ref_act =
                Activations::swiglu_compiled(&gate_ref.forward(&xm)?, &up_ref.forward(&xm)?)?;
            let ref_out = down_ref.forward(&ref_act)?;
            let ref_res = rm.add(&ref_out)?;

            let (got_fwd, cnt_fwd) = routes(|| bits(&mlp.forward(&xm)?))?;
            assert_eq!(cnt_fwd(fam_any), 1, "{tag} MLP::forward M={m}: {fam_any}");
            assert_bf16_exact(
                &got_fwd,
                &bits(&ref_out)?,
                &format!("{tag} MLP::forward M={m}"),
            );

            let (got_res, cnt_res) = routes(|| bits(&mlp.forward_store_residual(&xm, &rm)?))?;
            assert_eq!(
                cnt_res(fam_any),
                1,
                "{tag} MLP::forward_store_residual M={m}: {fam_any}"
            );
            assert_bf16_exact(
                &got_res,
                &bits(&ref_res)?,
                &format!("{tag} MLP::forward_store_residual M={m}"),
            );
        }

        // Multi-lane `forward_lanes` bit-exact invariance across 2..=4 lanes.
        let x_lanes = bf16_input(&[4, 8, h], seed + 5)?;
        let mut solo = Vec::with_capacity(4);
        for l in 0..4i64 {
            solo.push(bits(&mlp.forward(&x_lanes.slice_axis(0, l, l + 1)?)?)?);
        }
        let stride = (8 * h) as usize;
        for lanes in 2..=4i64 {
            let xl = x_lanes.slice_axis(0, 0, lanes)?;
            let (got, cnt) = routes(|| bits(&mlp.forward_lanes(&xl)?))?;
            assert_eq!(
                cnt(fam_any),
                1,
                "{tag} MLP::forward_lanes lanes={lanes}: {fam_any}"
            );
            for l in 0..lanes as usize {
                assert_bf16_exact(
                    &got[l * stride..(l + 1) * stride],
                    &solo[l],
                    &format!("{tag} MLP::forward_lanes lanes={lanes} lane={l}"),
                );
            }
        }
    }

    Ok(())
}

fn uniform_q4k_projection(n: i64, k: i64, seed: u64) -> Result<QuantizedLinear> {
    let format = GgufTensorType::Q4K
        .k_quant_format()
        .ok_or_else(|| Error::from_reason("Q4K format missing"))?;
    let payload = fixture_payload(GgufTensorType::Q4K, (n * k) as usize, seed);
    let mut arrays = repack_kquant(format, &payload, n as usize, k as usize)?;
    // Force all 8 sub-blocks of every 256-elem super-block to share sub-block 0's (sc, m)
    // so `try_compact_q4k_uniform` losslessly compacts into `q4ku@t64`.
    if let KQuantScales::Unsigned(ref mut sc) = arrays.scales {
        for sb in sc.as_chunks_mut::<16>().0 {
            let sc0 = sb[0];
            let m0 = sb[1];
            for sub in 1..8 {
                sb[sub * 2] = sc0;
                sb[sub * 2 + 1] = m0;
            }
        }
    }
    let ku = k as usize;
    let weight = MxArray::from_uint32(&arrays.weight, &[n, format.weight_cols(ku) as i64])?;
    let shape = [n, format.scales_cols(ku) as i64];
    let scales = match &arrays.scales {
        KQuantScales::Unsigned(v) => MxArray::from_uint8(v, &shape)?,
        KQuantScales::Signed(_) => unreachable!("Q4K scales are unsigned"),
    };
    let biases = MxArray::from_float16(&arrays.biases, &[n, format.biases_cols(ku) as i64])?;
    let params = HashMap::from([
        ("p.weight".to_string(), weight),
        ("p.scales".to_string(), scales),
        ("p.biases".to_string(), biases),
    ]);
    let mut tiled = Vec::new();
    let mode = parse_mode_str(Some("q4k")).ok_or_else(|| Error::from_reason("no q4k mode"))?;
    let mut ql = try_build_kquant_quantized_linear_tiled(
        &params,
        "p",
        mode,
        KQuantLayout::RowMajor,
        "qwen3_5",
        &mut tiled,
    )?
    .ok_or_else(|| Error::from_reason("uniform Q4K build returned None"))?;
    if !ql.is_q4k_uniform() {
        let compacted = ql.try_compact_q4k_uniform()?;
        assert!(compacted, "uniform Q4K fixture must compact to q4ku@t64");
    }
    assert!(ql.is_q4k_uniform(), "compacted Q4K fixture must be uniform");
    ql.eval_packed_arrays("uniform q4k test")?;
    Ok(ql)
}

fn a4g64_tiled_projection(n: i64, k: i64, seed: u64) -> Result<QuantizedLinear> {
    let mut state = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut next_u32 = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state >> 16) as u32
    };
    let words: Vec<u32> = (0..(n * (k / 8)) as usize).map(|_| next_u32()).collect();
    let groups = (n * (k / 64)) as usize;
    let f32_to_bf16 = |v: f32| -> u16 { (v.to_bits() >> 16) as u16 };
    let scales: Vec<u16> = (0..groups)
        .map(|_| {
            let u = (next_u32() & 0xFFFF) as f32 / 65535.0;
            f32_to_bf16(0.01 + 0.04 * u)
        })
        .collect();
    let biases: Vec<u16> = (0..groups)
        .map(|_| {
            let u = (next_u32() & 0xFFFF) as f32 / 65535.0;
            f32_to_bf16((u - 0.5) * 0.2)
        })
        .collect();
    let mut ql = QuantizedLinear::new(
        MxArray::from_uint32(&words, &[n, k / 8])?,
        MxArray::from_bfloat16(&scales, &[n, k / 64])?,
        Some(MxArray::from_bfloat16(&biases, &[n, k / 64])?),
        None,
        64,
        4,
        DEFAULT_QUANT_MODE.to_string(),
    );
    let tiled = ql.tile_kquant_layout_any_shape()?;
    assert!(tiled, "a4g64 fixture must tile to a4g64@t64");
    assert_eq!(ql.mode(), "a4g64@t64");
    ql.eval_packed_arrays("a4g64 tiled test")?;
    Ok(ql)
}

/// Fused single-dispatch stacked `gate|up` SwiGLU (`silu(gate) * up`) 8-SG
/// `matrix_nax` decode kernels for `Q4_K`, uniform `Q4_KU`, `IQ3_S`, and
/// `A4G64`:
/// - 0-ULP BF16 parity against `merged.forward(x) + Activations::swiglu_from_stacked`
///   across `M = 1, 2, 4, 8, 16, 24, 32` (plus `M = 48` multi-row-group for `Q4_KU`),
///   both on exact Muse-Glimmer shape (`N_half = 19968, K = 6656`) and split-K
///   (`N_half = 1024, K = 6656`).
/// - Hostile BF16 inputs (zeros, subnormals, huge/tiny scales, +/-inf, NaN).
/// - Clean decline on `Q4_K` `M = 8, N_full = 2048, K = 4096`, odd-offset `x`,
///   and default `A4G64` `M = 2..=7`.
/// - Single stacked dispatch + 0-ULP lane invariance across 1..=4 lanes in
///   merged `MLPVariant::{forward, forward_store_residual, forward_lanes}` and
///   `DFlash2Mlp::gated` (`a4g64@t64`).
#[test]
fn kquant_matrix_nax_swiglu_stacked_zero_ulp_and_lane_invariance() -> Result<()> {
    use mlx_core::models::qwen3_5::dflash2::DFlash2Mlp;
    use mlx_core::nn::Activations;

    // SAFETY: static NUL-terminated mode strings, read-only capability queries.
    let q4k_ok =
        unsafe { mlx_sys::mlx_kquant_matrix_swiglu_stacked_supported(c"q4k@t64".as_ptr()) };
    let iq3s_ok =
        unsafe { mlx_sys::mlx_kquant_matrix_swiglu_stacked_supported(c"iq3s@t64".as_ptr()) };
    let a4g64_ok =
        unsafe { mlx_sys::mlx_kquant_matrix_swiglu_stacked_supported(c"a4g64@t64".as_ptr()) };
    if !q4k_ok || !iq3s_ok || !a4g64_ok {
        eprintln!(
            "skipping: Apple10+ stacked gate|up SwiGLU unavailable \
             (q4k={q4k_ok}, iq3s={iq3s_ok}, a4g64={a4g64_ok})"
        );
        return Ok(());
    }

    let assert_bf16_exact = |got: &[u16], want: &[u16], label: &str| {
        assert_eq!(got.len(), want.len(), "{label}: len mismatch");
        let is_nan = |b: u16| (b & 0x7f80) == 0x7f80 && (b & 0x007f) != 0;
        let mut mismatches = 0usize;
        let mut first = None;
        for (idx, (&g, &w)) in got.iter().zip(want.iter()).enumerate() {
            if g != w && !(is_nan(g) && is_nan(w)) {
                mismatches += 1;
                if first.is_none() {
                    first = Some((idx, g, w));
                }
            }
        }
        assert_eq!(
            mismatches,
            0,
            "{label}: {mismatches}/{} elements differ (first={first:?})",
            got.len()
        );
    };

    #[derive(Clone, Copy)]
    enum Kind {
        Q4K,
        Q4KU,
        IQ3S,
        A4G64,
    }
    let build_merged = |kind: Kind, n_half: i64, k: i64, seed: u64| -> Result<QuantizedLinear> {
        let n_full = n_half * 2;
        match kind {
            Kind::Q4K => projection(GgufTensorType::Q4K, n_full, k, seed),
            Kind::Q4KU => uniform_q4k_projection(n_full, k, seed),
            Kind::IQ3S => projection(GgufTensorType::IQ3S, n_full, k, seed),
            Kind::A4G64 => a4g64_tiled_projection(n_full, k, seed),
        }
    };

    let cases = [
        (
            Kind::Q4K,
            "q4k",
            "qmm_matrix_nax_t64_swiglu_stacked",
            "qmm_matrix_nax_t64_col_swiglu_stacked",
            "qmm_matrix_nax_t64_swiglu_stacked_mat",
        ),
        (
            Kind::Q4KU,
            "q4ku",
            "qmm_matrix_nax_t64_u_swiglu_stacked",
            "qmm_matrix_nax_t64_u_col_swiglu_stacked",
            "qmm_matrix_nax_t64_u_swiglu_stacked_mat",
        ),
        (
            Kind::IQ3S,
            "iq3s",
            "iq3s_matrix_nax_t64_swiglu_stacked",
            "iq3s_matrix_nax_t64_col_swiglu_stacked",
            "iq3s_matrix_nax_t64_swiglu_stacked_mat",
        ),
        (
            Kind::A4G64,
            "a4g64",
            "a4g64_matrix_nax_t64_swiglu_stacked",
            "a4g64_matrix_nax_t64_col_swiglu_stacked",
            "a4g64_matrix_nax_t64_swiglu_stacked_mat",
        ),
    ];

    // 1. Direct `try_metal_kquant_swiglu_stacked` 0-ULP parity across exact
    //    Muse-Glimmer (`N_half = 19968, K = 6656`) and split-K
    //    (`N_half = 1024, K = 6656`) shapes.
    let cores = unsafe { mlx_sys::mlx_gpu_core_count() };
    for (ci, &(kind, tag, fam_any, fam_col, fam_mat)) in cases.iter().enumerate() {
        for (si, &(n_half, k)) in [(19968i64, 6656i64), (1024, 6656)].iter().enumerate() {
            let seed = 0xE100 + (ci as u64) * 0x100 + (si as u64) * 0x20;
            let merged = build_merged(kind, n_half, k, seed)?;
            let max_m = if matches!(kind, Kind::Q4KU) && n_half == 1024 {
                48
            } else {
                32
            };
            let x_all = bf16_input(&[1, max_m, k], seed + 1)?;
            let ms: &[i64] = if max_m == 48 {
                &[1, 2, 4, 8, 16, 24, 32, 48]
            } else {
                &[1, 2, 4, 8, 16, 24, 32]
            };

            for &m in ms {
                let xm = x_all.slice_axis(1, 0, m)?;
                xm.eval();

                // A4G64 default policy: M = 2..=32 requires `(N_full / 32) >= cores`.
                if matches!(kind, Kind::A4G64) && m >= 2 && ((n_half * 2) / 32) < cores as i64 {
                    assert!(
                        merged
                            .try_metal_kquant_swiglu_stacked(&xm, n_half)?
                            .is_none(),
                        "{tag} N_half={n_half} M={m}: A4G64 must decline when (N_full/32) < cores"
                    );
                    continue;
                }
                // IQ3_S declines M > 16 (unfused is faster on M5 Max at M = 17..=32),
                // and split-K (`have = (N_full / 32) * 4608 < cores * 8400`, e.g.
                // `N_half = 1024, K = 6656` on >= 36-core GPUs) declines 17 <= M <= 32
                // so `m32` stays spill-free (`HasSplitK = false`).
                let expects_split =
                    n_half == 1024 && ((n_half * 2) / 32) * 4608 < (cores as i64) * 8400;
                if (matches!(kind, Kind::IQ3S) && m > 16)
                    || (expects_split && (17..=32).contains(&m))
                {
                    assert!(
                        merged
                            .try_metal_kquant_swiglu_stacked(&xm, n_half)?
                            .is_none(),
                        "{tag} N_half={n_half} M={m}: expected clean decline"
                    );
                    continue;
                }

                let want = Activations::swiglu_from_stacked(&merged.forward(&xm)?)?;
                let want_bits = bits(&want)?;

                let (got_bits, count) = routes(|| {
                    let out = merged
                        .try_metal_kquant_swiglu_stacked(&xm, n_half)?
                        .ok_or_else(|| {
                            Error::from_reason(format!(
                                "{tag} N_half={n_half} K={k} M={m}: stacked SwiGLU declined"
                            ))
                        })?;
                    assert_eq!(out.shape()?.as_ref(), &[1, m, n_half]);
                    bits(&out)
                })?;

                assert_eq!(count(fam_any), 1, "{tag} N_half={n_half} K={k} M={m}");
                let expected_sub = if m <= 2 { fam_col } else { fam_mat };
                assert_eq!(
                    count(expected_sub),
                    1,
                    "{tag} N_half={n_half} K={k} M={m}: expected {expected_sub}"
                );
                if expects_split && m <= 32 && !(matches!(kind, Kind::A4G64) && m == 1) {
                    let sp = splits_of(&count).unwrap_or(0);
                    assert!(
                        sp > 1,
                        "{tag} N_half={n_half} K={k} M={m}: expected split-K > 1, got {sp}"
                    );
                }
                assert_bf16_exact(
                    &got_bits,
                    &want_bits,
                    &format!("{tag} N_half={n_half} K={k} M={m}"),
                );
            }
        }
    }

    // 2. Hostile BF16 activation patterns (zeros, subnormals, extreme values,
    //    +/-inf, NaN) across all 4 formats at M = 1, 2, 16, 32.
    {
        let (n_half, k) = (2048i64, 512i64);
        let hostile_u16: Vec<u16> = (0..(32 * k) as usize)
            .map(|i| match i % 16 {
                0 => 0x0000,  // +0.0
                1 => 0x8000,  // -0.0
                2 => 0x0001,  // smallest subnormal
                3 => 0x8001,  // -smallest subnormal
                4 => 0x3F80,  // +1.0
                5 => 0xBF80,  // -1.0
                6 => 0x42C8,  // +100.0
                7 => 0xC2C8,  // -100.0
                8 => 0x3800,  // +1/128
                9 => 0xB800,  // -1/128
                10 => 0x7F00, // large finite
                11 => 0xFF00, // -large finite
                12 => 0x7F80, // +inf
                13 => 0xFF80, // -inf
                14 => 0x7FC0, // qNaN
                _ => ((i as u32).wrapping_mul(2654435761) >> 16) as u16 & 0x7F7F,
            })
            .collect();
        let hostile_x = MxArray::from_bfloat16(&hostile_u16, &[1, 32, k])?;
        hostile_x.eval();

        for (ci, &(kind, tag, _, _, _)) in cases.iter().enumerate() {
            let merged = build_merged(kind, n_half, k, 0xE500 + ci as u64)?;
            for m in [1i64, 2, 16, 32] {
                if (matches!(kind, Kind::A4G64) && m >= 2 && ((n_half * 2) / 32) < cores as i64)
                    || (matches!(kind, Kind::IQ3S) && m > 16)
                {
                    continue;
                }
                let xm = hostile_x.slice_axis(1, 0, m)?;
                xm.eval();
                let want = Activations::swiglu_from_stacked(&merged.forward(&xm)?)?;
                let got = merged
                    .try_metal_kquant_swiglu_stacked(&xm, n_half)?
                    .expect("hostile stacked SwiGLU must succeed");
                assert_bf16_exact(&bits(&got)?, &bits(&want)?, &format!("hostile {tag} M={m}"));
            }
        }
    }

    // 3. Guard checks: Q4_K M=8 N_full=2048 K=4096 exception and odd-offset x.
    {
        let q4k_exc = projection(GgufTensorType::Q4K, 2048, 4096, 0xE600)?;
        let x8 = bf16_input(&[1, 8, 4096], 0xE601)?;
        assert!(
            q4k_exc
                .try_metal_kquant_swiglu_stacked(&x8, 1024)?
                .is_none(),
            "Q4_K M=8 N_full=2048 K=4096 must decline stacked SwiGLU"
        );

        let flat = bf16_input(&[4 * 8 * 512 + 1], 0xE602)?;
        let x_odd = flat
            .slice(&[1], &[4 * 8 * 512 + 1])?
            .reshape(&[4, 8, 512])?;
        x_odd.eval();
        for (ci, &(kind, tag, _, _, _)) in cases.iter().enumerate() {
            if matches!(kind, Kind::Q4KU) {
                continue;
            }
            let merged = build_merged(kind, 2048, 512, 0xE610 + ci as u64)?;
            assert!(
                merged
                    .try_metal_kquant_swiglu_stacked(&x_odd.slice_axis(0, 0, 1)?, 2048)?
                    .is_none(),
                "{tag}: odd-offset x must decline stacked SwiGLU"
            );
        }
    }

    // 4. Merged `MLPVariant::{forward, forward_store_residual, forward_lanes}`
    //    for Q4_K, Q4_KU, and IQ3_S: single stacked dispatch, 0-ULP match with
    //    unfused reference, 1..=4 lane invariance, and odd-offset lane fallback.
    for &(kind, fam_any, tag, seed) in &[
        (
            Kind::Q4K,
            "qmm_matrix_nax_t64_swiglu_stacked",
            "q4k",
            0xE700u64,
        ),
        (
            Kind::Q4KU,
            "qmm_matrix_nax_t64_u_swiglu_stacked",
            "q4ku",
            0xE800u64,
        ),
        (
            Kind::IQ3S,
            "iq3s_matrix_nax_t64_swiglu_stacked",
            "iq3s",
            0xE900u64,
        ),
    ] {
        let (h, inter) = (512i64, 1024i64);
        let gate_p = match kind {
            Kind::Q4K => projection(GgufTensorType::Q4K, inter, h, seed)?,
            Kind::Q4KU => uniform_q4k_projection(inter, h, seed)?,
            Kind::IQ3S => projection(GgufTensorType::IQ3S, inter, h, seed)?,
            Kind::A4G64 => unreachable!(),
        };
        let up_p = match kind {
            Kind::Q4K => projection(GgufTensorType::Q4K, inter, h, seed + 1)?,
            Kind::Q4KU => uniform_q4k_projection(inter, h, seed + 1)?,
            Kind::IQ3S => projection(GgufTensorType::IQ3S, inter, h, seed + 1)?,
            Kind::A4G64 => unreachable!(),
        };
        let down_ref = projection(GgufTensorType::Q4K, h, inter, seed + 2)?;
        let merged_ref = gate_p
            .concat_rows(&up_p)?
            .expect("same-mode gate+up must merge");

        let mut mlp = MLPVariant::Quantized {
            gate_proj: gate_p,
            up_proj: up_p,
            down_proj: projection(GgufTensorType::Q4K, h, inter, seed + 2)?,
            gate_up: None,
        };
        mlp.finalize_gate_up()?;
        assert!(
            matches!(
                mlp,
                MLPVariant::Quantized {
                    gate_up: Some(_),
                    ..
                }
            ),
            "{tag}: same-mode gate+up must merge"
        );

        let x_all = bf16_input(&[1, 32, h], seed + 3)?;
        let res_all = bf16_input(&[1, 32, h], seed + 4)?;
        for m in [1i64, 2, 4, 8, 16, 24, 32] {
            let xm = x_all.slice_axis(1, 0, m)?;
            let rm = res_all.slice_axis(1, 0, m)?;
            xm.eval();
            rm.eval();

            let ref_act = Activations::swiglu_from_stacked(&merged_ref.forward(&xm)?)?;
            let ref_out = down_ref.forward(&ref_act)?;
            let ref_res = rm.add(&ref_out)?;

            let expected_stacked = u64::from(!(matches!(kind, Kind::IQ3S) && m > 16));
            let (got_fwd, cnt_fwd) = routes(|| bits(&mlp.forward(&xm)?))?;
            assert_eq!(
                cnt_fwd(fam_any),
                expected_stacked,
                "{tag} MLP::forward M={m}: {fam_any}"
            );
            assert_bf16_exact(
                &got_fwd,
                &bits(&ref_out)?,
                &format!("{tag} MLP::forward M={m}"),
            );

            let (got_res, cnt_res) = routes(|| bits(&mlp.forward_store_residual(&xm, &rm)?))?;
            assert_eq!(
                cnt_res(fam_any),
                expected_stacked,
                "{tag} MLP::forward_store_residual M={m}: {fam_any}"
            );
            assert_bf16_exact(
                &got_res,
                &bits(&ref_res)?,
                &format!("{tag} MLP::forward_store_residual M={m}"),
            );
        }

        // Multi-lane `forward_lanes` bit-exact invariance across 2..=4 lanes.
        let x_lanes = bf16_input(&[4, 8, h], seed + 5)?;
        let mut solo = Vec::with_capacity(4);
        for l in 0..4i64 {
            solo.push(bits(&mlp.forward(&x_lanes.slice_axis(0, l, l + 1)?)?)?);
        }
        let stride = (8 * h) as usize;
        for lanes in 2..=4i64 {
            let xl = x_lanes.slice_axis(0, 0, lanes)?;
            let expected_stacked = u64::from(!(matches!(kind, Kind::IQ3S) && lanes * 8 > 16));
            let (got, cnt) = routes(|| bits(&mlp.forward_lanes(&xl)?))?;
            assert_eq!(
                cnt(fam_any),
                expected_stacked,
                "{tag} MLP::forward_lanes lanes={lanes}: {fam_any}"
            );
            for l in 0..lanes as usize {
                assert_bf16_exact(
                    &got[l * stride..(l + 1) * stride],
                    &solo[l],
                    &format!("{tag} MLP::forward_lanes lanes={lanes} lane={l}"),
                );
            }
        }

        // Odd-offset `forward_lanes` falls back cleanly and stays bit-exact per lane.
        if !matches!(kind, Kind::Q4KU) {
            let flat = bf16_input(&[2 * 8 * h + 1], seed + 6)?;
            let x_odd = flat.slice(&[1], &[2 * 8 * h + 1])?.reshape(&[2, 8, h])?;
            x_odd.eval();
            let solo0 = bits(&mlp.forward(&x_odd.slice_axis(0, 0, 1)?)?)?;
            let solo1 = bits(&mlp.forward(&x_odd.slice_axis(0, 1, 2)?)?)?;
            let (got_odd, cnt_odd) = routes(|| bits(&mlp.forward_lanes(&x_odd)?))?;
            assert_eq!(cnt_odd(fam_any), 0, "{tag}: odd-offset lanes must not fuse");
            assert_bf16_exact(&got_odd[..stride], &solo0, &format!("{tag} odd lane 0"));
            assert_bf16_exact(&got_odd[stride..], &solo1, &format!("{tag} odd lane 1"));
        }
    }

    // 5. `DFlash2Mlp::gated` with merged `a4g64@t64` fuses stacked SwiGLU at
    //    `M = 1, 2, 7, 8, 16, 32` (Solo and 4-Lane) and matches separate
    //    `gate_proj + up_proj` 0-ULP!
    {
        let (h, inter) = (5120i64, 4096i64);
        let gate_p = a4g64_tiled_projection(inter, h, 0xEA00)?;
        let up_p = a4g64_tiled_projection(inter, h, 0xEA01)?;
        let down_p = a4g64_tiled_projection(h, inter, 0xEA02)?;
        let merged_p = gate_p
            .concat_rows(&up_p)?
            .expect("a4g64 gate+up must merge");
        let mlp = DFlash2Mlp {
            gate_proj: LinearProj::Quantized(a4g64_tiled_projection(inter, h, 0xEA00)?),
            up_proj: LinearProj::Quantized(a4g64_tiled_projection(inter, h, 0xEA01)?),
            down_proj: LinearProj::Quantized(down_p),
            gate_up: Some((LinearProj::Quantized(merged_p), inter)),
        };

        for &(b, s) in &[(1i64, 1i64), (1, 2), (1, 7), (1, 8), (2, 8), (4, 8)] {
            let x = bf16_input(&[b, s, h], 0xEA10 + (b * 32 + s) as u64)?;
            let want = Activations::swiglu_compiled(&gate_p.forward(&x)?, &up_p.forward(&x)?)?;
            let (got, cnt) = routes(|| bits(&mlp.gated(&x, 8)?))?;
            assert_eq!(
                cnt("a4g64_matrix_nax_t64_swiglu_stacked"),
                1,
                "DFlash2Mlp::gated [{b}, {s}, {h}] must hit stacked a4g64 SwiGLU"
            );
            assert_bf16_exact(
                &got,
                &bits(&want)?,
                &format!("DFlash2Mlp::gated [{b}, {s}]"),
            );
        }
    }

    // 6. Deep (>8-hop) lazy view chain and MLX `Copy` alias over an odd-offset
    //    slice must fail safe (decline fusion at construction time), and
    //    inconsistent `(bits, group_size)` metadata must also decline.
    {
        let (k, inter) = (1024i64, 128i64);
        let gu = projection(GgufTensorType::Q4K, inter * 2, k, 0xEC00)?;
        let padded = bf16_input(&[1, 1 + 8 * k], 0xEC01)?;
        let x_odd_lazy = padded.slice_axis(1, 1, 1 + 8 * k)?.reshape(&[8, k])?;
        let x_copy = x_odd_lazy.copy()?;
        assert!(
            gu.try_metal_kquant_swiglu_stacked(&x_copy, inter)?
                .is_none(),
            "lazy Copy alias of odd-offset slice must decline stacked fusion"
        );
        let mut x_deep = x_odd_lazy;
        for hop in 0..10 {
            x_deep = if hop % 2 == 0 {
                x_deep.reshape(&[1, 8, k])?
            } else {
                x_deep.reshape(&[8, k])?
            };
        }
        assert!(
            gu.try_metal_kquant_swiglu_stacked(&x_deep, inter)?
                .is_none(),
            ">8-hop lazy odd-offset view chain must decline stacked fusion"
        );

        let bad_meta = QuantizedLinear::new(
            gu.get_weight().clone(),
            gu.get_scales().clone(),
            gu.get_biases().cloned(),
            None,
            64, // wrong group_size for q4k@t64 (must be 32)
            4,
            "q4k@t64".to_string(),
        );
        let x_ok = bf16_input(&[1, 8, k], 0xEC02)?;
        assert!(
            bad_meta
                .try_metal_kquant_swiglu_stacked(&x_ok, inter)?
                .is_none(),
            "mismatched quantization metadata must decline stacked fusion"
        );
    }

    // 7. Shapeless compiled replay across M boundaries (split-K M=16 -> M=24,
    //    non-uniform M=16 -> M=40, A4G64 M=8 -> M=4, IQ3_S M=16 -> M=24,
    //    odd-offset replay, AND `MLPVariant::forward_lanes` odd-offset replay)
    //    must remain 0-ULP bit-identical to eager unfused / per-lane reference.
    {
        use mlx_core::compiled_graph::{erase_compiled_graphs_matching, invoke_compiled_graph};

        let check_shapeless = |fn_id: u64,
                               tag: &str,
                               gu: &QuantizedLinear,
                               inter: i64,
                               k: i64,
                               trace_m: i64,
                               replay_ms: &[i64],
                               fam_stacked: &str|
         -> Result<()> {
            let run_compiled = |x: &MxArray| -> Result<MxArray> {
                let mut builder = |args: &[MxArray]| -> Result<Vec<MxArray>> {
                    let y = gu
                        .try_metal_kquant_swiglu_stacked(&args[0], inter)?
                        .expect("traced call must emit KQuantMatmulSwigluStacked");
                    Ok(vec![y])
                };
                let outs = invoke_compiled_graph(fn_id, &[x], 1, true, &mut builder)?
                    .expect("shapeless compiled graph must succeed");
                Ok(outs.into_iter().next().unwrap())
            };

            let x_trace = bf16_input(&[1, trace_m, k], fn_id ^ 0x1111)?;
            let want_trace = Activations::swiglu_from_stacked(&gu.forward(&x_trace)?)?;
            let (got_trace, cnt_trace) = routes(|| bits(&run_compiled(&x_trace)?))?;
            assert_eq!(
                cnt_trace(fam_stacked),
                1,
                "{tag} trace M={trace_m} must run fused stacked kernel"
            );
            assert_bf16_exact(
                &got_trace,
                &bits(&want_trace)?,
                &format!("{tag} shapeless trace M={trace_m}"),
            );

            for &m in replay_ms {
                let x_rep = bf16_input(&[1, m, k], fn_id ^ (m as u64 * 0x9E37))?;
                let want_rep = Activations::swiglu_from_stacked(&gu.forward(&x_rep)?)?;
                let (got_rep, cnt_rep) = routes(|| bits(&run_compiled(&x_rep)?))?;
                assert_eq!(
                    cnt_rep(fam_stacked),
                    0,
                    "{tag} off-route shapeless replay M={m} must take unfused fallback"
                );
                assert_bf16_exact(
                    &got_rep,
                    &bits(&want_rep)?,
                    &format!("{tag} shapeless replay M={m}"),
                );
            }

            // Odd-offset replay at the originally traced M must also match 0-ULP!
            let flat = bf16_input(&[1, 1 + trace_m * k], fn_id ^ 0x5555)?;
            let x_odd = flat
                .slice_axis(1, 1, 1 + trace_m * k)?
                .reshape(&[1, trace_m, k])?;
            x_odd.eval();
            let want_odd = Activations::swiglu_from_stacked(&gu.forward(&x_odd)?)?;
            let (got_odd, cnt_odd) = routes(|| bits(&run_compiled(&x_odd)?))?;
            assert_eq!(
                cnt_odd(fam_stacked),
                0,
                "{tag} odd-offset shapeless replay must take unfused fallback"
            );
            assert_bf16_exact(
                &got_odd,
                &bits(&want_odd)?,
                &format!("{tag} shapeless replay odd offset"),
            );

            erase_compiled_graphs_matching(u64::MAX, fn_id);
            Ok(())
        };

        // Q4_K split-K (N_full=128, K=1024 -> splits > 1): trace M=16, replay M=24 & M=40.
        let q4k_split = projection(GgufTensorType::Q4K, 128, 1024, 0xED00)?;
        check_shapeless(
            0x7F00_0000_0000_0001,
            "q4k_split",
            &q4k_split,
            64,
            1024,
            16,
            &[24, 40],
            "qmm_matrix_nax_t64_swiglu_stacked",
        )?;

        // IQ3_S: trace M=16, replay M=24 & M=40.
        let iq3s_gu = projection(GgufTensorType::IQ3S, 256, 1024, 0xED10)?;
        check_shapeless(
            0x7F00_0000_0000_0002,
            "iq3s",
            &iq3s_gu,
            128,
            1024,
            16,
            &[24, 40],
            "iq3s_matrix_nax_t64_swiglu_stacked",
        )?;

        // A4G64 (N_full=2560 >= 32*cores): trace M=8, replay M=40 (off-route),
        // and verify M=2 & M=4 stay on-route in shapeless replay with 0-ULP parity.
        let a4g64_gu = a4g64_tiled_projection(2560, 512, 0xED20)?;
        check_shapeless(
            0x7F00_0000_0000_0003,
            "a4g64",
            &a4g64_gu,
            1280,
            512,
            8,
            &[40],
            "a4g64_matrix_nax_t64_swiglu_stacked",
        )?;
        if 2560 / 32 >= cores as i64 {
            let fn_id_a4 = 0x7F00_0000_0000_0005u64;
            let run_a4_compiled = |x: &MxArray| -> Result<MxArray> {
                let mut builder = |args: &[MxArray]| -> Result<Vec<MxArray>> {
                    let y = a4g64_gu
                        .try_metal_kquant_swiglu_stacked(&args[0], 1280)?
                        .expect("traced a4g64 must emit KQuantMatmulSwigluStacked");
                    Ok(vec![y])
                };
                let outs = invoke_compiled_graph(fn_id_a4, &[x], 1, true, &mut builder)?
                    .expect("shapeless a4g64 graph must succeed");
                Ok(outs.into_iter().next().unwrap())
            };
            let x8_a4 = bf16_input(&[1, 8, 512], 0xED21)?;
            let _ = bits(&run_a4_compiled(&x8_a4)?)?;
            for m in [2i64, 4] {
                let xm_a4 = bf16_input(&[1, m, 512], 0xED22 + m as u64)?;
                let want_m = Activations::swiglu_from_stacked(&a4g64_gu.forward(&xm_a4)?)?;
                let (got_m, cnt_m) = routes(|| bits(&run_a4_compiled(&xm_a4)?))?;
                assert_eq!(
                    cnt_m("a4g64_matrix_nax_t64_swiglu_stacked"),
                    1,
                    "a4g64 shapeless replay M={m} must stay on fused stacked route"
                );
                assert_bf16_exact(
                    &got_m,
                    &bits(&want_m)?,
                    &format!("a4g64 shapeless on-route replay M={m}"),
                );
            }
            erase_compiled_graphs_matching(u64::MAX, fn_id_a4);
        }

        // `MLPVariant::forward_lanes` shapeless replay with odd-offset 2-lane
        // input (`x=[2, 8, 4096], N_full=8192`) must preserve per-lane 0-ULP
        // semantics (`lane_tiers_matmul`, not one M=16 GEMM).
        let (h, inter) = (4096i64, 4096i64);
        let gate_l = projection(GgufTensorType::Q4K, inter, h, 0xED30)?;
        let up_l = projection(GgufTensorType::Q4K, inter, h, 0xED31)?;
        let down_l = projection(GgufTensorType::Q4K, h, inter, 0xED32)?;
        let merged_l = gate_l
            .concat_rows(&up_l)?
            .expect("q4k lane gate+up must merge");
        let mlp_l = MLPVariant::Quantized {
            gate_proj: projection(GgufTensorType::Q4K, inter, h, 0xED30)?,
            up_proj: projection(GgufTensorType::Q4K, inter, h, 0xED31)?,
            down_proj: down_l,
            gate_up: Some(Box::new((merged_l, inter))),
        };
        let fn_id = 0x7F00_0000_0000_0004u64;
        let run_lanes_compiled = |x: &MxArray| -> Result<MxArray> {
            let mut builder = |args: &[MxArray]| -> Result<Vec<MxArray>> {
                Ok(vec![mlp_l.forward_lanes(&args[0])?])
            };
            let outs = invoke_compiled_graph(fn_id, &[x], 1, true, &mut builder)?
                .expect("shapeless lane graph must succeed");
            Ok(outs.into_iter().next().unwrap())
        };
        let x_aligned = bf16_input(&[2, 8, h], 0xED33)?;
        let (got_aligned, cnt_aligned) = routes(|| bits(&run_lanes_compiled(&x_aligned)?))?;
        assert_eq!(
            cnt_aligned("qmm_matrix_nax_t64_swiglu_stacked"),
            1,
            "aligned lane trace must hit stacked SwiGLU"
        );
        assert_bf16_exact(
            &got_aligned,
            &bits(&mlp_l.forward_lanes(&x_aligned)?)?,
            "lane shapeless trace aligned",
        );

        let flat_l = bf16_input(&[1 + 2 * 8 * h], 0xED34)?;
        let x_odd_lanes = flat_l.slice(&[1], &[1 + 2 * 8 * h])?.reshape(&[2, 8, h])?;
        x_odd_lanes.eval();
        let solo0 = bits(&mlp_l.forward(&x_odd_lanes.slice_axis(0, 0, 1)?)?)?;
        let solo1 = bits(&mlp_l.forward(&x_odd_lanes.slice_axis(0, 1, 2)?)?)?;
        let (got_odd_lanes, cnt_odd_lanes) = routes(|| bits(&run_lanes_compiled(&x_odd_lanes)?))?;
        assert_eq!(
            cnt_odd_lanes("qmm_matrix_nax_t64_swiglu_stacked"),
            0,
            "odd-offset lane shapeless replay must fall back to lane_tiers_matmul"
        );
        let stride = (8 * h) as usize;
        assert_bf16_exact(
            &got_odd_lanes[..stride],
            &solo0,
            "lane shapeless odd lane 0",
        );
        assert_bf16_exact(
            &got_odd_lanes[stride..],
            &solo1,
            "lane shapeless odd lane 1",
        );
        erase_compiled_graphs_matching(u64::MAX, fn_id);
    }

    Ok(())
}

/// Silicon timing harness on M5 Max comparing unfused (`gate_up.forward +
/// FusedSwigluStacked`) vs fused stacked (`try_metal_kquant_swiglu_stacked`)
/// inside real MLX on exact Muse-Glimmer shapes (`N_half = 19968, K = 6656`)
/// for Q4_K (48L), IQ3_S (4L), and A4G64 (5L DFlash2), using clean finite
/// normal FP16 super-block scales (avoiding random NaN/Inf/subnormal traps)
/// and realistic chained MLP dependency graphs.
#[test]
#[ignore = "M5 Max silicon benchmark; run with -- --ignored --nocapture"]
fn bench_mlx_swiglu_stacked_muse_glimmer() -> Result<()> {
    use mlx_core::nn::Activations;
    use std::time::Instant;

    let clean_kquant = |ty: GgufTensorType, n: i64, k: i64, seed: u64| -> Result<QuantizedLinear> {
        let format = ty
            .k_quant_format()
            .ok_or_else(|| Error::from_reason("not a K-quant"))?;
        let payload = fixture_payload(ty, (n * k) as usize, seed);
        let mut arrays = repack_kquant(format, &payload, n as usize, k as usize)?;
        // Replace random FP16 `d`/`dmin` bit patterns (which contain ~6% NaN/Inf/subnormals)
        // with clean normal FP16 scales (`0x251F` ~= 0.020) matching real model weights.
        for (i, b) in arrays.biases.iter_mut().enumerate() {
            *b = 0x2400u16 + ((i as u16) & 0x01FFu16);
        }
        let ku = k as usize;
        let weight = MxArray::from_uint32(&arrays.weight, &[n, format.weight_cols(ku) as i64])?;
        let shape = [n, format.scales_cols(ku) as i64];
        let scales = match &arrays.scales {
            KQuantScales::Signed(v) => MxArray::from_int8(v, &shape)?,
            KQuantScales::Unsigned(v) => MxArray::from_uint8(v, &shape)?,
        };
        let biases = MxArray::from_float16(&arrays.biases, &[n, format.biases_cols(ku) as i64])?;
        let params = HashMap::from([
            ("p.weight".to_string(), weight),
            ("p.scales".to_string(), scales),
            ("p.biases".to_string(), biases),
        ]);
        let mut tiled = Vec::new();
        let mode =
            parse_mode_str(Some(format.mlx_mode())).ok_or_else(|| Error::from_reason("no mode"))?;
        let ql = try_build_kquant_quantized_linear_tiled(
            &params,
            "p",
            mode,
            KQuantLayout::RowMajor,
            "qwen3_5",
            &mut tiled,
        )?
        .ok_or_else(|| Error::from_reason("build failed"))?;
        ql.eval_packed_arrays("bench clean kquant")?;
        Ok(ql)
    };

    let (n_half, k) = (19968i64, 6656i64);
    let n_full = n_half * 2;

    // Warm up GPU P-state for ~30ms before timing.
    let warmup_w = clean_kquant(GgufTensorType::Q4K, n_full, k, 0xF000)?;
    let warmup_x = bf16_input(&[1, 8, k], 0xF001)?;
    for _ in 0..40 {
        warmup_w.forward(&warmup_x)?.eval();
    }
    drop(warmup_w);

    let bench_format = |tag: &str,
                        layers_in_model: usize,
                        weights: &[QuantizedLinear]|
     -> Result<()> {
        println!("\n=== {tag} ({layers_in_model}L in Muse-Glimmer, N_half={n_half}, K={k}) ===");
        for &m in &[1i64, 8, 16, 32] {
            let x = bf16_input(&[1, m, k], 0xF100 + m as u64)?;
            let iters = 30usize;
            let warmup = 6usize;

            for i in 0..warmup {
                let c = weights[i % weights.len()].forward(&x)?;
                let y = Activations::swiglu_from_stacked(&c)?;
                y.eval();
            }
            let mut unfused_us = Vec::with_capacity(iters);
            for i in 0..iters {
                let w = &weights[i % weights.len()];
                let t0 = Instant::now();
                let c = w.forward(&x)?;
                let y = Activations::swiglu_from_stacked(&c)?;
                y.eval();
                unfused_us.push(t0.elapsed().as_secs_f64() * 1e6);
            }

            if weights[0]
                .try_metal_kquant_swiglu_stacked(&x, n_half)?
                .is_none()
            {
                unfused_us.sort_by(|a, b| a.total_cmp(b));
                println!(
                    "  M={m:2}: unfused={:7.1} us  fused=DECLINED (keeps unfused)",
                    unfused_us[iters / 2]
                );
                continue;
            }

            for i in 0..warmup {
                let y = weights[i % weights.len()]
                    .try_metal_kquant_swiglu_stacked(&x, n_half)?
                    .expect("stacked SwiGLU must be active");
                y.eval();
            }
            let mut fused_us = Vec::with_capacity(iters);
            for i in 0..iters {
                let w = &weights[i % weights.len()];
                let t0 = Instant::now();
                let y = w
                    .try_metal_kquant_swiglu_stacked(&x, n_half)?
                    .expect("stacked SwiGLU must be active");
                y.eval();
                fused_us.push(t0.elapsed().as_secs_f64() * 1e6);
            }

            unfused_us.sort_by(|a, b| a.total_cmp(b));
            fused_us.sort_by(|a, b| a.total_cmp(b));
            let med_u = unfused_us[iters / 2];
            let med_f = fused_us[iters / 2];
            let delta_layer = med_f - med_u;
            let delta_total_ms = (delta_layer * layers_in_model as f64) / 1000.0;
            println!(
                "  M={m:2}: unfused={med_u:7.1} us  fused={med_f:7.1} us  delta={delta_layer:+6.1} us/L  ({layers_in_model}L total: {delta_total_ms:+.3} ms)"
            );
        }
        Ok(())
    };

    let q4k_ws: Vec<QuantizedLinear> = (0..3)
        .map(|i| clean_kquant(GgufTensorType::Q4K, n_full, k, 0xF200 + i))
        .collect::<Result<_>>()?;
    bench_format("Q4_K", 48, &q4k_ws)?;

    let iq3s_ws: Vec<QuantizedLinear> = (0..3)
        .map(|i| clean_kquant(GgufTensorType::IQ3S, n_full, k, 0xF300 + i))
        .collect::<Result<_>>()?;
    bench_format("IQ3_S", 4, &iq3s_ws)?;
    drop(iq3s_ws);

    let a4g64_ws: Vec<QuantizedLinear> = (0..3)
        .map(|i| a4g64_tiled_projection(n_full, k, 0xF400 + i))
        .collect::<Result<_>>()?;
    bench_format("A4G64", 5, &a4g64_ws)?;
    drop(a4g64_ws);

    // Realistic chained 12-layer MLP (`rms_norm -> gate_up + swiglu -> down_proj`)
    // keeping activations O(1) across all 12 layers (avoiding BF16 Inf/NaN blowup)
    // and measuring true pipelined decode command buffer time on M5 Max.
    println!("\n=== Chained 12-layer Q4_K MLP (rms_norm + gate_up + swiglu + down_proj) ===");
    let down_ws: Vec<QuantizedLinear> = (0..3)
        .map(|i| clean_kquant(GgufTensorType::Q4K, k, n_half, 0xF700 + i))
        .collect::<Result<_>>()?;
    let norm_w = MxArray::ones(&[k], Some(DType::BFloat16))?;
    norm_w.eval();
    let norm = mlx_core::nn::RMSNorm::from_weight(&norm_w, Some(1e-6))?;
    for &m in &[1i64, 8, 16, 32] {
        let x0 = bf16_input(&[1, m, k], 0xF600 + m as u64)?;
        let reps = 12usize;
        let run_chain = |fused: bool| -> Result<f64> {
            let mut ms = Vec::with_capacity(reps);
            for it in 0..(reps + 3) {
                let t0 = Instant::now();
                let mut h = x0.clone();
                for l in 0..12 {
                    let hn = norm.forward(&h)?;
                    let gu = &q4k_ws[l % q4k_ws.len()];
                    let dn = &down_ws[l % down_ws.len()];
                    let act = if fused {
                        gu.try_metal_kquant_swiglu_stacked(&hn, n_half)?
                            .expect("stacked")
                    } else {
                        let c = gu.forward(&hn)?;
                        Activations::swiglu_from_stacked(&c)?
                    };
                    h = dn.forward(&act)?;
                }
                h.eval();
                if it >= 3 {
                    ms.push(t0.elapsed().as_secs_f64() * 1e3);
                }
            }
            ms.sort_by(|a, b| a.total_cmp(b));
            Ok(ms[reps / 2])
        };
        let mu = run_chain(false)?;
        let mf = run_chain(true)?;
        println!(
            "  Q4_K 12L-MLP M={m:2}: unfused={mu:6.2} ms  fused={mf:6.2} ms  delta={:+.3} ms  (scaled 48L: {:+.2} ms)",
            mf - mu,
            (mf - mu) * 4.0
        );
    }

    Ok(())
}

/// Build a clean-scale `Q4_K` or `Q4_KU` projection with deterministic finite
/// normal FP16 super-block scales (optionally injecting duplicate tied rows or
/// boosted tail rows `>= boost_tail_from` to test tie-breaking and `valid_vocab`).
fn clean_q4k_head_fixture(
    n: i64,
    k: i64,
    seed: u64,
    uniform: bool,
    tie_groups: &[(usize, usize)],
    boost_tail_from: Option<usize>,
) -> Result<QuantizedLinear> {
    let format = GgufTensorType::Q4K
        .k_quant_format()
        .ok_or_else(|| Error::from_reason("Q4K format missing"))?;
    let payload = fixture_payload(GgufTensorType::Q4K, (n * k) as usize, seed);
    let mut arrays = repack_kquant(format, &payload, n as usize, k as usize)?;
    let ku = k as usize;
    let w_cols = format.weight_cols(ku);
    let s_cols = format.scales_cols(ku);
    let b_cols = format.biases_cols(ku);

    for (i, b) in arrays.biases.iter_mut().enumerate() {
        *b = 0x2400u16 + ((i as u16) & 0x01FFu16);
    }
    if uniform && let KQuantScales::Unsigned(ref mut sc) = arrays.scales {
        for sb in sc.as_chunks_mut::<16>().0 {
            let sc0 = sb[0];
            let m0 = sb[1];
            for sub in 1..8 {
                sb[sub * 2] = sc0;
                sb[sub * 2 + 1] = m0;
            }
        }
    }
    if let Some(tail_start) = boost_tail_from {
        // Give columns `[tail_start..n)` ~64x larger FP16 `d` scale so any leak
        // past `valid_vocab` immediately dominates top-K!
        for row in tail_start..(n as usize) {
            let base = row * b_cols;
            for j in (0..b_cols).step_by(2) {
                arrays.biases[base + j] = 0x4800u16; // ~8.0
                arrays.biases[base + j + 1] = 0x0000u16;
            }
        }
    }
    // Copy exact row parameters from `src` into `dst` so tied columns produce
    // bit-identical FP32 dot products.
    for &(src, dst) in tie_groups {
        if src < n as usize && dst < n as usize && src != dst {
            let src_w = arrays.weight[src * w_cols..(src + 1) * w_cols].to_vec();
            arrays.weight[dst * w_cols..(dst + 1) * w_cols].copy_from_slice(&src_w);
            if let KQuantScales::Unsigned(ref mut sc) = arrays.scales {
                let src_s = sc[src * s_cols..(src + 1) * s_cols].to_vec();
                sc[dst * s_cols..(dst + 1) * s_cols].copy_from_slice(&src_s);
            }
            let src_b = arrays.biases[src * b_cols..(src + 1) * b_cols].to_vec();
            arrays.biases[dst * b_cols..(dst + 1) * b_cols].copy_from_slice(&src_b);
        }
    }

    let weight = MxArray::from_uint32(&arrays.weight, &[n, w_cols as i64])?;
    let scales = match &arrays.scales {
        KQuantScales::Unsigned(v) => MxArray::from_uint8(v, &[n, s_cols as i64])?,
        KQuantScales::Signed(_) => unreachable!("Q4K scales are unsigned"),
    };
    let biases = MxArray::from_float16(&arrays.biases, &[n, b_cols as i64])?;
    let params = HashMap::from([
        ("p.weight".to_string(), weight),
        ("p.scales".to_string(), scales),
        ("p.biases".to_string(), biases),
    ]);
    let mut tiled = Vec::new();
    let mode = parse_mode_str(Some("q4k")).ok_or_else(|| Error::from_reason("no q4k mode"))?;
    let mut ql = try_build_kquant_quantized_linear_tiled(
        &params,
        "p",
        mode,
        KQuantLayout::RowMajor,
        "qwen3_5",
        &mut tiled,
    )?
    .ok_or_else(|| Error::from_reason("clean Q4K build returned None"))?;
    if uniform {
        if !ql.is_q4k_uniform() {
            let compacted = ql.try_compact_q4k_uniform()?;
            assert!(compacted, "uniform Q4K fixture must compact to q4ku@t64");
        }
        assert!(ql.is_q4k_uniform());
    } else {
        assert!(!ql.is_q4k_uniform());
    }
    ql.eval_packed_arrays("clean q4k head fixture")?;
    Ok(ql)
}

/// Build a synthetic branching multi-child `SampledVerifyTree` of `rows` nodes
/// (`1..=16`) whose candidate tables include top tokens and non-top tokens so
/// rejection sampling exercises both inside-candidate acceptance and residual
/// outside-candidate resampling.
fn build_test_sampled_tree(
    rows: usize,
    vocab: usize,
    anchor_candidates: &[i32],
    seed: u64,
) -> mlx_core::models::qwen3_5::verify_tree::sampled::SampledVerifyTree {
    use mlx_core::models::qwen3_5::verify_tree::VerifyTree;
    use mlx_core::models::qwen3_5::verify_tree::sampled::{
        SAMPLED_TREE_MAX_CHILDREN, SAMPLED_TREE_NO_DRAW, SampledVerifyTree,
    };

    let cand_width = 16usize;
    let mut tokens = Vec::with_capacity(rows);
    let mut parent = Vec::with_capacity(rows);
    let mut depth = Vec::with_capacity(rows);
    let mut mask = vec![0u32; rows];
    tokens.push(1u32);
    parent.push(-1i32);
    depth.push(0i32);
    mask[0] = 1u32;
    for r in 1..rows {
        let p = ((r - 1) / 2).min(r - 1);
        tokens.push(((r * 37 + 5) % vocab) as u32);
        parent.push(p as i32);
        depth.push(depth[p] + 1);
        mask[r] = mask[p] | (1u32 << r);
    }

    let mut state = seed.wrapping_add(0xD1B5_4A32_D192_ED03);
    let mut next_u32 = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state >> 16) as u32
    };
    let mut candidate_ids = vec![-1i32; rows * cand_width];
    let mut candidate_probs = vec![0.0f32; rows * cand_width];
    let mut child_draws = vec![SAMPLED_TREE_NO_DRAW; rows * SAMPLED_TREE_MAX_CHILDREN];

    for r in 0..rows {
        let mut weights = [0.0f32; 16];
        let mut sum = 0.0f32;
        let mut used = BTreeSet::new();
        for c in 0..cand_width {
            let mut tok = if c < anchor_candidates.len() && r % 2 == 0 {
                anchor_candidates[c]
            } else {
                (next_u32() as usize % vocab) as i32
            };
            while tok < 0 || (tok as usize) >= vocab || !used.insert(tok) {
                tok = ((tok.max(0) as usize + 1) % vocab) as i32;
            }
            candidate_ids[r * cand_width + c] = tok;
            let w = 1.0f32 / ((c + 1) as f32).powf(1.3);
            weights[c] = w;
            sum += w;
        }
        for c in 0..cand_width {
            candidate_probs[r * cand_width + c] = weights[c] / sum;
        }
        let n_children = match r % 4 {
            0 => 4,
            1 => 2,
            2 => 1,
            _ => 0,
        };
        for ch in 0..n_children {
            child_draws[r * SAMPLED_TREE_MAX_CHILDREN + ch] = ch as i32;
        }
    }

    SampledVerifyTree {
        tree: VerifyTree {
            tokens,
            parent,
            depth,
            ancestors_mask: mask,
            conv_taps: Vec::new(),
            draft_probs: vec![1.0f32; rows],
            estimates: vec![1.0f32; rows],
            caps: vec![1.0f32; rows],
            on_chain: vec![false; rows],
        },
        candidates_width: cand_width,
        candidate_ids,
        candidate_probs,
        child_draws,
    }
}

/// Wave 2-B: `M = 1..=2` zero-DRAM greedy argmax for both `Q4_K` and `Q4_KU`
/// (with `softcap = 0.0` and `20.0`, explicit value ties, and NaN/Inf).
#[test]
fn q4k_and_q4ku_m1_m2_zero_dram_argmax_matches_reference() -> Result<()> {
    if !unsafe { mlx_sys::mlx_kquant_q4k_matrix_nax_supported() } {
        eprintln!("skipping: Apple10+ Q4K MatmulLaneQuads kernels unavailable on this device");
        return Ok(());
    }
    let (n, k) = (4096i64, 512i64);
    let ties = [(17usize, 333usize), (17, 1025), (17, 2900)];
    for &(uniform, tag, col_fam, mat_fam) in &[
        (
            false,
            "Q4K",
            "qmm_matrix_nax_t64_col_argmax_p1",
            "qmm_matrix_nax_t64_argmax_p1",
        ),
        (
            true,
            "Q4KU",
            "qmm_matrix_nax_t64_u_col_argmax_p1",
            "qmm_matrix_nax_t64_u_argmax_p1",
        ),
    ] {
        let ql = clean_q4k_head_fixture(n, k, 0xA100 + u64::from(uniform), uniform, &ties, None)?;
        let w_f32 = ql
            .dequantized_weight()?
            .astype(DType::Float32)?
            .transpose(None)?;
        w_f32.eval();
        let x_all = bf16_input(&[8, k], 0xA200 + u64::from(uniform))?;

        for m in [1i64, 2, 3, 7] {
            let xm = x_all.slice_axis(0, 0, m)?;
            xm.eval();
            for &cap in &[0.0f32, 20.0f32] {
                let (got, count) = routes(|| {
                    let ids = ql.try_q4k_head_argmax(&xm, cap)?.ok_or_else(|| {
                        Error::from_reason(format!("{tag} M={m} argmax declined"))
                    })?;
                    ids.eval();
                    ids.to_int32()
                })?;
                let expected_p1 = if m <= 2 { col_fam } else { mat_fam };
                assert_eq!(
                    count(expected_p1),
                    1,
                    "{tag} M={m} cap={cap}: expected {expected_p1}"
                );
                assert_eq!(count("qmm_matrix_nax_t64_u_argmax_p2"), 1, "{tag} M={m}");

                let ref_logits = if let Some(f32_head) = ql.try_q4k_head_f32(&xm)? {
                    f32_head
                } else {
                    xm.astype(DType::Float32)?.matmul(&w_f32)?
                };
                let want = mlx_core::models::inkling2::kernels::inkling2_lm_head_softcap_argmax(
                    &ref_logits,
                    None,
                    n as usize,
                    cap,
                    false,
                )?
                .to_int32()?;
                assert_eq!(
                    got.as_ref(),
                    want.as_ref(),
                    "{tag} M={m} cap={cap}: argmax mismatch"
                );
            }
        }

        // Exact tie-breaking on M=1 & M=2: zero input -> every column ties at 0.0 -> token 0 wins.
        for m in [1i64, 2] {
            let x_zero = MxArray::zeros(&[m, k], Some(DType::BFloat16))?;
            let got = ql
                .try_q4k_head_argmax(&x_zero, 20.0)?
                .expect("zero tie argmax")
                .to_int32()?;
            assert_eq!(
                got.as_ref(),
                &vec![0i32; m as usize],
                "{tag} M={m} zero tie"
            );

            // Hostile NaN input -> NaN wins with lowest ID 0 (matching MLX argmax).
            let mut nan_host = vec![0.0f32; (m * k) as usize];
            nan_host[0] = f32::NAN;
            if m == 2 {
                nan_host[k as usize] = f32::NAN;
            }
            let x_nan = MxArray::from_float32(&nan_host, &[m, k])?.astype(DType::BFloat16)?;
            let got_nan = ql
                .try_q4k_head_argmax(&x_nan, 20.0)?
                .expect("NaN argmax")
                .to_int32()?;
            assert_eq!(
                got_nan.as_ref(),
                &vec![0i32; m as usize],
                "{tag} M={m} NaN tie"
            );
        }
    }
    Ok(())
}

/// Wave 2-B: Fused zero-DRAM `Q4_K` & `Q4_KU` (`softcap` +
/// `suppressed_open_token` + `topk64` + `dflash2_rows_tree_select_sparse`)
/// produces the **EXACT same drawn token IDs** as dense
/// `try_q4k_head_f32` + `inkling2_lm_head_softcap` + `mask_suppressed_token` +
/// `submit_sampled_tree_rows[_batched]`.
#[test]
fn q4k_and_q4ku_fused_topk64_and_sparse_sampled_tree_exact_parity() -> Result<()> {
    use mlx_core::engine::penalties::mask_suppressed_token;
    use mlx_core::models::inkling2::kernels::inkling2_lm_head_softcap;
    use mlx_core::models::qwen3_5::verify_tree::sampled::{
        SAMPLED_TREE_MAX_CHILDREN, sampled_tree_kernel_supported,
        sampled_tree_sparse_kernel_supported, submit_sampled_tree_rows_batched,
        submit_sampled_tree_rows_sparse_batched, submit_sampled_tree_rows_sparse_with_uniforms,
        submit_sampled_tree_rows_with_uniforms,
    };
    use mlx_core::sampling::SamplingConfig;

    if !unsafe { mlx_sys::mlx_kquant_q4k_matrix_nax_supported() }
        || !sampled_tree_kernel_supported()
        || !sampled_tree_sparse_kernel_supported()
    {
        eprintln!("skipping: Q4K topk64 or sparse sampled tree kernel unavailable");
        return Ok(());
    }

    let (n, k) = (4096i64, 512i64);
    let valid_vocab = 3000usize;
    let tie_targets: Vec<(usize, usize)> = (1..=12).map(|i| (19usize, 19 + i * 179)).collect();

    for &(uniform, tag, col_fam, mat_fam) in &[
        (
            false,
            "Q4K",
            "qmm_matrix_nax_t64_col_topk64_p1",
            "qmm_matrix_nax_t64_topk64_p1",
        ),
        (
            true,
            "Q4KU",
            "qmm_matrix_nax_t64_u_col_topk64_p1",
            "qmm_matrix_nax_t64_u_topk64_p1",
        ),
    ] {
        let ql = clean_q4k_head_fixture(
            n,
            k,
            0xC100 + u64::from(uniform),
            uniform,
            &tie_targets,
            Some(valid_vocab),
        )?;
        let w_f32 = ql
            .dequantized_weight()?
            .astype(DType::Float32)?
            .transpose(None)?;
        w_f32.eval();
        let x_all = bf16_input(&[32, k], 0xC200 + u64::from(uniform))?;

        // 1. Solo parity across `M = 1, 7, 16`, `top_k = 1, 16, 64`, `top_p = 0.95, 1.0`,
        //    `min_p = 0.0, 0.05`, `softcap = 0.0, 20.0`, and `suppressed_open_token`
        //    set to row 0's #1 argmax token (verifying it NEVER steals a top-k slot!).
        let cases: &[(usize, usize, f32, f32, f32, f32, usize)] = &[
            (1, 64, 0.95, 0.0, 1.0, 20.0, n as usize),
            (7, 1, 1.0, 0.0, 1.0, 20.0, n as usize),
            (7, 16, 0.95, 0.05, 0.7, 20.0, valid_vocab),
            (16, 64, 0.95, 0.0, 1.0, 20.0, n as usize),
            (16, 64, 1.0, 0.0, 1.0, 0.0, valid_vocab),
        ];

        for (ci, &(m, top_k, top_p, min_p, temp, softcap, eff_vocab)) in cases.iter().enumerate() {
            let xm = x_all.slice_axis(0, 0, m as i64)?;
            xm.eval();

            // Reference FP32 logits (use `try_q4k_head_f32` when available for 0-ULP match).
            let raw_f32 = if let Some(f32_head) = ql.try_q4k_head_f32(&xm)? {
                f32_head
            } else {
                xm.astype(DType::Float32)?.matmul(&w_f32)?
            };
            let capped_f32 = inkling2_lm_head_softcap(&raw_f32, None, eff_vocab, softcap, false)?;
            capped_f32.eval();
            let row0_argmax = capped_f32
                .slice_axis(0, 0, 1)?
                .argmax(-1, Some(false))?
                .to_int32()?[0] as u32;
            let top_anchors: Vec<i32> = vec![row0_argmax as i32, 19, 19 + 179, 0, 1, 2];
            let st = build_test_sampled_tree(m, eff_vocab, &top_anchors, 0xC300 + ci as u64);

            // Deterministic uniforms covering accept + reject + residual paths.
            let child_u: Vec<f32> = (0..m * SAMPLED_TREE_MAX_CHILDREN)
                .map(|i| ((i * 73 + 19) % 1000) as f32 / 1000.0)
                .collect();
            let res_u: Vec<f32> = (0..m)
                .map(|i| ((i * 137 + 41) % 1000) as f32 / 1000.0)
                .collect();

            let cfg = SamplingConfig {
                temperature: Some(f64::from(temp)),
                top_k: Some(top_k as i32),
                top_p: Some(f64::from(top_p)),
                min_p: Some(f64::from(min_p)),
            };

            for suppressed in [None, Some(row0_argmax)] {
                let ((top_ids, top_vals, masses), count) = routes(|| {
                    let (ids, vals, ms) = ql
                        .try_q4k_head_topk64(&xm, eff_vocab, top_k, softcap, suppressed)?
                        .ok_or_else(|| {
                            Error::from_reason(format!("{tag} M={m} topk64 declined"))
                        })?;
                    MxArray::eval_arrays(&[&ids, &vals, &ms])?;
                    Ok((ids, vals, ms))
                })?;
                let expected_p1 = if m <= 2 { col_fam } else { mat_fam };
                assert_eq!(count(expected_p1), 1, "{tag} M={m} case {ci}");
                assert_eq!(count("qmm_matrix_nax_t64_topk64_p2"), 1, "{tag} M={m}");

                if let Some(sup_id) = suppressed {
                    let ids_host = top_ids.to_int32()?;
                    assert!(
                        ids_host.iter().all(|&id| id != sup_id as i32),
                        "{tag} M={m}: suppressed token {sup_id} leaked into top_ids"
                    );
                }

                let sparse_drawn = submit_sampled_tree_rows_sparse_with_uniforms(
                    &top_ids, &top_vals, &masses, eff_vocab, &st, cfg, &child_u, &res_u,
                )?
                .to_int32()?;

                let dense_logits = match suppressed {
                    Some(sup_id) => mask_suppressed_token(&capped_f32, sup_id)?,
                    None => capped_f32.clone(),
                };
                let dense_drawn = submit_sampled_tree_rows_with_uniforms(
                    &dense_logits,
                    &st,
                    cfg,
                    &child_u,
                    &res_u,
                )?
                .to_int32()?;

                if ql.try_q4k_head_f32(&xm)?.is_some() {
                    assert_eq!(
                        sparse_drawn.as_ref(),
                        dense_drawn.as_ref(),
                        "{tag} M={m} top_k={top_k} top_p={top_p} min_p={min_p} cap={softcap} supp={suppressed:?} vocab={eff_vocab}: drawn token mismatch!"
                    );
                } else {
                    // For Q4K M=1 (where try_q4k_head_f32 is not active), verify valid non-suppressed token.
                    for &tok in sparse_drawn.iter() {
                        assert!(tok >= 0 && (tok as usize) < eff_vocab);
                        assert_ne!(Some(tok as u32), suppressed);
                    }
                }
            }
        }

        // 2. Batched 4-lane M = 32 (`4 x 8`) sparse vs dense exact parity with suppressed token!
        let x32 = x_all.slice_axis(0, 0, 32)?;
        x32.eval();
        let raw32 = ql.try_q4k_head_f32(&x32)?.expect("M=32 f32");
        let capped32 = inkling2_lm_head_softcap(&raw32, None, n as usize, 20.0, false)?;
        let sup32 = capped32
            .slice_axis(0, 0, 1)?
            .argmax(-1, Some(false))?
            .to_int32()?[0] as u32;
        let masked32 = mask_suppressed_token(&capped32, sup32)?;
        let trees: Vec<_> = (0..4)
            .map(|lane| build_test_sampled_tree(8, n as usize, &[sup32 as i32, 19], 0xC500 + lane))
            .collect();
        let st_refs: Vec<_> = trees.iter().collect();
        let cfg32 = SamplingConfig {
            temperature: Some(1.0),
            top_k: Some(64),
            top_p: Some(0.95),
            min_p: Some(0.0),
        };
        let make_lane_u = |lane: usize, t_l: usize| -> Result<(Vec<f32>, Vec<f32>)> {
            let cu = (0..t_l * SAMPLED_TREE_MAX_CHILDREN)
                .map(|i| (((lane * 31 + i * 53 + 7) % 997) as f32) / 997.0)
                .collect();
            let ru = (0..t_l)
                .map(|i| (((lane * 47 + i * 89 + 13) % 991) as f32) / 991.0)
                .collect();
            Ok((cu, ru))
        };
        let (top_ids32, top_vals32, masses32) = ql
            .try_q4k_head_topk64(&x32, n as usize, 64, 20.0, Some(sup32))?
            .expect("M=32 topk64");
        let got32 = submit_sampled_tree_rows_sparse_batched(
            &top_ids32,
            &top_vals32,
            &masses32,
            n as usize,
            &st_refs,
            cfg32,
            make_lane_u,
        )?
        .to_int32()?;
        let want32 = submit_sampled_tree_rows_batched(&masked32, &st_refs, cfg32, make_lane_u)?
            .to_int32()?;
        assert_eq!(
            got32.as_ref(),
            want32.as_ref(),
            "{tag} M=32 batched 4-lane sparse vs dense mismatch!"
        );

        // 3. All-NaN row + all-zero tie row:
        //    - With `softcap = 0.0`, exact parity with dense `dflash2_rows_tree_select`
        //      under both `top_p = 0.95` (64/4096 <= 0.05 -> -1) and `top_p = 1.0`
        //      (row 0 NaN -> -1, rows 1..3 zero-tie -> identical valid token).
        //    - With `softcap = 20.0`, fused `topk64` preserves NaN exclusion (`-1`)
        //      instead of letting `clamp(NaN)` turn NaN into a finite logit.
        let mut nan_host = vec![0.0f32; (4 * k) as usize];
        nan_host[0] = f32::NAN;
        let x_nan = MxArray::from_float32(&nan_host, &[4, k])?.astype(DType::BFloat16)?;
        let st4 = build_test_sampled_tree(4, n as usize, &[0, 1], 0xC600);
        let cu4 = vec![0.5f32; 4 * SAMPLED_TREE_MAX_CHILDREN];
        let ru4 = vec![0.5f32; 4];
        let (n_ids0, n_vals0, n_mass0) = ql
            .try_q4k_head_topk64(&x_nan, n as usize, 64, 0.0, None)?
            .expect("nan topk64 cap=0");
        let nan_dense_raw = ql.try_q4k_head_f32(&x_nan)?.expect("nan f32");
        for &tp in &[0.95f64, 1.0f64] {
            let cfg_nan = SamplingConfig {
                temperature: Some(1.0),
                top_k: Some(64),
                top_p: Some(tp),
                min_p: Some(0.0),
            };
            let got_nan = submit_sampled_tree_rows_sparse_with_uniforms(
                &n_ids0, &n_vals0, &n_mass0, n as usize, &st4, cfg_nan, &cu4, &ru4,
            )?
            .to_int32()?;
            let want_nan =
                submit_sampled_tree_rows_with_uniforms(&nan_dense_raw, &st4, cfg_nan, &cu4, &ru4)?
                    .to_int32()?;
            assert_eq!(got_nan[0], -1, "{tag} top_p={tp}: all-NaN row must draw -1");
            assert_eq!(
                got_nan.as_ref(),
                want_nan.as_ref(),
                "{tag} top_p={tp}: NaN + zero-tie parity mismatch"
            );
            if tp == 1.0 {
                assert!(
                    got_nan[1] >= 0,
                    "{tag} top_p=1.0: finite zero-tie row must draw valid token"
                );
            }
        }
        let (n_ids20, n_vals20, n_mass20) = ql
            .try_q4k_head_topk64(&x_nan, n as usize, 64, 20.0, None)?
            .expect("nan topk64 cap=20");
        let cfg_tp1 = SamplingConfig {
            temperature: Some(1.0),
            top_k: Some(64),
            top_p: Some(1.0),
            min_p: Some(0.0),
        };
        let got_nan20 = submit_sampled_tree_rows_sparse_with_uniforms(
            &n_ids20, &n_vals20, &n_mass20, n as usize, &st4, cfg_tp1, &cu4, &ru4,
        )?
        .to_int32()?;
        assert_eq!(
            got_nan20[0], -1,
            "{tag} cap=20: all-NaN row must still draw -1"
        );
        assert!(
            got_nan20[1] >= 0,
            "{tag} cap=20 top_p=1.0: finite zero-tie row must draw valid token"
        );
    }
    Ok(())
}

/// Regression test for zero-new-pipeline `skip_mass + ascending` flags in
/// `q4k_matrix_nax_topk64` (`try_q4k_head_topk64_ascending_no_mass`):
/// - Exact row-wise reverse of `try_q4k_head_topk64` (including tie-breaking
///   and both `k_out <= 32` and `k_out > 32`) across `M = 1, 2, 7, 14, 21, 28`
///   for both `Q4_K` and `Q4_KU`.
/// - Deterministic zero `[M, 3]` uint32 `masses` (while `flags = 0` computes
///   real non-zero full-vocab `admitted` mass).
/// - `mx::compile` CSE isolation: calling `try_q4k_head_topk64` (`flags = 0`)
///   and `try_q4k_head_topk64_ascending_no_mass` (`skip_mass | ascending`) on
///   the exact same input inside ONE compiled graph dispatches both separately
///   and never conflates their outputs.
/// - Widened `a4g64@t64` `M = 2..=7` `a4g64_matrix_nax` dispatch with
///   `q4k_matrix_splits` on `N = 1664, K = 6656` (`splits = 2` on 40 cores).
#[test]
fn q4k_and_q4ku_topk64_ascending_no_mass_parity_and_compile_cse() -> Result<()> {
    use mlx_core::compiled_graph::{erase_compiled_graphs_matching, invoke_compiled_graph};

    if !unsafe { mlx_sys::mlx_kquant_q4k_matrix_nax_supported() } {
        eprintln!("skipping: Apple10+ Q4K MatmulLaneQuads kernels unavailable on this device");
        return Ok(());
    }

    let (n, k) = (4096i64, 512i64);
    let valid_vocab = 3000usize;
    let tie_targets: Vec<(usize, usize)> = (1..=12).map(|i| (19usize, 19 + i * 179)).collect();

    for &(uniform, tag, col_fam, mat_fam) in &[
        (
            false,
            "Q4K",
            "qmm_matrix_nax_t64_col_topk64_p1",
            "qmm_matrix_nax_t64_topk64_p1",
        ),
        (
            true,
            "Q4KU",
            "qmm_matrix_nax_t64_u_col_topk64_p1",
            "qmm_matrix_nax_t64_u_topk64_p1",
        ),
    ] {
        let ql = clean_q4k_head_fixture(
            n,
            k,
            0xD100 + u64::from(uniform),
            uniform,
            &tie_targets,
            Some(valid_vocab),
        )?;
        let x_all = bf16_input(&[28, k], 0xD200 + u64::from(uniform))?;

        // 1. Exact reverse parity across `M = 1, 2, 7, 14, 21, 28`,
        //    `top_k = 1, 16, 32, 33, 64`, `softcap = 0.0 / 20.0`, and
        //    `suppressed = None / Some(row0_top)`.
        let sweep: &[(usize, usize, f32, usize)] = &[
            (1, 16, 0.0, valid_vocab),
            (1, 64, 20.0, n as usize),
            (2, 1, 0.0, valid_vocab),
            (2, 16, 0.0, valid_vocab),
            (2, 33, 20.0, valid_vocab),
            (2, 64, 0.0, n as usize),
            (7, 1, 20.0, valid_vocab),
            (7, 16, 0.0, valid_vocab),
            (7, 32, 0.0, valid_vocab),
            (7, 33, 20.0, valid_vocab),
            (7, 64, 20.0, n as usize),
            (14, 16, 0.0, valid_vocab),
            (14, 64, 20.0, valid_vocab),
            (21, 16, 0.0, valid_vocab),
            (21, 64, 0.0, n as usize),
            (28, 16, 0.0, valid_vocab),
            (28, 64, 20.0, valid_vocab),
        ];

        for &(m, top_k, softcap, eff_vocab) in sweep {
            let xm = x_all.slice_axis(0, 0, m as i64)?;
            xm.eval();

            let (desc_ids0, _, _) = ql
                .try_q4k_head_topk64(&xm, eff_vocab, top_k, softcap, None)?
                .ok_or_else(|| Error::from_reason(format!("{tag} M={m} topk64 declined")))?;
            let row0_top = desc_ids0.to_int32()?[0] as u32;

            for suppressed in [None, Some(row0_top)] {
                let (d_ids, d_vals, d_mass) = ql
                    .try_q4k_head_topk64(&xm, eff_vocab, top_k, softcap, suppressed)?
                    .expect("descending topk64");
                MxArray::eval_arrays(&[&d_ids, &d_vals, &d_mass])?;

                let ((a_ids, a_vals, a_mass), count) = routes(|| {
                    let (ids, vals, ms) = ql
                        .try_q4k_head_topk64_ascending_no_mass(
                            &xm, eff_vocab, top_k, softcap, suppressed,
                        )?
                        .ok_or_else(|| {
                            Error::from_reason(format!("{tag} M={m} asc topk64 declined"))
                        })?;
                    MxArray::eval_arrays(&[&ids, &vals, &ms])?;
                    Ok((ids, vals, ms))
                })?;

                let expected_p1 = if m <= 2 { col_fam } else { mat_fam };
                assert_eq!(
                    count(expected_p1),
                    1,
                    "{tag} M={m} K={top_k}: expected {expected_p1}"
                );
                assert_eq!(
                    count("qmm_matrix_nax_t64_topk64_p2"),
                    1,
                    "{tag} M={m} K={top_k}: expected p2"
                );

                assert_eq!(a_ids.shape()?.as_ref(), &[m as i64, top_k as i64]);
                assert_eq!(a_vals.shape()?.as_ref(), &[m as i64, top_k as i64]);
                assert_eq!(a_mass.shape()?.as_ref(), &[m as i64, 3]);
                assert_eq!(a_mass.dtype()?, DType::Uint32);

                let d_ids_h = d_ids.to_int32()?;
                let d_vals_h = d_vals.to_float32()?;
                let d_mass_h = d_mass.to_uint32()?;
                let a_ids_h = a_ids.to_int32()?;
                let a_vals_h = a_vals.to_float32()?;
                let a_mass_h = a_mass.to_uint32()?;

                assert!(
                    a_mass_h.iter().all(|&v| v == 0u32),
                    "{tag} M={m} K={top_k}: skip_mass must write deterministic zero masses, got {:?}",
                    &a_mass_h[..a_mass_h.len().min(9)]
                );
                let expected_adm = (eff_vocab - usize::from(suppressed.is_some())) as u32;
                for row in 0..m {
                    assert_eq!(
                        d_mass_h[row * 3 + 2],
                        expected_adm,
                        "{tag} M={m} row={row}: descending mass admitted mismatch"
                    );
                    let d_row_ids = &d_ids_h[row * top_k..(row + 1) * top_k];
                    let d_row_vals = &d_vals_h[row * top_k..(row + 1) * top_k];
                    let a_row_ids = &a_ids_h[row * top_k..(row + 1) * top_k];
                    let a_row_vals = &a_vals_h[row * top_k..(row + 1) * top_k];
                    for idx in 0..top_k {
                        let rev = top_k - 1 - idx;
                        assert_eq!(
                            a_row_ids[idx], d_row_ids[rev],
                            "{tag} M={m} K={top_k} cap={softcap} supp={suppressed:?} row={row} idx={idx}: id mismatch"
                        );
                        assert_eq!(
                            a_row_vals[idx].to_bits(),
                            d_row_vals[rev].to_bits(),
                            "{tag} M={m} K={top_k} cap={softcap} supp={suppressed:?} row={row} idx={idx}: val bits mismatch"
                        );
                    }
                }
            }
        }

        // 2. Exact all-zero tie-breaking (smallest ID at `top_k - 1`) and
        //    all-NaN row handling for `M = 2` (col) and `M = 7` (matrix).
        for m in [2i64, 7] {
            let x_zero = MxArray::zeros(&[m, k], Some(DType::BFloat16))?;
            for top_k in [16usize, 64] {
                let (z_ids, z_vals, z_mass) = ql
                    .try_q4k_head_topk64_ascending_no_mass(&x_zero, valid_vocab, top_k, 0.0, None)?
                    .expect("zero tie asc topk64");
                MxArray::eval_arrays(&[&z_ids, &z_vals, &z_mass])?;
                let z_ids_h = z_ids.to_int32()?;
                let z_vals_h = z_vals.to_float32()?;
                let z_mass_h = z_mass.to_uint32()?;
                let want_tie: Vec<i32> = (0..top_k as i32).rev().collect();
                assert!(z_vals_h.iter().all(|&v| v == 0.0));
                assert!(z_mass_h.iter().all(|&v| v == 0u32));
                for row in 0..m as usize {
                    assert_eq!(
                        &z_ids_h[row * top_k..(row + 1) * top_k],
                        want_tie.as_slice(),
                        "{tag} M={m} K={top_k} row={row}: zero tie order mismatch"
                    );
                }
            }

            let mut nan_host = vec![0.0f32; (m * k) as usize];
            nan_host[0] = f32::NAN;
            let x_nan = MxArray::from_float32(&nan_host, &[m, k])?.astype(DType::BFloat16)?;
            let (n_ids, n_vals, n_mass) = ql
                .try_q4k_head_topk64_ascending_no_mass(&x_nan, valid_vocab, 64, 20.0, None)?
                .expect("nan asc topk64");
            MxArray::eval_arrays(&[&n_ids, &n_vals, &n_mass])?;
            let n_ids_h = n_ids.to_int32()?;
            let n_vals_h = n_vals.to_float32()?;
            let n_mass_h = n_mass.to_uint32()?;
            assert!(
                n_ids_h[..64].iter().all(|&id| id == -1),
                "{tag} M={m}: all-NaN row must produce -1 ids"
            );
            assert!(
                n_vals_h[..64].iter().all(|&v| v == f32::NEG_INFINITY),
                "{tag} M={m}: all-NaN row must produce -inf vals"
            );
            assert!(n_mass_h.iter().all(|&v| v == 0u32));
        }

        // 3. `mx::compile` CSE isolation: calling `flags = 0` and
        //    `skip_mass | ascending` on the exact same input in ONE compiled
        //    graph must dispatch both separately and never conflate outputs.
        let fn_id = 0x7F00_0000_0001_0000u64 + u64::from(uniform);
        let x7 = x_all.slice_axis(0, 0, 7)?;
        x7.eval();
        let (outs, count) = routes(|| {
            let mut builder = |args: &[MxArray]| -> Result<Vec<MxArray>> {
                let (d_ids, d_vals, d_mass) = ql
                    .try_q4k_head_topk64(&args[0], valid_vocab, 16, 0.0, None)?
                    .expect("compiled desc topk64");
                let (a_ids, a_vals, a_mass) = ql
                    .try_q4k_head_topk64_ascending_no_mass(&args[0], valid_vocab, 16, 0.0, None)?
                    .expect("compiled asc topk64");
                Ok(vec![d_ids, d_vals, d_mass, a_ids, a_vals, a_mass])
            };
            let outs = invoke_compiled_graph(fn_id, &[&x7], 6, false, &mut builder)?
                .expect("compiled CSE isolation graph must succeed");
            let refs: Vec<&MxArray> = outs.iter().collect();
            MxArray::eval_arrays(&refs)?;
            Ok(outs)
        })?;
        erase_compiled_graphs_matching(u64::MAX, fn_id);

        assert_eq!(
            count("qmm_matrix_nax_t64_topk64_p2"),
            2,
            "{tag}: mx::compile CSE must NOT conflate flags=0 and skip_mass|ascending"
        );
        let d_ids_c = outs[0].to_int32()?;
        let d_vals_c = outs[1].to_float32()?;
        let d_mass_c = outs[2].to_uint32()?;
        let a_ids_c = outs[3].to_int32()?;
        let a_vals_c = outs[4].to_float32()?;
        let a_mass_c = outs[5].to_uint32()?;
        assert!(
            a_mass_c.iter().all(|&v| v == 0u32),
            "{tag}: compiled skip_mass output must have zero masses"
        );
        for row in 0..7usize {
            assert_eq!(
                d_mass_c[row * 3 + 2],
                valid_vocab as u32,
                "{tag}: compiled flags=0 output must retain full-vocab mass"
            );
            for idx in 0..16usize {
                let rev = 15 - idx;
                assert_eq!(a_ids_c[row * 16 + idx], d_ids_c[row * 16 + rev]);
                assert_eq!(
                    a_vals_c[row * 16 + idx].to_bits(),
                    d_vals_c[row * 16 + rev].to_bits()
                );
            }
        }
    }

    // 4. Widened `a4g64@t64` `M = 2..=7` with `q4k_matrix_splits` on
    //    `conv_proj` shape (`N = 1664, K = 6656`, 52 tiles -> `splits = 2` on
    //    40 cores): verify `col_m2` (M=2) and `m8` (M=3, 7) dispatch with
    //    `splits = 2` and match FP32 reference.
    let cores = unsafe { mlx_sys::mlx_gpu_core_count() };
    if 1664 / 32 >= cores {
        let ql = a4g64_tiled_projection(1664, 6656, 0xD464)?;
        let w_f32 = ql
            .dequantized_weight()?
            .astype(DType::Float32)?
            .transpose(None)?;
        w_f32.eval();
        let x7 = bf16_input(&[7, 6656], 0xD465)?;
        let ref_all = x7.astype(DType::Float32)?.matmul(&w_f32)?.to_float32()?;
        for m in [2i64, 3, 7] {
            let xm = x7.slice_axis(0, 0, m)?;
            xm.eval();
            let (got, cnt) = routes(|| {
                let y = ql.forward(&xm)?;
                y.eval();
                y.astype(DType::Float32)?.to_float32()
            })?;
            let expected_fam = if m == 2 {
                "a4g64_matrix_nax_t64_col"
            } else {
                "a4g64_matrix_nax_t64"
            };
            assert_eq!(cnt(expected_fam), 1, "a4g64 N=1664 K=6656 M={m}");
            if cores == 40 {
                assert_eq!(
                    cnt("qmm_m8_nax_splits2"),
                    1,
                    "a4g64 N=1664 K=6656 M={m} must use splits=2 on 40 cores"
                );
            }
            let total = (m * 1664) as usize;
            let (mut worst, mut peak) = (0.0f32, 0.0f32);
            for i in 0..total {
                assert!(got[i].is_finite(), "a4g64 M={m} idx={i} non-finite");
                worst = worst.max((got[i] - ref_all[i]).abs());
                peak = peak.max(ref_all[i].abs());
            }
            assert!(
                worst <= 3e-2 * peak,
                "a4g64 N=1664 K=6656 M={m}: worst={worst} > 3% of peak={peak}"
            );
        }
    }

    // 5. Widened `a4g64@t64` `M = 2..=7` on Muse-Glimmer `down_proj` shape
    //    (`N = 6656, K = 19968`, 208 tiles, 624 groups -> `splits = 4` on 40
    //    cores with `begin = 0, 156, 312, 468`, exercising `begin % 8 == 4`
    //    scale/bias `sub_g64` indexing in both `col_m2` and `m8`).
    if 6656 / 32 >= cores {
        let ql = a4g64_tiled_projection(6656, 19_968, 0xD466)?;
        let w_f32 = ql
            .dequantized_weight()?
            .astype(DType::Float32)?
            .transpose(None)?;
        w_f32.eval();
        let x7 = bf16_input(&[7, 19_968], 0xD467)?;
        let ref_all = x7.astype(DType::Float32)?.matmul(&w_f32)?.to_float32()?;
        for m in [2i64, 3, 7] {
            let xm = x7.slice_axis(0, 0, m)?;
            xm.eval();
            let (got, cnt) = routes(|| {
                let y = ql.forward(&xm)?;
                y.eval();
                y.astype(DType::Float32)?.to_float32()
            })?;
            let expected_fam = if m == 2 {
                "a4g64_matrix_nax_t64_col"
            } else {
                "a4g64_matrix_nax_t64"
            };
            assert_eq!(cnt(expected_fam), 1, "a4g64 N=6656 K=19968 M={m}");
            if cores == 40 {
                assert_eq!(
                    cnt("qmm_m8_nax_splits4"),
                    1,
                    "a4g64 N=6656 K=19968 M={m} must use splits=4 (begin%8==4) on 40 cores"
                );
            }
            let total = (m * 6656) as usize;
            let (mut worst, mut peak) = (0.0f32, 0.0f32);
            for i in 0..total {
                assert!(got[i].is_finite(), "a4g64 splits4 M={m} idx={i} non-finite");
                worst = worst.max((got[i] - ref_all[i]).abs());
                peak = peak.max(ref_all[i].abs());
            }
            assert!(
                worst <= 3e-2 * peak,
                "a4g64 N=6656 K=19968 M={m}: worst={worst} > 3% of peak={peak}"
            );
        }
    }

    Ok(())
}

/// Wave 2-B M5 Max silicon benchmark on exact Muse-Glimmer `lm_head` shape
/// (`N = 202048, K = 6656`) for `Q4_K` and `Q4_KU`:
/// - Target sampled `lm_head` + `softcap` + `tree_select` (`M = 1, 7, 16, 28, 32`, `top_k=64, top_p=0.95, T=1.0`)
/// - Greedy `M = 1, 2` zero-DRAM `argmax` (`softcap=20.0`)
#[test]
#[ignore = "M5 Max silicon benchmark; run with -- --ignored --nocapture"]
fn bench_m5_max_wave2b_q4k_lm_head_fusion() -> Result<()> {
    use mlx_core::models::inkling2::kernels::{
        inkling2_lm_head_softcap, inkling2_lm_head_softcap_argmax,
    };
    use mlx_core::models::qwen3_5::verify_tree::sampled::{
        SAMPLED_TREE_MAX_CHILDREN, submit_sampled_tree_rows_batched,
        submit_sampled_tree_rows_sparse_batched, submit_sampled_tree_rows_sparse_with_uniforms,
        submit_sampled_tree_rows_with_uniforms,
    };
    use mlx_core::sampling::SamplingConfig;
    use std::time::Instant;

    let (n, k) = (202_048i64, 6656i64);
    let iters = 25usize;
    let warmup = 6usize;

    let median_ms = |mut samples: Vec<f64>| -> f64 {
        samples.sort_by(|a, b| a.total_cmp(b));
        samples[samples.len() / 2]
    };

    for &(uniform, tag) in &[(false, "Q4_K"), (true, "Q4_KU")] {
        let ql = clean_q4k_head_fixture(n, k, 0xE100 + u64::from(uniform), uniform, &[], None)?;
        let x32 = bf16_input(&[32, k], 0xE200 + u64::from(uniform))?;

        // GPU P-state warmup.
        for _ in 0..10 {
            let y = ql
                .try_q4k_head_topk64(&x32.slice_axis(0, 0, 7)?, n as usize, 64, 20.0, None)?
                .unwrap();
            MxArray::eval_arrays(&[&y.0, &y.1, &y.2])?;
        }

        println!(
            "\n=== {tag} Muse-Glimmer lm_head (N={n}, K={k}) — Target Sampled (T=1.0, top_k=64, top_p=0.95, cap=20) ==="
        );
        let cfg = SamplingConfig {
            temperature: Some(1.0),
            top_k: Some(64),
            top_p: Some(0.95),
            min_p: Some(0.0),
        };
        for &m in &[1usize, 7, 16, 28, 32] {
            let xm = x32.slice_axis(0, 0, m as i64)?;
            xm.eval();
            let trees: Vec<_> = if m <= 16 {
                vec![build_test_sampled_tree(m, n as usize, &[0, 1, 2], 0xE300)]
            } else {
                let chunk = m / 4;
                (0..4)
                    .map(|l| build_test_sampled_tree(chunk, n as usize, &[0, 1, 2], 0xE300 + l))
                    .collect()
            };
            let st_refs: Vec<_> = trees.iter().collect();
            let cu_solo = vec![0.5f32; m * SAMPLED_TREE_MAX_CHILDREN];
            let ru_solo = vec![0.5f32; m];

            let run_base = || -> Result<()> {
                let raw = match ql.try_q4k_head_f32(&xm)? {
                    Some(l) => l,
                    None => ql.forward_keep_f32(&xm)?,
                };
                let capped = inkling2_lm_head_softcap(&raw, None, n as usize, 20.0, false)?;
                let drawn = if st_refs.len() == 1 {
                    submit_sampled_tree_rows_with_uniforms(
                        &capped, st_refs[0], cfg, &cu_solo, &ru_solo,
                    )?
                } else {
                    submit_sampled_tree_rows_batched(&capped, &st_refs, cfg, |_, t_l| {
                        Ok((
                            vec![0.5f32; t_l * SAMPLED_TREE_MAX_CHILDREN],
                            vec![0.5f32; t_l],
                        ))
                    })?
                };
                drawn.eval();
                Ok(())
            };
            for _ in 0..warmup {
                run_base()?;
            }
            let mut base_s = Vec::with_capacity(iters);
            for _ in 0..iters {
                let t0 = Instant::now();
                run_base()?;
                base_s.push(t0.elapsed().as_secs_f64() * 1e3);
            }

            let run_fused = || -> Result<()> {
                let (top_ids, top_vals, masses) = ql
                    .try_q4k_head_topk64(&xm, n as usize, 64, 20.0, None)?
                    .unwrap();
                let drawn = if st_refs.len() == 1 {
                    submit_sampled_tree_rows_sparse_with_uniforms(
                        &top_ids, &top_vals, &masses, n as usize, st_refs[0], cfg, &cu_solo,
                        &ru_solo,
                    )?
                } else {
                    submit_sampled_tree_rows_sparse_batched(
                        &top_ids,
                        &top_vals,
                        &masses,
                        n as usize,
                        &st_refs,
                        cfg,
                        |_, t_l| {
                            Ok((
                                vec![0.5f32; t_l * SAMPLED_TREE_MAX_CHILDREN],
                                vec![0.5f32; t_l],
                            ))
                        },
                    )?
                };
                drawn.eval();
                Ok(())
            };
            for _ in 0..warmup {
                run_fused()?;
            }
            let mut fused_s = Vec::with_capacity(iters);
            for _ in 0..iters {
                let t0 = Instant::now();
                run_fused()?;
                fused_s.push(t0.elapsed().as_secs_f64() * 1e3);
            }

            let b_ms = median_ms(base_s);
            let f_ms = median_ms(fused_s);
            println!(
                "  M={m:2}: baseline(f32+cap+mass+select)={b_ms:6.3} ms  fused(topk64+sparse)={f_ms:6.3} ms  delta={:+.3} ms ({:.2}x)",
                f_ms - b_ms,
                b_ms / f_ms
            );
        }

        println!(
            "\n=== {tag} Muse-Glimmer lm_head (N={n}, K={k}) — Greedy M=1..2 Argmax (cap=20) ==="
        );
        for &m in &[1i64, 2] {
            let xm = x32.slice_axis(0, 0, m)?;
            xm.eval();
            let run_base = || -> Result<()> {
                let raw = match ql.try_q4k_head_f32(&xm)? {
                    Some(l) => l,
                    None => ql.forward_keep_f32(&xm)?,
                };
                let ids = inkling2_lm_head_softcap_argmax(&raw, None, n as usize, 20.0, false)?;
                ids.eval();
                Ok(())
            };
            for _ in 0..warmup {
                run_base()?;
            }
            let mut base_a = Vec::with_capacity(iters);
            for _ in 0..iters {
                let t0 = Instant::now();
                run_base()?;
                base_a.push(t0.elapsed().as_secs_f64() * 1e3);
            }

            let run_fused = || -> Result<()> {
                let ids = ql.try_q4k_head_argmax(&xm, 20.0)?.unwrap();
                ids.eval();
                Ok(())
            };
            for _ in 0..warmup {
                run_fused()?;
            }
            let mut fused_a = Vec::with_capacity(iters);
            for _ in 0..iters {
                let t0 = Instant::now();
                run_fused()?;
                fused_a.push(t0.elapsed().as_secs_f64() * 1e3);
            }
            let b_ms = median_ms(base_a);
            let f_ms = median_ms(fused_a);
            println!(
                "  M={m:2}: baseline(f32+cap_argmax)={b_ms:6.3} ms  fused(col_argmax)={f_ms:6.3} ms  delta={:+.3} ms ({:.2}x)",
                f_ms - b_ms,
                b_ms / f_ms
            );
        }
    }
    Ok(())
}

/// Prefill Wave A M5 Max silicon microbenchmark across Muse-Glimmer shapes
/// (`M = 2048`) for `Q4_KU`, `Q4_K`, `Q5_K`, `IQ3_S`, and `Q6_K` (plus
/// real `Muse-Glimmer-1.5-30B-UD-IQ4_XS.gguf` weight distribution parity).
#[test]
#[ignore = "M5 Max silicon benchmark; run with -- --ignored --nocapture"]
fn bench_m5_max_prefill_wave_a() -> Result<()> {
    use mlx_core::utils::gguf::{GgufLoadOptions, load_gguf_tensor, parse_gguf};
    use std::fs::File;
    use std::io::BufReader;
    use std::path::Path;
    use std::time::Instant;

    let m = 2048i64;
    let warmup = 3usize;
    let iters = 12usize;

    let measure = |label: &str, flops: f64, run: &dyn Fn() -> Result<()>| -> Result<(f64, f64)> {
        for _ in 0..warmup {
            run()?;
        }
        let mut samples = Vec::with_capacity(iters);
        for _ in 0..iters {
            let t0 = Instant::now();
            run()?;
            samples.push(t0.elapsed().as_secs_f64() * 1e3);
        }
        let mut sorted = samples.clone();
        sorted.sort_by(|a, b| a.total_cmp(b));
        let best_ms = sorted[0];
        let med_ms = sorted[sorted.len() / 2];
        let best_tf = flops / (best_ms * 1e-3) / 1e12;
        let med_tf = flops / (med_ms * 1e-3) / 1e12;
        println!(
            "  {label:<34} best={best_ms:6.3} ms ({best_tf:5.1} TF)  med={med_ms:6.3} ms ({med_tf:5.1} TF)"
        );
        Ok((best_ms, med_ms))
    };

    // Pre-build inputs for K = 6656, 19968, 4096.
    let x_6656 = bf16_input(&[1, m, 6656], 0x5A01)?;
    let x_19968 = bf16_input(&[1, m, 19968], 0x5A02)?;
    let x_4096 = bf16_input(&[1, m, 4096], 0x5A03)?;
    let gate_19968 = bf16_input(&[1, m, 19968], 0x5A04)?;
    let pre_6656 = PreparedInt8Prefill::try_new(&x_6656)?.expect("pre 6656");
    let pre_19968 = PreparedInt8Prefill::try_new(&x_19968)?.expect("pre 19968");
    let pre_4096 = PreparedInt8Prefill::try_new(&x_4096)?.expect("pre 4096");
    MxArray::eval_arrays(&[
        &pre_6656.xq,
        &pre_6656.x_sa,
        &pre_6656.x_ysum,
        &pre_19968.xq,
        &pre_19968.x_sa,
        &pre_19968.x_ysum,
        &pre_4096.xq,
        &pre_4096.x_sa,
        &pre_4096.x_ysum,
    ])?;

    let build_proj = |tag: &str, n: i64, k: i64, seed: u64| -> Result<QuantizedLinear> {
        match tag {
            "Q4_KU" => clean_q4k_head_fixture(n, k, seed, true, &[], None),
            "Q4_K" => clean_q4k_head_fixture(n, k, seed, false, &[], None),
            "Q5_K" => projection(GgufTensorType::Q5K, n, k, seed),
            "IQ3_S" => projection(GgufTensorType::IQ3S, n, k, seed),
            "Q6_K" => projection(GgufTensorType::Q6K, n, k, seed),
            _ => unreachable!(),
        }
    };

    let shapes: &[(&str, i64, i64)] = &[
        ("gate_proj (19968x6656)", 19968, 6656),
        ("down_proj (6656x19968)", 6656, 19968),
        ("qkv (4608x6656)", 4608, 6656),
        ("o_in (4096x6656)", 4096, 6656),
        ("o_out (6656x4096)", 6656, 4096),
        ("qkvg (8704x6656)", 8704, 6656),
    ];

    let filter = std::env::var("WAVE_A_FILTER").unwrap_or_default();

    for (ti, &tag) in ["Q4_KU", "Q4_K", "Q5_K", "IQ3_S", "Q6_K"]
        .iter()
        .enumerate()
    {
        if !filter.is_empty() && !filter.split(',').any(|f| f.eq_ignore_ascii_case(tag)) {
            continue;
        }
        println!("\n=== {tag} (M={m}) ===");
        for (si, &(sname, n, k)) in shapes.iter().enumerate() {
            let ql = build_proj(tag, n, k, 0x7000 + (ti as u64) * 32 + si as u64)?;
            let (x_ref, pre_ref) = match k {
                6656 => (&x_6656, &pre_6656),
                19968 => (&x_19968, &pre_19968),
                4096 => (&x_4096, &pre_4096),
                _ => unreachable!(),
            };
            let flops = 2.0 * (m as f64) * (n as f64) * (k as f64);
            let use_i8 = ql.supports_int8_prefill();
            let label = if use_i8 {
                format!("{sname} [i8]")
            } else {
                format!("{sname} [bf16]")
            };
            measure(&label, flops, &|| {
                let y = if use_i8 {
                    ql.forward_int8_prefill(pre_ref)?.expect("i8 forward")
                } else {
                    ql.forward(x_ref)?
                };
                MxArray::eval_arrays(&[&y])?;
                Ok(())
            })?;

            if sname.starts_with("gate_proj") {
                if ql
                    .try_swiglu_i8out_int8_prefill(&pre_6656, &gate_19968)?
                    .is_some()
                {
                    measure("up_swiglu_i8out (19968x6656)", flops, &|| {
                        let out = ql
                            .try_swiglu_i8out_int8_prefill(&pre_6656, &gate_19968)?
                            .expect("swiglu_i8out");
                        MxArray::eval_arrays(&[&out.xq, &out.x_sa, &out.x_ysum])?;
                        Ok(())
                    })?;
                } else if use_i8 {
                    measure("up_swiglu (19968x6656) [i8]", flops, &|| {
                        let y = ql
                            .try_store_epilogue_int8_prefill(
                                &pre_6656,
                                &gate_19968,
                                StoreEpilogue::Swiglu,
                            )?
                            .expect("swiglu");
                        MxArray::eval_arrays(&[&y])?;
                        Ok(())
                    })?;
                }
            }
        }
    }

    // Real Muse-Glimmer-1.5-30B-UD-IQ4_XS.gguf weight accuracy verification.
    let gguf_path = Path::new(
        "/Users/brooklyn/models/muse-glimmer-1.5-30b-gguf/Muse-Glimmer-1.5-30B-UD-IQ4_XS.gguf",
    );
    if gguf_path.exists() && std::env::var("WAVE_A_SKIP_GGUF").is_err() {
        println!("\n=== Real Muse-Glimmer-1.5-30B-UD-IQ4_XS.gguf Accuracy Parity (M=256) ===");
        let gguf = parse_gguf(gguf_path)?;
        let mut reader = BufReader::new(
            File::open(gguf_path).map_err(|e| Error::from_reason(format!("open gguf: {e}")))?,
        );
        let opts = GgufLoadOptions {
            import_k_quants: true,
            ..Default::default()
        };
        let target_types = [
            GgufTensorType::Q4K,
            GgufTensorType::Q5K,
            GgufTensorType::IQ3S,
            GgufTensorType::Q6K,
        ];
        for want_ty in target_types {
            let tinfo = gguf
                .tensors
                .iter()
                .find(|t| {
                    t.tensor_type == want_ty
                        && t.dims.len() == 2
                        && (t.dims[0] as i64) % 256 == 0
                        && (t.dims[1] as i64) % 64 == 0
                        && t.name.contains("blk.")
                })
                .unwrap_or_else(|| panic!("expected real GGUF tensor of type {want_ty:?}"));
            let loaded = load_gguf_tensor(&mut reader, &gguf, tinfo, opts)?;
            let stem = tinfo.name.strip_suffix(".weight").unwrap_or(&tinfo.name);
            let mut params: HashMap<String, MxArray> = HashMap::new();
            for (k, v) in loaded {
                if let Some(sfx) = k.strip_prefix(stem) {
                    params.insert(format!("p{sfx}"), v);
                }
            }
            let fmt = want_ty.k_quant_format().expect("kquant format");
            let mode = parse_mode_str(Some(fmt.mlx_mode())).expect("mode");
            let mut tiled = Vec::new();
            let ql = try_build_kquant_quantized_linear_tiled(
                &params,
                "p",
                mode,
                KQuantLayout::RowMajor,
                "qwen3_5",
                &mut tiled,
            )?
            .expect("build real tensor");
            let expect_i8 = want_ty != GgufTensorType::Q6K;
            assert_eq!(
                ql.supports_int8_prefill(),
                expect_i8,
                "{want_ty:?} ({}) INT8 routing mismatch",
                tinfo.name
            );
            ql.eval_packed_arrays("real gguf tensor")?;
            let k_dim = tinfo.dims[0] as i64;
            let n_dim = tinfo.dims[1] as i64;
            let x_acc = bf16_input(&[1, 256, k_dim], 0x9999)?;
            let pre_acc = PreparedInt8Prefill::try_new(&x_acc)?.expect("pre_acc");
            let w_f32 = ql.dequantized_weight()?.astype(DType::Float32)?;
            let ref_f32 = x_acc
                .reshape(&[256, k_dim])?
                .astype(DType::Float32)?
                .matmul(&w_f32.transpose(None)?)?
                .to_float32()?;
            let got = if expect_i8 {
                ql.forward_int8_prefill(&pre_acc)?.expect("i8 real")
            } else {
                ql.forward(&x_acc)?
            };
            let got_f32 = got.astype(DType::Float32)?.to_float32()?;
            let (mut dot, mut rn2, mut gn2, mut d2, mut max_abs) =
                (0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64);
            for (idx, (&rv, &gv)) in ref_f32.iter().zip(got_f32.iter()).enumerate() {
                assert!(
                    rv.is_finite() && gv.is_finite(),
                    "{want_ty:?} ({}) non-finite at idx={idx}: ref={rv} got={gv}",
                    tinfo.name
                );
                let rf = f64::from(rv);
                let gf = f64::from(gv);
                dot += rf * gf;
                rn2 += rf * rf;
                gn2 += gf * gf;
                let diff = (gf - rf).abs();
                d2 += diff * diff;
                if diff > max_abs {
                    max_abs = diff;
                }
            }
            let cos = dot / (rn2.sqrt() * gn2.sqrt()).max(1e-12);
            let rel_l2 = (d2 / rn2.max(1e-12)).sqrt();
            println!(
                "  {want_ty:?} ({} [{n_dim}x{k_dim}], i8={}): cos={cos:.6}  relL2={rel_l2:.5e}  max_abs={max_abs:.4e}",
                tinfo.name,
                ql.supports_int8_prefill()
            );
            assert!(
                cos > 0.9999 && rel_l2 < 0.01,
                "{want_ty:?} ({}) real GGUF parity out of tolerance: cos={cos:.6} relL2={rel_l2:.5e}",
                tinfo.name
            );
        }
    }

    Ok(())
}
