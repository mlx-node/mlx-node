//! The device rows of a sampled DFlash2 cycle against the filter chain
//! (`sampling::sampling_distribution`): the tokens a row keeps, their
//! probabilities, the draws, and the turns the kernels do not take.

use std::time::Instant;

use napi::Result;
use rand::SeedableRng;
use rand::rngs::StdRng;

use crate::dspark_device_sampled_tests as device_sampled;
use mlx_core::array::{DType, MxArray};
use mlx_core::engine::backend::DsparkProposal;
use mlx_core::engine::dspark_turn::{
    TEST_SAMPLED_ROWS, accept_dspark_proposal, sampled_rows_take, submit_sampled_rows,
};
use mlx_core::engine::params::ChatParams;
use mlx_core::sampling::{SamplingConfig, SparseDistribution, sampling_distribution};

const VOCAB: usize = 248_320;
/// f32 softmax of up to 256 kept terms: the chain itself is up to 13 ulp
/// from the f64 law on these rows.
const ULP_BOUND: u64 = 32;
const ROWS: usize = 8;

fn metal() -> bool {
    unsafe { mlx_sys::mlx_metal_is_available() }
}

struct Xorshift(u64);

impl Xorshift {
    fn new(seed: u64) -> Self {
        Self(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1)
    }
    fn next(&mut self) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 11) as f64 / (1u64 << 53) as f64
    }
    fn below(&mut self, bound: usize) -> usize {
        ((self.next() * bound as f64) as usize).min(bound - 1)
    }
}

fn config(temperature: f64, top_k: i32, top_p: f64, min_p: f64) -> SamplingConfig {
    SamplingConfig {
        temperature: Some(temperature),
        top_k: Some(top_k),
        top_p: Some(top_p),
        min_p: Some(min_p),
    }
}

fn params(config: SamplingConfig) -> ChatParams {
    mlx_core::engine::extract_chat_params(&mlx_core::engine::types::ChatConfig {
        temperature: config.temperature,
        top_p: config.top_p,
        top_k: config.top_k,
        min_p: config.min_p,
        ..Default::default()
    })
}

/// A bell of logits with `peaks` tokens far above it.
fn peaked(vocab: usize, peaks: usize, seed: u64) -> Vec<f32> {
    let mut rng = Xorshift::new(seed);
    let mut row: Vec<f32> = (0..vocab)
        .map(|_| (2.0 * (rng.next() + rng.next() + rng.next() + rng.next() - 2.0)) as f32)
        .collect();
    for _ in 0..peaks {
        let token = rng.below(vocab);
        row[token] = (8.0 + 6.0 * rng.next()) as f32;
    }
    row
}

/// A bell of logits with twelve tokens above it, a quarter apart.
fn spread(vocab: usize, seed: u64) -> Vec<f32> {
    let mut row = peaked(vocab, 0, seed);
    let mut rng = Xorshift::new(seed ^ 0x55);
    let mut placed = Vec::new();
    while placed.len() < 12 {
        let token = rng.below(vocab);
        if !placed.contains(&token) {
            row[token] = 14.0 - 0.25 * placed.len() as f32;
            placed.push(token);
        }
    }
    row
}

fn chain(row: &[f32], config: SamplingConfig) -> Result<Vec<f32>> {
    let logits = MxArray::from_float32(row, &[row.len() as i64])?;
    let p = sampling_distribution(&logits, Some(config))?.astype(DType::Float32)?;
    p.eval();
    Ok(p.to_float32()?.to_vec())
}

/// The kernels' probability of each of `tokens` on `row`, and the row's kept
/// count: `ROWS` copies of the row per dispatch, each following one token.
fn device(row: &[f32], config: SamplingConfig, tokens: &[i32]) -> Result<(Vec<f32>, usize)> {
    let vocab = row.len();
    let mut stacked = Vec::with_capacity(ROWS * vocab);
    for _ in 0..ROWS {
        stacked.extend_from_slice(row);
    }
    let logits = MxArray::from_float32(&stacked, &[ROWS as i64, vocab as i64])?;
    let uniforms = MxArray::from_float32(&[0.5; ROWS], &[ROWS as i64])?;
    let candidates = MxArray::from_int32(&[-1; ROWS], &[ROWS as i64, 1])?;
    let probabilities = MxArray::from_float32(&[0.0; ROWS], &[ROWS as i64, 1])?;
    let mut out = Vec::with_capacity(tokens.len());
    let mut kept = None;
    for chunk in tokens.chunks(ROWS) {
        let mut ids = chunk.to_vec();
        ids.resize(ROWS, chunk[0]);
        let ids = MxArray::from_int32(&ids, &[ROWS as i64])?;
        let mut output = std::ptr::null_mut();
        let taken = unsafe {
            mlx_sys::mlx_dflash2_sampled_rows(
                logits.as_raw_ptr(),
                uniforms.as_raw_ptr(),
                ids.as_raw_ptr(),
                candidates.as_raw_ptr(),
                probabilities.as_raw_ptr(),
                config.temperature.unwrap_or(1.0) as f32,
                config.top_k.unwrap_or(0),
                config.top_p.unwrap_or(1.0) as f32,
                config.min_p.unwrap_or(0.0) as f32,
                &mut output,
            )
        };
        assert_eq!(taken, 1, "the kernels take the fixed row");
        let records = MxArray::from_handle(output, "rows")?.to_float32()?;
        for slot in 0..ROWS {
            let count = records[slot * 4 + 3] as usize;
            assert_eq!(
                *kept.get_or_insert(count),
                count,
                "every copy of a row keeps the same count"
            );
        }
        out.extend((0..chunk.len()).map(|slot| records[slot * 4]));
    }
    Ok((out, kept.unwrap_or(0)))
}

fn ulps(a: f32, b: f32) -> u64 {
    (i64::from(a.to_bits()) - i64::from(b.to_bits())).unsigned_abs()
}

/// The f64 law on the tokens the chain keeps: softmax of `logit / T`.
fn law(row: &[f32], kept: &[usize], temperature: f64) -> Vec<f64> {
    let peak = kept
        .iter()
        .map(|&t| f64::from(row[t]))
        .fold(f64::MIN, f64::max);
    let weights: Vec<f64> = kept
        .iter()
        .map(|&t| ((f64::from(row[t]) - peak) / temperature).exp())
        .collect();
    let total: f64 = weights.iter().sum();
    weights.iter().map(|w| w / total).collect()
}

struct Case {
    name: &'static str,
    row: Vec<f32>,
    config: SamplingConfig,
    /// Tokens to ask about beside the ones the chain keeps.
    probes: Vec<usize>,
}

fn tie_at_top_k(tied: usize) -> (Vec<f32>, Vec<usize>, Vec<usize>) {
    let mut rng = Xorshift::new(41);
    let mut row: Vec<f32> = (0..VOCAB).map(|_| (-4.0 * rng.next()) as f32).collect();
    let mut heads = Vec::new();
    while heads.len() < 10 {
        let token = rng.below(VOCAB);
        if !heads.contains(&token) {
            heads.push(token);
        }
    }
    let mut ties = Vec::new();
    while ties.len() < tied {
        let token = rng.below(VOCAB);
        if !heads.contains(&token) && !ties.contains(&token) {
            ties.push(token);
        }
    }
    for &token in &heads {
        row[token] = 6.0;
    }
    for &token in &ties {
        row[token] = 4.0;
    }
    ties.sort_unstable();
    (row, heads, ties)
}

fn tie_at_top_p() -> (Vec<f32>, [usize; 3]) {
    let mut row = vec![f32::NEG_INFINITY; VOCAB];
    let tied = [1_000, 50_000, 200_000];
    for (token, weight) in [
        (7usize, 0.4f64),
        (120_000, 0.2),
        (tied[0], 0.1),
        (tied[1], 0.1),
        (tied[2], 0.1),
        (33, 0.05),
        (248_319, 0.05),
    ] {
        row[token] = weight.ln() as f32;
    }
    (row, tied)
}

fn cases() -> Vec<Case> {
    let app = config(0.6, 20, 0.95, 0.0);
    let base = peaked(VOCAB, 30, 7);
    let mut holes = base.clone();
    let mut best = 0;
    for (token, value) in holes.iter_mut().enumerate() {
        if token % 3 == 0 {
            *value = f32::NEG_INFINITY;
        }
    }
    for (token, &value) in holes.iter().enumerate() {
        if value > holes[best] {
            best = token;
        }
    }
    holes[best] = f32::NEG_INFINITY;
    let (edge_k, _, edge_k_ties) = tie_at_top_k(30);
    let (wide_k, _, wide_k_ties) = tie_at_top_k(3_000);
    let (edge_p, edge_p_ties) = tie_at_top_p();
    vec![
        Case {
            name: "peaked",
            row: base.clone(),
            config: app,
            probes: vec![0, 1, VOCAB - 1],
        },
        Case {
            name: "spread",
            row: spread(VOCAB, 19),
            config: app,
            probes: vec![0, 2],
        },
        Case {
            name: "spread top_k 256",
            row: spread(VOCAB, 21),
            config: config(1.0, 256, 1.0, 0.0),
            probes: vec![0],
        },
        Case {
            name: "peaked top_p 1",
            row: base.clone(),
            config: config(0.6, 20, 1.0, 0.0),
            probes: vec![0],
        },
        Case {
            name: "peaked temperature 1.3 top_k 64",
            row: base.clone(),
            config: config(1.3, 64, 0.9, 0.0),
            probes: vec![0],
        },
        Case {
            name: "peaked min_p 0.05",
            row: base.clone(),
            config: config(0.6, 20, 0.95, 0.05),
            probes: vec![0],
        },
        Case {
            name: "peaked min_p 0.2 top_p 1",
            row: base.clone(),
            config: config(0.8, 40, 1.0, 0.2),
            probes: vec![0],
        },
        Case {
            name: "-inf holes",
            row: holes,
            config: app,
            probes: vec![0, 3, best],
        },
        Case {
            name: "flat top_p 1",
            row: vec![1.5; VOCAB],
            config: config(0.6, 20, 1.0, 0.0),
            probes: vec![19, 20, 21, VOCAB - 1],
        },
        Case {
            name: "flat top_p 0.95",
            row: vec![1.5; VOCAB],
            config: app,
            probes: vec![0, 19, 20],
        },
        Case {
            name: "tie at the top_k edge",
            row: edge_k,
            config: config(0.6, 20, 1.0, 0.0),
            probes: edge_k_ties,
        },
        Case {
            name: "wide tie at the top_k edge",
            row: wide_k,
            config: config(0.6, 20, 1.0, 0.0),
            probes: wide_k_ties[..40].to_vec(),
        },
        Case {
            name: "tie at the top_p edge",
            row: edge_p,
            config: config(0.6, 20, 0.75, 0.0),
            probes: edge_p_ties.to_vec(),
        },
        Case {
            name: "vocabulary 64",
            row: peaked(64, 4, 11),
            config: app,
            probes: (0..64).collect(),
        },
        Case {
            name: "vocabulary 16 under top_k",
            row: peaked(16, 2, 13),
            config: app,
            probes: (0..16).collect(),
        },
    ]
}

#[test]
fn device_rows_keep_the_tokens_the_filter_chain_keeps() -> Result<()> {
    if !metal()
        || mlx_core::test_support::apple_gpu_family_absent(
            "device_rows_keep_the_tokens_the_filter_chain_keeps",
        )
    {
        return Ok(());
    }
    for case in cases() {
        let chain_p = chain(&case.row, case.config)?;
        let kept: Vec<usize> = (0..case.row.len()).filter(|&t| chain_p[t] > 0.0).collect();
        let empty = kept.is_empty();
        let mut tokens = kept.clone();
        tokens.extend(case.probes.iter().copied().filter(|t| !kept.contains(t)));
        let ids: Vec<i32> = tokens.iter().map(|&t| t as i32).collect();
        let (device_p, device_kept) = device(&case.row, case.config, &ids)?;
        if empty {
            assert_eq!(
                device_kept, 0,
                "{}: the chain keeps no token, the kernels keep none",
                case.name
            );
            assert!(
                device_p.iter().all(|p| p.is_nan()),
                "{}: a row with no kept token records NaN",
                case.name
            );
            eprintln!(
                "ROWS {}: chain keeps no token (NaN row); kernels keep 0",
                case.name
            );
            continue;
        }
        let reference = law(&case.row, &kept, case.config.temperature.unwrap_or(1.0));
        let mut worst_chain = 0;
        let mut worst_law = 0;
        let mut chain_law = 0;
        for (slot, &token) in tokens.iter().enumerate() {
            assert_eq!(
                device_p[slot] > 0.0,
                chain_p[token] > 0.0,
                "{}: token {token} kept by the kernels {} by the chain {} (a tie keeps its \
                 smaller ids at the top_k edge and its larger ids at the top_p edge)",
                case.name,
                device_p[slot],
                chain_p[token]
            );
            worst_chain = worst_chain.max(ulps(device_p[slot], chain_p[token]));
            if let Some(index) = kept.iter().position(|&t| t == token) {
                worst_law = worst_law.max(ulps(device_p[slot], reference[index] as f32));
                chain_law = chain_law.max(ulps(chain_p[token], reference[index] as f32));
            }
        }
        assert_eq!(device_kept, kept.len(), "{}: kept count", case.name);
        eprintln!(
            "ROWS {}: kept {} ulp device-chain {worst_chain} device-law {worst_law} chain-law \
             {chain_law}",
            case.name,
            kept.len()
        );
        assert!(
            worst_law <= ULP_BOUND && worst_chain <= ULP_BOUND,
            "{}: a kept token is {worst_law} ulp from the f64 law, {worst_chain} from the chain",
            case.name
        );
    }
    Ok(())
}

#[test]
fn a_tie_keeps_smaller_ids_at_the_top_k_edge_and_larger_ids_at_the_top_p_edge() -> Result<()> {
    if !metal()
        || mlx_core::test_support::apple_gpu_family_absent(
            "a_tie_keeps_smaller_ids_at_the_top_k_edge_and_larger_ids_at_the_top_p_edge",
        )
    {
        return Ok(());
    }
    let (row, _, ties) = tie_at_top_k(30);
    let ids: Vec<i32> = ties.iter().map(|&t| t as i32).collect();
    let (p, kept) = device(&row, config(0.6, 20, 1.0, 0.0), &ids)?;
    assert_eq!(kept, 20);
    for (slot, &token) in ties.iter().enumerate() {
        assert_eq!(
            p[slot] > 0.0,
            slot < 10,
            "top_k edge: tied token {token} (place {slot} by id)"
        );
    }
    let (row, tied) = tie_at_top_p();
    let ids: Vec<i32> = tied.iter().map(|&t| t as i32).collect();
    let (p, kept) = device(&row, config(0.6, 20, 0.75, 0.0), &ids)?;
    assert_eq!(kept, 4);
    assert_eq!(
        p.iter().map(|&p| p > 0.0).collect::<Vec<_>>(),
        [false, true, true],
        "top_p edge: the tie drops its smallest id"
    );
    Ok(())
}

fn host_proposal(
    vocab: usize,
    drafts: &[i32],
    candidates: &[(Vec<i32>, Vec<f64>)],
) -> Result<DsparkProposal> {
    Ok(DsparkProposal {
        draft_ids: drafts.to_vec(),
        device_draft_ids: None,
        device_draft_sparse: None,
        draft_dists: Vec::new(),
        draft_sparse_dists: candidates
            .iter()
            .map(|(ids, probs)| SparseDistribution::from_parts(ids.clone(), probs.clone(), vocab))
            .collect::<Result<Vec<_>>>()?,
        keep_probabilities: None,
    })
}

/// The first `count` tokens of `p` by (probability descending, id ascending).
fn top(p: &[f32], count: usize) -> Vec<usize> {
    let mut order: Vec<usize> = (0..p.len()).filter(|&t| p[t] > 0.0).collect();
    order.sort_by(|&a, &b| p[b].total_cmp(&p[a]).then(a.cmp(&b)));
    order.truncate(count);
    order
}

#[test]
fn device_rows_draw_by_inverse_cdf_and_correct_from_the_residual() -> Result<()> {
    if !metal()
        || mlx_core::test_support::apple_gpu_family_absent(
            "device_rows_draw_by_inverse_cdf_and_correct_from_the_residual",
        )
    {
        return Ok(());
    }
    let vocab = 4_096;
    let cfg = config(0.6, 20, 0.95, 0.0);
    let p = params(cfg);
    let mut values = Vec::with_capacity(2 * vocab);
    values.extend(spread(vocab, 3));
    values.extend(spread(vocab, 5));
    let logits = MxArray::from_float32(&values, &[1, 2, vocab as i64])?;
    let first = chain(&values[..vocab], cfg)?;
    let last = chain(&values[vocab..], cfg)?;
    let kept_first = top(&first, 20);
    let kept_last = top(&last, 20);
    assert!(kept_first.len() >= 3 && kept_last.len() >= 2);
    let heaviest = kept_first[0];
    let outside = (0..vocab).find(|&t| first[t] == 0.0).unwrap_or(0);

    // A draft the target refuses: its token has no target mass. The draft
    // also holds more than the target's mass on the heaviest token, so the
    // residual has none there.
    let refused = host_proposal(
        vocab,
        &[outside as i32],
        &[(vec![outside as i32, heaviest as i32], vec![0.01, 0.99])],
    )?;
    let mut counts = vec![0u64; vocab];
    let mut rng = StdRng::seed_from_u64(17);
    let draws = 4_000;
    for _ in 0..draws {
        let mut proposal = host_proposal(
            vocab,
            &refused.draft_ids,
            &[(vec![outside as i32, heaviest as i32], vec![0.01, 0.99])],
        )?;
        let rows = submit_sampled_rows(&logits, &proposal, &p, &mut rng)?
            .ok_or_else(|| napi::Error::from_reason("the kernels declined"))?;
        let (accepted, token) = rows.accept(&mut proposal, None)?;
        assert_eq!(accepted, 0, "a draft with no target mass is refused");
        counts[token as usize] += 1;
    }
    let residual: Vec<f64> = (0..vocab)
        .map(|t| {
            let q = if t == heaviest { 0.99 } else { 0.0 };
            (f64::from(first[t]) - q).max(0.0)
        })
        .collect();
    let mass: f64 = residual.iter().sum();
    assert!(mass > 0.0);
    for token in 0..vocab {
        let expected = residual[token] / mass * draws as f64;
        if residual[token] == 0.0 {
            assert_eq!(counts[token], 0, "token {token} has no residual mass");
        } else if expected >= 200.0 {
            let sigma = (expected * (1.0 - residual[token] / mass)).sqrt();
            assert!(
                (counts[token] as f64 - expected).abs() <= 6.0 * sigma,
                "token {token}: {} draws, expected {expected:.1}",
                counts[token]
            );
        }
    }

    // A draft the target always keeps (the draft holds almost no mass on
    // it): the cycle ends on the last row's draw from the target itself.
    let mut counts = vec![0u64; vocab];
    for _ in 0..draws {
        let mut proposal = host_proposal(
            vocab,
            &[heaviest as i32],
            &[(vec![heaviest as i32, outside as i32], vec![1e-9, 1.0])],
        )?;
        let rows = submit_sampled_rows(&logits, &proposal, &p, &mut rng)?
            .ok_or_else(|| napi::Error::from_reason("the kernels declined"))?;
        let (accepted, token) = rows.accept(&mut proposal, None)?;
        assert_eq!(accepted, 1, "a draft the target outweighs is kept");
        counts[token as usize] += 1;
    }
    for token in 0..vocab {
        let expected = f64::from(last[token]) * draws as f64;
        if last[token] == 0.0 {
            assert_eq!(
                counts[token], 0,
                "token {token} is outside the last row's kept set"
            );
        } else if expected >= 200.0 {
            let sigma = (expected * (1.0 - f64::from(last[token]))).sqrt();
            assert!(
                (counts[token] as f64 - expected).abs() <= 6.0 * sigma,
                "last row token {token}: {} draws, expected {expected:.1}",
                counts[token]
            );
        }
    }

    // A seed repeats its cycle.
    let cycle = |seed: u64| -> Result<Vec<(usize, u32)>> {
        let mut rng = StdRng::seed_from_u64(seed);
        (0..32)
            .map(|_| {
                let mut proposal = host_proposal(
                    vocab,
                    &[kept_first[1] as i32],
                    &[(
                        vec![kept_first[1] as i32, kept_first[2] as i32],
                        vec![0.7, 0.3],
                    )],
                )?;
                let rows = submit_sampled_rows(&logits, &proposal, &p, &mut rng)?
                    .ok_or_else(|| napi::Error::from_reason("the kernels declined"))?;
                rows.accept(&mut proposal, None)
            })
            .collect()
    };
    assert_eq!(cycle(5)?, cycle(5)?, "a seed repeats its tokens");
    Ok(())
}

#[test]
fn a_turn_outside_the_kernels_list_keeps_the_filter_chain() -> Result<()> {
    if !metal() {
        return Ok(());
    }
    let vocab = 256;
    let row = peaked(vocab, 3, 9);
    let logits = MxArray::from_float32(&row, &[1, 1, vocab as i64])?;
    use rand::RngExt;
    let empty = || host_proposal(vocab, &[], &[]);
    let mut penalized = params(config(0.6, 20, 0.95, 0.0));
    penalized.repetition_penalty = 1.1;
    for (name, p) in [
        ("top_k -1", params(config(0.6, -1, 0.95, 0.0))),
        ("top_k 257", params(config(0.6, 257, 0.95, 0.0))),
        ("greedy", params(config(0.0, 20, 0.95, 0.0))),
        ("penalized", penalized),
    ] {
        assert!(!sampled_rows_take(&p), "{name}");
        let mut rng = StdRng::seed_from_u64(1);
        let before = TEST_SAMPLED_ROWS.with(|c| c.get());
        assert!(
            submit_sampled_rows(&logits, &empty()?, &p, &mut rng)?.is_none(),
            "{name}: not taken"
        );
        assert_eq!(
            TEST_SAMPLED_ROWS.with(|c| c.get()),
            before,
            "{name}: no kernel cycle"
        );
        assert_eq!(
            rng.random::<u64>(),
            StdRng::seed_from_u64(1).random::<u64>(),
            "{name}: the rng is untouched"
        );
    }
    if mlx_core::test_support::apple_gpu_family_absent(
        "a_turn_outside_the_kernels_list_keeps_the_filter_chain: the taken turn",
    ) {
        return Ok(());
    }
    for (name, cfg) in [
        ("top_k 20", config(0.6, 20, 0.95, 0.0)),
        ("top_k 0 plain", config(1.0, 0, 1.0, 0.0)),
        ("top_k 0 top_p 0.95", config(0.6, 0, 0.95, 0.0)),
    ] {
        let taken = params(cfg);
        assert!(sampled_rows_take(&taken), "{name}");
        let mut rng = StdRng::seed_from_u64(1);
        let before = TEST_SAMPLED_ROWS.with(|c| c.get());
        let rows = submit_sampled_rows(&logits, &empty()?, &taken, &mut rng)?
            .ok_or_else(|| napi::Error::from_reason(format!("{name}: the kernels declined")))?;
        let (accepted, token) = rows.accept(&mut empty()?, None)?;
        assert_eq!(accepted, 0, "{name}");
        assert!(
            chain(&row, cfg)?[token as usize] > 0.0,
            "{name}: drawn token {token} must be in support"
        );
        assert_eq!(TEST_SAMPLED_ROWS.with(|c| c.get()), before + 1, "{name}");
    }
    Ok(())
}

/// A GPU of no Apple family declines the device rows and its turn keeps the
/// filter chain; every Apple GPU family takes them.
#[test]
fn the_device_rows_take_a_turn_only_on_a_gpu_that_launches_them() -> Result<()> {
    if !metal() {
        return Ok(());
    }
    use rand::RngExt;
    let p = params(config(0.6, 20, 0.95, 0.0));
    // SAFETY: nullary predicate that catches internally.
    let lacks = unsafe { mlx_sys::mlx_test_gpu_lacks_apple_family() };
    assert_eq!(
        sampled_rows_take(&p),
        !lacks,
        "no Apple GPU family: {lacks}"
    );
    if !lacks {
        return Ok(());
    }
    let vocab = 256;
    let logits = MxArray::from_float32(&peaked(vocab, 3, 9), &[1, 1, vocab as i64])?;
    let mut rng = StdRng::seed_from_u64(1);
    let before = TEST_SAMPLED_ROWS.with(|c| c.get());
    let proposal = host_proposal(vocab, &[], &[])?;
    assert!(submit_sampled_rows(&logits, &proposal, &p, &mut rng)?.is_none());
    assert_eq!(TEST_SAMPLED_ROWS.with(|c| c.get()), before);
    assert_eq!(
        rng.random::<u64>(),
        StdRng::seed_from_u64(1).random::<u64>(),
        "the rng is untouched"
    );
    Ok(())
}

/// The call a cycle's acceptance comes through.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Call {
    /// The whole turn: a device-drawn proposal, `[1, 1 + L, V]` logits.
    WholeTurn,
    /// A scheduler lane: host ids and sparse rows, the lane's packed rows.
    Lane,
}

/// A sampler defect the law test must see.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Planted {
    None,
    /// The rows run 25 % hotter than the turn's temperature.
    Hot,
    /// The rows keep the whole top_k (no nucleus).
    NoNucleus,
    /// Acceptance reads a uniform draft distribution, not the one the drafts
    /// were drawn from.
    WrongDraft,
}

/// One cycle through the device rows: the emitted tokens (accepted drafts,
/// then the boundary).
fn rows_cycle(
    f: &device_sampled::Fixture,
    rng: &mut StdRng,
    call: Call,
    planted: Planted,
) -> Result<Vec<usize>> {
    let mut proposal = device_sampled::device_proposal(f, rng)?;
    let logits = match call {
        Call::WholeTurn => {
            f.logits
                .reshape(&[1, (device_sampled::L + 1) as i64, device_sampled::V as i64])?
        }
        Call::Lane => {
            proposal.materialize_draft_ids()?;
            f.logits
                .reshape(&[(device_sampled::L + 1) as i64, 1, device_sampled::V as i64])?
        }
    };
    let app = f.params.sampling_config.unwrap_or_default();
    let p = match planted {
        Planted::Hot => params(config(0.75, 20, 0.95, 0.0)),
        Planted::NoNucleus => params(config(app.temperature.unwrap_or(1.0), 20, 1.0, 0.0)),
        _ => params(app),
    };
    if planted == Planted::WrongDraft {
        proposal.materialize_draft_ids()?;
        proposal.draft_sparse_dists = proposal
            .draft_sparse_dists
            .iter()
            .map(|row| {
                let (ids, probs) = row.candidates();
                SparseDistribution::from_parts(
                    ids.to_vec(),
                    probs.iter().map(|_| 1.0).collect(),
                    device_sampled::V,
                )
            })
            .collect::<Result<Vec<_>>>()?;
    }
    let rows = submit_sampled_rows(&logits, &proposal, &p, rng)?
        .ok_or_else(|| napi::Error::from_reason("the kernels declined"))?;
    let (accepted, boundary) = rows.accept(&mut proposal, None)?;
    let mut emitted: Vec<usize> = proposal.draft_ids[..accepted]
        .iter()
        .map(|&id| id as usize)
        .collect();
    emitted.push(boundary as usize);
    Ok(emitted)
}

/// Pooled p-value and per-row hit counts over either a draw budget or a cycle
/// budget against the filter chain's distribution of each verify row.
fn rows_law_with(
    draws: usize,
    cycles_limit: Option<usize>,
    seed: u64,
    call: Call,
    planted: Planted,
    align_scores: bool,
) -> Result<(f64, Vec<u64>, Vec<String>)> {
    let f = device_sampled::fixture_with(seed, device_sampled::L, align_scores)?;
    let mut rng = StdRng::seed_from_u64(seed ^ 0xA11CE);
    let mut counts = vec![vec![0u64; device_sampled::V]; device_sampled::L + 1];
    let (mut total, mut cycles) = (0usize, 0usize);
    while match cycles_limit {
        Some(limit) => cycles < limit,
        None => total < draws,
    } {
        let emitted = rows_cycle(&f, &mut rng, call, planted)?;
        for (row, &token) in emitted.iter().enumerate() {
            counts[row][token] += 1;
        }
        total += emitted.len();
        cycles += 1;
    }
    let mut lines = Vec::new();
    let mut row_hits = Vec::with_capacity(device_sampled::L + 1);
    let (mut stat, mut dof) = (0.0, 0usize);
    for (row, (c, p)) in counts.iter().zip(&f.targets).enumerate() {
        let n: u64 = c.iter().sum();
        row_hits.push(n);
        if n < 200 {
            continue;
        }
        let (s, d) = device_sampled::chi_square(c, p);
        lines.push(format!(
            "row {row}: n {n} chi2 {s:.1} dof {d} p {:.3e}",
            device_sampled::gamma_q(d as f64 / 2.0, s / 2.0)
        ));
        stat += s;
        dof += d;
    }
    Ok((
        device_sampled::gamma_q(dof as f64 / 2.0, stat / 2.0),
        row_hits,
        lines,
    ))
}

fn rows_law(draws: usize, seed: u64, call: Call, planted: Planted) -> Result<(f64, Vec<String>)> {
    let (p, _, lines) = rows_law_with(draws, None, seed, call, planted, false)?;
    Ok((p, lines))
}

/// 8,000 emitted tokens through each call keep the target law, row by
/// row; a full-width high-acceptance arm verifies every verify row 0..=L
/// (including late rows 4..=6 and bonus row 7) with >= 200 hits each; and
/// three planted sampler defects break it. `MLX_TEST_SAMPLED_DRAWS` sets the count.
#[test]
fn device_rows_keep_the_target_law_through_the_whole_turn_and_the_lane() -> Result<()> {
    if !metal()
        || mlx_core::test_support::apple_gpu_family_absent(
            "device_rows_keep_the_target_law_through_the_whole_turn_and_the_lane",
        )
    {
        return Ok(());
    }
    let draws = std::env::var("MLX_TEST_SAMPLED_DRAWS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(8_000);
    for (call, seed) in [(Call::WholeTurn, 0x61), (Call::Lane, 0x62)] {
        let started = Instant::now();
        let (p, lines) = rows_law(draws, seed, call, Planted::None)?;
        eprintln!(
            "LAW {call:?} draws {draws} pooled p {p:.3e} in {:?}",
            started.elapsed()
        );
        for line in &lines {
            eprintln!("LAW   {line}");
        }
        assert!(
            p >= 1e-6,
            "{call:?}: the device rows break the law: p {p:.3e}"
        );

        // High-acceptance full-width (L = 7) arm guarantees every verify row
        // 0..=L (including late rows and the bonus row) reaches >= 200 hits.
        const FULL_CYCLES: usize = 1_500;
        let started = Instant::now();
        let (full_p, row_hits, full_lines) =
            rows_law_with(0, Some(FULL_CYCLES), seed ^ 0x40, call, Planted::None, true)?;
        eprintln!(
            "LAW {call:?} full-width cycles {FULL_CYCLES} hits {:?} pooled p {full_p:.3e} in {:?}",
            row_hits,
            started.elapsed()
        );
        for line in &full_lines {
            eprintln!("LAW   {line}");
        }
        for (row, &hits) in row_hits.iter().enumerate() {
            assert!(
                hits >= 200,
                "{call:?}: full-width row {row} got only {hits} hits (< 200)"
            );
        }
        assert!(
            full_p >= 1e-6,
            "{call:?}: full-width device rows break the law: p {full_p:.3e}"
        );
    }
    for planted in [Planted::Hot, Planted::NoNucleus, Planted::WrongDraft] {
        let (p, _) = rows_law(draws.min(6_000), 0x63, Call::Lane, planted)?;
        eprintln!("LAW planted {planted:?} pooled p {p:.3e}");
        assert!(
            p < 1e-6,
            "the law test misses the planted {planted:?}: p {p:.3e}"
        );
    }
    Ok(())
}

/// One lane's cycle as the scheduler holds it: `[8, 1, V]` logits and a host
/// proposal whose first `accepted` drafts the target keeps and whose next
/// one it refuses.
fn lane_cycle(rows: &[Vec<f32>], targets: &[Vec<f32>], accepted: usize) -> Result<DsparkProposal> {
    let mut drafts = Vec::with_capacity(ROWS - 1);
    let mut candidates = Vec::with_capacity(ROWS - 1);
    for row in 0..ROWS - 1 {
        let kept = top(&targets[row], 16);
        let outside: Vec<i32> = (0..rows[row].len())
            .filter(|&t| targets[row][t] == 0.0)
            .take(15)
            .map(|t| t as i32)
            .collect();
        let mut ids = vec![kept[0] as i32];
        ids.extend(&outside);
        let mut probs = vec![1.0f64; ids.len()];
        if row < accepted {
            probs[0] = 1e-9;
            drafts.push(kept[0] as i32);
        } else {
            for prob in probs.iter_mut().skip(2) {
                *prob = 1e-9;
            }
            probs[0] = 1e-9;
            drafts.push(outside[0]);
        }
        candidates.push((ids, probs));
    }
    host_proposal(rows[0].len(), &drafts, &candidates)
}

#[test]
#[ignore = "timing row: run alone"]
fn sampled_rows_against_the_filter_chain_timing() -> Result<()> {
    if !metal() {
        return Ok(());
    }
    let cfg = config(0.6, 20, 0.95, 0.0);
    let p = params(cfg);
    let rows: Vec<Vec<f32>> = (0..ROWS)
        .map(|row| peaked(VOCAB, 30, 100 + row as u64))
        .collect();
    let targets: Vec<Vec<f32>> = rows
        .iter()
        .map(|row| chain(row, cfg))
        .collect::<Result<_>>()?;
    let flat: Vec<f32> = rows.iter().flatten().copied().collect();
    let base = MxArray::from_float32(&flat, &[ROWS as i64, 1, VOCAB as i64])?;
    let zero = MxArray::scalar_float(0.0)?.astype(DType::Float32)?;
    // The verify head's product form: a fresh f32 `[rows, 1, V]` array per cycle.
    let fresh = || -> Result<MxArray> {
        let logits = base.add(&zero)?;
        logits.eval();
        assert_eq!(logits.dtype()?, DType::Float32);
        Ok(logits)
    };
    let pattern = [0usize, 1, 1, 2, 2, 2, 3, 3, 4, 7];
    let mut rng = StdRng::seed_from_u64(23);
    let today = |accepted: usize, rng: &mut StdRng| -> Result<(f64, usize, u32)> {
        let logits = fresh()?;
        let mut proposal = lane_cycle(&rows, &targets, accepted)?;
        let start = Instant::now();
        let lane = logits
            .slice_axis(0, 0, ROWS as i64)?
            .transpose(Some(&[1, 0, 2]))?;
        let (k, token) = accept_dspark_proposal(&lane, &mut proposal, &[], &p, rng, None)?;
        Ok((start.elapsed().as_secs_f64() * 1e3, k, token))
    };
    let device = |accepted: usize, rng: &mut StdRng| -> Result<(f64, usize, u32)> {
        let logits = fresh()?;
        let mut proposal = lane_cycle(&rows, &targets, accepted)?;
        let start = Instant::now();
        let lane = logits.slice_axis(0, 0, ROWS as i64)?;
        let submitted = submit_sampled_rows(&lane, &proposal, &p, rng)?
            .ok_or_else(|| napi::Error::from_reason("the kernels declined"))?;
        let (k, token) = submitted.accept(&mut proposal, None)?;
        Ok((start.elapsed().as_secs_f64() * 1e3, k, token))
    };
    for round in 0..6 {
        today(pattern[round % pattern.len()], &mut rng)?;
        device(pattern[round % pattern.len()], &mut rng)?;
    }
    let mut savings = Vec::with_capacity(20);
    let mut chain_ms = Vec::with_capacity(20);
    let mut device_ms = Vec::with_capacity(20);
    for round in 0..20 {
        let accepted = pattern[round % pattern.len()];
        let (a, b) = if round % 2 == 0 {
            let a = today(accepted, &mut rng)?;
            (a, device(accepted, &mut rng)?)
        } else {
            let b = device(accepted, &mut rng)?;
            (today(accepted, &mut rng)?, b)
        };
        assert_eq!(a.1, accepted, "the chain keeps the planned drafts");
        assert_eq!(b.1, accepted, "the kernels keep the planned drafts");
        eprintln!(
            "TIMING round {round} accepted {accepted} chain_ms {:.3} device_ms {:.3} saving_ms {:.3}",
            a.0,
            b.0,
            a.0 - b.0
        );
        savings.push(a.0 - b.0);
        chain_ms.push(a.0);
        device_ms.push(b.0);
    }
    let median = |values: &mut Vec<f64>| {
        values.sort_by(f64::total_cmp);
        (values[9] + values[10]) / 2.0
    };
    eprintln!(
        "TIMING median chain_ms {:.3} device_ms {:.3} saving_ms {:.3} rounds 20",
        median(&mut chain_ms),
        median(&mut device_ms),
        median(&mut savings)
    );
    Ok(())
}

/// Builds a `VOCAB`-wide row with `tied` tokens tied at the `top_p` edge
/// (each weight `0.0001`, sum `0.30`), `4_000` tail tokens below them (each
/// weight `0.00005`, sum `0.20`), and `10` heavy tokens above them (each
/// weight `0.05`, sum `0.50`). At `top_p = 0.74495` (`threshold ≈ 0.25505`),
/// exactly `550` smallest-id tied tokens are dropped and `2_450` largest-id
/// tied tokens are kept, with a `~5e-5` margin on both sides of the cut.
fn wide_tie_at_top_p(tied: usize) -> (Vec<f32>, Vec<usize>) {
    let mut rng = Xorshift::new(73);
    let mut row = vec![f32::NEG_INFINITY; VOCAB];
    let mut used = vec![false; VOCAB];
    let mut pick = |count: usize| -> Vec<usize> {
        let mut out = Vec::with_capacity(count);
        while out.len() < count {
            let token = rng.below(VOCAB);
            if !used[token] {
                used[token] = true;
                out.push(token);
            }
        }
        out
    };
    for token in pick(10) {
        row[token] = (0.05f64).ln() as f32;
    }
    let mut ties = pick(tied);
    let tie_weight = 0.30f64 / tied as f64;
    for &token in &ties {
        row[token] = tie_weight.ln() as f32;
    }
    for token in pick(4_000) {
        row[token] = (0.20f64 / 4_000.0).ln() as f32;
    }
    ties.sort_unstable();
    (row, ties)
}

#[test]
fn top_k_zero_keeps_the_filter_chain_support_and_ulps() -> Result<()> {
    if !metal()
        || mlx_core::test_support::apple_gpu_family_absent(
            "top_k_zero_keeps_the_filter_chain_support_and_ulps",
        )
    {
        return Ok(());
    }

    // 1. Exhaustive per-token support, ULP, and TV parity across vocab = 512.
    let v_small = 512usize;
    let all_small: Vec<i32> = (0..v_small as i32).collect();
    let mut holes_small = peaked(v_small, 12, 104);
    for (token, value) in holes_small.iter_mut().enumerate() {
        if token % 3 == 0 {
            *value = f32::NEG_INFINITY;
        }
    }
    for (name, row, cfg) in [
        (
            "v512 plain T=1.0",
            peaked(v_small, 12, 101),
            config(1.0, 0, 1.0, 0.0),
        ),
        (
            "v512 plain T=0.6",
            peaked(v_small, 12, 101),
            config(0.6, 0, 1.0, 0.0),
        ),
        (
            "v512 top_p 0.95 T=1.0",
            spread(v_small, 102),
            config(1.0, 0, 0.95, 0.0),
        ),
        (
            "v512 top_p 0.95 T=0.6",
            spread(v_small, 102),
            config(0.6, 0, 0.95, 0.0),
        ),
        (
            "v512 min_p 0.05 T=1.0",
            peaked(v_small, 12, 103),
            config(1.0, 0, 1.0, 0.05),
        ),
        (
            "v512 min_p 0.05 T=0.6",
            peaked(v_small, 12, 103),
            config(0.6, 0, 1.0, 0.05),
        ),
        (
            "v512 top_p 0.95 min_p 0.05 T=0.6",
            peaked(v_small, 12, 103),
            config(0.6, 0, 0.95, 0.05),
        ),
        (
            "v512 -inf holes top_p 0.95 min_p 0.05",
            holes_small,
            config(0.6, 0, 0.95, 0.05),
        ),
        (
            "v512 flat top_p 0.95 T=1.0",
            vec![1.5; v_small],
            config(1.0, 0, 0.95, 0.0),
        ),
        (
            "v512 flat min_p 1.0 T=1.0",
            vec![1.5; v_small],
            config(1.0, 0, 1.0, 1.0),
        ),
        (
            "v512 flat min_p 2.0 T=1.0",
            vec![1.5; v_small],
            config(1.0, 0, 1.0, 2.0),
        ),
        (
            "v512 all -inf",
            vec![f32::NEG_INFINITY; v_small],
            config(1.0, 0, 1.0, 0.0),
        ),
        (
            "v512 tiny top_p keeps none",
            vec![1.5; v_small],
            config(1.0, 0, 1e-8, 0.0),
        ),
    ] {
        let chain_p = chain(&row, cfg)?;
        let kept: Vec<usize> = (0..row.len()).filter(|&t| chain_p[t] > 0.0).collect();
        let (device_p, device_kept) = device(&row, cfg, &all_small)?;
        if kept.is_empty() {
            assert_eq!(device_kept, 0, "{name}: kept count");
            assert!(
                device_p.iter().all(|p| p.is_nan()),
                "{name}: empty row must record NaN"
            );
            continue;
        }
        assert_eq!(device_kept, kept.len(), "{name}: kept count");
        let reference = law(&row, &kept, cfg.temperature.unwrap_or(1.0));
        let mut ref_full = vec![0.0f64; row.len()];
        for (&tok, &prob) in kept.iter().zip(&reference) {
            ref_full[tok] = prob;
        }
        let mut worst_chain = 0u64;
        let mut worst_law = 0u64;
        let mut tv_chain = 0.0f64;
        let mut tv_law = 0.0f64;
        for token in 0..row.len() {
            assert_eq!(
                device_p[token] > 0.0,
                chain_p[token] > 0.0,
                "{name}: support mismatch at token {token} (device={}, chain={})",
                device_p[token],
                chain_p[token]
            );
            worst_chain = worst_chain.max(ulps(device_p[token], chain_p[token]));
            if ref_full[token] > 0.0 {
                worst_law = worst_law.max(ulps(device_p[token], ref_full[token] as f32));
            }
            tv_chain += (f64::from(device_p[token]) - f64::from(chain_p[token])).abs();
            tv_law += (f64::from(device_p[token]) - ref_full[token]).abs();
        }
        tv_chain *= 0.5;
        tv_law *= 0.5;
        assert!(
            worst_chain <= ULP_BOUND && worst_law <= ULP_BOUND,
            "{name}: ulp device-chain {worst_chain} device-law {worst_law} (bound {ULP_BOUND})"
        );
        assert!(
            tv_chain <= 1e-4 && tv_law <= 1e-4,
            "{name}: tv device-chain {tv_chain:.3e} device-law {tv_law:.3e}"
        );
    }

    // 2. Full-vocab (248,320) kept-count & boundary-probe parity.
    let base = peaked(VOCAB, 30, 7);
    let large_cases: Vec<(&str, Vec<f32>, SamplingConfig, bool, Vec<usize>)> = vec![
        (
            "vocab248k plain T=1.0",
            base.clone(),
            config(1.0, 0, 1.0, 0.0),
            true,
            vec![0, 1, VOCAB / 2, VOCAB - 1],
        ),
        (
            "vocab248k plain T=0.6",
            base.clone(),
            config(0.6, 0, 1.0, 0.0),
            true,
            vec![0, 1, VOCAB / 2, VOCAB - 1],
        ),
        (
            "vocab248k min_p 0.05 T=0.6",
            base.clone(),
            config(0.6, 0, 1.0, 0.05),
            true,
            vec![0, 1, VOCAB - 1],
        ),
        (
            "vocab248k top_p 0.95 min_p 0.05 T=0.6",
            base.clone(),
            config(0.6, 0, 0.95, 0.05),
            true,
            vec![0, 1, VOCAB - 1],
        ),
        (
            "vocab248k spread top_p 0.90 T=1.0",
            spread(VOCAB, 19),
            config(1.0, 0, 0.90, 0.0),
            true,
            vec![0, 1, VOCAB - 1],
        ),
        (
            "vocab248k flat top_p 0.95 T=1.0",
            vec![1.5; VOCAB],
            config(1.0, 0, 0.95, 0.0),
            true,
            vec![0, 1, 12_414, 12_415, 12_416, 12_417, VOCAB - 1],
        ),
        (
            "vocab248k peaked top_p 0.95 T=1.0",
            base,
            config(1.0, 0, 0.95, 0.0),
            false,
            vec![0, 1, VOCAB - 1],
        ),
    ];
    for (name, row, cfg, exact_count, extra_probes) in large_cases {
        let chain_p = chain(&row, cfg)?;
        let kept: Vec<usize> = (0..row.len()).filter(|&t| chain_p[t] > 0.0).collect();
        let mut probes = top(&chain_p, 32);
        for &p in &extra_probes {
            if !probes.contains(&p) {
                probes.push(p);
            }
        }
        let ids: Vec<i32> = probes.iter().map(|&t| t as i32).collect();
        let (device_p, device_kept) = device(&row, cfg, &ids)?;
        if exact_count {
            assert_eq!(device_kept, kept.len(), "{name}: kept count");
        } else {
            assert!(
                device_kept.abs_diff(kept.len()) <= 1,
                "{name}: kept count device {device_kept} vs chain {}",
                kept.len()
            );
        }
        let reference = law(&row, &kept, cfg.temperature.unwrap_or(1.0));
        let mut worst_chain = 0u64;
        let mut worst_law = 0u64;
        for (slot, &token) in probes.iter().enumerate() {
            if exact_count {
                assert_eq!(
                    device_p[slot] > 0.0,
                    chain_p[token] > 0.0,
                    "{name}: support mismatch at token {token} (device={}, chain={})",
                    device_p[slot],
                    chain_p[token]
                );
            }
            if device_p[slot] > 0.0 && chain_p[token] > 0.0 {
                worst_chain = worst_chain.max(ulps(device_p[slot], chain_p[token]));
                if let Ok(pos) = kept.binary_search(&token) {
                    worst_law = worst_law.max(ulps(device_p[slot], reference[pos] as f32));
                }
            }
        }
        assert!(
            worst_chain <= ULP_BOUND && worst_law <= ULP_BOUND,
            "{name}: ulp device-chain {worst_chain} device-law {worst_law} (bound {ULP_BOUND})"
        );
    }
    Ok(())
}

#[test]
fn top_k_zero_tie_at_top_p_edge_keeps_larger_ids() -> Result<()> {
    if !metal()
        || mlx_core::test_support::apple_gpu_family_absent(
            "top_k_zero_tie_at_top_p_edge_keeps_larger_ids",
        )
    {
        return Ok(());
    }
    // Small tie (<= 1024 tokens): drops smallest tied id, keeps larger ids.
    let (row, tied) = tie_at_top_p();
    let ids: Vec<i32> = tied.iter().map(|&t| t as i32).collect();
    let (p, kept) = device(&row, config(0.6, 0, 0.75, 0.0), &ids)?;
    assert_eq!(kept, 4);
    assert_eq!(
        p.iter().map(|&v| v > 0.0).collect::<Vec<_>>(),
        [false, true, true],
        "top_k=0 top_p edge: the tie drops its smallest id"
    );

    // Wide scattered tie (> 1024 tokens): exercises find_kth_tied_id across
    // 3,000 tied tokens in VOCAB = 248,320.
    let (wide_row, wide_ties) = wide_tie_at_top_p(3_000);
    let wide_cfg = config(0.8, 0, 0.74495, 0.0);
    let chain_p = chain(&wide_row, wide_cfg)?;
    let chain_kept = chain_p.iter().filter(|&&v| v > 0.0).count();
    assert_eq!(chain_kept, 2_460, "expected 10 heads + 2,450 kept ties");
    let probe_indices = [0usize, 1, 548, 549, 550, 551, 2_998, 2_999];
    let probe_ids: Vec<i32> = probe_indices
        .iter()
        .map(|&idx| wide_ties[idx] as i32)
        .collect();
    let (wide_p, wide_kept) = device(&wide_row, wide_cfg, &probe_ids)?;
    assert_eq!(wide_kept, chain_kept, "wide tie kept count");
    let expected_mask = [false, false, false, false, true, true, true, true];
    for (slot, (&idx, &want)) in probe_indices.iter().zip(&expected_mask).enumerate() {
        let token = wide_ties[idx];
        assert_eq!(
            wide_p[slot] > 0.0,
            want,
            "wide tie slot {idx} (token {token}): device={} chain={}",
            wide_p[slot],
            chain_p[token]
        );
        assert_eq!(chain_p[token] > 0.0, want);
        if want {
            assert!(
                ulps(wide_p[slot], chain_p[token]) <= ULP_BOUND,
                "wide tie token {token}: device={} chain={}",
                wide_p[slot],
                chain_p[token]
            );
        }
    }
    Ok(())
}

#[test]
fn top_k_zero_draws_residuals_fallbacks_and_duplicate_candidates() -> Result<()> {
    if !metal()
        || mlx_core::test_support::apple_gpu_family_absent(
            "top_k_zero_draws_residuals_fallbacks_and_duplicate_candidates",
        )
    {
        return Ok(());
    }

    // 1. Drafted residual + bonus row statistical parity at T = 1.0 and T = 0.6
    //    with top_k = 0, top_p = 1.0, min_p = 0.0.
    let vocab = 4_096usize;
    let mut values = Vec::with_capacity(2 * vocab);
    values.extend(spread(vocab, 31));
    values.extend(spread(vocab, 37));
    let logits = MxArray::from_float32(&values, &[1, 2, vocab as i64])?;
    let draws = 4_000usize;
    for temp in [1.0, 0.6] {
        let cfg = config(temp, 0, 1.0, 0.0);
        let p = params(cfg);
        let first = chain(&values[..vocab], cfg)?;
        let last = chain(&values[vocab..], cfg)?;
        let kept_first = top(&first, 16);
        let heaviest = kept_first[0];
        let mut rng = StdRng::seed_from_u64(if temp == 1.0 { 101 } else { 102 });

        // Refused draft: put -inf on `outside` so the draft token has zero
        // target mass, and cover `heaviest` with q = 0.99 so its residual is 0.
        let mut row0_with_hole = values[..vocab].to_vec();
        let outside = (0..vocab).find(|&t| !kept_first.contains(&t)).unwrap();
        row0_with_hole[outside] = f32::NEG_INFINITY;
        let mut pair = row0_with_hole.clone();
        pair.extend_from_slice(&values[vocab..]);
        let pair_logits = MxArray::from_float32(&pair, &[1, 2, vocab as i64])?;
        let first_hole = chain(&row0_with_hole, cfg)?;

        let mut counts = vec![0u64; vocab];
        for _ in 0..draws {
            let mut proposal = host_proposal(
                vocab,
                &[outside as i32],
                &[(vec![outside as i32, heaviest as i32], vec![0.01, 0.99])],
            )?;
            let rows = submit_sampled_rows(&pair_logits, &proposal, &p, &mut rng)?
                .ok_or_else(|| napi::Error::from_reason("top_k=0 kernels declined"))?;
            let (accepted, token) = rows.accept(&mut proposal, None)?;
            assert_eq!(accepted, 0, "T={temp}: zero-mass draft must be refused");
            counts[token as usize] += 1;
        }
        let residual: Vec<f64> = (0..vocab)
            .map(|t| {
                let q = if t == heaviest { 0.99 } else { 0.0 };
                (f64::from(first_hole[t]) - q).max(0.0)
            })
            .collect();
        let mass: f64 = residual.iter().sum();
        assert!(mass > 0.0);
        assert_eq!(
            counts[heaviest], 0,
            "T={temp}: candidate covered by q=0.99 has zero residual"
        );
        assert_eq!(counts[outside], 0, "T={temp}: -inf token has zero residual");
        for token in 0..vocab {
            let expected = residual[token] / mass * draws as f64;
            if expected >= 200.0 {
                let sigma = (expected * (1.0 - residual[token] / mass)).sqrt();
                assert!(
                    (counts[token] as f64 - expected).abs() <= 6.0 * sigma,
                    "T={temp} residual token {token}: {} draws, expected {expected:.1}",
                    counts[token]
                );
            }
        }

        // Always-accepted draft -> bonus row draw from full target distribution.
        let mut counts = vec![0u64; vocab];
        for _ in 0..draws {
            let mut proposal = host_proposal(
                vocab,
                &[heaviest as i32],
                &[(vec![heaviest as i32, outside as i32], vec![1e-9, 1.0])],
            )?;
            let rows = submit_sampled_rows(&logits, &proposal, &p, &mut rng)?
                .ok_or_else(|| napi::Error::from_reason("top_k=0 kernels declined"))?;
            let (accepted, token) = rows.accept(&mut proposal, None)?;
            assert_eq!(accepted, 1, "T={temp}: draft outweighed by target stays");
            counts[token as usize] += 1;
        }
        for token in 0..vocab {
            let expected = f64::from(last[token]) * draws as f64;
            if expected >= 200.0 {
                let sigma = (expected * (1.0 - f64::from(last[token]))).sqrt();
                assert!(
                    (counts[token] as f64 - expected).abs() <= 6.0 * sigma,
                    "T={temp} bonus token {token}: {} draws, expected {expected:.1}",
                    counts[token]
                );
            }
        }

        // Seed determinism.
        let run_seq = |seed: u64| -> Result<Vec<(usize, u32)>> {
            let mut r = StdRng::seed_from_u64(seed);
            (0..16)
                .map(|_| {
                    let mut proposal = host_proposal(
                        vocab,
                        &[kept_first[1] as i32],
                        &[(
                            vec![kept_first[1] as i32, kept_first[2] as i32],
                            vec![0.7, 0.3],
                        )],
                    )?;
                    let rows = submit_sampled_rows(&logits, &proposal, &p, &mut r)?
                        .ok_or_else(|| napi::Error::from_reason("top_k=0 declined"))?;
                    rows.accept(&mut proposal, None)
                })
                .collect()
        };
        assert_eq!(run_seq(11)?, run_seq(11)?, "T={temp}: seed repeats");
    }

    // 2. All-draft-covered residual fallback: picks heaviest kept token with
    //    smallest-id tiebreak.
    {
        let mut row = vec![f32::NEG_INFINITY; vocab];
        row[500] = 10.0;
        row[2_000] = 10.0; // tied with 500 at max weight
        row[10] = 8.0;
        row[3_000] = 8.0;
        let test_uniforms = [0.0f32, 0.25, 0.5, 0.9999];
        let r_cnt = test_uniforms.len();
        let mut stacked = Vec::with_capacity(r_cnt * vocab);
        for _ in 0..r_cnt {
            stacked.extend_from_slice(&row);
        }
        let logits_arr = MxArray::from_float32(&stacked, &[r_cnt as i64, vocab as i64])?;
        let uniforms_arr = MxArray::from_float32(&test_uniforms, &[r_cnt as i64])?;
        let draft_ids_arr = MxArray::from_int32(&[10; 4], &[r_cnt as i64])?;
        let cand_ids: Vec<i32> = [500, 2_000, 10, 3_000].repeat(r_cnt);
        let cand_probs: Vec<f32> = [0.6f32, 0.6, 0.6, 0.6].repeat(r_cnt);
        let cand_ids_arr = MxArray::from_int32(&cand_ids, &[r_cnt as i64, 4])?;
        let cand_probs_arr = MxArray::from_float32(&cand_probs, &[r_cnt as i64, 4])?;
        let mut output = std::ptr::null_mut();
        let taken = unsafe {
            mlx_sys::mlx_dflash2_sampled_rows(
                logits_arr.as_raw_ptr(),
                uniforms_arr.as_raw_ptr(),
                draft_ids_arr.as_raw_ptr(),
                cand_ids_arr.as_raw_ptr(),
                cand_probs_arr.as_raw_ptr(),
                1.0,
                0,
                1.0,
                0.0,
                &mut output,
            )
        };
        assert_eq!(taken, 1);
        let records = MxArray::from_handle(output, "fallback")?.to_float32()?;
        for slot in 0..r_cnt {
            assert_eq!(
                records[slot * 4 + 2] as i32,
                500,
                "zero-residual fallback must pick heaviest token with smallest id (500)"
            );
            assert_eq!(records[slot * 4 + 3] as usize, 4);
        }
    }

    // 3. Phantom-weight range elimination: range 0 contains ONLY candidates
    //    fully covered by q, while range 2 holds the sole residual token (70).
    {
        let mut row = vec![f32::NEG_INFINITY; vocab];
        row[3] = 10.0;
        row[17] = 10.0;
        row[70] = 9.0;
        let logits_arr = MxArray::from_float32(&row, &[1, vocab as i64])?;
        let draft_ids_arr = MxArray::from_int32(&[3], &[1])?;
        let cand_ids_arr = MxArray::from_int32(&[3, 17], &[1, 2])?;
        let cand_probs_arr = MxArray::from_float32(&[0.5, 0.5], &[1, 2])?;
        for step in 0..64 {
            let u = (step as f32 + 0.5) / 64.0;
            let uniforms_arr = MxArray::from_float32(&[u], &[1])?;
            let mut output = std::ptr::null_mut();
            let taken = unsafe {
                mlx_sys::mlx_dflash2_sampled_rows(
                    logits_arr.as_raw_ptr(),
                    uniforms_arr.as_raw_ptr(),
                    draft_ids_arr.as_raw_ptr(),
                    cand_ids_arr.as_raw_ptr(),
                    cand_probs_arr.as_raw_ptr(),
                    1.0,
                    0,
                    1.0,
                    0.0,
                    &mut output,
                )
            };
            assert_eq!(taken, 1);
            let rec = MxArray::from_handle(output, "phantom")?.to_float32()?;
            assert_eq!(
                rec[2] as i32, 70,
                "uniform {u}: covered range 0 must never leak an excluded candidate"
            );
        }
    }

    // 4. Duplicate candidate IDs: first positive-prob slot wins, and each
    //    token's weight is subtracted from its range at most once.
    {
        // 4a: [tok_a, tok_a, tok_b] with probs [0.0, 0.99, 0.01] -> second slot wins.
        let mut row = vec![f32::NEG_INFINITY; vocab];
        row[5] = 10.0;
        row[6] = 10.0; // same range as 5
        let logits_arr = MxArray::from_float32(&row, &[1, vocab as i64])?;
        let draft_ids_arr = MxArray::from_int32(&[5], &[1])?;
        let cand_ids_arr = MxArray::from_int32(&[5, 5, 100], &[1, 3])?;
        let cand_probs_arr = MxArray::from_float32(&[0.0, 0.99, 0.01], &[1, 3])?;
        for step in 0..32 {
            let u = (step as f32 + 0.5) / 32.0;
            let uniforms_arr = MxArray::from_float32(&[u], &[1])?;
            let mut output = std::ptr::null_mut();
            let taken = unsafe {
                mlx_sys::mlx_dflash2_sampled_rows(
                    logits_arr.as_raw_ptr(),
                    uniforms_arr.as_raw_ptr(),
                    draft_ids_arr.as_raw_ptr(),
                    cand_ids_arr.as_raw_ptr(),
                    cand_probs_arr.as_raw_ptr(),
                    1.0,
                    0,
                    1.0,
                    0.0,
                    &mut output,
                )
            };
            assert_eq!(taken, 1);
            let rec = MxArray::from_handle(output, "dup_zero_first")?.to_float32()?;
            assert!((rec[1] - 0.99).abs() < 1e-6, "second positive slot wins");
            assert_eq!(
                rec[2] as i32, 6,
                "token 5 covered by q=0.99 must never be drawn"
            );
        }

        // 4b: [5, 5, 100] with probs [0.05, 0.94, 0.01] -> first positive slot
        //     (0.05) wins and token 5 is subtracted ONCE from range 0, so
        //     token 6 (same range 0) keeps its full 0.50 / 0.95 residual share.
        let cand_probs_b = MxArray::from_float32(&[0.05, 0.94, 0.01], &[1, 3])?;
        let mut hits_5 = 0usize;
        let mut hits_6 = 0usize;
        let n_u = 200usize;
        for step in 0..n_u {
            let u = (step as f32 + 0.5) / n_u as f32;
            let uniforms_arr = MxArray::from_float32(&[u], &[1])?;
            let mut output = std::ptr::null_mut();
            let taken = unsafe {
                mlx_sys::mlx_dflash2_sampled_rows(
                    logits_arr.as_raw_ptr(),
                    uniforms_arr.as_raw_ptr(),
                    draft_ids_arr.as_raw_ptr(),
                    cand_ids_arr.as_raw_ptr(),
                    cand_probs_b.as_raw_ptr(),
                    1.0,
                    0,
                    1.0,
                    0.0,
                    &mut output,
                )
            };
            assert_eq!(taken, 1);
            let rec = MxArray::from_handle(output, "dup_pos_first")?.to_float32()?;
            assert!((rec[1] - 0.05).abs() < 1e-6, "first positive slot wins");
            match rec[2] as i32 {
                5 => hits_5 += 1,
                6 => hits_6 += 1,
                other => panic!("unexpected token {other}"),
            }
        }
        // Expected: token 5 gets 0.45/0.95 ≈ 94.7 / 200, token 6 gets 0.50/0.95 ≈ 105.3 / 200.
        assert!(
            (92..=98).contains(&hits_5) && (102..=108).contains(&hits_6),
            "duplicate candidate subtraction check: hits_5={hits_5}, hits_6={hits_6}"
        );
    }

    // 5. Full 64-candidate width (DFLASH2_ROWS_MAX_CANDIDATES = 64).
    {
        let row = peaked(vocab, 16, 88);
        let logits_arr = MxArray::from_float32(&row, &[1, vocab as i64])?;
        let uniforms_arr = MxArray::from_float32(&[0.37], &[1])?;
        let draft_ids_arr = MxArray::from_int32(&[0], &[1])?;
        let cand_ids: Vec<i32> = (0..64).map(|i| i * 60).collect();
        let cand_probs: Vec<f32> = vec![1.0 / 64.0; 64];
        let cand_ids_arr = MxArray::from_int32(&cand_ids, &[1, 64])?;
        let cand_probs_arr = MxArray::from_float32(&cand_probs, &[1, 64])?;
        let mut output = std::ptr::null_mut();
        let taken = unsafe {
            mlx_sys::mlx_dflash2_sampled_rows(
                logits_arr.as_raw_ptr(),
                uniforms_arr.as_raw_ptr(),
                draft_ids_arr.as_raw_ptr(),
                cand_ids_arr.as_raw_ptr(),
                cand_probs_arr.as_raw_ptr(),
                1.0,
                0,
                1.0,
                0.0,
                &mut output,
            )
        };
        assert_eq!(taken, 1);
        let rec = MxArray::from_handle(output, "cand64")?.to_float32()?;
        assert!((rec[1] - 1.0 / 64.0).abs() < 1e-6);
        assert!(rec[2] >= 0.0 && (rec[2] as usize) < vocab);
        assert_eq!(rec[3] as usize, vocab);
    }
    Ok(())
}

/// Regression test for full-vocabulary (`top_k == 0`) `min_p` float32 rounding
/// parity with `mlx_compiled_sampling_distribution` (`compiled_min_p_fn`):
/// - For 512 equal logits (`max_lp = -ln(512) ≈ -6.2383246f`) and
///   `min_p = nextafter(1.0f, +inf)`, `max_lp + log(min_p)` rounds back to
///   `max_lp` in float32, so ALL 512 tied tokens must survive (not collapse to
///   singleton token 0).
/// - When combined with `top_p = 0.5`, the `min_p` threshold must preserve the
///   exact `top_p`-surviving subset without un-dropping or collapsing ties.
/// - For strictly larger `min_p = 1.01`, `max_lp + log(min_p) > max_lp`, so
///   ONLY the smallest-ID tied token (`0`) survives.
#[test]
fn full_vocab_min_p_nextafter_one_rounding_parity() -> Result<()> {
    if !metal()
        || mlx_core::test_support::apple_gpu_family_absent(
            "full_vocab_min_p_nextafter_one_rounding_parity",
        )
    {
        return Ok(());
    }

    const V: usize = 512;
    let row = vec![1.5f32; V];
    let all_tokens: Vec<i32> = (0..V as i32).collect();
    let min_p_nextafter = f64::from(f32::from_bits(1.0f32.to_bits() + 1));

    // 1. `min_p = nextafter(1.0f, +inf)` at `top_k = 0`: all 512 tied tokens survive.
    {
        let cfg = config(1.0, 0, 1.0, min_p_nextafter);
        let chain_p = chain(&row, cfg)?;
        let kept: Vec<usize> = (0..V).filter(|&t| chain_p[t] > 0.0).collect();
        assert_eq!(
            kept.len(),
            V,
            "compiled_min_p_fn must keep all {V} tied tokens when max_lp + log(min_p) rounds to max_lp"
        );
        let (device_p, device_kept) = device(&row, cfg, &all_tokens)?;
        assert_eq!(
            device_kept, V,
            "dflash2_rows_full_search must keep all {V} tied tokens for min_p=nextafter(1.0, +inf)"
        );
        for token in 0..V {
            assert!(
                device_p[token] > 0.0,
                "token {token} must survive with positive probability"
            );
            assert!(
                ulps(device_p[token], chain_p[token]) <= 4,
                "token {token} prob mismatch: device={} vs chain={}",
                device_p[token],
                chain_p[token]
            );
        }
    }

    // 2. `top_p = 0.5` + `min_p = nextafter(1.0f, +inf)` at `top_k = 0`:
    //    exact `top_p`-surviving subset parity with `mlx_compiled_sampling_distribution`.
    {
        let cfg = config(1.0, 0, 0.5, min_p_nextafter);
        let chain_p = chain(&row, cfg)?;
        let kept: Vec<usize> = (0..V).filter(|&t| chain_p[t] > 0.0).collect();
        assert!(
            kept.len() > 1 && kept.len() < V,
            "top_p=0.5 must keep a proper non-singleton subset of ties (kept={})",
            kept.len()
        );
        let (device_p, device_kept) = device(&row, cfg, &all_tokens)?;
        assert_eq!(
            device_kept,
            kept.len(),
            "top_p=0.5 + min_p=nextafter(1.0, +inf) kept count mismatch"
        );
        for token in 0..V {
            assert_eq!(
                device_p[token] > 0.0,
                chain_p[token] > 0.0,
                "top_p=0.5 + min_p=nextafter(1.0, +inf) support mismatch at token {token}"
            );
            assert!(
                ulps(device_p[token], chain_p[token]) <= 4,
                "token {token} prob mismatch: device={} vs chain={}",
                device_p[token],
                chain_p[token]
            );
        }
    }

    // 3. Strictly larger `min_p = 1.01` at `top_k = 0`: singleton smallest-ID parity.
    {
        let cfg = config(1.0, 0, 1.0, 1.01);
        let chain_p = chain(&row, cfg)?;
        let kept: Vec<usize> = (0..V).filter(|&t| chain_p[t] > 0.0).collect();
        assert_eq!(
            kept,
            vec![0],
            "compiled_min_p_fn must keep only token 0 when max_lp + log(1.01) > max_lp"
        );
        let (device_p, device_kept) = device(&row, cfg, &all_tokens)?;
        assert_eq!(
            device_kept, 1,
            "dflash2_rows_full_search must keep singleton token 0 for min_p=1.01"
        );
        assert_eq!(device_p[0], 1.0);
        assert!(
            device_p[1..].iter().all(|&p| p == 0.0),
            "only smallest-ID token 0 must have non-zero mass for min_p=1.01"
        );
    }

    Ok(())
}
