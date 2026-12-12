pub(crate) use mlx_core::models::qwen3_5::verify_tree::sampled::*;
#[allow(unused_imports)]
pub(crate) use napi::bindgen_prelude::{Error, Result};

#[allow(unused_imports)]
pub(crate) use mlx_core::array::{DType, MxArray};
#[allow(unused_imports)]
pub(crate) use mlx_core::engine::params::ChatParams;
#[allow(unused_imports)]
pub(crate) use mlx_core::models::qwen3_5::verify_tree::{
    DraftLattice, LookupAcceptance, LookupAgreement, LookupIndex, MAX_LOOKUP_CHAIN, MAX_TREE_NODES,
    TreeCostModel, TreeWalkResult, VerifyBudget, VerifyTree, cuda::TreeLookupQuery,
};
#[allow(unused_imports)]
pub(crate) use mlx_core::sampling::{SamplingConfig, is_greedy_temperature};
#[allow(unused_imports)]
pub(crate) use rand::RngExt;
#[allow(unused_imports)]
pub(crate) use std::cmp::Ordering;
#[allow(unused_imports)]
pub(crate) use std::collections::BinaryHeap;

mod tests {
    use super::*;
    use rand::SeedableRng;
    use rand::rngs::StdRng;

    /// Exact CPU reference of mlx-node's target distribution law
    /// (`top_k`, ascending `top_p`, `min_p`, `temperature` softmax).
    fn exact_target_probs(logits: &[f32], cfg: SamplingConfig) -> Vec<f64> {
        let v = logits.len();
        let temperature = cfg.temperature.unwrap_or(1.0);
        let top_k = cfg.top_k.unwrap_or(0) as usize;
        let top_p = cfg.top_p.unwrap_or(1.0);
        let min_p = cfg.min_p.unwrap_or(0.0);

        let mut selectable: Vec<(usize, f32)> = logits
            .iter()
            .enumerate()
            .filter(|&(_, &x)| x.is_finite() || (x.is_infinite() && x.is_sign_positive()))
            .map(|(i, &x)| (i, x))
            .collect();
        if selectable.is_empty() {
            return vec![0.0; v];
        }
        let max_raw = selectable
            .iter()
            .map(|&(_, x)| x)
            .fold(f32::NEG_INFINITY, f32::max);
        let sum_exp: f64 = selectable
            .iter()
            .map(|&(_, x)| f64::from(x - max_raw).exp())
            .sum();
        let lse = f64::from(max_raw) + sum_exp.ln();

        // Sort descending by logprob, ascending by id for top_k.
        selectable.sort_by(|&(ia, xa), &(ib, xb)| {
            let la = f64::from(xa) - lse;
            let lb = f64::from(xb) - lse;
            lb.total_cmp(&la).then_with(|| ia.cmp(&ib))
        });
        if top_k > 0 && selectable.len() > top_k {
            selectable.truncate(top_k);
        }

        // Ascending cumulative top_p cut (ties keep larger ids, matching `dflash2_rows.metal`).
        let mut kept = vec![true; selectable.len()];
        if top_p > 0.0 && top_p < 1.0 {
            let threshold = 1.0 - (top_p - 1e-7);
            let mut asc: Vec<usize> = (0..selectable.len()).collect();
            asc.sort_by(|&a, &b| {
                let (ia, xa) = selectable[a];
                let (ib, xb) = selectable[b];
                let la = f64::from(xa) - lse;
                let lb = f64::from(xb) - lse;
                la.total_cmp(&lb).then_with(|| ia.cmp(&ib))
            });
            let mut cum = 0.0f64;
            for idx in asc {
                let lp = f64::from(selectable[idx].1) - lse;
                cum += lp.exp();
                kept[idx] = cum > threshold;
            }
        }

        // min_p relative to heaviest kept logprob.
        if min_p > 0.0
            && let Some(first) = (0..selectable.len()).find(|&i| kept[i])
        {
            let limit = (f64::from(selectable[first].1) - lse) + min_p.ln();
            for i in (first + 1)..selectable.len() {
                if kept[i] && (f64::from(selectable[i].1) - lse) < limit {
                    kept[i] = false;
                }
            }
        }

        let inv_t = 1.0 / temperature;
        let peak = selectable
            .iter()
            .enumerate()
            .filter(|&(i, _)| kept[i])
            .map(|(_, &(_, x))| (f64::from(x) - lse) * inv_t)
            .fold(f64::NEG_INFINITY, f64::max);
        let mut probs = vec![0.0f64; v];
        let mut total = 0.0f64;
        for (i, &(tok, x)) in selectable.iter().enumerate() {
            if kept[i] {
                let w = ((f64::from(x) - lse) * inv_t - peak).exp();
                probs[tok] = w;
                total += w;
            }
        }
        if total > 0.0 {
            for p in &mut probs {
                *p /= total;
            }
        }
        probs
    }

    /// Pure-Rust mirror of `dflash2_rows_tree_finalize` / `dflash2_rows_tree_select`
    /// for high-sample-count Monte Carlo statistical law verification on any CPU.
    fn reference_tree_node_draw(
        target_p: &[f64],
        cand_ids: &[i32],
        cand_q: &[f32],
        child_draws: &[i32; SAMPLED_TREE_MAX_CHILDREN],
        child_uniforms: &[f32; SAMPLED_TREE_MAX_CHILDREN],
        residual_uniform: f32,
    ) -> u32 {
        let v = target_p.len();
        let c = cand_ids.len();
        let has_children = c > 0 && child_draws[0] >= 0 && (child_draws[0] as usize) < c;
        if !has_children {
            let total: f64 = target_p.iter().sum();
            let target = f64::from(residual_uniform) * total;
            let mut acc = 0.0f64;
            let mut last = 0usize;
            for (tok, &p) in target_p.iter().enumerate() {
                if p > 0.0 {
                    last = tok;
                    acc += p;
                    if acc > target {
                        return tok as u32;
                    }
                }
            }
            return last as u32;
        }

        let mut p = vec![0.0f32; c];
        let mut q = vec![0.0f32; c];
        let mut excluded = vec![false; v];
        for i in 0..c {
            let id = cand_ids[i];
            let qi = cand_q[i];
            if id < 0 || (id as usize) >= v || !qi.is_finite() || qi <= 0.0 {
                continue;
            }
            let tok = id as usize;
            if excluded[tok] {
                continue;
            }
            excluded[tok] = true;
            p[i] = target_p[tok] as f32;
            q[i] = qi;
        }
        let outside_orig: f32 = target_p
            .iter()
            .enumerate()
            .filter(|&(tok, _)| !excluded[tok])
            .map(|(_, &pt)| pt as f32)
            .sum();
        let mut outside = outside_orig;

        for child in 0..SAMPLED_TREE_MAX_CHILDREN {
            let drawn_i = child_draws[child];
            if drawn_i < 0 || (drawn_i as usize) >= c {
                break;
            }
            let drawn = drawn_i as usize;
            if !q[drawn].is_finite() || q[drawn] <= 0.0 {
                continue;
            }
            if child_uniforms[child] * q[drawn] < p[drawn] {
                return cand_ids[drawn] as u32;
            }
            let mut residual = outside;
            for i in 0..c {
                residual += (p[i] - q[i]).max(0.0);
            }
            if !residual.is_finite() || residual <= 0.0 {
                break;
            }
            let inv_res = 1.0f32 / residual;
            if !inv_res.is_finite() {
                break;
            }
            for i in 0..c {
                p[i] = (p[i] - q[i]).max(0.0) * inv_res;
            }
            outside *= inv_res;
            q[drawn] = 0.0;
            let rest: f32 = q.iter().sum();
            if !rest.is_finite() || rest <= 0.0 {
                break;
            }
            let inv_rest = 1.0f32 / rest;
            if !inv_rest.is_finite() {
                break;
            }
            for qi in &mut q {
                *qi *= inv_rest;
            }
        }

        let inside: f32 = p.iter().sum();
        let point = residual_uniform * (inside + outside);
        let mut walked = 0.0f32;
        let mut last_cand = None;
        for i in 0..c {
            if !p[i].is_finite() || p[i] <= 0.0 {
                continue;
            }
            last_cand = Some(i);
            walked += p[i];
            if walked > point {
                return cand_ids[i] as u32;
            }
        }
        if (!outside.is_finite()
            || outside <= 0.0
            || !outside_orig.is_finite()
            || outside_orig <= 0.0)
            && let Some(lc) = last_cand
        {
            return cand_ids[lc] as u32;
        }
        let out_target = (point - walked).max(0.0) / outside * outside_orig;
        let mut out_walked = 0.0f32;
        let mut last_out = 0usize;
        for (tok, &pt) in target_p.iter().enumerate() {
            if excluded[tok] || !pt.is_finite() || pt <= 0.0 {
                continue;
            }
            last_out = tok;
            out_walked += pt as f32;
            if out_walked > out_target {
                return tok as u32;
            }
        }
        last_out as u32
    }

    // Lanczos log-gamma for exact chi-square p-value computation.
    fn ln_gamma(z: f64) -> f64 {
        const COEFFS: [f64; 9] = [
            0.999_999_999_999_809_9,
            676.520_368_121_885_1,
            -1_259.139_216_722_402_8,
            771.323_428_777_653_1,
            -176.615_029_162_140_6,
            12.507_343_278_686_905,
            -0.138_571_095_265_720_12,
            9.984_369_578_019_572e-6,
            1.505_632_735_149_311_6e-7,
        ];
        if z < 0.5 {
            std::f64::consts::PI.ln() - (std::f64::consts::PI * z).sin().ln() - ln_gamma(1.0 - z)
        } else {
            let z = z - 1.0;
            let mut x = COEFFS[0];
            for (i, &c) in COEFFS.iter().enumerate().skip(1) {
                x += c / (z + i as f64);
            }
            let t = z + 7.5;
            0.5 * (2.0 * std::f64::consts::PI).ln() + (z + 0.5) * t.ln() - t + x.ln()
        }
    }

    /// Upper regularized incomplete gamma `Q(a, x)` -> exact chi-square p-value
    /// for statistic `chi2` with `df` degrees of freedom (`a = df/2, x = chi2/2`).
    fn chi_square_p_value(chi2: f64, df: usize) -> f64 {
        if df == 0 || chi2 <= 0.0 {
            return 1.0;
        }
        let a = 0.5 * (df as f64);
        let x = 0.5 * chi2;
        let gln = ln_gamma(a);
        if x < a + 1.0 {
            // Series representation for P(a, x), then Q = 1 - P.
            let mut ap = a;
            let mut term = 1.0 / a;
            let mut sum = term;
            for _ in 0..400 {
                ap += 1.0;
                term *= x / ap;
                sum += term;
                if term.abs() < sum.abs() * 1e-14 {
                    break;
                }
            }
            let p = sum * (-x + a * x.ln() - gln).exp();
            (1.0 - p).clamp(0.0, 1.0)
        } else {
            // Lentz continued fraction for Q(a, x).
            let mut b = x + 1.0 - a;
            let mut c = 1.0 / 1e-30;
            let mut d = 1.0 / b;
            let mut h = d;
            for i in 1..=400 {
                let an = -(i as f64) * ((i as f64) - a);
                b += 2.0;
                d = an * d + b;
                if d.abs() < 1e-30 {
                    d = 1e-30;
                }
                c = b + an / c;
                if c.abs() < 1e-30 {
                    c = 1e-30;
                }
                d = 1.0 / d;
                let del = d * c;
                h *= del;
                if (del - 1.0).abs() < 1e-14 {
                    break;
                }
            }
            ((-x + a * x.ln() - gln).exp() * h).clamp(0.0, 1.0)
        }
    }

    /// Pool rare tail categories (< 5 expected counts) into one tail bin and
    /// assert goodness-of-fit chi-square `p >= 1e-4` against `expected_p`.
    fn assert_chi_square_matches(counts: &[u64], expected_p: &[f64], label: &str) {
        let n: u64 = counts.iter().sum();
        assert!(n >= 5000, "{label}: sample size too small ({n})");
        let n_f = n as f64;
        let mut chi2 = 0.0f64;
        let mut bins = 0usize;
        let mut tail_obs = 0.0f64;
        let mut tail_exp = 0.0f64;

        for (tok, (&obs, &p)) in counts.iter().zip(expected_p.iter()).enumerate() {
            let exp = p * n_f;
            if p == 0.0 {
                assert_eq!(
                    obs, 0,
                    "{label}: zero-probability token {tok} was drawn {obs} times!"
                );
                continue;
            }
            if exp < 5.0 {
                tail_obs += obs as f64;
                tail_exp += exp;
            } else {
                let diff = (obs as f64) - exp;
                chi2 += diff * diff / exp;
                bins += 1;
            }
        }
        if tail_exp >= 5.0 {
            let diff = tail_obs - tail_exp;
            chi2 += diff * diff / tail_exp;
            bins += 1;
        }
        let df = bins.saturating_sub(1);
        let p_val = chi_square_p_value(chi2, df);
        assert!(
            p_val >= 1e-4,
            "{label}: chi-square failed (chi2={chi2:.2}, df={df}, p={p_val:.3e} < 1e-4, n={n})"
        );
    }

    fn build_synthetic_lattice(
        slots: usize,
        top_k: usize,
        logits_by_slot: &[Vec<f32>],
    ) -> DraftLattice {
        let mut candidates = Vec::with_capacity(slots * top_k);
        let mut scores = Vec::with_capacity(slots * top_k * top_k);
        for (slot, base) in logits_by_slot.iter().enumerate().take(slots) {
            for j in 0..top_k {
                candidates.push(j as u32);
            }
            for pred in 0..top_k {
                for (j, &b) in base.iter().enumerate().take(top_k) {
                    // Mild predecessor-dependent perturbation so transitions vary across branches.
                    let edge = if slot == 0 {
                        0.0
                    } else {
                        ((pred * 7 + j * 3) % 5) as f32 * 0.15 - 0.3
                    };
                    scores.push(b + edge);
                }
            }
        }
        DraftLattice::from_selector_scores(&candidates, &scores, slots, top_k)
    }

    #[test]
    fn monte_carlo_multi_child_tree_matches_exact_target_distribution_across_modes() {
        const TRIALS: usize = 60_000;
        const VOCAB: usize = 48;
        let mut rng = StdRng::seed_from_u64(0x5A17_F00D_2026);

        // Realistic target logits for root (depth 0) and depth-1 child token 0.
        let mut root_logits = vec![-2.5f32; VOCAB];
        let root_peaks = [
            (0, 2.4f32),
            (1, 2.0),
            (2, 1.7),
            (3, 1.4),
            (4, 1.1),
            (5, 0.8),
            (6, 0.4),
            (7, 0.2),
            (18, 1.3), // Outside draft top-16!
            (25, 0.9), // SAM-only token outside draft top-16!
            (33, 0.5),
        ];
        for (tok, val) in root_peaks {
            root_logits[tok] = val;
        }
        let mut child0_logits = vec![-2.8f32; VOCAB];
        for (tok, val) in [(0, 1.5f32), (1, 2.2), (2, 1.8), (3, 1.0), (20, 1.2)] {
            child0_logits[tok] = val;
        }

        // Draft lattice (top-16 over tokens 0..16), mildly mismatched from target.
        let slot0_draft = vec![
            2.1, 2.3, 1.4, 1.6, 0.9, 0.7, 0.5, 0.2, -0.3, -0.5, -0.8, -1.0, -1.2, -1.4, -1.6, -1.8,
        ];
        let slot1_draft = vec![
            1.7, 2.0, 1.9, 1.2, 0.4, 0.2, 0.0, -0.2, -0.4, -0.6, -0.8, -1.0, -1.2, -1.4, -1.6, -1.8,
        ];
        let lattice = build_synthetic_lattice(2, 16, &[slot0_draft.clone(), slot1_draft]);
        let budget = VerifyBudget::new();
        let lookup_acc = LookupAcceptance::new();
        let cost = Inkling2CostCurveOverrides::default().calibrated_cost_model(2048, 16);

        // Scenarios 1-4: top_k=0/top_p=1.0, top_k=0/top_p=0.95 (T=0.8), top_k=20 (T=1.0),
        // and SAM-only unbranched child outside draft top-16.
        let scenarios: Vec<(&str, SamplingConfig, Vec<u32>, usize)> = vec![
            (
                "full_vocab_t1_p1",
                SamplingConfig {
                    temperature: Some(1.0),
                    top_k: Some(0),
                    top_p: Some(1.0),
                    min_p: Some(0.0),
                },
                Vec::new(),
                0,
            ),
            (
                "nucleus_t08_p095",
                SamplingConfig {
                    temperature: Some(0.8),
                    top_k: Some(0),
                    top_p: Some(0.95),
                    min_p: Some(0.0),
                },
                Vec::new(),
                0,
            ),
            (
                "topk20_t1",
                SamplingConfig {
                    temperature: Some(1.0),
                    top_k: Some(20),
                    top_p: Some(1.0),
                    min_p: Some(0.0),
                },
                Vec::new(),
                0,
            ),
            (
                // SAM-only token 25 is OUTSIDE draft top-16 (0..16): with a long verbatim
                // match (match_len=40, Absent prior=0.439), it enters VerifyTree as an
                // unbranched child and accepts via residual draw while preserving exact law!
                "sam_only_unbranched_child",
                SamplingConfig {
                    temperature: Some(1.0),
                    top_k: Some(0),
                    top_p: Some(1.0),
                    min_p: Some(0.0),
                },
                vec![25, 26, 27],
                40,
            ),
        ];

        for (name, cfg, lookup_props, match_len) in scenarios {
            let expected_root = exact_target_probs(&root_logits, cfg);
            let expected_child0 = exact_target_probs(&child0_logits, cfg);
            let lookup = TreeLookupQuery {
                eff_max_depth: 7,
                match_len,
                proposals: lookup_props.clone(),
                lookup_len: lookup_props.len(),
            };
            let temp = cfg.temperature.unwrap_or(1.0) as f32;
            let mut root_counts = vec![0u64; VOCAB];
            let mut child0_counts = vec![0u64; VOCAB];
            let mut sam_only_hits = 0u64;

            for _ in 0..TRIALS {
                let st = build_sampled_verify_tree(
                    42,
                    &lattice,
                    &lookup,
                    12,
                    temp,
                    &budget,
                    &lookup_acc,
                    Some(&cost),
                    &mut rng,
                );
                let n = st.tree.len();
                let cw = st.candidates_width;
                let mut drawn = Vec::with_capacity(n);
                for node in 0..n {
                    let target = if node == 0 {
                        &expected_root
                    } else if st.tree.parent[node] == 0 && st.tree.tokens[node] == 0 {
                        &expected_child0
                    } else {
                        &expected_root
                    };
                    let draws_slice = &st.child_draws[node * 4..(node + 1) * 4];
                    let draws_arr = [
                        draws_slice[0],
                        draws_slice[1],
                        draws_slice[2],
                        draws_slice[3],
                    ];
                    let cu = [
                        rng.random::<f32>(),
                        rng.random::<f32>(),
                        rng.random::<f32>(),
                        rng.random::<f32>(),
                    ];
                    let ru = rng.random::<f32>();
                    let tok = reference_tree_node_draw(
                        target,
                        &st.candidate_ids[node * cw..(node + 1) * cw],
                        &st.candidate_probs[node * cw..(node + 1) * cw],
                        &draws_arr,
                        &cu,
                        ru,
                    );
                    drawn.push(tok);
                }
                let walk = st.tree.greedy_walk(&drawn);
                let root_tok = walk.emitted_tokens[0] as usize;
                root_counts[root_tok] += 1;
                if walk.accepted_nodes.len() >= 2 && st.tree.tokens[walk.accepted_nodes[1]] == 25 {
                    sam_only_hits += 1;
                }
                // Check depth-1 child 0's distribution whenever the tree walk actually
                // entered child 0 (verifying full multi-level unbiasedness!).
                if walk.accepted_nodes.len() >= 2 && st.tree.tokens[walk.accepted_nodes[1]] == 0 {
                    child0_counts[walk.emitted_tokens[1] as usize] += 1;
                }
            }
            assert_chi_square_matches(&root_counts, &expected_root, &format!("{name}_root"));
            if child0_counts.iter().sum::<u64>() >= 5000 {
                assert_chi_square_matches(
                    &child0_counts,
                    &expected_child0,
                    &format!("{name}_depth1_child0"),
                );
            }
            if !lookup_props.is_empty() {
                assert!(
                    sam_only_hits > 100,
                    "{name}: SAM-only child 25 must be accepted in tree walk via residual draw, got {sam_only_hits}"
                );
            }
        }
    }

    #[test]
    fn monte_carlo_1_to_4_children_adversarial_q_and_masked_open_id() {
        const TRIALS: usize = 60_000;
        const VOCAB: usize = 32;
        const OPEN_ID: usize = 3;
        let mut rng = StdRng::seed_from_u64(0xBAD_C0DE_9999);

        let mut logits = vec![-2.0f32; VOCAB];
        logits[0] = 2.0;
        logits[1] = 1.6;
        logits[2] = 1.2;
        logits[OPEN_ID] = f32::NEG_INFINITY; // Masked open_id!
        logits[4] = 0.9;
        logits[5] = 0.6;
        logits[10] = 1.4;
        logits[11] = 0.8;

        let cfg = SamplingConfig {
            temperature: Some(1.0),
            top_k: Some(0),
            top_p: Some(1.0),
            min_p: Some(0.0),
        };
        let target_p = exact_target_probs(&logits, cfg);
        assert_eq!(target_p[OPEN_ID], 0.0);

        // Adversarial mismatched draft q: puts massive weight on masked OPEN_ID (0.70)
        // and low-target tokens (20..23), tiny weight on high-target tokens (0, 1).
        for num_cands in 1..=4usize {
            let mut cand_ids = vec![-1i32; 8];
            let mut cand_q = vec![0.0f32; 8];
            let raw: &[(i32, f32)] = &[(OPEN_ID as i32, 0.70), (20, 0.15), (0, 0.10), (1, 0.05)];
            let sum: f32 = raw[..num_cands].iter().map(|&(_, q)| q).sum();
            for (i, &(id, q)) in raw[..num_cands].iter().enumerate() {
                cand_ids[i] = id;
                cand_q[i] = q / sum;
            }

            let mut counts = vec![0u64; VOCAB];
            for _ in 0..TRIALS {
                let draws = draw_children_without_replacement(&cand_ids, &cand_q, &mut rng);
                let cu = [
                    rng.random::<f32>(),
                    rng.random::<f32>(),
                    rng.random::<f32>(),
                    rng.random::<f32>(),
                ];
                let ru = rng.random::<f32>();
                let tok = reference_tree_node_draw(&target_p, &cand_ids, &cand_q, &draws, &cu, ru);
                counts[tok as usize] += 1;
            }
            assert_eq!(
                counts[OPEN_ID], 0,
                "masked open_id must NEVER be accepted even when draft assigns it 70%+ mass (k={num_cands})"
            );
            assert_chi_square_matches(
                &counts,
                &target_p,
                &format!("adversarial_q_k{num_cands}_masked_open"),
            );
        }
    }

    #[test]
    fn calibrated_moe_cost_curve_adapts_to_confidence_and_context_length() {
        let overrides = Inkling2CostCurveOverrides::default();
        let cost_2k = overrides.calibrated_cost_model(2_000, 16);
        let cost_100k = overrides.calibrated_cost_model(100_000, 16);
        assert!((cost_2k.slope_ms - 2.3).abs() < 1e-9);
        assert_eq!(cost_2k.min_nodes, 4);
        assert!((cost_100k.base_ms - cost_2k.base_ms - 0.09 * 98.0).abs() < 1e-6);

        // Low-confidence thinking estimates -> compact 4..6 node tree instead of 8..16.
        let low_conf = [
            1.0f32, 0.50, 0.25, 0.20, 0.12, 0.09, 0.06, 0.04, 0.03, 0.02, 0.01, 0.01,
        ];
        let low_t = cost_2k.choose_tree_size(&low_conf);
        assert!(
            (4..=6).contains(&low_t),
            "low-confidence cycle should choose compact 4..=6 tree, got {low_t}"
        );

        // High-confidence / SAM matching estimates -> expands to 12..16 nodes.
        let high_conf = [
            1.0f32, 0.96, 0.93, 0.90, 0.87, 0.84, 0.81, 0.78, 0.75, 0.72, 0.69, 0.66, 0.63, 0.60,
            0.57, 0.54,
        ];
        let high_t = cost_2k.choose_tree_size(&high_conf);
        assert!(
            high_t >= 12,
            "high-confidence / SAM cycle should expand to >=12 nodes, got {high_t}"
        );

        // Medium-confidence cycle widens at 100k context vs 2k context.
        let med_conf = [
            1.0f32, 0.70, 0.48, 0.35, 0.28, 0.23, 0.19, 0.16, 0.14, 0.12, 0.10, 0.08,
        ];
        assert!(
            cost_100k.choose_tree_size(&med_conf) >= cost_2k.choose_tree_size(&med_conf),
            "longer context must never shrink optimal tree width"
        );
    }

    #[test]
    fn gpu_sampled_tree_kernel_matches_exact_target_law_and_masks_open_id() {
        if !sampled_tree_kernel_supported() {
            return;
        }
        const VOCAB: usize = 512;
        const OPEN_ID: usize = 7;
        const BATCH: usize = 16;
        const BATCHES: usize = 600; // 9,600 GPU draws per mode
        let mut rng = StdRng::seed_from_u64(0x6900_72EE);

        let mut base_logits = vec![-4.0f32; VOCAB];
        for &(tok, val) in &[
            (0usize, 2.4f32),
            (1, 2.0),
            (2, 1.7),
            (3, 1.3),
            (4, 1.0),
            (5, 0.7),
            (OPEN_ID, f32::NEG_INFINITY),
            (20, 1.5),
            (300, 1.2),
            (500, 0.9),
        ] {
            base_logits[tok] = val;
        }
        let mut logits_rows = Vec::with_capacity(BATCH * VOCAB);
        for _ in 0..BATCH {
            logits_rows.extend_from_slice(&base_logits);
        }
        let logits_arr =
            MxArray::from_float32(&logits_rows, &[BATCH as i64, VOCAB as i64]).unwrap();

        let cand_ids_row: [i32; 8] = [0, 1, 2, OPEN_ID as i32, 3, 4, 20, 99];
        let cand_q_row: [f32; 8] = [0.22, 0.20, 0.15, 0.25, 0.08, 0.05, 0.03, 0.02];

        for &(label, cfg) in &[
            (
                "gpu_full_vocab_t1_p1",
                SamplingConfig {
                    temperature: Some(1.0),
                    top_k: Some(0),
                    top_p: Some(1.0),
                    min_p: Some(0.0),
                },
            ),
            (
                "gpu_full_vocab_t08_p095",
                SamplingConfig {
                    temperature: Some(0.8),
                    top_k: Some(0),
                    top_p: Some(0.95),
                    min_p: Some(0.0),
                },
            ),
            (
                "gpu_topk20_t1",
                SamplingConfig {
                    temperature: Some(1.0),
                    top_k: Some(20),
                    top_p: Some(1.0),
                    min_p: Some(0.0),
                },
            ),
        ] {
            let expected = exact_target_probs(&base_logits, cfg);
            let mut counts = vec![0u64; VOCAB];

            for _ in 0..BATCHES {
                let mut candidate_ids = Vec::with_capacity(BATCH * 8);
                let mut candidate_probs = Vec::with_capacity(BATCH * 8);
                let mut child_draws = Vec::with_capacity(BATCH * SAMPLED_TREE_MAX_CHILDREN);
                for row in 0..BATCH {
                    candidate_ids.extend_from_slice(&cand_ids_row);
                    candidate_probs.extend_from_slice(&cand_q_row);
                    if row % 4 == 3 {
                        // Exercise unexpanded/leaf row (`child_draws[0] == -1`) alongside branched rows!
                        child_draws
                            .extend_from_slice(&[SAMPLED_TREE_NO_DRAW; SAMPLED_TREE_MAX_CHILDREN]);
                    } else {
                        let d =
                            draw_children_without_replacement(&cand_ids_row, &cand_q_row, &mut rng);
                        child_draws.extend_from_slice(&d);
                    }
                }
                let st = SampledVerifyTree {
                    tree: VerifyTree::from_chain(&[0u32; BATCH]).unwrap(),
                    candidates_width: 8,
                    candidate_ids,
                    candidate_probs,
                    child_draws,
                };
                let drawn = submit_sampled_tree_rows(&logits_arr, &st, cfg, &mut rng).unwrap();
                let drawn_vec = drawn.to_int32().unwrap();
                assert_eq!(drawn_vec.len(), BATCH);
                for &tok in drawn_vec.as_ref() {
                    assert!(tok >= 0 && (tok as usize) < VOCAB);
                    counts[tok as usize] += 1;
                }
            }
            assert_eq!(
                counts[OPEN_ID], 0,
                "{label}: Metal kernel must never emit masked open_id"
            );
            assert_chi_square_matches(&counts, &expected, label);
        }
    }

    #[test]
    fn deterministic_pre_reservation_preserves_unbiased_root_distribution_under_tight_kv_cap() {
        const TRIALS: usize = 60_000;
        const TOP_K: usize = 5;
        const KV_CAP: usize = 9;
        let mut rng = StdRng::seed_from_u64(0xD37E_2026_5A17);

        // Synthetic lattice with 5 equally likely root tokens (0..5):
        // - Predecessor 0 has 2 viable depth-2 children -> total 1 + 4 + (2 + 1 + 1 + 1) = 10 nodes
        //   whenever token 0 is drawn among the 4 root children (prob 4/5).
        // - Predecessors 1..5 each have 1 viable depth-2 child -> total 1 + 4 + (1 + 1 + 1 + 1) = 9
        //   nodes whenever token 0 is NOT drawn (prob 1/5).
        // Under a 9-row KV cap, post-RNG reservation + retry would keep 9-node trees (where token 0
        // is absent) and retry 10-node trees, biasing P(token 0) from 0.20 down to 0.16.
        let candidates: Vec<u32> = vec![0, 1, 2, 3, 4, 0, 1, 2, 3, 4];
        let mut scores = vec![f32::NEG_INFINITY; 2 * TOP_K * TOP_K];
        // Slot 0, predecessor 0: uniform over tokens 0..5.
        for score in &mut scores[..TOP_K] {
            *score = 0.0;
        }
        // Slot 1, predecessor 0: 2 viable children (tokens 0 and 1).
        let slot1_base = TOP_K * TOP_K;
        scores[slot1_base] = 0.0;
        scores[slot1_base + 1] = 0.0;
        // Slot 1, predecessors 1..5: 1 viable child (token 0).
        for pred in 1..TOP_K {
            scores[slot1_base + pred * TOP_K] = 0.0;
        }
        let lattice = DraftLattice::from_selector_scores(&candidates, &scores, 2, TOP_K);
        let lookup = TreeLookupQuery {
            eff_max_depth: 7,
            match_len: 0,
            proposals: Vec::new(),
            lookup_len: 0,
        };
        let budget = VerifyBudget::new();
        let lookup_acc = LookupAcceptance::new();
        let cost = TreeCostModel {
            base_ms: 14.0,
            slope_ms: 0.05,
            min_nodes: 1,
            bucketed: false,
        };

        // First confirm the synthetic lattice genuinely has RNG-dependent tree sizes (9 vs 10)
        // when grown with an unconstrained budget of 12 nodes.
        let mut saw_9_without_tok0 = false;
        let mut saw_10_with_tok0 = false;
        let mut probe_rng = StdRng::seed_from_u64(0x1234_5678);
        for _ in 0..256 {
            let st = build_sampled_verify_tree_with_budget(
                42,
                &lattice,
                &lookup,
                12,
                1.0,
                &budget,
                &lookup_acc,
                &mut probe_rng,
            );
            let root_has_0 =
                (1..st.tree.len()).any(|i| st.tree.parent[i] == 0 && st.tree.tokens[i] == 0);
            if root_has_0 {
                assert_eq!(st.tree.len(), 10);
                saw_10_with_tok0 = true;
            } else {
                assert_eq!(st.tree.len(), 9);
                saw_9_without_tok0 = true;
            }
        }
        assert!(
            saw_9_without_tok0 && saw_10_with_tok0,
            "synthetic lattice must produce both 9-node (no token 0) and 10-node (with token 0) trees"
        );

        // Deterministic pre-reservation under KV_CAP = 9 (mirroring `verify_tree_sampled`):
        // plan size with ZERO RNG, shrink through `[8, 4, 1]` before touching RNG, then build ONCE.
        let effective_cap = 12usize;
        let mut planned_nodes = plan_sampled_verify_tree_size(
            42,
            &lattice,
            &lookup,
            effective_cap,
            1.0,
            &budget,
            &lookup_acc,
            Some(&cost),
        );
        assert_eq!(
            planned_nodes, 10,
            "deterministic planner must want 10 nodes before KV cap"
        );
        let mut reserved = planned_nodes <= KV_CAP;
        if !reserved && planned_nodes > 1 {
            for fallback_cap in [8usize, 4, 1] {
                if fallback_cap >= planned_nodes {
                    continue;
                }
                let candidate_nodes = plan_sampled_verify_tree_size(
                    42,
                    &lattice,
                    &lookup,
                    effective_cap.min(fallback_cap),
                    1.0,
                    &budget,
                    &lookup_acc,
                    Some(&cost),
                );
                if candidate_nodes >= planned_nodes {
                    continue;
                }
                planned_nodes = candidate_nodes;
                if planned_nodes <= KV_CAP {
                    reserved = true;
                    break;
                }
            }
        }
        assert!(reserved, "deterministic fallback must fit within KV_CAP");
        let reserved_nodes = planned_nodes;
        assert_eq!(reserved_nodes, 8);

        let target_p = [0.2f64; TOP_K];
        let mut root_counts = [0u64; TOP_K];
        for _ in 0..TRIALS {
            let st = build_sampled_verify_tree_with_budget(
                42,
                &lattice,
                &lookup,
                reserved_nodes,
                1.0,
                &budget,
                &lookup_acc,
                &mut rng,
            );
            assert!(
                st.tree.len() <= reserved_nodes && reserved_nodes <= KV_CAP,
                "sampled tree len {} must never exceed deterministic reservation {reserved_nodes}",
                st.tree.len()
            );
            let cw = st.candidates_width;
            let draws_arr = [
                st.child_draws[0],
                st.child_draws[1],
                st.child_draws[2],
                st.child_draws[3],
            ];
            let cu = [
                rng.random::<f32>(),
                rng.random::<f32>(),
                rng.random::<f32>(),
                rng.random::<f32>(),
            ];
            let ru = rng.random::<f32>();
            let root_tok = reference_tree_node_draw(
                &target_p,
                &st.candidate_ids[..cw],
                &st.candidate_probs[..cw],
                &draws_arr,
                &cu,
                ru,
            );
            root_counts[root_tok as usize] += 1;
        }
        assert_chi_square_matches(
            &root_counts,
            &target_p,
            "deterministic_pre_reservation_kv_cap_9",
        );
    }

    fn make_branching_test_tree() -> VerifyTree {
        // Root 0 (tok 10) -> child 1 (tok 20) -> grandchild 3 (tok 40)
        //                 -> child 2 (tok 30)
        let parent = vec![-1i32, 0, 0, 1];
        let conv_taps = compute_conv_taps(&parent);
        VerifyTree {
            tokens: vec![10, 20, 30, 40],
            parent,
            depth: vec![0, 1, 1, 2],
            ancestors_mask: vec![0b0001, 0b0011, 0b0101, 0b1011],
            conv_taps,
            draft_probs: vec![1.0, 0.5, 0.3, 0.4],
            estimates: vec![1.0, 0.5, 0.3, 0.2],
            caps: vec![1.0, 1.0, 0.5, 1.0],
            on_chain: vec![true, false, false, false],
        }
    }

    #[test]
    fn walk_sampled_tree_ignores_empty_sentinel_on_unvisited_child() {
        let tree = make_branching_test_tree();

        // Case 1: root draws valid bonus token 99 outside the tree; all unvisited child rows are -1.
        let walk_root = walk_sampled_tree(&tree, &[99, -1, -1, -1], &[])
            .expect("unvisited -1 child rows must not abort valid root draw");
        assert!(walk_root.trailing_empty_row_error.is_none());
        assert_eq!(walk_root.walk.accepted_nodes, vec![0]);
        assert_eq!(walk_root.walk.emitted_tokens, vec![99]);
        assert_eq!(walk_root.walk.next_anchor, 99);
        assert!(walk_root.walk.is_contiguous_prefix);

        // Case 2: walk accepts child 1 (tok 20), then draws bonus token 77; unvisited sibling 2
        // and unvisited grandchild 3 have -1.
        let walk_child1 = walk_sampled_tree(&tree, &[20, 77, -1, -1], &[])
            .expect("unvisited sibling/grandchild -1 rows must not abort walk");
        assert!(walk_child1.trailing_empty_row_error.is_none());
        assert_eq!(walk_child1.walk.accepted_nodes, vec![0, 1]);
        assert_eq!(walk_child1.walk.emitted_tokens, vec![20, 77]);
        assert_eq!(walk_child1.walk.next_anchor, 77);
        assert!(walk_child1.walk.is_contiguous_prefix);

        // Also confirm `finalize_sampled_tree_walk` succeeds cleanly on the same input.
        let lookup = TreeLookupQuery {
            eff_max_depth: 4,
            match_len: 0,
            proposals: Vec::new(),
            lookup_len: 0,
        };
        let lattice = DraftLattice::empty();
        let mut budget = VerifyBudget::new();
        let mut lookup_acc = LookupAcceptance::new();
        let (final_walk, lookup_accepted) = finalize_sampled_tree_walk(
            &tree,
            &[99, -1, -1, -1],
            &[],
            &lookup,
            &lattice,
            &mut budget,
            &mut lookup_acc,
        )
        .expect("finalize_sampled_tree_walk must succeed with unvisited -1 rows");
        assert_eq!(final_walk.emitted_tokens, vec![99]);
        assert_eq!(lookup_accepted, 0);
    }

    #[test]
    fn walk_sampled_tree_stops_on_eos_and_extra_eos_before_empty_post_eos_child_row() {
        let tree = make_branching_test_tree();
        const EOS: u32 = 20; // matches child node 1 of root
        const EXTRA_EOS: u32 = 30; // matches child node 2 of root

        // Case 1: root draws primary `eos_id` (20), which IS tree child node 1,
        // and post-EOS child node 1 has empty sentinel `-1`.
        let walk_eos = walk_sampled_tree(&tree, &[EOS as i32, -1, -1, -1], &[EOS, EXTRA_EOS])
            .expect("walk must stop on primary EOS without stepping into post-EOS child row");
        assert!(walk_eos.trailing_empty_row_error.is_none());
        assert_eq!(walk_eos.walk.emitted_tokens, vec![EOS]);
        assert_eq!(walk_eos.walk.accepted_nodes, vec![0]);
        assert_eq!(walk_eos.walk.next_anchor, EOS);
        assert!(walk_eos.walk.is_contiguous_prefix);

        // Case 2: root draws `extra_eos_id` (30), which IS tree child node 2,
        // and post-EOS child node 2 has empty sentinel `-1`.
        let walk_extra =
            walk_sampled_tree(&tree, &[EXTRA_EOS as i32, 99, -1, -1], &[EOS, EXTRA_EOS])
                .expect("walk must stop on extra EOS without stepping into post-EOS child row");
        assert!(walk_extra.trailing_empty_row_error.is_none());
        assert_eq!(walk_extra.walk.emitted_tokens, vec![EXTRA_EOS]);
        assert_eq!(walk_extra.walk.accepted_nodes, vec![0]);
        assert_eq!(walk_extra.walk.next_anchor, EXTRA_EOS);
        assert!(walk_extra.walk.is_contiguous_prefix);

        // Case 3: deeper stop — root accepts non-stop child 1 (20), child 1 draws
        // stop token 40 (matching grandchild node 3 whose row is `-1`).
        let walk_deep = walk_sampled_tree(&tree, &[20, 40, -1, -1], &[40])
            .expect("walk must stop on deeper stop token before stepping into grandchild -1 row");
        assert!(walk_deep.trailing_empty_row_error.is_none());
        assert_eq!(walk_deep.walk.emitted_tokens, vec![20, 40]);
        assert_eq!(walk_deep.walk.accepted_nodes, vec![0, 1]);
        assert_eq!(walk_deep.walk.next_anchor, 40);
        assert!(walk_deep.walk.is_contiguous_prefix);

        // Case 4: `finalize_sampled_tree_walk` threads `stop_tokens` through identically.
        let lookup = TreeLookupQuery {
            eff_max_depth: 4,
            match_len: 0,
            proposals: Vec::new(),
            lookup_len: 0,
        };
        let lattice = DraftLattice::empty();
        let mut budget = VerifyBudget::new();
        let mut lookup_acc = LookupAcceptance::new();
        let (final_walk, _) = finalize_sampled_tree_walk(
            &tree,
            &[EOS as i32, -1, -1, -1],
            &[EOS, EXTRA_EOS],
            &lookup,
            &lattice,
            &mut budget,
            &mut lookup_acc,
        )
        .expect("finalize_sampled_tree_walk must stop cleanly on EOS child with -1 row");
        assert_eq!(final_walk.emitted_tokens, vec![EOS]);
        assert_eq!(final_walk.accepted_nodes, vec![0]);
    }

    #[test]
    fn walk_sampled_tree_errors_on_root_sentinel_and_defers_non_root_empty_child_row() {
        let tree = make_branching_test_tree();

        // Case 1: root itself is -1 -> still returns immediate Err (no valid prefix).
        let err_root = walk_sampled_tree(&tree, &[-1, 20, 30, 40], &[])
            .expect_err("root -1 draw must return immediate error");
        assert!(
            err_root.reason.contains("no positive probability mass"),
            "unexpected error reason for root -1: {}",
            err_root.reason
        );

        // Case 2: root draws 30 (matches child 2), whose row is -1 -> returns valid
        // accepted prefix [30] with accepted_nodes=[0] PLUS deferred trailing_empty_row_error
        // so post-walk stop/budget/repetition/cancel clamping runs first.
        let deferred_child = walk_sampled_tree(&tree, &[30, 99, -1, 99], &[])
            .expect("non-root child -1 must return valid prefix + deferred error");
        assert_eq!(deferred_child.walk.emitted_tokens, vec![30]);
        assert_eq!(deferred_child.walk.accepted_nodes, vec![0]);
        assert_eq!(deferred_child.walk.next_anchor, 30);
        assert!(deferred_child.walk.is_contiguous_prefix);
        assert!(
            deferred_child
                .trailing_empty_row_error
                .as_deref()
                .is_some_and(|msg| msg.contains("no positive probability mass")),
            "expected deferred empty-row error, got {:?}",
            deferred_child.trailing_empty_row_error
        );

        // Case 3: deeper grandchild -1 -> returns valid prefix [20, 40] + deferred error
        // via `finalize_sampled_tree_walk_deferred`, while standalone `finalize_sampled_tree_walk`
        // outside `ActiveTreeVerifyGuard` still surfaces the error.
        let lookup = TreeLookupQuery {
            eff_max_depth: 4,
            match_len: 0,
            proposals: Vec::new(),
            lookup_len: 0,
        };
        let lattice = DraftLattice::empty();
        let mut budget = VerifyBudget::new();
        let mut lookup_acc = LookupAcceptance::new();
        let (deferred_deep, lookup_accepted) = finalize_sampled_tree_walk_deferred(
            &tree,
            &[20, 40, 99, -1],
            &[],
            &lookup,
            &lattice,
            &mut budget,
            &mut lookup_acc,
        )
        .expect(
            "finalize_sampled_tree_walk_deferred must preserve valid prefix before -1 grandchild",
        );
        assert_eq!(deferred_deep.walk.emitted_tokens, vec![20, 40]);
        assert_eq!(deferred_deep.walk.accepted_nodes, vec![0, 1]);
        assert_eq!(deferred_deep.walk.next_anchor, 40);
        assert!(deferred_deep.walk.is_contiguous_prefix);
        assert_eq!(lookup_accepted, 0);
        assert!(
            deferred_deep
                .trailing_empty_row_error
                .as_deref()
                .is_some_and(|msg| msg.contains("no positive probability mass"))
        );

        let err_finalize = finalize_sampled_tree_walk(
            &tree,
            &[20, 40, 99, -1],
            &[],
            &lookup,
            &lattice,
            &mut budget,
            &mut lookup_acc,
        )
        .expect_err(
            "standalone finalize_sampled_tree_walk outside ActiveTreeVerifyGuard must fail",
        );
        assert!(
            err_finalize.reason.contains("no positive probability mass"),
            "unexpected finalize error reason: {}",
            err_finalize.reason
        );
    }

    #[test]
    fn tree_reject_subnormal_residual_and_rest_stay_finite_and_unbiased() {
        const SUBNORMAL: f32 = 1.0e-40_f32;
        assert!(SUBNORMAL > 0.0 && SUBNORMAL.is_finite() && SUBNORMAL.is_subnormal());
        assert!(!(1.0f32 / SUBNORMAL).is_finite());

        // Case 1: Subnormal `residual` (1.0 / residual overflows to +inf).
        // Guard must break before `0.0 * +inf = NaN` corrupts `p`.
        let target_res = [0.5f64, 0.5, f64::from(SUBNORMAL), 0.0];
        let cand_ids = [0i32, 1, -1, -1];
        let cand_q_res = [0.6f32, 0.6, 0.0, 0.0];
        let child_draws = [0i32, 1, SAMPLED_TREE_NO_DRAW, SAMPLED_TREE_NO_DRAW];
        let child_u_reject = [0.95f32, 0.95, 0.5, 0.5];
        for (ru, expected_tok) in [(0.0f32, 0u32), (0.25, 0), (0.75, 1), (0.9999, 1)] {
            let tok = reference_tree_node_draw(
                &target_res,
                &cand_ids,
                &cand_q_res,
                &child_draws,
                &child_u_reject,
                ru,
            );
            assert_eq!(
                tok, expected_tok,
                "subnormal residual must break cleanly and draw finite token for ru={ru}"
            );
        }

        // Case 2: Subnormal `rest` (1.0 / rest overflows to +inf).
        // Guard must break immediately instead of leaving unnormalized subnormal `q[1]`
        // that would over-accept child 1, preserving exact residual law `(p', outside')`.
        let target_rest = [0.2f64, 0.3, 0.5, 0.0];
        let cand_q_rest = [1.0f32, SUBNORMAL, 0.0, 0.0];
        let child_u_mid = [0.5f32, 0.5, 0.5, 0.5];
        assert_eq!(
            reference_tree_node_draw(
                &target_rest,
                &cand_ids,
                &cand_q_rest,
                &child_draws,
                &child_u_mid,
                0.1,
            ),
            1,
            "residual draw below p'[1]=0.375 must select token 1"
        );
        assert_eq!(
            reference_tree_node_draw(
                &target_rest,
                &cand_ids,
                &cand_q_rest,
                &child_draws,
                &child_u_mid,
                0.9,
            ),
            2,
            "residual draw above p'[1]=0.375 must select outside token 2 (not over-accept child 1)"
        );

        let mut rng = StdRng::seed_from_u64(0x50B4_0207);
        let mut counts = [0u64; 4];
        for _ in 0..20_000 {
            let cu = [
                rng.random::<f32>(),
                rng.random::<f32>(),
                rng.random::<f32>(),
                rng.random::<f32>(),
            ];
            let ru = rng.random::<f32>();
            let tok = reference_tree_node_draw(
                &target_rest,
                &cand_ids,
                &cand_q_rest,
                &child_draws,
                &cu,
                ru,
            );
            assert!((tok as usize) < 3, "unexpected token {tok}");
            counts[tok as usize] += 1;
        }
        assert_chi_square_matches(&counts, &target_rest, "cpu_subnormal_rest_exact_law");
    }

    #[test]
    fn gpu_sampled_tree_subnormal_residual_and_rest_stay_valid_and_unbiased() {
        if !sampled_tree_kernel_supported() {
            return;
        }
        const VOCAB: usize = 64;
        const BATCH: usize = 16;
        const SUBNORMAL: f32 = 1.0e-40_f32;
        let mut rng = StdRng::seed_from_u64(0x50B4_97A1);

        let modes = [
            (
                "full_vocab",
                SamplingConfig {
                    temperature: Some(1.0),
                    top_k: Some(0),
                    top_p: Some(1.0),
                    min_p: Some(0.0),
                },
            ),
            (
                "top_k_16",
                SamplingConfig {
                    temperature: Some(1.0),
                    top_k: Some(16),
                    top_p: Some(1.0),
                    min_p: Some(0.0),
                },
            ),
        ];

        // Part 1: Subnormal `residual` (`exp(-90) / 2 ~= 4.1e-40`, `1 / residual = +inf`).
        let mut res_row = vec![f32::NEG_INFINITY; VOCAB];
        res_row[0] = 0.0;
        res_row[1] = 0.0;
        res_row[2] = -90.0;
        let mut res_logits = Vec::with_capacity(BATCH * VOCAB);
        for _ in 0..BATCH {
            res_logits.extend_from_slice(&res_row);
        }
        let res_logits_arr =
            MxArray::from_float32(&res_logits, &[BATCH as i64, VOCAB as i64]).unwrap();
        let res_st = SampledVerifyTree {
            tree: VerifyTree::from_chain(&[0u32; BATCH]).unwrap(),
            candidates_width: 4,
            candidate_ids: [0i32, 1, -1, -1].repeat(BATCH),
            candidate_probs: [0.6f32, 0.6, 0.0, 0.0].repeat(BATCH),
            child_draws: [0i32, 1, SAMPLED_TREE_NO_DRAW, SAMPLED_TREE_NO_DRAW].repeat(BATCH),
        };
        for &(label, cfg) in &modes {
            for _ in 0..8 {
                let drawn = submit_sampled_tree_rows(&res_logits_arr, &res_st, cfg, &mut rng)
                    .unwrap()
                    .to_int32()
                    .unwrap();
                assert_eq!(drawn.len(), BATCH);
                for &tok in drawn.as_ref() {
                    assert!(
                        (0..=2).contains(&tok),
                        "{label}: subnormal residual must yield valid token in 0..=2, got {tok}"
                    );
                }
            }
        }

        // Part 2: Subnormal `rest` (`q = [1.0, 1e-40]`) must preserve exact target law `[0.2, 0.3, 0.5]`.
        let mut rest_row = vec![f32::NEG_INFINITY; VOCAB];
        rest_row[0] = 0.2f32.ln();
        rest_row[1] = 0.3f32.ln();
        rest_row[2] = 0.5f32.ln();
        let mut rest_logits = Vec::with_capacity(BATCH * VOCAB);
        for _ in 0..BATCH {
            rest_logits.extend_from_slice(&rest_row);
        }
        let rest_logits_arr =
            MxArray::from_float32(&rest_logits, &[BATCH as i64, VOCAB as i64]).unwrap();
        let rest_st = SampledVerifyTree {
            tree: VerifyTree::from_chain(&[0u32; BATCH]).unwrap(),
            candidates_width: 4,
            candidate_ids: [0i32, 1, -1, -1].repeat(BATCH),
            candidate_probs: [1.0f32, SUBNORMAL, 0.0, 0.0].repeat(BATCH),
            child_draws: [0i32, 1, SAMPLED_TREE_NO_DRAW, SAMPLED_TREE_NO_DRAW].repeat(BATCH),
        };
        for &(label, cfg) in &modes {
            let expected = exact_target_probs(&rest_row, cfg);
            let mut counts = vec![0u64; VOCAB];
            for _ in 0..400 {
                let drawn = submit_sampled_tree_rows(&rest_logits_arr, &rest_st, cfg, &mut rng)
                    .unwrap()
                    .to_int32()
                    .unwrap();
                assert_eq!(drawn.len(), BATCH);
                for &tok in drawn.as_ref() {
                    assert!(
                        (0..=2).contains(&tok),
                        "{label}: subnormal rest must yield valid token in 0..=2, got {tok}"
                    );
                    counts[tok as usize] += 1;
                }
            }
            assert_chi_square_matches(&counts, &expected, &format!("metal_subnormal_rest_{label}"));
        }
    }

    #[test]
    fn bf16_sampled_tree_rows_matches_float32_bit_for_bit() {
        use rand::SeedableRng;
        if !mlx_core::accelerator::metal_ops_available()
            || !unsafe { mlx_sys::mlx_dflash2_sampled_tree_supported() }
        {
            return;
        }
        const VOCAB: usize = 1024;
        const ROWS: usize = 8;
        let mut raw = vec![0.0f32; ROWS * VOCAB];
        let mut s = 0x73EE_BF16u64;
        let mut next = || -> f32 {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            ((s >> 40) as f32 / (1u32 << 24) as f32) * 6.0 - 3.0
        };
        for r in 0..ROWS {
            for v in 0..VOCAB {
                raw[r * VOCAB + v] = next();
            }
            raw[r * VOCAB + r * 11 + 2] = 7.5;
            raw[r * VOCAB + r * 11 + 5] = 7.5;
        }
        let logits_bf16 = MxArray::from_float32(&raw, &[ROWS as i64, VOCAB as i64])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
        let logits_f32 = logits_bf16.astype(DType::Float32).unwrap();
        MxArray::eval_arrays(&[&logits_bf16, &logits_f32]).unwrap();

        let st = SampledVerifyTree {
            tree: VerifyTree::from_chain(&[0u32; ROWS]).unwrap(),
            candidates_width: 4,
            candidate_ids: (0..ROWS)
                .flat_map(|r| {
                    [
                        (r * 11 + 2) as i32,
                        (r * 11 + 5) as i32,
                        (r * 11 + 9) as i32,
                        -1,
                    ]
                })
                .collect(),
            candidate_probs: [0.35f32, 0.25, 0.15, 0.0].repeat(ROWS),
            child_draws: (0..ROWS)
                .flat_map(|r| {
                    if r % 2 == 0 {
                        [0i32, 1, 2, SAMPLED_TREE_NO_DRAW]
                    } else {
                        [SAMPLED_TREE_NO_DRAW; 4]
                    }
                })
                .collect(),
        };

        for (label, cfg) in [
            (
                "top_k",
                SamplingConfig {
                    temperature: Some(0.8),
                    top_k: Some(32),
                    top_p: Some(0.92),
                    min_p: Some(0.05),
                },
            ),
            (
                "full_vocab",
                SamplingConfig {
                    temperature: Some(0.9),
                    top_k: Some(0),
                    top_p: Some(0.9),
                    min_p: Some(0.04),
                },
            ),
        ] {
            let mut rng_bf16 = rand::rngs::StdRng::seed_from_u64(0x9876_5432);
            let mut rng_f32 = rand::rngs::StdRng::seed_from_u64(0x9876_5432);
            let got_bf16 = submit_sampled_tree_rows(&logits_bf16, &st, cfg, &mut rng_bf16)
                .unwrap()
                .to_int32()
                .unwrap();
            let got_f32 = submit_sampled_tree_rows(&logits_f32, &st, cfg, &mut rng_f32)
                .unwrap()
                .to_int32()
                .unwrap();
            assert_eq!(
                got_bf16.as_ref(),
                got_f32.as_ref(),
                "BF16 vs F32 sampled_tree_rows diverged for {label}"
            );
        }
    }

    #[test]
    fn batched_sampled_tree_rows_matches_solo_bit_for_bit_across_modes_and_widths() {
        if !sampled_tree_kernel_supported() {
            return;
        }
        const VOCAB: usize = 512;

        // Deterministic synthetic logits builder with ties & sharp peaks so both
        // rejection accept and residual fallback paths are exercised heavily.
        let make_logits_f32 = |rows: usize, seed: u64| -> Vec<f32> {
            let mut raw = vec![0.0f32; rows * VOCAB];
            let mut s = seed;
            let mut next = || -> f32 {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                ((s >> 40) as f32 / (1u32 << 24) as f32) * 6.0 - 3.0
            };
            for r in 0..rows {
                for v in 0..VOCAB {
                    raw[r * VOCAB + v] = next();
                }
                raw[r * VOCAB + ((r * 13 + 2) % VOCAB)] = 6.5;
                raw[r * VOCAB + ((r * 13 + 5) % VOCAB)] = 6.5;
                raw[r * VOCAB + ((r * 13 + 9) % VOCAB)] = 4.25;
            }
            raw
        };

        let make_tree = |rows: usize, cw: usize, out_of_range_draw: bool| -> SampledVerifyTree {
            if cw == 1 {
                // AR-sampled peer shape (1-node anchor, sentinel candidate, no children).
                return SampledVerifyTree {
                    tree: VerifyTree::from_chain(&vec![0u32; rows]).unwrap(),
                    candidates_width: 1,
                    candidate_ids: vec![-1; rows],
                    candidate_probs: vec![0.0; rows],
                    child_draws: vec![SAMPLED_TREE_NO_DRAW; rows * SAMPLED_TREE_MAX_CHILDREN],
                };
            }
            let mut candidate_ids = Vec::with_capacity(rows * cw);
            let mut candidate_probs = Vec::with_capacity(rows * cw);
            let mut child_draws = Vec::with_capacity(rows * SAMPLED_TREE_MAX_CHILDREN);
            for r in 0..rows {
                let mut sum = 0.0f32;
                let mut probs = Vec::with_capacity(cw);
                for c in 0..cw {
                    let tok = if c + 1 == cw && r % 3 == 2 {
                        -1i32
                    } else {
                        ((r * 13 + c * 3 + 2) % VOCAB) as i32
                    };
                    candidate_ids.push(tok);
                    let w = if tok < 0 { 0.0 } else { 1.0 / ((c + 1) as f32) };
                    probs.push(w);
                    sum += w;
                }
                for w in probs {
                    candidate_probs.push(if sum > 0.0 { w / sum } else { 0.0 });
                }
                if out_of_range_draw && r == 1 {
                    // Out-of-range child_draws (`>= cw`) must behave identically to solo
                    // (`SAMPLED_TREE_NO_DRAW`) even after padding width up to `max_c`.
                    child_draws.extend_from_slice(&[
                        cw as i32,
                        SAMPLED_TREE_NO_DRAW,
                        SAMPLED_TREE_NO_DRAW,
                        SAMPLED_TREE_NO_DRAW,
                    ]);
                } else if r % 3 == 0 {
                    let d1 = (1usize).min(cw - 1) as i32;
                    let d2 = (2usize).min(cw - 1) as i32;
                    let d3 = (3usize).min(cw - 1) as i32;
                    child_draws.extend_from_slice(&[0, d1, d2, d3]);
                } else if r % 3 == 1 {
                    let d1 = (1usize).min(cw - 1) as i32;
                    child_draws.extend_from_slice(&[
                        0,
                        d1,
                        SAMPLED_TREE_NO_DRAW,
                        SAMPLED_TREE_NO_DRAW,
                    ]);
                } else {
                    child_draws.extend_from_slice(&[SAMPLED_TREE_NO_DRAW; 4]);
                }
            }
            SampledVerifyTree {
                tree: VerifyTree::from_chain(&vec![0u32; rows]).unwrap(),
                candidates_width: cw,
                candidate_ids,
                candidate_probs,
                child_draws,
            }
        };

        let lane_configs: Vec<(&str, Vec<SampledVerifyTree>)> = vec![
            (
                "c2_mixed_16_and_ar1",
                vec![make_tree(8, 16, false), make_tree(1, 1, false)],
            ),
            (
                "c3_mixed_16_8_oor_and_ar1",
                vec![
                    make_tree(12, 16, false),
                    make_tree(6, 8, true),
                    make_tree(1, 1, false),
                ],
            ),
            (
                "c4_mixed_16_8_4_ar1",
                vec![
                    make_tree(8, 16, false),
                    make_tree(8, 8, false),
                    make_tree(4, 4, false),
                    make_tree(1, 1, false),
                ],
            ),
        ];

        let sampling_modes = [
            (
                "tree_select_topk32_rules",
                SamplingConfig {
                    temperature: Some(0.8),
                    top_k: Some(32),
                    top_p: Some(0.92),
                    min_p: Some(0.05),
                },
            ),
            (
                "tree_select_topk16_plain",
                SamplingConfig {
                    temperature: Some(1.0),
                    top_k: Some(16),
                    top_p: Some(1.0),
                    min_p: Some(0.0),
                },
            ),
            (
                "tree_finalize_plain",
                SamplingConfig {
                    temperature: Some(1.0),
                    top_k: Some(0),
                    top_p: Some(1.0),
                    min_p: Some(0.0),
                },
            ),
            (
                "tree_finalize_topp_minp",
                SamplingConfig {
                    temperature: Some(0.85),
                    top_k: Some(0),
                    top_p: Some(0.9),
                    min_p: Some(0.04),
                },
            ),
        ];

        for (case_idx, (case_name, trees)) in lane_configs.iter().enumerate() {
            let total_rows: usize = trees.iter().map(|t| t.tree.len()).sum();
            let raw = make_logits_f32(total_rows, 0xBA7C_0001u64 + case_idx as u64);
            let logits_f32 =
                MxArray::from_float32(&raw, &[total_rows as i64, VOCAB as i64]).unwrap();
            let logits_bf16 = logits_f32.astype(DType::BFloat16).unwrap();
            MxArray::eval_arrays(&[&logits_f32, &logits_bf16]).unwrap();

            let st_refs: Vec<&SampledVerifyTree> = trees.iter().collect();

            for &(dtype_name, logits) in &[("f32", &logits_f32), ("bf16", &logits_bf16)] {
                for (mode_idx, &(mode_name, cfg)) in sampling_modes.iter().enumerate() {
                    let mut solo_rngs: Vec<StdRng> = (0..trees.len())
                        .map(|l| {
                            StdRng::seed_from_u64(
                                0x5EED_0000
                                    + (case_idx as u64) * 100
                                    + (mode_idx as u64) * 10
                                    + l as u64,
                            )
                        })
                        .collect();
                    let mut batched_rngs: Vec<StdRng> = (0..trees.len())
                        .map(|l| {
                            StdRng::seed_from_u64(
                                0x5EED_0000
                                    + (case_idx as u64) * 100
                                    + (mode_idx as u64) * 10
                                    + l as u64,
                            )
                        })
                        .collect();

                    // Solo reference: L separate dispatches on sliced lane logits.
                    let mut want_all = Vec::with_capacity(total_rows);
                    let mut off = 0i64;
                    for (l, st) in trees.iter().enumerate() {
                        let t_l = st.tree.len() as i64;
                        let lane_logits = logits.slice_axis(0, off, off + t_l).unwrap();
                        off += t_l;
                        let drawn_l =
                            submit_sampled_tree_rows(&lane_logits, st, cfg, &mut solo_rngs[l])
                                .unwrap()
                                .to_int32()
                                .unwrap();
                        want_all.extend_from_slice(drawn_l.as_ref());
                    }

                    // Batched: ONE dispatch across all L lanes.
                    let dispatches_before =
                        TEST_SAMPLED_TREE_BATCHED_DISPATCHES.with(std::cell::Cell::get);
                    let got =
                        submit_sampled_tree_rows_batched(logits, &st_refs, cfg, |idx, t_l| {
                            let rng = &mut batched_rngs[idx];
                            let cu: Vec<f32> = (0..t_l * SAMPLED_TREE_MAX_CHILDREN)
                                .map(|_| rng.random::<f32>())
                                .collect();
                            let ru: Vec<f32> = (0..t_l).map(|_| rng.random::<f32>()).collect();
                            Ok((cu, ru))
                        })
                        .unwrap()
                        .to_int32()
                        .unwrap();
                    let dispatches_after =
                        TEST_SAMPLED_TREE_BATCHED_DISPATCHES.with(std::cell::Cell::get);

                    assert_eq!(
                        dispatches_after - dispatches_before,
                        1,
                        "{case_name}/{dtype_name}/{mode_name}: expected exactly 1 batched dispatch"
                    );
                    assert_eq!(
                        got.as_ref(),
                        want_all.as_slice(),
                        "{case_name}/{dtype_name}/{mode_name}: batched vs solo drawn tokens diverged"
                    );
                    for l in 0..trees.len() {
                        assert_eq!(
                            batched_rngs[l].random::<u64>(),
                            solo_rngs[l].random::<u64>(),
                            "{case_name}/{dtype_name}/{mode_name}: lane {l} RNG state diverged"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn batched_sampled_tree_rows_validates_before_touching_rng() {
        let make_st = |rows: usize, cw: usize| -> SampledVerifyTree {
            SampledVerifyTree {
                tree: VerifyTree::from_chain(&vec![0u32; rows]).unwrap(),
                candidates_width: cw,
                candidate_ids: vec![-1; rows * cw],
                candidate_probs: vec![0.0; rows * cw],
                child_draws: vec![SAMPLED_TREE_NO_DRAW; rows * SAMPLED_TREE_MAX_CHILDREN],
            }
        };
        let valid_cfg = SamplingConfig {
            temperature: Some(0.8),
            top_k: Some(16),
            top_p: Some(0.95),
            min_p: Some(0.0),
        };
        let t4 = make_st(4, 4);
        let t16 = make_st(16, 4);
        let logits_8 = MxArray::zeros(&[8, 32], Some(DType::Float32)).unwrap();
        let logits_4 = MxArray::zeros(&[4, 32], Some(DType::Float32)).unwrap();
        let logits_8_f16 = MxArray::zeros(&[8, 32], Some(DType::Float16)).unwrap();
        let logits_80 = MxArray::zeros(&[80, 32], Some(DType::Float32)).unwrap();
        let t_wide = make_st(4, SAMPLED_TREE_MAX_CANDIDATES + 1);

        let before = TEST_SAMPLED_TREE_BATCHED_DISPATCHES.with(std::cell::Cell::get);
        let check_err =
            |label: &str, logits: &MxArray, trees: &[&SampledVerifyTree], cfg: SamplingConfig| {
                let mut rng_called = false;
                let res = submit_sampled_tree_rows_batched(logits, trees, cfg, |_idx, _t_l| {
                    rng_called = true;
                    Ok((Vec::new(), Vec::new()))
                });
                assert!(res.is_err(), "{label}: expected validation Err");
                assert!(
                    !rng_called,
                    "{label}: draw_lane_uniforms must NOT be called on validation Err"
                );
            };

        check_err("single_lane", &logits_4, &[&t4], valid_cfg);
        check_err(
            "total_rows_gt_64",
            &logits_80,
            &[&t16, &t16, &t16, &t16, &t16],
            valid_cfg,
        );
        check_err("logits_row_mismatch", &logits_4, &[&t4, &t4], valid_cfg);
        check_err("logits_f16_dtype", &logits_8_f16, &[&t4, &t4], valid_cfg);
        check_err("cand_width_gt_max", &logits_8, &[&t4, &t_wide], valid_cfg);
        check_err(
            "greedy_temp",
            &logits_8,
            &[&t4, &t4],
            SamplingConfig {
                temperature: Some(0.0),
                ..valid_cfg
            },
        );
        check_err(
            "top_k_gt_max",
            &logits_8,
            &[&t4, &t4],
            SamplingConfig {
                top_k: Some(SAMPLED_TREE_MAX_TOP_K + 1),
                ..valid_cfg
            },
        );
        check_err(
            "nan_top_p",
            &logits_8,
            &[&t4, &t4],
            SamplingConfig {
                top_p: Some(f64::NAN),
                ..valid_cfg
            },
        );
        check_err(
            "inf_min_p",
            &logits_8,
            &[&t4, &t4],
            SamplingConfig {
                min_p: Some(f64::INFINITY),
                ..valid_cfg
            },
        );

        let after = TEST_SAMPLED_TREE_BATCHED_DISPATCHES.with(std::cell::Cell::get);
        assert_eq!(
            after, before,
            "failed validations must not increment TEST_SAMPLED_TREE_BATCHED_DISPATCHES"
        );
    }
}
