use mlx_core::array::MxArray;
use mlx_core::nn::losses::Losses;
use mlx_core::quality::scoring::{ScoreTotals, TeacherLogits, capture_chunk, score_chunk};
use mlx_core::transformer::KvFormat;

const POSITIONS: i64 = 8;
const VOCAB: i64 = 32;

/// A deterministic, non-degenerate `[8, 32]` logit block. The spread is wide
/// enough that the top-8 support carries most but not all of the mass, so
/// `teacher_tail_mass` is a meaningful non-zero number rather than an
/// underflowed zero.
fn fixture_logits() -> MxArray {
    let mut values = Vec::with_capacity((POSITIONS * VOCAB) as usize);
    for pos in 0..POSITIONS {
        for v in 0..VOCAB {
            let x = (pos * 7 + v * 13) % 29;
            values.push((x as f32) * 0.31 - 4.0);
        }
    }
    MxArray::from_float32(&values, &[POSITIONS, VOCAB]).unwrap()
}

fn fixture_targets() -> MxArray {
    let ids: Vec<u32> = (0..POSITIONS)
        .map(|p| ((p * 5 + 3) % VOCAB) as u32)
        .collect();
    MxArray::from_uint32(&ids, &[POSITIONS]).unwrap()
}

fn read_row(array: &MxArray) -> Vec<f32> {
    array.eval();
    array.to_float32().unwrap().to_vec()
}

/// Reference KL(P || Q) over log-probabilities: sum over the last axis,
/// mean over the rest.
fn kl_divergence(log_p: &MxArray, log_q: &MxArray) -> MxArray {
    let pointwise = log_p
        .exp()
        .unwrap()
        .mul(&log_p.sub(log_q).unwrap())
        .unwrap();
    pointwise
        .sum(Some(&[-1]), None)
        .unwrap()
        .mean(None, None)
        .unwrap()
}

/// A captured chunk keeps only its `[P, K]` support alive, not the `[P, V]`
/// partition it was cut from: a 100K-token row is 390 chunks of 256
/// positions, and a 248K vocabulary's ids are 254 MB a chunk.
/// Mutation: `capture_chunk` keeps the slice view of the order → red.
#[test]
fn a_captured_chunk_does_not_hold_the_full_vocabulary_alive() {
    const P: i64 = 64;
    const V: i64 = 65_536;
    let values: Vec<f32> = (0..P * V)
        .map(|i| ((i * 7919) % 104_729) as f32 * 1e-4)
        .collect();
    let targets = MxArray::from_uint32(&vec![3u32; P as usize], &[P]).unwrap();
    mlx_core::array::synchronize_and_clear_cache();
    let before = mlx_core::array::get_active_memory();
    let chunk = {
        let logits = MxArray::from_float32(&values, &[P, V]).unwrap();
        let chunk = capture_chunk(&logits, &targets, 8).unwrap();
        chunk.eval().unwrap();
        chunk
    };
    mlx_core::array::synchronize_and_clear_cache();
    let held = mlx_core::array::get_active_memory() - before;
    let full = (P * V * 4) as f64;
    assert!(
        held < full / 8.0,
        "a [{P}, 8] capture holds {held} bytes; the [{P}, {V}] order is {full}"
    );
    assert_eq!(chunk.support().unwrap(), 8);
}

/// THE gating property: a checkpoint scored against a reference captured
/// from ITSELF has zero divergence. Asserted EXACTLY — every KL term is
/// `p_v * (x - x)` on bit-identical inputs, so any tolerance here would be
/// hiding a defect rather than absorbing noise.
#[test]
fn scoring_a_capture_against_its_own_source_is_exactly_zero() {
    let logits = fixture_logits();
    let targets = fixture_targets();
    let reference = capture_chunk(&logits, &targets, 8).unwrap();
    let totals = score_chunk(&logits, &targets, &reference).unwrap();

    assert_eq!(totals.positions, POSITIONS as u64);
    assert_eq!(totals.kl_sum, 0.0, "self-KL must be exactly zero");
    assert_eq!(
        totals.top1_matches, POSITIONS as f64,
        "a checkpoint must agree with itself at every position"
    );
    assert_eq!(
        totals.nll_sum, totals.teacher_nll_sum,
        "student NLL must equal the cached teacher NLL bit for bit"
    );

    let report = totals
        .into_report(
            1,
            8,
            "self".to_string(),
            false,
            KvFormat::Bf16,
            [0, 0],
            Vec::new(),
        )
        .unwrap();
    assert_eq!(report.mean_kl_topk, 0.0);
    assert_eq!(report.top1_agreement, 1.0);
    assert_eq!(report.mean_nll, report.teacher_mean_nll);
    assert_eq!(report.perplexity, report.teacher_perplexity);
    // The support is 8 of 32 entries, so a real, sizeable tail is left out —
    // proving the zero KL above is not a vacuous "everything is in K" case.
    assert!(
        report.teacher_tail_mass > 0.01,
        "top-8 of 32 must leave real mass out, got {}",
        report.teacher_tail_mass
    );
}

/// The mutation guard for the test above: a scorer hardwired to return zero,
/// or one that ignores the student entirely and re-reads the cache as its own
/// answer, passes self-identity. Perturb the student and every metric must
/// move.
///
/// Mutation: at position 3 the LOWEST logit is lifted to just under the
/// winner (a large distribution change that leaves the top-1 alone), and at
/// position 5 a different id is pushed past the winner (a top-1 flip that
/// barely moves the distribution). Together they prove the KL and the
/// agreement count are independently live.
#[test]
fn scoring_a_perturbed_student_moves_every_metric() {
    let logits = fixture_logits();
    let targets = fixture_targets();
    let reference = capture_chunk(&logits, &targets, 8).unwrap();

    let teacher_argmax = reference.argmax.to_uint32().unwrap().to_vec();
    let mut values = logits.to_float32().unwrap().to_vec();
    let row = |pos: usize| pos * VOCAB as usize;

    let winner_at_3 = values[row(3) + teacher_argmax[3] as usize];
    let lowest_at_3 = (0..VOCAB as usize)
        .min_by(|a, b| values[row(3) + a].total_cmp(&values[row(3) + b]))
        .unwrap();
    values[row(3) + lowest_at_3] = winner_at_3 - 0.25;

    let winner_at_5 = teacher_argmax[5] as usize;
    let challenger_at_5 = (winner_at_5 + 1) % VOCAB as usize;
    values[row(5) + challenger_at_5] = values[row(5) + winner_at_5] + 1.0;
    let student = MxArray::from_float32(&values, &[POSITIONS, VOCAB]).unwrap();

    let totals = score_chunk(&student, &targets, &reference).unwrap();
    assert!(
        totals.kl_sum > 1e-3,
        "a perturbed student must diverge, got {}",
        totals.kl_sum
    );
    assert_eq!(
        totals.top1_matches,
        (POSITIONS - 1) as f64,
        "exactly the swapped position must disagree"
    );
    assert_ne!(totals.nll_sum, totals.teacher_nll_sum);
}

/// Sum only the top-K terms, exactly as this file did before the tail bucket
/// existed. The reference for the anti-vacuity half of the test below.
fn head_only_kl(teacher: &MxArray, student: &MxArray, indices: &MxArray) -> f64 {
    let t = teacher.to_float32().unwrap().to_vec();
    let st = student.to_float32().unwrap().to_vec();
    let idx = indices.to_uint32().unwrap().to_vec();
    let vocab = VOCAB as usize;
    let k = idx.len() / POSITIONS as usize;
    let lse = |v: &[f32], row: usize| -> f64 {
        let m = v[row..row + vocab]
            .iter()
            .copied()
            .fold(f32::NEG_INFINITY, f32::max) as f64;
        m + v[row..row + vocab]
            .iter()
            .map(|x| ((*x as f64) - m).exp())
            .sum::<f64>()
            .ln()
    };
    let mut sum = 0.0f64;
    for pos in 0..POSITIONS as usize {
        let row = pos * vocab;
        let (tl, sl) = (lse(&t, row), lse(&st, row));
        for j in 0..k {
            let v = idx[pos * k + j] as usize;
            let lp = t[row + v] as f64 - tl;
            let lq = st[row + v] as f64 - sl;
            sum += lp.exp() * (lp - lq);
        }
    }
    sum
}

/// A student SHARPER than its teacher holds more mass on the teacher's own
/// top-K than the teacher does. The head terms then sum BELOW zero — they
/// are bounded below by `P·log(P/Q)`, which is negative exactly when
/// `Q > P` — and a candidate would score better than the teacher's own zero.
/// The aggregated tail bucket is what makes the reported number a real KL
/// over a (K+1)-way partition, and so non-negative.
#[test]
fn a_sharper_student_cannot_score_below_zero() {
    // Small on purpose: 4 of 32 in the support leaves the tail real mass.
    const TOP_K: i64 = 4;
    let logits = fixture_logits();
    let targets = fixture_targets();
    let reference = capture_chunk(&logits, &targets, TOP_K).unwrap();

    // Same ordering, lower temperature.
    let sharper: Vec<f32> = logits
        .to_float32()
        .unwrap()
        .to_vec()
        .iter()
        .map(|v| v / 0.9)
        .collect();
    let student = MxArray::from_float32(&sharper, &[POSITIONS, VOCAB]).unwrap();

    // Anti-vacuity: this fixture must actually exercise the defect, or the
    // assertion below would hold for a scorer that never had the bug.
    let head = head_only_kl(&logits, &student, &reference.indices);
    assert!(
        head < 0.0,
        "fixture proves nothing unless the head-only sum is negative, got {head}"
    );

    let totals = score_chunk(&student, &targets, &reference).unwrap();
    assert!(
        totals.kl_sum >= 0.0,
        "a KL cannot be negative, got {} (head-only would be {head})",
        totals.kl_sum
    );
}

/// Cross-check the fifteen lines of reductions above against the in-tree
/// loss implementations. At full support the partial KL IS the KL, so
/// a reference KL over both log-softmaxes must agree; and the NLL is
/// cross-entropy with class-index targets. Catches an argument-order flip in
/// the KL or an NLL that dropped the logsumexp normaliser.
#[test]
fn reductions_agree_with_the_in_tree_losses() {
    let teacher = fixture_logits();
    let targets = fixture_targets();
    let mut values = teacher.to_float32().unwrap().to_vec();
    for (i, v) in values.iter_mut().enumerate() {
        *v += ((i % 5) as f32) * 0.17;
    }
    let student = MxArray::from_float32(&values, &[POSITIONS, VOCAB]).unwrap();

    // Full support: the top-K restriction is the identity here.
    let reference = capture_chunk(&teacher, &targets, VOCAB).unwrap();
    let totals = score_chunk(&student, &targets, &reference).unwrap();
    let report = totals
        .into_report(
            1,
            VOCAB as u32,
            "oracle".to_string(),
            false,
            KvFormat::Bf16,
            [0, 0],
            Vec::new(),
        )
        .unwrap();

    let oracle_kl = read_row(&kl_divergence(
        &teacher.log_softmax(-1).unwrap(),
        &student.log_softmax(-1).unwrap(),
    ))[0] as f64;
    let oracle_nll =
        read_row(&Losses::cross_entropy(&student, &targets, None, None, None).unwrap())[0] as f64;

    assert!(
        (report.mean_kl_topk - oracle_kl).abs() < 1e-6,
        "KL {} vs reference KL {oracle_kl}",
        report.mean_kl_topk
    );
    assert!(
        (report.mean_nll - oracle_nll).abs() < 1e-6,
        "NLL {} vs Losses::cross_entropy {oracle_nll}",
        report.mean_nll
    );
    assert!(
        report.teacher_tail_mass.abs() < 1e-6,
        "full support must leave no tail, got {}",
        report.teacher_tail_mass
    );
}

/// Position chunking must not change the answer: rows have unequal length
/// after truncation, so anything that divides per chunk instead of summing
/// would reweight them.
#[test]
fn chunked_positions_sum_to_the_whole_span() {
    let logits = fixture_logits();
    let targets = fixture_targets();
    let reference = capture_chunk(&logits, &targets, 8).unwrap();
    let whole = score_chunk(&logits, &targets, &reference).unwrap();

    let mut chunked = ScoreTotals::default();
    for (start, end) in [(0i64, 3i64), (3, 5), (5, POSITIONS)] {
        chunked.add(
            &score_chunk(
                &logits.slice_axis(0, start, end).unwrap(),
                &targets.slice_axis(0, start, end).unwrap(),
                &reference.slice(start, end).unwrap(),
            )
            .unwrap(),
        );
    }
    assert_eq!(chunked.positions, whole.positions);
    assert!((chunked.nll_sum - whole.nll_sum).abs() < 1e-4);
    assert_eq!(chunked.top1_matches, whole.top1_matches);

    // The same split, reassembled, must reproduce the reference span.
    let rejoined = TeacherLogits::concat(&[
        reference.slice(0, 3).unwrap(),
        reference.slice(3, 5).unwrap(),
        reference.slice(5, POSITIONS).unwrap(),
    ])
    .unwrap();
    assert_eq!(rejoined.positions().unwrap(), POSITIONS);
    assert_eq!(
        read_row(&rejoined.lse),
        read_row(&reference.lse),
        "concatenated chunks must reproduce the whole span"
    );
}
