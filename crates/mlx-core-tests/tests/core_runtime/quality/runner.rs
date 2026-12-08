use napi::bindgen_prelude::*;

use mlx_core::array::MxArray;
use mlx_core::quality::cache::{
    EvalCacheMeta, EvalIdentity, new_generation, read_meta, read_row, write_meta,
};
use mlx_core::quality::runner::{EvalBackend, run};
use mlx_core::quality::scoring::{EvalReport, ScoreTotals, score_chunk};
use mlx_core::quality::{EvalOutcome, EvalRequest};
use mlx_core::transformer::KvFormat;

/// A backend with no model behind it: the hidden IS the logit block, so the
/// head is the identity and every number the driver reports is exactly the
/// fixture's own. What this exercises is everything the model families do
/// NOT own — the capture/score loops, the safetensors round trip, the
/// position chunking and the vocabulary guard.
struct FixtureBackend {
    vocab: i64,
    rows: Vec<Vec<u32>>,
    /// Rewrite this cache's `meta.json` on the FIRST forward of a score
    /// run, standing in for a second `mlx eval` process that starts a
    /// capture while this one is walking the rows. `eval_guard` is
    /// process-local, so nothing else would serialize them.
    replace_meta_mid_scan: Option<(std::path::PathBuf, String)>,
    kv_format: KvFormat,
}

const FIXTURE_VOCAB: i64 = 24;

impl FixtureBackend {
    fn new() -> Self {
        Self {
            vocab: FIXTURE_VOCAB,
            rows: vec![vec![3, 9, 14, 2, 20, 7, 11], vec![5, 1, 18, 6]],
            replace_meta_mid_scan: None,
            kv_format: KvFormat::Bf16,
        }
    }
}

impl EvalBackend for FixtureBackend {
    fn vocab_size(&self) -> i32 {
        self.vocab as i32
    }

    fn tokenize_raw(&self, text: &str) -> Result<Vec<u32>> {
        let index: usize = text.parse().unwrap();
        Ok(self.rows[index].clone())
    }

    fn teacher_forced_hidden(&mut self, tokens: &[u32]) -> Result<MxArray> {
        if let Some((dir, teacher)) = self.replace_meta_mid_scan.take() {
            let mut meta = read_meta(&dir)?;
            meta.teacher_path = teacher;
            // A real capture stamps a fresh generation; that is the only
            // field this stand-in is guaranteed to move.
            meta.generation = new_generation();
            write_meta(&dir, &meta)?;
        }
        let positions = tokens.len() - 1;
        let mut values = Vec::with_capacity(positions * self.vocab as usize);
        for (pos, &id) in tokens[..positions].iter().enumerate() {
            for v in 0..self.vocab {
                let x = ((pos as i64) * 5 + (id as i64) * 3 + v * 7) % 19;
                values.push((x as f32) * 0.27 - 2.5);
            }
        }
        MxArray::from_float32(&values, &[1, positions as i64, self.vocab])
    }

    fn project_head(&self, hidden: &MxArray) -> Result<MxArray> {
        Ok(hidden.clone())
    }

    fn kv_format(&self) -> KvFormat {
        self.kv_format
    }
}

fn scratch(tag: &str) -> std::path::PathBuf {
    std::env::temp_dir().join(format!(
        "mlx_eval_runner_{tag}_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ))
}

/// The CALL SITE, not just the helper. A capture that fails must leave no
/// readable cache: rows keep fixed names and are overwritten in place, so a
/// `meta.json` surviving from an earlier teacher would let `score` read that
/// teacher's late rows beside this one's early rows, under that teacher's
/// identity and row count, and report a number that looks valid.
#[test]
fn a_failed_capture_leaves_no_readable_cache() {
    let dir = scratch("failed_capture");
    std::fs::create_dir_all(&dir).unwrap();
    write_meta(
        &dir,
        &EvalCacheMeta {
            teacher_path: "/models/teacher-a".to_string(),
            identity: EvalIdentity::fixture("a"),
            generation: new_generation(),
            teacher_quantized: false,
            vocab_size: FIXTURE_VOCAB as i32,
            seq_len: 8,
            top_k: 4,
            rows: 99,
            positions: 600,
        },
    )
    .unwrap();
    read_meta(&dir).expect("the stale cache must be readable to begin with");

    // One token per text, so no row is scorable and the capture fails after
    // `create_dir_all` but before `write_meta`.
    let mut backend = FixtureBackend {
        vocab: FIXTURE_VOCAB,
        replace_meta_mid_scan: None,
        kv_format: KvFormat::Bf16,
        rows: vec![vec![4]],
    };
    let outcome = run(
        &mut backend,
        EvalRequest::Capture {
            teacher_path: "/models/teacher-b".to_string(),
            identity: EvalIdentity::fixture("a"),
            teacher_quantized: false,
            texts: vec!["0".to_string()],
            seq_len: 8,
            top_k: 4,
            logit_chunk: 8,
            cache_dir: dir.clone(),
        },
    );
    let Err(err) = outcome else {
        panic!("a capture with no scorable row must fail");
    };
    assert!(
        err.reason.contains("0 rows"),
        "unexpected failure: {}",
        err.reason
    );

    assert!(
        read_meta(&dir).is_err(),
        "teacher A's meta must not survive teacher B's failed capture"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

/// A `seq_len` under the teacher-forcing floor is raised, and the cache
/// records what the rows actually hold rather than what was asked for.
///
/// Without this the meta would claim `seq_len: 1` beside rows of 2 tokens,
/// and the provenance a later A/B reads back would be wrong.
#[test]
fn a_seq_len_below_the_floor_is_recorded_as_the_floor() {
    let dir = std::env::temp_dir().join(format!("mlx-eval-floor-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let mut backend = FixtureBackend {
        vocab: FIXTURE_VOCAB,
        replace_meta_mid_scan: None,
        kv_format: KvFormat::Bf16,
        rows: vec![vec![4, 5, 6, 7]],
    };

    run(
        &mut backend,
        EvalRequest::Capture {
            teacher_path: "fixture".to_string(),
            identity: EvalIdentity::fixture("a"),
            teacher_quantized: false,
            texts: vec!["0".to_string()],
            seq_len: 1,
            top_k: 6,
            logit_chunk: 8,
            cache_dir: dir.clone(),
        },
    )
    .unwrap();

    let meta = read_meta(&dir).unwrap();
    assert_eq!(
        meta.seq_len, 2,
        "a 1-token request must be recorded as the 2-token floor it ran at"
    );
    assert_eq!(meta.positions, 1, "2 tokens score exactly one position");

    let _ = std::fs::remove_dir_all(&dir);
}

/// A candidate whose tokenizer differs from the teacher's is refused, even
/// at the same vocabulary width.
///
/// Width is not identity. Score reads its ids FROM the cache and indexes
/// the candidate's logits with the teacher's cached vocabulary indices, so
/// a different id-to-token map yields a finite, plausible, entirely wrong
/// report rather than an error.
#[test]
fn a_candidate_with_another_tokenizer_is_refused_at_equal_vocab_width() {
    let dir = std::env::temp_dir().join(format!("mlx-eval-tok-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let mut backend = FixtureBackend {
        vocab: FIXTURE_VOCAB,
        replace_meta_mid_scan: None,
        kv_format: KvFormat::Bf16,
        rows: vec![vec![4, 5, 6, 7]],
    };

    run(
        &mut backend,
        EvalRequest::Capture {
            teacher_path: "fixture".to_string(),
            identity: EvalIdentity::fixture("a"),
            teacher_quantized: false,
            texts: vec!["0".to_string()],
            seq_len: 512,
            top_k: 6,
            logit_chunk: 8,
            cache_dir: dir.clone(),
        },
    )
    .unwrap();

    // Same vocabulary width, different tokenizer.
    let outcome = run(
        &mut backend,
        EvalRequest::Score {
            cache_dir: dir.clone(),
            identity: EvalIdentity::fixture("b"),
            logit_chunk: 8,
            depth_edges: Vec::new(),
        },
    );
    let Err(err) = outcome else {
        panic!("a different tokenizer must be refused");
    };
    assert!(
        err.reason.contains("different tokenizer"),
        "message must name the cause: {}",
        err.reason
    );

    // The matching candidate still scores.
    run(
        &mut backend,
        EvalRequest::Score {
            cache_dir: dir.clone(),
            identity: EvalIdentity::fixture("a"),
            logit_chunk: 8,
            depth_edges: Vec::new(),
        },
    )
    .expect("the teacher's own identity must still score");

    let _ = std::fs::remove_dir_all(&dir);
}

/// A capture that lands while a score is walking the rows is refused, not
/// reported.
///
/// `eval_guard` is process-local, so a second `mlx eval` process can
/// overwrite rows under fixed names mid-scan. The score re-reads the meta
/// after the loop; here the replacement is simulated by capturing a
/// different teacher into the same directory.
#[test]
fn a_cache_replaced_mid_score_is_refused() {
    let dir = std::env::temp_dir().join(format!("mlx-eval-race-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let mut backend = FixtureBackend {
        vocab: FIXTURE_VOCAB,
        replace_meta_mid_scan: None,
        kv_format: KvFormat::Bf16,
        rows: vec![vec![4, 5, 6, 7], vec![1, 2, 3, 4]],
    };

    run(
        &mut backend,
        EvalRequest::Capture {
            teacher_path: "/models/teacher-a".to_string(),
            identity: EvalIdentity::fixture("a"),
            teacher_quantized: false,
            texts: vec!["0".to_string(), "1".to_string()],
            seq_len: 512,
            top_k: 6,
            logit_chunk: 8,
            cache_dir: dir.clone(),
        },
    )
    .unwrap();

    // Arm the stand-in: the meta is rewritten during the FIRST forward of
    // the score below, i.e. after `run` has already read it and before the
    // row loop ends. Only the post-loop re-read can catch that.
    //
    // The replacement keeps the SAME teacher path, so every field the old
    // shape comparison looked at is identical and only the generation
    // moves — the case the field comparison missed.
    backend.replace_meta_mid_scan = Some((dir.clone(), "/models/teacher-a".to_string()));

    let outcome = run(
        &mut backend,
        EvalRequest::Score {
            cache_dir: dir.clone(),
            identity: EvalIdentity::fixture("a"),
            logit_chunk: 8,
            depth_edges: Vec::new(),
        },
    );
    let Err(err) = outcome else {
        panic!("a cache replaced mid-score must be refused");
    };
    assert!(
        err.reason.contains("replaced while it was being scored"),
        "message must name the cause: {}",
        err.reason
    );

    let _ = std::fs::remove_dir_all(&dir);
}

/// A `top_k` wider than the vocabulary is clamped by `capture_chunk`, and
/// the cache must record the width the rows actually carry.
///
/// Otherwise a report labels its KL support `K=4096` while each position
/// holds 24 entries, and the support width — the one number that says how
/// far a top-K KL can be trusted — is wrong.
#[test]
fn an_oversized_top_k_is_recorded_at_the_width_the_rows_hold() {
    let dir = std::env::temp_dir().join(format!("mlx-eval-topk-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let mut backend = FixtureBackend {
        vocab: FIXTURE_VOCAB,
        replace_meta_mid_scan: None,
        kv_format: KvFormat::Bf16,
        rows: vec![vec![4, 5, 6, 7]],
    };

    run(
        &mut backend,
        EvalRequest::Capture {
            teacher_path: "fixture".to_string(),
            identity: EvalIdentity::fixture("a"),
            teacher_quantized: false,
            texts: vec!["0".to_string()],
            seq_len: 512,
            top_k: 4096,
            logit_chunk: 8,
            cache_dir: dir.clone(),
        },
    )
    .unwrap();

    let meta = read_meta(&dir).unwrap();
    assert_eq!(
        meta.top_k, FIXTURE_VOCAB as u32,
        "a request wider than the vocabulary must be recorded at the clamped width"
    );

    let outcome = run(
        &mut backend,
        EvalRequest::Score {
            cache_dir: dir.clone(),
            identity: EvalIdentity::fixture("a"),
            logit_chunk: 8,
            depth_edges: Vec::new(),
        },
    )
    .unwrap();
    let EvalOutcome::Scored(report) = outcome else {
        panic!("score returned a capture outcome");
    };
    assert_eq!(
        report.top_k, FIXTURE_VOCAB as u32,
        "the report must label the support at its real width"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

/// A quantized teacher is captured, not refused — and the fact rides the
/// cache into every report scored against it.
#[test]
fn a_quantized_teacher_is_recorded_not_refused() {
    let dir = std::env::temp_dir().join(format!("mlx-eval-quant-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let mut backend = FixtureBackend {
        vocab: FIXTURE_VOCAB,
        replace_meta_mid_scan: None,
        kv_format: KvFormat::Bf16,
        rows: vec![vec![4, 5, 6, 7], vec![1, 2, 3, 4]],
    };

    run(
        &mut backend,
        EvalRequest::Capture {
            teacher_path: "fixture".to_string(),
            identity: EvalIdentity::fixture("a"),
            teacher_quantized: true,
            texts: vec!["0".to_string(), "1".to_string()],
            seq_len: 512,
            top_k: 6,
            logit_chunk: 8,
            cache_dir: dir.clone(),
        },
    )
    .unwrap();

    assert!(
        read_meta(&dir).unwrap().teacher_quantized,
        "the capture must not silently drop the teacher's quantization state"
    );

    let outcome = run(
        &mut backend,
        EvalRequest::Score {
            cache_dir: dir.clone(),
            identity: EvalIdentity::fixture("a"),
            logit_chunk: 8,
            depth_edges: Vec::new(),
        },
    )
    .unwrap();
    let EvalOutcome::Scored(report) = outcome else {
        panic!("score returned a capture outcome");
    };
    assert!(
        report.teacher_quantized,
        "a report anchored on a quantized teacher must say so"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

fn capture(backend: &mut FixtureBackend, dir: &std::path::Path, logit_chunk: u32) -> u32 {
    match run(
        backend,
        EvalRequest::Capture {
            teacher_path: "fixture".to_string(),
            identity: EvalIdentity::fixture("a"),
            teacher_quantized: false,
            texts: vec!["0".to_string(), "1".to_string()],
            seq_len: 512,
            top_k: 6,
            logit_chunk,
            cache_dir: dir.to_path_buf(),
        },
    )
    .unwrap()
    {
        EvalOutcome::Captured { rows, .. } => rows,
        EvalOutcome::Scored(_) => panic!("capture returned a report"),
    }
}

fn score(backend: &mut FixtureBackend, dir: &std::path::Path, logit_chunk: u32) -> EvalReport {
    match run(
        backend,
        EvalRequest::Score {
            cache_dir: dir.to_path_buf(),
            identity: EvalIdentity::fixture("a"),
            logit_chunk,
            depth_edges: Vec::new(),
        },
    )
    .unwrap()
    {
        EvalOutcome::Scored(report) => report,
        EvalOutcome::Captured { .. } => panic!("score returned a capture count"),
    }
}

/// The driver-level self-identity property: capture, go through disk, score
/// the SAME backend back, and every divergence must be exactly zero. The two
/// calls use different `logit_chunk` values so a chunk boundary that
/// reweighted or misaligned a position could not survive.
#[test]
fn a_backend_scored_against_its_own_capture_is_exactly_zero() {
    let dir = scratch("identity");
    let mut backend = FixtureBackend::new();
    assert_eq!(capture(&mut backend, &dir, 3), 2);

    let report = score(&mut backend, &dir, 4);
    assert_eq!(report.rows, 2);
    assert_eq!(report.positions, 9, "6 + 3 scored positions");
    assert_eq!(report.mean_kl_topk, 0.0, "self-KL must be exactly zero");
    assert_eq!(report.top1_agreement, 1.0);
    assert_eq!(report.mean_nll, report.teacher_mean_nll);
    assert_eq!(report.teacher_path, "fixture");
    // Top-6 of 24 leaves real mass out, so the zero KL above is not the
    // vacuous "everything is in K" case.
    assert!(
        report.teacher_tail_mass > 0.01,
        "top-6 of 24 must leave real mass out, got {}",
        report.teacher_tail_mass
    );

    std::fs::remove_dir_all(&dir).ok();
}

/// Each depth bucket holds exactly the positions in `[from, to)`, whatever
/// the head chunking. The expected sums come from scoring every position
/// on its own and bucketing it here; the fixture's NLL differs by position,
/// so a position in the wrong bucket moves a mean.
/// Mutation: `depth_pieces` ends a piece one past its edge (the edge
/// position stays in the bucket below) → red.
#[test]
fn depth_buckets_hold_the_positions_of_their_range() {
    let dir = scratch("depth");
    let mut backend = FixtureBackend::new();
    capture(&mut backend, &dir, 3);
    let edges = vec![2u32, 5];

    let mut expected = [ScoreTotals::default(); 3];
    for index in 0..2 {
        let row = read_row(&dir, index).unwrap();
        let hidden = backend.teacher_forced_hidden(&row.tokens).unwrap();
        let positions = row.tokens.len() - 1;
        for p in 0..positions {
            let logits = hidden
                .slice_axis(1, p as i64, p as i64 + 1)
                .unwrap()
                .reshape(&[1, FIXTURE_VOCAB])
                .unwrap();
            let target = MxArray::from_uint32(&row.tokens[p + 1..p + 2], &[1]).unwrap();
            let one = score_chunk(
                &logits,
                &target,
                &row.logits.slice(p as i64, p as i64 + 1).unwrap(),
            )
            .unwrap();
            let bucket = match p {
                0 | 1 => 0,
                2..=4 => 1,
                _ => 2,
            };
            expected[bucket].add(&one);
        }
    }

    for logit_chunk in [1, 4, 64] {
        let report = match run(
            &mut backend,
            EvalRequest::Score {
                cache_dir: dir.clone(),
                identity: EvalIdentity::fixture("a"),
                logit_chunk,
                depth_edges: edges.clone(),
            },
        )
        .unwrap()
        {
            EvalOutcome::Scored(report) => report,
            EvalOutcome::Captured { .. } => panic!("score returned a capture count"),
        };
        let ranges: Vec<(u32, Option<u32>)> = report.depth.iter().map(|b| (b.from, b.to)).collect();
        assert_eq!(ranges, vec![(0, Some(2)), (2, Some(5)), (5, None)]);
        let counts: Vec<u32> = report.depth.iter().map(|b| b.positions).collect();
        assert_eq!(counts, vec![4, 4, 1], "chunk {logit_chunk}");
        for (got, want) in report.depth.iter().zip(expected) {
            let want = want.into_depth_bucket(got.from, got.to);
            assert!(
                (got.mean_nll - want.mean_nll).abs() < 1e-5
                    && (got.teacher_mean_nll - want.teacher_mean_nll).abs() < 1e-5,
                "chunk {logit_chunk} bucket [{}, {:?}): got {} / {}, want {} / {}",
                got.from,
                got.to,
                got.mean_nll,
                got.teacher_mean_nll,
                want.mean_nll,
                want.teacher_mean_nll
            );
        }
        assert_eq!(report.positions, 9);
    }

    let refused = run(
        &mut backend,
        EvalRequest::Score {
            cache_dir: dir.clone(),
            identity: EvalIdentity::fixture("a"),
            logit_chunk: 4,
            depth_edges: vec![5, 5],
        },
    );
    assert!(
        refused.is_err(),
        "edges that do not increase must be refused"
    );

    std::fs::remove_dir_all(&dir).ok();
}

/// The report names the K/V format the candidate prefilled with.
/// Mutation: `into_report` writes `"bf16"` → red.
#[test]
fn score_report_names_the_backend_kv_format() {
    let dir = scratch("kv_format");
    let mut backend = FixtureBackend::new();
    capture(&mut backend, &dir, 3);
    backend.kv_format = KvFormat::Int8;
    assert_eq!(score(&mut backend, &dir, 3).kv_format, "int8");
    backend.kv_format = KvFormat::Bf16;
    assert_eq!(score(&mut backend, &dir, 3).kv_format, "bf16");
    std::fs::remove_dir_all(&dir).ok();
}

/// A candidate whose head is a different size answers a different question,
/// and the cached token ids cannot catch it.
#[test]
fn a_cache_from_another_vocabulary_is_refused() {
    let dir = scratch("vocab");
    let mut backend = FixtureBackend::new();
    capture(&mut backend, &dir, 3);

    backend.vocab += 1;
    let refused = run(
        &mut backend,
        EvalRequest::Score {
            cache_dir: dir.clone(),
            identity: EvalIdentity::fixture("a"),
            logit_chunk: 3,
            depth_edges: Vec::new(),
        },
    );
    let reason = match refused {
        Err(err) => err.reason,
        Ok(_) => panic!("a cache from another vocabulary must be refused"),
    };
    assert!(
        reason.contains("vocabulary"),
        "unexpected refusal: {reason}"
    );

    std::fs::remove_dir_all(&dir).ok();
}
