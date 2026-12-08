//! Teacher-forced quality metrics — the pure-numeric half of `mlx eval`.
//!
//! Nothing here loads a model or a tokenizer: every function takes logits that
//! are already in hand and returns either a reference row to cache or a bundle
//! of running sums. That is what makes the self-identity property
//! ([`score_chunk`] of a chunk against its own [`capture_chunk`] output) an
//! EXACT assertion in the unit tests rather than a tolerance.
//!
//! The metrics, per scored position `i` with target id `t`:
//!
//! ```text
//! nll_i   = logsumexp(student_i) - student_i[t]        exact, full vocab
//! top1_i  = argmax(student_i) == teacher argmax_i      exact, full vocab
//! kl_i    = SUM_{v in S} p_v * (log p_v - log q_v)     restricted to S
//! tail_i  = 1 - SUM_{v in S} p_v
//! ```
//!
//! where `S` is the teacher's cached top-`K` support, `p_v` uses the teacher's
//! TRUE full-vocab normaliser (the cached `lse`) and `q_v` the student's own
//! live one. Restricting the SUPPORT but keeping both normalisers exact is what
//! separates this from mlx-lm's DWQ loss, which renormalises both sides over
//! `K` and so cannot report how much probability mass it ignored.
//! `teacher_tail_mass` is that ignored mass, reported alongside the KL so a
//! reader can tell a trustworthy top-`K` KL from a meaningless one.

use napi::bindgen_prelude::*;
use napi_derive::napi;

use crate::array::{DType, MxArray};

/// The teacher's cached next-token distribution over a span of scored
/// positions. `P` is the span length, `K` the retained support width.
pub struct TeacherLogits {
    /// `[P, K]` f32 — raw (unnormalised) teacher logits at [`Self::indices`].
    pub logits: MxArray,
    /// `[P, K]` u32 — vocabulary ids of the retained support.
    pub indices: MxArray,
    /// `[P]` f32 — the teacher's FULL-vocab logsumexp. Cached because it cannot
    /// be recovered from the top-`K` slice, and without it the KL would have to
    /// renormalise over `K`.
    pub lse: MxArray,
    /// `[P]` f32 — teacher `log p(target)`, exact over the full vocab.
    pub target_logprob: MxArray,
    /// `[P]` u32 — the teacher's top-1 id, exact over the full vocab.
    pub argmax: MxArray,
}

/// One cached sequence: the exact token ids that were scored, plus the
/// teacher's distribution at every position that has a target.
///
/// `tokens` has `T` ids; the forward consumes `tokens[..T-1]` and the targets
/// are `tokens[1..]`, so [`TeacherLogits`] spans `P = T - 1` positions.
pub struct TeacherRow {
    pub tokens: Vec<u32>,
    pub logits: TeacherLogits,
}

impl TeacherLogits {
    /// Number of scored positions (`P`).
    pub fn positions(&self) -> Result<i64> {
        self.lse.shape_at(0)
    }

    /// Support width (`K`).
    pub fn support(&self) -> Result<i64> {
        self.logits.shape_at(1)
    }

    /// Materialize every array. Callers that clear the MLX cache between
    /// position chunks MUST call this first — the arrays are lazy handles onto
    /// graph nodes a `clear_cache` would free.
    pub fn eval(&self) -> Result<()> {
        MxArray::eval_arrays(&[
            &self.logits,
            &self.indices,
            &self.lse,
            &self.target_logprob,
            &self.argmax,
        ])
    }

    /// Positions `[start, end)` of this span.
    pub fn slice(&self, start: i64, end: i64) -> Result<Self> {
        Ok(Self {
            logits: self.logits.slice_axis(0, start, end)?,
            indices: self.indices.slice_axis(0, start, end)?,
            lse: self.lse.slice_axis(0, start, end)?,
            target_logprob: self.target_logprob.slice_axis(0, start, end)?,
            argmax: self.argmax.slice_axis(0, start, end)?,
        })
    }

    /// Join consecutive position chunks back into one span.
    pub fn concat(chunks: &[Self]) -> Result<Self> {
        if chunks.is_empty() {
            return Err(Error::from_reason(
                "TeacherLogits::concat: no position chunks",
            ));
        }
        let join = |pick: fn(&Self) -> &MxArray| -> Result<MxArray> {
            MxArray::concatenate_many(chunks.iter().map(pick).collect(), Some(0))
        };
        Ok(Self {
            logits: join(|c| &c.logits)?,
            indices: join(|c| &c.indices)?,
            lse: join(|c| &c.lse)?,
            target_logprob: join(|c| &c.target_logprob)?,
            argmax: join(|c| &c.argmax)?,
        })
    }
}

/// Reduce one chunk of teacher logits to the cacheable reference.
///
/// `logits` is `[C, V]` f32, `targets` `[C]` u32. `top_k` is clamped to `V`, so
/// a vocabulary smaller than the requested support degrades to full-vocab
/// (exact) KL rather than erroring.
pub fn capture_chunk(logits: &MxArray, targets: &MxArray, top_k: i64) -> Result<TeacherLogits> {
    let vocab = logits.shape_at(1)?;
    let k = top_k.clamp(1, vocab);

    let lse = logits.logsumexp(Some(&[1]), Some(false))?;
    // `argpartition(V - k)` puts the k largest entries last, in no particular
    // order — order does not matter, the KL is a sum over the support.
    let order = logits.argpartition((vocab - k) as i32, Some(1))?;
    // A slice shares the `[P, V]` order's buffer; a row of captured chunks
    // would hold `positions x vocab` ids alive until its concat.
    let indices = order.slice_axis(1, vocab - k, vocab)?.deep_copy()?;

    let target_column = targets.expand_dims(1)?;
    let target_logit = logits
        .take_along_axis(&target_column, 1)?
        .squeeze(Some(&[1]))?;

    Ok(TeacherLogits {
        logits: logits.take_along_axis(&indices, 1)?,
        indices,
        target_logprob: target_logit.sub(&lse)?,
        lse,
        argmax: logits.argmax(1, Some(false))?,
    })
}

/// Running metric sums over an arbitrary set of scored positions.
///
/// Sums, never means: rows have unequal length after truncation, so a
/// mean-of-means would silently reweight the short ones. Every mean is taken
/// exactly once, in [`Self::into_report`].
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct ScoreTotals {
    pub positions: u64,
    pub nll_sum: f64,
    pub teacher_nll_sum: f64,
    pub kl_sum: f64,
    pub tail_mass_sum: f64,
    pub top1_matches: f64,
}

impl ScoreTotals {
    pub fn add(&mut self, other: &Self) {
        self.positions += other.positions;
        self.nll_sum += other.nll_sum;
        self.teacher_nll_sum += other.teacher_nll_sum;
        self.kl_sum += other.kl_sum;
        self.tail_mass_sum += other.tail_mass_sum;
        self.top1_matches += other.top1_matches;
    }

    /// The bucket's means; a bucket no row reaches reports zero positions and
    /// NaN means.
    pub fn into_depth_bucket(self, from: u32, to: Option<u32>) -> EvalDepthBucket {
        let n = self.positions as f64;
        let mean = |sum: f64| if n > 0.0 { sum / n } else { f64::NAN };
        EvalDepthBucket {
            from,
            to,
            positions: self.positions as u32,
            mean_nll: mean(self.nll_sum),
            teacher_mean_nll: mean(self.teacher_nll_sum),
            mean_kl_topk: mean(self.kl_sum),
            top1_agreement: mean(self.top1_matches),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn into_report(
        self,
        rows: u32,
        top_k: u32,
        teacher_path: String,
        teacher_quantized: bool,
        kv_format: crate::transformer::KvFormat,
        attention_query_launches: [u64; 2],
        depth: Vec<EvalDepthBucket>,
    ) -> Result<EvalReport> {
        if self.positions == 0 {
            return Err(Error::from_reason(
                "eval scored 0 positions — the teacher cache is empty",
            ));
        }
        let n = self.positions as f64;
        let mean_nll = self.nll_sum / n;
        let teacher_mean_nll = self.teacher_nll_sum / n;
        Ok(EvalReport {
            depth,
            rows,
            positions: self.positions as u32,
            top_k,
            teacher_path,
            teacher_quantized,
            mean_nll,
            perplexity: mean_nll.exp(),
            teacher_mean_nll,
            teacher_perplexity: teacher_mean_nll.exp(),
            mean_kl_topk: self.kl_sum / n,
            teacher_tail_mass: self.tail_mass_sum / n,
            top1_agreement: self.top1_matches / n,
            kv_format: kv_format.as_str().to_string(),
            bf16_query_launches: attention_query_launches[0] as f64,
            int8_query_launches: attention_query_launches[1] as f64,
        })
    }
}

/// Score one chunk of student logits against the teacher's reference for the
/// same positions.
///
/// `student` is `[C, V]` f32, `targets` `[C]` u32, `reference` spans exactly
/// those `C` positions. Exactly ONE host readback per chunk: the five sums are
/// packed into a single `[5]` array first.
pub fn score_chunk(
    student: &MxArray,
    targets: &MxArray,
    reference: &TeacherLogits,
) -> Result<ScoreTotals> {
    let positions = student.shape_at(0)?;
    if positions != reference.positions()? {
        return Err(Error::from_reason(format!(
            "score_chunk: {positions} student positions vs {} teacher positions",
            reference.positions()?
        )));
    }

    let student_lse = student.logsumexp(Some(&[1]), Some(false))?;
    let target_column = targets.expand_dims(1)?;
    let student_target = student
        .take_along_axis(&target_column, 1)?
        .squeeze(Some(&[1]))?;
    let nll = student_lse.sub(&student_target)?;
    let teacher_nll = reference.target_logprob.negative()?;

    // Both sides keep their OWN true full-vocab normaliser; only the support is
    // shared. `p` therefore sums to <= 1 and the shortfall is the tail mass.
    let teacher_logprob = reference.logits.sub(&reference.lse.expand_dims(1)?)?;
    let student_logprob = student
        .take_along_axis(&reference.indices, 1)?
        .sub(&student_lse.expand_dims(1)?)?;
    let p = teacher_logprob.exp()?;
    let q = student_logprob.exp()?;
    let head = p
        .mul(&teacher_logprob.sub(&student_logprob)?)?
        .sum(Some(&[1]), Some(false))?;
    let tail_mass = p
        .sum(Some(&[1]), Some(false))?
        .sub_scalar(1.0)?
        .negative()?;
    let student_tail = q
        .sum(Some(&[1]), Some(false))?
        .sub_scalar(1.0)?
        .negative()?;
    // The head terms alone are NOT a divergence: both sides carry their own
    // full-vocab normaliser, so a student holding more mass on the teacher's
    // top-K than the teacher does makes the sum negative — by the log-sum
    // inequality the head is bounded below by `P·log(P/Q)`, which is < 0 exactly
    // when Q > P. Folding everything outside the support into one bucket makes
    // this a real KL over a (K+1)-way partition, and therefore non-negative.
    // The floor keeps `log` finite; a bucket under it contributes nothing a
    // finite-precision score could resolve anyway.
    const TAIL_FLOOR: f64 = 1e-12;
    let tail_term = tail_mass.mul(
        &tail_mass
            .clip(Some(TAIL_FLOOR), None)?
            .log()?
            .sub(&student_tail.clip(Some(TAIL_FLOOR), None)?.log()?)?,
    )?;
    let kl = head.add(&tail_term)?;

    let top1 = student
        .argmax(1, Some(false))?
        .equal(&reference.argmax)?
        .astype(DType::Float32)?;

    let total = |x: &MxArray| x.sum(Some(&[0]), Some(true));
    let packed = MxArray::concatenate_many(
        vec![
            &total(&nll)?,
            &total(&teacher_nll)?,
            &total(&kl)?,
            &total(&tail_mass)?,
            &total(&top1)?,
        ],
        Some(0),
    )?;
    packed.eval();
    let sums = packed.to_float32()?;

    Ok(ScoreTotals {
        positions: positions as u64,
        nll_sum: sums[0] as f64,
        teacher_nll_sum: sums[1] as f64,
        kl_sum: sums[2] as f64,
        tail_mass_sum: sums[3] as f64,
        top1_matches: sums[4] as f64,
    })
}

/// Teacher-forced quality of one checkpoint against a cached reference.
///
/// `mean_nll`, `perplexity` and `top1_agreement` are EXACT full-vocab numbers.
/// `mean_kl_topk` is exact only over the teacher's cached support — read it
/// together with `teacher_tail_mass`, which is the probability mass that support
/// leaves out.
#[napi(object)]
pub struct EvalReport {
    pub rows: u32,
    pub positions: u32,
    pub top_k: u32,
    /// Teacher the cache was captured from, carried through from its metadata.
    pub teacher_path: String,
    /// That teacher was itself quantized, so every number below measures
    /// divergence from it rather than from the bf16 model.
    pub teacher_quantized: bool,
    pub mean_nll: f64,
    pub perplexity: f64,
    pub teacher_mean_nll: f64,
    pub teacher_perplexity: f64,
    pub mean_kl_topk: f64,
    pub teacher_tail_mass: f64,
    pub top1_agreement: f64,
    /// Format of the candidate's K/V cache during the scored prefill.
    #[napi(ts_type = "'int8' | 'bf16'")]
    pub kv_format: String,
    /// Paged attention launches of the scored prefill with bf16 queries.
    pub bf16_query_launches: f64,
    /// Paged attention launches of the scored prefill with int8 queries
    /// (`activations` auto over an int8 pool).
    pub int8_query_launches: f64,
    /// The same metrics by the scored position's depth, one bucket per
    /// `[from, to)` of the requested edges. Position `p` is the row at KV
    /// position `p`, whose query attends to `p + 1` keys.
    pub depth: Vec<EvalDepthBucket>,
}

/// [`EvalReport`]'s metrics over the positions in `[from, to)`; `to` absent =
/// no upper edge.
#[napi(object)]
#[derive(Debug, Clone, PartialEq)]
pub struct EvalDepthBucket {
    pub from: u32,
    pub to: Option<u32>,
    pub positions: u32,
    pub mean_nll: f64,
    pub teacher_mean_nll: f64,
    pub mean_kl_topk: f64,
    pub top1_agreement: f64,
}
