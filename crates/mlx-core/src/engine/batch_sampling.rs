//! Batch-level decode epilogues shared by continuously scheduled families.
//!
//! The model forward returns one `[batch, 1, vocab]` decode-logits array. For
//! the common deterministic server configuration, slicing that array and
//! constructing/evaluating one scalar sampler graph per request defeats part
//! of the fused batch. This module keeps the logits batched through argmax and
//! performs one device evaluation before reading the row tokens.

use napi::bindgen_prelude::*;

use crate::array::MxArray;
use crate::engine::params::ChatParams;
use crate::sampling::is_greedy_temperature;

/// A row sampler graph and the forward output it must materialize, including
/// when a forced token does not depend on the logits. No host read at creation.
pub struct PendingSample {
    pub token: MxArray,
    pub logits: MxArray,
}

/// Complete a heterogeneous wave at one device boundary. Samplers are built by
/// the caller in row order, so each categorical draw keeps its original key.
/// Building one differently shaped categorical would not preserve that contract.
pub fn evaluate_pending_samples(pending: Vec<Result<PendingSample>>) -> Vec<Result<u32>> {
    let roots: Vec<_> = pending
        .iter()
        .filter_map(|sample| sample.as_ref().ok())
        .flat_map(|sample| [&sample.token, &sample.logits])
        .collect();
    let evaluated = MxArray::eval_arrays_with_context(&roots, "scheduled_sampling");
    // MLX throws a failed GPU command's error once; a per-row retry would
    // sample what it wrote.
    let gpu_oom = evaluated
        .as_ref()
        .err()
        .filter(|error| crate::engine::governor::is_gpu_out_of_memory(&error.reason))
        .map(|error| error.reason.clone());
    pending
        .into_iter()
        .map(|sample| {
            let sample = sample?;
            if let Some(reason) = &gpu_oom {
                return Err(Error::from_reason(reason.clone()));
            }
            if evaluated.is_err() {
                // Retry materialization per row, never sampling. An independent
                // bad graph must not fail healthy peers or consume a new RNG key.
                MxArray::eval_arrays_with_context(
                    &[&sample.token, &sample.logits],
                    "scheduled_sampling_row",
                )?;
            }
            Ok(sample.token.item_at_int32(0)? as u32)
        })
        .collect()
}

/// Whether a row can use the vectorized greedy epilogue without changing its
/// sampling semantics. Forced reasoning tokens are a per-turn state decision
/// and must be checked separately by the caller.
pub fn can_batch_greedy(params: &ChatParams) -> bool {
    params.repetition_penalty == 1.0
        && params.presence_penalty == 0.0
        && params.frequency_penalty == 0.0
        && params
            .sampling_config
            .is_some_and(|config| is_greedy_temperature(config.temperature.unwrap_or(1.0)))
}

/// Whether every row in one scheduled wave can share the greedy epilogue.
///
/// Whether a row is ending thinking is kept beside the row parameters because
/// it is mutable turn state rather than a sampling parameter. Requiring a non-empty
/// iterator prevents an empty `.all()` from accidentally engaging the gate.
pub fn can_batch_greedy_wave<'a>(rows: impl IntoIterator<Item = (&'a ChatParams, bool)>) -> bool {
    let mut rows = rows.into_iter().peekable();
    rows.peek().is_some()
        && rows.all(|(params, ending_thinking)| can_batch_greedy(params) && !ending_thinking)
}

/// Select one greedy token per row from production-shaped
/// `[batch, 1, vocab]` logits with one MLX graph evaluation, in row order.
///
/// `Ok(None)`: the logits do not fit the batched epilogue (a shape or graph
/// regression), and the caller samples each row instead. A failed eval or
/// read fails the wave: MLX throws a failed GPU command's error once, so a
/// per-row retry would sample what that command wrote.
pub fn batch_greedy_tokens_or_fallback(logits: &MxArray) -> Result<Option<Vec<u32>>> {
    let (tokens, batch) = match batch_greedy_argmax(logits) {
        Ok(argmax) => argmax,
        Err(error) => {
            tracing::warn!(
                target: "mlx_core::scheduler",
                "batched greedy epilogue failed; falling back to scalar sampling: {}",
                error.reason
            );
            return Ok(None);
        }
    };
    MxArray::eval_arrays_with_context(&[&tokens], "scheduled_greedy_sampling")?;
    (0..batch)
        .map(|row| tokens.item_at_int32(row).map(|token| token as u32))
        .collect::<Result<Vec<_>>>()
        .map(Some)
}

fn batch_greedy_argmax(logits: &MxArray) -> Result<(MxArray, usize)> {
    let ndim = logits.ndim()?;
    if ndim != 3 || logits.shape_at(1)? != 1 {
        return Err(Error::from_reason(format!(
            "batch_greedy_tokens expects [batch, 1, vocab] logits, got {} dimensions with axis 1 = {}",
            ndim,
            if ndim > 1 { logits.shape_at(1)? } else { -1 }
        )));
    }
    let batch = logits.shape_at(0)?;
    if batch < 0 {
        return Err(Error::from_reason(
            "batch_greedy_tokens received a negative batch dimension",
        ));
    }
    Ok((logits.argmax(2, None)?, batch as usize))
}
