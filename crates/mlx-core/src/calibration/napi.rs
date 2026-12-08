//! NAPI surface for driving activation-amax calibration from the TypeScript
//! `mlx calibrate` CLI.
//!
//! The collector ([`ActivationAmaxCollector`]) has a THREAD-LOCAL arm flag,
//! self-armed by the model thread's `CalibratePrefillRaw` command (the mxfp8
//! attention/GDN tap in `QuantizedLinear::forward` runs on that same thread), so
//! the TS driver never touches per-layer state and a concurrently-loaded model
//! on a different thread cannot contaminate the run.
//!
//! The sole export is [`calibrate_activation_amax_raw`]: an all-in-native
//! one-shot that loads the model + tokenizer, runs RAW-text PREFILL over each
//! calibration row (no chat template, no generated token) with the model thread
//! self-armed, then — only on full success — atomically persists the drained
//! amax.

use std::collections::HashMap;
use std::path::Path;

use napi::bindgen_prelude::*;
use napi_derive::napi;

use super::activation_amax::{ActivationAmaxCollector, write_amax_into_config};

/// Process-wide calibration mutual-exclusion guard.
///
/// [`calibrate_activation_amax_raw`] holds this (via `try_lock`) for its ENTIRE
/// clear→prefill→take→write critical section. The [`ActivationAmaxCollector`]'s
/// arm flag is now thread-local (the model thread self-arms), so a concurrent
/// inference model on its own thread can no longer contaminate the run — but the
/// running-max MAP is still a SINGLE process-global, so two concurrent
/// calibrations would interleave `record`/`take` on the shared map. This guard
/// keeps calibration RUNS serialized so exactly one model thread is armed and
/// draining the map at a time.
///
/// A tokio mutex (not `std::sync`): its guard is `Send`, so it can be held
/// across the load + prefill `.await` points in an async fn without making the
/// future `!Send`. `try_lock` (not `.lock().await`) so a second caller fails
/// fast with a clear error rather than blocking indefinitely. Mirrors the
/// `convert_mutex` pattern in `convert.rs`.
#[cfg(not(feature = "test-hooks"))]
fn calib_guard() -> &'static tokio::sync::Mutex<()> {
    calib_guard_inner()
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn calib_guard() -> &'static tokio::sync::Mutex<()> {
    calib_guard_inner()
}

fn calib_guard_inner() -> &'static tokio::sync::Mutex<()> {
    static CALIB_GUARD: std::sync::OnceLock<tokio::sync::Mutex<()>> = std::sync::OnceLock::new();
    CALIB_GUARD.get_or_init(|| tokio::sync::Mutex::new(()))
}

/// Read the top-level `model_type` from `<model_path>/config.json` — the
/// discriminator [`calibrate_activation_amax_raw`] uses to pick the dense vs MoE
/// loader + prefill command. Shared with `mlx eval`, which dispatches the same
/// way.
#[cfg(not(feature = "test-hooks"))]
pub(crate) fn read_model_type(model_path: &str) -> Result<String> {
    read_model_type_inner(model_path)
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn read_model_type(model_path: &str) -> Result<String> {
    read_model_type_inner(model_path)
}

fn read_model_type_inner(model_path: &str) -> Result<String> {
    let config_path = Path::new(model_path).join("config.json");
    let data = std::fs::read_to_string(&config_path)
        .map_err(|e| Error::from_reason(format!("read {}: {e}", config_path.display())))?;
    let config: serde_json::Value = serde_json::from_str(&data)
        .map_err(|e| Error::from_reason(format!("parse {}: {e}", config_path.display())))?;
    config
        .get("model_type")
        .and_then(|v| v.as_str())
        .map(str::to_string)
        .ok_or_else(|| {
            Error::from_reason(format!(
                "{}: config.json has no top-level \"model_type\" (needed to pick the model \
                 loader)",
                config_path.display()
            ))
        })
}

/// Await the model-thread raw-text prefill and — ONLY on full success with a
/// non-empty collection — drain + ATOMICALLY persist the amax into
/// `<model_path>/config.json`. On ANY error the partial amax is discarded and
/// `config.json` is left UNTOUCHED. Two extra no-op guards keep a vacuous run
/// from silently succeeding or churning the config:
///   * ZERO prefilled rows (empty `texts`, or every row tokenized/truncated to
///     nothing so no forward ran) is an ERROR — no forward pass means nothing
///     could be collected, so a `0` success would be misleading;
///   * an EMPTY collected map (real prefill, but the checkpoint has no
///     activation-fp8 sites) SKIPS the write and returns `0`, leaving
///     `config.json` byte-untouched (see [`persist_amax_if_any`]).
///
/// Shared by the dense and MoE dispatch arms so the prefill→persist contract
/// lives in exactly one place.
///
/// The model thread SELF-ARMS its thread-local calibration flag for the prefill
/// (RAII `CalibrationArmGuard` in `calibrate_prefill_raw_sync`), so this
/// one-shot no longer toggles any process-global arm flag — it only drains +
/// persists the collected amax after the command returns. The caller MUST hold
/// [`calib_guard`] and MUST have loaded the model already. `prefill` runs the
/// loaded model's `CalibratePrefillRaw` command and returns the number of rows
/// actually prefilled.
#[cfg(not(feature = "test-hooks"))]
async fn prefill_and_persist<F, Fut>(model_path: &str, prefill: F) -> Result<u32>
where
    F: FnOnce() -> Fut,
    Fut: std::future::Future<Output = Result<u32>>,
{
    prefill_and_persist_inner(model_path, prefill).await
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub async fn prefill_and_persist<F, Fut>(model_path: &str, prefill: F) -> Result<u32>
where
    F: FnOnce() -> Fut,
    Fut: std::future::Future<Output = Result<u32>>,
{
    prefill_and_persist_inner(model_path, prefill).await
}

async fn prefill_and_persist_inner<F, Fut>(model_path: &str, prefill: F) -> Result<u32>
where
    F: FnOnce() -> Fut,
    Fut: std::future::Future<Output = Result<u32>>,
{
    let prefill_result = prefill().await;

    match prefill_result {
        Ok(rows_prefilled) => {
            // A run that prefilled ZERO rows ran no forward pass at all (empty
            // `texts`, or every row tokenized/truncated to nothing), so it could
            // not have collected anything. Fail LOUDLY rather than reporting a
            // silent success `0`: a no-op calibration is a caller mistake (empty
            // dataset), not a valid outcome. Drain the (empty) map and leave
            // config.json UNTOUCHED.
            if rows_prefilled == 0 {
                let _ = ActivationAmaxCollector::take();
                return Err(Error::from_reason(
                    "calibration prefilled 0 rows — dataset empty or all rows tokenized empty",
                ));
            }

            // Persist ONLY after the FULL loop succeeded (atomic write) — and
            // ONLY when the collector actually captured something (see
            // `persist_amax_if_any`; an empty map leaves config.json untouched).
            let amax = ActivationAmaxCollector::take();
            let config_path = Path::new(model_path).join("config.json");
            persist_amax_if_any(&config_path, &amax)
        }
        Err(e) => {
            // Discard the partial amax; do NOT mutate config.json.
            let _ = ActivationAmaxCollector::take();
            Err(e)
        }
    }
}

/// Persist the drained per-tensor `input_amax` into `config.json`, but ONLY when
/// the collector actually captured something.
///
/// An EMPTY `amax` map means the run exercised no activation-fp8 (mxfp8
/// attn/GDN) sites — the checkpoint is not an nvidia-recipe model. The CLI's
/// contract for that case is that `config.json` is LEFT UNCHANGED, so we must
/// NOT invoke [`write_amax_into_config`]: doing so would rewrite / pretty-print
/// the file (churning its bytes and leaving any stale pre-existing `input_amax`
/// in place) under a misleading success `0`. Skip the write and return `0`,
/// leaving the file byte-untouched.
///
/// A NON-empty map that does not FULLY home is a distinct failure: the run DID
/// exercise activation-fp8 sites, but the loader-preferred `quantization` alias
/// has no (or too few) per-layer mxfp8 override objects to attach every
/// `input_amax` to — a uniform `--q-mode mxfp8` checkpoint (attn/GDN inherit the
/// top-level mode; zero homed), or a partial/drifted config (some homed, some
/// not). Reporting the collected `amax.len()` there would be a phantom success —
/// the loader would read no / incomplete amax back. Fail LOUDLY instead
/// (config.json is left byte-untouched by the completeness guard in
/// [`write_amax_into_config`], which only writes when the loader-preferred alias
/// homes every collected key). Only a fully-homed map returns its persisted-key
/// count.
///
/// A NON-FINITE collected maximum (inf / NaN) is rejected up front: it signals a
/// numerically degenerate prefill (a runtime fault or corrupted weights), and
/// silently skipping that site would report a partial success. Fail loudly and
/// leave `config.json` untouched.
#[cfg(not(feature = "test-hooks"))]
fn persist_amax_if_any(config_path: &Path, amax: &HashMap<String, f32>) -> Result<u32> {
    persist_amax_if_any_inner(config_path, amax)
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn persist_amax_if_any(config_path: &Path, amax: &HashMap<String, f32>) -> Result<u32> {
    persist_amax_if_any_inner(config_path, amax)
}

fn persist_amax_if_any_inner(config_path: &Path, amax: &HashMap<String, f32>) -> Result<u32> {
    if amax.is_empty() {
        return Ok(0);
    }
    // A non-finite collected maximum (inf / NaN) means a site's activations
    // overflowed or went NaN during the calibration prefill — a numerically
    // degenerate run (corrupted weights or a runtime numerical fault), NOT a
    // valid calibration. `write_amax_into_config` would silently skip that site
    // (a non-finite value never homes) and calibrate only the rest, reporting a
    // partial success. Fail LOUDLY up front, before touching config.json.
    if let Some((key, val)) = amax.iter().find(|(_, v)| !v.is_finite()) {
        return Err(Error::from_reason(format!(
            "calibration produced a non-finite activation maximum ({val}) for `{key}` — the \
             calibration data or checkpoint is numerically degenerate; config.json left \
             unchanged. Inspect the source weights and the calibration dataset."
        )));
    }
    // Every collected maximum is finite here, so calibration succeeds only when
    // the loader-preferred `quantization` alias homed EVERY collected key. Zero
    // (uniform-mxfp8) or partial (drifted config) homing is a loud failure;
    // `write_amax_into_config` leaves config.json byte-untouched in that case.
    let expected = amax.len();
    let written = write_amax_into_config(config_path, amax)?;
    if written == 0 || written < expected {
        return Err(Error::from_reason(format!(
            "calibration collected {} activation-amax value(s) but only {} homed to per-layer \
             mxfp8 override entries in the loader's `quantization` block — the checkpoint's \
             attention/GDN activation-fp8 sites are not fully represented as per-layer overrides \
             (a uniform `--q-mode mxfp8` checkpoint, or a partial/drifted config), so the loader \
             would read no / incomplete `input_amax`; config.json left unchanged. Re-quantize \
             with `--q-recipe nvidia` to get complete per-layer FP8-activation calibration.",
            amax.len(),
            written
        )));
    }
    Ok(written as u32)
}

/// Data-free static FP8 activation-amax calibration over RAW-text PREFILL
/// (NVIDIA modelopt `MaxCalibrator` parity), end to end in native code.
///
/// The nvidia recipe covers BOTH `qwen3_5` (dense) and `qwen3_5_moe` (MoE), so
/// this reads `<model_path>/config.json`'s `model_type` and dispatches to the
/// matching loader + `CalibratePrefillRaw` command (any other `model_type` is a
/// clear error). Both loaders are the inference loader without its warm-up
/// ([`persistence::load_for_tool`]) — the model is only usable on its
/// dedicated model thread. Then:
///   1. dispatches `{Qwen35Cmd,Qwen35MoeCmd}::CalibratePrefillRaw`, which on the
///      model thread SELF-ARMS that thread's thread-local
///      [`ActivationAmaxCollector`] flag (RAII, AFTER load so no load-time eval
///      is recorded), tokenizes each `text` WITHOUT the chat template, truncates
///      to `calib_seq` tokens, and runs PREFILL ONLY (no generation) so every
///      mxfp8 attn/GDN projection's activation tap fires over realistic raw-text
///      activations, resetting caches between rows, then disarms on exit;
///   2. ONLY if the full loop succeeded — drains the per-tensor amax and
///      ATOMICALLY writes it into `<model_path>/config.json` (temp file +
///      `rename`).
///
/// CONCURRENCY: the whole clear→prefill→take→write section is serialized by
/// [`calib_guard`] (a process-wide `try_lock`); a second concurrent calibration
/// fails fast with "another calibration is in progress". The arm flag is
/// thread-local (so a concurrent inference model can't contaminate the run), but
/// the running-max MAP is process-global, so serializing RUNS keeps two
/// calibrations from interleaving `record`/`take` on it. The map is CLEARED at
/// the very start so stale amax from a prior PANICKED run cannot leak into this
/// write.
///
/// On ANY error before the final write, the partial amax is discarded and
/// `config.json` is left UNTOUCHED (a failed calibration must not mutate the
/// live model in place). A run that prefilled ZERO rows (empty dataset, or every
/// row tokenized to nothing) is likewise an ERROR that leaves `config.json`
/// untouched — a no-op calibration must not report a silent success. Returns the
/// number of projections calibrated (the count of collected amax entries); 0
/// means a real prefill ran but the model exercised no activation-fp8 sites (not
/// an nvidia-recipe checkpoint), and in that case `config.json` is left
/// UNCHANGED (no rewrite).
#[napi]
pub async fn calibrate_activation_amax_raw(
    model_path: String,
    texts: Vec<String>,
    calib_seq: u32,
) -> Result<u32> {
    use crate::models::qwen3_5::model::Qwen35FamilyCommand;

    // Serialize the WHOLE clear→prefill→take→write section against any other
    // calibration run: the running-max map is process-global, so two interleaved
    // runs would contaminate the persisted amax. `try_lock` so a second caller
    // fails fast instead of blocking on the model load + prefill.
    let _calib_lock = calib_guard().try_lock().map_err(|_| {
        Error::from_reason(
            "another calibration is in progress (the activation-amax running-max map is \
             process-global and cannot be shared)",
        )
    })?;

    // Pick the loader/command by model_type BEFORE loading. The tap is armed by
    // the model thread itself inside CalibratePrefillRaw, not here.
    let model_type = read_model_type(&model_path)?;

    // Clear any residue from a prior PANICKED run (normal runs already drain on
    // both success and error paths, but a panic mid-prefill — before the caller
    // drains — would strand amax in the shared map). This is the very START of
    // the guarded section, so no stale amax can leak into this write.
    let _ = ActivationAmaxCollector::take();

    match model_type.as_str() {
        // Dense: Qwen35Inner is Send-but-!Sync, so raw-text prefill runs on its
        // dedicated model thread via a command.
        "qwen3_5" => {
            // A bf16 pool: the amax must not depend on the serving K/V format.
            let model = crate::models::qwen3_5::persistence::load_for_tool(
                &model_path,
                Some(crate::transformer::KvFormat::Bf16),
                crate::transformer::Activations::Bf16,
            )
            .await?;
            prefill_and_persist(&model_path, || async {
                crate::model_thread::send_and_await(&model.thread, |reply| {
                    Qwen35FamilyCommand::CalibratePrefillRaw {
                        texts,
                        calib_seq,
                        reply,
                    }
                })
                .await
            })
            .await
        }
        // MoE: same model-thread pattern; the MoE loader already threads
        // input_amax for its mxfp8 attn/GDN sites (agentworld etc.).
        "qwen3_5_moe" => {
            // A bf16 pool: the amax must not depend on the serving K/V format.
            let model = crate::models::qwen3_5_moe::persistence::load_for_tool(
                &model_path,
                Some(crate::transformer::KvFormat::Bf16),
                crate::transformer::Activations::Bf16,
            )
            .await?;
            prefill_and_persist(&model_path, || async {
                crate::model_thread::send_and_await(&model.thread, |reply| {
                    Qwen35FamilyCommand::CalibratePrefillRaw {
                        texts,
                        calib_seq,
                        reply,
                    }
                })
                .await
            })
            .await
        }
        other => Err(Error::from_reason(format!(
            "calibration supports qwen3_5 / qwen3_5_moe only, got model_type \"{other}\""
        ))),
    }
}
