//! Generic session-turn cores driving [`ChatBackend`].
//!
//! One private [`chat_turn_core`] runs the session skeleton for every
//! family:
//!
//! ```text
//! reuse_cache guard → tokenizer → resolve_params
//!   → pre-render image guard → render_prompt
//!   → resolve TurnPlan → optional multimodal/paged/speculative executor
//!   → verify_cache_prefix → reset-or-reuse split → prefill
//!   → first-token sample (apply_all_penalties + sampling::sample)
//!   → eval_caches → begin_decode → run_decode_loop → end_decode
//!   → save_cache_state → finalize_turn (+ cached_tokens overwrite)
//! ```
//!
//! Everywhere families genuinely differ, the difference is a
//! [`ChatBackend`] hook (documented on the trait), never a branch on
//! family. The 6 public entry points (3 sync + 3 streaming twins) are
//! thin guard wrappers around the core.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use napi::bindgen_prelude::*;

use crate::array::MxArray;
use crate::decode_profiler::DecodeProfiler;
use crate::engine::backend::{
    ChatBackend, ChunkSink, DecodeStep, FinalizeArgs, ResetScope, SaveStateArgs,
    ThinkEndResolution, ThinkingSetup, TurnOutput, TurnSetup, WholeTurnArgs,
};
use crate::engine::cache::IMAGE_CHANGE_RESTART_PREFIX;
use crate::engine::decode::{DecodeLoopArgs, TurnStreaming, run_decode_loop};
use crate::engine::finalize::compute_performance_metrics;
use crate::engine::params::{ChatParams, generated_capacity_hint};
use crate::engine::penalties::{
    ReasoningTracker, apply_all_penalties, apply_suppressed_open_token,
};
use crate::engine::plan::{MediaCapabilities, MediaInputs, TurnPath, TurnPlan, TurnRequest};
use crate::engine::prompt_parts::PendingPromptParts;
use crate::engine::types::{ChatConfig, ChatResult};
use crate::stream::{Stream, StreamContext};
use crate::tokenizer::ChatMessage;

/// Streaming context handed to [`chat_turn_core`] by the streaming
/// twins: the chunk sink plus the cancel flag. Only `.load(Relaxed)` is
/// used on the flag, so a plain `&AtomicBool` suffices; `Arc` derefs at
/// the call sites.
struct StreamingHooks<'a> {
    sink: &'a dyn ChunkSink,
    cancelled: &'a AtomicBool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TurnKind {
    Start,
    Continue,
}

/// Owned result of the shared render/route front half.
///
/// Both the legacy whole-turn path and the continuous-batching admission path
/// consume this exact structure. Keeping token rendering, live-continuation
/// proof, media validation, parameter resolution, and [`TurnPlan`] selection
/// here prevents a scheduler-specific prompt dialect from drifting away from
/// the byte-compatible solo path.
pub struct AdmittedPagedTurn {
    pub tokenizer: Arc<crate::tokenizer::Qwen3Tokenizer>,
    pub eos_id: u32,
    /// The turn's close of thinking (`ChatBackend::think_end_for_turn`).
    pub close: ThinkEndResolution,
    pub config: ChatConfig,
    pub params: ChatParams,
    pub thinking: ThinkingSetup,
    pub template_thinking_enabled: bool,
    pub tokens: Vec<u32>,
    /// Optional opaque identity tag paired with `tokens` so downstream caches
    /// (such as prompt chain hashes) can validate reuse without re-scanning
    /// `tokens`.
    pub(crate) tokens_identity: Option<Arc<()>>,
    pub prefix_breakpoints: Vec<u32>,
    pub images: Vec<Vec<u8>>,
    pub audio: Vec<Vec<u8>>,
    pub plan: TurnPlan,
    /// The full render's count; `None` for a delta prompt.
    pub prompt_parts: Option<PendingPromptParts>,
    /// RAII pin keeping this turn's rendered prompt metadata alive in
    /// `TurnTokenHistory` until completion or cancellation.
    pub turn_history_pin: Option<crate::tokenizer::turn_history::PendingPromptPin>,
}

// =====================================================================
// Sync entry points
// =====================================================================

/// Generic `chat_session_start_sync`: full-prompt session turn with
/// `<|im_end|>`-style session EOS and internal prefix-cache reuse.
///
/// Rejects an explicit `reuse_cache=false` up front (the session API
/// only makes sense with cache reuse; accepting it would let the
/// post-decode save path wipe the caches the next continue call depends
/// on), then delegates to the core. NOTE: no unconditional reset here —
/// prefix-reuse support requires the core to decide reset-vs-reuse from
/// `verify_cache_prefix` (stateless-agent clients resend the full
/// transcript every turn).
///
/// Cancel-flag lifecycle (H2, mirrors the streaming twins): a flag
/// already flipped before the guards rejects immediately; otherwise the
/// flag is installed on the backend via
/// [`ChatBackend::set_turn_cancel_flag`] (mid-prefill chunk-boundary
/// polling) AND threaded into the core (per-step decode polling), then
/// cleared on every exit. Reply contract: a cancelled turn REJECTS with
/// the exact string `"chat session cancelled"` — see
/// [`sync_turn_reply`].
pub fn session_start<B: ChatBackend>(
    backend: &mut B,
    messages: Vec<ChatMessage>,
    config: ChatConfig,
    cancelled: &Arc<AtomicBool>,
) -> Result<ChatResult> {
    session_start_with_prerendered(backend, messages, config, cancelled, None)
}

pub(crate) fn session_start_with_prerendered<B: ChatBackend>(
    backend: &mut B,
    messages: Vec<ChatMessage>,
    config: ChatConfig,
    cancelled: &Arc<AtomicBool>,
    prerendered: Option<Box<crate::engine::prerender::PrerenderedPrompt>>,
) -> Result<ChatResult> {
    if cancelled.load(Ordering::Relaxed) {
        return Err(Error::from_reason(CHAT_SESSION_CANCELLED));
    }
    if config.reuse_cache == Some(false) {
        return Err(Error::from_reason(
            "chat_session_start requires reuse_cache=true (pass ChatConfig { reuse_cache: Some(true), .. } or leave as None). The session API only makes sense with cache reuse enabled.",
        ));
    }
    backend.set_turn_cancel_flag(Some(Arc::clone(cancelled)));
    let turn = chat_turn_core(
        backend,
        messages,
        config,
        TurnKind::Start,
        None,
        Some(cancelled.as_ref()),
        prerendered,
    );
    backend.set_turn_cancel_flag(None);
    sync_turn_reply(turn, cancelled)
}

/// Generic role-aware session continuation.
///
/// The caller supplies the complete structured conversation, including
/// the pending user message. The model-provided chat template renders that
/// full history. When the completed structured history exactly describes the
/// live cache, the core preserves the committed token IDs and appends only
/// the template-authored remainder; otherwise it resets and safely replays the
/// full prompt.
pub fn session_continue<B: ChatBackend>(
    backend: &mut B,
    messages: Vec<ChatMessage>,
    config: ChatConfig,
    cancelled: &Arc<AtomicBool>,
) -> Result<ChatResult> {
    session_continue_with_prerendered(backend, messages, config, cancelled, None)
}

pub(crate) fn session_continue_with_prerendered<B: ChatBackend>(
    backend: &mut B,
    messages: Vec<ChatMessage>,
    config: ChatConfig,
    cancelled: &Arc<AtomicBool>,
    prerendered: Option<Box<crate::engine::prerender::PrerenderedPrompt>>,
) -> Result<ChatResult> {
    if cancelled.load(Ordering::Relaxed) {
        return Err(Error::from_reason(CHAT_SESSION_CANCELLED));
    }
    if config.reuse_cache == Some(false) {
        return Err(Error::from_reason(
            "chat_session_continue requires reuse_cache=true (leave as None or set to true). \
             The session API only makes sense with cache reuse enabled.",
        ));
    }
    if !backend.has_live_session() {
        return Err(Error::from_reason(
            "chat_session_continue requires an initialized session (call chatSessionStart first)",
        ));
    }
    backend.set_turn_cancel_flag(Some(Arc::clone(cancelled)));
    let turn = chat_turn_core(
        backend,
        messages,
        config,
        TurnKind::Continue,
        None,
        Some(cancelled.as_ref()),
        prerendered,
    );
    backend.set_turn_cancel_flag(None);
    sync_turn_reply(turn, cancelled)
}

/// Generic role-aware tool-result continuation.
///
/// Like [`session_continue`], the caller supplies the complete history,
/// now ending in the pending tool-role message. The loaded chat template is
/// the sole authority for the appended tool-call/result layout.
#[allow(dead_code)]
pub(crate) fn session_continue_tool<B: ChatBackend>(
    backend: &mut B,
    messages: Vec<ChatMessage>,
    config: ChatConfig,
    cancelled: &Arc<AtomicBool>,
) -> Result<ChatResult> {
    session_continue_tool_with_prerendered(backend, messages, config, cancelled, None)
}

pub(crate) fn session_continue_tool_with_prerendered<B: ChatBackend>(
    backend: &mut B,
    messages: Vec<ChatMessage>,
    config: ChatConfig,
    cancelled: &Arc<AtomicBool>,
    prerendered: Option<Box<crate::engine::prerender::PrerenderedPrompt>>,
) -> Result<ChatResult> {
    if cancelled.load(Ordering::Relaxed) {
        return Err(Error::from_reason(CHAT_SESSION_CANCELLED));
    }
    if config.reuse_cache == Some(false) {
        return Err(Error::from_reason(
            "chat_session_continue_tool requires reuse_cache=true (leave as None or set to true). \
             The session API only makes sense with cache reuse enabled.",
        ));
    }
    if !backend.has_live_session() {
        return Err(Error::from_reason(
            "chat_session_continue_tool requires an initialized session (call chatSessionStart first)",
        ));
    }
    backend.set_turn_cancel_flag(Some(Arc::clone(cancelled)));
    let turn = chat_turn_core(
        backend,
        messages,
        config,
        TurnKind::Continue,
        None,
        Some(cancelled.as_ref()),
        prerendered,
    );
    backend.set_turn_cancel_flag(None);
    sync_turn_reply(turn, cancelled)
}

// =====================================================================
// Streaming twins
// =====================================================================

/// Streaming twin of [`session_start`]. Guard failures and errors are
/// delivered through the sink as `Err` items (see
/// [`crate::engine::finalize::send_stream_error`]'s rustdoc for why
/// they must NOT be fake done-chunks), never returned.
///
/// Takes the cancel flag as `&Arc<AtomicBool>` (the dispatcher owns the
/// `Arc` from the `Stream*` command) so the turn's clone can be
/// installed on the backend via [`ChatBackend::set_turn_cancel_flag`]
/// for mid-prefill chunk-boundary polling. The install happens AFTER
/// every guard (nothing to clear on a guard exit); the epilogue clears
/// it on BOTH the success and error path — a stale flag would spuriously
/// cancel the next turn.
#[cfg(not(feature = "test-hooks"))]
#[allow(dead_code)]
pub(crate) fn session_start_stream<B: ChatBackend>(
    backend: &mut B,
    messages: Vec<ChatMessage>,
    config: ChatConfig,
    sink: &dyn ChunkSink,
    cancelled: &Arc<AtomicBool>,
) {
    session_start_stream_with_prerendered(backend, messages, config, sink, cancelled, None);
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn session_start_stream<B: ChatBackend>(
    backend: &mut B,
    messages: Vec<ChatMessage>,
    config: ChatConfig,
    sink: &dyn ChunkSink,
    cancelled: &Arc<AtomicBool>,
) {
    session_start_stream_with_prerendered(backend, messages, config, sink, cancelled, None);
}

pub(crate) fn session_start_stream_with_prerendered<B: ChatBackend>(
    backend: &mut B,
    messages: Vec<ChatMessage>,
    config: ChatConfig,
    sink: &dyn ChunkSink,
    cancelled: &Arc<AtomicBool>,
    prerendered: Option<Box<crate::engine::prerender::PrerenderedPrompt>>,
) {
    if cancelled.load(Ordering::Relaxed) {
        sink.send(Err(Error::from_reason(
            "chat_stream_session_start cancelled before start",
        )));
        return;
    }
    if config.reuse_cache == Some(false) {
        sink.send(Err(Error::from_reason(
            "chat_stream_session_start requires reuse_cache=true (leave as None or set to true). \
             The session API only makes sense with cache reuse enabled.",
        )));
        return;
    }
    backend.set_turn_cancel_flag(Some(Arc::clone(cancelled)));
    let _progress = crate::engine::progress::install_turn_progress(sink.progress().cloned());
    let turn = chat_turn_core(
        backend,
        messages,
        config,
        TurnKind::Start,
        Some(StreamingHooks {
            sink,
            cancelled: cancelled.as_ref(),
        }),
        Some(cancelled.as_ref()),
        prerendered,
    );
    backend.set_turn_cancel_flag(None);
    if let Err(e) = turn {
        sink.send(Err(e));
    }
}

/// Streaming twin of [`session_continue`]. Cancel-flag lifecycle as on
/// [`session_start_stream`]: install after the guards, clear on every
/// exit of the core.
#[allow(dead_code)]
pub(crate) fn session_continue_stream<B: ChatBackend>(
    backend: &mut B,
    messages: Vec<ChatMessage>,
    config: ChatConfig,
    sink: &dyn ChunkSink,
    cancelled: &Arc<AtomicBool>,
) {
    session_continue_stream_with_prerendered(backend, messages, config, sink, cancelled, None);
}

pub(crate) fn session_continue_stream_with_prerendered<B: ChatBackend>(
    backend: &mut B,
    messages: Vec<ChatMessage>,
    config: ChatConfig,
    sink: &dyn ChunkSink,
    cancelled: &Arc<AtomicBool>,
    prerendered: Option<Box<crate::engine::prerender::PrerenderedPrompt>>,
) {
    if cancelled.load(Ordering::Relaxed) {
        sink.send(Err(Error::from_reason(
            "chat_stream_session_continue cancelled before start",
        )));
        return;
    }
    if config.reuse_cache == Some(false) {
        sink.send(Err(Error::from_reason(
            "chat_stream_session_continue requires reuse_cache=true (leave as None or set to true). \
             The session API only makes sense with cache reuse enabled.",
        )));
        return;
    }
    if !backend.has_live_session() {
        sink.send(Err(Error::from_reason(
            "chat_stream_session_continue requires an initialized session (call chatStreamSessionStart first)",
        )));
        return;
    }
    backend.set_turn_cancel_flag(Some(Arc::clone(cancelled)));
    let _progress = crate::engine::progress::install_turn_progress(sink.progress().cloned());
    let turn = chat_turn_core(
        backend,
        messages,
        config,
        TurnKind::Continue,
        Some(StreamingHooks {
            sink,
            cancelled: cancelled.as_ref(),
        }),
        Some(cancelled.as_ref()),
        prerendered,
    );
    backend.set_turn_cancel_flag(None);
    if let Err(e) = turn {
        sink.send(Err(e));
    }
}

/// Streaming twin of [`session_continue_tool`]. Cancel-flag lifecycle
/// as on [`session_start_stream`]: install after the guards, clear on
/// every exit of the core.
#[allow(dead_code)]
pub(crate) fn session_continue_tool_stream<B: ChatBackend>(
    backend: &mut B,
    messages: Vec<ChatMessage>,
    config: ChatConfig,
    sink: &dyn ChunkSink,
    cancelled: &Arc<AtomicBool>,
) {
    session_continue_tool_stream_with_prerendered(backend, messages, config, sink, cancelled, None);
}

pub(crate) fn session_continue_tool_stream_with_prerendered<B: ChatBackend>(
    backend: &mut B,
    messages: Vec<ChatMessage>,
    config: ChatConfig,
    sink: &dyn ChunkSink,
    cancelled: &Arc<AtomicBool>,
    prerendered: Option<Box<crate::engine::prerender::PrerenderedPrompt>>,
) {
    if cancelled.load(Ordering::Relaxed) {
        sink.send(Err(Error::from_reason(
            "chat_stream_session_continue_tool cancelled before start",
        )));
        return;
    }
    if config.reuse_cache == Some(false) {
        sink.send(Err(Error::from_reason(
            "chat_stream_session_continue_tool requires reuse_cache=true (leave as None or set to true). \
             The session API only makes sense with cache reuse enabled.",
        )));
        return;
    }
    if !backend.has_live_session() {
        sink.send(Err(Error::from_reason(
            "chat_stream_session_continue_tool requires an initialized session (call chatStreamSessionStart first)",
        )));
        return;
    }
    backend.set_turn_cancel_flag(Some(Arc::clone(cancelled)));
    let _progress = crate::engine::progress::install_turn_progress(sink.progress().cloned());
    let turn = chat_turn_core(
        backend,
        messages,
        config,
        TurnKind::Continue,
        Some(StreamingHooks {
            sink,
            cancelled: cancelled.as_ref(),
        }),
        Some(cancelled.as_ref()),
        prerendered,
    );
    backend.set_turn_cancel_flag(None);
    if let Err(e) = turn {
        sink.send(Err(e));
    }
}

// =====================================================================
// Shared guards / helpers
// =====================================================================

/// Unwrap the core's sync-path result. `Ok(None)` means a whole-turn
/// executor returned [`TurnOutput::Streamed`] with no sink attached —
/// a family-impl contract violation, surfaced as an error rather than
/// a panic.
fn expect_sync_result(out: Result<Option<ChatResult>>) -> Result<ChatResult> {
    out?.ok_or_else(|| {
        Error::from_reason(
            "specialized executor returned TurnOutput::Streamed on the sync (sink-less) path",
        )
    })
}

/// The distinguished non-streaming cancellation reply (H2). Load-bearing
/// exact string: the TS `ChatSession` / server endpoints treat this
/// rejection as "turn cancelled, nothing committed to the client".
#[cfg(not(feature = "test-hooks"))]
pub(crate) const CHAT_SESSION_CANCELLED: &str = "chat session cancelled";
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub const CHAT_SESSION_CANCELLED: &str = "chat session cancelled";

/// A serial turn's cancel or stop after its lane was vacated (Splash
/// `Engine::release` → `vacateLane`): its KV is the cache's, its live
/// state gone. The turn reports [`CHAT_SESSION_CANCELLED`], or completes
/// on what it generated when it was stopped.
pub(crate) const LANE_VACATED_CANCELLED: &str = "chat session cancelled after its lane was vacated";

/// Map a sync turn's outcome to the reply contract: once the turn's
/// cancel flag was flipped, the reply REJECTS with the exact
/// [`CHAT_SESSION_CANCELLED`] string — regardless of how far the turn
/// got before the flag was observed.
///
/// Three cancellation shapes collapse into that one contract:
///   * mid-prefill: a chunk-boundary poll aborted with the distinguished
///     `"prefill cancelled"` error and the fail-closed cleanup arms
///     already ran (paged release / flat invalidate);
///   * mid-decode: the loop broke with `finish_reason == "cancelled"`
///     and the ordinary save/finalize epilogue ran (same state outcome
///     as a cancelled STREAMING turn — deliberately not fail-closed);
///   * post-completion race: the flag flipped after the last poll — the
///     turn's state was committed, but the caller asked for
///     cancellation, so the result is discarded and the reply rejects
///     (the server treats rejections as non-committed; the next
///     full-history turn re-verifies the prefix, so a discarded result
///     can never corrupt state).
///
/// The underlying outcome is traced before being masked so a genuine
/// error racing a cancel stays diagnosable.
fn sync_turn_reply(turn: Result<Option<ChatResult>>, cancelled: &AtomicBool) -> Result<ChatResult> {
    let result = expect_sync_result(turn);
    if cancelled.load(Ordering::Relaxed) {
        match &result {
            Ok(r) => tracing::debug!(
                "cancelled sync turn completed with finish_reason={:?}; rejecting per contract",
                r.finish_reason,
            ),
            Err(e) => tracing::debug!(
                "cancelled sync turn surfaced {:?}; normalizing to the cancellation reply",
                e.reason,
            ),
        }
        return Err(Error::from_reason(CHAT_SESSION_CANCELLED));
    }
    result
}

/// Invalidate every live-session signal after the generic flat executor has
/// started mutating physical cache state and then fails.
///
/// `PrefixMiss` is intentionally insufficient here: Qwen3.5 dense/MoE preserve
/// their committed token history across that turn-internal reset so a
/// successful full re-prefill can overwrite it at commit time. On an aborted
/// re-prefill, retaining that history would let the next full-history request
/// prefix-hit empty or partially advanced physical caches. The explicit
/// command reset is the shared fail-closed contract.
fn fail_closed_flat_turn<B: ChatBackend, T>(backend: &mut B, turn_error: Error) -> Result<T> {
    if let Err(reset_error) = backend.reset_caches(ResetScope::Command) {
        tracing::error!(
            "generic flat turn failed ({}) and session invalidation also failed ({})",
            turn_error.reason,
            reset_error.reason,
        );
    }
    Err(turn_error)
}

/// Map a specialized executor's outcome into the core's return shape.
///
/// `is_streaming` is the turn's sink presence. The streaming contract
/// (documented on [`TurnOutput`] and the specialized executors): an
/// executor running with a sink attached MUST deliver every chunk —
/// including the terminal done-chunk — through the sink and return
/// [`TurnOutput::Streamed`]. A `Complete` outcome under streaming would
/// otherwise pass through silently and close the stream with NO chunks,
/// NO terminal done-chunk, and NO error (JS consumers hang or treat the
/// empty stream as success). It is rejected here with a loud `Err` that
/// the streaming entry wrappers deliver through the sink exactly like
/// every other streaming error path — deliberately NOT auto-emitted via
/// the emitter, which would mask family bugs. The mirror violation
/// (`Streamed` on the sync, sink-less path) is rejected by
/// [`expect_sync_result`].
fn whole_turn_outcome(out: Result<TurnOutput>, is_streaming: bool) -> Result<Option<ChatResult>> {
    match out? {
        TurnOutput::Complete(result) => {
            if is_streaming {
                return Err(Error::from_reason(
                    "specialized executor returned TurnOutput::Complete on a streaming \
                     (sink-bearing) turn; streaming executors must deliver all output \
                     (including the terminal done-chunk) through the sink and return \
                     TurnOutput::Streamed",
                ));
            }
            Ok(Some(*result))
        }
        TurnOutput::Streamed => Ok(None),
    }
}

/// Collect every image payload from the turn's messages, in order.
fn extract_images_from_messages(messages: &[ChatMessage]) -> Vec<Vec<u8>> {
    let mut all_images: Vec<Vec<u8>> = Vec::new();
    for msg in messages {
        if let Some(ref images) = msg.images {
            for img in images {
                all_images.push(img.to_vec());
            }
        }
    }
    all_images
}

/// Collect every audio payload from the turn's messages, in order. Mirrors
/// [`extract_images_from_messages`] for the unified Gemma 4 audio path.
fn extract_audio_from_messages(messages: &[ChatMessage]) -> Vec<Vec<u8>> {
    let mut all_audio: Vec<Vec<u8>> = Vec::new();
    for msg in messages {
        if let Some(ref audio) = msg.audio {
            for clip in audio {
                all_audio.push(clip.to_vec());
            }
        }
    }
    all_audio
}

fn messages_have_images(messages: &[ChatMessage]) -> bool {
    messages.iter().any(|message| {
        message
            .images
            .as_ref()
            .is_some_and(|images| !images.is_empty())
    })
}

fn messages_have_audio(messages: &[ChatMessage]) -> bool {
    messages.iter().any(|message| {
        message
            .audio
            .as_ref()
            .is_some_and(|clips| !clips.is_empty())
    })
}

pub(crate) fn media_capabilities_from_messages(messages: &[ChatMessage]) -> MediaCapabilities {
    MediaCapabilities {
        images: messages_have_images(messages),
        audio: messages_have_audio(messages),
    }
}

/// Verify that the caller-supplied completed transcript describes the exact
/// media payloads encoded by the live cache.
///
/// Matching only modality presence is insufficient because chat templates
/// render different image/audio byte payloads to the same placeholder tokens.
/// Text-only histories need no payload proof; media histories fail closed
/// unless the backend can match its stored cache key or digest.
pub(super) fn live_history_media_matches<B: ChatBackend>(
    backend: &B,
    completed_history: &[ChatMessage],
) -> bool {
    let history_media = media_capabilities_from_messages(completed_history);
    if backend.session_media() != history_media {
        return false;
    }
    if history_media.is_empty() {
        return true;
    }
    if history_media.images
        && backend
            .validate_image_messages_budget(completed_history)
            .is_err()
    {
        return false;
    }

    let images = extract_images_from_messages(completed_history);
    let audio = extract_audio_from_messages(completed_history);
    backend.session_media_matches_payloads(&images, &audio)
}

/// Whether a session turn keeps prior assistant turns' reasoning when it
/// re-renders the transcript.
///
/// `true`, and this is the only place in the crate that answers `true` —
/// every one-shot render leaves
/// [`crate::tokenizer::RenderContextOptions::preserve_thinking`] at its `false`
/// default and stays byte-identical to transformers / mlx-lm / mlx-vlm / vLLM.
/// A session may answer differently because it owns what they do not: a live KV
/// cache holding the tokens of the thought the model just generated. Drop those
/// on re-render and the prompt stops being an extension of the committed
/// prefix, `verify_cache_prefix` misses, and every continuation cold-replays
/// the whole conversation.
///
/// It is a constant rather than a request field because it must be the same
/// across the four renders [`render_live_continuation`] compares — the full
/// re-render from [`ChatBackend::render_prompt`], the completed-history render,
/// its provenance shadow, and the completed-history token render. Two of them
/// disagreeing would reproduce the `cached_tokens = 0` this fixes, in a shape
/// no template rewrite could bridge.
#[cfg(not(feature = "test-hooks"))]
pub(crate) const SESSION_PRESERVE_THINKING: bool = true;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub const SESSION_PRESERVE_THINKING: bool = true;

#[derive(Debug, PartialEq, Eq)]
pub(crate) struct StructuredReasoningBoundary {
    pub(crate) ordinal: usize,
    pub(crate) reasoning: String,
    pub(crate) content: String,
}

fn copy_message_with_reasoning(
    message: &ChatMessage,
    reasoning_content: Option<String>,
) -> ChatMessage {
    ChatMessage {
        role: message.role.clone(),
        content: message.content.clone(),
        tool_calls: message.tool_calls.clone(),
        tool_call_id: message.tool_call_id.clone(),
        is_error: message.is_error,
        reasoning_content,
        thinking_enabled: message.thinking_enabled,
        images: message.images.as_ref().map(|images| {
            images
                .iter()
                .map(|image| Uint8Array::with_data_copied(image.as_ref()))
                .collect()
        }),
        audio: message.audio.as_ref().map(|clips| {
            clips
                .iter()
                .map(|clip| Uint8Array::with_data_copied(clip.as_ref()))
                .collect()
        }),
    }
}

/// Locate close tags that were emitted from structured assistant reasoning.
///
/// The shadow render replaces each non-empty `reasoning_content` field with a
/// unique sentinel. If the original and shadow renders differ only at those
/// exact sentinel spans, the following close tags have role/template
/// provenance. A template that transforms the reasoning field in any other way
/// fails closed instead of authorizing a looser history comparison.
pub(crate) fn structured_reasoning_boundary_ordinals(
    tokenizer: &crate::tokenizer::Qwen3Tokenizer,
    completed_history: &[ChatMessage],
    config: &ChatConfig,
    close_tag: &str,
    preserve_thinking: bool,
) -> Result<Option<Vec<StructuredReasoningBoundary>>> {
    let completed_template = tokenizer.render_chat_template_with_config(
        completed_history,
        false,
        config,
        preserve_thinking,
    )?;
    let salt = (0usize..)
        .find(|salt| !completed_template.contains(&format!("__MLX_REASONING_PROVENANCE_{salt}_")))
        .ok_or_else(|| {
            Error::from_reason("an unbounded numeric salt must produce a unique sentinel")
        })?;

    let mut replacements = Vec::new();
    let mut shadow_history = Vec::with_capacity(completed_history.len());
    for (message_index, message) in completed_history.iter().enumerate() {
        let replacement = message
            .reasoning_content
            .as_ref()
            .filter(|reasoning| {
                !reasoning.is_empty() && message.role.trim().eq_ignore_ascii_case("assistant")
            })
            .map(|reasoning| {
                let sentinel = format!("__MLX_REASONING_PROVENANCE_{salt}_{message_index}__");
                replacements.push((sentinel.clone(), reasoning.clone(), message.content.clone()));
                sentinel
            });
        shadow_history.push(copy_message_with_reasoning(
            message,
            replacement.or_else(|| message.reasoning_content.clone()),
        ));
    }
    if replacements.is_empty() {
        return Ok(Some(Vec::new()));
    }

    let shadow_template = tokenizer.render_chat_template_with_config(
        &shadow_history,
        false,
        config,
        preserve_thinking,
    )?;
    let mut rendered_replacements = Vec::new();
    for replacement in replacements {
        match shadow_template.matches(&replacement.0).count() {
            0 => {}
            1 => rendered_replacements.push(replacement),
            _ => return Ok(None),
        }
    }

    let Some(boundary_positions) = locate_structured_reasoning_boundaries(
        &completed_template,
        &shadow_template,
        &rendered_replacements,
        close_tag,
    ) else {
        return Ok(None);
    };
    let all_tag_positions = completed_template
        .match_indices(close_tag)
        .map(|(position, _)| position)
        .collect::<Vec<_>>();
    let mut boundaries = Vec::with_capacity(boundary_positions.len());
    for (position, (_, reasoning, content)) in
        boundary_positions.into_iter().zip(rendered_replacements)
    {
        let Ok(ordinal) = all_tag_positions.binary_search(&position) else {
            return Ok(None);
        };
        boundaries.push(StructuredReasoningBoundary {
            ordinal,
            reasoning,
            content,
        });
    }
    Ok(Some(boundaries))
}

fn locate_structured_reasoning_boundaries(
    original: &str,
    shadow: &str,
    replacements: &[(String, String, String)],
    close_tag: &str,
) -> Option<Vec<usize>> {
    let mut original_cursor = 0usize;
    let mut shadow_cursor = 0usize;
    let mut boundaries = Vec::with_capacity(replacements.len());
    for (sentinel, reasoning, _) in replacements {
        let sentinel_offset = shadow[shadow_cursor..].find(sentinel)?;
        let sentinel_start = shadow_cursor + sentinel_offset;
        let common_prefix = &shadow[shadow_cursor..sentinel_start];
        if !original[original_cursor..].starts_with(common_prefix) {
            return None;
        }
        original_cursor += common_prefix.len();
        shadow_cursor = sentinel_start + sentinel.len();

        if !original[original_cursor..].starts_with(reasoning) {
            return None;
        }
        original_cursor += reasoning.len();

        let close_offset = shadow[shadow_cursor..].find(close_tag)?;
        let before_close = &shadow[shadow_cursor..shadow_cursor + close_offset];
        if !original[original_cursor..].starts_with(before_close) {
            return None;
        }
        original_cursor += before_close.len();
        shadow_cursor += close_offset;
        if !original[original_cursor..].starts_with(close_tag)
            || !shadow[shadow_cursor..].starts_with(close_tag)
        {
            return None;
        }
        boundaries.push(original_cursor);
        original_cursor += close_tag.len();
        shadow_cursor += close_tag.len();
    }
    (original[original_cursor..] == shadow[shadow_cursor..]).then_some(boundaries)
}

/// Verify caller-owned reasoning/content bytes against the committed cache
/// before any template-separator normalization.
///
/// A cached prefix may end before a later reasoning close (length exit), in
/// which case the ordinary prefix comparison remains authoritative. Once a
/// proven close tag is present, however, the structured message fields must
/// match exactly. Leading assistant-content whitespace is rejected rather than
/// ambiguously treating it as separator whitespace.
fn cached_structured_reasoning_matches(
    cached_text: &str,
    boundaries: &[StructuredReasoningBoundary],
    close_tag: &str,
) -> bool {
    let tag_positions = cached_text
        .match_indices(close_tag)
        .map(|(position, _)| position)
        .collect::<Vec<_>>();
    for boundary in boundaries {
        let Some(&tag_start) = tag_positions.get(boundary.ordinal) else {
            continue;
        };
        if boundary
            .reasoning
            .ends_with(|character: char| character.is_ascii_whitespace())
        {
            return false;
        }
        let before_tag = cached_text[..tag_start]
            .trim_end_matches(|character: char| character.is_ascii_whitespace());
        if !before_tag.ends_with(&boundary.reasoning) {
            return false;
        }
        if !boundary.content.is_empty() {
            let after_tag = &cached_text[tag_start + close_tag.len()..];
            let after_separator =
                after_tag.trim_start_matches(|character: char| character.is_ascii_whitespace());
            if boundary
                .content
                .starts_with(|character: char| character.is_ascii_whitespace())
            {
                return false;
            }
            let content_matches = if after_separator.len() >= boundary.content.len() {
                after_separator.starts_with(&boundary.content)
            } else {
                boundary.content.starts_with(after_separator)
            };
            if !content_matches {
                return false;
            }
        }
    }
    true
}

/// Normalize whitespace only around reasoning-close tags whose structured
/// assistant/template provenance was established above, retaining a map from
/// normalized byte boundaries back to the original text.
///
/// Checkpoint templates commonly render `\n</think>\n\n`, while the committed
/// generated tokens can carry `</think>\n`. Those byte layouts describe the
/// same reasoning boundary but are not prefix-equal. Literal tags in user or
/// ordinary assistant content are never selected.
///
/// `close_tag` is the family's own tag ([`ChatBackend::REASONING_CLOSE_TAG`]);
/// Gemma4 closes with `<channel|>` and its template always writes the newline
/// before it that the model may not have generated.
pub(crate) fn normalize_reasoning_boundaries(
    text: &str,
    reasoning_boundary_ordinals: &[usize],
    require_all_boundaries: bool,
    close_tag: &str,
) -> Option<(String, Vec<usize>)> {
    let bytes = text.as_bytes();
    let mut omitted = vec![false; bytes.len()];
    let selected = reasoning_boundary_ordinals
        .iter()
        .copied()
        .collect::<std::collections::BTreeSet<_>>();
    let mut found = 0usize;
    for (ordinal, (tag_start, _)) in text.match_indices(close_tag).enumerate() {
        if !selected.contains(&ordinal) {
            continue;
        }
        found += 1;
        let mut before = tag_start;
        while before > 0 && bytes[before - 1].is_ascii_whitespace() {
            before -= 1;
            omitted[before] = true;
        }

        let mut after = tag_start + close_tag.len();
        while after < bytes.len() && bytes[after].is_ascii_whitespace() {
            omitted[after] = true;
            after += 1;
        }
    }
    if require_all_boundaries && found != selected.len() {
        return None;
    }

    let mut normalized = Vec::with_capacity(bytes.len());
    let mut source_boundaries = Vec::with_capacity(bytes.len() + 1);
    source_boundaries.push(0);
    for (index, &byte) in bytes.iter().enumerate() {
        if omitted[index] {
            *source_boundaries.last_mut()? = index + 1;
        } else {
            normalized.push(byte);
            source_boundaries.push(index + 1);
        }
    }

    let Ok(normalized) = String::from_utf8(normalized) else {
        return None;
    };
    Some((normalized, source_boundaries))
}

/// Reconstruct a live continuation from the exact committed token IDs plus
/// the suffix authored by the checkpoint template.
///
/// Generated text is not a lossless token-history format: decoding and then
/// re-encoding the same bytes may choose a different BPE segmentation, and a
/// length-truncated reasoning turn has no closing tag for a template to
/// reproduce. A full structured re-render can therefore describe the same
/// conversation while failing the exact token-prefix check required by live
/// KV reuse.
///
/// To keep the template authoritative, render both the completed history and
/// the full history including the pending user/tool message. Compare the live
/// history in the template's logical placeholder form and normalize only
/// template-owned reasoning-boundary whitespace, then append the mapped
/// template remainder to the original cached token IDs. Any edited or
/// incompatible history fails these checks and returns `None`, making the
/// caller safely cold-replay the complete render.
fn render_live_continuation<B: ChatBackend>(
    backend: &B,
    tokenizer: &crate::tokenizer::Qwen3Tokenizer,
    messages: &[ChatMessage],
    config: &ChatConfig,
    full_tokens: &[u32],
    preserve_thinking: bool,
    prerendered: Option<&crate::engine::prerender::PrerenderedContinuation>,
) -> Result<
    Option<(
        Vec<u32>,
        Option<crate::tokenizer::turn_history::PendingPromptPin>,
    )>,
> {
    if !backend.uses_jinja_continuation() {
        return Ok(None);
    }
    let Some((_pending, completed_history)) = messages.split_last() else {
        return Ok(None);
    };
    let cached_tokens = backend.cached_token_history();
    if completed_history.is_empty() || cached_tokens.is_empty() {
        return Ok(None);
    }
    if !live_history_media_matches(backend, completed_history) {
        return Ok(None);
    }

    let cached_comparison_tokens = backend.template_history_comparison_tokens(cached_tokens);
    let cached_text = tokenizer.decode_sync(&cached_comparison_tokens, false)?;
    let close_tag = B::REASONING_CLOSE_TAG;

    let (
        owned_full_text,
        owned_boundaries,
        owned_ordinals,
        owned_completed_comparison,
        owned_full_comparison,
        owned_full_source_boundaries,
    );
    let (
        full_text,
        reasoning_boundaries,
        reasoning_boundary_ordinals,
        completed_comparison_text,
        full_comparison_text,
        full_source_boundaries,
    ): (
        &str,
        &[StructuredReasoningBoundary],
        &[usize],
        &str,
        &str,
        &[usize],
    ) = if let Some(pre) = prerendered {
        (
            &pre.full_text,
            &pre.reasoning_boundaries,
            &pre.reasoning_boundary_ordinals,
            &pre.completed_comparison_text,
            &pre.full_comparison_text,
            &pre.full_source_boundaries,
        )
    } else {
        let completed_tokens = tokenizer.apply_chat_template_with_config(
            completed_history,
            false,
            config,
            preserve_thinking,
        )?;
        let completed_text = tokenizer.decode_sync(&completed_tokens, false)?;
        owned_full_text = tokenizer.decode_sync(full_tokens, false)?;
        let Some(boundaries) = structured_reasoning_boundary_ordinals(
            tokenizer,
            completed_history,
            config,
            close_tag,
            preserve_thinking,
        )?
        else {
            return Ok(None);
        };
        owned_boundaries = boundaries;
        owned_ordinals = owned_boundaries
            .iter()
            .map(|boundary| boundary.ordinal)
            .collect::<Vec<_>>();
        let Some((completed_comp, _)) =
            normalize_reasoning_boundaries(&completed_text, &owned_ordinals, true, close_tag)
        else {
            return Ok(None);
        };
        owned_completed_comparison = completed_comp;
        let Some((full_comp, full_src)) =
            normalize_reasoning_boundaries(&owned_full_text, &owned_ordinals, true, close_tag)
        else {
            return Ok(None);
        };
        owned_full_comparison = full_comp;
        owned_full_source_boundaries = full_src;
        (
            &owned_full_text,
            &owned_boundaries,
            &owned_ordinals,
            &owned_completed_comparison,
            &owned_full_comparison,
            &owned_full_source_boundaries,
        )
    };

    if !cached_structured_reasoning_matches(&cached_text, reasoning_boundaries, close_tag) {
        return Ok(None);
    }
    let Some((cached_comparison_text, _)) =
        normalize_reasoning_boundaries(&cached_text, reasoning_boundary_ordinals, false, close_tag)
    else {
        return Ok(None);
    };

    if !completed_comparison_text.starts_with(&cached_comparison_text)
        || !full_comparison_text.starts_with(completed_comparison_text)
    {
        return Ok(None);
    }

    let suffix_start = full_source_boundaries[cached_comparison_text.len()];
    let suffix_text = &full_text[suffix_start..];
    let suffix_tokens = tokenizer.encode_sync(suffix_text, Some(false))?;
    let mut continuation = Vec::with_capacity(cached_tokens.len() + suffix_tokens.len());
    continuation.extend_from_slice(cached_tokens);
    continuation.extend_from_slice(&suffix_tokens);

    // Tokenizer decoders can normalize byte sequences. Only use the splice
    // when the combined IDs still decode to the same logical placeholder and
    // reasoning-boundary form as the full template render; otherwise fall
    // back to the ordinary cold replay.
    let continuation_comparison_tokens = backend.template_history_comparison_tokens(&continuation);
    let continuation_text = tokenizer.decode_sync(&continuation_comparison_tokens, false)?;
    let Some((continuation_comparison_text, _)) = normalize_reasoning_boundaries(
        &continuation_text,
        reasoning_boundary_ordinals,
        true,
        close_tag,
    ) else {
        return Ok(None);
    };
    if continuation_comparison_text != full_comparison_text {
        return Ok(None);
    }

    let continuation_pin = if preserve_thinking {
        tokenizer.register_and_pin_continuation_prompt(
            crate::engine::params::cache_salt(config.cache_salt.as_deref()),
            full_tokens,
            &cached_comparison_tokens,
            suffix_text,
            &suffix_tokens,
            &continuation_comparison_tokens,
        )
    } else {
        None
    };

    Ok(Some((continuation, continuation_pin)))
}

// =====================================================================
// The turn core
// =====================================================================

/// `streaming` is the turn's sink fact, carried into [`TurnRequest`] so the
/// planner and the scheduler's lane gate answer "will this turn speculate?"
/// from the same inputs.
pub fn admit_paged_turn<B: ChatBackend>(
    backend: &mut B,
    messages: Vec<ChatMessage>,
    config: ChatConfig,
    turn_kind: TurnKind,
    streaming: bool,
) -> Result<AdmittedPagedTurn> {
    admit_paged_turn_ref(backend, &messages, config, turn_kind, streaming)
}

/// Borrowed-messages form of [`admit_paged_turn`] so the scheduler can retain
/// original image-bearing messages for zero-copy exclusive fallback without
/// duplicating raw image buffers.
pub(crate) fn admit_paged_turn_ref<B: ChatBackend>(
    backend: &mut B,
    messages: &[ChatMessage],
    config: ChatConfig,
    turn_kind: TurnKind,
    streaming: bool,
) -> Result<AdmittedPagedTurn> {
    admit_paged_turn_ref_with_prerendered(backend, messages, config, turn_kind, streaming, None)
}

/// Borrowed-messages form of [`admit_paged_turn`] that optionally consumes an
/// off-GPU-thread [`crate::engine::prerender::PrerenderedPrompt`].
pub(crate) fn admit_paged_turn_ref_with_prerendered<B: ChatBackend>(
    backend: &mut B,
    messages: &[ChatMessage],
    config: ChatConfig,
    turn_kind: TurnKind,
    streaming: bool,
    prerendered: Option<Box<crate::engine::prerender::PrerenderedPrompt>>,
) -> Result<AdmittedPagedTurn> {
    let setup = AdmissionSetup::resolve(backend, &config)?;
    let execution = backend.execution_plan();
    let admitted_media = execution.media.admitted();

    let pending_messages = match turn_kind {
        TurnKind::Start => messages,
        TurnKind::Continue => messages.last().map(std::slice::from_ref).unwrap_or(&[]),
    };
    let pending_media = media_capabilities_from_messages(pending_messages);
    if pending_media.images && turn_kind == TurnKind::Continue {
        return Err(Error::from_reason(format!(
            "{IMAGE_CHANGE_RESTART_PREFIX} continuation messages cannot replace the media held by the live session",
        )));
    }
    if pending_media.images && !admitted_media.images {
        return Err(Error::from_reason(format!(
            "{IMAGE_CHANGE_RESTART_PREFIX} this model is text-only; image messages are not supported",
        )));
    }
    if pending_media.audio && turn_kind == TurnKind::Continue {
        return Err(Error::from_reason(format!(
            "{IMAGE_CHANGE_RESTART_PREFIX} continuation messages cannot replace the media held by the live session",
        )));
    }
    if pending_media.audio && !admitted_media.audio {
        return Err(Error::from_reason(format!(
            "{IMAGE_CHANGE_RESTART_PREFIX} this model has no audio support; audio messages are not supported",
        )));
    }

    let usable_prerendered = prerendered.filter(|pre| {
        Arc::ptr_eq(&setup.tokenizer, &pre.tokenizer)
            && setup.tokenizer.turn_history_generation() == pre.turn_history_gen
    });
    let (full_tokens, mut prefix_breakpoints, prompt_parts, pre_continuation, pre_pin) =
        if let Some(pre) = usable_prerendered {
            backend.accept_prerendered_prompt(&setup.tokenizer, &pre.full_tokens)?;
            (
                pre.full_tokens,
                pre.prefix_breakpoints,
                pre.prompt_parts,
                pre.continuation,
                pre.pending_pin,
            )
        } else {
            let (tokens, breakpoints, parts) = backend.render_prompt_counted(
                &setup.tokenizer,
                messages,
                &config,
                SESSION_PRESERVE_THINKING,
            )?;
            (tokens, breakpoints, parts, None, None)
        };
    let live_continuation = if turn_kind == TurnKind::Continue {
        render_live_continuation(
            backend,
            &setup.tokenizer,
            messages,
            &config,
            &full_tokens,
            SESSION_PRESERVE_THINKING,
            pre_continuation.as_ref(),
        )?
    } else {
        None
    };
    let (tokens, is_delta, turn_history_pin) = match live_continuation {
        Some((continuation, continuation_pin)) => (continuation, true, continuation_pin),
        None => {
            let pin = pre_pin.or_else(|| {
                setup
                    .tokenizer
                    .pin_pending_prompt(setup.params.cache_salt, &full_tokens)
            });
            (full_tokens, false, pin)
        }
    };
    let prompt_parts = prompt_parts.filter(|_| !is_delta);
    if crate::inference_trace::enabled() {
        use sha2::{Digest, Sha256};
        let mut digest = Sha256::new();
        #[cfg(target_endian = "little")]
        {
            let slice: &[u32] = &tokens;
            // SAFETY: `u32` has no padding bytes and on little-endian targets
            // its in-memory layout equals `token.to_le_bytes()`.
            let bytes = unsafe {
                std::slice::from_raw_parts(
                    slice.as_ptr().cast::<u8>(),
                    std::mem::size_of_val(slice),
                )
            };
            digest.update(bytes);
        }
        #[cfg(not(target_endian = "little"))]
        {
            for token in &tokens {
                digest.update(token.to_le_bytes());
            }
        }
        let digest = digest
            .finalize()
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect::<String>();
        crate::inference_trace::write(format_args!(
            "[MLX_TRACE] admitted_prompt is_delta={is_delta} tokens={} sha256={digest}",
            tokens.len(),
        ));
    }
    let images = if is_delta {
        Vec::new()
    } else if messages_have_images(messages) {
        if !admitted_media.images {
            return Err(Error::from_reason(format!(
                "{IMAGE_CHANGE_RESTART_PREFIX} this model is text-only; image messages are not supported",
            )));
        }
        backend.validate_image_messages_budget(messages)?;
        extract_images_from_messages(messages)
    } else {
        Vec::new()
    };
    let audio = if is_delta {
        Vec::new()
    } else if messages_have_audio(messages) {
        if !admitted_media.audio {
            return Err(Error::from_reason(format!(
                "{IMAGE_CHANGE_RESTART_PREFIX} this model has no audio support; audio messages are not supported",
            )));
        }
        extract_audio_from_messages(messages)
    } else {
        Vec::new()
    };
    if is_delta || !images.is_empty() || !audio.is_empty() {
        prefix_breakpoints.clear();
    }
    let input_media = MediaInputs {
        images: &images,
        audio: &audio,
    }
    .capabilities();
    let context_media = if is_delta {
        backend.session_media()
    } else {
        MediaCapabilities::NONE
    };
    let plan = TurnPlan::resolve(
        execution,
        TurnRequest {
            is_delta,
            input_media,
            context_media,
            speculative_requested: setup.params.enable_mtp,
            streaming,
        },
    );
    let mut admitted = setup.admitted(
        config,
        tokens,
        prefix_breakpoints,
        images,
        audio,
        plan,
        turn_history_pin,
    );
    admitted.prompt_parts = prompt_parts;
    Ok(admitted)
}

/// [`admit_paged_turn`] for a turn whose tokens are given: no render, no
/// media, a fresh (non-delta) prompt on a sync reply.
pub(crate) fn admit_tokens<B: ChatBackend>(
    backend: &mut B,
    tokens: Vec<u32>,
    config: ChatConfig,
) -> Result<AdmittedPagedTurn> {
    let setup = AdmissionSetup::resolve(backend, &config)?;
    let plan = TurnPlan::resolve(
        backend.execution_plan(),
        TurnRequest {
            is_delta: false,
            input_media: MediaCapabilities::NONE,
            context_media: MediaCapabilities::NONE,
            speculative_requested: setup.params.enable_mtp,
            streaming: false,
        },
    );
    Ok(setup.admitted(
        config,
        tokens,
        Vec::new(),
        Vec::new(),
        Vec::new(),
        plan,
        None,
    ))
}

/// What a turn resolves from its config before its prompt.
struct AdmissionSetup {
    tokenizer: Arc<crate::tokenizer::Qwen3Tokenizer>,
    eos_id: u32,
    close: ThinkEndResolution,
    params: ChatParams,
    thinking: ThinkingSetup,
    template_thinking_enabled: bool,
}

impl AdmissionSetup {
    fn resolve<B: ChatBackend>(backend: &mut B, config: &ChatConfig) -> Result<Self> {
        let tokenizer = backend.tokenizer()?;
        let eos_id = backend.session_eos_id(&tokenizer)?;
        // Per-turn reasoning close token — the default hook answers the
        // tokenizer-global `</think>`; K2-Horizon's override resolves the
        // effort-dependent `</ifm|think*>` variant.
        let close = backend.think_end_for_turn(config, &tokenizer);
        let params = backend.resolve_params(config);
        let template_thinking_enabled = backend.public_thinking_enabled(config);
        backend.set_cache_owner_id(
            &params.cache_owner_id,
            params.cache_root_owner_id.as_deref(),
        );
        let thinking = backend.thinking_setup(config);
        Ok(Self {
            tokenizer,
            eos_id,
            close,
            params,
            thinking,
            template_thinking_enabled,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn admitted(
        self,
        config: ChatConfig,
        tokens: Vec<u32>,
        prefix_breakpoints: Vec<u32>,
        images: Vec<Vec<u8>>,
        audio: Vec<Vec<u8>>,
        plan: TurnPlan,
        turn_history_pin: Option<crate::tokenizer::turn_history::PendingPromptPin>,
    ) -> AdmittedPagedTurn {
        AdmittedPagedTurn {
            tokenizer: self.tokenizer,
            eos_id: self.eos_id,
            close: self.close,
            config,
            params: self.params,
            thinking: self.thinking,
            template_thinking_enabled: self.template_thinking_enabled,
            tokens,
            tokens_identity: None,
            prefix_breakpoints,
            images,
            audio,
            plan,
            prompt_parts: None,
            turn_history_pin,
        }
    }
}

/// One chat turn, generic over the backend.
///
/// Returns `Ok(Some(result))` for sync callers; `Ok(None)` when the
/// turn's output was fully delivered through the streaming sink (the
/// generic streaming flow emits the terminal chunk itself and still
/// returns `Ok(None)`; specialized executors signal the same via
/// [`TurnOutput::Streamed`]).
///
/// `turn_cancel` is the whole-turn cooperative cancel flag, populated
/// by BOTH the sync wrappers and the streaming twins (streaming passes
/// the same atomic that backs its [`StreamingHooks::cancelled`], so
/// streaming behavior is byte-identical). It feeds the specialized
/// executors' [`WholeTurnArgs::cancelled`] and the generic decode
/// loop's per-step snapshot ([`DecodeLoopArgs::cancel_flag`]).
fn chat_turn_core<B: ChatBackend>(
    backend: &mut B,
    messages: Vec<ChatMessage>,
    config: ChatConfig,
    turn_kind: TurnKind,
    streaming: Option<StreamingHooks<'_>>,
    turn_cancel: Option<&AtomicBool>,
    prerendered: Option<Box<crate::engine::prerender::PrerenderedPrompt>>,
) -> Result<Option<ChatResult>> {
    let mut admitted = admit_paged_turn_ref_with_prerendered(
        backend,
        &messages,
        config,
        turn_kind,
        streaming.is_some(),
        prerendered,
    )?;
    let prompt_parts = admitted.prompt_parts.take();
    if let Some(progress) = streaming.as_ref().and_then(|hooks| hooks.sink.progress()) {
        progress.set_prompt_parts(prompt_parts.clone());
    }
    let mut out = run_admitted_turn(backend, admitted, streaming, turn_cancel)?;
    if let (Some(result), Some(parts)) = (out.as_mut(), prompt_parts) {
        result.prompt_parts = parts.settle(result.prompt_tokens);
    }
    Ok(out)
}

fn run_admitted_turn<B: ChatBackend>(
    backend: &mut B,
    admitted: AdmittedPagedTurn,
    streaming: Option<StreamingHooks<'_>>,
    turn_cancel: Option<&AtomicBool>,
) -> Result<Option<ChatResult>> {
    let turn_history_pin = admitted.turn_history_pin;
    let tokenizer = admitted.tokenizer;
    let eos_id = admitted.eos_id;
    let close = admitted.close;
    let mut config = admitted.config;
    let mut p = admitted.params;
    let tokens = admitted.tokens;
    let prefix_breakpoints = admitted.prefix_breakpoints;
    if let Some(window) = backend.context_window() {
        let max_output = crate::engine::scheduler::context_output_budget(tokens.len(), window)?;
        p.max_new_tokens = p
            .max_new_tokens
            .min(i32::try_from(max_output).unwrap_or(i32::MAX));
        // The whole-turn cores re-extract their params from the config.
        config.max_new_tokens = Some(p.max_new_tokens);
    }
    let thinking = admitted.thinking;
    let template_thinking_enabled = admitted.template_thinking_enabled;
    let images = admitted.images;
    let audio = admitted.audio;
    let turn_plan = admitted.plan;
    let reuse_cache = p.reuse_cache;
    let report_perf = p.report_performance;
    let max_new_tokens = match backend.context_token_limit() {
        Some(limit) => p
            .max_new_tokens
            .min(i32::try_from((limit + 1).saturating_sub(tokens.len())).unwrap_or(i32::MAX)),
        None => p.max_new_tokens,
    };
    let is_delta = turn_plan.is_delta;

    // --- specialized whole-turn execution ---
    {
        if matches!(turn_plan.path(), TurnPath::Paged | TurnPath::Speculative) {
            backend.set_pending_prefix_breakpoints(
                u32::try_from(tokens.len()).unwrap_or(u32::MAX),
                &prefix_breakpoints,
            );
        }

        // `TurnPlan` keeps current input media, live-context media,
        // paged-attention eligibility, and decoder strategy as independent
        // data. The outer multimodal path depends only on current input; the
        // path is derived only here so a
        // supported combination such as dense Qwen3.5 paged+MTP reaches the
        // paged executor with its speculative decoder choice intact.
        let _pin_scope = crate::tokenizer::turn_history::PendingPinScope::enter(
            &tokenizer,
            turn_history_pin.as_ref(),
        );
        let specialized = match turn_plan.path() {
            TurnPath::Multimodal => {
                let wt_args = WholeTurnArgs {
                    tokens: &tokens,
                    tokenizer: &tokenizer,
                    eos_id,
                    config: &config,
                    params: &p,
                    thinking,
                    plan: turn_plan,
                    sink: streaming.as_ref().map(|s| s.sink),
                    // The whole-turn cancel flag rides for SYNC turns too (H2).
                    // Family cores route on the `(sink, cancelled)` PAIR — a
                    // `(None, Some(_))` turn still takes the sync arm — so
                    // populating this on sink-less turns only arms their decode
                    // polls, never their streaming paths.
                    cancelled: turn_cancel,
                    media: MediaInputs {
                        images: &[],
                        audio: &audio,
                    },
                };
                Some(backend.run_multimodal_turn_owned(wt_args, images))
            }
            TurnPath::Paged | TurnPath::Speculative => {
                let mut wt_args = WholeTurnArgs {
                    tokens: &tokens,
                    tokenizer: &tokenizer,
                    eos_id,
                    config: &config,
                    params: &p,
                    thinking,
                    plan: turn_plan,
                    sink: streaming.as_ref().map(|s| s.sink),
                    cancelled: turn_cancel,
                    media: MediaInputs {
                        images: &images,
                        audio: &audio,
                    },
                };
                match turn_plan.path() {
                    TurnPath::Paged => Some(backend.run_paged_turn(&mut wt_args)),
                    TurnPath::Speculative => Some(backend.run_speculative_turn(&mut wt_args)),
                    _ => unreachable!(),
                }
            }
            TurnPath::Generic => None,
        };
        drop(_pin_scope);
        if let Some(out) = specialized {
            return whole_turn_outcome(out, streaming.is_some());
        }
    }

    // --- generic text-only flow ---
    let generation_start = if report_perf {
        Some(Instant::now())
    } else {
        None
    };
    let mut first_token_instant: Option<Instant> = None;

    // verify_cache_prefix → reset-or-reuse split.
    //
    // `verify_cache_prefix` returns 0 or the full cached length
    // (all-or-nothing contract — see the trait rustdoc). A strict-extend
    // hit (`0 < hit < tokens.len()`) prefills only the tail; everything
    // else — miss AND exact-match — resets and re-prefills the full prompt.
    // Exact-match-as-miss is deliberate: lfm2's short-conv state and
    // qwen3.5's GDN recurrent state have no safe "rewind by one" primitive
    // (lfm2 routes it via its strict `< tokens.len()` check; qwen3.5 via its
    // zero-delta guard).
    //
    // A prior eager-MTP turn that stopped mid-cycle leaves the flat trunk
    // advanced past `cached_token_history` (`flat_caches_desynced`). The
    // GDN recurrent layers can't rewind, so prefix reuse onto that trunk is
    // unsafe; heal by discarding it and re-prefilling the rendered history.
    let desynced = backend.flat_caches_desynced();
    let hit = if desynced {
        0
    } else {
        backend.verify_cache_prefix(&tokens, reuse_cache)
    };
    let (prefill_tokens, cached_prefix_len) = if hit > 0 && hit < tokens.len() {
        tracing::info!(
            "Cache reuse: {} cached tokens, {} new tokens to prefill",
            hit,
            tokens.len() - hit,
        );
        (tokens[hit..].to_vec(), hit)
    } else {
        if let Err(error) = backend.reset_caches(ResetScope::PrefixMiss) {
            return fail_closed_flat_turn(backend, error);
        }
        (tokens.clone(), 0)
    };

    let prompt_token_count = tokens.len();
    let mut token_history: Vec<u32> = tokens.clone();
    let mut generated_tokens: Vec<u32> =
        Vec::with_capacity(generated_capacity_hint(max_new_tokens));
    let mut finish_reason = String::from("length");

    let generation_stream = Stream::generation();
    // `None` skips the WiredLimitContext ENTIRELY (qwen3 creates none —
    // see the `wired_limit_bytes` rustdoc); `Some(bytes)` wires the
    // family's byte budget for the turn.
    let _wired_ctx = backend
        .wired_limit_bytes()
        .map(|bytes| crate::stream::WiredLimitContext::new(bytes, vec![generation_stream]));

    let mut profiler = DecodeProfiler::new(
        backend.profiler_label(is_delta, streaming.is_some()),
        backend.family_name(),
    );
    profiler.set_prompt_tokens(prefill_tokens.len() as u32);
    profiler.snapshot_memory_before();

    let mut reasoning_tracker = ReasoningTracker::from_setup(&thinking, &close);

    // Stop set + streaming-order knob, resolved ONCE per turn.
    let extra_eos_ids = backend.extra_eos_ids();
    let eos_before_emit = backend.eos_before_emit();

    // Streaming decode state — one bundle: the incremental detokenizer
    // (family skip-special hook: ChatML streams `decode_stream(true)`;
    // gemma4 streams `false` so its parser sees the channel/tool-call
    // markers), the streamed-text / reasoning cursors the StreamingCtx
    // borrows, and the per-family emitter. Built only when a sink exists
    // — the emitter hook must not run on sync turns.
    let stream_skip_special = backend.stream_skip_special_tokens();
    let mut turn_streaming = streaming.as_ref().map(|_| {
        TurnStreaming::new(
            backend,
            tokenizer.inner(),
            thinking.enabled,
            stream_skip_special,
        )
    });
    let turn_token_observer = backend.turn_token_observer();

    // From prefill onward, every fallible operation runs inside one error
    // boundary. The temporary closure ensures a decode stepper borrowing the
    // backend is dropped before fail-closed invalidation borrows it again.
    let flat_turn_result: Result<()> = (|| {
        // --- prefill ---
        let progress = streaming.as_ref().and_then(|s| s.sink.progress());
        if let Some(progress) = progress {
            progress.begin_prefill(prefill_tokens.len() as u32, cached_prefix_len as u32);
        }
        profiler.begin_prefill();
        let last_logits = backend.prefill(&prefill_tokens, generation_stream)?;
        profiler.end_prefill();

        // Keep penalties, first-token sampling, eval, and checked sync on
        // `generation_stream` so the sampled token stays on the same stream as
        // prefill (no `Stream G -> Stream 0` cross-stream fence hazard after
        // `lm_head` commits) without altering the outer stream context seen by
        // `backend.prefill`'s own between-chunk hooks. Follow
        // `eval_arrays_with_context` with `synchronize_stream_checked`: MLX's
        // `array::wait()` checks `event().is_signaled()` without
        // `check_error()`, so if a failed Metal command buffer already signaled
        // its event, `array::is_available()` detaches it without throwing;
        // `CommandEncoder::synchronize()` unconditionally runs `error_.check()`
        // so any GPU failure fails closed instead of reading back token 0.
        let y = {
            let _stream_ctx = StreamContext::new(generation_stream);
            // --- first-token sample ---
            let last_logits = apply_all_penalties(last_logits, &token_history, &p)?;
            let last_logits = apply_suppressed_open_token(last_logits, &reasoning_tracker)?;
            let y = crate::sampling::sample(&last_logits, p.sampling_config)?;
            MxArray::eval_arrays_with_context(&[&y], "chat_turn_core: prefill first-token sample")?;
            crate::transformer::paged_kv_cache_adapter::synchronize_stream_checked(
                generation_stream,
                "chat_turn_core: prefill first-token sync",
            )?;
            y
        };
        if let Some(progress) = progress {
            progress.first_token();
        }

        // --- eval caches post-prefill ---
        backend.eval_caches()?;

        if report_perf {
            first_token_instant = Some(Instant::now());
        }

        // --- decode ---
        // The stepper mutably borrows the backend for the whole loop; scope
        // it so `save_cache_state` below can borrow again.
        {
            let turn_setup = TurnSetup {
                params: &p,
                is_delta,
                total_seq_len: tokens.len(),
            };
            let mut step = backend.begin_decode(&turn_setup)?;
            // Decode-path relabel — see
            // `DecodeStep::profiler_relabel`.
            if let Some(label) = step.profiler_relabel() {
                profiler.set_label(label);
            }
            let streaming_ctx = match (streaming.as_ref(), turn_streaming.as_mut()) {
                (Some(s), Some(ts)) => ts.ctx(Some(s.sink), Some(s.cancelled)),
                _ => None,
            };
            run_decode_loop(
                &mut step,
                DecodeLoopArgs {
                    y,
                    params: &p,
                    reasoning_tracker: &mut reasoning_tracker,
                    profiler: &mut profiler,
                    max_new_tokens,
                    eos_id,
                    extra_eos_ids: &extra_eos_ids,
                    eos_before_emit,
                    generated_tokens: &mut generated_tokens,
                    token_history: &mut token_history,
                    finish_reason: &mut finish_reason,
                    first_token_instant: &mut first_token_instant,
                    report_perf,
                    generation_stream,
                    cancel_flag: turn_cancel,
                    turn_token_observer,
                },
                streaming_ctx,
            )?;
            // Record the final committed token's K/V on a LENGTH exit. The
            // shared decode loop's forward gate (`step_idx + 1 < max_new_tokens
            // && !is_terminal`) skips the last token's forward, so a pure-KV
            // flat stepper (qwen3 / gemma4) ends one token SHORTER than the
            // keep-all-on-length history its `save_cache_state` persists; one
            // extra discard-logits forward closes that gap so the saved cache
            // equals the saved history. LENGTH exits ONLY — an EOS / cancel /
            // repetition final token is a boundary marker the next delta
            // re-renders, and `save_cache_state` drops it. Default no-op for
            // lfm2 (conv state can't re-run a forward — it drops-last instead)
            // and any family whose flat stepper doesn't override it; the MTP
            // cores bypass this flow and the paged flow materializes in
            // `run_paged_turn`.
            if finish_reason == "length"
                && let Some(&last_token) = generated_tokens.last()
            {
                step.materialize_final(last_token)?;
            }
            // Fallible post-loop hook. Runs while the stepper (and any guards
            // it holds) is still alive, before `save_cache_state` below.
            step.end_decode()?;
        }
        Ok(())
    })();
    if let Err(error) = flat_turn_result {
        return fail_closed_flat_turn(backend, error);
    }

    // --- save cache state ---
    backend.save_cache_state(SaveStateArgs {
        reuse_cache,
        is_delta,
        has_images: false,
        generated_tokens: &generated_tokens,
        finish_reason: &finish_reason,
        save_tokens: &tokens,
        save_expanded_tokens: None,
        image_cache_key: 0,
    });

    // Drop the desync flag only now that `save_cache_state` has committed
    // `cached_token_history` to match the healed trunk. Clearing earlier
    // (right after the heal prefill) would lose the flag if `begin_decode`,
    // `run_decode_loop`, or `end_decode` returned `Err` — leaving the trunk
    // holding the uncommitted healed prompt while history stayed stale, so
    // the next delta would diverge again. Keeping it set across an abort
    // lets the next turn re-heal. The generic flow is AR-only and never
    // re-sets the flag, so this is the turn's single, final clear.
    if desynced {
        backend.clear_flat_caches_desynced();
    }

    // --- finalize ---
    let performance = if report_perf {
        compute_performance_metrics(
            generation_start,
            first_token_instant,
            prefill_tokens.len(),
            generated_tokens.len(),
        )
        .map(|mut m| {
            // Family perf augmentation (default = fill_mtp_acceptance:
            // MTP acceptance fields + profile_phases when profiling is
            // on).
            backend.augment_performance(&profiler, &mut m);
            m
        })
    } else {
        None
    };
    let reasoning = reasoning_tracker.outcome();

    if let (Some(s), Some(ts)) = (streaming.as_ref(), turn_streaming.as_mut()) {
        // Flush residual buffered bytes from the incremental decode
        // stream (multi-token grapheme tails the DecodeStream held
        // back) through the emitter. The default emitter suppresses when
        // the residual is reasoning text and include_reasoning is off.
        // The decode here uses the SAME skip-special flag as the in-loop
        // DecodeStream so `streamed_text_len` accounting stays consistent
        // (gemma4 decodes raw).
        let full_text = tokenizer
            .decode_sync(&generated_tokens, stream_skip_special)
            .unwrap_or_else(|e| {
                tracing::warn!("Failed to decode generated tokens: {}", e);
                String::new()
            });
        ts.flush_residual(&full_text, p.include_reasoning, s.sink);
    }

    // Family finalize hook. Default = the ChatML `finalize_chat_result`
    // pipeline; gemma4 overrides with its raw decode + output_parser
    // pipeline.
    let pre_finalize_finish_reason = finish_reason.clone();
    let finalized = backend.finalize_turn(FinalizeArgs {
        tokenizer: &tokenizer,
        generated_tokens: &generated_tokens,
        finish_reason,
        think_end_id: close.think_end_id,
        think_end_str: close.think_end_str.as_deref(),
        think_end_extra_ids: &close.think_end_extra_ids,
        performance,
        include_reasoning: p.include_reasoning,
        thinking_enabled: thinking.enabled,
        prompt_tokens: prompt_token_count as u32,
        reasoning,
    });
    let mut result = match finalized {
        Ok(result) => result,
        Err(error) => return fail_closed_flat_turn(backend, error),
    };
    if reuse_cache {
        let logical_prompt = backend.template_history_comparison_tokens(&tokens);
        tokenizer.record_turn_token_history_with_pin(
            p.cache_salt,
            &logical_prompt,
            &generated_tokens,
            &pre_finalize_finish_reason,
            eos_id,
            &extra_eos_ids,
            backend.family_name() == "inkling2",
            crate::tokenizer::turn_history::TurnHistoryPin::from_option(turn_history_pin.as_ref()),
        );
    }
    result.thinking_enabled = template_thinking_enabled;
    // cached_tokens overwrite stays in the session core (AFTER the
    // finalize hook — overrides must not fill it): report the matched
    // prefix length from `verify_cache_prefix`.
    result.cached_tokens = cached_prefix_len as u32;

    if let (Some(s), Some(ts)) = (streaming.as_ref(), turn_streaming.as_mut()) {
        // Terminal done-chunk via the emitter. Family emitters (gemma4)
        // build their own terminal chunk from the finalized result.
        ts.emitter.finish(&result, s.sink);
        return Ok(None);
    }

    Ok(Some(result))
}

#[cfg(test)]
mod continuation_comparison_tests {
    use super::{
        StructuredReasoningBoundary, cached_structured_reasoning_matches,
        locate_structured_reasoning_boundaries, normalize_reasoning_boundaries,
    };
    use crate::engine::backend::REASONING_CLOSE_TAG_DEFAULT as THINK_END;

    /// Gemma4 closes its reasoning channel with this instead of `</think>`.
    const CHANNEL_END: &str = "<channel|>";

    #[test]
    fn reasoning_boundary_normalization_maps_back_to_the_exact_suffix() {
        let cached = "a</think>\n</think>\n\nbody for";
        let full = "a\n</think>\n\n</think>\n\nbody for the<|im_end|>\n";
        let (cached_normalized, _) = normalize_reasoning_boundaries(cached, &[0], true, THINK_END)
            .expect("cached boundary exists");
        let (full_normalized, full_boundaries) =
            normalize_reasoning_boundaries(full, &[0], true, THINK_END)
                .expect("full boundary exists");

        assert!(full_normalized.starts_with(&cached_normalized));
        let suffix_start = full_boundaries[cached_normalized.len()];
        assert_eq!(&full[suffix_start..], " the<|im_end|>\n");
    }

    #[test]
    fn reasoning_boundary_normalization_preserves_ordinary_whitespace() {
        let (single_space, _) = normalize_reasoning_boundaries("hello world", &[], true, THINK_END)
            .expect("no boundaries required");
        let (double_space, _) =
            normalize_reasoning_boundaries("hello  world", &[], true, THINK_END)
                .expect("no boundaries required");
        assert_ne!(single_space, double_space);
    }

    #[test]
    fn reasoning_boundary_normalization_preserves_literal_tags() {
        let text = "user: a </think> b\nassistant: thought \n</think>\n\nanswer";
        let (normalized, _) = normalize_reasoning_boundaries(text, &[1], true, THINK_END)
            .expect("assistant boundary exists");

        assert!(
            normalized.starts_with("user: a </think> b\n"),
            "the unselected literal user tag and its whitespace must remain exact"
        );
        assert!(normalized.ends_with("assistant: thought</think>answer"));
    }

    #[test]
    fn cached_prefix_may_end_before_a_proven_reasoning_boundary() {
        assert_eq!(
            normalize_reasoning_boundaries("assistant: partial thought", &[0], false, THINK_END)
                .map(|(text, _)| text),
            Some("assistant: partial thought".to_string())
        );
        assert!(
            normalize_reasoning_boundaries("assistant: partial thought", &[0], true, THINK_END)
                .is_none(),
            "a complete template render must contain every proven boundary"
        );
    }

    #[test]
    fn structured_reasoning_locator_rejects_unexplained_render_changes() {
        let replacements = vec![(
            "__SENTINEL__".to_string(),
            "private".to_string(),
            "answer".to_string(),
        )];
        assert_eq!(
            locate_structured_reasoning_boundaries(
                "user literal </think>\nassistant private\n</think>\nanswer",
                "user literal </think>\nassistant __SENTINEL__\n</think>\nanswer",
                &replacements,
                THINK_END,
            ),
            Some(vec![40])
        );
        assert_eq!(
            locate_structured_reasoning_boundaries(
                "user edited </think>\nassistant private\n</think>\nanswer",
                "user literal </think>\nassistant __SENTINEL__\n</think>\nanswer",
                &replacements,
                THINK_END,
            ),
            None,
            "any difference outside the structured reasoning substitution fails closed"
        );
    }

    #[test]
    fn cached_reasoning_identity_rejects_message_owned_boundary_whitespace_edits() {
        let cached = "assistant thought</think>\nanswer";
        let exact = StructuredReasoningBoundary {
            ordinal: 0,
            reasoning: "thought".to_string(),
            content: "answer continues beyond the cached prefix".to_string(),
        };
        assert!(cached_structured_reasoning_matches(
            cached,
            &[exact],
            THINK_END
        ));

        let edited_reasoning = StructuredReasoningBoundary {
            ordinal: 0,
            reasoning: "thought ".to_string(),
            content: "answer".to_string(),
        };
        assert!(!cached_structured_reasoning_matches(
            cached,
            &[edited_reasoning],
            THINK_END
        ));

        let edited_content = StructuredReasoningBoundary {
            ordinal: 0,
            reasoning: "thought".to_string(),
            content: " answer".to_string(),
        };
        assert!(!cached_structured_reasoning_matches(
            cached,
            &[edited_content],
            THINK_END
        ));
    }

    /// Gemma4 commits `…is Paris.<channel|>Paris` while its template re-renders
    /// `…is Paris.\n<channel|>Paris`. A `</think>`-only normalizer cannot see
    /// that boundary, so the splice never forms and every reasoning turn ends
    /// the live session. The whole mechanism must therefore key on the family's
    /// own close tag.
    #[test]
    fn gemma4_channel_close_tag_normalizes_its_own_boundary() {
        let cached = "model\n<|channel>thought\nA thought.<channel|>Paris";
        let full = "model\n<|channel>thought\nA thought.\n<channel|>Paris<turn|>\nnext";

        assert!(
            normalize_reasoning_boundaries(cached, &[0], true, THINK_END).is_none(),
            "the `</think>` tag is absent from a Gemma4 render, so a proven boundary cannot resolve"
        );

        let (cached_normalized, _) =
            normalize_reasoning_boundaries(cached, &[0], true, CHANNEL_END)
                .expect("cached channel boundary exists");
        let (full_normalized, full_boundaries) =
            normalize_reasoning_boundaries(full, &[0], true, CHANNEL_END)
                .expect("full channel boundary exists");
        assert!(
            full_normalized.starts_with(&cached_normalized),
            "the template's extra newline before <channel|> must normalize away\n\
             cached: {cached_normalized:?}\nfull:   {full_normalized:?}",
        );
        let suffix_start = full_boundaries[cached_normalized.len()];
        assert_eq!(&full[suffix_start..], "<turn|>\nnext");
    }

    /// The provenance proof and the cached-identity check have to move to the
    /// family tag together: proving the boundary under one tag and normalizing
    /// under another would authorize a splice nothing verified.
    #[test]
    fn gemma4_channel_close_tag_proves_boundary_provenance() {
        let replacements = vec![(
            "__SENTINEL__".to_string(),
            "A thought.".to_string(),
            "Paris".to_string(),
        )];
        let original = "model\n<|channel>thought\nA thought.\n<channel|>Paris";
        let shadow = "model\n<|channel>thought\n__SENTINEL__\n<channel|>Paris";
        assert_eq!(
            locate_structured_reasoning_boundaries(original, shadow, &replacements, THINK_END),
            None,
            "no `</think>` exists in a Gemma4 render",
        );
        assert_eq!(
            locate_structured_reasoning_boundaries(original, shadow, &replacements, CHANNEL_END),
            Some(vec![
                original.find("<channel|>").expect("close tag present")
            ]),
        );

        let boundary = StructuredReasoningBoundary {
            ordinal: 0,
            reasoning: "A thought.".to_string(),
            content: "Paris".to_string(),
        };
        assert!(cached_structured_reasoning_matches(
            "model\n<|channel>thought\nA thought.<channel|>Paris",
            &[boundary],
            CHANNEL_END
        ));
    }

    #[test]
    fn flat_session_open_token_honoring_reports_public_thinking_enabled_and_arms_zero_budget_tracker()
     {
        use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
        use std::sync::{Arc, Mutex};

        use napi::bindgen_prelude::Result;

        use crate::array::MxArray;
        use crate::engine::backend::{
            ChatBackend, ChunkSink, DecodeStep, DefaultStreamEmitter, FinalizeArgs, ResetScope,
            SaveStateArgs, StreamEmitter, ThinkEndResolution, TurnSetup,
        };
        use crate::engine::params::ThinkingPolicy;
        use crate::engine::session::{session_start, session_start_stream};
        use crate::engine::types::{ChatConfig, ChatResult, ChatStreamChunk};
        use crate::stream::Stream;
        use crate::tokenizer::{ChatMessage, Qwen3Tokenizer};

        const VOCAB: usize = 16;
        const OPEN: u32 = 8;
        const CLOSE: u32 = 9;
        const ANSWER: u32 = 10;
        const EOS: u32 = 15;

        fn tiny_tokenizer() -> Arc<Qwen3Tokenizer> {
            static SEQ: AtomicUsize = AtomicUsize::new(0);
            let json = r#"{
                "version": "1.0",
                "truncation": null,
                "padding": null,
                "added_tokens": [],
                "normalizer": null,
                "pre_tokenizer": null,
                "post_processor": null,
                "decoder": null,
                "model": {
                    "type": "WordLevel",
                    "vocab": {
                        "t0": 0, "t1": 1, "t2": 2, "t3": 3,
                        "t4": 4, "t5": 5, "t6": 6, "t7": 7,
                        "<open>": 8, "<close>": 9, "ok": 10, "t11": 11,
                        "t12": 12, "t13": 13, "t14": 14, "<eos>": 15
                    },
                    "unk_token": "t0"
                }
            }"#;
            let dir = std::env::temp_dir().join(format!(
                "mlx-node-flat-session-think-tok-{}-{}",
                std::process::id(),
                SEQ.fetch_add(1, Ordering::Relaxed),
            ));
            std::fs::create_dir_all(&dir).expect("fixture dir");
            let path = dir.join("tokenizer.json");
            std::fs::write(&path, json).expect("fixture write");
            let tok = Qwen3Tokenizer::from_file(&path).expect("fixture tokenizer");
            let _ = std::fs::remove_dir_all(&dir);
            Arc::new(tok)
        }

        fn ranked_1d(first: u32, second: u32) -> MxArray {
            let mut v = vec![-100.0f32; VOCAB];
            v[first as usize] = 100.0;
            v[second as usize] = 50.0;
            MxArray::from_float32(&v, &[VOCAB as i64]).unwrap()
        }

        struct Sink {
            chunks: Mutex<Vec<ChatStreamChunk>>,
        }
        impl ChunkSink for Sink {
            fn send(&self, item: Result<ChatStreamChunk>) {
                if let Ok(chunk) = item {
                    self.chunks.lock().unwrap().push(chunk);
                }
            }
        }

        struct ScriptDecode {
            tokens: Vec<(u32, u32)>,
            cursor: usize,
            supports_pipeline: bool,
            lazy_forward_calls: Arc<AtomicUsize>,
        }
        impl DecodeStep for ScriptDecode {
            fn forward(&mut self, _input_ids: &MxArray) -> Result<(MxArray, bool)> {
                let (first, second) = self
                    .tokens
                    .get(self.cursor)
                    .copied()
                    .unwrap_or((EOS, ANSWER));
                self.cursor += 1;
                Ok((ranked_1d(first, second), false))
            }
            fn supports_token_pipeline(&self) -> bool {
                self.supports_pipeline
            }
            fn forward_with_lazy_token(&mut self, input_ids: &MxArray) -> Result<(MxArray, bool)> {
                self.lazy_forward_calls.fetch_add(1, Ordering::Relaxed);
                self.forward(input_ids)
            }
            fn commit_lazy_token(&mut self, _token_id: u32) -> Result<()> {
                Ok(())
            }
            fn rollback_lazy_step(&mut self) -> Result<()> {
                Ok(())
            }
        }

        struct MockOpenTokenFlatArBackend {
            tok: Arc<Qwen3Tokenizer>,
            first_pair: (u32, u32),
            decode_pairs: Vec<(u32, u32)>,
            supports_pipeline: bool,
            lazy_forward_calls: Arc<AtomicUsize>,
            captured_generated: Arc<Mutex<Vec<u32>>>,
        }

        impl ChatBackend for MockOpenTokenFlatArBackend {
            type Decode<'a>
                = ScriptDecode
            where
                Self: 'a;

            fn tokenizer(&self) -> Result<Arc<Qwen3Tokenizer>> {
                Ok(self.tok.clone())
            }
            fn family_name(&self) -> &'static str {
                "inkling2_flat_ar_mock"
            }
            fn session_eos_id(&self, _tok: &Qwen3Tokenizer) -> Result<u32> {
                Ok(EOS)
            }
            fn policy(&self) -> ThinkingPolicy {
                ThinkingPolicy::OpenTokenHonoring
            }
            fn think_end_for_turn(
                &self,
                _config: &ChatConfig,
                _tok: &Qwen3Tokenizer,
            ) -> ThinkEndResolution {
                ThinkEndResolution::with_open_token(OPEN, Arc::from([CLOSE]))
            }
            fn render_prompt(
                &self,
                _tok: &Qwen3Tokenizer,
                _messages: &[ChatMessage],
                _config: &ChatConfig,
                _preserve_thinking: bool,
            ) -> Result<Vec<u32>> {
                Ok(vec![1, 2])
            }
            fn cached_token_history(&self) -> &[u32] {
                &[]
            }
            fn reset_caches(&mut self, _scope: ResetScope) -> Result<()> {
                Ok(())
            }
            fn verify_cache_prefix(&self, _tokens: &[u32], _reuse_cache: bool) -> usize {
                0
            }
            fn save_cache_state(&mut self, _args: SaveStateArgs<'_>) {}
            fn eval_caches(&self) -> Result<()> {
                Ok(())
            }
            fn prefill(&mut self, _tokens: &[u32], _stream: Stream) -> Result<MxArray> {
                Ok(ranked_1d(self.first_pair.0, self.first_pair.1))
            }
            fn begin_decode(&mut self, _turn: &TurnSetup<'_>) -> Result<Self::Decode<'_>> {
                Ok(ScriptDecode {
                    tokens: self.decode_pairs.clone(),
                    cursor: 0,
                    supports_pipeline: self.supports_pipeline,
                    lazy_forward_calls: self.lazy_forward_calls.clone(),
                })
            }
            fn stream_emitter(&self) -> Box<dyn StreamEmitter> {
                Box::new(DefaultStreamEmitter)
            }
            fn finalize_turn(&self, args: FinalizeArgs<'_>) -> Result<ChatResult> {
                *self.captured_generated.lock().unwrap() = args.generated_tokens.to_vec();
                Ok(ChatResult {
                    text: "ok".to_string(),
                    tool_calls: Vec::new(),
                    thinking: None,
                    thinking_enabled: args.thinking_enabled,
                    num_tokens: args.generated_tokens.len() as u32,
                    prompt_tokens: args.prompt_tokens,
                    reasoning_tokens: args.reasoning.tokens,
                    reasoning_close: args.reasoning.close_name(),
                    reasoning_cut_at: args.reasoning.cut_at,
                    reasoning_cycle_period: args.reasoning.cycle_period,
                    reasoning_stray_closes: args.reasoning.reported_stray_closes(),
                    finish_reason: args.finish_reason,
                    raw_text: String::new(),
                    public_raw_text: None,
                    cached_tokens: 0,
                    performance: None,
                    prompt_parts: None,
                })
            }
        }

        let tok = tiny_tokenizer();
        let make_msg = || {
            vec![ChatMessage {
                role: "user".to_string(),
                content: "hi".to_string(),
                tool_calls: None,
                tool_call_id: None,
                is_error: None,
                reasoning_content: None,
                thinking_enabled: None,
                images: None,
                audio: None,
            }]
        };

        for (effort, expected_public, expect_zero_budget) in [
            (Some("none"), false, true),
            (Some("0"), false, true),
            (Some("0.0"), false, true),
            (Some("-0.0"), false, true),
            (Some("low"), true, false),
            (None, true, false),
        ] {
            for supports_pipeline in [false, true] {
                let cfg = ChatConfig {
                    max_new_tokens: Some(4),
                    temperature: Some(0.0),
                    top_k: Some(0),
                    top_p: Some(1.0),
                    min_p: Some(0.0),
                    max_consecutive_tokens: Some(0),
                    max_ngram_repeats: Some(0),
                    reasoning_effort: effort.map(str::to_string),
                    ..ChatConfig::default()
                };
                let lazy_forward_calls = Arc::new(AtomicUsize::new(0));
                let captured_generated = Arc::new(Mutex::new(Vec::new()));
                let mut backend = MockOpenTokenFlatArBackend {
                    tok: tok.clone(),
                    first_pair: if expect_zero_budget {
                        (OPEN, ANSWER)
                    } else {
                        (ANSWER, OPEN)
                    },
                    decode_pairs: if expect_zero_budget {
                        vec![(OPEN, ANSWER), (OPEN, EOS)]
                    } else {
                        vec![(ANSWER, OPEN), (EOS, OPEN)]
                    },
                    supports_pipeline,
                    lazy_forward_calls: lazy_forward_calls.clone(),
                    captured_generated: captured_generated.clone(),
                };
                let cancel = Arc::new(AtomicBool::new(false));

                // Sync flat AR session turn
                let res = session_start(&mut backend, make_msg(), cfg.clone(), &cancel)
                    .expect("flat AR sync turn");
                assert_eq!(
                    res.thinking_enabled, expected_public,
                    "flat AR sync thinking_enabled mismatch for effort={effort:?}"
                );
                let sync_generated = captured_generated.lock().unwrap().clone();
                assert_eq!(
                    sync_generated,
                    vec![ANSWER, ANSWER, EOS],
                    "flat AR sync tokens mismatch for effort={effort:?}, supports_pipeline={supports_pipeline}"
                );
                if expect_zero_budget {
                    assert!(!sync_generated.contains(&OPEN));
                    assert!(!sync_generated.contains(&CLOSE));
                    assert_eq!(res.reasoning_tokens, 0);
                    assert_eq!(res.reasoning_close.as_deref(), None);
                    assert_eq!(res.reasoning_cut_at, None);
                    assert_eq!(
                        lazy_forward_calls.load(Ordering::Relaxed),
                        0,
                        "zero-budget open-token suppression must disable lazy lookahead"
                    );
                }

                // Streaming flat AR session turn
                lazy_forward_calls.store(0, Ordering::Relaxed);
                let sink = Sink {
                    chunks: Mutex::new(Vec::new()),
                };
                session_start_stream(&mut backend, make_msg(), cfg, &sink, &cancel);
                let chunks = sink.chunks.lock().unwrap();
                let done = chunks.iter().find(|c| c.done).expect("terminal chunk");
                assert_eq!(
                    done.thinking_enabled,
                    Some(expected_public),
                    "flat AR streaming terminal thinking_enabled mismatch for effort={effort:?}"
                );
                let stream_generated = captured_generated.lock().unwrap().clone();
                assert_eq!(
                    stream_generated,
                    vec![ANSWER, ANSWER, EOS],
                    "flat AR stream tokens mismatch for effort={effort:?}, supports_pipeline={supports_pipeline}"
                );
                if expect_zero_budget {
                    assert!(!stream_generated.contains(&OPEN));
                    assert!(!stream_generated.contains(&CLOSE));
                    assert_eq!(done.reasoning_close.as_deref(), None);
                    assert_eq!(done.reasoning_cut_at, None);
                    assert_eq!(lazy_forward_calls.load(Ordering::Relaxed), 0);
                }
            }
        }

        // Explicit thinking_token_budget = Some(0) with default reasoning_effort:
        // opener ranked #1 on both prefill and decode must be masked on both
        // serial and pipelined steppers.
        for supports_pipeline in [false, true] {
            let cfg = ChatConfig {
                max_new_tokens: Some(4),
                temperature: Some(0.0),
                top_k: Some(0),
                top_p: Some(1.0),
                min_p: Some(0.0),
                max_consecutive_tokens: Some(0),
                max_ngram_repeats: Some(0),
                thinking_token_budget: Some(0),
                ..ChatConfig::default()
            };
            let lazy_forward_calls = Arc::new(AtomicUsize::new(0));
            let captured_generated = Arc::new(Mutex::new(Vec::new()));
            let mut backend = MockOpenTokenFlatArBackend {
                tok: tok.clone(),
                first_pair: (OPEN, ANSWER),
                decode_pairs: vec![(OPEN, ANSWER), (OPEN, EOS)],
                supports_pipeline,
                lazy_forward_calls: lazy_forward_calls.clone(),
                captured_generated: captured_generated.clone(),
            };
            let cancel = Arc::new(AtomicBool::new(false));
            let res = session_start(&mut backend, make_msg(), cfg, &cancel)
                .expect("flat AR budget=0 sync turn");
            let generated = captured_generated.lock().unwrap().clone();
            assert_eq!(generated, vec![ANSWER, ANSWER, EOS]);
            assert!(!generated.contains(&OPEN));
            assert!(!generated.contains(&CLOSE));
            assert!(!res.thinking_enabled);
            assert_eq!(res.reasoning_tokens, 0);
            assert_eq!(res.reasoning_close, None);
            assert_eq!(res.reasoning_cut_at, None);
            assert_eq!(lazy_forward_calls.load(Ordering::Relaxed), 0);
        }
    }

    #[test]
    fn chat_turn_core_samples_on_generation_stream_and_fails_closed_on_sync_error() {
        use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
        use std::sync::{Arc, Mutex};

        use napi::bindgen_prelude::Result;

        use crate::array::MxArray;
        use crate::engine::backend::{
            ChatBackend, DecodeStep, DefaultStreamEmitter, FinalizeArgs, ResetScope, SaveStateArgs,
            StreamEmitter, TurnSetup,
        };
        use crate::engine::params::ThinkingPolicy;
        use crate::engine::session::session_start;
        use crate::engine::types::{ChatConfig, ChatResult};
        use crate::stream::{Stream, StreamContext};
        use crate::tokenizer::{ChatMessage, Qwen3Tokenizer};

        const VOCAB: usize = 8;
        const EOS: u32 = 7;

        let stream_id = |s: Stream| (s.inner.index, s.inner.device_type);

        static SEQ: AtomicUsize = AtomicUsize::new(0);
        let json = r#"{
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": [],
            "normalizer": null,
            "pre_tokenizer": null,
            "post_processor": null,
            "decoder": null,
            "model": {
                "type": "WordLevel",
                "vocab": {
                    "t0": 0, "t1": 1, "t2": 2, "t3": 3,
                    "t4": 4, "t5": 5, "t6": 6, "<eos>": 7
                },
                "unk_token": "t0"
            }
        }"#;
        let dir = std::env::temp_dir().join(format!(
            "mlx-node-flat-session-stream-tok-{}-{}",
            std::process::id(),
            SEQ.fetch_add(1, Ordering::Relaxed),
        ));
        std::fs::create_dir_all(&dir).expect("fixture dir");
        let path = dir.join("tokenizer.json");
        std::fs::write(&path, json).expect("fixture write");
        let tok = Arc::new(Qwen3Tokenizer::from_file(&path).expect("fixture tokenizer"));
        let _ = std::fs::remove_dir_all(&dir);

        struct NoopDecode;
        impl DecodeStep for NoopDecode {
            fn forward(&mut self, _input_ids: &MxArray) -> Result<(MxArray, bool)> {
                let mut v = vec![0.0f32; VOCAB];
                v[EOS as usize] = 10.0;
                Ok((MxArray::from_float32(&v, &[1, 1, VOCAB as i64])?, true))
            }
            fn eval_step(&mut self, next_token: &MxArray, _logits: &MxArray, _budget_forced: bool) {
                MxArray::async_eval_arrays(&[next_token]);
            }
        }

        struct StreamCheckBackend {
            tok: Arc<Qwen3Tokenizer>,
            prefill_observed: Arc<Mutex<Option<((i32, i32), (i32, i32))>>>,
            eval_caches_observed: Arc<Mutex<Option<(i32, i32)>>>,
            committed_tokens: Arc<Mutex<Vec<u32>>>,
            error_resets: Arc<Mutex<usize>>,
        }

        impl ChatBackend for StreamCheckBackend {
            type Decode<'a>
                = NoopDecode
            where
                Self: 'a;

            fn tokenizer(&self) -> Result<Arc<Qwen3Tokenizer>> {
                Ok(self.tok.clone())
            }
            fn family_name(&self) -> &'static str {
                "stream_check_mock"
            }
            fn session_eos_id(&self, _tok: &Qwen3Tokenizer) -> Result<u32> {
                Ok(EOS)
            }
            fn policy(&self) -> ThinkingPolicy {
                ThinkingPolicy::None
            }
            fn render_prompt(
                &self,
                _tok: &Qwen3Tokenizer,
                _messages: &[ChatMessage],
                _config: &ChatConfig,
                _preserve_thinking: bool,
            ) -> Result<Vec<u32>> {
                Ok(vec![1, 2])
            }
            fn cached_token_history(&self) -> &[u32] {
                &[]
            }
            fn reset_caches(&mut self, scope: ResetScope) -> Result<()> {
                if scope == ResetScope::Command {
                    *self.error_resets.lock().unwrap() += 1;
                }
                Ok(())
            }
            fn verify_cache_prefix(&self, _tokens: &[u32], _reuse_cache: bool) -> usize {
                0
            }
            fn save_cache_state(&mut self, _args: SaveStateArgs<'_>) {}
            fn eval_caches(&self) -> Result<()> {
                let dev = Stream::generation().device();
                let current = Stream::default(dev);
                *self.eval_caches_observed.lock().unwrap() =
                    Some((current.inner.index, current.inner.device_type));
                Ok(())
            }
            fn prefill(&mut self, _tokens: &[u32], stream: Stream) -> Result<MxArray> {
                let current = Stream::default(stream.device());
                *self.prefill_observed.lock().unwrap() = Some((
                    (current.inner.index, current.inner.device_type),
                    (stream.inner.index, stream.inner.device_type),
                ));
                let _ctx = StreamContext::new(stream);
                let mut v = vec![0.0f32; VOCAB];
                v[EOS as usize] = 10.0;
                MxArray::from_float32(&v, &[VOCAB as i64])?.add_scalar(1.0)
            }
            fn begin_decode(&mut self, _turn: &TurnSetup<'_>) -> Result<Self::Decode<'_>> {
                Ok(NoopDecode)
            }
            fn stream_emitter(&self) -> Box<dyn StreamEmitter> {
                Box::new(DefaultStreamEmitter)
            }
            fn finalize_turn(&self, args: FinalizeArgs<'_>) -> Result<ChatResult> {
                *self.committed_tokens.lock().unwrap() = args.generated_tokens.to_vec();
                Ok(ChatResult {
                    text: "ok".to_string(),
                    tool_calls: Vec::new(),
                    thinking: None,
                    thinking_enabled: args.thinking_enabled,
                    num_tokens: args.generated_tokens.len() as u32,
                    prompt_tokens: args.prompt_tokens,
                    reasoning_tokens: args.reasoning.tokens,
                    reasoning_close: args.reasoning.close_name(),
                    reasoning_cut_at: args.reasoning.cut_at,
                    reasoning_cycle_period: args.reasoning.cycle_period,
                    reasoning_stray_closes: args.reasoning.reported_stray_closes(),
                    finish_reason: args.finish_reason,
                    raw_text: String::new(),
                    public_raw_text: None,
                    cached_tokens: 0,
                    performance: None,
                    prompt_parts: None,
                })
            }
        }

        let generation_stream = Stream::generation();
        let before = stream_id(Stream::default(generation_stream.device()));
        if crate::accelerator::supports_secondary_gpu_streams() {
            assert_ne!(
                before,
                stream_id(generation_stream),
                "expected a distinct generation stream on secondary-stream backends"
            );
        }

        let prefill_observed = Arc::new(Mutex::new(None));
        let eval_caches_observed = Arc::new(Mutex::new(None));
        let committed_tokens = Arc::new(Mutex::new(Vec::new()));
        let error_resets = Arc::new(Mutex::new(0usize));
        let mut backend = StreamCheckBackend {
            tok,
            prefill_observed: prefill_observed.clone(),
            eval_caches_observed: eval_caches_observed.clone(),
            committed_tokens: committed_tokens.clone(),
            error_resets: error_resets.clone(),
        };
        let cfg = ChatConfig {
            max_new_tokens: Some(1),
            temperature: Some(0.0),
            ..ChatConfig::default()
        };
        let make_msg = || {
            vec![ChatMessage {
                role: "user".to_string(),
                content: "hi".to_string(),
                tool_calls: None,
                tool_call_id: None,
                is_error: None,
                reasoning_content: None,
                thinking_enabled: None,
                images: None,
                audio: None,
            }]
        };
        let cancel = Arc::new(AtomicBool::new(false));
        let _ =
            session_start(&mut backend, make_msg(), cfg.clone(), &cancel).expect("session_start");

        let (seen_default, passed_stream) = prefill_observed
            .lock()
            .unwrap()
            .expect("prefill must have been invoked");
        assert_eq!(
            seen_default, before,
            "chat_turn_core must preserve the caller default stream when invoking backend.prefill"
        );
        assert_eq!(
            passed_stream,
            stream_id(generation_stream),
            "chat_turn_core must pass generation_stream to backend.prefill"
        );
        assert_eq!(
            eval_caches_observed.lock().unwrap().expect("eval_caches"),
            before,
            "chat_turn_core must restore default stream before backend.eval_caches"
        );
        assert_eq!(
            stream_id(Stream::default(generation_stream.device())),
            before,
            "chat_turn_core must restore default stream on return"
        );
        assert_eq!(
            *committed_tokens.lock().unwrap(),
            vec![EOS],
            "first-token sample on generation_stream must commit the argmax token (not 0)"
        );
        assert_eq!(*error_resets.lock().unwrap(), 0);

        // Fault-injection: simulate an already-signaled Metal command failure
        // that `array::wait()` missed and that surfaces at the checked
        // generation-stream sync. Must fail closed (Err + ResetScope::Command)
        // and still restore the default stream.
        let _guard = crate::array::fail_native_call_at(
            "chat_turn_core: prefill first-token sync",
            "[METAL] Command buffer execution failed: injected",
        );
        let err = session_start(&mut backend, make_msg(), cfg, &cancel)
            .expect_err("failed first-token sync must fail closed");
        assert!(
            err.to_string().contains("prefill first-token sync"),
            "unexpected error: {err}"
        );
        assert_eq!(
            *error_resets.lock().unwrap(),
            1,
            "failed first-token sync must trigger ResetScope::Command"
        );
        assert_eq!(
            stream_id(Stream::default(generation_stream.device())),
            before,
            "chat_turn_core must restore default stream after error"
        );
    }
}
