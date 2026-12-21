//! Shared chat types used by every model family's chat entry points.
//!
//! Holds the NAPI-exported [`ChatConfig`] / [`ChatResult`] /
//! [`ChatStreamChunk`] request-response types plus the
//! [`ChatStreamHandle`] streaming-cancellation token used by every
//! family chat entry point.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use napi_derive::napi;

use crate::tokenizer::ToolDefinition;
use crate::tools::ToolCallResult;

/// Client/server-provided intra-message prefix breakpoint hint
/// (e.g., Anthropic `cache_control` block end or multi-block leading user
/// message split before the final query block).
#[napi(object)]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PrefixBreakpointHint {
    /// Zero-based index into `messages`.
    pub message_index: u32,
    /// UTF-8 byte offset within `messages[message_index].content`.
    pub byte_offset: u32,
    /// When `Some(true)`, prioritize this hint ahead of ordinary hints when
    /// filling `MAX_PREFIX_BREAKPOINTS` (after structural `BP1`/`BP2`), used
    /// for the final leading-user multi-block split (`<system-reminder>` | query).
    #[napi(ts_type = "boolean | undefined")]
    pub priority: Option<bool>,
}

/// Unified chat configuration shared by all model variants (Qwen3, Qwen3.5, Qwen3.5 MoE).
#[napi(object)]
#[derive(Debug, Clone, Default)]
pub struct ChatConfig {
    /// Security domain for content-addressed paged-KV prefix reuse.
    /// Requests with different values cannot reuse each other's cached
    /// prefixes even when their token sequences are identical. This is
    /// deliberately separate from `cache_owner_id`, which controls logical
    /// session/recurrent-state ownership rather than physical KV sharing.
    #[napi(ts_type = "string | undefined")]
    pub cache_salt: Option<String>,
    /// Internal logical cache owner. The agent provider forwards Pi's stable
    /// session id so model-global GDN sidecars can retain parent and child
    /// branches independently. This does not namespace the physical paged KV
    /// cache; exact token/extra-key hashes remain shareable across owners.
    #[napi(ts_type = "string | undefined")]
    pub cache_owner_id: Option<String>,
    /// Internal top-level owner for the bounded Qwen3.5 GDN sidecar store.
    /// `cache_owner_id` may identify a child Pi session; this separately
    /// identifies the current interactive root so /new and /resume can rotate
    /// the protected branch without changing PagedAttention cache identity.
    #[napi(ts_type = "string | undefined")]
    pub cache_root_owner_id: Option<String>,
    #[napi(ts_type = "number | undefined")]
    pub max_new_tokens: Option<i32>,
    /// Internal provenance flag set by `ChatSession` when `max_new_tokens` was
    /// synthesized from `omittedBudgetIsRestOfWindow` rather than explicitly
    /// requested by the caller.
    #[napi(ts_type = "boolean | undefined")]
    pub max_new_tokens_is_default: Option<bool>,
    #[napi(ts_type = "number | undefined")]
    pub temperature: Option<f64>,
    #[napi(ts_type = "number | undefined")]
    pub top_k: Option<i32>,
    #[napi(ts_type = "number | undefined")]
    pub top_p: Option<f64>,
    #[napi(ts_type = "number | undefined")]
    pub min_p: Option<f64>,
    /// Repetition penalty (1.0 = disabled). Penalizes tokens already in context.
    #[napi(ts_type = "number | undefined")]
    pub repetition_penalty: Option<f64>,
    /// Size of the context window for repetition penalty (default: 256)
    #[napi(ts_type = "number | undefined")]
    pub repetition_context_size: Option<i32>,
    /// Presence penalty (0.0 = disabled). Subtracts a flat penalty from logits of any
    /// token that appeared at least once in context. Matches OpenAI API semantics.
    #[napi(ts_type = "number | undefined")]
    pub presence_penalty: Option<f64>,
    /// Number of recent tokens to consider for presence penalty (default: 20)
    #[napi(ts_type = "number | undefined")]
    pub presence_context_size: Option<i32>,
    /// Frequency penalty (0.0 = disabled). Subtracts penalty * occurrence_count from
    /// logits of each token in context. Matches OpenAI API semantics.
    #[napi(ts_type = "number | undefined")]
    pub frequency_penalty: Option<f64>,
    /// Number of recent tokens to consider for frequency penalty (default: 20)
    #[napi(ts_type = "number | undefined")]
    pub frequency_context_size: Option<i32>,
    /// Max consecutive identical tokens before stopping (default: 0 = disabled; opt in with a positive value)
    #[napi(ts_type = "number | undefined")]
    pub max_consecutive_tokens: Option<i32>,
    /// Max n-gram repetitions before stopping (default: 0 = disabled; opt in with a positive value)
    #[napi(ts_type = "number | undefined")]
    pub max_ngram_repeats: Option<i32>,
    /// Max pattern size for n-gram repetition detection (default: 0 = disabled; opt in with a positive value)
    #[napi(ts_type = "number | undefined")]
    pub ngram_size: Option<i32>,
    #[napi(ts_type = "Array<ToolDefinition>")]
    pub tools: Option<Vec<ToolDefinition>>,
    /// Reasoning effort level. Controls whether the model thinks before answering.
    /// - "none": thinking disabled (template injects closed think block).
    ///   "none" also sets includeReasoning to false by default.
    /// - "minimal" / "low" / "medium" / "high" / "xhigh" / "max": thinking enabled.
    ///   The checkpoint template receives the effort independently from the token cap.
    /// - Not set: thinking enabled (model thinks naturally).
    #[napi(ts_type = "string | undefined")]
    pub reasoning_effort: Option<String>,
    /// Maximum number of thinking tokens before forcing </think>.
    /// When the model has generated this many tokens while in thinking mode,
    /// the next token is forced to be the think_end token. None = unlimited.
    #[napi(ts_type = "number | undefined")]
    pub thinking_token_budget: Option<i32>,
    /// Close the thought when its tokens repeat one cycle exactly: two
    /// periods (up to 2,048 tokens each) over at least 512 tokens lower the
    /// budget to 64 thinking tokens later. Default: false.
    #[napi(ts_type = "boolean | undefined")]
    pub thinking_cycle_guard: Option<bool>,
    /// Plain text a cut thought ends with before the chat template's close,
    /// without the close tag and without special tokens. Unset, empty, or a
    /// text whose end breaks the close rules (the close token last, no other
    /// special token, at most 64 tokens): the template's close alone.
    #[napi(ts_type = "string | undefined")]
    pub thinking_end_text: Option<String>,
    /// Whether to include reasoning/thinking content in the output.
    /// When false, the `thinking` field of ChatResult/ChatStreamChunk will always be None.
    /// Default: true (false when reasoningEffort is "none").
    #[napi(ts_type = "boolean | undefined")]
    pub include_reasoning: Option<bool>,
    /// When true, include performance metrics (TTFT, prefill tok/s, decode tok/s) in the result
    #[napi(ts_type = "boolean | undefined")]
    pub report_performance: Option<bool>,
    /// Opt-in per-request detailed performance profiling (decode phase breakdown,
    /// per-token ITL distribution/stalls, and scheduler TTFT/decode-gap attribution).
    /// Zero overhead when omitted or false; implies `reportPerformance: true` when true.
    #[napi(ts_type = "boolean | undefined")]
    pub perf_metrics: Option<bool>,
    /// Reuse KV cache across chat-session turns for incremental prefill. Default: true.
    /// When true, the model preserves its KV cache after generation. On the next
    /// `chatSessionStart` / `chatSessionContinue` call, it prefix-matches the new
    /// token sequence against the cached tokens and only prefills the delta —
    /// avoiding redundant computation for multi-turn conversations.
    #[napi(ts_type = "boolean | undefined")]
    pub reuse_cache: Option<bool>,
    /// MTP: opt-in flag enabling the Multi-Token Prediction speculative decode
    /// loop (pure-Rust eager; qwen3.5 dense and MoE). Requires the model
    /// checkpoint to carry an MTP head (otherwise silently ignored). Default:
    /// `false`.
    ///
    /// The MTP acceptance gate (`MLX_MTP_ACCEPT_GATE`, default ON) also
    /// applies to explicit requests at fixed depth 1: the model aggregates
    /// first-draft acceptance counts across completed depth-1 turns (history
    /// bounded to roughly the most recent ~512 attempts) and silently runs
    /// plain autoregressive decoding for the next depth-1 turn when an
    /// exact-binomial test at the 5% level shows the aggregate is
    /// inconsistent with the ~0.6 break-even acceptance rate. After 3
    /// consecutive gated turns the gate re-probes with speculation on, and
    /// `resetCaches()` clears the per-model (not per-session) history. The
    /// gate is depth-1-scoped and exempts adaptive-depth turns
    /// (`mtpAdaptiveDepth` and explicit depth > 1 turns are never gated).
    /// Set the env var to `0` / `false` / `off` to bypass the gate and
    /// always run MTP when requested.
    #[napi(ts_type = "boolean | undefined")]
    pub enable_mtp: Option<bool>,
    /// MTP: number of draft tokens per speculative cycle.
    ///
    /// On Qwen3.5 native MTP heads it is clamped to `[1, 5]` by the verify
    /// FFI contract, and when unset native code currently pins depth 1.
    /// When `mtpAdaptiveDepth` is `true`, this value is used as the
    /// throughput-policy seed and the expected-value policy's max depth.
    /// Adaptive depth is opt-in; set `mtpAdaptiveDepth: true` explicitly to
    /// enable it.
    ///
    /// External drafts (`draftModelPath`) resolve the field against their
    /// checkpoint width instead. Families that accept an override read the
    /// RAW config value; the engine's central `[1, 5]` clamp is an MTP-head
    /// contract that does not apply to external drafts:
    /// - Qwen3.8 DFlash2: checkpoint `block_size = 8` contains one target
    ///   anchor plus seven proposals. Always uses the checkpoint's proposal
    ///   width; both this override and `mtpAdaptiveDepth` are ignored.
    /// - DSpark: with both knobs unset, full draft blocks (the checkpoint's
    ///   block size — 7 tokens on `dspark_gemma4_12b_block7`) run behind a
    ///   short target-AR/DSpark break-even calibration. A short generation
    ///   budget that cannot finish calibration retains the fixed-block
    ///   schedule. An explicit
    ///   `mtpDepth` caps and pins the block unless `mtpAdaptiveDepth: true`
    ///   opts the guard back in; explicit `false` disables it.
    /// - Assistant (Google `gemma-4-*-it-assistant`): an unset `mtpDepth`
    ///   drafts 3 tokens per cycle (`ASSISTANT_DEFAULT_DEPTH`), and an
    ///   explicit `mtpDepth` clamps to `[1, 8]` (`ASSISTANT_MAX_DEPTH`).
    /// - Muse-Glimmer DFlash follows DSpark's external-draft rules: unset
    ///   uses the checkpoint block size (16 for Muse-Glimmer-30B), while an
    ///   explicit value clamps to `[1, block_size]` and pins that depth unless
    ///   `mtpAdaptiveDepth: true` explicitly enables the break-even guard.
    ///
    /// `mtpAdaptiveDepth` is ignored for the Gemma4 assistant variant.
    #[napi(ts_type = "number | undefined")]
    pub mtp_depth: Option<i32>,
    /// MTP: when true, the decode loop runs the adaptive
    /// depth policy. Default mode is a per-depth EMA hill-climb plus
    /// DFlash-style 3-state machine `full | reduced | probe`.
    /// `MLX_MTP_ADAPTIVE_DEPTH_MODE=expected-value` instead uses the
    /// MTPLX-style intra-cycle expected-value gate, which deepens toward
    /// `mtpDepth` by default (T=0 byte-parity verified); set
    /// `MLX_MTP_EV_ALLOW_DEEPEN=0` to pin the base depth.
    /// When false, the loop pins `mtpDepth` for every cycle.
    ///
    /// Default: false, except Gemma4 DSpark and Muse-Glimmer DFlash enable the
    /// measured break-even guard when both this field and `mtpDepth` are unset.
    /// Qwen3.8 DFlash2 always uses its checkpoint width and ignores this field.
    /// Other variants honor an explicit value over their family default.
    #[napi(ts_type = "boolean | undefined")]
    pub mtp_adaptive_depth: Option<bool>,
    /// Optional intra-message prefix breakpoint hints (e.g., Anthropic
    /// `cache_control` block ends or multi-block leading user message splits).
    #[napi(ts_type = "PrefixBreakpointHint[] | undefined")]
    pub prefix_breakpoint_hints: Option<Vec<PrefixBreakpointHint>>,
    /// Ordering policy for structured multimodal content parts handed to the
    /// checkpoint chat template (`"textThenMedia"` default, or `"imagesThenText"`
    /// to place image placeholders ahead of user text).
    #[napi(ts_type = "'textThenMedia' | 'imagesThenText' | undefined")]
    pub multimodal_content_order: Option<crate::tokenizer::MultimodalContentOrder>,
    /// Optional per-request max-pixel cap for Qwen3.5-VL image preprocessing
    /// (clamped to `[min_pixels, processor.max_pixels]` when positive).
    #[napi(ts_type = "number | undefined")]
    pub image_max_pixels: Option<u32>,
}

impl ChatConfig {
    /// Caller-specified explicit `max_new_tokens`, returning `None` when
    /// `ChatSession` synthesized `max_new_tokens` from
    /// `omittedBudgetIsRestOfWindow`.
    pub fn explicit_max_new_tokens(&self) -> Option<i32> {
        if self.max_new_tokens_is_default == Some(true) {
            None
        } else {
            self.max_new_tokens
        }
    }
}

/// Unified chat result shared by all model variants (Qwen3, Qwen3.5, Qwen3.5 MoE).
#[napi(object)]
#[derive(Debug, Clone)]
pub struct ChatResult {
    pub text: String,
    pub tool_calls: Vec<ToolCallResult>,
    pub thinking: Option<String>,
    /// Effective `enable_thinking` boolean passed to the model-provided
    /// chat template for this turn. This is replay provenance and is
    /// intentionally distinct from the family's decode-time
    /// [`ThinkingSetup`](crate::engine::ThinkingSetup).
    pub thinking_enabled: bool,
    pub num_tokens: u32,
    pub prompt_tokens: u32,
    pub reasoning_tokens: u32,
    /// How thinking ended: `model` (the model's own close), `budget`,
    /// `cycle` (the cycle guard lowered the budget), `open` (the turn ended
    /// in thinking). Absent when the turn did not start in thinking.
    #[napi(ts_type = "'model' | 'budget' | 'cycle' | 'open' | undefined")]
    pub reasoning_close: Option<String>,
    /// Thinking tokens when a cut began.
    #[napi(ts_type = "number | undefined")]
    pub reasoning_cut_at: Option<u32>,
    /// Period in tokens of the cycle the guard saw.
    #[napi(ts_type = "number | undefined")]
    pub reasoning_cycle_period: Option<u32>,
    /// Close tokens after the thought ended; present with `reasoning_close`.
    #[napi(ts_type = "number | undefined")]
    pub reasoning_stray_closes: Option<u32>,
    pub finish_reason: String,
    pub raw_text: String,
    /// Reasoning-redacted raw output computed from the same token-aware
    /// boundary as `raw_text`. Session wrappers may request full reasoning
    /// internally for deterministic replay, then expose this safe view to a
    /// caller that set `includeReasoning: false`.
    #[napi(ts_type = "string | undefined")]
    pub public_raw_text: Option<String>,
    /// Number of prompt tokens served from the reused KV-cache prefix.
    ///
    /// When the native prefix-cache machinery successfully matches the new
    /// prompt against the cached conversation history (via
    /// `verify_cache_prefix_direct`), only the trailing delta is re-prefilled
    /// and this field reports the length of the reused prefix. `0` when
    /// the cache was missed or disabled and the full prompt had to be
    /// re-prefilled.
    pub cached_tokens: u32,
    /// Performance metrics (present when `reportPerformance: true` in config)
    pub performance: Option<crate::profiling::PerformanceMetrics>,
    /// The prompt's tokens by kind. Absent for a delta prompt and for a
    /// family whose render the count does not cover.
    #[napi(ts_type = "PromptParts | undefined")]
    pub prompt_parts: Option<PromptParts>,
}

/// A turn's prompt tokens by kind, counted at the render. The eight kinds sum
/// to the turn's `prompt_tokens`; template markup counts with its message.
#[napi(object)]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PromptParts {
    pub system: u32,
    /// The tool definitions block the template writes.
    pub tools: u32,
    pub user: u32,
    pub thinking: u32,
    /// Assistant replies and their markup, with `opener`.
    pub text: u32,
    pub tool_calls: u32,
    pub tool_results: u32,
    pub images: u32,
    /// Template tokens after the last message that open the answer.
    pub opener: u32,
    /// One entry per request message, in order; with `tools` and `opener`
    /// they sum to the prompt. Absent when an image expansion spans several
    /// messages.
    pub messages: Option<Vec<PromptMessageTokens>>,
}

/// One request message's share of the prompt.
#[napi(object)]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PromptMessageTokens {
    #[napi(ts_type = "'system' | 'user' | 'assistant' | 'tool'")]
    pub role: String,
    /// Every token of the message, its markup included.
    pub tokens: u32,
    pub thinking: u32,
    pub tool_calls: u32,
    pub images: u32,
}

/// A single chunk emitted during streaming chat generation.
#[napi(object)]
#[derive(Debug, Clone)]
pub struct ChatStreamChunk {
    pub text: String,
    pub done: bool,
    pub finish_reason: Option<String>,
    pub tool_calls: Option<Vec<ToolCallResult>>,
    pub thinking: Option<String>,
    /// Effective template `enable_thinking` value. Present on the terminal
    /// chunk only; incremental text/reasoning chunks leave it unset.
    #[napi(ts_type = "boolean | undefined")]
    pub thinking_enabled: Option<bool>,
    pub num_tokens: Option<u32>,
    pub prompt_tokens: Option<u32>,
    pub reasoning_tokens: Option<u32>,
    /// `ChatResult::reasoning_close`, on the terminal chunk only.
    #[napi(ts_type = "'model' | 'budget' | 'cycle' | 'open' | undefined")]
    pub reasoning_close: Option<String>,
    #[napi(ts_type = "number | undefined")]
    pub reasoning_cut_at: Option<u32>,
    #[napi(ts_type = "number | undefined")]
    pub reasoning_cycle_period: Option<u32>,
    #[napi(ts_type = "number | undefined")]
    pub reasoning_stray_closes: Option<u32>,
    pub raw_text: Option<String>,
    /// Reasoning-redacted counterpart to `raw_text` on terminal chunks.
    #[napi(ts_type = "string | undefined")]
    pub public_raw_text: Option<String>,
    /// Whether terminal `text` is the authoritative parsed assistant content.
    /// Generic emitters set true; Gemma streams visible content exclusively as
    /// deltas and set false so session history commits the accumulated text.
    #[napi(ts_type = "boolean | undefined")]
    pub text_authoritative: Option<bool>,
    /// Number of prompt tokens served from the reused KV-cache prefix on
    /// this turn. Populated on the terminal chunk (`done == true`) only;
    /// `None` on mid-stream delta chunks.
    ///
    /// Zero on a cache miss or disabled reuse; equal to the matched
    /// prefix length on a hit. Mirrors `ChatResult.cached_tokens`
    /// verbatim so session-aware streaming consumers can observe
    /// prefix-cache reuse without round-tripping to the non-streaming
    /// path. Non-terminal chunks always carry `None` — only the
    /// terminal chunk is authoritative.
    #[napi(ts_type = "number | undefined")]
    pub cached_tokens: Option<u32>,
    /// Performance metrics (only present in the final chunk when `reportPerformance: true`)
    pub performance: Option<crate::profiling::PerformanceMetrics>,
    /// `ChatResult::prompt_parts`, on the terminal chunk only.
    #[napi(ts_type = "PromptParts | undefined")]
    pub prompt_parts: Option<PromptParts>,
    /// Whether this delta chunk contains reasoning/thinking content.
    /// true = reasoning (inside <think>...</think>), false = content (after </think>).
    /// Only present on intermediate (non-final) chunks.
    #[napi(ts_type = "boolean | undefined")]
    pub is_reasoning: Option<bool>,
}

impl crate::model_thread::StreamItemBytes for ChatStreamChunk {
    fn stream_item_bytes(&self) -> usize {
        let mut bytes = self.text.len();
        if let Some(thinking) = &self.thinking {
            bytes = bytes.saturating_add(thinking.len());
        }
        if let Some(raw_text) = &self.raw_text {
            bytes = bytes.saturating_add(raw_text.len());
        }
        if let Some(public_raw_text) = &self.public_raw_text {
            bytes = bytes.saturating_add(public_raw_text.len());
        }
        if let Some(finish_reason) = &self.finish_reason {
            bytes = bytes.saturating_add(finish_reason.len());
        }
        if let Some(tool_calls) = &self.tool_calls {
            for call in tool_calls {
                bytes = bytes.saturating_add(call.name.len() + call.raw_content.len());
            }
        }
        bytes
    }
}

/// Handle returned by the streaming chat-session entry points
/// (`chat_stream_session_start`, `chat_stream_session_continue`,
/// `chat_stream_session_continue_tool`) to control an in-progress
/// streaming generation.
#[napi]
pub struct ChatStreamHandle {
    pub(crate) cancelled: Arc<AtomicBool>,
    pub(crate) stop: Arc<AtomicBool>,
    #[napi(skip)]
    pub progress: Arc<crate::engine::progress::TurnProgress>,
    pub(crate) flow_control: Arc<crate::engine::napi_glue::StreamFlowControl>,
}

#[napi]
impl ChatStreamHandle {
    #[napi]
    pub fn cancel(&self) {
        self.cancelled.store(true, Ordering::Release);
        self.flow_control.wake_all();
    }

    /// Splash `RuntimeCall.stop` / `Engine::stop`: the turn ends at the step
    /// it is running, like a cancel, and finishes as a completion (`"stop"`)
    /// when it generated tokens. The stop bit is stored before the cancel
    /// flag the decode loops read.
    #[napi]
    pub fn stop(&self) {
        self.stop.store(true, Ordering::Relaxed);
        self.cancelled.store(true, Ordering::Release);
        self.flow_control.wake_all();
    }

    /// Enable pull-based credit flow control between the JS async generator
    /// and the Tokio-to-NAPI forwarding pump. Until called, legacy direct NAPI
    /// consumers keep unbounded credit so they never stall waiting for acks.
    #[napi]
    pub fn enable_flow_control(&self, window: u32) {
        self.flow_control.enable(window as usize);
    }

    /// Return `count` event credits after the JS consumer finishes yielding
    /// delta events, waking the forwarding pump if it was paused on backpressure.
    #[napi]
    pub fn ack_events(&self, count: u32) {
        self.flow_control.ack(count as usize);
    }

    /// Snapshot of the turn's prefill/decode progress.
    #[napi]
    pub fn progress(&self) -> ChatStreamProgress {
        self.progress.snapshot()
    }
}

/// Point-in-time progress of one streaming turn, read from
/// [`ChatStreamHandle::progress`]. A field is absent while it is unknown.
#[napi(object)]
#[derive(Debug, Clone, PartialEq)]
pub struct ChatStreamProgress {
    /// Before the prefill: `queued` while the model thread runs other work,
    /// `slot` while the scheduler cannot start the turn for lanes or memory,
    /// `prepare` while the thread prepares it (render, prefix match, cache
    /// restore). Then `prefill`, `decode` from the first sampled token,
    /// `done` after the terminal chunk or error. Never moves back from
    /// `prefill`.
    #[napi(ts_type = "'queued' | 'slot' | 'prepare' | 'prefill' | 'decode' | 'done'")]
    pub phase: String,
    /// Why `phase` is `slot`: `'exclusive'` while an exclusive barrier turn
    /// drains active lanes, `'coalesce'` when parked behind a shared-prefix
    /// leader, `'prefill_order'` when gated by measured prefill admission
    /// order, `'memory'` when deferred on KV/state capacity or preemption,
    /// or `'lane'` when waiting for a free lane or held turn.
    #[napi(ts_type = "'exclusive' | 'coalesce' | 'prefill_order' | 'memory' | 'lane' | undefined")]
    pub slot_reason: Option<String>,
    /// The last non-`none` slot reason observed for this turn; retained after
    /// the turn leaves `slot`. `slot_reason` remains the live reason while
    /// `phase == 'slot'`.
    #[napi(ts_type = "'exclusive' | 'coalesce' | 'prefill_order' | 'memory' | 'lane' | undefined")]
    pub last_slot_reason: Option<String>,
    /// Milliseconds from the request's creation to the model thread taking
    /// it off its channel; runs until then, then frozen.
    pub wait_ms: f64,
    /// Milliseconds in `slot`, the open span included; absent before pickup.
    pub slot_ms: Option<f64>,
    /// Milliseconds in `prepare`, the open span included; absent before
    /// pickup.
    pub prepare_ms: Option<f64>,
    /// Tokens this turn prefills, excluding the cached prefix.
    pub prefill_total: Option<u32>,
    /// Tokens of `prefill_total` materialized so far. Paths that prefill in
    /// one shot stay at 0 until the first token.
    pub prefill_done: Option<u32>,
    /// Prefix tokens reused from the cache; can be set during `prepare`.
    pub cached_tokens: Option<u32>,
    /// Tokens kept so far; known from the `decode` phase on.
    pub generated_tokens: Option<u32>,
    /// Milliseconds from prefill start to the first token (or to now, or
    /// to the end of the turn).
    pub prefill_elapsed_ms: Option<f64>,
    /// Milliseconds spent in this turn's own scheduled GPU prefill slices
    /// before the first token, excluding interleaved decode or peer work.
    /// Absent when prefill ran outside the chunked scheduler.
    pub prefill_own_ms: Option<f64>,
    /// Milliseconds from the first token to now, or to the end of the turn.
    pub decode_elapsed_ms: Option<f64>,
    /// Milliseconds from native request creation to the first sampled token,
    /// including native wait, slot and prepare time; absent until the first
    /// token. Streaming turns only.
    pub first_token_ms: Option<f64>,
    /// Milliseconds from the start of a whole turn to its prefill start,
    /// when the prefill start moved there: `prefill_elapsed_ms` counted
    /// them before and no longer does.
    pub setup_ms: Option<f64>,
    /// Milliseconds since the terminal chunk or error was sent. The elapsed
    /// clocks stop there.
    pub since_done_ms: Option<f64>,
}

/// In-flight non-streaming chat turn returned by the internal
/// `begin_chat_session_*` operation entry points (H2).
///
/// The dispatching NAPI method resolves with this object IMMEDIATELY
/// after the command is queued (mirroring how the streaming methods
/// return their [`ChatStreamHandle`] before the turn runs); the turn's
/// reply arrives later through [`Self::result`]. `cancel()` flips the
/// same `Arc<AtomicBool>` the command carries, so it
/// reaches the model thread's chunk-boundary / per-step polls exactly
/// like a streaming cancel.
///
/// Reply contract: a cancelled turn REJECTS the `result()` promise with
/// the exact string `"chat session cancelled"`
/// ([`crate::engine::session::CHAT_SESSION_CANCELLED`]).
#[napi]
pub struct ChatSessionCall {
    pub(crate) cancelled: Arc<AtomicBool>,
    /// Oneshot receiver for the turn's reply. `Mutex<Option<..>>`
    /// because NAPI methods take `&self` and the receiver is consumed by
    /// the first `result()` call; a second call rejects.
    pub(crate) result_rx:
        std::sync::Mutex<Option<tokio::sync::oneshot::Receiver<napi::Result<ChatResult>>>>,
    /// The request's tool schemas; the reply's tool calls are coerced
    /// against them before it reaches JS.
    pub(crate) tool_schemas: Option<Arc<crate::tools::ToolArgSchemas>>,
}

#[napi]
impl ChatSessionCall {
    /// Cooperatively cancel this queued or running turn.
    #[napi]
    pub fn cancel(&self) {
        self.cancelled.store(true, Ordering::Relaxed);
    }

    /// Await the turn's reply. Resolves with the [`ChatResult`] on a
    /// completed turn; rejects with `"chat session cancelled"` when the
    /// turn was cancelled, or with the turn's native error otherwise.
    /// Single-shot: a second call rejects.
    #[napi]
    pub async fn result(&self) -> napi::Result<ChatResult> {
        let rx = self
            .result_rx
            .lock()
            .map_err(|_| napi::Error::from_reason("ChatSessionCall.result mutex poisoned"))?
            .take()
            .ok_or_else(|| {
                napi::Error::from_reason("ChatSessionCall.result was already consumed")
            })?;
        let mut result = rx
            .await
            .map_err(|_| napi::Error::from_reason("Model thread exited unexpectedly"))??;
        crate::tools::coerce_tool_calls(self.tool_schemas.as_deref(), &mut result.tool_calls);
        Ok(result)
    }
}
