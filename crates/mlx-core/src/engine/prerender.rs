//! Off-GPU-thread prompt rendering and tokenization.
//!
//! Moves Jinja template rendering, BPE tokenization, and the backend-independent
//! half of continuation splicing off the dedicated `"mlx-model"` thread onto
//! Tokio's blocking worker pool before the command is enqueued.
//!
//! Correctness invariants:
//! - Every dialect mirrors its family's `ChatBackend::render_prompt_counted`
//!   byte-for-byte.
//! - A scoped [`TurnHistorySnapshot`] is taken BEFORE rendering; on
//!   `"mlx-model"`, admission verifies the tokenizer `Arc`, `cache_salt`, and
//!   scoped history freshness (`is_prerender_history_fresh`), falling back
//!   silently to inline rendering only if `clear()` ran or a concurrent turn
//!   recorded an entry that could affect this prompt's encoding.
//! - Rendered prompts immediately acquire a [`PendingPromptPin`] so concurrent
//!   requests cannot evict their staging metadata before admission.
//! - Media-bearing requests skip off-thread rendering (return `None`) so
//!   family-specific vision/audio processors run unchanged on `"mlx-model"`.

use std::sync::Arc;

use napi::Result;

use crate::engine::prompt_parts::PendingPromptParts;
use crate::engine::session::{
    SESSION_PRESERVE_THINKING, StructuredReasoningBoundary, TurnKind,
    normalize_reasoning_boundaries, structured_reasoning_boundary_ordinals,
};
use crate::engine::types::ChatConfig;
use crate::tokenizer::turn_history::{PendingPromptPin, TurnHistorySnapshot};
use crate::tokenizer::{ChatMessage, Qwen3Tokenizer};

mod dialect_vis {
    /// Per-family prompt rendering dialect used off the GPU model thread.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub enum PromptDialect {
        /// Default Jinja render (`apply_chat_template_with_config`, no breakpoints, no parts).
        JinjaBasic,
        /// Jinja counted render (`render_jinja_counted`, no breakpoints).
        JinjaCounted,
        /// Jinja render with prefix breakpoints, opting into counted prompt
        /// parts (`apply_chat_template_with_breakpoints_counted`) only for
        /// `/perf-metrics on` turns; otherwise runs
        /// `apply_chat_template_with_breakpoints` so normal turns pay for one
        /// render (zero shadow renders) while preserving structural prefix
        /// breakpoints.
        JinjaCountedOnPerfMetrics,
        /// Jinja counted render with prefix breakpoints (`apply_chat_template_with_breakpoints_counted`).
        JinjaBreakpointsCounted,
        /// Gemma4 (`apply_chat_template_sync_with_salt`; model thread still runs
        /// `accept_prerendered_prompt` to record `output_starts_in_reasoning_channel`).
        Gemma4,
        /// K2 Horizon (`normalize_k2_effort` + `apply_chat_template_with_config`).
        K2Horizon,
        /// Inkling2 native Rust prompt renderer (`uses_jinja_continuation() == false`).
        Inkling2,
        /// Mistral Tekken v15 / NemoChonk native Rust prompt renderer
        /// (`uses_jinja_continuation() == false`).
        NemoChonk,
    }
}

#[cfg(not(feature = "test-hooks"))]
pub(crate) use dialect_vis::PromptDialect;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub use dialect_vis::PromptDialect;

/// Immutable, `Send + Sync` handle attached to a `ModelThread` once its model
/// finishes loading. Enables async NAPI entry points to render prompts on
/// Tokio's blocking pool before sending the command to `"mlx-model"`.
#[derive(Clone)]
pub struct PromptPrerenderer {
    pub(crate) tokenizer: Arc<Qwen3Tokenizer>,
    pub(crate) dialect: PromptDialect,
    pub(crate) uses_jinja_continuation: bool,
    pub(crate) reasoning_close_tag: &'static str,
}

impl std::fmt::Debug for PromptPrerenderer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PromptPrerenderer")
            .field("dialect", &self.dialect)
            .field("uses_jinja_continuation", &self.uses_jinja_continuation)
            .field("reasoning_close_tag", &self.reasoning_close_tag)
            .finish()
    }
}

impl PromptPrerenderer {
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn new(
        tokenizer: Arc<Qwen3Tokenizer>,
        dialect: PromptDialect,
        uses_jinja_continuation: bool,
        reasoning_close_tag: &'static str,
    ) -> Self {
        Self::new_inner(
            tokenizer,
            dialect,
            uses_jinja_continuation,
            reasoning_close_tag,
        )
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn new(
        tokenizer: Arc<Qwen3Tokenizer>,
        dialect: PromptDialect,
        uses_jinja_continuation: bool,
        reasoning_close_tag: &'static str,
    ) -> Self {
        Self::new_inner(
            tokenizer,
            dialect,
            uses_jinja_continuation,
            reasoning_close_tag,
        )
    }

    fn new_inner(
        tokenizer: Arc<Qwen3Tokenizer>,
        dialect: PromptDialect,
        uses_jinja_continuation: bool,
        reasoning_close_tag: &'static str,
    ) -> Self {
        Self {
            tokenizer,
            dialect,
            uses_jinja_continuation,
            reasoning_close_tag,
        }
    }
}

/// Backend-independent precomputed continuation state from
/// `render_live_continuation`, leaving only the cached-token comparison and
/// small trailing suffix encode for `"mlx-model"`.
#[derive(Debug)]
pub(crate) struct PrerenderedContinuation {
    pub(crate) full_text: String,
    pub(crate) reasoning_boundaries: Vec<StructuredReasoningBoundary>,
    pub(crate) reasoning_boundary_ordinals: Vec<usize>,
    pub(crate) completed_comparison_text: String,
    pub(crate) full_comparison_text: String,
    pub(crate) full_source_boundaries: Vec<usize>,
}

/// Prompt tokens, breakpoints, prompt parts, optional continuation prework, and
/// RAII `PendingPromptPin` computed off `"mlx-model"`.
pub struct PrerenderedPrompt {
    pub(crate) tokenizer: Arc<Qwen3Tokenizer>,
    pub(crate) cache_salt: u64,
    pub(crate) uses_native_turn_history: bool,
    pub(crate) turn_history_snapshot: TurnHistorySnapshot,
    pub(crate) full_tokens: Vec<u32>,
    pub(crate) prefix_breakpoints: Vec<u32>,
    pub(crate) prompt_parts: Option<PendingPromptParts>,
    pub(crate) continuation: Option<PrerenderedContinuation>,
    pub(crate) pending_pin: Option<PendingPromptPin>,
}

#[cfg(feature = "test-hooks")]
impl PrerenderedPrompt {
    #[doc(hidden)]
    pub fn full_tokens_for_test(&self) -> &[u32] {
        &self.full_tokens
    }

    #[doc(hidden)]
    pub fn prefix_breakpoints_for_test(&self) -> &[u32] {
        &self.prefix_breakpoints
    }

    #[doc(hidden)]
    pub fn prompt_parts_for_test(&self) -> Option<&PendingPromptParts> {
        self.prompt_parts.as_ref()
    }

    #[doc(hidden)]
    pub fn turn_history_gen_for_test(&self) -> u64 {
        self.turn_history_snapshot.history_gen
    }

    #[doc(hidden)]
    pub fn is_fresh_for_test(&self, tok: &Arc<Qwen3Tokenizer>, cache_salt: u64) -> bool {
        Arc::ptr_eq(&self.tokenizer, tok)
            && self.cache_salt == cache_salt
            && tok.is_prerender_history_fresh(
                self.cache_salt,
                self.uses_native_turn_history,
                self.turn_history_snapshot,
                self.pending_pin.as_ref(),
            )
    }

    #[doc(hidden)]
    pub fn has_prompt_parts_for_test(&self) -> bool {
        self.prompt_parts.is_some()
    }

    /// `(full_text, completed_comparison_text, full_comparison_text)` when continuation prework ran.
    #[doc(hidden)]
    pub fn continuation_texts_for_test(&self) -> Option<(&str, &str, &str)> {
        self.continuation.as_ref().map(|c| {
            (
                c.full_text.as_str(),
                c.completed_comparison_text.as_str(),
                c.full_comparison_text.as_str(),
            )
        })
    }
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn turn_history_generation_for_test(tok: &Qwen3Tokenizer) -> u64 {
    tok.turn_history_generation()
}

fn messages_have_any_media(messages: &[ChatMessage]) -> bool {
    messages.iter().any(|message| {
        message
            .images
            .as_ref()
            .is_some_and(|images| !images.is_empty())
            || message
                .audio
                .as_ref()
                .is_some_and(|clips| !clips.is_empty())
    })
}

struct ClearStashedPromptHashGuard;

impl Drop for ClearStashedPromptHashGuard {
    fn drop(&mut self) {
        Qwen3Tokenizer::clear_stashed_prompt_hash();
    }
}

/// Synchronously render a prompt for `prerenderer` (called on Tokio's blocking
/// pool or in unit tests).
#[cfg(not(feature = "test-hooks"))]
pub(crate) fn prerender_sync(
    prerenderer: &PromptPrerenderer,
    messages: &[ChatMessage],
    config: &ChatConfig,
    turn_kind: TurnKind,
) -> Result<PrerenderedPrompt> {
    prerender_sync_inner(prerenderer, messages, config, turn_kind)
}

/// Synchronously render a prompt for `prerenderer` (called on Tokio's blocking
/// pool or in unit tests).
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn prerender_sync(
    prerenderer: &PromptPrerenderer,
    messages: &[ChatMessage],
    config: &ChatConfig,
    turn_kind: TurnKind,
) -> Result<PrerenderedPrompt> {
    prerender_sync_inner(prerenderer, messages, config, turn_kind)
}

fn prerender_sync_inner(
    prerenderer: &PromptPrerenderer,
    messages: &[ChatMessage],
    config: &ChatConfig,
    turn_kind: TurnKind,
) -> Result<PrerenderedPrompt> {
    // Ensure pooled Tokio blocking worker threads never retain a stashed
    // `tokens_ptr` across tasks, even on early errors or panic unwinds.
    let _clear_stashed_hash = ClearStashedPromptHashGuard;
    let tok = &prerenderer.tokenizer;
    let cache_salt = crate::engine::params::cache_salt(config.cache_salt.as_deref());
    let uses_native_turn_history = matches!(
        prerenderer.dialect,
        PromptDialect::Inkling2 | PromptDialect::NemoChonk
    );
    let turn_history_snapshot = tok.turn_history_snapshot(cache_salt);
    let preserve_thinking = SESSION_PRESERVE_THINKING;

    let (full_tokens, prefix_breakpoints, prompt_parts) = match prerenderer.dialect {
        PromptDialect::JinjaBasic => {
            let tokens =
                tok.apply_chat_template_with_config(messages, true, config, preserve_thinking)?;
            (tokens, Vec::new(), None)
        }
        PromptDialect::JinjaCounted => {
            crate::engine::backend::render_jinja_counted(tok, messages, config, preserve_thinking)?
        }
        PromptDialect::JinjaCountedOnPerfMetrics if config.perf_metrics.unwrap_or(false) => {
            tok.apply_chat_template_with_breakpoints_counted(messages, config, preserve_thinking)?
        }
        PromptDialect::JinjaCountedOnPerfMetrics => {
            let (tokens, breakpoints) = tok.apply_chat_template_with_breakpoints(
                messages,
                true,
                config,
                preserve_thinking,
            )?;
            (tokens, breakpoints, None)
        }
        PromptDialect::JinjaBreakpointsCounted => {
            tok.apply_chat_template_with_breakpoints_counted(messages, config, preserve_thinking)?
        }
        PromptDialect::Gemma4 => {
            let cache_salt =
                preserve_thinking.then(|| crate::engine::cache_salt(config.cache_salt.as_deref()));
            let tokens = tok.apply_chat_template_sync_with_salt(
                messages,
                Some(true),
                config.tools.as_deref(),
                crate::engine::resolve_enable_thinking(config),
                preserve_thinking,
                cache_salt,
            )?;
            (tokens, Vec::new(), None)
        }
        PromptDialect::K2Horizon => {
            let mut normalized = config.clone();
            normalized.reasoning_effort = crate::models::k2_horizon::model::normalize_k2_effort(
                config.reasoning_effort.as_deref(),
            );
            let tokens = tok.apply_chat_template_with_config(
                messages,
                true,
                &normalized,
                preserve_thinking,
            )?;
            (tokens, Vec::new(), None)
        }
        PromptDialect::Inkling2 => {
            let effort =
                crate::models::inkling2::paged_forward::resolve_inkling2_effort_for_config(config)?;
            let cache_salt =
                preserve_thinking.then(|| crate::engine::cache_salt(config.cache_salt.as_deref()));
            crate::models::inkling2::paged_forward::render_inkling2_prompt_counted_with_effort(
                tok,
                messages,
                config.tools.as_deref(),
                effort,
                config.prefix_breakpoint_hints.as_deref(),
                cache_salt,
            )?
        }
        PromptDialect::NemoChonk => {
            if let Some(rendered) = tok.encode_tekken_chat_counted_with_breakpoints(
                messages,
                config,
                preserve_thinking,
            )? {
                (
                    rendered.tokens,
                    rendered.prefix_breakpoints,
                    rendered.prompt_parts,
                )
            } else {
                let (tokens, parts) =
                    tok.apply_chat_template_counted(messages, config, preserve_thinking)?;
                (tokens, Vec::new(), parts)
            }
        }
    };

    // Pin immediately so concurrent renders cannot evict this turn's pending
    // metadata while the command sits in the model-thread channel.
    let pending_pin = tok.pin_pending_prompt(cache_salt, &full_tokens);

    let continuation = if turn_kind == TurnKind::Continue && prerenderer.uses_jinja_continuation {
        prerender_continuation_sync(
            tok,
            messages,
            config,
            &full_tokens,
            prerenderer.reasoning_close_tag,
            preserve_thinking,
        )?
    } else {
        None
    };

    Ok(PrerenderedPrompt {
        tokenizer: Arc::clone(tok),
        cache_salt,
        uses_native_turn_history,
        turn_history_snapshot,
        full_tokens,
        prefix_breakpoints,
        prompt_parts,
        continuation,
        pending_pin,
    })
}

fn prerender_continuation_sync(
    tokenizer: &Qwen3Tokenizer,
    messages: &[ChatMessage],
    config: &ChatConfig,
    full_tokens: &[u32],
    close_tag: &str,
    preserve_thinking: bool,
) -> Result<Option<PrerenderedContinuation>> {
    let Some((_pending, completed_history)) = messages.split_last() else {
        return Ok(None);
    };
    if completed_history.is_empty() {
        return Ok(None);
    }
    let completed_tokens = tokenizer.apply_chat_template_with_config(
        completed_history,
        false,
        config,
        preserve_thinking,
    )?;
    let completed_text = tokenizer.decode_sync(&completed_tokens, false)?;
    let full_text = tokenizer.decode_sync(full_tokens, false)?;
    let Some(reasoning_boundaries) = structured_reasoning_boundary_ordinals(
        tokenizer,
        completed_history,
        config,
        close_tag,
        preserve_thinking,
    )?
    else {
        return Ok(None);
    };
    let reasoning_boundary_ordinals = reasoning_boundaries
        .iter()
        .map(|boundary| boundary.ordinal)
        .collect::<Vec<_>>();
    let Some((completed_comparison_text, _)) = normalize_reasoning_boundaries(
        &completed_text,
        &reasoning_boundary_ordinals,
        true,
        close_tag,
    ) else {
        return Ok(None);
    };
    let Some((full_comparison_text, full_source_boundaries)) =
        normalize_reasoning_boundaries(&full_text, &reasoning_boundary_ordinals, true, close_tag)
    else {
        return Ok(None);
    };
    if !full_comparison_text.starts_with(&completed_comparison_text) {
        return Ok(None);
    }
    Ok(Some(PrerenderedContinuation {
        full_text,
        reasoning_boundaries,
        reasoning_boundary_ordinals,
        completed_comparison_text,
        full_comparison_text,
        full_source_boundaries,
    }))
}

/// Render and tokenize a chat prompt on Tokio's blocking pool without copying
/// `messages` or `config`.
///
/// Returns `None` for the prerendered payload when:
/// - the model thread has not registered a `PromptPrerenderer`,
/// - any message carries vision/audio media, or
/// - off-thread rendering returned an error (the model thread will re-run the
///   exact inline admission guard order and surface the error identically).
pub(crate) async fn prerender_chat_prompt(
    prerenderer: Option<&PromptPrerenderer>,
    messages: Vec<ChatMessage>,
    config: ChatConfig,
    turn_kind: TurnKind,
) -> (Vec<ChatMessage>, ChatConfig, Option<Box<PrerenderedPrompt>>) {
    let Some(prerenderer) = prerenderer else {
        return (messages, config, None);
    };
    if messages.is_empty() || messages_have_any_media(&messages) {
        return (messages, config, None);
    }
    let prerenderer = prerenderer.clone();
    match tokio::task::spawn_blocking(move || {
        let rendered = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            prerender_sync(&prerenderer, &messages, &config, turn_kind)
        }))
        .ok()
        .and_then(|res| res.ok())
        .map(Box::new);
        (messages, config, rendered)
    })
    .await
    {
        Ok(result) => result,
        Err(err) => {
            tracing::warn!("prerender_chat_prompt blocking task failed: {err}");
            (Vec::new(), ChatConfig::default(), None)
        }
    }
}
