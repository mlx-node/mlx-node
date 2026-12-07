//! Off-GPU-thread prompt rendering and tokenization.
//!
//! Moves Jinja template rendering, BPE tokenization, and the backend-independent
//! half of continuation splicing off the dedicated `"mlx-model"` thread onto
//! Tokio's blocking worker pool before the command is enqueued.
//!
//! Correctness invariants:
//! - Every dialect mirrors its family's `ChatBackend::render_prompt_counted`
//!   byte-for-byte.
//! - A snapshot of `Qwen3Tokenizer::turn_history_generation()` is taken BEFORE
//!   rendering; on `"mlx-model"`, admission verifies the generation is unchanged
//!   and the tokenizer `Arc` matches, falling back silently to inline rendering
//!   if a concurrent turn updated `TurnTokenHistory` in between.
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
use crate::tokenizer::turn_history::PendingPromptPin;
use crate::tokenizer::{ChatMessage, Qwen3Tokenizer};

/// Per-family prompt rendering dialect used off the GPU model thread.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PromptDialect {
    /// Default Jinja render (`apply_chat_template_with_config`, no breakpoints, no parts).
    JinjaBasic,
    /// Jinja counted render (`render_jinja_counted`, no breakpoints).
    JinjaCounted,
    /// Jinja counted render with prefix breakpoints (`apply_chat_template_with_breakpoints_counted`).
    JinjaBreakpointsCounted,
    /// Gemma4 (`apply_chat_template_sync_with_salt`; model thread still runs
    /// `accept_prerendered_prompt` to record `output_starts_in_reasoning_channel`).
    Gemma4,
    /// K2 Horizon (`normalize_k2_effort` + `apply_chat_template_with_config`).
    K2Horizon,
    /// Inkling2 native Rust prompt renderer (`uses_jinja_continuation() == false`).
    Inkling2,
}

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
    pub(crate) fn new(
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
    pub(crate) turn_history_gen: u64,
    pub(crate) full_tokens: Vec<u32>,
    pub(crate) prefix_breakpoints: Vec<u32>,
    pub(crate) prompt_parts: Option<PendingPromptParts>,
    pub(crate) continuation: Option<PrerenderedContinuation>,
    pub(crate) pending_pin: Option<PendingPromptPin>,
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
pub(crate) fn prerender_sync(
    prerenderer: &PromptPrerenderer,
    messages: &[ChatMessage],
    config: &ChatConfig,
    turn_kind: TurnKind,
) -> Result<PrerenderedPrompt> {
    // Ensure pooled Tokio blocking worker threads never retain a stashed
    // `tokens_ptr` across tasks, even on early errors or panic unwinds.
    let _clear_stashed_hash = ClearStashedPromptHashGuard;
    let tok = &prerenderer.tokenizer;
    let turn_history_gen = tok.turn_history_generation();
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
    };

    // Pin immediately so concurrent renders cannot evict this turn's pending
    // metadata while the command sits in the model-thread channel.
    let cache_salt = crate::engine::params::cache_salt(config.cache_salt.as_deref());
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
        turn_history_gen,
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::backend::REASONING_CLOSE_TAG_DEFAULT;
    use crate::tokenizer::ChatMessage;
    use std::sync::atomic::{AtomicU64, Ordering};

    fn test_tokenizer_with_template(template: &str) -> (Arc<Qwen3Tokenizer>, std::path::PathBuf) {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let dir = std::env::temp_dir().join(format!(
            "mlx_prerender_tok_{}_{}",
            std::process::id(),
            COUNTER.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir_all(&dir).expect("create temp tokenizer dir");
        let vocab_tokens = [
            "<unk>",
            "<|im_start|>",
            "<|im_end|>",
            "<think>",
            "</think>",
            "user",
            "assistant",
            "system",
            "hello",
            "world",
            "reply",
            "next",
            "thought",
            "\n",
        ];
        let vocab = vocab_tokens
            .iter()
            .enumerate()
            .map(|(i, tok)| format!("{}: {i}", serde_json::to_string(tok).unwrap()))
            .collect::<Vec<_>>()
            .join(", ");
        let tok_json = format!(
            r#"{{
                "version": "1.0",
                "truncation": null,
                "padding": null,
                "added_tokens": [],
                "normalizer": null,
                "pre_tokenizer": {{ "type": "Whitespace" }},
                "post_processor": null,
                "decoder": null,
                "model": {{
                    "type": "WordLevel",
                    "vocab": {{ {vocab} }},
                    "unk_token": "<unk>"
                }}
            }}"#
        );
        let tok_path = dir.join("tokenizer.json");
        std::fs::write(&tok_path, tok_json).expect("write tokenizer.json");
        let cfg_json = serde_json::json!({
            "chat_template": template,
        });
        std::fs::write(
            dir.join("tokenizer_config.json"),
            serde_json::to_string(&cfg_json).unwrap(),
        )
        .expect("write tokenizer_config.json");
        let tok = Arc::new(Qwen3Tokenizer::from_file(&tok_path).expect("load test tokenizer"));
        (tok, dir)
    }

    const SIMPLE_TEMPLATE: &str = "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}";

    fn msg(role: &str, content: &str) -> ChatMessage {
        ChatMessage {
            role: role.to_string(),
            content: content.to_string(),
            tool_calls: None,
            tool_call_id: None,
            is_error: None,
            reasoning_content: None,
            thinking_enabled: None,
            images: None,
            audio: None,
        }
    }

    #[test]
    fn prerender_matches_inline_across_jinja_dialects_and_bumps_history_gen() {
        let (tok, dir) = test_tokenizer_with_template(SIMPLE_TEMPLATE);
        let messages = vec![msg("user", "hello world")];
        let config = ChatConfig::default();

        for dialect in [
            PromptDialect::JinjaBasic,
            PromptDialect::JinjaCounted,
            PromptDialect::JinjaBreakpointsCounted,
            PromptDialect::Gemma4,
            PromptDialect::K2Horizon,
        ] {
            let prerenderer = PromptPrerenderer::new(
                Arc::clone(&tok),
                dialect,
                true,
                REASONING_CLOSE_TAG_DEFAULT,
            );
            let pre = prerender_sync(&prerenderer, &messages, &config, TurnKind::Start)
                .expect("prerender dialect");
            assert!(
                !Qwen3Tokenizer::has_stashed_prompt_hash_for_test(),
                "prerender_sync must clear thread-local stashed prompt hash before returning"
            );
            let inline = tok
                .apply_chat_template_with_config(
                    &messages,
                    true,
                    &config,
                    SESSION_PRESERVE_THINKING,
                )
                .expect("inline render");
            assert_eq!(pre.full_tokens, inline, "dialect {dialect:?} mismatch");
            assert_eq!(pre.turn_history_gen, tok.turn_history_generation());
        }

        // Clearing or mutating TurnTokenHistory bumps generation so stale
        // prerenders automatically fall back to inline rendering on admission.
        let gen_before = tok.turn_history_generation();
        tok.clear_turn_token_history();
        assert_ne!(tok.turn_history_generation(), gen_before);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn prerender_continuation_precomputes_comparison_strings_and_boundaries() {
        let (tok, dir) = test_tokenizer_with_template(SIMPLE_TEMPLATE);
        let messages = vec![
            msg("user", "hello"),
            msg("assistant", "reply"),
            msg("user", "next"),
        ];
        let config = ChatConfig::default();
        let prerenderer = PromptPrerenderer::new(
            Arc::clone(&tok),
            PromptDialect::JinjaBasic,
            true,
            REASONING_CLOSE_TAG_DEFAULT,
        );
        let pre = prerender_sync(&prerenderer, &messages, &config, TurnKind::Continue)
            .expect("prerender continue");
        let cont = pre
            .continuation
            .as_ref()
            .expect("continuation prework should be populated");
        assert!(
            cont.full_comparison_text
                .starts_with(&cont.completed_comparison_text)
        );
        assert!(cont.full_text.contains("next"));
        let _ = std::fs::remove_dir_all(&dir);
    }
}
