//! The generation prompt a chat render appends, and the replay point a turn
//! resumes from when the next request re-renders the same conversation.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use crate::tokenizer::RenderInputs;

/// Probed generation suffixes of one tokenizer, keyed by the full render
/// inputs. A `None` result is cached as well.
pub(crate) type GenerationSuffixCache = Mutex<HashMap<RenderInputs, Option<Arc<[u32]>>>>;

/// `with_prompt[without_prompt.len()..]` when `without_prompt` is a strict token
/// prefix of `with_prompt`; otherwise `None`.
pub fn generation_suffix_from_renders(
    with_prompt: &[u32],
    without_prompt: &[u32],
) -> Option<Arc<[u32]>> {
    (with_prompt.len() > without_prompt.len() && with_prompt.starts_with(without_prompt))
        .then(|| Arc::from(&with_prompt[without_prompt.len()..]))
}

/// The last whole block before the generation suffix: `floor(len - suffix, bs)`.
/// `None` unless `tokens` ends with the (non-empty) suffix.
pub fn replay_point(tokens: &[u32], suffix: &[u32], block_size: usize) -> Option<usize> {
    if suffix.is_empty() || block_size == 0 || !tokens.ends_with(suffix) {
        return None;
    }
    let body = tokens.len() - suffix.len();
    Some(body - body % block_size)
}

/// Splash `Engine::promptReplayBoundary`: the last whole block before the
/// generation prompt, `(len - max(suffix, 1)) / bs * bs`. A prompt that does
/// not end with the suffix has a one-token tail.
pub fn prompt_replay_boundary(tokens: &[u32], suffix: Option<&[u32]>, block_size: usize) -> usize {
    let tail = suffix
        .filter(|suffix| !suffix.is_empty() && tokens.ends_with(suffix))
        .map_or(1, <[u32]>::len);
    let body = tokens.len().saturating_sub(tail);
    body - body % block_size.max(1)
}

/// Splash `MAX_THINKING_END_TOKENS` (engine `kMaximumThinkingEndTokens`): the most
/// tokens a thinking budget may end thinking with.
pub const MAX_THINKING_END_TOKENS: usize = 64;

/// What a render writes from the end of `reasoning` through the first `close`
/// after it (Splash `chat_templates._thinking_end`). `None` when the render holds
/// no `reasoning`, or no `close` after it.
pub(crate) fn thinking_end_from_render<'r>(
    rendered: &'r str,
    reasoning: &str,
    close: &str,
) -> Option<&'r str> {
    let start = rendered.find(reasoning)?;
    let end = start + rendered[start..].find(close)?;
    rendered.get(start + reasoning.len()..end + close.len())
}

#[cfg(feature = "test-hooks")]
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct TestRenderInputs {
    pub render_ctx: crate::tokenizer::RenderContextOptions,
    pub enable_thinking: Option<bool>,
}

#[cfg(feature = "test-hooks")]
pub fn generation_suffix(
    tok: &crate::tokenizer::Qwen3Tokenizer,
    config: &crate::engine::types::ChatConfig,
) -> napi::Result<Option<Arc<[u32]>>> {
    tok.generation_suffix(config)
}

#[cfg(feature = "test-hooks")]
pub fn generation_suffix_for(
    tok: &crate::tokenizer::Qwen3Tokenizer,
    inputs: &TestRenderInputs,
) -> napi::Result<Option<Arc<[u32]>>> {
    tok.generation_suffix_for(&RenderInputs {
        render_ctx: inputs.render_ctx.clone(),
        enable_thinking: inputs.enable_thinking,
    })
}
