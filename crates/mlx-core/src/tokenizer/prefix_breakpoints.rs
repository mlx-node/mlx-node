//! Template-agnostic Jinja static-prefix breakpoint extractor.
//!
//! Extracts up to four raw token-offset breakpoints (`>= 2048` and `< tokens.len()`)
//! from any Jinja-rendered chat prompt in a **single BPE pass**, matching
//! [`crate::tools::inkling::render_inkling2_messages_to_ids_with_boundaries_and_hints`]:
//!
//! 1. **BP1 (system + tools preamble end)**: right before the first leading
//!    `user` message's content, when a leading `system`/`developer` message or
//!    non-empty `config.tools` precedes at least one leading `user` message.
//! 2. **BP2 (penultimate consecutive leading `user` message end)**: right before
//!    the last consecutive leading `user` message's content (e.g., `<user_query>`
//!    after static `<user_info>` / skills / MCP blocks), when there are at least
//!    two consecutive leading `user` messages before any `assistant`, `tool`, or
//!    post-user `system`/`developer` message.
//! 3. **Client/server intra-message hints** (`config.prefix_breakpoint_hints`,
//!    up to 16 candidate hints inspected before filtering, final emitted
//!    breakpoints capped at 4): e.g. Claude Code's multi-block leading user
//!    message (`<system-reminder>` + user query) or explicit Anthropic
//!    `cache_control` block ends. Valid structural `BP1`/`BP2` anchors are
//!    always preserved.
//!
//! Boundaries are located via shadow Jinja renders that replace ONLY the
//! target message's `content` (or suffix after `byte_offset`) with a
//! collision-free ASCII sentinel (preserving `messages.len()`, `loop.last`,
//! `last_query_index`, and every template branch), then mapping the longest
//! common UTF-8 byte prefix onto the single BPE encoding's byte offsets.

use super::*;
use crate::tools::inkling::MIN_STRUCTURAL_PREFIX_BREAKPOINT_TOKENS;

/// Maximum number of prefix breakpoints (structural + client/server hints)
/// emitted for a single prompt.
pub const MAX_PREFIX_BREAKPOINTS: usize = 4;

/// Maximum number of raw input `prefix_breakpoint_hints` inspected before
/// `min_tokens` threshold/spacing filtering. Kept above
/// [`MAX_PREFIX_BREAKPOINTS`] so tiny early `cache_control` blocks cannot crowd
/// out a valid later breakpoint (e.g. Claude Code's `<system-reminder>` split).
pub const MAX_INPUT_PREFIX_BREAKPOINT_HINTS: usize = 16;

/// Bounded upper limit on how many raw input `prefix_breakpoint_hints` are
/// scanned before deduplication and priority-first selection down to
/// [`MAX_INPUT_PREFIX_BREAKPOINT_HINTS`], preventing unbounded O(N) abuse from
/// hostile inputs while allowing priority hints past index 15 (or following
/// duplicates) to survive.
pub const MAX_RAW_PREFIX_BREAKPOINT_HINTS_SCAN: usize = 256;

/// Shared bounded priority-first hint selector applied before probing/mapping
/// raw `prefix_breakpoint_hints` in both native renderers (Jinja & Inkling2):
///
/// 1. Scans at most [`MAX_RAW_PREFIX_BREAKPOINT_HINTS_SCAN`] raw hints and
///    drops zero-offset hints (`byte_offset == 0`).
/// 2. Sorts and deduplicates by `(message_index, byte_offset)` while OR-ing
///    `priority` (`Some(true)` wins).
/// 3. Admits `priority == Some(true)` candidates first (preserving the first
///    `MAX_INPUT_PREFIX_BREAKPOINT_HINTS - 1` plus the last/highest-position
///    priority candidate if more than 16 priority hints are supplied), then
///    fills remaining slots up to [`MAX_INPUT_PREFIX_BREAKPOINT_HINTS`] with
///    ordinary candidates, returning the selected hints sorted by
///    `(message_index, byte_offset)`.
pub fn select_input_prefix_breakpoint_hints(
    hints: &[crate::engine::types::PrefixBreakpointHint],
) -> Vec<crate::engine::types::PrefixBreakpointHint> {
    if hints.is_empty() {
        return Vec::new();
    }
    let scanned = &hints[..hints.len().min(MAX_RAW_PREFIX_BREAKPOINT_HINTS_SCAN)];
    let mut normalized: Vec<(u32, u32, bool)> = scanned
        .iter()
        .filter(|h| h.byte_offset > 0)
        .map(|h| (h.message_index, h.byte_offset, h.priority == Some(true)))
        .collect();
    if normalized.is_empty() {
        return Vec::new();
    }
    normalized
        .sort_unstable_by_key(|&(message_index, byte_offset, _)| (message_index, byte_offset));
    let mut deduped: Vec<(u32, u32, bool)> = Vec::with_capacity(normalized.len());
    for (message_index, byte_offset, is_priority) in normalized {
        if let Some(last) = deduped.last_mut()
            && last.0 == message_index
            && last.1 == byte_offset
        {
            last.2 |= is_priority;
        } else {
            deduped.push((message_index, byte_offset, is_priority));
        }
    }
    let selected = if deduped.len() <= MAX_INPUT_PREFIX_BREAKPOINT_HINTS {
        deduped
    } else {
        let mut prioritized: Vec<(u32, u32, bool)> =
            deduped.iter().copied().filter(|&(_, _, p)| p).collect();
        if prioritized.len() > MAX_INPUT_PREFIX_BREAKPOINT_HINTS {
            let last_priority = prioritized[prioritized.len() - 1];
            prioritized.truncate(MAX_INPUT_PREFIX_BREAKPOINT_HINTS - 1);
            prioritized.push(last_priority);
        }
        let remaining = MAX_INPUT_PREFIX_BREAKPOINT_HINTS - prioritized.len();
        let mut combined = prioritized;
        combined.extend(deduped.into_iter().filter(|&(_, _, p)| !p).take(remaining));
        combined
            .sort_unstable_by_key(|&(message_index, byte_offset, _)| (message_index, byte_offset));
        combined
    };
    selected
        .into_iter()
        .map(|(message_index, byte_offset, is_priority)| {
            crate::engine::types::PrefixBreakpointHint {
                message_index,
                byte_offset,
                priority: is_priority.then_some(true),
            }
        })
        .collect()
}

fn is_system_or_developer(msg: &ChatMessage) -> bool {
    let role = msg.role.trim();
    role.eq_ignore_ascii_case("system") || role.eq_ignore_ascii_case("developer")
}

fn is_plain_leading_user(msg: &ChatMessage) -> bool {
    msg.role.trim().eq_ignore_ascii_case("user")
        && msg.tool_calls.as_ref().is_none_or(Vec::is_empty)
}

fn has_media(messages: &[ChatMessage]) -> bool {
    messages.iter().any(|m| {
        m.images.as_ref().is_some_and(|imgs| !imgs.is_empty())
            || m.audio.as_ref().is_some_and(|clips| !clips.is_empty())
    })
}

/// Longest common prefix length in UTF-8 bytes, backed off to a valid UTF-8
/// character boundary in both `a` and `b`.
pub(super) fn longest_common_utf8_prefix_bytes(a: &str, b: &str) -> usize {
    let mut len = a
        .as_bytes()
        .iter()
        .zip(b.as_bytes().iter())
        .take_while(|(x, y)| x == y)
        .count();
    while len > 0 && (!a.is_char_boundary(len) || !b.is_char_boundary(len)) {
        len -= 1;
    }
    len
}

/// Map a UTF-8 byte offset in the rendered prompt to the number of leading
/// tokens whose byte spans end at or before `byte_pos`.
///
/// Any token straddling `byte_pos` (`start < byte_pos && end > byte_pos`) is
/// excluded so the prefix `tokens[..count]` never depends on bytes at or after
/// `byte_pos`. Synthetic/zero-offset special tokens `(0, 0)` are included only
/// while the highest real span end seen so far is strictly `< byte_pos`, so
/// leading BOS or mid-prefix zero-offset specials are kept while trailing EOS
/// or boundary `(0, 0)` tokens at/after `byte_pos` are excluded.
pub fn byte_offset_to_token_count(offsets: &[(usize, usize)], byte_pos: usize) -> usize {
    let mut count = 0usize;
    let mut last_end = 0usize;
    for &(start, end) in offsets {
        if start == 0 && end == 0 {
            if last_end < byte_pos {
                count += 1;
                continue;
            }
            break;
        }
        if end > byte_pos {
            break;
        }
        count += 1;
        if end > last_end {
            last_end = end;
        }
    }
    count
}

const SENTINEL_PREFIX: &str = "__MLX_PREFIX_BP_SENTINEL_";
const SENTINEL_SUFFIX: &str = "__";
const MAX_SENTINEL_CONFIRM_ATTEMPTS: usize = 4;

fn scan_max_sentinel_salt(haystack: &str, max_seen: &mut Option<u64>) {
    let mut rest = haystack;
    while let Some(pos) = rest.find(SENTINEL_PREFIX) {
        let after = &rest[pos + SENTINEL_PREFIX.len()..];
        let digit_len = after
            .as_bytes()
            .iter()
            .take_while(|b| b.is_ascii_digit())
            .count();
        if digit_len > 0 && after[digit_len..].starts_with(SENTINEL_SUFFIX) {
            if let Ok(salt) = after[..digit_len].parse::<u64>() {
                *max_seen = Some(max_seen.map_or(salt, |prev| prev.max(salt)));
            }
            // Start the next scan at `SENTINEL_SUFFIX` (`"__"`) because it can
            // overlap the opening `"__"` of an immediately following sentinel.
            rest = &after[digit_len..];
        } else {
            // Advance to the trailing `'_'` of `SENTINEL_PREFIX` so an
            // overlapping `_MLX_PREFIX_BP_SENTINEL_...` is still found.
            rest = &rest[pos + SENTINEL_PREFIX.len() - 1..];
        }
    }
}

/// Choose a plain-ASCII sentinel absent from `full_text` and every message in
/// O(N) time, whose first byte differs (even case-insensitively) from both the
/// raw and sanitized first bytes (and trimmed first bytes) of the replaced
/// message, and never starts with `<` or whitespace.
///
/// Returns `None` on salt exhaustion (`u64::MAX` already present or bounded
/// confirmation fails) so callers fail open and skip the candidate cleanly.
pub fn make_unique_sentinel(
    full_text: &str,
    messages: &[ChatMessage],
    raw_content: &str,
    sanitized_content: &str,
) -> Option<String> {
    // Five uppercase ASCII letters guarantee at least one differs from all four
    // forbidden bytes below, while staying plain alphanumeric ASCII so JSON/XML
    // escaping and control-marker sanitizers leave it untouched.
    const PREFIXES: [char; 5] = ['X', 'Y', 'Z', 'Q', 'W'];
    let forbidden = [
        raw_content.as_bytes().first().copied(),
        raw_content.trim_start().as_bytes().first().copied(),
        sanitized_content.as_bytes().first().copied(),
        sanitized_content.trim_start().as_bytes().first().copied(),
    ];
    let prefix = PREFIXES
        .into_iter()
        .find(|&ch| {
            let b = ch as u8;
            forbidden
                .iter()
                .flatten()
                .all(|&fb| !fb.eq_ignore_ascii_case(&b))
        })
        .unwrap_or('X');

    let mut max_seen: Option<u64> = None;
    scan_max_sentinel_salt(full_text, &mut max_seen);
    for m in messages {
        scan_max_sentinel_salt(&m.content, &mut max_seen);
    }
    scan_max_sentinel_salt(sanitized_content, &mut max_seen);

    let mut salt = match max_seen {
        None => 0u64,
        Some(max) => max.checked_add(1)?,
    };
    for _ in 0..MAX_SENTINEL_CONFIRM_ATTEMPTS {
        let core = format!("{SENTINEL_PREFIX}{salt}{SENTINEL_SUFFIX}");
        let in_full = full_text.contains(&core);
        let in_msgs = messages.iter().any(|m| m.content.contains(&core));
        let in_san = sanitized_content.contains(&core);
        if !in_full && !in_msgs && !in_san {
            return Some(format!("{prefix}{core}"));
        }
        salt = salt.checked_add(1)?;
    }
    None
}

fn probe_message_start_byte<F>(
    full_text: &str,
    raw_messages: &[ChatMessage],
    sanitized_messages: &mut [ChatMessage],
    inline_splits: &mut Option<InlineImageSplits>,
    target_idx: usize,
    render_sanitized: &F,
) -> Option<usize>
where
    F: Fn(&[ChatMessage], Option<&InlineImageSplits>) -> std::result::Result<String, String>,
{
    let raw_content = raw_messages.get(target_idx)?.content.as_str();
    let sanitized_content = sanitized_messages.get(target_idx)?.content.as_str();
    let sentinel = make_unique_sentinel(full_text, raw_messages, raw_content, sanitized_content)?;

    let slot = sanitized_messages.get_mut(target_idx)?;
    let original = std::mem::replace(&mut slot.content, sentinel.clone());
    let orig_images = slot.images.take();
    let orig_audio = slot.audio.take();
    let orig_inline_split = inline_splits
        .as_mut()
        .and_then(|s| s.splits.get_mut(target_idx))
        .and_then(Option::take);
    let shadow_splits = inline_splits
        .as_ref()
        .filter(|s| s.splits.iter().any(Option::is_some));
    let shadow_res = render_sanitized(sanitized_messages, shadow_splits);
    if let Some(slot) = sanitized_messages.get_mut(target_idx) {
        slot.content = original;
        slot.images = orig_images;
        slot.audio = orig_audio;
    }
    if let Some(split) = orig_inline_split
        && let Some(slot) = inline_splits
            .as_mut()
            .and_then(|s| s.splits.get_mut(target_idx))
    {
        *slot = Some(split);
    }

    let shadow = match shadow_res {
        Ok(rendered) => rendered,
        Err(err) => {
            warn!(
                target_idx,
                error = %err,
                "prefix breakpoint shadow render failed; skipping candidate"
            );
            return None;
        }
    };

    let byte_pos = longest_common_utf8_prefix_bytes(full_text, &shadow);
    if byte_pos == 0 || byte_pos >= full_text.len() {
        return None;
    }
    // Guard against accidental earlier divergence (e.g. a template branching on
    // target content before reaching `target_idx`): the shadow must diverge
    // immediately at the sentinel insertion point.
    if !shadow
        .get(byte_pos..)
        .is_some_and(|rest| rest.starts_with(&sentinel))
    {
        return None;
    }
    Some(byte_pos)
}

/// Probe the rendered UTF-8 byte offset corresponding to `byte_offset` inside
/// `raw_messages[message_index].content`.
///
/// Works uniformly for both interior splits (`0 < byte_offset < len`) and
/// end-of-message boundaries (`byte_offset == len`) by replacing only the
/// sanitized suffix after `byte_offset` with a collision-free ASCII sentinel.
/// Fails open (`None`) if the hint is out of bounds, not a UTF-8 char boundary,
/// straddles a stripped/substituted control marker, or triggers an earlier
/// template divergence.
fn probe_message_byte_offset<F>(
    full_text: &str,
    raw_messages: &[ChatMessage],
    sanitized_messages: &mut [ChatMessage],
    inline_splits: Option<&InlineImageSplits>,
    control_markers: &[&str],
    message_index: usize,
    byte_offset: usize,
    render_sanitized: &F,
) -> Option<usize>
where
    F: Fn(&[ChatMessage], Option<&InlineImageSplits>) -> std::result::Result<String, String>,
{
    let raw_content = raw_messages.get(message_index)?.content.as_str();
    if byte_offset == 0
        || byte_offset > raw_content.len()
        || !raw_content.is_char_boundary(byte_offset)
    {
        return None;
    }

    let head_raw = &raw_content[..byte_offset];
    let tail_raw = &raw_content[byte_offset..];
    let sanitized_head = Qwen3Tokenizer::sanitize_marker_content(
        &Qwen3Tokenizer::sanitize_chatml_content(head_raw),
        control_markers,
    );
    if sanitized_head.is_empty() {
        return None;
    }
    let sanitized_tail_check = Qwen3Tokenizer::sanitize_marker_content(
        &Qwen3Tokenizer::sanitize_chatml_content(tail_raw),
        control_markers,
    );
    let sanitized_content = sanitized_messages.get(message_index)?.content.as_str();
    let sanitized_tail = sanitized_content.strip_prefix(&sanitized_head)?;
    if sanitized_tail != sanitized_tail_check {
        return None;
    }
    let tail_is_blank = sanitized_tail.trim().is_empty();

    let sentinel = make_unique_sentinel(full_text, raw_messages, tail_raw, sanitized_tail)?;
    let shadow_content = format!("{sanitized_head}{sentinel}");

    let slot = sanitized_messages.get_mut(message_index)?;
    let original = std::mem::replace(&mut slot.content, shadow_content);
    let shadow_res = render_sanitized(sanitized_messages, inline_splits);
    if let Some(slot) = sanitized_messages.get_mut(message_index) {
        slot.content = original;
    }

    let shadow = match shadow_res {
        Ok(rendered) => rendered,
        Err(err) => {
            warn!(
                message_index,
                byte_offset,
                error = %err,
                "prefix breakpoint hint shadow render failed; skipping candidate"
            );
            return None;
        }
    };

    let byte_pos = longest_common_utf8_prefix_bytes(full_text, &shadow);
    if byte_pos == 0 || byte_pos >= full_text.len() {
        return None;
    }
    let rest = shadow.get(byte_pos..)?;
    if rest.starts_with(&sentinel) {
        return Some(byte_pos);
    }
    // When `sanitized_tail` is empty or whitespace-only and the template runs
    // `| trim` on `message.content`, `full_text` trims trailing whitespace from
    // `sanitized_head` while `shadow` preserves it before the ASCII sentinel.
    if tail_is_blank {
        let trimmed = rest.trim_start();
        let skipped_ws = &rest[..rest.len() - trimmed.len()];
        if !skipped_ws.is_empty()
            && sanitized_head.ends_with(skipped_ws)
            && trimmed.starts_with(&sentinel)
        {
            return Some(byte_pos);
        }
    }
    None
}

/// Merge structural (`BP1`, `BP2`), priority hints (e.g. final leading-user
/// `<system-reminder>` | query split), and ordinary client/server hint token
/// offsets into a strictly ascending list capped at `max_breakpoints`.
///
/// Candidates are accepted in strict tier order:
/// 1. `structural` (`BP1`, `BP2`)
/// 2. `priority_hints` (sorted ascending)
/// 3. `ordinary_hints` (sorted ascending)
///
/// Every accepted breakpoint enforces `min_tokens <= tok < total_tokens` and
/// `>= min_tokens` spacing against every already-accepted breakpoint, so an
/// ordinary hint can never crowd out structural anchors or a priority split.
pub(crate) fn merge_prefix_breakpoints(
    structural: Vec<usize>,
    mut priority_hints: Vec<usize>,
    mut ordinary_hints: Vec<usize>,
    total_tokens: usize,
    min_tokens: usize,
    max_breakpoints: usize,
) -> Vec<u32> {
    let mut accepted: Vec<usize> = Vec::with_capacity(max_breakpoints);
    let mut accept_tier = |candidates: Vec<usize>| {
        for tok in candidates {
            if accepted.len() >= max_breakpoints {
                break;
            }
            if tok >= min_tokens
                && tok < total_tokens
                && accepted
                    .iter()
                    .all(|&existing| existing != tok && existing.abs_diff(tok) >= min_tokens)
            {
                accepted.push(tok);
            }
        }
    };
    accept_tier(structural);
    priority_hints.sort_unstable();
    priority_hints.dedup();
    accept_tier(priority_hints);
    ordinary_hints.sort_unstable();
    ordinary_hints.dedup();
    accept_tier(ordinary_hints);
    accepted.sort_unstable();
    accepted
        .into_iter()
        .filter_map(|offset| u32::try_from(offset).ok())
        .collect()
}

impl Qwen3Tokenizer {
    /// Render `messages` through the checkpoint Jinja template, encode once to
    /// token IDs, and extract up to four static-prefix breakpoints (`>= 2048`
    /// and `< tokens.len()`).
    ///
    /// Token IDs are bit-exact with [`Self::apply_chat_template_with_config`].
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn apply_chat_template_with_breakpoints(
        &self,
        messages: &[ChatMessage],
        add_generation_prompt: bool,
        config: &crate::engine::types::ChatConfig,
        preserve_thinking: bool,
    ) -> Result<(Vec<u32>, Vec<u32>)> {
        self.apply_chat_template_with_breakpoints_default(
            messages,
            add_generation_prompt,
            config,
            preserve_thinking,
        )
    }

    /// Render `messages` through the checkpoint Jinja template, encode once to
    /// token IDs, and extract up to four static-prefix breakpoints (`>= 2048`
    /// and `< tokens.len()`).
    ///
    /// Token IDs are bit-exact with [`Self::apply_chat_template_with_config`].
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn apply_chat_template_with_breakpoints(
        &self,
        messages: &[ChatMessage],
        add_generation_prompt: bool,
        config: &crate::engine::types::ChatConfig,
        preserve_thinking: bool,
    ) -> Result<(Vec<u32>, Vec<u32>)> {
        self.apply_chat_template_with_breakpoints_default(
            messages,
            add_generation_prompt,
            config,
            preserve_thinking,
        )
    }

    fn apply_chat_template_with_breakpoints_default(
        &self,
        messages: &[ChatMessage],
        add_generation_prompt: bool,
        config: &crate::engine::types::ChatConfig,
        preserve_thinking: bool,
    ) -> Result<(Vec<u32>, Vec<u32>)> {
        let (tokens, breakpoints, _) = self.apply_chat_template_with_breakpoints_inner(
            messages,
            add_generation_prompt,
            config,
            preserve_thinking,
            MIN_STRUCTURAL_PREFIX_BREAKPOINT_TOKENS,
            false,
        )?;
        Ok((tokens, breakpoints))
    }

    /// [`Self::apply_chat_template_with_breakpoints`] with the generation
    /// prompt, plus the prompt's counted parts from the same tokenize.
    pub(crate) fn apply_chat_template_with_breakpoints_counted(
        &self,
        messages: &[ChatMessage],
        config: &crate::engine::types::ChatConfig,
        preserve_thinking: bool,
    ) -> Result<(
        Vec<u32>,
        Vec<u32>,
        Option<crate::engine::prompt_parts::PendingPromptParts>,
    )> {
        self.apply_chat_template_with_breakpoints_inner(
            messages,
            true,
            config,
            preserve_thinking,
            MIN_STRUCTURAL_PREFIX_BREAKPOINT_TOKENS,
            true,
        )
    }

    #[cfg(any(test, feature = "test-hooks"))]
    #[doc(hidden)]
    pub fn apply_chat_template_with_breakpoints_with_min_tokens(
        &self,
        messages: &[ChatMessage],
        add_generation_prompt: bool,
        config: &crate::engine::types::ChatConfig,
        preserve_thinking: bool,
        min_tokens: usize,
    ) -> Result<(Vec<u32>, Vec<u32>)> {
        let (tokens, breakpoints, _) = self.apply_chat_template_with_breakpoints_inner(
            messages,
            add_generation_prompt,
            config,
            preserve_thinking,
            min_tokens,
            false,
        )?;
        Ok((tokens, breakpoints))
    }

    #[allow(clippy::type_complexity)]
    fn apply_chat_template_with_breakpoints_inner(
        &self,
        messages: &[ChatMessage],
        add_generation_prompt: bool,
        config: &crate::engine::types::ChatConfig,
        preserve_thinking: bool,
        min_tokens: usize,
        count_parts: bool,
    ) -> Result<(
        Vec<u32>,
        Vec<u32>,
        Option<crate::engine::prompt_parts::PendingPromptParts>,
    )> {
        if config
            .thinking_token_budget
            .is_some_and(|budget| budget < 0)
        {
            return Err(Error::from_reason(
                "thinkingTokenBudget must be non-negative",
            ));
        }

        let inputs = RenderInputs::from_config(config, preserve_thinking);
        let (mut sanitized, sanitized_tools, mut inline_splits) =
            Self::sanitize_for_render_with_placeholder(
                messages,
                config.tools.as_deref(),
                self.control_markers,
                None,
            )
            .map_err(Error::from_reason)?;

        let bos_str = self
            .bos_token_id
            .and_then(|id| self.tokenizer.id_to_token(id))
            .unwrap_or_default();
        let eos_str = self
            .tokenizer
            .id_to_token(self.eos_token_id)
            .unwrap_or_default();
        let chat_template = self
            .chat_template
            .as_deref()
            .ok_or_else(|| Error::from_reason(MISSING_CHAT_TEMPLATE_ERROR))?;

        let render_sanitized = |msgs: &[ChatMessage],
                                splits: Option<&InlineImageSplits>|
         -> std::result::Result<String, String> {
            Self::render_chat_template_jinja2_with_content_order_with_inline_splits(
                chat_template,
                msgs,
                sanitized_tools.as_deref(),
                add_generation_prompt,
                inputs.enable_thinking,
                &bos_str,
                &eos_str,
                config
                    .multimodal_content_order
                    .unwrap_or(MultimodalContentOrder::TextThenMedia),
                None,
                inputs.render_ctx.clone(),
                splits,
            )
        };

        let full_text =
            render_sanitized(&sanitized, inline_splits.as_ref()).map_err(Error::from_reason)?;
        let history_salt = (preserve_thinking && add_generation_prompt)
            .then(|| crate::engine::params::cache_salt(config.cache_salt.as_deref()));
        let (tokens, offsets) =
            self.encode_prompt_with_history(full_text.as_str(), history_salt)?;

        let parts = if count_parts {
            crate::engine::prompt_parts::count_jinja(
                self,
                messages,
                config,
                preserve_thinking,
                &full_text,
                &tokens,
                &offsets,
            )
        } else {
            None
        };

        if messages.is_empty() || tokens.len() <= min_tokens {
            return Ok((tokens, Vec::new(), parts));
        }

        let first_non_sys = messages
            .iter()
            .position(|m| !is_system_or_developer(m))
            .unwrap_or(messages.len());
        let has_any_media = has_media(messages);
        if has_any_media && has_media(&messages[..first_non_sys]) {
            return Ok((tokens, Vec::new(), parts));
        }

        let leading_user_count = messages[first_non_sys..]
            .iter()
            .take_while(|m| is_plain_leading_user(m))
            .count();
        let has_tools = config.tools.as_ref().is_some_and(|t| !t.is_empty());

        let bp1_target_idx = if first_non_sys < messages.len()
            && (first_non_sys > 0 || has_tools)
            && leading_user_count >= 1
        {
            Some(first_non_sys)
        } else {
            None
        };
        // Keep BP2 and intra-message hints disabled on media turns so only the
        // pure-text leading system/tools preamble (`BP1`) is emitted.
        let bp2_target_idx = if !has_any_media && leading_user_count >= 2 {
            Some(first_non_sys + leading_user_count - 1)
        } else {
            None
        };

        let raw_hints = if has_any_media {
            &[][..]
        } else {
            config.prefix_breakpoint_hints.as_deref().unwrap_or(&[])
        };
        let selected_hints = select_input_prefix_breakpoint_hints(raw_hints);

        if bp1_target_idx.is_none() && bp2_target_idx.is_none() && selected_hints.is_empty() {
            return Ok((tokens, Vec::new(), parts));
        }

        let offsets = offsets.as_slice();
        let total = tokens.len();
        let mut structural_candidates: Vec<usize> = Vec::with_capacity(2);

        if let Some(target_idx) = bp1_target_idx
            && let Some(byte_pos) = probe_message_start_byte(
                &full_text,
                messages,
                &mut sanitized,
                &mut inline_splits,
                target_idx,
                &render_sanitized,
            )
        {
            structural_candidates.push(byte_offset_to_token_count(offsets, byte_pos));
        }

        if let Some(target_idx) = bp2_target_idx
            && let Some(byte_pos) = probe_message_start_byte(
                &full_text,
                messages,
                &mut sanitized,
                &mut inline_splits,
                target_idx,
                &render_sanitized,
            )
        {
            structural_candidates.push(byte_offset_to_token_count(offsets, byte_pos));
        }

        let mut priority_hint_candidates: Vec<usize> = Vec::new();
        let mut ordinary_hint_candidates: Vec<usize> = Vec::with_capacity(selected_hints.len());
        for hint in selected_hints {
            if let Some(byte_pos) = probe_message_byte_offset(
                &full_text,
                messages,
                &mut sanitized,
                inline_splits.as_ref(),
                self.control_markers,
                hint.message_index as usize,
                hint.byte_offset as usize,
                &render_sanitized,
            ) {
                let tok = byte_offset_to_token_count(offsets, byte_pos);
                if hint.priority == Some(true) {
                    priority_hint_candidates.push(tok);
                } else {
                    ordinary_hint_candidates.push(tok);
                }
            }
        }

        let breakpoints = merge_prefix_breakpoints(
            structural_candidates,
            priority_hint_candidates,
            ordinary_hint_candidates,
            total,
            min_tokens,
            MAX_PREFIX_BREAKPOINTS,
        );

        Ok((tokens, breakpoints, parts))
    }
}
