//! A prompt's tokens by kind, counted where the prompt is rendered.
//!
//! A Jinja render is counted from the token offsets of the one tokenize the
//! turn already pays for. Each message field is located by a shadow render
//! that swaps the field for a sentinel; the tool definitions, tool calls and
//! pictures by the shadow renders that leave them out. Template markup between
//! two messages splits before the template's turn-opening token. Any render
//! the alignment cannot explain gives no count rather than a wrong one.

use std::collections::HashMap;

use napi::bindgen_prelude::Uint8Array;

use crate::engine::types::{ChatConfig, PromptMessageTokens, PromptParts};
use crate::tokenizer::{ChatMessage, Qwen3Tokenizer};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PromptRole {
    System,
    User,
    Assistant,
    Tool,
}

impl PromptRole {
    /// The kind a rendered role counts as; the render maps unknown roles to `user`.
    pub(crate) fn of(role: &str) -> Self {
        match role {
            "system" | "developer" => Self::System,
            "assistant" => Self::Assistant,
            "tool" => Self::Tool,
            _ => Self::User,
        }
    }

    fn name(self) -> &'static str {
        match self {
            Self::System => "system",
            Self::User => "user",
            Self::Assistant => "assistant",
            Self::Tool => "tool",
        }
    }
}

/// Where one counted token belongs inside its message.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum MessagePart {
    Body,
    Thinking,
    ToolCall,
    Image,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct MessageTally {
    pub tokens: u32,
    pub thinking: u32,
    pub tool_calls: u32,
    pub images: u32,
}

impl MessageTally {
    pub(crate) fn add(&mut self, part: MessagePart, n: u32) -> Option<()> {
        self.tokens = self.tokens.checked_add(n)?;
        let slot = match part {
            MessagePart::Body => return Some(()),
            MessagePart::Thinking => &mut self.thinking,
            MessagePart::ToolCall => &mut self.tool_calls,
            MessagePart::Image => &mut self.images,
        };
        *slot = slot.checked_add(n)?;
        Some(())
    }
}

/// A render's count, before the turn reports its prompt size.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct PendingPromptParts {
    roles: Vec<PromptRole>,
    tallies: Vec<MessageTally>,
    /// Messages whose pictures the model may expand after the render.
    image_messages: Vec<usize>,
    tools: u32,
    opener: u32,
    rendered: u32,
    listed: bool,
}

impl PendingPromptParts {
    pub(crate) fn new(
        roles: Vec<PromptRole>,
        tallies: Vec<MessageTally>,
        image_messages: Vec<usize>,
        tools: u32,
        opener: u32,
    ) -> Option<Self> {
        if roles.len() != tallies.len() || roles.is_empty() {
            return None;
        }
        let mut rendered = tools.checked_add(opener)?;
        for tally in &tallies {
            rendered = rendered.checked_add(tally.tokens)?;
        }
        Some(Self {
            roles,
            tallies,
            image_messages,
            tools,
            opener,
            rendered,
            listed: true,
        })
    }

    /// Keep the kinds but give no per-message list.
    fn unlisted(mut self) -> Self {
        self.listed = false;
        self
    }

    pub(crate) fn rendered(&self) -> u32 {
        self.rendered
    }

    /// The parts of the prompt the turn reports as `prompt_tokens`. A larger
    /// count than the render is the pictures' expansion; any other mismatch
    /// gives no parts.
    pub(crate) fn settle(&self, prompt_tokens: u32) -> Option<PromptParts> {
        let extra = prompt_tokens.checked_sub(self.rendered)?;
        if extra > 0 && self.image_messages.is_empty() {
            return None;
        }
        let mut tallies = self.tallies.clone();
        let single = match self.image_messages.as_slice() {
            [only] if extra > 0 => Some(*only),
            _ => None,
        };
        if let Some(index) = single {
            tallies.get_mut(index)?.add(MessagePart::Image, extra)?;
        }
        let mut parts = PromptParts {
            system: 0,
            tools: self.tools,
            user: 0,
            thinking: 0,
            text: self.opener,
            tool_calls: 0,
            tool_results: 0,
            images: 0,
            opener: self.opener,
            messages: None,
        };
        for (role, tally) in self.roles.iter().zip(&tallies) {
            parts.images = parts.images.checked_add(tally.images)?;
            let rest = tally
                .tokens
                .checked_sub(tally.images)?
                .checked_sub(tally.thinking)?
                .checked_sub(tally.tool_calls)?;
            parts.thinking = parts.thinking.checked_add(tally.thinking)?;
            parts.tool_calls = parts.tool_calls.checked_add(tally.tool_calls)?;
            let slot = match role {
                PromptRole::System => &mut parts.system,
                PromptRole::User => &mut parts.user,
                PromptRole::Assistant => &mut parts.text,
                PromptRole::Tool => &mut parts.tool_results,
            };
            *slot = slot.checked_add(rest)?;
        }
        if extra > 0 && single.is_none() {
            parts.images = parts.images.checked_add(extra)?;
        } else if self.listed {
            parts.messages = Some(
                self.roles
                    .iter()
                    .zip(&tallies)
                    .map(|(role, tally)| PromptMessageTokens {
                        role: role.name().to_string(),
                        tokens: tally.tokens,
                        thinking: tally.thinking,
                        tool_calls: tally.tool_calls,
                        images: tally.images,
                    })
                    .collect(),
            );
        }
        let sum = [
            parts.system,
            parts.tools,
            parts.user,
            parts.thinking,
            parts.text,
            parts.tool_calls,
            parts.tool_results,
            parts.images,
        ]
        .iter()
        .try_fold(0u32, |sum, n| sum.checked_add(*n))?;
        (sum == prompt_tokens).then_some(parts)
    }
}

// =====================================================================
// Jinja renders
// =====================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Field {
    Content,
    Reasoning,
}

/// The field texts the render writes, by message, after its sanitizing.
struct Fields {
    roles: Vec<PromptRole>,
    content: Vec<String>,
    reasoning: Vec<Option<String>>,
}

struct Sentinels {
    prefix: String,
    by_text: HashMap<String, (usize, Field)>,
}

impl Sentinels {
    fn new(rendered: &str, fields: &Fields) -> Option<Self> {
        let salt = (0u32..1024).find(|salt| !rendered.contains(&Self::prefix_for(*salt)))?;
        let prefix = Self::prefix_for(salt);
        let mut by_text = HashMap::new();
        for index in 0..fields.roles.len() {
            if !fields.content[index].is_empty() {
                by_text.insert(format!("{prefix}{index}c__"), (index, Field::Content));
            }
            if fields.roles[index] == PromptRole::Assistant
                && fields.reasoning[index]
                    .as_deref()
                    .is_some_and(|text| !text.is_empty())
            {
                by_text.insert(format!("{prefix}{index}r__"), (index, Field::Reasoning));
            }
        }
        Some(Self { prefix, by_text })
    }

    fn prefix_for(salt: u32) -> String {
        format!("__mlx_part_{salt}_")
    }

    fn text_for(&self, index: usize, field: Field) -> Option<String> {
        let suffix = match field {
            Field::Content => 'c',
            Field::Reasoning => 'r',
        };
        let text = format!("{}{index}{suffix}__", self.prefix);
        self.by_text.contains_key(&text).then_some(text)
    }

    /// Every sentinel in `shadow`, in order: `(start, end, message, field)`.
    fn scan(&self, shadow: &str) -> Option<Vec<(usize, usize, usize, Field)>> {
        let mut out = Vec::new();
        let mut cursor = 0;
        while let Some(found) = shadow[cursor..].find(&self.prefix) {
            let start = cursor + found;
            let after = start + self.prefix.len();
            let close = shadow[after..].find("__")?;
            let end = after + close + 2;
            let (index, field) = *self.by_text.get(&shadow[start..end])?;
            out.push((start, end, index, field));
            cursor = end;
        }
        Some(out)
    }
}

#[derive(Clone, Copy)]
struct Variant {
    calls: bool,
    images: bool,
}

fn tiny_media(clips: &Option<Vec<Uint8Array>>, keep: bool) -> Option<Vec<Uint8Array>> {
    clips
        .as_ref()
        .filter(|_| keep)
        .map(|clips| clips.iter().map(|_| Uint8Array::new(vec![0])).collect())
}

fn shadow_messages(
    messages: &[ChatMessage],
    sentinels: &Sentinels,
    variant: Variant,
) -> Vec<ChatMessage> {
    messages
        .iter()
        .enumerate()
        .map(|(index, message)| ChatMessage {
            role: message.role.clone(),
            content: sentinels
                .text_for(index, Field::Content)
                .unwrap_or_else(|| message.content.clone()),
            tool_calls: message.tool_calls.clone().filter(|_| variant.calls),
            tool_call_id: message.tool_call_id.clone(),
            is_error: message.is_error,
            reasoning_content: sentinels
                .text_for(index, Field::Reasoning)
                .or_else(|| message.reasoning_content.clone()),
            thinking_enabled: message.thinking_enabled,
            images: tiny_media(&message.images, variant.images),
            audio: tiny_media(&message.audio, true),
        })
        .collect()
}

/// A run of shadow text that the original render copies at `original`.
#[derive(Clone, Copy)]
struct Segment {
    shadow: usize,
    len: usize,
    original: usize,
}

struct Alignment {
    /// `(start, end, message, field)` in the original render.
    fields: Vec<(usize, usize, usize, Field)>,
    segments: Vec<Segment>,
    /// The message of each sentinel occurrence, in shadow order.
    occurrence_messages: Vec<usize>,
}

/// How the render may have written `text`: verbatim, or trimmed.
fn field_candidates(text: &str) -> Vec<&str> {
    let mut out: Vec<&str> = Vec::with_capacity(7);
    for candidate in [
        text,
        text.trim(),
        text.trim_start(),
        text.trim_end(),
        text.trim_matches('\n'),
        text.trim_start_matches('\n'),
        text.trim_end_matches('\n'),
    ] {
        if !out.contains(&candidate) {
            out.push(candidate);
        }
    }
    out
}

fn align(
    original: &str,
    shadow: &str,
    sentinels: &Sentinels,
    fields: &Fields,
) -> Option<Alignment> {
    let occurrences = sentinels.scan(shadow)?;
    let mut alignment = Alignment {
        fields: Vec::with_capacity(occurrences.len()),
        segments: Vec::with_capacity(occurrences.len() + 1),
        occurrence_messages: Vec::with_capacity(occurrences.len()),
    };
    let mut shadow_cursor = 0;
    let mut original_cursor = 0;
    for (position, &(start, end, index, field)) in occurrences.iter().enumerate() {
        let common = &shadow[shadow_cursor..start];
        if !original[original_cursor..].starts_with(common) {
            return None;
        }
        alignment.segments.push(Segment {
            shadow: shadow_cursor,
            len: common.len(),
            original: original_cursor,
        });
        original_cursor += common.len();
        let next_start = occurrences
            .get(position + 1)
            .map_or(shadow.len(), |next| next.0);
        let next_common = &shadow[end..next_start];
        let text = match field {
            Field::Content => fields.content[index].as_str(),
            Field::Reasoning => fields.reasoning[index].as_deref()?,
        };
        let rest = &original[original_cursor..];
        let written = field_candidates(text).into_iter().find(|candidate| {
            rest.starts_with(candidate) && rest[candidate.len()..].starts_with(next_common)
        })?;
        alignment.fields.push((
            original_cursor,
            original_cursor + written.len(),
            index,
            field,
        ));
        alignment.occurrence_messages.push(index);
        original_cursor += written.len();
        shadow_cursor = end;
    }
    let tail = &shadow[shadow_cursor..];
    if &original[original_cursor..] != tail {
        return None;
    }
    alignment.segments.push(Segment {
        shadow: shadow_cursor,
        len: tail.len(),
        original: original_cursor,
    });
    Some(alignment)
}

/// The text `variant` lacks, per segment of `shadow`: `(segment, start, end)`
/// in shadow coordinates.
fn missing_in(
    shadow: &str,
    variant: &str,
    sentinels: &Sentinels,
) -> Option<Vec<(usize, usize, usize)>> {
    let ours = sentinels.scan(shadow)?;
    let theirs = sentinels.scan(variant)?;
    if ours.len() != theirs.len()
        || ours
            .iter()
            .zip(&theirs)
            .any(|(a, b)| a.2 != b.2 || a.3 != b.3)
    {
        return None;
    }
    let bounds = |occurrences: &[(usize, usize, usize, Field)], len: usize| {
        let mut out = Vec::with_capacity(occurrences.len() + 1);
        let mut cursor = 0;
        for &(start, end, _, _) in occurrences {
            out.push((cursor, start));
            cursor = end;
        }
        out.push((cursor, len));
        out
    };
    let mut regions = Vec::new();
    for (segment, (a, b)) in bounds(&ours, shadow.len())
        .into_iter()
        .zip(bounds(&theirs, variant.len()))
        .enumerate()
    {
        let ours = &shadow.as_bytes()[a.0..a.1];
        let theirs = &variant.as_bytes()[b.0..b.1];
        if ours == theirs {
            continue;
        }
        let limit = ours.len().min(theirs.len());
        let prefix = ours.iter().zip(theirs).take_while(|(x, y)| x == y).count();
        let suffix = ours
            .iter()
            .rev()
            .zip(theirs.iter().rev())
            .take(limit - prefix)
            .take_while(|(x, y)| x == y)
            .count();
        if prefix + suffix < ours.len() {
            regions.push((segment, a.0 + prefix, a.1 - suffix));
        }
    }
    Some(regions)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Label {
    Gap,
    Tools,
    Message(usize, MessagePart),
}

struct Region {
    start: usize,
    end: usize,
    label: Label,
}

/// The one message `has` picks between the segment's two fields. A message's
/// calls and pictures render after its first field, so the message that owns
/// the closing field is left out.
fn owner_of(
    segment: usize,
    alignment: &Alignment,
    message_count: usize,
    has: impl Fn(usize) -> bool,
) -> Option<usize> {
    let low = segment
        .checked_sub(1)
        .and_then(|i| alignment.occurrence_messages.get(i).copied())
        .unwrap_or(0);
    let high = match alignment.occurrence_messages.get(segment).copied() {
        Some(next) if next == low => next + 1,
        Some(next) => next,
        None => message_count,
    };
    let mut found = None;
    for index in low..high {
        if has(index) {
            if found.is_some() {
                return None;
            }
            found = Some(index);
        }
    }
    found
}

fn to_original(
    alignment: &Alignment,
    segment: usize,
    start: usize,
    end: usize,
) -> Option<(usize, usize)> {
    let segment = alignment.segments.get(segment)?;
    let offset = start.checked_sub(segment.shadow)?;
    let len = end.checked_sub(start)?;
    if offset + len > segment.len {
        return None;
    }
    Some((segment.original + offset, segment.original + offset + len))
}

/// Count a Jinja render. `rendered`, `ids` and `offsets` are the turn's own
/// render and its one tokenize.
pub(crate) fn count_jinja(
    tok: &Qwen3Tokenizer,
    messages: &[ChatMessage],
    config: &ChatConfig,
    preserve_thinking: bool,
    rendered: &str,
    ids: &[u32],
    offsets: &[(usize, usize)],
) -> Option<PendingPromptParts> {
    if messages.is_empty() || ids.len() != offsets.len() {
        return None;
    }
    let raw = tok.rendered_fields(messages);
    let fields = Fields {
        roles: raw
            .iter()
            .map(|(role, _, _)| PromptRole::of(role))
            .collect(),
        content: raw.iter().map(|(_, content, _)| content.clone()).collect(),
        reasoning: raw.into_iter().map(|(_, _, reasoning)| reasoning).collect(),
    };
    let sentinels = Sentinels::new(rendered, &fields)?;
    let render = |variant: Variant, config: &ChatConfig| -> Option<String> {
        let shadow = shadow_messages(messages, &sentinels, variant);
        tok.render_chat_template_with_config(&shadow, true, config, preserve_thinking)
            .ok()
    };
    let full = Variant {
        calls: true,
        images: true,
    };
    let shadow = render(full, config)?;
    let alignment = align(rendered, &shadow, &sentinels, &fields)?;

    let mut regions: Vec<Region> = alignment
        .fields
        .iter()
        .map(|&(start, end, index, field)| Region {
            start,
            end,
            label: Label::Message(
                index,
                match field {
                    Field::Content => MessagePart::Body,
                    Field::Reasoning => MessagePart::Thinking,
                },
            ),
        })
        .collect();

    if config.tools.as_ref().is_some_and(|tools| !tools.is_empty()) {
        let bare = ChatConfig {
            tools: None,
            ..config.clone()
        };
        let variant = render(full, &bare)?;
        for (segment, start, end) in missing_in(&shadow, &variant, &sentinels)? {
            let (start, end) = to_original(&alignment, segment, start, end)?;
            regions.push(Region {
                start,
                end,
                label: Label::Tools,
            });
        }
    }
    let has_calls = |index: usize| {
        messages[index]
            .tool_calls
            .as_ref()
            .is_some_and(|calls| !calls.is_empty())
    };
    let has_images = |index: usize| {
        messages[index]
            .images
            .as_ref()
            .is_some_and(|images| !images.is_empty())
    };
    for (part, without, has) in [
        (
            MessagePart::ToolCall,
            Variant {
                calls: false,
                images: true,
            },
            &has_calls as &dyn Fn(usize) -> bool,
        ),
        (
            MessagePart::Image,
            Variant {
                calls: true,
                images: false,
            },
            &has_images as &dyn Fn(usize) -> bool,
        ),
    ] {
        if !(0..messages.len()).any(has) {
            continue;
        }
        let variant = render(without, config)?;
        for (segment, start, end) in missing_in(&shadow, &variant, &sentinels)? {
            let owner = owner_of(segment, &alignment, messages.len(), has)?;
            let (start, end) = to_original(&alignment, segment, start, end)?;
            regions.push(Region {
                start,
                end,
                label: Label::Message(owner, part),
            });
        }
    }
    regions.sort_by_key(|region| region.start);
    if regions.windows(2).any(|pair| pair[1].start < pair[0].end) {
        return None;
    }

    let mut labels = Vec::with_capacity(ids.len());
    let mut next = 0;
    for &(start, _) in offsets {
        while next < regions.len() && regions[next].end <= start {
            next += 1;
        }
        labels.push(match regions.get(next) {
            Some(region) if region.start <= start => region.label,
            _ => Label::Gap,
        });
    }

    let opener = tok.turn_opener_id(config);
    let mut tallies = vec![MessageTally::default(); messages.len()];
    let mut tools = 0u32;
    let mut opener_tokens = 0u32;
    let mut left: Option<usize> = None;
    let mut index = 0;
    while index < labels.len() {
        if let Label::Message(owner, part) = labels[index] {
            tallies[owner].add(part, 1)?;
            left = Some(owner);
            index += 1;
            continue;
        }
        let start = index;
        while index < labels.len() && !matches!(labels[index], Label::Message(..)) {
            index += 1;
        }
        let right = match labels.get(index) {
            Some(Label::Message(owner, _)) => Some(*owner),
            _ => None,
        };
        let split = (start..index)
            .rev()
            .find(|&at| labels[at] == Label::Gap && Some(ids[at]) == opener);
        for (at, label) in labels.iter().enumerate().take(index).skip(start) {
            if *label == Label::Tools {
                tools = tools.checked_add(1)?;
                continue;
            }
            let before_split = split.is_none_or(|split| at < split);
            let target = match (left, right) {
                (Some(l), Some(r)) if l == r => Some(l),
                (None, right) => right,
                (Some(l), None) => {
                    if before_split {
                        Some(l)
                    } else {
                        None
                    }
                }
                (Some(l), Some(r)) => {
                    if split.is_some() && before_split {
                        Some(l)
                    } else {
                        Some(r)
                    }
                }
            };
            match target {
                Some(owner) => tallies[owner].add(MessagePart::Body, 1)?,
                None if left.is_some() => opener_tokens = opener_tokens.checked_add(1)?,
                None => return None,
            }
        }
    }

    // A message with no counted token (e.g. an empty tool result) had its markup
    // given to a neighbour: its size is unknown, and its kind is safe only beside its own kind.
    let mut anchored = vec![false; messages.len()];
    let mut in_order = true;
    let mut last = 0;
    for label in &labels {
        if let Label::Message(owner, _) = *label {
            anchored[owner] = true;
            in_order &= owner >= last;
            last = owner;
        }
    }
    let listed = anchored.iter().all(|&a| a);
    if !listed {
        if !in_order {
            return None;
        }
        for lost in (0..messages.len()).filter(|&i| !anchored[i]) {
            let same = |i: usize| fields.roles[i] == fields.roles[lost];
            let left = (0..lost).rev().find(|&i| anchored[i]);
            let right = (lost + 1..messages.len()).find(|&i| anchored[i]);
            if !right.is_some_and(same) || !left.is_none_or(same) {
                return None;
            }
        }
    }

    let image_messages = (0..messages.len()).filter(|&i| has_images(i)).collect();
    let pending =
        PendingPromptParts::new(fields.roles, tallies, image_messages, tools, opener_tokens)?;
    let pending = if listed { pending } else { pending.unlisted() };
    (pending.rendered() as usize == ids.len()).then_some(pending)
}

#[cfg(test)]
#[path = "prompt_parts_tests.rs"]
mod tests;
