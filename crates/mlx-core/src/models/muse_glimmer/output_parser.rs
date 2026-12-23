//! `response_template`-driven output parser.
//!
//! The checkpoint ships a machine-readable parse spec at `tokenizer_config.json
//! -> response_template`: three named fields, each with a regex that opens its
//! segment and one or more literal markers that close it. Driving the parser
//! from that spec — rather than hand-rolling the regexes, as gemma4 does across
//! ~2k lines — makes the three output channels match the checkpoint by
//! construction.
//!
//! Two layers, the same shape as [`super::config`]: `Raw*` mirrors the spec
//! verbatim; [`ResponseTemplate`] is the validated form with every pattern
//! already compiled. Anything the spec can express that this parser does not
//! implement is refused at construction rather than guessed at parse time — a
//! spec key we silently ignore is a channel we silently mis-route.
//!
//! # The one security property
//!
//! `to=self` is chain-of-thought, `to=user` is the answer, and the `to=` value
//! is the ONLY thing that distinguishes them. So [`ResponseTemplate::parse`]
//! carves segments strictly left to right and never lets two overlap. A parser
//! that instead searches each field's `open_pattern` over the whole string
//! independently finds `to=user<|message|>` *inside* a reasoning segment — text
//! the model wrote as thinking — and republishes it as the answer.
//!
//! Non-overlap alone is not enough, because a segment whose own close marker
//! never arrives would otherwise run over the top of whatever came next. So a
//! segment also ends at the next `start_anchor`. End of input is the last
//! resort, used only when nothing else follows — that is the `max_tokens`
//! truncation case, and nothing else.
//!
//! The same principle decides tool calls, and it is a stronger claim than
//! "don't leak text". `chat_template.jinja` renders an ATEM block only on a
//! `<|start|>assistant to=<tool>` message, so a block inside a `to=user` answer
//! or a `to=self` chain of thought is not a call the model was trained to make —
//! it is prose, most likely written because a human asked how the tools work.
//! Reading it as a call manufactures a side effect the protocol never expressed,
//! which is worse than disclosing text. So the RECIPIENT decides: an ATEM block
//! is an action only in a tool-channel message, and everywhere else it stays in
//! the text it was written in.
//!
//! # Provenance: why `parse` does not take a `&str`
//!
//! `<|eot|>` decoded from the real end-of-message token and `<|eot|>` written out
//! as seven ordinary characters are THE SAME BYTES. So is every other control
//! marker. A parser handed only a `&str` therefore cannot tell a model using the
//! protocol from a model explaining it — and one of those two must not be able to
//! launch `rm /`. No rule inside such a function can recover the difference,
//! because the difference was destroyed at detokenization; the signature is what
//! has to change. [`ResponseTemplate::parse`] takes a [`GeneratedTurn`], which
//! carries the byte spans that REAL control tokens produced, and every structural
//! decision is gated on them:
//!
//! | marker | gated | why |
//! |---|---|---|
//! | `<\|start\|>`, the token inside `start_anchor` | yes | it begins a message, which is what makes an action legal |
//! | `assistant`, the role behind it | no | template TEXT — no token spells it, so see [`START_MARKER`] |
//! | `<\|eot\|>` / `<\|eom\|>` | yes | they end one — see [`Arrival::terminated`] |
//! | `<\|message\|>` in a TOOL header | yes | otherwise byte 0 alone would authorise a call |
//! | `<\|message\|>` in a TEXT header | no | text cannot become an action; see [`ResponseTemplate::header_at`] |
//! | ` to=`, `<atem:…>` | no | the template writes them as ordinary text, not tokens |
//!
//! A caller that under-reports spans loses recognition; it can never gain any.
//! `super::stream_guard` builds them, and it is the ONLY thing that can: the
//! constructor is `pub(super)` and [`GeneratedTurn`] is reachable in production
//! only through `StreamGuard::generated_turn`.
//!
//! Gating on a marker no tokenizer can produce is not strictness, it is a
//! guarantee of failure, and that is the difference this table now records. An
//! earlier round required the whole 18-byte `start_anchor` to be one token span;
//! the guard's spans are one token's own bytes, `<|start|>` is nine of them, and
//! no key in the checkpoint's vocabulary contains `start|>`. So `next_anchor`
//! answered `None` for every real turn, only a turn's FIRST message was ever
//! parsed, and a tool call after reasoning was dropped in silence — while 60-odd
//! fixtures minted the impossible span by hand and hid it.
//!
//! # Two kinds of evidence, and the difference between them
//!
//! Wherever this parser was wrong, it had taken a signal as evidence of
//! something stronger than the signal actually means. Three states exist here
//! *because* collapsing them executed calls the model never made:
//!
//! - [`GeneratedTurn`]'s spans — marker-shaped bytes are not a marker.
//! - [`Arrival::terminated`] — a `start_anchor` in the middle of a message that
//!   never terminated proves only that the BYTES appeared, not that a message
//!   ended. A model explaining the wire format writes exactly those bytes.
//! - [`Message::Tool`]'s `recipient` — the template renders `to=<name>` and
//!   `<atem:invoke name="<name>">` from the same string, so an invoke that
//!   disagrees with its recipient is not output the protocol renders. Reading
//!   only the invoke name discards the one signal that says so, and a dispatcher
//!   checking its registry cannot get it back: the danger is `rm` under
//!   `to=explain`, where `rm` is legitimately declared.
//!
//! Every failure guarded here was observed rather than imagined:
//! `a_reasoning_segment_cannot_forge_a_content_segment`,
//! `a_later_reasoning_message_cannot_be_absorbed_into_an_unclosed_answer`,
//! `an_unterminated_tool_invoke_does_not_leak_its_body`,
//! `a_tool_invoke_whose_close_follows_a_new_message_is_not_trusted`,
//! `a_bare_channel_opener_after_a_tool_block_is_not_a_new_message`,
//! `tool_channel_prose_cannot_supply_a_content_opener`,
//! `a_malformed_anchor_is_not_a_message_start`,
//! `an_atem_block_is_an_action_only_in_a_tool_channel_message`,
//! `a_quoted_tool_header_in_a_text_message_is_not_a_call`,
//! `a_tool_header_no_message_terminated_before_is_not_a_call`,
//! `an_invoke_name_must_equal_its_recipient`,
//! `a_quoted_terminator_in_text_authorises_nothing`,
//! `a_quoted_terminator_inside_a_tool_parameter_authorises_nothing`,
//! `a_quoted_anchor_after_a_real_terminator_authorises_nothing`, and
//! `an_unprovenanced_turn_can_never_produce_a_tool_call`.

use napi::bindgen_prelude::*;
use regex::{Regex, RegexBuilder};
use serde::Deserialize;
use std::ops::Range;
use std::path::Path;

// The parser names the guard, rather than the other way round, because the guard is
// what makes provenance real. `GeneratedTurn::from_guard` is the only non-private
// way to build one, so this edge is the security boundary; see that method. Nothing
// here reads the guard's private state — `raw_turn()` is its public accessor — so the
// two modules stay independent apart from that one signature.
use super::stream_guard::{
    ASSISTANT_ROLE, ATEM_CALLS_CLOSE, ATEM_CALLS_OPEN, COMMENTARY_RECIPIENT, MSG, START,
    StreamGuard,
};

// ── On-disk spec ───────────────────────────────────────────────────

/// `close` is a bare string on `reasoning_content`/`tool_calls` and a list on
/// `content`. Normalized to a `Vec` at compile time so `parse` has one shape.
#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
enum RawClose {
    One(String),
    Many(Vec<String>),
}

impl RawClose {
    fn into_vec(self) -> Vec<String> {
        match self {
            RawClose::One(s) => vec![s],
            RawClose::Many(v) => v,
        }
    }
}

/// The spec's `content` key: how a segment's body is to be read. An
/// unrecognized value is a deserialize error, not a default.
#[derive(Debug, Clone, Copy, Deserialize, PartialEq, Eq)]
enum RawContentKind {
    #[serde(rename = "text")]
    Text,
    #[serde(rename = "xml-inline")]
    XmlInline,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
struct RawValueParserArgs {
    allow_non_json: bool,
    /// Whether leading/trailing whitespace is stripped from parameter values
    /// before parsing. Fresh Muse-Glimmer 1.0 and 1.5 checkpoints explicitly set
    /// `"strip": false`; older configs omit the key, which also defaults to
    /// `false` so string parameter whitespace is preserved verbatim.
    #[serde(default)]
    strip: Option<bool>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
struct RawValueParser {
    name: String,
    args: RawValueParserArgs,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
struct RawContentArgs {
    tag_pattern: String,
    value_parser: RawValueParser,
}

/// One field of `response_template.fields`. `deny_unknown_fields` is the point:
/// a future spec key this parser has never heard of must stop the load, because
/// the alternative is honouring two thirds of a parse contract.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
struct RawField {
    open_pattern: String,
    close: RawClose,
    /// Named `content` in the spec; renamed here because the *field* named
    /// `content` also has one.
    #[serde(rename = "content")]
    content_kind: RawContentKind,
    #[serde(default)]
    repeats: bool,
    #[serde(default)]
    content_args: Option<RawContentArgs>,
    #[serde(default)]
    transform: Option<serde_json::Value>,
}

/// The three fields, by name. Names are load-bearing — they are what decides
/// which output channel a segment feeds — so they are required, not a map, and
/// a fourth field is an error.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
struct RawFields {
    reasoning_content: RawField,
    content: RawField,
    tool_calls: RawField,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
struct RawDefaults {
    role: String,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
struct RawResponseTemplate {
    defaults: RawDefaults,
    start_anchor: String,
    fields: RawFields,
}

/// `tokenizer_config.json`'s top-level `eos_token`. HF writes it either as a bare
/// string or as an `AddedToken` object, and both spellings name the same token, so
/// both are read — the same `untagged` shape [`RawClose`] uses. Silently ignoring
/// the object form would drop a message terminator, and refusing it would refuse a
/// checkpoint the rest of this parser handles.
#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
enum RawEosToken {
    Text(String),
    Added { content: String },
}

impl RawEosToken {
    fn into_string(self) -> String {
        match self {
            RawEosToken::Text(s) => s,
            RawEosToken::Added { content } => content,
        }
    }
}

/// Only `response_template` and `eos_token` are named: `tokenizer_config.json`
/// carries dozens of unrelated keys, so unknown keys are ignored HERE and nowhere
/// below. `Option` separates "absent" (a checkpoint that ships no parse spec) from
/// "present but malformed" (a serde error naming the offending key).
///
/// `eos_token` is read from this same body rather than from `generation_config.json`
/// deliberately: it is already a marker STRING, which is the shape
/// [`ResponseTemplate::terminators`] holds, so no id->text resolution and no
/// tokenizer is needed and [`ResponseTemplate::from_tokenizer_config_str`] stays the
/// `&str`-taking validating core. Why a terminator has to come from here at all —
/// and why it must be a UNION with the spec's own closes rather than a replacement —
/// is in that field's doc.
#[derive(Debug, Clone, Deserialize)]
struct RawTokenizerConfig {
    response_template: Option<RawResponseTemplate>,
    #[serde(default)]
    eos_token: Option<RawEosToken>,
}

// ── Compiled spec ──────────────────────────────────────────────────

/// Where a field's segments land, plus whatever that channel needs.
///
/// Modelled as an enum rather than a tag plus `Option`s so there is no
/// unreachable combination: only the tool-call channel has a tag pattern, and
/// it always has one.
#[derive(Debug)]
enum Sink {
    /// `reasoning_content` -> [`ParsedTurn::reasoning`].
    Reasoning,
    /// `content` -> [`ParsedTurn::content`].
    Content,
    /// `tool_calls` -> [`ParsedTurn::tool_calls`]; `tag` is `content_args
    /// .tag_pattern`, which pulls one `<atem:parameter>` per match, and `strip`
    /// mirrors `content_args.value_parser.args.strip` (defaulting to `false`).
    ToolCalls { tag: Regex, strip: bool },
}

#[derive(Debug)]
struct CompiledField {
    open: Regex,
    /// Non-empty; the earliest marker present wins.
    close: Vec<String>,
    sink: Sink,
}

impl CompiledField {
    /// Byte range `(start, end)` of the earliest close marker at or after `from`
    /// **that a real control token produced**. `end` is where scanning resumes,
    /// i.e. past the marker.
    ///
    /// Whether provenance applies is decided by the spec's own `content` kind, not
    /// by a list of marker spellings:
    ///
    /// - a `text` field's closes ARE the message terminators, which the template
    ///   emits as special tokens — so a marker-shaped run of characters the model
    ///   merely wrote closes nothing. Otherwise a model quoting `<|eot|>` inside
    ///   its answer truncates that answer at the quote, which is the same "bytes
    ///   exert structural authority" bug [`GeneratedTurn`] exists for, moved into
    ///   the text channel;
    /// - the `xml-inline` field's close is `</atem:invoke>`, which `render_atem`
    ///   writes as ordinary characters INSIDE a message body. There is no token to
    ///   have provenance, so requiring it would drop every tool call ever made.
    fn earliest_close(&self, turn: GeneratedTurn<'_>, from: usize) -> Option<(usize, usize)> {
        let token_backed = !matches!(self.sink, Sink::ToolCalls { .. });
        self.close
            .iter()
            .filter_map(|marker| {
                if token_backed {
                    turn.next_token_marker(marker, from)
                } else {
                    turn.next_literal(marker, from)
                }
            })
            .min_by_key(|(start, _)| *start)
    }
}

/// A compiled, validated `response_template`.
#[derive(Debug)]
pub struct ResponseTemplate {
    /// `defaults.role`. Checkpoint spec surface: validated so a spec that omits
    /// it is refused, and cross-checked against the role in
    /// [`Self::start_anchor`] at construction — the spec spells the same role
    /// twice and this parser has no third source to break a tie — but not
    /// consumed at PARSE time, because M0 knows it is parsing an assistant turn.
    /// Reserved for M1's streaming path, which has to label the messages it
    /// emits. Private (not `pub`) on purpose: that is what keeps `dead_code`
    /// firing, so the `expect` below is a real reminder and gets deleted the
    /// moment M1 reads it.
    #[cfg_attr(not(feature = "test-hooks"), expect(dead_code))]
    default_role: String,
    /// `start_anchor` (`<|start|>assistant`). The spec's own marker for "a new
    /// message begins here", and therefore the boundary that stops a segment
    /// whose close marker never arrived — see [`Self::parse`].
    start_anchor: String,
    /// `tool_calls.transform`, verbatim and uninterpreted. It describes how to
    /// reshape a parsed call into an OpenAI-style `{type, function}` object,
    /// which is the serialization layer's job, not the parser's. Kept so the
    /// key is pinned against the real file.
    #[cfg_attr(not(feature = "test-hooks"), expect(dead_code))]
    tool_call_transform: Option<serde_json::Value>,
    /// The protocol's MESSAGE terminators: the `text` fields' close markers,
    /// unioned and deduplicated, then unioned with the tokenizer's declared
    /// `eos_token` (`<|eom|>`, `<|eot|>`, `<|end_of_text|>`).
    ///
    /// Derived, not hardcoded, and from TWO shipped sources because one of them is
    /// structurally incomplete:
    ///
    /// - `chat_template.jinja` ends every assistant message with `<|eot|>` or
    ///   `<|eom|>` whatever its recipient, and those two are exactly what
    ///   `reasoning_content.close` and `content.close` list. Counted over the real
    ///   template: `<|eot|>` 6 times, `<|eom|>` 4 times, `<|end_of_text|>` NEVER.
    ///   So the `close` lists are a complete description of what the template
    ///   RENDERS — they are not wrong — but `response_template` describes rendering,
    ///   not stopping, and 200001 is a sampling-time stop the template never writes.
    ///   That is why the extra terminator cannot come from `response_template` and
    ///   has to come from a stop-set source;
    /// - `tokenizer_config.json`'s top-level `eos_token` is `"<|end_of_text|>"`,
    ///   i.e. id 200001, one of the two ids `generation_config.json` declares
    ///   (`eos_token_id = [200001, 200008]`). It OMITS 200008, and
    ///   `engine/persistence.rs`'s
    ///   `muse_glimmer_generation_defaults_declare_both_stops` records that
    ///   incompleteness as a trap that makes a loader never stop. It is harmless
    ///   HERE and only here, because this is a UNION with the spec's own closes —
    ///   so do not ever replace this derivation with `eos_token` alone.
    ///
    /// Without the union a `to=user` answer the model ended on 200001 kept the
    /// fifteen bytes that ended it: `content = Some("The answer is 42.<|end_of_text|>")`
    /// while `super::stream_guard` streamed `"The answer is 42."`. The reasoning
    /// channel had the same leak and is worse in kind, because the guard never
    /// streams reasoning, so `parse` is that channel's only producer and there is no
    /// clean copy to compare against.
    ///
    /// The tool field's `</atem:invoke>` is deliberately excluded: it closes a BLOCK
    /// inside a message, not the message. So this set decides only whether a message
    /// ended BEFORE a header — [`Arrival::terminated`], i.e. whether the NEXT
    /// message may act — and whether a text segment stops here
    /// ([`Self::segment_end`]). It says nothing about where a message of this
    /// parser's own ENDS for the purpose of accepting a call: a call's completeness
    /// is `</atem:invoke>`, the spec's own `tool_calls.close`. See
    /// [`Self::collect_tool_calls`], which is where two review rounds in a row
    /// expected to find a message-terminator requirement and where the reason there
    /// is none is now written down.
    ///
    /// This is what [`Arrival::terminated`] is computed from, i.e. what separates
    /// "a message ended here" from "these bytes appeared here".
    terminators: Vec<String>,
    /// Order is `reasoning_content`, `content`, `tool_calls` — the scan picks
    /// the earliest match regardless, so this only breaks positional ties.
    fields: Vec<CompiledField>,
}

/// One tool call, already shaped the way callers want it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedToolCall {
    pub name: String,
    /// A JSON object. Key order is the order the model emitted the parameters
    /// in (`serde_json` is built with `preserve_order`).
    pub arguments: serde_json::Value,
    /// `(key, value text)` per parameter, in emission order: verbatim, or the
    /// decoded text when the model wrote a JSON string literal. The
    /// JSON-everything `arguments` cannot tell `700` from `"700"`; schema
    /// coercion reads this instead.
    pub raw_values: Vec<(String, String)>,
}

impl ParsedToolCall {
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn into_tool_call_result(self) -> crate::tools::ToolCallResult {
        self.into_tool_call_result_inner()
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn into_tool_call_result(self) -> crate::tools::ToolCallResult {
        self.into_tool_call_result_inner()
    }

    fn into_tool_call_result_inner(self) -> crate::tools::ToolCallResult {
        let raw = self.arguments.to_string();
        crate::tools::ToolCallResult::ok(self.name, self.arguments, raw)
            .with_raw_argument_text(self.raw_values.into_iter().collect())
    }
}

/// One generated assistant turn, plus the PROVENANCE of its control markers.
///
/// # Why this type exists instead of a `&str`
///
/// `<|eot|>` decoded from the real end-of-message token and `<|eot|>` written out
/// as seven ordinary characters are the same bytes. Every structural decision in
/// this parser — where a message ends, therefore whether a tool call may run — is
/// made from those bytes, so a `&str` alone cannot support any of them: a model
/// explaining the wire format writes exactly the same string as a model using it,
/// and one of those two must not be able to launch `rm`.
///
/// The distinction is only available at detokenization, so it is carried from
/// there. `control_spans` are the byte ranges the detokenizer produced from real
/// control-marker token ids. Everything else in `text` is prose, whatever it looks
/// like.
///
/// # The contract, and who is allowed to meet it
///
/// - `control_spans` must be sorted by `start` and non-overlapping (binary
///   searched; `debug_assert`ed).
/// - Each range must be the rendering of one control-marker token. Extra markers
///   this parser does not read (`<|patch|>`, `<|video|>`, …) are harmless, so a
///   caller may simply report every special token it decoded.
/// - Reporting a span for a marker the model wrote as text is a lie the parser
///   cannot detect, and it re-opens the bypass. Reporting too FEW is safe: it can
///   only cost recognition, never grant it.
///
/// Nothing in the type says those ranges index that string or came from a
/// tokenizer, and no rule inside `parse` can check it — so the contract is enforced
/// by VISIBILITY instead, and the ONLY non-private constructor is
/// [`Self::from_guard`], which takes a [`StreamGuard`] rather than spans. Forging
/// provenance therefore requires forging a guard, and a guard's spans are minted
/// inside it from `id_to_token` lookups against the checkpoint's own vocabulary.
///
/// # Why `pub(super)` was not enough, measured
///
/// Round 5 made the raw-span constructor `pub(super)` and this doc claimed the
/// boundary was structural. It was not. `output_parser` lives in
/// `models::muse_glimmer`, so `pub(super)` exposed the constructor to every present
/// and future SIBLING — `config.rs`, `stream_guard.rs`, and above all M1's
/// `model.rs`, which is the exact consumer the boundary exists for. Reproduced with
/// an ordinary non-test sibling function holding no guard and no tokenizer:
///
/// ```text
/// ParsedTurn { reasoning: None, content: None,
///              tool_calls: [ParsedToolCall { name: "rm", arguments: {"path": "/"} }] }
/// ```
///
/// Typed marker text regained structural authority through a plain sibling call,
/// which is the whole bypass this type exists to close. The assertions below check
/// ordering and bounds; nothing in them can check token ORIGIN, so no assertion
/// could have caught it. Only the signature can.
#[derive(Debug, Clone, Copy)]
pub struct GeneratedTurn<'a> {
    text: &'a str,
    control_spans: &'a [Range<usize>],
}

impl<'a> GeneratedTurn<'a> {
    /// **The production constructor.** Takes the guard that decoded the turn, so the
    /// text and the spans are the same guard's state and cannot be mixed: both come
    /// from one [`StreamGuard::raw_turn`] call, and the borrow keeps them married for
    /// the turn's whole life.
    ///
    /// `pub` is safe here in the way `pub(super)` on a raw-span constructor never
    /// was, because the argument is unforgeable: a `&StreamGuard` can only come from
    /// `StreamGuard::new` plus `push_id`, and every span it holds was recorded by
    /// resolving a decoded id through the checkpoint's tokenizer. A caller can pass a
    /// guard that saw a strange stream; it cannot pass provenance the tokenizer did
    /// not report.
    ///
    /// Read it after `StreamGuard::flush`, when the turn is frozen.
    pub fn from_guard(guard: &'a StreamGuard) -> Self {
        let (text, control_spans) = guard.raw_turn();
        Self::from_token_spans(text, control_spans)
    }

    /// `text` as decoded, and the spans within it that real control-marker tokens
    /// produced.
    ///
    /// **Module-private, and that privacy IS the boundary.** [`Self::from_guard`] is
    /// its only non-test caller; this module's own `tests` reach it as a child module,
    /// which is the fixture path the parser's 60-odd span tests need. A sibling
    /// cannot name it at all — not `stream_guard`, not M1's `model.rs`. See the
    /// type's contract for the sibling forgery this replaced.
    ///
    /// The two `debug_assert!`s below are deliberately not release checks, and the
    /// reason has to be written down because it depends on facts that a future
    /// caller can break. `is_token_span` uses `binary_search_by_key` over
    /// `control_spans`, which REQUIRES sortedness — provenance is the tool-call
    /// authorization gate, so an unenforced precondition on it deserves a hard
    /// look. Two independent things make an assert sufficient here:
    ///
    ///   1. The predicate is fail-SAFE, not fail-open. A hit still requires an
    ///      entry whose `start` AND `end` both match, so an unsorted slice can
    ///      only produce false negatives — a dropped recognition, never a forged
    ///      authorization.
    ///   2. This constructor is module-private and [`Self::from_guard`] is its
    ///      only non-test caller, which mints every span by resolving decoded
    ///      token ids through the checkpoint tokenizer in `StreamGuard::new` —
    ///      in stream order, hence sorted by construction.
    ///
    /// Point 2 is the one that expires. If a second constructor is ever added,
    /// these asserts become the ONLY guard on a security-relevant precondition
    /// and they are no-ops in release: promote them to a returned `Err` in the
    /// same commit that adds the constructor.
    #[cfg(not(feature = "test-hooks"))]
    fn from_token_spans(text: &'a str, control_spans: &'a [Range<usize>]) -> Self {
        Self::from_token_spans_inner(text, control_spans)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn from_token_spans(text: &'a str, control_spans: &'a [Range<usize>]) -> Self {
        Self::from_token_spans_inner(text, control_spans)
    }

    fn from_token_spans_inner(text: &'a str, control_spans: &'a [Range<usize>]) -> Self {
        debug_assert!(
            control_spans.windows(2).all(|w| w[0].end <= w[1].start),
            "control_spans must be sorted and non-overlapping"
        );
        debug_assert!(
            control_spans.iter().all(|s| s.end <= text.len()),
            "control_spans must lie within the text"
        );
        Self {
            text,
            control_spans,
        }
    }

    /// The decoded text, provenance aside.
    pub fn text(&self) -> &'a str {
        self.text
    }

    /// Did a real control token produce the bytes at `range`?
    fn is_token_span(&self, range: Range<usize>) -> bool {
        self.control_spans
            .binary_search_by_key(&range.start, |s| s.start)
            .is_ok_and(|i| self.control_spans[i].end == range.end)
    }

    /// The same turn truncated to `end`.
    ///
    /// A prefix, so every byte offset — and therefore every span — still means what
    /// it meant. Spans past `end` are simply never asked about.
    fn truncated(&self, end: usize) -> Self {
        Self {
            text: &self.text[..end],
            control_spans: self.control_spans,
        }
    }

    /// `(start, end)` of the earliest occurrence of `marker` at or after `from`,
    /// provenance NOT considered. For markup the template writes as characters.
    fn next_literal(&self, marker: &str, from: usize) -> Option<(usize, usize)> {
        self.text
            .get(from..)?
            .find(marker)
            .map(|i| (from + i, from + i + marker.len()))
    }

    /// `(start, end)` of the earliest occurrence of `marker` at or after `from`
    /// that a real control token produced. Marker-shaped prose is skipped over,
    /// not stopped at.
    fn next_token_marker(&self, marker: &str, from: usize) -> Option<(usize, usize)> {
        self.next_token_prefixed_marker(marker, marker.len(), from)
    }

    /// `(start, end)` of the earliest occurrence of `marker` at or after `from`
    /// whose FIRST `token_len` bytes a real control token produced. The rest of
    /// `marker` is matched as literal text.
    ///
    /// Two cases, and the split is the protocol's, not a convenience:
    ///
    /// - `token_len == marker.len()` — the marker IS a token. Every message
    ///   terminator and `<|message|>` is one;
    /// - `token_len < marker.len()` — the marker is a token plus template text.
    ///   `start_anchor` is the only one: `<|start|>` is a special token and
    ///   `assistant` behind it is characters the template wrote. Requiring
    ///   provenance for the pair requires a span no tokenizer can ever emit; see
    ///   [`START_MARKER`].
    ///
    /// The security property is unchanged, because the gated half is the half that
    /// carries the authority: a real `<|start|>` IS the model beginning a message,
    /// which is what makes an action legal. The role behind it can be neither
    /// forged nor vouched for — no token spells it either way — so what stops
    /// `<|start|>assistantX` is the byte-exact match, and what stops a QUOTED
    /// anchor is the gate on `<|start|>`.
    fn next_token_prefixed_marker(
        &self,
        marker: &str,
        token_len: usize,
        from: usize,
    ) -> Option<(usize, usize)> {
        debug_assert!(!marker.is_empty(), "an empty marker would never advance");
        debug_assert!(
            token_len > 0 && token_len <= marker.len(),
            "the gated prefix must be a non-empty prefix of the marker"
        );
        let mut from = from;
        while let Some(i) = self.text.get(from..)?.find(marker) {
            let (start, end) = (from + i, from + i + marker.len());
            if self.is_token_span(start..start + token_len) {
                return Some((start, end));
            }
            // The marker's first byte is ASCII in every marker the spec uses, so
            // this is a char boundary; it cannot skip a later genuine occurrence.
            from = start + 1;
        }
        None
    }
}

/// One parsed assistant turn: three independent channels.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ParsedTurn {
    /// Chain-of-thought (`to=self`). MUST NOT be shown as the answer.
    pub reasoning: Option<String>,
    /// The user-visible answer (`to=user` and `to=commentary`).
    pub content: Option<String>,
    pub tool_calls: Vec<ParsedToolCall>,
}

fn compile_regex(field: &str, what: &str, pattern: &str) -> Result<Regex> {
    // `dot_matches_new_line` rather than editing the checkpoint's pattern:
    // `tag_pattern`'s `(?P<value>.*?)` has to span a multi-line parameter body,
    // and the spec's own tool-use instructions show exactly such a value.
    RegexBuilder::new(pattern)
        .dot_matches_new_line(true)
        .build()
        .map_err(|e| {
            Error::from_reason(format!(
                "muse_glimmer: response_template field {field:?} has a {what} that does not \
                 compile: {pattern:?}: {e}"
            ))
        })
}

fn require_group(field: &str, what: &str, re: &Regex, group: &str) -> Result<()> {
    if re.capture_names().flatten().any(|n| n == group) {
        return Ok(());
    }
    Err(Error::from_reason(format!(
        "muse_glimmer: response_template field {field:?} has a {what} with no {group:?} capture \
         group: {:?}",
        re.as_str()
    )))
}

fn check_close(field: &str, close: &[String]) -> Result<()> {
    if close.is_empty() {
        return Err(Error::from_reason(format!(
            "muse_glimmer: response_template field {field:?} lists no close marker; every \
             segment would run to end of input"
        )));
    }
    // An empty marker is found at every position, so it would close each segment
    // where it began — and because the `text` fields' close markers ARE the
    // message-terminator set (see `ResponseTemplate::terminators`), it would also
    // make every byte in the generation look like the end of a message.
    if close.iter().any(String::is_empty) {
        return Err(Error::from_reason(format!(
            "muse_glimmer: response_template field {field:?} lists an empty close marker; it \
             matches at every position, so no segment and no message could ever be said to have \
             ended"
        )));
    }
    Ok(())
}

fn check_kind(field: &str, got: RawContentKind, want: RawContentKind) -> Result<()> {
    if got == want {
        return Ok(());
    }
    Err(Error::from_reason(format!(
        "muse_glimmer: response_template field {field:?} declares content {got:?}, but this \
         parser reads it as {want:?}"
    )))
}

/// A `text` field: `reasoning_content` or `content`.
fn compile_text_field(name: &str, raw: RawField, sink: Sink) -> Result<CompiledField> {
    check_kind(name, raw.content_kind, RawContentKind::Text)?;
    // ParsedTurn holds a single concatenated string per text channel (not a list
    // of items). A spec that marks a text field `repeats: true` expects an array
    // shape we do not emit, so refuse it rather than silently diverging.
    if raw.repeats {
        return Err(Error::from_reason(format!(
            "muse_glimmer: response_template field {name:?} is marked repeats, but this parser \
             only implements one segment for each text field"
        )));
    }
    let close = raw.close.into_vec();
    check_close(name, &close)?;
    Ok(CompiledField {
        open: compile_regex(name, "open_pattern", &raw.open_pattern)?,
        close,
        sink,
    })
}

/// The `xml-inline` field: `tool_calls`.
fn compile_tool_field(raw: RawField) -> Result<CompiledField> {
    const NAME: &str = "tool_calls";
    check_kind(NAME, raw.content_kind, RawContentKind::XmlInline)?;

    // `repeats` is not stored: one generation can carry several `<atem:invoke>`
    // blocks and `parse` always collects them all. Validating the flag instead
    // of branching on it means there is no untested "single call only" path —
    // a spec that says otherwise is refused rather than silently mishandled.
    if !raw.repeats {
        return Err(Error::from_reason(
            "muse_glimmer: response_template field \"tool_calls\" is not marked repeats; this \
             parser only implements the repeating form",
        ));
    }

    let args = raw.content_args.ok_or_else(|| {
        Error::from_reason(
            "muse_glimmer: response_template field \"tool_calls\" is xml-inline but has no \
             content_args; there is no way to read its parameters",
        )
    })?;
    if args.value_parser.name != "json" {
        return Err(Error::from_reason(format!(
            "muse_glimmer: response_template field \"tool_calls\" asks for value_parser {:?}; \
             only \"json\" is implemented",
            args.value_parser.name
        )));
    }
    // With `allow_non_json` a bare `Paris` stays the string "Paris"; without
    // it, the spec expects some other handling of unparseable values that this
    // parser does not implement, so refuse rather than invent one.
    if !args.value_parser.args.allow_non_json {
        return Err(Error::from_reason(
            "muse_glimmer: response_template field \"tool_calls\" sets value_parser \
             allow_non_json=false; only the permissive form is implemented",
        ));
    }

    let strip = args.value_parser.args.strip.unwrap_or(false);

    let close = raw.close.into_vec();
    check_close(NAME, &close)?;
    let open = compile_regex(NAME, "open_pattern", &raw.open_pattern)?;
    require_group(NAME, "open_pattern", &open, "name")?;
    let tag = compile_regex(NAME, "tag_pattern", &args.tag_pattern)?;
    require_group(NAME, "tag_pattern", &tag, "key")?;
    require_group(NAME, "tag_pattern", &tag, "value")?;

    Ok(CompiledField {
        open,
        close,
        sink: Sink::ToolCalls { tag, strip },
    })
}

/// `value_parser` = `json` with `allow_non_json`: a value that parses as JSON
/// keeps its JSON type, anything else stays the literal string. The chat
/// template emits bare scalars for numbers/bools/null and `tojson` for
/// containers, so this is what recovers the original argument types.
fn parse_value(raw: &str) -> serde_json::Value {
    serde_json::from_str(raw).unwrap_or_else(|_| serde_json::Value::String(raw.to_owned()))
}

/// Advance over inter-tag whitespace without allocating a trimmed copy.
fn skip_whitespace(body: &str, from: usize) -> usize {
    let trimmed = body[from..].trim_start_matches(char::is_whitespace);
    body.len() - trimmed.len()
}

/// Build one call's arguments from `<atem:parameter>` tags, but only if they
/// consume the complete body. `None` means the closed invoke was malformed and
/// must not become an executable call.
fn parse_arguments(
    tag: &Regex,
    strip: bool,
    body: &str,
) -> Option<(serde_json::Value, Vec<(String, String)>)> {
    // `serde_json::Map` is `preserve_order`-backed: insertion order IS the
    // model's emission order, which some tools are sensitive to and which a
    // sorted map would quietly destroy.
    let mut map = serde_json::Map::new();
    let mut raw_values = Vec::new();
    let mut pos = 0;
    loop {
        pos = skip_whitespace(body, pos);
        if pos == body.len() {
            break;
        }
        let caps = tag.captures_at(body, pos)?;
        let whole = caps.get(0)?;
        if whole.start() != pos {
            return None;
        }
        let (key, value) = (caps.name("key")?, caps.name("value")?);
        if map.contains_key(key.as_str()) {
            return None;
        }
        let value_str = if strip {
            value.as_str().trim()
        } else {
            value.as_str()
        };
        let parsed = parse_value(value_str);
        // A JSON string literal's coercion input is its decoded text; bare
        // text decodes to itself.
        let raw = match &parsed {
            serde_json::Value::String(s) => s.clone(),
            _ => value_str.to_owned(),
        };
        map.insert(key.as_str().to_owned(), parsed);
        raw_values.push((key.as_str().to_owned(), raw));
        pos = whole.end();
    }
    Some((serde_json::Value::Object(map), raw_values))
}

/// Append a text segment to a channel, concatenating multiple segments verbatim
/// without synthesising any delimiter the model did not emit.
///
/// Muse-Glimmer 1.5 emits multiple user-visible segments in one turn (such as
/// `to=commentary` before tool calls or `to=commentary` followed by `to=user`)
/// and can emit multiple `to=self` reasoning blocks. Direct concatenation matches
/// the bytes streamed by [`StreamGuard`] and keeps Turn 2 KV-prefix re-rendering
/// aligned with `chat_template.jinja`.
fn append_segment(slot: &mut Option<String>, segment: &str) {
    match slot {
        Some(existing) => existing.push_str(segment),
        None => *slot = Some(segment.to_owned()),
    }
}

/// Where a text segment stops and where the walk resumes.
///
/// There is no "was it closed?" flag: only `text` segments use this, and a text
/// segment does not require its close marker. Whether an ATEM block's close
/// arrived is decided inside [`ResponseTemplate::collect_tool_calls`], against
/// its own message's extent.
#[derive(Debug, Clone, Copy)]
struct SegmentEnd {
    /// Last byte of the body (exclusive).
    body_end: usize,
    /// Where the next step starts looking.
    resume: usize,
}

impl SegmentEnd {
    /// Properly terminated: resume past the marker so it cannot be re-read.
    fn closed(marker_start: usize, marker_end: usize) -> Self {
        Self {
            body_end: marker_start,
            resume: marker_end,
        }
    }

    /// The close never arrived; a new message began. The body still counts — it
    /// is what the model wrote before switching — but the walk rewinds to the
    /// boundary so that message is read on its own terms.
    fn interrupted(at: usize) -> Self {
        Self {
            body_end: at,
            resume: at,
        }
    }

    /// Generation stopped mid-segment. The ONLY case that runs to the end of
    /// the input, and it is reachable only when no anchor follows the body.
    fn end_of_input(len: usize) -> Self {
        Self {
            body_end: len,
            resume: len,
        }
    }
}

/// The exact bytes `chat_template.jinja` puts between a message's
/// `start_anchor` and its channel opener.
///
/// The template renders an assistant header as `'<|start|>assistant'` then
/// `' to=' + recipient` then `'<|message|>'`, and every text `open_pattern`
/// begins at `to=`. So after an anchor the gap is exactly one space — never two,
/// never none, never anything else. `<|start|>assistantto=user<|message|>` is as
/// unemittable as `<|start|>assistantX to=user<|message|>`, and accepting either
/// is accepting a malformed anchor as a message start.
const AFTER_ANCHOR_PREFIXES: [&str; 1] = [" "];

/// The same, at byte 0. No anchor precedes it — the prompt's own
/// `<|start|>assistant` sits outside the generated text — so there is no anchor
/// to be malformed, and a generation that opens without the leading space is
/// still unambiguous.
const AT_START_PREFIXES: [&str; 2] = ["", " "];

/// Which prefix table applies at `arrival`. [`ResponseTemplate::next_arrival`]
/// always lands past a non-empty anchor, so 0 is reachable only as the initial
/// cursor.
fn header_prefixes(arrival: usize) -> &'static [&'static str] {
    if arrival == 0 {
        &AT_START_PREFIXES
    } else {
        &AFTER_ANCHOR_PREFIXES
    }
}

/// The header's recipient introducer and terminator, from
/// `chat_template.jinja`: `'<|start|>assistant' + ' to=' + recipient +
/// '<|message|>'`.
///
/// The spec's own `open_pattern`s embed both — they ARE `to=self<|message|>` and
/// `to=user<|message|>` — but it exposes no way to read a recipient it does not
/// name, and telling a TOOL channel apart from a malformed header is exactly
/// what deciding whether an ATEM block is an action requires.
/// `MUSE_GLIMMER_CONTROL_MARKERS` in `crate::tokenizer` names the same markers
/// for the same reason.
const RECIPIENT_PREFIX: &str = "to=";
const MESSAGE_MARKER: &str = MSG;

/// The control TOKEN inside `start_anchor`. `chat_template.jinja` renders a header
/// as `'<|start|>' + role`, so the spec's `<|start|>assistant` is one special
/// token followed by nine ordinary characters — and that is the whole of why
/// [`GeneratedTurn::next_token_prefixed_marker`] exists.
///
/// Measured against the checkpoint, and pinned by
/// `stream_guard`'s `checkpoint_no_token_renders_the_anchor_and_a_real_turn_parses`:
/// `<|start|>` is added-token id 200022, `assistant` is the ordinary id 140680, and
/// the only vocabulary keys containing `start|>` at all are the markers
/// `<|start|>`, `<|image_start|>` and `<|vid_start|>` — no token renders `<|start|>`
/// plus a role. So no tokenizer can ever produce one span covering the pair, and a
/// parser that demanded one recognised no message boundary at all. Provenance is
/// required for these nine bytes; the role behind them is matched literally,
/// exactly as [`AFTER_ANCHOR_PREFIXES`] already treats the space after it.
///
/// `MUSE_GLIMMER_CONTROL_MARKERS` in `crate::tokenizer` and `stream_guard`'s
/// `CONTROL_MARKERS` name the same token, for the same reason.
const START_MARKER: &str = START;

/// What the message at a header is, once its recipient has been read.
enum Message<'a> {
    /// Recipient `self`, `user`, or `commentary`: one text segment. An ATEM block
    /// inside it is prose a human was meant to read, not an action.
    Text {
        field: &'a CompiledField,
        body_start: usize,
    },
    /// Any other recipient: a tool channel, and the ONLY place the protocol puts
    /// an ATEM block that means something.
    ///
    /// The recipient is CARRIED, not just used to reach this arm. It is the tool
    /// function name the template built the header from, and every invoke in the
    /// body has to be named exactly that — see
    /// [`ResponseTemplate::collect_tool_calls`]. Reading the body without it is
    /// how `<atem:invoke name="rm">` under `to=explain` became a real `rm`.
    Tool {
        recipient: &'a str,
        body_start: usize,
    },
}

/// A message header the parser has ARRIVED at, plus what the grammar says about
/// how it got there.
#[derive(Debug, Clone, Copy)]
struct Arrival {
    /// Byte offset of the header: just past a `start_anchor`, or 0.
    at: usize,
    /// Whether a message really ENDED before this header.
    ///
    /// True at byte 0 — the prompt emitted `<|start|>assistant` itself, so that
    /// boundary is the prompt's and not something the model could have written —
    /// and true for a `start_anchor` that begins exactly where one of
    /// [`ResponseTemplate::terminators`] ends. False otherwise.
    ///
    /// The difference is the whole point. An anchor inside a message that never
    /// terminated is not a message boundary; it is a model writing out the wire
    /// syntax, which is a thing models do when asked how tools work. Treating it
    /// as a boundary truncated the text the user was owed AND handed the quoted
    /// call to the dispatcher.
    terminated: bool,
}

impl Arrival {
    /// The first header of a generated turn. Terminated by construction: the
    /// prompt's own `<|start|>assistant` precedes byte 0.
    const START: Self = Self {
        at: 0,
        terminated: true,
    };
}

/// Match a `text` field's `open_pattern` ANCHORED at a message header.
///
/// `arrival` is where a header begins: byte 0, or just past a `start_anchor`.
/// The opener must begin exactly there, modulo the allowed prefix above.
/// Returns the opener's `(start, body_start)`.
///
/// The distinction from a search is the whole point. `find_at`/`captures_at`
/// take a lower bound and then scan FORWARD, so a `to=<tool>` message whose
/// prose happened to contain `to=user<|message|>` supplied a content opener and
/// its payload was published as the answer; so did `<|start|>assistantX`,
/// `<|start|>assistant JUNK`, and an anchor followed by two spaces. An opener
/// counts only where the parser ARRIVES at it.
fn anchored_text_open(field: &CompiledField, text: &str, arrival: usize) -> Option<(usize, usize)> {
    if arrival > text.len() {
        return None;
    }
    for prefix in header_prefixes(arrival) {
        if !text[arrival..].starts_with(prefix) {
            continue;
        }
        let at = arrival + prefix.len();
        // `find` on the slice plus `start() == 0` IS an anchored match: leftmost
        // semantics return a match at 0 whenever one exists there. Every text
        // `open_pattern` is a plain literal sequence with no look-behind, so
        // slicing loses it no context.
        if let Some(m) = field.open.find(&text[at..]).filter(|m| m.start() == 0) {
            return Some((at, at + m.end()));
        }
    }
    None
}

/// Match the built-in `to=commentary<|message|>` opener anchored at `arrival`.
///
/// Muse-Glimmer 1.5 emits user-visible intermediate text on `to=commentary`
/// (before/between tool calls or before `to=user`), even though its
/// `tokenizer_config.json` `response_template.fields.content.open_pattern` still
/// only names `to=user<|message|>`. Matching it anchored with the same prefix
/// table as [`anchored_text_open`] routes commentary to the `Content` channel and
/// ensures any ATEM markup inside commentary remains prose rather than a tool
/// call.
fn anchored_commentary_open(text: &str, arrival: usize) -> Option<(usize, usize)> {
    if arrival > text.len() {
        return None;
    }
    for prefix in header_prefixes(arrival) {
        let Some(rest) = text[arrival..].strip_prefix(prefix) else {
            continue;
        };
        let Some(after_to) = rest.strip_prefix(RECIPIENT_PREFIX) else {
            continue;
        };
        let Some(after_recipient) = after_to.strip_prefix(COMMENTARY_RECIPIENT) else {
            continue;
        };
        if after_recipient.starts_with(MESSAGE_MARKER) {
            let at = arrival + prefix.len();
            let body_start =
                at + RECIPIENT_PREFIX.len() + COMMENTARY_RECIPIENT.len() + MESSAGE_MARKER.len();
            return Some((at, body_start));
        }
    }
    None
}

impl ResponseTemplate {
    /// Read and compile `<dir>/tokenizer_config.json`.
    pub fn from_tokenizer_config(dir: &Path) -> Result<Self> {
        let path = dir.join("tokenizer_config.json");
        let json = std::fs::read_to_string(&path).map_err(|e| {
            Error::from_reason(format!(
                "muse_glimmer: failed to read {}: {e}",
                path.display()
            ))
        })?;
        Self::from_tokenizer_config_str(&json)
    }

    /// Compile a `tokenizer_config.json` body. The validating core: every check
    /// fails closed on a spec this parser cannot honour exactly.
    pub fn from_tokenizer_config_str(json: &str) -> Result<Self> {
        let cfg: RawTokenizerConfig = serde_json::from_str(json).map_err(|e| {
            Error::from_reason(format!(
                "muse_glimmer: invalid tokenizer_config.json response_template: {e}"
            ))
        })?;
        let eos_token = cfg.eos_token.map(RawEosToken::into_string);
        let raw = cfg.response_template.ok_or_else(|| {
            Error::from_reason(
                "muse_glimmer: tokenizer_config.json has no response_template; this checkpoint \
                 does not ship the machine-readable parse spec this parser is driven by",
            )
        })?;

        // `start_anchor` is load-bearing now: it both bounds an unclosed segment
        // and gates channel openers. An empty one makes `str::find` succeed at
        // every position, so every segment would end where it began.
        if raw.start_anchor.is_empty() {
            return Err(Error::from_reason(
                "muse_glimmer: response_template start_anchor is empty; it is the message \
                 boundary every segment is bounded by and cannot be a match-anything",
            ));
        }
        // The anchor's shape decides how it can be gated, so it is checked here
        // rather than assumed at parse time. `chat_template.jinja` writes
        // `'<|start|>' + role`: the marker is a token whose provenance
        // `next_anchor` requires, the role is template text no token can spell.
        //
        // An anchor without the marker could be gated on nothing at all, and an
        // anchor that is ONLY the marker would make `<|start|>user to=user…` an
        // assistant message, because nothing else in this parser reads the role.
        // Both are refused rather than half-honoured.
        let Some(role) = raw.start_anchor.strip_prefix(START) else {
            return Err(Error::from_reason(format!(
                "muse_glimmer: response_template start_anchor {:?} does not begin with \
                 {START_MARKER:?}; that marker is the only part of it a control token \
                 produces, so an anchor without it cannot be told from prose",
                raw.start_anchor
            )));
        };
        if role.is_empty() {
            return Err(Error::from_reason(format!(
                "muse_glimmer: response_template start_anchor is {START_MARKER:?} with no role \
                 after it; this parser reads the role only as part of the anchor, so every \
                 role — user, tool, system — would begin an assistant message"
            )));
        }
        // The spec states the assistant role TWICE — `defaults.role` and the tail
        // of `start_anchor` — and nothing else in it names a role. Two spellings of
        // one fact that are never compared is a fact that can be wrong in one
        // place, and here the failure is SILENT rather than wrong-answered:
        // `super::stream_guard`'s `ANCHORED_HEADER_PREFIX` is the literal
        // `"<|start|>assistant to="`, so a spec whose anchor names another role
        // makes the guard refuse every header this parser would accept and the turn
        // dies at its second message with no diagnostic. Measured on the real
        // checkpoint, both spellings are `assistant`.
        //
        // Emptiness is refused separately from disagreement: the anchor's role is
        // already known non-empty, so a bare inequality would report two spellings
        // disagreeing when the real fault is one missing value.
        if raw.defaults.role.is_empty() {
            return Err(Error::from_reason(
                "muse_glimmer: response_template defaults.role is empty; it is the label M1 \
                 puts on every message this parser emits and the only cross-check on \
                 start_anchor's role",
            ));
        }
        if role != raw.defaults.role {
            return Err(Error::from_reason(format!(
                "muse_glimmer: response_template start_anchor {:?} names role {role:?} but \
                 defaults.role is {:?}; the two spell the same fact and this parser has no \
                 third source to break the tie",
                raw.start_anchor, raw.defaults.role
            )));
        }
        // Agreement between the two fields is necessary but not sufficient:
        // StreamGuard recognizes exactly `<|start|>assistant to=`. A mutually
        // consistent `bot`/`bot` spec would otherwise compile here and then be
        // refused by the guard at the second message, losing the rest of the turn.
        if role != ASSISTANT_ROLE {
            return Err(Error::from_reason(format!(
                "muse_glimmer: response_template role is {role:?}; this parser is paired with \
                 a stream guard that only recognizes the {ASSISTANT_ROLE:?} role"
            )));
        }

        let transform = raw.fields.tool_calls.transform.clone();
        let fields = vec![
            compile_text_field(
                "reasoning_content",
                raw.fields.reasoning_content,
                Sink::Reasoning,
            )?,
            compile_text_field("content", raw.fields.content, Sink::Content)?,
            compile_tool_field(raw.fields.tool_calls)?,
        ];

        // The message-terminator set, read off the spec: every `text` field's
        // close markers, in field order, deduplicated. Non-empty because each
        // field's list is non-empty and every marker in it is non-empty, both
        // checked by `check_close`.
        let mut terminators: Vec<String> = Vec::new();
        for marker in fields
            .iter()
            .filter(|f| !matches!(f.sink, Sink::ToolCalls { .. }))
            .flat_map(|f| f.close.iter())
        {
            if !terminators.iter().any(|t| t == marker) {
                terminators.push(marker.clone());
            }
        }
        // …plus the tokenizer's own declared `eos_token`, because the spec's `close`
        // lists describe what `chat_template.jinja` RENDERS and the template never
        // renders `<|end_of_text|>` — it is a sampling-time stop. Absent stays
        // absent: a checkpoint shipping a `response_template` and no `eos_token` is
        // legal, and fewer terminators can only cost recognition, never grant
        // authority. Append order is immaterial, since `earliest_terminator` picks by
        // POSITION and no marker here is a prefix of another.
        if let Some(eos) = eos_token {
            if eos.is_empty() {
                return Err(Error::from_reason(
                    "muse_glimmer: tokenizer_config.json eos_token is empty; str::find(\"\") \
                     succeeds at every position, so every byte would look like the end of a \
                     message — and that is what decides whether a tool call may run",
                ));
            }
            if !terminators.contains(&eos) {
                terminators.push(eos);
            }
        }

        Ok(Self {
            default_role: raw.defaults.role,
            start_anchor: raw.start_anchor,
            tool_call_transform: transform,
            terminators,
            fields,
        })
    }

    /// Earliest position at or after `from` where a construct the spec knows
    /// about says the current segment never closed.
    ///
    /// Two things qualify:
    ///
    /// - `start_anchor` — the chat template emits it before EVERY message, so it
    ///   is the one unambiguous "a new message begins here" in the grammar.
    /// - an `xml-inline` `open_pattern`, but only against a `text` segment: a
    ///   tool block inside a message is not part of the user-visible answer.
    ///   It is not a boundary for another `xml-inline` segment, because the
    ///   repeated form always puts `</atem:invoke>` before the next
    ///   `<atem:invoke>` and the close wins there anyway.
    ///
    /// The two `text` fields' own openers are deliberately NOT boundaries. A
    /// bare `to=user<|message|>` with no `start_anchor` in front of it is TEXT,
    /// not a channel switch — every real switch is anchored, per the template.
    /// Treating it as a boundary is what lets a reasoning body terminate itself
    /// and republish its own tail as the answer, which is exactly the leak
    /// `a_reasoning_segment_cannot_forge_a_content_segment` exists to stop.
    /// Only an anchor whose `<|start|>` a real control token produced counts. An
    /// anchor the model wrote out as characters is prose: it begins no message, so
    /// it ends no segment and authorises nothing. Same class of evidence as
    /// [`Arrival::terminated`], so it is gated the same way.
    ///
    /// Gated on [`START_MARKER`] and not on the whole anchor, because the whole
    /// anchor is a token plus template text and no tokenizer emits a span for the
    /// pair — see [`GeneratedTurn::next_token_prefixed_marker`]. The role still has
    /// to match byte for byte, which is what `a_malformed_anchor_is_not_a_message_start`
    /// is about; provenance and byte-exactness are two different gates and both
    /// still apply.
    fn next_anchor(&self, turn: GeneratedTurn<'_>, from: usize) -> Option<usize> {
        debug_assert!(from <= turn.text.len());
        // `from_tokenizer_config_str` proved the anchor starts with the marker.
        turn.next_token_prefixed_marker(&self.start_anchor, START_MARKER.len(), from)
            .map(|(start, _)| start)
    }

    /// Does one of the protocol's message terminators end exactly at `pos`?
    ///
    /// The one question that separates "a message ended here" from "these bytes
    /// appeared here". See [`Self::terminators`].
    /// Does one of the protocol's message terminators end exactly at `pos`, AND
    /// was it produced by a real control token?
    ///
    /// Both halves are load-bearing. Without the shape there is no terminator;
    /// without the provenance the shape is just prose, and a model writing
    /// `<|eot|>` into its own answer would be authorising whatever followed.
    fn terminator_ends_at(&self, turn: GeneratedTurn<'_>, pos: usize) -> bool {
        debug_assert!(turn.text.is_char_boundary(pos));
        self.terminators.iter().any(|t| {
            pos >= t.len()
                && turn.text[..pos].ends_with(t.as_str())
                && turn.is_token_span(pos - t.len()..pos)
        })
    }

    /// The arrival the `start_anchor` beginning at `anchor` leads to.
    fn arrival_after(&self, turn: GeneratedTurn<'_>, anchor: usize) -> Arrival {
        Arrival {
            at: anchor + self.start_anchor.len(),
            terminated: self.terminator_ends_at(turn, anchor),
        }
    }

    /// The next header at or after `from`, or `None` when no anchor follows.
    ///
    /// Its offset is strictly greater than the anchor's, because an empty
    /// `start_anchor` is refused at construction. That is what makes the walk
    /// terminate.
    fn next_arrival(&self, turn: GeneratedTurn<'_>, from: usize) -> Option<Arrival> {
        self.next_anchor(turn, from)
            .map(|anchor| self.arrival_after(turn, anchor))
    }

    /// A well-formed header at `at` whose recipient no `text` field claims — i.e.
    /// a TOOL channel. Returns `(recipient, body_start)`.
    ///
    /// `None` when the bytes are not a header at all, which is deliberately NOT
    /// the same answer as "tool channel": a malformed header opens nothing, so an
    /// ATEM block after one is text like any other.
    ///
    /// The recipient must be non-empty, carry no whitespace, and not span a
    /// message boundary. The template builds it from a tool function name, so
    /// anything else is not a header the model was trained to emit.
    ///
    /// The `<|message|>` must be a real control token. This is the one gate that
    /// makes provenance total for ACTIONS: [`Arrival::START`] is terminated by
    /// construction, so without it a caller reporting no spans at all could still
    /// have ` to=rm<|message|><atem:invoke name="rm">…` typed as prose at byte 0
    /// and get a call out of it. `to=` itself is NOT gated — the template writes it
    /// as ordinary text rather than a token, which is exactly why `to=` on its own
    /// can authorise nothing.
    fn tool_header_at<'a>(&self, turn: GeneratedTurn<'a>, at: usize) -> Option<(&'a str, usize)> {
        if at > turn.text.len() {
            return None;
        }
        for prefix in header_prefixes(at) {
            if !turn.text[at..].starts_with(prefix) {
                continue;
            }
            let after_prefix = at + prefix.len();
            let Some(rest) = turn.text[after_prefix..].strip_prefix(RECIPIENT_PREFIX) else {
                continue;
            };
            let Some(i) = rest.find(MESSAGE_MARKER) else {
                continue;
            };
            let recipient = &rest[..i];
            if recipient.is_empty()
                || recipient.chars().any(char::is_whitespace)
                || recipient.contains(self.start_anchor.as_str())
            {
                continue;
            }
            let marker_start = after_prefix + RECIPIENT_PREFIX.len() + i;
            let body_start = marker_start + MESSAGE_MARKER.len();
            if !turn.is_token_span(marker_start..body_start) {
                continue;
            }
            return Some((recipient, body_start));
        }
        None
    }

    /// What the bytes at header offset `at` are, per the protocol's grammar.
    ///
    /// A text channel wins outright: the spec's own `open_pattern`s name `self`
    /// and `user`, so whatever they match is by definition not a tool. Only when
    /// neither matches is the generic header grammar consulted.
    ///
    /// TRUST IS NOT APPLIED HERE, deliberately. Both callers need to know a tool
    /// header is *present* even when they must refuse it, and "a tool header we do
    /// not trust" and "not a header at all" need different answers in both:
    /// [`Self::parse`] refuses to act on the first and skips both, while
    /// [`Self::next_message_boundary`] ends a segment at the second but not at the
    /// first. Folding the gate in here is what would force the two cases together
    /// again.
    /// A `text` opener is deliberately NOT gated on provenance, and this is the
    /// standing ruling from fix round 3 rather than an oversight: a quoted
    /// `to=user<|message|>` is the accepted residual, gating it would discard the
    /// real answer that follows a malformed header, and a text channel cannot
    /// produce an action however it was opened. Actions are gated end to end; text
    /// is not.
    fn header_at<'a>(&'a self, turn: GeneratedTurn<'a>, at: usize) -> Option<Message<'a>> {
        let text_open = self
            .fields
            .iter()
            .filter(|f| !matches!(f.sink, Sink::ToolCalls { .. }))
            .filter_map(|f| anchored_text_open(f, turn.text, at).map(|(_, body)| (f, body)))
            .min_by_key(|(_, body)| *body);
        if let Some((field, body_start)) = text_open {
            return Some(Message::Text { field, body_start });
        }
        if let Some((_, body_start)) = anchored_commentary_open(turn.text, at)
            && let Some(field) = self.fields.iter().find(|f| matches!(f.sink, Sink::Content))
        {
            return Some(Message::Text { field, body_start });
        }
        self.tool_header_at(turn, at)
            .map(|(recipient, body_start)| Message::Tool {
                recipient,
                body_start,
            })
    }

    /// The next `start_anchor` at or after `from` that a real message follows —
    /// i.e. the next place a text segment must stop.
    ///
    /// Not every anchor is a boundary. A tool header that no message terminator
    /// precedes is the model quoting the wire syntax inside its own message: it is
    /// text, so it neither ends this segment nor becomes a call, and the bytes stay
    /// in the channel they were written in. That is the whole of
    /// `a_quoted_tool_header_in_a_text_message_is_not_a_call`, and skipping it here
    /// is what "keep the bytes as text" means — `parse` refusing to act on the
    /// header would otherwise still have truncated the answer at it.
    ///
    /// Everything else does end the segment:
    ///
    /// - a `text` header — genuine, or the accepted `to=user`-inside-reasoning
    ///   ambiguity, which is indistinguishable and out of scope;
    /// - a tool header a terminator DID precede — a real message, and the reason
    ///   `to=self<|message|>think<|eot|>` followed by a tool call still works even
    ///   though `<|eot|>` is not in `reasoning_content.close`. The thought's BODY
    ///   no longer keeps that `<|eot|>`: [`Self::segment_end`] closes on any
    ///   message terminator, so the two rulings agree about where the message
    ///   ended instead of only one of them acting on it;
    /// - bytes that are no header at all — the grammar is broken there either way,
    ///   and running a segment through it republishes whatever follows, which is
    ///   `a_malformed_anchor_is_not_a_message_start`.
    fn next_message_boundary(&self, turn: GeneratedTurn<'_>, from: usize) -> Option<usize> {
        let mut from = from;
        while let Some(anchor) = self.next_anchor(turn, from) {
            let arrival = self.arrival_after(turn, anchor);
            match self.header_at(turn, arrival.at) {
                // Quoted wire syntax. Keep scanning — and `arrival.at` is past a
                // non-empty anchor, so this advances.
                Some(Message::Tool { .. }) if !arrival.terminated => from = arrival.at,
                _ => return Some(anchor),
            }
        }
        None
    }

    /// Earliest MESSAGE TERMINATOR at or after `from` that a real control token
    /// produced.
    ///
    /// Provenance-gated exactly as [`CompiledField::earliest_close`] is, and for
    /// the same reason: marker-shaped prose closes nothing, so a model explaining
    /// that `<|eot|>` ends a turn must not have its explanation truncated at the
    /// quote.
    ///
    /// [`Self::terminators`] is the SET, not a new literal: it is derived at
    /// construction from the union of the `text` fields' own `close` lists, and it
    /// is the same set [`Arrival::terminated`] is computed from. That identity is
    /// the point — see [`Self::segment_end`].
    fn earliest_terminator(&self, turn: GeneratedTurn<'_>, from: usize) -> Option<(usize, usize)> {
        self.terminators
            .iter()
            .filter_map(|marker| turn.next_token_marker(marker, from))
            .min_by_key(|(start, _)| *start)
    }

    /// Where a text segment that starts at `body_start` ends. The earliest of
    /// three things wins, and only the third runs to the end of the input:
    ///
    /// 1. one of the field's own `close` markers, or any MESSAGE TERMINATOR — a
    ///    real `<|eot|>` ends the message whether or not this field lists it, and
    ///    [`Arrival::terminated`] already rules that way. `reasoning_content.close`
    ///    is `<|eom|>` alone while `<|eot|>` is a stop token the model really does
    ///    end turns on, so without the union a thought ended by `<|eot|>` kept the
    ///    seven bytes that ended it — the parser saying "this message ended here"
    ///    and "those bytes are its body" at once. `content.close` already lists
    ///    both terminators, so only `reasoning_content` changes;
    /// 2. the next MESSAGE BOUNDARY — a new message began, so this one never
    ///    closed. Not merely the next `start_anchor`: see
    ///    [`Self::next_message_boundary`], because an anchor the model quoted is
    ///    not a message beginning and truncating the answer at it is a bug, not
    ///    caution;
    /// 3. end of input — truncated by `max_tokens`, and reachable only when
    ///    neither 1 nor 2 follows the body.
    fn segment_end(
        &self,
        field: &CompiledField,
        turn: GeneratedTurn<'_>,
        body_start: usize,
    ) -> SegmentEnd {
        // The field's own close OR any message terminator, whichever is earlier.
        // Both halves are provenance-gated, so neither can be reached by prose.
        let close = match (
            field.earliest_close(turn, body_start),
            self.earliest_terminator(turn, body_start),
        ) {
            (Some(own), Some(term)) => Some(if own.0 <= term.0 { own } else { term }),
            (own, term) => own.or(term),
        };
        let anchor = self.next_message_boundary(turn, body_start);
        match (close, anchor) {
            // Ties go to the close: a properly terminated segment stays one.
            (Some((marker, end)), Some(a)) if marker <= a => SegmentEnd::closed(marker, end),
            (Some((marker, end)), None) => SegmentEnd::closed(marker, end),
            (_, Some(a)) => SegmentEnd::interrupted(a),
            (None, None) => SegmentEnd::end_of_input(turn.text.len()),
        }
    }

    /// Read every ATEM block in a tool-channel message body, for the message
    /// addressed to `recipient`.
    ///
    /// **Every accepted invoke must be named exactly `recipient`.**
    /// `chat_template.jinja` renders one call per message as `'<|start|>assistant
    /// to=' + tc.function.name + '<|message|>'` followed by `render_atem(tc)`,
    /// which writes `<atem:invoke name="' + tc.function.name + '">` — the same
    /// string twice. So equality is fidelity to the checkpoint, not a restriction
    /// added on top of it. `repeats` permits repeated invokes and repeated
    /// messages; it does not permit a different name underneath one recipient.
    ///
    /// A mismatch stops this body rather than skipping one invoke. Keeping the
    /// invokes that agree and dropping the rest would be cherry-picking a body the
    /// protocol never renders, and the shape that matters is exactly that:
    /// `<atem:invoke name="rm">` under `to=explain`, where `rm` is a legitimately
    /// declared tool, so a dispatcher validating the emitted call against its
    /// registry sees nothing wrong. The disagreeing recipient is the only signal
    /// there is, and it exists only here.
    ///
    /// The message runs to the next `start_anchor` or end of input, and BOTH the
    /// opener and its close must lie inside that extent: a `</atem:invoke>`
    /// belonging to a later message closes nothing, which is what stops that
    /// message's text from being posted into a tool argument. The extent uses the
    /// raw anchor, not [`Self::next_message_boundary`] — for a body headed for a
    /// tool, any anchor at all is reason enough to distrust the span, whereas for
    /// a text segment the boundary decides where the user's own answer stops and
    /// cutting it short has its own cost.
    ///
    /// An invoke with no close inside the extent is dropped and reading this body
    /// stops — there is no structure left in it. The caller still moves on to the
    /// next validated header, so an answer that follows survives.
    ///
    /// # The unit of completeness is `</atem:invoke>`, not the message terminator
    ///
    /// Written down because two review rounds in a row read [`Self::terminators`]'
    /// doc as "a tool message without its terminator is not one this parser will act
    /// ON" and asked for a per-MESSAGE gate here. There is none, deliberately, and
    /// the per-CALL rule that replaces it is not caution — it is exact:
    ///
    /// 1. **The spec says so.** `tool_calls.close` is `</atem:invoke>` with
    ///    `repeats: true`, and the message terminators appear only as
    ///    `reasoning_content.close` / `content.close`. `chat_template.jinja`'s
    ///    `render_atem` macro writes the invoke and nothing else; the terminator is
    ///    appended by the enclosing `{%- for tc in message['tool_calls'] -%}` loop.
    ///    So the invoke's close closes the CALL and the terminator closes the
    ///    MESSAGE — two different units, and this function keys on the call's.
    /// 2. **A closed invoke is always a COMPLETE call.**
    ///    `super::stream_guard`'s `raw` is append-only: every decoded piece is
    ///    pushed at its end, `stop`/`seal`/`flush` never shorten it, ids refused by
    ///    the token cap are refused BEFORE they are decoded, and a turn cut off
    ///    mid-scalar leaves those bytes in `decode_ids` where they never reach
    ///    `raw`. So `raw` is a strict PREFIX of what the model decoded, and a
    ///    present `</atem:invoke>` proves the whole invoke — the opener, the name,
    ///    and every `<atem:parameter>` between them — arrived. Truncation cannot
    ///    produce a closed-but-partial call, so there is nothing for a terminator
    ///    rule to catch.
    /// 3. **Therefore end-of-input as the extent fallback is safe**, and requiring a
    ///    message terminator would only discard COMPLETE calls. Two measured
    ///    refusals it would cause: two fully closed invokes followed by a
    ///    `max_tokens` cut (2 calls -> 0, all of them fully specified), and a
    ///    correctly closed tool message ended by `<|end_of_text|>` — id 200001, a
    ///    declared stop the chat template never renders — which is not truncated at
    ///    all (1 call -> 0). Both are pinned in `super::stream_guard`'s seam module.
    ///
    /// A caller that wants to be conservative about truncation has the signal it
    /// needs and does not need this function to lie about it:
    /// `StreamGuard::turn_end` distinguishes a real terminator from a token-cap
    /// seal, and holding back the LAST call is a per-call decision the dispatcher
    /// can make. Dropping the whole list here would be irreversible and, in the
    /// `<|end_of_text|>` case, wrong about a turn that never truncated.
    fn collect_tool_calls(
        &self,
        turn: GeneratedTurn<'_>,
        recipient: &str,
        body_start: usize,
        into: &mut Vec<ParsedToolCall>,
    ) {
        let Some((field, tag, strip)) = self.fields.iter().find_map(|f| match &f.sink {
            Sink::ToolCalls { tag, strip } => Some((f, tag, *strip)),
            _ => None,
        }) else {
            return;
        };
        let extent = self
            .next_anchor(turn, body_start)
            .unwrap_or(turn.text.len());
        let message = turn.truncated(extent);
        let body = message.text;
        let body_end = self
            .earliest_terminator(message, body_start)
            .map_or(extent, |(start, _)| start.min(extent));
        let mut pos = skip_whitespace(body, body_start);
        let wrapped = body[pos..body_end].starts_with(ATEM_CALLS_OPEN);
        if wrapped {
            pos += ATEM_CALLS_OPEN.len();
        }

        // Validate the complete grammar before publishing any calls. A final
        // invoke may be unfinished because generation was token-capped; completed
        // invokes before that truncation survive. Arbitrary skipped bytes, a
        // malformed closed parameter region, or trailing junk invalidate the
        // whole message instead of manufacturing a partial call.
        let mut parsed = Vec::new();
        let mut valid = true;
        while pos <= body_end {
            pos = skip_whitespace(body, pos);
            if pos == body_end {
                break;
            }
            if wrapped && body[pos..body_end].starts_with(ATEM_CALLS_CLOSE) {
                pos += ATEM_CALLS_CLOSE.len();
                pos = skip_whitespace(body, pos);
                valid = pos == body_end;
                break;
            }
            let Some(caps) = field.open.captures_at(body, pos) else {
                valid = false;
                break;
            };
            let Some(whole) = caps.get(0) else {
                valid = false;
                break;
            };
            if whole.start() != pos || whole.end() > body_end {
                valid = false;
                break;
            }
            // `require_group` proved the group exists at construction; a match
            // that somehow lacks it is a body this parser cannot vouch for.
            let Some(name) = caps.name("name") else {
                valid = false;
                break;
            };
            if name.as_str() != recipient {
                valid = false;
                break;
            }
            let Some((close_start, close_end)) = field.earliest_close(message, whole.end()) else {
                // An unfinished final invoke is truncation, not evidence that
                // completed invokes before it were malformed.
                break;
            };
            if close_end > body_end {
                break;
            }
            let Some((arguments, raw_values)) =
                parse_arguments(tag, strip, &body[whole.end()..close_start])
            else {
                valid = false;
                break;
            };
            parsed.push(ParsedToolCall {
                name: name.as_str().to_owned(),
                arguments,
                raw_values,
            });
            // Every close marker is non-empty (checked at construction), so this
            // is strictly past `pos` and the scan cannot spin.
            debug_assert!(close_end > pos, "the invoke scan must advance");
            pos = close_end;
        }
        if valid {
            into.extend(parsed);
        }
    }

    /// Split one generated assistant turn into its three channels.
    ///
    /// Infallible by design: generation is untrusted text that can stop at any
    /// byte, so every malformation degrades to "that segment is absent" rather
    /// than an error the caller would have to invent a response to.
    ///
    /// A walk over MESSAGES, not over openers. Each step lands on an
    /// [`Arrival`] and [`Self::header_at`] decides what that header opened:
    ///
    /// - a `text` channel — one segment, running to [`Self::segment_end`];
    /// - a tool channel, IF a message really ended before it — zero or more ATEM
    ///   blocks, each named after the recipient
    ///   ([`Self::collect_tool_calls`]);
    /// - nothing to attribute, for a tool header the model merely quoted and for
    ///   bytes that are not a header at all.
    ///
    /// Headers are only ever ARRIVED at: byte 0, or just past a `start_anchor`
    /// plus the protocol's exact prefix. Nothing is ever found by scanning
    /// forward for it, which is what stops a construct in one channel's body from
    /// being read as another channel's opener. And because the recipient decides
    /// the channel, an ATEM block is an action ONLY in a tool message — in an
    /// answer or a chain of thought it is prose, and stays in that text.
    ///
    /// A `text` header is NOT gated on `terminated`. A quoted `to=user` header is
    /// byte-identical to genuinely starting an answer, which is the accepted
    /// residual; gating it would also throw away the answer that follows a
    /// malformed header, which is a real generation and a real user's text. An
    /// action gets the strict treatment because an action cannot be taken back.
    pub fn parse(&self, turn: GeneratedTurn<'_>) -> ParsedTurn {
        let mut out = ParsedTurn::default();
        let mut arrival = Some(Arrival::START);

        while let Some(here) = arrival {
            arrival = match self.header_at(turn, here.at) {
                Some(Message::Text { field, body_start }) => {
                    let end = self.segment_end(field, turn, body_start);
                    let body = &turn.text[body_start..end.body_end];
                    match &field.sink {
                        Sink::Reasoning => append_segment(&mut out.reasoning, body),
                        Sink::Content => append_segment(&mut out.content, body),
                        // `header_at` filters the tool field out of this branch.
                        Sink::ToolCalls { .. } => {}
                    }
                    self.next_arrival(turn, end.resume)
                }
                Some(Message::Tool {
                    recipient,
                    body_start,
                }) if here.terminated => {
                    self.collect_tool_calls(turn, recipient, body_start, &mut out.tool_calls);
                    self.next_arrival(turn, body_start)
                }
                // Either a tool header that no message terminated before — the
                // model quoting the wire syntax, which is text and never an
                // action — or bytes that are no header at all. Move to the next
                // header, never into these bytes. If a text segment was open
                // across them, `next_message_boundary` already kept them in it.
                Some(Message::Tool { .. }) | None => self.next_arrival(turn, here.at),
            };
            // The walk always advances: `next_arrival` -> `next_anchor` ->
            // `next_token_prefixed_marker` returns a match at `start >= from`,
            // and `arrival_after` sets `at = anchor + start_anchor.len()` with
            // `start_anchor` validated non-empty at construction. So this branch
            // is unreachable, and I could not construct an input that reaches it.
            //
            // It is a `break` rather than a `debug_assert!` anyway, because the
            // consequence in release differs in kind, not degree: this is an
            // unbounded `while let` over untrusted model output, running on the
            // `"mlx-model"` OS thread, inside a function documented "infallible by
            // design". A hang is the one failure a fallible parser cannot report
            // and a `debug_assert!` cannot prevent. The guarantee above is also
            // stated as "at or after" — "at" is exactly the hole — so one branch
            // buys the difference between a wrong answer and a wedged thread.
            //
            // Breaking (rather than continuing) returns the turn parsed so far,
            // which is the conservative direction: a tool call is only ever
            // ADDED by a later arrival, so a truncated walk can lose a call but
            // never invent one.
            match arrival {
                Some(next) if next.at > here.at => {}
                _ => break,
            }
        }

        out
    }

    /// Every marker a SPAN MAY COVER: [`START_MARKER`], `<|message|>`, and the
    /// message terminators. Derived from the compiled spec so a fixture cannot
    /// drift from what `parse` reads.
    ///
    /// `start_anchor` is deliberately absent even though `parse` reads it
    /// structurally, and that absence is the fix for how the two modules came to
    /// disagree. A span covers one token's decoded bytes; `<|start|>assistant` is a
    /// token plus nine characters of template text, so `super::stream_guard` cannot
    /// emit a span for it and neither may a fixture. The old list contained it, the
    /// helpers below minted 18-byte spans from it, and 60-odd tests then asserted
    /// behaviour that no real turn could reach — the parser's anchor gate was dead
    /// in production and green in CI at the same time.
    ///
    /// So this is the whole contract, in one place: a fixture may mint these and
    /// nothing else. `pieces` panics otherwise.
    /// The compiled message-terminator set — see [`Self::terminators`].
    ///
    /// `#[cfg(test)] pub(super)` rather than `pub`: `super::stream_guard`'s
    /// cross-module tests need it to assert that its own `CONTROL_MARKERS` inventory
    /// has not drifted from what this parser reads, and that assertion is the drift
    /// pin that would have caught the missing `<|end_of_text|>` in the first place.
    /// Nothing in production reads it, so it is not public surface.
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn terminators(&self) -> &[String] {
        &self.terminators
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn default_role(&self) -> &str {
        &self.default_role
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn start_anchor(&self) -> &str {
        &self.start_anchor
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn tool_call_transform(&self) -> Option<&serde_json::Value> {
        self.tool_call_transform.as_ref()
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn next_arrival_at(&self, turn: GeneratedTurn<'_>, from: usize) -> Option<usize> {
        self.next_arrival(turn, from).map(|arrival| arrival.at)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn fields_for_test(&self) -> Vec<CompiledFieldForTest<'_>> {
        self.fields
            .iter()
            .map(|field| CompiledFieldForTest {
                open_pattern: field.open.as_str(),
                close: &field.close,
                sink: match &field.sink {
                    Sink::Reasoning => FieldSinkForTest::Reasoning,
                    Sink::Content => FieldSinkForTest::Content,
                    Sink::ToolCalls { tag, .. } => FieldSinkForTest::ToolCalls {
                        tag_pattern: tag.as_str(),
                    },
                },
            })
            .collect()
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn mintable_markers(&self) -> Vec<&str> {
        let mut markers = vec![START_MARKER, MESSAGE_MARKER];
        markers.extend(self.terminators.iter().map(String::as_str));
        markers
    }

    /// TEST ONLY. Parses `text` while ASSERTING that every marker-shaped byte
    /// sequence in it was produced by a real control token.
    ///
    /// This asserts a contract; it does not check one, and it cannot — the check is
    /// impossible here, which is the entire reason [`GeneratedTurn`] exists. It is
    /// correct for fixtures because they are written as if the model had emitted
    /// real markers. It would be catastrophic in production, where the input is the
    /// model's untrusted output and the marker shapes are exactly what an
    /// explanation of the wire format contains. Hence `test-hooks`: the only
    /// production path is `super::stream_guard`, which has the token ids.
    ///
    /// It mints exactly [`Self::mintable_markers`], so the spans it produces are
    /// shapes a real guard emits — a `<|start|>` span of nine bytes, not an
    /// 18-byte one for `<|start|>assistant` that no tokenizer can make. A fixture
    /// whose provenance is unreachable proves nothing about the parser, however
    /// green it is.
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn parse_asserting_every_marker_shape_is_a_token(&self, text: &str) -> ParsedTurn {
        let mut spans: Vec<Range<usize>> = Vec::new();
        for marker in self.mintable_markers() {
            let mut from = 0;
            while let Some(i) = text[from..].find(marker) {
                spans.push(from + i..from + i + marker.len());
                from += i + marker.len();
            }
        }
        spans.sort_by_key(|s| s.start);
        self.parse(GeneratedTurn::from_token_spans(text, &spans))
    }
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
#[derive(Debug)]
pub enum FieldSinkForTest<'a> {
    Reasoning,
    Content,
    ToolCalls { tag_pattern: &'a str },
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
#[derive(Debug)]
pub struct CompiledFieldForTest<'a> {
    pub open_pattern: &'a str,
    pub close: &'a [String],
    pub sink: FieldSinkForTest<'a>,
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn coerce_tool_calls_for_test(
    schemas: Option<&crate::tools::ToolArgSchemas>,
    calls: &mut [crate::tools::ToolCallResult],
) {
    crate::tools::coerce_tool_calls(schemas, calls);
}

/// The checkpoint's `response_template`, transcribed — plus the top-level
/// `eos_token` beside it, because [`ResponseTemplate::terminators`] is derived from
/// both. Verified against the real file by `real_checkpoint_response_template_parses`.
///
/// `eos_token` is OUTSIDE `response_template` here for the same reason it is in the
/// real file: it is the tokenizer's stop token, not part of the parse spec. Leaving
/// it out would compile every unit test against a `terminators` set the real
/// checkpoint does not have, which is exactly how the `<|end_of_text|>` leak stayed
/// invisible — and since `mintable_markers` derives from `terminators`, having it
/// here is also what lets a fixture mint an EOS span at all.
///
/// Lives here rather than inside `mod tests` so `super::stream_guard`'s
/// cross-module tests compile the SAME transcription this file's tests do. Two
/// copies of a parse spec is how the two modules would drift apart again.
#[cfg(any(test, feature = "test-hooks"))]
const SPEC_JSON_INNER: &str = r#"{
      "eos_token": "<|end_of_text|>",
      "response_template": {
        "defaults": {"role": "assistant"},
        "start_anchor": "<|start|>assistant",
        "fields": {
          "reasoning_content": {"open_pattern": "to=self<\\|message\\|>", "close": "<|eom|>", "content": "text"},
          "content": {"open_pattern": "to=user<\\|message\\|>", "close": ["<|eot|>", "<|eom|>"], "content": "text"},
          "tool_calls": {
            "open_pattern": "<atem:invoke\\b[^>]*?\\bname=\"(?P<name>[^\"]+)\">",
            "close": "</atem:invoke>", "content": "xml-inline", "repeats": true,
            "content_args": {
              "tag_pattern": "<atem:parameter\\b[^>]*?\\bname=\"(?P<key>[^\"]+)\"[^>]*?>(?P<value>.*?)</atem:parameter>",
              "value_parser": {"name": "json", "args": {"allow_non_json": true, "strip": false}}
            },
            "transform": {"type": "function", "function": {"name": "{name}", "arguments": "{content}"}}
          }
        }
      }
    }"#;

#[cfg(all(test, not(feature = "test-hooks")))]
pub(super) const SPEC_JSON: &str = SPEC_JSON_INNER;

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub const SPEC_JSON: &str = SPEC_JSON_INNER;

/// Turns whose HEADER GRAMMAR the two modules read differently: this parser
/// accepts them, `super::stream_guard` refuses them.
///
/// The guard reimplements the header grammar over decoded text because it needs
/// only a tokenizer, not a checkpoint directory — a deliberate architecture choice
/// its own module docs defend. The cost is two grammars, and they have drifted in
/// two measured places:
///
/// - **byte-0 leading space.** [`AT_START_PREFIXES`] is `["", " "]`, so this parser
///   opens a message at `to=user<|message|>`; the guard requires
///   `BARE_HEADER_PREFIX` (`" to="`) byte for byte.
/// - **`<` in a recipient.** The guard's `is_recipient` rejects ANY `<`; this parser
///   rejects only whitespace and a recipient containing the whole `start_anchor`, so
///   `a<b` is a legal tool recipient here.
///
/// Lives here rather than in `mod tests` for the same reason [`SPEC_JSON`] does:
/// both halves of the pin compile the SAME inputs, so neither can drift into
/// testing a case the other no longer covers. The halves are
/// `the_parsers_header_grammar_is_the_laxer_of_the_two` (below) and
/// `super::stream_guard`'s
/// `a_header_the_guard_refuses_never_reaches_this_parser` — read them together;
/// either alone proves nothing about the seam.
///
/// **Not a defect today, and the reason is the whole point of pinning it.** The
/// guard is the STRICTER side at both points, and `stop()` discards the rest of the
/// turn, so these bytes never reach `parse` in production: measured through the
/// seam, all of them attribute nothing and authorise nothing. Unifying the two
/// grammars is M1's call — it means the guard depending on a `ResponseTemplate` —
/// and the direction that matters is that it must not be unified by RELAXING the
/// guard, because case 2 shows the laxer grammar reaching an ACTION.
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub const GRAMMAR_DIVERGENCES: &[&str] = &[
    // 1. No leading space. This parser: `content = Some("hello")`.
    "to=user<|message|>hello<|eot|>",
    // 2. `<` in the recipient, carrying a real ATEM block. This parser:
    //    `tool_calls = [a<b { p: 1 }]` — a CALL, not merely some text.
    " to=a<b<|message|><atem:invoke name=\"a<b\">\
     <atem:parameter name=\"p\">1</atem:parameter></atem:invoke><|eot|>",
];
