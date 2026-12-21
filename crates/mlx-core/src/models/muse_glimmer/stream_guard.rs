//! Streaming safety for Muse-Glimmer's ATEM surface.
//!
//! Three hazards, all structural rather than incidental:
//!   * `<atem:*>` XML is ordinary BPE text and splits across token boundaries,
//!     so a naive emitter leaks `<atem` fragments out of a tool call.
//!   * the model's first characters are ` to=<recipient><|message|>`, which is
//!     routing metadata, not content.
//!   * `<|eom|>` (200007) is deliberately not a stop, so the model can emit
//!     `<|start|>user<|message|>` and self-play a whole conversation.
//!
//! # What decides that a chunk is content
//!
//! The `to=` value, and nothing else. `to=self` is chain-of-thought, `to=user`
//! is the answer, and any other recipient is a tool call. So [`StreamGuard`]
//! runs a two-state machine — [`State::AwaitingHeader`] until `<|message|>`
//! closes the routing header, then [`State::InMessage`] with the channel that
//! header selected — and only [`Channel::Content`] text ever reaches an
//! [`GuardOutcome::Emit`]. Reasoning and tool-call bodies are consumed and
//! dropped, never buffered for later release.
//!
//! The recipient decides the `<atem:*>` surface too, and for the same reason.
//! `chat_template.jinja` renders an ATEM block only on a
//! `<|start|>assistant to=<tool>` message, so a block inside a `to=user` answer or
//! a `to=self` thought is not a call the model was trained to make — it is prose,
//! most likely written because a human asked how the tools work. The
//! [`State::InMessage`] `xml` latch therefore arms on the TOOL channel only. One
//! needle set for every channel truncated an answer at its own markup, and — since
//! a latched body is fail-closed at `<|eom|>` and `<|start|>` — ENDED THE TURN over
//! a thought that quoted the syntax, so the real answer was never generated.
//! [`super::output_parser`] has ruled this way since its own round 3; the guard
//! disagreed with it on byte-identical input until the seam was tested.
//!
//! A header is valid only if it matches one of two literal prefixes **byte for
//! byte** — [`BARE_HEADER_PREFIX`] for the turn's first message,
//! [`ANCHORED_HEADER_PREFIX`] for every later one — followed by a recipient that
//! is a single token with no whitespace and no `<`. Anything else ends the turn;
//! see [`classify_header`]. Three rounds of exploits pushed it there:
//!
//!   * matching only the *first* `<|start|>` accepted
//!     `<|start|>assistant<|start|>user to=user<|message|>`, and the forged user
//!     message was emitted as content.
//!   * reading the recipient as the header's *suffix* accepted
//!     ` to=user to=self`, disagreeing with the checkpoint's own
//!     `to=user<\|message\|>` open pattern about which channel it is.
//!   * `trim_start()` on the header and after the anchor accepted zero spaces,
//!     two spaces, a tab, a newline, and a missing leading space —
//!     `<|start|>assistantto=user<|message|>` published its payload at **every
//!     one of 73 two-chunk cuts**. Accepting a family of spellings where the
//!     protocol names exactly one is the same class of mistake as searching for
//!     a marker instead of matching it at the position it must occupy.
//!
//! All of them end the turn now, and a legal-neighbour control accompanies each
//! rejection so the strictness cannot silently start refusing real turns. The
//! guard is deliberately stricter than [`super::output_parser`]: the parser
//! reports segments after the fact and can afford to file a malformed header
//! somewhere harmless, while the guard has to decide, before the rest of the turn
//! arrives, whether to publish.
//!
//! # Why the hold-back is measured in characters
//!
//! Every literal in `MARKER_LITERALS` is plain text the tokenizer is free to
//! split anywhere, so the tail of the stream is always ambiguous: `<atem:fun`
//! is either the start of a tool call or nine characters of an answer, and only
//! the next token says which. The guard therefore withholds the last
//! `HOLD_BACK_CHARS` **characters** of unresolved content — characters, so a
//! multi-byte scalar is never cut in half — and releases everything in front of
//! them. Since `HOLD_BACK_CHARS` is at least as long as the longest literal, a
//! marker that is still incomplete at the end of the buffer always lies wholly
//! inside the withheld tail and cannot leak. A marker that *is* complete has
//! already been found by the scan, and text in front of a found marker is
//! unambiguous, so it is released in full — which is why real content does not
//! pay a permanent 24-character delay at every tool call.
//!
//! Since the scan became provenance-gated (below), the hold-back is no longer what
//! keeps a CONTROL marker from leaking — an emitted one is a single id, recognised
//! whole in one push, and a typed one is prose the parser reports too. It stays at 24
//! because the `<atem:*>` literals really are plain text the tokenizer splits
//! anywhere, and those are still matched whole on the tool channel. Shortening it is
//! a separate decision.
//!
//! [`StreamGuard::flush`] drains the tail at end of turn. It strips a trailing
//! partial marker first: the tail is by definition the ambiguous part, and a
//! turn that stops mid-marker must not publish the fragment.
//!
//! # The lifecycle: `push_id`* then `flush`, and the turn is closed
//!
//! `flush` is **terminal**. Both ends of a turn are sticky, and for the same
//! reason: an [`GuardOutcome::EndTurn`] repeats forever so a caller that misses
//! the first one cannot restart a self-played turn, and a flushed guard rejects
//! every later id so a late token cannot rewrite a finalised one. Draining the
//! buffers without sealing was not a bookkeeping slip — the detokenizer bytes of
//! an "already dropped" scalar stayed live, and the next id revived it and
//! rewrote [`StreamGuard::raw_turn`], which is the text the parser reads to decide
//! whether a tool call was authorised.
//!
//! So the caller's contract is: push ids until an outcome is `EndTurn` or the
//! stream stops, call `flush` **once** for the trailing content, then read
//! `raw_turn` for the parser. `raw_turn` stays valid for the guard's whole life;
//! the next turn gets a **new guard**, which is also how `max_messages` and
//! `max_tokens` stay per-turn.
//!
//! # The guard consumes token **ids**, and decodes them itself
//!
//! [`StreamGuard::push_id`] takes one sampled token id and charges exactly one
//! token, because a token id **is** one token by construction. Three earlier
//! shapes all failed, each in the same way — they asked the caller how many
//! tokens some text was worth:
//!
//!   * inferring the count from decoded text was a guess, and the guess was wrong:
//!     64 characters per token, while 70 tokens in this checkpoint decode to more
//!     than that, the longest to 113, so an honest eight-token turn was cut off;
//!   * trusting a `tokens: usize` argument let a caller label a 1 MiB chunk
//!     "1 token", and two of those streamed 2,097,152 characters under a cap of 2;
//!   * `push(&[&str])`, one slice entry per token, still let the caller draw the
//!     boundaries: four separate `a` tokens collapse into the single entry
//!     `"aaaa"`, and seven logical tokens went through under a cap of four.
//!
//! A decoded string cannot carry its own token boundary, so there is no longer a
//! way to hand this type text. `push_ids` is **implemented as repeated
//! `push_id`**, which makes a batch/scalar divergence impossible rather than
//! tested-against — the previous per-call buffer bound rejected a 9,280-token
//! batch that the same ids passed one at a time streamed in full.
//!
//! # Bounds are enforced incrementally, never per call
//!
//! No legal token sequence may become an [`GuardOutcome::EndTurn`] because of how
//! the caller grouped it. Every bound is therefore cumulative over the turn:
//! `max_tokens` counts ids, [`MAX_TURN_CHARS`] counts retained characters, and the
//! header region is bounded by `header_allowance` — **derived in
//! [`StreamGuard::new`] from the longest recipient the caller declares**, not by a
//! fixed number. A fixed 128 was the same mistake as the 64: this checkpoint's
//! template admits tool names long enough to push an anchored header past it, so
//! the bound rejected legal output. [`ABSOLUTE_MAX_HEADER_CHARS`] is the separate
//! memory bound behind it, and the header limit is measured on the **region**, not
//! on the buffer, so it cannot depend on chunking either.
//!
//! # Provenance for the parser
//!
//! Because the guard sees ids, it knows which `<|…|>` characters were a real
//! control token and which the model merely typed. It accumulates the turn's raw
//! text and the byte spans of the control tokens it decoded, and
//! [`super::output_parser::GeneratedTurn::from_guard`] — reached through
//! [`StreamGuard::generated_turn`] — is how the parser receives both. That
//! distinction is the whole point: `<|eot|>` from token 200008 and `<|eot|>` typed
//! as seven characters are the same bytes, and a quoted terminator was authorising
//! real tool calls.
//!
//! Spans are recorded only for ids that [`StreamGuard::new`] resolved to a control
//! literal through the tokenizer, so a span is never guessed. Omitting one costs
//! only recognition; inventing one re-opens the bypass.
//!
//! # Provenance decides the scan too, not only what the parser is told
//!
//! `scan` used to match decoded TEXT (`earliest`, plain `str::find`) and consult
//! `control_ids` only to record spans, so on bytes the model TYPED the guard cut the
//! stream where the parser reported prose — and, worse, opened a channel where the
//! parser opened none. Measured on the real vocabulary with ordinary sampleable ids,
//! a typed `<|eom|><|start|>assistant to=user<|message|>` inside a `to=self` message
//! made the guard STREAM the rest of the chain of thought as the answer, byte for
//! byte the text the parser puts in `reasoning` with `content = None`. A second
//! shape did the same with a real `<|eom|>`, a typed anchor and one real
//! `<|message|>`. Both are reachable by a model merely explaining the protocol.
//!
//! So the rule is now one sentence: **a CONTROL literal exerts structural authority
//! only where a control token put those bytes there, or where ONE id's own text
//! contained them; the ATEM literals keep being decided by the recipient.** That is
//! [`StreamGuard::authority_spans`], a guard-private SUPERSET of the spans handed to
//! the parser — inventing an entry in the parser's set would re-open the very bypass
//! `GeneratedTurn` closes, so the two sets stay separate. The second clause is what
//! keeps `a_token_carrying_a_terminator_and_more_publishes_neither` passing: a single
//! token spelling a terminator plus trailing text still stops the turn, and it does
//! so locally rather than by trusting any vocabulary property.
//!
//! Provenance is not a lookahead problem, which is why this fits in `scan` at all:
//! `push_id` appends a marker's span BEFORE calling `scan`, so a marker's provenance
//! exists the instant its bytes do. The `<atem:*>` needles stay text-matched — the
//! template writes them as ordinary characters, so no id can ever provenance them and
//! gating them would drop every real tool call. That split, control-by-provenance and
//! ATEM-by-recipient, is the same one `output_parser::CompiledField::earliest_close`
//! already makes.
//!
//! Every gated decision can only fail by NOT firing, and not firing leaves the guard
//! in the channel it is already in: suppressed on `Reasoning`/`ToolCall`, and "the
//! answer keeps flowing" on `Content`. So the failure mode is *prose survives*, never
//! *a payload escapes*. Two divergences remain, both on EMITTED tokens and both with
//! the guard publishing strictly LESS than the parser attributes — a bare
//! `<|message|>` inside a body, and an unterminated anchored header mid-answer. They
//! are recorded, with the resolution above, by
//! `a_control_marker_inside_an_answer_means_the_same_to_both_sides`.
//!
//! **This guard is the only producer.** The parser's raw-span constructor is
//! module-private to `output_parser`, so `from_guard` is the sole non-test way to
//! build a `GeneratedTurn` and it demands a real guard. `pub(super)` was not enough:
//! it reached every sibling in `models::muse_glimmer`, M1's `model.rs` included, and
//! a non-test sibling with no guard and no tokenizer really did parse typed text
//! into `rm { path: "/" }`.

use std::collections::HashMap;
use std::ops::Range;
use std::sync::Arc;

use tokenizers::Tokenizer;

/// Held-back tail, in characters. Must be at least the longest entry of
/// [`MARKER_LITERALS`] (currently `</atem:function_calls>` and
/// `<atem:parameter name="`, both 22); the spec asks for `>= 24`.
///
/// Since fix round 5 the bound is conservative on the content channel rather than
/// exact: the ATEM literals are prose there, so what actually has to fit is the
/// longest CONTROL literal, `<|end_of_text|>` at 15. It stays at 24 because the
/// tool channel still detects the ATEM literals whole, and because a hold-back
/// derived from the full inventory cannot be wrong by being too long.
pub(super) const HOLD_BACK_CHARS: usize = 24;

/// Every literal that must never be split across an emit boundary, and the set
/// the hold-back length is derived from.
///
/// The scanner does not match these one by one — it matches [`ATEM_OPEN`] and
/// [`ATEM_CLOSE`], which are prefixes of every `<atem:*>` entry here, so
/// detection fires by a literal's 6th or 7th character. The full literals are
/// still the inventory that sets the bound: hold back less than the longest one
/// and a suffix of it can be released before the scan can see it whole.
/// `every_marker_literal_starts_with_a_detected_prefix` pins that relationship.
pub(super) const MARKER_LITERALS: &[&str] = &[
    "<|start|>",
    "<|message|>",
    "<|eom|>",
    "<|eot|>",
    "<|end_of_text|>",
    ATEM_CALLS_OPEN,
    ATEM_CALLS_CLOSE,
    "<atem:invoke name=\"",
    "</atem:invoke>",
    "<atem:parameter name=\"",
    "</atem:parameter>",
];

/// `user`, `self`, and `commentary` are in the protocol, so they must fit
/// whatever tool list the caller declares — including none at all.
const BUILTIN_RECIPIENT_CHARS: usize = COMMENTARY_RECIPIENT.len();

/// Absolute bound on the header region, whatever recipient allowance the caller
/// asks for. Purely a memory bound: it exists so an unbounded header stays
/// impossible even if `max_recipient_chars` arrives absurd, not to express any
/// protocol limit.
const ABSOLUTE_MAX_HEADER_CHARS: usize = 4096;

/// Absolute bound on the characters one turn may retain, counted **cumulatively
/// across the turn**, not per call — a bound measured per call is exactly what let
/// a 9,280-token batch end the turn while the same ids one at a time streamed in
/// full.
///
/// `max_tokens` is the primary bound; this is the memory backstop for a caller
/// that sets `max_tokens` very high, since the retained turn text grows with every
/// accepted token. 4 MiB is roughly 37,000 of this checkpoint's longest tokens.
const MAX_TURN_CHARS: usize = 1 << 22;

/// Bound on the ids held back while a UTF-8 scalar is still incomplete.
///
/// Stateful detokenization keeps a small window — measured at **2 ids** for every
/// multi-id scalar in this checkpoint, including `😀` and `🌤️`. 64 is far above
/// that; it exists so a stream that never completes a scalar cannot buffer ids
/// forever, since those ids are guard state that [`MAX_TURN_CHARS`] does not see
/// (their text has not materialised yet).
const MAX_PENDING_DECODE_IDS: usize = 64;

/// The control markers whose *provenance* the parser needs: the ones the
/// tokenizer renders from a single special-token id, so "the model emitted the
/// marker" and "the model typed those characters" are distinguishable.
///
/// The `<atem:*>` literals are deliberately absent — the template writes them as
/// ordinary characters, so there is no id for them to have provenance from, and
/// claiming one would be inventing a span.
const CONTROL_MARKERS: &[&str] = &[MSG, START, EOM, EOT, EOS];

// The literals shared below are `pub(super)` so the parser's load checks and
// runtime grammar use the same spellings as this guard's hardcoded surface. The
// seam otherwise fails silently, because the guard is built from a `Tokenizer`
// alone and never sees a response spec.
//
// The dependency runs PARSER -> GUARD and only that way. Nothing here reads a
// `ResponseTemplate`, which is what keeps this module's tokenizer-only dependency (see
// the module docs) intact; making the guard derive its prefixes from a spec is the
// unification M1 owes, not this.

/// Closes the routing header; anywhere else it is a marker the model must not
/// be able to put into a content delta.
pub(super) const MSG: &str = "<|message|>";
/// Opens a new message. Only ever legal at the very front of a header, and only
/// followed by `assistant` — see [`ANCHORED_HEADER_PREFIX`].
pub(super) const START: &str = "<|start|>";
/// End of message — explicitly **not** a stop token.
pub(super) const EOM: &str = "<|eom|>";
/// End of turn (200008) and end of text (200001): both terminal.
pub(super) const EOT: &str = "<|eot|>";
pub(super) const EOS: &str = "<|end_of_text|>";
/// Detection prefixes for the whole `<atem:*>` surface.
pub(super) const ATEM_OPEN: &str = "<atem:";
pub(super) const ATEM_CLOSE: &str = "</atem:";
pub(super) const ATEM_CALLS_OPEN: &str = "<atem:function_calls>";
pub(super) const ATEM_CALLS_CLOSE: &str = "</atem:function_calls>";
const ATEM_INVOKE_OPEN_PREFIX: &str = "<atem:invoke";
const ATEM_INVOKE_CLOSE: &str = "</atem:invoke>";
const ATEM_PARAM_OPEN_PREFIX: &str = "<atem:parameter";
const ATEM_PARAM_CLOSE: &str = "</atem:parameter>";
/// The only role this guard recognizes on generated-message headers.
pub(super) const ASSISTANT_ROLE: &str = "assistant";
/// The recipients the protocol reserves for TEXT, named rather than spelled
/// inline in [`channel_for`] so that one source of truth answers both "which
/// channel does the guard route this recipient to" and "which headers the parser
/// treats as text rather than tool calls".
pub(super) const CONTENT_RECIPIENT: &str = "user";
pub(super) const COMMENTARY_RECIPIENT: &str = "commentary";
pub(super) const REASONING_RECIPIENT: &str = "self";
/// The turn's **first** header, byte for byte: one ASCII space then `to=`. Its
/// `<|start|>assistant` came from the generation prompt, not the stream.
const BARE_HEADER_PREFIX: &str = " to=";
/// Every **later** header, byte for byte: the checkpoint's `start_anchor`
/// (`<|start|>assistant`) followed by [`BARE_HEADER_PREFIX`] — one literal, so
/// that no second `<|start|>`, no other role and no other separator can hide
/// behind a valid prefix. `header_prefixes_are_exact` pins the decomposition.
const ANCHORED_HEADER_PREFIX: &str = "<|start|>assistant to=";

/// What the caller may do with a chunk.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GuardOutcome {
    /// Release this text as a content delta. Never contains routing metadata,
    /// reasoning, a tool-call body, or a partial marker.
    Emit(String),
    /// Nothing releasable yet. Not an error: either the tail is still
    /// ambiguous, or the text belonged to a non-content channel.
    Hold,
    /// Stop decoding. The turn hit a cap, a terminator, or a forged role.
    /// Content already resolved is **not** discarded — call
    /// [`StreamGuard::flush`] to drain it.
    EndTurn,
}

/// **Why** a turn is over — the one thing [`GuardOutcome::EndTurn`] cannot say.
///
/// `EndTurn` is returned identically for a model that ended its own turn with
/// `<|eot|>` and for a turn the token cap cut in half, and
/// `output_parser::ParsedTurn` carries no truncation flag either. So a caller had
/// nothing to gate on, and the first two reviews of this module both proposed
/// fixing that inside the PARSER, by refusing tool calls from a message with no
/// terminator. That is the wrong side: a refusal is irreversible and, measured, it
/// discards complete calls in two cases — several fully closed invokes cut off by
/// the cap, and a correctly closed tool message ended by `<|end_of_text|>`, which
/// is not truncated at all. See `output_parser::ResponseTemplate::collect_tool_calls`.
///
/// A SIGNAL cannot silently discard anything: it only adds information the caller
/// did not have. What a caller may reasonably do with `TokenCap` is hold back the
/// LAST tool call, which is a per-call decision only the dispatcher can make —
/// never drop the whole list, and never in the parser, which cannot see this.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TurnEnd {
    /// Still running. Keep feeding ids.
    Open,
    /// A real, provenanced turn terminator — `<|eot|>` or `<|end_of_text|>` — that
    /// the model itself emitted. The only ending that means the model finished.
    Terminator,
    /// The allowance ran out: `max_tokens` ids were consumed, and the turn is
    /// sealed on the LAST of them — not on some later id the caller was never
    /// allowed to sample. A loop that stops after exactly `max_tokens` ids, which
    /// is the shape of every decode loop in this crate, therefore reports this
    /// without spending a forward pass on a token it may not have.
    ///
    /// The retained turn is a strict PREFIX of what the model would have written,
    /// so whatever the parser reports from it is byte-complete but the message it
    /// sat in may not have ended.
    ///
    /// A turn whose last permitted id was a real terminator is
    /// [`TurnEnd::Terminator`], not this: the model finished inside its budget, and
    /// nothing about it is truncated.
    TokenCap,
    /// The guard refused the stream and failed closed: a forged or over-long
    /// header, `<|eom|>`/`<|start|>` inside an unterminated tool body, an id this
    /// vocabulary does not contain, a decode error, or one of the memory bounds.
    /// Also a prefix, and additionally one whose tail was deliberately discarded.
    Refused,
    /// [`StreamGuard::flush`] ended a turn nothing else had ended — i.e. the CALLER
    /// stopped feeding ids, on its own stop-token check or its own budget. The
    /// guard has no opinion about whether that was a completion.
    Caller,
}

mod channel_vis {
    /// Which channel the current message's `to=` value selected.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub enum Channel {
        /// `to=user` or `to=commentary` — user-visible text, and the only
        /// channel that is ever emitted.
        Content,
        /// `to=self` — chain-of-thought.
        Reasoning,
        /// Any other recipient. A *missing* or malformed one does not land here — it
        /// ends the turn ([`super::HeaderVerdict::Invalid`]).
        ToolCall,
    }
}
use channel_vis::Channel;

/// Which non-tool channel [`State::InText`] is reading. Separating text channels
/// from [`State::InToolCall`] makes it structurally impossible for a text channel
/// to arm the ATEM XML tracker.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TextChannel {
    /// `to=user` or `to=commentary` — streamed to the user.
    Content,
    /// `to=self` — suppressed chain-of-thought.
    Reasoning,
}

/// Incremental ATEM XML structure state inside a [`Channel::ToolCall`] message.
///
/// Muse-Glimmer 1.5 emits parallel tool calls as consecutive assistant messages
/// separated by `<|eom|>`:
///
/// ```text
/// <|start|>assistant to=tool_a<|message|><atem:function_calls>
/// <atem:invoke name="tool_a">...</atem:invoke>
/// </atem:function_calls><|eom|><|start|>assistant to=tool_b<|message|>...
/// ```
///
/// Tracking open/close state incrementally lets `<|eom|>` transition cleanly to
/// [`State::AwaitingHeader`] once an ATEM block is cleanly closed
/// ([`Self::AfterCallsClose`] or [`Self::AfterBareInvoke`]), while keeping every
/// unclosed or malformed ATEM body fail-closed (`TurnEnd::Refused` on `<|eom|>`
/// or `<|start|>`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ToolXmlState {
    /// Before any `<atem:` / `</atem:` markup has appeared in this tool message.
    /// Leading whitespace is ignored; non-whitespace prose marks `saw_non_ws` so
    /// a later `<atem:` transitions straight to [`Self::Malformed`].
    BeforeXml { saw_non_ws: bool },
    /// Inside `<atem:function_calls>...</atem:function_calls>`, expecting
    /// whitespace, `<atem:invoke ...>`, or `</atem:function_calls>`.
    InCalls,
    /// Saw `<atem:invoke` plus whitespace; scanning attributes until unquoted `>`.
    /// Tracking `in_quote` lets tool names containing `>` (e.g. `name="a>b"`)
    /// survive without closing the tag early.
    InInvokeOpenTag { wrapped: bool, in_quote: bool },
    /// Inside `<atem:invoke ...>...</atem:invoke>`, expecting whitespace,
    /// `<atem:parameter ...>`, or `</atem:invoke>`.
    InInvoke { wrapped: bool },
    /// Saw `<atem:parameter` plus whitespace; scanning attributes until unquoted `>`.
    InParamOpenTag { wrapped: bool, in_quote: bool },
    /// Inside `<atem:parameter ...>...</atem:parameter>`. Arbitrary body bytes
    /// stream through in O(1) memory until `</atem:parameter>`.
    InParamValue { wrapped: bool },
    /// Cleanly closed bare `</atem:invoke>` (no `<atem:function_calls>` wrapper).
    /// Another `<atem:invoke ...>` or whitespace + `<|eom|>`/`<|eot|>`/`<|end_of_text|>`
    /// may follow; any other non-whitespace transitions to [`Self::Malformed`].
    AfterBareInvoke,
    /// Cleanly closed `</atem:function_calls>`. Only whitespace + `<|eom|>` /
    /// `<|eot|>` / `<|end_of_text|>` may follow; any other non-whitespace
    /// transitions to [`Self::Malformed`].
    AfterCallsClose,
    /// Malformed or unexpected markup around ATEM XML. Fail-closed: `<|eom|>` and
    /// `<|start|>` stop with [`TurnEnd::Refused`]; `<|eot|>`/`<|end_of_text|>` stop
    /// with [`TurnEnd::Terminator`].
    Malformed,
}

/// Result of matching a literal ATEM tag at byte 0 of a non-empty `pending` slice.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TagMatch {
    /// Complete tag matched; value is bytes to drain from `pending`.
    Matched(usize),
    /// `pending` is still a strict prefix of this tag; wait for more input.
    Incomplete,
    /// `pending` cannot match this tag.
    NoMatch,
}

/// What a (possibly incomplete) header region is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum HeaderVerdict {
    /// Still a prefix of something valid. Wait for more input; if `<|message|>`
    /// has already arrived, the header is finished and this means `Invalid`.
    Incomplete,
    /// Not a header the protocol can produce. Ends the turn.
    Invalid,
    Routed(Channel),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum State {
    /// Before `<|message|>`: routing metadata. Never emitted, never dropped —
    /// the role and the `to=` value both live here and are needed whole.
    AwaitingHeader,
    /// Inside a text channel (`to=user`, `to=commentary`, or `to=self`).
    /// ATEM markup here is prose — never tracked or refused.
    InText(TextChannel),
    /// Inside a tool-call channel (`to=<tool>`), tracking ATEM XML open/close
    /// state so cleanly closed parallel tool calls can continue across `<|eom|>`
    /// while unclosed or malformed XML stays fail-closed.
    InToolCall(ToolXmlState),
}

/// Guards one assistant turn's token stream.
///
/// Feed every sampled token id to [`Self::push_id`] in order, call [`Self::flush`]
/// once when the turn ends, then read [`Self::raw_turn`] for the parser. One guard
/// per turn; it is not resettable, and the retained turn text lives as long as it
/// does.
pub struct StreamGuard {
    /// Decodes ids and identifies the control ones. Shared because a turn is
    /// short-lived and the tokenizer is not.
    tokenizer: Arc<Tokenizer>,
    /// The ids that render a control marker, resolved through the tokenizer in
    /// [`Self::new`]. A span is recorded only for these, so it can never be a
    /// guess — see [`Self::raw_turn`].
    control_ids: HashMap<u32, &'static str>,
    state: State,
    /// Stream text that is not yet unambiguous. In `AwaitingHeader` this is the
    /// whole header; in `InMessage` it is at most `HOLD_BACK_CHARS` characters
    /// plus the token just pushed.
    pending: String,
    /// Content that is unambiguous but not yet handed back, because the push
    /// that resolved it ended the turn.
    ready: String,
    /// Every character this turn decoded, in order, including headers, markers,
    /// reasoning and tool bodies. This is the parser's input, not the caller's.
    raw: String,
    /// Byte ranges in `raw` covering the control markers, in push order — which is
    /// ascending and non-overlapping because `raw` only ever grows at the end.
    ///
    /// **The PARSER's provenance, and nothing else may be added to it.** It is what
    /// `output_parser` authorises tool calls from, so a range the guard merely
    /// believes is structural — see [`Self::authority_spans`] — must never land here.
    /// Putting one there re-opens the bypass `GeneratedTurn` exists to close.
    control_spans: Vec<Range<usize>>,
    /// Byte ranges in `raw` where a control marker exerts STRUCTURAL AUTHORITY over
    /// this guard's scan. A documented SUPERSET of [`Self::control_spans`], private
    /// to the guard, and never handed to the parser.
    ///
    /// ```text
    /// authority(range) = range in control_spans            (a real control token)
    ///                  u  range within one id's own piece  (one sampling decision)
    /// ```
    ///
    /// Clause one is the rule: a control literal is protocol structure only where a
    /// control token put those bytes there. Clause two is what keeps a real
    /// terminator from ever being MISSED, which would be a worse defect than every
    /// leak this gating fixes — a single vocabulary entry whose text is `<|eot|>`
    /// plus trailing text is not a control id, so clause one alone would publish
    /// `"answer<|eot|>LEAKED_AFTER_TERMINATOR"`. It is scoped to ONE id's decoded
    /// bytes on purpose: that is still one sampling decision, whereas a marker
    /// composed across ids is the model typing it out.
    ///
    /// Deliberately NOT resting on the vocabulary property that no key in this
    /// checkpoint contains a marker as a substring (measured: 0 of 202,048). That is
    /// the checkpoint's property, not this type's, and a variant tokenizer would
    /// silently un-gate the whole scan.
    authority_spans: Vec<Range<usize>>,
    /// Detokenizer state, owned rather than borrowed. These are exactly the three
    /// values `tokenizers::DecodeStream` keeps, passed to the free function
    /// `tokenizers::step_decode_stream` instead — see [`Self::push_id`] for why
    /// that matters.
    #[cfg(not(feature = "test-hooks"))]
    decode_ids: Vec<u32>,
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub decode_ids: Vec<u32>,
    #[cfg(not(feature = "test-hooks"))]
    decode_prefix: String,
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub decode_prefix: String,
    #[cfg(not(feature = "test-hooks"))]
    decode_prefix_index: usize,
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub decode_prefix_index: usize,
    max_messages: usize,
    max_tokens: usize,
    /// `ANCHORED_HEADER_PREFIX` plus the longest recipient the caller declared,
    /// clamped by [`ABSOLUTE_MAX_HEADER_CHARS`]. Derived in [`Self::new`] so the
    /// scan never consults a constant that the real tool list can exceed.
    #[cfg(not(feature = "test-hooks"))]
    header_allowance: usize,
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub header_allowance: usize,
    messages: usize,
    /// One per id accepted by [`Self::push_id`]. Not a number the caller supplies:
    /// three earlier shapes all let the caller decide what counted as a token.
    #[cfg(not(feature = "test-hooks"))]
    tokens: usize,
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub tokens: usize,
    /// Number of body tokens observed inside `to=self` reasoning messages.
    reasoning_tokens: u32,
    /// Whether the turn is over, and WHY — see [`TurnEnd`]. Replaces a bare `bool`
    /// so there is exactly one place that records the reason, set by the single
    /// [`Self::seal`] every terminal path already goes through.
    end: TurnEnd,
}

impl std::fmt::Debug for StreamGuard {
    /// Hand-written because `Tokenizer` is not `Debug`, and because dumping the
    /// whole retained turn into a panic message is not useful.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("StreamGuard")
            .field("state", &self.state)
            .field("pending", &self.pending)
            .field("ready", &self.ready)
            .field("raw_len", &self.raw.len())
            .field("control_spans", &self.control_spans.len())
            .field("messages", &self.messages)
            .field("tokens", &self.tokens)
            .field("end", &self.end)
            .finish()
    }
}

impl StreamGuard {
    /// `tokenizer` is the checkpoint's own, because the guard decodes ids itself:
    /// that is the only way a token count can mean tokens, and the only way a
    /// control marker can be told from the same characters typed out.
    ///
    /// `max_recipient_chars` is the longest `to=` value this turn can legitimately
    /// produce: the longest **configured tool name**, which the caller knows
    /// because it rendered the tool list. It is raised to
    /// [`BUILTIN_RECIPIENT_CHARS`] so `user` and `self` always fit, and the
    /// resulting header allowance is clamped by [`ABSOLUTE_MAX_HEADER_CHARS`].
    ///
    /// It exists because the fixed 128-character header limit it replaces was the
    /// same mistake as the 64-character-per-token budget before it: a made-up
    /// number the real system exceeds. A 107-character advertised tool name makes
    /// a 129-character anchored header, which that constant refused — and refused
    /// only *after* reasoning, since the bare form was 18 characters shorter, so
    /// the same tool worked in a turn's first message and not in its second.
    pub fn new(
        tokenizer: Arc<Tokenizer>,
        max_messages: usize,
        max_tokens: usize,
        max_recipient_chars: usize,
    ) -> Self {
        // The anchored prefix is the longer of the two, so one allowance covers a
        // bare header as well, with 18 characters of slack the byte-exact grammar
        // gives nowhere to hide.
        let header_allowance = ANCHORED_HEADER_PREFIX
            .chars()
            .count()
            .saturating_add(max_recipient_chars.max(BUILTIN_RECIPIENT_CHARS))
            .min(ABSOLUTE_MAX_HEADER_CHARS);
        // Resolved once, through the tokenizer, so provenance is a lookup rather
        // than a judgement. A marker this checkpoint does not have simply gets no
        // spans — omitting a span costs recognition, inventing one costs safety.
        let control_ids = CONTROL_MARKERS
            .iter()
            .filter_map(|marker| tokenizer.token_to_id(marker).map(|id| (id, *marker)))
            .collect();
        Self {
            tokenizer,
            control_ids,
            state: State::AwaitingHeader,
            pending: String::new(),
            ready: String::new(),
            raw: String::new(),
            control_spans: Vec::new(),
            authority_spans: Vec::new(),
            decode_ids: Vec::new(),
            decode_prefix: String::new(),
            decode_prefix_index: 0,
            max_messages,
            max_tokens,
            header_allowance,
            messages: 0,
            tokens: 0,
            reasoning_tokens: 0,
            end: TurnEnd::Open,
        }
    }

    /// Consumes one sampled token id. **The canonical entry point** — every decode
    /// loop in this crate already produces exactly this, one `u32` at a time
    /// (`engine/decode.rs:245`, `engine/mtp_turn.rs:1446`).
    ///
    /// Charges exactly one token, always, because an id is one token by
    /// construction. There is no way to make it charge fewer: the three previous
    /// shapes all asked the caller how many tokens some *text* was worth, and each
    /// was defeated in turn — most recently by collapsing four separate `a` tokens
    /// into the single slice entry `"aaaa"`, which let seven logical tokens through
    /// a cap of four.
    ///
    /// The turn is sealed [`TurnEnd::TokenCap`] as soon as the LAST id the
    /// allowance pays for has been processed, so the reason describes the TURN and
    /// not the caller's feeding habit. A loop that feeds exactly `max_tokens` ids
    /// and then flushes — the shape of every decode loop this points at — gets the
    /// cap; it does not have to offer a token it is not allowed to sample in order
    /// to learn that its budget ran out. The allowance is *also* checked before an
    /// id is decoded, so a token offered past `max_tokens` reaches neither a delta
    /// nor [`Self::flush`], and is not retained for the parser either.
    ///
    /// That seal runs AFTER the scan, which is what keeps a terminator on the last
    /// permitted id reported as [`TurnEnd::Terminator`]: a turn the model closed
    /// itself is not truncated, whatever the budget did, and labelling it
    /// `TokenCap` would make a cautious dispatcher hold back a complete tool call.
    /// [`Self::seal`] is first-reason-wins, so the scan's reason stands and the cap
    /// seal is a no-op behind it.
    ///
    /// **Detokenization is stateful.** This checkpoint is byte-level, so a single
    /// UTF-8 scalar's bytes can span ids — `😀` is `[80883, 222]` and `🌤️` is
    /// `[93293, 148676]` — and decoding each id on its own is *not* equivalent to
    /// decoding the stream: measured, per-id decoding of `a😀b` returns `"a��b"`
    /// against a whole-sequence `"a😀b"`. That is silent corruption of ordinary
    /// answer text, so the guard carries the detokenizer's state across calls and
    /// only takes text once it forms complete scalars. An id whose bytes do not
    /// complete one yet still charges a token and returns [`GuardOutcome::Hold`];
    /// its bytes stay in `decode_ids`, bounded by [`MAX_PENDING_DECODE_IDS`].
    ///
    /// `EndTurn` is sticky: once returned, every later push returns it too, so
    /// a caller that misses the first one cannot restart a self-played turn.
    pub fn push_id(&mut self, id: u32) -> GuardOutcome {
        if self.ended() {
            return GuardOutcome::EndTurn;
        }
        // Nothing past the allowance is decoded or retained, whatever a caller
        // offers. With any positive `max_tokens` the seal at the end of this
        // function has already ended the turn by the time this could be true, so
        // the stickiness check above answers first; the case this gate really owns
        // is `max_tokens == 0`, where no id is ever processed and that seal never
        // runs. `seal` rather than `stop`: the tail already in `pending` came from
        // ids *within* the cap and is still the caller's, so only the turn and the
        // parked bytes end here.
        if self.tokens >= self.max_tokens {
            self.seal(TurnEnd::TokenCap);
            return GuardOutcome::EndTurn;
        }
        // An id this vocabulary does not contain is not something to guess about.
        // This is the reachable fail-closed gate: `Tokenizer::decode` *drops*
        // unknown ids rather than failing, so without this an out-of-range id would
        // silently charge a token and contribute nothing (measured: `decode` of an
        // id past the vocabulary returns `Ok("")`).
        if self.tokenizer.id_to_token(id).is_none() {
            self.stop(TurnEnd::Refused);
            return GuardOutcome::EndTurn;
        }

        self.tokens += 1;

        // `tokenizers::step_decode_stream` is the same algorithm as
        // `tokenizers::DecodeStream`, but as a free function taking its state by
        // `&mut`. That is what keeps the state ownable: `DecodeStream<'tok, …>`
        // holds `&'tok Tokenizer`, which would make this struct self-referential
        // next to its `Arc<Tokenizer>` — and would have forced a lifetime onto the
        // public type. `skip_special_tokens = false`: a control marker's characters
        // are text the guard has to see.
        let piece = match tokenizers::step_decode_stream(
            &self.tokenizer,
            vec![id],
            false,
            &mut self.decode_ids,
            &mut self.decode_prefix,
            &mut self.decode_prefix_index,
        ) {
            Ok(Some(text)) => text,
            // Bytes buffered, no complete scalar yet.
            Ok(None) => {
                if self.decode_ids.len() > MAX_PENDING_DECODE_IDS {
                    self.stop(TurnEnd::Refused);
                    return GuardOutcome::EndTurn;
                }
                String::new()
            }
            Err(_) => {
                self.stop(TurnEnd::Refused);
                return GuardOutcome::EndTurn;
            }
        };

        if !piece.is_empty() {
            // Cumulative, never per call, so no legal token sequence can end a turn
            // because of how the caller grouped it.
            if self.raw.len().saturating_add(piece.len()) > MAX_TURN_CHARS {
                self.stop(TurnEnd::Refused);
                return GuardOutcome::EndTurn;
            }
            let at = self.raw.len();
            self.raw.push_str(&piece);
            if let Some(marker) = self.control_ids.get(&id).copied() {
                // Pin the span to the marker's own bytes at the end of what this
                // step appended, not to the whole step. They are normally the same,
                // but a scalar left incomplete by the previous id is completed by
                // this one, so the delta can carry a leading fragment. If the marker
                // is not there, record nothing: omitting a span costs recognition,
                // inventing one costs safety.
                let start = self.raw.len().saturating_sub(marker.len());
                if start >= at && self.raw[start..] == *marker {
                    // `raw` only grows at the end, so pushing in arrival order keeps
                    // the spans sorted and non-overlapping, as the parser asserts.
                    self.control_spans.push(start..self.raw.len());
                    // Clause one of `authority_spans`: a real control token.
                    self.authority_spans.push(start..self.raw.len());
                }
            } else {
                // Clause two: a marker wholly inside ONE ordinary id's decoded
                // bytes. Authority for the SCAN only — never `control_spans`, since
                // no control token produced these bytes and the parser must go on
                // treating them as prose. This is what keeps
                // `a_token_carrying_a_terminator_and_more_publishes_neither` passing
                // without resting on any vocabulary property.
                //
                // Scanned within `piece` alone, so a marker composed across ids
                // never qualifies — that is precisely the typed spelling. Two
                // markers cannot begin at the same offset (each is a distinct string
                // and matching is exact), so sorting by `start` keeps the sequence
                // strictly ordered, which `has_authority`'s binary search needs.
                let before = self.authority_spans.len();
                for marker in CONTROL_MARKERS {
                    let mut from = 0;
                    while let Some(i) = piece[from..].find(marker) {
                        let s = at + from + i;
                        self.authority_spans.push(s..s + marker.len());
                        from += i + marker.len();
                    }
                }
                self.authority_spans[before..].sort_by_key(|r| r.start);
            }
            self.pending.push_str(&piece);
        }

        let was_reasoning = self.state == State::InText(TextChannel::Reasoning);
        self.scan();
        if was_reasoning && self.state == State::InText(TextChannel::Reasoning) {
            self.reasoning_tokens = self.reasoning_tokens.saturating_add(1);
        }
        // The allowance is spent, so the turn is over on THIS id rather than on the
        // next one — a caller that stops at exactly `max_tokens` must not have to
        // sample a token it may not have just to be told its budget ran out.
        //
        // Ordering is load-bearing, twice over. After the scan, so a terminator that
        // IS the last permitted id keeps `Terminator`; and through `seal`, whose
        // first-reason-wins is what makes that hold — assigning `end` directly, or
        // sealing before the scan, relabels a turn the model finished as truncated.
        if self.tokens >= self.max_tokens {
            self.seal(TurnEnd::TokenCap);
        }
        if self.ended() {
            return GuardOutcome::EndTurn;
        }
        let mut out = std::mem::take(&mut self.ready);
        out.push_str(&self.release());
        if out.is_empty() {
            GuardOutcome::Hold
        } else {
            GuardOutcome::Emit(out)
        }
    }

    /// Consumes a batch of sampled token ids, **as repeated [`Self::push_id`]**.
    ///
    /// Implemented as a loop over the scalar path on purpose: batch behaviour
    /// cannot diverge from scalar behaviour because it *is* scalar behaviour. The
    /// version this replaces had a per-call buffer bound, which rejected a
    /// 9,280-token batch whose ids one at a time streamed 1,048,640 characters in
    /// full — a legal sequence turned illegal by grouping.
    ///
    /// Returns the **first terminal outcome** if one occurs, so the caller stops
    /// decoding at the same id it would have stopped at scalar; otherwise the last
    /// outcome. Content released before that point is not lost: it is put back at
    /// the front of the pending release so [`Self::flush`] returns it, which keeps
    /// *deltas-concatenated-plus-flush* byte-identical between the two paths. Only
    /// the delta boundaries differ, and they must, because a batch is one call.
    pub fn push_ids(&mut self, ids: &[u32]) -> GuardOutcome {
        // Stickiness has to be checked here as well as in `push_id`, because an
        // EMPTY batch never reaches the scalar path. The two-chunk cut sweep found
        // that: at cut n/n the tail is empty, and an ended guard answered `Hold`,
        // which tells the caller to keep decoding.
        if self.ended() {
            return GuardOutcome::EndTurn;
        }
        let mut emitted = String::new();
        for &id in ids {
            match self.push_id(id) {
                GuardOutcome::Emit(text) => emitted.push_str(&text),
                GuardOutcome::Hold => {}
                GuardOutcome::EndTurn => {
                    self.prepend_ready(emitted);
                    return GuardOutcome::EndTurn;
                }
            }
        }
        if emitted.is_empty() {
            GuardOutcome::Hold
        } else {
            GuardOutcome::Emit(emitted)
        }
    }

    /// Puts already-released content back in front of whatever the turn's final
    /// scan resolved, so `flush` hands it all back in stream order.
    fn prepend_ready(&mut self, mut earlier: String) {
        if earlier.is_empty() {
            return;
        }
        earlier.push_str(&self.ready);
        self.ready = earlier;
    }

    /// The turn's raw text and the byte spans of the control markers in it.
    ///
    /// Offsets are **byte offsets from the start of this turn's decoded text** —
    /// that is, into the `&str` returned here, whose first byte is the first byte
    /// the model produced for this turn. If a caller ever re-slices this text from
    /// a non-zero offset, it must rebase the spans by the same amount.
    ///
    /// A span appears only where a decoded id was resolved to a control literal in
    /// [`Self::new`]. Characters the model merely *typed* get none, which is the
    /// distinction the parser gates its terminators on.
    ///
    /// **Frozen once [`Self::flush`] has run.** Nothing a caller does afterwards can
    /// change it, which is the property the parser depends on: it authorises tool
    /// calls from this text, so it must not be reading a turn that is still moving.
    ///
    /// This is the two halves as data; [`Self::generated_turn`] is what to hand the
    /// parser.
    pub fn raw_turn(&self) -> (&str, &[Range<usize>]) {
        (&self.raw, &self.control_spans)
    }

    /// Whether this turn is over and WHY — see [`TurnEnd`].
    ///
    /// [`GuardOutcome::EndTurn`] answers only the first half, identically for a
    /// model that wrote `<|eot|>` and for a turn `max_tokens` cut in half, and
    /// `output_parser::ParsedTurn` carries no truncation flag either. This is the
    /// missing half, and it is a signal rather than a refusal on purpose: see
    /// [`TurnEnd`] for the two cases where refusing tool calls from an unterminated
    /// message discards calls the model fully specified.
    ///
    /// Stable after [`Self::flush`], like [`Self::raw_turn`].
    pub fn turn_end(&self) -> TurnEnd {
        self.end
    }

    /// True while the guard is currently reading body tokens of a `to=self`
    /// reasoning message.
    pub fn is_in_reasoning(&self) -> bool {
        self.state == State::InText(TextChannel::Reasoning)
    }

    /// Exact number of body tokens observed on the `to=self` reasoning channel
    /// during this turn (excluding header and control-marker tokens).
    pub fn reasoning_tokens(&self) -> u32 {
        self.reasoning_tokens
    }

    /// Whether the turn is over at all. The `bool` this field used to be.
    fn ended(&self) -> bool {
        self.end != TurnEnd::Open
    }

    /// Where `pending` begins inside `raw`, so a needle offset in `pending` can be
    /// turned into the absolute offset [`Self::has_authority`] needs.
    ///
    /// `pending` is always exactly a TAIL of `raw`: every decoded piece is pushed to
    /// both, `raw` only ever grows at the end, and `pending` only ever drains from
    /// the front (`resolve`, `split_hold_back`, and the explicit `drain(..)`s in
    /// `scan`). So the difference of the two lengths is that offset, and the
    /// `debug_assert` states the invariant the whole gating rests on.
    fn pending_start(&self) -> usize {
        debug_assert!(
            self.raw.ends_with(self.pending.as_str()),
            "pending must be a tail of raw for absolute offsets to mean anything"
        );
        self.raw.len() - self.pending.len()
    }

    /// Does the marker occupying `range` in `raw` exert structural authority — see
    /// [`Self::authority_spans`]?
    ///
    /// The same predicate `output_parser::GeneratedTurn::is_token_span` uses, over
    /// the guard's own superset, and fail-SAFE in the same way: a hit needs both
    /// `start` and `end` to match, so a miss can only cost recognition. What a lost
    /// recognition costs HERE is spelled out on [`Self::scan`] — every gated
    /// decision can only fail by not firing, and not firing leaves the guard in the
    /// channel it is already in, which is the suppressing direction on
    /// `Reasoning`/`ToolCall` and "the answer keeps flowing" on `Content`.
    #[cfg(not(feature = "test-hooks"))]
    fn has_authority(&self, range: Range<usize>) -> bool {
        self.has_authority_inner(range)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn has_authority(&self, range: Range<usize>) -> bool {
        self.has_authority_inner(range)
    }

    fn has_authority_inner(&self, range: Range<usize>) -> bool {
        self.authority_spans
            .binary_search_by_key(&range.start, |s| s.start)
            .is_ok_and(|i| self.authority_spans[i].end == range.end)
    }

    /// [`earliest`] over `pending`, except that a needle listed in `gated` counts
    /// only where its bytes have authority.
    ///
    /// For a gated needle every occurrence is walked and the first one WITH authority
    /// wins; marker-shaped prose is skipped rather than stopped at, exactly as
    /// `output_parser::GeneratedTurn::next_token_marker` skips it. A needle absent
    /// from `gated` behaves precisely like [`earliest`] — that is `ATEM_OPEN` and
    /// `ATEM_CLOSE`, which the template writes as ordinary characters, so no id can
    /// ever provenance them and gating them would drop every real tool call. The
    /// split is the same one `output_parser::CompiledField::earliest_close` already
    /// makes: control markers by provenance, ATEM by recipient.
    ///
    /// Longest needle still wins a positional tie, as in [`earliest`].
    fn earliest_with_authority<'n>(
        &self,
        needles: &[&'n str],
        gated: &[&str],
    ) -> Option<(usize, &'n str)> {
        let base = self.pending_start();
        needles
            .iter()
            .filter_map(|needle| {
                if !gated.contains(needle) {
                    return self.pending.find(*needle).map(|i| (i, *needle));
                }
                let mut from = 0;
                while let Some(i) = self.pending.get(from..)?.find(*needle) {
                    let at = from + i;
                    if self.has_authority(base + at..base + at + needle.len()) {
                        return Some((at, *needle));
                    }
                    // Every marker's first byte is ASCII, so this is a char
                    // boundary and cannot skip a later genuine occurrence.
                    from = at + 1;
                }
                None
            })
            .min_by_key(|(i, n)| (*i, std::cmp::Reverse(n.len())))
    }

    /// The turn as the parser takes it: the decoded text plus the provenance of its
    /// control markers, ready for `output_parser::ResponseTemplate::parse`.
    ///
    /// Sugar for
    /// [`GeneratedTurn::from_guard`](super::output_parser::GeneratedTurn::from_guard),
    /// which is where the boundary lives: the parser's raw-span constructor is
    /// module-PRIVATE, so the only way anything outside `output_parser` — this guard
    /// included — can build one is by handing over a guard.
    ///
    /// That is stronger than what round 5 shipped. A `pub(super)` raw-span
    /// constructor was reachable from every sibling in `models::muse_glimmer`,
    /// including M1's future `model.rs`, and a non-test sibling holding no guard and
    /// no tokenizer really did parse typed text into `rm { path: "/" }`. Requiring
    /// the guard means forging provenance requires forging a guard, and these spans
    /// come from ids resolved through the checkpoint's own tokenizer in
    /// [`Self::new`] — the one place where `<|eot|>` from token 200008 and `<|eot|>`
    /// typed as seven characters are still distinguishable.
    ///
    /// Read it after [`Self::flush`], when the turn is frozen.
    pub fn generated_turn(&self) -> super::output_parser::GeneratedTurn<'_> {
        super::output_parser::GeneratedTurn::from_guard(self)
    }

    /// Drains everything releasable at end of turn: resolved content, plus the
    /// held tail when the stream stopped inside a content message.
    ///
    /// A trailing partial CONTROL marker is stripped, so a turn cut off mid-`<|eo`
    /// publishes nothing of it. That also drops a trailing `<` from an answer
    /// truncated at exactly that character — the fragment could be the start of
    /// `<|start|>`, and there is no further token to say it is not.
    ///
    /// Only the control half of `MARKER_LITERALS`, because only that half is
    /// ambiguous here. On the content channel an `<atem:` fragment is prose whether
    /// it completes or not — the recipient decides, and this recipient is `user` —
    /// so stripping it swallowed up to 22 characters of an answer that
    /// `output_parser` reports in full. Same policy as the scan: ATEM markup is a
    /// marker on the tool channel and text everywhere else.
    ///
    /// **A turn that ends mid-scalar drops the incomplete bytes.** They are in
    /// `decode_ids` and were never added to `raw` or `pending`, so there is nothing
    /// here to release: there is no correct text for half a scalar, emitting `U+FFFD`
    /// would be fabricating output, and retaining the bytes in the parser's input
    /// would put invalid text there. At most one incomplete scalar is lost, and only
    /// when generation was cut off inside it.
    ///
    /// **`flush` is TERMINAL.** It seals the guard, so every later push returns
    /// [`GuardOutcome::EndTurn`] and cannot change what [`Self::raw_turn`] reports.
    /// Draining the buffers without sealing left the parked detokenizer bytes live,
    /// and the dropped scalar was not dropped at all — measured against the
    /// checkpoint, `flush` after the first id of `😀` returned `"done "`, and then
    /// its second id RESURRECTED the scalar: a second `flush` returned `"😀"` and
    /// `raw_turn` became `" to=user<|message|>done 😀"`. `raw_turn` is what the
    /// parser reads to decide whether a tool call was authorised, so a late token
    /// rewriting a finalised turn can change what runs. Stickiness at the end of a
    /// turn is the same property `push_ids(&[])` already had at the start of one.
    ///
    /// Calling it twice is safe and returns `""` the second time; [`Self::raw_turn`]
    /// stays readable for as long as the guard lives, which is what the caller
    /// needs after the turn ends.
    pub fn flush(&mut self) -> String {
        let mut out = std::mem::take(&mut self.ready);
        let tail = std::mem::take(&mut self.pending);
        if self.state == State::InText(TextChannel::Content) {
            out.push_str(strip_partial_marker(&tail, CONTROL_MARKERS));
        }
        // `seal` keeps whatever reason a terminal path already recorded, so this
        // only labels a turn the CALLER stopped feeding.
        self.seal(TurnEnd::Caller);
        out
    }

    /// Walks `pending` as far as the markers in it allow, moving resolved
    /// content into `ready` and dropping everything else.
    ///
    /// A CONTROL marker counts here only where [`Self::has_authority`] says a control
    /// token put those bytes there (or one id's own text did) — see
    /// [`Self::authority_spans`] and [`Self::earliest_with_authority`]. The
    /// `<atem:*>` literals stay text-matched and recipient-decided.
    ///
    /// **Every gated decision can only fail by NOT firing**, and that is what makes
    /// the gating safe to add to a streaming boundary. Not firing leaves the state
    /// machine in the channel it is already in: on `Reasoning` and `ToolCall` the
    /// bytes stay suppressed, which is strictly safer than before; on `Content` an
    /// answer keeps flowing, i.e. prose survives. The one way a REAL terminator could
    /// be missed is a single id whose text is a marker plus more, and clause (b) of
    /// [`Self::authority_spans`] covers it locally.
    fn scan(&mut self) {
        loop {
            match self.state {
                State::AwaitingHeader => {
                    // The header ends at `<|message|>`; a terminator before
                    // that means the message never opened.
                    let end = earliest(&self.pending, &[MSG, EOT, EOS]);
                    // While the header is still growing its own closing marker
                    // is arriving one character at a time, and ` to=user<|m` must
                    // not be read as a recipient with a `<` in it. Strip the
                    // trailing partial marker for the early check only; once the
                    // marker has landed the region is exact and nothing is
                    // stripped, so the strict shape check still sees the truth.
                    // The WHOLE inventory here, unlike `flush`: a header is not a
                    // channel, so no marker shape in it is ever prose.
                    let region = match end {
                        Some((i, _)) => &self.pending[..i],
                        None => strip_partial_marker(&self.pending, MARKER_LITERALS),
                    };
                    // Measured on the region, before classification and before
                    // any drain, so the limit means the same thing however the
                    // caller chunks. Checking it only in the no-marker case let a
                    // 200-character recipient batched with its own `<|message|>`
                    // straight through, while the identical character-split input
                    // ended the turn. The allowance is derived from the caller's
                    // longest recipient, so a legal long tool name is not rejected.
                    if region.chars().count() > self.header_allowance {
                        self.stop(TurnEnd::Refused);
                        return;
                    }
                    // Every header after the first must carry the anchor. The
                    // first one need not: its `<|start|>assistant` was in the
                    // prompt, not in the stream.
                    let anchor_required = self.messages > 0;
                    // …and where it IS required, the anchor's `<|start|>` must be a
                    // real control token, which is the guard's mirror of
                    // `output_parser::next_anchor`. Without this, a real `<|eom|>`
                    // followed by a TYPED `<|start|>assistant to=user` and one real
                    // `<|message|>` forged a content header: measured, the guard
                    // streamed a chain of thought's tail as the answer while the
                    // parser attributed it to NO channel at all. `classify_header`
                    // cannot see this — it takes only the region text — so the gate
                    // has to sit here.
                    //
                    // Fail closed rather than treat the bytes as prose: the real
                    // `<|eom|>` has already been drained and the message it closed
                    // cannot be reopened, so there is nothing to continue. The parser
                    // agrees about the outcome — it attributes nothing past that
                    // `<|eom|>` either, because no provenanced anchor follows.
                    //
                    // NOT applied at a turn's first header, and that is the same
                    // mirror: the prompt supplied that `<|start|>assistant`, so
                    // `output_parser` requires no anchor at byte 0 either
                    // (`AT_START_PREFIXES`).
                    let anchor_at = self.pending_start();
                    if anchor_required
                        && self.pending.starts_with(START)
                        && !self.has_authority(anchor_at..anchor_at + START.len())
                    {
                        self.stop(TurnEnd::Refused);
                        return;
                    }
                    let verdict = classify_header(region, anchor_required);
                    if verdict == HeaderVerdict::Invalid {
                        self.stop(TurnEnd::Refused);
                        return;
                    }
                    let Some((i, marker)) = end else {
                        return; // need more input
                    };
                    // A terminator instead of `<|message|>` means the message
                    // never opened; and now that the header is finished,
                    // `Incomplete` means it never was one.
                    let HeaderVerdict::Routed(channel) = verdict else {
                        self.stop(TurnEnd::Refused);
                        return;
                    };
                    // The needle set here is `[MSG, EOT, EOS]`, so a marker that is
                    // not `<|message|>` is a turn terminator arriving where the
                    // header's own closer belonged: the model ended the turn without
                    // ever opening this message.
                    if marker != MSG {
                        self.stop(TurnEnd::Terminator);
                        return;
                    }
                    // A TOOL header's `<|message|>` must be a real control token —
                    // the exact rule `output_parser::tool_header_at` applies, and for
                    // the same reason: that marker is what turns a header into
                    // something that can ACT. Text headers stay ungated, which is
                    // also the parser's standing ruling (`header_at`): a text channel
                    // cannot become an action however it was opened, and gating it
                    // would kill the answer after a header the model typed rather
                    // than emitted. Actions are gated end to end; text is not.
                    if channel == Channel::ToolCall {
                        let base = self.pending_start();
                        if !self.has_authority(base + i..base + i + MSG.len()) {
                            self.stop(TurnEnd::Refused);
                            return;
                        }
                    }
                    self.pending.drain(..i + MSG.len());
                    self.messages += 1;
                    if self.messages > self.max_messages {
                        self.stop(TurnEnd::Refused);
                        return;
                    }
                    self.state = match channel {
                        Channel::Content => State::InText(TextChannel::Content),
                        Channel::Reasoning => State::InText(TextChannel::Reasoning),
                        Channel::ToolCall => {
                            State::InToolCall(ToolXmlState::BeforeXml { saw_non_ws: false })
                        }
                    };
                }
                State::InText(text_channel) => {
                    let emit = text_channel == TextChannel::Content;
                    // `<atem:` opens a CALL only where `chat_template.jinja` renders
                    // one: a message addressed to a TOOL. In `to=user`, `to=commentary`,
                    // or `to=self`, the same characters are prose — so they are not a
                    // marker here at all, and the text keeps flowing on whatever
                    // channel it was written in.
                    let needles: &[&str] = &[EOM, EOT, EOS, START, MSG];
                    let Some((i, marker)) = self.earliest_with_authority(needles, CONTROL_MARKERS)
                    else {
                        return; // need more input
                    };
                    self.resolve(i, emit);
                    match marker {
                        EOT | EOS => {
                            self.stop(TurnEnd::Terminator);
                            return;
                        }
                        EOM => {
                            self.pending.drain(..EOM.len());
                            self.state = State::AwaitingHeader;
                        }
                        // A new message with no `<|eom|>` in front of it. Left
                        // in `pending` on purpose: `AwaitingHeader` has to see
                        // the `<|start|>` to validate the header shape.
                        START => {
                            self.state = State::AwaitingHeader;
                        }
                        // A bare marker inside a body: dropped, not emitted and
                        // not trusted as a header.
                        MSG => {
                            self.pending.drain(..MSG.len());
                        }
                        _ => {
                            self.stop(TurnEnd::Refused);
                            return;
                        }
                    }
                }
                State::InToolCall(ToolXmlState::BeforeXml { mut saw_non_ws }) => {
                    let needles: &[&str] = &[EOM, EOT, EOS, START, MSG, ATEM_OPEN, ATEM_CLOSE];
                    let Some((i, marker)) = self.earliest_with_authority(needles, CONTROL_MARKERS)
                    else {
                        return; // need more input
                    };
                    if !saw_non_ws && self.pending[..i].chars().any(|c| !c.is_whitespace()) {
                        saw_non_ws = true;
                    }
                    self.resolve(i, false);
                    match marker {
                        EOT | EOS => {
                            self.stop(TurnEnd::Terminator);
                            return;
                        }
                        EOM => {
                            self.pending.drain(..EOM.len());
                            self.state = State::AwaitingHeader;
                        }
                        START => {
                            self.state = State::AwaitingHeader;
                        }
                        MSG => {
                            self.pending.drain(..MSG.len());
                            self.state = State::InToolCall(ToolXmlState::BeforeXml {
                                saw_non_ws: true,
                            });
                        }
                        // A closing `</atem:` before any opener, or an opener after
                        // non-whitespace junk: fail closed in `Malformed` without
                        // draining `pending` so any control marker behind it is
                        // handled on the next iteration.
                        ATEM_CLOSE => {
                            self.state = State::InToolCall(ToolXmlState::Malformed);
                        }
                        ATEM_OPEN if saw_non_ws => {
                            self.state = State::InToolCall(ToolXmlState::Malformed);
                        }
                        ATEM_OPEN => {
                            let calls = match_exact_tag(&self.pending, ATEM_CALLS_OPEN);
                            let invoke = match_open_tag(&self.pending, ATEM_INVOKE_OPEN_PREFIX);
                            match (calls, invoke) {
                                (TagMatch::Matched(n), _) => {
                                    self.pending.drain(..n);
                                    self.state = State::InToolCall(ToolXmlState::InCalls);
                                }
                                (_, TagMatch::Matched(n)) => {
                                    self.pending.drain(..n);
                                    self.state = State::InToolCall(ToolXmlState::InInvokeOpenTag {
                                        wrapped: false,
                                        in_quote: false,
                                    });
                                }
                                (TagMatch::Incomplete, _) | (_, TagMatch::Incomplete) => {
                                    // Keep `saw_non_ws` updated and wait for the rest of
                                    // the tag (length <= 21 <= HOLD_BACK_CHARS).
                                    self.state =
                                        State::InToolCall(ToolXmlState::BeforeXml { saw_non_ws });
                                    return;
                                }
                                (TagMatch::NoMatch, TagMatch::NoMatch) => {
                                    self.state = State::InToolCall(ToolXmlState::Malformed);
                                }
                            }
                        }
                        _ => {
                            self.stop(TurnEnd::Refused);
                            return;
                        }
                    }
                }
                State::InToolCall(
                    xml_state @ (ToolXmlState::InCalls
                    | ToolXmlState::InInvoke { .. }
                    | ToolXmlState::AfterBareInvoke
                    | ToolXmlState::AfterCallsClose),
                ) => {
                    let ws_len =
                        self.pending.len() - self.pending.trim_start_matches(char::is_whitespace).len();
                    if ws_len > 0 {
                        self.pending.drain(..ws_len);
                    }
                    if self.pending.is_empty() {
                        return;
                    }
                    let base = self.pending_start();
                    let mut matched_control = None;
                    for &marker in &[EOT, EOS, EOM, START] {
                        if self.pending.starts_with(marker)
                            && self.has_authority(base..base + marker.len())
                        {
                            matched_control = Some(marker);
                            break;
                        }
                    }
                    if let Some(marker) = matched_control {
                        match marker {
                            EOT | EOS => {
                                self.stop(TurnEnd::Terminator);
                                return;
                            }
                            EOM => {
                                if matches!(
                                    xml_state,
                                    ToolXmlState::AfterBareInvoke | ToolXmlState::AfterCallsClose
                                ) {
                                    self.pending.drain(..EOM.len());
                                    self.state = State::AwaitingHeader;
                                    continue;
                                }
                                // `<|eom|>` arrived while `<atem:function_calls>` or
                                // `<atem:invoke>` was still open: fail closed.
                                self.stop(TurnEnd::Refused);
                                return;
                            }
                            // `<|start|>` without a preceding `<|eom|>` inside/after an
                            // ATEM tool body is never valid protocol: fail closed.
                            START => {
                                self.stop(TurnEnd::Refused);
                                return;
                            }
                            _ => {
                                self.stop(TurnEnd::Refused);
                                return;
                            }
                        }
                    }
                    match xml_state {
                        ToolXmlState::InCalls => {
                            let invoke = match_open_tag(&self.pending, ATEM_INVOKE_OPEN_PREFIX);
                            let close = match_exact_tag(&self.pending, ATEM_CALLS_CLOSE);
                            match (invoke, close) {
                                (TagMatch::Matched(n), _) => {
                                    self.pending.drain(..n);
                                    self.state = State::InToolCall(ToolXmlState::InInvokeOpenTag {
                                        wrapped: true,
                                        in_quote: false,
                                    });
                                }
                                (_, TagMatch::Matched(n)) => {
                                    self.pending.drain(..n);
                                    self.state = State::InToolCall(ToolXmlState::AfterCallsClose);
                                }
                                (TagMatch::Incomplete, _) | (_, TagMatch::Incomplete) => return,
                                (TagMatch::NoMatch, TagMatch::NoMatch) => {
                                    self.state = State::InToolCall(ToolXmlState::Malformed);
                                }
                            }
                        }
                        ToolXmlState::InInvoke { wrapped } => {
                            let param = match_open_tag(&self.pending, ATEM_PARAM_OPEN_PREFIX);
                            let close = match_exact_tag(&self.pending, ATEM_INVOKE_CLOSE);
                            match (param, close) {
                                (TagMatch::Matched(n), _) => {
                                    self.pending.drain(..n);
                                    self.state = State::InToolCall(ToolXmlState::InParamOpenTag {
                                        wrapped,
                                        in_quote: false,
                                    });
                                }
                                (_, TagMatch::Matched(n)) => {
                                    self.pending.drain(..n);
                                    self.state = State::InToolCall(if wrapped {
                                        ToolXmlState::InCalls
                                    } else {
                                        ToolXmlState::AfterBareInvoke
                                    });
                                }
                                (TagMatch::Incomplete, _) | (_, TagMatch::Incomplete) => return,
                                (TagMatch::NoMatch, TagMatch::NoMatch) => {
                                    self.state = State::InToolCall(ToolXmlState::Malformed);
                                }
                            }
                        }
                        ToolXmlState::AfterBareInvoke => {
                            match match_open_tag(&self.pending, ATEM_INVOKE_OPEN_PREFIX) {
                                TagMatch::Matched(n) => {
                                    self.pending.drain(..n);
                                    self.state = State::InToolCall(ToolXmlState::InInvokeOpenTag {
                                        wrapped: false,
                                        in_quote: false,
                                    });
                                }
                                TagMatch::Incomplete => return,
                                TagMatch::NoMatch => {
                                    self.state = State::InToolCall(ToolXmlState::Malformed);
                                }
                            }
                        }
                        ToolXmlState::AfterCallsClose => {
                            // Only whitespace + provenanced terminator / `<|eom|>` is
                            // legal after `</atem:function_calls>`.
                            self.state = State::InToolCall(ToolXmlState::Malformed);
                        }
                        _ => unreachable!(),
                    }
                }
                State::InToolCall(
                    open_state @ (ToolXmlState::InInvokeOpenTag { wrapped, in_quote }
                    | ToolXmlState::InParamOpenTag { wrapped, in_quote }),
                ) => {
                    let is_invoke = matches!(open_state, ToolXmlState::InInvokeOpenTag { .. });
                    let stop_marker = self.earliest_with_authority(
                        &[EOT, EOS, EOM, START, MSG, ATEM_OPEN, ATEM_CLOSE],
                        CONTROL_MARKERS,
                    );
                    let limit = match stop_marker {
                        Some((i, _)) => i,
                        None => strip_partial_marker(&self.pending, MARKER_LITERALS).len(),
                    };
                    // `"` (0x22) and `>` (0x3E) are ASCII, so their byte positions
                    // and `pos + 1` are always valid UTF-8 char boundaries.
                    let next_delim = self.pending[..limit]
                        .as_bytes()
                        .iter()
                        .position(|&b| b == b'"' || (!in_quote && b == b'>'));
                    if let Some(pos) = next_delim {
                        let b = self.pending.as_bytes()[pos];
                        self.pending.drain(..pos + 1);
                        if b == b'"' {
                            let next_quote = !in_quote;
                            self.state = State::InToolCall(if is_invoke {
                                ToolXmlState::InInvokeOpenTag {
                                    wrapped,
                                    in_quote: next_quote,
                                }
                            } else {
                                ToolXmlState::InParamOpenTag {
                                    wrapped,
                                    in_quote: next_quote,
                                }
                            });
                        } else {
                            self.state = State::InToolCall(if is_invoke {
                                ToolXmlState::InInvoke { wrapped }
                            } else {
                                ToolXmlState::InParamValue { wrapped }
                            });
                        }
                        continue;
                    }
                    if limit > 0 {
                        self.pending.drain(..limit);
                        if stop_marker.is_some() {
                            continue;
                        }
                        return;
                    }
                    match stop_marker {
                        Some((_, EOT | EOS)) => {
                            self.stop(TurnEnd::Terminator);
                            return;
                        }
                        Some((_, EOM | START)) => {
                            self.stop(TurnEnd::Refused);
                            return;
                        }
                        Some((_, MSG | ATEM_OPEN | ATEM_CLOSE)) => {
                            self.state = State::InToolCall(ToolXmlState::Malformed);
                        }
                        Some(_) => {
                            self.stop(TurnEnd::Refused);
                            return;
                        }
                        None => return,
                    }
                }
                State::InToolCall(ToolXmlState::InParamValue { wrapped }) => {
                    let Some((i, marker)) = self.earliest_with_authority(
                        &[
                            EOT,
                            EOS,
                            EOM,
                            START,
                            ATEM_PARAM_CLOSE,
                            ATEM_INVOKE_CLOSE,
                            ATEM_CALLS_CLOSE,
                        ],
                        CONTROL_MARKERS,
                    ) else {
                        return; // need more input
                    };
                    self.resolve(i, false);
                    match marker {
                        EOT | EOS => {
                            self.stop(TurnEnd::Terminator);
                            return;
                        }
                        EOM | START => {
                            // Unclosed `<atem:parameter>` when message ended: fail closed.
                            self.stop(TurnEnd::Refused);
                            return;
                        }
                        ATEM_PARAM_CLOSE => {
                            self.pending.drain(..ATEM_PARAM_CLOSE.len());
                            self.state = State::InToolCall(ToolXmlState::InInvoke { wrapped });
                        }
                        ATEM_INVOKE_CLOSE | ATEM_CALLS_CLOSE => {
                            // Outer close tag arrived before `</atem:parameter>`.
                            self.state = State::InToolCall(ToolXmlState::Malformed);
                        }
                        _ => {
                            self.stop(TurnEnd::Refused);
                            return;
                        }
                    }
                }
                // A malformed TOOL body is fail-closed at every marker that could
                // end it: `<|eot|>`/`<|end_of_text|>` end the turn as `Terminator`,
                // while `<|eom|>` and `<|start|>` refuse so an unclosed or corrupt
                // payload can never reopen as content.
                State::InToolCall(ToolXmlState::Malformed) => {
                    if let Some((i, marker)) =
                        self.earliest_with_authority(&[EOM, EOT, EOS, START], CONTROL_MARKERS)
                    {
                        self.resolve(i, false);
                        self.stop(match marker {
                            EOT | EOS => TurnEnd::Terminator,
                            _ => TurnEnd::Refused,
                        });
                    }
                    return;
                }
            }
        }
    }

    /// Ends the turn from inside the scan, discarding the unresolved buffer.
    ///
    /// The discard is the point. `pending` at that moment starts with whatever
    /// stopped the turn — a terminator, a forged header, an unterminated tool
    /// body — and everything from there on is by definition not content. Leaving
    /// it in place let a single chunk carrying `answer<|eot|>POST` publish the
    /// marker and the text behind it through [`Self::flush`], because a complete
    /// marker mid-buffer is not a *partial* marker and
    /// [`strip_partial_marker`] left it alone. Content resolved **before** the
    /// stop is already in `ready` and is still handed back.
    fn stop(&mut self, why: TurnEnd) {
        self.seal(why);
        self.pending.clear();
    }

    /// Ends the turn for good, and throws away the parked detokenizer bytes with
    /// it. **Every** terminal path goes through here — a scan that stops the turn,
    /// the token cap, and [`Self::flush`] — so there is one place where "this turn
    /// is over" is defined and one place that can forget to clear something.
    ///
    /// Clearing the three detokenizer fields is what makes the dropped scalar
    /// actually dropped. While they survived a `flush`, a later id completed the
    /// parked bytes and rewrote `raw` after the turn had been finalised; `ended`
    /// alone did not prevent it because `flush` never set `ended`.
    ///
    /// `why` is what [`Self::turn_end`] reports. Being the single funnel is what
    /// makes the reason trustworthy: there is no terminal path that can end a turn
    /// without naming one.
    fn seal(&mut self, why: TurnEnd) {
        // FIRST reason wins. Every terminal path already funnels through here, and
        // `flush` funnels through it again afterwards, so overwriting would relabel
        // a refusal or a terminator as `Caller` on the way out.
        if self.end == TurnEnd::Open {
            self.end = why;
        }
        self.decode_ids.clear();
        self.decode_prefix.clear();
        self.decode_prefix_index = 0;
    }

    /// Moves `pending[..upto]` out, into `ready` when it is content.
    fn resolve(&mut self, upto: usize, emit: bool) {
        let seg: String = self.pending.drain(..upto).collect();
        if emit {
            self.ready.push_str(&seg);
        }
    }

    /// Takes everything but the held tail out of `pending`, returning it only
    /// when it is content.
    fn release(&mut self) -> String {
        match self.state {
            // Never released and never dropped: the whole header is needed.
            State::AwaitingHeader => String::new(),
            State::InText(TextChannel::Content) => self.split_hold_back(),
            // Reasoning is never emitted.
            State::InText(TextChannel::Reasoning) => {
                self.split_hold_back();
                String::new()
            }
            // Tool calls are never emitted; before `<atem:` appears, preserve
            // whether any discarded prefix contained non-whitespace prose.
            State::InToolCall(ToolXmlState::BeforeXml { mut saw_non_ws }) => {
                let dropped = self.split_hold_back();
                if !saw_non_ws && dropped.chars().any(|c| !c.is_whitespace()) {
                    saw_non_ws = true;
                }
                self.state = State::InToolCall(ToolXmlState::BeforeXml { saw_non_ws });
                String::new()
            }
            State::InToolCall(_) => {
                self.split_hold_back();
                String::new()
            }
        }
    }

    /// Splits `pending` on a **character** boundary, keeping the last
    /// [`HOLD_BACK_CHARS`] characters and returning the rest. Byte arithmetic
    /// here would cut a multi-byte scalar in half.
    fn split_hold_back(&mut self) -> String {
        let n = self.pending.chars().count();
        if n <= HOLD_BACK_CHARS {
            return String::new();
        }
        let cut = self
            .pending
            .char_indices()
            .nth(n - HOLD_BACK_CHARS)
            .map_or(self.pending.len(), |(i, _)| i);
        self.pending.drain(..cut).collect()
    }
}

/// Match an exact ATEM literal tag (such as `<atem:function_calls>` or
/// `</atem:invoke>`) at byte 0 of `s`.
fn match_exact_tag(s: &str, literal: &str) -> TagMatch {
    if s.starts_with(literal) {
        TagMatch::Matched(literal.len())
    } else if literal.starts_with(s) {
        TagMatch::Incomplete
    } else {
        TagMatch::NoMatch
    }
}

/// Match an opening ATEM tag that carries attributes (such as `<atem:invoke ` or
/// `<atem:parameter `) at byte 0 of `s`: requires `prefix` followed by at least
/// one whitespace character so `<atem:invokex>` or bare `<atem:invoke>` does not
/// match.
fn match_open_tag(s: &str, prefix: &str) -> TagMatch {
    if let Some(rest) = s.strip_prefix(prefix) {
        match rest.chars().next() {
            None => TagMatch::Incomplete,
            Some(ch) if ch.is_whitespace() => TagMatch::Matched(prefix.len() + ch.len_utf8()),
            Some(_) => TagMatch::NoMatch,
        }
    } else if prefix.starts_with(s) {
        TagMatch::Incomplete
    } else {
        TagMatch::NoMatch
    }
}

/// Earliest occurrence of any needle, longest needle winning a tie.
fn earliest<'a>(hay: &str, needles: &[&'a str]) -> Option<(usize, &'a str)> {
    needles
        .iter()
        .filter_map(|n| hay.find(*n).map(|i| (i, *n)))
        .min_by_key(|(i, n)| (*i, std::cmp::Reverse(n.len())))
}

/// Validates a header region against the protocol's literal prefixes, **byte for
/// byte**: [`BARE_HEADER_PREFIX`] for a turn's first header,
/// [`ANCHORED_HEADER_PREFIX`] for every later one, then a recipient that is one
/// token — non-empty, no whitespace, no `<`.
///
/// No trimming, no "skip whitespace", no searching. Every relaxation of that has
/// turned out to be an exploit:
///
///   * checking only the role after the *first* `<|start|>` accepted
///     `<|start|>assistant<|start|>user to=user`;
///   * reading the recipient as the header's suffix accepted ` to=user to=self`;
///   * `trim_start()` before and after the anchor accepted
///     `<|start|>assistantto=user` (no space), two spaces, a tab, a newline, and a
///     bare `to=user` with no leading space — each of which published its payload
///     at *every* two-chunk cut of the stream.
///
/// `Incomplete` is returned only for a string that is still a byte-prefix of an
/// allowed prefix, or an allowed prefix whose recipient has not started yet, so a
/// forged header dies on its first impossible character rather than buying buffer
/// space one character at a time.
///
/// `anchor_required` is false only for a turn's first header, whose
/// `<|start|>assistant` came from the prompt rather than the stream. Every later
/// header must carry it: an unanchored ` to=user<|message|>` mid-turn is how a
/// tool body that ended at `<|eom|>` reopened itself as the answer.
fn classify_header(header: &str, anchor_required: bool) -> HeaderVerdict {
    let prefixes: &[&str] = if anchor_required {
        &[ANCHORED_HEADER_PREFIX]
    } else {
        // A turn's first header normally arrives bare, but a caller replaying a
        // whole turn may include the anchor the prompt supplied; both are exact.
        &[BARE_HEADER_PREFIX, ANCHORED_HEADER_PREFIX]
    };
    for prefix in prefixes {
        if let Some(recipient) = header.strip_prefix(*prefix) {
            if recipient.is_empty() {
                return HeaderVerdict::Incomplete;
            }
            if !is_recipient(recipient) {
                return HeaderVerdict::Invalid;
            }
            return HeaderVerdict::Routed(channel_for(recipient));
        }
    }
    // Not long enough to decide yet — but only if it is a byte-prefix of one.
    if prefixes.iter().any(|prefix| prefix.starts_with(header)) {
        return HeaderVerdict::Incomplete;
    }
    HeaderVerdict::Invalid
}

/// A recipient is exactly one token: whitespace would leave room for a second
/// `to=`, and a `<` would mean a marker is hiding in the header.
fn is_recipient(candidate: &str) -> bool {
    !candidate.is_empty() && !candidate.contains(|c: char| c.is_whitespace() || c == '<')
}

/// Routes one validated recipient. `user` and `commentary` are user-visible
/// content, `self` is reasoning, and anything else is a tool name (never emitted).
fn channel_for(recipient: &str) -> Channel {
    match recipient {
        CONTENT_RECIPIENT | COMMENTARY_RECIPIENT => Channel::Content,
        REASONING_RECIPIENT => Channel::Reasoning,
        _ => Channel::ToolCall,
    }
}

/// `s` without a trailing run of characters that could be the start of one of
/// `literals`. Longest candidate suffix wins, so `a<|eo` yields `a`.
///
/// The set is a parameter because the two callers are asking different questions.
/// The header region is checked against the whole of [`MARKER_LITERALS`] — inside a
/// header any marker shape at all is reason to wait rather than read a recipient
/// with a `<` in it. [`StreamGuard::flush`] passes [`CONTROL_MARKERS`], because on
/// the content channel an ATEM fragment is prose and stripping it swallowed part of
/// an answer.
fn strip_partial_marker<'a>(s: &'a str, literals: &[&str]) -> &'a str {
    let n = s.chars().count();
    let longest = literals
        .iter()
        .map(|m| m.chars().count())
        .max()
        .unwrap_or(0);
    for k in (1..=n.min(longest)).rev() {
        let cut = s.char_indices().nth(n - k).map_or(0, |(i, _)| i);
        if literals.iter().any(|m| m.starts_with(&s[cut..])) {
            return &s[..cut];
        }
    }
    s
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub mod test_hooks {
    pub use super::channel_vis::Channel;

    pub const HOLD_BACK_CHARS: usize = super::HOLD_BACK_CHARS;
    pub const MARKER_LITERALS: &[&str] = super::MARKER_LITERALS;
    pub const BUILTIN_RECIPIENT_CHARS: usize = super::BUILTIN_RECIPIENT_CHARS;
    pub const ABSOLUTE_MAX_HEADER_CHARS: usize = super::ABSOLUTE_MAX_HEADER_CHARS;
    pub const MAX_TURN_CHARS: usize = super::MAX_TURN_CHARS;
    pub const MAX_PENDING_DECODE_IDS: usize = super::MAX_PENDING_DECODE_IDS;
    pub const CONTROL_MARKERS: &[&str] = super::CONTROL_MARKERS;
    pub const MSG: &str = super::MSG;
    pub const START: &str = super::START;
    pub const EOM: &str = super::EOM;
    pub const EOT: &str = super::EOT;
    pub const EOS: &str = super::EOS;
    pub const ATEM_OPEN: &str = super::ATEM_OPEN;
    pub const ATEM_CLOSE: &str = super::ATEM_CLOSE;
    pub const COMMENTARY_RECIPIENT: &str = super::COMMENTARY_RECIPIENT;
    pub const BARE_HEADER_PREFIX: &str = super::BARE_HEADER_PREFIX;
    pub const ANCHORED_HEADER_PREFIX: &str = super::ANCHORED_HEADER_PREFIX;

    pub fn channel_for(recipient: &str) -> Channel {
        super::channel_for(recipient)
    }
}
