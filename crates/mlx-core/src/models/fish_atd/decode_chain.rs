//! Streaming post-processing decode chain for Realtime1-Mini-ATD (`fish_atd`).
//!
//! Exact 1:1 pure-Rust port of `decode_chain.py`:
//! 1. [`TwoChunkAggregator`]: two-chunk event probability summation with cooldown
//!    window and voice re-arming for `<|user_turn_end_eager|>`.
//! 2. [`TurnStateMachine`]: turn-state grammar enforcement with confirmation
//!    window and silence timeout.
//! 3. [`SessionResetPolicy`]: soft quiet-boundary reset and hard context-length reset.

use std::cmp::Ordering;
use std::collections::HashSet;

use napi::bindgen_prelude::{Error, Result};

pub const BG_SILENT: &str = "<|background_user_silent|>";
pub const BG_SPEAK: &str = "<|background_user_speak|>";
pub const BG_THIRD_PARTY: &str = "<|background_third_party|>";
pub const EV_TAKEN: &str = "<|user_turn_taken|>";
pub const EV_BACKCHANNEL: &str = "<|user_backchannel|>";
pub const EV_EAGER: &str = "<|user_turn_end_eager|>";
pub const EV_RESUMED: &str = "<|user_turn_resumed|>";
pub const EV_TURN_END: &str = "<|user_turn_end|>";

pub const STATE_PLAYING: &str = "<|asst_playing|>";
pub const STATE_IDLE: &str = "<|asst_idle|>";

pub const TURN_TOKEN_ORDER: [&str; 8] = [
    BG_SILENT,
    BG_SPEAK,
    BG_THIRD_PARTY,
    EV_TAKEN,
    EV_BACKCHANNEL,
    EV_EAGER,
    EV_RESUMED,
    EV_TURN_END,
];

pub const BACKGROUND_TOKENS: [&str; 3] = [BG_SILENT, BG_SPEAK, BG_THIRD_PARTY];

pub const EVENT_TOKENS: [&str; 5] = [EV_TAKEN, EV_BACKCHANNEL, EV_EAGER, EV_RESUMED, EV_TURN_END];

pub const VOICE_TOKENS: [&str; 4] = [BG_SPEAK, EV_TAKEN, EV_RESUMED, EV_BACKCHANNEL];

pub const DEFAULT_VOICE_REARM: [&str; 1] = [EV_EAGER];

pub const CLASS_BACKGROUND: [(&str, &str); 5] = [
    (EV_TURN_END, BG_SILENT),
    (EV_EAGER, BG_SILENT),
    (EV_TAKEN, BG_SPEAK),
    (EV_RESUMED, BG_SPEAK),
    (EV_BACKCHANNEL, BG_SPEAK),
];

pub const SOFT_RESET_CHUNKS: usize = 906;
pub const HARD_RESET_CHUNKS: usize = 2000;
pub const RESET_QUIET_CHUNKS: usize = 6;

/// Returns `true` if `token` is one of the 3 background turn tokens.
pub fn is_background_token(token: &str) -> bool {
    matches!(token, BG_SILENT | BG_SPEAK | BG_THIRD_PARTY)
}

/// Returns `true` if `token` is one of the 5 event turn tokens.
pub fn is_event_token(token: &str) -> bool {
    matches!(
        token,
        EV_TAKEN | EV_BACKCHANNEL | EV_EAGER | EV_RESUMED | EV_TURN_END
    )
}

/// Returns `true` if `token` represents user voice activity.
pub fn is_voice_token(token: &str) -> bool {
    matches!(token, BG_SPEAK | EV_TAKEN | EV_RESUMED | EV_BACKCHANNEL)
}

/// Maps an event token to its fallback background class (`CLASS_BACKGROUND` in `decode_chain.py`).
pub fn class_background(token: &str) -> Option<&'static str> {
    match token {
        EV_TURN_END | EV_EAGER => Some(BG_SILENT),
        EV_TAKEN | EV_RESUMED | EV_BACKCHANNEL => Some(BG_SPEAK),
        _ => None,
    }
}

/// Parameters for [`TwoChunkAggregator`].
#[derive(Debug, Clone, PartialEq)]
pub struct AggregatorParams {
    pub theta: f64,
    pub theta_ev: f64,
    pub tol: usize,
    pub voice_rearm: Vec<String>,
    pub label_theta: Vec<(String, f64)>,
}

impl Default for AggregatorParams {
    fn default() -> Self {
        Self {
            theta: 0.6,
            theta_ev: 0.2,
            tol: 2,
            voice_rearm: DEFAULT_VOICE_REARM.iter().map(|&s| s.to_owned()).collect(),
            label_theta: Vec::new(),
        }
    }
}

impl AggregatorParams {
    /// Validate aggregator thresholds, event label overrides, and voice re-arm list.
    pub fn validate(&self) -> Result<()> {
        if !self.theta.is_finite() || self.theta <= 0.0 || self.theta > 2.0 {
            return Err(Error::from_reason(format!(
                "AggregatorParams: theta must be in (0, 2], got {}",
                self.theta
            )));
        }
        let mut seen_labels = HashSet::with_capacity(self.label_theta.len());
        for (label, th) in &self.label_theta {
            if !th.is_finite() || *th <= 0.0 || *th > 2.0 {
                return Err(Error::from_reason(format!(
                    "AggregatorParams: theta of {label} must be in (0, 2], got {th}"
                )));
            }
            if !is_event_token(label) || !seen_labels.insert(label.as_str()) {
                return Err(Error::from_reason(format!(
                    "AggregatorParams: label_theta requires distinct event tokens, invalid entry '{label}'"
                )));
            }
        }
        if !self.theta_ev.is_finite() || self.theta_ev <= 0.0 || self.theta_ev > 1.0 {
            return Err(Error::from_reason(format!(
                "AggregatorParams: theta_ev must be in (0, 1], got {}",
                self.theta_ev
            )));
        }
        for tok in &self.voice_rearm {
            if !is_event_token(tok) {
                return Err(Error::from_reason(format!(
                    "AggregatorParams: voice_rearm contains non-event token '{tok}'"
                )));
            }
        }
        Ok(())
    }
}

/// Two-Chunk Aggregator: two-chunk event probability summation with cooldown window
/// and voice re-arming.
#[derive(Debug, Clone)]
pub struct TwoChunkAggregator {
    params: AggregatorParams,
    /// Column index of each `EVENT_TOKENS[i]` inside the probability vector.
    idx: [usize; 5],
    /// Minimum required probability vector length (`max(idx) + 1`).
    min_probs_len: usize,
    /// Per-event activation threshold `theta`.
    theta: [f64; 5],
    /// Whether `EVENT_TOKENS[i]` is present in `params.voice_rearm`.
    voice_rearm: [bool; 5],
    /// Current 0-based chunk counter.
    k: usize,
    /// Previous chunk's event probabilities (in `EVENT_TOKENS` order).
    prev: Option<[f64; 5]>,
    /// Chunk index when event `i` last fired (`anchor`).
    anchor: [Option<usize>; 5],
    /// Most recent cooldown reference chunk index (`ref`).
    ref_idx: [Option<usize>; 5],
    /// Whether user voice has occurred strictly after `anchor[i]`.
    voice_since: [bool; 5],
}

impl TwoChunkAggregator {
    /// Construct a new `TwoChunkAggregator` for probability column `order` and `params`.
    pub fn new<S: AsRef<str>>(order: &[S], params: AggregatorParams) -> Result<Self> {
        params.validate()?;

        let mut idx = [0usize; 5];
        let mut min_probs_len = 0usize;
        for (ei, &ev) in EVENT_TOKENS.iter().enumerate() {
            let pos = order
                .iter()
                .position(|name| name.as_ref() == ev)
                .ok_or_else(|| {
                    Error::from_reason(format!(
                        "TwoChunkAggregator: probability column order missing event token '{ev}'"
                    ))
                })?;
            idx[ei] = pos;
            min_probs_len = min_probs_len.max(pos + 1);
        }

        let mut theta = [params.theta; 5];
        for (label, th) in &params.label_theta {
            if let Some(ei) = EVENT_TOKENS.iter().position(|&ev| ev == label.as_str()) {
                theta[ei] = *th;
            }
        }

        let mut voice_rearm = [false; 5];
        for tok in &params.voice_rearm {
            if let Some(ei) = EVENT_TOKENS.iter().position(|&ev| ev == tok.as_str()) {
                voice_rearm[ei] = true;
            }
        }

        Ok(Self {
            params,
            idx,
            min_probs_len,
            theta,
            voice_rearm,
            k: 0,
            prev: None,
            anchor: [None; 5],
            ref_idx: [None; 5],
            voice_since: [false; 5],
        })
    }

    /// Reset all running probability history and cooldown state.
    pub fn reset(&mut self) {
        self.k = 0;
        self.prev = None;
        self.anchor = [None; 5];
        self.ref_idx = [None; 5];
        self.voice_since = [false; 5];
    }

    fn is_open(&self, ei: usize, k: usize) -> bool {
        self.anchor[ei].is_some()
            && self.ref_idx[ei].is_some_and(|r| k.saturating_sub(r) <= self.params.tol)
            && !(self.voice_rearm[ei] && self.voice_since[ei])
    }

    /// Consume one raw token and its 8-way probabilities; return `(aggregated_token, rule_or_None)`.
    pub fn step(&mut self, token: &str, probs: &[f64]) -> Result<(String, Option<&'static str>)> {
        if probs.len() < self.min_probs_len {
            return Err(Error::from_reason(format!(
                "TwoChunkAggregator::step: expected at least {} probabilities, got {}",
                self.min_probs_len,
                probs.len()
            )));
        }

        let mut cur_ev = [0.0f64; 5];
        for (ei, &col) in self.idx.iter().enumerate() {
            let pk = probs[col];
            if !pk.is_finite() {
                return Err(Error::from_reason(format!(
                    "TwoChunkAggregator::step: non-finite probability at index {col}"
                )));
            }
            cur_ev[ei] = pk;
        }

        let k = self.k;
        let mut out: String = class_background(token).unwrap_or(token).to_owned();

        // Candidate tuple matches Python's `max(cands)` over `(score, pk, event_str)`.
        let mut best: Option<(f64, f64, usize)> = None;
        for ei in 0..5 {
            let pk = cur_ev[ei];
            let score = pk + self.prev.map_or(0.0, |p| p[ei]);
            let is_open = self.is_open(ei, k);
            if score >= self.theta[ei] && !is_open {
                let replace = match best {
                    None => true,
                    Some((b_score, b_pk, b_ei)) => match score.total_cmp(&b_score) {
                        Ordering::Greater => true,
                        Ordering::Less => false,
                        Ordering::Equal => match pk.total_cmp(&b_pk) {
                            Ordering::Greater => true,
                            Ordering::Less => false,
                            Ordering::Equal => EVENT_TOKENS[ei] > EVENT_TOKENS[b_ei],
                        },
                    },
                };
                if replace {
                    best = Some((score, pk, ei));
                }
            } else if is_open && pk >= self.params.theta_ev {
                self.ref_idx[ei] = Some(k);
            }
        }

        if let Some((_, _, chosen_ei)) = best {
            out = EVENT_TOKENS[chosen_ei].to_owned();
            self.anchor[chosen_ei] = Some(k);
            self.ref_idx[chosen_ei] = Some(k);
            self.voice_since[chosen_ei] = false;
        }

        if is_voice_token(&out) {
            for ei in 0..5 {
                if let Some(anc) = self.anchor[ei]
                    && k > anc
                {
                    self.voice_since[ei] = true;
                }
            }
        }

        self.prev = Some(cur_ev);
        self.k += 1;

        if out == token {
            return Ok((out, None));
        }
        let rule = if is_event_token(&out) {
            "aggregator_fired"
        } else {
            "aggregator_suppressed"
        };
        Ok((out, Some(rule)))
    }
}

/// Turn State Machine: streaming turn-state grammar enforcer with confirmation
/// window and silence timeout.
#[derive(Debug, Clone)]
pub struct TurnStateMachine {
    k_confirm: usize,
    max_silent_chunks: usize,
    confirm_extra_chunks: usize,
    turn: bool,
    pending: bool,
    n_no_onset: usize,
    n_since_eager: usize,
    voice_since_commit: bool,
}

impl Default for TurnStateMachine {
    fn default() -> Self {
        Self::new(2, 6, 1)
    }
}

impl TurnStateMachine {
    /// Construct a new `TurnStateMachine`.
    pub fn new(k_confirm: usize, max_silent_chunks: usize, confirm_extra_chunks: usize) -> Self {
        Self {
            k_confirm,
            max_silent_chunks,
            confirm_extra_chunks,
            turn: false,
            pending: false,
            n_no_onset: 0,
            n_since_eager: 0,
            voice_since_commit: false,
        }
    }

    /// Reset all state machine flags and counters.
    pub fn reset(&mut self) {
        self.turn = false;
        self.pending = false;
        self.n_no_onset = 0;
        self.n_since_eager = 0;
        self.voice_since_commit = false;
    }

    /// Returns `true` when a user turn is currently open.
    pub fn is_turn_active(&self) -> bool {
        self.turn
    }

    /// Returns `true` when waiting to confirm an eager turn end.
    pub fn is_pending(&self) -> bool {
        self.pending
    }

    fn commit(&mut self) {
        self.turn = false;
        self.pending = false;
        self.n_no_onset = 0;
        self.n_since_eager = 0;
        self.voice_since_commit = false;
    }

    fn arm(&mut self) {
        self.pending = true;
        self.n_since_eager = 0;
    }

    /// Consume one aggregated token; return `(decoded_token, rule_or_None)`.
    pub fn step(&mut self, token: &str) -> (String, Option<&'static str>) {
        let voice = is_voice_token(token);
        if voice {
            self.voice_since_commit = true;
        }

        if !self.turn {
            if token == EV_TAKEN {
                self.turn = true;
                self.n_no_onset = 0;
            } else if (token == EV_EAGER || token == EV_TURN_END) && !self.voice_since_commit {
                let rule = if token == EV_EAGER {
                    "orphan_eager_dropped"
                } else {
                    "orphan_turn_end_dropped"
                };
                return (BG_SILENT.to_owned(), Some(rule));
            } else if token == EV_RESUMED {
                self.turn = true;
                self.n_no_onset = 0;
                return (BG_SPEAK.to_owned(), Some("resumed_on_no_turn_as_speak"));
            } else if token == EV_EAGER || token == EV_TURN_END {
                self.turn = true;
                if token == EV_EAGER {
                    self.arm();
                } else {
                    self.commit();
                }
            }
            return (token.to_owned(), None);
        }

        if self.pending {
            if voice {
                self.n_no_onset = 0;
                self.pending = false;
                if token == EV_RESUMED {
                    return (EV_RESUMED.to_owned(), None);
                }
                return (EV_RESUMED.to_owned(), Some("resumed_written"));
            }
            if token == EV_TURN_END {
                self.commit();
                return (token.to_owned(), None);
            }
            self.n_since_eager += 1;
            self.n_no_onset += 1;
            if self.n_since_eager >= self.k_confirm.saturating_add(self.confirm_extra_chunks) {
                self.commit();
                return (EV_TURN_END.to_owned(), Some("eager_confirm_turn_end"));
            }
            if token == EV_EAGER {
                return (BG_SILENT.to_owned(), Some("duplicate_eager_masked"));
            }
            return (token.to_owned(), None);
        }

        if token == EV_EAGER {
            self.arm();
        } else if token == EV_TAKEN || token == EV_BACKCHANNEL || token == EV_RESUMED {
            self.n_no_onset = 0;
            return (BG_SPEAK.to_owned(), Some("in_turn_event_masked"));
        } else if token == EV_TURN_END {
            self.commit();
        } else if voice {
            self.n_no_onset = 0;
        } else {
            self.n_no_onset += 1;
            if self.max_silent_chunks > 0 && self.n_no_onset >= self.max_silent_chunks {
                self.commit();
                return (EV_TURN_END.to_owned(), Some("silence_timeout_turn_end"));
            }
        }
        (token.to_owned(), None)
    }
}

/// Context reset descriptor emitted by [`SessionResetPolicy::check_after_chunk`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SessionReset {
    pub reason: String,
    pub prefix: String,
    pub ctx_chunks: usize,
}

/// Soft quiet-boundary reset and hard context-limit reset policy.
#[derive(Debug, Clone)]
pub struct SessionResetPolicy {
    hard_limit: usize,
    soft_limit: usize,
    quiet_chunks: usize,
    initial_state: String,
    ctx_chunks: usize,
    last_background: String,
}

impl SessionResetPolicy {
    /// Construct a new `SessionResetPolicy`.
    pub fn new(
        hard_limit: usize,
        soft_limit: usize,
        quiet_chunks: usize,
        initial_state: &str,
    ) -> Result<Self> {
        if hard_limit <= soft_limit {
            return Err(Error::from_reason(format!(
                "SessionResetPolicy: hard_limit ({hard_limit}) must exceed soft_limit ({soft_limit})"
            )));
        }
        if !is_background_token(initial_state) {
            return Err(Error::from_reason(format!(
                "SessionResetPolicy: initial_state '{initial_state}' must be a background token"
            )));
        }
        Ok(Self {
            hard_limit,
            soft_limit,
            quiet_chunks,
            initial_state: initial_state.to_owned(),
            ctx_chunks: 0,
            last_background: initial_state.to_owned(),
        })
    }

    /// Current context chunk count tracked by this policy.
    pub fn ctx_chunks(&self) -> usize {
        self.ctx_chunks
    }

    /// Update the context chunk count (used right after preroll finishes).
    pub fn set_ctx_chunks(&mut self, ctx_chunks: usize) {
        self.ctx_chunks = ctx_chunks;
    }

    /// Reset context chunk counter and restore `last_background` to `initial_state` (or default).
    pub fn reset(&mut self, initial_state: Option<&str>) -> Result<()> {
        let next_bg = match initial_state {
            Some(tok) => {
                if !is_background_token(tok) {
                    return Err(Error::from_reason(format!(
                        "SessionResetPolicy::reset: initial_state '{tok}' must be a background token"
                    )));
                }
                tok.to_owned()
            }
            None => self.initial_state.clone(),
        };
        self.ctx_chunks = 0;
        self.last_background = next_bg;
        Ok(())
    }

    /// Advance context chunk counter and return `Some(SessionReset)` when a reset is due.
    ///
    /// Automatically resets `ctx_chunks` to `0` whenever a reset is returned (matching
    /// `decode_chain.py`); calling `reset(Some(&due.prefix))` afterward is idempotent.
    pub fn check_after_chunk(
        &mut self,
        raw_token: &str,
        no_turn: bool,
        n_no_onset: usize,
    ) -> Option<SessionReset> {
        if is_background_token(raw_token) {
            self.last_background = raw_token.to_owned();
        }
        self.ctx_chunks += 1;
        let reason = if self.ctx_chunks >= self.hard_limit {
            "hard"
        } else if self.ctx_chunks > self.soft_limit && no_turn && n_no_onset >= self.quiet_chunks {
            "quiet"
        } else {
            return None;
        };
        let due = SessionReset {
            reason: reason.to_owned(),
            prefix: self.last_background.clone(),
            ctx_chunks: self.ctx_chunks,
        };
        self.ctx_chunks = 0;
        Some(due)
    }
}
