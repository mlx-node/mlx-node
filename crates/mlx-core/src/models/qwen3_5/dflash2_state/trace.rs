//! Per-turn prefix accounting for DFlash2: a ledger of the last turns' block
//! hash chains, the reason a turn resumed shallower than the deepest state the
//! design keeps, and the ideal resume point the workload gates compare against.

use std::collections::VecDeque;
use std::fmt;

use crate::engine::backend::ResetScope;
use crate::models::qwen3_5::gdn_checkpoint_store::compute_paged_prefix_block_hashes;
use crate::models::qwen3_5::model::{TokenPrefixMismatchTrace, token_prefix_mismatch_trace};

pub const LEDGER_CAPACITY: usize = 32;

/// The draft window the offline designs plan with (Splash
/// `draftContextTokens` of the 27B draft, the minimum junction gain).
const DRAFT_WINDOW: u32 = 2048;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HitKind {
    Live,
    End,
    Capture,
    Miss,
}

impl HitKind {
    pub fn as_str(self) -> &'static str {
        match self {
            HitKind::Live => "live",
            HitKind::End => "E",
            HitKind::Capture => "C",
            HitKind::Miss => "none",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Hit {
    pub kind: HitKind,
    pub tokens: usize,
}

impl Hit {
    pub const MISS: Hit = Hit {
        kind: HitKind::Miss,
        tokens: 0,
    };
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MissReason {
    /// No earlier turn shares a whole block with the prompt.
    ColdFirst,
    /// The deepest lineage is not the live one: another conversation ran in
    /// between, or the prompt only shares a header with the live history.
    CrossSession,
    /// The live lineage diverges at or after its replay point and before its
    /// end (a re-render of the previous generation).
    Rerender,
    /// The live history extends the prompt but the flat lane is not
    /// authoritative; carries the site that dirtied it when one was recorded.
    FlatDirty(Option<&'static str>),
    /// The live history extends the prompt but the retained draft context or
    /// the flat frontier does not match it.
    ContextMismatch,
    /// The prompt is too short to hold a whole block before its last token.
    BelowBlock,
    ReuseDisabled,
    Invalidated(&'static str),
    Evicted,
    /// An exact state deeper than the one used was available.
    StateExistedUnused,
    Unknown,
}

impl fmt::Display for MissReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            MissReason::ColdFirst => f.write_str("cold_first"),
            MissReason::CrossSession => f.write_str("cross_session"),
            MissReason::Rerender => f.write_str("rerender"),
            MissReason::FlatDirty(None) => f.write_str("flat_dirty"),
            MissReason::FlatDirty(Some(site)) => write!(f, "flat_dirty:{site}"),
            MissReason::ContextMismatch => f.write_str("context_mismatch"),
            MissReason::BelowBlock => f.write_str("below_block"),
            MissReason::ReuseDisabled => f.write_str("reuse_disabled"),
            MissReason::Invalidated(site) => write!(f, "invalidated:{site}"),
            MissReason::Evicted => f.write_str("evicted"),
            MissReason::StateExistedUnused => f.write_str("state_existed_unused"),
            MissReason::Unknown => f.write_str("unknown"),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DropKind {
    /// The site discarded the draft context and the flat lane's authority.
    Invalidated,
    /// The site ran a paged turn over the flat mirror.
    Dirtied,
}

/// The site that dropped the live state since the last DFlash2 turn.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LiveDrop {
    pub site: &'static str,
    pub kind: DropKind,
}

impl LiveDrop {
    fn reason(self) -> MissReason {
        match self.kind {
            DropKind::Invalidated => MissReason::Invalidated(self.site),
            DropKind::Dirtied => MissReason::FlatDirty(Some(self.site)),
        }
    }
}

/// The model's live flat state as the turn found it.
#[derive(Clone, Copy)]
pub struct LiveView<'a> {
    /// The cached token history the live state holds.
    pub tokens: &'a [u32],
    pub authoritative: bool,
    /// The retained draft context and the flat frontier both equal `tokens`.
    pub context_matches: bool,
}

/// What the state store holds for this prompt.
#[derive(Clone, Copy, Default)]
pub struct StoreView {
    /// The deepest exact entry `b < |P|` with `P[..b]` equal to its tokens.
    pub deepest: Option<Hit>,
    /// The deepest evicted entry that would have matched the prompt.
    pub evicted_depth: usize,
}

#[derive(Clone, Copy)]
pub struct TurnObservation<'a> {
    pub prompt: &'a [u32],
    pub reuse_cache: bool,
    /// The state the turn actually resumed from.
    pub used: Hit,
    /// `None` when the model holds no live state.
    pub live: Option<LiveView<'a>>,
    pub dropped: Option<LiveDrop>,
    pub store: StoreView,
}

#[derive(Clone, Copy)]
pub struct TurnClassification {
    pub hit: Hit,
    /// `None` when the turn resumed at least as deep as the ideal.
    pub miss_reason: Option<MissReason>,
    /// Block-floored best prefix shared with any ledger turn, below `|P|`.
    pub shadow_hit: usize,
    /// The deepest state the design keeps for this prompt (`TurnLedger::ideal_resume`).
    pub ideal: usize,
    /// First prompt/live-history divergence; all `-1` without a live state.
    pub diverge: TokenPrefixMismatchTrace,
}

/// One finished turn as the ledger records it.
#[derive(Clone, Copy)]
pub struct LedgerTurn<'a> {
    /// Tokens the turn's end state covers: the prompt plus the generated rows.
    pub history: &'a [u32],
    pub prompt_len: usize,
    pub replay_point: Option<usize>,
    pub is_dflash2: bool,
    /// Block-aligned depths at which the turn captured a state.
    pub captures: &'a [usize],
}

struct LedgerEntry {
    block_hashes: Vec<u64>,
    /// Hash of the sub-block tail `history[floor_bs(E)..E]`, chained on the
    /// last block hash, so "the prompt extends this history" is exact.
    end_hash: u64,
    prompt_len: usize,
    replay_point: Option<usize>,
    end: usize,
    is_dflash2: bool,
    captures: Vec<usize>,
}

#[derive(Clone, Copy)]
struct EntryMatch {
    /// Block-floored common prefix with the prompt.
    lcp: usize,
    /// The prompt starts with the entry's whole history.
    extends: bool,
}

pub struct TurnLedger {
    block_size: usize,
    entries: VecDeque<LedgerEntry>,
}

impl TurnLedger {
    pub fn new(block_size: u32) -> Self {
        Self {
            block_size: (block_size as usize).max(1),
            entries: VecDeque::with_capacity(LEDGER_CAPACITY),
        }
    }

    #[allow(clippy::len_without_is_empty)]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn block_size(&self) -> usize {
        self.block_size
    }

    fn floor(&self, len: usize) -> usize {
        len - len % self.block_size
    }

    /// The deepest block boundary a resume may use: strictly below `len`.
    fn resumable(&self, len: usize) -> usize {
        self.floor(len.saturating_sub(1))
    }

    fn chain(&self, tokens: &[u32]) -> Vec<u64> {
        let blocks = tokens.len() / self.block_size;
        if blocks == 0 {
            return Vec::new();
        }
        let extra_keys = vec![Vec::new(); blocks];
        compute_paged_prefix_block_hashes(
            tokens,
            (blocks * self.block_size) as u32,
            self.block_size as u32,
            &extra_keys,
            0,
        )
        .unwrap_or_default()
    }

    pub fn record(&mut self, turn: LedgerTurn<'_>) {
        let block_hashes = self.chain(turn.history);
        let tail = self.floor(turn.history.len());
        let end_hash = mlx_paged_attn::hash_tokens(
            &turn.history[tail..],
            block_hashes.last().copied().unwrap_or(0),
            &[],
        );
        if self.entries.len() == LEDGER_CAPACITY {
            self.entries.pop_front();
        }
        self.entries.push_back(LedgerEntry {
            block_hashes,
            end_hash,
            prompt_len: turn.prompt_len,
            replay_point: turn.replay_point,
            end: turn.history.len(),
            is_dflash2: turn.is_dflash2,
            captures: turn.captures.to_vec(),
        });
    }

    fn matches(&self, prompt: &[u32]) -> Vec<EntryMatch> {
        let chain = self.chain(prompt);
        self.entries
            .iter()
            .map(|entry| {
                let blocks = entry
                    .block_hashes
                    .iter()
                    .zip(&chain)
                    .take_while(|(a, b)| a == b)
                    .count();
                let lcp = blocks * self.block_size;
                let extends = blocks == entry.block_hashes.len()
                    && entry.end <= prompt.len()
                    && mlx_paged_attn::hash_tokens(
                        &prompt[lcp..entry.end],
                        entry.block_hashes.last().copied().unwrap_or(0),
                        &[],
                    ) == entry.end_hash;
                EntryMatch { lcp, extends }
            })
            .collect()
    }

    /// The deepest state this entry's turn left for a prompt of `len` tokens:
    /// its end state when the prompt extends its whole history (DFlash2 turns
    /// only), or a capture inside the shared prefix.
    fn reach(entry: &LedgerEntry, m: EntryMatch, len: usize) -> usize {
        let mut best = 0;
        if entry.is_dflash2 && m.extends && entry.end < len {
            best = entry.end;
        }
        for &c in &entry.captures {
            if c <= m.lcp && c < len {
                best = best.max(c);
            }
        }
        best
    }

    fn shadow_from(&self, prompt: &[u32], matches: &[EntryMatch]) -> usize {
        let cap = self.resumable(prompt.len());
        matches.iter().map(|m| m.lcp.min(cap)).max().unwrap_or(0)
    }

    fn ideal_from(&self, prompt: &[u32], matches: &[EntryMatch]) -> usize {
        self.entries
            .iter()
            .zip(matches)
            .map(|(entry, &m)| Self::reach(entry, m, prompt.len()))
            .max()
            .unwrap_or(0)
    }

    /// Block-floored best prefix the prompt shares with any ledger turn.
    pub fn shadow_hit(&self, prompt: &[u32]) -> usize {
        self.shadow_from(prompt, &self.matches(prompt))
    }

    /// The deepest state the design keeps for `prompt`, given the ledger: an
    /// earlier DFlash2 turn's end state the prompt extends, or a recorded
    /// capture inside a shared prefix.
    pub fn ideal_resume(&self, prompt: &[u32]) -> usize {
        self.ideal_from(prompt, &self.matches(prompt))
    }

    pub fn classify(&self, obs: &TurnObservation<'_>) -> TurnClassification {
        let matches = self.matches(obs.prompt);
        let shadow_hit = self.shadow_from(obs.prompt, &matches);
        let ideal = self.ideal_from(obs.prompt, &matches);
        let diverge = obs
            .live
            .map(|live| token_prefix_mismatch_trace(obs.prompt, live.tokens))
            .unwrap_or_default();
        TurnClassification {
            hit: obs.used,
            miss_reason: self.miss_reason(obs, &matches, shadow_hit, ideal),
            shadow_hit,
            ideal,
            diverge,
        }
    }

    fn miss_reason(
        &self,
        obs: &TurnObservation<'_>,
        matches: &[EntryMatch],
        shadow_hit: usize,
        ideal: usize,
    ) -> Option<MissReason> {
        if !obs.reuse_cache {
            return Some(MissReason::ReuseDisabled);
        }
        let n = obs.prompt.len();
        let used = obs.used.tokens;
        let live_extends = obs.live.filter(|live| {
            !live.tokens.is_empty() && live.tokens.len() < n && obs.prompt.starts_with(live.tokens)
        });
        let live_usable = live_extends
            .filter(|live| live.authoritative && live.context_matches)
            .map_or(0, |live| live.tokens.len());
        let store_best = obs.store.deepest.map_or(0, |hit| hit.tokens);
        if live_usable.max(store_best) > used {
            return Some(MissReason::StateExistedUnused);
        }
        if used >= ideal {
            if used > 0 {
                return None;
            }
            if self.resumable(n) == 0 {
                return Some(MissReason::BelowBlock);
            }
            if shadow_hit == 0 {
                return Some(MissReason::ColdFirst);
            }
        }

        if let Some(live) = live_extends
            && used < live.tokens.len()
        {
            return Some(if let Some(dropped) = obs.dropped {
                dropped.reason()
            } else if !live.authoritative {
                MissReason::FlatDirty(None)
            } else if !live.context_matches {
                MissReason::ContextMismatch
            } else {
                MissReason::Unknown
            });
        }

        // The DFlash2 lineage that agrees with the prompt the longest; ties go
        // to the most recent turn.
        let depth = |m: EntryMatch, entry: &LedgerEntry| if m.extends { entry.end } else { m.lcp };
        let mut best: Option<usize> = None;
        for (idx, (entry, &m)) in self.entries.iter().zip(matches).enumerate() {
            if !entry.is_dflash2 {
                continue;
            }
            if best.is_none_or(|b| depth(m, entry) >= depth(matches[b], &self.entries[b])) {
                best = Some(idx);
            }
        }
        let latest = self.entries.iter().rposition(|entry| entry.is_dflash2);
        let Some(x) = best else {
            return Some(if shadow_hit > 0 {
                MissReason::CrossSession
            } else {
                MissReason::Unknown
            });
        };
        let (entry, m) = (&self.entries[x], matches[x]);

        if Some(x) != latest {
            return Some(if obs.store.evicted_depth > used {
                MissReason::Evicted
            } else {
                MissReason::CrossSession
            });
        }
        if !m.extends {
            // Without a probed replay point the generated region still starts
            // at the prompt end.
            let replay = entry
                .replay_point
                .unwrap_or_else(|| self.floor(entry.prompt_len));
            return Some(if replay <= m.lcp {
                MissReason::Rerender
            } else if m.lcp > 0 {
                MissReason::CrossSession
            } else {
                MissReason::Unknown
            });
        }
        Some(match obs.dropped {
            Some(dropped) => dropped.reason(),
            None => MissReason::Unknown,
        })
    }
}

/// Per-model prefix accounting: the turn ledger plus the site that dropped
/// the live state since the last DFlash2 turn.
pub struct PrefixTracker {
    pub ledger: TurnLedger,
    dropped: Option<LiveDrop>,
}

impl PrefixTracker {
    pub fn new(block_size: u32) -> Self {
        Self {
            ledger: TurnLedger::new(block_size),
            dropped: None,
        }
    }

    /// Keeps the first site: a later one only finds the state already gone.
    pub fn note_drop(&mut self, site: &'static str, kind: DropKind) {
        self.dropped.get_or_insert(LiveDrop { site, kind });
    }

    pub fn take_drop(&mut self) -> Option<LiveDrop> {
        self.dropped.take()
    }
}

pub fn reset_drop_site(scope: ResetScope) -> &'static str {
    match scope {
        ResetScope::PrefixMiss => "reset_caches_prefix_miss",
        ResetScope::Command => "reset_caches_command",
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StateDesign {
    /// End states plus the replay-point capture C(R).
    Flat,
    /// Flat plus a junction capture at the paged KV hit.
    Paged,
}

/// The block-aligned depths a turn of a `prompt_len`-token prompt captures
/// under `design` when it resumes at `resume` with a KV prefix hit of
/// `kv_hit` tokens. The paged design plans the ordinary points only (Splash
/// `configureDraftStatePlan` without its rolling checkpoints); a prompt
/// without a known generation prompt replays from its last whole block
/// before its last token (Splash `promptReplayBoundary`, a one-token tail).
pub fn design_captures(
    design: StateDesign,
    block_size: u32,
    replay_point: Option<usize>,
    prompt_len: usize,
    resume: usize,
    kv_hit: usize,
) -> Vec<usize> {
    let block_size = (block_size as usize).max(1);
    let mut captures = Vec::new();
    if let Some(r) = replay_point
        && r > resume
    {
        captures.push(r);
    }
    if design == StateDesign::Paged {
        let to_u32 = |tokens: usize| u32::try_from(tokens).unwrap_or(u32::MAX);
        let tail_replay = prompt_len.saturating_sub(1) / block_size * block_size;
        let replay = to_u32(replay_point.unwrap_or(tail_replay));
        let plan = super::plan::configure_draft_state_plan(&super::plan::PlanInputs {
            resume: to_u32(resume),
            junction: to_u32(kv_hit - kv_hit % block_size),
            prompt_replay: replay,
            replay_state: replay,
            window: DRAFT_WINDOW,
            interval: 0,
            chunk: 0,
        });
        return plan
            .boundaries
            .iter()
            .filter(|point| !point.disposable)
            .map(|point| point.tokens as usize)
            .collect();
    }
    captures
}

#[derive(Clone, Copy)]
pub struct ReplayTurn<'a> {
    pub prompt: &'a [u32],
    /// The prompt plus the rows the turn generated.
    pub history: &'a [u32],
    pub replay_point: Option<usize>,
    pub is_dflash2: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IdealTurn {
    pub resume: usize,
    pub prefill: usize,
    pub captures: Vec<usize>,
}

/// Replays `turns` in order through a fresh ledger: each turn resumes at the
/// deepest state the design kept so far and records what it captures.
pub fn ideal_prefill(
    design: StateDesign,
    block_size: u32,
    turns: &[ReplayTurn<'_>],
) -> Vec<IdealTurn> {
    let mut ledger = TurnLedger::new(block_size);
    turns
        .iter()
        .map(|turn| {
            let resume = ledger.ideal_resume(turn.prompt);
            let kv_hit = match design {
                StateDesign::Flat => resume,
                StateDesign::Paged => resume.max(ledger.shadow_hit(turn.prompt)),
            };
            let captures = design_captures(
                design,
                block_size,
                turn.replay_point,
                turn.prompt.len(),
                resume,
                kv_hit,
            );
            ledger.record(LedgerTurn {
                history: turn.history,
                prompt_len: turn.prompt.len(),
                replay_point: turn.replay_point,
                is_dflash2: turn.is_dflash2,
                captures: &captures,
            });
            IdealTurn {
                resume,
                prefill: turn.prompt.len() - resume,
                captures,
            }
        })
        .collect()
}

/// Collects the `dflash2_prefix` events emitted on this thread.
#[cfg(any(test, feature = "test-hooks"))]
pub mod capture {
    use std::collections::HashMap;
    use std::sync::{Arc, Mutex};

    use tracing::field::{Field, Visit};
    use tracing_subscriber::layer::{Context, Layer};
    use tracing_subscriber::prelude::*;

    pub type PrefixEvent = HashMap<String, String>;

    #[derive(Clone, Default)]
    struct Collector(Arc<Mutex<Vec<PrefixEvent>>>);

    struct Fields(PrefixEvent);

    impl Visit for Fields {
        fn record_str(&mut self, field: &Field, value: &str) {
            self.0.insert(field.name().to_string(), value.to_string());
        }

        fn record_debug(&mut self, field: &Field, value: &dyn std::fmt::Debug) {
            self.0
                .insert(field.name().to_string(), format!("{value:?}"));
        }
    }

    impl<S: tracing::Subscriber> Layer<S> for Collector {
        #[allow(clippy::unwrap_used)]
        fn on_event(&self, event: &tracing::Event<'_>, _: Context<'_, S>) {
            if event.metadata().target() != "mlx_core::inference" {
                return;
            }
            let mut fields = Fields(HashMap::new());
            event.record(&mut fields);
            if fields.0.get("event").map(String::as_str) == Some("dflash2_prefix") {
                self.0.lock().unwrap().push(fields.0);
            }
        }
    }

    #[allow(clippy::unwrap_used)]
    pub fn capture_prefix_events<R>(f: impl FnOnce() -> R) -> (R, Vec<PrefixEvent>) {
        let collector = Collector::default();
        let out = tracing::subscriber::with_default(
            tracing_subscriber::registry().with(collector.clone()),
            f,
        );
        let events = std::mem::take(&mut *collector.0.lock().unwrap());
        (out, events)
    }
}
