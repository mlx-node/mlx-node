//! Chat backend on one model thread, in one of two modes fixed at load:
//! flat (`MLX_SERVE_FORCE_SERIAL=1`, or no wave row cap): one whole-turn
//! sequence, as below; paged: the shared scheduler over owner cells and the
//! paged pool (`sched.rs`).
//!
//! ```text
//! verify  ─► Conv::verify: longest reusable prefix (sequence cut │ ladder entry) ─► plan
//! prefill ─► store lease (begin_turn) ─► Driver chunks on the grid ─► last-row logits
//!            cancelled: the finished chunks stay, the fail-closed reset keeps them
//! decode  ─► one row per step (RowKind::Decode), or an MTP turn (`spec.rs`)
//!            with the MTP layer, each trunk row closes the draft row before it
//! save    ─► history = the sequence's tokens, a Turn ladder entry
//! disk    ─► flat: the prompt's states and the turn state publish to the stored states
//!            (`persist.rs`); a prompt past the ladder's reach reads a stored state back
//! end     ─► store lease released (end_turn) when the cancel flag is cleared
//! ```
//!
//! The admission picks the context and the prefill chunk at load; every turn
//! re-admits at its start and holds a wired lease bounded by it.
#![cfg_attr(not(test), deny(clippy::unwrap_used, clippy::expect_used))]

use std::cell::Cell;
use std::ops::Range;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Instant;

use napi::{Error, Result};
use napi_derive::napi;

use super::dfly2::{self, Dfly2DraftModel, Dfly2Snapshot, Dfly2Weights, DraftRequest};
use super::finalize::{self, Hy4Tags};
use super::ladder::{Kind, Ladder};
use super::media::Vision;
use super::model::{Logits, Model, Output, TopkCapture, Want};
use super::moe::RowKind;
use super::mtp::{LagRunner, Lagged, MtpLayer};
use super::persist::{self, BlockRuns, Disk, FlatTier};
use super::persist_writer::{Closer, Telemetry};
use super::prefill::{Driver, Grid, Plan, Prefilled, Runner, Seq};
use super::prefix_state::PrefixState;
use super::scan::Scan;
use super::sched::{self, Paged, pass_keys_with_anchors};
use super::spec;
use super::stats::{self, Counters, Line, WaveLog, Waves};
use super::store::{AutoDfly2Fit, Options, Store};
use crate::array::MxArray;
use crate::disk_tier::{DiskTierOptions, TierHandle};
use crate::engine::backend::{
    ChatBackend, DecodeStep, FinalizeArgs, MtpBackend, MtpTurnSetup, ResetScope, SaveStateArgs,
    TurnOutput, TurnSetup, WholeTurnArgs,
};
use crate::engine::hybrid_scheduler::HybridSchedulerState;
use crate::engine::model_command::{ModelCommand, handle_model_command};
use crate::engine::params::{
    ChatParams, ModelGenerationDefaults, ThinkingPolicy, apply_generation_defaults,
    extract_chat_params,
};
use crate::engine::plan::{
    DecoderPlan, ExecutionPlan, MediaCapabilities, MediaPlan, PagedAttentionPlan, SpeculativeKind,
};
use crate::engine::types::{ChatConfig, ChatResult};
use crate::engine::warmup::WarmupReport;
use crate::model_thread::{LoopControl, ModelThread};
use crate::models::gguf_chat::{gguf_tokenizer, shard_paths};
use crate::moe_stream::budget::Admission;
use crate::stream::{Stream, StreamContext};
use crate::tokenizer::Qwen3Tokenizer;

pub const LABEL: &str = "HyV4Flash";
/// `<｜hy_end｜>`: the only stop id (`generation_config.json` `eos_token_id`).
pub const EOS: u32 = 120_025;
/// `<｜hy_start｜>`, the opening of every turn.
pub const HY_START: u32 = 120_000;
/// Deepest MTP draft a request may ask for.
pub const MTP_DEPTH_MAX: usize = 3;
pub const TEMPERATURE: f64 = 0.9;
pub const TOP_P: f64 = 1.0;
/// The engine's fail-closed arms key on this exact reason.
pub const PREFILL_CANCELLED: &str = "prefill cancelled";
/// Warmup prefill length: splits at replay row 64 into 64 + 32 rows so both
/// `qmm_t` and ragged/small paths compile.
const HY4_WARMUP_SLICE_ROWS: u32 = 96;

fn bad(msg: impl std::fmt::Display) -> Error {
    Error::from_reason(format!("hy_v4_flash: {msg}"))
}

/// `generation_config.json`: sampled at T 0.9, top_p 1.0, no top_k.
pub fn generation_defaults() -> ModelGenerationDefaults {
    ModelGenerationDefaults {
        temperature: Some(TEMPERATURE),
        top_p: Some(TOP_P),
        do_sample: Some(true),
        ..ModelGenerationDefaults::default()
    }
}

/// The request over the model defaults; MTP depth at most `MTP_DEPTH_MAX`,
/// never adaptive.
#[cfg(not(feature = "test-hooks"))]
pub(crate) fn resolve(config: &ChatConfig, defaults: &ModelGenerationDefaults) -> ChatParams {
    resolve_inner(config, defaults)
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn resolve(config: &ChatConfig, defaults: &ModelGenerationDefaults) -> ChatParams {
    resolve_inner(config, defaults)
}

fn resolve_inner(config: &ChatConfig, defaults: &ModelGenerationDefaults) -> ChatParams {
    let mut config = config.clone();
    apply_generation_defaults(&mut config, defaults);
    let mut params = extract_chat_params(&config);
    params.mtp_depth = params.mtp_depth.min(MTP_DEPTH_MAX);
    params.mtp_adaptive_depth = false;
    params
}

/// Like [`resolve`], defaulting `mtp_depth` to `MTP_DEPTH_MAX` (3) when
/// experts live in full-residency `Mmap`/`Direct` mode (zero SSD miss
/// amplification) and the caller did not specify `mtp_depth`.
#[cfg(not(feature = "test-hooks"))]
pub(crate) fn resolve_with_residency(
    config: &ChatConfig,
    defaults: &ModelGenerationDefaults,
    is_direct: bool,
) -> ChatParams {
    resolve_with_residency_inner(config, defaults, is_direct)
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn resolve_with_residency(
    config: &ChatConfig,
    defaults: &ModelGenerationDefaults,
    is_direct: bool,
) -> ChatParams {
    resolve_with_residency_inner(config, defaults, is_direct)
}

fn resolve_with_residency_inner(
    config: &ChatConfig,
    defaults: &ModelGenerationDefaults,
    is_direct: bool,
) -> ChatParams {
    let mut params = resolve(config, defaults);
    if config.mtp_depth.is_none() && is_direct {
        params.mtp_depth = MTP_DEPTH_MAX;
    }
    params
}

/// The GGUF's `tokenizer.ggml.eos_token_id` must be `EOS`.
pub fn check_eos(gguf_eos: u32) -> Result<u32> {
    if gguf_eos != EOS {
        return Err(bad(format!(
            "tokenizer.ggml.eos_token_id is {gguf_eos}, expected {EOS}"
        )));
    }
    Ok(EOS)
}

/// Ids of `<｜hy_start｜>assistant`: the assistant opening the replay row
/// sits before.
pub fn assistant_open(tok: &Qwen3Tokenizer) -> Result<Vec<u32>> {
    let start = tok
        .id_to_token(HY_START)
        .filter(|t| t.starts_with("<｜hy_start") && t.ends_with("｜>"))
        .ok_or_else(|| bad(format!("token {HY_START} is not <｜hy_start｜>")))?;
    let ids = tok.encode_sync(&format!("{start}assistant"), Some(false))?;
    match ids.first() {
        Some(&HY_START) if ids.len() > 1 => Ok(ids),
        _ => Err(bad(format!("{start}assistant encodes as {ids:?}"))),
    }
}

/// Ids of `<｜hy_start｜>user`: the user opening used for token-deterministic
/// structural prefix anchors (`BP1`, `BP2`).
pub fn user_open(tok: &Qwen3Tokenizer) -> Result<Vec<u32>> {
    let start = tok
        .id_to_token(HY_START)
        .filter(|t| t.starts_with("<｜hy_start") && t.ends_with("｜>"))
        .ok_or_else(|| bad(format!("token {HY_START} is not <｜hy_start｜>")))?;
    let ids = tok.encode_sync(&format!("{start}user"), Some(false))?;
    match ids.first() {
        Some(&HY_START) if ids.len() > 1 => Ok(ids),
        _ => Err(bad(format!("{start}user encodes as {ids:?}"))),
    }
}

/// One conversation's sequence, its RAM ladder, the saved history and the
/// reuse plan `verify` made for the next prefill.
pub struct Conv<S: Seq> {
    seq: S,
    ladder: Ladder<S::Snap>,
    saved: Vec<u32>,
    plan: Cell<Option<Plan>>,
    /// A cancelled prefill left the sequence at a chunk end: the reset that
    /// follows inside the same turn keeps it.
    kept: bool,
    /// The row the last prefill started at.
    from: usize,
    /// The cache salt of the turns that built the rows held.
    salt: u64,
}

impl<S: Seq> Conv<S> {
    pub fn new(seq: S) -> Self {
        Self {
            seq,
            ladder: Ladder::new(),
            saved: Vec::new(),
            plan: Cell::new(None),
            kept: false,
            from: 0,
            salt: 0,
        }
    }

    /// The row the last finished prefill started at.
    pub fn prefilled_from(&self) -> usize {
        self.from
    }

    pub fn seq(&self) -> &S {
        &self.seq
    }

    pub fn seq_mut(&mut self) -> &mut S {
        &mut self.seq
    }

    pub fn ladder(&self) -> &Ladder<S::Snap> {
        &self.ladder
    }

    pub(super) fn ladder_mut(&mut self) -> &mut Ladder<S::Snap> {
        &mut self.ladder
    }

    pub(super) fn set_prefilled_from(&mut self, from: usize) {
        self.from = from;
    }

    pub(super) fn mark_kept(&mut self) {
        self.kept = true;
    }

    /// Whether a verified plan exists that starts fresh from row 0 for `tokens`.
    pub(super) fn planned_starts_fresh(&self, tokens: &[u32]) -> bool {
        let plan = self.plan.take();
        let fresh = matches!(
            &plan,
            Some(p) if p.reuse() == 0 && p.prompt() == tokens
        );
        self.plan.set(plan);
        fresh
    }

    /// Settles `self.seq` against `tokens` and any verified `Plan` before a
    /// flat multimodal prefill so the caller knows `from` before lazily
    /// encoding uncached images.
    pub(super) fn settle_media(&mut self, tokens: &[u32]) -> Result<(Vec<u32>, usize)> {
        let plan = self.plan.take();
        self.kept = false;
        self.saved.clear();
        if tokens.is_empty() {
            return Err(bad("nothing to prefill"));
        }
        let (prompt, target) = match plan {
            Some(p)
                if p.reuse() + tokens.len() == p.prompt().len()
                    && p.prompt()[p.reuse()..] == *tokens =>
            {
                (p.prompt().to_vec(), p.reuse())
            }
            _ => {
                let held = self.seq.tokens();
                let mut prompt = Vec::with_capacity(held.len() + tokens.len());
                prompt.extend_from_slice(held);
                prompt.extend_from_slice(tokens);
                (prompt, held.len())
            }
        };
        if prompt.len() > self.seq.cap() {
            return Err(bad(format!(
                "a prompt of {} tokens exceeds the context of {}",
                prompt.len(),
                self.seq.cap()
            )));
        }
        let shared = super::prefill::common_prefix(self.seq.tokens(), &prompt);
        if shared >= target && self.seq.truncate(target).is_ok() {
            self.ladder.drop_above(target);
            return Ok((prompt, target));
        }
        let limit = target.min(shared);
        while let Some(len) = self.ladder.deepest(limit, self.seq.len()) {
            let restored = self
                .ladder
                .snap(len)
                .is_some_and(|s| self.seq.restore(s).is_ok());
            if restored {
                self.ladder.drop_above(len);
                return Ok((prompt, len));
            }
            self.ladder.remove(len);
        }
        self.seq.truncate(0)?;
        self.ladder.clear();
        Ok((prompt, 0))
    }

    /// The committed history (`cached_token_history`).
    pub fn history(&self) -> &[u32] {
        &self.saved
    }

    pub fn kept(&self) -> bool {
        self.kept
    }

    /// Starts over on `seq`, rows of the cache salt `salt`: nothing else
    /// is kept.
    pub fn replace(&mut self, seq: S, salt: u64) {
        *self = Self::new(seq);
        self.salt = salt;
    }

    /// Whether the rows held were built under `salt`: another salt reuses
    /// none of them.
    pub fn reuses(&self, salt: u64) -> bool {
        self.salt == salt
    }

    /// The next prefill runs under `salt`: rows another salt built go.
    pub fn own(&mut self, salt: u64) -> Result<()> {
        if self.salt == salt {
            return Ok(());
        }
        self.salt = salt;
        self.kept = false;
        self.clear()
    }

    /// Rows of `tokens` the next prefill does not run again (`reuse` false:
    /// none); always below `tokens.len()`.
    pub fn verify<R: Runner<S>>(
        &self,
        runner: &R,
        grid: &Grid,
        tokens: &[u32],
        reuse: bool,
    ) -> usize {
        let driver = Driver {
            runner,
            grid,
            hidden: false,
        };
        let plan = driver.plan(&self.seq, &self.ladder, tokens, reuse);
        let rows = plan.reuse();
        self.plan.set(Some(plan));
        rows
    }

    /// Runs `tokens` (the prompt past the verified rows, or past the
    /// sequence) in chunks. A cancel keeps the finished chunks and fails
    /// with `PREFILL_CANCELLED`. `on_chunk` sees each finished chunk's rows.
    pub fn prefill<R: Runner<S>>(
        &mut self,
        runner: &R,
        grid: &Grid,
        tokens: &[u32],
        cancel: &dyn Fn(usize) -> bool,
        on_chunk: &mut dyn FnMut(Range<usize>),
    ) -> Result<R::Out> {
        let driver = Driver {
            runner,
            grid,
            hidden: false,
        };
        let plan = self.plan.take();
        self.kept = false;
        self.saved.clear();
        let out = driver.prefill(
            &mut self.seq,
            &mut self.ladder,
            plan,
            tokens,
            cancel,
            &mut |rows: Range<usize>, _: &R::Out| {
                on_chunk(rows);
                Ok(())
            },
        );
        match out {
            Ok(Prefilled::Done { out, from }) => {
                self.from = from;
                Ok(out)
            }
            Ok(Prefilled::Cancelled { .. }) => {
                self.kept = true;
                Err(Error::from_reason(PREFILL_CANCELLED))
            }
            Err(_) if cancel(0) => Err(Error::from_reason(PREFILL_CANCELLED)),
            Err(e) => Err(e),
        }
    }

    /// End of a turn: with `reuse` the sequence is the history and gets a
    /// Turn entry; without, the conversation is dropped.
    pub fn save(&mut self, reuse: bool) -> Result<()> {
        self.kept = false;
        self.plan.set(None);
        if !reuse {
            return self.clear();
        }
        self.saved.clear();
        self.saved.extend_from_slice(self.seq.tokens());
        if !self.seq.is_empty() {
            self.ladder.put(Kind::Turn, self.seq.snap());
        }
        Ok(())
    }

    /// `PrefixMiss` drops the history only (the prefill settles the
    /// sequence); `Command` drops everything, except the chunks a cancelled
    /// prefill of this turn kept.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn reset(&mut self, scope: ResetScope) -> Result<()> {
        self.reset_inner(scope)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn reset(&mut self, scope: ResetScope) -> Result<()> {
        self.reset_inner(scope)
    }

    fn reset_inner(&mut self, scope: ResetScope) -> Result<()> {
        self.saved.clear();
        match scope {
            ResetScope::PrefixMiss => Ok(()),
            ResetScope::Command if self.kept => {
                self.kept = false;
                self.plan.set(None);
                Ok(())
            }
            ResetScope::Command => {
                self.plan.set(None);
                self.clear()
            }
        }
    }

    /// The turn is over: a later reset drops everything.
    pub fn turn_over(&mut self) {
        self.kept = false;
    }

    fn clear(&mut self) -> Result<()> {
        self.saved.clear();
        self.ladder.clear();
        self.seq.truncate(0)
    }
}

/// Active speculative drafter attached to a loaded Hy4-flash model.
mod drafter_vis {
    use super::{Dfly2DraftModel, MtpLayer};

    pub enum SpecDrafter {
        None,
        NativeMtp(Box<MtpLayer>),
        Dfly2(Box<Dfly2DraftModel>),
    }
}

#[cfg(not(feature = "test-hooks"))]
pub(crate) use drafter_vis::SpecDrafter;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub use drafter_vis::SpecDrafter;

impl SpecDrafter {
    /// True ONLY for the in-GGUF native MTP head (`blk.42`). Must stay false
    /// for `Dfly2` so `OwnerCell::draft`, `Lagged`, `persist::open`, and KV
    /// per-token accounting treat DFly2 identically to AR.
    pub fn is_mtp(&self) -> bool {
        matches!(self, Self::NativeMtp(_))
    }

    pub fn is_dfly2(&self) -> bool {
        matches!(self, Self::Dfly2(_))
    }

    pub fn is_spec(&self) -> bool {
        !matches!(self, Self::None)
    }

    pub fn as_mtp(&self) -> Option<&MtpLayer> {
        match self {
            Self::NativeMtp(m) => Some(m),
            _ => None,
        }
    }

    pub fn as_dfly2(&self) -> Option<&Dfly2DraftModel> {
        match self {
            Self::Dfly2(d) => Some(d),
            _ => None,
        }
    }

    /// Maximum verify rows per speculative wave (`block_size` for DFly2,
    /// `MTP_DEPTH_MAX + 1` for NativeMtp, `1` for None).
    pub fn max_lookahead(&self) -> usize {
        match self {
            Self::None => 1,
            Self::NativeMtp(_) => MTP_DEPTH_MAX + 1,
            Self::Dfly2(d) => d.config().block_size,
        }
    }

    pub fn draft_kind(&self) -> Option<String> {
        match self {
            Self::None => None,
            Self::NativeMtp(_) => Some("mtp".to_string()),
            Self::Dfly2(d) => Some(format!("dfly2-b{}", d.config().block_size)),
        }
    }

    pub fn draft_bytes(&self) -> Option<u64> {
        match self {
            Self::None => None,
            Self::NativeMtp(m) => Some(m.bytes()),
            Self::Dfly2(d) => Some(d.total_bytes()),
        }
    }
}

mod residency_vis {
    use super::{Admission, Counters, Waves};

    /// Admission and bank state as of the last turn edge (host values only).
    #[derive(Clone, Debug, Default)]
    pub struct Residency {
        pub residency: &'static str,
        pub total_expert_slots: usize,
        pub admission: Option<Admission>,
        pub cache_slots: [usize; 2],
        pub expert_cache_bytes: Option<u64>,
        pub staging_layers: Option<u32>,
        pub wired_limit_bytes: Option<u64>,
        /// Bank pages resident after the last turn made the bank volatile: a
        /// second live wired lease (another model's turn) keeps them wired.
        pub bank_resident: u64,
        pub switches: u32,
        pub in_turn: bool,
        /// The bank's and the Engram table's counters since load.
        pub counters: Counters,
        pub waves: Waves,
        /// The stored states: `[with a RAM copy, their bytes, published,
        /// restored]`.
        pub prefix: [u64; 4],
        /// The last saved turn: its rendered prompt ids and generated ids.
        pub turn_ids: Option<(Vec<u32>, Vec<u32>)>,
        /// Active drafter kind (`"dfly2-b6"`, `"mtp"`, or `None`).
        pub draft_kind: Option<String>,
        /// Resident bytes of active drafter + draft head, or `None` when no drafter is loaded.
        pub draft_bytes: Option<u64>,
    }
}

#[cfg(not(feature = "test-hooks"))]
pub(crate) use residency_vis::Residency;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub use residency_vis::Residency;

/// One turn's clocks and counters for the `MLX_HY4_STATS` lines.
struct TurnStats {
    t0: Instant,
    c0: Counters,
    swap0: Option<u64>,
    level_min: Option<u64>,
    prompt: usize,
    ttft_s: f64,
    decode_s: Vec<f64>,
}

mod inner_vis {
    use std::cell::Cell;
    use std::sync::atomic::AtomicBool;
    use std::sync::{Arc, Mutex};

    use super::{
        Conv, Counters, FlatTier, Grid, Hy4Tags, Lagged, ModelGenerationDefaults, Paged,
        Qwen3Tokenizer, Residency, SpecDrafter, Store, Telemetry, TurnStats, Vision, WaveLog,
    };
    use crate::models::hy_v4_flash::{media, spec};

    pub struct Inner {
        pub store: Store,
        pub drafter: SpecDrafter,
        pub(in crate::models::hy_v4_flash) conv: Conv<Lagged>,
        pub grid: Grid,
        pub(super) tokenizer: Arc<Qwen3Tokenizer>,
        pub(super) tags: Hy4Tags,
        pub(super) defaults: ModelGenerationDefaults,
        pub(in crate::models::hy_v4_flash) cancel: Option<Arc<AtomicBool>>,
        pub(in crate::models::hy_v4_flash) in_turn: bool,
        pub(super) residency: Arc<Mutex<Residency>>,
        pub(super) turn_stats: Option<TurnStats>,
        /// The paged mode's pool and owners; `None` in flat mode.
        pub paged: Option<Paged>,
        /// The flat mode's stored states and their disk; `None` in paged mode
        /// or without a disk.
        pub flat: Option<FlatTier>,
        /// Flat-mode per-turn DFly2 conditioning state (`None` in paged mode or
        /// outside a DFly2 flat turn).
        pub(in crate::models::hy_v4_flash) flat_dfly2: Option<spec::FlatDfly2State>,
        pub telemetry: Arc<Telemetry>,
        /// The paged mode's decode waves.
        pub(in crate::models::hy_v4_flash) waves: WaveLog,
        /// The bank's counters when serving began; `residencyInfo` counts from
        /// here.
        pub(in crate::models::hy_v4_flash) served_from: Counters,
        /// The cache salt of the turn about to verify.
        pub(in crate::models::hy_v4_flash) turn_salt: Cell<u64>,
        /// Lazy companion `mmproj-*.gguf` vision tower + bounded LRU feature cache.
        pub vision: Vision,
        /// Prepared multimodal prefill state for the active `run_media` turn.
        pub media_prefill: Option<media::Prepared>,
    }
}

#[cfg(not(feature = "test-hooks"))]
pub(crate) use inner_vis::Inner;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub use inner_vis::Inner;

impl Drop for Inner {
    /// A dispose writes the waiting states and drains the copies within one
    /// bound before the tier closes.
    fn drop(&mut self) {
        if let Some(f) = self.flat.as_mut() {
            f.dispose(self.conv.seq());
        }
    }
}

fn open_with_native_mtp_or_ar(scan: Scan, opts: &Options) -> Result<(Store, SpecDrafter)> {
    let mut store = Store::open_with_scan(scan, opts)?;
    let drafter = if store.mtp {
        let m = MtpLayer::load(&store.scan, &store.shards, &store.model)?;
        store.dense_bytes += m.bytes();
        SpecDrafter::NativeMtp(Box::new(m))
    } else {
        SpecDrafter::None
    };
    Ok((store, drafter))
}

/// Flat-mode prefill runner for DFly2: skips hidden/top-k capture on earlier
/// chunks and captures `hidden` + target `topk` (`last_row_only: true`) on
/// the final prefill chunk (`want.logits == Logits::Last`).
struct Dfly2LagRunner<'a> {
    model: &'a Model,
    target_kv_layers: &'a [usize],
}

impl Runner<Lagged> for Dfly2LagRunner<'_> {
    type Out = Output;

    fn can_truncate(&self, seq: &Lagged, len: usize) -> bool {
        seq.keeps(len, self.model.cfg().indexer.kpool)
    }

    fn run(
        &self,
        seq: &mut Lagged,
        ids: &[u32],
        want: Want,
        cancel: &dyn Fn(usize) -> bool,
    ) -> Result<Output> {
        let last = want.logits == Logits::Last;
        let effective = if last {
            Want {
                logits: Logits::Last,
                hidden: true,
                topk: true,
            }
        } else {
            want
        };
        let capture = last.then_some(TopkCapture {
            layers: self.target_kv_layers,
            last_row_only: true,
        });
        let (trunk, draft) = seq.parts();
        if draft.is_some() {
            return Err(bad("DFly2 flat prefill on a sequence with an MTP draft"));
        }
        self.model.forward_with_topk(
            trunk,
            ids,
            RowKind::Prefill,
            effective,
            Some(cancel),
            None,
            capture,
        )
    }

    fn begin_prefill(&self, prompt: &[u32], from: usize, ends: &[usize]) {
        self.model.begin_prefill_engram(prompt, from, ends);
    }

    fn end_prefill(&self) {
        self.model.clear_prefill_engram();
    }
}

impl Inner {
    /// Every shard of `path`, the admission from the environment, flat mode.
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn load(
        path: &Path,
        max_context: Option<usize>,
        residency: Arc<Mutex<Residency>>,
    ) -> Result<Self> {
        Self::open(path, max_context, None, residency, true, None).map(|(inner, _)| inner)
    }

    /// `open_with_draft` without external DFly2 discovery (for tests that
    /// exercise native MTP / AR directly).
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn open(
        path: &Path,
        max_context: Option<usize>,
        max_memory: Option<u64>,
        residency: Arc<Mutex<Residency>>,
        serial: bool,
        tier: Option<&DiskTierOptions>,
    ) -> Result<(Self, Option<Disk>)> {
        Self::open_with_draft(
            path,
            max_context,
            max_memory,
            residency,
            serial,
            tier,
            DraftRequest::Disabled,
        )
    }

    /// `load` in flat mode with `serial`, else in paged mode when the wave
    /// row cap holds a padded Q8 call; the stored states on the disk tier of
    /// `tier`, which a paged load gets back to attach after its warm-up;
    /// every admission within `max_memory`; speculative draft resolved per
    /// `draft_req`.
    pub(crate) fn open_with_draft(
        path: &Path,
        max_context: Option<usize>,
        max_memory: Option<u64>,
        residency: Arc<Mutex<Residency>>,
        serial: bool,
        tier: Option<&DiskTierOptions>,
        draft_req: DraftRequest,
    ) -> Result<(Self, Option<Disk>)> {
        let paths = shard_paths(path)?;
        let (tokenizer, eos) = gguf_tokenizer(&paths[0])?;
        check_eos(eos)?;
        let scan = Scan::open(&paths)?;
        let mmproj = super::media::discover_hy4_mmproj(&paths[0], scan.cfg.dim);
        let vision_bytes = mmproj.as_ref().map_or(0, |s| s.estimated_bytes);
        let base_opts = Options {
            max_memory,
            extra_fixed_bytes: vision_bytes,
            ..Options::from_env(max_context, serial)?
        };
        let (store, drafter) = match draft_req {
            DraftRequest::Explicit(dir) => {
                let snapshot = Dfly2Snapshot::open(&dir, &scan.cfg)?;
                let dfly_bytes = snapshot
                    .estimated_bytes
                    .checked_add(super::mtp::draft_head_bytes(&scan)?)
                    .ok_or_else(|| bad("DFly2 resident bytes overflow u64"))?;
                let opts = Options {
                    mtp: false,
                    extra_fixed_bytes: dfly_bytes.saturating_add(vision_bytes),
                    ..base_opts
                };
                let mut store = Store::open_with_scan(scan, &opts)?;
                let weights = Dfly2Weights::load_from_snapshot(snapshot)?;
                let dfly2 = Dfly2DraftModel::new(weights, Some(store.model.weights().output()))?;
                store.dense_bytes += dfly2.total_bytes();
                (store, SpecDrafter::Dfly2(Box::new(dfly2)))
            }
            DraftRequest::Auto {
                auto_draft_model_path,
            } => {
                let candidates =
                    dfly2::discover_hy4_dfly2_candidates(path, auto_draft_model_path.as_deref());
                let mut loaded: Option<(Store, SpecDrafter)> = None;
                let mut scan_opt = Some(scan);
                for cand in candidates {
                    if scan_opt.is_none() {
                        scan_opt = Some(Scan::open(&paths)?);
                    }
                    let Some(scan_ref) = scan_opt.as_ref() else {
                        break;
                    };
                    let snapshot = match Dfly2Snapshot::open(&cand, &scan_ref.cfg) {
                        Ok(s) => s,
                        Err(e) => {
                            tracing::warn!(
                                "hy_v4_flash: skipping auto DFly2 candidate {}: {}",
                                cand.display(),
                                e.reason
                            );
                            continue;
                        }
                    };
                    let dfly_bytes = match super::mtp::draft_head_bytes(scan_ref).and_then(|h| {
                        snapshot
                            .estimated_bytes
                            .checked_add(h)
                            .ok_or_else(|| bad("DFly2 resident bytes overflow u64"))
                    }) {
                        Ok(b) => b,
                        Err(e) => {
                            tracing::warn!(
                                "hy_v4_flash: auto DFly2 candidate {} head check failed: {}",
                                cand.display(),
                                e.reason
                            );
                            continue;
                        }
                    };
                    match Store::auto_dfly2_fits(scan_ref, &base_opts, dfly_bytes) {
                        Ok(AutoDfly2Fit::Fits) => {}
                        Ok(AutoDfly2Fit::WouldDropMmap { reason }) => {
                            tracing::warn!(
                                "hy_v4_flash: stepping down auto DFly2 candidate {} ({reason}); falling back to NativeMtp/AR",
                                cand.display()
                            );
                            continue;
                        }
                        Ok(AutoDfly2Fit::AdmissionFailed { reason }) => {
                            tracing::warn!(
                                "hy_v4_flash: auto DFly2 candidate {} does not fit memory admission ({reason}); falling back to NativeMtp/AR",
                                cand.display()
                            );
                            continue;
                        }
                        Err(e) => {
                            tracing::warn!(
                                "hy_v4_flash: auto DFly2 candidate {} fit check error ({}); falling back to NativeMtp/AR",
                                cand.display(),
                                e.reason
                            );
                            continue;
                        }
                    }
                    let opts = Options {
                        mtp: false,
                        extra_fixed_bytes: dfly_bytes.saturating_add(vision_bytes),
                        ..base_opts.clone()
                    };
                    let Some(owned_scan) = scan_opt.take() else {
                        continue;
                    };
                    match Store::open_with_scan(owned_scan, &opts) {
                        Ok(mut store) => {
                            match Dfly2Weights::load_from_snapshot(snapshot).and_then(|w| {
                                Dfly2DraftModel::new(w, Some(store.model.weights().output()))
                            }) {
                                Ok(dfly2) => {
                                    store.dense_bytes += dfly2.total_bytes();
                                    loaded = Some((store, SpecDrafter::Dfly2(Box::new(dfly2))));
                                    break;
                                }
                                Err(e) => {
                                    tracing::warn!(
                                        "hy_v4_flash: auto DFly2 candidate {} weight load failed ({}); falling back to NativeMtp/AR",
                                        cand.display(),
                                        e.reason
                                    );
                                    drop(store);
                                    crate::array::clear_cache();
                                }
                            }
                        }
                        Err(e) => {
                            tracing::warn!(
                                "hy_v4_flash: auto DFly2 candidate {} store admission failed ({}); falling back to NativeMtp/AR",
                                cand.display(),
                                e.reason
                            );
                            crate::array::clear_cache();
                        }
                    }
                }
                match loaded {
                    Some(pair) => pair,
                    None => {
                        let owned_scan = match scan_opt.take() {
                            Some(s) => s,
                            None => Scan::open(&paths)?,
                        };
                        open_with_native_mtp_or_ar(owned_scan, &base_opts)?
                    }
                }
            }
            DraftRequest::Disabled => open_with_native_mtp_or_ar(scan, &base_opts)?,
        };
        store.files_unchanged()?;
        let vision = match mmproj {
            Some(spec) => Vision::from_spec(spec),
            None => Vision::none(),
        };
        let mut inner = Self::new_with_vision(store, drafter, vision, tokenizer, residency)?;
        let disk = tier.and_then(|t| {
            persist::open(
                t,
                &paths,
                inner.store.model.cfg(),
                inner.drafter.is_mtp(),
                inner.vision.fingerprint(),
                Arc::clone(&inner.telemetry),
            )
        });
        let held = sched::attach(&mut inner, serial, disk)?;
        inner.publish(None);
        Ok((inner, held))
    }

    pub(crate) fn new_with_vision(
        store: Store,
        drafter: SpecDrafter,
        vision: Vision,
        tokenizer: Qwen3Tokenizer,
        residency: Arc<Mutex<Residency>>,
    ) -> Result<Self> {
        let tags = Hy4Tags::from_tokenizer(&tokenizer)?;
        let grid = Grid::with_user_open(
            store.chunk,
            assistant_open(&tokenizer)?,
            user_open(&tokenizer).unwrap_or_default(),
        )?;
        let seq = new_seq(&store, drafter.as_mtp())?;
        let mut inner = Self {
            store,
            drafter,
            conv: Conv::new(seq),
            grid,
            tokenizer: Arc::new(tokenizer),
            tags,
            defaults: generation_defaults(),
            cancel: None,
            in_turn: false,
            residency,
            turn_stats: None,
            paged: None,
            flat: None,
            flat_dfly2: None,
            telemetry: Arc::new(Telemetry::default()),
            waves: WaveLog::default(),
            served_from: Counters::default(),
            turn_salt: Cell::new(0),
            vision,
            media_prefill: None,
        };
        inner.publish(None);
        Ok(inner)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn for_paged_test(
        store: Store,
        mtp: Option<MtpLayer>,
        grid: Grid,
        paged: Paged,
    ) -> Result<Self> {
        let drafter = match mtp {
            Some(m) => SpecDrafter::NativeMtp(Box::new(m)),
            None => SpecDrafter::None,
        };
        Self::for_paged_test_with_drafter(store, drafter, grid, paged)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn for_paged_test_with_drafter(
        store: Store,
        drafter: SpecDrafter,
        grid: Grid,
        paged: Paged,
    ) -> Result<Self> {
        Self::for_test_inner(store, drafter, grid, Some(paged))
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn for_flat_test_with_drafter(
        store: Store,
        drafter: SpecDrafter,
        grid: Grid,
    ) -> Result<Self> {
        Self::for_test_inner(store, drafter, grid, None)
    }

    #[cfg(feature = "test-hooks")]
    fn for_test_inner(
        store: Store,
        drafter: SpecDrafter,
        grid: Grid,
        paged: Option<Paged>,
    ) -> Result<Self> {
        let seq = new_seq(&store, drafter.as_mtp())?;
        let vocab_size = store.model.cfg().vocab_size;
        let vocab_entries: Vec<String> = (0..vocab_size)
            .map(|i| {
                if vocab_size >= 96 && i == vocab_size - 3 {
                    format!("\"<think>\": {i}")
                } else if vocab_size >= 96 && i == vocab_size - 2 {
                    format!("\"</think>\": {i}")
                } else {
                    format!("\"t{i}\": {i}")
                }
            })
            .collect();
        let tok_json = format!(
            r#"{{
            "version": "1.0",
            "pre_tokenizer": {{ "type": "WhitespaceSplit" }},
            "model": {{ "type": "WordLevel", "vocab": {{ {} }}, "unk_token": "t0" }}
        }}"#,
            vocab_entries.join(", ")
        );
        let raw = tokenizers::Tokenizer::from_bytes(tok_json.as_bytes())
            .map_err(|e| bad(format!("test tokenizer: {e}")))?;
        let tokenizer = Qwen3Tokenizer::from_tokenizer(
            raw,
            Some(
                "{% for m in messages %}{{ m['content'] }} {% endfor %}{% if enable_thinking %}<think> {% endif %}"
                    .to_string(),
            ),
        )?;
        let mut inner = Self {
            store,
            drafter,
            conv: Conv::new(seq),
            grid,
            tokenizer: Arc::new(tokenizer),
            tags: Hy4Tags::for_test(),
            defaults: generation_defaults(),
            cancel: None,
            in_turn: true,
            residency: Arc::new(Mutex::new(Residency::default())),
            turn_stats: None,
            paged,
            flat: None,
            flat_dfly2: None,
            telemetry: Arc::new(Telemetry::default()),
            waves: WaveLog::default(),
            served_from: Counters::default(),
            turn_salt: Cell::new(0),
            vision: Vision::none(),
            media_prefill: None,
        };
        inner.publish(None);
        Ok(inner)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn set_vision_for_test(&mut self, vision: Vision) {
        self.vision = vision;
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn vision_for_test(&self) -> &Vision {
        &self.vision
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn conv(&self) -> &Conv<Lagged> {
        &self.conv
    }

    /// The last saved turn's (prompt ids, generated ids).
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn turn_ids(&self) -> Option<(Vec<u32>, Vec<u32>)> {
        self.residency().turn_ids.clone()
    }

    /// Flushes the flat SSD tier for tests.
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn flush_flat_for_test(&mut self, deadline: std::time::Instant) -> Option<bool> {
        let Self { flat, conv, .. } = self;
        flat.as_mut()
            .map(|f| f.flush_for_test(conv.seq(), deadline))
    }

    /// Runs flat DSpark prefill + single `DsparkStepper::propose` step for tests.
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn flat_dspark_propose_for_test(
        &mut self,
        prompt_ids: &[u32],
        params: &ChatParams,
        block_size: usize,
        rng: &mut dyn rand::Rng,
        anchor_from_logits: impl FnOnce(&MxArray) -> u32,
    ) -> Result<crate::engine::backend::DsparkProposal> {
        use crate::engine::backend::{DsparkBackend, DsparkStepper};
        use crate::engine::dspark_turn::FlatDsparkBackend;
        let pfx = self.prepare_flat_dspark_turn(prompt_ids, params, false)?;
        let first_logits = self.flat_prefill_with_draft_state(&pfx, Stream::generation())?;
        let anchor = anchor_from_logits(&first_logits);
        let mut stepper = self.begin_dspark_decode(block_size)?;
        stepper.propose(anchor, block_size, params, rng)
    }

    /// The stored states' disk tier of either mode.
    fn disk(&self) -> Option<&Disk> {
        match (&self.paged, &self.flat) {
            (Some(p), _) => p.disk.as_ref(),
            (None, Some(f)) => Some(&f.disk),
            (None, None) => None,
        }
    }

    /// The flat disk's pass over the sequence's rows.
    pub(super) fn flat_tick(&mut self) {
        if let Some(f) = self.flat.as_mut() {
            f.tick(self.conv.seq());
        }
    }

    /// A found stored state of the prompt `tokens` ends read back into a
    /// new sequence, its blocks' keys returned; on a failed read the
    /// sequence starts over and the whole prompt comes back to prefill.
    fn flat_restore(
        &mut self,
        tokens: &[u32],
    ) -> Result<(Option<Vec<Vec<u64>>>, Option<Vec<u32>>)> {
        let Some(f) = self.flat.as_mut() else {
            return Ok((None, None));
        };
        let Some((_, prompt)) = f.found_prompt(tokens) else {
            return Ok((None, None));
        };
        let (store, mtp) = (&self.store, self.drafter.as_mtp());
        let filled =
            f.restore(|row, state, runs| filled_seq(store, mtp, &prompt[..row], state, runs));
        match filled {
            Some((seq, keys)) => {
                f.restored();
                self.conv.replace(seq, self.turn_salt.get());
                Ok((Some(keys), None))
            }
            None => {
                f.forget();
                let seq = new_seq(&self.store, self.drafter.as_mtp())?;
                self.conv.replace(seq, self.turn_salt.get());
                Ok((None, Some(prompt)))
            }
        }
    }

    /// Updates the turn salt used by `verify_cache_prefix` and `flat` SSD lookup.
    pub fn set_turn_salt(&self, salt: u64) {
        self.turn_salt.set(salt);
        if let Some(f) = &self.flat {
            f.set_salt(salt);
        }
    }

    /// Active native MTP layer for the current flat sequence (`None` when the
    /// sequence dropped its draft, e.g. on multimodal conversations).
    fn flat_seq_mtp(&self) -> Option<&MtpLayer> {
        self.conv
            .seq()
            .draft()
            .is_some()
            .then(|| self.drafter.as_mtp())
            .flatten()
    }

    /// Flat-mode multimodal chunked prefill (shared by flat AR and flat DFly2).
    /// Settles prefix reuse FIRST so ViT encoding is skipped whenever every
    /// image already lies inside the reused prefix.
    fn flat_prefill_media(
        &mut self,
        tokens: &[u32],
        target_kv_layers: Option<&[usize]>,
    ) -> Result<Output> {
        let (line, whole) = self.flat_restore(tokens)?;
        if let Err(e) = self.conv.own(self.turn_salt.get()) {
            self.fresh(&e);
        }
        let tokens = whole.as_deref().unwrap_or(tokens);
        let (prompt, from) = self.conv.settle_media(tokens)?;
        self.prepare_media_suffix_embeddings(from, &prompt[from..])?;
        if self.conv.seq().draft().is_some() {
            self.conv.seq_mut().drop_draft();
            self.conv.ladder_mut().clear();
        }

        let states = self.grid.states(from, &prompt);
        let ends = self.grid.ends(from, &prompt);
        let total = prompt.len().saturating_sub(from);
        let mut ran = 0usize;
        let flag = self.cancel.clone();
        let cancel_fn = move |_: usize| flag.as_ref().is_some_and(|f| f.load(Ordering::Relaxed));

        self.store.model.begin_prefill_engram(&prompt, from, &ends);
        let run_res = (|| -> Result<Output> {
            let mut start = from;
            for end in ends {
                let last = end == prompt.len();
                let seed_here = last && target_kv_layers.is_some();
                let want = Want {
                    logits: if last { Logits::Last } else { Logits::None },
                    hidden: seed_here,
                    topk: seed_here,
                };
                let capture = seed_here
                    .then_some(target_kv_layers)
                    .flatten()
                    .map(|layers| TopkCapture {
                        layers,
                        last_row_only: true,
                    });
                let (chunk_embeds, chunk_pos3d, pre_meta, post_meta) =
                    if let Some(media) = &self.media_prefill {
                        let embeds = media.chunk_embeddings(
                            start,
                            end,
                            &prompt[start..end],
                            self.store.model.weights().token_embd(),
                        )?;
                        let pos3d = media.chunk_positions_3d(start, end).map(|s| s.to_vec());
                        // Any pure-text chunk (before, between, or after images) takes the
                        // fused 1D path with exact causal `rope_delta` at `start`.
                        let pre = pos3d.is_none().then(|| media.media_metadata_at(start));
                        let post = Some(media.media_metadata_at(end));
                        (embeds, pos3d, pre, post)
                    } else {
                        (None, None, None, None)
                    };
                if let Some((rd, digs, mpl)) = pre_meta {
                    let (trunk, _) = self.conv.seq_mut().parts();
                    trunk.set_media(rd, digs, mpl);
                }
                let fired = Cell::new(false);
                let watch = |layer: usize| {
                    let stop = cancel_fn(layer);
                    if stop {
                        fired.set(true);
                    }
                    stop
                };
                let step_res = {
                    let (trunk, _) = self.conv.seq_mut().parts();
                    self.store.model.forward_with_media(
                        trunk,
                        &prompt[start..end],
                        RowKind::Prefill,
                        want,
                        Some(&watch),
                        None,
                        capture,
                        chunk_embeds.as_ref(),
                        chunk_pos3d.as_deref(),
                    )
                };
                match step_res {
                    Ok(out) => {
                        if let Some((rd, digs, mpl)) = post_meta {
                            let (trunk, _) = self.conv.seq_mut().parts();
                            trunk.set_media(rd, digs, mpl);
                        }
                        if let Some(s) = states.iter().find(|s| s.row == end) {
                            let snap = self.conv.seq().snap();
                            self.conv.ladder_mut().put(s.kind, snap);
                        }
                        ran += end - start;
                        let done = u32::try_from(ran.min(total)).unwrap_or(u32::MAX);
                        crate::engine::progress::with_turn_progress(|p| p.prefill_advanced(done));
                        if last {
                            self.conv.set_prefilled_from(from);
                            return Ok(out);
                        }
                        start = end;
                    }
                    Err(_) if fired.get() && self.conv.seq().len() == start => {
                        if start > 0 && !self.conv.ladder().contains(start) {
                            let snap = self.conv.seq().snap();
                            self.conv.ladder_mut().put(Kind::Cancel, snap);
                        }
                        self.conv.mark_kept();
                        return Err(Error::from_reason(PREFILL_CANCELLED));
                    }
                    Err(_) if cancel_fn(0) => {
                        return Err(Error::from_reason(PREFILL_CANCELLED));
                    }
                    Err(e) => return Err(e),
                }
            }
            Err(bad(format!(
                "no chunk ends past {from} for a prompt of {}",
                prompt.len()
            )))
        })();
        self.store.model.clear_prefill_engram();
        let out = match run_res {
            Ok(out) => out,
            Err(e) => {
                if let Some(f) = self.flat.as_mut() {
                    f.forget();
                }
                return Err(e);
            }
        };
        self.flat_publish(line);
        Ok(out)
    }

    /// Flat-mode prefill with DFly2 final-chunk hidden + top-k seed capture.
    pub(super) fn flat_prefill_dfly2(&mut self, tokens: &[u32], stream: Stream) -> Result<MxArray> {
        let target_kv_layers = self
            .drafter
            .as_dfly2()
            .ok_or_else(|| bad("flat DFly2 prefill without a DFly2 drafter"))?
            .config()
            .target_kv_layers
            .clone();
        self.flat_dfly2 = None;
        self.start_stats(tokens.len());
        let t0 = Instant::now();
        self.begin()?;
        let _ctx = StreamContext::new(stream);
        let out = if self.media_prefill.is_some() {
            self.flat_prefill_media(tokens, Some(&target_kv_layers))?
        } else {
            let flag = self.cancel.clone();
            let cancel = move |_: usize| flag.as_ref().is_some_and(|f| f.load(Ordering::Relaxed));
            let (line, whole) = self.flat_restore(tokens)?;
            if let Err(e) = self.conv.own(self.turn_salt.get()) {
                self.fresh(&e);
            }
            let tokens = whole.as_deref().unwrap_or(tokens);
            let total = tokens.len();
            let mut ran = 0usize;
            let mut on_chunk = |rows: Range<usize>| {
                ran += rows.len();
                let done = u32::try_from(ran.min(total)).unwrap_or(u32::MAX);
                crate::engine::progress::with_turn_progress(|p| p.prefill_advanced(done));
            };
            let runner = Dfly2LagRunner {
                model: &self.store.model,
                target_kv_layers: &target_kv_layers,
            };
            let out = self
                .conv
                .prefill(&runner, &self.grid, tokens, &cancel, &mut on_chunk);
            let out = match out {
                Ok(out) => out,
                Err(e) => {
                    if let Some(f) = self.flat.as_mut() {
                        f.forget();
                    }
                    return Err(e);
                }
            };
            self.flat_publish(line);
            out
        };
        let logits = out
            .logits
            .ok_or_else(|| bad("the prefill returned no logits"))?;
        let hidden = out
            .hidden
            .ok_or_else(|| bad("DFly2 flat prefill returned no hidden state"))?;
        let h_prev = spec::last_row_copy(&hidden)?;
        let topk_raw = spec::extract_ordered_topk(&out.topk, &target_kv_layers, 1)?;
        let mut topk_rows = Vec::with_capacity(topk_raw.len());
        for t in &topk_raw {
            topk_rows.push(t.deep_copy()?);
        }
        let mut to_eval: Vec<&MxArray> = Vec::with_capacity(1 + topk_rows.len());
        to_eval.push(&h_prev);
        to_eval.extend(topk_rows.iter());
        MxArray::eval_arrays_with_context(&to_eval, "hy_v4_flash dfly2 flat prefill seed")?;
        self.flat_dfly2 = Some(spec::FlatDfly2State {
            seed: Some(spec::FlatDfly2Seed {
                pos: self.conv.seq().len(),
                h_prev,
                topk_rows,
            }),
            pending_verify: None,
        });
        self.emit_stats(&logits, true, t0);
        stats::emit_profile("prefill");
        logits.reshape(&[-1])
    }

    /// After a prefill: the flat turn's keys from the row it started at,
    /// and the prompt's state rows published.
    fn flat_publish(&mut self, line: Option<Vec<Vec<u64>>>) {
        if self.flat.is_none() {
            return;
        }
        let from = self.conv.prefilled_from();
        let prompt = self.conv.seq().tokens().to_vec();
        let ends = self.grid.ends(0, &prompt);
        let pass = self.prompt_pass_keys(&prompt, &ends).unwrap_or_else(|_| {
            let anchors = self.grid.structural_anchors(&prompt);
            pass_keys_with_anchors(&prompt, &ends, self.grid.chunk(), &anchors)
        });
        let rows = self.grid.states(from, &prompt);
        let Some(f) = self.flat.as_mut() else {
            return;
        };
        f.begin_turn(
            &prompt,
            from,
            line,
            &pass,
            from == 0 || ends.contains(&from),
        );
        f.publish_prompt(self.conv.seq(), self.conv.ladder(), &rows);
    }

    fn residency(&self) -> std::sync::MutexGuard<'_, Residency> {
        self.residency
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
    }

    pub(super) fn publish(&mut self, bank_resident: Option<u64>) {
        let residency = if self.store.bank.is_mmap() {
            "mmap"
        } else if self.store.bank.is_direct() {
            "direct"
        } else {
            "streamed"
        };
        let total_slots = self.store.sizes.total_experts();
        let total_expert_slots = total_slots[0] + total_slots[1];
        let admission = self.store.admission();
        let switches = self.store.lease.switches().len() as u32;
        let cache_slots = self.store.cache_slots();
        let (expert_cache_bytes, staging_layers, wired_limit_bytes) = if self.store.bank.is_direct()
        {
            (
                Some(self.store.bank.nbytes()),
                Some(0),
                self.store.wired_limit(),
            )
        } else {
            (
                admission.map(|a| a.cache_bytes()),
                admission.map(|a| a.staging_layers as u32),
                admission.map(|a| a.wired_limit()),
            )
        };
        let in_turn = self.in_turn;
        let counters = Counters::now(&self.store.bank, &self.store.table).since(&self.served_from);
        let waves = self.waves.waves;
        let prefix = match (&self.paged, &self.flat) {
            (Some(p), _) => p.counts(),
            (None, Some(f)) => f.counts(),
            (None, None) => [0; 4],
        };
        let draft_kind = self.drafter.draft_kind();
        let draft_bytes = self.drafter.draft_bytes();
        let mut r = self.residency();
        r.residency = residency;
        r.total_expert_slots = total_expert_slots;
        r.admission = admission;
        r.switches = switches;
        r.cache_slots = cache_slots;
        r.expert_cache_bytes = expert_cache_bytes;
        r.staging_layers = staging_layers;
        r.wired_limit_bytes = wired_limit_bytes;
        r.in_turn = in_turn;
        r.counters = counters;
        r.waves = waves;
        r.prefix = prefix;
        r.draft_kind = draft_kind;
        r.draft_bytes = draft_bytes;
        if let Some(b) = bank_resident {
            r.bank_resident = b;
        }
    }

    /// Bytes of every live sequence's cache.
    fn kv_bytes(&self) -> u64 {
        self.paged_kv_bytes()
            .unwrap_or_else(|| self.conv.seq().nbytes() as u64)
    }

    pub(super) fn begin(&mut self) -> Result<()> {
        if !self.in_turn {
            self.store.begin_turn(self.kv_bytes())?;
            self.in_turn = true;
            self.publish(None);
        }
        Ok(())
    }

    pub(super) fn end(&mut self) {
        if !self.in_turn {
            return;
        }
        self.in_turn = false;
        let idle = self.paged.as_ref().is_none_or(|p| !p.busy.is_live());
        let kv = self.kv_bytes();
        let promoted_chunk = {
            let _ctx = StreamContext::new(Stream::generation());
            if idle {
                match self.store.end_turn_idle(kv) {
                    Ok(chunk) => chunk,
                    Err(e) => {
                        tracing::warn!("hy_v4_flash end of turn: {e}");
                        None
                    }
                }
            } else {
                if let Err(e) = self.store.end_turn() {
                    tracing::warn!("hy_v4_flash end of turn: {e}");
                }
                None
            }
        };
        if let Some(direct_chunk) = promoted_chunk
            && direct_chunk < self.grid.chunk()
        {
            let next = self.store.chunk.min(direct_chunk);
            if let Ok(grid) = self.grid.with_chunk(next) {
                self.store.chunk = next;
                self.grid = grid;
            }
        }
        let resident = self.store.bank.resident_bytes().unwrap_or(0);
        self.publish(Some(resident));
        stats::emit_profile("end_turn");
    }

    /// A new empty sequence in place of the conversation.
    pub(super) fn fresh(&mut self, why: &Error) {
        tracing::warn!("hy_v4_flash: {}; starting a new sequence", why.reason);
        self.flat_dfly2 = None;
        if let Some(f) = self.flat.as_mut() {
            f.forget();
        }
        match new_seq(&self.store, self.drafter.as_mtp()) {
            Ok(s) => self.conv.replace(s, self.turn_salt.get()),
            Err(e) => tracing::warn!("hy_v4_flash new sequence: {}", e.reason),
        }
    }

    fn start_stats(&mut self, prompt: usize) {
        self.turn_stats = std::env::var_os(stats::STATS_ENV).map(|_| TurnStats {
            t0: Instant::now(),
            c0: Counters::now(&self.store.bank, &self.store.table),
            swap0: stats::host_pressure().1,
            level_min: None,
            prompt,
            ttft_s: 0.0,
            decode_s: Vec::new(),
        });
    }

    /// With `MLX_HY4_STATS` set: evaluates the call's logits (timing) and
    /// appends one stats line for the turn so far.
    fn emit_stats(&mut self, logits: &MxArray, prefill: bool, t_call: Instant) {
        let Some(ts) = self.turn_stats.as_mut() else {
            return;
        };
        logits.eval();
        if prefill {
            ts.ttft_s = ts.t0.elapsed().as_secs_f64();
        } else {
            ts.decode_s.push(t_call.elapsed().as_secs_f64());
        }
        let (lvl, swap) = stats::host_pressure();
        ts.level_min = match (ts.level_min, lvl) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (a, b) => a.or(b),
        };
        let (_, peak, _) = stats::rusage();
        let line = Line {
            stage: "chat",
            prompt_tok: ts.prompt,
            gen_tok: 1 + ts.decode_s.len(),
            ttft_s: ts.ttft_s,
            decode_s: &ts.decode_s,
            counters: Counters::now(&self.store.bank, &self.store.table).since(&ts.c0),
            wall_s: ts.t0.elapsed().as_secs_f64(),
            cache_slots: self.store.cache_slots(),
            ctx: self.store.ctx,
            chunk: self.grid.chunk(),
            peak_footprint: peak,
            mlx_cache_bytes: crate::array::get_cache_memory(),
            swapout_delta: swap.zip(ts.swap0).map_or(0, |(a, b)| a as i64 - b as i64),
            memstatus_min: ts.level_min,
        };
        if let Err(e) = stats::emit(&line.json()) {
            tracing::warn!("hy_v4_flash stats: {e}");
        }
    }
}

mod step_vis {
    use super::Inner;

    pub struct Step<'a>(pub(super) &'a mut Inner);
}

#[cfg(not(feature = "test-hooks"))]
pub(crate) use step_vis::Step;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub use step_vis::Step;

impl DecodeStep for Step<'_> {
    fn forward(&mut self, ids: &MxArray) -> Result<(MxArray, bool)> {
        let token = ids.item_at_int32(0)? as u32;
        self.forward_with_token(ids, token)
    }

    fn forward_with_token(&mut self, _ids: &MxArray, token: u32) -> Result<(MxArray, bool)> {
        let t = Instant::now();
        let inner = &mut *self.0;
        let has_draft = inner.conv.seq().draft().is_some();
        let mtp = has_draft.then(|| inner.drafter.as_mtp()).flatten();
        let (logits, _) = inner.conv.seq_mut().step(&inner.store.model, mtp, token)?;
        inner.flat_tick();
        inner.emit_stats(&logits, false, t);
        stats::emit_profile("decode");
        Ok((logits, false))
    }

    fn maintain_cache(&mut self, step: i32) {
        if (step + 1) % 256 != 0 {
            return;
        }
        if crate::accelerator::cuda_ops_available() {
            if crate::array::get_cache_memory()
                <= crate::accelerator::cuda_cache_clear_threshold_bytes()
            {
                return;
            }
            crate::array::clear_cache();
        } else {
            crate::array::soft_trim_metal_cache(crate::array::SoftTrimPhase::Decode);
        }
    }
}

impl ChatBackend for Inner {
    fn tokenizer(&self) -> Result<Arc<Qwen3Tokenizer>> {
        Ok(Arc::clone(&self.tokenizer))
    }

    fn family_name(&self) -> &'static str {
        "hy_v4_flash"
    }

    fn session_eos_id(&self, _tok: &Qwen3Tokenizer) -> Result<u32> {
        Ok(EOS)
    }

    fn policy(&self) -> ThinkingPolicy {
        ThinkingPolicy::TemplateHonoring
    }

    fn generation_defaults(&self) -> Option<&ModelGenerationDefaults> {
        Some(&self.defaults)
    }

    /// Speculative decoding is on unless the request turns it off:
    /// - `Dfly2`: defaults to `d.max_drafts()` (5 for B6), clamped to `1..=d.max_drafts()`, never adaptive.
    /// - `NativeMtp`: defaults to depth 3 in full-residency `Mmap`/`Direct` mode and 1 in `Streamed` mode.
    /// - `None`: disabled.
    fn resolve_params(&self, config: &ChatConfig) -> ChatParams {
        let p = match &self.drafter {
            SpecDrafter::Dfly2(d) => {
                let mut cfg = config.clone();
                apply_generation_defaults(&mut cfg, &self.defaults);
                let mut params = extract_chat_params(&cfg);
                params.enable_mtp = config.enable_mtp.unwrap_or(true);
                let max_d = d.max_drafts();
                params.mtp_depth = config
                    .mtp_depth
                    .map_or(max_d, |v| (v.max(1) as usize).min(max_d));
                params.mtp_adaptive_depth = false;
                params
            }
            SpecDrafter::NativeMtp(_) => {
                let mut params =
                    resolve_with_residency(config, &self.defaults, self.store.is_direct());
                if config.enable_mtp.is_none() {
                    params.enable_mtp = true;
                }
                params
            }
            SpecDrafter::None => {
                let mut params =
                    resolve_with_residency(config, &self.defaults, self.store.is_direct());
                params.enable_mtp = false;
                params
            }
        };
        self.turn_salt.set(p.cache_salt);
        if let Some(f) = &self.flat {
            f.set_salt(p.cache_salt);
        }
        p
    }

    fn cached_token_history(&self) -> &[u32] {
        match &self.paged {
            Some(p) => &p.saved,
            None => self.conv.history(),
        }
    }

    fn finalize_turn(&self, args: FinalizeArgs<'_>) -> Result<ChatResult> {
        finalize::finalize(args, &self.tags)
    }

    fn reset_caches(&mut self, scope: ResetScope) -> Result<()> {
        if matches!(scope, ResetScope::Command) {
            self.vision.clear_cache();
        }
        if self.paged.is_some() {
            return self.paged_reset(matches!(scope, ResetScope::Command));
        }
        self.flat_dfly2 = None;
        if matches!(scope, ResetScope::Command)
            && let Some(f) = self.flat.as_mut()
        {
            f.reset();
        }
        if let Err(e) = self.conv.reset(scope) {
            self.fresh(&e);
        }
        if self.conv.seq().is_empty()
            && self.conv.seq().draft().is_none()
            && self.drafter.as_mtp().is_some()
        {
            match new_seq(&self.store, self.drafter.as_mtp()) {
                Ok(seq) => self.conv.replace(seq, self.turn_salt.get()),
                Err(e) => tracing::warn!("hy_v4_flash restore draft seq: {}", e.reason),
            }
        }
        Ok(())
    }

    /// The longest prefix the sequence or a ladder entry still holds, below
    /// the prompt's end; the prefill takes the plan made here.
    fn verify_cache_prefix(&self, tokens: &[u32], reuse: bool) -> usize {
        if self.paged.is_some() {
            return self.paged_verify(tokens, reuse);
        }
        let runner = LagRunner {
            model: &self.store.model,
            mtp: self.flat_seq_mtp(),
        };
        let trunk = self.conv.seq().trunk();
        let ram_media_ok = match &self.media_prefill {
            Some(media) => {
                if trunk.is_empty() {
                    true
                } else if trunk.is_media() {
                    let td = trunk.media_digests();
                    let common = super::prefill::common_prefix(trunk.tokens(), tokens);
                    td.len() <= media.digest_words.len()
                        && media.digest_words.starts_with(td)
                        && common >= trunk.media_prompt_len()
                } else {
                    let first_img = media.runs.first().map_or(tokens.len(), |&(s, _)| s);
                    super::prefill::common_prefix(trunk.tokens(), tokens) <= first_img
                }
            }
            None => {
                !trunk.is_media()
                    || (tokens.starts_with(trunk.tokens())
                        && tokens.len() > trunk.len()
                        && !tokens[trunk.len()..].contains(&super::engram::IMAGE_TOKEN))
            }
        };
        let ram = reuse && ram_media_ok && self.conv.reuses(self.turn_salt.get());
        let rows = self.conv.verify(&runner, &self.grid, tokens, ram);
        let Some(f) = &self.flat else {
            return rows;
        };
        if !reuse {
            f.clear_found();
            return rows;
        }
        let ends = self.grid.ends(0, tokens);
        let Ok(pass) = self.prompt_pass_keys(tokens, &ends) else {
            return rows;
        };
        rows.max(f.find(tokens, &pass, rows))
    }

    fn save_cache_state(&mut self, args: SaveStateArgs<'_>) {
        self.residency().turn_ids =
            Some((args.save_tokens.to_vec(), args.generated_tokens.to_vec()));
        if self.paged.is_some() {
            return;
        }
        let saved = self
            .conv
            .seq_mut()
            .settle()
            .and_then(|()| self.conv.save(args.reuse_cache));
        if let Err(e) = saved {
            self.fresh(&e);
            return;
        }
        if let Some(f) = self.flat.as_mut() {
            if args.reuse_cache {
                f.publish_turn(self.conv.seq());
            } else {
                f.forget();
            }
        }
    }

    fn eval_caches(&self) -> Result<()> {
        Ok(())
    }

    /// The admitted context: `Model::forward` refuses past it.
    fn context_token_limit(&self) -> Option<usize> {
        Some(self.store.ctx)
    }

    /// `None`: the store holds a lease bounded by the admission instead
    /// (`fixed + cache`, taken in `Store::begin_turn`).
    fn wired_limit_bytes(&self) -> Option<usize> {
        None
    }

    fn set_turn_cancel_flag(&mut self, flag: Option<Arc<AtomicBool>>) {
        let ending = flag.is_none();
        if self.paged.is_some() {
            self.cancel = flag;
            self.paged_flag(!ending);
            return;
        }
        self.cancel = flag;
        if ending {
            self.end();
            self.conv.turn_over();
            if let Some(f) = self.flat.as_mut() {
                f.end_turn(self.conv.seq());
            }
        }
    }

    fn prefill(&mut self, tokens: &[u32], stream: Stream) -> Result<MxArray> {
        self.start_stats(tokens.len());
        let t0 = Instant::now();
        self.begin()?;
        let _ctx = StreamContext::new(stream);
        let out = if self.media_prefill.is_some() {
            self.flat_prefill_media(tokens, None)?
        } else {
            let flag = self.cancel.clone();
            let cancel = move |_: usize| flag.as_ref().is_some_and(|f| f.load(Ordering::Relaxed));
            let (line, whole) = self.flat_restore(tokens)?;
            if let Err(e) = self.conv.own(self.turn_salt.get()) {
                self.fresh(&e);
            }
            let tokens = whole.as_deref().unwrap_or(tokens);
            if self.drafter.as_mtp().is_some()
                && self.conv.seq().draft().is_none()
                && (self.conv.seq().is_empty() || self.conv.planned_starts_fresh(tokens))
            {
                let seq = new_seq(&self.store, self.drafter.as_mtp())?;
                self.conv.replace(seq, self.turn_salt.get());
            }
            let total = tokens.len();
            let mut ran = 0usize;
            let mut on_chunk = |rows: Range<usize>| {
                ran += rows.len();
                let done = u32::try_from(ran.min(total)).unwrap_or(u32::MAX);
                crate::engine::progress::with_turn_progress(|p| p.prefill_advanced(done));
            };
            let has_draft = self.conv.seq().draft().is_some();
            let runner = LagRunner {
                model: &self.store.model,
                mtp: has_draft.then(|| self.drafter.as_mtp()).flatten(),
            };
            let out = self
                .conv
                .prefill(&runner, &self.grid, tokens, &cancel, &mut on_chunk);
            let out = match out {
                Ok(out) => out,
                Err(e) => {
                    if let Some(f) = self.flat.as_mut() {
                        f.forget();
                    }
                    return Err(e);
                }
            };
            self.flat_publish(line);
            out
        };
        let logits = out
            .logits
            .ok_or_else(|| bad("the prefill returned no logits"))?;
        self.emit_stats(&logits, true, t0);
        stats::emit_profile("prefill");
        Ok(logits)
    }

    type Decode<'a>
        = Step<'a>
    where
        Self: 'a;

    fn begin_decode(&mut self, _turn: &TurnSetup<'_>) -> Result<Step<'_>> {
        Ok(Step(self))
    }

    fn execution_plan(&self) -> ExecutionPlan {
        let paged = self.paged.is_some();
        let speculative = match (&self.drafter, paged) {
            (SpecDrafter::None, _) => None,
            (SpecDrafter::NativeMtp(_), true) => Some(spec::PAGED_PLAN),
            (SpecDrafter::NativeMtp(_), false) => Some(spec::PLAN),
            (SpecDrafter::Dfly2(_), true) => Some(spec::DFLY2_PAGED_PLAN),
            (SpecDrafter::Dfly2(_), false) => Some(spec::DFLY2_FLAT_PLAN),
        };
        let media = MediaPlan::with_backend_validation(
            if self.vision.available() {
                MediaCapabilities::IMAGES
            } else {
                MediaCapabilities::NONE
            },
            MediaCapabilities::IMAGES,
        );
        if paged {
            return ExecutionPlan {
                media,
                paged_attention: Some(PagedAttentionPlan {
                    supports_delta: true,
                }),
                speculative,
            };
        }
        ExecutionPlan {
            media,
            speculative,
            ..ExecutionPlan::TEXT_ONLY
        }
    }

    fn run_paged_turn(&mut self, args: &mut WholeTurnArgs<'_>) -> Result<TurnOutput> {
        match args.plan.decoder {
            DecoderPlan::Speculative(SpeculativeKind::DraftModel) if self.drafter.is_dfly2() => {
                crate::engine::dspark_turn::run_paged_dspark_turn(self, args)
            }
            _ => crate::engine::paged_turn::run_paged_turn(self, args),
        }
    }

    fn run_speculative_turn(&mut self, args: &mut WholeTurnArgs<'_>) -> Result<TurnOutput> {
        match &self.drafter {
            SpecDrafter::Dfly2(_) if self.paged.is_some() => {
                crate::engine::dspark_turn::run_paged_dspark_turn(self, args)
            }
            SpecDrafter::Dfly2(_) => crate::engine::dspark_turn::run_flat_dspark_turn(self, args),
            SpecDrafter::NativeMtp(_) => spec::run_turn(self, args),
            SpecDrafter::None => Err(bad("a speculative turn without a drafter")),
        }
    }

    fn run_multimodal_turn(&mut self, args: &mut WholeTurnArgs<'_>) -> Result<TurnOutput> {
        self.run_media(args)
    }

    fn session_media(&self) -> MediaCapabilities {
        let has_media = match &self.paged {
            Some(p) => p
                .owners
                .active()
                .and_then(|seq| p.owners.get(seq))
                .is_some_and(super::owner::OwnerCell::is_media),
            None => self.conv.seq().trunk().is_media(),
        };
        if has_media {
            MediaCapabilities::IMAGES
        } else {
            MediaCapabilities::NONE
        }
    }

    fn session_media_matches_payloads(&self, images: &[Vec<u8>], audio: &[Vec<u8>]) -> bool {
        if !audio.is_empty() {
            return false;
        }
        let digests = crate::engine::cache::compute_image_cache_keys(images).1;
        let Some(words) = super::media::digest_words(&digests) else {
            return false;
        };
        match &self.paged {
            Some(p) => {
                let Some(seq) = p.owners.active() else {
                    return false;
                };
                let Some(cell) = p.owners.get(seq) else {
                    return false;
                };
                cell.media_digests() == words.as_slice()
                    && p.adapter.is_live_for_continue_for(seq)
                    && p.adapter.request_cache_salt_for(seq) == Some(self.turn_salt.get())
            }
            None => {
                self.conv.reuses(self.turn_salt.get())
                    && self.conv.seq().trunk().media_digests() == words.as_slice()
            }
        }
    }

    fn template_history_comparison_tokens<'a>(
        &self,
        tokens: &'a [u32],
    ) -> std::borrow::Cow<'a, [u32]> {
        let (is_media, media_len, history): (bool, usize, &[u32]) = match &self.paged {
            Some(p) => match p.owners.active().and_then(|seq| p.owners.get(seq)) {
                Some(cell) if cell.is_media() => (true, cell.media_prompt_len(), &p.saved),
                _ => (false, 0, &[]),
            },
            None => {
                let trunk = self.conv.seq().trunk();
                if trunk.is_media() {
                    (true, trunk.media_prompt_len(), self.conv.history())
                } else {
                    (false, 0, &[])
                }
            }
        };
        let positions: Vec<(u32, u64)> = if !is_media {
            Vec::new()
        } else {
            history
                .iter()
                .take(media_len)
                .enumerate()
                .filter(|(_, t)| **t == super::engram::IMAGE_TOKEN)
                .map(|(i, _)| (i as u32, 0))
                .collect()
        };
        crate::engine::cache::collapse_cached_media_placeholder_runs(
            tokens,
            super::engram::IMAGE_TOKEN,
            &positions,
        )
    }
}

impl MtpBackend for Inner {
    type MtpDecode<'a>
        = spec::Stepper<'a>
    where
        Self: 'a;

    fn begin_mtp_decode(&mut self, _setup: &MtpTurnSetup<'_>) -> Result<spec::Stepper<'_>> {
        if self.paged.is_some() {
            return spec::Stepper::paged(self);
        }
        let mtp = self
            .drafter
            .as_mtp()
            .ok_or_else(|| bad("an MTP turn without the MTP layer"))?;
        spec::Stepper::begin(&self.store.model, mtp, self.conv.seq_mut())
    }
}

/// An empty sequence of the admitted context, with a draft when the MTP
/// layer is loaded.
fn new_seq(store: &Store, mtp: Option<&MtpLayer>) -> Result<Lagged> {
    let trunk = store.model.new_session(store.ctx)?;
    Ok(Lagged::new(trunk, mtp.map(|m| m.new_draft(store.ctx))))
}

/// A new sequence holding the stored `state` of `tokens`, its blocks read
/// from `runs`.
fn filled_seq(
    store: &Store,
    mtp: Option<&MtpLayer>,
    tokens: &[u32],
    state: &PrefixState,
    runs: &mut BlockRuns<'_>,
) -> Result<Lagged> {
    let mut seq = new_seq(store, mtp)?;
    seq.fill(tokens, state, runs)?;
    Ok(seq)
}

#[napi(object)]
#[derive(Default)]
pub struct HyV4FlashLoadOptions {
    /// Optional explicit external DFly2 speculative drafter directory.
    /// Strict: fails hard on load, validation, or memory-fit error; pass
    /// `"none"` / `"off"` / `""` to disable DFly2 (native `MLX_HY4_MTP` is
    /// unaffected unless `MLX_HY4_MTP=0`).
    pub draft_model_path: Option<String>,
    /// Optional auto-discovered external DFly2 companion directory candidate
    /// from the host `modelsDir`, tried with soft fallback to sibling DFly2,
    /// native MTP, or pure AR on load/validation/memory-fit error. Ignored
    /// when `draftModelPath` is set or `autoLoadDraft === false`.
    pub auto_draft_model_path: Option<String>,
    /// Auto-discover a colocated `<modelDir>/draft/`, external, or sibling
    /// `hy4-flash-dfly2-b6/` DFly2 companion when `draftModelPath` is unset
    /// (default `true`). Does not disable native `MLX_HY4_MTP`.
    pub auto_load_draft: Option<bool>,
    /// Context token limit (`--max-context`): the admission budgets for at
    /// most this many tokens (and at most 262,144).
    pub max_context_tokens: Option<i64>,
    /// The Metal memory budget (`--max-memory`): every admission, at load
    /// and at each turn, sizes the expert cache within it, and the memory
    /// governor's limit for this model is it.
    pub max_memory_bytes: Option<i64>,
    /// SSD cache for the stored states (`--max-cache-disk`): `'auto'` (the
    /// default: up to 32 GiB, a quarter of the volume's room), a byte count,
    /// or `'0'`, which turns the SSD cache off.
    pub cache_disk: Option<String>,
    /// The paged KV disk cache switch every family shares (`--no-persist-cache`):
    /// keep the stored states on SSD across restarts in a directory of the
    /// model's own under `cacheDir`; off, the cache is temporary: a directory
    /// under the temp root that takes copies only while memory drops states,
    /// removed at the stop. Unset ⇒ `MLX_PERSIST_PAGED_CACHE`, else off.
    pub persist_paged_cache: Option<bool>,
    /// The persistent cache's root (`--cache-dir`), default
    /// `~/.cache/mlx-node/prefix-cache`; needs `persistPagedCache`.
    pub cache_dir: Option<String>,
}

/// The last saved turn of the session (prompt and output ids).
#[napi(object)]
pub struct HyV4FlashTurnTokenIds {
    /// The rendered prompt the turn was given (whole conversation).
    pub prompt_ids: Vec<u32>,
    /// The generated ids, the stop token included when one ended the turn.
    pub output_ids: Vec<u32>,
}

#[napi(object)]
#[derive(Clone, Debug, PartialEq)]
pub struct HyV4FlashContextLimits {
    /// The context the load's admission budgets for.
    pub effective_window_tokens: u32,
    pub trained_window_tokens: u32,
    /// Rows of one prefill chunk.
    pub prefill_chunk_tokens: u32,
    /// The model's `modelId` in `memoryGovernorStatus().scheduler`; a
    /// flat-mode load does not register.
    pub governor_model_id: Option<f64>,
}

/// The load-time and latest per-turn admission, and the expert bank.
#[napi(object)]
pub struct HyV4FlashResidencyInfo {
    /// Where the routed experts live: zero-copy file-backed mmap, anonymous
    /// full-expert direct banks, or partial streamed cache banks.
    #[napi(ts_type = "'mmap' | 'direct' | 'streamed'")]
    pub residency: String,
    pub dense_bytes: f64,
    pub physical_bytes: Option<f64>,
    /// Other processes' (and other models') bytes at the last admission.
    pub others_bytes: Option<f64>,
    /// Fixed working set: dense, staging, KV and compute at the context
    /// limit, I/O buffers, driver and MLX pool reserves.
    pub fixed_bytes: Option<f64>,
    /// Expert cache slots of both classes.
    pub expert_cache_slots: u32,
    /// Total routed experts across all trunk MoE layers.
    pub total_expert_slots: u32,
    /// Expert cache slots per class (Q6_K down, Q4_K down).
    pub expert_cache_slots_by_class: Vec<u32>,
    pub expert_cache_bytes: Option<f64>,
    pub staging_layers: Option<u32>,
    /// Bounded wired-limit request of each turn (`fixed + cache`).
    pub wired_limit_bytes: Option<f64>,
    /// Bank pages still resident after the last turn made the bank volatile;
    /// non-zero while another live wired lease keeps them wired.
    pub bank_resident_after_turn_bytes: f64,
    pub bank_switches: u32,
    pub in_turn: bool,
    /// Routed expert uses since load served without a read (cache hits and
    /// still-valid staging copies), and the experts read into slots.
    pub slot_hits: f64,
    pub slot_misses: f64,
    /// Expert fill bytes read from the GGUF shards since load (excluding Engram
    /// rows, reported separately in `engram_bytes_read`); the page cache may
    /// serve part of them.
    pub checkpoint_bytes_read: f64,
    pub engram_bytes_read: f64,
    /// Stored prefix states with a RAM copy, and their bytes.
    pub prefix_states: f64,
    pub prefix_state_bytes: f64,
    /// States published since load, and turns that resumed from one.
    pub prefix_published: f64,
    pub prefix_restored: f64,
    /// The stored states' disk tier is open and takes writes.
    pub prefix_disk_enabled: bool,
    /// States waiting for their disk write, the one in flight included.
    pub prefix_disk_waiting: f64,
    /// States written whose whole chain is on disk.
    pub prefix_disk_durable: f64,
    /// Waiting states not written: their conversation went on.
    pub prefix_disk_unneeded: f64,
    /// States not written or dropped (chain incomplete, room, a failed
    /// write, a closed cache), and copies the writer refused.
    pub prefix_disk_refused: f64,
    /// Turns that resumed from a state read back from disk.
    pub prefix_disk_restored: f64,
    /// States a persistent cache took back at load: on disk only until a
    /// turn reads one back.
    pub prefix_disk_adopted: f64,
    /// States removed from disk: their chain was not there.
    pub prefix_disk_dropped_chain: f64,
    /// Block and segment copies waiting for the writer.
    pub prefix_disk_owed_blocks: f64,
    /// Bytes of states written.
    pub prefix_disk_state_bytes_written: f64,
    /// Paged mode: decode and verify waves since load.
    pub decode_waves: f64,
    /// Waves by rows: `[i]` counts the waves of `i + 1` rows, the last
    /// entry also every wider wave.
    pub wave_rows: Vec<f64>,
    /// Distinct experts per layer step of the waves, summed, and the rows
    /// times the routed experts each row picks: their ratio is the share
    /// of picks the lanes shared.
    pub union_experts: f64,
    pub row_experts: f64,
    /// Wave rows kept (one emitted token each).
    pub wave_tokens: f64,
    /// Expert bytes the waves read per kept row.
    pub miss_bytes_per_token: f64,
    /// `[n - 1]`: the share of expert uses served without a read in waves
    /// of `n` owners.
    pub hit_rate_by_lanes: Vec<f64>,
    /// Host syncs (evals and router reads) per wave.
    pub evals_per_wave: f64,
    /// Milliseconds of prefill slices run while another scheduled turn was open.
    pub prefill_chunk_stall_ms: f64,
    /// Active speculative drafter (`"dfly2-b6"`, `"mtp"`, or undefined when none).
    pub draft_kind: Option<String>,
    /// Resident bytes of the active drafter plus draft LM head, or undefined when none.
    pub draft_bytes: Option<i64>,
}

/// The model thread's state: the flat whole-turn backend or the shared
/// scheduler over the paged mode.
enum Engine {
    Flat(Box<Inner>),
    Paged(Box<HybridSchedulerState<Inner>>),
}

/// Hy4-flash (GGUF `hy_v4_flash`) with SSD-streamed routed experts and
/// optional companion `mmproj-*.gguf` vision tower: chat on one owned model
/// thread. Sequences of different cache owners run together on the shared
/// scheduler over a paged pool, unless `MLX_SERVE_FORCE_SERIAL=1` at load
/// keeps one whole turn at a time.
#[napi]
pub struct HyV4FlashModel {
    thread: ModelThread<ModelCommand>,
    limits: HyV4FlashContextLimits,
    dense_bytes: u64,
    residency: Arc<Mutex<Residency>>,
    paged: bool,
    lanes: usize,
    /// Weak: the tier goes with the model thread's state.
    closer: Option<std::sync::Weak<Closer>>,
    state_tier: TierHandle,
    telemetry: Arc<Telemetry>,
    warmup: Option<WarmupReport>,
    vision_cfg: Option<Arc<super::vision::Hy4VisionConfig>>,
}

/// Async libuv task backing [`HyV4FlashModel::expanded_prompt_token_count`].
///
/// Header-only token count planning runs synchronously on the JS thread while
/// `Uint32Array` / `Uint8Array` views are immutably borrowed (zero copies,
/// zero off-thread JS-buffer data races) and resolves via `Promise<number>`.
pub struct ExpandedPromptTokenCountTask {
    result: Option<Result<u32>>,
}

impl napi::Task for ExpandedPromptTokenCountTask {
    type Output = u32;
    type JsValue = u32;

    fn compute(&mut self) -> Result<Self::Output> {
        self.result
            .take()
            .unwrap_or_else(|| Err(bad("expandedPromptTokenCount task polled twice")))
    }

    fn resolve(&mut self, _env: napi::Env, output: Self::Output) -> Result<Self::JsValue> {
        Ok(output)
    }
}

#[napi]
impl HyV4FlashModel {
    /// `model_path`: any shard of the split GGUF, its directory, or a
    /// single-file GGUF.
    #[napi]
    pub async fn load(model_path: String, options: Option<HyV4FlashLoadOptions>) -> Result<Self> {
        let progress = crate::engine::load_progress::begin(&model_path);
        let cell = progress.cell();
        let options = options.unwrap_or_default();
        let max_context =
            crate::nn::rope_scaling::max_context_option(LABEL, options.max_context_tokens)?
                .map(|t| t as usize);
        let max_memory =
            crate::models::qwen3_5::load_plan::max_memory_option(LABEL, options.max_memory_bytes)?;
        let env = std::env::var(crate::cold_tier::PERSIST_PAGED_CACHE_ENV).ok();
        let (tier, disk) = persist::disk_plan(
            LABEL,
            options.cache_disk.as_deref(),
            options.persist_paged_cache,
            options.cache_dir.clone(),
            env.as_deref(),
        )?;
        let draft_req = DraftRequest::from_options(
            options.draft_model_path.as_deref(),
            options.auto_draft_model_path,
            options.auto_load_draft,
        );
        let residency = Arc::new(Mutex::new(Residency::default()));
        let shared = Arc::clone(&residency);
        let serial = HybridSchedulerState::<Inner>::force_serial();
        let (thread, ready) = ModelThread::spawn_with_scheduler(
            move || {
                let tier = disk.then_some(&tier);
                let (inner, held) = Inner::open_with_draft(
                    Path::new(&model_path),
                    max_context,
                    max_memory,
                    shared,
                    serial,
                    tier,
                    draft_req,
                )?;
                let s = &inner.store;
                let governor = inner.paged.as_ref().map(|p| p.governor.model_id());
                let limits = HyV4FlashContextLimits {
                    effective_window_tokens: u32::try_from(s.ctx).unwrap_or(u32::MAX),
                    trained_window_tokens: u32::try_from(s.model.cfg().context_length)
                        .unwrap_or(u32::MAX),
                    prefill_chunk_tokens: u32::try_from(s.chunk).unwrap_or(u32::MAX),
                    governor_model_id: governor.map(|id| id as f64),
                };
                let dense = s.dense_bytes;
                let lanes = inner.paged.as_ref().map(|p| p.lanes);
                let tier_disk = held.as_ref().or(inner.disk());
                let closer = tier_disk.map(Disk::closer);
                let state_tier = tier_disk.map(Disk::tier_handle).unwrap_or_default();
                let telemetry = Arc::clone(&inner.telemetry);
                let vision_cfg = inner.vision.config().cloned().map(Arc::new);
                let (engine, warmup) = match lanes {
                    Some(_) => {
                        let (mut state, warmup) = crate::engine::warmup::serving_scheduler_minimal(
                            inner,
                            &cell,
                            true,
                            HY4_WARMUP_SLICE_ROWS,
                        )?;
                        state.inner.store.wait_direct_fill()?;
                        sched::serve(&mut state.inner, held);
                        (Engine::Paged(Box::new(state)), warmup)
                    }
                    None => {
                        inner.store.wait_direct_fill()?;
                        (Engine::Flat(Box::new(inner)), None)
                    }
                };
                Ok((
                    engine,
                    (
                        limits, dense, lanes, closer, state_tier, telemetry, warmup, governor,
                        vision_cfg,
                    ),
                ))
            },
            |engine: &mut Engine, rx| match engine {
                Engine::Paged(state) => state.drive(rx),
                Engine::Flat(inner) => match rx.blocking_recv() {
                    Some(ModelCommand::MemoryControl) => {
                        inner.flat_tick();
                        LoopControl::Continue
                    }
                    Some(cmd) => {
                        handle_model_command(&mut **inner, cmd);
                        LoopControl::Continue
                    }
                    None => LoopControl::Break,
                },
            },
        );
        let (limits, dense, lanes, closer, state_tier, telemetry, warmup, governor, vision_cfg) =
            ready
                .await
                .map_err(|e| Error::from_reason(e.to_string()))??;
        drop(progress);
        if let (Some(sender), Some(model)) = (thread.cmd_sender(), governor) {
            crate::engine::model_command::register_memory_waker(model, &sender);
        }
        if let (Some(sender), Some(c)) = (
            thread.cmd_sender(),
            closer.as_ref().and_then(std::sync::Weak::upgrade),
        ) {
            let sender = sender.downgrade();
            c.set_wake(Arc::new(move || {
                if let Some(sender) = sender.upgrade() {
                    let _ = sender.send(ModelCommand::MemoryControl);
                }
            }));
        }
        Ok(Self {
            thread,
            limits,
            dense_bytes: dense,
            residency,
            paged: lanes.is_some(),
            lanes: lanes.unwrap_or(1),
            closer,
            state_tier,
            telemetry,
            warmup,
            vision_cfg,
        })
    }

    /// What the load's warm-up did; `null` for a flat-mode load, which runs
    /// none.
    #[napi(getter)]
    pub fn warmup(&self) -> Option<WarmupReport> {
        self.warmup.clone()
    }

    /// Closes the stored states' SSD cache at a clean stop: on a persistent
    /// cache it asks the model thread to write the waiting states, the
    /// newest first, then drains every copy, until `deadlineMs`
    /// (milliseconds on `Date.now()`'s clock, so models closed in turn share
    /// one deadline); a temporary cache is removed. The model thread gets
    /// all of the time but the last second (at most half of it). The cache
    /// takes no write and removes nothing afterwards. Resolves true only
    /// when no state was left waiting and every copy and write landed by
    /// the deadline; true without a cache, or after `dispose`, which closed
    /// it. A call while another close runs gets that close's outcome.
    #[napi]
    pub async fn close_cache(&self, deadline_ms: f64) -> Result<bool> {
        let Some(closer) = self.closer.as_ref().and_then(std::sync::Weak::upgrade) else {
            return Ok(true);
        };
        let deadline = crate::models::qwen3_5::dflash2_state::disk::instant_at(deadline_ms);
        napi::bindgen_prelude::spawn_blocking(move || closer.close(deadline))
            .await
            .map_err(|e| Error::from_reason(format!("{LABEL} closeCache: {e}")))
    }

    /// The stored states' SSD cache: `'persistent'` or `'temp'` while it is
    /// open, `'off'` without one, after `closeCache`, and once a write failed
    /// for anything but room (it takes no write after).
    #[napi(ts_return_type = "'persistent' | 'temp' | 'off'")]
    pub fn state_tier_mode(&self) -> String {
        match self.telemetry.mode(&self.state_tier) {
            1 => "persistent",
            2 => "temp",
            _ => "off",
        }
        .to_string()
    }

    /// The directory name of the stored states' open persistent SSD cache
    /// under its cache root, read from the cache itself; null without one,
    /// for a temporary cache, and after `closeCache` or `dispose`.
    #[napi]
    pub fn state_tier_namespace(&self) -> Option<String> {
        self.state_tier.namespace()
    }

    /// Frees the weights, the bank and the sequence now: the model thread
    /// drops them and exits; every later call fails.
    #[napi]
    pub async fn dispose(&self) -> Result<()> {
        self.thread.dispose().await
    }

    #[napi]
    pub fn context_limits(&self) -> HyV4FlashContextLimits {
        self.limits.clone()
    }

    /// 1 under `MLX_SERVE_FORCE_SERIAL` (read per call) or in flat mode,
    /// else the scheduler's lanes.
    #[napi]
    pub fn max_concurrent_sequences(&self) -> u32 {
        sched::napi_concurrency(HybridSchedulerState::<Inner>::force_serial(), self.lanes)
    }

    /// Whether the load runs in paged mode (fixed at load).
    #[napi]
    pub fn has_block_paged_cache(&self) -> bool {
        self.paged
    }

    /// Whether a validated companion `mmproj-*.gguf` vision tower is attached.
    #[napi]
    pub fn supports_images(&self) -> bool {
        self.vision_cfg.is_some()
    }

    /// Header-only expanded token count for a multimodal prompt (zero image
    /// body copies, zero off-thread JS-buffer borrows, zero SHA hashing, zero
    /// pixel decode, zero ViT load).
    #[napi(ts_return_type = "Promise<number>")]
    pub fn expanded_prompt_token_count(
        &self,
        prompt_tokens: napi::bindgen_prelude::Uint32Array,
        messages: Vec<crate::tokenizer::ChatMessage>,
    ) -> napi::bindgen_prelude::AsyncTask<ExpandedPromptTokenCountTask> {
        let result = super::media::expanded_prompt_token_count_from_messages(
            prompt_tokens.as_ref(),
            &messages,
            self.vision_cfg.as_deref(),
        );
        napi::bindgen_prelude::AsyncTask::new(ExpandedPromptTokenCountTask {
            result: Some(result),
        })
    }

    /// Prompt and generated ids of the last completed turn, if any.
    #[napi]
    pub fn last_turn_token_ids(&self) -> Option<HyV4FlashTurnTokenIds> {
        let r = self
            .residency
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        r.turn_ids.as_ref().map(|(p, o)| HyV4FlashTurnTokenIds {
            prompt_ids: p.clone(),
            output_ids: o.clone(),
        })
    }

    #[napi]
    pub fn residency_info(&self) -> HyV4FlashResidencyInfo {
        let r = self
            .residency
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let a = r.admission;
        let slots = r.cache_slots;
        let (c, w, t) = (&r.counters, &r.waves, &*self.telemetry);
        let load = |n: &std::sync::atomic::AtomicU64| n.load(Ordering::Relaxed) as f64;
        HyV4FlashResidencyInfo {
            residency: if r.residency.is_empty() {
                "streamed".to_string()
            } else {
                r.residency.to_string()
            },
            dense_bytes: self.dense_bytes as f64,
            physical_bytes: a.map(|a| a.physical as f64),
            others_bytes: a.map(|a| a.others as f64),
            fixed_bytes: a.map(|a| a.fixed as f64),
            expert_cache_slots: u32::try_from(slots[0] + slots[1]).unwrap_or(u32::MAX),
            total_expert_slots: u32::try_from(r.total_expert_slots).unwrap_or(u32::MAX),
            expert_cache_slots_by_class: slots
                .iter()
                .map(|&n| u32::try_from(n).unwrap_or(u32::MAX))
                .collect(),
            expert_cache_bytes: r.expert_cache_bytes.map(|b| b as f64),
            staging_layers: r.staging_layers,
            wired_limit_bytes: r.wired_limit_bytes.map(|b| b as f64),
            bank_resident_after_turn_bytes: r.bank_resident as f64,
            bank_switches: r.switches,
            in_turn: r.in_turn,
            slot_hits: c.uses.saturating_sub(c.fill_slots) as f64,
            slot_misses: c.fill_slots as f64,
            checkpoint_bytes_read: c.fill_bytes as f64,
            engram_bytes_read: c.engram_bytes as f64,
            prefix_states: r.prefix[0] as f64,
            prefix_state_bytes: r.prefix[1] as f64,
            prefix_published: r.prefix[2] as f64,
            prefix_restored: r.prefix[3] as f64,
            prefix_disk_enabled: t.mode(&self.state_tier) != 0,
            prefix_disk_waiting: load(&t.waiting),
            prefix_disk_durable: load(&t.durable),
            prefix_disk_unneeded: load(&t.unneeded),
            prefix_disk_refused: load(&t.refused),
            prefix_disk_restored: load(&t.disk_restored),
            prefix_disk_adopted: load(&t.adopted),
            prefix_disk_dropped_chain: load(&t.dropped_chain),
            prefix_disk_owed_blocks: load(&t.owed),
            prefix_disk_state_bytes_written: load(&t.state_bytes_written),
            decode_waves: w.decode as f64,
            wave_rows: w.rows.iter().map(|&n| n as f64).collect(),
            union_experts: w.union_experts as f64,
            row_experts: w.row_experts as f64,
            wave_tokens: w.tokens as f64,
            miss_bytes_per_token: w.miss_bytes_per_token(),
            hit_rate_by_lanes: w.hit_rate_by_lanes().to_vec(),
            evals_per_wave: w.evals_per_wave(),
            prefill_chunk_stall_ms: w.prefill_stall_ns as f64 * 1e-6,
            draft_kind: r.draft_kind.clone(),
            draft_bytes: r.draft_bytes.map(|b| i64::try_from(b).unwrap_or(i64::MAX)),
        }
    }
}

crate::models::chat_napi::chat_napi_surface! {
    class: HyV4FlashModel,
    thread_cmd: crate::engine::model_command::ModelCommand,
    thread: direct,
    image_guard: none,
    ts_stream_start: "messages: ChatMessage[], config: ChatConfig | null, callback: (err: Error | null, chunk: ChatStreamChunk) => void",
    ts_stream_continue: "messages: ChatMessage[], config: ChatConfig | null, callback: (err: Error | null, chunk: ChatStreamChunk) => void",
    ts_stream_continue_tool: "messages: ChatMessage[], config: ChatConfig | null, callback: (err: Error | null, chunk: ChatStreamChunk) => void",
}
