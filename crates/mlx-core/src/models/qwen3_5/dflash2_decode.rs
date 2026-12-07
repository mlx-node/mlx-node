//! DFlash2 whole-turn integration for dense Qwen3.8.

use napi::bindgen_prelude::*;

use crate::array::{DType, MxArray};
use crate::engine::backend::{
    DsparkBackend, DsparkProposal, DsparkStepper, DsparkTreeGreedyResult, DsparkVerifyOutput,
};
use crate::engine::dspark_timeline::{self as timeline, Mark};
use crate::engine::memory_plan::EXTENT_TARGET_BYTES;

use super::dflash2::DFlash2ContextCache;
use super::dflash2_turn::{DFlash2Target, DFlash2TurnState};
use super::gdn_blob::GdnStateBlobs;
use super::model::{PREFILL_STEP_SIZE, Qwen35Inner};

/// Exact full-block snapshot (`linear` GDN + optional 4-bit `DraftContextWindow`)
/// captured during decode so a VLM turn can publish an `Ordinary` image-keyed
/// state covering `prompt + reply` full blocks at turn end.
pub struct TurnEndBoundarySnapshot {
    pub depth: usize,
    pub linear: Vec<super::layer_cache::Qwen3_5LayerCache>,
    pub window: Option<super::draft_context::DraftContextWindow>,
}

/// Tracks block-boundary crossings during a DFlash2 VLM decode turn.
pub struct DecodeBoundaryTracker {
    pub block_size: usize,
    pub committed_len: usize,
    pub lane_window: super::draft_context::DraftContextWindow,
    pub latest: Option<TurnEndBoundarySnapshot>,
}

pub struct Qwen35DFlash2Stepper<'a> {
    pub inner: &'a mut Qwen35Inner,
    pub context: DFlash2ContextCache,
    next_position: i32,
    tap_layers: Vec<usize>,
    pub tape: Option<Vec<Option<super::gated_delta_net::GdnLayerTape>>>,
    pub tapped: Option<Vec<MxArray>>,
    verified_ids: Option<Vec<u32>>,
    verified_device_ids: Option<MxArray>,
    /// The lane's two GDN cells and pending tape: each verify folds the
    /// last commit's retained rows, each commit swaps parity. Lent to the
    /// target across the verify's claim ([`lend_lane`]).
    pub gdn_blobs: Option<GdnStateBlobs>,
    flat_snapshot: Option<super::layer_cache::Qwen35FlatSnapshot>,
    /// CUDA flat-verify deferred GDN fold slots (one per layer). `Some` when
    /// `eager_flat && cuda_ops_available()` and every linear layer satisfies
    /// `mlx_gdn_fused_step_deferred_cuda`'s contract; each cycle's commit
    /// records `(tape, keep)` here so the next verify folds it in-register
    /// instead of launching a separate 48-layer replay pass on commit.
    cuda_pending_gdn: Option<Vec<Option<super::layer_cache::CudaPendingGdn>>>,
    eager_flat: bool,
    tree_enabled: bool,
    tree_max_nodes: usize,
    lookup_enabled: bool,
    lookup_index: super::verify_tree::LookupIndex,
    lookup_acceptance: super::verify_tree::LookupAcceptance,
    verify_budget: super::verify_tree::VerifyBudget,
    last_tree_is_chain: bool,
    last_tree_len: usize,
    verify_confidence: Option<MxArray>,
    pub verify_row_budget: Option<MxArray>,
    boundary_tracker: Option<DecodeBoundaryTracker>,
    pub paged: PagedVerifyLane,
}

// FC+merged-KV costs cross over between retained heights 6 and 7 on MoE.
pub fn prefer_full_width_context(keep: usize) -> bool {
    (7..=8).contains(&keep)
}

/// A DFlash2 lane's two GDN cells with their pending rows.
pub struct DFlash2Lane {
    gdn: GdnStateBlobs,
}

/// Splash `Runtime::suspend` → `QwenStateStorage::releaseLane`: across a
/// verify's claim the lane sits on the target, so the vacate of a suspend
/// drops its GDN cells and gives its draft ring to the idle lane before the
/// wait and the replay. Returns the cells and the ring, `empty` in its place.
pub fn lend_lane(
    gdn: &mut Option<GdnStateBlobs>,
    ring: &mut DFlash2ContextCache,
    empty: DFlash2ContextCache,
) -> (Option<DFlash2Lane>, DFlash2ContextCache) {
    #[cfg(any(test, feature = "test-hooks"))]
    lane_probe::record(gdn.as_ref(), ring);
    let ring = std::mem::replace(ring, empty);
    (gdn.take().map(|gdn| DFlash2Lane { gdn }), ring)
}

/// The cells and the ring the claim left on the target, when no suspend
/// took them.
pub fn reclaim_lane(
    lent: Option<DFlash2Lane>,
    ring: Option<DFlash2ContextCache>,
    gdn: &mut Option<GdnStateBlobs>,
    context: &mut DFlash2ContextCache,
) {
    if let Some(lane) = lent {
        *gdn = Some(lane.gdn);
    }
    if let Some(ring) = ring {
        *context = ring;
    }
}

pub fn missing_cells() -> Error {
    Error::from_reason("DFlash2 lane has no GDN cells")
}

/// A verify failure the next paged verify reports after its claim, as MLX
/// reports a failed command at the accept's wait.
#[cfg(any(test, feature = "test-hooks"))]
#[doc(hidden)]
pub mod verify_fault {
    use std::cell::RefCell;

    thread_local! {
        static NEXT: RefCell<Option<String>> = const { RefCell::new(None) };
    }

    #[cfg_attr(all(test, not(feature = "test-hooks")), allow(dead_code))]
    pub fn set(reason: &str) {
        NEXT.with(|next| *next.borrow_mut() = Some(reason.to_string()));
    }

    pub fn take() -> Option<String> {
        NEXT.with(|next| next.borrow_mut().take())
    }
}

#[cfg(any(test, feature = "test-hooks"))]
#[cfg_attr(all(test, not(feature = "test-hooks")), allow(private_interfaces))]
#[doc(hidden)]
pub mod lane_probe {
    use std::cell::RefCell;
    use std::sync::{Arc, Weak};

    use crate::array::{MxArray, MxHandle};
    use crate::models::qwen3_5::dflash2::DFlash2ContextCache;
    use crate::models::qwen3_5::gdn_blob::GdnStateBlobs;

    type Weaks = Vec<Weak<MxHandle>>;

    thread_local! {
        static LENT: RefCell<(Weaks, Weaks)> = const { RefCell::new((Vec::new(), Vec::new())) };
    }

    fn weak(arrays: &[&MxArray]) -> Weaks {
        arrays
            .iter()
            .map(|array| Arc::downgrade(&array.handle))
            .collect()
    }

    /// The GDN cells and the draft ring the last verify lent.
    pub fn record(gdn: Option<&GdnStateBlobs>, ring: &DFlash2ContextCache) {
        let cells = gdn.map_or_else(Vec::new, |gdn| weak(&gdn.lane_arrays()));
        let mut arrays = Vec::new();
        ring.collect_arrays(&mut arrays);
        let ring = weak(&arrays);
        LENT.with(|lent| *lent.borrow_mut() = (cells, ring));
    }

    /// (recorded, still held), for the cells and for the ring.
    #[cfg_attr(all(test, not(feature = "test-hooks")), allow(dead_code))]
    pub fn held() -> ((usize, usize), (usize, usize)) {
        let count = |weaks: &Weaks| {
            let alive = weaks.iter().filter(|weak| weak.strong_count() > 0).count();
            (weaks.len(), alive)
        };
        LENT.with(|lent| {
            let lent = lent.borrow();
            (count(&lent.0), count(&lent.1))
        })
    }
}

/// The stepper's verify on the paged pool: one 8-row graph per cycle (Splash
/// `Runtime::decodeAsync`), the rows booked before the write, rolled back
/// past the keep after it.
pub struct PagedVerifyLane {
    pub seq: u32,
    pub context_window: u32,
    pub open_cycle: Option<crate::engine::spec_paged::VerifyTicket>,
    /// The cycle's whole draft: the proposals past the driver's cap are the
    /// verify's tail rows.
    pub drafted: Option<DraftedProposals>,
    pub _decode_limit: crate::cache_limit::DecodeCacheLimitGuard,
}

pub enum DraftedProposals {
    Host(Vec<u32>),
    Device(MxArray),
}

impl DraftedProposals {
    pub fn host(self) -> Result<Vec<u32>> {
        match self {
            Self::Host(ids) => Ok(ids),
            Self::Device(ids) => Ok(ids.to_int32()?.iter().map(|&id| id as u32).collect()),
        }
    }
}

/// The 8 verify ids: `ids` (anchor + the driver's proposals) then the rest of
/// the cycle's draft.
pub fn full_verify_ids(ids: &[u32], drafted: &[u32]) -> Result<Vec<u32>> {
    use super::dflash2::DFLASH2_VERIFY_ROWS;
    let proposals = ids.len().saturating_sub(1);
    if ids.is_empty() || ids.len() > DFLASH2_VERIFY_ROWS || drafted.len() + 1 < DFLASH2_VERIFY_ROWS
    {
        return Err(Error::from_reason(format!(
            "DFlash2 verify of {} ids over a draft of {}",
            ids.len(),
            drafted.len()
        )));
    }
    let mut full = ids.to_vec();
    full.extend_from_slice(&drafted[proposals..DFLASH2_VERIFY_ROWS - 1]);
    Ok(full)
}

/// [`full_verify_ids`] on the device: the driver's `[1+L]` ids then the rest
/// of the cycle's device draft.
pub fn full_device_verify_ids(ids: &MxArray, drafted: &MxArray) -> Result<MxArray> {
    use super::dflash2::DFLASH2_VERIFY_ROWS;
    let rows = if ids.ndim()? == 1 {
        ids.shape_at(0)?
    } else {
        -1
    };
    let drafted_rows = if drafted.ndim()? == 1 {
        drafted.shape_at(0)?
    } else {
        -1
    };
    let verify_rows = DFLASH2_VERIFY_ROWS as i64;
    if rows < 1 || rows > verify_rows || drafted_rows + 1 < verify_rows {
        return Err(Error::from_reason(format!(
            "DFlash2 verify of {rows} device ids over a device draft of {drafted_rows}"
        )));
    }
    if rows == verify_rows {
        return Ok(ids.clone());
    }
    let tail = drafted.slice_axis(0, rows - 1, verify_rows - 1)?;
    MxArray::concatenate(ids, &tail, 0)
}

/// What a cycle's verify embeds.
enum VerifyIds<'a> {
    Host(&'a [u32]),
    /// The driver's `[1+L]` device ids over the cycle's device draft.
    Device(&'a MxArray),
}

/// The 8 verify rows of one cycle, as built.
enum CycleInput {
    Host {
        ids: Vec<u32>,
        full: Vec<u32>,
    },
    Device {
        ids: MxArray,
        drafted: MxArray,
        full: MxArray,
    },
}

#[cfg(any(test, feature = "test-hooks"))]
#[doc(hidden)]
pub mod verify_order {
    use std::cell::Cell;

    thread_local! {
        /// The verify reads device ids back before its graph build (no
        /// overlap), the reference of the overlap tests.
        pub static READ_BACK_FIRST: Cell<bool> = const { Cell::new(false) };
    }
}

/// Blocks one growth adds to a runway paged pool: the whole blocks nearest
/// Splash's extent target, at least one.
pub fn runway_pool_extent_blocks(bytes_per_block: u64) -> u32 {
    let bytes_per_block = bytes_per_block.max(1);
    ((EXTENT_TARGET_BYTES + bytes_per_block / 2) / bytes_per_block).clamp(1, u64::from(u32::MAX))
        as u32
}

/// Per-cycle short-lived allocations of one DFlash2 verify cycle. Feeds
/// `cache_limit::decode_cache_limit` with [`Self::total`].
pub struct DFlash2CycleTransient {
    /// Logits, GDN tapes and one layer's scratch set: geometry-only.
    pub core_bytes: u64,
    /// Two-pass attention partials: grows with context length; one set per
    /// full-attention layer can be in flight at once. Zero below the
    /// two-pass threshold.
    pub partials_bytes: u64,
}

impl DFlash2CycleTransient {
    pub fn total(&self) -> u64 {
        self.core_bytes.saturating_add(self.partials_bytes)
    }
}

/// First-order estimate of the short-lived bytes one DFlash2 verify cycle
/// allocates and frees, used to size the decode-time allocator cache
/// ceiling. `context_rows` is the turn's upper bound on attended keys
/// (the rows the target KV holds).
///
/// A cycle runs the target over `rows = block_size + 1` tokens — the anchor
/// plus the draft's `block_size` proposals (the loaded `block_size` is the
/// checkpoint's minus one, see `DFlash2Model::load`) — and keeps these
/// transient outputs alive until commit:
///
/// ```text
/// logits   = rows × vocab × 4 B × 2        f32 full-span logits + the
///                                           penalty/argmax copy
/// tapes    = layers × rows × (hidden        bf16 residual tap and the GDN
///            + conv_dim + 2·k_heads·k_dim    (q, k, v, qkv-window) tape kept
///            + v_heads·v_dim) × 2 B          per layer for the rollback replay
/// scratch  = rows × 3 × (hidden             one layer's attention/MLP
///            + intermediate) × 2 B           intermediates; identical sizes
///                                           are reused layer to layer, so
///                                           only one set is ever cached
/// partials = fa_layers × heads × rows        two-pass SDPA stage-1 output
///            × partitions × head_dim × 2 B   (`segmented_sdpa` / MLX vector
///                                           SDPA); only when the context is
///                                           long enough for two-pass (≥ 4096
///                                           keys), with partitions ≈ one per
///                                           64 keys clamped to [32, 1024]
///                                           (the tile kernel's count; the
///                                           vector kernel's 128/256/512 steps
///                                           sit at or below it)
/// ```
///
/// Weights and KV caches are resident (never freed per cycle) and are
/// deliberately excluded; the per-layer GDN recurrent state is re-allocated
/// each cycle but layer `i`'s freed state is reused by layer `i + 1`, so it
/// behaves like scratch and is not counted separately. Qwen3.8-27B (8 rows)
/// at a 1 K prompt: ≈ 15 + 25 + 1 MiB, no partials → `decode_cache_limit`'s
/// 128 MiB floor wins; at a 6 K prompt (6347 keys): + 16 × 24 × 8 × 128 ×
/// 256 × 2 B = 192 MiB of partials → 466 MiB cap (logged in production),
/// above the 340 MiB the unbounded pool holds there (see
/// `decode_cache_limit` for why that is intended).
pub fn dflash2_cycle_transient(
    config: &super::config::Qwen3_5Config,
    block_size: usize,
    context_rows: u64,
) -> DFlash2CycleTransient {
    let dim = |v: i32| v.max(0) as u64;
    let rows = block_size.saturating_add(1) as u64;
    let logits = rows
        .saturating_mul(dim(config.vocab_size))
        .saturating_mul(4)
        .saturating_mul(2);
    let key_width = dim(config.linear_num_key_heads)
        .saturating_mul(dim(config.linear_key_head_dim))
        .saturating_mul(2);
    let value_width =
        dim(config.linear_num_value_heads).saturating_mul(dim(config.linear_value_head_dim));
    let conv_dim = key_width.saturating_add(value_width);
    let tape_width = dim(config.hidden_size)
        .saturating_add(conv_dim)
        .saturating_add(key_width)
        .saturating_add(value_width);
    let tapes = dim(config.num_layers)
        .saturating_mul(rows)
        .saturating_mul(tape_width)
        .saturating_mul(2);
    let scratch = rows
        .saturating_mul(3)
        .saturating_mul(dim(config.hidden_size).saturating_add(dim(config.intermediate_size)))
        .saturating_mul(2);
    let partials = if context_rows >= SDPA_TWO_PASS_MIN_KEYS {
        let partitions = context_rows
            .div_ceil(SDPA_KEYS_PER_PARTITION)
            .next_multiple_of(32)
            .clamp(32, 1024);
        let fa_layers = (0..dim(config.num_layers) as usize)
            .filter(|&index| !config.is_linear_layer(index))
            .count() as u64;
        fa_layers
            .saturating_mul(dim(config.num_heads))
            .saturating_mul(rows)
            .saturating_mul(partitions)
            .saturating_mul(dim(config.head_dim))
            .saturating_mul(2)
    } else {
        0
    };
    DFlash2CycleTransient {
        core_bytes: logits.saturating_add(tapes).saturating_add(scratch),
        partials_bytes: partials,
    }
}

/// One layer's attention and MLP scratch over a prefill chunk of the first
/// `window` rows.
pub fn prefill_chunk_scratch_bytes(config: &super::config::Qwen3_5Config, window: u64) -> u64 {
    let dim = |v: i32| v.max(0) as u64;
    window
        .min(PREFILL_STEP_SIZE as u64)
        .saturating_mul(3)
        .saturating_mul(dim(config.hidden_size).saturating_add(dim(config.intermediate_size)))
        .saturating_mul(2)
}

/// Bytes a paged pool turn of `window` tokens allocates besides KV at its
/// peak: the last prefill chunk's scratch with the in-place attention's
/// workspace bound, or one decode step. With a DFlash2 draft (`draft_taps`
/// tapped layers) the prefill also holds the chunk's taps, and the decode
/// step is the 8-row verify on the pool with the free pool its decode cache
/// limit keeps, the prefill-sized workspace the adapter holds and the
/// pending GDN tape the next verify folds (Splash prices the one 8-row
/// verify graph and `DecodeTensor::GdnTape`). With `lanes` DFlash2 lanes
/// verifying in one decode step, each lane past the first adds
/// [`pool_verify_lane_bytes`].
#[cfg(not(feature = "test-hooks"))]
pub fn pool_lane_transient(
    config: &super::config::Qwen3_5Config,
    draft_taps: Option<usize>,
    window: u32,
    lanes: u32,
) -> u64 {
    pool_lane_transient_impl(config, draft_taps, window, lanes)
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn pool_lane_transient(
    config: &super::config::Qwen3_5Config,
    draft_taps: Option<usize>,
    window: u32,
    lanes: u32,
) -> u64 {
    pool_lane_transient_impl(config, draft_taps, window, lanes)
}

fn pool_lane_transient_impl(
    config: &super::config::Qwen3_5Config,
    draft_taps: Option<usize>,
    window: u32,
    lanes: u32,
) -> u64 {
    let lanes = lanes.max(1);
    let dim = |v: i32| v.max(0) as u64;
    let window = u64::from(window);
    let chunk = window.min(PREFILL_STEP_SIZE as u64);
    let prefill = prefill_chunk_scratch_bytes(config, window).saturating_add(pool_attention_bytes(
        config,
        chunk,
        mlx_paged_attn::prefill_plan::Pass::Prefill,
    ));
    match draft_taps {
        Some(taps) => {
            let tapped = chunk
                .saturating_mul(taps as u64)
                .saturating_mul(dim(config.hidden_size))
                .saturating_mul(2);
            let cycle = pool_verify_cycle_bytes(config, window);
            // The adapter's one workspace keeps the prefill bound through
            // every verify (Splash `fixedRuntimeBytes` prices the prefill
            // arena's `PrefillTensor::AttentionPartials` beside the decode
            // arena's). It is live, not cache: outside `decode_cache_limit`.
            let held = pool_held_workspace_bytes(config);
            let pending = gdn_pending_tape_bytes(config);
            let others = pool_verify_lane_bytes(config).saturating_mul(u64::from(lanes - 1));
            prefill.saturating_add(tapped).max(
                cycle
                    .saturating_add(held)
                    .saturating_add(pending)
                    .saturating_add(crate::cache_limit::decode_cache_limit(cycle))
                    .saturating_add(others),
            )
        }
        None => prefill.max(dflash2_cycle_transient(config, 0, window).total()),
    }
}

/// Bytes one more DFlash2 lane's verify holds in a decode step: its 8 rows'
/// logits, GDN tape and one layer's scratch, from its verify (alone, or in
/// a wave whose activations stack per lane) to the step's commit. The
/// verify attention's workspace is the adapter's one, reused per launch.
#[cfg(not(feature = "test-hooks"))]
pub fn pool_verify_lane_bytes(config: &super::config::Qwen3_5Config) -> u64 {
    dflash2_cycle_transient(config, super::dflash2::DFLASH2_VERIFY_ROWS - 1, 0).core_bytes
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn pool_verify_lane_bytes(config: &super::config::Qwen3_5Config) -> u64 {
    dflash2_cycle_transient(config, super::dflash2::DFLASH2_VERIFY_ROWS - 1, 0).core_bytes
}

/// One decode step of `rows` target rows over `window` keys, the rows of
/// every lane in the step together: logits, GDN tapes, one layer's scratch
/// and the attention partials. One row is the single-lane AR step
/// [`pool_lane_transient`] prices.
pub fn pool_decode_step_bytes(
    config: &super::config::Qwen3_5Config,
    rows: u64,
    window: u32,
) -> u64 {
    let block = usize::try_from(rows.max(1) - 1).unwrap_or(usize::MAX);
    dflash2_cycle_transient(config, block, u64::from(window)).total()
}

/// The pending GDN tape a DFlash2 lane holds between cycles: per linear
/// layer, 8 rows of raw conv inputs, k and v (bf16), decay (f32) and beta
/// (bf16) (Splash `gdn_tape_layer_bytes`). The verify's own tape is in the
/// cycle term; this is the other slot of Splash's two.
#[cfg(not(feature = "test-hooks"))]
pub fn gdn_pending_tape_bytes(config: &super::config::Qwen3_5Config) -> u64 {
    gdn_pending_tape_bytes_impl(config)
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn gdn_pending_tape_bytes(config: &super::config::Qwen3_5Config) -> u64 {
    gdn_pending_tape_bytes_impl(config)
}

fn gdn_pending_tape_bytes_impl(config: &super::config::Qwen3_5Config) -> u64 {
    let dim = |v: i32| v.max(0) as u64;
    let keys = dim(config.linear_num_key_heads).saturating_mul(dim(config.linear_key_head_dim));
    let values =
        dim(config.linear_num_value_heads).saturating_mul(dim(config.linear_value_head_dim));
    let conv_dim = keys.saturating_mul(2).saturating_add(values);
    let row = conv_dim
        .saturating_add(keys)
        .saturating_add(values)
        .saturating_mul(2)
        .saturating_add(dim(config.linear_num_value_heads).saturating_mul(6));
    let linear = (0..dim(config.num_layers) as usize)
        .filter(|&index| config.is_linear_layer(index))
        .count() as u64;
    linear
        .saturating_mul(super::dflash2::DFLASH2_VERIFY_ROWS as u64)
        .saturating_mul(row)
}

/// Bytes the prefill workspace bound holds past the verify bound.
pub fn pool_held_workspace_bytes(config: &super::config::Qwen3_5Config) -> u64 {
    use mlx_paged_attn::prefill_plan::{Pass, workspace_bound_floats};
    let (heads, head_dim) = (
        config.num_heads.max(0) as u32,
        config.head_dim.max(0) as u32,
    );
    workspace_bound_floats(Pass::Prefill, heads, head_dim)
        .saturating_sub(workspace_bound_floats(Pass::Verify, heads, head_dim))
        .saturating_mul(4)
}

/// One 8-row DFlash2 verify on the pool over `window` keys: logits, GDN
/// tapes and one layer's scratch, and the verify attention's workspace
/// bound. The stepper's decode cache limit is sized from it.
pub fn pool_verify_cycle_bytes(config: &super::config::Qwen3_5Config, window: u64) -> u64 {
    let rows = super::dflash2::DFLASH2_VERIFY_ROWS;
    dflash2_cycle_transient(config, rows - 1, window)
        .core_bytes
        .saturating_add(pool_attention_bytes(
            config,
            rows as u64,
            mlx_paged_attn::prefill_plan::Pass::Verify,
        ))
}

/// The in-place pool attention of a launch of up to `rows` rows (Splash
/// `prefillWorkspace` / `verifyWorkspaceBound` with the query staging, the
/// output and the K / V rows): no history term, both page formats.
pub fn pool_attention_bytes(
    config: &super::config::Qwen3_5Config,
    rows: u64,
    pass: mlx_paged_attn::prefill_plan::Pass,
) -> u64 {
    mlx_paged_attn::prefill_plan::attention_bytes(
        u32::try_from(rows).unwrap_or(u32::MAX),
        config.num_heads.max(0) as u32,
        config.num_kv_heads.max(0) as u32,
        config.head_dim.max(0) as u32,
        pass,
    )
}

/// Below this many keys the attention kernels run one-pass and allocate no
/// partials (`sdpa_vector_uses_two_pass` in `mlx_segmented_sdpa_plan.h`).
const SDPA_TWO_PASS_MIN_KEYS: u64 = 4096;
/// Keys per stage-1 partition of the segmented verify tile kernel
/// (`segmented_verify_tile_partitions`: `8 × max(tile_n, 8)`).
const SDPA_KEYS_PER_PARTITION: u64 = 64;

impl Qwen35DFlash2Stepper<'_> {
    /// The verify's claim suspended and replayed the lane: the stepper takes
    /// the draft window the tapped replay rebuilt and packs the GDN state
    /// the replay left in the caches into fresh cells. The old cells and
    /// their pending rows went with the vacate: the replay fed their
    /// tokens.
    fn adopt_replayed_lane(&mut self) -> Result<()> {
        let Some(state) = self.inner.dflash2_turn_state.take() else {
            return Ok(());
        };
        self.context = state.context;
        self.next_position = state.next_position;
        let tiled = self.inner.config.qwen35_gguf_gdn_layout.as_deref() == Some("tiled");
        let caches = self
            .inner
            .caches
            .as_mut()
            .ok_or_else(|| Error::from_reason("Qwen3.8 DFlash2 target caches are absent"))?;
        let gdn = GdnStateBlobs::pack(caches, tiled)?.ok_or_else(|| {
            Error::from_reason("Qwen3.8 DFlash2 needs packed GDN state (bf16 conv, f32 recurrent)")
        })?;
        gdn.apply_views(caches)?;
        self.gdn_blobs = Some(gdn);
        Ok(())
    }

    fn ensure_clean(&self, operation: &str) -> Result<()> {
        if self.tape.is_some()
            || self.tapped.is_some()
            || self.verified_ids.is_some()
            || self.verified_device_ids.is_some()
            || self.flat_snapshot.is_some()
        {
            return Err(Error::from_reason(format!(
                "Qwen3.8 DFlash2 {operation}: prior verify was not committed"
            )));
        }
        Ok(())
    }

    /// A ring with no buffers, standing in while the lane holds the real one.
    fn empty_ring(&self) -> Result<DFlash2ContextCache> {
        self.inner
            .dflash2
            .as_ref()
            .map(|draft| DFlash2ContextCache::new(&draft.config))
            .ok_or_else(|| Error::from_reason("Qwen3.8 DFlash2 model disappeared"))
    }

    /// A greedy draft of the 7 proposals after `anchor` for a cycle the
    /// driver ran without one (Splash drafts every cycle).
    fn draft_tail(&mut self, anchor: u32) -> Result<Vec<u32>> {
        let draft = self
            .inner
            .dflash2
            .as_ref()
            .ok_or_else(|| Error::from_reason("Qwen3.8 DFlash2 model disappeared"))?;
        draft_greedy_block(
            draft,
            &self.inner.embedding,
            self.inner.lm_head.as_ref(),
            &mut self.context,
            anchor,
        )
    }

    /// Verify through the device-agnostic flat forward. The snapshot owns
    /// the pre-verify recurrent state and the logical full-attention offsets;
    /// commit trims both to the accepted prefix.
    fn flat_verify_array(&mut self, input: &MxArray) -> Result<DsparkVerifyOutput> {
        let phase_time = std::env::var("MLX_DFLASH2_PHASE_TIME").is_ok();
        let started = std::time::Instant::now();
        if input.size()? == 0 {
            return Err(Error::from_reason(
                "Qwen3.8 DFlash2 verify block must not be empty",
            ));
        }
        self.ensure_clean("verify")?;
        debug_assert!(self.inner.paged_adapter.is_none());
        let snapshot = super::layer_cache::snapshot_flat_dflash2(
            self.inner
                .caches
                .as_deref()
                .ok_or_else(|| Error::from_reason("Qwen3.8 DFlash2 target caches are absent"))?,
        )?;
        let (logits, taps, tape) = super::model::forward_dflash2_eager_with_taps_deferred(
            self.inner,
            input,
            &self.tap_layers,
            true,
            super::model::DFlash2LogitsSpan::All,
            self.cuda_pending_gdn.as_deref_mut(),
        )?;
        self.flat_snapshot = Some(snapshot);
        self.tape = Some(tape);
        self.tapped = Some(taps);
        if phase_time {
            eprintln!("[dflash2-phase] flat-verify-build: {:?}", started.elapsed());
            let eval_started = std::time::Instant::now();
            MxArray::eval_arrays(&[&logits])?;
            eprintln!(
                "[dflash2-phase] flat-verify-eval: {:?}",
                eval_started.elapsed()
            );
        }
        Ok(DsparkVerifyOutput { logits })
    }

    fn flat_verify(&mut self, ids: &[u32]) -> Result<DsparkVerifyOutput> {
        let input = MxArray::from_uint32(ids, &[1, ids.len() as i64])?;
        let output = self.flat_verify_array(&input)?;
        self.verified_ids = Some(ids.to_vec());
        self.verified_device_ids = None;
        Ok(output)
    }

    fn flat_verify_device(&mut self, ids: &MxArray) -> Result<DsparkVerifyOutput> {
        let input = ids.reshape(&[1, ids.size()? as i64])?;
        let output = self.flat_verify_array(&input)?;
        self.verified_ids = None;
        self.verified_device_ids = Some(input);
        Ok(output)
    }

    /// The verify on the pool: the 8 rows booked (Splash `Engine::workEndOf`
    /// for a decode command: committed + 8), stored and attended, the
    /// driver's `ids.len()` logits rows returned.
    fn paged_verify(&mut self, ids: VerifyIds<'_>) -> Result<DsparkVerifyOutput> {
        use super::dflash2::DFLASH2_VERIFY_ROWS;
        let empty = match &ids {
            VerifyIds::Host(ids) => ids.is_empty(),
            VerifyIds::Device(ids) => ids.size()? == 0,
        };
        if empty {
            return Err(Error::from_reason(
                "Qwen3.8 DFlash2 verify block must not be empty",
            ));
        }
        self.ensure_clean("verify")?;
        let input = match ids {
            VerifyIds::Host(ids) => {
                let drafted = match self.paged.drafted.take() {
                    Some(drafted) => drafted.host()?,
                    None => self.draft_tail(ids[0])?,
                };
                CycleInput::Host {
                    ids: ids.to_vec(),
                    full: full_verify_ids(ids, &drafted)?,
                }
            }
            VerifyIds::Device(ids) => {
                let Some(DraftedProposals::Device(drafted)) = self.paged.drafted.take() else {
                    return Err(Error::from_reason(
                        "Qwen3.8 DFlash2 device verify has no device draft",
                    ));
                };
                let full = full_device_verify_ids(ids, &drafted)?;
                CycleInput::Device {
                    ids: ids.clone(),
                    drafted,
                    full,
                }
            }
        };
        timeline::mark(Mark::VerifyInput);
        #[cfg(any(test, feature = "test-hooks"))]
        let cycle_scope = crate::array::host_waits::scope("verify_cycle");
        let (seq, window) = (self.paged.seq, self.paged.context_window);
        let empty = self.empty_ring()?;
        let (lent, ring) = lend_lane(&mut self.gdn_blobs, &mut self.context, empty);
        self.inner.dflash2_lane = lent;
        self.inner.dflash2_context = Some(ring);
        let claimed = super::dflash2_turn::paged_step_claimed(&mut *self.inner, |inner| {
            inner
                .paged_adapter
                .as_mut()
                .ok_or_else(|| Error::from_reason("Qwen3.8 DFlash2 paged adapter is absent"))?
                .reserve_rows(DFLASH2_VERIFY_ROWS as u32)
                .map(|_| ())
                .map_err(Error::from_reason)
        });
        reclaim_lane(
            self.inner.dflash2_lane.take(),
            self.inner.dflash2_context.take(),
            &mut self.gdn_blobs,
            &mut self.context,
        );
        claimed?;
        self.adopt_replayed_lane()?;
        #[cfg(any(test, feature = "test-hooks"))]
        if let Some(reason) = verify_fault::take() {
            return Err(Error::from_reason(reason));
        }
        let ticket = crate::engine::spec_paged::SpecPagedCache::open_core_write_cycle(
            self,
            seq,
            DFLASH2_VERIFY_ROWS,
        )
        .map_err(Error::from_reason)?;
        timeline::mark(Mark::VerifyReserve);
        let mut tape = Vec::new();
        let phase_time = std::env::var("MLX_DFLASH2_PHASE_TIME").is_ok();
        let t0 = std::time::Instant::now();
        let verify_input = match &input {
            CycleInput::Host { full, .. } => super::paged_forward::VerifyInput::Host(full),
            CycleInput::Device { full, .. } => super::paged_forward::VerifyInput::Device {
                ids: full,
                rows: DFLASH2_VERIFY_ROWS,
            },
        };
        let result = {
            let inner = &mut *self.inner;
            let is_moe = inner.is_moe();
            let rope_deltas = inner.cached_rope_deltas.unwrap_or(0);
            match (
                inner.caches.as_mut(),
                inner.paged_adapter.as_mut(),
                self.gdn_blobs.as_ref(),
            ) {
                (Some(caches), Some(adapter), Some(gdn_blobs)) if is_moe => {
                    super::paged_forward::run_paged_dflash2_verify_step_with_mode(
                        verify_input,
                        &inner.embedding,
                        &mut inner.layers,
                        caches,
                        &inner.final_norm,
                        &inner.lm_head,
                        &inner.layer_kinds,
                        adapter,
                        &mut tape,
                        rope_deltas,
                        &self.tap_layers,
                        gdn_blobs,
                        self.verify_row_budget.as_ref(),
                        window,
                        false,
                        super::paged_forward::VerifySubmit::Decode,
                    )
                }
                (Some(caches), Some(adapter), Some(gdn_blobs)) => {
                    super::paged_forward::run_paged_dflash2_verify_step(
                        verify_input,
                        &inner.embedding,
                        &mut inner.layers,
                        caches,
                        &inner.final_norm,
                        &inner.lm_head,
                        &inner.layer_kinds,
                        adapter,
                        &mut tape,
                        rope_deltas,
                        &self.tap_layers,
                        gdn_blobs,
                        None,
                        window,
                    )
                }
                _ => Err(Error::from_reason(
                    "Qwen3.8 DFlash2 paged verify lost its caches",
                )),
            }
        };
        let (logits, taps) = match result {
            Ok(output) => output,
            Err(error) => {
                if let (Some(gdn_blobs), Some(caches)) =
                    (self.gdn_blobs.as_ref(), self.inner.caches.as_mut())
                {
                    let _ = gdn_blobs.apply_views(caches);
                }
                let _ =
                    crate::engine::spec_paged::SpecPagedCache::commit_cycle(self, seq, ticket, 0);
                return Err(error);
            }
        };
        if phase_time {
            eprintln!("[dflash2-phase] verify-build: {:?}", t0.elapsed());
            let t = std::time::Instant::now();
            MxArray::eval_arrays(&[&logits])?;
            eprintln!("[dflash2-phase] verify: {:?}", t.elapsed());
        }
        timeline::mark(Mark::VerifyGraph);
        #[cfg(any(test, feature = "test-hooks"))]
        drop(cycle_scope);
        let ids = match input {
            CycleInput::Host { ids, .. } => ids,
            CycleInput::Device { ids, drafted, .. } => {
                // The verify is queued before the host waits on its ids.
                if unsafe { mlx_sys::mlx_metal_is_available() } {
                    MxArray::async_eval_arrays(&[&logits]);
                }
                match self.patch_device_rows(ids, drafted) {
                    Ok(ids) => ids,
                    Err(error) => {
                        if let (Some(gdn_blobs), Some(caches)) =
                            (self.gdn_blobs.as_ref(), self.inner.caches.as_mut())
                        {
                            let _ = gdn_blobs.apply_views(caches);
                        }
                        let _ = crate::engine::spec_paged::SpecPagedCache::commit_cycle(
                            self, seq, ticket, 0,
                        );
                        return Err(error);
                    }
                }
            }
        };
        self.paged.open_cycle = Some(ticket);
        self.tape = Some(tape);
        self.tapped = Some(taps);
        let logits = logits.slice_axis(1, 0, ids.len() as i64)?;
        self.verified_ids = Some(ids);
        Ok(DsparkVerifyOutput { logits })
    }

    /// The device cycle's ids on the host: the driver's verify ids, and all
    /// 8 rows written over the pool's placeholder records.
    fn patch_device_rows(&mut self, ids: MxArray, drafted: MxArray) -> Result<Vec<u32>> {
        let ids = DraftedProposals::Device(ids).host()?;
        let full = if ids.len() == super::dflash2::DFLASH2_VERIFY_ROWS {
            ids.clone()
        } else {
            let drafted = DraftedProposals::Device(drafted).host()?;
            full_verify_ids(&ids, &drafted)?
        };
        timeline::mark(Mark::ProposalHost);
        self.inner
            .paged_adapter
            .as_mut()
            .ok_or_else(|| Error::from_reason("Qwen3.8 DFlash2 paged adapter is absent"))?
            .patch_last_recorded_tokens(&full)
            .map_err(Error::from_reason)?;
        Ok(ids)
    }

    /// Close the cycle the paged verify opened, keeping `keep` of its 8 rows
    /// (Splash `Runtime::Impl::finalizeDecode`: the length advances by the
    /// retained rows, no page is freed, the next store overwrites).
    fn commit_paged_cycle(&mut self, keep: usize) -> Result<()> {
        let seq = self.paged.seq;
        let ticket =
            self.paged.open_cycle.take().ok_or_else(|| {
                Error::from_reason("Qwen3.8 DFlash2 commit has no open verify cycle")
            })?;
        crate::engine::spec_paged::SpecPagedCache::commit_cycle(self, seq, ticket, keep)
            .map_err(Error::from_reason)
    }

    fn append_tapped(&mut self, tapped: &[MxArray], token_ids: &[u32]) -> Result<()> {
        let _ = self.append_tapped_inner(tapped, token_ids, false)?;
        Ok(())
    }

    /// Append kept verify taps to the draft K/V ring. When `return_fused` is
    /// true, returns the `[1, keep, hidden]` fused bf16 rows so a decode
    /// block-boundary tracker can write them into its `DraftContextWindow`
    /// without running `fuse_context` a second time.
    fn append_tapped_inner(
        &mut self,
        tapped: &[MxArray],
        token_ids: &[u32],
        return_fused: bool,
    ) -> Result<Option<MxArray>> {
        let is_moe = self.inner.is_moe();
        let draft = self
            .inner
            .dflash2
            .as_ref()
            .ok_or_else(|| Error::from_reason("Qwen3.8 DFlash2 model disappeared"))?;
        let keep = token_ids.len();
        let prefer_full = if is_moe {
            prefer_full_width_context(keep)
        } else {
            (2..=super::dflash2::DFLASH2_VERIFY_ROWS).contains(&keep)
        };
        let full_width = prefer_full
            && draft.config.block_size == super::dflash2::DFLASH2_DRAFT_PROPOSALS
            && self.next_position == self.context.logical_len()
            && draft
                .validate_context_for_append(&self.context, keep)
                .is_ok()
            && tapped
                .first()
                .is_some_and(|hidden| hidden.shape_at(1).is_ok_and(|rows| rows == 8));
        if full_width {
            let fused = draft.fuse_context(tapped)?;
            self.context
                .append_full_width_prefix(draft, &fused, self.next_position, token_ids)?;
            self.next_position = self.next_position.saturating_add(keep as i32);
            let kept_fused = if return_fused {
                Some(fused.slice_axis(1, 0, keep as i64)?)
            } else {
                None
            };
            return Ok(kept_fused);
        }
        if return_fused {
            let keep_i64 = keep as i64;
            let sliced = tapped
                .iter()
                .map(|hidden| hidden.slice_axis(1, 0, keep_i64))
                .collect::<Result<Vec<_>>>()?;
            let fused = draft.fuse_context(&sliced)?;
            let projected = self.context.project(draft, &fused, self.next_position)?;
            self.context.append_projected(projected, token_ids)?;
            self.next_position = self.next_position.saturating_add(keep as i32);
            return Ok(Some(fused));
        }
        self.next_position = append_kept_taps(
            draft,
            &mut self.context,
            self.next_position,
            tapped,
            token_ids,
        )?;
        Ok(None)
    }

    fn append_tapped_tree(
        &mut self,
        tapped: &[MxArray],
        accepted_nodes: &[usize],
        is_contiguous_prefix: bool,
        token_ids: &[u32],
    ) -> Result<()> {
        let draft = self
            .inner
            .dflash2
            .as_ref()
            .ok_or_else(|| Error::from_reason("Qwen3.8 DFlash2 model disappeared"))?;
        self.next_position = append_kept_tree_taps(
            draft,
            &mut self.context,
            self.next_position,
            tapped,
            accepted_nodes,
            is_contiguous_prefix,
            token_ids,
        )?;
        Ok(())
    }

    fn commit_flat(&mut self, keep: usize, total_written: usize) -> Result<()> {
        if keep == 0 || keep > total_written {
            return Err(Error::from_reason(format!(
                "Qwen3.8 DFlash2 invalid commit keep={keep}, total={total_written}"
            )));
        }
        let snapshot = self.flat_snapshot.take().ok_or_else(|| {
            Error::from_reason("Qwen3.8 DFlash2 flat commit has no target snapshot")
        })?;
        let tape = self
            .tape
            .take()
            .ok_or_else(|| Error::from_reason("Qwen3.8 DFlash2 commit has no GDN tape"))?;
        let tapped = self
            .tapped
            .take()
            .ok_or_else(|| Error::from_reason("Qwen3.8 DFlash2 commit has no target taps"))?;
        let verified_ids = match self.verified_ids.take() {
            Some(ids) => ids,
            None => {
                let ids = self.verified_device_ids.take().ok_or_else(|| {
                    Error::from_reason("Qwen3.8 DFlash2 commit has no token provenance")
                })?;
                // Acceptance has already synchronized the target graph. Read
                // provenance here instead of serializing draft and verify.
                DraftedProposals::Device(ids).host()?
            }
        };
        if verified_ids.len() != total_written {
            return Err(Error::from_reason(format!(
                "Qwen3.8 DFlash2 commit wrote {total_written} rows for {} token ids",
                verified_ids.len()
            )));
        }
        let caches = self
            .inner
            .caches
            .as_deref_mut()
            .ok_or_else(|| Error::from_reason("Qwen3.8 DFlash2 target caches are absent"))?;
        if let Some(pending) = self.cuda_pending_gdn.as_mut() {
            super::layer_cache::commit_flat_dflash2_deferred(
                caches,
                &snapshot,
                &tape,
                keep,
                pending,
                "Qwen3.8 DFlash2 flat commit",
            )?;
        } else {
            super::layer_cache::replay_flat_dflash2_snapshot_to(
                caches,
                &snapshot,
                &tape,
                keep,
                "Qwen3.8 DFlash2 flat commit",
            )?;
        }
        self.append_tapped(&tapped, &verified_ids[..keep])
    }

    /// Asynchronously flush `prev_commit + draft_propose` onto CUDA's single
    /// default GPU stream right before `flat_verify_array` spends 1.5-2.5 ms on
    /// CPU building the 64-layer target verify graph.
    ///
    /// Calls `mlx_sys::mlx_async_eval` directly (not `MxArray::async_eval_arrays`,
    /// which falls back to synchronous blocking eval off Metal). Single-stream
    /// safety: on CUDA `Stream::generation()` collapses to
    /// `Stream::default(DeviceType::Gpu)` and `async_eval` records a GPU
    /// `CopyableCudaEvent` (`signal_value == 1`, zero cross-stream
    /// `AtomicEvent::wait`), so `flat-verify-eval` executes strictly in stream
    /// order right behind `prev_commit + draft_propose`.
    fn cuda_async_flush_enabled() -> bool {
        static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ENABLED.get_or_init(|| {
            std::env::var("MLX_DFLASH2_CUDA_ASYNC_FLUSH").map_or(true, |v| v != "0")
        })
    }

    fn cuda_gpu_tree_enabled() -> bool {
        static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ENABLED.get_or_init(|| std::env::var("MLX_DFLASH2_GPU_TREE").map_or(true, |v| v != "0"))
    }

    fn async_flush_cuda_tree_select(&self, sel: &crate::kernels::dflash2::SelectTreeOutputs) {
        if !Self::cuda_async_flush_enabled() {
            return;
        }
        let mut arrays: Vec<&MxArray> = vec![
            &sel.tree_tokens,
            &sel.parent,
            &sel.depths,
            &sel.ancestors_mask,
            &sel.conv_taps,
            &sel.node_meta,
        ];
        self.context.collect_arrays(&mut arrays);
        let mut handles: Vec<*mut mlx_sys::mlx_array> =
            arrays.iter().map(|arr| arr.as_raw_ptr()).collect();
        unsafe {
            mlx_sys::mlx_async_eval(handles.as_mut_ptr(), handles.len());
        }
    }

    fn async_flush_cuda_propose(&self, proposal: &DsparkProposal) {
        if !Self::cuda_async_flush_enabled() {
            return;
        }
        let mut arrays: Vec<&MxArray> = Vec::new();
        if let Some(ids) = proposal.device_draft_ids.as_ref() {
            arrays.push(ids);
        }
        if let Some(sparse) = proposal.device_draft_sparse.as_ref() {
            arrays.push(&sparse.ids);
            arrays.push(&sparse.probs);
        }
        self.context.collect_arrays(&mut arrays);
        crate::models::forward::CollectCacheArrays::collect_arrays(&self.inner.caches, &mut arrays);
        if arrays.is_empty() {
            return;
        }
        let mut handles: Vec<*mut mlx_sys::mlx_array> =
            arrays.iter().map(|arr| arr.as_raw_ptr()).collect();
        unsafe {
            mlx_sys::mlx_async_eval(handles.as_mut_ptr(), handles.len());
        }
    }

    /// Asynchronously flush `commit_tree`'s KV compaction, GDN conv replay,
    /// and draft-context update onto CUDA's single default stream so they
    /// overlap with host token emission, SAM updates, and the next cycle's
    /// `propose_tree_lattice` graph build.
    fn async_flush_cuda_state(&self) {
        if !Self::cuda_async_flush_enabled() {
            return;
        }
        let mut arrays: Vec<&MxArray> = Vec::new();
        self.context.collect_arrays(&mut arrays);
        crate::models::forward::CollectCacheArrays::collect_arrays(&self.inner.caches, &mut arrays);
        if arrays.is_empty() {
            return;
        }
        let mut handles: Vec<*mut mlx_sys::mlx_array> =
            arrays.iter().map(|arr| arr.as_raw_ptr()).collect();
        unsafe {
            mlx_sys::mlx_async_eval(handles.as_mut_ptr(), handles.len());
        }
    }
}

/// A greedy draft of the 7 proposals after `anchor` from `ring` (no
/// sampling draw): the tail of a cycle whose driver ran without a draft.
pub fn draft_greedy_block(
    draft: &super::dflash2::DFlash2Model,
    embedding: &crate::nn::Embedding,
    lm_head: Option<&crate::models::quantized_linear::LinearProj>,
    ring: &mut DFlash2ContextCache,
    anchor: u32,
) -> Result<Vec<u32>> {
    let (path, _) = draft.propose(
        embedding,
        lm_head,
        ring,
        anchor,
        super::dflash2::DFLASH2_DRAFT_PROPOSALS,
        0.0,
        false,
        None,
        &mut rand::rng(),
    )?;
    match path {
        super::dflash2::SelectorPath::Host(ids) => {
            Ok(ids.into_iter().map(|id| id as u32).collect())
        }
        super::dflash2::SelectorPath::Device(ids)
        | super::dflash2::SelectorPath::Sampled { ids, .. } => DraftedProposals::Device(ids).host(),
    }
}

/// A cycle's whole draft of 7 proposals after `anchor` from `ring` (Splash
/// `Runtime::decodeAsync`: one physical graph), queued on Metal, and the
/// proposal the driver reads.
pub fn propose_block(
    draft: &super::dflash2::DFlash2Model,
    embedding: &crate::nn::Embedding,
    lm_head: Option<&crate::models::quantized_linear::LinearProj>,
    ring: &mut DFlash2ContextCache,
    anchor_id: u32,
    params: &crate::engine::params::ChatParams,
    rng: &mut dyn rand::Rng,
) -> Result<(DsparkProposal, DraftedProposals)> {
    let temperature = params
        .sampling_config
        .unwrap_or_default()
        .temperature
        .unwrap_or(1.0);
    // The device path is offered only when acceptance consumes it without a
    // mid-cycle host read: penalized turns need host ids for their history,
    // so they keep the host walk.
    let device_path = params.repetition_penalty == 1.0
        && params.presence_penalty == 0.0
        && params.frequency_penalty == 0.0;
    let (path, draft_sparse_dists) = draft.propose(
        embedding,
        lm_head,
        ring,
        anchor_id,
        super::dflash2::DFLASH2_DRAFT_PROPOSALS,
        temperature,
        device_path,
        None,
        rng,
    )?;
    timeline::mark(Mark::DraftGraph);
    let (draft_ids, device_draft_ids, device_draft_sparse) = match path {
        super::dflash2::SelectorPath::Device(ids) => (Vec::new(), Some(ids), None),
        super::dflash2::SelectorPath::Sampled { ids, rows } => (Vec::new(), Some(ids), Some(rows)),
        super::dflash2::SelectorPath::Host(ids) => (ids, None, None),
    };
    // Queue the draft before the verify graph is built so the GPU is not
    // idle during that host work. Off Metal this call is a blocking eval,
    // which would only serialize the two builds.
    if let Some(ids) = &device_draft_ids
        && unsafe { mlx_sys::mlx_metal_is_available() }
    {
        MxArray::async_eval_arrays(&[ids]);
    }
    let proposal = DsparkProposal {
        draft_ids,
        device_draft_ids,
        device_draft_sparse,
        draft_dists: Vec::new(),
        draft_sparse_dists,
        keep_probabilities: None,
    };
    let drafted = match &proposal.device_draft_ids {
        Some(ids) => DraftedProposals::Device(ids.clone()),
        None => DraftedProposals::Host(proposal.draft_ids.iter().map(|&id| id as u32).collect()),
    };
    Ok((proposal, drafted))
}

/// Appends the first `token_ids.len()` rows of a verify's `tapped` hidden
/// states to `ring` at `position`; returns the position past them.
pub fn append_kept_taps(
    draft: &super::dflash2::DFlash2Model,
    ring: &mut DFlash2ContextCache,
    position: i32,
    tapped: &[MxArray],
    token_ids: &[u32],
) -> Result<i32> {
    let keep = token_ids.len();
    let mut kept = Vec::with_capacity(tapped.len());
    for hidden in tapped {
        kept.push(hidden.slice_axis(1, 0, keep as i64)?);
    }
    let fused = draft.fuse_context(&kept)?;
    ring.append(draft, &fused, position, token_ids)?;
    Ok(position.saturating_add(keep as i32))
}

/// Tree-verify counterpart to [`append_kept_taps`]: reuses the zero-copy
/// `slice_axis` fast path when `is_contiguous_prefix`, otherwise gathers the
/// accepted tree rows via `take(axis = 1)`.
pub fn append_kept_tree_taps(
    draft: &super::dflash2::DFlash2Model,
    ring: &mut DFlash2ContextCache,
    position: i32,
    tapped: &[MxArray],
    accepted_nodes: &[usize],
    is_contiguous_prefix: bool,
    token_ids: &[u32],
) -> Result<i32> {
    if is_contiguous_prefix {
        return append_kept_taps(draft, ring, position, tapped, token_ids);
    }
    let keep = token_ids.len();
    if accepted_nodes.len() != keep {
        return Err(Error::from_reason(format!(
            "Qwen3.8 DFlash2 tree taps length mismatch: nodes={}, tokens={keep}",
            accepted_nodes.len()
        )));
    }
    let indices: Vec<i32> = accepted_nodes.iter().map(|&n| n as i32).collect();
    let idx = MxArray::from_int32(&indices, &[keep as i64])?;
    let mut kept = Vec::with_capacity(tapped.len());
    for hidden in tapped {
        kept.push(hidden.take(&idx, 1)?);
    }
    let fused = draft.fuse_context(&kept)?;
    ring.append(draft, &fused, position, token_ids)?;
    Ok(position.saturating_add(keep as i32))
}

impl DsparkStepper for Qwen35DFlash2Stepper<'_> {
    fn device_sampled_rows(&self) -> bool {
        true
    }

    fn propose(
        &mut self,
        anchor_id: u32,
        max_len: usize,
        params: &crate::engine::params::ChatParams,
        rng: &mut dyn rand::Rng,
    ) -> Result<DsparkProposal> {
        if self.inner.is_moe() {
            let draft = self
                .inner
                .dflash2
                .as_ref()
                .ok_or_else(|| Error::from_reason("Qwen3.5 MoE DFlash2 model disappeared"))?;
            let temperature = params
                .sampling_config
                .unwrap_or_default()
                .temperature
                .unwrap_or(1.0);
            let greedy_fast = crate::sampling::is_greedy_temperature(temperature)
                && params.repetition_penalty == 1.0
                && params.presence_penalty == 0.0
                && params.frequency_penalty == 0.0;
            self.verify_confidence = None;
            self.verify_row_budget = None;
            let adaptive = params.mtp_adaptive_depth && greedy_fast;
            let (path, draft_sparse_dists) = draft.propose(
                &self.inner.embedding,
                self.inner.lm_head.as_ref(),
                &mut self.context,
                anchor_id,
                super::dflash2::DFLASH2_DRAFT_PROPOSALS,
                temperature,
                greedy_fast,
                adaptive.then_some(&mut self.verify_confidence),
                rng,
            )?;
            if let Some(confidence) = self.verify_confidence.as_ref() {
                let policy = self.inner.dflash2_verify_budget.parameters(false, true);
                let mut values = Vec::with_capacity(18);
                values.push(policy.acceptance.slope);
                values.extend(policy.acceptance.intercepts);
                values.extend(policy.costs);
                values.push(if policy.every_row { 1.0 } else { 0.0 });
                let parameters = MxArray::from_float32(&values, &[18])?;
                self.verify_row_budget = Some(MxArray::from_handle(
                    unsafe {
                        mlx_sys::mlx_dflash2_verify_budget(
                            confidence.as_raw_ptr(),
                            parameters.as_raw_ptr(),
                        )
                    },
                    "dflash2_verify_budget",
                )?);
            }
            let (draft_ids, device_draft_ids, device_draft_sparse) = match path {
                super::dflash2::SelectorPath::Device(ids) => (Vec::new(), Some(ids), None),
                super::dflash2::SelectorPath::Sampled { ids, rows } => {
                    (Vec::new(), Some(ids), Some(rows))
                }
                super::dflash2::SelectorPath::Host(ids) => (ids, None, None),
            };
            if let Some(ids) = &device_draft_ids
                && unsafe { mlx_sys::mlx_metal_is_available() }
            {
                let mut roots = vec![ids];
                roots.extend(self.verify_row_budget.as_ref());
                MxArray::async_eval_arrays(&roots);
            }
            let mut proposal = DsparkProposal {
                draft_ids,
                device_draft_ids,
                device_draft_sparse,
                draft_dists: Vec::new(),
                draft_sparse_dists,
                keep_probabilities: None,
            };
            self.paged.drafted = Some(match &proposal.device_draft_ids {
                Some(ids) => DraftedProposals::Device(ids.clone()),
                None => {
                    DraftedProposals::Host(proposal.draft_ids.iter().map(|&id| id as u32).collect())
                }
            });
            proposal.truncate(max_len);
            return Ok(proposal);
        }
        let draft = self
            .inner
            .dflash2
            .as_ref()
            .ok_or_else(|| Error::from_reason("Qwen3.8 DFlash2 model disappeared"))?;
        // Every cycle drafts the whole block; the driver gets its cap.
        let (mut proposal, drafted) = propose_block(
            draft,
            &self.inner.embedding,
            self.inner.lm_head.as_ref(),
            &mut self.context,
            anchor_id,
            params,
            rng,
        )?;
        if !self.eager_flat {
            self.paged.drafted = Some(drafted);
        }
        proposal.truncate(max_len);
        if self.eager_flat && crate::accelerator::cuda_ops_available() {
            self.async_flush_cuda_propose(&proposal);
        }
        timeline::mark(Mark::DraftSubmit);
        Ok(proposal)
    }

    fn verify(&mut self, verify_ids: &[u32]) -> Result<DsparkVerifyOutput> {
        if self.inner.is_moe() {
            self.verify_confidence = None;
            self.verify_row_budget = None;
            return self.paged_verify(VerifyIds::Host(verify_ids));
        }
        if self.eager_flat {
            return self.flat_verify(verify_ids);
        }
        self.paged_verify(VerifyIds::Host(verify_ids))
    }

    /// The verify graph embeds the device ids and is built while the draft
    /// runs; the host ids are read back once the verify is queued. On the
    /// off-Metal eager flat lane, verify runs directly against the flat cache.
    fn verify_device(&mut self, verify_ids: &MxArray) -> Result<DsparkVerifyOutput> {
        if self.inner.is_moe() {
            let ids = DraftedProposals::Device(verify_ids.clone()).host()?;
            if let Some(budget) = self.verify_row_budget.take() {
                let rows = MxArray::from_int32(&[ids.len() as i32], &[1])?;
                self.verify_row_budget = Some(budget.minimum(&rows)?);
            }
            return self.paged_verify(VerifyIds::Host(&ids));
        }
        if self.eager_flat {
            return self.flat_verify_device(verify_ids);
        }
        let device_draft = matches!(self.paged.drafted, Some(DraftedProposals::Device(_)));
        #[cfg(any(test, feature = "test-hooks"))]
        let device_draft = device_draft && !verify_order::READ_BACK_FIRST.with(|first| first.get());
        if device_draft {
            return self.paged_verify(VerifyIds::Device(verify_ids));
        }
        let ids = DraftedProposals::Device(verify_ids.clone()).host()?;
        timeline::mark(Mark::ProposalReadback);
        self.paged_verify(VerifyIds::Host(&ids))
    }

    fn device_verification_budget(&self) -> Option<&MxArray> {
        self.verify_row_budget.as_ref()
    }

    fn observe_device_verification(
        &mut self,
        rows: usize,
        raw_matches: usize,
        milliseconds: f64,
    ) -> Result<()> {
        let Some(confidence) = self.verify_confidence.take() else {
            return Ok(());
        };
        self.verify_row_budget = None;
        // Budget is a dependent root of confidence, already forced at acceptance.
        let values = confidence.to_float32()?;
        let confidence: [f32; 7] = values
            .as_ref()
            .try_into()
            .map_err(|_| Error::from_reason("DFlash2 confidence width changed after verify"))?;
        self.inner
            .dflash2_verify_budget
            .observe(
                super::verify_budget::CycleObservation {
                    confidence,
                    verify_rows: rows as u32,
                    accepted: raw_matches as u32,
                    labels: true,
                },
                false,
                milliseconds,
            )
            .map_err(Error::from_reason)?;
        Ok(())
    }

    fn commit(&mut self, keep: usize, total_written: usize) -> Result<()> {
        if self.eager_flat {
            return self.commit_flat(keep, total_written);
        }
        if keep == 0 || keep > total_written {
            return Err(Error::from_reason(format!(
                "Qwen3.8 DFlash2 invalid commit keep={keep}, total={total_written}"
            )));
        }
        let tape = self
            .tape
            .take()
            .ok_or_else(|| Error::from_reason("Qwen3.8 DFlash2 commit has no GDN tape"))?;
        let tapped = self
            .tapped
            .take()
            .ok_or_else(|| Error::from_reason("Qwen3.8 DFlash2 commit has no target taps"))?;
        let verified_ids = self
            .verified_ids
            .take()
            .ok_or_else(|| Error::from_reason("Qwen3.8 DFlash2 commit has no token provenance"))?;
        if verified_ids.len() != total_written {
            return Err(Error::from_reason(format!(
                "Qwen3.8 DFlash2 commit wrote {total_written} rows for {} token ids",
                verified_ids.len()
            )));
        }
        self.commit_paged_cycle(keep)?;
        timeline::mark(Mark::CommitKv);
        // When tracking full-block boundaries for turn-end image state capture,
        // snapshot the exact GDN state at the crossed block boundary BEFORE
        // `retain_from_caches` swaps parity / advances cells — right now
        // `self.inner.caches` holds the post-fold settled GDN state at `prev`.
        let caches = self
            .inner
            .caches
            .as_deref()
            .ok_or_else(|| Error::from_reason("Qwen3.8 DFlash2 target caches are absent"))?;
        let crossed_boundary = self.boundary_tracker.as_ref().and_then(|tracker| {
            let prev = tracker.committed_len;
            let next = prev + keep;
            let boundary = (next / tracker.block_size) * tracker.block_size;
            (boundary > prev).then(|| (prev, boundary, boundary - prev))
        });
        let boundary_linear = if let Some((_, _, delta)) = crossed_boundary {
            let gdn_blobs = self.gdn_blobs.as_ref().ok_or_else(missing_cells)?;
            Some(gdn_blobs.snapshot_after_prefix(caches, &tape, delta)?)
        } else {
            None
        };
        self.gdn_blobs
            .as_mut()
            .ok_or_else(missing_cells)?
            .retain_from_caches(&tape, keep, caches)?;
        timeline::mark(Mark::CommitGdn);
        let track_boundary = self.boundary_tracker.is_some();
        let fused_keep =
            self.append_tapped_inner(&tapped, &verified_ids[..keep], track_boundary)?;
        if let (Some(tracker), Some(fused_keep)) = (self.boundary_tracker.as_mut(), fused_keep) {
            let prev = tracker.committed_len;
            let next = prev + keep;
            if let (Some((_, boundary, delta)), Some(linear)) = (crossed_boundary, boundary_linear)
            {
                let head = fused_keep.slice_axis(1, 0, delta as i64)?;
                tracker.lane_window.store_rows(&head, prev as u32)?;
                let window_snap = tracker.lane_window.snapshot()?;
                if delta < keep {
                    let tail = fused_keep.slice_axis(1, delta as i64, keep as i64)?;
                    tracker.lane_window.store_rows(&tail, boundary as u32)?;
                }
                tracker.latest = Some(TurnEndBoundarySnapshot {
                    depth: boundary,
                    linear,
                    window: Some(window_snap),
                });
            } else {
                tracker.lane_window.store_rows(&fused_keep, prev as u32)?;
            }
            tracker.committed_len = next;
        }
        timeline::mark(Mark::CommitRing);
        Ok(())
    }

    fn commit_with_provenance(
        &mut self,
        keep: usize,
        total_written: usize,
        verified_ids: &[u32],
    ) -> Result<()> {
        if verified_ids.len() != total_written {
            return Err(Error::from_reason(format!(
                "Qwen3.8 DFlash2 commit wrote {total_written} rows for {} supplied token ids",
                verified_ids.len()
            )));
        }
        if self.verified_ids.is_none()
            && let Some(device) = self.verified_device_ids.as_ref()
        {
            #[cfg(any(debug_assertions, feature = "test-hooks"))]
            {
                let expected = DraftedProposals::Device(device.clone()).host()?;
                if expected.as_slice() != verified_ids {
                    return Err(Error::from_reason(
                        "Qwen3.8 DFlash2 supplied commit provenance disagrees with device verify input",
                    ));
                }
            }
            let _ = device;
            self.verified_device_ids = None;
            self.verified_ids = Some(verified_ids.to_vec());
        }
        match &self.verified_ids {
            Some(expected) if expected.as_slice() == verified_ids => {}
            Some(_) => {
                return Err(Error::from_reason(
                    "Qwen3.8 DFlash2 supplied commit provenance disagrees with host verify input",
                ));
            }
            None => {
                return Err(Error::from_reason(
                    "Qwen3.8 DFlash2 commit has no token provenance",
                ));
            }
        }
        self.commit(keep, total_written)
    }

    fn finish(mut self) -> Result<()> {
        self.ensure_clean("finish")?;
        if self.eager_flat {
            if let Some(mut pending) = self.cuda_pending_gdn.take() {
                let caches = self.inner.caches.as_mut().ok_or_else(|| {
                    Error::from_reason("Qwen3.8 DFlash2 target caches are absent")
                })?;
                super::layer_cache::settle_flat_dflash2_deferred(caches, &mut pending)?;
            }
            let config = self
                .inner
                .dflash2
                .as_ref()
                .ok_or_else(|| Error::from_reason("Qwen3.8 DFlash2 model disappeared"))?
                .config
                .clone();
            let context = std::mem::replace(&mut self.context, DFlash2ContextCache::new(&config));
            self.inner.dflash2_context = Some(context);
            return Ok(());
        }
        let caches = self
            .inner
            .caches
            .as_mut()
            .ok_or_else(|| Error::from_reason("Qwen3.8 DFlash2 target caches are absent"))?;
        self.gdn_blobs
            .as_mut()
            .ok_or_else(missing_cells)?
            .settle(caches)?;
        if let Some(tracker) = self.boundary_tracker.take() {
            self.inner
                .dflash2_states
                .idle_lane
                .give_window(Some(tracker.lane_window));
            self.inner.dflash2_turn_end_snapshot = tracker.latest;
        }
        let config = self
            .inner
            .dflash2
            .as_ref()
            .ok_or_else(|| Error::from_reason("Qwen3.8 DFlash2 model disappeared"))?
            .config
            .clone();
        let context = std::mem::replace(&mut self.context, DFlash2ContextCache::new(&config));
        self.inner.dflash2_context = Some(context);
        Ok(())
    }

    fn eval_boundary(&self, token: &MxArray) {
        if self.inner.is_moe() {
            if !crate::accelerator::supports_async_overlap() {
                return;
            }
            let mut arrays: Vec<&MxArray> = Vec::new();
            crate::models::forward::CollectCacheArrays::collect_arrays(
                &self.inner.caches,
                &mut arrays,
            );
            self.context.collect_arrays(&mut arrays);
            arrays.push(token);
            MxArray::async_eval_arrays(&arrays);
            return;
        }
        if !crate::accelerator::supports_async_overlap() {
            return;
        }
        let mut arrays: Vec<&MxArray> = Vec::new();
        crate::models::forward::CollectCacheArrays::collect_arrays(&self.inner.caches, &mut arrays);
        self.context.collect_arrays(&mut arrays);
        arrays.push(token);
        MxArray::schedule_overlap(&arrays);
    }

    fn supports_tree_verify(&self) -> bool {
        self.tree_enabled
    }

    fn observe_emitted_tokens(&mut self, tokens: &[u32]) {
        if self.tree_enabled && self.lookup_enabled && !tokens.is_empty() {
            self.lookup_index.append(tokens);
        }
    }

    fn verify_tree_greedy(
        &mut self,
        anchor: u32,
        max_nodes: usize,
        max_depth: usize,
    ) -> Result<DsparkTreeGreedyResult> {
        let phase_time = std::env::var("MLX_DFLASH2_PHASE_TIME").is_ok();
        let started = std::time::Instant::now();
        if !self.tree_enabled || self.cuda_pending_gdn.is_none() {
            return Err(Error::from_reason(
                "Qwen3.8 DFlash2 tree verification is not enabled on this stepper",
            ));
        }
        self.ensure_clean("verify_tree")?;
        debug_assert!(self.inner.paged_adapter.is_none());

        let draft_slots = self
            .inner
            .dflash2
            .as_ref()
            .ok_or_else(|| Error::from_reason("Qwen3.8 DFlash2 model disappeared"))?
            .config
            .block_size;
        let (candidates, scores) = {
            let draft = self
                .inner
                .dflash2
                .as_ref()
                .ok_or_else(|| Error::from_reason("Qwen3.8 DFlash2 model disappeared"))?;
            draft.propose_tree_lattice_arrays(
                &self.inner.embedding,
                self.inner.lm_head.as_ref(),
                &mut self.context,
                anchor,
                draft_slots,
            )?
        };
        let after_propose = std::time::Instant::now();

        let lookup = super::verify_tree::cuda::prepare_tree_lookup(
            &self.lookup_index,
            self.lookup_enabled,
            max_depth,
        );
        let node_budget = max_nodes
            .min(self.tree_max_nodes)
            .clamp(1, super::verify_tree::MAX_TREE_NODES);

        let gpu_sel = if crate::accelerator::cuda_ops_available() && Self::cuda_gpu_tree_enabled() {
            super::verify_tree::cuda::select_tree_gpu(
                &candidates,
                &scores,
                &lookup,
                &self.lookup_acceptance,
                &self.verify_budget,
                anchor,
                node_budget,
            )?
        } else {
            None
        };

        let (
            tree,
            snapshot,
            tape,
            taps,
            walk,
            is_chain,
            is_full_chain,
            after_build_tree,
            after_verify_build,
            gpu_path,
        ) = if let Some(sel) = gpu_sel {
            // Immediately flush `prev_commit + draft + select_tree_cuda` onto
            // CUDA's single stream before building the 64-layer target graph.
            self.async_flush_cuda_tree_select(&sel);
            let snapshot = super::layer_cache::snapshot_flat_dflash2(
                self.inner.caches.as_deref().ok_or_else(|| {
                    Error::from_reason("Qwen3.8 DFlash2 target caches are absent")
                })?,
            )?;
            let views = super::verify_tree::TreeDeviceViews {
                depths_i32: sel.depths,
                mask_u32: sel.ancestors_mask,
                parent_i32: sel.parent.clone(),
                conv_taps_i32: sel.conv_taps,
                tree_len: node_budget,
            };
            let after_build_tree = std::time::Instant::now();
            let (logits, taps, tape) = super::model::forward_dflash2_eager_with_taps_deferred_tree(
                self.inner,
                &sel.tree_tokens,
                &self.tap_layers,
                true,
                super::model::DFlash2LogitsSpan::All,
                self.cuda_pending_gdn.as_deref_mut(),
                Some(&views),
            )?;
            let argmax = logits.argmax(-1, None)?;
            let after_verify_build = std::time::Instant::now();
            MxArray::eval_arrays_with_context(
                &[&argmax, &sel.tree_tokens, &sel.parent, &sel.node_meta],
                "speculative_tree_greedy_accept",
            )?;
            timeline::mark(Mark::VerifyWait);

            let target_argmax_all: Vec<u32> = argmax.to_uint32()?.to_vec();
            let raw_tokens: Vec<u32> = sel.tree_tokens.to_uint32()?.to_vec();
            let raw_parent: Vec<i32> = sel.parent.to_int32()?.to_vec();
            let raw_meta: Vec<f32> = sel.node_meta.to_float32()?.to_vec();
            if target_argmax_all.len() != node_budget {
                return Err(Error::from_reason(format!(
                    "Qwen3.8 DFlash2 GPU tree argmax length {} != node_budget {}",
                    target_argmax_all.len(),
                    node_budget
                )));
            }
            let (tree, agreements, is_chain) = super::verify_tree::VerifyTree::from_gpu_readback(
                &raw_tokens,
                &raw_parent,
                &raw_meta,
            )?;
            let (walk, _) = super::verify_tree::cuda::finalize_tree_greedy_walk(
                &tree,
                &target_argmax_all[..tree.len()],
                &lookup,
                super::verify_tree::cuda::TreeLookupSource::Agreements(&agreements),
                &mut self.verify_budget,
                &mut self.lookup_acceptance,
            );
            let is_full_chain = is_chain && tree.len() == node_budget;
            (
                tree,
                snapshot,
                tape,
                taps,
                walk,
                is_chain,
                is_full_chain,
                after_build_tree,
                after_verify_build,
                true,
            )
        } else {
            let lattice = {
                let draft = self
                    .inner
                    .dflash2
                    .as_ref()
                    .ok_or_else(|| Error::from_reason("Qwen3.8 DFlash2 model disappeared"))?;
                draft.lattice_from_arrays(&candidates, &scores, draft_slots)?
            };
            let tree = super::verify_tree::build_verify_tree(
                anchor,
                &lattice,
                &lookup.proposals,
                lookup.match_len,
                node_budget,
                Some(lookup.eff_max_depth),
                false,
                &self.verify_budget,
                &self.lookup_acceptance,
            );
            let views = tree.to_device_views()?;
            let ids = MxArray::from_uint32(&tree.tokens, &[1, tree.len() as i64])?;
            let snapshot = super::layer_cache::snapshot_flat_dflash2(
                self.inner.caches.as_deref().ok_or_else(|| {
                    Error::from_reason("Qwen3.8 DFlash2 target caches are absent")
                })?,
            )?;
            let after_build_tree = std::time::Instant::now();
            let (logits, taps, tape) = super::model::forward_dflash2_eager_with_taps_deferred_tree(
                self.inner,
                &ids,
                &self.tap_layers,
                true,
                super::model::DFlash2LogitsSpan::All,
                self.cuda_pending_gdn.as_deref_mut(),
                Some(&views),
            )?;
            let argmax = logits.argmax(-1, None)?;
            let after_verify_build = std::time::Instant::now();
            MxArray::eval_arrays_with_context(&[&argmax], "speculative_tree_greedy_accept")?;
            timeline::mark(Mark::VerifyWait);
            let target_argmax: Vec<u32> = argmax.to_uint32()?.to_vec();
            if target_argmax.len() != tree.len() {
                return Err(Error::from_reason(format!(
                    "Qwen3.8 DFlash2 tree argmax length {} != tree length {}",
                    target_argmax.len(),
                    tree.len()
                )));
            }
            let (walk, _) = super::verify_tree::cuda::finalize_tree_greedy_walk(
                &tree,
                &target_argmax,
                &lookup,
                super::verify_tree::cuda::TreeLookupSource::Lattice(&lattice),
                &mut self.verify_budget,
                &mut self.lookup_acceptance,
            );
            let is_chain = tree.is_chain();
            (
                tree,
                snapshot,
                tape,
                taps,
                walk,
                is_chain,
                is_chain,
                after_build_tree,
                after_verify_build,
                false,
            )
        };

        let draft_count = tree.depth.iter().copied().max().unwrap_or(0).max(0) as usize;
        let accepted_draft_count = walk.accepted_nodes.len().saturating_sub(1);
        let tree_nodes = tree.len();
        if phase_time {
            eprintln!(
                "[dflash2-phase] tree(gpu={gpu_path},T={tree_nodes},chain={is_chain},match={},acc={accepted_draft_count}/{draft_count}): propose={:?} build_tree={:?} verify_build={:?} verify_eval={:?}",
                lookup.match_len,
                after_propose.duration_since(started),
                after_build_tree.duration_since(after_propose),
                after_verify_build.duration_since(after_build_tree),
                after_verify_build.elapsed(),
            );
        }

        self.flat_snapshot = Some(snapshot);
        self.tape = Some(tape);
        self.tapped = Some(taps);
        self.verified_ids = Some(tree.tokens);
        self.verified_device_ids = None;
        self.last_tree_is_chain = is_full_chain;
        self.last_tree_len = tree_nodes;

        Ok(DsparkTreeGreedyResult {
            emitted_tokens: walk.emitted_tokens,
            accepted_nodes: walk.accepted_nodes,
            is_contiguous_prefix: walk.is_contiguous_prefix,
            draft_count,
            tree_nodes,
            accepted_draft_count,
        })
    }

    fn commit_tree(&mut self, accepted_nodes: &[usize], is_contiguous_prefix: bool) -> Result<()> {
        let keep = accepted_nodes.len();
        if keep == 0 || keep > self.last_tree_len || accepted_nodes[0] != 0 {
            return Err(Error::from_reason(format!(
                "Qwen3.8 DFlash2 invalid tree commit accepted_nodes={accepted_nodes:?}, tree_len={}",
                self.last_tree_len
            )));
        }
        let snapshot = self.flat_snapshot.take().ok_or_else(|| {
            Error::from_reason("Qwen3.8 DFlash2 tree commit has no target snapshot")
        })?;
        let tape = self
            .tape
            .take()
            .ok_or_else(|| Error::from_reason("Qwen3.8 DFlash2 tree commit has no GDN tape"))?;
        let tapped = self
            .tapped
            .take()
            .ok_or_else(|| Error::from_reason("Qwen3.8 DFlash2 tree commit has no target taps"))?;
        let verified_ids = self.verified_ids.take().ok_or_else(|| {
            Error::from_reason("Qwen3.8 DFlash2 tree commit has no token provenance")
        })?;
        self.verified_device_ids = None;
        if verified_ids.len() != self.last_tree_len {
            return Err(Error::from_reason(format!(
                "Qwen3.8 DFlash2 tree commit wrote {} rows for {} token ids",
                self.last_tree_len,
                verified_ids.len()
            )));
        }
        let caches = self
            .inner
            .caches
            .as_deref_mut()
            .ok_or_else(|| Error::from_reason("Qwen3.8 DFlash2 target caches are absent"))?;
        let pending = self.cuda_pending_gdn.as_mut().ok_or_else(|| {
            Error::from_reason("Qwen3.8 DFlash2 tree commit requires CUDA deferred GDN state")
        })?;
        super::layer_cache::commit_tree_dflash2_deferred(
            caches,
            &snapshot,
            &tape,
            accepted_nodes,
            is_contiguous_prefix,
            self.last_tree_is_chain,
            pending,
            "qwen3_5::dflash2::commit_tree",
        )?;
        let kept_tokens: Vec<u32> = if is_contiguous_prefix {
            verified_ids[..keep].to_vec()
        } else {
            accepted_nodes.iter().map(|&n| verified_ids[n]).collect()
        };
        self.append_tapped_tree(&tapped, accepted_nodes, is_contiguous_prefix, &kept_tokens)?;
        if self.eager_flat && crate::accelerator::cuda_ops_available() {
            self.async_flush_cuda_state();
        }
        Ok(())
    }
}

impl DsparkBackend for Qwen35Inner {
    type DsparkDecode<'a>
        = Qwen35DFlash2Stepper<'a>
    where
        Self: 'a;

    fn begin_dspark_decode(&mut self, block_size: usize) -> Result<Self::DsparkDecode<'_>> {
        let expected = self
            .dflash2
            .as_ref()
            .ok_or_else(|| Error::from_reason("Qwen3.8 has no loaded DFlash2 companion"))?
            .config
            .block_size;
        if block_size != expected {
            return Err(Error::from_reason(format!(
                "Qwen3.8 DFlash2 block size {block_size} does not match checkpoint {expected}"
            )));
        }
        let state = self.dflash2_turn_state.take().ok_or_else(|| {
            Error::from_reason("Qwen3.8 DFlash2 decode requires tapped prefill state")
        })?;
        let tap_layers = self
            .dflash2
            .as_ref()
            .ok_or_else(|| Error::from_reason("checked DFlash2 companion"))?
            .config
            .target_layers
            .clone();
        let is_moe = self.is_moe();
        let eager_flat = !is_moe && self.paged_adapter.is_none();
        // Metal packs the prefill's per-layer GDN states into the paged lane's
        // current cell. The off-Metal lane snapshots those arrays per verify.
        // MoE has no flat DFlash2 lane, so it always expects a paged adapter.
        let gdn_blobs = if eager_flat {
            None
        } else {
            let tiled = self.config.qwen35_gguf_gdn_layout.as_deref() == Some("tiled");
            let caches = self
                .caches
                .as_mut()
                .ok_or_else(|| Error::from_reason("Qwen3.8 DFlash2 target caches are absent"))?;
            let blobs = GdnStateBlobs::pack(caches, tiled)?.ok_or_else(|| {
                Error::from_reason(
                    "Qwen3.8 DFlash2 needs packed GDN state (bf16 conv, f32 recurrent)",
                )
            })?;
            blobs.apply_views(caches)?;
            Some(blobs)
        };
        let seq = if eager_flat {
            0
        } else {
            self.paged_adapter
                .as_ref()
                .and_then(
                    crate::transformer::paged_kv_cache_adapter::PagedKVCacheAdapter::active_seq_id,
                )
                .ok_or_else(|| {
                    Error::from_reason("Qwen3.8 DFlash2 paged turn has no active request")
                })?
        };
        let context_window = self.pool_context_limit();
        let paged = PagedVerifyLane {
            seq,
            context_window,
            open_cycle: None,
            drafted: None,
            _decode_limit: crate::cache_limit::coordinator().push_decode_limit(
                crate::cache_limit::decode_cache_limit(pool_verify_cycle_bytes(
                    &self.config,
                    u64::from(context_window),
                )),
            ),
        };
        if !eager_flat && self.serial_text_lane() {
            self.serial_decode = Some(crate::models::qwen3_5::dflash2_turn::SerialDecode::DFlash2);
        }
        let cuda_deferred_eligible = eager_flat
            && crate::accelerator::cuda_ops_available()
            && !std::env::var("MLX_DFLASH2_CUDA_DEFERRED").is_ok_and(|v| v == "0")
            && expected <= 16
            && self.config.linear_key_head_dim == 128
            && self.config.linear_value_head_dim == 128
            && self.config.linear_num_key_heads > 0
            && self.config.linear_num_value_heads > 0
            && self.config.linear_num_value_heads % self.config.linear_num_key_heads == 0
            && self.caches.as_deref().is_some_and(|caches| {
                caches.iter().all(|c| match c {
                    super::layer_cache::Qwen3_5LayerCache::FullAttention(_) => true,
                    super::layer_cache::Qwen3_5LayerCache::Linear(arrays) => {
                        arrays.get(0).and_then(|a| a.dtype().ok()) == Some(DType::BFloat16)
                            && arrays.get(1).and_then(|a| a.dtype().ok()) == Some(DType::Float32)
                    }
                })
            })
            && self.layers.iter().all(|layer| match &layer.attn {
                super::decoder_layer::AttentionType::Full(_) => true,
                super::decoder_layer::AttentionType::Linear(gdn) => gdn.is_cuda_deferred_eligible(),
            });
        let cuda_pending_gdn = if cuda_deferred_eligible {
            Some(vec![None; self.layers.len()])
        } else {
            None
        };
        let tree_enabled = cuda_pending_gdn.is_some()
            && std::env::var("MLX_DFLASH2_TREE").ok().as_deref() != Some("0");
        let tree_max_nodes = std::env::var("MLX_DFLASH2_TREE_MAX_NODES")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(super::verify_tree::MAX_TREE_NODES)
            .clamp(2, super::verify_tree::MAX_TREE_NODES);
        let lookup_enabled = std::env::var("MLX_DFLASH2_LOOKUP").ok().as_deref() != Some("0");
        let boundary_tracker = self.dflash2_decode_boundary_tracker.take();
        timeline::begin_turn();
        Ok(Qwen35DFlash2Stepper {
            inner: self,
            context: state.context,
            next_position: state.next_position,
            tap_layers,
            tape: None,
            tapped: None,
            verified_ids: None,
            verified_device_ids: None,
            gdn_blobs,
            flat_snapshot: None,
            cuda_pending_gdn,
            eager_flat,
            tree_enabled,
            tree_max_nodes,
            lookup_enabled,
            lookup_index: super::verify_tree::LookupIndex::new(),
            lookup_acceptance: super::verify_tree::LookupAcceptance::new(),
            verify_budget: super::verify_tree::VerifyBudget::new(),
            last_tree_is_chain: true,
            last_tree_len: 0,
            verify_confidence: None,
            verify_row_budget: None,
            boundary_tracker,
            paged,
        })
    }
}

impl Drop for Qwen35DFlash2Stepper<'_> {
    fn drop(&mut self) {
        timeline::end_turn();
        self.inner.serial_decode = None;
        if let Some(tracker) = self.boundary_tracker.take() {
            self.inner
                .dflash2_states
                .idle_lane
                .give_window(Some(tracker.lane_window));
        }
        if let Some(mut pending) = self.cuda_pending_gdn.take()
            && let Some(caches) = self.inner.caches.as_mut()
        {
            let _ = super::layer_cache::settle_flat_dflash2_deferred(caches, &mut pending);
        }
        // A turn that failed between the verify write and its commit leaves
        // the cycle open; keeping every row closes the ticket, and the
        // turn's abort releases the request.
        if let Some(ticket) = self.paged.open_cycle.take() {
            let (seq, rows) = (ticket.seq_id(), ticket.rows());
            let _ =
                crate::engine::spec_paged::SpecPagedCache::commit_cycle(self, seq, ticket, rows);
        }
        // A stepper that ends without `finish` leaves its ring on the lane,
        // which the turn's end gives to the idle lane.
        if self.inner.dflash2_context.is_none()
            && self.context.buffer_bytes() > 0
            && let Some(config) = self
                .inner
                .dflash2
                .as_ref()
                .map(|draft| draft.config.clone())
        {
            let ring = std::mem::replace(&mut self.context, DFlash2ContextCache::new(&config));
            self.inner.dflash2_context = Some(ring);
        }
    }
}

impl crate::engine::spec_paged::SpecPagedCache for Qwen35DFlash2Stepper<'_> {
    fn reserve_lookahead(&mut self, seq_id: u32, rows: usize) -> std::result::Result<bool, String> {
        let rows = u32::try_from(rows).unwrap_or(u32::MAX);
        match self.dflash2_pool(seq_id)?.reserve_rows(rows) {
            Ok(_) => Ok(true),
            Err(e) if e.starts_with("context_length_exceeded:") => Ok(false),
            Err(e) => Err(e),
        }
    }

    fn record_rows(&mut self, seq_id: u32, _tokens: &[u32]) -> std::result::Result<(), String> {
        Err(format!(
            "Qwen3.8 DFlash2 sequence {seq_id}: the verify core writes its own rows"
        ))
    }

    fn record_verify(
        &mut self,
        seq_id: u32,
        _tokens: &[u32],
    ) -> std::result::Result<crate::engine::spec_paged::VerifyTicket, String> {
        Err(format!(
            "Qwen3.8 DFlash2 sequence {seq_id}: the verify core writes its own rows"
        ))
    }

    fn rollback_rows(&mut self, seq_id: u32, rows: usize) -> std::result::Result<(), String> {
        let rows = u32::try_from(rows)
            .map_err(|_| format!("Qwen3.8 DFlash2 rollback of {rows} rows does not fit u32"))?;
        self.dflash2_pool(seq_id)?.rollback_last_tokens(rows)
    }

    fn settle_committed(
        &mut self,
        seq_id: u32,
        committed_tokens: u64,
    ) -> std::result::Result<(), String> {
        let recorded = self.dflash2_pool(seq_id)?.request_tokens().len() as u64;
        if committed_tokens > recorded {
            return Err(format!(
                "Qwen3.8 DFlash2 settle_committed: committed frontier {committed_tokens} \
                 exceeds recorded token count {recorded}"
            ));
        }
        Ok(())
    }

    fn settle_captures_durable_state(&self) -> bool {
        false
    }

    fn frontier(&self, seq_id: u32) -> Option<crate::engine::backend::SpecFrontier> {
        let lane = Some(&self.paged).filter(|lane| lane.seq == seq_id)?;
        let adapter = self
            .inner
            .paged_adapter
            .as_ref()
            .filter(|adapter| adapter.active_seq_id() == Some(lane.seq))?;
        Some(crate::engine::backend::SpecFrontier {
            attn_tokens: adapter.request_tokens().len() as u64,
            recurrent_tokens: None,
        })
    }
}

impl Qwen35DFlash2Stepper<'_> {
    fn dflash2_pool(
        &mut self,
        seq_id: u32,
    ) -> std::result::Result<
        &mut crate::transformer::paged_kv_cache_adapter::PagedKVCacheAdapter,
        String,
    > {
        if self.paged.seq != seq_id {
            return Err(format!(
                "Qwen3.8 DFlash2: sequence {seq_id} is not this turn's paged sequence"
            ));
        }
        self.inner
            .paged_adapter
            .as_mut()
            .filter(|adapter| adapter.active_seq_id() == Some(seq_id))
            .ok_or_else(|| format!("Qwen3.8 DFlash2: sequence {seq_id} is not the active request"))
    }
}

impl Qwen35Inner {
    /// The tapped prefill of `suffix_tokens` past `prefix`: the draft ring
    /// it advances is the restored one, else the idle lane's; it is left in
    /// the turn state for the stepper.
    pub fn tapped_dflash2_prefill(
        &mut self,
        suffix_tokens: &[u32],
        prefix: &<Self as crate::engine::backend::PagedBackend>::PrefixState,
    ) -> Result<MxArray> {
        use crate::engine::backend::PagedPrefix;
        let config = self
            .dflash2
            .as_ref()
            .ok_or_else(|| Error::from_reason("Qwen3.8 has no loaded DFlash2 companion"))?
            .config
            .clone();
        let cached = prefix.effective_cached_prefix_len();
        let context = match self.dflash2_context.take() {
            Some(context) if cached > 0 && usize::try_from(context.logical_len()) == Ok(cached) => {
                context
            }
            _ if cached == 0 => self.dflash2_states.idle_lane.take_ring(&config),
            _ => {
                return Err(Error::from_reason(format!(
                    "Qwen3.8 DFlash2 cached prefix {cached} has no retained draft context"
                )));
            }
        };
        let (logits, context) = self.dense_paged_prefill(suffix_tokens, prefix, Some(context))?;
        let context = context
            .ok_or_else(|| Error::from_reason("Qwen3.8 DFlash2 prefill lost its draft context"))?;
        self.dflash2_turn_state = Some(DFlash2TurnState {
            context,
            next_position: i32::try_from(cached + suffix_tokens.len()).unwrap_or(i32::MAX),
        });
        Ok(logits)
    }
}

impl crate::engine::dspark_turn::PagedDsparkBackend for Qwen35Inner {
    fn paged_prefill_with_draft_state(
        &mut self,
        suffix_tokens: &[u32],
        prefix: &Self::PrefixState,
        _stream: crate::stream::Stream,
    ) -> Result<MxArray> {
        crate::models::qwen3_5::dflash2_turn::suspendable_prefill(self, prefix.tokens(), |inner| {
            inner.tapped_dflash2_prefill(suffix_tokens, prefix)
        })
    }

    fn dspark_block_size(&self) -> Result<usize> {
        self.dflash2
            .as_ref()
            .map(|draft| draft.config.block_size)
            .ok_or_else(|| Error::from_reason("Qwen3.8 has no loaded DFlash2 companion"))
    }

    fn paged_spec_seq_id(&self) -> u32 {
        self.active_scheduled_seq.unwrap_or(0)
    }

    fn prime_dspark_prefix_state(
        &mut self,
        tokens: &[u32],
        reuse_cache: bool,
        cache_salt: u64,
    ) -> Result<Self::PrefixState> {
        let seq = self.active_scheduled_seq.unwrap_or(0);
        // Preserve barrier seq 0's image lineage across `install_parked_state`
        // when a text-only delta continues a live image session on DFlash2.
        let preserved_image = (seq == 0
            && self.cached_image_key.is_some()
            && !self.cached_paged_image_token_positions.is_empty()
            && !self.cached_token_history.is_empty()
            && tokens.starts_with(&self.cached_token_history))
        .then(|| {
            let last_image_end = self
                .cached_paged_image_token_positions
                .iter()
                .map(|&(pos, _)| pos as usize + 1)
                .max()
                .unwrap_or(0);
            (
                self.cached_image_key,
                self.cached_paged_image_token_positions.clone(),
                self.cached_rope_deltas,
                self.cached_token_history.clone(),
                last_image_end,
            )
        });
        let mut staged = self.pending_image_dflash2_restore.take();
        if staged.is_none()
            && let Some((_, ref positions, _, _, last_image_end)) = preserved_image
            && last_image_end > 0
        {
            let block_size = self.paged_adapter.as_ref().map_or(
                1,
                crate::transformer::paged_kv_cache_adapter::PagedKVCacheAdapter::block_size,
            );
            let extra_keys =
                crate::engine::build_paged_extra_keys(tokens.len(), block_size, positions);
            staged = crate::models::qwen3_5::dflash2_turn::stage_covering_image_dflash2_restore(
                self,
                tokens,
                &extra_keys,
                reuse_cache,
                cache_salt,
                last_image_end,
            )?;
            if staged.is_none() {
                return Err(Error::from_reason(
                    "image-conditioned DFlash2 prefix could not be restored through all image tokens; refusing to replay image placeholders as plain text",
                ));
            }
        }
        let last_image_end = preserved_image.as_ref().map_or(0, |p| p.4);
        let prefix = crate::models::qwen3_5::dflash2_turn::prime_dflash2_turn_with_staged(
            self,
            tokens,
            reuse_cache,
            cache_salt,
            seq,
            staged,
            |inner, hit| {
                if let Some((key, positions, rope_deltas, history, _)) = preserved_image {
                    inner.cached_image_key = key;
                    inner.cached_paged_image_token_positions = positions;
                    inner.cached_rope_deltas = rope_deltas;
                    if inner.cached_token_history.is_empty() {
                        inner.cached_token_history = history;
                    }
                }
                inner.prime_dense_prefix(tokens, cache_salt, Some(hit))
            },
        )?;
        if last_image_end > 0
            && crate::engine::backend::PagedPrefix::effective_cached_prefix_len(&prefix)
                < last_image_end
        {
            return Err(Error::from_reason(
                "image-conditioned DFlash2 prefix could not be restored through all image tokens; refusing to replay image placeholders as plain text",
            ));
        }
        Ok(prefix)
    }
}

impl DFlash2Target for Qwen35Inner {
    fn dflash2(&self) -> Option<&super::dflash2::DFlash2Model> {
        self.dflash2.as_ref()
    }

    fn lane_seq(&self) -> u32 {
        self.active_scheduled_seq.unwrap_or(0)
    }

    fn held_prefill_bytes(&self) -> u64 {
        self.prefill_runs
            .values()
            .fold(0u64, |sum, run| sum.saturating_add(run.held_bytes()))
    }

    fn dflash2_states(&self) -> &crate::models::qwen3_5::dflash2_state::paged::DFlash2States {
        &self.dflash2_states
    }

    fn dflash2_states_mut(
        &mut self,
    ) -> &mut crate::models::qwen3_5::dflash2_state::paged::DFlash2States {
        &mut self.dflash2_states
    }

    fn vision_cache(&self) -> &crate::vision::qwen::cache::VisionCache {
        &self.vision_cache
    }

    fn dense_config(&self) -> std::borrow::Cow<'_, crate::models::qwen3_5::Qwen3_5Config> {
        std::borrow::Cow::Borrowed(&self.config)
    }

    fn decode_row_expert_bytes(&self) -> u64 {
        self.moe_config
            .as_ref()
            .map_or(0, |moe| moe.decode_row_expert_bytes(&self.config))
    }

    fn embedding_dtype(&self) -> Result<DType> {
        self.embedding
            .forward(&MxArray::from_int32(&[0], &[1, 1])?)?
            .dtype()
    }

    fn paged_adapter_ref(
        &self,
    ) -> Option<&crate::transformer::paged_kv_cache_adapter::PagedKVCacheAdapter> {
        self.paged_adapter.as_ref()
    }

    fn paged_adapter_mut_ref(
        &mut self,
    ) -> Option<&mut crate::transformer::paged_kv_cache_adapter::PagedKVCacheAdapter> {
        self.paged_adapter.as_mut()
    }
    fn drop_gdn_state(&mut self, key: &crate::engine::governor::ledger::UnitKey) -> bool {
        Self::drop_gdn_state(self, key)
    }

    fn sync_gdn_state_marks(&self) {
        Self::sync_gdn_state_marks(self);
    }

    fn fresh_layer_caches(&self) -> Vec<crate::models::qwen3_5::layer_cache::Qwen3_5LayerCache> {
        self.fresh_dflash2_layer_caches()
    }

    fn adopt_parked_state(
        &mut self,
        caches: Vec<crate::models::qwen3_5::layer_cache::Qwen3_5LayerCache>,
        window: crate::models::qwen3_5::dflash2::DFlash2ContextCache,
        history: Vec<u32>,
    ) {
        self.adopt_parked_dflash2_state(caches, window, history);
    }

    fn replay_state_exact(&self) -> bool {
        self.dflash2_replay_state_exact()
    }

    fn paged_block_keys(&self, tokens: usize) -> Vec<Vec<u64>> {
        crate::engine::build_paged_extra_keys(
            tokens,
            self.paged_adapter
                .as_ref()
                .map_or(1, |adapter| adapter.block_size()),
            &self.cached_paged_image_token_positions,
        )
    }

    fn dflash2_turn_state_clear(&mut self) {
        let turn = self.dflash2_turn_state.take();
        self.dflash2_states
            .idle_lane
            .give_ring(turn.map(|turn| turn.context));
    }

    fn clear_draft_context(&mut self) {
        let ring = self.dflash2_context.take();
        self.dflash2_states.idle_lane.give_ring(ring);
    }

    fn snapshot_live_linear(
        &mut self,
    ) -> Result<Vec<crate::models::qwen3_5::layer_cache::Qwen3_5LayerCache>> {
        crate::models::qwen3_5::paged_forward::snapshot_live_linear(self.caches.as_deref())
    }

    fn gdn_state_units(
        &self,
        keep: crate::models::qwen3_5::dflash2_turn::Keep<'_>,
        wanted: &crate::engine::governor::ledger::WantedChains,
    ) -> Vec<crate::models::qwen3_5::dflash2_turn::GdnStateUnit> {
        Self::gdn_state_units(self, keep, wanted)
    }

    fn memory_registration(
        &self,
    ) -> Option<&crate::engine::governor::governor::ModelGuard<'static>> {
        self.memory_registration.as_ref()
    }

    fn serial_decode(&self) -> Option<crate::models::qwen3_5::dflash2_turn::SerialDecode> {
        self.serial_decode.filter(|_| self.serial_text_lane())
    }

    fn take_live_dflash2_ring_at(&mut self, depth: usize) -> Option<DFlash2ContextCache> {
        self.dflash2_context
            .take_if(|ring| usize::try_from(ring.logical_len()) == Ok(depth))
    }

    fn install_dflash2_turn_state(&mut self, context: DFlash2ContextCache, next_position: i32) {
        self.dflash2_turn_state = Some(DFlash2TurnState {
            context,
            next_position,
        });
    }

    fn serial_text_lane(&self) -> bool {
        self.active_scheduled_seq.is_none()
            && self.cached_image_key.is_none()
            && self.cached_paged_image_token_positions.is_empty()
            && self.cached_rope_deltas.unwrap_or(0) == 0
    }

    fn set_serial_decode(
        &mut self,
        decode: Option<crate::models::qwen3_5::dflash2_turn::SerialDecode>,
    ) {
        self.serial_decode = decode;
    }

    fn drop_serial_lane_state(&mut self) {
        self.dflash2_lane = None;
        self.vacate_dense_lane();
    }

    fn replay_serial_lane(
        &mut self,
        tokens: &[u32],
        cache_salt: u64,
        plan: &crate::transformer::paged_kv_cache_adapter::PagedTurnPlan,
        decode: crate::models::qwen3_5::dflash2_turn::SerialDecode,
        stored: Option<crate::models::qwen3_5::dflash2_state::store::EntryId>,
    ) -> Result<MxArray> {
        self.replay_dense_serial_lane(tokens, cache_salt, plan, decode, stored)
    }
}

/// Non-test helpers retained for remaining in-crate `engine/` and `vision/`
/// tests and shared with `mlx-core-tests` under `test-hooks`.
#[cfg(any(test, feature = "test-hooks"))]
#[allow(dead_code)]
#[cfg_attr(not(test), allow(clippy::unwrap_used, clippy::expect_used))]
#[doc(hidden)]
pub mod tests {
    use super::*;
    use crate::models::quantized_linear::LinearProj;
    use crate::nn::Linear;

    /// The seeded fixture without a pool, a sensitive random head and a
    /// tiny draft installed.
    pub fn tiny_dflash_inner_with_config(
        seed: u64,
        adjust: impl FnOnce(&mut super::super::config::Qwen3_5Config),
    ) -> Qwen35Inner {
        unsafe { mlx_sys::mlx_seed(seed) };
        let mut inner = super::super::model::scheduled_mtp::seeded_inner_with_config(seed, adjust);
        inner.paged_adapter = None;
        let mut head = Linear::new(
            inner.config.hidden_size as u32,
            inner.config.vocab_size as u32,
            Some(false),
        )
        .expect("construct sensitive tiny LM head");
        head.set_weight(
            &MxArray::random_normal(
                &[
                    inner.config.vocab_size as i64,
                    inner.config.hidden_size as i64,
                ],
                0.0,
                0.02,
                Some(DType::BFloat16),
            )
            .expect("tiny LM head weights"),
        )
        .expect("install tiny LM head weights");
        inner.lm_head = Some(LinearProj::Standard(head));
        let draft = super::super::dflash2::tiny_dflash2_model_for_stepper_test(&inner.config)
            .expect("construct tiny DFlash2 companion");
        draft
            .validate_target(&inner.config)
            .expect("tiny DFlash2 companion must match target");
        inner.dflash2 = Some(draft);
        inner
    }

    /// Qwen3.8-27B text geometry (the DFlash2 production target):
    /// 64 layers (16 full-attention), 24 heads × 256, GDN 16 key heads /
    /// 48 value heads × 128, vocab 248 320.
    pub fn qwen38_27b_cfg() -> super::super::config::Qwen3_5Config {
        super::super::config::Qwen3_5Config {
            rope_scaling: None,
            qwen35_gguf_gdn_layout: None,
            kv_format: None,
            vocab_size: 248_320,
            hidden_size: 5120,
            num_layers: 64,
            num_heads: 24,
            num_kv_heads: 4,
            intermediate_size: 17_408,
            rms_norm_eps: 1e-6,
            head_dim: 256,
            tie_word_embeddings: false,
            attention_bias: false,
            max_position_embeddings: 262_144,
            pad_token_id: 0,
            eos_token_id: 0,
            bos_token_id: 0,
            linear_num_value_heads: 48,
            linear_num_key_heads: 16,
            linear_key_head_dim: 128,
            linear_value_head_dim: 128,
            linear_conv_kernel_dim: 4,
            full_attention_interval: 4,
            partial_rotary_factor: 0.25,
            rope_theta: 10_000_000.0,
            paged_cache_memory_mb: None,
            paged_block_size: None,
            n_mtp_layers: 0,
        }
    }

    pub fn metal_is_default_device() -> bool {
        crate::engine::persistence::compiled_forward_backend_available()
            && unsafe { mlx_sys::mlx_default_device() } == 1
    }

    /// Word-level `t0`..`t15` plus `<|im_end|>` (16, outside the 16-token
    /// head); the template renders each message's content and the
    /// generation prompt `t2 t3`.
    pub fn content_tokenizer() -> std::sync::Arc<crate::tokenizer::Qwen3Tokenizer> {
        word_tokenizer(None)
    }

    /// [`content_tokenizer`] whose id [`THINK_END`] is `</think>`: a
    /// thinking budget ends thinking with that one token.
    pub fn think_tokenizer() -> std::sync::Arc<crate::tokenizer::Qwen3Tokenizer> {
        word_tokenizer(Some(THINK_END))
    }

    /// The close of [`think_tokenizer`], inside the 16-token head.
    pub const THINK_END: u32 = 14;

    fn word_tokenizer(close: Option<u32>) -> std::sync::Arc<crate::tokenizer::Qwen3Tokenizer> {
        let vocab = (0..16)
            .map(|i| {
                if close == Some(i) {
                    format!("\"</think>\": {i}")
                } else {
                    format!("\"t{i}\": {i}")
                }
            })
            .collect::<Vec<_>>()
            .join(", ");
        let json = format!(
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
                    "vocab": {{ {vocab}, "<|im_end|>": 16 }},
                    "unk_token": "t0"
                }}
            }}"#
        );
        let tokenizer = tokenizers::Tokenizer::from_bytes(json.as_bytes())
            .unwrap_or_else(|error| panic!("fixture tokenizer: {error}"));
        std::sync::Arc::new(
            crate::tokenizer::Qwen3Tokenizer::from_tokenizer(
                tokenizer,
                Some(
                    "{% for message in messages %}{{ message.content }} {% endfor %}\
                     {% if add_generation_prompt %}t2 t3{% endif %}"
                        .to_string(),
                ),
            )
            .expect("tokenizer"),
        )
    }

    /// The generation prompt [`content_tokenizer`]'s template appends.
    pub const GENERATION_PROMPT: [u32; 2] = [2, 3];

    /// The prompt [`content_tokenizer`] renders for one user message of
    /// `body`.
    pub fn rendered_prompt(body: &[u32]) -> Vec<u32> {
        let mut tokens = body.to_vec();
        tokens.extend(GENERATION_PROMPT);
        tokens
    }

    /// A greedy `chatSessionStart` of one user message of `body` for
    /// `owner`, its draft off, and its reply.
    #[allow(clippy::type_complexity)]
    pub fn session_start(
        owner: &str,
        body: &[u32],
        max_new_tokens: i32,
    ) -> Result<(
        crate::engine::cmd::ChatCmd,
        tokio::sync::oneshot::Receiver<Result<crate::engine::types::ChatResult>>,
    )> {
        let (command, result, _) = session_start_with(owner, body, max_new_tokens, false)?;
        Ok((command, result))
    }

    /// [`session_start`] with its draft on when `speculate`, and its cancel
    /// flag.
    #[allow(clippy::type_complexity)]
    pub fn session_start_with(
        owner: &str,
        body: &[u32],
        max_new_tokens: i32,
        speculate: bool,
    ) -> Result<(
        crate::engine::cmd::ChatCmd,
        tokio::sync::oneshot::Receiver<Result<crate::engine::types::ChatResult>>,
        std::sync::Arc<std::sync::atomic::AtomicBool>,
    )> {
        let content = body
            .iter()
            .map(|id| format!("t{id}"))
            .collect::<Vec<_>>()
            .join(" ");
        let message: crate::tokenizer::ChatMessage =
            serde_json::from_value(serde_json::json!({"role": "user", "content": content}))
                .map_err(|error| Error::from_reason(error.to_string()))?;
        let (reply, result) = tokio::sync::oneshot::channel();
        let cancelled = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let command = crate::engine::cmd::ChatCmd::SessionStart {
            messages: vec![message],
            config: crate::engine::types::ChatConfig {
                max_new_tokens: Some(max_new_tokens),
                temperature: Some(0.0),
                enable_mtp: Some(speculate),
                report_performance: speculate.then_some(true),
                max_consecutive_tokens: Some(0),
                max_ngram_repeats: Some(0),
                reasoning_effort: Some("none".to_string()),
                cache_owner_id: Some(owner.to_string()),
                ..Default::default()
            },
            reply,
            cancelled: std::sync::Arc::clone(&cancelled),
        };
        Ok((command, result, cancelled))
    }

    /// One `chatSessionStart` per `(owner, body)` (Splash `Engine::submit`),
    /// all queued before the first drive pass, driven through the model
    /// thread's scheduler until every one replies. Returns the replies and
    /// the most turns live in one pass.
    pub fn drive_session_starts<B>(
        state: &mut crate::engine::hybrid_scheduler::HybridSchedulerState<B>,
        starts: &[(&str, &[u32])],
        max_new_tokens: i32,
    ) -> Result<(Vec<crate::engine::types::ChatResult>, usize)>
    where
        B: crate::engine::hybrid_scheduler::HybridSchedulerBackend,
    {
        use crate::engine::model_command::ModelCommand;
        use crate::model_thread::LoopControl;
        let (sender, mut receiver) = tokio::sync::mpsc::unbounded_channel();
        let mut replies = Vec::new();
        for (owner, body) in starts {
            let (command, result) = session_start(owner, body, max_new_tokens)?;
            if sender
                .send(ModelCommand::<B::FamilyCommand>::from_chat(command))
                .is_err()
            {
                return Err(Error::from_reason("the command channel closed"));
            }
            replies.push((result, None));
        }
        drop(sender);
        let mut most_live = 0;
        for _ in 0..256 {
            if !matches!(state.drive(&mut receiver), LoopControl::Continue) {
                return Err(Error::from_reason("the scheduler stopped"));
            }
            most_live = most_live.max(state.live_turns());
            for (result, done) in &mut replies {
                if done.is_none()
                    && let Ok(reply) = result.try_recv()
                {
                    *done = Some(reply?);
                }
            }
            if replies.iter().all(|(_, done)| done.is_some()) {
                let results = replies.into_iter().filter_map(|(_, done)| done).collect();
                return Ok((results, most_live));
            }
        }
        Err(Error::from_reason("the scheduled turns did not finish"))
    }
}

/// Non-test paged DFlash2 fixture helpers retained for remaining in-crate
/// `engine/` tests and shared with `mlx-core-tests` under `test-hooks`.
#[cfg(any(test, feature = "test-hooks"))]
#[allow(dead_code)]
#[cfg_attr(not(test), allow(clippy::unwrap_used, clippy::expect_used))]
#[doc(hidden)]
pub mod paged_dflash2_tests {
    use super::*;
    use crate::models::quantized_linear::LinearProj;
    use crate::models::qwen3_5::dflash2::DFLASH2_DRAFT_PROPOSALS;
    use crate::nn::Linear;

    const VOCAB: u32 = 16;

    /// The seeded paged fixture on an int8 pool, a sensitive random head and
    /// a draft that proposes the 7 tokens a cycle drafts.
    pub fn tiny_paged_int8_dflash_inner(seed: u64) -> Qwen35Inner {
        let mut inner =
            super::super::model::scheduled_mtp::seeded_inner_with_config(seed, |config| {
                config.head_dim = 256;
                config.hidden_size = 256;
                config.kv_format = Some("int8".to_string());
                config.linear_key_head_dim = 128;
                config.linear_value_head_dim = 128;
                config.linear_num_key_heads = 2;
                config.linear_num_value_heads = 2;
            });
        let mut head =
            Linear::new(inner.config.hidden_size as u32, VOCAB, Some(false)).expect("tiny head");
        head.set_weight(
            &MxArray::random_normal(
                &[i64::from(VOCAB), inner.config.hidden_size as i64],
                0.0,
                0.02,
                Some(DType::BFloat16),
            )
            .expect("tiny head weights"),
        )
        .expect("install tiny head");
        inner.lm_head = Some(LinearProj::Standard(head));
        let draft = super::super::dflash2::tiny_dflash2_model_with_block(
            &inner.config,
            DFLASH2_DRAFT_PROPOSALS,
        )
        .expect("tiny 7-proposal draft");
        draft
            .validate_target(&inner.config)
            .expect("draft fits target");
        inner.dflash2 = Some(draft);
        assert_eq!(
            inner.paged_adapter.as_ref().expect("pool").cache_dtype(),
            mlx_paged_attn::metal::MetalDtype::Int8,
            "the fixture's pool must be int8"
        );
        inner
    }

    fn bits(array: &MxArray) -> Result<Vec<u32>> {
        let f = array.astype(DType::Float32)?;
        f.eval();
        Ok(f.to_float32()?
            .iter()
            .map(|value| value.to_bits())
            .collect())
    }

    /// Every linear layer's conv and recurrent bits.
    pub fn cell_bits(
        caches: &[crate::models::qwen3_5::layer_cache::Qwen3_5LayerCache],
    ) -> Result<Vec<Vec<u32>>> {
        let mut cells = Vec::new();
        for cache in caches {
            if let crate::models::qwen3_5::layer_cache::Qwen3_5LayerCache::Linear(arrays) = cache {
                for slot in 0..2 {
                    cells.push(bits(arrays.get(slot).expect("a GDN slot"))?);
                }
            }
        }
        Ok(cells)
    }
}
