//! SSD prefix state persistence for Mistral 5 / NemoChonk (`PrefixDisk<NemoChonkPrefixCodec>`).
//!
//! Persists bit-exact 32-layer FP32 GDP recurrent states (`rec_state` F32 + `conv_state` BF16,
//! ~28.4 MB for NemoChonk Nano) alongside the content-addressed 32-token DSA KV + BF16 indexer
//! pages in `LayerKVPool`. On cold restart, `adopt()` restores all persisted state entries from
//! the namespace directory and `PagedKVCacheAdapter` restores missing KV+index blocks on demand
//! via `ColdContextBacking::StateOnly`.

#![cfg_attr(not(test), deny(clippy::unwrap_used, clippy::expect_used))]

use std::ops::{Deref, DerefMut};
use std::sync::{Arc, Weak};

use mlx_paged_attn::{
    ColdCacheFingerprint, ColdCacheKey, ColdCacheLayout, ColdGroup, ColdLayerBlock, LayerKVPool,
};
use napi::{Error, Result};
use sha2::{Digest, Sha256};

use super::cache::NemoChonkRecurrentState;
use super::config::{NEMOCHONK_PAGE_TOKENS, NemoChonkConfig, NemoChonkLoadOptions};
use super::weights::NemoChonkWeights;
use crate::disk_tier::prefix_disk::{
    Blocks, Closer, DecodeOutcome, DiskRead, DiskTelemetry, FlushPolicy, PrefixCodec, PrefixDisk,
};
use crate::disk_tier::store::{EntryId, HybridStateStore, StateBytes};
use crate::disk_tier::{
    CacheDisk, DiskTier, DiskTierOptions, PersistentIdentity, TierHandle, open_disk_tier,
    resolve_persist,
};
use crate::transformer::KvFormat;
use crate::transformer::paged_kv_cache_adapter::{PagedKVCacheAdapter, SeqId};

pub use crate::disk_tier::prefix_disk::PoolBlocks;

/// Paged block size (tokens per block) for NemoChonk DSA layers.
pub const BLOCK_ROWS: usize = NEMOCHONK_PAGE_TOKENS as usize;

/// Identity tag for NemoChonk SSD persistence; bump whenever state or block encoding changes.
pub const CODEC_TAG: &str = "nemochonk-prefix-v2";

/// CUDA arithmetic version tag for NemoChonk SSD persistence; bump whenever
/// CUDA kernel numerics or KV/index quantization semantics change.
const NEMOCHONK_CUDA_ARITH_VERSION: &str = "cuda-arith-v1";

/// Rolling checkpoint cadence (in tokens) during long prefills.
pub const ROLLING_CHECKPOINT_STRIDE: usize = 4096;

/// Minimum prefix length (in tokens, block-aligned = 2 blocks of 32) eligible for SSD persistence.
pub const MIN_DISK_PERSIST_ROWS: usize = BLOCK_ROWS * 2;

/// Default RAM cap for parked `NemoChonkPrefixState` entries in `HybridStateStore`
/// on `>= 64 GiB` hosts (~110 states at 28.4 MB each, comfortably holding 4+
/// concurrent agents' heads + checkpoints without premature demotion).
pub const DEFAULT_STATE_RAM_CAP_BYTES: u64 = 3 * (1024 << 20);

/// Conservative RAM cap for parked `NemoChonkPrefixState` entries on `< 64 GiB` hosts.
pub const SMALL_HOST_STATE_RAM_CAP_BYTES: u64 = 512 << 20;

/// Tekken v15 structural boundary tokens (`</s>` = 2, `[/INST]` = 4).
const STRUCTURAL_BOUNDARY_TOKENS: [u32; 2] = [2, 4];

fn bad(msg: impl std::fmt::Display) -> Error {
    Error::from_reason(format!("nemochonk disk tier: {msg}"))
}

/// Detached 32-layer GDP recurrent state parked in RAM (`HybridStateStore`) and
/// serialized bit-exactly to SSD via [`NemoChonkPrefixCodec`].
#[derive(Clone)]
pub struct NemoChonkPrefixState {
    pub recurrent: NemoChonkRecurrentState,
    pub cached_bytes: u64,
}

impl NemoChonkPrefixState {
    /// Capture a detached snapshot of `state` suitable for cross-turn and SSD reuse.
    pub fn from_recurrent(state: &NemoChonkRecurrentState, config: &NemoChonkConfig) -> Self {
        let detached = state.clone_detached();
        let cached_bytes = NemoChonkRecurrentState::byte_size(config) as u64;
        Self {
            recurrent: detached,
            cached_bytes,
        }
    }
}

impl StateBytes for NemoChonkPrefixState {
    fn state_bytes(&self) -> u64 {
        self.cached_bytes
    }
}

/// Type alias for NemoChonk's content-addressed prefix state store.
pub type NemoChonkStateStore = HybridStateStore<NemoChonkPrefixState>;

/// Codec bridging [`NemoChonkPrefixState`] and [`PrefixDisk`].
pub struct NemoChonkPrefixCodec {
    config: NemoChonkConfig,
    span_bytes: u64,
    layout: ColdCacheLayout,
    mtp_loaded: bool,
}

impl NemoChonkPrefixCodec {
    pub fn new(
        config: NemoChonkConfig,
        span_bytes: u64,
        layout: ColdCacheLayout,
        mtp_loaded: bool,
    ) -> Self {
        Self {
            config,
            span_bytes,
            layout,
            mtp_loaded,
        }
    }

    #[inline]
    pub fn span_bytes(&self) -> u64 {
        self.span_bytes
    }

    #[inline]
    pub fn block_layout_ref(&self) -> &ColdCacheLayout {
        &self.layout
    }
}

impl PrefixCodec for NemoChonkPrefixCodec {
    type StoreState = NemoChonkPrefixState;
    type DecodedState = NemoChonkPrefixState;
    type Segment = ();

    const BLOCK_ROWS: usize = BLOCK_ROWS;
    const THREAD_NAME: &'static str = "nemochonk-prefix-parker";
    const LOG_PREFIX: &'static str = "nemochonk";
    const EXTEND_CURSOR: bool = true;
    const FLUSH_POLICY: FlushPolicy = FlushPolicy::DrainCursorsStrict;
    const COUNT_ON_TIER_BYTES: bool = true;

    fn spans(&self) -> Vec<u64> {
        vec![self.span_bytes]
    }

    fn geometry(&self) -> String {
        format!(
            "nemochonk-state-v2 {} {} {}\n",
            self.config.num_gdp_layers(),
            self.span_bytes,
            u8::from(self.mtp_loaded),
        )
    }

    fn block_layout(&self) -> Option<ColdCacheLayout> {
        Some(self.layout.clone())
    }

    fn has_draft(&self) -> bool {
        false
    }

    fn segment_stride(&self) -> usize {
        0
    }

    fn segment_format(&self) -> u32 {
        0
    }

    fn state_segment_count(&self, _state: &NemoChonkPrefixState) -> usize {
        0
    }

    fn expected_segment_count(&self, _row: usize, _stride: usize) -> usize {
        0
    }

    fn state_matches_lane(&self, state: &NemoChonkPrefixState, row: usize) -> bool {
        state.recurrent.seq_len == row
            && state.recurrent.layers.len() == self.config.num_gdp_layers()
    }

    fn encode_state_into(&self, state: &NemoChonkPrefixState, into: &mut [u8]) -> Result<bool> {
        let encoded = state.recurrent.encode_binary()?;
        if encoded.len() != into.len() {
            return Ok(false);
        }
        into.copy_from_slice(&encoded);
        Ok(true)
    }

    fn decode_state(
        &self,
        bytes: &[u8],
        row: usize,
        segments: Vec<()>,
    ) -> Option<NemoChonkPrefixState> {
        match self.try_decode_state(bytes, row, segments) {
            DecodeOutcome::Ok(state) => Some(state),
            DecodeOutcome::Corrupt | DecodeOutcome::Materialize(_) => None,
        }
    }

    fn try_decode_state(
        &self,
        bytes: &[u8],
        row: usize,
        _segments: Vec<()>,
    ) -> DecodeOutcome<NemoChonkPrefixState> {
        match NemoChonkRecurrentState::try_decode_binary(bytes, &self.config, Some(row)) {
            DecodeOutcome::Ok(recurrent) => {
                let cached_bytes = NemoChonkRecurrentState::byte_size(&self.config) as u64;
                DecodeOutcome::Ok(NemoChonkPrefixState {
                    recurrent,
                    cached_bytes,
                })
            }
            DecodeOutcome::Corrupt => DecodeOutcome::Corrupt,
            DecodeOutcome::Materialize(err) => DecodeOutcome::Materialize(err),
        }
    }

    fn encode_segment(&self, _stride: usize, _segment: &()) -> Result<Option<Vec<u8>>> {
        Ok(None)
    }

    fn decode_segment(&self, _bytes: &[u8]) -> Option<()> {
        None
    }
}

/// Build the exact [`ColdCacheLayout`] describing one 32-token page of `pool`
/// (including K/V planes, optional INT8 scale planes, and the 32x128 BF16 indexer plane).
pub fn cold_layout_from_pool(pool: &LayerKVPool) -> Result<ColdCacheLayout> {
    let (key_bytes, value_bytes) = pool.block_blob_bytes().map_err(bad)?;
    Ok(ColdCacheLayout {
        block_size: pool.block_size(),
        num_layers: pool.num_layers() as u32,
        num_kv_heads: pool.config().num_kv_heads,
        head_size: pool.config().head_size,
        cache_dtype: format!("{:?}", pool.cache_dtype()),
        key_bytes_per_layer: usize::try_from(key_bytes)
            .map_err(|_| bad("key_bytes_per_layer overflows usize"))?,
        value_bytes_per_layer: usize::try_from(value_bytes)
            .map_err(|_| bad("value_bytes_per_layer overflows usize"))?,
    })
}

/// Compute the deterministic identity fingerprint combining checkpoint weights,
/// config geometry, KV format, page/indexer layout, MTP presence, codec tag, and
/// Metal GPU architecture/core count.
pub fn build_persistent_identity(
    weights: &NemoChonkWeights,
    kv_format: KvFormat,
    pool: &LayerKVPool,
    mtp_loaded: bool,
) -> Result<PersistentIdentity> {
    let layout = cold_layout_from_pool(pool)?;
    let weight_hex: String = weights
        .checkpoint_fingerprint
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    let cfg_digest: String = Sha256::digest(format!("{:?}", weights.config).as_bytes())
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    let gpu_arch = unsafe { mlx_sys::mlx_gpu_architecture_gen() };
    let gpu_cores = unsafe { mlx_sys::mlx_gpu_core_count() }.max(0) as u32;
    let index_dim = weights.config.dsa_index_dim();
    let kv_tag = match kv_format {
        KvFormat::Bf16 => "bf16",
        KvFormat::Int8 => "int8",
        KvFormat::Fp8 => "fp8",
        other => {
            return Err(bad(format!("unsupported kv_format {other:?}")));
        }
    };

    let mut identity_text = format!(
        "{CODEC_TAG}\n\
         weights {weight_hex}\n\
         config {cfg_digest}\n\
         kv_format {kv_tag}\n\
         page block={} layers={} kv_heads={} head_dim={} dtype={} vt=true index_rows={} index_dim={} index_dtype={:?} key_bytes={} value_bytes={}\n\
         mtp {}\n\
         gpu arch={gpu_arch} cores={gpu_cores}\n",
        layout.block_size,
        layout.num_layers,
        layout.num_kv_heads,
        layout.head_size,
        layout.cache_dtype,
        layout.block_size,
        index_dim,
        pool.index_dtype(),
        layout.key_bytes_per_layer,
        layout.value_bytes_per_layer,
        if mtp_loaded { "on" } else { "off" },
    );
    if crate::accelerator::cuda_ops_available() {
        use std::fmt::Write as _;
        let mut major = 0i32;
        let mut minor = 0i32;
        // SAFETY: probe writes two i32 scalars through valid pointers.
        let sm_ok =
            unsafe { mlx_sys::mlx_cuda_compute_capability(&mut major, &mut minor) } && major > 0;
        // SAFETY: pure read-only FFI getter returning active CUDA device SM count (or 0).
        let sm_count = unsafe { mlx_sys::mlx_cuda_sm_count() }.max(0) as u32;
        if sm_ok {
            let _ = writeln!(
                &mut identity_text,
                "cuda sm={major}.{minor} sm_count={sm_count} arith={NEMOCHONK_CUDA_ARITH_VERSION}"
            );
        } else {
            let _ = writeln!(
                &mut identity_text,
                "cuda sm=unknown sm_count={sm_count} arith={NEMOCHONK_CUDA_ARITH_VERSION}"
            );
        }
    }

    let fp = ColdCacheFingerprint::from_components([identity_text.as_bytes()]);
    let hex = fp.to_hex();
    let namespace = hex
        .get(..32)
        .ok_or_else(|| bad("fingerprint hex shorter than 32 chars"))?
        .to_string();
    Ok(PersistentIdentity {
        namespace,
        state: fp,
        kv: fp,
    })
}

/// Exact fixed byte size of one binary-encoded [`NemoChonkRecurrentState`] for `config`.
pub fn encoded_state_span_bytes(config: &NemoChonkConfig) -> Result<u64> {
    let zeros = NemoChonkRecurrentState::zeros(config)?;
    let encoded = zeros.encode_binary()?;
    Ok(encoded.len() as u64)
}

/// Block source for preemption capture: delegates to [`PoolBlocks`] while
/// disabling `StorageModeShared` pinning (`supports_shared_pin() == false`) so
/// every captured KV+index block is materialized synchronously into host memory
/// (`ParkerItem::Ready`) BEFORE `release_request_for(seq_id)`. This avoids
/// leaving `PinnedPoolBlock` references holding victim blocks un-evictable
/// under pool pressure and avoids the `max_pinned_blocks` cap leaving tail
/// blocks unstaged right before immediate eviction.
struct EagerPoolBlocks<'a>(PoolBlocks<'a>);

impl Blocks for EagerPoolBlocks<'_> {
    fn begin(&mut self, lineage: &[u32]) -> bool {
        self.0.begin(lineage)
    }

    fn block(&mut self, i: usize, hot: u64) -> Option<Vec<ColdLayerBlock>> {
        self.0.block(i, hot)
    }

    fn layout(&self, layers: &[ColdLayerBlock]) -> Option<ColdCacheLayout> {
        self.0.layout(layers)
    }

    fn is_hot(&self, hot: u64) -> bool {
        self.0.is_hot(hot)
    }
}

/// Thin wrapper around [`PrefixDisk<NemoChonkPrefixCodec>`] exposing NemoChonk's
/// SSD prefix cache operations.
pub struct NemoChonkDisk {
    inner: PrefixDisk<NemoChonkPrefixCodec>,
    #[cfg(any(test, feature = "test-hooks"))]
    pub closed_bounded_runs: usize,
}

impl Deref for NemoChonkDisk {
    type Target = PrefixDisk<NemoChonkPrefixCodec>;

    fn deref(&self) -> &Self::Target {
        &self.inner
    }
}

impl DerefMut for NemoChonkDisk {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.inner
    }
}

impl NemoChonkDisk {
    /// Open the SSD prefix tier according to `opts` and `MLX_PERSIST_PAGED_CACHE`,
    /// attach `ColdContextBacking::StateOnly` to `adapter`, and adopt any persisted
    /// states into `store`.
    pub fn open_and_attach(
        opts: &NemoChonkLoadOptions,
        weights: &NemoChonkWeights,
        kv_format: KvFormat,
        adapter: &mut PagedKVCacheAdapter,
        store: &mut NemoChonkStateStore,
        mtp_loaded: bool,
        telemetry: Arc<DiskTelemetry>,
    ) -> Result<Option<Self>> {
        let env_persist = std::env::var("MLX_PERSIST_PAGED_CACHE").ok();
        let persist = resolve_persist(opts.persist_paged_cache, env_persist.as_deref());
        let tier_opts =
            DiskTierOptions::from_load(opts.cache_disk.as_deref(), persist, opts.cache_dir.clone())
                .map_err(|msg| Error::from_reason(format!("nemochonk load: {msg}")))?;

        if tier_opts.cache_disk == CacheDisk::Off {
            return Ok(None);
        }

        let pool = adapter.layer_kv_pool();
        let layout = cold_layout_from_pool(pool)?;
        let span_bytes = encoded_state_span_bytes(&weights.config)?;
        let identity = build_persistent_identity(weights, kv_format, pool, mtp_loaded)?;

        let Some(tier): Option<Arc<DiskTier>> =
            open_disk_tier(&tier_opts, || Some(identity), span_bytes)
        else {
            return Ok(None);
        };

        let codec =
            NemoChonkPrefixCodec::new(weights.config.clone(), span_bytes, layout, mtp_loaded);
        let mut disk = PrefixDisk::open(tier, telemetry, codec)?;
        // Persist prompts & turns once they reach 2 blocks (64 tokens) so short-to-medium
        // system prompts and multi-turn conversations survive restarts.
        disk.minimum = MIN_DISK_PERSIST_ROWS;

        disk.attach_state_only(adapter);

        let per_state_bytes = NemoChonkRecurrentState::byte_size(&weights.config) as u64;
        let _adopted = disk.adopt(store, |_| per_state_bytes);

        Ok(Some(Self {
            inner: disk,
            #[cfg(any(test, feature = "test-hooks"))]
            closed_bounded_runs: 0,
        }))
    }

    pub fn closer(&self) -> Weak<Closer> {
        self.inner.closer()
    }

    pub fn tier_handle(&self) -> TierHandle {
        self.inner.tier_handle()
    }

    /// Register `seq`'s lineage with the disk cursor for `tokens[..row]`.
    pub fn start_lineage(&mut self, seq: SeqId, tokens: &[u32], salt: u64, row: usize) {
        let blocks = row / BLOCK_ROWS;
        if blocks == 0 || !row.is_multiple_of(BLOCK_ROWS) || tokens.len() < row {
            return;
        }
        let empty_keys: Vec<Vec<u64>> = vec![Vec::new(); blocks];
        let hot = mlx_paged_attn::chain_hashes_per_block(
            &tokens[..row],
            BLOCK_ROWS as u32,
            &empty_keys,
            salt,
        );
        self.inner
            .start(seq, &tokens[..row], &empty_keys, &hot, salt, BLOCK_ROWS);
    }

    /// Notify the disk tier of a published state `id` at block-aligned `row`,
    /// optionally expediting it immediately (e.g. prompt replay boundary or turn close).
    /// When `defer_top_up` is `true`, callers must invoke [`Self::top_up`] after GPU eval
    /// completes so mid-prefill boundaries never trigger a synchronous GPU drain.
    #[allow(clippy::too_many_arguments)]
    pub fn notify_published(
        &mut self,
        store: &NemoChonkStateStore,
        seq: SeqId,
        row: usize,
        id: EntryId,
        is_head: bool,
        expedite: bool,
        defer_top_up: bool,
        adapter: &mut PagedKVCacheAdapter,
    ) {
        self.inner
            .published_with_head(store, seq, row, None, Some(id), is_head);
        if expedite {
            self.inner.expedite_point(id);
        }
        if !defer_top_up {
            self.inner.top_up(seq, &mut PoolBlocks(adapter));
        }
    }

    /// Check whether all KV+index blocks for `tokens[..row]` exist in RAM (`cached`)
    /// or on the SSD tier (`ColdGroup::Kv`).
    pub fn chain_intact(
        &self,
        tokens: &[u32],
        salt: u64,
        row: usize,
        cached: &dyn Fn(u64) -> bool,
    ) -> bool {
        self.inner
            .chain_whole(tokens, &[], salt, row, true, cached, None)
            .is_some()
    }

    /// Synchronously read and decode a persisted GDP state from SSD.
    pub(crate) fn read_persisted_state(
        &mut self,
        store: &mut NemoChonkStateStore,
        key: ColdCacheKey,
        row: usize,
    ) -> DiskRead<NemoChonkPrefixState> {
        self.inner.read_state(store, key, row, &[], &[], 0, 0)
    }

    /// Discard an incomplete or corrupt disk state entry and its backing object.
    pub fn discard_entry(&mut self, store: &mut NemoChonkStateStore, id: EntryId) {
        self.inner.discard(store, id);
    }

    /// Verify a disk entry's state object and full KV chain remain indexed on SSD.
    pub fn is_chain_on_ssd(
        &self,
        key: ColdCacheKey,
        tokens: &[u32],
        salt: u64,
        row: usize,
    ) -> bool {
        self.inner
            .chain_ssd_intact(key, tokens, &[], salt, row, None)
    }

    /// Poll landings and drive queued block/state transfers.
    pub fn tick(
        &mut self,
        store: &mut NemoChonkStateStore,
        adapter: &mut PagedKVCacheAdapter,
        lightweight: bool,
    ) -> bool {
        if lightweight {
            self.inner.poll_landings(store, &mut PoolBlocks(adapter))
        } else {
            self.inner.step(store, &mut PoolBlocks(adapter))
        }
    }

    /// Run one full disk pass immediately (bypassing the 250 ms `step_after`
    /// throttle) so closed cursors and expedited states flush without stranding
    /// once all active peer turns finish.
    pub fn step_now(&mut self, store: &mut NemoChonkStateStore, adapter: &mut PagedKVCacheAdapter) {
        self.inner.step_now(store, &mut PoolBlocks(adapter));
    }

    /// Bounded writeback pass for **closed** cursors while peer turns remain
    /// active: drains completed landings and copies at most `max_blocks`
    /// combined KV blocks + segments total across closed owing cursors,
    /// leaving open active peer cursors untouched so long >30s bursts never
    /// stall peer decode lanes with unbounded D2H across open cursors.
    pub fn step_closed_bounded(
        &mut self,
        store: &mut NemoChonkStateStore,
        adapter: &mut PagedKVCacheAdapter,
        max_blocks: usize,
    ) -> bool {
        #[cfg(any(test, feature = "test-hooks"))]
        {
            self.inner.step_runs += 1;
            self.closed_bounded_runs += 1;
        }
        self.inner
            .step_closed_bounded(store, &mut PoolBlocks(adapter), max_blocks)
    }

    /// Like [`Self::step_now`], but materializes captured KV+index blocks
    /// synchronously into host memory without taking `PinnedPoolBlock` pins so
    /// a preempted victim's blocks become immediately reclaimable on
    /// `release_request_for` without risking eviction loss or starving the
    /// surviving peer under pool pressure.
    pub fn step_now_eager(
        &mut self,
        store: &mut NemoChonkStateStore,
        adapter: &mut PagedKVCacheAdapter,
    ) {
        self.inner
            .step_now(store, &mut EagerPoolBlocks(PoolBlocks(adapter)));
    }

    /// Flush waiting states and stop the parker thread cleanly on drop.
    pub fn dispose_cleanly(
        &mut self,
        store: &mut NemoChonkStateStore,
        adapter: &mut PagedKVCacheAdapter,
    ) {
        self.inner.dispose(store, &mut PoolBlocks(adapter));
    }
}

/// Minimum sub-chunk size (in tokens) before a structural boundary (`[/INST]`, `</s>`)
/// is allowed to split a prefill chunk, preventing tiny mid-slice chops that re-stream
/// all 512 MXFP4 experts and drop MoE tile width.
const MIN_STRUCTURAL_SPLIT_TOKENS: usize = 512;

/// Prefill chunk size matching [`super::model::PREFILL_CHUNK_TOKENS`] so structural
/// split guards align cleanly with 2,048-token scheduler prefill slices.
const STRUCTURAL_CHUNK_GRID_TOKENS: usize = 2048;

/// Compute ascending, unique, block-aligned (`% BLOCK_ROWS == 0`) publish
/// boundaries strictly inside `(cached_prefix, tokens.len())`:
///
/// 1. Rolling checkpoints every [`ROLLING_CHECKPOINT_STRIDE`] (4,096) tokens
///    aligned to `cached_prefix` (rounded down to [`BLOCK_ROWS`]), so when
///    `cached_prefix == 0` they land on `4096, 8192, ...`, and when
///    `cached_prefix > 0` every 2,048-token delta slice lands cleanly on a
///    checkpoint with zero mid-slice chops.
/// 2. When `include_replay_boundary` is `true`, structural turn boundaries
///    (`[/INST]` = 4, `</s>` = 2) that do not create `< 512`-token sub-chunk
///    fragments, plus the prompt's replay boundary (the last multiple of
///    [`BLOCK_ROWS`] strictly less than `tokens.len()` and
///    `>= MIN_DISK_PERSIST_ROWS`), so restoring leaves `1..=32` suffix tokens
///    to produce last-token logits cleanly while short prompts (`<= 64` tokens)
///    or disk-off runs never pay a redundant `1..=32`-token second weight pass.
pub fn compute_prefill_publish_boundaries_for(
    tokens: &[u32],
    cached_prefix: usize,
    include_replay_boundary: bool,
) -> Vec<usize> {
    let total = tokens.len();
    if total <= BLOCK_ROWS {
        return Vec::new();
    }
    let mut points: Vec<usize> = Vec::new();

    // 1. Rolling checkpoints every 4,096 tokens aligned to `cached_prefix`
    //    (block-aligned floor) strictly before `total`.
    let rolling_base = (cached_prefix / BLOCK_ROWS) * BLOCK_ROWS;
    let mut rolling = rolling_base.saturating_add(ROLLING_CHECKPOINT_STRIDE);
    while rolling < total {
        if rolling > cached_prefix {
            points.push(rolling);
        }
        rolling = rolling.saturating_add(ROLLING_CHECKPOINT_STRIDE);
    }

    if include_replay_boundary && total > MIN_DISK_PERSIST_ROWS {
        // Prompt replay boundary: deepest multiple of 32 strictly < total.
        let replay = ((total.saturating_sub(1)) / BLOCK_ROWS) * BLOCK_ROWS;
        let has_replay =
            replay >= MIN_DISK_PERSIST_ROWS && replay > cached_prefix && replay < total;

        // 2. Structural boundaries (`[/INST]`, `</s>`) rounded down to multiple of 32,
        //    skipping boundaries that would chop a 2048-token slice or leave a tiny
        //    `< 512`-token fragment before the next boundary or `replay`.
        let mut last_structural = cached_prefix;
        for (idx, &tok) in tokens.iter().enumerate() {
            if STRUCTURAL_BOUNDARY_TOKENS.contains(&tok) {
                let after = idx + 1;
                let aligned = (after / BLOCK_ROWS) * BLOCK_ROWS;
                if aligned < MIN_DISK_PERSIST_ROWS || aligned <= cached_prefix || aligned >= total {
                    continue;
                }
                if aligned.saturating_sub(last_structural) < MIN_STRUCTURAL_SPLIT_TOKENS {
                    continue;
                }
                if has_replay
                    && replay > aligned
                    && replay.saturating_sub(aligned) < MIN_STRUCTURAL_SPLIT_TOKENS
                {
                    continue;
                }
                let offset_in_chunk =
                    aligned.saturating_sub(rolling_base) % STRUCTURAL_CHUNK_GRID_TOKENS;
                if offset_in_chunk > 0
                    && (offset_in_chunk < MIN_STRUCTURAL_SPLIT_TOKENS
                        || STRUCTURAL_CHUNK_GRID_TOKENS.saturating_sub(offset_in_chunk)
                            < MIN_STRUCTURAL_SPLIT_TOKENS)
                {
                    continue;
                }
                points.push(aligned);
                last_structural = aligned;
            }
        }

        // 3. Prompt replay boundary: always preserved (fires at most once at prompt end).
        if has_replay {
            points.push(replay);
        }
    }

    points.sort_unstable();
    points.dedup();
    points
}

/// Compute ascending, unique, block-aligned (`% BLOCK_ROWS == 0`) publish
/// boundaries strictly inside `(cached_prefix, tokens.len())` including replay
/// and structural boundaries.
pub fn compute_prefill_publish_boundaries(tokens: &[u32], cached_prefix: usize) -> Vec<usize> {
    compute_prefill_publish_boundaries_for(tokens, cached_prefix, true)
}

/// Total bytes of RAM-resident state payloads in `store` (excluding disk-only
/// adopted entries' `lineage_bytes` so cold SSD catalogs never steal RAM cap).
pub fn ram_resident_state_bytes(store: &NemoChonkStateStore) -> u64 {
    store
        .entries()
        .filter_map(|e| e.ram().map(StateBytes::state_bytes))
        .fold(0u64, u64::saturating_add)
}

/// Evict RAM copies from `store` (never dropping an entry's landed disk copy,
/// never dropping `protect`, and never dropping an `in_use` entry) until
/// [`ram_resident_state_bytes`] `<= cap`.
///
/// Eviction priority (lowest tier evicted first, oldest `last_used` within each tier):
/// 0. `StateClass::Checkpoint` (disposable rolling checkpoints)
/// 1. Superseded `StateClass::Ordinary` entries (`store.superseded(id)`)
/// 2. Active `StateClass::Ordinary` entries already landed on disk (`drop_ram`)
/// 3. Unpersisted active `StateClass::Ordinary` entries (absolute last resort)
pub fn trim_state_store_ram(store: &mut NemoChonkStateStore, cap: u64, protect: Option<EntryId>) {
    while ram_resident_state_bytes(store) > cap {
        let victim = store
            .entries()
            .filter(|e| e.ram().is_some() && Some(e.id()) != protect && !store.in_use(e.mark()))
            .min_by_key(|e| {
                let landed = e.disk().is_some_and(|d| d.landed);
                let tier: u8 = if e.checkpoint() {
                    0
                } else if store.superseded(e.id()) {
                    1
                } else if landed {
                    2
                } else {
                    3
                };
                (tier, e.last_used())
            })
            .map(|e| (e.id(), e.disk().is_some_and(|d| d.landed)));
        let Some((id, landed_on_disk)) = victim else {
            break;
        };
        if landed_on_disk {
            let _ = store.drop_ram(id);
        } else {
            let _ = store.remove(id);
        }
    }
}

/// Helper to check whether `ColdGroup::Kv` has the exact block keys for `row`.
#[allow(dead_code)]
pub fn expected_kv_group() -> ColdGroup {
    ColdGroup::Kv
}
